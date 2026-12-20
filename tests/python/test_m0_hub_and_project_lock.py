"""Regression tests for project locks, runtime provisioning, and Windows launch privileges."""

from __future__ import annotations

import ctypes
import io
import json
import os
from pathlib import Path, PureWindowsPath
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import zipfile

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"
PACKAGING_ROOT = REPO_ROOT / "packaging"

for _entry in (str(PYTHON_ROOT), str(PACKAGING_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import infernux_editor
import infernux_project_lock as project_lock


# 1. Crash-Safe OS Project Lock & Restart Lease Handoff


def test_is_pid_running_handles_windows_access_denied_and_invalid_pids(monkeypatch) -> None:
    assert not project_lock.is_pid_running(-1)
    assert not project_lock.is_pid_running(0)
    assert not project_lock.is_pid_running(False)  # type: ignore[arg-type]
    assert project_lock.is_pid_running(os.getpid())

    if sys.platform == "win32":
        kernel, Overlapped, FileTime = project_lock._windows_api()

        class _KernelProxy:
            def __getattr__(self, name: str):
                return getattr(kernel, name)

            def OpenProcess(self, access: int, inherit: bool, pid: int):  # noqa: N802
                if pid == 424242:
                    ctypes.set_last_error(5)  # ERROR_ACCESS_DENIED
                    return 0
                if pid == 434343:
                    ctypes.set_last_error(87)  # ERROR_INVALID_PARAMETER
                    return 0
                return kernel.OpenProcess(access, inherit, pid)

        monkeypatch.setattr(
            project_lock,
            "_windows_api",
            lambda: (_KernelProxy(), Overlapped, FileTime),
        )
        assert project_lock.is_pid_running(424242) is True
        assert project_lock.is_pid_running(434343) is False


def test_lock_captures_creation_time_and_rejects_pid_reuse_ghost_locks(
    tmp_path: Path,
    monkeypatch,
) -> None:
    project = tmp_path / "GhostLockProject"
    (project / "ProjectSettings").mkdir(parents=True)

    ctime = project_lock.process_create_time_100ns(os.getpid())
    assert isinstance(ctime, int) and ctime > 0

    # Claim -> verify lease & create_time_100ns -> release.
    path = project_lock.claim(str(project), "live-token", "editor")
    try:
        assert project_lock.is_lease_held(str(project)) is True
        active = project_lock.read_lock(str(project))
        assert active is not None
        assert active["pid"] == os.getpid()
        assert active["create_time_100ns"] == ctime
        assert active["lease"] is True
    finally:
        assert project_lock.remove_lock(path, "live-token")
    assert project_lock.is_lease_held(str(project)) is False

    # Simulate a live PID reused by an unrelated process.
    # but create_time_100ns belongs to an older crashed instance (preparing state, no lease).
    stale_preparing = {
        "pid": os.getpid(),
        "token": "ghost-preparing",
        "mode": "editor",
        "state": "preparing",
        "project_path": os.path.realpath(project),
        "create_time_100ns": max(1, ctime - 50_000_000),
    }
    Path(path).write_text(json.dumps(stale_preparing), encoding="utf-8")
    assert project_lock.read_lock(str(project)) is None
    assert not Path(path).exists()

    # Ghost Scenario B: Reused live PID with matching create_time_100ns,
    # But lease=True and kernel byte-range lease on .infernux-engine-lock.lease is unheld
    stale_running = {
        "pid": os.getpid(),
        "token": "ghost-running",
        "mode": "editor",
        "state": "running",
        "project_path": os.path.realpath(project),
        "create_time_100ns": ctime,
        "lease": True,
    }
    Path(path).write_text(json.dumps(stale_running), encoding="utf-8")
    assert project_lock.read_lock(str(project)) is None
    assert not Path(path).exists()

    # Ghost Scenario C (Windows): Elevated/protected PID (ERROR_ACCESS_DENIED) reused an old Editor PID.
    # Mock OpenProcess to avoid opening the system process.
    if sys.platform == "win32":
        kernel, Overlapped, FileTime = project_lock._windows_api()

        class _DeniedKernelProxy:
            def __getattr__(self, name: str):
                return getattr(kernel, name)

            def OpenProcess(self, access: int, inherit: bool, pid: int):  # noqa: N802
                if pid == 444444:
                    ctypes.set_last_error(5)
                    return 0
                return kernel.OpenProcess(access, inherit, pid)

        monkeypatch.setattr(
            project_lock,
            "_windows_api",
            lambda: (_DeniedKernelProxy(), Overlapped, FileTime),
        )
        stale_system_pid = {
            "pid": 444444,
            "token": "ghost-system",
            "mode": "editor",
            "state": "preparing",
            "project_path": os.path.realpath(project),
            "create_time_100ns": ctime,
        }
        Path(path).write_text(json.dumps(stale_system_pid), encoding="utf-8")
        assert project_lock.read_lock(str(project)) is None
        assert not Path(path).exists()
        monkeypatch.undo()

    # Backward compatibility: custom probe injection on synthetic non-leased lock.
    synthetic = {
        "pid": 987654321,
        "token": "synthetic-token",
        "mode": "headless",
        "state": "preparing",
        "project_path": os.path.realpath(project),
    }
    Path(path).write_text(json.dumps(synthetic), encoding="utf-8")
    assert project_lock.read_lock(str(project), probe=lambda _pid: True) is not None
    assert project_lock.read_lock(str(project), probe=lambda _pid: False) is None


def test_crashed_owner_releases_non_inherited_kernel_lease_even_with_live_grandchild(tmp_path: Path) -> None:
    project = tmp_path / "CrashLeaseProject"
    (project / "ProjectSettings").mkdir(parents=True)
    grandchild_pid_file = tmp_path / "grandchild.pid"
    claimed_flag = tmp_path / "claimed.flag"

    owner_code = f"""
import os, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, {str(PYTHON_ROOT)!r})
import infernux_project_lock as locks

locks.claim({str(project)!r}, "crash-owner", "editor")
grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
Path({str(grandchild_pid_file)!r}).write_text(str(grandchild.pid), encoding="utf-8")
Path({str(claimed_flag)!r}).write_text("1", encoding="utf-8")
time.sleep(0.15)
os._exit(1)
"""
    owner = subprocess.Popen([sys.executable, "-c", owner_code])
    grandchild_pid: int | None = None
    try:
        deadline = time.monotonic() + 15.0
        while not claimed_flag.is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert claimed_flag.is_file()
        grandchild_pid = int(grandchild_pid_file.read_text(encoding="utf-8").strip())

        owner.wait(timeout=15.0)
        assert owner.returncode == 1
        # The grandchild stays alive without retaining the lease handle.
        assert project_lock.is_pid_running(grandchild_pid) is True
        assert project_lock.is_lease_held(str(project)) is False
        assert project_lock.read_lock(str(project)) is None

        # A new owner can immediately claim the project.
        reclaimed = project_lock.claim(str(project), "recovered-owner", "headless")
        assert project_lock.is_lease_held(str(project)) is True
        assert project_lock.remove_lock(reclaimed, "recovered-owner")
    finally:
        if owner.poll() is None:
            owner.kill()
        if grandchild_pid is not None and project_lock.is_pid_running(grandchild_pid):
            try:
                os.kill(grandchild_pid, 9 if sys.platform != "win32" else 15)
            except OSError:
                if sys.platform == "win32":
                    subprocess.run(
                        ["taskkill", "/PID", str(grandchild_pid), "/F"],
                        capture_output=True,
                        creationflags=0x08000000,
                    )


def test_restart_after_exit_is_idempotent_and_preserves_continuous_lock_ownership(
    tmp_path: Path,
    monkeypatch,
) -> None:
    project = tmp_path / "RestartHandoffProject"
    (project / "ProjectSettings").mkdir(parents=True)

    # Acquire initial session lock as live Editor would.
    path = project_lock.claim(str(project), "session-1", "editor")
    registered_callbacks: list[object] = []
    monkeypatch.setattr(infernux_editor.atexit, "register", registered_callbacks.append)
    monkeypatch.setattr(infernux_editor, "_scheduled_restarts", {})

    token_a = infernux_editor.restart_after_exit(str(project))
    token_b = infernux_editor.restart_after_exit(str(project))
    assert token_a == token_b
    assert len(registered_callbacks) == 1

    # The retiring session leaves the restart handoff intact.
    assert project_lock.remove_lock(path, "session-1") is False
    active = project_lock.read_lock(str(project))
    assert active is not None
    assert active["token"] == token_a
    assert active["state"] == "preparing"
    assert active["pid"] == os.getpid()

    # Clean up reservation.
    assert project_lock.remove_lock(path, token_a) is True


def test_infernux_editor_sanitizes_borrowed_pythonhome_and_meipass(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("PYTHONHOME", str(tmp_path / "foreign_home"))
    monkeypatch.setenv("_MEIPASS", str(tmp_path / "frozen_meipass"))
    monkeypatch.setenv("_MEIPASS2", str(tmp_path / "frozen_meipass2"))
    monkeypatch.delenv("_INFERNUX_EDITOR_RUNTIME", raising=False)

    exe, env = infernux_editor._python_process()
    assert exe == sys.executable
    assert "PYTHONHOME" not in env
    assert "_MEIPASS" not in env
    assert "_MEIPASS2" not in env

    # Verify _module_command bootstrap also strips borrowed vars inside child even with _INFERNUX_EDITOR_RUNTIME.
    probe_pkg = tmp_path / "env_probe_mod.py"
    probe_pkg.write_text(
        "import json, os\n"
        "print(json.dumps({k: os.environ.get(k) for k in ('PYTHONHOME', '_MEIPASS', '_MEIPASS2')}))\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    output = infernux_editor._run(str(tmp_path), ["-m", "env_probe_mod"])
    reported = json.loads(output.strip())
    assert reported == {"PYTHONHOME": None, "_MEIPASS": None, "_MEIPASS2": None}


# 2. Structured Readiness Heartbeat & Stall-Based Splash Timeout


def test_splash_screen_structured_heartbeat_prevents_false_timeout_and_protects_pip(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    import splash_screen

    _app = QApplication.instance() or QApplication([])
    splash = splash_screen.EngineSplashScreen("", "HeartbeatProject")
    timeouts: list[bool] = []
    monkeypatch.setattr(splash, "_show_timeout", lambda: timeouts.append(True))

    ready_file = tmp_path / "ready.flag"
    splash._ready_file = str(ready_file)
    # Simulate an expired launch deadline with a fresh pip heartbeat.
    splash._launch_started_at = time.monotonic() - 150.0
    splash._last_heartbeat_at = splash._launch_started_at

    infernux_editor.write_ready_heartbeat(
        "pip_install",
        24,
        "Installing numpy...",
        active_pip=True,
        ready_file=str(ready_file),
    )
    splash._poll_launch_state()
    assert timeouts == [], "Active heartbeat must reset stall timer even past 90s wall-clock!"
    assert splash._active_pip is True
    assert splash._progress_bar.value() == 24

    # Now simulate heartbeat stall >= 90s without new ready-file updates:
    splash._last_heartbeat_at = time.monotonic() - 95.0
    splash._poll_launch_state()
    assert timeouts == [True]

    # Verify _stop_process while _active_pip=True does not invoke taskkill /F immediately.
    if sys.platform == "win32":
        kill_cmds: list[list[str]] = []

        class _FakePipProc:
            pid = 55555

            def __init__(self) -> None:
                self._polls = 0

            def poll(self):
                self._polls += 1
                return None if self._polls < 3 else 0

            def send_signal(self, sig: int) -> None:
                kill_cmds.append(["SIGNAL", str(sig)])

        splash._process = _FakePipProc()  # type: ignore[assignment]
        splash._active_pip = True
        monkeypatch.setattr(
            splash_screen.subprocess,
            "run",
            lambda args, **kw: kill_cmds.append(list(args)) or SimpleNamespace(returncode=0, stderr=b""),
        )
        splash._stop_process()
        assert not any("/F" in cmd for cmd in kill_cmds)

    splash._spin_timer.stop()
    splash.close()


# 3. Per-Project Standalone Python, Wheel Scripts, Engine Upgrade & Config Fixes


def test_runtime_requirements_include_jsonschema() -> None:
    import runtime_requirements

    packages = runtime_requirements.runtime_packages()
    modules = runtime_requirements.runtime_modules()
    assert "jsonschema>=4.23,<5" in packages
    assert "jsonschema" in modules


def test_robocopy_flags_and_atomic_runtime_provisioning_staging(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import embed_runtime_manager as erm
    import private_python_runtime as ppr

    golden = tmp_path / "golden" / "python313"
    golden.mkdir(parents=True)
    py_rel = Path("python.exe") if sys.platform == "win32" else Path("bin/python")
    (golden / py_rel).parent.mkdir(parents=True, exist_ok=True)
    (golden / py_rel).write_bytes(b"golden-python")
    archive = ppr.runtime_archive_for_machine()
    ppr.write_private_runtime_marker(golden, archive.name)

    # Verify robocopy command flags (/NC /NS) and return code 0..7 handling on Windows.
    monkeypatch.setattr(erm.sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
    monkeypatch.setattr(erm.shutil, "which", lambda _name: "robocopy")
    recorded_cmds: list[list[str]] = []

    def _fake_robocopy(args, **_kwargs):
        recorded_cmds.append(list(args))
        dst = Path(args[2])
        (dst / "python.exe").parent.mkdir(parents=True, exist_ok=True)
        (dst / "python.exe").write_bytes(b"copied-python")
        return subprocess.CompletedProcess(args, 3, stdout="", stderr="")  # RC=3 (files copied + extras)

    monkeypatch.setattr(erm.subprocess, "run", _fake_robocopy)
    dest_copy = tmp_path / "robocopy_out"
    assert erm._copy_tree_fast(str(golden), str(dest_copy), exclude_runtime_artifacts=True) is True
    assert "/NC" in recorded_cmds[0] and "/NS" in recorded_cmds[0] and "/E" in recorded_cmds[0]

    # Verify create_project_runtime stages into .runtime.provisioning_<pid> before atomic rename,
    # And interrupted provisioning leaves no half-copied .runtime directory
    monkeypatch.undo()
    manager = erm.PythonRuntimeManager(runtime_dir=str(tmp_path / "golden"))
    monkeypatch.setattr(erm, "_is_python_version", lambda p, _v: Path(p).is_file())
    monkeypatch.setattr(erm, "_has_build_support", lambda *_a: True)
    monkeypatch.setattr(manager, "_has_modules", lambda *_a: True)

    project_dir = tmp_path / "NewGame"
    target_runtime = project_dir / ".runtime" / "python313"
    observed_staging_dirs: list[Path] = []

    def _spy_relocate(py_exe: str, _final_py: str) -> None:
        observed_staging_dirs.append(Path(py_exe).parents[1 if sys.platform == "win32" else 2])
        if not hasattr(_spy_relocate, "failed_once"):
            _spy_relocate.failed_once = True  # type: ignore[attr-defined]
            raise OSError("interrupted mid-provisioning")

    monkeypatch.setattr(manager, "_relocate_runtime_scripts", _spy_relocate)

    # Attempt 1 fails mid-flight -> .runtime must not exist
    with pytest.raises(erm.PythonRuntimeError, match="interrupted mid-provisioning"):
        manager.create_project_runtime(str(target_runtime))
    assert not (project_dir / ".runtime").exists()
    assert not list(project_dir.glob(".runtime.provisioning_*"))
    assert observed_staging_dirs[0].name == f".runtime.provisioning_{os.getpid()}"

    # Attempt 2 succeeds -> atomically published to .runtime/python313
    result_py = manager.create_project_runtime(str(target_runtime))
    assert Path(result_py).is_file()
    assert not list(project_dir.glob(".runtime.provisioning_*"))


def test_install_wheel_direct_generates_inx_and_infernux_editor_console_scripts(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import model.project_model as pm

    monkeypatch.setattr(pm, "wheel_platform_compatible", lambda _w: True)
    monkeypatch.setattr(pm, "validate_wheel_identity", lambda _w: None)

    wheel_path = tmp_path / "infernux-0.4.8-cp313-cp313-win_amd64.whl"
    with zipfile.ZipFile(wheel_path, "w") as zf:
        zf.writestr("infernux/__init__.py", "__version__ = '0.4.8'\n")
        zf.writestr("infernux/plugins/cli.py", "def main(): return 0\n")
        zf.writestr("infernux_editor.py", "def main(): return 0\n")
        dist = "infernux-0.4.8.dist-info/"
        zf.writestr(dist + "METADATA", "Metadata-Version: 2.1\nName: infernux\nVersion: 0.4.8\n")
        zf.writestr(dist + "WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: cp313-cp313-win_amd64\n")
        zf.writestr(
            dist + "entry_points.txt",
            "[console_scripts]\ninx = infernux.plugins.cli:main\ninfernux-editor = infernux_editor:main\n",
        )
        zf.writestr(dist + "RECORD", "")

    runtime_root = tmp_path / ".runtime" / "python313"
    if sys.platform == "win32":
        site_packages = runtime_root / "Lib" / "site-packages"
        py_exe = runtime_root / "python.exe"
        scripts_dir = runtime_root / "Scripts"
        suffix = ".exe"
    else:
        site_packages = runtime_root / "lib" / "python3.13" / "site-packages"
        py_exe = runtime_root / "bin" / "python"
        scripts_dir = runtime_root / "bin"
        suffix = ""
    py_exe.parent.mkdir(parents=True, exist_ok=True)
    py_exe.write_bytes(b"python")

    pm._install_wheel_direct(str(wheel_path), str(site_packages), "infernux", python_exe=str(py_exe))

    assert (scripts_dir / f"inx{suffix}").is_file()
    assert (scripts_dir / f"infernux-editor{suffix}").is_file()
    record_text = (site_packages / "infernux-0.4.8.dist-info" / "RECORD").read_text(encoding="utf-8")
    assert f"inx{suffix}" in record_text
    assert f"infernux-editor{suffix}" in record_text


def test_upgrade_project_engine_async_preserves_user_packages_preflights_plugins_and_rolls_back(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import model.project_model as pm
    from project_python_runtime import project_runtime_directory, write_project_python_version
    from version_manager import VersionManager

    project = tmp_path / "UpgradeGame"
    (project / "Assets").mkdir(parents=True)
    (project / "ProjectSettings").mkdir(parents=True)
    VersionManager.write_project_version(str(project), "0.4.3")
    write_project_python_version(project, "3.13")
    (project / "ProjectSettings" / "requirements.txt").write_text(
        "# Authored dependencies\npyyaml>=6.0\n",
        encoding="utf-8",
    )

    # Populate old .runtime with a user-installed package (httpx==0.27.2) not in golden runtime.
    old_rt = Path(project_runtime_directory(project, "3.13"))
    old_site = old_rt / ("Lib/site-packages" if sys.platform == "win32" else "lib/python3.13/site-packages")
    (old_site / "httpx-0.27.2.dist-info").mkdir(parents=True)
    (old_site / "httpx-0.27.2.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: httpx\nVersion: 0.27.2\n",
        encoding="utf-8",
    )
    (old_site / "numpy-2.1.0.dist-info").mkdir(parents=True)
    (old_site / "numpy-2.1.0.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: numpy\nVersion: 2.1.0\n",
        encoding="utf-8",
    )
    (old_rt / "sentinel.txt").write_text("original-runtime", encoding="utf-8")

    wheel_050 = tmp_path / "infernux-0.5.0-cp313-cp313-win_amd64.whl"
    with zipfile.ZipFile(wheel_050, "w") as zf:
        zf.writestr("infernux/__init__.py", "")
        zf.writestr("infernux-0.5.0.dist-info/METADATA", "Metadata-Version: 2.1\nName: infernux\nVersion: 0.5.0\n")
        zf.writestr("infernux-0.5.0.dist-info/WHEEL", "Wheel-Version: 1.0\nTag: cp313-cp313-win_amd64\n")
        zf.writestr("infernux-0.5.0.dist-info/RECORD", "")

    vm = SimpleNamespace(
        read_project_version=VersionManager.read_project_version,
        write_project_version=VersionManager.write_project_version,
        python_version_for_engine=lambda v: "3.13",
        is_installed=lambda v, p=None: v == "0.5.0" and p == "3.13",
        get_wheel_path=lambda v, p=None: str(wheel_050),
    )

    class _FakeRuntimeManager:
        def private_runtime_root(self, _ver: str) -> str:
            golden = tmp_path / "golden_rt" / "python313"
            gsite = golden / ("Lib/site-packages" if sys.platform == "win32" else "lib/python3.13/site-packages")
            (gsite / "numpy-2.1.0.dist-info").mkdir(parents=True, exist_ok=True)
            (gsite / "numpy-2.1.0.dist-info" / "METADATA").write_text(
                "Metadata-Version: 2.1\nName: numpy\nVersion: 2.1.0\n",
                encoding="utf-8",
            )
            return str(golden)

        def create_project_runtime(self, dest: str, *, version: str, on_status=None) -> str:
            assert ".runtime.upgrade_staging" in dest
            py = Path(dest) / ("python.exe" if sys.platform == "win32" else "bin/python")
            py.parent.mkdir(parents=True, exist_ok=True)
            py.write_bytes(b"upgraded-python")
            return str(py)

        def _relocate_runtime_scripts(self, *_args) -> None:
            pass

    monkeypatch.setattr(pm, "is_frozen", lambda: True)
    monkeypatch.setattr(pm, "wheel_platform_compatible", lambda _w: True)
    monkeypatch.setattr(pm, "validate_wheel_identity", lambda _w: None)
    monkeypatch.setattr(pm.ProjectModel, "validate_python_runtime", staticmethod(lambda _py: None))

    reinstalled_batches: list[list[str]] = []
    fail_reinstall = [False]

    def _fake_run_hidden(args: list[str], *, timeout: int):
        if args[1:4] == ["-m", "pip", "install"]:
            if fail_reinstall[0]:
                raise RuntimeError("simulated pip network error during upgrade")
            reinstalled_batches.append(args)
        return subprocess.CompletedProcess(args, 0, stdout="OK", stderr="")

    monkeypatch.setattr(pm, "_run_hidden", _fake_run_hidden)
    model = pm.ProjectModel(None, version_manager=vm, runtime_manager=_FakeRuntimeManager())

    # 1) Incompatible plugin preflight blocks upgrade before mutating runtime or version pin
    (project / "ProjectSettings" / "InxPlugins.json").write_text(
        json.dumps(
            {
                "$schema": "infernux.plugin_registry",
                "packages": [],
                "installed": [
                    {
                        "reference": "studio/legacy-plugin",
                        "enabled": True,
                        "engine": ">=0.4,<0.5",
                        "python_requirements": [{"requirement": "rich>=13.0"}],
                    }
                ],
                "python_installs": [],
                "python_dependencies": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="studio/legacy-plugin"):
        model.upgrade_project_engine_async(str(project), "0.5.0").result(timeout=10)
    assert VersionManager.read_project_version(str(project)) == "0.4.3"
    assert (old_rt / "sentinel.txt").read_text(encoding="utf-8") == "original-runtime"

    # 2) Compatible plugin, but pip reinstall fails -> atomic rollback preserves old .runtime
    (project / "ProjectSettings" / "InxPlugins.json").write_text(
        json.dumps(
            {
                "$schema": "infernux.plugin_registry",
                "packages": [],
                "installed": [
                    {
                        "reference": "studio/compatible-plugin",
                        "enabled": True,
                        "engine": ">=0.4,<0.6",
                        "python_requirements": [{"requirement": "rich>=13.0"}],
                    }
                ],
                "python_installs": [],
                "python_dependencies": [],
            }
        ),
        encoding="utf-8",
    )
    fail_reinstall[0] = True
    with pytest.raises(RuntimeError, match="simulated pip network error"):
        model.upgrade_project_engine_async(str(project), "0.5.0").result(timeout=10)
    assert VersionManager.read_project_version(str(project)) == "0.4.3"
    assert (old_rt / "sentinel.txt").read_text(encoding="utf-8") == "original-runtime"
    assert not (project / ".runtime.upgrade_staging").exists()
    assert not (project / ".runtime.backup").exists()

    # A successful upgrade installs the required packages and publishes the staged runtime.
    fail_reinstall[0] = False
    upgraded_dir = model.upgrade_project_engine_async(str(project), "0.5.0").result(timeout=10)
    assert upgraded_dir == str(project)
    assert VersionManager.read_project_version(str(project)) == "0.5.0"
    assert len(reinstalled_batches) == 1
    pip_cmd = reinstalled_batches[0]
    assert "pyyaml>=6.0" in pip_cmd
    assert "rich>=13.0" in pip_cmd
    assert "httpx==0.27.2" in pip_cmd
    assert not any(arg.startswith("numpy") for arg in pip_cmd)
    assert not (old_rt / "sentinel.txt").exists()
    assert not (project / ".runtime.upgrade_staging").exists()
    assert not (project / ".runtime.backup").exists()


def test_plugin_download_reference_preserves_dependencies(tmp_path: Path, monkeypatch) -> None:
    from infernux.plugins.manager import PluginManager
    from infernux.plugins.package import InxPackage, InxPackagePreview

    project = tmp_path / "PluginDepsProject"
    (project / "Assets").mkdir(parents=True)
    (project / "ProjectSettings").mkdir(parents=True)
    monkeypatch.setenv("INFERNUX_SHARED_DATA_ROOT", str(tmp_path / "shared"))

    manager = PluginManager(str(project), installation_only=True)
    manager.registry.add_package(
        "studio/dependent-pack",
        name="Dependent Pack",
        version="1.0.0",
        engine="",
        dependencies=("studio/base-pack",),
        source={"type": "url", "location": "https://example.invalid/dependent-pack.inxpkg"},
    )

    fake_pkg = tmp_path / "downloaded.inxpkg"
    fake_pkg.write_bytes(b"fake-inxpkg")
    preview = InxPackagePreview(
        str(fake_pkg),
        {
            "reference": "studio/dependent-pack",
            "name": "Dependent Pack",
            "version": "1.0.0",
            "engine": "",
            "intro": "Updated intro",
            "intros": {},
            "pages": [],
            "category": "Tools",
            "control_guid": "a" * 32,
            "files": [],
        },
        (),
    )
    monkeypatch.setattr(
        manager,
        "_materialize_source",
        lambda *_a, **_kw: (str(fake_pkg), {"type": "url", "location": "https://example.invalid/dependent-pack.inxpkg"}),
    )
    monkeypatch.setattr(InxPackage, "inspect", staticmethod(lambda _p: preview))

    manager.download_reference("studio/dependent-pack", force=True)
    updated_record = manager.registry.find("studio/dependent-pack")
    assert updated_record is not None
    assert updated_record["dependencies"] == ["studio/base-pack"]


def test_manager_python_posix_executable_and_source_mode_venv_selection(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from infernux.engine.python_abi import PYTHON_RUNTIME_DIRECTORY
    from infernux.plugins.manager import PluginManager
    from hub_utils import HubLaunchContext
    from model.project_model import ProjectModel
    from project_python_runtime import write_project_python_version
    from viewmodel.control_pane_viewmodel import LaunchPreparationWorker

    project = tmp_path / "PosixAndVenvProject"
    (project / "Assets").mkdir(parents=True)
    (project / "ProjectSettings").mkdir(parents=True)
    write_project_python_version(project, f"{sys.version_info.major}.{sys.version_info.minor}")

    manager = PluginManager(str(project), installation_only=True)
    posix_py = project / ".runtime" / PYTHON_RUNTIME_DIRECTORY / "bin" / "python"
    posix_py.parent.mkdir(parents=True, exist_ok=True)
    posix_py.write_bytes(b"#!/bin/sh\n")
    monkeypatch.setattr("infernux.plugins._manager_python.os.name", "posix")
    assert manager._project_python_executable() == str(posix_py)
    monkeypatch.undo()

    # Remove .runtime so SOURCE mode checks .venv first:
    shutil.rmtree(project / ".runtime")
    venv_py = Path(ProjectModel._get_project_python(str(project)))
    venv_py.parent.mkdir(parents=True, exist_ok=True)
    venv_py.write_bytes(b"venv-python")

    model = ProjectModel(None)
    worker = LaunchPreparationWorker(model, None, str(project), launch_context=HubLaunchContext.SOURCE)
    results: list[str] = []
    errors: list[str] = []
    worker.finished.connect(results.append)
    worker.error.connect(errors.append)
    worker.run()
    assert errors == []
    assert results == [str(venv_py)]
    project_lock.remove_lock(project_lock.lock_path(str(project)), worker.lock_token)


def test_chinese_project_ini_discovery_skips_desktop_and_imgui_ini_and_manifest_utf8(
    tmp_path: Path,
) -> None:
    from project_paths import inspect_existing_project

    project = tmp_path / "我的3N游戏项目"
    (project / "Assets").mkdir(parents=True)
    (project / "ProjectSettings").mkdir(parents=True)

    # Windows Explorer writes UTF-16LE desktop.ini; Dear ImGui writes imgui.ini.
    # Both sort ASCII-alphabetically before Chinese characters ('d'=100, 'i'=105 < '我'=25105)
    (project / "desktop.ini").write_bytes("[.ShellClassInfo]\r\nLocalizedResourceName=@shell32.dll\r\n".encode("utf-16"))
    (project / "imgui.ini").write_text("[Window][Project]\nPos=10,10\nname = WrongImGuiName\n", encoding="utf-8")
    (project / "我的3N游戏项目.ini").write_text(
        "[Project]\nname = 熔炉神经渲染示例\npath = .\n",
        encoding="utf-8",
    )

    info = inspect_existing_project(str(project))
    assert info.name == "熔炉神经渲染示例"

    # ProjectSettings/Project.json takes top priority when present:
    (project / "ProjectSettings" / "Project.json").write_text(
        json.dumps({"name": "熔炉3N正式版"}, ensure_ascii=False),
        encoding="utf-8",
    )
    assert inspect_existing_project(str(project)).name == "熔炉3N正式版"

    # Verify InfernuxPlayerLauncher.manifest enables Windows UTF-8 activeCodePage:
    manifest_path = REPO_ROOT / "cpp" / "apps" / "player" / "InfernuxPlayerLauncher.manifest"
    tree = ET.parse(manifest_path)
    ns = {"ws2019": "http://schemas.microsoft.com/SMI/2019/WindowsSettings"}
    codepage = tree.getroot().find(".//ws2019:activeCodePage", ns)
    assert codepage is not None and (codepage.text or "").strip() == "UTF-8"


# Installer scope and Windows launch integrity


def test_dual_scope_installer_defaults_to_per_user_and_supports_all_users(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import build_hub
    import installer_gui
    from installer import install_python_runtime

    # 1) Verify build_hub._build_installer does not add --windows-uac-admin:
    source = tmp_path / "src"
    build = tmp_path / "build"
    pkg = tmp_path / "pkg"
    hub_dir = pkg / "hub"
    (hub_dir / "InfernuxHubData" / "runtime").mkdir(parents=True)
    exe_name = "Infernux Hub.exe" if os.name == "nt" else "Infernux Hub"
    (hub_dir / exe_name).write_bytes(b"hub")
    with zipfile.ZipFile(hub_dir / "InfernuxHubData" / "runtime" / "runtime_bundle.zip", "w", zipfile.ZIP_LZMA) as zf:
        zf.writestr("python313/python.exe", b"py")

    captured_nuitka: list[list[str]] = []
    installer_name = "InfernuxHubInstaller.exe" if os.name == "nt" else "InfernuxHubInstaller"
    monkeypatch.setattr(build_hub, "_common_nuitka_command", lambda *_a, **_kw: ["nuitka"])
    monkeypatch.setattr(
        build_hub,
        "_run",
        lambda cmd, **_kw: (captured_nuitka.append(list(cmd)), (build / "nuitka").mkdir(parents=True, exist_ok=True), (build / "nuitka" / installer_name).write_bytes(b"inst")),
    )
    monkeypatch.setattr(build_hub, "_validate_msvc_reports", lambda *_a: [])
    monkeypatch.setattr(build_hub, "_validate_windows_pe", lambda *_a: None)
    monkeypatch.setattr(build_hub, "_project_version", lambda *_a: "0.4.8-3")
    monkeypatch.setattr(build_hub, "_project_engine_release", lambda *_a: "0.4.8-v3")

    build_hub._build_installer(source, build, pkg, release_dir=tmp_path / "rel", build_env={})
    assert "--windows-uac-admin" not in captured_nuitka[0]

    # 2) Verify Per-User vs --all-users paths & elevation trigger on Windows:
    monkeypatch.setattr(installer_gui.sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", r"C:\Users\Alice\AppData\Local")
    monkeypatch.setenv("ProgramFiles", r"C:\Program Files")
    monkeypatch.setenv("ProgramData", r"C:\ProgramData")

    # Changing sys.platform does not switch the host's os.path implementation.
    for directory, all_users, expected in (
        (installer_gui._default_install_dir, False, r"C:\Users\Alice\AppData\Local\Programs\Infernux Hub"),
        (installer_gui._default_data_dir, False, r"C:\Users\Alice\AppData\Local\InfernuxHubData"),
        (installer_gui._default_install_dir, True, r"C:\Program Files\Infernux Hub"),
        (installer_gui._default_data_dir, True, r"C:\ProgramData\InfernuxHubData"),
    ):
        assert str(PureWindowsPath(directory(all_users=all_users))) == expected

    elevated_calls: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(installer_gui, "is_process_elevated", lambda: False)
    monkeypatch.setattr(
        installer_gui,
        "relaunch_elevated",
        lambda exe, args, cwd=None: elevated_calls.append((str(exe), list(args))),
    )
    # A per-user install does not request elevation.
    assert installer_gui.ensure_installer_scope_elevation(False, []) is False
    assert elevated_calls == []
    # --all-users mode when non-admin re-launches elevated via ShellExecuteW("runas"):
    assert installer_gui.ensure_installer_scope_elevation(True, ["--all-users"]) is True
    assert len(elevated_calls) == 1
    assert "--all-users" in elevated_calls[0][1]

    # 3) Verify --all-users shared storage grants Builtin\Users (*S-1-5-32-545:(OI)(CI)M) via icacls:
    monkeypatch.setattr(install_python_runtime.sys, "platform", "win32")
    monkeypatch.setenv("SystemRoot", str(tmp_path / "Windows"))
    icacls_calls: list[list[str]] = []
    monkeypatch.setattr(
        install_python_runtime.subprocess,
        "run",
        lambda cmd, **_kw: icacls_calls.append(list(cmd)) or SimpleNamespace(stdout=""),
    )
    monkeypatch.setattr(install_python_runtime, "restore_windows_inherited_access_tree", lambda _r: None)
    monkeypatch.setattr(install_python_runtime, "clear_windows_readonly_tree", lambda _r: None)

    machine_app = tmp_path / "MachineHub"
    machine_data = tmp_path / "ProgramData" / "InfernuxHubData"
    installer_gui.write_install_marker(str(machine_app), scope="machine", data_root=str(machine_data))
    shared_path = install_python_runtime.prepare_shared_storage(str(machine_app), all_users=True)
    assert Path(shared_path) == (machine_data / "Shared").resolve()
    assert len(icacls_calls) == 1
    assert "*S-1-5-32-545:(OI)(CI)M" in icacls_calls[0]


def test_launch_deelevated_medium_il_and_elevated_shell_token_fallbacks(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import deelevate
    import hub_updater
    import installer_gui

    assert installer_gui.launch_deelevated is deelevate.launch_deelevated
    assert hub_updater.launch_deelevated is deelevate.launch_deelevated

    fake_hub = tmp_path / "Infernux Hub.exe"
    fake_hub.write_bytes(b"MZ")
    monkeypatch.setattr(deelevate.sys, "platform", "win32")

    # Case 1: Already Medium IL -> direct detached Popen without touching shell tokens.
    popen_calls: list[tuple[list[str], str]] = []
    monkeypatch.setattr(deelevate, "is_process_elevated", lambda: False)
    monkeypatch.setattr(
        deelevate.subprocess,
        "Popen",
        lambda cmd, cwd=None, **_kw: popen_calls.append((list(cmd), str(cwd))) or SimpleNamespace(pid=7001),
    )
    assert deelevate.launch_deelevated(fake_hub, ["--from-installer"], cwd=tmp_path) == 7001
    assert popen_calls == [([str(fake_hub.resolve()), "--from-installer"], str(tmp_path.resolve()))]

    # Case 2: Running Elevated (High IL) -> uses Explorer shell token duplication
    monkeypatch.setattr(deelevate, "is_process_elevated", lambda: True)
    shell_token_calls: list[tuple[str, list[str], str]] = []
    monkeypatch.setattr(
        deelevate,
        "_launch_via_shell_token_win32",
        lambda exe, args, cwd: shell_token_calls.append((exe, list(args), cwd)) or 8002,
    )
    assert deelevate.launch_deelevated(fake_hub, cwd=tmp_path) == 8002
    assert len(shell_token_calls) == 1

    # Case 3: Running Elevated & Explorer shell window unavailable -> falls back to COM IShellDispatch2
    def _fail_shell_token(*_args):
        raise OSError("GetShellWindow returned NULL")

    com_calls: list[tuple[str, list[str], str]] = []
    monkeypatch.setattr(deelevate, "_launch_via_shell_token_win32", _fail_shell_token)
    monkeypatch.setattr(
        deelevate,
        "_launch_via_com_shell_dispatch_win32",
        lambda exe, args, cwd: com_calls.append((exe, list(args), cwd)),
    )
    assert deelevate.launch_deelevated(fake_hub, cwd=tmp_path) is None
    assert len(com_calls) == 1
