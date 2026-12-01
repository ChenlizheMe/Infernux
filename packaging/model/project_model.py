import os
import csv
import hashlib
import importlib.metadata
import ntpath
import sys
import json
import subprocess
import shutil
import threading
import zipfile
import uuid
import runpy
import sysconfig
from concurrent.futures import Future
from pathlib import Path

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version

from hub_utils import is_frozen, merge_child_env_utf8, replace_path
from hub_utils import write_project_lock, remove_project_lock
from hub_utils import remove_directory_tree as _remove_tree
from project_paths import inspect_existing_project, new_project_target
from project_python_runtime import (
    project_runtime_directory,
    project_runtime_executable,
    project_runtime_exists,
    project_runtime_settings_path,
    project_venv_executable,
    read_project_python_version,
    write_project_python_version,
)
from python_runtime_catalog import PythonRuntimeId
from python_runtime import PythonRuntimeError, PythonRuntimeManager
from python_execution import prepare_private_runtime_paths, python_executable_path
from runtime_requirements import runtime_package_specs
from runtime_script_relocation import RELOCATE_RUNTIME_SCRIPTS
from version_manager import release_update_kind, wheel_platform_compatible, wheel_python_version, wheel_release
from wheel_identity import validate_wheel_identity
from engine_wheel import read_project_template, runtime_package_script

# Suppress console windows for all child processes on Windows
_NO_WINDOW: int = 0x08000000 if sys.platform == "win32" else 0

def _project_python_version(project_dir: str) -> str:
    return read_project_python_version(project_dir)


def source_engine_version() -> str:
    """Read the source release identity without importing the native engine."""
    engine_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    return runpy.run_path(os.path.join(engine_root, "python", "infernux", "version.py"))["ENGINE_RELEASE"]


def _write_json_document(path: str, document: dict, *, indent: int = 2) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        json.dump(document, stream, ensure_ascii=False, indent=indent, sort_keys=True)
        stream.write("\n")


def _write_asset_identity_meta(path: str, guid: str, resource_type: str, *, project_root: str) -> None:
    """Seed an asset identity before the first AssetDatabase scan.

    The first AssetDatabase scan fills the derived metadata while preserving
    this GUID, so generated references are valid from frame zero.
    """
    _write_json_document(
        path + ".meta",
        {
            "metadata": {
                "file_path": {"type": "string", "value": os.path.relpath(path, project_root).replace("\\", "/")},
                "guid": {"type": "string", "value": guid},
                "resource_type": {
                    "type": "enum infernux::ResourceType",
                    "value": resource_type,
                },
            }
        },
        indent=4,
    )


def _read_source_project_template(name: str) -> bytes:
    engine_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    path = os.path.join(engine_root, "python", "infernux", "templates", "project", name)
    try:
        with open(path, "rb") as stream:
            return stream.read()
    except OSError as exc:
        raise RuntimeError(f"Required Infernux project template is unavailable: {name}") from exc


def _create_default_project_content(
    staging_dir: str,
    project_name: str,
    *,
    read_template=None,
) -> None:
    """Publish the selected engine's minimal URP-style project template."""
    read_template = read_template or _read_source_project_template
    assets_dir = os.path.join(staging_dir, "Assets")
    for folder in ("Scenes", "Settings"):
        os.makedirs(os.path.join(assets_dir, folder), exist_ok=True)

    scene_guid, bloom_guid, tone_guid, group_guid = (uuid.uuid4().hex for _ in range(4))
    replacements = {
        "@BLOOM_GUID@": bloom_guid,
        "@TONEMAPPING_GUID@": tone_guid,
        "@EFFECT_GROUP_GUID@": group_guid,
    }
    templates = (
        ("default_scene.json", "Scenes/SampleScene.scene", scene_guid, "DefaultText"),
        ("default_bloom.json", "Settings/Bloom.effect", bloom_guid, "RenderEffect"),
        ("default_tonemapping.json", "Settings/ACES Tone Mapping.effect", tone_guid, "RenderEffect"),
        ("default_effect_group.json", "Settings/Default Post Processing.effectgroup", group_guid, "RenderEffect"),
    )
    documents = {name: read_template(name) for name, *_ in templates}
    if all(content is None for content in documents.values()):
        # Older wheels let their own Editor bootstrap the initial scene. Do
        # not inject this Hub's newer scene/component serialization into them.
        return
    missing = [name for name, content in documents.items() if content is None]
    if missing:
        raise RuntimeError(f"Incomplete engine scene templates: {', '.join(missing)}")
    for template_name, relative, guid, resource_type in templates:
        text = documents[template_name].decode("utf-8")
        for token, value in replacements.items():
            text = text.replace(token, value)
        document = json.loads(text)
        path = os.path.join(assets_dir, *relative.split("/"))
        _write_json_document(path, document)
        _write_asset_identity_meta(path, guid, resource_type, project_root=staging_dir)

    _write_json_document(
        os.path.join(staging_dir, "ProjectSettings", "BuildSettings.json"),
        {
            "build_target": "", "debug_mode": False, "game_name": project_name,
            "icon_guid": "", "lto": True, "output_dir": "",
            "scene_guids": [scene_guid], "splash_items": [], "platform_options": {},
        },
    )


def _popen_kwargs(*, capture_output: bool = False) -> dict:
    """Common subprocess kwargs: suppress console window for child processes.

    When capture_output is True we collect stdout/stderr so the UI can show a
    meaningful failure message instead of hanging indefinitely.
    """
    kw: dict = {
        "stdin": subprocess.DEVNULL,
        "env": merge_child_env_utf8({
            "PYTHONDONTWRITEBYTECODE": "1",
            **({"PYTHONHOME": None, "PYTHONPATH": None, "PYTHONNOUSERSITE": "1", "PYTHONSAFEPATH": "1",
                "INFERNUX_NATIVE_MODULE_DIR": None, "INFERNUX_GPU_JIT_VENDOR_DIR": None} if is_frozen() else {}),
        }),
    }
    if capture_output:
        kw["stdout"] = subprocess.PIPE
        kw["stderr"] = subprocess.PIPE
        kw["text"] = True
        kw["encoding"] = "utf-8"
        kw["errors"] = "replace"
    else:
        kw["stdout"] = subprocess.DEVNULL
        kw["stderr"] = subprocess.DEVNULL
    if sys.platform == "win32":
        kw["creationflags"] = _NO_WINDOW
    return kw


def _run_hidden(args: list[str], *, timeout: int) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            args,
            executable=python_executable_path(args[0]),
            check=True,
            timeout=timeout,
            **_popen_kwargs(capture_output=True),
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"Command timed out after {timeout} s.\n{' '.join(args)}"
        ) from exc
    except subprocess.CalledProcessError as exc:
        details = _summarize_output(exc.stderr or exc.stdout)
        raise RuntimeError(
            f"Command failed (exit code {exc.returncode}).\n{' '.join(args)}\n{details}"
        ) from exc


def _summarize_output(output: str) -> str:
    text = (output or "").strip()
    if not text:
        return "No diagnostic output was produced."
    lines = text.splitlines()
    return "\n".join(lines[-20:])


def _wheel_install_fingerprint(wheel_path: str) -> str:
    try:
        with open(wheel_path, "rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError:
        return ""
    return f"{os.path.abspath(wheel_path)}\nsha256:{digest}\n"


def _project_wheel_marker(project_dir: str) -> str:
    runtime_name = ".runtime" if is_frozen() else ".venv"
    return os.path.join(project_dir, runtime_name, ".infernux-wheel")


def _distribution_files_present(site_packages: str, distribution_name: str) -> bool:
    if not os.path.isdir(site_packages):
        return False
    normalized = distribution_name.replace("-", "_").lower()
    dist_info_prefix = distribution_name.replace("_", "-").lower() + "-"
    names = os.listdir(site_packages)
    for name in names:
        lower_name = name.lower()
        if lower_name == normalized:
            return True
        if lower_name.startswith(dist_info_prefix) and lower_name.endswith(".dist-info"):
            return True
    return False


def _safe_wheel_member_path(name: str) -> str:
    normalized = name.replace("\\", "/")
    parts = [part for part in normalized.split("/") if part]
    if (not parts or normalized.startswith("/") or ntpath.splitdrive(normalized)[0]
            or any(part in {".", ".."} or ":" in part for part in parts)):
        raise ValueError(f"Unsafe wheel member path: {name!r}")
    return os.path.join(*parts)


def _wheel_target_relative_path(member_name: str) -> str:
    safe_name = _safe_wheel_member_path(member_name)
    if not safe_name:
        return ""
    parts = safe_name.split(os.sep)
    if len(parts) >= 3 and parts[0].endswith(".data") and parts[1] in {"purelib", "platlib"}:
        return os.path.join(*parts[2:])
    if len(parts) >= 2 and parts[0].endswith(".data"):
        return ""
    return safe_name


def _infer_scripts_and_python(site_packages: str, python_exe: str | None = None) -> tuple[Path, Path]:
    site_path = Path(site_packages).resolve()
    if python_exe:
        py_path = Path(python_exe).resolve()
        py_dir = py_path.parent
        if sys.platform == "win32":
            scripts = py_dir if py_dir.name.lower() == "scripts" else py_dir / "Scripts"
        else:
            scripts = py_dir if py_dir.name == "bin" else py_dir / "bin"
        return scripts, py_path

    if site_path.parent.name.lower() == "lib" and len(site_path.parents) >= 2:
        prefix = site_path.parents[1]
        scripts = prefix / "Scripts"
        venv_py = scripts / "python.exe"
        return scripts, (venv_py if venv_py.is_file() else prefix / "python.exe")
    if len(site_path.parents) >= 3 and site_path.parents[1].name == "lib":
        prefix = site_path.parents[2]
        scripts = prefix / "bin"
        return scripts, scripts / "python"

    scripts = site_path.parent / ("Scripts" if sys.platform == "win32" else "bin")
    return scripts, Path(sys.executable).resolve()


def _remove_installed_distribution(site_packages: str, distribution_name: str) -> None:
    normalized_package = distribution_name.replace("-", "_").lower()
    dist_info_prefix = distribution_name.replace("_", "-").lower() + "-"
    retired_entrances = (
        {"infernux.py", "infernux.pyi", "infernux-stubs"}
        if normalized_package == "infernux" else set()
    )
    names = os.listdir(site_packages)

    for name in names:
        lower_name = name.lower()
        if lower_name.startswith(dist_info_prefix) and lower_name.endswith(".dist-info"):
            record_file = Path(site_packages) / name / "RECORD"
            if record_file.is_file():
                try:
                    with record_file.open("r", encoding="utf-8", newline="") as stream:
                        for row in csv.reader(stream):
                            if not row or not row[0].startswith(".."):
                                continue
                            candidate = (Path(site_packages) / row[0]).resolve()
                            if candidate.is_file() and candidate.parent.name.lower() in {"scripts", "bin"}:
                                candidate.unlink(missing_ok=True)
                except OSError:
                    pass
        if lower_name == normalized_package or lower_name in retired_entrances or (
            lower_name.startswith(dist_info_prefix) and lower_name.endswith(".dist-info")
        ):
            path = os.path.join(site_packages, name)
            if os.path.isdir(path) and not os.path.islink(path):
                shutil.rmtree(path)
            else:
                os.remove(path)


def _generate_wheel_entry_points(
    site_packages: str,
    distribution_name: str,
    *,
    python_exe: str | None = None,
) -> list[str]:
    """Create console/GUI script launchers from unpacked wheel entry_points.txt."""
    dist_info_prefix = distribution_name.replace("_", "-").lower() + "-"
    site_path = Path(site_packages).resolve()
    dist_infos = [
        item
        for item in sorted(site_path.glob("*.dist-info"))
        if item.name.replace("_", "-").lower().startswith(dist_info_prefix)
    ]
    if not dist_infos:
        return []

    scripts_dir, target_python = _infer_scripts_and_python(site_packages, python_exe)
    created: list[str] = []

    for info in dist_infos:
        distribution = importlib.metadata.Distribution.at(info)
        entries = [
            entry
            for entry in distribution.entry_points
            if entry.group in {"console_scripts", "gui_scripts"}
        ]
        if not entries:
            continue

        # Prefer in-process distlib ScriptMaker (fast, works even for offline/mock prefixes).
        try:
            import shlex
            from pip._vendor.distlib.scripts import ScriptMaker, enquote_executable

            class _WheelScriptMaker(ScriptMaker):
                def _build_shebang(self, executable, post_interp):
                    if os.name == "nt":
                        return super()._build_shebang(executable, post_interp)
                    return (
                        b"#!/bin/sh\n'''exec' "
                        + executable
                        + post_interp
                        + b' "$0" "$@"\n'
                        + b"' '''\n"
                    )

            scripts_dir.mkdir(parents=True, exist_ok=True)
            record = info / "RECORD"
            rows = (
                list(csv.reader(record.open(encoding="utf-8", newline="")))
                if record.is_file()
                else []
            )
            rewritten: dict[str, list[str]] = {}
            maker = _WheelScriptMaker(None, str(scripts_dir))
            py_target = str(target_python)
            maker.executable = (
                enquote_executable(py_target) if os.name == "nt" else shlex.quote(py_target)
            )
            maker.clobber = True
            maker.variants = {""}
            maker.set_mode = True
            for entry in entries:
                if Path(entry.name).name != entry.name or any(c in entry.name for c in "/\\:"):
                    raise ValueError(f"Invalid wheel entry point name: {entry.name!r}")
                outputs = maker.make(
                    f"{entry.name} = {entry.value}",
                    {"gui": entry.group == "gui_scripts"},
                )
                for output in outputs:
                    out_path = Path(output)
                    created.append(str(out_path))
                    rel = os.path.relpath(out_path, site_path).replace(os.sep, "/")
                    rewritten[rel] = [rel, "", str(out_path.stat().st_size)]
            rows = [row for row in rows if row and row[0].replace("\\", "/") not in rewritten]
            rows.extend(rewritten.values())
            with record.open("w", encoding="utf-8", newline="") as stream:
                csv.writer(stream, lineterminator="\n").writerows(rows)
            continue
        except ImportError:
            pass

        # Frozen Hub fallback: execute RELOCATE_RUNTIME_SCRIPTS inside the target runtime.
        if target_python.is_file():
            _run_hidden(
                [
                    str(target_python),
                    "-I",
                    "-c",
                    RELOCATE_RUNTIME_SCRIPTS,
                    python_executable_path(str(target_python)),
                    distribution_name,
                ],
                timeout=120,
            )
            for entry in entries:
                suffix = ".exe" if sys.platform == "win32" else ""
                candidate = scripts_dir / f"{entry.name}{suffix}"
                if candidate.is_file():
                    created.append(str(candidate))
    return created


def _install_wheel_direct(
    wheel_path: str,
    site_packages: str,
    distribution_name: str,
    *,
    python_exe: str | None = None,
) -> None:
    # This path deliberately bypasses pip, so it must retain pip's platform
    # and metadata checks before removing a working project installation.
    if not wheel_platform_compatible(wheel_path):
        raise ValueError(f"Wheel is not compatible with this platform: {os.path.basename(wheel_path)}")
    validate_wheel_identity(wheel_path)
    with zipfile.ZipFile(wheel_path) as archive:
        for member in archive.infolist():
            _wheel_target_relative_path(member.filename)
        corrupt = archive.testzip()
        if corrupt:
            raise ValueError(f"Corrupted wheel member: {corrupt}")
    os.makedirs(site_packages, exist_ok=True)
    _remove_installed_distribution(site_packages, distribution_name)

    try:
        with zipfile.ZipFile(wheel_path) as wheel:
            for member in wheel.infolist():
                target_relative = _wheel_target_relative_path(member.filename)
                if not target_relative:
                    continue
                target_path = os.path.join(site_packages, target_relative)
                if member.is_dir():
                    os.makedirs(target_path, exist_ok=True)
                    continue
                os.makedirs(os.path.dirname(target_path), exist_ok=True)
                with wheel.open(member) as src, open(target_path, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
        _generate_wheel_entry_points(site_packages, distribution_name, python_exe=python_exe)
    except (OSError, zipfile.BadZipFile) as exc:
        raise RuntimeError(
            f"Failed to install the Infernux wheel into the project runtime.\n{wheel_path}\n{exc}"
        ) from exc


class ProjectModel:
    def __init__(self, db, version_manager=None, runtime_manager=None):
        self.db = db
        self.version_manager = version_manager
        self.runtime_manager = runtime_manager or PythonRuntimeManager()

    def add_project(self, name: str, project_dir: str):
        """Register a fully initialized project directory in the Hub."""
        if self.db is None:
            return None
        return self.db.add_project(name, project_dir)

    def register_existing_project(self, project_dir: str):
        """Validate and register an existing project without modifying it."""
        info = inspect_existing_project(project_dir)
        if self.db is None:
            raise RuntimeError("Project registry is not available.")
        if self.db.find_project_by_path(info.path) is not None:
            raise RuntimeError(f"This project is already in Infernux Hub:\n{info.path}")
        record = self.db.add_project(info.name, info.path)
        if record is None:
            raise RuntimeError(f"Failed to add the project to Infernux Hub:\n{info.path}")
        return record, info

    def remove_project(self, project_id: str) -> bool:
        """Remove only the Hub registry entry; project files are untouched."""
        return bool(self.db is not None and self.db.remove_project(project_id))

    def change_engine_version(self, project_id: str, version: str) -> None:
        record = self.db.get_project(project_id)
        if record is None:
            raise RuntimeError("The project folder is unavailable.")
        self.replace_project_runtime(record.path, version)

    def _preflight_plugin_compatibility(self, project_dir: str, target_version: str) -> None:
        """Verify enabled plugins in InxPlugins.json support the target engine release."""
        registry_path = Path(project_dir) / "ProjectSettings" / "InxPlugins.json"
        if not registry_path.is_file():
            return
        try:
            document = json.loads(registry_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Project plugin registry is unreadable: {registry_path}") from exc
        if not isinstance(document, dict):
            return
        compat_raw = target_version.split("-", 1)[0].split("+", 1)[0]
        try:
            target_compat = Version(compat_raw)
        except ValueError:
            return
        incompatible: list[str] = []
        for record in document.get("installed", ()):
            if not isinstance(record, dict) or not record.get("enabled", True):
                continue
            spec_text = str(record.get("engine", "") or "").strip()
            if not spec_text:
                continue
            try:
                spec = SpecifierSet(spec_text)
            except ValueError:
                continue
            if target_compat not in spec:
                ref = str(record.get("reference") or record.get("name") or "unknown")
                incompatible.append(f"{ref} (requires Infernux {spec_text})")
        if incompatible:
            joined = ", ".join(incompatible)
            raise RuntimeError(
                f"Installed plugins are incompatible with Infernux {target_version}: {joined}"
            )

    @staticmethod
    def _scan_dist_info_packages(site_packages: str | Path) -> dict[str, tuple[str, str]]:
        """Return ``{canonical_name: (version, install_spec)}`` for distributions in *site_packages*."""
        site_path = Path(site_packages)
        if not site_path.is_dir():
            return {}
        found: dict[str, tuple[str, str]] = {}
        for info in sorted(site_path.glob("*.dist-info")):
            try:
                dist = importlib.metadata.Distribution.at(info)
                raw_name = str(dist.metadata["Name"] or "").strip()
                version = str(dist.metadata["Version"] or "").strip()
                if not raw_name or not version:
                    continue
                canonical = canonicalize_name(raw_name)
                spec = f"{raw_name}=={version}"
                direct_url_file = info / "direct_url.json"
                if direct_url_file.is_file():
                    direct = json.loads(direct_url_file.read_text(encoding="utf-8"))
                    url = str(direct.get("url", "")).strip()
                    if url:
                        if "vcs_info" in direct and isinstance(direct["vcs_info"], dict):
                            vcs = direct["vcs_info"]
                            if vcs.get("vcs") and vcs.get("commit_id"):
                                spec = f"{vcs['vcs']}+{url}@{vcs['commit_id']}"
                            else:
                                spec = url
                        elif direct.get("dir_info", {}).get("editable") and url.startswith("file://"):
                            from urllib.parse import unquote, urlparse

                            parsed = urlparse(url)
                            local_path = unquote(parsed.path)
                            if sys.platform == "win32" and local_path.startswith("/") and len(local_path) > 2 and local_path[2] == ":":
                                local_path = local_path[1:]
                            spec = f"-e {local_path}"
                        else:
                            spec = url
                found[canonical] = (version, spec)
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return found

    def _golden_baseline_packages(self, python_version: str) -> dict[str, str]:
        baseline: dict[str, str] = {}
        if self.runtime_manager is not None and hasattr(self.runtime_manager, "private_runtime_root"):
            try:
                golden_root = Path(self.runtime_manager.private_runtime_root(python_version))
                if sys.platform == "win32":
                    golden_site = golden_root / "Lib" / "site-packages"
                else:
                    golden_site = golden_root / "lib" / PythonRuntimeId.parse(python_version).unix_library_stem / "site-packages"
                for name, (ver, _spec) in self._scan_dist_info_packages(golden_site).items():
                    baseline[name] = ver
            except Exception:
                pass
        return baseline

    def _snapshot_user_packages(self, project_dir: str, old_python_version: str) -> list[str]:
        """Collect user-installed third-party packages and authored/plugin Python requirements."""
        core_managed = {
            "infernux",
            "pip",
            "setuptools",
            "wheel",
            "packaging",
            "llvmlite",
            *(canonicalize_name(Requirement(pkg).name) for pkg, _ in runtime_package_specs()),
        }
        explicit_specs: list[str] = []
        explicit_names: set[str] = set()

        def _record_spec(raw_line: str) -> None:
            cleaned = raw_line.strip()
            if not cleaned or cleaned.startswith("#"):
                return
            if cleaned.startswith(("-r ", "--requirement ", "-c ", "--constraint ", "--")):
                return
            if cleaned.startswith(("-e ", "--editable ")):
                explicit_specs.append(cleaned)
                return
            try:
                req = Requirement(cleaned)
                cname = canonicalize_name(req.name)
                if cname == "infernux":
                    return
                if cname not in explicit_names:
                    explicit_names.add(cname)
                    explicit_specs.append(cleaned)
            except Exception:
                if cleaned not in explicit_specs:
                    explicit_specs.append(cleaned)

        req_file = Path(project_dir) / "ProjectSettings" / "requirements.txt"
        if req_file.is_file():
            try:
                for line in req_file.read_text(encoding="utf-8").splitlines():
                    _record_spec(line)
            except OSError:
                pass

        plugins_file = Path(project_dir) / "ProjectSettings" / "InxPlugins.json"
        if plugins_file.is_file():
            try:
                plugins_doc = json.loads(plugins_file.read_text(encoding="utf-8"))
                if isinstance(plugins_doc, dict):
                    for record in plugins_doc.get("installed", ()):
                        if isinstance(record, dict) and record.get("enabled", True):
                            for item in record.get("python_requirements", ()):
                                if isinstance(item, dict) and item.get("requirement"):
                                    _record_spec(str(item["requirement"]))
                                elif isinstance(item, str):
                                    _record_spec(item)
                    for dep in plugins_doc.get("python_dependencies", ()):
                        if not isinstance(dep, dict):
                            continue
                        for owner in dep.get("owners", ()):
                            if isinstance(owner, dict) and str(owner.get("reference", "")).startswith("@"):
                                for spec_val in owner.get("requirements", ()):
                                    _record_spec(str(spec_val))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                pass

        # Diff existing project site-packages against golden runtime baseline.
        try:
            old_runtime_dir = Path(project_runtime_directory(project_dir, old_python_version))
            if sys.platform == "win32":
                old_site = old_runtime_dir / "Lib" / "site-packages"
            else:
                old_site = (
                    old_runtime_dir
                    / "lib"
                    / PythonRuntimeId.parse(old_python_version).unix_library_stem
                    / "site-packages"
                )
            installed_map = self._scan_dist_info_packages(old_site)
            golden_map = self._golden_baseline_packages(old_python_version)
            for cname, (ver, spec) in installed_map.items():
                if cname in core_managed or cname in explicit_names:
                    continue
                if golden_map and golden_map.get(cname) == ver:
                    continue
                if not golden_map and cname in core_managed:
                    continue
                explicit_names.add(cname)
                explicit_specs.append(spec)
        except Exception:
            pass

        return explicit_specs

    def _reinstall_user_packages(
        self,
        python_exe: str,
        packages: list[str],
        *,
        on_status=None,
    ) -> None:
        if not packages or not os.path.isfile(python_exe):
            return
        if on_status:
            on_status(f"Restoring {len(packages)} project Python package(s)...")
        install_args: list[str] = [
            python_exe,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-input",
            "--no-warn-script-location",
        ]
        for spec in packages:
            if spec.startswith("-e "):
                install_args.extend(["-e", spec[3:].strip()])
            elif spec.startswith("--editable "):
                install_args.extend(["--editable", spec[len("--editable ") :].strip()])
            else:
                install_args.append(spec)
        _run_hidden(install_args, timeout=1800)

    def upgrade_project_engine_async(
        self,
        project_dir_or_id: str,
        version: str,
        *,
        on_status=None,
        on_complete=None,
        on_error=None,
    ) -> Future[str]:
        """Upgrade a project's engine runtime asynchronously on a worker thread."""
        future: Future[str] = Future()

        def _worker() -> None:
            if not future.set_running_or_notify_cancel():
                return
            try:
                target_dir = project_dir_or_id
                if not os.path.isdir(target_dir) and self.db is not None:
                    record = self.db.get_project(project_dir_or_id)
                    if record is None:
                        raise RuntimeError("The project folder is unavailable.")
                    target_dir = record.path
                self.replace_project_runtime(target_dir, version, on_status=on_status)
            except BaseException as exc:
                future.set_exception(exc)
                if on_error is not None:
                    on_error(exc)
                return
            future.set_result(target_dir)
            if on_complete is not None:
                on_complete(target_dir)

        thread = threading.Thread(
            target=_worker,
            name="InfernuxProjectEngineUpgrade",
            daemon=True,
        )
        thread.start()
        return future

    def replace_project_runtime(self, project_dir: str, version: str, *, on_status=None) -> None:
        """Upgrade or reinstall the selected engine into the project's runtime transactionally."""
        if not os.path.isdir(project_dir):
            raise RuntimeError("The project folder is unavailable.")
        manager = self.version_manager
        current = manager.read_project_version(project_dir)
        if current != version and (not current or not release_update_kind(current, version)):
            raise ValueError("Select a newer installed engine release.")
        python_version = manager.python_version_for_engine(version)
        if not python_version or not manager.is_installed(version, python_version):
            raise RuntimeError(f"Install Infernux {version} in Hub first.")
        wheel = manager.get_wheel_path(version, python_version)
        if not wheel:
            raise RuntimeError(f"Install Infernux {version} in Hub first.")
        validate_wheel_identity(wheel)
        self._preflight_plugin_compatibility(project_dir, version)

        token = uuid.uuid4().hex
        write_project_lock(project_dir, os.getpid(), token, "version-change", "preparing")
        try:
            old_python_version = read_project_python_version(project_dir)
            user_packages = self._snapshot_user_packages(project_dir, old_python_version)
            settings = project_runtime_settings_path(project_dir)
            previous_settings = settings.read_bytes()
            version_pin_path = Path(project_dir) / ".infernux-version"
            previous_pin = version_pin_path.read_bytes() if version_pin_path.is_file() else None
            abi_changed = old_python_version != python_version

            def _restore_pins() -> None:
                if abi_changed:
                    tmp_settings = settings.with_suffix(".json.tmp")
                    tmp_settings.write_bytes(previous_settings)
                    os.replace(tmp_settings, settings)
                if previous_pin is not None:
                    tmp_pin = version_pin_path.with_suffix(".tmp")
                    tmp_pin.write_bytes(previous_pin)
                    os.replace(tmp_pin, version_pin_path)

            live_runtime = Path(os.path.abspath(project_dir)) / ".runtime"
            staging_runtime = Path(os.path.abspath(project_dir)) / ".runtime.upgrade_staging"
            backup_runtime = Path(os.path.abspath(project_dir)) / ".runtime.backup"
            for leftover in (staging_runtime, backup_runtime):
                if leftover.exists():
                    _remove_tree(leftover)

            uses_default_provisioner = (
                is_frozen()
                and "_provision_project_runtime" not in self.__dict__
                and getattr(type(self), "_provision_project_runtime", None) is _DEFAULT_PROVISION_PROJECT_RUNTIME
            )

            if uses_default_provisioner:
                # Stage the entire upgraded runtime + wheel + user packages in .runtime.upgrade_staging
                # before touching the live .runtime directory.
                runtime_id = PythonRuntimeId.parse(python_version)
                staged_py_root = staging_runtime / runtime_id.directory_name
                final_py_root = live_runtime / runtime_id.directory_name
                final_python = os.path.join(
                    str(final_py_root),
                    "python.exe" if sys.platform == "win32" else os.path.join("bin", "python"),
                )
                try:
                    if on_status:
                        on_status("Staging upgraded Python runtime...")
                    try:
                        staged_python = self.runtime_manager.create_project_runtime(
                            str(staged_py_root),
                            version=python_version,
                            on_status=on_status,
                        )
                    except PythonRuntimeError as exc:
                        raise RuntimeError(str(exc)) from exc

                    staged_site = (
                        staged_py_root / "Lib" / "site-packages"
                        if sys.platform == "win32"
                        else staged_py_root / "lib" / runtime_id.unix_library_stem / "site-packages"
                    )
                    prepare_private_runtime_paths(staged_py_root)
                    if on_status:
                        on_status("Installing Infernux engine files...")
                    _install_wheel_direct(wheel, str(staged_site), "infernux", python_exe=staged_python)
                    self._reinstall_user_packages(staged_python, user_packages, on_status=on_status)
                    marker_file = staging_runtime / ".infernux-wheel"
                    marker_file.write_text(_wheel_install_fingerprint(wheel), encoding="utf-8", newline="\n")

                    if abi_changed:
                        write_project_python_version(project_dir, python_version)
                    manager.write_project_version(project_dir, version)

                    if on_status:
                        on_status("Activating upgraded project runtime...")
                    if live_runtime.exists():
                        replace_path(live_runtime, backup_runtime)
                    replace_path(staging_runtime, live_runtime)

                    if hasattr(self.runtime_manager, "_relocate_runtime_scripts"):
                        self.runtime_manager._relocate_runtime_scripts(final_python, final_python)
                    if on_status:
                        on_status("Validating project runtime...")
                    ProjectModel.validate_python_runtime(final_python)
                except BaseException:
                    if backup_runtime.exists():
                        if live_runtime.exists():
                            _remove_tree(live_runtime)
                        replace_path(backup_runtime, live_runtime)
                    if staging_runtime.exists():
                        _remove_tree(staging_runtime)
                    _restore_pins()
                    raise
                finally:
                    if backup_runtime.exists():
                        try:
                            _remove_tree(backup_runtime)
                        except OSError:
                            pass
            else:
                if abi_changed:
                    write_project_python_version(project_dir, python_version)
                try:
                    manager.write_project_version(project_dir, version)
                except BaseException:
                    _restore_pins()
                    raise
                if on_status:
                    on_status("Removing previous project runtime...")
                if live_runtime.exists():
                    replace_path(live_runtime, backup_runtime)
                try:
                    self._provision_project_runtime(project_dir, version, on_status=on_status)
                    target_py = self._get_project_python(project_dir)
                    if user_packages and os.path.isfile(target_py):
                        self._reinstall_user_packages(target_py, user_packages, on_status=on_status)
                except BaseException:
                    if live_runtime.exists():
                        _remove_tree(live_runtime)
                    if backup_runtime.exists():
                        replace_path(backup_runtime, live_runtime)
                    _restore_pins()
                    raise
                finally:
                    if backup_runtime.exists():
                        try:
                            _remove_tree(backup_runtime)
                        except OSError:
                            pass

            if on_status:
                on_status("Writing project editor settings...")
            self._create_vscode_workspace(project_dir)
        finally:
            remove_project_lock(project_dir, token)

    def relocate_project(self, project_id: str, project_dir: str):
        """Point an existing registry entry at a validated project directory."""
        if self.db is None or self.db.get_project(project_id) is None:
            raise RuntimeError("The selected project is no longer registered in Hub.")

        info = inspect_existing_project(project_dir)
        existing = self.db.find_project_by_path(info.path)
        if existing is not None and existing.project_id != project_id:
            raise RuntimeError(f"This project is already in Infernux Hub:\n{info.path}")

        record = self.db.relocate_project(project_id, info.name, info.path)
        if record is None:
            raise RuntimeError(f"Failed to relocate the project in Infernux Hub:\n{info.path}")
        return record, info

    def init_project_folder(
        self,
        project_name: str,
        project_path: str,
        engine_version: str = "",
        on_status=None,
    ) -> str:
        """Create a project transactionally and return its final directory."""
        if is_frozen():
            if not engine_version:
                raise RuntimeError(
                    "Select an installed Infernux version before creating a project."
                )
            if self.version_manager is None:
                raise RuntimeError("Infernux version manager is unavailable.")
            try:
                target_python_version = (
                    self.version_manager.python_version_for_engine(engine_version)
                )
            except ValueError as exc:
                raise RuntimeError(str(exc)) from exc
            if not target_python_version:
                raise RuntimeError(
                    f"Infernux {engine_version} is not installed in Hub."
                )
        else:
            current_version = source_engine_version()
            if engine_version and engine_version != current_version:
                raise RuntimeError(
                    f"The source engine is Infernux {current_version}, not {engine_version}. "
                    "Create and open projects with the exact same engine version."
                )
            engine_version = current_version
            target_python_version = (
                f"{sys.version_info.major}.{sys.version_info.minor}"
            )

        parent_dir, final_dir = new_project_target(project_path, project_name)
        if os.path.exists(final_dir):
            raise RuntimeError(f"Project directory already exists:\n{final_dir}")

        staging_dir = os.path.join(parent_dir, f".infernux-create-{uuid.uuid4().hex}")
        if on_status:
            on_status("Creating project folders...")
        os.makedirs(staging_dir)
        committed = False

        try:
            for subdir in ("ProjectSettings", "Assets"):
                os.makedirs(os.path.join(staging_dir, subdir))

            _create_default_project_content(
                staging_dir,
                project_name,
                read_template=lambda name: self._read_bundled_support_file(name, engine_version, required=False),
            )

            self._copy_bundled_project_gitignore(
                os.path.join(staging_dir, ".gitignore"),
                engine_version,
            )
            self._copy_bundled_project_gitattributes(
                os.path.join(staging_dir, ".gitattributes"),
                engine_version,
            )

            req_path = os.path.join(staging_dir, "ProjectSettings", "requirements.txt")
            self._copy_bundled_requirements(req_path, engine_version)

            ini_path = os.path.join(staging_dir, f"{project_name}.ini")
            with open(ini_path, "w", encoding="utf-8", newline="\n") as f:
                f.write("[Project]\n")
                f.write(f"name = {project_name}\n")
                f.write("path = .\n")
            _write_json_document(
                os.path.join(staging_dir, "ProjectSettings", "Project.json"),
                {"name": project_name},
            )

            if engine_version:
                from version_manager import VersionManager
                VersionManager.write_project_version(staging_dir, engine_version)
            write_project_python_version(staging_dir, target_python_version)

            if on_status:
                on_status("Finalizing project...")
            os.replace(staging_dir, final_dir)
            committed = True

            # Virtual environments can contain absolute paths and must be
            # created at their final location instead of being moved there.
            self._provision_project_runtime(final_dir, engine_version, on_status=on_status)

            self._install_default_libraries(final_dir, on_status=on_status)

            if on_status:
                on_status("Writing project editor settings...")
            self._create_vscode_workspace(final_dir)
            return final_dir
        except Exception:
            _remove_tree(final_dir if committed else staging_dir)
            raise

    # -----------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------

    def _install_default_libraries(self, project_dir: str, *, on_status=None) -> None:
        """Install the selected engine version's first-project library list."""

        if on_status:
            on_status("Installing default project libraries...")
        project_python = self._get_project_python(project_dir)
        _run_hidden(
            [
                project_python,
                "-c",
                runtime_package_script(installed=is_frozen())
                + "import runpy\nrunpy.run_module(_engine_package + '.plugins.official', run_name='__main__')\n",
                "--project",
                project_dir,
            ],
            timeout=300,
        )

    def _copy_bundled_support_file(
        self,
        source_name: str,
        dest_path: str,
        engine_version: str,
    ) -> None:
        """Copy one template owned by the selected engine version."""
        content = self._read_bundled_support_file(source_name, engine_version)
        with open(dest_path, "wb") as stream:
            stream.write(content)

    def _read_bundled_support_file(self, source_name: str, engine_version: str, *, required: bool = True) -> bytes | None:
        if not is_frozen():
            return _read_source_project_template(source_name)
        wheel = (
            self.version_manager.get_wheel_path(engine_version)
            if engine_version and self.version_manager is not None else ""
        )
        if not wheel or not os.path.isfile(wheel):
            raise RuntimeError(f"Required Infernux project template is unavailable: {source_name}")
        return read_project_template(wheel, source_name, required=required)

    def _copy_bundled_project_gitignore(self, dest_path: str, engine_version: str) -> None:
        self._copy_bundled_support_file(
            "project.gitignore.txt", dest_path, engine_version
        )

    def _copy_bundled_project_gitattributes(
        self, dest_path: str, engine_version: str
    ) -> None:
        self._copy_bundled_support_file(
            "project.gitattributes.txt", dest_path, engine_version
        )

    def _copy_bundled_requirements(self, dest_path: str, engine_version: str) -> None:
        """Copy the default requirements.txt to *dest_path*.

        Resolves the file from the source tree (dev mode) or extracts it
        from the engine wheel, avoiding any ``import infernux`` in the Hub
        process (which doesn't have the engine package installed).
        """
        self._copy_bundled_support_file("requirements.txt", dest_path, engine_version)

    @staticmethod
    def get_project_python_version(project_dir: str) -> str:
        return _project_python_version(project_dir)

    @staticmethod
    def _get_project_python(project_dir: str) -> str:
        """Return the Python executable for the project.

        In frozen (packaged Hub) mode, each project owns a full Python copy
        under the version-bound .runtime/pythonXY/. In dev mode, we use a
        classic .venv.
        """
        if is_frozen():
            return project_runtime_executable(project_dir, _project_python_version(project_dir))
        return project_venv_executable(project_dir)

    def _provision_project_runtime(self, project_dir: str, engine_version: str, *, on_status=None) -> None:
        created_runtime = self._create_project_runtime(project_dir, on_status=on_status)
        try:
            self._install_infernux_in_runtime(project_dir, engine_version, on_status=on_status)
        except Exception:
            if created_runtime is not None:
                # Only the Python tree created by this provisioning attempt is ours.
                _remove_tree(created_runtime)
            raise

    def _create_project_runtime(
        self,
        project_dir: str,
        *,
        on_status=None,
    ) -> str | None:
        if is_frozen():
            target_version = read_project_python_version(project_dir)
            runtime_path = project_runtime_directory(project_dir, target_version)
            if project_runtime_exists(project_dir, target_version):
                raise RuntimeError(f"The project already owns a Python runtime at {runtime_path}.")
            try:
                self.runtime_manager.create_project_runtime(
                    runtime_path,
                    version=target_version,
                    on_status=on_status,
                )
            except PythonRuntimeError as exc:
                raise RuntimeError(str(exc)) from exc
            return runtime_path

        # Dev mode: create a classic .venv
        venv_path = os.path.join(project_dir, ".venv")
        if os.path.exists(venv_path):
            _remove_tree(venv_path)
        source_python = sys.executable
        if on_status:
            on_status(f"Creating project virtual environment with {os.path.basename(source_python)}...")
        _run_hidden([source_python, "-m", "venv", "--copies", "--system-site-packages", venv_path], timeout=600)

    def _install_infernux_in_runtime(
        self,
        project_dir: str,
        engine_version: str = "",
        *,
        on_status=None,
        validate_current: bool = True,
    ):
        """Provide Infernux to the project's Python environment.

        In frozen (packaged Hub) mode, the wheel is installed into the project's
        full Python copy at the project's version-bound .runtime/pythonXY/.
        A source-launched Hub creates its project environment from the active
        interpreter with system site-packages, so no wheel lookup or install is
        part of that development workflow.
        """
        project_python = ProjectModel._get_project_python(project_dir)
        if not os.path.isfile(project_python):
            raise RuntimeError(
                f"Project Python not found at {project_python}.\n"
                "The project runtime may not have been created correctly."
            )

        if not is_frozen():
            if not validate_current:
                return
            if on_status:
                on_status("Validating the current development environment...")
            ProjectModel.validate_python_runtime(project_python)
            return

        wheel = ""
        if engine_version and self.version_manager is not None:
            project_python_version = _project_python_version(project_dir)
            wheel = self.version_manager.get_wheel_path(
                engine_version, project_python_version
            ) or ""

        if not wheel:
            raise RuntimeError(
                f"No downloaded Infernux wheel was found for version {engine_version or '(unknown)'}.\n"
                "Open the Installs page and install that engine version first."
            )

        if (not wheel_platform_compatible(wheel) or wheel_release(wheel) != engine_version
                or wheel_python_version(wheel) != project_python_version):
            raise RuntimeError(
                f"Incompatible cached engine wheel: {os.path.basename(wheel)}. "
                f"Project requires Infernux {engine_version}, Python {project_python_version}, {sys.platform}. "
                "Update Hub itself and reinstall the matching engine in Installs."
            )
        validate_wheel_identity(wheel)
        actual_python = _run_hidden(
            [project_python, "-I", "-c", "import sys; print('%s.%s' % sys.version_info[:2])"],
            timeout=30,
        ).stdout.strip()
        if actual_python != project_python_version:
            raise RuntimeError(
                f"Project Python ABI mismatch: expected {project_python_version}, got {actual_python} "
                f"at {project_python}. Repair the project runtime before installing engine files."
            )

        if on_status:
            on_status("Checking the project runtime...")
        site_packages = ProjectModel._get_site_packages(project_dir)
        if _distribution_files_present(site_packages, "infernux"):
            raise RuntimeError(f"The project already owns Infernux engine files at {site_packages}.")
        prepare_private_runtime_paths(os.path.dirname(project_python) if sys.platform == "win32"
                                      else os.path.dirname(os.path.dirname(project_python)))
        marker_path = _project_wheel_marker(project_dir)
        expected_fingerprint = _wheel_install_fingerprint(wheel)

        if on_status:
            on_status("Installing Infernux engine files...")
        _install_wheel_direct(wheel, site_packages, "infernux", python_exe=project_python)
        if on_status:
            on_status("Validating project runtime...")
        ProjectModel.validate_python_runtime(project_python)
        os.makedirs(os.path.dirname(marker_path), exist_ok=True)
        with open(marker_path, "w", encoding="utf-8", newline="\n") as marker:
            marker.write(expected_fingerprint)

    @staticmethod
    def validate_python_runtime(project_python: str) -> None:
        if not os.path.isfile(project_python):
            raise RuntimeError(
                f"Project Python not found at {project_python}.\n"
                "The project runtime may not have been created correctly."
            )

        script = runtime_package_script(installed=is_frozen()) + (
            "importlib.import_module(_engine_package + '.lib')\n"
            "print('INFERNUX_NATIVE_IMPORT_OK')\n"
        )
        _run_hidden([project_python, "-c", script], timeout=120)

    @staticmethod
    def validate_project_runtime(project_dir: str) -> None:
        ProjectModel.validate_python_runtime(ProjectModel._get_project_python(project_dir))

    @staticmethod
    def _get_site_packages(project_dir: str) -> str:
        """Return the site-packages directory for the project's Python runtime."""
        if is_frozen():
            python_version = _project_python_version(project_dir)
            runtime_id = PythonRuntimeId.parse(python_version)
            runtime_dir = project_runtime_directory(project_dir, runtime_id)
            if sys.platform == "win32":
                return os.path.join(runtime_dir, "Lib", "site-packages")
            return os.path.join(
                runtime_dir,
                "lib",
                runtime_id.unix_library_stem,
                "site-packages",
            )
        venv_dir = os.path.join(project_dir, ".venv")
        if sys.platform == "win32":
            return os.path.join(venv_dir, "Lib", "site-packages")
        python_version = _project_python_version(project_dir)
        return os.path.join(
            venv_dir,
            "lib",
            PythonRuntimeId.parse(python_version).unix_library_stem,
            "site-packages",
        )

    @staticmethod
    def _create_vscode_workspace(project_dir: str):
        """
        Create .vscode/ config so that opening any file inside the project
        uses the correct Python interpreter and gets full Infernux autocompletion.
        """
        vscode_dir = os.path.join(project_dir, ".vscode")
        os.makedirs(vscode_dir, exist_ok=True)

        # ── settings.json ───────────────────────────────────────────────
        site_packages = (
            os.path.relpath(ProjectModel._get_site_packages(project_dir), project_dir)
            if is_frozen() else sysconfig.get_path("purelib")
        ).replace("\\", "/")
        vscode_python = ProjectModel._vscode_python_path(project_dir)
        settings = {
            "python.defaultInterpreterPath": vscode_python,
            "python.terminal.activateEnvironment": True,
            "python.analysis.typeCheckingMode": "basic",
            "python.analysis.autoImportCompletions": True,
            "python.analysis.extraPaths": [site_packages],
            "python.analysis.diagnosticSeverityOverrides": {
                "reportMissingModuleSource": "none",
            },
            "editor.formatOnSave": True,
            "files.exclude": {
                "**/__pycache__": True,
                "**/*.pyc": True,
                "**/*.meta": True,
                ".venv": True,
                ".runtime": True,
                "Library": True,
                "Logs": True,
                "ProjectSettings": True,
            },
        }
        settings_path = os.path.join(vscode_dir, "settings.json")
        with open(settings_path, "w", encoding="utf-8") as f:
            json.dump(settings, f, indent=4, ensure_ascii=False)

        # ── extensions.json ─────────────────────────────────────────────
        extensions = {
            "recommendations": [
                "ms-python.python",
                "ms-python.vscode-pylance",
            ]
        }
        extensions_path = os.path.join(vscode_dir, "extensions.json")
        with open(extensions_path, "w", encoding="utf-8") as f:
            json.dump(extensions, f, indent=4, ensure_ascii=False)

        # ── pyrightconfig.json (at project root) ────────────────────────
        # Search the same environment that launches the editor. A source Hub
        # uses its own interpreter, rather than an assumed project .venv.
        python_version = _project_python_version(project_dir)
        pyright_config = {
            "pythonVersion": python_version,
            "typeCheckingMode": "basic",
            "reportMissingModuleSource": False,
            "reportWildcardImportFromLibrary": False,
            "extraPaths": [site_packages],
            "include": ["Assets"],
        }
        pyright_path = os.path.join(project_dir, "pyrightconfig.json")
        with open(pyright_path, "w", encoding="utf-8") as f:
            json.dump(pyright_config, f, indent=4, ensure_ascii=False)

    @staticmethod
    def _vscode_python_path(project_dir: str) -> str:
        """Return the interpreter path VSCode should store in settings.json."""
        project_python = ProjectModel._get_project_python(project_dir)
        if is_frozen() or os.path.isfile(project_python):
            relative = os.path.relpath(project_python, project_dir)
            return "${workspaceFolder}/" + relative.replace("\\", "/")
        return sys.executable.replace("\\", "/")


_DEFAULT_PROVISION_PROJECT_RUNTIME = ProjectModel._provision_project_runtime
