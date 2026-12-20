"""MSVC/Windows SDK toolchain discovery and Runtime Pack/Module staging for NuitkaBuilder."""

from __future__ import annotations

import importlib.machinery
import json
import os
import platform
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, List, Optional

from infernux._source_kinds import is_host_python_source
from infernux.debug import Debug
from infernux.engine.build_cancellation import BuildCancelled
from infernux.engine.filesystem import remove_directory_tree
from infernux.engine.path_utils import (
    path_key,
    process_executable_path,
    relative_path,
    resolved_path,
)
from infernux.engine.player_package_native import extract_pack, read_manifest, write_pack
from infernux.engine.player_service_graph import forbidden_player_service_modules

_MAX_RUNTIME_PACKS = 4
_RUNTIME_ARCHIVE_FILENAME = "Runtime.inxrt"
_RUNTIME_PACK_MANIFEST_FILENAME = "Player.inxmanifest"
_PACKAGED_RUNTIME_DIRNAME = "_runtime_packs"
_RUNTIME_MODULE_ARCHIVE_FILENAME = "Parallel.inxmod"
_RUNTIME_MODULE_MANIFEST_FILENAME = "Player.inxmanifest"
_PACKAGED_RUNTIME_MODULE_DIRNAME = "_runtime_modules"
_RUNTIME_PACK_FORBIDDEN_SUFFIXES = frozenset(
    {".bak", ".exp", ".lib", ".meta", ".pdb", ".pyi", ".pyo"}
)
_RUNTIME_MODULE_FORBIDDEN_SUFFIXES = _RUNTIME_PACK_FORBIDDEN_SUFFIXES | frozenset(
    {".c", ".cc", ".cpp", ".h", ".hpp", ".pyx"}
)


def _nb_mod():
    from . import nuitka_builder

    return nuitka_builder


def _robocopy_path(path: str | os.PathLike[str]) -> str:
    """Robocopy owns long-path expansion and rejects the Win32 device prefix."""
    value = os.fspath(path)
    if value.startswith("\\\\?\\UNC\\"):
        return "\\\\" + value[8:]
    if value.startswith("\\\\?\\"):
        return value[4:]
    return value


def _runtime_payload_matches(left: Path, right: Path) -> bool:
    """Return whether two published runtime directories contain one payload."""

    try:
        left_manifest = json.loads(
            (left / _RUNTIME_MODULE_MANIFEST_FILENAME).read_text(encoding="utf-8")
        )
        right_manifest = json.loads(
            (right / _RUNTIME_MODULE_MANIFEST_FILENAME).read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        return False
    return bool(left_manifest.get("archive_sha256")) and left_manifest.get(
        "archive_sha256"
    ) == right_manifest.get("archive_sha256")


def _publish_runtime_directory(temporary: Path, destination: Path) -> None:
    """Publish a runtime payload despite Windows scanner and build races."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    last_error: OSError | None = None
    for attempt in range(40):
        if destination.is_dir() and _runtime_payload_matches(destination, temporary):
            return
        try:
            if destination.exists():
                shutil.rmtree(destination)
            os.replace(temporary, destination)
            return
        except OSError as exc:
            last_error = exc
            # Antivirus and a concurrent CMake invocation can briefly retain a
            # handle after generation. A competing publisher may also finish
            # while this process waits, so revalidate on every iteration.
            if attempt + 1 < 40:
                time.sleep(0.05)
    if destination.is_dir() and _runtime_payload_matches(destination, temporary):
        return
    assert last_error is not None
    raise last_error


def _authoring_service_module_names() -> frozenset[str]:
    """Translate the authoritative service graph paths into import names."""

    modules: set[str] = set()
    for path in forbidden_player_service_modules():
        normalized = str(path).replace("\\", "/")
        if not normalized.endswith(".pyc"):
            continue
        modules.add(normalized[:-4].replace("/", "."))
    return frozenset(modules)


def _find_player_module_output(staging_dir: str) -> str:
    """Return the ABI-named extension module emitted by Nuitka module mode."""

    module_prefix = "_InfernuxPlayer"
    extension_suffixes = tuple(importlib.machinery.EXTENSION_SUFFIXES)
    candidates = sorted(
        path
        for path in Path(staging_dir).iterdir()
        if path.is_file()
        and path.name.startswith(module_prefix)
        and path.name.endswith(extension_suffixes)
    )
    if len(candidates) != 1:
        found = ", ".join(path.name for path in candidates) or "none"
        raise RuntimeError(
            "Nuitka Player module output is missing or ambiguous; "
            f"expected one ABI extension for {module_prefix}, found: {found}"
        )
    return str(candidates[0])

_BuildCancelled = BuildCancelled


def _windows_ascii_build_alias(build_cache_root: str) -> str:
    """Create an ASCII-only junction to one project-owned build cache."""

    if sys.platform != "win32" or build_cache_root.isascii():
        return ""

    os.makedirs(build_cache_root, exist_ok=True)
    # Only the temporary junction lives outside the project. Never climb to
    # C:\Users or a drive root: those are not user-writable cache directories.
    # A Unicode user TEMP needs Windows' shared Temp instead; mkdtemp creates a
    # private, unique parent. This also works with NTFS short names disabled.
    temp_root = tempfile.gettempdir()
    if not temp_root.isascii():
        temp_root = os.path.join(os.environ["SystemRoot"], "Temp")
    if not temp_root.isascii():
        raise RuntimeError("Windows compiler tooling requires an ASCII TEMP directory.")
    alias_parent = tempfile.mkdtemp(prefix="infernux-build-link-", dir=temp_root)
    alias = os.path.join(alias_parent, "cache")
    try:
        result = subprocess.run(
            ["cmd.exe", "/d", "/c", "mklink", "/J", alias, build_cache_root],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode != 0 or not os.path.isdir(alias):
            raise RuntimeError(
                "Windows compiler tooling could not create its temporary "
                f"ASCII build-cache junction: {result.stdout.strip()}"
            )
    except BaseException:
        _remove_windows_build_alias(alias)
        raise
    return alias


def _remove_windows_build_alias(alias: str) -> None:
    if not alias:
        return
    if os.path.lexists(alias):
        os.rmdir(alias)
    os.rmdir(os.path.dirname(alias))


def _terminate_process_tree(proc: subprocess.Popen, *, timeout: float = 1.0) -> None:
    """Stop the compiler process tree created for one cancelled build."""
    if proc.poll() is not None:
        return

    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.SubprocessError):
            pass
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (OSError, ProcessLookupError):
            pass

    if proc.poll() is None:
        proc.kill()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _has_msvc_toolchain() -> bool:
    if shutil.which("cl"):
        return True

    return bool(_find_msvc_environment_scripts())


def _which_in_env(executable: str, env: dict[str, str]) -> str:
    return shutil.which(executable, path=env.get("PATH", "")) or ""


def _split_env_paths(value: str) -> list[str]:
    return [entry for entry in (value or "").split(os.pathsep) if entry]


def _dedupe_env_paths(paths: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for path in paths:
        if not path:
            continue
        normalized = path_key(os.path.expandvars(path))
        if normalized in seen:
            continue
        seen.add(normalized)
        result.append(path)
    return result


def _set_env_paths(env: dict[str, str], key: str, paths: list[str]) -> None:
    env[key] = os.pathsep.join(_dedupe_env_paths(paths))


def _env_path_has_file(env: dict[str, str], key: str, filename: str) -> bool:
    for directory in _split_env_paths(env.get(key, "")):
        if os.path.isfile(os.path.join(os.path.expandvars(directory.strip().strip('"')), filename)):
            return True
    return False


def _with_trailing_backslash(path: str) -> str:
    return resolved_path(path).rstrip("\\/") + "\\"


def _version_sort_key(version: str) -> tuple[int, ...]:
    parts: list[int] = []
    for item in re.split(r"[^0-9]+", version):
        if not item:
            continue
        try:
            parts.append(int(item))
        except ValueError:
            parts.append(0)
    return tuple(parts)


def _windows_sdk_roots_from_registry() -> list[str]:
    if sys.platform != "win32":
        return []

    try:
        import winreg
    except ImportError:
        return []

    roots: list[str] = []
    seen: set[str] = set()

    def _add(path: str) -> None:
        if not path:
            return
        root = resolved_path(os.path.expandvars(path.strip().strip('"')))
        if not os.path.isdir(root):
            return
        normalized = path_key(root)
        if normalized in seen:
            return
        seen.add(normalized)
        roots.append(root)

    hives = (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER)
    views = [0]
    for view_name in ("KEY_WOW64_64KEY", "KEY_WOW64_32KEY"):
        view_value = getattr(winreg, view_name, 0)
        if view_value and view_value not in views:
            views.append(view_value)

    keys = (
        r"SOFTWARE\Microsoft\Windows Kits\Installed Roots",
        r"SOFTWARE\WOW6432Node\Microsoft\Windows Kits\Installed Roots",
    )
    value_names = ("KitsRoot11", "KitsRoot10", "KitsRoot")
    for hive in hives:
        for access in views:
            for key_name in keys:
                try:
                    with winreg.OpenKey(hive, key_name, 0, winreg.KEY_READ | access) as key_handle:
                        for value_name in value_names:
                            try:
                                value, _kind = winreg.QueryValueEx(key_handle, value_name)
                            except OSError:
                                continue
                            if isinstance(value, str):
                                _add(value)
                except OSError:
                    continue
    return roots


def _windows_sdk_roots(env: Optional[dict[str, str]] = None) -> list[str]:
    roots: list[str] = []
    seen: set[str] = set()

    def _add(path: str) -> None:
        if not path:
            return
        root = resolved_path(os.path.expandvars(path.strip().strip('"')))
        if not os.path.isdir(root):
            return
        normalized = path_key(root)
        if normalized in seen:
            return
        seen.add(normalized)
        roots.append(root)

    if env:
        _add(env.get("INFERNUX_WINDOWS_SDK_DIR", ""))
        _add(env.get("WindowsSdkDir", ""))
        _add(env.get("UniversalCRTSdkDir", ""))
    _add(os.environ.get("INFERNUX_WINDOWS_SDK_DIR", ""))
    _add(os.environ.get("WindowsSdkDir", ""))
    _add(os.environ.get("UniversalCRTSdkDir", ""))
    for root in _windows_sdk_roots_from_registry():
        _add(root)
    program_files_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    _add(os.path.join(program_files_x86, "Windows Kits", "10"))
    _add(os.path.join(program_files, "Windows Kits", "10"))
    return roots


def _find_windows_sdk_layout(env: Optional[dict[str, str]] = None) -> dict[str, object]:
    if sys.platform != "win32":
        return {}

    for sdk_root in _windows_sdk_roots(env):
        include_root = os.path.join(sdk_root, "Include")
        lib_root = os.path.join(sdk_root, "Lib")
        bin_root = os.path.join(sdk_root, "bin")
        if not os.path.isdir(include_root):
            continue

        versions = [
            name for name in os.listdir(include_root)
            if os.path.isdir(os.path.join(include_root, name))
        ]
        for version in sorted(versions, key=_version_sort_key, reverse=True):
            include_dirs = [
                os.path.join(include_root, version, component)
                for component in ("ucrt", "shared", "um", "winrt", "cppwinrt")
                if os.path.isdir(os.path.join(include_root, version, component))
            ]
            lib_dirs = [
                os.path.join(lib_root, version, component, "x64")
                for component in ("ucrt", "um")
                if os.path.isdir(os.path.join(lib_root, version, component, "x64"))
            ]
            bin_dirs = [
                os.path.join(bin_root, version, "x64"),
                os.path.join(bin_root, "x64"),
            ]
            tool_dirs = [
                path for path in bin_dirs
                if os.path.isfile(os.path.join(path, "rc.exe"))
                and os.path.isfile(os.path.join(path, "mt.exe"))
            ]
            has_windows_headers = os.path.isfile(os.path.join(include_root, version, "um", "Windows.h"))
            has_um_libs = os.path.isdir(os.path.join(lib_root, version, "um", "x64"))
            has_ucrt_libs = os.path.isdir(os.path.join(lib_root, version, "ucrt", "x64"))
            if tool_dirs and include_dirs and lib_dirs and has_windows_headers and has_um_libs and has_ucrt_libs:
                return {
                    "root": sdk_root,
                    "version": version,
                    "tool_dirs": tool_dirs,
                    "include_dirs": include_dirs,
                    "lib_dirs": lib_dirs,
                }
    return {}


def _augment_windows_sdk_environment(env: dict[str, str]) -> dict[str, str]:
    if sys.platform != "win32":
        return env

    layout = _find_windows_sdk_layout(env)
    if not layout:
        return env

    augmented = dict(env)
    tool_dirs = [str(path) for path in layout.get("tool_dirs", [])]
    include_dirs = [str(path) for path in layout.get("include_dirs", [])]
    lib_dirs = [str(path) for path in layout.get("lib_dirs", [])]

    _set_env_paths(augmented, "PATH", tool_dirs + _split_env_paths(augmented.get("PATH", "")))
    _set_env_paths(augmented, "INCLUDE", include_dirs + _split_env_paths(augmented.get("INCLUDE", "")))
    _set_env_paths(augmented, "LIB", lib_dirs + _split_env_paths(augmented.get("LIB", "")))
    _set_env_paths(augmented, "LIBPATH", lib_dirs + _split_env_paths(augmented.get("LIBPATH", "")))

    sdk_root = str(layout.get("root", ""))
    sdk_version = str(layout.get("version", ""))
    if sdk_root:
        augmented["WindowsSdkDir"] = _with_trailing_backslash(sdk_root)
        augmented["UniversalCRTSdkDir"] = _with_trailing_backslash(sdk_root)
        augmented["MSSDK_DIR"] = _with_trailing_backslash(sdk_root)
    if tool_dirs:
        augmented["WindowsSdkBinPath"] = _with_trailing_backslash(tool_dirs[0])
    if sdk_version:
        sdk_version = sdk_version.rstrip("\\/")
        augmented["WindowsSDKVersion"] = sdk_version
        augmented["UCRTVersion"] = sdk_version
    return augmented


def _msvc_env_missing_parts(env: dict[str, str]) -> list[str]:
    missing: list[str] = []
    if not _which_in_env("cl.exe", env):
        missing.append("cl.exe")
    if not _which_in_env("link.exe", env):
        missing.append("link.exe")
    if not _which_in_env("rc.exe", env):
        missing.append("rc.exe")
    if not _which_in_env("mt.exe", env):
        missing.append("mt.exe")
    if not env.get("INCLUDE"):
        missing.append("INCLUDE")
    elif not _env_path_has_file(env, "INCLUDE", "excpt.h"):
        missing.append("MSVC INCLUDE (excpt.h)")
    if not env.get("LIB"):
        missing.append("LIB")
    elif not _env_path_has_file(env, "LIB", "vcruntime.lib"):
        missing.append("MSVC LIB (vcruntime.lib)")
    return missing


def _msvc_env_ready(env: dict[str, str]) -> bool:
    return not _msvc_env_missing_parts(env)


def _force_msvc_tool_variables(env: dict[str, str]) -> dict[str, str]:
    updated = dict(env)
    # MSVC's linker consumes LINK/_LINK_ environment variables as additional
    # linker options.  Setting LINK to a full path like "C:\Program Files\..."
    # makes link.exe interpret "C:\Program" as an input object file.
    updated.pop("LINK", None)
    updated.pop("_LINK_", None)
    sdk_root = updated.get("WindowsSdkDir") or updated.get("UniversalCRTSdkDir")
    if sdk_root:
        updated["WindowsSdkDir"] = _with_trailing_backslash(sdk_root)
        updated["UniversalCRTSdkDir"] = _with_trailing_backslash(sdk_root)
        updated.setdefault("MSSDK_DIR", _with_trailing_backslash(sdk_root))
    if updated.get("WindowsSDKVersion"):
        updated["WindowsSDKVersion"] = updated["WindowsSDKVersion"].rstrip("\\/")
    if updated.get("UCRTVersion"):
        updated["UCRTVersion"] = updated["UCRTVersion"].rstrip("\\/")

    # SCons can split a full compiler path at an existing directory prefix
    # such as Program Files. The selected MSVC environment already owns PATH.
    updated["CC"] = "cl.exe"
    updated["CXX"] = "cl.exe"

    rc_path = _which_in_env("rc.exe", updated)
    if rc_path:
        updated["RC"] = rc_path
    mt_path = _which_in_env("mt.exe", updated)
    if mt_path:
        updated["MT"] = mt_path
    return updated


def _windows_toolchain_summary(env: dict[str, str]) -> str:
    def _short(value: str) -> str:
        return value or "<missing>"

    return (
        "MSVC toolchain: "
        f"cl={_short(_which_in_env('cl.exe', env))}, "
        f"link={_short(_which_in_env('link.exe', env))}, "
        f"rc={_short(_which_in_env('rc.exe', env))}, "
        f"mt={_short(_which_in_env('mt.exe', env))}, "
        f"excpt.h={_env_path_has_file(env, 'INCLUDE', 'excpt.h')}, "
        f"vcruntime.lib={_env_path_has_file(env, 'LIB', 'vcruntime.lib')}, "
        f"WindowsSdkDir={env.get('WindowsSdkDir', '<missing>')}, "
        f"WindowsSDKVersion={env.get('WindowsSDKVersion', '<missing>')}, "
        f"UCRTVersion={env.get('UCRTVersion', '<missing>')}, "
        f"MSSDK_DIR={env.get('MSSDK_DIR', '<missing>')}"
    )


def _visual_studio_roots_from_vswhere() -> list[str]:
    roots: list[str] = []
    vswhere = os.path.join(
        os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
        "Microsoft Visual Studio",
        "Installer",
        "vswhere.exe",
    )
    if not os.path.isfile(vswhere):
        return roots

    try:
        completed = subprocess.run(
            [
                vswhere,
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError) as _exc:
        Debug.log(f"[Suppressed] {type(_exc).__name__}: {_exc}")
        return roots

    if completed.returncode != 0:
        return roots

    for line in (completed.stdout or "").splitlines():
        root = line.strip()
        if root and os.path.isdir(root):
            roots.append(root)
    return roots


def _visual_studio_roots_from_registry() -> list[str]:
    """Discover Visual Studio installation roots from Windows registry.

    ``vswhere`` is the official and most reliable discovery API, but registry
    fallback matters for non-standard or partially repaired installs where the
    VS Installer utility is missing from its usual location.  The SxS and Setup
    keys are written with the actual installation path, so custom drives are
    covered here.
    """
    if sys.platform != "win32":
        return []

    try:
        import winreg
    except ImportError:
        return []

    roots: list[str] = []
    seen: set[str] = set()

    def _add(path: str) -> None:
        if not path:
            return
        root = resolved_path(os.path.expandvars(path.strip().strip('"')))
        if not os.path.isdir(root):
            return
        normalized = path_key(root)
        if normalized in seen:
            return
        seen.add(normalized)
        roots.append(root)

    hives = (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER)
    views = [0]
    for view_name in ("KEY_WOW64_64KEY", "KEY_WOW64_32KEY"):
        value = getattr(winreg, view_name, 0)
        if value and value not in views:
            views.append(value)

    # VS7 SxS values are named by major version (e.g. "17.0") and point to
    # the VS installation root, even when the user installs on a custom drive.
    sx_s_values: list[tuple[float, str]] = []
    sx_s_keys = (
        r"SOFTWARE\Microsoft\VisualStudio\SxS\VS7",
        r"SOFTWARE\WOW6432Node\Microsoft\VisualStudio\SxS\VS7",
    )
    for hive in hives:
        for access in views:
            for key_name in sx_s_keys:
                try:
                    with winreg.OpenKey(hive, key_name, 0, winreg.KEY_READ | access) as key:
                        index = 0
                        while True:
                            try:
                                name, value, _kind = winreg.EnumValue(key, index)
                            except OSError:
                                break
                            index += 1
                            try:
                                version = float(str(name).split(".", 1)[0])
                            except ValueError:
                                version = 0.0
                            if isinstance(value, str):
                                sx_s_values.append((version, value))
                except OSError:
                    continue

    for _version, path in sorted(sx_s_values, reverse=True):
        _add(path)

    # Newer installers also expose per-instance Setup keys.  These are useful
    # when SxS is absent but the installer registration is intact.
    setup_instance_keys = (
        r"SOFTWARE\Microsoft\VisualStudio\Setup\Instances",
        r"SOFTWARE\WOW6432Node\Microsoft\VisualStudio\Setup\Instances",
    )
    for hive in hives:
        for access in views:
            for key_name in setup_instance_keys:
                try:
                    with winreg.OpenKey(hive, key_name, 0, winreg.KEY_READ | access) as key:
                        index = 0
                        while True:
                            try:
                                subkey_name = winreg.EnumKey(key, index)
                            except OSError:
                                break
                            index += 1
                            try:
                                with winreg.OpenKey(key, subkey_name) as instance_key:
                                    value, _kind = winreg.QueryValueEx(instance_key, "InstallationPath")
                            except OSError:
                                continue
                            if isinstance(value, str):
                                _add(value)
                except OSError:
                    continue

    return roots


def _find_msvc_environment_scripts() -> list[tuple[str, list[str]]]:
    """Return candidate VS environment scripts for x64 MSVC builds."""
    roots: list[str] = []
    explicit_script = os.environ.get("INFERNUX_VCVARSALL", "")
    if explicit_script and os.path.isfile(explicit_script):
        script_name = os.path.basename(explicit_script).lower()
        if script_name == "vsdevcmd.bat":
            return [(explicit_script, ["-arch=x64", "-host_arch=x64"])]
        if script_name == "vcvars64.bat":
            return [(explicit_script, [])]
        return [(explicit_script, ["x64"])]

    explicit_vs_root = os.environ.get("INFERNUX_VSINSTALLDIR", "")
    if explicit_vs_root and os.path.isdir(explicit_vs_root):
        roots.append(explicit_vs_root)

    roots.extend(_visual_studio_roots_from_vswhere())
    roots.extend(_visual_studio_roots_from_registry())

    for env_name in ("VSINSTALLDIR", "VCINSTALLDIR"):
        root = os.environ.get(env_name, "")
        if env_name == "VCINSTALLDIR" and root:
            root = resolved_path(os.path.join(root, "..", ".."))
        if root and os.path.isdir(root):
            roots.append(root)

    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    # vswhere/registry discovery is authoritative.  Keep the filesystem
    # fallback version-agnostic so a newly released VS installation is tried
    # before older side-by-side installations without another source edit.
    visual_studio_root = os.path.join(program_files, "Microsoft Visual Studio")
    try:
        version_roots = sorted(
            (
                entry
                for entry in os.scandir(visual_studio_root)
                if entry.is_dir(follow_symlinks=False)
            ),
            key=lambda entry: entry.name.casefold(),
            reverse=True,
        )
    except OSError:
        version_roots = []
    for version_root in version_roots:
        for edition in ("BuildTools", "Community", "Professional", "Enterprise"):
            roots.append(os.path.join(version_root.path, edition))

    candidates: list[tuple[str, list[str]]] = []
    seen_roots: set[str] = set()
    for root in roots:
        normalized_root = path_key(root)
        if normalized_root in seen_roots:
            continue
        seen_roots.add(normalized_root)

        for script, args in (
            (os.path.join(root, "Common7", "Tools", "VsDevCmd.bat"), ["-arch=x64", "-host_arch=x64"]),
            (os.path.join(root, "VC", "Auxiliary", "Build", "vcvars64.bat"), []),
            (os.path.join(root, "VC", "Auxiliary", "Build", "vcvarsall.bat"), ["x64"]),
        ):
            if os.path.isfile(script):
                candidates.append((script, args))
    return candidates


def _capture_msvc_environment(
    script_path: str,
    args: list[str],
    base_env: dict[str, str],
) -> dict[str, str]:
    env = dict(base_env)
    env["VSCMD_SKIP_SENDTELEMETRY"] = "1"
    quoted_args = " ".join(args)
    temp_root = env.get("TEMP") if os.path.isdir(env.get("TEMP", "")) else tempfile.gettempdir()
    batch_dir = tempfile.mkdtemp(prefix="inx_vcvars_", dir=temp_root)
    batch_path = os.path.join(batch_dir, "capture_env.bat")
    try:
        with open(batch_path, "w", encoding="utf-8", newline="\r\n") as f:
            f.write("@echo off\n")
            f.write(f'call "{script_path}" {quoted_args} >nul\n')
            f.write("if errorlevel 1 exit /b %errorlevel%\n")
            f.write("set\n")

        completed = subprocess.run(
            ["cmd", "/d", "/c", batch_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=90,
            creationflags=0x08000000,
        )
        if completed.returncode != 0:
            raise RuntimeError((completed.stderr or completed.stdout or "").strip())
    finally:
        shutil.rmtree(batch_dir, ignore_errors=True)

    captured: dict[str, str] = {}
    for line in (completed.stdout or "").splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key:
            captured[key] = value
    return captured


def _ensure_windows_msvc_environment(env: dict[str, str]) -> dict[str, str]:
    """Merge a Visual Studio Developer Command Prompt environment.

    End users normally launch Infernux from the Hub or Explorer, not from a
    Developer Command Prompt.  Nuitka's SCons backend needs MSVC/Windows SDK
    variables such as PATH, INCLUDE, LIB, and the cl.exe location; otherwise it
    can fail with the misleading internal message "scons environment variable
    CC is not set" even when Visual Studio is installed.
    """
    if sys.platform != "win32":
        return env

    env = _augment_windows_sdk_environment(dict(env))
    if _msvc_env_ready(env):
        env = _force_msvc_tool_variables(env)
        Debug.log_internal(_windows_toolchain_summary(env))
        return env

    failures: list[str] = []
    for script_path, args in _find_msvc_environment_scripts():
        try:
            captured = _capture_msvc_environment(script_path, args, env)
        except Exception as exc:
            failures.append(f"{script_path}: {exc}")
            continue

        merged = dict(env)
        merged.update(captured)
        merged = _augment_windows_sdk_environment(merged)
        if _msvc_env_ready(merged):
            merged = _force_msvc_tool_variables(merged)
            Debug.log_internal(f"Loaded MSVC build environment from {script_path}")
            Debug.log_internal(_windows_toolchain_summary(merged))
            return merged

        missing = ", ".join(_msvc_env_missing_parts(merged)) or "unknown"
        failures.append(f"{script_path}: missing {missing} after initialization")

    details = "\n".join(failures[-3:])
    raise RuntimeError(
        "Windows game builds require an initialized MSVC + Windows SDK build environment.\n"
        "Visual Studio was detected, but Infernux could not initialize the C++ toolchain "
        "for Nuitka/SCons.\n"
        "Install or repair a current Visual Studio release with 'Desktop development "
        "with C++', including its matching MSVC toolset "
        "and a Windows 10/11 SDK, then try again. If the SDK is already installed, "
        "make sure WindowsSdkDir points at the Windows Kits root or repair the VS workload so rc.exe/mt.exe are registered.\n"
        f"Details:\n{details}"
    )




class NuitkaRuntimePackMixin:
    @staticmethod
    def _packaged_runtime_roots() -> list[str]:
        roots: list[str] = []
        configured = os.environ.get("INFERNUX_PREBUILT_RUNTIME_PACK_DIR", "")
        if configured:
            roots.append(resolved_path(os.path.expanduser(configured)))
        try:
            import infernux

            roots.append(
                str(
                    Path(resolved_path(infernux.__file__)).parent
                    / _PACKAGED_RUNTIME_DIRNAME
                )
            )
        except (ImportError, OSError):
            pass
        return list(dict.fromkeys(roots))

    def _restore_runtime_pack_root(
        self,
        pack_root: str,
        *,
        expected_fingerprint: str = "",
        expected_compatibility_key: str = "",
        expected_engine_fingerprint: str = "",
        touch_manifest: bool = False,
    ) -> Optional[str]:
        """Restore one native Runtime.inxrt cache into Nuitka's staging tree."""

        manifest_path = os.path.join(pack_root, _RUNTIME_PACK_MANIFEST_FILENAME)
        archive_path = os.path.join(pack_root, _RUNTIME_ARCHIVE_FILENAME)
        try:
            with open(manifest_path, "r", encoding="utf-8") as manifest_file:
                manifest = json.load(manifest_file)
            native_manifest = read_manifest(archive_path)
        except (OSError, json.JSONDecodeError, RuntimeError, ValueError):
            return None

        if (
            (expected_fingerprint and manifest.get("fingerprint") != expected_fingerprint)
            or (
                expected_compatibility_key
                and manifest.get("compatibility_key") != expected_compatibility_key
            )
            or (
                expected_engine_fingerprint
                and manifest.get("engine_fingerprint") != expected_engine_fingerprint
            )
            or manifest.get("archive") != _RUNTIME_ARCHIVE_FILENAME
            or not os.path.isfile(archive_path)
            or manifest.get("archive_bytes") != native_manifest.get("archive_bytes")
            or manifest.get("archive_sha256") != native_manifest.get("archive_sha256")
        ):
            return None

        destination = os.path.join(self._staging_dir, "boot.dist")
        temporary = destination + f".{os.getpid()}.tmp"
        shutil.rmtree(destination, ignore_errors=True)
        shutil.rmtree(temporary, ignore_errors=True)
        try:
            os.makedirs(temporary, exist_ok=False)
            extract_pack(archive_path, temporary)
            os.replace(temporary, destination)
        except (OSError, RuntimeError, ValueError) as exc:
            shutil.rmtree(temporary, ignore_errors=True)
            Debug.log_warning(f"Runtime Pack restore failed: {exc}")
            return None
        if touch_manifest:
            try:
                os.utime(manifest_path, None)
            except OSError:
                pass
        Debug.log_internal(
            f"Runtime Pack cache hit: {manifest.get('fingerprint', '')[:16]}"
        )
        return destination

    def _store_runtime_pack(
        self,
        runtime_pack_key: str,
        dist_dir: str,
        *,
        compatibility_key: str = "",
        overwrite: bool = False,
    ) -> None:
        """Cache the compiled runtime through the native InxPack writer."""

        from .player_dependencies import include_numpy_runtime_file

        os.makedirs(self._runtime_pack_dir, exist_ok=True)
        pack_root = self._runtime_pack_path(runtime_pack_key)
        metadata = {
            "kind": "runtime-cache",
            "fingerprint": runtime_pack_key,
            "compatibility_key": compatibility_key,
            "engine_fingerprint": self._player_compile_input_fingerprint(),
            "python_abi": f"cp{sys.version_info.major}{sys.version_info.minor}",
            "platform": sys.platform,
            "machine": platform.machine().lower(),
            "console_mode": self.console_mode,
            "lto": bool(self.lto),
            "stripped": bool(getattr(self, "strip_runtime_symbols", False)),
            "created_at": time.time(),
        }
        with open(
            os.path.join(dist_dir, "_infernux_runtime_pack.json"),
            "w",
            encoding="utf-8",
        ) as marker_file:
            json.dump(metadata, marker_file, indent=2, sort_keys=True)
            marker_file.write("\n")

        if os.path.isdir(pack_root):
            existing_archive = os.path.join(pack_root, _RUNTIME_ARCHIVE_FILENAME)
            existing_manifest = os.path.join(pack_root, _RUNTIME_PACK_MANIFEST_FILENAME)
            if not overwrite and os.path.isfile(existing_archive) and os.path.isfile(existing_manifest):
                return
            shutil.rmtree(pack_root, ignore_errors=True)
        temporary = pack_root + f".{os.getpid()}.tmp"
        shutil.rmtree(temporary, ignore_errors=True)
        try:
            os.makedirs(temporary, exist_ok=False)
            archive_path = os.path.join(temporary, _RUNTIME_ARCHIVE_FILENAME)
            source_files: list[tuple[str, str]] = []
            dist_root = Path(dist_dir)
            for source_path in sorted(dist_root.rglob("*")):
                if not source_path.is_file():
                    continue
                if source_path.name in {
                    "_infernux_runtime_pack.json",
                    _RUNTIME_PACK_MANIFEST_FILENAME,
                    _RUNTIME_ARCHIVE_FILENAME,
                }:
                    continue
                if (
                    is_host_python_source(source_path)
                    or source_path.suffix.lower() in _RUNTIME_PACK_FORBIDDEN_SUFFIXES
                ):
                    continue
                relative = source_path.relative_to(dist_root)
                if self._is_redundant_engine_native_alias(source_path, dist_root):
                    continue
                if relative.parts[0].casefold() == "numpy" and not include_numpy_runtime_file(Path(*relative.parts[1:])):
                    continue
                portable_path = relative.as_posix()
                # Windows bootstraps Foundation from infernux/lib; the root
                # copy is only needed while staging the compiler output.
                if sys.platform == "win32" and relative == Path("InfernuxFoundation.dll"):
                    continue
                source_files.append((portable_path, str(source_path)))
            if not source_files:
                raise RuntimeError("Native Runtime.inxrt would be empty")

            native_manifest = write_pack(source_files, archive_path)
            metadata.update(
                {
                    "archive": _RUNTIME_ARCHIVE_FILENAME,
                    "archive_sha256": native_manifest["archive_sha256"],
                    "archive_bytes": native_manifest["archive_bytes"],
                    "uncompressed_bytes": native_manifest["raw_bytes"],
                    "file_count": native_manifest["file_count"],
                    "compression": native_manifest["codec"],
                }
            )
            with open(
                os.path.join(temporary, _RUNTIME_PACK_MANIFEST_FILENAME),
                "w",
                encoding="utf-8",
            ) as manifest_file:
                json.dump(metadata, manifest_file, indent=2, sort_keys=True)
                manifest_file.write("\n")
            _nb_mod()._publish_runtime_directory(Path(temporary), Path(pack_root))
            self._prune_runtime_packs()
            ratio = native_manifest["archive_bytes"] / max(1, native_manifest["raw_bytes"])
            Debug.log_internal(
                f"Runtime Pack cached: {runtime_pack_key[:16]} "
                f"({native_manifest['file_count']} files, {ratio:.1%} of source size)"
            )
        finally:
            shutil.rmtree(temporary, ignore_errors=True)

    @staticmethod
    def _is_redundant_engine_native_alias(source_path: Path, dist_root: Path) -> bool:
        """Exclude the ABI alias when Nuitka already emitted its runtime short name."""
        if source_path.parent != dist_root / "infernux" / "lib":
            return False
        name = source_path.name
        if name.startswith("_Infernux.cp") and name.endswith(".pyd"):
            return (source_path.parent / "_Infernux.pyd").is_file()
        if name.startswith("_Infernux.cpython-") and name.endswith(".so"):
            return (source_path.parent / "_Infernux.so").is_file()
        return False

    def export_runtime_pack(self, destination_root: str) -> str:
        """Copy the most recently built pack into a wheel package-data root."""
        if not self.last_runtime_pack_key or not self.last_runtime_compatibility_key:
            raise RuntimeError("build() must complete before exporting a Runtime Pack")
        source = Path(self._runtime_pack_path(self.last_runtime_pack_key))
        if not source.is_dir():
            raise RuntimeError(f"Runtime Pack cache is missing: {source}")

        destination = Path(resolved_path(destination_root)) / self.last_runtime_compatibility_key
        temporary = destination.with_name(destination.name + f".{os.getpid()}.tmp")
        shutil.rmtree(temporary, ignore_errors=True)
        temporary.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, temporary)
        if destination.exists():
            shutil.rmtree(destination)
        os.replace(temporary, destination)
        return str(destination)

    def export_runtime_module(
        self,
        destination_root: str,
        *,
        module_name: str = "parallel",
        packages: Optional[List[str]] = None,
        profile: str = "development",
    ) -> str:
        """Build a wheel-shipped optional module through native InxPack."""

        if module_name != "parallel":
            raise ValueError(f"Unsupported Runtime Module: {module_name}")
        if not self.last_runtime_compatibility_key:
            raise RuntimeError("build() must complete before exporting a Runtime Module")

        selected_packages = sorted(set(packages or ["numba", "llvmlite"]))
        destination = (
            Path(resolved_path(destination_root)) / self.last_runtime_compatibility_key
        )
        temporary = destination.with_name(destination.name + f".{os.getpid()}.tmp")
        payload_root = Path(tempfile.mkdtemp(prefix="infernux-runtime-module-"))
        shutil.rmtree(temporary, ignore_errors=True)
        try:
            self._inject_jit_packages(str(payload_root), packages=selected_packages)
            if getattr(self, "strip_runtime_symbols", False):
                self._strip_linux_release_payload(payload_root)
            temporary.mkdir(parents=True, exist_ok=False)
            archive_path = temporary / _RUNTIME_MODULE_ARCHIVE_FILENAME
            source_files: list[tuple[str, str]] = []
            for source_path in sorted(payload_root.rglob("*")):
                if not source_path.is_file():
                    continue
                if (
                    is_host_python_source(source_path)
                    or source_path.suffix.lower() in _RUNTIME_MODULE_FORBIDDEN_SUFFIXES
                ):
                    continue
                source_files.append(
                    (source_path.relative_to(payload_root).as_posix(), str(source_path))
                )
            if not source_files:
                raise RuntimeError("Parallel Runtime Module contains no files")
            native_manifest = write_pack(
                source_files,
                archive_path,
                profile=profile,
            )
            manifest = {
                "kind": "runtime-module",
                "module": module_name,
                "compatibility_key": self.last_runtime_compatibility_key,
                "engine_fingerprint": self._player_compile_input_fingerprint(),
                "python_abi": f"cp{sys.version_info.major}{sys.version_info.minor}",
                "platform": sys.platform,
                "machine": platform.machine().lower(),
                "packages": selected_packages,
                "archive": _RUNTIME_MODULE_ARCHIVE_FILENAME,
                "archive_sha256": native_manifest["archive_sha256"],
                "archive_bytes": native_manifest["archive_bytes"],
                "uncompressed_bytes": native_manifest["raw_bytes"],
                "file_count": native_manifest["file_count"],
                "compression": native_manifest["codec"],
                "compression_profile": profile,
                "created_at": time.time(),
            }
            with (temporary / _RUNTIME_MODULE_MANIFEST_FILENAME).open(
                "w", encoding="utf-8"
            ) as manifest_file:
                json.dump(manifest, manifest_file, indent=2, sort_keys=True)
                manifest_file.write("\n")
            _nb_mod()._publish_runtime_directory(temporary, destination)
            return str(destination)
        finally:
            shutil.rmtree(payload_root, ignore_errors=True)
            shutil.rmtree(temporary, ignore_errors=True)

    @staticmethod
    def _strip_linux_release_payload(payload_root: Path) -> None:
        """Remove link-time symbols from a published Linux release payload."""

        if sys.platform != "linux":
            return
        strip_tool = os.environ.get("INFERNUX_STRIP_TOOL", "").strip()
        if not strip_tool:
            raise RuntimeError(
                "Linux release runtime publication requires INFERNUX_STRIP_TOOL "
                "from the active CMake toolchain"
            )
        strip_path = Path(strip_tool)
        if not strip_path.is_file():
            raise RuntimeError(f"Configured Linux strip tool does not exist: {strip_path}")

        elf_files: list[str] = []
        for candidate in sorted(payload_root.rglob("*")):
            if not candidate.is_file() or candidate.is_symlink():
                continue
            relative = candidate.relative_to(payload_root)
            # Strip only binaries produced and owned by infernux.  Native
            # extensions copied from third-party wheels (NumPy, llvmlite,
            # Numba, and future runtime dependencies) retain their publisher's
            # ELF layout; rewriting those binaries can invalidate LOAD segment
            # alignment even when llvm-strip exits successfully.
            if len(relative.parts) > 1 and relative.parts[0] != "infernux":
                continue
            try:
                with candidate.open("rb") as source:
                    if source.read(4) != b"\x7fELF":
                        continue
            except OSError as exc:
                raise RuntimeError(f"Cannot inspect release runtime file: {candidate}") from exc
            elf_files.append(str(candidate))

        for offset in range(0, len(elf_files), 64):
            command = [str(strip_path), "--strip-unneeded", *elf_files[offset:offset + 64]]
            try:
                subprocess.run(command, check=True)
            except (OSError, subprocess.CalledProcessError) as exc:
                raise RuntimeError("Failed to strip the Linux release runtime payload") from exc

    @staticmethod
    def _packaged_runtime_module_roots() -> list[str]:
        roots: list[str] = []
        configured = os.environ.get("INFERNUX_PREBUILT_RUNTIME_MODULE_DIR", "")
        if configured:
            roots.append(resolved_path(os.path.expanduser(configured)))
        try:
            import infernux

            roots.append(
                str(
                    Path(resolved_path(infernux.__file__)).parent
                    / _PACKAGED_RUNTIME_MODULE_DIRNAME
                )
            )
        except (ImportError, OSError):
            pass
        return list(dict.fromkeys(roots))

    def install_runtime_module(
        self,
        dist_dir: str,
        *,
        module_name: str = "parallel",
        packages: Optional[List[str]] = None,
        archive_only: bool = False,
        profile: str = "development",
    ) -> bool:
        """Install or stage an optional native Runtime Module."""

        if module_name != "parallel":
            raise ValueError(f"Unsupported Runtime Module: {module_name}")
        selected_packages = sorted(set(packages or ["numba", "llvmlite"]))
        compatibility_key = self.last_runtime_compatibility_key
        if compatibility_key:
            for root in self._packaged_runtime_module_roots():
                module_root = Path(root) / compatibility_key
                manifest_path = module_root / _RUNTIME_MODULE_MANIFEST_FILENAME
                archive_path = module_root / _RUNTIME_MODULE_ARCHIVE_FILENAME
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    native_manifest = read_manifest(archive_path)
                except (OSError, json.JSONDecodeError, RuntimeError, ValueError):
                    continue
                if (
                    manifest.get("kind") != "runtime-module"
                    or manifest.get("module") != module_name
                    or manifest.get("compatibility_key") != compatibility_key
                    or manifest.get("engine_fingerprint")
                    != self._player_compile_input_fingerprint()
                    or sorted(manifest.get("packages", [])) != selected_packages
                    or manifest.get("archive") != _RUNTIME_MODULE_ARCHIVE_FILENAME
                    or manifest.get("archive_bytes") != native_manifest.get("archive_bytes")
                    or manifest.get("archive_sha256") != native_manifest.get("archive_sha256")
                ):
                    continue

                if archive_only:
                    destination = Path(dist_dir) / _RUNTIME_MODULE_ARCHIVE_FILENAME
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if destination.exists():
                        destination.unlink()
                    if profile == "development":
                        shutil.copy2(archive_path, destination)
                    else:
                        temporary = Path(
                            tempfile.mkdtemp(prefix="infernux-module-repack-")
                        )
                        try:
                            allowed_roots = set(selected_packages) | {
                                f"{package}.libs" for package in selected_packages
                            }
                            extract_pack(
                                archive_path,
                                str(temporary),
                                allowed_roots=allowed_roots,
                            )
                            source_files = [
                                (source.relative_to(temporary).as_posix(), str(source))
                                for source in sorted(temporary.rglob("*"))
                                if source.is_file()
                            ]
                            write_pack(source_files, destination, profile=profile)
                        finally:
                            shutil.rmtree(temporary, ignore_errors=True)
                    Debug.log_internal(
                        f"Packaged {module_name} Runtime Module staged native: "
                        f"{compatibility_key[:16]}"
                    )
                    return True

                temporary = Path(tempfile.mkdtemp(prefix="infernux-module-"))
                try:
                    allowed_roots = set(selected_packages) | {
                        f"{package}.libs" for package in selected_packages
                    }
                    extract_pack(
                        archive_path,
                        str(temporary),
                        allowed_roots=allowed_roots,
                    )
                    destination_root = Path(dist_dir)
                    for child in temporary.iterdir():
                        destination = destination_root / child.name
                        if destination.is_dir():
                            shutil.rmtree(destination)
                        elif destination.exists():
                            destination.unlink()
                        shutil.move(str(child), destination)
                    Debug.log_internal(
                        f"Packaged {module_name} Runtime Module installed native: "
                        f"{compatibility_key[:16]}"
                    )
                    return True
                except (OSError, RuntimeError, ValueError) as exc:
                    Debug.log_warning(f"Runtime Module restore failed: {exc}")
                finally:
                    shutil.rmtree(temporary, ignore_errors=True)

        Debug.log_internal(
            f"Packaged {module_name} Runtime Module unavailable; "
            "building it from the local build environment"
        )
        if archive_only:
            temporary_root = Path(tempfile.mkdtemp(prefix="infernux-module-export-"))
            try:
                exported = Path(
                    self.export_runtime_module(
                        str(temporary_root),
                        module_name=module_name,
                        packages=selected_packages,
                        profile=profile,
                    )
                )
                source = exported / _RUNTIME_MODULE_ARCHIVE_FILENAME
                if not source.is_file():
                    raise RuntimeError(
                        f"Native {_RUNTIME_MODULE_ARCHIVE_FILENAME} is missing from {exported}"
                    )
                destination = Path(dist_dir) / _RUNTIME_MODULE_ARCHIVE_FILENAME
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    destination.unlink()
                shutil.copy2(source, destination)
                return True
            finally:
                shutil.rmtree(temporary_root, ignore_errors=True)
        self._inject_jit_packages(dist_dir, packages=selected_packages)
        return all((Path(dist_dir) / package).is_dir() for package in selected_packages)

    def _prune_runtime_packs(self) -> None:
        try:
            packs = [
                path for path in Path(self._runtime_pack_dir).iterdir()
                if path.is_dir() and not path.name.endswith(".tmp")
            ]
        except OSError:
            return
        packs.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        for stale in packs[_MAX_RUNTIME_PACKS:]:
            shutil.rmtree(stale, ignore_errors=True)

    # ------------------------------------------------------------------
    # Nuitka availability check
    # ------------------------------------------------------------------

    def _check_nuitka(self):
        _nb_mod()._check_builder_packages(
            self._builder_python, ("nuitka", "ordered_set"),
            [path for path in self.extra_requirements_files if os.path.isfile(path)],
        )

    # ------------------------------------------------------------------
    # Staging directory
    # ------------------------------------------------------------------

    def _prepare_staging(self):
        """Create a clean ASCII-only staging directory.

        Using a short ASCII-only staging directory avoids temporary-path
        edge cases and keeps compiler output paths stable on Windows.
        """
        remove_directory_tree(self._staging_dir)
        os.makedirs(self._staging_dir, exist_ok=True)

        # Nuitka module mode requires the source module name and output module
        # name to match. Standalone builds retain the historical boot.py name.
        staged_name = "_InfernuxPlayer.py" if getattr(self, "player_module", False) else "boot.py"
        staged_script = os.path.join(self._staging_dir, staged_name)
        shutil.copy2(self.entry_script, staged_script)
        self._staged_entry = staged_script

    # ------------------------------------------------------------------
    # Command construction
    # ------------------------------------------------------------------

    def _build_command(self) -> List[str]:
        """Assemble the Nuitka command line.

        All output paths point to the ASCII-safe staging directory.
        """
        # Some callers construct the builder without running __init__.
        player_module = getattr(self, "player_module", False)
        cmd = [
            self._builder_python, "-m", "nuitka",
            "--module" if player_module else "--standalone",
            f"--output-dir={self._staging_dir}",
            # Disable Nuitka's deployment-time hard-crash when an excluded
            # module is imported.  Some modules are legitimately excluded
            # but lazily imported with graceful fallback (try/except or
            # None checks); the default deployment flag converts those
            # into RuntimeErrors which is counter-productive.
            "--no-deployment-flag=excluded-module-usage",
        ]
        if not player_module:
            cmd.append("--follow-imports")
            cmd.append(f"--output-filename={self.output_filename}")
        else:
            # Keep the extension a true single-module bootstrap. Even followed
            # stdlib bytecode has triggered recursion in Nuitka's module loader
            # before this module body runs. Every non-frozen dependency is
            # therefore supplied as a physical Bootstrap/Runtime payload.
            cmd.append("--nofollow-imports")

        if sys.platform == "win32":
            if not player_module:
                cmd.append(f"--windows-console-mode={self.console_mode}")
            # Do not pass --msvc=latest here.  _run_nuitka initializes a full
            # cl/link/rc/mt + Windows SDK environment before spawning Nuitka;
            # forcing "latest" makes SCons run its own VS/SDK discovery again,
            # which is exactly what fails on some machines with a valid SDK.

        # Link-time optimization for smaller and faster binaries
        if self.lto:
            cmd.append("--lto=yes")

        # Strip docstrings and assert statements for smaller output
        cmd.append("--python-flag=-OO")

        # Tell Nuitka to exclude large dev-only frameworks at the module
        # level — catches transitive imports that --nofollow-import-to
        # might miss.
        cmd.append("--noinclude-pytest-mode=nofollow")
        cmd.append("--noinclude-unittest-mode=nofollow")
        cmd.append("--noinclude-setuptools-mode=nofollow")

        # Parallel C compilation
        cmd.append("--jobs=%d" % max(1, os.cpu_count() - 1))

        # Include package data such as fonts, shaders, and icons.
        # Standalone mode traces imports. Module mode uses the explicit include
        # and follow selections below.
        if not player_module:
            cmd += [
                "--include-package-data=infernux",
                f"--noinclude-data-files=infernux/{_PACKAGED_RUNTIME_DIRNAME}/*",
                f"--noinclude-data-files=infernux/{_PACKAGED_RUNTIME_MODULE_DIRNAME}/*",
                # Editor-only localization must never enter a Player staging tree.
                "--noinclude-data-files=infernux/engine/locales/*",
                "--noinclude-data-files=infernux/engine/locales/**/*.json",
            ]

        if not player_module:
            cmd.append("--include-module=_InfernuxBootstrap")
            cmd.append("--include-module=infernux.lib._Infernux")
            cmd.append("--include-module=ctypes")

            # csv is needed by importlib.metadata (Python's own import system)
            # but Nuitka may not auto-detect it when JIT packages are excluded.
            cmd.append("--include-module=csv")

        # Prevent Nuitka from following into editor-only modules that the
        # standalone player never uses.  The _INFERNUX_PLAYER_MODE guard
        # in __init__ already prevents runtime loading, but --nofollow
        # also speeds up Nuitka's compile-time analysis significantly.
        #
        # RenderStack hot reload is explicitly Editor-only, so the Player can
        # exclude ResourcesManager and its watcher rather than carrying a
        # dormant authoring service.
        for _editor_mod in (
            "watchdog",
            "PIL",
            "cv2",
            "imageio",
            "psd_tools",
            "av",  # PyAV/ffmpeg — build-time splash encoding only
        ):
            cmd.append(f"--nofollow-import-to={_editor_mod}")

        for _editor_mod in sorted(self._PLAYER_EDITOR_ONLY_MODULES):
            cmd.append(f"--nofollow-import-to={_editor_mod}")

        for _excluded_mod in sorted(self._GAME_BUILD_NOFOLLOW_MODULES):
            cmd.append(f"--nofollow-import-to={_excluded_mod}")

        # Exclude JIT packages from Nuitka compilation — they will be
        # injected as raw site-packages afterwards so numba retains the
        # Python bytecode it needs for LLVM JIT at runtime.
        runtime_dependency_packages = set(self.raw_copy_packages) | set(
            getattr(self, "runtime_support_packages", [])
        )
        _nofollow_jit = self._JIT_NOFOLLOW_PACKAGES | runtime_dependency_packages
        for _jit_pkg in sorted(_nofollow_jit):
            cmd.append(f"--nofollow-import-to={_jit_pkg}")

        # Auto-discover stdlib modules that the raw-copied JIT packages
        # import transitively.  Nuitka can't discover them because the
        # packages are excluded via --nofollow-import-to, so we trace
        # them in a subprocess and include them explicitly.
        if runtime_dependency_packages and not player_module:
            for _stdlib_mod in self._discover_jit_stdlib_deps():
                cmd.append(f"--include-module={_stdlib_mod}")

        # Numba's parallel backend imports multiprocessing when compiling a kernel.
        # Import tracing misses that lazy import, so include multiprocessing
        # when bundling the JIT dependencies.
        if not player_module and _nofollow_jit & self._JIT_NOFOLLOW_PACKAGES:
            cmd.append("--include-module=multiprocessing")

        if not player_module:
            for pkg in self.extra_include_packages:
                if pkg not in _nofollow_jit:
                    cmd.append(f"--include-package={pkg}")

            for pattern in self.extra_include_data:
                cmd.append(f"--include-package-data={pattern}")

        # Product metadata (Windows)
        if sys.platform == "win32":
            cmd.append(f"--product-name={self.product_name}")
            cmd.append(f"--file-version={self.file_version}")
            cmd.append(f"--product-version={self.file_version}")

            if self.icon_path and os.path.isfile(self.icon_path):
                ico = self._ensure_ico(self.icon_path)
                if ico:
                    cmd.append(f"--windows-icon-from-ico={ico}")

        # Exclude heavy dev/test modules that aren't needed at runtime
        for mod in ("tkinter", "unittest", "test", "pip",
                    "setuptools", "distutils", "ensurepip"):
            cmd.append(f"--nofollow-import-to={mod}")

        cmd.append(self._staged_entry)
        return cmd

    # ------------------------------------------------------------------
    # Auto-discover JIT package stdlib dependencies
    # ------------------------------------------------------------------

    def _discover_jit_stdlib_deps(self) -> List[str]:
        """Import raw_copy_packages in the builder Python and return the
        set of stdlib top-level modules they transitively load.

        This replaces the manual list approach — numba/llvmlite/numpy
        pull in dozens of stdlib modules (email, csv, html, http, …)
        that Nuitka cannot discover because we exclude these packages
        via --nofollow-import-to.
        """
        import time as _time
        _t0 = _time.perf_counter()

        pkgs_arg = ",".join(sorted(
            set(self.raw_copy_packages)
            | set(getattr(self, "runtime_support_packages", []))
        ))
        # The subprocess: record modules before vs after importing the
        # packages, then report only stdlib top-level names.
        trace_script = (
            "import sys; "
            "before = set(sys.modules); "
            "pkgs = '$PKGS'.split(','); "
            "[__import__(p) for p in pkgs]; "
            "after = set(sys.modules); "
            "new = {m.split('.')[0] for m in after - before}; "
            "stdlib = sorted(new & sys.stdlib_module_names); "
            "print(','.join(stdlib))"
        ).replace("$PKGS", pkgs_arg)

        try:
            result = _nb_mod()._run_python(
                self._builder_python,
                ["-c", trace_script],
                timeout=120,
            )
            if result.returncode != 0 or not result.stdout.strip():
                Debug.log_warning(
                    f"JIT stdlib trace failed (exit {result.returncode}): "
                    f"{(result.stderr or '').strip()[:200]}"
                )
                return []

            mods = [m for m in result.stdout.strip().split(",") if m]
            Debug.log_internal(
                f"  JIT stdlib trace: {len(mods)} modules in "
                f"{_time.perf_counter() - _t0:.2f}s  "
                f"({', '.join(mods[:10])}{'…' if len(mods) > 10 else ''})"
            )
            return mods
        except Exception as exc:
            Debug.log_warning(f"JIT stdlib trace error: {exc}")
            return []

    # ------------------------------------------------------------------
    # Nuitka execution
    # ------------------------------------------------------------------

    def _run_nuitka(
        self,
        cmd: List[str],
        on_progress: Optional[Callable[[str, float], None]],
        cancel_event: Optional[threading.Event] = None,
    ) -> str:
        """Run Nuitka as a subprocess and stream output.  Returns dist dir."""
        if cancel_event is not None and cancel_event.is_set():
            raise BuildCancelled()

        if sys.platform == "win32" and not _nb_mod()._has_msvc_toolchain():
            raise RuntimeError("Compiling a Player runtime requires Microsoft Visual C++ Build Tools (MSVC).")
        alias = _nb_mod()._windows_ascii_build_alias(self._build_cache_root)
        process_build_root = alias or self._build_cache_root
        try:
            return self._run_nuitka_process(
                cmd,
                on_progress,
                cancel_event,
                process_build_root=process_build_root,
            )
        finally:
            _nb_mod()._remove_windows_build_alias(alias)

    def _run_nuitka_process(
        self,
        cmd: List[str],
        on_progress: Optional[Callable[[str, float], None]],
        cancel_event: Optional[threading.Event],
        *,
        process_build_root: str,
    ) -> str:
        """Execute Nuitka through the compiler-visible build-cache path."""

        process_staging_dir = os.path.join(
            process_build_root,
            *relative_path(self._staging_dir, self._build_cache_root).split("/"),
        )
        process_nuitka_cache_dir = os.path.join(process_build_root, "Nuitka")
        process_cmd = [
            str(argument).replace(self._build_cache_root, process_build_root)
            for argument in cmd
        ]

        env = os.environ.copy()

        # Redirect TEMP / TMP to an ASCII-safe location so MinGW's
        # std::filesystem never encounters non-ASCII characters.
        safe_tmp = os.path.join(process_staging_dir, "_tmp")
        os.makedirs(safe_tmp, exist_ok=True)
        env["TEMP"] = safe_tmp
        env["TMP"] = safe_tmp

        safe_profile = os.path.join(process_staging_dir, "_profile")
        safe_local_appdata = os.path.join(safe_profile, "AppData", "Local")
        safe_roaming_appdata = os.path.join(safe_profile, "AppData", "Roaming")
        for path in (safe_profile, safe_local_appdata, safe_roaming_appdata):
            os.makedirs(path, exist_ok=True)

        env["USERPROFILE"] = safe_profile
        env["HOME"] = safe_profile
        env["LOCALAPPDATA"] = safe_local_appdata
        env["APPDATA"] = safe_roaming_appdata
        if sys.platform == "win32":
            drive, tail = os.path.splitdrive(safe_profile)
            env["HOMEDRIVE"] = drive or "C:"
            env["HOMEPATH"] = tail or "\\"

        # Use a persistent cache directory so Nuitka can reuse compiled C
        # code across builds — this is the single biggest speed win.
        os.makedirs(process_nuitka_cache_dir, exist_ok=True)
        env["NUITKA_CACHE_DIR"] = process_nuitka_cache_dir

        # If we switch away from the current interpreter to a reusable build
        # venv, preserve the current import roots so Nuitka can still resolve
        # the live Infernux package and project-installed dependencies.
        pythonpath_entries: list[str] = []
        existing_pythonpath = env.get("PYTHONPATH", "")
        if existing_pythonpath:
            pythonpath_entries.extend([p for p in existing_pythonpath.split(os.pathsep) if p])
        pythonpath_entries.extend(
            path for path in sys.path
            if path and os.path.isdir(path)
        )
        if pythonpath_entries:
            env["PYTHONPATH"] = os.pathsep.join(_nb_mod()._dedupe_paths(pythonpath_entries))

        if sys.platform == "win32":
            env = _nb_mod()._ensure_windows_msvc_environment(env)
        elif sys.platform.startswith("linux"):
            requested = env.get("CC")
            compiler = (
                _which_in_env(requested, env) if requested
                else _which_in_env("gcc", env) or _which_in_env("clang", env)
            )
            if compiler:
                # GCC's LTO objects must reach its own linker even when a cross SDK is on PATH.
                env["CC"] = compiler
                _set_env_paths(env, "PATH", [os.path.dirname(compiler), *_split_env_paths(env["PATH"])])
            elif not requested:
                raise RuntimeError("Compiling a Player runtime requires a C compiler (gcc or clang).")

        from infernux.runtime_utf8 import apply_utf8_defaults

        env = apply_utf8_defaults(env)

        import time as _time
        _nuitka_proc_t0 = _time.perf_counter()
        process_group_args = (
            {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
            if sys.platform == "win32"
            else {"start_new_session": True}
        )
        proc = subprocess.Popen(
            process_cmd,
            executable=process_executable_path(process_cmd[0]),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            cwd=process_staging_dir,
            **process_group_args,
        )

        lines_collected: List[str] = []
        output_queue: queue.Queue[Optional[str]] = queue.Queue()

        def _read_output() -> None:
            try:
                if proc.stdout is not None:
                    for output_line in proc.stdout:
                        output_queue.put(output_line)
            finally:
                output_queue.put(None)

        reader = threading.Thread(target=_read_output, name="InfernuxNuitkaOutput", daemon=True)
        reader.start()
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise BuildCancelled()
                try:
                    line = output_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                if line is None:
                    break
                line = line.rstrip()
                lines_collected.append(line)
                if on_progress:
                    # Crude progress: Nuitka logs many lines; we map to 10%–85%
                    pct = min(0.85, 0.10 + len(lines_collected) * 0.001)
                    on_progress(line[-80:] if len(line) > 80 else line, pct)
        except BuildCancelled:
            _nb_mod()._terminate_process_tree(proc)
            reader.join(timeout=2.0)
            raise
        except Exception:
            _nb_mod()._terminate_process_tree(proc)
            reader.join(timeout=2.0)
            raise

        proc.wait()
        reader.join(timeout=2.0)
        _nuitka_elapsed = _time.perf_counter() - _nuitka_proc_t0
        Debug.log_internal(
            f"  Nuitka subprocess finished in {_nuitka_elapsed:.1f}s  "
            f"({len(lines_collected)} output lines, exit {proc.returncode})"
        )

        if proc.returncode != 0:
            tail = "\n".join(lines_collected[-30:])
            diagnostics = self._read_scons_diagnostics()
            if diagnostics:
                tail = tail + "\n\n" + diagnostics
            raise RuntimeError(
                f"Nuitka compilation failed (exit code {proc.returncode}).\n"
                f"Last output:\n{tail}"
            )

        if self.player_module:
            module_path = _nb_mod()._find_player_module_output(self._staging_dir)
            dist_dir = os.path.join(self._staging_dir, "boot.dist")
            os.makedirs(dist_dir, exist_ok=True)
            shutil.move(module_path, os.path.join(dist_dir, os.path.basename(module_path)))
            return dist_dir

        # Nuitka places standalone output in <staging_dir>/boot.dist/
        dist_dir = os.path.join(self._staging_dir, "boot.dist")
        if not os.path.isdir(dist_dir):
            raise RuntimeError(
                f"Nuitka dist directory not found: {dist_dir}\n"
                "Compilation may have failed silently."
            )
        return dist_dir

    def _read_scons_diagnostics(self) -> str:
        build_dir = os.path.join(self._staging_dir, "boot.build")
        chunks: list[str] = []
        for filename in ("scons-report.txt", "scons-error-report.txt"):
            path = os.path.join(build_dir, filename)
            if not os.path.isfile(path):
                continue
            try:
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    text = f.read().strip()
            except OSError as _exc:
                Debug.log(f"[Suppressed] {type(_exc).__name__}: {_exc}")
                continue
            if text:
                chunks.append(f"--- {filename} ---\n{text[-5000:]}")
        return "\n\n".join(chunks)
