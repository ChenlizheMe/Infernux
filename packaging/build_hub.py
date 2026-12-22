"""Build the Hub and installer through MSBuild with Nuitka's MSVC backend."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Mapping

from installer.payload import (
    BUNDLED_ENGINES_DIR,
    HUB_PAYLOAD_ARCHIVE,
    create_payload_archive,
)
from hub_release import (
    host_platform_id, project_hub_version as _project_version,
    project_version, project_build_number, release_tag_for,
)
from private_python_runtime import PYTHON_VERSION, is_current_private_runtime_marker
from python_runtime_catalog import DEFAULT_PYTHON_RUNTIME


_VISUAL_STUDIO_GENERATOR_PREFIX = "Visual Studio "
_VISUAL_STUDIO_GENERATOR_RE = re.compile(
    rf"^\s*\*?\s*({_VISUAL_STUDIO_GENERATOR_PREFIX}\d+\s+\d{{4}})\s+=",
    re.MULTILINE,
)
_FORBIDDEN_WINDOWS_RUNTIME_IMPORTS = (
    "libgcc_s_",
    "libstdc++",
    "libwinpthread",
    "msys-",
)
_QT_PLUGIN_DIR = "PySide6/qt-plugins"


def _validate_hub_toolchain() -> None:
    """Reject unqualified compiler/Qt pairs before producing a distribution."""
    requirements = Path(__file__).with_name("hub-build-requirements.txt")
    for line in requirements.read_text(encoding="utf-8").splitlines():
        if "==" not in line or line.startswith("#"):
            continue
        name, expected = line.split("==", 1)
        name = name.split("[", 1)[0]
        actual = importlib.metadata.version(name)
        if actual != expected:
            raise RuntimeError(
                f"Hub packaging requires {name}=={expected}, found {actual}. "
                "Install packaging/hub-build-requirements.txt in the build environment."
            )
# Qt pieces the Hub and installer never load. Nuitka matches these against the
# distribution-relative destination path (case-insensitively on Windows).
# - PDF: only the qpdf image-format plugin pulls in Qt6Pdf (~4.6 MB).
# - Image formats: Qt GUIs here load PNG only (built into QtGui); icons are
#   painted with QPainter. qico is kept for platform .ico handling.
# - qdirect2d: alternative experimental Windows platform; qwindows is used.
_QT_EXCLUDED_DLL_PATTERNS = (
    f"{_QT_PLUGIN_DIR}/imageformats/*qpdf.*",
    "*Qt6Pdf.*",
    *(
        f"{_QT_PLUGIN_DIR}/imageformats/*{name}.*"
        for name in ("qjpeg", "qwebp", "qtiff", "qgif", "qicns", "qtga", "qwbmp")
    ),
    f"{_QT_PLUGIN_DIR}/platforms/*qdirect2d.*",
)
# SVG is only dropped on Windows, where file dialogs are native. Linux Qt file
# dialogs can resolve SVG icon themes through the svg icon engine.
_QT_EXCLUDED_WINDOWS_DLL_PATTERNS = (
    f"{_QT_PLUGIN_DIR}/imageformats/*qsvg.*",
    f"{_QT_PLUGIN_DIR}/iconengines/*qsvgicon.*",
    "*Qt6Svg.*",
)


def _qt_excluded_dll_patterns() -> tuple[str, ...]:
    if os.name == "nt":
        return _QT_EXCLUDED_DLL_PATTERNS + _QT_EXCLUDED_WINDOWS_DLL_PATTERNS
    return _QT_EXCLUDED_DLL_PATTERNS


def _qt_trim_options() -> list[str]:
    return [
        # Nuitka only adds Qt translations for QtWebEngine; the Hub translates
        # itself through i18n.py, so keep them out even if WebEngine appears.
        "--noinclude-qt-translations",
        *(f"--noinclude-dlls={pattern}" for pattern in _qt_excluded_dll_patterns()),
    ]


def _untrimmed_qt_files(distribution: Path) -> list[Path]:
    import fnmatch

    patterns = [os.path.normcase(pattern) for pattern in _qt_excluded_dll_patterns()]
    leftovers = []
    for path in distribution.rglob("*"):
        if not path.is_file():
            continue
        relative = os.path.normcase(path.relative_to(distribution).as_posix())
        if any(fnmatch.fnmatch(relative, pattern) for pattern in patterns):
            leftovers.append(path)
    return sorted(leftovers)


def _font_data_option(packaging_dir: Path) -> str:
    """Ship the Hub/installer UI fonts and their OFL licenses together."""
    return (
        f"--include-data-dir={packaging_dir / 'resources' / 'fonts'}="
        "resources/fonts"
    )


def _project_engine_release(source_root: Path) -> str:
    return release_tag_for(project_version(source_root), project_build_number(source_root)).removeprefix("v")


def _bundled_engine_wheel(release_dir: Path, expected: str) -> Path | None:
    """Return the host engine wheel of this exact release, or ``None``.

    The installer embeds it so a fresh install can create its first project
    offline. More than one candidate is ambiguous and fails the build.
    """
    from version_manager import (
        wheel_platform_compatible,
        wheel_python_version,
        wheel_release,
    )
    from wheel_identity import validate_wheel_identity

    candidates = sorted(
        path
        for path in (release_dir.glob("infernux-*.whl") if release_dir.is_dir() else ())
        if path.is_file()
        and wheel_release(path.name) == expected
        and wheel_platform_compatible(path.name)
    )
    if not candidates:
        return None
    if len(candidates) > 1:
        raise RuntimeError(
            f"Found {len(candidates)} Infernux {expected} engine wheels for this "
            f"platform in {release_dir}; the installer can embed exactly one: "
            + ", ".join(path.name for path in candidates)
        )
    wheel = candidates[0]
    if wheel_python_version(wheel.name) != DEFAULT_PYTHON_RUNTIME.series:
        raise RuntimeError(
            f"The engine wheel {wheel.name} does not target the installer's default "
            f"Python {DEFAULT_PYTHON_RUNTIME.series} runtime."
        )
    validate_wheel_identity(str(wheel))
    return wheel


def _validate_runtime_bundle(bundle_path: Path) -> None:
    runtime_prefix = f"{DEFAULT_PYTHON_RUNTIME.directory_name}/"
    marker_name = runtime_prefix + ".infernux-private-python-runtime.json"
    try:
        with zipfile.ZipFile(bundle_path) as bundle:
            payload_members = [
                name.replace("\\", "/")
                for name in bundle.namelist()
                if name and not name.endswith("/")
            ]
            if not payload_members or any(
                not name.startswith(runtime_prefix) for name in payload_members
            ):
                raise RuntimeError(
                    "The private Python runtime bundle contains files outside the "
                    f"default Python {DEFAULT_PYTHON_RUNTIME.series} runtime. "
                    "Clear the preset staging runtime directory and rebuild "
                    "prepare_bundled_python_runtime."
                )
            marker = json.loads(bundle.read(marker_name))
            compressions = {
                info.compress_type for info in bundle.infolist() if not info.is_dir()
            }
    except RuntimeError:
        raise
    except (OSError, KeyError, json.JSONDecodeError, zipfile.BadZipFile) as exc:
        raise RuntimeError(
            "The private Python runtime bundle is invalid or missing its provenance marker. "
            "Rebuild prepare_bundled_python_runtime before packaging Infernux Hub."
        ) from exc

    if not is_current_private_runtime_marker(marker):
        raise RuntimeError(
            "The private Python runtime bundle is stale or does not match the pinned "
            f"Python {PYTHON_VERSION} archive. Rebuild prepare_bundled_python_runtime."
        )
    if compressions != {zipfile.ZIP_LZMA}:
        raise RuntimeError(
            "The private Python runtime bundle is not LZMA-compressed (stale bundle "
            "format). Clear the preset staging runtime directory and rebuild "
            "prepare_bundled_python_runtime."
        )


def _run(
    command: list[str],
    *,
    cwd: Path,
    env: Mapping[str, str] | None = None,
) -> None:
    subprocess.run(command, cwd=cwd, env=env, check=True)


def _nuitka_build_environment(
    build_env: Mapping[str, str] | None,
    build_dir: Path,
) -> Mapping[str, str] | None:
    if build_env is None:
        return None

    temp_dir = _nuitka_temp_directory(build_env, build_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)
    env = dict(build_env)
    for name in ("TEMP", "TMP", "TMPDIR"):
        env[name] = str(temp_dir)
    return env


def _nuitka_temp_directory(
    build_env: Mapping[str, str],
    build_dir: Path,
) -> Path:
    temp_dir = build_dir / "temp"
    try:
        str(temp_dir).encode("ascii")
    except UnicodeEncodeError:
        program_data = Path(build_env.get("ProgramData", r"C:\ProgramData"))
        digest = hashlib.sha256(str(build_dir).encode("utf-8")).hexdigest()[:16]
        temp_dir = program_data / "Infernux" / "BuildTemp" / digest
    try:
        str(temp_dir).encode("ascii")
    except UnicodeEncodeError as exc:
        raise RuntimeError(
            "Hub packaging needs an ASCII-only temporary directory. Set "
            "ProgramData to an ASCII path and rebuild."
        ) from exc
    return temp_dir


def _require_msbuild_generator(cmake_generator: str) -> None:
    if os.name == "nt" and not cmake_generator.startswith(
        _VISUAL_STUDIO_GENERATOR_PREFIX
    ):
        raise RuntimeError(
            "Windows Hub packaging must be launched by the Visual Studio/MSBuild "
            "CMake preset. Run: cmake --build --preset windows-hub-installer"
        )


def _available_visual_studio_generators() -> list[str]:
    """Return CMake's Visual Studio generators, newest first.

    The list is intentionally obtained from the installed CMake instead of
    encoding release names in the repository.  A newer CMake/VS pair therefore
    becomes usable without a source change, while older machines naturally
    fall back to the newest generator they do support.
    """
    configured = os.environ.get("CMAKE_GENERATOR", "").strip()
    candidates: list[str] = []
    if configured.startswith(_VISUAL_STUDIO_GENERATOR_PREFIX):
        candidates.append(configured)
    try:
        result = subprocess.run(
            ["cmake", "--help"],
            check=True,
            capture_output=True,
            text=True,
            errors="replace",
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            "CMake is required to discover a Visual Studio generator."
        ) from exc
    candidates.extend(match.group(1) for match in _VISUAL_STUDIO_GENERATOR_RE.finditer(result.stdout))

    def sort_key(generator: str) -> tuple[int, int]:
        match = re.search(r"Visual Studio (\d+) (\d{4})$", generator)
        return (int(match.group(1)), int(match.group(2))) if match else (-1, -1)

    ordered = sorted(set(candidates), key=sort_key, reverse=True)
    if configured.startswith(_VISUAL_STUDIO_GENERATOR_PREFIX):
        ordered.remove(configured)
        ordered.insert(0, configured)
    return ordered


def _find_visual_studio(cmake_generator: str = "") -> Path:
    configured_instance = os.environ.get("CMAKE_GENERATOR_INSTANCE", "").strip()
    if configured_instance:
        return Path(configured_instance)
    program_files_x86 = os.environ.get("ProgramFiles(x86)")
    if not program_files_x86:
        raise RuntimeError(
            "ProgramFiles(x86) is unavailable; Visual Studio cannot be located"
        )
    vswhere = (
        Path(program_files_x86)
        / "Microsoft Visual Studio"
        / "Installer"
        / "vswhere.exe"
    )
    if not vswhere.is_file():
        raise RuntimeError(f"Visual Studio locator is missing: {vswhere}")
    arguments = [
        str(vswhere),
        "-latest",
        "-products",
        "*",
        "-requires",
        "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
    ]
    # Keep the compiler environment paired with the selected CMake generator.
    # This matters when multiple Visual Studio installations are present: a
    # generator for one installation must not inherit vcvars from the other.
    generator_match = re.fullmatch(
        rf"{re.escape(_VISUAL_STUDIO_GENERATOR_PREFIX)}(\d+)\s+\d{{4}}",
        cmake_generator.strip(),
    )
    if generator_match:
        major = int(generator_match.group(1))
        arguments[1:1] = ["-version", f"[{major}.0,{major + 1}.0)"]
    arguments.extend(("-property", "installationPath"))
    result = subprocess.run(
        arguments,
        check=True,
        capture_output=True,
        text=True,
    )
    installation_text = result.stdout.strip()
    installation = Path(installation_text)
    if not installation_text or not installation.is_dir():
        raise RuntimeError(
            "Visual Studio with the Desktop development with C++ workload is required"
        )
    return installation


def _select_msbuild_generator(requested: str = "") -> str:
    """Select the first CMake generator whose VS installation is usable."""
    if requested.strip():
        _require_msbuild_generator(requested)
        _find_visual_studio(requested)
        return requested.strip()

    failures: list[str] = []
    for generator in _available_visual_studio_generators():
        try:
            _find_visual_studio(generator)
        except RuntimeError as exc:
            failures.append(f"{generator}: {exc}")
            continue
        return generator
    details = "\n".join(failures[-3:])
    raise RuntimeError(
        "No usable Visual Studio generator was found in CMake's generator list. "
        "Install a Visual Studio C++ workload and make sure `cmake --help` lists "
        "its generator.\n"
        f"Details:\n{details}"
    )


def _is_mingw_path(path: str) -> bool:
    normalized = path.replace("/", "\\").casefold()
    return "\\mingw" in normalized or "\\msys" in normalized


def _msvc_build_environment(
    cmake_generator: str = "",
) -> tuple[dict[str, str], dict[str, str]]:
    installation = _find_visual_studio(cmake_generator)
    vcvars = installation / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    msbuild = installation / "MSBuild" / "Current" / "Bin" / "MSBuild.exe"
    if not vcvars.is_file() or not msbuild.is_file():
        raise RuntimeError(
            f"Visual Studio C++/MSBuild tools are incomplete under {installation}"
        )

    result = subprocess.run(
        f'cmd.exe /u /d /c call "{vcvars}" >nul && set',
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-16-le",
    )
    env = dict(os.environ)
    for line in result.stdout.splitlines():
        if "=" not in line or line.startswith("="):
            continue
        key, value = line.split("=", 1)
        # Windows keys are case-insensitive. A plain dict must not send both
        # SystemRoot and SYSTEMROOT (or damaged non-ASCII user paths) downstream.
        env[key.upper()] = value

    # A Conda environment can expose mingw-w64 ahead of Visual Studio. Nuitka is
    # forced to MSVC below, and removing these entries prevents helper/tool lookup
    # or a future Nuitka change from silently selecting MinGW.
    env["PATH"] = os.pathsep.join(
        part
        for part in env.get("PATH", "").split(os.pathsep)
        if not _is_mingw_path(part)
    )
    for key in ("CC", "CXX", "AR", "LD"):
        env.pop(key, None)

    tools: dict[str, str] = {
        "msbuild": str(msbuild),
        "visual_studio": str(installation),
    }
    for executable in ("cl.exe", "link.exe", "dumpbin.exe", "rc.exe"):
        resolved = shutil.which(executable, path=env.get("PATH"))
        if not resolved:
            raise RuntimeError(
                f"Required MSVC tool is unavailable after vcvars64: {executable}"
            )
        tools[executable.removesuffix(".exe")] = resolved

    for executable in ("cl", "link", "dumpbin"):
        if not Path(tools[executable]).is_relative_to(installation):
            raise RuntimeError(
                f"{executable}.exe did not resolve to Visual Studio: "
                f"{tools[executable]}"
            )
    return env, tools


def _windows_file_version(version: str) -> str:
    numeric = version.split("-", 1)[0].split("+", 1)[0]
    parts = numeric.split(".")
    if not 1 <= len(parts) <= 4 or any(not part.isdigit() for part in parts):
        raise RuntimeError(
            f"Cannot convert project version to a Windows file version: {version}"
        )
    revision = version.split("-", 1)[1] if "-" in version else "0"
    if len(parts) == 3 and revision.isdigit():
        return ".".join(parts + [revision])
    return ".".join(parts + ["0"] * (4 - len(parts)))


def _windows_metadata_options(
    source_root: Path,
    *,
    product_name: str,
    description: str,
    original_filename: str,
) -> list[str]:
    file_version = _windows_file_version(_project_version(source_root))
    icon = source_root / "python" / "infernux" / "resources" / "icons" / "icon.ico"
    if not icon.is_file():
        raise RuntimeError(f"Windows application icon is missing: {icon}")
    return [
        "--company-name=Infernux",
        f"--product-name={product_name}",
        f"--file-version={file_version}",
        f"--product-version={file_version}",
        f"--file-description={description}",
        f"--windows-icon-from-ico={icon}",
        "--copyright=Copyright (c) Infernux contributors",
        f"--trademarks={product_name}",
        f"--output-filename={original_filename}",
    ]


def _common_nuitka_command(
    output_dir: Path,
    source_root: Path,
    *,
    product_name: str,
    description: str,
    original_filename: str,
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "nuitka",
        "--enable-plugin=pyside6",
        f"--user-package-configuration-file={source_root / 'packaging' / 'hub.nuitka-package.config.yml'}",
        "--assume-yes-for-downloads",
        f"--output-dir={output_dir}",
    ]
    if os.name == "nt":
        # This is a hard publishing contract. Toolchain reports and the final PE
        # are verified after compilation, so Nuitka cannot silently fall back.
        command.extend(["--windows-console-mode=disable", "--msvc=latest"])
        command.extend(
            _windows_metadata_options(
                source_root,
                product_name=product_name,
                description=description,
                original_filename=original_filename,
            )
        )
    else:
        command.append(f"--output-filename={original_filename}")
    command.extend(_qt_trim_options())
    if sys.platform.startswith("linux"):
        for package in (
            "libxcb-cursor0", "libxcb-icccm4", "libxcb-image0", "libxcb-keysyms1",
            "libxcb-render-util0", "libxcb-util1", "libxkbcommon-x11-0",
        ):
            command.append(
                f"--include-data-file=/usr/share/doc/{package}/copyright="
                f"licenses/{package}.txt"
            )
    return command


def _validate_msvc_reports(output_dir: Path) -> list[Path]:
    reports = sorted(output_dir.rglob("scons-report.txt"))
    if not reports:
        raise RuntimeError(
            f"Nuitka did not produce a compiler report under {output_dir}"
        )
    required = (
        "msvc_mode=True",
        "mingw_mode=False",
        "gcc_mode=False",
        "clang_mode=False",
        "LINK=link",
        "MSVC_InstallDirectory=",
    )
    for report in reports:
        text = report.read_text(encoding="utf-8", errors="replace")
        missing = [marker for marker in required if marker not in text]
        if missing:
            raise RuntimeError(
                f"Nuitka compiler report is not an MSVC-only build: {report} "
                f"(missing {', '.join(missing)})"
            )
    return reports


def _validate_windows_pe(executable: Path, env: Mapping[str, str]) -> None:
    dumpbin = shutil.which("dumpbin.exe", path=env.get("PATH"))
    if not dumpbin:
        raise RuntimeError(
            "dumpbin.exe is required to validate Windows release binaries"
        )
    headers = subprocess.run(
        [dumpbin, "/headers", str(executable)],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        encoding="utf-8",
        errors="replace",
    ).stdout.casefold()
    dependents = subprocess.run(
        [dumpbin, "/dependents", str(executable)],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        encoding="utf-8",
        errors="replace",
    ).stdout.casefold()
    if "linker version" not in headers or "machine (x64)" not in headers:
        raise RuntimeError(f"Unexpected Windows PE produced for {executable}")
    forbidden = [
        name for name in _FORBIDDEN_WINDOWS_RUNTIME_IMPORTS if name in dependents
    ]
    if forbidden:
        raise RuntimeError(
            f"MinGW/MSYS runtime imports were found in {executable}: "
            f"{', '.join(forbidden)}"
        )


def _validate_windows_payload(payload: Path, env: Mapping[str, str]) -> None:
    binaries = sorted(
        path
        for path in payload.rglob("*")
        if path.is_file() and path.suffix.casefold() in {".exe", ".dll", ".pyd"}
    )
    if not binaries:
        raise RuntimeError(f"Hub payload contains no Windows binaries: {payload}")
    for binary in binaries:
        lowered_name = binary.name.casefold()
        if any(name in lowered_name for name in _FORBIDDEN_WINDOWS_RUNTIME_IMPORTS):
            raise RuntimeError(
                f"MinGW/MSYS runtime file was bundled into the Hub: {binary}"
            )
        _validate_windows_pe(binary, env)


def _write_toolchain_receipt(
    destination: Path,
    *,
    cmake_generator: str,
    tools: Mapping[str, str],
    reports: list[Path],
) -> None:
    destination.write_text(
        json.dumps(
            {
                "build_driver": "MSBuild",
                "cmake_generator": cmake_generator,
                "compiler": "MSVC",
                "visual_studio": tools["visual_studio"],
                "msbuild": tools["msbuild"],
                "cl": tools["cl"],
                "link": tools["link"],
                "reports": [str(path) for path in reports],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _build_hub(
    source_root: Path,
    build_dir: Path,
    package_dir: Path,
    *,
    cmake_generator: str,
    build_env: Mapping[str, str] | None,
    tools: Mapping[str, str] | None,
) -> None:
    packaging_dir = source_root / "packaging"
    runtime_bundle = package_dir / "runtime" / "runtime_bundle.zip"
    linux_updater = packaging_dir / "hub_update_apply.py"
    if not runtime_bundle.is_file():
        raise RuntimeError(
            "The private Python runtime bundle is missing. Build the "
            "prepare_bundled_python_runtime target before packaging Infernux Hub."
        )
    _validate_runtime_bundle(runtime_bundle)
    output_dir = build_dir / "nuitka"
    shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    command = _common_nuitka_command(
        output_dir,
        source_root,
        product_name="Infernux",
        description="Infernux game engine management platform",
        original_filename="Infernux Hub.exe" if os.name == "nt" else "Infernux Hub",
    ) + [
        "--standalone",
        # notification_dialog/discussion_view fetch HTTPS through QtNetwork,
        # which needs a TLS backend plugin (schannel on Windows, OpenSSL on
        # Linux). Nuitka includes this family by default; keep it explicit.
        "--include-qt-plugins=tls",
        (
            f"--include-data-file={packaging_dir / 'resources' / 'icon.png'}="
            "resources/icon.png"
        ),
        _font_data_option(packaging_dir),
        (
            f"--include-data-file={runtime_bundle}="
            "InfernuxHubData/runtime/runtime_bundle.zip"
        ),
        (
            f"--include-data-file={linux_updater}="
            "InfernuxHubData/updater/hub_update_apply.py"
        ),
        (
            f"--include-data-file={packaging_dir / 'hub_uninstall.ps1'}="
            "InfernuxHubData/uninstaller/hub_uninstall.ps1"
        ),
        "--nofollow-import-to=infernux,numpy,scipy,pandas,matplotlib,cv2,PIL,tkinter",
    ]
    if sys.platform == "darwin":
        command.append("--macos-create-app-bundle")
    command.append(str(packaging_dir / "launcher.py"))
    process_env = _nuitka_build_environment(build_env, build_dir)
    process_env = dict(os.environ if process_env is None else process_env)
    # Nuitka needs the shared source module, not arbitrary operator import roots.
    process_env["PYTHONPATH"] = str(source_root / "python")
    _run(command, cwd=packaging_dir, env=process_env)
    reports = _validate_msvc_reports(output_dir) if os.name == "nt" else []

    candidates = [output_dir / "launcher.dist", output_dir / "launcher.app"]
    produced = next((path for path in candidates if path.exists()), None)
    if produced is None:
        raise RuntimeError(
            f"Nuitka did not produce a standalone Hub under {output_dir}"
        )

    destination = package_dir / "hub"
    shutil.rmtree(destination, ignore_errors=True)
    if produced.is_dir():
        shutil.copytree(produced, destination)
        leftovers = _untrimmed_qt_files(destination)
        if leftovers:
            print(
                "WARNING: Nuitka kept Qt files the Hub excludes: "
                + ", ".join(path.relative_to(destination).as_posix() for path in leftovers),
                file=sys.stderr,
            )
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(produced, destination)

    version_file = destination / "hub-version.json"
    version_file.write_text(
        '{\n  "version": "' + _project_version(source_root) + '"\n}\n',
        encoding="utf-8",
    )
    if os.name == "nt":
        assert build_env is not None and tools is not None
        _validate_windows_payload(destination, build_env)
        _write_toolchain_receipt(
            build_dir / "hub-build-toolchain.json",
            cmake_generator=cmake_generator,
            tools=tools,
            reports=reports,
        )


def _build_installer(
    source_root: Path,
    build_dir: Path,
    package_dir: Path,
    *,
    release_dir: Path,
    build_env: Mapping[str, str] | None,
) -> None:
    packaging_dir = source_root / "packaging"
    hub_payload = package_dir / "hub"
    if not hub_payload.is_dir():
        raise RuntimeError(f"Hub payload does not exist: {hub_payload}")

    output_dir = build_dir / "nuitka"
    shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    extra_payload: dict[str, Path] = {}
    engine_wheel = _bundled_engine_wheel(release_dir, _project_engine_release(source_root))
    if engine_wheel is None:
        print(
            "WARNING: no engine wheel for this release and platform was found in "
            f"{release_dir}; the installer will not support creating a first "
            "project offline. Build the wheel preset before the installer.",
            file=sys.stderr,
        )
    else:
        print(f"Embedding engine wheel for offline first project: {engine_wheel.name}")
        extra_payload[(BUNDLED_ENGINES_DIR / engine_wheel.name).as_posix()] = engine_wheel
    payload_archive = create_payload_archive(
        hub_payload, build_dir / HUB_PAYLOAD_ARCHIVE, extra_payload
    )
    command = _common_nuitka_command(
        output_dir,
        source_root,
        product_name="Infernux",
        description="Installer for the Infernux game engine management platform",
        original_filename=(
            "InfernuxHubInstaller.exe"
            if os.name == "nt"
            else "InfernuxHubInstaller"
        ),
    ) + [
        "--onefile",
        (
            f"--include-data-file={packaging_dir / 'resources' / 'icon.png'}="
            "resources/icon.png"
        ),
        _font_data_option(packaging_dir),
        f"--include-data-file={payload_archive}=payload/{HUB_PAYLOAD_ARCHIVE}",
    ]
    # Modern Per-User installer defaults to asInvoker (Medium IL, zero UAC prompt).
    # Machine-wide (--all-users) dynamically requests UAC elevation via ShellExecuteW("runas").
    command.append(str(packaging_dir / "installer_gui.py"))
    process_env = _nuitka_build_environment(build_env, build_dir)
    process_env = dict(os.environ if process_env is None else process_env)
    process_env["PYTHONPATH"] = str(source_root / "python")
    _run(command, cwd=packaging_dir, env=process_env)
    if os.name == "nt":
        _validate_msvc_reports(output_dir)

    filename = "InfernuxHubInstaller.exe" if os.name == "nt" else "InfernuxHubInstaller"
    produced = output_dir / filename
    if not produced.is_file():
        raise RuntimeError(f"Nuitka did not produce the Hub installer at {produced}")
    if os.name == "nt":
        assert build_env is not None
        _validate_windows_pe(produced, build_env)
    release_dir.mkdir(parents=True, exist_ok=True)
    suffix = ".exe" if os.name == "nt" else ""
    release_name = f"InfernuxHubInstaller-{_project_version(source_root)}-{host_platform_id()}{suffix}"
    shutil.copy2(produced, release_dir / release_name)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=("hub", "installer"), required=True)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--build-dir", required=True)
    parser.add_argument("--package-dir", required=True)
    parser.add_argument("--release-dir")
    parser.add_argument("--cmake-generator", default="")
    args = parser.parse_args()
    if args.target == "installer" and not args.release_dir:
        parser.error("--release-dir is required for the installer target")

    _validate_hub_toolchain()

    source_root = Path(args.source_root).resolve()
    build_dir = Path(args.build_dir).resolve()
    package_dir = Path(args.package_dir).resolve()
    build_dir.mkdir(parents=True, exist_ok=True)
    package_dir.mkdir(parents=True, exist_ok=True)

    build_env: Mapping[str, str] | None = None
    tools: Mapping[str, str] | None = None
    cmake_generator = args.cmake_generator
    if os.name == "nt":
        cmake_generator = _select_msbuild_generator(cmake_generator)
        build_env, tools = _msvc_build_environment(cmake_generator)
    else:
        _require_msbuild_generator(cmake_generator)

    if args.target == "hub":
        _build_hub(
            source_root,
            build_dir,
            package_dir,
            cmake_generator=cmake_generator,
            build_env=build_env,
            tools=tools,
        )
    else:
        _build_installer(
            source_root,
            build_dir,
            package_dir,
            release_dir=Path(args.release_dir).resolve(),
            build_env=build_env,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
