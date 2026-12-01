"""
NuitkaBuilder compiles a Python entry script into a standalone native EXE
using Nuitka (Python → C → native binary). The output is a self-contained
directory containing the EXE, all required native libraries and the embedded
Python runtime.

Compiler tooling belongs to runtime publication. Consumer Player builds use
precompiled distributions and never compile a replacement when one is absent.
Release-engineering compilation retains its own build cache.
"""

from __future__ import annotations

import csv
import hashlib
import importlib
import importlib.machinery
import importlib.metadata
import importlib.util
import json
import os
import platform
import py_compile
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
from infernux.engine.path_utils import process_executable_path
from infernux.engine.build_cancellation import BuildCancelled
from infernux.engine.filesystem import remove_directory_tree
from infernux.engine.i18n import t
from infernux.engine.path_utils import path_key, relative_path, resolved_path
from infernux.engine.player_package_native import extract_pack, read_manifest, write_pack
from infernux.engine.player_service_graph import forbidden_player_service_modules
from infernux.engine.python_abi import (
    BOOTSTRAP_NATIVE_MANIFEST_FILENAME,
    BOOTSTRAP_NATIVE_MANIFEST_SCHEMA,
    LINUX_PYTHON_SHARED_PREFIX,
    PYTHON_RUNTIME_DIRECTORY,
    PYTHON_VERSION,
    WINDOWS_LIBFFI_DLL_PATTERNS,
    WINDOWS_PYTHON_DLL,
    is_editor_only_native_library,
    player_native_library_filenames,
    stdlib_extension_module_sources,
)

_MAX_RUNTIME_PACKS = 4
_RUNTIME_HASH_STATE_FILENAME = "content-hashes.json"
_RUNTIME_HASH_CACHE_MIN_BYTES = 1024 * 1024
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


from ._nuitka_runtime_pack import (
    NuitkaRuntimePackMixin,
    _BuildCancelled,
    _augment_windows_sdk_environment,
    _authoring_service_module_names,
    _capture_msvc_environment,
    _dedupe_env_paths,
    _ensure_windows_msvc_environment,
    _env_path_has_file,
    _find_msvc_environment_scripts,
    _find_player_module_output,
    _find_windows_sdk_layout,
    _force_msvc_tool_variables,
    _has_msvc_toolchain,
    _msvc_env_missing_parts,
    _msvc_env_ready,
    _publish_runtime_directory,
    _remove_windows_build_alias,
    _robocopy_path,
    _runtime_payload_matches,
    _set_env_paths,
    _split_env_paths,
    _terminate_process_tree,
    _version_sort_key,
    _visual_studio_roots_from_registry,
    _visual_studio_roots_from_vswhere,
    _which_in_env,
    _windows_ascii_build_alias,
    _windows_sdk_roots,
    _windows_sdk_roots_from_registry,
    _windows_toolchain_summary,
    _with_trailing_backslash,
)


def _run_python(python_exe: str, args: List[str], *, timeout: int = 60) -> subprocess.CompletedProcess:
    from infernux.runtime_utf8 import merge_child_env

    kwargs = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": timeout,
        "env": merge_child_env({"PYTHONDONTWRITEBYTECODE": "1"}),
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = 0x08000000
    return subprocess.run([python_exe, *args], executable=process_executable_path(python_exe), **kwargs)


def _python_version(python_exe: str) -> str:
    try:
        completed = _run_python(
            python_exe,
            ["-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"],
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError) as _exc:
        Debug.log(f"[Suppressed] {type(_exc).__name__}: {_exc}")
        return ""
    if completed.returncode != 0:
        return ""
    return (completed.stdout or "").strip()


def _is_embeddable_python_exe(python_exe: str) -> bool:
    try:
        root = os.path.dirname(resolved_path(python_exe))
        return any(name.lower().endswith("._pth") for name in os.listdir(root))
    except OSError as _exc:
        Debug.log(f"[Suppressed] {type(_exc).__name__}: {_exc}")
        return False


def _is_valid_builder_python(python_exe: str) -> bool:
    return bool(
        python_exe
        and os.path.isfile(python_exe)
        and _python_version(python_exe) == PYTHON_VERSION
        and not _is_embeddable_python_exe(python_exe)
    )


def _dedupe_paths(paths: List[str]) -> List[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for path in paths:
        if not path:
            continue
        normalized = path_key(path)
        if normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(path)
    return deduped


def _resolve_builder_python() -> str:
    if _is_valid_builder_python(sys.executable):
        return sys.executable

    raise RuntimeError(
        f"Nuitka builds must run from a non-embeddable Python {PYTHON_VERSION} "
        "environment.\n"
        "In the packaged Hub workflow, each project owns a full Python copy "
        f"under .runtime/{PYTHON_RUNTIME_DIRECTORY}/ — open the project through "
        "its runtime and build from there."
    )


def _check_builder_packages(python_exe: str, modules, requirement_files=()) -> None:
    """Check dependencies in the interpreter that will compile the Player."""
    checker = os.path.join(os.path.dirname(__file__), "project_requirements.py")
    result = _run_python(
        python_exe,
        [checker, json.dumps(list(modules)), *requirement_files],
        timeout=30,
    )
    if result.returncode:
        raise RuntimeError(f"Builder Python {python_exe}: {(result.stderr or result.stdout).strip()}")


class NuitkaBuilder(NuitkaRuntimePackMixin):
    """Wraps Nuitka compilation for Infernux standalone builds."""

    _RUNTIME_PACK_LAYOUT = "engine-native-short-name"

    # Packages that are excluded from Nuitka compilation and injected as raw
    # site-packages. NumPy and packaging are engine runtime dependencies;
    # Numba/llvmlite additionally require Python bytecode for LLVM JIT.
    _JIT_NOFOLLOW_PACKAGES = frozenset({"numba", "llvmlite", "numpy", "packaging"})
    # Build/publish helpers run in the authoring process and are not part of
    # the generated Player import graph. Changing them must not invalidate
    # the expensive Nuitka runtime cache.
    _PLAYER_POST_BUILD_ONLY_FILES = frozenset(
        {
            "engine/_build_dependencies.py",
            "engine/player_dependencies.py",
            "engine/_build_splash.py",
            "engine/build_cancellation.py",
            "engine/game_builder.py",
            "engine/player_package_audit.py",
            "engine/prebuilt_runtime.py",
        }
    )
    # Source-less Runtime.inxrt carries the GPU compiler, but not build-time
    # packagers. Keep these separate from _PLAYER_POST_BUILD_ONLY_FILES so a
    # change to their output policy still invalidates the prebuilt runtime.
    _PLAYER_RUNTIME_EXCLUDED_FILES = frozenset({
        "engine/_nuitka_runtime_pack.py",
        "engine/nuitka_builder.py",
    })
    _GAME_BUILD_EXCLUDED_PACKAGES = frozenset()
    _ENGINE_MANAGED_RUNTIME_PACKAGES = frozenset(
        {"infernux", "numba", "llvmlite", "numpy", "packaging"}
    )
    _PLAYER_NATIVE_CONTRACT_FILENAME = "PlayerNativeContract.json"
    _PLAYER_NATIVE_CONTRACT = {
        "contract": "infernux.player-native",
        "runtime_linkage": "static",
    }
    _GAME_BUILD_NOFOLLOW_MODULES = frozenset()
    # Keep the Player import graph explicit. PlayerGUI legitimately uses the
    # small viewport utility module, but none of the authoring panels,
    # previews, dialogs, or project/file-management services belong in a
    # shipped game. These guards also protect against a future transitive
    # import accidentally pulling the editor back into Nuitka's graph.
    _PLAYER_EDITOR_ONLY_MODULES = frozenset({
        "infernux.engine.bootstrap",
        "infernux.engine.bootstrap_project",
        "infernux.engine.bootstrap_inspector",
        "infernux.engine.bootstrap_wiring",
        "infernux.engine._bootstrap_panels",
        "infernux.engine._bootstrap_selection",
        "infernux.engine._bootstrap_trace",
        "infernux.engine._bootstrap_wiring",
        "infernux.engine.candidate_import",
        "infernux.engine.editor_themes",
        "infernux.engine.deferred_task",
        "infernux.engine.hierarchy_creation_service",
        "infernux.engine.i18n",
        "infernux.engine.ide_preference",
        "infernux.engine.library_sync",
        "infernux.engine.play_mode",
        "infernux.engine.preferences_store",
        "infernux.engine.project_requirements",
        "infernux.engine.project_view_settings",
        "infernux.engine._play_mode_serialization",
        "infernux.engine.resources_manager",
        "infernux.engine.reload.engine_scopes",
        "infernux.engine.scene_document_transaction",
        "infernux.engine.scene_manager",
        "infernux.engine.ui.editor_panel",
        "infernux.engine.ui.editor_services",
        "infernux.engine.ui.panel_registry",
        "infernux.engine.ui.window_manager",
        "infernux.engine.ui.project_file_ops",
        "infernux.engine.ui.asset_resource_preview",
        "infernux.engine.ui.asset_details_renderer",
        "infernux.engine.ui._asset_details_animation",
        "infernux.engine.ui._asset_details_sections",
        "infernux.engine.ui.asset_save_dialog",
        "infernux.engine.ui.inspector_components",
        "infernux.engine.ui.inspector_material",
        "infernux.engine.ui.inspector_renderstack",
        "infernux.engine.ui.render_effect_inspector",
        "infernux.engine.ui.particle_graph_editor_panel",
        "infernux.engine.ui._particle_graph_editor_inspector",
        "infernux.engine.ui.editor_restart_dialog",
        "infernux.engine.ui.node_graph_editor_panel",
        "infernux.engine.ui.animclip2d_editor_panel",
        "infernux.engine.ui.animfsm_editor_panel",
        "infernux.engine.ui.animtimeline_editor_panel",
        "infernux.engine.ui.ui_editor_panel",
        "infernux.engine.ui.scene_view_panel",
        "infernux.engine.ui.game_view_panel",
        "infernux.engine.ui.console_panel",
        "infernux.engine.ui.hierarchy_panel",
        "infernux.engine.ui.preferences_panel",
        "infernux.engine.ui.build_settings_panel",
        "infernux.engine.ui.environment_settings_panel",
        "infernux.engine.ui.tag_layer_settings",
        "infernux.engine.ui.external_document_conflict",
        "infernux.engine.ui.unsaved_changes_dialog",
        "infernux.engine.ui.dirty_panel_confirmation",
    }) | _authoring_service_module_names()
    _PLAYER_EDITOR_ONLY_PACKAGE_PREFIXES = frozenset({
        "infernux.engine._bootstrap",
        "infernux.engine.bootstrap_hierarchy",
        "infernux.engine.bootstrap_inspector",
        "infernux.engine.interaction",
        "infernux.engine.undo",
        "infernux.gizmos.collector",
    })
    _PLAYER_RUNTIME_UI_MODULES = frozenset({
        "infernux.engine.ui",
        "infernux.engine.ui.engine_status",
        "infernux.engine.ui.runtime_canvas_snapshot",
        "infernux.engine.ui.theme",
        "infernux.engine.ui.viewport_utils",
    })

    # Directories stripped from raw-copied JIT packages to slim down
    # the build output.  These are never needed at runtime.
    _JIT_STRIP_DIRS: dict[str, list[str]] = {
        "numba": [
            "tests", "cuda", "testing", "pycc", "scripts",
            # CUDA is ~4 MB and only needed for GPU compute
            # tests/testing are ~10 MB of test fixtures
        ],
        "numpy": [
            "tests", "f2py", "testing", "doc",
            "_pyinstaller", "distutils",
            # f2py is 1.6 MB Fortran build tooling
        ],
        "llvmlite": [
            "tests",
        ],
    }

    def __init__(
        self,
        entry_script: str,
        output_dir: str,
        *,
        build_cache_root: str,
        output_filename: str = "Game.exe",
        product_name: str = "Infernux Game",
        file_version: str = "1.0.0.0",
        icon_path: Optional[str] = None,
        extra_include_packages: Optional[List[str]] = None,
        extra_include_data: Optional[List[str]] = None,
        extra_requirements_files: Optional[List[str]] = None,
        raw_copy_packages: Optional[List[str]] = None,
        runtime_support_packages: Optional[List[str]] = None,
        console_mode: str = "disable",
        lto: bool = True,
        runtime_pack_cache: bool = False,
        packaged_runtime_lookup: bool = True,
        player_module: bool = False,
        strip_runtime_symbols: bool = False,
    ):
        self.entry_script = resolved_path(entry_script)
        self.output_dir = resolved_path(output_dir)
        configured_cache_root = os.environ.get("INFERNUX_NUITKA_ROOT", "").strip()
        self._build_cache_root = resolved_path(
            os.path.expanduser(configured_cache_root)
            if configured_cache_root
            else build_cache_root
        )
        self._staging_root = os.path.join(self._build_cache_root, "Staging")
        self._nuitka_cache_dir = os.path.join(self._build_cache_root, "Nuitka")
        self._runtime_pack_dir = os.path.join(self._build_cache_root, "RuntimePacks")
        # Platform-normalized executable name: the Windows-style ".exe"
        # default is stripped on Linux/macOS so callers don't need to care.
        if sys.platform != "win32" and output_filename.lower().endswith(".exe"):
            output_filename = output_filename[:-4]
        self.output_filename = output_filename
        self.product_name = product_name
        self.file_version = file_version
        self.icon_path = icon_path
        self.console_mode = console_mode
        self.lto = lto
        self.runtime_pack_cache = bool(runtime_pack_cache)
        self.packaged_runtime_lookup = bool(packaged_runtime_lookup)
        self.player_module = bool(player_module)
        self.strip_runtime_symbols = bool(strip_runtime_symbols)
        self.last_runtime_pack_key = ""
        self.last_runtime_compatibility_key = ""
        self._engine_fingerprint_cache = ""
        self.extra_include_packages = [
            pkg for pkg in list(extra_include_packages or [])
            if not self._is_game_build_excluded_package(pkg)
        ]
        self.extra_include_data = list(extra_include_data or [])
        self.extra_requirements_files = [
            resolved_path(path)
            for path in list(extra_requirements_files or [])
            if path
        ]
        self.raw_copy_packages = sorted(set(raw_copy_packages or []))
        self.runtime_support_packages = sorted(set(runtime_support_packages or []))

        # Staging directory — unique per build to allow parallel builds
        tag = hashlib.md5(self.output_dir.encode()).hexdigest()[:8]
        self._staging_dir = os.path.join(self._staging_root, tag)
        self._builder_python = _resolve_builder_python()

    @classmethod
    def _is_game_build_excluded_package(cls, package_name: str) -> bool:
        root = (package_name or "").split(".", 1)[0].lower().replace("_", "-")
        return root in cls._GAME_BUILD_EXCLUDED_PACKAGES

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(
        self,
        on_progress: Optional[Callable[[str, float], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        *,
        force_runtime_rebuild: bool = False,
    ) -> str:
        """Run Nuitka compilation.  Returns the dist directory path."""
        import time as _time
        _build_t0 = _time.perf_counter()
        _stage_t0 = _build_t0

        def _p(msg: str, pct: float):
            nonlocal _stage_t0
            if cancel_event is not None and cancel_event.is_set():
                raise _BuildCancelled()
            now = _time.perf_counter()
            elapsed = now - _stage_t0
            _stage_t0 = now
            if on_progress:
                on_progress(msg, pct)
            Debug.log_internal(
                f"[NuitkaBuilder {pct:.0%}] {msg}  (prev {elapsed:.2f}s, "
                f"nuitka total {now - _build_t0:.1f}s)"
            )

        _p(t("build.step.preparing_staging"), 0.03)
        self._prepare_staging()

        _p(t("build.step.building_command"), 0.05)
        cmd = self._build_command()
        _p(f"cmd: {' '.join(cmd)}", 0.05)

        runtime_pack_key = self._runtime_pack_fingerprint(cmd) if self.runtime_pack_cache else ""
        compatibility_key = self._runtime_pack_compatibility_key() if runtime_pack_key else ""
        self.last_runtime_pack_key = runtime_pack_key
        self.last_runtime_compatibility_key = compatibility_key
        dist_dir = None
        if runtime_pack_key and not force_runtime_rebuild:
            dist_dir = self._restore_runtime_pack(
                runtime_pack_key,
                compatibility_key=compatibility_key if self.packaged_runtime_lookup else "",
            )
        if dist_dir is None:
            if self.player_module and self.packaged_runtime_lookup:
                raise RuntimeError(
                    "The selected platform has no compatible precompiled Player runtime. "
                    "Install the matching complete platform package; game export does "
                    "not compile the engine."
                )
            self._check_nuitka()
            if runtime_pack_key:
                # Requirements can change the environment used for compilation.
                runtime_pack_key = self._runtime_pack_fingerprint(cmd)
                self.last_runtime_pack_key = runtime_pack_key
            _p(t("build.step.running_nuitka"), 0.10)
            dist_dir = self._run_nuitka(cmd, on_progress, cancel_event)

            _p(t("build.step.injecting_libs"), 0.85)
            self._inject_native_libs(dist_dir)
            if self.player_module:
                self._inject_engine_python_runtime(dist_dir)
                self._inject_python_runtime_stdlib(dist_dir)
                self._inject_python_bootstrap_runtime(dist_dir)

            if self.raw_copy_packages:
                _p(t("build.step.injecting_jit"), 0.87)
                self._inject_jit_packages(dist_dir)

            if self.strip_runtime_symbols:
                _p("Stripping release runtime symbols", 0.89)
                self._strip_linux_release_payload(Path(dist_dir))

            if sys.platform == "win32" and not self.player_module:
                _p(t("build.step.embedding_manifest"), 0.90)
                self._embed_utf8_manifest(dist_dir)

            if runtime_pack_key:
                _p("Caching reusable Infernux Runtime Pack", 0.94)
                self._store_runtime_pack(
                    runtime_pack_key,
                    dist_dir,
                    compatibility_key=compatibility_key,
                    overwrite=force_runtime_rebuild,
                )
        else:
            _p("Reused prebuilt Infernux Runtime Pack", 0.94)

        _p(t("build.step.cleaning_artifacts"), 0.95)
        self._cleanup_build_artifacts()

        _p(t("build.step.nuitka_complete"), 1.0)
        return dist_dir

    def _runtime_pack_fingerprint(self, cmd: List[str]) -> str:
        """Fingerprint every input that can change a reusable Player runtime."""
        digest = hashlib.sha256()
        digest.update(b"runtime-pack\0")
        digest.update(self._RUNTIME_PACK_LAYOUT.encode("ascii"))
        digest.update(b"\1" if getattr(self, "strip_runtime_symbols", False) else b"\0")
        normalized_command = []
        for index, argument in enumerate(cmd):
            value = str(argument)
            if index == 0:
                value = "<PYTHON>"
            value = value.replace(self._staging_dir, "<STAGING>")
            value = value.replace(getattr(self, "_staged_entry", ""), "<ENTRY>")
            if value.startswith("--jobs="):
                value = "--jobs=<AUTO>"
            normalized_command.append(value)
        digest.update(json.dumps(normalized_command, sort_keys=True).encode("utf-8"))

        with open(self._staged_entry, "rb") as entry_file:
            digest.update(entry_file.read())
        for requirement_file in sorted(self.extra_requirements_files):
            if os.path.isfile(requirement_file):
                with open(requirement_file, "rb") as source:
                    digest.update(source.read())

        digest.update(self._builder_environment_fingerprint())

        # Final Player auditing and archive writing happen after this cache is
        # restored. They must not force another LTO compilation.
        digest.update(self._player_compile_input_fingerprint().encode("ascii"))
        return digest.hexdigest()

    def _runtime_pack_compatibility_key(self) -> str:
        """Return a machine-independent key for a wheel-shipped Player pack."""
        requirements: list[str] = []
        for requirement_file in sorted(self.extra_requirements_files):
            if not os.path.isfile(requirement_file):
                continue
            normalized_lines: list[str] = []
            with open(requirement_file, "r", encoding="utf-8-sig") as source:
                for raw_line in source:
                    line = raw_line.split("#", 1)[0].strip()
                    if not line:
                        continue
                    match = re.match(r"([A-Za-z0-9_.-]+)", line)
                    root = (
                        match.group(1).split(".", 1)[0].lower().replace("_", "-")
                        if match
                        else ""
                    )
                    if root in self._ENGINE_MANAGED_RUNTIME_PACKAGES:
                        continue
                    normalized_lines.append(line)
            if normalized_lines:
                requirements.append("\n".join(normalized_lines))

        def custom_packages(packages: list[str]) -> list[str]:
            return sorted(
                {
                    package
                    for package in packages
                    if package.split(".", 1)[0].lower().replace("_", "-")
                    not in self._ENGINE_MANAGED_RUNTIME_PACKAGES
                }
            )

        payload = {
            "contract": "infernux-runtime-pack",
            "layout": self._RUNTIME_PACK_LAYOUT,
            "python_abi": f"cp{sys.version_info.major}{sys.version_info.minor}",
            "platform": sys.platform,
            "machine": platform.machine().lower(),
            "console_mode": "module" if self.player_module else self.console_mode,
            "lto": bool(self.lto),
            "player_module": bool(getattr(self, "player_module", False)),
            "stripped": bool(getattr(self, "strip_runtime_symbols", False)),
            "archive_format": "infernux-native-inxpack",
            # NumPy, Numba and llvmlite are engine-managed closures.
            # Branding/data post-processing also happens after core compile.
            "custom_include_packages": custom_packages(self.extra_include_packages),
            "custom_raw_packages": custom_packages(self.raw_copy_packages),
            "custom_requirements": sorted(requirements),
            "engine_fingerprint": self._player_compile_input_fingerprint(),
            "entry_fingerprint": self._hash_file(Path(self.entry_script)),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _hash_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _player_compile_input_fingerprint(self) -> str:
        if getattr(self, "_engine_fingerprint_cache", ""):
            return self._engine_fingerprint_cache

        import infernux

        digest = hashlib.sha256()
        package_root = Path(resolved_path(infernux.__file__)).parent
        hash_state = self._load_runtime_hash_state()
        live_hash_keys: set[str] = set()
        for path in sorted(package_root.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(package_root).as_posix()
            if (
                "/__pycache__/" in f"/{relative}/"
                or relative == _PACKAGED_RUNTIME_DIRNAME
                or relative.startswith(f"{_PACKAGED_RUNTIME_DIRNAME}/")
                or relative == _PACKAGED_RUNTIME_MODULE_DIRNAME
                or relative.startswith(f"{_PACKAGED_RUNTIME_MODULE_DIRNAME}/")
                or relative in self._PLAYER_POST_BUILD_ONLY_FILES
                or relative == "test"
                or relative.startswith("test/")
                or path.suffix.lower()
                in {".pyc", ".pdb", ".lib", ".exp", ".meta", ".bak"}
                or relative.endswith(".pyi")
            ):
                continue
            digest.update(relative.encode("utf-8"))
            content_hash, state_key = self._cached_file_hash(path, hash_state)
            live_hash_keys.add(state_key)
            digest.update(content_hash.encode("ascii"))

        # Development editors may load the native module from an immutable
        # runtime snapshot while python/infernux/lib remains locked by an
        # older process.  The Player pack must follow the actually loaded
        # native payload, and its cache key must change with that payload.
        native_payload_dir = self._native_payload_dir()
        package_lib_dir = package_root / "lib"
        if path_key(native_payload_dir) != path_key(package_lib_dir):
            for path in sorted(
                self._native_payload_files(native_payload_dir),
                key=lambda item: item.name.casefold(),
            ):
                digest.update(f"native/{path.relative_to(native_payload_dir).as_posix()}".encode("utf-8"))
                content_hash, state_key = self._cached_file_hash(path, hash_state)
                live_hash_keys.add(state_key)
                digest.update(content_hash.encode("ascii"))
        self._store_runtime_hash_state(
            {key: value for key, value in hash_state.items() if key in live_hash_keys}
        )
        self._engine_fingerprint_cache = digest.hexdigest()
        return self._engine_fingerprint_cache

    def _builder_environment_fingerprint(self) -> bytes:
        package_names = sorted({
            "nuitka",
            *(name.split(".", 1)[0] for name in self.extra_include_packages),
            *(name.split(".", 1)[0] for name in self.raw_copy_packages),
            *(
                name.split(".", 1)[0]
                for name in getattr(self, "runtime_support_packages", [])
            ),
        })
        script = f"""
import importlib.metadata as metadata
import json
import platform
import sys

versions = {{}}
for name in {package_names!r}:
    try:
        versions[name] = metadata.version(name)
    except metadata.PackageNotFoundError:
        versions[name] = "<missing>"
print(json.dumps({{
    "executable": sys.executable,
    "version": sys.version,
    "platform": platform.platform(),
    "packages": versions,
}}, sort_keys=True))
"""
        try:
            result = _run_python(self._builder_python, ["-c", script], timeout=30)
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip().encode("utf-8")
        except Exception as exc:
            Debug.log_warning(f"Runtime Pack environment fingerprint failed: {exc}")
        return (
            f"{self._builder_python}\0{sys.version}\0{sys.platform}"
        ).encode("utf-8")

    def _runtime_hash_state_path(self) -> str:
        return os.path.join(self._runtime_pack_dir, _RUNTIME_HASH_STATE_FILENAME)

    def _load_runtime_hash_state(self) -> dict[str, dict]:
        try:
            with open(self._runtime_hash_state_path(), "r", encoding="utf-8") as state_file:
                state = json.load(state_file)
            return state if isinstance(state, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    @staticmethod
    def _cached_file_hash(path: Path, state: dict[str, dict]) -> tuple[str, str]:
        stat = path.stat()
        key = path_key(path)
        cached = state.get(key, {})
        if (
            stat.st_size >= _RUNTIME_HASH_CACHE_MIN_BYTES
            and cached.get("size") == stat.st_size
            and cached.get("mtime_ns") == stat.st_mtime_ns
            and cached.get("ctime_ns") == stat.st_ctime_ns
            and isinstance(cached.get("sha256"), str)
        ):
            return cached["sha256"], key

        file_digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                file_digest.update(chunk)
        value = file_digest.hexdigest()
        state[key] = {
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "ctime_ns": stat.st_ctime_ns,
            "sha256": value,
        }
        return value, key

    def _store_runtime_hash_state(self, state: dict[str, dict]) -> None:
        os.makedirs(self._runtime_pack_dir, exist_ok=True)
        state_path = self._runtime_hash_state_path()
        temporary = state_path + f".{os.getpid()}.tmp"
        try:
            with open(temporary, "w", encoding="utf-8") as state_file:
                json.dump(state, state_file, sort_keys=True)
            os.replace(temporary, state_path)
        finally:
            try:
                os.remove(temporary)
            except FileNotFoundError:
                pass

    def _runtime_pack_path(self, runtime_pack_key: str) -> str:
        return os.path.join(self._runtime_pack_dir, runtime_pack_key)

    def _restore_runtime_pack(
        self,
        runtime_pack_key: str,
        *,
        compatibility_key: str = "",
    ) -> Optional[str]:
        """Restore a cached runtime by build key, then by packaged compatibility key."""
        restored = self._restore_runtime_pack_root(
            self._runtime_pack_path(runtime_pack_key),
            expected_fingerprint=runtime_pack_key,
            touch_manifest=True,
        )
        if restored is not None or not compatibility_key:
            return restored

        for root in self._packaged_runtime_roots():
            restored = self._restore_runtime_pack_root(
                os.path.join(root, compatibility_key),
                expected_compatibility_key=compatibility_key,
                expected_engine_fingerprint=self._player_compile_input_fingerprint(),
                touch_manifest=False,
            )
            if restored is not None:
                Debug.log_internal(
                    f"Packaged Runtime Pack hit: {compatibility_key[:16]} ({root})"
                )
                return restored
        return None


    # ------------------------------------------------------------------
    # Inject native engine libraries
    # ------------------------------------------------------------------

    @staticmethod
    def _native_module_file(lib_dir: Path) -> Path:
        """Resolve the current interpreter's exact Infernux extension module."""
        for suffix in importlib.machinery.EXTENSION_SUFFIXES:
            candidate = lib_dir / f"_Infernux{suffix}"
            if candidate.is_file():
                return candidate
        raise RuntimeError(
            f"Infernux native payload has no compatible _Infernux module: {lib_dir}"
        )

    @staticmethod
    def _bootstrap_module_file(lib_dir: Path) -> Path:
        """Resolve the lightweight extension used before Runtime.inxrt extraction."""
        for suffix in importlib.machinery.EXTENSION_SUFFIXES:
            candidate = lib_dir / f"_InfernuxBootstrap{suffix}"
            if candidate.is_file():
                return candidate
        raise RuntimeError(
            f"Infernux native payload has no compatible _InfernuxBootstrap module: {lib_dir}"
        )

    @staticmethod
    def _native_payload_files(lib_dir: Path) -> list[Path]:
        """Return one ABI-compatible extension module plus its shared libraries."""
        if sys.platform == "win32":
            wanted = (".dll",)
        elif sys.platform == "darwin":
            wanted = (".so", ".dylib")
        else:
            wanted = (".so",)

        module_file = NuitkaBuilder._native_module_file(lib_dir)
        bootstrap_module = NuitkaBuilder._bootstrap_module_file(lib_dir)
        files = [module_file]
        for path in lib_dir.iterdir():
            if not path.is_file() or path in {module_file, bootstrap_module}:
                continue
            # Never mix a stale short-name extension with the selected
            # ABI-tagged module. Nuitka creates the short name itself.
            if path.name.startswith("_Infernux"):
                continue
            if is_editor_only_native_library(path.name):
                continue
            if path.suffix.lower() in wanted or (
                sys.platform.startswith("linux")
                and path.name.startswith("lib")
                and ".so" in path.name
            ):
                files.append(path)
        return sorted(files, key=lambda path: path.name.lower())

    @classmethod
    def _player_native_payload_is_compatible(cls, lib_dir: Path) -> bool:
        """Return whether *lib_dir* contains a self-contained Player bridge."""

        try:
            cls._native_payload_files(lib_dir)
            contract = json.loads(
                (lib_dir / cls._PLAYER_NATIVE_CONTRACT_FILENAME).read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, RuntimeError, UnicodeDecodeError, json.JSONDecodeError):
            return False
        present = {
            path.name.casefold() for path in cls._native_payload_files(lib_dir)
        }
        required = {
            name.casefold() for name in player_native_library_filenames()
        }
        return contract == cls._PLAYER_NATIVE_CONTRACT and required <= present

    @classmethod
    def _source_build_player_native_dirs(cls, loaded_dir: Path) -> list[Path]:
        """Find shipping-native siblings of an Editor development payload."""

        build_roots: list[Path] = []
        for parent in (loaded_dir, *loaded_dir.parents):
            if (
                parent.name.casefold() == "build"
                and parent.parent.name.casefold() == "out"
            ):
                build_roots.append(parent)
                break
        try:
            import infernux

            package_root = Path(resolved_path(infernux.__file__)).parent
            repository_root = package_root.parents[1]
            build_roots.append(repository_root / "out" / "build")
        except (ImportError, OSError, IndexError, TypeError):
            pass

        candidates: list[Path] = []
        seen: set[str] = set()
        for build_root in build_roots:
            for pattern in ("*/python-sync", "*/Release", "*/RelWithDebInfo"):
                for candidate in build_root.glob(pattern):
                    key = path_key(candidate)
                    if key in seen or path_key(candidate) == path_key(loaded_dir):
                        continue
                    seen.add(key)
                    if cls._player_native_payload_is_compatible(candidate):
                        candidates.append(candidate)

        def module_timestamp(candidate: Path) -> int:
            try:
                return cls._native_module_file(candidate).stat().st_mtime_ns
            except OSError:
                return -1

        return sorted(candidates, key=module_timestamp, reverse=True)

    @staticmethod
    def _native_payload_dir() -> Path:
        """Resolve the atomic native payload used by this builder process."""
        override = os.environ.get("INFERNUX_NATIVE_MODULE_DIR", "").strip()
        if override:
            candidate = Path(resolved_path(override))
            if not candidate.is_dir():
                raise RuntimeError(
                    f"INFERNUX_NATIVE_MODULE_DIR is not a directory: {candidate}"
                )
            NuitkaBuilder._native_payload_files(candidate)
            if not NuitkaBuilder._player_native_payload_is_compatible(candidate):
                raise RuntimeError(
                    "INFERNUX_NATIVE_MODULE_DIR points to an Editor development "
                    "runtime. Build and select a static Release Player runtime."
                )
            return candidate

        native_module = importlib.import_module("infernux.lib._Infernux")
        module_file = getattr(native_module, "__file__", "")
        if not module_file:
            raise RuntimeError("Loaded Infernux native module has no filesystem path")
        candidate = Path(resolved_path(module_file)).parent
        NuitkaBuilder._native_payload_files(candidate)
        if NuitkaBuilder._player_native_payload_is_compatible(candidate):
            return candidate

        alternatives = NuitkaBuilder._source_build_player_native_dirs(candidate)
        if alternatives:
            selected = alternatives[0]
            Debug.log_internal(
                "Selected static Player native payload instead of the active "
                f"Editor development runtime: {selected}"
            )
            return selected
        raise RuntimeError(
            "The active Infernux native module is an Editor development runtime "
            "and cannot be packaged into a Player. Build the platform Release "
            "preset first (for example: cmake --build --preset windows-msvc-release)."
        )

    def _inject_native_libs(self, dist_dir: str):
        """Stage the bootstrap root and complete package-qualified native runtime.

        Nuitka won't automatically pick up .pyd files built outside its
        compilation scope (pybind11 extensions), so we inject them into
        the correct package subdirectory so that
        ``from ._Infernux import *`` (relative import in infernux.lib)
        can find the .pyd, and ``os.add_dll_directory(lib_dir)`` picks
        up the companion DLLs.
        """
        import time as _time
        _inject_t0 = _time.perf_counter()
        lib_dir = self._native_payload_dir()

        # Target: <dist>/infernux/lib/  — mirrors the installed package
        # structure so relative imports work at runtime.
        target_dir = Path(dist_dir) / "infernux" / "lib"
        target_dir.mkdir(parents=True, exist_ok=True)

        dist_root = Path(dist_dir)

        native_files = self._native_payload_files(lib_dir)
        native_module = self._native_module_file(lib_dir)
        bootstrap_module = self._bootstrap_module_file(lib_dir)

        for src in native_files:
            # The CPython DLL is owned exclusively by the pre-extraction
            # CPython bootstrap. Nuitka normally emits it at the dist root;
            # refresh that copy and never duplicate it inside Runtime.inxrt.
            if (
                sys.platform == "win32"
                and src.name.casefold() == WINDOWS_PYTHON_DLL.casefold()
            ):
                shutil.copy2(src, dist_root / src.name)
                try:
                    (target_dir / src.name).unlink()
                except FileNotFoundError:
                    pass
                Debug.log_internal(f"  Injected (CPython bootstrap): {src.name}")
                continue

            # Native modules + shared libs go into the package subdir; on
            # Linux/macOS the module's RPATH ($ORIGIN/@loader_path) finds its
            # dependencies right there.
            dst_pkg = target_dir / src.name
            shutil.copy2(src, dst_pkg)
            Debug.log_internal(f"  Injected (lib): {src.name}")

            if src == native_module:
                # Nuitka imports extension modules through a canonical short
                # filename. Always overwrite that file as well; leaving the
                # Nuitka-discovered copy in place can pair an old pybind ABI
                # with freshly injected engine DLLs and crash before frame 1.
                canonical_name = "_Infernux.pyd" if sys.platform == "win32" else "_Infernux.so"
                canonical_module = target_dir / canonical_name
                if canonical_module != dst_pkg:
                    shutil.copy2(src, canonical_module)
                    Debug.log_internal(f"  Injected (canonical lib): {canonical_name}")

            # Foundation is the bootstrap module's sole Infernux dependency
            # and must remain available before Runtime.inxrt is extracted.
            if src.name.casefold() in {
                "infernuxfoundation.dll",
                "libinfernuxfoundation.so",
            }:
                dst_root = dist_root / src.name
                shutil.copy2(src, dst_root)
                Debug.log_internal(f"  Injected (bootstrap dependency): {src.name}")
            elif sys.platform == "win32" and src.suffix.casefold() == ".dll":
                try:
                    (dist_root / src.name).unlink()
                except FileNotFoundError:
                    pass

        full_root_name = "_Infernux.pyd" if sys.platform == "win32" else "_Infernux.so"
        try:
            (dist_root / full_root_name).unlink()
        except FileNotFoundError:
            pass

        bootstrap_name = (
            "_InfernuxBootstrap.pyd"
            if sys.platform == "win32"
            else "_InfernuxBootstrap.so"
        )
        shutil.copy2(bootstrap_module, dist_root / bootstrap_name)
        Debug.log_internal(f"  Injected (bootstrap root): {bootstrap_name}")

        Debug.log_internal(
            f"  native lib injection total: {_time.perf_counter() - _inject_t0:.2f}s  "
            f"({len(native_files) + 1} files)"
        )

    def _python_bootstrap_runtime_sources(self) -> tuple[dict[str, Path], Path]:
        """Resolve the CPython files required before Runtime.inxrt is mounted."""

        python_root = Path(resolved_path(self._builder_python)).parent
        ctypes_spec = importlib.util.find_spec("_ctypes")
        encodings_spec = importlib.util.find_spec("encodings")
        if ctypes_spec is None or not ctypes_spec.origin:
            raise RuntimeError("Builder Python has no loadable _ctypes extension")
        if encodings_spec is None or not encodings_spec.submodule_search_locations:
            raise RuntimeError("Builder Python has no encodings package")

        # Standalone CPython can link _ctypes into libpython itself.
        ctypes_path = (
            None if ctypes_spec.origin == "built-in"
            else Path(resolved_path(ctypes_spec.origin))
        )
        environment_root = python_root.parent
        environment_roots: list[Path] = []
        environment_root_keys: set[str] = set()
        environment_candidates = [environment_root]
        if path_key(self._builder_python) == path_key(sys.executable):
            # A project venv usually contains only a launcher and site-packages.
            # Its CPython shared library remains in the managed base runtime.
            # Follow that base only for the interpreter running this builder;
            # an explicitly supplied foreign interpreter must stay isolated.
            environment_candidates.extend(
                (
                    Path(resolved_path(sys.prefix)),
                    Path(resolved_path(sys.exec_prefix)),
                    Path(resolved_path(sys.base_prefix)),
                    Path(resolved_path(sys.base_exec_prefix)),
                )
            )
        for candidate in environment_candidates:
            key = path_key(candidate)
            if key in environment_root_keys:
                continue
            environment_root_keys.add(key)
            environment_roots.append(candidate)

        search_roots_list = [python_root]
        if ctypes_path is not None:
            search_roots_list.append(ctypes_path.parent)
        for root in environment_roots:
            search_roots_list.extend(
                (
                    root,
                    root / "DLLs",
                    root / "Library" / "bin",
                    root / "lib",
                )
            )
        search_roots = tuple(dict.fromkeys(search_roots_list))

        def find_runtime_file(filename: str, *, required: bool) -> Optional[Path]:
            for root in search_roots:
                candidate = root / filename
                if candidate.is_file():
                    return candidate
            if required:
                raise RuntimeError(
                    f"Builder Python bootstrap dependency is missing: {filename}"
                )
            return None

        if sys.platform == "win32":
            if ctypes_path is None:
                raise RuntimeError("Windows PlayerHost requires an external _ctypes module")
            sources: dict[str, Path] = {
                WINDOWS_PYTHON_DLL: find_runtime_file(
                    WINDOWS_PYTHON_DLL, required=True
                ),
                "_ctypes.pyd": ctypes_path,
            }
            ffi_sources: dict[str, Path] = {}
            for root in search_roots:
                if not root.is_dir():
                    continue
                for pattern in WINDOWS_LIBFFI_DLL_PATTERNS:
                    for source in sorted(root.glob(pattern)):
                        if source.is_file():
                            ffi_sources.setdefault(source.name.casefold(), source)
            if not ffi_sources:
                raise RuntimeError(
                    "Builder Python bootstrap dependency is missing: Windows libffi DLL"
                )
            for source in ffi_sources.values():
                sources[source.name] = source
            for optional_name in (
                "python3.dll",
                "zlib.dll",
                "vcruntime140.dll",
                "vcruntime140_1.dll",
            ):
                source = find_runtime_file(optional_name, required=False)
                if source is not None:
                    sources[optional_name] = source
        elif sys.platform.startswith("linux"):
            python_candidates = sorted(
                candidate
                for root in environment_roots
                for pattern in (
                    f"{LINUX_PYTHON_SHARED_PREFIX}.1.0",
                    LINUX_PYTHON_SHARED_PREFIX,
                )
                for candidate in (root / "lib").glob(pattern)
                if candidate.is_file()
            )
            if not python_candidates:
                raise RuntimeError(
                    "Builder Python bootstrap dependency is missing: "
                    f"{LINUX_PYTHON_SHARED_PREFIX}"
                )
            python_library = python_candidates[0]
            ffi_candidates = sorted(
                candidate
                for root in environment_roots
                for candidate in (root / "lib").glob("libffi.so*")
                if candidate.is_file()
            )
            if ctypes_path is not None and not ffi_candidates:
                raise RuntimeError(
                    "Builder Python bootstrap dependency is missing: libffi.so"
                )
            sources = {
                python_library.name: python_library,
            }
            if ctypes_path is not None:
                sources[ctypes_path.name] = ctypes_path
            for source in ffi_candidates:
                sources.setdefault(source.name, source)
        else:
            raise RuntimeError(
                f"PlayerHost bootstrap is unsupported on {sys.platform}"
            )

        # Module-mode no longer embeds stdlib extensions. The complete pure
        # stdlib is imported before Runtime.inxrt can be mounted, so its native
        # extension closure belongs to the same Bootstrap.inxrt phase.
        for name, source in stdlib_extension_module_sources().items():
            sources.setdefault(name, source)

        dependency_patterns = (
            (
                "bzip2*.dll",
                "libbz2*.dll",
                "libcrypto-*.dll",
                "libexpat*.dll",
                "ffi-*.dll",
                "ffi.dll",
                "libffi*.dll",
                "liblzma*.dll",
                "libssl-*.dll",
                "sqlite3.dll",
                "zlib*.dll",
            )
            if sys.platform == "win32"
            else (
                "libbz2.so*",
                "libcrypto.so*",
                "libexpat.so*",
                "libffi.so*",
                "liblzma.so*",
                "libssl.so*",
                "libsqlite3.so*",
                "libz.so*",
            )
        )
        for root in search_roots:
            if not root.is_dir():
                continue
            for pattern in dependency_patterns:
                for source in root.glob(pattern):
                    if source.is_file():
                        sources.setdefault(source.name, source)
        encodings_root = Path(next(iter(encodings_spec.submodule_search_locations)))
        return sources, encodings_root

    def _inject_python_bootstrap_runtime(self, dist_dir: str) -> None:
        """Stage an explicit isolated-CPython bootstrap closure for PlayerHost."""

        sources, encodings_root = self._python_bootstrap_runtime_sources()
        dist_root = Path(dist_dir)
        for name, source in sources.items():
            shutil.copy2(source, dist_root / name)
            # This closure has one owner: Bootstrap.inxrt, not infernux/lib.
            (dist_root / "infernux" / "lib" / name).unlink(missing_ok=True)
        manifest_path = dist_root / BOOTSTRAP_NATIVE_MANIFEST_FILENAME
        temporary_manifest = manifest_path.with_name(
            f".{manifest_path.name}.{os.getpid()}.tmp"
        )
        try:
            temporary_manifest.write_text(
                json.dumps(
                    {
                        "$schema": BOOTSTRAP_NATIVE_MANIFEST_SCHEMA,
                        "files": sorted(sources),
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            os.replace(temporary_manifest, manifest_path)
        finally:
            try:
                temporary_manifest.unlink()
            except FileNotFoundError:
                pass

        target_encodings = dist_root / "stdlib" / "encodings"
        target_encodings.mkdir(parents=True, exist_ok=True)
        for source in sorted(encodings_root.glob("*.py")):
            destination = target_encodings / f"{source.stem}.pyc"
            py_compile.compile(
                str(source),
                cfile=str(destination),
                dfile=f"<infernux-stdlib>/encodings/{source.name}",
                doraise=True,
                optimize=2,
            )
        if not (target_encodings / "__init__.pyc").is_file():
            raise RuntimeError("Unable to stage the Python encodings bootstrap package")

    def _inject_python_runtime_stdlib(
        self,
        dist_dir: str,
        *,
        source_root: str | os.PathLike[str] | None = None,
    ) -> None:
        """Stage the isolated, source-less CPython bootstrap standard library."""

        stdlib_root = (
            Path(source_root)
            if source_root is not None
            else Path(resolved_path(os.__file__)).parent
        )
        # Nuitka's module loader imports parts of the ordinary standard library
        # before _InfernuxPlayer's module body can mount Runtime.inxrt.  Keep the
        # complete pure-Python closure in Bootstrap.inxrt's existing stdlib path.
        destination_root = Path(dist_dir) / "stdlib"
        shutil.rmtree(destination_root, ignore_errors=True)
        destination_root.mkdir(parents=True, exist_ok=False)

        excluded_directories = {
            "__pycache__",
            "ensurepip",
            "idlelib",
            "lib2to3",
            "site-packages",
            "test",
            "tests",
            "tkinter",
            "turtledemo",
            "venv",
        }
        for source_path in sorted(stdlib_root.rglob("*")):
            if not source_path.is_file():
                continue
            relative = source_path.relative_to(stdlib_root)
            if any(part.casefold() in excluded_directories for part in relative.parts):
                continue
            # Native extensions and their DLL closure are staged separately.
            # Documentation, migration grammars, pickles and other development
            # data are not part of the Player's isolated interpreter closure.
            if source_path.suffix.casefold() != ".py":
                continue

            destination = destination_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            py_compile.compile(
                str(source_path),
                cfile=str(destination.with_suffix(".pyc")),
                dfile=f"<infernux-stdlib>/{relative.as_posix()}",
                doraise=True,
                optimize=2,
            )

        if not (destination_root / "__future__.pyc").is_file():
            raise RuntimeError("Player Bootstrap standard library is incomplete")
        if any(destination_root.rglob("*.py")):
            raise RuntimeError("Player Bootstrap standard library contains source files")

    def _inject_engine_python_runtime(self, dist_dir: str) -> None:
        """Stage host Python as bytecode and static GPU programs as source assets.

        ``_InfernuxPlayer`` must remain a small bootstrap extension. Following
        the complete engine package into that extension has proven unsafe in
        Nuitka module mode: its loader can recurse before the module body gets
        a chance to mount Runtime.inxrt. The engine package therefore lives in
        Runtime.inxrt and is imported by ordinary CPython after extraction.
        """

        import infernux

        source_root = Path(resolved_path(infernux.__file__)).parent
        destination_root = Path(dist_dir) / "infernux"
        destination_root.mkdir(parents=True, exist_ok=True)

        excluded_roots = {
            "__pycache__",
            "_runtime_modules",
            "_runtime_packs",
            "test",
        }
        excluded_suffixes = {
            ".bak",
            ".exp",
            ".lib",
            ".meta",
            ".pdb",
            ".pyc",
            ".pyi",
            ".pyo",
        }

        copied_bytecode = 0
        for source_path in sorted(source_root.rglob("*")):
            if not source_path.is_file():
                continue
            relative = source_path.relative_to(source_root)
            if any(part.casefold() in excluded_roots for part in relative.parts):
                continue
            relative_posix = relative.as_posix()
            if (
                relative.parts
                and relative.parts[0].casefold() == "lib"
                and source_path.suffix.casefold() != ".py"
            ):
                # Keep infernux.lib as an importable Python package, while its
                # native closure remains exclusively owned by _inject_native_libs.
                continue
            if relative_posix.startswith("engine/locales/"):
                continue
            if self._is_player_runtime_excluded_source(relative_posix):
                continue
            if source_path.suffix.casefold() in excluded_suffixes:
                continue

            destination = destination_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if is_host_python_source(source_path):
                destination = destination.with_suffix(".pyc")
                from infernux._compiler.source_metadata import embed_compute_sources

                source = source_path.read_text(encoding="utf-8")
                cooked = embed_compute_sources(
                    source, include_work_items=relative_posix == "nn/_primitives.py",
                )
                compile_path = source_path
                temporary_source = None
                if cooked != source:
                    import tempfile

                    handle = tempfile.NamedTemporaryFile(
                        mode="w",
                        encoding="utf-8",
                        newline="\n",
                        suffix=".py",
                        delete=False,
                        dir=destination.parent,
                    )
                    try:
                        handle.write(cooked)
                        temporary_source = Path(handle.name)
                    finally:
                        handle.close()
                    compile_path = temporary_source
                try:
                    py_compile.compile(
                        str(compile_path),
                        cfile=str(destination),
                        dfile=f"<infernux-runtime>/{relative_posix}",
                        doraise=True,
                        optimize=2,
                    )
                except (OSError, py_compile.PyCompileError) as exc:
                    raise RuntimeError(
                        f"Unable to compile Player runtime module '{relative_posix}'"
                    ) from exc
                finally:
                    if temporary_source is not None:
                        temporary_source.unlink(missing_ok=True)
                copied_bytecode += 1
            else:
                shutil.copy2(source_path, destination)

        if not (destination_root / "__init__.pyc").is_file():
            raise RuntimeError("Player Runtime is missing infernux/__init__.pyc")
        if copied_bytecode == 0 or any(is_host_python_source(path) for path in destination_root.rglob("*.py")):
            raise RuntimeError("Player Runtime engine package contains host Python source")

    @classmethod
    def _is_player_runtime_excluded_source(cls, relative_posix: str) -> bool:
        """Return whether an Infernux package source is authoring/build-only."""
        relative = str(relative_posix or "").replace("\\", "/")
        if (
            relative in cls._PLAYER_POST_BUILD_ONLY_FILES
            or relative in cls._PLAYER_RUNTIME_EXCLUDED_FILES
        ):
            return True
        if not relative.endswith(".py"):
            return False

        module = "infernux." + relative[:-3].replace("/", ".")
        if module.endswith(".__init__"):
            module = module[:-9]
        if module in cls._PLAYER_EDITOR_ONLY_MODULES:
            return True
        if any(
            module == prefix or module.startswith(prefix + ".")
            for prefix in cls._PLAYER_EDITOR_ONLY_PACKAGE_PREFIXES
        ):
            return True
        if (
            module.startswith("infernux.engine.ui.")
            and module not in cls._PLAYER_RUNTIME_UI_MODULES
        ):
            return True
        return False

    # ------------------------------------------------------------------
    # Inject raw JIT packages
    # ------------------------------------------------------------------

    def _inject_jit_packages(
        self,
        dist_dir: str,
        packages: Optional[List[str]] = None,
    ):
        """Copy raw site-packages into the Nuitka dist for JIT-dependent packages.

        Numba requires Python bytecode at runtime for LLVM JIT compilation.
        Nuitka's C compilation removes bytecode, so these packages must be
        copied as-is from the builder environment's site-packages.
        """
        selected_packages = sorted(set(
            self.raw_copy_packages if packages is None else packages
        ))
        if not selected_packages:
            return

        import time as _time
        _t0 = _time.perf_counter()

        # Discover the builder site-packages directory containing every raw
        # package. In Conda, getsitepackages() also returns the environment
        # root, which is not itself the package directory.
        result = _run_python(
            self._builder_python,
            ["-c",
             "import site, os, json; "
             "print(json.dumps(site.getsitepackages()))"],
        )
        import json as _json
        candidates = _json.loads(result.stdout.strip())
        site_packages = ""
        for cand in reversed(candidates):
            if os.path.isdir(cand) and all(
                os.path.isdir(os.path.join(cand, pkg))
                for pkg in selected_packages
            ):
                site_packages = cand
                break
        if not site_packages:
            raise RuntimeError(
                "Builder environment does not contain every raw runtime package "
                f"{selected_packages!r} in one site-packages directory; "
                f"searched {candidates!r}"
            )

        Debug.log_internal(
            f"  site-packages resolved: {site_packages}  "
            f"({_time.perf_counter() - _t0:.2f}s)"
        )

        copied: list[str] = []
        dist_root = Path(dist_dir)

        for pkg in selected_packages:
            src = os.path.join(site_packages, pkg)
            if not os.path.isdir(src):
                raise RuntimeError(
                    f"Raw runtime package '{pkg}' disappeared from "
                    f"'{site_packages}' during Player construction"
                )

            _pkg_t0 = _time.perf_counter()
            dst = dist_root / pkg
            if dst.exists():
                remove_directory_tree(dst)

            # On Windows, robocopy uses /XD to skip directories omitted from the
            # packaged runtime, including entries in _JIT_STRIP_DIRS.
            # Package-specific strip dirs come from _JIT_STRIP_DIRS.
            xd_dirs = ["__pycache__", "tests", "test"]
            xd_dirs.extend(self._JIT_STRIP_DIRS.get(pkg, []))
            if sys.platform == "win32":
                rc = subprocess.call(
                    ["robocopy", _robocopy_path(src), _robocopy_path(dst), "/E",
                     "/MT:16", "/R:1", "/W:1", "/XJ",
                     "/COPY:DAT", "/DCOPY:DAT",
                     "/XD", *xd_dirs,
                     "/XF", "*.pdb", "*.lib", "*.a",
                     "/NFL", "/NDL", "/NJH", "/NJS", "/NP"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=0x08000000,
                )
                if rc >= 8:
                    raise RuntimeError(
                        f"Unable to copy raw runtime package '{pkg}' with "
                        f"robocopy (exit {rc})"
                    )
            else:
                shutil.copytree(src, dst)
                # Strip on non-Windows too
                for strip_dir in xd_dirs:
                    strip_path = dst / strip_dir
                    if strip_path.is_dir():
                        shutil.rmtree(strip_path)

            # Raw JIT packages are runtime dependencies, not authoring
            # sources. Keep the bytecode Python needs for lazy imports, but
            # never ship the package's plaintext .py files. Source-less adjacent
            # .pyc files are intentional: Python can import them without a
            # source file, whereas __pycache__ entries alone cannot be
            # discovered by SourcelessFileLoader.
            self._compile_raw_python_sources(dst)

            elapsed = _time.perf_counter() - _pkg_t0
            copied.append(f"{pkg} ({elapsed:.1f}s)")

            # Copy companion .libs directory if it exists (e.g. numpy.libs
            # contains OpenBLAS DLLs that numpy's C extensions need).
            libs_name = f"{pkg}.libs"
            libs_src = os.path.join(site_packages, libs_name)
            if os.path.isdir(libs_src):
                libs_dst = dist_root / libs_name
                if libs_dst.exists():
                    remove_directory_tree(libs_dst)
                if sys.platform == "win32":
                    rc = subprocess.call(
                        ["robocopy", _robocopy_path(libs_src), _robocopy_path(libs_dst), "/E",
                         "/MT:16", "/R:1", "/W:1", "/XJ",
                         "/COPY:DAT", "/DCOPY:DAT",
                         "/NFL", "/NDL", "/NJH", "/NJS", "/NP"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        creationflags=0x08000000,
                    )
                    if rc >= 8:
                        raise RuntimeError(
                            f"Unable to copy raw runtime companion '{libs_name}' "
                            f"with robocopy (exit {rc})"
                        )
                else:
                    shutil.copytree(libs_src, libs_dst)
                copied.append(f"{libs_name}")

        self._copy_raw_dependency_licenses(Path(site_packages), dist_root, selected_packages)

        if copied:
            Debug.log_internal(
                f"  JIT package injection: {', '.join(copied)}  "
                f"(total {_time.perf_counter() - _t0:.1f}s)"
            )

    @staticmethod
    def _copy_raw_dependency_licenses(
        site_packages: Path, dist_root: Path, packages: list[str],
    ) -> None:
        """Keep wheel notices with their payload, outside disposable dist-info.

        PEP 639 stores licenses beside, not inside, import packages. Older
        wheels place LICENSE/NOTICE files directly in dist-info. Read only
        the builder's installed RECORD inventory; never import a dependency
        or collect licenses from the editor's own environment.
        """
        for distribution in importlib.metadata.distributions(path=[str(site_packages)]):
            # Distribution.files filters missing entries on Python 3.13.
            # Read RECORD itself so a missing declared notice fails the build.
            record = distribution.read_text("RECORD")
            if record is None:
                continue
            files = tuple(importlib.metadata.PackagePath(row[0])
                          for row in csv.reader(record.splitlines()) if row)
            roots = {entry.parts[0] for entry in files if entry.parts}
            owners = sorted(set(packages) & roots)
            if not owners:
                continue
            for entry in files:
                parts = entry.parts
                if len(parts) < 2 or not parts[0].endswith(".dist-info"):
                    continue
                relative = Path(*parts[1:])
                if not (
                    parts[1] == "licenses"
                    or (len(parts) == 2 and parts[1].upper().startswith(
                        ("LICENSE", "COPYING", "NOTICE", "COPYRIGHT", "AUTHORS")
                    ))
                ):
                    continue
                if ".." in relative.parts:
                    raise ValueError(f"Invalid dependency license path: {entry}")
                source = Path(distribution.locate_file(entry))
                destination = dist_root / owners[0] / "_licenses" / parts[0][:-10] / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)

    @staticmethod
    def _compile_raw_python_sources(package_root: str | os.PathLike[str]) -> None:
        """Compile host modules while retaining static GPU program inputs."""

        root = Path(package_root)
        if not root.is_dir():
            return

        for source_path in sorted(root.rglob("*.py")):
            if not is_host_python_source(source_path):
                continue
            bytecode_path = Path(str(source_path) + "c")
            try:
                py_compile.compile(
                    str(source_path),
                    cfile=str(bytecode_path),
                    doraise=True,
                    optimize=2,
                )
                source_path.unlink()
            except (OSError, py_compile.PyCompileError) as exc:
                raise RuntimeError(
                    "Unable to compile raw runtime package source "
                    f"'{source_path}' to bytecode before packaging"
                ) from exc

    # ------------------------------------------------------------------
    # UTF-8 application manifest (Windows)
    # ------------------------------------------------------------------

    # Complete manifest that tells Windows to use UTF-8 as the process's
    # ANSI code page (Windows 10 1903+).  Without this, any path
    # containing non-ASCII characters (e.g. Chinese usernames) causes
    # the C++ engine to fail with "No mapping for the Unicode character
    # exists in the target multi-byte code page".
    _UTF8_MANIFEST = (
        b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\r\n'
        b'<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">\r\n'
        b'  <trustInfo xmlns="urn:schemas-microsoft-com:asm.v3">\r\n'
        b'    <security>\r\n'
        b'      <requestedPrivileges>\r\n'
        b'        <requestedExecutionLevel level="asInvoker" uiAccess="false"/>\r\n'
        b'      </requestedPrivileges>\r\n'
        b'    </security>\r\n'
        b'  </trustInfo>\r\n'
        b'  <compatibility xmlns="urn:schemas-microsoft-com:compatibility.v1">\r\n'
        b'    <application>\r\n'
        b'      <supportedOS Id="{8e0f7a12-bfb3-4fe8-b9a5-48fd50a15a9a}"/>\r\n'
        b'    </application>\r\n'
        b'  </compatibility>\r\n'
        b'  <application xmlns="urn:schemas-microsoft-com:asm.v3">\r\n'
        b'    <windowsSettings>\r\n'
        b'      <activeCodePage xmlns="http://schemas.microsoft.com/SMI/2019/WindowsSettings">UTF-8</activeCodePage>\r\n'
        b'      <dpiAwareness xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">PerMonitorV2</dpiAwareness>\r\n'
        b'    </windowsSettings>\r\n'
        b'  </application>\r\n'
        b'</assembly>\r\n'
    )

    def _embed_utf8_manifest(self, dist_dir: str):
        """Embed an application manifest with UTF-8 active code page.

        Uses the Win32 resource-update API so no external tools (mt.exe,
        rc.exe) are required.  Replaces the default Nuitka manifest.
        """
        import ctypes
        from ctypes import wintypes

        exe_path = os.path.join(dist_dir, self.output_filename)
        if not os.path.isfile(exe_path):
            Debug.log_warning(
                f"Cannot embed manifest: EXE not found at {exe_path}"
            )
            return

        k32 = ctypes.windll.kernel32

        # --- open for resource update --------------------------------
        k32.BeginUpdateResourceW.argtypes = [wintypes.LPCWSTR, wintypes.BOOL]
        k32.BeginUpdateResourceW.restype = wintypes.HANDLE
        h = k32.BeginUpdateResourceW(exe_path, False)
        if not h:
            Debug.log_warning(
                f"BeginUpdateResource failed (error {ctypes.GetLastError()})"
            )
            return

        # RT_MANIFEST = 24, CREATEPROCESS_MANIFEST_RESOURCE_ID = 1
        RT_MANIFEST = 24
        MANIFEST_ID = 1
        data = self._UTF8_MANIFEST

        k32.UpdateResourceW.argtypes = [
            wintypes.HANDLE,   # hUpdate
            wintypes.LPVOID,   # lpType  (MAKEINTRESOURCE)
            wintypes.LPVOID,   # lpName  (MAKEINTRESOURCE)
            wintypes.WORD,     # wLanguage
            ctypes.c_char_p,   # lpData
            wintypes.DWORD,    # cb
        ]
        k32.UpdateResourceW.restype = wintypes.BOOL

        ok = k32.UpdateResourceW(h, RT_MANIFEST, MANIFEST_ID, 0, data, len(data))
        if not ok:
            Debug.log_warning(
                f"UpdateResource failed (error {ctypes.GetLastError()})"
            )
            k32.EndUpdateResourceW(h, True)  # discard changes
            return

        k32.EndUpdateResourceW.argtypes = [wintypes.HANDLE, wintypes.BOOL]
        k32.EndUpdateResourceW.restype = wintypes.BOOL
        k32.EndUpdateResourceW(h, False)

        Debug.log_internal("Embedded UTF-8 active-code-page manifest")

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def _cleanup_build_artifacts(self):
        """Remove Nuitka's intermediate .build directory from staging.

        Finish on the build worker before staging can be reused by a later
        build. Locked files fail visibly instead of leaving a cleanup daemon
        racing with the next owner of the same path.
        """
        dirs_to_remove: list[str] = []
        build_dir = os.path.join(self._staging_dir, "boot.build")
        if os.path.isdir(build_dir):
            dirs_to_remove.append(build_dir)
        safe_tmp = os.path.join(self._staging_dir, "_tmp")
        if os.path.isdir(safe_tmp):
            dirs_to_remove.append(safe_tmp)
        # Remove the copied boot script (tiny file, do it synchronously)
        staged_script = os.path.join(self._staging_dir, "boot.py")
        if os.path.isfile(staged_script):
            os.remove(staged_script)

        for path in dirs_to_remove:
            remove_directory_tree(path)

    # ------------------------------------------------------------------
    # Icon conversion
    # ------------------------------------------------------------------

    def _ensure_ico(self, icon_path: str) -> Optional[str]:
        """Return a .ico path, converting from PNG/JPG if needed.

        Nuitka's ``--windows-icon-from-ico`` requires a real .ico file.
        If the source is already .ico, return it as-is.  Otherwise
        convert via Pillow (no ImageMagick needed).
        """
        ext = os.path.splitext(icon_path)[1].lower()
        if ext == ".ico":
            return icon_path

        try:
            from PIL import Image
        except ImportError:
            Debug.log_warning(
                "Pillow not installed — skipping icon embedding.  "
                "Install with: pip install Pillow"
            )
            return None

        ico_path = os.path.join(self._staging_dir, "icon.ico")
        try:
            img = Image.open(icon_path)
            # Standard Windows icon sizes
            sizes = [(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)]
            img.save(ico_path, format="ICO", sizes=sizes)
            Debug.log_internal(f"Converted {os.path.basename(icon_path)} → icon.ico")
            return ico_path
        except Exception as exc:
            Debug.log_warning(f"Icon conversion failed: {exc}")
            return None
