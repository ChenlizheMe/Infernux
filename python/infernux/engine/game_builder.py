"""
GameBuilder — packages a standalone native game from an Infernux project.

Uses the selected platform plugin's precompiled Player and CPython runtime.
All engine code and runtime dependencies are bundled into
a self-contained directory.  User scripts (.py in Assets/) are compiled
to .pyc with ``py_compile`` for source protection.

Desktop output layout::

    <OutputDir>/
        <GameName>[.exe]       ← native Player entry point
        <GameName>_Data/
            Runtime/           ← the one CPython/native engine runtime tree
            Content.inxpkg     ← sealed compiled project/plugin content
            AssetCatalog.inxcat ← catalog + build presentation contract
            Modules/Parallel/  ← optional native Numba/LLVM module
"""

from __future__ import annotations

import copy
import ctypes
import json
import os
import py_compile
import re
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import infernux._jit_kernels as _jit_kernels
import infernux.resources as _resources
from infernux._source_kinds import is_gpu_source, is_host_python_source, source_extension
from infernux.core.asset_types import MESH_EXTENSIONS
from infernux.debug import Debug
from infernux.engine._build_dependencies import BuildDependencyMixin
from infernux.engine._build_runtime_layout import (
    _NATIVE_PLAYER_ARCHIVE_SUFFIXES,
    BuildRuntimeLayoutMixin,
)
from ._build_plugins import BuildPlayerPluginsMixin
from ._build_library import BuildLibraryContentMixin
from ._build_packing import BuildContentPackingMixin
from ._build_support import _BuildCancelled, _yield_editor_thread  # noqa: F401
from infernux.engine._build_splash import BuildSplashMixin
from infernux.engine.build.contracts import BuildOutputDirectoryError
from infernux.engine.build_cancellation import BuildCancelled
from infernux.engine.i18n import t
from infernux.engine.player_package_native import (
    ASSET_CATALOG_ARCHIVE_FILENAME,
    ASSET_CATALOG_ENTRY_PATH,
    BUILD_MANIFEST_ENTRY_PATH,
    read_entry,
    read_manifest,
    write_pack_isolated,
)
from infernux.engine.path_utils import (
    is_lexical_path_within,
    is_path_within,
    lexical_path_key,
    path_key,
    path_fingerprint,
    portable_path,
    relative_path,
    resolve_project_path,
    resolved_path,
    same_path,
)
from infernux.engine.build_settings import (
    BUILD_SETTINGS_DEFAULTS, load_build_settings_for_build, normalize_frame_pacing, normalize_render_output,
)
from infernux.engine.filesystem import (
    remove_directory_tree,
    replace_path,
    write_json_atomic,
)
from infernux.engine.runtime_artifact_catalog import (
    RUNTIME_AUTHORING_DOCUMENT_SUFFIXES,
    RUNTIME_BINARY_DOCUMENT_SUFFIXES,
    RUNTIME_JSON_DOCUMENT_SUFFIXES,
    RuntimeArtifactError,
    _asset_refs,
    build_catalog,
    load_asset_index,
    logical_asset_type,
    logical_type_for_path,
    payload_kind_for,
    RUNTIME_DOCUMENT_PAYLOAD_KINDS,
    runtime_artifact_id,
    runtime_artifact_reason_for,
    source_fingerprint,
    validate_artifact,
)
from infernux.engine.player_service_graph import (
    PLAYER_MANIFEST_SCHEMA,
    RuntimeFeatureSet,
    RuntimeFlavor,
    player_runtime_contract_sections,
)
from infernux.engine.runtime_type_registry import (
    RUNTIME_TYPE_REGISTRY_SCHEMA,
)


def _remove_player_path(path: str, *, ignore_errors: bool = False) -> None:
    """Remove one file or directory tree using only boot-required stdlib."""

    try:
        if os.path.isdir(path) and not os.path.islink(path):
            for root, directories, files in os.walk(path, topdown=False):
                for filename in files:
                    os.remove(os.path.join(root, filename))
                for directory in directories:
                    child = os.path.join(root, directory)
                    if os.path.islink(child):
                        os.remove(child)
                    else:
                        os.rmdir(child)
            os.rmdir(path)
        else:
            os.remove(path)
    except FileNotFoundError:
        pass
    except OSError:
        if not ignore_errors:
            raise


def _player_builder_process_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform != "win32":
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True
    handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
    if not handle:
        return False
    ctypes.windll.kernel32.CloseHandle(handle)
    return True


class GameBuilder(BuildSplashMixin, BuildDependencyMixin, BuildRuntimeLayoutMixin, BuildPlayerPluginsMixin, BuildLibraryContentMixin, BuildContentPackingMixin):
    """Assemble a standalone game using the platform plugin's native Player."""

    OUTPUT_MARKER_FILENAME = ".infernux-build-output"
    _BUILD_TEMP_DIR_NAME = "_build_temp"
    _GAME_DATA_FILES = frozenset(
        {
            "ProjectSettings/BuildSettings.json",
            "ProjectSettings/PhysicsSettings.json",
            "ProjectSettings/TagLayerSettings.json",
            "Library/StartupWarmup.json",
        }
    )
    _EXCLUDE_PATTERNS = {
        "__pycache__",
        ".git",
        ".gitignore",
        ".infernux-engine-lock.json",
        "Logs",
    }
    _ICON_EXTS = {".png", ".jpg", ".jpeg", ".ico"}
    # Editor-only package code is excluded structurally by package file roles.
    # Do not reserve third-party names: user games may depend on any PyPI package.
    _GAME_BUILD_EXCLUDED_PACKAGES = frozenset()
    _PLAYER_EXCLUDED_CONTENT_RELATIVE_PATHS = frozenset(
        {
            "ProjectSettings/.infernux-engine-lock.json",
            ".infernux-engine-lock.guard",
            "ProjectSettings/agent_tools.json",
            "ProjectSettings/mcp_capabilities.json",
            "ProjectSettings/requirements.txt",
            # These files belong to the Editor workspace, not to a shipped
            # Player. They used to be removed by _cleanup_dist after the
            # content archive had already consumed them.
            "ProjectSettings/EditorSettings.json",
            "ProjectSettings/GameView.ini",
        }
    )
    _PLAYER_PORTABLE_DOCUMENT_SUFFIXES = RUNTIME_AUTHORING_DOCUMENT_SUFFIXES
    _PLAYER_RUNTIME_ICON_FILES = frozenset(
        {
            # The Player bootstrap uses icon.png for the game window and
            # native built-in materials resolve these three gizmo textures
            # during renderer startup. All other icon files belong to Editor
            # panels and are intentionally excluded from Runtime.inxrt.
            "icon.png",
            "gizmo_camera.png",
            "gizmo_light.png",
            "gizmo_particle.png",
        }
    )


    # Editor localization is loaded by the Editor only.  Keep this explicit
    # because ``--include-package-data=infernux`` otherwise makes it easy for
    # Nuitka to copy the directory back into a Player staging tree.
    _PLAYER_EDITOR_DATA_DIRECTORIES = frozenset(
        {os.path.join("infernux", "engine", "locales")}
    )
    _PLAYER_EXCLUDED_PARTICLE_AUTHORING_SUFFIXES = (
        ".particlegraph",
        ".particlegraph.meta",
        ".particle.py",
        ".particle.py.meta",
        ".particle.pyc",
        ".particle.pyc.meta",
    )
    _CONTENT_ARCHIVE_FILENAME = "Content.inxpkg"
    _RUNTIME_ARCHIVE_FILENAME = "Runtime.inxrt"
    _PARALLEL_ARCHIVE_FILENAME = "Parallel.inxmod"
    _PLAYER_MANIFEST_FILENAME = "Player.inxmanifest"
    _PLAYER_PACKAGE_INDEX_FILENAME = "PackageIndex.inxmanifest"
    _ASSET_CATALOG_ARCHIVE_FILENAME = ASSET_CATALOG_ARCHIVE_FILENAME
    _RUNTIME_ASSET_RECORDS_FILENAME = "RuntimeAssetRecords.json"
    _RUNTIME_TYPE_REGISTRY_FILENAME = "RuntimeTypeRegistry.json"
    _PLAYER_CONTENT_CONTROL_RELATIVE_PATHS = frozenset(
        {
            "BuildManifest.json",
            _PLAYER_MANIFEST_FILENAME,
            _PLAYER_PACKAGE_INDEX_FILENAME,
            _CONTENT_ARCHIVE_FILENAME,
        }
    )
    _PARTICLE_RUNTIME_INDEX_FILENAME = "RuntimeIndex.json"
    def __init__(
        self,
        project_path: str,
        output_dir: str,
        *,
        game_name: str = "",
        icon_guid: str = "",
        display_mode: str = "fullscreen_borderless",
        window_width: int = 1280,
        window_height: int = 720,
        window_resizable: bool = True,
        render_output: Optional[dict] = None,
        player_initial_world_count: int = 1,
        frame_pacing: Optional[dict] = None,
        splash_items: Optional[List[Dict]] = None,
        debug_mode: bool = False,
        lto: bool = True,
        include_jit_runtime: bool = False,
        player_runtime_root: str = "",
        build_scene_guids: Optional[List[str]] = None,
    ):
        self.project_path = resolved_path(project_path)
        self.project_name = game_name.strip() if game_name.strip() else os.path.basename(self.project_path)
        self.output_dir = resolve_project_path(output_dir, self.project_path)
        self.icon_guid = str(icon_guid).strip()
        self._built_icon_path = ""
        self.display_mode = display_mode
        self.window_width = window_width
        self.window_height = window_height
        self.window_resizable = window_resizable
        self.render_output = normalize_render_output(
            BUILD_SETTINGS_DEFAULTS["render_output"] if render_output is None else render_output,
        )
        self.frame_pacing = normalize_frame_pacing(
            BUILD_SETTINGS_DEFAULTS["frame_pacing"] if frame_pacing is None else frame_pacing,
        )
        if type(player_initial_world_count) is not int or player_initial_world_count < 1:
            raise ValueError('Player initial world count must be a positive integer')
        self.player_initial_world_count = player_initial_world_count
        self.splash_items = list(splash_items) if splash_items else []
        self.debug_mode = debug_mode
        self.lto = lto
        self.include_jit_runtime = bool(include_jit_runtime)
        host_platform = "windows" if sys.platform == "win32" else "linux"
        self.player_runtime_root = resolve_project_path(player_runtime_root or os.path.join(
            self.project_path, "Packages", "infernux", f"platform-{host_platform}",
            "editor", f"infernux_{host_platform}", "player",
        ), self.project_path)
        self._full_build_validated = False
        self._runtime_type_records: list[dict[str, object]] = []
        self._build_output_transaction: dict[str, str] | None = None
        self._asset_index_entries_snapshot: list[dict] | None = None
        self._runtime_type_records_snapshot: list[dict] | None = None
        self._build_scene_guids_snapshot = copy.deepcopy(build_scene_guids)
        # Platform cooks set this before content staging.  It controls which
        # native CPU JIT cache is eligible for the immutable Player package.
        self._runtime_platform = host_platform

    def _build_scene_guids(self) -> list[str]:
        """Use one ordered scene identity selection throughout this build."""
        if self._build_scene_guids_snapshot is None:
            settings = load_build_settings_for_build(self.project_path)
            self._build_scene_guids_snapshot = settings["scene_guids"]
        return self._build_scene_guids_snapshot

    def _player_inxpack_profile(self) -> str:
        """Return the compression profile for this concrete Player build."""

        return "development" if self.debug_mode else "release"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(
        self,
        on_progress: Optional[Callable[[str, float], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> str:
        """Run the full build pipeline.  Returns the final output directory."""

        build_start = time.perf_counter()
        _stage_t0 = build_start
        # A build is an immutable transaction.  The editor preflight may have
        # frozen a catalog before this worker starts; retain that snapshot so
        # file watching cannot change the cooked closure mid-build.

        # Keep build diagnostics outside the project. A Player build must not
        # mutate the author's project by creating Logs/build.log, and a
        # successful build must not leave build logs in the distribution.
        log_dir = tempfile.mkdtemp(prefix="infernux-player-build-")
        build_log_path = os.path.join(log_dir, "build.log")
        build_log = open(build_log_path, "w", encoding="utf-8")
        build_succeeded = False

        def _blog(msg: str):
            """Write to both the engine console and the build log file."""
            build_log.write(msg + "\n")
            build_log.flush()

        def _p(msg: str, pct: float):
            nonlocal _stage_t0
            if cancel_event is not None and cancel_event.is_set():
                raise _BuildCancelled()
            now = time.perf_counter()
            elapsed = now - _stage_t0
            _stage_t0 = now
            if on_progress:
                on_progress(msg, pct)
            log_msg = (
                f"[Build {pct:.0%}] {msg}  (prev stage {elapsed:.2f}s, "
                f"total {now - build_start:.1f}s)"
            )
            _blog(log_msg)

        try:
            result = self._build_inner(_p, _blog, on_progress, cancel_event, build_start)
            build_succeeded = True
            return result
        except _BuildCancelled:
            _blog("Build cancelled by user.")
            raise
        except Exception as exc:
            import traceback
            tb = traceback.format_exc()
            _blog(f"BUILD FAILED: {tb}")
            Debug.log_error(
                f"Build failed — see {build_log_path} for details.\n{exc}"
            )
            raise
        finally:
            build_log.close()
            if build_succeeded:
                shutil.rmtree(log_dir)
            self._abort_output_transaction()

    def cook_platform_content(
        self,
        package_root: str,
        *,
        platform_host: dict[str, object],
        player_runtime_root: str | Path | None = None,
        gpu_compute_aot: bool = False,
        on_progress: Optional[Callable[[str, float], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> str:
        """Cook one project for a platform-native Player host.

        The resulting ``<Game>_Data`` directory has the same Content.inxpkg,
        runtime asset catalog, type registry, and Player manifest contracts as
        a desktop build.  The platform exporter supplies the executable host,
        so this path deliberately does not run Nuitka or emit Runtime.inxrt.
        ``package_root`` must be an empty exporter-owned staging directory.
        """

        original_output = self.output_dir
        self.output_dir = resolved_path(package_root)

        def report(message: str, fraction: float) -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise _BuildCancelled()
            if on_progress is not None:
                on_progress(message, fraction)

        try:
            os.makedirs(self.output_dir, exist_ok=True)
            with os.scandir(self.output_dir) as entries:
                existing_entries = sorted(entry.name for entry in entries)
            if existing_entries:
                raise BuildOutputDirectoryError(
                    "not-empty-unmarked",
                    self.output_dir,
                    marker_filename=self.OUTPUT_MARKER_FILENAME,
                    entries=existing_entries,
                )

            report("Validating project content", 0.0)
            self._validate()
            final_dir = self.output_dir
            os.makedirs(os.path.join(final_dir, "Data"), exist_ok=False)
            self._runtime_platform = str(platform_host.get("platform", "")).strip().casefold()

            report("Cooking project assets", 0.1)
            self._copy_game_data(final_dir, package_builtin_resources=True)
            report("Compiling project scripts", 0.45)
            self._compile_user_scripts(final_dir)
            self._compile_player_plugin_scripts(final_dir)
            self._write_runtime_asset_records(final_dir, package_builtin_resources=True)
            resource_root = Path(final_dir, "Data", "infernux", "resources")
            self._stage_cpu_work_artifacts(final_dir, architecture=platform_host.get("architecture"))
            if gpu_compute_aot:
                from infernux.engine.build.compute_aot import stage_compute_artifacts

                platform_name = str(platform_host.get("platform", "")).strip().casefold()
                target_name = {
                    "android": "Android/AOT",
                    "web": "Web/Player",
                    "windows": "Player/Windows",
                    "linux": "Player/Linux",
                }.get(platform_name, "Player/AOT")
                stage_compute_artifacts(
                    self.project_path,
                    self.cooked_python_source_paths(),
                    os.path.join(final_dir, "Data"),
                    target=target_name,
                    source_snapshots=self._player_python_source_texts,
                    resource_root=resource_root,
                )
            gpu_physics = self._stage_scene_shader_programs(final_dir, resource_root, player_runtime_root)
            self._process_build_icon(final_dir)
            self._process_splash_items(final_dir)
            self._relativize_scenes(final_dir)
            self._generate_manifest(final_dir, gpu_physics)
            self._cleanup_dist(final_dir)

            data_root = os.path.join(final_dir, f"{self.project_name}_Data")
            replace_path(os.path.join(final_dir, "Data"), data_root)
            report("Packing project content", 0.75)
            self._pack_content_archive(
                final_dir,
                package_builtin_resources=True,
                on_progress=on_progress,
                cancel_event=cancel_event,
            )
            self._write_payload_manifest(
                final_dir,
                platform_host=platform_host,
                include_runtime_archive=False,
            )
            report("Platform content ready", 1.0)
            return data_root
        finally:
            self.output_dir = original_output

    def _build_inner(self, _p, _blog, on_progress, cancel_event, build_start) -> str:
        """Internal build pipeline (separated for clean exception handling)."""

        _p(t("build.step.validating"), 0.00)
        self._validate()
        self._begin_output_transaction()

        _p(t("build.step.cleaning_output"), 0.02)
        self._clean_output()
        self._write_output_marker(self.output_dir, state="in_progress")

        _p(t("build.step.generating_boot"), 0.05)
        boot_script = self._generate_boot_script()

        _p(t("build.step.assembling_runtime"), 0.06)
        try:
            dist_dir = self._stage_player_runtime(
                boot_script,
                on_progress,
                cancel_event=cancel_event,
            )
        finally:
            # The boot source lives under the output directory. Remove it
            # before the compiled dist is moved there, otherwise the layout
            # pass can accidentally ship it inside Runtime/_build_temp.
            self._cleanup_temp(boot_script)

        _p(t("build.step.organizing_output"), 0.86)
        final_dir = self._organize_output(dist_dir)

        _p(t("build.step.copying_data"), 0.88)
        self._copy_game_data(final_dir)
        _p(t("build.step.compiling_scripts"), 0.91)
        self._compile_user_scripts(final_dir)
        self._compile_player_plugin_scripts(final_dir)
        self._write_runtime_asset_records(final_dir)
        _p(t("build.step.collecting_deps"), 0.915)
        user_packages = self._collect_user_dependencies()
        from infernux.engine.build.compute_aot import stage_compute_artifacts

        resource_root = Path(final_dir, "infernux", "resources")
        self._stage_cpu_work_artifacts(final_dir)
        stage_compute_artifacts(
            self.project_path,
            self.cooked_python_source_paths(),
            os.path.join(final_dir, "Data"),
            target=(
                "Player/Windows"
                if self._runtime_platform == "windows"
                else "Player/Linux"
            ),
            source_snapshots=self._player_python_source_texts,
            resource_root=resource_root,
        )
        gpu_physics = self._stage_scene_shader_programs(final_dir, resource_root, self.player_runtime_root)

        _p(t("build.step.processing_splash"), 0.93)
        self._process_build_icon(final_dir)
        self._process_splash_items(final_dir)

        _p(t("build.step.fixing_scenes"), 0.96)
        self._relativize_scenes(final_dir)

        _p(t("build.step.generating_manifest"), 0.97)
        self._generate_manifest(final_dir, gpu_physics)

        _p(t("build.step.cleaning_redundant"), 0.98)
        self._cleanup_dist(final_dir)
        self._stage_user_dependencies(final_dir, user_packages)

        _p("Organizing Player distribution", 0.9802)
        self._organize_player_layout(final_dir)

        _p("Packing Player bootstrap", 0.98035)
        self._pack_player_bootstrap_archive(
            final_dir,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )

        _p("Packing core runtime data", 0.9805)
        self._pack_core_runtime_archive(
            final_dir,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )

        _p("Packing optional parallel runtime data", 0.9807)
        self._pack_parallel_runtime_archive(final_dir)

        _p("Packing project content", 0.981)
        self._pack_content_archive(
            final_dir,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )

        _p("Writing Player runtime catalog", 0.984)
        self._write_payload_manifest(final_dir)

        # The in-progress marker protects cleanup while the build is mutable.
        # Final ownership is embedded in BuildManifest so the shipped root has
        # no packaging-only sentinel outside the strict bootstrap surface.
        try:
            os.remove(self._output_marker_path(final_dir))
        except FileNotFoundError:
            pass

        # A generated directory is not a successful Player until the strict
        # package audit accepts its complete public and private surfaces.
        # Keep this before the transaction commit so a platform packaging
        # regression cannot replace the user's last good build.
        _p("Auditing Player package", 0.989)
        from infernux.engine.player_package_audit import audit_player_package

        audit_player_package(final_dir, write_manifest=True)

        _p("Materializing direct Player runtime", 0.995)
        self._materialize_desktop_player_layout(final_dir)
        self._audit_direct_player_layout(final_dir)

        final_dir = self._commit_output_transaction(final_dir)

        _p(t("build.step.complete"), 1.0)
        elapsed_seconds = time.perf_counter() - build_start
        done_msg = t("build.completed_log").format(
            path=final_dir,
            seconds=elapsed_seconds,
        )
        Debug.log(done_msg)
        _blog(done_msg)
        return final_dir

    def _begin_output_transaction(self) -> None:
        """Claim an isolated sibling staging directory for this build."""

        if self._build_output_transaction is not None:
            raise RuntimeError("Player output transaction is already active")
        final_dir = resolved_path(self.output_dir)
        parent = os.path.dirname(final_dir)
        basename = os.path.basename(final_dir.rstrip("\\/"))
        os.makedirs(parent, exist_ok=True)
        lock_path = final_dir + ".infernux-build.lock"
        prefix = f".{basename}.infernux-staging-"
        backup_prefix = f".{basename}.infernux-previous-"

        def reclaim_stale_lock() -> None:
            try:
                lock_age = time.time() - os.stat(lock_path).st_mtime
            except OSError:
                return
            try:
                with open(lock_path, "r", encoding="utf-8") as stream:
                    owner = json.load(stream)
            except (OSError, json.JSONDecodeError, TypeError):
                owner = {}
            try:
                pid = int(owner.get("pid", 0)) if isinstance(owner, dict) else 0
            except (TypeError, ValueError):
                pid = 0
            if _player_builder_process_is_alive(pid) or (not pid and lock_age < 2.0):
                raise RuntimeError(
                    f"Another Player build owns this output directory: {final_dir}"
                )
            stale_staging = (
                str(owner.get("staging", "")) if isinstance(owner, dict) else ""
            )
            stale_backup = (
                str(owner.get("backup", "")) if isinstance(owner, dict) else ""
            )
            if stale_backup:
                stale_backup = resolved_path(stale_backup)
                if (
                    same_path(os.path.dirname(stale_backup), parent)
                    and os.path.basename(stale_backup).startswith(backup_prefix)
                    and os.path.exists(stale_backup)
                ):
                    if os.path.exists(final_dir):
                        _remove_player_path(stale_backup, ignore_errors=True)
                    else:
                        replace_path(stale_backup, final_dir)
            if stale_staging:
                stale_staging = resolved_path(stale_staging)
                if (
                    same_path(os.path.dirname(stale_staging), parent)
                    and os.path.basename(stale_staging).startswith(prefix)
                ):
                    _remove_player_path(stale_staging, ignore_errors=True)
            try:
                os.remove(lock_path)
            except FileNotFoundError:
                pass

        for _attempt in range(2):
            try:
                lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                break
            except FileExistsError:
                reclaim_stale_lock()
        else:
            raise RuntimeError(f"Unable to claim Player output: {final_dir}")

        generation = f"{os.getpid()}-{time.time_ns()}"
        staging = os.path.join(parent, f"{prefix}{generation}")
        backup = os.path.join(parent, f"{backup_prefix}{generation}")
        try:
            lock_payload = json.dumps(
                {
                    "pid": os.getpid(),
                    "project_identity": path_fingerprint(self.project_path),
                    "staging": portable_path(staging),
                    "backup": portable_path(backup),
                },
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8")
            os.write(lock_fd, lock_payload)
            os.fsync(lock_fd)
        finally:
            os.close(lock_fd)

        try:
            os.makedirs(staging, exist_ok=False)
        except Exception:
            try:
                os.remove(lock_path)
            except FileNotFoundError:
                pass
            raise
        self._build_output_transaction = {
            "final": final_dir,
            "staging": resolved_path(staging),
            "backup": resolved_path(backup),
            "lock": lock_path,
        }
        self.output_dir = resolved_path(staging)

    def _commit_output_transaction(self, staged_dir: str) -> str:
        """Publish a complete staging product while preserving the old one."""

        state = self._build_output_transaction
        if state is None or not same_path(staged_dir, state["staging"]):
            raise RuntimeError("Player output transaction staging identity changed")
        final_dir = state["final"]
        backup = state["backup"]
        moved_old = False
        try:
            if os.path.exists(final_dir):
                replace_path(final_dir, backup)
                moved_old = True
            try:
                replace_path(state["staging"], final_dir)
            except Exception:
                if moved_old and not os.path.exists(final_dir):
                    replace_path(backup, final_dir)
                raise
            if moved_old:
                _remove_player_path(backup, ignore_errors=True)
            self.output_dir = final_dir
            self._release_output_transaction_lock()
            self._build_output_transaction = None
            return final_dir
        except Exception:
            self.output_dir = final_dir
            raise

    def _release_output_transaction_lock(self) -> None:
        state = self._build_output_transaction
        if state is None:
            return
        try:
            os.remove(state["lock"])
        except FileNotFoundError:
            pass

    def _abort_output_transaction(self) -> None:
        state = self._build_output_transaction
        if state is None:
            return
        self.output_dir = state["final"]
        _remove_player_path(state["staging"], ignore_errors=True)
        self._release_output_transaction_lock()
        self._build_output_transaction = None

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _resolve_build_scene_guid(self, scene_guid: str) -> str:
        if type(scene_guid) is not str or not scene_guid.strip():
            raise ValueError("BuildSettings scene_guids must contain non-empty strings")
        entry = next(
            (
                item
                for item in self._asset_index_entries()
                if str(item.get("guid", "")) == scene_guid
            ),
            None,
        )
        if entry is None:
            raise ValueError(f"Build scene GUID is absent from AssetIndex: {scene_guid}")
        absolute = self._library_source_entry_path(entry)
        assets_root = resolved_path(os.path.join(self.project_path, "Assets"))
        if not is_path_within(absolute, assets_root, allow_root=False):
            raise ValueError(
                f"Build scene must be inside the project Assets folder: {scene_guid}"
            )
        if not absolute.lower().endswith(".scene"):
            raise ValueError(f"Build scene GUID must identify a .scene asset: {scene_guid}")
        return absolute

    def _validate(self):
        self._full_build_validated = False
        bs = os.path.join(
            self.project_path, "ProjectSettings", "BuildSettings.json"
        )
        if self._build_scene_guids_snapshot is None and not os.path.isfile(bs):
            raise FileNotFoundError(
                "BuildSettings.json not found. "
                "Open Build Settings in the editor and add at least one scene."
            )
        scene_guids = self._build_scene_guids()
        if type(scene_guids) is not list or not scene_guids:
            raise ValueError(
                "Build list is empty. Add at least one scene in Build Settings."
            )
        resolved_scenes = [
            self._resolve_build_scene_guid(scene_guid)
            for scene_guid in scene_guids
        ]
        missing = [scene for scene in resolved_scenes if not os.path.isfile(scene)]
        if missing:
            names = ", ".join(os.path.basename(m) for m in missing)
            raise FileNotFoundError(f"Scene file(s) not found: {names}")

        entries = self._asset_index_entries()
        selected = self._collect_library_asset_entries(entries)
        self._ensure_selected_particle_artifacts(selected)
        self._validate_animation_clip_assets()

        if self.icon_guid:
            icon_path = self._asset_source_for_guid(self.icon_guid, "Build icon")
            ext = os.path.splitext(icon_path)[1].lower()
            if ext not in self._ICON_EXTS:
                raise ValueError(
                    "Build icon must be a .png, .jpg, .jpeg, or .ico file."
                )

        self._validate_output_directory()
        self._full_build_validated = True

    def _asset_index_entries(self) -> list[dict]:
        """Share this build's owned snapshot; cook stages must not mutate it."""

        if self._asset_index_entries_snapshot is None:
            self._asset_index_entries_snapshot = load_asset_index(self.project_path)
        return self._asset_index_entries_snapshot

    def freeze_asset_index_entries(
        self, entries: list[dict], *, runtime_type_records: list[dict] | None = None,
    ) -> None:
        """Bind this one Player build to an editor-published AssetIndex.

        This is intentionally a copy rather than a path: the editor's file
        watcher may regenerate ``Library/AssetIndex.json`` while the Player
        cook is compiling scripts and packaging resources.
        """

        self._asset_index_entries_snapshot = copy.deepcopy(entries)
        self._runtime_type_records_snapshot = (
            None if runtime_type_records is None
            else copy.deepcopy([dict(record) for record in runtime_type_records])
        )

    def _validate_animation_clip_assets(self) -> None:
        """Reject dangling SpriteFrame references before packaging content."""
        from infernux.core.animation_clip import AnimationClip

        guid_paths = self._build_asset_guid_index()
        assets_root = os.path.join(self.project_path, "Assets")
        for root, _directories, filenames in os.walk(assets_root):
            for filename in filenames:
                if not filename.casefold().endswith(".animclip2d"):
                    continue
                clip_path = os.path.join(root, filename)
                clip = AnimationClip.load(clip_path)
                if clip is None:
                    raise ValueError(
                        f"AnimationClip is not valid current JSON: {clip_path}"
                    )
                try:
                    clip.validate_sprite_frame_references(
                        project_root=self.project_path,
                        guid_paths=guid_paths,
                    )
                except (OSError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"AnimationClip build validation failed for '{clip_path}': {exc}"
                    ) from exc

    def _output_marker_path(self, directory: Optional[str] = None) -> str:
        target_dir = resolved_path(directory or self.output_dir)
        return os.path.join(target_dir, self.OUTPUT_MARKER_FILENAME)

    def _validate_output_directory(self) -> None:
        if not self.output_dir:
            raise BuildOutputDirectoryError(
                "required",
                self.output_dir,
                marker_filename=self.OUTPUT_MARKER_FILENAME,
            )

        if os.path.isfile(self.output_dir):
            raise BuildOutputDirectoryError(
                "path-is-file",
                self.output_dir,
                marker_filename=self.OUTPUT_MARKER_FILENAME,
            )

        if not os.path.exists(self.output_dir):
            return

        if not os.path.isdir(self.output_dir):
            raise BuildOutputDirectoryError(
                "path-not-directory",
                self.output_dir,
                marker_filename=self.OUTPUT_MARKER_FILENAME,
            )

        entries = [entry.name for entry in os.scandir(self.output_dir)]
        if not entries:
            return
        marker_path = self._output_marker_path(self.output_dir)
        if self._is_owned_output_marker(marker_path):
            return
        if self._is_owned_build_manifest(self.output_dir):
            return

        raise BuildOutputDirectoryError(
            "not-empty-unmarked",
            self.output_dir,
            marker_filename=self.OUTPUT_MARKER_FILENAME,
            entries=sorted(entries),
        )

    # ------------------------------------------------------------------
    # Clean output
    # ------------------------------------------------------------------

    def _clean_output(self):
        os.makedirs(self.output_dir, exist_ok=True)
        self._validate_output_directory()

        for name in os.listdir(self.output_dir):
            path = os.path.join(self.output_dir, name)
            if os.path.isdir(path) and not os.path.islink(path):
                shutil.rmtree(path)
            else:
                try:
                    os.remove(path)
                except FileNotFoundError:
                    continue

            if os.path.exists(path):
                raise OSError(f"Failed to clean output path: {path}")

    def _is_owned_output_marker(self, marker_path: str) -> bool:
        try:
            with open(marker_path, "r", encoding="utf-8") as marker_file:
                payload = json.load(marker_file)
        except (OSError, json.JSONDecodeError):
            return False
        return (
            isinstance(payload, dict)
            and payload.get("tool") == "Infernux"
            and payload.get("kind") == "build-output"
            and payload.get("project_name") == self.project_name
            and payload.get("project_identity") == path_fingerprint(self.project_path)
            and payload.get("state") in {"in_progress", "complete"}
        )

    def _is_owned_build_manifest(self, directory: str) -> bool:
        from infernux.engine.platform_player_bootstrap import read_player_build_manifest

        data_root = os.path.join(
            resolved_path(directory),
            f"{self.project_name}_Data",
        )
        try:
            payload = read_player_build_manifest(data_root)
        except (OSError, RuntimeError):
            return False
        ownership = payload.get("build_output", {})
        return (
            isinstance(ownership, dict)
            and ownership.get("tool") == "Infernux"
            and ownership.get("project_name") == self.project_name
            and ownership.get("project_identity") == path_fingerprint(self.project_path)
        )

    def _write_output_marker(self, final_dir: str, *, state: str = "complete") -> None:
        if state not in {"in_progress", "complete"}:
            raise ValueError(f"Unsupported build output state: {state}")
        marker_path = self._output_marker_path(final_dir)
        os.makedirs(os.path.dirname(marker_path), exist_ok=True)
        marker_payload = {
            "tool": "Infernux",
            "kind": "build-output",
            "project_name": self.project_name,
            "project_identity": path_fingerprint(self.project_path),
            "state": state,
            "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        write_json_atomic(marker_path, marker_payload)

    # ------------------------------------------------------------------
    # Generate boot script (temporary, fed to Nuitka)
    # ------------------------------------------------------------------

    def _generate_boot_script(self) -> str:
        """Generate the native-bridge entry script consumed by Nuitka."""

        boot_dir = os.path.join(self.output_dir, self._BUILD_TEMP_DIR_NAME)
        os.makedirs(boot_dir, exist_ok=True)
        boot_path = os.path.join(boot_dir, "boot.py")
        shutil.copyfile(Path(__file__).with_name("_player_boot_template.py"), boot_path)
        return boot_path

    # ------------------------------------------------------------------
    # Precompiled platform runtime assembly
    # ------------------------------------------------------------------

    def _stage_player_runtime(
        self,
        boot_script: str,
        on_progress: Optional[Callable[[str, float], None]],
        cancel_event: Optional[threading.Event] = None,
    ) -> str:
        """Restore the selected plugin payload, independent of compiler caches."""
        from .precompiled_player import stage_desktop_runtime

        if cancel_event is not None and cancel_event.is_set():
            raise _BuildCancelled()
        if on_progress:
            on_progress("Assembling the platform plugin's precompiled Player", 0.06)
        dist_dir = stage_desktop_runtime(
            self.player_runtime_root,
            os.path.join(self.project_path, "Cache", "Build", "Desktop"),
            parallel=self.include_jit_runtime,
        )
        try:
            if cancel_event is not None and cancel_event.is_set():
                raise _BuildCancelled()
            return dist_dir
        except BaseException:
            shutil.rmtree(os.path.dirname(dist_dir))
            raise

    def _stage_user_dependencies(self, final_dir: str, user_packages: List[str]) -> None:
        from .player_dependencies import resolve_runtime_dependencies, stage_runtime_dependencies

        bundled = {"infernux", "numpy", "packaging"}
        if self.include_jit_runtime:
            bundled.update(("numba", "llvmlite"))
        dependencies = resolve_runtime_dependencies(
            user_packages,
            requirements=self._player_dependency_requirements,
            constraints=getattr(self, "_player_dependency_constraints", ()),
            bundled=bundled,
            forbidden=() if self.include_jit_runtime else ("numba", "llvmlite"),
        )
        self._player_dependency_files = ()
        if dependencies:
            root = Path(final_dir) / ".player-dependencies"
            self._player_dependency_files = stage_runtime_dependencies(dependencies, root)

    def _player_host_path(self) -> str:
        """The selected platform package owns the game's native host."""
        host_name = "InfernuxPlayerHost.exe" if sys.platform == "win32" else "InfernuxPlayerHost"
        candidate = os.path.join(self.player_runtime_root, host_name)
        if not os.path.isfile(candidate):
            raise RuntimeError(f"{host_name} is required for Player packaging")
        return candidate

    # ------------------------------------------------------------------
    # Organize output: move dist contents to the final output directory
    # ------------------------------------------------------------------

    def _organize_output(self, dist_dir: str) -> str:
        """Move the assembled platform distribution into self.output_dir.

        The dist_dir lives under the project's ``Cache/Build/Desktop``
        staging tree. We move every item into the user's chosen output
        directory.
        Returns the final directory path.
        """
        final_dir = self.output_dir
        os.makedirs(final_dir, exist_ok=True)

        # Move whole package directories, preserving their authored case.
        # On the same volume these are directory renames, not recursive copies.
        for item in os.listdir(dist_dir):
            src = os.path.join(dist_dir, item)
            dst = os.path.join(final_dir, item)
            shutil.move(src, dst)

        game_name = f"{self.project_name}.exe" if sys.platform == "win32" else self.project_name
        game_executable = os.path.join(final_dir, game_name)
        host = self._player_host_path()
        if os.path.exists(game_executable):
            os.remove(game_executable)
        shutil.copy2(host, game_executable)
        if sys.platform == "win32" and self.icon_guid:
            from .build.windows_icon import embed_player_icon

            embed_player_icon(game_executable, self._asset_source_for_guid(self.icon_guid, "Build icon"))
        elif sys.platform != "win32":
            os.chmod(game_executable, os.stat(game_executable).st_mode | 0o111)

        # Both directories were allocated for this assembly only. Empty-directory
        # removal cannot recursively erase unrelated files if that contract breaks.
        os.rmdir(dist_dir)
        os.rmdir(os.path.dirname(dist_dir))

        return final_dir

    def _organize_player_layout(self, final_dir: str) -> None:
        """Create the single-entry <Game>_Data layout before packing."""

        data_source = os.path.join(final_dir, "Data")
        if not os.path.isdir(data_source):
            raise RuntimeError(
                "Player layout organization requires the current Data staging directory"
            )
        data_name = f"{self.project_name}_Data"
        data_root = os.path.join(final_dir, data_name)
        if os.path.exists(data_root):
            raise RuntimeError(f"Player Data target already exists: {data_root}")
        replace_path(data_source, data_root)

        expected_executable = (
            f"{self.project_name}.exe" if sys.platform == "win32" else self.project_name
        )
        executable_names = [
            name
            for name in os.listdir(final_dir)
            if os.path.isfile(os.path.join(final_dir, name))
            and (
                name.casefold().endswith(".exe")
                if sys.platform == "win32"
                else (
                    not os.path.splitext(name)[1]
                    and bool(os.stat(os.path.join(final_dir, name)).st_mode & 0o111)
                )
            )
        ]
        if executable_names != [expected_executable]:
            raise RuntimeError(
                "Player layout requires exactly one root executable named "
                f"{expected_executable}; found {executable_names}"
            )

    def _process_build_icon(self, final_dir: str) -> None:
        """Stage the project icon for the runtime window and taskbar."""
        self._built_icon_path = ""
        if not self.icon_guid:
            return
        icon_path = self._asset_source_for_guid(self.icon_guid, "Build icon")
        extension = os.path.splitext(icon_path)[1].lower()
        branding_dir = os.path.join(final_dir, "Data", "Branding")
        os.makedirs(branding_dir, exist_ok=True)
        destination = os.path.join(branding_dir, "icon" + extension)
        shutil.copy2(icon_path, destination)
        self._built_icon_path = portable_path(relative_path(destination, os.path.join(final_dir, "Data")))

    # ------------------------------------------------------------------
    # Game data
    # ------------------------------------------------------------------

    def _copy_game_data(
        self,
        final_dir: str,
        *,
        package_builtin_resources: bool = False,
    ):
        """Copy authored data and selected runtime artifacts to Data/."""
        self._runtime_artifact_bindings = {}
        self._runtime_artifact_source_paths = set()
        self._player_python_source_paths: set[str] = set()
        self._player_python_source_texts: dict[str, str] = {}
        data_dir = os.path.join(final_dir, "Data")
        # Runtime settings are an explicit whitelist. Recursively copying the
        # authoring ProjectSettings directory would make every future Editor
        # or MCP document an accidental Player dependency.
        for relative in sorted(self._GAME_DATA_FILES):
            source = os.path.join(self.project_path, *relative.split("/"))
            if not os.path.isfile(source):
                continue
            destination = os.path.join(data_dir, *relative.split("/"))
            os.makedirs(os.path.dirname(destination), exist_ok=True)
            shutil.copy2(source, destination)

        self._prepare_startup_warmup_registry(data_dir)

        self._stage_player_plugins(data_dir)
        self._copy_cooked_assets(
            data_dir,
            package_builtin_resources=package_builtin_resources,
        )
        self._prune_player_editor_data(data_dir)
        self._stage_library_runtime_artifacts(data_dir)
        self._stage_library_runtime_documents(data_dir)
        self._stage_cpu_jit_cache(data_dir)

        self._write_particle_runtime_index(data_dir)
        self._copy_particle_data_interface_artifacts(data_dir)

        self._filter_shipped_requirements(data_dir)

    def _prepare_startup_warmup_registry(self, data_dir: str) -> None:
        """Seal editor-confirmed warmups for the exact Player target."""
        path = os.path.join(data_dir, "Library", "StartupWarmup.json")
        if not os.path.isfile(path):
            return
        with open(path, "r", encoding="utf-8") as stream:
            document = json.load(stream)
        if document.get("schema") != "infernux.startup-warmup":
            raise RuntimeError(f"Invalid startup warmup registry: {path}")
        entries = document.get("entries")
        if not isinstance(entries, dict):
            raise RuntimeError(f"Startup warmup registry entries are invalid: {path}")
        target = str(getattr(self, "_runtime_platform", "")).strip().casefold()
        if not target:
            target = "windows" if sys.platform == "win32" else "linux"
        target = {"win32": "windows", "emscripten": "web"}.get(target, target)
        for record in entries.values():
            if not isinstance(record, dict) or record.get("status") != "ready":
                raise RuntimeError("Player build requires every startup warmup to be ready")
            record["platform"] = target
            # The source path is useful only to invalidate an Editor cache
            # after a script save. A source-less Player resolves warmup hooks
            # through RuntimeTypeRegistry, so retaining the author machine's
            # absolute path is both meaningless and non-portable.
            record.pop("source", None)
            record.pop("source_sha256", None)
        document["platform"] = target
        write_json_atomic(path, document, indent=None)

    def _stage_cpu_jit_cache(self, data_dir: str) -> None:
        """Pack precompiled CPU JIT entries for same-ABI desktop Players.

        Numba cache records contain target ABI data, so a Windows cache must
        never be copied into Android/Web packages.  The platform cook sets
        ``_runtime_platform``; ordinary desktop builds use the host platform.
        The Player extracts these small entries into its writable cache root
        on first use, avoiding a compiler hit on the first scene.
        """
        platform_name = str(getattr(self, "_runtime_platform", "")).casefold()
        host_name = "windows" if sys.platform == "win32" else "linux"
        if platform_name != host_name:
            return
        source_root = os.path.join(
            self.project_path, "Library", "Artifacts", "Compute", "CPU"
        )
        if not os.path.isdir(source_root):
            return
        files = [
            name for name in os.listdir(source_root)
            if name.startswith("inx-") and name.endswith((".nbi", ".nbc"))
        ]
        if not files:
            return
        destination_root = os.path.join(
            data_dir, "Library", "Artifacts", "Compute", "CPU"
        )
        os.makedirs(destination_root, exist_ok=True)
        for name in sorted(files):
            shutil.copy2(os.path.join(source_root, name), os.path.join(destination_root, name))

    def _stage_cpu_work_artifacts(self, final_dir: str, *, architecture=None) -> None:
        from infernux.engine.build.cpu_work_aot import stage_cpu_work_artifacts

        stage_cpu_work_artifacts(self.project_path, self._player_python_source_texts,
                                 os.path.join(final_dir, "Data"), platform=self._runtime_platform,
                                 architecture=architecture)

    def cooked_python_source_paths(self) -> tuple[str, ...]:
        """Return Python sources selected by this build's frozen cook closure.

        Dependency and target policy checks must inspect the same GUID-owned
        files that were staged for the Player.  In particular, walking the
        authoring ``Assets`` tree would incorrectly include Editor-only files
        and miss enabled package Runtime scripts.  This method is valid only
        after the selected Assets and package scripts have been compiled.
        """

        cooked_sources = getattr(self, "_player_python_source_paths", None)
        if cooked_sources is None:
            raise RuntimeError(
                "Player Python source closure is unavailable before content cook"
            )
        return tuple(sorted(cooked_sources, key=path_key))

    def _filter_shipped_requirements(self, data_dir: str) -> None:
        req_file = os.path.join(data_dir, "ProjectSettings", "requirements.txt")
        if not os.path.isfile(req_file):
            return

        with open(req_file, "r", encoding="utf-8") as f:
            lines = f.readlines()

        def _keep(line: str) -> bool:
            if self._is_game_build_excluded_requirement(line):
                return False
            if not self.include_jit_runtime and re.match(r"^\s*(?:numba|llvmlite)\b", line, re.IGNORECASE):
                return False
            return True

        filtered = [line for line in lines if _keep(line)]
        if len(filtered) == len(lines):
            return

        with open(req_file, "w", encoding="utf-8") as f:
            f.writelines(filtered)

    # ------------------------------------------------------------------
    # Collect user script dependencies
    # ------------------------------------------------------------------

    # Packages that are already bundled by the engine or excluded on
    # purpose — never add them via --include-package even if a user
    # script imports them.
    _BUILTIN_MODULES = frozenset({
        # Standard library supplied by the precompiled Player.
        *sys.stdlib_module_names,
        # The engine package is supplied by the precompiled Player.
        "infernux",
        # Build tools have no Player role. Third-party libraries used by project
        # scripts must still be staged, even when the Editor also depends on them.
        "tkinter", "unittest", "test", "pip", "setuptools",
        "distutils", "ensurepip",
    })

    # ------------------------------------------------------------------
    # Compile user scripts
    # ------------------------------------------------------------------

    def _cook_compute_source(self, source_text: str) -> str:
        """Freeze the target's CPU model and source-less GPU kernel metadata."""
        from infernux._compiler.source_metadata import embed_compute_sources

        cooked = source_text
        if self.include_jit_runtime:
            cooked = _jit_kernels.build_auto_parallel_embedded_source(cooked) or cooked
        else:
            cooked = _jit_kernels.build_interpreted_cpu_source(cooked)
        return embed_compute_sources(cooked)

    def _finalize_runtime_script_catalog(self, data_dir: str) -> None:
        """Write the one authoritative Player script and type catalog.

        Project Assets and enabled package Runtime scripts are one gameplay
        domain. Both compilation passes feed this method; the later package
        pass deterministically replaces the intermediate Assets-only catalog.
        """
        guid_map = dict(getattr(self, "_runtime_script_guid_map", {}))
        manifest_path = os.path.join(data_dir, "_script_guid_map.json")
        if guid_map:
            write_json_atomic(manifest_path, guid_map, indent=None)
        elif os.path.exists(manifest_path):
            os.remove(manifest_path)

        snapshot = self._runtime_type_records_snapshot
        if guid_map and snapshot is None:
            raise RuntimeError("Player script cook requires owner-published runtime type records")
        self._runtime_type_records = sorted(
            (copy.deepcopy(record) for record in snapshot or ()
             if record["script_guid"] in guid_map),
            key=lambda record: str(record["type_guid"]),
        )
        library_dir = os.path.join(data_dir, "Library")
        os.makedirs(library_dir, exist_ok=True)
        write_json_atomic(
            os.path.join(library_dir, self._RUNTIME_TYPE_REGISTRY_FILENAME),
            {
                "$schema": RUNTIME_TYPE_REGISTRY_SCHEMA,
                "types": self._runtime_type_records,
            },
        )

    def _compile_user_scripts(self, final_dir: str):
        """Compile .py in Data/Assets/ to .pyc and remove originals.

        Script identity comes only from the current Library AssetIndex. The
        authoring ``.meta`` files never enter staging or the Player package.
        """
        assets_dir = os.path.join(final_dir, "Data", "Assets")
        if not os.path.isdir(assets_dir):
            return
        if not hasattr(self, "_player_python_source_paths"):
            self._player_python_source_paths = set()
            self._player_python_source_texts = {}

        data_dir = os.path.join(final_dir, "Data")
        guid_map: dict[str, str] = {}
        project_assets = os.path.join(self.project_path, "Assets")
        cooked_guid_by_path = {
            relative_path(self._library_source_entry_path(entry), self.project_path)
            .replace("\\", "/")
            .casefold(): str(guid)
            for guid, entry in getattr(self, "_cooked_asset_entries", {}).items()
            if is_path_within(
                self._library_source_entry_path(entry),
                project_assets,
                allow_root=False,
            )
        }

        # R7 embeds verified parallel implementations in the owning script
        # bytecode. Purge stale outputs from older incremental build folders
        # before they can be mistaken for user scripts or shipped.
        for root, _dirs, files in os.walk(assets_dir):
            for fname in files:
                if fname.endswith((".autop.py", ".autop.pyc")):
                    try:
                        os.remove(os.path.join(root, fname))
                    except FileNotFoundError:
                        pass

        # First pass: build GUID -> .pyc relative-path map from the selected
        # current AssetIndex closure. There is deliberately no .meta fallback.
        for root, _dirs, files in os.walk(assets_dir):
            for fname in files:
                if is_host_python_source(fname):
                    py_path = os.path.join(root, fname)
                    staged_relative = relative_path(py_path, data_dir).replace("\\", "/")
                    indexed_guid = cooked_guid_by_path.get(staged_relative.casefold(), "")
                    if not indexed_guid:
                        raise RuntimeError(
                            "Player script cook found a staged script without a "
                            f"current AssetIndex identity: {staged_relative}"
                        )
                    guid_map[indexed_guid] = relative_path(py_path + "c", data_dir)
                    self._player_python_source_paths.add(
                        resolved_path(
                            self._library_source_entry_path(
                                self._cooked_asset_entries[indexed_guid]
                            )
                        )
                    )

        # Second pass: compile and remove originals
        from infernux.renderstack.discovery import _index_render_script

        self._render_script_index = {}
        guid_by_runtime_path = {
            str(path).replace("\\", "/").casefold(): str(guid)
            for guid, path in guid_map.items()
        }
        for root, _dirs, files in os.walk(assets_dir):
            for fname in files:
                if is_host_python_source(fname):
                    py_path = os.path.join(root, fname)
                    try:
                        with open(py_path, "r", encoding="utf-8") as sf:
                            source_text = sf.read()
                        runtime_path = relative_path(py_path + "c", data_dir).replace("\\", "/")
                        script_guid = guid_by_runtime_path.get(runtime_path.casefold(), "")
                        authored_source = self._library_source_entry_path(
                            self._cooked_asset_entries[script_guid]
                        )
                        self._player_python_source_texts[resolved_path(authored_source)] = source_text
                        cooked_source = self._cook_compute_source(source_text)
                        _index_render_script(self._render_script_index, runtime_path, cooked_source)
                        if cooked_source != source_text:
                            with open(py_path, "w", encoding="utf-8", newline="\n") as compiled_source:
                                compiled_source.write(cooked_source)
                    except ValueError as exc:
                        raise RuntimeError(
                            f"compute compilation rejected for {fname}: {exc}"
                        ) from exc
                    py_compile.compile(
                        py_path,
                        cfile=py_path + "c",
                        dfile=relative_path(py_path, data_dir),
                        optimize=2,
                        doraise=True,
                    )
                    os.remove(py_path)

        self._runtime_script_guid_map = guid_map
        self._finalize_runtime_script_catalog(data_dir)

    def _stage_scene_shader_programs(self, final_dir, resource_root, player_runtime_root):
        from infernux.engine.build.shader_programs import WEB_STARTUP_GRAPHICS_FILENAME, stage_scene_shader_programs

        data_root = Path(final_dir, "Data")
        web = self._runtime_platform == "web"
        startup_graphics = Path(final_dir, WEB_STARTUP_GRAPHICS_FILENAME) if web else None
        self._script_shader_pairs = []
        gpu_physics = stage_scene_shader_programs(
            data_root, data_root / "Library" / self._RUNTIME_ASSET_RECORDS_FILENAME, self._cooked_asset_entries,
            self._build_scene_guids(), resource_root, Path(self.project_path, "Library", "Cache"), web,
            startup_graphics=startup_graphics, script_sources=self._player_python_source_texts,
            script_programs=Path(self.project_path, "ProjectSettings", "PlayerShaders.json"),
            script_shader_pairs=self._script_shader_pairs)
        if gpu_physics["required"]:
            if not player_runtime_root:
                raise ValueError("GPU physics cook requires the selected platform Player payload directory")
            source = Path(player_runtime_root, "InxPhyGpu.bin")
            if not source.is_file():
                raise FileNotFoundError(f"GPU physics archive missing from the selected Player payload: {source}")
            destination = data_root / "Library" / "ShaderPrograms"
            destination.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination / source.name)
        return gpu_physics


    # Splash items
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Relativize scene paths
    # ------------------------------------------------------------------


    # ------------------------------------------------------------------
    # Generate BuildManifest.json
    # ------------------------------------------------------------------


    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------


