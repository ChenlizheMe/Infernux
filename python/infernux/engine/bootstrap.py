"""
EditorBootstrap — structured editor initialization.

Breaks the monolithic ``release_engine()`` startup path into explicit
startup steps. Each step is a separate method, closures become instance
methods, and panel/manager references live on the bootstrap instance.
"""

from __future__ import annotations

import os
import time
from typing import Optional

import infernux.resources as _resources
from infernux.debug import Debug
from infernux.engine.engine import Engine, LogLevel
from infernux.engine.play_mode import PlayModeManager, PlayModeState
from infernux.engine.scene_manager import SceneFileManager
from infernux.engine.ui import (
    SceneViewPanel,
    GameViewPanel,
    WindowManager,
    UIEditorPanel,
    EditorServices,
)
from infernux.engine.ui import panel_state as _panel_state

_TOTAL_STEPS = 15
_INITIAL_GAME_WARMUP_TIMEOUT_SECONDS = 12.0


def _signal_progress(current_step: int, total: int, message: str) -> None:
    """Write bootstrap progress to the launcher splash via the ready-file."""
    ready_file = os.environ.get("_INFERNUX_READY_FILE", "").strip()
    if not ready_file:
        return
    try:
        with open(ready_file, "w", encoding="utf-8") as f:
            f.write(f"LOADING:{current_step}/{total}:{message}\n")
            f.flush()
            os.fsync(f.fileno())
    except OSError as exc:
        Debug.log_suppressed("EditorBootstrap.write_loading_progress", exc)

from ._bootstrap_panels import BootstrapPanelsMixin
from ._bootstrap_selection import BootstrapSelectionMixin
from ._bootstrap_wiring import BootstrapWiringMixin


class EditorBootstrap(BootstrapPanelsMixin, BootstrapSelectionMixin, BootstrapWiringMixin):
    """Orchestrates the full editor startup sequence."""

    _instance: Optional["EditorBootstrap"] = None

    def __init__(self, project_path: str, engine_log_level=LogLevel.Info):
        EditorBootstrap._instance = self
        self.project_path = project_path
        self.engine_log_level = engine_log_level

        # Managers
        self.engine: Optional[Engine] = None
        self.undo_manager = None
        self.scene_file_manager: Optional[SceneFileManager] = None
        self.window_manager: Optional[WindowManager] = None
        self.services: Optional[EditorServices] = None

        # Panels
        self.shortcut_input = None
        self.menu_bar = None
        self.toolbar = None
        self.hierarchy = None
        self.inspector_panel = None  # C++ InspectorPanel (native)
        self.project_panel = None
        self.console = None  # C++ ConsolePanel (native)
        self.status_bar = None
        self.scene_view: Optional[SceneViewPanel] = None
        self.game_view: Optional[GameViewPanel] = None
        self.ui_editor: Optional[UIEditorPanel] = None

        # Last authoritative typed selection published to the journal.
        self._prev_selection_snapshot = None

        # Progress tracking for launcher splash
        self._progress_step = 0
        self._progress_started_at = time.perf_counter()
        self._progress_phase_started_at = self._progress_started_at
        self._progress_phase_message = ""

    @classmethod
    def instance(cls) -> Optional["EditorBootstrap"]:
        return cls._instance

    # ── Public entry point ─────────────────────────────────────────────

    def run(self):
        """Execute all bootstrap steps and start the main loop."""
        self._report_progress("Checking project requirements\u2026")
        self._ensure_project_requirements()

        self._report_progress("Initializing renderer\u2026")
        self._init_engine()

        self._report_progress("Publishing asset catalog\u2026")
        self._complete_initial_asset_catalog()

        self._report_progress("Creating managers\u2026")
        self._create_managers()

        # Authoring operations are engine Host capabilities. Transports such
        # as MCP discover and invoke this registry but do not own its lifetime.
        from infernux.host import install_editor_operations

        install_editor_operations(self.project_path)
        # Automation Host transport: the editor owns the loopback bridge and
        # the operation registry; automation clients discover it through the
        # project descriptor and never own the world.
        self.automation_bridge = None
        try:
            from infernux.host.bridge import start

            self.automation_bridge = start(self.project_path)
        except Exception as exc:
            from infernux.debug import Debug

            Debug.log_warning(f"Automation bridge is unavailable: {exc}")

        self._report_progress("Preloading project plugins\u2026")
        self._load_plugins()

        self._report_progress("Loading layout\u2026")
        self._setup_layout_persistence()

        self._report_progress("Registering window types\u2026")
        self._register_window_types()

        self._report_progress("Creating editor panels\u2026")
        self._create_panels()

        self._report_progress("Wiring selection system\u2026")
        self._wire_selection_system()

        self._report_progress("Setting up UI editor\u2026")
        self._wire_ui_editor()

        self._report_progress("Preparing scene system\u2026")
        self._setup_scene_change_cleanup()

        self._report_progress("Refreshing project resources\u2026")
        if self.engine:
            resources = getattr(self.engine, "_resources_manager", None)
            if resources is not None:
                try:
                    resources.watch_engine_sources()
                except Exception as exc:
                    from infernux.debug import Debug

                    Debug.log_warning(f"Engine source reload is unavailable: {exc}")
            self.engine.prepare_startup_refresh()
            # Lifecycle scripts created without a .meta sidecar only enter the
            # GUID catalog with this refresh commit; load them now instead of
            # on the next editor restart.
            if self.plugin_manager is not None:
                self.plugin_manager.catch_up_preloads()
            self._prewarm_inspector_metadata()

        self._report_progress("Preparing particle artifacts\u2026")
        self._ensure_particle_artifacts()

        self._report_progress("Loading scene\u2026")
        self._load_initial_scene()
        self._warmup_initial_editor_scene()

        self._finish_progress()

        if self.automation_bridge is not None:
            try:
                self.automation_bridge.attach_editor_signals()
            except Exception as exc:
                from infernux.debug import Debug

                Debug.log_warning(f"Automation signals are unavailable: {exc}")

        if self.engine is None:
            raise RuntimeError("Editor startup completed without an Engine")
        native = self.engine.get_native_engine()
        if native is None:
            raise RuntimeError("Editor startup completed without a native Engine")
        native.request_full_speed_frame()

    def _report_progress(self, message: str):
        """Notify the launcher splash of the current bootstrap step."""
        now = time.perf_counter()
        if self._progress_phase_message:
            self._log_startup_profile(
                "Editor startup phase "
                f"'{self._progress_phase_message}' completed in "
                f"{(now - self._progress_phase_started_at) * 1000.0:.1f} ms"
            )
        self._progress_step += 1
        self._progress_phase_started_at = now
        self._progress_phase_message = message
        _signal_progress(self._progress_step, _TOTAL_STEPS, message)

    def _finish_progress(self) -> None:
        now = time.perf_counter()
        if self._progress_phase_message:
            self._log_startup_profile(
                "Editor startup phase "
                f"'{self._progress_phase_message}' completed in "
                f"{(now - self._progress_phase_started_at) * 1000.0:.1f} ms"
            )
        self._log_startup_profile(
            f"Editor startup completed in {(now - self._progress_started_at) * 1000.0:.1f} ms"
        )

    @staticmethod
    def _log_startup_profile(message: str) -> None:
        if os.environ.get("INFERNUX_PROFILE_STARTUP", "").strip() == "1":
            Debug.log(message)

    def _ensure_particle_artifacts(self) -> None:
        """Prepare particle Library products before starting interactive rendering."""
        from infernux.particle.artifact import ParticleArtifactRegistry

        ParticleArtifactRegistry.ensure_project_compiled(
            self.project_path,
            prepare_runtime=True,
        )

    def _ensure_project_requirements(self):
        from infernux.engine.project_requirements import ensure_project_requirements

        if not ensure_project_requirements(self.project_path, auto_install=True):
            raise RuntimeError(
                "Project Python requirements could not be satisfied. Restore "
                "ProjectSettings/requirements.txt and install its dependencies "
                "before opening the project."
            )

    def _init_engine(self):
        self.engine = Engine(self.engine_log_level)
        self.engine.init_renderer(
            width=1600, height=900, project_path=self.project_path
        )
        # Source Hub and installed Hub can launch different Python/native
        # runtimes even when their window titles show the same engine version.
        import sys
        from infernux.lib import _Infernux

        self._log_startup_profile(
            f"INFERNUX_RUNTIME python={sys.executable!r} "
            f"python_version={sys.version.split()[0]} "
            f"editor={__file__!r} native={_Infernux.__file__!r}"
        )
        native = self.engine.get_native_engine()
        if native is not None:
            timings = dict(native.startup_phase_timings_ms)
            self._log_startup_profile(
                "Native renderer startup phases: "
                + ", ".join(
                    f"{name}={float(milliseconds):.1f}ms"
                    for name, milliseconds in sorted(timings.items())
                )
            )
        from infernux.engine.ui.theme import Theme

        # Editor typography follows the visual guide; scene UIText keeps its own size.
        self.engine.set_gui_fonts(
            _resources.engine_ui_font_path,
            _resources.engine_font_cjk_path,
            _resources.engine_mono_font_path,
            Theme.EDITOR_FONT_SIZE,
        )

    def _complete_initial_asset_catalog(self) -> None:
        """Publish the native catalog before any scene or icon consumes it."""
        from infernux.core.assets import AssetManager

        if self.engine is None:
            raise RuntimeError("Asset catalog publication requires an Engine")
        database = self.engine.get_asset_database()
        if database is None:
            raise RuntimeError("Asset catalog publication requires an AssetDatabase")
        if bool(database.refresh_pending):
            # Native startup takes the deferred path after restoring a committed catalog.
            AssetManager._finish_editor_catalog_refresh(database.complete_pending_refresh)
        diagnostics = database._take_editor_startup_shader_diagnostics()
        if diagnostics:
            AssetManager._publish_catalog_shader_diagnostics(diagnostics)

    def _prewarm_inspector_metadata(self):
        # These catalogs and logical fields used to be discovered on the first
        # click. Prepare them while startup progress is still visible; schema
        # inspection does not load a GPU shader or create a device pipeline.
        # Import the material view here too: its first import used to land in
        # the first Cube's Inspector frame, after startup had already finished.
        from infernux.engine.ui.inspector_material import shader_utils
        from infernux.lib import AssetRegistry

        for stage in (".vert", ".frag"):
            shader_utils.get_shader_candidates(stage)
        registry = AssetRegistry.instance()
        default_material = registry.get_builtin_material("DefaultLit").serialize_document()
        shaders = default_material["shaders"]
        shader_utils.get_all_shader_property_names(shaders["vertex"], shaders["fragment"])

    def _create_managers(self):
        from infernux.engine.interaction import EditorInteractionCore
        from infernux.engine.undo import UndoManager

        self.interaction_core = EditorInteractionCore()
        from infernux.particle.artifact import ParticleArtifactRegistry
        from infernux.engine.ui import project_file_ops

        self.interaction_core.asset_mutations.add_observer(
            ParticleArtifactRegistry.on_asset_mutation
        )
        self.interaction_core.asset_mutations.add_observer(
            project_file_ops.on_asset_mutation
        )
        self.undo_manager = UndoManager(self.interaction_core.action_journal)

        self.scene_file_manager = SceneFileManager()
        self.scene_file_manager.set_asset_database(self.engine.get_asset_database())
        self.scene_file_manager.set_engine(self.engine.get_native_engine())

        self.window_manager = WindowManager(
            self.engine,
            self.interaction_core.panels,
            self.engine._register_editor_panel_gui,
        )
        self.interaction_core.asset_mutations.add_observer(
            self.window_manager.on_asset_mutation
        )

        self.services = EditorServices()
        self.services._engine = self.engine
        self.services._scene_file_manager = self.scene_file_manager
        self.services._play_mode_manager = self.engine._play_mode_manager
        self.services._window_manager = self.window_manager
        self.services._interaction_core = self.interaction_core
        self.services._asset_database = self.engine.get_asset_database()
        self.services._project_path = self.project_path

        # Pin editor UI icons early so Inspector/object fields never bind
        # descriptors from the unpinned texture-preview LRU cache.
        from infernux.engine.ui.editor_icons import EditorIcons

        EditorIcons.preload(self.engine.get_native_engine())

    def _load_plugins(self):
        from infernux.plugins import PluginManager

        self.plugin_manager = PluginManager.startup(
            self.project_path,
            engine=self.engine,
            runtime=False,
        )

    def _wire_toolbar_callbacks_on(self, tb, engine):
        """Shared helper: attach play/camera/grid callbacks to a ToolbarPanel."""
        EditorServices.instance().editor_controls = tb
        pmm = engine._play_mode_manager if engine else None
        from infernux.lib import PlayState
        from infernux.engine.play_mode import PlayModeState
        def _get_play_state():
            if not pmm:
                return PlayState.Edit
            state = pmm.state
            if state in (
                PlayModeState.PLAYING,
                PlayModeState.ENTERING,
                PlayModeState.RESTORING,
                PlayModeState.RECOVERY_REQUIRED,
            ):
                # The Stop control also owns explicit failed-restore recovery.
                return PlayState.Playing
            elif state == PlayModeState.PAUSED:
                return PlayState.Paused
            return PlayState.Edit
        def _get_play_time_str():
            if not pmm:
                return "00:00.000"
            t = pmm.total_play_time
            return f"{int(t//60):02d}:{t%60:06.3f}"

        from infernux.engine.interaction import CommandSource

        command_registry = self.interaction_core.commands
        camera_view_id = self.interaction_core.panels.view_command_target(
            type_id="toolbar"
        )
        if not camera_view_id:
            raise RuntimeError(
                "toolbar interaction descriptor must declare its View Command target"
            )
        tb.execute_command = lambda command_id, source, _argument: command_registry.execute(
            command_id,
            source=CommandSource(source),
        ).accepted
        tb.can_execute_command = lambda command_id, _argument: (
            command_registry.can_execute(
                command_id,
                command_registry.context(CommandSource.TOOLBAR),
            )
        )
        tb.get_play_state = _get_play_state
        tb.get_play_time_str = _get_play_time_str

        native = engine.get_native_engine() if engine else None
        if native:
            tb.is_show_grid = lambda: native.is_show_grid()
        if engine:
            tb.is_show_gizmos = lambda: engine.is_show_gizmos()

        def _sync_camera():
            cam = engine.editor_camera if engine else None
            if not cam:
                return tb.get_camera_settings()
            return {
                "orthographic": bool(cam.orthographic),
                "fov": float(cam.fov),
                "orthographic_size": float(cam.orthographic_size),
                "rotation_speed": float(cam.rotation_speed),
                "pan_speed": float(cam.pan_speed),
                "zoom_speed": float(cam.zoom_speed),
                "move_speed": float(cam.move_speed),
                "move_speed_boost": float(cam.move_speed_boost),
            }
        def _camera_snapshot(settings):
            return {
                "orthographic": bool(settings["orthographic"]),
                "fov": float(settings["fov"]),
                "orthographic_size": float(settings["orthographic_size"]),
                "rotation_speed": float(settings["rotation_speed"]),
                "pan_speed": float(settings["pan_speed"]),
                "zoom_speed": float(settings["zoom_speed"]),
                "move_speed": float(settings["move_speed"]),
                "move_speed_boost": float(settings["move_speed_boost"]),
            }

        active_camera_edits = set()

        def _apply_camera(settings):
            cam = engine.editor_camera if engine else None
            if not cam:
                return
            snapshot = _camera_snapshot(settings)
            cam.orthographic = snapshot["orthographic"]
            cam.fov = snapshot["fov"]
            cam.orthographic_size = snapshot["orthographic_size"]
            cam.rotation_speed = snapshot["rotation_speed"]
            cam.pan_speed = snapshot["pan_speed"]
            cam.zoom_speed = snapshot["zoom_speed"]
            cam.move_speed = snapshot["move_speed"]
            cam.move_speed_boost = snapshot["move_speed_boost"]
            edits = self.interaction_core.continuous_edits
            for edit_key in tuple(active_camera_edits):
                edits.update(edit_key, snapshot)

        def _camera_edit_key(field_name):
            return f"toolbar.camera.{str(field_name or '').strip()}"

        def _begin_camera_edit(field_name, initial_settings):
            edit_key = _camera_edit_key(field_name)
            if not edit_key.rsplit(".", 1)[-1]:
                raise ValueError("camera edit field must not be empty")
            initial = _camera_snapshot(initial_settings)
            descriptions = {
                "projection": "Change Scene Camera Projection",
                "toolbar.field_of_view": "Change Scene Camera Field of View",
                "toolbar.orthographic_size": "Change Scene Camera Orthographic Size",
                "toolbar.rotation_sensitivity": "Change Scene Camera Rotation Sensitivity",
                "toolbar.pan_speed": "Change Scene Camera Pan Speed",
                "toolbar.zoom_speed": "Change Scene Camera Zoom Speed",
                "toolbar.move_speed": "Change Scene Camera Move Speed",
                "toolbar.speed_boost": "Change Scene Camera Speed Boost",
                "reset": "Reset Scene Camera Settings",
            }
            description = descriptions.get(str(field_name), "Change Scene Camera Settings")
            self.interaction_core.continuous_edits.begin(
                edit_key,
                owner_id="toolbar",
                description=description,
                initial_value=initial,
                on_commit=lambda session: self.interaction_core.view_commands.set_value(
                    session.initial_value,
                    session.current_value,
                    _apply_camera,
                    description=session.description,
                    owner_view_id=camera_view_id,
                ),
                on_cancel=lambda session: _apply_camera(session.initial_value),
            )
            active_camera_edits.add(edit_key)

        def _end_camera_edit(field_name, final_settings):
            edit_key = _camera_edit_key(field_name)
            self.interaction_core.continuous_edits.update(
                edit_key,
                _camera_snapshot(final_settings),
            )
            active_camera_edits.discard(edit_key)
            self.interaction_core.continuous_edits.commit(edit_key)

        tb.sync_camera_from_engine = _sync_camera
        tb.apply_camera_to_engine = _apply_camera
        tb.begin_camera_edit = _begin_camera_edit
        tb.end_camera_edit = _end_camera_edit


    # ── Native panel callback wiring ───────────────────────────────────

    def _inspector_set_selected_file(self, path):
        """Compute asset category and call C++ SetSelectedFile."""
        if path:
            import os
            from infernux.core.asset_types import asset_category_from_extension
            if "::subtex:" in path:
                cat = "texture"
            elif "::submesh:" in path:
                cat = "mesh"
            elif "::submat:" in path:
                cat = "material"
            elif "::subanim:" in path:
                cat = "animclip3d"
            else:
                ext = os.path.splitext(path)[1].lower()
                cat = asset_category_from_extension(ext) or ""
            self.inspector_panel.set_selected_file(path, cat)
        else:
            self.inspector_panel.clear_selected_file()

    def _setup_scene_change_cleanup(self):
        def on_scene_changed():
            from infernux.engine.interaction import SelectionService

            selection = SelectionService.instance()
            before = selection.snapshot
            document_id = self.scene_file_manager.document_id
            if document_id:
                for view in (self.scene_view, self.game_view, self.ui_editor):
                    view.bind_document(document_id, preserve_previous=True)
            play_mode = PlayModeManager.instance()
            if play_mode is not None and play_mode.state is PlayModeState.RESTORING:
                self._reconcile_restored_scene_selection(before)
            else:
                selection.clear(reason="scene_changed", record_history=False)
            self.scene_view._fly_to_active = False
            self.scene_view._fly_to_last_obj_id = 0
            self.scene_view._fly_to_close = False

        self.scene_file_manager.set_on_scene_changed(on_scene_changed)

    def _setup_layout_persistence(self):
        from infernux.engine.user_data import get_project_editor_layout_root

        layout_dir = get_project_editor_layout_root(self.project_path)
        os.makedirs(layout_dir, exist_ok=True)
        _panel_state.init(str(layout_dir))

        imgui_ini_path = os.path.join(layout_dir, "imgui.ini")
        self.window_manager.set_imgui_ini_path(imgui_ini_path)

    def _persist_editor_state(self, *, include_scene_draft: bool = False):
        if bool(getattr(self, "_suspend_persist_state", False)):
            return
        if self.console is None or self.project_panel is None or self.window_manager is None:
            return
        if self.toolbar is not None:
            _panel_state.put("toolbar", {
                "camera_settings": self.toolbar.get_camera_settings(),
            })
        if self.console is not None:
            _panel_state.put("console", {
                "show_info": self.console.show_info,
                "show_warnings": self.console.show_warnings,
                "show_errors": self.console.show_errors,
                "collapse": self.console.collapse,
                "clear_on_play": self.console.clear_on_play,
                "error_pause": self.console.error_pause,
                "auto_scroll": self.console.auto_scroll,
            })
        _panel_state.put("project", {"current_path": self.project_panel.get_current_path()})
        _panel_state.put("window_manager", self.window_manager.save_state())
        if include_scene_draft and self.scene_file_manager:
            scene_state = self.scene_file_manager.save_session_state()
            if scene_state.get("dirty"):
                _panel_state.put("scene_session", scene_state)
            else:
                _panel_state.delete("scene_session")
        elif self.scene_file_manager and not self.scene_file_manager.is_dirty:
            _panel_state.delete("scene_session")
        if include_scene_draft:
            # This is the only persistence boundary allowed to capture the
            # global authoring session. Individual panels publish view state
            # only; they never serialize documents or flush panel_state.
            from infernux.engine.interaction import DocumentRegistry

            documents = DocumentRegistry.instance()
            document_session = documents.capture_session_state()
            if document_session["documents"]:
                _panel_state.put("document_session", document_session)
            else:
                _panel_state.delete("document_session")
        # Scene/Game views are runtime-driven and must not persist panel payloads.
        _panel_state.delete("panel:scene_view")
        _panel_state.delete("panel:game_view")

        # Persist individual panel states for every window id we still track
        # (singletons live in _default_instances; dynamically opened ids may only
        # appear in _window_instances until closed — those must still save).
        wm = self.window_manager
        from infernux.engine.interaction import DocumentRegistry

        documents = DocumentRegistry.instance()

        _panel_state.prune_document_view_states(
            is_document_backed=lambda view_id: wm.is_document_backed_view(
                view_id,
                wm.window_type_id(view_id),
            ),
            has_restorable_document=lambda view_id: (
                documents.document_for_view(view_id) is not None
                and not documents.is_session_restore_suppressed(view_id)
            ) or documents.has_pending_session_document(view_id),
        )
        seen_ids: set[str] = set()
        for wid in set(wm._default_instances.keys()) | set(wm._window_instances.keys()):
            if wid in seen_ids:
                continue
            seen_ids.add(wid)
            if wid in {"scene_view", "game_view"}:
                continue
            if (
                wm.is_document_backed_view(wid)
                and documents.is_session_restore_suppressed(wid)
            ):
                _panel_state.delete(f"panel:{wid}")
                continue
            inst = wm._window_instances.get(wid) or wm._default_instances.get(wid)
            if inst is None:
                continue
            if hasattr(inst, "save_state") and callable(inst.save_state):
                try:
                    data = inst.save_state()
                    if data:
                        _panel_state.put(f"panel:{wid}", data)
                    else:
                        _panel_state.delete(f"panel:{wid}")
                except Exception as exc:
                    Debug.log_suppressed(f"EditorBootstrap.save_state:{wid}", exc)

        _panel_state.save()

    def _load_initial_scene(self):
        import infernux.renderstack  # noqa: F401 — ensure RenderStack is discoverable
        self.scene_file_manager.load_last_scene_or_default()
        if self.scene_file_manager.last_scene_load["status"] != "failed":
            self.scene_file_manager.restore_session_state(_panel_state.get("scene_session"))

    def _warmup_initial_editor_scene(self) -> None:
        """Complete startup scene work and prepare both editor camera paths."""
        if self.engine is None or self.scene_file_manager is None:
            return
        native = self.engine.get_native_engine()
        if native is None or getattr(native, "exit_requested", False):
            return
        complete_startup = getattr(self.scene_file_manager, "complete_pending_startup_load", None)
        if callable(complete_startup):
            complete_startup()
        if not getattr(native, "has_renderer", False):
            return
        try:
            # Tick 0 builds the docked ImGui layout, resizes SceneRenderTarget
            # to the real viewport dimensions, marks SceneView visible, and
            # flushes initial physics broadphase while the window is still hidden.
            # Tick 1 renders the initial Scene View texture at that final size
            # so revealing the window never flashes "Loading scene...".
            self.engine.tick(0.0)
            if not native.exit_requested and self.engine.get_scene_texture_id() == 0:
                self.engine.tick(0.0)
            self.engine._initial_game_warmup = self._warmup_initial_game_view(
                native, self.scene_file_manager.document_id,
            )
        except Exception as exc:
            Debug.log_suppressed("EditorBootstrap.warmup_initial_editor_scene", exc)

    def _warmup_initial_game_view(self, native, document_id):
        from infernux.lib import SceneManager

        def still_editing():
            play_mode = self.engine.get_play_mode_manager()
            return (
                not native.exit_requested
                and not self.scene_file_manager.is_loading
                and self.scene_file_manager.document_id == document_id
                and play_mode is not None
                and play_mode.is_edit_mode
                and not play_mode.is_entering
            )

        if not still_editing():
            return
        world = SceneManager.instance()._authoring_runtime_world_id
        status = native._game_screen_status(world)
        if status["no_camera"] or status["completed_sequence"] or status["consumers"]:
            return

        # Scene and Game have distinct graph permutations. Drive the authored
        # Game view through its normal graph even when its tab is closed, so
        # the runtime clone inherits warm shader, pipeline and asset caches.
        width, height = self.game_view.render_target_size
        if not width or not height:
            # Auto resolution has no measured viewport until its tab opens.
            width, height = 1920, 1080
        consumer = "editor/startup-game"
        start = time.perf_counter()
        try:
            native._request_game_screen(consumer, world, width, height, required=True)
            while still_editing():
                status = native._game_screen_status(world)
                if status["completed_sequence"] or status["no_camera"] or status["error"] or status["consumers"] > 1:
                    break
                # A custom graph can legally omit screen color. It must not
                # keep the launcher splash waiting indefinitely for a sample.
                if time.perf_counter() - start >= _INITIAL_GAME_WARMUP_TIMEOUT_SECONDS:
                    break
                yield True
        finally:
            native._release_game_screen(consumer)
            self._log_startup_profile(
                f"Initial Game view preparation took {(time.perf_counter() - start) * 1000.0:.1f} ms "
                f"(completed sequence {status['completed_sequence']})"
            )
