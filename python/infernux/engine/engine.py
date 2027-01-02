import gc
import math
import os
import sys
import weakref
from typing import TYPE_CHECKING

from infernux import lib
from infernux.lib import Infernux, InxGUIRenderable, LogLevel, RuntimeMode, lib_dir
from infernux.engine.runtime_world_host import RuntimeWorldHost
from infernux.engine.project_context import set_project_root
from infernux.engine.path_utils import safe_path as _safe_path
from infernux.debug import Debug

if TYPE_CHECKING:
    from infernux.engine.play_mode import PlayModeManager

_PLAYER_MODE = os.environ.get("_INFERNUX_PLAYER_MODE")
_RUNTIME_ACCEPTANCE_TYPE = None
_APPLICATION_TYPE = None


def _runtime_acceptance_services():
    """Resolve opt-in acceptance services once per Python process."""
    global _RUNTIME_ACCEPTANCE_TYPE, _APPLICATION_TYPE
    if _RUNTIME_ACCEPTANCE_TYPE is None:
        from infernux.acceptance import RuntimeAcceptance
        _RUNTIME_ACCEPTANCE_TYPE = RuntimeAcceptance
    if _APPLICATION_TYPE is None:
        from infernux.application import Application
        _APPLICATION_TYPE = Application
    return _RUNTIME_ACCEPTANCE_TYPE, _APPLICATION_TYPE


class Engine(RuntimeWorldHost):
    def __init__(self, engine_log_level=LogLevel.Info, mode=RuntimeMode.Graphical):
        from infernux.engine.runtime_dispatch import bind_runtime_dispatch_owner

        bind_runtime_dispatch_owner()
        self._mode = RuntimeMode(mode)
        self._application_role = (
            "headless" if self._mode == RuntimeMode.Headless
            else "player" if _PLAYER_MODE
            else "editor"
        )
        self._engine = Infernux(_safe_path(lib_dir), self._mode)
        self._initialize_work_runtime(self._engine.frame_work)
        if not _PLAYER_MODE:
            from infernux.engine.model_import.toolchain import configure_database
            configure_database(self._engine.get_asset_database())
            # The asset layer publishes mutations to editor previews through
            # this observer instead of importing editor UI itself.
            from infernux.core.asset_editor_hooks import set_asset_editor_observer
            from infernux.engine.ui.asset_editor_observer import EditorAssetObserver
            set_asset_editor_observer(EditorAssetObserver())
        self.set_log_level(engine_log_level)
        self._gui_objects = {}
        self._play_mode_manager = None
        self._initial_game_warmup = None
        # Script-built materials can schedule cooked (fragment, vertex) GUIDs
        # before their renderers exist. Merely loading the manifest does no GPU work.
        self.player_shader_pairs: tuple[tuple[str, str], ...] = ()
        self._player_runtime = None
        self._requested_present_mode = None
        self._editor_present_mode_before_play = None
        # Editor and Player share one on-demand Python dispatch plan. Native
        # SceneManager consumes its revision/count summary and owns phase order;
        # Python retains arbitrary user callables and publishes a new immutable
        # snapshot only when component structure changes.
        self._initialize_world_runtime(self._application_role)
        self._render_pipeline = None  # prevents GC of pybind11 trampoline
        self._gizmos_collector = None  # lazy-init GizmosCollector
        # Standalone graphical hosts render the Scene target unless explicitly
        # hidden; EditorBootstrap gates this off until SceneViewPanel presents.
        self._scene_view_visible = self._mode == RuntimeMode.Graphical and not _PLAYER_MODE
        # Authoritative Scene View Gizmos switch. Keep this Python-side so it
        # gates user callbacks and geometry construction before any native or
        # GPU work is recorded.
        self._show_gizmos = True
        self._next_reload_poll_time = 0.0
        self._next_gizmo_collect_time = 0.0
        # Script candidates are prepared off-thread. Publish completed work at
        # editor UI cadence so hot reload does not feel like a build step.
        self._reload_poll_interval = 1.0 / 60.0
        self._gizmo_collect_interval_play = 0.0
        self._gizmo_collect_interval_edit = 1.0 / 60.0
        self._gizmos_uploaded = False
        self._resources_manager = None  # Set in init_renderer (editor only)
        self._screen_ui_submission = None
        # Headless is an editor-capable runtime without panels.  It owns the
        # same panel-independent authoring services used by the graphical
        # editor so automation can perform real project and scene mutations.
        self._headless_interaction_core = None
        self._headless_undo_manager = None
        self._headless_scene_file_manager = None
        self._before_exit_callback = None
        # The packaged Player entry point terminates the entire process
        # immediately after persistent writes and native cleanup complete.
        # The packaged Player's plugin threads and sockets are process-owned;
        # running per-plugin unload hooks on this path only serializes work the
        # operating system is about to reclaim. Editor/headless callers keep
        # the normal unload contract because their Python process survives.
        self._process_owned_exit = False

    def _set_application_role(self, runtime_kind: str):
        self._application_role = str(runtime_kind).strip().lower()
        from infernux.application import Application

        if Application._current_engine() is self:
            Application._bind_engine(self, self._application_role)

    @staticmethod
    def _parse_present_mode(value) -> int | None:
        if value is None:
            return None
        if isinstance(value, int):
            return value if 0 <= value <= 3 else None

        text = str(value).strip().lower()
        if not text:
            return None

        if text.isdigit():
            mode = int(text)
            return mode if 0 <= mode <= 3 else None

        aliases = {
            "immediate": 0,
            "mailbox": 1,
            "fifo": 2,
            "fifo_relaxed": 3,
            "vsync_off": 0,
            "off": 0,
            "vsync_on": 2,
            "on": 2,
        }
        return aliases.get(text)

    def _apply_startup_present_mode(self, default=None):
        raw = os.environ.get("INFERNUX_PRESENT_MODE")
        mode = default
        if raw is not None:
            mode = self._parse_present_mode(raw)
            if mode is None:
                raise ValueError(f"Invalid INFERNUX_PRESENT_MODE value: {raw!r}")
        if mode is not None:
            self.set_present_mode(mode)

    def _apply_startup_play_fps_cap(self):
        raw = os.environ.get("INFERNUX_PLAYER_FPS_CAP")
        if raw is None:
            return
        try:
            fps = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid INFERNUX_PLAYER_FPS_CAP value: {raw!r}") from exc
        if not math.isfinite(fps) or fps < 0.0:
            raise ValueError(f"Invalid INFERNUX_PLAYER_FPS_CAP value: {raw!r}")
        self._engine.set_play_fps_cap(fps)

    def init_renderer(self, width, height, project_path):
        if self._mode != RuntimeMode.Graphical:
            raise RuntimeError("init_renderer is unavailable in headless mode")
        self._initialize(project_path, width, height)

    def init_headless(self, project_path, *, gpu=False):
        """Start without a window; gpu=True prepares the shared Vulkan services now."""
        if self._mode != RuntimeMode.Headless:
            raise RuntimeError("init_headless requires RuntimeMode.Headless")
        self._initialize(project_path, gpu=gpu)

    def _initialize(self, project_path, width=None, height=None, *, gpu=False):
        """Join the native service owner before applying process-wide settings."""
        from infernux.application import Application
        from infernux.core.assets import AssetManager
        from infernux.resources import resources_path

        if Application._current_engine() is self:
            raise RuntimeError("Engine is already initialized")
        graphical = self._mode == RuntimeMode.Graphical
        player = graphical and bool(_PLAYER_MODE)
        try:
            arguments = (_safe_path(project_path), _safe_path(resources_path),
                         lambda: self._apply_project_settings(project_path))
            if graphical:
                self._engine.init_renderer(width, height, *arguments)
            else:
                self._engine.init_headless(*arguments, gpu=gpu)
            Application._bind_engine(self, self._application_role)
            set_project_root(project_path)

            if graphical:
                from infernux.engine.build_settings import load_build_settings, normalize_build_settings

                if player:
                    player_settings = normalize_build_settings(load_build_settings(project_path))
                    pacing = player_settings["frame_pacing"]
                    self._engine.set_play_fps_cap(pacing["max_fps"])
                    default_present_mode = 2 if pacing["vsync"] else 0
                else:
                    try:
                        settings = load_build_settings(project_path)
                    except FileNotFoundError:
                        settings = {}
                    editor_vsync = normalize_build_settings(settings, project_path=project_path)["editor_vsync"]
                    default_present_mode = 2 if editor_vsync else 0
                self._apply_startup_present_mode(default_present_mode)
                if player:
                    self.pump_events()
                self._apply_startup_play_fps_cap()
                from infernux.engine.runtime_screen_ui import RuntimeScreenUISubmission

                self._screen_ui_submission = RuntimeScreenUISubmission(self)
                self._engine.set_scene_view_visible(bool(self._scene_view_visible))
                if player:
                    self.pump_events()
                else:
                    from infernux.engine.resources_manager import ResourcesManager

                    self._resources_manager = ResourcesManager(
                        project_path=project_path, engine=self._engine)

            from infernux.host.commands import MainThreadCommandQueue

            command_queue = MainThreadCommandQueue.instance()
            command_queue.bind_owner_thread()
            AssetManager.initialize(self)
            if player:
                from infernux.engine.player_runtime import PlayerRuntimeSession

                command_queue.set_wake_callback(self._engine.request_full_speed_frame)
                self._player_runtime = PlayerRuntimeSession(
                    asset_database=self.get_asset_database(),
                    native_engine=self._engine,
                    scheduler=self._runtime_scheduler,
                    initial_world_count=player_settings['player_initial_world_count'],
                )
            else:
                from infernux.engine.play_mode import PlayModeManager

                self._play_mode_manager = PlayModeManager()
                self._play_mode_manager.set_asset_database(self.get_asset_database())
                self._play_mode_manager._native_engine = self._engine
                if graphical:
                    self._play_mode_manager.add_state_change_listener(self._preserve_editor_present_mode)
                command_queue.set_wake_callback(
                    self._engine.request_editor_wake if graphical else None)
                if not graphical:
                    self._initialize_headless_authoring(project_path)
            self._install_pre_scene_time_callback()
            if graphical:
                from infernux.renderstack import RenderStackPipeline

                self.set_render_pipeline(RenderStackPipeline())
                self._install_graphical_maintenance()
            self._cpu_range_accepting = True
        except BaseException:
            self.exit()
            raise

    def _request_full_speed_frame(self):
        if self._mode != RuntimeMode.Headless:
            self._engine.request_full_speed_frame()

    def _prepare_world_render_assets(self, identity):
        if self._engine.has_renderer:
            from infernux.engine.runtime_screen_ui import prepare_world_ui_assets

            self._engine._prepare_scene_render_assets(identity, wait_for_mesh_uploads=True)
            prepare_world_ui_assets(self, int(identity))

    def _initialize_headless_authoring(self, project_path) -> None:
        """Create the non-visual editor services required for authoring.

        Headless deliberately does not initialize windows, panels, fonts, or
        render-preview services.  The interaction core itself is UI-agnostic
        and is the canonical owner of project/scene commands in every editor
        host, including automation and remote clients.
        """
        from infernux.engine.hierarchy_creation_service import (
            HierarchyCreationService,
        )
        from infernux.engine.interaction import EditorInteractionCore
        from infernux.engine.interaction import DocumentKind
        from infernux.engine.scene_manager import SceneFileManager
        from infernux.engine.undo import UndoManager

        if EditorInteractionCore.instance() is not None:
            raise RuntimeError(
                "Headless authoring requires an isolated interaction session."
            )
        core = EditorInteractionCore()
        try:
            core.project_assets.configure(
                str(project_path),
                self.get_asset_database(),
            )
            undo = UndoManager(core.action_journal)
            scene_files = SceneFileManager()
            scene_files.set_asset_database(self.get_asset_database())
            scene_files.set_engine(self.get_native_engine())
            core.document_open.register(
                DocumentKind.SCENE,
                scene_files.open_document_locator,
                replace=True,
            )
            HierarchyCreationService.instance().configure(
                selection_service=core.selection,
                navigation_service=core.navigation,
            )
        except Exception:
            core.shutdown()
            raise
        self._headless_interaction_core = core
        self._headless_undo_manager = undo
        self._headless_scene_file_manager = scene_files

    def _install_pre_scene_time_callback(self):
        """Install timing and the shared Python lifecycle bridge.

        SceneManager owns the real fixed/update/late boundaries. The Python
        scheduler only captures one frame at the begin boundary and consumes
        it from those callbacks; it is not driven from a second per-frame
        Python traversal.
        """
        from infernux.lib import SceneManager, _Infernux
        from contextlib import contextmanager
        from infernux.host.commands import MainThreadCommandQueue
        if not _PLAYER_MODE:
            from infernux.core.assets import AssetManager
            from infernux.engine.undo import UndoManager
        from infernux.runtime_services import _external_update_snapshot, _dispatch_updates

        engine_ref = weakref.ref(self)

        @contextmanager
        def _command_batch():
            engine = engine_ref()
            work = engine._frame_work
            work.begin_scope()
            try:
                with _Infernux._RuntimeWorldScope(SceneManager.instance()._authoring_runtime_world_id):
                    with engine._authoring_scheduler.change_journal.transaction():
                        yield
            finally:
                work.end_scope()

        def _pre_scene_tick(delta_time):
            engine = engine_ref()
            if engine is not None:
                engine._retire_result_consumers()
                # Reload, queued scene work, and deserialization share the
                # owner-thread safe point. Typed changes merge here and become
                # visible when SceneManager begins the runtime frame.
                with _Infernux._RuntimeWorldScope(SceneManager.instance()._authoring_runtime_world_id):
                    with engine._authoring_scheduler.change_journal.transaction():
                        if not _PLAYER_MODE:
                            # Edit may have resumed after the last frame's model
                            # publication. Apply it before queued authoring can
                            # instantiate another root from that same revision.
                            AssetManager.flush_model_instance_sync()
                            # MCP authoring can retire script dispatch entries.
                            # Drain before begin_native_frame, never from pre-GUI
                            # while that frame still owns the old dispatch epoch.
                            # The shared queue drains below for both host roles.
                            # History may restore a scene and publish script types.
                            # UI callbacks only enqueue replay; never restore that
                            # graph while a native frame owns the dispatch epoch.
                            undo = UndoManager.instance()
                            if undo is not None:
                                undo.process_pending_replay()
                        if engine._mode == RuntimeMode.Headless:
                            engine._tick_headless_maintenance()
                work = engine._frame_work
                MainThreadCommandQueue.instance().drain(
                    max_commands=None, batch_scope=_command_batch,
                    can_continue=lambda: work.active and work.accepting and work.remaining(background=True) > 0)
                session = engine._runtime_world_session
                if session is not None:
                    session.pump()
                engine.tick_play_mode(float(delta_time))
                # The native frame owner drives registered sources after this
                # authoring point, before runtime phase preparation below.
                host = getattr(engine, "_infernux_compute_host", None)
                if engine._cpu_range_tasks or host is not None:
                    engine._frame_work.begin_scope()
                    try:
                        engine._prepare_work_sources()
                    finally:
                        engine._frame_work.end_scope()
                engine._clock_callbacks = _external_update_snapshot(engine)
                engine._clock_delta = float(delta_time)
                if engine._clock_callbacks['service_update']:
                    _dispatch_updates(engine._clock_callbacks['service_update'], delta_time, delta_time,
                                      gameplay_phase=False)

        def _prepare_runtime_frame():
            engine = engine_ref()
            if engine is None:
                return
            if not _PLAYER_MODE:
                try:
                    from infernux.engine.interaction.post_gui_queue import PostGuiMutationQueue

                    if PostGuiMutationQueue.instance().drain() > 0:
                        engine._request_full_speed_frame()
                except ImportError:
                    pass
                AssetManager.flush_model_instance_sync()
            if engine._prepare_runtime_world_schedulers():
                # A paused Step is intentionally executed outside the
                # authoring transaction above.  This is the single owner
                # safe point where the runtime journal may be consumed.
                play_mode_manager = getattr(engine, "_play_mode_manager", None)
                if not _PLAYER_MODE and play_mode_manager is not None:
                    play_mode_manager.process_pending_step()

        def _observe_paused_step():
            manager = getattr(engine_ref(), "_play_mode_manager", None)
            return manager is not None and manager._observe_pending_step()

        self._engine._set_runtime_frame_callbacks(_pre_scene_tick, _prepare_runtime_frame,
                                                  None if _PLAYER_MODE else _observe_paused_step)

        self._install_runtime_world_callbacks()

    def _runtime_is_closing(self):
        return self._engine.exit_requested

    def _retire_world_presentation(self, identity):
        if self._screen_ui_submission is not None:
            self._screen_ui_submission.retire_world(identity)
        from infernux.engine.runtime_input_state import discard_world_pointer_state

        for view in tuple(vars(self).get("_runtime_input_views", ())):
            discard_world_pointer_state(view, identity)
        pending = vars(self).get("_runtime_input_cancellations")
        if pending:
            for _view, worlds in pending:
                worlds.discard(identity)
            pending[:] = [entry for entry in pending if entry[1]]

    @property
    def _needs_runtime_input_callback(self) -> bool:
        from infernux.lib import RuntimeMode
        if getattr(self, "_mode", None) != RuntimeMode.Headless:
            return True
        return bool(vars(self).get("_runtime_input_views") or vars(self).get("_runtime_input_cancellations"))

    def _track_runtime_input_view(self, view):
        self.__dict__.setdefault("_runtime_input_views", weakref.WeakSet()).add(view)
        dispatcher = getattr(self, "_runtime_input_dispatcher", None)
        sm = getattr(self, "_runtime_scene_manager", None)
        if dispatcher is not None and sm is not None:
            sm.set_runtime_input_callback(dispatcher)

    def _defer_runtime_input_cancel(self, view):
        """Retain only an engine view-close event until each affected World runs."""
        worlds = set(getattr(view, "_world_pointer_states", ()))
        if not worlds:
            return
        pending = self.__dict__.setdefault("_runtime_input_cancellations", [])
        for existing_view, identities in pending:
            if existing_view is view:
                identities.update(worlds)
                return
        pending.append((view, worlds))

    def _dispatch_runtime_input(self):
        """Called once by native WorldFrame.Input with its owner/sample active."""
        pending = self.__dict__.get("_runtime_input_cancellations")
        if pending:
            from infernux.lib import InputManager
            world = int(InputManager.instance()._read_world_id)
            for old_view, worlds in tuple(pending):
                if world in worlds:
                    worlds.remove(world)  # Settle before author callbacks; failures cannot replay it.
                    old_view.cancel_runtime_input()
            pending[:] = [entry for entry in pending if entry[1]]
        if _PLAYER_MODE:
            reference = getattr(self, "_runtime_input_view", None)
            view = reference() if reference is not None else None
        else:
            from infernux.engine.ui.window_manager import WindowManager
            manager = WindowManager.instance()
            view = manager.get_window_instance("game_view") if manager is not None else None
        if view is not None:
            view.process_runtime_input()

    def _on_render_extraction(self):
        scene_manager = self._runtime_scene_manager
        # Gizmos describe the exact world which is about to render.  This
        # barrier is after FixedUpdate/physics/Update/LateUpdate and after
        # their compute submissions, but before render-list extraction.
        if (
            getattr(self, "_scene_view_visible", False)
            and getattr(self, "_show_gizmos", True)
        ):
            now = self._runtime_scene_manager.get_realtime_since_startup()
            is_playing = bool(scene_manager and scene_manager.is_playing())
            interval = (
                self._gizmo_collect_interval_play
                if is_playing
                else self._gizmo_collect_interval_edit
            )
            if interval <= 0.0 or now >= self._next_gizmo_collect_time:
                self._tick_gizmos()
                self._next_gizmo_collect_time = now + interval
        else:
            self._clear_uploaded_gizmos()

    @staticmethod
    def _apply_project_settings(project_path):
        from infernux.physics import settings as physics_settings
        from infernux.engine.platform_player_bootstrap import project_file_exists

        settings = physics_settings.load(project_path)
        physics_settings.apply(settings)

        tag_layer_path = os.path.join(project_path, "ProjectSettings", "TagLayerSettings.json")
        from infernux.lib import TagLayerManager

        tag_layers = TagLayerManager.instance()
        if project_file_exists(tag_layer_path):
            if not tag_layers.load_from_file(tag_layer_path):
                raise RuntimeError(f"Invalid tag/layer settings document: {tag_layer_path}")
        elif not tag_layers.deserialize(TagLayerManager.serialize_defaults()):
            raise RuntimeError("The runtime rejected its tag/layer defaults")
    
    def run(self):
        from infernux.engine.runtime_dispatch import assert_runtime_owner_thread

        assert_runtime_owner_thread()
        if self._mode == RuntimeMode.Headless:
            self._run_native_loop()
            return

        if self._resources_manager and not self._resources_manager.is_running():
            self._resources_manager.start()

        self._run_native_loop()

    def _install_graphical_maintenance(self):
        # Run deferred scene updates before ImGui panels read the scene.
        # This lets play-mode Stop destroy and restore objects before the panels
        # access their wrappers.
        # The native DrawFrame boundary reports exceptions from this callback.
        def _pre_gui_tick():
            if not _PLAYER_MODE:
                from infernux.engine.deferred_task import DeferredTaskRunner
                from infernux.engine.ui.window_manager import WindowManager

                DeferredTaskRunner.instance().tick()
                manager = WindowManager.instance()
                if manager is not None:
                    manager.process_pending_actions()
                    manager.sync_native_gui_focus()
                    # Focus/Stop/editor maintenance stays live. World pointer
                    # callbacks run from _dispatch_runtime_input below.
        self._engine.set_pre_gui_callback(_pre_gui_tick)

        # Install the frame-owner callback: after GPU submission when rendered,
        # or at the same safe point when presentation is skipped or rebuilt.
        # poll_deferred_load (heavy scene loading) is moved here so it executes
        # between frames, sandwiched by SDL_PumpEvents() in C++.  This prevents
        # Windows from flagging the application as "Not Responding" during long
        # scene loads that previously ran inside BuildFrame().
        if not _PLAYER_MODE:
            from infernux.engine.interaction import DocumentRegistry as _DocumentRegistry
            from infernux.engine.interaction import EditorInteractionCore

        from infernux.engine.runtime_event_queue import drain as _drain_runtime_events
        from infernux.core.assets import AssetManager as _AssetManager

        # Same policy as _pre_gui_tick: failures propagate to the C++
        # DrawFrame boundary instead of being swallowed step by step.
        def _post_draw_tick():
            pmm = getattr(self, "_play_mode_manager", None)
            playing = pmm is not None and pmm.is_playing
            # UI pointer callbacks may replace scenes or destroy renderables.
            # Drain them only after native GUI drawing and present have
            # released the current renderable traversal.
            _drain_runtime_events()
            if not _PLAYER_MODE:
                core = EditorInteractionCore.instance()
                if core is not None:
                    core.modals.advance_presented_work()
            _AssetManager.flush_pending_gpu_texture_reloads()
            if not _PLAYER_MODE and not playing:
                # Asset persistence is an editor service, not a panel
                # rendering side effect.  Play has no authoring writes, so the
                # per-frame persistence/deferred-load polls are pure overhead.
                _AssetManager.flush_scheduled_saves()
            if not _PLAYER_MODE:
                # Authoring documents have independent lifetimes from the
                # simulated World. Keep saves and close confirmations moving
                # while Play is running, including writes accepted before Play.
                _AssetManager.poll_pending_asset_writes()
                _DocumentRegistry.instance().process_pending_saves()
                _DocumentRegistry.instance().process_deferred_saves()

            if not _PLAYER_MODE and not playing:
                from infernux.engine.scene_manager import SceneFileManager
                sfm = SceneFileManager.instance()
                if sfm is not None:
                    sfm.poll_deferred_load()
            if self._initial_game_warmup is not None:
                if next(self._initial_game_warmup, None) is None:
                    self._initial_game_warmup = None
        self._engine.set_post_draw_callback(_post_draw_tick)

    def _run_native_loop(self):
        import signal
        import threading

        interrupted = False

        def interrupt_loop(_signum, _frame):
            nonlocal interrupted
            interrupted = True
            self._engine.exit()

        # Raising inside a Python render callback is handled as a script error
        # by the native callback boundary. Request loop termination instead,
        # and propagate the interrupt only after the current frame completes.
        # Embedded hosts can own SIGINT in native code (getsignal returns None).
        # Python cannot restore that handler, so leave it with the host.
        previous_sigint = signal.getsignal(signal.SIGINT)
        owns_signals = (
            previous_sigint is not None
            and threading.current_thread() is threading.main_thread()
        )
        if owns_signals:
            signal.signal(signal.SIGINT, interrupt_loop)
        gc_was_enabled = gc.isenabled()
        previous_threshold = gc.get_threshold()
        if gc_was_enabled:
            # Startup includes the first editable Scene. Its cycles must
            # remain collectible when another Scene replaces it.
            gc.set_threshold(50_000, 20, 20)
        try:
            self._engine.run()
            if interrupted:
                raise KeyboardInterrupt()
        finally:
            if owns_signals:
                signal.signal(signal.SIGINT, previous_sigint)
            gc.set_threshold(*previous_threshold)
            (gc.enable if gc_was_enabled else gc.disable)()
            # Includes KeyboardInterrupt and native loop failures, not just
            # the SDL window-close path. Cleanup must run before Python joins
            # the non-daemon resource observer during interpreter shutdown.
            self.exit()

    def tick(self, delta_time: float):
        # Both Run and manual Tick enter the same native frame callbacks.
        # Headless maintenance belongs to the pre-scene safe point; graphical
        # maintenance remains in the pre-GUI/post-draw callbacks. Never drain
        # either set here, which would advance a task twice per manual frame.
        self._engine.tick(float(delta_time))

    def _tick_headless_maintenance(self) -> None:
        from infernux.engine.deferred_task import DeferredTaskRunner
        DeferredTaskRunner.instance().tick()

        # Headless has no post-present phase, so advance the same scene
        # document work that the graphical editor drains between frames here.
        # This keeps scene.new/open/save semantics host-independent for MCP and
        # other automation clients without introducing a second persistence
        # path.
        if self._headless_scene_file_manager is not None:
            self._headless_scene_file_manager.poll_deferred_load()

        from infernux.core.assets import AssetManager
        AssetManager.flush_scheduled_saves()
        AssetManager.poll_pending_asset_writes()
        from infernux.engine.interaction import DocumentRegistry
        DocumentRegistry.instance().process_deferred_saves()
        DocumentRegistry.instance().process_pending_saves()

    def request_exit(self):
        """Request a safe close, preserving graphical Editor confirmations."""
        if self._mode == RuntimeMode.Graphical and self._application_role == "editor":
            from infernux.engine.runtime_dispatch import assert_runtime_owner_thread
            from infernux.engine.scene_manager import SceneFileManager

            assert_runtime_owner_thread()
            manager = SceneFileManager.instance()
            if manager is not None:
                # Keep the unsaved-changes confirmation in effect if this fails.
                manager.request_close()
                return
        if self._engine:
            self._engine.exit()
    
    def tick_play_mode(self, delta_time: float):
        """Prepare Python services; the native scene driver owns game time."""
        current_time = self._runtime_scene_manager.get_realtime_since_startup()

        pmm = self._play_mode_manager
        player_runtime = self._player_runtime
        is_playing = (
            player_runtime.is_playing
            if player_runtime is not None
            else pmm is not None and pmm.is_playing
        )

        # Settle completed DocumentStore tickets and scheduled Edit-mode saves
        # before polling the watcher so delayed self-write notifications
        # observe the current durable file state and self-write history.
        if not _PLAYER_MODE:
            asset_mgr = getattr(self, "_cached_asset_manager_cls", None)
            doc_reg_cls = getattr(self, "_cached_doc_registry_cls", None)
            if asset_mgr is None or doc_reg_cls is None:
                from infernux.core.assets import AssetManager as asset_mgr
                from infernux.engine.interaction import DocumentRegistry as doc_reg_cls

                self._cached_asset_manager_cls = asset_mgr
                self._cached_doc_registry_cls = doc_reg_cls

            if not is_playing and (pmm is None or pmm.is_edit_mode):
                self._flush_pending_material_saves()
                asset_mgr.flush_scheduled_saves()
            asset_mgr.poll_pending_asset_writes()
            doc_reg = doc_reg_cls.instance()
            doc_reg.process_pending_saves()
            doc_reg.process_deferred_saves()

        # Process pending script reloads on the main thread, but throttle polling.
        rm = self._resources_manager
        if rm and current_time >= self._next_reload_poll_time and not (pmm and pmm.is_restoring):
            world_scope_cls = getattr(self, "_cached_runtime_world_scope_cls", None)
            if world_scope_cls is None:
                from infernux.lib import _Infernux
                world_scope_cls = _Infernux._RuntimeWorldScope
                self._cached_runtime_world_scope_cls = world_scope_cls
            with world_scope_cls(self._runtime_scene_manager._authoring_runtime_world_id):
                rm.process_pending_reloads(_skip_persistence_poll=not _PLAYER_MODE)
            if pmm is not None and (pmm.is_paused or pmm.is_edit_mode):
                from infernux.components.particle_system import ParticleSystem

                ParticleSystem._refresh_idle_gpu_publications()
            self._next_reload_poll_time = current_time + self._reload_poll_interval

        # Scene transactions precede native frame admission. Headless
        # callers use the same native clock without a Python timing hook.
        if player_runtime is not None:
            player_runtime.prepare_frame()
            is_playing = player_runtime.is_playing
        elif is_playing:
            pmm.prepare_frame()

        # Completed sessions are no longer active but still have an exit status to consume.
        if is_playing:
            self._tick_runtime_acceptance(delta_time)
        else:
            acceptance_cls, _ = _runtime_acceptance_services()
            if acceptance_cls.is_active():
                acceptance_cls.reset()

        return delta_time

    @staticmethod
    def _tick_runtime_acceptance(delta_time: float) -> None:
        """Advance the opt-in Editor/Player acceptance control plane."""
        RuntimeAcceptance, Application = _runtime_acceptance_services()

        if RuntimeAcceptance.is_active():
            try:
                RuntimeAcceptance.tick(delta_time)
            except Exception as exc:
                Debug.log_error(
                    f"[RuntimeAcceptance] runner failed: {type(exc).__name__}: {exc}"
                )
                try:
                    RuntimeAcceptance.fail_current(
                        f"{type(exc).__name__}: {exc}",
                        {"phase": "engine_tick"},
                    )
                except Exception as nested:
                    Debug.log_suppressed(
                        "Engine._tick_runtime_acceptance.fail_current", nested
                    )
                    return
        status = RuntimeAcceptance._consume_completion()
        if not status:
            return
        if Application.is_player():
            Application.quit(0 if status.get("status") == "passed" else 1)

    def _tick_gizmos(self):
        """Collect component gizmos and upload to C++ each frame."""
        if self._gizmos_collector is None:
            from infernux.gizmos.collector import GizmosCollector
            self._gizmos_collector = GizmosCollector()
        from infernux.compute import _record_commands
        with _record_commands():
            self._gizmos_collector.collect_and_upload(self)
        self._gizmos_uploaded = True

    def _flush_pending_material_saves(self):
        """Flush throttled mutable rendering-asset saves."""
        from infernux.core.material import Material

        Material.flush_all_pending()
        # Headless maintenance already flushes the scheduled effect writes.
        if self._mode == RuntimeMode.Graphical:
            from infernux.renderstack.render_effect import RenderEffect

            RenderEffect.flush_all_pending()

    def _clear_uploaded_gizmos(self):
        """Clear uploaded gizmo buffers once when Scene View is hidden."""
        if not getattr(self, "_gizmos_uploaded", False):
            return
        native = self.get_native_engine()
        if not native:
            self._gizmos_uploaded = False
            return
        collector = getattr(self, "_gizmos_collector", None)
        if collector is not None:
            collector.retire_uploaded(native)
        else:
            native.clear_component_gizmos()
        self._gizmos_uploaded = False

    def set_scene_view_visible(self, visible: bool):
        """Called by SceneView panel to gate expensive gizmo updates and skip scene rendering."""
        visible = bool(visible)
        if self._scene_view_visible == visible:
            return
        # Gate C++ scene graph execution
        if self._engine is not None:
            self._engine.set_scene_view_visible(visible)
        self._scene_view_visible = visible
        if visible:
            self._next_gizmo_collect_time = 0.0
        else:
            self._clear_uploaded_gizmos()

    def set_show_gizmos(self, show: bool):
        """Enable or disable all component Gizmos in the Scene View.

        Disabling is a collection gate, not only a render mask: Python Gizmo
        callbacks, resident compute expansion, packing, and GPU uploads all
        stop immediately. Editor transform tools remain available because
        they are a separate native interaction pass.
        """
        show = bool(show)
        if self._show_gizmos == show:
            return
        self._show_gizmos = show
        if show:
            self._next_gizmo_collect_time = 0.0
        else:
            self._clear_uploaded_gizmos()

    def is_show_gizmos(self) -> bool:
        """Return whether component-authored Scene View Gizmos are enabled."""
        return bool(self._show_gizmos)

    def get_gizmo_collection_observation(self) -> dict:
        """Return the last CPU collection/upload marker for acceptance tooling.

        GPU pass timing intentionally is not inferred here; renderer profiling
        remains the authority for draw execution and waits.
        """
        collector = getattr(self, "_gizmos_collector", None)
        observation = getattr(collector, "last_observation", None)
        payload = {
            "enabled": bool(getattr(self, "_show_gizmos", True)),
            "scene_view_visible": bool(
                getattr(self, "_scene_view_visible", False)
            ),
            "uploaded": bool(getattr(self, "_gizmos_uploaded", False)),
        }
        if observation is None:
            return payload
        for name in observation.__dataclass_fields__:
            payload[name] = getattr(observation, name)
        return payload
    
    def get_play_mode_manager(self) -> "PlayModeManager":
        """Get the play mode manager for controlling play/pause/stop."""
        return self._play_mode_manager

    def get_player_runtime(self):
        """Get the standalone Player runtime session, if active."""
        return self._player_runtime

    def set_before_exit_callback(self, callback):
        """Register a callback invoked right before native engine cleanup."""
        self._before_exit_callback = callback

    def _set_process_owned_exit(self) -> None:
        """Mark this engine as the final owner of its Python process."""
        self._process_owned_exit = True

    def _shutdown_plugins_for_exit(self) -> None:
        """Unload this engine's plugins when the surrounding process survives."""
        if self._process_owned_exit:
            return
        from infernux.plugins import PluginManager

        plugin_manager = PluginManager.instance()
        # A temporary headless asset-cook host does not own the caller's
        # exporter registry or plugin modules.
        if plugin_manager is not None and plugin_manager.engine is self:
            plugin_manager.shutdown()
    
    def exit(self):
        """Stop play mode and drain pending resource events before native teardown.

        Native teardown waits for GPU work and releases engine resources.
        """
        if self._engine is None:
            return

        from infernux.application import Application
        from infernux.engine.runtime_dispatch import assert_runtime_owner_thread

        assert_runtime_owner_thread()
        if Application._current_engine() is not self:
            # Construction or a rejected native claim never acquired Python
            # services. Do not close another host's plugins, queue or assets.
            self._runtime_scheduler.clear()
            self._engine.cleanup()
            self._engine = None
            return

        self._engine._require_cleanup_boundary()

        # Release the loopback automation transport before native services are
        # torn down; queued requests then fail as engine.closed instead of
        # observing a half-destroyed world.
        import sys as _sys

        automation = _sys.modules.get("infernux.host.bridge")
        if automation is not None:
            try:
                automation.stop()
            except Exception as exc:
                Debug.log_error(f"Automation stopped with cleanup errors: {exc}")

        # Dirty-panel decisions are completed by SceneFileManager's non-blocking
        # Editor modal before native close is confirmed. This call is now only a
        # teardown audit and must never open a platform dialog.
        if (
            not _PLAYER_MODE
            and self._mode == RuntimeMode.Graphical
            and not self._confirm_dirty_panels_before_exit()
        ):
            return

        if self._initial_game_warmup is not None:
            warmup, self._initial_game_warmup = self._initial_game_warmup, None
            warmup.close()

        if not _PLAYER_MODE:
            from infernux.engine.scene_manager import SceneFileManager
            files = SceneFileManager.instance()
            if files is not None:
                files._scene_program_preparation.cancel_all()
                if files._scene_shader_hints is not None:
                    files._scene_shader_hints.close()

        if not _PLAYER_MODE:
            from infernux.engine.ui.plugin_install_progress import PluginInstallProgressService

            progress = PluginInstallProgressService._instance
            if progress is not None:
                progress.shutdown(engine=self)

        if callable(self._before_exit_callback):
            try:
                self._before_exit_callback()
            except Exception as exc:
                Debug.log_suppressed("Engine.exit.before_exit_callback", exc)

        self._shutdown_work_runtime()

        # 0. If still in play mode, tear down Python components before C++
        #    objects are destroyed.  Without this, the C++ renderer
        #    destruction can trigger PyComponentProxy::OnDestroy callbacks
        #    on already-invalid Python state, and physics/audio may block.
        if _PLAYER_MODE:
            if self._player_runtime is not None:
                self._player_runtime.shutdown()
        else:
            self._shutdown_play_mode()

        try:
            from infernux.host import MainThreadCommandQueue

            MainThreadCommandQueue.instance().release_owner("Engine is exiting.")
        except Exception as exc:
            Debug.log_suppressed("Engine.exit.MainThreadCommandQueue", exc)

        # Pending script imports still need the plugins' live modules.
        if self._resources_manager:
            from infernux.core.assets import AssetManager

            AssetManager.flush_all_asset_writes()
            self._resources_manager.cleanup()

        from infernux.lib import SceneManager
        SceneManager.instance()._collect_retired_runtime_worlds()
        self._shutdown_plugins_for_exit()

        self._graph_event_signals = None

        if not _PLAYER_MODE:
            try:
                from infernux.core.assets import AssetManager
                AssetManager.flush_all_asset_writes()
                from infernux.engine.interaction import DocumentRegistry
                DocumentRegistry.instance().process_pending_saves()
            except Exception as exc:
                Debug.log_error(f"Failed to flush pending asset writes during shutdown: {exc}")

        # Plugins are already stopped and pending writes are committed.  The
        # remaining headless authoring singletons must be released before the
        # native scene and AssetDatabase they reference are destroyed.
        headless_interaction_core = getattr(self, "_headless_interaction_core", None)
        if headless_interaction_core is not None:
            try:
                from infernux.engine.hierarchy_creation_service import (
                    HierarchyCreationService,
                )

                HierarchyCreationService.instance().configure(
                    selection_service=None,
                    navigation_service=None,
                )
                headless_interaction_core.shutdown()
            except Exception as exc:
                Debug.log_suppressed("Engine.exit.HeadlessInteractionCore", exc)
            finally:
                self._headless_interaction_core = None
        headless_scene_file_manager = getattr(self, "_headless_scene_file_manager", None)
        if headless_scene_file_manager is not None:
            try:
                from infernux.engine.scene_manager import SceneFileManager

                if SceneFileManager.instance() is headless_scene_file_manager:
                    SceneFileManager._instance = None
            except Exception as exc:
                Debug.log_suppressed("Engine.exit.HeadlessSceneFileManager", exc)
            finally:
                self._headless_scene_file_manager = None
        headless_undo_manager = getattr(self, "_headless_undo_manager", None)
        if headless_undo_manager is not None:
            try:
                headless_undo_manager.shutdown()
            except Exception as exc:
                Debug.log_suppressed("Engine.exit.HeadlessUndoManager", exc)
            finally:
                self._headless_undo_manager = None

        # The final author-World retirement callback releases Python asset
        # bindings after every Scene callback and before native loader teardown.

        # 2. C++ Cleanup — destroys renderer, Vulkan device, etc.
        if self._engine:
            from infernux.compute import _release_engine_resources

            _release_engine_resources()
            self._engine.cleanup()
        if self._runtime_scene_manager is not None:
            self._authoring_scheduler.unbind_native_bridge()
            self._runtime_scene_manager = None
        self._authoring_scheduler.clear()
        if self._player_runtime is not None:
            self._player_runtime.release_content()
        
        # Clear all references
        self._gui_objects.clear()
        self._engine = None
        self._resources_manager = None
        from infernux.application import Application
        Application._unbind_engine(self)

    def _shutdown_play_mode(self):
        """Immediately tear down play-mode components for a clean shutdown.

        Unlike ``exit_play_mode()`` (which uses deferred tasks to restore the
        saved scene across several frames), this performs only the minimal
        cleanup needed so that the subsequent C++ ``Cleanup()`` does not
        encounter live Python component state.
        """
        if _PLAYER_MODE:
            return
        from infernux.engine.play_mode import PlayModeState

        pmm = self._play_mode_manager
        if not pmm or pmm.state == PlayModeState.EDIT:
            return

        # 1. Stop the C++ simulation loop (no more Update/FixedUpdate calls)
        try:
            from infernux.lib import SceneManager as _NativeSceneMgr
            sm = _NativeSceneMgr.instance()
            if sm:
                if pmm.state in (PlayModeState.PLAYING, PlayModeState.PAUSED):
                    from infernux.components._component_lifecycle import dispatch_application_lifecycle
                    dispatch_application_lifecycle(
                        "on_application_quit",
                        world_ids=sm._runtime_world_ids,
                    )
                sm.stop()
        except Exception as exc:
            Debug.log_suppressed("Engine._shutdown_play_mode.SceneManager.stop", exc)

        # Native scene retirement dispatches OnDisable/OnDestroy under each real
        # owner. Its Python companion outlives pending shared-service receipts.
        if pmm._runtime_world_session is not None:
            pmm._runtime_world_session.close()
            pmm._runtime_world_session = None

        # 3. Flip state to EDIT so nothing else treats us as playing
        pmm._state = PlayModeState.EDIT
        from infernux.core.assets import AssetManager


    def _confirm_dirty_panels_before_exit(self) -> bool:
        """Audit dirty state after native close confirmation without prompting."""
        try:
            from infernux.engine.interaction import DocumentRegistry

            documents = list(DocumentRegistry.instance().dirty_documents())
            if documents:
                titles = ", ".join(document.title for document in documents)
                Debug.log_warning(
                    "Engine teardown reached with dirty documents after "
                    f"close confirmation: {titles}"
                )
            return True
        except Exception as exc:
            Debug.log_suppressed("Engine._confirm_dirty_panels_before_exit", exc)
            return True

    def set_gui_fonts(self, ui_font_path, ui_cjk_font_path, mono_font_path, font_size=18):
        """Install ``ui`` (ui face + merged CJK face) as the default font and ``mono`` for numbers/code."""
        self._engine.set_gui_fonts(
            _safe_path(ui_font_path),
            _safe_path(ui_cjk_font_path),
            _safe_path(mono_font_path),
            font_size,
        )

    def set_gui_player_mode(self, enabled: bool):
        """Skip DockSpace/layout overhead in standalone player builds."""
        self._engine.set_gui_player_mode(bool(enabled))

    def get_display_scale(self) -> float:
        """Return authored Editor UI units to SDL window units.

        This is the OS window display scale divided by pixel density. The
        renderer separately converts window units to framebuffer pixels.
        """
        return self._engine.get_display_scale()

    def set_log_level(self, engine_log_level):
        self._engine.set_log_level(engine_log_level)

    def register_gui(
        self, name: str, gui_object: InxGUIRenderable, *, priority: int = 0
    ):
        if self._is_editor_panel_renderable(gui_object):
            raise RuntimeError(
                "editor panels must be registered through WindowManager so "
                "their interaction descriptor, document, focus, and close "
                "lifecycle are bound atomically"
            )
        self._register_gui_unchecked(name, gui_object, priority=priority)

    def _register_editor_panel_gui(
        self, name: str, gui_object: InxGUIRenderable, *, priority: int = 0
    ):
        if not self._is_editor_panel_renderable(gui_object):
            raise TypeError("panel host registration requires an EditorPanel")
        self._register_gui_unchecked(name, gui_object, priority=priority)

    @staticmethod
    def _is_editor_panel_renderable(gui_object) -> bool:
        native_panel = getattr(lib, "EditorPanel", None)
        if native_panel is not None and isinstance(gui_object, native_panel):
            return True
        # A Python panel already loaded its defining module when it was created.
        module = sys.modules.get("infernux.engine.ui.editor_panel")
        panel = getattr(module, "EditorPanel", None)
        return panel is not None and isinstance(gui_object, panel)

    def _register_gui_unchecked(
        self, name: str, gui_object: InxGUIRenderable, *, priority: int = 0
    ):
        identifier = str(name or "").strip()
        if not identifier:
            raise ValueError("GUI renderable name cannot be empty")
        if identifier in self._gui_objects:
            raise RuntimeError(
                f"GUI renderable is already registered: {identifier}"
            )
        self._engine.register_gui_renderable(identifier, gui_object, int(priority))
        self._gui_objects[identifier] = gui_object

    def unregister_gui(self, name: str):
        self._engine.unregister_gui_renderable(name)
        self._gui_objects.pop(name, None)

    def select_docked_window(
        self, window_id: str, allow_during_modal: bool = False
    ):
        self._engine.select_docked_window(window_id, bool(allow_during_modal))

    def reset_imgui_layout(self):
        """Clear ImGui docking layout (in-memory + on disk)."""
        self._engine.reset_imgui_layout()
    
    def prepare_startup_refresh(self, on_progress=None) -> None:
        """Finish the startup resource refresh before the window is shown.

        The editor file watcher used to start inside ``run()``, after
        ``show()``. That left a long script-refresh barrier on the first
        frames. The Player has no watcher; this is then a no-op.
        """
        manager = self._resources_manager
        if manager is None:
            return
        manager.prepare_startup(on_progress=on_progress)

    def pump_events(self) -> bool:
        """Keep the OS queue alive while startup or a long load is blocking."""
        if not self._engine:
            return True
        result = self._engine.pump_events()
        return True if result is None else bool(result)

    def show(self):
        self._engine.show()

    def hide(self):
        self._engine.hide()

    def is_window_minimized(self) -> bool:
        """Return whether native presentation is suspended by window state."""
        return bool(self._engine and self._engine.is_window_minimized())

    def set_window_icon(self, icon_path):
        """Set the editor window icon from a PNG file."""
        self._engine.set_window_icon(_safe_path(icon_path))

    def set_fullscreen(self, fullscreen: bool):
        """Set the window to fullscreen or windowed mode."""
        if self._engine:
            self._engine.set_fullscreen(fullscreen)

    def set_window_title(self, title: str):
        """Set the window title bar text."""
        if self._engine:
            self._engine.set_window_title(title)

    def set_maximized(self, maximized: bool):
        """Maximize or restore the window."""
        if self._engine:
            self._engine.set_maximized(maximized)

    def set_resizable(self, resizable: bool):
        """Enable or disable window resizing."""
        if self._engine:
            self._engine.set_resizable(resizable)

    def set_present_mode(self, mode: int):
        """Set swapchain present mode: 0=IMMEDIATE, 1=MAILBOX, 2=FIFO, 3=FIFO_RELAXED."""
        if self._engine:
            self._requested_present_mode = int(mode)
            self._engine.set_present_mode(self._requested_present_mode)

    def _set_editor_vsync(self, enabled: bool) -> None:
        mode = 2 if enabled else 0
        self.set_present_mode(mode)
        if self._editor_present_mode_before_play is not None:
            self._editor_present_mode_before_play = (mode, int(enabled))

    def _preserve_editor_present_mode(self, event):
        from infernux.engine.play_mode import PlayModeState

        if event.new_state is PlayModeState.ENTERING:
            mode = self._requested_present_mode
            self._editor_present_mode_before_play = (
                self.get_present_mode() if mode is None else mode, self._engine.get_v_sync_count(),
            )
        elif event.new_state is PlayModeState.EDIT and self._editor_present_mode_before_play is not None:
            mode, count = self._editor_present_mode_before_play
            self.set_present_mode(mode)
            self._engine.set_v_sync_count(count)
            self._editor_present_mode_before_play = None

    def get_present_mode(self) -> int:
        """Get current swapchain present mode: 0=IMMEDIATE, 1=MAILBOX, 2=FIFO, 3=FIFO_RELAXED."""
        if self._engine:
            return int(self._engine.get_present_mode())
        return 1
    
    def get_native_engine(self):
        """Get the underlying native Infernux instance for direct API access."""
        return self._engine
    
    def get_resource_preview_manager(self):
        """Get the resource preview manager for file previews in Inspector."""
        if self._engine:
            return self._engine.get_resource_preview_manager()
        return None

    def get_asset_database(self):
        """Get the asset database instance for project asset operations."""
        if self._engine:
            return self._engine.get_asset_database()
        return None

    # ========================================================================
    # Editor Camera — property-based access (EditorCamera object)
    # ========================================================================

    @property
    def editor_camera(self):
        """Get the editor camera controller (EditorCamera object with
        properties: position, rotation, fov, near_clip, far_clip,
        focus_point, focus_distance; methods: reset(), focus_on(),
        restore_state(), world_to_screen_point())."""
        if self._engine:
            return self._engine.editor_camera
        return None

    def process_scene_view_input(self, delta_time: float, right_mouse_down: bool, middle_mouse_down: bool,
                                  mouse_delta_x: float, mouse_delta_y: float, scroll_delta: float,
                                  key_w: bool, key_a: bool, key_s: bool, key_d: bool,
                                  key_q: bool, key_e: bool, key_shift: bool):
        """Process scene view input for editor camera control."""
        if self._engine:
            self._engine.process_scene_view_input(
                delta_time, right_mouse_down, middle_mouse_down,
                mouse_delta_x, mouse_delta_y, scroll_delta,
                key_w, key_a, key_s, key_d, key_q, key_e, key_shift
            )

    # ========================================================================
    # Scene Render Target API - for offscreen scene rendering
    # ========================================================================

    def _editor_scene_presentation(self):
        """Return (texture_id, pixel_world_id, interactive, ready_world_id) for Scene View."""
        if self._engine and self._engine.has_renderer:
            return self._engine._editor_scene_presentation()
        return (0, 0, False, 0)

    def _get_scene_view_error(self) -> str:
        """Return any active native Scene View rendering error message."""
        if self._engine and self._engine.has_renderer:
            return str(self._engine._get_scene_view_error() or "")
        return ""

    def get_scene_texture_id(self) -> int:
        """Get scene render target texture ID for ImGui display."""
        if self._engine:
            return self._engine.get_scene_texture_id()
        return 0

    def resize_scene_render_target(self, width: int, height: int):
        """Resize the scene render target to match viewport size."""
        if self._engine:
            self._engine.resize_scene_render_target(width, height)

    def invalidate_temporal_history(self, *, scene_view: bool = True, game_view: bool = True):
        """Discard accumulated temporal effect history for selected render views."""
        if self._engine:
            self._engine.invalidate_temporal_history(bool(scene_view), bool(game_view))

    # ========================================================================
    # Game Render Target API - for game camera rendering
    # ========================================================================

    def get_game_texture_id(self) -> int:
        """Get game render target texture ID for ImGui display."""
        if self._engine:
            return self._engine.get_game_texture_id()
        return 0

    def get_game_live_texture_id(self) -> int:
        """Get zero-lag same-submission live game render target texture ID for ImGui display."""
        if self._engine:
            return self._engine.get_game_live_texture_id()
        return 0

    def get_game_render_target_generation(self) -> int:
        """Return the native Game target generation used by retained UI handles."""
        if self._engine:
            return int(self._engine.get_game_render_target_generation())
        return 0

    def resize_game_render_target(self, width: int, height: int, *, point_filter: bool = False):
        """Resize the game render target to match game viewport size."""
        if self._screen_ui_submission is not None:
            self._screen_ui_submission.set_target_size(width, height)
        if self._engine:
            self._engine.resize_game_render_target(width, height, point_filter)

    def _request_game_screen(self, consumer, world, width, height, *, nearest=False, required=False, hidden=False):
        self._engine._request_game_screen(consumer, world, width, height, nearest, required, hidden)

    def _release_game_screen(self, consumer):
        self._engine._release_game_screen(consumer)

    def _acquire_game_screen(self, world):
        return self._engine._acquire_game_screen(world)

    def _game_screen_live_image(self, world):
        return self._engine._game_screen_live_image(int(world))

    def _game_screen_image(self, sample):
        return self._engine._game_screen_image(sample)

    def _game_screen_status(self, world):
        return self._engine._game_screen_status(world)

    def request_render_target_readback(self, game_view: bool = True):
        """Return a readback ticket. Host opportunities materialize its CPU result after GPU completion."""
        return self._engine.request_render_target_readback(game_view)

    def request_capture(self, source: str, output_path: str, camera_component_id: int = 0) -> int:
        """Capture Scene, Game, Editor or a Camera target_texture to PNG."""
        return int(self._engine.request_capture(source, output_path, camera_component_id))

    def query_capture(self, capture_id: int) -> dict:
        """Return status and renderer metadata for an engine capture."""
        return dict(self._engine.query_capture(capture_id))

    def cancel_capture(self, capture_id: int) -> bool:
        """Cancel an unfinished engine capture."""
        return bool(self._engine.cancel_capture(capture_id))

    def open_url(self, url: str) -> bool:
        """Open a canonical URL through the active SDL platform backend."""
        return bool(self._engine.open_url(str(url)))

    def set_game_camera_enabled(self, enabled: bool):
        """Enable or disable game camera rendering."""
        if self._engine:
            self._engine.set_game_camera_enabled(enabled)

    def get_last_game_render_ms(self) -> float:
        """Return the previous Game camera CPU command-recording time in milliseconds."""
        if self._engine:
            return self._engine.get_last_game_render_ms()
        return 0.0

    def get_screen_ui_renderer(self):
        """Get the GPU screen-space UI renderer (None before game RT init)."""
        if self._engine:
            return self._engine.get_screen_ui_renderer()
        return None

    # ========================================================================
    # Editor Tools API — highlight + ray for Python-side gizmo interaction
    # ========================================================================

    def pick_gizmo_axis(self, screen_x: float, screen_y: float,
                        viewport_width: float, viewport_height: float) -> int:
        """Lightweight gizmo axis proximity test for hover highlighting."""
        if self._engine:
            return self._engine.pick_gizmo_axis(screen_x, screen_y, viewport_width, viewport_height)
        return 0

    def set_editor_tool_highlight(self, axis: int):
        """Set the highlighted (hovered) gizmo axis. 0=None, 1=X, 2=Y, 3=Z."""
        if self._engine:
            self._engine.set_editor_tool_highlight(axis)

    def set_editor_tool_mode(self, mode: int):
        """Set the active editor tool mode. 0=None, 1=Translate, 2=Rotate, 3=Scale, 4=Rect."""
        if self._engine:
            self._engine.set_editor_tool_mode(mode)

    def get_editor_tool_mode(self) -> int:
        """Get the active editor tool mode. 0=None, 1=Translate, 2=Rotate, 3=Scale, 4=Rect."""
        if self._engine:
            return self._engine.get_editor_tool_mode()
        return 0

    def set_editor_tool_local_mode(self, local: bool):
        """Enable/disable local coordinate mode for editor tool gizmos."""
        if self._engine:
            self._engine.set_editor_tool_local_mode(local)

    def screen_to_world_ray(self, screen_x: float, screen_y: float,
                            viewport_width: float, viewport_height: float):
        """Build a world-space ray from screen coordinates.

        Returns (origin_x, origin_y, origin_z, dir_x, dir_y, dir_z).
        """
        if self._engine:
            return self._engine.screen_to_world_ray(screen_x, screen_y,
                                                     viewport_width, viewport_height)
        return (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

    # ========================================================================
    # Editor Gizmos API - for toggling visual aids in scene view
    # ========================================================================

    def get_selected_object_id(self) -> int:
        """Get the currently selected object ID (0 if none)."""
        if self._engine:
            return self._engine.get_selected_object_id()
        return 0

    def set_show_grid(self, show: bool):
        """Set visibility of ground grid."""
        if self._engine:
            self._engine.set_show_grid(show)

    def is_show_grid(self) -> bool:
        """Get visibility of ground grid."""
        if self._engine:
            return self._engine.is_show_grid()
        return False

    def pick_scene_object_ids(self, screen_x: float, screen_y: float, viewport_width: float, viewport_height: float):
        """Pick ordered scene object candidate IDs at screen coordinates (for editor cycling selection)."""
        if self._engine is None:
            return []
        return list(self._engine.pick_scene_object_ids(screen_x, screen_y, viewport_width, viewport_height))

    def pick_scene_objects_in_rect(self, x0, y0, x1, y1, viewport_width, viewport_height):
        """Pick the viewed world's object centers using displayed Scene coordinates."""
        from infernux.engine.runtime_screen_ui import world_ui_pick_ids

        return self._engine.pick_scene_objects_in_rect(
            x0, y0, x1, y1, viewport_width, viewport_height, world_ui_pick_ids(),
        )

    def pick_scene_icon_object_ids(self, screen_x: float, screen_y: float, viewport_width: float, viewport_height: float):
        """Return component icon owners beneath a Scene-view pixel."""
        if self._engine is None:
            return []
        return list(self._engine.pick_scene_icon_object_ids(screen_x, screen_y, viewport_width, viewport_height))

    def request_scene_object_pick(self, screen_x: float, screen_y: float, viewport_width: float, viewport_height: float) -> int:
        if self._engine is None:
            return 0
        return int(self._engine.request_scene_object_pick(screen_x, screen_y, viewport_width, viewport_height))

    def query_scene_object_pick(self, request_id: int) -> dict:
        if self._engine is None:
            return {"request_id": int(request_id), "status": "unknown", "object_id": 0,
                    "error": "Engine is unavailable"}
        return dict(self._engine.query_scene_object_pick(int(request_id)))

    # ========================================================================
    # Render Pipeline API (SRP)
    # ========================================================================

    def set_render_pipeline(self, asset_or_pipeline=None):
        """
        Set a custom render pipeline.

        Args:
            asset_or_pipeline: A RenderPipelineAsset (calls create_pipeline()),
                               a RenderPipeline instance, or None to revert to
                               the default C++ rendering path.
        """
        if self._engine is None:
            return

        if asset_or_pipeline is None:
            self._engine.set_render_pipeline(None)
            self._render_pipeline = None
            return

        # If it's an asset, create the pipeline from it
        if hasattr(asset_or_pipeline, "create_pipeline"):
            pipeline = asset_or_pipeline.create_pipeline()
        else:
            pipeline = asset_or_pipeline

        # Retain the Python pipeline while native code calls its overrides.
        # pybind11 removes the override lookup when the wrapper is collected.
        from infernux.engine.runtime_screen_ui_pipeline import (
            RuntimeScreenUIRenderPipeline,
        )

        wrapped_pipeline = RuntimeScreenUIRenderPipeline(
            self._screen_ui_submission,
            pipeline,
        )
        self._engine.set_render_pipeline(wrapped_pipeline)
        self._render_pipeline = wrapped_pipeline
