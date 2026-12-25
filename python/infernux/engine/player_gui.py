"""
PlayerGUI — fullscreen-borderless ImGui GUI for standalone game playback.

Registered as a single InxGUIRenderable that fills the entire window with
the game camera render target.  No editor chrome, no docking, no menus.

The startup scene is visible as soon as it can draw when there is no splash.
An authored final splash image stays visible until the first completed Game output.
"""

from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from infernux.debug import Debug
from infernux.lib import InxGUIRenderable, InxGUIContext, InputManager, SceneManager, _get_native_game_camera
from infernux.input import Input, TouchPhase
from infernux.engine.ui.viewport_utils import capture_viewport_info
from infernux.engine.build_settings import BUILD_SETTINGS_DEFAULTS, normalize_render_output
from infernux.ui.ui_event_data import PointerType
from infernux.ui.ui_event_system import UIPointerFrame, _mouse_pointer_frames
from infernux.engine.runtime_screen_ui import (
    collect_runtime_ui_input_surfaces,
    map_runtime_ui_pointer,
    map_runtime_ui_pointers,
)
from infernux.engine.runtime_input_state import RuntimePointerState, has_view_pointer, world_pointer_state
from infernux.ui.ui_canvas_utils import runtime_ui_scenes


def _player_render_scale() -> float:
    try:
        scale = float(os.environ.get("INFERNUX_PLAYER_RENDER_SCALE", "1"))
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(scale):
        return 1.0
    return max(0.25, min(1.0, scale))


class _FrameProfileWindow:
    """Collect native simulation work only while Player frame profiling is enabled."""

    def __init__(self):
        self._world_epoch = None
        self._start_runtime_frame = None
        self._start_fixed_time = None
        self._start_scheduler_counters = None
        self._start_fixed_counts = None

    @staticmethod
    def _fixed_counts(scene_manager):
        return (
            scene_manager.fixed_step_index,
            scene_manager.completed_fixed_step_index,
            scene_manager.published_fixed_step_index,
        )

    def sample(self, scene_manager, scheduler) -> None:
        world_epoch = (scene_manager._current_runtime_world_id, scene_manager.simulation_epoch)
        if self._world_epoch != world_epoch:
            self._world_epoch = world_epoch
            self._start_runtime_frame = int(scene_manager.runtime_frame_count)
            self._start_fixed_time = float(scene_manager.fixed_time)
            self._start_scheduler_counters = scheduler.profiler_snapshot()
            self._start_fixed_counts = self._fixed_counts(scene_manager)

    def finish(self, scene_manager, scheduler) -> dict:
        frame = int(scene_manager.runtime_frame_count)
        fixed_time = float(scene_manager.fixed_time)
        fixed_counts = self._fixed_counts(scene_manager)
        admitted, integrated, published = (end - start for start, end in zip(self._start_fixed_counts, fixed_counts))
        phases = scheduler.phase_plan_snapshot()
        counters = scheduler.profiler_snapshot()
        counter_names = (
            "native_frame_begins",
            "native_frame_ends",
            "native_barriers",
            "native_barriers_without_frame",
            "native_phase_dispatches",
            "phase_dispatches",
            "phase_errors",
        )
        result = {
            "runtime_frame_count": frame,
            "runtime_frames_window": frame - self._start_runtime_frame,
            "fixed_steps_window": published,
            "fixed_steps_admitted_window": admitted,
            "fixed_steps_integrated_window": integrated,
            # The simulation clock advances when a fixed step is admitted.
            "fixed_seconds_window": fixed_time - self._start_fixed_time,
            "fixed_seconds_total": fixed_time,
            "fixed_time_step": float(scene_manager.get_fixed_time_step()),
            "playing": bool(scene_manager.is_playing()),
            "paused": bool(scene_manager.is_paused()),
            "time_scale": float(scene_manager.time_scale),
            "scheduler_phase_counts": {
                phase: len(components) for phase, components in phases.items()
            },
            "scheduler_plan_has_work": any(phases.values()),
            "scheduler_counters": {
                name: counters.get(name, 0) for name in counter_names
            },
            "scheduler_counters_window": {
                name: counters.get(name, 0) - self._start_scheduler_counters.get(name, 0)
                for name in counter_names
            },
        }
        self._start_runtime_frame = frame
        self._start_fixed_time = fixed_time
        self._start_scheduler_counters = counters
        self._start_fixed_counts = fixed_counts
        return result


@dataclass(slots=True)
class _PlayerPointerState(RuntimePointerState):
    touch_viewport: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    touch_frame: tuple | None = None
    touch_hit: object | None = None
    touch_query_shared: bool = False
    mouse_query_shared: bool = False


class PlayerGUI(InxGUIRenderable):
    """Renders the game camera output fullscreen with screen-space UI overlay."""
    _render_output = BUILD_SETTINGS_DEFAULTS["render_output"]

    def __init__(self, engine, *,
                 splash_items: Optional[List[Dict]] = None,
                 data_root: str = "",
                 control_channel=None,
                 activate_play: Optional[Callable[[], bool]] = None,
                 startup_ready: Optional[Callable[[], bool]] = None,
                 render_output: Optional[dict] = None):
        super().__init__()
        self._engine = engine
        self._pointer_state = _PlayerPointerState()
        self._presented_pointer_view = None
        self._world_pointer_states = {}
        self._active_pointer_world = None
        from weakref import ref
        engine._runtime_input_view = ref(self)
        engine._track_runtime_input_view(self)
        self._last_w = 0
        self._last_h = 0
        self._render_scale = _player_render_scale()
        self._render_output = normalize_render_output(
            BUILD_SETTINGS_DEFAULTS["render_output"] if render_output is None else render_output,
        )
        self._last_frame_time = time.time()
        self._control = control_channel
        self._activate_play = activate_play
        self._startup_ready = startup_ready
        self._play_started = False
        self._play_start_failed = False
        self._play_start_cancelled = False
        self._profile_frames = os.environ.get(
            "_INFERNUX_PLAYER_PROFILE_FRAMES", ""
        ).strip() == "1"
        self._profile_window = _FrameProfileWindow() if self._profile_frames else None
        self._next_profile_time = time.monotonic() + 2.0

        # Splash
        self._splash = None
        # A video can finish and release its textures one frame before Play.
        # Its output ownership must survive that cleanup until activation.
        self._startup_screen = bool(splash_items)
        if splash_items:
            from infernux.engine.splash_player import SplashPlayer
            self._splash = SplashPlayer(splash_items, data_root)

    # ------------------------------------------------------------------
    # InxGUIRenderable interface
    # ------------------------------------------------------------------

    def on_render(self, ctx: InxGUIContext):
        if self._tick(ctx):
            return

        # Full main viewport
        x0, y0, vp_w, vp_h = ctx.get_main_viewport_bounds()
        ctx.set_next_window_pos(x0, y0, 0, 0.0, 0.0)
        ctx.set_next_window_size(vp_w, vp_h, 0)

        # ImGui flags: NoTitleBar|NoResize|NoMove|NoScrollbar|NoCollapse
        #              |NoSavedSettings|NoNavInputs|NoNavFocus|NoDocking
        flags = (
            (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 5)
            | (1 << 8) | (1 << 16) | (1 << 17) | (1 << 19)
        )
        # Start callbacks may create textures relative to this output.
        self._prepare_game_target(vp_w, vp_h)
        activated = self.begin_play_when_ready()
        splash = self._splash
        first_game_texture = 0
        if splash is not None and splash.allows_activation and activated:
            session = self._engine.get_player_runtime()
            if session.is_playing:
                native = self._engine.get_native_engine()
                output = native._game_screen_status(session._runtime_world_id)
                if output["completed_sequence"] and native.game_presentation_ready:
                    first_game_texture = self._engine.get_game_texture_id()
                if output["no_camera"] or first_game_texture:
                    splash.release_held_image()
        showing_splash = splash is not None and not splash.is_finished

        ctx.push_style_var_vec2(2, 0.0, 0.0)  # WindowPadding
        ctx.push_style_var_float(3, 0.0)      # WindowRounding
        ctx.push_style_var_float(4, 0.0)      # WindowBorderSize
        ctx.push_style_color(2, 0.0, 0.0, 0.0, 1.0)  # WindowBg
        if ctx.begin_window("##PlayerFullscreen", True, flags):
            if showing_splash:
                native = self._engine.get_native_engine()
                if native:
                    # Publishing the initial world can block the render thread.
                    # Keep that barrier before the movie clock starts. Static
                    # splash artwork can still be shown throughout loading.
                    if (splash.at_video_start and self._startup_ready is not None
                            and not self._startup_ready()):
                        splash.prepare_first_frame(native)
                        native.request_full_speed_frame()
                    else:
                        splash.update(ctx, native, x0, y0, vp_w, vp_h, game_ready=False)
            elif first_game_texture:
                self._render_game(ctx, vp_w, vp_h, first_game_texture)
            elif activated or splash is None:
                self._render_game(ctx, vp_w, vp_h)
        ctx.end_window()
        ctx.pop_style_color(1)
        ctx.pop_style_var(3)
        if splash is not None and splash.is_finished:
            native = self._engine.get_native_engine()
            if native:
                splash.cleanup(native)
            self._splash = None

    # ------------------------------------------------------------------

    def begin_play_when_ready(self) -> bool:
        """Activate after startup preparation and the splash's authored duration."""
        if self._play_started:
            return True
        if self._play_start_failed or self._play_start_cancelled:
            return False
        if self._splash is not None and not self._splash.allows_activation:
            return False
        if self._startup_ready is not None and not self._startup_ready():
            return False
        if self._startup_screen:
            # Transfer the warm output before dropping its hidden consumer.
            # A gap here would retire the first sample and its render graph.
            self._engine.set_game_camera_enabled(True)
            self._engine._release_game_screen("player/startup")
            self._startup_screen = False
        activate = self._activate_play
        if activate is None:
            getter = getattr(self._engine, "get_player_runtime", None)
            session = getter() if callable(getter) else None
            if session is None:
                self._play_start_failed = True
                Debug.log_error(
                    "Player cannot start Play: runtime session is unavailable"
                )
                return False
            if getattr(session, "is_playing", False):
                self._play_started = True
                return True
            activate = getattr(session, "activate", None)
        from infernux.engine.runtime_worlds import RuntimeWorldInitializationCancelled
        try:
            activated = activate() if callable(activate) else False
        except RuntimeWorldInitializationCancelled:
            self._play_start_cancelled = True
            return False
        if not activated:
            self._play_start_failed = True
            Debug.log_error("Player cannot start Play: initial scene is not ready")
            return False
        self._play_started = True
        return True

    def _tick(self, ctx) -> bool:
        """Handle Player window input and debug-control polling.

        Play timing is owned by the native SceneManager. This must not start
        the session before an optional project splash has finished.
        Return True when closing, before any GUI or scene work is opened.
        """
        # Standalone Players have no competing Editor viewport.  Establish the
        # gameplay-input contract before any early return caused by splash,
        # camera startup, a missing GUI texture, or background rendering.
        Input.set_game_focused(True)

        if self._engine:
            if (
                self._control is not None
                and self._control.poll(self._engine) == "shutdown"
            ):
                self._engine.request_exit()
                return True

            # In player mode there's no MenuBarPanel, so we must handle
            # close requests (Alt+F4 / window X) directly.
            native = self._engine.get_native_engine()
            if native and native.is_close_requested():
                native.confirm_close()
                return True

            if self._profile_frames:
                try:
                    from infernux.lib import SceneManager

                    scene_manager = SceneManager.instance()
                    scheduler = self._engine.get_runtime_execution_scheduler()
                    self._profile_window.sample(scene_manager, scheduler)
                    if time.monotonic() < self._next_profile_time:
                        return False
                    self._next_profile_time = time.monotonic() + 2.0
                    from infernux.engine.player_bootstrap import _plog

                    snapshot = dict(native.renderer_frame_snapshot) if native else {}
                    if native:
                        screen = native._game_screen_status(scene_manager._current_runtime_world_id)
                        snapshot["game_completed_sequence"] = screen["completed_sequence"]
                        snapshot["game_presented_count"] = screen["presented_count"]
                    snapshot.update(self._profile_window.finish(scene_manager, scheduler))
                    if sys.platform == "android" and native:
                        # Player logs are private on a release APK. Mirror only
                        # bounded performance counters to logcat on opt-in.
                        window = native.get_renderer_performance_window()
                        native.begin_renderer_performance_window(240)
                        timings = {name: round(stats["avg_ms"], 3)
                                   for name, stats in window["timings"].items() if stats["avg_ms"] >= .01}
                        print("[FrameProfile]", snapshot["game_target_width"], snapshot["game_target_height"],
                              "draws", snapshot["game_draw_call_count"], "shadows", snapshot["game_shadow_draw_call_count"],
                              "frames", snapshot["runtime_frames_window"], "fixed", snapshot["fixed_steps_window"],
                              "gpu_busy_skips", window["unavailable_gpu_frames"], timings, flush=True)
                    _plog(f"[FrameProfile] {snapshot}")
                except Exception as exc:
                    Debug.log_suppressed("player_gui.frame_profile", exc)
        return False

    def _prepare_game_target(self, vp_w: float, vp_h: float):
        display_w = max(1, int(vp_w))
        display_h = max(1, int(vp_h))
        target_w = max(1, int(display_w * self._render_scale))
        target_h = max(1, int(display_h * self._render_scale))
        if self._render_output["width"]:
            target_w, target_h = self._render_output["width"], self._render_output["height"]

        if target_w != self._last_w or target_h != self._last_h:
            self._engine.resize_game_render_target(
                target_w, target_h, point_filter=self._render_output["filter"] == "nearest",
            )
            if self._startup_screen:
                # Readiness needs a completed frame at the current raster, but
                # the film covers it. The screen registry parks hidden outputs
                # after the first sample and still honors captures and resizes.
                from infernux.lib import SceneManager
                self._engine._request_game_screen(
                    "player/startup", SceneManager.instance()._authoring_runtime_world_id,
                    target_w, target_h, nearest=self._render_output["filter"] == "nearest", hidden=True,
                )
            self._last_w = target_w
            self._last_h = target_h

    def _render_game(self, ctx: InxGUIContext, vp_w: float, vp_h: float, first_game_texture: int = 0):
        display_w = max(1, int(vp_w))
        display_h = max(1, int(vp_h))
        self._prepare_game_target(vp_w, vp_h)
        target_w, target_h = self._last_w, self._last_h
        if self._render_output["width"]:
            scale = min(vp_w / target_w, vp_h / target_h)
            if self._render_output["filter"] == "nearest" and scale >= 1.0:
                scale = float(int(scale))
            display_w, display_h = target_w * scale, target_h * scale
        pad_x, pad_y = (vp_w - display_w) * 0.5, (vp_h - display_h) * 0.5
        touch_viewport = (pad_x / vp_w, pad_y / vp_h, display_w / vp_w, display_h / vp_h)
        Input.set_game_viewport_size(float(display_w), float(display_h))

        game_tex = first_game_texture
        if not game_tex:
            game_tex = self._engine.get_game_live_texture_id()
            if not game_tex or not self._engine.get_native_engine().game_presentation_ready:
                self._publish_pointer_view(None)
                return

        ctx.set_cursor_pos_x(ctx.get_cursor_pos_x() + pad_x)
        ctx.set_cursor_pos_y(ctx.get_cursor_pos_y() + pad_y)
        ctx.image(game_tex, float(display_w), float(display_h), 0.0, 0.0, 1.0, 1.0)
        vp = capture_viewport_info(ctx)
        Input.set_game_viewport_origin(vp.image_min_x, vp.image_min_y)

        native = InputManager.instance()
        native._set_game_view_output(float(target_w), float(target_h), touch_viewport)
        rect = (vp.image_min_x, vp.image_min_y, float(display_w), float(display_h))
        self._publish_pointer_view((target_w, target_h, rect, ctx.get_item_visible_rect()))

    def _publish_pointer_view(self, view):
        world = SceneManager.instance()._current_runtime_world_id
        identity = (world, view)
        if self._presented_pointer_view == identity:
            return
        native = InputManager.instance()
        if view is None:
            native._set_world_game_view(world, True, [], [])
        else:
            width, height, image, clip = view
            native._set_world_game_view(world, True, [(world, width, height)], [(world, image, clip)])
        self._presented_pointer_view = identity

    def process_runtime_input(self):
        """Dispatch gameplay mouse/touch only in the admitted World Input phase."""
        native = InputManager.instance()
        if not has_view_pointer(self, native):
            return
        with world_pointer_state(self) as pointer:
            pointer.receiving_pointer = True
            frame = native.frame_index
            if pointer.frame == frame:
                return
            pointer.frame = frame
            target_w, target_h = native._sampled_game_render_size
            display_w, display_h = Input.game_viewport_size
            if min(target_w, target_h, display_w, display_h) <= 0:
                return
            pointer.touch_viewport = tuple(native._sampled_touch_viewport)
            frame = Input.get_game_mouse_frame_state(0)
            mouse_frame = (frame[0] * target_w / display_w, frame[1] * target_h / display_h, *frame[2:])
            scene_hit = self._process_ui_events(int(target_w), int(target_h), mouse_frame=mouse_frame)
            self._process_mouse_events(int(target_w), int(target_h), scene_hit=scene_hit, mouse_frame=mouse_frame)

    def pointer_debug_state(self) -> dict:
        """Return the last runtime UI pointer transition for Player diagnostics."""
        return self._pointer_state.ui.debug_state()

    def _synchronize_input_scene(self, scene) -> None:
        pointer = self._pointer_state
        if pointer.synchronize_scene(scene):
            pointer.mouse_query_shared = False

    def _process_mouse_events(self, game_w: int, game_h: int, *, scene_hit=None, mouse_frame=None) -> None:
        pointer = self._pointer_state
        dispatcher = pointer.mouse
        if not dispatcher.needs_scene_hit():
            dispatcher.discard()
            return
        from infernux.lib import SceneManager
        scene = SceneManager.instance().get_active_scene()
        camera = _get_native_game_camera(scene) if scene is not None else None
        if camera is None:
            dispatcher.reset()
            return
        if pointer.touch_frame is not None:
            x, y, held, down, up, canceled = pointer.touch_frame
            button_state = (held, down, up)
            if pointer.touch_query_shared or not dispatcher.needs_scene_hit_for(button_state, canceled=canceled):
                dispatcher.process(
                    camera, (x, y), (float(game_w), float(game_h)),
                    hit=pointer.touch_hit,
                    button_state=button_state, canceled=canceled,
                )
            else:
                dispatcher.process(
                    camera, (x, y), (float(game_w), float(game_h)),
                    button_state=button_state, canceled=canceled,
                )
            return
        x, y, _sx, _sy, held, down, up = Input.get_game_mouse_frame_state(0) if mouse_frame is None else mouse_frame
        button_state = (held, down, up)
        if not pointer.mouse_query_shared and dispatcher.needs_scene_hit_for(button_state):
            dispatcher.process(camera, (x, y), (float(game_w), float(game_h)),
                               button_state=button_state, defer_hover=True)
        else:
            dispatcher.process(camera, (x, y), (float(game_w), float(game_h)), hit=scene_hit,
                               button_state=button_state)

    def _process_ui_events(self, game_w: int, game_h: int, *, mouse_frame=None):
        """Convert mouse and every active touch to independent UI pointers."""
        from infernux.lib import SceneManager

        pointer = self._pointer_state
        scene = SceneManager.instance().get_active_scene()
        self._synchronize_input_scene(scene)
        touches = tuple(Input.touches)
        pointer.touch_frame = self._primary_touch_scene_frame(touches, game_w, game_h, pointer.touch_viewport)
        pointer.touch_hit = None
        pointer.touch_query_shared = False
        surfaces = collect_runtime_ui_input_surfaces(*runtime_ui_scenes(SceneManager.instance()))
        if not surfaces:
            pointer.ui.reset()
            # With no world UI there is no second consumer to share a ray
            # with; the dispatcher keeps its direct closest-hit path.
            pointer.mouse_query_shared = False
            return None

        camera = _get_native_game_camera(scene) if scene is not None else None

        gx, gy, scroll_x, scroll_y, mouse_held, mouse_down, mouse_up = (
            Input.get_game_mouse_frame_state(0) if mouse_frame is None else mouse_frame
        )

        def map_pointer(x, y, pick_scene, hover_picker=None):
            mapped = map_runtime_ui_pointer(
                surfaces, camera, x, y, game_w, game_h,
                include_scene_hit=pick_scene, hover_picker=hover_picker,
            )
            return mapped if pick_scene else (mapped, None)

        touch_frame = pointer.touch_frame
        if touch_frame is None:
            pick_scene = False
            pointer.mouse_query_shared = pointer.mouse.needs_scene_hit_for((mouse_held, mouse_down, mouse_up))
        else:
            pick_scene = pointer.mouse.needs_scene_hit_for(touch_frame[2:5], canceled=touch_frame[5])
            pointer.mouse_query_shared = False
        mouse_positions, scene_hit = map_pointer(
            gx, gy, pointer.mouse_query_shared,
            pointer.mouse.hover_picker_for((mouse_held, mouse_down, mouse_up))
            if pointer.mouse_query_shared else None,
        )

        pointers = _mouse_pointer_frames(
            mouse_positions,
            ((mouse_held, mouse_down, mouse_up),
             Input.get_game_mouse_frame_state(1)[4:], Input.get_game_mouse_frame_state(2)[4:]),
            (scroll_x, scroll_y),
        )
        touch_points = tuple(
            self._touch_pixels(touch.normalized_position, game_w, game_h, pointer.touch_viewport)
            for touch in touches
        )
        primary_index = next(
            (index for index, touch in enumerate(touches) if touch.is_primary),
            0 if touches else None,
        )
        if len(touches) == 1:
            positions, pointer.touch_hit = map_pointer(*touch_points[0], pick_scene)
            touch_positions = (positions,)
            pointer.touch_query_shared = pick_scene
        else:
            touch_positions = map_runtime_ui_pointers(
                surfaces, camera, touch_points, game_w, game_h
            )
            if primary_index is not None and pick_scene:
                _positions, pointer.touch_hit = map_pointer(*touch_points[primary_index], True)
                pointer.touch_query_shared = True
        same_frame_terminal = tuple(
            touch.began_this_frame and touch.phase in (TouchPhase.ENDED, TouchPhase.CANCELED)
            for touch in touches
        )
        begin_positions = ()
        if any(same_frame_terminal):
            begin_points = tuple(
                self._touch_pixels(touch.begin_normalized_position, game_w, game_h, pointer.touch_viewport)
                for touch in touches
            )
            begin_positions = map_runtime_ui_pointers(
                surfaces, camera, begin_points, game_w, game_h
            )
        for index, (touch, positions) in enumerate(zip(touches, touch_positions)):
            pointers.append(
                UIPointerFrame(
                    pointer_id=int(touch.finger_id),
                    pointer_type=PointerType.Touch,
                    canvas_positions=positions,
                    down=touch.phase is TouchPhase.BEGAN or same_frame_terminal[index],
                    up=touch.phase in (TouchPhase.ENDED, TouchPhase.CANCELED),
                    held=touch.phase
                    in (
                        TouchPhase.BEGAN,
                        TouchPhase.MOVED,
                        TouchPhase.STATIONARY,
                    ),
                    canceled=touch.phase is TouchPhase.CANCELED,
                    press_canvas_positions=(begin_positions[index] if same_frame_terminal[index] else ()),
                )
            )

        from infernux.timing import Time
        dt = Time.unscaled_delta_time

        pointer.ui.process_pointers(surfaces, pointers, dt)
        return scene_hit

    @staticmethod
    def _touch_pixels(normalized, width, height, viewport):
        left, top, viewport_width, viewport_height = viewport
        return (
            (float(normalized[0]) - left) / viewport_width * width,
            (1.0 - float(normalized[1]) - top) / viewport_height * height,
        )

    @staticmethod
    def _primary_touch_scene_frame(touches, game_w: int, game_h: int, viewport=(0.0, 0.0, 1.0, 1.0)):
        """Promote the primary mobile contact to the gameplay pointer.

        Screen UI retains every independent touch. The primary contact also
        drives Collider callbacks, matching the Player's ordinary mouse path
        without asking gameplay scripts to branch by platform.
        """
        if not touches:
            return None
        touch = next((value for value in touches if value.is_primary), touches[0])
        terminal = touch.phase in (TouchPhase.ENDED, TouchPhase.CANCELED)
        same_frame_terminal = bool(touch.began_this_frame) and terminal
        normalized = (
            touch.begin_normalized_position
            if same_frame_terminal else touch.normalized_position
        )
        x, y = PlayerGUI._touch_pixels(normalized, game_w, game_h, viewport)
        return (
            x,
            y,
            touch.phase in (TouchPhase.BEGAN, TouchPhase.MOVED, TouchPhase.STATIONARY),
            touch.phase is TouchPhase.BEGAN or same_frame_terminal,
            terminal,
            touch.phase is TouchPhase.CANCELED,
        )
