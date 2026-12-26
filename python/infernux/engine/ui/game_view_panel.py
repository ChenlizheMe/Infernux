"""
Unity-style Game View panel — renders the scene through the game camera.

The Game View uses a separate render target from the Scene View.
It displays what the player would see through the scene's main Camera component.
"""

import configparser
from time import perf_counter as _pc
from typing import Optional
from infernux.lib import AudioEngine, InxGUIContext, InputManager as _NativeInputManager, SceneManager as _SM
from infernux.lib import _get_native_game_camera
from infernux.engine.i18n import t
from infernux.engine.interaction import (
    ContinuousEditService,
    PanelInteractionDescriptor,
    ViewCommandService,
)
from infernux.input import Input
from infernux.engine.play_mode import PlayModeManager, PlayModeState
from infernux.engine.project_context import get_project_root
from infernux.engine.build_settings import BUILD_SETTINGS_DEFAULTS
from infernux.engine.project_view_settings import (
    load_project_view_settings,
    project_view_settings_path,
    write_project_view_settings_section,
)
from infernux.ui.ui_event_system import _mouse_pointer_frames
from infernux.ui.ui_button import UIButton
from infernux.ui.ui_canvas_utils import collect_sorted_runtime_canvases, runtime_ui_scenes
from infernux.engine.runtime_input_state import RuntimePointerState, has_view_pointer, world_pointer_state
from .game_input_policy import should_route_game_input
from ._game_view_statistics import GameViewStatistics
from .editor_panel import EditorPanel
from .closable_panel import ClosablePanel
from .igui import IGUI
from .panel_registry import editor_panel
from .theme import Theme, ImGuiCol, ImGuiStyleVar, ImGuiWindowFlags
from .viewport_utils import ViewActivityDelay, play_view_load_stage
from infernux.debug import Debug

class _GameViewPointerState(RuntimePointerState):
    __slots__ = ("time",)

    def __init__(self):
        super().__init__()
        self.time: float | None = None


@editor_panel(
    "Game",
    type_id="game_view",
    title_key="panel.game",
    interaction=PanelInteractionDescriptor(),
)
class GameViewPanel(EditorPanel):
    """
    Unity-style Game View panel that renders the scene's main Camera output.
    
    The game camera is automatically bound to the first Camera component found
    in the scene (Scene.main_camera). When no camera is present, a helpful
    message is displayed instead.
    """
    
    WINDOW_TYPE_ID = "game_view"
    WINDOW_DISPLAY_NAME = "Game"
    _render_output = BUILD_SETTINGS_DEFAULTS["render_output"]

    def _document_is_dirty(self) -> bool:
        """Game View is a read-only projection of the Scene document."""
        return False

    _RESOLUTION_PRESETS = [
        ("1920\u00d71080", 1920, 1080),
        ("1280\u00d7720", 1280, 720),
        ("2560\u00d71440", 2560, 1440),
        ("3840\u00d72160", 3840, 2160),
        ("1080\u00d71920 Portrait", 1080, 1920),
        ("Custom", 1920, 1080),
        ("Auto", 0, 0),
    ]
    _CUSTOM_RESOLUTION_INDEX = 5
    _AUTO_RESOLUTION_INDEX = 6
    _PRESET_NAMES = [p[0] for p in _RESOLUTION_PRESETS]
    
    def __init__(self, title: str = "Game", engine=None, play_mode_manager: Optional[PlayModeManager] = None, *, world_view=None):
        super().__init__(title, window_id="game_view")
        self._engine = engine
        self._pointer_state = _GameViewPointerState()
        self._world_pointer_states = {}
        self._active_pointer_world = None
        if engine is not None:
            engine._track_runtime_input_view(self)
        self._play_mode_manager = play_mode_manager

        if self._engine and self._play_mode_manager is None:
            self._play_mode_manager = self._engine.get_play_mode_manager()
        self.__is_playing = False
        Input.set_game_focused(False)
        _NativeInputManager.instance().set_editor_cursor_capture_allowed(False)
        
        # Game render target size tracking
        self._last_game_width = 0
        self._last_game_height = 0

        # Focus tracking for view-owned interactions
        self._was_focused: bool = False
        self._on_focus_gained = None   # callback() when panel gains focus

        # Game resolution selection (Unity-like)
        self._selected_resolution_idx = 0
        self._custom_width = 1920
        self._custom_height = 1080
        self._auto_resolution = (0, 0)
        self._display_scale = 0.5
        self._fit_mode = True            # When True, scale auto-adjusts to fill area
        self._settings_loaded = False
        self._world_view = world_view
        self._captured_world_id = 0
        self._screen_consumers = {}
        self._hidden_authoring_world = 0
        # Native GUI recording selects and pins the completed pixels for each draw.
        self._screen_extents: dict[int, tuple[int, int]] = {}
        self._hidden_screen_sample = None
        self._single_screen_world = 0
        self._play_presentation_samples = None
        self._play_preparing = False
        self._play_ready_worlds = None
        self._game_viewport_presented = False
        self._last_screen_routes = {}
        self._published_game_routing = None
        self._load_activity_delay = ViewActivityDelay()

        self._statistics = GameViewStatistics()
        self._bind_output_settings()

    def _bind_output_settings(self):
        from infernux.engine.interaction import ensure_project_settings_document

        self._output_settings = ensure_project_settings_document(get_project_root())
        self._output_settings.add_listener(self._apply_project_output)
        self._apply_project_output(self._output_settings.capture_document())

    def _release_game_screens(self, *, keep_last_image=False) -> None:
        """Release this panel's presentation subscriptions and input routes."""
        world = self._world_view.world_id
        keep_authoring_output = (
            keep_last_image and self._engine and self._world_view.mode is PlayModeState.EDIT
            and world in self._screen_consumers
        )
        if not keep_last_image:
            self._hidden_screen_sample = None
            self._single_screen_world = 0
        elif not keep_authoring_output and self._engine and world in self._screen_consumers:
            sample = self._engine._acquire_game_screen(world)
            if sample is None:
                sample = self._engine._game_screen_status(world).get('retained_presentation')
            if sample is not None:
                self._hidden_screen_sample = sample
        if self._engine:
            self._statistics.release(self._engine)
            for owner, (consumer, config) in tuple(self._screen_consumers.items()):
                if keep_authoring_output and owner == world:
                    if self._hidden_authoring_world != world:
                        self._engine._request_game_screen(consumer, world, *config[:2],
                                                          nearest=config[2], hidden=True)
                    continue
                self._engine._release_game_screen(consumer)
                del self._screen_consumers[owner]
        self._hidden_authoring_world = world if keep_authoring_output else 0
        self._screen_extents.clear()
        if self._play_presentation_samples is not None:
            self._play_presentation_samples = ()  # Release images while retaining the preparation phase.
        self._play_ready_worlds = None
        self._game_viewport_presented = False
        self._last_screen_routes.clear()
        self._published_game_routing = None
        self._captured_world_id = 0
        self._load_activity_delay.visible((), _pc())
        Input.set_game_focused(False)
        Input.set_game_viewport_size(0.0, 0.0)
        native = _NativeInputManager.instance()
        native._set_world_game_view(0, True, [], [])
        native.set_editor_game_viewport((0, 0, 0, 0), (0, 0, 0, 0))
        native.set_editor_cursor_capture_allowed(False)

    def set_engine(self, engine):
        if self._engine is not None and self._engine is not engine:
            self._release_game_screens()
        self._engine = engine
        if self._engine:
            self._play_mode_manager = self._engine.get_play_mode_manager()
    
    def set_play_mode_manager(self, manager: PlayModeManager):
        self._play_mode_manager = manager
    
    def _is_playing(self) -> bool:
        if self._play_mode_manager:
            return self._play_mode_manager.is_playing
        return self.__is_playing
    
    def _is_paused(self) -> bool:
        if self._play_mode_manager:
            return self._play_mode_manager.is_paused
        return False
    
    def _settings_ini_path(self) -> Optional[str]:
        root = get_project_root()
        if not root:
            return None
        return project_view_settings_path(root)

    def _load_resolution_settings(self):
        if self._settings_loaded:
            return
        self._settings_loaded = True

        path = self._settings_ini_path()
        if not path:
            return
        try:
            cp = load_project_view_settings(path)
        except (OSError, configparser.Error) as _exc:
            Debug.log(f"[Suppressed] {type(_exc).__name__}: {_exc}")
            return
        if "GameView" not in cp:
            return

        section = cp["GameView"]
        self._selected_resolution_idx = max(0, min(len(self._RESOLUTION_PRESETS) - 1,
                                                   section.getint("preset_index", fallback=0)))
        self._custom_width = max(64, section.getint("custom_width", fallback=1920))
        self._custom_height = max(64, section.getint("custom_height", fallback=1080))
        self._display_scale = max(0.1, min(2.0, section.getfloat("display_scale", fallback=0.5)))
        self._fit_mode = section.getboolean("fit_mode", fallback=True)

    def _save_resolution_settings(self):
        path = self._settings_ini_path()
        if not path:
            return

        write_project_view_settings_section(path, "GameView", {
            "preset_index": str(self._selected_resolution_idx),
            "custom_width": str(max(64, int(self._custom_width))),
            "custom_height": str(max(64, int(self._custom_height))),
            "display_scale": f"{self._display_scale:.3f}",
            "fit_mode": str(self._fit_mode),
        })

    def _capture_view_state(self):
        return (
            int(self._selected_resolution_idx),
            int(self._custom_width),
            int(self._custom_height),
            round(float(self._display_scale), 3),
            bool(self._fit_mode),
        )

    def _apply_view_state(self, state, *, persist: bool = True):
        preset, width, height, scale, fit_mode = state
        previous_preset = self._selected_resolution_idx
        self._selected_resolution_idx = max(
            0,
            min(len(self._RESOLUTION_PRESETS) - 1, int(preset)),
        )
        if (
            self._selected_resolution_idx == self._AUTO_RESOLUTION_INDEX
            and previous_preset != self._AUTO_RESOLUTION_INDEX
        ):
            self._auto_resolution = (0, 0)
            self._last_game_width = self._last_game_height = 0
        self._custom_width = max(64, min(8192, int(width)))
        self._custom_height = max(64, min(8192, int(height)))
        self._display_scale = max(0.1, min(2.0, round(float(scale), 3)))
        self._fit_mode = bool(fit_mode)
        if persist:
            self._save_resolution_settings()

    def _commit_view_state(self, before, description: str) -> bool:
        after = self._capture_view_state()
        if before == after:
            return False
        recorded = ViewCommandService.require().set_value(
            before,
            after,
            self._apply_view_state,
            description=description,
        )
        if not recorded:
            # Keep persistence functional when editor history is unavailable.
            self._save_resolution_settings()
        return True

    def _track_continuous_view_edit(
        self,
        ctx,
        key: str,
        before,
        *,
        changed: bool,
        description: str,
    ) -> None:
        is_active = getattr(ctx, "is_item_active", None)
        is_deactivated = getattr(ctx, "is_item_deactivated_after_edit", None)
        active = bool(is_active()) if callable(is_active) else False
        deactivated = bool(is_deactivated()) if callable(is_deactivated) else False
        edits = ContinuousEditService.instance()
        session_key = f"{self.window_id}:view:{key}"
        session = edits.get(session_key)

        if active and session is None:
            edits.commit_owner(self.window_id)
            session = edits.begin(
                session_key,
                owner_id=self.window_id,
                description=description,
                initial_value=before,
                on_commit=self._commit_continuous_view_edit,
                on_cancel=self._cancel_continuous_view_edit,
            )
        if changed and session is not None:
            edits.update(session_key, self._capture_view_state())

        if deactivated:
            if edits.get(session_key) is not None:
                edits.commit(session_key)
            elif changed:
                self._commit_view_state(before, description)
        elif changed and not active:
            # Keyboard submission and lightweight test contexts are discrete.
            self._commit_view_state(before, description)

    def _commit_continuous_view_edit(self, session) -> bool:
        self._apply_view_state(session.current_value, persist=False)
        return self._commit_view_state(session.initial_value, session.description)

    def _cancel_continuous_view_edit(self, session) -> None:
        self._apply_view_state(session.initial_value, persist=False)

    def _commit_pending_view_edits(self) -> None:
        ContinuousEditService.instance().commit_owner(self.window_id)

    def _set_resolution_preset(self, preset_index: int) -> bool:
        before = self._capture_view_state()
        fit_mode = preset_index == self._AUTO_RESOLUTION_INDEX or before[4]
        self._apply_view_state(
            (preset_index, *before[1:4], fit_mode),
            persist=False,
        )
        return self._commit_view_state(before, "Change Game View Resolution")

    def _current_target_resolution(self):
        if self._selected_resolution_idx == self._AUTO_RESOLUTION_INDEX:
            return self._auto_resolution
        _, w, h = self._RESOLUTION_PRESETS[self._selected_resolution_idx]
        if self._selected_resolution_idx == self._CUSTOM_RESOLUTION_INDEX:
            return max(64, int(self._custom_width)), max(64, int(self._custom_height))
        return int(w), int(h)

    @property
    def render_target_size(self) -> tuple[int, int]:
        """Published Game render pixels, independent of editor display zoom."""
        return self._last_game_width, self._last_game_height

    def ui_input_state(self) -> dict[str, object]:
        """Read current input layers and the last UI transition without dispatch."""
        native = _NativeInputManager.instance()
        mouse = [{
            "button": button,
            "raw": list(native.get_mouse_frame_state(button)),
            "owned": list(native.get_game_mouse_frame_state(button)),
            "game": list(Input.get_game_mouse_frame_state(button)),
        } for button in range(3)]
        origin = Input._game_viewport_origin
        viewport_size = Input.game_viewport_size
        target_size = self.render_target_size
        pixel_scale = tuple(target_size[axis] / viewport_size[axis] for axis in range(2)) if all(viewport_size) else None
        return {
            "frame_index": int(native.frame_index),
            "game_focused": Input.is_game_focused(),
            "accepts_game_input": Input._accepts_game_input(),
            "active_view": ClosablePanel.get_active_view_id(),
            "cursor_locked": Input.is_cursor_locked(),
            "cursor_capture_allowed": bool(native.is_editor_cursor_capture_allowed),
            "playing": self._is_playing(),
            "paused": self._is_paused(),
            "mouse_frame_fields": ["x", "y", "scroll_x", "scroll_y", "held", "down", "up"],
            "mouse": mouse,
            "viewport": {
                "origin": list(origin),
                "size": list(viewport_size),
                "render_target_size": list(target_size),
                "display_scale": self._display_scale,
                "raw_position_in_render_target": [
                    (mouse[0]["raw"][axis] - origin[axis]) * pixel_scale[axis] for axis in range(2)
                ] if pixel_scale is not None else None,
                "game_position_in_render_target": [
                    mouse[0]["game"][axis] * pixel_scale[axis] for axis in range(2)
                ] if pixel_scale is not None else None,
            },
            "last_ui_transition": self._pointer_state.ui.debug_state(),
        }

    def prepare_render_target(self):
        """Publish Game pixels before scene lifecycle, even when this tab is hidden."""
        self._load_resolution_settings()
        width, height = self._current_target_resolution()
        if width <= 0 or height <= 0:
            return
        self._resize_game_target(width, height)
        self._last_game_width, self._last_game_height = width, height

    def _resize_game_target(self, width, height):
        self._engine.resize_game_render_target(
            width, height, point_filter=self._render_output["filter"] == "nearest",
        )

    def _apply_project_output(self, document):
        self._render_output = document["build"]["render_output"]
        self._last_game_width = self._last_game_height = 0

    def _fit_scale(self):
        """Toggle Fit mode on."""
        before = self._capture_view_state()
        self._fit_mode = True
        self._commit_view_state(before, "Fit Game View")

    def _preview_rect(self, sample, region_w, region_h, zoom):
        # Size the image that's actually being presented, including during
        # handoff to another resolution. Zoom never changes the render target.
        if zoom is None:
            zoom = min(region_w / sample.width, region_h / sample.height)
            if self._render_output['filter'] == 'nearest' and zoom >= 1.0:
                zoom = float(int(zoom))
        width, height = sample.width * zoom, sample.height * zoom
        # Negative padding would put the top or left edge outside the scroll range.
        return max(0., (region_w - width) * .5), max(0., (region_h - height) * .5), width, height

    # ------------------------------------------------------------------
    # EditorPanel hooks
    # ------------------------------------------------------------------

    def _initial_size(self):
        return (Theme.UI_EDITOR_INIT_WINDOW_W, Theme.UI_EDITOR_INIT_WINDOW_H)

    def _window_flags(self) -> int:
        return Theme.WINDOW_FLAGS_VIEWPORT | Theme.WINDOW_FLAGS_NO_SCROLL

    def save_state(self) -> dict:
        # Game view state is runtime-driven and must not be serialized.
        return {}

    def load_state(self, data: dict) -> None:
        # Intentionally ignore persisted data for Game View.
        return

    def on_enable(self):
        self._bind_output_settings()
        # Runtime caches must always start from a cold state after open.
        self._last_game_width = 0
        self._last_game_height = 0
        self._auto_resolution = (0, 0)

    def on_disable(self):
        self._output_settings.remove_listener(self._apply_project_output)
        self._commit_pending_view_edits()
        self._release_game_screens()
        self._reset_pointer_input()

    def _reset_pointer_input(self):
        pointer = self._pointer_state
        if _NativeInputManager.instance()._read_world_id == 0:
            pointer.discard()
            if self._engine is not None:
                self._engine._defer_runtime_input_cancel(self)
            return
        # Stop/reload can retire the captured graph before this panel's next
        # render. Discard that graph before cancellation calls authored hooks.
        self._synchronize_input_scene(_SM.instance().get_active_scene())
        # Both consumers must release capture, even if an author's UI exit
        # callback raises. Preserve the error; never replay the interaction.
        try:
            pointer.ui.reset()
        finally:
            pointer.mouse.reset()

    def _synchronize_input_scene(self, scene) -> None:
        pointer = self._pointer_state
        if pointer.synchronize_scene(scene):
            pointer.time = None

    def _on_not_visible(self, ctx):
        self._commit_pending_view_edits()
        self._was_focused = False
        Input.set_game_focused(False)
        self._reset_pointer_input()
        self._release_game_screens(keep_last_image=True)

    def _on_visible_pre(self, ctx):
        self._load_resolution_settings()
        focused = ClosablePanel.get_active_view_id() == self.window_id
        if focused and not self._was_focused:
            if self._on_focus_gained:
                self._on_focus_gained()
        self._was_focused = focused

    def on_render_content(self, ctx: InxGUIContext):
        if not self._engine:
            ctx.label(t("game_view.engine_not_init"))
            return

        # ImGui can measure a hidden tab without presenting its viewport.
        if not self._content_presented_this_frame:
            self._release_game_screens(keep_last_image=True)
            return

        from .dpi import editor_dpi_scale

        dpi = editor_dpi_scale(ctx)
        world_rows = self._world_view.rows
        stats_label = t("game_view.stats")
        stats_width = max(54.0 * dpi, ctx.calc_text_width(stats_label) + 18.0 * dpi)
        audio_width = 30.0 * dpi
        controls_width = audio_width + 4.0 * dpi + stats_width
        self._render_resolution_toolbar(ctx, dpi)
        if self._world_view.layout == 0:
            target_w, target_h, zoom = self._render_scale_toolbar(ctx, dpi, controls_width)
        else:
            target_w, target_h = self._current_target_resolution()
            zoom = None
        x = max(0.0, ctx.get_window_width() - controls_width - 10.0 * dpi)
        if ctx.get_item_rect_max_x() + 6.0 * dpi <= ctx.get_window_pos_x() + x:
            ctx.same_line(x)
        else:
            ctx.set_cursor_pos_x(x)
        self._render_audio_button(ctx, dpi, audio_width)
        ctx.same_line(0.0, 4.0 * dpi)
        self._render_statistics_button(ctx, stats_label, stats_width)
        stats_right = ctx.get_item_rect_max_x()
        # Keep the viewport close to the controls. ``NewLine`` after a row
        # that already used SameLine reserves another full row in ImGui.
        ctx.spacing()

        self._render_game_viewport(ctx, target_w, target_h, zoom, world_rows=world_rows,
                                   dpi=dpi, stats_right=stats_right)

    def _render_resolution_toolbar(self, ctx, dpi: float):
        """Resolution preset combo and optional custom width/height inputs."""
        old_idx = self._selected_resolution_idx
        ctx.set_next_item_width(140.0 * dpi)
        selected_idx = ctx.combo("##Resolution", old_idx, self._PRESET_NAMES, -1)
        if selected_idx != old_idx:
            self._set_resolution_preset(selected_idx)

        if self._selected_resolution_idx == self._CUSTOM_RESOLUTION_INDEX:
            ctx.same_line(0, 8.0 * dpi)
            width_before = self._capture_view_state()
            ctx.set_next_item_width(56.0 * dpi)
            new_width = int(ctx.drag_int("##CW", self._custom_width, 1.0, 64, 8192))
            width_changed = new_width != self._custom_width
            self._custom_width = new_width
            self._track_continuous_view_edit(
                ctx,
                "custom_width",
                width_before,
                changed=width_changed,
                description="Change Game View Width",
            )
            ctx.same_line(0, 2.0 * dpi)
            ctx.label("\u00d7")  # dimension separator (not the remove glyph)
            ctx.same_line(0, 2.0 * dpi)
            height_before = self._capture_view_state()
            ctx.set_next_item_width(56.0 * dpi)
            new_height = int(ctx.drag_int("##CH", self._custom_height, 1.0, 64, 8192))
            height_changed = new_height != self._custom_height
            self._custom_height = new_height
            self._track_continuous_view_edit(
                ctx,
                "custom_height",
                height_before,
                changed=height_changed,
                description="Change Game View Height",
            )

    def _render_scale_toolbar(self, ctx, dpi: float, stats_width=0.0):
        """Scale slider, percentage label, and Fit button.

        Return the requested pixels and manual zoom. Fit uses the final child bounds.
        """
        target_w, target_h = self._current_target_resolution()
        if self._selected_resolution_idx == self._AUTO_RESOLUTION_INDEX:
            ctx.same_line(0, 12.0 * dpi)
            ctx.label(f"{target_w}\u00d7{target_h}" if target_w > 0 and target_h > 0 else "\u2014")
            return target_w, target_h, None

        scale_label_w, _ = ctx.calc_text_size("200%")
        fit_label = t("game_view.fit")
        fit_w = max(44.0 * dpi, ctx.calc_text_width(fit_label) + 12.0 * dpi)
        previous_right = ctx.get_item_rect_max_x() - ctx.get_window_pos_x()
        compact_slider = min(230.0 * dpi, ctx.get_window_width() - previous_right
                             - scale_label_w - fit_w - stats_width - 40.0 * dpi)
        if compact_slider < 56.0 * dpi:
            return target_w, target_h, None if self._fit_mode else self._display_scale
        ctx.same_line(0, 12.0 * dpi)
        scale_label_x = ctx.get_cursor_pos_x()
        ctx.label(f"{round(self._display_scale * 100)}%")
        ctx.same_line(scale_label_x + scale_label_w + 4.0 * dpi)
        ctx.set_next_item_width(compact_slider)
        scale_before = self._capture_view_state()
        old_scale = max(0.10, min(2.0, self._display_scale))
        new_scale = round(IGUI.slider_float(ctx, "##Scale", old_scale, 0.10, 2.0, format="%.2f"), 3)
        scale_changed = round(old_scale, 3) != new_scale
        if scale_changed:
            self._display_scale = new_scale
            self._fit_mode = False
        self._track_continuous_view_edit(
            ctx,
            "display_scale",
            scale_before,
            changed=scale_changed,
            description="Change Game View Scale",
        )
        ctx.same_line(0, 6.0 * dpi)
        ctx.align_text_to_frame_padding()
        fit_bg = Theme.BTN_SUBTLE_HOVER if self._fit_mode else Theme.BTN_NORMAL
        ctx.push_style_color(ImGuiCol.Button, *fit_bg)
        ctx.push_style_color(ImGuiCol.ButtonHovered, *Theme.BTN_SUBTLE_HOVER)
        ctx.push_style_color(ImGuiCol.ButtonActive, *Theme.BTN_SUBTLE_HOVER)
        ctx.push_style_color(ImGuiCol.Text, *(Theme.TEXT if self._fit_mode else Theme.TEXT_DIM))
        ctx.push_style_var_float(ImGuiStyleVar.FrameBorderSize, 0.0)
        ctx.button(f"{fit_label}##game_view_fit", self._fit_scale, width=fit_w, height=0)
        ctx.pop_style_var(1)
        ctx.pop_style_color(4)

        return target_w, target_h, None if self._fit_mode else self._display_scale

    @staticmethod
    def _toolbar_toggle(ctx, label, width, selected):
        ctx.push_style_color(ImGuiCol.Button, *(Theme.BTN_SELECTED if selected else Theme.BTN_NORMAL))
        ctx.push_style_color(ImGuiCol.ButtonHovered, *Theme.BTN_SUBTLE_HOVER)
        ctx.push_style_color(ImGuiCol.ButtonActive, *Theme.BTN_ACTIVE)
        ctx.push_style_var_float(ImGuiStyleVar.FrameBorderSize, 0.0)
        pressed = ctx.button(label, width=width, height=0)
        ctx.pop_style_var(1)
        ctx.pop_style_color(3)
        return pressed

    def _render_audio_button(self, ctx, dpi, width):
        audio = AudioEngine.instance()
        muted = audio.game_muted
        if self._toolbar_toggle(ctx, "##game_view_mute", width, muted):
            muted = not muted
            audio.game_muted = muted
        label = t("game_view.unmute" if muted else "game_view.mute")
        if ctx.semantic_capture_enabled:
            ctx.record_semantic_item("checkbox", label, True, "game_view.mute", muted)

        # Use the same geometry at every DPI, independent of the installed icon font.
        x = (ctx.get_item_rect_min_x() + ctx.get_item_rect_max_x()) * 0.5
        y = (ctx.get_item_rect_min_y() + ctx.get_item_rect_max_y()) * 0.5

        def point(dx, dy):
            return x + dx * dpi, y + dy * dpi

        color = Theme.TEXT
        ctx.draw_filled_rect(*point(-8, -2.5), *point(-4, 2.5), *color)
        ctx.draw_triangle_filled(point(-7, 0), point(-1, -6), point(-1, 6), color)
        if muted:
            ctx.draw_line(*point(2, -3), *point(8, 3), *color, 1.7 * dpi)
            ctx.draw_line(*point(2, 3), *point(8, -3), *color, 1.7 * dpi)
        else:
            for r in (4, 7):
                ctx.draw_polyline([point(r * u, r * v) for u, v in (
                    (0.65, -0.76), (0.91, -0.41), (1, 0), (0.91, 0.41), (0.65, 0.76)
                )], color, 1.5 * dpi)
        if ctx.is_item_hovered():
            ctx.set_tooltip(label)

    def _render_statistics_button(self, ctx, label, width):
        selected = self._statistics.visible
        if self._toolbar_toggle(ctx, f"{label}##game_view_statistics", width, selected):
            self._statistics.visible = not selected
            if selected:
                self._statistics.release(self._engine)
        if ctx.semantic_capture_enabled:
            ctx.record_semantic_item("checkbox", label, True, "game_view.stats", self._statistics.visible)

    def _route_game_input(self, ctx, target_w, target_h, viewport_clicked):
        """Handle focus, cursor lock, and UI event routing after viewport render."""
        is_playing = self._is_playing()
        can_capture = is_playing and not self._is_paused()
        native_input = _NativeInputManager.instance()
        if viewport_clicked:
            self._activate_panel(ctx, focus_window=True)
            if can_capture:
                native_input.set_editor_cursor_capture_allowed(True)
        panel_focused = ClosablePanel.get_active_view_id() == self.window_id
        if not can_capture or not panel_focused:
            native_input.set_editor_cursor_capture_allowed(False)
        cursor_locked = Input.is_cursor_locked()

        game_input_active = should_route_game_input(
            is_playing=can_capture,
            panel_focused=panel_focused,
            cursor_locked=cursor_locked,
        )
        # Focus must be visible to Input before querying the screen UI mouse
        # state below. Otherwise a Game View's first pointer down/up can be
        # gated away while the invisible viewport overlay owns the ImGui item.
        Input.set_game_focused(game_input_active)

        if not is_playing:
            Input.set_cursor_locked(False)

        # Host only publishes routing; the logical Input phase owns
        # Canvas/OnMouse dispatch and capture cancellation for each World.
        native_input._set_game_view_output(float(target_w), float(target_h), (0.0, 0.0, 1.0, 1.0))




    @property
    def viewed_world_id(self):
        """Scene-owned viewing identity, independent of the primary World."""
        return self._world_view.world_id

    def _begin_play_presentation(self):
        ordinals = self._world_view.ordinals
        hidden_sample = self._hidden_screen_sample
        if self._world_view.layout == 0:
            worlds = (self._world_view.world_id,)
        else:
            worlds = dict.fromkeys((*self._screen_extents, *self._screen_consumers))
            if hidden_sample is not None:
                worlds.setdefault(hidden_sample.world_id)
        samples = []
        worlds_without_cameras = set()
        for world in worlds:
            if world not in ordinals:
                continue
            sample = self._engine._acquire_game_screen(world)
            status = self._engine._game_screen_status(world)
            if status['no_camera']:
                worlds_without_cameras.add(world)
                continue
            sample = sample or status.get('retained_presentation')
            if sample is None and hidden_sample is not None and hidden_sample.world_id == world:
                sample = hidden_sample
            if sample is not None:
                samples.append((world, ordinals[world], sample))
        if samples or self._play_presentation_samples is None:
            self._play_presentation_samples = tuple(samples)
        elif worlds_without_cameras:
            self._play_presentation_samples = tuple(
                item for item in self._play_presentation_samples if item[0] not in worlds_without_cameras)
        self._hidden_screen_sample = None
        self._play_preparing = True

    def _end_play_preparation(self):
        self._play_preparing = False

    def _finish_play_presentation(self):
        self._play_presentation_samples = None
        self._play_ready_worlds = None

    def _viewport_cells(self, ctx, count, width, height):
        from math import ceil, sqrt

        gap = 8.0 * ctx.get_dpi_scale()
        label = 22.0 * ctx.get_dpi_scale() if self._world_view.layout != 0 and count > 1 else 0.0
        columns = max(1, min(count, ceil(sqrt(count * width / height))))
        rows = ceil(count / columns)
        return ((width - gap * (columns - 1)) / columns,
                (height - gap * (rows - 1)) / rows - label, gap, label, columns)

    def _screen_extent(self, cell_w, cell_h, target_w, target_h):
        if self._selected_resolution_idx != self._AUTO_RESOLUTION_INDEX:
            return target_w, target_h
        screen = _NativeInputManager.instance().screen_state
        return (round(cell_w * screen.framebuffer_width / screen.logical_width),
                round(cell_h * screen.framebuffer_height / screen.logical_height))

    def _request_screen(self, world, width, height, requested):
        config = (int(width), int(height), self._render_output['filter'] == 'nearest')
        current = self._screen_consumers.get(world)
        if current is None or current[1] != config or self._hidden_authoring_world == world:
            consumer = f'{self.window_id}/world/{world}'
            self._engine._request_game_screen(consumer, world, config[0], config[1], nearest=config[2])
            self._screen_consumers[world] = (consumer, config)
            self._hidden_authoring_world = 0
        requested.add(world)

    def _release_screen(self, world):
        consumer, _config = self._screen_consumers.pop(world)
        self._engine._release_game_screen(consumer)
        self._screen_extents.pop(world, None)

    def _begin_single_world_handoff(self, world):
        previous = self._single_screen_world
        self._single_screen_world = world
        if not world:
            self._hidden_screen_sample = None
        if previous == world or previous not in self._screen_consumers:
            return
        if world:
            status = self._engine._game_screen_status(previous)
            if not status['no_camera']:
                sample = self._engine._acquire_game_screen(previous) or status.get('retained_presentation')
                if sample is not None:
                    self._hidden_screen_sample = sample
        # Release before registering the frozen image so retiring the output
        # cannot unregister the descriptor used by this GUI frame.
        self._release_screen(previous)

    def _publish_game_routing(self, native, outputs, routes):
        routing = (
            self._world_view.world_id,
            self._world_view.input_mode == 0,
            tuple(outputs),
            tuple((world, value[0], value[3]) for world, value in routes.items()),
        )
        if routing != self._published_game_routing:
            native._set_world_game_view(*routing)
            self._published_game_routing = routing

    def _draw_retained_presentation(self, ctx, samples, width, height, start_x, start_y, zoom):
        if width <= 0 or height <= 0:
            return
        cell_w, cell_h, gap, label, columns = self._viewport_cells(ctx, len(samples), width, height)
        for index, (_world, ordinal, sample) in enumerate(samples):
            x = start_x + index % columns * (cell_w + gap)
            y = start_y + index // columns * (cell_h + label + gap)
            ctx.set_cursor_pos_x(x)
            ctx.set_cursor_pos_y(y)
            if label:
                ctx.label(f'World {ordinal}')
            pad_x, pad_y, draw_w, draw_h = self._preview_rect(sample, cell_w, cell_h, zoom if len(samples) == 1 else None)
            ctx.set_cursor_pos_x(x + pad_x)
            ctx.set_cursor_pos_y(y + label + pad_y)
            # Freeze the acquired sample, not a live descriptor retargeted to a new World.
            ctx.image(self._engine._game_screen_image(sample), float(draw_w), float(draw_h), 0., 0., 1., 1.)

    @staticmethod
    def _is_current_game_screen(world, sample, status):
        if sample is None or sample.generation != status['generation']:
            return False
        from infernux.lib import _Infernux

        # A single runtime World can replace its Scene without changing the
        # raster generation. Its retained front image is not the new Scene.
        with _Infernux._RuntimeWorldScope(world):
            manager = _SM.instance()
            scene = manager.get_active_scene()
            return (scene is not None and sample.world_id == world
                    and sample.simulation_epoch == manager.simulation_epoch
                    and sample.active_scene_id == scene.world_id
                    and sample.active_scene_revision == scene.temporal_discontinuity_revision)

    def _render_game_viewport(self, ctx, target_w, target_h, zoom, *, world_rows, dpi=1.0, stats_right=0.0):
        all_rows = world_rows
        ordinals = self._world_view.ordinals
        rows = tuple(row for row in all_rows if row[3] and row[1] in ('ready','preparing'))
        mode = self._world_view.mode
        editing = mode is PlayModeState.EDIT
        recovery_required = mode is PlayModeState.RECOVERY_REQUIRED
        if recovery_required:
            # A failed restore retains its snapshot and pixels for explicit
            # recovery. It cannot finish the first-image preparation handoff.
            self._play_preparing = False
            self._play_ready_worlds = None
            rows = ()
        single_world = self._world_view.layout == 0
        if single_world:
            rows = tuple(row for row in rows if row[0] == self._world_view.world_id)
        requested = set()
        routes = {}
        hovered = 0
        clicked = False
        native = _NativeInputManager.instance()
        held = any(native.get_mouse_button(button) for button in range(3))
        self._game_viewport_presented = False
        flags = ImGuiWindowFlags.HorizontalScrollbar if zoom is not None else ImGuiWindowFlags.NoScrollbar
        visible = ctx.begin_child('##GameViewportRegion', 0, 0, False, flags | ImGuiWindowFlags.NoScrollWithMouse)
        try:
            if not visible:
                self._release_game_screens(keep_last_image=True)
                return
            avail_w = float(ctx.get_content_region_avail_width())
            avail_h = float(ctx.get_content_region_avail_height())
            cells = self._viewport_cells(ctx, len(rows), avail_w, avail_h) if rows and avail_w > 0 and avail_h > 0 else None
            extent = self._screen_extent(cells[0], cells[1], target_w, target_h) if cells is not None else None
            self._game_viewport_presented = bool(cells is not None and cells[0] > 0 and cells[1] > 0
                                                 and extent[0] > 0 and extent[1] > 0)
            start_x,start_y = ctx.get_cursor_pos_x(),ctx.get_cursor_pos_y()
            pending_images = []
            retained = self._play_presentation_samples
            if retained is None:
                if single_world:
                    self._begin_single_world_handoff(rows[0][0] if rows else 0)
                else:
                    self._single_screen_world = 0
            if retained is not None:
                # Request the new outputs even while old pixels are displayed. The
                # first runtime image must not depend on dismissing this preview.
                pending = self._play_preparing
                ready_worlds = tuple(row[0] for row in rows)
                worlds_without_cameras = set()
                errors = []
                self._play_ready_worlds = None
                if rows and (avail_w <= 0 or avail_h <= 0):
                    pending = True
                if rows and avail_w > 0 and avail_h > 0:
                    cell_w, image_h, _gap, _label_h, _columns = cells
                    for world, state, _error, _display in rows:
                        if state != 'ready':
                            pending = True
                            continue
                        width, height = extent
                        if width <= 0 or height <= 0:
                            pending = True
                            continue
                        self._request_screen(world, width, height, requested)
                        sample = self._engine._acquire_game_screen(world)
                        status = self._engine._game_screen_status(world)
                        if status['no_camera']:
                            worlds_without_cameras.add(world)
                            continue
                        if not self._is_current_game_screen(world, sample, status):
                            pending = True
                            if status['error']:
                                errors.append(status['error'])
                if not pending and not recovery_required:
                    self._play_ready_worlds = ready_worlds
                retained = tuple(item for item in retained if item[0] not in worlds_without_cameras)
                if ready_worlds and len(worlds_without_cameras) == len(ready_worlds):
                    ctx.label(t('game_view.no_camera'))
                elif retained:
                    self._draw_retained_presentation(ctx, retained, avail_w, avail_h, start_x, start_y, zoom)
                elif editing and not errors:
                    ctx.label(t('game_view.waiting_image'))
                for error in dict.fromkeys(errors):
                    ctx.label(error)
                rows = ()
            if not rows and retained is None:
                ctx.label(t('game_view.no_worlds'))
            elif rows and avail_w > 0 and avail_h > 0:
                cell_w, image_h, gap, label_h, columns = cells
                show_tile_labels = label_h > 0
                for index,(world,state,error,_display) in enumerate(rows):
                    x = start_x+(index%columns)*(cell_w+gap)
                    y = start_y+(index//columns)*(image_h+label_h+gap)
                    if show_tile_labels:
                        ctx.set_cursor_pos_x(x)
                        ctx.set_cursor_pos_y(y)
                        ctx.label(f'World {ordinals[world]}  '+(state if state != 'ready' else ''))
                    elif editing and state != 'ready' and not (single_world and self._hidden_screen_sample is not None):
                        ctx.set_cursor_pos_x(x)
                        ctx.set_cursor_pos_y(y)
                        ctx.label(state)
                    if error:
                        ctx.label(error)
                    if state == 'preparing' and single_world and self._hidden_screen_sample is not None:
                        previous = self._hidden_screen_sample
                        self._draw_retained_presentation(
                            ctx, ((previous.world_id, ordinals[world], previous),), avail_w, avail_h, start_x, start_y, zoom)
                    if state != 'ready' or cell_w <= 0 or image_h <= 0:
                        if editing and state == 'preparing' and not error:
                            pending_images.append((world, 'preparing'))
                        continue
                    width, height = extent
                    if width <= 0 or height <= 0:
                        continue
                    if world not in requested:
                        self._request_screen(world, width, height, requested)
                    sample = self._engine._acquire_game_screen(world)
                    status = self._engine._game_screen_status(world)
                    hidden_sample = self._hidden_screen_sample
                    can_use_hidden = hidden_sample is not None and (single_world or hidden_sample.world_id == world)
                    if status['no_camera']:
                        if can_use_hidden:
                            self._hidden_screen_sample = None
                        ctx.label(t('game_view.no_camera'))
                        continue
                    native_previous = status.get('retained_presentation')
                    if sample is not None and not self._is_current_game_screen(world, sample, status):
                        native_previous, sample = sample, None
                    previous = native_previous or (hidden_sample if can_use_hidden else None)
                    showing_previous = previous is not None and sample is None
                    if editing and sample is None and not status['error']:
                        pending_images.append((world, status['generation']))
                    if showing_previous:
                        sample = previous
                    elif can_use_hidden:
                        self._hidden_screen_sample = None
                    if sample is None:
                        if status['error']:
                            ctx.label(status['error'])
                        elif editing:
                            ctx.label(status['wait_reason'] or t('game_view.waiting_image'))
                        continue
                    sample_width, sample_height = sample.width, sample.height
                    if showing_previous and native_previous is None:
                        texture = self._engine._game_screen_image(sample)
                    else:
                        # The native binding swaps completed pixels even while this layout is cached.
                        texture = self._engine._game_screen_live_image(world)
                        if not showing_previous:
                            self._screen_extents[world] = (sample_width, sample_height)
                    pad_x, pad_y, draw_w, draw_h = self._preview_rect(sample, cell_w, image_h, zoom)
                    image_x, image_y = x + pad_x, y + label_h + pad_y
                    ctx.set_cursor_pos_x(image_x); ctx.set_cursor_pos_y(image_y)
                    ctx.image(texture,float(draw_w),float(draw_h),0.,0.,1.,1.)
                    if status['error']:
                        ctx.label(status['error'])
                    if showing_previous:
                        continue
                    ctx.set_cursor_pos_x(image_x); ctx.set_cursor_pos_y(image_y)
                    ctx.invisible_button(f'##GameWorldInput{world}',float(draw_w),float(draw_h))
                    rect = (ctx.get_item_rect_min_x(), ctx.get_item_rect_min_y(), float(draw_w), float(draw_h))
                    routes[world] = (rect, sample_width, sample_height, tuple(ctx.get_item_visible_rect()))
                    if ctx.is_item_hovered():
                        hovered = world
                    ctx.record_semantic_item('viewport',f'World {ordinals[world]}',True,
                                             f'{self.window_id}.world.{world}.viewport')
                    if ctx.semantic_capture_enabled:
                        self._record_game_ui_buttons(ctx, world, sample, rect, single_world)
                    if any(ctx.is_item_clicked(button) for button in range(3)):
                        self._world_view.select(world)
                        self._captured_world_id = world
                        clicked = True
            if recovery_required:
                ctx.label(t('editor.status.restore_failed'))
            play_stage = play_view_load_stage(mode)
            stage = play_stage
            if stage is None and editing:
                from infernux.engine.scene_manager import SceneFileManager
                files = SceneFileManager.instance()
                stage = files.editor_load_stage if files else None
                if stage:
                    pending_images.append(('scene', files.last_scene_load.get('path', '')))
            if not stage and pending_images:
                stage = (t('game_view.waiting_image'), None)
            show_scene_activity = self._load_activity_delay.visible(
                () if play_stage else pending_images, _pc()
            )
            if play_stage or (stage and show_scene_activity):
                from .viewport_utils import draw_view_load_progress
                draw_view_load_progress(ctx, start_x, start_y, avail_w, avail_h, stage)
            if self._statistics.visible:
                world = self._world_view.world_id
                right = min(stats_right, ctx.get_window_pos_x() + start_x + avail_w)
                self._statistics.draw(ctx, self._engine.get_native_engine(), world, ordinals.get(world), dpi,
                                      right, ctx.get_window_pos_y() + start_y,
                                      avail_w, avail_h)
        finally:
            ctx.end_child()
        for world in tuple(self._screen_consumers):
            if world not in requested:
                self._release_screen(world)
        self._last_screen_routes = routes
        if self._captured_world_id not in routes:
            self._captured_world_id = 0
        source_world = self._captured_world_id or hovered or self._world_view.world_id
        if not routes:
            Input.set_game_focused(False)
            self._publish_game_routing(native, (), routes)
            Input.set_game_viewport_size(0.,0.)
            native.set_editor_game_viewport((0,0,0,0),(0,0,0,0))
            return
        rect, width, height, _clip = routes[source_world] if source_world in routes else next(iter(routes.values()))
        self._last_game_width, self._last_game_height = width, height
        if self._selected_resolution_idx == self._AUTO_RESOLUTION_INDEX:
            self._auto_resolution = (width, height)
        if single_world and zoom is None:
            self._display_scale = min(rect[2] / width, rect[3] / height)
        self._route_game_input(ctx,width,height,clicked)
        Input.set_game_viewport_origin(rect[0],rect[1])
        Input.set_game_viewport_size(rect[2],rect[3])
        # Cursor confinement retains an enclosing rectangle. Physical hit
        # routing below uses the actual union, excluding gaps/labels/letterbox.
        left = min(value[3][0] for value in routes.values())
        top = min(value[3][1] for value in routes.values())
        right = max(value[3][0]+value[3][2] for value in routes.values())
        bottom = max(value[3][1]+value[3][3] for value in routes.values())
        native.set_editor_game_viewport(rect,(left,top,right-left,bottom-top))
        outputs = []
        for world,state,_error,_display in all_rows:
            if state != 'ready':
                continue
            extent = self._screen_extents.get(world)
            if extent is None:
                status = self._engine._game_screen_status(world)
                extent = (status['width'], status['height'])
            outputs.append((world, *extent))
        self._publish_game_routing(native, outputs, routes)
        if not held:
            self._captured_world_id = 0  # Release sample still uses its original capture tile.

    # ------------------------------------------------------------------
    # Screen-space UI overlay
    # ------------------------------------------------------------------

    def _record_game_ui_buttons(self, ctx, world, sample, rect, single_world):
        """Map screen-space buttons to the currently displayed, interactive World tile."""
        from infernux.lib import _Infernux
        from infernux.ui.enums import RenderMode
        from infernux.ui.ui_canvas import _canvas_metrics

        screen_x, screen_y, screen_w, screen_h = rect
        game_w, game_h = sample.width, sample.height
        sx, sy = screen_w / game_w, screen_h / game_h
        prefix = "game_view.ui_button" if single_world else f"{self.window_id}.world.{world}.ui_button"
        playing = self._is_playing()
        with _Infernux._RuntimeWorldScope(world):
            scenes = runtime_ui_scenes(_SM.instance())
            for canvas in collect_sorted_runtime_canvases(*scenes):
                if (not canvas.enabled or not canvas.game_object.active_in_hierarchy
                        or canvas.render_mode not in (RenderMode.CameraOverlay, RenderMode.ScreenOverlay)
                        or canvas.reference_width < 1 or canvas.reference_height < 1):
                    continue
                scale_x, scale_y, _, logical_w, logical_h = _canvas_metrics(canvas, game_w, game_h)
                for button in canvas._get_elements():
                    if not isinstance(button, UIButton) or not button.enabled:
                        continue
                    owner = button.game_object
                    if owner is None or not owner.active_in_hierarchy:
                        continue
                    x, y, w, h = canvas.pixel_adjust_rect(button.get_rect(logical_w, logical_h), scale_x, scale_y)
                    vx, vy, vw, vh = button._rect_geometry_for_size(w, h).visual_rect
                    left, top = max(0., x + vx), max(0., y + vy)
                    right, bottom = min(game_w, x + vx + vw), min(game_h, y + vy + vh)
                    clip = button.get_effective_clip_rect(logical_w, logical_h)
                    if clip is not None:
                        cx, cy, cw, ch = canvas.pixel_adjust_rect(
                            (clip[0], clip[1], clip[2] - clip[0], clip[3] - clip[1]), scale_x, scale_y)
                        left, top = max(left, cx), max(top, cy)
                        right, bottom = min(right, cx + cw), min(bottom, cy + ch)
                    if right <= left or bottom <= top:
                        continue
                    ctx.record_semantic_rect(
                        "game_ui_button", (button.label or owner.name or "Button").strip() or "Button",
                        screen_x + left * sx, screen_y + top * sy, (right - left) * sx, (bottom - top) * sy,
                        playing and button.is_effectively_interactable() and button.effectively_blocks_raycast(),
                        f"{prefix}.{owner.id}",
                    )

    # ------------------------------------------------------------------
    # UI event processing
    # ------------------------------------------------------------------

    def cancel_runtime_input(self):
        """Settle a Host view close/focus loss at this World's input boundary."""
        with world_pointer_state(self):
            self._reset_pointer_input()

    def process_runtime_input(self):
        """Consume one World's admitted external input sample once."""
        native = _NativeInputManager.instance()
        if not has_view_pointer(self, native):
            return
        with world_pointer_state(self) as pointer:
            pointer.receiving_pointer = True
            if not Input.is_game_focused():
                self._reset_pointer_input()
                return
            target_w, target_h = native._sampled_game_render_size
            if target_w > 0 and target_h > 0:
                self._process_ui_events(int(target_w), int(target_h))

    def _process_ui_events(self, game_w: int, game_h: int, *, mouse_frames=None):
        """Convert Input mouse state to per-canvas pointer events."""
        pointer = self._pointer_state
        frame = Input.frame_index
        if frame == pointer.frame:
            return
        viewport_w, viewport_h = Input.game_viewport_size
        if game_w <= 0 or game_h <= 0 or viewport_w <= 0 or viewport_h <= 0:
            return
        pointer.frame = frame
        from infernux.lib import SceneManager
        scene_manager = SceneManager.instance()
        scene = scene_manager.get_active_scene()
        self._synchronize_input_scene(scene)
        if scene is None:
            self._reset_pointer_input()
            return
        from infernux.engine.runtime_screen_ui import (
            collect_runtime_ui_input_surfaces,
        )
        surfaces = collect_runtime_ui_input_surfaces(*runtime_ui_scenes(scene_manager))
        if not surfaces:
            pointer.ui.reset()
            pointer.time = None

        dispatcher = pointer.mouse
        route_scene_input = Input.is_game_focused()
        dispatch_scene = route_scene_input and dispatcher.needs_scene_hit()
        if not surfaces and not dispatch_scene:
            dispatcher.discard()
            return

        # Mouse position in viewport pixels (relative to game image top-left)
        primary = Input.get_game_mouse_frame_state(0) if mouse_frames is None else mouse_frames[0]
        vp_x, vp_y, scroll_x, scroll_y, mouse_held, mouse_down, mouse_up = primary
        button_state = (mouse_held, mouse_down, mouse_up)
        pick_scene = dispatch_scene and dispatcher.needs_scene_hit_for(button_state)
        if not surfaces and not (pick_scene or mouse_held or mouse_up):
            return
        # Convert viewport pixels → game-resolution pixels
        game_px = vp_x * game_w / viewport_w
        game_py = vp_y * game_h / viewport_h

        camera = _get_native_game_camera(scene)
        from infernux.engine.runtime_screen_ui import map_runtime_ui_pointer
        scene_hit = None
        if surfaces or pick_scene:
            mapped_positions = map_runtime_ui_pointer(
                surfaces, camera, game_px, game_py, game_w, game_h,
                include_scene_hit=pick_scene,
                hover_picker=dispatcher.hover_picker_for(button_state) if pick_scene else None,
            )
            if pick_scene:
                canvas_positions, scene_hit = mapped_positions
            else:
                canvas_positions = mapped_positions
        if surfaces:
            if mouse_frames is None:
                mouse_frames = (primary, Input.get_game_mouse_frame_state(1), Input.get_game_mouse_frame_state(2))
            from infernux.timing import Time
            now = Time.unscaled_time
            dt = Time.unscaled_delta_time if pointer.time is None else now - pointer.time
            pointer.time = now
            pointer.ui.process_pointers(
                surfaces,
                _mouse_pointer_frames(canvas_positions, tuple(state[4:] for state in mouse_frames), (scroll_x, scroll_y)),
                dt,
            )
        # UI dispatch remains authoritative: blocking screen UI suppresses a
        # hidden 3D query, while Canvas-free world UI and ordinary mouse
        # callbacks consume the one shared physical hit snapshot above.
        if not route_scene_input:
            dispatcher.reset()
            return
        if not dispatch_scene:
            dispatcher.discard()
            return
        dispatcher.process(
            camera, (game_px, game_py), (float(game_w), float(game_h)),
            hit=scene_hit,
            button_state=button_state,
        )
