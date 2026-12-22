"""
viewport_utils — Shared helpers for viewport coordinate conversion.

Both SceneViewPanel and GameViewPanel render an off-screen texture into an
ImGui ``ctx.image()`` widget.  After the image is drawn, they need the same
information:

* The image's screen-space bounding rect (min/max)
* Whether the image is hovered
* A helper to convert absolute mouse position to viewport-local coordinates

This module provides ``ViewportInfo`` and ``capture_viewport_info()`` to
eliminate that duplication.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from infernux.lib import InxGUIContext


class ViewActivityDelay:
    """Keep short preparation steps quiet without changing their readiness."""

    def __init__(self, delay: float = 0.2):
        self.delay = float(delay)
        self._pending_since = {}

    def visible(self, pending_keys, now: float) -> bool:
        previous = self._pending_since
        self._pending_since = {key: previous.get(key, now) for key in pending_keys}
        return any(now - started >= self.delay for started in self._pending_since.values())


@dataclass(slots=True)
class ViewportInfo:
    """Snapshot of a viewport's screen-space state after ``ctx.image()``."""

    # Screen-space bounding rect of the rendered image
    image_min_x: float = 0.0
    image_min_y: float = 0.0
    image_max_x: float = 0.0
    image_max_y: float = 0.0

    # Whether the image widget is hovered
    is_hovered: bool = False

    # ------------------------------------------------------------------
    # Derived helpers
    # ------------------------------------------------------------------

    @property
    def width(self) -> float:
        return self.image_max_x - self.image_min_x

    @property
    def height(self) -> float:
        return self.image_max_y - self.image_min_y

    def mouse_local(self, ctx: InxGUIContext) -> Tuple[float, float]:
        """Return mouse position relative to the image top-left corner.

        Coordinates may be negative or exceed ``(width, height)`` when the
        cursor is outside the viewport.
        """
        return (
            ctx.get_mouse_pos_x() - self.image_min_x,
            ctx.get_mouse_pos_y() - self.image_min_y,
        )

    def is_mouse_inside(self, ctx: InxGUIContext) -> bool:
        """Return ``True`` if the mouse is within the image bounds."""
        lx, ly = self.mouse_local(ctx)
        return 0 <= lx <= self.width and 0 <= ly <= self.height


def capture_viewport_info(ctx: InxGUIContext) -> ViewportInfo:
    """Capture viewport metrics immediately after a ``ctx.image()`` call.

    Must be called right after ``ctx.image(...)`` so that
    ``get_item_rect_*`` and ``is_item_hovered`` refer to that image widget.

    Returns:
        A ``ViewportInfo`` populated with the image's screen rect and hover
        state.
    """
    return ViewportInfo(
        image_min_x=ctx.get_item_rect_min_x(),
        image_min_y=ctx.get_item_rect_min_y(),
        image_max_x=ctx.get_item_rect_max_x(),
        image_max_y=ctx.get_item_rect_max_y(),
        is_hovered=ctx.is_item_hovered(),
    )


def play_view_load_stage(mode, *, waiting_for_first_frame=False):
    """Report Play preparation independently of scene and background work."""
    from infernux.engine.deferred_task import DeferredTaskRunner
    from infernux.engine.i18n import t
    from infernux.engine.play_mode import PlayModeState
    from .engine_status import EngineStatus

    entering = mode is PlayModeState.ENTERING or (
        mode is PlayModeState.EDIT
        and DeferredTaskRunner.instance().active_task_name == "Enter Play Mode"
    )
    if entering:
        _, progress, _ = EngineStatus.get(source="play_transition")
        return t("editor.status.play_loading"), progress if progress >= 0.0 else None
    if waiting_for_first_frame and mode in (PlayModeState.PLAYING, PlayModeState.PAUSED):
        return t("editor.status.play_loading"), None
    return None


def draw_view_load_progress(ctx, x, y, width, height, stage):
    from .dpi import editor_dpi_scale
    from .editor_modal import render_editor_activity_card
    from .theme import ImGuiCol, ImGuiWindowFlags, Theme

    title, fraction = stage
    dpi = editor_dpi_scale(ctx)
    card_width = min(360.0 * dpi, width - 24.0 * dpi)
    card_height = 68.0 * dpi
    if card_width < 140.0 * dpi or height < card_height:
        return
    old_x, old_y = ctx.get_cursor_pos_x(), ctx.get_cursor_pos_y()
    ctx.set_cursor_pos_x(x + (width - card_width) * 0.5)
    ctx.set_cursor_pos_y(y + (height - card_height) * 0.5)
    ctx.push_style_color(ImGuiCol.ChildBg, *Theme.POPUP_BG)
    visible = ctx.begin_child('##SceneRenderProgress', card_width, card_height, True,
                              ImGuiWindowFlags.NoInputs | ImGuiWindowFlags.NoScrollbar, True)
    try:
        if visible:
            render_editor_activity_card(ctx, title, fraction, height=18.0)
            ctx.record_semantic_item('progress', title, False, 'editor.scene_load_progress')
    finally:
        ctx.end_child()
        ctx.pop_style_color(1)
        ctx.set_cursor_pos_x(old_x)
        ctx.set_cursor_pos_y(old_y)
        # The saved cursor includes the previous item's trailing spacing.
        # Register that position with the parent after drawing the overlay.
        ctx.dummy(0.0, 0.0)
