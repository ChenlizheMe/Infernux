"""UIText — a text label UI element (Figma-style properties).

Hierarchy:
    InxComponent → InxUIComponent → InxUIScreenComponent → UIText
"""

from infernux.components import serialized_field, list_field, add_component_menu
from infernux.components.fields import FieldType, get_raw_field_value
from . import ui_font_asset
from .inx_ui_screen_component import InxUIScreenComponent
from .enums import TextAlignH, TextAlignV, TextOverflow, TextResizeMode


_TEXT_MEASURE_FIELDS = frozenset({
    "text", "font", "fallback_fonts", "font_size", "line_height", "letter_spacing",
    "resize_mode", "width", "rich_text",
})


@add_component_menu("UI/Text")
class UIText(InxUIScreenComponent):
    """Figma-style text label rendered with ImGui draw primitives.

    Inherits width and height from InxUIScreenComponent; position and rotation
    come from the GameObject Transform.
    All fields carry ``group`` metadata so the generic inspector renderer
    displays them in collapsible sections automatically.
    """

    # ── Content ──
    text: str = serialized_field(
        default="New Text", tooltip="Display text",
        group="Content", multiline=True,
    )
    rich_text: bool = serialized_field(
        default=False, group="Content",
        tooltip="Parse color (#RRGGBB or #RRGGBBAA), size (pixels or %) and br tags",
    )

    # ── Typography ──
    font = serialized_field(
        default=None, field_type=FieldType.ASSET, asset_type="Font",
        tooltip="Optional imported Font asset (.ttf/.otf)", group="Typography",
    )
    fallback_fonts: list = list_field(
        element_type=FieldType.ASSET, asset_type="Font",
        tooltip="Ordered fallback Font assets (.ttf/.otf)", group="Typography",
    )
    font_size: float = serialized_field(
        default=18.0, tooltip="Font size in canvas pixels",
        group="Typography", range=(4.0, 256.0), slider=False, drag_speed=0.5,
    )
    line_height: float = serialized_field(
        default=1.2, tooltip="Line height multiplier",
        group="Typography", range=(0.5, 5.0), slider=False, drag_speed=0.01,
    )
    letter_spacing: float = serialized_field(
        default=0.0, tooltip="Extra spacing per character in px. Use 0 to preserve the font's CJK/Latin cell alignment.",
        group="Typography", range=(-20.0, 100.0), slider=False, drag_speed=0.1,
    )

    # ── Alignment ──
    text_align_h: TextAlignH = serialized_field(
        default=TextAlignH.Left, tooltip="Horizontal alignment",
        group="Alignment",
    )
    text_align_v: TextAlignV = serialized_field(
        default=TextAlignV.Top, tooltip="Vertical alignment",
        group="Alignment",
    )

    # ── Overflow ──
    overflow: TextOverflow = serialized_field(
        default=TextOverflow.Visible, tooltip="Text overflow mode",
        group="Overflow",
    )

    resize_mode: TextResizeMode = serialized_field(
        default=TextResizeMode.FixedSize,
        tooltip="How the text clipping box resizes with content",
        group="Layout",
    )

    # ── Fill ──
    color: list = serialized_field(
        default=[1.0, 1.0, 1.0, 1.0],
        field_type=FieldType.COLOR,
        hdr=True,
        tooltip="Text color (RGBA)",
        group="Fill",
    )

    def __setattr__(self, name, value):
        if name == "max_visible_characters":
            object.__setattr__(self, name, value)
            return
        if name not in _TEXT_MEASURE_FIELDS:
            super().__setattr__(name, value)
            return
        previous = get_raw_field_value(self, name)
        if type(value) is str and type(previous) is str and value == previous:
            return
        super().__setattr__(name, value)
        if previous != get_raw_field_value(self, name):
            object.__setattr__(self, "_text_layout_key", None)
            if name == 'resize_mode' or self.is_auto_width() or self.is_auto_height():
                from .inx_ui_screen_component import _invalidate_rect_cache, _layout_canvas

                reflow = name == 'resize_mode' or self._local_intrinsic_driver() is None
                _invalidate_rect_cache(layout=reflow, canvas=_layout_canvas(self) if reflow else None)

    def _local_intrinsic_driver(self):
        """Reuse a published self-size driver only when no other UI can reflow."""
        if (type(self) is not UIText or self.rich_text
                or self.__dict__.get('_text_geometry') is not None
                or self.is_fixed_size() or not self._is_independent_screen_leaf()):
            return None
        layout = self.__dict__.get('_native_rect_layout')
        if layout is None:
            return None
        owner = self._try_get_game_object()
        topology = self.__dict__.get('_canvas_ancestor')
        if topology is None or topology[0] is None or topology[1] is None:
            return None
        # Several visuals can share one native rectangle. Cache this membership
        # using the validated scene/component topology, never a geometry query.
        cached = self.__dict__.get('_intrinsic_owner_topology')
        if cached is None or cached[0] is not topology:
            sole_visual = [c for c in owner.get_py_components() if isinstance(c, InxUIScreenComponent)] == [self]
            cached = topology, sole_visual
            self.__dict__['_intrinsic_owner_topology'] = cached
        if not cached[1]:
            return None
        canvas = topology[1]
        transform = self.transform
        target = canvas.__dict__.get('_native_layout_targets', {}).get(owner.id)
        if (target is None or target[0] is not transform or target[1] is not transform
                or target[2] is not layout or layout._driver is not transform
                or canvas.__dict__.get('_native_viewport_driver') is transform):
            return None
        return transform, layout, 1 if self.is_auto_width() else 2

    def _deserialize_fields_document(self, data, **kwargs):
        if isinstance(data, dict):
            data = dict(data)
            data.pop("font_path", None)
            data.pop("fallback_font_paths", None)
        super()._deserialize_fields_document(data, **kwargs)

    def is_auto_width(self) -> bool:
        return self.resize_mode == TextResizeMode.AutoWidth

    def is_auto_height(self) -> bool:
        return self.resize_mode == TextResizeMode.AutoHeight

    def is_fixed_size(self) -> bool:
        return self.resize_mode == TextResizeMode.FixedSize

    def get_wrap_width(self) -> float:
        return 0.0 if self.is_auto_width() else max(1.0, float(self.width))

    def _resolve_text_geometry(self):
        from infernux.lib import TextGeometry

        key = (str(self.text), ui_font_asset.ui_font_signature(self), float(self.font_size),
               float(self.get_wrap_width()), float(self.line_height), float(self.letter_spacing), bool(self.rich_text))
        geometry = self.__dict__.get("_text_geometry")
        if self.__dict__.get("_text_geometry_key") != key:
            font_path, fallbacks = ui_font_asset.ui_font_paths(self)
            arguments = (key[0], key[2], key[3], font_path, key[4], key[5], fallbacks, key[6])
            if geometry is None:
                geometry = TextGeometry(*arguments)
                object.__setattr__(self, "_text_geometry", geometry)
            else:
                geometry.set_layout(*arguments)
            object.__setattr__(self, "_text_geometry_key", key)
        return geometry

    def get_text_layout(self):
        """Return a reusable read-only layout in logical canvas pixels."""
        return self._resolve_text_geometry().layout

    def create_character_buffer(self):
        """Create persistent float32 views for offsets, rotations, scales and vertex colors."""
        return self._resolve_text_geometry().create_character_buffer()

    def set_character_data(self, buffer, layer=None) -> None:
        """Commit one buffer after edits; character state is transient and never serialized."""
        from infernux.lib import TextGeometryLayer
        from .ui_render_revision import mark_runtime_ui_dirty

        self._resolve_text_geometry().set_character_data(
            buffer, TextGeometryLayer.Manual if layer is None else layer,
        )
        mark_runtime_ui_dirty(self)

    def reset_character_data(self, layer=None) -> None:
        from .ui_render_revision import mark_runtime_ui_dirty

        geometry = self.__dict__.get("_text_geometry")
        if geometry is not None:
            geometry.reset_character_data(-1 if layer is None else int(layer))
            mark_runtime_ui_dirty(self)

    @property
    def max_visible_characters(self) -> int:
        geometry = self.__dict__.get("_text_geometry")
        return -1 if geometry is None else geometry.visible_characters

    @max_visible_characters.setter
    def max_visible_characters(self, count: int) -> None:
        from .ui_render_revision import mark_runtime_ui_dirty

        geometry = self._resolve_text_geometry()
        if geometry.visible_characters != count:
            geometry.visible_characters = count
            mark_runtime_ui_dirty(self)

    def prepare_text_layout(self, measure_text, scale: float = 1.0) -> bool:
        """Publish this text's font data before render commands are recorded."""
        changed = self.resolve_text_layout(measure_text, scale, force_measure=True)
        geometry = self.__dict__.get("_text_geometry")
        if geometry is not None:
            geometry.prepare(scale)
        return changed

    def resolve_text_layout(self, measure_text, scale: float = 1.0, *, force_measure: bool = False) -> bool:
        """Resolve intrinsic text size without rewriting authored geometry.

        ``measure_text`` receives the scaled font size and wrap width and must
        return scaled pixel dimensions.  The stored result is normalized back
        into logical canvas pixels, so editor preview zoom and runtime Canvas
        scaling cannot leak into serialized ``width`` / ``height``.

        Returns ``True`` when the effective layout size changed.
        """
        scale = max(1e-6, float(scale))
        wrap_width = self.get_wrap_width()

        key = (
            str(self.text), ui_font_asset.ui_font_signature(self), float(self.font_size),
            float(self.line_height), float(self.letter_spacing),
            float(wrap_width), scale, bool(self.rich_text),
        )
        if not force_measure and getattr(self, "_text_layout_key", None) == key:
            return False

        if self.rich_text:
            layout = self.get_text_layout()
            if not getattr(layout, "glyphs_ready", True):
                return False
            measured_width, measured_height = layout.width * scale, layout.height * scale
        else:
            font_path, fallback_paths = ui_font_asset.ui_font_paths(self)
            raw_text = str(self.text)
            arguments = (
                raw_text,
                max(1.0, float(self.font_size) * scale),
                0.0 if wrap_width <= 0.0 else wrap_width * scale,
                font_path,
                float(self.line_height),
                float(self.letter_spacing) * scale,
            )
            measured_width, measured_height = (
                measure_text(*arguments, fallback_paths)
                if fallback_paths
                else measure_text(*arguments)
            )
            if raw_text and float(measured_width) <= 0.0 and float(measured_height) <= 0.0:
                return False
        resolved = (
            max(1.0, float(measured_width) / scale),
            max(1.0, float(measured_height) / scale),
        )
        if not self.is_auto_width() and not self.is_auto_height():
            object.__setattr__(self, "_text_intrinsic_size", resolved)
            object.__setattr__(self, "_text_layout_key", key)
            return False
        previous_size = self.get_resolved_size()
        object.__setattr__(self, "_text_intrinsic_size", resolved)
        object.__setattr__(self, "_text_layout_key", key)
        effective_size = self.get_resolved_size()
        changed = any(
            abs(float(a) - float(b)) > 0.01
            for a, b in zip(previous_size, effective_size)
        )
        if changed:
            from .inx_ui_screen_component import _invalidate_rect_cache, _layout_canvas

            driver = self._local_intrinsic_driver()
            if driver is None:
                _invalidate_rect_cache(canvas=_layout_canvas(self))
            else:
                from infernux.lib import Vector2
                from .ui_render_revision import mark_runtime_ui_dirty, _mark_hit_policy_dirty

                transform, layout, mask = driver
                layout._drive_size(transform, Vector2(*effective_size), mask)
                _invalidate_rect_cache(layout=False)
                mark_runtime_ui_dirty(self)
                if self.raycast_target:
                    _mark_hit_policy_dirty()
        return changed

    def get_resolved_size(self) -> tuple[float, float]:
        """Return the effective logical box used by layout, draw, and input."""
        width = float(self.width)
        height = float(self.height)
        intrinsic = getattr(self, "_text_intrinsic_size", None)
        if intrinsic is not None:
            if self.is_auto_width():
                width = float(intrinsic[0])
            elif self.is_auto_height():
                height = float(intrinsic[1])
        return width, height

    def _layout_desired_size(self) -> tuple[float, float]:
        width, height = self.get_resolved_size()
        if not self.is_auto_width():
            width = get_raw_field_value(self, 'width')
        if not self.is_auto_height():
            height = get_raw_field_value(self, 'height')
        return (
            self._clamp_layout_extent(width, self.min_width, self.max_width),
            self._clamp_layout_extent(height, self.min_height, self.max_height),
        )

    def is_width_editable(self) -> bool:
        return not self.is_auto_width()

    def is_height_editable(self) -> bool:
        return not self.is_auto_height()
