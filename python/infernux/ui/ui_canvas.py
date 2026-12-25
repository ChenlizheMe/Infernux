"""UICanvas — root container for screen-space UI elements.

A UICanvas is attached to a GameObject in the Hierarchy.
UI elements (UIText, etc.) are children of the Canvas's GameObject.
The Canvas owns layout configuration and input geometry. Runtime submission
builds GPU UI commands; the UI Editor previews the same logical layout.

The canvas defines a *design* reference resolution (default 1920×1080).
At runtime the Game View scales from design resolution to actual viewport
size so that all positions, sizes and font sizes adapt proportionally.

Hierarchy:
    InxComponent → InxUIComponent → UICanvas
"""

import math
from numbers import Integral

from infernux.components import (
    disallow_multiple,
    add_component_menu,
    serialized_field,
    int_field,
    GameObjectRef,
)
from infernux.components.fields import FieldType
from .inx_ui_component import InxUIComponent
from .inx_ui_screen_component import is_ui_screen_component
from .ui_canvas_utils import _is_uicanvas_component
from .enums import RenderMode, UIScaleMode, ScreenMatchMode
from .ui_render_revision import is_unchanged_ui_value, mark_runtime_ui_dirty


def _canvas_metrics(canvas, width: float, height: float) -> tuple[float, float, float, float, float]:
    """Resolve raster scale and logical size from one CanvasScaler evaluation."""
    scale_x, scale_y, text_scale = canvas.compute_scale(width, height)
    logical_width = max(1.0, float(width) / max(scale_x, 1e-6))
    logical_height = max(1.0, float(height) / max(scale_y, 1e-6))
    return scale_x, scale_y, text_scale, logical_width, logical_height


@disallow_multiple
@add_component_menu("UI/Canvas")
class UICanvas(InxUIComponent):
    """Screen-space UI canvas.

    reference_width / reference_height are the *design* reference resolution.
    They are user-editable and default to 1920×1080.  At runtime the Game
    View overlay scales all element positions, sizes and font sizes
    proportionally from this reference to the actual viewport.

    The owner's Transform (and its ancestors) never changes screen geometry.
    Child controls keep their own local layout positions and rotations.

    Attributes:
        render_mode: ScreenOverlay or CameraOverlay.
        sort_order: Rendering order (lower draws first).
        target_camera: Camera GameObject reference (CameraOverlay mode only).
        target_camera_id: Runtime ID access to the camera reference.
    """

    render_mode: RenderMode = serialized_field(default=RenderMode.ScreenOverlay)

    def rebuild_layout(self, canvas_width=None, canvas_height=None):
        """Publish this canvas's resolved layout into native rectangle channels."""
        from ._layout_driver import rebuild_canvas
        return rebuild_canvas(self, self._get_elements(), canvas_width, canvas_height, force=True)

    def _prepare_native_layout(self, measure_text, width, height, text_scale):
        from ._layout_driver import rebuild_canvas, release_layout
        from .ui_frame import UIFrame
        from .enums import UILayoutDirection
        if not self.enabled or not self.game_object.active_in_hierarchy:
            return release_layout(self, canvas=self)
        elements = self._get_elements()
        if self.__dict__.get('_layout_frame_members') is not elements:
            self._layout_frames = tuple(element for element in elements if isinstance(element, UIFrame))
            self._layout_rect_member = next((element for element in elements
                                             if '_native_rect_layout' in element.__dict__), None)
            self._layout_frame_members = elements
        member = self.__dict__.get('_layout_rect_member')
        if member is not None and '_native_rect_layout' not in member.__dict__:
            # Preview can remove a temporary rectangle without changing ancestry.
            member = next((element for element in elements if '_native_rect_layout' in element.__dict__), None)
            self._layout_rect_member = member
        if member is None:
            if not any(frame.layout_direction != UILayoutDirection.None_ for frame in self._layout_frames):
                return False
        return rebuild_canvas(self, elements, width, height, measure_text=measure_text, text_scale=text_scale)

    def on_disable(self):
        from ._layout_driver import release_layout
        release_layout(self, canvas=self)

    sort_order: int = int_field(0, range=(-1000, 1000), tooltip="Render order (lower = earlier)")
    target_camera: GameObjectRef = serialized_field(
        default=None,
        field_type=FieldType.GAME_OBJECT,
        required_component="Camera",
        tooltip="Camera GameObject for CameraOverlay mode",
    )

    @property
    def target_camera_id(self) -> int:
        """Runtime ID view of the serialized camera reference."""
        reference = type(self).target_camera.get_raw(self)
        return int(reference.persistent_id) if reference is not None else 0

    @target_camera_id.setter
    def target_camera_id(self, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError("Canvas target_camera_id must be an integer runtime ID")
        if value < 0:
            raise ValueError("Canvas target_camera_id must not be negative")
        self.target_camera = GameObjectRef(persistent_id=int(value)) if value else None

    # Design reference resolution (serialized, user-editable)
    reference_width: int = int_field(1920, range=(1, 8192), tooltip="Design reference width", slider=False)
    reference_height: int = int_field(1080, range=(1, 8192), tooltip="Design reference height", slider=False)

    # ── Canvas Scaler (Unity-aligned) ──
    ui_scale_mode: UIScaleMode = serialized_field(
        default=UIScaleMode.ScaleWithScreenSize,
        tooltip="How the canvas scales UI elements",
    )
    screen_match_mode: ScreenMatchMode = serialized_field(
        default=ScreenMatchMode.MatchWidthOrHeight,
        tooltip="How to blend width/height matching when using ScaleWithScreenSize",
    )
    match_width_or_height: float = serialized_field(
        default=0.5, range=(0.0, 1.0),
        tooltip="0 = match width, 1 = match height, 0.5 = blend both",
        slider=True,
    )
    pixel_perfect: bool = serialized_field(
        default=False,
        tooltip="Round positions to nearest pixel for crisp rendering",
    )
    reference_pixels_per_unit: float = serialized_field(
        default=100.0, range=(1.0, 10000.0),
        tooltip="Pixels per unit for sprites in the canvas",
        slider=False,
    )

    @staticmethod
    def _publish_canvas_membership_change() -> None:
        from .ui_canvas_utils import invalidate_canvas_cache

        invalidate_canvas_cache()

    def _set_game_object(self, game_object):
        super()._set_game_object(game_object)
        from ._rect_transform import _bind_canvas
        # Canvas is a native layout boundary even before its first child binds.
        # Reparenting an existing rectangle must resolve this frame immediately.
        _bind_canvas(self)
        # Rebinding the same owner after a Scene move changes world membership.
        # Publish at that lifecycle boundary, not through per-frame polling.
        self._publish_canvas_membership_change()

    def _invalidate_native_binding(self, *, release_fields: bool = True):
        was_bound = self.__dict__.get("_game_object") is not None
        super()._invalidate_native_binding(release_fields=release_fields)
        if was_bound:
            self._publish_canvas_membership_change()

    def _call_on_destroy(self):
        was_bound = self.__dict__.get("_game_object") is not None
        from ._layout_driver import release_layout
        release_layout(self)
        super()._call_on_destroy()
        if was_bound:
            self._publish_canvas_membership_change()

    def __setattr__(self, name, value):
        unchanged = is_unchanged_ui_value(self, name, value)
        super().__setattr__(name, value)
        if not name.startswith("_") and not unchanged:
            owner = self._try_get_game_object()
            # Scene preflight deserializes detached components. Attaching a
            # Canvas publishes its fields and membership to the owning scene.
            if owner is None:
                return
            if name in ('reference_width', 'reference_height') and owner.transform._has_rect_layout:
                from ._rect_transform import _bind_canvas
                _bind_canvas(self)
            mark_runtime_ui_dirty()
            if name == "sort_order":
                self._publish_canvas_membership_change()

    # ------------------------------------------------------------------
    # Scaling helpers (Unity CanvasScaler-aligned)
    # ------------------------------------------------------------------

    def compute_scale(self, screen_w: float, screen_h: float) -> tuple:
        """Compute (scale_x, scale_y, text_scale) for the given screen size.

        Mirrors Unity's CanvasScaler behaviour for the three supported
        ``UIScaleMode`` values.

        Returns:
            (scale_x, scale_y, text_scale) where text_scale is used for
            proportional font-size scaling.
        """
        ref_w = max(1.0, float(self.reference_width))
        ref_h = max(1.0, float(self.reference_height))
        if screen_w < 1 or screen_h < 1:
            return 1.0, 1.0, 1.0

        mode = self.ui_scale_mode

        if mode == UIScaleMode.ConstantPixelSize:
            return 1.0, 1.0, 1.0

        if mode == UIScaleMode.ConstantPhysicalSize:
            # Future: factor in DPI. For now, same as ConstantPixelSize.
            return 1.0, 1.0, 1.0

        # ScaleWithScreenSize
        log_w = math.log2(screen_w / ref_w)
        log_h = math.log2(screen_h / ref_h)

        match_mode = self.screen_match_mode

        if match_mode == ScreenMatchMode.MatchWidthOrHeight:
            match_val = max(0.0, min(1.0, float(self.match_width_or_height)))
            log_blend = log_w * (1.0 - match_val) + log_h * match_val
            scale = 2.0 ** log_blend
        elif match_mode == ScreenMatchMode.Expand:
            scale = min(screen_w / ref_w, screen_h / ref_h)
        elif match_mode == ScreenMatchMode.Shrink:
            scale = max(screen_w / ref_w, screen_h / ref_h)
        else:
            scale = min(screen_w / ref_w, screen_h / ref_h)

        return scale, scale, scale

    def compute_logical_size(self, screen_w: float, screen_h: float) -> tuple:
        """Return the live Canvas rect in logical canvas pixels.

        The reference resolution selects the CanvasScaler scale factor; it is
        not a fixed rectangle that should be centered and cropped. Anchors
        resolve against the current screen divided by that scale.
        """
        return _canvas_metrics(self, screen_w, screen_h)[3:]

    def pixel_adjust_rect(self, rect, scale_x: float, scale_y: float) -> tuple:
        """Project a logical rect to render pixels, snapping its edges when enabled.

        Pixel alignment changes drawing geometry, never CanvasScaler scale or
        authored layout and pointer coordinates.
        """
        x, y, width, height = rect
        edges = (x * scale_x, y * scale_y, (x + width) * scale_x, (y + height) * scale_y)
        left, top, right, bottom = map(round, edges) if self.pixel_perfect else edges
        return left, top, right - left, bottom - top

    # ------------------------------------------------------------------
    # Cached element list (invalidated when hierarchy changes)
    # ------------------------------------------------------------------
    _cached_elements: tuple = None
    _cached_elements_version: int = -1
    _cached_elements_revision: int = 0
    _input_logical_size: tuple[float, float] | None = None

    def set_input_logical_size(self, width: float, height: float) -> None:
        """Publish the layout extent used by the current pointer snapshot."""
        self._input_logical_size = (max(1.0, float(width)), max(1.0, float(height)))

    @property
    def input_logical_size(self) -> tuple[float, float]:
        if self._input_logical_size is not None:
            return self._input_logical_size
        return float(self.reference_width), float(self.reference_height)

    def invalidate_element_cache(self):
        """Mark the cached element list as stale.

        Called automatically when structure_version changes.
        Also call manually after hierarchy changes (add/remove children).
        """
        self._cached_elements = None

    def _get_elements(self):
        """Inspect structural edits without invalidating unchanged UI snapshots."""
        go = self.game_object
        if self.__dict__.get('_elements_owner') is not go:
            from infernux.lib import _Infernux

            self._element_dependencies = _Infernux._UIHierarchyDependencies(go)
            self._elements_owner = go
            self._cached_elements = None
        version = self._element_dependencies.poll()
        if self._cached_elements is not None and version == self._cached_elements_version:
            return self._cached_elements
        topology = self._element_dependencies.topology_revision
        if self._cached_elements is None or topology != self.__dict__.get('_elements_topology'):
            self._cached_elements = tuple(self.iter_ui_elements())
            self._elements_topology = topology
            self._cached_elements_revision += 1
            from .inx_ui_screen_component import _invalidate_rect_cache

            _invalidate_rect_cache(canvas=self)
        else:
            from .inx_ui_screen_component import _invalidate_rect_cache
            from .ui_render_revision import _invalidate_ui_command_groups

            # Visibility and enablement retain membership. Only an affected
            # branch needs new commands.
            _invalidate_rect_cache(layout=False)
            mark_runtime_ui_dirty(self)
            pending = list(self._element_dependencies.policy_changes)
            visited = set()
            while pending:
                owner = pending.pop()
                if owner in visited:
                    continue
                visited.add(owner)
                for component in owner.get_py_components():
                    _invalidate_ui_command_groups(component)
                pending.extend(owner.get_children())
        self._cached_elements_version = version
        return self._cached_elements

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def iter_ui_elements(self):
        """Yield this canvas's screen-space UI components (depth-first).

        Nested child canvases define their own rendering and input islands, so
        their subtrees must not be folded into the parent canvas. This matches
        Unity-style nested canvas semantics where each canvas owns its own draw
        list and render mode.
        """
        go = self.game_object
        if go is None:
            return

        for comp in go.get_py_components():
            if is_ui_screen_component(comp):
                yield comp
        yield from self._walk_children(go)

    def _walk_children(self, parent):
        # Each element crosses the generator boundary once, even in a deep layout.
        # Preserve sibling order for both drawing and reverse-order hit testing.
        pending = list(reversed(parent.get_children()))
        while pending:
            child = pending.pop()
            components = child.get_py_components()
            if any(_is_uicanvas_component(comp, UICanvas) for comp in components):
                continue
            for comp in components:
                if is_ui_screen_component(comp):
                    yield comp
            children = child.get_children()
            if children:
                pending.extend(reversed(children))

    def raycast(
        self,
        canvas_x: float,
        canvas_y: float,
        tolerance: float = 0.0,
        layout_width: float | None = None,
        layout_height: float | None = None,
    ):
        """Return the front-most element hit at (canvas_x, canvas_y), or None.

        Iterates children in reverse depth-first order (last drawn = top).
        Only elements with ``raycast_target = True`` participate.
        Uses AABB pre-rejection before the full rotated hit-test.
        """
        return next(self._raycast_hits(canvas_x, canvas_y, tolerance, layout_width, layout_height), None)

    def raycast_all(
        self,
        canvas_x: float,
        canvas_y: float,
        tolerance: float = 0.0,
        layout_width: float | None = None,
        layout_height: float | None = None,
    ):
        """Return all elements hit at (canvas_x, canvas_y), front-to-back order."""
        return list(self._raycast_hits(canvas_x, canvas_y, tolerance, layout_width, layout_height))

    def _raycast_hits(self, canvas_x, canvas_y, tolerance, layout_width, layout_height):
        if (layout_width is None) != (layout_height is None):
            raise ValueError("layout_width and layout_height must be provided together")
        ref_w, ref_h = (
            self.input_logical_size
            if layout_width is None
            else (max(1.0, float(layout_width)), max(1.0, float(layout_height)))
        )
        if not (0 <= canvas_x < ref_w and 0 <= canvas_y < ref_h):
            return
        for elem, left, top, right, bottom, clip in self._hit_candidates(ref_w, ref_h):
            if not (left - tolerance <= canvas_x <= right + tolerance
                    and top - tolerance <= canvas_y <= bottom + tolerance):
                continue
            if clip is not None and not (clip[0] <= canvas_x <= clip[2] and clip[1] <= canvas_y <= clip[3]):
                continue
            # Preserve custom control hit shapes; only broad-phase candidates
            # enter Python geometry/field access, not every decorative sibling.
            if elem.contains_point(canvas_x, canvas_y, ref_w, ref_h, tolerance):
                yield elem

    def _hit_candidates(self, ref_w, ref_h):
        """Retain broad-phase bounds until topology, pose, layout or policy changes."""
        from .ui_transform_dependencies import create_ui_transform_dependencies
        from .inx_ui_screen_component import clear_rect_cache, _get_layout_revision
        from .ui_render_revision import _get_hit_policy_revision

        elements = self._get_elements()
        if not elements:
            return ()
        owner = self.game_object
        scene = owner.scene
        policy = _get_hit_policy_revision()
        topology = (owner, scene.world_id, self._cached_elements_revision,
                    scene.temporal_discontinuity_revision, id(elements), policy)
        if self.__dict__.get('_hit_topology') != topology:
            self._hit_elements = tuple(element for element in elements if element.raycast_target)
            tracked = {}
            for element in self._hit_elements:
                go = element.game_object
                tracked[go.id] = go
                for ancestor in element._layout_ancestors():
                    tracked.setdefault(ancestor.id, ancestor)
            self._hit_geometry = create_ui_transform_dependencies(list(tracked.values()), [])
            self._hit_topology = topology
            self._hit_pose = None
            self._hit_key = None
        pose = self._hit_geometry.poll()
        if pose != self._hit_pose:
            # A child's cached rect depends on its UI ancestors too, not just
            # its own local Transform signature.
            clear_rect_cache((id(self), pose))
            self._hit_pose = pose
        key = (pose, policy, self._cached_elements_version, _get_layout_revision(), ref_w, ref_h)
        if self._hit_key != key:
            candidates = []
            for element in reversed(self._hit_elements):
                if (not element.game_object.active_in_hierarchy or not element.enabled
                        or not element.effectively_blocks_raycast()):
                    continue
                x, y, width, height = element.get_visual_rect(ref_w, ref_h)
                clip = element.get_effective_clip_rect(ref_w, ref_h)
                candidates.append((element, x, y, x + width, y + height, clip))
            self._hit_candidates_cache = tuple(candidates)
            self._hit_key = key
        return self._hit_candidates_cache
