"""InxUIScreenComponent — base for 2D screen-space UI elements.

Provides anchor-aware position, size, and appearance data for screen UI.

Hierarchy:
    InxComponent → InxUIComponent → InxUIScreenComponent
"""

import math

from infernux.components import DrivenTransformProperties, GameObjectRef, serialized_field
from infernux.components.fields import FieldType
from .inx_ui_component import InxUIComponent
from .enums import ScreenAlignH, ScreenAlignV, UILayoutDirection, UILayoutPosition, UILayoutSizing
from .ui_render_revision import is_unchanged_ui_value, mark_runtime_ui_dirty
from .ui_canvas_utils import _find_nearest_canvas, canvas_membership_revision, scene_canvas_cache_key
from infernux.lib import Vector2
from ._rect_transform import RectProperty, bind_rect, rect_field

# Rect cache — avoids repeated hierarchy walks and serialized-field reads.
# Runtime callers retain it until hierarchy or geometry changes; editor tools
# may still provide a unique token when they need frame-local invalidation.
_rect_cache: dict = {}
_rect_cache_frame = None
_rect_cache_revision = 0
_shared_layout_revision = 0

# Canvas-free UI is authored in logical pixels and converted by one engine
# convention. This is not an authored surface or a per-object setting.
WORLD_UI_PIXELS_PER_UNIT = 100.0


def _world_ui_pose_matrix(transform):
    position, rotation = transform.position, transform.rotation
    x, y, z, w = float(rotation.x), float(rotation.y), float(rotation.z), float(rotation.w)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return [
        1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy), 0.0,
        2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx), 0.0,
        2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy), 0.0,
        float(position.x), float(position.y), float(position.z), 1.0,
    ]


def clear_rect_cache(frame_id=0) -> None:
    """Clear cached rectangles when the caller's invalidation token changes."""
    global _rect_cache_frame
    if frame_id != _rect_cache_frame:
        _rect_cache.clear()
        _rect_cache_frame = frame_id


def _invalidate_rect_cache(*, layout: bool = True, canvas=None) -> None:
    """Publish a layout edit at its Canvas boundary when the owner is known."""
    global _rect_cache_revision, _shared_layout_revision
    _rect_cache.clear()
    if layout:
        _rect_cache_revision += 1
        if canvas is None:
            _shared_layout_revision += 1
        else:
            state = canvas.__dict__
            state['_canvas_layout_revision'] = state.get('_canvas_layout_revision', 0) + 1


def _get_layout_revision() -> int:
    """Include measured text sizes in consumers of the resolved UI geometry."""
    return _rect_cache_revision


def _get_canvas_layout_revision(canvas):
    return _shared_layout_revision, canvas.__dict__.get('_canvas_layout_revision', 0)


def _layout_canvas(element):
    get_canvas = element.get_canvas
    if (getattr(get_canvas, '__func__', None) is InxUIScreenComponent.get_canvas
            and getattr(element._canvas_for_owner, '__func__', None) is InxUIScreenComponent._canvas_for_owner):
        return get_canvas()
    return None


class InxUIScreenComponent(InxUIComponent):
    """2D screen-space UI element with a canvas-pixel rectangle.

    Position and rotation are owned exclusively by the GameObject Transform.
    Logical size and pivot declarations bind to the shared native rectangle
    when anchored layout is used.
    """

    def _prepare_native_rect_layout(self):
        """Materialize a parent frame when an existing UI branch is reparented."""
        return bind_rect(self)

    _hide_transform_: bool = False
    _driven_transform_properties_ = DrivenTransformProperties.SCALE
    _GEOMETRY_FIELDS = frozenset({
        "align_h", "align_v", "width", "height", "pivot",
        "layout_position", "width_sizing", "height_sizing", "min_width",
        "min_height", "max_width", "max_height", "layout_weight",
        "anchor_min", "anchor_max", "size_delta", "anchored_position", "anchored_position3d", "offset_min", "offset_max",
    })
    _HIT_POLICY_FIELDS = frozenset({"raycast_target", "clip_content"})

    def __init_subclass__(cls, **kwargs):
        # Changing a widget's authored defaults must retain rectangle ownership.
        from ._rect_transform import RectField
        from infernux.components.fields import SerializedFieldDescriptor
        for name in ('width', 'height', 'pivot'):
            declaration = cls.__dict__.get(name)
            if type(declaration) in (int, float) or isinstance(declaration, Vector2):
                declaration = serialized_field(default=declaration)
            if isinstance(declaration, SerializedFieldDescriptor) and not isinstance(declaration, RectField):
                descriptor = rect_field(declaration)
                descriptor.__set_name__(cls, name)
                setattr(cls, name, descriptor)
        super().__init_subclass__(**kwargs)

    def __setattr__(self, name, value):
        if name in {"x", "y", "rotation"}:
            raise AttributeError(
                f"{type(self).__name__}.{name} was removed; use the GameObject Transform"
            )
        if name.startswith("_"):
            super().__setattr__(name, value)
            return
        if is_unchanged_ui_value(self, name, value):
            return
        super().__setattr__(name, value)
        if name == "opacity":
            mark_runtime_ui_dirty(self, alpha_only=True)
            return
        if name in ("text", "color", "letter_spacing"):
            mark_runtime_ui_dirty(self)
            return
        if name in ('align_h', 'align_v') and '_native_rect_layout' in self.__dict__:
            layout = self.__dict__['_native_rect_layout']
            position = self.transform.local_position
            minimum, maximum = layout.anchor_min, layout.anchor_max
            if name == 'align_h':
                minimum.x = maximum.x = {ScreenAlignH.Left: 0., ScreenAlignH.Center: .5, ScreenAlignH.Right: 1.}[value]
            else:
                minimum.y = maximum.y = {ScreenAlignV.Top: 1., ScreenAlignV.Center: .5, ScreenAlignV.Bottom: 0.}[value]
            layout.anchor_min, layout.anchor_max = minimum, maximum
            self.transform.local_position = position
        mark_runtime_ui_dirty(
            self,
            binding=name in ("material", "text_material", "texture", "background_texture"),
            subtree=name == "clip_content",
        )
        if name in self._GEOMETRY_FIELDS:
            isolated_geometry = (
                name in ("width", "height", "anchored_position", "anchored_position3d")
                and self._is_independent_screen_leaf()
            )
            _invalidate_rect_cache(layout=not isolated_geometry,
                                   canvas=None if isolated_geometry else _layout_canvas(self))
            if isolated_geometry and name in ("width", "height") and self.raycast_target:
                from .ui_render_revision import _mark_hit_policy_dirty

                _mark_hit_policy_dirty()
        if name in self._HIT_POLICY_FIELDS:
            from .ui_render_revision import _mark_hit_policy_dirty

            _mark_hit_policy_dirty()

    align_h: ScreenAlignH = serialized_field(default=ScreenAlignH.Left, tooltip="Horizontal anchor", group="Position")
    align_v: ScreenAlignV = serialized_field(default=ScreenAlignV.Top, tooltip="Vertical anchor", group="Position")
    mirror_x: bool = serialized_field(default=False, tooltip="Mirror horizontally", group="Position")
    mirror_y: bool = serialized_field(default=False, tooltip="Mirror vertically", group="Position")

    width: float = rect_field(serialized_field(default=160.0, tooltip="Width in canvas pixels", group="Layout"))
    height: float = rect_field(serialized_field(default=40.0, tooltip="Height in canvas pixels", group="Layout"))
    pivot: Vector2 = rect_field(serialized_field(default=Vector2(.5, .5), display_name_key="ui_comp.pivot", group="Layout"))
    anchor_min = RectProperty()
    anchor_max = RectProperty()
    size_delta = RectProperty()
    anchored_position = RectProperty()
    anchored_position3d = RectProperty()
    offset_min = RectProperty()
    offset_max = RectProperty()

    @property
    def rect_transform(self):
        """The native rectangle shared by every visual on this GameObject."""
        return bind_rect(self)

    def _set_game_object(self, game_object):
        self.__dict__.pop('_native_rect_layout', None)
        super()._set_game_object(game_object)
        if game_object is not None and game_object.transform._has_rect_layout:
            self.__dict__['_native_rect_layout'] = game_object.transform._rect_layout
    lock_aspect_ratio: bool = serialized_field(default=False, tooltip="Preserve width/height ratio while resizing", group="Layout")
    layout_position: UILayoutPosition = serialized_field(
        default=UILayoutPosition.Flow, tooltip="Participate in parent auto layout or use x/y", group="Layout"
    )
    width_sizing: UILayoutSizing = serialized_field(
        default=UILayoutSizing.Fixed, tooltip="Fixed, content-hugging, or fill width", group="Layout"
    )
    height_sizing: UILayoutSizing = serialized_field(
        default=UILayoutSizing.Fixed, tooltip="Fixed, content-hugging, or fill height", group="Layout"
    )
    min_width: float = serialized_field(default=0.0, range=(0.0, 100000.0), group="Layout")
    min_height: float = serialized_field(default=0.0, range=(0.0, 100000.0), group="Layout")
    max_width: float = serialized_field(default=0.0, range=(0.0, 100000.0), tooltip="0 means unlimited", group="Layout")
    max_height: float = serialized_field(default=0.0, range=(0.0, 100000.0), tooltip="0 means unlimited", group="Layout")
    layout_weight: float = serialized_field(default=1.0, range=(0.001, 1000.0), group="Layout")
    opacity: float = serialized_field(default=1.0, range=(0.0, 1.0), tooltip="Element opacity", group="Appearance", slider=True)
    corner_radius: float = serialized_field(default=0.0, range=(0.0, 1000.0), tooltip="Corner radius in canvas pixels", group="Appearance")
    material = serialized_field(
        default=None,
        field_type=FieldType.MATERIAL,
        tooltip="Material used by this UI element; empty uses the engine UI material",
        group="Appearance",
    )

    # ── Interaction ──
    raycast_target: bool = serialized_field(default=True, tooltip="Receive pointer events", group="Interaction")
    world_always_on_top: bool = serialized_field(
        default=False,
        tooltip="World UI only: draw and receive pointers over scene occluders",
        group="World UI",
    )
    world_ignored_occluder: GameObjectRef = serialized_field(
        default=None,
        field_type=FieldType.GAME_OBJECT,
        tooltip=("World UI only: exclude this GameObject's renderer depth; pointer input "
                 "ignores only this GameObject's Physics collider hits. Other occluders remain."),
        group="World UI",
    )
    world_billboard: bool = serialized_field(
        default=False, tooltip="World UI only: face the Game Camera", group="World UI",
    )
    world_constant_screen_size: bool = serialized_field(
        default=False,
        tooltip="World UI only: keep logical pixel and text size constant on screen",
        group="World UI",
    )

    def _layout_reference(self):
        """Return the authored reference and parent rect for this UI element."""
        canvas = self.get_canvas()
        if canvas is not None:
            width = max(1.0, float(canvas.reference_width))
            height = max(1.0, float(canvas.reference_height))
            return width, height, self._get_parent_world_rect(width, height), 1.0
        parent = self._get_parent_ui_component()
        if parent is None:
            width = max(1.0, float(self.width))
            height = max(1.0, float(self.height))
        else:
            width = max(1.0, float(parent.width))
            height = max(1.0, float(parent.height))
        return width, height, (0.0, 0.0, width, height), WORLD_UI_PIXELS_PER_UNIT

    def _layout_offset(self, reference_width=None, reference_height=None) -> tuple[float, float]:
        game_object = self._try_get_game_object()
        if game_object is None:
            raise RuntimeError("UI layout requires an attached GameObject Transform")
        world_space = self.is_world_space()
        if world_space and self._get_parent_ui_component() is None:
            return 0.0, 0.0
        position = game_object.transform.local_position
        units = 1.0
        if world_space:
            units = WORLD_UI_PIXELS_PER_UNIT
        ref_width = float(reference_width if reference_width is not None else self.width)
        ref_height = float(reference_height if reference_height is not None else self.height)
        anchor_x, anchor_y = self._anchor_origin(ref_width, ref_height)
        pivot = self.pivot
        parent_pivot_x, parent_pivot_y = self._effective_parent_pivot()
        return (
            ref_width * parent_pivot_x + float(position.x) * units - float(self.width) * pivot.x - anchor_x,
            ref_height * (1 - parent_pivot_y) - float(position.y) * units - float(self.height) * (1 - pivot.y) - anchor_y,
        )

    def _set_layout_rect_origin(self, rect_x: float, rect_y: float,
                                canvas_width: float, canvas_height: float) -> None:
        """Move the authoritative Transform so the UI rect starts at x/y."""
        game_object = self._try_get_game_object()
        if game_object is None:
            raise RuntimeError("UI layout edits require an attached GameObject Transform")
        if self.is_world_space() and self._get_parent_ui_component() is None:
            raise RuntimeError("World UI position is authored through its GameObject Transform")
        position = self._local_position_for_rect_origin(
            rect_x, rect_y, canvas_width, canvas_height
        )
        current = game_object.transform.local_position
        if position.x == current.x and position.y == current.y and position.z == current.z:
            return
        game_object.transform.local_position = position
        _invalidate_rect_cache(layout=False)
        mark_runtime_ui_dirty(self, subtree=True)

    def _local_position_for_rect_origin(self, rect_x: float, rect_y: float,
                                        canvas_width: float, canvas_height: float):
        """Resolve a layout rect origin into the one native Transform position."""
        game_object = self._try_get_game_object()
        if game_object is None or (
            self.is_world_space() and self._get_parent_ui_component() is None
        ):
            return None
        from infernux.lib import Vector3

        if '_native_rect_layout' in self.__dict__:
            from ._rect_transform import screen_rect
            current = screen_rect(self, canvas_width, canvas_height)
            position = game_object.transform.local_position
            scale = self.__dict__['_native_rect_layout']._position_scale
            return Vector3(position.x + (rect_x - current[0]) * scale,
                           position.y - (rect_y - current[1]) * scale, position.z)
        ref_width, ref_height, reference, units = self._layout_reference()
        px, py, pw, ph = (
            reference if canvas_width == ref_width and canvas_height == ref_height
            else self._get_parent_world_rect(canvas_width, canvas_height)
        )
        pivot = self.pivot
        center_x = float(rect_x) + float(self.width) * pivot.x
        center_y = float(rect_y) + float(self.height) * (1 - pivot.y)
        parent_pivot_x, parent_pivot_y = self._effective_parent_pivot()
        anchor_x, anchor_y = self._anchor_origin(pw, ph)
        reference_x, reference_y = self._anchor_origin(reference[2], reference[3])
        position = game_object.transform.local_position
        return Vector3(
            (center_x - px - anchor_x + reference_x - reference[2] * parent_pivot_x) / units,
            -(center_y - py - anchor_y + reference_y - reference[3] * (1 - parent_pivot_y)) / units,
            float(position.z),
        )

    def _local_position_for_visual_origin(self, visual_x: float, visual_y: float,
                                          canvas_width: float, canvas_height: float):
        """Resolve a rotated visual origin into the native Transform position."""
        geometry = self._rect_geometry_for_size(self.width, self.height)
        offset_x, offset_y = geometry.visual_rect[:2]
        rect_x, rect_y = float(visual_x) - offset_x, float(visual_y) - offset_y
        return self._local_position_for_rect_origin(
            rect_x, rect_y, canvas_width, canvas_height
        )

    def get_layout_rotation(self) -> float:
        game_object = self._try_get_game_object()
        if game_object is None:
            return 0.0
        return float(game_object.transform.local_euler_angles.z)

    def set_layout_rotation(self, degrees: float) -> None:
        game_object = self._try_get_game_object()
        if game_object is None:
            raise RuntimeError("UI rotation requires an attached GameObject Transform")
        from infernux.lib import Vector3

        angles = game_object.transform.local_euler_angles
        game_object.transform.local_euler_angles = Vector3(
            float(angles.x), float(angles.y), float(degrees)
        )
        _invalidate_rect_cache(layout=False)
        mark_runtime_ui_dirty(self, subtree=True)

    def _deserialize_fields_document(self, data, **kwargs):
        owner = self._try_get_game_object()
        if owner is not None and not owner.transform._has_rect_layout:
            self.__dict__.pop('_native_rect_layout', None)
        if isinstance(data, dict):
            data = dict(data)
            data.pop("x", None)
            data.pop("y", None)
            data.pop("rotation", None)
        super()._deserialize_fields_document(data, **kwargs)

    def get_canvas(self):
        """Return the nearest Canvas, or None when this is ordinary world UI."""
        return self._canvas_for_owner(self._try_get_game_object())

    def _canvas_for_owner(self, current):
        """Resolve hierarchy using the owner already validated by this query."""
        scene = current.scene if current is not None else None
        key = (current, scene_canvas_cache_key(scene), scene.structure_version,
               canvas_membership_revision()) if scene is not None else None
        cached = self.__dict__.get("_canvas_ancestor")
        if key is not None and cached is not None and cached[0] == key:
            return cached[1]

        canvas = _find_nearest_canvas(current)
        object.__setattr__(self, "_canvas_ancestor", (key, canvas))
        return canvas

    def _screen_parent_path(self):
        """Find the first UI parent and the intervening non-visual objects."""
        resolve_canvas = self.get_canvas
        canvas = resolve_canvas()
        topology = (self.__dict__.get("_canvas_ancestor")
                    if getattr(resolve_canvas, "__func__", None) is InxUIScreenComponent.get_canvas else None)
        cacheable = topology is not None and topology[0] is not None
        cached = self.__dict__.get("_screen_parent_path_cache")
        if cacheable and cached is not None and cached[0] is topology:
            return cached[1]

        boundary = canvas.game_object.id if canvas is not None else None
        current = self.game_object.get_parent()
        bridges = []
        parent = None
        while current is not None and current.id != boundary:
            parent = next((c for c in current.get_py_components() if isinstance(c, InxUIScreenComponent)), None)
            if parent is not None:
                break
            bridges.append(current)
            current = current.get_parent()
        result = parent, tuple(reversed(bridges))
        if cacheable:
            self.__dict__["_screen_parent_path_cache"] = topology, result
        return result

    def is_world_space(self) -> bool:
        """World UI is inferred from hierarchy; no special Canvas is required."""
        return self.get_canvas() is None

    def _is_independent_screen_leaf(self):
        # A fixed-size leaf outside flow affects only its own draw packet.
        owner = self._try_get_game_object()
        if owner is None or self._canvas_for_owner(owner) is None:
            return False
        # Cache membership only. Pose/size edits keep the validated topology;
        # custom hierarchy resolvers and the parent's flow capability stay live.
        topology = self.__dict__.get('_canvas_ancestor')
        cacheable = (
            topology is not None and topology[0] is not None
            and getattr(self._canvas_for_owner, '__func__', None) is InxUIScreenComponent._canvas_for_owner
            and getattr(self.get_canvas, '__func__', None) is InxUIScreenComponent.get_canvas
            and getattr(self._layout_ancestors, '__func__', None) is InxUIScreenComponent._layout_ancestors
            and getattr(self._get_parent_ui_component, '__func__', None) is InxUIScreenComponent._get_parent_ui_component
        )
        cached = self.__dict__.get('_screen_leaf_topology') if cacheable else None
        if cached is not None and cached[0] is topology:
            _, has_children, parent = cached
        else:
            has_children = bool(owner.get_children())
            parent = None if has_children else self._get_parent_ui_component()
            if cacheable:
                self.__dict__['_screen_leaf_topology'] = topology, has_children, parent
        if has_children:
            return False
        if parent is None:
            return True
        layout_child = getattr(parent, "_layout_rect_for_child", None)
        if not callable(layout_child):
            return True
        from .ui_frame import UIFrame
        return (
            type(parent) is UIFrame
            and (not parent.enabled or parent.layout_direction == UILayoutDirection.None_)
        )

    def _layout_ancestors_for_owner(self, current, canvas) -> tuple:
        key = self.__dict__["_canvas_ancestor"][0]
        cached = self.__dict__.get("_layout_ancestor_cache")
        if key is not None and cached is not None and cached[0] == key:
            return cached[1]
        boundary = canvas.game_object if canvas is not None else None
        if current is None or (boundary is not None and current.id == boundary.id):
            return ()
        current = current.get_parent()
        parents = []
        while current is not None:
            if boundary is not None and current.id == boundary.id:
                break
            parents.append(current)
            current = current.get_parent()
        result = tuple(parents)
        self.__dict__["_layout_ancestor_cache"] = (key, result)
        return result

    def _layout_ancestors(self):
        """Walk UI layout parents, stopping before the screen Canvas owner.

        A Canvas establishes viewport coordinates. Neither its Transform nor
        UI layout above it participates in that coordinate system. World UI
        has no Canvas and retains its ordinary scene ancestry.
        """
        owner = self._try_get_game_object()
        canvas = (
            self._canvas_for_owner(owner)
            if getattr(self.get_canvas, "__func__", None) is InxUIScreenComponent.get_canvas
            else self.get_canvas()
        )
        return iter(self._layout_ancestors_for_owner(owner, canvas))

    def _get_parent_ui_component(self):
        """Return the nearest UI parent within this layout domain."""
        for current in self._layout_ancestors():
            for component in current.get_py_components():
                if isinstance(component, InxUIScreenComponent):
                    return component
        return None

    def world_ui_matrix(self):
        """Return the world pose used by the World UI renderer and Gizmo."""
        game_object = self._try_get_game_object()
        if game_object is None:
            return [1.0, 0.0, 0.0, 0.0,
                    0.0, 1.0, 0.0, 0.0,
                    0.0, 0.0, 1.0, 0.0,
                    0.0, 0.0, 0.0, 1.0]
        return _world_ui_pose_matrix(game_object.transform)

    def get_effective_group_state(self) -> tuple[float, bool, bool]:
        """Return subtree alpha, interactable and raycast-blocking state."""
        from .ui_group import UIGroup
        from .ui_render_revision import _get_shared_visual_revision

        current = self._try_get_game_object()
        self._canvas_for_owner(current)
        key = (self.__dict__["_canvas_ancestor"][0], _get_shared_visual_revision())
        cached = self.__dict__.get("_group_state_cache")
        if key[0] is not None and cached is not None and cached[0] == key:
            return cached[1]

        alpha = 1.0
        interactable = True
        blocks_raycast = True
        while current is not None:
            for component in current.get_py_components():
                if not isinstance(component, UIGroup) or not getattr(component, "enabled", True):
                    continue
                alpha *= max(0.0, min(1.0, float(component.alpha)))
                interactable = interactable and bool(component.interactable)
                blocks_raycast = blocks_raycast and bool(component.blocks_raycast)
            current = current.get_parent()
        result = alpha, interactable, blocks_raycast
        self.__dict__["_group_state_cache"] = (key, result)
        return result

    def is_effectively_interactable(self) -> bool:
        """Return whether this element may receive a pointer transaction."""
        owner = self._try_get_game_object()
        if self._is_destroyed or owner is None or not self.enabled or not owner.active_in_hierarchy:
            return False
        canvas = self._canvas_for_owner(owner)
        if canvas is not None and (not canvas.is_valid or not canvas.enabled):
            return False
        _alpha, group_interactable, _blocks = self.get_effective_group_state()
        return group_interactable and bool(getattr(self, "interactable", True))

    def effectively_blocks_raycast(self) -> bool:
        """Return whether this element participates in hit blocking."""
        _alpha, _interactable, blocks = self.get_effective_group_state()
        return bool(self.raycast_target) and blocks

    def get_effective_clip_rect(self, canvas_width: float, canvas_height: float):
        """Return the intersection of ancestor UIFrame clip rectangles."""
        if self.is_world_space():
            return None
        from .ui_frame import UIFrame

        topology = self.__dict__.get('_canvas_ancestor')
        stock_hierarchy = (
            getattr(self.is_world_space, '__func__', None) is InxUIScreenComponent.is_world_space
            and getattr(self.get_canvas, '__func__', None) is InxUIScreenComponent.get_canvas
            and getattr(self._canvas_for_owner, '__func__', None) is InxUIScreenComponent._canvas_for_owner
            and getattr(self._layout_ancestors, '__func__', None) is InxUIScreenComponent._layout_ancestors
        )
        cached = self.__dict__.get('_clip_frames') if stock_hierarchy else None
        if cached is not None and cached[0] is topology:
            frames = cached[1]
        else:
            frames = tuple(component for owner in self._layout_ancestors()
                           for component in owner.get_py_components() if isinstance(component, UIFrame))
            if stock_hierarchy and topology is not None and topology[0] is not None:
                self.__dict__['_clip_frames'] = topology, frames

        clip = None
        for component in frames:
            if not component.clip_content:
                continue
            x, y, width, height = component.get_rect(canvas_width, canvas_height)
            candidate = (x, y, x + width, y + height)
            clip = candidate if clip is None else (
                max(clip[0], candidate[0]), max(clip[1], candidate[1]),
                min(clip[2], candidate[2]), min(clip[3], candidate[3]),
            )
        return clip

    def _anchor_origin(self, ref_width: float, ref_height: float):
        """Anchor offset within a reference rectangle (parent or canvas)."""
        if self.align_h == ScreenAlignH.Center:
            anchor_x = ref_width * 0.5
        elif self.align_h == ScreenAlignH.Right:
            anchor_x = ref_width
        else:
            anchor_x = 0.0

        if self.align_v == ScreenAlignV.Center:
            anchor_y = ref_height * 0.5
        elif self.align_v == ScreenAlignV.Bottom:
            anchor_y = ref_height
        else:
            anchor_y = 0.0
        return anchor_x, anchor_y

    def _effective_parent_pivot(self) -> tuple[float, float]:
        if self.is_world_space():
            parent = self._get_parent_ui_component()
            return tuple(parent.pivot) if parent is not None else (0.5, 0.5)
        parent, bridges = self._screen_parent_path()
        if bridges:
            transform = bridges[-1].transform
            if transform._has_rect_layout:
                pivot = transform._rect_layout.pivot
                return float(pivot.x), float(pivot.y)
            return (0.5, 0.5)
        return tuple(parent.pivot) if parent is not None else (0.5, 0.5)

    def _screen_parent_frame(self, canvas_width: float, canvas_height: float):
        """Return ((px, py, pw, ph), (pivot_x, pivot_y)) including bridge nodes."""
        parent, bridges = self._screen_parent_path()
        if parent is not None:
            px, py, pw, ph = parent.get_rect(canvas_width, canvas_height)
            pivot_x, pivot_y = float(parent.pivot.x), float(parent.pivot.y)
            authored_pw, authored_ph = float(parent.width), float(parent.height)
        else:
            px, py, pw, ph = 0.0, 0.0, float(canvas_width), float(canvas_height)
            pivot_x, pivot_y = 0.5, 0.5
            canvas = self.get_canvas()
            authored_pw = max(1.0, float(canvas.reference_width)) if canvas is not None else pw
            authored_ph = max(1.0, float(canvas.reference_height)) if canvas is not None else ph
        if bridges:
            from infernux.lib import Vector2
            for bridge in bridges:
                transform = bridge.transform
                if transform._has_rect_layout:
                    layout = transform._rect_layout
                    rect, position = layout._resolve_parent(Vector2(pw, ph), Vector2(pivot_x, pivot_y))
                    px = px + pw * pivot_x + float(position.x) + float(rect.x)
                    py = py + ph * (1.0 - pivot_y) - float(position.y) - float(rect.y) - float(rect.w)
                    pw, ph = float(rect.z), float(rect.w)
                    pivot_x, pivot_y = float(layout.pivot.x), float(layout.pivot.y)
                    authored = layout._authoring_rect
                    authored_pw, authored_ph = float(authored[2]), float(authored[3])
                else:
                    pos = transform.local_position
                    px += float(pos.x) - authored_pw * (0.5 - pivot_x)
                    py -= float(pos.y) - authored_ph * (0.5 - pivot_y)
                    pivot_x, pivot_y = 0.5, 0.5
        return (px, py, pw, ph), (pivot_x, pivot_y)

    def _get_parent_world_rect(self, canvas_width: float, canvas_height: float):
        """Return the world rect (x, y, w, h) of the nearest parent UI frame,
        including intermediate non-UI bridge GameObjects below the Canvas.
        """
        return self._screen_parent_frame(canvas_width, canvas_height)[0]

    def get_resolved_size(self) -> tuple[float, float]:
        """Effective local geometry size; text may derive it without editing fields."""
        return float(self.width), float(self.height)

    def get_rect(self, canvas_width=None, canvas_height=None):
        """Return (x, y, w, h) of the *unrotated* content rect in canvas-space.

        Position is parent-relative: ``x`` / ``y`` are offsets from the
        parent UI element's top-left (or from the canvas origin if this
        element has no parent UI component).  Anchor is computed within
        the parent's width/height.
        """
        game_object = self._try_get_game_object()
        canvas = self._canvas_for_owner(game_object)
        if canvas is None:
            # World UI has no shared reference rectangle. Every element owns
            # only its local geometry; hierarchy affects its ordinary world
            # Transform and stable order, never a hidden Canvas range.
            return (0.0, 0.0, *self.get_resolved_size())
        if canvas_width is None or canvas_height is None:
            position = game_object.transform.local_position if game_object is not None else None
            if position is None:
                return (0.0, 0.0, self.width, self.height)
            return (
                float(position.x) - float(self.width) * self.pivot.x,
                -float(position.y) - float(self.height) * (1 - self.pivot.y),
                self.width,
                self.height,
            )
        if '_native_rect_layout' in self.__dict__:
            # The native rectangle follows changes in its parent chain. A key
            # built from only this element's local pose cannot identify it.
            return self._rect_in_canvas(float(canvas_width), float(canvas_height))

        transform = game_object.transform if game_object is not None else None
        position = transform.local_position if transform is not None else None
        signature = (
            (float(position.x), float(position.y), float(transform.local_euler_angles.z))
            if transform is not None else None
        )
        ancestors = (
            self._layout_ancestors_for_owner(game_object, canvas)
            if getattr(self._layout_ancestors, "__func__", None) is InxUIScreenComponent._layout_ancestors
            else tuple(self._layout_ancestors())
        )
        if ancestors:
            signature = (
                signature,
                tuple(
                    (float(p.x), float(p.y))
                    for p in (ancestor.transform.local_position for ancestor in ancestors)
                ),
            )
        cache_key = id(self), canvas_width, canvas_height, signature
        result = _rect_cache.get(cache_key)
        if result is None:
            result = self._rect_in_canvas(float(canvas_width), float(canvas_height))
            # Parent resolution can bind this element to a native rectangle.
            if '_native_rect_layout' not in self.__dict__:
                _rect_cache[cache_key] = result
        return result

    def _rect_in_canvas(self, width, height):
        parent = next(self._layout_ancestors(), None)
        if parent is not None:
            layout_parent = next((
                component for component in parent.get_py_components()
                if callable(getattr(component, "_layout_rect_for_child", None))
            ), None)
            if layout_parent is not None:
                return layout_parent._layout_rect_for_child(self, width, height)
        return self._absolute_rect(width, height)

    @staticmethod
    def _clamp_layout_extent(value: float, minimum: float, maximum: float) -> float:
        value = max(float(minimum), float(value))
        if float(maximum) > 0.0:
            value = min(value, float(maximum))
        return value

    def _layout_desired_size(self) -> tuple[float, float]:
        from infernux.components.fields import get_raw_field_value
        return (
            self._clamp_layout_extent(get_raw_field_value(self, 'width'), self.min_width, self.max_width),
            self._clamp_layout_extent(get_raw_field_value(self, 'height'), self.min_height, self.max_height),
        )

    def _absolute_rect(self, canvas_width: float, canvas_height: float,
                       reference_rect=None, size=None):
        if '_native_rect_layout' in self.__dict__:
            from ._rect_transform import screen_rect
            return screen_rect(self, canvas_width, canvas_height, reference_rect, size)
        cw = float(canvas_width)
        ch = float(canvas_height)
        ref_width, ref_height, reference, _ = self._layout_reference()
        if reference_rect is None:
            px, py, pw, ph = (
                reference if cw == ref_width and ch == ref_height
                else self._get_parent_world_rect(cw, ch)
            )
        else:
            px, py, pw, ph = reference_rect
        width, height = size if size is not None else self._layout_desired_size()
        anchor_x, anchor_y = self._anchor_origin(pw, ph)
        offset_x, offset_y = self._layout_offset(reference[2], reference[3])
        return (px + anchor_x + offset_x, py + anchor_y + offset_y, width, height)

    def _rot_sincos(self):
        """Return (sin, cos) for the current rotation, cached per value."""
        rot = self.get_layout_rotation() % 360.0
        rad = math.radians(rot)
        return math.sin(rad), math.cos(rad)

    def get_visual_rect(self, canvas_width=None, canvas_height=None):
        """Return the axis-aligned bounding box of the rotated content rect.

        Rotation is applied around the element's normalized pivot.
        Returns (vx, vy, vw, vh) in canvas-space.
        """
        return tuple(self._resolved_rect_geometry(canvas_width, canvas_height).visual_rect)

    def get_layout_scale(self):
        """Element-local XY visual scale; layout and World UI stay unscaled."""
        owner = self._try_get_game_object()
        if owner is None or self._canvas_for_owner(owner) is None:
            return (1.0, 1.0)
        scale = owner.transform.local_scale
        return float(scale.x), float(scale.y)

    def _resolved_rect_geometry(self, canvas_width=None, canvas_height=None):
        """One immutable view of the current layout, shared by its consumers."""
        from infernux.lib._Infernux import _ScreenRectGeometry

        rect = tuple(self.get_rect(canvas_width, canvas_height))
        pivot = self.pivot
        key = rect, self.get_layout_rotation(), (float(pivot.x), 1 - float(pivot.y)), self.get_layout_scale()
        if self.__dict__.get('_screen_rect_geometry_key') != key:
            self.__dict__['_screen_rect_geometry'] = _ScreenRectGeometry(*key)
            self.__dict__['_screen_rect_geometry_key'] = key
        return self.__dict__['_screen_rect_geometry']

    def _rect_geometry_for_size(self, width, height):
        from infernux.lib._Infernux import _ScreenRectGeometry
        pivot = self.pivot
        return _ScreenRectGeometry((0, 0, float(width), float(height)), self.get_layout_rotation(),
                                   (float(pivot.x), 1 - float(pivot.y)), self.get_layout_scale())

    def calc_visual_size(self, width: float, height: float):
        """Return rotated AABB size for the given unrotated width/height."""
        return tuple(self._rect_geometry_for_size(width, height).visual_rect[2:])

    def _rotated_corner_offset(self, width: float, height: float, corner_index: int,
                                _sincos=None):
        """Return offset from rect origin to the specified rotated corner."""
        return tuple(self._rect_geometry_for_size(width, height).corners[corner_index])

    def get_rotated_corners(self, canvas_width=None, canvas_height=None):
        """Return rotated rect corners in TL, TR, BR, BL order."""
        return [tuple(point) for point in self._resolved_rect_geometry(canvas_width, canvas_height).corners]

    def set_rect(self, rect_x: float, rect_y: float, rect_w: float, rect_h: float,
                 canvas_width: float, canvas_height: float):
        """Store a canvas-space rect back into parent-relative serialized fields."""
        cw, ch = float(canvas_width), float(canvas_height)
        self.width = float(rect_w)
        self.height = float(rect_h)
        self._set_layout_rect_origin(float(rect_x), float(rect_y), cw, ch)

    def set_visual_position(self, vis_x: float, vis_y: float,
                            canvas_width: float, canvas_height: float):
        """Move the element so the visual AABB top-left is at (vis_x, vis_y).

        Keeps width/height/rotation unchanged; only adjusts x/y.
        """
        cw, ch = float(canvas_width), float(canvas_height)
        position = self._local_position_for_visual_origin(vis_x, vis_y, cw, ch)
        game_object = self._try_get_game_object()
        if game_object is not None and position is not None:
            game_object.transform.local_position = position
        else:
            raise RuntimeError("UI position is authored through its GameObject Transform")
        _invalidate_rect_cache(layout=False)
        mark_runtime_ui_dirty(self, subtree=True)

    def set_size_preserve_visual_position(self, width: float, height: float,
                                          canvas_width: float, canvas_height: float):
        """Set width/height while keeping current visual AABB top-left unchanged."""
        vis_x, vis_y, _, _ = self.get_visual_rect(canvas_width, canvas_height)
        new_width = float(width)
        new_height = float(height)
        offset_x, offset_y = self._rect_geometry_for_size(new_width, new_height).visual_rect[:2]
        new_rx, new_ry = vis_x - offset_x, vis_y - offset_y
        cw, ch = float(canvas_width), float(canvas_height)
        self.width = new_width
        self.height = new_height
        self._set_layout_rect_origin(new_rx, new_ry, cw, ch)

    def set_size_preserve_center(self, width: float, height: float,
                                 canvas_width: float, canvas_height: float):
        """Set width/height while keeping the element's visual center fixed."""
        center_x, center_y = self._resolved_rect_geometry(canvas_width, canvas_height).center
        new_width = float(width)
        new_height = float(height)
        offset_x, offset_y = self._rect_geometry_for_size(new_width, new_height).center
        new_rect_x, new_rect_y = center_x - offset_x, center_y - offset_y
        cw, ch = float(canvas_width), float(canvas_height)
        self.width = new_width
        self.height = new_height
        self._set_layout_rect_origin(new_rect_x, new_rect_y, cw, ch)

    def set_size_preserve_corner(self, width: float, height: float,
                                 canvas_width: float, canvas_height: float,
                                 corner: str = "top_left"):
        """Set width/height while keeping a rotated corner fixed."""
        corner_map = {
            "top_left": 0,
            "top_right": 1,
            "bottom_right": 2,
            "bottom_left": 3,
        }
        corner_index = corner_map.get(corner, 0)
        fixed_corner_x, fixed_corner_y = self.get_rotated_corners(canvas_width, canvas_height)[corner_index]
        new_width = float(width)
        new_height = float(height)
        sc = self._rot_sincos()
        off_x, off_y = self._rotated_corner_offset(new_width, new_height, corner_index, _sincos=sc)
        new_rect_x = fixed_corner_x - off_x
        new_rect_y = fixed_corner_y - off_y
        cw, ch = float(canvas_width), float(canvas_height)
        self.width = new_width
        self.height = new_height
        self._set_layout_rect_origin(new_rect_x, new_rect_y, cw, ch)

    # ------------------------------------------------------------------
    # Scene editing
    # ------------------------------------------------------------------

    def on_draw_gizmos_selected(self):
        """Draw the exact world UI plane used by the renderer.

        Billboard text is rendered against the Game Camera basis.  Drawing the
        selection frame from the authored Transform here made the orange frame
        diverge from the visible text whenever the Scene Camera was rotated.
        Resolve the same frame used by the Rect tool and emit world-space lines
        with an identity Gizmos matrix so the selection frame follows the text.
        """
        if not self.is_world_space():
            return
        game_object = self._try_get_game_object()
        if game_object is None:
            return

        from infernux.gizmos import Gizmos

        from infernux.ui.ui_world_frame import resolve_world_ui_frame

        frame = resolve_world_ui_frame(self)
        if frame is None:
            return
        center = frame["center"]
        axis_u = frame["axis_u"]
        axis_v = frame["axis_v"]
        half_u, half_v = frame["half_size"]

        def add(*vectors):
            return tuple(sum(float(vector[index]) for vector in vectors) for index in range(3))

        neg_u = tuple(-float(value) * half_u for value in axis_u)
        pos_u = tuple(float(value) * half_u for value in axis_u)
        neg_v = tuple(-float(value) * half_v for value in axis_v)
        pos_v = tuple(float(value) * half_v for value in axis_v)
        corners = [
            add(center, neg_u, pos_v),
            add(center, pos_u, pos_v),
            add(center, pos_u, neg_v),
            add(center, neg_u, neg_v),
        ]

        previous_color = Gizmos.color
        previous_matrix = Gizmos.matrix
        try:
            Gizmos.color = (1.0, 0.62, 0.22)
            Gizmos.matrix = None
            for index in range(4):
                Gizmos.draw_line(corners[index], corners[(index + 1) % 4])
        finally:
            Gizmos.color = previous_color
            Gizmos.matrix = previous_matrix

    # ------------------------------------------------------------------
    # Pointer event hooks (override in subclasses)
    # ------------------------------------------------------------------

    def on_pointer_enter(self, event_data):
        """Called when the pointer enters this element's rect."""
        pass

    def on_pointer_exit(self, event_data):
        """Called when the pointer leaves this element's rect."""
        pass

    def on_pointer_down(self, event_data):
        """Called when a mouse button is pressed over this element."""
        pass

    def on_pointer_up(self, event_data):
        """Called when a mouse button is released over this element."""
        pass

    def on_pointer_click(self, event_data):
        """Called on a complete click (down + up on the same element)."""
        pass

    def on_begin_drag(self, event_data):
        """Called when a drag gesture starts on this element."""
        pass

    def on_drag(self, event_data):
        """Called each frame during a drag gesture."""
        pass

    def on_end_drag(self, event_data):
        """Called when a drag gesture ends."""
        pass

    def on_scroll(self, event_data):
        """Called when the scroll wheel is used over this element."""
        pass

    # ------------------------------------------------------------------
    # Hit-testing
    # ------------------------------------------------------------------

    def contains_point(self, px: float, py: float,
                       canvas_width: float, canvas_height: float,
                       tolerance: float = 0.0) -> bool:
        """Test whether canvas-space point (px, py) lies inside this element.

        Uses the oriented (rotated) bounding box for accurate hit-testing.
        *tolerance* expands the hit area by that many canvas-space pixels on each side.
        """
        if not self.raycast_target:
            return False

        return self._resolved_rect_geometry(canvas_width, canvas_height).contains((px, py), tolerance)


def is_ui_screen_component(component) -> bool:
    """Match screen UI elements across duplicated project module overlays."""
    if isinstance(component, InxUIScreenComponent):
        return True
    component_type = type(component)
    for base in getattr(component_type, "__mro__", ()):
        if (
            base.__module__ == InxUIScreenComponent.__module__
            and base.__qualname__ == InxUIScreenComponent.__qualname__
        ):
            return True
    # A preloaded Web module can retain the concrete UI class without its
    # original base class in the current interpreter.  Built-in screen
    # controls still have stable module identities, so recognize that finite
    # component surface explicitly while leaving Canvas itself out.
    if (
        component_type.__module__.startswith("infernux.ui.ui_")
        and component_type.__module__.rsplit(".", 1)[-1]
        in {
            "ui_button", "ui_frame", "ui_image", "ui_progress_bar", "ui_slider", "ui_text",
        }
    ):
        return True
    return (
        isinstance(component, InxUIScreenComponent)
        or (
            component_type.__module__ == InxUIScreenComponent.__module__
            and component_type.__qualname__.startswith(
                InxUIScreenComponent.__qualname__
            )
        )
    )
