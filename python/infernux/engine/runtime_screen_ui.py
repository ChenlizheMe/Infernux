"""Runtime-owned Screen UI command submission.

Screen-space UI is render data, not presentation-panel data.  This service
assembles native commands from the explicit source World. Runtime view plans
seal those values at World completion; live editor views use their own source.
"""

from __future__ import annotations

import weakref
import threading
from infernux.lib import SceneManager, ScreenUIList
from infernux.components import InxComponent
from infernux.ui import UICanvas, UIFrame
from infernux.ui.enums import RenderMode, UILayoutDirection
from infernux.ui.ui_canvas import _canvas_metrics
from infernux.ui._layout_driver import rebuild_world
from infernux.engine.ui.runtime_canvas_snapshot import (
    collect_sorted_runtime_canvas_snapshot,
    runtime_canvas_snapshot_token,
)
from infernux.ui.ui_canvas_utils import runtime_ui_scenes
from infernux.ui.inx_ui_screen_component import (
    WORLD_UI_PIXELS_PER_UNIT,
    InxUIScreenComponent,
    is_ui_screen_component,
    _get_layout_revision,
)
from infernux.ui.ui_render_dispatch import (
    dispatch as _ui_dispatch,
    resolve_text_layout as _resolve_text_layout,
    runtime_ui_revision as _runtime_ui_revision,
    canvas_elements,
)
from infernux.ui.ui_command_packets import UICommandPackets, UIFrameViewCache
from infernux.ui.ui_render_revision import _get_shared_visual_revision
from infernux.ui.ui_texture_cache import get_shared_cache as _get_tex_cache


_world_input_targets = weakref.WeakKeyDictionary()
_world_elements_key = None
_world_elements = ()
_input_world_elements = None
_input_canvases = None
_input_canvas_token = None
_input_surfaces = ()
_world_projection_targets = ()
_world_projection_geometry = None
_pointer_batch_local = threading.local()


def reset_runtime_ui_state() -> None:
    """Drop hierarchy snapshots when a Player scene is replaced."""
    global _world_elements_key, _world_elements
    global _input_world_elements, _input_canvases, _input_canvas_token
    global _input_surfaces, _world_projection_targets, _world_projection_geometry
    _world_elements_key = None
    _world_elements = ()
    _input_world_elements = None
    _input_canvases = None
    _input_canvas_token = None
    _input_surfaces = ()
    _world_projection_targets = ()
    _world_projection_geometry = None
    from infernux.ui.ui_canvas_utils import invalidate_canvas_cache
    invalidate_canvas_cache()


def _prepare_authoring_screen_materials(scene, native_engine) -> None:
    materials = set()
    get_py_objects = getattr(scene, "_get_py_component_objects", None)
    candidates = get_py_objects() if callable(get_py_objects) else scene.get_all_objects()
    for owner in candidates:
        if not owner.is_active_in_hierarchy():
            continue
        for element in owner.get_py_components():
            if not is_ui_screen_component(element) or not element.enabled or element.get_canvas() is None:
                continue
            for slot in ("material", "text_material"):
                material = getattr(element, slot, None)
                native = getattr(material, "native", material)
                if native is not None and native.guid:
                    materials.add((str(native.guid), int(native.get_version())))
    native_engine._prepare_authoring_screen_materials(sorted(materials))


class WorldUIElementTarget:
    """Pointer target for one Canvas-free UI element.

    Every world UI element owns an ordinary scene Transform. Width and height
    describe only the element's local geometry; they never establish a shared
    canvas boundary for descendants.
    """

    def __init__(self, element) -> None:
        self._element_ref = weakref.ref(element)
        self._size_revision = None
        self._logical_size = (1.0, 1.0)

    @property
    def element(self):
        element = self._element_ref()
        if element is None:
            raise RuntimeError("World UI input target outlived its scene component")
        return element

    @property
    def game_object(self):
        return self.element.game_object

    @property
    def enabled(self) -> bool:
        return bool(self.element.enabled)

    @property
    def input_logical_size(self) -> tuple[float, float]:
        layout = self.element.__dict__.get('_native_rect_layout')
        revision = _get_layout_revision(), layout.revision if layout is not None else 0
        if revision != self._size_revision:
            width, height = self.element.get_resolved_size()
            self._logical_size = max(1.0, width), max(1.0, height)
            self._size_revision = revision
        return self._logical_size

    def element_rect(self, element) -> tuple[float, float, float, float]:
        if element is not self.element:
            raise ValueError("A world UI input target only owns its element")
        width, height = self.input_logical_size
        return 0.0, 0.0, width, height

    def input_priority(self, position, _order: int) -> tuple[int, int, float]:
        distance = float(position[2]) if len(position) > 2 else float("inf")
        return 0, int(self.element.world_always_on_top), -distance

    @property
    def ignored_occluder_id(self) -> int:
        """Resolve the explicit scene-object reference; stale refs ignore nothing."""
        object_ = self.element.world_ignored_occluder
        return int(object_.id) if object_ is not None else 0

    def raycast(self, canvas_x: float, canvas_y: float):
        if not (canvas_x == canvas_x and canvas_y == canvas_y):
            return None
        width, height = self.input_logical_size
        if not (0.0 <= canvas_x <= width and 0.0 <= canvas_y <= height):
            return None
        element = self.element
        element_object = element.game_object
        if element_object is None or not element_object.active_in_hierarchy:
            return None
        blocks = getattr(element, "effectively_blocks_raycast", None)
        if not (blocks() if callable(blocks) else element.raycast_target):
            return None
        if not element.enabled:
            return None
        return element


def _project_world_ui_targets(targets, ray_origin, ray_direction, layer_mask=0xffffffff,
                              camera=None, viewport_height=None):
    """Cross the native boundary once per ray, not once per element/property."""
    global _world_projection_targets, _world_projection_geometry
    from infernux.lib import Vector3
    from infernux.ui.ui_transform_dependencies import create_ui_transform_dependencies

    if targets != _world_projection_targets:
        _world_projection_geometry = create_ui_transform_dependencies([], [t.game_object for t in targets])
        _world_projection_targets = targets
    if not targets:
        return ()
    if not hasattr(ray_origin, "x"):
        ray_origin = Vector3(*map(float, ray_origin))
    if not hasattr(ray_direction, "x"):
        ray_direction = Vector3(*map(float, ray_direction))
    policies = tuple(
        int(bool(target.element.world_billboard)) |
        (int(bool(target.element.world_constant_screen_size)) << 1)
        for target in targets
    )
    if any(policies):
        if camera is None or viewport_height is None:
            raise ValueError("World UI camera policies require a camera and viewport height")
        local = _world_projection_geometry.project_world_ray_with_policies(
            ray_origin, ray_direction, int(layer_mask), policies,
            camera.view_matrix, camera.projection_matrix, float(viewport_height),
        )
    else:
        local = _world_projection_geometry.project_world_ray(
            ray_origin, ray_direction, int(layer_mask),
        )
    positions = []
    for target, (x, y, distance) in zip(targets, local):
        width, height = target.input_logical_size
        pivot = target.element.pivot
        positions.append((x * WORLD_UI_PIXELS_PER_UNIT + width * pivot.x,
                          -y * WORLD_UI_PIXELS_PER_UNIT + height * (1 - pivot.y), distance))
    return tuple(positions)


def map_world_ui_ray(target, ray_origin, ray_direction, *, camera=None, viewport_height=None):
    """Map one world ray using the same projection as batched runtime input."""
    position = _project_world_ui_targets((target,), ray_origin, ray_direction,
                                         camera=camera, viewport_height=viewport_height)[0]
    return position if position[0] == position[0] else None


def _world_targets(elements):
    targets = []
    for element in elements:
        target = _world_input_targets.get(element)
        if target is None:
            target = WorldUIElementTarget(element)
            _world_input_targets[element] = target
        targets.append(target)
    return tuple(targets)


def pick_world_ui_object_ids(scene, ray_origin, ray_direction, persistent_scene=None,
                             *, camera=None, viewport_height=None):
    """Return precise Canvas-free UI editor hits, nearest first.

    Scene selection follows visible authored geometry. Runtime pointer policy
    such as ``raycast_target`` and ``blocks_raycast`` must not make Text,
    Image, or decorative controls impossible to select in the editor.
    """
    from infernux.ui import UIFrame

    hits = []
    targets = _world_targets(_collect_world_ui_elements(scene, persistent_scene))
    positions = _project_world_ui_targets(targets, ray_origin, ray_direction,
                                          camera=camera, viewport_height=viewport_height)
    selective_distances = [
        float(position[2])
        for target, position in zip(targets, positions)
        if target.ignored_occluder_id and not target.element.world_always_on_top
        and position is not None
        and not isinstance(target.element, UIFrame)
        and target.element.enabled
        and target.element.game_object is not None
        and target.element.game_object.active_in_hierarchy
        and 0.0 <= position[0] <= target.input_logical_size[0]
        and 0.0 <= position[1] <= target.input_logical_size[1]
    ]
    selective_occluders = ()
    if selective_distances:
        from infernux.physics import Physics

        selective_occluders = Physics.raycast_all(
            ray_origin, ray_direction,
            max_distance=max(selective_distances),
            layer_mask=int(getattr(camera, "culling_mask", 0xffffffff)),
            query_triggers=False,
        )
    for target, position in zip(targets, positions):
        element = target.element
        # UIFrame is a visual-neutral layout/grouping component.  Its authored
        # rectangle is useful to layout children, but there is no visible quad
        # for a Scene click to select; selecting it remains available through
        # the hierarchy.
        if isinstance(element, UIFrame):
            continue
        width, height = target.input_logical_size
        if not (0.0 <= position[0] <= width and 0.0 <= position[1] <= height):
            continue
        if target.ignored_occluder_id and _world_hit_occludes_surface(
            target, float(position[2]), selective_occluders
        ):
            continue
        game_object = getattr(element, "game_object", None)
        if game_object is None or not game_object.active_in_hierarchy or not element.enabled:
            continue
        object_id = int(getattr(game_object, "id", 0) or 0)
        if object_id > 0:
            hits.append((not element.world_always_on_top, float(position[2]), object_id))
    hits.sort(key=lambda item: item[:2])
    return tuple(object_id for _depth_policy, _distance, object_id in hits)


def collect_runtime_ui_input_surfaces(*scenes):
    """Return world element targets followed by sorted screen/camera canvases."""
    global _input_world_elements, _input_canvases, _input_canvas_token, _input_surfaces
    elements = _collect_world_ui_elements(*scenes)
    canvas_token = runtime_canvas_snapshot_token(*scenes)
    if canvas_token != _input_canvas_token:
        canvases = tuple(collect_sorted_runtime_canvas_snapshot(*scenes))
    else:
        canvases = _input_canvases or ()
    if (
        elements is not _input_world_elements
        or canvas_token != _input_canvas_token
        or canvases != _input_canvases
    ):
        _input_surfaces = _world_targets(elements) + canvases
        _input_world_elements, _input_canvases = elements, canvases
        _input_canvas_token = canvas_token
    return _input_surfaces


class _MappedPointerPositions(tuple):
    """One mapped pointer and the UI hits already resolved during mapping."""

    def __new__(cls, positions, ui_hits):
        result = super().__new__(cls, positions)
        result._ui_hits = ui_hits
        return result


def _screen_ui_blocks_scene_query(surfaces, positions, ui_hits) -> bool:
    """Return whether the front-most screen/camera Canvas owns this point.

    Physics queries are only useful behind Canvas-free world UI. A blocking
    screen-space target is already authoritative for the pointer, so walking
    the 3D broad phase cannot affect this frame's event result. Reuse the UI
    event system's exact raycast contract so this early decision cannot drift
    from the target selected during dispatch.
    """
    if len(surfaces) != len(positions):
        raise ValueError("UI surface and pointer position counts must match")
    from infernux.ui.ui_event_system import _canvas_raycast

    screen_indices = tuple(
        index for index, surface in enumerate(surfaces)
        if not isinstance(surface, WorldUIElementTarget)
    )
    if not screen_indices:
        return False

    def surface_priority(index):
        getter = getattr(surfaces[index], "input_priority", None)
        return getter(positions[index], index) if callable(getter) else (1, index, 0.0)

    order = (
        screen_indices if len(screen_indices) < 2
        else sorted(screen_indices, key=surface_priority, reverse=True)
    )
    for index in order:
        surface = surfaces[index]
        game_object = getattr(surface, "game_object", None)
        if game_object is not None and not game_object.active_in_hierarchy:
            continue
        if not getattr(surface, "enabled", True):
            continue
        position = positions[index]
        hit = _canvas_raycast(surface, position[0], position[1])
        ui_hits[index] = hit
        if hit is not None:
            return True
    return False


def _map_runtime_ui_pointer_geometry(
    surfaces,
    camera,
    screen_x: float,
    screen_y: float,
    viewport_width: float,
    viewport_height: float,
    *,
    check_screen_block: bool = False,
):
    # Screen-space UI takes precedence over world UI without a Canvas.
    # Resolve the screen-space hit first. A blocking hit ends the query
    # before world projection or physics queries.
    from infernux.ui.enums import RenderMode
    raster = camera._raster_viewport_rect(int(viewport_width), int(viewport_height)) if camera is not None else None
    in_camera = raster is not None and (
        raster[0] <= screen_x < raster[0] + raster[2] and
        raster[1] <= screen_y < raster[1] + raster[3])
    positions = [None] * len(surfaces)
    ui_hits = {}
    world_intersections = []
    ray_origin = ray_direction = None
    world_entries = []
    for index, surface in enumerate(surfaces):
        if isinstance(surface, WorldUIElementTarget):
            positions[index] = (float("nan"), float("nan"), float("inf"))
            if surface.element.raycast_target and surface.enabled:
                world_entries.append((index, surface))
            continue

        surface_object = getattr(surface, "game_object", None)
        if (
            (surface_object is not None and not surface_object.active_in_hierarchy)
            or not getattr(surface, "enabled", True)
        ):
            # Keep the surface/position index contract without recalculating
            # viewport metrics for a Canvas that event dispatch will reject.
            # Multi-touch otherwise repeats this native property walk once per
            # pointer even though the result can never become a target.
            positions[index] = (float("nan"), float("nan"))
            continue

        if surface.render_mode == RenderMode.CameraOverlay:
            if not in_camera:
                positions[index] = (float("nan"), float("nan"))
                continue
            surface_width, surface_height = raster[2], raster[3]
            pointer_x, pointer_y = screen_x - raster[0], screen_y - raster[1]
        else:
            surface_width, surface_height = viewport_width, viewport_height
            pointer_x, pointer_y = screen_x, screen_y
        scale_x, scale_y, _, logical_width, logical_height = _canvas_metrics(
            surface, surface_width, surface_height
        )
        set_input_logical_size = getattr(surface, "set_input_logical_size", None)
        if callable(set_input_logical_size):
            set_input_logical_size(logical_width, logical_height)
        positions[index] = (
            float(pointer_x) / max(scale_x, 1e-6),
            float(pointer_y) / max(scale_y, 1e-6),
        )

    screen_blocks_scene = (not (0 <= screen_x < viewport_width and 0 <= screen_y < viewport_height)
                           or (camera is not None and not in_camera))
    screen_blocks_scene = screen_blocks_scene or (check_screen_block and _screen_ui_blocks_scene_query(
        surfaces, positions, ui_hits
    ))
    if screen_blocks_scene or not world_entries or camera is None:
        return positions, world_intersections, ray_origin, ray_direction, screen_blocks_scene, ui_hits

    ray_origin, ray_direction = camera.screen_point_to_ray(
        float(screen_x), float(screen_y),
        float(viewport_width), float(viewport_height),
    )
    world_targets = tuple(surface for _index, surface in world_entries)
    projected = _project_world_ui_targets(
        world_targets, ray_origin, ray_direction, camera.culling_mask,
        camera, raster[3],
    )
    for (index, surface), position in zip(world_entries, projected):
        positions[index] = position
        x, y, distance = position
        width, height = surface.input_logical_size
        if 0.0 <= x <= width and 0.0 <= y <= height:
            hit = surface.raycast(x, y)
            ui_hits[index] = hit
            if hit is not None and not surface.element.world_always_on_top:
                world_intersections.append((index, distance))
    return positions, world_intersections, ray_origin, ray_direction, False, ui_hits


def _pointer_batch_storage(count: int):
    capacity = int(getattr(_pointer_batch_local, "capacity", 0))
    if count <= capacity:
        return (
            _pointer_batch_local.origins,
            _pointer_batch_local.directions,
            _pointer_batch_local.output,
        )

    import numpy as np

    capacity = 1
    while capacity < count:
        capacity *= 2
    _pointer_batch_local.capacity = capacity
    _pointer_batch_local.origins = np.empty((capacity, 3), dtype=np.float32)
    _pointer_batch_local.directions = np.empty((capacity, 3), dtype=np.float32)
    _pointer_batch_local.output = {
        "hit": np.zeros(capacity, dtype=np.uint8),
        "point": np.zeros((capacity, 3), dtype=np.float32),
        "normal": np.zeros((capacity, 3), dtype=np.float32),
        "distance": np.zeros(capacity, dtype=np.float32),
        "body_id": np.zeros(capacity, dtype=np.uint32),
        "sub_shape_id": np.zeros(capacity, dtype=np.uint32),
        "triangle_index": np.zeros(capacity, dtype=np.uint32),
        "collider_id": np.zeros(capacity, dtype=np.uint64),
        "game_object_id": np.zeros(capacity, dtype=np.uint64),
    }
    return (
        _pointer_batch_local.origins,
        _pointer_batch_local.directions,
        _pointer_batch_local.output,
    )


def _vector_xyz(value):
    if hasattr(value, "x"):
        return float(value.x), float(value.y), float(value.z)
    return float(value[0]), float(value[1]), float(value[2])


def _world_hit_occludes_surface(surface, distance, hits) -> bool:
    if surface.element.world_always_on_top:
        return False
    ignored_id = surface.ignored_occluder_id
    for hit in hits:
        if float(hit.distance) + 1e-4 >= distance:
            break
        if bool(getattr(getattr(hit, "collider", None), "is_trigger", False)):
            continue
        hit_object = getattr(hit, "game_object", None)
        if ignored_id and hit_object is not None and int(hit_object.id) == ignored_id:
            continue
        return True
    return False


def map_runtime_ui_pointers(
    surfaces,
    camera,
    screen_positions,
    viewport_width: float,
    viewport_height: float,
):
    """Map multiple UI-only pointers with one physical occlusion query batch.

    Secondary touch contacts only drive UI. The Player promotes the primary
    contact through ``map_runtime_ui_pointer(..., include_scene_hit=True)``
    so gameplay callbacks and UI blocking share one authoritative ray. This
    batch path therefore only needs non-trigger occluders for world UI.
    """
    points = tuple(screen_positions)
    if not points:
        return ()
    has_world_surfaces = any(
        isinstance(surface, WorldUIElementTarget) for surface in surfaces
    )
    geometries = tuple(
        _map_runtime_ui_pointer_geometry(
            surfaces, camera, point[0], point[1], viewport_width, viewport_height,
            check_screen_block=has_world_surfaces,
        )
        for point in points
    )
    candidates = []
    for pointer_index, (_, intersections, origin, direction, screen_blocks, _) in enumerate(geometries):
        if screen_blocks or not intersections:
            continue
        candidates.append((pointer_index, max(distance for _, distance in intersections), origin, direction))

    if candidates:
        from infernux.physics import Physics

        selective_candidates = []
        ordinary_candidates = []
        for candidate in candidates:
            pointer_index = candidate[0]
            intersections = geometries[pointer_index][1]
            if any(
                surfaces[index].ignored_occluder_id
                and not surfaces[index].element.world_always_on_top
                for index, _distance in intersections
            ):
                selective_candidates.append(candidate)
            else:
                ordinary_candidates.append(candidate)
        for pointer_index, furthest, origin, direction in selective_candidates:
            hits = Physics.raycast_all(
                origin, direction, max_distance=furthest,
                layer_mask=int(camera.culling_mask), query_triggers=False,
            )
            positions, intersections, _, _, _, ui_hits = geometries[pointer_index]
            for surface_index, distance in intersections:
                if _world_hit_occludes_surface(surfaces[surface_index], distance, hits):
                    positions[surface_index] = (float("nan"), float("nan"), distance)
                    ui_hits[surface_index] = None

        occluder_distances = {}
        if len(ordinary_candidates) == 1:
            pointer_index, furthest, origin, direction = ordinary_candidates[0]
            hit = Physics.raycast(
                origin, direction, max_distance=furthest,
                layer_mask=int(camera.culling_mask), query_triggers=False,
            )
            if hit is not None:
                occluder_distances[pointer_index] = float(hit.distance)
        elif ordinary_candidates:
            origins, directions, output = _pointer_batch_storage(len(ordinary_candidates))
            max_distance = max(candidate[1] for candidate in ordinary_candidates)
            for row, (_pointer_index, _furthest, origin, direction) in enumerate(ordinary_candidates):
                origins[row] = _vector_xyz(origin)
                directions[row] = _vector_xyz(direction)
            Physics.raycast_batch(
                origins[:len(ordinary_candidates)],
                directions[:len(ordinary_candidates)],
                output,
                max_distance=max_distance,
                layer_mask=int(camera.culling_mask),
                query_triggers=False,
            )
            for row, (pointer_index, furthest, _origin, _direction) in enumerate(ordinary_candidates):
                hit_distance = float(output["distance"][row])
                if output["hit"][row] and hit_distance <= furthest:
                    occluder_distances[pointer_index] = hit_distance
        for pointer_index, occluder_distance in occluder_distances.items():
            positions, intersections, _, _, _, ui_hits = geometries[pointer_index]
            for surface_index, distance in intersections:
                if (not surfaces[surface_index].element.world_always_on_top
                        and occluder_distance + 1e-4 < distance):
                    positions[surface_index] = (float("nan"), float("nan"), distance)
                    ui_hits[surface_index] = None
    return tuple(
        _MappedPointerPositions(positions, ui_hits) if ui_hits else tuple(positions)
        for positions, _, _, _, _, ui_hits in geometries
    )


def map_runtime_ui_pointer(
    surfaces,
    camera,
    screen_x: float,
    screen_y: float,
    viewport_width: float,
    viewport_height: float,
    *,
    include_scene_hit: bool = False,
    hover_picker=None,
):
    """Map one viewport point into every runtime UI input surface.

    ``include_scene_hit`` lets the Game View share one native query between
    world-UI occlusion and ordinary GameObject mouse callbacks.  The default
    return remains the historical positions tuple for UI-only callers.
    """
    positions, world_intersections, ray_origin, ray_direction, screen_blocks_scene, ui_hits = _map_runtime_ui_pointer_geometry(
        surfaces, camera, screen_x, screen_y, viewport_width, viewport_height,
        check_screen_block=include_scene_hit or any(
            isinstance(surface, WorldUIElementTarget) for surface in surfaces
        ),
    )

    scene_hit = None
    if world_intersections and not screen_blocks_scene:
        from infernux.physics import Physics

        furthest = max(distance for _, distance in world_intersections)
        selective = any(
            surfaces[index].ignored_occluder_id
            and not surfaces[index].element.world_always_on_top
            for index, _distance in world_intersections
        )
        if include_scene_hit or selective:
            # One query serves both consumers: the closest trigger-inclusive
            # hit is the GameObject mouse target; the closest non-trigger hit
            # is the world-UI occluder. Keep the old 1000-unit mouse range
            # while allowing UI geometry farther away to retain occlusion.
            # Native RaycastAll already returns ascending distances. Keep its
            # order rather than copying and sorting the same hits in Python.
            hits = Physics.raycast_all(
                ray_origin,
                ray_direction,
                max_distance=max(1000.0, furthest) if include_scene_hit else furthest,
                layer_mask=int(camera.culling_mask),
                query_triggers=include_scene_hit,
            )
            if include_scene_hit:
                scene_hit = next(
                    (value for value in hits
                     if value.distance <= 1000.0
                     and value.game_object is not None and value.game_object.layer != 2),
                    None,
                )
        else:
            occluder = Physics.raycast(
                ray_origin,
                ray_direction,
                max_distance=furthest,
                layer_mask=int(camera.culling_mask),
                query_triggers=False,
            )
            hits = (occluder,) if occluder is not None else ()
        for index, distance in world_intersections:
            if _world_hit_occludes_surface(surfaces[index], distance, hits):
                positions[index] = (float("nan"), float("nan"), distance)
                ui_hits[index] = None

    elif (include_scene_hit and camera is not None and not screen_blocks_scene
          and 0 <= screen_x < viewport_width and 0 <= screen_y < viewport_height):
        # Ordinary Collider input does not depend on there being world UI,
        # or on the pointer intersecting one of its planes.
        from infernux.physics import Physics

        if ray_origin is None:
            ray_origin, ray_direction = camera.screen_point_to_ray(
                float(screen_x), float(screen_y),
                float(viewport_width), float(viewport_height),
            )
        layers = int(camera.culling_mask) & ~(1 << 2)
        scene_hit = (
            hover_picker(ray_origin, ray_direction, layers)
            if hover_picker is not None else
            Physics.raycast(ray_origin, ray_direction, max_distance=1000.0,
                            layer_mask=layers, query_triggers=True)
        )

    result = _MappedPointerPositions(positions, ui_hits) if ui_hits else tuple(positions)
    return (result, scene_hit) if include_scene_hit else result


def _collect_world_ui_elements(*scenes):
    """Share one hierarchy snapshot between UI rendering, input and picking."""
    global _world_elements_key, _world_elements
    key = tuple(
        (scene, int(getattr(scene, "world_id", 0)),
         int(getattr(scene, "structure_version", 0)),
         int(getattr(scene, "temporal_discontinuity_revision", 0)))
        for scene in scenes if scene is not None
    )
    if key == _world_elements_key:
        return _world_elements

    screen = {element for canvas in collect_sorted_runtime_canvas_snapshot(*scenes)
              for element in canvas_elements(canvas)}
    kinds = {}
    has_world_ui = False
    for components in InxComponent._active_instances.values():
        for component in components:
            if component in screen:
                continue
            kind = type(component)
            if kind not in kinds:
                kinds[kind] = is_ui_screen_component(component)
            if kinds[kind] and component._native_scene in scenes:
                has_world_ui = True
                break
        if has_world_ui:
            break
    if not has_world_ui:
        _world_elements_key, _world_elements = key, ()
        return _world_elements

    result = []

    def walk(game_object) -> None:
        if not game_object:
            return
        components = tuple(game_object.get_py_components())
        if any(isinstance(component, UICanvas) for component in components):
            return
        ui_component = next(
            (component for component in components if is_ui_screen_component(component)),
            None,
        )
        if ui_component is not None:
            result.append(ui_component)
        for child in game_object.get_children():
            if child:
                walk(child)

    seen = set()
    for scene in scenes:
        if scene is None or id(scene) in seen:
            continue
        seen.add(id(scene))
        for root_object in scene.get_root_objects():
            walk(root_object)
    _world_elements_key = key
    _world_elements = tuple(result)
    return _world_elements


class RuntimeScreenUISubmission:
    """Assemble native UI values; each completed native view plan owns its snapshot."""

    DEFAULT_CAPTURE_WIDTH = 1920
    DEFAULT_CAPTURE_HEIGHT = 1080

    def __init__(self, engine) -> None:
        self._engine_ref = weakref.ref(engine)
        self._target_width = self.DEFAULT_CAPTURE_WIDTH
        self._target_height = self.DEFAULT_CAPTURE_HEIGHT
        self._canvas_snapshot_token = None
        self._canvas_snapshot = ()
        self._last_submission_frame = -1
        self._command_packets = UICommandPackets(_get_tex_cache())
        self._completed_view_packets = UIFrameViewCache(lambda: UICommandPackets(_get_tex_cache()))
        self._presentation_packets = {}
        self._submitted_packets = None

    @property
    def target_size(self) -> tuple[int, int]:
        return self._target_width, self._target_height

    def set_target_size(self, width: int, height: int) -> None:
        width = int(width)
        height = int(height)
        if width < 1 or height < 1:
            return
        self._target_width = width
        self._target_height = height

    def retire_world(self, world):
        world = int(world)
        self._completed_view_packets.retire_world(world)
        self._presentation_packets = {key: value for key, value in self._presentation_packets.items()
                                      if key[0] != world}

    def _packets_for_completed_view(self, world, view):
        return self._completed_view_packets.get(world, view.simulation_epoch, view.world_frame, view.camera_id)

    @staticmethod
    def collect_presentation_pose_objects():
        """Collect this World's actual UI consumers before any layout or draw reads."""
        from infernux.lib import SceneManager
        scenes = runtime_ui_scenes(SceneManager.instance())
        canvases = collect_sorted_runtime_canvas_snapshot(*scenes)
        objects = {element.game_object.id: element.game_object
                   for element in _collect_world_ui_elements(*scenes)
                   if element.enabled and element.game_object.active_in_hierarchy}
        local = {}
        for canvas in canvases:
            if not canvas.enabled or not canvas.game_object.active_in_hierarchy:
                continue
            local[canvas.game_object.id] = canvas.game_object
            for element in canvas_elements(canvas):
                if element.enabled and element.game_object.active_in_hierarchy:
                    local[element.game_object.id] = element.game_object
        return list(objects.values()), list(local.values())

    def submit(self, *, force=False, world_id=None, target_size=None, camera_size=None, prepared_pose_reads=False,
               capture_key=None, completed_view=None, world_only=False, include_world=True) -> bool:
        """Publish current-frame UI commands before camera RenderGraph submission.

        Returns ``True`` when commands were rebuilt and ``False`` when the
        native renderer retained an identical cached command snapshot.
        """
        if force:
            self._last_submission_frame = -1
        engine = self._engine_ref()
        if engine is None:
            return False
        opportunity = int(getattr(engine, "_service_opportunity", -1))
        width, height = self.target_size if target_size is None else target_size
        camera_size = (width, height) if camera_size is None else camera_size
        scene_manager = SceneManager.instance()
        source_world = int(scene_manager._current_runtime_world_id)
        if world_id is not None and source_world != int(world_id):
            raise RuntimeError("UI capture is outside its owning World execution scope")
        frame_token = (opportunity, source_world, width, height, camera_size)
        if not force and opportunity >= 0 and frame_token == self._last_submission_frame:
            return False
        renderer = engine.get_screen_ui_renderer()
        if renderer is None:
            return False
        scenes = runtime_ui_scenes(scene_manager)
        canvases = ()
        if not world_only:
            canvas_token = runtime_canvas_snapshot_token(*scenes)
            if canvas_token != self._canvas_snapshot_token:
                self._canvas_snapshot = tuple(collect_sorted_runtime_canvas_snapshot(*scenes))
                self._canvas_snapshot_token = canvas_token
            canvases = self._canvas_snapshot
        world_elements = _collect_world_ui_elements(*scenes) if include_world else ()
        if not canvases and not world_elements:
            # An empty command list has no layout, texture or material dependencies.
            # Each capture still seals it against its actual completed World.
            self._submitted_packets = None
            if completed_view is None and capture_key is None and self._command_packets.groups:
                self._command_packets = UICommandPackets(_get_tex_cache())
            if completed_view is not None:
                self._completed_view_packets.retire_world(source_world)
            if capture_key is not None:
                self._presentation_packets.pop((capture_key[0], capture_key[-1]), None)
            if force:
                renderer.begin_frame(width, height)
                return True
            self._last_submission_frame = frame_token
            return not renderer.begin_frame_cached(width, height, 0)

        canvas_revision = _get_shared_visual_revision()
        output_size = width, height
        prepared_canvases = self._prepare_native_layouts(canvases, world_elements, renderer, output_size, camera_size)

        if capture_key is not None:
            view_key = capture_key[0], capture_key[-1]
            entry = self._presentation_packets.get(view_key)
            if entry is None or entry[0][1] != capture_key[1]:
                packets = UICommandPackets(_get_tex_cache(), freeze_custom=True)
            else:
                packets = entry[1]
            if entry is None or entry[0] != capture_key:
                packets.begin_capture()
                entry = capture_key, packets
                self._presentation_packets[view_key] = entry
        elif completed_view is not None:
            packets = self._packets_for_completed_view(source_world, completed_view)
        else:
            packets = self._command_packets
        texture_cache = packets.texture_cache
        revision = _runtime_ui_revision(
            None, canvases, width, height, texture_cache.generation,
            world_elements, None, scenes, dependencies=packets.dependencies,
        )
        texture_cache.prepare_imported(engine, packets.dependencies.imported_textures)
        revision = hash((revision, camera_size)) & ((1 << 63) - 1) or 1
        font_epoch = renderer.command_packet_epoch()
        # Each sealed packet retains its exact atlas allocation and UVs.
        # Atlas growth alone does not change font content or the default face.
        packet_font_epoch = (font_epoch[0], font_epoch[2]) if isinstance(font_epoch, (list, tuple)) else font_epoch
        packets.prepare((renderer, source_world, width, height, camera_size, packet_font_epoch,
                         _get_shared_visual_revision()), font_epoch=font_epoch,
                        texture_engine=engine if force else None,
                        prepared_pose_reads=prepared_pose_reads)
        self._submitted_packets = packets
        if force or packets.has_pending_textures:
            renderer.begin_frame(width, height)
        else:
            if renderer.begin_frame_cached(width, height, revision):
                if not force:
                    self._last_submission_frame = frame_token
                return False

        get_texture_id = texture_cache.get_bound(engine)
        self._submit_prepared_elements(world_elements, prepared_canvases, renderer, get_texture_id, packets,
                                       output_size, camera_size, canvas_revision, prepared_pose_reads)
        if capture_key is not None:
            packets.seal_capture()
        if not force:
            self._last_submission_frame = frame_token
        return True

    def _submit_prepared_elements(self, world_elements, canvases, renderer, get_texture_id, packets,
                                  output_size, camera_size, canvas_revision, prepared_pose_reads):
        packets.submit_elements(
            world_elements, renderer, self._submit_world_element,
            get_texture_id, ScreenUIList, prepared_pose_reads,
        )
        for canvas, (canvas_width, canvas_height), metrics in canvases:
            # A custom draw above may edit the next Canvas's settings.
            if canvas_revision != _get_shared_visual_revision():
                canvas_width, canvas_height = self._canvas_size(canvas, output_size, camera_size)
                metrics = None
            self._submit_canvas(
                canvas,
                renderer,
                get_texture_id,
                canvas_width,
                canvas_height,
                ScreenUIList,
                RenderMode,
                packets,
                prepared_pose_reads,
                metrics=metrics,
            )
        packets.flush(renderer)

    def capture_completed(self, context) -> bool:
        """Prepare this view's resources before running authored render work."""
        packets = self._submitted_packets
        if not context._has_screen_ui_snapshot and packets is not None and packets.selected_textures_pending:
            return False
        engine = self._engine_ref()
        if engine is not None:
            renderer = engine.get_screen_ui_renderer()
            if renderer is not None:
                previous = renderer._set_prepared_pose_reads(bool(context._ui_author_revision))
                try:
                    return context.capture_screen_ui(renderer)
                finally:
                    renderer._set_prepared_pose_reads(previous)
        return False

    @staticmethod
    def _canvas_size(canvas, output_size, camera_size):
        return camera_size if canvas.render_mode == RenderMode.CameraOverlay else output_size

    def _prepare_native_layouts(self, canvases, world_elements, renderer, output_size, camera_size):
        """Publish layout before geometry dependencies and command keys are read."""
        projections = []
        for canvas in canvases:
            size = self._canvas_size(canvas, output_size, camera_size)
            metrics = _canvas_metrics(canvas, *size)
            prepare = getattr(canvas, '_prepare_native_layout', None)
            if prepare is not None:
                _, _, scale, cw, ch = metrics
                prepare(renderer.measure_text, cw, ch, scale)
            projections.append((canvas, size, metrics))
        if self.__dict__.get('_world_layout_members') is not world_elements:
            by_owner = {element.game_object.id: element for element in world_elements
                        if isinstance(element, InxUIScreenComponent)}
            groups = {}
            for element in by_owner.values():
                root = element
                parent = element.game_object.get_parent()
                while parent is not None:
                    candidate = by_owner.get(parent.id)
                    if candidate is not None:
                        root = candidate
                    parent = parent.get_parent()
                groups.setdefault(root, []).append(element)
            self._world_layout_roots = tuple((root, tuple(group)) for root, group in groups.items())
            self._world_layout_members = world_elements
        for root, group in self._world_layout_roots:
            if root.transform._has_rect_layout or any(
                    isinstance(element, UIFrame) and element.layout_direction != UILayoutDirection.None_
                    for element in group):
                rebuild_world(root, measure_text=renderer.measure_text)
        return projections

    @staticmethod
    def prepare_text_layouts(world_elements, canvases, renderer,
                             game_width: int, game_height: int) -> None:
        """Resolve every font face and size before recording any UI vertices."""
        for element in world_elements:
            prepare = getattr(element, "prepare_text_layout", None)
            if callable(prepare):
                # A cached intrinsic size is not proof that this renderer's
                # atlas already contains the glyphs. Scene changes reuse UI
                # component layout caches while Web expands its atlas. Finish
                # every rebuild before any geometry records glyph or white
                # pixel UVs into a retained command list.
                prepare(renderer.measure_text, 1.0)
            elif callable(getattr(element, "resolve_text_layout", None)):
                _resolve_text_layout(element, renderer.measure_text, 1.0)
        for canvas in canvases:
            if not getattr(canvas, "enabled", True):
                continue
            _scale_x, _scale_y, text_scale, _width, _height = _canvas_metrics(
                canvas, game_width, game_height
            )
            for element in canvas_elements(canvas):
                prepare = getattr(element, "prepare_text_layout", None)
                if callable(prepare):
                    prepare(renderer.measure_text, text_scale)
                elif callable(getattr(element, "resolve_text_layout", None)):
                    _resolve_text_layout(element, renderer.measure_text, text_scale)

    @staticmethod
    def _submit_world_element(element, renderer, get_texture_id, screen_ui_list, prepared_pose_reads=False, *, retained_packet=False) -> None:
        game_object = element.game_object
        if game_object is None or not game_object.active_in_hierarchy or not element.enabled:
            return
        begin_element = getattr(renderer, "begin_world_object", None)
        end_element = getattr(renderer, "end_world_element", None)
        world_list = getattr(screen_ui_list, "World", None)
        if not callable(begin_element) or not callable(end_element) or world_list is None:
            raise RuntimeError("This Player does not provide the world-space UI render capability")

        if callable(getattr(element, "resolve_text_layout", None)):
            _resolve_text_layout(element, renderer.measure_text, 1.0)
        logical_width, logical_height = (max(1.0, value) for value in element.get_resolved_size())
        ignored_occluder = element.world_ignored_occluder
        world_args = (
            game_object,
            logical_width * element.pivot.x,
            logical_height * (1 - element.pivot.y),
            bool(element.world_always_on_top),
            bool(element.world_billboard),
            bool(element.world_constant_screen_size),
        )
        ignored_id = int(ignored_occluder.id) if ignored_occluder is not None and not element.world_always_on_top else 0
        if prepared_pose_reads:
            previous = renderer._set_prepared_pose_reads(True)
            try:
                begin_element(*world_args, ignored_id) if ignored_id else begin_element(*world_args)
            finally:
                renderer._set_prepared_pose_reads(previous)
        else:
            begin_element(*world_args, ignored_id) if ignored_id else begin_element(*world_args)
        try:
            _ui_dispatch(
                element,
                "runtime",
                renderer=renderer,
                ui_list=world_list,
                sx=0.0,
                sy=0.0,
                sw=logical_width,
                sh=logical_height,
                ref_w=logical_width,
                ref_h=logical_height,
                scale_x=1.0,
                scale_y=1.0,
                text_scale=1.0,
                get_tex_id=get_texture_id,
                world_transform_owned=True,
                retained_packet=retained_packet,
            )
        finally:
            end_element()

    @staticmethod
    def _submit_canvas(
        canvas,
        renderer,
        get_texture_id,
        game_width: int,
        game_height: int,
        screen_ui_list,
        render_mode,
        packets=None,
        prepared_pose_reads=False,
        *,
        metrics=None,
    ) -> None:
        canvas_object = getattr(canvas, "game_object", None)
        if canvas_object is not None and not canvas_object.active_in_hierarchy:
            return
        if not getattr(canvas, "enabled", True):
            return

        canvas_render_mode = getattr(canvas, "render_mode", render_mode.ScreenOverlay)
        if canvas_render_mode == render_mode.CameraOverlay:
            ui_list = screen_ui_list.Camera
        elif canvas_render_mode == render_mode.ScreenOverlay:
            ui_list = screen_ui_list.Overlay
        else:
            return

        if float(getattr(canvas, "reference_width", 1920)) < 1 or float(
            getattr(canvas, "reference_height", 1080)
        ) < 1:
            return

        if metrics is None:
            metrics = _canvas_metrics(canvas, game_width, game_height)
        scale_x, scale_y, text_scale, logical_width, logical_height = metrics

        elements = canvas_elements(canvas)
        args = (canvas, ui_list, logical_width, logical_height, scale_x, scale_y,
                text_scale, get_texture_id, prepared_pose_reads)
        if packets is not None:
            packets.submit_elements(
                elements, renderer, RuntimeScreenUISubmission._submit_screen_element,
                *args, scope=id(canvas), scale=text_scale, layout_canvas=canvas if type(canvas) is UICanvas else None,
            )
            return
        # Reduced Player profiles submit their platform's immediate UI API.
        for element in elements:
            if callable(getattr(element, "resolve_text_layout", None)):
                _resolve_text_layout(element, renderer.measure_text, text_scale)
        for element in elements:
            RuntimeScreenUISubmission._submit_screen_element(element, renderer, *args)

    @staticmethod
    def _submit_screen_element(element, renderer, canvas, ui_list, logical_width, logical_height,
                               scale_x, scale_y, text_scale, get_texture_id, prepared_pose_reads=False, *, retained_packet=False):
        element_object = getattr(element, "game_object", None)
        if element_object is not None and not element_object.active_in_hierarchy:
            return
        if not getattr(element, "enabled", True):
            return
        geometry = element._resolved_rect_geometry(logical_width, logical_height)
        x, y, width, height = canvas.pixel_adjust_rect(geometry.render_rect, scale_x, scale_y)
        begin_object = getattr(renderer, "begin_screen_object", None)
        if callable(begin_object):
            px, py, pw, ph = canvas.pixel_adjust_rect(geometry.rect, scale_x, scale_y)
            pivot = element.pivot
            if prepared_pose_reads:
                previous = renderer._set_prepared_pose_reads(True)
                try:
                    begin_object(element_object, ui_list, px + pw * pivot.x, py + ph * (1 - pivot.y), scale_x, scale_y)
                finally:
                    renderer._set_prepared_pose_reads(previous)
            else:
                begin_object(element_object, ui_list, px + pw * pivot.x, py + ph * (1 - pivot.y), scale_x, scale_y)
        clip = element.get_effective_clip_rect(logical_width, logical_height)
        if clip is not None:
            left, top, width_clip, height_clip = canvas.pixel_adjust_rect(
                (clip[0], clip[1], clip[2] - clip[0], clip[3] - clip[1]), scale_x, scale_y,
            )
            renderer.push_clip_rect(
                ui_list, left, top, left + width_clip, top + height_clip,
            )
        try:
            _ui_dispatch(
                element, "runtime", renderer=renderer, ui_list=ui_list,
                sx=x, sy=y, sw=width, sh=height,
                ref_w=logical_width, ref_h=logical_height, scale_x=scale_x,
                scale_y=scale_y, text_scale=text_scale, get_tex_id=get_texture_id,
                retained_packet=retained_packet,
            )
        finally:
            if clip is not None:
                renderer.pop_clip_rect(ui_list)
            if callable(begin_object):
                renderer.end_screen_object()


def __getattr__(name: str):
    """Keep the desktop pipeline wrapper lazy for reduced Player bindings.

    Cooked Web Players only need the platform-neutral command submission helpers.
    Importing the native render-pipeline base while loading those helpers would
    unnecessarily require the desktop callback binding in every Player profile.
    """
    if name == "RuntimeScreenUIRenderPipeline":
        from infernux.engine.runtime_screen_ui_pipeline import (
            RuntimeScreenUIRenderPipeline,
        )

        return RuntimeScreenUIRenderPipeline
    raise AttributeError(name)
