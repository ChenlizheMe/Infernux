"""SceneViewPickingMixin — extracted from SceneViewPanel."""
from __future__ import annotations

from dataclasses import dataclass

from infernux.engine.interaction.selection import ScenePickMode, scene_pick_root
from infernux.lib import InxGUIContext
from .theme import Theme
from .viewport_utils import ViewportInfo
from . import imgui_keys as _keys

# Gizmo handle IDs — must match C++ EditorTools constants.
# Defined locally to avoid a circular import with scene_view_panel.
from infernux.debug import Debug
from infernux.lib._Infernux import (
    GIZMO_X_AXIS_ID,
    GIZMO_Y_AXIS_ID,
    GIZMO_Z_AXIS_ID,
    GIZMO_XY_PLANE_ID,
    GIZMO_XZ_PLANE_ID,
    GIZMO_YZ_PLANE_ID,
    GIZMO_CENTER_ID,
)

_GIZMO_IDS = {
    GIZMO_X_AXIS_ID: 1,
    GIZMO_Y_AXIS_ID: 2,
    GIZMO_Z_AXIS_ID: 3,
    GIZMO_XY_PLANE_ID: 4,
    GIZMO_XZ_PLANE_ID: 5,
    GIZMO_YZ_PLANE_ID: 6,
    GIZMO_CENTER_ID: 7,
}


def _owns_particle_system(object_id: int) -> bool:
    """True when the GameObject *object_id* carries a ParticleSystem."""
    from infernux.lib import SceneManager
    from infernux.components.particle_system import ParticleSystem

    obj = SceneManager.instance().find_runtime_object_by_id(int(object_id))
    if obj is None:
        return False
    return any(isinstance(comp, ParticleSystem) for comp in obj.get_py_components())


def _has_mesh_pick_geometry(object_id: int) -> bool:
    """True when the object has mesh bounds that participate in CPU ray picks."""
    from infernux.lib import SceneManager
    from infernux.components.builtin import MeshRenderer, SkinnedMeshRenderer

    obj = SceneManager.instance().find_runtime_object_by_id(int(object_id))
    if obj is None:
        return False
    # Native component lookup is exact by C++ type name.  The Python
    # SkinnedMeshRenderer wrapper inherits MeshRenderer, but asking for the
    # latter does not find a native SkinnedMeshRenderer.
    return (
        obj.get_component(MeshRenderer) is not None
        or obj.get_component(SkinnedMeshRenderer) is not None
    )


def _object_ray_depth(object_id: int, ray_origin, ray_direction) -> float:
    """Approximate pick depth as projection of the object origin onto the ray."""
    from infernux.lib import SceneManager

    obj = SceneManager.instance().find_runtime_object_by_id(int(object_id))
    transform = obj.get_transform() if obj is not None else None
    if transform is None:
        return float("inf")
    pos = transform.position
    ox, oy, oz = ray_origin
    dx, dy, dz = ray_direction
    return (float(pos.x) - ox) * dx + (float(pos.y) - oy) * dy + (float(pos.z) - oz) * dz


@dataclass(slots=True)
class _SelectionGesture:
    start: tuple[float, float]
    world_id: int
    mode: ScenePickMode
    transient_token: str
    handle: int = 0
    dragging: bool = False


@dataclass(slots=True)
class _PickCycle:
    scope: tuple[int, str, int, int]
    point: tuple[float, float]
    hits: list[int]
    order: list[int]
    index: int
    revision: int

    def next_index(self, order):
        # A changed object behind the current one must not restart the cycle.
        end = self.index + 1
        return end % len(order) if order[:end] == self.order[:end] else 0


class SceneViewPickingMixin:
    """SceneViewPickingMixin method group for SceneViewPanel."""

    def _handle_prefab_drop(self, ctx: InxGUIContext, vp: ViewportInfo, scene_files):
        # The Project panel owns the active mouse item throughout the drag.
        if not ctx.begin_drag_drop_target_rect(
            vp.image_min_x, vp.image_min_y, vp.image_max_x, vp.image_max_y, "##ScenePrefabDrop",
        ):
            return
        try:
            kind = ctx.get_drag_drop_payload_type()
            if kind not in ("PREFAB_GUID", "PREFAB_FILE"):
                return
            reference = ctx.accept_drag_drop_payload(kind)
        finally:
            ctx.end_drag_drop_target()
        if not reference:
            return

        from infernux.engine.interaction import CommandSource
        from infernux.lib import SceneManager

        parent_id = 0
        if scene_files and scene_files.is_prefab_mode:
            roots = SceneManager.instance().get_active_scene().get_root_objects()
            if not roots:
                return
            parent_id = roots[0].id
        ray = self._engine.screen_to_world_ray(*vp.mouse_local(ctx), vp.width, vp.height)
        if ray is None:
            return
        self.execute_owned_command(
            "scene.instantiate_prefab",
            source=CommandSource.DRAG_DROP,
            payload={
                "reference": reference,
                "is_guid": kind == "PREFAB_GUID",
                "parent_id": parent_id,
                "placement": self._prefab_drop_placement(ray),
            },
        )

    def _prefab_drop_placement(self, ray):
        """Prefer a solid surface, then the ground grid or camera focus depth."""
        from infernux.engine.interaction.scene_objects import PrefabPlacement
        from infernux.lib import Vector3
        from infernux.physics import Physics

        origin, direction = ray[:3], ray[3:]
        camera = self._engine.editor_camera
        hit = Physics.raycast(origin, direction, max_distance=camera.far_clip, query_triggers=False)
        if hit is not None and hit.distance > 0:
            return PrefabPlacement(hit.point, hit.normal)
        distance = -origin[1] / direction[1] if abs(direction[1]) > 1e-5 else 0.0
        if not camera.near_clip < distance < camera.far_clip:
            distance = camera.focus_distance
        return PrefabPlacement(Vector3(*(o + d * distance for o, d in zip(origin, direction))))

    def _cancel_scene_selection(self):
        if self._selection_gesture is not None:
            from infernux.engine.interaction import TransientInteractionService

            TransientInteractionService.instance().end(self._selection_gesture.transient_token)
            self._selection_gesture = None
        self._pending_scene_pick = None

    def _scene_pick_mode(self, ctx):
        if self._is_ctrl_down(ctx):
            return ScenePickMode.TOGGLE
        if ctx.is_key_down(_keys.KEY_LEFT_SHIFT) or ctx.is_key_down(_keys.KEY_RIGHT_SHIFT):
            return ScenePickMode.EXTEND
        return ScenePickMode.REPLACE

    def _begin_scene_selection(self, point, mode, handle=0):
        from infernux.engine.interaction import TransientInteractionService

        token = TransientInteractionService.instance().begin(
            self.window_id, self._cancel_scene_selection, kind="scene_selection",
            token_id=f"{self.window_id}:scene_selection",
        )
        self._selection_gesture = _SelectionGesture(point, self.viewed_world_id, mode, token, handle)

    def _handle_picking_and_selection(self, ctx, vp, gizmo_consumed, overlay_hovered,
                                      is_scene_hovered, play_border_clr):
        """Classify each left press once, without publishing a click before a drag."""
        if self._camera_capture_active or ctx.is_mouse_button_down(1) or ctx.is_mouse_button_down(2):
            self._cancel_scene_selection()
            self._pick_cycle = None
        elif ctx.is_mouse_button_clicked(0):
            # A new press owns the next selection, even if the previous GPU
            # result arrives while a Hierarchy row is still held down.
            self._pending_scene_pick = None
            if is_scene_hovered and not gizmo_consumed and not overlay_hovered:
                self._begin_scene_selection(vp.mouse_local(ctx), self._scene_pick_mode(ctx))
        else:
            self._poll_scene_object_pick()

        gesture = self._selection_gesture
        if gesture is not None:
            if gesture.world_id != self.viewed_world_id:
                self._cancel_scene_selection()
            else:
                self._update_scene_selection(ctx, vp, gesture)

        # Play-mode border
        if play_border_clr is not None:
            ctx.draw_rect(
                vp.image_min_x, vp.image_min_y,
                vp.image_max_x, vp.image_max_y,
                *play_border_clr,
                thickness=Theme.BORDER_THICKNESS,
            )

    def _update_scene_selection(self, ctx, vp, gesture):
        x0, y0 = gesture.start
        x, y = vp.mouse_local(ctx)
        x1, y1 = min(max(x, 0.0), vp.width), min(max(y, 0.0), vp.height)
        dpi = ctx.get_dpi_scale()
        if not gesture.dragging:
            gesture.dragging = (x1 - x0) ** 2 + (y1 - y0) ** 2 >= (4.0 * dpi) ** 2

        if gesture.handle and gesture.dragging:
            self._cancel_scene_selection()
            self._pick_cycle = None
            if self._start_gizmo_drag(self._engine, gesture.handle, ctx, x0, y0,
                                      vp.width, vp.height, self._gizmo_tool_mode):
                self._apply_gizmo_drag(ctx, x, y, vp.width, vp.height)
                if not ctx.is_mouse_button_down(0):
                    self._finish_gizmo_drag(self._gizmo_tool_mode, commit=True)
            return

        if not ctx.is_mouse_button_down(0):
            self._cancel_scene_selection()
            if gesture.dragging:
                self._finalize_box_select(vp, x0, y0, x1, y1, gesture.mode)
            else:
                self._select_scene_point(vp, gesture.start, gesture.mode, over_handle=bool(gesture.handle))
            return

        if gesture.dragging:
            left, right = vp.image_min_x + min(x0, x1), vp.image_min_x + max(x0, x1)
            top, bottom = vp.image_min_y + min(y0, y1), vp.image_min_y + max(y0, y1)
            color = Theme.ROLE_ACCENT
            ctx.draw_filled_rect(left, top, right, bottom, *color[:3], 0.13, 0.0)
            ctx.draw_rect(left, top, right, bottom, *color, dpi, 0.0)

    def _pick_scope(self, width, height):
        return self.viewed_world_id, self.document_id, int(width), int(height)

    def _select_scene_point(self, vp, point, mode=ScenePickMode.REPLACE, *, over_handle=False):
        from infernux.engine.interaction import SelectionService

        scope = self._pick_scope(vp.width, vp.height)
        selection = SelectionService.instance()
        revision = selection.revision
        self._pending_scene_pick = None
        cycle = self._pick_cycle
        if cycle and (mode or cycle.scope != scope or cycle.revision != revision):
            self._pick_cycle = None

        hits, precise = self._scene_point_hits(point, vp)
        if over_handle and not mode and selection.primary_scene_object_id() not in hits:
            # A bare axis extending past the selected geometry should not
            # select the floor behind it. A selected parent can have no mesh.
            from infernux.lib import SceneManager

            obj = SceneManager.instance().find_runtime_object_by_id(hits[0]) if hits else None
            while obj is not None and obj.id != selection.primary_scene_object_id():
                obj = obj.get_parent()
            if obj is None:
                return
        # Modified clicks need the same visible surface as normal clicks.
        if not precise and self._engine:
            request = self._engine.request_scene_object_pick(*point, vp.width, vp.height)
            if request > 0:
                self._pending_scene_pick = request, revision, scope, point, hits, mode
                return
        self._publish_scene_pick(scope, point, hits, mode)

    def _insert_ids_by_depth(self, base_ids, extra_ids, local_x, local_y, width, height):
        """Merge *extra_ids* into *base_ids* ordered by approximate ray depth."""
        if not extra_ids:
            return list(base_ids)

        ray = (
            self._engine.screen_to_world_ray(local_x, local_y, width, height)
            if self._engine is not None
            else None
        )

        merged = list(base_ids)
        for object_id in extra_ids:
            oid = int(object_id)
            if oid <= 0 or oid in merged:
                continue
            if ray is None:
                merged.insert(0, oid)
                continue
            origin = (float(ray[0]), float(ray[1]), float(ray[2]))
            direction = (float(ray[3]), float(ray[4]), float(ray[5]))
            depth = _object_ray_depth(oid, origin, direction)
            insert_at = len(merged)
            for index, existing in enumerate(merged):
                if depth < _object_ray_depth(existing, origin, direction):
                    insert_at = index
                    break
            merged.insert(insert_at, oid)
        return merged

    def _poll_scene_object_pick(self):
        if self._pending_scene_pick is None:
            return
        from infernux.engine.interaction import SelectionService

        request, revision, scope, point, hits, mode = self._pending_scene_pick
        if (scope[:2] != (self.viewed_world_id, self.document_id)
                or revision != SelectionService.instance().revision):
            self._pending_scene_pick = None
            return
        result = self._engine.query_scene_object_pick(request)
        status = result["status"]
        if status == "pending":
            return
        self._pending_scene_pick = None
        if status == "completed":
            visible = int(result["object_id"])
            if visible in _GIZMO_IDS:
                return
            if visible > 0:
                hits = [visible, *(oid for oid in hits if oid != visible)]
            else:
                # A transparent pixel or a hole in GPU-only geometry is empty.
                hits = [oid for oid in hits if not _has_mesh_pick_geometry(oid)]
        else:
            Debug.log_warning(f"Scene GPU picking failed: {result.get('error', status)}")
        self._publish_scene_pick(scope, point, hits, mode)

    def _publish_scene_pick(self, scope, point, hits, mode):
        from infernux.engine.interaction import SelectionService
        from infernux.lib import SceneManager

        previous, self._pick_cycle = self._pick_cycle, None
        if not self._on_object_picked:
            return
        if not hits or mode:
            self._on_object_picked(hits[0] if hits else 0, mode)
            return

        manager = SceneManager.instance()
        live = [obj for oid in hits if (obj := manager.find_runtime_object_by_id(oid)) is not None]
        if not live:
            return
        # Only the front surface can introduce a prefab root. Other hits
        # stay in visual depth order, including siblings and nested meshes.
        root = scene_pick_root(live[0]).id
        order = [root, *(obj.id for obj in live if obj.id != root)]
        selection = SelectionService.instance()
        if previous and previous.hits[0] == hits[0]:
            index = previous.next_index(order)
        else:
            index = int(root != live[0].id and selection.primary_scene_object_id() == root)
        self._on_object_picked(order[index], mode)
        self._pick_cycle = _PickCycle(scope, point, hits, order, index, selection.revision)

    def _finalize_box_select(self, vp, x0, y0, x1, y1, mode):
        from infernux.engine.interaction import EditorInteractionCore

        self._pick_cycle = None
        ids = self._engine.pick_scene_objects_in_rect(x0, y0, x1, y1, vp.width, vp.height)
        if not ids and mode:
            return
        core = EditorInteractionCore.instance()
        with core.scene_objects.user_action("Box Select GameObjects"):
            if mode == ScenePickMode.TOGGLE:
                excluded = set(ids)
                current = core.selection.scene_object_ids()
                changed = core.selection.replace_scene_objects(
                    (oid for oid in current if oid not in excluded),
                    primary_object_id=core.selection.primary_scene_object_id(), owner_id="scene_view",
                )
            else:
                changed = core.selection.box_select_scene_objects(
                    ids, additive=mode == ScenePickMode.EXTEND, owner_id="scene_view")
            primary = core.selection.snapshot.primary
            if changed and primary is not None:
                core.navigation.reveal(primary, record_history=True, activate_panel=False)

    def _scene_point_hits(self, point, vp: ViewportInfo):
        """Collect ray hits and identify front targets resolved without GPU readback."""
        local_x, local_y = point
        if not self._engine or not (0 <= local_x <= vp.width and 0 <= local_y <= vp.height):
            return [], True

        world_ui_ids = ()
        icon_ids = tuple(self._engine.pick_scene_icon_object_ids(local_x, local_y, vp.width, vp.height))
        candidates = self._engine.pick_scene_object_ids(local_x, local_y, vp.width, vp.height)
        ray = self._engine.screen_to_world_ray(local_x, local_y, vp.width, vp.height)
        if ray is not None:
            from infernux.engine.runtime_screen_ui import pick_world_ui_object_ids
            from infernux.lib import SceneManager

            manager = SceneManager.instance()
            active_scene = manager.get_active_scene()
            # World-space Billboard UI is rendered against the Game Camera
            # basis even while the Scene view is using its independent editor
            # camera.  Feed the same camera into projection so clicking the
            # visible text surface selects the text itself.
            billboard_camera = (
                getattr(active_scene, "effective_game_camera", None)
                if active_scene is not None else None
            )
            world_ui_ids = pick_world_ui_object_ids(
                active_scene,
                (float(ray[0]), float(ray[1]), float(ray[2])),
                (float(ray[3]), float(ray[4]), float(ray[5])),
                manager.get_runtime_persistent_scene(),
                camera=billboard_camera or getattr(self._engine, "editor_camera", None),
                viewport_height=vp.height,
            )
            candidates = self._insert_ids_by_depth(
                candidates, world_ui_ids, local_x, local_y, vp.width, vp.height
            )

        # Particle output may have been discovered only by the previous GPU
        # pick. Keep that hit in the cycle even when a mesh now covers it.
        if self._pick_cycle and self._pick_cycle.point == point:
            sticky = [oid for oid in self._pick_cycle.hits
                      if oid not in candidates and _owns_particle_system(oid)]
            if sticky:
                candidates = self._insert_ids_by_depth(
                    candidates, sticky, local_x, local_y, vp.width, vp.height)

        # Editor icons are overlays. A mesh AABB behind one cannot win the click.
        ids = list(dict.fromkeys(int(oid) for oid in (*icon_ids, *candidates)
                                 if oid > 0 and oid not in _GIZMO_IDS))
        precise = bool(ids) and (ids[0] in icon_ids or ids[0] in world_ui_ids
                                 or not _has_mesh_pick_geometry(ids[0]))
        return ids, precise
