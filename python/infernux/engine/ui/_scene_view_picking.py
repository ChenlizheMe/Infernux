"""SceneViewPickingMixin — extracted from SceneViewPanel."""
from __future__ import annotations

from dataclasses import dataclass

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


def _is_icon_only_pick_target(object_id: int) -> bool:
    """True for icon-picked objects that have no mesh AABB of their own.

    Particle systems use the same Scene icon path as lights and cameras. They
    must stay in that set so a mesh behind the spray cannot steal the click.
    """
    if object_id <= 0:
        return False
    return not _has_mesh_pick_geometry(object_id)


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
    additive: bool
    transient_token: str
    dragging: bool = False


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

    def _handle_picking_and_selection(self, ctx, vp, gizmo_consumed, overlay_hovered,
                                      is_scene_hovered, play_border_clr):
        """Classify each left press once, without publishing a click before a drag."""
        if self._camera_capture_active or ctx.is_mouse_button_down(1) or ctx.is_mouse_button_down(2):
            self._cancel_scene_selection()
        elif ctx.is_mouse_button_clicked(0):
            self._cancel_scene_selection()
            if is_scene_hovered and not gizmo_consumed and not overlay_hovered:
                from infernux.engine.interaction import TransientInteractionService

                additive = (self._is_ctrl_down(ctx) or ctx.is_key_down(_keys.KEY_LEFT_SHIFT)
                            or ctx.is_key_down(_keys.KEY_RIGHT_SHIFT))
                token = TransientInteractionService.instance().begin(
                    self.window_id, self._cancel_scene_selection, kind="scene_selection",
                    token_id=f"{self.window_id}:scene_selection",
                )
                self._selection_gesture = _SelectionGesture(vp.mouse_local(ctx), self.viewed_world_id, additive, token)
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

        if not ctx.is_mouse_button_down(0):
            self._cancel_scene_selection()
            if gesture.dragging:
                self._finalize_box_select(vp, x0, y0, x1, y1, gesture.additive)
            else:
                self._select_scene_point(vp, gesture.start, gesture.additive)
            return

        if gesture.dragging:
            left, right = vp.image_min_x + min(x0, x1), vp.image_min_x + max(x0, x1)
            top, bottom = vp.image_min_y + min(y0, y1), vp.image_min_y + max(y0, y1)
            color = Theme.ROLE_ACCENT
            ctx.draw_filled_rect(left, top, right, bottom, *color[:3], 0.13, 0.0)
            ctx.draw_rect(left, top, right, bottom, *color, dpi, 0.0)

    def _select_scene_point(self, vp, point, additive):
        picked_id = self._pick_scene_object(point, vp)
        world_ui_pick = picked_id in self._last_world_ui_pick_ids
        defer_mesh_selection = (
            not additive and picked_id > 0 and not world_ui_pick
            and picked_id not in self._last_scene_icon_pick_ids
            and _has_mesh_pick_geometry(picked_id)
        )
        if self._on_object_picked and not defer_mesh_selection:
            self._on_object_picked(picked_id, additive)
        # World UI has already been picked against its precise authored quad.
        if not world_ui_pick:
            self._request_scene_pick_refinement(
                point, vp, picked_id, additive, selection_deferred=defer_mesh_selection,
            )

    def _request_scene_pick_refinement(
        self,
        point,
        vp,
        cpu_picked_id: int,
        ctrl: bool,
        *,
        selection_deferred: bool = False,
    ) -> None:
        """Queue an authoritative GPU object-ID readback for the clicked pixel.

        CPU ray results keep scene icons, colliders and depth cycling available.
        Mesh candidates are not published until the one-frame-late GPU result
        confirms a visible pixel, because their CPU test is necessarily based on
        AABBs and imported characters can contain large empty regions. The GPU
        pass also makes GPU-only particle output clickable. Icon-only targets —
        including particle systems without mesh geometry — keep the click they
        already won.
        """
        self._pending_scene_pick = None
        # Additive picking builds a multi-selection; a deferred correction would
        # have to guess what to replace, so leave Ctrl-clicks to the ray path.
        # The GPU object-ID pass contains scene geometry, not editor-only icon
        # billboards. A native-confirmed icon click is final, even when its
        # owner also has a MeshRenderer.
        if not self._engine or ctrl or cpu_picked_id in getattr(self, "_last_scene_icon_pick_ids", ()):
            return

        local_x, local_y = point
        if local_x < 0 or local_y < 0 or local_x > vp.width or local_y > vp.height:
            return

        request_id = self._engine.request_scene_object_pick(
            local_x, local_y, vp.width, vp.height)
        if request_id <= 0:
            return
        from infernux.engine.interaction import SelectionService

        selection = SelectionService.instance()
        self._pending_scene_pick = {
            "request_id": request_id,
            "world_id": self.viewed_world_id,
            "x": local_x,
            "y": local_y,
            "width": vp.width,
            "height": vp.height,
            "cpu_id": int(cpu_picked_id),
            "cpu_candidates": list(self._pick_cycle_candidates),
            "cpu_cycle_index": int(self._pick_cycle_index),
            "selection_deferred": bool(selection_deferred),
            "selection_primary": selection.primary_scene_object_id(),
            "selection_revision": selection.revision,
            "document_id": str(getattr(self, "document_id", "") or ""),
        }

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

    def _merge_sticky_particle_candidates(self, ids, local_x, local_y, width, height):
        """Keep previously discovered particle hits across same-spot click cycles."""
        if not ids and not self._pick_cycle_candidates:
            return list(ids)

        viewport = (int(width), int(height))
        same_viewport = self._pick_cycle_last_viewport == viewport
        last_x, last_y = self._pick_cycle_last_mouse
        same_spot = abs(local_x - last_x) <= 3.0 and abs(local_y - last_y) <= 3.0
        if not (same_viewport and same_spot):
            return list(ids)

        sticky = [
            object_id
            for object_id in self._pick_cycle_candidates
            if object_id not in ids and _owns_particle_system(object_id)
        ]
        if not sticky:
            return list(ids)
        return self._insert_ids_by_depth(ids, sticky, local_x, local_y, width, height)

    def _poll_scene_object_pick(self):
        pending = getattr(self, "_pending_scene_pick", None)
        if not pending or not self._engine:
            return
        if pending["world_id"] != self.viewed_world_id:
            self._pending_scene_pick = None
            return
        result = self._engine.query_scene_object_pick(pending["request_id"])
        status = result.get("status", "unknown")
        if status == "pending":
            return
        self._pending_scene_pick = None

        from infernux.engine.interaction import SelectionService
        selection = SelectionService.instance()
        pending_revision = pending.get("selection_revision")
        pending_document_id = pending.get("document_id")
        if (
            (pending_revision is not None and selection.revision != int(pending_revision))
            or (
                pending_document_id is not None
                and str(getattr(self, "document_id", "") or "")
                != str(pending_document_id)
            )
        ):
            return
        cpu_id = int(pending["cpu_id"])
        selection_deferred = bool(pending.get("selection_deferred", False))
        expected_selection = (
            pending.get("selection_primary") if selection_deferred else cpu_id
        )
        if selection.primary_scene_object_id() != expected_selection:
            # Selection moved on since the click; don't fight the user.
            return

        if status != "completed":
            Debug.log_warning(f"Scene GPU picking failed: {result.get('error', status)}")
            # GPU picking is authoritative for mesh pixels, but a device or
            # readback failure must not make meshes impossible to select.
            if selection_deferred and cpu_id > 0 and self._on_object_picked:
                self._on_object_picked(cpu_id, False)
            return

        gpu_id = int(result.get("object_id", 0) or 0)
        if gpu_id in _GIZMO_IDS:
            return

        cpu_candidates = list(pending.get("cpu_candidates") or self._pick_cycle_candidates)

        # A mesh AABB was hit but the clicked pixel contains no rendered mesh.
        # Remove mesh-only ray candidates and clear the false selection. Scene
        # icons and collider-only targets remain governed by the CPU path.
        if gpu_id <= 0:
            if cpu_id <= 0 or not _has_mesh_pick_geometry(cpu_id):
                return
            remaining = [
                object_id for object_id in cpu_candidates
                if not _has_mesh_pick_geometry(object_id)
            ]
            self._pick_cycle_candidates = remaining
            self._pick_cycle_index = -1
            if self._on_object_picked:
                self._on_object_picked(0, False)
            return

        if gpu_id in cpu_candidates:
            merged = cpu_candidates
        else:
            merged = self._insert_ids_by_depth(
                cpu_candidates,
                [gpu_id],
                pending["x"],
                pending["y"],
                pending["width"],
                pending["height"],
            )
        self._pick_cycle_candidates = merged
        self._pick_cycle_last_mouse = (pending["x"], pending["y"])
        self._pick_cycle_last_viewport = (int(pending["width"]), int(pending["height"]))

        # Icon billboards (lights, cameras, particle systems, …) stay on top of
        # rendered geometry at the same pixel. Mesh AABB hits are still
        # corrected to the visible owner; a mesh behind a particle must not
        # replace the particle click.
        if cpu_id > 0 and _is_icon_only_pick_target(cpu_id):
            self._pick_cycle_index = merged.index(cpu_id) if cpu_id in merged else 0
            return
        if (
            cpu_id > 0
            and gpu_id > 0
            and cpu_id != gpu_id
            and _owns_particle_system(cpu_id)
            and not _owns_particle_system(gpu_id)
        ):
            self._pick_cycle_index = merged.index(cpu_id) if cpu_id in merged else 0
            return

        # Repeated clicks intentionally cycle through overlapping CPU
        # candidates. Once the visible front-most GPU owner is already part of
        # that candidate set, do not collapse an intentional back-layer choice
        # back onto it.
        cpu_cycle_index = int(pending.get("cpu_cycle_index", -1))
        if gpu_id in cpu_candidates and cpu_id != gpu_id and cpu_cycle_index > 0:
            self._pick_cycle_index = merged.index(cpu_id) if cpu_id in merged else 0
            if selection_deferred and self._on_object_picked:
                self._on_object_picked(cpu_id, False)
            return

        self._pick_cycle_index = merged.index(gpu_id) if gpu_id in merged else 0
        if cpu_id == gpu_id and not selection_deferred:
            return
        if self._on_object_picked:
            self._on_object_picked(gpu_id, False)

    def _cycle_pick_candidates(self, ids, local_x, local_y, width, height) -> int:
        if not ids:
            self._pick_cycle_candidates = []
            self._pick_cycle_index = -1
            return 0

        viewport = (int(width), int(height))
        same_viewport = self._pick_cycle_last_viewport == viewport
        last_x, last_y = self._pick_cycle_last_mouse
        same_spot = abs(local_x - last_x) <= 3.0 and abs(local_y - last_y) <= 3.0
        same_candidates = ids == self._pick_cycle_candidates
        if same_viewport and same_spot and same_candidates and self._pick_cycle_index >= 0:
            index = (self._pick_cycle_index + 1) % len(ids)
        else:
            index = 0
            current_id = self._current_scene_pick_id()
            if current_id in ids and _owns_particle_system(current_id):
                # Particle and mesh hits are equal candidates. A first click on
                # an already-selected particle must not jump to a mesh that only
                # won the AABB sort.
                index = ids.index(current_id)

        self._pick_cycle_candidates = ids
        self._pick_cycle_index = index
        self._pick_cycle_last_mouse = (local_x, local_y)
        self._pick_cycle_last_viewport = viewport
        return ids[index]

    @staticmethod
    def _current_scene_pick_id() -> int:
        from infernux.engine.interaction import SelectionService

        return int(SelectionService.instance().primary_scene_object_id() or 0)

    def _finalize_box_select(self, vp, x0, y0, x1, y1, additive):
        from infernux.engine.interaction import EditorInteractionCore

        self._pick_cycle_candidates = []
        self._pick_cycle_index = -1
        ids = self._engine.pick_scene_objects_in_rect(x0, y0, x1, y1, vp.width, vp.height)
        if not ids and additive:
            return
        core = EditorInteractionCore.instance()
        with core.scene_objects.user_action("Box Select GameObjects"):
            changed = core.selection.box_select_scene_objects(ids, additive=additive, owner_id="scene_view")
            primary = core.selection.snapshot.primary
            if changed and primary is not None:
                core.navigation.reveal(primary, record_history=True, activate_panel=False)

    def _pick_scene_object(self, point, vp: ViewportInfo) -> int:
        """Pick a single pixel, cycling through candidates on repeated clicks."""
        self._last_world_ui_pick_ids = ()
        self._last_scene_icon_pick_ids = ()
        if not self._engine:
            return 0

        local_x, local_y = point

        # Clamp within viewport
        if local_x < 0 or local_y < 0 or local_x > vp.width or local_y > vp.height:
            return 0

        icon_ids = tuple(self._engine.pick_scene_icon_object_ids(local_x, local_y, vp.width, vp.height))
        self._last_scene_icon_pick_ids = icon_ids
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
            self._last_world_ui_pick_ids = tuple(world_ui_ids)
            candidates = self._insert_ids_by_depth(
                candidates, world_ui_ids, local_x, local_y, vp.width, vp.height
            )

        # Scene icons are rendered as editor overlays, while mesh candidates
        # below are conservative world-space AABBs.  A large AABB can cross an
        # otherwise empty icon pixel and must not steal the click merely
        # because its near face is closer to the camera.  Keep native icon
        # depth ordering, then retain the remaining candidates so repeated
        # clicks can still cycle through overlapping scene objects.  Apply
        # this after world-UI insertion as well: the icon is still the visible
        # editor overlay at that pixel.
        if icon_ids:
            icon_id_set = set(icon_ids)
            candidates = [
                *icon_ids,
                *(candidate for candidate in candidates if candidate not in icon_id_set),
            ]

        # Filter invalid IDs and gizmo axis pseudo-IDs.
        ids = []
        for candidate in candidates:
            object_id = int(candidate)
            if object_id > 0 and object_id not in _GIZMO_IDS:
                ids.append(object_id)

        ids = self._merge_sticky_particle_candidates(
            ids, local_x, local_y, vp.width, vp.height)
        return self._cycle_pick_candidates(ids, local_x, local_y, vp.width, vp.height)
