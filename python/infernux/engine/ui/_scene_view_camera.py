"""SceneViewCameraMixin — extracted from SceneViewPanel."""
from __future__ import annotations


import math
from infernux.lib import InxGUIContext, InputManager
from .theme import Theme

# Gizmo handle IDs — must match C++ EditorTools constants


class SceneViewCameraMixin:
    """SceneViewCameraMixin method group for SceneViewPanel."""

    def _begin_camera_capture(self, ctx: InxGUIContext):
        restore_pos = (
            ctx.get_global_mouse_pos_x(),
            ctx.get_global_mouse_pos_y(),
        )
        mgr = InputManager.instance()
        mgr.set_editor_mouse_capture(True)
        if not mgr.is_editor_mouse_capture_active:
            return
        from infernux.engine.interaction import FocusService

        FocusService.instance().set_capture_owner("scene_view.camera")
        self._camera_capture_active = True
        self._camera_capture_restore_pos = restore_pos

    def _end_camera_capture(self, ctx: InxGUIContext | None = None):
        if not self._camera_capture_active:
            return
        InputManager.instance().set_editor_mouse_capture(False)
        from infernux.engine.interaction import FocusService

        focus = FocusService.instance()
        if focus.snapshot.capture_owner_id == "scene_view.camera":
            focus.set_capture_owner("")

        restore_pos = self._camera_capture_restore_pos
        self._camera_capture_active = False
        self._camera_capture_restore_pos = None
        self._send_camera_scroll(0.0)

        if ctx is not None:
            ctx.warp_mouse_global(*restore_pos)

    def _send_camera_scroll(self, scroll: float):
        if self._engine:
            self._engine.process_scene_view_input(
                0.0, False, False, 0.0, 0.0, scroll,
                False, False, False, False, False, False, False,
            )

    def _process_camera_gesture(self, ctx: InxGUIContext, viewport_hovered: bool):
        """Own the Scene drag gesture. Native input consumes relative motion."""
        mgr = InputManager.instance()
        if self._camera_capture_active and not mgr.is_editor_mouse_capture_active:
            # A focus change cancels navigation without a cursor warp.
            released = mgr.get_mouse_button_up(1) or mgr.get_mouse_button_up(2)
            still_held = mgr.get_mouse_button(1) or mgr.get_mouse_button(2)
            self._end_camera_capture(ctx if released and not still_held else None)

        if mgr.is_cursor_locked:
            return
        if viewport_hovered and not self._camera_capture_active:
            for button in (1, 2):
                if mgr.get_mouse_button_down(button) and mgr.get_editor_mouse_button(button):
                    self._begin_camera_capture(ctx)
                    self._fly_to_active = False
                    break
        if (viewport_hovered or self._camera_capture_active) and (scroll := ctx.get_mouse_wheel_delta()):
            self._send_camera_scroll(scroll)

    def _start_fly_to_orientation(self, target_yaw: float, target_pitch: float):
        """Start a smooth camera animation to a specific orientation."""
        cam = self._engine.editor_camera
        if not cam:
            return
        cur_pos = cam.position
        cur_dist = cam.focus_distance
        cur_yaw, cur_pitch = cam.rotation

        # Compute consistent focus from actual camera position to avoid
        # stale m_focusPoint causing an initial teleport/flash.
        yr = math.radians(cur_yaw)
        pr = math.radians(cur_pitch)
        cp = math.cos(pr)
        fwd = (math.sin(yr) * cp, -math.sin(pr), math.cos(yr) * cp)
        focus = (cur_pos.x + fwd[0] * cur_dist,
                 cur_pos.y + fwd[1] * cur_dist,
                 cur_pos.z + fwd[2] * cur_dist)

        self._fly_to_start_focus = focus
        self._fly_to_start_dist = cur_dist
        self._fly_to_start_yaw = cur_yaw
        self._fly_to_start_pitch = cur_pitch

        self._fly_to_target_focus = focus  # keep same focus point
        self._fly_to_target_dist = cur_dist    # keep same distance
        self._fly_to_target_yaw = target_yaw
        self._fly_to_target_pitch = target_pitch

        self._fly_to_elapsed = 0.0
        self._fly_to_duration = Theme.SCENE_ORIENT_FLY_DURATION
        self._fly_to_active = True

    def _tick_fly_to(self, dt: float):
        """Advance the fly-to animation by *dt* seconds."""
        self._fly_to_elapsed += dt
        t = min(self._fly_to_elapsed / self._fly_to_duration, 1.0)

        # Cubic ease-out for smooth deceleration
        t = 1.0 - (1.0 - t) ** 3

        # Interpolate focus point
        fx = self._fly_to_start_focus[0] + (self._fly_to_target_focus[0] - self._fly_to_start_focus[0]) * t
        fy = self._fly_to_start_focus[1] + (self._fly_to_target_focus[1] - self._fly_to_start_focus[1]) * t
        fz = self._fly_to_start_focus[2] + (self._fly_to_target_focus[2] - self._fly_to_start_focus[2]) * t

        # Interpolate distance
        dist = self._fly_to_start_dist + (self._fly_to_target_dist - self._fly_to_start_dist) * t

        # Interpolate yaw/pitch (shortest-path for yaw)
        yaw = self._lerp_angle(self._fly_to_start_yaw, self._fly_to_target_yaw, t)
        pitch = self._fly_to_start_pitch + (self._fly_to_target_pitch - self._fly_to_start_pitch) * t

        # Compute camera position from focus - forward * distance.
        yaw_rad = math.radians(yaw)
        pitch_rad = math.radians(pitch)
        cos_pitch = math.cos(pitch_rad)
        forward_x = math.sin(yaw_rad) * cos_pitch
        forward_y = -math.sin(pitch_rad)
        forward_z = math.cos(yaw_rad) * cos_pitch
        px = fx - forward_x * dist
        py = fy - forward_y * dist
        pz = fz - forward_z * dist

        self._engine.editor_camera.restore_state(
            px, py, pz, fx, fy, fz, dist, yaw, pitch
        )

        if t >= 1.0:
            self._fly_to_active = False

    def _capture_scene_camera_state(self):
        cam = self._engine.editor_camera if self._engine else None
        if cam is None:
            return None
        position = cam.position
        yaw, pitch = cam.rotation
        distance = float(cam.focus_distance)
        yaw_rad = math.radians(yaw)
        pitch_rad = math.radians(pitch)
        cos_pitch = math.cos(pitch_rad)
        forward = (
            math.sin(yaw_rad) * cos_pitch,
            -math.sin(pitch_rad),
            math.cos(yaw_rad) * cos_pitch,
        )
        return (
            float(position.x) + forward[0] * distance,
            float(position.y) + forward[1] * distance,
            float(position.z) + forward[2] * distance,
            distance,
            float(yaw),
            float(pitch),
            int(self._fly_to_last_obj_id),
            bool(self._fly_to_close),
        )

    def _animate_to_scene_camera_state(self, state) -> None:
        if state is None or not self._engine or not self._engine.editor_camera:
            return
        current = self._capture_scene_camera_state()
        if current is None:
            return
        self._fly_to_start_focus = (current[0], current[1], current[2])
        self._fly_to_start_dist = current[3]
        self._fly_to_start_yaw = current[4]
        self._fly_to_start_pitch = current[5]
        self._fly_to_target_focus = (state[0], state[1], state[2])
        self._fly_to_target_dist = state[3]
        self._fly_to_target_yaw = state[4]
        self._fly_to_target_pitch = state[5]
        self._fly_to_last_obj_id = int(state[6])
        self._fly_to_close = bool(state[7])
        self._fly_to_elapsed = 0.0
        self._fly_to_duration = 0.5
        self._fly_to_active = True

    def can_frame_object_by_id(self, object_id: int) -> bool:
        if (
            not self._engine
            or not self._engine.editor_camera
            or int(object_id or 0) <= 0
        ):
            return False
        from infernux.lib import SceneManager

        return bool(SceneManager.instance().find_runtime_object_by_id(int(object_id)))

    def frame_object_by_id(self, object_id: int) -> bool:
        if not self.can_frame_object_by_id(object_id):
            return False
        from infernux.lib import SceneManager

        obj = SceneManager.instance().find_runtime_object_by_id(int(object_id))
        return self.fly_to_object(obj)

    def fly_to_object(self, game_object):
        """Start a smooth camera animation to focus on *game_object*.

        Computes the bounding sphere of all MeshRenderers on the object
        (and children) and derives the camera distance using Unity's
        formula: distance = radius / sin(fov/2).

        World-space rotation is never changed — only the focus point and
        distance are animated so the object becomes visible from the
        current viewing direction.

        Alternates between a *far* (framing) and *close* (detail) distance
        on repeated double-clicks of the same object, like Unity.
        """
        if not self._engine or game_object is None:
            return False

        old_state = self._capture_scene_camera_state()
        if old_state is None:
            return False

        obj_id = game_object.id

        # Toggle near/far on repeated double-click of the same object
        target_close = (
            not self._fly_to_close
            if obj_id == self._fly_to_last_obj_id
            else False
        )

        center, radius = self._compute_object_bounds(game_object)

        # Target distance (Unity formula + small padding)
        cam = self._engine.editor_camera
        fov_deg = cam.fov
        half_fov_rad = math.radians(fov_deg * 0.5)
        sin_half = math.sin(half_fov_rad)
        if sin_half < 1e-6:
            sin_half = 1e-6
        far_dist = max(radius / sin_half * 1.2, 0.5)
        close_dist = far_dist * 0.4
        target_dist = close_dist if target_close else far_dist

        cur_yaw, cur_pitch = cam.rotation

        target_state = (
            float(center[0]),
            float(center[1]),
            float(center[2]),
            float(target_dist),
            float(cur_yaw),
            float(cur_pitch),
            int(obj_id),
            bool(target_close),
        )
        from infernux.engine.interaction import ViewCommandService

        return ViewCommandService.require().set_value(
            old_state,
            target_state,
            self._animate_to_scene_camera_state,
            description="Frame Selected",
        )

    def focus_on(self, x: float, y: float, z: float, distance: float = 10.0):
        """Focus camera on a point."""
        cam = self._engine.editor_camera if self._engine else None
        if cam:
            cam.focus_on(x, y, z, distance)

    def reset_camera(self):
        """Reset camera to default position."""
        cam = self._engine.editor_camera if self._engine else None
        if cam:
            cam.reset()

    def _align_object_to_camera(self, object_id: int = 0) -> bool:
        """Align the selected object's world transform to the editor camera."""
        if not self._engine:
            return False

        obj_id = int(object_id or 0)
        if obj_id <= 0:
            from infernux.engine.interaction import SelectionService

            obj_id = int(SelectionService.instance().primary_scene_object_id() or 0)
        if obj_id <= 0:
            obj_id = int(self._engine.get_selected_object_id() or 0)
        if obj_id <= 0:
            return False

        from infernux.lib import SceneManager
        obj = SceneManager.instance().find_runtime_object_by_id(obj_id)
        if obj is None:
            return False

        cam = self._engine.editor_camera
        cam_pos = cam.position
        cam_yaw, cam_pitch = cam.rotation

        from infernux.math import Vector3

        transform = obj.transform
        old_pos = (transform.position.x, transform.position.y, transform.position.z)
        old_euler = (transform.euler_angles.x, transform.euler_angles.y, transform.euler_angles.z)

        new_pos = Vector3(cam_pos.x, cam_pos.y, cam_pos.z)
        new_euler = Vector3(cam_pitch, cam_yaw, 0.0)

        from infernux.engine.interaction import ComponentCommandService

        return ComponentCommandService.require().execute_property_changes(
            [
                (
                    transform,
                    "position",
                    Vector3(*old_pos),
                    new_pos,
                    "Align Position",
                ),
                (
                    transform,
                    "euler_angles",
                    Vector3(*old_euler),
                    new_euler,
                    "Align Rotation",
                ),
            ],
            description="Align With View",
        )

