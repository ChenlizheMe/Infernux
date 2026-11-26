"""World-space UI frame shared by the UI renderer, gizmos and the Rect tool."""
from __future__ import annotations

import math


def resolve_world_ui_frame(component):
    """Resolve one free world UI element into the frame used by its renderer.

    UI editing remains strictly local for authored transforms. Billboard
    rectangles use the Game Camera plane because that is the plane rendered
    for gameplay-facing text, while the editor camera remains the Scene ray
    and picking camera.
    """
    if component is None or not component.is_world_space():
        return None
    game_object = getattr(component, "game_object", None)
    if game_object is None:
        return None

    width, height = (max(1.0, value) for value in component.get_resolved_size())
    from infernux.lib import Vector3
    from infernux.ui.inx_ui_screen_component import WORLD_UI_PIXELS_PER_UNIT

    pixels_per_unit = WORLD_UI_PIXELS_PER_UNIT
    transform = game_object.transform
    center = transform.position
    world_u = transform.transform_direction(Vector3(1.0, 0.0, 0.0))
    world_v = transform.transform_direction(Vector3(0.0, -1.0, 0.0))
    if bool(getattr(component, "world_billboard", False)):
        from infernux.lib import SceneManager

        scene = SceneManager.instance().get_active_scene()
        camera = getattr(scene, "effective_game_camera", None) if scene is not None else None
        camera_to_world = getattr(camera, "camera_to_world_matrix", None) if camera is not None else None
        if camera_to_world is not None:
            world_u = Vector3(float(camera_to_world[0][0]), float(camera_to_world[1][0]),
                              float(camera_to_world[2][0]))
            world_v = Vector3(-float(camera_to_world[0][1]), -float(camera_to_world[1][1]),
                              -float(camera_to_world[2][1]))
    scale_u = max(math.sqrt(sum(float(world_u[i]) ** 2 for i in range(3))), 1.0e-6)
    scale_v = max(math.sqrt(sum(float(world_v[i]) ** 2 for i in range(3))), 1.0e-6)
    axis_u = tuple(float(world_u[i]) / scale_u for i in range(3))
    axis_v = tuple(float(world_v[i]) / scale_v for i in range(3))
    pivot = component.pivot
    offset_u = (.5 - pivot.x) * width / pixels_per_unit
    offset_v = (pivot.y - .5) * height / pixels_per_unit
    center = tuple(float(center[i]) + float(world_u[i]) * offset_u + float(world_v[i]) * offset_v
                   for i in range(3))
    return {
        "object_id": int(component.game_object.id),
        "center": center,
        "axis_u": axis_u,
        "axis_v": axis_v,
        "half_size": (
            max(float(width) * scale_u / pixels_per_unit * 0.5, 0.001),
            max(float(height) * scale_v / pixels_per_unit * 0.5, 0.001),
        ),
        "axis_indices": (0, 1),
        "pixels_per_unit": pixels_per_unit,
        "scale_u": scale_u,
        "scale_v": scale_v,
    }


__all__ = ["resolve_world_ui_frame"]
