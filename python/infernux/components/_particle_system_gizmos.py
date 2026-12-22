"""ParticleSystem emitter-shape gizmos.

Mixed into :class:`infernux.components.particle_system.ParticleSystem`; methods use its state."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

from infernux.graph import (
    CoordinateSpace,
)
from infernux.particle import (
    EmitterShapeKind,
    SdfVolume,
)
from ._particle_system_support import (  # noqa: F401
    _RUNTIME_BATCH_IDS,
    _RUNTIME_BATCH_ID_LOCK,
    _particle_numpy,
    _is_skinned_mesh_source_document,
    _normalize_mesh_source_value,
    _resolve_skinned_mesh_source,
    _allocate_runtime_batch_id,
    ParticleBoundsMode,
    ParticleOffscreenPolicy,
    _decode_gpu_state_value,
)


class _ParticleGizmoMixin:
    """Draw authored emitter shapes as Scene gizmos."""

    def _emitter_shape_gizmo_matrix(self, shape_space: str) -> list[float]:
        if shape_space != "world":
            return list(self.transform.local_to_world_matrix())
        position = self.transform.position
        return [
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            float(position.x),
            float(position.y),
            float(position.z),
            1.0,
        ]

    def _sdf_emitter_shape_gizmo_matrix(self, emitter, shape) -> list[float]:
        interface = next(
            (
                item
                for item in emitter.data_interfaces
                if isinstance(item, SdfVolume)
                and item.stable_id == shape.sdf_interface
            ),
            None,
        )
        if interface is None:
            return self._emitter_shape_gizmo_matrix(shape.space.value)
        np = _particle_numpy()
        field_to_space = np.asarray(
            interface.field_to_space, dtype=np.float32
        ).reshape(4, 4)
        if interface.space is CoordinateSpace.WORLD:
            field_to_world = field_to_space
        else:
            emitter_to_world = np.asarray(
                self.transform.local_to_world_matrix(), dtype=np.float32
            ).reshape(4, 4, order="F")
            field_to_world = emitter_to_world @ field_to_space
        if not np.all(np.isfinite(field_to_world)):
            return self._emitter_shape_gizmo_matrix(shape.space.value)
        return field_to_world.reshape(-1, order="F").tolist()

    @staticmethod
    def _emitter_gizmo_color(index: int) -> tuple[float, float, float]:
        palette = (
            (1.0, 0.68, 0.22),
            (0.32, 0.82, 1.0),
            (0.56, 0.92, 0.42),
            (0.92, 0.48, 0.78),
        )
        return palette[index % len(palette)]

    def _draw_emitter_shape_gizmo(self, gizmos, shape) -> None:
        kind = shape.kind
        if kind is EmitterShapeKind.SPHERE:
            gizmos.draw_wire_sphere((0.0, 0.0, 0.0), float(shape.radius))
            return
        if kind is EmitterShapeKind.BOX:
            gizmos.draw_wire_cube((0.0, 0.0, 0.0), tuple(shape.dimensions))
            return
        if kind is EmitterShapeKind.CONE:
            self._draw_cone_emitter_gizmo(
                gizmos, float(shape.radius), float(shape.angle_degrees)
            )
            return
        if kind is EmitterShapeKind.MESH:
            bounds = self._mesh_emitter_gizmo_bounds(shape)
            if bounds is None:
                self._draw_emitter_origin_gizmo(gizmos)
                return
            minimum = bounds[:3]
            maximum = bounds[3:]
            center = tuple((low + high) * 0.5 for low, high in zip(minimum, maximum))
            size = tuple(max(0.0, high - low) for low, high in zip(minimum, maximum))
            gizmos.draw_wire_cube(center, size)
            return
        if kind is EmitterShapeKind.SDF:
            gizmos.draw_wire_cube((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
            return

        self._draw_emitter_origin_gizmo(gizmos)

    @staticmethod
    def _draw_emitter_origin_gizmo(gizmos) -> None:
        marker = 0.2
        gizmos.draw_line((-marker, 0.0, 0.0), (marker, 0.0, 0.0))
        gizmos.draw_line((0.0, -marker, 0.0), (0.0, marker, 0.0))
        gizmos.draw_line((0.0, 0.0, -marker), (0.0, 0.0, marker))

    def _mesh_emitter_gizmo_bounds(self, shape) -> tuple[float, ...] | None:
        reference = shape.mesh
        key = str(reference.guid or "").strip()
        if not key:
            return None
        cache = getattr(self, "_emitter_mesh_gizmo_bounds", None)
        if cache is None:
            cache = self._emitter_mesh_gizmo_bounds = {}
        if key in cache:
            return cache[key]
        try:
            mesh = self._resolve_mesh_shape(shape)
            bounds = tuple(float(value) for value in mesh.get_bounds())
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
            return None
        if len(bounds) != 6 or not all(math.isfinite(value) for value in bounds):
            return None
        cache[key] = bounds
        return bounds

    @staticmethod
    def _draw_cone_emitter_gizmo(gizmos, radius: float, angle_degrees: float) -> None:
        segments = 24
        radius = max(0.0, radius)
        gizmos.draw_wire_arc((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), radius, segments=segments)

        direction_length = max(1.0, radius * 2.0)
        if angle_degrees >= 90.0:
            gizmos.draw_wire_sphere((0.0, 0.0, 0.0), direction_length, segments=segments)
            return

        spread = math.tan(math.radians(max(0.0, angle_degrees))) * direction_length
        gizmos.draw_wire_arc(
            (0.0, 0.0, direction_length),
            (0.0, 0.0, 1.0),
            spread,
            segments=segments,
        )
        for index in range(8):
            angle = math.tau * index / 8.0
            end = (
                math.cos(angle) * spread,
                math.sin(angle) * spread,
                direction_length,
            )
            gizmos.draw_line((0.0, 0.0, 0.0), end)
