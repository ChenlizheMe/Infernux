"""Module-level types and helpers shared by ParticleSystem and its mixins."""

from __future__ import annotations


import itertools
import struct
import threading
from enum import Enum
from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

from infernux.graph import (
    AssetReference,
    ValueType,
)
from .value_document import is_component_ref_document


_RUNTIME_BATCH_IDS = itertools.count(1)
_RUNTIME_BATCH_ID_LOCK = threading.Lock()


@cache
def _particle_numpy():
    """Load NumPy when a particle transform needs it. Web may omit it."""
    try:
        import numpy
    except ModuleNotFoundError as exc:
        if exc.name != "numpy":
            raise
        return None
    return numpy


def _is_skinned_mesh_source_document(value) -> bool:
    return is_component_ref_document(value, "SkinnedMeshRenderer")


def _normalize_mesh_source_value(value, parameter_name: str) -> dict:
    """Normalize one Mesh value without turning it into particle state.

    Mesh parameters intentionally accept either an asset reference or a live
    SkinnedMeshRenderer reference. Both are graph-level values consumed by
    Sample Mesh; neither form is a per-particle attribute.
    """
    from infernux.components.ref_wrappers import ComponentRef

    if isinstance(value, ComponentRef):
        if value.component_type != "SkinnedMeshRenderer":
            raise TypeError(
                f"particle Mesh parameter {parameter_name!r} requires a Mesh asset "
                "or SkinnedMeshRenderer"
            )
        return value._serialize()
    if _is_skinned_mesh_source_document(value):
        return dict(value)
    if isinstance(value, AssetReference):
        return value.to_dict()
    if type(value) is dict:
        if value.get("$type") == "component_ref":
            raise TypeError(
                f"particle Mesh parameter {parameter_name!r} requires a Mesh asset "
                "or SkinnedMeshRenderer"
            )
        try:
            return AssetReference.from_dict(value).to_dict()
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"particle Mesh parameter {parameter_name!r} requires a Mesh asset "
                "or SkinnedMeshRenderer"
            ) from exc
    raise TypeError(
        f"particle Mesh parameter {parameter_name!r} requires a Mesh asset "
        "or SkinnedMeshRenderer"
    )


def _resolve_skinned_mesh_source(value, purpose: str):
    if not _is_skinned_mesh_source_document(value):
        return None
    from infernux.components.ref_wrappers import ComponentRef

    reference = ComponentRef._from_dict(value)
    component = reference.resolve()
    if component is None:
        raise RuntimeError(f"{purpose} cannot resolve its SkinnedMeshRenderer")
    native_getter = getattr(component, "_get_bound_native_component", None)
    native = native_getter() if callable(native_getter) else component
    if native is None or type(native).__name__ != "SkinnedMeshRenderer":
        raise RuntimeError(f"{purpose} requires a live SkinnedMeshRenderer")
    return native


def _allocate_runtime_batch_id() -> int:
    """Return a process-unique native graph identity.

    Scene object/component IDs are local to a serialized scene and can be
    reused while the previous scene is still being retired. Native particle
    lifetime therefore needs a separate process identity.
    """
    with _RUNTIME_BATCH_ID_LOCK:
        return next(_RUNTIME_BATCH_IDS)


class ParticleBoundsMode(str, Enum):
    AUTOMATIC = "automatic"
    MANUAL = "manual"


class ParticleOffscreenPolicy(str, Enum):
    ALWAYS_SIMULATE = "always_simulate"
    PAUSE_WHEN_OFFSCREEN = "pause_when_offscreen"


def _decode_gpu_state_value(raw: bytes, offset: int, value_type: ValueType):
    if value_type is ValueType.BOOL:
        return bool(struct.unpack_from("<I", raw, offset)[0])
    if value_type is ValueType.I32:
        return struct.unpack_from("<i", raw, offset)[0]
    if value_type is ValueType.U32:
        return struct.unpack_from("<I", raw, offset)[0]
    if value_type is ValueType.F32:
        return struct.unpack_from("<f", raw, offset)[0]
    component_count = {
        ValueType.VEC2: 2,
        ValueType.VEC3: 3,
        ValueType.VEC4: 4,
        ValueType.COLOR: 4,
    }.get(value_type)
    if component_count is not None:
        return tuple(struct.unpack_from(f"<{component_count}f", raw, offset))
    if value_type is ValueType.MAT3:
        return tuple(
            component
            for column in range(3)
            for component in struct.unpack_from("<3f", raw, offset + column * 16)
        )
    if value_type is ValueType.MAT4:
        return tuple(struct.unpack_from("<16f", raw, offset))
    raise RuntimeError(
        f"GPU particle state sample cannot decode {value_type.value!r} attributes"
    )
