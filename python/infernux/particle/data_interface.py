"""Particle data-interface descriptors shared by both frontends."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, TypeAlias
import uuid

from infernux.graph.types import AssetReference, CoordinateSpace


class ParticleDataInterfaceError(ValueError):
    pass


class VectorFieldBoundary(str, Enum):
    ZERO = "zero"
    CLAMP = "clamp"
    REPEAT = "repeat"


class VectorFieldFilter(str, Enum):
    NEAREST = "nearest"
    LINEAR = "linear"


class SdfFilter(str, Enum):
    NEAREST = "nearest"
    LINEAR = "linear"


class MeshSampleMode(str, Enum):
    VERTEX = "vertex"
    EDGE = "edge"
    SURFACE = "surface"


def _identity_matrix() -> tuple[float, ...]:
    return (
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
        0.0,
        0.0,
        0.0,
        1.0,
    )


def _validate_identity(stable_id: str, name: str, label: str) -> None:
    if type(stable_id) is not str or not stable_id.strip():
        raise ParticleDataInterfaceError(f"{label} stable_id cannot be empty")
    if type(name) is not str or not name.strip():
        raise ParticleDataInterfaceError(f"{label} name cannot be empty")


def _validate_space(value: CoordinateSpace, label: str) -> CoordinateSpace:
    try:
        space = CoordinateSpace(value)
    except (TypeError, ValueError) as exc:
        raise ParticleDataInterfaceError(f"{label} space is invalid") from exc
    if space not in {CoordinateSpace.EMITTER_LOCAL, CoordinateSpace.WORLD}:
        raise ParticleDataInterfaceError(
            f"{label} space must be emitter_local or world"
        )
    return space


def _validate_matrix(value, label: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != 16:
        raise ParticleDataInterfaceError(f"{label} transform requires 16 values")
    try:
        result = tuple(float(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise ParticleDataInterfaceError(
            f"{label} transform values must be numeric"
        ) from exc
    if not all(math.isfinite(item) for item in result):
        raise ParticleDataInterfaceError(f"{label} transform must be finite")
    return result


@dataclass(frozen=True)
class VectorField:
    stable_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    name: str = "Vector Field"
    texture: AssetReference = AssetReference()
    space: CoordinateSpace = CoordinateSpace.WORLD
    field_to_space: tuple[float, ...] = field(default_factory=_identity_matrix)
    vector_scale: float = 1.0
    boundary: VectorFieldBoundary = VectorFieldBoundary.ZERO
    filtering: VectorFieldFilter = VectorFieldFilter.LINEAR

    kind = "vector_field"

    def __post_init__(self) -> None:
        _validate_identity(self.stable_id, self.name, "vector field")
        if not isinstance(self.texture, AssetReference):
            raise ParticleDataInterfaceError("vector field texture is invalid")
        object.__setattr__(self, "stable_id", self.stable_id.strip())
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "space", _validate_space(self.space, "vector field"))
        object.__setattr__(
            self,
            "field_to_space",
            _validate_matrix(self.field_to_space, "vector field"),
        )
        try:
            scale = float(self.vector_scale)
        except (TypeError, ValueError) as exc:
            raise ParticleDataInterfaceError(
                "vector field scale must be numeric"
            ) from exc
        if not math.isfinite(scale):
            raise ParticleDataInterfaceError("vector field scale must be finite")
        object.__setattr__(self, "vector_scale", scale)
        try:
            boundary = VectorFieldBoundary(self.boundary)
            filtering = VectorFieldFilter(self.filtering)
        except (TypeError, ValueError) as exc:
            raise ParticleDataInterfaceError(
                "vector field boundary or filtering mode is invalid"
            ) from exc
        object.__setattr__(self, "boundary", boundary)
        object.__setattr__(self, "filtering", filtering)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "stable_id": self.stable_id,
            "name": self.name,
            "texture": self.texture.to_dict(),
            "space": self.space.value,
            "field_to_space": list(self.field_to_space),
            "vector_scale": self.vector_scale,
            "boundary": self.boundary.value,
            "filtering": self.filtering.value,
        }


@dataclass(frozen=True)
class SdfVolume:
    """A signed-distance volume sampled by particle collision kernels.

    Source field coordinates use the canonical ``[-0.5, 0.5]^3`` domain. A
    ``+0.5`` offset maps that domain to texture UVW coordinates. The imported
    texture bake basis and ``field_to_space`` place the field in emitter-local
    or world space; samples outside the field never collide.
    """

    stable_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    name: str = "SDF Volume"
    texture: AssetReference = AssetReference()
    space: CoordinateSpace = CoordinateSpace.WORLD
    field_to_space: tuple[float, ...] = field(default_factory=_identity_matrix)
    distance_scale: float = 1.0
    filtering: SdfFilter = SdfFilter.LINEAR

    kind = "sdf_volume"

    def __post_init__(self) -> None:
        _validate_identity(self.stable_id, self.name, "SDF volume")
        if not isinstance(self.texture, AssetReference):
            raise ParticleDataInterfaceError("SDF volume texture is invalid")
        object.__setattr__(self, "stable_id", self.stable_id.strip())
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "space", _validate_space(self.space, "SDF volume"))
        object.__setattr__(
            self,
            "field_to_space",
            _validate_matrix(self.field_to_space, "SDF volume"),
        )
        try:
            scale = float(self.distance_scale)
            filtering = SdfFilter(self.filtering)
        except (TypeError, ValueError) as exc:
            raise ParticleDataInterfaceError(
                "SDF volume distance scale or filtering mode is invalid"
            ) from exc
        if not math.isfinite(scale) or scale <= 0.0:
            raise ParticleDataInterfaceError(
                "SDF volume distance scale must be finite and positive"
            )
        object.__setattr__(self, "distance_scale", scale)
        object.__setattr__(self, "filtering", filtering)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "stable_id": self.stable_id,
            "name": self.name,
            "texture": self.texture.to_dict(),
            "space": self.space.value,
            "field_to_space": list(self.field_to_space),
            "distance_scale": self.distance_scale,
            "filtering": self.filtering.value,
        }


@dataclass(frozen=True)
class MeshResourceBinding:
    """Compiler-generated static-mesh resource binding for GPU kernels."""

    stable_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    name: str = "Mesh Resource"
    mesh: AssetReference = AssetReference()
    mesh_parameter: str = ""
    space: CoordinateSpace = CoordinateSpace.EMITTER_LOCAL
    mesh_to_space: tuple[float, ...] = field(default_factory=_identity_matrix)

    kind = "mesh_resource"

    def __post_init__(self) -> None:
        _validate_identity(self.stable_id, self.name, "mesh resource")
        if not isinstance(self.mesh, AssetReference):
            raise ParticleDataInterfaceError("mesh resource asset is invalid")
        if type(self.mesh_parameter) is not str:
            raise ParticleDataInterfaceError("mesh resource parameter binding must be a string")
        object.__setattr__(self, "stable_id", self.stable_id.strip())
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "mesh_parameter", self.mesh_parameter.strip())
        object.__setattr__(self, "space", _validate_space(self.space, "mesh resource"))
        object.__setattr__(
            self,
            "mesh_to_space",
            _validate_matrix(self.mesh_to_space, "mesh resource"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "stable_id": self.stable_id,
            "name": self.name,
            "mesh": self.mesh.to_dict(),
            "mesh_parameter": self.mesh_parameter,
            "space": self.space.value,
            "mesh_to_space": list(self.mesh_to_space),
        }


@dataclass(frozen=True)
class ExternalTensorInterface:
    """Descriptor binding a read-only StructuredBuffer<float4> on particle descriptor set 4."""

    stable_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    name: str = "External Buffer"
    binding_slot: int = 0
    element_count: int = 0

    kind = "external_tensor"

    def __post_init__(self) -> None:
        _validate_identity(self.stable_id, self.name, "external tensor interface")
        object.__setattr__(self, "stable_id", self.stable_id.strip())
        object.__setattr__(self, "name", self.name.strip())
        if type(self.binding_slot) is not int or not 0 <= self.binding_slot < 8:
            raise ParticleDataInterfaceError(
                "ExternalTensorInterface set=4 binding_slot must be an int in [0, 7]"
            )
        if type(self.element_count) is not int or self.element_count < 0:
            raise ParticleDataInterfaceError(
                "ExternalTensorInterface element_count must be a non-negative int"
            )

    @property
    def expected_float_count(self) -> int:
        return int(self.element_count) * 4

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "stable_id": self.stable_id,
            "name": self.name,
            "binding_slot": int(self.binding_slot),
            "element_count": int(self.element_count),
        }

    @classmethod
    def from_dict(cls, data: Any) -> "ExternalTensorInterface":
        if not isinstance(data, dict):
            raise ParticleDataInterfaceError("ExternalTensorInterface requires a dict")
        return cls(
            stable_id=str(data.get("stable_id") or uuid.uuid4().hex),
            name=str(data.get("name") or "External Buffer"),
            binding_slot=int(data.get("binding_slot", 0)),
            element_count=int(data.get("element_count", 0)),
        )


ParticleDataInterface: TypeAlias = VectorField | SdfVolume | ExternalTensorInterface
ParticleRuntimeResource: TypeAlias = ParticleDataInterface | MeshResourceBinding


def particle_data_interface_from_dict(
    value: Any, location: str = "particle data interface"
) -> ParticleDataInterface:
    if type(value) is not dict or type(value.get("kind")) is not str:
        raise ParticleDataInterfaceError(f"{location} must be a typed object")
    kind = value["kind"]
    if kind == VectorField.kind:
        expected = {
            "kind",
            "stable_id",
            "name",
            "texture",
            "space",
            "field_to_space",
            "vector_scale",
            "boundary",
            "filtering",
        }
        if set(value) != expected:
            raise ParticleDataInterfaceError(f"{location} keys do not match VectorField")
        return VectorField(
            stable_id=value["stable_id"],
            name=value["name"],
            texture=AssetReference.from_dict(value["texture"]),
            space=value["space"],
            field_to_space=tuple(value["field_to_space"]),
            vector_scale=value["vector_scale"],
            boundary=value["boundary"],
            filtering=value["filtering"],
        )
    if kind == SdfVolume.kind:
        expected = {
            "kind",
            "stable_id",
            "name",
            "texture",
            "space",
            "field_to_space",
            "distance_scale",
            "filtering",
        }
        if set(value) != expected:
            raise ParticleDataInterfaceError(f"{location} keys do not match SdfVolume")
        return SdfVolume(
            stable_id=value["stable_id"],
            name=value["name"],
            texture=AssetReference.from_dict(value["texture"]),
            space=value["space"],
            field_to_space=tuple(value["field_to_space"]),
            distance_scale=value["distance_scale"],
            filtering=value["filtering"],
        )
    if kind == ExternalTensorInterface.kind:
        expected = {
            "kind",
            "stable_id",
            "name",
            "binding_slot",
            "element_count",
        }
        if set(value) != expected:
            raise ParticleDataInterfaceError(
                f"{location} keys do not match ExternalTensorInterface"
            )
        return ExternalTensorInterface(
            stable_id=value["stable_id"],
            name=value["name"],
            binding_slot=value["binding_slot"],
            element_count=value["element_count"],
        )
    raise ParticleDataInterfaceError(f"{location} kind {kind!r} is unsupported")


def particle_runtime_resource_from_dict(
    value: Any, location: str = "particle runtime resource"
) -> ParticleRuntimeResource:
    if type(value) is not dict or type(value.get("kind")) is not str:
        raise ParticleDataInterfaceError(f"{location} must be a typed object")
    if value["kind"] != MeshResourceBinding.kind:
        return particle_data_interface_from_dict(value, location)
    expected = {
        "kind",
        "stable_id",
        "name",
        "mesh",
        "mesh_parameter",
        "space",
        "mesh_to_space",
    }
    if set(value) != expected:
        raise ParticleDataInterfaceError(
            f"{location} keys do not match MeshResourceBinding"
        )
    return MeshResourceBinding(
        stable_id=value["stable_id"],
        name=value["name"],
        mesh=AssetReference.from_dict(value["mesh"]),
        mesh_parameter=value["mesh_parameter"],
        space=value["space"],
        mesh_to_space=tuple(value["mesh_to_space"]),
    )


__all__ = [
    "ExternalTensorInterface",
    "ParticleDataInterface",
    "ParticleDataInterfaceError",
    "MeshSampleMode",
    "SdfFilter",
    "SdfVolume",
    "VectorField",
    "VectorFieldBoundary",
    "VectorFieldFilter",
    "particle_data_interface_from_dict",
]
