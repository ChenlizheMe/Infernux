"""Backend-neutral value and coordinate-space types for authored graphs."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import lru_cache

from infernux.engine.path_utils import portable_path


BUILTIN_MESH_GUID_PREFIX = "builtin-mesh:"
BUILTIN_MESH_NAMES = (
    "Cube",
    "Sphere",
    "Capsule",
    "Cylinder",
    "Plane",
    "Quad",
)


def builtin_mesh_reference(name: str) -> "AssetReference":
    normalized = str(name).strip()
    if normalized not in BUILTIN_MESH_NAMES:
        raise ValueError(f"unknown built-in Mesh {name!r}")
    return AssetReference(f"{BUILTIN_MESH_GUID_PREFIX}{normalized}")


def builtin_mesh_name(reference: "AssetReference") -> str:
    guid = str(reference.guid)
    if not guid.startswith(BUILTIN_MESH_GUID_PREFIX):
        return ""
    name = guid[len(BUILTIN_MESH_GUID_PREFIX) :]
    if name not in BUILTIN_MESH_NAMES or reference.path_hint:
        raise ValueError(f"invalid built-in Mesh reference {reference.to_dict()!r}")
    return name


class ValueType(str, Enum):
    BOOL = "bool"
    I32 = "i32"
    U32 = "u32"
    F32 = "f32"
    VEC2 = "vec2"
    VEC3 = "vec3"
    VEC4 = "vec4"
    COLOR = "color"
    MAT3 = "mat3"
    MAT4 = "mat4"
    STRING = "string"
    ASSET_REF = "asset_ref"
    TEXTURE2D = "texture2d"
    MESH = "mesh"
    CURVE = "curve"
    GRADIENT = "gradient"


class CoordinateSpace(str, Enum):
    NONE = "none"
    EMITTER_LOCAL = "emitter_local"
    SIMULATION = "simulation"
    WORLD = "world"
    VIEW = "view"
    BILLBOARD = "billboard"
    BAKE_BASIS = "bake_basis"


@dataclass(frozen=True, eq=False)
class AssetReference:
    guid: str = ""
    path_hint: str = ""

    def __post_init__(self) -> None:
        if type(self.guid) is not str or type(self.path_hint) is not str:
            raise TypeError("asset reference guid and path_hint must be strings")
        object.__setattr__(self, "guid", self.guid.strip())
        object.__setattr__(self, "path_hint", portable_path(self.path_hint.strip()))

    def to_dict(self) -> dict[str, str]:
        return {"guid": self.guid, "path_hint": self.path_hint}

    @classmethod
    def from_dict(cls, value) -> "AssetReference":
        if type(value) is not dict:
            return cls()
        guid = value.get("guid", "")
        path_hint = value.get("path_hint", "")
        return cls(
            guid if type(guid) is str else "",
            path_hint if type(path_hint) is str else "",
        )

    def __bool__(self) -> bool:
        return bool(self.guid)

    def __eq__(self, other) -> bool:
        if isinstance(other, AssetReference):
            return self.guid == other.guid
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.guid)


@dataclass(frozen=True, order=True)
class TypeRef:
    value_type: ValueType
    space: CoordinateSpace = CoordinateSpace.NONE

    def __post_init__(self) -> None:
        object.__setattr__(self, "value_type", ValueType(self.value_type))
        object.__setattr__(self, "space", CoordinateSpace(self.space))
        if self.space is not CoordinateSpace.NONE and self.value_type not in {
            ValueType.VEC2,
            ValueType.VEC3,
            ValueType.VEC4,
        }:
            raise ValueError("coordinate spaces are only valid on vector values")

    def to_dict(self) -> dict[str, str]:
        return {"value_type": self.value_type.value, "space": self.space.value}

    @classmethod
    def from_dict(cls, value) -> "TypeRef":
        if type(value) is not dict or len(value) != 2 or "value_type" not in value or "space" not in value:
            raise ValueError("type reference requires value_type and space")
        kind, space = value["value_type"], value["space"]
        if cls is TypeRef and type(kind) is str and type(space) is str:
            return _decoded_type_ref(kind, space)
        return cls(ValueType(kind), CoordinateSpace(space))


@lru_cache(maxsize=128)
def _decoded_type_ref(kind: str, space: str) -> TypeRef:
    # Decoded instructions repeatedly use the same small set of immutable
    # signatures. TypeRef validates both enum values and their combination.
    return TypeRef(ValueType(kind), CoordinateSpace(space))


class TypeSystem:
    """Portable connection and numeric-unification rules."""

    _SCALAR = frozenset({ValueType.I32, ValueType.U32, ValueType.F32})
    _DIMENSIONS = {
        ValueType.I32: 1,
        ValueType.U32: 1,
        ValueType.F32: 1,
        ValueType.VEC2: 2,
        ValueType.VEC3: 3,
        ValueType.VEC4: 4,
        ValueType.COLOR: 4,
    }

    _NUMERIC = frozenset(
        {
            ValueType.I32,
            ValueType.U32,
            ValueType.F32,
            ValueType.VEC2,
            ValueType.VEC3,
            ValueType.VEC4,
            ValueType.COLOR,
        }
    )
    _SPATIAL_SPACES = frozenset(
        {
            CoordinateSpace.EMITTER_LOCAL,
            CoordinateSpace.SIMULATION,
            CoordinateSpace.WORLD,
        }
    )

    def spaces_compatible(self, source: TypeRef, target: TypeRef) -> bool:
        """Return whether two types can share or convert coordinate spaces.

        Untyped (``none``) vectors are raw numbers and may enter any spatial
        slot. Emitter-local, simulation, and world ``vec3`` values convert
        through the IR. View/billboard/bake spaces stay explicit.
        """
        if source.space is target.space:
            return True
        if source.space is CoordinateSpace.NONE or target.space is CoordinateSpace.NONE:
            return True
        return (
            source.space in self._SPATIAL_SPACES
            and target.space in self._SPATIAL_SPACES
        )

    def needs_space_conversion(self, source: TypeRef, target: TypeRef) -> bool:
        return (
            source.space is not target.space
            and source.space is not CoordinateSpace.NONE
            and target.space is not CoordinateSpace.NONE
            and source.space in self._SPATIAL_SPACES
            and target.space in self._SPATIAL_SPACES
        )

    def adaptation_ops(
        self,
        source: TypeRef,
        target: TypeRef,
        *,
        semantic: str = "direction",
    ) -> tuple[tuple[str, TypeRef, dict[str, str]], ...]:
        """Return IR steps that adapt *source* onto *target*.

        Combining two spatial vectors in one math node still requires matching
        spaces. Wiring a world position into Set Position (simulation) inserts
        ``convert_space`` instead of rejecting the link.
        """
        if source == target:
            return ()
        if source.value_type not in self._NUMERIC or target.value_type not in self._NUMERIC:
            raise TypeError(f"cannot adapt {source} to {target}")
        if not self.spaces_compatible(source, target):
            raise TypeError(
                f"cannot convert {source.space.value} to {target.space.value}"
            )
        if semantic not in {"position", "direction", "vector"}:
            raise ValueError(f"unsupported space conversion semantic {semantic!r}")
        steps: list[tuple[str, TypeRef, dict[str, str]]] = []
        current = source
        if (
            self.needs_space_conversion(current, target)
            and current.value_type is ValueType.VEC3
        ):
            converted = TypeRef(ValueType.VEC3, target.space)
            steps.append(
                (
                    "convert_space",
                    converted,
                    {
                        "from": current.space.value,
                        "to": target.space.value,
                        "semantic": semantic,
                    },
                )
            )
            current = converted
        if current.value_type is not target.value_type:
            if not self.can_resize_numeric(current, target):
                raise TypeError(f"cannot resize numeric input {current} to {target}")
            steps.append(
                (
                    "numeric_resize",
                    TypeRef(target.value_type, target.space),
                    {},
                )
            )
        elif current.space is not target.space:
            if (
                current.value_type is ValueType.VEC3
                and target.value_type is ValueType.VEC3
            ):
                steps.append(
                    (
                        "convert_space",
                        target,
                        {
                            "from": current.space.value,
                            "to": target.space.value,
                            "semantic": semantic,
                        },
                    )
                )
            else:
                steps.append(("numeric_resize", target, {}))
        return tuple(steps)

    def can_connect(self, source: TypeRef, target: TypeRef) -> bool:
        if source == target:
            return True
        if not self.spaces_compatible(source, target):
            return False
        if source.value_type is target.value_type:
            return True
        if {source.value_type, target.value_type} == {
            ValueType.VEC4,
            ValueType.COLOR,
        }:
            return True
        return source.value_type in {ValueType.I32, ValueType.U32} and target.value_type is ValueType.F32

    def numeric_dimension(self, value: TypeRef) -> int:
        try:
            return self._DIMENSIONS[value.value_type]
        except KeyError as exc:
            raise TypeError(f"{value} is not a numeric scalar or vector") from exc

    def can_resize_numeric(self, source: TypeRef, target: TypeRef) -> bool:
        """Return whether prefix truncation/zero extension can reach *target*."""
        if source.value_type not in self._NUMERIC or target.value_type not in self._NUMERIC:
            return False
        if not self.spaces_compatible(source, target):
            return False
        if target.value_type in {ValueType.I32, ValueType.U32}:
            return source.value_type is target.value_type
        return True

    def resize_numeric_value(self, value, source: TypeRef, target: TypeRef):
        """Apply the numeric_resize IR contract to a host-side value."""
        if not self.can_resize_numeric(source, target):
            raise TypeError(f"cannot resize numeric value from {source} to {target}")
        source_dimension = self.numeric_dimension(source)
        target_dimension = self.numeric_dimension(target)
        components = list(value) if source_dimension > 1 else [value]
        if len(components) != source_dimension:
            raise ValueError(f"numeric value requires {source_dimension} components")
        if target_dimension == 1:
            return float(components[0]) if target.value_type is ValueType.F32 else int(components[0])
        if source_dimension == 1:
            return [float(components[0])] * target_dimension
        return [float(components[index]) if index < source_dimension else 0.0
                for index in range(target_dimension)]

    def fixed_numeric_target(self, source: TypeRef, declared: TypeRef) -> TypeRef:
        """Resolve a fixed port shape while preserving a compatible vector space."""
        target_space = declared.space
        if (
            self.numeric_dimension(declared) > 1
            and target_space is CoordinateSpace.NONE
        ):
            target_space = source.space
        target = TypeRef(declared.value_type, target_space)
        if not self.can_resize_numeric(source, target):
            raise TypeError(f"cannot resize numeric input {source} to fixed port type {target}")
        return target

    def unify_numeric(self, left: TypeRef, right: TypeRef) -> TypeRef:
        if left.value_type not in self._NUMERIC or right.value_type not in self._NUMERIC:
            raise TypeError(f"numeric operation cannot use {left} and {right}")
        if (
            left.space is not CoordinateSpace.NONE
            and right.space is not CoordinateSpace.NONE
            and left.space != right.space
        ):
            raise TypeError(
                f"numeric operation cannot mix {left.space.value} and {right.space.value}"
            )
        result_space = (
            left.space
            if left.space is not CoordinateSpace.NONE
            else right.space
        )
        if left == right:
            return left
        if left.value_type in self._SCALAR and right.value_type in self._SCALAR:
            if ValueType.F32 in {left.value_type, right.value_type}:
                return TypeRef(ValueType.F32, result_space)
            if left.value_type != right.value_type:
                raise TypeError("signed and unsigned integers require an explicit cast")
            return TypeRef(left.value_type, result_space)
        if left.value_type == right.value_type:
            return TypeRef(left.value_type, result_space)
        if left.value_type is ValueType.COLOR and right.value_type is ValueType.VEC4:
            return TypeRef(ValueType.VEC4, result_space)
        if left.value_type is ValueType.VEC4 and right.value_type is ValueType.COLOR:
            return TypeRef(ValueType.VEC4, result_space)
        dimension = max(self.numeric_dimension(left), self.numeric_dimension(right))
        result_kind = {
            2: ValueType.VEC2,
            3: ValueType.VEC3,
            4: ValueType.COLOR
            if left.value_type is ValueType.COLOR and right.value_type is ValueType.COLOR
            else ValueType.VEC4,
        }.get(dimension)
        if result_kind is None:
            raise TypeError(f"numeric operation cannot promote {left} and {right}")
        return TypeRef(result_kind, result_space)


PORTABLE_TYPE_SYSTEM = TypeSystem()


__all__ = [
    "AssetReference",
    "CoordinateSpace",
    "PORTABLE_TYPE_SYSTEM",
    "TypeRef",
    "TypeSystem",
    "ValueType",
]
