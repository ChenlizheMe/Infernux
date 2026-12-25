"""Strict value codecs shared by Python serialization surfaces."""
from __future__ import annotations

from dataclasses import dataclass
import copy
from enum import Enum
from functools import cache
import math
from typing import Any, Callable
from .value_ownership import UNSET, value_world


@dataclass(frozen=True)
class ValueCodecDescriptor:
    """One active value codec contract.

    A codec must own both directions and a side-effect-free validation step.
    ``can_decode`` receives either ``FieldMetadata`` or a field-type token.
    """

    name: str
    can_encode: Callable[[Any], bool]
    can_decode: Callable[[Any], bool]
    encode: Callable[[Any, str, "ValueCodecRegistry"], Any]
    validate: Callable[[Any, Any, str, "ValueCodecRegistry"], None]
    decode: Callable[[Any, Any, str, "ValueCodecRegistry"], Any]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("value codec name must be a non-empty string")
        for field_name in ("can_encode", "can_decode", "encode", "validate", "decode"):
            if not callable(getattr(self, field_name)):
                raise TypeError(f"value codec {self.name!r} {field_name} must be callable")

    @property
    def identity(self) -> str:
        return self.name


class ValueCodecRegistry:
    """Current-schema codec registry with validate-before-decode semantics."""

    BUILTIN_CODEC_NAME = "infernux.current-schema"

    def __init__(self) -> None:
        self._codecs: list[ValueCodecDescriptor] = []
        self._builtin_codec = ValueCodecDescriptor(
            name=self.BUILTIN_CODEC_NAME,
            can_encode=lambda _value: True,
            can_decode=lambda _field: True,
            encode=lambda value, path, registry: registry._encode_builtin(value, path),
            validate=lambda value, field, path, registry: registry._validate_builtin(value, field, path),
            decode=lambda value, field, path, registry: registry._decode_builtin(value, field, path),
        )
        self._codecs.append(self._builtin_codec)

    @property
    def descriptors(self) -> tuple[ValueCodecDescriptor, ...]:
        """Return the active codecs in dispatch order."""
        return tuple(self._codecs)

    def register_codec(self, descriptor: ValueCodecDescriptor) -> None:
        if not isinstance(descriptor, ValueCodecDescriptor):
            raise TypeError("register_codec requires a ValueCodecDescriptor")
        if any(codec.name == descriptor.name for codec in self._codecs):
            raise ValueError(f"value codec {descriptor.name!r} is already registered")
        self._codecs.insert(len(self._codecs) - 1, descriptor)

    def encode(self, value: Any, path: str = "value") -> Any:
        for codec in self._codecs:
            if codec.can_encode(value):
                encoded = codec.encode(value, path, self)
                self._validate_encoded_document(
                    encoded,
                    path,
                    allow_custom_type=codec is not self._builtin_codec,
                )
                return encoded
        raise AssertionError("the built-in codec must be the final encode fallback")

    def validate(self, value: Any, field_meta_or_type: Any, path: str = "value") -> None:
        self._validated_decoder(value, field_meta_or_type, path)

    def _validated_decoder(self, value: Any, field_meta_or_type: Any, path: str) -> ValueCodecDescriptor:
        codec = self._select_decoder(field_meta_or_type)
        codec.validate(value, field_meta_or_type, path, self)
        return codec

    def decode(self, value: Any, field_meta_or_type: Any, path: str = "value", *, _owner_world_id=UNSET) -> Any:
        # Concrete scene refs and SO decoders establish their own provenance.
        # A declared GameObject field may also hold a pure Prefab asset value.
        if _owner_world_id is UNSET:
            return self._decode(value, field_meta_or_type, path)
        with value_world(_owner_world_id):
            return self._decode(value, field_meta_or_type, path)

    def _decode(self, value: Any, field_meta_or_type: Any, path: str = "value") -> Any:
        codec = self._validated_decoder(value, field_meta_or_type, path)
        return codec.decode(value, field_meta_or_type, path, self)

    def _select_decoder(self, field_meta_or_type: Any) -> ValueCodecDescriptor:
        for codec in self._codecs:
            if codec.can_decode(field_meta_or_type):
                return codec
        raise AssertionError("the built-in codec must be the final decode fallback")

    def _encode_builtin(self, value: Any, path: str) -> Any:
        value_type = type(value)
        is_enum = isinstance(value, Enum)
        if not is_enum and hasattr(value_type, "__members__"):
            from infernux.lib import _Infernux
            is_enum = getattr(_Infernux, value_type.__name__, None) is value_type
        if is_enum:
            from .value_document import make_enum
            from ._enum_values import enum_value_name
            return make_enum(value_type.__qualname__, enum_value_name(value,path))
        from infernux.graph.ramp import AnimationCurve, Gradient
        if isinstance(value, (AnimationCurve, Gradient)):
            return self._encode_builtin(value.to_dict(), path)
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError(f"{path}: floating-point values must be finite")
            return value
        if isinstance(value, (bool, int, str, type(None))):
            return value
        from .adaptive_list import AdaptiveListProxy
        if isinstance(value, (list, tuple, AdaptiveListProxy)):
            return [self.encode(item, f"{path}[{index}]") for index, item in enumerate(value)]
        if isinstance(value, dict):
            if not all(isinstance(key, str) for key in value):
                raise TypeError(f"{path}: serialized dictionary keys must be strings")
            return {key: self.encode(item, f"{path}.{key}") for key, item in value.items()}

        from .serializable_object import SerializableObject
        if isinstance(value, SerializableObject):
            return value._serialize()

        from .ref_wrappers import ComponentRef, GameObjectRef, MaterialRef, PrefabRef
        if isinstance(value, ComponentRef):
            return value._serialize()
        if isinstance(value, GameObjectRef):
            from .value_document import make_game_object_ref
            return make_game_object_ref(value.persistent_id)
        if isinstance(value, PrefabRef):
            return value._serialize()
        if isinstance(value, MaterialRef):
            from .value_document import make_asset_ref
            return make_asset_ref("Material", value.guid)

        from ._serialize_helpers import _serialize_asset_ref, serialize_vec
        asset_document = _serialize_asset_ref(value)
        if asset_document is not None:
            return asset_document

        if hasattr(value, "id") and hasattr(value, "name") and hasattr(value, "transform"):
            from .value_document import make_game_object_ref
            return make_game_object_ref(int(value.id))

        try:
            from infernux.core.material import Material
        except ImportError:
            Material = None
        if Material is not None and isinstance(value, Material):
            guid = MaterialRef._extract_guid(value)
            if not guid:
                raise ValueError(f"{path}: Material must have an asset GUID")
            from .value_document import make_asset_ref
            return make_asset_ref("Material", guid)

        vector = serialize_vec(value)
        if vector is not None:
            if not all(math.isfinite(item) for item in vector):
                raise ValueError(f"{path}: vector values must be finite")
            return vector

        value_type = type(value)
        raise TypeError(
            f"{path}: unsupported serialized value type "
            f"'{value_type.__module__}.{value_type.__qualname__}'"
        )

    def _validate_builtin(self, value: Any, field_meta_or_type: Any, path: str) -> None:
        from .fields import FieldType

        field_type, element_type = self._field_parts(field_meta_or_type)
        ref_types = self._reference_field_types()

        if value is None:
            if field_type not in ref_types and field_type not in {
                FieldType.UNKNOWN,
                FieldType.SERIALIZABLE_OBJECT,
            }:
                raise TypeError(f"{path}: {field_type.name} field cannot be null")
            return

        if field_type == FieldType.BOOL:
            if type(value) is not bool:
                raise TypeError(f"{path}: BOOL field requires a boolean")
            return
        if field_type == FieldType.INT:
            if type(value) is not int:
                raise TypeError(f"{path}: INT field requires an integer")
            return
        if field_type == FieldType.FLOAT:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{path}: FLOAT field requires a number")
            if not math.isfinite(float(value)):
                raise ValueError(f"{path}: FLOAT field must be finite")
            return
        if field_type == FieldType.STRING:
            if not isinstance(value, str):
                raise TypeError(f"{path}: STRING field requires a string")
            return
        if field_type == FieldType.ANIMATION_CURVE:
            from infernux.graph.ramp import AnimationCurve
            try:
                AnimationCurve.from_dict(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}: invalid AnimationCurve: {exc}") from exc
            return
        if field_type == FieldType.GRADIENT:
            from infernux.graph.ramp import Gradient
            try:
                Gradient.from_dict(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}: invalid Gradient: {exc}") from exc
            return

        if field_type == FieldType.SERIALIZABLE_OBJECT:
            if not isinstance(value, dict):
                raise TypeError(f"{path}: SERIALIZABLE_OBJECT field requires an object")
            from .serializable_object import SerializableObject
            SerializableObject._validate_document(
                value, path, expected_class=getattr(field_meta_or_type, "serializable_class", None),
            )
            return

        if field_type == FieldType.LIST:
            from .adaptive_list import AdaptiveListProxy
            if not isinstance(value, (list, AdaptiveListProxy)):
                raise TypeError(f"{path}: LIST field requires an array")
            element_field = self._list_element_field(
                field_meta_or_type, element_type or FieldType.UNKNOWN, path
            )
            for index, item in enumerate(value):
                self.validate(item, element_field, f"{path}[{index}]")
            return

        vector_sizes = {
            FieldType.VEC2: 2,
            FieldType.VEC3: 3,
            FieldType.VEC4: 4,
        }
        if field_type in vector_sizes:
            self._validate_vector(value, vector_sizes[field_type], path)
            return
        if field_type == FieldType.COLOR:
            if not isinstance(value, (list, tuple)) or len(value) != 4:
                raise TypeError(f"{path}: COLOR field requires exactly four numbers")
            numbers = self._require_numbers(value, path, "COLOR")
            if not all(math.isfinite(item) for item in numbers):
                raise ValueError(f"{path}: COLOR values must be finite")
            return
        if field_type == FieldType.ENUM:
            self._validate_enum(value, field_meta_or_type, path)
            return

        if field_type in ref_types:
            if not isinstance(value, dict):
                raise TypeError(f"{path}: {field_type.name} field requires a reference document")
            document_type = self._validate_typed_document(value, path)
            self._require_reference_document_type(document_type, value, field_type, field_meta_or_type, path)
            return

        if field_type != FieldType.UNKNOWN:
            raise TypeError(f"{path}: unsupported value for {field_type.name}")

        if isinstance(value, list):
            for index, item in enumerate(value):
                self.validate(item, FieldType.UNKNOWN, f"{path}[{index}]")
            return
        if isinstance(value, dict):
            if not all(isinstance(key, str) for key in value):
                raise TypeError(f"{path}: serialized dictionary keys must be strings")
            self._reject_reserved_document_fields(value, path)
            document_type = self._validate_typed_document(value, path)
            if document_type is not None:
                return
            for key, item in value.items():
                self.validate(item, FieldType.UNKNOWN, f"{path}.{key}")
            return
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{path}: floating-point values must be finite")
        if isinstance(value, (bool, int, float, str)):
            return
        raise TypeError(f"{path}: unsupported value for {field_type.name}")

    def _decode_builtin(self, value: Any, field_meta_or_type: Any, path: str) -> Any:
        from .fields import FieldType, normalize_rgba
        from ._serialize_helpers import deserialize_dict_ref, make_null_ref

        field_type, element_type = self._field_parts(field_meta_or_type)
        if value is None:
            return make_null_ref(field_type, field_meta_or_type)
        if field_type in {FieldType.BOOL, FieldType.INT, FieldType.STRING}:
            return value
        if field_type == FieldType.FLOAT:
            return float(value)
        if field_type == FieldType.ANIMATION_CURVE:
            from infernux.graph.ramp import AnimationCurve
            return AnimationCurve.from_dict(value)
        if field_type == FieldType.GRADIENT:
            from infernux.graph.ramp import Gradient
            return Gradient.from_dict(value)
        if field_type == FieldType.SERIALIZABLE_OBJECT:
            from .serializable_object import SerializableObject
            return SerializableObject._deserialize(value)
        if field_type == FieldType.LIST:
            element_field = self._list_element_field(
                field_meta_or_type, element_type or FieldType.UNKNOWN, path
            )
            return [self._decode(item, element_field, f"{path}[{index}]") for index, item in enumerate(value)]

        from infernux.math import Vector2, Vector3, vec4f
        vector_types = {
            FieldType.VEC2: Vector2,
            FieldType.VEC3: Vector3,
            FieldType.VEC4: vec4f,
        }
        if field_type in vector_types:
            return vector_types[field_type](*self._require_numbers(value, path, "vector"))
        if field_type == FieldType.COLOR:
            return normalize_rgba(self._require_numbers(value, path, "COLOR"))
        if field_type == FieldType.ENUM:
            from ._enum_values import resolve_enum_name
            return resolve_enum_name(field_meta_or_type.enum_type,value["name"],path)

        if isinstance(value, list):
            return [self._decode(item, FieldType.UNKNOWN, f"{path}[{index}]") for index, item in enumerate(value)]
        if isinstance(value, dict):
            decoded = deserialize_dict_ref(value)
            if decoded is value:
                return {
                    key: self._decode(item, FieldType.UNKNOWN, f"{path}.{key}")
                    for key, item in value.items()
                }
            return decoded
        return value

    @staticmethod
    def _field_parts(field_meta_or_type: Any) -> tuple[Any, Any]:
        if hasattr(field_meta_or_type, "field_type"):
            return field_meta_or_type.field_type, getattr(field_meta_or_type, "element_type", None)
        return field_meta_or_type, None

    @staticmethod
    def _list_element_field(field_meta_or_type: Any, element_type: Any, path: str) -> Any:
        from .fields import FieldType

        is_default = path.endswith(".default") or ".default[" in path
        if (not is_default and getattr(field_meta_or_type, "fixed_shape", None) is None
                and element_type in (FieldType.BOOL, FieldType.INT, FieldType.FLOAT, FieldType.STRING)):
            return FieldType.UNKNOWN
        if not hasattr(field_meta_or_type, "field_type"):
            return element_type
        element_field = copy.copy(field_meta_or_type)
        element_field.field_type = element_type
        element_field.element_type = None
        if element_type == FieldType.SERIALIZABLE_OBJECT:
            element_field.serializable_class = field_meta_or_type.element_class
        return element_field

    @staticmethod
    @cache
    def _reference_field_types() -> frozenset[Any]:
        from .fields import FieldType
        return frozenset((
            FieldType.GAME_OBJECT,
            FieldType.COMPONENT,
            FieldType.MATERIAL,
            FieldType.TEXTURE,
            FieldType.SHADER,
            FieldType.ASSET,
        ))

    @staticmethod
    def _validate_vector(value: Any, size: int, path: str) -> None:
        if not isinstance(value, (list, tuple)) or len(value) != size:
            raise TypeError(f"{path}: vector field requires exactly {size} numbers")
        numbers = ValueCodecRegistry._require_numbers(value, path, "vector")
        if not all(math.isfinite(item) for item in numbers):
            raise ValueError(f"{path}: vector field values must be finite")

    @staticmethod
    def _require_numbers(value: Any, path: str, kind: str) -> list[float]:
        if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value):
            raise TypeError(f"{path}: {kind} values must be numbers")
        return [float(item) for item in value]

    @staticmethod
    def _validate_enum(value: Any, field_meta: Any, path: str) -> None:
        from .value_document import ENUM

        if not isinstance(value, dict) or ValueCodecRegistry._validate_typed_document(value, path) != ENUM:
            raise TypeError(f"{path}: ENUM field requires an exact enum document")
        enum_type = getattr(field_meta, "enum_type", None)
        if enum_type is None or enum_type.__qualname__ != value["enum_type"]:
            raise ValueError(f"{path}: unknown enum type {value['enum_type']!r}")
        from ._enum_values import resolve_enum_name
        resolve_enum_name(enum_type,value["name"],path)

    @staticmethod
    def _validate_encoded_document(value: Any, path: str, *, allow_custom_type: bool = False) -> None:
        if value is None or type(value) in {bool, int, str}:
            return
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError(f"{path}: encoded floating-point values must be finite")
            return
        if isinstance(value, list):
            for index, item in enumerate(value):
                ValueCodecRegistry._validate_encoded_document(
                    item,
                    f"{path}[{index}]",
                    allow_custom_type=allow_custom_type,
                )
            return
        if isinstance(value, dict):
            if not all(isinstance(key, str) for key in value):
                raise TypeError(f"{path}: encoded dictionary keys must be strings")
            if not allow_custom_type:
                ValueCodecRegistry._reject_reserved_document_fields(value, path)
            from .value_document import TYPE_KEY
            if TYPE_KEY in value and not allow_custom_type:
                document_type = ValueCodecRegistry._validate_typed_document(value, path)
                from .value_document import ASSET_REF
                if document_type == ASSET_REF:
                    return
            for key, item in value.items():
                ValueCodecRegistry._validate_encoded_document(
                    item,
                    f"{path}.{key}",
                    allow_custom_type=allow_custom_type,
                )
            return
        raise TypeError(f"{path}: codec produced non-document value {type(value).__qualname__}")

    @staticmethod
    def _reject_reserved_document_fields(value: dict, path: str) -> None:
        reserved = sorted(
            key for key in value if key.startswith("__") and key.endswith("__")
        )
        if reserved:
            raise ValueError(f"{path}: reserved document fields are not supported: {reserved}")

    @staticmethod
    def _validate_typed_document(value: dict, path: str) -> str | None:
        from .value_document import (
            TYPE_KEY,
            ENUM,
            GAME_OBJECT_REF,
            COMPONENT_REF,
            ASSET_REF,
            SERIALIZABLE_OBJECT,
        )

        if TYPE_KEY not in value:
            return None
        document_type = value.get(TYPE_KEY)
        if not isinstance(document_type, str):
            raise TypeError(f"{path}: typed value document requires a string {TYPE_KEY}")
        if document_type == ENUM:
            if set(value) != {TYPE_KEY, "enum_type", "name"}:
                raise ValueError(f"{path}: enum document has unknown or missing fields")
            if not isinstance(value["enum_type"], str) or not isinstance(value["name"], str):
                raise TypeError(f"{path}: enum type and member names must be strings")
            return document_type

        if document_type == GAME_OBJECT_REF:
            if set(value) != {TYPE_KEY, "object_id"}:
                raise ValueError(f"{path}: GameObjectRef document has unknown or missing fields")
            target_id = value["object_id"]
            if type(target_id) is not int or target_id < 0:
                raise TypeError(f"{path}: GameObjectRef id must be a non-negative integer")
            return document_type

        if document_type == COMPONENT_REF:
            if set(value) - {"component_id"} != {TYPE_KEY, "game_object_id", "component_type"}:
                raise ValueError(f"{path}: ComponentRef document has unknown or missing fields")
            if type(value["game_object_id"]) is not int or value["game_object_id"] < 0:
                raise TypeError(f"{path}: ComponentRef go_id must be a non-negative integer")
            if not isinstance(value["component_type"], str):
                raise TypeError(f"{path}: ComponentRef type_name must be a string")
            if type(value.get("component_id", 0)) is not int or value.get("component_id", 0) < 0:
                raise TypeError(f"{path}: ComponentRef component_id must be a non-negative integer")
            return document_type

        if document_type == ASSET_REF:
            if not {"asset_type", "guid"} <= value.keys():
                raise ValueError(f"{path}: asset reference document requires asset_type and guid")
            if not isinstance(value["asset_type"], str) or not isinstance(value["guid"], str):
                raise TypeError(f"{path}: asset reference values must be strings")
            from infernux.core.asset_reference_types import asset_type_registry

            if asset_type_registry.get(value["asset_type"]) is None:
                raise ValueError(f"{path}: unknown asset reference type {value['asset_type']!r}")
            return document_type

        if document_type == SERIALIZABLE_OBJECT:
            from .serializable_object import SerializableObject
            SerializableObject._validate_document(value, path)
            return document_type

        raise ValueError(f"{path}: unknown typed value document {document_type!r}")

    @staticmethod
    def _require_reference_document_type(
        document_type: str | None,
        value: dict,
        field_type: Any,
        field_meta: Any,
        path: str,
    ) -> None:
        from .fields import FieldType
        from .value_document import GAME_OBJECT_REF, COMPONENT_REF, ASSET_REF

        if field_type == FieldType.COMPONENT:
            if document_type != COMPONENT_REF:
                raise TypeError(f"{path}: COMPONENT field contains the wrong reference type")
            return
        if field_type == FieldType.GAME_OBJECT:
            if document_type == GAME_OBJECT_REF:
                return
            if document_type == ASSET_REF and value["asset_type"] == "Prefab":
                return
            raise TypeError(f"{path}: GAME_OBJECT field contains the wrong reference type")
        if document_type != ASSET_REF:
            raise TypeError(f"{path}: {field_type.name} field contains the wrong reference type")

        expected_asset_type = {
            FieldType.MATERIAL: "Material",
            FieldType.TEXTURE: "Texture",
            FieldType.SHADER: "Shader",
        }.get(field_type)
        if field_type == FieldType.ASSET:
            expected_asset_type = str(
                getattr(field_meta, "asset_type", "") or ""
            ).strip()
            if not expected_asset_type:
                raise ValueError(f"{path}: ASSET field has no asset_type contract")
        from infernux.core.asset_reference_types import asset_type_registry

        descriptor = asset_type_registry.require(expected_asset_type)
        expected = descriptor.type_id
        actual = asset_type_registry.require(value["asset_type"]).type_id
        if actual not in (descriptor.compatible_types or (expected,)):
            raise TypeError(f"{path}: {field_type.name} field requires {expected_asset_type} reference data")


VALUE_CODECS = ValueCodecRegistry()
