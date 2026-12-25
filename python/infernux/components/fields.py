"""
Serialized Field Decorator for InxComponent.

This module provides the @serialized_field decorator that marks class attributes
as serializable and inspector-visible fields.

Usage:
    class MyComponent(InxComponent):
        speed: float = serialized_field(default=5.0, range=(0, 100), tooltip="Movement speed")
        name: str = serialized_field(default="Player")
        target: 'GameObject' = serialized_field(default=None)
"""

from enum import Enum, auto
from typing import Any, Tuple, Optional, Type, Dict, Mapping, Callable, TYPE_CHECKING, ClassVar, get_origin
from dataclasses import dataclass
import copy
import os
import sys
import weakref
from types import MappingProxyType
from infernux.debug import Debug

if TYPE_CHECKING:
    from .component import InxComponent
    from infernux.field_schema import FieldSchema


_MISSING = object()
# Resolved once; the descriptor avoids a module import on every field write.
_notify_value_changed = None


def _active_write_barrier(instance):
    # Undo is an editor service. Looking up the live owner also handles a
    # manager created after this descriptor, without searching Player storage.
    undo = sys.modules.get("infernux.engine.undo")
    if undo is None:
        return None
    manager_type = getattr(undo, "UndoManager", None)
    manager = manager_type.instance() if manager_type is not None else None
    if manager is None or not getattr(manager, "has_active_write_barrier", False):
        return None
    if getattr(instance, "_is_destroyed", False) or getattr(instance, "_inf_deserializing", False):
        return None
    return manager


# ═══════════════════════════════════════════════════════════════════════════
#  Unity-style Annotated[] markers
#
#  These mirror Unity's field attributes and attach to plain type-annotated
#  fields without requiring serialized_field()::
#
#      from typing import Annotated
#      from infernux.components import InxComponent, Range, Tooltip, Header
#
#      class Player(InxComponent):
#          health: int = 100                                    # auto-serialized
#          speed: Annotated[float, Range(0, 20), Tooltip("m/s")] = 5.0
#          title: Annotated[str, Header("UI"), Multiline] = ""
#          debug_id: Annotated[int, HideInInspector] = 0        # serialized, hidden
#          scratch: Annotated[int, NonSerialized] = 0           # not serialized
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class Range:
    """Numeric range constraint. Inspector shows a slider plus a separate input box."""
    lo: float
    hi: float
    slider: bool = True


@dataclass(frozen=True)
class Tooltip:
    """Hover text shown in the Inspector."""
    text: str


@dataclass(frozen=True)
class Header:
    """Bold group header rendered above this field."""
    text: str


@dataclass(frozen=True)
class Space:
    """Vertical spacing before this field."""
    height: float = 8.0


@dataclass(frozen=True)
class Group:
    """Collapsible group; consecutive fields with the same name fold together."""
    name: str


@dataclass(frozen=True)
class InfoText:
    """Dimmed description line rendered below the field."""
    text: str


@dataclass(frozen=True)
class DragSpeed:
    """Override the default drag speed for numeric fields."""
    speed: float


@dataclass(frozen=True)
class RequiredComponent:
    """GAME_OBJECT fields: only accept objects carrying this C++ component."""
    type_name: str


@dataclass(frozen=True)
class FormerlySerializedAs:
    """Declare the previous authored name used by a hot-reloaded field.

    The marker is consumed only by the field-schema migration transaction. It
    does not keep a compatibility alias on the component class after commit.
    """

    name: str


@dataclass(frozen=True)
class FixedShape:
    """Inline fixed-length list column hint, e.g. ``Annotated[list[float], FixedShape(16)]``."""

    length: int


@dataclass(frozen=True)
class Precision:
    """Explicit scalar/list storage precision override (e.g. ``float64``, ``int64``, ``float16``)."""

    dtype: str


def canonical_float32(value: float) -> float:
    """Canonicalize a Python 64-bit float to exact IEEE-754 binary32 precision."""
    import math as _math
    import struct as _struct

    f = float(value)
    if _math.isnan(f) or _math.isinf(f):
        return f
    if f > 3.4028234663852886e38:
        return float("inf")
    if f < -3.4028234663852886e38:
        return float("-inf")
    return _struct.unpack("<f", _struct.pack("<f", f))[0]


class _MarkerSentinel:
    """Base for value-less markers usable as ``Marker`` or ``Marker()``."""
    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)

    def __repr__(self):  # pragma: no cover - cosmetic
        return type(self).__name__


class Multiline(_MarkerSentinel):
    """STRING fields: render a multiline text box."""


class ReadOnly(_MarkerSentinel):
    """Field is visible but not editable in the Inspector."""


class HideInInspector(_MarkerSentinel):
    """Unity semantics: field IS serialized but not shown in the Inspector."""


class NonSerialized(_MarkerSentinel):
    """Field is neither serialized nor shown (annotation-level hide_field)."""


class HDR(_MarkerSentinel):
    """COLOR fields: allow HDR (> 1.0) values in the colour picker."""


# Canonical RGBA storage — identical to material property ptype-7:
# a plain Python ``list[float]`` of length 4: ``[r, g, b, a]``.
RGBA_DEFAULT: list[float] = [1.0, 1.0, 1.0, 1.0]


def normalize_rgba(value: Any) -> list[float]:
    """Normalize any RGBA input to material-compatible ``[r, g, b, a]``."""
    if value is None:
        return list(RGBA_DEFAULT)
    if isinstance(value, (list, tuple)) and not isinstance(value, (str, bytes)):
        if len(value) >= 3:
            r, g, b = float(value[0]), float(value[1]), float(value[2])
            a = float(value[3]) if len(value) > 3 else 1.0
            return [r, g, b, a]
    return list(RGBA_DEFAULT)


def snapshot_rgba(value: Any) -> list[float]:
    """Return a fresh RGBA list for undo / copy storage."""
    return list(normalize_rgba(value))


def rgba_equal(a: Any, b: Any) -> bool:
    """Compare two RGBA values (list/tuple/material JSON)."""
    return normalize_rgba(a) == normalize_rgba(b)


def is_rgba_storage(value: Any) -> bool:
    """True when *value* uses canonical RGBA component storage."""
    if isinstance(value, (str, bytes)):
        return False
    if type(value) is list and len(value) == 4:
        return all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in value)
    return False


class Color:
    """Type annotation + factory for ``FieldType.COLOR`` fields.

    **Runtime storage is always** ``[r, g, b, a]`` **(plain list)** — the same
    representation as material shader properties (ptype 7).  Call
    ``Color(r, g, b, a)`` to build a default; the return value is a list, not
    a ``Color`` instance.

    Example::

        class MyComp(InxComponent):
            tint: Color = Color(1.0, 0.5, 0.2)
    """

    def __new__(cls, r: float = 1.0, g: float = 1.0, b: float = 1.0, a: float = 1.0):
        if isinstance(r, (tuple, list)) and not isinstance(r, (str, bytes)):
            return normalize_rgba(r)
        return [float(r), float(g), float(b), float(a)]


class FieldType(Enum):
    """Supported field types for serialization and inspector rendering."""
    INT = auto()
    FLOAT = auto()
    BOOL = auto()
    STRING = auto()
    VEC2 = auto()
    VEC3 = auto()
    VEC4 = auto()
    COLOR = auto()
    GAME_OBJECT = auto()  # Reference to another GameObject
    COMPONENT = auto()     # Reference to a component
    MATERIAL = auto()      # Reference to a Material asset
    TEXTURE = auto()       # Reference to a Texture asset
    SHADER = auto()        # Reference to a Shader asset
    ASSET = auto()         # Generic asset reference
    ENUM = auto()
    LIST = auto()
    SERIALIZABLE_OBJECT = auto()  # Custom data class (SerializableObject subclass)
    ANIMATION_CURVE = auto()  # Reusable authored AnimationCurve value
    GRADIENT = auto()         # Reusable authored color Gradient value
    UNKNOWN = auto()


@dataclass
class FieldMetadata:
    """Metadata for a serialized field."""
    name: str
    field_type: FieldType
    default: Any
    range: Optional[Tuple[float, float]] = None  # (min, max) for numeric types
    tooltip: str = ""
    display_name_key: str = ""  # Optional editor i18n key for the field label
    readonly: bool = False
    header: str = ""  # Group header shown above this field
    space: float = 0.0  # Vertical space before this field
    enum_type: Optional[Type[Enum]] = None  # For ENUM fields (or str for lazy resolve)
    enum_labels: Optional[list] = None  # Override display names for ENUM members
    element_type: Optional[FieldType] = None  # For LIST fields
    group: str = ""  # Collapsible group name (fields sharing the same group are folded together)
    info_text: str = ""  # Non-editable description shown below the field (dimmed)
    multiline: bool = False  # STRING: use multiline text input widget
    slider: bool = True  # When range is set, True = slider widget, False = bounded drag
    drag_speed: Optional[float] = None  # Override default drag speed (None = type default)
    required_component: Optional[str] = None  # For GAME_OBJECT: only accept objects with this C++ component
    visible_when: Optional[Callable] = None  # fn(component) → bool; hides field when False
    element_class: Optional[Type] = None       # For LIST: the SerializableObject subclass for elements
    serializable_class: Optional[Type] = None  # For SERIALIZABLE_OBJECT: the concrete class to instantiate
    component_type: Optional[str] = None       # For COMPONENT (ComponentRef): target component type name
    hdr: bool = False                            # For COLOR: allow HDR mode toggle
    curve_non_negative: bool = False             # For ANIMATION_CURVE: clamp edited values to >= 0
    asset_type: Optional[str] = None             # For ASSET: registered asset type name (e.g. "AudioClip", "AnimStateMachine")
    hidden: bool = False                         # Unity HideInInspector: serialized but not rendered
    former_names: tuple[str, ...] = ()            # Current-session hot-reload sources; never persisted aliases.
    precision: Optional[str] = None              # Explicit or Unity-default numeric precision ("float32", "int32", "float64", "int64", ...)
    fixed_shape: Optional[int] = None            # FixedShape(N) inline list hint
    _allow_dynamic_list: bool = False            # True when unannotated or heterogeneous list allows UNKNOWN element_type

    # For internal use
    python_type: Optional[Type] = None
    getter: Optional[Callable] = None
    setter: Optional[Callable] = None
    field_id: Optional[str] = None  # None uses the current declaration name.

    def __post_init__(self) -> None:
        if self.precision is None:
            if self.field_type == FieldType.FLOAT:
                self.precision = "float32"
            elif self.field_type == FieldType.INT:
                if type(self.default) is int and not (-2147483648 <= self.default <= 2147483647):
                    self.precision = "int64"
                else:
                    self.precision = "int32"
        if self.field_id is not None and (
            not isinstance(self.field_id, str)
            or not self.field_id
            or self.field_id != self.field_id.strip()
        ):
            raise ValueError("field_id must be a non-empty string without surrounding whitespace")
        requires_asset_type = self.field_type == FieldType.ASSET or (
            self.field_type == FieldType.LIST
            and self.element_type == FieldType.ASSET
        )
        if not requires_asset_type:
            return
        token = str(self.asset_type or "").strip()
        if not token:
            raise ValueError(
                "ASSET serialized fields require an explicit asset_type"
            )
        from infernux.core.asset_reference_types import asset_type_registry

        try:
            descriptor = asset_type_registry.require(token)
        except KeyError as exc:
            raise ValueError(
                f"unknown serialized asset_type {token!r}"
            ) from exc
        self.asset_type = descriptor.type_id


# An explicit formal-default operation, never ordinary copy/assignment.
_DEFAULT_VALUE_OWNER = object()
_DEFAULT_OWNER_UNSET = object()
_DIRECT_FIELD_TYPES = (FieldType.INT, FieldType.FLOAT, FieldType.BOOL, FieldType.STRING, FieldType.ENUM)


def _is_object_default(metadata):
    return (metadata.field_type == FieldType.SERIALIZABLE_OBJECT
            or metadata.field_type == FieldType.LIST and metadata.element_type == FieldType.SERIALIZABLE_OBJECT)


def copy_serialized_field_default(metadata: FieldMetadata, *, _owner_world_id=_DEFAULT_OWNER_UNSET) -> Any:
    """Copy and normalize the default using the ordinary field-write contract."""
    # Only exact built-in scalars are safe to share. A numeric subclass can
    # carry mutable state, and a declaration can still require range clamping.
    default = metadata.default
    if type(default) in (int, float, bool, str, type(None)):
        if metadata.range is None and metadata.field_type in _DIRECT_FIELD_TYPES:
            return default
        return normalize_runtime_field_value(default, metadata)
    if metadata.field_type in (FieldType.VEC2, FieldType.VEC3, FieldType.VEC4):
        return normalize_runtime_field_value(default, metadata)
    if _is_object_default(metadata):
        # Known SO defaults are Python data. Do not swallow their copy/binding
        # errors and silently reuse the shared mutable declaration object.
        if _owner_world_id is _DEFAULT_OWNER_UNSET:
            from .value_ownership import typed_creation_owner
            _owner_world_id = typed_creation_owner()
        value = copy.deepcopy(metadata.default, {_DEFAULT_VALUE_OWNER: _owner_world_id})
        return normalize_runtime_field_value(value, metadata)
    try:
        value = copy.deepcopy(metadata.default)
    except Exception:
        # Native-backed defaults are not always deepcopyable.  Preserve the
        # established initialization behavior for those values.
        value = metadata.default
    return normalize_runtime_field_value(value, metadata)


class SerializedFieldDescriptor:
    """
    Descriptor that handles get/set for serialized fields.
    This enables proper attribute access while maintaining metadata.
    
    Uses weak references to automatically clean up values when instances
    are garbage collected, preventing memory leaks.

    Numeric fields (INT, FLOAT, BOOL, VEC2, VEC3, VEC4) are backed by the
    C++ ComponentDataStore for cache-friendly batch access.  The CDS
    identifiers are stamped on this descriptor by ``_cds_bridge.register_class``.
    """
    
    def __init__(self, metadata: FieldMetadata):
        self.metadata = metadata
        self._explicit_type_options: frozenset[str] = frozenset()
        # Scalar fields without a range contract round-trip through the raw
        # value: normalize/resolve would only return the same object.
        self._direct_value = metadata.range is None and metadata.field_type in _DIRECT_FIELD_TYPES
        # Only materialization/set/attach boundaries bind source values.
        # Getters never inspect owner metadata or recursively walk values.
        from .value_ownership import is_owned_reference_field
        self._owner_value_boundary = is_owned_reference_field(metadata)
        # CDS backing (set by _cds_bridge when the class is published; None =
        # Python storage).  Native accessors are cached on the descriptor so the
        # hot path never resolves the extension module or imports the bridge.
        self._cds_class_id: Optional[int] = None
        self._cds_field_id: Optional[int] = None
        self._cds_type_code: Optional[int] = None
        self._cds_native_get: Optional[Callable[..., Any]] = None
        self._cds_native_set: Optional[Callable[..., None]] = None
        self._cds_wrap: Optional[Callable[[Any], Any]] = None

    def __set_name__(self, owner: Type, name: str):
        self.metadata.name = name
        # Register this field in the owner class
        if '_serialized_fields_' not in owner.__dict__:
            owner._serialized_fields_ = {}
        owner._serialized_fields_[name] = self.metadata

    def clone_for_owner(self):
        """Keep storage specializations when a concrete component binds a field."""
        descriptor = type(self)(self.metadata)
        descriptor._explicit_type_options = self._explicit_type_options
        return descriptor

    @staticmethod
    def _preferred_list_unboxed_kind(metadata: FieldMetadata) -> Optional[str]:
        elem = metadata.element_type
        prec = metadata.precision
        if elem == FieldType.FLOAT:
            return prec if prec in ("float32", "float64") else "float32"
        if elem == FieldType.INT:
            return prec if prec in ("int32", "int64") else "int32"
        if elem == FieldType.BOOL:
            return "bool"
        if elem == FieldType.VEC2:
            return "vec2"
        if elem == FieldType.VEC3:
            return "vec3"
        if elem == FieldType.VEC4:
            return "vec4"
        return None

    def _uses_list_proxy(self):
        metadata = self.metadata
        return (
            metadata.fixed_shape is not None
            or self._owner_value_boundary
            or metadata.element_type in _REFERENCE_FIELD_TYPES
            or metadata.element_type in (FieldType.VEC2, FieldType.VEC3, FieldType.VEC4)
        )

    def _get_or_create_list_proxy(self, instance):
        from .adaptive_list import AdaptiveListProxy

        proxies = instance.__dict__.get("_adaptive_list_proxies")
        if proxies is None:
            proxies = {}
            instance.__dict__["_adaptive_list_proxies"] = proxies
        existing = proxies.get(self.metadata.name)
        if existing is not None:
            return existing

        values = instance.__dict__.get("_field_values")
        raw_init = _MISSING
        if values is not None:
            raw_init = values.get(self.metadata.name, _MISSING)
        if raw_init is _MISSING:
            if _is_object_default(self.metadata):
                from .value_ownership import receiver_owner
                raw_init = copy_serialized_field_default(
                    self.metadata, _owner_world_id=receiver_owner(instance)
                )
            else:
                raw_init = copy_serialized_field_default(self.metadata)
            if self._owner_value_boundary:
                from .value_ownership import bind_scene_value, receiver_owner
                raw_init = bind_scene_value(raw_init, self.metadata, receiver_owner(instance))

        if isinstance(raw_init, AdaptiveListProxy):
            raw_init = raw_init.copy()

        proxy = AdaptiveListProxy(
            raw_init if raw_init is not None else (),
            preferred_kind=self._preferred_list_unboxed_kind(self.metadata),
            fixed_length=self.metadata.fixed_shape,
            owner=instance,
            field_name=self.metadata.name,
            metadata=self.metadata,
        )
        proxies[self.metadata.name] = proxy
        if values is None:
            values = {}
            instance.__dict__["_field_values"] = values
        values[self.metadata.name] = proxy
        return proxy

    def _notify_write_barrier(self, instance) -> None:
        manager = _active_write_barrier(instance)
        if manager is not None:
            manager.notify_component_field_write_barrier(instance, self.metadata.name)
    
    def _python_value(self, instance):
        """Read instance-owned storage, initializing an unset/deleted declaration.

        Components are owner-thread objects; the value dictionary needs no lock.
        A missing declaration is materialized once on first read so mutable
        defaults keep their existing semantics.
        """
        if self.metadata.field_type == FieldType.LIST and self._uses_list_proxy():
            return self._get_or_create_list_proxy(instance)
        values = instance.__dict__.get("_field_values")
        if values is None:
            values = {}
            instance.__dict__["_field_values"] = values
        else:
            value = values.get(self.metadata.name, _MISSING)
            if value is not _MISSING:
                return value
        if _is_object_default(self.metadata):
            from .value_ownership import receiver_owner
            value = copy_serialized_field_default(
                self.metadata, _owner_world_id=receiver_owner(instance))
        else:
            value = copy_serialized_field_default(self.metadata)
        if self._owner_value_boundary:
            from .value_ownership import bind_scene_value, receiver_owner
            value = bind_scene_value(value, self.metadata, receiver_owner(instance))
        values[self.metadata.name] = value
        return value
    
    def get_raw(self, instance: 'InxComponent') -> Any:
        """Get the raw stored value without auto-resolution."""
        if self.metadata.field_type == FieldType.LIST and self._uses_list_proxy():
            proxy = self._get_or_create_list_proxy(instance)
            return [proxy._raw_getitem_index(i) for i in range(len(proxy))]
        if self._cds_class_id is not None:
            key = instance._cds_key
            if key is not None and key[0] == self._cds_class_id:
                raw = self._cds_native_get(
                    self._cds_class_id, self._cds_field_id, key[1], self._cds_type_code
                )
                wrap = self._cds_wrap
                return raw if wrap is None else wrap(raw)
        return self._python_value(instance)

    def __get__(self, instance: Optional['InxComponent'], owner: Type) -> Any:
        if instance is None:
            return self
        if self.metadata.field_type == FieldType.LIST and self._uses_list_proxy():
            return self._get_or_create_list_proxy(instance)
        # CDS fast path for numeric fields.
        if self._cds_class_id is not None:
            key = instance._cds_key
            if key is not None and key[0] == self._cds_class_id:
                raw = self._cds_native_get(
                    self._cds_class_id, self._cds_field_id, key[1], self._cds_type_code
                )
                wrap = self._cds_wrap
                return raw if wrap is None else wrap(raw)
        value = self._python_value(instance)
        # Reference wrappers own their caches and lifetime checks. Bypassing
        # resolve() here can expose a retired native wrapper after scene reload.
        if self._direct_value:
            return value
        return resolve_runtime_field_value(value, self.metadata)
    
    def __set__(self, instance: 'InxComponent', value: Any):
        # ``readonly`` is an authoring/Inspector contract.  Runtime component
        # code must still be able to publish counters and other observed state
        # through the same serialized descriptor.
        if self.metadata.field_type == FieldType.LIST and self._uses_list_proxy():
            from .adaptive_list import AdaptiveListProxy

            proxies = instance.__dict__.get("_adaptive_list_proxies")
            existing = proxies.get(self.metadata.name) if proxies is not None else None
            if value is existing and existing is not None:
                self._notify_runtime_value_changed(instance)
                return

            items = list(value) if value is not None else []
            if not self._direct_value:
                items = normalize_runtime_field_value(items, self.metadata)
            if self._owner_value_boundary:
                from .value_ownership import bind_scene_value, receiver_owner
                items = bind_scene_value(items, self.metadata, receiver_owner(instance))

            self._notify_write_barrier(instance)
            if existing is not None:
                # Detach the old proxy so existing references keep their contents.
                existing._detach_from_owner()
            new_proxy = AdaptiveListProxy(
                items,
                preferred_kind=self._preferred_list_unboxed_kind(self.metadata),
                fixed_length=self.metadata.fixed_shape,
                owner=instance,
                field_name=self.metadata.name,
                metadata=self.metadata,
            )
            if proxies is None:
                proxies = {}
                instance.__dict__["_adaptive_list_proxies"] = proxies
            proxies[self.metadata.name] = new_proxy
            values = instance.__dict__.get("_field_values")
            if values is None:
                values = {}
                instance.__dict__["_field_values"] = values
            values[self.metadata.name] = new_proxy
            self._notify_runtime_value_changed(instance)
            return

        # CDS fast path for numeric and fixed-width vector/color fields.
        if self._cds_class_id is not None:
            key = instance._cds_key
            if key is not None and key[0] == self._cds_class_id:
                if self._cds_type_code in (1, 7, 8, 9, 12, 13, 14, 15):
                    if isinstance(value, bool) or not isinstance(value, int):
                        raise TypeError(f"{instance.__class__.__name__}.{self.metadata.name} expects int, got {type(value).__name__}")
                elif self._cds_type_code in (0, 6, 10, 11):
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        raise TypeError(f"{instance.__class__.__name__}.{self.metadata.name} expects float, got {type(value).__name__}")
                if not self._direct_value and self._cds_type_code not in (3, 4, 5, 16):
                    value = normalize_runtime_field_value(value, self.metadata)

                mgr = _active_write_barrier(instance)
                if mgr is None:
                    self._cds_native_set(
                        self._cds_class_id, self._cds_field_id, key[1], self._cds_type_code, value
                    )
                    self._notify_runtime_value_changed(instance)
                    return

                old_raw = self._cds_native_get(
                    self._cds_class_id, self._cds_field_id, key[1], self._cds_type_code
                )
                self._cds_native_set(
                    self._cds_class_id, self._cds_field_id, key[1], self._cds_type_code, value
                )
                new_raw = self._cds_native_get(
                    self._cds_class_id, self._cds_field_id, key[1], self._cds_type_code
                )
                self._cds_native_set(
                    self._cds_class_id, self._cds_field_id, key[1], self._cds_type_code, old_raw
                )
                mgr.notify_component_field_write_barrier(instance, self.metadata.name)
                self._cds_native_set(
                    self._cds_class_id, self._cds_field_id, key[1], self._cds_type_code, new_raw
                )
                self._notify_runtime_value_changed(instance)
                return

        if self.metadata.field_type == FieldType.LIST:
            # Ordinary list fields keep Python identity and element types.
            # Numeric packing is performed by batch_read at the consumer boundary.
            if not isinstance(value, list):
                value = list(value) if value is not None else []
        elif not self._direct_value:
            value = normalize_runtime_field_value(value, self.metadata)
        if self._owner_value_boundary:
            from .value_ownership import bind_scene_value, receiver_owner
            value = bind_scene_value(value, self.metadata, receiver_owner(instance))

        self._notify_write_barrier(instance)
        if self.metadata.field_type == FieldType.FLOAT and self.metadata.precision == "float32" and isinstance(value, (int, float)) and not isinstance(value, bool):
            value = canonical_float32(float(value))
        values = instance.__dict__.get("_field_values")
        if values is None:
            values = {}
            instance.__dict__["_field_values"] = values
        values[self.metadata.name] = value
        self._notify_runtime_value_changed(instance)

    def _notify_runtime_value_changed(self, instance: 'InxComponent') -> None:
        """Publish one authoritative field write after storage accepted it."""
        # Defaults and candidate instances are initialized before they
        # enter a scene and must not invalidate runtime consumers. Descriptors
        # are also reused by authoring objects (render pipelines), which have no
        # scene registration mirror at all.
        if getattr(instance, "_registered_go_id", None) is None:
            return
        global _notify_value_changed
        notifier = _notify_value_changed
        if notifier is None:
            from ._component_lifecycle import notify_runtime_component_value_changed

            notifier = _notify_value_changed = notify_runtime_component_value_changed
        notifier(instance, self.metadata.name)
    
    def __delete__(self, instance: 'InxComponent'):
        proxies = instance.__dict__.get("_adaptive_list_proxies")
        if proxies is not None:
            old = proxies.pop(self.metadata.name, None)
            if old is not None:
                old._detach_from_owner()
        values = instance.__dict__.get("_field_values")
        if values is not None:
            values.pop(self.metadata.name, None)

    def default_value(self) -> Any:
        """Return an instance-owned copy of the declared default value."""
        return copy_serialized_field_default(self.metadata)

    @property
    def default(self) -> Any:
        """The field's declared default, copied using the runtime value contract."""
        return self.default_value()

    def __repr__(self) -> str:
        return f"SerializedFieldDescriptor({self.metadata.name!r}, {self.metadata.field_type.name})"


# ═══════════════════════════════════════════════════════════════════════════
#  Auto-wrap / raw-access helpers for COMPONENT fields
# ═══════════════════════════════════════════════════════════════════════════

def _ensure_component_ref(value):
    """Wrap a component instance into ComponentRef; pass through if already one."""
    from .ref_wrappers import ComponentRef
    if isinstance(value, ComponentRef):
        return value
    if value is None:
        return ComponentRef()
    return ComponentRef(value)


def _extract_guid_and_path(value, path_attrs: tuple[str, ...]) -> tuple[str, str]:
    if value is None:
        return "", ""

    if isinstance(value, str):
        token = value.strip()
        # A bare token remains an explicit GUID. A raw path is an editor
        # selection boundary, so resolve it now or drop it rather than
        # constructing a path-only runtime reference.
        if os.path.sep in token or "/" in token or "\\" in token or os.path.splitext(token)[1]:
            from infernux.core.asset_reference_types import _resolve_path_guid

            guid = _resolve_path_guid(token)
            return guid, token if guid else ""
        return token, ""

    guid = getattr(value, 'guid', '') or getattr(getattr(value, 'native', None), 'guid', '') or ''
    path_hint = ''
    for attr in path_attrs:
        path_hint = getattr(value, attr, '') or getattr(getattr(value, 'native', None), attr, '') or ''
        if path_hint:
            break

    return guid, path_hint


def _ensure_game_object_ref(value):
    from .ref_wrappers import GameObjectRef, PrefabRef
    if isinstance(value, (GameObjectRef, PrefabRef)):
        return value
    if value is None:
        return GameObjectRef(persistent_id=0)
    if isinstance(value, str):
        guid, path_hint = _extract_guid_and_path(
            value,
            ('path_hint', 'source_path', 'file_path'),
        )
        if guid:
            return PrefabRef(guid=guid, path_hint=path_hint)
        if os.path.sep in value or "/" in value or "\\" in value or os.path.splitext(value)[1]:
            return PrefabRef()
    return GameObjectRef(value)


def _ensure_material_ref(value):
    from .ref_wrappers import MaterialRef
    if isinstance(value, MaterialRef):
        return value
    if value is None:
        return MaterialRef(guid="")
    if isinstance(value, str):
        guid, path_hint = _extract_guid_and_path(value, ('source_path', 'file_path'))
        return MaterialRef(guid=guid, path_hint=path_hint)
    return MaterialRef(value)


def _ensure_texture_ref(value):
    from infernux.core.asset_ref import TextureRef
    if isinstance(value, TextureRef):
        return value
    ref = TextureRef()
    if value is None:
        return ref
    guid, path_hint = _extract_guid_and_path(value, ('source_path', 'file_path'))
    ref.guid = guid
    ref.path_hint = path_hint
    if not isinstance(value, str):
        ref._seed_cache(value)
    return ref


def _ensure_shader_ref(value):
    from infernux.core.asset_ref import ShaderRef
    if isinstance(value, ShaderRef):
        return value
    ref = ShaderRef()
    if value is None:
        return ref
    guid, path_hint = _extract_guid_and_path(value, ('source_path', 'file_path'))
    ref.guid = guid
    ref.path_hint = path_hint
    if not isinstance(value, str):
        ref._seed_cache(value)
    return ref


def _ensure_asset_ref(value, asset_type: str):
    """Wrap *value* in the appropriate AssetRefBase subclass for *asset_type*."""
    from infernux.core.asset_ref import (
        AssetRefBase,
        create_asset_ref,
        get_asset_type_for_ref,
    )

    token = str(asset_type or "").strip()
    if not token:
        raise ValueError("ASSET serialized values require an explicit asset_type")
    from infernux.core.asset_reference_types import asset_type_registry

    descriptor = asset_type_registry.require(token)
    if descriptor.type_id == 'DataAsset' or 'DataAsset' in descriptor.compatible_types:
        from infernux.core.data_asset import DataAsset
        from infernux.core.asset_ref import DataAssetRef
        if isinstance(value, DataAsset):
            return DataAssetRef(guid=value.guid, path_hint=value.file_path,
                                _owner_world_id=value._value_owner_world_id)
        if (isinstance(value, AssetRefBase) and not isinstance(value, DataAssetRef)
                and get_asset_type_for_ref(value) == 'DataAsset'):
            return DataAssetRef(guid=value.guid, path_hint=value._path_hint)
    if descriptor.compatible_types:
        if value is None:
            return None
        from infernux.core.asset_reference_types import AssetReferenceCodec
        payload = AssetReferenceCodec.normalize(token, value)
        if payload["asset_type"] not in descriptor.compatible_types:
            raise TypeError(f"{token} requires one of {descriptor.compatible_types}")
        if isinstance(value, AssetRefBase):
            if get_asset_type_for_ref(value) != payload["asset_type"]:
                raise TypeError(f"{token} reference kind does not match its asset")
            return value
        if not payload["guid"]:
            raise ValueError(f"{token} requires an imported asset GUID")
        # AssetManager owns imported resource generations. Do not cache the
        # assigned wrapper here and bypass deletion/reimport publication.
        return create_asset_ref(payload["asset_type"], guid=payload["guid"],
                                path_hint=payload["path_hint"])
    if (
        isinstance(value, AssetRefBase)
        and get_asset_type_for_ref(value) == descriptor.type_id
    ):
        return value
    if isinstance(value, AssetRefBase):
        return create_asset_ref(
            descriptor.type_id,
            guid=value.guid,
            path_hint=value.path_hint,
        )
    ref = create_asset_ref(descriptor.type_id)
    if value is None:
        return ref
    guid, path_hint = _extract_guid_and_path(value, ('file_path', 'source_path'))
    ref.guid = guid
    ref.path_hint = path_hint
    if not isinstance(value, str):
        ref._seed_cache(value)
    return ref


def _resolve_single_reference(value: Any, field_type: FieldType) -> Any:
    if value is None:
        return None
    if field_type == FieldType.GAME_OBJECT:
        from .ref_wrappers import GameObjectRef
        return value.resolve() if isinstance(value, GameObjectRef) else value
    if field_type == FieldType.COMPONENT:
        from .ref_wrappers import ComponentRef
        return value.resolve() if isinstance(value, ComponentRef) else value
    if field_type == FieldType.MATERIAL:
        from .ref_wrappers import MaterialRef
        return value.resolve() if isinstance(value, MaterialRef) else value
    if field_type == FieldType.TEXTURE:
        from infernux.core.asset_ref import TextureRef
        return value.resolve() if isinstance(value, TextureRef) else value
    if field_type == FieldType.SHADER:
        from infernux.core.asset_ref import ShaderRef
        return value.resolve() if isinstance(value, ShaderRef) else value
    if field_type == FieldType.ASSET:
        from infernux.core.asset_ref import AssetRefBase, get_asset_type_for_ref
        # These consumers use catalog identities, not their editable source
        # definitions. Keep the handle so ordinary component-to-component
        # assignment preserves the compiled artifact GUID without loading source.
        if isinstance(value, AssetRefBase) and get_asset_type_for_ref(value) in ("Font", "ParticleGraph"):
            return value
        return value.resolve() if isinstance(value, AssetRefBase) else value
    return value


_REFERENCE_FIELD_TYPES = frozenset({
    FieldType.GAME_OBJECT, FieldType.COMPONENT, FieldType.MATERIAL,
    FieldType.TEXTURE, FieldType.SHADER, FieldType.ASSET,
})


def resolve_runtime_field_value(value: Any, field_meta_or_type) -> Any:
    if hasattr(field_meta_or_type, 'field_type'):
        field_type = field_meta_or_type.field_type
        element_type = getattr(field_meta_or_type, 'element_type', None)
    else:
        field_type = field_meta_or_type
        element_type = None

    if field_type in _REFERENCE_FIELD_TYPES:
        return _resolve_single_reference(value, field_type)
    if field_type in (FieldType.VEC2, FieldType.VEC3, FieldType.VEC4):
        return normalize_runtime_field_value(value, field_meta_or_type)

    if field_type == FieldType.LIST and isinstance(value, list):
        if element_type in _REFERENCE_FIELD_TYPES:
            return [_resolve_single_reference(item, element_type) for item in value]
    return value


def normalize_runtime_field_value(value: Any, field_meta_or_type) -> Any:
    if hasattr(field_meta_or_type, 'field_type'):
        field_type = field_meta_or_type.field_type
        element_type = getattr(field_meta_or_type, 'element_type', None)
        asset_type = getattr(field_meta_or_type, 'asset_type', None)
        numeric_range = getattr(field_meta_or_type, 'range', None)
    else:
        field_type = field_meta_or_type
        element_type = None
        asset_type = None
        numeric_range = None

    # ``range`` is a data contract, not merely an Inspector presentation hint.
    # Text entry, deserialization and scripting all pass through this function,
    # so enforcing it here prevents transient invalid values from reaching
    # native systems between two editor frames.
    if numeric_range is not None and field_type in (FieldType.INT, FieldType.FLOAT):
        lower, upper = numeric_range
        if lower > upper:
            raise ValueError(
                f"serialized field range must be ordered, got ({lower}, {upper})"
            )
        if field_type == FieldType.INT:
            return max(int(lower), min(int(upper), int(value)))
        return max(float(lower), min(float(upper), float(value)))

    if field_type == FieldType.COMPONENT:
        return _ensure_component_ref(value)
    if field_type == FieldType.GAME_OBJECT:
        return _ensure_game_object_ref(value)
    if field_type == FieldType.MATERIAL:
        return _ensure_material_ref(value)
    if field_type == FieldType.TEXTURE:
        return _ensure_texture_ref(value)
    if field_type == FieldType.SHADER:
        return _ensure_shader_ref(value)
    if field_type == FieldType.ASSET:
        return _ensure_asset_ref(value, asset_type)
    if field_type in (FieldType.VEC2, FieldType.VEC3, FieldType.VEC4):
        from infernux.lib import Vector2, Vector3, vec4f

        constructor, axes = {
            FieldType.VEC2: (Vector2, "xy"),
            FieldType.VEC3: (Vector3, "xyz"),
            FieldType.VEC4: (vec4f, "xyzw"),
        }[field_type]
        components = value if isinstance(value, (tuple, list)) else (getattr(value, axis) for axis in axes)
        return constructor(*components)
    if field_type == FieldType.LIST and isinstance(value, list):
        if element_type in (FieldType.VEC2, FieldType.VEC3, FieldType.VEC4):
            return [normalize_runtime_field_value(item, element_type) for item in value]
        if element_type == FieldType.COMPONENT:
            return [_ensure_component_ref(v) for v in value]
        if element_type == FieldType.GAME_OBJECT:
            return [_ensure_game_object_ref(v) for v in value]
        if element_type == FieldType.MATERIAL:
            return [_ensure_material_ref(v) for v in value]
        if element_type == FieldType.TEXTURE:
            return [_ensure_texture_ref(v) for v in value]
        if element_type == FieldType.SHADER:
            return [_ensure_shader_ref(v) for v in value]
        if element_type == FieldType.ASSET:
            return [_ensure_asset_ref(v, asset_type) for v in value]
    if field_type == FieldType.COLOR:
        return normalize_rgba(value)
    if field_type == FieldType.ANIMATION_CURVE:
        from infernux.graph.ramp import AnimationCurve
        return value if isinstance(value, AnimationCurve) else AnimationCurve.from_dict(value)
    if field_type == FieldType.GRADIENT:
        from infernux.graph.ramp import Gradient
        return value if isinstance(value, Gradient) else Gradient.from_dict(value)
    return value


def coerce_serialized_field_input(
    value: Any,
    field_meta_or_type,
    path: str = "value",
) -> Any:
    """Convert JSON-friendly editor input into one valid runtime field value."""
    metadata = field_meta_or_type if hasattr(field_meta_or_type, "field_type") else None
    field_type = metadata.field_type if metadata is not None else field_meta_or_type

    if field_type == FieldType.ENUM:
        enum_type = getattr(metadata, "enum_type", None)
        members = getattr(enum_type, "__members__", None)
        if not members:
            raise TypeError(f"{path}: ENUM field has no concrete enum type")
        if isinstance(value, str):
            from ._enum_values import resolve_enum_name
            return resolve_enum_name(enum_type,value,path,casefold=True)
        if type(value) is int:
            try:
                from ._enum_values import enum_value_name
                member=enum_type(value)
                enum_value_name(member,path)
                return member
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{path}: unknown {enum_type.__qualname__} value {value}"
                ) from exc

    if field_type == FieldType.LIST:
        if not isinstance(value, list):
            raise TypeError(f"{path}: LIST field requires an array")
        element_type = getattr(metadata, "element_type", None) or FieldType.UNKNOWN
        element_meta = copy.copy(metadata) if metadata is not None else element_type
        if metadata is not None:
            element_meta.field_type = element_type
            element_meta.element_type = None
            if element_type == FieldType.SERIALIZABLE_OBJECT:
                element_meta.serializable_class = metadata.element_class
        return [
            coerce_serialized_field_input(item, element_meta, f"{path}[{index}]")
            for index, item in enumerate(value)
        ]

    if field_type == FieldType.SERIALIZABLE_OBJECT:
        if value is None:
            return None
        from .serializable_object import SerializableObject, get_serializable_type_id
        expected_class = getattr(metadata, "serializable_class", None)
        if isinstance(value, SerializableObject):
            if expected_class is not None and not isinstance(value, expected_class):
                raise TypeError(
                    f"{path}: expected {expected_class.__qualname__}, "
                    f"got {type(value).__qualname__}"
                )
            return copy.deepcopy(value)
        if not isinstance(value, dict):
            raise TypeError(f"{path}: SERIALIZABLE_OBJECT field requires an object")

        from .value_document import TYPE_KEY, make_serializable_object
        if TYPE_KEY not in value:
            if expected_class is None:
                raise TypeError(
                    f"{path}: plain object input requires a declared serializable class"
                )
            nested_fields = get_serialized_fields(expected_class)
            validate_serialized_field_document(
                value,
                nested_fields,
                owner_name=get_serializable_type_id(expected_class),
            )
            from .value_codec import VALUE_CODECS
            encoded_fields = {}
            for name, nested_meta in nested_fields.items():
                runtime_value = coerce_serialized_field_input(
                    value[name], nested_meta, f"{path}.{name}"
                )
                encoded_fields[name] = VALUE_CODECS.encode(
                    runtime_value, f"{path}.{name}"
                )
            value = make_serializable_object(
                get_serializable_type_id(expected_class), encoded_fields
            )

        from .value_codec import VALUE_CODECS
        decoded = VALUE_CODECS.decode(value, field_meta_or_type, path)
        if expected_class is not None and not isinstance(decoded, expected_class):
            raise TypeError(
                f"{path}: expected {expected_class.__qualname__}, "
                f"got {type(decoded).__qualname__}"
            )
        return decoded

    if field_type in {FieldType.ANIMATION_CURVE, FieldType.GRADIENT}:
        from .value_codec import VALUE_CODECS
        if isinstance(value, dict):
            return VALUE_CODECS.decode(value, field_meta_or_type, path)
        normalized = normalize_runtime_field_value(value, field_meta_or_type)
        VALUE_CODECS.validate(VALUE_CODECS.encode(normalized, path), field_meta_or_type, path)
        return normalized

    from .value_document import (
        TYPE_KEY,
        make_asset_ref,
        make_component_ref,
        make_game_object_ref,
    )
    reference_asset_types = {
        FieldType.MATERIAL: "Material",
        FieldType.TEXTURE: "Texture",
        FieldType.SHADER: "Shader",
    }
    if field_type == FieldType.ASSET:
        asset_type = str(getattr(metadata, "asset_type", "") or "").strip()
        if not asset_type:
            raise ValueError(f"{path}: ASSET field has no asset_type contract")
        reference_asset_types[FieldType.ASSET] = asset_type
    if field_type in reference_asset_types and isinstance(value, dict) and TYPE_KEY not in value:
        guid = value.get("guid", "") if type(value.get("guid", "")) is str else ""
        value = make_asset_ref(
            reference_asset_types[field_type],
            guid,
        )
    elif field_type == FieldType.GAME_OBJECT:
        if type(value) is int:
            value = make_game_object_ref(value)
        elif isinstance(value, dict) and TYPE_KEY not in value:
            if set(value) != {"object_id"}:
                raise ValueError(f"{path}: GameObject reference requires object_id")
            value = make_game_object_ref(value["object_id"])
    elif field_type == FieldType.COMPONENT and isinstance(value, dict) and TYPE_KEY not in value:
        if set(value) - {"component_id"} != {"game_object_id", "component_type"}:
            raise ValueError(
                f"{path}: component reference requires game_object_id and component_type"
            )
        value = make_component_ref(value["game_object_id"], value["component_type"], value.get("component_id", 0))

    from .value_codec import VALUE_CODECS
    if isinstance(value, (dict, list, tuple)) or value is None or field_type in {
        FieldType.BOOL,
        FieldType.INT,
        FieldType.FLOAT,
        FieldType.STRING,
    }:
        return VALUE_CODECS.decode(value, field_meta_or_type, path)

    normalized = normalize_runtime_field_value(value, field_meta_or_type)
    encoded = VALUE_CODECS.encode(normalized, path)
    VALUE_CODECS.validate(encoded, field_meta_or_type, path)
    return normalized


def get_raw_field_value(component: 'InxComponent', field_name: str) -> Any:
    """Get the raw stored value of a serialized field (bypasses auto-resolve).

    For COMPONENT fields this returns the underlying ``ComponentRef``
    instead of the resolved component.  Used by serialization, Inspector,
    and undo internals.
    """
    for cls in type(component).__mro__:
        desc = cls.__dict__.get(field_name)
        if isinstance(desc, SerializedFieldDescriptor):
            return desc.get_raw(component)
        if getattr(desc, "_is_cpp_property", False):
            return getattr(component, field_name)
    fields = get_serialized_fields(type(component))
    if field_name in fields and hasattr(component, '__dict__'):
        return component.__dict__.get(field_name, fields[field_name].default)
    return getattr(component, field_name)


# ── Type → FieldType dispatch tables (used by _infer_field_type) ──

_DIRECT_TYPE_TO_FIELD: dict = {
    int:   FieldType.INT,
    float: FieldType.FLOAT,
    bool:  FieldType.BOOL,
    str:   FieldType.STRING,
}

_TYPE_NAME_TO_FIELD: dict = {
    'Vec2': FieldType.VEC2,    'Vector2': FieldType.VEC2,    'vector2': FieldType.VEC2,
    'Vec3': FieldType.VEC3,    'Vector3': FieldType.VEC3,    'vector3': FieldType.VEC3,
    'vec4f': FieldType.VEC4,   'Vec4': FieldType.VEC4,
    'Vector4': FieldType.VEC4, 'vector4': FieldType.VEC4,
    'GameObject': FieldType.GAME_OBJECT,
    'GameObjectRef': FieldType.GAME_OBJECT,
    'PrefabRef': FieldType.GAME_OBJECT,
    'Material': FieldType.MATERIAL,
    'Texture': FieldType.TEXTURE,    'TextureRef': FieldType.TEXTURE,
    'Shader': FieldType.SHADER,     'ShaderRef': FieldType.SHADER,
    'ShaderAssetInfo': FieldType.SHADER,
    'AudioClip': FieldType.ASSET,   'AudioClipRef': FieldType.ASSET,
    'ComponentRef': FieldType.COMPONENT,
}

_DEFAULT_TYPE_NAME_TO_FIELD: dict = {
    'Material': FieldType.MATERIAL,     'InxMaterial': FieldType.MATERIAL,
    'Texture': FieldType.TEXTURE,       'TextureRef': FieldType.TEXTURE,
    'Shader': FieldType.SHADER,         'ShaderRef': FieldType.SHADER,
    'ShaderAssetInfo': FieldType.SHADER,
    'AudioClip': FieldType.ASSET,       'AudioClipRef': FieldType.ASSET,
}

_VEC_ANNOTATION_MAP: dict = {
    'Vec2': FieldType.VEC2,    'Vector2': FieldType.VEC2,    'vector2': FieldType.VEC2,
    'Vec3': FieldType.VEC3,    'Vector3': FieldType.VEC3,    'vector3': FieldType.VEC3,
    'vec4f': FieldType.VEC4,   'Vec4': FieldType.VEC4,
    'Vector4': FieldType.VEC4, 'vector4': FieldType.VEC4,
}


def _make_vec_default(ft: FieldType):
    from infernux.lib._Infernux import Vector2, Vector3, vec4f
    if ft == FieldType.VEC2:
        return Vector2(0, 0)
    if ft == FieldType.VEC3:
        return Vector3(0, 0, 0)
    if ft == FieldType.VEC4:
        return vec4f(0, 0, 0, 0)
    return None


def _infer_field_type(python_type: Optional[Type], default: Any) -> FieldType:
    """Infer FieldType from Python type annotation or default value."""
    if python_type is not None:
        # Direct type match (int, float, bool, str)
        result = _DIRECT_TYPE_TO_FIELD.get(python_type)
        if result is not None:
            return result

        # Name-based match (vectors, asset refs, etc.)
        type_name = getattr(python_type, '__name__', str(python_type))
        result = _TYPE_NAME_TO_FIELD.get(type_name)
        if result is not None:
            return result

        if isinstance(python_type, type) and issubclass(python_type, Enum):
            return FieldType.ENUM
        if hasattr(python_type, '__origin__') and python_type.__origin__ in (list, tuple):
            return FieldType.LIST

        # SerializableObject subclass detection.
        # ImportError is benign: SerializableObject may not be importable
        # yet during early module load — the field will be classified on
        # the next inspection pass.
        try:
            from .serializable_object import SerializableObject as _SO
            if isinstance(python_type, type) and issubclass(python_type, _SO):
                return FieldType.SERIALIZABLE_OBJECT
        except ImportError:
            pass

        # InxComponent subclass → COMPONENT (e.g. ``text: UIText``)
        try:
            from .component import InxComponent as _IC
            if isinstance(python_type, type) and issubclass(python_type, _IC) and python_type is not _IC:
                return FieldType.COMPONENT
        except ImportError:
            pass

    # Infer from default value
    if default is not None:
        # SerializableObject instance
        try:
            from .serializable_object import SerializableObject as _SO
            if isinstance(default, _SO):
                return FieldType.SERIALIZABLE_OBJECT
        except ImportError:
            pass

        # ComponentRef instance
        try:
            from .ref_wrappers import ComponentRef
            if isinstance(default, ComponentRef):
                return FieldType.COMPONENT
        except ImportError:
            pass

        # Order matters: Enum before int (IntEnum is both), bool before int
        if isinstance(default, Enum):
            return FieldType.ENUM
        if isinstance(default, bool):
            return FieldType.BOOL
        if isinstance(default, int):
            return FieldType.INT
        if isinstance(default, float):
            return FieldType.FLOAT
        if isinstance(default, str):
            return FieldType.STRING
        try:
            from infernux.graph.ramp import AnimationCurve, Gradient
            if isinstance(default, AnimationCurve):
                return FieldType.ANIMATION_CURVE
            if isinstance(default, Gradient):
                return FieldType.GRADIENT
        except ImportError:
            pass
        if is_rgba_storage(default):
            return FieldType.COLOR
        if hasattr(default, 'x') and hasattr(default, 'y'):
            if hasattr(default, 'z') and hasattr(default, 'w'):
                return FieldType.VEC4
            if hasattr(default, 'z'):
                return FieldType.VEC3
            return FieldType.VEC2
        if isinstance(default, (list, tuple)):
            return FieldType.LIST

        # Asset ref types by class name (avoids circular import)
        result = _DEFAULT_TYPE_NAME_TO_FIELD.get(type(default).__name__)
        if result is not None:
            return result

    return FieldType.UNKNOWN


def _infer_list_element_type(default: Any) -> tuple[Optional[FieldType], bool]:
    """Return ``(inferred_element_type, is_dynamic)`` from a class-level list default."""
    if not isinstance(default, (list, tuple)):
        return None, False
    if len(default) == 0:
        return FieldType.UNKNOWN, True

    seen: set[FieldType] = set()
    for item in default:
        if item is None:
            continue
        inferred = infer_field_type_from_value(item)
        if inferred == FieldType.UNKNOWN:
            return FieldType.UNKNOWN, True
        seen.add(inferred)

    if not seen:
        return FieldType.UNKNOWN, True
    if len(seen) > 1:
        # Allow float + int promotion to FLOAT if all numeric (excluding bool)
        if seen == {FieldType.INT, FieldType.FLOAT}:
            return FieldType.FLOAT, False
        # Use a dynamic list for a heterogeneous default such as `[1, "as"]`.
        return FieldType.UNKNOWN, True
    return next(iter(seen)), False


def infer_field_type_from_value(value: Any) -> FieldType:
    """Infer FieldType from a runtime value (for auto-serialized fields)."""
    if value is None:
        return FieldType.UNKNOWN
    return _infer_field_type(type(value), value)


_PRECISION_ANNOTATION_NAMES: dict[str, tuple[FieldType, str]] = {
    "float64": (FieldType.FLOAT, "float64"),
    "float32": (FieldType.FLOAT, "float32"),
    "float16": (FieldType.FLOAT, "float16"),
    "bfloat16": (FieldType.FLOAT, "bfloat16"),
    "int64": (FieldType.INT, "int64"),
    "int32": (FieldType.INT, "int32"),
    "uint32": (FieldType.INT, "uint32"),
    "uint64": (FieldType.INT, "uint64"),
    "int16": (FieldType.INT, "int16"),
    "uint16": (FieldType.INT, "uint16"),
    "int8": (FieldType.INT, "int8"),
    "uint8": (FieldType.INT, "uint8"),
}


def _extract_precision_token(marker_or_type: Any) -> Optional[str]:
    if isinstance(marker_or_type, Precision):
        return marker_or_type.dtype
    # A dtype instance already owns its defining module. Ordinary component
    # annotations must not import the neural execution stack to reject it.
    dtype_type = getattr(sys.modules.get("infernux.nn.dtypes"), "DType", None)
    if dtype_type is not None and isinstance(marker_or_type, dtype_type):
        if marker_or_type.name in _PRECISION_ANNOTATION_NAMES:
            return marker_or_type.name
    tname = getattr(marker_or_type, "__name__", None)
    if tname in _PRECISION_ANNOTATION_NAMES:
        return _PRECISION_ANNOTATION_NAMES[tname][1]
    return None


def resolve_annotation(annotation) -> Optional['FieldMetadata']:
    """Resolve a type annotation to a FieldMetadata with an appropriate default.

    Used by ``InxComponent.__init_subclass__`` to support bare annotation
    syntax like ``text: UIText`` or ``mat: Material = None``.

    Also handles ``list[Camera]`` / ``list[GameObject]`` generics,
    producing a ``LIST`` field with the appropriate ``element_type``.

    Returns ``None`` if the annotation is not a recognised supported type.
    """
    # Check DType / Precision direct annotation (e.g. `x: inx.float64 = 0.0`)
    prec_tok = _extract_precision_token(annotation)
    if prec_tok is not None and not isinstance(annotation, type):
        ft, prec = _PRECISION_ANNOTATION_NAMES[prec_tok]
        return FieldMetadata(
            name="",
            field_type=ft,
            default=0.0 if ft == FieldType.FLOAT else 0,
            precision=prec,
        )

    if isinstance(annotation, str):
        text = annotation.strip()
        if text in ("list", "List"):
            return FieldMetadata(
                name="",
                field_type=FieldType.LIST,
                default=[],
                element_type=FieldType.UNKNOWN,
                _allow_dynamic_list=True,
            )
        if text.startswith(('list[', 'List[')) and text.endswith(']'):
            inner = text[text.find('[') + 1:-1].strip()
            if inner in ("Any", "typing.Any", "object"):
                return FieldMetadata(
                    name="",
                    field_type=FieldType.LIST,
                    default=[],
                    element_type=FieldType.UNKNOWN,
                    _allow_dynamic_list=True,
                )
            inner_meta = resolve_annotation(inner)
            if inner_meta is not None:
                return FieldMetadata(
                    name="",
                    field_type=FieldType.LIST,
                    default=[],
                    element_type=inner_meta.field_type,
                    element_class=inner_meta.serializable_class,
                    enum_type=inner_meta.enum_type,
                    component_type=inner_meta.component_type,
                    asset_type=inner_meta.asset_type,
                    precision=inner_meta.precision,
                )
            return None

        simple_name = text.split('.')[-1]
        if simple_name in _PRECISION_ANNOTATION_NAMES:
            ft, prec = _PRECISION_ANNOTATION_NAMES[simple_name]
            return FieldMetadata(
                name="",
                field_type=ft,
                default=0.0 if ft == FieldType.FLOAT else 0,
                precision=prec,
            )
        if simple_name == 'Color':
            return FieldMetadata(
                name="",
                field_type=FieldType.COLOR,
                default=list(RGBA_DEFAULT),
            )
        if simple_name == 'AnimationCurve':
            from infernux.graph.ramp import AnimationCurve
            return FieldMetadata(
                name="",
                field_type=FieldType.ANIMATION_CURVE,
                default=AnimationCurve(),
            )
        if simple_name == 'Gradient':
            from infernux.graph.ramp import Gradient
            return FieldMetadata(
                name="",
                field_type=FieldType.GRADIENT,
                default=Gradient(),
            )
        _vec_ft = _VEC_ANNOTATION_MAP.get(simple_name)
        if _vec_ft is not None:
            return FieldMetadata(name="", field_type=_vec_ft, default=_make_vec_default(_vec_ft))
        if simple_name in {
            'GameObject', 'Material', 'Texture', 'TextureRef',
            'Shader', 'ShaderRef', 'AudioClip', 'AudioClipRef', 'ComponentRef', 'RenderTexture'
        }:
            return resolve_annotation(type(simple_name, (), {'__name__': simple_name}))

        from infernux.core.asset_ref import get_all_asset_type_configs
        for config in get_all_asset_type_configs().values():
            if config['ref_class'].__name__ == simple_name:
                return resolve_annotation(config['ref_class'])

        try:
            from .registry import get_type
            resolved = get_type(simple_name)
            if resolved is not None:
                return resolve_annotation(resolved)
        except Exception as exc:
            Debug.log_suppressed(
                f"serialized_field.resolve_annotation.registry_lookup[{simple_name}]",
                exc,
            )
        return None

    # ── list[X] / List[X] generics ──
    import typing as _typing
    _origin = _typing.get_origin(annotation)
    if _origin in (list, tuple):
        _args = _typing.get_args(annotation)
        if not _args or _args[0] in (_typing.Any, object):
            return FieldMetadata(
                name="",
                field_type=FieldType.LIST,
                default=[],
                element_type=FieldType.UNKNOWN,
                _allow_dynamic_list=True,
            )
        inner_meta = resolve_annotation(_args[0])
        if inner_meta is not None:
            return FieldMetadata(
                name="",
                field_type=FieldType.LIST,
                default=[],
                element_type=inner_meta.field_type,
                element_class=inner_meta.serializable_class,
                enum_type=inner_meta.enum_type,
                component_type=inner_meta.component_type,
                asset_type=inner_meta.asset_type,
                precision=inner_meta.precision,
            )
        return None

    if annotation is None or not isinstance(annotation, type):
        return None

    if annotation is list:
        return FieldMetadata(
            name="",
            field_type=FieldType.LIST,
            default=[],
            element_type=FieldType.UNKNOWN,
            _allow_dynamic_list=True,
        )

    type_name = annotation.__name__
    if annotation not in (bool, int, float, str) and type_name in _PRECISION_ANNOTATION_NAMES:
        ft, prec = _PRECISION_ANNOTATION_NAMES[type_name]
        return FieldMetadata(
            name="",
            field_type=ft,
            default=0.0 if ft == FieldType.FLOAT else 0,
            precision=prec,
        )

    # ── Basic value types ──
    if annotation is bool:  # bool before int: bool is an int subclass
        return FieldMetadata(name="", field_type=FieldType.BOOL, default=False)
    if annotation is int:
        return FieldMetadata(name="", field_type=FieldType.INT, default=0)
    if annotation is float:
        return FieldMetadata(name="", field_type=FieldType.FLOAT, default=0.0)
    if annotation is str:
        return FieldMetadata(name="", field_type=FieldType.STRING, default="")

    # ── Color (RGBA tuple subclass) ──
    if annotation is Color or type_name == 'Color':
        return FieldMetadata(name="", field_type=FieldType.COLOR, default=list(RGBA_DEFAULT))

    if type_name == 'AnimationCurve':
        from infernux.graph.ramp import AnimationCurve
        return FieldMetadata(
            name="",
            field_type=FieldType.ANIMATION_CURVE,
            default=AnimationCurve(),
        )
    if type_name == 'Gradient':
        from infernux.graph.ramp import Gradient
        return FieldMetadata(
            name="",
            field_type=FieldType.GRADIENT,
            default=Gradient(),
        )

    # ── Enum subclass → ENUM field (default: first member) ──
    if issubclass(annotation, Enum):
        members = list(annotation)
        return FieldMetadata(
            name="",
            field_type=FieldType.ENUM,
            default=members[0] if members else None,
            enum_type=annotation,
        )

    # ── Vector types ──
    _vec_ft = _VEC_ANNOTATION_MAP.get(type_name)
    if _vec_ft is not None:
        return FieldMetadata(name="", field_type=_vec_ft, default=_make_vec_default(_vec_ft))

    from .serializable_object import SerializableObject
    if issubclass(annotation, SerializableObject):
        return FieldMetadata(
            name="",
            field_type=FieldType.SERIALIZABLE_OBJECT,
            default=annotation(),
            serializable_class=annotation,
        )

    # ── InxComponent subclass → ComponentRef ──
    try:
        from .component import InxComponent as _IC
        if issubclass(annotation, _IC) and annotation is not _IC:
            from .ref_wrappers import ComponentRef
            return FieldMetadata(
                name="",
                field_type=FieldType.COMPONENT,
                default=ComponentRef(component_type=type_name),
                component_type=type_name,
            )
    except ImportError:
        # InxComponent not yet importable during early module load — the
        # annotation will be reclassified on the next inspection pass.
        pass

    # ── Known reference / asset types ──
    _MAP = {
        'GameObject':   (FieldType.GAME_OBJECT, '_go_ref'),
        'GameObjectRef':(FieldType.GAME_OBJECT, '_go_ref'),
        'PrefabRef':    (FieldType.GAME_OBJECT, '_go_ref'),
        'Material':     (FieldType.MATERIAL,    '_mat_ref'),
        'Texture':      (FieldType.TEXTURE,     '_tex_ref'),
        'TextureRef':   (FieldType.TEXTURE,     '_tex_ref'),
        'Shader':       (FieldType.SHADER,      '_shader_ref'),
        'ShaderRef':    (FieldType.SHADER,      '_shader_ref'),
        'AudioClip':    (FieldType.ASSET,       '_audio_ref'),
        'AudioClipRef': (FieldType.ASSET,       '_audio_ref'),
        'RenderTexture':(FieldType.ASSET,       '_render_texture_ref'),
        'ComponentRef': (FieldType.COMPONENT,   '_comp_ref'),
    }
    entry = _MAP.get(type_name)
    if entry is not None:
        field_type, _tag = entry
        default = _make_ref_default(type_name)
        return FieldMetadata(
            name="",
            field_type=field_type,
            default=default,
            component_type="" if field_type == FieldType.COMPONENT else None,
            asset_type=("RenderTexture" if type_name == "RenderTexture" else "AudioClip")
                if field_type == FieldType.ASSET else None,
        )

    try:
        from infernux.core.asset_ref import AssetRefBase, get_asset_type_for_ref

        if issubclass(annotation, AssetRefBase):
            asset_type = get_asset_type_for_ref(annotation)
            if asset_type:
                return FieldMetadata(
                    name="",
                    field_type=FieldType.ASSET,
                    default=_ensure_asset_ref(None, asset_type),
                    asset_type=asset_type,
                )
    except ImportError:
        pass

    return None


# ═══════════════════════════════════════════════════════════════════════════
#  Annotation-driven field construction
#
#  Single entry point used by InxComponent.__init_subclass__ to turn a type
#  annotation (+ optional class-level default value) into a serialized field.
#  Handles typing.Annotated markers and Optional[X] unwrapping on top of
#  resolve_annotation().
# ═══════════════════════════════════════════════════════════════════════════

_UNSET = object()

#: Returned for an annotation that explicitly marks a field NonSerialized.
#: Skip value inference for this sentinel. None indicates an unsupported annotation.
NON_SERIALIZED_FIELD = object()


def _unwrap_annotation(annotation) -> tuple:
    """Strip ``Annotated[...]`` and ``Optional[...]`` wrappers.

    Returns ``(base_annotation, markers)`` where *markers* is the flat list of
    ``Annotated`` metadata objects collected at any nesting level.
    """
    import typing as _typing

    markers: list = []
    for _ in range(8):  # defensive bound against pathological nesting
        # Annotated[X, m1, m2, ...] — detected via __metadata__ (stable API)
        if hasattr(annotation, '__metadata__') and hasattr(annotation, '__origin__'):
            markers.extend(annotation.__metadata__)
            annotation = annotation.__origin__
            continue
        # Optional[X] / Union[X, None] / X | None (PEP 604)
        import types as _types
        origin = _typing.get_origin(annotation)
        if origin is _typing.Union or origin is getattr(_types, 'UnionType', None):
            args = [a for a in _typing.get_args(annotation) if a is not type(None)]
            if len(args) == 1:
                annotation = args[0]
                continue
            break  # true unions are unsupported
        break
    return annotation, markers


def _is_marker(obj, marker_cls) -> bool:
    """Marker may appear as the class itself or an instance of it."""
    return obj is marker_cls or isinstance(obj, marker_cls)


def _apply_markers(meta: 'FieldMetadata', markers: list) -> Optional['FieldMetadata']:
    """Fold Annotated[] markers into *meta*. Returns None for NonSerialized."""
    for m in markers:
        if _is_marker(m, NonSerialized):
            return None
        if _is_marker(m, HideInInspector):
            meta.hidden = True
        elif isinstance(m, Range):
            meta.range = (m.lo, m.hi)
            meta.slider = m.slider
        elif isinstance(m, Tooltip):
            meta.tooltip = m.text
        elif isinstance(m, Header):
            meta.header = m.text
        elif isinstance(m, Space):
            meta.space = m.height
        elif isinstance(m, Group):
            meta.group = m.name
        elif isinstance(m, InfoText):
            meta.info_text = m.text
        elif isinstance(m, DragSpeed):
            meta.drag_speed = m.speed
        elif isinstance(m, RequiredComponent):
            meta.required_component = m.type_name
        elif isinstance(m, FormerlySerializedAs):
            previous = str(m.name).strip()
            if not previous:
                raise ValueError("FormerlySerializedAs requires a non-empty field name")
            if previous not in meta.former_names:
                meta.former_names = (*meta.former_names, previous)
        elif _is_marker(m, Multiline):
            meta.multiline = True
        elif _is_marker(m, ReadOnly):
            meta.readonly = True
        elif _is_marker(m, HDR):
            meta.hdr = True
        elif isinstance(m, FixedShape):
            if m.length <= 0:
                raise ValueError("FixedShape requires a positive integer length")
            meta.fixed_shape = int(m.length)
        else:
            prec_tok = _extract_precision_token(m)
            if prec_tok is not None:
                meta.precision = prec_tok
    return meta


def _coerce_default(meta: 'FieldMetadata', default: Any) -> Any:
    """Coerce a user-provided default to match the annotated field type."""
    ft = meta.field_type
    if ft == FieldType.FLOAT and isinstance(default, int) and not isinstance(default, bool):
        return float(default)
    if ft == FieldType.INT and isinstance(default, float) and default.is_integer():
        return int(default)
    if ft == FieldType.COLOR:
        return normalize_rgba(default)
    if ft == FieldType.ANIMATION_CURVE:
        from infernux.graph.ramp import AnimationCurve
        return default if isinstance(default, AnimationCurve) else AnimationCurve.from_dict(default)
    if ft == FieldType.GRADIENT:
        from infernux.graph.ramp import Gradient
        return default if isinstance(default, Gradient) else Gradient.from_dict(default)
    if ft == FieldType.STRING and default is None:
        return ""
    return default


def build_field_from_annotation(annotation, default: Any = _UNSET) -> Optional['FieldMetadata']:
    """Build FieldMetadata from a type annotation plus optional default value.

    This entry point powers Unity-style declarations::

        health: int = 100
        speed: Annotated[float, Range(0, 20)] = 5.0
        mat: Material = None
        state: PlayerState                       # Enum → dropdown

    Returns None when the annotation is unsupported, or NON_SERIALIZED_FIELD
    when explicitly excluded via the NonSerialized marker.
    """
    base, markers = _unwrap_annotation(annotation)
    # NonSerialized must win regardless of whether the base type resolves —
    # otherwise the caller's value-inference fallback would resurrect it.
    for m in markers:
        if _is_marker(m, NonSerialized):
            return NON_SERIALIZED_FIELD
    meta = resolve_annotation(base)
    if meta is None:
        # Annotation type unsupported — fall back to value inference so
        # ``foo: SomeAlias = 3.0`` still serializes as FLOAT.
        if default is _UNSET or default is None:
            return None
        ft = infer_field_type_from_value(default)
        if ft == FieldType.UNKNOWN:
            return None
        elem_type, allow_dyn = _infer_list_element_type(default) if ft == FieldType.LIST else (None, False)
        meta = FieldMetadata(
            name="",
            field_type=ft,
            default=default,
            element_type=elem_type,
            _allow_dynamic_list=allow_dyn,
            enum_type=type(default) if isinstance(default, Enum) else None,
        )
    if default is not _UNSET and default is not None:
        meta.default = _coerce_default(meta, default)
        if meta.field_type == FieldType.ENUM and isinstance(default, Enum):
            meta.enum_type = type(default)
    elif default is None and meta.field_type in {
        FieldType.GAME_OBJECT, FieldType.COMPONENT, FieldType.MATERIAL,
        FieldType.TEXTURE, FieldType.SHADER, FieldType.ASSET,
    }:
        # ``mat: Material = None`` keeps the empty-ref default from resolve.
        pass
    return _apply_markers(meta, markers)


def get_annotation_default(annotation) -> Any:
    """Best-effort default value for annotation-only fields.

    This is used for private, non-serialized annotation-only fields such as
    ``_counter: int`` so they behave like initialized instance fields.
    """
    meta = resolve_annotation(annotation)
    if meta is not None:
        return meta.default

    if isinstance(annotation, str):
        text = annotation.strip()
        if text.startswith(('list[', 'List[')) and text.endswith(']'):
            return []
        return None

    import typing as _typing
    origin = _typing.get_origin(annotation)
    if origin in (list, tuple):
        return []

    return None


def _make_ref_default(type_name: str):
    """Create an empty default instance for a known reference type name."""
    if type_name in ('GameObject', 'GameObjectRef'):
        from .ref_wrappers import GameObjectRef
        return GameObjectRef()
    if type_name == 'PrefabRef':
        from .ref_wrappers import PrefabRef
        return PrefabRef()
    if type_name == 'Material':
        from .ref_wrappers import MaterialRef
        return MaterialRef()
    if type_name == 'RenderTexture':
        from ..core.asset_ref import RenderTextureRef
        return RenderTextureRef()
    if type_name in ('Texture', 'TextureRef'):
        from ..core.asset_ref import TextureRef
        return TextureRef()
    if type_name in ('Shader', 'ShaderRef'):
        from ..core.asset_ref import ShaderRef
        return ShaderRef()
    if type_name in ('AudioClip', 'AudioClipRef'):
        from ..core.asset_ref import AudioClipRef
        return AudioClipRef()
    if type_name == 'ComponentRef':
        from .ref_wrappers import ComponentRef
        return ComponentRef()
    return None


def serialized_field(
    default: Any = None,
    *,
    default_factory: Optional[Callable[[], Any]] = None,
    field_type: Optional[FieldType] = None,
    element_type: Optional[FieldType] = None,
    element_class: Optional[Type] = None,
    serializable_class: Optional[Type] = None,
    component_type: Optional[str] = None,
    asset_type: Optional[str] = None,
    range: Optional[Tuple[float, float]] = None,
    tooltip: str = "",
    display_name_key: str = "",
    enum_labels: Optional[list[str]] = None,
    readonly: bool = False,
    header: str = "",
    space: float = 0.0,
    group: str = "",
    info_text: str = "",
    multiline: bool = False,
    slider: bool = True,
    drag_speed: Optional[float] = None,
    required_component: Optional[str] = None,
    visible_when: Optional[Callable] = None,
    hdr: bool = False,
    curve_non_negative: bool = False,
    hidden: bool = False,
    field_id: Optional[str] = None,
) -> Any:
    """
    Decorator/descriptor for marking a field as serialized and inspector-visible.
    
    Args:
        default: Default value for the field
        default_factory: SerializableObject type used to create an independent
            nested default. User-defined factory functions and constructors
            with custom ``__init__`` code are rejected at declaration time.
        field_type: Explicit field type (auto-detected if not provided)
        range: (min, max) tuple for numeric sliders / bounded drag
        tooltip: Hover text shown in inspector
        display_name_key: Optional i18n key used for the Inspector label.
        enum_labels: Optional display labels matching the enum declaration order.
        readonly: If True, field cannot be modified in inspector
        header: Group header text shown above this field
        space: Vertical spacing before this field in inspector
        group: Collapsible group name.  All consecutive fields with the
            same *group* value are wrapped inside a single
            ``collapsing_header`` section.
        info_text: Non-editable description line rendered after the field
            widget in dimmed text.  Useful for hints and explanations.
        multiline: If True and the field is STRING, render a multiline
            text input widget instead of a single-line one.
        slider: When ``range`` is set, controls the widget style.
            ``True`` (default) = Unity-style slider + numeric input.
            ``False`` = bounded drag field only.
        drag_speed: Override the default drag speed for numeric fields.
            ``None`` means use the type default (0.1 for float, 1.0 for int).
        required_component: For GAME_OBJECT fields only.  If set, only
            GameObjects that have a C++ component with this type name
            (e.g. ``"MeshRenderer"``) will be accepted when dragged from
            the Hierarchy panel.
        hdr: For COLOR fields only.  If True, allow HDR values (> 1.0)
            in the colour picker.
        curve_non_negative: For ANIMATION_CURVE fields, constrain edited key
            values to be non-negative.
        hidden: Serialize the field without showing it in the Inspector.
        field_id: Stable type-local identity, independent of the Python name.
            Omit to use the declaration name. Persisted documents consume only
            current authored names. FormerlySerializedAs applies solely to a
            current-session hot reload and never reads old persisted keys.
    Returns:
        A descriptor that manages the field value and metadata
    
    Example:
        class MyComponent(InxComponent):
            speed: float = serialized_field(default=5.0, range=(0, 100))
            name: str = serialized_field(default="Player", tooltip="Object name")
            debug: bool = serialized_field(default=False, header="Debug Options")
            text: str = serialized_field(default="Hi", group="Content")
    """
    if default_factory is not None:
        if default is not None:
            raise ValueError("serialized_field cannot combine default and default_factory")
        from .serializable_object import SerializableObject

        if not isinstance(default_factory, type) or not issubclass(
            default_factory, SerializableObject
        ):
            raise TypeError(
                "serialized_field default_factory must be a SerializableObject type"
            )
        if default_factory.__init__ is not SerializableObject.__init__:
            raise TypeError(
                "serialized_field default_factory cannot execute a custom __init__"
            )
        default = default_factory()

    # Infer field type if not provided
    if field_type is None and component_type:
        inferred_type = FieldType.COMPONENT
    elif field_type is None and asset_type:
        inferred_type = FieldType.ASSET
    else:
        inferred_type = field_type or _infer_field_type(None, default)

    if inferred_type == FieldType.ASSET or (
        inferred_type == FieldType.LIST and element_type == FieldType.ASSET
    ):
        token = str(asset_type or "").strip()
        if not token:
            raise ValueError(
                "ASSET serialized fields require an explicit asset_type"
            )
        from infernux.core.asset_reference_types import asset_type_registry

        asset_type = asset_type_registry.require(token).type_id

    # Auto-default for reference fields: store empty refs internally
    if default is None:
        if inferred_type == FieldType.COMPONENT:
            from .ref_wrappers import ComponentRef
            default = ComponentRef(component_type=component_type or "")
        elif inferred_type == FieldType.GAME_OBJECT:
            default = _ensure_game_object_ref(None)
        elif inferred_type == FieldType.MATERIAL:
            default = _ensure_material_ref(None)
        elif inferred_type == FieldType.TEXTURE:
            default = _ensure_texture_ref(None)
        elif inferred_type == FieldType.SHADER:
            default = _ensure_shader_ref(None)
        elif inferred_type == FieldType.ASSET:
            default = _ensure_asset_ref(None, asset_type)
        elif inferred_type == FieldType.ANIMATION_CURVE:
            from infernux.graph.ramp import AnimationCurve
            default = AnimationCurve()
        elif inferred_type == FieldType.GRADIENT:
            from infernux.graph.ramp import Gradient
            default = Gradient()

    if inferred_type == FieldType.ANIMATION_CURVE:
        from infernux.graph.ramp import AnimationCurve
        if not isinstance(default, AnimationCurve):
            default = AnimationCurve.from_dict(default)
    elif inferred_type == FieldType.GRADIENT:
        from infernux.graph.ramp import Gradient
        if not isinstance(default, Gradient):
            default = Gradient.from_dict(default)

    inferred_element_type = element_type
    allow_dynamic_list = False
    if inferred_type == FieldType.LIST and inferred_element_type is None:
        inferred_element_type, allow_dynamic_list = _infer_list_element_type(default)

    if inferred_type == FieldType.SERIALIZABLE_OBJECT and serializable_class is None and default is not None:
        serializable_class = type(default)
    if inferred_type == FieldType.LIST and inferred_element_type == FieldType.SERIALIZABLE_OBJECT and element_class is None:
        element_class = next((type(item) for item in (default or ()) if item is not None), None)
    
    # Auto-detect enum_type from default
    enum_type = None
    if isinstance(default, Enum):
        enum_type = type(default)
    
    metadata = FieldMetadata(
        name="",  # Will be set by __set_name__
        field_type=inferred_type,
        default=default,
        range=range,
        tooltip=tooltip,
        display_name_key=display_name_key,
        readonly=readonly,
        header=header,
        space=space,
        enum_type=enum_type,
        enum_labels=list(enum_labels) if enum_labels is not None else None,
        element_type=inferred_element_type,
        group=group,
        info_text=info_text,
        multiline=multiline,
        slider=slider,
        drag_speed=drag_speed,
        required_component=required_component,
        visible_when=visible_when,
        element_class=element_class,
        serializable_class=serializable_class,
        component_type=component_type,
        hdr=hdr,
        curve_non_negative=curve_non_negative,
        asset_type=asset_type,
        hidden=hidden,
        field_id=field_id,
        _allow_dynamic_list=allow_dynamic_list,
    )
    
    # Keep authored type choices separate from value inference. At class
    # declaration, an annotation supplies the contract unless a corresponding
    # type option was explicitly provided by the caller.
    explicit_type_options = frozenset(
        name for name, value in (
            ("field_type", field_type), ("element_type", element_type),
            ("element_class", element_class), ("serializable_class", serializable_class),
            ("component_type", component_type), ("asset_type", asset_type),
        ) if value is not None
    )
    if component_type or asset_type:
        explicit_type_options |= {"field_type"}
    descriptor = SerializedFieldDescriptor(metadata)
    descriptor._explicit_type_options = explicit_type_options
    return descriptor


def validate_serialized_field_document(
    document: Dict[str, Any],
    fields: Dict[str, FieldMetadata],
    *,
    owner_name: str,
    metadata_keys: set[str] | frozenset[str] = frozenset(),
    allow_missing: bool = False,
    allow_unknown: bool = False,
) -> None:
    """Require a serialized document to match the current field declaration."""
    expected = set(fields).union(metadata_keys)
    actual = set(document)
    missing = sorted(expected - actual)
    unknown = sorted(actual - expected)
    if (unknown and not allow_unknown) or (missing and not allow_missing):
        raise ValueError(
            f"{owner_name}: serialized fields mismatch; "
            f"missing={missing}, unknown={unknown}"
        )


def _merge_serialized_fields(component_class) -> Dict[str, FieldMetadata]:
    fields = {}
    for base in reversed(component_class.__mro__):
        for name in base.__dict__.get('_non_serialized_fields_', ()):
            fields.pop(name, None)
        fields.update(base.__dict__.get('_serialized_fields_', {}))
    return fields


def _compile_serialized_fields(
    cls, *, descriptors: bool = True, reserved_attrs: frozenset[str] = frozenset()
) -> None:
    """Compile shared serialized declarations and owner-specific exclusions.

    Runtime storage stays with each owner: component descriptors may use CDS,
    while data objects store normalized values in their instance dictionary.
    """
    # Always create a fresh dict for this class (don't inherit from parent)
    cls._serialized_fields_ = {}
    cls._non_serialized_fields_ = frozenset()
    excluded = set(reserved_attrs)

    def _runtime_default(name, annotation):
        inherited = _merge_serialized_fields(cls).get(name)
        if inherited is not None:
            return inherited.default
        base_annotation, _markers = _unwrap_annotation(annotation)
        return get_annotation_default(base_annotation)

    def _install_hidden(name, default):
        hidden = HiddenField(default)
        hidden.__set_name__(cls, name)
        setattr(cls, name, hidden)

    # ── Resolve own-class annotations once ──────────────────────────
    # String annotations (incl. files using ``from __future__ import
    # annotations``) are evaluated against the defining module's globals
    # so Annotated and Optional metadata are preserved.
    # Resolve each annotation independently so an unresolved forward reference
    # affects only its field.
    own_annotations = dict(cls.__dict__.get('__annotations__', {}))
    resolved_hints: dict = {}
    if own_annotations:
        # inspect.get_annotations only inspects this class (not the whole MRO)
        # and evaluates against the defining module plus this class namespace,
        # which is exactly the contract this compiler needs.
        import inspect as _inspect
        try:
            resolved_hints = _inspect.get_annotations(cls, eval_str=True)
        except (NameError, TypeError):
            # Keep the raw string when this forward reference cannot yet be resolved.
            import sys as _sys
            _module = _sys.modules.get(cls.__module__)
            _globalns = getattr(_module, '__dict__', {})
            for _k, _v in own_annotations.items():
                if isinstance(_v, str):
                    try:
                        resolved_hints[_k] = eval(_v, _globalns, dict(vars(cls)))  # noqa: S307
                    except NameError:
                        resolved_hints[_k] = _v
                else:
                    resolved_hints[_k] = _v

    def _annotation_for(name):
        return resolved_hints.get(name, own_annotations.get(name))

    def _is_class_var(annotation) -> bool:
        if annotation is ClassVar or get_origin(annotation) is ClassVar:
            return True
        if isinstance(annotation, str):
            compact = annotation.replace(" ", "")
            return compact.startswith(("ClassVar[", "typing.ClassVar["))
        return False

    # ── Pass 1: attributes with a class-level value ──────────────────
    for attr_name in list(cls.__dict__):
        if attr_name in reserved_attrs:
            continue
        # Raw attribute from class __dict__ (avoids descriptor protocol)
        attr = cls.__dict__[attr_name]
        if isinstance(attr, HiddenField):
            excluded.add(attr_name)
            continue
        ann = _annotation_for(attr_name)
        if _is_class_var(ann):
            excluded.add(attr_name)
            if isinstance(attr, SerializedFieldDescriptor):
                setattr(cls, attr_name, attr.metadata.default)
            continue
        # Private annotations remain runtime-only by default. An explicit
        # serialized_field(), however, is an authoring declaration; this
        # is how hidden backing data participates in save and undo while
        # staying out of the Inspector.
        if attr_name.startswith('_') and not isinstance(
            attr, SerializedFieldDescriptor
        ):
            _base, markers = _unwrap_annotation(ann)
            if any(_is_marker(marker, NonSerialized) for marker in markers):
                excluded.add(attr_name)
            continue

        if callable(attr) or isinstance(attr, (property, classmethod, staticmethod)):
            continue
        # Public uppercase names are Python constants, not per-instance
        # Inspector fields.  An explicit field declaration still opts in.
        if attr_name.isupper() and not isinstance(
            attr, (SerializedFieldDescriptor, FieldMetadata)
        ):
            continue

        # CppProperty — delegates to a C++ component attribute.
        if getattr(attr, '_is_cpp_property', False):
            if hasattr(attr, 'metadata'):
                attr.metadata.name = attr_name
                cls._serialized_fields_[attr_name] = attr.metadata
            continue

        # serialized_field() descriptor — keep it, but fold in any
        # Annotated[] markers from a coexisting type annotation so
        # ``speed: Annotated[float, Range(0, 1)] = serialized_field(0.5)``
        # composes naturally.
        if isinstance(attr, SerializedFieldDescriptor):
            if ann is not None:
                _base, markers = _unwrap_annotation(ann)
                # Default values cannot identify empty-list element types and
                # need not have the same numeric kind as the annotation. Bind
                # the complete annotated contract before schema compilation;
                # presentation and explicitly authored type options stay intact.
                inferred = resolve_annotation(_base)
                if inferred is not None:
                    explicit = attr._explicit_type_options
                    if "field_type" not in explicit:
                        attr.metadata.field_type = inferred.field_type
                    if attr.metadata.field_type == inferred.field_type:
                        for semantic_name in (
                            'enum_type', 'element_type',
                            'element_class', 'serializable_class',
                            'component_type', 'asset_type', 'python_type',
                            'precision', 'fixed_shape', '_allow_dynamic_list',
                        ):
                            if semantic_name not in explicit:
                                val_to_copy = getattr(inferred, semantic_name)
                                if val_to_copy is not None or semantic_name != 'precision':
                                    setattr(attr.metadata, semantic_name, val_to_copy)
                        if attr.metadata.default is None:
                            attr.metadata.default = inferred.default
                        else:
                            attr.metadata.default = _coerce_default(attr.metadata, attr.metadata.default)
                if markers and _apply_markers(attr.metadata, markers) is None:
                    # Keep a runtime value while masking the inherited field.
                    excluded.add(attr_name)
                    _install_hidden(attr_name, attr.metadata.default)
                    continue
            cls._serialized_fields_[attr_name] = attr.metadata
            continue

        if isinstance(attr, FieldMetadata):
            cls._serialized_fields_[attr_name] = attr
            continue

        # Annotation present → annotation drives the field type; the
        # class value becomes the default (Unity-style declaration).
        metadata = None
        if ann is not None:
            metadata = build_field_from_annotation(ann, default=attr)
            if metadata is NON_SERIALIZED_FIELD:
                # Explicitly excluded: keep the plain class attribute as-is
                # (regular Python attr, not serialized, not in Inspector).
                excluded.add(attr_name)
                continue

        # No (usable) annotation → infer from the plain value.
        if metadata is None:
            if attr is None:
                continue  # bare ``x = None`` with no usable annotation
            from enum import Enum as _Enum
            field_type = infer_field_type_from_value(attr)
            elem_type, allow_dyn = _infer_list_element_type(attr) if field_type == FieldType.LIST else (None, False)
            metadata = FieldMetadata(
                name=attr_name,
                field_type=field_type,
                default=attr,
                element_type=elem_type,
                _allow_dynamic_list=allow_dyn,
                enum_type=type(attr) if isinstance(attr, _Enum) else None,
            )

        metadata.name = attr_name
        descriptor = SerializedFieldDescriptor(metadata)
        descriptor.__set_name__(cls, attr_name)
        setattr(cls, attr_name, descriptor)
        cls._serialized_fields_[attr_name] = metadata

    # ── Pass 2: annotation-only fields (no ``= value``) ─────────────
    for attr_name in own_annotations:
        if attr_name in reserved_attrs:
            continue
        if attr_name in cls.__dict__ or attr_name in cls._serialized_fields_:
            continue
        ann = _annotation_for(attr_name)
        if _is_class_var(ann):
            excluded.add(attr_name)
            setattr(cls, attr_name, _runtime_default(attr_name, ann))
            continue

        metadata = build_field_from_annotation(ann, default=_UNSET)
        if metadata is NON_SERIALIZED_FIELD:
            excluded.add(attr_name)
            _install_hidden(attr_name, _runtime_default(attr_name, ann))
            continue

        if attr_name.startswith('_'):
            default_value = get_annotation_default(ann)
            if default_value is not None:
                hidden = HiddenField(default=default_value)
                hidden.__set_name__(cls, attr_name)
                setattr(cls, attr_name, hidden)
            continue

        if metadata is not None:
            metadata.name = attr_name
            descriptor = SerializedFieldDescriptor(metadata)
            descriptor.__set_name__(cls, attr_name)
            setattr(cls, attr_name, descriptor)
            cls._serialized_fields_[attr_name] = metadata

    # Validate the effective MRO, before CDS/type registration. Overrides of
    # the same Python name are one field; distinct fields cannot share an ID.
    cls._non_serialized_fields_ = frozenset(excluded)
    merged_fields = _merge_serialized_fields(cls)
    identities = {}
    for name, metadata in merged_fields.items():
        identity = metadata.field_id if metadata.field_id is not None else name
        if identity in identities:
            raise ValueError(
                f"{cls.__name__}: duplicate field_id '{identity}' for "
                f"'{identities[identity]}' and '{name}'"
            )
        identities[identity] = name

    # Build the whole immutable view before publishing the type or its CDS
    # storage. Failed fields must not leave a partly compiled public schema.
    from .field_schema_compiler import compile_field_schema

    schemas = {}
    for name, metadata in merged_fields.items():
        declaration = next((base.__dict__[name] for base in cls.__mro__ if name in base.__dict__), _UNSET)
        if declaration is _UNSET:
            raise TypeError(f"{cls.__name__}.{name}: serialized field declaration is missing")
        if getattr(declaration, '_is_cpp_property', False):
            # Native fields are owned by the native catalog, not re-inferred
            # from Python wrapper metadata. Unmigrated wrappers have no schema.
            if declaration.schema is not None:
                schemas[name] = declaration.schema
        else:
            schemas[name] = compile_field_schema(metadata, f"{cls.__name__}.{name}")
    cls._field_schemas_ = MappingProxyType(schemas)

    if not descriptors:
        for name in cls._serialized_fields_:
            setattr(cls, name, None)


_SERIALIZED_FIELDS_CACHE = weakref.WeakKeyDictionary()
_DEFAULT_FIELDS = weakref.WeakKeyDictionary()
_OWNER_FIELDS = weakref.WeakKeyDictionary()


def clear_serialized_fields_cache(component_class=None):
    """Clear cached field metadata.

    If *component_class* is given, only that entry is removed.
    Otherwise the entire cache is flushed (used after hot-reload).
    """
    for cache in (_SERIALIZED_FIELDS_CACHE, _DEFAULT_FIELDS, _OWNER_FIELDS):
        if component_class is not None:
            cache.pop(component_class, None)
        else:
            cache.clear()


def _default_fields(cls):
    """Resolve the MRO once per schema. Mutable defaults and CDS slots are per instance."""
    fields = _DEFAULT_FIELDS.get(cls)
    if fields is None:
        entries = []
        for name, metadata in get_serialized_fields(cls).items():
            descriptor = next((base.__dict__[name] for base in cls.__mro__ if name in base.__dict__), None)
            if not hasattr(descriptor, '_is_cpp_property'):
                entries.append((name, metadata, descriptor if isinstance(descriptor, SerializedFieldDescriptor) else None))
        fields = _DEFAULT_FIELDS[cls] = tuple(entries)
    return fields


def _owner_fields(cls):
    """Reference types are available at scene attachment, after asset registration."""
    fields = _OWNER_FIELDS.get(cls)
    if fields is None:
        from .value_ownership import is_owned_reference_field
        fields = _OWNER_FIELDS[cls] = tuple(
            (name, meta) for name, meta in get_serialized_fields(cls).items() if is_owned_reference_field(meta)
        )
    return fields


def get_field_schema(component_class: type, field_name: str) -> 'FieldSchema':
    """Read the class's prepared immutable view; never compile on a read path."""
    return component_class.__dict__['_field_schemas_'][field_name]


def get_serialized_fields(component_class: Type['InxComponent']) -> Mapping[str, FieldMetadata]:
    """
    Get all serialized fields from a component class.  Results are cached.
    """
    cached = _SERIALIZED_FIELDS_CACHE.get(component_class)
    if cached is not None:
        return cached
    fields = _merge_serialized_fields(component_class)
    cached = MappingProxyType(fields)
    _SERIALIZED_FIELDS_CACHE[component_class] = cached
    return cached


def get_field_value(component: 'InxComponent', field_name: str) -> Any:
    """Get the value of a serialized field."""
    return getattr(component, field_name)


def set_field_value(component: 'InxComponent', field_name: str, value: Any):
    """Set the value of a serialized field."""
    setattr(component, field_name, value)


class HiddenField:
    """
    Marker class for fields that should not be serialized or shown in Inspector.
    
    Use hide_field() to create instances of this class.
    """
    def __init__(self, default: Any = None):
        self.default = default
    
    def __set_name__(self, owner, name):
        self._name = name
    
    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        hidden_name = f'_hidden_{self._name}'
        if not hasattr(obj, hidden_name):
            setattr(obj, hidden_name, copy.deepcopy(self.default))
        return getattr(obj, hidden_name)
    
    def __set__(self, obj, value):
        setattr(obj, f'_hidden_{self._name}', value)


def hide_field(default: Any = None) -> Any:
    """
    Mark a class-level field as hidden (not serialized, not shown in Inspector).
    
    Use this for internal state that shouldn't be exposed to the editor.
    
    Args:
        default: Default value for the field
    
    Example:
        class MyComponent(InxComponent):
            speed = 5.0           # Serialized, shown in Inspector
            _internal = 0         # Not serialized (private, starts with _)
            cache = hide_field()  # Not serialized, but public API
    """
    return HiddenField(default)


def int_field(
    default: int = 0,
    *,
    range: Optional[Tuple[float, float]] = None,
    tooltip: str = "",
    readonly: bool = False,
    header: str = "",
    space: float = 0.0,
    group: str = "",
    info_text: str = "",
    slider: bool = True,
    drag_speed: Optional[float] = None,
) -> Any:
    """
    Shortcut for creating an integer serialized field.
    
    Equivalent to: serialized_field(default=..., field_type=FieldType.INT, ...)
    
    Args:
        default: Default integer value
        range: (min, max) tuple for slider / bounded drag
        tooltip: Hover text in inspector
        readonly: If True, field cannot be modified
        header: Group header text
        space: Vertical spacing before field
        group: Collapsible group name
        info_text: Non-editable description line (dimmed)
        slider: Widget style when range is set (True = slider, False = drag)
        drag_speed: Override default drag speed
    
    Example:
        class MyComponent(InxComponent):
            count = int_field(default=5, range=(0, 100))
    """
    return serialized_field(
        default=default,
        field_type=FieldType.INT,
        range=range,
        tooltip=tooltip,
        readonly=readonly,
        header=header,
        space=space,
        group=group,
        info_text=info_text,
        slider=slider,
        drag_speed=drag_speed,
    )


# ── Unified list helper ──────────────────────────────────────────────
def list_field(
    *,
    element_type: FieldType,
    element_class: Optional[Type] = None,
    component_type: Optional[str] = None,
    asset_type: Optional[str] = None,
    default: Optional[list] = None,
    tooltip: str = "",
    readonly: bool = False,
    header: str = "",
    space: float = 0.0,
    group: str = "",
    info_text: str = "",
) -> Any:
    return serialized_field(
        default=list(default) if default is not None else [],
        field_type=FieldType.LIST,
        element_type=element_type,
        element_class=element_class,
        component_type=component_type,
        asset_type=asset_type,
        tooltip=tooltip,
        readonly=readonly,
        header=header,
        space=space,
        group=group,
        info_text=info_text,
    )


# ── Layer 2 helper: ComponentRef field ────────────────────────────────

def component_field(
    component_type: str = "",
    default=None,
    **kwargs,
) -> Any:
    """Create a ComponentRef field.

    Args:
        component_type: Optional filter — only accept components of this
            type name in the Inspector drag-drop slot.
        default: Default ComponentRef (auto-created if ``None``).

    Example::

        class Follower(InxComponent):
            target = component_field(component_type="PlayerController")
    """
    from .ref_wrappers import ComponentRef

    if default is None:
        default = ComponentRef(component_type=component_type)
    return serialized_field(
        default=default,
        field_type=FieldType.COMPONENT,
        component_type=component_type,
        **kwargs,
    )


def component_list_field(
    component_type: str = "",
    default: Optional[list] = None,
    **kwargs,
) -> Any:
    """Create a list field whose elements are ComponentRef instances.

    Args:
        component_type: Optional type filter shown in the Inspector.
        default: Optional default list.

    Example::

        class TeamManager(InxComponent):
            members = component_list_field(component_type="CharacterStats")
    """
    return list_field(
        element_type=FieldType.COMPONENT,
        component_type=component_type,
        default=default,
        **kwargs,
    )
