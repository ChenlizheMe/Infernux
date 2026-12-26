"""
BuiltinComponent — Base class for Python wrappers around C++ built-in components.

Provides a unified InxComponent interface for C++ components like Light,
MeshRenderer, and Camera.  The actual state lives in the C++ component;
Python CppProperty descriptors delegate reads/writes transparently.

Design:
    - BuiltinComponent inherits from InxComponent (unified type system)
    - No PyComponentProxy is created (C++ component is already in m_components)
    - Properties delegate to the C++ component via CppProperty descriptors
    - Wrappers are indexed by component_id and checked against the full native handle

Usage (from within an InxComponent script)::

    from infernux.components.builtin import Light, MeshRenderer

    class MyScript(InxComponent):
        def start(self):
            light = self.game_object.get_component(Light)
            light.intensity = 2.0

        def update(self, dt):
            mr = self.game_object.get_component(MeshRenderer)
            if mr:
                mr.casts_shadows = False
"""

from __future__ import annotations

import os
import sys
import weakref
from typing import Any, Dict, Optional, Type, TYPE_CHECKING

from . import fields as _fields
from .fields import FieldMetadata, FieldType
from .component import InxComponent

try:
    from infernux.lib._Infernux import (
        _fast_cpp_prop_get as _c_fast_cpp_prop_get,
        _fast_cpp_prop_miss as _c_fast_cpp_prop_miss,
        _fast_cpp_prop_set as _c_fast_cpp_prop_set,
    )
except (ImportError, AttributeError):
    _c_fast_cpp_prop_get = None
    _c_fast_cpp_prop_miss = None
    _c_fast_cpp_prop_set = None

if TYPE_CHECKING:
    from infernux.lib import Component as CppComponent, GameObject


# =============================================================================
# CppProperty — descriptor that delegates to a C++ component attribute
# =============================================================================


class CppProperty:
    """Descriptor that delegates get/set to a C++ component property.

    Used by BuiltinComponent subclasses to expose C++ properties as
    serialized fields within the InxComponent system.

    The ``_is_cpp_property`` flag allows InxComponent.__init_subclass__
    to recognise this descriptor without importing this module (no
    circular dependency).

    Args:
        cpp_attr: Attribute name on the pybind11 C++ component object.
        field_type: FieldType for Inspector rendering.
        default: Inspector and serialization metadata default.
        readonly: If ``True``, the property cannot be set from Python.
        tooltip: Hover text for the Inspector panel.
        header: Group header shown above this field in the Inspector.
        range: ``(min, max)`` tuple for numeric slider widgets.
        enum_type: Enum class for ENUM fields.
        related_components: Editor-only callback returning (component, property names)
            changed by this setter, so the normal transaction can restore them.

    Example::

        class Light(BuiltinComponent):
            _cpp_type_name = "Light"
            intensity = CppProperty("intensity", FieldType.FLOAT, default=1.0)
    """

    _is_cpp_property: bool = True  # marker for InxComponent.__init_subclass__

    def __init__(
        self,
        cpp_attr: str,
        field_type: FieldType = FieldType.UNKNOWN,
        default: Any = None,
        *,
        readonly: bool = False,
        tooltip: str = "",
        display_name_key: str = "",
        header: str = "",
        range: Optional[tuple] = None,
        enum_type=None,
        enum_labels: Optional[list] = None,
        element_type: Optional[FieldType] = None,
        element_class=None,
        visible_when=None,
        asset_type: Optional[str] = None,
        get_converter=None,
        set_converter=None,
        native_getter=None,
        native_setter=None,
        hdr: bool = False,
        curve_non_negative: bool = False,
        slider: bool = True,
        related_components=None,
    ):
        self.cpp_attr = cpp_attr
        self.schema = None
        self.get_converter = get_converter
        self.set_converter = set_converter
        self.native_getter = native_getter
        self.native_setter = native_setter
        self.related_components = related_components
        self._cached_cpp_type = None
        self._cached_fget = None
        self._cached_fset = None
        self._cached_scene_cls = None
        self._cached_scene_rev_fget = None
        self._fast_direct_get = (
            enum_type is None and get_converter is None and native_getter is None
        )
        self._fast_direct_set = (
            not readonly and enum_type is None and set_converter is None and native_setter is None
        )
        self.metadata = FieldMetadata(
            name="",  # filled by __set_name__ / __init_subclass__
            field_type=field_type,
            default=default,
            readonly=readonly,
            tooltip=tooltip,
            display_name_key=display_name_key,
            header=header,
            range=range,
            enum_type=enum_type,
            enum_labels=enum_labels,
            element_type=element_type,
            element_class=element_class,
            visible_when=visible_when,
            asset_type=asset_type,
            hdr=hdr,
            curve_non_negative=curve_non_negative,
            slider=slider,
        )

    @classmethod
    def from_native(cls, type_name: str, field_id: str, *, visible_when=None,
                    get_converter=None, set_converter=None,
                    native_getter=None, native_setter=None, related_components=None) -> CppProperty:
        """Project a native declaration into the existing Inspector descriptor."""
        if os.environ.get("INFERNUX_WEB_RUNTIME") == "1" or sys.platform in {"emscripten", "android"}:
            # Web and Android Players have no Inspector. Their Python wrappers only need the
            # direct native property bridge, while the native scene loader owns
            # validation and serialization.  Do not couple a published wasm
            # or mobile runtime to the editor-only semantic catalog.
            return cls(
                field_id,
                visible_when=visible_when,
                get_converter=get_converter,
                set_converter=set_converter,
                native_getter=native_getter,
                native_setter=native_setter,
                related_components=related_components,
            )
        from infernux.field_schema import get_native_field_schema
        from infernux.lib import _Infernux
        from .value_codec import VALUE_CODECS
        schema = get_native_field_schema(f"native:infernux.{type_name}", field_id)
        attributes = schema.to_document()["attributes"]
        enum = attributes.get("enum")
        enum_type = None
        if enum is not None:
            prefix = "native:infernux."
            if not enum["type_id"].startswith(prefix):
                raise ValueError("native property enum requires an engine-native identity")
            enum_type = getattr(_Infernux, enum["type_id"][len(prefix):])
        result = cls(
            field_id, FieldType[schema.value_type.removeprefix("FieldType.")], readonly=schema.read_only,
            tooltip=attributes.get("tooltip", ""), header=attributes.get("header", ""),
            range=tuple(attributes["range"]) if "range" in attributes else None, enum_type=enum_type,
            enum_labels=enum["labels"] if enum is not None else None,
            display_name_key=attributes.get("display_name_key", ""),
            element_type=(FieldType[attributes["element_type"].removeprefix("FieldType.")]
                          if attributes.get("element_type") else None),
            asset_type=attributes.get("asset_type"),
            visible_when=visible_when, get_converter=get_converter, set_converter=set_converter,
            native_getter=native_getter, native_setter=native_setter,
            related_components=related_components,
            slider=bool(attributes.get("slider", True)),
            hdr=bool(attributes.get("hdr", False)),
        )
        result.metadata.hidden = bool(attributes.get("hidden", False))
        result.metadata.former_names = tuple(attributes.get("former_names", ()))
        result.metadata.default = VALUE_CODECS.decode(attributes["default"], result.metadata, schema.property_path)
        result.schema = schema
        return result

    def normalize_value(self, candidate: Any) -> Any:
        """Normalize a canonical property using the shared field value rules."""
        from .fields import normalize_runtime_field_value
        from .value_codec import VALUE_CODECS

        if self.metadata.field_type is FieldType.ASSET:
            from infernux.core.asset_ref import AssetRefBase, get_asset_type_for_ref
            if (isinstance(candidate, AssetRefBase) and not candidate.guid and candidate._cached is not None
                    and get_asset_type_for_ref(candidate) == self.metadata.asset_type):
                # Runtime assets have no GUID document representation. Keep
                # their binding identity for the native setter and Undo.
                import copy
                return copy.copy(normalize_runtime_field_value(candidate, self.metadata))
        if self.metadata.field_type is FieldType.COMPONENT:
            if candidate is None:
                return None
            from .ref_wrappers import ComponentRef
            if isinstance(candidate, ComponentRef):
                candidate = candidate.resolve()
                if candidate is None:
                    raise ValueError(f"{self.schema.property_path}: component reference is unresolved")
            return candidate
        encoded = VALUE_CODECS.encode(candidate, self.schema.property_path)
        decoded = VALUE_CODECS.decode(encoded, self.metadata, self.schema.property_path)
        return normalize_runtime_field_value(decoded, self.metadata)

    def validate_value(self, instance: Any, value: Any) -> str:
        """Preflight this candidate against the target's complete native document."""
        from .value_codec import VALUE_CODECS

        cpp = instance._require_cpp_component()
        if bool(self.schema.attributes.get("setter_owns_document_shape", False)):
            return ""
        if self.metadata.field_type is FieldType.ENUM:
            encoded = int(value)
        elif self.metadata.field_type is FieldType.COMPONENT:
            native = self.set_converter(value) if self.set_converter is not None else value
            encoded = 0 if native is None else int(native.component_id)
        else:
            encoded = VALUE_CODECS.encode(value)
        serialized_name = self.schema.attributes["serialized_name"]
        validate_prop = getattr(cpp, "validate_property", None)
        if validate_prop is not None:
            validate_prop(serialized_name, encoded)
            return ""
        document = cpp.serialize_document()
        document[serialized_name] = encoded
        cpp.validate_document(document)
        return ""

    # Called by Python when the class body is processed.
    def __set_name__(self, owner: type, name: str):
        if not self.metadata.name:
            self.metadata.name = name

    def __get__(self, instance: Optional[Any], owner: type) -> Any:
        if instance is None:
            return self
        fget = self._cached_fget
        if fget is not None and self._fast_direct_get:
            if _c_fast_cpp_prop_get is not None:
                res = _c_fast_cpp_prop_get(instance, self._cached_cpp_type, fget)
                if res is not _c_fast_cpp_prop_miss:
                    return res
            else:
                obj_dict = instance.__dict__
                cpp = obj_dict.get("_cpp_component")
                if (
                    cpp is not None
                    and type(cpp) is self._cached_cpp_type
                    and not obj_dict.get("_is_destroyed")
                    and "_native_cleanup_binding" not in obj_dict
                ):
                    scene = obj_dict.get("_native_scene")
                    scene_fget = self._cached_scene_rev_fget
                    if scene_fget is None:
                        scene_fget = InxComponent._cached_scene_structure_fget
                        if scene_fget is not None:
                            self._cached_scene_rev_fget = scene_fget
                            self._cached_scene_cls = InxComponent._cached_scene_cls
                    if scene is not None and scene_fget is not None and type(scene) is self._cached_scene_cls:
                        try:
                            if scene_fget(scene) == obj_dict.get("_bound_structure_version"):
                                return fget(cpp)
                        except RuntimeError:
                            pass
            cpp = instance._require_cpp_component()
            if type(cpp) is self._cached_cpp_type:
                try:
                    return fget(cpp)
                except RuntimeError:
                    instance._require_cpp_component()
                    raise
        else:
            cpp = instance._require_cpp_component()
        try:
            if self.native_getter is not None:
                value = self.native_getter(cpp)
            elif fget is not None and type(cpp) is self._cached_cpp_type:
                value = fget(cpp)
            else:
                cpp_cls = type(cpp)
                prop = getattr(cpp_cls, self.cpp_attr, None)
                fget = getattr(prop, "fget", None)
                if fget is not None:
                    self._cached_cpp_type = cpp_cls
                    self._cached_fget = fget
                    self._cached_fset = getattr(prop, "fset", None)
                    value = fget(cpp)
                else:
                    value = getattr(cpp, self.cpp_attr)
        except RuntimeError:
            # Business failures do not retire a component. Only the native
            # lifetime resolver may invalidate it, including retirement from
            # inside a custom accessor after the initial resolution above.
            instance._require_cpp_component()
            raise
        enum_type = self.metadata.enum_type
        if enum_type is not None:
            if isinstance(enum_type, str):
                try:
                    import infernux.lib as _lib
                    enum_type = getattr(_lib, enum_type, None)
                    if enum_type is not None:
                        self.metadata.enum_type = enum_type
                except (ImportError, AttributeError):
                    enum_type = None
            if enum_type is not None and value is not None:
                try:
                    return enum_type(value)
                except (ValueError, KeyError, TypeError):
                    return value
        if self.get_converter is not None:
            value = self.get_converter(value)
        return value

    def __set__(self, instance: Any, value: Any) -> None:
        fset = self._cached_fset
        if fset is not None and self._fast_direct_set:
            if _c_fast_cpp_prop_set is not None:
                if _c_fast_cpp_prop_set(instance, self._cached_cpp_type, fset, value):
                    return
            else:
                obj_dict = instance.__dict__
                cpp = obj_dict.get("_cpp_component")
                if (
                    cpp is not None
                    and type(cpp) is self._cached_cpp_type
                    and not obj_dict.get("_is_destroyed")
                    and "_native_cleanup_binding" not in obj_dict
                ):
                    scene = obj_dict.get("_native_scene")
                    scene_fget = self._cached_scene_rev_fget
                    if scene_fget is None:
                        scene_fget = InxComponent._cached_scene_structure_fget
                        if scene_fget is not None:
                            self._cached_scene_rev_fget = scene_fget
                            self._cached_scene_cls = InxComponent._cached_scene_cls
                    if scene is not None and scene_fget is not None and type(scene) is self._cached_scene_cls:
                        try:
                            if scene_fget(scene) == obj_dict.get("_bound_structure_version"):
                                fset(cpp, value)
                                return
                        except RuntimeError:
                            pass
            cpp = instance._require_cpp_component()
            if type(cpp) is self._cached_cpp_type:
                try:
                    fset(cpp, value)
                    return
                except RuntimeError:
                    instance._require_cpp_component()
                    raise
        if self.metadata.readonly:
            raise AttributeError(
                f"Property '{self.metadata.name}' is read-only"
            )
        enum_type = self.metadata.enum_type
        if enum_type is not None:
            # Resolve string enum_type to the actual pybind11 enum class
            if isinstance(enum_type, str):
                try:
                    import infernux.lib as _lib
                    enum_type = getattr(_lib, enum_type, None)
                    if enum_type is not None:
                        self.metadata.enum_type = enum_type
                except (ImportError, AttributeError):
                    enum_type = None
            # Convert int → C++ enum so pybind11 accepts the value
            if enum_type is not None and isinstance(value, int):
                value = enum_type(value)
        if self.set_converter is not None:
            value = self.set_converter(value)
        cpp = instance._require_cpp_component()
        try:
            if self.native_setter is not None:
                self.native_setter(cpp, value)
            elif fset is not None and type(cpp) is self._cached_cpp_type:
                fset(cpp, value)
            else:
                cpp_cls = type(cpp)
                prop = getattr(cpp_cls, self.cpp_attr, None)
                fset = getattr(prop, "fset", None)
                if fset is not None:
                    self._cached_cpp_type = cpp_cls
                    self._cached_fget = getattr(prop, "fget", None)
                    self._cached_fset = fset
                    fset(cpp, value)
                else:
                    setattr(cpp, self.cpp_attr, value)
        except RuntimeError:
            instance._require_cpp_component()
            raise


# =============================================================================
# BuiltinComponent — base class
# =============================================================================


class BuiltinComponent(InxComponent):
    """Wrap a built-in C++ component for Python.

    Subclasses set ``_cpp_type_name`` to the registered native type name.
    Component lookup returns the wrapper, and the Inspector uses its
    ``CppProperty`` metadata. Serialization is handled by the native component.

    The native component runs in the C++ update loop. Attach a separate
    ``InxComponent`` to run Python lifecycle callbacks.
    """

    # ---- Must be overridden in concrete subclasses ----
    _cpp_type_name: str = ""
    _is_builtin_component_wrapper = True
    _registers_active_instance = False
    _uses_component_data_store = False

    # ---- Instance state / invariant defaults (overridden per instance by _bind_cpp) ----
    _cpp_component: Optional[Any] = None  # pybind11 C++ component reference
    _reload_owner = None
    _script_path: str = ""
    _component_id: int = 0
    _game_object = None
    _game_object_ref = None
    _native_handle = None
    _native_scene = None
    _bound_structure_version = None
    _native_game_object_handle = None
    _enabled: bool = True
    _execution_order: int = 0
    _has_started: bool = False
    _awake_called: bool = False
    _is_destroyed: bool = False
    _component_name: str = "BuiltinComponent"
    _script_guid: str = ""
    _registered_go_id = None
    _native_generation: int = 0
    _coroutine_scheduler = None
    _cds_slot = None
    _cds_class_id = None
    _cds_key = None
    _cds_finalizer = None
    _has_default_serialized_fields: bool = False

    # ---- Class-level registries ----
    _builtin_registry: Dict[str, Type["BuiltinComponent"]] = {}
    _wrapper_cache: weakref.WeakValueDictionary = weakref.WeakValueDictionary()

    # ------------------------------------------------------------------
    # Metaclass hook — register concrete subclasses automatically
    # ------------------------------------------------------------------

    def __init_subclass__(cls, **kwargs):
        # InxComponent.__init_subclass__ runs first via super() chain and
        # processes CppProperty descriptors (thanks to _is_cpp_property).
        super().__init_subclass__(**kwargs)

        cls._component_name = cls.__name__
        cls._script_guid = cls._asset_script_guid_ or cls._intrinsic_script_guid_
        cls._has_default_serialized_fields = bool(_fields._default_fields(cls))
        cpp_name = getattr(cls, "_cpp_type_name", "")
        if cpp_name and cpp_name != BuiltinComponent._cpp_type_name:
            BuiltinComponent._builtin_registry[cpp_name] = cls

    # ------------------------------------------------------------------
    # Binding / wrapping
    # ------------------------------------------------------------------

    def _bind_cpp(
        self, cpp_component: "CppComponent", game_object: "GameObject"
    ) -> None:
        """Bind this Python wrapper to an existing C++ component.

        Called after ``cls()`` construction to link the wrapper to the
        underlying C++ object.  Syncs component ID, enabled state, and
        game_object reference.
        """
        self._bind_native_component(cpp_component, game_object)
        BuiltinComponent._wrapper_cache[self._component_id] = self

    @classmethod
    def _get_or_create_wrapper(
        cls, cpp_component: "CppComponent", game_object: "GameObject"
    ) -> "BuiltinComponent":
        """Return an existing wrapper or create a new one.

        The numeric ID indexes the cache; the full native handle identifies
        the instance. New generations get new wrappers. Explicit Scene
        transfers rebind through ``_rebind_moved_components`` instead.
        """
        comp_id = cpp_component.component_id
        existing = BuiltinComponent._wrapper_cache.get(comp_id)
        if existing is not None:
            if (
                cls._is_same_native_instance(existing, cpp_component)
                and existing._get_bound_native_component() is not None
            ):
                return existing
            BuiltinComponent._wrapper_cache.pop(comp_id, None)
            existing._invalidate_native_binding()

        wrapper = cls.__new__(cls)
        if cls._has_default_serialized_fields:
            wrapper._init_serialized_fields()
        wrapper._bind_cpp(cpp_component, game_object)
        return wrapper

    @staticmethod
    def _is_same_native_instance(existing, cpp_component) -> bool:
        existing_handle = getattr(existing, "_native_handle", None)
        incoming_handle = getattr(cpp_component, "handle", None)
        return (
            existing_handle is not None
            and incoming_handle is not None
            and existing_handle == incoming_handle
        )

    @classmethod
    def _rebind_moved_components(cls, native_components) -> None:
        """Follow an explicit native Scene transfer without reviving replacements."""
        for native in native_components:
            handle = native.handle
            wrapper = BuiltinComponent._wrapper_cache.get(handle.id)
            if wrapper is None:
                continue
            previous = wrapper.__dict__.get("_native_handle")
            if (
                previous is not None
                and previous.id == handle.id
                and previous.generation == handle.generation
                and not wrapper._is_destroyed
            ):
                wrapper._bind_cpp(native, native.game_object)

    @classmethod
    def _retire_stale_wrappers(cls) -> None:
        """Retire dead strict handles after publication, preserving live worlds."""
        for component_id, wrapper in list(BuiltinComponent._wrapper_cache.items()):
            if (
                wrapper._is_native_binding_stale()
                and wrapper._get_bound_native_component() is None
            ):
                BuiltinComponent._wrapper_cache.pop(component_id, None)

    @classmethod
    def _invalidate_component_ids(cls, component_ids) -> None:
        """Invalidate wrappers whose native components were transactionally replaced."""
        for component_id in component_ids:
            wrapper = BuiltinComponent._wrapper_cache.pop(int(component_id), None)
            if wrapper is not None:
                wrapper._invalidate_native_binding()

    # ------------------------------------------------------------------
    # Property overrides (delegate to C++)
    # ------------------------------------------------------------------

    def _require_cpp_component(self):
        cpp = self._get_bound_native_component()
        if cpp is None:
            raise ReferenceError(
                f"{type(self).__name__} is not bound to a live native component"
            )
        return cpp

    # ------------------------------------------------------------------
    # Inspector rendering (override in subclasses for custom layout)
    # ------------------------------------------------------------------

    def render_inspector(self, ctx) -> None:
        """Render this component's inspector UI.

        Override in subclasses to customise the layout.  The default
        implementation renders all :class:`CppProperty` descriptors
        using the standard inspector field widgets.

        Args:
            ctx: The ImGui context (:class:`InxGUIContext`).
        """
        from infernux.engine.ui.inspector_components import render_builtin_via_setters
        render_builtin_via_setters(ctx, self, type(self))

    # ------------------------------------------------------------------
    # Property overrides (delegate to C++)
    # ------------------------------------------------------------------

    @property  # type: ignore[override]
    def enabled(self) -> bool:
        cpp = self._get_bound_native_component()
        if cpp is not None:
            try:
                return bool(cpp.enabled)
            except RuntimeError:
                self._invalidate_native_binding()
                return self._enabled
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self._enabled = value
        cpp = self._get_bound_native_component()
        if cpp is not None:
            try:
                cpp.enabled = value
            except RuntimeError:
                self._invalidate_native_binding()

    @property
    def is_valid(self) -> bool:
        return self._get_bound_native_component() is not None and not self._is_destroyed

    def __getattr__(self, name: str):
        cpp = self._get_bound_native_component()
        if cpp is not None:
            # Handle resolution owns lifetime. A live property's state error
            # must propagate without retiring the component that reported it.
            return getattr(cpp, name)
        raise AttributeError(f"{type(self).__name__!s} has no attribute {name!r}")

    @property
    def component_id(self) -> int:
        cpp = self._get_bound_native_component()
        if cpp is not None:
            try:
                return cpp.component_id
            except RuntimeError:
                self._invalidate_native_binding()
                return self._component_id
        return self._component_id

    # ------------------------------------------------------------------
    # Serialization (delegate to C++ component)
    # ------------------------------------------------------------------

    def serialize(self) -> str:
        """Serialize via the C++ component's own serializer."""
        cpp = self._get_bound_native_component()
        if cpp is not None:
            try:
                return cpp.serialize()
            except Exception as exc:
                from infernux.debug import Debug
                Debug.log_warning(f"BuiltinComponent serialize failed for {self._cpp_type_name}: {exc}")
                self._invalidate_native_binding()
        return "{}"

    def _serialize_fields(self) -> str:
        """Alias kept for InxComponent compatibility."""
        return self.serialize()

    def deserialize(self, json_str: str) -> bool:
        """Deserialize via the C++ component."""
        cpp = self._get_bound_native_component()
        if cpp is not None:
            try:
                return bool(cpp.deserialize(json_str))
            except Exception as exc:
                from infernux.debug import Debug
                Debug.log_warning(f"BuiltinComponent deserialize failed for {self._cpp_type_name}: {exc}")
                self._invalidate_native_binding()
        return False

    def serialize_document(self) -> dict:
        """Return the native component document without a JSON text round-trip."""
        cpp = self._get_bound_native_component()
        if cpp is None:
            raise RuntimeError(f"{self._cpp_type_name} is not bound to a native component")
        return cpp.serialize_document()

    def deserialize_document(self, document: dict) -> bool:
        """Apply a native component document without a JSON text round-trip."""
        cpp = self._get_bound_native_component()
        if cpp is None:
            raise RuntimeError(f"{self._cpp_type_name} is not bound to a native component")
        return bool(cpp.deserialize_document(document))

    def apply_authoring_document(self, document: dict) -> bool:
        """Apply editable values while keeping this instance's internal references."""
        return bool(self._require_cpp_component().apply_authoring_document(document))

    def prepare_authoring_document(self, document: dict) -> dict:
        return self._require_cpp_component().prepare_authoring_document(document)

    def _deserialize_fields(self, json_str: str) -> None:
        """Alias kept for InxComponent compatibility."""
        self.deserialize(json_str)

    # ------------------------------------------------------------------
    # String representation
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        bound = self._get_bound_native_component() is not None
        return (
            f"<{self.__class__.__name__}"
            f" cpp={self._cpp_type_name}"
            f" bound={bound}"
            f" id={self._component_id}>"
        )
