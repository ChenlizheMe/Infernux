"""Property-edit undo commands."""

from __future__ import annotations

import copy
from contextlib import nullcontext
import json
from typing import Any, Callable, Optional

from infernux.debug import Debug
from infernux.engine.undo._base import (
    UndoCommand,
    _snapshot_value,
    capture_write_barrier_value,
    safe_values_equal,
)
from infernux.engine.undo._helpers import (
    _game_object_id_of, _comp_type_name_of, _stable_target_id,
    _resolve_target, _get_scene_by_world_id, _safe_attr,
)


class SetPropertyCommand(UndoCommand):
    """Generic property-edit via ``setattr(target, name, value)``."""

    _is_property_edit = True
    MERGE_WINDOW: float = 0.3

    def __init__(self, target: Any, prop_name: str,
                 old_value: Any, new_value: Any,
                 description: str = ""):
        super().__init__(description or f"Set {prop_name}")
        self._target = target
        self._prop_name = prop_name
        self._old_value = _snapshot_value(old_value)
        self._new_value = _snapshot_value(new_value)
        self._target_id: int = _stable_target_id(target)
        self._component_id: int = int(getattr(target, "component_id", 0) or 0)
        self._game_object_id: int = _game_object_id_of(target)
        self._comp_type_name: str = _comp_type_name_of(target) if self._game_object_id else ""
        scene = _target_scene(target)
        self._scene_world_id = int(_safe_attr(scene, "world_id", 0) or 0)
        self._runtime_world_id = _history_runtime_world_id(scene)
        self._field_id = _history_field_id(target, prop_name)
        self._builtin_wrapper_cls = None
        try:
            from infernux.components.builtin_component import BuiltinComponent

            if isinstance(target, BuiltinComponent):
                self._builtin_wrapper_cls = type(target)
        except ImportError:
            pass

    def _live(self):
        target = _resolve_target(
            self._target, self._game_object_id, self._comp_type_name, self._component_id,
            scene_world_id=self._scene_world_id,
        )
        wrapper_cls = self._builtin_wrapper_cls
        if target is None or wrapper_cls is None or isinstance(target, wrapper_cls):
            return target
        game_object = getattr(target, "game_object", None)
        if game_object is None:
            return target
        return wrapper_cls._get_or_create_wrapper(target, game_object)

    def _resolved_prop_name(self, target: Any) -> str:
        try:
            from infernux.engine.reload.epoch_transaction import resolve_evolved_field_name

            return resolve_evolved_field_name(target, self._prop_name, field_id=self._field_id)
        except ImportError:
            return self._prop_name

    def _apply(self, value: Any) -> None:
        with _history_world_scope(self._runtime_world_id):
            target = self._live()
            setattr(target, self._resolved_prop_name(target), capture_write_barrier_value(value))

    def execute(self) -> None:
        self._apply(self._new_value)

    def undo(self) -> None:
        self._apply(self._old_value)

    def can_merge(self, other: UndoCommand) -> bool:
        if type(other) is not type(self):
            return False
        return (self._target_id == other._target_id
                and self._game_object_id == other._game_object_id
                and self._scene_world_id == other._scene_world_id
                and self._runtime_world_id == other._runtime_world_id
                and self._comp_type_name == other._comp_type_name
                and self._prop_name == other._prop_name
                and self._field_id == other._field_id
                and (other.timestamp - self.timestamp) <= self.MERGE_WINDOW)

    def merge(self, other: SetPropertyCommand) -> None:
        self._new_value = _snapshot_value(other._new_value)
        self.timestamp = other.timestamp


BuiltinPropertyCommand = SetPropertyCommand


class RelatedComponentPropertyCommand(SetPropertyCommand):
    """Replay the actual component edits produced by an aggregate setter."""

    def __init__(self, target, prop_name, old_value, new_value, description, related):
        super().__init__(target, prop_name, old_value, new_value, description)
        self._before = target.serialize_document()
        self._related = tuple(
            (component, name, _snapshot_value(getattr(component, name)))
            for component, names in related for name in names
        )
        self._replay = None

    def execute(self):
        from infernux.engine.undo._base import CompoundCommand

        super().execute()
        self._replay = CompoundCommand([
            GenericComponentCommand(self._live(), self._before, self._live().serialize_document(),
                                    self.description, mergeable=False),
            *[
                SetPropertyCommand(component, name, before, after, self.description)
                for component, name, before in self._related
                if before != (after := getattr(component, name))
            ],
        ], self.description)

    def undo(self):
        self._replay.undo()

    def redo(self):
        self._replay.redo()

    def can_merge(self, other):
        return False


class GenericComponentCommand(UndoCommand):
    """Undo/redo for a native component document edit."""

    _is_property_edit = True
    MERGE_WINDOW: float = 0.3

    def __init__(self, comp: Any, old_document: dict, new_document: dict,
                 description: str = "", *, mergeable: bool = True):
        super().__init__(description or f"Edit {getattr(comp, 'type_name', 'Component')}")
        self._comp = comp
        self._old_document = copy.deepcopy(old_document)
        self._new_document = copy.deepcopy(new_document)
        self._comp_id: int = getattr(comp, "component_id", id(comp))
        self._game_object_id: int = _game_object_id_of(comp)
        self._comp_type_name: str = _comp_type_name_of(comp)
        self._scene_world_id: int = _infer_world_id(comp)
        self._mergeable = bool(mergeable)

    def _live(self):
        return _resolve_target(
            self._comp, self._game_object_id, self._comp_type_name, self._comp_id,
            scene_world_id=self._scene_world_id,
        )

    def execute(self) -> None:
        comp = self._live()
        if comp is None or not comp.deserialize_document(self._new_document):
            raise RuntimeError(f"GenericComponent('{self._comp_type_name}').execute failed")

    def undo(self) -> None:
        comp = self._live()
        if not comp.deserialize_document(self._old_document):
            raise RuntimeError(f"GenericComponent('{self._comp_type_name}').undo failed")

    def redo(self) -> None:
        comp = self._live()
        if not comp.deserialize_document(self._new_document):
            raise RuntimeError(f"GenericComponent('{self._comp_type_name}').redo failed")

    def can_merge(self, other: UndoCommand) -> bool:
        if not isinstance(other, GenericComponentCommand):
            return False
        return (self._mergeable
                and other._mergeable
                and self._comp_id == other._comp_id
                and self._game_object_id == other._game_object_id
                and (other.timestamp - self.timestamp) <= self.MERGE_WINDOW)

    def merge(self, other: GenericComponentCommand) -> None:
        self._new_document = copy.deepcopy(other._new_document)
        self.timestamp = other.timestamp


class PythonComponentDocumentCommand(UndoCommand):
    """Undo/redo one complete Python serialized-field document edit."""

    _is_property_edit = True
    MERGE_WINDOW: float = 0.3

    def __init__(self, comp: Any, old_document: dict, new_document: dict,
                 description: str = "", edit_key: str = ""):
        super().__init__(description or f"Edit {_comp_type_name_of(comp)}")
        self._comp = comp
        self._old_document = copy.deepcopy(old_document)
        self._new_document = copy.deepcopy(new_document)
        self._comp_id: int = getattr(comp, "component_id", id(comp))
        self._game_object_id: int = _game_object_id_of(comp)
        self._comp_type_name: str = _comp_type_name_of(comp)
        self._scene_world_id: int = _infer_world_id(comp)
        self._edit_key = str(edit_key)

    def _live(self):
        return _resolve_target(
            self._comp, self._game_object_id, self._comp_type_name, self._comp_id,
            scene_world_id=self._scene_world_id,
        )

    @staticmethod
    def _apply(comp: Any, document: dict) -> None:
        if comp is None or not hasattr(comp, "_deserialize_fields_document"):
            raise RuntimeError("Python component document target is unavailable")
        comp._deserialize_fields_document(copy.deepcopy(document))

    def execute(self) -> None:
        self._apply(self._live(), self._new_document)

    def undo(self) -> None:
        target = self._live()
        self._apply(target, self._old_document)

    def redo(self) -> None:
        target = self._live()
        self._apply(target, self._new_document)

    def can_merge(self, other: UndoCommand) -> bool:
        return (
            isinstance(other, PythonComponentDocumentCommand)
            and self._comp_id == other._comp_id
            and self._game_object_id == other._game_object_id
            and self._edit_key == other._edit_key
            and (other.timestamp - self.timestamp) <= self.MERGE_WINDOW
        )

    def merge(self, other: PythonComponentDocumentCommand) -> None:
        self._new_document = copy.deepcopy(other._new_document)
        self.timestamp = other.timestamp


class MaterialDocumentCommand(UndoCommand):
    """Undo/redo for typed material edits followed by an atomic save."""

    _is_property_edit = False
    MERGE_WINDOW: float = 0.3
    marks_dirty: bool = False

    def __init__(self, material: Any, old_document: dict, new_document: dict,
                 description: str = "Edit Material",
                 refresh_callback: Optional[Callable[[Any], None]] = None,
                 edit_key: str = ""):
        super().__init__(description)
        self._material = material
        self._old_document = copy.deepcopy(old_document)
        self._new_document = copy.deepcopy(new_document)
        self._refresh_callback = refresh_callback
        self._material_id = self._stable_id(material)
        self._edit_key = edit_key or ""

    @staticmethod
    def _stable_id(material: Any) -> int:
        guid = getattr(material, "guid", "")
        if guid:
            return hash(("material-guid", guid))
        fp = getattr(material, "file_path", "")
        if fp:
            return hash(("material-file", fp))
        return id(material)

    def execute(self) -> None:
        self._apply(self._new_document)

    def undo(self) -> None:
        self._apply(self._old_document)

    def redo(self) -> None:
        self._apply(self._new_document)

    def can_merge(self, other: UndoCommand) -> bool:
        if not isinstance(other, MaterialDocumentCommand):
            return False
        return (self._material_id == other._material_id
                and self._edit_key == other._edit_key
                and (other.timestamp - self.timestamp) <= self.MERGE_WINDOW)

    def merge(self, other: MaterialDocumentCommand) -> None:
        self._new_document = copy.deepcopy(other._new_document)
        self.timestamp = other.timestamp

    def _apply(self, document: dict) -> None:
        if not self._material.deserialize_document(document):
            raise RuntimeError("material document restore failed")
        save = getattr(self._material, "save", None)
        save_ok = False
        if callable(save):
            result = save()
            save_ok = bool(result) if result is not None else True
        if save_ok:
            fp = getattr(self._material, "file_path", "") or ""
            if fp:
                try:
                    from infernux.core.assets import AssetManager

                    serialize = getattr(self._material, "serialize", None)
                    material_json = serialize() if callable(serialize) else ""
                    if not isinstance(material_json, str) or not material_json:
                        material_json = json.dumps(
                            document,
                            ensure_ascii=False,
                            allow_nan=False,
                            separators=(",", ":"),
                        )
                    # save() only submits durability. The restored material is
                    # already the authoritative live value, so publish its
                    # preview revision without evicting/reloading the cache.
                    # note_asset_edit deduplicates a snapshot already emitted
                    # by set_material_save_snapshot.
                    AssetManager.note_asset_edit(
                        fp,
                        material_json=material_json,
                    )
                except Exception as exc:
                    Debug.log_suppressed(
                        "undo._property_commands.AssetManager.note_asset_edit",
                        exc,
                    )
        if self._refresh_callback:
            self._refresh_callback(self._material)


class ResourceDocumentCommand(UndoCommand):
    """Undo/redo a strict resource document and publish it through one callback."""

    _is_property_edit = False
    MERGE_WINDOW: float = 0.3
    marks_dirty: bool = False

    def __init__(self, resource: Any, old_document: dict, new_document: dict,
                 description: str = "Edit Resource",
                 publish_callback: Optional[Callable[[Any], None]] = None,
                 edit_key: str = ""):
        super().__init__(description)
        self._resource = resource
        self._old_document = copy.deepcopy(old_document)
        self._new_document = copy.deepcopy(new_document)
        self._publish_callback = publish_callback
        self._resource_id = self._stable_id(resource)
        self._edit_key = edit_key

    @staticmethod
    def _stable_id(resource: Any) -> int:
        guid = getattr(resource, "guid", "")
        if guid:
            return hash((type(resource), "guid", guid))
        native = getattr(resource, "native", None)
        file_path = getattr(resource, "file_path", "") or getattr(native, "file_path", "")
        if file_path:
            return hash((type(resource), "file", file_path))
        return id(resource)

    def execute(self) -> None:
        self._apply(self._new_document)

    def undo(self) -> None:
        self._apply(self._old_document)

    def redo(self) -> None:
        self._apply(self._new_document)

    def can_merge(self, other: UndoCommand) -> bool:
        if not isinstance(other, ResourceDocumentCommand):
            return False
        return (self._resource_id == other._resource_id
                and self._edit_key == other._edit_key
                and (other.timestamp - self.timestamp) <= self.MERGE_WINDOW)

    def merge(self, other: ResourceDocumentCommand) -> None:
        self._new_document = copy.deepcopy(other._new_document)
        self.timestamp = other.timestamp

    def _apply(self, document: dict) -> None:
        result = self._resource.deserialize_document(document)
        if result is False:
            raise RuntimeError("resource document restore failed")
        if self._publish_callback is not None:
            self._publish_callback(self._resource)
            return
        save = getattr(self._resource, "save", None)
        if not callable(save):
            raise RuntimeError("resource document command requires a publish callback or save()")
        save_result = save()
        if save_result is False:
            raise RuntimeError("resource document save failed")


class SetMaterialSlotCommand(UndoCommand):
    """Undo/redo for MeshRenderer material-slot assignment."""

    _is_property_edit = True
    MERGE_WINDOW: float = 0.3

    def __init__(self, renderer, slot: int, old_guid: str, new_guid: str,
                 description: str = ""):
        super().__init__(description or f"Set Material Slot {slot}")
        self._renderer = renderer
        self._component_id: int = int(getattr(renderer, "component_id", 0) or 0)
        self._slot = slot
        self._old_guid = old_guid or ""
        self._new_guid = new_guid or ""
        self._game_object_id: int = _game_object_id_of(renderer)
        self._comp_type_name: str = _comp_type_name_of(renderer) if self._game_object_id else ""
        self._scene_world_id: int = _infer_world_id(renderer)

    def _live(self):
        return _resolve_target(
            self._renderer, self._game_object_id, self._comp_type_name, self._component_id,
            scene_world_id=self._scene_world_id,
        )

    def execute(self) -> None:
        target = self._live()
        target.set_material(self._slot, self._new_guid)

    def undo(self) -> None:
        target = self._live()
        target.set_material(self._slot, self._old_guid)

    def redo(self) -> None:
        target = self._live()
        target.set_material(self._slot, self._new_guid)

    def can_merge(self, other: UndoCommand) -> bool:
        if not isinstance(other, SetMaterialSlotCommand):
            return False
        return (self._game_object_id == other._game_object_id
                and self._component_id == other._component_id
                and self._comp_type_name == other._comp_type_name
                and self._slot == other._slot
                and (other.timestamp - self.timestamp) <= self.MERGE_WINDOW)

    def merge(self, other: SetMaterialSlotCommand) -> None:
        self._new_guid = other._new_guid
        self.timestamp = other.timestamp


class SceneEnvironmentCommand(UndoCommand):
    """Apply one environment delta to the scene document owning the action."""

    _is_property_edit = True
    MERGE_WINDOW: float = 0.3

    def __init__(self, old_values: dict, new_values: dict,
                 description: str = "Edit Environment"):
        super().__init__(description)
        self._old_values = copy.deepcopy(old_values)
        self._new_values = copy.deepcopy(new_values)
        from infernux.engine.interaction import DocumentRegistry
        from infernux.engine.scene_manager import SceneFileManager

        sfm = SceneFileManager.instance()
        document_id = sfm.document_id if sfm is not None else ""
        locator = DocumentRegistry.instance().locate(document_id) if document_id else None
        self._scene_stable_id = locator.stable_id if locator is not None else ""

    def _scene(self):
        from infernux.engine.interaction import DocumentRegistry
        from infernux.engine.scene_manager import SceneFileManager
        from infernux.lib import SceneManager

        sfm = SceneFileManager.instance()
        document_id = sfm.document_id if sfm is not None else ""
        locator = DocumentRegistry.instance().locate(document_id) if document_id else None
        if not self._scene_stable_id or locator is None:
            raise RuntimeError("environment command has no live scene document")
        if locator.stable_id != self._scene_stable_id:
            raise RuntimeError("environment command resolved to a different scene document")
        scene = SceneManager.instance().get_active_scene()
        if scene is None:
            raise RuntimeError("environment command has no active scene")
        return scene

    def _apply(self, values: dict) -> None:
        self._scene().set_environment(copy.deepcopy(values))

    def execute(self) -> None:
        self._apply(self._new_values)

    def undo(self) -> None:
        self._apply(self._old_values)

    def redo(self) -> None:
        self._apply(self._new_values)

    def can_merge(self, other: UndoCommand) -> bool:
        return (
            isinstance(other, SceneEnvironmentCommand)
            and self._scene_stable_id == other._scene_stable_id
            and tuple(sorted(self._new_values)) == tuple(sorted(other._new_values))
            and (other.timestamp - self.timestamp) <= self.MERGE_WINDOW
        )

    def merge(self, other: SceneEnvironmentCommand) -> None:
        self._new_values = copy.deepcopy(other._new_values)
        self.timestamp = other.timestamp


def _target_scene(target: Any):
    go = _safe_attr(target, "game_object")
    if go is None and _safe_attr(target, "id", 0) and not _safe_attr(target, "component_id", 0):
        go = target
    return _safe_attr(go, "scene") if go is not None else None


def _infer_world_id(target: Any) -> int:
    return int(_safe_attr(_target_scene(target), "world_id", 0) or 0)


def _history_runtime_world_id(scene: Any) -> int:
    if _safe_attr(scene, "is_preview", False):
        from infernux.lib import SceneManager

        return int(SceneManager.instance()._authoring_runtime_world_id)
    return int(_safe_attr(scene, "_runtime_world_id", 0) or 0)


def _history_world_scope(runtime_world_id: int):
    if runtime_world_id:
        from infernux.lib import SceneManager, _Infernux

        if int(SceneManager.instance()._current_runtime_world_id or 0) != runtime_world_id:
            return _Infernux._RuntimeWorldScope(runtime_world_id)
    return nullcontext()


def _history_field_id(target: Any, name: str) -> str | None:
    from infernux.components.fields import get_serialized_fields

    field = get_serialized_fields(type(target)).get(name)
    return field.field_id if field is not None else None


class ComponentFieldDeltaCommand(UndoCommand):
    """Apply a delta to one field identified by world, entity, component, and field name.

    Execute, undo, and redo leave sibling fields untouched.
    """

    _is_property_edit = True
    MERGE_WINDOW: float = 0.3

    def __init__(
        self,
        target: Any,
        field_name: str,
        before_value: Any,
        after_value: Any,
        description: str = "",
        *,
        world_id: int = 0,
        entity_id: int = 0,
        component_id: int = 0,
        field_kind: str = "auto",
        before_present: bool = True,
        after_present: bool = True,
        gesture_id: str = "",
    ) -> None:
        field = str(field_name or "").strip()
        if not field:
            raise ValueError("ComponentFieldDeltaCommand requires a non-empty field_name")
        super().__init__(description or f"Set {field}")
        self._target = target
        self.field_name: str = field
        self.entity_id: int = int(entity_id or (_game_object_id_of(target) if target is not None else 0) or 0)
        self.component_id: int = int(
            component_id
            or (getattr(target, "component_id", 0) if target is not None else 0)
            or 0
        )
        self.world_id: int = int(world_id or (_infer_world_id(target) if target is not None else 0) or 0)
        self._scene_world_id: int = self.world_id
        scene = _target_scene(target) if target is not None else None
        if scene is None and self.world_id > 0:
            scene = _get_scene_by_world_id(self.world_id)
        self._runtime_world_id = _history_runtime_world_id(scene)
        self._field_id = _history_field_id(target, field)
        self._target_id: int = _stable_target_id(target) if target is not None else (self.component_id or self.entity_id)
        self._comp_type_name: str = _comp_type_name_of(target) if target is not None else ""
        self._gesture_id: str = str(gesture_id or "")
        self._before_present: bool = bool(before_present)
        self._after_present: bool = bool(after_present)

        self._builtin_wrapper_cls = None
        if target is not None:
            try:
                from infernux.components.builtin_component import BuiltinComponent

                if isinstance(target, BuiltinComponent):
                    self._builtin_wrapper_cls = type(target)
            except ImportError:
                pass

        resolved_kind = str(field_kind or "auto").strip().lower()
        if resolved_kind == "auto":
            resolved_kind = self._detect_field_kind(target, field)
        if resolved_kind not in ("python_field", "native_document", "attribute"):
            raise ValueError(f"Unsupported ComponentFieldDeltaCommand field_kind: {resolved_kind!r}")
        self._field_kind: str = resolved_kind

        self._before_value = capture_write_barrier_value(before_value)
        self._after_value = capture_write_barrier_value(after_value)
        self._before_encoded = self._encode_python_field(target, field, self._before_value) if self._field_kind == "python_field" else None
        self._after_encoded = self._encode_python_field(target, field, self._after_value) if self._field_kind == "python_field" else None

    @property
    def logical_address(self) -> tuple[int, int, int, str]:
        return (self.world_id, self.entity_id, self.component_id, self.field_name)

    @staticmethod
    def _detect_field_kind(target: Any, field: str) -> str:
        if target is None:
            return "attribute"
        for klass in type(target).__mro__:
            desc = klass.__dict__.get(field)
            if desc is not None and getattr(desc, "_is_cpp_property", False):
                return "attribute"
        try:
            from infernux.components.fields import get_serialized_fields
        except ImportError:
            return "attribute"
        if (
            not getattr(target, "_cpp_type_name", "")
            and callable(getattr(target, "_deserialize_fields_document", None))
            and field in get_serialized_fields(type(target))
        ):
            return "python_field"
        return "attribute"

    @staticmethod
    def _encode_python_field(target: Any, field: str, value: Any) -> Any:
        if target is None:
            return capture_write_barrier_value(value)
        try:
            from infernux.components.fields import get_serialized_fields
            from infernux.components.value_codec import VALUE_CODECS
        except ImportError:
            return capture_write_barrier_value(value)
        if field in get_serialized_fields(type(target)):
            try:
                return copy.deepcopy(
                    VALUE_CODECS.encode(value, f"{type(target).__name__}.{field}")
                )
            except (TypeError, ValueError):
                pass
        return capture_write_barrier_value(value)

    def _resolve_on_object(self, obj: Any) -> Any:
        if obj is None:
            raise RuntimeError(f"History entity {self.entity_id} is unavailable for '{self.field_name}'")
        if self._comp_type_name == "GameObject" or (not self._comp_type_name and not self.component_id):
            return obj
        if self._comp_type_name == "Transform" and not self.component_id:
            tr = getattr(obj, "transform", None)
            if tr is None:
                raise RuntimeError(f"Transform unavailable on entity {self.entity_id}")
            return tr
        if self.component_id > 0:
            for comp in (obj.get_py_components() or ()):
                if int(getattr(comp, "component_id", 0) or 0) == self.component_id:
                    return comp
            for comp in (obj.get_components() or ()):
                if int(getattr(comp, "component_id", 0) or 0) == self.component_id:
                    return comp
            raise RuntimeError(
                f"Component id={self.component_id} ({self._comp_type_name}) is unavailable on entity {self.entity_id}"
            )
        matches = [
            comp for comp in (obj.get_py_components() or ())
            if _comp_type_name_of(comp) == self._comp_type_name
        ]
        if not matches:
            matches = [
                comp for comp in (obj.get_components() or ())
                if _comp_type_name_of(comp) == self._comp_type_name
            ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise RuntimeError(
                f"Ambiguous peer components of type '{self._comp_type_name}' on entity {self.entity_id} without component_id"
            )
        raise RuntimeError(
            f"Component '{self._comp_type_name}' is unavailable on entity {self.entity_id}"
        )

    def _resolve_in_world(self) -> Any:
        if not self.entity_id:
            if self._target is None:
                raise RuntimeError(f"History target is unavailable for field '{self.field_name}'")
            if getattr(self._target, "_is_destroyed", False) or getattr(self._target, "is_valid", True) is False:
                raise RuntimeError(f"History target has been destroyed for field '{self.field_name}'")
            if self.world_id > 0:
                actual_wid = _infer_world_id(self._target)
                if actual_wid > 0 and actual_wid != self.world_id:
                    raise RuntimeError(
                        f"History target belongs to world {actual_wid}, expected world {self.world_id}"
                    )
            return self._target

        if self.world_id > 0:
            scene = _get_scene_by_world_id(self.world_id)
            if scene is None:
                raise RuntimeError(f"Scene {self.world_id} is unavailable")
            target = self._resolve_on_object(scene.find_by_id(self.entity_id))
        else:
            target = _resolve_target(
                self._target,
                self.entity_id,
                self._comp_type_name or "Component",
                self.component_id,
            )

        wrapper_cls = self._builtin_wrapper_cls
        if target is None or wrapper_cls is None or isinstance(target, wrapper_cls):
            return target
        game_object = getattr(target, "game_object", None)
        if game_object is None:
            return target
        return wrapper_cls._get_or_create_wrapper(target, game_object)

    def _apply_field(self, value: Any, encoded: Any, present: bool) -> None:
        with _history_world_scope(self._runtime_world_id):
            self._apply_field_in_world(value, encoded, present)

    def _apply_field_in_world(self, value: Any, encoded: Any, present: bool) -> None:
        live = self._resolve_in_world()
        if live is None:
            raise RuntimeError(f"Component target unavailable for '{self.field_name}'")

        active_field = self.field_name
        try:
            from infernux.engine.reload.epoch_transaction import resolve_evolved_field_name

            active_field = resolve_evolved_field_name(live, self.field_name, field_id=self._field_id)
        except ImportError:
            active_field = self.field_name

        if self._field_kind == "python_field":
            deserializer = getattr(live, "_deserialize_fields_document", None)
            if callable(deserializer):
                from infernux.components.fields import get_serialized_fields

                if active_field not in get_serialized_fields(type(live)):
                    raise RuntimeError(f"History field '{active_field}' is no longer serialized on {type(live).__name__}")
                sparse_doc = {"__type_name__": type(live).__name__, active_field: copy.deepcopy(encoded)}
                comp_id = int(getattr(live, "_component_id", 0) or getattr(live, "component_id", 0) or 0)
                if comp_id > 0:
                    sparse_doc["__component_id__"] = comp_id
                deserializer(sparse_doc)
            else:
                setattr(live, active_field, capture_write_barrier_value(value))
            return

        if self._field_kind == "native_document":
            serializer = getattr(live, "serialize_document", None)
            deserializer = getattr(live, "deserialize_document", None)
            if not callable(serializer) or not callable(deserializer):
                raise RuntimeError(
                    f"Native document target '{self._comp_type_name}' lacks serialize/deserialize_document"
                )
            doc = copy.deepcopy(serializer())
            if present:
                doc[active_field] = capture_write_barrier_value(value)
            else:
                doc.pop(active_field, None)
            if deserializer(doc) is False:
                raise RuntimeError(
                    f"ComponentFieldDeltaCommand('{self._comp_type_name}.{active_field}') rejected delta"
                )
            return

        setattr(live, active_field, capture_write_barrier_value(value))

    def execute(self) -> None:
        self._apply_field(self._after_value, self._after_encoded, self._after_present)

    def undo(self) -> None:
        self._apply_field(self._before_value, self._before_encoded, self._before_present)

    def redo(self) -> None:
        self._apply_field(self._after_value, self._after_encoded, self._after_present)

    def can_merge(self, other: UndoCommand) -> bool:
        if not isinstance(other, ComponentFieldDeltaCommand):
            return False
        if (
            self.logical_address != other.logical_address
            or self._field_id != other._field_id
            or self._field_kind != other._field_kind
            or self._target_id != other._target_id
            or self._comp_type_name != other._comp_type_name
        ):
            return False
        if self._gesture_id or other._gesture_id:
            return bool(self._gesture_id) and self._gesture_id == other._gesture_id
        return (other.timestamp - self.timestamp) <= self.MERGE_WINDOW

    def merge(self, other: UndoCommand) -> None:
        if not isinstance(other, ComponentFieldDeltaCommand):
            raise TypeError("ComponentFieldDeltaCommand can only merge with ComponentFieldDeltaCommand")
        self._after_value = capture_write_barrier_value(other._after_value)
        self._after_encoded = copy.deepcopy(other._after_encoded)
        self._after_present = other._after_present
        self.timestamp = other.timestamp


_RENDER_STATE_JSON_TO_ATTR: dict[str, str] = {
    "cullMode": "cull_mode",
    "frontFace": "front_face",
    "polygonMode": "polygon_mode",
    "lineWidth": "line_width",
    "depthTestEnable": "depth_test_enable",
    "depthWriteEnable": "depth_write_enable",
    "depthCompareOp": "depth_compare_op",
    "blendEnable": "blend_enable",
    "srcColorBlendFactor": "src_color_blend_factor",
    "dstColorBlendFactor": "dst_color_blend_factor",
    "colorBlendOp": "color_blend_op",
    "srcAlphaBlendFactor": "src_alpha_blend_factor",
    "dstAlphaBlendFactor": "dst_alpha_blend_factor",
    "alphaBlendOp": "alpha_blend_op",
    "alphaClipEnabled": "alpha_clip_enabled",
    "alphaClipThreshold": "alpha_clip_threshold",
    "renderQueue": "render_queue",
}


def _unwrap_native_material(material: Any) -> Any:
    if material is None:
        return None
    native = getattr(material, "native", None)
    return native if native is not None else material


def _settle_material_preview_overlay(native_mat: Any) -> None:
    has_overlay = getattr(native_mat, "has_preview_overlay", None)
    clear_overlays = getattr(native_mat, "clear_preview_overlays", None)
    if callable(has_overlay) and callable(clear_overlays):
        if has_overlay():
            clear_overlays(False)
    elif callable(getattr(native_mat, "end_preview_overlay", None)) and callable(has_overlay):
        while has_overlay():
            native_mat.end_preview_overlay(False)


def _apply_material_single_property(
    native_mat: Any,
    prop_name: str,
    entry: Any,
    *,
    present: bool = True,
    ptype_hint: Optional[int] = None,
) -> bool:
    """Apply a single material property delta without calling deserialize_document."""
    _settle_material_preview_overlay(native_mat)

    if not present:
        remover = getattr(native_mat, "remove_property", None)
        if callable(remover):
            remover(prop_name)
            return True
        return False

    ptype = ptype_hint
    raw_val = entry
    is_tex_dict = False
    if isinstance(entry, dict) and ("type" in entry or "value" in entry or "guid" in entry):
        if "type" in entry and ptype is None:
            ptype = int(entry["type"])
        if "guid" in entry or ptype == 6:
            is_tex_dict = True
            raw_val = str(entry.get("guid", "") or "")
        else:
            raw_val = entry.get("value")

    if ptype == 6 or is_tex_dict:
        guid_str = str(raw_val or "")
        if guid_str:
            setter = getattr(native_mat, "set_texture_guid", None)
            if callable(setter):
                setter(prop_name, guid_str)
                return True
        else:
            clearer = getattr(native_mat, "clear_texture", None)
            if callable(clearer):
                clearer(prop_name)
                return True
            setter = getattr(native_mat, "set_texture_guid", None)
            if callable(setter):
                setter(prop_name, "")
                return True
        return False

    if ptype in (5, 12):
        size = 3 if ptype == 12 else 4
        set_mat = getattr(native_mat, "set_matrix", None)
        if callable(set_mat):
            if isinstance(raw_val, (list, tuple)) and len(raw_val) == size * size and not isinstance(raw_val[0], (list, tuple)):
                rows = [[float(raw_val[col * size + row]) for col in range(size)] for row in range(size)]
            else:
                rows = raw_val
            set_mat(prop_name, rows)
            return True
        return False

    set_param = getattr(native_mat, "set_param", None)
    has_prop = getattr(native_mat, "has_property", None)
    if callable(set_param) and (not callable(has_prop) or has_prop(prop_name)):
        val_to_pass = raw_val
        if isinstance(val_to_pass, list):
            val_to_pass = tuple(val_to_pass)
        set_param(prop_name, val_to_pass)
        return True

    # Typed setters fallback when property is being newly introduced
    if ptype == 0 and callable(getattr(native_mat, "set_float", None)):
        native_mat.set_float(prop_name, float(raw_val))
        return True
    if ptype == 1 and callable(getattr(native_mat, "set_vector2", None)):
        native_mat.set_vector2(prop_name, tuple(raw_val))
        return True
    if ptype == 2 and callable(getattr(native_mat, "set_vector3", None)):
        native_mat.set_vector3(prop_name, tuple(raw_val))
        return True
    if ptype == 3 and callable(getattr(native_mat, "set_vector4", None)):
        native_mat.set_vector4(prop_name, tuple(raw_val))
        return True
    if ptype == 4 and callable(getattr(native_mat, "set_int", None)):
        native_mat.set_int(prop_name, int(raw_val))
        return True
    if ptype == 7 and callable(getattr(native_mat, "set_color", None)):
        native_mat.set_color(prop_name, tuple(raw_val))
        return True
    if ptype == 10 and callable(getattr(native_mat, "set_bool", None)):
        native_mat.set_bool(prop_name, bool(raw_val))
        return True
    if ptype == 11 and callable(getattr(native_mat, "set_uint", None)):
        native_mat.set_uint(prop_name, int(raw_val))
        return True

    # Pure-Python mock material fallback: mutate only properties[prop_name] in place
    doc_dict = getattr(native_mat, "document", None)
    if isinstance(doc_dict, dict) and isinstance(doc_dict.get("properties"), dict):
        if isinstance(entry, dict) and ("value" in entry or "guid" in entry or "type" in entry):
            doc_dict["properties"][prop_name] = copy.deepcopy(entry)
        else:
            slot = doc_dict["properties"].setdefault(prop_name, {})
            if isinstance(slot, dict):
                slot["value"] = capture_write_barrier_value(raw_val)
            else:
                doc_dict["properties"][prop_name] = capture_write_barrier_value(raw_val)
        return True

    props_dict = getattr(native_mat, "properties", None)
    if isinstance(props_dict, dict):
        props_dict[prop_name] = capture_write_barrier_value(raw_val)
        return True

    return False


def _apply_material_render_state_delta(
    native_mat: Any,
    state_patch: dict[str, Any],
    *,
    target_overrides: Optional[int] = None,
    changed_override_mask: int = 0,
) -> bool:
    """Apply only changed RenderState fields without touching properties or m_buffers."""
    _settle_material_preview_overlay(native_mat)

    get_rs = getattr(native_mat, "get_render_state", None)
    set_rs = getattr(native_mat, "set_render_state", None)
    if callable(get_rs) and callable(set_rs):
        current_overrides = int(getattr(native_mat, "render_state_overrides", 0) or 0)
        rs = get_rs()
        alpha_touched = False
        for key, val in state_patch.items():
            attr = _RENDER_STATE_JSON_TO_ATTR.get(key, key)
            if not hasattr(rs, attr):
                return False
            setattr(rs, attr, val)
            if attr in ("alpha_clip_enabled", "alpha_clip_threshold"):
                alpha_touched = True
        set_rs(rs)
        if target_overrides is not None:
            if changed_override_mask:
                merged_overrides = (current_overrides & ~changed_override_mask) | (
                    int(target_overrides) & changed_override_mask
                )
            else:
                merged_overrides = int(target_overrides)
            native_mat.render_state_overrides = merged_overrides
        else:
            native_mat.render_state_overrides = current_overrides
        if alpha_touched and callable(getattr(native_mat, "sync_alpha_clip_property", None)):
            native_mat.sync_alpha_clip_property()
        return True

    doc_dict = getattr(native_mat, "document", None)
    if isinstance(doc_dict, dict):
        rs_dict = doc_dict.setdefault("renderState", {})
        if isinstance(rs_dict, dict):
            for key, val in state_patch.items():
                rs_dict[key] = capture_write_barrier_value(val)
            if target_overrides is not None:
                if int(target_overrides):
                    doc_dict["renderStateOverrides"] = int(target_overrides)
                else:
                    doc_dict.pop("renderStateOverrides", None)
            return True
    return False


def try_apply_material_document_delta(
    resource: Any,
    source_document: dict,
    target_document: dict,
    edit_key: str,
) -> bool:
    """Apply a fine-grained delta between two material documents if addressable by edit_key.

    Returns True when applied via delta setters (preserving sibling properties
    and ``m_buffers``); returns False when full ``deserialize_document`` is needed
    (e.g., full shader replacement or untyped mock).
    """
    native = _unwrap_native_material(resource)
    if native is None or not isinstance(source_document, dict) or not isinstance(target_document, dict):
        return False

    key = str(edit_key or "").strip()
    if "@gesture:" in key:
        key = key.split("@gesture:", 1)[0].strip()
    if key.startswith("property."):
        prop_name = key[len("property."):]
        if not prop_name:
            return False
        target_props = target_document.get("properties")
        if not isinstance(target_props, dict):
            return False
        present = prop_name in target_props
        entry = target_props.get(prop_name)
        return _apply_material_single_property(native, prop_name, entry, present=present)

    if key.startswith("render_state."):
        src_rs = source_document.get("renderState")
        dst_rs = target_document.get("renderState")
        if not isinstance(src_rs, dict) or not isinstance(dst_rs, dict):
            return False
        patch = {
            k: copy.deepcopy(v)
            for k, v in dst_rs.items()
            if k not in src_rs or not safe_values_equal(src_rs[k], v)
        }
        src_ov = int(source_document.get("renderStateOverrides", 0) or 0)
        dst_ov = int(target_document.get("renderStateOverrides", 0) or 0)
        ov_mask = src_ov ^ dst_ov
        if not patch and ov_mask == 0:
            return True
        return _apply_material_render_state_delta(
            native,
            patch,
            target_overrides=dst_ov,
            changed_override_mask=ov_mask,
        )

    return False


class MaterialParamDeltaCommand(UndoCommand):
    """Apply a delta to a material property or specific render-state fields.

    Resolve the material by GUID or path. Apply changes in place to preserve
    other properties and bound GPU buffers.
    """

    _is_property_edit = False
    MERGE_WINDOW: float = 0.3
    marks_dirty: bool = False

    def __init__(
        self,
        material: Any,
        prop_name_or_state: str,
        before_value: Any,
        after_value: Any,
        description: str = "",
        *,
        material_guid: str = "",
        material_path: str = "",
        param_kind: str = "auto",
        ptype: Optional[int] = None,
        before_present: bool = True,
        after_present: bool = True,
        before_overrides: Optional[int] = None,
        after_overrides: Optional[int] = None,
        refresh_callback: Optional[Callable[[Any], None]] = None,
        persist: bool = True,
        gesture_id: str = "",
    ) -> None:
        key = str(prop_name_or_state or "").strip()
        if not key:
            raise ValueError("MaterialParamDeltaCommand requires prop_name_or_state")
        super().__init__(description or f"Edit Material {key}")
        self._material = material
        native = _unwrap_native_material(material)
        self.material_guid: str = str(
            material_guid
            or getattr(material, "guid", "")
            or getattr(native, "guid", "")
            or ""
        ).strip()
        self.material_path: str = str(
            material_path
            or getattr(material, "file_path", "")
            or getattr(native, "file_path", "")
            or ""
        ).strip()
        self.prop_name_or_state: str = key
        self._ptype = ptype
        self._before_value = capture_write_barrier_value(before_value)
        self._after_value = capture_write_barrier_value(after_value)
        self._before_present = bool(before_present)
        self._after_present = bool(after_present)
        self._before_overrides = before_overrides
        self._after_overrides = after_overrides
        self._refresh_callback = refresh_callback
        self._persist = bool(persist)
        self._gesture_id = str(gesture_id or "")

        kind = str(param_kind or "auto").strip().lower()
        if kind == "auto":
            if key == "render_state" or key.startswith("render_state."):
                kind = "render_state"
            else:
                kind = "property"
        if kind not in ("property", "render_state"):
            raise ValueError(f"Unsupported MaterialParamDeltaCommand param_kind: {kind!r}")
        self._param_kind = kind

    @property
    def material_key(self) -> str:
        if self.material_guid:
            return f"guid:{self.material_guid}"
        if self.material_path:
            return f"path:{self.material_path}"
        return f"runtime:{id(self._material)}"

    @property
    def logical_address(self) -> tuple[str, str]:
        return (self.material_key, self.prop_name_or_state)

    def _resolve_live_material(self) -> Any:
        if self._material is not None:
            native = _unwrap_native_material(self._material)
            is_deleted = getattr(native, "is_deleted", None)
            disposed = bool(getattr(self._material, "_disposed", False))
            if not disposed and not (callable(is_deleted) and is_deleted()):
                return self._material

        if self.material_guid:
            try:
                from infernux.core.assets import AssetManager
            except ImportError:
                AssetManager = None  # type: ignore[assignment]
            if AssetManager is not None:
                loaded = AssetManager.load_by_guid(self.material_guid)
                if loaded is not None:
                    return loaded
            try:
                from infernux.lib import AssetRegistry
            except ImportError:
                AssetRegistry = None  # type: ignore[assignment]
            if AssetRegistry is not None:
                native = AssetRegistry.instance().load_material_by_guid(self.material_guid)
                if native is not None:
                    return native

        if self.material_path:
            try:
                from infernux.core.material import Material
            except ImportError:
                Material = None  # type: ignore[assignment]
            if Material is not None:
                try:
                    loaded = Material.load(self.material_path)
                    if loaded is not None:
                        return loaded
                except (OSError, RuntimeError, ValueError):
                    pass

        raise RuntimeError(f"Material target unavailable for '{self.material_key}'")

    def _apply(self, value: Any, present: bool, target_overrides: Optional[int], other_overrides: Optional[int]) -> None:
        mat = self._resolve_live_material()
        native = _unwrap_native_material(mat)
        if native is None:
            raise RuntimeError(f"Material native handle unavailable for '{self.material_key}'")

        if self._param_kind == "render_state":
            if not isinstance(value, dict):
                raise TypeError("MaterialParamDeltaCommand render_state value must be a dict")
            ov_mask = (
                (int(target_overrides) ^ int(other_overrides))
                if target_overrides is not None and other_overrides is not None
                else 0
            )
            if not _apply_material_render_state_delta(
                native,
                value,
                target_overrides=target_overrides,
                changed_override_mask=ov_mask,
            ):
                raise RuntimeError(f"Failed to apply material render_state delta '{self.prop_name_or_state}'")
        else:
            prop_name = self.prop_name_or_state.removeprefix("property.")
            if not _apply_material_single_property(
                native,
                prop_name,
                value,
                present=present,
                ptype_hint=self._ptype,
            ):
                raise RuntimeError(f"Failed to apply material property delta '{prop_name}'")

        if self._persist:
            self._schedule_persistence(mat, native)

        if self._refresh_callback is not None:
            self._refresh_callback(mat)

    def _schedule_persistence(self, mat: Any, native: Any) -> None:
        fp = self.material_path or str(getattr(native, "file_path", "") or "")
        if not fp or "::submat:" in fp or bool(getattr(native, "is_builtin", False)):
            return
        try:
            from infernux.core.material import Material

            if Material._suppress_auto_save:
                return
        except ImportError:
            pass
        try:
            from infernux.engine.play_mode import PlayModeManager, PlayModeState

            pm = PlayModeManager.instance()
            if pm is not None and pm.state is not PlayModeState.EDIT:
                return
        except ImportError:
            pass
        try:
            from infernux.core.assets import AssetManager
            from infernux.engine.interaction.material_authoring import dump_material_document

            ser_doc = getattr(native, "serialize_authoring_document", None) or getattr(native, "serialize_document", None)
            snapshot = ""
            if callable(ser_doc):
                doc = ser_doc()
                if isinstance(doc, dict):
                    snapshot = dump_material_document(doc)
            if not snapshot:
                ser_str = getattr(native, "serialize", None)
                if callable(ser_str):
                    snapshot = ser_str() or ""
            if snapshot and AssetManager._asset_database is not None:
                AssetManager.set_material_save_snapshot(fp, snapshot)
                AssetManager.schedule_asset_save("material", fp, native)
                return
        except Exception as exc:
            Debug.log_suppressed("MaterialParamDeltaCommand.schedule_persistence", exc)

    def execute(self) -> None:
        self._apply(self._after_value, self._after_present, self._after_overrides, self._before_overrides)

    def undo(self) -> None:
        self._apply(self._before_value, self._before_present, self._before_overrides, self._after_overrides)

    def redo(self) -> None:
        self._apply(self._after_value, self._after_present, self._after_overrides, self._before_overrides)

    def can_merge(self, other: UndoCommand) -> bool:
        if not isinstance(other, MaterialParamDeltaCommand):
            return False
        if self.logical_address != other.logical_address or self._param_kind != other._param_kind:
            return False
        if self._gesture_id or other._gesture_id:
            return bool(self._gesture_id) and self._gesture_id == other._gesture_id
        return (other.timestamp - self.timestamp) <= self.MERGE_WINDOW

    def merge(self, other: UndoCommand) -> None:
        if not isinstance(other, MaterialParamDeltaCommand):
            raise TypeError("MaterialParamDeltaCommand can only merge with MaterialParamDeltaCommand")
        if self._param_kind == "render_state" and isinstance(self._after_value, dict) and isinstance(other._after_value, dict):
            merged_after = dict(self._after_value)
            merged_after.update(capture_write_barrier_value(other._after_value))
            self._after_value = merged_after
        else:
            self._after_value = capture_write_barrier_value(other._after_value)
        self._after_present = other._after_present
        self._after_overrides = other._after_overrides
        self.timestamp = other.timestamp
