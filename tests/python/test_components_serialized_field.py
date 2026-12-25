"""Tests for infernux.components.fields — field types, metadata, descriptors.

Merges tests from test_component_annotation_defaults.py.
"""

import weakref

from infernux.components import InxComponent
from infernux.components.fields import (
    FieldType,
    FieldMetadata,
    SerializedFieldDescriptor,
    get_serialized_fields,
    serialized_field,
)


def test_scalar_defaults_keep_range_and_subclass_copy_semantics():
    from infernux.components.fields import FieldMetadata, copy_serialized_field_default

    class AnnotatedInt(int):
        pass

    metadata = FieldMetadata(name="gain", field_type=FieldType.INT, default=25)
    assert copy_serialized_field_default(metadata) == 25
    metadata.range = (0, 10)
    assert copy_serialized_field_default(metadata) == 10
    metadata.range = None
    metadata.default = AnnotatedInt(7)
    metadata.default.history = []
    first = copy_serialized_field_default(metadata)
    first.history.append(8)
    assert copy_serialized_field_default(metadata).history == []
    assert metadata.default.history == []


def test_null_serialized_reference_uses_annotation_and_retains_constraints():
    from infernux.lib import GameObject
    from infernux.components.ref_wrappers import GameObjectRef

    class Reporter(InxComponent):
        target: GameObject = serialized_field(
            default=None,
            header="References",
            tooltip="Select a renderer",
            required_component="MeshRenderer",
        )

    metadata = get_serialized_fields(Reporter)["target"]
    assert metadata.field_type == FieldType.GAME_OBJECT
    assert isinstance(metadata.default, GameObjectRef)
    assert metadata.header == "References"
    assert metadata.tooltip == "Select a renderer"
    assert metadata.required_component == "MeshRenderer"
    assert Reporter().target is None
    assert Reporter._field_schemas_["target"].value_type == "FieldType.GAME_OBJECT"


def test_cached_initialization_keeps_inherited_lists_and_owner_metadata_per_schema():
    from infernux.components.fields import _default_fields, _owner_fields, clear_serialized_fields_cache
    from infernux.lib import GameObject

    class Base(InxComponent):
        slots: list[int] = serialized_field(default=[1, 2])

    class Derived(Base):
        target: GameObject = serialized_field(default=None)

    first = Derived()
    defaults, owned = _default_fields(Derived), _owner_fields(Derived)
    first.slots.append(3)
    assert list(first.slots) == [1, 2, 3]
    assert list(Derived().slots) == list(Base().slots) == [1, 2]
    assert _default_fields(Derived) is defaults
    assert [name for name, _ in owned] == ["target"]
    assert not _owner_fields(Base)
    clear_serialized_fields_cache(Derived)
    assert _default_fields(Derived) is not defaults
    assert _owner_fields(Derived) is not owned
    assert list(Derived().slots) == [1, 2]


class TestSerializedFieldFactory:
    @staticmethod
    def _owner_type():
        descriptor = SerializedFieldDescriptor(
            FieldMetadata(name="value", field_type=FieldType.STRING, default="")
        )

        class Owner:
            value = descriptor

        return Owner

    def test_writes_only_consult_an_already_loaded_editor(self, monkeypatch):
        import builtins
        import sys
        from types import SimpleNamespace
        from infernux.components.adaptive_list import AdaptiveListProxy

        owner = self._owner_type()()
        slots = AdaptiveListProxy(owner=owner, field_name="slots")
        original = builtins.__import__

        def importing(name, *args, **kwargs):
            assert not name.startswith("infernux.engine.undo")
            return original(name, *args, **kwargs)

        monkeypatch.delitem(sys.modules, "infernux.engine.undo", raising=False)
        monkeypatch.setattr(builtins, "__import__", importing)
        owner.value = "before"
        slots.append(1)
        seen = []
        manager = SimpleNamespace(
            has_active_write_barrier=True,
            notify_component_field_write_barrier=lambda obj, name: seen.append((name, obj.value, list(slots))),
        )
        loaded = SimpleNamespace(UndoManager=SimpleNamespace(instance=lambda: manager))
        monkeypatch.setitem(sys.modules, "infernux.engine.undo", loaded)
        owner.value = "after"
        slots.append(2)
        owner._inf_deserializing = True
        owner.value = "restored"
        slots.append(3)
        assert seen == [("value", "before", [1]), ("slots", "after", [1])]

    def test_values_are_owned_by_the_instance(self):
        Owner = self._owner_type()
        first = Owner()
        second = Owner()

        first.value = "first"
        second.value = "second"
        assert first.value == "first"
        assert second.value == "second"

        del first.value
        assert first.value == ""
        assert second.value == "second"

    def test_collected_instance_does_not_affect_a_live_sibling(self):
        import gc

        Owner = self._owner_type()
        live = Owner()
        live.value = "kept"
        dying = Owner()
        dying.value = "temporary"
        reference = weakref.ref(dying)

        del dying
        gc.collect()

        assert reference() is None
        assert live.value == "kept"
