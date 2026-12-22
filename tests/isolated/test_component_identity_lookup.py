"""Stable component lookup follows each world's published GUID registration."""
from types import SimpleNamespace as S

import pytest

from infernux.components import registry


@pytest.fixture
def registrations(monkeypatch):
    from infernux.engine import runtime_dispatch, runtime_worlds

    domain = [None]
    monkeypatch.setattr(runtime_worlds, "current_world_runtime", lambda: domain[0])
    monkeypatch.setattr(runtime_dispatch, "publish_runtime_dispatch_epoch", lambda *_, **__: S(commit=lambda: None))
    monkeypatch.setattr(registry, "_author_type_registrations", {})
    monkeypatch.setattr(registry, "_author_script_registrations", {})
    monkeypatch.setattr(registry, "_registration_revision", 0)
    return domain


def component(script_guid, type_guid, *, name="SharedName"):
    return type(name, (), {
        "_asset_script_guid_": script_guid,
        "_get_type_guid": classmethod(lambda cls: type_guid),
        "_get_intrinsic_script_guid": classmethod(lambda cls: "intrinsic-" + script_guid),
    })


def test_same_named_script_types_replace_and_restore_by_complete_identity(registrations, tmp_path):
    first, second = component("script-a", "type-a"), component("script-b", "type-b")
    first_path, second_path = str(tmp_path / "A.py"), str(tmp_path / "B.py")
    registry.register_component_type(first, script_path=first_path)
    registry.register_component_type(second, script_path=second_path)
    snapshot = registry.snapshot_component_registry_state()
    lookup = registry.get_type_by_identity
    assert lookup("SharedName", "script-a", "type-a") is first
    assert lookup("SharedName", "script-b", "type-b") is second
    assert lookup("SharedName", "intrinsic-script-a", "type-a") is first
    assert lookup("SharedName", "script-a", "type-b") is None
    assert lookup("OtherName", "script-a", "type-a") is None
    assert lookup("SharedName", "script-a", "absent") is None
    replacement = component("script-a", "type-a")
    registry.register_component_type(replacement, script_path=first_path)
    assert lookup("SharedName", "script-a", "type-a") is replacement
    assert lookup("SharedName", "script-b", "type-b") is second
    registry.restore_component_registry_state(snapshot)
    assert lookup("SharedName", "script-a", "type-a") is first
    registry.unregister_component_script(first_path)
    assert lookup("SharedName", "script-a", "type-a") is None
    assert lookup("SharedName", "script-b", "type-b") is second


def test_failed_publication_and_world_local_registrations_do_not_change_other_worlds(
    registrations, monkeypatch, tmp_path,
):
    from infernux.engine import runtime_dispatch

    path = str(tmp_path / "World.py")
    authored = component("script", "type")
    registry.register_component_type(authored, script_path=path)
    world_a = S(type_registrations=dict(registry._type_table()), script_registrations=dict(registry._script_table()))
    world_b = S(type_registrations=dict(registry._type_table()), script_registrations=dict(registry._script_table()))
    registrations[0] = world_a
    world_type = component("script", "type")
    registry.register_component_type(world_type, script_path=path)
    assert registry.get_type_by_identity("SharedName", "script", "type") is world_type

    def reject(*_):
        raise RuntimeError("dispatch publication rejected")

    monkeypatch.setattr(runtime_dispatch, "publish_runtime_dispatch_epoch", reject)
    with pytest.raises(RuntimeError, match="publication rejected"):
        registry.register_component_type(component("script", "type"), script_path=path)
    assert registry.get_type_by_identity("SharedName", "script", "type") is world_type
    registrations[0] = world_b
    assert registry.get_type_by_identity("SharedName", "script", "type") is authored
    registrations[0] = None
    assert registry.get_type_by_identity("SharedName", "script", "type") is authored


def test_lookup_does_not_inspect_unrelated_types_or_accept_an_obsolete_alias(registrations, tmp_path):
    selected = component("script", "type")
    registry.register_component_type(selected, script_path=str(tmp_path / "Selected.py"))

    class Unrelated:
        @classmethod
        def _get_intrinsic_script_guid(cls):
            pytest.fail("unrelated component inspected during exact identity lookup")

    registry._type_table()["unrelated"] = S(component_type=Unrelated)
    assert registry.get_type_by_identity("SharedName", "script", "type") is selected
    # A class may retain its provisional registration while asset binding
    # publishes its final GUID. The old key is not a current type identity.
    registry._type_table()["provisional-type"] = registry._type_table()["type"]
    assert registry.get_type_by_identity("SharedName", "script", "provisional-type") is None
