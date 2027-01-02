"""Render ownership and the component lifecycle index have different keys."""
import pytest

from infernux.components import InxComponent
from infernux.components.registry import get_python_attachment_blockers
from infernux.engine.component_restore import PythonComponentRestoreError, clone_game_object_transactionally
from infernux.engine.hierarchy_creation_service import HierarchyCreationService
from infernux.engine.scene_document_transaction import SceneDocumentTransaction
from infernux.lib import SceneManager
from infernux.renderstack import RenderStack


def test_attached_stacks_remain_in_both_world_and_component_indices(scene):
    peer = SceneManager.instance().create_scene("RenderStackPeer")
    first_owner = scene.create_game_object("FirstStack")
    second_owner = peer.create_game_object("SecondStack")
    first = first_owner.add_component(RenderStack)
    second = second_owner.add_component(RenderStack)
    RenderStack.refresh_active_instance(scene)
    RenderStack.refresh_active_instance(peer)

    assert first in InxComponent._active_instances.get(first_owner.id, ())
    assert second in InxComponent._active_instances.get(second_owner.id, ())
    assert RenderStack.instance(scene) is first
    assert RenderStack.instance(peer) is second
    first.enabled = False
    assert RenderStack.instance(scene) is None
    assert RenderStack.instance(peer) is second
    first.enabled = True
    RenderStack.refresh_active_instance(scene)
    assert RenderStack.instance(scene) is first
    assert first in InxComponent._active_instances[first_owner.id]


def test_disabled_stack_owns_scene_slot_until_removed(scene):
    creation = HierarchyCreationService()
    owner = scene.create_game_object("Settings")
    other = scene.create_game_object("Other")
    stack = owner.add_component(RenderStack)
    stack.enabled = False
    owner.active = False

    assert RenderStack.instance(scene) is None
    assert not creation.can_create("rendering.render_stack")
    with pytest.raises(ValueError, match="already has a RenderStack on 'Settings'"):
        creation.create("rendering.render_stack", record_undo=False)
    assert len(scene.get_all_objects()) == 2
    assert get_python_attachment_blockers(other, RenderStack)
    assert other.add_component(RenderStack) is None
    assert other.add_py_component(RenderStack()) is None
    assert not other.get_py_components()
    version = scene.structure_version
    with pytest.raises(PythonComponentRestoreError, match="already has a RenderStack"):
        clone_game_object_transactionally(scene, owner)
    assert scene.structure_version == version

    assert owner.remove_py_component(stack)
    assert creation.can_create("rendering.render_stack")
    replacement = other.add_component(RenderStack)
    assert replacement is not None and RenderStack.instance(scene) is replacement


def test_duplicate_stack_fails_before_scene_replacement(scene):
    owner = scene.create_game_object("Settings")
    stack = owner.add_component(RenderStack)
    scene.create_game_object("Other")
    candidate = scene.serialize_document()
    original = candidate["objects"][0]["components"][0]
    candidate["objects"][1]["components"].append(
        dict(original, enabled=False, component_id=original["component_id"] + 100000)
    )
    transaction = SceneDocumentTransaction(scene, document=candidate)
    assert not transaction.run_to_completion(raise_on_failure=False)
    assert "Only one RenderStack" in transaction.error
    assert "objects[0].components[0]" in transaction.error
    assert "objects[1].components[0]" in transaction.error
    assert scene.find("Settings") is owner
    assert RenderStack.instance(scene) is stack

    # A valid reload replaces the retained graph even when IDs are reused.
    assert SceneDocumentTransaction(scene, document=scene.serialize_document()).run_to_completion()
    RenderStack.refresh_active_instance(scene)
    restored = scene.find("Settings").get_component(RenderStack)
    assert restored is not None and restored is not stack
    assert RenderStack.instance(scene) is restored
