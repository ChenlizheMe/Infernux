"""Editor Scene APIs must finish authoring work while native owners are live."""

import pytest

from infernux.engine.interaction import DocumentRegistry
from infernux.lib import SceneManager as NativeSceneManager
from infernux.lib import _Infernux
from infernux.scene import SceneManager
from tests.python.test_play_enter_recovery import authoring_project, complete_transition


@pytest.mark.parametrize("playing,active,registered", [(False, False, False), (False, True, True), (True, True, True)])
def test_public_unload_retires_editor_document_before_native_scene(
    authoring_project,
    monkeypatch,
    registered,
    active,
    playing,
):
    state = authoring_project
    scene = state.scene
    monkeypatch.setattr(SceneManager._load_state(), "_runtime_scene_service", None)
    files = state.files
    native = NativeSceneManager.instance()
    remaining_world = scene.world_id
    expected_active = native.get_scene_at(0) if active else scene
    departing = native.create_scene("PublicUnloadTarget")
    retiring_world = departing.world_id
    departing.create_game_object("Retiring object")
    if registered:
        document_id = files.register_loaded_scene(departing, "", dirty=True)
        locator = DocumentRegistry.instance().locate(document_id)
        retired = []
        monkeypatch.setattr(files, "_retire_scene_history", lambda owners: retired.extend(owners))
    if active:
        SceneManager.set_active_scene(departing)
    if playing:
        from infernux.engine.undo import UndoManager

        undo = UndoManager.instance()
        epochs = undo.capture_document_scene_epochs(document_id)
        assert epochs
        assert state.manager.enter_play_mode()
        complete_transition(state)
        assert state.manager.is_playing
        with _Infernux._RuntimeWorldScope(native._runtime_world_ids[0]):
            runtime_departing = native.get_scene("PublicUnloadTarget")
            assert runtime_departing is not None and runtime_departing is not departing
            runtime_world = runtime_departing.world_id
            runtime_remaining = native.get_scene(scene.name)
            runtime_expected_active = native.get_scene_at(0)
            retired.clear()
            SceneManager.unload_scene(runtime_departing)
            assert native.get_scene_by_world_id(runtime_world) is None
            assert native.get_scene_by_world_id(runtime_remaining.world_id) is runtime_remaining
            assert native.get_active_scene() is runtime_expected_active
        assert retired == []
        assert undo.capture_document_scene_epochs(document_id) == epochs
        assert DocumentRegistry.instance().get(document_id) is not None
        assert files.scene_for_document(document_id) is departing
        assert state.manager.exit_play_mode()
        complete_transition(state)
        assert state.manager.is_edit_mode
        assert native.get_scene_by_world_id(retiring_world) is departing
        assert native.get_scene_by_world_id(remaining_world) is scene
        assert native.get_active_scene() is departing
        assert undo.capture_document_scene_epochs(document_id) == epochs
        assert retired == []
        return

    if registered:
        retired.clear()
    SceneManager.unload_scene(departing)

    assert native.get_scene_by_world_id(retiring_world) is None
    assert native.get_scene_by_world_id(remaining_world) is scene
    assert native.get_active_scene() is expected_active
    assert retiring_world not in files._loaded_scene_documents
    if registered:
        assert retired == [locator.stable_id]
        assert DocumentRegistry.instance().get(document_id) is None
