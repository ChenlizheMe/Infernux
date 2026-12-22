from __future__ import annotations

import json
from pathlib import Path
import time
from types import SimpleNamespace

import pytest

from infernux.engine.scene_manager import SceneFileManager, _LoadedSceneDocument
from tests.python.test_play_enter_recovery import authoring_project, complete_transition


class _SceneAssetDatabase:
    def __init__(self, guid: str, current_path: str, *accepted_paths: str):
        self.guid = guid
        self.current_path = current_path
        self.accepted_paths = {str(path) for path in accepted_paths}
        self.accepted_paths.add(current_path)

    def get_guid_from_path(self, path):
        return self.guid if str(path) in self.accepted_paths else ""

    def get_path_from_guid(self, guid):
        return self.current_path if str(guid) == self.guid else ""


def test_single_replace_retires_discarded_session_document_views(tmp_path):
    from infernux.engine.interaction import DocumentRegistry

    class Database:
        def __init__(self):
            self.paths_by_guid = {}
            self.guids_by_path = {}

        def register(self, path, guid):
            self.paths_by_guid[str(guid)] = str(path)
            self.guids_by_path[str(path)] = str(guid)

        def get_guid_from_path(self, path):
            return self.guids_by_path.get(str(path), "")

        def get_path_from_guid(self, guid):
            return self.paths_by_guid.get(str(guid), "")

    previous_registry = DocumentRegistry._instance
    previous_manager = SceneFileManager._instance
    try:
        registry = DocumentRegistry()
        manager = SceneFileManager()
        database = Database()
        initial_path = str(tmp_path / "Initial.scene")
        replacement_path = str(tmp_path / "Replacement.scene")
        database.register(initial_path, "initial-scene-guid")
        database.register(replacement_path, "replacement-scene-guid")
        manager.set_asset_database(database)

        initial = manager._replace_scene_document(
            kind="scene",
            resource_path=initial_path,
            title="Untitled Scene",
            dirty=True,
        )
        for view_id in ("scene_view", "game_view", "ui_editor"):
            registry.attach_view(initial.document_id, view_id)

        replacement = manager._replace_scene_document(
            kind="scene",
            resource_path=replacement_path,
            title="Replacement",
            dirty=False,
        )

        assert registry.get(initial.document_id) is None
        assert all(
            registry.document_for_view(view_id) is replacement for view_id in ("scene_view", "game_view", "ui_editor")
        )
        assert registry.dirty_documents() == ()
    finally:
        SceneFileManager._instance = previous_manager
        DocumentRegistry._instance = previous_registry


def test_additive_path_entry_resolves_guid_before_residency_dedup(tmp_path, monkeypatch):
    assets = tmp_path / "Project" / "Assets"
    assets.mkdir(parents=True)
    old_path = assets / "Old.scene"
    current_path = assets / "Moved.scene"
    current_path.write_text("{}", encoding="utf-8")

    manager = SceneFileManager()
    manager.set_asset_database(
        _SceneAssetDatabase(
            "scene-guid",
            str(current_path.resolve()),
            str(old_path.resolve()),
        )
    )
    resident = SimpleNamespace(world_id=71)
    manager._loaded_scene_documents[71] = _LoadedSceneDocument(
        scene=resident,
        asset_guid="scene-guid",
        resource_path=str(current_path.resolve()),
        document_id="scene-document",
    )
    activated = []
    monkeypatch.setattr(manager, "_is_play_mode", lambda: False)
    monkeypatch.setattr(manager, "_is_under_assets", lambda _path: True)
    monkeypatch.setattr(
        manager,
        "activate_loaded_scene",
        lambda scene: activated.append(scene) or True,
    )

    assert manager.open_scene_additive(str(old_path)) is True
    assert activated == [resident]
    assert manager._deferred_additive_guid is None


def test_scene_move_updates_io_path_without_changing_residency_identity(tmp_path):
    destination = str((tmp_path / "Moved.scene").resolve())
    manager = SceneFileManager()
    resident = SimpleNamespace(world_id=73)
    manager._loaded_scene_documents[73] = _LoadedSceneDocument(
        scene=resident,
        asset_guid="scene-guid",
        resource_path=str((tmp_path / "Old.scene").resolve()),
        document_id="scene-document",
    )

    manager.resource_moved(
        document_id="scene-document",
        source_path=str(tmp_path / "Old.scene"),
        destination_path=destination,
        guid="scene-guid",
    )

    binding = manager._loaded_scene_documents[73]
    assert binding.asset_guid == "scene-guid"
    assert binding.resource_path == destination


def test_additive_open_queues_without_archiving_scene_navigation(tmp_path, monkeypatch):
    path = tmp_path / "Additive.scene"
    path.write_text("{}", encoding="utf-8")
    manager = SceneFileManager()
    manager.set_asset_database(_SceneAssetDatabase("additive-guid", str(path.resolve())))
    monkeypatch.setattr(manager, "_can_replace_scene", lambda: True)
    monkeypatch.setattr(manager, "_is_play_mode", lambda: False)
    monkeypatch.setattr(manager, "_is_under_assets", lambda _: True)
    monkeypatch.setattr(manager, "_resolve_scene_asset_draft", lambda *_: True)
    monkeypatch.setattr(manager, "_set_scene_load_state", lambda **_: None)

    def forbidden_archive(*_args, **_kwargs):
        raise AssertionError("Additive opening must not archive or record scene navigation")

    monkeypatch.setattr(manager, "_stage_scene_navigation", forbidden_archive, raising=False)
    monkeypatch.setattr(manager, "_archive_active_scene", forbidden_archive, raising=False)
    assert manager.open_scene_additive(str(path))
    assert manager._deferred_additive_guid == "additive-guid"


@pytest.mark.parametrize("native_active_moved_early", [False, True])
def test_unload_rebinds_active_document_without_placeholder(
    scene, tmp_path, monkeypatch, native_active_moved_early
):
    from infernux.engine.interaction import DocumentRegistry
    from infernux.lib import SceneManager

    native = SceneManager.instance()
    primary_path = tmp_path / "Primary.scene"
    additive_path = tmp_path / "Additive.scene"
    primary_path.write_text("{}", encoding="utf-8")
    additive_path.write_text("{}", encoding="utf-8")
    database = _SceneAssetDatabase("primary-guid", str(primary_path.resolve()))
    original_lookup = database.get_guid_from_path
    original_resolve = database.get_path_from_guid
    database.get_guid_from_path = lambda path: (
        "additive-guid" if str(path) == str(additive_path.resolve()) else original_lookup(path)
    )
    database.get_path_from_guid = lambda guid: (
        str(additive_path.resolve()) if guid == "additive-guid" else original_resolve(guid)
    )
    manager = SceneFileManager()
    manager.set_asset_database(database)
    monkeypatch.setattr(manager, "_is_play_mode", lambda: False)
    primary_id = manager._replace_scene_document(
        kind="scene", resource_path=str(primary_path), title="Primary", dirty=False
    ).document_id
    additive = native.create_scene("Additive")
    additive_world_id = additive.world_id
    additive_id = manager.register_loaded_scene(additive, str(additive_path))
    assert manager.activate_loaded_scene(additive)
    registry = DocumentRegistry.instance()
    registry.attach_view(additive_id, "scene_view")
    observed = []

    def on_scene_changed():
        registry.detach_view("scene_view")
        registry.attach_view(manager.document_id, "scene_view")
        observed.append(registry.require(manager.document_id).document_id)

    manager.set_on_scene_changed(on_scene_changed)
    worlds_before = {native.get_scene_at(i).world_id for i in range(native.scene_count)}
    if native_active_moved_early:
        native.set_active_scene(scene)

    assert manager.request_unload_scene_guid("additive-guid")
    manager.poll_deferred_load()

    assert native.get_active_scene().world_id == scene.world_id
    assert manager.document_id == primary_id
    assert observed[-1] == primary_id
    assert additive_world_id not in {native.get_scene_at(i).world_id for i in range(native.scene_count)}
    assert {native.get_scene_at(i).world_id for i in range(native.scene_count)} == (worlds_before - {additive_world_id})
    assert registry.get(additive_id) is None


def test_play_stop_restores_additive_scene_and_editor_document(authoring_project, request):
    from infernux.engine.interaction import DocumentRegistry
    from infernux.engine.undo import SetPropertyCommand, UndoManager
    from infernux.lib import SceneManager, _Infernux
    from infernux.scene import LoadSceneMode, SceneManager as ScriptSceneManager

    state = authoring_project
    scene = state.scene
    native = SceneManager.instance()
    files = state.files
    database = state.manager._asset_database
    primary_id = files.document_id
    additive_path = state.path.with_name("Additive.scene")
    additive = native.create_scene("Additive")
    additive.create_game_object("Authored additive owner")
    additive_path.write_text(additive.serialize_asset(), encoding="utf-8")
    imported = database.import_asset(str(additive_path))
    assert imported, imported.error
    additive_id = files.register_loaded_scene(additive, str(additive_path))
    assert files.activate_loaded_scene(additive)
    runtime_path = state.path.with_name("Runtime.scene")
    runtime_source = native.create_scene("Runtime")
    runtime_source.create_game_object("Runtime-only owner")
    runtime_path.write_text(runtime_source.serialize_asset(), encoding="utf-8")
    native.unload_scene(runtime_source)
    imported_runtime = database.import_asset(str(runtime_path))
    assert imported_runtime, imported_runtime.error
    settings = Path(database.project_root) / "ProjectSettings" / "BuildSettings.json"
    previous_settings = settings.read_bytes() if settings.exists() else None
    request.addfinalizer(lambda: settings.write_bytes(previous_settings) if previous_settings is not None
                         else settings.unlink(missing_ok=True))
    settings.write_text(json.dumps({"scene_guids": [imported_runtime.guid]}), encoding="utf-8")

    undo = UndoManager.instance()
    owner = scene.find("AuthorEnterWitness")
    assert undo.execute(SetPropertyCommand(owner, "name", owner.name, "Edited author", "Rename authored owner"))
    registry = DocumentRegistry.instance()
    documents = {identity: registry.require(identity) for identity in (primary_id, additive_id)}
    revisions = {identity: (document.revision, document.saved_revision) for identity, document in documents.items()}
    epochs = {identity: undo.capture_document_scene_epochs(identity) for identity in documents}
    assert all(epochs.values())
    edit_journal = undo.edit_action_journal
    entries = tuple(edit_journal._entries)
    assert entries
    play = state.manager
    assert play.enter_play_mode()
    complete_transition(state)
    assert play.is_playing
    runtime_identity = int(native._runtime_world_ids[0])
    with _Infernux._RuntimeWorldScope(runtime_identity):
        runtime_additive = native.get_scene("Additive")
        assert runtime_additive is not None and runtime_additive is not additive
        runtime_world_id = int(runtime_additive.world_id)
        assert ScriptSceneManager.load_scene(str(runtime_path), mode=LoadSceneMode.ADDITIVE)
    deadline = time.monotonic() + 15
    while True:
        state.host.tick(0.0)
        with _Infernux._RuntimeWorldScope(runtime_identity):
            if not ScriptSceneManager.is_scene_load_pending():
                runtime = native.get_scene("Runtime")
                assert runtime is not None and runtime.find("Runtime-only owner") is not None
                loaded_runtime_world = int(runtime.world_id)
                ScriptSceneManager.unload_scene(runtime)
                assert native.get_scene_by_world_id(loaded_runtime_world) is None
                break
        assert time.monotonic() < deadline, "Runtime additive load did not complete"
        time.sleep(0.001)
    assert {identity: undo.capture_document_scene_epochs(identity) for identity in documents} == epochs
    assert tuple(edit_journal._entries) == entries
    assert play.exit_play_mode()
    complete_transition(state)
    assert play.is_edit_mode
    assert not native._runtime_world_ids
    assert native.get_scene_by_world_id(scene.world_id) is scene
    assert scene.find("Edited author") is owner

    restored = files.scene_for_document(additive_id)
    assert restored is additive
    # The runtime Scene is destroyed by restoration.  Retain its scalar ID
    # before the transition rather than dereferencing a retired pybind wrapper.
    assert restored.world_id != runtime_world_id
    assert files.document_id == additive_id
    assert native.get_active_scene().world_id == restored.world_id
    assert files.scene_for_document(primary_id).world_id == scene.world_id
    assert registry.require(additive_id).key.identity == imported.guid
    assert files._binding_for_document(additive_id).asset_guid == imported.guid
    assert {identity: undo.capture_document_scene_epochs(identity) for identity in documents} == epochs
    assert {identity: (document.revision, document.saved_revision) for identity, document in documents.items()} == revisions
    assert undo.edit_action_journal is edit_journal
    assert tuple(edit_journal._entries) == entries
    assert undo.undo_description == "Rename authored owner"
    undo.undo()
    assert owner.name == "AuthorEnterWitness"
    undo.redo()
    assert owner.name == "Edited author"
