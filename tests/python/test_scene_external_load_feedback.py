from __future__ import annotations

import json
import time
from pathlib import Path
from uuid import uuid4
from types import SimpleNamespace

import pytest

from infernux.engine.interaction import (
    DocumentKey,
    DocumentKind,
    DocumentRegistry,
    DocumentState,
    ExternalDocumentConflictService,
)
from infernux.engine.scene_manager import SceneFileManager
from infernux.engine.scene_authoring import encode_scene_document
from infernux.host import EditorAutomationHost, OperationError


def test_scene_completion_failure_retains_authored_world_and_dirty_documents(engine, scene, tmp_path, monkeypatch):
    from infernux.lib import SceneManager
    from infernux.engine.project_context import using_project_root

    database = engine.get_asset_database()
    root = Path(database.assets_root) / tmp_path.name
    root.mkdir(parents=True)
    source = root / "Candidate.scene"
    owner = scene.create_game_object("Unsaved local owner")
    original = scene.serialize_document()
    disk = encode_scene_document(original)
    disk["objects"][0]["name"] = "New disk owner"
    source.write_text(json.dumps(disk), encoding="utf-8")
    before_source = source.read_bytes()
    imported = database.import_asset(str(source))
    assert imported, imported.error
    monkeypatch.setattr(SceneFileManager, "_instance", None)
    manager = SceneFileManager()
    manager.set_engine(engine)
    manager.set_asset_database(database)
    monkeypatch.setattr(manager, "_remember_last_scene", lambda _path: pytest.fail("failed completion persisted navigation"))
    monkeypatch.setattr(manager, "_restore_camera_state", lambda _path: None)
    documents = DocumentRegistry.instance()
    document = documents.require(manager.document_id)
    documents.mark_changed(document.document_id)
    revision = document.revision
    previous_path = manager.current_scene_path
    extra = SceneManager.instance().create_scene("Unsaved additive world")
    extra.create_game_object("Additive local owner")
    manager.register_loaded_scene(extra, "", dirty=True)
    SceneManager.instance().set_active_scene(scene)
    count_before = SceneManager.instance().scene_count

    def invalid_prefab(_scene):
        raise ValueError("prefab dependency failed during scene completion")

    monkeypatch.setattr(manager, "sync_all_prefab_instances", invalid_prefab)
    try:
        with using_project_root(database.project_root):
            assert not manager._do_open_scene(str(source))
        assert manager.last_scene_load["status"] == "failed"
        assert "prefab dependency failed" in manager.last_scene_load["error"]
        assert manager.document_id == document.document_id
        assert manager.current_scene_path == previous_path
        assert documents.require(document.document_id).revision == revision
        assert document.is_dirty
        assert scene.serialize_document() == original
        assert scene.find("Unsaved local owner") is owner
        assert extra.find("Additive local owner") is not None
        assert SceneManager.instance().scene_count == count_before
        assert source.read_bytes() == before_source
        # Fixing the dependency and reimporting the same source can complete the open.
        monkeypatch.setattr(manager, "sync_all_prefab_instances", lambda _scene: None)
        monkeypatch.setattr(manager, "_remember_last_scene", lambda _path: None)
        assert database.reimport_asset(str(source))
        with using_project_root(database.project_root):
            assert manager._do_open_scene(str(source))
        assert manager.last_scene_load["status"] == "loaded"
        assert scene.find("New disk owner") is not None
        assert source.read_bytes() == before_source
    finally:
        database.delete_asset(str(source))
        source.unlink(missing_ok=True)
        root.rmdir()


def test_clean_external_scene_reloads_automatically_and_dirty_scene_keeps_draft(engine, scene, tmp_path, monkeypatch):
    from pathlib import Path
    from infernux.engine.project_context import using_project_root

    database = engine.get_asset_database()
    root = Path(database.assets_root) / tmp_path.name
    root.mkdir(parents=True)
    source = root / "External.scene"
    scene.create_game_object("Initial disk owner")
    disk = encode_scene_document(scene.serialize_document())
    source.write_text(json.dumps(disk), encoding="utf-8")
    imported = database.import_asset(str(source))
    assert imported, imported.error
    monkeypatch.setattr(SceneFileManager, "_instance", None)
    manager = SceneFileManager()
    manager.set_engine(engine)
    manager.set_asset_database(database)
    monkeypatch.setattr(manager, "_remember_last_scene", lambda _path: None)
    monkeypatch.setattr(manager, "_restore_camera_state", lambda _path: None)
    registry = DocumentRegistry.instance()
    try:
        with using_project_root(database.project_root):
            assert manager._do_open_scene(str(source))
            document = registry.require(manager.document_id)
            assert not document.is_dirty
            disk["objects"][0]["name"] = "Automatically reloaded owner"
            source.write_text(json.dumps(disk), encoding="utf-8")
            assert registry.preflight_external_resource_change(str(source), guid=imported.guid)
            assert database.reimport_asset(str(source))
            registry.publish_external_resource_change(str(source), guid=imported.guid)
            assert scene.find("Automatically reloaded owner") is not None
            assert document.state is DocumentState.READY and not document.is_dirty
            conflicts = ExternalDocumentConflictService(registry)
            conflicts.poll()
            assert conflicts.active is None
            scene.create_game_object("Unsaved local edit")
            registry.mark_changed(document.document_id)
            before = scene.serialize_document()
            disk["objects"][0]["name"] = "Conflicting disk owner"
            source.write_text(json.dumps(disk), encoding="utf-8")
            assert registry.preflight_external_resource_change(str(source), guid=imported.guid) is False
            assert document.state is DocumentState.CONFLICT and document.is_dirty
            conflicts.poll()
            assert conflicts.active.document_id == document.document_id
            assert scene.serialize_document() == before
            assert scene.find("Unsaved local edit") is not None
    finally:
        database.delete_asset(str(source))
        source.unlink(missing_ok=True)
        root.rmdir()


@pytest.mark.parametrize("entry,field", [("startup", "__type_name__"), ("conflict", "__component_id__")])
def test_scene_entry_points_reject_invalid_disk_fields_and_publish_reason(
    engine,
    scene,
    tmp_path,
    monkeypatch,
    request,
    field,
    entry,
):
    import infernux.engine.scene_manager as scene_files

    owner = scene.create_game_object("KeepLocalTank")
    original = scene.serialize_document()
    invalid = encode_scene_document(original)
    record = {
        "component_id": uuid4().hex,
        "type_id": "python:script-guid:type-guid:TankBattle:TankBattle",
        "enabled": True,
        "execution_order": 0,
        "data": {field: "invalid-runtime-metadata"},
    }
    invalid["objects"][0]["components"].append(record)
    path = tmp_path / "TankBattle.scene"
    path.write_text(json.dumps(encode_scene_document(original)), encoding="utf-8")
    database = engine.get_asset_database()
    imported = database.import_asset(str(path))
    assert imported, imported.error
    request.addfinalizer(lambda: database.delete_asset(str(path)))
    # The load entry point receives an existing asset edited outside the editor.
    # Import itself now validates the schema and rejects an initially bad file.
    path.write_text(json.dumps(invalid), encoding="utf-8")

    monkeypatch.setattr(SceneFileManager, "_instance", None)
    manager = SceneFileManager()
    manager.set_asset_database(database)
    monkeypatch.setattr(manager, "_is_under_assets", lambda _path: True)
    monkeypatch.setattr(manager, "_is_play_mode", lambda: False)
    monkeypatch.setattr(manager, "_remember_last_scene", lambda _path: None)
    monkeypatch.setattr(manager, "_restore_camera_state", lambda _path: None)
    monkeypatch.setattr(manager, "_prepare_native_scene_swap", lambda: None)
    registry = DocumentRegistry.instance()
    document = registry.require(manager.document_id)

    if entry == "startup":
        monkeypatch.setattr(
            scene_files,
            "_load_editor_settings",
            lambda: {
                scene_files.LAST_OPENED_SCENE_GUID_KEY: imported.guid,
            },
        )
        defaults = []
        monkeypatch.setattr(manager, "_do_new_scene", lambda: defaults.append(True))
        manager.load_last_scene_or_default()
        assert defaults == []
    elif entry == "deferred":
        assert manager.open_scene(str(path))
        assert manager.last_scene_load["status"] == "pending"
        deadline = time.monotonic() + 5.0
        while manager.is_loading and time.monotonic() < deadline:
            manager.poll_deferred_load()
            time.sleep(0.001)
        assert not manager.is_loading
    else:
        manager._current_scene_path = str(path.resolve())
        registry.rekey(
            document.document_id,
            DocumentKey.asset(DocumentKind.SCENE, imported.guid),
            resource_path=str(path.resolve()),
        )
        registry.update_metadata(document.document_id, resource_path=str(path.resolve()))
        registry.mark_changed(document.document_id)
        registry.mark_conflict(document.document_id)
        conflicts = ExternalDocumentConflictService(registry)
        conflicts.poll()
        result = conflicts.reload(conflicts.active.conflict_id)
        assert not result.accepted
        assert field in result.message
        assert field in conflicts.error
        assert document.state is DocumentState.CONFLICT
        assert conflicts.keep_local(conflicts.active.conflict_id).accepted
        assert document.is_dirty

    assert manager.last_scene_load["status"] == "failed"
    assert manager.last_scene_load["path"] == str(path.resolve())
    assert field in manager.last_scene_load["error"]
    assert scene.serialize_document() == original
    assert scene.find("KeepLocalTank") is owner
    info = EditorAutomationHost().project_info(str(tmp_path))
    assert info["active_scene"]["last_load"] == manager.last_scene_load
    assert info["active_scene"]["loading"] is False


def test_save_conflict_reports_document_state_to_automation(monkeypatch):
    monkeypatch.setattr(SceneFileManager, "_instance", None)
    manager = SceneFileManager()
    registry = DocumentRegistry.instance()
    registry.mark_conflict(manager.document_id)

    with pytest.raises(OperationError) as caught:
        EditorAutomationHost().save_scene()

    assert caught.value.code == "scene.save_rejected"
    assert "outside the Editor" in str(caught.value)
    assert caught.value.details["document_state"] == "conflict"
    assert registry.active_save_ticket(manager.document_id) is None


@pytest.fixture
def persisted_scene(scene, engine, tmp_path, monkeypatch, request):
    from infernux.core.assets import AssetManager

    owner = scene.create_game_object("LocalTank")
    database = engine.get_asset_database()
    directory = Path(database.assets_root) / uuid4().hex if getattr(request, "param", False) else tmp_path
    directory.mkdir(exist_ok=True)
    path = directory / "TankBattle.scene"
    path.write_text(json.dumps(encode_scene_document(scene.serialize_document())), encoding="utf-8")
    monkeypatch.setattr(SceneFileManager, "_instance", None)
    manager = SceneFileManager()
    monkeypatch.setattr(AssetManager, "_asset_database", database)
    assert database.import_asset(str(path)).succeeded
    manager.set_asset_database(database)
    manager.unregister_loaded_scene(scene)
    manager.register_loaded_scene(scene, str(path))
    assert manager.activate_loaded_scene(scene)
    assert manager._binding_for_document(manager.document_id).resource_path == str(path.resolve())
    monkeypatch.setattr(manager, "_is_under_assets", lambda _path: True)
    monkeypatch.setattr(manager, "_is_play_mode", lambda: False)
    monkeypatch.setattr(manager, "_save_camera_state", lambda _path: None)
    monkeypatch.setattr(manager, "_restore_camera_state", lambda _path: None)
    monkeypatch.setattr(manager, "_remember_last_scene", lambda _path: None)
    monkeypatch.setattr(manager, "_prepare_native_scene_swap", lambda: None)
    monkeypatch.setattr(manager, "sync_all_prefab_instances", lambda _scene: None)
    registry = DocumentRegistry.instance()
    yield manager, registry, path, owner
    if directory != tmp_path:
        for source in directory.glob("*.scene"):
            if database.get_guid_from_path(str(source)):
                database.delete_asset(str(source))
            source.unlink()
            source.with_name(source.name + ".meta").unlink(missing_ok=True)
        directory.rmdir()


@pytest.mark.parametrize("persisted_scene", [True], indirect=True)
@pytest.mark.parametrize("when", ["automation", "queued-ui", "during-serialization"])
def test_scene_save_serializes_after_native_catalog_refresh(persisted_scene, engine, monkeypatch, when):
    from infernux.engine.interaction import DocumentActionStatus
    from infernux.engine.resources_manager import ResourcesManager

    manager, registry, path, owner = persisted_scene
    database = engine.get_asset_database()
    document_id = manager.document_id
    original = path.read_bytes()
    unrelated = path.with_name("Unrelated.scene")
    unrelated.write_bytes(original)
    guid = database.get_guid_from_path(str(path))
    resources = ResourcesManager(database.project_root, engine)
    receipt = None
    deadline = time.monotonic() + 10

    def start_refresh():
        nonlocal receipt
        receipt = resources.request_catalog_refresh()
        while unrelated.as_posix() not in database.last_refresh_imported_paths:
            assert time.monotonic() < deadline
            assert not database.try_commit_refresh()
            time.sleep(0.001)
        with pytest.raises(RuntimeError, match="refresh commit is pending"):
            database.reimport_asset(str(path))

    try:
        if when == "during-serialization":
            scene_type = type(manager._binding_for_document(document_id).scene)
            serialize = scene_type.serialize_asset

            def serialize_during_refresh(scene):
                payload = serialize(scene)
                start_refresh()
                return payload

            monkeypatch.setattr(scene_type, "serialize_asset", serialize_during_refresh)
        else:
            start_refresh()
        owner.name = "Edited while refresh was committing"
        registry.mark_changed(document_id)
        if when == "queued-ui":
            assert registry.defer_save(document_id).status is DocumentActionStatus.PENDING
            assert registry.process_deferred_saves() == ()
            assert path.read_bytes() == original
            owner.name = "Latest edit while the save waited"
            registry.mark_changed(document_id)
            while not receipt.done():
                assert time.monotonic() < deadline
                resources.process_pending_reloads()
                time.sleep(0.001)
            result, = registry.process_deferred_saves()
            assert result.status is DocumentActionStatus.APPLIED, result.message
        else:
            assert EditorAutomationHost().save_scene() == str(path.resolve())
        assert receipt.done()
        receipt.result(timeout=0)
        assert database.get_guid_from_path(str(path)) == guid
        assert json.loads(path.read_bytes())["objects"][0]["name"] == owner.name
        assert not registry.require(document_id).is_dirty
        assert registry.active_save_ticket(document_id) is None
    finally:
        resources.cleanup()


@pytest.mark.parametrize("external_edit", [False, True], ids=["retry-self-write", "preserve-external-edit"])
def test_scene_save_after_durable_write_and_publication_failure(persisted_scene, monkeypatch, external_edit):
    from infernux.core.assets import AssetManager
    from infernux.core.document_store import capture_document_file_state
    from infernux.engine.interaction import DocumentActionStatus

    manager, registry, path, owner = persisted_scene
    document = registry.require(manager.document_id)
    owner.name = "First Attempt"
    registry.mark_changed(document.document_id)

    def fail(*args, **kwargs):
        raise RuntimeError("injected catalog publication failure")

    with monkeypatch.context() as patch:
        patch.setattr(AssetManager, "reimport_asset", fail)
        failed = registry.request_save(document.document_id)
    assert failed.status is DocumentActionStatus.FAILED
    assert document.is_dirty and document.state is DocumentState.READY
    assert document.durable_file_state.content_hash == capture_document_file_state(str(path)).content_hash
    written = json.loads(path.read_bytes())
    assert written["objects"][0]["name"] == "First Attempt"

    if external_edit:
        written["objects"][0]["name"] = "External edit"
        path.write_text(json.dumps(written), encoding="utf-8")
    owner.name = "Second Attempt"
    registry.mark_changed(document.document_id)
    result = registry.request_save(document.document_id)
    if external_edit:
        assert result.status is DocumentActionStatus.FAILED
        assert document.state is DocumentState.CONFLICT
        assert document.is_dirty
        assert json.loads(path.read_bytes()) == written
    else:
        assert result.status is DocumentActionStatus.APPLIED, result.message
        assert not document.is_dirty
        assert json.loads(path.read_bytes())["objects"][0]["name"] == "Second Attempt"


def test_automation_save_persists_untracked_script_edit(persisted_scene):
    manager, registry, path, owner = persisted_scene
    owner.name = "Changed by script"
    assert not registry.require(manager.document_id).is_dirty

    assert EditorAutomationHost().save_scene() == str(path.resolve())
    assert json.loads(path.read_text(encoding="utf-8"))["objects"][0]["name"] == owner.name
    assert not registry.require(manager.document_id).is_dirty


@pytest.mark.parametrize("replace", [False, True], ids=["timestamp", "same-bytes-replace"])
def test_scene_save_after_unchanged_file_activity(persisted_scene, replace):
    import os

    from infernux.engine.interaction import DocumentActionStatus

    manager, registry, path, owner = persisted_scene
    if replace:
        replacement = path.with_suffix(".tmp")
        replacement.write_bytes(path.read_bytes())
        replacement.replace(path)
    else:
        previous = path.stat()
        os.utime(path, ns=(previous.st_atime_ns, previous.st_mtime_ns - 2_000_000_000))

    owner.name = "Saved after unchanged file activity"
    registry.mark_changed(manager.document_id)
    assert registry.durable_resource_content_changed(str(path)) is False
    assert registry.defer_save(manager.document_id).status is DocumentActionStatus.PENDING
    result, = registry.process_deferred_saves()
    assert result.status is DocumentActionStatus.APPLIED, result.message
    assert json.loads(path.read_bytes())["objects"][0]["name"] == owner.name
    assert not registry.require(manager.document_id).is_dirty


def test_scene_save_preserves_external_edit_during_unchanged_file_retry(persisted_scene, monkeypatch):
    from infernux.core import document_store
    from infernux.engine.interaction import DocumentActionStatus

    manager, registry, path, owner = persisted_scene
    original = path.read_bytes()
    replacement = path.with_suffix(".tmp")
    replacement.write_bytes(original)
    replacement.replace(path)
    external = json.loads(original)
    external["objects"][0]["name"] = "External edit during retry"
    capture = document_store.capture_document_file_state

    def capture_then_edit(target):
        observed = capture(target)
        monkeypatch.setattr(document_store, "capture_document_file_state", capture)
        path.write_text(json.dumps(external), encoding="utf-8")
        return observed

    monkeypatch.setattr(document_store, "capture_document_file_state", capture_then_edit)
    owner.name = "Local unsaved edit"
    registry.mark_changed(manager.document_id)
    result = registry.request_save(manager.document_id)
    assert result.status is DocumentActionStatus.FAILED
    assert registry.require(manager.document_id).state is DocumentState.CONFLICT
    assert registry.require(manager.document_id).is_dirty
    assert json.loads(path.read_bytes()) == external


def test_clean_scene_watcher_recovers_invalid_guid_without_confirmation(persisted_scene, scene, engine, monkeypatch):
    from infernux.core import asset_load_reporting
    from infernux.engine.resources_manager import ResourceChangeHandler
    from infernux.engine.ui.asset_load_errors import AssetLoadErrors

    manager, registry, path, owner = persisted_scene
    document = registry.require(manager.document_id)
    database = engine.get_asset_database()
    monkeypatch.setattr(AssetLoadErrors, "_instance", None)
    monkeypatch.setattr(asset_load_reporting, "_presenter", None)
    errors = AssetLoadErrors(database, None)
    conflicts = ExternalDocumentConflictService(registry)
    handler = ResourceChangeHandler(engine, project_path=str(path.parent))
    event = SimpleNamespace(is_directory=False, src_path=str(path))
    baseline = scene.serialize_asset_document()
    bad = json.loads(json.dumps(baseline))
    bad["objects"][0]["transform"]["component_id"] = 7
    path.write_text(json.dumps(bad), encoding="utf-8")
    handler.on_modified(event)
    handler.process_pending_reloads(force=True)
    errors.poll()

    assert scene.find("LocalTank") is owner
    assert not document.is_dirty
    assert "objects[0].transform.component_id" in errors.error(str(path))
    conflicts.poll()
    assert conflicts.active is None

    baseline["objects"][0]["name"] = "Repaired externally"
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(baseline), encoding="utf-8")
    staging.replace(path)
    handler.on_moved(SimpleNamespace(is_directory=False, src_path=str(staging), dest_path=str(path)))
    handler.process_pending_reloads(force=True)
    manager.poll_pending_writes()
    errors.poll()

    assert manager.document_id == document.document_id
    assert scene.find("Repaired externally") is not None
    assert document.state is DocumentState.READY and not document.is_dirty
    assert not errors.error(str(path))


def test_inspector_browses_scene_metadata_then_preserves_the_scene_on_save(
    persisted_scene, scene, engine, monkeypatch, request,
):
    from infernux.core import document_store
    from infernux.engine import scene_authoring
    from infernux.engine.interaction import documents
    from infernux.engine.ui.scene_asset_inspector import _read_backend, inspect_scene_asset, load_scene_asset, set_scene_backend
    from infernux.engine.undo import UndoManager

    manager, registry, active_path, owner = persisted_scene
    path = active_path.with_name("InspectAndEdit.scene")
    authored = scene.serialize_asset_document()
    authored.pop("physics_backend", None)
    path.write_text(json.dumps(authored), encoding="utf-8-sig")
    database = engine.get_asset_database()
    assert database.import_asset(str(path)).succeeded
    request.addfinalizer(lambda: database.delete_asset(str(path)))
    with monkeypatch.context() as patch:
        patch.setattr(document_store, "read_document_text_snapshot", lambda _: pytest.fail("read scene while browsing"))
        key, _ = inspect_scene_asset(str(path))
        assert database.get_meta_by_guid(key.identity).get_string("scene_physics_backend") == "cpu"
        assert registry.get_by_key(key) is None
    with monkeypatch.context() as patch:
        patch.setattr(scene_authoring, "decode_scene_document", lambda _: pytest.fail("decoded published scene"))
        patch.setattr(documents, "_capture_durable_file_state", lambda _: pytest.fail("read the scene twice"))
        document_id, _ = load_scene_asset(str(path))
    document = registry.require(document_id)
    assert manager.scene_for_document(document_id) is None and _read_backend(document) == "cpu"
    monkeypatch.setattr(UndoManager, "_instance", None)
    history = UndoManager()
    assert set_scene_backend(document_id, "gpu")
    history.undo()
    assert _read_backend(document) == "cpu"
    history.redo()
    assert _read_backend(document) == "gpu"
    assert registry.request_save(document_id).accepted
    document_store.DocumentStore.flush(str(path))
    document.controller.poll_pending_writes()
    assert not document.is_dirty and not registry.is_save_pending(document_id)
    assert json.loads(path.read_text(encoding="utf-8")) == {**authored, "physics_backend": "gpu"}
    assert database.get_meta_by_guid(key.identity).get_string("scene_physics_backend") == "gpu"
    sidecar = json.loads(Path(str(path) + ".meta").read_text(encoding="utf-8-sig"))
    assert sidecar["metadata"]["scene_physics_backend"]["value"] == "gpu"
    path.write_text(json.dumps({**authored, "physics_backend": "cpu"}), encoding="utf-8")
    assert database.reimport_asset(str(path)).succeeded
    assert database.get_meta_by_guid(key.identity).get_string("scene_physics_backend") == "cpu"
    assert scene.find("LocalTank") is owner


def test_scene_inspector_reload_keeps_the_baseline_for_the_bytes_it_read(
    persisted_scene, scene, engine, monkeypatch, request,
):
    from infernux.core import document_store
    from infernux.engine.resources_manager import ResourceChangeHandler
    from infernux.engine.ui.scene_asset_inspector import _read_backend, load_scene_asset

    manager, registry, active_path, owner = persisted_scene
    path = active_path.with_name("InspectorOnly.scene")
    disk = scene.serialize_asset_document()
    path.write_text(json.dumps(disk), encoding="utf-8-sig")
    database = engine.get_asset_database()
    assert database.import_asset(str(path)).succeeded
    request.addfinalizer(lambda: database.delete_asset(str(path)))
    document_id, _ = load_scene_asset(str(path))
    document = registry.require(document_id)
    assert manager.scene_for_document(document_id) is None

    handler = ResourceChangeHandler(engine, project_path=str(path.parent))
    event = SimpleNamespace(is_directory=False, src_path=str(path))
    disk["physics_backend"] = "gpu"
    path.write_text(json.dumps(disk), encoding="utf-8-sig")
    read = document_store.read_document_text_snapshot

    def replace_while_loading(target):
        snapshot = read(target)
        path.write_text(json.dumps({**disk, "physics_backend": "cpu"}), encoding="utf-8-sig")
        return snapshot

    with monkeypatch.context() as patch:
        patch.setattr(document_store, "read_document_text_snapshot", replace_while_loading)
        handler.on_modified(event)
        handler.process_pending_reloads(force=True)

    assert _read_backend(document) == "gpu"
    assert registry.durable_resource_content_changed(str(path)) is True
    conflicts = ExternalDocumentConflictService(registry)
    conflicts.poll()
    assert conflicts.active is None

    handler.on_modified(event)
    handler.process_pending_reloads(force=True)
    assert _read_backend(document) == "cpu"
    assert document.state is DocumentState.READY and not document.is_dirty
    assert scene.find("LocalTank") is owner


@pytest.mark.parametrize("newer_write,dirty", [("none", False), ("before_choice", True), ("after_choice", False)])
def test_keep_local_then_scene_save_uses_only_observed_conflict_version(
    persisted_scene,
    dirty,
    newer_write,
):
    manager, registry, path, owner = persisted_scene
    document = registry.require(manager.document_id)
    if dirty:
        owner.name = "EditedLocalTank"
        registry.mark_changed(document.document_id)
    path.write_text('{"broken": "external-version"}', encoding="utf-8")
    registry.publish_external_resource_change(str(path))
    assert document.state is DocumentState.CONFLICT
    conflicts = ExternalDocumentConflictService(registry)
    conflicts.poll()
    observed = document.external_file_state
    external_revision = document.external_revision
    # Identical watcher echoes must not invalidate the presented choice.
    registry.publish_external_resource_change(str(path))
    assert document.external_revision == external_revision
    newer_bytes = '{"broken": "newer-unobserved-version"}'
    if newer_write == "before_choice":
        path.write_text(newer_bytes, encoding="utf-8")
    if dirty:
        assert conflicts.keep_local(conflicts.active.conflict_id).accepted
    else:
        assert conflicts.active is None
        assert registry.resolve_conflict_keep_local(document.document_id).accepted
    assert document.is_dirty
    assert document.durable_file_state is observed
    if newer_write == "after_choice":
        path.write_text(newer_bytes, encoding="utf-8")

    saved = manager.save_current_scene()

    assert saved is (newer_write == "none")
    assert registry.active_save_ticket(document.document_id) is None
    if newer_write == "none":
        assert document.state is DocumentState.READY
        assert not document.is_dirty
        assert json.loads(path.read_text(encoding="utf-8"))["objects"][0]["name"] == owner.name
    else:
        assert path.read_text(encoding="utf-8") == newer_bytes
        assert document.state is DocumentState.CONFLICT
        assert document.is_dirty


def _drain_scene_load(manager):
    deadline = time.monotonic() + 5.0
    while manager.is_loading and time.monotonic() < deadline:
        manager.poll_deferred_load()
        time.sleep(0.001)
    assert not manager.is_loading


def test_queued_external_reload_reports_newer_disk_revision_as_conflict(
    persisted_scene,
    scene,
    monkeypatch,
):
    import infernux.engine.deferred_task as deferred
    from infernux.engine.interaction import DocumentActionStatus
    from infernux.core.document_store import capture_document_file_state

    manager, registry, path, _owner = persisted_scene
    document = registry.require(manager.document_id)
    read_version = encode_scene_document(scene.serialize_document())
    read_version["objects"][0]["name"] = "QueuedReadVersion"
    path.write_text(json.dumps(read_version), encoding="utf-8")
    registry.mark_conflict(document.document_id)
    monkeypatch.setattr(deferred.DeferredTaskRunner, "instance", lambda: SimpleNamespace(is_busy=False))
    manager._deferred_load_path = str(path)
    result = registry.request_reload_external(document.document_id)
    assert result.status is DocumentActionStatus.PENDING
    assert manager._pending_external_reloads == {document.document_id: False}
    manager._deferred_load_path = None
    newer = json.loads(json.dumps(read_version))
    newer["objects"][0]["name"] = "QueuedLaterDiskVersion"
    newer_bytes = json.dumps(newer)
    finish = manager._finish_open_scene

    def publish_after_external_write(*args, **kwargs):
        path.write_text(newer_bytes, encoding="utf-8")
        return finish(*args, **kwargs)

    monkeypatch.setattr(manager, "_finish_open_scene", publish_after_external_write)

    assert manager.poll_pending_writes() == 1

    result = registry.take_external_reload_result(document.document_id)
    assert result.status is DocumentActionStatus.FAILED
    assert "changed again while it was loading" in result.message
    assert manager._pending_external_reloads == {document.document_id: True}
    assert document.state is DocumentState.CONFLICT
    assert scene.find("QueuedReadVersion") is not None
    assert scene.find("QueuedLaterDiskVersion") is None
    current = capture_document_file_state(str(path))
    assert document.external_file_state.content_hash == current.content_hash
    assert document.durable_file_state.content_hash != current.content_hash
    assert path.read_text(encoding="utf-8") == newer_bytes


@pytest.mark.parametrize("dirty", [False, True])
def test_successful_same_path_mcp_reload_establishes_savable_disk_baseline(
    persisted_scene,
    scene,
    dirty,
):
    manager, registry, path, _owner = persisted_scene
    document = registry.require(manager.document_id)
    if dirty:
        registry.mark_changed(document.document_id)
    changed = encode_scene_document(scene.serialize_document())
    changed["objects"][0]["name"] = "DiskTank"
    path.write_text(json.dumps(changed), encoding="utf-8")
    registry.mark_conflict(document.document_id)
    result = EditorAutomationHost().reload_scene(discard_changes=True)
    assert result["scheduled"]
    _drain_scene_load(manager)
    assert manager.last_scene_load["status"] == "loaded"
    assert document.state is DocumentState.READY
    assert not document.is_dirty
    restored = scene.find("DiskTank")
    assert restored is not None
    restored.name = "EditedReloadedTank"
    registry.mark_changed(document.document_id)

    assert manager.save_current_scene()

    assert json.loads(path.read_text(encoding="utf-8"))["objects"][0]["name"] == "EditedReloadedTank"
    assert not document.is_dirty


@pytest.mark.parametrize(
    "watcher_delivery,dirty,entry", [("before_publish", False, "new_path"), ("after_publish", True, "same_path")]
)
def test_watcher_publishes_disk_change_after_scene_read_before_open_completes(
    persisted_scene,
    scene,
    engine,
    monkeypatch,
    entry,
    dirty,
    watcher_delivery,
):
    from infernux.engine.resources_manager import ResourceChangeHandler
    from infernux.engine.scene_document_transaction import SceneDocumentTransactionState

    manager, registry, original_path, _owner = persisted_scene
    previous_document_id = manager.document_id
    path = original_path.with_name("FirstOpen.scene") if entry == "new_path" else original_path
    read_version = encode_scene_document(scene.serialize_document())
    read_version["objects"][0]["name"] = "ReadVersion"
    path.write_text(json.dumps(read_version), encoding="utf-8")
    newer = json.loads(json.dumps(read_version))
    newer["objects"][0]["name"] = "LaterDiskVersion"
    newer_bytes = json.dumps(newer)
    database = engine.get_asset_database()
    handler = ResourceChangeHandler(engine, project_path=str(path.parent))
    finish = manager._finish_open_scene
    publication_count = 0

    def publish_after_external_write(*args, **kwargs):
        nonlocal publication_count
        publication_count += 1
        if publication_count == 1 and watcher_delivery == "after_publish":
            # The native ticket already contains A. Publish B on disk before
            # the editor registers either the existing or newly opened path.
            path.write_text(newer_bytes, encoding="utf-8")
        return finish(*args, **kwargs)

    try:
        assert database.import_asset(str(path)).succeeded
        manager.set_asset_database(database)
        monkeypatch.setattr(manager, "_finish_open_scene", publish_after_external_write)
        if entry == "new_path":
            assert manager.open_scene(str(path))
        else:
            assert manager.reload_current_scene(discard_changes=True)
        if watcher_delivery == "before_publish":
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                manager.poll_deferred_load()
                transaction = manager._scene_transaction
                if transaction is not None and transaction.state is SceneDocumentTransactionState.DOCUMENT_READY:
                    break
                time.sleep(0.001)
            assert manager._scene_transaction.state is SceneDocumentTransactionState.DOCUMENT_READY
            path.write_text(newer_bytes, encoding="utf-8")
            handler.on_modified(SimpleNamespace(is_directory=False, src_path=str(path)))
            assert handler.process_pending_reloads(force=True) == 1
            assert handler.pending_count == 0
        _drain_scene_load(manager)
        document = registry.require(manager.document_id)
        assert (document.document_id == previous_document_id) is (entry == "same_path")
        assert scene.find("ReadVersion") is not None
        assert scene.find("LaterDiskVersion") is None
        # A watcher event consumed during the open still queues the newer B.
        assert document.state is DocumentState.CONFLICT
        if dirty:
            scene.find("ReadVersion").name = "LocalAfterLoad"
            registry.mark_changed(document.document_id)

        # Exercise the real watcher queue, native AssetDatabase reimport, and
        # document publication, not merely a fingerprint comparison or CAS.
        if watcher_delivery == "after_publish":
            handler.on_modified(SimpleNamespace(is_directory=False, src_path=str(path)))
            assert handler.process_pending_reloads(force=True) == 1
        manager.poll_pending_writes()
        assert handler.pending_count == 0
        assert path.read_text(encoding="utf-8") == newer_bytes
        if dirty:
            assert document.state is DocumentState.CONFLICT
            assert scene.find("LocalAfterLoad" if dirty else "ReadVersion") is not None
            assert scene.find("LaterDiskVersion") is None
            assert not manager.save_current_scene()
            assert path.read_text(encoding="utf-8") == newer_bytes
            info = EditorAutomationHost().project_info(str(path.parent))
            assert info["active_scene"]["document_state"] == "conflict"
        else:
            assert document.state is DocumentState.READY
            assert not document.is_dirty
            assert scene.find("ReadVersion") is None
            loaded = scene.find("LaterDiskVersion")
            assert loaded is not None
            assert publication_count == 2
            loaded.name = "EditedAfterWatcherReload"
            registry.mark_changed(document.document_id)
            assert manager.save_current_scene()
            assert not document.is_dirty
            saved = json.loads(path.read_text(encoding="utf-8"))
            assert saved["objects"][0]["name"] == "EditedAfterWatcherReload"
        assert registry.active_save_ticket(document.document_id) is None
    finally:
        if database.get_guid_from_path(str(path)):
            database.delete_asset(str(path))


@pytest.mark.parametrize("deferred", [False, True], ids=["immediate", "queued"])
@pytest.mark.parametrize("newer_disk", [False, True], ids=["same-disk", "newer-disk"])
def test_external_scene_reload_keeps_reconciled_content_dirty(
    persisted_scene, scene, monkeypatch, deferred, newer_disk,
):
    from infernux.core.document_store import capture_document_file_state
    from infernux.engine.interaction import DocumentActionStatus
    import infernux.engine.deferred_task as deferred_tasks
    import infernux.engine.model_instance_sync as model_sync

    manager, registry, path, _owner = persisted_scene
    document = registry.require(manager.document_id)
    disk = encode_scene_document(scene.serialize_document())
    disk["objects"][0]["name"] = "ExternalBeforeRepair"
    path.write_text(json.dumps(disk), encoding="utf-8")
    read_state = capture_document_file_state(str(path))

    def reconcile(candidate, *, mark_dirty):
        assert not mark_dirty
        candidate.find("ExternalBeforeRepair").name = "ReconciledExternal"
        return 1

    monkeypatch.setattr(model_sync, "synchronize_scene_model_instances", reconcile)
    if newer_disk:
        finish = manager._finish_open_scene

        def finish_after_newer_write(*args, **kwargs):
            disk["objects"][0]["name"] = "LaterDiskOwner"
            path.write_text(json.dumps(disk), encoding="utf-8")
            return finish(*args, **kwargs)

        monkeypatch.setattr(manager, "_finish_open_scene", finish_after_newer_write)
    if deferred:
        monkeypatch.setattr(deferred_tasks.DeferredTaskRunner, "instance", lambda: SimpleNamespace(is_busy=False))
        registry.mark_conflict(document.document_id)
        manager._deferred_load_path = str(path)
        assert registry.request_reload_external(document.document_id).status is DocumentActionStatus.PENDING
        manager._deferred_load_path = None
        assert manager.poll_pending_writes() == 1
    else:
        registry.publish_external_resource_change(str(path))

    assert scene.find("ReconciledExternal") is not None
    assert document.is_dirty and document.revision > document.saved_revision
    assert document.durable_file_state.content_hash == read_state.content_hash
    if newer_disk:
        assert document.state is DocumentState.CONFLICT
        assert document.external_file_state.content_hash == capture_document_file_state(str(path)).content_hash
        assert not manager.save_current_scene()
        assert json.loads(path.read_text(encoding="utf-8"))["objects"][0]["name"] == "LaterDiskOwner"
    else:
        assert document.state is DocumentState.READY
        assert manager.save_current_scene()
        assert not document.is_dirty
        assert json.loads(path.read_text(encoding="utf-8"))["objects"][0]["name"] == "ReconciledExternal"
