"""Offline Prefab editing uses real isolated worlds and the Project asset journal."""

import json
from pathlib import Path

import pytest

from infernux import editor
from infernux.components import InxComponent, FieldType, serialized_field
from infernux.components.ref_wrappers import ComponentRef, GameObjectRef
from infernux.components._component_lifecycle import RuntimeExecutionScheduler
from infernux.core import AssetManager
from infernux.engine.interaction import EditorInteractionCore
from infernux.engine.undo import UndoManager
from infernux.lib import SceneManager, Vector3, Physics


class ContentsProbe(InxComponent):
    target = serialized_field(default=None, field_type=FieldType.COMPONENT)
    _calls = []

    def awake(self):
        type(self)._calls.append((self.game_object.scene.world_id, "awake"))

    def update(self, delta_time):
        type(self)._calls.append((self.game_object.scene.world_id, "update"))


@pytest.fixture
def contents_project(engine, scene, monkeypatch, tmp_path):
    from infernux.engine import project_context

    database = engine.get_asset_database()
    monkeypatch.setattr(AssetManager, "_asset_database", database)
    previous_project = project_context.get_project_root()
    project_context.set_project_root(database.project_root)
    monkeypatch.setattr(UndoManager, "_instance", None)
    core = EditorInteractionCore()
    UndoManager(core.action_journal)
    core.project_assets.configure(database.project_root, database)
    folder = Path(database.assets_root) / tmp_path.name
    folder.mkdir()
    try:
        yield core, folder
    finally:
        core.shutdown()
        project_context.set_project_root(previous_project)


def make_asset(scene, path):
    root = scene.create_game_object("Offline source")
    child = scene.create_game_object("Collider")
    child.set_parent(root)
    collider = child.add_component("BoxCollider")
    probe = ContentsProbe()
    root.add_py_component(probe)
    probe.target = ComponentRef(collider)
    editor.save_as_prefab_asset(root, path)
    return root


@pytest.mark.parametrize("equal_value", [False, True])
def test_variant_mode_draft_revert_save_and_undo_preserve_inheritance_intent(
    contents_project, scene, monkeypatch, equal_value
):
    from infernux.engine.scene_manager import SceneFileManager
    from infernux.engine.interaction import DocumentRegistry, SelectionDomain
    from infernux.engine.prefab_variant import variant_property_modifications

    core, folder = contents_project
    database = AssetManager.require_asset_database()
    core.panels.register_selection_authority("hierarchy", (SelectionDomain.SCENE_OBJECT,))
    monkeypatch.setattr(SceneFileManager, "_instance", None)
    files = SceneFileManager()
    files._asset_database = database
    base_path, variant_path = folder / "Base.prefab", folder / "Variant.prefab"
    make_asset(scene, base_path)
    root = editor.load_prefab_contents(base_path)
    try:
        root.get_child(0).layer = 5
        editor.save_as_prefab_asset(root, variant_path)
    finally:
        editor.unload_prefab_contents(root)
    if equal_value:
        root = editor.load_prefab_contents(base_path)
        try:
            root.get_child(0).layer = 5
            editor.save_as_prefab_asset(root, base_path)
        finally:
            editor.unload_prefab_contents(root)
    before_bytes = variant_path.read_bytes()
    base_bytes = base_path.read_bytes()
    manager = SceneManager.instance()
    try:
        assert files.open_prefab_mode(str(variant_path))
        root = manager.get_active_scene().get_root_objects()[0]
        root_id, child_id = root.id, root.get_child(0).id
        draft, *_ = files.capture_prefab_mode_document()
        patch = next(item for item in variant_property_modifications(draft) if item["path"] == ["layer"])
        saved_envelope = json.loads(json.dumps(files.prefab_envelope))
        core.prefabs.revert_mode_property(patch["object"], 0, ("layer",), expected_document=draft)
        assert variant_path.read_bytes() == before_bytes  # Revert is still a draft.
        assert files.prefab_envelope == saved_envelope
        assert not variant_property_modifications(files.capture_prefab_mode_document()[0])
        assert DocumentRegistry.instance().require(files.document_id).is_dirty
        assert files._save_prefab()
        assert not json.loads(variant_path.read_text(encoding="utf8"))["variant"]["property_overrides"]
        assert base_path.read_bytes() == base_bytes
        undo = UndoManager.instance()
        undo.undo()
        root = manager.get_active_scene().find_by_id(root_id)
        assert root.get_child(0).id == child_id and root.get_child(0).layer == 5
        assert variant_property_modifications(files.capture_prefab_mode_document()[0])
        assert files._save_prefab()
        assert json.loads(variant_path.read_text(encoding="utf8"))["variant"]["property_overrides"]
        undo.redo()
        assert files._save_prefab()
        assert not json.loads(variant_path.read_text(encoding="utf8"))["variant"]["property_overrides"]
        assert root.get_py_components()[0].target.game_object.id == child_id
    finally:
        if files.is_prefab_mode:
            files._do_exit_prefab_mode()


def test_variant_mode_reference_revert_remaps_ids_and_discard_keeps_source(contents_project, scene, monkeypatch):
    from infernux.engine.scene_manager import SceneFileManager
    from infernux.engine.interaction import SelectionDomain
    from infernux.engine.prefab_variant import variant_property_modifications

    core, folder = contents_project
    database = AssetManager.require_asset_database()
    core.panels.register_selection_authority("hierarchy", (SelectionDomain.SCENE_OBJECT,))
    monkeypatch.setattr(SceneFileManager, "_instance", None)
    files = SceneFileManager()
    files._asset_database = database
    base_path, variant_path = folder / "Base.prefab", folder / "Variant.prefab"
    make_asset(scene, base_path)
    root = editor.load_prefab_contents(base_path)
    try:
        root.get_py_components()[0].target = None
        editor.save_as_prefab_asset(root, variant_path)
    finally:
        editor.unload_prefab_contents(root)
    before = variant_path.read_bytes()
    try:
        assert files.open_prefab_mode(str(variant_path))
        root = SceneManager.instance().get_active_scene().get_root_objects()[0]
        draft, *_ = files.capture_prefab_mode_document()
        patch = next(p for p in variant_property_modifications(draft) if p["path"] == ["data", "target"])
        root.tag = "Unrelated draft edit"
        with pytest.raises(RuntimeError, match="draft changed"):
            core.prefabs.revert_mode_property(
                patch["object"], patch["component"], ("data", "target"), expected_document=draft
            )
        core.prefabs.revert_mode_property(patch["object"], patch["component"], ("data", "target"))
        root = SceneManager.instance().get_active_scene().get_root_objects()[0]
        probe = root.get_py_components()[0]
        assert probe.target.game_object.id == root.get_child(0).id
        assert probe.target.component_id == root.get_child(0).get_component("BoxCollider").component_id
        assert root.tag == "Unrelated draft edit"
        UndoManager.instance().undo()
        assert not root.get_py_components()[0].target
        assert root.tag == "Unrelated draft edit"
        assert variant_path.read_bytes() == before
    finally:
        if files.is_prefab_mode:
            files._do_exit_prefab_mode()
    assert not files._prefab_variant_overrides and files._prefab_mode_scene is None
    assert variant_path.read_bytes() == before


def test_load_edit_save_unload_keeps_active_world_and_identity(contents_project, scene):
    core, folder = contents_project
    path = folder / "Source.prefab"
    live = make_asset(scene, path)
    manager = SceneManager.instance()
    before = scene.serialize_document()
    count = manager.scene_count
    original = json.loads(path.read_text(encoding="utf8"))
    ContentsProbe._calls.clear()
    root = editor.load_prefab_contents(path)
    reference = GameObjectRef(root)
    world = root.scene.world_id
    try:
        assert root.name == "Offline source"
        assert root.scene.is_preview
        assert manager.scene_count == count
        assert manager.get_active_scene() is scene
        assert manager.find_runtime_object_by_id(root.id) is None
        probe = root.get_py_component(ContentsProbe)
        assert probe.target.game_object.id == root.get_child(0).id
        assert not RuntimeExecutionScheduler._owner_is_active_in_hierarchy(probe)
        scheduler = RuntimeExecutionScheduler()
        try:
            scheduler.register_component(probe)
            scheduler.execute_frame(0.02, 0.016)
        finally:
            scheduler.clear()
        assert all(owner != world for owner, _phase in ContentsProbe._calls), ContentsProbe._calls
        with pytest.raises(ValueError, match="must be loaded"):
            manager.set_active_scene(root.scene)
        with pytest.raises(ValueError, match="preview Scene boundary"):
            root.set_parent(live)
        with pytest.raises(ValueError, match="preview Scene boundary"):
            live.set_parent(root)
        root.name = "Edited root"
        root.transform.local_position = Vector3(1, 2, 3)
        child = root.scene.create_game_object("New child")
        child.set_parent(root)
        editor.save_as_prefab_asset(root, path)
        first = json.loads(path.read_text(encoding="utf8"))
        assert first["root_object"]["name"] == "Edited root"
        assert first["root_object"]["transform"]["position"] == [1, 2, 3]
        editor.save_as_prefab_asset(root, path)
        assert json.loads(path.read_text(encoding="utf8")) == first
        assert first["root_object"]["local_id"] == original["root_object"]["local_id"]
        assert scene.serialize_document() == before
        assert live.name == "Offline source"
        editor.undo(defer=False)
        assert json.loads(path.read_text(encoding="utf8")) == original
        editor.redo(defer=False)
        assert json.loads(path.read_text(encoding="utf8")) == first
    finally:
        editor.unload_prefab_contents(root)
    assert not reference
    assert manager.get_scene_by_world_id(world) is None
    assert not core.prefabs._contents


def test_contents_never_join_physics_even_after_enable_toggle(contents_project, scene):
    _, folder = contents_project
    path = folder / "Isolated.prefab"
    make_asset(scene, path)
    root = editor.load_prefab_contents(path)
    try:
        child = root.get_child(0)
        child.transform.position = Vector3(1000, 0, 0)
        collider = child.get_component("BoxCollider")
        collider.enabled = False
        collider.enabled = True
        Physics.sync_transforms()
        assert Physics.raycast(Vector3(1000, 5, 0), Vector3(0, -1, 0), 10.0) is None
    finally:
        editor.unload_prefab_contents(root)


def test_missing_script_content_survives_offline_edit_at_safe_point(contents_project, scene):
    _, folder = contents_project
    path = folder / "Missing.prefab"
    make_asset(scene, path)
    document = json.loads(path.read_text(encoding="utf8"))
    record = document["root_object"]["components"][0]
    record["type_id"] = "python:" + "a" * 32 + ":" + "b" * 32 + ":Unavailable:LostScript"
    original_record = json.loads(json.dumps(record))
    from infernux.engine.interaction.session import EditorInteractionCore

    EditorInteractionCore.instance().project_assets.set_text(str(path), json.dumps(document))
    root = editor.load_prefab_contents(path)
    try:
        root.name = "Preserved broken script"
        editor.save_as_prefab_asset(root, path)
        saved = json.loads(path.read_text(encoding="utf8"))["root_object"]
        assert saved["name"] == "Preserved broken script"
        assert saved["components"][0] == original_record
    finally:
        editor.unload_prefab_contents(root)


def test_loaded_contents_follow_prefab_guid_after_project_rename(contents_project, scene):
    from infernux.engine.interaction import SelectionDomain

    core, folder = contents_project
    core.panels.register_selection_authority("project", (SelectionDomain.ASSET,))
    source = folder / "BeforeRename.prefab"
    make_asset(scene, source)
    root = editor.load_prefab_contents(source)
    guid = str(core.project_assets.asset_database.get_guid_from_path(str(source)))
    try:
        destination = core.project_assets.rename(str(source), "AfterRename")
        assert destination
        from infernux.engine.path_utils import same_path

        assert same_path(
            core.project_assets.asset_database.get_path_from_guid(guid),
            destination,
        )
        root.name = "Renamed Contents"

        assert editor.save_as_prefab_asset(root, destination) == destination
        assert json.loads(Path(destination).read_text(encoding="utf-8"))["root_object"]["name"] == "Renamed Contents"
    finally:
        editor.unload_prefab_contents(root)


@pytest.mark.parametrize("save_offline", [True, False])
def test_source_edit_updates_all_worlds_nested_instances_and_history(
    contents_project, scene, monkeypatch, save_offline
):
    from types import SimpleNamespace
    from infernux.engine.prefab_manager import instantiate_prefab
    from infernux.engine.prefab_overrides import build_prefab_apply_command
    from infernux.engine.scene_manager import SceneFileManager
    from infernux.engine.interaction import DocumentRegistry, DocumentKind

    core, folder = contents_project
    database = AssetManager.require_asset_database()
    path = folder / "Shared.prefab"
    make_asset(scene, path)
    guid = database.get_guid_from_path(str(path))
    manager = SceneManager.instance()
    second_scene = manager.create_scene("Prefab second world")
    unrelated = manager.create_scene("No linked Prefab")
    root = None
    try:

        def instantiate(destination, parent=None, source=path, source_guid=guid):
            return instantiate_prefab(
                file_path=str(source), guid=source_guid, scene=destination, parent=parent, asset_database=database
            )

        first = instantiate(scene)
        outer = second_scene.create_game_object("Outer")
        nested = instantiate(second_scene, outer)
        outer_path = folder / "Outer.prefab"
        editor.save_as_prefab_asset(outer, outer_path)
        repeated = instantiate(
            scene, source=outer_path, source_guid=database.get_guid_from_path(str(outer_path))
        ).get_child(0)
        outer_bytes = outer_path.read_bytes()
        nested.get_child(0).name = "Private collider"
        nested.transform.local_position = Vector3(4, 5, 6)
        external = second_scene.create_game_object("External reference")
        external_collider = external.add_component("BoxCollider")
        nested.get_py_component(ContentsProbe).target = ComponentRef(external_collider)
        roots = (first, nested, repeated)
        child_ids = [obj.get_child(0).id for obj in roots]
        before = [obj.serialize_document() for obj in roots]
        source_before = path.read_bytes()

        # Real registry revisions, with only the editor's world/document lookup supplied.
        registry = DocumentRegistry.instance()
        documents = {
            int(world.world_id): registry.create(DocumentKind.SCENE, world.name)
            for world in (scene, second_scene, unrelated)
        }
        monkeypatch.setattr(
            SceneFileManager,
            "_instance",
            SimpleNamespace(
                is_prefab_mode=False,
                document_id=documents[int(scene.world_id)].document_id,
                document_id_for_scene=lambda world: documents[int(getattr(world, "world_id", world))].document_id,
            ),
        )
        if save_offline:
            root = editor.load_prefab_contents(path)
            root.get_child(0).name = "Updated collider"
            root.scene.create_game_object("New source child").set_parent(root)
            editor.save_as_prefab_asset(root, path)
            # History must never depend on the lifetime of the preview world.
            editor.unload_prefab_contents(root)
            root = None
        else:
            first.get_child(0).name = "Updated collider"
            scene.create_game_object("New source child").set_parent(first)
            before[0] = first.serialize_document()
            assert UndoManager.instance().execute(build_prefab_apply_command(first, str(path), database))

        def verify_updated():
            assert [obj.get_child(0).id for obj in roots] == child_ids
            assert [obj.get_child(0).name for obj in roots] == [
                "Updated collider",
                "Private collider",
                "Updated collider",
            ]
            assert all([c.name for c in obj.get_children()].count("New source child") == 1 for obj in roots)
            assert nested.transform.local_position.y == 5
            assert nested.get_py_component(ContentsProbe).target.component_id == external_collider.component_id
            for obj in (first, repeated):
                assert obj.get_py_component(ContentsProbe).target.game_object.id == obj.get_child(0).id
            assert documents[int(scene.world_id)].is_dirty
            assert documents[int(second_scene.world_id)].is_dirty
            assert not documents[int(unrelated.world_id)].is_dirty
            assert outer_path.read_bytes() == outer_bytes

        verify_updated()
        after = [obj.serialize_document() for obj in roots]
        editor.undo(defer=False)
        assert [obj.serialize_document() for obj in roots] == before
        assert path.read_bytes() == source_before
        assert all(not document.is_dirty for document in documents.values())
        editor.redo(defer=False)
        assert [obj.serialize_document() for obj in roots] == after
        verify_updated()
    finally:
        if root is not None:
            editor.unload_prefab_contents(root)
        manager.unload_scene(unrelated)
        manager.unload_scene(second_scene)


def test_offline_save_rejects_other_world_parent_cycle_before_publication(contents_project, scene):
    from infernux.engine.prefab_manager import instantiate_prefab

    _, folder = contents_project
    path = folder / "Cycle.prefab"
    source = scene.create_game_object("Source")
    for name in ("Left", "Right"):
        scene.create_game_object(name).set_parent(source)
    editor.save_as_prefab_asset(source, path)
    database = AssetManager.require_asset_database()
    manager = SceneManager.instance()
    other = manager.create_scene("Conflicting instance")
    root = editor.load_prefab_contents(path)
    try:
        peer = instantiate_prefab(
            file_path=str(path), guid=database.get_guid_from_path(str(path)), scene=other, asset_database=database
        )
        left, right = peer.get_children()
        right.set_parent(left)
        left, right = root.get_children()
        left.set_parent(right)
        before = peer.serialize_document()
        source_before = path.read_bytes()
        with pytest.raises(RuntimeError, match="command was rejected"):
            editor.save_as_prefab_asset(root, path)
        assert peer.serialize_document() == before
        assert path.read_bytes() == source_before
    finally:
        editor.unload_prefab_contents(root)
        manager.unload_scene(other)


@pytest.mark.parametrize("direction", ["undo", "redo"])
def test_prefab_history_never_overwrites_an_external_source_edit(contents_project, scene, direction):
    from infernux.engine.prefab_overrides import build_prefab_asset_edit_command

    _, folder = contents_project
    path = folder / "ExternalEdit.prefab"
    make_asset(scene, path)
    updated = json.loads(path.read_text(encoding="utf8"))
    updated["root_object"]["name"] = "Our save"
    command = build_prefab_asset_edit_command(str(path), updated, AssetManager.require_asset_database())
    command.execute()
    if direction == "redo":
        command.undo()
    outside = json.loads(path.read_text(encoding="utf8"))
    outside["root_object"]["name"] = "External author's new value"
    path.write_text(json.dumps(outside), encoding="utf8")
    external_bytes = path.read_bytes()
    scene_before = scene.serialize_document()
    with pytest.raises(RuntimeError, match="outside this history"):
        getattr(command, direction)()
    assert path.read_bytes() == external_bytes
    assert scene.serialize_document() == scene_before


@pytest.mark.parametrize("replace", [False, True])
def test_prefab_history_does_not_recreate_deleted_or_replace_new_asset(contents_project, scene, replace):
    from infernux.engine.prefab_overrides import build_prefab_asset_edit_command

    core, folder = contents_project
    path = folder / "Replaced.prefab"
    make_asset(scene, path)
    database = AssetManager.require_asset_database()
    original_guid = database.get_guid_from_path(str(path))
    updated = json.loads(path.read_text(encoding="utf8"))
    updated["root_object"]["name"] = "Our save"
    command = build_prefab_asset_edit_command(str(path), updated, database)
    command.execute()
    core.project_assets.delete([str(path)])
    if replace:
        editor.save_as_prefab_asset(scene.create_game_object("A different asset"), path)
        assert database.get_guid_from_path(str(path)) != original_guid
        replacement = path.read_bytes()
    with pytest.raises(RuntimeError, match="identity changed"):
        command.undo()
    assert path.exists() is replace
    if replace:
        assert path.read_bytes() == replacement


@pytest.mark.parametrize("closed_count", [0, 1, 2])
def test_prefab_history_requires_all_affected_scenes_to_remain_open(
    contents_project,
    scene,
    monkeypatch,
    closed_count,
):
    from infernux.engine.prefab_manager import instantiate_prefab
    from infernux.engine.scene_manager import SceneFileManager
    from infernux.engine.interaction import DocumentRegistry

    _, folder = contents_project
    database = AssetManager.require_asset_database()
    manager = SceneManager.instance()
    monkeypatch.setattr(SceneFileManager, "_instance", None)
    files = SceneFileManager()
    files.set_asset_database(database)
    registry = DocumentRegistry.instance()
    path = folder / "ClosedScenes.prefab"
    make_asset(scene, path)
    # Isolate the multi-scene save from the independent asset creation.
    UndoManager.instance().clear()
    source_before = path.read_bytes()
    guid = database.get_guid_from_path(str(path))
    owners = []
    root = None
    active = manager.get_active_scene()
    try:
        for index in range(2):
            world = manager.create_scene(f"Owner {index}")
            doc_id = files.register_loaded_scene(world, str(folder / f"Owner{index}.scene"))
            obj = instantiate_prefab(file_path=str(path), guid=guid, scene=world, asset_database=database)
            obj.get_child(0).name = f"Private collider {index}"
            owners.append((doc_id, obj.id, obj.serialize_document(), world.world_id))
        active_before = active.serialize_document()
        root = editor.load_prefab_contents(path)
        root.name = "Updated source"
        root.scene.create_game_object("New child").set_parent(root)
        editor.save_as_prefab_asset(root, path)
        editor.unload_prefab_contents(root)
        root = None
        source_after = path.read_bytes()
        after = [
            files.scene_for_document(doc_id).find_by_id(obj_id).serialize_document() for doc_id, obj_id, _, _ in owners
        ]

        if closed_count:
            for doc_id, _, _, world_id in owners[:closed_count]:
                world = files.scene_for_document(doc_id)
                assert files.unregister_loaded_scene(world)
                manager.unload_scene(world)
                assert manager.get_scene_by_world_id(world_id) is None

            # A retired participant invalidates the entire multi-scene edit.
            editor.undo(defer=False)
            assert path.read_bytes() == source_after
            for index, (doc_id, obj_id, _, _) in enumerate(owners):
                world = files.scene_for_document(doc_id)
                if index < closed_count:
                    assert world is None
                else:
                    assert world.find_by_id(obj_id).serialize_document() == after[index]
                    assert registry.require(doc_id).is_dirty
            assert manager.get_active_scene() is active
            assert active.serialize_document() == active_before
            return

        from infernux.engine import prefab_overrides

        publish = prefab_overrides._publish_applied_prefab
        calls = []

        def interrupted_publish(prepared):
            calls.append(len(prepared))
            if len(calls) == 1:
                assert publish(prepared[:1])
                for _, _, plan in prepared[1:]:
                    plan.discard()
                return False
            return publish(prepared)

        with monkeypatch.context() as patch:
            patch.setattr(prefab_overrides, "_publish_applied_prefab", interrupted_publish)
            editor.undo(defer=False)
        assert len(calls) == 2
        assert path.read_bytes() == source_after
        for (doc_id, obj_id, _, _), expected in zip(owners, after):
            assert files.scene_for_document(doc_id).find_by_id(obj_id).serialize_document() == expected
            assert registry.require(doc_id).is_dirty
        assert UndoManager.instance().undo_description == "Save Prefab Asset"
        editor.undo(defer=False)
        assert path.read_bytes() == source_before
        for doc_id, obj_id, before, old_world in owners:
            world = files.scene_for_document(doc_id)
            assert world is not None
            assert world.find_by_id(obj_id).serialize_document() == before
            assert not registry.require(doc_id).is_dirty
            assert world.world_id == old_world
        assert manager.get_active_scene() is active
        assert active.serialize_document() == active_before
        editor.redo(defer=False)
        assert path.read_bytes() == source_after
        for (doc_id, obj_id, _, _), expected in zip(owners, after):
            assert files.scene_for_document(doc_id).find_by_id(obj_id).serialize_document() == expected
            assert registry.require(doc_id).is_dirty
        assert manager.get_active_scene() is active
        assert active.serialize_document() == active_before
    finally:
        if root is not None:
            editor.unload_prefab_contents(root)
        for doc_id, _, _, _ in owners:
            world = files.scene_for_document(doc_id)
            if world is not None:
                files.unregister_loaded_scene(world)
                manager.unload_scene(world)


@pytest.mark.parametrize("apply_instance", [False, True])
def test_variant_source_update_and_all_dependents_share_one_history(contents_project, scene, apply_instance):
    from infernux.engine.prefab_manager import instantiate_prefab
    from infernux.engine.prefab_overrides import build_prefab_apply_command

    _, folder = contents_project
    database = AssetManager.require_asset_database()
    base_path = folder / "Base.prefab"
    first_path = folder / "Variant.prefab"
    second_path = folder / "Derived.prefab"
    make_asset(scene, base_path)
    loaded = editor.load_prefab_contents(base_path)
    try:
        loaded.name = "Variant name"
        editor.save_as_prefab_asset(loaded, first_path)
    finally:
        editor.unload_prefab_contents(loaded)
    loaded = editor.load_prefab_contents(first_path)
    try:
        loaded.get_child(0).name = "Derived collider"
        editor.save_as_prefab_asset(loaded, second_path)
    finally:
        editor.unload_prefab_contents(loaded)
    paths = [base_path, first_path, second_path]
    instances = [
        instantiate_prefab(
            file_path=str(path), guid=database.get_guid_from_path(str(path)), scene=scene, asset_database=database
        )
        for path in paths
    ]
    instances[-1].tag = "Private instance"
    saved_before = [path.read_bytes() for path in paths]
    before = [instance.serialize_document() for instance in instances]
    if apply_instance:
        source = instances[0]
        source.get_child(0).layer = 5
        scene.create_game_object("Added by base").set_parent(source)
        before[0] = source.serialize_document()
        assert UndoManager.instance().execute(build_prefab_apply_command(source, str(base_path), database))
    else:
        loaded = editor.load_prefab_contents(base_path)
        try:
            loaded.get_child(0).layer = 5
            loaded.scene.create_game_object("Added by base").set_parent(loaded)
            editor.save_as_prefab_asset(loaded, base_path)
        finally:
            editor.unload_prefab_contents(loaded)
    for instance in instances:
        assert instance.get_child(0).layer == 5
        assert sum(child.name == "Added by base" for child in instance.get_children()) == 1
    assert instances[1].name == "Variant name (Clone)"
    assert instances[2].get_child(0).name == "Derived collider"
    assert instances[-1].tag == "Private instance"
    assert json.loads(first_path.read_text(encoding="utf8"))["variant"]["guid"] == database.get_guid_from_path(
        str(base_path)
    )
    saved_after = [path.read_bytes() for path in paths]
    after = [instance.serialize_document() for instance in instances]
    editor.undo(defer=False)
    assert [path.read_bytes() for path in paths] == saved_before
    assert [instance.serialize_document() for instance in instances] == before
    editor.redo(defer=False)
    assert [path.read_bytes() for path in paths] == saved_after
    assert [instance.serialize_document() for instance in instances] == after


@pytest.mark.parametrize("failure", ["dependent_write", "external_edit"])
def test_variant_batch_failure_does_not_leave_partial_history(contents_project, scene, monkeypatch, failure):
    from infernux.engine import prefab_overrides
    from infernux.engine.prefab_manager import instantiate_prefab

    _, folder = contents_project
    database = AssetManager.require_asset_database()
    base_path, variant_path = folder / "Base.prefab", folder / "Variant.prefab"
    make_asset(scene, base_path)
    root = editor.load_prefab_contents(base_path)
    try:
        root.name = "Private variant"
        editor.save_as_prefab_asset(root, variant_path)
    finally:
        editor.unload_prefab_contents(root)
    paths = [base_path, variant_path]
    instances = [
        instantiate_prefab(
            file_path=str(path), guid=database.get_guid_from_path(str(path)), scene=scene, asset_database=database
        )
        for path in paths
    ]
    before_files = [path.read_bytes() for path in paths]
    before_instances = [obj.serialize_document() for obj in instances]
    history = UndoManager.instance().undo_description
    root = editor.load_prefab_contents(base_path)
    try:
        root.get_child(0).layer = 6
        if failure == "dependent_write":
            original_write = prefab_overrides._write_prefab_apply_document
            interrupted = []

            def write(path, document, asset_database=None):
                if Path(path).samefile(variant_path) and not interrupted:
                    interrupted.append(True)
                    raise OSError("Injected dependent write failure")
                return original_write(path, document, asset_database)

            with monkeypatch.context() as patch:
                patch.setattr(prefab_overrides, "_write_prefab_apply_document", write)
                with pytest.raises(RuntimeError):
                    editor.save_as_prefab_asset(root, base_path)
            assert interrupted
            assert [path.read_bytes() for path in paths] == before_files
            assert [obj.serialize_document() for obj in instances] == before_instances
            assert UndoManager.instance().undo_description == history
        else:
            editor.save_as_prefab_asset(root, base_path)
            edited = json.loads(variant_path.read_text(encoding="utf8"))
            edited["root_object"]["name"] = "External author"
            variant_path.write_text(json.dumps(edited, indent=2), encoding="utf8")
            current_files = [path.read_bytes() for path in paths]
            current_instances = [obj.serialize_document() for obj in instances]
            editor.undo(defer=False)
            assert [path.read_bytes() for path in paths] == current_files
            assert [obj.serialize_document() for obj in instances] == current_instances
            assert UndoManager.instance().undo_description == "Save Prefab Asset"
    finally:
        editor.unload_prefab_contents(root)


def test_variant_resolver_rejects_missing_and_cyclic_bases(contents_project, scene):
    from infernux.engine.prefab_manager import _read_resolved_prefab_document, PrefabDocumentError

    _, folder = contents_project
    database = AssetManager.require_asset_database()
    base_path, variant_path = folder / "Base.prefab", folder / "Variant.prefab"
    make_asset(scene, base_path)
    root = editor.load_prefab_contents(base_path)
    try:
        editor.save_as_prefab_asset(root, variant_path)
    finally:
        editor.unload_prefab_contents(root)
    original = variant_path.read_bytes()
    variant = json.loads(original)
    try:
        for guid, message in (
            ("unavailable-source-guid", "unavailable"),
            (database.get_guid_from_path(str(variant_path)), "cycle"),
        ):
            variant["variant"]["guid"] = guid
            variant_path.write_text(json.dumps(variant), encoding="utf8")
            before = variant_path.read_bytes()
            with pytest.raises(PrefabDocumentError, match=message):
                _read_resolved_prefab_document(str(variant_path), database)
            assert variant_path.read_bytes() == before
    finally:
        variant_path.write_bytes(original)


@pytest.mark.parametrize("interrupt_write", [False, True])
def test_prefab_mode_save_updates_variant_assets_and_suspended_and_additive_worlds(
    contents_project, scene, monkeypatch, interrupt_write
):
    from infernux.engine import prefab_overrides
    from infernux.engine.prefab_manager import instantiate_prefab
    from infernux.engine.scene_manager import SceneFileManager
    from infernux.engine.interaction import DocumentRegistry, SelectionDomain

    core, folder = contents_project
    database = AssetManager.require_asset_database()
    core.panels.register_selection_authority("hierarchy", (SelectionDomain.SCENE_OBJECT,))
    monkeypatch.setattr(SceneFileManager, "_instance", None)
    files = SceneFileManager()
    files._asset_database = database
    registry = DocumentRegistry.instance()
    original_owner = files.document_id
    paths = [folder / name for name in ("Base.prefab", "Variant.prefab", "Derived.prefab")]
    original = scene.create_game_object("Base")
    child = scene.create_game_object("Collider")
    child.set_parent(original)
    child.add_component("BoxCollider")
    editor.save_as_prefab_asset(original, paths[0])
    for index in (1, 2):
        root = editor.load_prefab_contents(paths[index - 1])
        try:
            root.name = f"Variant {index}"
            editor.save_as_prefab_asset(root, paths[index])
        finally:
            editor.unload_prefab_contents(root)
    manager = SceneManager.instance()
    other = manager.create_scene("Additional variant world")
    other_owner = files.register_loaded_scene(other, "")
    try:
        instances = [
            instantiate_prefab(
                file_path=str(path), guid=database.get_guid_from_path(str(path)), scene=scene, asset_database=database
            )
            for path in paths
        ]
        extra = instantiate_prefab(
            file_path=str(paths[-1]),
            guid=database.get_guid_from_path(str(paths[-1])),
            scene=other,
            asset_database=database,
        )
        instances[-1].get_child(0).name = "Private child"
        extra.get_child(0).name = "Other private child"
        instance_ids = [obj.id for obj in instances]
        before_files = [path.read_bytes() for path in paths]
        before_extra = extra.serialize_document()
        assert files.open_prefab_mode(str(paths[0]))
        root = manager.get_active_scene().get_root_objects()[0]
        root.get_child(0).layer = 5
        added = root.scene.create_game_object("Saved addition")
        added.set_parent(root)
        registry.mark_changed(files.document_id)
        if interrupt_write:
            original_write = prefab_overrides._write_prefab_apply_document
            attempts = []

            def write(path, document, asset_database=None):
                if Path(path).samefile(paths[1]) and not attempts:
                    attempts.append(path)
                    raise OSError("Injected Variant save failure")
                original_write(path, document, asset_database)

            with monkeypatch.context() as patch:
                patch.setattr(prefab_overrides, "_write_prefab_apply_document", write)
                assert not files._save_prefab()
            assert attempts
            assert [path.read_bytes() for path in paths] == before_files
            assert extra.serialize_document() == before_extra
            assert registry.require(files.document_id).is_dirty
            assert not registry.require(other_owner).is_dirty
        assert files._save_prefab()
        assert extra.get_child(0).layer == 5
        assert extra.get_child(0).name == "Other private child"
        assert sum(obj.name == "Saved addition" for obj in extra.get_children()) == 1
        assert registry.require(other_owner).is_dirty
        assert not registry.require(files.document_id).is_dirty
        after_files = [path.read_bytes() for path in paths]
        revision = registry.require(other_owner).revision
        assert files._save_prefab()
        assert [path.read_bytes() for path in paths] == after_files
        assert registry.require(other_owner).revision == revision
        assert files._do_exit_prefab_mode()
        assert manager.get_active_scene() is scene
        assert files.document_id == original_owner
        assert registry.require(original_owner).is_dirty
        for object_id in instance_ids:
            restored = scene.find_by_id(object_id)
            assert restored.get_child(0).layer == 5
            assert sum(obj.name == "Saved addition" for obj in restored.get_children()) == 1
        assert scene.find_by_id(instance_ids[-1]).get_child(0).name == "Private child"
        # Saving a Variant in its own Prefab Mode must preserve its base and
        # propagate new overrides through descendants, not back to the base.
        assert files.open_prefab_mode(str(paths[1]))
        manager.get_active_scene().get_root_objects()[0].get_child(0).layer = 7
        registry.mark_changed(files.document_id)
        assert files._save_prefab()
        assert files._do_exit_prefab_mode()
        assert json.loads(paths[1].read_text(encoding="utf8"))["variant"]["guid"] == database.get_guid_from_path(
            str(paths[0])
        )
        assert scene.find_by_id(instance_ids[0]).get_child(0).layer == 5
        assert scene.find_by_id(instance_ids[1]).get_child(0).layer == 7
        assert scene.find_by_id(instance_ids[2]).get_child(0).layer == 7
        assert extra.get_child(0).layer == 7
    finally:
        if files.is_prefab_mode:
            files._do_exit_prefab_mode()
        files.unregister_loaded_scene(other)
        manager.unload_scene(other)
