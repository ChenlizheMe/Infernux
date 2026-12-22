from __future__ import annotations

from pathlib import Path
import json
import os
import shutil
import time
import threading

import numpy as np
import pytest

from infernux.lib import AssetDependencyGraph, AssetMutationErrorCode, AssetRegistry, InxMaterial, ResourceType
from infernux.core.assets import AssetManager
from infernux.core.asset_types import read_mesh_import_settings
from infernux.engine.path_utils import same_path
from infernux.particle import (
    AssetReference,
    ParticleArtifactRegistry,
    ParticleGraphAsset,
    SdfVolume,
    VectorField,
)


def _enable_mesh_read_write(database, source: Path) -> None:
    settings = read_mesh_import_settings(str(source))
    settings.is_readable = True
    result = AssetManager.reimport_asset(str(source), import_settings=settings.to_dict(), database=database)
    assert result, result.error


@pytest.mark.parametrize("suffix,damaged", [
    (".mat", b"{ damaged document"), (".scene", b"{ damaged document"),
    (".ppm", b"P3\ninvalid image"), (".mat", b"\x89PNG\r\n\x1a\n\xff\x00\x80"),
    (".scene", b"\x89PNG\r\n\x1a\n\xff\x00\x80"),
])
def test_failed_asset_load_is_visible_without_rewriting_source(engine, scene, tmp_path, monkeypatch, suffix, damaged):
    from infernux.engine.scene_authoring import encode_scene_document

    database = engine.get_asset_database()
    valid = {
        ".mat": InxMaterial.create_default_lit().serialize().encode(),
        ".scene": json.dumps(encode_scene_document(scene.serialize_document())).encode(),
        ".ppm": b"P3\n1 1\n255\n255 0 0\n",
    }[suffix]
    path = tmp_path / f"unavailable{suffix}"
    path.write_bytes(valid)
    imported = database.import_asset(str(path))
    assert imported, imported.error
    guid = imported.guid
    metadata = Path(str(path) + ".meta").read_bytes()
    try:
        path.write_bytes(damaged)
        if suffix == ".scene":
            from infernux.engine.scene_manager import SceneFileManager
            from infernux.engine.ui.asset_load_errors import AssetLoadErrors

            monkeypatch.setattr(AssetLoadErrors, "_instance", None)
            AssetLoadErrors(database, None)
            monkeypatch.setattr(SceneFileManager, "_instance", None)
            manager = SceneFileManager()
            manager._asset_database = database
            monkeypatch.setattr(manager, "_is_under_assets", lambda _path: True)
            assert not manager._do_open_scene(str(path))
            error = manager.last_scene_load["error"]
        else:
            failed = database.reimport_asset(str(path))
            assert not failed
            error = failed.error
        assert database.get_import_error(guid) == error
        failure = next(entry for entry in database.get_import_failures() if entry["guid"] == guid)
        assert same_path(failure["path"], str(path))
        listed = next(entry for entry in database.get_directory_catalog(str(tmp_path)) if entry["guid"] == guid)
        assert listed["import_error"] == error
        assert path.read_bytes() == damaged
        assert Path(str(path) + ".meta").read_bytes() == metadata

        path.write_bytes(valid)
        assert database.reimport_asset(str(path))
        assert not database.get_import_error(guid)
        assert all(entry["guid"] != guid for entry in database.get_import_failures())
    finally:
        database.delete_asset(str(path))


@pytest.mark.parametrize("mode", ["scan", "import"])
def test_new_invalid_assets_remain_visible_as_failed_catalog_entries(engine, tmp_path, mode):
    database = engine.get_asset_database()
    assets = Path(database.project_root) / "Assets" / tmp_path.name
    assets.mkdir(parents=True)
    damaged = {"Broken.mat": b"\x89PNG\r\n\x1a\n\xff\x00\x80", "Broken.ppm": b"P3\ninvalid image"}
    for name, content in damaged.items():
        (assets / name).write_bytes(content)
    try:
        if mode == "scan":
            database.refresh()
        else:
            for name in damaged:
                rejected = database.import_asset(str(assets / name))
                assert not rejected and rejected.database_committed
        failures = {Path(entry["path"]).name: entry for entry in database.get_import_failures()
                    if same_path(str(Path(entry["path"]).parent), str(assets))}
        assert set(failures) == set(damaged)
        for name, content in damaged.items():
            path = assets / name
            assert path.read_bytes() == content
            assert database.get_import_error(failures[name]["guid"])
            assert next(entry for entry in database.get_directory_catalog(str(assets))
                        if entry["name"] == name)["import_error"]
    finally:
        for name in damaged:
            database.delete_asset(str(assets / name))
            (assets / name).unlink()
        assets.rmdir()


@pytest.mark.parametrize("suffix,valid,partial", [
    (".obj", b"o Tri\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", b"o Tri\nv 0 0 0\n"),
    (".ppm", b"P3\n1 1\n255\n255 0 0\n", b"P3\n1 1\n255\n"),
])
def test_watcher_keeps_published_geometry_and_textures_during_incomplete_write(engine, tmp_path, suffix, valid, partial):
    database = engine.get_asset_database()
    registry = AssetRegistry.instance()
    path = tmp_path / ("Watch" + suffix)
    path.write_bytes(valid)
    original = database.import_asset(str(path))
    assert original, original.error
    guid = original.guid
    load = registry.load_mesh_by_guid if suffix == ".obj" else registry.load_texture_by_guid

    def watch(*, retry):
        outcomes = []
        assert database._begin_watcher_import(
            str(path), lambda *_: True, lambda status, result, *_: outcomes.append((status, result)),
            retry_source_failure=retry,
        )
        database._complete_pending_watcher_import()
        [(status, result)] = outcomes
        return status, result

    try:
        keep_alive = load(guid)
        assert keep_alive is not None
        version = registry.get_asset_version(guid)
        path.write_bytes(partial)
        status, _ = watch(retry=True)
        assert status == "retry_source"
        assert database.get_import_error(guid) == ""
        assert registry.is_loaded(guid) and registry.get_asset_version(guid) == version

        path.write_bytes(valid)
        status, repaired = watch(retry=False)
        assert status == "published" and repaired.guid == guid
        assert load(guid) is not None and registry.get_asset_version(guid) > version

        path.write_bytes(partial)
        status, failed = watch(retry=False)
        assert status == "failed" and failed.error
    finally:
        database.delete_asset(str(path))


def test_mesh_position_publication_preserves_identity_and_source(engine, tmp_path: Path):

    database = engine.get_asset_database()
    registry = AssetRegistry.instance()
    source = tmp_path / "editable.obj"
    document = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
    source.write_text(document, encoding="ascii")
    guid = database.import_asset(str(source)).guid
    try:
        _enable_mesh_read_write(database, source)
        pending = registry.begin_load_mesh_by_guid(guid)
        mesh = registry.load_mesh_by_guid(guid)
        original = mesh._particle_sampling_data()
        version = registry.get_asset_residency(guid).runtime_version
        positions = original["positions"][1:2].copy()
        positions[:, 2] = 2.0
        registry.update_mesh_positions(guid, 1, positions)
        positions[:] = 99  # Native publication owns its data.
        assert registry.get_mesh(guid) is mesh
        current = mesh._particle_sampling_data()
        expected = original["positions"].copy()
        expected[1, 2] = 2.0
        np.testing.assert_array_equal(current["positions"], expected)
        np.testing.assert_array_equal(current["indices"], original["indices"])
        assert registry.get_asset_residency(guid).runtime_version == version + 1
        assert source.read_text(encoding="ascii") == document
        deadline = time.monotonic() + 10.0
        while not pending.complete and time.monotonic() < deadline:
            engine.tick(.016)
            time.sleep(0.001)
        assert pending.complete
        # The synchronous load joined the pending worker publication. Reusing
        # its receipt must not publish the old vertices over the runtime edit.
        assert pending.committed
        assert registry.try_commit_asset_load(pending)
        np.testing.assert_array_equal(mesh._particle_sampling_data()["positions"], expected)
        registry.update_mesh_positions(guid, mesh.vertex_count, np.empty((0, 3), np.float32))
        for first, values, message in (
            (mesh.vertex_count, np.zeros((1, 3), np.float32), "exceeds"),
            (0, np.full((1, 3), np.nan, np.float32), "finite"),
            (0, np.zeros((1, 2), np.float32), "shape"),
        ):
            with pytest.raises(ValueError, match=message):
                registry.update_mesh_positions(guid, first, values)
        assert registry.get_asset_residency(guid).runtime_version == version + 1
        np.testing.assert_array_equal(mesh._particle_sampling_data()["positions"], expected)
    finally:
        database.delete_asset(str(source))


def test_shared_mesh_position_publication_keeps_collision_until_recook(engine, scene, tmp_path: Path):
    from infernux.lib import MeshCollider as NativeMeshCollider, Physics, Vector3

    database = engine.get_asset_database()
    registry = AssetRegistry.instance()
    source = tmp_path / "shared-surface.obj"
    source.write_text("v -1 0 -1\nv -1 0 1\nv 1 0 -1\nf 1 2 3\n", encoding="ascii")
    guid = database.import_asset(str(source)).guid
    objects = []
    try:
        _enable_mesh_read_write(database, source)
        for x in (0, 5):
            go = scene.create_game_object("shared surface")
            objects.append(go)
            go.transform.position = Vector3(x, 0, 0)
            go.add_component("MeshRenderer").set_mesh_asset_guid(guid)
            go.add_component("MeshCollider")
        Physics.sync_transforms()
        before = NativeMeshCollider.get_cooking_cache_stats()["async_submissions"]
        positions = registry.get_mesh(guid)._particle_sampling_data()["positions"]
        positions[:, 1] = 2
        normals = np.tile(np.array([0.6, 0.8, 0], np.float32), (len(positions), 1))
        registry.update_mesh_positions(guid, 0, positions, normals=normals)
        version = registry.get_asset_residency(guid).runtime_version
        for invalid in (np.zeros((len(positions), 2), np.float32), np.full_like(normals, np.inf)):
            with pytest.raises(ValueError, match="normals"):
                registry.update_mesh_positions(guid, 0, positions + 10, normals=invalid)
        assert registry.get_asset_residency(guid).runtime_version == version
        registry.update_mesh_positions(guid, 0, positions)
        # Omitting normals preserves the previously published lighting attributes.
        Physics.sync_transforms()
        assert NativeMeshCollider.get_cooking_cache_stats()["async_submissions"] == before
        generation_before_recook = int(Physics.query_generation)
        for go, x in zip(objects, (0, 5)):
            np.testing.assert_array_equal(go.get_component("MeshRenderer").get_positions(), positions)
            np.testing.assert_allclose(go.get_component("MeshRenderer").get_normals(), normals)
            assert Physics.raycast(Vector3(x - 0.5, 5, -0.5), Vector3(0, -1, 0), 10).point.y == pytest.approx(0)
        objects[0].get_component("MeshCollider").recook()
        Physics.sync_transforms()
        assert int(Physics.query_generation) > generation_before_recook
        assert Physics.raycast(Vector3(-0.5, 5, -0.5), Vector3(0, -1, 0), 10).point.y == pytest.approx(2)
        assert Physics.raycast(Vector3(4.5, 5, -0.5), Vector3(0, -1, 0), 10).point.y == pytest.approx(0)
    finally:
        for go in objects:
            scene.destroy_game_object(go)
        database.delete_asset(str(source))


def test_authored_mesh_import_restores_edited_geometry_with_independent_identity(engine, tmp_path: Path):
    database = engine.get_asset_database()
    registry = AssetRegistry.instance()
    original = tmp_path / "original.obj"
    authored = tmp_path / "edited.inxmesh"
    original.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="ascii")
    original_guid = database.import_asset(str(original)).guid
    try:
        _enable_mesh_read_write(database, original)
        mesh = registry.load_mesh_by_guid(original_guid)
        positions = mesh._particle_sampling_data()["positions"]
        positions[:, 2] = 3
        normals = np.tile(np.array([0, 0, 1], np.float32), (len(positions), 1))
        registry.update_mesh_positions(original_guid, 0, positions, normals=normals)
        source_bytes = mesh.serialize_source()
        authored.write_bytes(source_bytes)
        imported = database.import_asset(str(authored))
        assert imported.resource_type == ResourceType.Mesh
        assert imported.guid != original_guid
        _enable_mesh_read_write(database, authored)
        restored = registry.load_mesh_by_guid(imported.guid)
        assert restored is not mesh
        np.testing.assert_array_equal(restored._particle_sampling_data()["positions"], positions)
        assert restored.serialize_source() == source_bytes
        registry.invalidate_asset(imported.guid)
        reloaded = registry.load_mesh_by_guid(imported.guid)
        assert reloaded is not restored
        assert reloaded.serialize_source() == source_bytes
        registry.update_mesh_positions(original_guid, 0, positions + 5)
        assert reloaded.serialize_source() == source_bytes
        replacement_bytes = mesh.serialize_source()
        authored.write_bytes(replacement_bytes)
        replaced = database.import_asset(str(authored))
        assert replaced.guid == imported.guid
        registry.invalidate_asset(imported.guid)
        assert registry.load_mesh_by_guid(imported.guid).serialize_source() == replacement_bytes
    finally:
        if database.contains_path(str(authored)):
            database.delete_asset(str(authored))
        database.delete_asset(str(original))


def test_authored_mesh_cooked_artifact_validates_and_loads_without_source(engine, tmp_path: Path):
    from infernux.engine.runtime_artifact_catalog import validate_artifact, artifact_source_hash
    from infernux.engine.player_package_native import write_pack, read_entry
    from infernux.engine.game_builder import GameBuilder

    database = engine.get_asset_database()
    registry = AssetRegistry.instance()
    root = Path(database.assets_root).parent
    original = Path(database.assets_root) / "041-cooked-source.obj"
    authored = Path(database.assets_root) / "041-cooked-copy.inxmesh"
    settings = root / "ProjectSettings" / "BuildSettings.json"
    previous_settings = settings.read_bytes() if settings.exists() else None
    settings.parent.mkdir(exist_ok=True)
    settings.write_text('{"scene_guids": []}', encoding="utf-8")
    original.write_text("v 0 0 2\nv 1 0 2\nv 0 1 2\nf 1 2 3\n", encoding="ascii")
    try:
        original_guid = database.import_asset(str(original)).guid
        _enable_mesh_read_write(database, original)
        source_bytes = registry.load_mesh_by_guid(original_guid).serialize_source()
        authored.write_bytes(source_bytes)
        guid = database.import_asset(str(authored)).guid
        _enable_mesh_read_write(database, authored)
        database.flush_derived_index()
        index = json.loads(Path(database.asset_index_path).read_text(encoding="utf-8"))
        entry = next(item for item in index["entries"] if item["guid"] == guid)
        artifact = root / entry["artifact_path"]
        binding = validate_artifact(root, entry, artifact)
        assert binding["source_guid"] == guid
        assert artifact_source_hash(artifact) != "infernux.static-mesh.source"
        assert artifact.read_bytes() != source_bytes
        builder = GameBuilder(str(root), str(tmp_path / "Build"))
        builder.freeze_asset_index_entries([entry])
        builder._runtime_artifact_bindings = {}
        builder._runtime_artifact_source_paths = set()
        staged = tmp_path / "Staged"
        builder._copy_cooked_assets(str(staged))
        builder._stage_library_runtime_artifacts(str(staged))
        assert (staged / entry["artifact_path"]).read_bytes() == artifact.read_bytes()
        assert f"assets/{authored.name}" in builder._runtime_artifact_source_paths
        assert builder._runtime_artifact_bindings[entry["artifact_path"]]["source_guid"] == guid
        assert not (staged / "Assets" / authored.name).exists()
        package = tmp_path / "Content.inxpkg"
        write_pack(((entry["artifact_path"], staged / entry["artifact_path"]),), package)
        assert read_entry(package, entry["artifact_path"]) == artifact.read_bytes()
        authored.unlink()
        registry.invalidate_asset(guid)
        loaded = registry.load_mesh_by_guid(guid)
        assert loaded.serialize_source() == source_bytes
    finally:
        if previous_settings is None:
            settings.unlink(missing_ok=True)
        else:
            settings.write_bytes(previous_settings)
        for source in (authored, original):
            if database.contains_path(str(source)):
                database.delete_asset(str(source))
            source.unlink(missing_ok=True)
            Path(f"{source}.meta").unlink(missing_ok=True)


def test_copying_then_assigning_a_mesh_replays_file_guid_and_renderer_source_together(engine, scene, tmp_path, monkeypatch):
    from infernux.lib import PrimitiveType
    from infernux.engine.interaction import ComponentCommandService, EditorActionJournal, ProjectAssetCommandService, SelectionService
    from infernux.engine.undo import UndoManager
    database, registry = engine.get_asset_database(), AssetRegistry.instance()
    assets = tmp_path/'Assets'
    assets.mkdir()
    original, target = assets/'original.obj', assets/'copy.inxmesh'
    original.write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n',encoding='ascii')
    original_guid = database.import_asset(str(original)).guid
    _enable_mesh_read_write(database,original)
    monkeypatch.setattr(AssetManager,'_asset_database',database)
    previous = UndoManager._instance
    manager = UndoManager(EditorActionJournal())
    files = ProjectAssetCommandService(SelectionService())
    files.configure(str(tmp_path),database)
    components = ComponentCommandService()
    owner = scene.create_game_object('AssignedRenderer')
    renderer = owner.add_component('MeshRenderer')
    renderer.set_primitive_mesh(PrimitiveType.Cube)
    before = renderer.serialize_document()
    try:
        mesh = registry.load_mesh_by_guid(original_guid)
        assert Path(files.save_mesh_copy(mesh,str(target))) == target
        guid = database.get_guid_from_path(str(target))
        assert guid and guid != original_guid
        content = target.read_bytes()
        with pytest.raises(FileExistsError): files.save_mesh_copy(mesh,str(target))
        manager.undo()
        assert not target.exists() and not database.contains_guid(guid)
        manager.redo()
        assert database.get_guid_from_path(str(target)) == guid and target.read_bytes() == content
        _enable_mesh_read_write(database,target)
        assert registry.load_mesh_by_guid(guid).serialize_source() == content
        assert components.assign_mesh_asset(renderer,guid)
        after = renderer.serialize_document()
        assert after['meshAssetGuid'] == guid and not after.get('useInlineMesh',False)
        assert not components.assign_mesh_asset(renderer,guid)
        with pytest.raises(ValueError,match='registered Mesh'):
            components.assign_mesh_asset(renderer,'missing-guid')
        assert renderer.serialize_document() == after and len(manager.action_journal.applied_entries()) == 2
        manager.undo()
        assert renderer.serialize_document() == before
        manager.undo()
        assert not target.exists() and not database.contains_guid(guid)
        manager.redo()
        assert database.get_guid_from_path(str(target)) == guid and target.read_bytes() == content
        manager.redo()
        assert renderer.serialize_document() == after
        occupied = assets/'occupied.inxmesh'
        class ConcurrentTarget:
            def serialize_source(self):
                occupied.write_bytes(b"another author's file")
                return content
        with pytest.raises(RuntimeError): files.save_mesh_copy(ConcurrentTarget(),str(occupied))
        assert occupied.read_bytes() == b"another author's file"
    finally:
        files.shutdown()
        components.shutdown()
        manager.clear()
        UndoManager._instance = previous
        scene.destroy_game_object(owner)
        if database.contains_path(str(target)): database.delete_asset(str(target))
        database.delete_asset(str(original))


def test_audio_import_rejects_mismatched_metadata_resource_type(engine, tmp_path: Path):
    import wave

    asset_db = engine.get_asset_database()
    source = tmp_path / "source_audio.wav"
    with wave.open(str(source), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(8000)
        stream.writeframes(bytes(32))
    meta_path = Path(f"{source}.meta")
    asset_guid = "a" * 32
    meta_path.write_text(
        json.dumps({
            "metadata": {
                "guid": {"type": "string", "value": asset_guid},
                "resource_type": {
                    "type": "enum infernux::ResourceType",
                    "value": "DefaultText",
                },
            },
        }),
        encoding="utf-8",
    )

    try:
        imported = asset_db.import_asset(str(source))
        assert imported, imported.error
        assert imported.guid == asset_guid and imported.resource_type == ResourceType.Audio
        assert asset_db.get_meta_by_guid(asset_guid).get_resource_type() == ResourceType.Audio
        assert json.loads(meta_path.read_text())["metadata"]["resource_type"]["value"] == "Audio"
    finally:
        if asset_db.contains_path(str(source)):
            asset_db.delete_asset(str(source))


def test_effect_group_import_and_reimport_follow_guid_slots_without_authoring_mount_scope(engine, tmp_path):
    database, graph = engine.get_asset_database(), AssetDependencyGraph.instance()
    bloom, tone, group = tmp_path/'Bloom.effect', tmp_path/'Tone.effect', tmp_path/'Group.effectgroup'
    bloom.write_text(json.dumps({'$schema':'infernux.render_effect','feature_type':'infernux.post.bloom',
        'parameters':{},'dependencies':[],'scope':'final'}),encoding='utf-8')
    tone.write_text(json.dumps({'$schema':'infernux.render_effect','feature_type':'infernux.post.tonemapping',
        'parameters':{},'dependencies':[]}),encoding='utf-8')
    try:
        bloom_result, tone_result = database.import_asset(str(bloom)), database.import_asset(str(tone))
        assert bloom_result and tone_result
        assert bloom_result.resource_type == tone_result.resource_type == ResourceType.RenderEffect
        assert database.get_guid_from_path(str(bloom)) == bloom_result.guid
        entry = {'entry_id':'tone','asset':{'guid':'','path_hint':str(tone)},'enabled':True,'overrides':{}}
        group.write_text(json.dumps({'$schema':'infernux.render_effect_group','entries':[entry]}),encoding='utf-8')
        imported = database.import_asset(str(group))
        assert imported and imported.resource_type == ResourceType.RenderEffect
        assert database.contains_path(str(group)) and graph.get_dependencies(imported.guid) == set()
        entry['asset'] = {'guid':tone_result.guid}
        bloom_entry = {'entry_id':'bloom','asset':{'guid':bloom_result.guid},'enabled':True,'overrides':{'intensity':.8}}
        group.write_text(json.dumps({'$schema':'infernux.render_effect_group','entries':[bloom_entry,entry]}),encoding='utf-8')
        assert database.reimport_asset(str(group))
        assert database.get_guid_from_path(str(group)) == imported.guid
        assert set(graph.get_dependencies(imported.guid)) == {bloom_result.guid,tone_result.guid}
    finally:
        for path in (group,tone,bloom):
            if database.contains_path(str(path)): database.delete_asset(str(path))


def test_particle_graph_import_compiles_and_publishes_aot(engine, tmp_path: Path):
    asset_db = engine.get_asset_database()
    source = tmp_path / "Smoke.particlegraph"
    wind_guid = "a" * 32
    collision_guid = "b" * 32
    mesh_guid = "c" * 32
    document = ParticleGraphAsset(stable_id="integration-smoke").to_dict()
    document["emitters"][0]["stages"]["rendering"]["nodes"][1]["properties"][
        "shader"
    ] = "infernux/particle/unlit"
    document["emitters"][0]["data_interfaces"] = [
        VectorField(
            stable_id="wind-field",
            texture=AssetReference(guid=wind_guid),
        ).to_dict(),
        SdfVolume(
            stable_id="collision-field",
            texture=AssetReference(guid=collision_guid),
        ).to_dict(),
    ]
    document["parameters"].append(
        {
            "stable_id": "surface-mesh",
            "name": "Surface Mesh",
            "type": {"value_type": "mesh", "space": "none"},
            "default": {
                "guid": mesh_guid,
                "path_hint": "Assets/Models/Surface.fbx",
            },
                "exposed": True,
                "writable": False,
                "category": "",
            "tooltip": "",
            "attributes": [],
        }
    )
    source.write_text(
        json.dumps(document),
        encoding="utf-8",
    )
    ParticleArtifactRegistry.clear()

    try:
        result = AssetManager.import_asset(str(source), database=asset_db)

        assert result, result.error
        assert result.resource_type == ResourceType.ParticleGraph
        assert asset_db.get_meta_by_path(str(source)).get_resource_type() == ResourceType.ParticleGraph
        artifact = ParticleArtifactRegistry.get(str(source), guid=result.guid)
        assert artifact is not None
        assert ParticleArtifactRegistry.get(str(source)) is artifact
        assert artifact.hir["stable_id"] == "integration-smoke"
        assert Path(artifact.artifact_path).name == f"{result.guid}.inxparticle"
        runtime_artifact = Path(
            asset_db.get_runtime_artifact_path(result.guid, ResourceType.ParticleGraph)
        )
        published_artifact = Path(artifact.artifact_path)
        assert runtime_artifact.samefile(published_artifact)
        assert AssetDependencyGraph.instance().get_dependencies(result.guid) == {
            collision_guid,
            mesh_guid,
            wind_guid,
        }
    finally:
        if asset_db.contains_path(str(source)):
            asset_db.delete_asset(str(source))
        ParticleArtifactRegistry.clear()


def test_particle_graph_native_importer_rejects_obsolete_emitter_lifecycle_schema(
    engine, tmp_path: Path
):
    asset_db = engine.get_asset_database()
    source = tmp_path / "ObsoleteLifecycle.particlegraph"
    document = ParticleGraphAsset(stable_id="obsolete-lifecycle").to_dict()
    document["emitters"][0]["play_on_start"] = False
    source.write_text(json.dumps(document), encoding="utf-8")

    try:
        result = AssetManager.import_asset(str(source), database=asset_db)

        assert not result
        assert result.error_code == AssetMutationErrorCode.IMPORT_FAILED
        assert "missing or unknown fields" in result.error
    finally:
        if asset_db.contains_path(str(source)):
            asset_db.delete_asset(str(source))


def test_particle_graph_native_importer_rejects_separate_emitter_active_state(
    engine, tmp_path: Path
):
    asset_db = engine.get_asset_database()
    source = tmp_path / "SeparateActiveState.particlegraph"
    document = ParticleGraphAsset(stable_id="separate-active-state").to_dict()
    document["emitters"][0]["active"] = True
    source.write_text(json.dumps(document), encoding="utf-8")

    try:
        result = AssetManager.import_asset(str(source), database=asset_db)

        assert not result
        assert result.error_code == AssetMutationErrorCode.IMPORT_FAILED
        assert "missing or unknown fields" in result.error
    finally:
        if asset_db.contains_path(str(source)):
            asset_db.delete_asset(str(source))


def test_particle_script_import_uses_script_resource_and_particle_aot(engine, tmp_path: Path):
    asset_db = engine.get_asset_database()
    source = tmp_path / "Sparks.particle.py"
    source.write_text(
        """from infernux.particle import (
    AssetReference, EmitterSettings, ParticleEmitter, ParticleScript
)

class SparksGraph(ParticleScript):
    stable_id = "integration-sparks"

    class Sparks(ParticleEmitter):
        stable_id = "sparks"
        settings = EmitterSettings()

        def init(self, ctx, particles):
            pass

        def update(self, ctx, particles):
            pass

        def rendering(self, ctx, particles):
            particles.sprite(shader="infernux/particle/unlit")
""",
        encoding="utf-8",
    )
    ParticleArtifactRegistry.clear()

    try:
        result = AssetManager.import_asset(str(source), database=asset_db)

        assert result
        assert result.resource_type == ResourceType.Script
        artifact = ParticleArtifactRegistry.get(str(source), guid=result.guid)
        assert artifact is not None
        assert artifact.source_kind == "script"
        assert artifact.hir["schedule"] == ["sparks"]
    finally:
        if asset_db.contains_path(str(source)):
            asset_db.delete_asset(str(source))
        ParticleArtifactRegistry.clear()


def test_particle_graph_reimport_retires_invalid_generation_and_recovers(engine, tmp_path: Path):
    asset_db = engine.get_asset_database()
    source = tmp_path / "StableSmoke.particlegraph"
    valid = ParticleGraphAsset(stable_id="stable-smoke")
    source.write_text(json.dumps(valid.to_dict()), encoding="utf-8")
    ParticleArtifactRegistry.clear()

    try:
        imported = AssetManager.import_asset(str(source), database=asset_db)
        assert imported, imported.error
        published = ParticleArtifactRegistry.get(str(source), guid=imported.guid)
        assert published is not None

        invalid = valid.to_dict()
        invalid["emitters"][0]["stages"]["rendering"]["nodes"] = []
        invalid["emitters"][0]["stages"]["rendering"]["links"] = []
        source.write_text(json.dumps(invalid), encoding="utf-8")
        result = AssetManager.reimport_asset(str(source), database=asset_db)

        assert not result
        assert result.database_committed is True
        assert result.error_code == AssetMutationErrorCode.RUNTIME_APPLY_FAILED
        assert "mandatory root" in result.error
        assert ParticleArtifactRegistry.get(str(source), guid=imported.guid) is None
        assert asset_db.get_import_error(imported.guid) == result.error

        source.write_text(json.dumps(valid.to_dict()), encoding="utf-8")
        repaired = AssetManager.reimport_asset(str(source), database=asset_db)
        assert repaired, repaired.error
        assert repaired.guid == imported.guid
        assert ParticleArtifactRegistry.get(str(source), guid=imported.guid) is not None
        assert not asset_db.get_import_error(imported.guid)
    finally:
        if asset_db.contains_path(str(source)):
            asset_db.delete_asset(str(source))
        ParticleArtifactRegistry.clear()


def test_vector_field_import_exposes_immutable_volume_generations(engine, tmp_path: Path):
    asset_db = engine.get_asset_database()
    source = tmp_path / "Wind.inxvfield"

    def document(vectors):
        return {
            "$schema": "infernux.vector_field",
            "dimensions": [2, 1, 1],
            "storage_order": "x_fastest",
            "bake_basis": [
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
            ],
            "vectors": vectors,
        }

    source.write_text(json.dumps(document([[1, 2, 3], [-4, 5.5, 6]])), encoding="utf-8")
    registry = AssetRegistry.instance()

    try:
        result = AssetManager.import_asset(str(source), database=asset_db)
        assert result, result.error
        assert result.resource_type == ResourceType.Texture

        texture = registry.load_texture_by_guid(result.guid)
        assert texture is not None
        assert texture.dimension == "3d"
        assert texture.pixel_format == "rgba16_float"
        assert texture.pixel_depth == 1
        initial_generation = texture.generation
        assert initial_generation > 0
        assert tuple(texture.bake_basis) == tuple(document([])["bake_basis"])
        np.testing.assert_allclose(texture.value_min[:3], (-4.0, 2.0, 3.0))
        np.testing.assert_allclose(texture.value_max[:3], (1.0, 5.5, 6.0))

        assert not hasattr(texture, "volume_array")

        source.write_text(json.dumps(document([[7, 8, 9], [10, 11, 12]])), encoding="utf-8")
        reimported = AssetManager.reimport_asset(str(source), database=asset_db)
        assert reimported, reimported.error

        assert texture.generation == initial_generation + 1
        np.testing.assert_allclose(texture.value_min[:3], (7.0, 8.0, 9.0))
        np.testing.assert_allclose(texture.value_max[:3], (10.0, 11.0, 12.0))
    finally:
        if "result" in locals() and result.guid:
            registry.remove_asset(result.guid)
        if asset_db.contains_path(str(source)):
            asset_db.delete_asset(str(source))


def test_signed_distance_field_import_exposes_immutable_volume_generations(engine, tmp_path: Path):
    asset_db = engine.get_asset_database()
    source = tmp_path / "Collider.inxsdf"

    def document(distances):
        return {
            "$schema": "infernux.sdf",
            "dimensions": [2, 1, 1],
            "storage_order": "x_fastest",
            "distance_unit": "field",
            "bake_basis": [
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
            ],
            "distances": distances,
        }

    source.write_text(json.dumps(document([-0.25, 0.75])), encoding="utf-8")
    registry = AssetRegistry.instance()

    try:
        result = AssetManager.import_asset(str(source), database=asset_db)
        assert result, result.error
        assert result.resource_type == ResourceType.Texture

        texture = registry.load_texture_by_guid(result.guid)
        assert texture is not None
        assert texture.dimension == "3d"
        assert texture.semantic == "signed_distance_field"
        assert texture.pixel_format == "rgba16_float"
        assert texture.pixel_depth == 1
        initial_generation = texture.generation
        assert initial_generation > 0
        assert tuple(texture.bake_basis) == tuple(document([])["bake_basis"])
        assert texture.value_min[0] == pytest.approx(-0.25)
        assert texture.value_max[0] == pytest.approx(0.75)

        assert not hasattr(texture, "volume_array")

        source.write_text(json.dumps(document([-0.5, 1.25])), encoding="utf-8")
        reimported = AssetManager.reimport_asset(str(source), database=asset_db)
        assert reimported, reimported.error

        assert texture.generation == initial_generation + 1
        assert texture.value_min[0] == pytest.approx(-0.5)
        assert texture.value_max[0] == pytest.approx(1.25)
    finally:
        if "result" in locals() and result.guid:
            registry.remove_asset(result.guid)
        if asset_db.contains_path(str(source)):
            asset_db.delete_asset(str(source))


def test_asset_database_never_indexes_python_bytecode_or_cache_paths(engine):
    asset_db = engine.get_asset_database()
    fixture = Path(asset_db.assets_root) / "python-bytecode-ignore-fixture"
    cache = fixture / "__pycache__"
    similarly_named = fixture / "my__pycache__data"
    cache.mkdir(parents=True, exist_ok=True)
    similarly_named.mkdir(parents=True, exist_ok=True)
    cached_bytecode = cache / "Controller.cpython-312.pyc"
    top_level_bytecode = fixture / "Legacy.PYC"
    control = similarly_named / "control.txt"
    cached_bytecode.write_bytes(b"not real bytecode")
    top_level_bytecode.write_bytes(b"not real bytecode")
    control.write_text("import me", encoding="utf-8")

    try:
        asset_db.refresh()

        assert asset_db.contains_path(str(cached_bytecode)) is False
        assert asset_db.contains_path(str(top_level_bytecode)) is False
        assert asset_db.get_guid_from_path(str(cached_bytecode)) == ""
        assert asset_db.get_guid_from_path(str(top_level_bytecode)) == ""
        assert not Path(f"{cached_bytecode}.meta").exists()
        assert not Path(f"{top_level_bytecode}.meta").exists()
        assert cached_bytecode not in {Path(path) for path in asset_db.last_refresh_imported_paths}
        assert top_level_bytecode not in {Path(path) for path in asset_db.last_refresh_imported_paths}

        assert asset_db.contains_path(str(control)) is True
        assert asset_db.get_guid_from_path(str(control))

        explicit = asset_db.import_asset(str(top_level_bytecode))
        assert not explicit
        assert explicit.error_code == AssetMutationErrorCode.UNSUPPORTED_TYPE
        assert not Path(f"{top_level_bytecode}.meta").exists()
    finally:
        if asset_db.contains_path(str(control)):
            asset_db.delete_asset(str(control))
        shutil.rmtree(fixture, ignore_errors=True)
        asset_db.refresh()


def test_dependency_graph_separates_asset_and_runtime_domains():
    graph = AssetDependencyGraph.instance()
    asset_user = "test-asset-user"
    runtime_user = "test-runtime-user"
    dependency = "test-shared-dependency"
    generation = graph.asset_generation

    for legacy_name in ("add_dependency", "remove_dependency", "clear_dependencies_of", "set_dependencies"):
        assert not hasattr(graph, legacy_name)

    try:
        graph.add_asset_dependency(asset_user, dependency)
        assert graph.asset_generation == generation + 1
        graph.add_runtime_dependency(runtime_user, dependency)
        assert graph.has_dependency(asset_user, dependency)
        assert graph.has_dependency(runtime_user, dependency)
        assert {asset_user, runtime_user} <= set(graph.get_dependents(dependency))

        graph.clear_asset_dependencies_of(asset_user)
        assert not graph.has_dependency(asset_user, dependency)
        assert graph.has_dependency(runtime_user, dependency)
        assert set(graph.get_dependents(dependency)) == {runtime_user}

        with pytest.raises(ValueError, match="cannot depend on itself"):
            graph.add_runtime_dependency(runtime_user, runtime_user)
    finally:
        graph.clear_asset_dependencies_of(asset_user)
        graph.clear_runtime_dependencies_of(runtime_user)


def test_asset_database_import_reimport_move_and_delete_keep_one_guid_and_catalog(engine, tmp_path):
    database = engine.get_asset_database()
    source = tmp_path / 'canonical_asset.txt'
    source.write_text('first',encoding='utf-8')
    imported = database.import_asset(str(source))
    assert imported
    guid = imported.guid
    assert database.get_guid_from_path(str(source)) == guid
    assert Path(database.get_path_from_guid(guid)).resolve() == source.resolve()
    assert database.get_meta_by_path(str(source)).get_guid() == guid
    entry = next(item for item in database.get_directory_catalog(str(tmp_path)) if item['guid'] == guid)
    assert Path(entry['path']).resolve() == source.resolve()
    assert entry['name'] == source.name and entry['size'] == len('first')
    assert database.catalog_generation == database.query_generation
    source.write_text('second',encoding='utf-8')
    assert database.reimport_asset(str(source)) and database.get_guid_from_path(str(source)) == guid
    unregistered = tmp_path / 'unregistered.txt'
    unregistered.write_text('content',encoding='utf-8')
    failed = database.reimport_asset(str(unregistered))
    assert not failed and failed.error_code == AssetMutationErrorCode.NOT_FOUND and failed.error
    moved = tmp_path / 'canonical_asset_moved.txt'
    source.replace(moved)
    assert database.move_asset(str(source),str(moved))
    assert database.get_guid_from_path(str(moved)) == guid and not database.contains_path(str(source))
    assert next(item for item in database.get_directory_catalog(str(tmp_path)) if item['guid'] == guid)['name'] == moved.name
    moved.unlink()
    assert database.delete_asset(str(moved))
    assert not database.contains_guid(guid) and not Path(str(moved)+'.meta').exists()
    assert all(item['guid'] != guid for item in database.get_directory_catalog(str(tmp_path)))


def test_asset_database_does_not_expose_legacy_resource_crud(engine):
    asset_db = engine.get_asset_database()
    for name in (
        "register_resource",
        "modify_resource",
        "delete_resource",
        "move_resource",
        "get_all_resource_guids",
        "on_asset_created",
        "on_asset_modified",
        "on_asset_deleted",
        "on_asset_moved",
    ):
        assert not hasattr(asset_db, name)


def test_asset_database_moves_registered_assets_as_one_published_batch(engine, tmp_path: Path):
    asset_db = engine.get_asset_database()
    source_a = tmp_path / "batch-a.txt"
    source_b = tmp_path / "batch-b.txt"
    destination = tmp_path / "Moved"
    destination.mkdir()
    source_a.write_text("a", encoding="utf-8")
    source_b.write_text("b", encoding="utf-8")
    imported_a = asset_db.import_asset(str(source_a))
    imported_b = asset_db.import_asset(str(source_b))
    assert imported_a and imported_b
    generation_before = asset_db.query_generation
    moved_a = destination / source_a.name
    moved_b = destination / source_b.name
    source_a.replace(moved_a)
    source_b.replace(moved_b)

    results = asset_db.move_assets_batch(
        [(str(source_a), str(moved_a)), (str(source_b), str(moved_b))]
    )

    assert len(results) == 2
    assert all(results)
    assert asset_db.query_generation == generation_before + 1
    assert asset_db.get_guid_from_path(str(moved_a)) == imported_a.guid
    assert asset_db.get_guid_from_path(str(moved_b)) == imported_b.guid
    assert not asset_db.contains_path(str(source_a))
    assert not asset_db.contains_path(str(source_b))

    moved_a.replace(source_a)
    moved_b.replace(source_b)
    restored = asset_db.move_assets_batch(
        [(str(moved_a), str(source_a)), (str(moved_b), str(source_b))]
    )
    assert len(restored) == 2 and all(restored)
    assert asset_db.delete_asset(str(source_a))
    assert asset_db.delete_asset(str(source_b))


def test_asset_database_batch_rejects_destination_guid_collision(engine, tmp_path: Path):
    asset_db = engine.get_asset_database()
    source = tmp_path / "source.txt"
    occupied = tmp_path / "occupied.txt"
    source.write_text("source", encoding="utf-8")
    occupied.write_text("occupied", encoding="utf-8")
    source_result = asset_db.import_asset(str(source))
    occupied_result = asset_db.import_asset(str(occupied))
    assert source_result and occupied_result
    generation_before = asset_db.query_generation

    results = asset_db.move_assets_batch([(str(source), str(occupied))])

    assert len(results) == 1
    assert not results[0]
    assert asset_db.query_generation == generation_before
    assert asset_db.get_guid_from_path(str(source)) == source_result.guid
    assert asset_db.get_guid_from_path(str(occupied)) == occupied_result.guid
    assert asset_db.delete_asset(str(source))
    assert asset_db.delete_asset(str(occupied))


def test_project_directory_relocation_is_one_editor_and_catalog_transaction(
    engine, tmp_path: Path
):
    from infernux.engine.interaction import (
        AssetMutationKind,
        AssetMutationService,
        DocumentRegistry,
        SelectionService,
        SelectionTarget,
    )
    from infernux.engine.ui import project_file_ops

    asset_db = engine.get_asset_database()
    source_dir = tmp_path / "Source"
    destination_dir = tmp_path / "Destination"
    source_dir.mkdir()
    source_a = source_dir / "A.txt"
    source_b = source_dir / "B.txt"
    source_a.write_text("a", encoding="utf-8")
    source_b.write_text("b", encoding="utf-8")
    imported_a = asset_db.import_asset(str(source_a))
    imported_b = asset_db.import_asset(str(source_b))
    assert imported_a and imported_b

    selection = SelectionService()
    selection.select(
        SelectionTarget.asset(imported_a.guid),
        owner_id="project",
        record_history=False,
    )
    mutations = AssetMutationService(DocumentRegistry(), selection)
    published = []
    mutations.add_observer(published.append)
    generation_before = asset_db.query_generation
    moved_a = destination_dir / source_a.name
    moved_b = destination_dir / source_b.name

    try:
        result = project_file_ops.move_path(
            str(source_dir),
            str(destination_dir),
            asset_db,
            origin="user",
            operation_id="directory-transaction",
        )

        assert same_path(result, str(destination_dir))
        assert asset_db.query_generation == generation_before + 1
        assert asset_db.get_guid_from_path(str(moved_a)) == imported_a.guid
        assert asset_db.get_guid_from_path(str(moved_b)) == imported_b.guid
        assert selection.snapshot.primary == SelectionTarget.asset(imported_a.guid)
        assert len(published) == 1
        assert published[0].operation_id == "directory-transaction"
        # Directory selection needs its own path relocation in the same
        # publication. Files retain their catalog GUIDs; folders have none.
        assert len(published[0].changes) == 3
        moved = {change.mutation.guid: change.mutation for change in published[0].changes}
        assert set(moved) == {imported_a.guid, imported_b.guid, ""}
        for guid, source, destination in (
            (imported_a.guid, source_a, moved_a),
            (imported_b.guid, source_b, moved_b),
            ("", source_dir, destination_dir),
        ):
            mutation = moved[guid]
            assert mutation.kind is AssetMutationKind.MOVED
            assert same_path(mutation.source_path, str(source))
            assert same_path(mutation.destination_path, str(destination))
            assert mutation.operation_id == "directory-transaction"
        assert Path(f"{moved_a}.meta").is_file()
        assert Path(f"{moved_b}.meta").is_file()
        assert not list(destination_dir.rglob("*.meta.meta"))
    finally:
        mutations.shutdown()
        for path in (moved_a, moved_b, source_a, source_b):
            if asset_db.contains_path(str(path)):
                asset_db.delete_asset(str(path))


def test_project_shader_move_preserves_material_guid_reference_without_rewrite(
    engine, tmp_path: Path
):
    from infernux.engine.ui import project_file_ops

    database = engine.get_asset_database()
    graph = AssetDependencyGraph.instance()
    source_dir = tmp_path / "Shaders"
    destination_dir = tmp_path / "Rendering"
    source_dir.mkdir()
    destination_dir.mkdir()
    vertex = source_dir / "surface.vert"
    fragment = source_dir / "surface.frag"
    material = tmp_path / "Surface.mat"
    vertex.write_text("void main() {}", encoding="utf-8")
    fragment.write_text("void main() {}", encoding="utf-8")
    vertex_guid = database.import_asset(str(vertex)).guid
    fragment_guid = database.import_asset(str(fragment)).guid
    assert vertex_guid and fragment_guid
    document = json.loads(InxMaterial.create_default_lit().serialize())
    document["shaders"] = {
        "vertex": {"guid": vertex_guid, "shader_id": "surface-vertex"},
        "fragment": {"guid": fragment_guid, "shader_id": "surface-fragment"},
    }
    original = json.dumps(document)
    material.write_text(original, encoding="utf-8")
    material_guid = database.import_asset(str(material)).guid
    assert material_guid
    destination = destination_dir / fragment.name

    try:
        result = project_file_ops.move_path(
            str(fragment), str(destination), database,
            origin="user", operation_id="shader-guid-relocation",
        )

        assert same_path(result, str(destination))
        assert material.read_text(encoding="utf-8") == original
        assert database.get_guid_from_path(str(destination)) == fragment_guid
        assert fragment_guid in set(graph.get_dependencies(material_guid))
    finally:
        for path in (material, fragment, destination, vertex):
            if database.contains_path(str(path)):
                database.delete_asset(str(path))
            path.unlink(missing_ok=True)
            Path(f"{path}.meta").unlink(missing_ok=True)


def test_metadata_creation_uses_the_submitted_source_bytes(engine, tmp_path: Path):
    asset_db = engine.get_asset_database()
    text = tmp_path / "metadata-source.txt"
    texture = tmp_path / "metadata-source.ppm"
    text_bytes = b"first\r\nsecond\r\n"
    texture_bytes = b"P6\n2 1\n255\n" + bytes((255, 0, 0, 0, 255, 0))
    text.write_bytes(text_bytes)
    texture.write_bytes(texture_bytes)

    try:
        text_guid = asset_db.import_asset(str(text)).guid
        texture_guid = asset_db.import_asset(str(texture)).guid
        assert text_guid and texture_guid

        text_meta = asset_db.get_meta_by_guid(text_guid)
        texture_meta = asset_db.get_meta_by_guid(texture_guid)
        text_document = text_meta.serialize_document()
        texture_document = texture_meta.serialize_document()
        assert "file_size" not in text_document["metadata"]
        # Exact FNV-1a of the submitted CRLF text and binary PPM, without a sentinel byte.
        assert text_meta.get_string("content_hash") == "881b38a0535ac931"
        assert texture_meta.get_string("content_hash") == "b344b3ef838aa770"
        assert texture_document["metadata"]["file_size"] == {
            "type": "size_t",
            "value": len(texture_bytes),
        }
        assert texture_meta.get_int("width") == 2
        assert texture_meta.get_int("height") == 1
        assert texture_meta.get_int("channels") == 3
        assert texture_meta.get_string("source_container") == "PPM"
        assert texture_meta.get_string("texture_format") == "auto"
    finally:
        for path in (text, texture):
            if asset_db.contains_path(str(path)):
                asset_db.delete_asset(str(path))
            path.unlink(missing_ok=True)
            Path(f"{path}.meta").unlink(missing_ok=True)


def test_material_import_artifact_commits_metadata_and_dependencies_atomically(
    engine, tmp_path: Path
):
    asset_db = engine.get_asset_database()
    graph = AssetDependencyGraph.instance()
    vertex = tmp_path / "artifact.vert"
    fragment = tmp_path / "artifact.frag"
    material = tmp_path / "artifact.mat"
    vertex.write_text("void main() {}", encoding="utf-8")
    fragment.write_text("void main() {}", encoding="utf-8")
    vertex_guid = asset_db.import_asset(str(vertex)).guid
    fragment_guid = asset_db.import_asset(str(fragment)).guid
    assert vertex_guid and fragment_guid

    def write_material(shader_paths: list[tuple[Path, str]]) -> None:
        document = json.loads(InxMaterial.create_default_lit().serialize())
        if shader_paths:
            document["shaders"]["vertex"] = {
                "guid": shader_paths[0][1],
                "shader_id": "artifact-vertex",
                "path_hint": str(shader_paths[0][0]),
            }
        if len(shader_paths) > 1:
            document["shaders"]["fragment"] = {
                "guid": shader_paths[1][1],
                "shader_id": "artifact-fragment",
                "path_hint": str(shader_paths[1][0]),
            }
        material.write_text(json.dumps(document), encoding="utf-8")

    try:
        material.write_text("{ invalid first import", encoding="utf-8")
        failed_import = asset_db.import_asset(str(material))
        assert not failed_import
        assert failed_import.error_code == AssetMutationErrorCode.IMPORT_FAILED
        assert failed_import.database_committed is True
        assert failed_import.error
        assert asset_db.contains_path(str(material))
        assert asset_db.get_import_error(failed_import.guid) == failed_import.error

        write_material([(vertex, vertex_guid), (fragment, fragment_guid)])
        material_guid = asset_db.import_asset(str(material)).guid
        assert material_guid == failed_import.guid
        assert set(graph.get_dependencies(material_guid)) == {
            vertex_guid,
            fragment_guid,
        }
        metadata_before = asset_db.get_meta_by_guid(material_guid).serialize_document()
        generation_before = asset_db.query_generation

        material.write_text("{ invalid material", encoding="utf-8")
        assert not asset_db.reimport_asset(str(material))
        assert asset_db.query_generation > generation_before
        assert asset_db.get_import_error(material_guid)
        assert set(graph.get_dependencies(material_guid)) == {
            vertex_guid,
            fragment_guid,
        }
        assert (
            asset_db.get_meta_by_guid(material_guid).serialize_document()
            == metadata_before
        )

        write_material([(vertex, vertex_guid)])
        assert asset_db.reimport_asset(str(material))
        default_fragment = json.loads(InxMaterial.create_default_lit().serialize())["shaders"]["fragment"]["guid"]
        assert default_fragment and default_fragment != fragment_guid
        assert set(graph.get_dependencies(material_guid)) == {vertex_guid, default_fragment}
    finally:
        if asset_db.contains_path(str(material)):
            asset_db.delete_asset(str(material))
        asset_db.delete_asset(str(vertex))
        asset_db.delete_asset(str(fragment))


def test_asset_database_rejects_worker_thread_mutation(engine, tmp_path: Path):
    asset_db = engine.get_asset_database()
    source = tmp_path / "worker.txt"
    source.write_text("content", encoding="utf-8")
    errors = []

    def mutate():
        try:
            asset_db.import_asset(str(source))
        except RuntimeError as exc:
            errors.append(str(exc))

    worker = threading.Thread(target=mutate)
    worker.start()
    worker.join()

    assert len(errors) == 1
    assert "owner thread" in errors[0]
    assert not asset_db.contains_path(str(source))


def test_asset_database_publishes_concurrent_reader_snapshots(engine, tmp_path: Path):
    asset_db = engine.get_asset_database()
    stable_path = tmp_path / "stable-reader.txt"
    stable_path.write_text("stable", encoding="utf-8")
    stable_guid = asset_db.import_asset(str(stable_path)).guid
    initial_generation = asset_db.query_generation

    start = threading.Event()
    stop = threading.Event()
    errors: list[str] = []

    def read_snapshots():
        start.wait()
        try:
            while not stop.is_set():
                assert asset_db.contains_guid(stable_guid)
                assert asset_db.contains_path(str(stable_path))
                assert asset_db.get_guid_from_path(str(stable_path)) == stable_guid
                assert asset_db.get_path_from_guid(stable_guid)
                meta = asset_db.get_meta_by_guid(stable_guid)
                assert meta is not None and meta.get_guid() == stable_guid
                assert stable_guid in asset_db.get_all_guids()
                assert any(
                    entry["guid"] == stable_guid
                    for entry in asset_db.get_directory_catalog(str(tmp_path))
                )
                assert asset_db.asset_count >= 1
        except BaseException as exc:
            errors.append(repr(exc))
            stop.set()

    readers = [threading.Thread(target=read_snapshots) for _ in range(4)]
    for reader in readers:
        reader.start()

    start.set()
    for index in range(32):
        transient = tmp_path / f"transient-{index}.txt"
        transient.write_text(str(index), encoding="utf-8")
        transient_guid = asset_db.import_asset(str(transient)).guid
        assert transient_guid
        assert asset_db.delete_asset(str(transient))
        transient.unlink()

    stop.set()
    for reader in readers:
        reader.join(timeout=5)
        assert not reader.is_alive()

    assert errors == []
    assert asset_db.query_generation >= initial_generation + 64
    assert asset_db.asset_count == len(asset_db.get_all_guids())

    retained_meta = asset_db.get_meta_by_guid(stable_guid)
    assert retained_meta is not None
    assert asset_db.delete_asset(str(stable_path))
    assert asset_db.get_meta_by_guid(stable_guid) is None
    assert retained_meta.get_guid() == stable_guid


@pytest.mark.skipif(os.name != "nt", reason="Windows short-path normalization regression")
def test_delete_removes_reverse_mapping_after_short_path_source_disappears(engine, tmp_path: Path):
    import ctypes

    asset_db = engine.get_asset_database()
    source = tmp_path / "short-path-delete-regression.txt"
    source.write_text("short path", encoding="utf-8")

    buffer = ctypes.create_unicode_buffer(32768)
    length = ctypes.windll.kernel32.GetShortPathNameW(str(source), buffer, len(buffer))
    if not length or buffer.value == str(source):
        pytest.skip("8.3 short paths are unavailable on this volume")

    result = asset_db.import_asset(buffer.value)
    assert result, result.error
    guid = result.guid
    assert guid
    assert asset_db.get_guid_from_path(str(source)) == guid
    sidecar = Path(str(source) + ".meta")
    assert sidecar.is_file()
    source.write_text("updated through the short alias", encoding="utf-8")
    reimported = asset_db.reimport_asset(buffer.value)
    assert reimported and reimported.guid == guid, reimported.error

    source.unlink()
    assert asset_db.delete_asset(str(source))
    assert not sidecar.exists()
    assert not asset_db.contains_guid(guid)
    assert not asset_db.contains_path(str(source))
    assert all(entry["guid"] != guid for entry in asset_db.get_directory_catalog(str(tmp_path)))

    model = tmp_path / "short-path-model-apply-regression.obj"
    model.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="ascii")
    assert ctypes.windll.kernel32.GetShortPathNameW(str(model), buffer, len(buffer))
    imported = asset_db.import_asset(buffer.value)
    assert imported, imported.error
    asset_db.begin_model_reimport(buffer.value, {})
    deadline = time.monotonic() + 10
    applied = None
    while applied is None:
        assert time.monotonic() < deadline
        applied = asset_db.try_commit_model_reimport()
        time.sleep(.001)
    assert applied and applied.guid == imported.guid, applied.error
    assert Path(str(model) + ".meta").is_file()
    moved = model.with_name("short-path-relocated-model-regression.obj")
    model.rename(moved)
    assert ctypes.windll.kernel32.GetShortPathNameW(str(moved), buffer, len(buffer))
    relocated = asset_db.move_asset(str(model), buffer.value)
    assert relocated and relocated.guid == imported.guid, relocated.error
    assert not Path(str(model) + ".meta").exists()
    assert Path(str(moved) + ".meta").is_file()
    assert asset_db.delete_asset(buffer.value)
    assert not Path(str(moved) + ".meta").exists()


def test_refresh_builds_import_artifacts_only_on_workers(engine):
    asset_db = engine.get_asset_database()
    graph = AssetDependencyGraph.instance()
    fixture = Path(asset_db.assets_root) / "worker-import-artifact-fixture"
    fixture.mkdir(parents=True, exist_ok=True)
    vertex = fixture / "worker.vert"
    fragment = fixture / "worker.frag"
    material = fixture / "worker.mat"
    model = fixture / "worker.obj"
    vertex.write_text("void main() {}", encoding="utf-8")
    fragment.write_text("void main() {}", encoding="utf-8")
    vertex_guid = asset_db.import_asset(str(vertex)).guid
    fragment_guid = asset_db.import_asset(str(fragment)).guid
    assert vertex_guid and fragment_guid
    material_document = json.loads(InxMaterial.create_default_lit().serialize())
    vertex_shader_id = asset_db.get_meta_by_path(str(vertex)).get_string("shader_id")
    fragment_shader_id = asset_db.get_meta_by_path(str(fragment)).get_string(
        "shader_id"
    )
    material_document["shaders"] = {
        "vertex": {
            "guid": vertex_guid,
            "shader_id": vertex_shader_id,
            "path_hint": str(vertex),
        },
        "fragment": {
            "guid": fragment_guid,
            "shader_id": fragment_shader_id,
            "path_hint": str(fragment),
        },
    }
    material.write_text(json.dumps(material_document), encoding="utf-8")
    model.write_text(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
        encoding="ascii",
    )

    paths = (vertex, fragment, material, model)
    try:
        vertex.write_text("void main() { /* refreshed */ }", encoding="utf-8")
        fragment.write_text("void main() { /* refreshed */ }", encoding="utf-8")
        asset_db.refresh()
        assert asset_db.last_refresh_metadata_task_count >= len(paths)
        assert (
            asset_db.last_refresh_worker_metadata_count
            == asset_db.last_refresh_metadata_task_count
        )
        assert asset_db.last_refresh_index_build_on_worker is True
        assert asset_db.last_refresh_importer_task_count >= len(paths)
        assert (
            asset_db.last_refresh_worker_importer_count
            == asset_db.last_refresh_importer_task_count
        )
        assert set(paths).issubset(
            {Path(path) for path in asset_db.last_refresh_imported_paths}
        )

        material_guid = asset_db.get_guid_from_path(str(material))
        assert set(graph.get_dependencies(material_guid)) == {
            vertex_guid,
            fragment_guid,
        }
        model_meta = asset_db.get_meta_by_path(str(model))
        assert model_meta.get_int("mesh_count") == 1
        assert model_meta.get_int("vertex_count") == 3
        assert model_meta.get_int("index_count") == 3
        assert model_meta.get_int("material_slot_count") == 1
        assert model_meta.get_int("bone_count") == 0
        assert model_meta.get_int("animation_count") == 0
    finally:
        for path in paths:
            if asset_db.contains_path(str(path)):
                asset_db.delete_asset(str(path))
            path.unlink(missing_ok=True)
            Path(f"{path}.meta").unlink(missing_ok=True)
        fixture.rmdir()
        asset_db.refresh()


def test_asset_index_reuses_unchanged_assets_and_recovers_from_corruption(engine):
    asset_db = engine.get_asset_database()
    assert Path(asset_db.assets_root).name == "Assets"
    assert Path(asset_db.assets_root).parent.resolve() == Path(asset_db.project_root).resolve()
    fixture_root = Path(asset_db.assets_root) / "asset-index-fixture"
    fixture_root.mkdir(parents=True, exist_ok=True)
    paths = [fixture_root / f"asset-{index}.txt" for index in range(16)]
    for index, path in enumerate(paths):
        path.write_text(f"initial-{index}", encoding="utf-8")

    try:
        asset_db.refresh()
        assert asset_db.last_refresh_scan_on_worker is True
        assert asset_db.last_refresh_query_build_on_worker is True
        assert asset_db.last_refresh_query_build_ms >= 0.0
        assert asset_db.last_refresh_owner_merge_slice_count >= 3
        assert asset_db.last_refresh_owner_merge_max_slice_ms >= 0.0
        assert asset_db.last_refresh_scanned_count >= len(paths)
        assert asset_db.last_refresh_scan_ms >= 0.0
        assert asset_db.last_refresh_commit_ms >= 0.0
        original_guids = {path: asset_db.get_guid_from_path(str(path)) for path in paths}
        assert all(original_guids.values())
        assert asset_db.last_refresh_imported_count >= len(paths)

        index_path = Path(asset_db.asset_index_path)
        index_document = json.loads(index_path.read_text(encoding="utf-8"))
        assert set(index_document) == {"project_root", "import_revision", "scan_roots", "entries"}

        query_generation = asset_db.query_generation
        catalog_generation = asset_db.catalog_generation
        asset_db.refresh()
        assert asset_db.last_refresh_reused_count >= len(paths)
        assert asset_db.last_refresh_imported_paths == []
        assert asset_db.query_generation == query_generation
        assert asset_db.catalog_generation == catalog_generation
        assert asset_db.last_refresh_restore_ms == 0.0
        assert asset_db.last_refresh_import_ms == 0.0
        assert asset_db.last_refresh_index_build_ms == 0.0
        assert asset_db.last_refresh_index_save_ms == 0.0
        assert asset_db.last_refresh_publish_ms == 0.0
        assert {path: asset_db.get_guid_from_path(str(path)) for path in paths} == original_guids

        changed_meta = Path(f"{paths[3]}.meta")
        changed_meta.write_text(
            changed_meta.read_text(encoding="utf-8") + "\n ",
            encoding="utf-8",
        )
        asset_db.refresh()
        assert asset_db.last_refresh_imported_count >= 1
        assert asset_db.last_refresh_reused_count >= len(paths) - 1
        assert asset_db.get_guid_from_path(str(paths[3])) == original_guids[paths[3]]

        paths[5].write_text("changed-content-with-a-different-size", encoding="utf-8")
        asset_db.refresh()
        assert asset_db.last_refresh_imported_count >= 1
        assert asset_db.last_refresh_reused_count >= len(paths) - 1
        assert asset_db.get_guid_from_path(str(paths[5])) == original_guids[paths[5]]

        legacy = json.loads(index_path.read_text(encoding="utf-8"))
        del legacy["import_revision"]
        index_path.write_text(json.dumps(legacy), encoding="utf-8")
        asset_db.refresh()
        assert asset_db.last_refresh_imported_count >= len(paths)
        assert {path: asset_db.get_guid_from_path(str(path)) for path in paths} == original_guids
        rebuilt = json.loads(index_path.read_text(encoding="utf-8"))
        assert set(rebuilt) == {"project_root", "import_revision", "scan_roots", "entries"}
    finally:
        for path in paths:
            path.unlink(missing_ok=True)
            Path(f"{path}.meta").unlink(missing_ok=True)
        fixture_root.rmdir()
        asset_db.refresh()


def test_async_refresh_hides_prepared_state_until_worker_import_finalize(
    engine, tmp_path: Path
):
    asset_db = engine.get_asset_database()
    asset_db.refresh()
    fixture = Path(asset_db.assets_root) / "pending-import-visibility"
    fixture.mkdir(parents=True, exist_ok=True)
    model = fixture / "pending.obj"
    sidecar = Path(f"{model}.meta")
    model.write_text(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
        encoding="ascii",
    )
    blocked_mutation = tmp_path / "blocked-during-import.txt"
    blocked_mutation.write_text("blocked", encoding="utf-8")
    generation_before = asset_db.query_generation
    count_before = asset_db.asset_count

    try:
        asset_db.begin_refresh()
        with pytest.raises(RuntimeError, match="already pending"):
            asset_db.begin_refresh()
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            assert asset_db.try_commit_refresh() is False
            if sidecar.is_file() and asset_db.last_refresh_importer_task_count > 0:
                break
            time.sleep(0.001)
        else:
            pytest.fail("refresh never entered its worker importer phase")

        assert asset_db.refresh_pending is True
        assert asset_db.query_generation == generation_before
        assert asset_db.asset_count == count_before
        assert asset_db.contains_path(str(model)) is False
        assert asset_db.get_meta_by_path(str(model)) is None
        # Author identity is elected before import; the live catalog and
        # runtime payload remain hidden until the complete refresh publishes.
        prepared_guid = json.loads(sidecar.read_text())["metadata"]["guid"]["value"]
        assert prepared_guid
        with pytest.raises(RuntimeError, match="refresh commit is pending"):
            asset_db.import_asset(str(blocked_mutation))

        while time.monotonic() < deadline:
            if asset_db.try_commit_refresh():
                break
            time.sleep(0.001)
        else:
            pytest.fail("worker importer phase did not finalize")

        assert asset_db.refresh_pending is False
        assert asset_db.query_generation > generation_before
        assert asset_db.asset_count == count_before + 1
        assert asset_db.contains_path(str(model)) is True
        assert asset_db.get_meta_by_path(str(model)).get_int("mesh_count") == 1
        assert asset_db.get_guid_from_path(str(model)) == prepared_guid
        assert Path(f"{model}.meta").is_file()
        assert asset_db.last_refresh_scan_on_worker is True
        assert asset_db.last_refresh_query_build_on_worker is True
        with pytest.raises(RuntimeError, match="no pending refresh"):
            asset_db.complete_pending_refresh()
        asset_db.begin_refresh()
        assert asset_db.refresh_pending is True
        asset_db.complete_pending_refresh()
        assert asset_db.refresh_pending is False
        assert asset_db.last_refresh_scan_on_worker is True
        if asset_db.last_refresh_imported_count:
            assert asset_db.last_refresh_query_build_on_worker is True
    finally:
        if asset_db.refresh_pending:
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline and not asset_db.try_commit_refresh():
                time.sleep(0.001)
        if asset_db.contains_path(str(model)):
            asset_db.delete_asset(str(model))
        model.unlink(missing_ok=True)
        Path(f"{model}.meta").unlink(missing_ok=True)
        fixture.rmdir()
        asset_db.refresh()


def test_asset_database_restarts_async_scan_after_owner_mutation(engine):
    asset_db = engine.get_asset_database()
    fixture = Path(asset_db.assets_root) / "owner-mutation-refresh"
    fixture.mkdir(parents=True, exist_ok=True)
    mutation = fixture / "mutation-during-scan.txt"
    asset_db.begin_refresh()

    mutation.write_text("newer owner state", encoding="utf-8")
    guid = asset_db.import_asset(str(mutation)).guid
    assert guid

    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if asset_db.try_commit_refresh():
                break
            time.sleep(0.001)
        else:
            pytest.fail("replacement AssetDatabase scan did not finish")

        assert asset_db.refresh_pending is False
        assert asset_db.get_guid_from_path(str(mutation)) == guid
    finally:
        if asset_db.contains_path(str(mutation)):
            asset_db.delete_asset(str(mutation))
        mutation.unlink(missing_ok=True)
        Path(f"{mutation}.meta").unlink(missing_ok=True)
        fixture.rmdir()
        asset_db.refresh()


def test_refresh_rejects_invalid_metadata_without_rewriting_it(engine):
    asset_db = engine.get_asset_database()
    fixture = Path(asset_db.assets_root) / "prepare-rollback-fixture"
    fixture.mkdir(parents=True, exist_ok=True)
    source = fixture / "rollback.txt"
    source.write_text("stable", encoding="utf-8")

    try:
        asset_db.refresh()
        guid = asset_db.get_guid_from_path(str(source))
        meta_path = Path(f"{source}.meta")
        current_metadata = meta_path.read_text(encoding="utf-8")
        invalid_metadata = "{ broken metadata"
        meta_path.write_text(invalid_metadata, encoding="utf-8")

        with pytest.raises(RuntimeError, match="parse error"):
            asset_db.refresh()
        assert asset_db.get_guid_from_path(str(source)) == guid
        assert meta_path.read_text(encoding="utf-8") == invalid_metadata
        meta_path.write_text(current_metadata, encoding="utf-8")
    finally:
        if asset_db.refresh_pending:
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline and not asset_db.try_commit_refresh():
                time.sleep(0.001)
        if asset_db.contains_path(str(source)):
            asset_db.delete_asset(str(source))
        source.unlink(missing_ok=True)
        Path(f"{source}.meta").unlink(missing_ok=True)
        fixture.rmdir()
        asset_db.refresh()


def test_builtin_read_only_resources_do_not_create_metadata(engine):
    from infernux.resources import resources_path

    resource_root = Path(resources_path)
    assert engine.get_asset_database().contains_path(str(resource_root / "shaders" / "standard.vert.py"))
    assert list(resource_root.rglob("*.meta")) == []
