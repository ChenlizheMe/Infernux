"""Imported scene geometry is a Library product, never a manual source conversion."""
import json
from pathlib import Path
import time

import numpy as np
import pytest

from infernux.engine.runtime_scene_transaction import SceneDocumentTransaction
from infernux.lib import PrimitiveType, _resolve_imported_scene_meshes


def _make_source(engine, scene, name, *, mesh_count=2):
    positions = np.array([[-1, -1, 0], [0, 1, 0], [1, -1, 0]], dtype=np.float32)
    normals = np.tile(np.array([0, 0, -1], dtype=np.float32), (3, 1))
    labels = ("First", "Second") if mesh_count == 2 else (f"Inline-{index:03d}" for index in range(mesh_count))
    for label in labels:
        renderer = scene.create_game_object(label).add_component("MeshRenderer")
        renderer.set_inline_mesh_data(positions, normals, np.zeros((3, 2), dtype=np.float32),
                                      np.array([0, 1, 2], dtype=np.uint32))
    scene.create_primitive(PrimitiveType.Cube, "Built-in")
    database = engine.get_asset_database()
    source = Path(database.assets_root) / name / "Imported.scene"
    source.parent.mkdir(parents=True, exist_ok=True)
    authored = scene.serialize_asset_document()
    source.write_text(json.dumps(authored), encoding="utf-8")
    imported = database.import_asset(str(source))
    assert imported, imported.error
    manifest = json.loads(database.get_meta_by_guid(imported.guid).get_string("inline_mesh_artifacts"))
    return source, authored, manifest


def _mesh_data(document):
    return {obj["name"]: component["data"] for obj in document["objects"]
            for component in obj["components"] if component["type_id"] == "native:infernux.MeshRenderer"}


def test_scene_import_cooks_and_deduplicates_geometry_without_rewriting_source(engine, scene, tmp_path):
    source, authored, manifest = _make_source(engine, scene, tmp_path.name)
    assert len(manifest) == 2, "Two identical streams and one primitive need two cooked meshes"
    library = Path(engine.get_asset_database().assets_root).parent / "Library/Artifacts/Mesh/Inline"
    for key in manifest:
        assert (library / f"{key}.inxmesh").is_file()
    assert not list(source.parent.glob("*.inxmesh"))
    assert json.loads(source.read_text(encoding="utf-8")) == authored
    projection = _resolve_imported_scene_meshes(str(source), authored)
    data = _mesh_data(projection)
    assert data["First"]["inlineMeshArtifact"] == data["Second"]["inlineMeshArtifact"]
    assert all("inlineVertices" not in item for item in data.values())
    assert _mesh_data(authored)["First"]["inlineVertices"]


def test_imported_mesh_survives_play_restore_and_detaches_on_edit(engine, scene, tmp_path):
    source, authored, _manifest = _make_source(engine, scene, tmp_path.name)
    transaction = SceneDocumentTransaction(scene, path=str(source))
    assert transaction.run_to_completion()
    before = _mesh_data(scene.serialize_asset_document())
    snapshot = scene._capture_play_mode_snapshot()
    renderer = scene.find("First").get_component("MeshRenderer")
    changed = np.array([[-2, -1, 0], [0, 1, 0], [1, -1, 0]], dtype=np.float32)
    renderer.set_inline_mesh_data(changed, np.zeros((3, 3), dtype=np.float32),
                                  np.zeros((3, 2), dtype=np.float32), np.array([0, 1, 2], dtype=np.uint32))
    mutated = _mesh_data(scene.serialize_asset_document())
    assert mutated["First"]["inlineVertices"] != before["First"]["inlineVertices"]
    assert mutated["Second"]["inlineVertices"] == before["Second"]["inlineVertices"]
    assert SceneDocumentTransaction(scene, document=snapshot, borrow_document=True).run_to_completion()
    assert _mesh_data(scene.serialize_asset_document()) == before
    assert json.loads(source.read_text(encoding="utf-8")) == authored


@pytest.mark.parametrize("mesh_count", [253, 256], ids=["serial-255-roots", "parallel-258-roots"])
def test_play_snapshot_preserves_prepared_mesh_policy_across_native_root_jobs(engine, scene, tmp_path, mesh_count):
    source, authored, _ = _make_source(engine, scene, tmp_path.name, mesh_count=mesh_count)
    projected = _mesh_data(_resolve_imported_scene_meshes(str(source), authored))
    assert SceneDocumentTransaction(scene, path=str(source)).run_to_completion()

    # Fresh procedural data and an edited imported mesh have no prepared
    # artifact. They must retain their streams even in a Play snapshot.
    positions = np.array([[-2, -1, 0], [0, 1, 0], [1, -1, 0]], dtype=np.float32)
    for renderer in (scene.find("Inline-000").get_component("MeshRenderer"),
                     scene.create_game_object("Unprepared").add_component("MeshRenderer")):
        renderer.set_inline_mesh_data(positions, np.zeros((3, 3), dtype=np.float32),
                                      np.zeros((3, 2), dtype=np.float32), np.array([0, 1, 2], dtype=np.uint32))
    assert len(scene.get_root_objects()) == mesh_count + 2
    author_data = _mesh_data(scene.serialize_asset_document())
    prepared = set(projected) - {"Inline-000"}
    for _ in range(3):
        snapshot = scene._capture_play_mode_snapshot()
        data = _mesh_data(snapshot._to_dict())
        for name in prepared:
            assert data[name].get("inlineMeshArtifact") == projected[name]["inlineMeshArtifact"], name
            assert "inlineVertices" not in data[name] and "inlineIndices" not in data[name], name
        for name in ("Inline-000", "Unprepared"):
            assert "inlineMeshArtifact" not in data[name]
            assert data[name]["inlineVertices"] == author_data[name]["inlineVertices"]
            assert data[name]["inlineIndices"] == author_data[name]["inlineIndices"]
        # Reusing the pool for an author export must not inherit snapshot mode.
        assert _mesh_data(scene.serialize_asset_document()) == author_data
    assert SceneDocumentTransaction(scene, document=snapshot, borrow_document=True).run_to_completion()
    assert _mesh_data(scene.serialize_asset_document()) == author_data
    assert json.loads(source.read_text(encoding="utf-8")) == authored


def test_refresh_recreates_missing_scene_document_with_meshes_still_present(engine, scene, tmp_path):
    source, authored, _ = _make_source(engine, scene, tmp_path.name)
    database = engine.get_asset_database()
    guid = database.get_guid_from_path(str(source))
    artifact = Path(database.assets_root).parent / "Library/Artifacts/Scene" / f"{guid}.inxscene"
    imported = artifact.read_bytes()
    artifact.unlink()
    database.begin_refresh()
    deadline = time.monotonic() + 30
    while not database.try_commit_refresh():
        assert time.monotonic() < deadline
        time.sleep(0.001)
    assert artifact.read_bytes() == imported
    assert SceneDocumentTransaction(scene, path=str(source)).run_to_completion()
    assert _mesh_data(scene.serialize_asset_document()) == _mesh_data(authored)


def test_source_edits_do_not_read_an_older_cached_shape(engine, scene, tmp_path):
    source, authored, _manifest = _make_source(engine, scene, tmp_path.name)
    changed = json.loads(json.dumps(authored))
    _mesh_data(changed)["First"]["inlineVertices"][0]["pos"][0] = -3
    projection = _resolve_imported_scene_meshes(str(source), changed)
    data = _mesh_data(projection)
    assert "inlineMeshArtifact" not in data["First"]
    assert data["First"]["inlineVertices"][0]["pos"][0] == -3
    assert "inlineMeshArtifact" in data["Second"]
    source.write_text(json.dumps(changed), encoding="utf-8")
    imported = engine.get_asset_database().reimport_asset(str(source))
    assert imported, imported.error
    projection = _resolve_imported_scene_meshes(str(source), changed)
    assert _mesh_data(projection)["First"]["inlineMeshArtifact"] != data["Second"]["inlineMeshArtifact"]


def test_refresh_shares_mesh_products_between_source_scenes(engine, scene, tmp_path):
    source, authored, manifest = _make_source(engine, scene, tmp_path.name)
    other = source.with_name("Another.scene")
    other.write_text(json.dumps(authored), encoding="utf-8")
    database = engine.get_asset_database()
    # Missing Library files are reproducible products of both source scenes.
    library = Path(database.assets_root).parent / "Library/Artifacts/Mesh/Inline"
    for key in manifest:
        (library / f"{key}.inxmesh").unlink()
    database.begin_refresh()
    deadline = time.monotonic() + 30
    while not database.try_commit_refresh():
        assert time.monotonic() < deadline
        time.sleep(0.001)
    assert database.get_guid_from_path(str(other))
    for path in (source, other):
        data = _mesh_data(_resolve_imported_scene_meshes(str(path), authored))
        assert data["First"]["inlineMeshArtifact"] in manifest
    assert all((library / f"{key}.inxmesh").is_file() for key in manifest)
