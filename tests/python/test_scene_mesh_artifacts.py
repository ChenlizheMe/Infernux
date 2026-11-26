"""Imported scene geometry is a Library product, never a manual source conversion."""
import json
from pathlib import Path
import time

import numpy as np

from infernux.engine.runtime_scene_transaction import SceneDocumentTransaction
from infernux.lib import PrimitiveType, _resolve_imported_scene_meshes


def _make_source(engine, scene, name):
    positions = np.array([[-1, -1, 0], [0, 1, 0], [1, -1, 0]], dtype=np.float32)
    normals = np.tile(np.array([0, 0, -1], dtype=np.float32), (3, 1))
    for label in ("First", "Second"):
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
