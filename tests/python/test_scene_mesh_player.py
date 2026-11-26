"""Cooked scene/prefab geometry survives packaging and project relocation."""
import json
import os
from pathlib import Path
import subprocess
import sys


def test_scene_meshes_load_in_a_source_less_player(tmp_path):
    for action in ("cook", "player"):
        result = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", str(Path(__file__).resolve()), str(tmp_path), action],
            capture_output=True, text=True, encoding="utf-8", timeout=120,
        )
        assert result.returncode == 0, result.stdout + result.stderr


def exercise(root, action):
    import numpy as np
    from infernux.application import Application
    from infernux.engine.engine import Engine
    from infernux.engine.game_builder import GameBuilder
    from infernux.engine.player_package_native import extract_pack, read_entry, read_manifest
    from infernux.engine.player_service_graph import PlayerRuntimeAssetCatalog
    from infernux.engine.prefab_manager import serialize_prefab_document
    from infernux.engine.runtime_artifact_catalog import build_catalog, load_asset_index
    from infernux.engine.runtime_scene_transaction import SceneDocumentTransaction
    from infernux.lib import LogLevel, PrimitiveType, RuntimeMode, SceneManager

    project = root / "Author"
    relocated = root / "AnotherMachine/Game_Data"
    if action == "player":
        os.environ["_INFERNUX_PLAYER_MODE"] = "1"
        expected = json.loads((root / "expected.json").read_text(encoding="utf-8"))
        assert not project.exists()
        engine = Engine(LogLevel.Warn, RuntimeMode.Headless)
        try:
            engine.init_headless(str(relocated))
            Application._bind_engine(engine, "player")
            records = json.loads((relocated / "Library/RuntimeAssetRecords.json").read_text(encoding="utf-8"))
            records["entries"] = [record for record in records["entries"] if record["guid"] in expected.values()]
            catalog = json.loads((root / "catalog.json").read_text(encoding="utf-8"))
            runtime = PlayerRuntimeAssetCatalog.from_documents(str(relocated), catalog, records)
            document = runtime.resolve_guid(expected["scene"])
            scene = SceneManager.instance().get_active_scene()
            transaction = SceneDocumentTransaction(scene, path=document, clear_registries=False)
            assert transaction.run_to_completion(), transaction.error
            first = scene.find("First").get_component("MeshRenderer")
            second = scene.find("Second").get_component("MeshRenderer")
            assert first.has_inline_mesh and second.has_inline_mesh
            authored = scene.serialize_asset_document()
            streams = [component["data"]["inlineVertices"] for obj in authored["objects"]
                       for component in obj["components"]
                       if component["type_id"] == "native:infernux.MeshRenderer" and obj["name"] in ("First", "Second")]
            assert len(streams) == 2 and streams[0] == streams[1]
            assert streams[0][0]["pos"] == [-1.0, -1.0, 0.0]
            # The compact runtime representation must be stable on repeat reads.
            assert SceneDocumentTransaction(scene, path=document, clear_registries=False).run_to_completion()
            from infernux.engine.prefab_manager import instantiate_prefab

            instance = instantiate_prefab(guid=expected["prefab"], scene=scene,
                                          asset_database=engine.get_asset_database())
            assert instance is not None
            assert instance.get_component("MeshRenderer").has_inline_mesh
        finally:
            engine.exit()
        return

    assets = project / "Assets"
    assets.mkdir(parents=True)
    (project / "ProjectSettings").mkdir()
    engine = Engine(LogLevel.Warn, RuntimeMode.Headless)
    try:
        engine.init_headless(str(project))
        scene = SceneManager.instance().get_active_scene()
        positions = np.array([[-1, -1, 0], [0, 1, 0], [1, -1, 0]], dtype=np.float32)
        normals = np.tile(np.array([0, 0, -1], dtype=np.float32), (3, 1))
        for name in ("First", "Second"):
            renderer = scene.create_game_object(name).add_component("MeshRenderer")
            renderer.set_inline_mesh_data(positions, normals, np.zeros((3, 2), dtype=np.float32),
                                          np.array([0, 1, 2], dtype=np.uint32))
        scene.create_primitive(PrimitiveType.Cube, "Builtin")
        source = assets / "Main.scene"
        assert scene.save_to_file(str(source))
        before = source.read_bytes()
        prefab = assets / "Sample.prefab"
        prefab.write_text(json.dumps(serialize_prefab_document(scene.find("First"))), encoding="utf-8")
        database = engine.get_asset_database()
        expected = {}
        for name, path in (("scene", source), ("prefab", prefab)):
            imported = database.import_asset(str(path))
            assert imported, imported.error
            expected[name] = imported.guid
        (project / "ProjectSettings/BuildSettings.json").write_text(
            json.dumps({"scene_guids": [expected["scene"]]}), encoding="utf-8")
        database.flush_derived_index()
        output = root / "Build"
        builder = GameBuilder(str(project), str(output), game_name="Game")
        builder.freeze_asset_index_entries(load_asset_index(project))
        builder._copy_game_data(str(output))
        builder._write_runtime_asset_records(str(output))
        data = output / "Data"
        products = list(data.glob("Library/Artifacts/Mesh/Inline/*.inxmesh"))
        assert len(products) == 2
        scene_path = f"Library/Artifacts/Document/{expected['scene']}.scene"
        cooked = json.loads((data / scene_path).read_text(encoding="utf-8"))
        payloads = [component["data"] for obj in cooked["objects"] for component in obj["components"]
                    if component["type_id"] == "native:infernux.MeshRenderer"]
        assert len(payloads) == 3
        assert all("inlineMeshArtifact" in item and "inlineVertices" not in item for item in payloads)
        assert source.read_bytes() == before
        entries = []
        for relative, binding in builder._runtime_asset_identity_bindings.items():
            if binding["source_guid"] in expected.values():
                payload = (data / relative).read_bytes()
                entries.append({"package": "Content.inxpkg", "runtime_path": relative,
                                "bytes": len(payload), "payload": payload, "asset_binding": binding})
        for product in products:
            payload = product.read_bytes()
            entries.append({"package": "Content.inxpkg", "runtime_path": product.relative_to(data).as_posix(),
                            "bytes": len(payload), "payload": payload})
        catalog = build_catalog(entries, player_host={}, package_records=[])
        scene_record = next(item for item in catalog["artifacts"] if item["runtime_path"] == scene_path)
        assert len(scene_record["dependencies"]) == 2
        (root / "catalog.json").write_text(json.dumps(catalog), encoding="utf-8")
        (root / "expected.json").write_text(json.dumps(expected), encoding="utf-8")
        data.rename(output / "Game_Data")
        builder._pack_content_archive(str(output))
        package = output / "Game_Data/Content.inxpkg"
        assert len([item for item in read_manifest(package)["files"] if "/Mesh/Inline/" in item["path"]]) == 2
        assert json.loads(read_entry(package, scene_path)) == cooked
        extract_pack(package, relocated)
    finally:
        engine.exit()
    project.rename(root / "AuthorNotAvailableToPlayer")


if __name__ == "__main__":
    exercise(Path(sys.argv[1]), sys.argv[2])
