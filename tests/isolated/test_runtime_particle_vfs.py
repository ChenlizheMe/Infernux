"""Public Player particle lookups consume only the shipped AOT product."""

from dataclasses import replace
import json

import pytest

from infernux.application import Application
from infernux.core.asset_ref import ParticleGraphRef
from infernux.core.assets import AssetFile, AssetManager
from infernux.core.vfs import VfsRegistry, write_streaming_inxpack
from infernux.engine import project_context
from infernux.particle.asset import ParticleGraphAsset
from infernux.particle.artifact import (
    PARTICLE_RUNTIME_INDEX_SCHEMA,
    ParticleArtifact,
    ParticleArtifactRegistry,
)


@pytest.fixture(scope="module")
def cooked_particle():
    graph = ParticleGraphAsset()
    compiled = ParticleArtifactRegistry._compile_graph_asset(graph, "Author.particlegraph")
    artifact = ParticleArtifact(
        "author", compiled.source_hash, compiled.source_kind, 1,
        compiled.semantic_hash, compiled.behavior_hash, "",
        compiled.hir, compiled.kernel_ir, compiled.gpu_source, compiled.gpu_target,
    )
    return graph, artifact


@pytest.mark.parametrize("suffix", [".particlegraph", ".particle.py"])
@pytest.mark.parametrize("force_store", [True, False], ids=["stored", "compressed"])
@pytest.mark.parametrize("lookup", ["guid", "path", "file", "reference", "artifact_type"])
def test_player_particle_lookup_loads_archive_only_artifact(
    tmp_path, monkeypatch, cooked_particle, suffix, force_store, lookup,
):
    graph, artifact = cooked_particle
    artifact = replace(artifact, source_kind="script" if suffix == ".particle.py" else "graph")
    guid = "a" * 32
    authored = "Assets/Effects/Trail" + suffix
    relative = f"Library/Artifacts/Particle/{guid}.inxparticle"
    project = tmp_path / "VirtualProject"
    path = project / relative
    index = {"$schema": PARTICLE_RUNTIME_INDEX_SCHEMA,
             "entries": [{"guid": guid, "stable_id": graph.stable_id}]}
    archive = tmp_path / "Content.inxpkg"
    write_streaming_inxpack(
        [(relative, json.dumps(ParticleArtifactRegistry._artifact_payload(artifact)).encode()),
         ("Library/Artifacts/Particle/RuntimeIndex.json", json.dumps(index).encode())],
        archive,
        force_store=force_store,
    )
    registry = VfsRegistry.instance()
    mount = registry.mount_inxpack(str(project), archive)
    monkeypatch.setenv("_INFERNUX_PLAYER_VFS_PROJECT_ROOT", str(project))
    monkeypatch.setattr(Application, "is_player", staticmethod(lambda: True))
    monkeypatch.setattr(AssetManager, "_cache", {})

    class ForbiddenAuthorDatabase:
        def __getattr__(self, name):
            raise AssertionError(f"Player touched authoring database: {name}")

    def forbidden(*args, **kwargs):
        pytest.fail("Player attempted particle source parsing or compilation")

    monkeypatch.setattr(AssetManager, "_asset_database", ForbiddenAuthorDatabase())
    monkeypatch.setattr(ParticleArtifactRegistry, "compile_path", forbidden)
    monkeypatch.setattr(ParticleGraphAsset, "load", forbidden)
    from infernux.particle.script import ParticleScriptCompiler
    monkeypatch.setattr(ParticleScriptCompiler, "parse", forbidden)
    ParticleArtifactRegistry.clear()
    try:
        with project_context.using_project_root(str(project)):
            project_context.set_runtime_asset_resolver(lambda value: str(path) if value == guid else None)
            project_context.set_runtime_asset_extension_resolver(lambda value: suffix if value == guid else "")
            project_context.set_runtime_asset_query(
                lambda pattern, *, exact=False: (guid,) if pattern in (authored, guid) else ()
            )
            assert not path.exists()
            assert not (project / authored).exists()
            if lookup == "guid":
                loaded = AssetManager.load_by_guid(guid)
            elif lookup == "path":
                loaded = AssetManager.load(authored)
            elif lookup == "file":
                loaded = AssetFile(guid).load()
            elif lookup == "artifact_type":
                loaded = AssetManager.load_by_guid(guid, ParticleArtifact)
            else:
                loaded = ParticleGraphRef(guid=guid, path_hint="C:/Unshipped/Trail.particlegraph").resolve()
            assert isinstance(loaded, ParticleArtifact)
            assert loaded.source_kind == artifact.source_kind
            assert loaded.hir == json.loads(json.dumps(artifact.hir))
            assert loaded.gpu_target == artifact.gpu_target
            assert loaded.artifact_path == str(path)
            assert AssetManager.load_by_guid(guid, ParticleGraphAsset) is loaded
            assert ParticleGraphRef(guid=guid).resolve() is loaded
            assert AssetManager.load_by_guid("missing") is None
            assert not path.exists()
    finally:
        ParticleArtifactRegistry.clear()
        registry.unmount(mount)


def test_editor_particle_reference_keeps_authoring_graph(tmp_path, monkeypatch, cooked_particle):
    graph, _ = cooked_particle
    source = tmp_path / "Author.particlegraph"
    source.write_text(graph.canonical_json(), encoding="utf-8")
    monkeypatch.setattr(Application, "is_player", staticmethod(lambda: False))

    class AuthorDatabase:
        def get_path_from_guid(self, guid):
            return str(source) if guid == "graph" else ""

    def forbidden(*args, **kwargs):
        pytest.fail("Editor authoring reference attempted cooked artifact loading")

    monkeypatch.setattr(AssetManager, "_asset_database", AuthorDatabase())
    monkeypatch.setattr(ParticleArtifactRegistry, "load_runtime_reference", forbidden)
    loaded = ParticleGraphRef(guid="graph").resolve()
    assert isinstance(loaded, ParticleGraphAsset)
    assert loaded.to_dict() == graph.to_dict()
