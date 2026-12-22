"""Actual native author-cache hits and world Surface membership publication."""

import json
from pathlib import Path
import uuid

import pytest

from infernux._compiler import shader
from infernux.core.assets import AssetManager
from infernux.core.shader import Shader
from infernux.debug import DebugConsole
from infernux.engine.path_utils import path_key
from infernux.lib import AssetRegistry, ShaderCompilationError, _Infernux


ORDINARY = '''import infernux.shader as shader
class Ordinary(shader.fullscreen):
    def main(self) -> shader.vec4:
        return shader.vec4(0.2, 0.4, 0.6, 1.0)
'''
QUERY = '''import infernux.shader as shader
class Query(shader.fullscreen):
    def main(self) -> shader.vec4:
        hit = shader.ray.trace_closest(shader.vec3(0.0), shader.vec3(0.0, 0.0, 1.0),
                                      0.0, 10.0, shader.uint(0xffffffff), 0.0)
        return shader.vec4(hit.surface.albedo, shader.float(hit.available))
'''
SURFACE = '''import infernux.shader as shader
class Emitter(shader.surface):
    def surface(self, ctx: shader.SurfaceContext) -> shader.SurfaceData:
        return shader.SurfaceData(emission=shader.vec3(1.0), normal_ws=ctx.normal_ws)
'''


@pytest.mark.parametrize("removal", ["direct", "watcher", "refresh"])
def test_only_world_program_cache_tracks_surface_membership(engine, monkeypatch, removal):
    database = engine.get_asset_database()
    registry = AssetRegistry.instance()
    monkeypatch.setattr(AssetManager, "_engine", engine)
    monkeypatch.setattr(AssetManager, "_asset_database", database)
    monkeypatch.setattr(AssetManager, "_registry", registry)
    prefix = "RayCatalog_" + uuid.uuid4().hex
    created = []
    def create(label, source):
        path = Path(database.assets_root) / (prefix + label + ".frag.py")
        path.write_text(source, encoding="utf-8")
        result = AssetManager.import_asset(str(path))
        assert result, result.error
        created.append((path, result.guid))
        return path, result.guid
    prepared = []
    prepare = shader._prepare_source
    def observe(source, path, *args, **kwargs):
        if not kwargs["metadata_only"]:
            prepared.append(Path(path))
        return prepare(source, path, *args, **kwargs)
    monkeypatch.setattr(shader, "_prepare_source", observe)
    try:
        ordinary, _ = create("Ordinary", ORDINARY)
        assert Shader.reload(str(ordinary))
        prepared.clear()
        create("Unrelated", ORDINARY)
        prepared.clear()
        assert Shader.reload(str(ordinary))
        assert ordinary not in prepared

        query, query_guid = create("Query", QUERY)
        assert Shader.reload(str(query))
        prepared.clear()
        assert Shader.reload(str(query))
        assert query not in prepared

        transparent = SURFACE.replace("    def surface", '    surface_type = "transparent"\n    def surface')
        for label, code in (("Decoration", ORDINARY), ("Transparent", transparent)):
            unrelated, unrelated_guid = create(label, code)
            prepared.clear()
            assert Shader.reload(str(query))
            assert query not in prepared
            assert query_guid not in database.dependency_graph.get_dependents(unrelated_guid)
            unrelated.write_text(code + "\n# revise a raster-only source\n", encoding="utf-8")
            assert Shader.reload(str(unrelated))
            assert Shader.reload(str(query))
            assert query not in prepared
            unrelated.unlink()
            assert AssetManager.delete_asset(str(unrelated))
            assert not any(entry.diagnostic_key == path_key(unrelated)
                           for entry in DebugConsole.instance().get_diagnostics("asset.compile"))

        prepared.clear()
        if removal == "refresh":
            surface = Path(database.assets_root) / (prefix + "Emitter.frag.py")
            surface.write_text(SURFACE, encoding="utf-8")
            AssetManager._run_catalog_refresh(database.refresh)
            surface_guid = database.get_guid_from_path(str(surface))
            assert surface_guid
            created.append((surface, surface_guid))
        else:
            surface, surface_guid = create("Emitter", SURFACE)
            assert Shader.reload(str(surface))
        assert prepared.count(query) == 1
        schema = json.loads(_Infernux._shader_source_schema(query_guid))
        assert surface_guid in schema["ray_surface_catalog"]
        assert surface_guid in {item["guid"] for item in schema["ray_surfaces"]}

        prepared.clear()
        version = registry.get_asset_version(query_guid)
        surface.write_text(SURFACE.replace("shader.vec3(1.0)", "shader.vec3(2.0)"), encoding="utf-8")
        if removal == "refresh":
            AssetManager._run_catalog_refresh(database.refresh)
        else:
            assert Shader.reload(str(surface))
        assert prepared.count(query) == 1
        assert registry.get_asset_version(query_guid) == version + 1

        removed_guids = {surface_guid}
        if removal == "refresh":
            other, other_guid = create("OtherEmitter", SURFACE.replace("class Emitter", "class OtherEmitter"))
            assert Shader.reload(str(other))
            assert other_guid in json.loads(_Infernux._shader_source_schema(query_guid))["ray_surface_catalog"]
            other.unlink()
            removed_guids.add(other_guid)

        version = registry.get_asset_version(query_guid)
        surface.unlink()
        prepared.clear()
        if removal == "watcher":
            from infernux.engine.resources_manager import ResourceChangeHandler

            handler = ResourceChangeHandler(engine, project_path=database.project_root)
            try:
                with monkeypatch.context() as scoped:
                    scoped.setattr(AssetManager, "_editor_shader_handler", staticmethod(lambda _: handler))
                    handler._commit_deleted(str(surface), guid_hint=surface_guid)
                    assert surface_guid in handler._registered_shader_imports
                    assert registry.get_asset_version(query_guid) == version
                    handler.process_pending_reloads(force=True)
                    assert handler.pending_count == 0
            finally:
                handler.cleanup()
        elif removal == "refresh":
            invalid = surface.with_name(prefix + "Invalid.shaderlib.py")
            invalid.write_text("invalid = (\n", encoding="utf-8")
            try:
                with pytest.raises(ShaderCompilationError):
                    AssetManager._run_catalog_refresh(database.refresh)
                assert database.get_path_from_guid(surface_guid)
                assert registry.get_asset_version(query_guid) == version
                assert query not in prepared
            finally:
                invalid.unlink()
            AssetManager._run_catalog_refresh(database.refresh)
            assert all(not database.get_path_from_guid(guid) for guid in removed_guids)
            AssetManager._run_catalog_refresh(database.refresh)
        else:
            deleted = AssetManager.delete_asset(str(surface))
            assert deleted, deleted.error
        assert prepared.count(query) == 1
        assert registry.get_asset_version(query_guid) == version + 1
        assert not any(entry.diagnostic_key == path_key(surface)
                       for entry in DebugConsole.instance().get_diagnostics("asset.compile"))
        schema = json.loads(_Infernux._shader_source_schema(query_guid))
        assert removed_guids.isdisjoint(schema["ray_surface_catalog"])
        assert removed_guids.isdisjoint(item["guid"] for item in schema["ray_surfaces"])
        prepared.clear()
        assert Shader.reload(str(ordinary))
        assert ordinary not in prepared
    finally:
        for path, guid in reversed(created):
            if database.get_path_from_guid(guid):
                path.unlink(missing_ok=True)
                result = AssetManager.delete_asset(str(path))
                assert result, result.error
