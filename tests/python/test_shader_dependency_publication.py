"""Dependency edits publish one complete set of real native shader candidates."""

import json
from pathlib import Path
import uuid

import pytest

from infernux.core.assets import AssetManager
from infernux.core.material import Material
from infernux.core.shader import Shader
from infernux.debug import DebugConsole
from infernux.engine.path_utils import path_key
from infernux.lib import AssetMutationErrorCode, AssetRegistry, InxMaterial


@pytest.fixture
def dependency_sources(engine, monkeypatch):
    database = engine.get_asset_database()
    registry = AssetRegistry.instance()
    monkeypatch.setattr(AssetManager, "_engine", engine)
    monkeypatch.setattr(AssetManager, "_asset_database", database)
    monkeypatch.setattr(AssetManager, "_registry", registry)
    root = Path(database.assets_root)
    root.mkdir(parents=True, exist_ok=True)
    prefix = "Dependency_" + uuid.uuid4().hex
    paths = []

    def create(label, extension, source):
        path = root / (prefix + label + extension)
        path.write_text(source, encoding="utf-8")
        imported = AssetManager.import_asset(str(path))
        assert imported, imported.error
        paths.append((path, imported.guid))
        return path, imported.guid

    yield prefix, create, registry
    for _, guid in reversed(paths):
        path = database.get_path_from_guid(guid)
        if path:
            # AssetManager processes a filesystem deletion notification; the
            # source must already be gone. Leaving an Unlit override on disk
            # changes the shading model used by subsequent rendering tests.
            Path(path).unlink()
            result = AssetManager.delete_asset(path)
            assert result, result.error


SHARED_COLOR = '''import infernux.shader as shader

def shared_color() -> shader.vec4:
    return shader.vec4(0.2, 0.3, 0.4, 1.0)
'''
OPTIONAL_COLOR = '''
def optional_color() -> shader.vec4:
    return shared_color()
'''
LIBRARY = SHARED_COLOR + OPTIONAL_COLOR
REVISED_SHARED_COLOR = SHARED_COLOR.replace("0.2, 0.3, 0.4", "0.7, 0.6, 0.5")


def _shaderlib_import(path, function):
    module = path.name.removesuffix(".shaderlib.py")
    return f"from .{module} import {function}\n"


def _fullscreen_source(shader_id, library=None, function="optional_color"):
    imported = _shaderlib_import(library, function) if library is not None else ""
    color = f"{function}()" if library is not None else "shader.vec4(1.0)"
    return f'''import infernux.shader as shader
{imported}
class Color(shader.fullscreen):
    shader_id = {shader_id!r}

    def main(self) -> shader.vec4:
        return {color}
'''


def _surface_source(shader_id, *, library=None, function="optional_color", signal=False):
    imported = _shaderlib_import(library, function) if library is not None else ""
    field = "    signal = shader.material.float(default=0.25)\n" if signal else ""
    albedo = f"{function}().rgb" if library is not None else (
        "shader.vec3(self.signal)" if signal else "shader.vec3(0.2, 0.3, 0.4)"
    )
    return f'''import infernux.shader as shader
{imported}
class Color(shader.surface):
    shader_id = {shader_id!r}
    shading_model = shader.ref("infernux/shading/unlit")
{field}
    def surface(self, ctx: shader.SurfaceContext) -> shader.SurfaceData:
        return shader.SurfaceData(albedo={albedo})
'''


def _vertex_source(shader_id):
    return f'''import infernux.shader as shader

class Shift(shader.vert):
    shader_id = {shader_id!r}
    signal = shader.material.float(default=0.25)

    def deform(self, vertex: shader.VertexData, ctx: shader.VertexContext) -> shader.VertexData:
        vertex.position_os.x += self.signal
        return vertex
'''


def _linked_material(engine, create, label, *, vertex, fragment):
    document = InxMaterial.create_default_unlit().serialize_document()
    document.update(builtin=False, name=fragment[1], shaders={
        stage: {"guid": guid, "shader_id": shader_id}
        for stage, (guid, shader_id) in (("vertex", vertex), ("fragment", fragment))
    })
    _, guid = create(label, ".mat", json.dumps(document))
    material = AssetManager.load(guid, Material)
    assert engine.refresh_material_pipeline(material.native)
    return material


def _compile_diagnostics(owner_path):
    return [entry for entry in DebugConsole.instance().get_entries()
            if entry.diagnostic_owner == "asset.compile" and entry.diagnostic_key == path_key(owner_path)]


def test_script_shader_pairs_publish_without_material_assets(engine, dependency_sources):
    from test_material_preview_retirement import pump_until

    prefix, create, _ = dependency_sources
    library, _ = create("Library", ".shaderlib.py", LIBRARY)
    _, fragment = create("Fragment", ".frag.py", _surface_source(prefix + "Fragment", library=library))
    _, left = create("Left", ".vert.py", _vertex_source(prefix + "Left"))
    _, right = create("Right", ".vert.py", _vertex_source(prefix + "Right"))
    pairs = [(fragment, left), (fragment, right), (fragment, left)]
    ticket = engine.begin_prepare_linked_shader_programs([], shader_pairs=pairs)
    pump_until(engine, lambda _: ticket.complete)
    assert not engine.try_commit_linked_shader_programs(ticket, max_programs=1)
    assert not ticket.superseded
    assert engine.try_commit_linked_shader_programs(ticket, max_programs=1)
    assert ticket.committed
    with pytest.raises(ValueError, match="fragment and vertex"):
        engine.begin_prepare_linked_shader_programs([], shader_pairs=[(fragment, "")])


def test_linked_preload_uses_cooked_pair_until_imported_source_changes(engine, dependency_sources, monkeypatch):
    from infernux._compiler import shader
    from test_material_preview_retirement import pump_until

    prefix, create, _ = dependency_sources
    library, _ = create("Library", ".shaderlib.py", LIBRARY)
    vertex_id, fragment_id = prefix + "Vertex", prefix + "Fragment"
    vertex, vertex_guid = create("Vertex", ".vert.py", _vertex_source(vertex_id))
    fragment, fragment_guid = create("Fragment", ".frag.py", _surface_source(fragment_id, library=library))
    material = _linked_material(engine, create, "Linked", vertex=(vertex_guid, vertex_id),
                                fragment=(fragment_guid, fragment_id))
    compiled = []
    prepare = shader._prepare_source

    def observe(text, path, *args, **kwargs):
        if Path(path) in (vertex, fragment) and not kwargs["metadata_only"]:
            compiled.append((Path(path), kwargs["vertex_source"] is not None))
        return prepare(text, path, *args, **kwargs)

    monkeypatch.setattr(shader, "_prepare_source", observe)
    warm = engine.begin_prepare_linked_shader_programs([material.guid])
    pump_until(engine, lambda _: warm.complete)
    assert engine.try_commit_linked_shader_programs(warm)
    assert not compiled

    previous = engine.begin_prepare_linked_shader_programs([material.guid])
    library.write_text(REVISED_SHARED_COLOR + OPTIONAL_COLOR, encoding="utf-8")
    changed = engine.begin_prepare_linked_shader_programs([material.guid])
    pump_until(engine, lambda _: previous.complete and changed.complete)
    assert not engine.try_commit_linked_shader_programs(previous) and previous.superseded
    assert engine.try_commit_linked_shader_programs(changed)
    assert (fragment, True) in compiled and (vertex, False) not in compiled


@pytest.mark.parametrize("via_refresh", [False, True], ids=("reimport", "refresh"))
def test_standalone_dependency_failure_preserves_every_published_generation(engine, dependency_sources, via_refresh):
    prefix, create, registry = dependency_sources
    library, _ = create("Library", ".shaderlib.py", LIBRARY)
    candidates = []
    for label in ("A", "B"):
        name = prefix + label
        path, guid = create(label, ".frag.py", _fullscreen_source(name, library, "shared_color"))
        candidates.append((guid, path, name))
    # The reload prepares consumers in GUID order. Reject the second so the
    # first, independently valid candidate is already prepared at rejection.
    _, rejecting_path, rejecting_name = max(candidates)
    rejecting_path.write_text(_fullscreen_source(rejecting_name, library), encoding="utf-8")
    stages = []
    for guid, path, _ in candidates:
        assert Shader.reload(str(path))
        stages.append(guid)
    versions = [registry.get_asset_version(guid) for guid in stages]
    assert all(versions)

    library.write_text(REVISED_SHARED_COLOR, encoding="utf-8")
    if via_refresh:
        AssetManager._run_catalog_refresh(engine.get_asset_database().refresh)
        diagnostic, = _compile_diagnostics(library)
        assert "has no export 'optional_color'" in diagnostic.message
    else:
        rejected = AssetManager.reimport_asset(str(library))
        assert not rejected and rejected.database_committed
        assert rejected.error_code == AssetMutationErrorCode.RUNTIME_APPLY_FAILED
        assert "has no export 'optional_color'" in rejected.error
    assert [registry.get_asset_version(guid) for guid in stages] == versions
    assert all(engine.is_shader_loaded(guid, "fragment") for guid in stages)

    library.write_text(REVISED_SHARED_COLOR + OPTIONAL_COLOR, encoding="utf-8")
    if via_refresh:
        AssetManager._run_catalog_refresh(engine.get_asset_database().refresh)
        assert not _compile_diagnostics(library)
    else:
        accepted = AssetManager.reimport_asset(str(library))
        assert accepted, accepted.error
    assert [registry.get_asset_version(guid) for guid in stages] == [v + 1 for v in versions]


def test_linked_dependency_failure_does_not_retire_a_successful_sibling_program(engine, dependency_sources):
    prefix, create, _ = dependency_sources
    library, _ = create("Library", ".shaderlib.py", LIBRARY)
    vertex_name = prefix + " Vertex"
    _, vertex_guid = create("Vertex", ".vert.py", _vertex_source(vertex_name))
    materials = []
    for label, function in (("A", "shared_color"), ("B", "optional_color")):
        name = prefix + label
        _, fragment_guid = create(
            label, ".frag.py", _surface_source(name, library=library, function=function),
        )
        materials.append(_linked_material(engine, create, label, vertex=(vertex_guid, vertex_name),
                                          fragment=(fragment_guid, name)))
    retired = engine.gpu_residency_snapshot["shader_hot_reload_retirement_count"]
    library.write_text(REVISED_SHARED_COLOR, encoding="utf-8")
    rejected = AssetManager.reimport_asset(str(library))
    assert not rejected and "has no export 'optional_color'" in rejected.error
    assert engine.gpu_residency_snapshot["shader_hot_reload_retirement_count"] == retired
    for material in materials:
        assert engine.refresh_material_pipeline(material.native)

    assert engine.gpu_residency_snapshot["shader_hot_reload_retirement_count"] == retired
    library.write_text(REVISED_SHARED_COLOR + OPTIONAL_COLOR, encoding="utf-8")
    accepted = AssetManager.reimport_asset(str(library))
    assert accepted, accepted.error
    assert engine.gpu_residency_snapshot["shader_hot_reload_retirement_count"] > retired


@pytest.mark.parametrize("retarget", (True, False), ids=("missing-export", "missing-module"))
def test_dependency_move_keeps_guid_and_reports_rejected_runtime_candidate(engine, dependency_sources, retarget):
    prefix, create, registry = dependency_sources
    library, library_guid = create("Library", ".shaderlib.py", LIBRARY)
    name = prefix + " Stage"
    stage, stage_guid = create("Stage", ".frag.py", _fullscreen_source(name, library))
    assert Shader.reload(str(stage))
    version = registry.get_asset_version(stage_guid)
    moved_path = library.with_name(prefix + "Moved.shaderlib.py")
    if retarget:
        stage.write_text(_fullscreen_source(name, moved_path), encoding="utf-8")
        library.write_text(REVISED_SHARED_COLOR, encoding="utf-8")
    library.replace(moved_path)

    result = AssetManager.move_asset(str(library), str(moved_path))
    assert result.database_committed and not result
    assert result.error_code == AssetMutationErrorCode.RUNTIME_APPLY_FAILED
    assert registry.get_asset_version(stage_guid) == version
    database = engine.get_asset_database()
    assert database.get_guid_from_path(str(moved_path)) == library_guid
    assert not database.get_guid_from_path(str(library))
    assert ("has no export 'optional_color'" if retarget else "ShaderLib source does not exist") in result.error

    moved_path.write_text(LIBRARY, encoding="utf-8")
    stage.write_text(_fullscreen_source(name, moved_path), encoding="utf-8")
    restored = AssetManager.reimport_asset(str(moved_path))
    assert restored, restored.error
    assert registry.get_asset_version(stage_guid) == version + 1
    stage.write_text(_fullscreen_source(name, library), encoding="utf-8")
    moved_path.replace(library)
    back = AssetManager.move_asset(str(moved_path), str(library))
    assert back, back.error
    assert database.get_guid_from_path(str(library)) == library_guid


@pytest.mark.parametrize("relocation", ["project", "watcher", "refresh"])
def test_editor_shader_relocation_publishes_in_background(engine, scene, dependency_sources, monkeypatch, relocation):
    from threading import Event, get_ident

    from infernux._compiler import shader
    from infernux.engine.import_coordinator import AssetFsEventKind
    from infernux.engine.resources_manager import ResourcesManager
    from infernux.engine.ui.project_file_ops import rename_destination
    from infernux.engine.undo import ProjectAssetRenameCommand
    from test_material_preview_retirement import pump_until

    prefix, create, registry = dependency_sources
    library, library_guid = create("Library", ".shaderlib.py", LIBRARY)
    name = prefix + "MovedConsumer"
    stage, stage_guid = create("Stage", ".frag.py", _fullscreen_source(name, library))
    assert Shader.reload(str(stage))
    version = registry.get_asset_version(stage_guid)
    moved = Path(rename_destination(str(library), prefix + "Moved"))
    assert moved == library.with_name(prefix + "Moved.shaderlib.py")
    database = engine.get_asset_database()
    monkeypatch.setattr(ResourcesManager, "_instance", None)
    manager = ResourcesManager(database.project_root, engine)
    handler = manager._ensure_event_handler()
    entered, proceed = Event(), Event()
    owner = get_ident()
    prepare = shader._prepare_source

    def hold(text, path, *args, **kwargs):
        if Path(path) == moved and not kwargs["metadata_only"]:
            assert get_ident() != owner
            entered.set()
            assert proceed.wait(10)
        return prepare(text, path, *args, **kwargs)

    def settle(_):
        if relocation == "refresh":
            manager.process_pending_reloads()
            if database._has_editor_refresh_work:
                return False
        else:
            handler.process_pending_reloads()
        return not handler.pending_count

    monkeypatch.setattr(shader, "_prepare_source", hold)
    try:
        if relocation == "refresh":
            manager._startup_prepared = True
            Path(str(library) + ".meta").replace(Path(str(moved) + ".meta"))
            library.replace(moved)
            database.refresh()
            assert not database.refresh_pending and database._has_editor_refresh_work
            manager.process_pending_reloads()
        elif relocation == "watcher":
            library.replace(moved)
            handler._coordinator.submit(AssetFsEventKind.MOVED, str(library), destination=str(moved),
                                        debounce_seconds=0)
            handler.process_pending_reloads()
        else:
            command = ProjectAssetRenameCommand(str(library), str(moved), asset_database=database)
            command.execute()
        assert database.get_guid_from_path(str(moved)) == library_guid
        assert not database.get_guid_from_path(str(library))
        assert entered.wait(5) and library_guid in handler._registered_shader_imports
        assert not _compile_diagnostics(moved)
        assert registry.get_asset_version(stage_guid) == version

        proceed.set()
        pump_until(engine, settle)
        diagnostic, = _compile_diagnostics(moved)
        assert "ShaderLib source does not exist" in diagnostic.message
        assert path_key(diagnostic.source_file) == path_key(stage)
        assert registry.get_asset_version(stage_guid) == version

        stage.write_text(_fullscreen_source(name, moved), encoding="utf-8")
        if relocation == "refresh":
            database.begin_refresh()
        else:
            handler._coordinator.submit(AssetFsEventKind.MODIFIED, str(stage), debounce_seconds=0)
        pump_until(engine, settle)
        assert registry.get_asset_version(stage_guid) == version + 1
        assert not _compile_diagnostics(moved)
    finally:
        proceed.set()
        handler.cleanup()


def test_refreshed_material_pair_publishes_shared_defaults_together(engine, dependency_sources, monkeypatch):
    from infernux.engine.resources_manager import ResourcesManager

    prefix, create, registry = dependency_sources
    vertex_name = prefix + " Vertex"
    fragment_name = prefix + " Surface"
    vertex, vertex_guid = create("Vertex", ".vert.py", _vertex_source(vertex_name))
    fragment, fragment_guid = create("Surface", ".frag.py", _surface_source(fragment_name, signal=True))
    material = _linked_material(engine, create, "Material", vertex=(vertex_guid, vertex_name),
                                fragment=(fragment_guid, fragment_name))
    guids = (vertex_guid, fragment_guid)
    versions = [registry.get_asset_version(guid) for guid in guids]
    database = engine.get_asset_database()
    monkeypatch.setattr(ResourcesManager, "_instance", None)
    handler = ResourcesManager(database.project_root, engine)._ensure_event_handler()
    try:
        for path in (vertex, fragment):
            path.write_text(path.read_text(encoding="utf-8").replace("default=0.25", "default=0.5"), encoding="utf-8")
        AssetManager._run_catalog_refresh(database.refresh)
        assert len(handler._registered_shader_imports) == 1
        first = next(iter(handler._registered_shader_imports.values()))[2]
        fragment.write_text(fragment.read_text(encoding="utf-8") + "\n# Latest save\n", encoding="utf-8")
        AssetManager._run_catalog_refresh(database.refresh)
        assert first.superseded and len(handler._registered_shader_imports) == 1
        assert [registry.get_asset_version(guid) for guid in guids] == versions
        handler.process_pending_reloads(force=True)
        assert not handler.pending_count
        assert [registry.get_asset_version(guid) for guid in guids] == [version + 1 for version in versions]
        assert not _compile_diagnostics(vertex) and not _compile_diagnostics(fragment)
        assert engine.refresh_material_pipeline(material.native)

        unrelated, unrelated_guid = create("Independent", ".frag.py", _fullscreen_source(prefix + "Independent"))
        assert Shader.reload(str(unrelated))
        unrelated_version = registry.get_asset_version(unrelated_guid)
        unpublished = [registry.get_asset_version(guid) for guid in guids]
        vertex.write_text(_vertex_source(vertex_name).replace("default=0.25", "default=0.6"), encoding="utf-8")
        fragment.write_text(_surface_source(fragment_name, signal=True).replace("default=0.25", "default=0.7"),
                            encoding="utf-8")
        unrelated.write_text(_fullscreen_source(prefix + "Independent").replace("vec4(1.0)", "vec4(0.7)"),
                             encoding="utf-8")
        AssetManager._run_catalog_refresh(database.refresh)
        assert len(handler._registered_shader_imports) == 2
        handler.process_pending_reloads(force=True)
        assert [registry.get_asset_version(guid) for guid in guids] == unpublished
        assert registry.get_asset_version(unrelated_guid) == unrelated_version + 1
        assert any("disagree on material field" in entry.message
                   for path in (vertex, fragment) for entry in _compile_diagnostics(path))

        fragment.write_text(fragment.read_text(encoding="utf-8").replace("default=0.7", "default=0.6"),
                            encoding="utf-8")
        AssetManager._run_catalog_refresh(database.refresh)
        handler.process_pending_reloads(force=True)
        assert [registry.get_asset_version(guid) for guid in guids] == [version + 1 for version in unpublished]
        assert not _compile_diagnostics(vertex) and not _compile_diagnostics(fragment)
    finally:
        handler.cleanup()


def test_same_name_vertex_save_rejects_all_pairs_before_retiring_any_program(engine, dependency_sources):
    prefix, create, _ = dependency_sources
    name = prefix + " Vertex"
    original = _vertex_source(name)
    changed = original.replace("default=0.25", "default=0.5")
    vertex, vertex_guid = create("Vertex", ".vert.py", original)
    materials = []
    for label in ("A", "B"):
        fragment_name = prefix + label
        _, fragment_guid = create(
            label, ".frag.py", _surface_source(fragment_name, signal=label == "B"),
        )
        materials.append(_linked_material(engine, create, label, vertex=(vertex_guid, name),
                                          fragment=(fragment_guid, fragment_name)))
    before = [material.native.serialize_document() for material in materials]
    retired = engine.gpu_residency_snapshot["shader_hot_reload_retirement_count"]
    vertex.write_text(changed, encoding="utf-8")
    rejected = AssetManager.reimport_asset(str(vertex))
    assert not rejected and rejected.database_committed
    assert "disagree on material field: signal" in rejected.error
    assert engine.gpu_residency_snapshot["shader_hot_reload_retirement_count"] == retired
    assert [material.native.serialize_document() for material in materials] == before

    vertex.write_text(original, encoding="utf-8")
    restored = AssetManager.reimport_asset(str(vertex))
    assert restored, restored.error
    for material in materials:
        assert engine.refresh_material_pipeline(material.native)


@pytest.mark.parametrize("removal,recreate_at", (("direct", "same-path"), ("direct", "different-path"),
                                               ("refresh", "different-path")))
def test_recreated_dependency_clears_the_resolved_deleted_source_diagnostic(engine, dependency_sources,
                                                                             removal, recreate_at):
    prefix, create, registry = dependency_sources
    library, library_guid = create("DeletedLibrary", ".shaderlib.py", LIBRARY)
    name = prefix + " Consumer"
    stage, stage_guid = create("Consumer", ".frag.py", _fullscreen_source(name, library))
    assert Shader.reload(str(stage))
    version = registry.get_asset_version(stage_guid)
    library.unlink()  # External delete notification follows the filesystem mutation.
    database = engine.get_asset_database()
    if removal == "refresh":
        AssetManager._run_catalog_refresh(database.refresh)
    else:
        assert AssetManager.delete_asset(str(library))
    assert not database.get_path_from_guid(library_guid)
    assert registry.get_asset_version(stage_guid) == version
    diagnostic, = _compile_diagnostics(library)
    assert library.name in diagnostic.message

    label = "DeletedLibrary" if recreate_at == "same-path" else "ReplacementLibrary"
    replacement, replacement_guid = create(label, ".shaderlib.py", LIBRARY)
    assert replacement_guid != library_guid
    assert _compile_diagnostics(library)
    if replacement != library:
        # Typed imports follow module paths. A replacement at another path
        # becomes the dependency when the consumer publishes that import.
        assert registry.get_asset_version(stage_guid) == version
        stage.write_text(_fullscreen_source(name, replacement), encoding="utf-8")
    before_reimport = registry.get_asset_version(stage_guid)
    accepted = AssetManager.reimport_asset(str(stage))
    assert accepted, accepted.error
    assert registry.get_asset_version(stage_guid) == before_reimport + 1
    assert engine.get_asset_database().dependency_graph.has_dependency(stage_guid, replacement_guid)
    assert not _compile_diagnostics(library)


@pytest.mark.parametrize("consumer_count", (1, 2))
def test_repaired_roots_retire_only_their_resolved_dependency_diagnostic(engine, dependency_sources, consumer_count):
    prefix, create, registry = dependency_sources
    library, _ = create("Library", ".shaderlib.py", LIBRARY)
    stages = []
    for index in range(consumer_count):
        name = prefix + str(index)
        root, guid = create(str(index), ".frag.py", _fullscreen_source(name, library))
        assert Shader.reload(str(root))
        stages.append((root, guid, name))
    versions = [registry.get_asset_version(guid) for _, guid, _ in stages]
    library.write_text(REVISED_SHARED_COLOR, encoding="utf-8")
    rejected = AssetManager.reimport_asset(str(library))
    assert not rejected and "has no export 'optional_color'" in rejected.error
    diagnostic, = _compile_diagnostics(library)
    assert Path(diagnostic.source_file) in {root for root, _, _ in stages}
    assert diagnostic.source_line == 2

    for index, (root, guid, name) in enumerate(stages):
        root.write_text(_fullscreen_source(name), encoding="utf-8")
        accepted = AssetManager.reimport_asset(str(root))
        assert accepted, accepted.error
        assert registry.get_asset_version(guid) == versions[index] + 1
        assert bool(_compile_diagnostics(library)) == (index + 1 < consumer_count)


def test_invalid_library_retains_its_diagnostic_after_its_consumer_detaches(dependency_sources):
    prefix, create, registry = dependency_sources
    library, _ = create("Library", ".shaderlib.py", LIBRARY)
    root, guid = create("Consumer", ".frag.py", _fullscreen_source(prefix, library))
    assert Shader.reload(str(root))
    version = registry.get_asset_version(guid)

    invalid_library = REVISED_SHARED_COLOR.replace("1.0)", "1.0, 2.0)")
    library.write_text(invalid_library, encoding="utf-8")
    rejected = AssetManager.reimport_asset(str(library))
    assert not rejected and rejected.database_committed
    assert rejected.error_code == AssetMutationErrorCode.RUNTIME_APPLY_FAILED
    diagnostic, = _compile_diagnostics(library)
    assert Path(diagnostic.source_file) == library
    assert diagnostic.source_line == 4
    assert registry.get_asset_version(guid) == version

    root.write_text(_fullscreen_source(prefix), encoding="utf-8")
    accepted = AssetManager.reimport_asset(str(root))
    assert accepted, accepted.error
    assert registry.get_asset_version(guid) == version + 1
    assert _compile_diagnostics(library)

    library.write_text(LIBRARY, encoding="utf-8")
    accepted = AssetManager.reimport_asset(str(library))
    assert accepted, accepted.error
    assert not _compile_diagnostics(library)
