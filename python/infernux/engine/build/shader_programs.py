"""Cook the built-in render passes and material programs used by a Player."""

import ast
import json
from pathlib import Path

from infernux._compiler.shader_info import read_shader_info
from infernux._compiler.shader_library import using_cooked_shader_sources
from infernux._source_kinds import source_extension
from infernux.core.asset_document import read_asset_document
from infernux.engine.player_compilation import SCENE_COMPILATION_FILENAME
from infernux.engine.runtime_artifact_catalog import _asset_refs, logical_asset_type, logical_type_for_path
from infernux.lib import _Infernux

WEB_STARTUP_GRAPHICS_FILENAME = "StartupGraphics.json"


_IMPLICIT_FRAGMENT = {
    "MeshRenderer": "infernux/lit", "SkinnedMeshRenderer": "infernux/lit",
    "SpriteRenderer": "infernux/sprite/unlit", "LineRenderer": "infernux/unlit", "TrailRenderer": "infernux/unlit",
}


def _cooked_shader_sources(data_root, catalog_path, resource_root):
    """Resolve IDs from this publication, independent of any open Editor."""
    data_root, resource_root = Path(data_root), Path(resource_root)
    records = {r["guid"]: r for r in json.loads(Path(catalog_path).read_bytes())["entries"]}
    paths, shader_paths, shader_ids = {}, {}, {}
    for guid, record in records.items():
        primary = next(a for a in record["runtime_artifacts"]
                       if a["runtime_artifact_id"] == record["primary_runtime_artifact_id"])
        path = primary["runtime_path"]
        paths[guid] = (data_root / path if primary["package"] == "Content.inxpkg"
                       else resource_root / path.removeprefix("infernux/resources/"))
        metadata = record["metadata"].get("metadata", {})
        name = metadata.get("shader_id", {}).get("value")
        if name:
            key = name, source_extension(path)
            # A GUID remains usable when two authors have the same symbolic ID.
            shader_ids[key] = guid if key not in shader_ids else None
            shader_paths[key] = str(paths[guid]) if shader_ids[key] else None

    return records, paths, shader_paths, shader_ids


def _startup_graph(document, paths):
    def active_components(objects):
        for obj in objects:
            if not obj.get("active", True):
                continue
            yield from (item for item in obj.get("components", ()) if item.get("enabled", True))
            yield from active_components(obj.get("children", ()))

    components = list(active_components(document["objects"]))
    if not any(item["type_id"] == "native:infernux.Camera" for item in components):
        return None
    settings = next((item["data"] for item in components
                     if item["type_id"].endswith(":infernux.renderstack.render_stack:RenderStack")), None)
    if settings is None:
        from infernux.renderstack.render_stack_pipeline import _build_default_graph

        return _build_default_graph()

    from infernux.renderstack.render_effect_compiler import _using_cooked_effect_sources
    from infernux.renderstack.render_stack import RenderStack

    selected = settings.get("pipeline_class_name", RenderStack.DEFAULT_PIPELINE_NAME)
    if selected not in {"Default Forward", "Default Forward+", "Default Deferred"}:
        return None
    with _using_cooked_effect_sources(paths):
        stack = RenderStack()
        try:
            stack._deserialize_fields_document(settings, _skip_on_after_deserialize=True)
            stack.on_after_deserialize()
            return stack.build_graph()
        finally:
            stack.on_destroy()


def _authored_fullscreen_commands(sources):
    for path, text in sources.items():
        if "fullscreen_quad" not in text:
            continue
        for call in ast.walk(ast.parse(text, filename=path)):
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                    and call.func.attr == "fullscreen_quad"):
                continue
            name = call.args[0] if call.args else next(
                (arg.value for arg in call.keywords if arg.arg == "shader"), None)
            if isinstance(name, ast.Constant) and isinstance(name.value, str):
                yield name.value


def _script_programs(path):
    """Explicit pairs selected by procedural materials outside the scene graph."""
    if path is None or not path.is_file():
        return
    entries = json.loads(path.read_bytes())
    if not isinstance(entries, list):
        raise ValueError(f"{path} must be a list of shader programs")
    for index, entry in enumerate(entries):
        if (not isinstance(entry, dict) or set(entry) not in ({"fragment"}, {"fragment", "vertex"})
                or not all(isinstance(name, str) and name.strip() for name in entry.values())):
            raise ValueError(f"{path}[{index}] requires a fragment shader ID and an optional vertex shader ID")
        yield entry["fragment"], entry.get("vertex", "")


def stage_scene_shader_programs(data_root, catalog_path, source_entries, scenes, resource_root, build_cache, web,
                                *, startup_graphics=None, script_sources=None, script_programs=None,
                                script_shader_pairs=None):
    data_root, resource_root = Path(data_root), Path(resource_root)
    records, paths, shader_paths, shader_ids = _cooked_shader_sources(data_root, catalog_path, resource_root)
    fragment_paths = {record["runtime_path"].replace("\\", "/").casefold(): guid for guid, record in records.items()
                      if source_extension(record["runtime_path"]) == ".frag.py"}

    selections = set()

    def shader_guid(ref, suffix):
        if ref.get("guid"):
            return ref["guid"]
        name = ref.get("shader_id")
        if not name:
            return ""
        guid = shader_ids.get((name, suffix))
        if not guid:
            raise ValueError(f"Player material shader is missing or ambiguous: {name} ({suffix})")
        return guid

    def select(fragment, vertex):
        frag = shader_guid(fragment, ".frag.py")
        vert = shader_guid(vertex, ".vert.py")
        selections.add((frag, ""))
        if vert:
            selections.add((vert, ""))
            if vert != shader_ids.get(("infernux/standard", ".vert.py")):
                selections.add((frag, vert))
                return frag, vert

    def material(document):
        stages = document["shaders"]
        select(stages["fragment"], stages["vertex"])

    def select_builtin(fragment, vertex="infernux/standard"):
        select({"shader_id": fragment}, {"shader_id": vertex})

    def select_fullscreen(name):
        guid = name if name in paths else shader_ids.get((name, ".frag.py")) or fragment_paths.get(
            name.replace("\\", "/").casefold())
        if guid:
            selections.add((guid, ""))

    scene_guids = set(scenes)
    scene_documents = set()
    scene_gpu = set()
    component_types = {}
    dependencies = {}

    def visit_object(obj, types):
        for component in obj.get("components", ()):
            type_id = component["type_id"]
            if type_id.startswith("python:"):
                types.add(type_id.split(":", 3)[2])
            kind = type_id.removeprefix("native:infernux.")
            if kind in _IMPLICIT_FRAGMENT:
                for slot in component["data"].get("materials", ()) or (None,):
                    if slot is None:
                        select_builtin(_IMPLICIT_FRAGMENT[kind])
                    elif isinstance(slot, dict):
                        material(slot["material"])
        for child in obj.get("children", ()):
            visit_object(child, types)

    # RenderStack selects these engine-owned passes by ID, outside the scene's
    # material dependency graph. Include modes a Player can enable after boot.
    for (name, suffix), guid in shader_ids.items():
        if (guid and suffix == ".frag.py" and paths[guid].is_relative_to(resource_root)
                and name.startswith("infernux/internal/") and name != "infernux/internal/preview_display"):
            selections.add((guid, ""))
    select_builtin("infernux/post/temporal_aa", "")
    for name in _authored_fullscreen_commands(script_sources or {}):
        select_fullscreen(name)
    for fragment, vertex in _script_programs(script_programs):
        pair = select({"shader_id": fragment}, {"shader_id": vertex})
        if pair and script_shader_pairs is not None:
            script_shader_pairs.append(pair)

    startup_graph = None
    vulkan_graphs = {}
    pending = list(scenes)
    seen = set()
    while pending:
        guid = pending.pop()
        if guid in seen or guid not in records:
            continue
        seen.add(guid)
        entry = source_entries[guid]
        direct = set(entry.get("dependencies", ()))
        dependencies[guid] = direct
        pending.extend(direct)
        path = paths[guid]
        if source_extension(path) == ".frag.py" and (guid, "") not in selections:
            info = read_shader_info(path.read_text(encoding="utf-8-sig"), str(path))
            if info["domain"] == "fullscreen":
                selections.add((guid, ""))
            continue
        kind = logical_type_for_path(records[guid]["runtime_path"])
        if kind == "render_effect":
            from infernux.renderstack.render_effect import RenderEffect
            from infernux.renderstack.render_effect_asset import read_render_effect_document
            from infernux.renderstack.render_effect_compiler import _builtin_render_effect_feature

            effect = read_render_effect_document(str(path))
            pending.extend(ref.guid for ref in effect.dependencies)
            feature = _builtin_render_effect_feature(effect.feature_type)
            if feature is not None:
                instance = feature.instantiate(RenderEffect(effect, guid=guid))
                for name in instance.get_shader_list():
                    select_fullscreen(name)
            continue
        if kind == "render_effect_group":
            from infernux.renderstack.render_effect_asset import read_render_effect_document

            group = read_render_effect_document(str(path))
            pending.extend(entry.asset.guid for entry in group.entries if entry.enabled)
            continue
        if kind not in {"material", "scene", "prefab"}:
            kind = logical_asset_type(entry)
        if path.suffix.casefold() == ".inxparticle" or kind == "particlegraph":
            select_builtin("infernux/particle/unlit", "")
            particle = json.loads(paths[guid].read_bytes())
            for emitter in particle["hir"]["emitters"]:
                for output in emitter["render_plan"]:
                    if output["shader"]:
                        select({"shader_id": output["shader"]}, {})
            continue
        if kind not in {"material", "scene", "prefab"}:
            continue
        document = read_asset_document(str(paths[guid]))
        if kind == "material":
            material(document)
            continue
        document_refs = {ref for ref, _ in _asset_refs(document)}
        direct.update(document_refs)
        pending.extend(document_refs)
        types = component_types.setdefault(guid, set())
        if kind == "scene":
            scene_documents.add(guid)
            if guid in scene_guids and document.get("physics_backend") == "gpu":
                scene_gpu.add(guid)
            # Effect groups can select fullscreen shaders by name. Such a
            # program need not appear among the scene's direct GUID references.
            with using_cooked_shader_sources(resource_root, shader_paths):
                graph = _startup_graph(document, paths)
            if graph is not None:
                for render_pass in graph.passes:
                    for command in render_pass.commands:
                        if command.type == _Infernux.GraphCommandType.FULLSCREEN_QUAD:
                            select_fullscreen(command.shader_name)
                if startup_graphics is not None and guid == scenes[0]:
                    startup_graph = graph
                if not web and guid in scene_guids:
                    vulkan_graphs[guid] = graph
            sky = document.get("environment", {}).get("skyboxMaterialGuid")
            if sky:
                pending.append(sky)
            else:
                select_builtin("infernux/skybox/procedural", "infernux/skybox/vertex")
            for obj in document["objects"]:
                visit_object(obj, types)
        else:
            visit_object(document["root_object"], types)

    with using_cooked_shader_sources(resource_root, shader_paths):
        if selections:
            _Infernux._cook_shader_author_programs(str(data_root), str(resource_root), str(build_cache),
                                                  str(catalog_path), web, sorted(selections))
        if startup_graph is not None:
            recipes = _Infernux._cook_web_startup_graphics(startup_graph, str(data_root), str(resource_root), str(catalog_path))
            if recipes:
                Path(startup_graphics).write_text(recipes, encoding="utf-8")
    plans = []
    for guid in scenes:
        types = set()
        visited = set()
        pending = [guid]
        while pending:
            asset = pending.pop()
            if asset in visited:
                continue
            visited.add(asset)
            types.update(component_types.get(asset, ()))
            # Prefabs introduce component types. A reference to another Scene
            # does not bring that scene's components into this World.
            pending.extend(ref for ref in dependencies.get(asset, ()) if ref not in scene_documents)
        graph = vulkan_graphs.get(guid)
        recipes = (_Infernux._cook_vulkan_startup_graphics([graph], str(data_root), str(resource_root), str(catalog_path))
                   if graph is not None else "")
        plans.append({"scene": guid, "graphics": json.loads(recipes) if recipes else [],
                      "physics_gpu": guid in scene_gpu, "component_types": sorted(types)})
    (data_root / "Library" / SCENE_COMPILATION_FILENAME).write_text(
        json.dumps(plans, separators=(",", ":")), encoding="utf-8",
    )
    return {"required": bool(scene_gpu)}
