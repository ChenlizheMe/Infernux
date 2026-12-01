"""Cook the built-in render passes and material programs used by a Player."""

import json
from pathlib import Path

from infernux._compiler.shader_info import read_shader_info
from infernux._compiler.shader_library import using_cooked_shader_sources
from infernux._source_kinds import source_extension
from infernux.core.asset_document import read_asset_document
from infernux.engine.runtime_artifact_catalog import _asset_refs, logical_asset_type, logical_type_for_path
from infernux.lib import _Infernux

WEB_STARTUP_GRAPHICS_FILENAME = "StartupGraphics.json"


_IMPLICIT_FRAGMENT = {
    "MeshRenderer": "infernux/lit", "SkinnedMeshRenderer": "infernux/lit",
    "SpriteRenderer": "infernux/unlit", "LineRenderer": "infernux/unlit", "TrailRenderer": "infernux/unlit",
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


def stage_scene_shader_programs(data_root, catalog_path, source_entries, scenes, resource_root, build_cache, web,
                                *, startup_graphics=None):
    data_root, resource_root = Path(data_root), Path(resource_root)
    records, paths, shader_paths, shader_ids = _cooked_shader_sources(data_root, catalog_path, resource_root)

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

    def material(document):
        stages = document["shaders"]
        select(stages["fragment"], stages["vertex"])

    def select_builtin(fragment, vertex="infernux/standard"):
        select({"shader_id": fragment}, {"shader_id": vertex})

    def visit_object(obj):
        for component in obj.get("components", ()):
            kind = component["type_id"].removeprefix("native:infernux.")
            if kind in _IMPLICIT_FRAGMENT:
                for slot in component["data"].get("materials", ()) or (None,):
                    if slot is None:
                        select_builtin(_IMPLICIT_FRAGMENT[kind])
                    elif isinstance(slot, dict):
                        material(slot["material"])
        for child in obj.get("children", ()):
            visit_object(child)

    # RenderStack selects these engine-owned passes by ID, outside the scene's
    # material dependency graph. Include modes a Player can enable after boot.
    for (name, suffix), guid in shader_ids.items():
        if (guid and suffix == ".frag.py" and paths[guid].is_relative_to(resource_root)
                and name.startswith("infernux/internal/") and name != "infernux/internal/preview_display"):
            selections.add((guid, ""))
    select_builtin("infernux/post/temporal_aa", "")

    pending = list(scenes)
    seen = set()
    while pending:
        guid = pending.pop()
        if guid in seen or guid not in records:
            continue
        seen.add(guid)
        entry = source_entries[guid]
        pending.extend(entry.get("dependencies", ()))
        path = paths[guid]
        if source_extension(path) == ".frag.py" and (guid, "") not in selections:
            info = read_shader_info(path.read_text(encoding="utf-8-sig"), str(path))
            if info["domain"] == "fullscreen":
                selections.add((guid, ""))
            continue
        kind = logical_type_for_path(records[guid]["runtime_path"])
        if kind not in {"material", "scene", "prefab"}:
            kind = logical_asset_type(entry)
        if kind == "particlegraph":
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
        pending.extend(ref for ref, _ in _asset_refs(document))
        if kind == "scene":
            sky = document.get("environment", {}).get("skyboxMaterialGuid")
            if sky:
                pending.append(sky)
            else:
                select_builtin("infernux/skybox/procedural", "infernux/skybox/vertex")
            for obj in document["objects"]:
                visit_object(obj)
        else:
            visit_object(document["root_object"])

    with using_cooked_shader_sources(resource_root, shader_paths):
        graph = None
        if startup_graphics is not None and scenes and scenes[0] in paths:
            graph = _startup_graph(read_asset_document(str(paths[scenes[0]])), paths)
        if graph is not None:
            for render_pass in graph.passes:
                for command in render_pass.commands:
                    if command.type == _Infernux.GraphCommandType.FULLSCREEN_QUAD:
                        name = command.shader_name
                        guid = name if name in paths else shader_ids.get((name, ".frag.py"))
                        if guid:
                            selections.add((guid, ""))

        if selections:
            _Infernux._cook_shader_author_programs(str(data_root), str(resource_root), str(build_cache),
                                                  str(catalog_path), web, sorted(selections))
        if graph is not None:
            recipes = _Infernux._cook_web_startup_graphics(graph, str(data_root), str(resource_root), str(catalog_path))
            if recipes:
                Path(startup_graphics).write_text(recipes, encoding="utf-8")
