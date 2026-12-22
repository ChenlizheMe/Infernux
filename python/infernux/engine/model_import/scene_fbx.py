"""Export the selected scene hierarchy through the editor's Blender toolchain."""

from __future__ import annotations

from itertools import combinations
import json
from math import sqrt
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread

from infernux.debug import Debug
from infernux.engine.i18n import t
from infernux.lib import MeshRenderer, SceneManager

from .toolchain import get_blender_executable


def _selected_roots(objects):
    selected_ids = {obj.id for obj in objects}
    for obj in objects:
        parent = obj.get_parent()
        while parent is not None and parent.id not in selected_ids:
            parent = parent.get_parent()
        if parent is None:
            yield obj


def _mesh_payload(renderer):
    indices = renderer.get_indices()
    if not indices:
        return None

    asset = renderer.get_mesh_asset()
    parts = []
    if asset is not None and asset.submesh_count:
        selected = renderer.submesh_index
        if 0 <= selected < asset.submesh_count:
            info = asset.get_submesh(selected)
            parts.append((info["index_start"], info["index_count"], 0))
        else:
            node = renderer.model_node_group
            local_slots = {}
            for index in range(asset.submesh_count):
                info = asset.get_submesh(index)
                slot = info["material_slot"]
                if node >= 0:
                    if info["node_group"] != node:
                        continue
                    slot = local_slots.setdefault(slot, len(local_slots))
                parts.append((info["index_start"], info["index_count"], slot))
    else:
        parts.append((0, len(indices), 0))

    positions = renderer.get_positions()
    normals = renderer.get_normals()
    uvs = renderer.get_uvs()
    pivot = tuple(renderer.mesh_pivot_offset) if renderer.submesh_index >= 0 and asset else (0.0, 0.0, 0.0)
    vertex_map = {}
    vertices, export_normals, export_uvs, triangles, face_materials = [], [], [], [], []
    materials = {}
    for start, count, slot in parts:
        if not count:
            continue
        if slot not in materials:
            material = renderer.get_effective_material(slot)
            color = (
                tuple(material.get_color("baseColor"))
                if material is not None and material.has_property("baseColor")
                else (0.8, 0.8, 0.8, 1.0)
            )
            materials[slot] = (len(materials), material.name if material else "Default", color)
        for first in range(start, start + count, 3):
            face = []
            for source in indices[first:first + 3]:
                if source not in vertex_map:
                    vertex_map[source] = len(vertices)
                    vertices.append(tuple(a + b for a, b in zip(positions[source], pivot)))
                    export_normals.append(normals[source])
                    export_uvs.append(uvs[source])
                face.append(vertex_map[source])
            triangles.append(face)
            face_materials.append(materials[slot][0])
    if not triangles:
        return None
    return {
        "vertices": vertices,
        "normals": export_normals,
        "uvs": export_uvs,
        "triangles": triangles,
        "face_materials": face_materials,
        "materials": [(name, color) for _, name, color in materials.values()],
    }


def _has_shear(matrix):
    axes = [matrix[start:start + 3] for start in (0, 4, 8)]
    for first, second in combinations(axes, 2):
        dot = sum(a * b for a, b in zip(first, second))
        length_product = sqrt(sum(a * a for a in first) * sum(b * b for b in second))
        if abs(dot) > 1e-6 * length_product:
            return True
    return False


def _node_entry(obj, parent, world=None):
    transform = obj.transform
    entry = {"name": obj.name, "parent": parent, "meshes": []}
    if parent is None:
        matrix = world if world is not None else transform.local_to_world_matrix()
        entry["world"] = [matrix[row::4] for row in range(4)]
    else:
        rotation = transform.local_rotation
        entry["local"] = (
            tuple(transform.local_position),
            (rotation.w, rotation.x, rotation.y, rotation.z),
            tuple(transform.local_scale),
        )
    return entry


def _parent_context(obj, world, nodes, context_nodes):
    parent = obj.get_parent()
    if parent is None or not _has_shear(world):
        return None

    # FBX object transforms cannot encode shear directly. Keep the original
    # ancestors as empties so their local transforms compose to the same shape.
    chain = []
    while parent is not None and parent.id not in context_nodes:
        chain.append(parent)
        parent = parent.get_parent()
    index = context_nodes[parent.id] if parent is not None else None
    for ancestor in reversed(chain):
        entry = _node_entry(ancestor, index)
        index = len(nodes)
        context_nodes[ancestor.id] = index
        nodes.append(entry)
    return index


def _snapshot(roots):
    nodes = []
    context_nodes = {}
    pending = [(obj, None) for obj in reversed(roots)]
    while pending:
        obj, parent = pending.pop()
        world = None
        if parent is None:
            world = obj.transform.local_to_world_matrix()
            parent = _parent_context(obj, world, nodes, context_nodes)
        entry = _node_entry(obj, parent, world)
        entry["meshes"] = [
            mesh for renderer in obj.get_components(MeshRenderer)
            if (mesh := _mesh_payload(renderer)) is not None
        ]
        index = len(nodes)
        nodes.append(entry)
        pending.extend((child, index) for child in reversed(obj.get_children()))
    return nodes


def write_fbx(blender: str, nodes: list, destination: Path) -> None:
    """Write the completed binary FBX into place after the exporter succeeds."""
    script = Path(__file__).with_name("_blender_fbx_export.py").resolve()
    with TemporaryDirectory(prefix=".infernux-fbx-", dir=destination.parent) as directory:
        staging = Path(directory)
        source = staging / "scene.json"
        output = staging / "scene.fbx"
        with source.open("w", encoding="utf-8") as stream:
            json.dump(nodes, stream, ensure_ascii=False, separators=(",", ":"))
        result = subprocess.run(
            [
                blender, "--background", "--factory-startup", "--disable-autoexec",
                "--python-exit-code", "1", "--python", str(script), "--",
                str(source), str(output),
            ],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode != 0 or not output.is_file():
            detail = (result.stderr or result.stdout).strip()
            raise RuntimeError(detail or f"Blender exited with status {result.returncode}")
        os.replace(output, destination)


def _finish_export(blender, nodes, destination):
    try:
        write_fbx(blender, nodes, destination)
    except (OSError, RuntimeError, ValueError) as exc:
        Debug.log_error(t("hierarchy.export_fbx.failed").format(error=exc))
    else:
        Debug.log(t("hierarchy.export_fbx.complete").format(path=destination))


def export_hierarchy_selection(context, project_path: str) -> bool:
    from infernux.engine.ui._dialogs import save_file_dialog

    blender = get_blender_executable()
    if not blender:
        Debug.log_warning(t("hierarchy.export_fbx.no_blender"))
        return False

    scene_manager = SceneManager.instance()
    objects = [
        obj for target in context.selection.targets
        if (obj := scene_manager.find_runtime_object_by_id(target.scene_object_id())) is not None
    ]
    roots = list(_selected_roots(objects))
    nodes = _snapshot(roots)
    if not any(node["meshes"] for node in nodes):
        Debug.log_warning(t("hierarchy.export_fbx.no_mesh"))
        return False

    name = (
        re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", roots[0].name).strip(" .")
        if len(roots) == 1 else "Selection"
    )
    path = save_file_dialog(
        title=t("hierarchy.export_fbx"),
        win32_filter="FBX (*.fbx)\0*.fbx\0\0",
        initial_dir=project_path,
        default_filename=f"{name or 'Selection'}.fbx",
        default_ext="fbx",
        tk_filetypes=[("FBX", "*.fbx")],
    )
    if not path:
        return False
    destination = Path(path).resolve()
    if destination.suffix.casefold() != ".fbx":
        Debug.log_warning(t("hierarchy.export_fbx.extension"))
        return False
    Thread(
        target=_finish_export, args=(blender, nodes, destination),
        name="FBX export", daemon=True,
    ).start()
    return True
