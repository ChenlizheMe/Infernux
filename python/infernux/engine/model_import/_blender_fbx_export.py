"""Build a temporary Blender scene from editor geometry and export a binary FBX."""

import json
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Quaternion


# Infernux uses +Y up and +Z forward. Blender uses +Z up and +Y forward.
_TO_BLENDER = Matrix(((1, 0, 0, 0), (0, 0, 1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))


def _mesh_from_snapshot(name, data, materials):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(
        [(x, z, y) for x, y, z in data["vertices"]],
        [],
        [(a, c, b) for a, b, c in data["triangles"]],
    )
    mesh.update()

    for material_name, color in data["materials"]:
        key = (material_name, tuple(color))
        material = materials.get(key)
        if material is None:
            material = bpy.data.materials.new(material_name)
            material.diffuse_color = color
            material.use_nodes = True
            shader = material.node_tree.nodes.get("Principled BSDF")
            shader.inputs["Base Color"].default_value = color
            materials[key] = material
        mesh.materials.append(material)
    mesh.polygons.foreach_set("material_index", data["face_materials"])
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.normals_split_custom_set_from_vertices([(x, z, y) for x, y, z in data["normals"]])
    uv = mesh.uv_layers.new(name="UVMap")
    uv.uv.foreach_set("vector", [v for loop in mesh.loops for v in data["uvs"][loop.vertex_index]])
    return mesh


def main():
    snapshot, output = sys.argv[sys.argv.index("--") + 1:]
    nodes = json.loads(Path(snapshot).read_text(encoding="utf-8"))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    materials = {}
    objects = []
    for entry in nodes:
        name = entry["name"]
        meshes = [_mesh_from_snapshot(name, data, materials) for data in entry["meshes"]]
        obj = bpy.data.objects.new(name, meshes[0] if len(meshes) == 1 else None)
        scene.collection.objects.link(obj)
        if entry["parent"] is None:
            matrix = Matrix(entry["world"])
        else:
            obj.parent = objects[entry["parent"]]
            position, rotation, scale = entry["local"]
            matrix = Matrix.LocRotScale(position, Quaternion(rotation), scale)
        obj.matrix_basis = _TO_BLENDER @ matrix @ _TO_BLENDER
        objects.append(obj)
        if len(meshes) > 1:
            for index, mesh in enumerate(meshes, start=1):
                child = bpy.data.objects.new(f"{name} ({index})", mesh)
                scene.collection.objects.link(child)
                child.parent = obj

    result = bpy.ops.export_scene.fbx(
        filepath=output, check_existing=False, object_types={"EMPTY", "MESH"},
        apply_scale_options="FBX_SCALE_UNITS", bake_anim=False,
    )
    if result != {"FINISHED"}:
        raise RuntimeError(f"Blender FBX export did not finish: {result}")


if __name__ == "__main__":
    main()
