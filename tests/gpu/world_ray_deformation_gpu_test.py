"""Check GPU vertex and instance pose publications through the world ray graph."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from renderer_fixture import GameFrames
import infernux as inx
from infernux.core.assets import AssetManager
from infernux.lib import PrimitiveType, SceneManager, Vector3
from infernux.renderstack import RenderPipeline
from infernux.renderstack._pipeline_common import bind_ray_world


SHADER = '''import infernux.shader as shader

class WorldRayDeformation(shader.fullscreen):
    shader_id = "tests/world_ray_deformation"
    page = shader.input("world_ray_geometry", shader.Buffer[shader.uvec4])

    def main(self, uv: shader.vec2) -> shader.vec4:
        geometry = self.page[0]
        if geometry.w != 1 or geometry.x != 0:
            return shader.vec4(1.0, 0.0, 0.0, 1.0)
        root = self.page[geometry.z + 3].x
        if root <= 2147483647:
            return shader.vec4(1.0, 0.0, 0.0, 1.0)
        streams = self.page[root & 2147483647]
        low = shader.as_float(self.page[streams.x].x)
        high = shader.as_float(self.page[streams.x + 1].x)
        vertex = shader.as_float(self.page[streams.y].x)
        world_low = shader.as_float(self.page[geometry.y].x)
        world_high = shader.as_float(self.page[geometry.y + 1].x)
        if vertex >= low and vertex <= high and world_low <= low and world_high >= high:
            if world_low >= low - 0.01 and world_high <= high + 0.01:
                if low == 7.5 and high == 8.5:
                    return shader.vec4(0.0, 1.0, 0.0, 1.0)
                if low == 15.5 and high == 16.5:
                    return shader.vec4(0.0, 0.0, 1.0, 1.0)
        return shader.vec4(1.0, 0.0, 0.0, 1.0)
'''


class RayDeformationGraph(RenderPipeline):
    name = "World Ray Deformation Probe"

    def define_topology(self, graph):
        graph.set_msaa_samples(1)
        color = graph.create_texture("color", camera_target=True)
        page = graph._create_world_ray_geometry()
        with graph.add_pass("ReadRefittedRayGeometry") as draw:
            draw.set_buffer("page", page)
            draw.write_color(color)
            draw.fullscreen_quad("tests/world_ray_deformation")
        graph.set_output(color)


POSE_SHADER = '''import infernux.shader as shader

class WorldRayPose(shader.fullscreen):
    shader_id = "tests/world_ray_pose"
    page = shader.input("world_ray_geometry", shader.Buffer[shader.uvec4])

    def main(self, uv: shader.vec2) -> shader.vec4:
        origin_xy = shader.vec2(0.1875, 0.125)
        expected_z = -0.5
        if uv.x >= 0.3333:
            x = 5.25 if uv.x < 0.6667 else -6.75
            origin_xy = shader.vec2(x, -0.5)
            expected_z = -0.25
        origin = shader.vec3(origin_xy, -5.0)
        hit = shader.ray.trace_closest(origin, shader.vec3(0.0, 0.0, 1.0),
                                       0.0, 10.0, shader.uint(0xffffffff), 0.0)
        if not hit.available:
            return shader.vec4(1.0, 0.0, 0.0, 1.0)
        if not hit.found:
            return shader.vec4(0.0, 0.0, 0.0, 1.0)
        expected = shader.vec3(origin_xy, expected_z)
        if shader.length(hit.position_ws - expected) > 0.001 or shader.abs(hit.distance - (5.0 + expected_z)) > 0.001:
            return shader.vec4(1.0, 1.0, 0.0, 1.0)
        # Find the hit by stable surface identity, independent of TLAS leaf order.
        matched = False
        for index in range(2):
            instance = self.page[0].z + shader.uint(7 * index)
            metadata = self.page[instance + 3]
            if metadata.y == hit.surface_id:
                matched = True
                forward_x = shader.as_float(self.page[instance + 4])
                forward_y = shader.as_float(self.page[instance + 5])
                forward_z = shader.as_float(self.page[instance + 6])
                if uv.x >= 0.3333:
                    expected_x = 6.0 if uv.x < 0.6667 else -6.0
                    inverse_x = shader.as_float(self.page[instance])
                    inverse_y = shader.as_float(self.page[instance + 1])
                    inverse_z = shader.as_float(self.page[instance + 2])
                    if shader.length(forward_x - shader.vec4(0, -3, 0, expected_x)) > 0.001:
                        return shader.vec4(1.0, 0.0, 1.0, 1.0)
                    if shader.length(forward_y - shader.vec4(-2, 0, 0, 0)) > 0.001 or shader.length(forward_z - shader.vec4(0, 0, 0.5, 0)) > 0.001:
                        return shader.vec4(1.0, 0.0, 1.0, 1.0)
                    if shader.length(inverse_x - shader.vec4(0, -0.5, 0, 0)) > 0.001 or shader.length(inverse_y - shader.vec4(-1.0 / 3.0, 0, 0, expected_x / 3.0)) > 0.001:
                        return shader.vec4(1.0, 0.0, 1.0, 1.0)
                    if shader.length(inverse_z - shader.vec4(0, 0, 2, 0)) > 0.001 or (metadata.w & 2147483648) == 0:
                        return shader.vec4(1.0, 0.0, 1.0, 1.0)
                elif shader.length(forward_x - shader.vec4(1, 0, 0, 0)) > 0.001 or shader.length(forward_y - shader.vec4(0, 1, 0, 0)) > 0.001 or shader.length(forward_z - shader.vec4(0, 0, 1, 0)) > 0.001:
                    return shader.vec4(1.0, 0.0, 1.0, 1.0)
        if not matched:
            return shader.vec4(1.0, 0.0, 1.0, 1.0)
        return shader.vec4(shader.float(hit.surface_id & 255) / 255.0, 1.0, 1.0, 1.0)
'''


class RayPoseGraph(RenderPipeline):
    name = "World Ray Pose Probe"

    def define_topology(self, graph):
        graph.set_msaa_samples(1)
        color = graph.create_texture("color", camera_target=True)
        world = graph._create_world_ray_lit()
        with graph.add_pass("TraceRigidPoses") as draw:
            bind_ray_world(draw, world)
            draw.set_buffer("page", world["world_ray_geometry"])
            draw.write_color(color)
            draw.fullscreen_quad("tests/world_ray_pose")
        graph.set_output(color)


def device_pose_inputs(x, resources, first_model=1):
    # Element one uses different physical model rows across publications. Its
    # bounds stay at row one; other rows describe a distant object.
    models = np.tile(np.eye(4, dtype=np.float32).reshape(1, 16), (first_model + 2, 1))
    models[:, 12] = 100
    # Column-major Rz(90 degrees) times scale(-2, 3, 0.5).
    models[first_model + 1] = [0, -2, 0, 0, -3, 0, 0, 0, 0, 0, .5, 0, x, 0, 0, 1]
    bounds = np.array([[99.5, -.5, -.5, 0, 100.5, .5, .5, 0],
                       [x - 3, -2, -.25, 0, x, 0, -.25, 0]], dtype=np.float32)
    allocation = resources.enter_context(inx.buffer(shape=models.shape, dtype="float32", device="gpu", data=models))
    model_view = resources.enter_context(allocation.view(offset=16 * first_model, shape=(2, 16)))
    bound_buffer = resources.enter_context(inx.buffer(shape=bounds.shape, dtype="float32", device="gpu", data=bounds))
    return model_view, bound_buffer


def main():
    scratch = Path(__file__).resolve().parents[2] / "out" / "gpu-tests"
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="infernux-ray-deformation-", dir=scratch) as directory:
        project = Path(directory)
        for name in ("Assets", "Packages", "ProjectSettings"):
            (project / name).mkdir()
        shader_path = project / "Assets/world_ray_deformation.frag.py"
        shader_path.write_text(SHADER, encoding="ascii")
        pose_shader_path = project / "Assets/world_ray_pose.frag.py"
        pose_shader_path.write_text(POSE_SHADER, encoding="ascii")

        frontend = inx.Engine()
        native = frontend.get_native_engine()
        buffer = None
        pose_renderer = None
        poses = None
        resources = ExitStack()
        try:
            frontend.init_renderer(64, 64, directory)
            frontend.resize_game_render_target(64, 64)
            native.set_scene_view_visible(False)
            native.set_game_camera_enabled(True)
            shader = AssetManager.import_asset(str(shader_path), database=frontend.get_asset_database())
            assert shader, shader.error
            pose_shader = AssetManager.import_asset(str(pose_shader_path), database=frontend.get_asset_database())
            assert pose_shader, pose_shader.error
            scene = SceneManager.instance().get_active_scene()
            for obj in scene.get_root_objects():
                scene.destroy_game_object(obj)
            camera = scene.create_game_object("Ray deformation camera")
            camera.transform.position = Vector3(0, 0, -5)
            camera.add_component("Camera")
            renderer = scene.create_primitive(PrimitiveType.Cube, "Deformed cube").get_component(inx.MeshRenderer)
            buffer = renderer.create_vertex_buffer(device="gpu")
            vertices = buffer.get_data().numpy(copy=True)
            vertices[:, 0] += 8
            buffer.set_data(vertices)
            renderer.set_vertex_buffer(buffer, (-32, -2, -2), (32, 2, 2), space="local")

            frontend.set_render_pipeline(RayDeformationGraph())
            deadline = monotonic() + 15
            receipt = None
            stage = "first vertex"
            identities = None
            pose_readback_bytes = None
            failure = None

            game_frames = GameFrames(native)

            def after_draw():
                nonlocal receipt, stage, poses, pose_renderer, deadline, failure, identities, pose_readback_bytes
                try:
                    if monotonic() >= deadline:
                        raise AssertionError(f"Timed out waiting for {stage} publication in the ray graph")
                    if receipt is None:
                        if game_frames.advance():
                            receipt = frontend.request_render_target_readback(True)
                        return
                    if not receipt.done:
                        return
                    probes = receipt.result_numpy()[32, [8, 32, 55], :3].copy()
                    receipt = None
                    if stage in ("first vertex", "second vertex"):
                        if np.allclose(probes, (0, 1, 0), atol=.01):
                            if stage == "second vertex":
                                return
                            vertices[:, 0] += 8
                            buffer.set_data(vertices)
                            stage = "second vertex"
                            game_frames.mark_changed()
                            return
                        if stage != "second vertex" or not np.allclose(probes, (0, 0, 1), atol=.01):
                            raise AssertionError(f"Incomplete deformed BLAS or TLAS: {probes}")

                        # Both instances share an asymmetric triangle. Its local positive
                        # quadrant maps into negative world X/Y only with the supplied pose.
                        renderer.clear_vertex_buffer()
                        triangle = inx.Mesh.from_data(
                            np.array([[0, 0, -.5], [1, 0, -.5], [0, 1, -.5]], dtype=np.float32),
                            np.array([0, 1, 2], dtype=np.uint32),
                            normals=np.array([[0, 0, 1]] * 3, dtype=np.float32),
                        )
                        renderer.mesh = triangle
                        moving = scene.create_game_object("Device pose triangle")
                        moving.transform.position = Vector3(100, 0, 0)
                        pose_renderer = moving.add_component(inx.MeshRenderer)
                        pose_renderer.mesh = triangle
                        material = inx.Material.create_lit()
                        material.cull_mode = 0
                        renderer.set_material(0, material)
                        pose_renderer.set_material(0, material)
                        poses = inx.compute.PoseBuffer(*device_pose_inputs(6, resources))
                        pose_renderer.set_pose_buffer(poses, 1)
                        pose_readback_bytes = inx.compute.statistics().readback_bytes
                        frontend.set_render_pipeline(RayPoseGraph())
                        stage = "first pose"
                        game_frames.mark_changed()
                        deadline = monotonic() + 30
                        return

                    # Sample the static triangle and the two device-space target
                    # positions from the same presented frame.
                    assert inx.compute.statistics().readback_bytes == pose_readback_bytes, "Ray pose updates read back a compute buffer"
                    hit, miss = (1, 1), (0, 0)
                    if np.allclose(probes[:, 1:], (hit, hit, miss), atol=.01):
                        if stage == "first pose":
                            identities = probes[:2, 0].copy()
                            assert identities[0] != identities[1], "Static and device surfaces lost distinct identities"
                            poses.publish(*device_pose_inputs(-6, resources, first_model=3))
                            stage = "second pose"
                            game_frames.mark_changed()
                        elif stage == "third pose":
                            np.testing.assert_array_equal(probes[:2, 0], identities)
                            stage = "complete"
                            native.exit()
                        return
                    if stage in ("second pose", "third pose") and np.allclose(probes[:, 1:], (hit, miss, hit), atol=.01):
                        np.testing.assert_array_equal(probes[[0, 2], 0], identities)
                        if stage == "second pose":
                            poses.publish(*device_pose_inputs(6, resources, first_model=2))
                            stage = "third pose"
                            game_frames.mark_changed()
                        return
                    if stage == "first pose" and np.allclose(probes, (0, 0, 1), atol=.01):
                        return  # A readback can still belong to the preceding graph.
                    raise AssertionError(f"Wrong closest hits for {stage} (static, old, new): {probes}")
                except BaseException as error:
                    failure = error
                    native.exit()

            native.set_post_draw_callback(after_draw)
            native.run()
            if failure is not None:
                raise failure
            assert stage == "complete"
            print("GPU vertex refits and three device poses reached the world ray queries with stable surface IDs and no compute readback")
        finally:
            frontend.set_render_pipeline(None)
            if pose_renderer is not None:
                pose_renderer.clear_pose_buffer()
            poses = None
            resources.close()
            if buffer is not None:
                renderer.clear_vertex_buffer()
                buffer.close()
            inx.compute._release_engine_resources()
            native.cleanup()


if __name__ == "__main__":
    main()
