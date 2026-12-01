"""Check that a second GPU vertex publication refits BLAS and TLAS in place."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

import infernux as inx
from infernux.core.assets import AssetManager
from infernux.lib import PrimitiveType, SceneManager, Vector3
from infernux.renderstack import RenderPipeline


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


def main():
    with TemporaryDirectory(prefix="infernux-ray-deformation-") as directory:
        project = Path(directory)
        for name in ("Assets", "Packages", "ProjectSettings"):
            (project / name).mkdir()
        shader_path = project / "Assets/world_ray_deformation.frag.py"
        shader_path.write_text(SHADER, encoding="ascii")

        frontend = inx.Engine()
        native = frontend.get_native_engine()
        buffer = None
        try:
            frontend.init_renderer(64, 64, directory)
            frontend.resize_game_render_target(64, 64)
            native.set_scene_view_visible(False)
            native.set_game_camera_enabled(True)
            shader = AssetManager.import_asset(str(shader_path), database=frontend.get_asset_database())
            assert shader, shader.error
            scene = SceneManager.instance().get_active_scene()
            for obj in scene.get_root_objects():
                scene.destroy_game_object(obj)
            camera = scene.create_game_object("Ray deformation camera")
            camera.transform.position = Vector3(0, 0, -5)
            camera.add_component("Camera")
            renderer = scene.create_primitive(PrimitiveType.Cube, "Deformed cube").get_component("MeshRenderer")
            buffer = renderer.create_vertex_buffer(device="gpu")
            vertices = buffer.get_data().numpy(copy=True)
            vertices[:, 0] += 8
            buffer.set_data(vertices)
            renderer.set_vertex_buffer(buffer, (-32, -2, -2), (32, 2, 2), space="local")

            frontend.set_render_pipeline(RayDeformationGraph())
            deadline = monotonic() + 15
            receipt = None
            observed_first = False
            observed_second = False
            failure = None

            def after_draw():
                nonlocal receipt, observed_first, observed_second, failure
                try:
                    if monotonic() >= deadline:
                        raise AssertionError(f"GPU vertex update did not reach the ray geometry (first={observed_first})")
                    if receipt is None:
                        if native.game_presentation_ready:
                            receipt = frontend.request_render_target_readback(True)
                        return
                    if not receipt.done:
                        return
                    color = receipt.result_numpy()[32, 32, :3]
                    receipt = None
                    if np.allclose(color, (0, 1, 0), atol=.01):
                        if not observed_first:
                            observed_first = True
                            vertices[:, 0] += 8
                            buffer.set_data(vertices)
                    elif observed_first and np.allclose(color, (0, 0, 1), atol=.01):
                        observed_second = True
                        native.exit()
                    else:
                        raise AssertionError(f"Presented an incomplete ray geometry page: {color}")
                except BaseException as error:
                    failure = error
                    native.exit()

            native.set_post_draw_callback(after_draw)
            native.run()
            if failure is not None:
                raise failure
            assert observed_second
            print("Both GPU vertex publications reached the rendered BLAS and TLAS bounds")
        finally:
            frontend.set_render_pipeline(None)
            if buffer is not None:
                renderer.clear_vertex_buffer()
                buffer.close()
            inx.compute._release_engine_resources()
            native.cleanup()


if __name__ == "__main__":
    main()
