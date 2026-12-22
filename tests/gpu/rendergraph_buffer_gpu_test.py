"""Render graph buffer publication, repeated uploads and deterministic teardown."""
import argparse
import tempfile
from pathlib import Path
from time import monotonic

import numpy as np
import infernux as inx
from infernux import Engine
from infernux.core.assets import AssetManager
from infernux.lib import ConsolePanel, SceneManager, Vector3
from infernux.renderstack import RenderPipeline, RenderStack
from infernux.renderstack.render_stack_pipeline import RenderStackPipeline

SHADER = '''import infernux.shader as shader

class BufferColor(shader.fullscreen):
    shader_id = "test/graph/buffer_color"
    hidden = True
    values = shader.input("Values", shader.Buffer[shader.uint])

    def main(self, uv: shader.vec2) -> shader.vec4:
        color = shader.vec4(float(self.values[0]), float(self.values[1]),
                            float(self.values[2]), float(self.values[3]))
        return color / 255.0 if len(self.values) == 4 else shader.vec4(0.0)
'''

VECTOR_SHADER = '''import infernux.shader as shader

class BufferColor(shader.fullscreen):
    shader_id = "test/graph/buffer_color"
    hidden = True
    values = shader.input("Values", shader.Buffer[shader.vec3])

    def main(self, uv: shader.vec2) -> shader.vec4:
        return shader.vec4(self.values[0], self.values[1].x) / 255.0 if len(self.values) == 2 else shader.vec4(0.0)
'''

class GraphBufferAudit(RenderPipeline):
    name = "Graph Buffer Audit"

    def define_topology(self, graph):
        self.build_count += 1
        source = graph.import_buffer("source_values", self.values)
        if self.copy_values:
            output = graph.create_buffer("copied_values", self.values.nbytes)
            with graph.add_copy_pass("CopyValues") as render_pass:
                render_pass.copy_buffer(source, output)
        else:
            output = source
        result = self.publish_result("values", {"values": output})
        color = graph.create_texture("color", camera_target=True)
        with graph.add_pass("BufferColor") as render_pass:
            render_pass.set_buffer("values", result.sample("values"))
            render_pass.write_color(color)
            render_pass.fullscreen_quad("test/graph/buffer_color")
        with graph.add_present_pass("Present") as render_pass:
            render_pass.present(color)

def expected_color(values):
    linear = values[:3].astype(np.float32) / 255
    return np.where(linear <= .0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - .055)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', choices=('copy', 'direct'), required=True)
    parser.add_argument('--completion', choices=('pending', 'completed'), required=True)
    parser.add_argument('--layout', choices=('scalar', 'vec3'), default='scalar')
    parser.add_argument('--view', action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="infernux-graph-buffer-") as root:
        project = Path(root)
        for directory in ("Assets", "Packages", "ProjectSettings"):
            (project / directory).mkdir()
        shader = project / 'Assets/buffer_color.frag.py'
        shader.write_text(SHADER if args.layout == 'scalar' else VECTOR_SHADER, encoding='ascii')
        frontend = Engine()
        engine = frontend.get_native_engine()
        console = ConsolePanel()
        values = None
        allocation = None
        stack = None
        failures = []
        completed = False
        try:
            frontend.init_renderer(64, 48, str(project))
            frontend.resize_game_render_target(64, 48)
            engine.set_editor_fps_cap(240.0)
            engine.set_editor_idle_fps(0.0)
            scene = SceneManager.instance().get_active_scene()
            for obj in scene.get_root_objects():
                scene.destroy_game_object(obj)
            imported = AssetManager.import_asset(str(shader), database=frontend.get_asset_database())
            assert imported, imported.error
            camera = scene.create_game_object('Buffer Camera')
            camera.transform.position = Vector3(0, 0, -5)
            scene.main_camera = camera.add_component('Camera')
            engine.set_game_camera_enabled(True)
            initial = np.array([51,102,153,255], dtype=np.uint32)
            changed = np.array([153,51,102,255], dtype=np.uint32)
            def storage(color):
                return (color if args.layout == 'scalar' else
                        np.array([color[:3], [color[3], 0, 0]], dtype=np.float32))
            payload = storage(initial)
            count = len(payload)
            if args.view:
                payload = np.concatenate((np.zeros_like(payload[:1]), payload))
            allocation = inx.buffer(shape=len(payload), dtype=np.uint32 if args.layout == 'scalar' else inx.compute.vec3,
                                    device='gpu', data=payload)
            values = allocation.view(offset=int(args.view), count=count)
            if args.completion == 'completed':
                np.testing.assert_array_equal(values.get_data().numpy(), storage(initial))
            stack = RenderStack()
            scene.create_game_object('Buffer RenderStack').add_py_component(stack)
            stack.set_pipeline('Graph Buffer Audit')
            pipeline = stack.pipeline
            pipeline.values, pipeline.build_count = values, 0
            pipeline.copy_values = args.check == 'copy'
            frontend.set_render_pipeline(RenderStackPipeline())
            world = SceneManager.instance()._authoring_runtime_world_id
            previous_sequence = engine._game_screen_status(world)["accepted_sequence"]
            ticket, phase = None, 0
            deadline = monotonic() + 30
            builds = None
            def after_draw():
                nonlocal ticket, previous_sequence, phase, completed, builds
                try:
                    engine.request_full_speed_frame()
                    screen = engine._game_screen_status(world)
                    if monotonic() > deadline:
                        raise AssertionError(f'Graph buffer readback timed out in phase {phase}: {screen}')
                    if ticket is None and engine.game_presentation_ready and screen["completed_sequence"] > previous_sequence:
                        ticket = frontend.request_render_target_readback(True)
                    elif ticket is not None and ticket.done:
                        assert not ticket.error, ticket.error
                        pixels = ticket.result_numpy().copy().astype(np.float32)
                        expected = expected_color(initial if phase % 2 == 0 else changed)
                        print('Graph Buffer',phase,'center',pixels[24,32].tolist(),'builds',pipeline.build_count,flush=True)
                        errors = [entry for entry in console._get_visible_log_snapshot(1000) if entry['level'] in ('ERROR','FATAL')]
                        assert not errors, errors
                        np.testing.assert_allclose(pixels[..., :3], np.broadcast_to(expected, pixels[..., :3].shape), atol=.003)
                        if builds is None:
                            builds = pipeline.build_count
                        else:
                            assert pipeline.build_count == builds, 'Buffer update rebuilt graph topology'
                        if phase < 5:
                            next_values = changed if phase % 2 == 0 else initial
                            values.set_data(storage(next_values))
                            if args.completion == 'completed':
                                # A collected upload still needs GPU visibility
                                # when another queue later consumes the buffer.
                                np.testing.assert_array_equal(values.get_data().numpy(), storage(next_values))
                            previous_sequence = engine._game_screen_status(world)["accepted_sequence"]
                            ticket, phase = None, phase + 1
                        else:
                            completed = True
                            engine.exit()
                except BaseException as error:
                    failures.append(error)
                    engine.exit()
            engine.set_post_draw_callback(after_draw)
            engine.run()
            if failures:
                raise failures[0]
            assert completed
        finally:
            if stack is not None:
                stack.on_destroy()
            frontend.set_render_pipeline(None)
            if values is not None:
                values.close()
            if allocation is not None:
                allocation.close()
            inx.compute._release_engine_resources()
            engine.cleanup()

if __name__=='__main__':
    main()
