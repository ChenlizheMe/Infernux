"""Native Work samples persistent and transient textures and a device-produced buffer."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from infernux import Engine, RenderTexture, buffer, compute
from infernux.core.assets import AssetManager
from infernux.lib import ConsolePanel, SceneManager
from infernux.renderstack import RenderPipeline


CAPACITY = 67
SENTINEL = 191
GRAPH_READ_BIAS = 9
TRANSIENT_WIDTH = 7
REQUESTS = (67, 1, 0, 70)
HEIGHT = 32

SHADER = '''import infernux.shader as shader

class CountedColor(shader.fullscreen):
    shader_id = "tests/counted_work"
    hidden = True
    values = shader.input("Values", shader.Buffer[shader.uint])

    def main(self, uv: shader.vec2) -> shader.vec4:
        i = int(uv.x * float(len(self.values)))
        value = self.values[i]
        return shader.vec4(float(value & 31) / 31.0, float(value >> 5) / 31.0, 0.0, 1.0)
'''

TEXTURE_SOURCE = '''import infernux.shader as shader

class WorkTextureSource(shader.fullscreen):
    shader_id = "tests/work_texture_source"
    hidden = True

    def main(self, uv: shader.vec2) -> shader.vec4:
        return shader.vec4(1.0, 0.0, 0.0, 1.0)
'''

READ_GRAPH_BUFFER = f'''
[vk::binding(0, 0)] StructuredBuffer<uint> frame_rows;
[vk::binding(1, 0)] RWStructuredBuffer<uint> output_rows;
[vk::binding(2, 0)] Texture2D<float4> frame_color;
[vk::binding(3, 0)] SamplerState frame_sampler;
[vk::binding(4, 0)] Texture2D<float4> graph_color;
[vk::binding(5, 0)] SamplerState graph_sampler;

[shader("compute")]
[numthreads(8, 1, 1)]
void addBias(uint3 thread : SV_DispatchThreadID)
{{
    uint length, stride;
    frame_rows.GetDimensions(length, stride);
    uint width, height;
    frame_color.GetDimensions(width, height);
    uint graph_width, graph_height;
    graph_color.GetDimensions(graph_width, graph_height);
    float red = frame_color.SampleLevel(frame_sampler, float2(0.5, 0.5), 0).r;
    red *= graph_color.SampleLevel(graph_sampler, float2(0.5, 0.5), 0).r;
    if (thread.x < length)
        output_rows[thread.x] = frame_rows[thread.x] + uint(round(red * {GRAPH_READ_BIAS})) + width + graph_width;
}}
'''


@compute.kernel
def build_count(request, count):
    i = compute.index(count)
    count[i] = request[i]


@compute.kernel
def reset_result(result):
    i = compute.index(result)
    result[i] = SENTINEL


@compute.kernel
def write_prefix(count, payload):
    i = compute.index(payload, count=count)
    payload[i] = 3 * i + 7


@compute.kernel
def read_prefix(count, payload, result):
    i = compute.index(payload, count=count)
    result[i] = 2 * payload[i]


class CountedWorkPipeline(RenderPipeline):
    name = "Device-counted work"

    def __init__(self, work, reader, request, texture):
        super().__init__()
        self.work, self.reader, self.request = work, reader, request
        self.texture = texture

    def define_topology(self, graph):
        source = graph.import_buffer("request", self.request)
        texture = graph.import_texture("source_color", self.texture, require_current_write=True)
        graph.add_pass("TextureSource").write_color(texture).fullscreen_quad("tests/work_texture_source")
        binding = graph.bind_work("counted", self.work, inputs={"request": source})
        graph.add_compute_pass("CountedRows").compute_work(binding)

        def add_reader(label):
            graph_texture = graph.create_texture(label + "_color", size=(TRANSIENT_WIDTH, 3))
            graph.add_pass(label + "Source").write_color(graph_texture).fullscreen_quad("tests/work_texture_source")
            reader = graph.bind_work(label, self.reader)
            graph.add_compute_pass(label).set_buffer("frame_rows", binding.output("result")).set_textures({
                "frame_color": texture, "frame_sampler": texture,
                "graph_color": graph_texture, "graph_sampler": graph_texture,
            }).compute_work(reader)
            return reader.output("result")

        add_reader("CulledGraphRead")
        result = add_reader("NativeGraphRead")
        color = graph.create_texture("color", camera_target=True)
        graph.add_pass("CountedColor").set_buffer("values", result).write_color(color).fullscreen_quad(
            "tests/counted_work",
        )
        graph.set_output(color)


def expect_rejected(operations, storage, inputs, outputs, message):
    try:
        work = compute.prepare_work(operations, private_buffers=storage, outputs=outputs, inputs=inputs)
    except ValueError as error:
        assert message in str(error), str(error)
    else:
        work.close()
        raise AssertionError(f"Expected an invalid recipe to be rejected with {message!r}")


def prepare(request, count, payload, result):
    make_count = (build_count, (request, count))
    reset = (reset_result, (result,))
    write = (write_prefix, (count, payload))
    read = (read_prefix, (count, payload, result.view(count=CAPACITY)))
    storage = request, count, payload, result
    inputs = {"request": request}
    dense = {"result": result}
    expect_rejected((reset, write, read), storage[1:], {}, dense, "without a prior complete writer")
    expect_rejected((make_count, reset, write, make_count, read), storage, inputs, dense,
                    "matching current count and payload writer")
    expect_rejected((make_count, reset, write, (reset_result, (payload,)), read), storage, inputs, dense,
                    "matching current count and payload writer")
    expect_rejected((make_count, reset, write, read), storage, inputs, {"result": payload},
                    "complete writer for its entire port")
    return compute.prepare_work((make_count, reset, write, read), private_buffers=storage, inputs=inputs,
                                outputs=dense)


def expected_image(request, texture_width):
    expected = np.full(CAPACITY + 1, SENTINEL, dtype=np.uint32)
    active = min(CAPACITY, request)
    expected[:active] = 6 * np.arange(active, dtype=np.uint32) + 14
    expected += GRAPH_READ_BIAS + texture_width + TRANSIENT_WIDTH
    linear = np.stack((expected % 32, expected // 32, np.zeros_like(expected)), axis=-1) / 31.0
    return np.broadcast_to(linear, (HEIGHT, CAPACITY + 1, 3))


def main():
    with TemporaryDirectory(prefix="infernux-counted-work-") as directory:
        project = Path(directory)
        for name in ("Assets", "Packages", "ProjectSettings"):
            (project / name).mkdir()
        shader = project / "Assets/counted_color.frag.py"
        shader.write_text(SHADER, encoding="ascii")
        texture_source = project / "Assets/work_texture_source.frag.py"
        texture_source.write_text(TEXTURE_SOURCE, encoding="ascii")
        native_shader = project / "Assets/read_rows.slang"
        native_shader.write_text(READ_GRAPH_BUFFER, encoding="ascii")
        frontend = Engine()
        native = frontend.get_native_engine()
        work = reader = None
        try:
            frontend.init_renderer(CAPACITY + 1, HEIGHT, directory)
            frontend.resize_game_render_target(CAPACITY + 1, HEIGHT)
            native.set_scene_view_visible(False)
            native.set_editor_fps_cap(240)
            native.set_editor_idle_fps(0)
            native.set_game_camera_enabled(True)
            database = frontend.get_asset_database()
            for asset in (shader, texture_source, native_shader):
                imported = AssetManager.import_asset(str(asset), database=database)
                assert imported, imported.error
            scene = SceneManager.instance().get_active_scene()
            for node in scene.get_root_objects():
                scene.destroy_game_object(node)
            scene.create_game_object("Counted work camera").add_component("Camera")

            request = buffer(shape=1, dtype=np.uint32, device="gpu", data=[REQUESTS[0]])
            count = buffer(shape=3, dtype=np.uint32, device="gpu").view(offset=1, count=1)
            payload = buffer(shape=CAPACITY + 7, dtype=np.uint32, device="gpu").view(offset=4, count=CAPACITY)
            result = buffer(shape=CAPACITY + 1, dtype=np.uint32, device="gpu")
            work = prepare(request, count, payload, result)
            output = buffer(shape=CAPACITY + 1, dtype=np.uint32, device="gpu")
            read_rows = compute.kernel("Assets/read_rows.slang", entry_point="addBias", domain="output_rows",
                                       graph_inputs=("frame_rows", "frame_color", "frame_sampler",
                                                     "graph_color", "graph_sampler"))
            reader = compute.prepare_work(((reset_result, (output,)), (read_rows, (output,))),
                                          private_buffers=(output,), inputs={}, outputs={"result": output})
            texture = RenderTexture(5, 3)
            frontend.set_render_pipeline(CountedWorkPipeline(work, reader, request, texture))
            console = ConsolePanel()
            phase, frame, request_frame, ticket = 0, 0, 0, None
            failure = None
            deadline = monotonic() + 20

            def after_draw():
                nonlocal phase, frame, request_frame, ticket, failure
                try:
                    frame += 1
                    errors = [entry for entry in console._get_visible_log_snapshot(1000)
                              if entry["level"] in ("ERROR", "FATAL")]
                    assert not errors, errors
                    if ticket is None and native.game_presentation_ready and frame >= request_frame + 8:
                        ticket = frontend.request_render_target_readback(True)
                    elif ticket is not None and ticket.done:
                        pixels = ticket.result_numpy()[..., :3]
                        width = 5 if phase < 2 else 11
                        np.testing.assert_allclose(pixels, expected_image(REQUESTS[phase], width), atol=.0005, rtol=0)
                        names = native.renderer_frame_snapshot["game_render_graph_pass_names"]
                        assert "NativeGraphReadSource" in names and "NativeGraphRead/1" in names, names
                        assert not any(name.startswith("CulledGraphRead") for name in names), names
                        print(f"Request {REQUESTS[phase]} matched {CAPACITY + 1} rows, sampled transient and "
                              f"{width}-pixel persistent sources, and culled the unused branch", flush=True)
                        phase += 1
                        if phase == len(REQUESTS):
                            native.exit()
                            return
                        if phase == 2:
                            assert texture.resize(11, 3)
                        request.set_data(np.array([REQUESTS[phase]], dtype=np.uint32))
                        ticket, request_frame = None, frame
                    if monotonic() >= deadline:
                        raise AssertionError(f"Counted work graph timed out in phase {phase}")
                except BaseException as error:
                    failure = error
                    native.exit()

            native.set_post_draw_callback(after_draw)
            native.run()
            if failure is not None:
                raise failure
            assert phase == len(REQUESTS)
        finally:
            frontend.set_render_pipeline(None)
            if work is not None:
                work.close()
            if reader is not None:
                reader.close()
            compute._release_engine_resources()
            native.cleanup()


if __name__ == "__main__":
    main()
