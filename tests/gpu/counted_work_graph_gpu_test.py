"""Native Work writes and samples graph textures alongside a device-produced buffer."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from renderer_fixture import GameFrames
from infernux import Engine, RenderTexture, buffer, compute
from infernux.core.assets import AssetManager
from infernux.lib import ConsolePanel, LightType, SceneManager
from infernux.rendergraph import Format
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

READ_GRAPH_BUFFER = f'''
[vk::binding(0, 0)] StructuredBuffer<uint> frame_rows;
[vk::binding(1, 0)] RWStructuredBuffer<uint> output_rows;
[vk::binding(2, 0)] Texture2D<float4> frame_color;
[vk::binding(3, 0)] SamplerState frame_sampler;
[__AttributeUsage(_AttributeTargets.Var)]
struct InxUnfilterableTextureAttribute {{}};
[vk::binding(4, 0)] [InxUnfilterableTexture] Texture2D<float> graph_color;
[vk::binding(5, 0)] StructuredBuffer<uint> view_lights;
[vk::binding(6, 0)] StructuredBuffer<uint> world_surfaces;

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
    if (thread.x < length) {{
        uint2 pixel = uint2(thread.x % width, (thread.x / width) % height);
        float2 uv = (float2(pixel) + 0.5) / float2(width, height);
        float red = frame_color.SampleLevel(frame_sampler, uv, 0).r;
        int2 graph_pixel = int2(thread.x % graph_width, (thread.x / graph_width) % graph_height);
        red *= graph_color.Load(int3(graph_pixel, 0));
        uint words, word_stride;
        world_surfaces.GetDimensions(words, word_stride);
        uint light_words;
        view_lights.GetDimensions(light_words, word_stride);
        uint light_count = view_lights[0] + view_lights[1];
        uint frame_input = words >= 12 && world_surfaces[0] == 0 && light_words == 4 + 32 * light_count
            ? light_count : 0xff;
        output_rows[thread.x] = frame_rows[thread.x] + uint(round(red * {GRAPH_READ_BIAS})) + width + graph_width + frame_input;
    }}
}}
'''

WRITE_GRAPH_TEXTURE = '''
[vk::binding(1, 0)] [format("r32f")] WTexture2D<float> seed_image;
[vk::binding(2, 0)] [format("r32f")] RWTexture2D<float> update_image;
[vk::binding(3, 0)] [format("rgba8")] WTexture2D<float4> persistent_image;

[shader("compute")]
[numthreads(4, 2, 1)]
void seed(uint3 thread : SV_DispatchThreadID)
{
    uint width, height;
    seed_image.GetDimensions(width, height);
    if (thread.x < width && thread.y < height)
        seed_image.Store(int2(thread.xy), 0.25);
}

[shader("compute")]
[numthreads(4, 2, 1)]
void update(uint3 thread : SV_DispatchThreadID)
{
    uint width, height;
    update_image.GetDimensions(width, height);
    if (thread.x < width && thread.y < height)
        update_image[thread.xy] = update_image[thread.xy] + 0.75;
}

[shader("compute")]
[numthreads(4, 2, 1)]
void publishColor(uint3 thread : SV_DispatchThreadID)
{
    uint width, height;
    persistent_image.GetDimensions(width, height);
    if (thread.x < width && thread.y < height)
        persistent_image.Store(int2(thread.xy), float4(1, 0, 0, 1));
}
'''

TEMPORAL_GRAPH_TEXTURE = '''
[vk::binding(0, 0)] Texture2D<float4> previous_image;
[vk::binding(1, 0)] [format("rgba8")] WTexture2D<float4> current_image;

[shader("compute")]
[numthreads(4, 2, 1)]
void accumulate(uint3 thread : SV_DispatchThreadID)
{
    uint width, height;
    current_image.GetDimensions(width, height);
    if (thread.x < width && thread.y < height) {
        float previous = previous_image.Load(int3(thread.xy, 0)).r;
        current_image.Store(int2(thread.xy), float4(previous + 1.0 / 255.0, 0, width / 255.0, 1));
    }
}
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

    def __init__(self, work, reader, writer, color_writer, request, texture):
        super().__init__()
        self.work, self.reader, self.request = work, reader, request
        self.writer = writer
        self.color_writer = color_writer
        self.texture = texture

    def define_topology(self, graph):
        source = graph.import_buffer("request", self.request)
        lights = graph.create_view_light_list()
        surfaces = graph._create_world_surface_records()
        texture = graph.import_texture("source_color", self.texture, require_current_write=True)
        color_writer = graph.bind_work("PersistentStorage", self.color_writer)
        graph.add_compute_pass("PersistentStorage").set_texture("persistent_image", texture).compute_work(color_writer)
        binding = graph.bind_work("counted", self.work, inputs={"request": source})
        graph.add_compute_pass("CountedRows").compute_work(binding)

        def add_reader(label):
            graph_texture = graph.create_texture(label + "_color", format=Format.R32_SFLOAT,
                                                 size=(TRANSIENT_WIDTH, 3))
            writer = graph.bind_work(label + "Source", self.writer)
            graph.add_compute_pass(label + "Source").set_textures({
                "seed_image": graph_texture, "update_image": graph_texture,
            }).compute_work(writer)
            reader = graph.bind_work(label, self.reader)
            graph_pass = graph.add_compute_pass(label)
            graph_pass.set_buffer("frame_rows", binding.output("result"))
            graph_pass.set_buffer("view_lights", lights).set_buffer("world_surfaces", surfaces).set_textures({
                "frame_color": texture, "frame_sampler": texture,
                "graph_color": graph_texture,
            }).compute_work(reader)
            return reader.output("result")

        add_reader("CulledGraphRead")
        result = add_reader("NativeGraphRead")
        color = graph.create_texture("color", camera_target=True)
        graph.add_pass("CountedColor").set_buffer("values", result).write_color(color).fullscreen_quad(
            "tests/counted_work",
        )
        graph.set_output(color)


class TextureOnlyWorkPipeline(RenderPipeline):
    name = "Texture-only work"

    def __init__(self, writer):
        super().__init__()
        self.writer = writer

    def define_topology(self, graph):
        image = graph.create_texture("work_color", size=(13, 9))
        work = graph.bind_work("writer", self.writer)
        graph.add_compute_pass("WriteColor").set_texture("persistent_image", image).compute_work(work)
        output = graph.create_texture("color", camera_target=True)
        graph.add_pass("Display").set_texture("source_tex", image).write_color(output).fullscreen_quad(
            "infernux/internal/fullscreen_blit",
        )
        graph.set_output(output)


class TemporalWorkPipeline(RenderPipeline):
    name = "Temporal compute work"

    def __init__(self, writer):
        super().__init__()
        self.writer = writer

    def define_topology(self, graph):
        previous, current = graph.create_temporal_history("accumulation", format=Format.RGBA8_UNORM)
        work = graph.bind_work("history", self.writer)
        graph.add_compute_pass("AccumulateHistory").set_textures({
            "previous_image": previous, "current_image": current,
        }).compute_work(work)
        output = graph.create_texture("color", camera_target=True)
        graph.add_pass("ShowHistory").set_texture("source_tex", current).write_color(output).fullscreen_quad(
            "infernux/internal/fullscreen_copy",
        )
        graph.set_output(output)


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


def expected_image(request, texture_width, light_count):
    expected = np.full(CAPACITY + 1, SENTINEL, dtype=np.uint32)
    active = min(CAPACITY, request)
    expected[:active] = 6 * np.arange(active, dtype=np.uint32) + 14
    expected += GRAPH_READ_BIAS + texture_width + TRANSIENT_WIDTH + light_count
    linear = np.stack((expected % 32, expected // 32, np.zeros_like(expected)), axis=-1) / 31.0
    return np.broadcast_to(linear, (HEIGHT, CAPACITY + 1, 3))


def main():
    with TemporaryDirectory(prefix="infernux-counted-work-") as directory:
        project = Path(directory)
        for name in ("Assets", "Packages", "ProjectSettings"):
            (project / name).mkdir()
        shader = project / "Assets/counted_color.frag.py"
        shader.write_text(SHADER, encoding="ascii")
        native_shader = project / "Assets/read_rows.slang"
        native_shader.write_text(READ_GRAPH_BUFFER, encoding="ascii")
        storage_shader = project / "Assets/write_image.slang"
        storage_shader.write_text(WRITE_GRAPH_TEXTURE, encoding="ascii")
        history_shader = project / "Assets/write_history.slang"
        history_shader.write_text(TEMPORAL_GRAPH_TEXTURE, encoding="ascii")
        frontend = Engine()
        native = frontend.get_native_engine()
        work = reader = writer = color_writer = history_writer = None
        try:
            frontend.init_renderer(CAPACITY + 1, HEIGHT, directory)
            frontend.resize_game_render_target(CAPACITY + 1, HEIGHT)
            native.set_scene_view_visible(False)
            native.set_editor_fps_cap(240)
            native.set_editor_idle_fps(0)
            native.set_game_camera_enabled(True)
            database = frontend.get_asset_database()
            for asset in (shader, native_shader, storage_shader, history_shader):
                imported = AssetManager.import_asset(str(asset), database=database)
                assert imported, imported.error
            scene = SceneManager.instance().get_active_scene()
            for node in scene.get_root_objects():
                scene.destroy_game_object(node)
            scene.create_game_object("Counted work camera").add_component("Camera")
            scene.create_game_object("First direction").add_component("Light").light_type = LightType.Directional

            request = buffer(shape=1, dtype=np.uint32, device="gpu", data=[REQUESTS[0]])
            count = buffer(shape=3, dtype=np.uint32, device="gpu").view(offset=1, count=1)
            payload = buffer(shape=CAPACITY + 7, dtype=np.uint32, device="gpu").view(offset=4, count=CAPACITY)
            result = buffer(shape=CAPACITY + 1, dtype=np.uint32, device="gpu")
            work = prepare(request, count, payload, result)
            output = buffer(shape=CAPACITY + 1, dtype=np.uint32, device="gpu")
            read_rows = compute.kernel("Assets/read_rows.slang", entry_point="addBias", domain="output_rows",
                                       graph_inputs=("frame_rows", "frame_color", "frame_sampler", "graph_color",
                                                     "view_lights", "world_surfaces"))
            reader = compute.prepare_work(((reset_result, (output,)), (read_rows, (output,))),
                                          private_buffers=(output,), inputs={}, outputs={"result": output})
            seed = compute.kernel("Assets/write_image.slang", entry_point="seed", domain="seed_image",
                                  graph_inputs=("seed_image",))
            update = compute.kernel("Assets/write_image.slang", entry_point="update", domain="update_image",
                                    graph_inputs=("update_image",))
            writer = compute.prepare_work(((seed, ()), (update, ())))
            publish_color = compute.kernel("Assets/write_image.slang", entry_point="publishColor",
                                           domain="persistent_image",
                                           graph_inputs=("persistent_image",))
            color_writer = compute.prepare_work(((publish_color, ()),))
            update_history = compute.kernel("Assets/write_history.slang", entry_point="accumulate",
                                            domain="current_image", graph_inputs=("previous_image", "current_image"))
            history_writer = compute.prepare_work(((update_history, ()),))
            texture = RenderTexture(5, 3, storage=True)
            frontend.set_render_pipeline(CountedWorkPipeline(work, reader, writer, color_writer, request, texture))
            console = ConsolePanel()
            phase, frame, request_frame, ticket = 0, 0, 0, None
            output_passes = ("CountedColor",) * len(REQUESTS) + ("Display", "ShowHistory")
            history_values = []
            failure = None
            deadline = monotonic() + 20

            game_frames = GameFrames(native)

            def after_draw():
                nonlocal phase, frame, request_frame, ticket, failure
                try:
                    if game_frames.advance():
                        frame += 1
                    errors = [entry for entry in console._get_visible_log_snapshot(1000)
                              if entry["level"] in ("ERROR", "FATAL")]
                    assert not errors, errors
                    if ticket is None and native.game_presentation_ready and frame >= request_frame + 8:
                        if output_passes[phase] in native.renderer_frame_snapshot["game_render_graph_pass_names"]:
                            ticket = frontend.request_render_target_readback(True)
                    elif ticket is not None and ticket.done:
                        pixels = ticket.result_numpy()[..., :3]
                        if phase > len(REQUESTS):
                            resized = len(history_values) == 4
                            width, height = (17, 11) if resized else (13, 9)
                            assert pixels.shape == (height, width, 3), pixels.shape
                            count = round(float(pixels[0, 0, 0]) * 255)
                            expected = np.broadcast_to(np.array([count, 0, width]) / 255, pixels.shape)
                            np.testing.assert_allclose(pixels, expected, atol=.0005, rtol=0)
                            if resized:
                                assert 0 < count < history_values[-1], (history_values, count)
                                print(f"Temporal Work accumulated {history_values} and reset to {count} after resize",
                                      flush=True)
                                phase += 1
                                native.exit()
                                return
                            assert count > (history_values[-1] if history_values else 0), (history_values, count)
                            history_values.append(count)
                            if len(history_values) == 4:
                                frontend.resize_game_render_target(17, 11)
                            ticket, request_frame = None, frame
                            game_frames.mark_changed()
                            return
                        if phase == len(REQUESTS):
                            assert pixels.shape == (9, 13, 3), pixels.shape
                            expected = np.broadcast_to([1, 0, 0], pixels.shape)
                            np.testing.assert_allclose(pixels, expected, atol=.0005, rtol=0)
                            print("Texture-only Work rendered all 117 pixels without a graph buffer", flush=True)
                            phase += 1
                            frontend.set_render_pipeline(TemporalWorkPipeline(history_writer))
                            ticket, request_frame = None, frame
                            game_frames.mark_changed()
                            return
                        width = 5 if phase < 2 else 11
                        light_count = 1 if phase < 2 else 2
                        np.testing.assert_allclose(pixels, expected_image(REQUESTS[phase], width, light_count),
                                                   atol=.0005, rtol=0)
                        names = native.renderer_frame_snapshot["game_render_graph_pass_names"]
                        producer_steps = [names.index(f"NativeGraphReadSource/{i}") for i in (0, 1)]
                        assert producer_steps[0] < producer_steps[1] < names.index("NativeGraphRead/1"), names
                        assert names.index("PersistentStorage/0") < names.index("NativeGraphRead/1"), names
                        assert not any(name.startswith("CulledGraphRead") for name in names), names
                        print(f"Request {REQUESTS[phase]} matched {CAPACITY + 1} rows, wrote and sampled the storage image, "
                              f"{width}-pixel persistent sources, and culled the unused branch", flush=True)
                        phase += 1
                        ticket, request_frame = None, frame
                        game_frames.mark_changed()
                        if phase == len(REQUESTS):
                            frontend.resize_game_render_target(13, 9)
                            frontend.set_render_pipeline(TextureOnlyWorkPipeline(color_writer))
                            return
                        if phase == 2:
                            assert texture.resize(11, 5)
                            scene.create_game_object("Second direction").add_component("Light").light_type = (
                                LightType.Directional
                            )
                        request.set_data(np.array([REQUESTS[phase]], dtype=np.uint32))
                    if monotonic() >= deadline:
                        raise AssertionError(f"Counted work graph timed out in phase {phase}")
                except BaseException as error:
                    failure = error
                    native.exit()

            native.set_post_draw_callback(after_draw)
            native.run()
            if failure is not None:
                raise failure
            assert phase == len(REQUESTS) + 2
        finally:
            frontend.set_render_pipeline(None)
            if work is not None:
                work.close()
            if reader is not None:
                reader.close()
            if writer is not None:
                writer.close()
            if color_writer is not None:
                color_writer.close()
            if history_writer is not None:
                history_writer.close()
            compute._release_engine_resources()
            native.cleanup()


if __name__ == "__main__":
    main()
