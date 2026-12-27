"""Project-authored fullscreen programs execute through the real RenderGraph."""
from pathlib import Path
import tempfile

import numpy as np
from renderer_fixture import GameFrames
import infernux as inx
from infernux.core.assets import AssetManager
from infernux.lib import ConsolePanel, GraphParameterBlockUpdate, SceneManager, Vector3
from infernux.renderstack import RenderPipeline
from infernux.rendergraph import Format
from infernux.debug import DebugConsole


def fill_parameters(phase):
    return {
        "tint": (0.2 + 0.01 * phase, 0.4, 0.8, 1.0),
        "transform": ((1.0, 0.25, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.5)),
        "placement": np.asfortranarray(((1.0, 0.0, 0.0, 0.01 * phase), (0.0, 1.0, 0.0, 0.0),
                                        (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))),
        "offset": (0.01 * phase, 0.0),
        "gain": (1.0, 1.0, 1.0),
        "bias": (0.0, 0.0, 0.0, 0.0),
        "enabled": phase != 4,
        "count": np.int32(-3),
        "mask": 0xF1234567,
    }


class AuthorPipeline(RenderPipeline):
    name = "Python Shader Pipeline"

    def define_topology(self, graph):
        self.builds += 1
        graph.set_msaa_samples(1)
        source = graph.create_texture("source", format=Format.RGBA16_SFLOAT, samples=1)
        graded = graph.create_texture("graded", format=Format.RGBA16_SFLOAT, samples=1)
        color = graph.create_texture("color", camera_target=True)
        dependency = graph.create_texture("dependency", format=Format.RGBA16_SFLOAT, samples=1)
        graph.add_pass("Fill").write_color(source).bind_parameter_block(
            "fill", fill_parameters(0),
        ).fullscreen_quad(str(self.fill))
        graph.add_pass("DeclaredDependency").write_color(dependency).fullscreen_quad(str(self.fill))
        graph.add_pass("Grayscale").read(dependency).write_color(graded).set_texture("image", source).bind_parameter_block(
            "grayscale", {"strength": 0},
        ).fullscreen_quad(str(self.gray))
        graph.add_pass("Copy").write_color(color).set_texture("source_tex", graded).fullscreen_quad("infernux/internal/fullscreen_copy")
        graph.screen_ui_overlay_section(resources={"color"})
        graph.set_output(color)

    def render_view(self, context, view, culling):
        if not context.is_graph_revision_current(self._standalone_desc.source_revision):
            assert context.apply_graph(self._standalone_desc)
        update = GraphParameterBlockUpdate()
        update.id = "grayscale"
        update.revision = self.phase + 1
        update.values = [("strength", min(self.phase, 2) * 0.5)]
        fill = GraphParameterBlockUpdate()
        fill.id, fill.revision = "fill", self.phase + 1
        fill.values = list(fill_parameters(self.phase).items())
        context.update_parameter_blocks([update, fill])
        context.submit_culling(culling)


def run(project):
    for directory in ("Assets/Shaders", "Packages", "ProjectSettings"):
        (project / directory).mkdir(parents=True, exist_ok=True)
    fill = project / "Assets/Shaders/填色.frag.py"
    gray = project / "Assets/Shaders/灰度.frag.py"
    palette = project / "Assets/Shaders/palette.shaderlib.py"
    palette.write_text('''import infernux.shader as shader

def tweak(color: shader.vec4) -> shader.vec4:
    return shader.vec4(color.rgb * 1.0, color.a)
''', encoding="utf-8")
    unused = project / "Assets/Shaders/unused.shaderlib.py"
    unused.write_text(palette.read_text(encoding="utf-8"), encoding="utf-8")
    fill.write_text('''import infernux.shader as shader
from .palette import tweak

class Fill(shader.fullscreen):
    tint = shader.parameter.color(default=(0.2, 0.4, 0.8, 1.0))
    transform = shader.parameter.mat3(default=((1.0, 0.25, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.5)))
    placement = shader.parameter.mat4()
    offset = shader.parameter.vec2()
    gain = shader.parameter.vec3(default=(1.0, 1.0, 1.0))
    bias = shader.parameter.vec4()
    count = shader.parameter.int()
    mask = shader.parameter.uint()
    enabled = shader.parameter.bool(default=True)
    def main(self, uv: shader.vec2) -> shader.vec4:
        uv = shader.clamp(uv, shader.vec2(0.0), shader.vec2(1.0))
        transformed = self.placement @ shader.vec4(self.transform @ self.tint.rgb, 1.0)
        rgb = (transformed.rgb * self.gain + shader.vec3(self.offset, 0.0) + self.bias.rgb) * (0.5 + 0.5 * uv.x)
        gate = shader.step(0.0, rgb)
        rgb = shader.lerp(shader.vec3(0.0), rgb, gate)
        valid = shader.isfinite(rgb) and rgb >= shader.vec3(0.0)
        bits = shader.as_uint(rgb)
        rgb = shader.as_float(bits)
        return tweak(shader.vec4(rgb, self.tint.a)) if self.enabled and shader.all(valid) and self.count == -3 and self.mask == 4045620583 else shader.vec4(0.0, 0.0, 0.0, 1.0)
''', encoding="utf-8")
    gray.write_text('''import infernux.shader as shader
from infernux.shader.lib.color import luminance
from .palette import tweak

class Grayscale(shader.fullscreen):
    image = shader.input("scene", shader.Color2D, domain="scene_linear_hdr")
    strength = shader.parameter.float(default=0.75, range=(0.0, 1.0))
    def main(self, uv: shader.vec2) -> shader.vec4:
        color = tweak(shader.sample(self.image, uv))
        return shader.vec4(shader.lerp(color.rgb, shader.vec3(luminance(color.rgb)), self.strength), color.a)
''', encoding="utf-8")
    frontend = inx.Engine()
    native = frontend.get_native_engine()
    pipeline = AuthorPipeline()
    pipeline.fill, pipeline.gray = fill, gray
    pipeline.builds = pipeline.phase = 0
    console = ConsolePanel()
    completed, failures = False, []
    try:
        frontend.init_renderer(64, 48, str(project))
        frontend.resize_game_render_target(64, 48)
        native.set_scene_view_visible(False)
        native.set_editor_fps_cap(240)
        native.set_editor_idle_fps(0)
        database = native.get_asset_database()
        for path in (palette, unused, fill, gray):
            imported = database.import_asset(str(path))
            assert imported, imported.error
        # Draft checking uses the asset IO and compiler, without publication.
        assert inx.Shader.check(str(fill))["valid"]
        draft = fill.read_text(encoding="utf-8").replace("self.tint.rgb", "self.missing.rgb")
        checked = inx.Shader.check(str(fill), source=draft)
        assert not checked["valid"] and checked["diagnostics"][0]["phase"] == "author"
        assert checked["diagnostics"][0]["path"] == str(fill)
        assert inx.Shader.check(str(fill))["valid"]
        library_schema = inx.Shader.get_schema(str(palette))
        assert library_schema["domain"] == "library"
        assert library_schema["functions"][0]["name"] == "tweak"
        scene = SceneManager.instance().get_active_scene()
        for obj in scene.get_root_objects():
            scene.destroy_game_object(obj)
        camera = scene.create_game_object("着色器测试相机")
        camera.transform.position = Vector3(0, 0, -5)
        scene.main_camera = camera.add_component("Camera")
        frontend.set_render_pipeline(pipeline)
        native.set_game_camera_enabled(True)
        world = SceneManager.instance()._authoring_runtime_world_id
        sequence = native._game_screen_status(world)["accepted_sequence"]
        frame, changed, ticket = 0, 0, None
        broken_source = None
        oversized_source = None

        game_frames = GameFrames(native)

        def after_draw():
            nonlocal frame, changed, ticket, completed, broken_source, oversized_source, sequence
            try:
                if game_frames.advance():
                    frame += 1
                native.request_full_speed_frame()
                screen = native._game_screen_status(world)
                if (ticket is None and frame >= changed + 6 and native.game_presentation_ready
                        and screen["completed_sequence"] > sequence):
                    ticket = frontend.request_render_target_readback(True)
                elif ticket is not None and ticket.done:
                    pixels = ticket.result_numpy().copy().astype(np.float32)
                    gain = 0.5 + 0.5 * (np.arange(pixels.shape[1], dtype=np.float32) + 0.5) / pixels.shape[1]
                    original = np.array([0.3 + 0.03 * pipeline.phase, 0.4, 0.4], dtype=np.float32)[None, None, :] * gain[None, :, None]
                    if pipeline.phase == 4:
                        original *= 0.0
                    gray_value = np.dot(original, [0.2126, 0.7152, 0.0722])
                    strength = min(pipeline.phase, 2) * 0.5
                    if pipeline.phase == 3:
                        gray_value *= 0.5
                    elif pipeline.phase == 6:
                        gray_value *= 0.25
                    linear = original * (1 - strength) + gray_value[..., None] * strength
                    expected = np.concatenate((np.where(linear <= 0.0031308, linear * 12.92,
                                                         1.055 * linear ** (1 / 2.4) - 0.055),
                                               np.ones_like(linear[..., :1])), axis=-1)
                    print("AUTHOR_FULLSCREEN", pipeline.phase, pixels[24, 32].tolist(), "builds", pipeline.builds, flush=True)
                    np.testing.assert_allclose(pixels, np.broadcast_to(expected, pixels.shape), atol=0.005)
                    assert any(name.endswith("DeclaredDependency") for name in
                               native.renderer_frame_snapshot["game_render_graph_pass_names"])
                    assert pipeline.builds == 1
                    assert inx.Shader.is_loaded(str(fill), "fragment")
                    assert inx.Shader.is_loaded("infernux/internal/fullscreen_copy", "fragment")
                    errors = [item for item in console._get_visible_log_snapshot(3000) if item["level"] in ("ERROR", "FATAL")]
                    python_errors = DebugConsole.instance().get_filtered_entries(
                        show_logs=False, show_warnings=False, show_errors=True,
                    )
                    messages = [item["message"] for item in errors] + [item.message for item in python_errors]
                    if pipeline.phase == 5:
                        assert messages and all("missing" in message for message in messages), messages
                        rejected, _ = broken_source
                        assert python_errors and all(Path(item.source_file) == rejected and item.source_line > 0
                                                     for item in python_errors)
                        assert Path(native._shader_reload_diagnostics[0]["path"]) == rejected
                    elif pipeline.phase == 8:
                        assert messages and all("exceeds 32 entries" in message for message in messages), messages
                        assert Path(native._shader_reload_diagnostics[0]["path"]) == gray
                    else:
                        assert not messages, messages
                    if pipeline.phase == 9:
                        completed = True
                        native.exit()
                        return
                    pipeline.phase += 1
                    if pipeline.phase == 3:
                        text = gray.read_text(encoding="utf-8")
                        gray.write_text(text.replace("shader.vec3(luminance(color.rgb))", "shader.vec3(0.5 * luminance(color.rgb))"), encoding="utf-8")
                        assert inx.Shader.reload(str(gray))
                    elif pipeline.phase == 4:
                        text = gray.read_text(encoding="utf-8")
                        gray.write_text(text.replace("shader.vec3(0.5 * luminance(color.rgb))", "shader.vec3(luminance(color.rgb))"), encoding="utf-8")
                        assert inx.Shader.reload(str(gray))
                    elif pipeline.phase == 5:
                        registry = AssetManager._get_registry()
                        roots = [(database.get_guid_from_path(str(path)), path) for path in (fill, gray)]
                        versions = {guid: registry.get_asset_version(guid) for guid, _ in roots}
                        assert inx.Shader.reload(str(unused))
                        assert {guid: registry.get_asset_version(guid) for guid, _ in roots} == versions
                        bad = max(roots, key=lambda row: row[0])[1]
                        original_source = bad.read_text(encoding="utf-8")
                        broken_source = (bad, original_source)
                        bad.write_text(original_source.replace("return ", "return self.missing + ", 1), encoding="utf-8")
                        palette.write_text(palette.read_text(encoding="utf-8").replace(" * 1.0,", " * 0.5,"), encoding="utf-8")
                        try:
                            inx.Shader.reload(str(palette))
                        except RuntimeError as error:
                            assert "missing" in str(error)
                        else:
                            raise AssertionError("An invalid consumer must reject the whole library publication")
                        assert {guid: registry.get_asset_version(guid) for guid, _ in roots} == versions
                    elif pipeline.phase == 6:
                        bad, original_source = broken_source
                        bad.write_text(original_source, encoding="utf-8")
                        assert inx.Shader.reload(str(palette))
                    elif pipeline.phase == 7:
                        palette.write_text(palette.read_text(encoding="utf-8").replace(" * 0.5,", " * 1.0,"), encoding="utf-8")
                        assert inx.Shader.reload(str(palette))
                    elif pipeline.phase == 8:
                        oversized_source = gray.read_text(encoding="utf-8")
                        extra_inputs = "".join(
                            f'    extra{i} = shader.input("extra{i}", shader.Color2D)\n' for i in range(16)
                        )
                        extra_samples = "".join(f" + shader.sample(self.extra{i}, uv)" for i in range(16))
                        oversized = oversized_source.replace("    def main", extra_inputs + "    def main")
                        oversized = oversized.replace("shader.sample(self.image, uv)",
                                                      "shader.sample(self.image, uv)" + extra_samples)
                        checked = inx.Shader.check(str(gray), source=oversized)
                        assert not checked["valid"]
                        assert checked["diagnostics"][0]["code"] == "fullscreen-layout"
                        guid = database.get_guid_from_path(str(gray))
                        registry = AssetManager._get_registry()
                        version = registry.get_asset_version(guid)
                        gray.write_text(oversized, encoding="utf-8")
                        try:
                            inx.Shader.reload(str(gray))
                        except RuntimeError as error:
                            assert "exceeds 32 entries" in str(error)
                        else:
                            raise AssertionError("An oversized layout must reject the replacement")
                        assert registry.get_asset_version(guid) == version
                    elif pipeline.phase == 9:
                        gray.write_text(oversized_source, encoding="utf-8")
                        assert inx.Shader.reload(str(gray))
                    sequence = screen["accepted_sequence"]
                    changed, ticket = frame, None
                    game_frames.mark_changed()
                if frame > 160:
                    raise AssertionError("Author fullscreen readback timed out")
            except BaseException as error:
                failures.append(error)
                native.exit()

        native.set_post_draw_callback(after_draw)
        native.run()
        if failures:
            raise failures[0]
        assert completed
        print("AUTHOR_RENDERGRAPH_FULLSCREEN_OK", flush=True)
    finally:
        frontend.set_render_pipeline(None)
        pipeline.dispose()
        native.cleanup()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="infernux-slang-fullscreen-") as folder:
        run(Path(folder))
