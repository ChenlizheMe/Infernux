"""GPU author source is compiled statically, independently of the host script domain."""

import json

import pytest

from infernux._compiler.shader import parse_shader
from infernux._source_kinds import GPU_SOURCE_SUFFIXES, is_gpu_source, is_host_python_source, source_extension
from infernux.engine.project_context import get_script_module_name, is_project_script


SOURCE = '''import infernux.shader as shader

class Tint(shader.fullscreen):
    strength = shader.parameter.float(default=0.5, range=(0.0, 1.0), label="强度")
    color = shader.parameter.color(default=(0.2, 0.4, 0.8, 1.0), hdr=True)
    active = shader.parameter.bool(default=True)

    def main(self, uv: shader.vec2) -> shader.vec4:
        wave = shader.sin(uv.x * 3.0) * self.strength
        rgb = self.color.rgb * wave
        return shader.vec4(rgb if self.active else shader.vec3(0.0), self.color.a)
'''


def test_material_scalar_and_matrix_types_compile_for_both_targets():
    definition = parse_shader('''import infernux.shader as shader
class TypedMaterial(shader.frag):
    enabled = shader.material.bool(default=True)
    mask = shader.material.uint(default=2147483649, range=(0, 4294967295))
    basis = shader.material.mat3(default=((1.0, 0.2, 0.0), (0.0, 0.8, 0.1), (0.3, 0.0, 0.9)))
    def main(self, ctx: shader.mesh_input) -> shader.vec4:
        color = self.basis @ shader.vec3(0.2, 0.4, 0.6)
        if self.enabled and self.mask == 2147483649:
            return shader.vec4(color, 1.0)
        return shader.vec4(0.0)
''', "typed_material.frag.py", "typed_material")
    fields = {field.name: field for field in definition.parameters}
    assert fields["enabled"].kind == "bool" and fields["enabled"].default is True
    assert fields["mask"].kind == "uint" and fields["mask"].default == 0x80000001
    assert fields["basis"].kind == "mat3"
    assert {target["target"] for target in definition.compile()["targets"]} == {"spirv", "wgsl"}


@pytest.mark.parametrize("expression,kind", [
    ("shader.sin(1) + shader.sqrt(2) + 1 / 2", "float"),
    ("shader.sin(shader.ivec3(1, 2, 3))", "float3"),
    ("shader.ivec3(1, 3, -5) / 2", "float3"),
    ("shader.sign(shader.vec3(-1.0, 0.0, 1.0))", "int3"),
    ("shader.dot(shader.ivec3(1, 2, 3), shader.ivec3(3, 2, 1))", "int"),
    ("shader.frame_time() + shader.frame_delta_time()", "float"),
    ("2147483649", "uint"),
    ("-2147483648", "int"),
])
def test_intrinsic_results_keep_their_native_types(expression, kind):
    result = "shader.vec4(value, 1.0)" if kind.endswith("3") else "shader.vec4(value, 0.0, 0.0, 1.0)"
    source = f'''import infernux.shader as shader
class Math(shader.fullscreen):
    def main(self, uv: shader.vec2) -> shader.vec4:
        value = {expression}
        return {result}
'''
    definition = parse_shader(source, "数学.frag.py", "intrinsic_math")
    assert f"{kind} inx_value_value;" in definition.generated_source
    assert {target["target"] for target in definition.compile()["targets"]} == {"spirv", "wgsl"}


def test_shader_bindings_accept_target_keywords_and_keep_nested_names_distinct():
    definition = parse_shader('''import infernux.shader as shader
class Counter(shader.fullscreen):
    def step_count(self, uniform: float) -> float:
        余量 = uniform
        for namespace in range(2):
            余量 += float(namespace)
        return 余量

    def main(self, new: shader.vec2) -> shader.vec4:
        inx_value_new = self.step_count(new.x)
        return shader.vec4(new.y, inx_value_new, 0.0, 1.0)
''', "counter.frag.py", "counter")
    assert {target["target"] for target in definition.compile()["targets"]} == {"spirv", "wgsl"}


def test_frame_globals_are_optional_and_follow_library_dependencies(tmp_path):
    ordinary = parse_shader(SOURCE, "ordinary.frag.py", "ordinary")
    assert "import inx_frame;" not in ordinary.generated_source
    assert all(resource["name"] != "inx_globals" for target in ordinary.compile()["targets"]
               for resource in target["resources"])
    (tmp_path / "clock.shaderlib.py").write_text('''import infernux.shader as gpu
def time() -> float:
    return gpu.frame_time() + gpu.frame_delta_time()
''', encoding="utf-8")
    source = '''import infernux.shader as shader
from .clock import time
class Clock(shader.fullscreen):
    def main(self, uv: shader.vec2) -> shader.vec4:
        return shader.vec4(time(), uv.x, uv.y, 1.0)
'''
    definition = parse_shader(source, str(tmp_path / "clock.frag.py"), "clock")
    assert "import inx_frame;" not in definition.generated_source
    for target in definition.compile()["targets"]:
        globals = next(resource for resource in target["resources"] if resource["name"] == "inx_globals")
        assert (globals["set"], globals["binding"], globals["value"]["byte_size"]) == (2, 0, 160)
        assert [field["offset"] for field in globals["value"]["fields"]] == list(range(0, 160, 16))
    with pytest.raises(SyntaxError, match="takes no arguments"):
        parse_shader(source.replace("time()", "shader.frame_time(1.0)"), str(tmp_path / "invalid.frag.py"), "invalid")


def test_view_context_is_native_typed_data_shared_with_shader_libraries(tmp_path):
    (tmp_path / "view.shaderlib.py").write_text('''import infernux.shader as gpu
def describe(context: gpu.ViewContext) -> gpu.vec4:
    return gpu.vec4(context.size, context.near_clip, 1.0 if context.dithering else 0.0)
''', encoding="utf-8")
    source = '''import infernux.shader as shader
from .view import describe
class View(shader.fullscreen):
    def main(self, uv: shader.vec2) -> shader.vec4:
        context = shader.view()
        return describe(context)
'''
    path = str(tmp_path / "view.frag.py")
    definition = parse_shader(source, path, "view")
    assert not definition.parameters and "import inx_frame;" in definition.generated_source
    library = next(text for _, name, text in definition.libraries if name.endswith("view.shaderlib.py"))
    assert "import inx_frame;" in library  # The type annotation alone imports its owner.
    for target in definition.compile()["targets"]:
        globals = next(resource for resource in target["resources"] if resource["name"] == "inx_globals")
        assert globals["value"]["byte_size"] == 160
        assert [(f["name"], f["offset"]) for f in globals["value"]["fields"][-2:]] == [
            ("view_options", 128), ("raster_jitter_pixels", 144),
        ]
    with pytest.raises(SyntaxError, match="takes no arguments"):
        parse_shader(source.replace("shader.view()", "shader.view(1)"), path, "view")
    with pytest.raises(SyntaxError, match="Unknown shader stage input"):
        parse_shader(source.replace("describe(context)", "context.unknown"), path, "view")


def test_mesh_fragment_uses_native_geometry_and_material_domain():
    source = '''import infernux.shader as shader

class Grid(shader.frag):
    alpha_clip = 0.3
    tint = shader.material.color(default=(0.8, 0.3, 0.1, 1.0), hdr=True, label="颜色")
    scale = shader.material.float(default=2.0, range=(0.0, 4.0))
    image = shader.material.texture_2d(default="white", label="纹理")
    detail = shader.material.texture_2d(default="normal")

    def describe(self, normal: shader.vec3) -> shader.SurfaceData:
        return shader.SurfaceData(albedo=self.tint.rgb, normal_ws=normal, alpha=self.tint.a)

    def main(self, ctx: shader.mesh_input) -> shader.vec4:
        stripe = shader.step(0.5, shader.frac(ctx.position_ws.x * self.scale))
        image = shader.sample(self.image, ctx.uv0)
        detail = shader.sample_level(self.detail, ctx.uv0, 0.0)
        surface = self.describe(ctx.normal_ws)
        return shader.vec4(surface.albedo * stripe, surface.alpha) * image * detail
'''
    definition = parse_shader(source, "网格.frag.py", "mesh_grid")
    assert definition.domain == "mesh"
    for target in definition.compile()["targets"]:
        assert {(entry["name"], entry["stage"]) for entry in target["entries"]} == {
            ("vertex_main", "vertex"), ("fragment_main", "fragment"),
            ("vertex_main_visible", "vertex"),
        }
        locations = {(resource["set"], resource["binding"]): resource for resource in target["resources"]}
        assert {(0, 0), (1, 5), (2, 1), (2, 2), (2, 3)} <= locations.keys()
        fields = locations[0, 0]["value"]["fields"]
        assert [field["name"] for field in fields] == ["tint", "scale", "_alpha_clip_threshold"]
        assert [(locations[0, index]["name"], locations[0, index]["type"]) for index in range(1, 5)] == [
            ("image", 2), ("image", 4),
            ("detail", 2), ("detail", 4),
        ]
    texture_only = '''import infernux.shader as shader
class Sample(shader.frag):
    image = shader.material.texture_2d()
    def main(self, ctx: shader.mesh_input) -> shader.vec4:
        return shader.sample(self.image, ctx.uv0)
'''
    for target in parse_shader(texture_only, "纹理.frag.py", "texture_only").compile()["targets"]:
        parameters = next(resource for resource in target["resources"] if resource["set"] == 0 and resource["type"] == 0)
        assert [field["name"] for field in parameters["value"]["fields"]] == ["_alpha_clip_threshold"]


def test_static_fullscreen_schema_and_both_targets():
    definition = parse_shader(SOURCE, "测试.frag.py", "tint")
    assert [field.name for field in definition.parameters] == ["strength", "color", "active"]
    assert definition.parameters[0].range == (0.0, 1.0)
    assert definition.parameters[0].label == "强度"
    assert definition.parameters[1].hdr
    assert definition.parameters[2].default is True
    compiled = definition.compile()
    for target in compiled["targets"]:
        assert {(entry["name"], entry["stage"]) for entry in target["entries"]} == {
            ("vertex_main", "vertex"), ("fragment_main", "fragment"),
        }
        reflection = json.loads(target["reflection"])
        block = reflection["parameters"][0]["type"]["elementVarLayout"]["type"]
        assert [field["name"] for field in block["fields"]] == ["strength", "color", "active"]
        assert block["fields"][-1]["type"]["scalarType"] == "uint32"


def test_fullscreen_tuple_outputs_reflect_all_slots_for_both_targets():
    source = '''import infernux.shader as shader
class Outputs(shader.fullscreen):
    def main(self, ctx: shader.fragment_input) -> tuple[shader.uvec4, shader.uvec4, shader.vec4, shader.vec4]:
        pixel = shader.uvec2(ctx.position.xy)
        if pixel.x == 0:
            return (shader.uvec4(11), shader.uvec4(22), shader.vec4(0.25), shader.vec4(0.5))
        return (shader.uvec4(pixel, 0xffffffff, 0x80000000), shader.uvec4(33), shader.vec4(0.75), shader.vec4(1.0))
'''
    definition = parse_shader(source, "outputs.frag.py", "outputs")
    assert definition.color_outputs == ("uint4", "uint4", "float4", "float4")
    for target in definition.compile()["targets"]:
        fragment = next(entry for entry in target["entries"] if entry["stage"] == "fragment")
        assert [(value["location"], value["scalar"], value["components"]) for value in fragment["outputs"]] == [
            (0, 3, 4), (1, 3, 4), (2, 7, 4), (3, 7, 4)]


@pytest.mark.parametrize("domain,annotation,expression,message", [
    ("fullscreen", "tuple[shader.vec4, shader.uvec4]", "(shader.vec4(1.0),)", "tuple of 2"),
    ("fullscreen", "tuple[shader.vec4, shader.uvec4]", "(shader.vec4(1.0), shader.vec4(0.0))", "requires uint4"),
    ("fullscreen", "tuple[shader.vec3]", "(shader.vec3(1.0),)", "elements are"),
    ("fullscreen", "tuple[" + ",".join(["shader.vec4"] * 9) + "]", "(shader.vec4(1.0),)", "one and eight"),
    ("frag", "tuple[shader.vec4]", "(shader.vec4(1.0),)", "belong to shader.fullscreen"),
])
def test_fullscreen_tuple_reports_author_errors(domain, annotation, expression, message):
    context = "fragment_input" if domain == "fullscreen" else "mesh_input"
    source = f'''import infernux.shader as shader
class Outputs(shader.{domain}):
    def main(self, ctx: shader.{context}) -> {annotation}:
        return {expression}
'''
    with pytest.raises(SyntaxError, match=message):
        parse_shader(source, "outputs.frag.py", "outputs")


def test_each_temporal_input_has_engine_owned_validity_and_typed_library_calls(tmp_path):
    (tmp_path / "history.shaderlib.py").write_text('''import infernux.shader as shader
def sample(image: shader.History2D, uv: shader.vec2) -> shader.vec4:
    if image.valid:
        return shader.sample_level(image, uv, 0.0)
    return shader.vec4(0.0)
''', encoding="utf-8")
    source = '''import infernux.shader as shader
from .history import sample
class Temporal(shader.fullscreen):
    first = shader.input("previous_color", shader.History2D)
    second = shader.input("previous_moments", shader.History2D)
    gain = shader.parameter.float(default=0.5)
    def main(self, uv: shader.vec2) -> shader.vec4:
        return sample(self.first, uv) * self.gain + sample(self.second, uv)
'''
    definition = parse_shader(source, str(tmp_path / "temporal.frag.py"), "temporal")
    assert [field.name for field in definition.parameters] == ["gain"]
    assert [field.kind for field in definition.inputs] == ["History2D", "History2D"]
    for target in definition.compile()["targets"]:
        resources = target["resources"]
        parameters = next(resource for resource in resources if resource["name"] == "inx_parameters")
        assert parameters["value"]["byte_size"] == 16
        assert [(field["name"], field["offset"]) for field in parameters["value"]["fields"]] == [
            ("gain", 0), ("_inx_history_valid_first", 4), ("_inx_history_valid_second", 8)]
        assert [resource["name"] for resource in resources if resource["type"] == 2] == ["first", "second"]
    with pytest.raises(SyntaxError, match="reserved for engine state"):
        parse_shader(source.replace("gain =", "_inx_history_valid_first ="),
                     str(tmp_path / "invalid.frag.py"), "invalid")


def test_resource_fields_do_not_shadow_engine_symbols_or_each_other():
    def compile_fields(names):
        history, color, buffer, globals, prefixed = names
        source = f'''import infernux.shader as shader
class Resources(shader.fullscreen):
    {history} = shader.input("previous_color", shader.History2D)
    {color} = shader.input("source_color", shader.Color2D)
    {buffer} = shader.input("samples", shader.Buffer[shader.vec4])
    {globals} = shader.input("auxiliary_color", shader.Color2D)
    {prefixed} = shader.input("previous_auxiliary", shader.History2D)
    gain = shader.parameter.float(default=0.5)
    def main(self, uv: shader.vec2) -> shader.vec4:
        result = shader.sample_level(self.{color}, uv, 0.0) + self.{buffer}[0]
        result += shader.sample_level(self.{globals}, uv, 0.0)
        if self.{history}.valid:
            result += shader.sample_level(self.{history}, uv, 0.0)
        if self.{prefixed}.valid:
            result += shader.sample_level(self.{prefixed}, uv, 0.0)
        return result * self.gain + shader.vec4(shader.frame_delta_time())
'''
        definition = parse_shader(source, "resource_names.frag.py", "resource_names")
        assert [(field.name, field.semantic) for field in definition.inputs] == list(zip(names, (
            "previous_color", "source_color", "samples", "auxiliary_color", "previous_auxiliary")))
        compiled = definition.compile()
        result = {}
        for target in compiled["targets"]:
            resources = target["resources"]
            # Engine state retains its own name; only authored resources are
            # restored to their public field names by native reflection.
            assert any(resource["name"] == "inx_globals" for resource in resources)
            assert {resource["name"] for resource in resources} == {*names, "inx_parameters", "inx_globals"}
            logical = {name: str(index) for index, name in enumerate(names)}
            result[target["target"]] = [dict(resource, name=logical.get(resource["name"], resource["name"]))
                                        for resource in resources]
            parameters = next(resource for resource in resources if resource["name"] == "inx_parameters")
            fields = parameters["value"]["fields"]
            assert [field["name"] for field in fields] == ["gain", "_inx_history_valid_" + history,
                "_inx_history_valid_" + prefixed, "_inx_buffer_offset_" + buffer, "_inx_buffer_count_" + buffer]
            # Uniform metadata is logical too; normalize those field names
            # before comparing the descriptor/layout contract to safe names.
            aliases = {prefix + name: prefix + replacement for name, replacement in logical.items()
                       for prefix in ("_inx_history_valid_", "_inx_buffer_offset_", "_inx_buffer_count_")}
            for field in fields:
                field["name"] = aliases.get(field["name"], field["name"])
        return result

    collisions = compile_fields(("history", "parameters", "buffer_float4", "globals", "author_resource_history"))
    ordinary = compile_fields(("previous", "source", "values", "auxiliary", "previous_auxiliary"))
    assert collisions == ordinary
    assert collisions.keys() == {"spirv", "wgsl"}


def test_material_texture_fields_keep_bindings_when_named_like_engine_symbols():
    definition = parse_shader('''import infernux.shader as shader
class Material(shader.frag):
    parameters = shader.material.texture_2d(default="white")
    history = shader.material.texture_2d(default="normal")
    gain = shader.material.float(default=0.5)
    def main(self, ctx: shader.mesh_input) -> shader.vec4:
        return (shader.sample(self.parameters, ctx.uv0) + shader.sample(self.history, ctx.uv0)) * self.gain
''', "resource_material.frag.py", "resource_material")
    for target in definition.compile()["targets"]:
        resources = {resource["name"]: resource for resource in target["resources"]
                     if resource["type"] == 2 and resource["set"] == 0}
        assert resources.keys() == {"parameters", "history"}
        assert [(resources[name]["set"], resources[name]["binding"]) for name in ("parameters", "history")] == [
            (0, 1), (0, 3)]


def test_active_resource_tree_owns_builtin_models_and_libraries(tmp_path, monkeypatch):
    from pathlib import Path
    from shutil import copyfile
    from infernux.resources import get_package_resources_path

    root = tmp_path / "resources"
    library = root / "shaders" / "lib"
    library.mkdir(parents=True)
    shaders = Path(get_package_resources_path()) / "shaders"
    pbr = root / "shaders/pbr.shadingmodel.py"
    depth = library / "ray_surface_depth.shaderlib.py"
    copyfile(shaders / pbr.name, pbr)
    copyfile(shaders / "lib" / depth.name, depth)
    (library / "active.shaderlib.py").write_text('''import infernux.shader as shader
def color() -> shader.vec3:
    return shader.vec3(0.2, 0.4, 0.6)
''', encoding="utf8")
    monkeypatch.setattr("infernux.resources.resources_path", str(root))
    source = '''import infernux.shader as shader
from infernux.shader.lib.active import color
class Paint(shader.surface):
    def surface(self, ctx: shader.SurfaceContext) -> shader.SurfaceData:
        return shader.SurfaceData(albedo=color())
'''
    definition = parse_shader(source, str(tmp_path / "paint.frag.py"), "active_resources")
    assert definition.deferred_model == "PBR"
    paths = {path for _, path, _ in definition.libraries}
    assert str(pbr.resolve()) in paths
    assert str(depth.resolve()) in paths
    assert str((library / "active.shaderlib.py").resolve()) in paths
    assert len(definition.compile()["targets"]) == 2


def test_shader_identity_visibility_and_render_defaults_are_literal_metadata():
    from infernux._compiler.shader import _prepare_source

    source = '''import infernux.shader as shader
class Paint(shader.surface):
    shader_id = "example/materials/paint"
    hidden = True
    surface_type = "transparent"
    cull_mode = "none"
    alpha_clip = 0.25
    cast_shadows = False
    receive_shadows = False
    def surface(self, ctx: shader.SurfaceContext) -> shader.SurfaceData:
        return shader.SurfaceData(albedo=shader.vec3(0.8), alpha=0.6)
'''
    definition = parse_shader(source, "different_file_name.frag.py", "metadata_surface")
    assert definition.info["shader_id"] == "example/materials/paint" and definition.info["hidden"]
    assert definition.info["render_queue"] == 3000 and definition.info["depth_write"] is False
    assert definition.info["blend"] == "alpha" and definition.info["alpha_clip"] == .25
    assert "static const bool INX_RECEIVE_SHADOWS = false;" in definition.generated_source
    assert not {"shader_id", "hidden", "alpha_clip", "render_queue"} & {field.name for field in definition.parameters}
    prepared, libraries, metadata, ranges = _prepare_source(
        source, "different_file_name.frag.py", "metadata", lambda path: pytest.fail("Metadata reads no dependencies"),
        metadata_only=True)
    assert not prepared and not libraries and not ranges and json.loads(metadata) == definition.info
    with pytest.raises(SyntaxError, match="Invalid shader declaration: hidden"):
        parse_shader(source.replace("hidden = True", "hidden = 1"), "bad.frag.py", "bad_metadata")


def test_unlit_model_retains_geometry_passes_without_lighting_resources(tmp_path):
    from infernux._compiler.shading_model import default_shading_model

    model = default_shading_model().with_name("unlit.shadingmodel.py")
    source = f'''import infernux.shader as shader
class Painted(shader.surface):
    shading_model = shader.ref({model.as_posix()!r})
    tint = shader.material.color(default=(0.2, 0.4, 0.8, 1.0))
    def surface(self, ctx: shader.SurfaceContext) -> shader.SurfaceData:
        return shader.SurfaceData(albedo=self.tint.rgb, emission=shader.vec3(0.1), alpha=self.tint.a)
'''
    definition = parse_shader(source, str(tmp_path / "painted.frag.py"), "painted_unlit")
    assert definition.shading_model == definition.deferred_model == "Unlit"
    assert str(model) in {path for _, path, _ in definition.libraries}
    for target in definition.compile()["targets"]:
        entries = {entry["name"]: {tuple(binding) for binding in entry["bindings"]} for entry in target["entries"]}
        assert "fragment_gbuffer" in entries
        assert not any(binding[0] == 1 for binding in entries["fragment_main"])
        assert not any(binding[0] == 1 for binding in entries["fragment_forward_plus"])


def test_custom_shading_model_has_typed_context_imports_and_specialized_lights(tmp_path):
    from infernux._compiler.shader import _prepare_source

    (tmp_path / "bands.shaderlib.py").write_text('''import infernux.shader as shader
def band(value: float, threshold: float) -> float:
    return shader.mix(0.25, 1.0, shader.step(threshold, value))
''', encoding="utf-8")
    model = tmp_path / "band.shadingmodel.py"
    model.write_text('''import infernux.shader as shader
from .bands import band
class Band(shader.shadingmodel):
    lighting_contract = "custom_response"
    def response(self, value: float, threshold: float) -> float:
        return band(value, threshold)
    def shade_light(self, surface: shader.SurfaceData, ctx: shader.ShadingContext, light: shader.LightData) -> shader.vec3:
        weight = self.response(shader.max(0.0, shader.dot(surface.normal_ws, light.direction)), surface.shading_param0)
        direct = surface.albedo * light.color * light.attenuation * light.shadow * weight
        return direct
    def shade(self, surface: shader.SurfaceData, ctx: shader.ShadingContext) -> shader.vec3:
        ambient = shader.lighting.ambient(ctx, surface.normal_ws) * surface.albedo * surface.occlusion
        return shader.lighting.direct(surface, ctx) + ambient + surface.emission
''', encoding="utf-8")
    source = '''import infernux.shader as shader
class Painted(shader.surface):
    shading_model = shader.ref("./band.shadingmodel.py")
    def surface(self, ctx: shader.SurfaceContext) -> shader.SurfaceData:
        return shader.SurfaceData(albedo=shader.vec3(0.5), shading_param0=0.55)
'''
    definition = parse_shader(source, str(tmp_path / "painted.frag.py"), "painted_band")
    assert definition.shading_model == "Band" and definition.deferred_model is None
    for target in definition.compile()["targets"]:
        entries = {entry["name"]: {tuple(binding) for binding in entry["bindings"]} for entry in target["entries"]}
        assert "fragment_gbuffer" not in entries
        assert not {(1, 1), (1, 2), (1, 3)} & entries["fragment_main"]
        assert (1, 1) in entries["fragment_forward_plus"]
    _, libraries, schema, _ = _prepare_source(model.read_text(encoding="utf-8"), str(model), "band", None)
    assert json.loads(schema)["lighting_contract"] == "custom_response"
    assert str(tmp_path / "bands.shaderlib.py") in {path for _, path, _ in libraries}
    original = model.read_text(encoding="utf-8")
    model.write_text(original.replace("def shade_light(", "def other_light("), encoding="utf-8")
    with pytest.raises(SyntaxError, match="lighting.direct requires shade_light"):
        parse_shader(source, str(tmp_path / "painted.frag.py"), "missing_response")
    model.write_text(original, encoding="utf-8")
    model.write_text(model.read_text(encoding="utf-8").replace("ctx, surface.normal_ws", "ctx.uv0, surface.normal_ws"), encoding="utf-8")
    with pytest.raises(SyntaxError, match="Unknown shader stage input: uv0"):
        parse_shader(source, str(tmp_path / "painted.frag.py"), "invalid_band")


def test_builtin_toon_uses_shared_light_response_and_surface_passes():
    from infernux._compiler.shading_model import default_shading_model

    model = default_shading_model().with_name("toon.shadingmodel.py")
    path = model.with_name("toon.frag.py")
    source = path.read_text(encoding="utf8").replace('shader.ref("infernux/shading/toon")',
                                                    f'shader.ref({str(model)!r})')
    definition = parse_shader(source, str(path), "builtin_toon")
    assert definition.shading_model == definition.deferred_model == "Toon"
    assert definition.info["shader_id"] == "infernux/toon"
    fields = {parameter.name for parameter in definition.parameters}
    assert {"diffuse_threshold", "band_softness", "normal_map"} <= fields
    for target in definition.compile()["targets"]:
        entries = {entry["name"] for entry in target["entries"]}
        assert {"fragment_main", "fragment_forward_plus", "fragment_gbuffer", "fragment_depth", "vertex_shadow"} <= entries


def test_surface_specializes_light_resources_and_preserves_context():
    source = '''import infernux.shader as shader
class Painted(shader.surface):
    tint = shader.material.color(default=(0.2, 0.4, 0.8, 1.0))
    def surface(self, ctx: shader.SurfaceContext) -> shader.SurfaceData:
        return shader.SurfaceData(albedo=self.tint.rgb, normal_ws=ctx.normal_ws, alpha=self.tint.a)
'''
    definition = parse_shader(source, "表面.frag.py", "painted_surface")
    assert definition.surface and definition.domain == "mesh"
    assert definition.parameters[-1].name == "_alpha_clip_threshold" and definition.parameters[-1].internal
    for target in definition.compile()["targets"]:
        entries = {entry["name"]: {tuple(binding) for binding in entry["bindings"]} for entry in target["entries"]}
        assert (2, 4) in entries["vertex_main"]  # Identity, layer and receive-shadow flags.
        assert {(1, 5), (1, 7), (2, 4)} <= entries["vertex_shadow"]
        assert (1, 7) not in entries["vertex_main"]
        assert {(1, 0), (1, 4), (1, 6)} <= entries["fragment_main"]
        assert not {(1, 1), (1, 2), (1, 3)} & entries["fragment_main"]
        assert {(1, 1), (1, 2), (1, 3)} <= entries["fragment_forward_plus"]
        assert {"vertex_motion", "fragment_gbuffer", "fragment_depth", "fragment_shadow", "fragment_picking", "fragment_motion",
                "fragment_normal", "fragment_base_color"} <= entries.keys()
        # Geometry outputs retain the authored surface and alpha decision,
        # without linking light lists or shadow resources into their stages.
        for name in ("fragment_gbuffer", "fragment_depth", "fragment_shadow", "fragment_picking", "fragment_motion",
                     "fragment_normal", "fragment_base_color"):
            assert not any(binding[0] == 1 for binding in entries[name])


def test_depth_and_integer_ports_keep_their_value_types_and_reject_filtered_ids():
    source = '''import infernux.shader as shader
class ReadBuffers(shader.fullscreen):
    depth = shader.input("depth", shader.Depth2D)
    identity = shader.input("object", shader.UInt2D)
    radiance = shader.input("radiance", shader.Color2D)
    color = shader.input("color", shader.Color2D)
    def main(self, ctx: shader.fragment_input) -> shader.vec4:
        pixel = shader.ivec2(ctx.position.xy)
        z = shader.load(self.depth, pixel, 0)
        identity = shader.load(self.identity, pixel, 0)
        size = shader.dimensions(self.identity, 0)
        return shader.vec4(z, float(identity.x), float(size.x), 1.0) + shader.load(self.radiance, pixel, 0) + shader.sample(self.color, ctx.uv)
'''
    for target in parse_shader(source, "场景缓冲.frag.py", "read_buffers").compile()["targets"]:
        images = {(resource["name"], resource["type"]): resource for resource in target["resources"]}
        assert not images["depth", 2]["depth"]
        assert images["depth", 2]["sample_type"] == 1  # Raw D32 and R32 both bind as unfilterable float.
        assert images["depth", 4]["sampler_type"] == 1  # Nearest sampling on every backend.
        assert images["identity", 2]["sample_type"] == 3  # Uint, never a filtered float image.
        assert ("identity", 4) not in images
        assert images["radiance", 2]["sample_type"] == 1  # HDR32 texel loads work on baseline WebGPU.
        assert images["color", 2]["sample_type"] == 0  # The authored sampler still filters color.
    with pytest.raises(SyntaxError, match="pixel coordinates"):
        parse_shader(source.replace("shader.load(self.identity, pixel, 0)", "shader.sample(self.identity, ctx.uv)"),
                     "场景缓冲.frag.py", "read_buffers")


def test_shader_files_never_enter_host_discovery(tmp_path):
    root = str(tmp_path)
    for suffix in GPU_SOURCE_SUFFIXES:
        path = tmp_path / "Assets" / ("物体" + suffix.upper())
        assert is_gpu_source(path)
        assert source_extension(path) == suffix
        assert not is_host_python_source(path)
        assert not is_project_script(str(path), root)
        assert get_script_module_name(str(path), root) is None
    assert is_host_python_source("物体.py")
    assert not is_host_python_source("物体.particle.py")
    assert not is_gpu_source("物体.frag.py.txt")


def test_static_source_does_not_execute_host_code(tmp_path):
    sentinel = tmp_path / "executed"
    statement = f'__import__("pathlib").Path({str(sentinel)!r}).touch()\n'
    with pytest.raises(SyntaxError) as failure:
        parse_shader(statement + SOURCE, "副作用.frag.py", "side_effect")
    assert failure.value.filename == "副作用.frag.py"
    assert failure.value.lineno == 1
    assert not sentinel.exists()


def test_generated_diagnostics_keep_author_path_and_line():
    definition = parse_shader(SOURCE.replace("uv.x", "uv.z"), "错误.frag.py", "invalid_swizzle")
    with pytest.raises(RuntimeError, match=r"错误.frag.py:9:"):
        definition.compile()


@pytest.mark.parametrize("source,code", [
    ("import numpy as np\n" + SOURCE, "author.import"),
    (SOURCE.replace("parameter.float(default=0.5", "parameter.int(default=0.5"), "author.parameter"),
    (SOURCE.replace("parameter.bool(default=True)", "parameter.bool(default=1)"), "author.parameter"),
    (SOURCE.replace("parameter.float(default=0.5, range=(0.0, 1.0)",
                    "parameter.int(default=0, range=(0.0, 1.0)"), "author.parameter"),
    (SOURCE.replace("parameter.float(default=0.5, range=(0.0, 1.0)",
                    "parameter.uint(default=0, range=(-1, 1)"), "author.parameter"),
    (SOURCE.replace("range=(0.0, 1.0)", "range=(1.0, 1.0)"), "author.parameter"),
])
def test_author_diagnostics_are_structured_before_native_compilation(source, code):
    with pytest.raises(SyntaxError) as failure:
        parse_shader(source, "静态检查.frag.py", "checked")
    diagnostic = failure.value.diagnostics[0]
    assert diagnostic["code"] == code
    assert diagnostic["phase"] == "author" and diagnostic["severity"] == "error"
    assert diagnostic["path"] == "静态检查.frag.py" and diagnostic["line"] > 0
    assert diagnostic["column"] > 0 and diagnostic["end_line"] >= diagnostic["line"]


def test_native_error_records_keep_author_statement_ranges_and_recover():
    definition = parse_shader(SOURCE.replace("uv.x", "uv.z"), "错误.frag.py", "invalid_swizzle")
    with pytest.raises(RuntimeError) as failure:
        definition.compile()
    errors = [item for item in failure.value.diagnostics if item["severity"] == "error"]
    assert errors and errors[0]["path"] == "错误.frag.py" and errors[0]["line"] == 9
    assert (errors[0]["column"], errors[0]["end_line"], errors[0]["end_column"]) == (9, 9, len(SOURCE.splitlines()[8]) + 1)
    assert errors[0]["phase"] == "compile" and errors[0]["code"].startswith("E")
    assert parse_shader(SOURCE, "错误.frag.py", "invalid_swizzle").compile()["targets"]


def test_packaged_standard_module_is_found_by_native_loader():
    from infernux.lib import _Infernux

    # The Windows extension loader uses extended-length DLL paths. Slang must
    # find its module before enforcing the upstream experimental-module gate.
    source = 'import slang.numerics; [shader("compute")][numthreads(1,1,1)] void main() {}'
    with pytest.raises(RuntimeError, match="experimental module"):
        _Infernux._compile_shader_program(source, "standard.compute.py", "standard")


def test_sky_projection_belongs_to_the_selected_vertex_asset():
    from pathlib import Path
    from infernux.resources import resources_path

    root = Path(resources_path) / "shaders"
    vertex = root / "skybox.vert.py"
    for name in ("skybox_procedural", "skybox_panoramic"):
        path = root / (name + ".frag.py")
        source = path.read_text(encoding="utf-8")
        ordinary = parse_shader(source, str(path), name)
        assert ordinary.vertex_source is None
        assert "inx_vertex_author::project" not in ordinary.generated_source
        definition = parse_shader(source, str(path), name, vertex_path=str(vertex))
        assert definition.info["render_queue"] == 32767
        assert definition.info["depth_write"] is False
        assert definition.vertex_source == str(vertex.resolve())
        for target in definition.compile()["targets"]:
            assert {entry["name"] for entry in target["entries"] if entry["stage"] == "vertex"} == {"vertex_main", "vertex_main_visible"}
            assert "fragment_main" in {entry["name"] for entry in target["entries"]}
            camera = next(resource for resource in target["resources"] if resource["name"] == "inx_view")
            assert (camera["set"], camera["binding"]) == (1, 5)

    surface = root / "error.frag.py"
    with pytest.raises(SyntaxError, match="shader.surface shares engine projection"):
        parse_shader(surface.read_text(encoding="utf-8"), str(surface), "invalid_sky", vertex_path=str(vertex))


def test_error_surface_supplies_the_standard_auxiliary_passes():
    from pathlib import Path
    from infernux.resources import resources_path

    path = Path(resources_path) / "shaders/error.frag.py"
    definition = parse_shader(path.read_text(encoding="utf-8"), str(path), "error")
    assert definition.info["shader_id"] == "infernux/internal/error"
    assert definition.info["hidden"] is True
    for target in definition.compile()["targets"]:
        assert {"vertex_main", "vertex_shadow", "vertex_motion", "fragment_main", "fragment_gbuffer",
                "fragment_picking", "fragment_depth", "fragment_normal", "fragment_base_color", "fragment_motion"} <= {
                    entry["name"] for entry in target["entries"]}


@pytest.mark.parametrize("domain,context", [("fullscreen", "fragment_input"), ("frag", "mesh_input")])
def test_camera_matrices_share_one_native_resource_across_stages(domain, context):
    source = f'''import infernux.shader as shader
from infernux.shader.lib.camera import world_position
class Camera(shader.{domain}):
    def main(self, ctx: shader.{context}) -> shader.vec4:
        camera = shader.camera()
        world = world_position(shader.vec2(0.25, 0.75), 0.625, camera)
        clip = camera.previous_view_projection_matrix @ shader.vec4(world, 1.0)
        return shader.vec4(clip.xyz / clip.w, camera.projection_params.x)
'''
    definition = parse_shader(source, "camera.frag.py", "camera_" + domain)
    for target in definition.compile()["targets"]:
        cameras = [resource for resource in target["resources"] if resource["name"] == "inx_view"]
        assert len(cameras) == 1
        camera = cameras[0]
        assert (camera["set"], camera["binding"], camera["value"]["byte_size"]) == (1, 5, 352)
        assert [field["offset"] for field in camera["value"]["fields"]] == [0, 64, 128, 192, 256, 320, 336]
        entries = {entry["name"]: {tuple(binding) for binding in entry["bindings"]} for entry in target["entries"]}
        assert (1, 5) in entries["fragment_main"]
        assert ((1, 5) in entries["vertex_main"]) == (domain == "frag")
    with pytest.raises(SyntaxError, match="takes no arguments"):
        parse_shader(source.replace("shader.camera()", "shader.camera(1)"), "camera.frag.py", "invalid_camera")


@pytest.mark.parametrize("domain,context,uv", [("fullscreen", "fragment_input", "uv"), ("frag", "mesh_input", "uv0")])
def test_fragment_output_preserves_color_depth_and_clipping(domain, context, uv):
    source = f'''import infernux.shader as shader
class Depth(shader.{domain}):
    def main(self, ctx: shader.{context}) -> shader.FragmentOutput:
        shader.clip(ctx.{uv}.x - 0.25)
        return shader.FragmentOutput(color=shader.vec4(0.25, 0.5, 0.75, 1.0), depth=0.625)
'''
    definition = parse_shader(source, "depth.frag.py", "depth_" + domain)
    assert "InxFragmentOutput fragment_main(" in definition.generated_source
    expected = {"vertex_main", "fragment_main"}
    if domain == "frag":
        expected.add("vertex_main_visible")
    for target in definition.compile()["targets"]:
        assert {entry["name"] for entry in target["entries"]} == expected
    with pytest.raises(SyntaxError, match="FragmentOutput.depth requires float"):
        parse_shader(source.replace("depth=0.625", "depth=shader.vec2(0.5)"), "depth.frag.py", "bad_depth")


def test_surface_clip_inside_helper_requires_coverage_without_material_threshold():
    source = """import infernux.shader as shader
class Mask(shader.surface):
    def coverage(self, u: float) -> float:
        shader.clip(u - 0.5)
        return u

    def surface(self, ctx: shader.SurfaceContext) -> shader.SurfaceData:
        return shader.SurfaceData(albedo=shader.vec3(self.coverage(ctx.uv0.x)))
"""
    masked = parse_shader(source, "mask.frag.py", "masked")
    opaque = parse_shader(source.replace("shader.clip(u - 0.5)", ""), "solid.frag.py", "solid")
    assert masked.info["authored_clip"] is True
    assert not opaque.info.get("authored_clip")
    assert "$coverage_guard" not in masked.generated_source
    assert "$coverage_guard" not in opaque.generated_source


def test_editor_shader_authors_use_standard_libraries_and_explicit_vertex_selection():
    from infernux._compiler.shading_model import default_shading_model

    root = default_shading_model().parent
    vertex = root / "grid.vert.py"
    for name in ("grid", "gizmo", "gizmo_icon", "outline_composite"):
        path = root / (name + ".frag.py")
        definition = parse_shader(path.read_text(encoding="utf-8"), str(path), "builtin_" + name,
                                  vertex_path=vertex if name == "grid" else None)
        assert definition.info["shader_id"] == "infernux/editor/" + name
        assert definition.info["hidden"] is True
        assert "vertex_shader" not in definition.info
        for target in definition.compile()["targets"]:
            assert {"vertex_main", "fragment_main"} <= {entry["name"] for entry in target["entries"]}
        if name == "grid":
            assert {parameter.name for parameter in definition.parameters} >= {"fade_start", "fade_end"}


def test_lit_surface_compiles_raster_and_secondary_sampling_from_one_author():
    from infernux._compiler.shading_model import default_shading_model
    from infernux.lib import _Infernux

    path = default_shading_model().with_name("lit.frag.py")
    definition = parse_shader(path.read_text(encoding="utf-8"), str(path), "builtin_lit")
    assert definition.generated_source.count("InxSurfaceData inx_author_surface") == 1
    raster = definition.compile()
    probe = """
RWStructuredBuffer<float4> hit_normal;
[shader("compute")] [numthreads(1, 1, 1)]
void evaluate_hit(uint3 id : SV_DispatchThreadID)
{
    InxMeshInput hit = (InxMeshInput)0;
    hit.normal_ws = float3(0, 0, 1);
    hit.tangent_ws = float4(1, 0, 0, 1);
    hit.color = float3(1);
    hit.line_color = float4(1);
    InxSecondarySurfaceSampling sampling = {float(id.x), float3(1, 0, 0), float3(0, 1, 0),
                                           float2(0, 1), float2(1, 0)};
    InxSurfaceData surface;
    bool covered = inx_evaluate_secondary_surface(hit, true, sampling, surface);
    hit_normal[id.x] = float4(surface.normal_ws, covered ? surface.alpha : -1.0);
}
"""
    secondary = _Infernux._compile_shader_program(
        definition.generated_source + probe, str(path), "builtin_lit", definition.libraries,
        targets=["spirv", "wgsl"], source_ranges=definition.source_ranges, entry_point="evaluate_hit",
    )
    assert {target["target"] for target in secondary["targets"]} == {"spirv", "wgsl"}
    wgsl = next(target for target in raster["targets"] if target["target"] == "wgsl")
    fragment = next(entry["code"] for entry in wgsl["entries"] if entry["name"] == "fragment_normal")
    wgsl = next(target for target in secondary["targets"] if target["target"] == "wgsl")
    compute, = wgsl["entries"]
    assert b"textureSample(" in fragment and b"dpdx" in fragment and b"discard" in fragment
    assert b"textureSampleLevel" in compute["code"]
    assert all(operation not in compute["code"] for operation in (b"textureSample(", b"dpdx", b"dpdy", b"discard"))


@pytest.mark.parametrize("visibility", [False, True], ids=["closest", "visibility"])
def test_fullscreen_world_ray_uses_shared_lit_and_reflected_inputs(tmp_path, visibility):
    from pathlib import Path

    from infernux._compiler.shader import _prepare_source
    from infernux.lib import _Infernux

    helper = tmp_path / "reflections.shaderlib.py"
    helper_source = '''import infernux.shader as gpu
from infernux.shader.lib.surface import decode_octahedral_normal

def closest(uv: gpu.vec2) -> gpu.RaySurfaceHit:
    direction = decode_octahedral_normal(uv * 0.125)
    return gpu.ray.trace_closest(gpu.vec3(uv, 0.0), direction, 0.01, 4.0, gpu.uint(1), 0.0)
'''
    imports = "" if visibility else "from .reflections import closest\n"
    body = '''        visible = shader.ray.trace_visibility(shader.vec3(uv, 0.0), shader.vec3(0.0, 0.0, 1.0),
                                              0.01, 4.0, shader.uint(1), 0.0)
        return shader.vec4(shader.vec3(1.0 if visible else 0.0), 1.0)
''' if visibility else '''        hit = closest(uv)
        if not hit.available:
            return shader.vec4(0.0)
        if hit.found:
            return shader.vec4(hit.surface.albedo * hit.surface.occlusion,
                               hit.distance + hit.position_ws.z + float(hit.surface_id))
        return shader.vec4(0.25)
'''
    text = "import infernux.shader as shader\n" + imports + '''
class Reflection(shader.fullscreen):
    def main(self, uv: shader.vec2) -> shader.vec4:
''' + body
    reads = []

    def read(path):
        path = Path(path)
        reads.append(path.name)
        return helper_source if path == helper else path.read_text(encoding="utf-8")

    path = str(tmp_path / "reflection.frag.py")
    generated, libraries, schema_text, ranges = _prepare_source(text, path, "reflection", read)
    assert reads.count("lit.frag.py") == reads.count("surface.shaderlib.py") == 1
    assert len({module for module, _, _ in libraries}) == len(libraries)
    assert [Path(path).name for module, path, _ in libraries if module == "inx_ray_lit"] == ["lit.frag.py"]
    assert any(Path(span[0]).name == "lit.frag.py" for span in ranges)
    # Material headers point into a byte-addressed stream of variable-size payloads.
    buffer_strides = {"world_ray_geometry": 16, "world_ray_meshes": 16, "ray_lit_materials": 4}
    array_names = {"ray_color_pages", "ray_data_pages"}
    samplers = {"ray_color_sampler", "ray_data_sampler"}
    inputs = {field["name"]: field["kind"] for field in json.loads(schema_text)["inputs"]}
    assert inputs == dict.fromkeys(buffer_strides, "WorldBuffer") | dict.fromkeys(array_names, "Color2DArray")
    compiled = _Infernux._compile_shader_program(generated, path, "reflection", libraries,
                                               targets=["spirv", "wgsl"], source_ranges=ranges,
                                               input_kinds=list(inputs.items()))
    for target in compiled["targets"]:
        entries = {entry["name"]: entry for entry in target["entries"]}
        assert not entries["vertex_main"]["bindings"]
        fragment = entries["fragment_main"]
        resources = {item["name"]: item for item in target["resources"]
                     if [item["set"], item["binding"]] in fragment["bindings"]}
        assert resources.keys() == inputs.keys() | samplers
        assert all(item["set"] == 0 for item in resources.values())
        for name, stride in buffer_strides.items():
            assert resources[name]["read_only"] and resources[name]["element_stride"] == stride
        assert all(resources[name]["dimension"] == 3 for name in array_names)
        if target["target"] == "wgsl":
            assert b"textureSampleLevel" in fragment["code"]
            assert b"textureSample(" not in fragment["code"]


@pytest.mark.parametrize("domain, context, mask, code", [
    ("frag", "mesh_input", "shader.uint(1)", "author.stage"),
    ("fullscreen", "fragment_input", "1", "author.type"),
])
def test_world_ray_query_reports_stage_and_argument_errors(domain, context, mask, code):
    text = f'''import infernux.shader as shader
class Reflection(shader.{domain}):
    def main(self, ctx: shader.{context}) -> shader.vec4:
        visible = shader.ray.trace_visibility(shader.vec3(0.0), shader.vec3(0.0, 0.0, 1.0), 0.01, 4.0, {mask}, 0.0)
        return shader.vec4(1.0 if visible else 0.0)
'''
    with pytest.raises(SyntaxError) as failure:
        parse_shader(text, "reflection.frag.py", "reflection")
    assert failure.value.diagnostics[0]["code"] == code
    assert failure.value.filename == "reflection.frag.py" and failure.value.lineno == 4


def test_deferred_lighting_reuses_surface_models_and_the_view_resource_contract():
    from infernux._compiler.shading_model import default_shading_model

    path = default_shading_model().with_name("deferred_lighting.frag.py")
    definition = parse_shader(path.read_text(encoding="utf-8"), str(path), "builtin_deferred_lighting")
    assert definition.info["shader_id"] == "infernux/internal/deferred_lighting"
    assert definition.info["hidden"] is True
    models = {source_path for _, source_path, _ in definition.libraries if source_path.endswith(".shadingmodel.py")}
    assert models == {str(default_shading_model().with_name(name + ".shadingmodel.py"))
                      for name in ("pbr", "unlit", "toon")}
    for target in definition.compile()["targets"]:
        resources = {resource["name"]: resource for resource in target["resources"]}
        assert resources["inx_view"]["set"] == resources["lighting"]["set"] == 1
        assert resources["inx_view"]["binding"] == 5
        assert resources["lighting"]["binding"] == 4
        assert {resources[name]["binding"] for name in (
            "canonical_lights", "forward_plus_tile_headers", "forward_plus_tile_masks")} == {1, 2, 3}
        assert {(resource["set"], resource["binding"]) for resource in resources.values()
                if resource["name"] in {"shadow_image", "shadow_sampler"}} == {(1, 0), (1, 6)}


def test_material_lighting_specialization_crosses_shader_library_calls(tmp_path):
    (tmp_path / "lighting.shaderlib.py").write_text('''import infernux.shader as shader
def shade(surface: shader.SurfaceData, context: shader.ShadingContext, model: shader.uint) -> shader.vec3:
    return shader.lighting.shade(surface, context, model)
''', encoding="utf-8")
    (tmp_path / "response.shaderlib.py").write_text('''import infernux.shader as shader
from .lighting import shade
def response(surface: shader.SurfaceData, context: shader.ShadingContext, model: shader.uint) -> shader.vec3:
    return shade(surface, context, model)
''', encoding="utf-8")
    source = '''import infernux.shader as shader
from .response import response
class Deferred(shader.fullscreen):
    def helper(self, surface: shader.SurfaceData, context: shader.ShadingContext) -> shader.vec3:
        return response(surface, context, shader.uint(1))
    def main(self, uv: shader.vec2) -> shader.vec4:
        context = shader.ShadingContext(position_ws=shader.vec3(0.0), geometric_normal_ws=shader.vec3(0.0, 1.0, 0.0),
            view_depth=1.0, pixel_position=uv, layer_mask=shader.uint(4294967295), receives_shadows=False)
        return shader.vec4(self.helper(shader.SurfaceData(), context), 1.0)
'''
    definition = parse_shader(source, str(tmp_path / "deferred.frag.py"), "library_deferred")
    assert "helper<true>" in definition.generated_source
    with_plane = source.replace("view_depth=1.0", "shadow_plane_ws=shader.vec3(1.0, 0.0, 0.0), view_depth=1.0")
    explicit = parse_shader(with_plane, str(tmp_path / "deferred.frag.py"), "explicit_receiver_plane")
    assert {target["target"] for target in explicit.compile()["targets"]} == {"spirv", "wgsl"}
    for target in definition.compile()["targets"]:
        fragment = next(entry for entry in target["entries"] if entry["name"] == "fragment_main")
        assert {(1, 1), (1, 2), (1, 3)} <= {tuple(binding) for binding in fragment["bindings"]}
    with pytest.raises(SyntaxError, match="requires uint"):
        parse_shader(source.replace("layer_mask=shader.uint(4294967295)", "layer_mask=1.0"),
                     str(tmp_path / "deferred.frag.py"), "invalid_context")
    (tmp_path / "lighting.shaderlib.py").write_text('''import infernux.shader as shader
def shade(value: float) -> float:
    return value * 2.0
def ShadingContext(value: float) -> float:
    return value + 1.0
''', encoding="utf-8")
    plain = '''import infernux.shader as shader
from . import lighting
from .lighting import ShadingContext
class Plain(shader.fullscreen):
    def main(self, uv: shader.vec2) -> shader.vec4:
        return shader.vec4(lighting.shade(ShadingContext(uv.x)), 0.0, 0.0, 1.0)
'''
    definition = parse_shader(plain, str(tmp_path / "plain.frag.py"), "ordinary_library_names")
    assert "inx_evaluate_material" not in definition.generated_source
    assert len(definition.compile()["targets"]) == 2


def test_camera_context_annotations_and_library_calls_use_the_same_module(tmp_path):
    (tmp_path / "camera.shaderlib.py").write_text('''import infernux.shader as gpu
def depth(context: gpu.CameraContext) -> float:
    return context.projection_params.x
''', encoding="utf-8")
    source = '''import infernux.shader as shader
from .camera import depth
class Camera(shader.fullscreen):
    def main(self, uv: shader.vec2) -> shader.vec4:
        return shader.vec4(depth(shader.camera()), 0.0, 0.0, 1.0)
'''
    definition = parse_shader(source, str(tmp_path / "camera.frag.py"), "camera_library")
    for target in definition.compile()["targets"]:
        assert len([resource for resource in target["resources"] if resource["name"] == "inx_view"]) == 1
    with pytest.raises(SyntaxError, match="Unknown shader stage input: unknown_matrix"):
        parse_shader(source.replace("depth(shader.camera())", "shader.camera().unknown_matrix[0][0]"),
                     str(tmp_path / "camera.frag.py"), "unknown_camera")


def test_static_shader_library_dependencies_and_typed_helpers(tmp_path):
    (tmp_path / "curves.shaderlib.py").write_text('''import infernux.shader as shader

def pulse(value: shader.f32) -> shader.f32:
    return shader.smoothstep(0.0, 1.0, value)
''', encoding="utf-8")
    palette = tmp_path / "palette.shaderlib.py"
    palette.write_text('''import infernux.shader as shader
from .curves import pulse

def tint(rgb: shader.vec3, value: shader.f32) -> shader.vec3:
    return rgb * pulse(value)
''', encoding="utf-8")
    source = '''import infernux.shader as shader
from . import palette as pal

class Painted(shader.fullscreen):
    strength = shader.parameter.float(default=0.5)

    def paint(self, uv: shader.vec2) -> shader.vec3:
        return pal.tint(shader.vec3(uv, 1.0), self.strength)

    def main(self, uv: shader.vec2) -> shader.vec4:
        return shader.vec4(self.paint(uv), 1.0)
'''
    path = str(tmp_path / "painted.frag.py")
    definition = parse_shader(source, path, "painted")
    assert [item[1] for item in definition.libraries if item[1].endswith(".shaderlib.py")] == [str(tmp_path / "curves.shaderlib.py"), str(palette)]
    previous = definition.compile()
    for target in previous["targets"]:
        assert len(target["entries"]) == 2
    palette.write_text(palette.read_text(encoding="utf-8").replace("rgb * pulse(value)", "rgb * pulse(value) * 0.5"), encoding="utf-8")
    edited = parse_shader(source, path, "painted").compile()
    assert edited["targets"][0]["entries"][1]["code"] != previous["targets"][0]["entries"][1]["code"]

    # A dependent library reports its original statement, rather than columns
    # from the generated Slang expression.
    palette.write_text(palette.read_text(encoding="utf-8").replace("return rgb", "return rgb.w"), encoding="utf-8")
    with pytest.raises(RuntimeError) as library_failure:
        parse_shader(source, path, "painted").compile()
    error = next(item for item in library_failure.value.diagnostics if item["severity"] == "error")
    assert (error["path"], error["line"], error["column"]) == (str(palette), 5, 5)

    # A source cycle is diagnosed at the import, before any host code can run.
    (tmp_path / "curves.shaderlib.py").write_text('''import infernux.shader as shader
from .palette import tint
''', encoding="utf-8")
    with pytest.raises(SyntaxError, match="import cycle") as failure:
        parse_shader(source, path, "painted")
    assert failure.value.filename == str(tmp_path / "curves.shaderlib.py")
    assert failure.value.lineno == 2


def test_typed_image_port_passes_through_a_library_without_binding_numbers(tmp_path):
    (tmp_path / "sampling.shaderlib.py").write_text('''import infernux.shader as shader

def read_color(image: shader.Color2D, uv: shader.vec2) -> shader.vec4:
    return shader.sample_level(image, uv, 0.0)
''', encoding="utf-8")
    source = '''import infernux.shader as shader
from .sampling import read_color
from infernux.shader.lib.color import luminance

class Grayscale(shader.fullscreen):
    image = shader.input("scene", shader.Color2D, domain="scene_linear_hdr")
    offset: shader.vec2 = shader.parameter.vec2(default=(0.0, 0.0))
    strength = shader.parameter.float(default=0.75, range=(0.0, 1.0))

    def main(self, uv: shader.vec2) -> shader.vec4:
        color = read_color(self.image, uv + self.offset)
        value = luminance(color.rgb)
        return shader.vec4(shader.lerp(color.rgb, shader.vec3(value), self.strength), color.a)
'''
    definition = parse_shader(source, str(tmp_path / "grayscale.frag.py"), "grayscale")
    assert definition.inputs[0].semantic == "scene"
    assert definition.inputs[0].domain == "scene_linear_hdr"
    assert definition.parameters[0].kind == "vec2"
    for target in definition.compile()["targets"]:
        vertex, fragment = target["entries"]
        assert not vertex["bindings"]
        bindings = {tuple(binding) for binding in fragment["bindings"]}
        assert len(bindings) == 3  # image, sampler, parameter block
        image, sampler, parameters = (r for r in target["resources"] if (r["set"], r["binding"]) in bindings)
        assert image["name"] == sampler["name"] == "image"
        assert image["binding"] != sampler["binding"]
        offset, strength = parameters["value"]["fields"]
        assert (offset["name"], offset["columns"], offset["offset"]) == ("offset", 2, 0)
        assert (strength["name"], strength["offset"]) == ("strength", 8)


@pytest.mark.parametrize("element", ["float", "vec2", "vec3", "vec4", "int", "ivec2", "ivec3", "ivec4",
                                     "uint", "uvec2", "uvec3", "uvec4"])
def test_typed_buffer_views_compile_without_padding_or_author_binding_slots(tmp_path, element):
    (tmp_path / "read.shaderlib.py").write_text(f'''import infernux.shader as shader

def first(values: shader.Buffer[shader.{element}]) -> shader.{element}:
    return values[0]
''', encoding="utf-8")
    source = f'''import infernux.shader as shader
from .read import first

class BufferView(shader.fullscreen):
    values = shader.input("Values", shader.Buffer[shader.{element}])

    def main(self, uv: shader.vec2) -> shader.vec4:
        value = first(self.values)
        size = len(self.values)
        return shader.vec4(float(value{'.x' if element.endswith(('2', '3', '4')) else ''}),
                            float(size), 0.0, 1.0)
'''
    definition = parse_shader(source, str(tmp_path / "buffer.frag.py"), "buffer_view")
    port, = definition.inputs
    assert port.kind == "Buffer" and not definition.parameters
    assert port.element in definition.generated_source
    for target in definition.compile()["targets"]:
        resources = {resource["name"]: resource for resource in target["resources"]}
        assert resources["values"]["read_only"]
        fields = resources["inx_parameters"]["value"]["fields"]
        assert [(field["name"], field["offset"]) for field in fields] == [
            ("_inx_buffer_offset_values", 0), ("_inx_buffer_count_values", 4),
        ]


def test_volume_ports_keep_three_dimensional_sampling_loads_and_dimensions():
    source = '''import infernux.shader as shader
class Volume(shader.fullscreen):
    image = shader.input("volume", shader.Color3D)
    def main(self, uv: shader.vec2) -> shader.vec4:
        size = shader.dimensions(self.image, 0)
        color = shader.sample_level(self.image, shader.vec3(uv, 0.25), 0.0)
        return color + shader.load(self.image, shader.ivec3(0), 0) / float(size.z)
'''
    definition = parse_shader(source, "volume.frag.py", "volume")
    assert "uint3 inx_value_size;" in definition.generated_source
    for target in definition.compile()["targets"]:
        image = next(item for item in target["resources"] if item["name"] == "image" and item["type"] == 2)
        assert image["dimension"] == 4  # Shared RHI Texture3D view dimension.
        assert not image["multisampled"]
        assert all(not entry["sample_rate_shading"] for entry in target["entries"])


@pytest.mark.parametrize("kind", ["Color2DMS", "Depth2DMS", "UInt2DMS"])
def test_multisample_ports_keep_individual_samples_and_reflect_sample_rate_inputs(kind):
    component = "value" if kind == "Depth2DMS" else "value.x"
    source = f'''import infernux.shader as shader
class Samples(shader.fullscreen):
    image = shader.input("samples", shader.{kind})
    def main(self, ctx: shader.multisample_input) -> shader.vec4:
        value = shader.load(self.image, shader.ivec2(ctx.position.xy), ctx.sample_index)
        size = shader.dimensions(self.image)
        return shader.vec4(float({component}), float(size.x), float(shader.sample_count(self.image)), 1.0)
'''
    for target in parse_shader(source, "samples.frag.py", "samples").compile()["targets"]:
        image, = target["resources"]
        assert image["multisampled"] and image["name"] == "image"
        assert image["sample_type"] == (3 if kind == "UInt2DMS" else 1)
        assert next(entry for entry in target["entries"] if entry["name"] == "fragment_main")["sample_rate_shading"]
    with pytest.raises(SyntaxError, match="pixel coordinates"):
        parse_shader(source.replace("shader.load(self.image, shader.ivec2(ctx.position.xy), ctx.sample_index)",
                                    "shader.sample(self.image, ctx.uv)"), "invalid_sample.frag.py", "invalid_sample")


def test_buffer_inputs_reject_writes_and_non_storage_element_types_at_the_author_line():
    source = '''import infernux.shader as shader
class BufferView(shader.fullscreen):
    values = shader.input("Values", shader.Buffer[shader.vec3])
    def main(self, uv: shader.vec2) -> shader.vec4:
        self.values[0] = shader.vec3(1.0)
        return shader.vec4(1.0)
'''
    with pytest.raises(SyntaxError, match="read-only") as failure:
        parse_shader(source, "只读缓冲.frag.py", "buffer_write")
    assert (failure.value.filename, failure.value.lineno) == ("只读缓冲.frag.py", 5)
    with pytest.raises(SyntaxError, match="32-bit"):
        parse_shader(source.replace("shader.vec3]", "shader.mat3]"), "错误元素.frag.py", "buffer_matrix")


def test_builtin_lit_sliders_do_not_change_gpu_program_source():
    from pathlib import Path
    import re

    path = Path(__file__).resolve().parents[2] / "python/infernux/resources/shaders/lit.frag.py"
    source = path.read_text(encoding="utf-8")
    definition = parse_shader(source, str(path), "builtin_lit")
    fields = {field.name: field for field in definition.parameters}
    assert fields["smoothness"].range == (0.0, 1.0) and fields["smoothness"].default == 0.5
    assert fields["metallic"].range == (0.0, 1.0)
    assert fields["normal_scale"].range == (0.0, 2.0)
    assert fields["base_color_uv_set"].range == (0, 1)
    without_ranges = re.sub(r"(?:, )?range=\([^)]*\)", "", source)
    assert definition.generated_source == parse_shader(without_ranges, str(path), "builtin_lit").generated_source


def test_created_fragment_template_declares_its_material_inputs_and_sliders(tmp_path):
    from infernux.engine.ui.project_file_ops import FRAGMENT_SHADER_TEMPLATE

    source = FRAGMENT_SHADER_TEMPLATE.format(shader_id="Paint", file_stem="paint")
    definition = parse_shader(source, str(tmp_path / "paint.frag.py"), "created_paint")
    fields = {field.name: field for field in definition.parameters}
    assert fields["smoothness"].range == (0.0, 1.0)
    assert fields["metallic"].range == (0.0, 1.0)
    assert fields["albedo_map"].kind == "texture_2d"
    assert fields["albedo_map_st"].default == (1.0, 1.0, 0.0, 0.0)
    for target in definition.compile()["targets"]:
        entries = {entry["name"] for entry in target["entries"]}
        assert {"vertex_main", "fragment_main", "fragment_gbuffer", "fragment_depth"} <= entries


def test_inspector_directives_on_frag_and_vert_keep_gpu_program_invariant(tmp_path):
    from infernux._compiler.shader import _lower_source

    frag_source = '''import infernux.shader as shader


class StyledSurface(shader.surface):
    shader_id = "tests/styled_surface"
    albedo_map = shader.material.texture_2d(label="Base Map", inline="base_color", section="Surface Inputs")
    base_color = shader.material.color(label="Base Color")
    normal_map = shader.material.texture_2d(default="normal", label="Normal Map", inline="normal_scale")
    normal_scale = shader.material.float(default=1.0, range=(0.0, 2.0), slider=False, visible_if="normal_map")
    mode = shader.material.int(default=0, label="Mode", choices=("Fast", "Quality"), indent=1)
    tint_st = shader.material.vec4(default=(1.0, 1.0, 0.0, 0.0), st=True)
    hidden_bias = shader.material.float(default=0.25, hidden=True)

    def surface(self, ctx: shader.SurfaceContext) -> shader.SurfaceData:
        uv = ctx.uv0 * self.tint_st.xy + self.tint_st.zw
        base = shader._surface_sample(self.albedo_map, uv)
        return shader.SurfaceData(albedo=base.rgb * self.base_color.rgb, smoothness=0.5, alpha=base.a * self.base_color.a)
'''
    plain_frag = '''import infernux.shader as shader


class StyledSurface(shader.surface):
    shader_id = "tests/styled_surface"
    albedo_map = shader.material.texture_2d(label="Base Map")
    base_color = shader.material.color(label="Base Color")
    normal_map = shader.material.texture_2d(default="normal", label="Normal Map")
    normal_scale = shader.material.float(default=1.0, range=(0.0, 2.0))
    mode = shader.material.int(default=0, label="Mode")
    tint_st = shader.material.vec4(default=(1.0, 1.0, 0.0, 0.0))
    hidden_bias = shader.material.float(default=0.25)

    def surface(self, ctx: shader.SurfaceContext) -> shader.SurfaceData:
        uv = ctx.uv0 * self.tint_st.xy + self.tint_st.zw
        base = shader._surface_sample(self.albedo_map, uv)
        return shader.SurfaceData(albedo=base.rgb * self.base_color.rgb, smoothness=0.5, alpha=base.a * self.base_color.a)
'''
    assert parse_shader(frag_source, str(tmp_path / "styled.frag.py"), "styled").generated_source == (
        parse_shader(plain_frag, str(tmp_path / "styled.frag.py"), "styled").generated_source
    )

    vert_source = '''import infernux.shader as shader


class StyledVertex(shader.vert):
    shader_id = "tests/styled_vert"
    height_map = shader.material.texture_2d(label="Height Map", inline="amplitude", section="Vertex Wave")
    amplitude = shader.material.float(default=0.2, range=(0.0, 2.0), slider=False)
    wave_mode = shader.material.int(default=0, choices=("Sine", "Gerstner"), tooltip="Wave profile")

    def deform(self, vertex: shader.VertexData, ctx: shader.VertexContext) -> shader.VertexData:
        vertex.position_os.y += self.amplitude
        return vertex
'''
    vert_code, _, vert_schema_json, _ = _lower_source(
        vert_source, str(tmp_path / "styled.vert.py"), "styled_vert", None, False, None, (),
    )
    assert "float amplitude;" in vert_code
    import json
    vert_schema = json.loads(vert_schema_json)
    vfields = {item["name"]: item for item in vert_schema["parameters"]}
    assert vfields["height_map"]["inline"] == "amplitude"
    assert vfields["height_map"]["section"] == "Vertex Wave"
    assert vfields["amplitude"]["slider"] is False
    assert vfields["wave_mode"]["choices"] == ["Sine", "Gerstner"]

    bad_inline = frag_source.replace('inline="base_color"', 'inline="missing_param"')
    with pytest.raises(SyntaxError, match="inline target"):
        parse_shader(bad_inline, str(tmp_path / "bad_inline.frag.py"), "bad_inline")

    bad_choices = frag_source.replace(
        'choices=("Fast", "Quality")', 'choices=()'
    )
    with pytest.raises(SyntaxError, match="choices"):
        parse_shader(bad_choices, str(tmp_path / "bad_choices.frag.py"), "bad_choices")
