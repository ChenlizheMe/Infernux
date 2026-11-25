"""Compile builtin Python shader stages and their real target resource contracts."""
from pathlib import Path
import json

import pytest

from infernux.lib import _Infernux as native
from infernux._compiler.shader import _prepare_source


SHADERS = Path(__file__).parents[2] / 'python/infernux/resources/shaders'
STAGES = sorted((*SHADERS.glob('*.frag.py'), *SHADERS.glob('*.vert.py')))


def test_mesh_material_buffer_compiles_on_both_targets(tmp_path):
    path = str(tmp_path / "buffer_color.frag.py")
    text = '''import infernux.shader as shader
class BufferColor(shader.frag):
    colors = shader.material.buffer(shader.vec3)

    def main(self, ctx: shader.mesh_input) -> shader.vec4:
        return shader.vec4(self.colors[len(self.colors) - 1], 1.0)
'''
    source, libraries, schema, ranges = _prepare_source(text, path, "buffer_color", None)
    field = next(entry for entry in json.loads(schema)["parameters"] if entry["name"] == "colors")
    assert (field["kind"], field["default"]) == ("buffer", "float3")
    compiled = native._compile_shader_program(source, path, "buffer_color", libraries, ("spirv", "wgsl"),
                                              source_ranges=ranges)
    for target in compiled["targets"]:
        fragment = next(entry for entry in target["entries"] if entry["name"] == "fragment_main")
        assert (0, 1) in map(tuple, fragment["bindings"])
        resource = next(entry for entry in target["resources"] if entry["set"] == 0 and entry["binding"] == 1)
        assert resource["read_only"] is True


@pytest.mark.parametrize('path', STAGES, ids=lambda path:path.name)
def test_builtin_authored_stage_compiles(path):
    text = path.read_text(encoding='utf-8')
    vertex = None
    source_path = str(path)
    if path.name.endswith('.vert.py'):
        vertex = (str(path), text)
        text = '''import infernux.shader as shader
class VertexProbe(shader.frag):
    def main(self, ctx: shader.mesh_input) -> shader.vec4:
        return shader.vec4(ctx.uv0, 0.0, 1.0)
'''
        source_path = str(SHADERS / 'vertex_probe.frag.py')
    source, libraries, schema, ranges = _prepare_source(text, source_path, 'builtin_stage', None, vertex_source=vertex)
    if path.name == "particle_six_way_smoke.frag.py":
        authored = json.loads(schema)
        fields = {field["name"]: field for field in authored["parameters"]}
        assert authored["domain"] == "particle"
        assert authored["vertex_source"] is None
        assert authored["info"]["shader_id"] == "infernux/particle/six_way_smoke"
        assert fields["positive_axes_map"]["default"] == "white"
        assert fields["negative_axes_map"]["default"] == "black"
        assert fields["ambient_intensity"]["default"] == 0.0
        assert authored["info"]["render_queue"] == 3000
        assert authored["info"]["cull_mode"] == "none"
        assert authored["info"]["depth_write"] is False
        assert authored["info"]["blend"] == "premultiply"
        # Exercise the native metadata consumer with the real author defaults.
        material = native.InxMaterial("SixWaySmokeDefaults")
        info = authored["info"]
        material.apply_shader_render_meta(
            info["cull_mode"], str(info["depth_write"]).lower(),
            info["depth_test"], info["blend"], info["render_queue"],
        )
        state = material.get_render_state()
        assert state.render_queue == 3000 and state.cull_mode == 0
        assert state.depth_test_enable and not state.depth_write_enable
        assert state.blend_enable
        assert state.src_color_blend_factor == 1
        assert state.dst_color_blend_factor == 7
    compiled = native._compile_shader_program(source, str(path), 'builtin_stage', libraries, ('spirv', 'wgsl'),
                                              source_ranges=ranges)
    assert {target['target'] for target in compiled['targets']} == {'spirv', 'wgsl'}
    for target in compiled['targets']:
        assert target['entries']
        for entry in target['entries']:
            assert entry['code']
            if target['target'] == 'spirv':
                assert entry['code'][:4] == b'\x03\x02\x23\x07'
                assert len(entry['code']) >= 20 and len(entry['code']) % 4 == 0
        if json.loads(schema)['domain'] != 'particle':
            continue
        entries = {entry['name']: entry for entry in target['entries']}
        for suffix in ('main', 'soft_depth', 'soft_color', 'depth', 'picking', 'motion'):
            bindings = {tuple(binding) for binding in entries['fragment_' + suffix]['bindings']}
            assert bindings.isdisjoint({(1, 1), (1, 2), (1, 3)}), (path.name, target['target'], suffix, bindings)
        if path.name in {'particle_lit.frag.py', 'particle_six_way_smoke.frag.py'}:
            for suffix in ('', '_soft_depth', '_soft_color'):
                bindings = {tuple(binding) for binding in entries['fragment_forward_plus' + suffix]['bindings']}
                assert {(1, 1), (1, 2), (1, 3)} <= bindings, (path.name, target['target'], suffix, bindings)
