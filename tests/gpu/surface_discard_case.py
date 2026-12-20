"""Authored coverage through real linked Forward, Depth and Shadow programs."""
from pathlib import Path
import struct
import zlib

import numpy as np

from infernux.core.assets import AssetManager
from infernux.core.material import Material
from infernux.lib import CameraClearFlags, LightShadows, SceneManager, Vector3
from infernux.rendergraph import Format
from infernux.renderstack import RenderPipeline, DefaultForwardPipeline, DefaultForwardPlusPipeline, DefaultDeferredPipeline
from tests.gpu.surface_discard_diagnostics import coverage_metrics


STEPS = ('baseline', 'solid', 'masked_off', 'masked_on', 'reference', 'negative_off', 'clipped', 'restored')
DEPTH_MONITOR = '''import infernux.shader as shader

class CoverageMonitor(shader.fullscreen):
    shader_id = "tests/coverage/monitor"
    hidden = True
    color = shader.input("coverageColor", shader.Color2D)
    depth = shader.input("coverageDepth", shader.Depth2D)

    def main(self, ctx: shader.fragment_input) -> shader.vec4:
        pixel = shader.ivec2(ctx.position.xy)
        forward_hit = 1.0 if shader.load(self.color, pixel, 0).r > 0.9 else 0.0
        depth_hit = 1.0 if shader.load(self.depth, pixel, 0) > 0.0 else 0.0
        return shader.vec4(forward_hit, depth_hit, shader.abs(forward_hit - depth_hit), 1.0)
'''


def quad(left=-.5):
    u = left + .5
    return (f'v {left} -0.5 0\nv 0.5 -0.5 0\nv 0.5 0.5 0\nv {left} 0.5 0\n'
            f'vt {u} 0\nvt 1 0\nvt 1 1\nvt {u} 1\nvn 0 0 -1\n'
            'f 1/1/1 3/3/1 2/2/1\nf 1/1/1 4/4/1 3/3/1\n')


def mask_png():
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 128, 1, 8, 6, 0, 0, 0)) +
            chunk(b'IDAT', zlib.compress(b'\0' + b'\0\0\0\xff' * 64 + b'\xff\xff\xff\xff' * 64)) + chunk(b'IEND', b''))


class DepthCoveragePipeline(RenderPipeline):
    name = 'Surface Discard Coverage'

    def define_topology(self, graph):
        graph.set_msaa_samples(1)
        color = graph.create_texture('color', camera_target=True)
        forward = graph.create_texture('forward', format=Format.RGBA16_SFLOAT, samples=1)
        forward_depth = graph.create_texture('forward_depth', format=Format.D32_SFLOAT, samples=1)
        depth = graph.create_texture('depth', format=Format.D32_SFLOAT, camera_target=True)
        graph.add_pass('Forward coverage').write_color(forward).write_depth(forward_depth).set_clear(
            color=(0,0,0,0), depth=0.0).draw_renderers(material_pass='forward')
        graph.add_pass('Depth coverage').write_depth(depth).set_clear(depth=0.0).draw_renderers(material_pass='depth')
        graph.add_pass('Compare coverage').write_color(color).set_texture('color', forward).set_texture(
            'depth', depth).fullscreen_quad('tests/coverage/monitor')
        graph.screen_ui_section(resources={'color'})
        graph.set_output(color)


class SurfaceDiscardCase:
    def __init__(self, native, scene, directory, kind='direct', pipeline='forward', samples=1):
        self.native, self.scene = native, scene
        self.database = native.get_asset_database()
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.assets, self.objects, self.images = [], [], {}
        self.kind, self.depth = kind, pipeline == 'depth'
        self.samples = samples
        manager = SceneManager.instance()
        self.previous_roots = [(obj, obj.active_self)
                               for index in range(manager.scene_count)
                               for obj in manager.get_scene_at(index).get_root_objects()]
        for obj, _ in self.previous_roots:
            obj.active = False

        def asset(name, source):
            path = self.directory / name
            if isinstance(source, bytes):
                path.write_bytes(source)
            else:
                path.write_text(source, encoding='utf-8')
            result = AssetManager.import_asset(str(path), database=self.database)
            assert result.succeeded, result.error
            self.assets.append(path)
            return result.guid

        self.full_mesh = asset('Full.obj', quad())
        self.half_mesh = asset('Half.obj', quad(0.))
        mask = asset('Mask.png', mask_png())
        # Stay inside the mask at partially covered MSAA pixels so repeat wrapping
        # cannot introduce a second edge along the outside of the quad.
        operation = {
            'direct': 'shader.clip(ctx.uv0.x - self.cutoff)',
            'helper': 'shader.clip(self.coverage(ctx.uv0.x))',
            'texture': 'shader.clip(shader.sample(self.mask_texture, ctx.uv0 * 0.5 + 0.25).r - self.cutoff)',
        }[kind]
        asset('Caster.frag.py', f'''import infernux.shader as shader

class Caster(shader.surface):
    shader_id = "tests/coverage/caster"
    shading_model = shader.ref("infernux/shading/unlit")
    cull_mode = "none"
    cast_shadows = True
    cutoff = shader.material.float(default=0.0)
    alpha_value = shader.material.float(default=1.0)
    mask_texture = shader.material.texture_2d()

    def coverage(self, value: float) -> float:
        return value - self.cutoff

    def surface(self, ctx: shader.SurfaceContext) -> shader.SurfaceData:
        {operation}
        return shader.SurfaceData(albedo=shader.vec3(1.0, 0.0, 1.0), alpha=self.alpha_value)
''')
        asset('Receiver.frag.py', '''import infernux.shader as shader

class Receiver(shader.surface):
    shader_id = "tests/coverage/receiver"
    shading_model = shader.ref("infernux/shading/pbr")
    cull_mode = "none"

    def surface(self, ctx: shader.SurfaceContext) -> shader.SurfaceData:
        return shader.SurfaceData(albedo=shader.vec3(0.5), smoothness=0.0)
''')
        asset('Monitor.frag.py', DEPTH_MONITOR)

        def obj(name, position=(0,0,0), scale=(1,1,1)):
            value = scene.create_game_object(name)
            value.layer = 18
            value.transform.position = Vector3(*position)
            value.transform.local_scale = Vector3(*scale)
            self.objects.append(value)
            return value

        self.camera = obj('Surface Discard Camera', (0,0,-6)).add_component('Camera')
        self.camera.culling_mask = 1 << 18
        self.camera.clear_flags = CameraClearFlags.SolidColor
        sun = obj('Surface Discard Sun')
        sun.transform.euler_angles = Vector3(0,45,0)
        light = sun.add_component('Light')
        light.shadows, light.intensity = LightShadows.Hard, 1.
        receiver = obj('Surface Discard Receiver', scale=(6,4,1)).add_component('MeshRenderer')
        receiver.set_mesh_asset_guid(self.full_mesh)
        self.receiver_material = Material.create_lit()
        self.receiver_material.frag_shader_name = 'tests/coverage/receiver'
        receiver.set_material(0, self.receiver_material.native)
        receiver.enabled = not self.depth
        self.caster = obj('Surface Discard Caster', (-.5,0,-1.5)).add_component('MeshRenderer')
        self.caster.set_mesh_asset_guid(self.full_mesh)
        self.material = Material.create_unlit()
        self.material.frag_shader_name = 'tests/coverage/caster'
        if kind == 'texture':
            self.material.set_texture('mask_texture', mask)
        self.caster.set_material(0, self.material.native)
        self.pipeline = {'forward':DefaultForwardPipeline, 'forward_plus':DefaultForwardPlusPipeline,
                         'deferred':DefaultDeferredPipeline, 'depth':DepthCoveragePipeline}[pipeline]()
        if not self.depth:
            self.pipeline.msaa_samples = samples
            self.pipeline.shadow_resolution = 1024
            self.pipeline.temporal_aa = False
        self.change('baseline')

    def change(self, step):
        assert step in STEPS
        self.caster.enabled = step != 'baseline'
        self.caster.set_mesh_asset_guid(self.half_mesh if step == 'reference' else self.full_mesh)
        self.material.set_float('cutoff', 0. if step in ('solid', 'reference') else .5)
        self.material.set_float('alpha_value', -.2 if step in ('negative_off', 'clipped') else 1.)
        self.material.alpha_clip_threshold = .5
        self.material.alpha_clip_enabled = step in ('masked_on', 'clipped')
        self.step = step

    def observe(self, pixels):
        pixels = pixels.copy().astype(np.float32)
        self.images[self.step] = pixels
        if self.depth:
            np.testing.assert_array_equal(pixels[...,0] > .5, pixels[...,1] > .5)
            assert not np.any(pixels[...,2] > .01), self.step
        if self.step != 'restored':
            return dict(step=self.step)
        images = self.images
        metrics = coverage_metrics(images, depth=self.depth)
        visible = images['masked_on'][...,0] > .95
        if not self.depth:
            visible &= (images['masked_on'][...,1] < .5) & (images['masked_on'][...,2] > .95)
        assert visible.sum() > 100, f'Masked caster not visible: {metrics}'
        solid_visible = images['solid'][...,0] > .95
        if not self.depth:
            solid_visible &= (images['solid'][...,1] < .5) & (images['solid'][...,2] > .95)
        assert solid_visible.sum() > visible.sum() * 1.7, f'Mask does not cut the caster: {metrics}'
        if not self.depth:
            shadow = (images['baseline'][...,0] - images['masked_on'][...,0] > .08) & ~visible
            assert shadow.sum() > 50, f'Separated receiver shadow is missing: {metrics}'
        else:
            shadow = visible
        for name in ('masked_off', 'negative_off', 'restored'):
            np.testing.assert_allclose(images[name][...,:3], images['masked_on'][...,:3], atol=.005, err_msg=name)
        reference_pixels = np.ones(visible.shape, dtype=bool)
        if self.samples > 1:
            # Geometry edges have per-sample MSAA coverage; fragment discard
            # applies to the pixel's covered samples. Compare their interiors
            # and the entire separated shadow, excluding just the caster's
            # one-pixel silhouette where these coverage rules differ.
            reference_visible = (images['reference'][...,0] > .95) & (images['reference'][...,1] < .5)
            coverage = visible | reference_visible
            neighbors = [np.roll(coverage, (y, x), axis=(0, 1))
                         for y in (-1, 0, 1) for x in (-1, 0, 1)]
            boundary = np.logical_or.reduce(neighbors) != np.logical_and.reduce(neighbors)
            reference_pixels &= ~boundary
        np.testing.assert_allclose(images['reference'][reference_pixels,:3], images['masked_on'][reference_pixels,:3],
                                   atol=.005, err_msg='CPU geometry reference')
        np.testing.assert_allclose(images['clipped'][...,:3], images['baseline'][...,:3], atol=.005, err_msg='Unified alpha clip')
        return dict(step=self.step, visible=int(visible.sum()), solid=int(solid_visible.sum()), shadow=int(shadow.sum()))

    def close(self):
        for obj in self.objects:
            self.scene.destroy_game_object(obj)
        self.pipeline.dispose()
        for path in self.assets:
            assert self.database.delete_asset(str(path))
        for obj, active in self.previous_roots:
            obj.active = active
