"""Authored fragment depth, copied depth, blending and subsequent depth tests."""
import argparse
import tempfile
from pathlib import Path
from time import monotonic

import numpy as np
from infernux import Engine
from infernux.core.assets import AssetManager
from infernux.lib import ConsolePanel, SceneManager, Vector3
from infernux.renderstack import RenderPipeline
from infernux.rendergraph import DepthCompare, Format

class DepthAudit(RenderPipeline):
    name = 'Tutorial Fullscreen Depth Audit'
    def define_topology(self,graph):
        samples = graph.set_msaa_samples(self.samples)
        color = graph.create_texture('color',camera_target=True)
        scene_color = graph.create_texture('scene_color',format=Format.RGBA16_SFLOAT,samples=samples)
        scene_depth = graph.create_texture('depth',format=Format.D32_SFLOAT, camera_target=True)
        previous_depth = graph.create_texture('previous_depth',format=Format.D32_SFLOAT,samples=samples)
        resolved = graph.create_texture('resolved',format=Format.RGBA16_SFLOAT,samples=1) if samples>1 else scene_color
        with graph.add_pass('Initialize') as p:
            p.write_color(scene_color).write_depth(scene_depth)
            p.set_clear(color=(0,0,0,0),depth=0.0)
            p.fullscreen_quad('tests/depth/initialize',depth_test=DepthCompare.ALWAYS,depth_write=True)
        graph.add_copy_pass('PreserveSceneDepth').copy_texture(scene_depth,previous_depth)
        with graph.add_pass('DepthAwareOverlay') as p:
            p.write_color(scene_color).write_depth(scene_depth)
            p.set_texture('scene_depth',previous_depth)
            if self.clear:
                p.set_clear(color=(1,0,0,0))
            overlay = 'tests/depth/overlay'
            if samples > 1:
                p.set_texture('scene_depth_ms', previous_depth)
                overlay = 'tests/depth/overlay_ms'
            p.fullscreen_quad(overlay,depth_test=DepthCompare.ALWAYS,
                              depth_write=self.write,alpha_blend=self.blend)
        with graph.add_pass('DepthProbe') as p:
            p.write_color(scene_color).write_depth(scene_depth)
            if samples>1:
                p.write_resolve(resolved)
            p.set_param('clip_edge',0.5 if self.clip else -1.0)
            p.fullscreen_quad('tests/depth/probe',depth_test=DepthCompare.LESS_EQUAL)
        with graph.add_pass('Commit') as p:
            p.write_color(color).read(scene_depth)
            p.set_texture('source_tex',resolved)
            p.fullscreen_quad('infernux/internal/fullscreen_blit')
        graph.screen_ui_section(resources={'color'})
        graph.set_output(color)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples',type=int,choices=(1,2,4,8),default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='infernux-depth-audit-') as root:
        project = Path(root)
        for directory in ('Assets','Packages','ProjectSettings'):
            (project/directory).mkdir()
        sources = {
            'Initialize':'''import infernux.shader as shader
class Initialize(shader.fullscreen):
    shader_id = "tests/depth/initialize"
    hidden = True
    def main(self, uv: shader.vec2) -> shader.FragmentOutput:
        return shader.FragmentOutput(color=shader.vec4(0.0, 0.0, 1.0, 1.0), depth=0.2)
''',
            'Overlay':'''import infernux.shader as shader
class Overlay(shader.fullscreen):
    shader_id = "tests/depth/overlay"
    hidden = True
    scene_depth = shader.input("previous_depth", shader.Depth2D)
    def main(self, uv: shader.vec2) -> shader.FragmentOutput:
        depth = shader.sample_level(self.scene_depth, uv, 0.0)
        color = shader.vec4(0.0, 1.0, 0.0, 0.5) if shader.abs(depth - 0.2) < 0.001 else shader.vec4(1.0, 0.0, 1.0, 1.0)
        return shader.FragmentOutput(color=color, depth=0.6)
''',
            'OverlayMS':'''import infernux.shader as shader
class OverlayMS(shader.fullscreen):
    shader_id = "tests/depth/overlay_ms"
    hidden = True
    scene_depth = shader.input("previous_depth", shader.Depth2D)
    scene_depth_ms = shader.input("previous_depth", shader.Depth2DMS)
    def main(self, fragment: shader.fragment_input) -> shader.FragmentOutput:
        depth = shader.sample_level(self.scene_depth, fragment.uv, 0.0)
        samples = shader.sample_count(self.scene_depth_ms)
        last = shader.load(self.scene_depth_ms, shader.ivec2(fragment.position.xy), samples - 1)
        copied = samples > 1 and shader.abs(depth - 0.2) < 0.001 and shader.abs(last - 0.2) < 0.001
        color = shader.vec4(0.0, 1.0, 0.0, 0.5) if copied else shader.vec4(1.0, 0.0, 1.0, 1.0)
        return shader.FragmentOutput(color=color, depth=0.6)
''',
            'Probe':'''import infernux.shader as shader
class Probe(shader.fullscreen):
    shader_id = "tests/depth/probe"
    hidden = True
    clip_edge = shader.parameter.float(default=-1.0)
    def main(self, uv: shader.vec2) -> shader.FragmentOutput:
        shader.clip(uv.x - self.clip_edge)
        return shader.FragmentOutput(color=shader.vec4(1.0, 0.0, 0.0, 1.0), depth=0.4)
''',
        }
        for name,content in sources.items():
            (project/f'Assets/{name}.frag.py').write_text(content,encoding='ascii')
        frontend = Engine()
        engine = frontend.get_native_engine()
        console = ConsolePanel()
        pipeline = DepthAudit()
        pipeline.samples=args.samples
        pipeline.write,pipeline.blend,pipeline.clear = True,True,False
        pipeline.clip = False
        completed,failures = False,[]
        try:
            frontend.init_renderer(64,48,str(project))
            frontend.resize_game_render_target(64,48)
            engine.set_scene_view_visible(False)
            engine.set_editor_fps_cap(240)
            engine.set_editor_idle_fps(0)
            scene = SceneManager.instance().get_active_scene()
            for obj in scene.get_root_objects():
                scene.destroy_game_object(obj)
            camera = scene.create_game_object('Depth Camera')
            camera.transform.position = Vector3(0,0,-5)
            scene.main_camera = camera.add_component('Camera')
            for name in sources:
                imported = AssetManager.import_asset(str(project/f'Assets/{name}.frag.py'),database=frontend.get_asset_database())
                assert imported,imported.error
            frontend.set_render_pipeline(pipeline)
            engine.set_game_camera_enabled(True)
            phases=('depth_written','depth_not_written','blend_off','explicit_clear','clipped_probe','restored')
            expectations=((0,.5,.5,1),(1,0,0,1),(0,1,0,.5),(.5,.5,0,.5),(1,0,0,1),(0,.5,.5,1))
            world = SceneManager.instance()._authoring_runtime_world_id
            previous_sequence = engine._game_screen_status(world)['accepted_sequence']
            phase, ticket = 0, None
            deadline = monotonic() + 30
            images={}
            def after_draw():
                nonlocal phase, previous_sequence, ticket, completed
                try:
                    engine.request_full_speed_frame()
                    screen = engine._game_screen_status(world)
                    if ticket is None and engine.game_presentation_ready and screen['completed_sequence'] > previous_sequence:
                        ticket = frontend.request_render_target_readback(True)
                    elif ticket is not None and ticket.done:
                        assert not ticket.error, ticket.error
                        pixels=ticket.result_numpy().copy().astype(np.float32)
                        images[phases[phase]]=pixels
                        print('Fullscreen',args.samples,phases[phase],pixels[24,32].tolist(),flush=True)
                        errors=[e for e in console._get_visible_log_snapshot(2000)
                                if e['level'] in ('ERROR','FATAL','WARN','WARNING')]
                        assert not errors,errors
                        expected=np.array(expectations[phase],dtype=np.float32)
                        expected[:3]=np.where(expected[:3]<=.0031308,expected[:3]*12.92,
                                               1.055*expected[:3]**(1/2.4)-.055)
                        expected=np.broadcast_to(expected,pixels.shape).copy()
                        if pipeline.clip:
                            half=np.array((0,.5,.5,1),np.float32)
                            half[:3]=np.where(half[:3]<=.0031308,half[:3]*12.92,1.055*half[:3]**(1/2.4)-.055)
                            expected[:,:pixels.shape[1]//2]=half
                        np.testing.assert_allclose(pixels,expected,atol=.005,
                                                   err_msg=f'{args.samples}: {phases[phase]}')
                        if phase==len(phases)-1:
                            np.testing.assert_array_equal(images['restored'],images['depth_written'])
                            print('PASS depth copy/blend/load/fragment depth/clipping/subsequent depth test',flush=True)
                            completed=True
                            engine.exit()
                            return
                        phase+=1
                        pipeline.write=phase not in (1,4)
                        pipeline.blend=phase!=2
                        pipeline.clear=phase==3
                        pipeline.clip=phase==4
                        pipeline.dispose()
                        frontend.set_render_pipeline(pipeline)
                        previous_sequence = engine._game_screen_status(world)['accepted_sequence']
                        ticket = None
                    if monotonic() > deadline:
                        raise AssertionError('Fullscreen depth audit timeout')
                except BaseException as exc:
                    failures.append(exc)
                    engine.exit()
            engine.set_post_draw_callback(after_draw)
            engine.run()
            if failures:
                raise failures[0]
            assert completed
        finally:
            frontend.set_render_pipeline(None)
            pipeline.dispose()
            engine.cleanup()

if __name__=='__main__':
    main()
