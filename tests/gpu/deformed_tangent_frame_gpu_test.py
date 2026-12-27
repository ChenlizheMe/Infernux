"""Verify deformed tangent frames under nonuniform and mirrored model scales."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import infernux as inx
from infernux.core.assets import AssetManager
from infernux.lib import ConsolePanel, InxMaterial, SceneManager, Vector3
from infernux.renderstack.forward_parameters import MSAASamples
from renderer_fixture import GameFrames

VERTEX = '''import infernux.shader as shader


class DeformedTangent(shader.vert):
    shader_id = "tests/deformation/tangent"
    handedness = shader.material.float(default=1.0)

    def deform(self, vertex: shader.VertexData, ctx: shader.VertexContext) -> shader.VertexData:
        rotation = shader.mat3(0.8, -0.6, 0.0, 0.48, 0.64, -0.6, 0.36, 0.48, 0.8)
        vertex.position_os = rotation @ vertex.position_os
        vertex.normal_os = rotation @ vertex.normal_os
        vertex.tangent_os = shader.vec4(rotation @ vertex.tangent_os.xyz, self.handedness)
        return vertex
'''
FRAGMENT = '''import infernux.shader as shader
from infernux.shader.lib.surface import tangent_to_world


class DeformedTangentSurface(shader.surface):
    shader_id = "tests/deformation/tangent_surface"
    shading_model = shader.ref("infernux/shading/unlit")
    cull_mode = "none"
    scale_x = shader.material.float(default=1.0)
    scale_y = shader.material.float(default=1.0)
    scale_z = shader.material.float(default=1.0)
    handedness = shader.material.float(default=1.0)

    def surface(self, ctx: shader.SurfaceContext) -> shader.SurfaceData:
        scale = shader.vec3(self.scale_x, self.scale_y, self.scale_z)
        normal = shader.normalize(shader.vec3(0.0, 0.6, -0.8) / scale)
        tangent = shader.normalize(shader.vec3(0.8, 0.48, 0.36) * scale)
        sign_w = self.handedness * shader.sign(scale.x * scale.y * scale.z)
        bitangent = shader.cross(normal, tangent) * sign_w
        tangent_normal = shader.normalize(shader.vec3(0.35, -0.25, 0.9))
        expected_mapped = shader.normalize(tangent * tangent_normal.x + bitangent * tangent_normal.y + normal * tangent_normal.z)
        actual_normal = shader.normalize(ctx.normal_ws)
        actual_tangent = shader.vec4(shader.normalize(ctx.tangent_ws.xyz), ctx.tangent_ws.w)
        actual_bitangent = shader.cross(actual_normal, actual_tangent.xyz) * actual_tangent.w
        mapped_normal = tangent_to_world(tangent_normal, ctx)
        normal_ok = shader.length(actual_normal - normal) < 0.002
        tangent_ok = shader.length(actual_tangent.xyz - tangent) < 0.002 and shader.abs(actual_tangent.w - sign_w) < 0.002
        basis_ok = shader.length(actual_bitangent - bitangent) < 0.002 and shader.abs(shader.dot(actual_normal, actual_tangent.xyz)) < 0.002
        mapped_ok = shader.length(mapped_normal - expected_mapped) < 0.002
        valid = normal_ok and tangent_ok and basis_ok and mapped_ok
        albedo = shader.vec3(0.0, 1.0, 0.0) if valid else shader.vec3(1.0, 0.0, 1.0)
        return shader.SurfaceData(albedo=albedo)
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--proof', type=Path)
    parser.add_argument('--skinned', action='store_true')
    args = parser.parse_args()
    plans = [(inx.renderstack.DefaultForwardPipeline, 1), (inx.renderstack.DefaultForwardPipeline, 4),
             (inx.renderstack.DefaultForwardPlusPipeline, 1), (inx.renderstack.DefaultForwardPlusPipeline, 4),
             (inx.renderstack.DefaultDeferredPipeline, 1)]
    phases = [('unit', (1., 1., 1.), 1.), ('nonuniform', (2., .5, 1.), 1.),
              ('mirror', (-2., .5, 1.), 1.), ('uv_mirror', (2., .5, 1.), -1.), ('restored', (1., 1., 1.), 1.)]
    if args.skinned:
        phases[-1:-1] = [('bone_and_model_mirrors', (1.,1.,1.), 1.),
                         ('bone_and_model_nonuniform', (1.,1.5,2.), 1.)]
    proof = {'package': inx.__file__, 'scope': 'Public vertex hook rotates positions, normals and tangents together. Shader checks analytical world normal/tangent, orientation, orthogonality, bitangent and tangent-space normal mapping. Two shared mesh/material renderers, five render-path/MSAA configurations, nonuniform/mirrored scales and both UV handedness signs.', 'phases': []}
    with tempfile.TemporaryDirectory(prefix='infernux-tangent-frame-') as folder:
        project = Path(folder)
        for name in ('Assets', 'Packages', 'ProjectSettings'):
            (project / name).mkdir()
        for name, source in (('Probe.vert.py', VERTEX), ('Probe.frag.py', FRAGMENT)):
            (project / 'Assets' / name).write_text(source, encoding='utf-8')
        mesh = project / ('Assets/Quad.gltf' if args.skinned else 'Assets/Quad.obj')
        if args.skinned:
            from skinned_mesh_gpu_fixture import write_skinned_quad
            write_skinned_quad(mesh)
            proof['scope'] += ' Imported one-joint scale animation after vertex hook; additional combined bone/model scales and two mirrors canceling handedness.'
        else:
            mesh.write_text('v -0.5 -0.5 0\nv 0.5 -0.5 0\nv 0.5 0.5 0\nv -0.5 0.5 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 -1\nf 1/1/1 3/3/1 2/2/1\nf 1/1/1 4/4/1 3/3/1\n', encoding='ascii')
        frontend = inx.Engine()
        native = frontend.get_native_engine()
        console = ConsolePanel()
        pipeline = None
        failures = []
        complete = False
        try:
            frontend.init_renderer(320, 240, str(project))
            frontend.resize_game_render_target(320, 240)
            native.set_scene_view_visible(False)
            native.set_editor_fps_cap(240)
            native.set_editor_idle_fps(0)
            database = frontend.get_asset_database()
            imported_mesh = AssetManager.import_asset(str(mesh), database=database)
            assert imported_mesh, imported_mesh.error
            for name in ('Probe.vert.py', 'Probe.frag.py'):
                imported = AssetManager.import_asset(str(project / 'Assets' / name), database=database)
                assert imported, imported.error
            scene = SceneManager.instance().get_active_scene()
            for obj in scene.get_root_objects():
                scene.destroy_game_object(obj)
            camera = scene.create_game_object('Tangent Camera')
            camera.transform.position = Vector3(0, 0, -5)
            camera.add_component('Camera')
            material = InxMaterial.create_default_unlit()
            material.vert_shader_name = 'tests/deformation/tangent'
            material.frag_shader_name = 'tests/deformation/tangent_surface'
            objects = []
            for x in (-1., 1.):
                obj = scene.create_game_object(f'Tangent Quad {x}')
                obj.transform.position = Vector3(x, 0, 0)
                renderer = obj.add_component('SkinnedMeshRenderer' if args.skinned else 'MeshRenderer')
                if args.skinned:
                    renderer.set_source_model_guid(imported_mesh.guid)
                    assert renderer.get_animation_take_names() == ['Scale']
                else:
                    renderer.set_mesh_asset_guid(imported_mesh.guid)
                renderer.set_material(0, material)
                objects.append(obj)
            world = SceneManager.instance()._authoring_runtime_world_id
            plan = phase = frame = 0
            changed_seq = 0
            ticket = baseline = None

            def apply_phase():
                nonlocal changed_seq
                _, scale, handedness = phases[phase]
                for key, value in zip(('scale_x', 'scale_y', 'scale_z'), scale):
                    material.set_float(key, value)
                material.set_float('handedness', handedness)
                # Alter UV orientation in the authored hook without replacing
                # the mesh, so both renderers continue sharing the same asset.
                for obj in objects:
                    if args.skinned:
                        model_scale = {4: (-.5,2.,1.), 5: (.5,3.,2.)}.get(phase, (1.,1.,1.))
                        obj.transform.local_scale = Vector3(*model_scale)
                        pose_time = (0.,1.,2.,1.,2.,1.,0.)[phase]
                        obj.get_component('SkinnedMeshRenderer').submit_animation_pose('Scale', pose_time, pose_time/3., loop=False)
                    else:
                        obj.transform.local_scale = Vector3(*scale)
                SceneManager.instance().mark_temporal_discontinuity()
                changed_seq = native._game_screen_status(world)['accepted_sequence']

            def set_pipeline():
                nonlocal pipeline
                if pipeline is not None:
                    pipeline.dispose()
                base, samples = plans[plan]
                pipeline = base()
                pipeline.shadow_resolution = 256
                if base is not inx.renderstack.DefaultDeferredPipeline:
                    pipeline.msaa_samples = MSAASamples(samples)
                else:
                    pipeline.temporal_aa = False
                frontend.set_render_pipeline(pipeline)

            set_pipeline()
            apply_phase()
            native.set_game_camera_enabled(True)
            game_frames = GameFrames(native)

            def after_draw():
                nonlocal plan, phase, frame, changed_seq, ticket, baseline, complete
                try:
                    native.request_full_speed_frame()
                    if not game_frames.advance():
                        return
                    screen = native._game_screen_status(world)
                    if native.pending_mesh_gpu_upload_count > 0:
                        changed_seq = screen['accepted_sequence']
                        return
                    frame += 1
                    delta_seq = screen['completed_sequence'] - changed_seq
                    snap = native.renderer_frame_snapshot
                    temporal_aligned = snap['game_temporal_history_count'] == 0 or delta_seq % 8 == 0
                    if ticket is None and delta_seq >= 16 and temporal_aligned:
                        ticket = frontend.request_render_target_readback(True)
                    elif ticket is not None and ticket.done:
                        pixels = ticket.result_numpy().astype(np.float32)
                        rgb = pixels[..., :3]
                        green = (rgb[..., 1] > .9) & (rgb[..., 0] < .05) & (rgb[..., 2] < .05)
                        bad = (rgb[..., 0] > .9) & (rgb[..., 2] > .9)
                        record = {'pipeline': plans[plan][0].name, 'samples': plans[plan][1], 'phase': phases[phase][0],
                                  'green': int(green.sum()), 'bad': int(bad.sum())}
                        issues = [e for e in console._get_visible_log_snapshot(2000) if e['level'] in ('ERROR', 'FATAL', 'WARN', 'WARNING')]
                        assert not issues, issues
                        assert green.sum() > 1000 and not bad.any(), record
                        assert green[:, :160].sum() > 400 and green[:, 160:].sum() > 400, record
                        if phase == 0:
                            baseline = pixels
                        if phase == len(phases) - 1:
                            np.testing.assert_array_equal(pixels, baseline)
                        proof['phases'].append(record)
                        print('PASS ' + json.dumps(record), flush=True)
                        phase += 1
                        if phase == len(phases):
                            plan += 1
                            if plan == len(plans):
                                complete = True
                                native.exit()
                                return
                            phase = 0
                            set_pipeline()
                        apply_phase()
                        ticket = None
                    if frame > 1400:
                        raise AssertionError('Tangent frame GPU audit timed out')
                except BaseException as error:
                    failures.append(error)
                    native.exit()

            native.set_post_draw_callback(after_draw)
            native.set_play_mode_rendering(True)
            native.run()
            if failures:
                raise failures[0]
            assert complete
        finally:
            frontend.set_render_pipeline(None)
            if pipeline is not None:
                pipeline.dispose()
            native.cleanup()
    proof['passed'] = True
    if args.proof:
        args.proof.write_text(json.dumps(proof, indent=2), encoding='utf-8')
    print(f'PASS {len(plans)*len(phases)} deformed tangent-frame GPU phases', flush=True)


if __name__ == '__main__':
    main()
