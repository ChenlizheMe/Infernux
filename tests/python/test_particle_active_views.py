"""Reserved particle pools do not add view work until they have a draw publication."""
from contextlib import ExitStack

import numpy as np

from infernux.components import ParticleSystem
from infernux.core.asset_ref import ParticleGraphRef
from infernux.core.assets import AssetManager
from infernux.lib import CameraClearFlags, Vector3, vec4f
from infernux.particle import ParticleScriptCompiler
from infernux.runtime_services import install_runtime_service, remove_runtime_service
from tests.gpu.renderer_fixture import GameFrames
from tests.python.particle_gpu_fixture import playing_particle_world, particle_callback, run_particle_frames
from tests.python.test_particle_camera_layers import ParticleLayerPipeline, layer_source
from tests.python.test_play_enter_recovery import authoring_project


def test_reserved_playing_paused_and_cleared_particle_views(engine, scene, tmp_path, monkeypatch, authoring_project):
    database = engine.get_asset_database()
    monkeypatch.setattr(AssetManager, '_engine', engine)
    monkeypatch.setattr(AssetManager, '_asset_database', database)
    path = tmp_path / 'Activity.particlegraph'
    ParticleScriptCompiler().parse(layer_source('sprite', 'none')).save(str(path))
    imported = AssetManager.import_asset(str(path), database=database)
    assert imported, imported.error
    camera_owner = scene.create_game_object('Activity Camera')
    camera_owner.transform.position = Vector3(0, 0, -5)
    camera = camera_owner.add_component('Camera')
    camera.clear_flags = CameraClearFlags.SolidColor
    camera.background_color = vec4f(0, 0, 0, 0)
    camera.culling_mask = 128
    scene.main_camera = camera
    component = scene.create_game_object('Activity Particles').add_py_component(ParticleSystem())
    component.game_object.layer = 7
    component.play_on_awake = False
    component.graph = ParticleGraphRef(guid=imported.guid)
    pipeline = ParticleLayerPipeline('forward')
    runtime = ExitStack()
    results, failures = [], []
    frames = GameFrames(engine)
    frame, changed, ticket = 0, 0, None
    burst_request = None
    install_runtime_service('gpu-particles', engine)
    try:
        runtime_scene = runtime.enter_context(playing_particle_world(authoring_project, 128, 64, pipeline))
        component = runtime_scene.find('Activity Particles').get_component(ParticleSystem)

        @particle_callback(authoring_project)
        def after_draw():
            nonlocal frame, changed, ticket, burst_request
            try:
                if not frames.advance():
                    return
                frame += 1
                assert frame < 160, (results, burst_request, component.runtime_diagnostics())
                if frame < changed + 16:
                    return
                phase = len(results)
                # The cull passes can exist before the first dispatch of a new
                # burst. Observe both particles before sampling the rendered view.
                if phase in (1, 4) and ticket is None:
                    if burst_request is None:
                        burst_request = component.request_gpu_diagnostics(1)
                        return
                    diagnostic = component.poll_gpu_diagnostics(burst_request)
                    if diagnostic['status'] == 'pending':
                        return
                    assert diagnostic['status'] == 'completed', diagnostic
                    burst_request = None
                    emitter = diagnostic['emitters'][0]
                    if emitter['alive_count'] == 0:
                        return
                    assert emitter['alive_count'] == 2, emitter
                if ticket is None:
                    ticket = engine.request_render_target_readback(True)
                    return
                if not ticket.done:
                    return
                pixels = ticket.result_numpy()
                visible = int(np.count_nonzero(pixels[..., 0] > .9))
                passes = engine.renderer_frame_snapshot['game_render_graph_pass_names']
                culls = sum(name.startswith('GpuParticleCull/') for name in passes)
                results.append((visible, culls))
                assert (visible > 20 and culls == 3) if phase in (1, 2, 4) else (visible == 0 and culls == 0), results
                if phase == 0:
                    assert component.play()
                elif phase == 1:
                    component.pause()
                elif phase == 2:
                    component.stop()
                elif phase == 3:
                    assert component.restart()
                changed, ticket = frame, None
            except BaseException as error:
                failures.append(error)

        engine.set_post_draw_callback(after_draw)
        run_particle_frames(authoring_project, lambda: failures or len(results) == 5, frame_index=lambda: frame)
        if failures:
            raise failures[0]
    finally:
        engine.set_post_draw_callback(None)
        component._remove_native_batch()
        runtime.close()
        pipeline.dispose()
        assert remove_runtime_service('gpu-particles', engine)
        assert database.delete_asset(str(path))
