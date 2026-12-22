"""Active-scene changes must not change shadows in the resident render world."""
import json
import time

import pytest

from infernux.lib import ConsolePanel, SceneManager
from tests.gpu.additive_shadow_case import AdditiveShadowCase


@pytest.mark.parametrize('path', ('forward', 'forward_plus', 'deferred'))
@pytest.mark.parametrize('static_casters', (False, True))
def test_resident_light_shadow_pixels(engine, scene, tmp_path, path, static_casters):
    case = AdditiveShadowCase(scene, path)
    for obj in case.objects:
        obj.is_static = static_casters
    engine.resize_game_render_target(240, 180)
    engine.set_render_pipeline(case.pipeline)
    engine.set_game_camera_enabled(True)
    world = SceneManager.instance()._authoring_runtime_world_id
    phase, ticket = 0, None
    phase_sequence = engine._game_screen_status(world)['accepted_sequence']
    failures, observations = [], []
    deadline = time.monotonic() + 60
    try:
        def tick():
            nonlocal phase, phase_sequence, ticket
            try:
                engine.request_full_speed_frame()
                assert time.monotonic() < deadline
                if ticket is None:
                    screen = engine._game_screen_status(world)
                    if phase == 0 and engine.pending_mesh_gpu_upload_count:
                        phase_sequence = screen['accepted_sequence']
                    elif engine.game_presentation_ready and screen['completed_sequence'] > phase_sequence:
                        ticket = engine.request_render_target_readback(True)
                elif ticket.done:
                    assert not ticket.error, ticket.error
                    observations.append(case.observe(ticket.result_numpy()))
                    phase += 1
                    if phase == len(case.phases):
                        engine.exit()
                    else:
                        case.change(phase)
                        phase_sequence = engine._game_screen_status(world)['accepted_sequence']
                        ticket = None
            except BaseException as error:
                failures.append(error)
                engine.exit()
        engine.set_post_draw_callback(tick)
        engine.run()
        if failures:
            raise failures[0]
        assert len(observations) == len(case.phases)
        console = ConsolePanel()
        assert console.get_error_count() == console.get_warning_count() == 0
    finally:
        engine.set_post_draw_callback(None)
        engine.set_render_pipeline(None)
        engine.set_game_camera_enabled(False)
        case.close()
        (tmp_path / 'additive-shadows.json').write_text(json.dumps(observations, indent=2), encoding='utf-8')
