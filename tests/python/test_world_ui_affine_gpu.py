import json
import time

from infernux.engine.runtime_screen_ui import RuntimeScreenUISubmission
from infernux.engine.runtime_screen_ui_pipeline import RuntimeScreenUIRenderPipeline
from infernux.lib import ConsolePanel
from tests.gpu.world_ui_affine_case import WorldUIAffineCase


def test_affine_world_ui_visible_pixels_receive_clicks(engine, scene, tmp_path):
    case = WorldUIAffineCase(engine, scene)
    engine.resize_game_render_target(640, 480)
    submission = RuntimeScreenUISubmission(engine)
    submission.set_target_size(640, 480)
    pipeline = RuntimeScreenUIRenderPipeline(submission, case.pipeline)
    engine.set_render_pipeline(pipeline)
    engine.set_game_camera_enabled(True)
    world = scene._runtime_world_id
    phase, changed, ticket = 0, engine._game_screen_status(world)['accepted_sequence'], None
    failures, observations = [], []
    deadline = time.monotonic() + 30
    try:
        def tick():
            nonlocal phase, changed, ticket
            try:
                engine.request_full_speed_frame()
                assert time.monotonic() < deadline
                screen = engine._game_screen_status(world)
                if ticket is None and engine.game_presentation_ready and screen['completed_sequence'] >= changed + 3:
                    ticket = engine.request_render_target_readback(True)
                elif ticket is not None and ticket.done:
                    assert not ticket.error, ticket.error
                    observations.append(case.observe_and_click(ticket.result_numpy()))
                    phase += 1
                    if phase == len(case.phases):
                        engine.exit()
                    else:
                        case.change(phase)
                        ticket, changed = None, screen['accepted_sequence']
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
        (tmp_path/'affine-clicks.json').write_text(json.dumps(observations,indent=2),encoding='utf-8')
