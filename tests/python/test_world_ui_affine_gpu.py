import json
import time

from tests.gpu.renderer_fixture import render_deadline, run_render_frames
from infernux.engine.runtime_screen_ui import RuntimeScreenUISubmission
from infernux.engine.runtime_screen_ui_pipeline import RuntimeScreenUIRenderPipeline
from infernux.lib import CameraClearFlags, ConsolePanel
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
        run_render_frames(engine, tick, failures)
        assert len(observations) == len(case.phases)
        console = ConsolePanel()
        assert console.get_error_count() == console.get_warning_count() == 0
    finally:
        engine.set_render_pipeline(None)
        engine.set_game_camera_enabled(False)
        case.close()
        (tmp_path/'affine-clicks.json').write_text(json.dumps(observations,indent=2),encoding='utf-8')


def test_world_ui_rejection_recovers_without_republishing_pipeline(engine, scene):
    """Preserved depth cannot be replayed. Both the UI and camera can repair this in place."""
    case = WorldUIAffineCase(engine, scene)
    case.camera.clear_flags = CameraClearFlags.SolidColor
    case.button.world_always_on_top = False
    case.button.world_ignored_occluder = case.camera_object
    scene_visible = engine.renderer_frame_snapshot["scene_view_visible"]
    engine.set_scene_view_visible(False)
    engine.resize_game_render_target(320, 240)
    submission = RuntimeScreenUISubmission(engine)
    submission.set_target_size(320, 240)
    engine.set_render_pipeline(RuntimeScreenUIRenderPipeline(submission, case.pipeline))
    engine.set_game_camera_enabled(True)
    world = scene._runtime_world_id
    console = ConsolePanel()
    failures = []
    phase, rejected_frames = 0, 0
    boundary = engine._game_screen_status(world)["accepted_sequence"]
    deadline = render_deadline(30)

    def tick():
        nonlocal phase, rejected_frames, boundary
        try:
            engine.request_full_speed_frame()
            status = engine._game_screen_status(world)
            assert time.monotonic() < deadline, (phase, status, console._get_visible_log_snapshot(20))
            if phase in (1, 3):
                if not status["error"]:
                    return
                rejected_frames += 1
                if rejected_frames < 8:
                    return
                errors = [row for row in console._get_visible_log_snapshot(100)
                          if "Selective World UI" in row["message"]]
                assert sum(row["count"] for row in errors) == (phase + 1) // 2, errors
                rejected_frames = 0
                if phase == 1:
                    case.button.world_ignored_occluder = None
                else:
                    case.camera.clear_flags = CameraClearFlags.SolidColor
            else:
                if status["error"] or status["completed_sequence"] < boundary + 3:
                    return
                if phase == 0:
                    case.camera.clear_flags = CameraClearFlags.DontClear
                elif phase == 2:
                    case.button.world_ignored_occluder = case.camera_object
                else:
                    engine.exit()
            boundary = status["accepted_sequence"]
            phase += 1
        except BaseException as exc:
            failures.append(exc)
            engine.exit()

    try:
        run_render_frames(engine, tick, failures)
        assert phase == 5
    finally:
        engine.set_render_pipeline(None)
        engine.set_game_camera_enabled(False)
        engine.set_scene_view_visible(scene_visible)
        case.close()
