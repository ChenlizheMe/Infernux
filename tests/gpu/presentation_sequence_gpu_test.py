"""Check the three frame sequences on a real Vulkan window."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from infernux import Engine, QualitySettings
from infernux.components import InxComponent
from infernux.lib import PrimitiveType, SceneManager, Vector3, _Infernux
from infernux.physics import PhysicsBackend
from infernux.renderstack import RenderPipeline, RenderStack, RenderStackPipeline


class ClearPipeline(RenderPipeline):
    name = "Presentation Sequence"
    red: bool = False

    def define_topology(self, graph):
        color = graph.create_texture("color", camera_target=True)
        background = (1.0, 0.0, 0.0, 1.0) if self.red else (0.0, 0.0, 1.0, 1.0)
        graph.add_pass("Background").write_color(color).set_clear(color=background)
        graph.set_output(color)


class ScriptProbe(InxComponent):
    def awake(self):
        self.updates = 0
        self.fixed_updates = 0

    def update(self, _delta_time):
        self.updates += 1

    def fixed_update(self, _delta_time):
        self.fixed_updates += 1


def verify(project, backend):
    engine = Engine()
    native = engine.get_native_engine()
    try:
        engine.init_renderer(480, 270, str(project))
        engine._initialize_headless_authoring(str(project))
        manager = SceneManager.instance()
        scene = manager.get_active_scene()
        scene._set_authoring_physics_backend(backend)
        scene.main_camera = scene.create_game_object("Presentation Camera").add_component("Camera")
        stack = scene.create_game_object("Presentation RenderStack").add_component(RenderStack)
        stack.set_pipeline(ClearPipeline.name)
        moving = scene.create_primitive(PrimitiveType.Cube, "Presentation Body")
        body = moving.add_component("Rigidbody")
        body.use_gravity = False
        body.drag = 0.0
        scene_files = engine._headless_scene_file_manager
        scene_files.register_loaded_scene(scene, "")
        assert scene_files.activate_loaded_scene(scene)
        engine.resize_game_render_target(480, 270)
        engine.set_gui_player_mode(True)
        native.set_scene_view_visible(False)
        native.set_game_camera_enabled(True)
        native.set_play_mode_rendering(True)
        native.set_play_fps_cap(5)
        engine.set_render_pipeline(RenderStackPipeline())
        QualitySettings.v_sync_count = 1
        assert QualitySettings.v_sync_count == 1 and native.get_present_mode() == 2

        play = engine.get_play_mode_manager()
        assert play.enter_play_mode()

        body = probe = None
        fixed_delta = 1.0 / 120.0
        fixed_start = 0

        def snapshot():
            return {
                "host_opportunities": native.frame_work.opportunity,
                "logical_frames": manager.runtime_frame_count,
                "fixed_time": manager.fixed_time,
                "published_fixed": manager.published_fixed_step_index,
                "script_updates": probe.updates,
                "script_fixed_updates": probe.fixed_updates,
                "rigidbody_travel_x": body.position.x,
                "camera_renders": native.renderer_frame_snapshot["game_render_graph_execution_count"],
                "gpu_submissions": native.submitted_render_frames,
                "presentation_receipts": native._last_presentation[0],
            }

        phases = ("playing", "paused", "resumed", "half_refresh", "capped", "unsynchronized")
        phase = 0
        baseline = None
        started = monotonic()
        failure = None
        readback = None
        colors = []
        observed = None
        fixed_without_present = 0
        longest_fixed_gap = 0.0
        last_fixed_time = 0.0
        previous_host = None
        host_samples = 0
        max_logical_per_host = 0
        max_fixed_per_host = 0
        logical_without_camera_render = 0
        logical_without_presentation = 0
        physics_pending_hosts = 0
        physics_pending_without_submission = 0
        full_refresh_rate = None
        restored = []
        replay_requested = False

        def end_frame(_foreground_ready):
            nonlocal phase, baseline, started, failure, readback
            nonlocal body, probe, fixed_start, observed, fixed_without_present, longest_fixed_gap, last_fixed_time
            nonlocal previous_host, host_samples, max_logical_per_host, max_fixed_per_host
            nonlocal logical_without_camera_render, logical_without_presentation
            nonlocal physics_pending_hosts, physics_pending_without_submission
            nonlocal full_refresh_rate, replay_requested
            try:
                now = monotonic()
                if phase == len(phases):
                    assert now - started < 15, (play.state, restored)
                    if not replay_requested:
                        if not restored:
                            return
                        assert restored == [True] and play.is_edit_mode
                        assert not manager._runtime_world_ids
                        authored = manager.get_active_scene().find("Presentation Body")
                        assert authored.get_component("Rigidbody").position.x == 0.0
                        assert QualitySettings.v_sync_count == 1
                        assert play.enter_play_mode()
                        replay_requested = True
                    elif play.is_playing and manager.published_fixed_step_index >= 5 and native.game_presentation_ready:
                        phase += 1
                        native.exit()
                    return
                # The callback runs once after each real graphical Host. This
                # contract applies to CPU and GPU worlds, including warmup and
                # opportunities that only observe pending physics/presentation.
                worlds = {}
                for world_id in manager._runtime_world_ids:
                    with _Infernux._RuntimeWorldScope(world_id):
                        worlds[world_id] = (manager.runtime_frame_count, manager.published_fixed_step_index,
                                            manager.fixed_step_pending)
                host = {
                    "opportunity": native.frame_work.opportunity,
                    "worlds": worlds,
                    "camera_renders": native.renderer_frame_snapshot["game_render_graph_execution_count"],
                    "gpu_submissions": native.submitted_render_frames,
                    "presentation_receipts": native._last_presentation[0],
                }
                if previous_host is not None:
                    assert host["opportunity"] == previous_host["opportunity"] + 1, (previous_host, host)
                    host_samples += 1
                    renders = host["camera_renders"] - previous_host["camera_renders"]
                    submissions = host["gpu_submissions"] - previous_host["gpu_submissions"]
                    presents = host["presentation_receipts"] - previous_host["presentation_receipts"]
                    assert renders >= 0 and submissions >= 0 and presents >= 0, (previous_host, host)
                    for world_id, (logical, fixed, pending) in worlds.items():
                        previous = previous_host["worlds"].get(world_id)
                        if previous is None:
                            continue
                        logical_delta, fixed_delta_count = logical - previous[0], fixed - previous[1]
                        assert 0 <= logical_delta <= 1, {
                            "backend": str(backend), "phase": phases[phase], "world": world_id,
                            "previous_host": previous_host, "current_host": host,
                        }
                        assert fixed_delta_count >= 0, (previous_host, host)
                        max_logical_per_host = max(max_logical_per_host, logical_delta)
                        max_fixed_per_host = max(max_fixed_per_host, fixed_delta_count)
                        logical_without_camera_render += logical_delta if renders == 0 else 0
                        logical_without_presentation += logical_delta if presents == 0 else 0
                        if pending:
                            physics_pending_hosts += 1
                            physics_pending_without_submission += submissions == 0
                previous_host = host
                if baseline is None:
                    assert now - started < 35, (play.state, native.renderer_frame_snapshot)
                    if not play.is_playing or not native.game_presentation_ready:
                        return
                    world_id, = manager._runtime_world_ids
                    if body is None:
                        with _Infernux._RuntimeWorldScope(world_id):
                            manager.set_fixed_time_step(fixed_delta)
                            runtime = manager.get_active_scene()
                            assert runtime.physics_backend == backend
                            moving = runtime.find("Presentation Body")
                            body = moving.get_component("Rigidbody")
                            body.velocity = Vector3(1.0, 0.0, 0.0)
                            probe = moving.add_component(ScriptProbe)
                        fixed_start = manager.published_fixed_step_index
                    if manager.published_fixed_step_index >= fixed_start + 15:
                        baseline, started = snapshot(), now
                        observed = (baseline["published_fixed"], baseline["presentation_receipts"])
                        last_fixed_time = now
                        host_samples = 0
                        max_logical_per_host = 0
                        max_fixed_per_host = 0
                        logical_without_camera_render = 0
                        logical_without_presentation = 0
                        physics_pending_hosts = 0
                        physics_pending_without_submission = 0
                    return
                current = manager.published_fixed_step_index, native._last_presentation[0]
                if current[0] > observed[0]:
                    if current[1] == observed[1]:
                        fixed_without_present += current[0] - observed[0]
                    longest_fixed_gap = max(longest_fixed_gap, now - last_fixed_time)
                    last_fixed_time = now
                observed = current
                if now - started < 1.5:
                    return

                if phase < 2:
                    if readback is None:
                        readback = engine.request_render_target_readback(True)
                        return
                    assert now - started < 10, (phases[phase], snapshot())
                    if not readback.done:
                        return
                    pixels = readback.result_numpy()
                    pixel = pixels[pixels.shape[0] // 2, pixels.shape[1] // 2, :3]
                    color = tuple(round(float(channel), 3) for channel in pixel)
                    expected = (0.0, 0.0, 1.0) if phase == 0 else (1.0, 0.0, 0.0)
                    assert color == expected, (phases[phase], color)
                    colors.append(color)
                    readback = None

                delta = {key: value - baseline[key] for key, value in snapshot().items()}
                frame_interval = {}
                if phase != 1:
                    timing = native._game_screen_statistics(manager._runtime_world_ids[0])
                    assert timing and timing["frame_work_ms"] > 0, timing
                    assert timing["logic_ms"] > 0, timing
                    assert timing["frame_interval_ms"] >= timing["frame_work_ms"], timing
                    frame_interval["frame_interval_ms"] = timing["frame_interval_ms"]
                    frame_interval["frame_work_ms"] = timing["frame_work_ms"]
                    frame_interval["logic_ms"] = timing["logic_ms"]
                    if phase < 4:
                        assert timing["vsync_wait_ms"] >= 0, timing
                        assert timing["vsync_wait_total_ms"] >= timing["vsync_wait_ms"], timing
                        expected_interval = timing["frame_work_ms"] + timing["vsync_wait_ms"]
                        assert abs(timing["frame_interval_ms"] - expected_interval) < 1e-6, timing
                        frame_interval["vsync_wait_ms"] = timing["vsync_wait_ms"]
                    else:
                        assert "vsync_wait_ms" not in timing, timing
                        assert "vsync_wait_total_ms" not in timing, timing
                print(json.dumps({"phase": phases[phase], "seconds": now - started, **delta,
                                  **frame_interval,
                                  "fixed_without_present": fixed_without_present,
                                  "longest_fixed_gap_ms": 1000.0 * longest_fixed_gap,
                                  "host_samples": host_samples,
                                  "max_logical_per_host": max_logical_per_host,
                                  "max_fixed_per_host": max_fixed_per_host,
                                  "logical_without_camera_render": logical_without_camera_render,
                                  "logical_without_presentation": logical_without_presentation,
                                  "physics_pending_hosts": physics_pending_hosts,
                                  "physics_pending_without_submission": physics_pending_without_submission}), flush=True)
                assert delta["camera_renders"] > 1 and delta["presentation_receipts"] > 1, delta
                assert delta["logical_frames"] <= delta["host_opportunities"], delta
                if phase == 1:
                    assert delta["logical_frames"] == 0 and delta["fixed_time"] == 0, delta
                    assert delta["script_updates"] == delta["script_fixed_updates"] == 0, delta
                    assert delta["rigidbody_travel_x"] == 0.0, delta
                    assert play.resume()
                else:
                    assert delta["logical_frames"] > 1 and delta["fixed_time"] > 0, delta
                    assert delta["published_fixed"] >= 0.8 * (now - started) / fixed_delta, delta
                    assert abs(delta["script_fixed_updates"] - delta["published_fixed"]) <= 1, delta
                    assert abs(delta["script_updates"] - delta["logical_frames"]) <= 1, delta
                    assert abs(delta["rigidbody_travel_x"] - delta["fixed_time"]) < 0.05, delta
                    rate = delta["logical_frames"] / (now - started)
                    if phase <= 4:
                        # GPU acceptance and compositor receipts can straddle
                        # the sample. The game still issues one image per frame.
                        assert abs(delta["logical_frames"] - delta["camera_renders"]) <= 4, delta
                        assert delta["host_opportunities"] > delta["logical_frames"], delta
                    if phase in (0, 2):
                        assert rate > 8, delta  # desktop VSync overrides the 5-FPS cap
                    if phase == 3:
                        assert 0.43 * full_refresh_rate <= rate <= 0.57 * full_refresh_rate, delta
                        QualitySettings.v_sync_count = 0
                        native.set_play_fps_cap(30)
                        assert native.get_present_mode() == 0
                    if phase == 4:
                        assert 26 <= rate <= 31, delta
                        assert abs(delta["presentation_receipts"] - delta["logical_frames"]) <= 4, delta
                        native.set_play_fps_cap(0)
                    if phase == 0:
                        assert play.pause()
                        with _Infernux._RuntimeWorldScope(manager._runtime_world_ids[0]):
                            RenderStack.instance().set_pipeline_parameter("red", True)
                    elif phase == 2:
                        full_refresh_rate = rate
                        QualitySettings.v_sync_count = 2
                        assert QualitySettings.v_sync_count == 2

                phase += 1
                baseline, started = snapshot(), now
                fixed_without_present = 0
                longest_fixed_gap = 0.0
                last_fixed_time = now
                host_samples = 0
                max_logical_per_host = 0
                max_fixed_per_host = 0
                logical_without_camera_render = 0
                logical_without_presentation = 0
                physics_pending_hosts = 0
                physics_pending_without_submission = 0
                if phase == len(phases):
                    assert play.exit_play_mode(on_complete=restored.append)
            except BaseException as error:
                failure = error
                native.exit()

        native.set_end_frame_callback(end_frame)
        native.run()
        if failure is not None:
            raise failure
        assert phase == len(phases) + 1, phase
        print(json.dumps({"render_stack_center_rgb": colors}), flush=True)
    finally:
        native.set_end_frame_callback(None)
        engine.set_render_pipeline(None)
        native.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", action="store_true", help="Exercise the CPU rigidbody backend")
    options = parser.parse_args()
    with TemporaryDirectory(prefix="infernux-presentation-sequence-") as directory:
        project = Path(directory)
        for folder in ("Assets", "Packages", "ProjectSettings"):
            (project / folder).mkdir()
        verify(project, PhysicsBackend.CPU if options.cpu else PhysicsBackend.GPU)
