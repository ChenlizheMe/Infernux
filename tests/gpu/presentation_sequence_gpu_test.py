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
        native.set_play_fps_cap(0)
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

        phases = ("playing", "paused", "resumed", "unsynchronized")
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

        def end_frame(_foreground_ready):
            nonlocal phase, baseline, started, failure, readback
            nonlocal body, probe, fixed_start, observed, fixed_without_present, longest_fixed_gap, last_fixed_time
            try:
                now = monotonic()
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
                print(json.dumps({"phase": phases[phase], "seconds": now - started, **delta,
                                  "fixed_without_present": fixed_without_present,
                                  "longest_fixed_gap_ms": 1000.0 * longest_fixed_gap}), flush=True)
                assert delta["camera_renders"] > 1 and delta["presentation_receipts"] > 1, delta
                if phase < 3:
                    # A capture and the last in-flight frame can straddle this measurement.
                    assert delta["camera_renders"] <= delta["presentation_receipts"] + 4, delta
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
                    if phase < 3:
                        assert delta["logical_frames"] > delta["camera_renders"], delta
                        assert fixed_without_present > 0, delta
                    if phase == 0:
                        assert play.pause()
                        with _Infernux._RuntimeWorldScope(manager._runtime_world_ids[0]):
                            RenderStack.instance().set_pipeline_parameter("red", True)
                    elif phase == 2:
                        QualitySettings.v_sync_count = 0
                        assert native.get_present_mode() == 0

                phase += 1
                baseline, started = snapshot(), now
                fixed_without_present = 0
                longest_fixed_gap = 0.0
                last_fixed_time = now
                if phase == len(phases):
                    native.exit()
            except BaseException as error:
                failure = error
                native.exit()

        native.set_end_frame_callback(end_frame)
        native.run()
        if failure is not None:
            raise failure
        assert phase == len(phases), phase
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
