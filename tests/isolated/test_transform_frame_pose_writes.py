"""Timeline local poses survive the actual frame cache and Jolt publication."""
from pathlib import Path
import os
import subprocess
import sys

import pytest

if __name__ != "__main__":
    from tests.isolated import engine_python_path


# Each writer handles both world layouts. Timing boundaries are independent of
# the writer: below fixed-step, above it and a non-integral frame ratio.
@pytest.mark.parametrize("fps,nested,write_mode", [
    (240, True, mode) for mode in ("scalar", "batch_local", "batch_world_position")
] + [(60, False, mode) for mode in ("scalar", "batch_local", "batch_world_position")]
    + [(30, True, "scalar"), (144, False, "batch_local")])
def test_animation_final_pose_survives_native_frame_commit(tmp_path, fps, nested, write_mode):

    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-B", str(Path(__file__).resolve()),
         str(tmp_path), str(fps), str(int(nested)), write_mode],
        env={**os.environ, "PYTHONPATH": engine_python_path()},
        capture_output=True, text=True, encoding="utf-8", timeout=45,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ANIMATION_POSE passed" in result.stdout


def exercise(project, fps, nested, write_mode):
    from textwrap import dedent

    from infernux import Engine
    from infernux.components.component_identity import bind_asset_script_guid
    from infernux.components.script_loader import load_all_components_from_file
    from infernux.core.assets import AssetManager
    from infernux.engine.preferences_store import PreferencesStore
    from infernux.lib import LogLevel, RuntimeMode, SceneManager, Vector3, quatf

    scripts = project / "Assets" / "Scripts"
    scripts.mkdir(parents=True)
    (project / "ProjectSettings").mkdir()
    script = scripts / "animate_bridge.py"
    script.write_text(dedent('''\
        import numpy as np

        from infernux import InxComponent, serialized_field
        from infernux.batch import batch_write
        from infernux.core.animation_timeline import AnimationTimeline, TimelineKeyframe

        _timeline = AnimationTimeline(duration=1.5, apply_mode="absolute", keyframes=[
            TimelineKeyframe(time=0, position=[0, 0, 0], rotation=[0, 90, 0], scale=[2, .6, 12]),
            TimelineKeyframe(time=1.5, position=[1, 0, 0], rotation=[0, 0, 0],
                             scale=[2, .6, 12], interp="ease_in_out"),
        ])

        class Animate(InxComponent):
            mode: str = serialized_field(default="scalar")
            elapsed = 0.0

            def update(self, dt):
                if self.elapsed >= _timeline.duration:
                    return
                self.elapsed = min(self.elapsed + dt, _timeline.duration)
                position, rotation, scale = _timeline.sample(self.elapsed)
                owner = self.game_object
                transform = owner.transform
                if self.mode == "scalar":
                    transform.set_local_trs(*position, *rotation, *scale)
                    return
                if self.mode == "batch_world_position":
                    from infernux.lib import Vector3
                    parent = owner.get_parent()
                    world = tuple(parent.transform.transform_point(Vector3(*position))) if parent else position
                    batch_write([transform], np.array([world], dtype=np.float32), "position")
                else:
                    batch_write([transform], np.array([position], dtype=np.float32), "local_position")
                batch_write([transform], np.array([rotation], dtype=np.float32), "local_euler_angles")
                batch_write([transform], np.array([scale], dtype=np.float32), "local_scale")
        '''), encoding="utf-8")
    PreferencesStore()._path = str(project / "preferences.json")
    engine = Engine(LogLevel.Warn, RuntimeMode.Headless)
    engine.init_headless(str(project))
    try:
        imported = AssetManager.import_asset(str(script), database=engine.get_asset_database())
        assert imported, imported.error
        animate, = load_all_components_from_file(str(script))
        bind_asset_script_guid(animate, imported.guid)
        manager = SceneManager.instance()
        scene = manager.get_active_scene()
        owner = scene.create_game_object("Animated bridge")
        if nested:
            parent = scene.create_game_object("Rotated parent")
            parent.transform.set_local_trs(10, 4, -3, 0, 25, 0, 2, 2, 2)
            owner.set_parent(parent, False)
        owner.transform.local_euler_angles = Vector3(0, 90, 0)
        owner.add_component("BoxCollider")
        body = owner.add_component("Rigidbody")
        body.is_kinematic = True
        body.use_gravity = False
        component = animate()
        component.mode = write_mode
        owner.add_py_component(component)

        play = engine.get_play_mode_manager()
        assert play.enter_play_mode()
        for _ in range(64):
            if play.is_playing and manager.is_playing():
                break
            engine.tick(1 / fps)
        assert play.is_playing and manager.is_playing()
        runtime = manager.get_active_scene()
        assert runtime is not scene
        owner = runtime.find("Animated bridge")
        parent = runtime.find("Rotated parent") if nested else None
        body = owner.get_component("Rigidbody")
        component, = owner.get_py_components()
        for _ in range(fps * 2):
            engine.tick(1 / fps)
        assert component.elapsed == 1.5
        expected_position = parent.transform.transform_point(Vector3(1, 0, 0)) if nested else Vector3(1, 0, 0)
        expected_rotation = parent.transform.rotation if nested else quatf.identity()
        for _ in range(8):
            engine.tick(1 / fps)
            assert tuple(owner.transform.local_position) == pytest.approx((1, 0, 0), abs=2e-5)
            assert tuple(body.position) == pytest.approx(tuple(expected_position), abs=3e-5)
            for actual in (body.rotation, owner.transform.rotation):
                sign = 1 if sum(a * b for a, b in zip(actual, expected_rotation)) >= 0 else -1
                assert tuple(actual) == pytest.approx(tuple(sign * v for v in expected_rotation), abs=2e-6)
        print("ANIMATION_POSE passed", fps, nested, write_mode, flush=True)
    finally:
        engine.exit()


if __name__ == "__main__":
    exercise(Path(sys.argv[1]), int(sys.argv[2]), bool(int(sys.argv[3])), sys.argv[4])
