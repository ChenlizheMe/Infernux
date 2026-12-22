"""Run the locked-sphere sensor scene against the real Jolt solver and callback bridge."""
from __future__ import annotations

import time

import pytest

from infernux.components import InxComponent
from infernux.components._component_lifecycle import RuntimeExecutionScheduler
from infernux.engine.runtime_change_journal import RuntimeChangeJournal
from infernux.lib import RigidbodyConstraints, SceneManager, Vector3, _Infernux
from tests.python.conftest import install_runtime_scheduler_bridge


@pytest.mark.parametrize("legacy_force", [True, False], ids=["old-3N", "above-friction"])
def test_locked_sphere_lesson_reaches_sensor_only_above_sliding_friction(engine, scene, runtime_scheduler, legacy_force):
    force = 3.0 if legacy_force else 10.0

    class LessonProbe(InxComponent):
        def awake(self):
            self.events = []

        def start(self):
            self.body = self.game_object.get_component("Rigidbody")

        def fixed_update(self, fixed_delta_time):
            self.body.add_force(Vector3(force, 0, 0))

        def on_collision_enter(self, other):
            self.events.append(("collision_enter", other.game_object.name))

        def on_collision_stay(self, other):
            self.events.append(("collision_stay", other.game_object.name))

        def on_collision_exit(self, other):
            self.events.append(("collision_exit", other.game_object.name))

        def on_trigger_enter(self, other):
            self.events.append(("trigger_enter", other.game_object.name))

        def on_trigger_stay(self, other):
            self.events.append(("trigger_stay", other.game_object.name))

        def on_trigger_exit(self, other):
            self.events.append(("trigger_exit", other.game_object.name))

    manager = SceneManager.instance()
    identity = int(manager._begin_runtime_world())
    scheduler = RuntimeExecutionScheduler(
        name="pytest-physics-lesson",
        native_bridge=True,
        world_id=identity,
        change_journal=RuntimeChangeJournal(),
    )
    try:
        with _Infernux._RuntimeWorldScope(identity):
            runtime_scene = manager.create_scene("pytest_physics_lesson")
            manager.set_active_scene(runtime_scene)
            ground = runtime_scene.create_game_object("Ground")
            ground.transform.position = Vector3(0, -0.5, 0)
            ground.transform.local_scale = Vector3(12, 1, 4)
            ground.add_component("BoxCollider")
            sensor = runtime_scene.create_game_object("Sensor")
            sensor.transform.position = Vector3(2, 0.75, 0)
            sensor.transform.local_scale = Vector3(1, 1.5, 4)
            sensor.add_component("BoxCollider").is_trigger = True
            probe = runtime_scene.create_game_object("Probe")
            probe.transform.position = Vector3(-4, 2, 0)
            probe.add_component("SphereCollider")
            body = probe.add_component("Rigidbody")
            body.mass = 1.0
            body.drag = 0.0
            body.constraints = int(RigidbodyConstraints.FreezePositionZ) | int(RigidbodyConstraints.FreezeRotation)
            script = probe.add_component(LessonProbe)

        assert manager._publish_runtime_world(identity)
        install_runtime_scheduler_bridge(scheduler, reset_callbacks=False)
        manager.play()
        for _ in range(250):
            engine.tick(0.02)
        assert ("collision_enter", "Ground") in script.events
        assert ("collision_stay", "Ground") in script.events
        if legacy_force:
            assert body.position.x < 0
            assert abs(body.velocity.x) < 0.1
            assert not any(phase.startswith("trigger") for phase, _ in script.events)
        else:
            assert ("collision_exit", "Ground") in script.events
            phases = [phase for phase, name in script.events if name == "Sensor"]
            assert phases[0] == "trigger_enter"
            assert "trigger_stay" in phases
            assert phases[-1] == "trigger_exit"
    finally:
        if manager.is_playing():
            manager.stop()
        scheduler.end_native_frame()
        scheduler.unbind_native_bridge()
        scheduler.clear()
        manager._begin_runtime_world_retirement(identity)
        install_runtime_scheduler_bridge(runtime_scheduler, reset_callbacks=False)
        assert manager._retire_runtime_world_scenes(identity)
        deadline = time.monotonic() + 10.0
        while not manager._finish_runtime_world_retirement(identity):
            assert time.monotonic() < deadline
            engine.tick(0.0)
