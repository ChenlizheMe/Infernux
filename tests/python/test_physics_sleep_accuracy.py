"""Sleeping must preserve visible joint motion while retiring bodies at rest."""
import math

import pytest

from infernux.lib import ForceMode, PhysicsBackend, SceneManager, Vector3
from tests.python.test_integration_physics import _collider_authoring_project, _physics_play, simulation


@pytest.mark.parametrize("coupled", [False, True])
@pytest.mark.parametrize("extra_bodies", [0, 129])
def test_proximity_wakes_only_for_possible_motion(scene, _physics_play, coupled, extra_bodies):
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    positions = [("Sleeper", 0.0), ("Neighbor", 1.004)]
    if coupled:
        positions.append(("Pusher", 2.003))
    positions.extend((f"Remote {i}", 10.0 + 3 * i) for i in range(extra_bodies))
    for name, x in positions:
        owner = scene.create_game_object(name)
        owner.transform.position = Vector3(x, 2, 0)
        owner.add_component("BoxCollider").size = Vector3(1, 1, 1)
        body = owner.add_component("Rigidbody")
        body.use_gravity = False
        body.drag = 0.0

    scene = _physics_play.start()
    manager = SceneManager.instance()
    previous = manager.get_fixed_time_step()
    dt = 0.02
    manager.set_fixed_time_step(dt)
    try:
        with _physics_play.scope():
            sleeper = scene.find("Sleeper").get_component("Rigidbody")
            neighbor = scene.find("Neighbor").get_component("Rigidbody")
            sleeper.sleep()
            neighbor.velocity = Vector3(0.05, 0, 0)
            if coupled:
                scene.find("Pusher").get_component("Rigidbody").velocity = Vector3(-4, 0, 0)
                _physics_play.frames(1, dt)
            else:
                _physics_play.frames(1, dt)
                assert sleeper.is_sleeping()
                neighbor.velocity = Vector3(-0.05, 0, 0)
                _physics_play.frames(1, dt)
                assert sleeper.is_sleeping()
                neighbor.velocity = Vector3(-2, 0, 0)
                _physics_play.frames(1, dt)
            assert not sleeper.is_sleeping()
            assert sleeper.velocity.x < 0
    finally:
        manager.set_fixed_time_step(previous)


def _pendulum(scene, wide=False, mass=1, angle=0, limited=False):
    owner = scene.create_game_object('Sleep accuracy pendulum')
    owner.transform.position = Vector3(0, 3, 0)
    owner.transform.local_scale = Vector3(2.418, 2.27, .35) if wide else Vector3(.35, 1.5, .35)
    owner.transform.euler_angles = Vector3(0, 0, angle)
    owner.add_component('BoxCollider')
    body = owner.add_component('Rigidbody')
    body.mass = mass
    body.angular_drag = .1
    joint = owner.add_component('HingeJoint')
    joint.anchor = Vector3(0, .75, 0)
    joint.axis = Vector3(0, 0, 1)
    joint.use_limits = limited
    joint.minimum_angle = -10
    joint.maximum_angle = 10
    return owner, body, joint


@pytest.mark.parametrize('rate', [30, 60, 120])
@pytest.mark.parametrize('wide', [False, True])
@pytest.mark.parametrize('mass', [1, 20])
def test_free_pendulum_does_not_sleep_at_visible_turning_point(simulation, rate, wide, mass):
    scene = simulation.scene
    owner, body, joint = _pendulum(scene, wide, mass)
    manager = SceneManager.instance()
    previous = manager.get_fixed_time_step()
    dt = 1 / rate
    manager.set_fixed_time_step(dt)
    try:
        simulation.fixed()
        body.angular_velocity = Vector3(0, 0, 1.2)
        observed_angle = 0
        for _ in range(rate * 20):
            simulation.fixed()
            angle = abs(joint.current_angle)
            observed_angle = max(observed_angle, angle)
            assert math.isfinite(angle)
            if body.is_sleeping():
                # This is a visual accuracy bound, not a requirement to keep
                # every microscopic oscillation alive indefinitely.
                assert angle < .5, f'pendulum froze {angle:.3f} degrees away from equilibrium'
                break
        assert observed_angle > 2
    finally:
        manager.set_fixed_time_step(previous)


def test_supported_body_grid_retires_without_disabling_sleep(simulation):
    scene = simulation.scene
    floor = scene.create_game_object('Sleep grid floor')
    floor.transform.position = Vector3(0, -.5, 0)
    floor.transform.local_scale = Vector3(24, 1, 24)
    floor.add_component('BoxCollider')
    bodies = []
    for index in range(64):
        obj = scene.create_game_object(f'Rest control {index}')
        obj.transform.position = Vector3((index % 8 - 3.5) * 1.5, .5, (index // 8 - 3.5) * 1.5)
        obj.add_component('BoxCollider')
        body = obj.add_component('Rigidbody')
        body.mass = 1 if index % 2 else 20
        bodies.append(body)
    manager = SceneManager.instance()
    previous = manager.get_fixed_time_step()
    manager.set_fixed_time_step(1 / 60)
    try:
        for _ in range(180):
            simulation.fixed()
        assert all(body.is_sleeping() for body in bodies)
        before = [body.position for body in bodies]
        bodies[0].add_force(Vector3(0, 1, 0), ForceMode.Impulse)
        for _ in range(6):
            simulation.fixed()
        assert all(body.is_sleeping() for body in bodies[1:])
        assert all((body.position - position).magnitude < .0001
                   for body, position in zip(bodies[1:], before[1:]))
    finally:
        manager.set_fixed_time_step(previous)


@pytest.mark.parametrize('kind', ['pendulum', 'hinge_limit', 'floor_contact'])
def test_stationary_mechanisms_still_sleep_and_wake_on_impulse(simulation, kind):
    scene = simulation.scene
    if kind == 'floor_contact':
        floor = scene.create_game_object('Sleep support floor')
        floor.transform.position = Vector3(0, -.5, 0)
        floor.transform.local_scale = Vector3(10, 1, 10)
        floor.add_component('BoxCollider')
        owner = scene.create_game_object('Sleeping box')
        owner.transform.position = Vector3(0, .5, 0)
        owner.add_component('BoxCollider')
        body = owner.add_component('Rigidbody')
    else:
        owner, body, joint = _pendulum(scene, angle=45 if kind == 'hinge_limit' else 0,
                                      limited=kind == 'hinge_limit')
    manager = SceneManager.instance()
    previous = manager.get_fixed_time_step()
    dt = 1 / 60
    manager.set_fixed_time_step(dt)
    try:
        for _ in range(600):
            simulation.fixed()
            if body.is_sleeping():
                break
        assert body.is_sleeping(), f'{kind} failed to retire after coming to rest'
        before = body.position
        for _ in range(60):
            simulation.fixed()
        assert (body.position - before).magnitude < .0001
        body.add_force(Vector3(0, 1, 0) if kind == 'floor_contact' else Vector3(2, 0, 0), ForceMode.Impulse)
        assert not body.is_sleeping()
        for _ in range(6):
            simulation.fixed()
        assert (body.position - before).magnitude > .0001
    finally:
        manager.set_fixed_time_step(previous)


def test_settled_brick_stack_sleeps_and_transmits_new_impact(scene, _physics_play):
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    floor = scene.create_game_object("BrickStackFloor")
    floor.transform.position = Vector3(0.0, -0.5, 0.0)
    floor.transform.local_scale = Vector3(20.0, 1.0, 20.0)
    floor.add_component("BoxCollider")

    stack_names = []
    for layer in range(5):
        for col in range(5):
            name = f"StackBrick_{layer}_{col}"
            brick = scene.create_game_object(name)
            brick.transform.position = Vector3((col - 2) * 0.26, 0.125 + layer * 0.25, 0.0)
            brick.transform.local_scale = Vector3(0.25, 0.25, 0.25)
            brick.add_component("BoxCollider")
            rb = brick.add_component("Rigidbody")
            rb.mass = 0.5
            stack_names.append(name)

    remote_names = []
    for layer in range(3):
        name = f"RemoteBrick_{layer}"
        brick = scene.create_game_object(name)
        brick.transform.position = Vector3(6.0, 0.125 + layer * 0.25, 0.0)
        brick.transform.local_scale = Vector3(0.25, 0.25, 0.25)
        brick.add_component("BoxCollider")
        rb = brick.add_component("Rigidbody")
        rb.mass = 0.5
        remote_names.append(name)

    runtime = _physics_play.start()
    manager = SceneManager.instance()
    previous = manager.get_fixed_time_step()
    dt = 0.02
    manager.set_fixed_time_step(dt)
    try:
        with _physics_play.scope():
            stack_bodies = [runtime.find(n).get_component("Rigidbody") for n in stack_names]
            remote_bodies = [runtime.find(n).get_component("Rigidbody") for n in remote_names]
            for _ in range(200):
                _physics_play.frames(1, dt)
                if all(b.is_sleeping() for b in stack_bodies) and all(b.is_sleeping() for b in remote_bodies):
                    break
            assert all(b.is_sleeping() for b in stack_bodies)
            assert all(b.is_sleeping() for b in remote_bodies)

            lower_center = stack_bodies[2]
            top_center = stack_bodies[4 * 5 + 2]
            lower_before = lower_center.position

            striker = runtime.create_game_object("StackImpactor")
            striker.transform.position = Vector3(0.0, 1.85, 0.0)
            striker.add_component("SphereCollider").radius = 0.2
            striker_rb = striker.add_component("Rigidbody")
            striker_rb.mass = 15.0
            striker_rb.velocity = Vector3(0.4, -7.0, 0.0)

            woke_lower = False
            max_lower_speed = 0.0
            for _ in range(12):
                _physics_play.frames(1, dt)
                if not lower_center.is_sleeping():
                    woke_lower = True
                max_lower_speed = max(max_lower_speed, lower_center.velocity.magnitude)

            assert not top_center.is_sleeping()
            assert woke_lower
            assert max_lower_speed > 0.05 or (lower_center.position - lower_before).magnitude > 0.002
            assert all(b.is_sleeping() for b in remote_bodies)
    finally:
        manager.set_fixed_time_step(previous)


def test_enter_exit_callbacks_and_readback_ledger_across_sleep_and_wake(scene, _physics_play):
    from infernux.components import InxComponent

    class FloorContactTracker(InxComponent):
        enters = None
        exits = None

        def awake(self):
            self.enters = []
            self.exits = []

        def on_collision_enter(self, collision):
            self.enters.append(collision.game_object.name if collision.game_object else "")

        def on_collision_exit(self, collision):
            self.exits.append(collision.game_object.name if collision.game_object else "")

    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    floor = scene.create_game_object("TrackedFloor")
    floor.transform.position = Vector3(0.0, -0.5, 0.0)
    floor.transform.local_scale = Vector3(24.0, 1.0, 24.0)
    floor.add_component("BoxCollider")
    floor.add_component(FloorContactTracker)

    _pendulum(scene, mass=5.0, angle=25.0)
    box_names = []
    for idx in range(8):
        name = f"TrackedBox_{idx}"
        box = scene.create_game_object(name)
        box.transform.position = Vector3((idx - 3.5) * 1.5, 0.55, 4.0)
        box.add_component("BoxCollider")
        rb = box.add_component("Rigidbody")
        rb.mass = 1.0
        box_names.append(name)

    runtime = _physics_play.start()
    manager = SceneManager.instance()
    previous = manager.get_fixed_time_step()
    dt = 0.02
    manager.set_fixed_time_step(dt)
    try:
        with _physics_play.scope():
            tracker = runtime.find("TrackedFloor").get_py_component(FloorContactTracker)
            pendulum_body = runtime.find("Sleep accuracy pendulum").get_component("Rigidbody")
            pendulum_body.angular_drag = 0.0
            boxes = [runtime.find(name).get_component("Rigidbody") for name in box_names]

            for _ in range(160):
                _physics_play.frames(1, dt)
                if all(b.is_sleeping() for b in boxes):
                    break
            assert all(b.is_sleeping() for b in boxes)
            assert not pendulum_body.is_sleeping()
            assert len(tracker.enters) == 8
            assert tracker.exits == []

            # Run 40 pure fixed steps with no script body reads so stationary report elision and prefix decay engage.
            for _ in range(5):
                _physics_play.frames(1, dt)
            manager.get_physics_readback_stats(reset=True)
            for _ in range(40):
                _physics_play.frames(1, dt)
            stats = {row["purpose"]: row for row in manager.get_physics_readback_stats(reset=True)}

            assert stats["fixed_summary"]["packets"] == 40
            assert stats["fixed_summary"]["payload_bytes"] == 40 * 12
            assert stats["contact_reports_inline"]["packets"] == 40
            assert stats["contact_reports_overflow"]["standalone_packets"] == 0
            # Stationary floor pairs emit 0 report records (only count + stationary bitmask metadata).
            assert stats["contact_reports_inline"]["payload_bytes"] <= 40 * 32
            assert len(tracker.enters) == 8
            assert tracker.exits == []

            # Launch box 0 off the floor and slide box 1 along the floor without lifting it.
            boxes[0].add_force(Vector3(0.0, 10.0, 0.0), ForceMode.Impulse)
            boxes[1].add_force(Vector3(2.5, 0.0, 0.0), ForceMode.Impulse)
            for _ in range(10):
                _physics_play.frames(1, dt)

            assert "TrackedBox_0" in tracker.exits
            assert tracker.enters.count("TrackedBox_1") == 1
            assert len(tracker.enters) == 8
    finally:
        manager.set_fixed_time_step(previous)
