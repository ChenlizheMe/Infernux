"""Integration tests — Physics simulation with real Jolt backend (real engine)."""
from __future__ import annotations

import json
import math

import pytest

from infernux.components import InxComponent
from infernux.engine.scene_document_transaction import SceneDocumentTransaction
from infernux.physics import Physics as PublicPhysics
from infernux.timing import Time
from tests.python.test_play_enter_recovery import authoring_project as _collider_authoring_project
from infernux.lib import BoxCollider as NativeBoxCollider
from infernux.lib import MeshCollider as NativeMeshCollider
from infernux.lib import (
    ForceMode,
    CollisionDetectionMode,
    EngineConfig,
    GameObject,
    InxPhysicMaterial,
    Physics,
    PrimitiveType,
    PhysicsBackend,
    RigidbodyConstraints,
    SceneManager,
    Vector3,
    quatf,
)


def _assign_physic_material(collider, *, friction=0.4, bounciness=0.0,
                            friction_combine=0, bounce_combine=0):
    material = InxPhysicMaterial()
    material.friction = friction
    material.bounciness = bounciness
    material.friction_combine = friction_combine
    material.bounce_combine = bounce_combine
    collider.physic_material = material
    return material


def _make_ground(scene):
    """Create a large static ground plane (BoxCollider, no Rigidbody)."""
    ground = scene.create_game_object("Ground")
    ground.transform.position = Vector3(0, 0, 0)
    ground.transform.local_scale = Vector3(100, 1, 100)
    ground.add_component("BoxCollider")
    return ground


def _make_ball(scene, *, pos=None, mass=1.0, radius=0.5):
    """Create a dynamic sphere with Rigidbody + SphereCollider."""
    ball = scene.create_game_object("Ball")
    ball.transform.position = pos or Vector3(0, 10, 0)
    rb = ball.add_component("Rigidbody")
    rb.mass = mass
    col = ball.add_component("SphereCollider")
    col.radius = radius
    return ball, rb


def test_large_zero_restitution_stack_does_not_rebound_after_impact(scene, _physics_play, monkeypatch):
    monkeypatch.setattr(EngineConfig.get(), "physics_collision_steps", 1)
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    frictionless = InxPhysicMaterial()
    frictionless.friction = frictionless.bounciness = 0.0
    ground = scene.create_game_object("Ground")
    ground.transform.position = Vector3(0.0, -0.375, 0.0)
    ground.transform.local_scale = Vector3(20.0, 0.75, 20.0)
    ground.add_component("BoxCollider").physic_material = frictionless

    # Neighboring columns share one contact island through their speculative contacts.
    names = []
    for level in range(8):
        for column in range(17):
            name = f"Brick-{level}-{column}"
            brick = scene.create_game_object(name)
            brick.transform.position = Vector3((column - 8) * 0.228, 0.113 + level * 0.228, 0.0)
            brick.transform.local_scale = Vector3(0.226, 0.226, 0.226)
            brick.add_component("BoxCollider").physic_material = frictionless
            rb = brick.add_component("Rigidbody")
            rb.mass = 0.35
            rb.drag = 0.0
            rb.angular_drag = 0.055
            names.append(name)

    runtime = _physics_play.start()
    with _physics_play.scope():
        dt = 0.02
        SceneManager.instance().set_fixed_time_step(dt)
        Physics.set_gravity(Vector3(0.0, -9.81, 0.0))
        bodies = [runtime.find(name).get_component("Rigidbody") for name in names]
        for body in bodies:
            body.velocity = Vector3(0.0, -3.0, 0.0)
        highest_mean_vertical_speed = -3.0
        lowest_bottom_height = 0.113
        for _ in range(32):
            _physics_play.frames(1, dt)
            state = PublicPhysics.get_rigidbody_states(bodies, fields=("position", "linear_velocity"))
            mean_vertical_speed = state["linear_velocity"][-17:, 1].mean()
            highest_mean_vertical_speed = max(highest_mean_vertical_speed, mean_vertical_speed)
            lowest_bottom_height = min(lowest_bottom_height, state["position"][:17, 1].min())
        assert highest_mean_vertical_speed < 0.1
        assert lowest_bottom_height > 0.108
        assert abs(mean_vertical_speed) < 0.02


def test_frictional_pile_retains_support_and_dissipates_energy(scene, _physics_play, monkeypatch):
    import numpy as np

    monkeypatch.setattr(EngineConfig.get(), "physics_collision_steps", 1)
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    ground = _make_ground(scene)
    ground.transform.position = Vector3(0, -0.5, 0)
    width, mass = 0.226, 0.35
    names = []
    for y in range(4):
        for z in range(4):
            for x in range(4):
                obj = scene.create_game_object(f"Brick-{x}-{y}-{z}")
                obj.transform.position = Vector3((x - 1.5)*0.228, 0.114 + y*0.228, (z - 1.5)*0.228)
                obj.transform.local_scale = Vector3(width, width, width)
                obj.add_component("BoxCollider")
                body = obj.add_component("Rigidbody")
                body.mass, body.drag, body.angular_drag = mass, 0.0, 0.055
                names.append(obj.name)

    runtime = _physics_play.start()
    with _physics_play.scope():
        bodies = [runtime.find(name).get_component("Rigidbody") for name in names]
        SceneManager.instance().set_fixed_time_step(0.02)
        Physics.set_gravity(Vector3(0, -9.81, 0))
        rng = np.random.default_rng(147)
        for body in bodies:
            body.linear_velocity = Vector3(*rng.uniform(-0.035, 0.035, 3))
            body.angular_velocity = Vector3(*rng.uniform(-0.4, 0.4, 3))

        # Gravity can exchange potential and kinetic energy throughout the pile.
        # A contact iteration formerly injected over 100 kJ before one second.
        initial_potential = mass * 9.81 * 16 * sum(0.114 + y*0.228 for y in range(4))
        for _ in range(10):
            _physics_play.frames(5, 0.02)
            state = PublicPhysics.get_rigidbody_states(bodies, fields=("position", "linear_velocity", "angular_velocity"))
            height = state["position"][:, 1]
            kinetic = 0.5 * mass * (np.square(state["linear_velocity"]).sum() +
                                     width**2 / 6 * np.square(state["angular_velocity"]).sum())
            assert height.min() > 0
            assert kinetic + mass * 9.81 * height.sum() <= 1.05 * initial_potential


@pytest.mark.parametrize("backend", [PhysicsBackend.CPU, PhysicsBackend.GPU], ids=["cpu", "gpu"])
def test_releasing_kinematic_body_retains_accepted_motion(scene, _physics_play, backend):
    scene._set_authoring_physics_backend(backend)
    _, body = _make_ball(scene)
    body.is_kinematic = True
    body.use_gravity = False
    body.drag = body.angular_drag = 0.0

    runtime = _physics_play.start()
    with _physics_play.scope():
        dt = SceneManager.instance().get_fixed_time_step()
        body = runtime.find("Ball").get_component("Rigidbody")
        body.velocity = Vector3(3.0, 0.0, 0.0)
        body.angular_velocity = Vector3(0.0, 0.5, 0.0)
        _physics_play.frames(1, dt)
        start = body.position.x
        body.is_kinematic = False
        _physics_play.frames(1, dt)
        assert body.velocity.x == pytest.approx(3.0, abs=1e-4)
        assert body.angular_velocity.y == pytest.approx(0.5, abs=1e-4)
        assert body.position.x == pytest.approx(start + 3.0 * dt, abs=1e-4)


@pytest.mark.parametrize("backend", [PhysicsBackend.CPU, PhysicsBackend.GPU], ids=["cpu", "gpu"])
def test_resized_static_support_wakes_only_touching_sleeper(scene, _physics_play, backend):
    scene._set_authoring_physics_backend(backend)
    scene.create_game_object("Support").add_component("BoxCollider").size = Vector3(1, 1, 1)
    near, first = _make_ball(scene, pos=Vector3(1.4, 0, 0))
    far, second = _make_ball(scene, pos=Vector3(10, 0, 0))
    near.name, far.name = "Near", "Far"
    first.use_gravity = second.use_gravity = False

    runtime = _physics_play.start()
    with _physics_play.scope():
        dt = SceneManager.instance().get_fixed_time_step()
        first = runtime.find("Near").get_component("Rigidbody")
        second = runtime.find("Far").get_component("Rigidbody")
        _physics_play.frames(1, dt)
        first.sleep()
        second.sleep()
        _physics_play.frames(3, dt)
        assert first.is_sleeping() and second.is_sleeping()
        runtime.find("Support").get_component("BoxCollider").size = Vector3(2, 1, 1)
        _physics_play.frames(1, dt)
        assert not first.is_sleeping()
        assert second.is_sleeping()
        _physics_play.frames(2, dt)
        assert first.position.x > 1.4 + 1e-4


def _rotate_vector(rotation, vector):
    """Rotate a Vector3 by the engine's xyzw quaternion value."""
    x, y, z, w = rotation.x, rotation.y, rotation.z, rotation.w
    vx, vy, vz = vector.x, vector.y, vector.z
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return Vector3(
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


def test_additive_scene_rigidbody_collides_with_other_scene_ground(scene, _collider_authoring_project, _physics_play):
    """The two loaded scenes in one Play world share their selected CPU solver."""
    from infernux.world import WorldManager

    state = _collider_authoring_project
    _make_ground(scene)
    additive = state.native.create_scene("additive_physics")
    _make_ball(additive, pos=Vector3(0, 4, 0), radius=0.5)
    path = state.path.parent / "AdditivePhysics.scene"
    path.write_text(additive.serialize_asset(), encoding="utf-8")
    assert state.manager._asset_database.import_asset(str(path)).succeeded
    state.files.register_loaded_scene(additive, str(path))
    assert state.files.activate_loaded_scene(scene)

    primary = _physics_play.start()
    with _physics_play.scope():
        world = WorldManager.get_current_world()
        assert world.get_active_scene() is primary
        other, = (loaded for loaded in world.get_scenes() if loaded is not primary)
        ball = other.find("Ball")
        assert ball is not None
        _physics_play.frames(180)
        assert ball.get_component("Rigidbody").position.y == pytest.approx(1.0, abs=0.08)
        hit = Physics.raycast(Vector3(0, 3, 0), Vector3(0, -1, 0), 10)
        assert hit is not None and hit.game_object.id == ball.id


class TestHingeJoint:
    @pytest.mark.parametrize(
        "backend,with_collider",
        [(PhysicsBackend.CPU, True), (PhysicsBackend.GPU, True), (PhysicsBackend.GPU, False)],
        ids=["cpu_scene", "gpu_scene", "gpu_without_geometry"],
    )
    def test_world_hinge_preserves_anchor_and_limits_rotation(self, scene, backend, with_collider, _physics_play):
        scene._set_authoring_physics_backend(backend)
        body = scene.create_game_object("WorldHinge")
        body.transform.position = Vector3(1.0, 3.0, 0.0)
        rigidbody = body.add_component("Rigidbody")
        rigidbody.angular_drag = 0.05
        if with_collider:
            body.add_component("BoxCollider").size = Vector3(0.5, 0.5, 0.5)
        hinge = body.add_component("HingeJoint")
        hinge.anchor = Vector3(-1.0, 0.0, 0.0)
        hinge.axis = Vector3(0.0, 0.0, 1.0)
        hinge.use_limits = True
        hinge.minimum_angle = -35.0
        hinge.maximum_angle = 35.0

        runtime = _physics_play.start()
        with _physics_play.scope():
            body = runtime.find("WorldHinge")
            rigidbody = body.get_component("Rigidbody")
            hinge = body.get_component("HingeJoint")
            assert runtime.physics_backend == backend
            _physics_play.frames(240)

            rotated_anchor = _rotate_vector(rigidbody.rotation, Vector3(-1.0, 0.0, 0.0))
            world_anchor = rigidbody.position + rotated_anchor
            assert world_anchor.x == pytest.approx(0.0, abs=0.025)
            assert world_anchor.y == pytest.approx(3.0, abs=0.025)
            assert world_anchor.z == pytest.approx(0.0, abs=0.025)
            assert -35.5 <= hinge.current_angle <= 35.5
            assert abs(hinge.current_angle) > 20.0
            assert abs(rigidbody.position.z) < 0.025

    def test_connected_body_reference_and_serialized_contract(self, scene, _physics_play):
        support = scene.create_game_object("HingeSupport")
        support.transform.position = Vector3(0.0, 3.0, 0.0)
        support_body = support.add_component("Rigidbody")
        support_body.is_kinematic = True
        support.add_component("BoxCollider")

        body = scene.create_game_object("ConnectedHinge")
        body.transform.position = Vector3(1.0, 3.0, 0.0)
        rigidbody = body.add_component("Rigidbody")
        body.add_component("BoxCollider")
        hinge = body.add_component("HingeJoint")
        hinge.anchor = Vector3(-0.5, 0.0, 0.0)
        hinge.axis = Vector3(0.0, 0.0, 1.0)
        hinge.connected_body = support_body
        hinge.enable_collision = False

        assert hinge.connected_body.component_id == support_body.component_id
        document = json.loads(hinge.serialize())
        assert document["connected_body_component_id"] == support_body.component_id
        assert document["anchor"] == [-0.5, 0.0, 0.0]

        runtime = _physics_play.start()
        with _physics_play.scope():
            body = runtime.find("ConnectedHinge")
            rigidbody = body.get_component("Rigidbody")
            hinge = body.get_component("HingeJoint")
            assert hinge.connected_body.component_id == runtime.find("HingeSupport").get_component("Rigidbody").component_id
            _physics_play.frames(120)
            assert math.isfinite(hinge.current_angle)
            rotated_anchor = _rotate_vector(rigidbody.rotation, Vector3(-0.5, 0.0, 0.0))
            world_anchor = rigidbody.position + rotated_anchor
            assert world_anchor.x == pytest.approx(0.5, abs=0.025)
            assert world_anchor.y == pytest.approx(3.0, abs=0.025)
            assert world_anchor.z == pytest.approx(0.0, abs=0.025)

    def test_cloned_hierarchy_remaps_connected_body(self, scene):
        root = scene.create_game_object("HingeGraph")
        support = scene.create_game_object("Support")
        support.set_parent(root, False)
        support_body = support.add_component("Rigidbody")
        support_body.is_kinematic = True
        support.add_component("BoxCollider")

        door = scene.create_game_object("Door")
        door.set_parent(root, False)
        door.transform.local_position = Vector3(1.0, 0.0, 0.0)
        door.add_component("Rigidbody")
        door.add_component("BoxCollider")
        hinge = door.add_component("HingeJoint")
        hinge.connected_body = support_body

        clone = GameObject.instantiate(root)
        cloned_support = clone.find_descendant("Support")
        cloned_door = clone.find_descendant("Door")
        cloned_support_body = cloned_support.get_component("Rigidbody")
        cloned_hinge = cloned_door.get_component("HingeJoint")

        assert cloned_hinge.connected_body.component_id == cloned_support_body.component_id
        assert cloned_hinge.connected_body.component_id != support_body.component_id

        document_clone, _ = scene._instantiate_document(root.serialize_document())
        document_support_body = document_clone.find_descendant("Support").get_component("Rigidbody")
        document_hinge = document_clone.find_descendant("Door").get_component("HingeJoint")
        assert document_hinge.connected_body.component_id == document_support_body.component_id
        assert document_hinge.connected_body.component_id != support_body.component_id

    def test_scene_copy_remaps_serialized_connected_body(self, scene):
        support = scene.create_game_object("SerializedSupport")
        support_body = support.add_component("Rigidbody")
        support_body.is_kinematic = True
        support.add_component("BoxCollider")
        door = scene.create_game_object("SerializedDoor")
        door.add_component("Rigidbody")
        door.add_component("BoxCollider")
        hinge = door.add_component("HingeJoint")
        hinge.connected_body = support_body

        manager = SceneManager.instance()
        copied_scene = manager.create_scene("hinge_scene_copy")
        try:
            assert copied_scene._commit_document(scene.serialize_document())
            copied_support_body = copied_scene.find("SerializedSupport").get_component("Rigidbody")
            copied_hinge = copied_scene.find("SerializedDoor").get_component("HingeJoint")
            assert copied_hinge.connected_body.component_id == copied_support_body.component_id
            assert copied_hinge.connected_body.component_id != support_body.component_id
        finally:
            manager.unload_scene(copied_scene)
            manager.set_active_scene(scene)

    def test_connected_collision_switch_controls_pair_filter(self, simulation):
        class CollisionProbe(InxComponent):
            events = None

            def awake(self):
                self.events = []

            def on_collision_enter(self, collision):
                self.events.append(collision)

        support = simulation.scene.create_game_object("CollisionSupport")
        support.transform.position = Vector3(0.0, 3.0, 0.0)
        support_body = support.add_component("Rigidbody")
        support_body.is_kinematic = True
        support.add_component("BoxCollider")

        body = simulation.scene.create_game_object("CollisionDoor")
        body.transform.position = Vector3(0.75, 3.0, 0.0)
        rigidbody = body.add_component("Rigidbody")
        rigidbody.use_gravity = False
        body.add_component("BoxCollider")
        hinge = body.add_component("HingeJoint")
        hinge.anchor = Vector3(-0.375, 0.0, 0.0)
        hinge.axis = Vector3(0.0, 0.0, 1.0)
        hinge.connected_body = support_body
        probe = body.add_component(CollisionProbe)

        simulation.frames(3)
        assert probe.events == []

        hinge.enable_collision = True
        simulation.frames(3)
        assert len(probe.events) == 1

    def test_disable_releases_and_reenable_recreates_world_constraint(self, simulation):
        body = simulation.scene.create_game_object("LifecycleHinge")
        body.transform.position = Vector3(1.0, 4.0, 0.0)
        rigidbody = body.add_component("Rigidbody")
        body.add_component("BoxCollider")
        hinge = body.add_component("HingeJoint")
        hinge.anchor = Vector3(-1.0, 0.0, 0.0)
        hinge.axis = Vector3(0.0, 0.0, 1.0)

        simulation.frames(30)
        hinge.enabled = False
        released_y = rigidbody.position.y
        simulation.frames(30)
        assert rigidbody.position.y < released_y - 0.5

        hinge.enabled = True
        recreated_anchor = rigidbody.position + _rotate_vector(
            rigidbody.rotation, Vector3(-1.0, 0.0, 0.0)
        )
        simulation.frames(30)
        held_anchor = rigidbody.position + _rotate_vector(
            rigidbody.rotation, Vector3(-1.0, 0.0, 0.0)
        )
        assert held_anchor.x == pytest.approx(recreated_anchor.x, abs=0.03)
        assert held_anchor.y == pytest.approx(recreated_anchor.y, abs=0.03)
        assert held_anchor.z == pytest.approx(recreated_anchor.z, abs=0.03)

    def test_destroy_and_play_stop_restore_do_not_retain_stale_constraint(self, scene, _physics_play):
        body = scene.create_game_object("RestoredHinge")
        body.transform.position = Vector3(1.0, 4.0, 0.0)
        body.add_component("Rigidbody")
        body.add_component("BoxCollider")
        hinge = body.add_component("HingeJoint")
        hinge.anchor = Vector3(-1.0, 0.0, 0.0)
        hinge.axis = Vector3(0.0, 0.0, 1.0)
        runtime = _physics_play.start()
        with _physics_play.scope():
            _physics_play.frames(2)
            runtime.destroy_game_object(runtime.find("RestoredHinge"))
            runtime.process_pending_destroys()
            _physics_play.frames(1)
            assert runtime.find("RestoredHinge") is None

        _physics_play.stop()
        assert scene.find("RestoredHinge").id == body.id
        resumed = _physics_play.start()
        with _physics_play.scope():
            _physics_play.frames(5)
            restored_hinge = resumed.find("RestoredHinge").get_component("HingeJoint")
            assert math.isfinite(restored_hinge.current_angle)

    @pytest.mark.parametrize(
        "attribute,value",
        [
            ("axis", Vector3(0.0, 0.0, 0.0)),
            ("minimum_angle", 1.0),
            ("maximum_angle", -1.0),
        ],
    )
    def test_hinge_rejects_invalid_configuration(self, scene, attribute, value):
        body = scene.create_game_object("InvalidHinge")
        body.add_component("Rigidbody")
        body.add_component("BoxCollider")
        hinge = body.add_component("HingeJoint")
        with pytest.raises((ValueError, TypeError)):
            setattr(hinge, attribute, value)


class TestSliderJoint:
    def test_world_slider_locks_rotation_and_all_but_authored_axis(self, simulation):
        plate = simulation.scene.create_game_object("PressurePlate")
        plate.transform.position = Vector3(0.0, 3.0, 0.0)
        rigidbody = plate.add_component("Rigidbody")
        rigidbody.angular_drag = 0.0
        plate.add_component("BoxCollider")
        slider = plate.add_component("SliderJoint")
        slider.axis = Vector3(0.0, 1.0, 0.0)
        slider.minimum_distance = -1.0
        slider.maximum_distance = 0.5

        rigidbody.add_force(Vector3(1000.0, 0.0, 700.0), ForceMode.Force)
        rigidbody.add_torque(Vector3(100.0, 200.0, 300.0), ForceMode.Force)
        simulation.frames(240)

        assert rigidbody.position.x == pytest.approx(0.0, abs=0.02)
        assert rigidbody.position.z == pytest.approx(0.0, abs=0.02)
        assert rigidbody.position.y == pytest.approx(2.0, abs=0.03)
        assert slider.current_position == pytest.approx(-1.0, abs=0.03)
        assert rigidbody.rotation.x == pytest.approx(0.0, abs=0.01)
        assert rigidbody.rotation.y == pytest.approx(0.0, abs=0.01)
        assert rigidbody.rotation.z == pytest.approx(0.0, abs=0.01)
        assert abs(rigidbody.rotation.w) == pytest.approx(1.0, abs=0.01)

    @pytest.mark.parametrize(
        "attribute,value",
        [
            ("axis", Vector3(0.0, 0.0, 0.0)),
            ("minimum_distance", 0.1),
            ("maximum_distance", -0.1),
        ],
    )
    def test_slider_rejects_invalid_configuration(self, scene, attribute, value):
        plate = scene.create_game_object("InvalidSlider")
        plate.add_component("Rigidbody")
        plate.add_component("BoxCollider")
        slider = plate.add_component("SliderJoint")
        with pytest.raises((ValueError, TypeError)):
            setattr(slider, attribute, value)


class TestPenetrationQuery:
    @pytest.mark.parametrize("shape_name", ["BoxCollider", "SphereCollider", "CapsuleCollider", "CylinderCollider"])
    def test_prediction_returns_separating_direction_without_moving_world(self, scene, shape_name):
        from infernux.physics import Physics as PublicPhysics

        a = scene.create_game_object("predicted shape")
        a.transform.position = Vector3(20, 4, 0)
        collider_a = a.add_component(shape_name)
        if shape_name == "BoxCollider":
            collider_a.size = Vector3(1, 2, 1)
        else:
            collider_a.radius = 0.5
            if shape_name != "SphereCollider":
                collider_a.height = 2
                collider_a.direction = 1
        b = scene.create_game_object("other sphere")
        collider_b = b.add_component("SphereCollider")
        collider_b.radius = 0.5
        Physics.sync_transforms()
        before_count = Physics.body_count
        before_hit = Physics.raycast(Vector3(20, 10, 0), Vector3(0, -1, 0), 20)
        assert before_hit is not None
        identity = quatf(0, 0, 0, 1)
        hit = PublicPhysics.compute_penetration(collider_a, (0, 0, 0), identity,
                                               collider_b, (0.75, 0, 0), identity)
        assert hit is not None
        assert hit.direction.x == pytest.approx(-1, abs=1e-3)
        assert hit.distance == pytest.approx(0.25, abs=2e-3)
        shifted = hit.direction * (hit.distance + 0.005)
        assert PublicPhysics.compute_penetration(collider_a, shifted, identity,
                                                collider_b, (0.75, 0, 0), identity) is None
        assert a.transform.position.x == 20
        assert Physics.body_count == before_count
        after_hit = Physics.raycast(Vector3(20, 10, 0), Vector3(0, -1, 0), 20)
        assert after_hit.distance == pytest.approx(before_hit.distance)
        assert PublicPhysics.compute_penetration(collider_a, (0, 0, 0), identity,
                                                collider_b, (3, 0, 0), identity) is None

    def test_center_signed_scale_rotation_and_disabled_compound_member(self, scene):
        from infernux.physics import Physics as PublicPhysics

        obj = scene.create_game_object("query compound member")
        obj.transform.local_scale = Vector3(-2, 1, 1)
        collider = obj.add_component("BoxCollider")
        collider.size = Vector3(1, 1, 1)
        collider.center = Vector3(0.5, 0, 0)
        sibling = obj.add_component("SphereCollider")
        sibling.center = Vector3(20, 0, 0)
        target = scene.create_game_object("target").add_component("SphereCollider")
        target.radius = 0.5
        target.is_trigger = True
        collider.enabled = False
        rotation = quatf(0, 0, 0.70710678, 0.70710678)
        hit = PublicPhysics.compute_penetration(collider, (0, 0, 0), rotation,
                                               target, (0, 0.25, 0), quatf(0, 0, 0, 1))
        assert hit.distance == pytest.approx(0.25, abs=1e-3)
        assert hit.direction.y == pytest.approx(-1, abs=1e-3)
        assert hit.point_b.y == pytest.approx(-0.25, abs=1e-3)
        assert collider.enabled is False

    @pytest.mark.parametrize("shape_name", ["CapsuleCollider", "CylinderCollider"])
    @pytest.mark.parametrize("axis", [0, 1, 2])
    def test_shape_axis_is_composed_with_predicted_rotation(self, scene, shape_name, axis):
        from infernux.physics import Physics as PublicPhysics

        collider = scene.create_game_object("axis query").add_component(shape_name)
        collider.radius = 0.5
        collider.height = 2
        collider.direction = axis
        target = scene.create_game_object("axis target").add_component("SphereCollider")
        target.radius = 0.5
        rotated_axis = [(0, 1, 0), (-1, 0, 0), (0, 0, 1)][axis]
        hit = PublicPhysics.compute_penetration(collider, (0, 0, 0), quatf(0, 0, 0.70710678, 0.70710678),
            target, tuple(x * 1.25 for x in rotated_axis), quatf(0, 0, 0, 1))
        assert hit.distance == pytest.approx(0.25, abs=2e-3)
        actual = (hit.direction.x, hit.direction.y, hit.direction.z)
        assert actual == pytest.approx(tuple(-x for x in rotated_axis), abs=2e-3)

    def test_invalid_pose_and_unsupported_mesh_are_not_no_hit(self, scene):
        from infernux.physics import Physics as PublicPhysics

        sphere = scene.create_game_object("sphere").add_component("SphereCollider")
        mesh = scene.create_game_object("uncooked mesh").add_component("MeshCollider")
        identity = quatf(0, 0, 0, 1)
        with pytest.raises(ValueError, match="non-zero quaternion"):
            PublicPhysics.compute_penetration(sphere, (0, 0, 0), quatf(0, 0, 0, 0), sphere, (1, 0, 0), identity)
        with pytest.raises(ValueError, match="finite"):
            PublicPhysics.compute_penetration(sphere, (float("nan"), 0, 0), identity, sphere, (1, 0, 0), identity)
        with pytest.raises(ValueError, match="convex = true"):
            PublicPhysics.compute_penetration(mesh, (0, 0, 0), identity, sphere, (1, 0, 0), identity)


class TestColliderRaycast:
    def test_targets_one_compound_member_without_world_filters(self, scene):
        obj = scene.create_game_object("filtered compound")
        obj.layer = 2  # IgnoreRaycast for ordinary world queries.
        sphere = obj.add_component("SphereCollider")
        sphere.radius = 0.5
        box = obj.add_component("BoxCollider")
        box.center = Vector3(3, 0, 0)
        box.size = Vector3(1, 2, 2)
        box.is_trigger = True
        Physics.sync_transforms()

        origin = Vector3(-2, 0, 0)
        direction = Vector3(1, 0, 0)
        assert Physics.raycast(origin, direction, 10) is None
        hit = box.raycast(origin, direction, 10)
        assert hit is not None
        assert hit.distance == pytest.approx(4.5, abs=1e-4)
        assert hit.point.x == pytest.approx(2.5, abs=1e-4)
        assert hit.normal.x == pytest.approx(-1, abs=1e-4)
        assert sphere.raycast(Vector3(1, 0, 0), direction, 10) is None

    def test_uses_current_world_pose_and_validates_the_ray(self, scene):
        obj = scene.create_game_object("rotated collider")
        obj.transform.position = Vector3(5, 2, 0)
        obj.transform.rotation = quatf(0, 0, 0.70710678, 0.70710678)
        box = obj.add_component("BoxCollider")
        box.size = Vector3(4, 2, 2)
        Physics.sync_transforms()

        hit = box.raycast(Vector3(5, -3, 0), Vector3(0, 1, 0), 10)
        assert hit is not None
        assert hit.point.y == pytest.approx(0, abs=1e-3)
        assert hit.normal.y == pytest.approx(-1, abs=1e-3)
        with pytest.raises(ValueError, match="direction"):
            box.raycast(Vector3(), Vector3(), 10)

    @pytest.mark.parametrize(
        ("shape_name", "expected_x"),
        [("BoxCollider", 6.0), ("SphereCollider", 6.0),
         ("CapsuleCollider", 5.5), ("CylinderCollider", 5.5)],
    )
    def test_closest_point_uses_primitive_geometry_and_preserves_interior_points(
            self, scene, shape_name, expected_x):
        obj = scene.create_game_object(f"closest {shape_name}")
        obj.transform.position = Vector3(5, 2, 0)
        collider = obj.add_component(shape_name)
        if shape_name == "BoxCollider":
            collider.size = Vector3(2, 2, 2)
        elif shape_name == "SphereCollider":
            collider.radius = 1
        else:
            collider.radius = 0.5
            collider.height = 2
            collider.direction = 1
        Physics.sync_transforms()

        outside = collider.closest_point(Vector3(8, 2, 0))
        assert outside.x == pytest.approx(expected_x, abs=2e-3)
        assert outside.y == pytest.approx(2, abs=2e-3)
        inside = collider.closest_point(Vector3(5, 2.1, 0))
        assert (inside.x, inside.y, inside.z) == pytest.approx((5, 2.1, 0), abs=1e-6)

    def test_closest_point_ignores_an_overlapping_compound_sibling(self, scene):
        obj = scene.create_game_object("closest compound")
        sphere = obj.add_component("SphereCollider")
        sphere.radius = 1
        box = obj.add_component("BoxCollider")
        box.center = Vector3(3, 0, 0)
        box.size = Vector3(1, 2, 2)
        Physics.sync_transforms()

        closest = box.closest_point(Vector3(0, 0, 0))
        assert closest.x == pytest.approx(2.5, abs=2e-3)
        assert closest.y == pytest.approx(0, abs=2e-3)
        assert closest.z == pytest.approx(0, abs=2e-3)

    def test_closest_point_supports_cooked_convex_mesh(self, scene):
        obj = scene.create_primitive(PrimitiveType.Cube, "closest convex mesh")
        mesh = obj.add_component("MeshCollider")
        mesh.convex = True
        Physics.sync_transforms()

        closest = mesh.closest_point(Vector3(3, 0, 0))
        assert closest.x == pytest.approx(0.5, abs=2e-3)
        assert closest.y == pytest.approx(0, abs=2e-3)
        assert closest.z == pytest.approx(0, abs=2e-3)

        inside = mesh.closest_point(Vector3(0.1, 0, 0))
        assert (inside.x, inside.y, inside.z) == pytest.approx((0.1, 0, 0), abs=1e-6)

    @pytest.mark.parametrize("scale, angle, position", [
        ((1, 1, 1), 0.0, (0, 0, 0)),
        ((-2, .5, 3), math.pi / 4, (3, 2, -1)),
    ], ids=["plain", "mirrored_scaled_rotated"])
    def test_closest_point_supports_ready_static_non_convex_mesh(self, scene, scale, angle, position):
        import numpy as np

        obj = scene.create_primitive(PrimitiveType.Cube, "closest triangle mesh")
        obj.transform.position = Vector3(*position)
        obj.transform.local_scale = Vector3(*scale)
        obj.transform.rotation = quatf(0, 0, math.sin(angle / 2), math.cos(angle / 2))
        mesh = obj.add_component("MeshCollider")

        def world(point):
            scaled = Vector3(*(point[index] * scale[index] for index in range(3)))
            return obj.transform.position + _rotate_vector(obj.transform.rotation, scaled)

        def check(point, expected, tolerance):
            closest = mesh.closest_point(world(point))
            assert tuple(closest) == pytest.approx(tuple(world(expected)), abs=tolerance)

        assert mesh.convex is False
        Physics.sync_transforms()

        check((3, 0, 0), (.5, 0, 0), 2e-2)
        for point in ((.1, 0, 0), (0, 0, 0), (0, .25, 0)):
            check(point, point, 1e-6)
        check((.5, 0, 0), (.5, 0, 0), 2e-5)
        check((.5, .6, 0), (.5, .5, 0), 2e-2)
        check((.5, .5, .5), (.5, .5, .5), 2e-5)

        # Opening the bottom keeps the upward ray crossing the top. Such an
        # open surface has no solid interior, even when ray parity is odd.
        vertices = np.array([
            [-.5, -.5, -.5], [.5, -.5, -.5], [.5, -.5, .5], [-.5, -.5, .5],
            [-.5, .5, -.5], [.5, .5, -.5], [.5, .5, .5], [-.5, .5, .5],
        ], dtype=np.float32)
        indices = np.array([
            4, 7, 6, 4, 6, 5,
            0, 4, 5, 0, 5, 1,
            1, 5, 6, 1, 6, 2,
            2, 6, 7, 2, 7, 3,
            3, 7, 4, 3, 4, 0,
        ], dtype=np.uint32)
        renderer = obj.get_component("MeshRenderer")
        renderer.set_inline_mesh_data(vertices, np.tile([0, 1, 0], (8, 1)).astype(np.float32),
                                      np.zeros((8, 2), dtype=np.float32), indices)
        mesh.recook()
        Physics.sync_transforms()
        check((.4, 0, 0), (.5, 0, 0), 2e-2)

    def test_kinematic_non_convex_mesh_query_follows_published_transform(self, scene):
        import numpy as np

        from infernux.physics import Physics as PublicPhysics

        obj = scene.create_game_object("kinematic triangle mesh")
        renderer = obj.add_component("MeshRenderer")
        positions = np.array(
            [[-1, 0, -1], [-1, 0, 1], [1, 0, -1], [1, 0, 1]], dtype=np.float32
        )
        normals = np.tile([0, 1, 0], (4, 1)).astype(np.float32)
        uvs = np.zeros((4, 2), dtype=np.float32)
        indices = np.array([0, 1, 2, 2, 1, 3], dtype=np.uint32)
        renderer.set_inline_mesh_data(positions, normals, uvs, indices)
        body = obj.add_component("Rigidbody")
        body.is_kinematic = True
        mesh = obj.add_component("MeshCollider")
        assert mesh.convex is False
        Physics.sync_transforms()
        initial_collision_revision = int(mesh.collision_geometry_revision)
        assert initial_collision_revision > 0

        first = PublicPhysics.raycast(Vector3(0, 5, 0), Vector3(0, -1, 0), 20)
        assert first is not None
        assert first.point.y == pytest.approx(0.0, abs=1e-3)

        obj.transform.position = Vector3(0, 2, 0)
        Physics.sync_transforms()
        moved = PublicPhysics.raycast(Vector3(0, 5, 0), Vector3(0, -1, 0), 20)
        assert moved is not None
        assert moved.point.y == pytest.approx(2.0, abs=1e-3)

        # A visual mesh mutation is not a collision mutation until the author
        # explicitly publishes a new immutable cooking generation.
        positions[:, 1] = 1.0
        renderer.set_inline_mesh_data(positions, normals, uvs, indices)
        # Worker completion is not publication.  Until the owner reaches an
        # explicit physics barrier the previously published geometry remains
        # the authoritative query generation.
        assert int(mesh.collision_geometry_revision) == initial_collision_revision
        Physics.sync_transforms()
        unchanged = PublicPhysics.raycast(Vector3(0, 5, 0), Vector3(0, -1, 0), 20)
        assert unchanged is not None
        assert unchanged.point.y == pytest.approx(2.0, abs=1e-3)
        mesh.recook()
        Physics.sync_transforms()
        assert int(mesh.collision_geometry_revision) > initial_collision_revision
        recooked = PublicPhysics.raycast(Vector3(0, 5, 0), Vector3(0, -1, 0), 20)
        assert recooked is not None
        assert recooked.point.y == pytest.approx(3.0, abs=1e-3)

    def test_compute_penetration_supports_ready_convex_mesh(self, scene):
        mesh_object = scene.create_primitive(PrimitiveType.Cube, "penetration convex mesh")
        mesh = mesh_object.add_component("MeshCollider")
        mesh.convex = True

        other = scene.create_game_object("penetration box")
        other.transform.position = Vector3(0.75, 0, 0)
        box = other.add_component("BoxCollider")
        box.size = Vector3(1, 1, 1)
        Physics.sync_transforms()

        hit = Physics.compute_penetration(
            mesh, mesh_object.transform.position, mesh_object.transform.rotation,
            box, other.transform.position, other.transform.rotation,
        )
        assert hit is not None
        assert hit.distance > 0.0
        assert hit.direction.x < -0.9

        other.transform.position = Vector3(3, 0, 0)
        Physics.sync_transforms()
        assert Physics.compute_penetration(
            mesh, mesh_object.transform.position, mesh_object.transform.rotation,
            box, other.transform.position, other.transform.rotation,
        ) is None


class TestRigidbodyStateBatch:
    @pytest.mark.parametrize("substeps", [1, 2])
    def test_gpu_contact_report_growth_preserves_each_pair(self, scene, _physics_play, monkeypatch, substeps):
        monkeypatch.setattr(EngineConfig.get(), "physics_collision_steps", substeps)
        scene._set_authoring_physics_backend(PhysicsBackend.GPU)
        _make_ground(scene).get_component("BoxCollider").is_trigger = True
        # More than the initial 64 report slots, with one stationary trigger pair per sphere.
        for index in range(80):
            ball, body = _make_ball(scene, pos=Vector3(2 * (index % 10), 0.9, 2 * (index // 10)))
            ball.name = f"Probe{index}"
            body.use_gravity = False
        runtime = _physics_play.start()
        with _physics_play.scope():
            dt = SceneManager.instance().get_fixed_time_step()
            ground = runtime.find("Ground").get_component("BoxCollider").component_id
            expected = {
                tuple(sorted((ground, runtime.find(f"Probe{i}").get_component("SphereCollider").component_id)))
                for i in range(80)
            }
            PublicPhysics.set_contact_event_stream_enabled(True, include_triggers=True)
        try:
            for step, event_type in ((1, 3), (2, 4)):
                _physics_play.frames(1, dt)
                with _physics_play.scope():
                    events = PublicPhysics.get_contact_events()
                assert events["fixed_step_index"] == step
                pairs = events["collider_ids"][events["type"] == event_type]
                assert len(pairs) == len(expected)
                assert {tuple(sorted(pair)) for pair in pairs.tolist()} == expected
            # A body joining away from the contacts rebuilds the numerical
            # layout. All 80 trigger pairs should fit on its first transfer.
            with _physics_play.scope():
                _, extra = _make_ball(runtime, pos=Vector3(0, 20, 0))
                extra.use_gravity = False
                SceneManager.instance().get_physics_readback_stats(reset=True)
            _physics_play.frames(1, dt)
            with _physics_play.scope():
                events = PublicPhysics.get_contact_events()
                reads = SceneManager.instance().get_physics_readback_stats(reset=True)
            assert events["fixed_step_index"] == 3
            assert {tuple(sorted(pair)) for pair in events["collider_ids"].tolist()} == expected
            overflow = next(row for row in reads if row["purpose"] == "contact_reports_overflow")
            assert overflow["standalone_packets"] == 0
            # A complete receipt must consume the extra allowance for the rebuild,
            # even when several substeps share the inline stream.
            rebuilt = next(row for row in reads if row["purpose"] == "contact_reports_inline")
            _physics_play.frames(1, dt)
            with _physics_play.scope():
                reads = SceneManager.instance().get_physics_readback_stats(reset=True)
                events = PublicPhysics.get_contact_events()
            assert {tuple(sorted(pair)) for pair in events["collider_ids"].tolist()} == expected
            steady = next(row for row in reads if row["purpose"] == "contact_reports_inline")
            assert steady["transfer_bytes"] < rebuilt["transfer_bytes"]
            assert next(row for row in reads if row["purpose"] == "contact_reports_overflow")["standalone_packets"] == 0
        finally:
            with _physics_play.scope():
                PublicPhysics.set_contact_event_stream_enabled(False)

    @pytest.mark.parametrize("backend", [PhysicsBackend.CPU, PhysicsBackend.GPU], ids=["cpu_scene", "gpu_scene"])
    def test_contact_stream_publishes_resolved_geometry_for_custom_solvers(self, scene, _physics_play, backend):
        import numpy as np

        scene._set_authoring_physics_backend(backend)
        _make_ground(scene)
        _, ball = _make_ball(scene, pos=Vector3(0, 0.9, 0), radius=0.5)
        ball.use_gravity = False
        runtime = _physics_play.start()
        with _physics_play.scope():
            fixed_dt = SceneManager.instance().get_fixed_time_step()
            PublicPhysics.set_contact_event_stream_enabled(True)
        try:
            _physics_play.frames(1, fixed_dt)
            with _physics_play.scope():
                events = PublicPhysics.get_contact_events()
                moving = PublicPhysics.get_contact_events(min_relative_speed=0.5)
                mask = np.linalg.norm(events["relative_velocity"].astype(np.float64), axis=1) >= 0.5
                assert moving.keys() == events.keys()
                for key, column in events.items():
                    if isinstance(column, np.ndarray):
                        np.testing.assert_array_equal(moving[key], column[mask])
                    else:
                        assert moving[key] == column
                with pytest.raises(ValueError, match="min_relative_speed"):
                    PublicPhysics.get_contact_events(min_relative_speed=-1.0)
                np.testing.assert_array_equal(PublicPhysics.get_contact_events()["type"], events["type"])
                runtime.find("Ball").transform.position = Vector3(0, 3, 0)
            _physics_play.frames(1, fixed_dt)
            with _physics_play.scope():
                separated = PublicPhysics.get_contact_events()
        finally:
            with _physics_play.scope():
                PublicPhysics.set_contact_event_stream_enabled(False)

        assert events["world_id"] == separated["world_id"] == runtime._runtime_world_id
        assert events["simulation_epoch"] == separated["simulation_epoch"]
        assert events["fixed_step_index"] == 1 and separated["fixed_step_index"] == 2
        assert events["type"].dtype == np.uint8
        assert events["body_ids"].dtype == np.uint32
        assert events["body_ids"].shape[1] == 2
        assert events["contact_point"].shape[1] == 3
        assert events["contact_normal"].shape[1] == 3
        assert events["relative_velocity"].shape[1] == 3
        assert events["type"].size > 0
        assert np.all(np.isfinite(events["contact_point"]))
        assert np.all(np.isfinite(events["contact_normal"]))
        assert np.all(events["body_ids"] != np.uint32(0xFFFFFFFF))
        assert events["contact_separation"].dtype == np.float32
        entered = events["contact_separation"][events["type"] == 0]
        assert entered.size == 1 and entered[0] == pytest.approx(-0.1, abs=0.002)
        exited = separated["contact_separation"][separated["type"] == 2]
        assert exited.size == 1 and np.isnan(exited[0])

    def test_contact_impulse_stream_publishes_actual_solver_impulses(self, simulation):
        """Expose the solved Jolt lambda without making custom solvers guess it."""
        import numpy as np
        from infernux.physics import Physics as PublicPhysics

        _make_ground(simulation.scene)
        _, ball = _make_ball(simulation.scene, pos=Vector3(0, 2, 0), radius=0.5)
        sm = SceneManager.instance()
        PublicPhysics.set_contact_impulse_stream_enabled(True)
        try:
            simulation.frames(40, sm.get_fixed_time_step())
            impulses = PublicPhysics.get_contact_impulses()
        finally:
            PublicPhysics.set_contact_impulse_stream_enabled(False)

        assert set(impulses) == {"world_id", "simulation_epoch", "fixed_step_index", "collider_ids",
                                 "collider_generations", "substep", "feature", "point_index", "body_ids",
                                 "sub_shape_ids", "contact_point", "contact_normal", "impulse"}
        assert impulses["fixed_step_index"] == sm.published_fixed_step_index
        assert impulses["simulation_epoch"] == sm.simulation_epoch
        assert impulses["world_id"] == simulation.scene._runtime_world_id
        assert impulses["body_ids"].dtype == np.uint32
        assert impulses["body_ids"].shape[1] == 2
        assert impulses["sub_shape_ids"].dtype == np.uint32
        assert impulses["sub_shape_ids"].shape[1] == 2
        assert impulses["contact_point"].shape[1] == 3
        assert impulses["contact_normal"].shape[1] == 3
        assert impulses["impulse"].shape[1] == 3
        assert impulses["body_ids"].shape[0] > 0
        assert np.all(np.isfinite(impulses["contact_point"]))
        assert np.all(np.isfinite(impulses["contact_normal"]))
        assert np.all(np.isfinite(impulses["impulse"]))
        assert np.any(np.linalg.norm(impulses["impulse"], axis=1) > 0.0)
    def test_box_descriptors_are_flattened_and_reuse_capacity(self, simulation):
        import infernux as inx
        import numpy as np
        from infernux.physics import Physics as PublicPhysics

        box_object = simulation.scene.create_game_object("box descriptor")
        box_object.transform.position = Vector3(3, 4, 5)
        box_object.transform.local_scale = Vector3(2, 3, 4)
        box_object.transform.rotation = quatf(0, 0, 0.70710678, 0.70710678)
        box_body = box_object.add_component("Rigidbody")
        box_body.use_gravity = False
        box = box_object.add_component("BoxCollider")
        box.center = Vector3(0.5, 0, 0)
        box.size = Vector3(1, 2, 3)
        sphere_body = _make_ball(simulation.scene, pos=Vector3(8, 4, 0))[1]
        manager = SceneManager.instance()
        simulation.frames(1, manager.get_fixed_time_step())

        created = PublicPhysics.get_rigidbody_box_states([box_body, sphere_body])
        assert created["count"] == 1
        assert created["body_index"].tolist() == [0]
        np.testing.assert_allclose(created["center"], [[3, 5, 5]], atol=1e-5)
        np.testing.assert_allclose(created["half_extents"], [[1, 3, 6]], atol=1e-5)
        np.testing.assert_allclose(created["rotation"], [[0, 0, np.sqrt(0.5), np.sqrt(0.5)]], atol=1e-5)

        out = {
            "body_index": inx.buffer(shape=4, dtype=np.int32, device="cpu"),
            "center": inx.buffer(shape=4, dtype=inx.vector3, device="cpu"),
            "rotation": inx.buffer(shape=4, dtype=inx.vector4, device="cpu"),
            "half_extents": inx.buffer(shape=4, dtype=inx.vector3, device="cpu"),
            "friction": inx.buffer(shape=4, dtype=np.float32, device="cpu"),
            "bounciness": inx.buffer(shape=4, dtype=np.float32, device="cpu"),
        }
        assert PublicPhysics.get_rigidbody_box_states([box_body, sphere_body], out=out) is out
        assert out["count"] == 1
        assert out["body_index"][0] == 0
        np.testing.assert_allclose(out["half_extents"].numpy()[0], [1, 3, 6])

    def test_broadphase_bounds_query_returns_only_nearby_rigidbodies(self, simulation):
        from infernux.physics import Physics as PublicPhysics

        nearby = [_make_ball(simulation.scene, pos=Vector3(index * 1.5, 2, 0))[1] for index in range(3)]
        for index in range(128):
            _make_ball(simulation.scene, pos=Vector3(1000 + index * 3, 2, 0))
        static = simulation.scene.create_game_object("near static collider")
        static.transform.position = Vector3(0, 2, 0)
        static.add_component("BoxCollider")
        manager = SceneManager.instance()
        simulation.frames(1, manager.get_fixed_time_step())

        candidates = PublicPhysics.query_rigidbodies_in_bounds((-1, 0, -2), (5, 4, 2))
        assert {body.component_id for body in candidates} == {body.component_id for body in nearby}
        assert PublicPhysics.query_rigidbodies_in_bounds((900, 0, -2), (999, 4, 2)) == []

    def test_broadphase_bounds_query_rejects_inverted_bounds(self, scene):
        from infernux.physics import Physics as PublicPhysics

        with pytest.raises(ValueError, match="minimum must not exceed maximum"):
            PublicPhysics.query_rigidbodies_in_bounds((1, 0, 0), (0, 1, 1))

    def test_changing_contact_subsets_preserve_body_order_and_live_edits(self, simulation):
        import numpy as np
        from infernux.physics import Physics as PublicPhysics

        bodies = [_make_ball(simulation.scene, pos=Vector3(i * 3, 4, 0))[1] for i in range(4)]
        for body in bodies:
            body.use_gravity = False
        simulation.fixed()
        fields = ("position", "linear_velocity")
        selection = PublicPhysics.prepare_rigidbody_states(bodies, fields=fields)
        simulation.fixed()
        snapshot = PublicPhysics.get_rigidbody_states(selection)
        for order in ([3, 1], [2, 0, 2], [3, 1], [3, 1]):
            rows = PublicPhysics.get_rigidbody_states([bodies[i] for i in order], fields=fields)
            for name in fields:
                np.testing.assert_array_equal(rows[name], snapshot[name][order])
        bodies[1].velocity = Vector3(4, 0, 0)
        edited = PublicPhysics.get_rigidbody_states([bodies[3], bodies[1]], fields=fields)
        np.testing.assert_array_equal(edited["linear_velocity"][:, 0], [0, 4])

    def test_reuses_engine_cpu_buffers_for_snapshot_and_feedback(self, simulation):
        import infernux as inx
        import numpy as np
        from infernux.physics import Physics as PublicPhysics

        bodies = [_make_ball(simulation.scene, pos=Vector3(index * 2, 4, 0), mass=2)[1]
                  for index in range(3)]
        for body in bodies:
            body.use_gravity = False

        simulation.fixed()
        capacity = 8
        state = {
            "position": inx.buffer(shape=capacity, dtype=inx.vector3, device="cpu"),
            "rotation": inx.buffer(shape=capacity, dtype=inx.vector4, device="cpu"),
            "center_of_mass": inx.buffer(shape=capacity, dtype=inx.vector3, device="cpu"),
            "linear_velocity": inx.buffer(shape=capacity, dtype=inx.vector3, device="cpu"),
            "angular_velocity": inx.buffer(shape=capacity, dtype=inx.vector3, device="cpu"),
            "inverse_mass": inx.buffer(shape=capacity, dtype=inx.vector3, device="cpu"),
            "inverse_inertia": inx.buffer(shape=(capacity, 3, 3), dtype=np.float32, device="cpu"),
        }
        assert PublicPhysics.get_rigidbody_states(bodies, out=state) is state
        np.testing.assert_allclose(state["position"].numpy()[:3], [[0, 4, 0], [2, 4, 0], [4, 4, 0]])

        linear = inx.buffer(shape=3, dtype=inx.vector3, device="cpu",
                            data=np.full((3, 3), 0.25, np.float32))
        angular = inx.buffer(shape=3, dtype=inx.vector3, device="cpu")
        PublicPhysics.apply_rigidbody_impulses(bodies, linear, angular)
        PublicPhysics.get_rigidbody_states(bodies, out=state)
        np.testing.assert_allclose(state["linear_velocity"].numpy()[:3], np.full((3, 3), 0.125), atol=1e-6)


    def test_array_physics_batches_do_not_import_tensor_runtime(self, simulation, monkeypatch):
        import builtins
        import numpy as np
        from infernux.physics import Physics as PublicPhysics

        bodies = [_make_ball(simulation.scene, pos=Vector3(0, 4, 0))[1]]
        simulation.fixed()
        original = builtins.__import__

        def check_import(name, *args, **kwargs):
            assert not name.startswith("infernux.nn"), name
            return original(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", check_import)
        fields = ("position",)
        out = {"position": np.empty((1, 3), np.float32)}
        PublicPhysics.get_rigidbody_states(bodies, out, fields=fields)
        expected = out["position"].copy()
        out["position"].fill(np.nan)
        prepared = PublicPhysics.prepare_rigidbody_states(bodies, fields=fields)
        PublicPhysics.get_rigidbody_states(prepared, out)
        np.testing.assert_array_equal(out["position"], expected)
        zeros = np.zeros_like(expected)
        PublicPhysics.apply_rigidbody_impulses(bodies, zeros, zeros)

    def test_snapshot_keeps_cpu_tensor_and_buffer_storage(self, simulation):
        import numpy as np
        from infernux import buffer
        from infernux.nn._tensor import zeros
        from infernux.physics import Physics as PublicPhysics

        bodies = [_make_ball(simulation.scene, pos=Vector3(0, 4, 0))[1]]
        simulation.fixed()
        fields = ("position",)
        expected = PublicPhysics.get_rigidbody_states(bodies, fields=fields)["position"]
        for storage in (zeros(1, 3), buffer(np.zeros_like(expected), device="cpu")):
            out = {"position": storage}
            assert PublicPhysics.get_rigidbody_states(bodies, out, fields=fields) is out
            np.testing.assert_array_equal(storage.numpy(), expected)

    def test_aggregated_impulse_batch_and_boundary_validation(self, simulation):
        import numpy as np
        from infernux.physics import Physics as PublicPhysics

        bodies = [_make_ball(simulation.scene, pos=Vector3(i * 3, 4, 0), mass=2 + i * 2)[1]
                  for i in range(2)]
        for rb in bodies:
            rb.use_gravity = False
        sm = SceneManager.instance()
        simulation.fixed()
        impulse = np.array([[0.2, 0.4, 0.6], [-0.1, 0.3, 0.5]], dtype=np.float32)
        torque = np.array([[0.1, -0.2, 0.3], [0.2, 0.1, -0.1]], dtype=np.float32)
        before = PublicPhysics.get_rigidbody_states(bodies)
        with pytest.raises(ValueError):
            PublicPhysics.apply_rigidbody_impulses(bodies, impulse[:1], torque)
        with pytest.raises(TypeError):
            PublicPhysics.apply_rigidbody_impulses(bodies, impulse.astype(np.float64), torque)
        invalid = torque.copy()
        invalid[1, 1] = np.nan
        with pytest.raises(ValueError):
            PublicPhysics.apply_rigidbody_impulses(bodies, impulse, invalid)
        np.testing.assert_array_equal(PublicPhysics.get_rigidbody_states(bodies)["linear_velocity"], 0)
        PublicPhysics.apply_rigidbody_impulses(bodies, impulse, torque)
        after = PublicPhysics.get_rigidbody_states(bodies)
        np.testing.assert_allclose(after["linear_velocity"], before["inverse_mass"] * impulse, atol=1e-6)
        np.testing.assert_allclose(after["angular_velocity"],
                                   np.einsum("nij,nj->ni", before["inverse_inertia"], torque), atol=1e-6)
        simulation.frames(1, sm.get_fixed_time_step())
        assert all(rb.velocity.y > 0 for rb in bodies)

    @pytest.mark.parametrize("constraints", [0,
        int(RigidbodyConstraints.FreezePositionX) | int(RigidbodyConstraints.FreezeRotationY)])
    def test_snapshot_predicts_actual_off_center_impulse(self, simulation, constraints):
        import numpy as np
        from infernux.physics import Physics as PublicPhysics

        obj = simulation.scene.create_game_object("rotated body snapshot")
        obj.transform.position = Vector3(3, 4, 5)
        obj.transform.rotation = quatf(0.38268343, 0, 0, 0.92387953)
        rb = obj.add_component("Rigidbody")
        rb.mass = 2
        rb.use_gravity = False
        rb.constraints = int(constraints)
        collider = obj.add_component("BoxCollider")
        collider.size = Vector3(1, 2, 3)
        collider.center = Vector3(0.5, 0, 0)
        simulation.fixed()
        state = PublicPhysics.get_rigidbody_states([rb])
        assert set(state) == {"position", "rotation", "center_of_mass", "linear_velocity",
                              "angular_velocity", "inverse_mass", "inverse_inertia"}
        for array in state.values():
            assert array.dtype == np.float32 and array.flags.c_contiguous
        np.testing.assert_allclose(state["position"], [[3, 4, 5]], atol=1e-5)
        np.testing.assert_allclose(state["center_of_mass"], [[3.5, 4, 5]], atol=1e-5)
        expected_mass = [[0 if constraints else 0.5, 0.5, 0.5]]
        np.testing.assert_allclose(state["inverse_mass"], expected_mass)
        # Local inverse inertia of a 2 kg box, rotated 45 degrees about X.
        diagonal = 6 / np.array([13, 10, 5], dtype=np.float64)
        c = np.sqrt(0.5)
        rotation = np.array([[1, 0, 0], [0, c, -c], [0, c, c]])
        expected_inertia = rotation @ np.diag(diagonal) @ rotation.T
        if constraints:
            expected_inertia[1, :] = expected_inertia[:, 1] = 0
        np.testing.assert_allclose(state["inverse_inertia"][0], expected_inertia, atol=1e-5)
        impulse = np.array([0.2, -0.3, 0.4], dtype=np.float32)
        offset = np.array([0.4, 0.1, -0.2], dtype=np.float32)
        point = state["center_of_mass"][0] + offset
        rb.add_force_at_position(Vector3(*impulse), Vector3(*point), ForceMode.Impulse)
        after = PublicPhysics.get_rigidbody_states([rb])
        np.testing.assert_allclose(after["linear_velocity"][0], state["inverse_mass"][0] * impulse, atol=1e-5)
        np.testing.assert_allclose(after["angular_velocity"][0],
                                   state["inverse_inertia"][0] @ np.cross(offset, impulse), atol=1e-5)
        np.testing.assert_array_equal(state["linear_velocity"], 0)  # Owned snapshot, not live storage.

    def test_kinematic_and_empty_batches(self, simulation):
        import numpy as np
        from infernux.physics import Physics as PublicPhysics

        _, rb = _make_ball(simulation.scene)
        rb.is_kinematic = True
        rb.velocity = Vector3(1, 2, 3)
        simulation.fixed()
        state = PublicPhysics.get_rigidbody_states([rb])
        np.testing.assert_array_equal(state["inverse_mass"], 0)
        np.testing.assert_array_equal(state["inverse_inertia"], 0)
        np.testing.assert_allclose(state["linear_velocity"], [[1, 2, 3]])
        empty = PublicPhysics.get_rigidbody_states([])
        assert empty["position"].shape == (0, 3)
        assert empty["rotation"].shape == (0, 4)
        assert empty["inverse_inertia"].shape == (0, 3, 3)

    def test_unpublished_body_has_no_synthetic_physics_state(self, scene, _physics_play):
        import numpy as np

        rb = scene.create_game_object("no collider").add_component("Rigidbody")
        with pytest.raises(ValueError, match="registered Rigidbody identities"):
            PublicPhysics.get_rigidbody_states([rb])
        rb.use_gravity = False
        _make_ball(scene)[1].use_gravity = False
        runtime = _physics_play.start()
        with _physics_play.scope():
            _physics_play.frames(1, SceneManager.instance().get_fixed_time_step())
            bodies = [runtime.find(name).get_component("Rigidbody") for name in ("Ball", "no collider")]
            PublicPhysics.apply_rigidbody_impulses(bodies, np.ones((2, 3), np.float32), np.zeros((2, 3), np.float32))
            np.testing.assert_array_equal(PublicPhysics.get_rigidbody_states(bodies)["linear_velocity"], 1)

    def test_zero_feedback_preserves_sleep_and_kinematics_ignore_impulses(self, simulation):
        import numpy as np
        from infernux.physics import Physics as PublicPhysics

        _, dynamic = _make_ball(simulation.scene, pos=Vector3(0, 4, 0))
        _, kinematic = _make_ball(simulation.scene, pos=Vector3(4, 4, 0))
        kinematic.is_kinematic = True
        dynamic.use_gravity = False
        simulation.fixed()
        dynamic.sleep()
        kinematic.velocity = Vector3(1, 0, 0)
        impulses = np.array([[0, 0, 0], [1, 1, 1]], np.float32)
        PublicPhysics.apply_rigidbody_impulses([dynamic, kinematic], impulses, impulses)
        assert dynamic.is_sleeping()
        np.testing.assert_array_equal(PublicPhysics.get_rigidbody_states([kinematic])["linear_velocity"], [[1, 0, 0]])
        empty = np.empty((0, 3), np.float32)
        PublicPhysics.apply_rigidbody_impulses([], empty, empty)


class TestPointVelocity:
    def test_off_center_feedback_impulse_changes_linear_and_angular_motion(self, simulation):
        _, rb = _make_ball(simulation.scene, pos=Vector3(3, 4, 5), mass=2, radius=0.5)
        rb.use_gravity = False
        rb.drag = rb.angular_drag = 0
        sm = SceneManager.instance()
        simulation.fixed()
        center = rb.world_center_of_mass
        point = Vector3(center.x + 0.5, center.y, center.z)
        rb.add_force_at_position(Vector3(0, 0, 1), point, ForceMode.Impulse)
        # A published Jolt body receives an impulse immediately, exactly once.
        # The coupling solver must therefore submit at its chosen fixed boundary.
        assert rb.velocity.z == pytest.approx(0.5, abs=1e-4)
        simulation.frames(1, sm.get_fixed_time_step())
        assert rb.velocity.z == pytest.approx(0.5, abs=1e-4)
        # Sphere inertia = 2/5 * mass * radius^2 = 0.2 kg m^2.
        assert rb.angular_velocity.y == pytest.approx(-2.5, abs=1e-4)
        center = rb.world_center_of_mass
        velocity = rb.get_point_velocity(Vector3(center.x + 0.5, center.y, center.z))
        assert velocity.z == pytest.approx(1.75, abs=1e-4)
        simulation.frames(1, sm.get_fixed_time_step())
        assert rb.velocity.z == pytest.approx(0.5, abs=1e-4)
        assert rb.angular_velocity.y == pytest.approx(-2.5, abs=1e-4)

    def test_world_points_include_rotation_about_offset_center_of_mass(self, simulation):
        import numpy as np

        ball, rb = _make_ball(simulation.scene, pos=Vector3(3, 4, 5))
        rb.use_gravity = False
        ball.get_component("SphereCollider").center = Vector3(0.5, 0, 0)
        rb.velocity = Vector3(1, 2, 3)
        rb.angular_velocity = Vector3(0, 0, 2)
        center = rb.world_center_of_mass
        point = Vector3(center.x + 1, center.y, center.z)
        velocity = rb.get_point_velocity(point)
        assert (velocity.x, velocity.y, velocity.z) == pytest.approx((1, 4, 3))

        points = np.array([[center.x, center.y, center.z],
                           [point.x, point.y, point.z]], dtype=np.float32)
        output = np.empty_like(points)
        assert rb.get_point_velocities(points, output) is output
        np.testing.assert_allclose(output, [[1, 2, 3], [1, 4, 3]])
        assert rb.get_point_velocities(points, points) is points
        np.testing.assert_allclose(points, output)

    def test_batch_uses_caller_owned_numpy_output(self, simulation):
        import numpy as np

        _, rb = _make_ball(simulation.scene)
        points = np.zeros((2, 3), dtype=np.float32)
        output = np.full_like(points, 17)
        with pytest.raises(ValueError):
            rb.get_point_velocities(points, output[:1])
        with pytest.raises(TypeError):
            rb.get_point_velocities(points.astype(np.float64), output)
        points[1, 0] = np.nan
        with pytest.raises(ValueError):
            rb.get_point_velocities(points, output)
        np.testing.assert_array_equal(output, 17)
        points[1, 0] = 0
        output.flags.writeable = False
        with pytest.raises(ValueError):
            rb.get_point_velocities(points, output)
        storage = np.zeros((3, 3), dtype=np.float32)
        with pytest.raises(ValueError):
            rb.get_point_velocities(storage[:2], storage[1:])
        empty = np.empty((0, 3), dtype=np.float32)
        assert rb.get_point_velocities(empty, empty) is empty


class TestGravity:
    def test_player_style_scene_rebuild_preserves_static_collisions(self, scene, _physics_play):
        """A full scene document rebuild must still publish its static colliders in Play."""
        Physics.set_gravity(Vector3(0, -9.81, 0))
        _make_ground(scene)
        _make_ball(scene, pos=Vector3(0, 4, 0))
        transaction = SceneDocumentTransaction(scene, document=scene.serialize_document())
        assert transaction.run_to_completion()

        runtime = _physics_play.start()
        with _physics_play.scope():
            _physics_play.frames(180)
            assert runtime.find("Ball").transform.position.y > 0.9

    def test_no_gravity_ball_stays(self, simulation):
        """With gravity off a dynamic body should not fall."""
        _make_ground(simulation.scene)
        ball, rb = _make_ball(simulation.scene, pos=Vector3(0, 10, 0))
        rb.use_gravity = False

        y0 = ball.transform.position.y
        simulation.frames(30)
        y1 = ball.transform.position.y

        assert y1 == pytest.approx(y0, abs=0.1)


class TestRigidbodyPose:
    def test_velocity_set_before_deferred_body_creation_is_applied(self, simulation):
        Physics.set_gravity(Vector3(0, 0, 0))
        _, rb = _make_ball(simulation.scene, pos=Vector3(0, 5, 0))
        rb.velocity = Vector3(2, 3, 4)
        rb.angular_velocity = Vector3(0.25, 0.5, 0.75)

        simulation.frames(1)

        assert tuple(rb.velocity) == pytest.approx((2, 3, 4))
        assert tuple(rb.angular_velocity) == pytest.approx((0.25, 0.5, 0.75), abs=0.001)

    def test_pose_assignment_preserves_velocity(self, simulation):
        Physics.set_gravity(Vector3(0, 0, 0))
        ball, rb = _make_ball(simulation.scene, pos=Vector3(0, 5, 0))
        simulation.frames(1)

        rb.velocity = Vector3(3, 4, 5)
        rb.angular_velocity = Vector3(0.5, 1.0, 1.5)
        rb.position = Vector3(7, 8, 9)
        rb.rotation = quatf(0.0, 0.0, 0.70710678, 0.70710678)

        assert tuple(rb.velocity) == pytest.approx((3, 4, 5))
        assert tuple(rb.angular_velocity) == pytest.approx((0.5, 1.0, 1.5))
        assert tuple(rb.position) == pytest.approx((7, 8, 9))
        # During simulation the solver publishes the owner Transform at its
        # physics-to-transform boundary, after the body pose has changed.
        simulation.frames(1)
        assert tuple(ball.transform.position) == pytest.approx(tuple(rb.position))

    def test_pose_assignment_rejects_invalid_values(self, scene):
        _, rb = _make_ball(scene)
        with pytest.raises(ValueError, match="finite"):
            rb.position = Vector3(float("nan"), 0, 0)
        with pytest.raises(ValueError, match="non-zero quaternion"):
            rb.rotation = quatf(0, 0, 0, 0)
        with pytest.raises(ValueError, match="finite"):
            rb.velocity = Vector3(1, 0, 0) / 0.0

    def test_kinematic_move_does_not_teleport_transform_before_step(self, simulation):
        Physics.set_gravity(Vector3(0, 0, 0))
        body, rigidbody = _make_ball(simulation.scene, pos=Vector3(0, 5, 0))
        rigidbody.is_kinematic = True

        class KinematicMoveProbe(InxComponent):
            def awake(self):
                self.position_during_move = None
                self.did_move = False

            def fixed_update(self, _delta_time):
                if self.did_move:
                    return
                rigidbody.move_position(Vector3(4, 5, 0))
                self.position_during_move = tuple(body.transform.position)
                self.did_move = True

        probe = body.add_component(KinematicMoveProbe)
        simulation.fixed()

        assert probe.position_during_move == pytest.approx((0, 5, 0))
        assert tuple(rigidbody.position) == pytest.approx((4, 5, 0), abs=0.001)
        assert tuple(body.transform.position) == pytest.approx((4, 5, 0), abs=0.001)

    def test_kinematic_move_rejects_non_kinematic_body(self, scene):
        _, rigidbody = _make_ball(scene)

        with pytest.raises(RuntimeError, match="requires a kinematic Rigidbody"):
            rigidbody.move_position(Vector3(1, 2, 3))


def test_observed_pose_tracks_teleports_and_replacement_after_unrelated_removal(scene, _physics_play):
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    for name, x in (("Observed", 0), ("Retired", 4)):
        obj = scene.create_game_object(name)
        obj.transform.position = Vector3(x, 5, 0)
        obj.add_component("SphereCollider")
        obj.add_component("Rigidbody").use_gravity = False

    runtime = _physics_play.start()
    with _physics_play.scope():
        manager = SceneManager.instance()
        actor = runtime.find("Observed")
        body = actor.get_component("Rigidbody")
        _physics_play.frames(1, manager.get_fixed_time_step())
        selection = PublicPhysics.prepare_rigidbody_states([body], fields=("position", "rotation"))
        _physics_play.frames(1, manager.get_fixed_time_step())
        manager.play()
        try:
            runtime.destroy_game_object(runtime.find("Retired"))
            runtime.process_pending_destroys()
            assert tuple(actor.transform.position) == pytest.approx((0, 5, 0))
            body.position = Vector3(8, 5, 0)
            assert tuple(actor.transform.position) == pytest.approx((8, 5, 0))
            hit = Physics.raycast(Vector3(8, 10, 0), Vector3(0, -1, 0), 10)
            assert hit is not None and hit.game_object.name == "Observed"
            runtime.destroy_game_object(actor)
            runtime.process_pending_destroys()
            replacement, _ = _make_ball(runtime, pos=Vector3(12, 5, 0))
            assert tuple(replacement.transform.position) == pytest.approx((12, 5, 0))
            with pytest.raises(ValueError, match="retired body"):
                PublicPhysics.get_rigidbody_states(selection)
        finally:
            manager.pause()


@pytest.mark.parametrize("channel", ["local_position", "position"])
def test_fixed_child_pose_rebuilds_compound_once(scene, _physics_play, channel):
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    owner = scene.create_game_object("Carrier")
    body = owner.add_component("Rigidbody")
    body.use_gravity = False
    child = scene.create_game_object("End")
    child.set_parent(owner, False)
    child.add_component("BoxCollider")

    runtime = _physics_play.start()
    with _physics_play.scope():
        carrier = runtime.find("Carrier")
        body = carrier.get_component("Rigidbody")
        tip = runtime.find("End")
        dt = SceneManager.instance().get_fixed_time_step()
        _physics_play.frames(2, dt)

        def revision():
            rows = PublicPhysics.get_rigidbody_states([body], fields=("shape_revision",))
            return int(rows["shape_revision"][0])

        class MoveEnd(InxComponent):
            def fixed_update(self, _delta_time):
                if not getattr(self, "moved", False):
                    setattr(tip.transform, channel, Vector3(2, 0, 0))
                    self.moved = True

        before = revision()
        carrier.add_component(MoveEnd)
        _physics_play.frames(3, dt)
        assert revision() == before + 1
        hit = Physics.raycast(Vector3(2, 3, 0), Vector3(0, -1, 0), 5)
        assert hit is not None
        assert Physics.raycast(Vector3(0, 3, 0), Vector3(0, -1, 0), 5) is None


def test_prepared_motion_after_unrelated_edits_in_fixed_update(scene, _physics_play):
    import numpy as np

    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    for index in range(4):
        owner = scene.create_game_object(f"Observed{index}")
        owner.transform.position = Vector3(index * 4, 5, 0)
        owner.add_component("SphereCollider")
        body = owner.add_component("Rigidbody")
        body.use_gravity = False
        body.drag = 0.0

    runtime = _physics_play.start()
    with _physics_play.scope():
        objects = [runtime.find(f"Observed{i}") for i in range(4)]
        bodies = [owner.get_component("Rigidbody") for owner in objects]
        samples = []

        class Observer(InxComponent):
            def fixed_update(self, _delta_time):
                objects[2].active = False
                bodies[3].velocity = Vector3(3, 0, 0)
                samples.append(PublicPhysics.get_rigidbody_states(selection))
                bodies[1].velocity = Vector3(4, 0, 0)
                samples.append(PublicPhysics.get_rigidbody_states(selection))

        dt = SceneManager.instance().get_fixed_time_step()
        _physics_play.frames(1, dt)
        selection = PublicPhysics.prepare_rigidbody_states(
            [bodies[1], bodies[0]], fields=("position", "linear_velocity")
        )
        _physics_play.frames(1, dt)
        objects[0].add_component(Observer)
        _physics_play.frames(1, dt)
        first, edited = samples
        np.testing.assert_allclose(first["position"], [[4, 5, 0], [0, 5, 0]])
        np.testing.assert_allclose(first["linear_velocity"][:, 0], [0, 0])
        np.testing.assert_allclose(edited["linear_velocity"][:, 0], [4, 0])
        assert tuple(bodies[3].velocity) == pytest.approx((3.0, 0.0, 0.0), abs=1e-5)


@pytest.mark.parametrize("change", ["destroy", "deactivate", "kinematic"])
def test_gpu_impulse_batch_keeps_eligible_rows_across_topology_change(scene, _physics_play, change):
    import numpy as np
    import infernux as inx

    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    for name, x in (("RetiredImpulseBody", 0), ("SurvivingImpulseBody", 4)):
        owner = scene.create_game_object(name)
        owner.transform.position = Vector3(x, 5, 0)
        owner.add_component("SphereCollider")
        body = owner.add_component("Rigidbody")
        body.mass = 1.0
        body.use_gravity = False
        body.drag = 0.0

    runtime = _physics_play.start()
    with _physics_play.scope():
        _physics_play.frames(1, 0.02)
        retired = runtime.find("RetiredImpulseBody")
        survivor = runtime.find("SurvivingImpulseBody").get_component("Rigidbody")
        linear = inx.buffer(shape=2, dtype=inx.vector3, device="gpu",
                            data=np.array([[5, 0, 0], [0, 2, 0]], dtype=np.float32))
        angular = inx.buffer(shape=2, dtype=inx.vector3, device="gpu",
                             data=np.zeros((2, 3), dtype=np.float32))
        target = retired.get_component("Rigidbody")
        PublicPhysics.apply_rigidbody_impulses([target, survivor], linear, angular)
        target.add_force(Vector3(6, 0, 0), ForceMode.Impulse)
        if change == "destroy":
            runtime.destroy_game_object(retired)
            runtime.process_pending_destroys()
            assert runtime.find("RetiredImpulseBody") is None
        elif change == "deactivate":
            retired.active = False
        else:
            target.is_kinematic = True

        _physics_play.frames(1, 0.02)
        assert tuple(survivor.velocity) == pytest.approx((0.0, 2.0, 0.0), abs=1e-5)
        _physics_play.frames(1, 0.02)
        assert tuple(survivor.velocity) == pytest.approx((0.0, 2.0, 0.0), abs=1e-5)


@pytest.fixture
def _physics_play(_collider_authoring_project):
    """Prepare an authored scene through the normal editor Play owner."""
    import time
    from types import SimpleNamespace
    from infernux.components.script_loader import load_and_create_component
    from infernux.core.assets import AssetManager
    from infernux.lib import _Infernux
    from infernux.renderstack.render_stack_pipeline import RenderStackPipeline
    from infernux.world import WorldManager

    state = _collider_authoring_project
    world = None
    # The renderer starts with a lit demo Scene. It is unrelated to this test;
    # retain only this fixture's Scene and additive Scenes created by the test.
    for index in range(int(state.native.scene_count) - 1, -1, -1):
        resident = state.native.get_scene_at(index)
        if resident is not state.scene:
            state.native.unload_scene(resident)
    pipeline = RenderStackPipeline()
    state.host._engine.set_render_pipeline(pipeline)

    host_opportunities = 0

    def tick_host():
        nonlocal host_opportunities
        state.runner.tick()
        state.host.tick(0.0)
        host_opportunities += 1

    def until(predicate, label):
        deadline = time.monotonic() + 60.0
        while not predicate():
            assert time.monotonic() < deadline, label
            tick_host()

    def add_probe(owner):
        path = state.path.parent / "ColliderIgnoreProbe.py"
        path.write_text(
            "from infernux.components import InxComponent\n"
            "class ColliderIgnoreProbe(InxComponent):\n"
            "    def awake(self): self.events = []\n"
            "    def on_collision_enter(self, collision): self.events.append(collision)\n",
            encoding="utf-8",
        )
        imported = AssetManager.import_asset(str(path), database=state.manager._asset_database)
        assert imported.succeeded and imported.guid
        probe = load_and_create_component(
            str(path), state.manager._asset_database, "ColliderIgnoreProbe", script_guid=imported.guid
        )
        assert probe is not None
        owner.add_py_component(probe)

    def start(*, publish_asset=True, world_count=1):
        nonlocal world
        for index in range(int(state.native.scene_count)):
            resident = state.native.get_scene_at(index)
            assert resident.physics_backend == state.scene.physics_backend
        if publish_asset:
            # Publish the final GUID Scene, including this test's actual setup.
            state.path.write_text(state.scene.serialize_asset(), encoding="utf-8")
            assert state.manager._asset_database.import_asset(str(state.path)).succeeded
        state.manager.initial_world_count = world_count
        assert state.manager.enter_play_mode()

        def ready():
            if not state.manager.is_playing:
                return False
            worlds = WorldManager.get_worlds()
            assert all(value.state not in ("failed", "cancelled", "destroyed") for value in worlds)
            return len(worlds) == world_count and all(value.is_ready for value in worlds)

        until(ready, "Normal Play world preparation timed out")
        world = WorldManager.get_worlds()[0]
        assert state.manager.pause()
        with _Infernux._RuntimeWorldScope(world.id):
            runtime = world.get_active_scene()
            assert runtime is not state.scene
            assert runtime.world_id != state.scene.world_id
            assert runtime._runtime_world_id == world.id
            assert runtime.physics_backend == state.scene.physics_backend
            assert not runtime.physics_backend_writable
            return runtime

    def frames(count, delta=1.0 / 60.0, *, observe=None):
        # Resume an admitted step until the world completes it. Each host tick
        # can publish different work, including a final presentation-only tick.
        for _ in range(count):
            state.native.step(delta)
            # Software Vulkan may JIT the CCD pipeline on its first dispatch.
            deadline = time.monotonic() + (360 if state.scene.physics_backend == PhysicsBackend.GPU else 60)
            while state.native.is_stepping():
                assert time.monotonic() < deadline, "Paused simulation frame did not complete"
                tick_host()
                if observe is not None:
                    observe(state.native.get_last_frame_profile())
        with _Infernux._RuntimeWorldScope(world.id):
            assert not state.native.fixed_step_pending
            assert state.native.completed_fixed_step_index == state.native.published_fixed_step_index

    def stop():
        if state.manager.is_playing:
            assert state.manager.exit_play_mode()
            until(lambda: state.manager.is_edit_mode and not state.host._world_runtimes
                  and state.host._runtime_world_session is None,
                  "Normal Stop did not retire the runtime worlds")

    try:
        yield SimpleNamespace(start=start, stop=stop, frames=frames, add_probe=add_probe,
                              tick_host=tick_host, host_opportunities=lambda: host_opportunities,
                              scope=lambda: _Infernux._RuntimeWorldScope(world.id))
    finally:
        try:
            stop()
        finally:
            state.host._engine.set_render_pipeline(None)


@pytest.fixture
def simulation(_physics_play):
    """Create runtime objects in the same paused Play world that executes the assertions."""
    from types import SimpleNamespace

    scene = _physics_play.start()
    with _physics_play.scope():
        def fixed(*, observe=None):
            _physics_play.frames(1, SceneManager.instance().get_fixed_time_step(), observe=observe)

        yield SimpleNamespace(scene=scene, frames=_physics_play.frames, fixed=fixed)


class _PreparedPhysicsPlay:
    @pytest.fixture
    def _normal_play(self, _physics_play):
        return _physics_play


class TestFixedTiming(_PreparedPhysicsPlay):
    @pytest.mark.parametrize("backend", [PhysicsBackend.CPU, PhysicsBackend.GPU], ids=["cpu_scene", "gpu_scene"])
    def test_manual_step_is_exclusive_and_runs_one_shared_fixed_frame(self, scene, _normal_play, backend):
        """Manual stepping must be the paused form of the automatic path.

        Calling ``step`` while Play is running is intentionally a no-op, so a
        tooling/editor request cannot advance the World beside the automatic
        accumulator. Once paused, stepping by the configured fixed interval
        runs one fixed bundle and the normal script phases around it.
        """
        scene._set_authoring_physics_backend(backend)
        owner = scene.create_game_object("ManualStepProbe")
        owner.add_component("BoxCollider")
        owner.add_component("Rigidbody").use_gravity = False

        class ManualStepProbe(InxComponent):
            def awake(self):
                self.calls = []

            def fixed_update(self, _delta_time):
                self.calls.append("fixed")

            def physics_pre_step(self, _delta_time):
                self.calls.append("pre")

            def physics_post_step(self, _delta_time):
                self.calls.append("post")

            def update(self, _delta_time):
                self.calls.append("update")

            def late_update(self, _delta_time):
                self.calls.append("late")

        runtime = _normal_play.start()
        with _normal_play.scope():
            manager = SceneManager.instance()
            fixed_delta = manager.get_fixed_time_step()
            _normal_play.frames(1, fixed_delta)
            probe = runtime.find("ManualStepProbe").add_component(ManualStepProbe)
            manager.play()

            before_fixed = manager.fixed_time
            before_frame = manager.runtime_frame_count
            before_fixed_index = manager.completed_fixed_step_index
            before_hosts = _normal_play.host_opportunities()

            # Automatic Play owns the World while unpaused; the manual request
            # cannot create a second simulation or run a duplicate script frame.
            manager.step(0.5)
            assert manager.fixed_time == pytest.approx(before_fixed)
            assert manager.runtime_frame_count == before_frame
            assert probe.calls == []

            manager.pause()
            _normal_play.frames(1, fixed_delta)

            assert manager.fixed_time == pytest.approx(before_fixed + fixed_delta)
            assert manager.runtime_frame_count == before_frame + 1
            assert probe.calls == ["fixed", "pre", "post", "update", "late"]
            assert manager.completed_fixed_step_index == before_fixed_index + 1
            assert manager.published_fixed_step_index == manager.completed_fixed_step_index
            opportunities = _normal_play.host_opportunities() - before_hosts
            assert opportunities > 0
            print(f"INFERNUX_PAUSED_FIXED_HOST_OPPORTUNITIES[{backend}]={opportunities}")
            # Host continuations after completion must not replay a paused Step.
            _normal_play.tick_host()
            _normal_play.tick_host()
            assert manager.completed_fixed_step_index == before_fixed_index + 1
            assert manager.runtime_frame_count == before_frame + 1
            assert probe.calls == ["fixed", "pre", "post", "update", "late"]

    @pytest.mark.parametrize("backend", [PhysicsBackend.CPU, PhysicsBackend.GPU], ids=["cpu_scene", "gpu_scene"])
    def test_public_physics_stages_bridge_the_same_jolt_step(self, scene, _normal_play, backend):
        scene._set_authoring_physics_backend(backend)
        Physics.set_gravity(Vector3(0, 0, 0))
        body, rigidbody = _make_ball(scene, pos=Vector3(0, 5, 0))
        rigidbody.use_gravity = False
        rigidbody.drag = 0.0

        class PhysicsStageProbe(InxComponent):
            def awake(self):
                self.calls = []
                self.fixed_velocity = None
                self.pre_velocity = None
                self.post_velocity = None
                self.post_position = None

            def fixed_update(self, _delta_time):
                self.calls.append("fixed")
                self.fixed_velocity = tuple(rigidbody.velocity)

            def physics_pre_step(self, _delta_time):
                self.calls.append("pre")
                self.pre_velocity = tuple(rigidbody.velocity)
                rigidbody.add_force(
                    Vector3(3, 0, 0), ForceMode.VelocityChange
                )

            def physics_post_step(self, _delta_time):
                self.calls.append("post")
                self.post_velocity = tuple(rigidbody.velocity)
                self.post_position = tuple(body.transform.position)

        runtime = _normal_play.start()
        with _normal_play.scope():
            body = runtime.find("Ball")
            rigidbody = body.get_component("Rigidbody")
            probe = body.add_component(PhysicsStageProbe)
            manager = SceneManager.instance()
            _normal_play.frames(1, manager.get_fixed_time_step())

            assert probe.calls == ["fixed", "pre", "post"]
            assert probe.fixed_velocity == pytest.approx((0, 0, 0), abs=1e-4)
            assert probe.pre_velocity == pytest.approx((0, 0, 0), abs=1e-4)
            assert probe.post_velocity == pytest.approx((3, 0, 0), abs=1e-4)
            assert probe.post_position[0] == pytest.approx(
                3.0 * manager.get_fixed_time_step(), abs=1e-3
            )

    @pytest.mark.parametrize("backend", [PhysicsBackend.CPU, PhysicsBackend.GPU], ids=["cpu_scene", "gpu_scene"])
    def test_fixed_time_is_current_inside_fixed_update(self, scene, _normal_play, backend):
        scene._set_authoring_physics_backend(backend)
        scene.create_game_object("FixedTimeProbe")

        class FixedTimeProbe(InxComponent):
            def awake(self):
                self.samples = []

            def fixed_update(self, _delta_time):
                self.samples.append((Time.fixed_time, Time.fixed_unscaled_time))

        runtime = _normal_play.start()
        with _normal_play.scope():
            probe = runtime.find("FixedTimeProbe").add_component(FixedTimeProbe)
            manager = SceneManager.instance()
            manager.time_scale = 1.0
            _normal_play.frames(2, manager.get_fixed_time_step())

            fixed_delta = manager.get_fixed_time_step()
            assert len(probe.samples) == 2
            for step_index, sample in enumerate(probe.samples, start=1):
                expected_time = fixed_delta * step_index
                assert sample == pytest.approx(
                    (expected_time, expected_time), rel=1e-6, abs=1e-12
                )


class TestCollision:

    def test_bounce_combine_mode_changes_contact_response(self, simulation):
        ground = _make_ground(simulation.scene)
        ground_collider = ground.get_component("BoxCollider")
        _assign_physic_material(ground_collider, bounciness=0.0, bounce_combine=0)

        maximum_ball, _ = _make_ball(simulation.scene, pos=Vector3(-2, 3, 0))
        maximum_collider = maximum_ball.get_component("SphereCollider")
        _assign_physic_material(maximum_collider, bounciness=1.0, bounce_combine=3)

        minimum_ball, _ = _make_ball(simulation.scene, pos=Vector3(2, 3, 0))
        minimum_collider = minimum_ball.get_component("SphereCollider")
        _assign_physic_material(minimum_collider, bounciness=1.0, bounce_combine=1)

        simulation.frames(40)

        maximum_peak = maximum_ball.transform.position.y
        minimum_peak = minimum_ball.transform.position.y
        for _ in range(50):
            simulation.frames(1, 1.0 / 60.0)
            maximum_peak = max(maximum_peak, maximum_ball.transform.position.y)
            minimum_peak = max(minimum_peak, minimum_ball.transform.position.y)

        assert maximum_peak > minimum_peak + 0.75

    def test_compound_material_uses_contacted_subshape(self, simulation):
        ground = simulation.scene.create_game_object("CompoundMaterialGround")
        primary = ground.add_component("BoxCollider")
        primary.size = Vector3(1, 1, 1)
        primary.center = Vector3(20, 0, 0)
        _assign_physic_material(primary, bounciness=1.0, bounce_combine=3)

        contacted = ground.add_component("BoxCollider")
        contacted.size = Vector3(10, 1, 10)
        _assign_physic_material(contacted, bounciness=0.0, bounce_combine=1)

        ball, _ = _make_ball(simulation.scene, pos=Vector3(0, 3, 0))
        ball_collider = ball.get_component("SphereCollider")
        _assign_physic_material(ball_collider, bounciness=1.0, bounce_combine=0)

        simulation.frames(40)

        peak_after_contact = ball.transform.position.y
        for _ in range(50):
            simulation.frames(1, 1.0 / 60.0)
            peak_after_contact = max(peak_after_contact, ball.transform.position.y)

        assert peak_after_contact < 1.5

    def test_box_stack_settles_without_lateral_drift(self, simulation, monkeypatch):
        # A tall stack with the strict sleep threshold needs finer contact steps.
        monkeypatch.setattr(EngineConfig.get(), "physics_collision_steps", 2)
        Physics.set_gravity(Vector3(0, -9.81, 0))
        ground = simulation.scene.create_game_object("StackGround")
        ground.transform.position = Vector3(0, -0.5, 0)
        ground_collider = ground.add_component("BoxCollider")
        ground_collider.size = Vector3(20, 1, 20)

        boxes = []
        for index in range(8):
            box = simulation.scene.create_game_object(f"StackBox{index}")
            box.transform.position = Vector3(0, 0.5 + index * 1.01, 0)
            rigidbody = box.add_component("Rigidbody")
            collider = box.add_component("BoxCollider")
            collider.size = Vector3(1, 1, 1)
            boxes.append((box, rigidbody))

        manager = SceneManager.instance()
        fixed_dt = manager.get_fixed_time_step()
        # Contact ordering affects settling time; require natural, bounded rest.
        for _ in range(math.ceil(30.0 / fixed_dt)):
            simulation.frames(1, fixed_dt)
            if all(rigidbody.is_sleeping() for _, rigidbody in boxes):
                break

        for index, (box, rigidbody) in enumerate(boxes):
            assert abs(box.transform.position.x) < 0.1
            assert abs(box.transform.position.z) < 0.1
            assert box.transform.position.y == pytest.approx(0.5 + index, abs=0.12)
            assert rigidbody.is_sleeping()

        resting_poses = [
            (tuple(box.transform.position), tuple(rigidbody.rotation))
            for box, rigidbody in boxes
        ]
        simulation.frames(60, fixed_dt)
        assert all(rigidbody.is_sleeping() for _, rigidbody in boxes)
        assert [
            (tuple(box.transform.position), tuple(rigidbody.rotation))
            for box, rigidbody in boxes
        ] == resting_poses

    def test_contact_friction_slows_non_rotating_box(self, simulation):
        Physics.set_gravity(Vector3(0, -9.81, 0))

        rigidbodies = []
        for name, z, friction in (("Frictionless", -3.0, 0.0), ("HighFriction", 3.0, 1.0)):
            floor = simulation.scene.create_game_object(f"{name}Floor")
            floor.transform.position = Vector3(0, -0.5, z)
            floor_collider = floor.add_component("BoxCollider")
            floor_collider.size = Vector3(30, 1, 4)
            _assign_physic_material(floor_collider, friction=friction, friction_combine=3)

            box = simulation.scene.create_game_object(f"{name}Box")
            box.transform.position = Vector3(-8, 0.5, z)
            rigidbody = box.add_component("Rigidbody")
            rigidbody.constraints = int(RigidbodyConstraints.FreezeRotation)
            rigidbody.drag = 0.0
            collider = box.add_component("BoxCollider")
            collider.size = Vector3(1, 1, 1)
            _assign_physic_material(collider, friction=friction, friction_combine=3)
            rigidbody.velocity = Vector3(5, 0, 0)
            rigidbodies.append(rigidbody)

        simulation.frames(90)

        frictionless, high_friction = rigidbodies
        assert frictionless.velocity.x > 4.5
        assert abs(high_friction.velocity.x) < 0.25


class TestRigidbodyInScene:
    @pytest.mark.parametrize(
        "attribute,value",
        [
            ("mass", 0.0),
            ("drag", float("nan")),
            ("angular_drag", -0.1),
            ("constraints", 1),
            ("interpolation", 7),
            ("max_linear_velocity", -1.0),
        ],
    )
    def test_rigidbody_setters_reject_invalid_values(self, scene, attribute, value):
        _, rigidbody = _make_ball(scene)
        with pytest.raises((ValueError, TypeError)):
            setattr(rigidbody, attribute, value)


class TestRigidbodyNumerics:
    def test_start_force_survives_deferred_body_creation(self, simulation):
        Physics.set_gravity(Vector3(0, 0, 0))
        body, rigidbody = _make_ball(simulation.scene, pos=Vector3(0, 5, 0), mass=4.0)
        rigidbody.use_gravity = False
        rigidbody.drag = 0.0
        rigidbody.angular_drag = 0.0
        rigidbody.max_angular_velocity = 100.0

        class StartForceProbe(InxComponent):
            def start(self):
                rigidbody.add_force(Vector3(3, 0, 0), ForceMode.VelocityChange)
                rigidbody.add_torque(Vector3(0, 0, 1), ForceMode.VelocityChange)

        body.add_component(StartForceProbe)
        simulation.fixed()

        assert tuple(rigidbody.velocity) == pytest.approx((3, 0, 0), abs=1e-4)
        assert tuple(rigidbody.angular_velocity) == pytest.approx((0, 0, 1), abs=1e-4)

    @pytest.mark.parametrize(
        "mode,expected_light,expected_heavy",
        [
            (ForceMode.Force, 0.2, 0.02),
            (ForceMode.Acceleration, 0.2, 0.2),
            (ForceMode.Impulse, 10.0, 1.0),
            (ForceMode.VelocityChange, 10.0, 10.0),
        ],
    )
    def test_linear_force_modes_follow_mass_contract(self, simulation, mode, expected_light, expected_heavy):
        Physics.set_gravity(Vector3(0, 0, 0))
        _, light = _make_ball(simulation.scene, pos=Vector3(-2, 5, 0), mass=1.0)
        _, heavy = _make_ball(simulation.scene, pos=Vector3(2, 5, 0), mass=10.0)
        for rigidbody in (light, heavy):
            rigidbody.use_gravity = False
            rigidbody.drag = 0.0
            rigidbody.max_linear_velocity = 100.0

        simulation.fixed()

        force = Vector3(10, 0, 0)
        light.add_force(force, mode)
        heavy.add_force(force, mode)
        simulation.fixed()

        assert light.velocity.x == pytest.approx(expected_light, abs=1e-4)
        assert heavy.velocity.x == pytest.approx(expected_heavy, abs=1e-4)

    def test_continuous_force_integrates_over_half_second(self, simulation):
        Physics.set_gravity(Vector3(0, 0, 0))
        body = simulation.scene.create_game_object("ContinuousForceBox")
        body.transform.position = Vector3(0, 2, 0)
        body.transform.local_scale = Vector3(1.8, 0.7, 3.5)
        body.add_component("BoxCollider")
        rigidbody = body.add_component("Rigidbody")
        rigidbody.mass = 1.0
        rigidbody.use_gravity = False
        rigidbody.drag = 0.0
        rigidbody.max_linear_velocity = 500.0

        simulation.fixed()
        start_z = body.transform.position.z
        for _ in range(25):
            rigidbody.add_force(Vector3(0, 0, 28), ForceMode.Force)
            simulation.fixed()

        assert rigidbody.velocity.z == pytest.approx(14.0, abs=0.05)
        assert body.transform.position.z - start_z == pytest.approx(3.64, abs=0.15)

    @pytest.mark.parametrize(
        "mode,input_value,expected_velocity",
        [
            (ForceMode.Acceleration, 2.0, 0.04),
            (ForceMode.VelocityChange, 1.0, 1.0),
        ],
    )
    def test_angular_mass_independent_modes_survive_partial_rotation_constraints(
        self, simulation, mode, input_value, expected_velocity
    ):
        Physics.set_gravity(Vector3(0, 0, 0))
        _, light = _make_ball(simulation.scene, pos=Vector3(-2, 5, 0), mass=1.0)
        _, heavy = _make_ball(simulation.scene, pos=Vector3(2, 5, 0), mass=10.0)
        for rigidbody in (light, heavy):
            rigidbody.use_gravity = False
            rigidbody.angular_drag = 0.0
            rigidbody.max_angular_velocity = 100.0
            rigidbody.constraints = int(RigidbodyConstraints.FreezeRotationX)

        simulation.fixed()

        torque = Vector3(0, 0, input_value)
        light.add_torque(torque, mode)
        heavy.add_torque(torque, mode)
        simulation.fixed()

        assert tuple(light.angular_velocity) == pytest.approx((0, 0, expected_velocity), abs=1e-4)
        assert tuple(heavy.angular_velocity) == pytest.approx((0, 0, expected_velocity), abs=1e-4)

    def test_angular_acceleration_inverts_coupled_allowed_inertia_subspace(self, simulation):
        Physics.set_gravity(Vector3(0, 0, 0))
        body = simulation.scene.create_game_object("CoupledInertiaBox")
        body.transform.position = Vector3(0, 5, 0)
        body.transform.rotation = quatf(0.38268343, 0, 0, 0.92387953)
        rigidbody = body.add_component("Rigidbody")
        rigidbody.mass = 3.0
        rigidbody.use_gravity = False
        rigidbody.angular_drag = 0.0
        rigidbody.max_angular_velocity = 100.0
        rigidbody.constraints = int(RigidbodyConstraints.FreezeRotationX)
        collider = body.add_component("BoxCollider")
        collider.size = Vector3(1, 2, 4)

        manager = SceneManager.instance()
        simulation.fixed()
        rigidbody.add_torque(Vector3(0, 1, 2), ForceMode.Acceleration)
        simulation.fixed()

        fixed_delta = manager.get_fixed_time_step()
        assert tuple(rigidbody.angular_velocity) == pytest.approx(
            (0, fixed_delta, fixed_delta * 2.0), abs=1e-4
        )

    def test_drag_uses_configured_collision_substeps(self, simulation):
        Physics.set_gravity(Vector3(0, 0, 0))
        _, rigidbody = _make_ball(simulation.scene, pos=Vector3(0, 5, 0))
        rigidbody.use_gravity = False
        rigidbody.drag = 5.0
        rigidbody.angular_drag = 4.0
        rigidbody.max_linear_velocity = 100.0
        rigidbody.max_angular_velocity = 100.0

        manager = SceneManager.instance()
        simulation.fixed()
        rigidbody.velocity = Vector3(10, 0, 0)
        rigidbody.angular_velocity = Vector3(0, 10, 0)
        simulation.fixed()

        fixed_delta = manager.get_fixed_time_step()
        substeps = EngineConfig.get().physics_collision_steps
        expected_linear = 10.0 * (1.0 - 5.0 * fixed_delta / substeps) ** substeps
        expected_angular = 10.0 * (1.0 - 4.0 * fixed_delta / substeps) ** substeps
        assert rigidbody.velocity.x == pytest.approx(expected_linear, abs=1e-4)
        assert rigidbody.angular_velocity.y == pytest.approx(expected_angular, abs=1e-4)

    def test_velocity_limits_apply_to_direct_assignment_and_impulses(self, simulation):
        Physics.set_gravity(Vector3(0, 0, 0))
        _, rigidbody = _make_ball(simulation.scene, pos=Vector3(0, 5, 0))
        rigidbody.use_gravity = False
        rigidbody.drag = 0.0
        rigidbody.angular_drag = 0.0
        rigidbody.max_linear_velocity = 3.0
        rigidbody.max_angular_velocity = 2.0

        simulation.fixed()
        rigidbody.velocity = Vector3(30, 0, 0)
        rigidbody.angular_velocity = Vector3(0, 20, 0)

        assert tuple(rigidbody.velocity) == pytest.approx((3, 0, 0), abs=1e-4)
        assert tuple(rigidbody.angular_velocity) == pytest.approx((0, 2, 0), abs=1e-4)

        rigidbody.add_force(Vector3(30, 0, 0), ForceMode.Impulse)
        rigidbody.add_torque(Vector3(0, 20, 0), ForceMode.Impulse)
        simulation.fixed()
        assert tuple(rigidbody.velocity) == pytest.approx((3, 0, 0), abs=1e-4)
        assert tuple(rigidbody.angular_velocity) == pytest.approx((0, 2, 0), abs=1e-4)


class TestContinuousCollisionDetection:
    def test_gpu_unrelated_impact_preserves_cast_threshold(self, scene, _physics_play, monkeypatch):
        monkeypatch.setattr(EngineConfig.get(), "physics_collision_steps", 1)
        monkeypatch.setattr(EngineConfig.get(), "physics_linear_cast_threshold", .5)
        scene._set_authoring_physics_backend(PhysicsBackend.GPU)
        runtime = _physics_play.start()
        with _physics_play.scope():
            # Two independent slow contacts are below the configured sweep
            # threshold. An early impact in a third lane must not turn just
            # one of them into a new high-speed collision.
            bodies = []
            for i in range(3):
                z = 4.0 * i
                wall = runtime.create_game_object(f"Lane {i}")
                wall.transform.position = Vector3(.65, 2, z)
                collider = wall.add_component("BoxCollider")
                collider.size = Vector3(.2, 2, 2)
                _assign_physic_material(collider, friction=0.0)
                obj, body = _make_ball(runtime, pos=Vector3(0, 2, z), radius=.4)
                body.use_gravity = False
                body.drag = 0.0
                _assign_physic_material(obj.get_component("SphereCollider"), friction=0.0)
                if i != 0:
                    body.collision_detection_mode = CollisionDetectionMode.ContinuousDynamic
                bodies.append(body)
            dt = SceneManager.instance().get_fixed_time_step()
            _physics_play.frames(1, dt)
            for body, distance in zip(bodies, (.16, .16, 1.6)):
                body.velocity = Vector3(distance / dt, 0, 0)
            _physics_play.frames(1, dt)
            slow, continuous, fast = bodies
            assert fast.position.x == pytest.approx(.15, abs=.003)
            assert continuous.position.x == pytest.approx(slow.position.x, abs=.001)
            assert continuous.velocity.x == pytest.approx(slow.velocity.x, abs=.01)

    @pytest.mark.parametrize("loose,travel,spin,lanes", [
        (1, 1.2, 0., 1), (2, 1.2, 0., 1), (4, 1.2, 0., 1), (8, 1.2, 0., 1),
        (8, 1.2, 0.001, 1), (16, 3.2, 0., 1), (32, 7.2, 0., 1),
        (5, 4.5, 0., 2), (8, 4.5, .001, 2), (19, 4.5, 0., 2), (9, 5., .05, 4),
    ])
    def test_gpu_ccd_resolves_a_pinned_body(self, scene, _physics_play, monkeypatch, loose, travel, spin, lanes):
        monkeypatch.setattr(EngineConfig.get(), "physics_collision_steps", 1)
        scene._set_authoring_physics_backend(PhysicsBackend.GPU)
        runtime = _physics_play.start()
        with _physics_play.scope():
            # Independent rows hit at different instants within one step.
            # The resting row must not change the response in the other row.
            tracks = []
            for lane in range(lanes):
                z = 4. * lane - 2. * (lanes - 1)
                wall = runtime.create_game_object("Support")
                wall.transform.position = Vector3(1 + .25 * (loose - 1), 2, z)
                collider = wall.add_component("BoxCollider")
                collider.size = Vector3(0.2, 2, 2)
                _assign_physic_material(collider, friction=0.0)
                bodies = []
                for x, mass in [(0., 30.)] + [(.65 + i * .25, 1.) for i in range(loose)]:
                    obj, body = _make_ball(runtime, pos=Vector3(x, 2, z), radius=.1, mass=mass)
                    body.use_gravity = False
                    body.drag = 0.0
                    _assign_physic_material(obj.get_component("SphereCollider"), friction=0.0)
                    bodies.append(body)
                bodies[0].collision_detection_mode = CollisionDetectionMode.ContinuousDynamic
                tracks.append(bodies)
            dt = SceneManager.instance().get_fixed_time_step()
            _physics_play.frames(1, dt)
            PublicPhysics.set_contact_impulse_stream_enabled(True)
            try:
                # Rotation about the contact axis cannot open a gap. A long
                # chain needs more travel to close all the initial gaps.
                speeds = []
                for lane, bodies in enumerate(tracks):
                    if spin:
                        for body in bodies:
                            body.angular_velocity = Vector3(spin, 0., 0.)
                    speed = travel * (1. - .09 * (lanes - lane - 1)) / dt
                    speeds.append(speed)
                    bodies[0].velocity = Vector3(speed, 0, 0)
                _physics_play.frames(1, dt)
                impulses = PublicPhysics.get_contact_impulses()
            finally:
                PublicPhysics.set_contact_impulse_stream_enabled(False)
            # All contacts stay closed at the same instant. Sequential
            # bounces alone would take hundreds of zero-time transfers.
            for bodies in tracks:
                for i, body in enumerate(bodies):
                    x = .6 + .05 * (loose - 1) + i * .2
                    assert body.position.x == pytest.approx(x, abs=.003)
                    assert body.velocity.x == pytest.approx(0, abs=.01)
            # Each interface transmits the incoming momentum to the wall.
            # A correct global sum can hide an impulse attributed to the
            # wrong pile. Check the corrected reports in each lane separately.
            for lane, speed in enumerate(speeds):
                z = 4. * lane - 2. * (lanes - 1)
                selected = abs(impulses["contact_point"][:, 2] - z) < .1
                transmitted = abs(impulses["impulse"][selected, 0]).sum()
                assert transmitted == pytest.approx((loose + 1) * 30. * speed, rel=.001)
            _physics_play.frames(2, dt)
            for bodies in tracks:
                assert bodies[0].velocity.x == pytest.approx(0, abs=.01)

    @pytest.mark.parametrize("mass,blocks,lanes", [(30., 1, 2), (50., 3, 2), (30., 8, 3)])
    def test_gpu_ccd_spinning_boxes_stay_on_impact_side(self, scene, _physics_play, monkeypatch, mass, blocks, lanes):
        monkeypatch.setattr(EngineConfig.get(), "physics_collision_steps", 1)
        scene._set_authoring_physics_backend(PhysicsBackend.GPU)
        runtime = _physics_play.start()
        with _physics_play.scope():
            wall_x = .62 + .22 * (blocks - 1)
            tracks = []
            for lane in range(lanes):
                z = 4. * lane - 2. * (lanes - 1)
                wall = runtime.create_game_object("Support")
                wall.transform.position = Vector3(wall_x, 2., z)
                support = wall.add_component("BoxCollider")
                support.size = Vector3(.2, 2., 2.)
                _assign_physic_material(support, friction=.5)
                row = []
                # The glancing blow can pivot a corner into the support
                # just before a second box pushes the brick forward again.
                for i in range(blocks + 1):
                    block = runtime.create_game_object("Block")
                    block.transform.position = (Vector3(.3 + (i - 1) * .22, 2., z) if i
                                                else Vector3(0., 2.02, z + .05))
                    body = block.add_component("Rigidbody")
                    body.mass = 1. if i else mass
                    box = block.add_component("BoxCollider")
                    box.size = Vector3(.2, .3, .25)
                    body.use_gravity = False
                    body.drag = 0.
                    _assign_physic_material(box, friction=.5)
                    body.collision_detection_mode = CollisionDetectionMode.ContinuousDynamic
                    row.append(body)
                tracks.append((z, row))
            sm = SceneManager.instance()
            dt = sm.get_fixed_time_step()
            _physics_play.frames(1, dt)
            start = sm.published_fixed_step_index
            for lane, (_, row) in enumerate(tracks):
                row[0].velocity = Vector3(1.22 * (1. - .09 * (lanes - lane - 1)) / dt, 0., 0.)
            for tick in range(1, 5):
                _physics_play.frames(1, dt)
                assert sm.published_fixed_step_index == start + tick
                for z, row in tracks:
                    for body in row:
                        p = body.position
                        if abs(p.y - 2.) < .9 and abs(p.z - z) < .9:
                            assert p.x < wall_x, (tick, p, wall_x)
            assert all(row[1].position.x != pytest.approx(.3) for _, row in tracks)

    @pytest.mark.parametrize("resident", [False, True], ids=["stream", "resident"])
    @pytest.mark.parametrize("mass,blocks,lanes,travel,impact_ticks,window",
                             [(30, 3, 1, 1.8, (1,), 1), (16.5, 8, 2, 4.5, (1,), 1), (16.5, 8, 2, 4.5, (2, 4), 1),
                              (42, 6, 4, .68, (1,), 2), (100, 9, 4, .68, (1,), 2)])
    def test_gpu_ccd_off_center_impact_on_bricks(self, scene, _physics_play, monkeypatch, mass, blocks, lanes,
                                                travel, impact_ticks, window, resident):
        import numpy as np

        monkeypatch.setattr(EngineConfig.get(), "physics_collision_steps", 1)
        scene._set_authoring_physics_backend(PhysicsBackend.GPU)
        runtime = _physics_play.start()
        with _physics_play.scope():
            shots = []
            bricks = []
            # A centred shot cannot exercise sustained rolling or changes
            # of the active edge. Stagger the second lane within the tick.
            # A later wave reuses a layout whose impact storage has already
            # grown. It must preserve device state when only dt is subdivided.
            for lane in range(lanes * len(impact_ticks)):
                z = 4. * lane - 2. * (lanes - 1)
                wall = runtime.create_game_object("Support")
                wall.transform.position = Vector3(1 + .25 * (blocks - 1), 2, z)
                support = wall.add_component("BoxCollider")
                support.size = Vector3(.2, 2, 2)
                _assign_physic_material(support, friction=.5)
                distance = travel * (1. - .09 * (lanes - lane % lanes - 1))
                lead = impact_ticks[lane // lanes] - 1
                ball, shot = _make_ball(runtime, pos=Vector3(-lead * distance, 2, z + .012), radius=.1, mass=mass)
                shot.use_gravity = False
                shot.drag = 0.
                _assign_physic_material(ball.get_component("SphereCollider"), friction=.5)
                shot.collision_detection_mode = CollisionDetectionMode.ContinuousDynamic
                shots.append((shot, distance))
                for i in range(blocks):
                    block = runtime.create_game_object("Brick")
                    block.transform.position = Vector3(.65 + .25 * i, 2, z)
                    body = block.add_component("Rigidbody")
                    body.mass = 1.
                    box = block.add_component("BoxCollider")
                    box.size = Vector3(.2, .3, .25)
                    body.use_gravity = False
                    body.drag = 0.
                    _assign_physic_material(box, friction=.5)
                    bricks.append(body)

            # An isolated impulse and clock expose double application after
            # capacity growth, as well as a dropped or partially published tick.
            _, witness = _make_ball(runtime, pos=Vector3(0, 20, 0), mass=2.)
            witness.use_gravity = True
            witness.drag = 0.
            Physics.set_gravity(Vector3(0, -9.81, 0))
            sm = SceneManager.instance()
            dt = sm.get_fixed_time_step()
            # A contact reader forces individual admissions. Without it a
            # single long frame can straddle both impacts and a quiet suffix.
            PublicPhysics.set_contact_impulse_stream_enabled(not resident)
            try:
                _physics_play.frames(1, dt)
                before = sm.published_fixed_step_index
                initial_y_speed = witness.velocity.y
                witness.add_force(Vector3(6, 0, 0), ForceMode.Impulse)
                for shot, distance in shots:
                    shot.velocity = Vector3(distance / dt, 0, 0)
                elapsed = 0
                if resident:
                    elapsed = impact_ticks[-1] + window + 1
                    _physics_play.frames(1, dt * elapsed)
                    assert sm.completed_fixed_step_index == sm.published_fixed_step_index == before + elapsed
                for wave, tick in enumerate(impact_ticks):
                    # In the short-travel rows the slowest shot can reach
                    # the contact threshold one tick after the fastest.
                    # The next tick also sweeps the newly rotating bricks.
                    contacts = []
                    while elapsed < tick + window - 1:
                        _physics_play.frames(1, dt)
                        elapsed += 1
                        assert sm.completed_fixed_step_index == sm.published_fixed_step_index == before + elapsed
                        if elapsed < tick:
                            continue
                        hits = PublicPhysics.get_contact_impulses()
                        assert hits["fixed_step_index"] == before + elapsed
                        assert np.isfinite(hits["impulse"]).all()
                        contacts.append(hits["contact_point"][:, 2].copy())
                    points = np.concatenate(contacts) if not resident else None
                    for lane in range(wave * lanes, (wave + 1) * lanes):
                        z = 4. * lane - 2. * (lanes - 1)
                        if not resident:
                            assert np.any(np.abs(points - z) < .05)
                        assert bricks[lane * blocks].position.x > .65
                    assert witness.velocity.x == pytest.approx(3., abs=.001)
                    assert witness.velocity.y == pytest.approx(initial_y_speed - 9.81 * dt * elapsed, abs=.001)
                    assert witness.position.x == pytest.approx(3. * dt * elapsed, abs=.001)
            finally:
                PublicPhysics.set_contact_impulse_stream_enabled(False)
            _physics_play.frames(3, dt)
            assert sm.published_fixed_step_index == before + elapsed + 3
            assert witness.position.x == pytest.approx(3. * (elapsed + 3) * dt, abs=.001)
            assert EngineConfig.get().physics_collision_steps == 1

    @pytest.mark.parametrize("gap,speed,resident", [
        (.01, 160., False), (.00027, 220., False), (.00027, 220., True),
    ], ids=["short_final_flight", "reports", "window"])
    def test_gpu_ccd_recovers_from_excessive_rebounds(self, scene, _physics_play, monkeypatch, gap, speed, resident):
        import numpy as np

        # In the wider gap the last short flight must still be swept. The
        # smaller gap requires more than 16,000 perfectly elastic rebounds.
        monkeypatch.setattr(EngineConfig.get(), "physics_collision_steps", 1)
        monkeypatch.setattr(EngineConfig.get(), "physics_linear_cast_threshold", .5)
        monkeypatch.setattr(EngineConfig.get(), "physics_speculative_contact_distance", 0.)
        scene._set_authoring_physics_backend(PhysicsBackend.GPU)
        runtime = _physics_play.start()
        with _physics_play.scope():
            radius = .04
            for side in (-1, 1):
                wall = runtime.create_game_object("Wall")
                wall.transform.position = Vector3(side * (radius + .1 + gap / 2), 2, 0)
                collider = wall.add_component("BoxCollider")
                collider.size = Vector3(.2, 1, 1)
                _assign_physic_material(collider, friction=0., bounciness=1.)
            obj, ball = _make_ball(runtime, pos=Vector3(0, 2, 0), radius=radius)
            ball.collision_detection_mode = CollisionDetectionMode.ContinuousDynamic
            ball.max_linear_velocity = 500.
            _assign_physic_material(obj.get_component("SphereCollider"), friction=0., bounciness=1.)
            _, witness = _make_ball(runtime, pos=Vector3(0, 20, 0), mass=2.)
            for body in (ball, witness):
                body.use_gravity = False
                body.drag = 0.
            sm = SceneManager.instance()
            dt = sm.get_fixed_time_step()
            PublicPhysics.set_contact_impulse_stream_enabled(not resident)
            try:
                _physics_play.frames(1, dt)
                before = sm.published_fixed_step_index
                witness.add_force(Vector3(6, 0, 0), ForceMode.Impulse)
                ball.velocity = Vector3(speed, 0, 0)
                ticks = 3 if resident else 1
                _physics_play.frames(1, ticks * dt)
                assert sm.completed_fixed_step_index == sm.published_fixed_step_index == before + ticks
                assert abs(ball.position.x) <= gap / 2 + 1.e-5
                assert math.isfinite(ball.velocity.x)
                if gap == .01:
                    assert ball.position.x == pytest.approx(0., abs=.0001)
                    assert ball.velocity.x == pytest.approx(speed, abs=.01)
                assert witness.velocity.x == pytest.approx(3., abs=.001)
                assert witness.position.x == pytest.approx(3. * ticks * dt, abs=.0001)
                if not resident:
                    hits = PublicPhysics.get_contact_impulses()
                    assert hits["fixed_step_index"] == before + 1
                    assert len(hits["impulse"]) and np.isfinite(hits["impulse"]).all()
                # A subsequent velocity edit and the normal clock must still work.
                ball.velocity = Vector3(0, 0, 2)
                _physics_play.frames(2, dt)
                assert sm.published_fixed_step_index == before + ticks + 2
                assert ball.position.z == pytest.approx(4. * dt, abs=.0001)
                assert witness.position.x == pytest.approx(3. * (ticks + 2) * dt, abs=.0001)
                assert EngineConfig.get().physics_collision_steps == 1
            finally:
                PublicPhysics.set_contact_impulse_stream_enabled(False)

    @pytest.mark.parametrize("count", [14, 52, 72])
    def test_gpu_ccd_grows_for_secondary_impacts(self, scene, _physics_play, monkeypatch, count):
        monkeypatch.setattr(EngineConfig.get(), "physics_collision_steps", 1)
        scene._set_authoring_physics_backend(PhysicsBackend.GPU)
        runtime = _physics_play.start()
        with _physics_play.scope():
            # Only the first ball requests CCD. Transfer through more than
            # 48 impacts and across the 64-body compact search boundary.
            diameter, gap = 0.2, 0.12
            bodies = []
            for i in range(count):
                obj, body = _make_ball(runtime, pos=Vector3(i * (diameter + gap), 2, 0), radius=diameter / 2)
                body.use_gravity = False
                body.drag = 0.0
                body.max_linear_velocity = 1000.0
                _assign_physic_material(obj.get_component("SphereCollider"), friction=0.0, bounciness=1.0)
                bodies.append(body)
            bodies[0].collision_detection_mode = CollisionDetectionMode.ContinuousDynamic
            dt = SceneManager.instance().get_fixed_time_step()
            _physics_play.frames(1, dt)
            travel = (count - 1) * gap + 0.08
            speed = travel / dt
            bodies[0].velocity = Vector3(speed, 0, 0)
            _physics_play.frames(1, dt)

            for i, body in enumerate(bodies[:-1]):
                assert body.position.x == pytest.approx(i * (diameter + gap) + gap, abs=0.003)
                assert body.velocity.x == pytest.approx(0.0, abs=0.01)
            end = (count - 1) * diameter + travel
            assert bodies[-1].position.x == pytest.approx(end, abs=0.003)
            assert bodies[-1].velocity.x == pytest.approx(speed, rel=0.001)
            _physics_play.frames(1, dt)
            assert bodies[-1].position.x == pytest.approx(end + travel, abs=0.003)

    @pytest.mark.parametrize("backend", [PhysicsBackend.CPU, PhysicsBackend.GPU], ids=["cpu", "gpu"])
    def test_struck_discrete_body_sweeps_remaining_substep(self, scene, _physics_play, monkeypatch, backend):
        monkeypatch.setattr(EngineConfig.get(), "physics_collision_steps", 1)
        scene._set_authoring_physics_backend(backend)
        runtime = _physics_play.start()
        with _physics_play.scope():
            wall = runtime.create_game_object("ThinWall")
            wall.transform.position = Vector3(1.1, 2, 0)
            collider = wall.add_component("BoxCollider")
            collider.size = Vector3(0.02, 2, 2)
            _assign_physic_material(collider, friction=0.0, bounciness=1.0)

            bodies = []
            for x in (0.0, 0.6):
                obj, rb = _make_ball(runtime, pos=Vector3(x, 2, 0), radius=0.1)
                rb.use_gravity = False
                rb.drag = 0.0
                rb.max_linear_velocity = 1000.0
                _assign_physic_material(obj.get_component("SphereCollider"), friction=0.0, bounciness=1.0)
                bodies.append(rb)
            striker, struck = bodies
            striker.collision_detection_mode = CollisionDetectionMode.ContinuousDynamic
            struck.collision_detection_mode = CollisionDetectionMode.Discrete
            dt = SceneManager.instance().get_fixed_time_step()
            _physics_play.frames(1, dt)
            speed = 1.0 / dt
            striker.velocity = Vector3(speed, 0, 0)
            _physics_play.frames(1, dt)

            # The striker travels 0.40 m. The struck ball then travels 0.39 m
            # to the wall and returns another 0.21 m within that same step.
            assert striker.position.x == pytest.approx(0.40, abs=0.01)
            assert struck.position.x == pytest.approx(0.78, abs=0.01)
            assert struck.velocity.x == pytest.approx(-speed, rel=0.02)

    @pytest.mark.parametrize(
        "mode,should_cross_wall",
        [
            (CollisionDetectionMode.Discrete, True),
            (CollisionDetectionMode.Continuous, False),
            (CollisionDetectionMode.ContinuousDynamic, False),
        ],
    )
    def test_fast_sphere_against_thin_static_wall(self, simulation, mode, should_cross_wall):
        Physics.set_gravity(Vector3(0, 0, 0))

        wall = simulation.scene.create_game_object("ThinWall")
        wall.transform.position = Vector3(0, 0, 0)
        wall.transform.local_scale = Vector3(0.1, 10, 10)
        wall.add_component("BoxCollider")

        projectile, rigidbody = _make_ball(simulation.scene, pos=Vector3(-4, 0, 0), radius=0.25)
        rigidbody.use_gravity = False
        rigidbody.drag = 0.0
        rigidbody.max_linear_velocity = 1000.0
        rigidbody.collision_detection_mode = mode
        rigidbody.velocity = Vector3(600, 0, 0)

        simulation.fixed()

        if should_cross_wall:
            assert projectile.transform.position.x > 1.0
        else:
            assert projectile.transform.position.x < 0.0
            assert rigidbody.velocity.x < 1.0

    @pytest.mark.parametrize(
        "mode,should_cross",
        [
            (CollisionDetectionMode.Discrete, True),
            (CollisionDetectionMode.Continuous, True),
            (CollisionDetectionMode.ContinuousDynamic, False),
        ],
    )
    def test_fast_dynamic_spheres_respect_collision_mode(self, simulation, mode, should_cross):
        Physics.set_gravity(Vector3(0, 0, 0))

        pair = []
        for side, velocity in ((-1, 600.0), (1, -600.0)):
            body = simulation.scene.create_game_object(f"DynamicPair{side}")
            body.transform.position = Vector3(side * 4.0, 0, 0)
            rigidbody = body.add_component("Rigidbody")
            rigidbody.use_gravity = False
            rigidbody.drag = 0.0
            rigidbody.max_linear_velocity = 1000.0
            rigidbody.collision_detection_mode = mode
            collider = body.add_component("SphereCollider")
            collider.radius = 0.25
            rigidbody.velocity = Vector3(velocity, 0, 0)
            pair.append((body, rigidbody))

        manager = SceneManager.instance()
        before = manager.published_fixed_step_index
        simulation.fixed()
        assert manager.completed_fixed_step_index == manager.published_fixed_step_index == before + 1

        if should_cross:
            assert pair[0][0].transform.position.x > 1.0
            assert pair[1][0].transform.position.x < -1.0
        else:
            assert pair[0][0].transform.position.x < 0.0
            assert pair[1][0].transform.position.x > 0.0
            assert pair[0][1].velocity.x < 1.0
            assert pair[1][1].velocity.x > -1.0


def test_gpu_box_contact_event_keeps_first_witness_without_impulse_stream(scene, _physics_play, monkeypatch):
    monkeypatch.setattr(EngineConfig.get(), "physics_collision_steps", 1)
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    _make_ground(scene)
    box = scene.create_game_object("Box")
    box.transform.position = Vector3(0, 0.999, 0)
    box.add_component("BoxCollider").size = Vector3(1, 1, 1)
    box.add_component("Rigidbody")

    def first_contact(include_impulses):
        _physics_play.start()
        try:
            with _physics_play.scope():
                PublicPhysics.set_contact_event_stream_enabled(True)
                PublicPhysics.set_contact_impulse_stream_enabled(include_impulses)
                dt = SceneManager.instance().get_fixed_time_step()
                _physics_play.frames(1, dt)
                events = PublicPhysics.get_contact_events()
                enters = events["contact_point"][events["type"] == 0]
                assert len(enters) == 1
                if include_impulses:
                    impulses = PublicPhysics.get_contact_impulses()
                    assert sorted(impulses["point_index"]) == [0, 1, 2, 3]
                    assert enters[0] == pytest.approx(impulses["contact_point"][0])
                return enters[0]
        finally:
            _physics_play.stop()

    assert first_contact(False) == pytest.approx(first_contact(True))


def test_gpu_box_on_mesh_triangle_publishes_four_support_points(scene, _physics_play):
    import numpy as np

    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    ground = scene.create_primitive(PrimitiveType.Cube, "Mesh ground")
    ground.transform.position = Vector3(0, -0.5, 0)
    ground.transform.local_scale = Vector3(20, 1, 20)
    ground.remove_component(ground.get_component("BoxCollider"))
    ground.add_component("MeshCollider")

    # All four corners lie on one triangle, away from either possible diagonal.
    box = scene.create_game_object("Box")
    box.transform.position = Vector3(-4, 0.499, 1)
    box.add_component("BoxCollider").size = Vector3(1, 1, 1)
    box.add_component("Rigidbody")

    _physics_play.start()
    with _physics_play.scope():
        PublicPhysics.set_contact_impulse_stream_enabled(True)
        try:
            _physics_play.frames(1, SceneManager.instance().get_fixed_time_step())
            contacts = PublicPhysics.get_contact_impulses()
        finally:
            PublicPhysics.set_contact_impulse_stream_enabled(False)
        points = contacts["contact_point"]
        assert len(points) >= 4
        footprint = points[:, [0, 2]]
        for x in (-4.5, -3.5):
            for z in (0.5, 1.5):
                assert np.linalg.norm(footprint - [x, z], axis=1).min() < 0.03


def test_gpu_capsule_rests_on_static_triangle_mesh(scene, _physics_play):
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    ground = scene.create_primitive(PrimitiveType.Cube, "Mesh ground")
    ground.transform.position = Vector3(0, -0.5, 0)
    ground.transform.local_scale = Vector3(20, 1, 20)
    ground.remove_component(ground.get_component("BoxCollider"))
    ground.add_component("MeshCollider")

    capsule = scene.create_game_object("Capsule")
    capsule.transform.position = Vector3(-4, 1.1, 1)
    collider = capsule.add_component("CapsuleCollider")
    collider.radius = 0.25
    collider.height = 1.0
    capsule.add_component("Rigidbody")

    runtime = _physics_play.start()
    with _physics_play.scope():
        body = runtime.find("Capsule").get_component("Rigidbody")
        _physics_play.frames(100, SceneManager.instance().get_fixed_time_step())
        assert body.position.y == pytest.approx(0.5, abs=0.025)
        assert body.linear_velocity.magnitude < 0.01


def test_gpu_box_rests_on_two_parallel_mesh_edges(scene, _physics_play):
    import numpy as np

    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    ledges = scene.create_game_object("Mesh ledges")
    vertices, indices = [], []
    for left, right in ((-0.625, -0.125), (0.125, 0.625)):
        first = len(vertices)
        vertices.extend(((left, -0.25, -1), (left, -0.25, 1), (right, -0.25, 1), (right, -0.25, -1),
                         (left, 0, -1), (left, 0, 1), (right, 0, 1), (right, 0, -1)))
        for a, b, c, d in ((4, 5, 6, 7), (3, 2, 1, 0), (0, 1, 5, 4),
                           (2, 3, 7, 6), (1, 2, 6, 5), (3, 0, 4, 7)):
            indices.extend(first + corner for corner in (a, b, c, a, c, d))
    ledges.add_component("MeshRenderer").set_inline_mesh_data(
        np.array(vertices, dtype=np.float32), np.tile([0, 1, 0], (len(vertices), 1)).astype(np.float32),
        np.zeros((len(vertices), 2), dtype=np.float32), np.array(indices, dtype=np.uint32),
    )
    ledges.add_component("MeshCollider")

    brick = scene.create_game_object("Brick")
    brick.transform.position = Vector3(0.001, 0.04, 0)
    brick.transform.rotation = quatf(0, 0, float(np.sin(np.pi / 8)), float(np.cos(np.pi / 8)))
    brick.add_component("BoxCollider").size = Vector3(0.226, 0.226, 0.226)
    body = brick.add_component("Rigidbody")
    body.mass = 0.35
    body.drag = 0.0
    body.angular_drag = 0.055

    manager = SceneManager.instance()
    previous_dt = manager.get_fixed_time_step()
    dt = 0.02
    manager.set_fixed_time_step(dt)
    try:
        runtime = _physics_play.start()
        with _physics_play.scope():
            settled = runtime.find("Brick").get_component("Rigidbody")
            _physics_play.frames(60, dt)
            # Both edges must support the brick without pitch or downward drift.
            expected_height = 0.113 * np.sqrt(2.0) - 0.125
            assert settled.position.y == pytest.approx(expected_height, abs=0.003)
            assert settled.is_sleeping()
            assert np.linalg.norm(tuple(settled.linear_velocity)) < 0.005
            assert np.linalg.norm(tuple(settled.angular_velocity)) < 0.01
    finally:
        manager.set_fixed_time_step(previous_dt)


@pytest.mark.parametrize("world_count", (1, 2))
def test_gpu_fast_tilted_box_does_not_cross_triangle_floor(scene, _physics_play, world_count):
    import numpy as np

    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    ground = scene.create_game_object("Triangle floor")
    vertices = np.array([[-10, 0, -10], [-10, 0, 10], [10, 0, -10], [10, 0, 10]], dtype=np.float32)
    ground.add_component("MeshRenderer").set_inline_mesh_data(
        vertices, np.tile([0, 1, 0], (4, 1)).astype(np.float32), np.zeros((4, 2), dtype=np.float32),
        np.array([0, 1, 2, 2, 1, 3], dtype=np.uint32),
    )
    ground.add_component("MeshCollider")

    for name, x in (("Falling box", 4.37666), ("Outside edge", 10.25)):
        obj = scene.create_game_object(name)
        # At the recorded incident pose all four lower corners exceed the 20 mm contact band.
        obj.transform.position = Vector3(x, .164796, -2.23679)
        obj.transform.rotation = quatf(-.23329136, .11902288, -.69090050, .67384368)
        obj.add_component("BoxCollider").size = Vector3(.226, .226, .226)
        body = obj.add_component("Rigidbody")
        body.mass = .35
        body.drag = 0
        body.angular_drag = .055

    previous_dt = SceneManager.instance().get_fixed_time_step()
    dt = .02
    SceneManager.instance().set_fixed_time_step(dt)
    try:
        runtime = _physics_play.start(world_count=world_count)
        with _physics_play.scope():
            falling = runtime.find("Falling box").get_component("Rigidbody")
            outside = runtime.find("Outside edge").get_component("Rigidbody")
            for body in (falling, outside):
                body.linear_velocity = Vector3(2.46404, -7.57792, -.93510)
                body.angular_velocity = Vector3(-.39315, .24087, -1.43800)
            _physics_play.frames(1, dt)
            x, y, z, w = falling.rotation
            up = (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x))
            lowest = falling.position.y - .113 * sum(abs(value) for value in up)
            assert lowest > -.01
            assert outside.position.y < .02
        if world_count > 1:
            from infernux.lib import _Infernux
            from infernux.world import WorldManager

            peer = WorldManager.get_worlds()[1]
            with _Infernux._RuntimeWorldScope(peer.id):
                stationary = peer.get_active_scene().find("Falling box").get_component("Rigidbody")
                assert stationary.position.y > .15
    finally:
        SceneManager.instance().set_fixed_time_step(previous_dt)


class TestRaycast:
    @pytest.mark.parametrize(
        ("shape_name", "convex"),
        [
            ("BoxCollider", None),
            ("SphereCollider", None),
            ("CapsuleCollider", None),
            ("CylinderCollider", None),
            ("MeshCollider", True),
            ("MeshCollider", False),
        ],
    )
    def test_world_query_shape_matrix_returns_finite_upward_surface(
            self, scene, shape_name, convex):
        target = scene.create_primitive(PrimitiveType.Cube, f"Raycast {shape_name} {convex}")
        authored_box = target.get_component("BoxCollider")
        if shape_name == "BoxCollider":
            collider = authored_box
        else:
            assert target.remove_component(authored_box) is True
            collider = target.add_component(shape_name)
        if convex is not None:
            collider.convex = convex
        Physics.sync_transforms()

        hit = Physics.raycast(Vector3(0, 5, 0), Vector3(0, -1, 0), 10.0)

        assert hit is not None
        assert hit.collider.component_id == collider.component_id
        assert math.isfinite(hit.distance)
        assert (hit.normal.x, hit.normal.y, hit.normal.z) == pytest.approx((0, 1, 0), abs=2e-2)


    def test_raycast_all_returns_multiple(self, simulation):
        _make_ground(simulation.scene)
        # Create floating box collider above ground
        box = simulation.scene.create_game_object("FloatingBox")
        box.transform.position = Vector3(0, 5, 0)
        box.add_component("BoxCollider")

        simulation.frames(1)

        hits = Physics.raycast_all(Vector3(0, 50, 0), Vector3(0, -1, 0), 100.0)
        assert len(hits) >= 2  # at least ground + floating box
        distances = [hit.distance for hit in hits]
        assert distances == sorted(distances)

    def test_raycast_all_equal_distance_order_is_stable(self, scene):
        first = scene.create_game_object("EqualDistanceA")
        first.add_component("BoxCollider")
        second = scene.create_game_object("EqualDistanceB")
        second.add_component("BoxCollider")
        Physics.sync_transforms()

        observed = []
        closest = []
        for _ in range(8):
            hits = Physics.raycast_all(Vector3(0, 5, 0), Vector3(0, -1, 0), 10.0)
            matching = [hit for hit in hits if hit.game_object.id in {first.id, second.id}]
            assert len(matching) == 2
            observed.append([(hit.distance, hit.body_id, hit.sub_shape_id) for hit in matching])
            closest.append(Physics.raycast(Vector3(0, 5, 0), Vector3(0, -1, 0), 10.0).body_id)

        assert all(order == observed[0] for order in observed)
        assert [entry[1:] for entry in observed[0]] == sorted(entry[1:] for entry in observed[0])
        assert closest == [min(entry[1] for entry in observed[0])] * len(closest)

    def test_static_non_convex_mesh_returns_triangle_identity(self, scene):
        mesh_object = scene.create_primitive(PrimitiveType.Cube, "RaycastTriangleMesh")
        primitive_collider = mesh_object.get_component("BoxCollider")
        assert mesh_object.remove_component(primitive_collider) is True
        mesh_collider = mesh_object.add_component("MeshCollider")
        assert mesh_collider.convex is False

        Physics.sync_transforms()
        hit = Physics.raycast(Vector3(0, 5, 0), Vector3(0, -1, 0), 10.0)

        assert hit is not None
        assert hit.collider.component_id == mesh_collider.component_id
        assert hit.body_id != 0xFFFFFFFF
        assert hit.sub_shape_id >= 0
        assert hit.triangle_index is not None
        assert 0 <= hit.triangle_index < 12

    def test_static_triangle_mesh_ignores_backfaces_and_keeps_edge_normal_finite(self, scene):
        import numpy as np

        target = scene.create_game_object("OneSidedTriangleSurface")
        renderer = target.add_component("MeshRenderer")
        positions = np.array(
            [[-1, 0, -1], [-1, 0, 1], [1, 0, -1], [1, 0, 1]], dtype=np.float32
        )
        normals = np.tile([0, 1, 0], (4, 1)).astype(np.float32)
        uvs = np.zeros((4, 2), dtype=np.float32)
        indices = np.array([0, 1, 2, 2, 1, 3], dtype=np.uint32)
        renderer.set_inline_mesh_data(positions, normals, uvs, indices)
        collider = target.add_component("MeshCollider")
        Physics.sync_transforms()

        front = Physics.raycast(Vector3(0.999, 5, 0), Vector3(0, -1, 0), 10.0)
        back = Physics.raycast(Vector3(0, -5, 0), Vector3(0, 1, 0), 10.0)

        assert front is not None
        assert front.collider.component_id == collider.component_id
        assert front.normal.y == pytest.approx(1, abs=2e-3)
        assert all(math.isfinite(value) for value in (front.normal.x, front.normal.y, front.normal.z))
        assert back is None

    def test_parent_scale_layer_trigger_and_destroy_share_published_query_state(self, scene):
        parent = scene.create_game_object("ScaledRaycastParent")
        child = scene.create_game_object("FilteredRaycastChild")
        child.set_parent(parent)
        # SetParent preserves world pose like Unity. Change the authored parent
        # scale afterwards so this specifically exercises hierarchy scale
        # propagation into the published collider shape.
        parent.transform.local_scale = Vector3(2, 3, 4)
        child.layer = 6
        collider = child.add_component("BoxCollider")
        collider.is_trigger = True
        Physics.sync_transforms()

        origin = Vector3(0, 10, 0)
        direction = Vector3(0, -1, 0)
        assert Physics.raycast(origin, direction, 20, layer_mask=1 << 5) is None
        assert Physics.raycast(origin, direction, 20, layer_mask=1 << 6, query_triggers=False) is None
        hit = Physics.raycast(origin, direction, 20, layer_mask=1 << 6, query_triggers=True)
        assert hit is not None
        assert hit.collider.component_id == collider.component_id
        assert hit.point.y == pytest.approx(1.5, abs=2e-3)

        scene.destroy_game_object(child)
        scene.process_pending_destroys()
        Physics.sync_transforms()
        assert Physics.raycast(origin, direction, 20, layer_mask=1 << 6, query_triggers=True) is None


class TestOverlapQueries:


    def test_overlap_box_honors_orientation(self, simulation):
        target = simulation.scene.create_game_object("OrientedQueryTarget")
        target.transform.position = Vector3(0, 3, 0)
        target.add_component("SphereCollider")
        simulation.frames(1)

        extents = Vector3(4, 0.25, 0.25)
        collider_id = target.get_component("SphereCollider").component_id
        assert collider_id not in [c.component_id for c in Physics.overlap_box(Vector3(0, 0, 0), extents)]
        quarter_turn_z = quatf(0.0, 0.0, 0.70710678, 0.70710678)
        assert collider_id in [
            c.component_id for c in Physics.overlap_box(Vector3(0, 0, 0), extents, quarter_turn_z)
        ]


class TestShapeCasts:


    def test_raycast_flushes_moved_static_collider_without_fixed_step(self, simulation):
        target = simulation.scene.create_game_object("MovedStaticQueryTarget")
        target.transform.position = Vector3(0, 0, 0)
        target.add_component("BoxCollider")

        simulation.fixed()

        target.transform.position = Vector3(12, 0, 0)
        hit = Physics.raycast(Vector3(12, 5, 0), Vector3(0, -1, 0), 10.0)

        assert hit is not None
        assert hit.game_object.name == "MovedStaticQueryTarget"


class TestContactCallbacks:
    def test_trigger_enter_stay_exit_lifecycle(self, simulation):
        class TriggerProbe(InxComponent):
            events = None

            def awake(self):
                self.events = []

            def on_trigger_enter(self, other):
                self.events.append("enter")

            def on_trigger_stay(self, other):
                self.events.append("stay")

            def on_trigger_exit(self, other):
                self.events.append("exit")

        trigger_object = simulation.scene.create_game_object("LifecycleTrigger")
        trigger = trigger_object.add_component("BoxCollider")
        trigger.size = Vector3(4, 4, 4)
        trigger.is_trigger = True

        mover = simulation.scene.create_game_object("LifecycleMover")
        mover.transform.position = Vector3(8, 0, 0)
        mover.add_component("SphereCollider")
        rigidbody = mover.add_component("Rigidbody")
        rigidbody.is_kinematic = True
        probe = mover.add_component(TriggerProbe)

        simulation.fixed()

        mover.transform.position = Vector3(0, 0, 0)
        Physics.sync_transforms()
        simulation.fixed()
        assert "enter" in probe.events

        simulation.fixed()
        assert "stay" in probe.events

        mover.transform.position = Vector3(8, 0, 0)
        Physics.sync_transforms()
        simulation.fixed()
        assert "exit" in probe.events


class TestLayerCollision:
    def test_ignore_layer_collision_round_trip(self, simulation):
        simulation.fixed()

        Physics.ignore_layer_collision(10, 11, True)
        assert Physics.get_ignore_layer_collision(10, 11) is True
        Physics.ignore_layer_collision(10, 11, False)
        assert Physics.get_ignore_layer_collision(10, 11) is False


class TestColliderCollisionIgnore(_PreparedPhysicsPlay):
    def test_exact_compound_member_can_be_ignored_and_restored(self, scene, _normal_play):
        compound = scene.create_game_object("CompoundGround")
        box = compound.add_component("BoxCollider")
        box.size = Vector3(2, 1, 2)
        sphere = compound.add_component("SphereCollider")
        sphere.center = Vector3(5, 0, 0)
        sphere.radius = 1.0

        box_ball, _ = _make_ball(scene, pos=Vector3(0, 3, 0))
        sphere_ball, sphere_body = _make_ball(scene, pos=Vector3(5, 3, 0))
        sphere_ball_collider = sphere_ball.get_component("SphereCollider")

        Physics.ignore_collision(sphere, sphere_ball_collider)
        assert Physics.get_ignore_collision(sphere_ball_collider, sphere) is True

        box_ball.name = "BoxBall"
        sphere_ball.name = "SphereBall"
        author_box_id = box_ball.id
        runtime = _normal_play.start()
        with _normal_play.scope():
            box_ball = runtime.find("BoxBall")
            sphere_ball = runtime.find("SphereBall")
            compound = runtime.find("CompoundGround")
            assert box_ball is not None and sphere_ball is not None and compound is not None
            assert box_ball.id != author_box_id
            sphere = compound.get_component("SphereCollider")
            sphere_body = sphere_ball.get_component("Rigidbody")
            sphere_ball_collider = sphere_ball.get_component("SphereCollider")
            assert Physics.get_ignore_collision(sphere_ball_collider, sphere) is True
            _normal_play.frames(120)

            assert box_ball.transform.position.y > 0.8
            assert sphere_ball.transform.position.y < -3.0

            sphere_body.position = Vector3(5, 3, 0)
            sphere_body.velocity = Vector3(0, 0, 0)
            Physics.ignore_collision(sphere_ball_collider, sphere, False)
            assert Physics.get_ignore_collision(sphere, sphere_ball_collider) is False
            _normal_play.frames(120)
            assert sphere_ball.transform.position.y > 1.3

    def test_joint_and_game_ignore_own_their_policies_independently(self, scene, _normal_play):
        support = scene.create_game_object("IgnoreSupport")
        support.transform.position = Vector3(0, 3, 0)
        support_body = support.add_component("Rigidbody")
        support_body.is_kinematic = True
        support_collider = support.add_component("BoxCollider")

        body = scene.create_game_object("IgnoreDoor")
        body.transform.position = Vector3(0.75, 3, 0)
        rigidbody = body.add_component("Rigidbody")
        rigidbody.use_gravity = False
        body_collider = body.add_component("BoxCollider")
        hinge = body.add_component("HingeJoint")
        hinge.anchor = Vector3(-0.375, 0, 0)
        hinge.axis = Vector3(0, 0, 1)
        hinge.connected_body = support_body
        _normal_play.add_probe(body)

        Physics.ignore_collision(support_collider, body_collider)
        # The public policy is idempotent; a repeated authoring write cannot
        # create hidden reference-count ownership.
        Physics.ignore_collision(body_collider, support_collider)

        author_body_id = body.id
        runtime = _normal_play.start()
        with _normal_play.scope():
            support = runtime.find("IgnoreSupport")
            body = runtime.find("IgnoreDoor")
            assert support is not None and body is not None
            assert body.id != author_body_id
            support_collider = support.get_component("BoxCollider")
            body_collider = body.get_component("BoxCollider")
            hinge = body.get_component("HingeJoint")
            probe, = body.get_py_components()
            assert type(probe).__module__.startswith("_infernux_runtime_")
            _normal_play.frames(3)
            assert probe.events == []

            hinge.enable_collision = True
            _normal_play.frames(3)
            assert probe.events == []
            assert Physics.get_ignore_collision(support_collider, body_collider) is True

            Physics.ignore_collision(support_collider, body_collider, False)
            _normal_play.frames(3)
            assert len(probe.events) == 1

            # Releasing an already released public policy remains an idempotent
            # state assignment rather than an ownership error.
            Physics.ignore_collision(support_collider, body_collider, False)

    def test_destroyed_collider_does_not_transfer_policy_to_replacement(self, scene, _normal_play):
        first = scene.create_game_object("DestroyIgnored")
        first_collider = first.add_component("BoxCollider")
        second = scene.create_game_object("IgnorePeer")
        second_collider = second.add_component("BoxCollider")
        Physics.ignore_collision(first_collider, second_collider)

        assert first.remove_component(first_collider) is True
        replacement = first.add_component("BoxCollider")
        assert Physics.get_ignore_collision(replacement, second_collider) is False

        # Extend this existing case with the real retained-world release path.
        # Insertion order deliberately invokes Rigidbody.OnDestroy first.
        retained = scene.create_game_object("RetainedRBFirst")
        retained.transform.position = Vector3(20, 0, 0)
        retained_body = retained.add_component("Rigidbody")
        retained_body.use_gravity = False
        retained_collider = retained.add_component("BoxCollider")
        Physics.ignore_collision(retained_collider, second_collider)
        runtime = _normal_play.start()
        with _normal_play.scope():
            retained = runtime.find("RetainedRBFirst")
            peer = runtime.find("IgnorePeer").get_component("BoxCollider")
            retained_collider = retained.get_component("BoxCollider")
            assert Physics.get_ignore_collision(retained_collider, peer) is True
            _normal_play.frames(1)
            empty = runtime.serialize_document()
            empty["objects"] = []
            empty["authoring_identity"] = {"objects": {}, "components": {}}
            token = runtime._commit_document_retaining_world(empty)
            assert token is not None and token.is_active
            try:
                assert runtime.find("RetainedRBFirst") is None
                token.finalize()
                assert not token.is_active
                token.finalize()  # Already settled tokens are inert.
            finally:
                if token.is_active:
                    assert token.rollback()

            # Use only live replacement handles after finalization. A healthy
            # next publication/normal Stop is the externally visible gate;
            # no stale-pointer access or private policy counter is needed.
            replacement = runtime.create_game_object("AfterFinalize")
            replacement.transform.position = Vector3(10, 0, 0)
            replacement_body = replacement.add_component("Rigidbody")
            replacement_body.use_gravity = False
            replacement_collider = replacement.add_component("BoxCollider")
            peer_object = runtime.create_game_object("AfterFinalizePeer")
            peer_object.transform.position = Vector3(14, 0, 0)
            peer = peer_object.add_component("BoxCollider")
            assert Physics.get_ignore_collision(replacement_collider, peer) is False
            Physics.ignore_collision(replacement_collider, peer)
            assert Physics.get_ignore_collision(replacement_collider, peer) is True
            Physics.ignore_collision(replacement_collider, peer, False)
            _normal_play.frames(1)
            velocity = replacement_body.velocity
            assert all(math.isfinite(value) for value in (velocity.x, velocity.y, velocity.z))


def test_jolt_box_crosses_coplanar_mesh_t_junction(scene, _physics_play, monkeypatch):
    import numpy as np

    monkeypatch.setattr(EngineConfig.get(), "physics_collision_steps", 1)
    scene._set_authoring_physics_backend(PhysicsBackend.CPU)
    ground = scene.create_game_object("T-junction floor")
    renderer = ground.add_component("MeshRenderer")
    # The long edge at x=0 is split at z=0 on the right side only.
    vertices = np.array([
        [-2, 0, -2], [-2, 0, 2], [0, 0, -2], [0, 0, 2],
        [0, 0, 0], [2, 0, -2], [2, 0, 0], [2, 0, 2],
    ], dtype=np.float32)
    indices = np.array([0, 1, 2, 2, 1, 3, 2, 4, 5, 5, 4, 6, 4, 3, 6, 6, 3, 7], dtype=np.uint32)
    renderer.set_inline_mesh_data(vertices, np.tile([0, 1, 0], (len(vertices), 1)).astype(np.float32),
                                  np.zeros((len(vertices), 2), dtype=np.float32), indices)
    frictionless = _assign_physic_material(ground.add_component("MeshCollider"), friction=0.0)

    box = scene.create_game_object("Sliding box")
    box.transform.position = Vector3(-0.44, 0.15, 0.05)
    collider = box.add_component("BoxCollider")
    collider.size = Vector3(0.226, 0.226, 0.226)
    collider.physic_material = frictionless
    body = box.add_component("Rigidbody")
    body.mass = 0.35
    body.drag = body.angular_drag = 0.0

    runtime = _physics_play.start()
    with _physics_play.scope():
        dt = 0.02
        SceneManager.instance().set_fixed_time_step(dt)
        Physics.set_gravity(Vector3(0.0, -9.81, 0.0))
        body = runtime.find("Sliding box").get_component("Rigidbody")
        body.velocity = Vector3(1.4, 0.0, 0.0)
        _physics_play.frames(55, dt)
        assert body.position.x > 0.9
        assert body.position.y == pytest.approx(0.113, abs=0.01)
        assert body.velocity.x == pytest.approx(1.4, abs=0.05)


@pytest.mark.parametrize("vertical_speed", (-0.2, 0.2))
def test_gpu_kinematic_support_preserves_contact_through_the_fixed_step(
    scene, _physics_play, monkeypatch, vertical_speed
):
    monkeypatch.setattr(EngineConfig.get(), "physics_collision_steps", 1)
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    platform = scene.create_game_object("Moving platform")
    platform.transform.position = Vector3(0, -0.25, 0)
    platform.add_component("BoxCollider").size = Vector3(4, 0.5, 4)
    platform.add_component("Rigidbody").is_kinematic = True
    block = scene.create_game_object("Carried block")
    block.transform.position = Vector3(0, 0.1, 0)
    block.add_component("BoxCollider").size = Vector3(0.2, 0.2, 0.2)
    carried = block.add_component("Rigidbody")
    carried.drag = carried.angular_drag = 0.0

    runtime = _physics_play.start()
    with _physics_play.scope():
        dt = 0.02
        SceneManager.instance().set_fixed_time_step(dt)
        Physics.set_gravity(Vector3(0, -9.81, 0))
        support = runtime.find("Moving platform").get_component("Rigidbody")
        carried = runtime.find("Carried block").get_component("Rigidbody")
        _physics_play.frames(40, dt)
        support.velocity = carried.velocity = Vector3(0, vertical_speed, 0)
        for steps in (1, 39):
            _physics_play.frames(steps, dt)
            assert support.velocity.y == pytest.approx(vertical_speed, abs=1e-4)
            assert carried.velocity.y == pytest.approx(vertical_speed, abs=1e-3)
            assert carried.position.y - support.position.y == pytest.approx(0.35, abs=3e-4)


class TestRaycastBatch(_PreparedPhysicsPlay):
    @staticmethod
    def _output(capacity, fill=0):
        import numpy as np

        return {
            "hit": np.full(capacity, fill, dtype=np.uint8),
            "point": np.full((capacity, 3), fill, dtype=np.float32),
            "normal": np.full((capacity, 3), fill, dtype=np.float32),
            "distance": np.full(capacity, fill, dtype=np.float32),
            "body_id": np.full(capacity, fill, dtype=np.uint32),
            "sub_shape_id": np.full(capacity, fill, dtype=np.uint32),
            "triangle_index": np.full(capacity, fill, dtype=np.uint32),
            "collider_id": np.full(capacity, fill, dtype=np.uint64),
            "game_object_id": np.full(capacity, fill, dtype=np.uint64),
        }

    def test_reuses_numeric_outputs_and_writes_only_valid_prefix(self, scene):
        import numpy as np

        target = scene.create_game_object("BatchRayTarget")
        target_collider = target.add_component("BoxCollider")
        target_collider.size = Vector3(2, 1, 2)
        Physics.sync_transforms()

        origins = np.array([[0, 5, 0], [5, 5, 0]], dtype=np.float32)
        directions = np.array([[0, -1, 0], [0, -1, 0]], dtype=np.float32)
        output = self._output(4, fill=77)
        identities = {name: id(value) for name, value in output.items()}

        aliased = {**output, "normal": output["point"]}
        with pytest.raises(ValueError, match="output fields must not overlap"):
            PublicPhysics.raycast_batch(origins, directions, aliased, max_distance=10)
        assert all(np.all(array == 77) for array in output.values())

        result = PublicPhysics.raycast_batch(origins, directions, output, max_distance=10)

        assert result is output
        assert {name: id(value) for name, value in output.items() if isinstance(value, np.ndarray)} == identities
        assert output["query_generation"] == int(PublicPhysics.query_generation)
        np.testing.assert_array_equal(output["hit"][:2], [1, 0])
        assert output["distance"][0] == pytest.approx(4.5, abs=1e-4)
        assert math.isinf(float(output["distance"][1]))
        np.testing.assert_allclose(output["point"][0], [0, 0.5, 0], atol=1e-4)
        np.testing.assert_allclose(output["normal"][0], [0, 1, 0], atol=1e-4)
        assert output["collider_id"][0] == target_collider.component_id
        assert output["game_object_id"][0] == target.id
        assert output["triangle_index"][0] == np.iinfo(np.uint32).max
        assert output["collider_id"][1] == 0
        assert output["game_object_id"][1] == 0
        assert output["triangle_index"][1] == np.iinfo(np.uint32).max
        for name, value in output.items():
            if isinstance(value, np.ndarray):
                assert np.all(value[2:] == 77)

    def test_closest_batch_equal_distance_tie_break_is_stable(self, scene):
        """The optimized closest path must not inherit broadphase traversal order."""
        import numpy as np

        first = scene.create_game_object("BatchEqualDistanceA")
        first.add_component("BoxCollider")
        second = scene.create_game_object("BatchEqualDistanceB")
        second.add_component("BoxCollider")
        Physics.sync_transforms()

        origins = np.zeros((64, 3), dtype=np.float32)
        origins[:, 1] = 5.0
        directions = np.zeros_like(origins)
        directions[:, 1] = -1.0
        output = self._output(64)
        expected_body = min(
            hit.body_id
            for hit in Physics.raycast_all(Vector3(0, 5, 0), Vector3(0, -1, 0), 10.0)
            if hit.game_object.id in {first.id, second.id}
        )

        observed = []
        for _ in range(8):
            PublicPhysics.raycast_batch(origins, directions, output, max_distance=10.0)
            assert np.all(output["hit"] == 1)
            observed.append(output["body_id"].copy())

        for body_ids in observed:
            np.testing.assert_array_equal(body_ids, expected_body)

    def test_closest_batch_equal_compound_members_choose_lowest_subshape(self, scene):
        """Equal hits inside one body use sub-shape identity, not BVH order."""
        import numpy as np

        target = scene.create_game_object("BatchEqualCompoundMembers")
        first = target.add_component("BoxCollider")
        second = target.add_component("BoxCollider")
        first.size = Vector3(2, 1, 2)
        second.size = Vector3(2, 1, 2)
        Physics.sync_transforms()

        all_hits = [
            hit for hit in Physics.raycast_all(Vector3(0, 5, 0), Vector3(0, -1, 0), 10.0)
            if hit.game_object.id == target.id
        ]
        assert len(all_hits) == 2
        expected_subshape = min(hit.sub_shape_id for hit in all_hits)

        origins = np.zeros((64, 3), dtype=np.float32)
        origins[:, 1] = 5.0
        directions = np.zeros_like(origins)
        directions[:, 1] = -1.0
        output = self._output(64)
        for _ in range(8):
            PublicPhysics.raycast_batch(origins, directions, output, max_distance=10.0)
            assert np.all(output["hit"] == 1)
            np.testing.assert_array_equal(output["sub_shape_id"], expected_subshape)

    def test_closest_batch_skips_near_backface_and_hits_later_frontface(self, scene):
        """The packed mesh fast path must continue after a rejected backface."""
        import numpy as np

        target = scene.create_game_object("BatchBackfaceBeforeFrontface")
        renderer = target.add_component("MeshRenderer")
        positions = np.array(
            [
                [-1, 1, -1], [-1, 1, 1], [1, 1, -1], [1, 1, 1],
                [-1, 0, -1], [-1, 0, 1], [1, 0, -1], [1, 0, 1],
                [99, 1, -1], [99, 1, 1], [101, 1, -1], [101, 1, 1],
            ],
            dtype=np.float32,
        )
        normals = np.array(
            [[0, -1, 0]] * 4 + [[0, 1, 0]] * 8, dtype=np.float32
        )
        uvs = np.zeros((12, 2), dtype=np.float32)
        # The upper quad is deliberately reversed (back-facing to a downward
        # ray); the lower quad has the accepted winding.
        indices = np.array(
            [
                0, 2, 1, 2, 3, 1,
                4, 5, 6, 6, 5, 7,
                # Cancel the open-mesh signed-volume heuristic without
                # intersecting the query ray, preserving both windings.
                8, 9, 10, 10, 9, 11,
            ],
            dtype=np.uint32,
        )
        renderer.set_inline_mesh_data(positions, normals, uvs, indices)
        collider = target.add_component("MeshCollider")
        Physics.sync_transforms()

        origins = np.zeros((64, 3), dtype=np.float32)
        origins[:, 1] = 5.0
        directions = np.zeros_like(origins)
        directions[:, 1] = -1.0
        output = self._output(64)
        PublicPhysics.raycast_batch(origins, directions, output, max_distance=10.0)

        assert np.all(output["hit"] == 1)
        np.testing.assert_array_equal(output["collider_id"], collider.component_id)
        np.testing.assert_allclose(output["distance"], 5.0, atol=1e-4)
        assert np.all(output["triangle_index"] >= 2)

    def test_closest_batch_normalizes_non_unit_directions_and_keeps_body_identity(self, scene):
        """The unit fast path and cached-body path preserve public ray semantics."""
        import numpy as np

        left = scene.create_game_object("BatchDirectionLeft")
        left.transform.position = Vector3(-2, 0, 0)
        left_collider = left.add_component("BoxCollider")
        right = scene.create_game_object("BatchDirectionRight")
        right.transform.position = Vector3(2, 0, 0)
        right_collider = right.add_component("BoxCollider")
        Physics.sync_transforms()

        # Revisit the left body after querying the right one. This exercises
        # cache replacement while non-unit inputs take the normalization path.
        origins = np.array([[-2, 5, 0], [2, 5, 0], [-2, 5, 0]], dtype=np.float32)
        directions = np.array([[0, -2, 0], [0, -4, 0], [0, -3, 0]], dtype=np.float32)
        output = self._output(3)
        PublicPhysics.raycast_batch(origins, directions, output, max_distance=10.0)

        np.testing.assert_array_equal(output["hit"], 1)
        np.testing.assert_allclose(output["distance"], 4.5, atol=1e-4)
        np.testing.assert_array_equal(
            output["collider_id"],
            [left_collider.component_id, right_collider.component_id, left_collider.component_id],
        )
        np.testing.assert_array_equal(
            output["game_object_id"], [left.id, right.id, left.id]
        )

    def test_closest_batch_normalizes_finite_extreme_direction_without_overflow(self, scene):
        import numpy as np

        target = scene.create_game_object("BatchExtremeDirection")
        collider = target.add_component("BoxCollider")
        Physics.sync_transforms()

        origins = np.array([[0, 5, 0]], dtype=np.float32)
        directions = np.array(
            [[0, -np.finfo(np.float32).max, 0]], dtype=np.float32
        )
        output = self._output(1)

        PublicPhysics.raycast_batch(origins, directions, output, max_distance=10.0)

        assert output["hit"][0] == 1
        assert output["distance"][0] == pytest.approx(4.5, abs=1e-4)
        assert output["collider_id"][0] == collider.component_id

    def test_rejects_insufficient_capacity_before_writing(self, scene):
        import numpy as np

        origins = np.zeros((2, 3), dtype=np.float32)
        directions = np.array([[0, -1, 0], [0, -1, 0]], dtype=np.float32)
        output = self._output(2, fill=91)
        output["normal"] = np.full((1, 3), 91, dtype=np.float32)

        with pytest.raises(ValueError, match="normal.*insufficient capacity"):
            PublicPhysics.raycast_batch(origins, directions, output)
        assert np.all(output["hit"] == 91)

    def test_python_allocation_does_not_scale_with_hit_count(self, scene):
        import gc
        import tracemalloc
        import numpy as np

        target = scene.create_game_object("BatchAllocationTarget")
        collider = target.add_component("BoxCollider")
        collider.size = Vector3(100, 1, 100)
        Physics.sync_transforms()

        count = 256
        origins = np.zeros((count, 3), dtype=np.float32)
        origins[:, 1] = 5
        directions = np.zeros((count, 3), dtype=np.float32)
        directions[:, 1] = -1
        output = self._output(count)
        PublicPhysics.raycast_batch(origins, directions, output)

        gc.collect()
        tracemalloc.start()
        PublicPhysics.raycast_batch(origins, directions, output)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print(f"INFERNUX_RAYCAST_BATCH_PYTHON_PEAK_BYTES={peak}")

        # A result object per ray would exceed this bound by a wide margin.
        # The fixed pybind call frame and returned borrowed dict stay constant.
        assert peak < 32 * 1024

    @pytest.mark.parametrize("backend", [PhysicsBackend.CPU, PhysicsBackend.GPU], ids=["cpu_scene", "gpu_scene"])
    def test_query_generation_changes_only_when_published_physics_state_changes(self, scene, backend, _normal_play):
        scene._set_authoring_physics_backend(backend)
        import numpy as np

        target = scene.create_game_object("QueryGenerationTarget")
        target.add_component("BoxCollider")
        runtime = _normal_play.start()
        with _normal_play.scope():
            target = runtime.find(target.name)
            Physics.sync_transforms()
            initial = int(PublicPhysics.query_generation)

            # Repeating a query boundary with no authored change must keep the
            # same published-world token; consumers can safely retain hit buffers.
            Physics.sync_transforms()
            assert int(PublicPhysics.query_generation) == initial

            target.transform.position = Vector3(0, 2, 0)
            Physics.sync_transforms()
            moved = int(PublicPhysics.query_generation)
            assert moved > initial

            origins = np.array([[0, 5, 0]], dtype=np.float32)
            directions = np.array([[0, -1, 0]], dtype=np.float32)
            output = self._output(1)
            result = PublicPhysics.raycast_batch(origins, directions, output)
            assert int(PublicPhysics.query_generation) == moved
            assert result["query_generation"] == moved
            assert output["hit"][0] == 1

    def test_worker_consumes_published_epoch_and_owner_query_publishes_authored_changes(self, scene, _normal_play):
        """Workers are snapshot-only; the owner query is an authoring safe point."""
        import threading

        import numpy as np

        target = scene.create_game_object("PublishedBatchGround")
        target_collider = target.add_component("BoxCollider")
        target_collider.size = Vector3(2, 1, 2)
        runtime = _normal_play.start()
        with _normal_play.scope():
            target = runtime.find("PublishedBatchGround")
            target_collider = target.get_component("BoxCollider")
            Physics.sync_transforms()
            published_generation = int(PublicPhysics.query_generation)

            # This authored move is intentionally left pending. A Python worker is
            # not an engine safe point and must neither walk SceneManager nor make
            # the pending Transform visible to physics.
            target.transform.position = Vector3(20, 0, 0)
            origins = np.array([[0, 5, 0]], dtype=np.float32)
            directions = np.array([[0, -1, 0]], dtype=np.float32)
            worker_output = self._output(1)
            launch = threading.Event()
            failure = []

            def query():
                try:
                    assert launch.wait(timeout=2)
                    PublicPhysics.raycast_batch(
                        origins, directions, worker_output, max_distance=10, profile=True
                    )
                except BaseException as exc:
                    failure.append(exc)

            worker = threading.Thread(target=query, name="physics-published-epoch")
            worker.start()
            launch.set()
            worker.join(timeout=10)
            assert not worker.is_alive()
            assert failure == []
            assert worker_output["query_generation"] == published_generation
            assert int(PublicPhysics.query_generation) == published_generation
            assert int(worker_output["hit"][0]) == 1
            assert int(worker_output["collider_id"][0]) == target_collider.component_id
            assert int(worker_output["game_object_id"][0]) == target.id
            assert worker_output["profile"]["snapshot_sync_ms"] == 0.0

            # The same API on the owner thread publishes the pending move before
            # entering the native batch. The old ray now misses in a newer epoch.
            owner_output = self._output(1)
            PublicPhysics.raycast_batch(origins, directions, owner_output, max_distance=10)
            assert owner_output["query_generation"] > published_generation
            assert int(PublicPhysics.query_generation) == owner_output["query_generation"]
            assert int(owner_output["hit"][0]) == 0

    def test_large_batch_epoch_serializes_owner_mutation_step_and_destroy(self, scene, _normal_play):
        """A GIL-released batch keeps one coherent epoch while writers make progress."""
        import threading
        import time

        import numpy as np

        target = scene.create_game_object("ConcurrentBatchTarget")
        collider = target.add_component("BoxCollider")
        collider.size = Vector3(2, 1, 2)
        collider_id = collider.component_id
        game_object_id = target.id
        runtime = _normal_play.start()
        with _normal_play.scope():
            target = runtime.find("ConcurrentBatchTarget")
            collider = target.get_component("BoxCollider")
            collider_id = collider.component_id
            game_object_id = target.id
            Physics.sync_transforms()
            published_generation = int(PublicPhysics.query_generation)

            count = 262_144
            origins = np.zeros((count, 3), dtype=np.float32)
            origins[:, 1] = 5.0
            directions = np.zeros_like(origins)
            directions[:, 1] = -1.0
            output = self._output(count)
            entered = threading.Event()
            failure = []

            def query():
                try:
                    entered.set()
                    PublicPhysics.raycast_batch(
                        origins, directions, output, max_distance=10.0, profile=True
                    )
                except BaseException as exc:
                    failure.append(exc)

            worker = threading.Thread(target=query, name="physics-large-published-epoch")
            worker.start()
            assert entered.wait(timeout=2.0)

            # Once the worker enters the >= 65,536-ray native path it releases the
            # GIL and holds the published epoch read lock. These owner writes must
            # wait for that complete epoch instead of mutating Jolt underneath it.
            writer_started = time.perf_counter()
            target.transform.position = Vector3(20, 0, 0)
            Physics.sync_transforms()
            _normal_play.frames(1)
            assert target.remove_component(collider) is True
            Physics.sync_transforms()
            writer_elapsed = time.perf_counter() - writer_started

            worker.join(timeout=20.0)
            assert not worker.is_alive()
            assert failure == []
            assert writer_elapsed < 10.0
            assert output["query_generation"] >= published_generation
            assert output["query_generation"] <= int(PublicPhysics.query_generation)

            # One batch may observe either side of the owner mutation, but never a
            # mixture. Published numeric identities remain valid after destruction.
            hit_values = np.unique(output["hit"])
            assert len(hit_values) == 1
            if int(hit_values[0]) == 1:
                np.testing.assert_array_equal(output["collider_id"], collider_id)
                np.testing.assert_array_equal(output["game_object_id"], game_object_id)
            else:
                np.testing.assert_array_equal(output["collider_id"], 0)
                np.testing.assert_array_equal(output["game_object_id"], 0)

            final_output = self._output(1)
            PublicPhysics.raycast_batch(
                origins[:1], directions[:1], final_output, max_distance=10.0
            )
            assert int(final_output["hit"][0]) == 0

    def test_compound_trigger_filter_uses_published_subshape_identity(self, scene):
        import numpy as np

        target = scene.create_game_object("PublishedCompoundIdentity")
        solid = target.add_component("BoxCollider")
        solid.center = Vector3(0, 0, 0)
        trigger = target.add_component("BoxCollider")
        trigger.center = Vector3(0, 2, 0)
        trigger.is_trigger = True
        Physics.sync_transforms()

        origins = np.array([[0, 5, 0]], dtype=np.float32)
        directions = np.array([[0, -1, 0]], dtype=np.float32)
        output = self._output(1)
        PublicPhysics.raycast_batch(
            origins, directions, output, max_distance=10, query_triggers=False
        )

        # The mixed compound is not a body-level sensor. Filtering therefore
        # depends on the immutable per-subshape trigger/identity publication,
        # not a parallel read of mutable Collider fields.
        assert int(output["hit"][0]) == 1
        assert int(output["collider_id"][0]) == solid.component_id
        assert int(output["game_object_id"][0]) == target.id
        assert output["distance"][0] == pytest.approx(4.5, abs=1e-4)

    @pytest.mark.parametrize("backend", [PhysicsBackend.CPU, PhysicsBackend.GPU], ids=["cpu_scene", "gpu_scene"])
    def test_profile_contract_and_disabled_profile_cleanup(self, scene, backend, _normal_play):
        scene._set_authoring_physics_backend(backend)
        import numpy as np

        target = scene.create_game_object("ProfileBatchGround")
        target.add_component("BoxCollider")
        runtime = _normal_play.start()
        with _normal_play.scope():
            target = runtime.find(target.name)
            Physics.sync_transforms()
            origins = np.array([[0, 5, 0], [50, 5, 0]], dtype=np.float32)
            directions = np.array([[0, -1, 0], [0, -1, 0]], dtype=np.float32)
            output = self._output(2)

            result = PublicPhysics.raycast_batch(origins, directions, output, max_distance=10, profile=True)
            profile = result["profile"]
            timing_fields = {
                "input_validation_ms", "snapshot_sync_ms", "snapshot_lock_wait_ms",
                "dispatch_wall_ms", "jolt_query_cpu_ms", "broadphase_filter_lock_cpu_ms",
                "narrowphase_cpu_ms", "result_sort_filter_cpu_ms", "hit_publish_cpu_ms",
                "output_publish_ms",
            }
            count_fields = {"broadphase_candidates", "narrowphase_hits", "published_hits"}
            assert set(profile) == timing_fields | count_fields
            assert all(isinstance(profile[name], float) and profile[name] >= 0.0 for name in timing_fields)
            assert all(isinstance(profile[name], int) and profile[name] >= 0 for name in count_fields)
            assert profile["published_hits"] == int(output["hit"].sum()) == 1
            if backend == PhysicsBackend.CPU:
                assert profile["narrowphase_hits"] >= profile["published_hits"]
                assert profile["broadphase_candidates"] >= 1
            else:
                # The GPU receipt reports final rows; it has no diagnostic
                # candidate/raw-hit counters. Unmeasured fields remain zero.
                assert profile["narrowphase_hits"] == 0
                assert profile["broadphase_candidates"] == 0

            PublicPhysics.raycast_batch(origins, directions, output, max_distance=10, profile=False)
            assert "profile" not in output

    def test_collision_callback_queries_after_fixed_epoch_publication(self, scene, _normal_play):
        """Script contact callbacks run after Step releases the write epoch."""
        ground = _make_ground(scene)
        ball, rigidbody = _make_ball(scene, pos=Vector3(0, 0.75, 0))
        rigidbody.use_gravity = False

        class QueryFromContact(InxComponent):
            def awake(self):
                self.hit = None

            def on_collision_enter(self, _collision):
                self.hit = PublicPhysics.raycast(
                    Vector3(0, 5, 0), Vector3(0, -1, 0), 10
                )

        runtime = _normal_play.start()
        with _normal_play.scope():
            ground = runtime.find("Ground")
            ball = runtime.find("Ball")
            probe = ball.add_component(QueryFromContact)
            _normal_play.frames(1, SceneManager.instance().get_fixed_time_step())

            assert probe.hit is not None
            assert probe.hit.game_object.id in {ground.id, ball.id}

    def test_disable_and_reenable_publish_distinct_query_epochs(self, scene):
        target = scene.create_game_object("QueryEpochDisableTarget")
        collider = target.add_component("BoxCollider")
        Physics.sync_transforms()
        origin = Vector3(0, 5, 0)
        direction = Vector3(0, -1, 0)
        enabled_generation = int(PublicPhysics.query_generation)
        assert PublicPhysics.raycast(origin, direction, 10) is not None

        collider.enabled = False
        Physics.sync_transforms()
        disabled_generation = int(PublicPhysics.query_generation)
        assert disabled_generation > enabled_generation
        assert PublicPhysics.raycast(origin, direction, 10) is None

        collider.enabled = True
        Physics.sync_transforms()
        assert int(PublicPhysics.query_generation) > disabled_generation
        hit = PublicPhysics.raycast(origin, direction, 10)
        assert hit is not None
        assert hit.collider.component_id == collider.component_id

class TestIncrementalTransformSync:
    def test_mesh_cooking_cache_reuses_identical_geometry(self, scene):
        NativeMeshCollider.clear_cooking_cache()
        first = scene.create_primitive(PrimitiveType.Cube, "CachedMeshA")
        second = scene.create_primitive(PrimitiveType.Cube, "CachedMeshB")
        first_mesh = first.add_component("MeshCollider")
        Physics.sync_transforms()
        # This checks reuse of a completed cache entry, separate from waiting
        # for the same in-flight cook.
        second_mesh = second.add_component("MeshCollider")

        Physics.sync_transforms()

        stats = NativeMeshCollider.get_cooking_cache_stats()
        assert stats["misses"] == 1
        assert stats["hits"] >= 1
        assert stats["async_submissions"] == 1
        assert stats["pending"] == 0
        assert first_mesh.is_cooking is False
        assert second_mesh.is_cooking is False
        assert first_mesh.shape_error == ""
        assert second_mesh.shape_error == ""

    def test_mesh_geometry_change_invalidates_pending_cook(self, scene):
        NativeMeshCollider.clear_cooking_cache()
        game_object = scene.create_primitive(PrimitiveType.Cube, "ChangingMesh")
        renderer = game_object.get_component("MeshRenderer")
        mesh = game_object.add_component("MeshCollider")
        Physics.sync_transforms()

        renderer.set_primitive_mesh(PrimitiveType.Sphere)
        assert mesh.is_cooking is True
        assert NativeMeshCollider.get_cooking_cache_stats()["pending"] == 1

        # Returning to the cached cube invalidates this collider's sphere
        # revision without cancelling the shared immutable worker payload.
        renderer.set_primitive_mesh(PrimitiveType.Cube)
        assert mesh.is_cooking is False
        Physics.sync_transforms()

        stats = NativeMeshCollider.get_cooking_cache_stats()
        assert stats["pending"] == 0
        assert stats["async_submissions"] == 2
        assert mesh.is_cooking is False
        assert mesh.shape_error == ""


    def test_pose_readback_only_visits_active_bodies(self, simulation):
        Physics.set_gravity(Vector3(0, 0, 0))
        rigidbodies = [
            _make_ball(simulation.scene, pos=Vector3(index * 3.0, 5, 0), radius=0.5)[1]
            for index in range(24)
        ]
        simulation.fixed()

        for rigidbody in rigidbodies:
            rigidbody.sleep()
        simulation.fixed()
        sleeping = []
        simulation.fixed(observe=sleeping.append)
        assert max(item["rigidbody_sync_candidates"] for item in sleeping) == 0
        assert max(item["interpolation_candidates"] for item in sleeping) == 0

        from infernux.lib import RigidbodyInterpolation
        rigidbodies[7].interpolation = RigidbodyInterpolation.Interpolate
        rigidbodies[7].velocity = Vector3(1, 0, 0)
        moving = []
        simulation.fixed(observe=moving.append)
        assert max(item["rigidbody_sync_candidates"] for item in moving) == 1
        assert max(item["interpolation_candidates"] for item in moving) == 1
        assert rigidbodies[7].position.x > 21

    def test_only_changed_collider_is_considered(self, simulation):
        objects = []
        for index in range(64):
            game_object = simulation.scene.create_game_object(f"StaticCollider{index}")
            game_object.transform.position = Vector3(float(index * 2), 0, 0)
            game_object.add_component("BoxCollider")
            objects.append(game_object)

        sm = SceneManager.instance()
        Physics.sync_transforms()

        simulation.fixed()
        assert sm.get_last_collider_sync_candidate_count() == 0

        objects[17].transform.position = Vector3(34, 3, 0)
        frames = []
        simulation.fixed(observe=frames.append)
        hit = Physics.raycast(Vector3(34, 6, 0), Vector3(0, -1, 0), 10)
        assert hit is not None
        assert hit.point.y == pytest.approx(3.5)
        assert sum(frame["collider_sync_candidates"] for frame in frames) == 1

    def test_dynamic_scale_change_rebuilds_shape_through_dirty_actor(self, simulation):
        Physics.set_gravity(Vector3(0, 0, 0))
        game_object, rigidbody = _make_ball(simulation.scene, pos=Vector3(0, 5, 0), radius=0.5)
        simulation.fixed()

        collider_id = game_object.get_component("SphereCollider").component_id
        assert collider_id in {
            collider.component_id
            for collider in Physics.overlap_sphere(Vector3(0, 5, 0), 0.1)
        }
        initial = {
            collider.component_id
            for collider in Physics.overlap_sphere(Vector3(1.5, 5, 0), 0.1)
        }
        assert collider_id not in initial
        game_object.transform.local_scale = Vector3(4, 4, 4)
        simulation.fixed()
        scaled = {
            collider.component_id
            for collider in Physics.overlap_sphere(Vector3(1.5, 5, 0), 0.1)
        }
        assert collider_id in scaled


class TestPrimitiveColliderAlignment:
    def test_cylinder_uses_y_as_its_height_axis(self, simulation):
        cylinder = simulation.scene.create_primitive(PrimitiveType.Cylinder, "VerticalCylinder")
        cylinder.transform.position = Vector3(8, 1, 0)
        collider = cylinder.get_component("CylinderCollider")
        collider.height = 3.0
        collider.radius = 0.5

        Physics.sync_transforms()
        simulation.fixed()

        top_hit = Physics.raycast(Vector3(8, 4, 0), Vector3(0, -1, 0), 4.0)
        assert top_hit is not None
        assert top_hit.game_object.name == "VerticalCylinder"
        assert top_hit.distance == pytest.approx(1.5, abs=0.02)

        side_hit = Physics.raycast(Vector3(6, 1, 0), Vector3(1, 0, 0), 4.0)
        assert side_hit is not None
        assert side_hit.game_object.name == "VerticalCylinder"
        assert side_hit.distance == pytest.approx(1.5, abs=0.02)

    def test_sphere_and_capsule_native_shapes_match_builtin_mesh_dimensions(self, simulation):
        sphere = simulation.scene.create_primitive(PrimitiveType.Sphere, "AlignedSphere")
        assert sphere.get_component("SphereCollider") is not None

        capsule = simulation.scene.create_primitive(PrimitiveType.Capsule, "AlignedCapsule")
        capsule.transform.position = Vector3(3, 0, 0)
        assert capsule.get_component("CapsuleCollider") is not None

        Physics.sync_transforms()
        simulation.fixed()

        sphere_hit = Physics.raycast(Vector3(-2, 0, 0), Vector3(1, 0, 0), 4.0)
        assert sphere_hit is not None
        assert sphere_hit.game_object.name == "AlignedSphere"
        assert sphere_hit.distance == pytest.approx(1.5, abs=0.02)

        capsule_top_hit = Physics.raycast(Vector3(3, 3, 0), Vector3(0, -1, 0), 4.0)
        assert capsule_top_hit is not None
        assert capsule_top_hit.game_object.name == "AlignedCapsule"
        assert capsule_top_hit.distance == pytest.approx(2.0, abs=0.02)

        capsule_side_hit = Physics.raycast(Vector3(1, 0, 0), Vector3(1, 0, 0), 4.0)
        assert capsule_side_hit is not None
        assert capsule_side_hit.game_object.name == "AlignedCapsule"
        assert capsule_side_hit.distance == pytest.approx(1.5, abs=0.02)


class TestCompoundCollider:
    def test_detached_collider_does_not_allocate_actor(self, scene):
        initial_count = Physics.get_actor_count()
        detached = NativeBoxCollider()
        assert detached.serialize()
        assert Physics.get_actor_count() == initial_count

    def test_compound_uses_one_generational_actor_slot(self, scene):
        initial_count = Physics.get_actor_count()
        compound = scene.create_game_object("ActorSlot")
        primary = compound.add_component("BoxCollider")
        secondary = compound.add_component("SphereCollider")

        assert Physics.get_actor_count() == initial_count + 1
        assert compound.remove_component(secondary) is True
        assert Physics.get_actor_count() == initial_count + 1
        assert compound.remove_component(primary) is True
        assert Physics.get_actor_count() == initial_count

    def test_non_primary_collider_geometry_rebuilds_shared_shape(self, simulation):
        game_object = simulation.scene.create_game_object("Compound")
        game_object.add_component("BoxCollider")
        sphere = game_object.add_component("SphereCollider")
        sphere.radius = 0.5
        sphere.center = Vector3(5, 0, 0)

        simulation.fixed()

        initial = Physics.raycast(Vector3(5, 5, 0), Vector3(0, -1, 0), 10.0)
        assert initial is not None
        assert initial.collider.component_id == sphere.component_id

        sphere.center = Vector3(10, 0, 0)
        moved = Physics.raycast(Vector3(10, 5, 0), Vector3(0, -1, 0), 10.0)
        assert moved is not None
        assert moved.collider.component_id == sphere.component_id

    def test_mixed_trigger_query_filters_per_subshape(self, simulation):
        game_object = simulation.scene.create_game_object("MixedCompound")
        solid = game_object.add_component("BoxCollider")
        trigger = game_object.add_component("SphereCollider")
        trigger.center = Vector3(8, 0, 0)
        trigger.radius = 1.0
        trigger.is_trigger = True

        simulation.fixed()

        solid_hit = Physics.raycast(
            Vector3(0, 5, 0), Vector3(0, -1, 0), 10.0,
            query_triggers=False,
        )
        assert solid_hit is not None
        assert solid_hit.collider.component_id == solid.component_id

        trigger_hit = Physics.raycast(
            Vector3(8, 5, 0), Vector3(0, -1, 0), 10.0,
            query_triggers=False,
        )
        assert trigger_hit is None

    def test_mixed_trigger_preserves_solid_response(self, simulation):
        compound = simulation.scene.create_game_object("MixedResponse")
        solid = compound.add_component("BoxCollider")
        solid.size = Vector3(4, 1, 4)
        trigger = compound.add_component("SphereCollider")
        trigger.center = Vector3(8, 2, 0)
        trigger.radius = 2.0
        trigger.is_trigger = True

        landing_ball, _ = _make_ball(simulation.scene, pos=Vector3(0, 5, 0))
        passing_ball, _ = _make_ball(simulation.scene, pos=Vector3(8, 6, 0))

        simulation.frames(120)

        assert landing_ball.transform.position.y > 0.0
        assert passing_ball.transform.position.y < 0.0

    def test_reenable_non_primary_collider_takes_actor_ownership(self, simulation):
        compound = simulation.scene.create_game_object("ReenabledCompound")
        primary = compound.add_component("BoxCollider")
        secondary = compound.add_component("SphereCollider")

        simulation.fixed()

        primary.enabled = False
        secondary.enabled = False
        compound.transform.position = Vector3(12, 0, 0)
        secondary.enabled = True
        simulation.fixed()

        hit = Physics.raycast(Vector3(12, 5, 0), Vector3(0, -1, 0), 10.0)
        assert hit is not None
        assert hit.collider.component_id == secondary.component_id

    def test_removing_secondary_collider_keeps_actor_body_alive(self, simulation):
        compound = simulation.scene.create_game_object("RemovedCompoundChild")
        primary = compound.add_component("BoxCollider")
        secondary = compound.add_component("SphereCollider")
        secondary.center = Vector3(6, 0, 0)

        simulation.fixed()

        assert compound.remove_component(secondary) is True
        simulation.fixed()

        primary_hit = Physics.raycast(Vector3(0, 5, 0), Vector3(0, -1, 0), 10.0)
        removed_hit = Physics.raycast(Vector3(6, 5, 0), Vector3(0, -1, 0), 10.0)
        assert primary_hit is not None
        assert primary_hit.collider.component_id == primary.component_id
        assert removed_hit is None


def test_gpu_avbd_high_mass_ratio_pendulum_momentum_matches_cpu(scene, _physics_play, monkeypatch):
    import numpy as np

    # Use the native Jolt reference even when another project has applied its solver settings.
    config = EngineConfig.get()
    monkeypatch.setattr(config, "physics_collision_steps", 1)
    monkeypatch.setattr(config, "physics_velocity_steps", 10)
    monkeypatch.setattr(config, "physics_position_steps", 4)
    dt = 0.02

    ground = scene.create_game_object("FoundryGround")
    ground.transform.position = Vector3(0.0, -0.25, 0.0)
    ground.add_component("BoxCollider").size = Vector3(12.0, 0.5, 12.0)

    brick_names = []
    cos45 = math.sqrt(0.5)
    sin45 = math.sqrt(0.5)
    # 5x6x3 rotated brick stack (90 bricks * 0.35 kg = 31.5 kg total vs 920 kg pendulum = 2628:1 per-brick ratio).
    for layer in range(6):
        for row in range(5):
            for col in range(3):
                lx = (row - 2) * 0.232
                lz = (col - 1) * 0.232
                wx = lx * cos45 + lz * sin45
                wz = -lx * sin45 + lz * cos45
                wy = 0.116 + layer * 0.230
                name = f"StackBrick_{layer}_{row}_{col}"
                brick = scene.create_game_object(name)
                brick.transform.position = Vector3(wx, wy, wz)
                brick.transform.euler_angles = Vector3(0.0, 45.0, 0.0)
                brick.add_component("BoxCollider").size = Vector3(0.226, 0.226, 0.226)
                rb = brick.add_component("Rigidbody")
                rb.mass = 0.35
                rb.drag = 0.0
                rb.angular_drag = 0.05
                brick_names.append(name)

    pivot_world = np.array([-0.55, 4.15, 0.0], dtype=np.float64)
    arm_len = 3.5
    angle = math.radians(52.0)
    bob_pos = Vector3(
        float(pivot_world[0] - arm_len * math.sin(angle)),
        float(pivot_world[1] - arm_len * math.cos(angle)),
        0.0,
    )
    hammer = scene.create_game_object("IronPendulum")
    hammer.transform.position = bob_pos
    hammer.transform.euler_angles = Vector3(0.0, 0.0, -52.0)
    hammer.add_component("BoxCollider").size = Vector3(0.75, 0.75, 0.75)
    hammer_rb = hammer.add_component("Rigidbody")
    hammer_rb.mass = 920.0
    hammer_rb.drag = 0.0
    hammer_rb.angular_drag = 0.02
    hinge = hammer.add_component("HingeJoint")
    hinge.anchor = Vector3(0.0, arm_len, 0.0)
    hinge.axis = Vector3(0.0, 0.0, 1.0)

    def run_backend(backend):
        scene._set_authoring_physics_backend(backend)
        runtime = _physics_play.start()
        try:
            with _physics_play.scope():
                SceneManager.instance().set_fixed_time_step(dt)
                Physics.set_gravity(Vector3(0.0, -9.81, 0.0))
                bricks = [runtime.find(n).get_component("Rigidbody") for n in brick_names]
                bob = runtime.find("IronPendulum").get_component("Rigidbody")
                bob_tf = runtime.find("IronPendulum").transform

                peak_px = 0.0
                peak_ke_y = 0.0
                max_pin_drift = 0.0
                min_hammer_vx_after_hit = 1e9
                hit_seen = False

                for _ in range(75):
                    _physics_play.frames(1, dt)
                    state = PublicPhysics.get_rigidbody_states(bricks, fields=("position", "linear_velocity"))
                    vel = state["linear_velocity"]
                    pos = state["position"]
                    assert np.isfinite(vel).all() and np.isfinite(pos).all()
                    px = float(np.sum(vel[:, 0]) * 0.35)
                    ke_y = float(0.5 * 0.35 * np.sum(vel[:, 1] ** 2))
                    peak_px = max(peak_px, px)
                    peak_ke_y = max(peak_ke_y, ke_y)
                    if px > 25.0:
                        hit_seen = True
                        min_hammer_vx_after_hit = min(min_hammer_vx_after_hit, float(bob.velocity.x))

                    up = bob_tf.up
                    p = bob.position
                    current_pin = np.array([p.x + up.x * arm_len, p.y + up.y * arm_len, p.z + up.z * arm_len])
                    max_pin_drift = max(max_pin_drift, float(np.linalg.norm(current_pin - pivot_world)))

                return peak_px, peak_ke_y, max_pin_drift, hit_seen, min_hammer_vx_after_hit
        finally:
            _physics_play.stop()

    cpu_px, cpu_ke_y, cpu_drift, cpu_hit, _ = run_backend(PhysicsBackend.CPU)
    gpu_px, gpu_ke_y, gpu_drift, gpu_hit, gpu_min_hammer_vx = run_backend(PhysicsBackend.GPU)

    assert cpu_hit and gpu_hit
    assert gpu_drift < 0.02 and cpu_drift < 0.02
    # Heavy pendulum must plow forward through the 2628:1 brick stack without bouncing backward or exploding vertically.
    assert gpu_px >= 0.75 * cpu_px
    assert gpu_px <= 1.35 * cpu_px
    assert gpu_ke_y < max(80.0, 2.5 * cpu_ke_y)
    assert gpu_min_hammer_vx > 0.5


def test_unedited_gpu_body_reads_bypass_burst_spawn_and_joint_edits(scene, _physics_play):
    import numpy as np

    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    for name, x in (("ObserverStone", 0.0), ("EditedStone", 4.0), ("AnchorStone", 8.0)):
        obj = scene.create_game_object(name)
        obj.transform.position = Vector3(x, 6.0, 0.0)
        box = obj.add_component("BoxCollider")
        box.size = Vector3(1.0, 1.0, 1.0)
        rb = obj.add_component("Rigidbody")
        rb.use_gravity = False
        rb.mass = 2.0
        rb.drag = 0.0
        rb.angular_drag = 0.05

    runtime = _physics_play.start()
    with _physics_play.scope():
        dt = SceneManager.instance().get_fixed_time_step()
        observer_obj = runtime.find("ObserverStone")
        edited_obj = runtime.find("EditedStone")
        anchor_obj = runtime.find("AnchorStone")
        observer = observer_obj.get_component("Rigidbody")
        edited = edited_obj.get_component("Rigidbody")
        anchor = anchor_obj.get_component("Rigidbody")
        observer.velocity = Vector3(1.5, 0.0, 0.0)
        _physics_play.frames(1, dt)

        expected_x = float(observer.position.x)
        records = []

        class Burstprobe(InxComponent):
            def fixed_update(self, _dt):
                if getattr(self, "ran_fixed", False):
                    return
                self.ran_fixed = True
                # Spawn new debris bodies, attach a FixedJoint, and mutate EditedStone,
                # then read unedited ObserverStone and AnchorStone mid-burst.
                debris = runtime.create_game_object("BurstDebris")
                debris.active = False
                debris.transform.position = Vector3(12.0, 6.0, 0.0)
                dbox = debris.add_component("BoxCollider")
                dbox.size = Vector3(0.5, 0.5, 0.5)
                drb = debris.add_component("Rigidbody")
                drb.use_gravity = False
                drb.mass = 0.5
                drb.drag = 0.1
                drb.angular_drag = 0.2
                debris.active = True
                drb.velocity = Vector3(0.0, 2.0, 0.0)

                joint = anchor_obj.add_component("FixedJoint")
                joint.connected_body = edited
                edited.velocity = Vector3(0.0, 5.0, 0.0)

                obs_pos = tuple(observer.position)
                obs_vel = tuple(observer.velocity)
                batch = PublicPhysics.get_rigidbody_states(
                    [observer, anchor], fields=("position", "linear_velocity")
                )
                edited_vel = tuple(edited.velocity)
                records.append(("fixed", obs_pos, obs_vel, batch["position"].copy(), batch["linear_velocity"].copy(), edited_vel))

            def update(self, _dt):
                if getattr(self, "ran_update", False):
                    return
                self.ran_update = True
                extra = runtime.create_game_object("UpdateDebris")
                extra.transform.position = Vector3(16.0, 6.0, 0.0)
                extra.add_component("BoxCollider")
                erb = extra.add_component("Rigidbody")
                erb.use_gravity = False
                edited.add_force(Vector3(0.0, 0.0, 4.0), ForceMode.Impulse)
                records.append(("update", tuple(observer_obj.transform.position), tuple(observer.velocity)))

        observer_obj.add_component(Burstprobe)
        _physics_play.frames(1, dt)

        fixed_rec = next(r for r in records if r[0] == "fixed")
        update_rec = next(r for r in records if r[0] == "update")
        assert fixed_rec[1] == pytest.approx((expected_x, 6.0, 0.0), abs=1e-4)
        assert fixed_rec[2] == pytest.approx((1.5, 0.0, 0.0), abs=1e-4)
        np.testing.assert_allclose(fixed_rec[3], [[expected_x, 6.0, 0.0], [8.0, 6.0, 0.0]], atol=1e-4)
        np.testing.assert_allclose(fixed_rec[4], [[1.5, 0.0, 0.0], [0.0, 0.0, 0.0]], atol=1e-4)
        assert fixed_rec[5] == pytest.approx((0.0, 5.0, 0.0), abs=1e-4)
        assert update_rec[1][0] == pytest.approx(expected_x + 1.5 * dt, abs=1e-3)
        assert update_rec[2] == pytest.approx((1.5, 0.0, 0.0), abs=1e-4)


def test_prepare_and_get_rigidbody_states_multi_sequence_ring_cache(scene, _physics_play):
    """Alternating body sequences reuse C++ prepare/get ring-cache slots and invalidate retired bodies."""
    import numpy as np
    from infernux.components.builtin import BoxCollider as PublicBoxCollider
    from infernux.components.builtin import Rigidbody as PublicRigidbody

    sm = SceneManager.instance()

    group_a = []
    group_b = []
    for idx in range(3):
        go_a = scene.create_game_object(f"GroupA_{idx}")
        go_a.transform.position = Vector3(float(idx) * 2.0, 4.0, 0.0)
        box_a = go_a.add_component(PublicBoxCollider)
        assert go_a.get_component(PublicBoxCollider) is box_a
        rb_a = go_a.add_component(PublicRigidbody)
        assert go_a.get_component(PublicRigidbody) is rb_a
        rb_a.use_gravity = False
        group_a.append(rb_a)

        go_b = scene.create_game_object(f"GroupB_{idx}")
        go_b.transform.position = Vector3(float(idx) * 2.0, 8.0, 0.0)
        go_b.add_component(PublicBoxCollider)
        rb_b = go_b.add_component(PublicRigidbody)
        rb_b.use_gravity = False
        group_b.append(rb_b)

    dt = sm.get_fixed_time_step()
    runtime = _physics_play.start()
    with _physics_play.scope():
        live_a = [runtime.find(f"GroupA_{idx}").get_component(PublicRigidbody) for idx in range(3)]
        live_b = [runtime.find(f"GroupB_{idx}").get_component(PublicRigidbody) for idx in range(3)]
        for idx, rb in enumerate(live_a):
            rb.velocity = Vector3(float(idx + 1), 0.0, 0.0)
        for idx, rb in enumerate(live_b):
            rb.velocity = Vector3(0.0, float(idx + 2), 0.0)

        fields = ("position", "linear_velocity")
        sel_a = PublicPhysics.prepare_rigidbody_states(live_a, fields=fields)
        sel_b = PublicPhysics.prepare_rigidbody_states(tuple(live_b), fields=fields)
        _physics_play.frames(1, dt)

        read_a1 = PublicPhysics.get_rigidbody_states(live_a, fields=fields)
        read_b1 = PublicPhysics.get_rigidbody_states(tuple(live_b), fields=fields)
        read_a2 = PublicPhysics.get_rigidbody_states(sel_a)
        read_b2 = PublicPhysics.get_rigidbody_states(sel_b)
        np.testing.assert_allclose(read_a1["position"], read_a2["position"], atol=1e-5)
        np.testing.assert_allclose(read_b1["linear_velocity"], read_b2["linear_velocity"], atol=1e-5)

        # Re-prepare both alternating sequences to exercise ring-cache hits.
        PublicPhysics.prepare_rigidbody_states(live_a, fields=fields)
        PublicPhysics.prepare_rigidbody_states(tuple(live_b), fields=fields)
        _physics_play.frames(1, dt)
        read_a3 = PublicPhysics.get_rigidbody_states(live_a, fields=fields)
        assert read_a3["position"][0, 0] > read_a1["position"][0, 0]


def test_configure_rigidbody_batch_and_multi_body_angular_ccd(scene, _physics_play):
    """configure_rigidbody_batch configures and activates pooled bodies; multi-group angular CCD arrests impacts."""
    import numpy as np
    from infernux.components.builtin import BoxCollider as PublicBoxCollider
    from infernux.components.builtin import Rigidbody as PublicRigidbody
    from infernux.components.builtin.rigidbody import CollisionDetectionMode

    sm = SceneManager.instance()
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)

    floor = scene.create_game_object("Floor")
    floor.transform.position = Vector3(0.0, -0.5, 0.0)
    floor_box = floor.add_component(PublicBoxCollider)
    floor_box.size = Vector3(40.0, 1.0, 40.0)

    dt = sm.get_fixed_time_step()
    runtime = _physics_play.start()
    with _physics_play.scope():
        count = 12
        pooled = []
        for idx in range(count):
            obj = runtime.create_game_object(f"Pooled_{idx}")
            obj.active = False
            obj.add_component(PublicBoxCollider)
            rb = obj.add_component(PublicRigidbody)
            rb.collision_detection_mode = CollisionDetectionMode.Continuous
            pooled.append(obj)

        positions = np.zeros((count, 3), dtype=np.float32)
        positions[:, 0] = np.linspace(-5.5, 5.5, count, dtype=np.float32)
        positions[:, 1] = 0.6
        rotations = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (count, 1))
        sizes = np.full((count, 3), 0.3, dtype=np.float32)
        masses = np.linspace(0.5, 1.6, count, dtype=np.float32)
        drags = np.full(count, 0.05, dtype=np.float32)
        ang_drags = np.full(count, 0.25, dtype=np.float32)
        velocities = np.zeros((count, 3), dtype=np.float32)
        velocities[:6, 1] = -35.0  # Fast downward impact against thin floor
        velocities[6:, 1] = 0.0    # Resting/slow Continuous bodies pruned before BVH sweep
        ang_velocities = np.zeros((count, 3), dtype=np.float32)
        ang_velocities[:6, 2] = 12.0
        names = [f"Debris_{idx}" for idx in range(count)]

        collider_ids = PublicPhysics.configure_rigidbody_batch(
            pooled, positions, rotations, sizes, masses, drags, ang_drags, velocities, ang_velocities, names=names
        )
        assert len(collider_ids) == count
        for idx, obj in enumerate(pooled):
            assert obj.active
            assert obj.name == f"Debris_{idx}"
            assert obj.get_component(PublicBoxCollider).component_id == collider_ids[idx]

        # Also test return_body_ids=True + uint64 component_id state prepare/read fast paths.
        extra = runtime.create_game_object("Pooled_Extra")
        extra.active = False
        extra.add_component(PublicBoxCollider)
        extra.add_component(PublicRigidbody)
        col_arr, rb_arr = PublicPhysics.configure_rigidbody_batch(
            [extra],
            np.array([[8.0, 2.0, 0.0]], dtype=np.float32),
            np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
            np.array([[0.4, 0.4, 0.4]], dtype=np.float32),
            np.array([1.0], dtype=np.float32),
            np.array([0.05], dtype=np.float32),
            np.array([0.25], dtype=np.float32),
            np.array([[1.5, 0.0, 0.0]], dtype=np.float32),
            np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
            return_body_ids=True,
        )
        assert col_arr.dtype == np.uint64 and rb_arr.dtype == np.uint64
        assert int(col_arr[0]) == extra.get_component(PublicBoxCollider).component_id
        assert int(rb_arr[0]) == extra.get_component(PublicRigidbody).component_id

        all_rb_ids = np.array(
            [obj.get_component(PublicRigidbody).component_id for obj in pooled] + [int(rb_arr[0])],
            dtype=np.uint64,
        )
        # Activation registers the new bodies with the solver on the first fixed step.
        _physics_play.frames(1, dt)
        PublicPhysics.prepare_rigidbody_states_ids(all_rb_ids, fields=("position", "linear_velocity"))
        _physics_play.frames(2, dt)
        out_buf = {
            "position": np.empty((count + 1, 3), dtype=np.float32),
            "linear_velocity": np.empty((count + 1, 3), dtype=np.float32),
        }
        id_states = PublicPhysics.get_rigidbody_states_ids(
            all_rb_ids, out=out_buf, fields=("position", "linear_velocity")
        )
        assert id_states["position"] is out_buf["position"]
        live_rbs = [obj.get_component(PublicRigidbody) for obj in pooled]
        states = PublicPhysics.get_rigidbody_states(live_rbs, fields=("position",))
        np.testing.assert_allclose(id_states["position"][:count], states["position"], atol=1e-5)
        # None of the fast spinning Continuous boxes may tunnel below the floor surface (y = 0).
        assert np.all(states["position"][:, 1] > -0.05)


def test_gpu_topology_handoff_lazy_rays_and_parallel_dynamic_bvh(scene, _physics_play):
    """Topology rebuilds reuse shared convexModel buffers, shift hull rows cleanly, and lazily build parallel ray BVHs."""
    import numpy as np
    from infernux.components.builtin import BoxCollider as PublicBoxCollider
    from infernux.components.builtin import Rigidbody as PublicRigidbody

    sm = SceneManager.instance()
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)

    # Static triangle mesh floor.
    ground = scene.create_primitive(PrimitiveType.Cube, "MeshGround")
    ground.transform.position = Vector3(0.0, -0.5, 0.0)
    ground.transform.local_scale = Vector3(60.0, 1.0, 60.0)
    ground.remove_component(ground.get_component("BoxCollider"))
    ground.add_component("MeshCollider")

    # Removable static brick created BEFORE the convex hull so deactivating it shifts the hull's geometry row.
    removable = scene.create_game_object("RemovableBrick")
    removable.transform.position = Vector3(-15.0, 1.0, 0.0)
    removable.add_component("BoxCollider").size = Vector3(1.0, 1.0, 1.0)

    # Dynamic convex hull resting above the static triangle mesh.
    hull_obj = scene.create_primitive(PrimitiveType.Sphere, "DynamicHull")
    hull_obj.transform.position = Vector3(0.0, 1.2, 0.0)
    hull_obj.remove_component(hull_obj.get_component("SphereCollider"))
    hull_mc = hull_obj.add_component("MeshCollider")
    hull_mc.convex = True
    hull_obj.add_component("Rigidbody")

    dt = sm.get_fixed_time_step()
    runtime = _physics_play.start()
    with _physics_play.scope():
        # Step 1: initial topology with static triangle mesh + removable brick + dynamic convex hull (no raycasts yet).
        _physics_play.frames(4, dt)

        # Step 2: deactivate earlier static brick (shifts hull geometry row) + activate 260 dynamic boxes
        # (>= 256 dynamic geometries exercises parallel dynamic BVH build on subsequent lazy GPU raycast).
        runtime.find("RemovableBrick").active = False
        count = 260
        debris = []
        for idx in range(count):
            obj = runtime.create_game_object(f"BurstDebris_{idx}")
            obj.active = False
            obj.add_component(PublicBoxCollider)
            obj.add_component(PublicRigidbody)
            debris.append(obj)

        cols = 20
        xs = (np.arange(count, dtype=np.float32) % cols - cols * 0.5) * 0.9
        zs = (np.arange(count, dtype=np.float32) // cols) * 0.9 + 4.0
        positions = np.stack([xs, np.full(count, 1.5, dtype=np.float32), zs], axis=1)
        rotations = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (count, 1))
        sizes = np.full((count, 3), 0.35, dtype=np.float32)
        masses = np.full(count, 0.8, dtype=np.float32)
        drags = np.full(count, 0.05, dtype=np.float32)
        ang_drags = np.full(count, 0.25, dtype=np.float32)
        velocities = np.zeros((count, 3), dtype=np.float32)
        ang_velocities = np.zeros((count, 3), dtype=np.float32)
        PublicPhysics.configure_rigidbody_batch(
            debris, positions, rotations, sizes, masses, drags, ang_drags, velocities, ang_velocities
        )

        # Advance several steps without raycasting (lazy ray BVH stays deferred on topology rebuild).
        _physics_play.frames(10, dt)

        live_hull = runtime.find("DynamicHull")
        assert live_hull.transform.position.y > 0.35

        # Now issue GPU raycasts against the shifted convex hull, the static triangle mesh, and a dynamic debris box.
        hit_hull = PublicPhysics.raycast(Vector3(0.0, 5.0, 0.0), Vector3(0.0, -1.0, 0.0), 10.0)
        assert hit_hull is not None
        assert hit_hull.collider.game_object.name == "DynamicHull"

        hit_ground = PublicPhysics.raycast(Vector3(-12.0, 5.0, -12.0), Vector3(0.0, -1.0, 0.0), 10.0)
        assert hit_ground is not None
        assert hit_ground.collider.game_object.name == "MeshGround"

        target_pos = debris[0].transform.position
        hit_debris = PublicPhysics.raycast(
            Vector3(target_pos.x, target_pos.y + 3.0, target_pos.z), Vector3(0.0, -1.0, 0.0), 6.0
        )
        assert hit_debris is not None
        assert hit_debris.collider.game_object.name == "BurstDebris_0"


def test_gpu_local_shape_leaves_follow_topology_pose_and_member_edits(scene, _physics_play):
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    for name, x in (("Removable", -8), ("Resident", -4)):
        obj = scene.create_game_object(name)
        obj.transform.position = Vector3(x, 0, 0)
        obj.add_component("BoxCollider")
        obj.add_component("Rigidbody").use_gravity = False
    owner = scene.create_game_object("Compound")
    owner.add_component("BoxCollider").center = Vector3(2, 0, 0)
    owner.add_component("SphereCollider").center = Vector3(6, 0, 0)

    runtime = _physics_play.start()
    with _physics_play.scope():
        dt = SceneManager.instance().get_fixed_time_step()
        live = runtime.find("Compound")
        box = live.get_component("BoxCollider")
        sphere = live.get_component("SphereCollider")
        removable = runtime.find("Removable")

        def member(x):
            hit = Physics.raycast(Vector3(x, 3, 0), Vector3(0, -1, 0), 6)
            return None if hit is None else hit.collider.component_id

        _physics_play.frames(2, dt)
        assert (member(2), member(6)) == (box.component_id, sphere.component_id)
        # Shift the geometry rows while moving the static body without changing its local shapes.
        removable.active = False
        live.transform.position = Vector3(10, 0, 0)
        _physics_play.frames(2, dt)
        assert member(2) is None
        assert (member(12), member(16)) == (box.component_id, sphere.component_id)
        # A single offset box now replaces the compound. Re-enrollment must retain that new shape.
        live.remove_component(sphere)
        box.center = Vector3(3, 0, 0)
        _physics_play.frames(2, dt)
        assert member(16) is None
        assert member(13) == box.component_id
        removable.active = True
        _physics_play.frames(2, dt)
        assert member(12) is None
        assert member(13) == box.component_id


def test_gpu_incremental_topology_scratch_reuse_and_batch_clone(scene, _physics_play):
    import numpy as np
    from infernux.components.builtin import (
        BoxCollider as PublicBoxCollider,
        MeshRenderer as PublicMeshRenderer,
        Rigidbody as PublicRigidbody,
    )

    sm = SceneManager.instance()
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)

    ground = scene.create_primitive(PrimitiveType.Cube, "Floor")
    ground.transform.position = Vector3(0.0, -0.5, 0.0)
    ground.transform.local_scale = Vector3(60.0, 1.0, 60.0)

    dt = sm.get_fixed_time_step()
    runtime = _physics_play.start()
    with _physics_play.scope():
        pool_root = runtime.create_game_object("PoolRoot")
        template = runtime.create_primitive(PrimitiveType.Cube, "DebrisTemplate")
        template.active = False
        template.set_parent(pool_root, False)
        template.add_component(PublicRigidbody)
        assert not template._has_py_components_in_subtree()

        class DummyPyComp(InxComponent):
            pass

        py_holder = runtime.create_game_object("PyHolder")
        py_child = runtime.create_game_object("PyChild")
        py_child.set_parent(py_holder, False)
        py_child.add_component(DummyPyComp)
        assert py_holder._has_py_components_in_subtree()

        total = 178
        spawn_positions = np.zeros((total, 3), dtype=np.float32)
        spawn_positions[:, 1] = -500.0
        clones = GameObject.instantiate(
            template,
            positions=spawn_positions,
            parent=pool_root,
            instantiate_in_world_space=False,
            return_objects=True,
        )
        assert len(clones) == total

        for probe in clones[:4]:
            rb1 = probe.get_component(PublicRigidbody)
            rb2 = probe.get_component(PublicRigidbody)
            bc1 = probe.get_component(PublicBoxCollider)
            mr1 = probe.get_component(PublicMeshRenderer)
            assert rb1 is not None and rb1 is rb2
            assert bc1 is not None and mr1 is not None
            assert rb1.game_object.id == probe.id

        # Activate in 4 incremental waves (>128 shapes) to exercise 256-shape capacity bucketing,
        # transient scratch ComputeBuffer reuse across Rebuild(), and RenderPoseBuffer bucket reuse.
        waves = [(0, 130), (130, 146), (146, 162), (162, 178)]
        cols = 16
        for start, end in waves:
            wave = clones[start:end]
            n = len(wave)
            idx = np.arange(start, end, dtype=np.float32)
            xs = (idx % cols - cols * 0.5) * 1.1
            zs = (idx // cols - 6.0) * 1.1
            pos = np.stack([xs, np.full(n, 0.8, dtype=np.float32), zs], axis=1)
            rot = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (n, 1))
            sizes = np.full((n, 3), 0.4, dtype=np.float32)
            masses = np.full(n, 1.0, dtype=np.float32)
            drags = np.full(n, 0.05, dtype=np.float32)
            ang_drags = np.full(n, 0.25, dtype=np.float32)
            vel = np.zeros((n, 3), dtype=np.float32)
            ang_vel = np.zeros((n, 3), dtype=np.float32)
            PublicPhysics.configure_rigidbody_batch(
                wave, pos, rot, sizes, masses, drags, ang_drags, vel, ang_vel
            )
            _physics_play.frames(2, dt)

        _physics_play.frames(8, dt)
        states = PublicPhysics.get_rigidbody_states(
            [c.get_component(PublicRigidbody) for c in clones[::25]], fields=("position",)
        )
        assert np.all(np.isfinite(states["position"]))
        assert np.all(states["position"][:, 1] > 0.1)
