"""Live joint authoring, accepted reactions, break lifetime, and collision ownership."""
from time import monotonic

import numpy as np
import pytest

from infernux.lib import ForceMode, JointMotion, PhysicsBackend, SceneManager, Vector3, _Infernux
from infernux.physics import Physics
from infernux.world import WorldManager, WorldSnapshot
from tests.python.test_integration_physics import (
    _collider_authoring_project as _collider_authoring_project,
    _physics_play as _physics_play,
    simulation as simulation,
)
from tests.python.test_joint_shape_publication import _mechanism
from tests.python.test_physics_unity67_accuracy_and_rw import _enter_play_single_world, _step_world
from tests.python.test_play_enter_recovery import complete_transition


@pytest.mark.parametrize('kind', ['HingeJoint', 'SliderJoint'])
@pytest.mark.parametrize('setting', ['use_limits', 'minimum', 'maximum', 'enable_collision'])
def test_live_joint_settings_retain_angle_or_displacement_reference(simulation, kind, setting):
    owner, body, joint, support = _mechanism(simulation, kind)
    joint.use_limits = True
    if kind == 'HingeJoint':
        joint.minimum_angle = -30
        joint.maximum_angle = 30
        body.angular_velocity = Vector3(0, 0, 1.2)
    else:
        joint.minimum_distance = -1
        joint.maximum_distance = 1
        body.velocity = Vector3(1, 0, 0)
    simulation.frames(10)
    field = 'current_angle' if kind == 'HingeJoint' else 'current_position'
    before = getattr(joint, field)
    assert abs(before) > .05
    if setting in ('use_limits', 'enable_collision'):
        setattr(joint, setting, not getattr(joint, setting))
    else:
        limit = setting + ('_angle' if kind == 'HingeJoint' else '_distance')
        setattr(joint, limit, getattr(joint, limit) * .8)
    assert getattr(joint, field) == pytest.approx(before, abs=.0001)


def _joint_probe(state, owner):
    """Use a temporary project script so Play follows the normal realm boundary."""
    from infernux.components.script_loader import load_all_components_from_file

    path = state.path.parent / "JointBreakProbe.py"
    if not path.exists():
        path.write_text(
            "from infernux.components import InxComponent\n"
            "class JointBreakProbe(InxComponent):\n"
            "    def awake(self):\n"
            "        self.events = []\n"
            "        self.contacts = []\n"
            "    def on_joint_break(self, joint):\n"
            "        force, torque = joint.reaction_force, joint.reaction_torque\n"
            "        self.events.append([int(joint.component_id), bool(joint.is_broken),\n"
            "            self.game_object is joint.game_object,\n"
            "            [force.x, force.y, force.z] if force is not None else None,\n"
            "            [torque.x, torque.y, torque.z] if torque is not None else None])\n"
            "    def on_collision_enter(self, collision):\n"
            "        self.contacts.append('enter')\n",
            encoding="utf-8",
        )
        assert state.manager._asset_database.import_asset(str(path)).succeeded
    cls, = load_all_components_from_file(str(path))
    return owner.add_component(cls)


def _probe(owner):
    return next(component for component in owner.get_py_components()
                if type(component).__name__ == "JointBreakProbe")


def _reaction_tuple(value):
    assert value is not None
    return value.x, value.y, value.z


def _joint_motion(body):
    return {key: np.array(value, copy=True) for key, value in
            Physics.get_rigidbody_states(
                [body], fields=("position", "rotation", "linear_velocity", "angular_velocity"),
            ).items()}


@pytest.mark.parametrize("kind", [
    "FixedJoint", "HingeJoint", "DistanceJoint", "SliderJoint", "SwingTwistJoint", "SixDOFJoint",
])
def test_joint_break_authoring_fields_persist_on_every_existing_type(_collider_authoring_project, kind):
    state = _collider_authoring_project
    owner = state.scene.create_game_object("JointBreakAuthoring")
    owner.add_component("Rigidbody")
    owner.add_component("BoxCollider")
    joint = owner.add_component(kind)
    assert joint.break_force == 0 and joint.break_torque == 0 and not joint.report_reaction
    assert not joint.is_broken and joint.reaction_force is None and joint.reaction_torque is None
    joint.break_force, joint.break_torque, joint.report_reaction = 17.0, 4.0, True
    source = state.scene.serialize_asset_document()
    obj = next(value for value in source["objects"] if value["name"] == owner.name)
    data = next(value["data"] for value in obj["components"]
                if value["type_id"] == "native:infernux." + kind)
    assert (data["break_force"], data["break_torque"], data["report_reaction"]) == (17.0, 4.0, True)
    for field in ("break_force", "break_torque"):
        for invalid in (-1.0, float("inf"), float("nan")):
            with pytest.raises(ValueError):
                setattr(joint, field, invalid)


def _joint_reaction_acceptance(state, backend, kind, limit):
    owner = state.scene.create_game_object("BreakLoad")
    if kind == "DistanceJoint":
        owner.transform.position = Vector3(1, 0, 0)
    body = owner.add_component("Rigidbody")
    body.use_gravity = False
    body.linear_damping = body.angular_damping = 0
    owner.add_component("BoxCollider")
    joint = owner.add_component(kind)
    force_axis, torque_axis = np.array([1., 0., 0.]), np.array([0., 0., 1.])
    if kind == "HingeJoint":
        joint.axis = Vector3(0, 0, 1)
        torque_axis = np.array([1., 0., 0.])
    elif kind == "SliderJoint":
        joint.axis = Vector3(1, 0, 0)
        force_axis = np.array([0., 1., 0.])
    elif kind == "DistanceJoint":
        joint.auto_distance = False
        joint.connected_anchor = Vector3(0, 0, 0)
        joint.set_limits(1.0, 1.0)
        torque_axis = np.zeros(3)  # A distance row transmits no angular couple.
    elif kind == "SwingTwistJoint":
        joint.normal_half_cone_angle = joint.plane_half_cone_angle = 0.0
        joint.set_twist_limits(-180.0, 180.0)
        torque_axis = np.array([0., .6, .8])
    elif kind == "SixDOFJoint":
        joint.x_motion = joint.y_motion = joint.z_motion = JointMotion.Locked
        joint.angular_x_motion = joint.angular_y_motion = joint.angular_z_motion = JointMotion.Locked
        force_axis = np.array([0., 1., 0.])
        torque_axis = np.array([1., 2., 2.]) / 3.0
    joint.report_reaction = True
    if kind == "FixedJoint":
        joint.break_force = 24.0 if limit == "force" else 0.0
        joint.break_torque = 9.0 if limit == "torque" else 0.0
    _joint_probe(state, owner)
    _joint_probe(state, state.obj)
    world = _enter_play_single_world(state, backend)
    with _Infernux._RuntimeWorldScope(world.id):
        owner = world.get_active_scene().find("BreakLoad")
        body, joint = owner.get_component("Rigidbody"), owner.get_component(kind)
        probe = _probe(owner)
        witness = _probe(world.get_active_scene().find("AuthorEnterWitness"))
        assert joint.reaction_force is None and joint.reaction_torque is None

    def apply(force, torque):
        with _Infernux._RuntimeWorldScope(world.id):
            body.add_force(Vector3(*(force * force_axis)), ForceMode.Force)
            body.add_torque(Vector3(*(torque * torque_axis)), ForceMode.Force)
        _step_world(state)

    # The joint is at COM. Its signed reaction opposes the applied load and
    # its pure angular couple does not include a force lever arm.
    for _ in range(3):
        apply(8.0, 3.0)
    with _Infernux._RuntimeWorldScope(world.id):
        assert not joint.is_broken and not probe.events and not witness.events
        assert _reaction_tuple(joint.reaction_force) == pytest.approx(-8.0 * force_axis, rel=.05, abs=.4)
        assert _reaction_tuple(joint.reaction_torque) == pytest.approx(-3.0 * torque_axis, rel=.05, abs=.15)
    if kind != "FixedJoint":
        # Report-only sampling must work before a threshold is enabled. The
        # accepted live edit then joins exactly the same break/replay workflow.
        with _Infernux._RuntimeWorldScope(world.id):
            assert joint.break_force == 0 and joint.break_torque == 0
            joint.break_force = 24.0 if limit == "force" else 0.0
            joint.break_torque = 9.0 if limit == "torque" else 0.0
        apply(8.0, 3.0)
    with _Infernux._RuntimeWorldScope(world.id):
        assert not joint.is_broken and not probe.events
        before = _joint_motion(body)
        reaction = (_reaction_tuple(joint.reaction_force), _reaction_tuple(joint.reaction_torque))
    snapshot = WorldSnapshot.from_bytes(world.save_snapshot().to_bytes())
    force, torque = (60.0, 3.0) if limit == "force" else (8.0, 30.0)
    apply(force, torque)
    with _Infernux._RuntimeWorldScope(world.id):
        assert joint.is_broken and len(probe.events) == 1 and not witness.events
        assert probe.events[0][:3] == [joint.component_id, True, True]
        delivered = np.array(probe.events[0][3 if limit == "force" else 4])
        assert np.dot(delivered, force_axis if limit == "force" else torque_axis) < (
            -24.0 if limit == "force" else -9.0
        )
        broken_motion = _joint_motion(body)
    for _ in range(3):
        apply(force, torque)
    assert len(probe.events) == 1

    world.restore_snapshot(snapshot)
    with _Infernux._RuntimeWorldScope(world.id):
        assert not joint.is_broken and not probe.events and not witness.events
        for key, value in _joint_motion(body).items():
            np.testing.assert_array_equal(value, before[key])
        assert (_reaction_tuple(joint.reaction_force), _reaction_tuple(joint.reaction_torque)) == reaction
    apply(force, torque)
    with _Infernux._RuntimeWorldScope(world.id):
        assert joint.is_broken and len(probe.events) == 1
        for key, value in _joint_motion(body).items():
            np.testing.assert_allclose(value, broken_motion[key], rtol=0, atol=2e-6)


@pytest.mark.parametrize("backend", [PhysicsBackend.CPU, PhysicsBackend.GPU], ids=["CPU", "GPU"])
@pytest.mark.parametrize("limit", ["force", "torque"])
def test_fixed_joint_signed_reaction_break_once_and_exact_snapshot_replay(
    _collider_authoring_project, backend, limit,
):
    _joint_reaction_acceptance(_collider_authoring_project, backend, "FixedJoint", limit)


@pytest.mark.parametrize("backend", [PhysicsBackend.CPU, PhysicsBackend.GPU], ids=["CPU", "GPU"])
@pytest.mark.parametrize("kind,limit", [
    ("HingeJoint", "force"), ("HingeJoint", "torque"),
    ("SliderJoint", "force"), ("SliderJoint", "torque"),
    ("DistanceJoint", "force"),
    ("SwingTwistJoint", "force"), ("SwingTwistJoint", "torque"),
    ("SixDOFJoint", "force"), ("SixDOFJoint", "torque"),
])
def test_joint_type_signed_load_break_and_exact_snapshot_replay(_collider_authoring_project, backend, kind, limit):
    _joint_reaction_acceptance(_collider_authoring_project, backend, kind, limit)


@pytest.mark.parametrize("backend", [PhysicsBackend.CPU, PhysicsBackend.GPU], ids=["CPU", "GPU"])
def test_broken_joint_collision_suppression_keeps_sibling_and_explicit_owners_and_wakes(
    _collider_authoring_project, backend,
):
    state = _collider_authoring_project
    support = state.scene.create_game_object("BreakSupport")
    support_body = support.add_component("Rigidbody")
    support_body.is_kinematic = True
    support_body.use_gravity = False
    support_col = support.add_component("BoxCollider")
    support_col.size = Vector3(4, 4, 4)
    owner = state.scene.create_game_object("BreakPair")
    owner.transform.position = Vector3(0, 2.4, 0)
    body = owner.add_component("Rigidbody")
    body.use_gravity = False
    body.linear_damping = body.angular_damping = 0
    owner_col = owner.add_component("BoxCollider")
    fixed = owner.add_component("FixedJoint")
    fixed.connected_body = support_body
    fixed.break_torque = 4.0
    hinge = owner.add_component("HingeJoint")
    hinge.connected_body = support_body
    hinge.axis = Vector3(0, 0, 1)
    hinge.break_force = 8.0
    _joint_probe(state, owner)
    Physics.ignore_collision(owner_col, support_col, True)
    world = _enter_play_single_world(state, backend)
    with _Infernux._RuntimeWorldScope(world.id):
        scene = world.get_active_scene()
        owner, support = scene.find("BreakPair"), scene.find("BreakSupport")
        body = owner.get_component("Rigidbody")
        owner_col, support_col = owner.get_component("BoxCollider"), support.get_component("BoxCollider")
        fixed, hinge = owner.get_component("FixedJoint"), owner.get_component("HingeJoint")
        probe = _probe(owner)
        body.add_torque(Vector3(0, 0, 20), ForceMode.Force)
    _step_world(state)
    with _Infernux._RuntimeWorldScope(world.id):
        assert fixed.is_broken and not hinge.is_broken
        Physics.ignore_collision(owner_col, support_col, False)
    _step_world(state, substeps=3)
    assert not probe.contacts  # The surviving hinge still owns the exclusion.
    with _Infernux._RuntimeWorldScope(world.id):
        Physics.ignore_collision(owner_col, support_col, True)
        body.add_force(Vector3(60, 0, 0), ForceMode.Force)
    _step_world(state)
    with _Infernux._RuntimeWorldScope(world.id):
        assert fixed.is_broken and hinge.is_broken
        assert sorted(event[0] for event in probe.events) == sorted([fixed.component_id, hinge.component_id])
        assert Physics.get_ignore_collision(owner_col, support_col)
        body.velocity, body.angular_velocity = Vector3(0, 0, 0), Vector3(0, 0, 0)
        body.sleep()
    _step_world(state)
    assert not probe.contacts  # Explicit ignore survives both joint breaks.
    with _Infernux._RuntimeWorldScope(world.id):
        assert body.is_sleeping()
        penetration_pose = body.position
        Physics.ignore_collision(owner_col, support_col, False)
    _step_world(state)
    with _Infernux._RuntimeWorldScope(world.id):
        assert probe.contacts, "Removing the last exclusion must restore real contact"
        assert not body.is_sleeping()
        assert body.position.y > penetration_pose.y
    _step_world(state, substeps=19)
    with _Infernux._RuntimeWorldScope(world.id):
        assert body.position.y - penetration_pose.y > .05
        assert len(probe.events) == 2


@pytest.mark.parametrize("query_before_step", [False, True], ids=["first-fixed", "immediate-query"])
def test_joint_break_state_is_private_to_each_shared_gpu_world(_collider_authoring_project, query_before_step):
    from infernux import buffer, compute
    from infernux.renderstack.render_stack_pipeline import RenderStackPipeline

    state = _collider_authoring_project
    owner = state.scene.create_game_object("PrivateBreak")
    body = owner.add_component("Rigidbody")
    body.use_gravity = False
    owner.add_component("BoxCollider")
    owner.add_component("FixedJoint").break_force = 4.0
    _joint_probe(state, owner)
    for index in range(int(state.native.scene_count) - 1, -1, -1):
        resident = state.native.get_scene_at(index)
        if resident is not state.scene:
            state.native.unload_scene(resident)
    state.host._engine.set_render_pipeline(RenderStackPipeline())
    state.scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    state.path.write_text(state.scene.serialize_asset(), encoding="utf-8")
    assert state.manager._asset_database.import_asset(str(state.path)).succeeded
    state.manager.initial_world_count = 2
    assert state.manager.enter_play_mode()
    complete_transition(state)
    deadline = monotonic() + 30
    while len(worlds := WorldManager.get_worlds()) < 2:
        assert monotonic() < deadline, "Both GPU worlds must publish before starting the joint test"
        state.host.tick(0.0)
    assert state.manager.pause()
    actors = []
    for world in worlds:
        with _Infernux._RuntimeWorldScope(world.id):
            SceneManager.instance().set_fixed_time_step(.02)
            obj = world.get_active_scene().find("PrivateBreak")
            actors.append((obj.get_component("Rigidbody"), obj.get_component("FixedJoint"), _probe(obj)))
    with _Infernux._RuntimeWorldScope(worlds[0].id):
        actors[0][0].add_force(Vector3(2, 0, 0), ForceMode.Force)
    _step_world(state)
    with _Infernux._RuntimeWorldScope(worlds[0].id):
        restored_reaction = _reaction_tuple(actors[0][1].reaction_force)
        assert restored_reaction[0] < 0 and not actors[0][1].is_broken
    snapshots = [world.save_snapshot() for world in worlds]
    with _Infernux._RuntimeWorldScope(worlds[0].id):
        actors[0][0].add_force(Vector3(20, 0, 0), ForceMode.Force)
    _step_world(state)
    assert actors[0][1].is_broken and len(actors[0][2].events) == 1
    assert not actors[1][1].is_broken and not actors[1][2].events
    with _Infernux._RuntimeWorldScope(worlds[1].id):
        actors[1][0].add_force(Vector3(20, 0, 0), ForceMode.Force)
    _step_world(state)
    assert actors[1][1].is_broken and len(actors[1][2].events) == 1
    assert len(actors[0][2].events) == 1

    mask = buffer(shape=2, dtype=np.uint32, device="gpu", data=np.array([1, 0], np.uint32))
    before = compute.statistics()
    assert WorldManager.reset_physics_masked(mask, snapshots, worlds=worlds) == 2
    after = compute.statistics()
    assert after.readback_request_count == before.readback_request_count
    assert after.host_map_count == before.host_map_count
    assert len(actors[0][2].events) == len(actors[1][2].events) == 1
    if query_before_step:
        with _Infernux._RuntimeWorldScope(worlds[0].id):
            assert not actors[0][1].is_broken
            assert _reaction_tuple(actors[0][1].reaction_force) == restored_reaction
        with _Infernux._RuntimeWorldScope(worlds[1].id):
            assert actors[1][1].is_broken
            assert actors[1][1].reaction_force.x < -4.0

    with _Infernux._RuntimeWorldScope(worlds[0].id):
        actors[0][0].add_force(Vector3(20, 0, 0), ForceMode.Force)
    _step_world(state)
    assert actors[0][1].is_broken and len(actors[0][2].events) == 2
    assert actors[1][1].is_broken and len(actors[1][2].events) == 1


@pytest.mark.parametrize("backend", [PhysicsBackend.CPU, PhysicsBackend.GPU], ids=["CPU", "GPU"])
def test_snapshot_rejects_explicit_collision_filter_edit_without_mutating_world(
    _collider_authoring_project, backend,
):
    state = _collider_authoring_project
    owner = state.scene.create_game_object("FilterSnapshotBody")
    owner.transform.position = Vector3(-3, 0, 0)
    body = owner.add_component("Rigidbody")
    body.use_gravity = False
    body.linear_damping = body.angular_damping = 0
    owner.add_component("BoxCollider")
    support = state.scene.create_game_object("FilterSnapshotStatic")
    support.transform.position = Vector3(3, 0, 0)
    support.add_component("BoxCollider")
    world = _enter_play_single_world(state, backend)
    _step_world(state)
    snapshot = WorldSnapshot.from_bytes(world.save_snapshot().to_bytes())
    with _Infernux._RuntimeWorldScope(world.id):
        scene = world.get_active_scene()
        owner, support = scene.find("FilterSnapshotBody"), scene.find("FilterSnapshotStatic")
        body = owner.get_component("Rigidbody")
        first, second = owner.get_component("BoxCollider"), support.get_component("BoxCollider")
        Physics.ignore_collision(first, second, True)
        body.add_force(Vector3(.5, 0, 0), ForceMode.Impulse)
    _step_world(state)  # The edited filter has reached an accepted publication.
    with _Infernux._RuntimeWorldScope(world.id):
        before = _joint_motion(body)
    with pytest.raises(ValueError, match="physical parameters|physical layout|topology"):
        world.restore_snapshot(snapshot)
    with _Infernux._RuntimeWorldScope(world.id):
        assert Physics.get_ignore_collision(first, second)
        for key, value in _joint_motion(body).items():
            np.testing.assert_array_equal(value, before[key])
