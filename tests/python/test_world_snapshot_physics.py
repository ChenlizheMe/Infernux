"""Replay checks for authoritative CPU and GPU world checkpoints."""
from __future__ import annotations

import struct

import numpy as np
import pytest

from infernux.lib import ForceMode, PhysicsBackend, Random, Vector3, _Infernux
from infernux.physics import Physics
from infernux.world import WorldManager, WorldSnapshot
from tests.python.test_play_enter_recovery import authoring_project, complete_transition
from tests.python.test_physics_unity67_accuracy_and_rw import (
    _add_ground, _enter_play_single_world, _step_world,
)


def _gpu_snapshot_clock(snapshot):
    data = snapshot.to_bytes()
    assert struct.unpack_from("<8sI", data) == (b"INXWSNP1", 7)
    # The last solver slice contains the device publication header.
    # Header, world and topology IDs, then three capacity and three constraint fields.
    clock_offset = struct.calcsize("<8sI3Q?3Q6I")
    saved_time, _, _, _, _, count = struct.unpack_from("<5fQ", data, clock_offset)
    offset = clock_offset + struct.calcsize("<5fQ")
    for _ in range(count):
        (size,) = struct.unpack_from("<Q", data, offset)
        offset += 8 + size
    assert size == 16
    device_time, _, solver_step, _ = struct.unpack_from("<fIII", data, offset - size)
    assert saved_time == device_time
    return device_time, solver_step


def test_device_mask_restores_solver_clock_and_preserves_current_fixed_inputs(authoring_project):
    from infernux import buffer, compute

    state = authoring_project
    obj = state.scene.create_game_object("ClockBody")
    obj.transform.position = Vector3(0, 4, 0)
    obj.add_component("Rigidbody").linear_damping = 0.0
    obj.add_component("BoxCollider")
    world = _enter_play_single_world(state, PhysicsBackend.GPU)

    def vertical_velocity():
        with _Infernux._RuntimeWorldScope(world.id):
            body = world.get_active_scene().find("ClockBody").get_component("Rigidbody")
            return float(Physics.get_rigidbody_states([body], fields=("linear_velocity",))["linear_velocity"][0, 1])

    def published_step():
        with _Infernux._RuntimeWorldScope(world.id):
            return state.native.published_fixed_step_index

    with _Infernux._RuntimeWorldScope(world.id):
        Physics.gravity = Vector3(0, -10, 0)
    _step_world(state, substeps=2, delta_time=0.02)
    checkpoint = world.save_snapshot()
    saved_time, saved_solver_step = _gpu_snapshot_clock(checkpoint)
    saved_velocity = vertical_velocity()

    with _Infernux._RuntimeWorldScope(world.id):
        state.native.set_fixed_time_step(0.04)
        Physics.gravity = Vector3(0, -20, 0)
    _step_world(state, substeps=3, delta_time=0.04)
    sequence = published_step()
    mask = buffer(shape=1, dtype=np.uint32, device="gpu", data=np.array([1], dtype=np.uint32))
    before = compute.statistics()
    assert WorldManager.reset_physics_masked(mask, checkpoint, worlds=[world]) == 1
    after = compute.statistics()
    assert after.readback_request_count == before.readback_request_count
    assert published_step() == sequence
    assert _gpu_snapshot_clock(world.save_snapshot()) == (saved_time, saved_solver_step)

    _step_world(state, delta_time=0.04)
    assert vertical_velocity() == pytest.approx(saved_velocity - 0.8, abs=2e-6)
    assert published_step() == sequence + 1
    new_time, new_solver_step = _gpu_snapshot_clock(world.save_snapshot())
    assert new_time == pytest.approx(saved_time + 0.04, abs=2e-7)
    assert new_solver_step == saved_solver_step + 1


@pytest.mark.parametrize("backend", [PhysicsBackend.CPU, PhysicsBackend.GPU], ids=["CPU", "GPU"])
@pytest.mark.parametrize("checkpoint_steps", [12, 45], ids=["awake", "sleeping"])
def test_world_snapshot_contact_warmstart_and_sleep_replay(authoring_project, backend, checkpoint_steps):
    state = authoring_project
    _add_ground(state.scene)
    for index in range(3):
        obj = state.scene.create_game_object(f"SnapshotBox{index}")
        obj.transform.position = Vector3(0, 0.5 + index * 1.01, 0)
        obj.add_component("Rigidbody")
        obj.add_component("BoxCollider")
    world = _enter_play_single_world(state, backend)
    _step_world(state, substeps=checkpoint_steps)
    with _Infernux._RuntimeWorldScope(world.id):
        bodies = [world.get_active_scene().find(f"SnapshotBox{i}").get_component("Rigidbody") for i in range(3)]
    fields = ("position", "rotation", "linear_velocity", "angular_velocity")

    def motion():
        with _Infernux._RuntimeWorldScope(world.id):
            return {key: np.array(value, copy=True) for key, value in
                    Physics.get_rigidbody_states(bodies, fields=fields).items()}

    # Capturing warm contact support and its sleep timer before the impulse makes
    # a missing warmstart or sleep-history restore diverge during the replay.
    with _Infernux._RuntimeWorldScope(world.id):
        Random.init_state(2844)
    snapshot = WorldSnapshot.from_bytes(world.save_snapshot().to_bytes())
    assert snapshot.jolt_byte_size == 0 if backend == PhysicsBackend.GPU else snapshot.jolt_byte_size > 0
    with _Infernux._RuntimeWorldScope(world.id):
        expected_random = [Random.value for _ in range(8)]
    start = motion()
    expected = []
    for index in range(12):
        if index == 3:
            with _Infernux._RuntimeWorldScope(world.id):
                bodies[0].add_force(Vector3(0.9, 0.2, 0), ForceMode.Impulse)
        _step_world(state)
        expected.append(motion())
    world.restore_snapshot(snapshot)
    with _Infernux._RuntimeWorldScope(world.id):
        assert [Random.value for _ in range(8)] == expected_random
    for key in fields:
        np.testing.assert_array_equal(motion()[key], start[key])
    for index in range(12):
        if index == 3:
            with _Infernux._RuntimeWorldScope(world.id):
                bodies[0].add_force(Vector3(0.9, 0.2, 0), ForceMode.Impulse)
        _step_world(state)
        for key in fields:
            np.testing.assert_allclose(motion()[key], expected[index][key], rtol=0, atol=2e-6)

    # A world with changed physical topology cannot accept an old checkpoint.
    with _Infernux._RuntimeWorldScope(world.id):
        bodies[0].game_object.add_component("SphereCollider")
    _step_world(state)
    with pytest.raises((ValueError, RuntimeError), match="topology|generation|layout"):
        world.restore_snapshot(snapshot)


@pytest.mark.parametrize("backend", [PhysicsBackend.CPU, PhysicsBackend.GPU], ids=["CPU", "GPU"])
def test_world_snapshot_hinge_constraint_replay(authoring_project, backend):
    state = authoring_project
    pivot = state.scene.create_game_object("SnapshotPivot")
    pivot.transform.position = Vector3(0, 2, 0)
    pivot_body = pivot.add_component("Rigidbody")
    pivot_body.is_kinematic = True
    bob = state.scene.create_game_object("SnapshotBob")
    bob.transform.position = Vector3(0, 1, 0)
    bob_body = bob.add_component("Rigidbody")
    bob_body.linear_damping = 0.0
    bob_body.angular_damping = 0.0
    bob.add_component("SphereCollider").radius = 0.1
    joint = bob.add_component("HingeJoint")
    joint.connected_body = pivot_body
    joint.anchor = Vector3(0, 1, 0)
    joint.axis = Vector3(0, 0, 1)
    joint.use_limits = True
    joint.minimum_angle = -40
    joint.maximum_angle = 40
    world = _enter_play_single_world(state, backend)
    _step_world(state, substeps=2)
    with _Infernux._RuntimeWorldScope(world.id):
        body = world.get_active_scene().find("SnapshotBob").get_component("Rigidbody")
        body.add_force(Vector3(1, 0, 0), ForceMode.Impulse)
    _step_world(state, substeps=5)
    snapshot = WorldSnapshot.from_bytes(world.save_snapshot().to_bytes())
    expected = []
    for _ in range(10):
        _step_world(state)
        with _Infernux._RuntimeWorldScope(world.id):
            expected.append(np.array(Physics.get_rigidbody_states([body], fields=("position",))["position"], copy=True))
    assert WorldManager.reset_masked([True], [snapshot], worlds=[world]) == 1
    for value in expected:
        _step_world(state)
        with _Infernux._RuntimeWorldScope(world.id):
            actual = Physics.get_rigidbody_states([body], fields=("position",))["position"]
        np.testing.assert_allclose(actual, value, rtol=0, atol=2e-6)


@pytest.mark.parametrize(
    "backend,device_mask",
    [(PhysicsBackend.CPU, False), (PhysicsBackend.GPU, False), (PhysicsBackend.GPU, True)],
    ids=["CPU", "GPU", "GPU-device-mask"],
)
def test_masked_snapshots_preflight_and_sibling_isolation(authoring_project, backend, device_mask):
    state = authoring_project
    obj = state.scene.create_game_object("MaskedSnapshotBody")
    obj.transform.position = Vector3(0, 4, 0)
    obj.add_component("Rigidbody").linear_damping = 0.0
    obj.add_component("BoxCollider")
    from infernux.renderstack.render_stack_pipeline import RenderStackPipeline
    for index in range(int(state.native.scene_count) - 1, -1, -1):
        resident = state.native.get_scene_at(index)
        if resident is not state.scene:
            state.native.unload_scene(resident)
    state.host._engine.set_render_pipeline(RenderStackPipeline())
    state.scene._set_authoring_physics_backend(backend)
    state.path.write_text(state.scene.serialize_asset(), encoding="utf-8")
    assert state.manager._asset_database.import_asset(str(state.path)).succeeded
    state.manager.initial_world_count = 2
    assert state.manager.enter_play_mode()
    complete_transition(state)
    assert state.manager.pause()
    worlds = WorldManager.get_worlds()
    assert len(worlds) == 2
    _step_world(state, substeps=3)

    def read_body(world, field="position"):
        with _Infernux._RuntimeWorldScope(world.id):
            body = world.get_active_scene().find("MaskedSnapshotBody").get_component("Rigidbody")
            return np.array(Physics.get_rigidbody_states([body], fields=(field,))[field], copy=True)

    if device_mask:
        for world in worlds:
            with _Infernux._RuntimeWorldScope(world.id):
                body = world.get_active_scene().find("MaskedSnapshotBody").get_component("Rigidbody")
                body.add_force(Vector3(10, 0, 0), ForceMode.Force)
            assert read_body(world, "linear_velocity")[0, 0] == 0.0
    snapshots = [world.save_snapshot() for world in worlds]
    initial = [read_body(world) for world in worlds]
    _step_world(state, substeps=4)
    advanced = [read_body(world) for world in worlds]
    if device_mask:
        from infernux import buffer, compute

        checkpoint_clock = _gpu_snapshot_clock(snapshots[0])
        sibling_clock = _gpu_snapshot_clock(worlds[1].save_snapshot())
        mask = buffer(shape=3, dtype=np.uint32, device="gpu", data=np.array([0, 1, 0], dtype=np.uint32))
        mask = mask.view(offset=1, count=2)
        reset = WorldManager.reset_physics_masked
        with pytest.raises(ValueError, match="duplicate world id"):
            reset(mask, snapshots[:1], worlds=[worlds[0], worlds[0]])
        with pytest.raises(ValueError, match="same live world"):
            reset(mask, [snapshots[0], snapshots[0]], worlds=worlds)
        for world, value in zip(worlds, advanced):
            np.testing.assert_array_equal(read_body(world), value)
        before = compute.statistics()
        assert reset(mask, snapshots, worlds=worlds) == 2
        after = compute.statistics()
        assert after.readback_request_count == before.readback_request_count
        assert after.host_map_count == before.host_map_count
    else:
        with pytest.raises((ValueError, RuntimeError), match="same live world"):
            WorldManager.reset_masked([True, True], [snapshots[0], snapshots[0]], worlds=worlds)
        for world, value in zip(worlds, advanced):
            np.testing.assert_array_equal(read_body(world), value)
        assert WorldManager.reset_masked([True, False], snapshots, worlds=worlds) == 1
    np.testing.assert_array_equal(read_body(worlds[0]), initial[0])
    np.testing.assert_array_equal(read_body(worlds[1]), advanced[1])
    if device_mask:
        assert _gpu_snapshot_clock(worlds[0].save_snapshot()) == checkpoint_clock
        assert _gpu_snapshot_clock(worlds[1].save_snapshot()) == sibling_clock
    _step_world(state)
    # A following shared GPU step must continue each world's own restored state.
    assert float(read_body(worlds[0])[0, 1]) > float(read_body(worlds[1])[0, 1])
    if device_mask:
        for world in worlds:
            assert read_body(world, "linear_velocity")[0, 0] == pytest.approx(0.2, abs=2e-6)
