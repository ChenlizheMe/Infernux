"""GPU capacity retries preserve accepted ticks, commands, and independent worlds."""
from __future__ import annotations

import time

import pytest

from infernux.lib import EngineConfig, ForceMode, PhysicsBackend, PrimitiveType, SceneManager, Vector3, _Infernux
from tests.python.test_integration_physics import (
    _assign_physic_material,
    _collider_authoring_project as _collider_authoring_project,
    _physics_play as _physics_play,
)


@pytest.fixture
def parallel_physics_worlds(engine, scene, monkeypatch):
    manager = SceneManager.instance()
    identities = []
    handles = []
    monkeypatch.setattr(EngineConfig.get(), "physics_max_contact_constraints", 1)

    def build(backend, count):
        # Load the authored backend through the normal first Scene commit;
        # an already bound runtime Scene cannot change its backend.
        scene._set_authoring_physics_backend(backend)
        snapshot = scene._capture_play_mode_snapshot()
        identity = int(manager._begin_runtime_world())
        identities.append(identity)
        with _Infernux._RuntimeWorldScope(identity):
            runtime_scene = manager.create_scene(f"parallel_failure_{backend}")
            token = runtime_scene._commit_play_mode_snapshot_retaining_world(snapshot, new_instance_ids=True)
            assert token is not None
            token.finalize()
            assert runtime_scene.physics_backend == backend
            bodies = []
            for index in range(count):
                obj = runtime_scene.create_primitive(PrimitiveType.Cube, f"Probe{index}")
                obj.transform.position = Vector3(index * 3.0, 10, 0)
                body = obj.add_component("Rigidbody")
                body.use_gravity = False
                body.drag = 0.0
                bodies.append(body)
            assert manager._publish_runtime_world(identity)
            manager.play()
            manager.pause()
        handle = manager._get_runtime_world_handle(identity)
        assert handle.state == "ready"
        handles.append(handle)
        return identity, bodies, handle

    def clock(identity):
        with _Infernux._RuntimeWorldScope(identity):
            return (int(manager.completed_fixed_step_index), int(manager.published_fixed_step_index))

    try:
        yield manager, build, clock
    finally:
        if manager.is_playing():
            manager.stop()
        retiring = [identity for identity, handle in zip(identities, handles)
                    if handle.state not in ("destroyed", "cancelled")]
        for identity in retiring:
            manager._begin_runtime_world_retirement(identity)
            assert manager._retire_runtime_world_scenes(identity)
        deadline = time.monotonic() + 10.0
        for identity in retiring:
            while not manager._finish_runtime_world_retirement(identity):
                assert time.monotonic() < deadline, "Parallel physics fixture retirement timed out"
                engine.tick(0.0)


def _fixed_timing(manager, identity, step):
    with _Infernux._RuntimeWorldScope(identity):
        return next(row for row in manager.get_fixed_step_timings() if row["step_index"] == step)


@pytest.mark.parametrize("setting,value,message", [
    ("physics_collision_steps", 0, "Physics substeps must be positive"),
    ("physics_time_before_sleep", 0.0, "sleep requires positive quiet time"),
], ids=["initial-preparation", "queued-topology"])
def test_native_loop_contains_initial_gpu_failure_and_advances_peer(
    parallel_physics_worlds, engine, scene, monkeypatch, setting, value, message,
):
    manager, build, clock = parallel_physics_worlds
    # A global surface revision from a retired collider must not admit a
    # solver step in the empty peer, even when the configuration is invalid.
    obj = scene.create_game_object("Surface revision")
    material = _assign_physic_material(obj.add_component("BoxCollider"))
    material.friction = 0.8
    scene.destroy_game_object(obj)
    scene.process_pending_destroys()
    failed, _, failed_handle = build(PhysicsBackend.GPU, 2)
    peer, _, peer_handle = build(PhysicsBackend.CPU, 0)
    assert clock(failed) == clock(peer) == (0, 0)
    for identity in (failed, peer):
        with _Infernux._RuntimeWorldScope(identity):
            manager.play()
    deadline = time.monotonic() + 15.0

    def after_host(_foreground_ready):
        if (
            peer_handle.state == "failed"
            or (failed_handle.state == "failed" and clock(peer)[1] > 0)
            or time.monotonic() >= deadline
        ):
            engine.exit()

    # Run's automatic host path prepares initial topology before admitting a
    # Fixed step. Manual tick/Step would miss this earlier failure boundary.
    with monkeypatch.context() as invalid_configuration:
        invalid_configuration.setattr(EngineConfig.get(), setting, value)
        engine.set_end_frame_callback(after_host)
        try:
            engine.run()
        finally:
            engine.set_end_frame_callback(None)

    assert failed_handle.state == "failed"
    assert message in failed_handle.error
    assert clock(failed) == (0, 0)
    assert peer_handle.state == "ready", peer_handle.error
    assert clock(peer)[1] > 0
    with _Infernux._RuntimeWorldScope(failed):
        assert manager.is_paused()
        assert not manager.fixed_step_pending
        with pytest.raises(RuntimeError, match="physical step failed"):
            manager.play()


def test_native_loop_contains_cpu_fixed_failure_and_advances_peer(
    parallel_physics_worlds, engine, monkeypatch,
):
    manager, build, clock = parallel_physics_worlds
    failed, _, failed_handle = build(PhysicsBackend.CPU, 1)
    peer, _, peer_handle = build(PhysicsBackend.CPU, 0)

    for identity in (failed, peer):
        with _Infernux._RuntimeWorldScope(identity):
            manager.play()

    deadline = time.monotonic() + 15.0

    def after_host(_foreground_ready):
        if peer_handle.state == "failed" or clock(peer)[1] > 2 or time.monotonic() >= deadline:
            engine.exit()

    with monkeypatch.context() as invalid_configuration:
        invalid_configuration.setattr(EngineConfig.get(), "physics_collision_steps", 0)
        engine.set_end_frame_callback(after_host)
        try:
            engine.run()
        finally:
            engine.set_end_frame_callback(None)

    assert failed_handle.state == "failed"
    assert "substeps" in failed_handle.error
    assert clock(failed) == (0, 0)
    assert peer_handle.state == "ready", peer_handle.error
    assert clock(peer)[1] > 0
    with _Infernux._RuntimeWorldScope(failed):
        assert manager.is_paused()
        assert not manager.fixed_step_pending
        with pytest.raises(RuntimeError, match="physical step failed"):
            manager.play()


def test_paused_author_gpu_failure_keeps_last_published_fixed(scene, _physics_play, monkeypatch):
    manager = SceneManager.instance()
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    obj = scene.create_primitive(PrimitiveType.Cube, "Paused author failure")
    obj.add_component("Rigidbody").use_gravity = False
    runtime = _physics_play.start()
    with _physics_play.scope():
        _physics_play.frames(1, manager.get_fixed_time_step())
        before = (int(manager.completed_fixed_step_index), int(manager.published_fixed_step_index))
        handle = manager._get_runtime_world_handle(runtime._runtime_world_id)
        body = runtime.find("Paused author failure").get_component("Rigidbody")
        with monkeypatch.context() as invalid_configuration:
            invalid_configuration.setattr(EngineConfig.get(), "physics_time_before_sleep", 0.0)
            body.mass = 2.0
            deadline = time.monotonic() + 15.0
            while handle.state != "failed":
                assert time.monotonic() < deadline, "Paused author topology failure was not reported"
                _physics_play.tick_host()

        assert "sleep requires positive quiet time" in handle.error
        assert (int(manager.completed_fixed_step_index), int(manager.published_fixed_step_index)) == before
        assert manager.is_paused()
        assert not manager.fixed_step_pending
        with pytest.raises(RuntimeError, match="physical step failed"):
            manager.play()


@pytest.mark.parametrize("publisher_backend", [PhysicsBackend.CPU, PhysicsBackend.GPU], ids=["cpu", "gpu"])
def test_parallel_collision_callback_retires_selected_sibling(parallel_physics_worlds, engine, publisher_backend):
    from infernux.components import InxComponent

    manager, build, clock = parallel_physics_worlds
    dt = manager.get_fixed_time_step()
    publisher, colliding, publisher_handle = build(publisher_backend, 2)
    victim, _, victim_handle = build(PhysicsBackend.GPU, 2)
    survivor, moving, survivor_handle = build(PhysicsBackend.GPU, 2)
    empty, _, empty_handle = build(PhysicsBackend.CPU, 0)
    observations = []
    nested_errors = []

    class StopSiblingOnContact(InxComponent):
        def on_collision_enter(self, _collision):
            if observations:
                return
            try:
                manager._step_worlds_parallel([empty], dt, False)
            except RuntimeError as error:
                nested_errors.append(str(error))
            else:
                nested_errors.append(None)
            with _Infernux._RuntimeWorldScope(victim):
                manager.stop()
            # All selected native owners stay pinned until the parallel call
            # unwinds, even though this sibling has already left Play.
            observations.append((victim_handle.state, manager._retire_runtime_world_scenes(victim)))

    with _Infernux._RuntimeWorldScope(publisher):
        colliding[0].game_object.add_component(StopSiblingOnContact)
    selected = [publisher, victim, survivor, empty]
    assert manager._step_worlds_parallel(selected, dt, False) == 4
    before, _, survivor_before, empty_before = (clock(identity) for identity in selected)
    if publisher_backend == PhysicsBackend.GPU:
        shared = [_fixed_timing(manager, identity, clock(identity)[0]) for identity in selected[:3]]
        assert len({row["physics_submit_ns"] for row in shared}) == 1
        assert shared[0]["physics_submit_ns"] > 0
    with _Infernux._RuntimeWorldScope(publisher):
        colliding[1].position = Vector3(0.75, 10, 0)
    with _Infernux._RuntimeWorldScope(survivor):
        moving[0].add_force(Vector3(1, 0, 0), ForceMode.Impulse)

    # The publisher's real collision delivery Stops the next selected member.
    # It must skip that member, protect even the empty world's admission,
    # and still publish all three remaining members exactly once.
    assert manager._step_worlds_parallel(selected, dt, False) == 3
    assert observations == [("retiring", False)]
    assert len(nested_errors) == 1 and "idle frame boundary" in (nested_errors[0] or "")
    assert publisher_handle.state == survivor_handle.state == empty_handle.state == "ready"
    assert victim_handle.state == "retiring"
    assert victim not in manager._runtime_world_ids
    assert clock(publisher) == (before[0] + 1, before[1] + 1)
    assert clock(survivor) == (survivor_before[0] + 1, survivor_before[1] + 1)
    assert clock(empty) == (empty_before[0] + 1, empty_before[1] + 1)
    with _Infernux._RuntimeWorldScope(survivor):
        assert not manager.fixed_step_pending
        assert moving[0].velocity.x == pytest.approx(1.0, abs=1e-5)
        assert moving[0].position.x == pytest.approx(dt, abs=1e-5)

    # Pins leave with the call, and any sealed GPU receipt must drain in a
    # bounded number of host opportunities rather than retain this world.
    deadline = time.monotonic() + 10.0
    while victim_handle.state != "destroyed":
        assert time.monotonic() < deadline, "Callback-retired sibling retained its native domain"
        if manager._retire_runtime_world_scenes(victim):
            manager._finish_runtime_world_retirement(victim)
        if victim_handle.state != "destroyed":
            engine.tick(0.0)
    with pytest.raises(ValueError, match="identity is not managed"):
        manager._get_runtime_world_handle(victim)

    assert manager._step_worlds_parallel([survivor], dt, False) == 1
    assert clock(survivor) == (survivor_before[0] + 2, survivor_before[1] + 2)
    assert clock(publisher) == (before[0] + 1, before[1] + 1)
    assert clock(empty) == (empty_before[0] + 1, empty_before[1] + 1)
    with _Infernux._RuntimeWorldScope(survivor):
        assert moving[0].position.x == pytest.approx(2 * dt, abs=1e-5)
        assert not manager.fixed_step_pending
    assert manager._step_worlds_parallel([empty], dt, False) == 1
    assert clock(empty) == (empty_before[0] + 2, empty_before[1] + 2)


def test_parallel_lifecycle_begin_stop_skips_fixed_callback(parallel_physics_worlds, runtime_scheduler):
    from conftest import install_runtime_scheduler_bridge

    manager, build, clock = parallel_physics_worlds
    dt = manager.get_fixed_time_step()
    stopped, _, stopped_handle = build(PhysicsBackend.CPU, 1)
    survivor, bodies, survivor_handle = build(PhysicsBackend.CPU, 1)
    selected = [stopped, survivor]
    assert manager._step_worlds_parallel(selected, dt, False) == 2
    before = clock(survivor)
    begins, fixed = [], []

    def begin_frame():
        identity = int(manager._current_runtime_world_id)
        begins.append(identity)
        if identity == stopped:
            manager.stop()

    def fixed_update(_delta):
        identity = int(manager._current_runtime_world_id)
        fixed.append(identity)
        if identity == survivor:
            bodies[0].add_force(Vector3(1, 0, 0), ForceMode.Impulse)

    try:
        # Register one real native Fixed callback per selected world. Its Begin
        # can end Play before the driver decides whether to invoke Fixed.
        manager.set_runtime_lifecycle_callbacks(
            begin_frame, fixed_update, lambda _: None, lambda _: None, lambda _: None, lambda: None)
        for identity in selected:
            with _Infernux._RuntimeWorldScope(identity):
                manager.set_runtime_lifecycle_work_available(True)
                manager.set_runtime_lifecycle_plan(1, 1, 0, 0, 0)
        assert manager._step_worlds_parallel(selected, dt, True) == 1
        assert begins == selected
        assert fixed == [survivor]
        assert stopped_handle.state == "retiring"
        assert survivor_handle.state == "ready"
        assert clock(survivor) == (before[0] + 1, before[1] + 1)
        with _Infernux._RuntimeWorldScope(survivor):
            assert bodies[0].velocity.x == pytest.approx(1.0, abs=1e-5)
            assert bodies[0].position.x == pytest.approx(dt, abs=1e-5)
            assert not manager.fixed_step_pending
    finally:
        # Restore the actual session scheduler and all of its boundary hooks,
        # including when the callback or an assertion fails.
        install_runtime_scheduler_bridge(runtime_scheduler)

    assert manager._retire_runtime_world_scenes(stopped)
    assert manager._finish_runtime_world_retirement(stopped)
    assert stopped_handle.state == "destroyed"
    assert manager._step_worlds_parallel([survivor], dt, False) == 1
    assert clock(survivor) == (before[0] + 2, before[1] + 2)
    with _Infernux._RuntimeWorldScope(survivor):
        assert bodies[0].position.x == pytest.approx(2 * dt, abs=1e-5)


def test_repeated_gpu_layout_rebuilds_preserve_motion_and_apply_each_impulse_once(parallel_physics_worlds):
    manager, build, clock = parallel_physics_worlds
    identity, bodies, _ = build(PhysicsBackend.GPU, 3)
    dt = 0.02
    with _Infernux._RuntimeWorldScope(identity):
        bodies[0].velocity = Vector3(1, 0, 0)
    assert manager._step_worlds_parallel([identity], dt, False) == 1
    first, published = clock(identity)
    assert first == published
    for tick, mass in enumerate((2.0, 3.0, 2.0, 4.0), start=1):
        with _Infernux._RuntimeWorldScope(identity):
            bodies[-1].mass = mass
            bodies[-1].add_force(Vector3(mass, 0, 0), ForceMode.Impulse)
        assert manager._step_worlds_parallel([identity], dt, False) == 1
        assert clock(identity) == (first + tick, first + tick)
        timing = _fixed_timing(manager, identity, first + tick)
        assert timing["physics_init_count"] == 1
        assert 0 < timing["physics_init_submit_ns"] <= timing["physics_submit_ns"]
        assert timing["physics_init_submit_ns"] <= timing["physics_init_complete_ns"] <= timing["physics_complete_ns"]
        with _Infernux._RuntimeWorldScope(identity):
            assert bodies[0].position.x == pytest.approx((tick + 1) * dt, abs=1e-5)
            assert bodies[-1].velocity.x == pytest.approx(tick, abs=1e-5)
            assert bodies[-1].position.x == pytest.approx(6.0 + dt * tick * (tick + 1) / 2, abs=1e-5)


def test_parallel_gpu_capacity_retry_preserves_cpu_and_gpu_peer(parallel_physics_worlds):
    manager, build, clock = parallel_physics_worlds
    dt = 0.02
    cpu, cpu_bodies, cpu_handle = build(PhysicsBackend.CPU, 1)
    gpu, gpu_bodies, gpu_handle = build(PhysicsBackend.GPU, 64)
    gpu_peer, peer_bodies, gpu_peer_handle = build(PhysicsBackend.GPU, 64)
    worlds = [cpu, gpu, gpu_peer]
    with _Infernux._RuntimeWorldScope(cpu):
        cpu_bodies[0].velocity = Vector3(1, 0, 0)
    assert manager._step_worlds_parallel(worlds, dt, False) == 3
    cpu_before = clock(cpu)
    gpu_before = clock(gpu)
    gpu_peer_before = clock(gpu_peer)
    gpu_warm = _fixed_timing(manager, gpu, gpu_before[0])
    peer_warm = _fixed_timing(manager, gpu_peer, gpu_peer_before[0])
    assert gpu_warm["physics_submit_ns"] == peer_warm["physics_submit_ns"] > 0
    assert gpu_warm["physics_complete_ns"] == peer_warm["physics_complete_ns"]
    with _Infernux._RuntimeWorldScope(cpu):
        position_before = cpu_bodies[0].position.x
    with _Infernux._RuntimeWorldScope(gpu):
        gpu_bodies[-1].mass = 2.0
        for index, body in enumerate(gpu_bodies[:-1]):
            body.position = Vector3(index % 8 * 0.03, 10, index // 8 * 0.03)
        gpu_bodies[-1].position = Vector3(0, 30, 0)
        gpu_bodies[-1].add_force(Vector3(6, 0, 0), ForceMode.Impulse)
    with _Infernux._RuntimeWorldScope(gpu_peer):
        peer_bodies[-1].mass = 2.0
        peer_bodies[-1].position = Vector3(0, 30, 0)
        peer_bodies[-1].add_force(Vector3(6, 0, 0), ForceMode.Impulse)

    # The GPU worlds share a batch. Crowding one world exhausts its
    # contact capacity; only that world retries after its peer completes.
    assert manager._step_worlds_parallel(worlds, dt, False) == 3

    assert cpu_handle.state == "ready"
    assert gpu_handle.state == "ready"
    assert gpu_peer_handle.state == "ready"
    assert clock(cpu) == (cpu_before[0] + 1, cpu_before[1] + 1)
    assert clock(gpu) == (gpu_before[0] + 1, gpu_before[1] + 1)
    assert clock(gpu_peer) == (gpu_peer_before[0] + 1, gpu_peer_before[1] + 1)
    gpu_done = _fixed_timing(manager, gpu, gpu_before[0] + 1)
    peer_done = _fixed_timing(manager, gpu_peer, gpu_peer_before[0] + 1)
    cpu_done = _fixed_timing(manager, cpu, cpu_before[0] + 1)
    assert gpu_done["physics_submit_ns"] == peer_done["physics_submit_ns"] > 0
    assert gpu_done["physics_complete_ns"] > peer_done["physics_complete_ns"]
    assert gpu_done["physics_accepted_ns"] == peer_done["physics_accepted_ns"]
    for result in (gpu_done, peer_done):
        assert result["physics_submit_ns"] <= result["physics_accepted_ns"] <= result["physics_observed_ns"]
        assert result["physics_observed_ns"] <= result["physics_complete_ns"]
        assert 0 <= result["physics_wait_ns"] <= result["physics_complete_ns"] - result["physics_accepted_ns"]
    assert cpu_done["physics_accepted_ns"] == cpu_done["physics_observed_ns"] == cpu_done["physics_wait_ns"] == 0
    assert gpu_done["physics_init_count"] > peer_done["physics_init_count"]
    assert 0 < gpu_done["physics_init_submit_ns"] <= gpu_done["physics_init_complete_ns"]
    assert gpu_done["physics_init_complete_ns"] <= gpu_done["physics_complete_ns"]
    assert gpu_done["init_wall_ms"] == pytest.approx(
        (gpu_done["physics_init_complete_ns"] - gpu_done["physics_init_submit_ns"]) * 1e-6
    )
    assert gpu_done["init_device_ms"] == pytest.approx(gpu_done["physics_init_device_ns"] * 1e-6)
    if not gpu_done["physics_init_device_available"]:
        assert gpu_done["physics_init_device_ns"] == 0
    assert cpu_done["physics_init_count"] == 0
    assert not cpu_done["physics_init_device_available"]
    assert 0 < peer_done["published_ns"] < gpu_done["physics_complete_ns"]
    assert 0 < cpu_done["published_ns"] < gpu_done["physics_complete_ns"]
    for identity, bodies in ((gpu, gpu_bodies), (gpu_peer, peer_bodies)):
        with _Infernux._RuntimeWorldScope(identity):
            assert bodies[-1].velocity.x == pytest.approx(3.0, abs=1e-5)
            assert bodies[-1].position.x == pytest.approx(3.0 * dt, abs=1e-5)
            assert not manager.fixed_step_pending
    with _Infernux._RuntimeWorldScope(cpu):
        assert not manager.fixed_step_pending
        assert cpu_bodies[0].position.x == pytest.approx(position_before + dt, abs=1e-5)

    assert manager._step_worlds_parallel([cpu], dt, False) == 1
    assert clock(cpu) == (cpu_before[0] + 2, cpu_before[1] + 2)
    assert clock(gpu) == (gpu_before[0] + 1, gpu_before[1] + 1)
    assert clock(gpu_peer) == (gpu_peer_before[0] + 1, gpu_peer_before[1] + 1)
    with _Infernux._RuntimeWorldScope(cpu):
        assert cpu_bodies[0].position.x == pytest.approx(position_before + 2 * dt, abs=1e-5)


def test_gpu_batched_topology_failure_releases_every_member(parallel_physics_worlds, monkeypatch):
    from infernux.physics import Physics

    manager, build, clock = parallel_physics_worlds
    dt = manager.get_fixed_time_step()
    first, first_bodies, first_handle = build(PhysicsBackend.GPU, 2)
    second, second_bodies, second_handle = build(PhysicsBackend.GPU, 2)
    for identity, bodies, speed in ((first, first_bodies, 1.0), (second, second_bodies, 2.0)):
        with _Infernux._RuntimeWorldScope(identity):
            bodies[0].velocity = Vector3(speed, 0, 0)
    assert manager._step_worlds_parallel([first, second], dt, False) == 2
    first_before, second_before = clock(first), clock(second)
    first_warm = _fixed_timing(manager, first, first_before[0])
    second_warm = _fixed_timing(manager, second, second_before[0])
    assert first_warm["physics_submit_ns"] == second_warm["physics_submit_ns"] > 0
    for identity, bodies in ((first, first_bodies), (second, second_bodies)):
        with _Infernux._RuntimeWorldScope(identity):
            bodies[-1].mass = 2.0
    fields = ("position", "linear_velocity")
    with monkeypatch.context() as invalid_configuration:
        invalid_configuration.setattr(EngineConfig.get(), "physics_time_before_sleep", 0.0)
        # Unedited rows remain readable from the last publication. Only a
        # request including the changed rows needs the shared candidate.
        published = Physics.get_rigidbody_states([first_bodies[0], second_bodies[0]], fields=fields)
        assert tuple(published["position"][:, 0]) == pytest.approx((dt, 2 * dt), abs=1e-5)
        with pytest.raises((ValueError, RuntimeError), match="sleep requires positive quiet time"):
            Physics.get_rigidbody_states([first_bodies[-1], second_bodies[-1]], fields=fields)
        assert clock(first) == first_before
        assert clock(second) == second_before

    # The first failed member must not leave its sibling holding the failed
    # shared candidate. Query that second world alone before touching the first.
    second_state = Physics.get_rigidbody_states(second_bodies, fields=(*fields, "inverse_mass"))
    assert second_state["inverse_mass"][-1] == pytest.approx(.5)
    assert tuple(second_state["position"][0]) == pytest.approx((2 * dt, 10, 0), abs=1e-5)
    assert tuple(second_state["linear_velocity"][0]) == pytest.approx((2, 0, 0), abs=1e-5)
    first_state = Physics.get_rigidbody_states(first_bodies, fields=(*fields, "inverse_mass"))
    assert first_state["inverse_mass"][-1] == pytest.approx(.5)
    assert tuple(first_state["position"][0]) == pytest.approx((dt, 10, 0), abs=1e-5)
    assert tuple(first_state["linear_velocity"][0]) == pytest.approx((1, 0, 0), abs=1e-5)
    assert first_handle.state == second_handle.state == "ready"
    assert clock(first) == first_before
    assert clock(second) == second_before
    assert manager._step_worlds_parallel([first, second], dt, False) == 2
    assert clock(first) == (first_before[0] + 1, first_before[1] + 1)
    assert clock(second) == (second_before[0] + 1, second_before[1] + 1)
    states = Physics.get_rigidbody_states([first_bodies[0], second_bodies[0]], fields=fields)
    assert tuple(states["position"][0]) == pytest.approx((2 * dt, 10, 0), abs=1e-5)
    assert tuple(states["position"][1]) == pytest.approx((4 * dt, 10, 0), abs=1e-5)


def test_gpu_shared_resident_window_retries_only_rejected_world(scene, _physics_play, monkeypatch):
    from infernux.world import WorldManager

    manager = SceneManager.instance()
    dt = manager.get_fixed_time_step()
    monkeypatch.setattr(EngineConfig.get(), "physics_collision_steps", 1)
    monkeypatch.setattr(EngineConfig.get(), "physics_max_contact_constraints", 1)
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    offsets = [Vector3((x - 3.5) * 0.8, (y - 1.5) * 0.8, (z - 1.5) * 0.8)
               for x in range(8) for y in range(4) for z in range(4)]
    for index, offset in enumerate(offsets):
        obj = scene.create_game_object(f"Body{index}")
        obj.transform.position = Vector3(0, 10, 0) + offset
        collider = obj.add_component("SphereCollider")
        collider.radius = 0.25
        collider.is_trigger = True
        body = obj.add_component("Rigidbody")
        body.use_gravity = False
        body.drag = 0.0
    sentinel = scene.create_game_object("Impulse sentinel")
    sentinel.transform.position = Vector3(0, 30, 0)
    sentinel.add_component("SphereCollider")
    probe = sentinel.add_component("Rigidbody")
    probe.use_gravity = False
    probe.drag = 0.0

    _physics_play.start()
    requested = WorldManager.set_world_count(2)
    deadline = time.monotonic() + 30.0
    while not all(world.is_ready for world in requested):
        assert all(world.state not in ("failed", "cancelled", "destroyed") for world in requested)
        assert time.monotonic() < deadline, "Normal Play GPU peer preparation timed out"
        _physics_play.tick_host()
    worlds = WorldManager.get_worlds()
    assert len(worlds) == 2
    gpu, peer = (int(world.id) for world in worlds)
    handle, peer_handle = (manager._get_runtime_world_handle(identity) for identity in (gpu, peer))
    members_by_world = []
    for world in worlds:
        with _Infernux._RuntimeWorldScope(world.id):
            runtime = world.get_active_scene()
            members_by_world.append([runtime.find(f"Body{index}").get_component("Rigidbody")
                                     for index in range(len(offsets))] +
                                    [runtime.find("Impulse sentinel").get_component("Rigidbody")])
    bodies, peer_bodies = members_by_world
    manager.pause()

    def clock(identity):
        with _Infernux._RuntimeWorldScope(identity):
            return (int(manager.completed_fixed_step_index), int(manager.published_fixed_step_index))

    # The normal paused group prewarm seals the matching worlds into one
    # runtime. Later commands preserve that model and its resident window.
    _physics_play.frames(1, dt)
    before, peer_before = clock(gpu), clock(peer)
    gpu_warm = _fixed_timing(manager, gpu, before[0])
    peer_warm = _fixed_timing(manager, peer, peer_before[0])
    assert gpu_warm["physics_submit_ns"] == peer_warm["physics_submit_ns"] > 0
    assert gpu_warm["physics_complete_ns"] == peer_warm["physics_complete_ns"]
    with _Infernux._RuntimeWorldScope(gpu):
        for body, offset in zip(bodies, offsets):
            body.velocity = offset * (-1.0 / dt)
        bodies[-1].add_force(Vector3(3, 0, 0), ForceMode.Impulse)
    with _Infernux._RuntimeWorldScope(peer):
        peer_bodies[-1].add_force(Vector3(3, 0, 0), ForceMode.Impulse)

    ticks = 3
    group = manager._request_paused_runtime_step(ticks * dt)
    assert group
    deadline = time.monotonic() + 20.0
    while manager._observe_paused_runtime_step(group) == _Infernux._RuntimeStepStatus.Pending:
        assert time.monotonic() < deadline, "Shared GPU capacity retry did not settle"
        _physics_play.tick_host()
    assert manager._observe_paused_runtime_step(group) == _Infernux._RuntimeStepStatus.Completed
    assert handle.state == peer_handle.state == "ready"
    assert clock(gpu) == (before[0] + ticks, before[1] + ticks)
    assert clock(peer) == (peer_before[0] + ticks, peer_before[1] + ticks)
    gpu_done = _fixed_timing(manager, gpu, before[0] + ticks)
    peer_done = _fixed_timing(manager, peer, peer_before[0] + ticks)
    assert gpu_done["batched_ticks"] == peer_done["batched_ticks"] == ticks
    # The original layout was already resident. Only the retry needs a new one.
    assert peer_done["physics_init_count"] == 0
    assert peer_done["physics_init_submit_ns"] == peer_done["physics_init_complete_ns"] == 0
    assert gpu_done["physics_init_count"] > 0
    assert gpu_done["physics_init_submit_ns"] >= gpu_done["physics_submit_ns"]
    # Equal first submission identifies the actual shared operation, while
    # the later completion proves that only the overflowing world reran.
    assert gpu_done["physics_submit_ns"] == peer_done["physics_submit_ns"] > 0
    assert gpu_done["physics_complete_ns"] > peer_done["physics_complete_ns"]
    assert 0 < peer_done["published_ns"] < gpu_done["physics_complete_ns"]
    for identity, members in ((gpu, bodies), (peer, peer_bodies)):
        with _Infernux._RuntimeWorldScope(identity):
            assert members[-1].velocity.x == pytest.approx(3.0, abs=1e-5)
            assert members[-1].position.x == pytest.approx(ticks * dt * 3.0, abs=1e-5)
            expected = offsets[0] * (1 - ticks) if identity == gpu else offsets[0]
            assert tuple(members[0].position) == pytest.approx(tuple(Vector3(0, 10, 0) + expected), abs=1e-5)
            assert not manager.fixed_step_pending


def test_gpu_capacity_growth_keeps_fixed_commands_on_replacement(parallel_physics_worlds):
    manager, build, clock = parallel_physics_worlds
    dt = 0.02
    gpu, bodies, handle = build(PhysicsBackend.GPU, 64)
    assert manager._step_worlds_parallel([gpu], dt, False) == 1
    before = clock(gpu)
    with _Infernux._RuntimeWorldScope(gpu):
        assert bodies[-1].position.x > 100
        bodies[-1].mass = 2.0
        for index, body in enumerate(bodies):
            body.position = Vector3(index % 8 * 0.03, 10, index // 8 * 0.03)

    assert manager._step_worlds_parallel([gpu], dt, False) == 1
    assert handle.state == "ready"
    assert clock(gpu) == (before[0] + 1, before[1] + 1)
    with _Infernux._RuntimeWorldScope(gpu):
        assert max(abs(body.position.x) for body in bodies) < 2.0


@pytest.mark.parametrize("dimensions,substeps,boxes",
                         [((8, 4, 4), 1, False), ((8, 4, 4), 2, False), ((8, 6, 4), 1, True)],
                         ids=["grows-and-resumes", "rolls-back-earlier-substep", "grows-beyond-eight-times"])
def test_gpu_resident_window_resumes_only_rejected_ticks(scene, _physics_play, monkeypatch,
                                                        dimensions, substeps, boxes):
    manager = SceneManager.instance()
    dt = manager.get_fixed_time_step()
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    nx, ny, nz = dimensions
    offsets = [Vector3((x - (nx - 1) / 2) * 0.8, (y - (ny - 1) / 2) * 0.8, (z - (nz - 1) / 2) * 0.8)
               for x in range(nx) for y in range(ny) for z in range(nz)]
    for index, offset in enumerate(offsets):
        obj = scene.create_game_object(f"Body{index}")
        obj.transform.position = Vector3(0, 10, 0) + offset
        collider = obj.add_component("BoxCollider" if boxes else "SphereCollider")
        if boxes:
            collider.size = Vector3(0.5, 0.5, 0.5)
        else:
            collider.radius = 0.25
        collider.is_trigger = True
        body = obj.add_component("Rigidbody")
        body.use_gravity = False
        body.drag = 0.0
    sentinel = scene.create_game_object("Impulse sentinel")
    sentinel.transform.position = Vector3(0, 30, 0)
    sentinel.add_component("SphereCollider")
    body = sentinel.add_component("Rigidbody")
    body.mass = 1.0
    body.use_gravity = False
    body.drag = 0.0

    runtime = _physics_play.start()
    handle = manager._get_runtime_world_handle(runtime._runtime_world_id)
    with _physics_play.scope():
        monkeypatch.setattr(EngineConfig.get(), "physics_collision_steps", substeps)
        _physics_play.frames(1, dt)
        before = manager.published_fixed_step_index
        # Reach the center one substep before the rejection. With two
        # substeps this happens inside the subsequently rejected tick.
        converge_time = dt + (substeps - 1) * dt / substeps
        for index, offset in enumerate(offsets):
            runtime.find(f"Body{index}").get_component("Rigidbody").velocity = offset * (-1.0 / converge_time)
        probe = runtime.find("Impulse sentinel").get_component("Rigidbody")
        probe.add_force(Vector3(3, 0, 0), ForceMode.Impulse)

        # The second tick exceeds initial capacity. The 192 boxes generate
        # four-point trigger manifolds: 73,344 contacts exceed the previous
        # scale-eight limit of 69,824, without the 800-sphere allocation.
        ticks = 3
        manager.step(ticks * dt)
        deadline = time.monotonic() + 40.0
        while manager.is_stepping():
            assert time.monotonic() < deadline
            _physics_play.tick_host()

        assert handle.state == "ready"
        assert manager.completed_fixed_step_index == manager.published_fixed_step_index == before + ticks
        assert probe.velocity.x == pytest.approx(3.0, abs=1e-5)
        assert probe.position.x == pytest.approx(ticks * dt * 3.0, abs=1e-5)
        body = runtime.find("Body0").get_component("Rigidbody")
        assert body.position.x == pytest.approx(offsets[0].x * (1.0 - ticks * dt / converge_time), abs=1e-5)
        assert not manager.fixed_step_pending
