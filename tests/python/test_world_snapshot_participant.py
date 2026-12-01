"""Replay project participant state through the public snapshot and output APIs."""
from __future__ import annotations

import time

import numpy as np
import pytest

from infernux import compute
from infernux.components.script_loader import load_and_create_component
from infernux.core.assets import AssetManager
from infernux.execution import ExecutionScope
from infernux.lib import EngineConfig, PhysicsBackend, SceneManager, Vector3, _Infernux
from infernux.world import WorldManager, WorldSnapshot
from tests.python.test_integration_physics import _physics_play
from tests.python.test_play_enter_recovery import authoring_project as _collider_authoring_project


_PROBE = '''from infernux import compute
from infernux.components import InxComponent


@compute.kernel
def initialize_trace(trace):
    row = compute.index(trace)
    trace[row] = float(row + 1)


@compute.kernel
def derive_trace(trace, scratch, drive, step, indices):
    row = compute.index(trace)
    value = trace[row]
    if row < 4:
        value = value + drive[0] * float(indices[4]) * step[0]
    if row == 4:
        value = drive[0]
    if row == 5:
        value = float(indices[4])
    if row == 6:
        value = step[1]
    scratch[row] = value


@compute.kernel
def commit_trace(trace, scratch):
    row = compute.index(trace)
    trace[row] = scratch[row]


@compute.kernel
def finish_trace(trace):
    row = compute.index(trace)
    value = trace[row]
    if row == 7:
        value = value + 1.0
    trace[row] = value


class SnapshotParticipant(InxComponent):
    def build_physics(self, plan):
        device = plan.step.device
        trace = compute.buffer(shape=8, dtype=float, device=device)
        scratch = compute.buffer(shape=8, dtype=float, device=device)
        drive = compute.buffer(shape=1, dtype=float, device=device)
        initialize = compute.prepare_work(
            ((initialize_trace, (trace,)),), private_buffers=(trace,),
            inputs={}, outputs={'trace': trace})
        # The first dispatch writes private stage scratch, and the second must
        # consume it before publishing initialized state.
        predict = compute.prepare_work(
            ((derive_trace, (trace, scratch, drive, plan.step, plan.indices)),
             (commit_trace, (trace, scratch))),
            private_buffers=(trace, scratch, drive, plan.step, plan.indices),
            inputs={'trace': trace, 'drive': drive, 'step': plan.step, 'indices': plan.indices},
            outputs={'trace_next': trace})
        accept = compute.prepare_work(
            ((finish_trace, (trace,)),), private_buffers=(trace,),
            inputs={'trace': trace}, outputs={'trace_next': trace})
        self.participant = plan.participant(
            initialize=initialize, predict=predict, accept=accept,
            controls={'drive': (drive, [2.0])}, count=1)
'''


_CPU_EXCHANGE = '''from infernux import compute
from infernux.components import InxComponent
from infernux.components.builtin import Rigidbody


@compute.kernel
def zero(values):
    row = compute.index(values)
    values[row] = 0.0


@compute.kernel
def sample_motion(observed, peer, motion):
    row = compute.index(observed)
    observed[row] = motion[8]
    peer[row] = peer[row] + motion[8]


@compute.kernel
def rigid_response(impulse, peer):
    row = compute.index(impulse)
    value = 0.0
    if row == 0:
        value = 2.0 + peer[0]
    if row == 5:
        value = 0.1
    impulse[row] = value


class CpuExchange(InxComponent):
    def build_physics(self, plan):
        device = plan.step.device
        peer = compute.buffer(shape=2, dtype=float, device=device)
        observed = compute.buffer(shape=2, dtype=float, device=device)
        motion = compute.buffer(shape=16, dtype=float, device=device)
        impulse = compute.buffer(shape=6, dtype=float, device=device)
        self.peer = plan.participant(initialize=compute.prepare_work(
            ((zero, (peer,)),), private_buffers=(peer,), outputs={'peer': peer}), count=2)
        initialize = compute.prepare_work(
            ((zero, (observed,)),), private_buffers=(observed,), outputs={'observed': observed})
        exchange = compute.prepare_work(
            ((sample_motion, (observed, peer, motion)), (rigid_response, (impulse, peer))),
            private_buffers=(observed, peer, motion, impulse),
            inputs={'observed': observed, 'peer_input': peer, 'rigid_motion': motion},
            outputs={'rigid_impulse_delta': impulse})
        self.coupled = plan.participant(initialize=initialize, exchange=exchange, count=2,
            rigidbodies=(self.get_component(Rigidbody),), exchange_states={'peer_input': (self.peer, 'peer')})
'''


@pytest.mark.parametrize('backend', [PhysicsBackend.CPU, PhysicsBackend.GPU], ids=['CPU', 'GPU'])
def test_participant_snapshot_replays_pending_controls_and_state(
    engine, scene, monkeypatch, _collider_authoring_project, _physics_play, backend,
):
    state = _collider_authoring_project
    scene._set_authoring_physics_backend(backend)
    monkeypatch.setattr(EngineConfig.get(), 'physics_collision_steps', 2)
    dt = 0.02
    state.native.set_fixed_time_step(dt)
    script = state.path.parent / 'SnapshotParticipant.py'
    script.write_text(_PROBE, encoding='utf-8')
    database = engine.get_asset_database()
    imported = AssetManager.import_asset(str(script), database=database)
    assert imported.succeeded and imported.guid, imported.error
    author = load_and_create_component(
        str(script), database, 'SnapshotParticipant', script_guid=imported.guid)
    assert author is not None
    scene.create_game_object('Participant').add_py_component(author)

    tools = ExecutionScope()
    runtime = _physics_play.start(world_count=2 if backend == PhysicsBackend.CPU else 1)
    try:
        with _physics_play.scope():
            probe = runtime.find('Participant').get_py_components()[0]
            participant = probe.participant
            assert participant.ready
            world, *siblings = WorldManager.get_worlds()
            manager = SceneManager.instance()

            def capture(*, offset=0, count=None):
                with tools.activate():
                    return participant.capture_output('trace', offset=offset, count=count)

            def read(source):
                before = int(manager.completed_fixed_step_index)
                with tools.activate():
                    request = compute.transfer(source, device='cpu')
                deadline = time.monotonic() + 60.0
                while not request.done:
                    assert time.monotonic() < deadline, 'Participant output transfer timed out'
                    _physics_play.tick_host()
                assert request.status == 'published', request.status
                assert source.ready, source.error
                assert int(manager.completed_fixed_step_index) == before
                return request.result.numpy().copy()

            # Actorless participants have an accepted initial publication as
            # part of normal readiness, before any Fixed or renderer query.
            initial_index = int(manager.published_fixed_step_index)
            initial_snapshot = WorldSnapshot.from_bytes(world.save_snapshot().to_bytes())
            assert int(manager.published_fixed_step_index) == initial_index == 0
            np.testing.assert_array_equal(read(capture()), np.arange(1, 9, dtype=np.float32))

            _physics_play.frames(1, dt)
            frozen = capture()
            saved = read(frozen)
            np.testing.assert_allclose(saved[:4], np.arange(1, 5) + 2 * dt, rtol=0, atol=2e-6)
            np.testing.assert_allclose(saved[4:], [2, 1, dt, 10], rtol=0, atol=2e-6)
            frozen_identity = dict(frozen.identity)
            world.restore_snapshot(initial_snapshot)
            assert int(manager.published_fixed_step_index) == frozen_identity['fixed_step_index']
            np.testing.assert_array_equal(read(capture()), np.arange(1, 9, dtype=np.float32))
            _physics_play.frames(1, dt)
            np.testing.assert_allclose(read(capture()), saved, rtol=0, atol=2e-6)
            partial = capture(offset=1, count=3)
            np.testing.assert_array_equal(read(partial), saved[1:4])
            if backend == PhysicsBackend.CPU:
                assert partial.device == 'cpu' and partial.identity['copy_submission'] is None
                retained = partial.buffer()
                assert retained.readonly and not retained.numpy(copy=False).flags.writeable
                with pytest.raises(ValueError, match='WRITEABLE'):
                    retained.numpy(copy=False).setflags(write=True)
            else:
                assert partial.identity['copy_submission'][2] != 0

            # The accepted controls are still 2; the next prefix is 5/count 3.
            participant.set_control('drive', [5.0])
            participant.set_count(3)
            snapshot = WorldSnapshot.from_bytes(world.save_snapshot().to_bytes())
            expected = []
            for index in range(2):
                _physics_play.frames(1, dt)
                value = read(capture())
                np.testing.assert_allclose(
                    value[:4], saved[:4] + (index + 1) * 15 * dt, rtol=0, atol=3e-6)
                np.testing.assert_allclose(value[4:], [5, 3, dt, 12 + 2 * index], rtol=0, atol=2e-6)
                expected.append(value)

            participant.set_control('drive', [9.0])
            participant.set_count(7)
            _physics_play.frames(1, dt)
            diverged = read(capture())
            assert not np.allclose(diverged, expected[-1])
            before_restore = int(manager.published_fixed_step_index)
            world.restore_snapshot(snapshot)
            assert participant is probe.participant and participant.ready
            assert int(manager.published_fixed_step_index) == before_restore
            np.testing.assert_array_equal(read(capture()), saved)
            for expected_value in expected:
                _physics_play.frames(1, dt)
                np.testing.assert_allclose(read(capture()), expected_value, rtol=0, atol=3e-6)

            # Published sources remain immutable across both forward writes and restore.
            np.testing.assert_array_equal(read(frozen), saved)
            np.testing.assert_array_equal(read(partial), saved[1:4])
            assert frozen.identity == frozen_identity
            if backend == PhysicsBackend.CPU:
                partial.close()
                np.testing.assert_array_equal(retained.numpy(copy=False), saved[1:4])
            else:
                pending = runtime.create_game_object('UnpublishedSnapshotActor')
                pending.add_component('SphereCollider')
                pending.add_component('Rigidbody')
                with pytest.raises(RuntimeError, match='published physics authoring changes'):
                    world.save_snapshot()

        if backend == PhysicsBackend.CPU:
            sibling, = siblings
            with _Infernux._RuntimeWorldScope(sibling.id):
                other = sibling.get_active_scene().find('Participant').get_py_components()[0].participant
                assert other.ready
                with tools.activate():
                    before_sibling = read(other.capture_output('trace'))
                other.set_control('drive', [3.0])
                other.set_count(4)
            assert WorldManager.step_worlds_parallel(dt, worlds=(world, sibling)) == 2
            with _physics_play.scope():
                np.testing.assert_allclose(read(capture())[:4], expected[-1][:4] + 15 * dt, rtol=0, atol=3e-6)
            with _Infernux._RuntimeWorldScope(sibling.id), tools.activate():
                isolated = read(other.capture_output('trace'))
            np.testing.assert_allclose(isolated[:4], before_sibling[:4] + 12 * dt, rtol=0, atol=3e-6)
            np.testing.assert_allclose(isolated[4:], [3, 4, dt, before_sibling[7] + 2], rtol=0, atol=2e-6)
    finally:
        tools.close()


def test_cpu_participant_exchange_updates_peer_and_rigid_motion_within_each_substep(
    engine, scene, monkeypatch, _collider_authoring_project, _physics_play,
):
    state = _collider_authoring_project
    scene._set_authoring_physics_backend(PhysicsBackend.CPU)
    monkeypatch.setattr(EngineConfig.get(), 'physics_collision_steps', 2)
    dt = 0.02
    state.native.set_fixed_time_step(dt)
    script = state.path.parent / 'CpuExchange.py'
    script.write_text(_CPU_EXCHANGE, encoding='utf-8')
    database = engine.get_asset_database()
    imported = AssetManager.import_asset(str(script), database=database)
    assert imported.succeeded and imported.guid, imported.error
    authored = load_and_create_component(str(script), database, 'CpuExchange', script_guid=imported.guid)
    assert authored is not None
    obj = scene.create_game_object('Coupled body')
    obj.transform.position = Vector3(0, 3, 0)
    obj.add_component('BoxCollider')
    body = obj.add_component('Rigidbody')
    body.mass = 2
    body.use_gravity = False
    body.linear_damping = body.angular_damping = 0
    obj.add_py_component(authored)

    runtime = _physics_play.start()
    with _physics_play.scope():
        world, = WorldManager.get_worlds()
        obj = runtime.find('Coupled body')
        body = obj.get_component('Rigidbody')
        owner = obj.get_py_components()[0]
        assert owner.peer.ready and owner.coupled.ready
        snapshot = world.save_snapshot()

        def read(participant, name):
            source = participant.capture_output(name)
            deadline = time.monotonic() + 10
            while not source.done:
                assert time.monotonic() < deadline
                _physics_play.tick_host()
            assert source.ready, source.error
            return source.buffer().numpy(copy=True)

        def advance():
            _physics_play.frames(1, dt)
            # The first substep changes vx to 1. Its published peer feedback
            # raises the second substep's impulse from 2 to 3 N s.
            assert body.velocity.x == pytest.approx(2.5, abs=2e-6)
            assert body.position.x == pytest.approx(0.035, abs=2e-6)
            assert body.angular_velocity.z > 0
            np.testing.assert_allclose(read(owner.coupled, 'observed'), [1, 1], rtol=0, atol=2e-6)
            np.testing.assert_allclose(read(owner.peer, 'peer'), [1, 1], rtol=0, atol=2e-6)

        advance()
        world.restore_snapshot(snapshot)
        advance()
