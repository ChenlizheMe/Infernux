"""Player preparation can use a native document without touching its live Scene."""
from types import SimpleNamespace as S

import pytest

from infernux.engine.player_scene import PlayerSceneService
from infernux.engine.runtime_scene_transaction import SceneDocumentTransaction, SceneDocumentTransactionState


class Programs:
    def __init__(self):
        self.ready = False
        self.polls = 0
        self.cancelled = False

    def prepare_pipelines(self):
        self.polls += 1
        return self.ready

    def cancel(self):
        self.cancelled = True


def prepared_transaction():
    old_scene = S(name='Existing CPU Scene')
    transaction = SceneDocumentTransaction(old_scene, path='candidate.scene')
    transaction._state = SceneDocumentTransactionState.READY_TO_COMMIT
    return transaction, old_scene


@pytest.mark.parametrize("with_compilation", [False, True])
def test_held_player_prepares_once_without_committing_old_scene(with_compilation):
    transaction, scene = prepared_transaction()
    programs = Programs()
    calls = []
    transaction._document = S(_prepare_physics_core_programs=lambda: (calls.append(True) or 6, programs))
    service = PlayerSceneService()
    compiled = []
    if with_compilation:
        service.configure_compilation(S(
            warmup_records=lambda path: (),
            ready=lambda path: compiled.append(path) or True,
        ))
    service._transaction_path = 'candidate.scene'
    service._transaction = transaction
    service._hold_for_activation = True
    service.process_pending_load()
    assert service.is_prepared and programs.polls == 1
    service.process_pending_load()
    assert calls == [True]
    assert programs.polls == 2
    assert transaction.status == 'ready_to_commit'
    assert scene.name == 'Existing CPU Scene'
    assert transaction.background_programs == {'requested': True, 'count': 6, 'pending': True}
    programs.ready = True
    service.process_pending_load()
    assert transaction.status == 'ready_to_commit'
    assert not transaction.background_programs['pending']
    assert 'physics_core_ready' in transaction.phase_timings_ms
    assert not programs.cancelled
    service.process_pending_load()
    assert service.is_prepared and programs.polls == 3 and calls == [True]
    assert compiled == (['candidate.scene'] if with_compilation else [])


def test_cancelled_request_releases_only_its_program_preparation():
    first, _ = prepared_transaction()
    second, _ = prepared_transaction()
    handles = [Programs(), Programs()]
    first._document = S(_prepare_physics_core_programs=lambda: (6, handles[0]))
    second._document = S(_prepare_physics_core_programs=lambda: (6, handles[1]))
    first.prepare_background_programs()
    second.prepare_background_programs()
    assert first.cancel()
    assert handles[0].cancelled and not handles[1].cancelled
    assert first.status == 'cancelled' and second.status == 'ready_to_commit'
    second.cancel()


def test_cpu_or_empty_scene_never_waits_for_programs():
    transaction, _ = prepared_transaction()
    calls = []
    transaction._document = S(_prepare_physics_core_programs=lambda: (calls.append(True) or 0, None))
    transaction.prepare_background_programs()
    transaction.prepare_background_programs()
    assert calls == [True]
    assert transaction.status == 'ready_to_commit'
    assert transaction.background_programs == {'requested': True, 'count': 0, 'pending': False}


def test_failed_background_program_preserves_scene_and_fails_candidate():
    transaction, scene = prepared_transaction()
    def fail():
        raise RuntimeError('Device program rejected')
    transaction._document = S(_prepare_physics_core_programs=fail)
    transaction.prepare_background_programs()
    assert transaction.status == 'failed'
    assert transaction.error == 'Device program rejected'
    assert scene.name == 'Existing CPU Scene'


def test_superseded_request_cancels_before_preparing_any_programs():
    transaction, _ = prepared_transaction()
    transaction._document = S(_prepare_physics_core_programs=lambda: (_ for _ in ()).throw(AssertionError('stale')))
    service = PlayerSceneService()
    service._transaction = transaction
    service._request_generation = 1
    service._hold_for_activation = True
    service.process_pending_load()
    assert transaction.status == 'cancelled'
    assert not transaction.background_programs['requested']
    assert service._transaction is None


def test_program_failure_after_native_commit_uses_retained_world_rollback():
    transaction, _ = prepared_transaction()
    transaction._native_committed = True
    transaction._state = SceneDocumentTransactionState.GPU_PREPARING
    restored = []
    transaction._commit_token = S(is_active=True, rollback=lambda: (restored.append(True) or True))
    transaction._rebuild_python_registries = lambda: None
    def fail():
        raise RuntimeError('Device program rejected')
    transaction._document = S(_prepare_physics_core_programs=fail)
    transaction.prepare_background_programs()
    assert restored == [True]
    assert transaction.status == 'failed' and transaction.rolled_back
    assert not transaction._native_committed
