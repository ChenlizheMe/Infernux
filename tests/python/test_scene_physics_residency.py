"""Scene publication preserves the physical intent of every resident World."""

from __future__ import annotations

import time

import pytest

from infernux.lib import EngineConfig, Physics, PhysicsBackend, SceneManager, Vector3, _Infernux as native
from infernux.engine.runtime_scene_transaction import SceneDocumentTransaction
from tests.python.test_integration_physics import (
    _collider_authoring_project as _collider_authoring_project,
    _physics_play as _physics_play,
    simulation as simulation,
)


def _hit(x):
    hit = Physics.raycast(Vector3(x, 3, 0), Vector3(0, -1, 0), 6)
    return None if hit is None else (int(hit.body_id), float(hit.distance))


def _queue_change(owner, operation, x):
    owner.transform.position = Vector3(x, 0, 0)
    collider = owner.add_component("BoxCollider")
    if operation == "create_compound":
        collider.enabled = False
        owner.add_component("SphereCollider")
    elif operation in ("disable", "reenable", "move"):
        assert _hit(x) is not None
        if operation in ("disable", "reenable"):
            collider.enabled = False
            if operation == "reenable":
                Physics.sync_transforms()
                assert _hit(x) is None
                collider.enabled = True
        else:
            owner.transform.position = Vector3(x + 4, 0, 0)


def test_first_gpu_body_after_empty_fixed_steps(scene, _physics_play):
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    runtime = _physics_play.start()
    with _physics_play.scope():
        manager = SceneManager.instance()
        dt = manager.get_fixed_time_step()
        _physics_play.frames(8, dt)
        boundary = manager.published_fixed_step_index
        assert boundary >= 8
        obj = runtime.create_game_object("Late GPU body")
        obj.add_component("SphereCollider")
        body = obj.add_component("Rigidbody")
        body.use_gravity = False
        body.drag = 0.0
        body.velocity = Vector3(2, 0, 0)
        _physics_play.frames(1, dt)
        assert manager.published_fixed_step_index == boundary + 1
        assert body.position.x == pytest.approx(2 * dt, abs=1e-5)


def test_gpu_support_spanning_two_broadphase_tiles(scene, _physics_play):
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    scene.create_game_object("Ground").add_component("BoxCollider").size = Vector3(20, 1, 20)
    for index in range(64):
        obj = scene.create_game_object(f"Box{index}")
        obj.transform.position = Vector3((index % 8 - 3.5) * 2, 1, (index // 8 - 3.5) * 2)
        obj.add_component("BoxCollider")
        obj.add_component("Rigidbody")

    runtime = _physics_play.start()
    with _physics_play.scope():
        _physics_play.frames(8, SceneManager.instance().get_fixed_time_step())
        for index in range(64):
            body = runtime.find(f"Box{index}").get_component("Rigidbody")
            assert body.position.y == pytest.approx(1.0, abs=0.005)


def test_live_gpu_scene_finalize_failure_restores_graph_and_resident_motion(scene, _physics_play, monkeypatch):
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    box = scene.create_game_object("OldGpuBox")
    box.transform.position = Vector3(20, 10, 0)
    box.add_component("BoxCollider")
    sentinel = scene.create_game_object("OldGpuSentinel")
    sentinel.transform.position = Vector3(0, 10, 0)
    sentinel.add_component("SphereCollider")
    body = sentinel.add_component("Rigidbody")
    body.use_gravity = False
    body.drag = 0.0
    runtime = _physics_play.start()
    with _physics_play.scope():
        manager = SceneManager.instance()
        old_object = runtime.find("OldGpuSentinel")
        old_body = old_object.get_component("Rigidbody")
        old_collider = old_object.get_component("SphereCollider")
        _physics_play.frames(1, 0.02)
        original_hit = Physics.raycast(Vector3(0, 13, 0), Vector3(0, -1, 0), 5)
        assert original_hit is not None and original_hit.collider.component_id == old_collider.component_id
        original_body_id = original_hit.body_id
        original_objects = [obj.id for obj in runtime.get_all_objects()]
        original_structure = runtime.structure_version
        # Save before motion so full-scene serialization cannot refresh the
        # old host pose and mask a lost resident GPU state during rollback.
        candidate = runtime.serialize_document()
        for document in candidate["objects"]:
            if document["name"] == "OldGpuSentinel":
                document["name"] = "CandidateGpuSentinel"
                document["transform"]["position"] = [40, 10, 0]
            elif document["name"] == "OldGpuBox":
                document["name"] = "CandidateGpuBox"
                document["transform"]["position"] = [30, 10, 0]
        old_body.velocity = Vector3(2, 0, 0)
        _physics_play.frames(5, 0.02)
        clocks = (manager.completed_fixed_step_index, manager.published_fixed_step_index)
        staged = []
        with monkeypatch.context() as invalid_configuration:
            def after_publish():
                assert runtime.find("OldGpuSentinel") is None
                replacement = runtime.find("CandidateGpuSentinel")
                assert replacement is not None and replacement is not old_object
                staged.append(replacement.id)
                invalid_configuration.setattr(EngineConfig.get(), "physics_time_before_sleep", 0.0)

            transaction = SceneDocumentTransaction(
                runtime, document=candidate, clear_registries=False, after_publish=after_publish)
            # No physics query in the hook: automatic native Finalize must
            # initialize the candidate and surface its configuration error.
            assert transaction.run_to_completion(raise_on_failure=False) is False

        assert len(staged) == 1
        assert "sleep requires positive quiet time" in transaction.error
        assert transaction.rolled_back and not transaction.rollback_error
        assert runtime.find("OldGpuSentinel") is old_object
        assert old_object.get_component("Rigidbody") is old_body
        assert old_object.get_component("SphereCollider") is old_collider
        assert runtime.find("CandidateGpuSentinel") is None
        assert [obj.id for obj in runtime.get_all_objects()] == original_objects
        assert runtime.structure_version == original_structure
        assert (manager.completed_fixed_step_index, manager.published_fixed_step_index) == clocks
        restored = Physics.raycast(Vector3(0.2, 13, 0), Vector3(0, -1, 0), 5)
        assert restored is not None and restored.body_id == original_body_id
        assert restored.collider.component_id == old_collider.component_id
        assert Physics.raycast(Vector3(30, 13, 0), Vector3(0, -1, 0), 5) is None
        assert old_body.position.x == pytest.approx(0.2, abs=1e-5)
        assert old_body.position.y == pytest.approx(10.0, abs=1e-5)
        assert old_body.velocity.x == pytest.approx(2.0, abs=1e-5)
        assert (manager.completed_fixed_step_index, manager.published_fixed_step_index) == clocks
        _physics_play.frames(1, 0.02)
        assert old_body.position.x == pytest.approx(0.24, abs=1e-5)

        stable_clocks = (manager.completed_fixed_step_index, manager.published_fixed_step_index)

        def start_preparing():
            transaction = SceneDocumentTransaction(runtime, document=candidate, clear_registries=False).start()
            deadline = time.monotonic() + 20.0
            while transaction.status != "gpu_preparing":
                assert time.monotonic() < deadline, "GPU Scene replacement did not reach preparation"
                assert not transaction.is_complete, transaction.error
                assert not transaction.poll(admit_assets=True), transaction.error
                assert (manager.completed_fixed_step_index, manager.published_fixed_step_index) == stable_clocks
                if transaction.status != "gpu_preparing":
                    _physics_play.tick_host()
            return transaction

        cancelled = start_preparing()
        with pytest.raises(RuntimeError, match="idle frame boundary"):
            manager._step_worlds_parallel([runtime._runtime_world_id], 0.02, False)
        assert (manager.completed_fixed_step_index, manager.published_fixed_step_index) == stable_clocks
        assert cancelled.cancel()
        assert cancelled.status == "cancelled"
        assert cancelled.rolled_back and not cancelled.rollback_error
        assert runtime.find("OldGpuSentinel") is old_object
        assert old_object.get_component("Rigidbody") is old_body
        assert old_object.get_component("SphereCollider") is old_collider
        assert runtime.find("CandidateGpuSentinel") is None
        assert [obj.id for obj in runtime.get_all_objects()] == original_objects
        assert runtime.structure_version == original_structure
        assert (manager.completed_fixed_step_index, manager.published_fixed_step_index) == stable_clocks
        restored = Physics.raycast(Vector3(0.24, 13, 0), Vector3(0, -1, 0), 5)
        assert restored is not None and restored.body_id == original_body_id
        assert old_body.position.x == pytest.approx(0.24, abs=1e-5)

        invalidated = start_preparing()
        runtime.find("CandidateGpuBox").transform.local_scale = Vector3(4, 1, 1)
        # The edited shape needs a new layout. Rejection here proves the old
        # candidate cannot be accepted before the change reaches physics.
        with monkeypatch.context() as invalid_configuration:
            invalid_configuration.setattr(EngineConfig.get(), "physics_time_before_sleep", 0.0)
            assert invalidated.run_to_completion(raise_on_failure=False) is False
        assert "sleep requires positive quiet time" in invalidated.error
        assert invalidated.rolled_back and not invalidated.rollback_error
        assert runtime.find("OldGpuSentinel") is old_object
        assert (manager.completed_fixed_step_index, manager.published_fixed_step_index) == stable_clocks

        accepted = SceneDocumentTransaction(runtime, document=candidate, clear_registries=False)
        accepted.start()
        deadline = time.monotonic() + 20.0
        saw_gpu_pending = False
        while not accepted.is_complete:
            assert time.monotonic() < deadline, "Asynchronous live GPU Scene replacement did not settle"
            terminal = accepted.poll(admit_assets=True)
            assert (manager.completed_fixed_step_index, manager.published_fixed_step_index) == stable_clocks
            if accepted.status == "gpu_preparing":
                assert not terminal
                if not saw_gpu_pending:
                    with pytest.raises(RuntimeError, match="retained scene replacement to finish"):
                        Physics.raycast(Vector3(30, 13, 0), Vector3(0, -1, 0), 5)
                    runtime.find("CandidateGpuBox").transform.local_scale = Vector3(4, 1, 1)
                    saw_gpu_pending = True
            if not terminal:
                _physics_play.tick_host()
        assert saw_gpu_pending
        assert accepted.succeeded, accepted.error
        assert (manager.completed_fixed_step_index, manager.published_fixed_step_index) == stable_clocks
        hit = Physics.raycast(Vector3(31.25, 13, 0), Vector3(0, -1, 0), 5)
        assert hit is not None
        assert hit.collider.component_id == runtime.find("CandidateGpuBox").get_component("BoxCollider").component_id


@pytest.mark.parametrize(
    "operation,boundary,persistent",
    [
        ("create_compound", "python_additive", True),
        ("disable", "python_rollback", False),
        ("reenable", "native_commit", True),
        ("move", "native_commit", True),
    ],
)
def test_other_scene_pending_physics_survives_publication(scene, operation, boundary, persistent, _physics_play):
    if persistent:
        runtime = _physics_play.start()
        with _physics_play.scope():
            _check_scene_publication(runtime, operation, boundary, persistent)
    else:
        _check_scene_publication(scene, operation, boundary, persistent)


def _check_scene_publication(scene, operation, boundary, persistent):
    manager = SceneManager.instance()
    target = manager.create_scene("ReplacementTarget")
    owner = scene.create_game_object("UnaffectedOwner")
    if persistent:
        manager.dont_destroy_on_load(owner)
        manager.prepare_active_scene_replacement()
        assert owner.scene is manager.get_runtime_persistent_scene()
    owner_world = owner.scene
    _queue_change(owner, operation, 20.0)
    document = target.serialize_document()

    if boundary == "native_commit":
        native._preflight_scene_resource_dependencies(document)
        assert target._commit_document(document)
    else:

        def after_publish():
            if boundary == "python_rollback":
                raise RuntimeError("intentional scene publication rejection")

        transaction = SceneDocumentTransaction(
            target,
            document=document,
            clear_registries=False,
            after_publish=after_publish,
        )
        assert transaction.run_to_completion(raise_on_failure=False) is (boundary != "python_rollback")
        if boundary == "python_rollback":
            assert transaction.rolled_back and not transaction.rollback_error

    Physics.sync_transforms()
    assert owner.scene is owner_world
    assert (_hit(20.0) is not None) is (operation not in ("disable", "move"))
    if operation == "move":
        assert _hit(24.0) is not None


@pytest.mark.parametrize(
    "operation,rollback", [("create_single", False), ("create_compound", True), ("disable", False), ("reenable", True)]
)
def test_retained_world_resolves_pending_bodies_before_suspension(scene, operation, rollback):
    # Capture the real empty document before creating the graph to be retained.
    empty = scene.serialize_document()
    owner = scene.create_game_object("RetainedOwner")
    _queue_change(owner, operation, 40.0)
    native._preflight_scene_resource_dependencies(empty)
    token = scene._commit_document_retaining_world(empty)
    assert token is not None
    try:
        # A suspended graph must not re-enter the broadphase through a stale
        # deferred creation/add, even while the rollback token keeps it alive.
        Physics.sync_transforms()
        assert _hit(40.0) is None
        if rollback:
            assert token.rollback()
            assert scene.find("RetainedOwner") is owner
        else:
            token.finalize()
            assert scene.find("RetainedOwner") is None
        Physics.sync_transforms()
        assert (_hit(40.0) is not None) is (rollback and operation != "disable")
    finally:
        if token.is_active:
            token.rollback()


def test_single_prepare_preserves_pending_persistent_reenable(simulation):
    scene = simulation.scene
    manager = SceneManager.instance()
    owner = scene.create_game_object("PersistentSingle")
    manager.dont_destroy_on_load(owner)
    manager.prepare_active_scene_replacement()
    _queue_change(owner, "reenable", 60.0)
    transaction = SceneDocumentTransaction(
        scene,
        document=scene.serialize_document(),
        clear_registries=True,
        before_commit=manager.prepare_active_scene_replacement,
    )
    assert transaction.run_to_completion(), transaction.error
    Physics.sync_transforms()
    assert owner.scene is manager.get_runtime_persistent_scene()
    assert _hit(60.0) is not None
