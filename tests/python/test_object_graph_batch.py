"""Detached native preparation for the existing multi-ObjectGraph restore path."""
import pytest

from infernux.lib import EngineConfig, ForceMode, Physics, PhysicsBackend, SceneManager, Vector3
from tests.python.test_integration_physics import (
    _collider_authoring_project as _collider_authoring_project,
    _physics_play as _physics_play,
)
from tests.python.test_integration_scene import _ObjectGraphRefsComponent

from infernux.engine.component_restore import (
    instantiate_prepared_game_object_documents,
    preflight_game_object_python_components,
)


class _BulkCloneAwakeProbe(_ObjectGraphRefsComponent):
    def awake(self):
        self.awake_count = getattr(self, 'awake_count', 0) + 1
        self.awake_position = tuple(self.transform.position)
        self.awake_scale = tuple(self.transform.local_scale)
        target_object = self.target_object
        target_component = self.target_component
        self.awake_reference_ids = (
            target_object.id if target_object is not None else None,
            target_component.component_id if target_component is not None else None,
        )


def _entry(scene, obj, parent):
    document = obj.serialize_document()
    prepared = preflight_game_object_python_components(
        document, preserve_document_ids=False, reference_scene=scene)
    return document, prepared, parent


def test_batch_replays_only_the_component_with_changed_references(scene, monkeypatch):
    from infernux.components.ref_wrappers import ComponentRef, GameObjectRef

    parent = scene.create_game_object("Parent")
    root = scene.create_game_object("Source")
    child = scene.create_game_object("Child")
    child.set_parent(root, False)
    source = root.add_component(_ObjectGraphRefsComponent)
    target = child.add_component(_ObjectGraphRefsComponent)
    source.target_object = GameObjectRef(child)
    source.target_component = ComponentRef(target)
    entry = _entry(scene, root, parent)
    restored = []
    deserialize = _ObjectGraphRefsComponent._deserialize_fields_document

    def replay(self, *args, **kwargs):
        restored.append(self)
        return deserialize(self, *args, **kwargs)

    monkeypatch.setattr(_ObjectGraphRefsComponent, "_deserialize_fields_document", replay)
    clone, = instantiate_prepared_game_object_documents(scene, [entry])
    copied = clone.get_component(_ObjectGraphRefsComponent)
    copied_child = clone.get_child(0)
    referenced = copied_child.get_component(_ObjectGraphRefsComponent)
    assert restored == [copied]
    assert copied.target_object is copied_child
    assert copied.target_component is referenced
    assert referenced._component_id == referenced._cpp_component.component_id
    assert referenced._component_id != target._component_id
    assert referenced._serialize_fields_document()["__component_id__"] == referenced._component_id


def test_object_graph_batch_remaps_forward_joint_and_keeps_parent_order(scene):
    parent = scene.create_game_object('BatchParent')
    owner = scene.create_game_object('JointOwner')
    owner.add_component('Rigidbody').is_kinematic = True
    target = scene.create_game_object('JointTarget')
    source_body = target.add_component('Rigidbody')
    source_body.is_kinematic = True
    owner.add_component('HingeJoint').connected_body = source_body
    before = parent.get_children()

    first, second = instantiate_prepared_game_object_documents(
        scene, [_entry(scene, owner, parent), _entry(scene, target, parent)])

    assert parent.get_children() == before + [first, second]
    connected = first.get_component('HingeJoint').connected_body
    assert connected.component_id == second.get_component('Rigidbody').component_id
    assert connected.component_id != source_body.component_id
    assert scene.find_by_id(owner.id) is owner
    assert scene.find_by_id(target.id) is target


def test_object_graph_batch_rejects_later_native_document_before_publication(scene):
    parent = scene.create_game_object('BatchParent')
    first = scene.create_game_object('FirstSource')
    first.add_component('SphereCollider')
    second = scene.create_game_object('SecondSource')
    second.add_component('SphereCollider')
    entries = [_entry(scene, first, parent), _entry(scene, second, parent)]
    # Fail native construction after Python preflight, exercising the native
    # batch boundary rather than an earlier script/type validation failure.
    entries[1][0]['components'][0]['type_id'] = 'native:infernux.MissingBatchCandidate'
    before = [obj.id for obj in scene.get_root_objects()]
    structure_before = scene.structure_version

    with pytest.raises(ValueError, match='batch preparation failed|MissingBatchCandidate'):
        instantiate_prepared_game_object_documents(scene, entries)

    assert [obj.id for obj in scene.get_root_objects()] == before
    assert parent.get_children() == []
    assert scene.structure_version == structure_before
    assert scene.find_by_id(first.id) is first
    assert scene.find_by_id(second.id) is second
    assert not scene.has_pending_py_components()


@pytest.mark.parametrize('backend', [PhysicsBackend.CPU, PhysicsBackend.GPU], ids=['CPU', 'GPU'])
@pytest.mark.parametrize('operation', ['replace', 'single', 'batch', 'parent'])
def test_object_graph_runtime_rejects_invalid_physics_before_publication(scene, _physics_play, backend, operation):
    scene._set_authoring_physics_backend(backend)
    support = scene.create_game_object('StableStatic')
    support.add_component('BoxCollider')
    moving = scene.create_game_object('StableCompound')
    moving.transform.position = Vector3(4, 0, 0)
    moving.add_component('BoxCollider')
    body = moving.add_component('Rigidbody')
    body.use_gravity = False
    body.drag = 0.0
    member = scene.create_game_object('StableChild')
    member.set_parent(moving)
    member.transform.local_position = Vector3(2, 0, 0)
    member.add_component('SphereCollider')
    terrain = scene.create_game_object('StaticTerrainTemplate')
    terrain.transform.position = Vector3(20, 0, 0)
    terrain.add_component('HeightfieldCollider')

    runtime = _physics_play.start()
    with _physics_play.scope():
        support = runtime.find('StableStatic')
        moving = runtime.find('StableCompound')
        member = runtime.find('StableChild')
        terrain = runtime.find('StaticTerrainTemplate')
        body = moving.get_component('Rigidbody')
        body.velocity = Vector3(0.25, 0, 0)
        _physics_play.frames(2, 0.02)

        def hit_above(obj, collider_type):
            position = obj.transform.position
            hit = Physics.raycast(Vector3(position.x, position.y + 3, position.z), Vector3(0, -1, 0), 5)
            assert hit is not None
            assert hit.collider.component_id == obj.get_component(collider_type).component_id
            return hit

        static_hit = hit_above(support, 'BoxCollider')
        body_hit = hit_above(moving, 'BoxCollider')
        child_hit = hit_above(member, 'SphereCollider')
        hit_above(terrain, 'HeightfieldCollider')
        assert child_hit.body_id == body_hit.body_id
        before_objects = [obj.id for obj in runtime.get_all_objects()]
        before_structure = runtime.structure_version
        before_body_id = body.component_id
        before_child_id = member.id
        before_child_collider = member.get_component('SphereCollider').component_id
        before_position = body.position.x
        before_children = [child.id for child in moving.get_children()]
        valid = support.serialize_document()
        invalid = moving.serialize_document()
        # Every component and document is valid separately. Only the proposed
        # actor ownership is invalid: Heightfield requires a static actor, while
        # this child would become part of its ancestor's enabled Rigidbody.
        invalid['children'].append(terrain.serialize_document())

        if operation == 'replace':
            committed, _ids = moving._commit_document(invalid, False)
            assert committed is False
        else:
            with pytest.raises((ValueError, RuntimeError), match='Heightfield|static actor|physics|batch preparation'):
                if operation == 'single':
                    runtime._instantiate_document(invalid, None)
                elif operation == 'parent':
                    # The document is valid on its own. Its prospective actor
                    # belongs to an existing Rigidbody outside this graph.
                    runtime._instantiate_document(terrain.serialize_document(), moving)
                else:
                    runtime._instantiate_documents([valid, invalid], [None, None])

        assert [obj.id for obj in runtime.get_all_objects()] == before_objects
        assert runtime.structure_version == before_structure
        assert moving.get_component('Rigidbody').component_id == before_body_id
        assert runtime.find_by_id(before_child_id) is member
        assert member.get_component('SphereCollider').component_id == before_child_collider
        assert [child.id for child in moving.get_children()] == before_children
        assert not runtime.has_pending_py_components()
        Physics.sync_transforms()
        assert hit_above(support, 'BoxCollider').body_id == static_hit.body_id
        assert hit_above(moving, 'BoxCollider').body_id == body_hit.body_id
        assert hit_above(member, 'SphereCollider').body_id == child_hit.body_id
        assert body.position.x == pytest.approx(before_position, abs=1e-6)
        assert body.velocity.x == pytest.approx(0.25, abs=1e-6)
        assert [obj.id for obj in runtime.get_all_objects()] == before_objects
        assert runtime.structure_version == before_structure
        _physics_play.frames(1, 0.02)
        assert body.position.x == pytest.approx(before_position + 0.005, abs=1e-5)

        # Rejection must leave admission usable for a subsequent valid graph,
        # including the GPU layout path, rather than just preserving old rays.
        [(created, _ids)] = runtime._instantiate_documents([valid], [None])
        created.transform.position = Vector3(30, 0, 0)
        Physics.sync_transforms()
        assert hit_above(created, 'BoxCollider').body_id not in {static_hit.body_id, body_hit.body_id}
        _physics_play.frames(1, 0.02)
        assert body.position.x == pytest.approx(before_position + 0.01, abs=1e-5)
        assert hit_above(member, 'SphereCollider').body_id == child_hit.body_id


@pytest.mark.parametrize('operation', ['single', 'batch'])
@pytest.mark.parametrize('attachment', ['root', 'parent'])
def test_object_graph_gpu_topology_initialization_recovers_resident_motion(
    scene, monkeypatch, _physics_play, operation, attachment,
):
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    template = scene.create_game_object('GpuTopologyTemplate')
    template.transform.position = Vector3(20, 10, 0)
    template.add_component('BoxCollider')
    sentinel = scene.create_game_object('GpuResidentMotion')
    sentinel.transform.position = Vector3(0, 10, 0)
    sentinel.add_component('SphereCollider')
    body = sentinel.add_component('Rigidbody')
    body.use_gravity = False
    body.drag = 0.0
    runtime = _physics_play.start()
    with _physics_play.scope():
        manager = SceneManager.instance()
        sentinel = runtime.find('GpuResidentMotion')
        body = sentinel.get_component('Rigidbody')
        _physics_play.frames(1, 0.02)
        original = Physics.raycast(Vector3(0, 13, 0), Vector3(0, -1, 0), 5)
        assert original is not None
        original_body_id = original.body_id
        objects = [obj.id for obj in runtime.get_all_objects()]
        structure = runtime.structure_version
        children = [child.id for child in sentinel.get_children()]
        body.velocity = Vector3(2, 0, 0)
        # Do not read the body or its Transform after these five device ticks:
        # candidate initialization must import GPU state, not a fresh host pose.
        _physics_play.frames(5, 0.02)
        clocks = (manager.completed_fixed_step_index, manager.published_fixed_step_index)
        document = runtime.find('GpuTopologyTemplate').serialize_document()
        document['name'] = 'GpuAppendedCandidate'
        parent = sentinel if attachment == 'parent' else None
        document['transform']['position'] = [2, 0, 0] if parent is not None else [30, 10, 0]
        appended_x = 2.2 if parent is not None else 30.0

        def append():
            if operation == 'single':
                created, _ids = runtime._instantiate_document(document, parent)
            else:
                [(created, _ids)] = runtime._instantiate_documents([document], [parent])
            return created

        with monkeypatch.context() as invalid_configuration:
            invalid_configuration.setattr(EngineConfig.get(), 'physics_time_before_sleep', 0.0)
            # Real GPU initialization must fail at append admission while the
            # previous graph, owner identities and device motion remain intact.
            with pytest.raises((ValueError, RuntimeError), match='sleep requires positive quiet time'):
                append()
            assert [obj.id for obj in runtime.get_all_objects()] == objects
            assert runtime.structure_version == structure
            assert runtime.find('GpuAppendedCandidate') is None
            assert runtime.find_by_id(sentinel.id) is sentinel
            assert sentinel.get_component('Rigidbody') is body
            assert [child.id for child in sentinel.get_children()] == children
            assert not runtime.has_pending_py_components()
            assert (manager.completed_fixed_step_index, manager.published_fixed_step_index) == clocks

        resident_after_failure = Physics.raycast(Vector3(0.2, 13, 0), Vector3(0, -1, 0), 5)
        assert resident_after_failure is not None and resident_after_failure.body_id == original_body_id
        assert resident_after_failure.collider.component_id == sentinel.get_component('SphereCollider').component_id
        assert Physics.raycast(Vector3(appended_x, 13, 0), Vector3(0, -1, 0), 5) is None
        assert (manager.completed_fixed_step_index, manager.published_fixed_step_index) == clocks

        # Retry the same ordinary entry after correcting the configuration.
        # Keep body/Transform reads until after success to exercise device-state
        # handoff rather than a newly materialized CPU pose.
        created = append()
        assert created is not None and created.id not in objects
        assert runtime.find('GpuAppendedCandidate') is created
        assert runtime.structure_version > structure
        assert [obj.id for obj in runtime.get_all_objects()] == objects + [created.id]
        assert [child.id for child in sentinel.get_children()] == children + ([created.id] if parent else [])
        created_hit = Physics.raycast(Vector3(appended_x, 13, 0), Vector3(0, -1, 0), 5)
        assert created_hit is not None
        assert created_hit.collider.component_id == created.get_component('BoxCollider').component_id
        resident_hit = Physics.raycast(Vector3(0.2, 13, 0), Vector3(0, -1, 0), 5)
        assert resident_hit is not None and resident_hit.body_id == original_body_id
        if parent is not None:
            assert created_hit.body_id == original_body_id
        else:
            assert created_hit.body_id != original_body_id
        assert body.position.x == pytest.approx(0.2, abs=1e-5)
        assert body.position.y == pytest.approx(10.0, abs=1e-5)
        assert body.velocity.x == pytest.approx(2.0, abs=1e-5)
        assert (manager.completed_fixed_step_index, manager.published_fixed_step_index) == clocks
        _physics_play.frames(1, 0.02)
        assert body.position.x == pytest.approx(0.24, abs=1e-5)
        assert body.velocity.x == pytest.approx(2.0, abs=1e-5)


def test_game_object_gpu_python_bulk_clone_awake_sees_own_references_and_final_transforms(
    scene, _physics_play,
):
    from infernux.components.ref_wrappers import ComponentRef, GameObjectRef
    from infernux.lib import GameObject

    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    source = scene.create_game_object('PythonBulkCloneSource')
    source.transform.position = Vector3(20, 10, 0)
    source.add_component('BoxCollider')
    child = scene.create_game_object('PythonBulkCloneChild')
    child.set_parent(source, False)
    child.transform.local_position = Vector3(1, 0, 0)
    root_probe = source.add_component(_BulkCloneAwakeProbe)
    child_probe = child.add_component(_BulkCloneAwakeProbe)
    root_probe.target_object = GameObjectRef(child)
    root_probe.target_component = ComponentRef(child_probe)
    child_probe.target_object = GameObjectRef(source)
    child_probe.target_component = ComponentRef(root_probe)
    parent = scene.create_game_object('PythonBulkCloneParent')
    parent.transform.position = Vector3(10, 2, 3)

    runtime = _physics_play.start()
    with _physics_play.scope():
        source = runtime.find('PythonBulkCloneSource')
        child = source.get_child(0)
        parent = runtime.find('PythonBulkCloneParent')
        root_probe = source.get_component(_BulkCloneAwakeProbe)
        child_probe = child.get_component(_BulkCloneAwakeProbe)
        assert root_probe.target_object is child
        assert root_probe.target_component is child_probe
        assert child_probe.target_object is source
        assert child_probe.target_component is root_probe
        positions = [(30, 10, 0), (40, 10, 0)]
        scales = [(2, 1, 1), (3, 2, 1)]
        clones = GameObject.instantiate(source, positions=positions, scales=scales, parent=parent)

        assert len(clones) == 2
        all_probes = [root_probe, child_probe]
        all_object_ids = {source.id, child.id}
        for clone, position, scale in zip(clones, positions, scales):
            copied_child = clone.get_child(0)
            copied_root_probe = clone.get_component(_BulkCloneAwakeProbe)
            copied_child_probe = copied_child.get_component(_BulkCloneAwakeProbe)
            assert clone.get_parent() is parent
            assert clone.id not in all_object_ids and copied_child.id not in all_object_ids
            all_object_ids.update((clone.id, copied_child.id))
            assert copied_root_probe.target_object is copied_child
            assert copied_root_probe.target_component is copied_child_probe
            assert copied_child_probe.target_object is clone
            assert copied_child_probe.target_component is copied_root_probe
            assert copied_root_probe.awake_count == copied_child_probe.awake_count == 1
            assert copied_root_probe.awake_position == pytest.approx(position, abs=1e-5)
            assert copied_root_probe.awake_scale == pytest.approx(scale, abs=1e-5)
            assert copied_child_probe.awake_position == pytest.approx(
                (position[0] + scale[0], position[1], position[2]), abs=1e-5,
            )
            assert copied_child_probe.awake_scale == pytest.approx((1, 1, 1), abs=1e-5)
            assert copied_root_probe.awake_reference_ids == (copied_child.id, copied_child_probe.component_id)
            assert copied_child_probe.awake_reference_ids == (clone.id, copied_root_probe.component_id)
            hit = Physics.raycast(Vector3(position[0], position[1] + 3, position[2]), Vector3(0, -1, 0), 5)
            assert hit is not None and hit.game_object is clone
            assert hit.collider.component_id == clone.get_component('BoxCollider').component_id
            all_probes.extend((copied_root_probe, copied_child_probe))
        assert len({id(probe) for probe in all_probes}) == 6
        assert len({probe.component_id for probe in all_probes}) == 6
        assert root_probe.target_object is child and root_probe.target_component is child_probe
        assert child_probe.target_object is source and child_probe.target_component is root_probe
        assert not runtime.has_pending_py_components()


@pytest.mark.parametrize('operation', ['scalar', 'positions'])
def test_game_object_gpu_instantiate_rejects_before_publication_and_retries_final_placements(
    scene, monkeypatch, _physics_play, operation,
):
    from infernux.lib import GameObject

    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    source = scene.create_game_object('PublicGpuCloneSource')
    source.transform.position = Vector3(20, 10, 0)
    source.add_component('BoxCollider')
    parent = scene.create_game_object('PublicGpuCloneParent')
    parent.transform.position = Vector3(10, 2, 3)
    moving = scene.create_game_object('PublicGpuCloneResident')
    moving.transform.position = Vector3(0, 10, 0)
    moving.add_component('SphereCollider')
    body = moving.add_component('Rigidbody')
    body.use_gravity = False
    body.drag = 0.0

    runtime = _physics_play.start()
    with _physics_play.scope():
        manager = SceneManager.instance()
        source = runtime.find('PublicGpuCloneSource')
        parent = runtime.find('PublicGpuCloneParent')
        moving = runtime.find('PublicGpuCloneResident')
        body = moving.get_component('Rigidbody')
        assert source.active
        _physics_play.frames(1, 0.02)
        original = Physics.raycast(Vector3(0, 13, 0), Vector3(0, -1, 0), 5)
        source_hit = Physics.raycast(Vector3(20, 13, 0), Vector3(0, -1, 0), 5)
        assert original is not None and source_hit is not None
        source_collider = source.get_component('BoxCollider')
        objects = [obj.id for obj in runtime.get_all_objects()]
        structure = runtime.structure_version
        children = [child.id for child in parent.get_children()]
        positions = [(30.0, 10.0, 0.0)] if operation == 'scalar' else [
            (30.0, 10.0, 0.0), (34.0, 10.0, 0.0),
        ]

        def instantiate():
            if operation == 'scalar':
                return [GameObject.instantiate(source, position=Vector3(*positions[0]), parent=parent)]
            return GameObject.instantiate(source, positions=positions, parent=parent)

        body.velocity = Vector3(2, 0, 0)
        _physics_play.frames(5, 0.02)
        clocks = (manager.completed_fixed_step_index, manager.published_fixed_step_index)
        with monkeypatch.context() as invalid_configuration:
            invalid_configuration.setattr(EngineConfig.get(), 'physics_time_before_sleep', 0.0)
            with pytest.raises((ValueError, RuntimeError), match='sleep requires positive quiet time'):
                instantiate()
            assert [obj.id for obj in runtime.get_all_objects()] == objects
            assert runtime.structure_version == structure
            assert [child.id for child in parent.get_children()] == children
            assert runtime.find_by_id(source.id) is source
            assert source.get_component('BoxCollider') is source_collider
            assert moving.get_component('Rigidbody') is body
            assert not runtime.has_pending_py_components()
            assert (manager.completed_fixed_step_index, manager.published_fixed_step_index) == clocks

        resident = Physics.raycast(Vector3(0.2, 13, 0), Vector3(0, -1, 0), 5)
        retained_source = Physics.raycast(Vector3(20, 13, 0), Vector3(0, -1, 0), 5)
        assert resident is not None and resident.body_id == original.body_id
        assert retained_source is not None and retained_source.body_id == source_hit.body_id
        for x, y, z in positions:
            assert Physics.raycast(Vector3(x, y + 3, z), Vector3(0, -1, 0), 5) is None

        created = instantiate()
        assert len(created) == len(positions)
        assert all(clone is not None and clone is not source for clone in created)
        created_ids = [clone.id for clone in created]
        assert len(set(created_ids)) == len(created_ids)
        assert not set(created_ids).intersection(objects)
        assert set(obj.id for obj in runtime.get_all_objects()) == set(objects + created_ids)
        assert [child.id for child in parent.get_children()] == children + created_ids
        assert runtime.structure_version > structure
        hit_body_ids = {original.body_id, source_hit.body_id}
        for clone, position in zip(created, positions):
            assert clone.get_parent() is parent
            assert tuple(clone.transform.position) == pytest.approx(position, abs=1e-5)
            assert tuple(clone.transform.local_position) == pytest.approx(
                (position[0] - 10, position[1] - 2, position[2] - 3), abs=1e-5,
            )
            collider = clone.get_component('BoxCollider')
            assert collider.component_id != source_collider.component_id
            hit = Physics.raycast(Vector3(position[0], position[1] + 3, position[2]), Vector3(0, -1, 0), 5)
            assert hit is not None and hit.game_object is clone
            assert hit.collider.component_id == collider.component_id
            assert hit.body_id not in hit_body_ids
            hit_body_ids.add(hit.body_id)
        assert source.transform.position.x == pytest.approx(20, abs=1e-5)
        assert body.position.x == pytest.approx(0.2, abs=1e-5)
        assert body.velocity.x == pytest.approx(2.0, abs=1e-5)
        assert (manager.completed_fixed_step_index, manager.published_fixed_step_index) == clocks
        _physics_play.frames(1, 0.02)
        assert body.position.x == pytest.approx(0.24, abs=1e-5)
        assert body.velocity.x == pytest.approx(2.0, abs=1e-5)


@pytest.mark.parametrize('owner_kind', ['rigidbody_root', 'compound_child'])
def test_object_graph_gpu_replacement_initialization_preserves_live_owner_on_rejection(
    scene, monkeypatch, _physics_play, owner_kind,
):
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    moving = scene.create_game_object('GpuReplacementMoving')
    moving.transform.position = Vector3(0, 10, 0)
    moving.add_component('SphereCollider')
    body = moving.add_component('Rigidbody')
    body.use_gravity = False
    body.drag = 0.0
    if owner_kind == 'compound_child':
        child = scene.create_game_object('GpuReplacementChild')
        child.set_parent(moving, False)
        child.transform.local_position = Vector3(2, 0, 0)
        child.add_component('BoxCollider')

    runtime = _physics_play.start()
    with _physics_play.scope():
        manager = SceneManager.instance()
        moving = runtime.find('GpuReplacementMoving')
        body = moving.get_component('Rigidbody')
        is_child = owner_kind == 'compound_child'
        root = runtime.find('GpuReplacementChild') if is_child else moving
        collider_type = 'BoxCollider' if is_child else 'SphereCollider'
        transform = root.transform
        collider = root.get_component(collider_type)
        root_id, transform_id, collider_id = root.id, transform.component_id, collider.component_id
        body_id = body.component_id
        old_name = root.name
        objects = [obj.id for obj in runtime.get_all_objects()]
        structure = runtime.structure_version
        children = [obj.id for obj in moving.get_children()]
        _physics_play.frames(1, 0.02)
        original = Physics.raycast(Vector3(0, 13, 0), Vector3(0, -1, 0), 5)
        assert original is not None
        native_body_id = original.body_id
        document = root.serialize_document()
        document['name'] = 'GpuAcceptedReplacement'
        document['transform']['position'] = [3, 0, 0] if is_child else [30, 10, 0]
        body.velocity = Vector3(2, 0, 0)
        # Retain five ticks only on the device before real candidate admission.
        _physics_play.frames(5, 0.02)
        clocks = (manager.completed_fixed_step_index, manager.published_fixed_step_index)

        with monkeypatch.context() as invalid_configuration:
            invalid_configuration.setattr(EngineConfig.get(), 'physics_time_before_sleep', 0.0)
            committed, _ids = root._commit_document(document, True)
            assert committed is False
            assert runtime.find_by_id(root_id) is root
            assert root.id == root_id and root.name == old_name
            assert root.transform is transform and transform.component_id == transform_id
            assert root.get_component(collider_type) is collider
            assert collider.component_id == collider_id
            assert moving.get_component('Rigidbody') is body and body.component_id == body_id
            assert [obj.id for obj in runtime.get_all_objects()] == objects
            assert runtime.structure_version == structure
            assert [obj.id for obj in moving.get_children()] == children
            assert runtime.find('GpuAcceptedReplacement') is None
            assert not runtime.has_pending_py_components()
            assert (manager.completed_fixed_step_index, manager.published_fixed_step_index) == clocks

        resident = Physics.raycast(Vector3(0.2, 13, 0), Vector3(0, -1, 0), 5)
        assert resident is not None and resident.body_id == native_body_id
        root_x = 2.2 if is_child else 0.2
        retained_hit = Physics.raycast(Vector3(root_x, 13, 0), Vector3(0, -1, 0), 5)
        assert retained_hit is not None and retained_hit.body_id == native_body_id
        assert retained_hit.collider.component_id == collider_id
        assert retained_hit.game_object is root
        assert body.position.x == pytest.approx(0.2, abs=1e-5)
        assert body.velocity.x == pytest.approx(2.0, abs=1e-5)
        assert (manager.completed_fixed_step_index, manager.published_fixed_step_index) == clocks
        _physics_play.frames(1, 0.02)
        assert body.position.x == pytest.approx(0.24, abs=1e-5)
        assert body.velocity.x == pytest.approx(2.0, abs=1e-5)
        retry_clocks = (manager.completed_fixed_step_index, manager.published_fixed_step_index)

        committed, _ids = root._commit_document(document, True)
        assert committed is True
        assert runtime.find('GpuAcceptedReplacement') is root
        assert runtime.find_by_id(root_id) is root
        assert root.transform is transform and transform.component_id == transform_id
        assert [obj.id for obj in runtime.get_all_objects()] == objects
        assert (manager.completed_fixed_step_index, manager.published_fixed_step_index) == retry_clocks
        accepted_x = 3.24 if is_child else 30.0
        accepted_hit = Physics.raycast(Vector3(accepted_x, 13, 0), Vector3(0, -1, 0), 5)
        assert accepted_hit is not None
        assert accepted_hit.game_object is root
        assert accepted_hit.collider.game_object is root
        assert accepted_hit.collider.component_id == root.get_component(collider_type).component_id
        if is_child:
            assert accepted_hit.body_id == native_body_id
            assert moving.get_component('Rigidbody') is body
            assert body.position.x == pytest.approx(0.24, abs=1e-5)
            assert body.velocity.x == pytest.approx(2.0, abs=1e-5)
            _physics_play.frames(1, 0.02)
            assert body.position.x == pytest.approx(0.28, abs=1e-5)


@pytest.mark.parametrize('operation', [
    'invalid_replace', 'ordinary_spawn', 'invalid_spawn', 'valid_replace', 'valid_then_invalid', 'valid_then_spawn',
])
@pytest.mark.parametrize('fixed_path', ['host', 'batch'])
def test_object_graph_gpu_collision_callback_transaction_preserves_publication(
    scene, monkeypatch, _physics_play, operation, fixed_path,
):
    from infernux.components import InxComponent
    from infernux.lib import GameObject

    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    for name, x, y, dynamic in [
        ('CallbackStatic', 0, 0, False), ('CallbackMoving', 0, 3, True),
        ('CallbackTarget', 8, 3, True), ('CallbackSpawnSource', 20, 3, False),
    ]:
        obj = scene.create_game_object(name)
        obj.transform.position = Vector3(x, y, 0)
        obj.add_component('BoxCollider')
        if dynamic:
            body = obj.add_component('Rigidbody')
            body.use_gravity = False
            body.drag = 0.0

    runtime = _physics_play.start()
    with _physics_play.scope():
        manager = SceneManager.instance()
        delta = manager.get_fixed_time_step()
        world_id = runtime._runtime_world_id

        def advance():
            if fixed_path == 'host':
                _physics_play.frames(1, delta)
            else:
                assert manager._step_worlds_parallel([world_id], delta, False) == 1

        advance()
        assert (manager.completed_fixed_step_index, manager.published_fixed_step_index) == (1, 1)
        target = runtime.find('CallbackTarget')
        original_transform = target.transform
        original_body = target.get_component('Rigidbody')
        original_body_handle = original_body.handle
        original_hit = Physics.raycast(Vector3(8, 6, 0), Vector3(0, -1, 0), 6)
        assert original_hit is not None
        candidate = target.serialize_document()
        candidate['name'] = 'CallbackReplacement'
        candidate['transform']['position'] = [12, 3, 0]
        source = runtime.find('CallbackSpawnSource')
        second_candidate = source.serialize_document()
        second_candidate['transform']['position'] = [40, 3, 0]
        valid_replacement = operation in {'valid_replace', 'valid_then_invalid', 'valid_then_spawn'}
        original_quiet_time = EngineConfig.get().physics_time_before_sleep
        observations = {'calls': 0}
        callback_errors = []
        spawned = []

        class TransactionOnContact(InxComponent):
            def on_collision_enter(self, _collision):
                observations['calls'] += 1
                if observations['calls'] != 1:
                    return
                observations['clock'] = manager.completed_fixed_step_index
                try:
                    if operation == 'invalid_replace':
                        with monkeypatch.context() as invalid_configuration:
                            invalid_configuration.setattr(EngineConfig.get(), 'physics_time_before_sleep', 0.0)
                            committed, _ids = target._commit_document(candidate, False)
                        observations['committed'] = committed
                        observations['old_body_retained'] = target.get_component('Rigidbody') is original_body
                        observations['old_transform_retained'] = target.transform is original_transform
                        observations['old_name_retained'] = target.name == 'CallbackTarget'
                    elif operation == 'invalid_spawn':
                        with monkeypatch.context() as invalid_configuration:
                            invalid_configuration.setattr(EngineConfig.get(), 'physics_time_before_sleep', 0.0)
                            try:
                                GameObject.instantiate(source, position=Vector3(30, 3, 0))
                            except ValueError as error:
                                observations['spawn_error'] = str(error)
                    elif operation == 'ordinary_spawn':
                        spawned.append(GameObject.instantiate(source, position=Vector3(30, 3, 0)))
                        observations['held_spawn'] = Physics.raycast(Vector3(30, 6, 0), Vector3(0, -1, 0), 6)
                    else:
                        committed, _ids = target._commit_document(candidate, False)
                        observations['committed'] = committed
                        if committed:
                            target.get_component('Rigidbody').velocity = Vector3(1, 0, 0)
                            observations['held_ray'] = Physics.raycast(Vector3(12, 6, 0), Vector3(0, -1, 0), 6)
                        if operation == 'valid_then_invalid':
                            with monkeypatch.context() as invalid_configuration:
                                invalid_configuration.setattr(EngineConfig.get(), 'physics_time_before_sleep', 0.0)
                                observations['second_committed'], _ids = source._commit_document(second_candidate, False)
                        if operation == 'valid_then_spawn':
                            spawned.append(GameObject.instantiate(source, position=Vector3(30, 3, 0)))
                            observations['held_spawn'] = Physics.raycast(Vector3(30, 6, 0), Vector3(0, -1, 0), 6)
                except Exception as error:
                    callback_errors.append(str(error))

        moving = runtime.find('CallbackMoving')
        moving.add_component(TransactionOnContact)
        objects = [obj.id for obj in runtime.get_all_objects()]
        structure = runtime.structure_version
        original_body.velocity = Vector3(2, 0, 0)
        moving.transform.position = Vector3(0, 0.75, 0)

        # Collision delivery follows the accepted solver result for step 2.
        # The callback transaction must finish without losing that publication.
        advance()
        assert observations['calls'] == 1
        assert observations['clock'] == 2
        assert not callback_errors, callback_errors
        assert EngineConfig.get().physics_time_before_sleep == original_quiet_time
        assert (manager.completed_fixed_step_index, manager.published_fixed_step_index) == (2, 2)
        assert not runtime.has_pending_py_components()

        if operation == 'invalid_replace':
            assert observations['committed'] is False
            assert observations['old_body_retained']
            assert observations['old_transform_retained']
            assert observations['old_name_retained']
            assert runtime.resolve_component(original_body_handle) is original_body._cpp_component
            assert [obj.id for obj in runtime.get_all_objects()] == objects
            assert runtime.structure_version == structure
            assert runtime.find('CallbackReplacement') is None
            assert Physics.raycast(Vector3(12, 6, 0), Vector3(0, -1, 0), 6) is None
        elif operation == 'invalid_spawn':
            assert 'sleep requires positive quiet time' in observations['spawn_error']
            assert [obj.id for obj in runtime.get_all_objects()] == objects
            assert runtime.structure_version == structure
            assert Physics.raycast(Vector3(30, 6, 0), Vector3(0, -1, 0), 6) is None
        if operation in {'ordinary_spawn', 'valid_then_spawn'}:
            assert observations['held_spawn'] is None
            assert len(spawned) == 1 and spawned[0] is not None
            assert spawned[0].id not in objects
            spawned_hit = Physics.raycast(Vector3(30, 6, 0), Vector3(0, -1, 0), 6)
            assert spawned_hit is not None and spawned_hit.game_object is spawned[0]
            assert spawned_hit.collider.component_id == spawned[0].get_component('BoxCollider').component_id
        if valid_replacement:
            assert observations['committed'] is True
            assert observations['held_ray'] is None
            if operation == 'valid_then_invalid':
                assert observations['second_committed'] is False
                source_hit = Physics.raycast(Vector3(20, 6, 0), Vector3(0, -1, 0), 6)
                assert source_hit is not None and source_hit.game_object is source
            assert runtime.find('CallbackReplacement') is target
            assert target.transform is original_transform
            replacement_hit = Physics.raycast(Vector3(12, 6, 0), Vector3(0, -1, 0), 6)
            assert replacement_hit is not None and replacement_hit.game_object is target
            assert replacement_hit.collider.component_id == target.get_component('BoxCollider').component_id

        body = target.get_component('Rigidbody')
        expected_x = 12.0 if valid_replacement else 8.0 + 2 * delta
        expected_velocity = 1.0 if valid_replacement else 2.0
        assert body.position.x == pytest.approx(expected_x, abs=1e-5)
        assert body.velocity.x == pytest.approx(expected_velocity, abs=1e-5)
        if not valid_replacement:
            retained_hit = Physics.raycast(Vector3(expected_x, 6, 0), Vector3(0, -1, 0), 6)
            assert retained_hit is not None and retained_hit.body_id == original_hit.body_id
        advance()
        assert observations['calls'] == 1
        assert (manager.completed_fixed_step_index, manager.published_fixed_step_index) == (3, 3)
        assert body.position.x == pytest.approx(expected_x + expected_velocity * delta, abs=1e-5)
        assert body.position.y == pytest.approx(3.0, abs=1e-5)
        assert body.velocity.x == pytest.approx(expected_velocity, abs=1e-5)


def test_object_graph_gpu_fixed_update_append_failure_preserves_upcoming_step(
    scene, monkeypatch, _physics_play,
):
    from infernux.components import InxComponent

    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    template = scene.create_game_object('FixedAppendTemplate')
    template.transform.position = Vector3(20, 10, 0)
    template.add_component('BoxCollider')
    moving = scene.create_game_object('FixedAppendResident')
    moving.transform.position = Vector3(0, 10, 0)
    moving.add_component('SphereCollider')
    body = moving.add_component('Rigidbody')
    body.use_gravity = False
    body.drag = 0.0

    runtime = _physics_play.start()
    with _physics_play.scope():
        manager = SceneManager.instance()
        delta = manager.get_fixed_time_step()
        moving = runtime.find('FixedAppendResident')
        body = moving.get_component('Rigidbody')
        _physics_play.frames(1, delta)
        original = Physics.raycast(Vector3(0, 13, 0), Vector3(0, -1, 0), 5)
        assert original is not None
        position = body.position.x
        document = runtime.find('FixedAppendTemplate').serialize_document()
        document['name'] = 'RejectedFixedAppend'
        document['transform']['position'] = [30, 10, 0]
        sleep_time = EngineConfig.get().physics_time_before_sleep

        class FixedAppendProbe(InxComponent):
            def awake(self):
                self.calls = 0
                self.error = None
                self.clocks_after_append = None

            def fixed_update(self, _delta_time):
                self.calls += 1
                if self.calls != 1:
                    return
                # Restore the setting before returning to the real upcoming
                # solver; only candidate initialization should see the error.
                with monkeypatch.context() as invalid_configuration:
                    invalid_configuration.setattr(EngineConfig.get(), 'physics_time_before_sleep', 0.0)
                    try:
                        runtime._instantiate_document(document, None)
                    except (ValueError, RuntimeError) as error:
                        self.error = str(error)
                self.clocks_after_append = (
                    manager.completed_fixed_step_index,
                    manager.published_fixed_step_index,
                )

        probe = moving.add_component(FixedAppendProbe)
        objects = [obj.id for obj in runtime.get_all_objects()]
        structure = runtime.structure_version
        clocks = (manager.completed_fixed_step_index, manager.published_fixed_step_index)
        body.velocity = Vector3(2, 0, 0)
        _physics_play.frames(1, delta)

        assert probe.calls == 1
        assert probe.error is not None and 'sleep requires positive quiet time' in probe.error
        assert probe.clocks_after_append == clocks
        assert EngineConfig.get().physics_time_before_sleep == sleep_time
        assert [obj.id for obj in runtime.get_all_objects()] == objects
        assert runtime.structure_version == structure
        assert runtime.find('RejectedFixedAppend') is None
        assert not runtime.has_pending_py_components()
        assert runtime.find_by_id(moving.id) is moving
        assert moving.get_component('Rigidbody') is body
        assert (manager.completed_fixed_step_index, manager.published_fixed_step_index) == (
            clocks[0] + 1, clocks[1] + 1,
        )
        assert body.position.x == pytest.approx(position + 2 * delta, abs=1e-5)
        assert body.position.y == pytest.approx(10.0, abs=1e-5)
        assert body.velocity.x == pytest.approx(2.0, abs=1e-5)
        resident_hit = Physics.raycast(Vector3(position + 2 * delta, 13, 0), Vector3(0, -1, 0), 5)
        assert resident_hit is not None and resident_hit.body_id == original.body_id
        assert Physics.raycast(Vector3(30, 13, 0), Vector3(0, -1, 0), 5) is None


def test_object_graph_cpu_child_joins_pending_body_at_capacity(scene, monkeypatch, _physics_play):
    monkeypatch.setattr(EngineConfig.get(), 'physics_max_bodies', 1)
    scene._set_authoring_physics_backend(PhysicsBackend.CPU)
    source = scene.create_game_object('InactiveBoxSource')
    source.active = False
    source.add_component('BoxCollider')
    runtime = _physics_play.start()
    with _physics_play.scope():
        document = runtime.find('InactiveBoxSource').serialize_document()
        document['active'] = True
        parent = runtime.create_game_object('PendingBodyParent')
        parent.transform.position = Vector3(4, 10, 0)
        body = parent.add_component('Rigidbody')
        body.use_gravity = False
        body.drag = 0.0
        # No Fixed or physics query has assigned the pending native body yet.
        # The child must join that same prospective owner within the one slot.
        [(child, _ids)] = runtime._instantiate_documents([document], [parent])
        child.transform.local_position = Vector3(2, 0, 0)
        body.velocity = Vector3(1, 0, 0)
        _physics_play.frames(1, 0.02)
        assert parent.get_children() == [child]
        assert body.position.x == pytest.approx(4.02, abs=1e-5)
        assert child.transform.position.x == pytest.approx(6.02, abs=1e-5)
        hit = Physics.raycast(Vector3(6.02, 13, 0), Vector3(0, -1, 0), 5)
        assert hit is not None and hit.body_id != 0xFFFFFFFF
        assert hit.collider.component_id == child.get_component('BoxCollider').component_id


def test_object_graph_cpu_replacement_at_capacity_preserves_controls_and_joint(scene, monkeypatch, _physics_play):
    monkeypatch.setattr(EngineConfig.get(), 'physics_max_bodies', 2)
    scene._set_authoring_physics_backend(PhysicsBackend.CPU)
    support = scene.create_game_object('ReplacementSupport')
    support.transform.position = Vector3(0, 10, 0)
    support.add_component('BoxCollider')
    support.add_component('Rigidbody').is_kinematic = True
    moving = scene.create_game_object('ReplacementMoving')
    moving.transform.position = Vector3(4, 10, 0)
    moving.add_component('BoxCollider')
    body = moving.add_component('Rigidbody')
    body.mass = 2.0
    body.use_gravity = False
    body.drag = 0.0
    slider = moving.add_component('SliderJoint')
    slider.axis = Vector3(1, 0, 0)
    slider.use_limits = False
    slider.connected_body = support.get_component('Rigidbody')

    runtime = _physics_play.start()
    with _physics_play.scope():
        support = runtime.find('ReplacementSupport')
        moving = runtime.find('ReplacementMoving')
        body = moving.get_component('Rigidbody')
        slider = moving.get_component('SliderJoint')
        _physics_play.frames(2, 0.02)

        def hit_above(obj):
            position = obj.transform.position
            hit = Physics.raycast(Vector3(position.x, position.y + 3, position.z), Vector3(0, -1, 0), 5)
            assert hit is not None
            assert hit.collider.component_id == obj.get_component('BoxCollider').component_id
            return hit

        support_id = hit_above(support).body_id
        moving_id = hit_above(moving).body_id
        body_component_id, slider_component_id = body.component_id, slider.component_id
        objects = [obj.id for obj in runtime.get_all_objects()]
        structure = runtime.structure_version
        position = body.position.x
        too_many = moving.serialize_document()
        too_many['children'].append(support.serialize_document())
        body.velocity = Vector3(0.5, 0, 0)
        body.add_force(Vector3(1, 0, 0), ForceMode.Impulse)

        # Replacing one body with two cannot fit. Reject without destroying
        # its real joint or consuming the original binding's pending impulse.
        committed, _ids = moving._commit_document(too_many, False)
        assert committed is False
        assert [obj.id for obj in runtime.get_all_objects()] == objects
        assert runtime.structure_version == structure
        assert moving.get_children() == []
        assert moving.get_component('Rigidbody').component_id == body_component_id
        assert moving.get_component('SliderJoint').component_id == slider_component_id
        assert slider.connected_body.component_id == support.get_component('Rigidbody').component_id
        Physics.sync_transforms()
        assert hit_above(support).body_id == support_id
        assert hit_above(moving).body_id == moving_id
        _physics_play.frames(1, 0.02)
        assert body.velocity.x == pytest.approx(1.0, abs=1e-5)
        assert body.position.x == pytest.approx(position + 0.02, abs=1e-5)

        # Old retirement credits exactly one slot for the replacement. The
        # surviving kinematic body and the joint reference keep their identity.
        candidate = moving.serialize_document()
        candidate['transform']['position'] = [8, 10, 0]
        committed, _ids = moving._commit_document(candidate, False)
        assert committed is True
        replacement = moving.get_component('Rigidbody')
        replacement_slider = moving.get_component('SliderJoint')
        assert replacement.component_id != body_component_id
        assert replacement_slider.connected_body.component_id == support.get_component('Rigidbody').component_id
        assert [obj.id for obj in runtime.get_all_objects()] == objects

        # Authoring after graph commit must reach the prepared allocation via
        # the latest model, followed by the queued pose, velocity and impulse.
        replacement.mass = 4.0
        moving.get_component('BoxCollider').size = Vector3(0.5, 0.5, 0.5)
        replacement.position = Vector3(9, 10, 0)
        replacement.velocity = Vector3(1, 0, 0)
        replacement.add_force(Vector3(4, 4, 0), ForceMode.Impulse)
        _physics_play.frames(1, 0.02)
        assert replacement.velocity.x == pytest.approx(2.0, abs=1e-5)
        assert replacement.position.x == pytest.approx(9.04, abs=1e-5)
        assert replacement.position.y == pytest.approx(10.0, abs=1e-4)
        assert replacement.velocity.y == pytest.approx(0.0, abs=1e-4)
        assert hit_above(moving).distance == pytest.approx(2.75, abs=1e-5)
        assert hit_above(support).body_id == support_id
        _physics_play.frames(1, 0.02)
        assert replacement.velocity.x == pytest.approx(2.0, abs=1e-5)
        assert replacement.position.x == pytest.approx(9.08, abs=1e-5)
        assert replacement.position.y == pytest.approx(10.0, abs=1e-4)
        assert not runtime.has_pending_py_components()


def test_object_graph_batch_cpu_capacity_rejection_preserves_live_world(scene, monkeypatch, _physics_play):
    monkeypatch.setattr(EngineConfig.get(), 'physics_max_bodies', 3)
    scene._set_authoring_physics_backend(PhysicsBackend.CPU)
    support = scene.create_game_object('CapacityStatic')
    support.add_component('BoxCollider')
    moving = scene.create_game_object('CapacityDynamic')
    moving.transform.position = Vector3(4, 0, 0)
    moving.add_component('BoxCollider')
    body = moving.add_component('Rigidbody')
    body.use_gravity = False
    body.drag = 0.0

    runtime = _physics_play.start()
    with _physics_play.scope():
        assert runtime.physics_backend == PhysicsBackend.CPU
        support = runtime.find('CapacityStatic')
        moving = runtime.find('CapacityDynamic')
        body = moving.get_component('Rigidbody')
        body.velocity = Vector3(0.25, 0, 0)
        _physics_play.frames(2, 0.02)

        def hit_above(obj):
            position = obj.transform.position
            hit = Physics.raycast(Vector3(position.x, position.y + 3, position.z), Vector3(0, -1, 0), 5)
            assert hit is not None
            assert hit.collider.component_id == obj.get_component('BoxCollider').component_id
            return hit

        # Both kinds must already own real accepted native shapes. A cold or
        # empty world would miss the partial-publication failure this guards.
        static_before = hit_above(support)
        dynamic_before = hit_above(moving)
        documents = [support.serialize_document(), moving.serialize_document()]
        objects_before = [obj.id for obj in runtime.get_all_objects()]
        structure_before = runtime.structure_version
        position_before = body.position.x

        # There is one native slot available; this complete two-body group
        # cannot fit. Reject before either root or its lifecycle is published.
        with pytest.raises((ValueError, RuntimeError), match='capacity|Capacity'):
            runtime._instantiate_documents(documents, [None, None])

        assert [obj.id for obj in runtime.get_all_objects()] == objects_before
        assert runtime.structure_version == structure_before
        assert runtime.find_by_id(support.id) is support
        assert runtime.find_by_id(moving.id) is moving
        assert not runtime.has_pending_py_components()
        Physics.sync_transforms()
        static_after = hit_above(support)
        dynamic_after = hit_above(moving)
        assert static_after.body_id == static_before.body_id
        assert dynamic_after.body_id == dynamic_before.body_id
        assert static_after.distance == pytest.approx(static_before.distance, abs=1e-6)
        assert body.position.x == pytest.approx(position_before, abs=1e-6)
        assert body.velocity.x == pytest.approx(0.25, abs=1e-6)
        assert [obj.id for obj in runtime.get_all_objects()] == objects_before
        assert runtime.structure_version == structure_before
        _physics_play.frames(1, 0.02)
        assert body.position.x == pytest.approx(position_before + 0.005, abs=1e-5)

        # The rejected group did not consume capacity or strand the FIFO.
        # A single-body group fills the final slot through the same entry.
        [(created, _ids)] = runtime._instantiate_documents([documents[1]], [None])
        assert created.id not in objects_before
        assert [obj.id for obj in runtime.get_all_objects()] == objects_before + [created.id]
        assert runtime.structure_version > structure_before
        admitted_structure = runtime.structure_version
        with pytest.raises((ValueError, RuntimeError), match='capacity|Capacity'):
            runtime._instantiate_documents([documents[0]], [None])
        assert runtime.structure_version == admitted_structure
        assert [obj.id for obj in runtime.get_all_objects()] == objects_before + [created.id]
        created.transform.position = Vector3(10, 0, 0)
        created_body = created.get_component('Rigidbody')
        created_body.velocity = Vector3(1, 0, 0)
        Physics.sync_transforms()
        created_hit = hit_above(created)
        assert created_hit.body_id not in {static_before.body_id, dynamic_before.body_id}
        _physics_play.frames(1, 0.02)
        assert created_body.position.x == pytest.approx(10.02, abs=1e-5)
        assert hit_above(support).body_id == static_before.body_id

        # A collider-only child joins its parent's resident actor. At the
        # three-body limit this must not request a fourth native body slot.
        [(member, _ids)] = runtime._instantiate_documents([documents[0]], [created])
        member.transform.local_position = Vector3(2, 0, 0)
        Physics.sync_transforms()
        assert member in created.get_children()
        assert hit_above(member).body_id == created_hit.body_id
        assert created_body.velocity.x == pytest.approx(1, abs=1e-6)
        _physics_play.frames(1, 0.02)
        assert created_body.position.x == pytest.approx(10.04, abs=1e-5)
        assert hit_above(member).body_id == created_hit.body_id


def test_object_graph_batch_cpu_body_capacity_grows_in_play(scene, monkeypatch, _physics_play):
    monkeypatch.setattr(EngineConfig.get(), 'physics_max_bodies', 0)
    scene._set_authoring_physics_backend(PhysicsBackend.CPU)
    support = scene.create_game_object('Support')
    support.add_component('BoxCollider')
    moving = scene.create_game_object('Moving')
    moving.transform.position = Vector3(4, 0, 0)
    moving.add_component('BoxCollider')
    body = moving.add_component('Rigidbody')
    body.use_gravity = False
    body.drag = 0.0
    runtime = _physics_play.start()

    with _physics_play.scope():
        support = runtime.find('Support')
        moving = runtime.find('Moving')
        body = moving.get_component('Rigidbody')
        body.velocity = Vector3(0.25, 0, 0)
        _physics_play.frames(2, 0.02)

        def hit_above(x):
            hit = Physics.raycast(Vector3(x, 3, 0), Vector3(0, -1, 0), 5)
            assert hit is not None
            return hit.body_id

        document = support.serialize_document()
        original = hit_above(0), hit_above(body.position.x)
        position = body.position.x
        for begin, end in ((0, 127), (127, 259)):
            for index in range(begin, end):
                [(clone, _)] = runtime._instantiate_documents([document], [None])
                clone.transform.position = Vector3(10 + index * 2, 0, 0)
            Physics.sync_transforms()
            assert (hit_above(0), hit_above(body.position.x)) == original
            assert hit_above(10 + (end - 1) * 2) not in original
            assert body.velocity.x == pytest.approx(0.25, abs=1e-6)

        _physics_play.frames(1, 0.02)
        assert body.position.x == pytest.approx(position + 0.005, abs=1e-5)
