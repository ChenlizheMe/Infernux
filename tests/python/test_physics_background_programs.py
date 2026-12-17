"""Document preloading selects reusable initialization without a second World."""
from infernux.lib import EngineConfig, PhysicsBackend


def prepare(scene):
    count, handle = scene._capture_play_mode_snapshot()._prepare_physics_core_programs()
    if handle is not None:
        handle.cancel()
    return count


def test_document_preparation_selects_only_provable_rigid_initialization(engine, scene):
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    assert prepare(scene) == 0

    obj = scene.create_game_object("Preload rigid recipe")
    obj.add_component("BoxCollider")
    baseline = 4 + (3 if EngineConfig.get().physics_collision_steps > 1 else 0)
    assert prepare(scene) == baseline

    body = obj.add_component("Rigidbody")
    host = engine._acquire_compute_host()
    try:
        fused = host.device_capabilities["max_storage_buffers_per_stage"] >= 20
    finally:
        host._release_lease()
    original = scene.serialize_asset()
    for _ in range(2):
        # Repeated/cancelled preparation shares kernels, never consumes the authored state.
        assert prepare(scene) == baseline + fused
        assert scene.serialize_asset() == original

    body.is_kinematic = True
    assert prepare(scene) == baseline


def test_document_preparation_leaves_articulation_recipe_to_actual_model(engine, scene):
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    obj = scene.create_game_object("Independent body")
    obj.add_component("Rigidbody")
    obj.add_component("BoxCollider")
    scene.create_game_object("Articulated root").add_component("ArticulationBody")
    baseline = 4 + (3 if EngineConfig.get().physics_collision_steps > 1 else 0)
    assert prepare(scene) == baseline


def test_document_preparation_includes_triangle_mesh_programs(engine, scene):
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    body = scene.create_game_object("Body")
    body.add_component("Rigidbody")
    body.add_component("BoxCollider")
    baseline = prepare(scene)

    mesh = scene.create_game_object("Floor").add_component("MeshCollider")
    assert prepare(scene) == baseline + 2
    mesh.convex = True
    assert prepare(scene) == baseline


def test_cpu_document_does_not_prepare_device_physics(engine, scene):
    scene._set_authoring_physics_backend(PhysicsBackend.CPU)
    obj = scene.create_game_object("CPU scene")
    obj.add_component("BoxCollider")
    obj.add_component("Rigidbody")
    assert prepare(scene) == 0
