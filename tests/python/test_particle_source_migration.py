"""Live Python -> native particle bindings survive Scene residency changes."""

from contextlib import ExitStack


import pytest

from infernux.components import ParticleSystem
from infernux.components.ref_wrappers import ComponentRef
from infernux.core.asset_ref import ParticleGraphRef
from infernux.core.assets import AssetManager
from infernux.graph import AssetReference, GraphDocument, GraphLinkRecord, GraphNodeRecord, PortKind, TypeRef, ValueType
from infernux.lib import SceneManager, Vector3
from infernux.particle import EmitterSettings, ParticleBurst, ParticleEmitterAsset, ParticleGraphAsset, ParticleParameter
from infernux.runtime_services import install_runtime_service, remove_runtime_service
from tests.python.test_play_enter_recovery import authoring_project
from tests.python.particle_gpu_fixture import (
    playing_particle_world, particle_callback, run_particle_frames, wait_for_particle_residency,
)
from infernux.renderstack import RenderStackPipeline
from test_model_animation_clips import model


@pytest.mark.parametrize("move", ["root", "reparent"])
def test_live_skin_binding_follows_scene_moves_without_republishing(model, scene, engine, monkeypatch, move, authoring_project):
    database, source, model_guid = model
    manager = SceneManager.instance()
    source_scene = manager.create_scene("Particle skin source")
    destination = manager.create_scene("Particle skin destination")
    manager.set_active_scene(scene)
    source_object = source_scene.create_game_object("Skin")
    skin = source_object.add_component("SkinnedMeshRenderer")
    skin.set_source_model_guid(model_guid)
    nodes = (
        GraphNodeRecord("root.update", "particle.root.update"),
        GraphNodeRecord("parameter", "particle.parameter", properties={"parameter": "surface"}),
        GraphNodeRecord("sample", "particle.mesh.sample"),
        GraphNodeRecord("coordinate", "common.constant.vec3", properties={"value": [0.1, 0.2, 0.3]}),
        GraphNodeRecord("position", "particle.attribute.position"),
    )
    update = GraphDocument("particle.update", nodes, (
        GraphLinkRecord("exec", "root.update", "out", "position", "in", PortKind.EXEC),
        GraphLinkRecord("mesh", "parameter", "value", "sample", "mesh", PortKind.VALUE),
        GraphLinkRecord("coordinate", "coordinate", "value", "sample", "sample", PortKind.VALUE),
        GraphLinkRecord("position", "sample", "position", "position", "value", PortKind.VALUE),
    ))
    path = source.with_name("LiveSkin.particlegraph")
    ParticleGraphAsset(
        parameters=(ParticleParameter("surface", "Surface", TypeRef(ValueType.MESH),
                                      AssetReference(guid=model_guid).to_dict()),),
        emitters=(ParticleEmitterAsset(
            stable_id="skin-emitter", update=update,
            # Isolate the sampled surface displacement from integration between GPU observations.
            init=GraphDocument("particle.init", (
                GraphNodeRecord("root.init", "particle.root.init"),
                GraphNodeRecord("velocity", "particle.attribute.velocity", properties={"value": [0., 0., 0.]}),
            ), (GraphLinkRecord("init", "root.init", "out", "velocity", "in", PortKind.EXEC),)),
            settings=EmitterSettings(capacity=8, spawn_rate=0., bursts=(ParticleBurst(0., 1),)),
        ),),
    ).save(str(path))
    imported = AssetManager.import_asset(str(path), database=database)
    assert imported.succeeded, imported.error
    owner = scene.create_game_object("Particles")
    scene.create_game_object("Camera").add_component("Camera")
    component = owner.add_py_component(ParticleSystem())
    component.play_on_awake = False
    component.graph = ParticleGraphRef(guid=imported.guid)
    from tests.gpu.renderer_fixture import GameFrames
    completed = GameFrames(engine)
    playback = ExitStack()
    install_runtime_service("gpu-particles", engine)
    results, errors = [], []
    frames = 0
    request = None
    capture_after = 3
    pipeline = RenderStackPipeline()
    try:
        engine.resize_game_render_target(64, 64)
        engine.set_game_camera_enabled(True)
        scene = playback.enter_context(playing_particle_world(authoring_project, 64, 64, pipeline))
        # Let the first skin upload and view publication complete before the
        # single burst. Subsequent scene moves must preserve its identity.
        run_particle_frames(authoring_project, completed.advance)
        component = scene.find("Particles").get_component(ParticleSystem)
        wait_for_particle_residency(authoring_project, component)
        source_object = manager.get_scene("Particle skin source").find("Skin")
        destination = manager.get_scene("Particle skin destination")
        component.set_parameter("surface", ComponentRef(source_object.get_component("SkinnedMeshRenderer")))
        assert component.play(), component.last_compile_error or component.runtime_diagnostics()
        controller = component._gpu_controllers[0]
        emitter_id = component._gpu_emitter_ids[0]
        revision = engine._gpu_particle_artifact_revision(emitter_id)

        def reject_republication(*_args, **_kwargs):
            raise AssertionError("A source Scene move must not rebuild or reset its particle graph")

        monkeypatch.setattr(component, "_publish_gpu_particle_graph", reject_republication)

        @particle_callback(authoring_project)
        def after_draw():
            nonlocal frames, request, capture_after
            try:
                if not completed.advance():
                    return
                frames += 1
                assert frames <= 240, ("GPU diagnostics did not complete", results, request)
                if request is not None:
                    result = component.poll_gpu_diagnostics(request)
                    assert result["status"] in {"pending", "completed"}, result
                    if result["status"] == "completed":
                        emitter = result["emitters"][0]
                        # A cold skinned emitter may still be preparing its first dispatch.
                        # Once the burst is observed, every scene move must preserve it.
                        if not results and emitter["alive_count"] == 0:
                            request = None
                            return
                        assert emitter["alive_count"] == 1, emitter
                        sample = emitter["state_samples"][0]
                        assert sample["attributes"]["builtin.position"]
                        results.append(sample)
                        request = None
                        capture_after = frames + 3
                        if len(results) == 1:
                            if move == "root":
                                manager.move_game_object_to_scene(source_object, destination)
                            else:
                                source_object.set_parent(destination.create_game_object("Skin parent"), True)
                            assert source_object.scene is destination
                            source_object.transform.position = Vector3(100., 0., 0.)
                        elif len(results) == 2:
                            manager.dont_destroy_on_load(source_object)
                            manager.prepare_active_scene_replacement()
                            assert source_object.scene is manager.get_runtime_persistent_scene()
                            source_object.transform.position = Vector3(200., 0., 0.)
                        else:
                            return
                if request is None and frames >= capture_after:
                    request = component.request_gpu_diagnostics(1, 1)
                assert component._gpu_controllers[0] is controller
                assert engine._gpu_particle_artifact_revision(emitter_id) == revision
                assert manager.get_active_scene() is scene
            except BaseException as error:
                errors.append(error)

        engine.set_post_draw_callback(after_draw)
        run_particle_frames(authoring_project, lambda: errors or len(results) == 3, frame_index=lambda: frames)
        assert not errors, repr(errors)
        assert len(results) == 3
        baseline = results[0]["attributes"]["builtin.position"]
        for sample, displacement in zip(results, (0., 100., 200.)):
            assert sample["slot_index"] == results[0]["slot_index"]
            assert sample["spawn_generation"] == results[0]["spawn_generation"]
            assert sample["attributes"]["builtin.position"] == pytest.approx(
                (baseline[0] + displacement, baseline[1], baseline[2]), abs=1e-3,
            )
    finally:
        engine.set_post_draw_callback(None)
        component._remove_native_batch()
        playback.close()
        assert remove_runtime_service("gpu-particles", engine)
