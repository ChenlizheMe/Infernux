"""Skybox dependencies use the authored Scene schema through publication."""

from time import monotonic

import pytest
from PIL import Image

from infernux.core.assets import AssetManager
from infernux.lib import (
    CameraClearFlags, ConsolePanel, InxMaterial, LightType, PrimitiveType, SceneManager, Vector2, Vector3,
    _Infernux as native,
)
from tests.gpu.skybox_dependency_case import create_skybox_asset, publish_skybox, observe_skybox


@pytest.fixture
def skybox_asset(engine, tmp_path, monkeypatch, request):
    database = engine.get_asset_database()
    monkeypatch.setattr(AssetManager, "_engine", engine)
    monkeypatch.setattr(AssetManager, "_asset_database", database)
    source, guid = create_skybox_asset(tmp_path, database, getattr(request, 'param', 'procedural'))
    try:
        yield source, guid, database
    finally:
        source.unlink()
        assert database.delete_asset(str(source))
        texture = source.with_suffix('.png')
        if texture.exists():
            texture.unlink()
            assert database.delete_asset(str(texture))


def test_skybox_rejects_existing_asset_of_wrong_type(engine, scene, tmp_path):
    source = tmp_path / "WrongSkybox.png"
    Image.new("RGB", (2, 2), (25, 50, 75)).save(source)
    database = engine.get_asset_database()
    assert database.import_asset(str(source))
    guid = database.get_guid_from_path(str(source))
    try:
        scene.set_environment({"skybox_material_guid": guid})
        with pytest.raises(ValueError, match=r"Scene.environment.skyboxMaterialGuid expects Material.*Texture"):
            native._collect_scene_resource_dependencies(scene.serialize_document())
    finally:
        source.unlink()
        assert database.delete_asset(str(source))


@pytest.mark.parametrize("snapshot", [False, True], ids=["document", "play-snapshot"])
def test_skybox_is_preloaded_before_scene_commit(engine, scene, skybox_asset, snapshot):
    _, guid, database = skybox_asset
    publish_skybox(scene, guid, database, engine, snapshot)


def _run_skybox_frames(engine, after_draw, failures):
    engine.set_post_draw_callback(after_draw)
    try:
        engine.run()
    finally:
        engine.set_post_draw_callback(None)
    if failures:
        raise failures[0]
    # Resume the shared host while this test still owns the pipeline. Otherwise
    # the next test's host fixture performs its resume tick without a pipeline.
    if engine.exit_requested:
        engine.tick(0.0)


@pytest.mark.parametrize(
    "pipeline_name,snapshot,skybox_asset",
    [("DefaultForwardPipeline", False, "procedural"), ("DefaultDeferredPipeline", True, "procedural"),
     ("DefaultForwardPipeline", False, "panoramic"), ("DefaultDeferredPipeline", True, "panoramic")],
    indirect=["skybox_asset"],
)
def test_published_skybox_draws_authored_material(engine, scene, skybox_asset, snapshot, pipeline_name):
    _check_published_skybox(engine, scene, skybox_asset, snapshot, pipeline_name)


def test_deferred_skybox_before_first_camera_write(engine, scene, skybox_asset):
    _check_published_skybox(engine, scene, skybox_asset, True, "DefaultDeferredPipeline", delay_capture=True)


def _check_published_skybox(engine, scene, skybox_asset, snapshot, pipeline_name, *, delay_capture=False):
    import infernux.renderstack as pipelines

    _, guid, database = skybox_asset
    manager, console = SceneManager.instance(), ConsolePanel()
    previous = [
        (obj, obj.active_self)
        for index in range(manager.scene_count)
        for obj in manager.get_scene_at(index).get_root_objects()
    ]
    previous_rendering = engine.is_play_mode_rendering()
    previous_camera_enabled = engine.is_game_camera_enabled()
    pipeline = getattr(pipelines, pipeline_name)()
    if hasattr(pipeline, "temporal_aa"):
        # Repeated frames must match exactly; a jittered camera never does.
        pipeline.temporal_aa = False
    results, failures = [], []
    try:
        for obj, _ in previous:
            obj.active = False
        camera_owner = scene.create_game_object("Skybox Witness")
        camera_owner.transform.position = Vector3(0, 0, -5)
        camera_owner.add_component("Camera")
        publish_skybox(scene, guid, database, engine, snapshot)
        scene.main_camera = scene.find("Skybox Witness").get_component("Camera")
        camera = scene.main_camera
        check_deferred_occlusion = pipeline_name == "DefaultDeferredPipeline"
        if check_deferred_occlusion:
            foreground = scene.create_primitive(PrimitiveType.Cube, "Skybox foreground witness")
            material = InxMaterial.create_default_unlit()
            material.set_color("base_color", 0.01, 0.9, 0.03, 1.0)
            foreground.get_component("MeshRenderer").set_material(0, material)
            source = scene.create_primitive(PrimitiveType.Cube, "Transparent texture source")
            source.layer = 7
            source.transform.local_scale = Vector3(4, 4, 1)
            material = InxMaterial.create_default_unlit()
            material.set_color("base_color", .01, .03, .95, 1)
            source.get_component("MeshRenderer").set_material(0, material)
            camera.culling_mask &= ~(1 << 7)
            capture_owner = scene.create_game_object("Transparent texture camera")
            capture_owner.transform.position = Vector3(0, 0, -5)
            capture = capture_owner.add_component("Camera")
            capture.clear_flags = CameraClearFlags.SolidColor
            capture.culling_mask = 1 << 7
            capture.depth = camera.depth - 1
            capture.render_to_texture = True
            if delay_capture:
                capture.render_on_demand = True
            capture.memory_output_size = Vector2(40, 32)
            target = engine._camera_output_texture(capture._require_cpp_component())
            monitor = scene.create_primitive(PrimitiveType.Cube, "Transparent texture witness")
            monitor.transform.position = Vector3(1.5, 0, 0)
            monitor.transform.local_scale = Vector3(.6, .6, .6)
            material = InxMaterial.create_default_unlit()
            state = material.get_render_state()
            state.depth_write_enable = False
            state.render_queue = 3000
            material.set_render_state(state)
            material._set_render_texture("albedo_map", target)
            monitor.get_component("MeshRenderer").set_material(0, material)
        engine.resize_game_render_target(160, 120)
        engine.set_game_camera_enabled(True)
        engine.set_render_pipeline(pipeline)
        engine.set_play_mode_rendering(True)
        world = manager._authoring_runtime_world_id
        ticket = None
        changed = engine._game_screen_status(world)["accepted_sequence"]
        # The software Vulkan driver may compile the graph on its first draw.
        # Keep the very first completed screen as the skybox witness.
        deadline = monotonic() + 120.0
        images = []
        awaiting_capture = False
        unwritten = None

        def after_draw():
            nonlocal ticket, changed, awaiting_capture, unwritten
            try:
                engine.request_full_speed_frame()
                screen = engine._game_screen_status(world)
                assert monotonic() < deadline, (screen, awaiting_capture, len(images))
                if awaiting_capture:
                    producer = engine.get_camera_render_graph(capture.component_id)
                    if producer is not None and producer.execution_count > 0:
                        # A completed screen can still predate the offscreen draw.
                        # Require a new screen after the first accepted camera write.
                        changed = screen["accepted_sequence"]
                        awaiting_capture = False
                    return
                execution = screen["completed_sequence"]
                # The first completed screen must include its authored sky.
                # Waiting several frames hid late sky-only pipeline requests.
                if ticket is None and engine.game_presentation_ready and execution > changed:
                    ticket = engine.request_render_target_readback(True)
                elif ticket is not None and ticket.done:
                    assert not ticket.error, ticket.error
                    pixels = ticket.result_numpy().copy()
                    phase = len(images)
                    first_deferred_screen = check_deferred_occlusion and not results
                    if check_deferred_occlusion:
                        # Sample both the sky and the opaque center of the same completed frame.
                        center = pixels[57:63, 77:83, :3]
                        assert (center[..., 1] > center[..., 0] + .25).all()
                        assert (center[..., 1] > center[..., 2] + .25).all()
                        frame = engine.renderer_frame_snapshot
                        names = frame["game_render_graph_pass_names"]
                        graph = frame["game_render_graph_debug"].split("Underlying RenderGraph:", 1)[1]
                        transparent = graph.split(" TransparentPass (RETAINED:", 1)[1].split("Writes:", 1)[0]
                        assert "__DrawTexture/" in transparent
                        assert "GBuffer" in graph
                        assert " DeferredLightingPass (RETAINED:" not in graph
                        assert " SkyboxPass (RETAINED:" not in graph
                        if phase == 3:
                            assert "SkyboxPass" not in names
                            assert names.index("DeferredLightingPass") < names.index("TransparentPass")
                            assert (pixels[:24] != images[0][:24]).any()
                        else:
                            results.append(observe_skybox(pixels[:24]))
                            assert (names.index("DeferredLightingPass") < names.index("SkyboxPass")
                                    < names.index("TransparentPass"))
                        middle = pixels[40:80, :, :3]
                        if first_deferred_screen:
                            # Ordinary material reads sample the resident image, initially
                            # black. The sky and foreground above must already be correct.
                            if delay_capture:
                                unwritten = middle.max(axis=-1) < .02
                                assert unwritten.sum() >= 12
                                capture.render_on_demand = False
                        else:
                            blue = ((middle[..., 2] > middle[..., 0] + .25) &
                                    (middle[..., 2] > middle[..., 1] + .25))
                            assert blue.sum() >= 12
                            if unwritten is not None:
                                assert (blue & unwritten).sum() >= 12
                    else:
                        results.append(observe_skybox(pixels))
                    issues = [
                        item
                        for item in console._get_visible_log_snapshot(1000)
                        if item["level"] in ("ERROR", "FATAL", "WARN", "WARNING")
                    ]
                    assert not issues, issues
                    if first_deferred_screen:
                        ticket = None
                        awaiting_capture = True
                        return
                    images.append(pixels)
                    if len(images) == 1:
                        camera.dithering = True
                    elif len(images) == 2:
                        import numpy as np
                        difference = pixels[..., :3] - images[0][..., :3]
                        assert np.any(np.abs(difference) > .001)
                        assert np.abs(difference).max() < .006
                        assert np.abs(difference.mean(axis=(0, 1))).max() < .001
                        camera.dithering = False
                    elif len(images) in (3, 5):
                        import numpy as np
                        np.testing.assert_array_equal(pixels, images[0])
                        if check_deferred_occlusion and len(images) == 3:
                            camera.clear_flags = CameraClearFlags.SolidColor
                        else:
                            engine.exit()
                    else:
                        camera.clear_flags = CameraClearFlags.Skybox
                    ticket, changed = None, screen["accepted_sequence"]
            except BaseException as error:
                failures.append(error)
                engine.exit()

        _run_skybox_frames(engine, after_draw, failures)
        assert len(results) == (5 if check_deferred_occlusion else 3)
    finally:
        engine.set_game_camera_enabled(previous_camera_enabled)
        engine.set_render_pipeline(None)
        engine.set_play_mode_rendering(previous_rendering)
        pipeline.dispose()
        for obj, active in previous:
            obj.active = active


@pytest.mark.parametrize("skybox_asset", ["panoramic"], indirect=True)
def test_panoramic_skybox_lights_a_diffuse_receiver(engine, scene, skybox_asset):
    from infernux.renderstack import DefaultDeferredPipeline

    _, guid, database = skybox_asset
    manager = SceneManager.instance()
    previous = [
        (obj, obj.active_self)
        for index in range(manager.scene_count)
        for obj in manager.get_scene_at(index).get_root_objects()
    ]
    previous_rendering = engine.is_play_mode_rendering()
    previous_camera_enabled = engine.is_game_camera_enabled()
    pipeline = DefaultDeferredPipeline()
    pipeline.global_illumination = True
    errors = []
    ticket = None
    samples = []
    before_strength_edit = None
    try:
        for obj, _ in previous:
            obj.active = False
        owner = scene.create_game_object("Environment witness camera")
        owner.transform.position = Vector3(0, 1.8, -3.1)
        owner.transform.euler_angles = Vector3(13, 0, 0)
        scene.main_camera = owner.add_component("Camera")
        floor = scene.create_primitive(PrimitiveType.Cube, "Environment receiver")
        floor.transform.position = Vector3(0, -.1, 0)
        floor.transform.local_scale = Vector3(8, .2, 9)
        sun = scene.create_game_object("Sky color clock").add_component("Light")
        sun.light_type = LightType.Directional
        sun.sun = True
        sun.intensity = 0.0
        sun.time_of_day = 12.0
        scene.set_environment({"ambient_source": 0, "ambient_intensity": 1.0})
        publish_skybox(scene, guid, database, engine, snapshot=True)
        sun = scene.find("Sky color clock").get_component("Light")
        scene.main_camera = scene.find("Environment witness camera").get_component("Camera")
        engine.resize_game_render_target(320, 180)
        engine.set_game_camera_enabled(True)
        engine.set_render_pipeline(pipeline)
        engine.set_play_mode_rendering(True)
        world = manager._authoring_runtime_world_id
        initial = engine._game_screen_status(world)
        first = initial["accepted_sequence"]
        # The three convergence windows need very different numbers of samples.
        # Share the total budget, but fail a stalled producer or readback early.
        started = monotonic()
        deadline = started + 3 * 180.0
        last_progress = started
        completed = initial["completed_sequence"]

        def after_draw():
            nonlocal ticket, first, before_strength_edit, last_progress, completed
            try:
                engine.request_full_speed_frame()
                screen = engine._game_screen_status(world)
                phase = len(samples)
                target = first + (32, 8, 64)[phase]
                now = monotonic()
                if ticket is None and screen["completed_sequence"] > completed:
                    completed = screen["completed_sequence"]
                    last_progress = now
                assert now < deadline and now - last_progress < 180.0, (
                    phase, target, completed, ticket, now - started, now - last_progress, screen,
                )
                settled = completed >= target
                if ticket is None and engine.game_presentation_ready and settled:
                    frame = engine.renderer_frame_snapshot
                    assert "Ray Diffuse Irradiance" in frame["game_render_graph_pass_names"]
                    if phase == 1:
                        sample_index = frame["game_temporal_sample_index"]
                        assert sample_index > before_strength_edit, (before_strength_edit, sample_index)
                    ticket = engine.request_render_target_readback(True)
                elif ticket is not None and ticket.done:
                    assert not ticket.error, ticket.error
                    pixels = ticket.result_numpy().astype("float32")
                    sky = pixels[5:25, 110:210, :3].mean(axis=(0, 1))
                    lit = pixels[125:155, 110:210, :3].mean(axis=(0, 1))
                    samples.append((sky, lit))
                    if phase == 0:
                        before_strength_edit = engine.renderer_frame_snapshot["game_temporal_sample_index"]
                        scene.set_environment({"ambient_intensity": 0.95})
                    elif phase == 1:
                        sun.time_of_day = 20.0
                    else:
                        engine.exit()
                        return
                    ticket = None
                    first = screen["accepted_sequence"]
                    last_progress = now
            except BaseException as error:
                errors.append(error)
                engine.exit()

        _run_skybox_frames(engine, after_draw, errors)
        assert len(samples) == 3
        noon_sky, noon_lit = samples[0]
        edited_sky, _ = samples[1]
        night_sky, night_lit = samples[2]
        assert abs(edited_sky - noon_sky).max() < 0.01, (noon_sky, edited_sky)
        assert noon_sky[0] > max(noon_sky[1:]) + .15 and noon_lit[0] > max(noon_lit[1:]) + .15, samples
        assert night_sky[2] > night_sky[0] + .05 and night_lit[2] > night_lit[0] + .05, samples
    finally:
        engine.set_game_camera_enabled(previous_camera_enabled)
        engine.set_render_pipeline(None)
        engine.set_play_mode_rendering(previous_rendering)
        pipeline.dispose()
        for obj, active in previous:
            obj.active = active
