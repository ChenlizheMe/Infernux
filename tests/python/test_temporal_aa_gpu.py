"""GPU coverage for subpixel gaps and TAA history rejection."""

from time import monotonic

import numpy as np
import pytest

from infernux.lib import (
    CameraClearFlags, CameraProjection, InxMaterial, LightShadows, RenderPipelineCallback, SceneManager, Vector3, vec4f,
)
from infernux.renderstack import DefaultDeferredPipeline, DefaultForwardPipeline, DefaultForwardPlusPipeline, RenderStack
from infernux.renderstack.forward_parameters import AntiAliasing, MSAASamples
from tests.gpu.additive_shadow_case import AdditiveShadowCase


class _StackHost(RenderPipelineCallback):
    def __init__(self, pipeline):
        super().__init__()
        self.stack = RenderStack()
        self.stack._pipeline = pipeline
        pipeline._render_stack = self.stack

    def render(self, context, camera):
        self.stack.render(context, camera)


def _configure_forward_anti_aliasing(pipeline, samples):
    # Forward pipelines select one anti-aliasing mode: built-in TAA single-sampled, or MSAA.
    pipeline.anti_aliasing = AntiAliasing.TAA if samples == 1 else AntiAliasing.MSAA
    pipeline.msaa_samples = MSAASamples(samples)


def _warm_completed_frames(engine, world, tick, count, camera_id):
    # The first two frames can be in flight during cold software Vulkan
    # compilation. Include that work in the bounded convergence window.
    deadline = monotonic() + 120
    graph = engine.get_camera_render_graph(camera_id)
    while graph is None:
        assert monotonic() < deadline, engine._game_screen_status(world)
        tick()
        graph = engine.get_camera_render_graph(camera_id)
    # Output sequence numbers identify publications, including a previous
    # camera's retained output. Warm this camera's actual graph executions.
    target = graph.execution_count + count
    while graph.execution_count < target:
        assert monotonic() < deadline, (graph.execution_count, target, engine._game_screen_status(world))
        tick()
    sequence = engine._game_screen_status(world)["accepted_sequence"]
    while engine._game_screen_status(world)["completed_sequence"] < sequence:
        assert monotonic() < deadline, engine._game_screen_status(world)
        tick()


def _read_new_game_frame(engine, world, tick):
    # A host tick can prepare shaders or poll an occupied GPU slot without
    # accepting a view. Drain every previously accepted view before sampling.
    previous = engine._game_screen_status(world)["accepted_sequence"]
    deadline = monotonic() + 30
    while engine._game_screen_status(world)["completed_sequence"] <= previous:
        assert monotonic() < deadline, engine._game_screen_status(world)
        tick()
    return _finish_readback(engine, world, tick, engine.request_render_target_readback(True), deadline)


def _finish_readback(engine, world, tick, ticket, deadline):
    while not ticket.done:
        assert monotonic() < deadline, engine._game_screen_status(world)
        tick()
    assert not ticket.error, ticket.error
    return ticket.result_numpy().copy()


@pytest.mark.parametrize("pipeline_type,samples", [
    (DefaultForwardPipeline, 1),
    (DefaultForwardPlusPipeline, 1),
    (DefaultDeferredPipeline, 1),
    (DefaultForwardPipeline, 4),
    (DefaultForwardPlusPipeline, 4),
])
def test_taa_retains_a_thin_gap_until_it_is_occluded(engine, scene, pipeline_type, samples):
    width, height = 96, 64
    pitch = 4.0 / height
    gap_center = 0.5 * pitch
    manager = SceneManager.instance()
    world = manager._authoring_runtime_world_id
    other_roots = [(obj, obj.active_self)
                   for i in range(manager.scene_count)
                   for obj in manager.get_scene_at(i).get_root_objects()]
    for obj, _ in other_roots:
        obj.active = False

    camera_object = scene.create_game_object("TAA Camera")
    camera_object.transform.position = Vector3(0, 0, -30)
    camera = camera_object.add_component("Camera")
    camera.projection_mode = CameraProjection.Orthographic
    camera.orthographic_size = 2.0
    camera.clear_flags = CameraClearFlags.SolidColor
    camera.background_color = vec4f(0, 0, 0, 1)
    scene.main_camera = camera

    material = InxMaterial.create_default_unlit()
    material.set_color("base_color", 0.7, 0.7, 0.7, 1.0)

    def panel(name, x, z, half_width):
        obj = scene.create_game_object(name)
        obj.transform.position = Vector3(x, 0, z)
        obj.transform.local_scale = Vector3(half_width, 1, 1)
        renderer = obj.add_component("MeshRenderer")
        renderer.set_inline_mesh_data(
            np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=np.float32),
            np.array([[0, 0, -1]] * 4, dtype=np.float32),
            np.zeros((4, 2), dtype=np.float32), np.array([0, 2, 1, 0, 3, 2], dtype=np.uint32), name,
        )
        renderer.set_material(0, material)
        return obj

    panel("Left", gap_center - (1.5 + 0.25 * pitch), 0, 1.5)
    panel("Right", gap_center + (1.5 + 0.25 * pitch), 0, 1.5)
    cover = panel("Near cover", 1.75, -5, 0.75)

    pipeline = pipeline_type()
    if pipeline_type is not DefaultDeferredPipeline:
        _configure_forward_anti_aliasing(pipeline, samples)
    else:
        pipeline.temporal_aa = True
    host = _StackHost(pipeline)
    engine.resize_game_render_target(width, height)
    engine.set_game_camera_enabled(True)
    engine.set_render_pipeline(host)

    def tick():
        engine.request_full_speed_frame()
        engine.tick(1 / 60)

    def contrast(image):
        row = image[height // 2, width // 2 - 6:width // 2 + 7, 0].astype(np.float32)
        luminance = ((row + 0.055) / 1.055) ** 2.4
        assert luminance[0] > 0.1
        return float(1.0 - luminance.min() / luminance[0])

    try:
        _warm_completed_frames(engine, world, tick, 112, camera.component_id)
        static = np.array([contrast(_read_new_game_frame(engine, world, tick)) for _ in range(16)])
        assert 0.32 < static.mean() < 0.65, static
        assert static.std() < 0.06, static

        cover.transform.position = Vector3(gap_center, 0, -5)
        assert contrast(_read_new_game_frame(engine, world, tick)) < 0.025

        cover.transform.position = Vector3(1.75, 0, -5)
        # Advance by 1/8 pixel per accepted view. A host tick can submit no
        # view, and ticking to finish each readback repeats a stationary pose.
        tickets = []
        deadline = monotonic() + 30
        sequence = engine._game_screen_status(world)["accepted_sequence"]
        for frame in range(24):
            camera_object.transform.position = Vector3(pitch * 0.125 * (frame - 12), 0, -30)
            while engine._game_screen_status(world)["accepted_sequence"] == sequence:
                assert monotonic() < deadline, engine._game_screen_status(world)
                tick()
            sequence = engine._game_screen_status(world)["accepted_sequence"]
            if frame >= 8:
                tickets.append(engine.request_render_target_readback(True))
                status = engine._game_screen_status(world)
                assert status["completed_sequence"] == sequence, status
        moving = [contrast(_finish_readback(engine, world, tick, ticket, deadline)) for ticket in tickets]
        # The peak contrast falls between pixel centers as the camera moves.
        assert np.mean(moving) > 0.20, moving
    finally:
        engine.set_render_pipeline(None)
        engine.set_game_camera_enabled(False)
        for obj, active in other_roots:
            obj.active = active


def test_taa_reprojects_clear_depth_sky_during_camera_pitch(engine, scene, record_property):
    width, height = 128, 96
    manager = SceneManager.instance()
    world = manager._authoring_runtime_world_id
    other_roots = [(obj, obj.active_self)
                   for i in range(manager.scene_count)
                   for obj in manager.get_scene_at(i).get_root_objects()]
    for obj, _ in other_roots:
        obj.active = False

    eye = scene.create_game_object("Sky motion camera")
    camera = eye.add_component("Camera")
    camera.clear_flags = CameraClearFlags.Skybox
    scene.main_camera = camera
    engine.resize_game_render_target(width, height)
    engine.set_game_camera_enabled(True)
    pipeline = DefaultDeferredPipeline()
    pipeline.temporal_aa = True
    engine.set_render_pipeline(_StackHost(pipeline))

    def tick():
        engine.request_full_speed_frame()
        engine.tick(1 / 60)

    def readback():
        image = _read_new_game_frame(engine, world, tick)
        return image[20:76, 40:88, :3]

    try:
        eye.transform.euler_angles = Vector3(-20, 0, 0)
        _warm_completed_frames(engine, world, tick, 96, camera.component_id)
        for pitch in range(-18, 9, 2):
            eye.transform.euler_angles = Vector3(pitch, 0, 0)
            _warm_completed_frames(engine, world, tick, 1, camera.component_id)
        moving = readback()
        _warm_completed_frames(engine, world, tick, 100, camera.component_id)
        settled = readback()
        assert float(np.ptp(settled[..., 2])) > 0.08, "The built-in sky gradient must render"
        error = float(np.abs(moving - settled).mean())
        record_property("sky_motion_absolute_error", error)
        assert error < 0.004
    finally:
        engine.set_render_pipeline(None)
        engine.set_game_camera_enabled(False)
        for obj, active in other_roots:
            obj.active = active


def test_taa_stabilizes_a_stationary_soft_shadow(engine, scene, record_property):
    case = AdditiveShadowCase(scene, "deferred")
    case.pipeline.temporal_aa = True
    case.light.shadow_softness = 6.0
    case.light.shadows = LightShadows.Soft
    world = SceneManager.instance()._authoring_runtime_world_id
    engine.resize_game_render_target(256, 192)
    engine.set_game_camera_enabled(True)
    engine.set_render_pipeline(case.pipeline)

    def tick():
        engine.request_full_speed_frame()
        engine.tick(1 / 60)

    def luminance():
        image = _read_new_game_frame(engine, world, tick)
        return image[30:-30, 25:-25, :3].mean(axis=2).astype(np.float32)

    try:
        _warm_completed_frames(engine, world, tick, 64, case.camera.component_id)
        shadowed = np.array([luminance() for _ in range(32)])
        case.light.shadows = LightShadows.NoShadows
        _warm_completed_frames(engine, world, tick, 64, case.camera.component_id)
        darkening = luminance() - shadowed.mean(axis=0)
        assert float(darkening.max()) > 0.10
        penumbra = (darkening > 0.02) & (darkening < darkening.max() * 0.95)
        assert penumbra.sum() >= 20
        variation = np.ptp(shadowed, axis=0)[penumbra]
        p95 = float(np.percentile(variation, 95))
        record_property("soft_shadow_p95_luminance_range", p95)
        assert p95 < 0.015, p95
    finally:
        engine.set_render_pipeline(None)
        engine.set_game_camera_enabled(False)
        case.close()


@pytest.mark.parametrize("pipeline_type,samples", [
    (DefaultForwardPipeline, 1),
    (DefaultForwardPlusPipeline, 1),
    (DefaultDeferredPipeline, 1),
    (DefaultForwardPipeline, 4),
    (DefaultForwardPlusPipeline, 4),
])
def test_taa_stabilizes_distant_slat_gaps_during_camera_pan(engine, scene, pipeline_type, samples, record_property):
    width, height = 144, 96
    distance, fov = 200.0, 60.0
    pitch = 2.0 * distance * np.tan(np.deg2rad(fov / 2)) / height
    period = 6
    manager = SceneManager.instance()
    world = manager._authoring_runtime_world_id
    other_roots = [(obj, obj.active_self)
                   for i in range(manager.scene_count)
                   for obj in manager.get_scene_at(i).get_root_objects()]
    for obj, _ in other_roots:
        obj.active = False

    eye = scene.create_game_object("TAA Perspective Camera")
    camera = eye.add_component("Camera")
    camera.field_of_view = fov
    camera.clear_flags = CameraClearFlags.SolidColor
    camera.background_color = vec4f(0, 0, 0, 1)
    scene.main_camera = camera

    slats = scene.create_game_object("Distant slats")
    slats.transform.position = Vector3(0, 0, distance)
    positions, indices = [], []
    # Readback polling still permits genuine accepted views. Cover the whole
    # constant-speed pan so a finite panel edge cannot masquerade as lost TAA.
    for x in range(-2040, 2041, period):
        left, right = (x + 0.25) * pitch, (x + period - 0.25) * pitch
        base = len(positions)
        positions.extend([[left, -2040 * pitch, 0], [right, -2040 * pitch, 0],
                          [right, 2040 * pitch, 0], [left, 2040 * pitch, 0]])
        indices.extend(base + i for i in (0, 2, 1, 0, 3, 2))
    shape = slats.add_component("MeshRenderer")
    shape.set_inline_mesh_data(
        np.array(positions, dtype=np.float32), np.tile(np.array([0, 0, -1], dtype=np.float32), (len(positions), 1)),
        np.zeros((len(positions), 2), dtype=np.float32), np.array(indices, dtype=np.uint32), "TAA distant slats",
    )
    material = InxMaterial.create_default_unlit()
    material.set_color("base_color", 0.7, 0.7, 0.7, 1.0)
    shape.set_material(0, material)

    engine.resize_game_render_target(width, height)
    engine.set_game_camera_enabled(True)
    pipeline = pipeline_type()
    if pipeline_type is not DefaultDeferredPipeline:
        _configure_forward_anti_aliasing(pipeline, samples)
    else:
        pipeline.temporal_aa = True
    engine.set_render_pipeline(_StackHost(pipeline))
    position_pixels = 0
    moved_after_sequence = -1

    def tick(speed):
        nonlocal position_pixels, moved_after_sequence
        sequence = engine._game_screen_status(world)["accepted_sequence"]
        if sequence != moved_after_sequence:
            # Motion is measured per accepted view, not per host poll while
            # pipeline preparation/readback waits for the device.
            position_pixels += speed
            eye.transform.position = Vector3(position_pixels * pitch, position_pixels * pitch * 0.5, 0)
            moved_after_sequence = sequence
        engine.request_full_speed_frame()
        engine.tick(1 / 60)

    def capture(speed):
        image = _read_new_game_frame(engine, world, lambda: tick(speed))
        row = image[height // 2, 36:108, 0].astype(np.float32)
        luminance = ((row + 0.055) / 1.055) ** 2.4
        # A shift by any whole pixel changes only the phase. The first
        # spatial harmonic measures retained contrast through the pan.
        return float(np.abs(np.fft.rfft(luminance)[len(row) // period]) / luminance.sum())

    try:
        _warm_completed_frames(engine, world, lambda: tick(0), 88, camera.component_id)
        still = np.array([capture(0) for _ in range(16)])
        _warm_completed_frames(engine, world, lambda: tick(2), 8, camera.component_id)
        moving = np.array([capture(2) for _ in range(24)])
        record_property("stationary_contrast", float(still.mean()))
        record_property("moving_contrast", float(moving.mean()))
        record_property("moving_contrast_std", float(moving.std()))
        assert still.mean() > 0.045, still
        assert moving.mean() >= 0.70 * still.mean(), (still, moving)
        assert moving.std() < 0.22 * moving.mean(), (still, moving)
    finally:
        engine.set_render_pipeline(None)
        engine.set_game_camera_enabled(False)
        for obj, active in other_roots:
            obj.active = active
