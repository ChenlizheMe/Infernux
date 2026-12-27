from time import monotonic
from types import SimpleNamespace

import pytest

from infernux.engine.ui import _game_view_statistics as statistics
from infernux.engine.ui.game_view_panel import GameViewPanel
from infernux.lib import CameraClearFlags, InxMaterial, PrimitiveType, SceneManager, Vector3
from infernux.renderstack import DefaultDeferredPipeline, DefaultForwardPipeline
from tests.gpu.renderer_fixture import GameFrames


def test_deferred_fallback_tracks_published_opaque_materials(engine, scene):
    manager = SceneManager.instance()
    world = manager._authoring_runtime_world_id
    roots = [(obj, obj.active_self) for index in range(manager.scene_count)
             for obj in manager.get_scene_at(index).get_root_objects()]
    scene_view_visible = engine.renderer_frame_snapshot["scene_view_visible"]
    pipeline = DefaultDeferredPipeline()
    pipeline.global_illumination = False
    pipeline.temporal_aa = False
    fallback_pass = "DeferredForwardFallbackPass"

    def wait_for_pass(expected):
        sequence = engine._game_screen_status(world)["accepted_sequence"]
        # A cold software driver must compile the deferred graph before it
        # can publish the first opaque-material pass list.
        deadline = monotonic() + 120.0
        while monotonic() < deadline:
            engine.request_full_speed_frame()
            engine.tick(1 / 60)
            screen = engine._game_screen_status(world)
            passes = engine.renderer_frame_snapshot["game_render_graph_pass_names"]
            if (screen["completed_sequence"] >= sequence + 4 and "DeferredLightingPass" in passes and
                    (fallback_pass in passes) == expected):
                return
        pytest.fail(engine.renderer_frame_snapshot["game_render_graph_debug"])

    try:
        for root, _ in roots:
            root.active = False
        camera_object = scene.create_game_object("Deferred camera")
        camera_object.transform.position = Vector3(0, 0, -5)
        scene.main_camera = camera_object.add_component("Camera")
        cube = scene.create_primitive(PrimitiveType.Cube, "Opaque material witness")
        renderer = cube.get_component("MeshRenderer")
        surface = InxMaterial.create_default_unlit()
        forward_only = InxMaterial.create_default_unlit()
        forward_only.frag_shader_name = "infernux/editor/gizmo"
        renderer.set_material(0, surface)

        engine.set_scene_view_visible(False)
        engine.resize_game_render_target(128, 80)
        engine.set_game_camera_enabled(True)
        engine.set_render_pipeline(pipeline)
        wait_for_pass(False)
        renderer.set_material(0, forward_only)
        wait_for_pass(True)
        renderer.set_material(0, surface)
        wait_for_pass(False)
    finally:
        engine.set_render_pipeline(None)
        engine.set_game_camera_enabled(False)
        engine.set_scene_view_visible(scene_view_visible)
        pipeline.dispose()
        for root, active in roots:
            root.active = active


def test_statistics_samples_every_quarter_second_and_resets_on_world_change(monkeypatch):
    now = iter((1.0, 1.10, 1.25, 1.35))
    monkeypatch.setattr(statistics, "perf_counter", lambda: next(now))
    queries = []
    frames = iter((10, 40, 3))

    def sample(world):
        queries.append(world)
        if world:
            return {"generation": 1, "sequence": next(frames)}

    native = SimpleNamespace(_game_screen_statistics=sample)
    model = statistics.GameViewStatistics()
    model._sample_screen(native, 4)
    model._sample_screen(native, 4)
    assert queries == [4]
    model._sample_screen(native, 4)
    assert model._fps == pytest.approx(120.0)
    model._sample_screen(native, 7)
    assert model._fps is None
    model.release(SimpleNamespace(get_native_engine=lambda: native))
    assert queries == [4, 4, 7, 0]


def test_statistics_preserve_fps_on_a_runtime_without_draw_counters(monkeypatch):
    now = iter((1.0, 1.5))
    frames = iter((20, 50))
    monkeypatch.setattr(statistics, "perf_counter", lambda: next(now))
    native = SimpleNamespace(
        _game_screen_status=lambda _world: {"generation": 2, "completed_sequence": next(frames)},
    )
    model = statistics.GameViewStatistics()
    model._sample_screen(native, 7)
    model._sample_screen(native, 7)

    assert model._fps == pytest.approx(60.0)
    assert "draw_calls" not in model._sample
    model.release(SimpleNamespace(get_native_engine=lambda: native))
    assert model._sample is None


@pytest.mark.parametrize(("fps", "wait", "expected"), (
    (60, 5, "16.67ms(delay: 5ms)"),
    (60, 0, "16.67ms(delay: 0ms)"),
    (60, None, "16.67ms"),
    (282, None, "3.55ms"),
    (300, None, "3.33ms"),
    (0, None, "—"),
))
def test_frame_interval_displays_vsync_wait_only_if_measured(fps, wait, expected):
    assert statistics._frame_interval(fps, wait) == expected


def test_statistics_value_column_fits_resolution(monkeypatch):
    now = iter((1.0, 1.25))
    sequence = iter((10, 25))
    vsync_wait_totals = iter((900.0, 1063.35))
    monkeypatch.setattr(statistics, "perf_counter", lambda: next(now))
    text_calls = {}
    measure = lambda value: (9 * len(value), 13)

    def draw_text(left, _top, right, _bottom, value, *_args, **_kwargs):
        text_calls[value] = right - left

    ctx = SimpleNamespace(
        calc_text_size=measure, draw_text_aligned=draw_text,
        draw_filled_rect=lambda *_args: None, draw_rect=lambda *_args: None, draw_line=lambda *_args: None,
        semantic_capture_enabled=False,
    )
    native = SimpleNamespace(_game_screen_statistics=lambda _world: {
        "generation": 1, "sequence": next(sequence), "draw_calls": 100, "width": 1920, "height": 1080, "samples": 1,
        "logic_ms": 0.08, "frame_interval_ms": 16.77, "vsync_wait_ms": 12,
        "vsync_wait_total_ms": next(vsync_wait_totals),
    })
    model = statistics.GameViewStatistics()
    model._sample_screen(native, 4)
    model.draw(ctx, native, 4, 1, 1.0, 630, 0, 640, 360)
    assert text_calls["1920 × 1080"] >= measure("1920 × 1080")[0]
    assert "16.67ms(delay: 10.89ms)" in text_calls
    assert "0.08ms" in text_calls
    assert text_calls[statistics.t("game_view.stats.logic_ms")] > text_calls[statistics.t("game_view.stats.frame_time")]


def test_game_view_ends_its_child_when_statistics_drawing_raises():
    from infernux.engine.play_mode import PlayModeState
    from infernux.engine.ui._scene_view_worlds import WorldViewState
    from infernux.engine.ui.viewport_utils import ViewActivityDelay

    def fail(*_args):
        raise RuntimeError("statistics draw failed")

    world_view = WorldViewState()
    world_view.world_id, world_view.mode = 4, PlayModeState.PLAYING
    panel = SimpleNamespace(
        _world_view=world_view,
        _load_activity_delay=ViewActivityDelay(),
        _play_presentation_samples=None,
        _begin_single_world_handoff=lambda _world: None,
        _statistics=SimpleNamespace(visible=True, draw=fail),
        _engine=SimpleNamespace(get_native_engine=lambda: None),
    )
    ended = []
    ctx = SimpleNamespace(
        begin_child=lambda *_args: True,
        end_child=lambda: ended.append(True),
        get_content_region_avail_width=lambda: 640,
        get_content_region_avail_height=lambda: 360,
        get_cursor_pos_x=lambda: 0,
        get_cursor_pos_y=lambda: 0,
        get_window_pos_x=lambda: 0,
        get_window_pos_y=lambda: 0,
        label=lambda _text: None,
    )
    with pytest.raises(RuntimeError, match="statistics draw failed"):
        GameViewPanel._render_game_viewport(panel, ctx, 640, 360, 1.0, world_rows=(), stats_right=630)
    assert ended == [True]


def test_play_handoff_keeps_pending_scene_preview_until_camera_is_known():
    world = 4
    previous = SimpleNamespace(world_id=world, generation=1)
    status = {'no_camera': False, 'retained_presentation': previous}
    panel = SimpleNamespace(
        _engine=SimpleNamespace(_acquire_game_screen=lambda _world: None,
                                _game_screen_status=lambda _world: status),
        _world_view=SimpleNamespace(world_id=world, layout=0, ordinals={world: 1}),
        _screen_extents={}, _hidden_screen_sample=None, _play_presentation_samples=None,
    )

    GameViewPanel._begin_play_presentation(panel)
    assert panel._play_presentation_samples == ((world, 1, previous),)
    assert panel._play_preparing

    status['no_camera'] = True
    GameViewPanel._begin_play_presentation(panel)
    assert panel._play_presentation_samples == ()


def test_startup_waits_for_active_scene_after_a_camera_free_publication(engine, scene):
    from infernux.engine.player_runtime import PlayerRuntimeSession

    manager = SceneManager.instance()
    world = manager._authoring_runtime_world_id
    session = SimpleNamespace(initial_scene_loaded=True, _native_engine=engine, _startup_physics_ready=True)
    pipeline = DefaultForwardPipeline()
    pipeline.msaa_samples = 1
    pipeline.shadows_enabled = False
    engine.set_render_pipeline(pipeline)
    engine.set_game_camera_enabled(False)
    engine._request_game_screen("test/startup", world, 128, 80, hidden=True)
    original = [(obj, obj.active_self) for index in range(manager.scene_count)
                for obj in manager.get_scene_at(index).get_root_objects()]
    incoming = None
    try:
        for obj, _ in original:
            obj.active = False
        deadline = monotonic() + 30.
        while not engine._game_screen_status(world)["no_camera"]:
            engine.tick(1 / 60)
            assert monotonic() < deadline, engine._game_screen_status(world)
        assert PlayerRuntimeSession.startup_ready.fget(session)
        incoming = manager.create_scene("Incoming camera")
        incoming.main_camera = incoming.create_game_object("Camera").add_component("Camera")
        manager.set_active_scene(incoming)
        # Commit happens in prepare_frame, before this iteration's extraction.
        assert not engine._game_screen_status(world)["no_camera"]
        assert not PlayerRuntimeSession.startup_ready.fget(session)
        while not PlayerRuntimeSession.startup_ready.fget(session):
            engine.tick(1 / 60)
            assert monotonic() < deadline, engine._game_screen_status(world)
        assert engine._acquire_game_screen(world).active_scene_id == incoming.world_id
    finally:
        engine._release_game_screen("test/startup")
        manager.set_active_scene(scene)
        if incoming is not None:
            manager.unload_scene(incoming)
        for obj, active in original:
            obj.active = active
        engine.set_render_pipeline(None)
        pipeline.dispose()


@pytest.mark.parametrize("presentation", ["visible", "hidden", "hidden-resident", "without-scene-view-world"])
def test_game_output_keeps_panel_subscription_across_scene_switch(engine, scene, presentation):
    manager = SceneManager.instance()
    world = manager._authoring_runtime_world_id
    panel = SimpleNamespace(window_id="game_view", _engine=engine, _screen_consumers={}, _hidden_authoring_world=0,
                            _render_output={"filter": "linear"})
    pipeline = DefaultForwardPipeline()
    pipeline.msaa_samples = 1
    pipeline.shadows_enabled = False
    scene_visible = engine.renderer_frame_snapshot["scene_view_visible"]
    engine.set_scene_view_visible(False)
    engine.set_game_camera_enabled(False)
    engine.set_render_pipeline(pipeline)

    def add_camera(owner, name):
        camera = owner.create_game_object(name).add_component("Camera")
        camera.clear_flags = CameraClearFlags.SolidColor
        owner.main_camera = camera
        return camera

    def wait_for_sample(camera, *, after_sequence=0, timeout=90.0):
        deadline = monotonic() + timeout
        while True:
            engine.tick(1 / 60)
            sample = engine._acquire_game_screen(world)
            assert monotonic() < deadline, engine._game_screen_status(world)
            if sample is not None and sample.sequence > after_sequence:
                graph = engine.get_camera_render_graph(camera.component_id)
                assert graph is not None and graph.execution_count > 0
                return sample

    try:
        first_camera = add_camera(scene, "Original Game camera")
        GameViewPanel._request_screen(panel, world, 128, 80, set())
        original = wait_for_sample(first_camera)
        if presentation == "visible":
            # Also exercise the missing-target transition in the full additive
            # World with a resident Game output and an existing front image.
            missing = scene.create_game_object("Offline monitor").add_component("Camera")
            missing.render_to_texture = True
            missing._require_cpp_component().target_texture_guid = "1234567890abcdef1234567890abcdef"
            first_camera.enabled = False
            deadline = monotonic() + 5
            while True:
                engine.tick(1 / 60)
                status = engine._game_screen_status(world)
                assert monotonic() < deadline, status
                if status["no_camera"]:
                    break
            assert status["completed_sequence"] >= original.sequence
            first_camera.enabled = True
            previous = status["accepted_sequence"]
            original = wait_for_sample(first_camera, after_sequence=previous, timeout=5)
        frames = GameFrames(engine)
        # The existing front image and any older work still in flight are
        # ineligible even if polled for the first time after the boundary.
        assert not frames.advance()
        if presentation in ("hidden", "hidden-resident"):
            consumer, _ = panel._screen_consumers[world]
            engine._request_game_screen(consumer, world, 128, 80, hidden=True)

        if presentation == "hidden-resident":
            parked_sequence = engine._game_screen_status(world)["accepted_sequence"]
            original = wait_for_sample(first_camera, after_sequence=parked_sequence - 1)
            resident = manager.create_scene("Resident additive scene")
            resident_camera = add_camera(resident, "Resident Game camera")
            try:
                manager.set_active_scene(resident)
                assert engine._acquire_game_screen(world).sequence == original.sequence
                replacement = wait_for_sample(resident_camera, after_sequence=original.sequence)
                assert replacement.generation > original.generation
                for _ in range(5):
                    engine.tick(1 / 60)
                assert engine._game_screen_status(world)["accepted_sequence"] == replacement.sequence
            finally:
                manager.set_active_scene(scene)
                manager.unload_scene(resident)
            return

        engine._retire_active_scene_views()
        assert engine._acquire_game_screen(world) is None
        pending = engine._game_screen_status(world)
        assert pending["consumers"] == 1
        assert pending["retained_presentation"].sequence == original.sequence
        assert engine.game_presentation_ready
        assert not frames.advance()
        assert engine.get_game_live_texture_id()
        replacement_scene = manager.create_scene("Replacement scene")
        manager.set_active_scene(replacement_scene)
        manager.unload_scene(scene)
        if presentation == "without-scene-view-world":
            def unselected_scene_view(_prepare):
                nonlocal no_scene_view
                no_scene_view = True
                return 0

            no_scene_view = False
            engine._set_editor_view_world_provider(unselected_scene_view)
            engine.request_full_speed_frame()
            deadline = monotonic() + 5
            while not no_scene_view:
                engine.tick(1 / 60)
                assert monotonic() < deadline

        assert manager._authoring_runtime_world_id == world
        replacement = wait_for_sample(add_camera(replacement_scene, "Replacement Game camera"))
        assert replacement.generation > original.generation
        assert frames.advance()
        assert (replacement.width, replacement.height) == (128, 80)
        assert "retained_presentation" not in engine._game_screen_status(world)
        if presentation == "hidden":
            for _ in range(5):
                engine.tick(1 / 60)
            assert engine._game_screen_status(world)["accepted_sequence"] == replacement.sequence
    finally:
        if presentation == "without-scene-view-world":
            def restore_scene_view(_prepare):
                nonlocal restored
                restored = True
                return world

            restored = False
            engine._set_editor_view_world_provider(restore_scene_view)
            engine.request_full_speed_frame()
            deadline = monotonic() + 5
            while not restored:
                engine.tick(1 / 60)
                assert monotonic() < deadline
            engine._set_editor_view_world_provider(None)
        for consumer, _ in panel._screen_consumers.values():
            engine._release_game_screen(consumer)
        engine.set_scene_view_visible(scene_visible)
        engine.set_render_pipeline(None)
        pipeline.dispose()


def test_game_statistics_count_instanced_draws_from_completed_screen(engine, scene):
    manager = SceneManager.instance()
    world = manager._authoring_runtime_world_id
    previous_roots = [(obj, obj.active_self)
                      for index in range(manager.scene_count)
                      for obj in manager.get_scene_at(index).get_root_objects()]
    for obj, _ in previous_roots:
        obj.active = False

    camera_obj = scene.create_game_object("Stats camera")
    camera_obj.transform.position = Vector3(0, 0, -6)
    camera = camera_obj.add_component("Camera")
    camera.clear_flags = CameraClearFlags.SolidColor
    camera.culling_mask = 1
    scene.main_camera = camera
    material = InxMaterial.create_default_unlit()
    for x, layer in ((-1, 0), (1, 0), (100, 0), (0, 2)):
        obj = scene.create_primitive(PrimitiveType.Cube, f"Cube {x}")
        obj.transform.position = Vector3(x, 0, 0)
        obj.layer = layer
        obj.get_component("MeshRenderer").set_material(0, material)
    pipeline = DefaultForwardPipeline()
    pipeline.msaa_samples = 1
    pipeline.shadows_enabled = False
    engine.resize_game_render_target(128, 80)
    engine.set_render_pipeline(pipeline)
    engine.set_game_camera_enabled(True)
    try:
        def sample_with_visible(visible):
            changed = engine._game_screen_status(world)["accepted_sequence"]
            deadline = monotonic() + 10
            while True:
                engine.request_full_speed_frame()
                engine.tick(1 / 60)
                sample = engine._game_screen_statistics(world)
                if (sample and sample["sequence"] > changed and sample.get("counter_sequence", 0) > changed
                        and sample.get("cpu_mesh_candidates") == 4
                        and sample.get("cpu_mesh_visible") == visible
                        and sample.get("gpu_mesh_candidates", 0) >= visible):
                    return sample
                assert monotonic() < deadline, sample

        sample = sample_with_visible(2)
        assert sample["mesh_triangles"] == 24
        assert sample["mesh_indices"] == 72
        assert sample["saved_draws"] == 1
        assert sample["indirect_draws"] > 0
        assert sample["gpu_mesh_candidates"] - sample["gpu_mesh_culled"] == 2
        assert sample["pipeline_binds"] > 0 and sample["cpu_record_ms"] > 0
        assert sample["shadow_draws"] == 0
        assert sample["draw_calls"] > 0 and sample["graphics_passes"] > 0
        assert sample["cameras"] == 1
        assert (sample["width"], sample["height"], sample["samples"]) == (128, 80, 1)

        deadline = monotonic() + 10
        while engine._game_screen_status(world)["completed_sequence"] < sample["sequence"] + 8:
            engine.request_full_speed_frame()
            engine.tick(1 / 60)
            assert monotonic() < deadline
        sampled = engine._game_screen_statistics(world)
        assert sample["counter_sequence"] <= sampled["counter_sequence"] < sampled["sequence"]
        assert sampled["saved_draws"] == 1

        camera_obj.transform.position = Vector3(100, 0, -6)
        moved = sample_with_visible(1)
        assert moved["sequence"] > sample["sequence"]
        assert moved["mesh_triangles"] == 12
        assert moved["mesh_indices"] == 36
        assert moved["saved_draws"] == 0
    finally:
        engine._game_screen_statistics(0)
        engine.set_render_pipeline(None)
        engine.set_game_camera_enabled(False)
        for obj, active in previous_roots:
            obj.active = active


@pytest.mark.parametrize("prewarm", [False, True])
def test_camera_revisit_reuses_inline_mesh_gpu_uploads(engine, scene, prewarm):
    import numpy as np

    manager = SceneManager.instance()
    world = manager._authoring_runtime_world_id
    camera_obj = scene.create_game_object("Residency camera")
    camera = camera_obj.add_component("Camera")
    camera.clear_flags = CameraClearFlags.SolidColor
    scene.main_camera = camera
    material = InxMaterial.create_default_unlit()
    positions = np.array([[-1, -1, 0], [0, 1, 0], [1, -1, 0]], dtype=np.float32)
    normals = np.tile(np.array([0, 0, -1], dtype=np.float32), (3, 1))
    uvs = np.zeros((3, 2), dtype=np.float32)
    indices = np.array([0, 1, 2], dtype=np.uint32)
    for x in (0, 100):
        owner = scene.create_game_object(f"Inline mesh {x}")
        owner.transform.position = Vector3(x, 0, 0)
        renderer = owner.add_component("MeshRenderer")
        renderer.set_inline_mesh_data(positions, normals, uvs, indices)
        renderer.set_material(0, material)
    pipeline = DefaultForwardPipeline()
    pipeline.msaa_samples = 1
    pipeline.shadows_enabled = False
    engine.resize_game_render_target(128, 80)
    engine.set_render_pipeline(pipeline)
    engine.set_game_camera_enabled(True)

    def visit(x):
        camera_obj.transform.position = Vector3(x, 0, -6)
        previous = engine._game_screen_status(world)["accepted_sequence"]
        deadline = monotonic() + 10
        while engine._game_screen_status(world)["completed_sequence"] < previous + 16:
            engine.request_full_speed_frame()
            engine.tick(1 / 60)
            assert monotonic() < deadline, engine.renderer_frame_snapshot["game_render_graph_debug"]
        assert engine.pending_mesh_gpu_upload_count == 0

    try:
        if prewarm:
            pipelines_before = engine.renderer_frame_snapshot["graphics_pipeline_create_attempt_count"]
            engine._prepare_scene_render_assets()
            assert engine.pending_mesh_gpu_upload_count == 0
            assert engine.renderer_frame_snapshot["graphics_pipeline_create_attempt_count"] == pipelines_before, (
                "Scene residency must not build pass/MSAA/culling variants before an actual view graph demands them"
            )
            prepared = engine.completed_mesh_gpu_upload_count
        visit(0)
        visit(100)
        uploaded = engine.completed_mesh_gpu_upload_count
        if prewarm:
            assert uploaded == prepared, "Loading must prepare meshes outside the initial frustum"
        visit(0)
        visit(100)
        assert engine.completed_mesh_gpu_upload_count == uploaded, "Camera visibility must not invalidate mesh residency"
    finally:
        engine._game_screen_statistics(0)
        engine.set_render_pipeline(None)
        engine.set_game_camera_enabled(False)
