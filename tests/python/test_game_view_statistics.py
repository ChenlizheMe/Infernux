from time import monotonic
from types import SimpleNamespace

import pytest

from infernux.engine.ui import _game_view_statistics as statistics
from infernux.engine.ui.game_view_panel import GameViewPanel
from infernux.lib import CameraClearFlags, InxMaterial, PrimitiveType, SceneManager, Vector3
from infernux.renderstack import DefaultForwardPipeline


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


@pytest.mark.parametrize(("fps", "sample", "expected"), (
    (60, {"frame_interval_ms": 16, "frame_work_ms": 11, "vsync_wait_ms": 5}, "16ms(delay: 5ms)"),
    (60, {"frame_interval_ms": 16.45, "vsync_wait_ms": 0}, "16.45ms(delay: 0ms)"),
    (60, {"frame_interval_ms": 16, "frame_work_ms": 5}, "16ms"),
    (60, {}, "16.67ms"),
    (0, {}, "—"),
))
def test_frame_interval_displays_vsync_wait_only_if_measured(fps, sample, expected):
    assert statistics._frame_interval(fps, sample) == expected


def test_statistics_value_column_fits_resolution(monkeypatch):
    now = iter((1.0, 1.25))
    sequence = iter((10, 25))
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
        "logic_ms": 0.08, "frame_interval_ms": 16.77, "frame_work_ms": 5.88, "vsync_wait_ms": 10.89,
    })
    model = statistics.GameViewStatistics()
    model._sample_screen(native, 4)
    model.draw(ctx, native, 4, 1, 1.0, 630, 0, 640, 360)
    assert text_calls["1920 × 1080"] >= measure("1920 × 1080")[0]
    assert "16.77ms(delay: 10.89ms)" in text_calls
    assert "0.08ms" in text_calls
    assert text_calls[statistics.t("game_view.stats.logic_ms")] > text_calls[statistics.t("game_view.stats.frame_time")]


def test_game_view_ends_its_child_when_statistics_drawing_raises():
    def fail(*_args):
        raise RuntimeError("statistics draw failed")

    panel = SimpleNamespace(
        _world_view=SimpleNamespace(world_id=4, layout=0, ordinals={}),
        _play_presentation_samples=None,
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
            deadline = monotonic() + 10
            while True:
                engine.request_full_speed_frame()
                engine.tick(1 / 60)
                sample = engine._game_screen_statistics(world)
                if (sample and sample.get("cpu_mesh_candidates") == 4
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
        previous = engine._game_screen_status(world)["completed_sequence"]
        deadline = monotonic() + 10
        while engine._game_screen_status(world)["completed_sequence"] < previous + 16:
            engine.request_full_speed_frame()
            engine.tick(1 / 60)
            assert monotonic() < deadline, engine.renderer_frame_snapshot["game_render_graph_debug"]
        assert engine.pending_mesh_gpu_upload_count == 0

    try:
        if prewarm:
            engine._prepare_scene_render_assets()
            assert engine.pending_mesh_gpu_upload_count == 0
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
