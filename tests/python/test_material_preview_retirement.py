"""Rejected/deleted material previews cannot block other preview consumers."""

import io
import json
import os
from pathlib import Path
import time
import uuid
from types import SimpleNamespace

import pytest
from PIL import Image

from infernux.core.assets import AssetManager
from infernux.lib import AssetRegistry, ConsolePanel, InxMaterial, ResourceType
from infernux.renderstack.render_stack_pipeline import RenderStackPipeline
from infernux.ui.ui_texture_cache import UITextureCache


def pump_until(engine, check):
    pipeline = RenderStackPipeline()
    engine.set_render_pipeline(pipeline)
    errors = []
    frame = 0
    deadline = time.monotonic() + 30
    try:

        def tick():
            nonlocal frame
            try:
                frame += 1
                assert time.monotonic() < deadline, (frame, engine.preview_task_snapshots)
                engine.request_full_speed_frame()
                engine.pump_preview_tasks()
                if check(frame):
                    engine.exit()
            except BaseException as error:
                errors.append(error)
                engine.exit()

        engine.set_post_draw_callback(tick)
        engine.run()
        if errors:
            raise errors[0]
    finally:
        engine.set_post_draw_callback(None)
        engine.set_render_pipeline(None)
        pipeline.dispose()


def invalid_material():
    document = InxMaterial.create_default_lit().serialize_document()
    document["builtin"] = False
    document["shaders"]["fragment"] = {"guid": uuid.uuid4().hex, "shader_id": "DeletedShader"}
    return json.dumps(document)


def test_imported_texture_staging_has_a_terminal_result_without_repeated_resolve(engine, scene):
    registry = AssetRegistry.instance()
    database = engine.get_asset_database()
    path = Path(database.assets_root) / "UnobservedTexture.png"
    key = "unobserved-staging"
    console = ConsolePanel()
    Image.new("RGBA", (1024, 1024), "red").save(path)
    imported = database.import_asset(str(path))
    assert imported, imported.error
    guid = imported.guid
    try:
        registry.load_texture_by_guid(guid)
        previous_version = registry.get_asset_version(guid)
        artifact = Path(database.get_runtime_artifact_path(guid, ResourceType.Texture))
        artifact.unlink()
        errors_before = console.get_error_count()
        engine._get_imported_texture_ui_texture_id(key, guid)
        pump_until(engine, lambda _: engine.pending_texture_cpu_load_count == 0
                   and engine.pending_texture_gpu_upload_count == 0)
        assert console.get_error_count() == errors_before + 1
        for _ in range(10):
            assert engine._get_imported_texture_ui_texture_id(key, guid) == (0, False)
            assert engine.pending_texture_cpu_load_count == 0
        assert console.get_error_count() == errors_before + 1

        Image.new("RGBA", (1024, 1024), "green").save(path)
        corrected = database.reimport_asset(str(path))
        assert corrected and corrected.guid == guid, corrected.error
        engine.reload_texture(str(path))
        registry.load_texture_by_guid(guid)
        version = registry.get_asset_version(guid)
        assert version > previous_version
        uploads_before = engine.completed_texture_gpu_upload_count
        engine._get_imported_texture_ui_texture_id(key, guid)
        pump_until(engine, lambda _: engine.pending_texture_cpu_load_count == 0
                   and engine.pending_texture_gpu_upload_count == 0
                   and engine.completed_texture_gpu_upload_count > uploads_before)
        resident = next(record for record in engine.asset_runtime_records if record.guid == guid)
        assert resident.runtime_version == version
        assert resident.gpu_resident_bytes > 0 and resident.gpu_pending_bytes == 0
        texture_id, pending = engine._get_imported_texture_ui_texture_id(key, guid)
        assert texture_id > 0 and pending is False
        assert console.get_error_count() == errors_before + 1
    finally:
        engine.remove_imgui_texture(key)
        engine.reload_texture(str(path))
        database.delete_asset(str(path))


def test_release_imported_ui_texture_retires_its_binding_and_allows_reuse(engine, scene):
    database = engine.get_asset_database()
    path = Path(database.assets_root) / "StreamedUIPage.png"
    Image.new("RGBA", (32, 32), "white").save(path)
    result = database.import_asset(str(path))
    assert result, result.error
    guid = result.guid
    key = f"ui_img|{guid}"
    host = SimpleNamespace(get_native_engine=lambda: engine)
    cache = UITextureCache()

    def ready(_frame):
        cache.prepare_imported(host, (guid,))
        return cache.binding_state(guid)[0] != 0

    try:
        pump_until(engine, ready)
        generation = cache.generation
        assert engine.has_imgui_texture(key)

        cache.release_imported(engine, (guid,))
        assert cache.binding_state(guid) == (0, False)
        assert cache.generation > generation
        assert not engine.has_imgui_texture(key)

        # Reopening can request the same asset while its old view is still retiring.
        cache.prepare_imported(host, (guid,))
        pump_until(engine, ready)
        assert engine.has_imgui_texture(key)
        assert engine.get_imgui_texture_id(key) == cache.binding_state(guid)[0]
    finally:
        cache.release_imported(engine, (guid,))
        engine.reload_texture(str(path))
        database.delete_asset(str(path))


def test_evicted_ui_atlas_reuses_live_descriptor_without_upload(engine, scene):
    database = engine.get_asset_database()
    path = Path(database.assets_root) / "BudgetedUIAtlas.png"
    Image.new("RGBA", (64, 64), "blue").save(path)
    result = database.import_asset(str(path))
    assert result, result.error
    guid = result.guid
    key = f"ui_img|{guid}"
    budget = engine.texture_gpu_budget_bytes

    def bound(_frame):
        return engine._get_imported_texture_ui_texture_id(key, guid)[0] != 0

    try:
        pump_until(engine, bound)
        descriptor = engine.get_imgui_texture_id(key)
        previous = engine.texture_gpu_eviction_count
        engine.set_texture_gpu_budget_bytes(1)
        pump_until(engine, lambda frame: frame >= 3)
        assert engine.texture_gpu_eviction_count > previous
        assert engine.retired_texture_gpu_lease_count > 0
        engine.set_texture_gpu_budget_bytes(budget)
        uploads = engine.submitted_texture_gpu_upload_count
        resident = engine.texture_gpu_resident_bytes
        assert engine._get_imported_texture_ui_texture_id(key, guid) == (descriptor, False)
        assert engine.submitted_texture_gpu_upload_count == uploads
        assert engine.texture_gpu_resident_bytes == resident

        # A reimport must not resurrect the previous live image.
        engine.set_texture_gpu_budget_bytes(1)
        pump_until(engine, lambda frame: frame >= 3)
        engine.set_texture_gpu_budget_bytes(budget)
        Image.new("RGBA", (64, 64), "green").save(path)
        assert database.import_asset(str(path))
        pump_until(engine, bound)
        assert engine.submitted_texture_gpu_upload_count > uploads
    finally:
        engine.set_texture_gpu_budget_bytes(budget)
        engine.remove_imgui_texture(key)
        engine.reload_texture(str(path))
        database.delete_asset(str(path))


def test_rejected_material_does_not_block_texture_or_repeat_without_change(engine, scene, tmp_path):
    key = f"mat|{tmp_path / 'Missing.mat'}"
    texture_key = f"preview-control|{tmp_path}"
    source = invalid_material()
    console = ConsolePanel()
    output = io.BytesIO()
    Image.new("RGB", (8, 16), "blue").save(output, format="JPEG")
    engine.query_or_schedule_material_preview(key, "", source, 0, True)
    assert engine.schedule_texture_preview_from_memory(texture_key, output.getvalue(), 1, False)
    try:
        settled_frames = 0

        def rejected_and_uploaded(frame):
            nonlocal settled_frames
            engine.query_or_schedule_material_preview(key, "", source, 0, True)
            # Material preview has a real cooldown. Wait for its terminal
            # state, then query repeatedly to verify rejection stays terminal.
            material = next(
                r
                for r in engine.preview_task_snapshots
                if r["kind"] == "material"
                and r["resource_key"].endswith("/missing.mat" if os.name == "nt" else "/Missing.mat")
            )
            settled_frames = settled_frames + 1 if not material["in_flight"] else 0
            return settled_frames >= 25 and bool(engine.get_texture_preview_texture_id(texture_key))

        pump_until(engine, rejected_and_uploaded)
        errors = [r for r in console._get_visible_log_snapshot(1000) if r["level"] == "ERROR"]
        # Shader selection owns any source diagnosis. The preview must become
        # terminal without adding its own duplicate Console error.
        assert len(errors) <= 1, errors
        assert all("shader" in row["message"].lower() for row in errors), errors
        assert all("Material preview rejected" not in row["message"] for row in errors), errors
        rejected_error_count = console.get_error_count()
        material = next(row for row in engine.preview_task_snapshots
                        if row["kind"] == "material" and row["resource_key"].endswith(
                            "/missing.mat" if os.name == "nt" else "/Missing.mat"))
        assert not material["in_flight"] and not material["has_render_ticket"]
        assert not engine.is_material_preview_ready(key)
        assert engine.get_material_preview_texture_id(key) == 0
        assert tuple(engine.get_texture_preview_size(texture_key)) == (8, 16)
        # A corrected source is a new revision, not a retry of the failed one.
        good = InxMaterial.create_default_lit().serialize()
        engine.query_or_schedule_material_preview(key, "", good, 0, True)
        pump_until(engine, lambda _: bool(engine.get_material_preview_texture_id(key)))
        assert console.get_error_count() == rejected_error_count
    finally:
        engine.release_material_preview_task(key)
        engine.release_texture_preview_task(texture_key)


@pytest.mark.parametrize("recreate", [False, True])
def test_asset_delete_retires_queued_preview_before_shader_resolution(engine, scene, tmp_path, monkeypatch, recreate):
    monkeypatch.setattr(AssetManager, "_engine", engine)
    monkeypatch.setattr(AssetManager, "_asset_database", engine.get_asset_database())
    path = tmp_path / "Deleted.mat"
    key = f"mat|{path}"
    console = ConsolePanel()
    good = InxMaterial.create_default_lit().serialize()
    path.write_text(good, encoding="utf-8")
    assert AssetManager.import_asset(str(path))
    engine.query_or_schedule_material_preview(key, str(path), invalid_material(), 0, True)
    path.unlink()
    assert AssetManager.delete_asset(str(path))
    try:
        if recreate:
            path.write_text(good, encoding="utf-8")
            assert AssetManager.import_asset(str(path))
        pump_until(
            engine, lambda frame: frame >= 25 and (not recreate or bool(engine.get_material_preview_texture_id(key)))
        )
        assert console.get_error_count() == console.get_warning_count() == 0
        if not recreate:
            assert engine.get_material_preview_texture_id(key) == 0
            normalized = key.replace("\\", "/")
            if os.name == "nt":
                normalized = normalized.lower()
            snapshot = next(r for r in engine.preview_task_snapshots if r["resource_key"] == normalized)
            assert not snapshot["in_flight"] and not snapshot["has_render_ticket"]
    finally:
        if path.exists():
            path.unlink()
            assert AssetManager.delete_asset(str(path))
        engine.release_material_preview_task(key)


def test_live_material_replacement_with_same_version_refreshes_preview(engine, scene, tmp_path):
    path = str(tmp_path / "LiveIdentity.mat")
    key = f"mat|{path}"
    first = InxMaterial.create_default_lit()
    second = InxMaterial.create_default_lit()
    first.set_float("metallic", 0.2)
    second.set_float("metallic", 0.8)
    assert first.get_version() == second.get_version()
    normalized = key.replace("\\", "/")
    if os.name == "nt":
        normalized = normalized.lower()

    def snapshot():
        return next(row for row in engine.preview_task_snapshots if row["resource_key"] == normalized)

    try:
        engine.query_or_schedule_live_material_preview(key, path, first, True)
        pump_until(engine, lambda _: engine.is_material_preview_ready(key))
        first_generation = snapshot()["generation"]
        engine.query_or_schedule_live_material_preview(key, path, second, True)
        replacement_generation = snapshot()["generation"]
        assert replacement_generation > first_generation
        assert not engine.is_material_preview_ready(key)
        # The accepted source identity remains stable on ordinary redraws.
        engine.query_or_schedule_live_material_preview(key, path, second, True)
        assert snapshot()["generation"] == replacement_generation
        pump_until(engine, lambda _: engine.is_material_preview_ready(key))
        assert snapshot()["ready_generation"] == replacement_generation
    finally:
        engine.release_material_preview_task(key)
