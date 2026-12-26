"""Isolated real-Vulkan smoke test for mesh and texture GPU upload tickets."""

from __future__ import annotations

import tempfile
import sys
import math
import struct
import threading
from time import monotonic, sleep
import numpy as np
from pathlib import Path

from infernux import Engine
from infernux.engine.path_utils import resolved_path
from infernux.lib import (
    AssetRegistry,
    ImageReadbackStatus,
    InxMaterial,
    PrimitiveType,
    SceneManager,
)
from renderer_fixture import SceneFrames, render_deadline


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="infernux-gpu-upload-") as root:
        project = Path(root)
        (project / "Assets").mkdir()
        (project / "ProjectSettings").mkdir()
        texture_path = project / "Assets" / "GpuUploadProbe.ppm"
        texture_bytes = (
            b"P6\n4 2\n255\n"
            + bytes(
                (
                    255,
                    0,
                    0,
                    0,
                    255,
                    0,
                    0,
                    0,
                    255,
                    255,
                    255,
                    255,
                    255,
                    255,
                    0,
                    0,
                    255,
                    255,
                    255,
                    0,
                    255,
                    64,
                    64,
                    64,
                )
            )
        )
        texture_path.write_bytes(texture_bytes)
        second_texture_path = project / "Assets" / "GpuUploadProbeSecond.ppm"
        second_texture_bytes = bytearray(texture_bytes)
        second_texture_bytes[-1] ^= 0x7F
        second_texture_path.write_bytes(second_texture_bytes)
        skinned_source = project / "Assets" / "GpuSkinnedProbe.fbx"
        skinned_fixture = (
            Path(resolved_path(__file__)).parents[2]
            / "external"
            / "assimp"
            / "test"
            / "models"
            / "FBX"
            / "animation_with_skeleton.fbx"
        )
        skinned_source.write_bytes(skinned_fixture.read_bytes())
        lit_shader_path = Path(resolved_path(__file__)).parents[2] / "python/infernux/resources" / "shaders" / "lit.frag.py"
        assert lit_shader_path.is_file()
        hot_reload_shader_path = project / "Assets" / "gpu_reload_probe.frag.py"
        hot_reload_shader_source = lit_shader_path.read_text(encoding="utf-8").replace(
            "class Lit(", "class GpuReloadProbe(", 1
        ).replace('"infernux/lit"', '"tests/gpu_reload_probe"')
        assert hot_reload_shader_source != lit_shader_path.read_text(encoding="utf-8")
        hot_reload_shader_path.write_text(hot_reload_shader_source, encoding="utf-8")

        frontend = Engine()
        engine = frontend.get_native_engine()
        shutdown_readback = None
        try:
            try:
                frontend.init_renderer(64, 64, str(project))
            except (OSError, RuntimeError) as exception:
                print(f"GPU upload ticket smoke test skipped: {exception}")
                return 77
            # Keep preview and upload servicing out of the editor idle tier.
            engine.set_editor_fps_cap(240.0)
            engine.set_editor_idle_fps(0.0)
            scene = SceneManager.instance().get_active_scene()
            assert scene is not None
            frontend.resize_scene_render_target(32, 24)
            wrong_thread_errors: list[BaseException] = []

            def request_from_worker() -> None:
                try:
                    frontend.request_render_target_readback(False)
                except BaseException as exception:
                    wrong_thread_errors.append(exception)

            worker = threading.Thread(target=request_from_worker)
            worker.start()
            worker.join()
            assert len(wrong_thread_errors) == 1
            assert isinstance(wrong_thread_errors[0], RuntimeError)
            assert "owner thread" in str(wrong_thread_errors[0])
            probe = scene.create_primitive(PrimitiveType.Cube, "GpuUploadProbe")
            disposable_probe = scene.create_primitive(PrimitiveType.Sphere, "DisposableGpuMeshProbe")
            skinned_guid = frontend.get_asset_database().get_guid_from_path(str(skinned_source))
            assert skinned_guid
            skinned_probe = scene.create_from_model(skinned_guid, "GpuSkinnedProbe")
            assert skinned_probe is not None
            renderer = probe.get_component("MeshRenderer")
            assert renderer is not None
            texture_guid = frontend.get_asset_database().get_guid_from_path(str(texture_path))
            assert texture_guid
            second_texture_guid = frontend.get_asset_database().get_guid_from_path(str(second_texture_path))
            assert second_texture_guid
            material = InxMaterial.create_default_lit()
            material.frag_shader_name = "tests/gpu_reload_probe"
            material.set_texture_guid("albedo_map", texture_guid)
            renderer.set_material(0, material)

            gui_pixels = bytes(
                channel
                for y in range(8)
                for x in range(8)
                for channel in ((x * 31) & 0xFF, (y * 31) & 0xFF, 127, 255)
            )
            try:
                engine.submit_imgui_texture("invalid-byte-count", b"\x00\x01\x02", 8, 8)
                raise AssertionError("invalid RGBA8 byte count was accepted")
            except ValueError:
                pass
            try:
                engine.set_imgui_texture_budget_bytes(0)
                raise AssertionError("zero ImGui texture budget was accepted")
            except ValueError:
                pass
            try:
                engine.set_gpu_residency_budget_bytes(0)
                raise AssertionError("zero total GPU residency budget was accepted")
            except ValueError:
                pass
            pinned_gui_version = engine.submit_imgui_texture(
                "gpu-smoke-pinned", gui_pixels, 8, 8, pinned=True
            )
            evictable_gui_version = engine.submit_imgui_texture(
                "gpu-smoke-evictable", gui_pixels, 8, 8
            )
            assert pinned_gui_version > 0
            assert evictable_gui_version > 0
            assert engine.query_or_schedule_texture_preview(
                "gpu-smoke-preview-job", str(texture_path), 1, pump=False
            ) == (0, 0, 0)
            material_preview_json = material.serialize()
            assert (
                engine.query_or_schedule_material_preview(
                    "gpu-smoke-material-preview", "", material_preview_json, 1
                )
                == 0
            )
            assert (
                engine.query_or_schedule_mesh_preview(
                    "gpu-smoke-mesh-preview", str(skinned_source), 1
                )
                == 0
            )
            assert (
                engine.render_timeline_cube_preview(
                    0.0, 0.0, 0.0, 0.0, 20.0, 0.0, 1.0, 1.0, 1.0, 0.7, -0.35, 5.0, 96
                )
                == 0
            )

            scene_frames = SceneFrames(engine)
            polls = frames = 0
            uploads_verified = False
            switched_texture = False
            budget_applied_frame: int | None = None
            eviction_count_before_budget = 0
            cache_entries_before_budget = 0
            resident_bytes_before_budget = 0
            mesh_eviction_count_before_budget = 0
            mesh_cache_entries_before_budget = 0
            mesh_resident_bytes_before_budget = 0
            replacement_gui_version = 0
            first_gui_texture_id = 0
            imgui_budget_applied_frame: int | None = None
            imgui_eviction_count_before_budget = 0
            imgui_uploads_complete = False
            preview_job_complete = False
            texture_cpu_release_verified = False
            readback_ticket = None
            cancelled_readback_ticket = None
            readback_complete = False
            texture_reload_requested = False
            texture_reload_wait_idle_count = 0
            texture_runtime_version_before_reload = 0
            shader_reload_requested = False
            shader_reload_wait_idle_count = 0
            shader_retirement_count_before_reload = 0
            timeline_cube_preview_complete = False
            material_preview_complete = False
            mesh_preview_complete = False

            def finish_after_uploads() -> None:
                nonlocal polls, uploads_verified
                nonlocal frames, switched_texture, budget_applied_frame
                nonlocal eviction_count_before_budget, cache_entries_before_budget
                nonlocal resident_bytes_before_budget
                nonlocal mesh_eviction_count_before_budget, mesh_cache_entries_before_budget
                nonlocal mesh_resident_bytes_before_budget
                nonlocal replacement_gui_version, first_gui_texture_id
                nonlocal imgui_budget_applied_frame, imgui_eviction_count_before_budget
                nonlocal imgui_uploads_complete
                nonlocal preview_job_complete
                nonlocal texture_cpu_release_verified
                nonlocal readback_ticket, cancelled_readback_ticket, readback_complete
                nonlocal texture_reload_requested, texture_reload_wait_idle_count
                nonlocal texture_runtime_version_before_reload
                nonlocal shader_reload_requested, shader_reload_wait_idle_count
                nonlocal shader_retirement_count_before_reload
                nonlocal timeline_cube_preview_complete
                nonlocal material_preview_complete, mesh_preview_complete
                polls += 1
                if monotonic() >= deadline or frames >= 240:
                    engine.exit()
                    return
                engine.pump_preview_tasks()
                material_preview_complete = (
                    material_preview_complete
                    or engine.query_or_schedule_material_preview(
                        "gpu-smoke-material-preview", "", material_preview_json, 1
                    )
                    != 0
                )
                mesh_preview_complete = (
                    mesh_preview_complete
                    or engine.query_or_schedule_mesh_preview(
                        "gpu-smoke-mesh-preview", str(skinned_source), 1
                    )
                    != 0
                )
                timeline_cube_preview_complete = (
                    timeline_cube_preview_complete
                    or engine.render_timeline_cube_preview(
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        20.0,
                        0.0,
                        1.0,
                        1.0,
                        1.0,
                        0.7,
                        -0.35,
                        5.0,
                        96,
                    )
                    != 0
                )
                if not preview_job_complete:
                    preview_id, preview_width, preview_height = engine.query_or_schedule_texture_preview(
                        "gpu-smoke-preview-job", str(texture_path), 1, pump=False
                    )
                    assert preview_id == engine.get_texture_preview_texture_id("gpu-smoke-preview-job")
                    if preview_id:
                        assert (preview_width, preview_height) == (4, 2)
                        preview_job_complete = True

                # Owner callbacks continue during cold pipeline preparation and
                # when all graphics slots are busy. Keep pumping previews, but
                # only count Scene executions towards readback and eviction.
                if not scene_frames.advance():
                    return
                frames += 1
                if frames == 3:
                    readback_ticket = frontend.request_render_target_readback(False)
                    cancelled_readback_ticket = frontend.request_render_target_readback(False)
                    cancelled_readback_ticket.cancel()
                    assert not readback_ticket.done
                    assert readback_ticket.status == ImageReadbackStatus.Pending
                    try:
                        readback_ticket.result_bytes()
                    except RuntimeError:
                        pass
                    else:
                        raise AssertionError("pending GPU readback exposed result bytes")
                    residency = engine.gpu_residency_snapshot
                    assert residency["pending_readback_count"] == 2, residency
                    assert residency["pending_readback_bytes"] == 2 * 32 * 24 * 4 * 2, residency
                elif readback_ticket is not None and readback_ticket.done and not readback_complete:
                    assert readback_ticket.status == ImageReadbackStatus.Completed
                    assert readback_ticket.width == 32
                    assert readback_ticket.height == 24
                    assert readback_ticket.channel_count == 4
                    assert readback_ticket.element_type == "float16"
                    assert readback_ticket.byte_size == 32 * 24 * 4 * 2
                    readback_bytes = readback_ticket.result_bytes()
                    assert len(readback_bytes) == readback_ticket.byte_size
                    readback_values = [value[0] for value in struct.iter_unpack("<e", readback_bytes)]
                    assert all(math.isfinite(value) for value in readback_values)
                    assert any(value != 0.0 for value in readback_values)
                    readback_array = readback_ticket.result_numpy()
                    assert readback_array.shape == (24, 32, 4)
                    assert readback_array.dtype == np.float16
                    assert readback_array.flags.c_contiguous
                    assert not readback_array.flags.writeable
                    assert readback_array.tobytes() == readback_bytes
                    assert cancelled_readback_ticket.status == ImageReadbackStatus.Cancelled
                    readback_complete = True

                if (
                    replacement_gui_version == 0
                    and engine.get_imgui_texture_version("gpu-smoke-pinned") >= pinned_gui_version
                    and engine.get_imgui_texture_version("gpu-smoke-evictable") >= evictable_gui_version
                ):
                    first_gui_texture_id = engine.get_imgui_texture_id("gpu-smoke-evictable")
                    assert first_gui_texture_id != 0
                    replacement_pixels = bytearray(gui_pixels)
                    replacement_pixels[0] ^= 0xFF
                    replacement_gui_version = engine.submit_imgui_texture(
                        "gpu-smoke-evictable", replacement_pixels, 8, 8
                    )
                    assert replacement_gui_version > evictable_gui_version
                elif (
                    replacement_gui_version > 0
                    and imgui_budget_applied_frame is None
                    and preview_job_complete
                    and material_preview_complete
                    and mesh_preview_complete
                    and timeline_cube_preview_complete
                    and engine.get_imgui_texture_version("gpu-smoke-evictable") >= replacement_gui_version
                ):
                    assert engine.get_imgui_texture_id("gpu-smoke-evictable") != first_gui_texture_id
                    imgui_eviction_count_before_budget = engine.imgui_texture_eviction_count
                    engine.set_imgui_texture_budget_bytes(1)
                    imgui_budget_applied_frame = frames
                elif (
                    imgui_budget_applied_frame is not None
                    and frames >= imgui_budget_applied_frame + 10
                    and engine.get_imgui_texture_id("gpu-smoke-evictable") == 0
                    and engine.get_imgui_texture_id("gpu-smoke-pinned") != 0
                    and engine.imgui_texture_eviction_count > imgui_eviction_count_before_budget
                ):
                    imgui_uploads_complete = True

                submitted = engine.submitted_mesh_gpu_upload_count
                completed = engine.completed_mesh_gpu_upload_count
                texture_submitted = engine.submitted_texture_gpu_upload_count
                texture_completed = engine.completed_texture_gpu_upload_count
                uploads_complete = (
                    submitted > 0
                    and completed == submitted
                    and engine.pending_mesh_gpu_upload_count == 0
                    and texture_submitted > 0
                    and texture_completed == texture_submitted
                    and engine.pending_texture_cpu_load_count == 0
                    and engine.pending_texture_gpu_upload_count == 0
                )
                # A preview or another sampler can finish an upload before the
                # replacement binding is even requested. Check the exact asset.
                texture_record = None
                if uploads_complete and budget_applied_frame is None:
                    target = second_texture_guid if switched_texture else texture_guid
                    texture_record = next((r for r in engine.asset_runtime_records if r.guid == target), None)
                    uploads_complete = (
                        texture_record is not None and texture_record.gpu_resident_bytes > 0
                        and texture_record.gpu_version_synchronized
                    )
                if uploads_complete and preview_job_complete and not texture_cpu_release_verified:
                    texture_asset = AssetRegistry.instance().get_texture_asset(texture_guid)
                    assert texture_asset is not None
                    assert not hasattr(texture_asset, "cpu_byte_size")
                    assert texture_asset.pixel_width == 4
                    assert texture_asset.pixel_height == 2
                    assert texture_asset.pixel_depth == 1
                    assert texture_asset.mip_count > 0
                    assert texture_asset.pixel_format
                    texture_cpu_release_verified = True
                if uploads_complete and texture_cpu_release_verified and not switched_texture:
                    material.set_texture_guid("albedo_map", second_texture_guid)
                    switched_texture = True
                elif (
                    uploads_complete
                    and switched_texture
                    and texture_submitted >= 2
                    and engine.staging_buffer_reuse_count > 0
                    and not texture_reload_requested
                ):
                    texture_reload_wait_idle_count = engine.gpu_residency_snapshot["device_wait_idle_count"]
                    texture_runtime_version_before_reload = texture_record.runtime_version
                    mutated_texture = bytearray(second_texture_bytes)
                    mutated_texture[-2] ^= 0x55
                    second_texture_path.write_bytes(mutated_texture)
                    engine.reload_texture(str(second_texture_path))
                    assert (
                        engine.gpu_residency_snapshot["device_wait_idle_count"]
                        == texture_reload_wait_idle_count
                    )
                    texture_reload_requested = True
                elif (
                    uploads_complete
                    and switched_texture
                    and texture_reload_requested
                    and texture_submitted >= 3
                    and texture_record is not None
                    and texture_record.runtime_version > texture_runtime_version_before_reload
                    and engine.staging_buffer_reuse_count > 0
                    and material_preview_complete
                    and mesh_preview_complete
                    and budget_applied_frame is None
                ):
                    eviction_count_before_budget = engine.texture_gpu_eviction_count
                    cache_entries_before_budget = engine.texture_gpu_cache_entry_count
                    resident_bytes_before_budget = engine.texture_gpu_resident_bytes
                    mesh_eviction_count_before_budget = engine.mesh_gpu_eviction_count
                    mesh_cache_entries_before_budget = engine.mesh_gpu_cache_entry_count
                    mesh_resident_bytes_before_budget = engine.mesh_gpu_resident_bytes
                    scene.destroy_game_object(disposable_probe)
                    engine.set_gpu_residency_budget_bytes(1)
                    engine.set_texture_gpu_budget_bytes(1)
                    engine.set_mesh_gpu_budget_bytes(1)
                    budget_applied_frame = frames
                elif (
                    budget_applied_frame is not None
                    and frames >= budget_applied_frame + 3
                    and engine.texture_gpu_eviction_count > eviction_count_before_budget
                    and engine.texture_gpu_cache_entry_count < cache_entries_before_budget
                    and engine.mesh_gpu_eviction_count > mesh_eviction_count_before_budget
                    and engine.mesh_gpu_cache_entry_count < mesh_cache_entries_before_budget
                    and imgui_uploads_complete
                    and readback_complete
                    and material_preview_complete
                    and mesh_preview_complete
                    and texture_cpu_release_verified
                ):
                    uploads_verified = True
                    engine.exit()

            engine.set_post_draw_callback(finish_after_uploads)
            engine.set_play_mode_rendering(True)
            deadline = render_deadline(45)
            engine.run()
            engine.set_play_mode_rendering(False)
            assert uploads_verified, (
                f"Upload sequence stalled: polls={polls}, scene_frames={frames}, "
                f"switched={switched_texture}, reload={texture_reload_requested}, budget={budget_applied_frame}, "
                f"mesh={engine.completed_mesh_gpu_upload_count}/{engine.submitted_mesh_gpu_upload_count}, "
                f"texture={engine.completed_texture_gpu_upload_count}/{engine.submitted_texture_gpu_upload_count}, "
                f"cpu_pending={engine.pending_texture_cpu_load_count}, gpu_pending={engine.pending_texture_gpu_upload_count}, "
                f"previews={(preview_job_complete, material_preview_complete, mesh_preview_complete, timeline_cube_preview_complete)}, "
                f"readback={readback_complete}, imgui={imgui_uploads_complete}"
            )
            print(f"GPU upload sequence completed after {frames} Scene frames and {polls} callbacks", flush=True)

            # Shader hot reload is a resource transaction, not a draw callback.
            # Exercise it after the frame loop has reached a stable boundary so
            # the Python SRP trampoline cannot be re-entered while GPU-backed
            # material objects are being retired.
            # The frame loop deliberately shrinks the global GPU budget to one
            # byte and may evict this runtime material. Re-prime one live
            # program so every following reload has a concrete old generation
            # to retire.
            assert engine.refresh_material_pipeline(material)
            shader_residency = engine.gpu_residency_snapshot
            shader_reload_wait_idle_count = shader_residency["device_wait_idle_count"]
            shader_retirement_count_before_reload = shader_residency[
                "shader_hot_reload_retirement_count"
            ]
            previous_retirement_count = shader_retirement_count_before_reload
            shader_retirement_counts: list[int] = []
            for revision in range(8):
                reload_gain = 0.91 + revision * 0.01
                revision_source = hot_reload_shader_source.replace(
                    "albedo=base.rgb * ctx.color * self.base_color.rgb,",
                    f"albedo=base.rgb * ctx.color * self.base_color.rgb * {reload_gain:.2f},",
                    1,
                )
                assert revision_source != hot_reload_shader_source
                hot_reload_shader_path.write_text(
                    revision_source,
                    encoding="utf-8",
                )
                error = engine.reload_shader_runtime(
                    str(hot_reload_shader_path), "tests/gpu_reload_probe"
                )
                assert error == "", error
                assert engine.refresh_material_pipeline(material), revision
                shader_residency = engine.gpu_residency_snapshot
                shader_retirement_counts.append(
                    shader_residency["shader_hot_reload_retirement_count"]
                )
                assert (
                    shader_residency["device_wait_idle_count"]
                    == shader_reload_wait_idle_count
                )
                assert (
                    shader_residency["shader_hot_reload_retirement_count"]
                    > previous_retirement_count
                ), (revision, shader_retirement_counts, shader_residency)
                previous_retirement_count = shader_residency[
                    "shader_hot_reload_retirement_count"
                ]

            # A failed candidate must not become visible, retire the active
            # publication, or make the material disappear. This exercises the
            # same last-known-good transaction used by editor hot reload.
            invalid_source = revision_source.replace(
                "def surface(self, ctx: shader.SurfaceContext) -> shader.SurfaceData:",
                "def surface(self, ctx: shader.SurfaceContext) -> shader.SurfaceData: invalid shader syntax",
                1,
            )
            assert invalid_source != revision_source
            hot_reload_shader_path.write_text(invalid_source, encoding="utf-8")
            invalid_error = engine.reload_shader_runtime(
                str(hot_reload_shader_path), "tests/gpu_reload_probe"
            )
            assert invalid_error, "invalid shader candidate was unexpectedly published"
            invalid_residency = engine.gpu_residency_snapshot
            assert (
                invalid_residency["shader_hot_reload_retirement_count"]
                == previous_retirement_count
            ), invalid_residency
            assert (
                invalid_residency["device_wait_idle_count"]
                == shader_reload_wait_idle_count
            ), invalid_residency
            assert engine.refresh_material_pipeline(material)

            # Recover from the rejected candidate with one more valid revision.
            recovery_source = revision_source.replace(
                f"self.base_color.rgb * {reload_gain:.2f},",
                "self.base_color.rgb * 1.03,",
                1,
            )
            assert recovery_source != revision_source
            hot_reload_shader_path.write_text(recovery_source, encoding="utf-8")
            recovery_error = engine.reload_shader_runtime(
                str(hot_reload_shader_path), "tests/gpu_reload_probe"
            )
            assert recovery_error == "", recovery_error
            assert engine.refresh_material_pipeline(material)
            recovery_residency = engine.gpu_residency_snapshot
            assert (
                recovery_residency["shader_hot_reload_retirement_count"]
                > previous_retirement_count
            ), recovery_residency
            assert (
                recovery_residency["device_wait_idle_count"]
                == shader_reload_wait_idle_count
            ), recovery_residency
            shader_reload_requested = True

            # The final shader revisions publish asynchronous transfer work
            # after the draw loop has stopped. Poll normal completion instead
            # of using a device-wide idle wait, then require every ticket to
            # retire before evaluating residency.
            transfer_deadline = monotonic() + 5
            while True:
                engine.poll_gpu_completions()
                if engine.gpu_residency_snapshot["pending_gpu_transfer_count"] == 0:
                    break
                if monotonic() >= transfer_deadline:
                    raise AssertionError("Shader reload transfers did not retire within five seconds")
                sleep(0.001)

            diagnostics = (
                f"frames={frames}, submitted={engine.submitted_mesh_gpu_upload_count}, "
                f"completed={engine.completed_mesh_gpu_upload_count}, "
                f"pending={engine.pending_mesh_gpu_upload_count}, async={engine.async_mesh_gpu_upload_count}, "
                f"texture_submitted={engine.submitted_texture_gpu_upload_count}, "
                f"texture_completed={engine.completed_texture_gpu_upload_count}, "
                f"texture_cpu_pending={engine.pending_texture_cpu_load_count}, "
                f"texture_gpu_pending={engine.pending_texture_gpu_upload_count}, "
                f"texture_async={engine.async_texture_gpu_upload_count}, "
                f"staging_pool_bytes={engine.staging_pool_bytes}, "
                f"staging_pool_buffers={engine.staging_pool_buffer_count}, "
                f"staging_allocations={engine.staging_buffer_allocation_count}, "
                f"staging_reuses={engine.staging_buffer_reuse_count}, "
                f"staging_discards={engine.staging_buffer_discard_count}, "
                f"imgui_submitted={engine.submitted_imgui_texture_upload_count}, "
                f"imgui_completed={engine.completed_imgui_texture_upload_count}, "
                f"imgui_pending={engine.pending_imgui_texture_upload_count}, "
                f"imgui_pending_bytes={engine.pending_imgui_texture_upload_bytes}, "
                f"imgui_async={engine.async_imgui_texture_upload_count}, "
                f"imgui_resident={engine.imgui_texture_resident_bytes}, "
                f"imgui_budget={engine.imgui_texture_budget_bytes}, "
                f"imgui_entries={engine.imgui_texture_entry_count}, "
                f"imgui_evictions={engine.imgui_texture_eviction_count}, "
                f"preview_job_complete={preview_job_complete}, "
                f"readback_complete={readback_complete}, "
                f"material_preview_complete={material_preview_complete}, "
                f"mesh_preview_complete={mesh_preview_complete}, "
                f"pending_readbacks={engine.gpu_residency_snapshot['pending_readback_count']}, "
                f"pending_graphics={engine.gpu_residency_snapshot['pending_async_graphics_submission_count']}, "
                f"texture_gpu_resident={engine.texture_gpu_resident_bytes}, "
                f"texture_gpu_budget={engine.texture_gpu_budget_bytes}, "
                f"texture_gpu_entries={engine.texture_gpu_cache_entry_count}, "
                f"texture_gpu_retired_leases={engine.retired_texture_gpu_lease_count}, "
                f"texture_gpu_evictions={engine.texture_gpu_eviction_count}, "
                f"budget_applied_frame={budget_applied_frame}, "
                f"resident_before_budget={resident_bytes_before_budget}, "
                f"entries_before_budget={cache_entries_before_budget}"
                f", mesh_gpu_resident={engine.mesh_gpu_resident_bytes}, "
                f"mesh_gpu_budget={engine.mesh_gpu_budget_bytes}, "
                f"mesh_gpu_entries={engine.mesh_gpu_cache_entry_count}, "
                f"mesh_gpu_retired_leases={engine.retired_mesh_gpu_lease_count}, "
                f"mesh_gpu_evictions={engine.mesh_gpu_eviction_count}, "
                f"mesh_resident_before_budget={mesh_resident_bytes_before_budget}, "
                f"mesh_entries_before_budget={mesh_cache_entries_before_budget}"
            )
            assert engine.submitted_mesh_gpu_upload_count >= 3
            assert engine.completed_mesh_gpu_upload_count == engine.submitted_mesh_gpu_upload_count
            assert engine.pending_mesh_gpu_upload_count == 0
            assert engine.submitted_texture_gpu_upload_count >= 3
            assert engine.completed_texture_gpu_upload_count == engine.submitted_texture_gpu_upload_count
            assert engine.pending_texture_cpu_load_count == 0
            assert engine.pending_texture_gpu_upload_count == 0
            assert engine.staging_pool_bytes <= 64 * 1024 * 1024
            assert engine.staging_pool_buffer_count > 0
            assert engine.staging_buffer_reuse_count > 0
            assert replacement_gui_version > evictable_gui_version, diagnostics
            assert preview_job_complete, diagnostics
            assert timeline_cube_preview_complete, diagnostics
            assert material_preview_complete, diagnostics
            assert mesh_preview_complete, diagnostics
            assert readback_complete, diagnostics
            assert imgui_uploads_complete, diagnostics
            assert engine.submitted_imgui_texture_upload_count >= 3, diagnostics
            assert (
                engine.completed_imgui_texture_upload_count
                == engine.submitted_imgui_texture_upload_count
            ), diagnostics
            assert engine.pending_imgui_texture_upload_count == 0, diagnostics
            assert engine.pending_imgui_texture_upload_bytes == 0, diagnostics
            assert engine.imgui_texture_budget_bytes == 1, diagnostics
            assert engine.get_imgui_texture_id("gpu-smoke-evictable") == 0, diagnostics
            assert engine.get_imgui_texture_id("gpu-smoke-pinned") != 0, diagnostics
            assert budget_applied_frame is not None, diagnostics
            assert resident_bytes_before_budget > 0, diagnostics
            assert cache_entries_before_budget >= 4, diagnostics
            assert engine.texture_gpu_budget_bytes == 1, diagnostics
            assert engine.texture_gpu_resident_bytes > engine.texture_gpu_budget_bytes, diagnostics
            assert engine.texture_gpu_cache_entry_count < cache_entries_before_budget, diagnostics
            assert engine.texture_gpu_eviction_count > eviction_count_before_budget, diagnostics
            assert mesh_resident_bytes_before_budget > 0, diagnostics
            assert mesh_cache_entries_before_budget >= 3, diagnostics
            assert engine.mesh_gpu_budget_bytes == 1, diagnostics
            assert engine.mesh_gpu_resident_bytes > engine.mesh_gpu_budget_bytes, diagnostics
            assert engine.mesh_gpu_cache_entry_count < mesh_cache_entries_before_budget, diagnostics
            assert engine.mesh_gpu_eviction_count > mesh_eviction_count_before_budget, diagnostics
            residency = engine.gpu_residency_snapshot
            assert texture_reload_requested, diagnostics
            assert shader_reload_requested, diagnostics
            assert texture_runtime_version_before_reload > 0, diagnostics
            # The reload sites above assert immediately that texture and shader
            # publication do not introduce a device-wide wait. Other work later
            # in this broad smoke test (notably budget eviction and teardown of
            # preview resources) may legitimately advance the global counter,
            # so comparing it to an old reload-site snapshot here would assign
            # unrelated waits to hot reload.
            assert (
                residency["shader_hot_reload_retirement_count"]
                > shader_retirement_count_before_reload
            ), residency
            assert residency["pending_readback_count"] == 0, residency
            assert residency["pending_readback_bytes"] == 0, residency
            assert residency["pending_gpu_transfer_count"] == 0, residency
            assert residency["pending_async_graphics_submission_count"] == 0, residency
            assert residency["async_graphics_submission_count"] > 0, residency
            if residency["upload_timeline_enabled"]:
                assert residency["timeline_upload_publication_count"] > 0, residency
            else:
                assert residency["timeline_upload_publication_count"] == 0, residency
            assert engine.gpu_residency_budget_bytes == 1, residency
            assert residency["runtime_budget_bytes"] == 1, residency
            assert residency["editor_texture_budget_bytes"] == 1, residency
            assert residency["budget_bytes"] == 2, residency
            assert residency["allocator_allocation_bytes"] > 0, residency
            assert residency["allocator_block_bytes"] >= residency["allocator_allocation_bytes"], residency
            assert residency["allocator_allocation_count"] > 0, residency
            assert residency["device_local_allocation_bytes"] > 0, residency
            assert residency["device_local_budget_bytes"] > 0, residency
            assert residency["render_target_bytes"] > 0, residency
            assert residency["tracked_bytes"] >= residency["render_target_bytes"], residency
            assert residency["effective_allocation_bytes"] <= residency["allocator_allocation_bytes"], residency
            assert residency["over_budget_bytes"] > 0, residency
            engine.trim_gpu_residency_budget()
            runtime_records = engine.asset_runtime_records
            current_gpu_records = [
                record
                for record in runtime_records
                if record.gpu_resident_bytes > 0 or record.gpu_pending_bytes > 0
            ]
            assert current_gpu_records, runtime_records
            assert all(record.runtime_version > 0 for record in current_gpu_records), runtime_records
            assert all(record.gpu_version_synchronized for record in current_gpu_records), runtime_records
            assert all(record.stale_gpu_bytes == 0 for record in current_gpu_records), runtime_records
            shutdown_readback = frontend.request_render_target_readback(False)
            assert not shutdown_readback.done
            assert engine.schedule_texture_preview_from_memory(
                "gpu-smoke-shutdown-drain", texture_bytes, 1
            )
        finally:
            engine.cleanup()
        assert shutdown_readback is not None
        assert shutdown_readback.status == ImageReadbackStatus.Completed
        assert len(shutdown_readback.result_bytes()) == shutdown_readback.byte_size

    print("GPU upload ticket smoke test passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
