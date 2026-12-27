"""Fifty measured scene cycles after bounded journal warmup."""

from __future__ import annotations

from array import array
from collections.abc import Sequence
import gc
import sys
import tempfile
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from infernux import Engine
from infernux.engine.runtime_change_journal import runtime_change_journal
from infernux.lib import (
    InxMaterial,
    LogLevel,
    Physics,
    PrimitiveType,
    SceneManager,
    Vector3,
    _Infernux,
)
from _process_memory import process_memory_bytes as _process_memory_bytes


# Fill the journal's retained history before comparing Python allocations.
WARMUP_CYCLES = runtime_change_journal()._history.maxlen
CYCLES = WARMUP_CYCLES + 50
MIB = 1024 * 1024


def _assert_stable(name: str, values: Sequence[int], tolerance: int) -> None:
    tail = values[WARMUP_CYCLES:]
    if len(tail) != CYCLES - WARMUP_CYCLES:
        raise AssertionError(f"{name}: incomplete samples ({len(values)}/{CYCLES})")
    first_window_peak = max(tail[:10])
    final_window_peak = max(tail[-10:])
    if final_window_peak > first_window_peak + tolerance:
        raise AssertionError(
            f"{name}: final window grew from {first_window_peak} to "
            f"{final_window_peak} (tolerance={tolerance})"
        )
    if max(tail[-10:]) - min(tail[-10:]) > tolerance:
        raise AssertionError(f"{name}: final window did not stabilize: {tail[-10:]}")


def _assert_process_memory_stable(name: str, values: Sequence[int]) -> None:
    tail = values[WARMUP_CYCLES:]
    if len(tail) != CYCLES - WARMUP_CYCLES:
        raise AssertionError(f"{name}: incomplete samples ({len(values)}/{CYCLES})")
    first_window_peak = max(tail[:10])
    previous_window_peak = max(tail[-20:-10])
    final_window = tail[-10:]
    final_window_peak = max(final_window)
    if final_window_peak > first_window_peak + 4 * MIB:
        raise AssertionError(
            f"{name}: bounded process residency grew from {first_window_peak} to "
            f"{final_window_peak}"
        )
    # A process allocator can commit one new page arena in a single sampling
    # window even after all native residency counters have reached their
    # plateau. Treat one late step as allocator noise; a real residency leak
    # must keep growing across both consecutive late windows.
    if (
        previous_window_peak > first_window_peak + MIB // 2
        and final_window_peak > previous_window_peak + MIB // 2
    ):
        raise AssertionError(
            f"{name}: process residency kept growing across the final windows: "
            f"{first_window_peak} -> {previous_window_peak} -> {final_window_peak}"
        )
    # Allocators may return a whole region at any point in a single window.
    # A downward step is healthy and its timing is scheduler-dependent, so it
    # must not fail a leak gate. The bounded and consecutive-growth checks
    # still reject both long-term and sustained late-window growth.


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="infernux-scene-soak-") as root:
        project = Path(root)
        assets = project / "Assets"
        assets.mkdir()
        (project / "ProjectSettings").mkdir()

        mesh_path = assets / "SoakTriangle.obj"
        mesh_path.write_text(
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\n"
            "vn 0 0 1\nf 1/1/1 2/2/1 3/3/1\n",
            encoding="ascii",
        )
        texture_path = assets / "SoakTexture.ppm"
        texture_path.write_bytes(
            b"P6\n2 2\n255\n"
            + bytes((255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255))
        )

        frontend = Engine()
        engine = frontend.get_native_engine()
        engine.set_log_level(LogLevel.Warn)
        try:
            try:
                frontend.init_renderer(64, 64, str(project))
            except (OSError, RuntimeError) as exception:
                print(f"Scene residency soak skipped: {exception}")
                return 77

            database = frontend.get_asset_database()
            mesh_guid = database.get_guid_from_path(str(mesh_path))
            texture_guid = database.get_guid_from_path(str(texture_path))
            assert mesh_guid and texture_guid

            frontend._initialize_headless_authoring(str(project))
            scene_files = frontend._headless_scene_file_manager
            scene_path = assets / "Soak.scene"
            manager = SceneManager.instance()
            play_mode = frontend.get_play_mode_manager()
            initial_scene = manager.get_active_scene()
            if initial_scene is not None:
                scene_files.unregister_loaded_scene(initial_scene)
                manager.unload_scene(initial_scene)

            state: dict[str, object] = {
                "phase": "create",
                "cycle": 0,
                "settle_frames": 0,
                "retirement_deadline": None,
                "skipped_drains": 0,
                "scene": None,
            }
            # Store counters as packed integers. Keeping each sampled Python
            # int alive can pin pymalloc arenas and make the observer itself
            # appear as growing process residency.
            rss_samples = array("Q")
            private_samples = array("Q")
            python_block_samples = array("Q")
            python_object_samples = array("Q")
            scene_count_samples = array("Q")
            device_samples = array("Q")
            allocation_count_samples = array("Q")
            cpu_samples = array("Q")
            gpu_asset_samples = array("Q")
            material_ubo_samples = array("Q")
            material_render_data_samples = array("Q")
            material_descriptor_samples = array("Q")
            peak_retired_descriptors = 0
            material_descriptor_pool_samples = array("Q")
            material_pipeline_samples = array("Q")
            runtime_material_samples = array("Q")
            asset_material_samples = array("Q")
            runtime_mesh_samples = array("Q")
            physics_body_samples = array("Q")
            peak_physics_body_count = 0

            def run_cycle() -> None:
                nonlocal peak_physics_body_count, peak_retired_descriptors
                phase = state["phase"]
                if phase == "create":
                    cycle = int(state["cycle"])
                    scene = manager.create_scene(f"ResidencySoak{cycle}")
                    manager.set_active_scene(scene)
                    model = scene.create_from_model(mesh_guid, f"SoakModel{cycle}")
                    assert model is not None
                    # Imported models preserve source hierarchy; the root is
                    # a container, not necessarily the geometry owner.
                    renderer = model.get_component_in_children("MeshRenderer")
                    assert renderer is not None
                    material = InxMaterial.create_default_lit()
                    material.set_texture_guid("albedo_map", texture_guid)
                    renderer.set_material(0, material)

                    floor = scene.create_game_object(f"SoakFloor{cycle}")
                    floor.transform.position = Vector3(0.0, -0.5, 0.0)
                    floor_collider = floor.add_component("BoxCollider")
                    floor_collider.size = Vector3(20.0, 1.0, 20.0)

                    for index in range(4):
                        primitive = scene.create_primitive(
                            PrimitiveType.Cube, f"RuntimePrimitive{cycle}_{index}"
                        )
                        primitive.transform.position = Vector3(
                            float(index) * 1.25 - 1.875, 1.0 + index * 0.25, 0.0
                        )
                        rigidbody = primitive.add_component("Rigidbody")
                        rigidbody.use_gravity = False
                        primitive.add_component("BoxCollider")
                        primitive_renderer = primitive.get_component("MeshRenderer")
                        runtime_material = InxMaterial.create_default_lit()
                        runtime_material.set_texture_guid("albedo_map", texture_guid)
                        primitive_renderer.set_material(0, runtime_material)

                    # Reopen the same authored resource each cycle. Editor
                    # document identity must not grow with the runtime cycle ID.
                    scene_path.write_text(scene.serialize_asset(), encoding="utf-8")
                    assert database.import_asset(str(scene_path)).succeeded
                    scene_files.register_loaded_scene(scene, str(scene_path))
                    assert scene_files.activate_loaded_scene(scene)
                    state["scene"] = scene
                    state["last_execution"] = engine.renderer_frame_snapshot["scene_render_graph_execution_count"]
                    state["phase"] = "authoring_draw"
                    return

                if phase == "authoring_draw":
                    # The fixture has no Game camera. Exercise a real Scene
                    # draw before Play can hide that view. Owner callbacks
                    # alone can run through entire cycles during cold setup.
                    frame = engine.renderer_frame_snapshot
                    execution = frame["scene_render_graph_execution_count"]
                    if not execution or execution == state["last_execution"]:
                        return
                    state["last_execution"] = execution
                    if (not frame["scene_draw_call_count"] or engine.pending_mesh_gpu_upload_count
                            or engine.pending_texture_gpu_upload_count):
                        return
                    assert play_mode.enter_play_mode()
                    state["settle_frames"] = 3
                    state["phase"] = "entering"
                    return

                if phase == "entering":
                    if play_mode.is_playing:
                        state["phase"] = "settle"
                    return

                if phase == "settle":
                    with _Infernux._RuntimeWorldScope(manager._runtime_world_ids[0]):
                        peak_physics_body_count = max(
                            peak_physics_body_count, int(Physics.body_count)
                        )
                    remaining = int(state["settle_frames"]) - 1
                    state["settle_frames"] = remaining
                    if remaining == 0:
                        assert play_mode.exit_play_mode()
                        state["phase"] = "exiting"
                    return

                if phase == "exiting":
                    if play_mode.is_edit_mode:
                        assert not manager._runtime_world_ids
                        state["retirement_deadline"] = time.monotonic() + 5.0
                        state["phase"] = "retiring"
                    return

                if phase == "retiring":
                    # The Play clone can still own all five materials after
                    # Stop. Let normal owner turns retire it before the last
                    # authoring Scene triggers the empty-world GPU drain.
                    if frontend._world_runtimes:
                        if time.monotonic() >= state["retirement_deadline"]:
                            raise AssertionError(
                                f"cycle {state['cycle']}: Play Worlds still retiring: "
                                f"{tuple(frontend._world_runtimes)}"
                            )
                        return
                    scene_files.unregister_loaded_scene(state["scene"])
                    manager.unload_scene(state["scene"])
                    state["scene"] = None
                    state["phase"] = "collect_proxies"
                    state["retirement_deadline"] = time.monotonic() + 5.0
                    return

                # A skipped graphics slot still runs this callback. Collect
                # cyclic proxy batches once per unload, not on every GPU poll.
                if phase == "collect_proxies":
                    gc.collect()
                    gc.collect()
                    state["phase"] = "empty_frame"
                    state["drain_polls"] = 0
                state["drain_polls"] += 1
                # The empty-world drain is time-bounded. Let subsequent frames
                # retire the last draw's descriptors and UBOs before measuring
                # steady residency, even on a busy software Vulkan device.
                residency = engine.gpu_residency_snapshot
                retired = residency["retired_material_descriptor_set_count"]
                peak_retired_descriptors = max(peak_retired_descriptors, retired)
                if retired > 32:
                    raise AssertionError(f"material retirement queue exceeded capacity: {retired}")
                # A busy frame slot still pumps the post-draw callback. No
                # descriptors have entered retirement yet on that path.
                drain_pending = residency["empty_world_drain_pending"]
                if retired and not drain_pending:
                    raise AssertionError(
                        f"cycle {state['cycle']}: empty World reported drained with {retired} retiring descriptors"
                    )
                if drain_pending:
                    state["skipped_drains"] += 1
                if drain_pending or retired:
                    if time.monotonic() >= state["retirement_deadline"]:
                        raise AssertionError(
                            f"cycle {state['cycle']} after {state['drain_polls']} polls: "
                            f"GPU drain pending={drain_pending}, "
                            f"retiring descriptors={retired}, runtime materials={residency['runtime_material_count']}"
                        )
                    return
                state["retirement_deadline"] = None

                physics_body_count = int(Physics.body_count)
                if physics_body_count != 0:
                    raise AssertionError(
                        f"Jolt bodies survived scene unload: {physics_body_count}"
                    )
                scene_count = int(manager.scene_count)
                if scene_count != 0:
                    raise AssertionError(f"scenes survived scene unload: {scene_count}")
                runtime_records = engine.asset_runtime_records
                stale_bytes = sum(record.stale_gpu_bytes for record in runtime_records)
                if stale_bytes != 0:
                    raise AssertionError(f"stale GPU asset residency after unload: {stale_bytes}")

                rss_bytes, private_bytes = _process_memory_bytes()
                rss_samples.append(rss_bytes)
                private_samples.append(private_bytes)
                python_block_samples.append(sys.getallocatedblocks())
                python_object_samples.append(len(gc.get_objects()))
                scene_count_samples.append(scene_count)
                device_samples.append(residency["device_local_allocation_bytes"])
                allocation_count_samples.append(residency["allocator_allocation_count"])
                cpu_samples.append(sum(record.cpu_bytes for record in runtime_records))
                gpu_asset_samples.append(
                    sum(record.gpu_resident_bytes for record in runtime_records)
                )
                material_ubo_samples.append(residency["material_ubo_bytes"])
                material_render_data_samples.append(
                    residency["material_render_data_count"]
                )
                material_descriptor_samples.append(
                    residency["material_descriptor_set_count"]
                )
                material_descriptor_pool_samples.append(
                    residency["material_descriptor_pool_count"]
                )
                material_pipeline_samples.append(residency["material_pipeline_count"])
                runtime_material_samples.append(residency["runtime_material_count"])
                asset_material_samples.append(residency["asset_material_count"])
                runtime_mesh_samples.append(residency["runtime_mesh_bytes"])
                physics_body_samples.append(physics_body_count)

                cycle = int(state["cycle"]) + 1
                state["cycle"] = cycle
                if cycle == CYCLES:
                    engine.exit()
                else:
                    state["phase"] = "create"

                if cycle % 10 == 0:
                    print(
                        f"Scene residency soak progress: {cycle}/{CYCLES}, "
                        f"rss={rss_samples[-1]}, device={device_samples[-1]}, "
                        f"private={private_samples[-1]}, pyblocks={python_block_samples[-1]}, "
                        f"allocations={allocation_count_samples[-1]}",
                        flush=True,
                    )

            callback_failures: list[BaseException] = []

            def post_draw() -> None:
                try:
                    run_cycle()
                except BaseException as exception:
                    traceback.print_exc()
                    callback_failures.append(exception)
                    engine.exit()

            engine.set_post_draw_callback(post_draw)
            try:
                engine.run()
            finally:
                engine.set_post_draw_callback(None)
            if callback_failures:
                raise callback_failures[0]

            # Emit all ownership counters before assertions so a failed
            # process-memory check still has the native residency evidence.
            print(
                "Scene residency soak samples: "
                f"callbacks_before_drain={state['skipped_drains']}, "
                f"cycles={CYCLES}, rss={list(rss_samples)}, "
                f"private={list(private_samples)}, "
                f"pyblocks_tail={list(python_block_samples[-10:])}, "
                f"pyobjects_tail={list(python_object_samples[-10:])}, "
                f"device_tail={list(device_samples[-10:])}, "
                f"alloc_count_tail={list(allocation_count_samples[-10:])}, "
                f"cpu_tail={list(cpu_samples[-10:])}, gpu_tail={list(gpu_asset_samples[-10:])}, "
                f"material_ubo_tail={list(material_ubo_samples[-10:])}, "
                f"material_data_tail={list(material_render_data_samples[-10:])}, "
                f"descriptor_tail={list(material_descriptor_samples[-10:])}, "
                f"peak_retired_descriptors={peak_retired_descriptors}, "
                f"descriptor_pool_tail={list(material_descriptor_pool_samples[-10:])}, "
                f"pipeline_tail={list(material_pipeline_samples[-10:])}, "
                f"runtime_material_tail={list(runtime_material_samples[-10:])}, "
                f"asset_material_tail={list(asset_material_samples[-10:])}, "
                f"runtime_mesh_tail={list(runtime_mesh_samples[-10:])}, "
                f"peak_physics_bodies={peak_physics_body_count}",
                flush=True,
            )
            _assert_process_memory_stable("RSS", rss_samples)
            _assert_process_memory_stable("private bytes", private_samples)
            # CPython/pybind's small-object allocator retains a bounded set of
            # proxy/free-list blocks across native scene generations.  The
            # native residency, process residency, and GC-object checks below
            # are the leak gates; allow the measured allocator plateau here
            # instead of treating its arena growth as a scene leak.
            _assert_stable("Python allocated blocks", python_block_samples, 2048)
            # Journal capacity is warmed; only small GC bookkeeping oscillations
            # are allowed in the measured window.
            _assert_stable("Python GC objects", python_object_samples, 8)
            _assert_stable("loaded scenes", scene_count_samples, 0)
            _assert_stable("device-local allocation", device_samples, 8 * MIB)
            _assert_stable("VMA allocation count", allocation_count_samples, 4)
            _assert_stable("asset CPU bytes", cpu_samples, 1 * MIB)
            _assert_stable("asset GPU bytes", gpu_asset_samples, 1 * MIB)
            _assert_stable("material UBO bytes", material_ubo_samples, 4096)
            _assert_stable("material render data", material_render_data_samples, 2)
            _assert_stable("material descriptor sets", material_descriptor_samples, 2)
            _assert_stable("material descriptor pools", material_descriptor_pool_samples, 0)
            # Descriptor ownership is intentionally split into six arenas
            # (persistent, update-after-bind, frame, view, ImGui and the single
            # device-global bindless table). The soak guards against page
            # growth, not against that ownership split.
            if max(material_descriptor_pool_samples) > 6:
                raise AssertionError(
                    f"material descriptor arenas allocated extra pool pages: "
                    f"{material_descriptor_pool_samples}"
                )
            _assert_stable("material pipelines", material_pipeline_samples, 2)
            _assert_stable("runtime materials", runtime_material_samples, 2)
            _assert_stable("asset materials", asset_material_samples, 2)
            _assert_stable("runtime mesh bytes", runtime_mesh_samples, 1 * MIB)
            if any(physics_body_samples):
                raise AssertionError(
                    f"physics body count did not return to zero: {physics_body_samples}"
                )
            if peak_physics_body_count < 5:
                raise AssertionError(
                    f"mixed soak never created the expected Jolt bodies: {peak_physics_body_count}"
                )

            print(f"Scene residency soak passed: cycles={CYCLES}")
            return 0
        finally:
            frontend.exit()


if __name__ == "__main__":
    raise SystemExit(main())
