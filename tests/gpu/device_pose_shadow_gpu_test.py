"""Compare device-pose shadow casters with the same CPU-authored placement."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import infernux as inx
from infernux.core.assets import AssetManager
from infernux.lib import ConsolePanel, LightShadows, SceneManager, Vector3


def main():
    scratch = Path(__file__).resolve().parents[2] / "out" / "gpu-tests"
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="device-pose-shadow-", dir=scratch) as folder, ExitStack() as resources:
        project = Path(folder)
        for name in ("Assets", "Packages", "ProjectSettings"):
            (project / name).mkdir()
        mesh_path = project / "Assets/Quad.obj"
        mesh_path.write_text(
            "v -0.5 -0.5 0\nv 0.5 -0.5 0\nv 0.5 0.5 0\nv -0.5 0.5 0\n"
            "vn 0 0 -1\nf 1//1 3//1 2//1\nf 1//1 4//1 3//1\n", encoding="ascii")
        frontend = inx.Engine()
        native = frontend.get_native_engine()
        console = ConsolePanel()
        pipeline = inx.renderstack.DefaultForwardPipeline()
        pipeline.msaa_samples = 1
        pipeline.shadow_resolution = 1024
        failures, images = [], {}
        complete = False
        renderer = poses = None
        try:
            frontend.init_renderer(240, 180, folder)
            frontend.resize_game_render_target(240, 180)
            native.set_scene_view_visible(False)
            native.set_editor_fps_cap(240)
            native.set_editor_idle_fps(0)
            imported = AssetManager.import_asset(str(mesh_path), database=frontend.get_asset_database())
            assert imported, imported.error
            scene = SceneManager.instance().get_active_scene()
            for obj in scene.get_root_objects():
                scene.destroy_game_object(obj)
            camera = scene.create_game_object("Camera")
            camera.transform.position = Vector3(0, 0, -6)
            camera.add_component(inx.Camera).culling_mask = 1
            sun = scene.create_game_object("Sun")
            sun.transform.euler_angles = Vector3(0, 45, 0)
            light = sun.add_component(inx.Light)
            light.shadows = LightShadows.Hard
            light.intensity = 1
            material = inx.Material.create_lit()
            material.cull_mode = 0
            material.set_float("smoothness", 0)
            receiver_obj = scene.create_game_object("Receiver")
            receiver_obj.transform.local_scale = Vector3(6, 4, 1)
            receiver = receiver_obj.add_component(inx.MeshRenderer)
            receiver.set_mesh_asset_guid(imported.guid)
            receiver.set_material(0, material)
            receiver.casts_shadows = False
            # Camera-masked casters still belong to the light's shadow list.
            # Keeping the receiver list fixed makes CPU/GPU cascade fitting equal.
            for name, position in (("Static caster", (1.2, 0.8, -1.5)),
                                   ("Device caster", (-0.8, -0.3, -1.5))):
                caster = scene.create_game_object(name)
                caster.layer = 1
                caster.transform.position = Vector3(*position)
                current = caster.add_component(inx.MeshRenderer)
                current.set_mesh_asset_guid(imported.guid)
                current.set_material(0, material)
                if name == "Device caster":
                    owner, renderer = caster, current
                else:
                    caster.is_static = True
            models = np.tile(np.eye(4, dtype=np.float32).reshape(1, 16), (6, 1))
            models[:, 12] = 100
            models[2, 12:15] = (-0.8, -0.3, -1.5)
            models[4, 12:15] = (-0.8, -0.3, -1.5)
            bounds = np.tile(np.array((99, -1, -2, 0, 101, 1, -1, 0), np.float32), (8, 1))
            bounds[2] = (-1.3, -0.8, -1.5, 0, -0.3, 0.2, -1.5, 0)
            model_buffer = resources.enter_context(inx.buffer(shape=models.shape, dtype="float32", device="gpu", data=models))
            offset_models = resources.enter_context(model_buffer.view(offset=32, shape=(3, 16)))
            bound_buffer = resources.enter_context(inx.buffer(shape=bounds.shape, dtype="float32", device="gpu", data=bounds))
            visible_bounds = resources.enter_context(bound_buffer.view(offset=0, shape=(3, 8)))
            hidden_bounds = resources.enter_context(bound_buffer.view(offset=24, shape=(3, 8)))
            poses = inx.compute.PoseBuffer(model_buffer, visible_bounds, count=3)
            readback_bytes = inx.compute.statistics().readback_bytes
            frontend.set_render_pipeline(pipeline)
            native.set_game_camera_enabled(True)
            world = SceneManager.instance()._authoring_runtime_world_id
            labels = ("static_only", "cpu_reference", "device_aligned", "model_offset", "bounds_only_hidden", "bounds_only_restored")
            phase = 0
            renderer.enabled = False
            changed = native._game_screen_status(world)["accepted_sequence"]
            receipt = None
            deadline = monotonic() + 45

            def after_draw():
                nonlocal phase, changed, receipt, complete
                try:
                    native.request_full_speed_frame()
                    screen = native._game_screen_status(world)
                    if receipt is None and screen["completed_sequence"] >= changed + 8 and native.game_presentation_ready:
                        receipt = frontend.request_render_target_readback(True)
                    elif receipt is not None and receipt.done:
                        pixels = receipt.result_numpy().copy()
                        images[labels[phase]] = pixels
                        issues = [e for e in console._get_visible_log_snapshot(2000) if e["level"] in ("ERROR", "FATAL")]
                        assert not issues, issues
                        assert inx.compute.statistics().readback_bytes == readback_bytes
                        if phase == 1:
                            changed_pixels = np.any(np.abs(pixels[..., :3] - images["static_only"][..., :3]) > 0.08, axis=-1)
                            assert changed_pixels.sum() > 100, int(changed_pixels.sum())
                            print("CPU caster shadow pixels:", int(changed_pixels.sum()), flush=True)
                        elif phase in (2, 3, 5):
                            np.testing.assert_allclose(pixels, images["cpu_reference"], atol=0.005, err_msg=labels[phase])
                        elif phase == 4:
                            np.testing.assert_allclose(pixels, images["static_only"], atol=0.005, err_msg=labels[phase])
                        print("PASS", labels[phase], flush=True)
                        phase += 1
                        if phase == len(labels):
                            complete = True
                            native.exit()
                            return
                        if phase == 1:
                            renderer.enabled = True
                        elif phase == 2:
                            owner.transform.position = Vector3(100, 100, 100)
                            renderer.set_pose_buffer(poses, 2)
                        elif phase == 3:
                            poses.publish(offset_models, visible_bounds)
                        elif phase == 4:
                            poses.publish(offset_models, hidden_bounds)
                        elif phase == 5:
                            poses.publish(offset_models, visible_bounds)
                        changed = screen["accepted_sequence"]
                        receipt = None
                    if monotonic() > deadline:
                        raise AssertionError(f"Timed out waiting for shadow phase {labels[phase]}")
                except BaseException as error:
                    failures.append(error)
                    native.exit()

            native.set_post_draw_callback(after_draw)
            native.set_play_mode_rendering(True)
            native.run()
            if failures:
                raise failures[0]
            assert complete
            print("INFERNUX_DEVICE_POSE_SHADOW_OK", flush=True)
        finally:
            frontend.set_render_pipeline(None)
            pipeline.dispose()
            if renderer is not None:
                renderer.clear_pose_buffer()
            poses = None
            resources.close()
            inx.compute._release_engine_resources()
            native.cleanup()


if __name__ == "__main__":
    main()
