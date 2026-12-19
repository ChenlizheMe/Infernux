"""Compiled-script sentinel for the multiplatform Player fixture."""

from pathlib import Path
import json
import os
import sys
from time import monotonic_ns

import infernux as inx
from infernux.lib import CameraClearFlags


@inx.jit.compile(auto_parallel=False)
def cpu_jit_probe(count):
    total = 0
    for index in range(count):
        total += (index + 1) * 3
    return total


class PlatformFixtureBootstrap(inx.InxComponent):
    """Exercise authored input, physics, rendering, LineRenderer, and Screen UI."""

    MOVE_FORCE = 24.0
    TRAIL_MAX_POINTS = 96
    TEXT_INPUT_VALUE = "输入测试中文🙂"
    PACKAGE_REFERENCE = "infernux/multiplatform_probe"
    PACKAGE_MESSAGE_PATH = "runtime/message.txt"
    PACKAGE_MESSAGE = "Package resource reached UIText on every Player target."
    MANAGED_MESSAGE_GUID = "8b7148eba8303c90b0589315c16f7cba"
    MANAGED_MESSAGE = "Cooked asset reached the package preload."
    SLANG_PROBE_SOURCE = "Assets/Kernels/platform_probe.slang"
    SLANG_PROBE_INPUT = (-4, -1, 0, 2, 5)

    def awake(self):
        self._probe = None
        self._body = None
        self._trail = None
        self._trail_points = []
        self._actions = inx.input.InputActionMap.standard_gameplay()
        self._multitouch_reported = False
        self._unity_touch_reported = False
        self._touch_cancel_reported = False
        self._text_input_requested = False
        self._keyboard_visible_reported = False
        self._keyboard_hidden_reported = False
        self._committed_text = ""
        self._text_input_button = None
        self._text_input_status = None
        self._canvas = None
        self._last_screen_view = None
        self._back_reported = False
        self._render_settings_stack = None
        self._release_acceptance = os.environ.get("_INFERNUX_FIXTURE_RELEASE_ACCEPTANCE") == "1"
        self._release_steps = 0
        self._release_capture = None
        self._slang_probe = None
        self._slang_result = None
        self._slang_started_ns = monotonic_ns()
        self._first_fixed_update = True

    def start(self):
        self._slang_phase("start")
        inx.jit.warmup(cpu_jit_probe, 7)
        cpu_result = cpu_jit_probe(7)
        if cpu_result != 84:
            raise RuntimeError(f"Platform CPU cook returned {cpu_result}, expected 84")
        inx.Debug.log(f"INFERNUX_PLATFORM_FIXTURE_CPU_COOK_READY value={cpu_result}")
        if os.environ.get("_INFERNUX_FIXTURE_LOCAL_AUTHOR_MESSAGE") != (
            "Local author package reached Player preload."
        ):
            raise RuntimeError("Local author package preload did not complete")
        managed_files = inx.AssetManager.find_assets(self.MANAGED_MESSAGE_GUID)
        if len(managed_files) != 1:
            raise RuntimeError(
                "Managed GUID query did not resolve exactly one cooked asset"
            )
        managed_message = managed_files[0].read_text().strip()
        if managed_message != self.MANAGED_MESSAGE:
            raise RuntimeError(
                f"Unexpected managed GUID payload: {managed_message!r}"
            )
        inx.Debug.log(
            "INFERNUX_PLATFORM_FIXTURE_MANAGED_GUID_READ_READY "
            f"guid={self.MANAGED_MESSAGE_GUID}"
        )
        scene = inx.SceneManager.get_active_scene()
        if scene is None:
            raise RuntimeError("Multiplatform fixture requires an active scene")

        self._probe = inx.GameObject.find("Render Probe")
        ground = inx.GameObject.find("Shadow Receiver")
        if self._probe is None or ground is None:
            raise RuntimeError("Multiplatform fixture scene objects are incomplete")
        self._release_initial_position = tuple(self._probe.transform.position)
        ground.transform.local_scale = inx.Vector3(8.0, 0.4, 64.0)
        self._probe.add_component("BoxCollider")
        self._body = self._probe.add_component("Rigidbody")
        ground.add_component("BoxCollider")

        trail_owner = scene.create_game_object("Platform Fixture Trail")
        self._trail = trail_owner.add_component("LineRenderer")
        self._trail.use_world_space = True
        self._trail.start_width = 0.06
        self._trail.end_width = 0.18
        self._trail.start_color = (0.15, 0.95, 1.0, 0.12)
        self._trail.end_color = (1.0, 0.18, 0.65, 0.95)
        self._record_trail_position(force=True)

        canvas_owner = scene.create_game_object("Platform Fixture Canvas")
        canvas = canvas_owner.add_component(inx.ui.UICanvas)
        canvas.reference_width = 1280
        canvas.reference_height = 720
        self._canvas = canvas

        marker_owner = scene.create_game_object("Platform Fixture UI Marker")
        marker_owner.set_parent(canvas_owner, world_position_stays=False)
        marker = marker_owner.add_component(inx.ui.UIImage)
        marker.set_rect(32.0, 32.0, 96.0, 24.0, 1280.0, 720.0)
        marker.color = [0.15, 0.95, 0.72, 1.0]
        marker.raycast_target = False

        text_button_owner = scene.create_game_object("Platform Fixture Text Input")
        text_button_owner.set_parent(canvas_owner, world_position_stays=False)
        self._text_input_button = text_button_owner.add_component(inx.ui.UIButton)
        self._text_input_button.align_h = inx.ui.ScreenAlignH.Center
        self._text_input_button.align_v = inx.ui.ScreenAlignV.Center
        self._text_input_button.set_rect(512.0, 260.0, 256.0, 64.0, 1280.0, 720.0)
        self._text_input_button.label = "Open keyboard"
        self._text_input_button.background_color = [0.95, 0.28, 0.12, 1.0]
        self._text_input_button.on_click.add_listener(self._begin_text_input)

        status_owner = scene.create_game_object("Platform Fixture Text Status")
        status_owner.set_parent(canvas_owner, world_position_stays=False)
        self._text_input_status = status_owner.add_component(inx.ui.UIText)
        self._text_input_status.align_h = inx.ui.ScreenAlignH.Center
        self._text_input_status.align_v = inx.ui.ScreenAlignV.Center
        self._text_input_status.set_rect(400.0, 96.0, 480.0, 56.0, 1280.0, 720.0)
        self._text_input_status.text = "Text input idle"
        self._text_input_status.font_size = 24.0
        self._text_input_status.color = [0.92, 0.95, 1.0, 1.0]

        package_message_path = inx.Application.package_path(
            self.PACKAGE_REFERENCE,
            self.PACKAGE_MESSAGE_PATH,
        )
        package_message = Path(package_message_path).read_text(encoding="utf-8").strip()
        if package_message != self.PACKAGE_MESSAGE:
            raise RuntimeError(
                f"Unexpected package resource payload: {package_message!r}"
            )
        preloaded_message = os.environ.get("_INFERNUX_FIXTURE_PACKAGE_MESSAGE", "")
        if preloaded_message != package_message:
            raise RuntimeError(
                "InxPreload did not publish the packaged resource before scene startup"
            )
        package_status_owner = scene.create_game_object(
            "Platform Fixture Package Resource"
        )
        package_status_owner.set_parent(canvas_owner, world_position_stays=False)
        package_status = package_status_owner.add_component(inx.ui.UIText)
        package_status.align_h = inx.ui.ScreenAlignH.Center
        package_status.align_v = inx.ui.ScreenAlignV.Center
        package_status.set_rect(256.0, 168.0, 768.0, 48.0, 1280.0, 720.0)
        package_status.text = package_message
        self._package_status = package_status
        package_status.font_size = 20.0
        package_status.color = [0.25, 1.0, 0.68, 1.0]
        inx.Debug.log(
            "INFERNUX_PLATFORM_FIXTURE_PACKAGE_RESOURCE_READY "
            f"value={package_message}"
        )

        inx.Debug.log("INFERNUX_PLATFORM_FIXTURE_GAMEPLAY_READY")

    def fixed_update(self, fixed_delta_time: float):
        del fixed_delta_time
        first_update = self._first_fixed_update
        if first_update:
            self._first_fixed_update = False
            self._slang_phase("fixed_update_begin")
        if self._body is None:
            raise RuntimeError("Multiplatform fixture Rigidbody is unavailable")
        horizontal, vertical = self._actions["Move"].read_value()
        if self._release_acceptance:
            self._release_steps += 1
            # The Release fixture drives normal gameplay, without a debug
            # command channel or simulation-clock overrides in the Player.
            horizontal, vertical = 0.0, float(self._release_steps <= 45)
        if horizontal != 0.0 or vertical != 0.0:
            self._body.add_force(
                inx.Vector3(
                    float(horizontal) * self.MOVE_FORCE,
                    0.0,
                    float(vertical) * self.MOVE_FORCE,
                )
            )
        if first_update:
            self._slang_phase("fixed_update_end")

    def update(self, delta_time: float):
        del delta_time
        if self._slang_result is None and inx.Application.is_player():
            self._update_resident_slang_probe()
        self._validate_camera_clear()
        self._validate_render_settings()
        self._validate_screen_state()
        self._validate_cancel_action()
        self._validate_touch_input()
        self._validate_text_input()
        self._record_trail_position()
        if self._release_acceptance:
            self._validate_release_execution()

    def _update_resident_slang_probe(self):
        if self._slang_probe is None:
            from infernux._compiler.gpu_artifact import _read_artifact

            self._slang_phase("declare")
            # The link-time value is chosen after the cooked Player starts.
            bias = monotonic_ns() & 0x3fff_ffff
            kernel = inx.compute.kernel(
                self.SLANG_PROBE_SOURCE, entry_point="platform_probe", domain="values",
                constants={"probe_bias": bias},
            )
            count = len(self.SLANG_PROBE_INPUT)
            source = inx.compute.buffer(shape=count, dtype="int32", device="gpu", data=self.SLANG_PROBE_INPUT)
            output = inx.compute.buffer(shape=count, dtype="int32", device="gpu", data=[0] * count)
            arguments = (source, output)
            # This specialization is compiled after startup, in the writable Player cache.
            artifacts = Path(inx.Application.persistent_data_path()) / "Cache/Compute/GPU"
            before = set(artifacts.glob("*.inxgpu"))
            self._slang_phase("prepare_begin")
            inx.compute.prepare(kernel, arguments)
            self._slang_phase("prepare_end")
            self._slang_phase("launch_begin")
            inx.compute.launch(kernel, arguments)
            self._slang_phase("launch_end")
            artifact_path, = set(artifacts.glob("*.inxgpu")) - before
            _, compiled = _read_artifact(artifact_path)
            expected_target = "wgsl" if sys.platform == "emscripten" else "spirv"
            if compiled.target != expected_target or not compiled.native_dispatch:
                raise RuntimeError(f"Platform Slang produced an unexpected artifact: {compiled.target}")
            self._slang_phase("readback_begin")
            self._slang_probe = (output.get_data_async(), arguments, bias, compiled.target, compiled.identity)
            self._slang_phase("readback_pending")
            return

        readback, buffers, bias, target, artifact = self._slang_probe
        if not readback.done:
            return
        self._slang_phase("receipt")
        with readback.get_data() as result:
            values = [value - bias for value in result.numpy().tolist()]
        ticket = readback.source_write_submission
        for buffer in buffers:
            buffer.close()
        self._slang_probe = None
        expected = [value * 3 for value in self.SLANG_PROBE_INPUT]
        if values != expected or ticket is None or ticket[2] <= 0:
            raise RuntimeError(f"Platform Slang GPU readback returned {values}, expected {expected}; producer={ticket}")
        self._slang_result = dict(target=target, values=values, cold_artifact=artifact, source_write=ticket)
        inx.Debug.log(
            f"INFERNUX_PLATFORM_FIXTURE_SLANG_READY target={target} value={','.join(map(str, values))} "
            f"cold_artifact={artifact} source_write={ticket}"
        )

    def _slang_phase(self, phase):
        elapsed_ms = (monotonic_ns() - self._slang_started_ns) / 1_000_000
        inx.Debug.log(f"INFERNUX_PLATFORM_FIXTURE_SLANG_PHASE phase={phase} elapsed_ms={elapsed_ms:.3f}")

    def on_destroy(self):
        if self._slang_probe is not None:
            readback, buffers, *_ = self._slang_probe
            readback.cancel()
            for buffer in buffers:
                buffer.close()

    def _validate_release_execution(self):
        if self._release_steps < 90 or self._slang_result is None:
            return
        root = Path(inx.Application.persistent_data_path())
        try:
            position = tuple(self._probe.transform.position)
            if position[2] - self._release_initial_position[2] < 0.5:
                raise RuntimeError("Release Rigidbody did not move under gameplay force")
            if position[1] < 0.0:
                raise RuntimeError("Release Rigidbody fell through the ground")
            if self._trail.position_count < 3:
                raise RuntimeError("Release LineRenderer did not record gameplay movement")
            if self._package_status.text != self.PACKAGE_MESSAGE:
                raise RuntimeError("Release package resource did not reach Screen UI")
            renderer = inx.Application.renderer_state()
            if not renderer["submission_ready"]:
                raise RuntimeError("Release renderer did not submit its game graph")
            if self._release_capture is None:
                self._release_capture = inx.Application.request_render_target_capture(
                    "game", str(root / "release-acceptance.png"))
                return
            capture = inx.Application.query_render_target_capture(self._release_capture)
            if capture["status"] in ("failed", "cancelled"):
                raise RuntimeError(f"Release capture failed: {capture}")
            if capture["status"] != "completed":
                return
            evidence = dict(
                status="passed", fixed_steps=self._release_steps,
                initial_position=self._release_initial_position, final_position=position,
                trail_points=self._trail.position_count, package_text=self._package_status.text,
                cpu_jit_result=cpu_jit_probe(7), managed_guid=self.MANAGED_MESSAGE_GUID,
                resident_slang=self._slang_result,
                renderer=renderer, capture=capture,
            )
            (root / "release-acceptance.json").write_text(
                json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
            self._release_acceptance = False
            inx.Application.quit(0)
        except Exception as error:
            (root / "release-acceptance.json").write_text(
                json.dumps(dict(status="failed", error=str(error))), encoding="utf-8")
            self._release_acceptance = False
            inx.Application.quit(1)

    def _validate_camera_clear(self):
        camera = inx.SceneManager.get_active_scene().main_camera
        for key, color in [
            ("1", (0.8, 0.2, 0.1, 1.0)),
            ("2", (0.1, 0.35, 0.7, 1.0)),
            ("3", (0.0, 0.0, 0.0, 1.0)),
        ]:
            if inx.input.Input.get_key_down(key):
                camera.clear_flags = CameraClearFlags.SolidColor
                camera.background_color = color
                inx.Debug.log("INFERNUX_CAMERA_PROBE " + key)
        if inx.input.Input.get_key_down("4"):
            camera.clear_flags = CameraClearFlags.Skybox
            inx.Debug.log("INFERNUX_CAMERA_PROBE 4")

    def _validate_render_settings(self):
        from infernux.renderstack import RenderStack
        from infernux.renderstack.forward_parameters import MSAASamples
        from infernux.renderstack.render_effect import RenderEffect
        from infernux.renderstack.render_effect_asset import RenderEffectAsset

        for key in "567890":
            if not inx.input.Input.get_key_down(key):
                continue
            camera = inx.SceneManager.get_active_scene().main_camera
            if key == "5":
                owner = inx.SceneManager.get_active_scene().create_game_object("Live RenderStack Probe")
                self._render_settings_stack = owner.add_component(RenderStack)
                self._render_settings_stack.set_pipeline_parameter("msaa_samples", MSAASamples.OFF)
                tone = RenderEffect(RenderEffectAsset("infernux.post.tonemapping", {"mode": 0, "exposure": .25}))
                self._render_settings_stack.add_effect_slot("final", tone)
                camera.clear_flags = CameraClearFlags.SolidColor
                camera.background_color = (.8, .2, .1, 1.)
            elif key == "6":
                self._render_settings_stack.set_pipeline_parameter("msaa_samples", MSAASamples.X4)
                self._render_settings_stack.get_effect("final").set_param("exposure", 2.)
            elif key == "7":
                self._render_settings_stack.effect_slots[0].enabled = False
            elif key == "8":
                self._render_settings_stack.enabled = False
                camera.clear_flags = CameraClearFlags.Skybox
            elif key == "9":
                camera.culling_mask = 0
                camera.clear_flags = CameraClearFlags.SolidColor
                camera.background_color = (.1, .35, .7, 1.)
            elif key == "0":
                camera.culling_mask = 0xffffffff
                camera.clear_flags = CameraClearFlags.Skybox
            inx.Debug.log("INFERNUX_RENDER_SETTINGS_PROBE " + key)

    def _validate_screen_state(self):
        revision = inx.Screen.revision
        width, height = inx.Screen.size
        framebuffer_width, framebuffer_height = inx.Screen.framebuffer_size
        safe = inx.Screen.safe_area
        insets = inx.Screen.safe_insets
        pixel_ratio = inx.Screen.pixel_ratio
        screen_view = (
            width,
            height,
            framebuffer_width,
            framebuffer_height,
            safe.x,
            safe.y,
            safe.width,
            safe.height,
            pixel_ratio,
        )
        if screen_view == self._last_screen_view:
            return
        if width <= 0 or height <= 0:
            raise RuntimeError("Screen logical size must be positive")
        if framebuffer_width <= 0 or framebuffer_height <= 0:
            raise RuntimeError("Screen framebuffer size must be positive")
        if pixel_ratio <= 0.0:
            raise RuntimeError("Screen pixel ratio must be positive")
        if (
            safe.x < 0
            or safe.y < 0
            or safe.width <= 0
            or safe.height <= 0
            or safe.x + safe.width > width
            or safe.y + safe.height > height
        ):
            raise RuntimeError("Screen safe area is outside the logical viewport")

        self._last_screen_view = screen_view
        inx.Debug.log(
            "INFERNUX_PLATFORM_FIXTURE_SCREEN_STATE "
            f"revision={revision} size={width}x{height} "
            f"framebuffer={framebuffer_width}x{framebuffer_height} "
            f"safe={safe.x},{safe.y},{safe.width},{safe.height} "
            f"insets={insets.left},{insets.top},{insets.right},{insets.bottom} "
            f"pixel_ratio={pixel_ratio:.6f}"
        )

    def _validate_cancel_action(self):
        if self._back_reported:
            return
        if self._actions["Cancel"].was_pressed_this_frame:
            self._back_reported = True
            inx.Debug.log("INFERNUX_PLATFORM_FIXTURE_BACK_READY")

    def _begin_text_input(self):
        inx.Debug.log("INFERNUX_PLATFORM_FIXTURE_TEXT_INPUT_ENTRY")
        if self._text_input_requested:
            return
        accepted = inx.input.Input.begin_text_input()
        inx.Debug.log(
            "INFERNUX_PLATFORM_FIXTURE_TEXT_INPUT_REQUEST "
            f"accepted={accepted} active={inx.input.Input.is_text_input_active()}"
        )
        if not accepted:
            raise RuntimeError("Platform text input service rejected the request")
        self._text_input_requested = True
        self._text_input_button.label = "Keyboard active"
        self._text_input_status.text = "Waiting for committed text"
        inx.Debug.log("INFERNUX_PLATFORM_FIXTURE_UI_CLICK_READY")

    def _validate_text_input(self):
        if not self._text_input_requested:
            return

        keyboard_inset = inx.Screen.keyboard_inset
        if (
            keyboard_inset is not None
            and keyboard_inset > 0
            and not self._keyboard_visible_reported
        ):
            self._keyboard_visible_reported = True
            inx.Debug.log(
                "INFERNUX_PLATFORM_FIXTURE_IME_VISIBLE "
                f"inset={keyboard_inset}"
            )

        committed = inx.input.Input.input_string
        if committed:
            self._committed_text += committed
            self._text_input_status.text = self._committed_text
            if self._committed_text == self.TEXT_INPUT_VALUE:
                if not self._keyboard_visible_reported:
                    raise RuntimeError("Text committed before Android IME inset was visible")
                inx.Debug.log(
                    "INFERNUX_PLATFORM_FIXTURE_TEXT_COMMITTED "
                    f"value={self._committed_text}"
                )
                inx.input.Input.end_text_input()
            elif not self.TEXT_INPUT_VALUE.startswith(self._committed_text):
                raise RuntimeError(
                    f"Unexpected committed text: {self._committed_text!r}"
                )

        if (
            self._committed_text == self.TEXT_INPUT_VALUE
            and keyboard_inset == 0
            and not self._keyboard_hidden_reported
        ):
            self._keyboard_hidden_reported = True
            self._text_input_button.label = "Keyboard verified"
            inx.Debug.log("INFERNUX_PLATFORM_FIXTURE_IME_HIDDEN")

    def _validate_touch_input(self):
        touches = inx.input.Input.touches
        if inx.input.Input.touch_count != len(touches):
            raise RuntimeError("Input.touch_count disagrees with Input.touches")

        for index, touch in enumerate(touches):
            if self._multitouch_reported and touch.phase in (
                inx.input.TouchPhase.BEGAN,
                inx.input.TouchPhase.ENDED,
            ):
                width, height = inx.Screen.size
                pixel_x = float(touch.normalized_position[0]) * width
                pixel_y = (1.0 - float(touch.normalized_position[1])) * height
                scale_x, scale_y, _ = self._canvas.compute_scale(width, height)
                canvas_x = pixel_x / scale_x
                canvas_y = pixel_y / scale_y
                hit = self._canvas.raycast(canvas_x, canvas_y)
                target_object = getattr(hit, "game_object", None)
                target = getattr(target_object, "name", "none")
                button_rect = self._text_input_button.get_rect(
                    *self._canvas.compute_logical_size(width, height)
                )
                inx.Debug.log(
                    "INFERNUX_PLATFORM_FIXTURE_TOUCH_HIT "
                    f"phase={touch.phase.value} finger={touch.finger_id} "
                    f"pixel={pixel_x:.1f},{pixel_y:.1f} "
                    f"canvas={canvas_x:.1f},{canvas_y:.1f} "
                    f"target={target} button_rect={button_rect}"
                )
            indexed = inx.input.Input.get_touch(index)
            if (
                indexed.touch_id != touch.touch_id
                or indexed.finger_id != touch.finger_id
                or indexed.phase is not touch.phase
            ):
                raise RuntimeError("Input.get_touch(index) disagrees with Input.touches")
            if (
                not self._unity_touch_reported
                and touch.phase is inx.input.TouchPhase.MOVED
                and touch.delta_time > 0.0
            ):
                self._unity_touch_reported = True
                inx.Debug.log(
                    "INFERNUX_PLATFORM_FIXTURE_UNITY_TOUCH_READY "
                    f"count={inx.input.Input.touch_count} finger={touch.finger_id} "
                    f"delta_time={touch.delta_time:.6f} pressure={touch.pressure:.3f}"
                )
            if (
                not self._touch_cancel_reported
                and touch.phase is inx.input.TouchPhase.CANCELED
            ):
                self._touch_cancel_reported = True
                inx.Debug.log(
                    "INFERNUX_PLATFORM_FIXTURE_TOUCH_CANCELED "
                    f"finger={touch.finger_id}"
                )

        if len(touches) >= 2 and not self._multitouch_reported:
            self._multitouch_reported = True
            inx.Debug.log(
                "INFERNUX_PLATFORM_FIXTURE_MULTITOUCH_READY "
                f"count={inx.input.Input.touch_count}"
            )

    def _record_trail_position(self, *, force: bool = False):
        if self._probe is None or self._trail is None:
            return
        position = self._probe.transform.position
        point = (float(position.x), float(position.y), float(position.z))
        if not force and self._trail_points:
            previous = self._trail_points[-1]
            distance_squared = sum(
                (point[index] - previous[index]) ** 2 for index in range(3)
            )
            if distance_squared < 0.0025:
                return
        self._trail_points.append(point)
        if len(self._trail_points) > self.TRAIL_MAX_POINTS:
            self._trail_points = self._trail_points[-self.TRAIL_MAX_POINTS :]
        visible = self._trail_points
        if len(visible) == 1:
            visible = [visible[0], visible[0]]
        self._trail.set_positions(visible)
