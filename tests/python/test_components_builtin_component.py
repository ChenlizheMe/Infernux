"""Tests for infernux.components.builtin_component — CppProperty, BuiltinComponent (real C++ backend)."""

from __future__ import annotations

from enum import IntEnum

import pytest

from infernux.components.builtin_component import BuiltinComponent, CppProperty
from infernux.components.fields import FieldType
import infernux.lib as lib


# ── Test helpers ──


class DemoEnum(IntEnum):
    A = 1
    B = 2


class DemoCpp:
    """Minimal stand-in for a C++ component (needed for CppProperty __set_name__)."""

    def __init__(self):
        self.component_id = 42
        self._runtime_world_id = 0
        self._preparation_ready = True
        self.execution_order = 0
        self.enabled = True
        self.mode = 2
        self.raw = 11
        self.locked = 5
        self.intensity = 1.0


class DemoBuiltin(BuiltinComponent):
    _cpp_type_name = "DemoBuiltin"

    mode = CppProperty("mode", FieldType.ENUM, default=DemoEnum.A, enum_type=DemoEnum)
    raw = CppProperty("raw", FieldType.INT, default=7)
    locked = CppProperty("locked", FieldType.INT, default=3, readonly=True)
    intensity = CppProperty("intensity", FieldType.FLOAT, default=1.0)


class LazyEnumBuiltin(BuiltinComponent):
    _cpp_type_name = "LazyEnumBuiltin"

    mode = CppProperty("mode", FieldType.ENUM, default=DemoEnum.A, enum_type="DemoEnum")


class TestCppPropertyReadWrite:
    def test_bound_property_read_write_and_readonly_rejection(self):
        cpp = DemoCpp()
        demo = DemoBuiltin()
        demo._cpp_component = cpp
        assert isinstance(DemoBuiltin.mode, CppProperty)
        assert DemoBuiltin.raw.metadata.name == "raw"
        assert demo.mode is DemoEnum.B and demo.raw == 11
        demo.mode, demo.raw = DemoEnum.A, 42
        assert cpp.mode == 1 and cpp.raw == 42
        assert demo.mode is DemoEnum.A and demo.raw == 42
        with pytest.raises(AttributeError):
            demo.locked = 10
        assert cpp.locked == demo.locked == 5


class TestCppPropertyEdgeCases:
    @pytest.mark.parametrize("operation", ["get", "set", "native_get"])
    def test_business_runtime_error_preserves_live_binding(self, operation):
        class BadCpp:
            component_id = 42

            @property
            def raw(self):
                raise RuntimeError("operation rejected")

            @raw.setter
            def raw(self, value):
                raise RuntimeError("operation rejected")

            @property
            def native_only(self):
                raise RuntimeError("operation rejected")

        demo = DemoBuiltin()
        demo._cpp_component = BadCpp()
        cpp = demo._cpp_component
        with pytest.raises(RuntimeError, match="operation rejected"):
            if operation == "get":
                _ = demo.raw
            elif operation == "set":
                demo.raw = 1
            else:
                _ = demo.native_only
        assert demo._require_cpp_component() is cpp

    @pytest.mark.parametrize("operation", ["get", "set"])
    @pytest.mark.parametrize("retirement", ["before", "during", "live"])
    def test_property_failure_uses_native_handle_lifetime(self, scene, operation, retirement):
        owner = scene.create_game_object("Property lifetime")
        body = owner.add_component("Rigidbody")
        handle = body.handle
        calls = []

        def fail(cpp, *args):
            calls.append(cpp.component_id)
            if retirement == "during":
                assert owner.remove_component(body)
            raise RuntimeError("operation rejected")

        descriptor = CppProperty("mass", FieldType.FLOAT, native_getter=fail, native_setter=fail)
        descriptor.__set_name__(type(body), "probe")
        if retirement == "before":
            assert owner.remove_component(body)
        expected = RuntimeError if retirement == "live" else ReferenceError
        with pytest.raises(expected):
            if operation == "get":
                descriptor.__get__(body, type(body))
            else:
                descriptor.__set__(body, 1)
        assert len(calls) == (0 if retirement == "before" else 1)
        if retirement == "live":
            assert scene.resolve_component(handle) is not None
            body.mass = 2
            assert body.mass == 2
        else:
            assert scene.resolve_component(handle) is None
            with pytest.raises(ReferenceError):
                _ = body.mass


class TestBuiltinComponent:
    def test_scene_rebuild_marks_wrapper_stale_without_clearing_pointer(self):
        class _Scene:
            structure_version = 4

            def _resolve_native_component(self, _handle, _owner):
                return None

        class _GameObject:
            id = 9
            handle = None

            def __init__(self, scene):
                self.scene = scene

        scene = _Scene()
        cpp = DemoCpp()
        demo = DemoBuiltin()
        demo._bind_cpp(cpp, _GameObject(scene))
        assert demo._get_bound_native_component() is cpp
        assert not demo._is_native_binding_stale()

        scene.structure_version += 1
        assert demo._is_native_binding_stale()
        assert demo._get_bound_native_component() is cpp
        assert demo._require_cpp_component() is cpp
        assert demo._cpp_component is cpp
        assert not demo._is_destroyed

    def test_structure_bump_does_not_unbind_cached_rigidbody_wrapper(self):
        class _Scene:
            structure_version = 4

            def _resolve_native_component(self, _handle, _owner):
                return cpp

        class _GameObject:
            id = 9
            handle = 3

            def __init__(self, scene):
                self.scene = scene

        scene = _Scene()
        cpp = DemoCpp()
        cpp.handle = 17
        demo = DemoBuiltin()
        demo._bind_cpp(cpp, _GameObject(scene))
        scene.structure_version += 1

        assert demo._require_cpp_component() is cpp
        assert not demo._is_destroyed
        assert not demo._is_native_binding_stale()

    def test_dead_handle_still_invalidates_builtin_wrapper(self):
        class _Scene:
            structure_version = 4

            def _resolve_native_component(self, _handle, _owner):
                return None

        class _GameObject:
            id = 9
            handle = 3

            def __init__(self, scene):
                self.scene = scene

        scene = _Scene()
        cpp = DemoCpp()
        cpp.handle = 17
        demo = DemoBuiltin()
        demo._bind_cpp(cpp, _GameObject(scene))
        scene.structure_version += 1

        assert demo._get_bound_native_component() is None
        assert demo._is_destroyed

    def test_wrapper_rebinds_when_native_instance_is_replaced(self):
        BuiltinComponent._wrapper_cache.clear()
        game_object = type("FakeGO", (), {"id": 1})()
        first_cpp = DemoCpp()
        first_cpp.component_id = 42
        first_cpp.handle = lib.ObjectHandle(42, 7, 2)
        first_cpp.intensity = 1.0
        wrapper = DemoBuiltin._get_or_create_wrapper(first_cpp, game_object)

        replacement = DemoCpp()
        replacement.component_id = 42
        replacement.handle = lib.ObjectHandle(42, 8, 2)
        replacement.intensity = 1.0
        fresh = DemoBuiltin._get_or_create_wrapper(replacement, game_object)

        assert fresh is not wrapper
        assert wrapper._is_destroyed
        with pytest.raises(ReferenceError):
            wrapper._require_cpp_component()
        assert fresh._get_bound_native_component() is replacement
        assert BuiltinComponent._wrapper_cache[42] is fresh
        fresh.intensity = 8.0
        assert replacement.intensity == 8.0
        assert first_cpp.intensity == 1.0

    def test_wrapper_keeps_identity_for_same_native_handle(self):
        BuiltinComponent._wrapper_cache.clear()
        game_object = type("FakeGO", (), {"id": 1})()
        first_cpp = DemoCpp()
        first_cpp.component_id = 42
        first_cpp.handle = lib.ObjectHandle(42, 7, 2)
        wrapper = DemoBuiltin._get_or_create_wrapper(first_cpp, game_object)

        same_native = DemoCpp()
        same_native.component_id = 42
        same_native.handle = lib.ObjectHandle(42, 7, 2)
        same_native.intensity = 3.0
        again = DemoBuiltin._get_or_create_wrapper(same_native, game_object)

        assert again is wrapper
        assert again._get_bound_native_component() is first_cpp

    def test_sprite_renderer_invalidation_releases_event_and_material_refs(self, callback_scope):
        import gc
        import weakref

        from infernux.components.builtin.sprite_renderer import SpriteRenderer
        from infernux.engine.interaction import (
            AssetMutationService,
            DocumentRegistry,
            SelectionService,
        )

        previous = AssetMutationService.instance()
        if previous is not None:
            previous.shutdown()
        bus = AssetMutationService(DocumentRegistry(), SelectionService())
        baseline = bus.listener_diagnostics["component_callbacks"]
        wrapper = SpriteRenderer()
        wrapper._sprite_material = object()
        wrapper._material_ready = True
        wrapper._sprite_frames = [{"name": "frame"}]
        wrapper._sprite_frames_by_id = {"frame": wrapper._sprite_frames[0]}
        wrapper._subscribe_asset_events()
        wrapper_ref = weakref.ref(wrapper)

        assert bus.listener_diagnostics["component_callbacks"] == baseline + 1

        wrapper._invalidate_native_binding()
        assert bus.listener_diagnostics["component_callbacks"] == baseline
        assert wrapper._sprite_material is None
        assert wrapper._material_ready is False
        assert wrapper._sprite_frames == []
        assert wrapper._sprite_frames_by_id == {}

        del wrapper
        gc.collect()
        assert wrapper_ref() is None
        bus.shutdown()

    @pytest.mark.parametrize("clear_cache", [False, True])
    def test_sprite_renderer_retirement_does_not_resolve_dead_native_owner(self, clear_cache, callback_scope):
        from infernux.components.builtin.sprite_renderer import SpriteRenderer
        from infernux.engine.interaction import AssetMutationService, DocumentRegistry, SelectionService

        class NativeOwner:
            _preparation_ready = True
            alive = True
            enabled = True
            execution_order = 0
            handle = object()
            game_object = None

            @property
            def component_id(self):
                if not self.alive:
                    raise RuntimeError("native component was destroyed")
                return 42

        previous = AssetMutationService.instance()
        if previous is not None:
            previous.shutdown()
        bus = AssetMutationService(DocumentRegistry(), SelectionService())
        wrapper = SpriteRenderer()
        native = NativeOwner()
        wrapper._bind_native_component(native)
        wrapper._subscribe_asset_events()
        assert bus.listener_diagnostics["component_callbacks"] == 1
        native.alive = False
        try:
            if clear_cache:
                wrapper._invalidate_native_binding()
            else:
                assert wrapper.is_valid is False
            assert wrapper._cpp_component is None
            assert wrapper._is_destroyed is True
            assert bus.listener_diagnostics["component_callbacks"] == 0
            wrapper._invalidate_native_binding()
            assert bus.listener_diagnostics["component_callbacks"] == 0
        finally:
            bus.shutdown()

    def test_native_sprite_renderer_scene_document_uses_stable_frame_id(self):
        from infernux.lib import SpriteRenderer as NativeSpriteRenderer

        renderer = NativeSpriteRenderer()
        renderer.sprite_guid = "texture-guid"
        renderer.frame_id = "0123456789abcdef0123456789abcdef"

        document = renderer.serialize_document()

        assert document["frameId"] == renderer.frame_id
        assert "frameIndex" not in document
        restored = NativeSpriteRenderer()
        assert restored.deserialize_document(document)
        assert restored.frame_id == renderer.frame_id

    def test_sprite_assignment_binds_texture_and_persisted_frame_atomically(
        self,
        engine,
        scene,
        tmp_path,
        monkeypatch,
    ):
        from infernux.components.builtin.sprite_renderer import SpriteRenderer
        from infernux.core import asset_types
        from infernux.core.assets import AssetManager

        first = asset_types.SpriteFrame(
            stable_id="1" * 32,
            name="first",
            w=32,
            h=32,
        )
        second = asset_types.SpriteFrame(
            stable_id="2" * 32,
            name="second",
            x=32,
            w=32,
            h=32,
        )
        settings = asset_types.TextureImportSettings(
            texture_type=asset_types.TextureType.SPRITE,
            sprite_frames=[first, second],
        )
        source = tmp_path / "sheet.ppm"
        source.write_bytes(b"P6\n64 32\n255\n" + b"\xff\xff\xff" * (64 * 32))
        database = engine.get_asset_database()
        monkeypatch.setattr(AssetManager, "_asset_database", database)
        imported = database.import_asset(str(source))
        assert imported.succeeded, imported.error
        try:
            assert asset_types.write_texture_import_settings(str(source), settings)
            assert database.reimport_asset(str(source))
            wrapper = scene.create_game_object("Sprite assignment").add_component(SpriteRenderer)
            wrapper.sprite = {"guid": imported.guid}
            assert wrapper.sprite == imported.guid
            assert wrapper.frame_id == first.stable_id
            assert [frame.stable_id for frame in wrapper.sprite_frames] == [first.stable_id, second.stable_id]

            wrapper.frame_id = second.stable_id
            wrapper.sprite = {"guid": imported.guid}
            assert wrapper.frame_id == second.stable_id
            wrapper.sprite = {"guid": imported.guid, "frame_id": first.stable_id}
            assert wrapper.frame_id == first.stable_id

            with pytest.raises(ValueError, match="does not belong"):
                wrapper.sprite = {"guid": imported.guid, "frame_id": "f" * 32}
            assert (wrapper.sprite, wrapper.frame_id) == (imported.guid, first.stable_id)

            wrapper.sprite = None
            assert (wrapper.sprite, wrapper.frame_id) == ("", "")
        finally:
            database.delete_asset(str(source))


class TestInxComponentSceneMutation:
    def test_prefab_instantiate_structure_bump_keeps_script_game_object(self, monkeypatch, request):
        """Ordinary scene mutations must not unbind user scripts before start().

        Prefab instantiate / activate bumps Scene.structure_version.  That
        signal is only for BuiltinComponent inspector wrappers after a Play
        rebuild, not for live InxComponents such as CoinCollisionReporter.
        """
        from infernux.components.component import InxComponent

        class CoinStartProbe(InxComponent):
            _uses_component_data_store = False

            def start(self):
                self.seen_id = int(self.game_object.id)

        class _Scene:
            structure_version = 4

            def _resolve_native_component(self, _handle, _owner):
                return cpp

        class _GameObject:
            id = 88
            handle = 9

            def __init__(self, scene):
                self.scene = scene

        scene = _Scene()
        game_object = _GameObject(scene)
        cpp = DemoCpp()
        cpp.handle = 17
        cpp.game_object = game_object
        cpp.enabled = True
        cpp.execution_order = 0

        monkeypatch.setattr(
            InxComponent,
            "_is_native_game_object_alive",
            staticmethod(lambda go: go is not None and int(getattr(go, "id", 0)) > 0),
        )

        probe = CoinStartProbe()
        request.addfinalizer(probe._invalidate_native_binding)
        probe._bind_native_component(cpp, game_object)
        scene.structure_version += 1

        assert not probe._is_native_binding_stale()
        assert probe._get_bound_native_component() is cpp
        assert not probe._is_destroyed

        probe.start()
        assert probe.seen_id == 88
        assert probe.game_object is game_object
