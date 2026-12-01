"""Tests for unified Editor activity progress widgets, restart modal, and preload view preservation."""

from __future__ import annotations

import os
from pathlib import Path

from infernux.engine.interaction import EditorInteractionCore, ModalService
from infernux.engine.ui.editor_modal import (
    PROGRESS_MODAL_HEIGHT,
    PROGRESS_MODAL_WIDTH,
    render_editor_activity_progress,
    render_editor_activity_status,
)
from infernux.engine.ui.editor_restart_dialog import (
    EditorRestartCoordinator,
    notify_editor_restart_required,
)
from infernux.engine.ui.panel_registry import PanelRegistry
from infernux.plugins.preload import PreloadManager


class _FakeGuiContext:
    def __init__(self, *, with_native_activity: bool = True) -> None:
        self.calls: list[tuple] = []
        self._buttons_to_click: set[str] = set()
        if with_native_activity:
            self.editor_activity_progress_bar = self._native_bar
            self.editor_activity_status_row = self._native_row

    def _native_bar(self, fraction: float, height: float, overlay: str) -> None:
        self.calls.append(("native_bar", fraction, height, overlay))

    def _native_row(self, status: str) -> None:
        self.calls.append(("native_row", status))

    def progress_bar(self, fraction: float, width: float, height: float, overlay: str) -> None:
        self.calls.append(("fallback_bar", fraction, width, height, overlay))

    def text_wrapped(self, text: str) -> None:
        self.calls.append(("text_wrapped", text))

    def get_dpi_scale(self) -> float:
        return 1.0

    def open_popup(self, label: str) -> None:
        self.calls.append(("open_popup", label))

    def get_main_viewport_bounds(self) -> tuple[float, float, float, float]:
        return (0.0, 0.0, 1920.0, 1080.0)

    def set_next_window_pos(self, *args) -> None:
        self.calls.append(("set_next_window_pos", *args))

    def set_next_window_size(self, w: float, h: float, cond: int) -> None:
        self.calls.append(("set_next_window_size", w, h, cond))

    def begin_popup_modal(self, label: str, flags: int) -> bool:
        self.calls.append(("begin_popup_modal", label, flags))
        return True

    def record_semantic_window(self, kind: str, title: str, semantic_id: str) -> None:
        self.calls.append(("semantic_window", kind, title, semantic_id))

    def record_semantic_item(self, kind: str, label: str, enabled: bool, semantic_id: str) -> None:
        self.calls.append(("semantic_item", kind, label, enabled, semantic_id))

    def spacing(self) -> None:
        pass

    def separator(self) -> None:
        pass

    def get_content_region_avail_height(self) -> float:
        return 60.0

    def get_content_region_avail_width(self) -> float:
        return 520.0

    def get_cursor_pos_x(self) -> float:
        return 16.0

    def get_cursor_pos_y(self) -> float:
        return 120.0

    def set_cursor_pos_x(self, x: float) -> None:
        pass

    def set_cursor_pos_y(self, y: float) -> None:
        pass

    def calc_text_width(self, text: str) -> float:
        return float(len(text) * 8)

    def same_line(self, offset: float = 0.0, spacing: float = -1.0) -> None:
        pass

    def push_style_color(self, *_args) -> None:
        pass

    def pop_style_color(self, *_args) -> None:
        pass

    def push_style_var_float(self, *_args) -> None:
        pass

    def push_style_var_vec2(self, *_args) -> None:
        pass

    def pop_style_var(self, *_args) -> None:
        pass

    def chamfer_last_item(self, *_args) -> None:
        pass

    def get_item_rect_max_x(self) -> float:
        return 100.0

    def get_item_rect_min_y(self) -> float:
        return 20.0

    def draw_triangle_filled(self, *_args) -> None:
        pass

    def button(self, label: str, callback, width: float = 0.0, height: float = 0.0) -> bool:
        self.calls.append(("button", label, width, height))
        if any(token in label for token in self._buttons_to_click):
            callback()
            return True
        return False

    def close_current_popup(self) -> None:
        self.calls.append(("close_current_popup",))

    def end_popup(self) -> None:
        self.calls.append(("end_popup",))


def test_editor_activity_progress_and_status_primitives() -> None:
    assert PROGRESS_MODAL_WIDTH == 560.0
    assert PROGRESS_MODAL_HEIGHT == 205.0

    native_ctx = _FakeGuiContext(with_native_activity=True)
    render_editor_activity_progress(native_ctx, 1.5, height=22.0, overlay="100%")
    render_editor_activity_status(native_ctx, "Reloading scripts...")
    assert ("native_bar", 1.0, 22.0, "100%") in native_ctx.calls
    assert ("native_row", "Reloading scripts...") in native_ctx.calls

    fallback_ctx = _FakeGuiContext(with_native_activity=False)
    render_editor_activity_progress(fallback_ctx, -0.25, height=22.0, overlay="0%")
    render_editor_activity_status(fallback_ctx, "Preparing...")
    assert ("fallback_bar", 0.0, -1.0, 22.0, "0%") in fallback_ctx.calls
    assert ("text_wrapped", "Preparing...") in fallback_ctx.calls


def test_editor_restart_coordinator_deduplicates_items_and_cancels(tmp_path: Path) -> None:
    modals = ModalService()
    coordinator = EditorRestartCoordinator(modals)
    assert not coordinator.is_active

    assert coordinator.request_restart(
        str(tmp_path),
        items=["core/native.pyd", "core/native.pyd", "plugins/tool"],
        reason="Native extension updated.",
    )
    assert coordinator.is_active
    assert modals.active_modal_id == EditorRestartCoordinator.MODAL_ID

    assert coordinator.request_restart(
        str(tmp_path),
        items=["plugins/tool", "plugins/extra"],
    )
    assert coordinator._items == ["core/native.pyd", "plugins/tool", "plugins/extra"]

    ctx = _FakeGuiContext()
    ctx._buttons_to_click.add("##cancel")
    assert coordinator.render(ctx)
    assert not coordinator.is_active
    assert modals.active_modal_id == ""


def test_notify_editor_restart_required_enqueues_when_interaction_core_active(
    tmp_path: Path,
) -> None:
    from infernux.engine import runtime_event_queue

    previous_core = EditorInteractionCore._instance
    EditorInteractionCore._instance = None
    try:
        assert not notify_editor_restart_required(str(tmp_path), ("_Infernux.pyd",))
        core = EditorInteractionCore()
        try:
            assert notify_editor_restart_required(
                str(tmp_path),
                ("_Infernux.pyd",),
                reason="Core C++ extension changed on disk.",
            )
            runtime_event_queue.drain()
            coordinator = EditorRestartCoordinator.instance()
            assert coordinator.is_active
            coordinator.cancel()
        finally:
            core.shutdown()
    finally:
        EditorInteractionCore._instance = previous_core


def test_preload_live_reload_preserves_open_editor_panel_views(
    tmp_path: Path,
    monkeypatch,
) -> None:
    assets_editor = tmp_path / "Assets" / "Editor"
    assets_editor.mkdir(parents=True)
    preload_script = assets_editor / "demo_panel_preload.py"
    preload_script.write_text(
        "import infernux as inx\n"
        "from infernux.engine.ui.editor_panel import EditorPanel\n"
        "from infernux.engine.ui.panel_registry import editor_panel\n\n"
        "VERSION = 1\n\n"
        "@editor_panel('Demo Preload Panel', type_id='demo.preload_panel')\n"
        "class DemoPreloadPanel(EditorPanel):\n"
        "    def on_render_content(self, ctx):\n"
        "        pass\n\n"
        "class DemoPreload(inx.InxPreload):\n"
        "    def preload(self, context):\n"
        "        self.version = VERSION\n",
        encoding="utf-8",
    )

    captured_calls: list[tuple[str, object]] = []
    monkeypatch.setattr(
        PanelRegistry,
        "capture_open_views_for_owners",
        classmethod(lambda cls, owners: (captured_calls.append(("capture", tuple(owners))) or (("demo.preload_panel", "demo.preload_panel#1"),))),
    )
    monkeypatch.setattr(
        PanelRegistry,
        "restore_reloaded_views",
        classmethod(lambda cls, views: captured_calls.append(("restore", tuple(views)))),
    )

    manager = PreloadManager(str(tmp_path), runtime=False)
    try:
        states = manager.reload_all()
        assert len(states) == 1
        assert states[0].loaded

        captured_calls.clear()
        updated_source = preload_script.read_text(encoding="utf-8").replace("VERSION = 1", "VERSION = 2")
        preload_script.write_text(updated_source, encoding="utf-8")
        stat = preload_script.stat()
        os.utime(preload_script, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000))

        reloaded = manager.reload_path(str(preload_script))
        assert len(reloaded) == 1
        assert reloaded[0].loaded
        assert any(kind == "capture" for kind, _ in captured_calls)
        assert ("restore", (("demo.preload_panel", "demo.preload_panel#1"),)) in captured_calls
    finally:
        manager.close()


def test_editor_restart_confirm_deactivates_before_callback_allowing_same_frame_dirty_prompt(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from infernux.engine.interaction import (
        CloseCoordinator,
        DocumentCapability,
        DocumentKind,
        DocumentRegistry,
    )
    from infernux.engine.ui.dirty_panel_confirmation import DirtyPanelConfirmationCoordinator
    from infernux.engine.scene_manager import SceneFileManager

    modals = ModalService()
    documents = DocumentRegistry()
    documents.create(
        DocumentKind.SCENE,
        "MainScene.scene",
        document_id="scene:main",
        revision=1,
        saved_revision=0,
        capabilities=DocumentCapability.SAVE | DocumentCapability.DISCARD,
    )

    class _SceneController:
        def discard(self, *, document_id: str) -> bool:
            assert document_id == "scene:main"
            return True

    documents.update_metadata("scene:main", controller=_SceneController())
    close_coord = CloseCoordinator(documents)
    dirty_confirm = DirtyPanelConfirmationCoordinator(close_coord, modals)
    restart_coord = EditorRestartCoordinator(modals)

    restart_triggered: list[str] = []

    class _FakeSceneManager:
        def request_close(self, *, on_confirmed):
            activated = dirty_confirm.request_exit(
                on_complete=on_confirmed,
                on_cancel=lambda: None,
            )
            assert activated, "DirtyPanelConfirmationCoordinator must activate on the same frame!"

    monkeypatch.setattr(SceneFileManager, "instance", classmethod(lambda cls: _FakeSceneManager()))
    import infernux_editor

    monkeypatch.setattr(infernux_editor, "restart_after_exit", lambda root: restart_triggered.append(root) or "tok")

    assert restart_coord.request_restart(str(tmp_path), items=["core.pyd"], reason=" Core updated ")
    assert modals.active_modal_id == EditorRestartCoordinator.MODAL_ID

    ctx = _FakeGuiContext()
    ctx._buttons_to_click.add("##confirm")
    assert restart_coord.render(ctx)

    # Confirm must have deactivated editor.restart_required before callback() activated editor.unsaved_changes
    assert not restart_coord.is_active
    assert dirty_confirm.is_active
    assert modals.active_modal_id == DirtyPanelConfirmationCoordinator.MODAL_ID

    dirty_confirm.choose_discard()
    assert restart_triggered == [str(tmp_path)]
    assert modals.active_stack == ()


def test_parent_progress_deactivation_promotes_child_restart_modal_to_root(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from infernux.engine.ui.asset_import_progress import AssetImportProgressService
    from infernux.engine.ui.plugin_reload_progress import PluginReloadProgressService

    previous_core = EditorInteractionCore._instance
    previous_import = AssetImportProgressService._instance
    previous_reload = PluginReloadProgressService._instance
    previous_restart = EditorRestartCoordinator._instance
    EditorInteractionCore._instance = None
    AssetImportProgressService._instance = None
    PluginReloadProgressService._instance = None
    EditorRestartCoordinator._instance = None

    try:
        core = EditorInteractionCore()
        try:
            restart_coord = EditorRestartCoordinator.instance()
            import_service = AssetImportProgressService.instance()
            completed_events: list[tuple[bool, str]] = []

            def _import_work() -> bool:
                # Child restart prompt triggered during asset/package import work while progress modal is active
                assert restart_coord.request_restart(
                    str(tmp_path),
                    items=["plugin_native.pyd"],
                    reason="Native package imported.",
                    owner_id="asset_inspector",
                )
                return True

            assert import_service.begin(
                title="Importing Package",
                path="Assets/demo.inxpkg",
                work=_import_work,
                is_published=lambda: True,
                complete=lambda ok, msg: completed_events.append((ok, msg)),
            )
            ctx = _FakeGuiContext()
            assert import_service.render(ctx)  # opening
            import_service.post_present_tick()  # -> importing
            assert import_service.render(ctx)  # importing presented
            import_service.post_present_tick()  # runs work() -> activates restart child -> publishing -> complete
            assert [entry.modal_id for entry in core.modals.active_stack] == [
                AssetImportProgressService.MODAL_ID,
                EditorRestartCoordinator.MODAL_ID,
            ]
            # Render top-most modal (child restart dialog) and then finish parent progress transaction:
            import_service._finish(True, "")
            assert completed_events == [(True, "")]
            # Child restart modal must be promoted to root (parent_id == ""), not deleted
            assert restart_coord.is_active
            assert [
                (entry.modal_id, entry.parent_id) for entry in core.modals.active_stack
            ] == [(EditorRestartCoordinator.MODAL_ID, "")]
            assert core.modals.active_modal_id == EditorRestartCoordinator.MODAL_ID

            restart_coord.cancel()
            assert core.modals.active_stack == ()

            # Also verify PluginReloadProgressService promotes or allows restart prompt in completion:
            reload_service = PluginReloadProgressService.instance()

            class _FakePluginManager:
                def reload(self, reference: str):
                    assert restart_coord.request_restart(
                        str(tmp_path),
                        items=[reference],
                        reason="Plugin requires editor restart.",
                    )
                    return object()

            assert reload_service.begin(
                manager=_FakePluginManager(),
                references=("studio/native-tool",),
                complete=lambda ok, _states, msg: completed_events.append((ok, msg)),
            )
            reload_tx = reload_service._transaction
            assert reload_tx is not None
            reload_tx.presented_phase = "opening"
            reload_tx.phase_started_at -= 1.0
            reload_service.post_present_tick()  # -> reloading
            reload_tx.presented_phase = "reloading"
            reload_tx.last_step_at -= 1.0
            reload_service.post_present_tick()  # -> reloads & activates child restart -> complete
            assert [entry.modal_id for entry in core.modals.active_stack] == [
                PluginReloadProgressService.MODAL_ID,
                EditorRestartCoordinator.MODAL_ID,
            ]
            reload_tx.presented_phase = "complete"
            reload_tx.phase_started_at -= 1.0
            reload_service.post_present_tick()  # -> _finish deactivates parent, promoting child

            assert not reload_service.is_active
            assert restart_coord.is_active
            assert [
                (entry.modal_id, entry.parent_id) for entry in core.modals.active_stack
            ] == [(EditorRestartCoordinator.MODAL_ID, "")]
            restart_coord.cancel()
        finally:
            core.shutdown()
    finally:
        EditorInteractionCore._instance = previous_core
        AssetImportProgressService._instance = previous_import
        PluginReloadProgressService._instance = previous_reload
        EditorRestartCoordinator._instance = previous_restart


def test_modal_service_deactivate_subtree_and_forced_clear_cancel_in_reverse_order() -> None:
    events: list[str] = []
    modals = ModalService()
    active_flags = {"root": True, "mid": True, "leaf": True}

    def _register(mid: str, parents=()):
        modals.register(
            mid,
            is_active=lambda m=mid: active_flags[m],
            render=lambda _ctx: True,
            cancel=lambda m=mid: (events.append(f"cancel:{m}"), active_flags.__setitem__(m, False))[1],
            allowed_parent_ids=parents,
        )

    _register("root")
    _register("mid", parents=("root",))
    _register("leaf", parents=("mid",))

    assert modals.activate("root")
    assert modals.activate("mid")
    assert modals.activate("leaf")
    assert modals.deactivate_subtree("mid")
    assert events == ["cancel:leaf", "cancel:mid"]
    assert [e.modal_id for e in modals.active_stack] == ["root"]

    events.clear()
    active_flags["mid"] = True
    assert modals.activate("mid")
    modals.clear(cancel=False)
    assert events == ["cancel:mid", "cancel:root"]
    assert not any(active_flags.values())
    assert modals.active_stack == ()
