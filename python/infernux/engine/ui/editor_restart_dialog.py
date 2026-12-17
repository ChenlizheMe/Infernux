"""Editor restart prompt for plugin and script reloads."""

from __future__ import annotations

from collections.abc import Callable, Iterable
import os
from typing import Optional

from infernux.engine.i18n import t
from infernux.engine.interaction import ModalService

from .editor_modal import (
    EditorModalAction,
    begin_editor_modal,
    end_editor_modal,
    editor_modal_body,
    render_editor_modal_actions,
)


class EditorRestartCoordinator:
    """Present a non-destructive 'Restart Editor' modal for core/native/preload changes."""

    MODAL_ID = "editor.restart_required"
    _instance: Optional["EditorRestartCoordinator"] = None

    def __init__(self, modal_service: ModalService) -> None:
        self._modals = modal_service
        self._project_root = ""
        self._items: list[str] = []
        self._reason = ""
        self._callback: Optional[Callable[[], None]] = None
        self._requested = False
        self._modals.register(
            self.MODAL_ID,
            is_active=lambda: self.is_active,
            render=self.render,
            cancel=self.cancel,
            allowed_parent_ids={
                "editor.plugin_reload_progress",
                "editor.plugin_install_progress",
                "editor.asset_import_progress",
                "editor.build_preflight",
            },
        )

    @classmethod
    def instance(cls) -> "EditorRestartCoordinator":
        from infernux.engine.interaction import EditorInteractionCore

        core = EditorInteractionCore.instance()
        if core is None:
            raise RuntimeError("editor restart dialog requires EditorInteractionCore")
        if cls._instance is None or cls._instance._modals is not core.modals:
            cls._instance = cls(core.modals)
        return cls._instance

    @property
    def is_active(self) -> bool:
        return self._callback is not None

    def request_restart(
        self,
        project_root: str,
        *,
        items: Iterable[str] = (),
        reason: str = "",
        owner_id: str = "reload",
    ) -> bool:
        normalized_items = list(
            dict.fromkeys(str(item).strip() for item in items if str(item).strip())
        )
        if self.is_active:
            for item in normalized_items:
                if item not in self._items:
                    self._items.append(item)
            if reason and not self._reason:
                self._reason = str(reason)
            return True
        parent = self._modals.active_modal_id
        if not self._modals.activate(self.MODAL_ID, owner_id=owner_id, parent_id=parent):
            return False

        def restart() -> None:
            from infernux.engine.scene_manager import SceneFileManager
            from infernux_editor import restart_after_exit

            SceneFileManager.instance().request_close(
                on_confirmed=lambda: restart_after_exit(project_root),
            )

        self._project_root = str(project_root or "")
        self._items = normalized_items
        self._reason = str(reason or "")
        self._callback = restart
        self._requested = True
        return True

    def render(self, ctx) -> bool:
        if not self.is_active:
            return False
        title = t("plugins.restart.title")
        request_open = self._requested
        self._requested = False
        if not begin_editor_modal(
            ctx,
            popup_id=f"{title}##editor_restart_required",
            title=title,
            semantic_id=self.MODAL_ID,
            request_open=request_open,
            width=560.0,
            height=225.0,
        ):
            return False
        with editor_modal_body(ctx):
            ctx.text_wrapped(self._reason or t("plugins.restart.message"))
            if self._items:
                ctx.spacing()
                display_items = [os.path.basename(item) or item for item in self._items[:6]]
                if len(self._items) > 6:
                    display_items.append(f"+{len(self._items) - 6}")
                ctx.text_wrapped(", ".join(display_items))
        render_editor_modal_actions(
            ctx,
            (
                EditorModalAction(
                    t("plugins.restart.later"),
                    "cancel",
                    lambda: self._cancel(ctx),
                    kind="ghost",
                ),
                EditorModalAction(
                    t("plugins.restart.now"),
                    "confirm",
                    lambda: self._confirm(ctx),
                    kind="primary",
                ),
            ),
            semantic_prefix=self.MODAL_ID,
        )
        end_editor_modal(ctx)
        return True

    def _confirm(self, ctx) -> None:
        callback = self._callback
        ctx.close_current_popup()
        self._clear()
        self._modals.deactivate(self.MODAL_ID)
        if callback is not None:
            callback()

    def _cancel(self, ctx) -> None:
        ctx.close_current_popup()
        self.cancel()

    def cancel(self) -> None:
        self._clear()
        self._modals.deactivate(self.MODAL_ID)

    def _clear(self) -> None:
        self._project_root = ""
        self._items = []
        self._reason = ""
        self._callback = None
        self._requested = False


def notify_editor_restart_required(
    project_root: str | None,
    items: Iterable[str] = (),
    *,
    reason: str = "",
    owner_id: str = "reload",
) -> bool:
    """Queue an Editor restart prompt when an interactive Editor session is active."""
    if not project_root:
        return False
    from infernux.engine.interaction import EditorInteractionCore

    core = EditorInteractionCore.instance()
    if core is None:
        return False
    from infernux.engine.runtime_event_queue import enqueue

    captured_items = tuple(str(item) for item in items if str(item).strip())

    def _present() -> None:
        if EditorInteractionCore.instance() is None:
            return
        EditorRestartCoordinator.instance().request_restart(
            str(project_root),
            items=captured_items,
            reason=reason,
            owner_id=owner_id,
        )

    enqueue(_present)
    return True


__all__ = ["EditorRestartCoordinator", "notify_editor_restart_required"]
