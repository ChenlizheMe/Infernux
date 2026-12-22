"""Editor-owned confirmation for Project asset deletion."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from typing import Optional

from infernux.debug import Debug
from infernux.engine.i18n import t
from infernux.engine.path_utils import path_key, resolved_path
from .editor_modal import (
    EditorModalAction,
    begin_editor_modal,
    end_editor_modal,
    editor_modal_body,
    render_editor_modal_actions,
)
from infernux.engine.interaction import ModalService


class ProjectDeleteConfirmationCoordinator:
    """Confirm destructive Project operations without opening an OS dialog."""

    _instance: Optional["ProjectDeleteConfirmationCoordinator"] = None
    MODAL_ID = "project.delete_assets"

    def __init__(self, modal_service: Optional[ModalService] = None) -> None:
        if modal_service is None:
            from infernux.engine.interaction import EditorInteractionCore

            core = EditorInteractionCore.instance()
            if core is None:
                raise RuntimeError(
                    "ProjectDeleteConfirmationCoordinator requires EditorInteractionCore"
                )
            modal_service = core.modals
        self._modals = modal_service
        self._paths: tuple[str, ...] = ()
        self._delete_handler: Optional[Callable[[list[str]], bool]] = None
        self._requested = False
        self._error = ""
        self._load_error = ""
        self._load_error_is_current: Optional[Callable[[], bool]] = None
        self._confirming = False
        self._modals.register(
            self.MODAL_ID,
            is_active=lambda: self.is_active,
            render=self.render,
            cancel=self.cancel,
        )

    @classmethod
    def instance(cls) -> "ProjectDeleteConfirmationCoordinator":
        from infernux.engine.interaction import EditorInteractionCore

        core = EditorInteractionCore.instance()
        if core is None:
            raise RuntimeError(
                "ProjectDeleteConfirmationCoordinator requires EditorInteractionCore"
            )
        if cls._instance is None or cls._instance._modals is not core.modals:
            if cls._instance is not None and cls._instance.is_active:
                cls._instance.cancel()
            cls._instance = cls(core.modals)
        return cls._instance

    @property
    def is_active(self) -> bool:
        return bool(self._paths)

    @property
    def paths(self) -> tuple[str, ...]:
        return self._paths

    def request(
        self,
        paths: Iterable[str],
        delete_handler: Callable[[list[str]], bool],
        *,
        load_error: str = "",
        load_error_is_current: Optional[Callable[[], bool]] = None,
    ) -> bool:
        if self.is_active or not callable(delete_handler):
            return False
        unique: list[str] = []
        seen: set[str] = set()
        for value in paths:
            path = resolved_path(str(value or ""))
            key = path_key(path)
            if not value or key in seen or not os.path.exists(path):
                continue
            seen.add(key)
            unique.append(path)
        if not unique:
            return False
        if not self._modals.activate(self.MODAL_ID, owner_id="project"):
            return False
        self._paths = tuple(unique)
        self._delete_handler = delete_handler
        self._requested = True
        self._error = ""
        self._load_error = load_error
        self._load_error_is_current = load_error_is_current
        return True

    def render(self, ctx) -> None:
        if not self.is_active:
            return

        title = t("asset.load_error_title") if self._load_error else t("project.delete_confirm_title")
        popup_id = f"{title}###project_delete_confirm"
        request_open = self._requested
        self._requested = False
        if not begin_editor_modal(
            ctx,
            popup_id=popup_id,
            title=title,
            semantic_id="project.delete.dialog",
            request_open=request_open,
        ):
            return

        if self._load_error_is_current is not None and not self._load_error_is_current():
            self._close(ctx)
            end_editor_modal(ctx)
            return
        with editor_modal_body(ctx):
            if self._load_error:
                ctx.text_wrapped(t("asset.load_error_message"))
                ctx.text_wrapped(self._load_error)
            elif len(self._paths) == 1:
                message = t("project.delete_confirm_msg").format(
                    name=os.path.basename(self._paths[0])
                )
                ctx.text_wrapped(message)
            else:
                message = t("project.delete_confirm_multi_msg").format(count=len(self._paths))
                ctx.text_wrapped(message)
            if self._error:
                ctx.spacing()
                ctx.text_wrapped(t(self._error))
        render_editor_modal_actions(
            ctx,
            [
                EditorModalAction(
                    t("editor.modal.delete"),
                    "confirm",
                    lambda: self._confirm(ctx),
                    enabled=self._history_ready() and not self._confirming,
                    kind="danger",
                ),
                EditorModalAction(t("editor.modal.cancel"), "cancel", lambda: self._cancel(ctx), kind="ghost"),
            ],
            semantic_prefix="project.delete",
        )
        end_editor_modal(ctx)

    def _confirm(self, ctx) -> None:
        if self._confirming:
            return
        if self._load_error_is_current is not None and not self._load_error_is_current():
            self._close(ctx)
            return
        if not self._history_ready():
            self._error = "project.delete_history_busy"
            return
        handler = self._delete_handler
        if handler is None:
            self._error = "project.delete_unavailable"
            return
        self._confirming = True
        try:
            deleted = bool(handler(list(self._paths)))
        except Exception as exc:
            Debug.log_error(f"Project asset deletion failed: {exc}")
            deleted = False
        finally:
            self._confirming = False
        if not deleted:
            self._error = "project.delete_failed"
            return
        self._close(ctx)

    def _cancel(self, ctx) -> None:
        ctx.close_current_popup()
        self.cancel()

    def cancel(self) -> None:
        self._paths = ()
        self._delete_handler = None
        self._requested = False
        self._error = ""
        self._load_error = ""
        self._load_error_is_current = None
        self._confirming = False
        self._modals.deactivate(self.MODAL_ID)

    @staticmethod
    def _history_ready() -> bool:
        from infernux.engine.interaction import EditorInteractionCore

        core = EditorInteractionCore.instance()
        return core is None or core.history_ready

    def _close(self, ctx) -> None:
        ctx.close_current_popup()
        self.cancel()
