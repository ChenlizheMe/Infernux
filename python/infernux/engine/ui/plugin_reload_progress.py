"""Visible, frame-stepped progress for explicit plugin reloads."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from infernux.debug import Debug
from infernux.engine.i18n import t

from .editor_modal import EditorModalAction, render_editor_progress_modal


@dataclass(slots=True)
class _PluginReloadTransaction:
    manager: object
    references: tuple[str, ...]
    complete: Callable[[bool, tuple[object, ...], str], None]
    phase: str = "opening"
    message: str = ""
    progress: float | None = None
    presented_phase: str = ""
    index: int = 0
    states: list[object] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class PluginReloadProgressService:
    """Reload installed plugins between presented frames.

    A preload entry can perform meaningful startup work.  Running it directly
    inside an ImGui button callback makes the Editor appear frozen and prevents
    the user from ever seeing progress.  This service first presents a modal,
    then reloads one plugin per post-present tick.
    """

    MODAL_ID = "editor.plugin_reload_progress"
    _instance: Optional["PluginReloadProgressService"] = None

    @classmethod
    def instance(cls) -> "PluginReloadProgressService":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self) -> None:
        self._transaction: Optional[_PluginReloadTransaction] = None
        self._registered_service = None

    @property
    def is_active(self) -> bool:
        return self._transaction is not None

    def _ensure_registered(self):
        from infernux.engine.interaction import EditorInteractionCore

        core = EditorInteractionCore.instance()
        if core is None:
            raise RuntimeError("plugin reload progress requires EditorInteractionCore")
        modals = core.modals
        if self._registered_service is modals:
            return modals
        modals.register(
            self.MODAL_ID,
            is_active=lambda: self.is_active,
            render=self.render,
            cancel=self.cancel,
            progress=self.progress,
            post_present=self.post_present_tick,
            allowed_parent_ids={
                "editor.unsaved_changes",
                "editor.external_document_conflict",
            },
        )
        self._registered_service = modals
        return modals

    def begin(
        self,
        *,
        manager,
        references: tuple[str, ...],
        complete: Callable[[bool, tuple[object, ...], str], None],
    ) -> bool:
        if self._transaction is not None or not references:
            return False
        modals = self._ensure_registered()
        self._transaction = _PluginReloadTransaction(
            manager=manager,
            references=tuple(str(item) for item in references),
            complete=complete,
            message=t("plugins.reload_progress.preparing"),
        )
        if not modals.activate(self.MODAL_ID, owner_id="plugins"):
            self._transaction = None
            return False
        return True

    def cancel(self) -> None:
        self._finish(False, t("plugins.reload_progress.cancelled"))

    def progress(self):
        transaction = self._transaction
        return (transaction.message, transaction.progress) if transaction else None

    def post_present_tick(self) -> None:
        transaction = self._transaction
        if transaction is None:
            return
        covered = self._registered_service.active_modal_id != self.MODAL_ID
        if transaction.presented_phase != transaction.phase and not (covered and transaction.phase == "complete"):
            return
        try:
            if transaction.phase == "opening":
                transaction.phase = "reloading"
                transaction.progress = 0.0
                transaction.message = t("plugins.reload_progress.starting")
                return
            if transaction.phase == "reloading":
                reference = transaction.references[transaction.index]
                transaction.message = t("plugins.reload_progress.current").format(
                    reference=reference,
                    current=transaction.index + 1,
                    total=len(transaction.references),
                )
                state = transaction.manager.reload(reference)
                transaction.states.append(state)
                error = str(getattr(state, "error", "") or "")
                if error:
                    transaction.errors.append(f"{reference}: {error}")
                transaction.index += 1
                transaction.progress = transaction.index / len(transaction.references)
                if transaction.index >= len(transaction.references):
                    transaction.phase = "complete"
                    transaction.message = (
                        t("plugins.reload_progress.failed").format(count=len(transaction.errors))
                        if transaction.errors
                        else t("plugins.reload_progress.complete")
                    )
                return
            if transaction.phase == "complete":
                self._finish(not transaction.errors, "\n".join(transaction.errors))
        except Exception as exc:
            Debug.log_error(f"Plugin reload failed: {exc}")
            self._finish(False, f"{type(exc).__name__}: {exc}")

    def _finish(self, success: bool, message: str) -> None:
        transaction = self._transaction
        if transaction is None:
            return
        self._transaction = None
        if self._registered_service is not None:
            self._registered_service.deactivate(self.MODAL_ID)
        transaction.complete(bool(success), tuple(transaction.states), str(message or ""))

    def render(self, ctx) -> bool:
        transaction = self._transaction
        if transaction is None:
            return False
        title = t("plugins.reload_progress.title")
        if not render_editor_progress_modal(
            ctx, semantic_id=self.MODAL_ID, request_open=not transaction.presented_phase,
            message=transaction.message, progress=transaction.progress,
            popup_id=self.MODAL_ID, title=title,
            status=t("plugins.reload_progress.locked"), overlay=f"{transaction.index} / {len(transaction.references)}",
            actions=(EditorModalAction(
                t("plugins.reload_progress.cancel"), "cancel", self.cancel,
                enabled=transaction.phase != "complete", kind="ghost",
            ),),
        ):
            return False
        transaction.presented_phase = transaction.phase
        return True


__all__ = ["PluginReloadProgressService"]
