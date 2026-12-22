"""Visible, modal Player-build asset catalog preparation.

The native asset database can scan source files on worker threads.  A Player
build must wait for that scan to publish its immutable AssetIndex, but doing a
blocking ``refresh()`` directly from the Build Settings click callback makes
the editor look dead.  This service deliberately presents a global modal
first, then advances the scan between rendered frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from infernux.debug import Debug
from infernux.engine.i18n import t

from .editor_modal import EditorModalAction, render_editor_progress_modal


@dataclass(slots=True)
class _BuildPreflightTransaction:
    complete: Callable[[bool, object, str], None]
    phase: str = "opening"
    message: str = ""
    progress: float | None = None
    presented_phase: str = ""
    catalog: object = None
    result: object = None


class BuildPreflightProgressService:
    """Own the editor-blocking catalog transaction before a Player build."""

    MODAL_ID = "editor.build_preflight"
    _instance: Optional["BuildPreflightProgressService"] = None

    @classmethod
    def instance(cls) -> "BuildPreflightProgressService":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self) -> None:
        self._transaction: Optional[_BuildPreflightTransaction] = None
        self._registered_service = None

    @property
    def is_active(self) -> bool:
        return self._transaction is not None

    def _ensure_registered(self):
        from infernux.engine.interaction import EditorInteractionCore

        core = EditorInteractionCore.instance()
        if core is None:
            raise RuntimeError("build preflight requires EditorInteractionCore")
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
        complete: Callable[[bool, object, str], None],
    ) -> bool:
        if self._transaction is not None:
            return False
        modals = self._ensure_registered()
        self._transaction = _BuildPreflightTransaction(complete=complete, message=t("build.preflight.title"))
        if not modals.activate(self.MODAL_ID, owner_id="build_settings"):
            self._transaction = None
            return False
        return True

    def cancel(self) -> None:
        transaction = self._transaction
        if transaction is None:
            return
        if transaction.catalog is not None:
            transaction.catalog.cancel()
        self._finish(False, None, "Build preparation cancelled")

    def progress(self):
        transaction = self._transaction
        return (transaction.message, transaction.progress) if transaction else None

    def post_present_tick(self) -> None:
        """Advance only a phase that was visibly presented to the user."""
        transaction = self._transaction
        if transaction is None:
            return
        if transaction.presented_phase != transaction.phase:
            if transaction.phase == "complete" and self._registered_service.active_modal_id != self.MODAL_ID:
                self._finish(True, transaction.result, "")
            return
        try:
            if transaction.phase == "opening":
                transaction.phase = "starting_scan"
                transaction.message = t("build.preflight.publish")
                return
            if transaction.phase == "starting_scan":
                from infernux.engine.resources_manager import ResourcesManager

                transaction.catalog = ResourcesManager.instance().request_player_asset_catalog()
                transaction.phase = "scanning"
                transaction.message = t("build.preflight.resources")
                return
            if transaction.phase == "scanning":
                catalog = transaction.catalog
                if not catalog.result.done():
                    if catalog.stage == "writes":
                        transaction.message = t("build.preflight.saving")
                    elif catalog.stage == "scripts":
                        transaction.message = t("build.preflight.scripts")
                    else:
                        transaction.message = t("build.preflight.resources")
                    return
                transaction.result = catalog.result.result()
                transaction.phase = "complete"
                transaction.message = t("build.preflight.ready")
                transaction.progress = 1.0
                return
            if transaction.phase == "complete":
                self._finish(True, transaction.result, "")
        except Exception as exc:
            Debug.log_error(f"Player build preparation failed: {exc}")
            self._finish(False, None, str(exc))

    def _finish(self, ok: bool, result: object, message: str) -> None:
        transaction = self._transaction
        if transaction is None:
            return
        self._transaction = None
        if self._registered_service is not None:
            self._registered_service.deactivate(self.MODAL_ID)
        transaction.complete(bool(ok), result, str(message or ""))

    def render(self, ctx) -> bool:
        transaction = self._transaction
        if transaction is None:
            return False
        if not render_editor_progress_modal(
            ctx, semantic_id=self.MODAL_ID, request_open=not transaction.presented_phase,
            message=transaction.message, progress=transaction.progress,
            popup_id=self.MODAL_ID, title=t("build.preflight.title"),
            actions=(EditorModalAction(
                t("build.cancel"), "cancel", self.cancel, enabled=transaction.phase != "complete", kind="ghost",
            ),),
        ):
            return False
        transaction.presented_phase = transaction.phase
        return True


__all__ = ["BuildPreflightProgressService"]
