"""Visible progress for source and pip installation from the Plugins panel."""

from __future__ import annotations

import threading
from queue import Empty, SimpleQueue
from dataclasses import dataclass, field
from typing import Callable, Optional

from infernux.debug import Debug
from infernux.engine.i18n import t
from infernux.host.commands import CommandOwner, command_owner_scope

from .editor_modal import (
    EditorModalAction,
    begin_editor_modal,
    editor_modal_body,
    end_editor_modal,
    render_editor_modal_actions,
    render_editor_progress_modal,
)


@dataclass(slots=True)
class _PluginInstallTransaction:
    label: str
    work: Callable[[Callable[[str, float, str], None]], object]
    complete: Callable[[bool, object | None, str], None]
    owner_engine: object | None = None
    publication_database: object | None = None
    phase: str = "opening"
    stage: str = "preparing"
    progress: float | None = None
    detail: str = ""
    presented_phase: str = ""
    result: object | None = None
    history: list[str] = field(default_factory=list)
    events: SimpleQueue = field(default_factory=SimpleQueue)
    worker: threading.Thread | None = None
    worker_done: threading.Event = field(default_factory=threading.Event)
    worker_error: BaseException | None = None
    commands: CommandOwner = field(default_factory=lambda: CommandOwner("Plugin installation"))


class PluginInstallProgressService:
    """Keep one modal visible from source acquisition through preload."""

    MODAL_ID = "editor.plugin_install_progress"
    _instance: Optional["PluginInstallProgressService"] = None

    @classmethod
    def instance(cls) -> "PluginInstallProgressService":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self) -> None:
        self._transaction: Optional[_PluginInstallTransaction] = None
        self._registered_service = None
        self._blocked_message = ""

    @property
    def is_active(self) -> bool:
        return self._transaction is not None or bool(self._blocked_message)

    def reject_during_play(self, label: str) -> bool:
        from infernux.engine.play_mode import PlayModeManager

        play = PlayModeManager.instance()
        if play is None or (play.is_edit_mode and not play.is_entering):
            return False
        message = t("plugins.stop_play_first").format(operation=label)
        Debug.log_warning(message)
        if not self.is_active:
            modals = self._ensure_registered()
            self._blocked_message = message
            if not modals.activate(self.MODAL_ID, owner_id="plugins"):
                self._blocked_message = ""
        return True

    def _ensure_registered(self):
        from infernux.engine.interaction import EditorInteractionCore

        core = EditorInteractionCore.instance()
        if core is None:
            raise RuntimeError("plugin install progress requires EditorInteractionCore")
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
        )
        self._registered_service = modals
        return modals

    def begin(
        self,
        *,
        label: str,
        work: Callable[[Callable[[str, float, str], None]], object],
        complete: Callable[[bool, object | None, str], None],
        requires_edit_mode: bool = True,
    ) -> bool:
        from contextlib import nullcontext

        from infernux.engine.reload.owners import owner_for
        from infernux.engine.runtime_dispatch import ReloadableCallbackRef

        source = owner_for(work)
        completion = ReloadableCallbackRef.normalize(complete)

        def owned_work(report):
            if source is not None and not source.active:
                raise ReferenceError("Plugin operation source was retired before its worker started")
            with source.enter() if source is not None else nullcontext():
                return work(report)

        return self._begin(label=label, work=owned_work, complete=completion.invoke,
                           requires_edit_mode=requires_edit_mode)

    def _begin(
        self,
        *,
        label: str,
        work: Callable[[Callable[[str, float, str], None]], object],
        complete: Callable[[bool, object | None, str], None],
        requires_edit_mode: bool = True,
        publication_database=None,
    ) -> bool:
        if requires_edit_mode and self.reject_during_play(label):
            return True
        if self.is_active:
            return False
        modals = self._ensure_registered()
        from infernux.application import Application

        transaction = _PluginInstallTransaction(
            label=str(label),
            work=work,
            complete=complete,
            owner_engine=Application._current_engine(),
            publication_database=publication_database,
            history=[t("plugins.install_progress.preparing")],
        )
        self._transaction = transaction
        if not modals.activate(self.MODAL_ID, owner_id="plugins"):
            self._transaction = None
            return False
        return True

    def begin_package(self, *, manager, label, action, observer, release_tag=""):
        """Own package publication independently of the originating view.

        Closing or reloading the view retires only its feedback callback. An
        accepted filesystem operation still completes on the editor thread.
        """
        from infernux.engine.reload.owners import owner_for

        owner = owner_for(observer)

        def work(report):
            if action == "download":
                return manager.download_reference(label, force=True, progress=report)
            if action == "install":
                return manager.install_reference(label, progress=report)
            if action == "source":
                return manager.install_source(label, progress=report)
            if action == "update":
                return manager.download_source(label, progress=report, update=True)
            if action == "release":
                return manager.download_update(label, release_tag, progress=report)
            if action == "pip":
                return manager.install_pip(label, progress=report)
            raise ValueError(f"Unknown plugin action: {action}")

        def complete(ok, result, message):
            reference = ""
            if ok:
                try:
                    if action in {"update", "release"}:
                        result = manager.install_package(str(result["path"]), source=result["source"], update=True)
                    if manager.pending_install is not None:
                        message = t("plugins.dependencies_pending")
                        from .plugin_install_confirmation import PluginInstallConfirmationCoordinator

                        PluginInstallConfirmationCoordinator.instance().request_restart(manager)
                    else:
                        reference = str(getattr(result, "reference", ""))
                        if reference and action not in {"update", "release"}:
                            result = manager.finalize_background_install(reference)
                        message = str(getattr(result, "error", "")) or t("plugins.action_ok").format(
                            action=action, reference=reference
                        )
                except Exception as exc:
                    message = f"{type(exc).__name__}: {exc}"
                    Debug.log_error(f"Plugin {action} failed for {label}: {message}")
            if not message:
                message = t("plugins.install_progress.failed")
            if owner is None:
                observer(reference, message)
            elif owner.active:
                with owner.enter():
                    observer(reference, message)

        return self._begin(label=label, work=work, complete=complete,
                           publication_database=manager._editor_asset_database())

    def cancel(self) -> bool:
        """Only an unstarted install can be cancelled without a disk transaction.

        Workers may already be publishing package files or a Python environment.
        Keep the modal/exit barrier until their owner-thread completion runs.
        """
        if self._blocked_message:
            self._blocked_message = ""
            self._registered_service.deactivate(self.MODAL_ID)
            return True
        transaction = self._transaction
        if transaction is not None and transaction.worker is not None:
            return False
        self._transaction = None
        return True

    def shutdown(self, *, engine=None, modals=None) -> None:
        """Drain this owner's work before any services it uses are destroyed."""
        transaction = self._transaction
        if engine is not None and (transaction is None or transaction.owner_engine is not engine):
            return
        if modals is not None and self._registered_service is not modals:
            return
        if transaction is not None:
            # A pip worker can be waiting to publish .pth hooks on this thread.
            # Retire its own requests before joining; unrelated Host work stays
            # owned by its service and is not executed inside teardown.
            transaction.commands.close()
        if transaction is not None and transaction.worker is not None:
            # Forced teardown is the only blocking path. Dropping a live worker
            # would let it keep writing after the project/AssetDatabase retires.
            transaction.worker.join()
            if transaction.worker_error is not None:
                Debug.log_error(f"Plugin installation failed during shutdown: {transaction.worker_error}")
        self._transaction = None
        self._blocked_message = ""
        if self._registered_service is not None:
            self._registered_service.deactivate(self.MODAL_ID)
        self._registered_service = None

    @staticmethod
    def _apply_report(
        transaction: _PluginInstallTransaction,
        stage: str,
        progress: float,
        detail: str,
    ) -> None:
        key = f"plugins.install_progress.{stage}"
        message = t(key)
        if message == key:
            message = str(stage).replace("_", " ")
        transaction.stage = str(stage)
        transaction.progress = max(0.02, min(1.0, float(progress)))
        transaction.detail = str(detail or "").strip()
        if not transaction.history or transaction.history[-1] != message:
            transaction.history.append(message)

    @staticmethod
    def _run_worker(transaction: _PluginInstallTransaction) -> None:
        def report(stage: str, progress: float, detail: str = "") -> None:
            transaction.events.put((str(stage), float(progress), str(detail or "")))

        try:
            with command_owner_scope(transaction.commands):
                transaction.result = transaction.work(report)
        except BaseException as exc:
            transaction.worker_error = exc
        finally:
            transaction.worker_done.set()

    @staticmethod
    def _drain_reports(transaction: _PluginInstallTransaction) -> None:
        while True:
            try:
                stage, progress, detail = transaction.events.get_nowait()
            except Empty:
                return
            PluginInstallProgressService._apply_report(
                transaction,
                stage,
                progress,
                detail,
            )

    def post_present_tick(self) -> None:
        transaction = self._transaction
        if transaction is None:
            return
        covered = self._registered_service.active_modal_id != self.MODAL_ID
        if transaction.presented_phase != transaction.phase and not (covered and transaction.phase != "opening"):
            return
        try:
            if transaction.phase == "opening":
                transaction.phase = "running"
                transaction.stage = "resolve_source"
                transaction.worker = threading.Thread(
                    target=self._run_worker,
                    args=(transaction,),
                    name="InfernuxPluginInstall",
                    daemon=True,
                )
                transaction.worker.start()
                return
            if transaction.phase == "running":
                self._drain_reports(transaction)
                if not transaction.worker_done.is_set():
                    return
                if transaction.worker is not None:
                    transaction.worker.join()
                self._drain_reports(transaction)
                if transaction.worker_error is not None:
                    raise transaction.worker_error
                transaction.phase = "complete"
                transaction.stage = "complete"
                transaction.progress = 1.0
                transaction.detail = ""
                if transaction.history[-1] != t("plugins.install_progress.complete"):
                    transaction.history.append(t("plugins.install_progress.complete"))
                return
            if transaction.phase == "complete":
                # The watcher can pick up the worker's files before we publish
                # the package. Let the owner finish that write in normal frames
                # before starting the package's catalog refresh.
                database = transaction.publication_database
                if database is not None and (
                    database._watcher_import_pending or database.model_reimport_pending or database.refresh_pending
                ):
                    return
                self._finish(True, "")
        except Exception as exc:
            Debug.log_error(f"Plugin operation failed for {transaction.label}: {type(exc).__name__}: {exc}")
            if self._transaction is transaction:
                self._finish(False, f"{type(exc).__name__}: {exc}")

    def _finish(self, success: bool, message: str) -> None:
        transaction = self._transaction
        if transaction is None:
            return
        self._transaction = None
        transaction.commands.close()
        if self._registered_service is not None:
            self._registered_service.deactivate(self.MODAL_ID)
        transaction.complete(success, transaction.result, str(message or ""))

    def progress(self):
        transaction = self._transaction
        if transaction is None:
            return None
        key = f"plugins.install_progress.{transaction.stage}"
        message = t(key)
        if message == key:
            message = transaction.stage.replace("_", " ")
        return message, transaction.progress

    def render(self, ctx) -> bool:
        if self._blocked_message:
            return self._render_blocked(ctx)
        transaction = self._transaction
        if transaction is None:
            return False
        title = t("plugins.install_progress.title")
        message, progress = self.progress()
        history = "\n".join(f"• {step}" for step in transaction.history[-4:])
        if not render_editor_progress_modal(
            ctx,
            popup_id=self.MODAL_ID,
            title=title,
            semantic_id=self.MODAL_ID,
            request_open=not transaction.presented_phase,
            message=message,
            progress=progress,
            detail="\n".join(part for part in (transaction.detail, history) if part),
            status=transaction.label,
        ):
            return False
        transaction.presented_phase = transaction.phase
        return True

    def _render_blocked(self, ctx) -> bool:
        title = t("plugins.stop_play_title")
        if not begin_editor_modal(
            ctx, popup_id=f"{title}##plugin_play_blocked", title=title,
            semantic_id=self.MODAL_ID, request_open=True, width=560.0, height=200.0,
        ):
            return False
        with editor_modal_body(ctx):
            ctx.text_wrapped(self._blocked_message)

        def dismiss():
            ctx.close_current_popup()
            self.cancel()

        render_editor_modal_actions(ctx, (
            EditorModalAction(t("editor.modal.cancel"), "dismiss", dismiss, kind="primary"),
        ), semantic_prefix="plugins.play_blocked")
        end_editor_modal(ctx)
        return True


__all__ = ["PluginInstallProgressService"]
