"""Undo command execution backed by the global action journal."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
import uuid
from typing import Callable, Optional, Union

from infernux.engine.interaction import (
    ActionOrigin,
    ContextRestoreStatus,
    EditorActionJournal,
    EditorContextSnapshot,
    JournalEntry,
)
from infernux.engine.undo._base import UndoCommand
from infernux.engine.undo._helpers import (
    _bump_inspector_values,
    _inspector_snapshot_revision,
)


@dataclass(slots=True)
class _PendingReplay:
    direction: str
    entry: JournalEntry
    stage: str = "prepare"


class UndoManager:
    """Execute and replay editor actions through one chronological cursor."""

    MAX_STACK_DEPTH: int = 200
    _instance: Optional["UndoManager"] = None

    def __init__(self, journal: Optional[EditorActionJournal] = None) -> None:
        self._journal = journal or EditorActionJournal(self.MAX_STACK_DEPTH)
        self._scene_history = self._journal.scene_history
        self._edit_journal: Optional[EditorActionJournal] = None
        self._play_mode_session_active: bool = False
        self._play_mode_session_explicit: bool = False
        self._syncing_play_mode_session: bool = False
        self._is_replay_executing: bool = False
        self._auto_record_suppressed: bool = False
        self._active_transactions: list = []
        self._active_execution_frames: list[list[UndoCommand]] = []
        self._enabled: bool = True
        self._suppress_property_recording: bool = False
        self._on_state_changed: Optional[Callable[[], None]] = None
        self._context_provider: Optional[Callable[[], EditorContextSnapshot]] = None
        self._context_restorer: Optional[
            Callable[
                [EditorContextSnapshot, str],
                Union[ContextRestoreStatus, bool, None],
            ]
        ] = None
        self._pending_replay: Optional[_PendingReplay] = None
        self._user_action_depth = 0
        self._user_action_id = ""
        self._user_action_description = ""
        self._user_action_origin = ActionOrigin.USER
        self._user_action_command_id = ""
        self._user_action_before_context: Optional[EditorContextSnapshot] = None
        self._user_action_scene_epochs: tuple[tuple[str, int], ...] = ()
        UndoManager._instance = self

    @classmethod
    def instance(cls) -> Optional["UndoManager"]:
        return cls._instance

    @property
    def action_journal(self) -> EditorActionJournal:
        self._sync_play_mode_session()
        return self._journal

    @property
    def edit_action_journal(self) -> EditorActionJournal:
        return self._edit_journal if self._edit_journal is not None else self._journal

    @property
    def is_play_mode_session_active(self) -> bool:
        self._sync_play_mode_session()
        return self._play_mode_session_active

    def _enter_play_ledger(self, *, explicit: bool) -> None:
        if self._play_mode_session_active:
            if explicit:
                self._play_mode_session_explicit = True
            return

        if self._pending_replay is not None:
            try:
                self.process_pending_replay()
            except RuntimeError as exc:
                from infernux.debug import Debug

                Debug.log_suppressed("UndoManager._enter_play_ledger.pending_replay", exc)
                self._pending_replay = None

        try:
            from infernux.engine.interaction import ContinuousEditService
        except ImportError:
            ContinuousEditService = None  # type: ignore[assignment]
        if ContinuousEditService is not None:
            ContinuousEditService.instance().commit_all()

        try:
            from infernux.engine.interaction.previews import close_editor_previews
        except ImportError:
            close_editor_previews = None  # type: ignore[assignment]
        if close_editor_previews is not None:
            close_editor_previews()

        if self._user_action_depth > 0:
            self._user_action_depth = 0
            self._finish_user_action()

        self._edit_journal = self._journal
        self._journal = EditorActionJournal(self.MAX_STACK_DEPTH, scene_history=self._scene_history)
        self._play_mode_session_active = True
        self._play_mode_session_explicit = bool(explicit)
        self._fire_state_changed()

    def begin_play_mode_session(self) -> None:
        """Commit active Edit gestures and route Play edits to an isolated ledger.

        Edit-mode Undo and Redo entries remain frozen on ``_edit_journal`` so
        Play-mode mutations never truncate Edit-mode's Redo stack.
        """
        self._enter_play_ledger(explicit=True)

    def end_play_mode_session(self) -> None:
        """Discard temporary Play-mode Undo history and restore Edit-mode ledger."""
        if not self._play_mode_session_active:
            return

        self._pending_replay = None
        self._user_action_depth = 0
        self._user_action_id = ""
        self._user_action_description = ""
        self._user_action_origin = ActionOrigin.USER
        self._user_action_command_id = ""
        self._user_action_before_context = None

        try:
            from infernux.engine.interaction import ContinuousEditService
        except ImportError:
            ContinuousEditService = None  # type: ignore[assignment]
        if ContinuousEditService is not None:
            ContinuousEditService.instance().clear(commit=False)

        was_explicit = self._play_mode_session_explicit
        play_journal = self._journal
        edit_journal = self._edit_journal
        if edit_journal is not None:
            self._journal = edit_journal
            self._edit_journal = None
        self._play_mode_session_active = False
        self._play_mode_session_explicit = False

        if not was_explicit and edit_journal is not None and not edit_journal.can_redo:
            preserved_global = [
                entry
                for entry in play_journal.applied_entries()
                if int(entry.runtime_world_id or 0) == 0
            ]
            if preserved_global:
                preserved_ids = {id(entry) for entry in preserved_global}
                play_journal._entries = [
                    entry
                    for entry in play_journal._entries
                    if id(entry) not in preserved_ids
                ]
                play_journal._cursor = min(play_journal._cursor, len(play_journal._entries))
                for entry in preserved_global:
                    edit_journal.record(
                        entry.action,
                        before_context=entry.before_context,
                        after_context=entry.after_context,
                        origin=entry.origin,
                        transaction_id=entry.transaction_id,
                        operation_id=entry.operation_id,
                        command_id=entry.command_id,
                        runtime_world_id=0,
                        scene_epochs=entry.scene_epochs,
                    )

        play_journal.clear()
        self._fire_state_changed()

    @contextmanager
    def play_mode_session(self):
        """Scoped Play-mode Undo ledger isolation."""
        self.begin_play_mode_session()
        try:
            yield
        finally:
            self.end_play_mode_session()

    def _sync_play_mode_session(self) -> None:
        """Synchronize Play ledger automatically when PlayModeManager transitions."""
        self._drop_retired_pending_replay()
        if self._syncing_play_mode_session:
            return
        try:
            from infernux.engine.play_mode import PlayModeManager, PlayModeState
        except ImportError:
            return
        pm = PlayModeManager.instance()
        if pm is None:
            return
        # Entering the ledger commits outstanding gestures to the previous
        # journal. Their record() calls must not recursively enter another one.
        self._syncing_play_mode_session = True
        try:
            state = pm.state
            if state in (PlayModeState.ENTERING, PlayModeState.PLAYING, PlayModeState.PAUSED):
                if not self._play_mode_session_active:
                    self._enter_play_ledger(explicit=False)
            elif state is PlayModeState.EDIT:
                if self._play_mode_session_active and not self._play_mode_session_explicit:
                    self.end_play_mode_session()
        finally:
            self._syncing_play_mode_session = False

    @staticmethod
    def _is_auto_observer_command(cmd: UndoCommand) -> bool:
        return type(cmd).__name__ in ("GlobalFocusCommand", "GlobalSelectionCommand")

    @contextmanager
    def suppress_auto_record(self):
        """Suppress automatic observer recording without marking replay active."""
        previous = self._auto_record_suppressed
        self._auto_record_suppressed = True
        try:
            yield
        finally:
            self._auto_record_suppressed = previous

    @contextmanager
    def suppress(self):
        with self._replay_scope():
            yield

    @contextmanager
    def _replay_scope(self):
        previous_replay = self._is_replay_executing
        previous_suppress = self._auto_record_suppressed
        self._is_replay_executing = True
        self._auto_record_suppressed = True
        try:
            yield
        finally:
            self._auto_record_suppressed = previous_suppress
            self._is_replay_executing = previous_replay

    @contextmanager
    def suppress_property_recording(self):
        previous = self._suppress_property_recording
        self._suppress_property_recording = True
        try:
            yield
        finally:
            self._suppress_property_recording = previous

    @property
    def is_replay_executing(self) -> bool:
        return self._is_replay_executing or self._pending_replay is not None

    @property
    def is_auto_record_suppressed(self) -> bool:
        return self._auto_record_suppressed

    @property
    def is_executing(self) -> bool:
        return self.is_replay_executing

    @property
    def is_replay_pending(self) -> bool:
        return self._pending_replay is not None

    @property
    def is_user_action_active(self) -> bool:
        return self._user_action_depth > 0

    @property
    def can_undo(self) -> bool:
        self._sync_play_mode_session()
        self._drop_retired_pending_replay()
        return self._pending_replay is None and self._journal.can_undo

    @property
    def can_redo(self) -> bool:
        self._sync_play_mode_session()
        self._drop_retired_pending_replay()
        return self._pending_replay is None and self._journal.can_redo

    @property
    def undo_description(self) -> str:
        self._sync_play_mode_session()
        entry = self._journal.peek_undo()
        return entry.action.description if entry is not None else ""

    @property
    def redo_description(self) -> str:
        self._sync_play_mode_session()
        entry = self._journal.peek_redo()
        return entry.action.description if entry is not None else ""

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self._enabled = bool(value)

    def set_context_hooks(
        self,
        provider: Optional[Callable[[], EditorContextSnapshot]],
        restorer: Optional[
            Callable[
                [EditorContextSnapshot, str],
                Union[ContextRestoreStatus, bool, None],
            ]
        ],
    ) -> None:
        self._context_provider = provider
        self._context_restorer = restorer

    @contextmanager
    def user_action(
        self,
        description: str,
        *,
        origin: Optional[ActionOrigin] = None,
        command_id: str = "",
    ):
        """Aggregate one user intent into one chronological journal entry."""
        self._sync_play_mode_session()
        outermost = self._user_action_depth == 0
        if outermost:
            from infernux.engine.interaction.previews import close_editor_previews

            close_editor_previews()
            self._user_action_id = uuid.uuid4().hex
            self._user_action_description = str(description or "Editor Action")
            from infernux.engine.interaction import current_action_origin

            self._user_action_origin = ActionOrigin(
                current_action_origin() if origin is None else origin
            )
            self._user_action_command_id = str(command_id or "").strip()
            self._user_action_before_context = self._capture_context()
            context = self._user_action_before_context
            self._user_action_scene_epochs = self._scene_history.capture(
                (context.scene.stable_id,) if context is not None and context.scene is not None else ()
            )
        self._user_action_depth += 1
        try:
            yield self._user_action_id
        finally:
            self._user_action_depth -= 1
            if outermost:
                self._finish_user_action()

    @contextmanager
    def transaction(self, description: str):
        from infernux.engine.interaction import EditorTransaction

        self._sync_play_mode_session()
        transaction = EditorTransaction(
            description, rollback_scope=self.suppress,
            capture_scene_epochs=self._capture_command_scene_epochs,
            scene_epochs_current=self._scene_history.is_current,
        )
        with self.suppress_auto_record():
            try:
                yield transaction
            except Exception as error:
                # execute() already attempted rollback before propagating its
                # error. A second automatic attempt would hide recovery failure
                # and may repeat non-idempotent undo operations.
                if not transaction.is_closed:
                    transaction._rollback_after_error(error)
                raise
        if transaction.rollback_error is not None:
            # A caller may have caught execute()'s error inside the with body.
            # Leaving a partially reverted transaction must still report its
            # recovery handle rather than looking like a successful commit.
            raise transaction.rollback_error
        command = transaction.commit()
        if command is not None:
            self.record(command, transaction_id=transaction.transaction_id)

    def execute(
        self,
        cmd: UndoCommand,
        *,
        origin: Optional[ActionOrigin] = None,
        transaction_id: str = "",
        raise_errors: bool = False,
    ) -> bool:
        from infernux.debug import Debug
        from infernux.engine.interaction import current_action_origin

        self._sync_play_mode_session()
        origin = ActionOrigin(current_action_origin() if origin is None else origin)

        if self._auto_record_suppressed and self._is_auto_observer_command(cmd):
            cmd.dispose()
            return False

        if self._pending_replay is not None:
            if raise_errors:
                cmd.dispose()
                raise RuntimeError(
                    f"Editor action '{cmd.description}' cannot run while Undo/Redo restores context"
                )
            Debug.log_warning(
                f"Editor action '{cmd.description}' ignored while Undo/Redo is restoring context"
            )
            cmd.dispose()
            return False

        before_context = self._capture_context()
        scene_epochs = self._capture_command_scene_epochs(cmd, before_context)
        if not self._scene_history.is_current(scene_epochs):
            cmd.dispose()
            if raise_errors:
                raise RuntimeError("editor action's scene owner has retired")
            return False
        revision_target = self._scene_revision_target(cmd, origin)
        if not self._enabled:
            if origin != ActionOrigin.SYSTEM:
                cmd.dispose()
                if raise_errors:
                    raise RuntimeError("Global editor history is disabled")
                return False
            try:
                inspector_revision = _inspector_snapshot_revision()
                with self.suppress_auto_record():
                    cmd.execute()
                _bump_inspector_values(inspector_revision)
            except Exception as exc:
                Debug.log_exception(exc)
                cmd.dispose()
                if raise_errors:
                    raise
                return False
            cmd.dispose()
            return True

        inspector_revision = _inspector_snapshot_revision()
        try:
            with self.suppress_auto_record():
                cmd.execute()
        except Exception as exc:
            Debug.log_exception(exc)
            cmd.dispose()
            if raise_errors:
                raise
            return False
        _bump_inspector_values(inspector_revision)

        if not self._scene_history.is_current(scene_epochs):
            # A successful lifecycle handoff ended this command's owner while
            # it executed. Never bind its revisions or undo it into a new scene.
            cmd.dispose()
            return True

        if self._suppress_property_recording and cmd._is_property_edit:
            cmd.dispose()
            return True

        after_context = self._capture_context()
        before_selection = cmd.before_selection_snapshot
        after_selection = cmd.after_selection_snapshot
        if before_context is not None and before_selection is not None:
            before_context = before_context.with_selection(before_selection)
        if after_context is not None and after_selection is not None:
            after_context = after_context.with_selection(after_selection)
        try:
            journal_command = self._bind_scene_revision(cmd, revision_target)
        except Exception as exc:
            Debug.log_exception(exc)
            try:
                cmd.undo()
            except Exception as rollback_exc:
                Debug.log_exception(rollback_exc)
            cmd.dispose()
            if raise_errors:
                raise
            return False
        recorded = self._push(
            journal_command,
            before_context=before_context,
            after_context=after_context,
            origin=origin,
            transaction_id=transaction_id,
            operation_id=journal_command.operation_id,
            scene_epochs=scene_epochs,
        )
        if origin is ActionOrigin.EXTERNAL:
            # External synchronization applies data but deliberately never
            # enters the user's Undo/Redo journal.
            return True
        if not recorded and raise_errors:
            raise RuntimeError(
                f"Editor action '{cmd.description}' was not accepted by the action journal"
            )
        return recorded

    def record(
        self,
        cmd: UndoCommand,
        *,
        origin: Optional[ActionOrigin] = None,
        transaction_id: str = "",
        command_id: str = "",
        before_context: Optional[EditorContextSnapshot] = None,
        after_context: Optional[EditorContextSnapshot] = None,
    ) -> bool:
        from infernux.engine.interaction import current_action_origin

        self._sync_play_mode_session()
        origin = ActionOrigin(current_action_origin() if origin is None else origin)
        if self._auto_record_suppressed and self._is_auto_observer_command(cmd):
            cmd.dispose()
            return False
        if self._pending_replay is not None:
            cmd.dispose()
            return False
        if not self._enabled:
            cmd.dispose()
            return False
        if self._suppress_property_recording and cmd._is_property_edit:
            cmd.dispose()
            return False

        current_context = self._capture_context()
        scene_epochs = self._capture_command_scene_epochs(cmd, current_context)
        if not self._scene_history.is_current(scene_epochs):
            cmd.dispose()
            return False
        revision_target = self._scene_revision_target(cmd, origin)
        before_context = before_context or current_context
        after_context = after_context or current_context
        before_selection = cmd.before_selection_snapshot
        after_selection = cmd.after_selection_snapshot
        if before_context is not None and before_selection is not None:
            before_context = before_context.with_selection(before_selection)
        if after_context is not None and after_selection is not None:
            after_context = after_context.with_selection(after_selection)
        try:
            journal_command = self._bind_scene_revision(cmd, revision_target)
        except Exception as exc:
            from infernux.debug import Debug

            Debug.log_exception(exc)
            try:
                cmd.undo()
            except Exception as rollback_exc:
                Debug.log_exception(rollback_exc)
            cmd.dispose()
            return False
        recorded = self._push(
            journal_command,
            before_context=before_context,
            after_context=after_context,
            origin=origin,
            transaction_id=transaction_id,
            operation_id=journal_command.operation_id,
            command_id=command_id,
            scene_epochs=scene_epochs,
        )
        return recorded

    def undo(self, *, defer: bool = False) -> None:
        """Request replay; GUI callers defer it to the owner-thread safe point."""
        self._sync_play_mode_session()
        if self._pending_replay is not None:
            return
        from infernux.engine.interaction import ContinuousEditService

        # A drag/text gesture owns a live preview until it is journaled. Commit
        # it before choosing the entry to undo, while authoring is still open.
        ContinuousEditService.instance().commit_all()
        entry = self._journal.peek_undo()
        if entry is None:
            return
        self._pending_replay = _PendingReplay("undo", entry)
        if not defer:
            self.process_pending_replay()

    def redo(self, *, defer: bool = False) -> None:
        self._sync_play_mode_session()
        if self._pending_replay is not None:
            return
        from infernux.engine.interaction import ContinuousEditService

        ContinuousEditService.instance().commit_all()
        entry = self._journal.peek_redo()
        if entry is None:
            return
        self._pending_replay = _PendingReplay("redo", entry)
        if not defer:
            self.process_pending_replay()

    def process_pending_replay(self) -> ContextRestoreStatus:
        """Advance one Undo/Redo replay after queued editor lifecycle work."""
        from infernux.debug import Debug

        pending = self._pending_replay
        if pending is None:
            return ContextRestoreStatus.READY

        from infernux.engine.interaction.previews import close_editor_previews
        from infernux.lib import SceneManager, _Infernux

        close_editor_previews()

        while pending is not None:
            if not self._journal.is_entry_current(pending.entry):
                self._pending_replay = None
                return ContextRestoreStatus.READY
            peek = self._journal.peek_undo if pending.direction == "undo" else self._journal.peek_redo
            if peek() is not pending.entry:
                Debug.log_error("Undo/Redo journal changed while context restore was pending")
                self._pending_replay = None
                return ContextRestoreStatus.FAILED

            world_id = pending.entry.runtime_world_id
            native = SceneManager.instance()
            live_worlds = {native._authoring_runtime_world_id, *native._runtime_world_ids}
            action_worlds = set(pending.entry.action._replay_runtime_world_ids())
            if world_id:
                action_worlds.add(world_id)
            elif len(action_worlds) == 1:
                world_id = next(iter(action_worlds))
            if not action_worlds.issubset(live_worlds):
                status = ContextRestoreStatus.DISCARD
            elif world_id:
                # The owner-thread safe point starts in the authoring world.
                # Restore context and data with the world that created the entry.
                with _Infernux._RuntimeWorldScope(world_id):
                    status = self._advance_pending_replay(pending)
            else:
                status = self._advance_pending_replay(pending)
            if status is not ContextRestoreStatus.DISCARD:
                return status

            self._journal.discard_replay_entry(pending.direction, pending.entry)
            self._pending_replay = None
            self._fire_state_changed()
            next_entry = peek()
            if next_entry is None:
                return ContextRestoreStatus.READY
            pending = self._pending_replay = _PendingReplay(pending.direction, next_entry)

        return ContextRestoreStatus.READY

    def _advance_pending_replay(self, pending: _PendingReplay) -> ContextRestoreStatus:
        from infernux.debug import Debug

        while self._pending_replay is pending:
            if not self._journal.is_entry_current(pending.entry):
                self._pending_replay = None
                return ContextRestoreStatus.READY
            is_undo = pending.direction == "undo"
            if pending.stage == "prepare":
                context = (
                    pending.entry.after_context if is_undo
                    else pending.entry.before_context
                )
                status = self._restore_context(
                    pending.entry.action,
                    context,
                    "prepare_undo" if is_undo else "prepare_redo",
                )
                if not self._journal.is_entry_current(pending.entry):
                    self._pending_replay = None
                    return ContextRestoreStatus.READY
                if status in (ContextRestoreStatus.PENDING, ContextRestoreStatus.DISCARD):
                    return status
                if status is ContextRestoreStatus.FAILED:
                    self._pending_replay = None
                    return status
                if not self._run_replay_action(pending, compensate=False):
                    self._pending_replay = None
                    return ContextRestoreStatus.FAILED
                pending.stage = "finalize"
                continue

            if pending.stage == "finalize":
                context = (
                    pending.entry.before_context if is_undo
                    else pending.entry.after_context
                )
                status = self._restore_context(
                    pending.entry.action,
                    context,
                    "undo_complete" if is_undo else "redo_complete",
                )
                if not self._journal.is_entry_current(pending.entry):
                    self._pending_replay = None
                    return ContextRestoreStatus.READY
                if status is ContextRestoreStatus.PENDING:
                    return status
                if status is ContextRestoreStatus.FAILED:
                    if not self._run_replay_action(pending, compensate=True):
                        self._pending_replay = None
                        Debug.log_error(
                            f"{pending.direction.title()} context restore failed and its data compensation also failed"
                        )
                        return status
                    pending.stage = "rollback"
                    continue

                if is_undo:
                    self._journal.commit_undo(pending.entry)
                else:
                    self._journal.commit_redo(pending.entry)
                self._pending_replay = None
                self._fire_state_changed()
                return ContextRestoreStatus.READY

            original_context = (
                pending.entry.after_context if is_undo
                else pending.entry.before_context
            )
            status = self._restore_context(
                pending.entry.action,
                original_context,
                "undo_rollback" if is_undo else "redo_rollback",
            )
            if status is ContextRestoreStatus.PENDING:
                return status
            self._pending_replay = None
            self._fire_state_changed()
            if status is ContextRestoreStatus.FAILED:
                Debug.log_error(
                    f"{pending.direction.title()} rollback restored data but could not restore the original editor context"
                )
            return ContextRestoreStatus.FAILED

        return ContextRestoreStatus.FAILED

    def _run_replay_action(self, pending: _PendingReplay, *, compensate: bool) -> bool:
        from infernux.debug import Debug

        is_undo = pending.direction == "undo"
        callback = (
            pending.entry.action.redo if is_undo else pending.entry.action.undo
        ) if compensate else (
            pending.entry.action.undo if is_undo else pending.entry.action.redo
        )
        inspector_revision = _inspector_snapshot_revision()
        try:
            with self._replay_scope():
                callback()
            _bump_inspector_values(inspector_revision)
            return True
        except Exception as exc:
            Debug.log_exception(exc)
            return False

    def clear(self) -> None:
        if self._pending_replay is not None:
            raise RuntimeError("cannot clear Undo/Redo history during context restore")
        if self.is_user_action_active:
            raise RuntimeError("cannot clear Undo/Redo history during an active user action")
        self._journal.clear()
        self._fire_state_changed()

    def discard_retired_world_entries(self) -> None:
        from infernux.lib import SceneManager

        native = SceneManager.instance()
        live = {native._authoring_runtime_world_id, *native._runtime_world_ids}
        dropped = self._journal.discard_retired_world_entries(live)
        pending = self._pending_replay
        if pending is not None and any(entry is pending.entry for entry in dropped):
            self._pending_replay = None
        if dropped:
            self._fire_state_changed()

    def retire_scene_history(self, retired_stable_ids) -> None:
        """End only the supplied successfully retired scene incarnations.

        No history/session traversal or callbacks run at the scene publication
        boundary. Query caches and replay/gesture guards observe the new epoch.
        """
        self._scene_history.retire(retired_stable_ids)

    def _drop_retired_pending_replay(self) -> None:
        pending = self._pending_replay
        if pending is not None and not self._journal.is_entry_current(pending.entry):
            self._pending_replay = None

    def capture_document_scene_epochs(self, document_id: str):
        from infernux.engine.interaction import DocumentKind, DocumentRegistry

        locator = DocumentRegistry.instance().locate(document_id) if document_id else None
        owners = (locator.stable_id,) if locator is not None and locator.key_hint.kind is DocumentKind.SCENE else ()
        return self._scene_history.capture(owners)

    def _capture_command_scene_epochs(self, cmd: UndoCommand, context=None):
        """Freeze authoritative document owners before execution, including composites."""
        captured = getattr(cmd, "_scene_history_epochs", None)
        if captured is not None:
            return captured
        from infernux.engine.interaction import DocumentKind
        from infernux.engine.undo._base import CompoundCommand
        from infernux.engine.undo._document_commands import DocumentRevisionCommand

        if isinstance(cmd, CompoundCommand):
            epochs = {stamp for child in cmd._commands
                      for stamp in self._capture_command_scene_epochs(child, context)}
        elif isinstance(cmd, DocumentRevisionCommand):
            epochs = set(self._capture_command_scene_epochs(cmd.inner_command, context))
            locator = cmd.document_locator
            if locator.key_hint.kind is DocumentKind.SCENE:
                epochs.update(self._scene_history.capture((locator.stable_id,)))
        else:
            document_epochs = self.capture_document_scene_epochs(str(getattr(cmd, "_document_id", "") or ""))
            owners = {owner for owner, _epoch in document_epochs}
            if cmd.uses_scene_world():
                world_ids = cmd.scene_world_ids()
                for world_id in world_ids:
                    target = self._scene_revision_target_for_world(world_id)
                    if target is not None and target[1].key_hint.kind is DocumentKind.SCENE:
                        owners.add(target[1].stable_id)
                if not owners and 0 in world_ids and context is not None and context.scene is not None:
                    owners.add(context.scene.stable_id)
            epochs = set(self._scene_history.capture(owners))
        cmd._scene_history_epochs = tuple(sorted(epochs))
        return cmd._scene_history_epochs

    @staticmethod
    def _owned_context(context, scene_epochs):
        return context.for_scene_owners(frozenset(owner for owner, _epoch in scene_epochs)) if context is not None else None

    def shutdown(self) -> None:
        """Release journal callbacks and the process-wide manager identity."""
        self._enabled = False
        self._pending_replay = None
        self._user_action_depth = 0
        self._user_action_id = ""
        self._user_action_description = ""
        self._user_action_command_id = ""
        self._user_action_before_context = None
        self._context_provider = None
        self._context_restorer = None
        self._on_state_changed = None
        self._journal.clear()
        if UndoManager._instance is self:
            UndoManager._instance = None

    def set_on_state_changed(self, callback: Optional[Callable[[], None]]) -> None:
        self._on_state_changed = callback

    def _capture_context(self) -> Optional[EditorContextSnapshot]:
        if self._context_provider is None:
            return None
        try:
            return self._context_provider()
        except Exception as exc:
            from infernux.debug import Debug

            Debug.log_suppressed("UndoManager.capture_context", exc)
            return None

    def _restore_context(
        self,
        action: UndoCommand,
        context: Optional[EditorContextSnapshot],
        phase: str,
    ) -> ContextRestoreStatus:
        if context is None or self._context_restorer is None:
            return ContextRestoreStatus.READY
        try:
            from ._structural_commands import GlobalFocusCommand, GlobalSelectionCommand

            # History retains document ownership, but incidental UI snapshots
            # are not instructions to navigate. In particular, a focus entry
            # has its scene selection stripped when the entry is recorded.
            navigation = isinstance(action, (GlobalFocusCommand, GlobalSelectionCommand))
            if navigation and phase in ("prepare_undo", "prepare_redo"):
                # Navigation commands have no data to prepare. Visiting the
                # departure tab or selection first can itself trigger edits.
                return ContextRestoreStatus.READY
            if navigation or action._is_property_edit:
                live = self._capture_context()
                if live is None:
                    return ContextRestoreStatus.FAILED
                if isinstance(action, GlobalFocusCommand):
                    context = context.with_selection(live.selection)
                else:
                    owns_selection = action.before_selection_snapshot is not None
                    context = replace(
                        context,
                        focus=live.focus,
                        window=None,
                        restore_focus=False,
                        selection=context.selection if owns_selection else live.selection,
                        document=None if navigation or action.uses_scene_world() else context.document,
                    )
            result = self._context_restorer(context, phase)
            if isinstance(result, ContextRestoreStatus):
                return result
            return (
                ContextRestoreStatus.FAILED
                if result is False
                else ContextRestoreStatus.READY
            )
        except Exception as exc:
            from infernux.debug import Debug

            Debug.log_error(
                f"Undo/Redo context restore failed during {phase}: {exc}"
            )
            return ContextRestoreStatus.FAILED

    def _push(
        self,
        cmd: UndoCommand,
        *,
        before_context: Optional[EditorContextSnapshot] = None,
        after_context: Optional[EditorContextSnapshot] = None,
        origin: ActionOrigin = ActionOrigin.USER,
        transaction_id: str = "",
        operation_id: str = "",
        command_id: str = "",
        scene_epochs: tuple[tuple[str, int], ...] = (),
    ) -> bool:
        from infernux.lib import SceneManager

        runtime_world_id = SceneManager.instance()._current_runtime_world_id if cmd.uses_scene_world() and cmd.scene_world_ids() else 0
        live_after_context = after_context
        isolate_from_user_action = bool(getattr(cmd, "separates_history", False))
        if self.is_user_action_active and isolate_from_user_action:
            # The journal can only collapse a contiguous tail. Finish the
            # outgoing edit before appending the navigation step.
            self._group_user_action_entries(before_context)
        before_context = self._owned_context(before_context, scene_epochs)
        after_context = self._owned_context(after_context, scene_epochs)
        if self.is_user_action_active and not isolate_from_user_action:
            operation_id = self._user_action_id
            transaction_id = self._user_action_id
            origin = self._user_action_origin
            command_id = self._user_action_command_id
            cmd.bind_operation_id(operation_id)
        self._journal.max_entries = max(1, int(self.MAX_STACK_DEPTH))
        result = self._journal.record(
            cmd,
            before_context=before_context,
            after_context=after_context,
            origin=origin,
            transaction_id=transaction_id,
            operation_id=operation_id,
            command_id=command_id,
            runtime_world_id=runtime_world_id,
            scene_epochs=scene_epochs,
        )
        if not result.recorded:
            return False

        if self.is_user_action_active and isolate_from_user_action:
            # Compare the rest of the gesture to the live baseline. The stored
            # focus entry deliberately has no ownership of scene selections.
            self._user_action_before_context = live_after_context or self._capture_context()

        self._fire_state_changed()
        return True

    def _group_user_action_entries(self, after_context: Optional[EditorContextSnapshot]) -> bool:
        from infernux.engine.undo._base import CompoundCommand

        operation_id = self._user_action_id
        before_context = self._user_action_before_context
        entries = self._journal.operation_entries(operation_id)
        if len(entries) == 1:
            if not entries[0].action.preserves_explicit_context:
                entries[0].before_context = self._owned_context(before_context, entries[0].scene_epochs)
                entries[0].after_context = self._owned_context(after_context, entries[0].scene_epochs)
        elif len(entries) > 1:
            scene_epochs = tuple({stamp for entry in entries for stamp in entry.scene_epochs})
            command = CompoundCommand(
                [entry.action for entry in entries],
                description=self._user_action_description,
                world_ids=[int(entry.runtime_world_id or 0) for entry in entries],
            )
            command.bind_operation_id(operation_id)
            self._journal.replace_operation(
                operation_id,
                command,
                before_context=self._owned_context(before_context, scene_epochs),
                after_context=self._owned_context(after_context, scene_epochs),
                origin=self._user_action_origin,
                transaction_id=operation_id,
                command_id=self._user_action_command_id,
            )
        return bool(entries)

    def _finish_user_action(self) -> None:
        from infernux.engine.undo._structural_commands import GlobalContextCommand, GlobalSelectionCommand

        operation_id = self._user_action_id
        description = self._user_action_description
        origin = self._user_action_origin
        command_id = self._user_action_command_id
        before_context = self._user_action_before_context
        operation_scene_epochs = self._user_action_scene_epochs
        after_context = self._capture_context()
        grouped = self._group_user_action_entries(after_context)
        self._user_action_id = ""
        self._user_action_description = ""
        self._user_action_origin = ActionOrigin.USER
        self._user_action_command_id = ""
        self._user_action_before_context = None
        self._user_action_scene_epochs = ()

        if grouped:
            self._fire_state_changed()
            return
        before_scene = before_context.scene.stable_id if before_context is not None and before_context.scene is not None else ""
        after_scene = after_context.scene.stable_id if after_context is not None and after_context.scene is not None else ""
        if before_scene != after_scene or not self._scene_history.is_current(operation_scene_epochs):
            # Scene navigation ends its context-only user intent. A panel
            # focus change accompanying the handoff is not another action.
            return
        if (
            origin is not ActionOrigin.EXTERNAL
            and before_context is not None
            and after_context is not None
            and before_context != after_context
        ):
            if before_context.selection != after_context.selection and (
                before_context.with_selection(after_context.selection) == after_context
            ):
                command = GlobalSelectionCommand(
                    before_context.selection, after_context.selection, description=description,
                )
            else:
                command = GlobalContextCommand(before_context, after_context, description=description)
            command.bind_operation_id(operation_id)
            self.record(
                command,
                origin=origin,
                transaction_id=operation_id,
                command_id=command_id,
                before_context=before_context,
                after_context=after_context,
            )

    @staticmethod
    def _scene_revision_target_for_world(world_id: int = 0):
        try:
            from infernux.engine.interaction import DocumentRegistry
            from infernux.engine.scene_manager import SceneFileManager

            scene_files = SceneFileManager.instance()
            if scene_files is None:
                return None
            registry = DocumentRegistry.instance()
            document_id = (
                scene_files.document_id_for_scene(world_id)
                if int(world_id or 0) > 0
                else scene_files.document_id
            )
            document = registry.get(document_id)
            locator = registry.locate(document_id)
            if document is None or locator is None:
                return None
            return document, locator
        except (AttributeError, ImportError, RuntimeError):
            return None

    def _scene_revision_target(self, cmd: UndoCommand, origin: ActionOrigin):
        if not bool(cmd.marks_dirty) or not cmd.uses_scene_world() or origin is ActionOrigin.EXTERNAL:
            return None
        try:
            from infernux.engine.play_mode import PlayModeManager, PlayModeState

            play_mode = PlayModeManager.instance()
            if play_mode is not None and play_mode.state is not PlayModeState.EDIT:
                return None
        except (AttributeError, ImportError, RuntimeError):
            pass
        targets = {}
        for world_id in dict.fromkeys(cmd.scene_world_ids()):
            target = self._scene_revision_target_for_world(world_id)
            if target is not None:
                document, locator = target
                targets[locator.stable_id] = document, locator
        try:
            from infernux.engine.interaction import FocusService

            source_view_id = FocusService.instance().snapshot.active_view_id
        except (AttributeError, ImportError, RuntimeError):
            source_view_id = ""
        return tuple((locator, int(document.revision), str(source_view_id or ""))
                     for document, locator in targets.values())

    @staticmethod
    def _bind_scene_revision(cmd: UndoCommand, target):
        if target is None:
            return cmd
        from infernux.engine.interaction import DocumentRegistry
        from infernux.engine.undo._document_commands import DocumentRevisionCommand

        registry = DocumentRegistry.instance()
        # Validate every owner before changing any revision cursor.
        for locator, before_revision, _source_view_id in target:
            document = registry.resolve_locator(locator)
            if document is None or document.stable_id != locator.stable_id:
                raise RuntimeError("scene command changed its owning document during execution")
            if document.revision != before_revision:
                raise RuntimeError(
                    "scene command changed DocumentRegistry revision outside UndoManager"
                )
        for locator, before_revision, source_view_id in target:
            document = registry.resolve_locator(locator)
            after_revision = registry.mark_changed(document.document_id, view_id=source_view_id)
            cmd = DocumentRevisionCommand(
                cmd, locator, before_revision, after_revision,
            )
        return cmd

    def _fire_state_changed(self) -> None:
        if self._on_state_changed:
            self._on_state_changed()
