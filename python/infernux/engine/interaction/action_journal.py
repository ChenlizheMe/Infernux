"""Chronological evidence and cursor for editor undo/redo."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, replace
from enum import Enum
from contextlib import contextmanager
from contextvars import ContextVar
import time
import uuid
from typing import Any, Optional

from .contexts import FocusSnapshot
from .descriptors import SelectionDomain, SelectionSnapshot
from .documents import DocumentKind, DocumentLocator
from .windows import WindowLocator


class ActionOrigin(str, Enum):
    USER = "user"
    AUTOMATION = "automation"
    SYSTEM = "system"
    EXTERNAL = "external"


_ACTION_ORIGIN = ContextVar("infernux_editor_action_origin", default=ActionOrigin.USER)


def current_action_origin() -> ActionOrigin:
    """Return the source of commands created in the current execution context."""
    return ActionOrigin(_ACTION_ORIGIN.get())


@contextmanager
def action_origin_scope(origin: ActionOrigin):
    """Propagate one human/automation/system source through nested services."""
    token = _ACTION_ORIGIN.set(ActionOrigin(origin))
    try:
        yield
    finally:
        _ACTION_ORIGIN.reset(token)


class ContextRestoreStatus(str, Enum):
    """Progress of restoring the editor context required by history replay."""

    READY = "ready"
    PENDING = "pending"
    DISCARD = "discard"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class EditorContextSnapshot:
    focus: FocusSnapshot = FocusSnapshot()
    selection: SelectionSnapshot = SelectionSnapshot()
    document: Optional[DocumentLocator] = None
    window: Optional[WindowLocator] = None
    scene: Optional[DocumentLocator] = None

    def for_scene_owners(self, owners: frozenset[str]) -> "EditorContextSnapshot":
        """Keep only scene context whose lifetime the recorded action owns."""
        scene = self.scene if self.scene is not None and self.scene.stable_id in owners else None
        scene_document = self.document is not None and self.document.key_hint.kind is DocumentKind.SCENE
        document = self.document
        if scene_document and document.stable_id not in owners:
            document = None
        selection = self.selection
        if scene is None and not (scene_document and document is not None) and selection.domain in (SelectionDomain.SCENE_OBJECT, SelectionDomain.COMPONENT):
            selection = SelectionSnapshot()
        focus = self.focus
        if scene_document and document is None:
            focus = replace(focus, active_document_id="", child_context_id="", capture_owner_id="")
        return replace(self, scene=scene, document=document, selection=selection, focus=focus)

    def with_selection(self, selection: SelectionSnapshot) -> "EditorContextSnapshot":
        if not isinstance(selection, SelectionSnapshot):
            raise TypeError("editor context selection must be a SelectionSnapshot")
        return EditorContextSnapshot(
            self.focus,
            selection,
            self.document,
            self.window,
            self.scene,
        )


@dataclass(slots=True)
class JournalEntry:
    action: Any
    before_context: Optional[EditorContextSnapshot]
    after_context: Optional[EditorContextSnapshot]
    origin: ActionOrigin = ActionOrigin.USER
    operation_id: str = ""
    transaction_id: str = ""
    command_id: str = ""
    timestamp: float = 0.0
    revision: int = 0
    runtime_world_id: int = 0
    scene_epochs: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        if not self.operation_id:
            self.operation_id = uuid.uuid4().hex
        self.command_id = str(self.command_id or "").strip()
        if not self.timestamp:
            self.timestamp = time.time()


@dataclass(frozen=True, slots=True)
class JournalPushResult:
    recorded: bool
    merged: bool = False
    dropped: tuple[JournalEntry, ...] = ()
    discarded_redo: tuple[JournalEntry, ...] = ()


class SceneHistoryEpochs:
    """Owner generations shared by Edit/Play ledgers and unfinished gestures."""

    def __init__(self) -> None:
        self._epochs: dict[str, int] = {}
        self.revision = 0

    def capture(self, owners) -> tuple[tuple[str, int], ...]:
        return tuple(sorted((owner, self._epochs.get(owner, 0)) for owner in set(owners) if owner))

    def is_current(self, epochs: tuple[tuple[str, int], ...]) -> bool:
        return all(self._epochs.get(owner, 0) == epoch for owner, epoch in epochs)

    def retire(self, owners) -> None:
        # Successful scene handoff is O(number of retired owners), independent
        # of history length. Storage and snapshots are reclaimed normally later.
        retired = {str(owner) for owner in owners if owner}
        for owner in retired:
            self._epochs[owner] = self._epochs.get(owner, 0) + 1
        if retired:
            self.revision += 1


class EditorActionJournal:
    """One ordered action stream and one global undo/redo cursor."""

    def __init__(self, max_entries: int = 200, *, scene_history: Optional[SceneHistoryEpochs] = None) -> None:
        self.max_entries = max(1, int(max_entries))
        self._entries: list[JournalEntry] = []
        self._cursor = 0
        self._revision = 0
        self.scene_history = scene_history or SceneHistoryEpochs()
        self._visible_key = (-1, -1)
        self._visible_indices: tuple[int, ...] = ()

    def is_entry_current(self, entry: JournalEntry) -> bool:
        return self.scene_history.is_current(entry.scene_epochs)

    def _visible(self) -> tuple[int, ...]:
        key = (self._revision, self.scene_history.revision)
        if key != self._visible_key:
            self._visible_indices = tuple(index for index, entry in enumerate(self._entries)
                                          if self.is_entry_current(entry))
            self._visible_key = key
        return self._visible_indices

    @property
    def revision(self) -> int:
        return self._revision + self.scene_history.revision

    @property
    def entries(self) -> tuple[JournalEntry, ...]:
        return tuple(self._entries[index] for index in self._visible())

    @property
    def cursor(self) -> int:
        return bisect_left(self._visible(), self._cursor)

    @property
    def can_undo(self) -> bool:
        return self.peek_undo() is not None

    @property
    def can_redo(self) -> bool:
        return self.peek_redo() is not None

    def applied_entries(self) -> tuple[JournalEntry, ...]:
        return tuple(self._entries[index] for index in self._visible() if index < self._cursor)

    def redo_entries(self) -> tuple[JournalEntry, ...]:
        # Compatibility order: the next redo action is the final element.
        return tuple(self._entries[index] for index in reversed(self._visible()) if index >= self._cursor)

    def record(
        self,
        action: Any,
        *,
        before_context: Optional[EditorContextSnapshot] = None,
        after_context: Optional[EditorContextSnapshot] = None,
        origin: ActionOrigin = ActionOrigin.USER,
        transaction_id: str = "",
        operation_id: str = "",
        command_id: str = "",
        runtime_world_id: int = 0,
        scene_epochs: tuple[tuple[str, int], ...] = (),
    ) -> JournalPushResult:
        if origin is ActionOrigin.EXTERNAL:
            self._dispose_action(action)
            return JournalPushResult(False)

        discarded_redo = tuple(self._entries[self._cursor :])
        previous = self._entries[self._cursor - 1] if self._cursor else None
        can_merge = bool(
            previous is not None
            and self.is_entry_current(previous)
            and previous.scene_epochs == scene_epochs
            and previous.origin is origin
            and previous.runtime_world_id == runtime_world_id
            and previous.transaction_id == str(transaction_id or "")
            and previous.action.can_merge(action)
        )
        if can_merge:
            # Merge before mutating the cursor or disposing the redo branch.
            # A failing merge therefore leaves the journal exactly as it was.
            previous.action.merge(action)
            if discarded_redo:
                del self._entries[self._cursor :]
            previous.after_context = after_context
            previous.timestamp = time.time()
            previous.revision += 1
            if command_id:
                previous.command_id = str(command_id).strip()
            self._revision += 1
            from infernux.host.queries import emit_signal
            emit_signal("world.changed")
            self._dispose_action(action)
            self._dispose_entries(discarded_redo)
            return JournalPushResult(
                True,
                merged=True,
                discarded_redo=discarded_redo,
            )

        if discarded_redo:
            del self._entries[self._cursor :]

        entry = JournalEntry(
            action=action,
            before_context=before_context,
            after_context=after_context,
            origin=origin,
            transaction_id=str(transaction_id or ""),
            command_id=str(command_id or ""),
            operation_id=str(operation_id or getattr(action, "operation_id", "")),
            runtime_world_id=runtime_world_id,
            scene_epochs=scene_epochs,
        )
        self._entries.append(entry)
        self._cursor += 1
        self._revision += 1
        from infernux.host.queries import emit_signal
        emit_signal("world.changed")

        dropped: tuple[JournalEntry, ...] = ()
        overflow = len(self._entries) - self.max_entries
        if overflow > 0:
            dropped = tuple(self._entries[:overflow])
            del self._entries[:overflow]
            self._cursor = max(0, self._cursor - overflow)

        self._dispose_entries(discarded_redo)
        self._dispose_entries(dropped)

        return JournalPushResult(
            True,
            dropped=dropped,
            discarded_redo=discarded_redo,
        )

    def peek_undo(self) -> Optional[JournalEntry]:
        visible = self._visible()
        cursor = bisect_left(visible, self._cursor)
        return self._entries[visible[cursor - 1]] if cursor else None

    def peek_redo(self) -> Optional[JournalEntry]:
        visible = self._visible()
        cursor = bisect_left(visible, self._cursor)
        return self._entries[visible[cursor]] if cursor < len(visible) else None

    def commit_undo(self, entry: JournalEntry) -> None:
        current = self.peek_undo()
        if current is not entry:
            raise RuntimeError("undo journal cursor changed during replay")
        self._cursor = self._visible()[self.cursor - 1]
        self._revision += 1
        from infernux.host.queries import emit_signal
        emit_signal("world.changed")

    def commit_redo(self, entry: JournalEntry) -> None:
        current = self.peek_redo()
        if current is not entry:
            raise RuntimeError("redo journal cursor changed during replay")
        self._cursor = self._visible()[self.cursor] + 1
        self._revision += 1
        from infernux.host.queries import emit_signal
        emit_signal("world.changed")

    def discard_replay_entry(self, direction: str, entry: JournalEntry) -> None:
        """Remove an unrestorable entry at the active Undo/Redo cursor."""
        direction = str(direction or "").strip().lower()
        current = self.peek_undo() if direction == "undo" else self.peek_redo()
        if direction not in {"undo", "redo"} or current is not entry:
            raise RuntimeError("journal cursor changed while discarding replay entry")
        index = self._visible()[self.cursor - 1 if direction == "undo" else self.cursor]
        del self._entries[index]
        if direction == "undo":
            self._cursor = index
        self._revision += 1
        from infernux.host.queries import emit_signal
        emit_signal("world.changed")
        self._dispose_action(entry.action)

    def discard_retired_world_entries(self, live_world_ids: set[int]) -> tuple[JournalEntry, ...]:
        """Retire the applied and redo entries for closed runtime worlds."""
        kept, dropped = [], []
        cursor = self._cursor
        for index, entry in enumerate(self._entries):
            if entry.runtime_world_id and entry.runtime_world_id not in live_world_ids:
                dropped.append(entry)
                if index < self._cursor:
                    cursor -= 1
            else:
                kept.append(entry)
        if not dropped:
            return ()
        self._entries = kept
        self._cursor = cursor
        self._revision += 1
        from infernux.host.queries import emit_signal
        emit_signal("world.changed")
        retired = tuple(dropped)
        self._dispose_entries(retired)
        return retired

    def operation_entries(self, operation_id: str) -> tuple[JournalEntry, ...]:
        """Return the contiguous applied tail owned by one user operation."""
        operation_id = str(operation_id or "").strip()
        if not operation_id:
            return ()
        result: list[JournalEntry] = []
        for entry in reversed(self._entries[: self._cursor]):
            if entry.operation_id != operation_id:
                break
            result.append(entry)
        return tuple(reversed(result))

    def replace_operation(
        self,
        operation_id: str,
        action: Any,
        *,
        before_context: Optional[EditorContextSnapshot],
        after_context: Optional[EditorContextSnapshot],
        origin: ActionOrigin,
        transaction_id: str = "",
        command_id: str = "",
    ) -> JournalEntry:
        """Collapse one operation's applied tail without disposing its children."""
        entries = self.operation_entries(operation_id)
        if not entries:
            raise RuntimeError("journal operation has no applied entries")
        if self._cursor != len(self._entries):
            raise RuntimeError("cannot replace an operation while redo entries exist")
        start = self._cursor - len(entries)
        del self._entries[start : self._cursor]
        resolved_world_id = next(
            (int(item.runtime_world_id) for item in entries if int(item.runtime_world_id or 0) != 0),
            0,
        )
        entry = JournalEntry(
            action=action,
            before_context=before_context,
            after_context=after_context,
            origin=ActionOrigin(origin),
            operation_id=str(operation_id),
            transaction_id=str(transaction_id or ""),
            command_id=str(command_id or ""),
            timestamp=entries[-1].timestamp,
            revision=max(entry.revision for entry in entries),
            runtime_world_id=resolved_world_id,
            scene_epochs=tuple(sorted({stamp for item in entries for stamp in item.scene_epochs})),
        )
        self._entries.append(entry)
        self._cursor = len(self._entries)
        self._revision += 1
        from infernux.host.queries import emit_signal
        emit_signal("world.changed")
        return entry

    def clear(self) -> None:
        entries = tuple(self._entries)
        self._entries.clear()
        self._cursor = 0
        self._revision += 1
        from infernux.host.queries import emit_signal
        emit_signal("world.changed")
        self._dispose_entries(entries)

    def validate(self) -> None:
        """Raise if the cursor/storage invariant has been damaged."""
        if not 0 <= self._cursor <= len(self._entries):
            raise RuntimeError("action journal cursor is outside its entry stream")

    @staticmethod
    def _dispose_action(action: Any) -> None:
        dispose = getattr(action, "dispose", None)
        if not callable(dispose):
            return
        try:
            dispose()
        except Exception as exc:
            from infernux.debug import Debug

            Debug.log_suppressed("EditorActionJournal.dispose", exc)

    @classmethod
    def _dispose_entries(cls, entries: tuple[JournalEntry, ...]) -> None:
        for entry in entries:
            cls._dispose_action(entry.action)
