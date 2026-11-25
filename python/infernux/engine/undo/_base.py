"""Base command classes for the undo system."""

from __future__ import annotations

import copy as _copy
import time as _time
import uuid as _uuid
from abc import ABC, abstractmethod
from typing import Any, Callable, List


class UndoCommand(ABC):
    """Base class for all undoable editor commands.

    execute, undo and redo must leave their own state unchanged when they raise.
    Transaction abort and compound compensation can then safely retry a failed
    operation without guessing whether its individual mutation took effect.
    """

    supports_redo: bool = True
    marks_dirty: bool = True
    separates_history: bool = False
    preserves_explicit_context: bool = False
    _is_property_edit: bool = False
    before_selection_snapshot = None
    after_selection_snapshot = None

    def __init__(self, description: str = ""):
        self.description: str = description
        self.timestamp: float = _time.time()
        self.operation_id: str = _uuid.uuid4().hex

    @abstractmethod
    def execute(self) -> None: ...

    @abstractmethod
    def undo(self) -> None: ...

    def redo(self) -> None:
        self.execute()


    def dispose(self) -> None:
        """Release resources retained only for future replay.

        The global action journal calls this exactly once after an action is
        permanently removed from history. Most actions own no external
        resources; asset transactions use it to remove disk-backed snapshots.
        """
        pass

    def bind_operation_id(self, operation_id: str) -> None:
        """Bind this command to the identity of its enclosing user action."""
        value = str(operation_id or "").strip()
        if not value:
            raise ValueError("undo command operation id must not be empty")
        self.operation_id = value

    def scene_world_id(self) -> int:
        """Return the single loaded Scene this command mutates, if known."""
        direct = int(getattr(self, "_scene_world_id", 0) or 0)
        if direct > 0:
            return direct

        object_ids = []
        for name in ("_object_id", "_game_object_id"):
            value = int(getattr(self, name, 0) or 0)
            if value > 0:
                object_ids.append(value)
        for change in getattr(self, "_changes", ()):
            if change:
                object_ids.append(int(change[0]))
        for entry in getattr(self, "_entries", ()):
            if isinstance(entry, dict):
                value = int(entry.get("scene_world_id", 0) or 0)
                if value > 0:
                    object_ids.append(-value)

        world_ids = set()
        if object_ids:
            from infernux.engine.undo._helpers import _find_runtime_object

            for object_id in object_ids:
                if object_id < 0:
                    world_ids.add(-object_id)
                    continue
                obj = _find_runtime_object(object_id)
                world_id = int(getattr(getattr(obj, "scene", None), "world_id", 0) or 0)
                if world_id > 0:
                    world_ids.add(world_id)
        if len(world_ids) == 1:
            return world_ids.pop()
        return 0

    def can_merge(self, other: UndoCommand) -> bool:
        return False

    def scene_world_ids(self) -> tuple[int, ...]:
        """Worlds whose document revisions this command changes; 0 means active."""
        return (self.scene_world_id(),)

    def uses_scene_world(self) -> bool:
        """Whether the command must replay in its submission world."""
        return self.marks_dirty

    def merge(self, other: UndoCommand) -> None:
        pass


class CompoundCommand(UndoCommand):
    """Groups multiple sub-commands into one undo step."""

    supports_redo = True

    def __init__(self, commands: List[UndoCommand], description: str = ""):
        super().__init__(description or "Compound")
        self._commands = list(commands)
        self.marks_dirty = any(c.marks_dirty for c in self._commands)
        self.preserves_explicit_context = bool(self._commands) and all(
            command.preserves_explicit_context for command in self._commands
        )
        before_selection = next(
            (
                command.before_selection_snapshot
                for command in self._commands
                if command.before_selection_snapshot is not None
            ),
            None,
        )
        after_selection = next(
            (
                command.after_selection_snapshot
                for command in reversed(self._commands)
                if command.after_selection_snapshot is not None
            ),
            None,
        )
        if before_selection is not None and after_selection is not None:
            self.before_selection_snapshot = before_selection
            self.after_selection_snapshot = after_selection

    def execute(self) -> None:
        applied: list[UndoCommand] = []
        try:
            for cmd in self._commands:
                cmd.execute()
                applied.append(cmd)
        except Exception:
            for cmd in reversed(applied):
                cmd.undo()
            raise

    def undo(self) -> None:
        undone: list[UndoCommand] = []
        try:
            for cmd in reversed(self._commands):
                cmd.undo()
                undone.append(cmd)
        except Exception:
            for cmd in reversed(undone):
                cmd.redo()
            raise

    def redo(self) -> None:
        applied: list[UndoCommand] = []
        try:
            for cmd in self._commands:
                cmd.redo()
                applied.append(cmd)
        except Exception:
            for cmd in reversed(applied):
                cmd.undo()
            raise

    def dispose(self) -> None:
        for command in self._commands:
            command.dispose()

    def bind_operation_id(self, operation_id: str) -> None:
        super().bind_operation_id(operation_id)
        for command in self._commands:
            command.bind_operation_id(self.operation_id)

    def scene_world_id(self) -> int:
        world_ids = self.scene_world_ids()
        return world_ids[0] if len(world_ids) == 1 else 0

    def scene_world_ids(self) -> tuple[int, ...]:
        return tuple(dict.fromkeys(
            world_id
            for command in self._commands
            if command.marks_dirty
            for world_id in command.scene_world_ids()
        ))

    def uses_scene_world(self) -> bool:
        return any(command.uses_scene_world() for command in self._commands)


class LambdaCommand(UndoCommand):
    """One-shot undoable action built from callables.

    Ideal for recording ad-hoc operations without defining a full command
    class.  Critical for future ShaderGraph undo support::

        from infernux.engine.undo import UndoManager, LambdaCommand

        mgr = UndoManager.instance()
        old_state = capture_current_state()
        apply_new_state(new_state)
        mgr.record(LambdaCommand(
            "Connect Nodes",
            undo_fn=lambda: apply_new_state(old_state),
            redo_fn=lambda: apply_new_state(new_state),
        ))
    """

    def __init__(self, description: str,
                 undo_fn: Callable[[], None],
                 redo_fn: Callable[[], None],
                 marks_dirty: bool = True):
        super().__init__(description)
        self._undo_fn = undo_fn
        self._redo_fn = redo_fn
        self.marks_dirty = marks_dirty

    def execute(self) -> None:
        self._redo_fn()

    def undo(self) -> None:
        self._undo_fn()

    def redo(self) -> None:
        self._redo_fn()


_SNAPSHOT_UNHANDLED = object()


def _snapshot_math_value(val: Any) -> Any:
    cls = type(val)
    module_name = getattr(cls, "__module__", "")
    type_name = getattr(cls, "__name__", "")

    if not module_name.startswith(("infernux.lib", "infernux.math")):
        return _SNAPSHOT_UNHANDLED

    if type_name == "Vector2":
        return cls(val.x, val.y)
    if type_name == "Vector3":
        return cls(val.x, val.y, val.z)
    if type_name == "vec4f":
        return cls(val.x, val.y, val.z, val.w)
    if type_name == "quatf":
        return cls(val.w, val.x, val.y, val.z)

    return _SNAPSHOT_UNHANDLED


def _snapshot_custom_copy(val: Any) -> Any:
    cls = type(val)

    if getattr(cls, "__deepcopy__", None) is None and getattr(cls, "__copy__", None) is None:
        return _SNAPSHOT_UNHANDLED

    return _copy.deepcopy(val)


def _snapshot_value(val: Any) -> Any:
    """Return a simple deep-ish copy suitable for undo storage."""
    if val is None or isinstance(val, (int, float, str, bool)):
        return val

    # RGBA colour fields: material ptype-7 ``[r,g,b,a]`` lists.
    from infernux.components.fields import is_rgba_storage, snapshot_rgba
    if is_rgba_storage(val):
        return snapshot_rgba(val)

    if isinstance(val, list):
        return [_snapshot_value(v) for v in val]
    if isinstance(val, tuple):
        return tuple(_snapshot_value(v) for v in val)
    if isinstance(val, dict):
        return {k: _snapshot_value(v) for k, v in val.items()}

    math_snapshot = _snapshot_math_value(val)
    if math_snapshot is not _SNAPSHOT_UNHANDLED:
        return math_snapshot

    copied_value = _snapshot_custom_copy(val)
    if copied_value is not _SNAPSHOT_UNHANDLED:
        return copied_value

    return val
