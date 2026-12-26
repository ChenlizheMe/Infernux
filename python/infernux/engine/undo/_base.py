"""Base command classes for the undo system."""

from __future__ import annotations

import copy as _copy
from dataclasses import fields as _dataclass_fields, is_dataclass as _is_dataclass, replace as _dataclass_replace
import math as _math
import time as _time
import uuid as _uuid
from abc import ABC, abstractmethod
from typing import Any, Callable, List, Optional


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

    def _replay_runtime_world_ids(self) -> tuple[int, ...]:
        identity = int(getattr(self, "_runtime_world_id", 0) or 0)
        return (identity,) if identity else ()

    def merge(self, other: UndoCommand) -> None:
        pass


class CompoundCommand(UndoCommand):
    """Groups multiple sub-commands into one undo step."""

    supports_redo = True

    def __init__(
        self,
        commands: List[UndoCommand],
        description: str = "",
        *,
        world_ids: Optional[List[int]] = None,
    ):
        super().__init__(description or "Compound")
        self._commands = list(commands)
        if world_ids is not None and len(world_ids) == len(self._commands):
            self._command_world_ids: tuple[int, ...] = tuple(int(w or 0) for w in world_ids)
        else:
            # Without explicit per-command owners, children inherit the
            # enclosing replay scope. Scene IDs identify documents only.
            self._command_world_ids = (0,) * len(self._commands)
        self.marks_dirty = any(c.marks_dirty for c in self._commands)
        self._is_property_edit = bool(self._commands) and all(c._is_property_edit for c in self._commands)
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

    @staticmethod
    def _invoke_in_world(world_id: int, fn: Callable[[], None]) -> None:
        wid = int(world_id or 0)
        if wid > 0:
            from infernux.lib import _Infernux

            with _Infernux._RuntimeWorldScope(wid):
                fn()
        else:
            fn()

    def execute(self) -> None:
        applied: list[tuple[int, UndoCommand]] = []
        try:
            for wid, cmd in zip(self._command_world_ids, self._commands):
                self._invoke_in_world(wid, cmd.execute)
                applied.append((wid, cmd))
        except Exception:
            for wid, cmd in reversed(applied):
                self._invoke_in_world(wid, cmd.undo)
            raise

    def undo(self) -> None:
        undone: list[tuple[int, UndoCommand]] = []
        try:
            for wid, cmd in reversed(list(zip(self._command_world_ids, self._commands))):
                self._invoke_in_world(wid, cmd.undo)
                undone.append((wid, cmd))
        except Exception:
            for wid, cmd in reversed(undone):
                self._invoke_in_world(wid, cmd.redo)
            raise

    def redo(self) -> None:
        applied: list[tuple[int, UndoCommand]] = []
        try:
            for wid, cmd in zip(self._command_world_ids, self._commands):
                self._invoke_in_world(wid, cmd.redo)
                applied.append((wid, cmd))
        except Exception:
            for wid, cmd in reversed(applied):
                self._invoke_in_world(wid, cmd.undo)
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
        collected: list[int] = []
        for command in self._commands:
            if not command.marks_dirty:
                continue
            for sub_wid in command.scene_world_ids():
                if int(sub_wid or 0) > 0:
                    collected.append(int(sub_wid))
                elif not collected:
                    collected.append(0)
        return tuple(dict.fromkeys(collected))

    def uses_scene_world(self) -> bool:
        return any(command.uses_scene_world() for command in self._commands)

    def _replay_runtime_world_ids(self) -> tuple[int, ...]:
        identities = [identity for identity in self._command_world_ids if identity]
        for command in self._commands:
            identities.extend(command._replay_runtime_world_ids())
        return tuple(dict.fromkeys(identities))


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


def _is_numpy_array(val: Any) -> bool:
    cls = type(val)
    mod = getattr(cls, "__module__", "") or ""
    return mod.startswith("numpy") and hasattr(val, "shape") and hasattr(val, "dtype")


def _extract_math_signature(val: Any) -> tuple[str, tuple[float, ...]] | None:
    cls = type(val)
    module_name = getattr(cls, "__module__", "") or ""
    type_name = getattr(cls, "__name__", "") or ""
    if not module_name.startswith(("infernux.lib", "infernux.math")):
        return None
    if type_name == "Vector2":
        return ("Vector2", (float(val.x), float(val.y)))
    if type_name == "Vector3":
        return ("Vector3", (float(val.x), float(val.y), float(val.z)))
    if type_name in ("vec4f", "Vector4"):
        return ("vec4f", (float(val.x), float(val.y), float(val.z), float(val.w)))
    if type_name in ("quatf", "Quaternion"):
        return ("quatf", (float(val.w), float(val.x), float(val.y), float(val.z)))
    return None


def _floats_equal(a: float, b: float, *, rel_tol: float = 0.0, abs_tol: float = 0.0) -> bool:
    if _math.isnan(a) and _math.isnan(b):
        return True
    if _math.isnan(a) or _math.isnan(b):
        return False
    if _math.isinf(a) or _math.isinf(b):
        return a == b
    if rel_tol > 0.0 or abs_tol > 0.0:
        return _math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)
    return a == b


def safe_values_equal(
    left: Any,
    right: Any,
    *,
    rel_tol: float = 0.0,
    abs_tol: float = 0.0,
) -> bool:
    """Compare two values safely without crashing on NaN, vectors, or ndarrays."""
    if left is None or right is None:
        return left is right

    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right

    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if isinstance(left, float) or isinstance(right, float):
            return _floats_equal(float(left), float(right), rel_tol=rel_tol, abs_tol=abs_tol)
        return int(left) == int(right)

    if _is_numpy_array(left) or _is_numpy_array(right):
        if not (_is_numpy_array(left) and _is_numpy_array(right)):
            return False
        if left.shape != right.shape or left.dtype != right.dtype:
            return False
        try:
            import numpy as _np

            if _np.issubdtype(left.dtype, _np.floating) and (rel_tol > 0.0 or abs_tol > 0.0):
                return bool(_np.all(_np.isclose(left, right, rtol=rel_tol, atol=abs_tol, equal_nan=True)))
            if _np.issubdtype(left.dtype, _np.number) or left.dtype == _np.bool_:
                return bool(_np.array_equal(left, right, equal_nan=_np.issubdtype(left.dtype, _np.floating)))
            return all(
                safe_values_equal(a, b, rel_tol=rel_tol, abs_tol=abs_tol)
                for a, b in zip(left.flat, right.flat)
            )
        except (TypeError, ValueError):
            return False

    left_math = _extract_math_signature(left)
    right_math = _extract_math_signature(right)
    if left_math is not None or right_math is not None:
        if left_math is None or right_math is None or left_math[0] != right_math[0]:
            return False
        return all(
            _floats_equal(a, b, rel_tol=rel_tol, abs_tol=abs_tol)
            for a, b in zip(left_math[1], right_math[1])
        )

    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            safe_values_equal(a, b, rel_tol=rel_tol, abs_tol=abs_tol)
            for a, b in zip(left, right)
        )

    if isinstance(left, tuple) and isinstance(right, tuple):
        return len(left) == len(right) and all(
            safe_values_equal(a, b, rel_tol=rel_tol, abs_tol=abs_tol)
            for a, b in zip(left, right)
        )

    if isinstance(left, dict) and isinstance(right, dict):
        if len(left) != len(right) or set(left.keys()) != set(right.keys()):
            return False
        return all(
            safe_values_equal(left[k], right[k], rel_tol=rel_tol, abs_tol=abs_tol)
            for k in left
        )

    if isinstance(left, (set, frozenset)) and type(left) is type(right):
        if len(left) != len(right):
            return False
        try:
            return left == right
        except TypeError:
            return left is right

    if (
        type(left) is type(right)
        and _is_dataclass(left)
        and not isinstance(left, type)
    ):
        return all(
            safe_values_equal(
                getattr(left, field.name),
                getattr(right, field.name),
                rel_tol=rel_tol,
                abs_tol=abs_tol,
            )
            for field in _dataclass_fields(left)
        )

    try:
        from infernux.components.serializable_object import SerializableObject

        if isinstance(left, SerializableObject) and isinstance(right, SerializableObject):
            if type(left) is not type(right):
                return False
            return safe_values_equal(
                left._to_dict(),
                right._to_dict(),
                rel_tol=rel_tol,
                abs_tol=abs_tol,
            )
    except ImportError:
        pass

    if left is right:
        return True

    try:
        result = left == right
        if result is NotImplemented:
            return False
        if isinstance(result, bool):
            return result
        all_fn = getattr(result, "all", None)
        if callable(all_fn):
            return bool(all_fn())
        return bool(result)
    except (TypeError, ValueError):
        return False


def _is_live_engine_handle(val: Any) -> bool:
    cls = type(val)
    mod = getattr(cls, "__module__", "") or ""
    if mod.startswith("infernux.lib"):
        name = getattr(cls, "__name__", "")
        if name not in ("Vector2", "Vector3", "vec4f", "quatf"):
            return True
    try:
        from infernux.components.component import InxComponent

        if isinstance(val, InxComponent):
            return True
    except ImportError:
        pass
    try:
        from infernux.components.builtin_component import BuiltinComponent

        if isinstance(val, BuiltinComponent):
            return True
    except ImportError:
        pass
    try:
        from infernux.core._resource_proxy import ResourceProxy

        if isinstance(val, ResourceProxy):
            return True
    except ImportError:
        pass
    return False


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


def capture_write_barrier_value(val: Any) -> Any:
    """Capture a detached snapshot before mutating the value in place."""
    if val is None or isinstance(val, (int, float, str, bool, bytes)):
        return val
    if isinstance(val, bytearray):
        return bytearray(val)

    # RGBA colour fields: material ptype-7 ``[r,g,b,a]`` lists.
    try:
        from infernux.components.fields import is_rgba_storage, snapshot_rgba

        if is_rgba_storage(val):
            return snapshot_rgba(val)
    except ImportError:
        pass

    from infernux.components.adaptive_list import AdaptiveListProxy
    if isinstance(val, (list, AdaptiveListProxy)):
        return [capture_write_barrier_value(v) for v in val]
    if isinstance(val, tuple):
        return tuple(capture_write_barrier_value(v) for v in val)
    if isinstance(val, dict):
        return {
            capture_write_barrier_value(k): capture_write_barrier_value(v)
            for k, v in val.items()
        }
    if isinstance(val, set):
        return {capture_write_barrier_value(v) for v in val}
    if isinstance(val, frozenset):
        return frozenset(capture_write_barrier_value(v) for v in val)

    if _is_numpy_array(val):
        return val.copy()

    math_snapshot = _snapshot_math_value(val)
    if math_snapshot is not _SNAPSHOT_UNHANDLED:
        return math_snapshot

    if _is_live_engine_handle(val):
        return val

    try:
        from infernux.components.serializable_object import SerializableObject

        if isinstance(val, SerializableObject):
            copy_method = getattr(val, "copy", None)
            if callable(copy_method):
                return copy_method()
            return type(val)._from_dict(_copy.deepcopy(val._to_dict()))
    except ImportError:
        pass

    if _is_dataclass(val) and not isinstance(val, type):
        init_fields = [f for f in _dataclass_fields(val) if f.init]
        if len(init_fields) == len(_dataclass_fields(val)):
            return _dataclass_replace(
                val,
                **{
                    field.name: capture_write_barrier_value(getattr(val, field.name))
                    for field in init_fields
                },
            )

    copied_value = _snapshot_custom_copy(val)
    if copied_value is not _SNAPSHOT_UNHANDLED:
        return copied_value

    return val


def _snapshot_value(val: Any) -> Any:
    """Return a detached deep-ish copy suitable for undo storage."""
    return capture_write_barrier_value(val)
