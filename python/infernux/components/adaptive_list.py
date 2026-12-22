"""List fields with fixed-width, typed, or boxed storage.

Numerical fields can expose their storage to batch reads. When an element
requires boxed storage, the proxy retains its identity and moves the contents
to a Python list.
"""

from __future__ import annotations

from array import array
from collections.abc import Iterable, MutableSequence
import math
import operator
import reprlib
from typing import Any
import weakref

import numpy as np


_INT32_MIN = -2147483648
_INT32_MAX = 2147483647
_INT64_MIN = -9223372036854775808
_INT64_MAX = 9223372036854775807
_FLT32_MAX = 3.4028234663852886e38

MODE_INLINE_FIXED = "inline_fixed"
MODE_UNBOXED = "unboxed"
MODE_BOXED = "boxed"

# Supported unboxed element kinds:
#   "float32" -> array('f')
#   "float64" -> array('d')
#   "int32"   -> array('i') (4-byte signed on x86_64/ARM64 Windows/Linux/macOS)
#   "int64"   -> array('q')
#   "bool"    -> array('B')
#   "vec2"    -> np.ndarray (N, 2) float32
#   "vec3"    -> np.ndarray (N, 3) float32
#   "vec4"    -> np.ndarray (N, 4) float32
_ARRAY_TYPECODES = {
    "float32": "f",
    "float64": "d",
    "int32": "i",
    "int64": "q",
    "bool": "B",
}
_VEC_WIDTHS = {
    "vec2": 2,
    "vec3": 3,
    "vec4": 4,
}


def _can_unbox_item(item: Any, kind: str) -> bool:
    """Check whether the item is compatible with the requested storage kind."""
    if kind == "bool":
        return type(item) is bool
    if kind == "int32":
        # An int32 list accepts Python ints in range, excluding bools.
        return type(item) is int and _INT32_MIN <= item <= _INT32_MAX
    if kind == "int64":
        return type(item) is int and _INT64_MIN <= item <= _INT64_MAX
    if kind == "float32":
        # Preserve Python type and value even when a fixed field spills.
        return (
            type(item) is float and not math.isnan(item)
            and (not math.isfinite(item) or abs(item) <= _FLT32_MAX)
            and float(np.float32(item)) == item
        )
    if kind == "float64":
        return type(item) is float and not math.isnan(item)
    if kind in _VEC_WIDTHS:
        width = _VEC_WIDTHS[kind]
        cls_name = type(item).__name__
        expected = {"vec2": "Vector2", "vec3": "Vector3", "vec4": "vec4f"}[kind]
        if cls_name != expected:
            return False
        axes = "xyzw"[:width]
        for ax in axes:
            c = float(getattr(item, ax))
            if math.isnan(c):
                return False
        return True
    return False


def _infer_homogeneous_kind(items: list[Any], preferred_kind: str | None) -> str | None:
    """Determine an unboxed storage kind if *items* is homogeneous, else None."""
    if preferred_kind and (preferred_kind in _ARRAY_TYPECODES or preferred_kind in _VEC_WIDTHS):
        if all(_can_unbox_item(x, preferred_kind) for x in items):
            return preferred_kind
    if not items:
        return preferred_kind if (preferred_kind in _ARRAY_TYPECODES or preferred_kind in _VEC_WIDTHS) else None
    first = items[0]
    candidate: str | None = None
    if type(first) is bool:
        candidate = "bool"
    elif type(first) is int:
        if _INT32_MIN <= first <= _INT32_MAX:
            candidate = "int32"
        elif _INT64_MIN <= first <= _INT64_MAX:
            candidate = "int64"
    elif type(first) is float:
        candidate = "float32"
    else:
        cname = type(first).__name__
        candidate = {"Vector2": "vec2", "Vector3": "vec3", "vec4f": "vec4"}.get(cname)

    if candidate is not None and all(_can_unbox_item(x, candidate) for x in items):
        return candidate
    if candidate == "int32" and all(_can_unbox_item(x, "int64") for x in items):
        return "int64"
    return None


def _py_elem_equal(a: Any, b: Any, _seen: set[tuple[int, int]] | None = None) -> bool:
    """CPython list element equality (`a is b or a == b`) with cycle protection."""
    if a is b:
        return True
    if isinstance(a, (list, AdaptiveListProxy)) and isinstance(b, (list, AdaptiveListProxy)):
        pair = (id(a), id(b))
        if _seen is None:
            _seen = set()
        if pair in _seen:
            return True
        _seen.add(pair)
        if len(a) != len(b):
            return False
        return all(_py_elem_equal(x, y, _seen) for x, y in zip(a, b))
    if isinstance(a, (list, AdaptiveListProxy)) or isinstance(b, (list, AdaptiveListProxy)):
        return False
    return bool(a == b)


class _AdaptiveListIterator:
    """Iterate by index so the list can change storage during iteration."""

    __slots__ = ("_proxy", "_index")

    def __init__(self, proxy: "AdaptiveListProxy") -> None:
        self._proxy: AdaptiveListProxy | None = proxy
        self._index: int = 0

    def __iter__(self) -> "_AdaptiveListIterator":
        return self

    def __next__(self) -> Any:
        proxy = self._proxy
        if proxy is None or self._index >= len(proxy):
            self._proxy = None
            raise StopIteration
        item = proxy._resolve_if_ref(proxy._raw_getitem_index(self._index))
        self._index += 1
        return item

    def __length_hint__(self) -> int:
        proxy = self._proxy
        if proxy is None:
            return 0
        return max(0, len(proxy) - self._index)


class AdaptiveListProxy(MutableSequence):
    """Mutable sequence backed by typed storage or a Python list."""

    __hash__ = None  # type: ignore[assignment]

    def __init__(
        self,
        initial: Iterable[Any] = (),
        *,
        preferred_kind: str | None = None,
        fixed_length: int | None = None,
        owner: Any = None,
        field_name: str = "",
        metadata: Any = None,
    ) -> None:
        self._preferred_kind = preferred_kind
        self._fixed_length = fixed_length
        self._owner_ref = weakref.ref(owner) if owner is not None else None
        self._field_name = field_name
        self._metadata = metadata

        self._mode: str = MODE_BOXED
        self._unboxed_kind: str | None = None
        self._scalar_buf: array | None = None
        self._vec_buf: np.ndarray | None = None
        self._vec_len: int = 0
        self._boxed: list[Any] | None = None

        items = list(initial)
        self._init_storage_from_list(items)

    # Storage state management

    @property
    def storage_mode(self) -> str:
        """Current storage tier: ``'inline_fixed'``, ``'unboxed'``, or ``'boxed'``."""
        return self._mode

    @property
    def is_unboxed(self) -> bool:
        return self._mode in (MODE_INLINE_FIXED, MODE_UNBOXED)

    @property
    def unboxed_kind(self) -> str | None:
        return self._unboxed_kind if self.is_unboxed else None

    @property
    def is_detached(self) -> bool:
        return self._owner_ref is None or self._owner_ref() is None

    def _init_storage_from_list(self, items: list[Any]) -> None:
        kind = _infer_homogeneous_kind(items, self._preferred_kind)
        if kind is None:
            self._mode = MODE_BOXED
            self._unboxed_kind = None
            self._scalar_buf = None
            self._vec_buf = None
            self._vec_len = 0
            self._boxed = items
            return

        self._unboxed_kind = kind
        self._boxed = None
        if self._fixed_length is not None and len(items) == self._fixed_length:
            self._mode = MODE_INLINE_FIXED
        else:
            self._mode = MODE_UNBOXED

        if kind in _ARRAY_TYPECODES:
            tc = _ARRAY_TYPECODES[kind]
            if kind == "bool":
                self._scalar_buf = array(tc, (1 if x else 0 for x in items))
            elif kind in ("float32", "float64"):
                self._scalar_buf = array(tc, (float(x) for x in items))
            else:
                self._scalar_buf = array(tc, items)
            self._vec_buf = None
            self._vec_len = 0
        else:
            width = _VEC_WIDTHS[kind]
            cap = max(len(items), 4)
            buf = np.zeros((cap, width), dtype=np.float32)
            axes = "xyzw"[:width]
            for i, v in enumerate(items):
                for j, ax in enumerate(axes):
                    buf[i, j] = float(getattr(v, ax))
            self._vec_buf = buf
            self._vec_len = len(items)
            self._scalar_buf = None

    def _materialize_python_list(self) -> list[Any]:
        """Materialize current elements as a fresh standalone Python ``list``."""
        if self._mode == MODE_BOXED:
            return list(self._boxed) if self._boxed is not None else []
        kind = self._unboxed_kind
        if kind == "bool":
            return [bool(x) for x in self._scalar_buf]  # type: ignore[union-attr]
        if kind in ("int32", "int64", "float32", "float64"):
            return list(self._scalar_buf)  # type: ignore[arg-type]
        if kind in _VEC_WIDTHS:
            from infernux.lib import Vector2, Vector3, vec4f

            ctor = {"vec2": Vector2, "vec3": Vector3, "vec4": vec4f}[kind]
            arr = self._vec_buf[: self._vec_len]  # type: ignore[index]
            return [ctor(*row.tolist()) for row in arr]
        return []

    def _deoptimize_to_boxed(self) -> list[Any]:
        """Switch storage in-place from UNBOXED/INLINE_FIXED to BOXED without changing proxy identity."""
        if self._mode == MODE_BOXED and self._boxed is not None:
            return self._boxed
        materialized = self._materialize_python_list()
        self._mode = MODE_BOXED
        self._unboxed_kind = None
        self._scalar_buf = None
        self._vec_buf = None
        self._vec_len = 0
        self._boxed = materialized
        return materialized

    def _detach_from_owner(self) -> None:
        """Detach the proxy before its owner releases the field."""
        self._deoptimize_to_boxed()
        self._owner_ref = None
        self._field_name = ""

    def _replace_all(self, values: Iterable[Any]) -> None:
        """Replace the contents and select storage for the new values."""
        items = list(values)
        self._before_mutate()
        self._init_storage_from_list(items)
        self._after_mutate()

    # Write-Barrier & runtime change notifications

    def _before_mutate(self) -> None:
        owner = self._owner_ref() if self._owner_ref is not None else None
        if owner is None or not self._field_name or getattr(owner, "_is_destroyed", False):
            return
        if getattr(owner, "_inf_deserializing", False):
            return
        try:
            from infernux.engine.undo import UndoManager

            mgr = UndoManager.instance()
            if mgr is not None and bool(getattr(mgr, "has_active_write_barrier", False)):
                notify = getattr(mgr, "notify_component_field_write_barrier", None)
                if callable(notify):
                    notify(owner, self._field_name)
        except ImportError:
            pass

    def _after_mutate(self) -> None:
        owner = self._owner_ref() if self._owner_ref is not None else None
        if owner is None or not self._field_name or getattr(owner, "_is_destroyed", False):
            return
        if getattr(owner, "_registered_go_id", None) is None:
            return
        try:
            from ._component_lifecycle import notify_runtime_component_value_changed

            notify_runtime_component_value_changed(owner, self._field_name)
        except ImportError:
            pass

    # Numeric access for batch reads

    def as_numpy_view(self, target_dtype: np.dtype | None = None) -> np.ndarray:
        """Return a contiguous numeric array, raising TypeError for non-numeric elements."""
        if self.is_unboxed:
            kind = self._unboxed_kind
            if kind in _VEC_WIDTHS:
                arr = self._vec_buf[: self._vec_len]  # type: ignore[index]
                return arr if target_dtype is None else arr.astype(target_dtype, copy=False)
            if kind == "bool":
                arr = np.frombuffer(self._scalar_buf, dtype=np.uint8).view(np.bool_)  # type: ignore[arg-type]
                return arr if target_dtype is None else arr.astype(target_dtype, copy=False)
            arr = np.frombuffer(self._scalar_buf, dtype=np.dtype(kind))  # type: ignore[arg-type]
            return arr if target_dtype is None else arr.astype(target_dtype, copy=False)

        # Convert boxed elements individually to identify the field and index on failure.
        dt = np.dtype(np.float32 if target_dtype is None else target_dtype)
        items = self._boxed or []
        converted = []
        for idx, elem in enumerate(items):
            if isinstance(elem, (str, bytes, dict, type(None))) or (
                dt.kind in ("i", "u") and (type(elem) is bool or not isinstance(elem, int))
            ) or (
                dt.kind == "f" and (type(elem) is bool or not isinstance(elem, (int, float)))
            ):
                owner = self._owner_ref() if self._owner_ref is not None else None
                comp_name = type(owner).__name__ if owner is not None else "<detached>"
                go = owner._try_get_game_object() if owner is not None and hasattr(owner, "_try_get_game_object") else None
                entity_name = getattr(go, "name", "<unbound>") if go is not None else "<unbound>"
                fname = self._field_name or "<list>"
                raise TypeError(
                    f"Cannot gather numeric batch for entity '{entity_name}' component "
                    f"'{comp_name}.{fname}' at index {idx}: got {type(elem).__name__} ({elem!r}), "
                    f"expected {dt.name}"
                )
            converted.append(elem)
        return np.asarray(converted, dtype=dt)

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        view = self.as_numpy_view(np.dtype(dtype) if dtype is not None else None)
        if copy:
            return view.copy()
        return view

    # Core sequence protocol

    def __len__(self) -> int:
        if self._mode == MODE_BOXED:
            return len(self._boxed) if self._boxed is not None else 0
        if self._unboxed_kind in _VEC_WIDTHS:
            return self._vec_len
        return len(self._scalar_buf)  # type: ignore[arg-type]

    def __bool__(self) -> bool:
        return len(self) > 0

    def _normalize_index(self, idx: Any) -> int:
        raw = operator.index(idx)
        n = len(self)
        if raw < 0:
            raw += n
        if raw < 0 or raw >= n:
            raise IndexError("list index out of range")
        return raw

    def _raw_getitem_index(self, pos: int) -> Any:
        if self._mode == MODE_BOXED:
            return self._boxed[pos]  # type: ignore[index]
        kind = self._unboxed_kind
        if kind == "bool":
            return bool(self._scalar_buf[pos])  # type: ignore[index]
        if kind in ("int32", "int64", "float32", "float64"):
            return self._scalar_buf[pos]  # type: ignore[index]
        if kind in _VEC_WIDTHS:
            from infernux.lib import Vector2, Vector3, vec4f

            ctor = {"vec2": Vector2, "vec3": Vector3, "vec4": vec4f}[kind]
            row = self._vec_buf[pos]  # type: ignore[index]
            return ctor(*row.tolist())
        raise IndexError("list index out of range")

    def _resolve_if_ref(self, value: Any) -> Any:
        meta = self._metadata
        if meta is not None:
            from .fields import _REFERENCE_FIELD_TYPES, _resolve_single_reference

            elem_type = getattr(meta, "element_type", None)
            if elem_type in _REFERENCE_FIELD_TYPES:
                return _resolve_single_reference(value, elem_type)
        return value

    def _normalize_incoming_element(self, value: Any) -> Any:
        meta = self._metadata
        if meta is not None:
            from .fields import _REFERENCE_FIELD_TYPES, normalize_runtime_field_value

            elem_type = getattr(meta, "element_type", None)
            if elem_type in _REFERENCE_FIELD_TYPES:
                from .value_ownership import bind_scene_value, is_owned_reference_field, receiver_owner

                values = normalize_runtime_field_value([value], meta)
                owner = self._owner_ref() if self._owner_ref is not None else None
                if owner is not None and is_owned_reference_field(meta):
                    values = bind_scene_value(values, meta, receiver_owner(owner))
                return values[0]
        return value

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self))
            return [self._resolve_if_ref(self._raw_getitem_index(i)) for i in range(start, stop, step)]
        pos = self._normalize_index(key)
        return self._resolve_if_ref(self._raw_getitem_index(pos))

    def _write_unboxed_at(self, pos: int, item: Any) -> None:
        kind = self._unboxed_kind
        if kind == "bool":
            self._scalar_buf[pos] = 1 if item else 0  # type: ignore[index]
        elif kind in ("float32", "float64"):
            self._scalar_buf[pos] = float(item)  # type: ignore[index]
        elif kind in ("int32", "int64"):
            self._scalar_buf[pos] = item  # type: ignore[index]
        elif kind in _VEC_WIDTHS:
            width = _VEC_WIDTHS[kind]
            for j, ax in enumerate("xyzw"[:width]):
                self._vec_buf[pos, j] = float(getattr(item, ax))  # type: ignore[index]

    def __setitem__(self, key: Any, value: Any) -> None:
        if isinstance(key, slice):
            # Materialize the right-hand side for self-assignment and generators.
            # Validate extended slice lengths before recording or applying the write.
            rhs = [self._normalize_incoming_element(x) for x in value]
            n = len(self)
            start, stop, step = key.indices(n)
            if step != 1:
                indices = range(start, stop, step)
                if len(rhs) != len(indices):
                    raise ValueError(
                        f"attempt to assign sequence of size {len(rhs)} "
                        f"to extended slice of size {len(indices)}"
                    )
                self._before_mutate()
                if self.is_unboxed and all(_can_unbox_item(x, self._unboxed_kind) for x in rhs):  # type: ignore[arg-type]
                    for idx, item in zip(indices, rhs):
                        self._write_unboxed_at(idx, item)
                else:
                    boxed = self._deoptimize_to_boxed()
                    boxed[key] = rhs
                self._after_mutate()
                return

            # Contiguous slice assignment `a[start:stop] = rhs`
            self._before_mutate()
            if start == 0 and stop == n:
                # A full slice assignment can select new storage for the entire list.
                self._init_storage_from_list(rhs)
            elif (
                self.is_unboxed
                and self._mode != MODE_INLINE_FIXED
                and self._unboxed_kind in _ARRAY_TYPECODES
                and all(_can_unbox_item(x, self._unboxed_kind) for x in rhs)
            ):
                tc = _ARRAY_TYPECODES[self._unboxed_kind]
                if self._unboxed_kind == "bool":
                    sub = array(tc, (1 if x else 0 for x in rhs))
                elif self._unboxed_kind in ("float32", "float64"):
                    sub = array(tc, (float(x) for x in rhs))
                else:
                    sub = array(tc, rhs)
                self._scalar_buf[start:stop] = sub  # type: ignore[index]
            else:
                boxed = self._deoptimize_to_boxed()
                boxed[start:stop] = rhs
                # Check whether the new contents still fit typed storage.
                if self._preferred_kind:
                    kind = _infer_homogeneous_kind(boxed, self._preferred_kind)
                    if kind is not None:
                        self._init_storage_from_list(boxed)
            self._after_mutate()
            return

        pos = self._normalize_index(key)
        item = self._normalize_incoming_element(value)
        self._before_mutate()
        if self.is_unboxed and _can_unbox_item(item, self._unboxed_kind):  # type: ignore[arg-type]
            self._write_unboxed_at(pos, item)
        else:
            boxed = self._deoptimize_to_boxed()
            boxed[pos] = item
        self._after_mutate()

    def __delitem__(self, key: Any) -> None:
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self))
            if not range(start, stop, step):
                return
            self._before_mutate()
            if self._mode == MODE_INLINE_FIXED:
                self._mode = MODE_UNBOXED
            if self.is_unboxed and self._unboxed_kind in _ARRAY_TYPECODES:
                del self._scalar_buf[key]  # type: ignore[arg-type]
            else:
                boxed = self._deoptimize_to_boxed()
                del boxed[key]
            self._after_mutate()
            return

        pos = self._normalize_index(key)
        self._before_mutate()
        if self._mode == MODE_INLINE_FIXED:
            self._mode = MODE_UNBOXED
        if self.is_unboxed and self._unboxed_kind in _ARRAY_TYPECODES:
            del self._scalar_buf[pos]  # type: ignore[arg-type]
        elif self.is_unboxed and self._unboxed_kind in _VEC_WIDTHS:
            if pos < self._vec_len - 1:
                self._vec_buf[pos : self._vec_len - 1] = self._vec_buf[pos + 1 : self._vec_len]  # type: ignore[index]
            self._vec_len -= 1
        else:
            del self._boxed[pos]  # type: ignore[arg-type]
        self._after_mutate()

    def insert(self, index: int, value: Any) -> None:
        pos = operator.index(index)
        n = len(self)
        if pos < 0:
            pos = max(0, pos + n)
        elif pos > n:
            pos = n
        item = self._normalize_incoming_element(value)
        self._before_mutate()
        if self._mode == MODE_INLINE_FIXED:
            self._mode = MODE_UNBOXED
        if self.is_unboxed and _can_unbox_item(item, self._unboxed_kind):  # type: ignore[arg-type]
            kind = self._unboxed_kind
            if kind in _ARRAY_TYPECODES:
                if kind == "bool":
                    self._scalar_buf.insert(pos, 1 if item else 0)  # type: ignore[union-attr]
                elif kind in ("float32", "float64"):
                    self._scalar_buf.insert(pos, float(item))  # type: ignore[union-attr]
                else:
                    self._scalar_buf.insert(pos, item)  # type: ignore[union-attr]
            else:
                width = _VEC_WIDTHS[kind]  # type: ignore[index]
                if self._vec_len >= self._vec_buf.shape[0]:  # type: ignore[union-attr]
                    new_buf = np.zeros((max(4, self._vec_buf.shape[0] * 2), width), dtype=np.float32)  # type: ignore[union-attr]
                    new_buf[: self._vec_len] = self._vec_buf[: self._vec_len]  # type: ignore[index]
                    self._vec_buf = new_buf
                if pos < self._vec_len:
                    self._vec_buf[pos + 1 : self._vec_len + 1] = self._vec_buf[pos : self._vec_len]  # type: ignore[index]
                self._vec_len += 1
                self._write_unboxed_at(pos, item)
        else:
            boxed = self._deoptimize_to_boxed()
            boxed.insert(pos, item)
        self._after_mutate()

    def append(self, value: Any) -> None:
        item = self._normalize_incoming_element(value)
        self._before_mutate()
        if self._mode == MODE_INLINE_FIXED:
            self._mode = MODE_UNBOXED
        if self.is_unboxed and _can_unbox_item(item, self._unboxed_kind):  # type: ignore[arg-type]
            kind = self._unboxed_kind
            if kind in _ARRAY_TYPECODES:
                if kind == "bool":
                    self._scalar_buf.append(1 if item else 0)  # type: ignore[union-attr]
                elif kind in ("float32", "float64"):
                    self._scalar_buf.append(float(item))  # type: ignore[union-attr]
                else:
                    self._scalar_buf.append(item)  # type: ignore[union-attr]
            else:
                width = _VEC_WIDTHS[kind]  # type: ignore[index]
                if self._vec_len >= self._vec_buf.shape[0]:  # type: ignore[union-attr]
                    new_buf = np.zeros((max(4, self._vec_buf.shape[0] * 2), width), dtype=np.float32)  # type: ignore[union-attr]
                    new_buf[: self._vec_len] = self._vec_buf[: self._vec_len]  # type: ignore[index]
                    self._vec_buf = new_buf
                pos = self._vec_len
                self._vec_len += 1
                self._write_unboxed_at(pos, item)
        else:
            boxed = self._deoptimize_to_boxed()
            boxed.append(item)
        self._after_mutate()

    def extend(self, values: Iterable[Any]) -> None:
        # Materialize the input before mutating the list.
        # This handles self-extension and generators that inspect the same list.
        incoming = [self._normalize_incoming_element(v) for v in values]
        if not incoming:
            return
        self._before_mutate()
        if self._mode == MODE_INLINE_FIXED:
            self._mode = MODE_UNBOXED
        if self.is_unboxed and all(_can_unbox_item(x, self._unboxed_kind) for x in incoming):  # type: ignore[arg-type]
            kind = self._unboxed_kind
            if kind in _ARRAY_TYPECODES:
                if kind == "bool":
                    self._scalar_buf.extend(1 if x else 0 for x in incoming)  # type: ignore[union-attr]
                elif kind in ("float32", "float64"):
                    self._scalar_buf.extend(float(x) for x in incoming)  # type: ignore[union-attr]
                else:
                    self._scalar_buf.extend(incoming)  # type: ignore[union-attr]
            else:
                for x in incoming:
                    width = _VEC_WIDTHS[kind]  # type: ignore[index]
                    if self._vec_len >= self._vec_buf.shape[0]:  # type: ignore[union-attr]
                        new_buf = np.zeros((max(4, self._vec_buf.shape[0] * 2), width), dtype=np.float32)  # type: ignore[union-attr]
                        new_buf[: self._vec_len] = self._vec_buf[: self._vec_len]  # type: ignore[index]
                        self._vec_buf = new_buf
                    pos = self._vec_len
                    self._vec_len += 1
                    self._write_unboxed_at(pos, x)
        else:
            boxed = self._deoptimize_to_boxed()
            boxed.extend(incoming)
        self._after_mutate()

    def pop(self, index: int = -1) -> Any:
        n = len(self)
        if n == 0:
            raise IndexError("pop from empty list")
        pos = self._normalize_index(index)
        val = self._resolve_if_ref(self._raw_getitem_index(pos))
        del self[pos]
        return val

    def clear(self) -> None:
        if len(self) == 0:
            return
        self._before_mutate()
        self._init_storage_from_list([])
        self._after_mutate()

    def copy(self) -> list[Any]:
        return [self[i] for i in range(len(self))]

    def detach_snapshot(self) -> list[Any]:
        """Return an independent Python list snapshot detached from owner write barriers."""
        return self.copy()

    def sort(self, *, key: Any = None, reverse: bool = False) -> None:
        items = self._materialize_python_list()
        items.sort(key=key, reverse=reverse)
        self._before_mutate()
        self._init_storage_from_list(items)
        self._after_mutate()

    def reverse(self) -> None:
        if len(self) <= 1:
            return
        self._before_mutate()
        if self.is_unboxed and self._unboxed_kind in _ARRAY_TYPECODES:
            self._scalar_buf.reverse()  # type: ignore[union-attr]
        elif self.is_unboxed and self._unboxed_kind in _VEC_WIDTHS:
            self._vec_buf[: self._vec_len] = self._vec_buf[: self._vec_len][::-1]  # type: ignore[index]
        else:
            self._boxed.reverse()  # type: ignore[union-attr]
        self._after_mutate()

    # Iteration, search, equality & operators

    def __iter__(self) -> _AdaptiveListIterator:
        return _AdaptiveListIterator(self)

    def __contains__(self, target: Any) -> bool:
        for i in range(len(self)):
            elem = self[i]
            if elem is target or elem == target:
                return True
        return False

    def count(self, target: Any) -> int:
        c = 0
        for i in range(len(self)):
            elem = self[i]
            if elem is target or elem == target:
                c += 1
        return c

    def index(self, target: Any, start: int = 0, stop: int | None = None) -> int:
        n = len(self)
        s = operator.index(start)
        if s < 0:
            s = max(0, s + n)
        e = n if stop is None else operator.index(stop)
        if e < 0:
            e = max(0, e + n)
        e = min(n, e)
        for i in range(s, e):
            elem = self[i]
            if elem is target or elem == target:
                return i
        raise ValueError(f"{target!r} is not in list")

    def remove(self, target: Any) -> None:
        idx = self.index(target)
        del self[idx]

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        if not isinstance(other, (list, AdaptiveListProxy)):
            return NotImplemented  # type: ignore[return-value]
        if len(self) != len(other):
            return False
        return _py_elem_equal(self, other)

    def __add__(self, other: Any) -> list[Any]:
        if not isinstance(other, (list, AdaptiveListProxy)):
            raise TypeError(f'can only concatenate list (not "{type(other).__name__}") to list')
        return self.copy() + (other.copy() if isinstance(other, AdaptiveListProxy) else list(other))

    def __radd__(self, other: Any) -> list[Any]:
        if not isinstance(other, (list, AdaptiveListProxy)):
            raise TypeError(f'can only concatenate list (not "{type(other).__name__}") to list')
        return (other.copy() if isinstance(other, AdaptiveListProxy) else list(other)) + self.copy()

    def __iadd__(self, other: Iterable[Any]) -> "AdaptiveListProxy":
        self.extend(other)
        return self

    def __mul__(self, count: Any) -> list[Any]:
        n = operator.index(count)
        if n <= 0:
            return []
        return self.copy() * n

    def __rmul__(self, count: Any) -> list[Any]:
        return self.__mul__(count)

    def __imul__(self, count: Any) -> "AdaptiveListProxy":
        n = operator.index(count)
        if n <= 0:
            self.clear()
            return self
        if n == 1 or len(self) == 0:
            return self
        items = self._materialize_python_list() * n
        self._before_mutate()
        self._init_storage_from_list(items)
        self._after_mutate()
        return self

    @reprlib.recursive_repr("[...]")
    def __repr__(self) -> str:
        items_repr = ", ".join(repr(self[i]) for i in range(len(self)))
        return f"[{items_repr}]"


__all__ = [
    "AdaptiveListProxy",
    "MODE_INLINE_FIXED",
    "MODE_UNBOXED",
    "MODE_BOXED",
]
