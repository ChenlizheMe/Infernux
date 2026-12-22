"""Deferred post-GUI structural mutation queue.

Callbacks invoked while Dear ImGui / C++ InspectorPanel is mid-iteration must
not synchronously add/remove components, destroy GameObjects, or reload scenes.
Enqueueing structural mutations here defers execution to the deterministic
post-GUI / pre-runtime-frame safe point (`Engine._prepare_runtime_frame`).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import threading
from typing import Callable, Optional


@dataclass(slots=True)
class _QueuedPostGuiMutation:
    callback: Callable[[], None]
    description: str = ""
    coalesce_key: str = ""


class PostGuiMutationQueue:
    """Process-wide FIFO queue drained at the post-GUI owner-thread safe point."""

    _instance: Optional["PostGuiMutationQueue"] = None
    _instance_lock = threading.Lock()

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._queue: list[_QueuedPostGuiMutation] = []
        self._gui_draw_depth: int = 0

    @classmethod
    def instance(cls) -> "PostGuiMutationQueue":
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @property
    def is_in_gui_draw(self) -> bool:
        return self._gui_draw_depth > 0

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    @contextmanager
    def gui_draw_scope(self):
        """Mark the active thread scope as inside an ImGui draw pass."""
        self._gui_draw_depth += 1
        try:
            yield self
        finally:
            self._gui_draw_depth = max(0, self._gui_draw_depth - 1)

    def enqueue(
        self,
        callback: Callable[[], None],
        *,
        description: str = "",
        coalesce_key: str = "",
    ) -> None:
        """Schedule *callback* for post-GUI execution (coalescing by key if given)."""
        if not callable(callback):
            raise TypeError("PostGuiMutationQueue.enqueue requires a callable")
        key = str(coalesce_key or "").strip()
        item = _QueuedPostGuiMutation(
            callback=callback,
            description=str(description or ""),
            coalesce_key=key,
        )
        with self._lock:
            if key:
                for idx, existing in enumerate(self._queue):
                    if existing.coalesce_key == key:
                        self._queue[idx] = item
                        return
            self._queue.append(item)

    def run_or_enqueue(
        self,
        callback: Callable[[], None],
        *,
        description: str = "",
        coalesce_key: str = "",
    ) -> bool:
        """Execute immediately if outside GUI draw; otherwise enqueue and return False."""
        if self.is_in_gui_draw:
            self.enqueue(callback, description=description, coalesce_key=coalesce_key)
            return False
        callback()
        return True

    def drain(self, *, max_items: Optional[int] = None) -> int:
        """Execute queued callbacks in FIFO order on the owner thread."""
        executed = 0
        limit = None if max_items is None else max(0, int(max_items))
        while limit is None or executed < limit:
            with self._lock:
                if not self._queue:
                    break
                item = self._queue.pop(0)
            try:
                item.callback()
            except Exception as exc:
                from infernux.debug import Debug

                Debug.log_exception(exc)
            executed += 1
        return executed

    def clear(self) -> None:
        with self._lock:
            self._queue.clear()
