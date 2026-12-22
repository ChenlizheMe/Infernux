"""Thread-safe status feed shared by editor background operations.

Status producers use a stable ``source`` name. Concurrent producers no longer
erase each other: the highest-priority active source is shown in the native
status bar, and a lower-priority status becomes visible again when it finishes.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections import deque
import threading
import time


@dataclass(frozen=True, slots=True)
class _StatusEntry:
    text: str
    progress: float
    kind: str
    expire_at: float
    priority: int
    sequence: int


class EngineStatus:
    """Global, source-aware engine activity indicator."""

    _lock = threading.RLock()
    _entries: dict[str, _StatusEntry] = {}
    _sequence: int = 0
    _notifications = deque(maxlen=32)

    @classmethod
    def _store(
        cls,
        text: str,
        progress: float,
        kind: str,
        expire_at: float,
        source: str,
        priority: int,
    ) -> None:
        source = source or "default"
        with cls._lock:
            cls._sequence += 1
            cls._entries[source] = _StatusEntry(
                text=str(text),
                progress=float(progress),
                kind=str(kind),
                expire_at=float(expire_at),
                priority=int(priority),
                sequence=cls._sequence,
            )
            if expire_at > 0.0 and kind in ("success", "error"):
                cls._notifications.append((cls._sequence, str(text), str(kind), source))

    @classmethod
    def take_notifications(cls):
        """Consume completion events once, independent of activity priorities."""
        with cls._lock:
            messages = tuple(cls._notifications)
            cls._notifications.clear()
            return messages

    @classmethod
    def set(
        cls,
        text: str,
        progress: float = -1.0,
        kind: str | None = None,
        *,
        source: str = "default",
        priority: int = 0,
    ) -> None:
        """Set a persistent status for one producer."""
        resolved_kind = kind or ("progress" if progress >= 0.0 else "activity")
        cls._store(text, progress, resolved_kind, 0.0, source, priority)

    @classmethod
    def update_activity(cls, source: str, stage: tuple[str, float | None] | None, *, priority: int) -> None:
        """Project the current state of an operation that is owned elsewhere."""
        if stage is None:
            cls.clear(source=source)
            return
        text, fraction = stage
        progress = -1.0 if fraction is None else fraction
        kind = "activity" if fraction is None else "progress"
        with cls._lock:
            previous = cls._entries.get(source)
            if (previous is not None and not previous.expire_at
                    and (previous.text, previous.progress, previous.kind, previous.priority)
                    == (text, progress, kind, priority)):
                return
            cls._store(text, progress, kind, 0.0, source, priority)

    @classmethod
    def flash(
        cls,
        text: str,
        progress: float = -1.0,
        duration: float = 1.5,
        kind: str | None = None,
        *,
        source: str = "default",
        priority: int = 0,
    ) -> None:
        """Set a status for one producer that expires after ``duration``."""
        if kind is not None:
            resolved_kind = kind
        elif progress >= 1.0:
            resolved_kind = "success"
        elif progress == 0.0:
            resolved_kind = "error"
        else:
            resolved_kind = "activity"
        cls._store(
            text,
            progress,
            resolved_kind,
            time.monotonic() + max(0.0, float(duration)),
            source,
            priority,
        )

    @classmethod
    def clear(cls, *, source: str | None = None) -> None:
        """Clear one producer, or every producer when ``source`` is omitted."""
        with cls._lock:
            if source is None:
                cls._entries.clear()
                cls._notifications.clear()
            else:
                cls._entries.pop(source or "default", None)

    @classmethod
    def _current_locked(cls, source: str | None = None) -> _StatusEntry | None:
        now = time.monotonic()
        expired = [
            source
            for source, entry in cls._entries.items()
            if entry.expire_at > 0.0 and now >= entry.expire_at
        ]
        for expired_source in expired:
            cls._entries.pop(expired_source, None)
        if source is not None:
            return cls._entries.get(source or "default")
        if not cls._entries:
            return None
        return max(cls._entries.values(), key=lambda entry: (entry.priority, entry.sequence))

    @classmethod
    def get(cls, *, source: str | None = None) -> tuple[str, float, str]:
        """Return one producer's status or the highest-priority active status."""
        with cls._lock:
            current = cls._current_locked(source)
            if current is None:
                return "", -1.0, "idle"
            return current.text, current.progress, current.kind

    @classmethod
    def is_active(cls) -> bool:
        with cls._lock:
            return cls._current_locked() is not None
