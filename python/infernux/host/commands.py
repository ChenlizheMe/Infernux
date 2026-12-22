"""Owner-thread dispatch shared by automation transports and Host services."""

from __future__ import annotations

import queue
import threading
import time
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from typing import Any, Callable
from weakref import WeakSet


class CommandTimeoutError(TimeoutError):
    def __init__(self, name: str, *, may_have_applied: bool):
        self.may_have_applied = may_have_applied
        state = "while execution continues" if may_have_applied else "before execution"
        super().__init__(f"Host command timed out {state}: {name}")


class CommandFuture:
    def __init__(self, name: str, *, timeout_ms: int = 30000):
        self.name = str(name)
        self._event = threading.Event()
        self._result: Any = None
        self._error: BaseException | None = None
        self._lock = threading.Lock()
        self._cancelled = False
        self._running = False
        self._deadline = time.monotonic() + max(int(timeout_ms), 1) / 1000.0

    def set_result(self, value: Any) -> None:
        with self._lock:
            if self._cancelled or self._event.is_set():
                return
            self._result = value
            self._event.set()

    def set_error(self, error: BaseException) -> None:
        with self._lock:
            if self._cancelled or self._event.is_set():
                return
            self._error = error
            self._event.set()

    def cancel(self, reason: str = "Host command timed out before execution.") -> bool:
        return self._cancel(reason, pending_only=True)

    def _cancel(self, reason: str, *, pending_only: bool) -> bool:
        with self._lock:
            if self._event.is_set() or (pending_only and self._running):
                return False
            self._cancelled = True
            self._error = TimeoutError(f"{reason} ({self.name})")
            self._event.set()
            return True

    def can_execute(self) -> bool:
        with self._lock:
            return self._can_execute_locked()

    def _begin_execute(self) -> bool:
        with self._lock:
            if not self._can_execute_locked():
                return False
            self._running = True
            return True

    def _can_execute_locked(self) -> bool:
        if self._cancelled or self._event.is_set():
            return False
        if time.monotonic() >= self._deadline:
            self._cancelled = True
            self._error = CommandTimeoutError(self.name, may_have_applied=False)
            self._event.set()
            return False
        return True

    def result(self, timeout: float | None = None) -> Any:
        if not self._event.wait(timeout):
            cancelled = self._cancel("Host command timed out before execution.", pending_only=True)
            if cancelled or not self._event.is_set():
                raise CommandTimeoutError(self.name, may_have_applied=not cancelled)
        if self._error is not None:
            raise self._error
        return self._result


class CommandOwner:
    """A service lifetime owns only the commands submitted in its scope."""

    def __init__(self, name: str, *, timeout_ms: int = 30000) -> None:
        if type(timeout_ms) is not int or timeout_ms <= 0:
            raise ValueError("Host command timeout must be a positive integer")
        self.name = str(name)
        self.timeout_ms = timeout_ms
        self._lock = threading.Lock()
        self._closed = False
        self._futures: WeakSet[CommandFuture] = WeakSet()

    def _accept(self, future: CommandFuture) -> bool:
        with self._lock:
            if not self._closed:
                self._futures.add(future)
                return True
        future.cancel(f"Host service stopped: {self.name}")
        return False

    def close(self) -> None:
        with self._lock:
            self._closed = True
            futures = tuple(self._futures)
        for future in futures:
            future._cancel(f"Host service stopped: {self.name}", pending_only=True)


_COMMAND_OWNER: ContextVar[CommandOwner | None] = ContextVar("host_command_owner", default=None)


@contextmanager
def command_owner_scope(owner: CommandOwner):
    token = _COMMAND_OWNER.set(owner)
    try:
        yield
    finally:
        _COMMAND_OWNER.reset(token)


class MainThreadCommandQueue:
    """Process singleton drained by graphical and headless engine ticks."""

    _instance: "MainThreadCommandQueue | None" = None

    def __init__(self) -> None:
        self._queue: queue.Queue[tuple[str, Callable[[], Any], CommandFuture | None, Any, Any]] = (
            queue.Queue()
        )
        self._main_thread_id: int | None = None
        self._owner_lock = threading.Lock()
        self._wake_callback: Callable[[], None] | None = None

    @classmethod
    def instance(cls) -> "MainThreadCommandQueue":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def submit(
        self, name: str, fn: Callable[[], Any], *, timeout_ms: int = 30000
    ) -> CommandFuture:
        future = CommandFuture(name, timeout_ms=timeout_ms)
        from infernux.engine.reload.owners import owner_for

        reload_owner = owner_for(fn)
        lifetime = reload_owner.child() if reload_owner is not None else None
        if lifetime is not None:
            lifetime.add_cleanup(lambda: future.cancel("Current source was retired."))
        command_owner = _COMMAND_OWNER.get()
        if command_owner is not None and not command_owner._accept(future):
            if lifetime is not None:
                lifetime.close()
            return future
        with self._owner_lock:
            owner_thread_id = self._main_thread_id
            wake_callback = self._wake_callback
        if owner_thread_id == threading.get_ident():
            self._execute(fn, future, reload_owner, lifetime)
            return future
        self._queue.put((name, fn, future, reload_owner, lifetime))
        if wake_callback is not None:
            try:
                wake_callback()
            except BaseException as exc:
                future.cancel(f"Host command could not wake its owner thread: {exc}")
        return future

    def post(self, name: str, fn: Callable[[], Any]) -> None:
        """Post engine-owned work to the next drain, even from its owner thread."""
        from infernux.engine.reload.owners import owner_for

        reload_owner = owner_for(fn)
        lifetime = reload_owner.child() if reload_owner is not None else None
        self._queue.put((str(name), fn, None, reload_owner, lifetime))
        with self._owner_lock:
            wake_callback = self._wake_callback
        if wake_callback is not None:
            wake_callback()

    @staticmethod
    def _execute(fn, future, reload_owner, lifetime) -> None:
        from contextlib import nullcontext

        if future is None:
            try:
                with reload_owner.enter() if reload_owner is not None else nullcontext():
                    fn()
            except Exception as error:
                from infernux.debug import Debug

                Debug.log_error(f"Host command failed: {error}")
            finally:
                if lifetime is not None:
                    lifetime.close()
            return
        try:
            if future._begin_execute():
                with reload_owner.enter() if reload_owner is not None else nullcontext():
                    future.set_result(fn())
        except BaseException as exc:
            future.set_error(exc)
        finally:
            if lifetime is not None:
                lifetime.close()

    def set_wake_callback(self, callback: Callable[[], None] | None) -> None:
        """Set the owner-loop wake edge used after background submissions."""
        if callback is not None and not callable(callback):
            raise TypeError("main-thread command wake callback must be callable")
        with self._owner_lock:
            self._wake_callback = callback

    def run_sync(
        self, name: str, fn: Callable[[], Any], *, timeout_ms: int | None = None,
        await_completion: bool = False,
    ) -> Any:
        if timeout_ms is None:
            owner = _COMMAND_OWNER.get()
            timeout_ms = owner.timeout_ms if owner is not None else 30000
        timeout = max(timeout_ms, 1) / 1000.0
        deadline = time.monotonic() + timeout if await_completion else None
        value = self.submit(name, fn, timeout_ms=timeout_ms).result(timeout=timeout)
        if deadline is not None:
            from concurrent.futures import Future

            if isinstance(value, Future):
                try:
                    return value.result(timeout=max(0, deadline - time.monotonic()))
                except TimeoutError as exc:
                    if value.done():
                        return value.result()
                    raise CommandTimeoutError(name, may_have_applied=True) from exc
        return value

    def bind_owner_thread(self) -> None:
        with self._owner_lock:
            thread_id = threading.get_ident()
            if self._main_thread_id is not None and self._main_thread_id != thread_id:
                raise RuntimeError("Host commands can only be drained by the engine owner thread")
            self._main_thread_id = thread_id

    def drain(self, max_commands: int | None = 16, *, can_continue=None, batch_scope=None) -> int:
        self.bind_owner_thread()
        processed = 0
        # Callback-posted commands wait for another safe point; never recurse
        # through Awake/Start/OnDestroy in this drain.
        queued = self._queue.qsize()
        admitted = queued if max_commands is None else min(max(int(max_commands), 0), queued)
        if not admitted:
            return 0
        with batch_scope() if batch_scope is not None else nullcontext():
            for _ in range(admitted):
                if can_continue is not None and not can_continue():
                    break
                try:
                    _name, fn, future, reload_owner, lifetime = self._queue.get_nowait()
                except queue.Empty:
                    break
                self._execute(fn, future, reload_owner, lifetime)
                processed += 1
        return processed

    def cancel_pending(self, reason: str = "Host service stopped.") -> int:
        cancelled = 0
        while True:
            try:
                _name, _fn, future, _owner, _lifetime = self._queue.get_nowait()
            except queue.Empty:
                break
            if future is not None:
                cancelled += int(future.cancel(reason))
        return cancelled

    def wait_until_ready(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + max(float(timeout), 0.0)
        while time.monotonic() < deadline:
            with self._owner_lock:
                ready = self._main_thread_id is not None
            if ready:
                return True
            time.sleep(0.01)
        with self._owner_lock:
            return self._main_thread_id is not None

    def release_owner(self, reason: str = "Host owner thread stopped.") -> int:
        cancelled = self.cancel_pending(reason)
        with self._owner_lock:
            self._main_thread_id = None
            self._wake_callback = None
        return cancelled


__all__ = ["CommandFuture", "MainThreadCommandQueue"]
