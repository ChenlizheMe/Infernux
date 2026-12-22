"""Shared stdlib-only project ownership protocol for Hub and engine hosts.

The stable guard file serializes short metadata transactions. The JSON document
identifies the live owner and creation-time identity between transactions, while
a persistent non-inherited kernel byte-range lease (.infernux-engine-lock.lease)
is held open by the running owner process so abnormal exits (SIGKILL, access
violation, power loss) release ownership instantaneously without PID-reuse
ghost locks.
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from functools import cache


LOCK_NAME = ".infernux-engine-lock.json"
GUARD_NAME = ".infernux-engine-lock.guard"
LEASE_NAME = ".infernux-engine-lock.lease"

_ERROR_FILE_NOT_FOUND = 2
_ERROR_PATH_NOT_FOUND = 3
_ERROR_ACCESS_DENIED = 5
_ERROR_SHARING_VIOLATION = 32
_ERROR_LOCK_VIOLATION = 33
_ERROR_INVALID_PARAMETER = 87
_STILL_ACTIVE = 259

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_GENERIC_READ_WRITE = 0x80000000 | 0x40000000
_FILE_SHARE_ALL = 0x00000001 | 0x00000002 | 0x00000004
_OPEN_EXISTING = 3
_OPEN_ALWAYS = 4
_FILE_ATTRIBUTE_NORMAL = 0x00000080
_LOCKFILE_FAIL_IMMEDIATELY = 0x00000001
_LOCKFILE_EXCLUSIVE_LOCK = 0x00000002

_lease_registry_lock = threading.Lock()
_held_leases: dict[str, tuple[int, str]] = {}


def _native_fs_path(path: str) -> str:
    if os.name != "nt" or path.startswith("\\\\?\\") or len(path) < 248:
        return path
    absolute = os.path.abspath(path)
    if absolute.startswith("\\\\"):
        return "\\\\?\\UNC\\" + absolute[2:]
    return "\\\\?\\" + absolute


@cache
def _windows_api():
    from ctypes import wintypes

    class FileTime(ctypes.Structure):
        _fields_ = [
            ("dwLowDateTime", wintypes.DWORD),
            ("dwHighDateTime", wintypes.DWORD),
        ]

    class Overlapped(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_size_t),
            ("InternalHigh", ctypes.c_size_t),
            ("Offset", wintypes.DWORD),
            ("OffsetHigh", wintypes.DWORD),
            ("hEvent", wintypes.HANDLE),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.LockFileEx.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(Overlapped),
    ]
    kernel.LockFileEx.restype = wintypes.BOOL
    kernel.UnlockFileEx.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(Overlapped),
    ]
    kernel.UnlockFileEx.restype = wintypes.BOOL
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.GetExitCodeProcess.restype = wintypes.BOOL
    kernel.GetProcessTimes.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(FileTime),
        ctypes.POINTER(FileTime),
        ctypes.POINTER(FileTime),
        ctypes.POINTER(FileTime),
    ]
    kernel.GetProcessTimes.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    return kernel, Overlapped, FileTime


def is_pid_running(pid: int) -> bool:
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    if sys.platform == "win32":
        from ctypes import wintypes

        kernel, _, _ = _windows_api()
        handle = kernel.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            error = ctypes.get_last_error()
            if error == _ERROR_INVALID_PARAMETER:  # No such process.
                return False
            if error == _ERROR_ACCESS_DENIED:  # Live protected/higher-privilege process owns PID.
                return True
            raise ctypes.WinError(error)
        try:
            code = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                error = ctypes.get_last_error()
                if error == _ERROR_ACCESS_DENIED:
                    return True
                raise ctypes.WinError(error)
            return code.value == _STILL_ACTIVE
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _process_create_time_100ns_ex(pid: int) -> tuple[int | None, bool]:
    """Return ``(create_time_100ns, access_denied)`` for *pid*."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return None, False
    if sys.platform == "win32":
        from ctypes import wintypes

        kernel, _, FileTime = _windows_api()
        handle = kernel.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            error = ctypes.get_last_error()
            return None, error == _ERROR_ACCESS_DENIED
        try:
            code = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value != _STILL_ACTIVE:
                return None, False
            created, exited, kernel_time, user_time = FileTime(), FileTime(), FileTime(), FileTime()
            if not kernel.GetProcessTimes(
                handle,
                ctypes.byref(created),
                ctypes.byref(exited),
                ctypes.byref(kernel_time),
                ctypes.byref(user_time),
            ):
                return None, ctypes.get_last_error() == _ERROR_ACCESS_DENIED
            timestamp = (int(created.dwHighDateTime) << 32) | int(created.dwLowDateTime)
            return (timestamp if timestamp > 0 else None), False
        finally:
            kernel.CloseHandle(handle)

    stat_path = f"/proc/{pid}/stat"
    if os.path.exists("/proc"):
        try:
            with open(stat_path, "r", encoding="utf-8", errors="replace") as stream:
                raw = stream.read()
            fields = raw.rpartition(")")[2].split()
            ticks = int(fields[19])
            hz = max(1, int(os.sysconf("SC_CLK_TCK")))
            return max(1, (ticks * 10_000_000) // hz), False
        except FileNotFoundError:
            return None, False
        except PermissionError:
            return None, True
        except (IndexError, OSError, ValueError):
            pass

    try:
        env = dict(os.environ, LC_ALL="C")
        completed = subprocess.run(
            ["ps", "-o", "lstart=", "-p", str(pid)],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
            check=False,
        )
        text = (completed.stdout or "").strip()
        if completed.returncode == 0 and text:
            parsed = time.strptime(" ".join(text.split()), "%a %b %d %H:%M:%S %Y")
            epoch_seconds = int(time.mktime(parsed))
            return max(1, epoch_seconds * 10_000_000), False
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return None, False


def process_create_time_100ns(pid: int) -> int | None:
    """Return the OS process creation timestamp in 100-ns units, or ``None``."""
    timestamp, _denied = _process_create_time_100ns_ex(pid)
    return timestamp


def lock_path(project: str) -> str:
    return os.path.join(os.path.realpath(project), "ProjectSettings", LOCK_NAME)


def lease_path(project: str) -> str:
    return os.path.join(os.path.realpath(project), "ProjectSettings", LEASE_NAME)


def _close_raw_lease_handle(handle_or_fd: int) -> None:
    if os.name == "nt":
        kernel, _, _ = _windows_api()
        kernel.CloseHandle(handle_or_fd)
    else:
        try:
            os.close(handle_or_fd)
        except OSError:
            pass


def _acquire_lease(project: str, token: str) -> None:
    """Acquire a persistent non-inherited kernel handle lease on the lease file."""
    target = lease_path(project)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    key = os.path.normcase(target)
    with _lease_registry_lock:
        existing = _held_leases.get(key)
        if existing is not None:
            old_handle, old_token = existing
            if old_token == token:
                return
            del _held_leases[key]
            _close_raw_lease_handle(old_handle)

        if os.name == "nt":
            kernel, _, _ = _windows_api()
            invalid_handle = ctypes.c_void_p(-1).value
            # Open a non-inheritable handle with FILE_SHARE_READ.
            # Hold the lease through the handle for its lifetime.
            # This avoids byte-range locking and releases the lease on process exit.
            handle = kernel.CreateFileW(
                _native_fs_path(target),
                _GENERIC_READ_WRITE,
                0x00000001,  # FILE_SHARE_READ only
                None,
                _OPEN_ALWAYS,
                _FILE_ATTRIBUTE_NORMAL,
                None,
            )
            if not handle or handle == invalid_handle:
                err = ctypes.get_last_error()
                if err in (_ERROR_SHARING_VIOLATION, _ERROR_LOCK_VIOLATION, _ERROR_ACCESS_DENIED):
                    raise RuntimeError(f"Project is already open in another Infernux process:\n{project}")
                raise ctypes.WinError(err)
            _held_leases[key] = (int(handle), token)
        else:
            import fcntl

            flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0)
            fd = os.open(target, flags, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                os.close(fd)
                raise RuntimeError(f"Project is already open in another Infernux process:\n{project}") from exc
            except BaseException:
                os.close(fd)
                raise
            _held_leases[key] = (fd, token)


def _release_lease(project: str, token: str | None = None) -> None:
    """Release this process's held kernel lease for *project*, if any."""
    key = os.path.normcase(lease_path(project))
    with _lease_registry_lock:
        existing = _held_leases.get(key)
        if existing is None:
            return
        handle_or_fd, held_token = existing
        if token is not None and held_token != token:
            return
        del _held_leases[key]
    _close_raw_lease_handle(handle_or_fd)


def is_lease_held(project: str) -> bool:
    """Non-blocking kernel probe returning True iff an active owner holds the lease."""
    target = lease_path(project)
    if not os.path.isfile(target):
        return False
    if os.name == "nt":
        kernel, _, _ = _windows_api()
        invalid_handle = ctypes.c_void_p(-1).value
        # Probe with GENERIC_WRITE (0x40000000) + full sharing: an active owner
        # holding the file with FILE_SHARE_READ-only immediately yields
        # ERROR_SHARING_VIOLATION without issuing byte-range lock IRPs.
        handle = kernel.CreateFileW(
            _native_fs_path(target),
            0x40000000,  # GENERIC_WRITE
            _FILE_SHARE_ALL,
            None,
            _OPEN_EXISTING,
            _FILE_ATTRIBUTE_NORMAL,
            None,
        )
        if not handle or handle == invalid_handle:
            err = ctypes.get_last_error()
            if err in (_ERROR_FILE_NOT_FOUND, _ERROR_PATH_NOT_FOUND):
                return False
            if err in (_ERROR_SHARING_VIOLATION, _ERROR_LOCK_VIOLATION):
                return True
            return False
        kernel.CloseHandle(handle)
        return False
    else:
        import fcntl

        try:
            fd = os.open(target, os.O_RDWR | getattr(os, "O_CLOEXEC", 0))
        except FileNotFoundError:
            return False
        except PermissionError:
            return True
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True
        finally:
            os.close(fd)


def _cleanup_unheld_lease_file(project: str) -> None:
    target = lease_path(project)
    if os.path.isfile(target) and not is_lease_held(project):
        try:
            os.remove(target)
        except OSError:
            pass


@contextmanager
def _guard(path: str):
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    # Keep the guard outside managed roots such as ProjectSettings, which a
    # checkpoint can replace as a directory. Its filesystem identity is stable.
    guard_file = os.path.join(os.path.dirname(directory), GUARD_NAME)
    open_flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOINHERIT", 0) | getattr(os, "O_CLOEXEC", 0)
    descriptor = os.open(_native_fs_path(guard_file), open_flags, 0o600)
    try:
        if os.name == "nt":
            import msvcrt

            kernel, Overlapped, _ = _windows_api()
            offset = Overlapped()
            # Synchronous handle: the kernel waits for this byte, with no
            # polling/backoff. It is valid to lock beyond an empty file's EOF.
            if not kernel.LockFileEx(msvcrt.get_osfhandle(descriptor), _LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, ctypes.byref(offset)):
                raise ctypes.WinError(ctypes.get_last_error())
        else:
            import fcntl

            fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        # Closing this non-inherited handle releases the OS lock, including
        # abnormal exits. Never unlink the guard: that could split ownership.
        os.close(descriptor)


def _read(path: str) -> dict | None:
    try:
        with open(_native_fs_path(path), "r", encoding="utf-8") as stream:
            value = json.load(stream)
    except FileNotFoundError:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"project lock must contain a JSON object: {path}")
    pid, token = value.get("pid"), value.get("token")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0 or not isinstance(token, str) or not token:
        raise ValueError(f"project lock has invalid process identity: {path}")
    return value


def _publish(path: str, payload: dict) -> None:
    descriptor, temporary = tempfile.mkstemp(
        prefix=".infernux-engine-lock.",
        suffix=".tmp",
        dir=_native_fs_path(os.path.dirname(path)),
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False)
        os.replace(temporary, _native_fs_path(path))
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _payload(
    project: str,
    pid: int,
    token: str,
    mode: str,
    state: str,
    *,
    lease: bool = False,
) -> dict:
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0 or not isinstance(token, str) or not token:
        raise ValueError("project lock requires a positive process ID and nonempty token")
    doc = dict(
        pid=pid,
        token=token,
        mode=mode,
        state=state,
        project_path=os.path.realpath(project),
    )
    ctime = process_create_time_100ns(pid)
    if ctime is not None:
        doc["create_time_100ns"] = ctime
    if lease:
        doc["lease"] = True
    return doc


def _is_lock_owner_alive(project: str, current: dict, probe) -> bool:
    """Determine whether *current* still represents the live lock owner."""
    pid = current["pid"]
    if not probe(pid):
        return False

    # Running owners hold an exclusive OS byte-range lease on .infernux-engine-lock.lease.
    # If that kernel lock is gone, the owner crashed/exited regardless of PID reuse.
    if current.get("lease") is True and not is_lease_held(project):
        return False

    expected_ctime = current.get("create_time_100ns")
    if not isinstance(expected_ctime, bool) and isinstance(expected_ctime, int) and expected_ctime > 0:
        actual_ctime, access_denied = _process_create_time_100ns_ex(pid)
        if actual_ctime is not None and actual_ctime != expected_ctime:
            return False
        if access_denied and not is_lease_held(project):
            return False

    return True


def read_lock(project: str, *, probe=is_pid_running) -> dict | None:
    path = lock_path(project)
    if not os.path.isdir(_native_fs_path(os.path.dirname(path))):
        return None
    with _guard(path):
        current = _read(path)
        if current is not None and not _is_lock_owner_alive(project, current, probe):
            os.remove(_native_fs_path(path))
            _cleanup_unheld_lease_file(project)
            return None
        return current


def claim(project: str, token: str, mode: str, *, probe=is_pid_running, require_reservation=False) -> str:
    """Claim a free project, or consume this launcher's one-use reservation."""
    path = lock_path(project)
    payload = _payload(project, os.getpid(), token, mode, "running", lease=True)
    with _guard(path):
        current = _read(path)
        handoff = (
            current is not None
            and current["token"] == token
            and (
                (current.get("state") == "preparing" and current["pid"] == os.getppid())
                or (current.get("state") == "launching" and current["pid"] == os.getpid())
            )
        )
        if require_reservation and not handoff:
            raise RuntimeError(f"Project launch reservation is no longer available:\n{project}")
        if current is not None and _is_lock_owner_alive(project, current, probe):
            if not handoff:
                raise RuntimeError(f"Project is already open in another Infernux process:\n{project}")
        _acquire_lease(project, token)
        try:
            _publish(path, payload)
        except BaseException:
            _release_lease(project, token)
            raise
    return path


def reserve(project: str, pid: int, token: str, mode: str, state: str, *, probe=is_pid_running) -> str:
    """Reserve preparation, then transfer only that reservation to its child."""
    path = lock_path(project)
    payload = _payload(project, pid, token, mode, state, lease=False)
    with _guard(path):
        current = _read(path)
        if state == "launching" and (current is None or current["token"] != token):
            raise RuntimeError(f"Project launch reservation is no longer available:\n{project}")
        if current is not None and _is_lock_owner_alive(project, current, probe):
            if current["token"] != token:
                raise RuntimeError(f"Project is already open in another Infernux process:\n{project}")
            # The child can claim before Popen returns to Hub. Never downgrade
            # its running state or overwrite another process with this token.
            if current["pid"] == pid and current.get("state") == "running" and state == "launching":
                return path
            if current["pid"] != os.getpid() or (
                current.get("state") != "preparing" and not (pid == os.getpid() and state == "preparing")
            ):
                raise RuntimeError(f"Project is already open in another Infernux process:\n{project}")
        if pid == os.getpid() and state == "preparing":
            _release_lease(project)
        _publish(path, payload)
    return path


def begin_restart_handoff(
    project: str,
    new_token: str,
    mode: str = "editor",
    *,
    probe=is_pid_running,
) -> str:
    """Atomically transition this process's active lock into a restart reservation.

    Rotating to *new_token* under the guard ensures teardown's ``remove_lock``
    for the retiring session token leaves the reservation intact, eliminating
    any unowned gap before ``atexit`` transfers the reservation to the child.
    """
    path = lock_path(project)
    payload = _payload(project, os.getpid(), new_token, mode, "preparing", lease=False)
    with _guard(path):
        current = _read(path)
        if current is not None and _is_lock_owner_alive(project, current, probe):
            if current["pid"] != os.getpid():
                raise RuntimeError(f"Project is already open in another Infernux process:\n{project}")
        _release_lease(project)
        _publish(path, payload)
    return path


def remove_lock(path: str, token: str | None, *, probe=is_pid_running) -> bool:
    """Retire our lease, or our stopped child's lease, under the same guard."""
    if not path or not token:
        return False
    directory = os.path.dirname(path)
    if not os.path.isdir(_native_fs_path(directory)):
        return False
    project = os.path.dirname(directory)
    with _guard(path):
        current = _read(path)
        if current is None or current["token"] != token:
            _release_lease(project, token)
            return False
        if current["pid"] != os.getpid() and _is_lock_owner_alive(project, current, probe):
            return False
        _release_lease(project, token)
        os.remove(_native_fs_path(path))
        _cleanup_unheld_lease_file(project)
        return True
