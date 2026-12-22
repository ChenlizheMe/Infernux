"""Windows privilege inspection, elevation, and launch at medium integrity."""

from __future__ import annotations

import ctypes
import logging
import os
from pathlib import Path
import subprocess
import sys
from typing import Sequence


_LOGGER = logging.getLogger(__name__)

_TOKEN_ASSIGN_PRIMARY = 0x0001
_TOKEN_DUPLICATE = 0x0002
_TOKEN_QUERY = 0x0008
_TOKEN_ADJUST_PRIVILEGES = 0x0020
_TOKEN_ADJUST_DEFAULT = 0x0080
_TOKEN_ADJUST_SESSIONID = 0x0100
_TOKEN_PRIMARY_RIGHTS = (
    _TOKEN_QUERY
    | _TOKEN_DUPLICATE
    | _TOKEN_ASSIGN_PRIMARY
    | _TOKEN_ADJUST_DEFAULT
    | _TOKEN_ADJUST_SESSIONID
)

_PROCESS_QUERY_INFORMATION = 0x0400
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_CREATE_NEW_PROCESS_GROUP = 0x00000200
_CREATE_UNICODE_ENVIRONMENT = 0x00000400
_DETACHED_PROCESS = 0x00000008
_SE_PRIVILEGE_ENABLED = 0x00000002
_SECURITY_IMPERSONATION = 2
_TOKEN_PRIMARY = 1
_TOKEN_ELEVATION_CLASS = 20
_TOKEN_INTEGRITY_LEVEL_CLASS = 25
_SECURITY_MANDATORY_HIGH_RID = 0x00003000


def _is_token_elevated_win32(token_handle: int) -> bool:
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    advapi32.GetTokenInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    advapi32.GetTokenInformation.restype = wintypes.BOOL

    elevation = wintypes.DWORD(0)
    returned = wintypes.DWORD(0)
    if advapi32.GetTokenInformation(
        token_handle,
        _TOKEN_ELEVATION_CLASS,
        ctypes.byref(elevation),
        ctypes.sizeof(elevation),
        ctypes.byref(returned),
    ):
        if elevation.value != 0:
            return True

    # Also check mandatory integrity level RID >= High (0x3000).
    needed = wintypes.DWORD(0)
    advapi32.GetTokenInformation(token_handle, _TOKEN_INTEGRITY_LEVEL_CLASS, None, 0, ctypes.byref(needed))
    if needed.value > 0:
        buffer = ctypes.create_string_buffer(needed.value)
        if advapi32.GetTokenInformation(
            token_handle,
            _TOKEN_INTEGRITY_LEVEL_CLASS,
            buffer,
            needed.value,
            ctypes.byref(needed),
        ):
            sid_ptr = ctypes.cast(buffer, ctypes.POINTER(ctypes.c_void_p)).contents.value
            if sid_ptr:
                advapi32.GetSidSubAuthorityCount.argtypes = [ctypes.c_void_p]
                advapi32.GetSidSubAuthorityCount.restype = ctypes.POINTER(ctypes.c_ubyte)
                advapi32.GetSidSubAuthority.argtypes = [ctypes.c_void_p, wintypes.DWORD]
                advapi32.GetSidSubAuthority.restype = ctypes.POINTER(wintypes.DWORD)
                count_ptr = advapi32.GetSidSubAuthorityCount(sid_ptr)
                if count_ptr and count_ptr.contents.value > 0:
                    rid_ptr = advapi32.GetSidSubAuthority(sid_ptr, count_ptr.contents.value - 1)
                    if rid_ptr and rid_ptr.contents.value >= _SECURITY_MANDATORY_HIGH_RID:
                        return True
    return False


def is_process_elevated() -> bool:
    """Return True if the current process runs elevated (High/System IL on Windows or root on POSIX)."""
    if sys.platform != "win32":
        return bool(hasattr(os, "geteuid") and os.geteuid() == 0)

    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    advapi32.OpenProcessToken.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    advapi32.OpenProcessToken.restype = wintypes.BOOL

    token = wintypes.HANDLE()
    if advapi32.OpenProcessToken(kernel32.GetCurrentProcess(), _TOKEN_QUERY, ctypes.byref(token)):
        try:
            if _is_token_elevated_win32(token.value):
                return True
        finally:
            kernel32.CloseHandle(token)

    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def relaunch_elevated(
    exe_path: str | os.PathLike[str],
    args: Sequence[str] = (),
    cwd: str | os.PathLike[str] | None = None,
) -> None:
    """Re-launch *exe_path* with UAC elevation via ``ShellExecuteW('runas')``."""
    if sys.platform != "win32":
        raise RuntimeError("UAC elevation is only supported on Windows")

    from ctypes import wintypes

    target = str(Path(exe_path).resolve())
    work_dir = str(Path(cwd).resolve()) if cwd else os.path.dirname(target)
    parameters = subprocess.list2cmdline([str(arg) for arg in (args or ())])

    shell_execute = ctypes.windll.shell32.ShellExecuteW
    shell_execute.argtypes = [
        wintypes.HWND,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        ctypes.c_int,
    ]
    shell_execute.restype = wintypes.HINSTANCE
    result = shell_execute(None, "runas", target, parameters or None, work_dir, 1)
    code = ctypes.cast(result, ctypes.c_void_p).value or 0
    if int(code) <= 32:
        raise OSError(int(code), f"UAC elevation was declined or failed for {target} (code {code})")


def _enable_privilege_best_effort(privilege_name: str) -> None:
    if sys.platform != "win32":
        return
    from ctypes import wintypes

    class LUID(ctypes.Structure):
        _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

    class LUID_AND_ATTRIBUTES(ctypes.Structure):
        _fields_ = [("Luid", LUID), ("Attributes", wintypes.DWORD)]

    class TOKEN_PRIVILEGES(ctypes.Structure):
        _fields_ = [("PrivilegeCount", wintypes.DWORD), ("Privileges", LUID_AND_ATTRIBUTES * 1)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    advapi32.OpenProcessToken.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    advapi32.OpenProcessToken.restype = wintypes.BOOL
    advapi32.LookupPrivilegeValueW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, ctypes.POINTER(LUID)]
    advapi32.LookupPrivilegeValueW.restype = wintypes.BOOL
    advapi32.AdjustTokenPrivileges.argtypes = [
        wintypes.HANDLE,
        wintypes.BOOL,
        ctypes.POINTER(TOKEN_PRIVILEGES),
        wintypes.DWORD,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    advapi32.AdjustTokenPrivileges.restype = wintypes.BOOL

    token = wintypes.HANDLE()
    if not advapi32.OpenProcessToken(
        kernel32.GetCurrentProcess(),
        _TOKEN_ADJUST_PRIVILEGES | _TOKEN_QUERY,
        ctypes.byref(token),
    ):
        return
    try:
        luid = LUID()
        if not advapi32.LookupPrivilegeValueW(None, privilege_name, ctypes.byref(luid)):
            return
        tp = TOKEN_PRIVILEGES()
        tp.PrivilegeCount = 1
        tp.Privileges[0].Luid = luid
        tp.Privileges[0].Attributes = _SE_PRIVILEGE_ENABLED
        advapi32.AdjustTokenPrivileges(token, False, ctypes.byref(tp), 0, None, None)
    finally:
        kernel32.CloseHandle(token)


def _launch_via_shell_token_win32(exe: str, args: Sequence[str], work_dir: str) -> int:
    """Duplicate Explorer's Medium-IL primary token and call CreateProcessWithTokenW."""
    from ctypes import wintypes

    class STARTUPINFOW(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("lpReserved", wintypes.LPWSTR),
            ("lpDesktop", wintypes.LPWSTR),
            ("lpTitle", wintypes.LPWSTR),
            ("dwX", wintypes.DWORD),
            ("dwY", wintypes.DWORD),
            ("dwXSize", wintypes.DWORD),
            ("dwYSize", wintypes.DWORD),
            ("dwXCountChars", wintypes.DWORD),
            ("dwYCountChars", wintypes.DWORD),
            ("dwFillAttribute", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("wShowWindow", wintypes.WORD),
            ("cbReserved2", wintypes.WORD),
            ("lpReserved2", ctypes.c_void_p),
            ("hStdInput", wintypes.HANDLE),
            ("hStdOutput", wintypes.HANDLE),
            ("hStdError", wintypes.HANDLE),
        ]

    class PROCESS_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("hProcess", wintypes.HANDLE),
            ("hThread", wintypes.HANDLE),
            ("dwProcessId", wintypes.DWORD),
            ("dwThreadId", wintypes.DWORD),
        ]

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)

    user32.GetShellWindow.argtypes = []
    user32.GetShellWindow.restype = wintypes.HWND
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD

    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    advapi32.OpenProcessToken.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    advapi32.OpenProcessToken.restype = wintypes.BOOL
    advapi32.DuplicateTokenEx.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    advapi32.DuplicateTokenEx.restype = wintypes.BOOL
    advapi32.CreateProcessWithTokenW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPCWSTR,
        wintypes.LPWSTR,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.LPCWSTR,
        ctypes.POINTER(STARTUPINFOW),
        ctypes.POINTER(PROCESS_INFORMATION),
    ]
    advapi32.CreateProcessWithTokenW.restype = wintypes.BOOL

    _enable_privilege_best_effort("SeIncreaseQuotaPrivilege")

    shell_hwnd = user32.GetShellWindow()
    if not shell_hwnd:
        raise OSError("Windows Explorer shell window is unavailable")

    shell_pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(shell_hwnd, ctypes.byref(shell_pid))
    if not shell_pid.value or shell_pid.value == os.getpid():
        raise OSError("Windows Explorer shell PID is invalid")

    shell_proc = kernel32.OpenProcess(_PROCESS_QUERY_INFORMATION, False, shell_pid.value)
    if not shell_proc:
        shell_proc = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, shell_pid.value)
    if not shell_proc:
        raise ctypes.WinError(ctypes.get_last_error())

    try:
        shell_token = wintypes.HANDLE()
        if not advapi32.OpenProcessToken(
            shell_proc,
            _TOKEN_DUPLICATE | _TOKEN_QUERY,
            ctypes.byref(shell_token),
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            if _is_token_elevated_win32(shell_token.value):
                raise OSError("Windows Explorer shell token itself is elevated")
            primary_token = wintypes.HANDLE()
            if not advapi32.DuplicateTokenEx(
                shell_token,
                _TOKEN_PRIMARY_RIGHTS,
                None,
                _SECURITY_IMPERSONATION,
                _TOKEN_PRIMARY,
                ctypes.byref(primary_token),
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                startup = STARTUPINFOW()
                startup.cb = ctypes.sizeof(STARTUPINFOW)
                proc_info = PROCESS_INFORMATION()
                cmdline = subprocess.list2cmdline([exe, *(str(a) for a in args)])
                cmdline_buf = ctypes.create_unicode_buffer(cmdline)
                if not advapi32.CreateProcessWithTokenW(
                    primary_token,
                    0,
                    exe,
                    cmdline_buf,
                    _CREATE_UNICODE_ENVIRONMENT | _CREATE_NEW_PROCESS_GROUP,
                    None,
                    work_dir,
                    ctypes.byref(startup),
                    ctypes.byref(proc_info),
                ):
                    raise ctypes.WinError(ctypes.get_last_error())
                try:
                    return int(proc_info.dwProcessId)
                finally:
                    if proc_info.hThread:
                        kernel32.CloseHandle(proc_info.hThread)
                    if proc_info.hProcess:
                        kernel32.CloseHandle(proc_info.hProcess)
            finally:
                kernel32.CloseHandle(primary_token)
        finally:
            kernel32.CloseHandle(shell_token)
    finally:
        kernel32.CloseHandle(shell_proc)


def _launch_via_com_shell_dispatch_win32(exe: str, args: Sequence[str], work_dir: str) -> None:
    """Fallback de-elevated launch via Explorer's out-of-process IShellDispatch2 COM server."""
    def _ps_literal(value: str) -> str:
        return "'" + value.replace("'", "''") + "'"

    params = subprocess.list2cmdline([str(a) for a in args]) if args else ""
    # Bind to CLSID_ShellWindows -> desktop window (SWC_DESKTOP = 8) so the
    # ShellExecute call executes inside explorer.exe's Medium-IL process, not in-proc.
    ps_script = (
        "$sw = New-Object -ComObject Shell.Application; "
        "$desktop = $sw.Windows().FindWindowSW(0, 0, 8, [ref]0, 1); "
        "if ($null -eq $desktop) { throw 'Explorer desktop automation unavailable' }; "
        f"$desktop.Document.Application.ShellExecute({_ps_literal(exe)}, {_ps_literal(params)}, {_ps_literal(work_dir)}, 'open', 1)"
    )
    powershell = str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe")
    subprocess.run(
        [powershell, "-NoProfile", "-NonInteractive", "-Command", ps_script],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        timeout=15,
        check=True,
        creationflags=0x08000000,
    )


def launch_deelevated(
    exe_path: str | os.PathLike[str],
    args: Sequence[str] = (),
    cwd: str | os.PathLike[str] | None = None,
) -> int | None:
    """Launch the executable at medium integrity so it can receive drag-and-drop events."""
    exe = str(Path(exe_path).resolve())
    if not os.path.isfile(exe):
        raise FileNotFoundError(f"Executable not found: {exe}")
    work_dir = str(Path(cwd).resolve()) if cwd else os.path.dirname(exe)
    arg_list = [str(item) for item in (args or ())]

    if sys.platform != "win32":
        proc = subprocess.Popen(
            [exe, *arg_list],
            cwd=work_dir,
            start_new_session=True,
            close_fds=True,
        )
        return proc.pid

    if not is_process_elevated():
        proc = subprocess.Popen(
            [exe, *arg_list],
            cwd=work_dir,
            creationflags=_DETACHED_PROCESS | _CREATE_NEW_PROCESS_GROUP,
            close_fds=True,
        )
        return proc.pid

    try:
        return _launch_via_shell_token_win32(exe, arg_list, work_dir)
    except Exception as token_exc:
        _LOGGER.warning("Shell-token de-elevated launch failed (%s); trying IShellDispatch2 fallback", token_exc)

    try:
        _launch_via_com_shell_dispatch_win32(exe, arg_list, work_dir)
        return None
    except Exception as com_exc:
        _LOGGER.warning("IShellDispatch2 de-elevated launch failed (%s); falling back to Popen", com_exc)

    proc = subprocess.Popen(
        [exe, *arg_list],
        cwd=work_dir,
        creationflags=_DETACHED_PROCESS | _CREATE_NEW_PROCESS_GROUP,
        close_fds=True,
    )
    return proc.pid


__all__ = [
    "is_process_elevated",
    "launch_deelevated",
    "relaunch_elevated",
]
