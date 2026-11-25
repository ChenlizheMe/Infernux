"""
Debug - Unity-style debug utility for infernux.

Provides logging methods that output to the Console Panel.
Supports Log, Warning, Error levels with timestamps and stack traces.

Unified error policy
--------------------
Every caught exception belongs to exactly one tier:

* ``Debug.report_script_error`` - a user script callback failed. One owned
  diagnostic retains its traceback and repeat count until that callback
  succeeds or its owner is retired.
* ``Debug.report_internal_error`` - an engine or editor failure. Historical
  reports retain the first traceback and periodic repeat counts.
* ``Debug.report_recovered`` / ``Debug.log_suppressed`` - a deliberately
  recovered failure (optional feature, best-effort tooling). Visible as a
  warning with the first traceback, then counted.

Main-path code does not swallow exceptions: it either lets them propagate or
routes them through one of the three tiers above. A catch site that does not
report is a bug.

Usage:
    from infernux.debug import Debug
    
    Debug.log("Hello, World!")
    Debug.log_warning("This is a warning")
    Debug.log_error("This is an error")
    
    # With context object
    Debug.log("Player position updated", context=player)
"""

import traceback
import os
import weakref
from copy import copy
from collections import deque
from datetime import datetime
from enum import Enum, auto
from threading import RLock
from typing import Any, Optional, List, Callable
from dataclasses import dataclass


class LogType(Enum):
    """Log message types matching Unity's LogType."""
    LOG = auto()
    WARNING = auto()
    ERROR = auto()
    ASSERT = auto()
    EXCEPTION = auto()


class _LogContext:
    """Observe a live context without retaining its Scene and native resources."""

    def __get__(self, instance, owner=None):
        if instance is None:
            return None
        reference = instance.__dict__.get("_context_ref")
        return reference() if reference is not None else None

    def __set__(self, instance, value):
        instance.__dict__["_context_handle"] = None
        if value is not None:
            from infernux.components.component import InxComponent
            from infernux.lib import Component, GameObject

            if isinstance(value, InxComponent):
                owner = value._try_get_game_object()
            elif isinstance(value, Component):
                owner = value.game_object if value else None
            else:
                owner = value if isinstance(value, GameObject) and value else None
            if owner is not None:
                instance.__dict__["_context_handle"] = owner.handle
        try:
            reference = weakref.ref(value) if value is not None else None
        except TypeError:
            # Containers and other non-weakrefable values cannot provide a
            # non-owning navigation target. The message remains available.
            reference = None
        instance.__dict__["_context_ref"] = reference


@dataclass
class LogEntry:
    """A retained message with an optional weak, live-object context.

    ``context`` becomes None after its owner is collected. Non-weakrefable
    values do not become navigation targets and are never retained.
    """
    message: str
    log_type: LogType
    timestamp: datetime
    stack_trace: str = ""
    context: Any = _LogContext()
    internal: bool = False
    source_file: str = ""
    source_line: int = 0
    diagnostic_owner: str = ""
    diagnostic_key: str = ""
    occurrences: int = 1
    
    def get_formatted_time(self) -> str:
        """Get formatted timestamp string."""
        return self.timestamp.strftime("%H:%M:%S.%f")[:-3]
    
    def get_icon(self) -> str:
        """Get icon/prefix for the log type."""
        icons = {
            LogType.LOG: "[I]",
            LogType.WARNING: "[W]",
            LogType.ERROR: "[E]",
            LogType.ASSERT: "[A]",
            LogType.EXCEPTION: "[!]",
        }
        return icons.get(self.log_type, "-")


def _sanitize_text(value: Any) -> str:
    """Normalize arbitrary text into a stable Unicode string."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        text = value.decode('utf-8', errors='replace')
    else:
        text = str(value)
    text = text.replace('\x00', '�')
    return text.encode('utf-8', errors='replace').decode('utf-8', errors='replace')


def _safe_stream_write(stream, text: str) -> None:
    """Write text to a console stream without crashing on local code pages."""
    if stream is None:
        return
    text = _sanitize_text(text)
    encoding = getattr(stream, 'encoding', None) or 'utf-8'
    try:
        stream.write(text + os.linesep)
    except (UnicodeEncodeError, OSError):
        try:
            if hasattr(stream, 'buffer'):
                stream.buffer.write((text + os.linesep).encode(encoding, errors='replace'))
                stream.flush()
            else:
                stream.write((text + os.linesep).encode(encoding, errors='replace').decode(encoding, errors='replace'))
        except (UnicodeEncodeError, OSError):
            pass


class DebugConsole:
    """
    Central debug console that stores log entries.
    This is a singleton that can be accessed by the ConsolePanel.
    """
    
    _instance: Optional['DebugConsole'] = None

    def __init__(self):
        from infernux.engine.runtime_dispatch import ReloadableCallbackRegistry

        self._entries: deque[LogEntry] = deque()
        self._max_entries: int = 1000
        self._listener_registry = ReloadableCallbackRegistry()
        self._native_console = None  # C++ ConsolePanel (set by bootstrap)
        self._project_root = ""
        self._native_bridge_lock = RLock()
        self._pending_native_entries = deque()
        self._diagnostics: dict[tuple[str, str], LogEntry] = {}
        # Scripts count one owned callback operation. Unowned internal and
        # recovered exceptions retain the first and periodic history entries.
        self._report_counts: dict[tuple[str, str, str, str], int] = {}

        # Counters for quick filtering
        self._log_count: int = 0
        self._warning_count: int = 0
        self._error_count: int = 0
        DebugConsole._instance = self

    @classmethod
    def instance(cls) -> 'DebugConsole':
        """Get or create the singleton instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    def add_listener(self, callback: Callable[[LogEntry], None]):
        """Add a listener to be notified of new log entries."""
        self._listener_registry.add_listener(callback)
    
    def remove_listener(self, callback: Callable[[LogEntry], None]):
        """Remove a log listener."""
        self._listener_registry.remove_listener(callback)

    def set_native_console(self, native_console):
        """Attach the C++ ConsolePanel and publish retained early diagnostics once."""
        with self._native_bridge_lock:
            self._native_console = native_console
            if native_console is not None:
                self._project_root = native_console.project_root
                while self._pending_native_entries:
                    self._forward_native_entry(self._pending_native_entries[0])
                    self._pending_native_entries.popleft()
                for entry in self._diagnostics.values():
                    self._forward_native_entry(entry)

    def _forward_native_entry(self, entry: LogEntry):
        level = self._get_level_map().get(entry.log_type)
        if level is not None:
            if entry.diagnostic_owner:
                self._native_console.set_diagnostic(
                    entry.diagnostic_owner, entry.diagnostic_key, level, entry.message,
                    entry.stack_trace, entry.source_file, entry.source_line,
                    entry.__dict__["_context_handle"], entry.occurrences,
                )
                return
            self._native_console.log_from_python(
                level, entry.message, entry.stack_trace or "",
                entry.source_file or "", entry.source_line, entry.__dict__["_context_handle"],
            )

    @staticmethod
    def _write_internal_entry(entry: LogEntry):
        """Route internal editor diagnostics to engine.log only."""
        try:
            from infernux.lib import inflog_internal

            payload = entry.message
            if entry.source_file:
                payload = f"{payload} [py:{entry.source_file}:{entry.source_line}]"
            inflog_internal(payload)
        except Exception:
            pass

    _LOGTYPE_TO_LOGLEVEL = None  # lazy-initialized mapping

    @staticmethod
    def _get_level_map():
        """Lazy-load LogType → LogLevel mapping (avoids import at module load)."""
        if DebugConsole._LOGTYPE_TO_LOGLEVEL is None:
            try:
                from infernux.lib import LogLevel
                DebugConsole._LOGTYPE_TO_LOGLEVEL = {
                    LogType.LOG: LogLevel.Info,
                    LogType.WARNING: LogLevel.Warn,
                    LogType.ERROR: LogLevel.Error,
                    LogType.ASSERT: LogLevel.Error,
                    LogType.EXCEPTION: LogLevel.Error,
                }
            except Exception:
                DebugConsole._LOGTYPE_TO_LOGLEVEL = {}
        return DebugConsole._LOGTYPE_TO_LOGLEVEL
    
    def _retain_entry(self, entry: LogEntry) -> None:
        if len(self._entries) >= self._max_entries:
            # Unresolved problems outlive the bounded ordinary log history.
            removed = next((item for item in self._entries if not item.diagnostic_owner), None)
            if removed is not None:
                self._entries.remove(removed)
                self._update_counters(removed.log_type, -1)
                self._pending_native_entries = deque(
                    item for item in self._pending_native_entries if item is not removed
                )
        self._entries.append(entry)
        self._update_counters(entry.log_type, 1)
        if self._native_console is None:
            self._pending_native_entries.append(entry)
        else:
            self._forward_native_entry(entry)

    def log(self, entry: LogEntry):
        """Add a log entry."""
        if entry.internal:
            self._write_internal_entry(entry)
            return
        if entry.diagnostic_owner:
            self.set_diagnostic(entry.diagnostic_owner, entry.diagnostic_key, entry)
            return

        # Retention and native publication share one order, including worker
        # logs emitted while the Editor is attaching its Console panel.
        with self._native_bridge_lock:
            self._retain_entry(entry)
        
        # Notify listeners
        self._listener_registry.invoke(entry, propagate_exceptions=True)
        
        # Also print to stdout/stderr for development
        self._print_entry(entry)

    def set_diagnostic(self, owner: str, key: str, entry: LogEntry) -> None:
        """Publish the current problem at one stable operation, replacing its previous result."""
        identity = (owner, key)
        entry.diagnostic_owner, entry.diagnostic_key = identity
        with self._native_bridge_lock:
            previous = self._diagnostics.get(identity)
            if previous is None:
                self._diagnostics[identity] = entry
                self._retain_entry(entry)
            else:
                fields = ("message", "log_type", "stack_trace", "source_file", "source_line", "occurrences")
                if (all(getattr(previous, name) == getattr(entry, name) for name in fields)
                        and previous.__dict__["_context_handle"] == entry.__dict__["_context_handle"]):
                    return
                self._update_counters(previous.log_type, -1)
                first_seen = previous.timestamp
                previous.__dict__.update(entry.__dict__)
                previous.timestamp = first_seen
                self._update_counters(previous.log_type, 1)
                entry = previous
                if self._native_console is not None:
                    self._forward_native_entry(entry)
        self._listener_registry.invoke(entry, propagate_exceptions=True)
        if previous is None:
            self._print_entry(entry)

    def resolve_diagnostic(self, owner: str, key: str, *, keep_history: bool = False) -> bool:
        """Retire one problem, optionally retaining its last report in the log."""
        with self._native_bridge_lock:
            entry = self._diagnostics.pop((owner, key), None)
            native_console = self._native_console
            native_removed = native_console is not None and native_console.resolve_diagnostic(owner, key)
            if entry is not None and keep_history and (native_console is None or native_removed):
                entry.diagnostic_owner = entry.diagnostic_key = ""
                entry.message += Debug._report_suffix(entry.occurrences)
                if native_removed:
                    self._forward_native_entry(entry)
                return True
            if entry is not None:
                self._entries.remove(entry)
                self._update_counters(entry.log_type, -1)
                self._pending_native_entries = deque(
                    item for item in self._pending_native_entries if item is not entry
                )
            return entry is not None or native_removed

    def resolve_source_diagnostics(self, source_file: str, owner: str = "") -> int:
        """Resolve tracked operations for a source, leaving ordinary log history intact."""
        source = self._source_key(source_file)
        with self._native_bridge_lock:
            identities = [identity for identity, entry in self._diagnostics.items()
                          if (not owner or identity[0] == owner) and self._source_key(entry.source_file) == source]
            return sum(self.resolve_diagnostic(*identity) for identity in identities)

    def get_diagnostics(self, owner: str = "") -> tuple[LogEntry, ...]:
        """Read current problems without walking ordinary Console history."""
        with self._native_bridge_lock:
            return tuple(entry for identity, entry in self._diagnostics.items() if not owner or identity[0] == owner)
    
    def _update_counters(self, log_type: LogType, delta: int):
        """Update log type counters."""
        if log_type == LogType.LOG:
            self._log_count += delta
        elif log_type == LogType.WARNING:
            self._warning_count += delta
        elif log_type in (LogType.ERROR, LogType.ASSERT, LogType.EXCEPTION):
            self._error_count += delta
    
    def _print_entry(self, entry: LogEntry):
        """Print entry to console for development."""
        from infernux.lib import _Infernux

        level = 1 if entry.log_type is LogType.LOG else 2 if entry.log_type is LogType.WARNING else 3
        message = _Infernux._format_log_message(
            level, entry.source_file,
            entry.source_line, entry.message, self._project_root,
        )
        
        if entry.log_type in (LogType.ERROR, LogType.ASSERT, LogType.EXCEPTION):
            import sys
            _safe_stream_write(sys.stderr, message)
        else:
            import sys
            _safe_stream_write(sys.stdout, message)
    
    def get_entries(self) -> List[LogEntry]:
        """Get all log entries."""
        with self._native_bridge_lock:
            return list(self._entries)
    
    def get_filtered_entries(self, 
                            show_logs: bool = True,
                            show_warnings: bool = True,
                            show_errors: bool = True) -> List[LogEntry]:
        """Get filtered log entries."""
        result = []
        for entry in self.get_entries():
            if entry.log_type == LogType.LOG and show_logs:
                result.append(entry)
            elif entry.log_type == LogType.WARNING and show_warnings:
                result.append(entry)
            elif entry.log_type in (LogType.ERROR, LogType.ASSERT, LogType.EXCEPTION) and show_errors:
                result.append(entry)
        return result
    
    def clear(self):
        """Clear all log entries."""
        with self._native_bridge_lock:
            self._entries.clear()
            self._pending_native_entries.clear()
            self._report_counts.clear()
            self._diagnostics.clear()
            self._log_count = 0
            self._warning_count = 0
            self._error_count = 0
            if self._native_console is not None:
                self._native_console.clear()

    def _record_report(self, key: tuple[str, str, str, str]) -> int:
        """Count one report and return its occurrence number (1-based)."""
        with self._native_bridge_lock:
            count = self._report_counts.get(key, 0) + 1
            if key not in self._report_counts and len(self._report_counts) >= self._max_entries:
                del self._report_counts[next(iter(self._report_counts))]
            self._report_counts[key] = count
            return count

    @staticmethod
    def _source_key(source_file: str) -> str:
        if not source_file:
            return ""
        # Import lazily because Debug is available before the engine package
        # finishes bootstrapping. Filesystem identity itself remains owned by
        # the shared path service.
        from infernux.engine.path_utils import path_key

        return path_key(source_file)

    def remove_source_entries(self, source_file: str, message_prefix: str = "") -> int:
        """Remove diagnostics emitted by one source file.

        An optional message prefix limits removal to one diagnostic owner.
        Script publication uses this after a new revision has committed, so a
        corrected script loses only its stale errors while unrelated Console
        history remains intact.
        """
        with self._native_bridge_lock:
            return self._remove_source_entries(source_file, message_prefix)

    def _remove_source_entries(self, source_file: str, message_prefix: str = "") -> int:
        source_key = self._source_key(source_file)
        if not source_key:
            return 0
        retained = [
            entry
            for entry in self._entries
            if self._source_key(entry.source_file) != source_key or not entry.message.startswith(message_prefix)
        ]
        removed = len(self._entries) - len(retained)
        if removed:
            self._entries = deque(retained)
            self._diagnostics = {identity: entry for identity, entry in self._diagnostics.items()
                                 if self._source_key(entry.source_file) != source_key
                                 or not entry.message.startswith(message_prefix)}
            self._pending_native_entries = deque(
                entry for entry in self._pending_native_entries
                if self._source_key(entry.source_file) != source_key or not entry.message.startswith(message_prefix)
            )
            self._log_count = 0
            self._warning_count = 0
            self._error_count = 0
            for entry in retained:
                self._update_counters(entry.log_type, 1)
        if self._native_console is not None:
            self._native_console.remove_entries_from_source(source_file, message_prefix)
        return removed
    
    @property
    def log_count(self) -> int:
        return self._log_count
    
    @property
    def warning_count(self) -> int:
        return self._warning_count
    
    @property
    def error_count(self) -> int:
        return self._error_count


class Debug:
    """
    Unity-style Debug class for logging.
    All methods are static, no instantiation needed.
    
    Usage:
        Debug.log("Message")
        Debug.log_warning("Warning message")
        Debug.log_error("Error message")
    """
    
    @staticmethod
    def _caller_location() -> tuple[str, int]:
        """Return the first frame outside the Debug implementation.

        A fixed stack offset works only for direct ``Debug.log`` calls. Public
        helpers such as ``log_suppressed`` add another frame and previously
        made Console navigation jump back into ``debug.py``. Walking the tiny
        logging stack gives every public entry point the real call site.
        """
        import sys

        frame = sys._getframe(1)
        while frame is not None:
            filename = _sanitize_text(frame.f_code.co_filename)
            # Every Debug wrapper lives in this module and therefore shares
            # this exact globals dictionary.  Compare module ownership rather
            # than inventing a second filesystem-identity implementation;
            # path identity belongs exclusively to engine.path_utils.
            if frame.f_globals is not globals():
                return filename, int(frame.f_lineno)
            frame = frame.f_back
        return "", 0

    @staticmethod
    def _create_entry(message: Any, log_type: LogType, 
                      context: Any = None, include_trace: bool = False,
                      internal: bool = False,
                      source_file: str = "",
                      source_line: int = 0) -> LogEntry:
        """Create a log entry with optional stack trace.

        *source_file* / *source_line* — when provided, override the
        auto-detected caller location so the console "open in editor"
        feature jumps to the right file (e.g. the user script that
        caused the error rather than the engine handler that caught it).
        """
        msg_str = _sanitize_text(message)
        stack_trace = ""
        
        if include_trace:
            # Skip frames from Debug class itself
            stack_trace = _sanitize_text(''.join(traceback.format_stack()[:-2]))
        
        # If caller did NOT supply an explicit source, find the first frame
        # outside this module. This remains correct for aliases and helpers.
        if not source_file:
            source_file, source_line = Debug._caller_location()
        else:
            source_file = _sanitize_text(source_file)
        
        return LogEntry(
            message=msg_str,
            log_type=log_type,
            timestamp=datetime.now(),
            stack_trace=stack_trace,
            context=context,
            internal=internal,
            source_file=source_file,
            source_line=source_line,
        )
    
    @staticmethod
    def log(message: Any, context: Any = None):
        """
        Log a message to the Console.
        
        Args:
            message: The message to log (will be converted to string)
            context: Optional context object for reference
        """
        entry = Debug._create_entry(message, LogType.LOG, context)
        DebugConsole.instance().log(entry)
    
    @staticmethod
    def log_warning(message: Any, context: Any = None):
        """
        Log a warning message to the Console.
        
        Args:
            message: The warning message
            context: Optional context object
        """
        entry = Debug._create_entry(message, LogType.WARNING, context, include_trace=True)
        DebugConsole.instance().log(entry)
    
    @staticmethod
    def log_error(message: Any, context: Any = None, *,
                  source_file: str = "", source_line: int = 0):
        """
        Log an error message to the Console.
        
        Args:
            message: The error message
            context: Optional context object
            source_file: Override auto-detected source file path
            source_line: Override auto-detected source line number
        """
        entry = Debug._create_entry(message, LogType.ERROR, context,
                                    include_trace=True,
                                    source_file=source_file,
                                    source_line=source_line)
        DebugConsole.instance().log(entry)
    
    @staticmethod
    def _exception_entry(exception: BaseException, *, log_type: LogType = LogType.EXCEPTION,
                         prefix: str = "", context: Any = None) -> LogEntry:
        """Build one Console entry carrying the exception's real traceback."""
        message = _sanitize_text(f"{type(exception).__name__}: {exception}")
        if prefix:
            message = f"{prefix} {message}"
        stack_trace = _sanitize_text(
            ''.join(traceback.format_exception(type(exception), exception, exception.__traceback__))
        )
        source_file = ""
        source_line = 0
        project_root = DebugConsole.instance()._project_root
        if project_root:
            project_root = os.path.normcase(os.path.abspath(project_root)).rstrip(os.sep) + os.sep
        tb = exception.__traceback__
        last_frame = project_frame = None
        while tb:
            last_frame = tb
            filename = tb.tb_frame.f_code.co_filename
            if project_root and not filename.startswith("<"):
                if os.path.normcase(os.path.abspath(filename)).startswith(project_root):
                    project_frame = tb
            tb = tb.tb_next
        location = project_frame or last_frame
        if location:
            source_file = _sanitize_text(location.tb_frame.f_code.co_filename)
            source_line = location.tb_lineno
        if isinstance(exception, SyntaxError) and exception.filename:
            source_file, source_line = exception.filename, exception.lineno or 0
        return LogEntry(
            message=message,
            log_type=log_type,
            timestamp=datetime.now(),
            stack_trace=stack_trace,
            context=context,
            source_file=source_file,
            source_line=source_line,
        )

    @staticmethod
    def log_exception(exception: Exception, context: Any = None):
        """
        Log an exception with full traceback.

        Args:
            exception: The exception to log
            context: Optional context object
        """
        DebugConsole.instance().log(Debug._exception_entry(exception, context=context))

    @staticmethod
    def _should_emit_report(count: int) -> bool:
        """Keep the first occurrence and logarithmic progress afterwards."""
        return count == 1 or count == 10 or count == 100 or count % 1000 == 0

    @staticmethod
    def _report_suffix(count: int) -> str:
        return "" if count <= 1 else f" (repeated {count} times)"

    @staticmethod
    def _report_exception(category: str, site: str, exception: BaseException,
                          context: Any, *, log_type: LogType, label: str) -> None:
        """Track script failures; retain periodic history for unowned exceptions."""
        console = DebugConsole.instance()
        key = Debug._script_diagnostic_key(site, context) if category == "script" else str(site)
        signature = ("", "") if category == "script" else (type(exception).__name__, str(exception))
        count = console._record_report((category, key, *signature))
        prefix = f"[{label} @ {site}]" if site else f"[{label}]"
        if category == "script" and count > 1:
            previous = console._diagnostics.get(("script.runtime", key))
            message = _sanitize_text(f"{prefix} {type(exception).__name__}: {exception}")
            if previous is not None and previous.message == message:
                entry = copy(previous)
                entry.occurrences = count
                console.set_diagnostic("script.runtime", key, entry)
                return
        if category != "script" and not Debug._should_emit_report(count):
            return
        entry = Debug._exception_entry(exception, log_type=log_type, prefix=prefix, context=context)
        if category == "script":
            entry.occurrences = count
            console.set_diagnostic("script.runtime", key, entry)
        elif count > 1:
            entry.message = f"{entry.message}{Debug._report_suffix(count)}"
            # The full traceback for this failure is already in the Console.
            entry.stack_trace = ""
            console.log(entry)
        else:
            console.log(entry)

    @staticmethod
    def _script_diagnostic_key(site: str, context: Any = None) -> str:
        return str(site) if context is None else f"{site}@{id(context)}"

    @staticmethod
    def resolve_script_error(site: str, context: Any = None, *, keep_history: bool = False) -> bool:
        """Retire the current failure for a component callback."""
        console = DebugConsole.instance()
        key = Debug._script_diagnostic_key(site, context)
        removed = console.resolve_diagnostic("script.runtime", key, keep_history=keep_history)
        with console._native_bridge_lock:
            console._report_counts = {identity: count for identity, count in console._report_counts.items()
                                      if identity[:2] != ("script", key)}
        return removed

    @staticmethod
    def set_diagnostic(owner: str, key: str, message: str, context: Any = None, *,
                       source_file: str = "", source_line: int = 0, details: str = "",
                       log_type: LogType = LogType.ERROR) -> None:
        """Publish a recoverable operation's current problem with a stable identity."""
        DebugConsole.instance().set_diagnostic(owner, key, LogEntry(
            message=_sanitize_text(message), log_type=log_type, timestamp=datetime.now(),
            stack_trace=_sanitize_text(details), context=context,
            source_file=source_file, source_line=source_line,
        ))

    @staticmethod
    def resolve_diagnostic(owner: str, key: str) -> bool:
        return DebugConsole.instance().resolve_diagnostic(owner, key)

    @staticmethod
    def report_script_error(exception: BaseException, site: str = "", context: Any = None):
        """Update one user-script callback problem without appending per-frame logs."""
        Debug._report_exception(
            "script", site, exception, context,
            log_type=LogType.EXCEPTION, label="Script",
        )

    @staticmethod
    def report_internal_error(exception: BaseException, site: str = "", context: Any = None):
        """Report an engine/editor failure that must stay visible in the Console."""
        Debug._report_exception(
            "internal", site, exception, context,
            log_type=LogType.EXCEPTION, label="Internal",
        )

    @staticmethod
    def report_recovered(exception: BaseException, site: str = "", context: Any = None):
        """Report a deliberately recovered failure; visible, but not fatal."""
        Debug._report_exception(
            "recovered", site, exception, context,
            log_type=LogType.WARNING, label="Recovered",
        )

    @staticmethod
    def log_suppressed(where: str, exc: BaseException, context: Any = None):
        """Report an exception the caller recovered from.

        This is the recoverable tier of the unified error policy. The first
        occurrence carries the real traceback; repeats are counted and shown at
        10/100/1000 instead of being dropped. Use :meth:`report_script_error`
        for user callbacks and :meth:`report_internal_error` for engine or
        editor failures.
        """
        Debug.report_recovered(exc, str(where), context)

    @staticmethod
    def log_assert(condition: bool, message: Any = "Assertion failed", context: Any = None):
        """
        Log an assertion failure if condition is False.
        
        Args:
            condition: The condition to check
            message: Message to log if condition is False
            context: Optional context object
        """
        if not condition:
            entry = Debug._create_entry(message, LogType.ASSERT, context, include_trace=True)
            DebugConsole.instance().log(entry)
    
    @staticmethod
    def clear_console():
        """Clear all entries from the Console."""
        DebugConsole.instance().clear()

    @staticmethod
    def clear_source_entries(source_file: str, message_prefix: str = "") -> int:
        """Clear source diagnostics, optionally restricted to one message prefix."""
        return DebugConsole.instance().remove_source_entries(source_file, message_prefix)

    @staticmethod
    def log_internal(message: Any, context: Any = None):
        """Log an internal engine message (hidden from user Console)."""
        entry = Debug._create_entry(message, LogType.LOG, context, internal=True)
        DebugConsole.instance().log(entry)

    @staticmethod
    def log_debug(message: Any, context: Any = None):
        """Emit a debug-only internal marker without release output."""
        try:
            from infernux.lib import inflog_debug_internal

            inflog_debug_internal(_sanitize_text(message))
        except Exception:
            # The pure-Python editor test/runtime has no native logger bridge.
            # Debug markers are diagnostic only and must never affect the path.
            return


# Convenience aliases for Unity-style usage
log = Debug.log
log_warning = Debug.log_warning
log_error = Debug.log_error
log_exception = Debug.log_exception


class _DebugProxy:
    """Lowercase ``debug`` proxy — allows ``debug.log(...)`` style calls.

    All attribute lookups are forwarded to the ``Debug`` class, so the
    full API is available::

        from infernux.debug import debug

        debug.log("hello")
        debug.log_warning("careful")
        debug.log_error("oops")
        debug.log_exception(exc)
        debug.clear_console()
    """

    __slots__ = ()

    def __getattr__(self, name: str):
        return getattr(Debug, name)

    def __repr__(self):
        return "debug"


debug = _DebugProxy()
