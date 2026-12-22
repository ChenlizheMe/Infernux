"""Automatic and explicit compute command boundaries shared by the frame scheduler."""

from threading import local

_command_recording = local()


def _recording_depth() -> int:
    return int(getattr(_command_recording, "depth", 0))


def _explicit_recording_depth() -> int:
    return int(getattr(_command_recording, "explicit_depth", 0))


def _coalesce_depth() -> int:
    return int(getattr(_command_recording, "coalesce_depth", 0))


def _record_activity() -> None:
    if _recording_depth() or _coalesce_depth():
        _command_recording.activity = getattr(_command_recording, "activity", 0) + 1


def _command_streams() -> dict[int, dict]:
    streams = getattr(_command_recording, "streams", None)
    if streams is None:
        streams = {}
        _command_recording.streams = streams
    return streams


class _RecordingScope:
    """Allocation-free reentrant command-recording scope."""

    __slots__ = ("_block", "_automatic")

    def __init__(self, block=True, *, automatic=False):
        self._block = block
        self._automatic = automatic

    def __enter__(self):
        outermost = _recording_depth() == 0
        if self._automatic:
            _command_recording.automatic_depth = getattr(_command_recording, "automatic_depth", 0) + 1
        if outermost:
            _command_recording.boundary_activity = getattr(_command_recording, "activity", 0)
        if not self._automatic:
            explicit_depth = _explicit_recording_depth()
            if explicit_depth == 0:
                _command_recording.block = self._block
            _command_recording.explicit_depth = explicit_depth + 1
        _command_recording.depth = _recording_depth() + 1
        return None

    def __exit__(self, exc_type, exc, tb):
        try:
            return self._exit(exc_type, exc, tb)
        finally:
            if self._automatic:
                _command_recording.automatic_depth -= 1

    def _exit(self, exc_type, exc, tb):
        _command_recording.depth -= 1
        outermost = _recording_depth() == 0
        if self._automatic:
            boundary = (
                outermost
                and _coalesce_depth() == 0
                and getattr(_command_recording, "activity", 0) != _command_recording.boundary_activity
            )
            block = True
        else:
            _command_recording.explicit_depth -= 1
            boundary = _command_recording.explicit_depth == 0
            block = _command_recording.block
        if boundary:
            # Explicit scopes retain their admission boundary even inside an
            # automatic phase. Empty automatic phases leave earlier work alone.
            # A real frame consumer still needs the ordered FIFO prefix.
            try:
                if _command_streams():
                    from infernux.compute import _flush_commands, _request_compute_frame

                    _flush_commands(block=block, max_submissions=None if block else 1)
                    if not block:
                        _request_compute_frame()
            finally:
                # An enclosing automatic scope must not retry an explicit
                # failure or turn an explicit nonblocking boundary into a wait.
                _command_recording.boundary_activity = getattr(_command_recording, "activity", 0)
        return False


_recording_scope = _RecordingScope()
_nonblocking_recording_scope = _RecordingScope(False)
_automatic_recording_scope = _RecordingScope(automatic=True)

_COALESCE_MAX_DISPATCHES = 64
_COALESCE_MAX_UPLOAD_BYTES = 16 * 1024 * 1024


class _CoalesceScope:
    """Auto-batch top-level eager GPU commands until threshold or explicit sync/readback."""

    __slots__ = ()

    def __enter__(self):
        if _recording_depth() > 0:
            _command_recording.coalesce_nested_depth = (
                int(getattr(_command_recording, "coalesce_nested_depth", 0)) + 1
            )
            _command_recording.depth = _recording_depth() + 1
            return None
        _command_recording.coalesce_depth = _coalesce_depth() + 1
        return None

    def __exit__(self, exc_type, exc, tb):
        nested = int(getattr(_command_recording, "coalesce_nested_depth", 0))
        if nested > 0 and _recording_depth() > 0:
            _command_recording.coalesce_nested_depth = nested - 1
            _command_recording.depth = _recording_depth() - 1
            return False
        depth = max(0, _coalesce_depth() - 1)
        _command_recording.coalesce_depth = depth
        if depth == 0 and _recording_depth() == 0 and exc_type is None and _command_streams():
            from infernux.compute import _maybe_flush_coalesced_streams

            _maybe_flush_coalesced_streams(
                max_dispatches=_COALESCE_MAX_DISPATCHES,
                max_upload_bytes=_COALESCE_MAX_UPLOAD_BYTES,
            )
        return False


_coalesce_recording_scope = _CoalesceScope()


def _record_commands():
    """Batch an automatic engine phase, submitting only its actual activity."""
    return _automatic_recording_scope


def _coalesce_commands():
    """Coalesce top-level eager GPU commands up to dispatch/upload thresholds."""
    return _coalesce_recording_scope
