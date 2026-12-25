"""Thin Python access to the native cross-language DocumentStore."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

from infernux.engine.path_utils import path_key

from infernux.lib import (
    DocumentWriteCancelled,
    DocumentWriteOptions,
    DocumentWriteSuperseded,
    DocumentWriteTicket,
    FileWriteMode,
    NativeDocumentStore,
    PathWriteBusy,
    PathWriteScope,
)


class DocumentStore:
    """Access the C++-owned generation/coalescing write service."""

    # Linux can reuse both ctime and mtime for a same-tick in-place write.
    # Observe only the latest registered publication per watched path. Older
    # revisions in the native ring remain available for delayed notifications.
    _observed_writes = {}

    @classmethod
    def release_publication_watches(cls) -> None:
        """Release Linux watches when the project write ledger is discarded."""
        cls._observed_writes.clear()

    @classmethod
    def publication_unchanged(cls, path: str, state) -> bool:
        if not cls._observed_writes:
            return True
        entry = cls._observed_writes.get(path_key(path))
        return entry is None or entry[0] != getattr(state, "file_revision", None) or entry[1].unchanged()

    @classmethod
    def instance(cls) -> NativeDocumentStore:
        return NativeDocumentStore.instance()

    @classmethod
    def shutdown(cls) -> None:
        NativeDocumentStore.instance().shutdown()
        cls.release_publication_watches()

    @classmethod
    def flush(cls, path: Optional[str] = None) -> None:
        store = NativeDocumentStore.instance()
        if path is None:
            store.flush_all()
        else:
            store.flush_path(path)

    @classmethod
    def is_idle(cls) -> bool:
        """Return whether asynchronous document IO has fully drained."""
        return bool(NativeDocumentStore.instance().is_idle)

    @classmethod
    def matches_recent_self_write(cls, path: str, file_state) -> bool:
        """Return whether *file_state* is in the 16-slot self-write ring for *path*."""
        if not path or file_state is None:
            return False
        from infernux.lib import _Infernux

        fn = getattr(_Infernux, "_document_store_matches_self_write", None)
        return callable(fn) and bool(fn(str(path), file_state)) and cls.publication_unchanged(path, file_state)

    @classmethod
    def is_current_disk_self_write(cls, path: str) -> bool:
        """Return whether the current on-disk file at *path* matches our recent self-writes."""
        if not path:
            return False
        from infernux.lib import _Infernux

        if cls._observed_writes and path_key(path) in cls._observed_writes:
            return cls.matches_recent_self_write(path, capture_document_file_state(path))
        fn = getattr(_Infernux, "_document_store_is_disk_self_write", None)
        return bool(fn(str(path))) if callable(fn) else False

    @classmethod
    def has_in_flight_write(cls, path: str) -> bool:
        """Return whether *path* currently has an active or queued write in DocumentStore."""
        if not path:
            return False
        from infernux.lib import _Infernux

        fn = getattr(_Infernux, "_document_store_has_in_flight_write", None)
        return bool(fn(str(path))) if callable(fn) else False

    @classmethod
    def record_self_write_state(cls, path: str, file_state) -> None:
        """Explicitly record a committed self-write state into the native 16-slot ring."""
        if not path or file_state is None:
            return
        from infernux.lib import _Infernux

        fn = getattr(_Infernux, "_document_store_record_self_write", None)
        if callable(fn):
            fn(str(path), file_state)
        if sys.platform.startswith("linux") and file_state.file_revision is not None:
            from .file_read_cache import FileObservations

            key = path_key(path)
            existing = cls._observed_writes.get(key)
            if existing is None or existing[0] != file_state.file_revision:
                observation = FileObservations()
                observation.watch(path)
                cls._observed_writes[key] = (file_state.file_revision, observation)

    @classmethod
    def clear_self_write_history(cls, path: str) -> None:
        """Clear recorded self-write fingerprints after an external disk edit is imported."""
        if not path:
            return
        from infernux.lib import _Infernux

        cls._observed_writes.pop(path_key(path), None)
        fn = getattr(_Infernux, "_document_store_clear_self_writes", None)
        if callable(fn):
            fn(str(path))


def capture_document_file_state(path: str):
    """Capture the durable target state used by conditional atomic writes."""
    return NativeDocumentStore.instance().capture_file_state(path)


def read_document_text_snapshot(path: str):
    """Read content with the exact baseline for its next conditional write."""
    return NativeDocumentStore.read_text_snapshot(path)


def write_document_text(
    path: str,
    content: str | bytes | bytearray,
    *,
    mode: FileWriteMode = FileWriteMode.Replace,
    expected_file_state=None,
    commit_chain_token: str = "",
    chain_id: str = "",
    write_scope: PathWriteScope | None = None,
) -> int:
    """Write one UTF-8 document and return its path generation."""
    if Path(path).suffix.casefold() in (".inxdoc", ".inxtl"):
        raise ValueError("Cooked asset documents are read-only; save an authoring copy instead")
    options = DocumentWriteOptions()
    options.mode = mode
    options.expected_file_state = expected_file_state
    options.commit_chain_token = str(commit_chain_token or chain_id or "")
    if write_scope is not None:
        options.write_scope = write_scope
    return NativeDocumentStore.instance().write_and_wait(path, content, options)


def submit_document_text(
    path: str,
    content: str,
    *,
    mode: FileWriteMode = FileWriteMode.Replace,
    expected_file_state=None,
    commit_chain_token: str = "",
    chain_id: str = "",
    write_scope: PathWriteScope | None = None,
) -> DocumentWriteTicket:
    """Queue one UTF-8 document write without blocking the caller.

    The native store coalesces newer generations for the same path and writes
    them atomically on its IO workers.  Callers that need durability before
    shutdown should use :meth:`DocumentStore.flush`.
    """
    if Path(path).suffix.casefold() in (".inxdoc", ".inxtl"):
        raise ValueError("Cooked asset documents are read-only; save an authoring copy instead")
    options = DocumentWriteOptions()
    options.mode = mode
    options.expected_file_state = expected_file_state
    options.commit_chain_token = str(commit_chain_token or chain_id or "")
    if write_scope is not None:
        options.write_scope = write_scope
    return NativeDocumentStore.instance().submit(path, content, options)


__all__ = [
    "DocumentStore",
    "DocumentWriteCancelled",
    "DocumentWriteOptions",
    "DocumentWriteSuperseded",
    "DocumentWriteTicket",
    "PathWriteBusy",
    "PathWriteScope",
    "capture_document_file_state",
    "read_document_text_snapshot",
    "submit_document_text",
    "write_document_text",
]
