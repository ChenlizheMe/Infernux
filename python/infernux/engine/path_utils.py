"""Authoritative Python filesystem path operations.

Display paths, persistent portable paths, and dictionary identity keys are
different concepts. Callers must choose the operation matching their intent
instead of assembling identity checks from ``abspath``/``normcase``.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import posixpath
from pathlib import PureWindowsPath
from typing import TypeAlias

PathLike: TypeAlias = str | os.PathLike[str]

VERSION_CONTROL_DIRECTORIES = frozenset({".git", ".hg", ".svn"})
_VERSION_CONTROL_FILES = frozenset({".gitignore", ".gitattributes", ".gitmodules", ".gitkeep"})


def process_executable_path(path: PathLike) -> str | None:
    """Explicit Win32 application path; keep PATH command lookup unchanged.

    A quoted first command-line argument still has a MAX_PATH limit when
    CreateProcess receives no application name. This value belongs only in
    subprocess's ``executable`` argument, never in a serialized asset.
    """
    value = os.fspath(path)
    if os.name != "nt" or not os.path.isabs(value):
        return None
    value = os.path.abspath(value)
    if value.startswith("\\\\?\\UNC\\"):
        value = "\\\\" + value[8:]
    elif value.startswith("\\\\?\\"):
        value = value[4:]
    # Preserve the ordinary process image spelling where Windows accepts it.
    # CPython derives sys.prefix from this path, and tools such as robocopy do
    # not accept the extended prefix in directory arguments.
    if len(value.encode("utf-16-le")) // 2 < 260:
        return value
    return "\\\\?\\UNC\\" + value[2:] if value.startswith("\\\\") else "\\\\?\\" + value


def managed_asset_glob_match(value: str, pattern: str) -> bool:
    """Match case-insensitive managed paths; ``**/`` spans zero or more levels."""
    parts = value.casefold().split("/")
    reachable = [True] + [False] * len(parts)
    for segment in pattern.casefold().split("/"):
        if segment == "**":
            for index in range(1, len(reachable)):
                reachable[index] = reachable[index] or reachable[index - 1]
        else:
            reachable = [False] + [
                reachable[index] and fnmatch.fnmatchcase(part, segment)
                for index, part in enumerate(parts)
            ]
    return reachable[-1]


def is_version_control_path(path: PathLike) -> bool:
    """Keep VCS internals and control files outside the asset import workflow."""
    parts = portable_path(path).casefold().split("/")
    return bool(VERSION_CONTROL_DIRECTORIES.intersection(parts)) or parts[-1] in _VERSION_CONTROL_FILES


def lexical_path(path: PathLike) -> str:
    """Return an absolute normalized path without consulting the filesystem."""
    if not path:
        return ""
    return os.path.abspath(os.path.normpath(os.fspath(path)))


def resolved_path(path: PathLike) -> str:
    """Return an absolute display/storage path with existing aliases resolved."""
    if not path:
        return ""
    lexical = lexical_path(path)
    # CPython's Windows realpath implementation already resolves reparse
    # points, expands 8.3 names, and preserves a non-existent suffix after the
    # nearest existing ancestor.  Repeating that work through
    # GetLongPathNameW made this identity primitive perform another filesystem
    # query on every call, which is especially costly during plugin discovery.
    return os.path.normpath(os.path.realpath(lexical))


def resolve_destination_path(path: PathLike) -> str:
    """Resolve a destination's parent aliases while retaining its requested name."""
    if not path:
        return ""
    lexical = lexical_path(path)
    return os.path.join(resolved_path(os.path.dirname(lexical)), os.path.basename(lexical))


def resolve_project_path(path: PathLike, root: PathLike, *, destination: bool = False) -> str:
    """Resolve against the project, preserving a destination's requested name."""
    if not root:
        raise ValueError("A project path requires an explicit project root")
    if not path:
        return ""
    resolve = resolve_destination_path if destination else resolved_path
    portable = os.fspath(path).replace("\\", "/")
    if os.path.isabs(portable):
        return resolve(portable)
    if PureWindowsPath(portable).anchor:
        raise ValueError(f"Path is not valid on this host: {path!r}")
    return resolve(os.path.join(resolved_path(root), *portable.split("/")))


_native_fold_case = None


def _fold_case_ordinal(value: str) -> str:
    """Fold path case using the unified C++ Win32 Ordinal Uppercase rules on Windows."""
    if not value or os.name != "nt":
        return value
    global _native_fold_case
    if _native_fold_case is None:
        try:
            from infernux.lib import _Infernux

            _native_fold_case = getattr(_Infernux, "_fold_case_ordinal_upper", False)
        except Exception:
            return value.upper()
    if _native_fold_case:
        return _native_fold_case(value)
    return value.upper()


def path_key(path: PathLike) -> str:
    """Return the cross-platform identity key for a filesystem path."""
    return _fold_case_ordinal(resolved_path(path))


def path_fingerprint(path: PathLike) -> str:
    """Return a stable, non-reversible identity for a filesystem path."""
    identity = path_key(path)
    if not identity:
        return ""
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def lexical_path_key(path: PathLike) -> str:
    """Return a disk-independent key for a path that has no known identity."""
    if not path:
        return ""
    return _fold_case_ordinal(lexical_path(path))


def same_path(left: PathLike, right: PathLike) -> bool:
    """Return whether two path spellings refer to the same filesystem identity."""
    if not left or not right:
        return False
    try:
        if os.path.exists(left) and os.path.exists(right):
            return os.path.samefile(left, right)
    except OSError:
        pass
    return path_key(left) == path_key(right)


def is_case_only_rename(left: PathLike, right: PathLike) -> bool:
    """Distinguish requested filename spelling from case-insensitive identity.

    This compares lexical intent, so resolving an existing destination cannot
    erase its requested case. Other aliases (short names, links) do not qualify.
    """
    if not left or not right:
        return False
    source, destination = lexical_path(left), lexical_path(right)
    return source != destination and _fold_case_ordinal(source) == _fold_case_ordinal(destination)


def is_path_within(path: PathLike, root: PathLike, *, allow_root: bool = True) -> bool:
    """Return whether *path* resolves inside *root* using path components."""
    candidate = path_key(path)
    parent = path_key(root)
    if not candidate or not parent:
        return False
    try:
        inside = os.path.commonpath((candidate, parent)) == parent
    except ValueError:
        return False
    return inside and (allow_root or candidate != parent)


def is_lexical_path_within(
    path: PathLike,
    root: PathLike,
    *,
    allow_root: bool = True,
) -> bool:
    """Return whether *path* is lexically below *root* without following links.

    This is for capability code that already owns a canonical root and must
    compare an opened handle's final path against that immutable spelling. It
    must not be used as a substitute for :func:`is_path_within` when aliases
    have not already been rejected or resolved.
    """
    candidate = lexical_path_key(path)
    parent = lexical_path_key(root)
    if not candidate or not parent:
        return False
    try:
        inside = os.path.commonpath((candidate, parent)) == parent
    except ValueError:
        return False
    return inside and (allow_root or candidate != parent)


def relative_path(
    path: PathLike,
    root: PathLike,
    *,
    resolve: bool = True,
    allow_root: bool = False,
    allow_outside: bool = False,
) -> str:
    """Return a portable relative path; external output paths require opt-in."""
    normalize = resolved_path if resolve else lexical_path
    candidate = normalize(path)
    parent = normalize(root)
    candidate_key = _fold_case_ordinal(candidate)
    parent_key = _fold_case_ordinal(parent)
    try:
        inside = os.path.commonpath((candidate_key, parent_key)) == parent_key
    except ValueError:
        inside = False
    if (not inside and not allow_outside) or (not allow_root and candidate_key == parent_key):
        raise ValueError(f"Path is outside root: {candidate!r} is not under {parent!r}")
    relative = os.path.relpath(candidate, parent)
    if relative == "." and not allow_root:
        raise ValueError("Path must name an entry below the root")
    return portable_path(relative)


def portable_path(path: PathLike) -> str:
    """Normalize separators for a project-relative path stored in an asset."""
    if not path:
        return ""
    return os.path.normpath(os.fspath(path)).replace("\\", "/")


def portable_relative_path(path: PathLike, *, allow_root: bool = False) -> str:
    """Normalize and validate an engine-owned portable relative path."""
    portable = os.fspath(path).replace("\\", "/") if path else ""
    if not portable or portable.startswith("/") or PureWindowsPath(portable).anchor:
        raise ValueError(f"Path must be relative: {path!r}")
    normalized = posixpath.normpath(portable)
    parts = tuple(part for part in normalized.split("/") if part not in {"", "."})
    if any(part == ".." for part in parts):
        raise ValueError(f"Path escapes its logical root: {path!r}")
    if not parts:
        if allow_root:
            return "."
        raise ValueError("Path must name an entry below the logical root")
    return "/".join(parts)


def safe_path(path: PathLike) -> str:
    """Normalize a Python path before crossing the UTF-8 C++ boundary."""
    return resolved_path(path)
