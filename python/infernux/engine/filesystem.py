"""Filesystem publication at package and build IO boundaries, never in the frame loop."""
import json
import os
import shutil
import sys
import time

from infernux.engine.path_utils import lexical_path


def remove_directory_tree(path: str | os.PathLike[str]) -> None:
    """Delete one owned tree with literal paths and observable failure.

    Do not resolve the final path through a link before checking it: a linked
    root is not the directory the caller owns. Descendant links are handled
    without traversal by shutil.rmtree, including Windows junctions.
    """
    if not path:
        raise ValueError("Directory cleanup requires an explicit path")
    target = lexical_path(path)
    if target == os.path.dirname(target):
        raise ValueError("Directory cleanup cannot remove a filesystem root")
    try:
        os.lstat(target)
    except FileNotFoundError:
        return
    if os.path.islink(target) or os.path.isjunction(target):
        raise ValueError(f"Directory cleanup cannot remove a linked root: {target}")
    shutil.rmtree(target)


def _mutate_path(operation, *paths) -> None:
    """Handle brief Windows sharing conflicts when replacing or removing files.

    Windows indexers/scanners can briefly hold a child without FILE_SHARE_DELETE.
    Match AtomicFile's bounded compatibility policy: at most 8 attempts / 254 ms
    of waiting, only for Windows access/sharing/lock errors. Normal success and
    other platforms perform exactly one operation. Caller owns target selection.
    """
    for attempt in range(8):
        try:
            operation(*paths)
            return
        except OSError as error:
            if (sys.platform != "win32" or getattr(error, "winerror", None) not in (5, 32, 33)
                    or attempt == 7):
                raise
            time.sleep(0.002 * (2 ** attempt))


def replace_path(source: str | os.PathLike[str], destination: str | os.PathLike[str]) -> None:
    """Publish a prepared file/directory without copy or merge fallbacks."""
    _mutate_path(os.replace, source, destination)


def remove_file(path: str | os.PathLike[str]) -> None:
    """Remove one file and report missing files or persistent locks to the caller."""
    _mutate_path(os.remove, path)


def write_json_atomic(
    destination: str,
    payload: object,
    *,
    indent: int | None = 2,
) -> None:
    """Durably replace one JSON document without exposing partial bytes."""

    destination = os.fspath(destination)
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    temporary = destination + f".{os.getpid()}.{time.time_ns()}.tmp"
    try:
        with open(temporary, "x", encoding="utf-8", newline="\n") as stream:
            json.dump(
                payload,
                stream,
                ensure_ascii=False,
                indent=indent,
                sort_keys=True,
                separators=None if indent is not None else (",", ":"),
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        replace_path(temporary, destination)
    finally:
        try:
            os.remove(temporary)
        except FileNotFoundError:
            pass
