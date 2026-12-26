"""Bootstrap a cooked Player inside a platform-owned Python/native host."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from threading import Lock
from typing import Iterable

from infernux.engine.path_utils import resolved_path
from infernux.engine.filesystem import replace_path
from infernux.engine.player_package_native import (
    ASSET_CATALOG_ARCHIVE_FILENAME,
    ASSET_CATALOG_ENTRY_PATH,
    BUILD_MANIFEST_ENTRY_PATH,
    extract_pack,
    read_entry,
    read_manifest,
)


_PACKAGE_INDEX_HEADER = "INFERNUX_PLAYER_PACKAGE_INDEX"
_CONTENT_ROOTS = frozenset({
    "Assets", "Branding", "infernux", "Library", "Packages", "ProjectSettings", "Splash",
    "_script_guid_map.json",
})
_CONTENT_CACHE_DIGEST_LENGTH = 24
_SCRIPT_CACHE_PREFIX = "content-scripts-"
_SCRIPT_FILE_SUFFIXES = {".py", ".pyc", ".pyd", ".dll", ".so", ".dylib"}
_PARALLEL_CACHE_PREFIX = "parallel-"
_package_materialization_lock = Lock()


def _package_index(data_root: Path) -> dict[str, tuple[str, int]]:
    index_path = data_root / "PackageIndex.inxmanifest"
    try:
        return _parse_package_index(index_path.read_text(encoding="ascii"))
    except OSError as exc:
        raise RuntimeError(f"Player package index is unreadable: {index_path}") from exc


def _parse_package_index(source: str) -> dict[str, tuple[str, int]]:
    lines = source.splitlines()
    records: dict[str, tuple[str, int]] = {}
    if not lines or lines[0] != _PACKAGE_INDEX_HEADER:
        raise RuntimeError("Player package index uses an unsupported format")
    for line in lines[1:]:
        parts = line.split("\t")
        if len(parts) != 3:
            raise RuntimeError("Player package index contains an invalid record")
        kind, digest, raw_size = parts
        if (
            kind not in {"runtime", "content", "catalog", "parallel"}
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise RuntimeError("Player package index contains an invalid identity")
        try:
            archive_size = int(raw_size)
        except ValueError as exc:
            raise RuntimeError("Player package index contains an invalid size") from exc
        if archive_size < 0 or kind in records:
            raise RuntimeError("Player package index contains an invalid record")
        records[kind] = (digest, archive_size)
    return records


def _validate_indexed_archive(
    data_root: Path,
    kind: str,
    filename: str,
) -> tuple[Path, dict[str, object]]:
    expected = _package_index(data_root).get(kind)
    if expected is None:
        raise RuntimeError(f"Player package index does not declare {filename}")
    expected_hash, expected_size = expected
    archive = data_root / filename
    manifest = read_manifest(archive)
    if (
        manifest["archive_sha256"] != expected_hash
        or manifest["archive_bytes"] != expected_size
    ):
        raise RuntimeError(f"Player {filename} identity disagrees with its package index")
    return archive, manifest


def read_player_asset_catalog(data_root: str | Path) -> dict[str, object]:
    """Read the boot-validated catalog without exposing a Library directory."""

    root = Path(resolved_path(data_root))
    archive, _manifest = _validate_indexed_archive(
        root,
        "catalog",
        ASSET_CATALOG_ARCHIVE_FILENAME,
    )
    try:
        document = json.loads(
            read_entry(archive, ASSET_CATALOG_ENTRY_PATH).decode("utf-8")
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("Player asset catalog is unreadable") from exc
    if not isinstance(document, dict):
        raise RuntimeError("Player asset catalog root must be an object")
    return document


def read_player_build_manifest(data_root: str | Path) -> dict[str, object]:
    """Read the build presentation contract from the sealed catalog."""

    root = Path(resolved_path(data_root))
    archive, _manifest = _validate_indexed_archive(
        root,
        "catalog",
        ASSET_CATALOG_ARCHIVE_FILENAME,
    )
    try:
        document = json.loads(
            read_entry(archive, BUILD_MANIFEST_ENTRY_PATH).decode("utf-8")
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("Player build manifest is unreadable") from exc
    if not isinstance(document, dict):
        raise RuntimeError("Player build manifest root must be an object")
    return document


def mount_player_content_vfs(
    data_root: str | Path,
    *,
    mount_point: str = "/content",
    mmap: bool = True,
) -> str:
    """Validate ``Content.inxpkg`` and mount it into the process VFS registry without extraction."""
    root = Path(resolved_path(data_root))
    archive, manifest = _validate_indexed_archive(
        root,
        "content",
        "Content.inxpkg",
    )
    return _mount_content(archive, manifest, mount_point, mmap=mmap)


def _mount_content(archive: Path, manifest: dict, mount_point: str, *, mmap: bool) -> str:
    from infernux.core.vfs import VfsRegistry

    for entry in manifest["files"]:
        if entry["path"].partition("/")[0] not in _CONTENT_ROOTS:
            raise RuntimeError(f"Player Content entry has a forbidden root: {entry['path']}")
    os.environ["_INFERNUX_PLAYER_CONTENT_ARCHIVE_SHA256"] = str(manifest["archive_sha256"])
    os.environ["_INFERNUX_PLAYER_CONTENT_ARCHIVE_BYTES"] = str(int(manifest["archive_bytes"]))
    return VfsRegistry.instance().mount_inxpack(
        mount_point,
        archive,
        priority=100,
        mmap=mmap,
        mount_id="player-content",
    )


def _publish_cache_directory(temporary: Path, destination: Path) -> None:
    ready = destination / ".ready"
    if ready.is_file():
        return
    try:
        replace_path(temporary, destination)
    except OSError:
        # Another Player can publish the same complete generation first.
        if not ready.is_file():
            raise


class _MountedBytecode:
    """Resolve packaged scripts without extracting a second copy of each module."""

    def __init__(self, directory: Path, files: dict[str, str], fallback):
        self.directory = directory
        self.files = files
        self.fallback = fallback
        self.canonical_directory = None

    def find_spec(self, fullname, target=None):
        # Preserve FileFinder precedence for real packages and extension
        # modules. A namespace directory alone does not override a module.
        spec = self.fallback.find_spec(fullname, target)
        filename = self.files.get(fullname.rpartition(".")[2])
        if filename is None or (spec is not None and spec.loader is not None):
            return spec
        from importlib.util import spec_from_file_location
        from .script_source import _PlayerBytecodeLoader

        source = str(self.directory / filename)
        return spec_from_file_location(fullname, source, loader=_PlayerBytecodeLoader(fullname, source))

    def invalidate_caches(self):
        self.fallback.invalidate_caches()

    def iter_modules(self, prefix=""):
        import pkgutil

        entries = {prefix + name: False for name in self.files}
        entries.update(pkgutil.iter_importer_modules(self.fallback, prefix))
        yield from sorted(entries.items())


def mounted_script_files(directory: Path):
    finder = sys.path_importer_cache.get(str(directory))
    return finder.files.values() if isinstance(finder, _MountedBytecode) else ()


def is_canonical_mounted_script(path: str) -> bool:
    """Match an exact archive entry without resolving a non-existent file on disk."""
    directory, name = os.path.split(path)
    finder = sys.path_importer_cache.get(directory)
    if not isinstance(finder, _MountedBytecode) or finder.files.get(name[:-4]) != name:
        return False
    # The finder lives for one immutable import generation. A real file (including
    # a link) still takes the normal filesystem route, just as in find_spec.
    if finder.canonical_directory is None:
        finder.canonical_directory = resolved_path(directory)
    return finder.canonical_directory == directory and not os.path.lexists(path)


def _stage_player_imports(root: Path, content: dict) -> None:
    # Keep the normal package layout, package entry points and native libraries
    # for the OS loader. Only cooked project modules use the indexed archive.
    import pkgutil

    modules = {}
    physical = []
    for record in content["files"]:
        name = record["path"]
        if name.startswith("Assets/") and name.endswith(".pyc") and not name.endswith("/__init__.pyc"):
            folder, _, filename = name.rpartition("/")
            modules.setdefault(folder, {})[filename[:-4]] = filename
        else:
            physical.append(record)
    _stage_project_modules(root, {"files": physical}, directories=modules)
    for folder, files in modules.items():
        directory = root / folder
        entry = str(directory)
        # An earlier lookup can cache a missing folder before publication.
        if sys.path_importer_cache.get(entry) is None:
            sys.path_importer_cache.pop(entry, None)
        fallback = pkgutil.get_importer(entry)
        if isinstance(fallback, _MountedBytecode):
            fallback = fallback.fallback
        sys.path_importer_cache[entry] = _MountedBytecode(directory, files, fallback)


def _stage_project_modules(destination: Path, manifest: dict, *, directories=()) -> None:
    """Give CPython and the OS loader files for ordinary module imports."""
    from infernux.core.vfs import VfsRegistry
    from infernux.lib import _native_loader_path

    # The temporary suffix can push even valid import paths over MAX_PATH.
    # Extend only OS paths, preserving the exact mount spelling for VFS reads.
    io_root = Path(_native_loader_path(str(destination)))
    if (io_root / ".ready").is_file():
        return

    registry = VfsRegistry.instance()
    io_root.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{io_root.name}-", dir=io_root.parent))
    try:
        # Build directories on the owner thread. Read independent, immutable
        # entries through the mounted VFS, never unpackage the whole archive.
        modules = []
        directories = {temporary / folder for folder in directories}
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
        for record in manifest["files"]:
            logical = record["path"]
            if not logical.startswith(("Assets/", "Packages/", "infernux/")):
                continue
            if os.path.splitext(logical)[1].lower() not in _SCRIPT_FILE_SUFFIXES:
                continue
            target = temporary / logical
            if target.parent not in directories:
                target.parent.mkdir(parents=True, exist_ok=True)
                directories.add(target.parent)
            modules.append((target, str(destination / logical)))

        def stage(batch):
            for target, source in batch:
                target.write_bytes(registry.read_all(source))

        # After virtualizing cooked scripts, the remaining package stubs are
        # often cheaper to stage directly. Joining short-lived workers during
        # graphics driver discovery can contend with the Windows loader lock.
        # Always join every writer before publishing or discarding the tree.
        workers = min(8, os.cpu_count() or 1, len(modules) // 32)
        if workers < 2:
            stage(modules)
        else:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="PlayerImport") as pool:
                jobs = [pool.submit(stage, modules[i::workers]) for i in range(workers)]
                for job in jobs:
                    job.result()
        (temporary / ".ready").touch()
        _publish_cache_directory(temporary, io_root)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary, ignore_errors=True)


def mounted_project_vfs(path: str | Path | None = None):
    root = os.environ.get("_INFERNUX_PLAYER_VFS_PROJECT_ROOT")
    if not root:
        return None
    if path is not None:
        from infernux.engine.project_context import _runtime_content_roots

        candidate = Path(path)
        if not any(candidate.is_relative_to(content_root) for content_root in (root, *_runtime_content_roots())):
            return None
    from infernux.core.vfs import VfsRegistry

    return VfsRegistry.instance()


def project_file_exists(path: str | Path) -> bool:
    registry = mounted_project_vfs(path)
    return registry.exists(str(path)) if registry is not None else Path(path).is_file()


def read_project_bytes(path: str | Path) -> bytes:
    registry = mounted_project_vfs(path)
    if registry is None:
        return Path(path).read_bytes()
    if not registry.exists(str(path)):
        raise FileNotFoundError(path)
    return registry.read_all(str(path))


def read_project_json(path: str | Path):
    return json.loads(read_project_bytes(path).decode("utf-8"))


def _materialize_project_files(paths: Iterable[str]) -> None:
    """Supply real files to loaders that require operating-system paths."""
    from infernux.core.vfs import VfsRegistry

    registry = VfsRegistry.instance()
    with _package_materialization_lock:
        for target in map(Path, paths):
            if target.is_file():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            registry._materialize(str(target), target)


def _parallel_module_cache(data_root: str | Path, cache_root: str | Path) -> str:
    """Validate and materialize the indexed Parallel module generation."""

    root = Path(resolved_path(data_root))
    cache = Path(resolved_path(cache_root))
    archive, manifest = _validate_indexed_archive(
        root,
        "parallel",
        "Modules/Parallel.inxmod",
    )
    expected_hash = str(manifest["archive_sha256"])
    destination = cache / f"{_PARALLEL_CACHE_PREFIX}{expected_hash[:24]}"
    ready = destination / ".ready"
    try:
        cached_hash = ready.read_text(encoding="ascii").strip()
    except FileNotFoundError:
        pass
    else:
        if cached_hash != expected_hash:
            raise RuntimeError(f"Player runtime module cache has an invalid identity: {destination}")
        return str(destination)

    cache.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}-",
            dir=cache,
        )
    )
    try:
        extract_pack(archive, temporary)
        (temporary / ".ready").write_text(
            expected_hash + "\n", encoding="ascii", newline="\n"
        )
        _publish_cache_directory(temporary, destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary, ignore_errors=True)
    return str(destination)


def prepare_platform_player(package_root: str, cache_root: str) -> str:
    """Mount cooked assets and prepare the Player import root."""

    started = time.perf_counter()
    package = Path(resolved_path(package_root))
    cache = Path(resolved_path(cache_root))
    if not package.is_dir():
        raise RuntimeError(f"Platform Player package root is missing: {package}")
    if not (package / "Player.inxmanifest").is_file():
        raise RuntimeError(
            "Platform Player package root must be the cooked Data directory"
        )
    manifest_path = package / "Player.inxmanifest"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        flavor = manifest["product"]["flavor"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise RuntimeError("Platform Player runtime manifest is unreadable") from exc
    if flavor not in {"PlayerDebug", "PlayerRelease"}:
        raise RuntimeError("Platform Player runtime manifest has an invalid flavor")
    archive, content = _validate_indexed_archive(package, "content", "Content.inxpkg")
    indexed = time.perf_counter()
    digest = str(content["archive_sha256"])
    project_root = cache / f"{_SCRIPT_CACHE_PREFIX}vfs-{digest[:_CONTENT_CACHE_DIGEST_LENGTH]}"
    _mount_content(archive, content, str(project_root), mmap=True)
    mounted = time.perf_counter()
    _stage_player_imports(project_root, content)
    staged = time.perf_counter()
    os.environ["_INFERNUX_PLAYER_VFS_PROJECT_ROOT"] = str(project_root)

    os.environ["_INFERNUX_PLAYER_MODE"] = "1"
    os.environ["_INFERNUX_PLAYER_DATA_ROOT"] = str(package)
    persistent_root = os.environ.get(
        "_INFERNUX_PLAYER_PERSISTENT_DATA_ROOT", ""
    ).strip()
    if not persistent_root:
        persistent_root = str(cache.parent / "Data")
        os.environ["_INFERNUX_PLAYER_PERSISTENT_DATA_ROOT"] = persistent_root
    Path(persistent_root).mkdir(parents=True, exist_ok=True)
    os.environ["_INFERNUX_PLAYER_DEBUG_BUILD"] = (
        "1" if flavor == "PlayerDebug" else "0"
    )
    log_directory = cache / "Logs"
    log_directory.mkdir(parents=True, exist_ok=True)
    os.environ["_INFERNUX_PLAYER_LOG"] = str(log_directory / "player.log")
    from infernux.engine.player_log import write_player_log

    write_player_log(
        f"[Startup.Content] index={(indexed - started) * 1000.0:.1f}ms, "
        f"mount={(mounted - indexed) * 1000.0:.1f}ms, "
        f"stage_imports={(staged - mounted) * 1000.0:.1f}ms"
    )
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    return str(project_root)


def run_platform_player(package_root: str, cache_root: str) -> None:
    """Enter the shared standalone Player from a platform-native host."""

    project_root = prepare_platform_player(package_root, cache_root)
    from infernux.engine import run_player
    from infernux.lib import LogLevel

    run_player(project_root, engine_log_level=LogLevel.Debug)


__all__ = [
    "mount_player_content_vfs",
    "prepare_platform_player",
    "read_player_asset_catalog",
    "read_player_build_manifest",
    "run_platform_player",
]
