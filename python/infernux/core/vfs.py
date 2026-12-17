"""Streaming Virtual Filesystem (VFS) & Player Cook Dead-Asset Reachability Pruner.

Provides zero-extraction ranged IO and OS page-aligned read-only memory mapping over
``InxPack`` (``.inxpkg`` / ``.inm``) archives and loose authoring directories, eliminating
cold-start full package extraction to temporary files.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import os
from typing import TYPE_CHECKING, Iterable, Mapping, Sequence

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True)
class VfsStat:
    virtual_path: str
    mount_id: str
    raw_bytes: int
    stored_bytes: int
    archive_file_offset: int
    alignment: int
    compressed: bool
    memory_mapped: bool
    generation: int = 0


class VfsRegistry:
    """Python facade over the native thread-safe ``infernux::vfs::VfsRegistry``."""

    def __init__(self, *, use_global: bool = False) -> None:
        from infernux import lib

        self._native = (
            lib._Infernux._vfs_global_registry()
            if use_global
            else lib._Infernux._VfsRegistry()
        )

    @classmethod
    def instance(cls) -> "VfsRegistry":
        return cls(use_global=True)

    def mount_directory(
        self,
        mount_point: str,
        host_root: str | os.PathLike[str],
        *,
        priority: int = 0,
        mount_id: str = "",
    ) -> str:
        return self._native.mount_directory(
            mount_point, os.fsdecode(host_root), int(priority), str(mount_id)
        )

    def mount_inxpack(
        self,
        mount_point: str,
        archive_path: str | os.PathLike[str],
        *,
        priority: int = 0,
        mmap: bool = True,
        mount_id: str = "",
    ) -> str:
        return self._native.mount_inxpack(
            mount_point,
            os.fsdecode(archive_path),
            int(priority),
            bool(mmap),
            str(mount_id),
        )

    def unmount(self, mount_id: str) -> bool:
        return bool(self._native.unmount(str(mount_id)))

    def clear(self) -> None:
        self._native.clear()

    def exists(self, virtual_path: str) -> bool:
        return bool(self._native.exists(str(virtual_path)))

    def stat(self, virtual_path: str) -> VfsStat | None:
        raw = self._native.stat(str(virtual_path))
        if raw is None:
            return None
        return VfsStat(
            virtual_path=raw["virtual_path"],
            mount_id=raw["mount_id"],
            raw_bytes=int(raw["raw_bytes"]),
            stored_bytes=int(raw["stored_bytes"]),
            archive_file_offset=int(raw["archive_file_offset"]),
            alignment=int(raw["alignment"]),
            compressed=bool(raw["compressed"]),
            memory_mapped=bool(raw["memory_mapped"]),
            generation=int(raw.get("generation", 0)),
        )

    def list_entries(self, prefix: str = "") -> list[str]:
        return list(self._native.list_entries(str(prefix)))

    def read_range(self, virtual_path: str, offset: int, length: int) -> bytes:
        return self._native.read_range(str(virtual_path), int(offset), int(length))

    def read_into(self, virtual_path: str, out_buffer, *, offset: int = 0) -> int:
        return int(self._native.read_into(str(virtual_path), int(offset), out_buffer))

    def read_all(self, virtual_path: str) -> bytes:
        return self._native.read_all(str(virtual_path))

    def _materialize(self, virtual_path: str, destination: str | os.PathLike[str]) -> None:
        self._native.materialize(str(virtual_path), os.fsdecode(destination))

    def map_readonly_memoryview(
        self, virtual_path: str, *, offset: int = 0, length: int | None = None
    ) -> memoryview | None:
        st = self.stat(virtual_path)
        if st is None:
            raise FileNotFoundError(f"VFS entry not found: {virtual_path}")
        actual_len = st.raw_bytes - int(offset) if length is None else int(length)
        view_obj = self._native.try_map_slice(str(virtual_path), int(offset), actual_len)
        if view_obj is None:
            return None
        return memoryview(view_obj)

    def stream_mip_or_lod_chunk(
        self,
        virtual_path: str,
        chunk_offset: int,
        chunk_bytes: int,
        *,
        dtype=None,
    ) -> np.ndarray:
        """Zero-extraction Mip/LOD sub-range streaming directly from VFS into a NumPy view or array."""
        import numpy as np

        if dtype is None:
            dtype = np.uint8
        mapped = self.map_readonly_memoryview(
            virtual_path, offset=chunk_offset, length=chunk_bytes
        )
        if mapped is not None:
            return np.frombuffer(mapped, dtype=dtype)
        out = np.empty((chunk_bytes,), dtype=np.uint8)
        got = self.read_into(virtual_path, out, offset=chunk_offset)
        return out[:got].view(dtype)


def write_streaming_inxpack(
    sources: Sequence[tuple[str, str | bytes | memoryview | np.ndarray]],
    destination: str | os.PathLike[str],
    *,
    page_align: bool = True,
    force_store: bool = False,
    profile: str = "release",
    compression_level: int | None = None,
    text_header: str | bytes = "",
) -> dict:
    """Write a page-aligned (4KB) InxPack suitable for zero-extraction OS mmap streaming."""
    from infernux import lib

    hdr = text_header.decode("utf-8") if isinstance(text_header, bytes) else str(text_header)
    return lib._Infernux._inxpack_write(
        sources,
        os.fsdecode(destination),
        compression_level=compression_level,
        profile=profile,
        text_header=hdr,
        page_align=bool(page_align),
        force_store=bool(force_store),
    )


def prune_unreachable_assets(
    entry_roots: Iterable[str],
    dependency_graph: Mapping[str, Iterable[str]],
    all_assets: Iterable[str] | None = None,
) -> tuple[frozenset[str], frozenset[str]]:
    """Compute (reachable_guids, pruned_dead_guids) from build entry scenes & preload roots.

    Used during Player cook so unused editor test assets, unreferenced textures/meshes, and
    dead `.inm` checkpoints are stripped before packing ``Content.inxpkg``.
    """
    reachable: set[str] = set()
    queue = deque(str(r) for r in entry_roots if r)
    while queue:
        cur = queue.popleft()
        if cur in reachable:
            continue
        reachable.add(cur)
        for dep in dependency_graph.get(cur, ()):
            dep_str = str(dep)
            if dep_str and dep_str not in reachable:
                queue.append(dep_str)

    universe = set(str(a) for a in all_assets) if all_assets is not None else set(dependency_graph.keys()) | reachable
    pruned = universe - reachable
    return frozenset(reachable), frozenset(pruned)


__all__ = [
    "VfsRegistry",
    "VfsStat",
    "prune_unreachable_assets",
    "write_streaming_inxpack",
]
