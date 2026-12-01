"""Lifetime-based buffer planning and slab reuse after timeline completion."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
import threading
from typing import Any, Sequence
import weakref

import numpy as np

from infernux import compute


DEFAULT_ARENA_ALIGNMENT = 256  # Matches Vulkan/WebGPU minStorageBufferOffsetAlignment (<= 256B)


def _align_up(value: int, alignment: int = DEFAULT_ARENA_ALIGNMENT) -> int:
    if value <= 0:
        return alignment
    rem = value % alignment
    return value if rem == 0 else value + (alignment - rem)


@dataclass(frozen=True)
class ArenaSlotSpec:
    """Logical transient value participating in static liveness interval packing."""

    slot_id: int
    nbytes: int
    first_step: int
    last_step: int
    name: str = ""


@dataclass(frozen=True)
class ArenaPlacement:
    """Byte range allocated within a TransientArena."""

    slot_id: int
    byte_offset: int
    byte_size: int
    aligned_size: int
    first_step: int
    last_step: int


@dataclass(frozen=True)
class ArenaAllocationPlan:
    """Result of LivenessIntervalArenaPlanner offset assignment."""

    total_arena_bytes: int
    naive_sum_bytes: int
    alignment: int
    placements: dict[int, ArenaPlacement]

    @property
    def peak_saving_bytes(self) -> int:
        return max(0, self.naive_sum_bytes - self.total_arena_bytes)

    @property
    def memory_saving_ratio(self) -> float:
        if self.naive_sum_bytes <= 0:
            return 0.0
        return max(0.0, 1.0 - (self.total_arena_bytes / float(self.naive_sum_bytes)))


class LivenessArenaPlanner:
    """Packs non-overlapping transient tensor lifetimes into a single contiguous TransientArena.

    Uses Best-Fit Decreasing by Size (Moffat/LiteRT-style static offset planning):
    1. Align all transient buffers to ``alignment`` (default 256 bytes for RHI SSBO sub-views).
    2. Sort transient intervals by descending aligned byte size (tie-broken by earliest start).
    3. For each candidate slot, inspect all already-placed intervals whose liveness ``[first, last]``
       overlaps ``slot.[first, last]``, merge forbidden byte intervals, and place ``slot`` into the
       smallest fitting free gap (or append at the arena high-water mark).
    """

    def __init__(self, alignment: int = DEFAULT_ARENA_ALIGNMENT) -> None:
        if alignment <= 0 or (alignment & (alignment - 1)) != 0 or alignment % 4 != 0:
            raise ValueError("Arena alignment must be a positive power-of-two multiple of 4 bytes")
        self.alignment = alignment

    @staticmethod
    def _overlaps_time(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
        return not (a_end < b_start or b_end < a_start)

    def plan(self, specs: Sequence[ArenaSlotSpec]) -> ArenaAllocationPlan:
        if not specs:
            return ArenaAllocationPlan(0, 0, self.alignment, {})

        aligned_specs = [
            (
                spec,
                _align_up(max(4, int(spec.nbytes)), self.alignment),
            )
            for spec in specs
        ]
        naive_bytes = sum(aligned for _, aligned in aligned_specs)

        # Sort largest buffers first to minimize skyline fragmentation.
        ordered = sorted(
            aligned_specs,
            key=lambda item: (-item[1], item[0].first_step, item[0].slot_id),
        )

        placements: dict[int, ArenaPlacement] = {}
        placed_list: list[ArenaPlacement] = []
        high_water = 0

        for spec, aligned_sz in ordered:
            # Gather byte ranges occupied by temporally overlapping placements.
            occupied: list[tuple[int, int]] = []
            for prev in placed_list:
                if self._overlaps_time(spec.first_step, spec.last_step, prev.first_step, prev.last_step):
                    occupied.append((prev.byte_offset, prev.byte_offset + prev.aligned_size))

            occupied.sort(key=lambda seg: seg[0])
            merged: list[tuple[int, int]] = []
            for seg_start, seg_end in occupied:
                if not merged or seg_start > merged[-1][1]:
                    merged.append((seg_start, seg_end))
                else:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], seg_end))

            # Scan gaps for best-fit (smallest gap >= aligned_sz).
            best_offset: int | None = None
            best_gap_size: int | None = None
            cursor = 0
            for occ_start, occ_end in merged:
                gap = occ_start - cursor
                if gap >= aligned_sz:
                    if best_gap_size is None or gap < best_gap_size:
                        best_offset = cursor
                        best_gap_size = gap
                cursor = max(cursor, occ_end)

            chosen_offset = cursor if best_offset is None else best_offset
            high_water = max(high_water, chosen_offset + aligned_sz)
            placement = ArenaPlacement(
                slot_id=spec.slot_id,
                byte_offset=chosen_offset,
                byte_size=max(4, int(spec.nbytes)),
                aligned_size=aligned_sz,
                first_step=spec.first_step,
                last_step=spec.last_step,
            )
            placements[spec.slot_id] = placement
            placed_list.append(placement)

        return ArenaAllocationPlan(
            total_arena_bytes=high_water,
            naive_sum_bytes=naive_bytes,
            alignment=self.alignment,
            placements=placements,
        )


class TransientArena:
    """Single backing Buffer partitioned into non-overlapping typed sub-views via an ArenaAllocationPlan."""

    def __init__(self, plan: ArenaAllocationPlan, *, device: str = "cpu") -> None:
        self.plan = plan
        self.device = device
        words = max(1, (max(4, plan.total_arena_bytes) + 3) // 4)
        self._backing = compute.Buffer._empty(shape=words, dtype=np.uint32, device=device)
        self._closed = False

    @property
    def nbytes(self) -> int:
        return self.plan.total_arena_bytes

    def slice_buffer(
        self,
        slot_id: int,
        shape: tuple[int, ...],
        dtype: str | np.dtype = "float32",
        *,
        readonly: bool = False,
    ) -> compute.Buffer:
        """Return a typed Buffer view at the planned byte offset for ``slot_id``."""
        if self._closed:
            raise RuntimeError("TransientArena is closed")
        dt = compute._buffer_dtype(dtype)
        placement = self.plan.placements[slot_id]
        byte_offset = int(placement.byte_offset)
        logical_shape = compute._logical_shape(shape or (1,))
        if byte_offset % dt.scalar.itemsize != 0:
            raise ValueError("Arena placement byte offset is misaligned for the requested dtype")
        if self.device == "gpu":
            return compute.Buffer._wrap_native(
                self._backing._native,
                shape=logical_shape,
                dtype=dt,
                device="gpu",
                byte_offset=self._backing._byte_offset + byte_offset,
                readonly=readonly,
                host=self._backing._host,
            )
        byte_len = math.prod(logical_shape) * dt.itemsize
        raw_bytes = self._backing._array.view(np.uint8).reshape(-1)
        sub_bytes = raw_bytes[byte_offset : byte_offset + byte_len]
        view = object.__new__(compute.Buffer)
        view._configure(logical_shape, dt, "cpu")
        arr = sub_bytes.view(dt.scalar).reshape(view._storage_shape)
        if readonly or self._backing.readonly:
            arr = arr.view()
            arr.flags.writeable = False
        view._array = arr
        view._byte_offset = byte_offset
        view._readonly = bool(readonly or self._backing.readonly)
        view._ownership = "borrowed"
        return view

    def slice_float32(self, slot_id: int, shape: tuple[int, ...], *, readonly: bool = False) -> compute.Buffer:
        """Return a float32 Buffer view at the planned offset for ``slot_id``."""
        return self.slice_buffer(slot_id, shape, "float32", readonly=readonly)

    def close(self, *, flush: bool = False) -> None:
        if not self._closed:
            self._closed = True
            if not self._backing.closed:
                self._backing._close(flush=flush)


def _make_host_ref(host):
    if host is None:
        return None
    try:
        return weakref.ref(host)
    except TypeError:
        return host


def _resolve_host_ref(entry: "_SlabEntry"):
    ref = entry.host_ref
    if ref is None:
        return getattr(entry.buffer, "_host", None)
    if isinstance(ref, weakref.ReferenceType):
        return ref()
    return getattr(entry.buffer, "_host", None) or ref


def _resolve_slab_request(
    shape: int | tuple[int, ...],
    dtype: Any,
) -> tuple[tuple[int, ...], compute._BufferDType, int]:
    logical_shape = (
        (max(1, int(shape)),)
        if isinstance(shape, int)
        else tuple(max(1, int(s)) for s in (shape or (1,)))
    )
    numel = max(1, math.prod(logical_shape))
    layouts = compute._buffer_dtypes()
    probe = np.float32 if dtype is float else (np.int32 if dtype is int else dtype)
    if isinstance(probe, compute._BufferDType) or probe in layouts:
        buf_dt = compute._buffer_dtype(probe)
        return logical_shape, buf_dt, numel * buf_dt.itemsize

    try:
        np_dt = np.dtype(probe)
    except Exception:
        np_dt = None

    if np_dt is not None and np_dt in layouts:
        buf_dt = layouts[np_dt]
        return logical_shape, buf_dt, numel * buf_dt.itemsize

    from .dtypes import resolve_dtype

    dt_desc = resolve_dtype(dtype)
    if dt_desc.name in ("float32", "int32", "uint32", "int64"):
        buf_dt = compute._buffer_dtype(dt_desc.carrier_np_dtype)
        return logical_shape, buf_dt, numel * buf_dt.itemsize

    total_bytes = max(4, ((dt_desc.storage_bytes(numel) + 3) // 4) * 4)
    words = total_bytes // 4
    return (words,), compute._buffer_dtype(np.uint32), total_bytes


def _slice_slab_backing(
    backing: compute.Buffer,
    view_shape: tuple[int, ...],
    buf_dt: compute._BufferDType,
    req_bytes: int,
    key: tuple[str, str, int],
) -> compute.Buffer:
    if backing.device == "gpu":
        view = compute.Buffer._wrap_native(
            backing._native,
            shape=view_shape,
            dtype=buf_dt,
            device="gpu",
            byte_offset=backing._byte_offset,
            readonly=False,
            host=backing._host,
        )
    elif buf_dt.scalar == np.dtype(np.uint32) and buf_dt.lanes == 1:
        view = backing.view(offset=0, count=math.prod(view_shape), shape=view_shape)
    else:
        raw_bytes = backing._array.view(np.uint8).reshape(-1)[:req_bytes]
        view = object.__new__(compute.Buffer)
        view._configure(view_shape, buf_dt, "cpu")
        view._array = raw_bytes.view(buf_dt.scalar).reshape(view._storage_shape)
        view._ownership = "borrowed"
    view._slab_backing = backing  # type: ignore[attr-defined]
    view._slab_key = key          # type: ignore[attr-defined]
    return view


@dataclass
class _SlabEntry:
    buffer: compute.Buffer
    bucket_bytes: int
    release_ticket: int
    host_ref: object = None
    serial: int = 0


class CachingSlabAllocator:
    """GPU fence-safe, byte-bucketed slab allocator for dynamic Tensor and Buffer allocations.

    Reuses pooled slabs across matching ``(device, "bytes", bucket_bytes)`` keys:
    - Size-class bucketing (power-of-two and three-quarter power-of-two steps aligned
      to 256 bytes up to 1 MiB, and 256 KiB multiples above 1 MiB).
    - GPU fence & exclusive-view verification: before reusing a GPU slab, verifies
      ``host.is_serial_complete(entry.serial)`` AND ``backing._native.can_reuse_exclusive(1)``.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pools: dict[tuple[str, str, int], list[_SlabEntry]] = defaultdict(list)
        self._current_ticket: int = 1
        self._completed_ticket: int = 1
        self._allocated_bytes: int = 0
        self._reserved_bytes: int = 0
        self._cache_hits: int = 0
        self._cache_misses: int = 0

    @staticmethod
    def bucket_size(nbytes: int) -> int:
        nbytes = max(DEFAULT_ARENA_ALIGNMENT, int(nbytes))
        if nbytes <= 1024 * 1024:
            # Round to power-of-two or half-step power-of-two aligned to 256B
            p2 = 1 << (nbytes - 1).bit_length()
            half = p2 >> 1
            candidate = half + (half >> 1) if half >= DEFAULT_ARENA_ALIGNMENT and nbytes <= half + (half >> 1) else p2
            return _align_up(candidate, DEFAULT_ARENA_ALIGNMENT)
        # 256 KiB granularity above 1 MiB
        return _align_up(nbytes, 256 * 1024)

    @property
    def current_ticket(self) -> int:
        return self._current_ticket

    @property
    def completed_ticket(self) -> int:
        return self._completed_ticket

    def advance_timeline(self, *, mark_completed: bool = True) -> int:
        with self._lock:
            self._current_ticket += 1
            if mark_completed:
                self._completed_ticket = self._current_ticket
            return self._current_ticket

    def notify_completed(self, ticket: int) -> None:
        with self._lock:
            if ticket > self._completed_ticket:
                self._completed_ticket = ticket

    @staticmethod
    def _can_reuse_gpu_entry(entry: _SlabEntry) -> bool:
        backing = entry.buffer
        native = getattr(backing, "_native", None)
        host = _resolve_host_ref(entry)
        if backing.closed or native is None or host is None:
            return False
        if compute._is_referenced_in_open_stream(host, native):
            return False
        req_serial = max(int(entry.serial), int(getattr(native, "last_write_serial", 0)))
        if req_serial > 0 and not bool(host.is_serial_complete(req_serial)):
            return False
        if bool(native.can_reuse_exclusive(1)):
            return True
        host.collect()
        compute._collect_retiring_native_kernels()
        return bool(native.can_reuse_exclusive(1))

    def allocate(self, shape: int | tuple[int, ...], dtype: Any = np.float32, device: str = "cpu") -> tuple[compute.Buffer, int]:
        view_shape, buf_dt, req_bytes = _resolve_slab_request(shape, dtype)
        bucket = self.bucket_size(req_bytes)
        bucket_words = max(1, bucket // 4)
        key = (device, "bytes", bucket)

        reused_backing: compute.Buffer | None = None
        with self._lock:
            pool = self._pools[key]
            for idx in range(len(pool) - 1, -1, -1):
                entry = pool[idx]
                if entry.buffer.closed:
                    pool.pop(idx)
                    self._reserved_bytes = max(0, self._reserved_bytes - entry.bucket_bytes)
                    continue
                if device == "gpu":
                    if not self._can_reuse_gpu_entry(entry):
                        continue
                else:
                    if entry.release_ticket > self._completed_ticket:
                        continue
                pool.pop(idx)
                entry.buffer._slab_pooled = False  # type: ignore[attr-defined]
                self._cache_hits += 1
                self._allocated_bytes += bucket
                reused_backing = entry.buffer
                break

            if reused_backing is None:
                self._cache_misses += 1
                self._reserved_bytes += bucket
                self._allocated_bytes += bucket

        if reused_backing is not None:
            view = _slice_slab_backing(reused_backing, view_shape, buf_dt, req_bytes, key)
            return view, bucket

        backing = compute.Buffer._empty(shape=bucket_words, dtype=np.uint32, device=device)
        backing._enable_overwrite_storage_reuse()
        backing._slab_pooled = False  # type: ignore[attr-defined]
        view = _slice_slab_backing(backing, view_shape, buf_dt, req_bytes, key)
        return view, bucket

    def _pool_backing(
        self,
        backing: compute.Buffer,
        key: tuple[str, str, int],
        *,
        release_ticket: int | None = None,
    ) -> bool:
        if backing is None or key is None or backing.closed:
            return False
        device, _, bucket = key
        host = getattr(backing, "_host", None)
        native = getattr(backing, "_native", None)
        serial = 0
        host_ref = None
        if device == "gpu" and host is not None and native is not None:
            host_ref = _make_host_ref(host)
            serial = max(
                compute._last_submitted_serial_for_host(host),
                int(getattr(native, "last_write_serial", 0)),
            )
        with self._lock:
            ticket = self._current_ticket if release_ticket is None else int(release_ticket)
            if getattr(backing, "_slab_pooled", False):
                for entry in self._pools[key]:
                    if entry.buffer is backing:
                        entry.release_ticket = max(entry.release_ticket, ticket)
                        entry.serial = max(entry.serial, serial)
                        if host_ref is not None:
                            entry.host_ref = host_ref
                        break
                return False
            backing._slab_pooled = True  # type: ignore[attr-defined]
            self._allocated_bytes = max(0, self._allocated_bytes - bucket)
            self._pools[key].append(
                _SlabEntry(
                    buffer=backing,
                    bucket_bytes=bucket,
                    release_ticket=ticket,
                    host_ref=host_ref,
                    serial=serial,
                )
            )
        return True

    def recycle(self, buf: compute.Buffer, *, release_ticket: int | None = None) -> bool:
        backing = getattr(buf, "_slab_backing", None)
        key = getattr(buf, "_slab_key", None)
        if backing is None or key is None or backing.closed:
            return False
        pooled = self._pool_backing(backing, key, release_ticket=release_ticket)
        if buf is not backing and not buf.closed:
            buf._close(flush=False)
        return pooled

    def recycle_shared(self, buf: compute.Buffer, *, release_ticket: int | None = None) -> bool:
        """Return a slab's backing allocation to the pool without closing ``buf``.

        Safe for saved forward activations in autograd: if external Python code
        still holds ``buf`` (or its owning ``Tensor``), ``python_view_count > 1``
        blocks reuse until the last Python view is released.
        """
        backing = getattr(buf, "_slab_backing", None)
        key = getattr(buf, "_slab_key", None)
        if backing is None or key is None or backing.closed:
            return False
        return self._pool_backing(backing, key, release_ticket=release_ticket)

    def empty_cache(self) -> int:
        with self._lock:
            to_close: list[compute.Buffer] = []
            freed = 0
            for entries in self._pools.values():
                for entry in entries:
                    entry.buffer._slab_pooled = False  # type: ignore[attr-defined]
                    to_close.append(entry.buffer)
                    freed += entry.bucket_bytes
                entries.clear()
            self._pools.clear()
            self._reserved_bytes = max(0, self._reserved_bytes - freed)
        for b in to_close:
            if not b.closed:
                b._close(flush=False)
        return freed

    def memory_stats(self) -> dict[str, int]:
        with self._lock:
            cached = sum(e.bucket_bytes for entries in self._pools.values() for e in entries)
            return {
                "allocated_bytes": self._allocated_bytes,
                "reserved_bytes": self._reserved_bytes,
                "cached_free_bytes": cached,
                "cache_hits": self._cache_hits,
                "cache_misses": self._cache_misses,
                "current_ticket": self._current_ticket,
                "completed_ticket": self._completed_ticket,
            }


_DEFAULT_SLAB_ALLOCATOR = CachingSlabAllocator()


def default_slab_allocator() -> CachingSlabAllocator:
    return _DEFAULT_SLAB_ALLOCATOR


def alloc_gpu_slab(shape: int | tuple[int, ...], dtype: Any = "float32") -> compute.Buffer:
    """Allocate a byte-bucketed GPU Buffer view from the default slab pool."""
    buf, _ = _DEFAULT_SLAB_ALLOCATOR.allocate(shape, dtype=dtype, device="gpu")
    return buf


def alloc_gpu_f32_slab(numel: int) -> compute.Buffer:
    """Allocate a flat 1D float32 GPU Buffer view from the default slab pool."""
    buf, _ = _DEFAULT_SLAB_ALLOCATOR.allocate((max(1, int(numel)),), dtype=np.float32, device="gpu")
    return buf


def recycle_gpu_slab(buf: compute.Buffer | None) -> bool:
    """Recycle a slab-backed GPU Buffer view (or close non-slab temporary views cleanly)."""
    if buf is None:
        return False
    if _DEFAULT_SLAB_ALLOCATOR.recycle(buf):
        return True
    if getattr(buf, "_slab_backing", None) is None and not buf.closed:
        buf._close(flush=False)
    return False


__all__ = [
    "DEFAULT_ARENA_ALIGNMENT",
    "ArenaSlotSpec",
    "ArenaPlacement",
    "ArenaAllocationPlan",
    "LivenessArenaPlanner",
    "TransientArena",
    "CachingSlabAllocator",
    "default_slab_allocator",
    "alloc_gpu_slab",
    "alloc_gpu_f32_slab",
    "recycle_gpu_slab",
]
