"""Budgeted CPU/GPU buffer transfers, value leases, and explicit Readback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal
import weakref

import numpy as np

if TYPE_CHECKING:
    from .compute import Buffer

from infernux._compute_recording import (
    _command_recording,
    _command_streams,
    _explicit_recording_depth,
    _record_activity,
    _recording_depth,
)
from infernux.compute_source import BufferSource
from infernux.engine.runtime_dispatch import assert_runtime_owner_thread

from . import compute as _c
from .compute import (
    _BufferDType,
    _automatic_cost,
    _cancel_work_commands,
    _command_source_ids,
    _command_stream,
    _drain_commands,
    _has_open_write,
    _has_pending_write,
    _managed_empty,
    _native_storage_blocks,
    _prepare_commands,
    _prepare_readbacks,
    _readback_destination,
    _readbacks,
    _remove_empty_stream,
    _seal_commands,
    _storage_blocks,
)


@dataclass(frozen=True)
class _TransferStep:
    kind: str
    begin: int
    end: int
    allocate: bool = False

    @property
    def domain(self):
        return "gpu" if self.kind in ("upload", "device_copy", "readback", "submit") else "host"


def _transfer_chunk_bytes(chunk_bytes, itemsize):
    result = chunk_bytes // itemsize * itemsize
    if not result:
        raise ValueError("transfer_bytes must fit at least one complete element")
    return result


def _transfer_prepare_bytes(nbytes, source_storage, target_storage):
    if source_storage == target_storage:
        return 0
    if target_storage == "gpu":
        from infernux.lib import _Infernux

        return nbytes + _Infernux._compute_upload_staging_bytes(nbytes)
    return 2 * nbytes


def _fit_aligned_range(extent, itemsize, fits):
    maximum = max(0, extent // itemsize * itemsize)
    if not maximum or fits(maximum):
        return maximum
    # Staging pages change size in steps. Find the largest whole-element range
    # within the actual working set, including at a page-class boundary.
    lo, hi = 0, maximum // itemsize
    while lo < hi:
        middle = (lo + hi + 1) // 2
        if fits(middle * itemsize):
            lo = middle
        else:
            hi = middle - 1
    return lo * itemsize


def _fit_transfer_chunk(chunk_bytes, itemsize, available, source_storage, target_storage):
    return _fit_aligned_range(chunk_bytes, itemsize,
        lambda size: _transfer_prepare_bytes(size, source_storage, target_storage) <= available)


def _transfer_work(nbytes, chunk_bytes, *, source_storage, target_storage, begin=0,
                   pending_end=0, allocate=True, prepared=False, accepted=False, readback_ready=False):
    """Numerical recipe shared by live cursors and future model-entry layouts.

    Storage names describe physical CPU/GPU storage; a web CPU fallback still
    has CPU storage. This function owns and allocates no Buffer or device work.
    """
    blocks = []

    def block(first, last, kind=None):
        action = (kind if kind is not None else "copy_host" if source_storage == target_storage == "cpu" else
                  "device_copy" if source_storage == target_storage == "gpu" else
                  "upload" if target_storage == "gpu" else "readback")
        steps = (_TransferStep(action, first, last, allocate),)
        if action in ("readback", "submit") and target_storage == "cpu":
            steps += (_TransferStep("materialize", first, last),)
        return steps

    if readback_ready or accepted and target_storage == "cpu":
        blocks.append(((_TransferStep("materialize", begin, pending_end, allocate),), 1))
        begin, allocate = pending_end, False
    elif accepted:
        begin = pending_end
    elif prepared:
        blocks.append((block(begin, pending_end, "submit"), 1))
        begin, allocate = pending_end, False
    if begin < nbytes and allocate:
        end = min(nbytes, begin+chunk_bytes)
        blocks.append((block(begin, end), 1))
        begin, allocate = end, False
    full, tail = divmod(nbytes-begin, chunk_bytes)
    middle = full if tail else max(0, full-1)
    if middle:
        blocks.append((block(begin, begin+chunk_bytes), middle))
        begin += middle*chunk_bytes
    if begin < nbytes:
        blocks.append((block(begin, nbytes), 1))
    return tuple(blocks)


def _transfer_host_key(identity, nbytes, step, *, finalizing=False):
    return ("transfer-host", *identity, step.kind, step.end-step.begin,
            nbytes if step.allocate else None, finalizing)


def _freeze_cpu_buffer(source, frame_work):
    """One atomic host snapshot shared by transfer and numerical admission."""
    reservation = frame_work.try_reserve_cpu_storage(source.nbytes)
    if reservation is None:
        raise ValueError("CPU source capture exceeds host storage capacity")
    snapshot = None
    try:
        snapshot = _c.Buffer._empty(shape=source.shape, dtype=source.dtype, device="cpu")
        # Borrowed Buffer views and NumPy slices retain the owning ndarray.
        # Request retirement alone does not prove the allocation was freed.
        weakref.finalize(snapshot._array, lambda claim: None, reservation)
        np.copyto(snapshot._array, source._array.reshape(snapshot._storage_shape), casting="no")
        snapshot._array.flags.writeable = False
        snapshot._readonly = True
        snapshot._description = None
        return snapshot
    except BaseException:
        if snapshot is not None:
            snapshot._close(flush=False)
        raise
    finally:
        # An exception traceback can retain this frame after a failed allocation.
        reservation = None


def _freeze_gpu_buffer(source):
    """Retain one accepted GPU value without copying it at capture time."""
    _accepted_buffer_version(source)
    return _freeze_gpu_storage(source)


def _freeze_gpu_storage(source):
    value = source.view(readonly=True)
    try:
        value._native = source._native.freeze()
        value._description = None
        return value
    except BaseException:
        value._close(flush=False)
        raise


def _accepted_buffer_version(source):
    if int(source._host.identity) != int(_c._native_compute_host().identity):
        raise ValueError("source must belong to the active engine")
    if not int(source._native.last_write_serial) or not source._native.has_initialized_range(source._byte_offset, source.nbytes):
        raise ValueError("source requires an accepted producer for its full range")
    version = tuple(source._native.last_write_submission)
    if not _buffer_version_current(source, version):
        raise ValueError("source has an unaccepted writer")
    return version


def _buffer_version_current(source, version):
    if source.closed or tuple(source._native.last_write_submission) != version:
        return False
    stream = _command_streams().get(int(source._host.identity))
    return stream is None or not _has_pending_write(stream, source._native)


class _CommandValueLease:
    """One logical input view at one ordinary compute packet's acceptance."""
    device = "gpu"

    def __init__(self, identity, source, shape):
        self.identity, self.shape = identity, shape
        self.layout = source._dtype
        self.dtype = self.layout.scalar
        self.storage = source.view(readonly=True)
        self.done = False
        self.error = ""

    @property
    def ready(self):
        return self.done and self.storage is not None

    @property
    def transfer_key(self):
        return self.identity

    @property
    def storage_claims(self):
        return _storage_blocks((self.storage,))

    def publish(self, completion):
        source = self.storage
        try:
            # Native acceptance stamps this packet's ticket on its writes
            # before this callback. No other submission can write in between.
            # The frozen allocation retains its full native device/queue ticket.
            if (source._native.last_write_serial != completion.submission_serial or
                    not source._native.has_initialized_range(source._byte_offset, source.nbytes)):
                raise ValueError("compute producer did not initialize the complete input range")
            self.storage = _freeze_gpu_storage(source)
            self.done = True
        except Exception as error:
            self.reject(str(error) or "compute producer capture failed")

    def reject(self, reason):
        self.storage = None
        self.error = reason
        self.done = True

    def acquire(self):
        return self.storage.view(readonly=True)


class _CommandBufferSource(BufferSource):
    def __init__(self, lease, requires_grad):
        super().__init__(lease)
        self._layout = lease.layout
        self._requires_grad = requires_grad

    @property
    def dtype(self):
        return self._layout if self._layout.lanes > 1 else super().dtype

    @property
    def requires_grad(self):
        return self._requires_grad


def _pending_managed_source(source, *, shape=None, requires_grad=False):
    """Capture the writer preceding a managed call without admitting its FIFO."""
    if source._deferred_source is not None:
        return source._deferred_source
    if (not getattr(_command_recording, "automatic_depth", 0) or _explicit_recording_depth()
            or source._native is None):
        return None
    source._require_open()
    stream = _command_streams().get(int(source._host.identity))
    if stream is None or stream["failure"] is not None:
        return None
    if _has_open_write(stream, source._native):
        _seal_commands(stream)
    packet = next((item for item in reversed(stream["pending"])
                   if item.native.has_pending_write(source._native)), None)
    if packet is None:
        return None
    shape = source.shape if shape is None else shape
    key = (id(source._native), source._byte_offset, source.nbytes, shape, source.dtype)
    if packet.sources is None:
        packet.sources = weakref.WeakValueDictionary()
    lease = packet.sources.get(key)
    if lease is None:
        lease = _CommandValueLease(("compute-packet", next(_command_source_ids)), source, shape)
        packet.sources[key] = lease
    return _CommandBufferSource(lease, requires_grad)


class _TransferCursor:
    """One private copied value, one packet or completed readback at a time."""

    def __init__(self, source, device, chunk_bytes):
        self.shape, self.dtype, self.nbytes = source.shape, source._dtype, source.nbytes
        # Larger Vulkan uploads use the same capacity-checked staging pool.
        self.chunk_bytes = _transfer_chunk_bytes(chunk_bytes, self.dtype.itemsize)
        self.device = device
        self.host = source._host
        if device == "gpu":
            self.host = _c._native_compute_host()
        if source._native is not None:
            self.source_version = _accepted_buffer_version(source)
        else:
            self.source_version = None
        self.source = _freeze_gpu_buffer(source) if source._native is not None else source.view(readonly=True)
        self._owned_source = False
        self.target = self.snapshot = self.readback = None
        self.completed_bytes = self.pending_end = 0
        self.readback_ready = False

    @classmethod
    def _take_owned_cpu(cls, source, device, chunk_bytes):
        """Consume an unpublished CPU allocation after its writer has finished.

        The engine caller retains no writable NumPy aliases. The original
        wrapper closes only after construction succeeds; this cursor keeps the
        readonly source allocation, without another full-size snapshot.
        """
        source._require_open()
        if source.device != "cpu" or source._ownership != "owned" or source._readonly:
            raise ValueError("private transfer requires an owned writable CPU allocation")
        result = cls(source, device, chunk_bytes)
        try:
            source._close(flush=False)
        except BaseException:
            result.close()
            raise
        result._owned_source = True
        return result

    @property
    def done(self):
        return self.completed_bytes == self.nbytes

    @property
    def execution_domain(self):
        return "gpu" if self.next_step().domain == "gpu" else "cpu"

    def remaining_work(self, *, prepared=False, accepted=False):
        """Pure, bounded-size recipe from this cursor's actual byte position.

        Each pair contains a small tuple of actions and its repeat count. A
        readback alternates device copy and host materialization per block;
        long buffers never require a descriptor per byte range. Packet facts
        belong to the caller: a prepared range has not necessarily executed.
        The recipe completes data movement, not its consumer's publication.
        """
        return _transfer_work(self.nbytes, self.chunk_bytes,
            source_storage=self.source_storage, target_storage=self.target_storage,
            begin=self.completed_bytes, pending_end=self.pending_end, allocate=self.target is None,
            prepared=prepared, accepted=accepted, readback_ready=self.readback_ready)

    def next_step(self, *, prepared=False):
        work = self.remaining_work(prepared=prepared)
        return (work[0][0][0] if work else
                _TransferStep("complete", self.nbytes, self.nbytes, self.target is None))

    @property
    def cost_identity(self):
        return self.source.device, self.device, self.source.dtype, 0 if self.host is None else int(self.host.identity)

    def host_cost_key(self, step, *, finalizing=False):
        return _transfer_host_key(self.cost_identity, self.nbytes, step, finalizing=finalizing)

    @property
    def reserved_bytes(self):
        return self.nbytes * (2 if self.source_version is None and not self._owned_source else 1)

    @property
    def source_storage(self):
        return "cpu" if self.source_version is None else "gpu"

    @property
    def target_storage(self):
        return self.device if self.host is not None else "cpu"

    @property
    def prepare_bytes(self):
        return _transfer_prepare_bytes(min(self.chunk_bytes, self.nbytes - self.completed_bytes),
                                       self.source_storage, self.target_storage)

    def limit_chunk(self, available):
        if self.prepare_bytes <= available:
            return
        chunk = _fit_transfer_chunk(min(self.chunk_bytes, self.nbytes - self.completed_bytes),
                                    self.dtype.itemsize, available, self.source_storage, self.target_storage)
        if not chunk:
            raise ValueError("transfer preparation cannot fit one element in numerical capacity")
        self.chunk_bytes = chunk

    @property
    def native_blocks(self):
        return (() if self.readback is None else
                tuple(_native_storage_blocks(int(self.host.identity), self.readback)))

    def capture_source(self, frame_work):
        """Freeze CPU input once; a read-only alias alone is not a snapshot."""
        if self.source_version is not None or self._owned_source:
            return
        old = self.source
        snapshot = _freeze_cpu_buffer(old, frame_work)
        self.source = self.snapshot = snapshot
        old._close(flush=False)

    def is_current(self):
        if self.source.closed:
            return False
        if self.source_version is None:
            return True
        if not _buffer_version_current(self.source, self.source_version):
            return False
        return (self.readback is None or not int(self.readback.submission_serial)
                or tuple(self.readback.source_write_submission) == self.source_version)

    def ensure_target(self):
        if self.target is None:
            self.target = _managed_empty(shape=self.shape, dtype=self.dtype, device=self.device)

    def next_range(self):
        step = self.next_step()
        return step.begin, step.end

    def copy_host_range(self, begin, end):
        np.copyto(self.target._array.view(np.uint8).reshape(-1)[begin:end],
                  self.source._array.view(np.uint8).reshape(-1)[begin:end], casting="no")
        self.completed_bytes = end

    def prepare(self, begin, end):
        assert_runtime_owner_thread()
        if _recording_depth():
            raise RuntimeError("managed GPU work cannot prepare inside compute.recording")
        commands = {"updates": [], "dispatches": [], "updated": set(), "mesh_attributes": {}}
        reads = ()
        copies = ()
        packet = None
        try:
            kind = self.next_step().kind
            if kind == "device_copy":
                copies = ((self.source._native, self.target._native, self.source._byte_offset + begin,
                           self.target._byte_offset + begin, end - begin),)
            elif kind == "upload":
                data = memoryview(self.source._array).cast("B")[begin:end]
                commands["updates"].append((self.target._native, data, self.target._byte_offset + begin))
            else:
                reads = ((self.source._native, self.source._byte_offset + begin, end - begin),)
            packet = _prepare_commands(self.host, commands, reads, copies=copies)
            if self.device == "cpu":
                self.readback = packet.native.readback(0)
            self.pending_end = end
            return packet
        except BaseException:
            if packet is not None:
                _cancel_work_commands(self.host, packet)
            raise
        finally:
            for values in commands.values():
                values.clear()
            commands.clear()
            data = reads = copies = None

    def consume_execution(self):
        if self.device == "gpu":
            self.completed_bytes = self.pending_end
            self.pending_end = 0
        else:
            self.readback_ready = True

    def discard_prepared(self):
        if self.readback is not None:
            self.readback.cancel()
            self.readback = None
        self.pending_end = 0

    def materialize(self):
        """Only called with owner credit after the exact copy completion."""
        scalar_bytes = int(self.dtype.scalar.itemsize)
        target = self.target._array.reshape(-1)[
            self.completed_bytes // scalar_bytes:self.pending_end // scalar_bytes]
        self.readback.copy_into(target)
        self.completed_bytes = self.pending_end
        self.pending_end = 0
        self.readback = None
        self.readback_ready = False

    def close(self):
        if self.readback is not None:
            self.readback.cancel()
            self.readback = None
        for value in (self.source, self.target):
            if value is not None:
                value._close(flush=False)
        self.source = self.target = self.snapshot = self.host = None


def transfer(source: Buffer | BufferSource, *, device: Literal["cpu", "gpu"], finish_within_frames=None, finish_within_ms=None, budget=None):
    """Release a budgeted copy; result stays private until complete.

    CPU input is captured once during release and must not be concurrently
    modified during that capture. GPU input retains its accepted value or the
    value of its preceding writer in an automatic engine callback. A pending
    writer or BufferSource uses the same request, host budget and completion
    window once its value can bind. Ordinary buffer read/write methods retain
    their synchronous semantics.
    """
    from infernux.application import Application

    engine = Application._current_engine()
    if engine is None:
        raise RuntimeError("managed transfers require an active Engine")
    owner = engine._cpu_work(budget)
    request = owner.release_transfer(source, device=device, window_opportunities=finish_within_frames,
                                     finish_within_ms=finish_within_ms)
    return engine._wake_cpu_request(owner, request)


def _queue_gpu_copies(host, copies):
    """Record device copies after all preceding commands without a CPU wait."""
    stream = _command_stream(host)
    _seal_commands(stream)
    packet = _seal_commands(stream, source=dict(updates=[], dispatches=[], updated=set(), mesh_attributes={}),
        copies=copies)
    _record_activity()
    return packet


def _copy_gpu_into(source, target):
    """Record an ordered byte copy into existing storage, including view offsets."""
    source._require_open()
    target._require_writable()
    if (source._native is None or target._native is None or source.nbytes != target.nbytes
            or int(source._host.identity) != int(target._host.identity)):
        raise ValueError("GPU copy requires equal byte ranges on one compute host")
    return _queue_gpu_copies(source._host,
        ((source._native, target._native, source._byte_offset, target._byte_offset, source.nbytes),))


@_automatic_cost
def _copy_buffers(sources, device):
    """Copy an independent value set at one ordinary FIFO boundary.

    New destinations cannot alias the sources. Uploads and device copies may
    therefore share a packet; GPU reads share one snapshot packet. Managed
    transfers continue to use their resumable transfer cursor and frame budget.
    """
    sources = tuple(sources)
    for source in sources:
        source._require_open()
    if not sources:
        return ()
    targets, reads, updates, copies = [], [], [], []
    packet = host = None
    try:
        if device == "cpu":
            moving = tuple((index, source) for index, source in enumerate(sources) if source._array is None)
            targets = [None] * len(sources)
            for index, source in enumerate(sources):
                if source._array is not None:
                    targets[index] = _c.Buffer(shape=source.element_count, dtype=source._dtype,
                                             device="cpu", data=source.numpy(copy=False))
            if moving:
                host = moving[0][1]._host
                stream, packet, reads = _prepare_readbacks(host,
                    ((source, source._byte_offset, source.nbytes) for _, source in moving),
                    ((source._dtype, source.shape) for _, source in moving))
                _drain_commands(stream, block=True, until=packet)
                _remove_empty_stream(stream)
                for (index, _), read in zip(moving, reads, strict=True):
                    targets[index] = read.get_data()
        elif device == "gpu":
            if _recording_depth():
                raise RuntimeError("owned GPU copies cannot start inside compute.recording")
            host = _c._native_compute_host()
            for source in sources:
                target = _c.Buffer._empty(shape=source.element_count if source._array is not None else source.shape,
                                       dtype=source._dtype, device="gpu")
                targets.append(target)
                if source._array is not None:
                    updates.append((target._native, source._array.tobytes(order="C"), 0))
                else:
                    copies.append((source._native, target._native, source._byte_offset, 0, source.nbytes))
            stream = _command_stream(host)
            _seal_commands(stream)
            packet = _seal_commands(stream,
                source=dict(updates=updates, dispatches=[], updated=set(), mesh_attributes={}), copies=copies)
            _record_activity()
            _drain_commands(stream, block=True, until=packet)
            _remove_empty_stream(stream)
        else:
            raise ValueError("copy device must be 'cpu' or 'gpu'")
        return tuple(targets)
    except BaseException:
        for read in reads:
            read.cancel()
        if packet is not None and packet.completion is None:
            _cancel_work_commands(host, packet)
        for target in targets:
            if target is not None:
                target._close(flush=False)
        raise
    finally:
        updates.clear()
        copies.clear()
        sources = targets = reads = ()
        packet = host = None


class Readback:
    """An explicit CPU snapshot of one buffer range.

    ``done`` only polls the exact GPU submission. ``get_data`` first admits
    this request in FIFO order, then waits and returns its CPU snapshot.
    ``cancel`` abandons the result without waiting; submitted GPU work completes
    normally and its storage retires with the engine queue.

    The first GPU ``get_data(out)`` writes directly into ``out`` and retains it
    as the result. Later ``get_data()`` returns that same mutable CPU Buffer;
    editing or closing it affects subsequent access. CPU requests already own
    their immediate snapshot before ``get_data`` is called.
    """

    def __init__(self, dtype: _BufferDType, shape: tuple[int, ...], *, task=None,
                 immediate: Buffer | None = None, host=None, packet=None) -> None:
        if host is not None or task is not None:
            assert_runtime_owner_thread()
        self._dtype = dtype
        self._shape = shape
        self._task = task
        self._result = immediate
        self._host = host
        self._packet = packet
        self._cancelled = False
        self._source_write_submission = None
        if host is not None or task is not None:
            _readbacks.add(self)

    @property
    def done(self) -> bool:
        if self._host is not None or self._task is not None:
            assert_runtime_owner_thread()
        return self.cancelled or self._result is not None or bool(self._task.done)

    @property
    def cancelled(self) -> bool:
        return self._cancelled or (self._task is not None and bool(self._task.cancelled))

    @property
    def source_write_submission(self) -> tuple[int, int, int] | None:
        """Actual (device, queue, serial), retained after CPU materialization.

        None means no GPU copy has been accepted, or this is a CPU snapshot.
        Producer acceptance is distinct from completion of the GPU copy.
        """
        self._capture_source_write_submission()
        return self._source_write_submission

    @property
    def source_write_serial(self) -> int | None:
        """Queue-local diagnostic counter; use source_write_submission for identity."""
        value = self.source_write_submission
        return None if value is None else value[2]

    def _capture_source_write_submission(self) -> None:
        if self._task is not None:
            assert_runtime_owner_thread()
            if self._source_write_submission is None and int(self._task.submission_serial) != 0:
                self._source_write_submission = tuple(self._task.source_write_submission)

    def cancel(self) -> bool:
        """Abandon an unconsumed result, not the submitted GPU commands.

        Returns False if already cancelled or if a CPU result is available.
        No polling, waiting or device-to-host mapping is performed.
        """
        if self._cancelled or self._result is not None:
            return False
        if self._host is not None or self._task is not None:
            assert_runtime_owner_thread()
        if self._task is not None:
            self._capture_source_write_submission()
            self._task.cancel()
        if self._packet is not None and self._packet.native is not None and not self._packet.native.has_work:
            # Empty read-only packets have no producer to preserve. Remove
            # them without recording a GPU no-op or admitting unrelated work.
            self._packet.native.cancel()
            stream = _command_streams()[int(self._host.identity)]
            stream["pending"].remove(self._packet)
            self._packet.native = None
            _remove_empty_stream(stream)
        self._cancelled = True
        self._task = None
        self._host = None
        self._packet = None
        _readbacks.discard(self)
        return True

    @_automatic_cost
    def get_data(self, out: Buffer | None = None) -> Buffer:
        if self._host is not None or self._task is not None:
            assert_runtime_owner_thread()
        if self.cancelled:
            raise RuntimeError("Readback result was cancelled")
        if self._result is not None:
            self._result._require_open()
            if out is None or out is self._result:
                return self._result
            out = _readback_destination(self._dtype, self._shape, out)
            np.copyto(out._array.reshape(self._result._array.shape), self._result._array, casting="no")
            return out
        result = _readback_destination(self._dtype, self._shape, out)
        try:
            self._admit()
            self._task.copy_into(result._array)
        except BaseException:
            if out is None:
                result.close()
            raise
        self._result = result
        self._task = None
        self._host = None
        self._packet = None
        _readbacks.discard(self)
        return result

    def _admit(self) -> None:
        """Admit only through this snapshot's FIFO position, then keep identity."""
        if self._packet is not None and self._packet.native is not None:
            stream = _command_streams()[int(self._host.identity)]
            _drain_commands(stream, block=True, until=self._packet)
            _remove_empty_stream(stream)
        self._capture_source_write_submission()

    @_automatic_cost
    def _take_bytes(self) -> bytes:
        if self._host is not None or self._task is not None:
            assert_runtime_owner_thread()
        if self.cancelled:
            raise RuntimeError("Readback result was cancelled")
        self._admit()
        return self._task.get_bytes()
