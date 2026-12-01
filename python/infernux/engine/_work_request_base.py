from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
from functools import wraps
from itertools import count
import math
from math import isfinite
from time import perf_counter_ns
from typing import Any, Callable
import weakref

import numpy as np

from infernux import compute
from infernux.compute import (
    Buffer,
    _BufferCapacityPending,
    _command_streams,
    _pending_kernel_retirements,
    _storage_blocks,
)
from infernux.compute_source import BufferSource
from infernux.lib import _Infernux, _Infernux as _native
from .service_windows import (CpuSegment, ExecutionCosts, GpuSegment, IoSpanSample, ServiceCalendar, ServiceCycle, ServiceDemand, ServiceGroup, ServiceSlot, ServiceSpan, _GPU_CALIBRATION_ROWS, _dispatch_limit_message, _dispatch_rows, _gpu_dispatch_prefix, _gpu_dispatch_span, _gpu_preparation_service, _gpu_preparation_window, _inner_pieces, _remaining_work_service, _service_availability, _service_units, _upper_curve, _uses, choose_transfer_range, combine_services, cursor_transfer_service, execution_key, gpu_prepare_key, gpu_service, gpu_submit_key, host_service, model_spans, operation_spans, remaining_model_service, remaining_transfer_service, remaining_work_service, transfer_key, transfer_service, value_transfer_service)
from .io_service import (IoObservation, _SpanProgress, io_host_key, recipe_service, span_extent, span_key)
from infernux.execution import (Clock, ClockStamp, ExecutionScope, PresentationStamp, ResultApplication, ResultConsumer, _ComponentExecutionGuard, _active_phase, _active_result_boundary, _active_step, _component_world_id_fn, _current_owner, _decode_world_var, _ensure_fast_execution_bindings, _infernux_mod, _reload_current_var, _scene_manager_cls, capture_execution_scope, capture_step_permission, close_component_execution, component_execution, component_scope, execution_phase, lifecycle_step_execution, simulation_state, step_execution, step_permission_current)

_buffer_output_ids = count(1)


@dataclass(frozen=True)
class CpuWorkBudget:
    """Host credit, capacity, and separate soft execution targets.

    CPU/GPU/IO targets use measured execution, separate from host credit.
    A default best-effort Store read can stream into its admitted CPU storage
    between host frames. io_frame_ns opts into a soft per-host IO execution
    target for that work. io_slice_ns sets a fixed quantum and disables borrowing.
    One accepted native entry/dispatch/IO action cannot be interrupted here.
    Planning spends the same host credit. Unprofiled work does not receive a
    completion reservation; a wider release window is not a resource limit.
    """
    owner_ns: int = 1_000_000
    foreground_reserve_ns: int = 0
    capacity_bytes: int = 16 * 1024 * 1024
    max_requests: int = 8
    snapshot_rows: int = 4096
    snapshot_ns_per_row: int = 500
    range_elements: int = 64 * 1024
    range_terms: int = 1024
    snapshot_bytes: int = 1024 * 1024
    transfer_bytes: int = 1024 * 1024
    cpu_slice_ns: int = 250_000
    gpu_slice_ns: int = 250_000
    io_slice_ns: int | None = None
    cpu_frame_ns: int = 1_000_000
    gpu_frame_ns: int = 1_000_000
    io_frame_ns: int | None = None
    transfer_frame_bytes: int = _native._FrameWorkOwner.default_transfer_frame_bytes
    segment_operations: int = 8

    def __post_init__(self):
        if any(type(value) is not int or value <= 0 for name, value in self.__dict__.items()
               if name != "foreground_reserve_ns" and (name not in ("io_slice_ns", "io_frame_ns") or value is not None)):
            raise ValueError("CPU work limits must be positive integers")
        if type(self.foreground_reserve_ns) is not int or not 0 <= self.foreground_reserve_ns < self.owner_ns:
            raise ValueError("foreground reserve must be an integer in [0, owner_ns)")

    @property
    def _io_frame_allowance_ns(self):
        return self.io_frame_ns or 1_000_000

    @property
    def _io_quantum_ns(self):
        return min(self.io_slice_ns or 250_000, self._io_frame_allowance_ns)


def _metrics():
    return {name: 0 for name in (
        "owner_ns", "owner_overrun_ns", "snapshot_ns", "snapshot_bytes",
        "pack_traffic_bytes", "payload_peak_bytes",
        "completed_elements", "worker_end_to_end_ns", "worker_execution_ns",
        "accepted_submissions")}


@dataclass(slots=True)
class _RequestStorage:
    retained: object
    private_blocks: dict
    reservation_bytes: int
    cold: object = None
    prepare_bytes: int = 0
    native_blocks: object = ()


@dataclass(frozen=True, slots=True)
class _FifoReceipt:
    completion: object
    key: tuple
    submitted_frame: int
    gpu_grant: int
    transfer_grant: int
    transfer_bytes: int
    storage_blocks: tuple


@dataclass(eq=False, kw_only=True)
class CpuRequest:
    """Managed work with owner-thread release and retirement observations.

    ``released_ns`` and ``metrics['retired_ns']`` use the process monotonic
    clock. ``metrics['retired_host_frame']`` identifies the active host frame,
    or is None when retirement runs outside the host loop.
    """

    release_opportunity: int
    deadline: int | None
    reserved_bytes: int
    _owner: object
    deadline_ns: int | None = None
    released_ns: int | None = None
    execution_scope: object = None
    paused_at: int | None = None
    _forecast_deferred: bool = False
    stepping: bool = False
    step_permission: tuple | None = None
    required_consumers: int = 0
    submission_stamp: object = None
    status: str = "pending"
    reason: str = ""
    result: object = None
    task: object = None
    task_end: int = 0
    submitted_ns: int | None = None
    packet: object = None
    gpu_preparation: object = None
    gpu_argument_bytes: int = 0
    host: object = None
    range_count: int = 0
    execution_costs: tuple = ()
    ranges: tuple = ()
    execution_prediction: float = 0
    gpu_calibration_floor_ns: float = 0
    transfer_bytes: int = 0
    transfer_indivisible: bool = False
    execution_grant: int = 0
    transfer_grant: int = 0
    indivisible: bool = False
    preparation_key: tuple | None = None
    preparation_units: int | None = None
    preparation_ns: int = 0
    residency_deferred: bool = False
    metrics: dict = field(default_factory=_metrics)
    input_bindings: object = None
    _retired: bool = field(default=False, init=False)
    _forecast_key: tuple = field(default=(), init=False, repr=False)
    _forecast_work: object = field(default=None, init=False, repr=False)
    service_terms: int = 0

    @property
    def done(self):
        """All accepted work has retired, including a cancelled request's IO."""
        return self._retired

    def cancel(self):
        owner = self._owner()
        if owner is not None:
            owner._check_owner()
            started = perf_counter_ns()
            owner._frame.begin_scope()
            try:
                owner._frame.wake(owner._source)
                return owner._cancel(self, "cancelled", "withdrawn by caller")
            finally:
                owner._charge_host_interval(started, self)
        return False

    def _model_access(self, root):
        return None

    def _blocked(self, owner):
        return False

    def _input_blocked(self, owner):
        return (self.input_bindings is not None and not self.input_bindings.ready) or self._blocked(owner)

    def _release_input_bindings(self):
        if self.input_bindings is not None:
            self.input_bindings.close()
            self.input_bindings = None

    def _execution_domain(self):
        return 'cpu' if self.input_bindings is not None else self._domain()

    def _demand(self, owner, opportunity, capacity_bytes):
        if self.residency_deferred:
            return ServiceDemand(reason="waiting for Vulkan buffer capacity")
        if self.input_bindings is not None:
            reason = ('input binding needs host preparation' if self.input_bindings.ready else
                      'input producer has not published its value')
            return ServiceDemand(reason=reason, prerequisites=self._dependencies(owner))
        return self._service_demand(owner, opportunity, capacity_bytes=capacity_bytes)

    def _dependencies(self, owner):
        return () if self.input_bindings is None else self.input_bindings.producers

    def _poll_external(self, owner, opportunity):
        pass

    def _io_tasks(self):
        return ()

    def _io_ready(self, owner):
        return False

    def _parallel_io_ready(self, owner):
        return False

    def _cancel_external(self):
        return True

    def _retire_external(self):
        return True

    def _wait_external(self, owner):
        pass

    def _on_failure(self, owner, reason):
        pass

    def _domain(self):
        return "cpu"

    def _gpu_preparation_bytes(self):
        if self.gpu_preparation is not None:
            return self.gpu_preparation.reservation_bytes
        return self._owner().budget.segment_operations * self.gpu_argument_bytes

    def _prepared_transfer(self):
        return None

    def _discard_preparation(self, owner):
        if self.packet is not None and self.packet.completion is not None:
            return
        if self.task is not None and (self.task._native is None or self.task._native.submitted):
            return
        if self.gpu_preparation is None and self.packet is None and self.task is None:
            return
        if self.task is not None:
            self.task.cancel()
            self.task._poll()
            self.task = None
        if self.gpu_preparation is not None:
            self.gpu_preparation.close()
            self.gpu_preparation = None
        if self.packet is not None:
            from infernux.compute import _cancel_work_commands
            owner._gpu_busy_packets.pop(self.packet, None)
            _cancel_work_commands(self.host, self.packet)
            self.packet = None
            cursor = self._prepared_transfer()
            if cursor is not None:
                cursor.discard_prepared()
        # Re-select only unexecuted work. Confirmed rows, carry, transfer
        # storage and accepted tickets keep their original positions.
        self.ranges = self.execution_costs = ()
        self.execution_prediction = self.gpu_calibration_floor_ns = self.transfer_bytes = 0
        self.indivisible = self.transfer_indivisible = False
        self.preparation_key = self.preparation_units = None
        self.preparation_ns = 0
        self.metrics['preparation_replans'] = self.metrics.get('preparation_replans', 0) + 1

    def _service_demand(self, owner, opportunity, *, capacity_bytes=None):
        return ServiceDemand(reason="request stages do not yet have a complete service profile")

    def _service_host_key(self):
        return None

    def _observed_host_key(self, key, progress):
        return key

    def _service_host_units(self, key):
        return None

def _advance_transfer(cursor, owner, request):
    """The same bounded transfer step for a standalone value or a model edge."""
    if not owner._available(background=True) or cursor.done:
        return None, False
    metrics = request.metrics
    progressed = cursor.target is None
    cursor.ensure_target()
    if not owner._available(background=True):
        return None, progressed
    step = cursor.next_step()
    begin, end = step.begin, step.end
    if step.kind == "materialize":
        before = cursor.completed_bytes
        cursor.materialize()
        metrics["materialized_bytes"] = metrics.get("materialized_bytes", 0) + cursor.completed_bytes - before
    elif step.kind == "copy_host":
        cursor.copy_host_range(begin, end)
        metrics["pack_traffic_bytes"] += 2 * (end - begin)
    else:
        return (begin, end), progressed
    return None, True


def _is_transfer_host_key(key):
    return key is not None and key[-9:-8] == ("transfer-host",)


def _slice_work(cursor, term_limit):
    # slice may initialize persistent carry storage or select its first inner
    # range. Rebinding the same ready operation alone is not advancement.
    before = bool(cursor.carry), cursor.inner_end
    operation = cursor.slice(term_limit, managed=True)
    return operation, before != (bool(cursor.carry), cursor.inner_end)


def _seal_gpu_costs(request, costs, samples):
    request.execution_costs = tuple(costs)
    request.execution_prediction = sum(value or 0 for _, _, value in costs) * samples.packet_scale(costs)
    key, rows, first_prediction = costs[0]
    # A wider calibration can be unpriced even after a smaller range has a
    # receipt. Keep that measured floor with the sealed packet.
    request.gpu_calibration_floor_ns = samples.calibration_floor(key, rows) if first_prediction is None else 0


def _prepare_transfer(request, owner, cursor, work):
    key = transfer_key(*cursor.cost_identity)
    unit = cursor.dtype.itemsize
    rows, prediction = choose_transfer_range(owner, cursor.cost_identity, unit, work[1]-work[0],
        byte_allowance=owner._frame.resource_remaining(owner._resource('transfer')),
        gpu_allowance=owner._frame.resource_remaining(owner._resource('gpu')))
    if not rows:
        request.metrics['transfer_budget_deferrals'] = request.metrics.get('transfer_budget_deferrals', 0)+1
        return False
    request.packet = cursor.prepare(work[0], work[0]+rows)
    _seal_gpu_costs(request, ((key, rows, prediction),), owner._costs)
    request.transfer_bytes = rows
    request.indivisible = rows == unit
    request.transfer_indivisible = rows == unit
    return True


def _observed_numerical_host_key(request, key, progress):
    if request.status == "published":
        return key
    # GPU preparation/submission have their own sampler. This is the combined
    # CPU entry: a retained binding alone is not its complete host sample.
    if progress[3] or request.metrics["accepted_submissions"] == progress[2]:
        return None
    return key


def _prepare_cpu_work_ranges(request, cursor, owner):
    from infernux.cpu_execution import _prepare_cpu_ranges
    segment = CpuSegment(owner, host_allowance=owner._remaining_credit(background=True),
                         execution_allowance=owner._frame.resource_remaining(owner._resource('cpu')))

    def select(operation, begin, count):
        end = segment.select(execution_key(operation.program, operation.params), begin, count)
        return () if end is None else (end,)

    request.ranges = cursor.preview(cursor.slice(owner.budget.range_terms),
        lambda operation: len(operation.params[operation.program.domain_parameter]),
        select, segment.limit, owner.budget.range_terms)
    request.indivisible = all(work.operation.reverse or work.end - work.begin == 1 for work in request.ranges)
    request.execution_costs = tuple(segment.costs)
    request.execution_prediction = sum(prediction or 0 for _, _, prediction in segment.costs)
    started = perf_counter_ns()
    request.task = _prepare_cpu_ranges((value.operation.program, value.operation.params, value.begin, value.end)
                                       for value in request.ranges)
    elapsed = perf_counter_ns() - started
    owner._costs.observe_host(('cpu', 'prepare-operation'), elapsed / len(request.ranges))
    request.metrics['cpu_prepare_ns'] = request.metrics.get('cpu_prepare_ns', 0) + elapsed
    request.metrics['prepared_operations'] = request.metrics.get('prepared_operations', 0) + len(request.ranges)
    request.metrics['max_segment_operations'] = max(request.metrics.get('max_segment_operations', 0), len(request.ranges))
    return True


def _confirm_work_ranges(request, cursor):
    request.metrics["completed_elements"] += sum(work.end - work.begin for work in request.ranges)
    whole = sum(work.operation.reverse for work in request.ranges)
    if whole:
        request.metrics["whole_vjp_completions"] = request.metrics.get("whole_vjp_completions", 0) + whole
    cursor.confirm(request.ranges)
    request.ranges = ()


def _prepare_gpu_work_ranges(request, cursor, entries, owner):
    from infernux.compute import _WorkPreparation
    from infernux._work import gpu_arguments

    if request.gpu_preparation is not None:
        return _advance_gpu_preparation(request, owner)
    pending_profiles = set()
    for pending in owner.requests:
        packet = pending.packet
        if packet is None or len(pending.execution_costs) != 1:
            continue
        if packet.completion is None and (pending.status != 'pending' or pending.paused_at is not None):
            continue
        key, rows, _ = pending.execution_costs[0]
        if owner._costs.needs_probe(key, rows):
            pending_profiles.add(key)
    segment = GpuSegment(owner,
                         execution_allowance=owner._frame.resource_remaining(owner._resource('gpu')),
                         transfer_allowance=owner._frame.resource_remaining(owner._resource('transfer')),
                         pending_profiles=pending_profiles)

    def select(operation, begin, count):
        entry = entries[operation.program, operation.reverse]
        is_native = entry.artifact.native_dispatch
        return segment.select_rows(execution_key(entry, operation.params), begin, count,
                                   argument_bytes=int(entry.artifact.argument_layout['size']),
                                   max_dispatch_rows=None if is_native else entry.max_dispatch_rows,
                                   dispatch_grain=1 if is_native else entry.dispatch_grain,
                                   whole=operation.reverse or is_native)

    def domain(operation):
        entry = entries[operation.program, operation.reverse]
        if entry.artifact.native_dispatch:
            return 1
        return operation.params[entry.artifact.domain_parameter].element_count

    request.ranges = cursor.preview(cursor.slice(owner.budget.range_terms, managed=True), domain, select,
                                    segment.limit, owner.budget.range_terms)
    request.indivisible = segment.indivisible
    launches = []
    for value in request.ranges:
        operation = value.operation
        arguments, gradients = gpu_arguments(operation.params, reverse=operation.reverse)
        entry = entries[operation.program, operation.reverse]
        whole_dispatch = operation.reverse or entry.artifact.native_dispatch
        launches.append((entry, arguments, None if whole_dispatch else (value.begin, value.end), gradients))
    _seal_gpu_costs(request, segment.costs, owner._costs)
    request.transfer_bytes = sum(int(entry.artifact.argument_layout['size']) for entry, _, _, _ in launches)
    request.transfer_indivisible = len(launches) == 1
    request.gpu_preparation = _WorkPreparation(launches)
    request.metrics["max_segment_operations"] = max(request.metrics.get("max_segment_operations", 0), len(launches))
    return _advance_gpu_preparation(request, owner)


def _advance_gpu_preparation(request, owner):
    preparation = request.gpu_preparation
    operations = preparation.advance(owner._remaining_credit(background=True), owner._gpu_prepare_unit_ns,
        owner._costs.predict(('host-service', 'gpu', 'seal'), len(preparation.launches)) or 0)
    if operations:
        owner._costs.observe_host(("gpu", "prepare-operation"), preparation.binding_ns / operations)
        request.metrics["prepared_operations"] = request.metrics.get("prepared_operations", 0) + operations
    if preparation.seal_ns is not None:
        owner._costs.observe(('host-service', 'gpu', 'seal'), len(preparation.launches), preparation.seal_ns)
    if preparation.packet is None:
        return bool(operations)
    request.packet = preparation.packet
    request.transfer_bytes = request.packet.transfer_bytes
    request.transfer_indivisible = len(preparation.launches) == 1
    request.metrics["prepared_argument_bytes"] = request.metrics.get("prepared_argument_bytes", 0) + request.packet.payload_bytes
    preparation.close()
    request.gpu_preparation = None
    return True


def _input_transfer_key(value):
    if isinstance(value, BufferSource):
        return value._pin().transfer_key
    storage = value if isinstance(value, Buffer) else value._data
    if storage.device == 'cpu':
        return 'cpu', storage._array.ctypes.data, storage.nbytes, storage.dtype
    description = storage.description
    return ('gpu', int(storage._host.identity), description.resource_index,
            description.resource_generation, storage._byte_offset, storage.nbytes, storage.dtype)


@dataclass(eq=False, slots=True, weakref_slot=True)
class _BufferOutputLease:
    identity: tuple
    request_owner: weakref.ReferenceType
    shape: tuple
    dtype: str
    device: str
    producer: CpuRequest | None
    storage: Buffer | None = None
    failure: str = ''
    stamp: object = None

    @property
    def done(self):
        return self.producer is None or self.producer.status != 'pending'

    @property
    def ready(self):
        return self.storage is not None and not self.storage.closed

    @property
    def error(self):
        if self.producer is not None:
            return self.producer.reason
        return '' if self.ready else self.failure or 'published buffer has retired'

    @property
    def transfer_key(self):
        return _input_transfer_key(self.storage) if self.ready else self.identity

    @property
    def storage_claims(self):
        # Before publication the producer's live work and reservation already
        # cover the output. Afterwards charge its shared physical allocation.
        return _storage_blocks((self.storage,)) if self.ready else {}

    def acquire(self):
        return self.storage.view(readonly=True, shape=self.shape or (1,))
