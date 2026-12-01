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

from ._work_request_base import (CpuRequest, CpuWorkBudget, _BufferOutputLease, _FifoReceipt, _RequestStorage, _advance_gpu_preparation, _advance_transfer, _buffer_output_ids, _confirm_work_ranges, _input_transfer_key, _is_transfer_host_key, _metrics, _observed_numerical_host_key, _prepare_cpu_work_ranges, _prepare_gpu_work_ranges, _prepare_transfer, _seal_gpu_costs, _slice_work)

@dataclass(eq=False, kw_only=True)
class TransferRequest(CpuRequest):
    cursor: object
    destination: str | None = None
    chunk_bytes: int = 0

    def _prepared_transfer(self):
        return self.cursor

    def _bind_inputs(self, values, owner):
        from infernux.compute import _TransferCursor
        self.cursor = _TransferCursor(values['source'], self.destination, self.chunk_bytes)
        self.host = self.cursor.host

    def _service_demand(self, owner, opportunity, *, capacity_bytes=None):
        return remaining_transfer_service(self, owner, opportunity)

    def _service_host_key(self):
        step = self.cursor.next_step(prepared=self.packet is not None)
        return self.cursor.host_cost_key(step,
            finalizing=step.domain == "host" and step.end == self.cursor.nbytes)

    def _observed_host_key(self, key, progress):
        # A final copy that consumed all host credit did not publish. Keep its
        # real cost, but never use it as a sample for the combined operation.
        kind = key[-4]
        if self.status != "published":
            if kind in ("copy_host", "materialize") and self.metrics["completed_elements"] == progress[0]:
                return None
            if kind == "complete":
                return None
        return (*key[:-1], key[-1] and self.status == "published")

    def _domain(self):
        return self.cursor.execution_domain

    def _resources(self):
        c = self.cursor
        if c is None:
            return _RequestStorage((), {}, self.reserved_bytes)
        peak = c.prepare_bytes if self.packet is None and not c.readback_ready and not self._complete() else 0
        return _RequestStorage((c.source, c.target), _storage_blocks((c.snapshot, c.target)), self.reserved_bytes,
                               prepare_bytes=peak, native_blocks=c.native_blocks)

    def _is_current(self, owner):
        return self.cursor is None or self.cursor.is_current()

    def _complete(self):
        return self.cursor.completed_bytes == self.cursor.nbytes

    def _work(self, owner, opportunity):
        c = self.cursor
        work = _advance_transfer(c, owner, self)
        self.metrics["completed_elements"] = c.completed_bytes // c.dtype.itemsize
        return work

    def _prepare_gpu(self, owner, work):
        return _prepare_transfer(self, owner, self.cursor, work)

    def _consume_gpu(self):
        self.metrics["device_completed_bytes"] = self.cursor.pending_end
        self.cursor.consume_execution()
        self.metrics["completed_elements"] = self.cursor.completed_bytes // self.cursor.dtype.itemsize

    def _publish(self, owner, opportunity):
        self.cursor.target._publish_storage()
        self.result, self.cursor.target = self.cursor.target, None
        self.status = "published"
        self.metrics["terminal_opportunity"] = opportunity

    def _release_private(self):
        if self.cursor is not None:
            self.cursor.close()
        self.cursor = None


@dataclass(eq=False, kw_only=True)
class _BufferCaptureRequest(CpuRequest):
    """Copy live scene data on the owner thread and publish ordinary buffer values."""
    layouts: tuple
    sample: object
    rows: int
    service_key: tuple
    leases: tuple = ()
    buffers: list = field(default_factory=list)
    stamp: object = None

    def output_buffers(self):
        identity = next(_buffer_output_ids)
        producer = self if self.status == "pending" else None
        leases = tuple(_BufferOutputLease(("scene-buffer", identity, index), self._owner, shape, dtype,
                                          "cpu", producer, failure=self.reason)
                       for index, (shape, dtype) in enumerate(self.layouts))
        self.leases = tuple(weakref.ref(lease) for lease in leases)
        return tuple(Buffer._from_source(BufferSource(lease)) for lease in leases)

    def _resources(self):
        return _RequestStorage((), {}, self.reserved_bytes)

    def _service_host_key(self):
        return self.service_key

    def _observed_host_key(self, key, progress):
        return key if self.status == "published" else None

    def _complete(self):
        return self.sample is None

    def _is_current(self, owner):
        return any(reference() is not None for reference in self.leases)

    def _work(self, owner, opportunity):
        if self._complete() or self.rows * owner.budget.snapshot_ns_per_row > owner._remaining_credit(background=True):
            return None, False
        started = perf_counter_ns()
        for shape, dtype in self.layouts:
            self.buffers.append(Buffer._empty(shape=shape, dtype=dtype, device="cpu"))
        self.stamp = self.sample(tuple(buffer._array for buffer in self.buffers))
        self.sample = None
        self.metrics["snapshot_ns"] = perf_counter_ns() - started
        self.metrics["snapshot_bytes"] = self.reserved_bytes
        self.metrics["source_sample_opportunity"] = opportunity
        return None, True

    def _publish(self, owner, opportunity):
        for reference, buffer in zip(self.leases, self.buffers):
            if (lease := reference()) is None:
                buffer._close(flush=False)
                continue
            buffer._array.flags.writeable = False
            buffer._readonly = True
            lease.storage, lease.stamp, lease.producer = buffer, self.stamp, None
        self.buffers.clear()
        self.status = "published"
        self.metrics["terminal_opportunity"] = opportunity

    def _release_private(self):
        for reference in self.leases:
            if (lease := reference()) is not None and lease.producer is self:
                lease.failure, lease.producer = self.reason, None
        for buffer in self.buffers:
            buffer._close(flush=False)
        self.buffers.clear()
        self.sample = None
        self.leases = ()
