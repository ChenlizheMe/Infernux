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
from ._transfer_continuation import (TransferRequest, _BufferCaptureRequest)
from ._nn_continuation import (NnRequest, _model_result_tensor, _plan_storage)

class _WorkOwnerPlanningMixin:
    def _capacity(self, extra=None):
        values = []
        native_blocks, gpu_payload = {}, 0
        if self.current_nn is not None:
            from infernux.nn._plan import _result_values
            outputs = _result_values(self.current_nn)
            values.extend(output._data for output in outputs)
            for plan in {output._value_plan for output in outputs if output._value_plan is not None}:
                values.extend(_plan_storage(plan))
                native_blocks.update(plan.native_blocks)
        outstanding = list(self.requests)
        if extra is not None:
            outstanding.append(extra)
        future = 0
        credited_cold = set()
        for request in outstanding:
            facts = request._resources()
            if request.input_bindings is not None:
                future += request.input_bindings.extra_bytes
                for lease in request.input_bindings.leases:
                    native_blocks.update(lease.storage_claims)
            values.extend(facts.retained)
            native_blocks.update(facts.native_blocks)
            private = dict(facts.private_blocks)
            if facts.cold is not None:
                identity, buffers = facts.cold
                if identity not in credited_cold:
                    private.update(_storage_blocks(buffers))
                    credited_cold.add(identity)
            if request.task is not None and request.task._owners is not None:
                values.extend(request.task.storage)
                private.update(_storage_blocks(request.task.scalar_storage))
            future += max(0, facts.reservation_bytes - sum(private.values()))
            future += facts.prepare_bytes
            if request.packet is not None:
                native_blocks.update(request.packet.storage_blocks)
                gpu_payload += request.packet.payload_bytes
                if request.packet.native is not None:
                    future += int(request.packet.native.pending_staging_bytes)
        engine = self._engine()
        upload_bytes = 0
        if engine is not None:
            host = getattr(engine, "_infernux_compute_host", None)
            if host is not None:
                upload_bytes = int(host.retained_upload_bytes)
                from infernux.compute import _command_streams, _native_storage_blocks, _readbacks
                host_identity = int(host.identity)
                stream = _command_streams().get(host_identity)
                if stream is not None:
                    for packet in stream['pending']:
                        if packet.native is not None:
                            native_blocks.update(_native_storage_blocks(host_identity, packet.native))
                            gpu_payload += packet.payload_bytes
                # A completed but unread result still owns its staging buffer.
                for readback in _readbacks:
                    if readback._host is host and readback._task.submission_serial:
                        native_blocks.update(_native_storage_blocks(host_identity, readback._task))
            for receipt in self._fifo_receipts:
                native_blocks.update(receipt.storage_blocks)
            for task in engine._cpu_range_tasks:
                if task._owners is not None:
                    values.extend(task.storage)
                    native_blocks.update(task.native_blocks)
        blocks = _storage_blocks(values)
        blocks.update(native_blocks)
        return sum(blocks.values()) + future + gpu_payload + upload_bytes

    def _plan_services(self, extra=None, *, capacity_bytes=None):
        """Reserve a conditional numerical calendar beside the original queue.

        Unknown work keeps its release window, but receives no completion
        promise. Accepted unknown work blocks forecasts using its own lane.
        Ready peers retain a turn between finite reservation batches.
        """
        if extra is not None and self._frame.active and self._remaining_credit(background=True) <= 0:
            extra._forecast_deferred = True
            extra.metrics.update(service_plan_status="deferred",
                service_plan_reason="host planning allowance is spent for this opportunity")
            return
        started = perf_counter_ns()
        self._plan_dirty = False
        engine = self._engine()
        host = getattr(engine, '_infernux_compute_host', None)
        now = max(int(engine._service_opportunity), self._last_opportunity)
        active = self._frame.active
        if not active:
            now += 1
        requests = (*self.requests, extra) if extra is not None else tuple(self.requests)
        demands = {request: request._demand(self, now, capacity_bytes) if request.input_bindings is not None or request.residency_deferred
                   or request.deadline is not None and request.paused_at is None and not request.stepping else
                   _service_availability(request, self, now)
                   for request in requests if request.status == "pending"}
        if extra is not None and demands[extra].failure not in ("", "host_target"):
            raise ValueError(demands[extra].reason)
        # Only a host-frame deadline can reserve future opportunities. Ordinary
        # transfers still report their input/IO state and use the live admission grants.
        if all(request.deadline is None for request in demands):
            self._service_calendar = None
            self._io_peer_turn = None
            for request, demand in demands.items():
                status = "paused" if request.paused_at is not None else "stepping" if request.stepping else "best_effort"
                self._record_service_plan(request, demand, now, status, demand.reason)
            return
        known = {request: demand for request, demand in demands.items()
                 if request.deadline is not None and request.paused_at is None and not request.stepping and not demand.reason}
        gpu_state = (self._gpu_pressure_state(host.queue_pressure) if extra is not None and host is not None
                     else self._gpu_service_state)
        _, native_pending, foreground_occupied = gpu_state
        peers = self._frame.peer_work(self._source)
        completion = self._background_completion
        owned_gpu = completion is not None and not completion.done
        profiled_gpu = owned_gpu and any(request.packet is not None and request.packet.completion is completion
            and not demand.reason for request, demand in demands.items())
        unknown_gpu = (owned_gpu and not profiled_gpu) or native_pending > int(profiled_gpu) or peers.gpu_busy
        managed_tasks = {request.task for request in requests if request.task is not None}
        unknown_worker = (bool(engine._cpu_range_tasks - managed_tasks) or peers.worker_busy
                          or any(self._accepted_worker_service(request) and
                                 (request not in demands or demands[request].reason) for request in requests))
        worker_plans = {request for request, demand in known.items()
                        if any(_uses(demand.groups, domain) for domain in ("cpu", "io"))
                        or any(domain in ("cpu", "io") for domain, _ in demand.occupied)}
        unavailable = {}
        for request, demand in known.items():
            # Keep already accepted receipts in the resource ledger. A queued
            # request with no legal submission left cannot reserve new work.
            if request is not extra and (request.deadline < now
                    or (demand.ready_at is not None and demand.ready_at > request.deadline)
                    or (request.deadline == now and any(_uses(demand.groups, domain) for domain in ("cpu", "gpu", "io")))):
                unavailable[request] = "remaining service has no forecast inside its completion window"
            elif foreground_occupied and _uses(demand.groups, "gpu"):
                unavailable[request] = "foreground GPU work has no observed retirement window"
            elif unknown_gpu and (_uses(demand.groups, "gpu") or any(domain == "gpu" for domain, _ in demand.occupied)):
                unavailable[request] = "accepted GPU work has no known availability time"
            elif unknown_worker and request in worker_plans:
                unavailable[request] = "accepted worker or IO work has no known availability time"
        for request, reason in unavailable.items():
            demand = known.pop(request)
            if self._service_calendar is not None and request in self._service_calendar.demands:
                self._service_calendar.discard(request)
            self._record_service_plan(request, demand, now, "unavailable", reason)
        # A host profile is a conditional upper estimate, not a minimum legal
        # execution time. Preserve the same unreserved calibration opportunity
        # already offered when this profile grows after a request is admitted.
        protected = () if self._service_calendar is None else self._service_calendar.demands
        peers_observed = active and (self._frame.early_advanced or self._frame.late)
        if self._io_peer_turn != peers.io_service_serial or (peers_observed and not peers.io_ready):
            self._io_peer_turn = None
        if peers.io_ready and protected:
            self._io_peer_turn = peers.io_service_serial
        best_effort_ready = any(request.deadline is None and request.paused_at is None and not request._input_blocked(self)
                                and not self._accepted_service(request) for request in demands)
        calibration_ready = any(request.deadline is not None and request.paused_at is None and demand.reason and not request._input_blocked(self)
                                and not self._accepted_service(request)
                                for request, demand in demands.items())
        calibration_ready |= self._best_effort_due and best_effort_ready
        calibration_ready |= bool(protected) and any(request._forecast_deferred and request not in protected
                                                     for request in known)
        # Queued ordinary commands still compete between hosts, when no new
        # GPU grant can be taken. They must not lose their turn to new batches.
        calibration_ready |= self._queued_commands(host) is not None
        calibration_ready |= peers.other_ready
        # An independent GPU batch may start beside ready IO. Once protected,
        # it cannot admit new reservations until a peer takes a real IO turn.
        io_deferred = {request for request in known if self._io_peer_turn is not None
                       or (peers.io_ready and request in worker_plans)}
        deferred = {request for request in known if request not in protected
                    and (calibration_ready or request in io_deferred)}
        for request in deferred:
            known.pop(request)
        required = any(request in demands and request.paused_at is None for request in self._required_requests())
        required |= any(request.deadline_ns is not None and request.paused_at is None for request in demands)
        candidate_calendar = None
        if required:
            # Required consumers change service order. Withdraw the conditional
            # background forecast instead of pretending unprofiled work reserved it.
            self._service_calendar = None
            calendar = None
            reason = "required results or millisecond targets take precedence over background forecasts"
        else:
            credit = max(0, self._remaining_credit(background=True)) if active else self._max_background_credit()
            planning = credit // 2
            service_limits = dict(
                earliest={'gpu': now + 1} if active and self._frame.gpu_foreground_blocked else None,
                owner_ns=self._max_background_credit() - (self._costs.host(("owner", "service_planning")) or 0),
                owner_now_ns=credit,
                resource_limits={"cpu": self.budget.cpu_frame_ns, "gpu": self.budget.gpu_frame_ns,
                                 "io": self.budget._io_frame_allowance_ns, "transfer": self.budget.transfer_frame_bytes},
                resource_remaining=({name: self._frame.resource_remaining(self._resource(name))
                                     for name in ('cpu','gpu','io','transfer')} if active else None),
                resource_admitted=({name: self._frame.resource_state(self._resource(name))['admitted']
                                    for name in ('cpu','gpu','io','transfer')} if active else None))
            planning_started = perf_counter_ns()
            calendar = ServiceCalendar(known, {request: request.deadline for request in known}, now,
                budget_ns=max(1, planning), occupied=tuple(lane for request, demand in demands.items()
                    if request not in known for lane in demand.occupied), **service_limits)
            if (extra in known and calendar.failed_request is not None and calendar.failed_request is not extra
                    and extra not in calendar.scheduled_before_failure and not known[extra].prerequisites):
                # Check the candidate's own window with the same resource
                # facts. An earlier miss cannot reject it or hide its own miss.
                candidate_calendar = ServiceCalendar({extra: known[extra]}, {extra: extra.deadline}, now,
                    budget_ns=max(1, planning - (perf_counter_ns() - planning_started)),
                    occupied=tuple(lane for request, demand in demands.items()
                                   if request is not extra for lane in demand.occupied), **service_limits)
            self._costs.observe_host(("owner", "service_planning"), perf_counter_ns()-started)
            future_credit = self._max_background_credit() - self._costs.host(("owner", "service_planning"))
            calendar.validate_host_supply(now, max(0, self._remaining_credit(background=True)) if active else future_credit,
                future_credit)
            reason = calendar.reason
        # Preserve existing reservations until actual service invalidates them.
        # The candidate may still enter the normal queue without a forecast.
        if extra in known and reason and calendar is not None:
            admission = candidate_calendar if candidate_calendar is not None else calendar
            if admission.failure not in ("", "planning_budget", "host_supply", "host_target"):
                raise ValueError(admission.reason)
            extra._forecast_deferred = True
        if extra is not None and reason and self._reserved_service():
            # A candidate outside complete planning must not revoke an older
            # reservation. Current foreground observations were applied above.
            if extra not in unavailable:
                extra.metrics.update(service_plan_status="best_effort" if extra.deadline is None else "unprofiled",
                    service_plan_reason=demands[extra].reason or reason,
                    remaining_service_steps=None, estimated_completion_opportunity=None,
                    reserved_service_opportunities=0, scheduled_service_this_opportunity=False)
            return
        self._service_calendar = calendar if calendar is not None and not reason else None
        if self._reserved_service():
            if best_effort_ready:
                self._best_effort_due = True
            if peers.io_ready:
                self._io_peer_turn = peers.io_service_serial
        for request, demand in demands.items():
            if request in unavailable:
                continue
            deferred_reason = ""
            if request in deferred:
                if request._forecast_deferred:
                    deferred_reason = "waiting for earlier reservations before retrying the forecast"
                elif request in io_deferred:
                    deferred_reason = "ready file work is due a host turn before new reservations"
                else:
                    deferred_reason = "ready unprofiled work must receive calibration before new reservations"
            if self._service_calendar is not None and request in self._service_calendar.demands:
                request._forecast_deferred = False
            status = ("paused" if request.paused_at is not None else "stepping" if request.stepping else "best_effort" if request.deadline is None else
                      "unavailable" if demand.failure == "host_target" else "infeasible" if demand.failure
                      else "deferred" if request in deferred else "unprofiled"
                      if demand.reason or deferred_reason else "unavailable" if reason else "estimated")
            self._record_service_plan(request, demand, now, status, demand.reason or deferred_reason or reason)

    def _record_service_plan(self, request, demand, now, status, reason):
        calendar = self._service_calendar
        ready_at = None
        if calendar is not None and demand.prerequisites:
            completions = tuple(calendar.completions.get(before) for before in demand.prerequisites)
            if all(value is not None for value in completions):
                ready_at = max(completions)
        request.metrics.update(service_plan_status=status, service_plan_reason=reason,
            remaining_service_steps=None if request.deadline is None or demand.reason else demand.steps,
            minimum_service_atom_ns=demand.minimum_atom_ns or None,
            remaining_window_opportunities=None if request.deadline is None else max(0, request.deadline-now),
            required_service_per_opportunity=None if request.deadline is None or demand.reason else demand.steps / max(1, request.deadline-now+1),
            estimated_completion_opportunity=None if calendar is None else calendar.completions.get(request),
            estimated_prerequisite_available_opportunity=ready_at,
            reserved_service_opportunities=0 if calendar is None else sum(
                any(slot.request is request for slot in slots) for slots in calendar.slots.values()),
            scheduled_service_this_opportunity=calendar is not None and any(
                slot.request is request for slot in calendar.slots.get(now, ())))

    def _reserved_service(self):
        return self._service_calendar is not None and bool(self._service_calendar.demands)

    def _training_writer(self, root):
        return next((request for request in self.requests if request._model_access(root) == "train"), None)

    def _training_available(self, root):
        return not any(request._model_access(root) is not None for request in self.requests)

    def _required_requests(self, root=None):
        roots = (root,) if root is not None else (request for request in self.requests if request.required_consumers)
        result, seen = [], set()
        for request in roots:
            stack = [(request, False)]
            while stack:
                current, ready = stack.pop()
                if ready:
                    result.append(current)
                elif current not in seen:
                    seen.add(current)
                    stack.append((current, True))
                    stack.extend((dependency, False) for dependency in reversed(current._dependencies(self)))
        return tuple(result)

    def _pending_input_bindings(self, request):
        return (predecessor.input_bindings for predecessor in self._required_requests(request)
                if predecessor.status == 'pending' and predecessor.input_bindings is not None)

    def _pending_render_captures(self, request):
        engine = self._engine()
        for bindings in self._pending_input_bindings(request):
            yield from bindings.pending_render_captures(engine)

    def _waits_for_render_input(self, request):
        engine = self._engine()
        return any(bindings.waits_for_render(engine) for bindings in self._pending_input_bindings(request))

    def _gpu_pressure_state(self, pressure):
        blocked = self._frame.gpu_foreground_blocked
        return (blocked, pressure.get("compute_submissions", 0),
                bool(pressure.get("recording_frames") or blocked and pressure.get("older_pending_frames")))

    def _observe_gpu_pressure(self, host):
        pressure = {} if host is None else host.queue_pressure
        state = self._gpu_pressure_state(pressure)
        changed = self._gpu_service_state != state
        self._gpu_service_state = state
        for request in self.requests:
            request.metrics["gpu_queue_pressure"] = pressure
        return changed

    def _record_wait(self, request, kind, reason):
        if request.deadline is None and request.deadline_ns is None:
            return
        opportunity = self._last_opportunity
        waits = request.metrics.setdefault("observed_waits", {})
        sample = waits.get(kind)
        if sample is None:
            waits[kind] = {"opportunities": 1, "last_opportunity": opportunity, "reason": reason}
        elif sample["last_opportunity"] != opportunity:
            sample["opportunities"] += 1
            sample["last_opportunity"] = opportunity
            sample["reason"] = reason

    def _observe_request_waits(self, request, gpu_wait):
        # Count observed gates once per host and category. Several independent
        # stages can wait in one host, and a later round can still make progress.
        io_pending = any(task.pending for task in request._io_tasks())
        if io_pending:
            self._record_wait(request, "io_receipt", "accepted file work has no observed receipt")
        packet = request.packet
        if packet is not None and packet.completion is not None:
            self._record_wait(request, "gpu_receipt", "accepted device packet has no observed receipt")
        elif request.task is not None and request.task._native.submitted:
            self._record_wait(request, "cpu_receipt", "accepted worker entry has no observed receipt")
        elif packet is not None and gpu_wait:
            kind = "foreground_gpu" if self._frame.gpu_foreground_blocked else "other_gpu_receipt"
            self._record_wait(request, kind, gpu_wait)
        elif request.residency_deferred:
            self._record_wait(request, "residency", "waiting for Vulkan buffer capacity")
        elif not io_pending:
            if request._input_blocked(self):
                self._record_wait(request, "input", "request prerequisite has not published")
            elif not self._available(background=True):
                self._record_wait(request, "host_budget", "no background host credit remains")

    def _update_plan(self):
        self._plan_services()
        for request in tuple(self.requests):
            if request.metrics.get('service_plan_status') == 'infeasible':
                self._cancel(request, 'failed', request.metrics['service_plan_reason'])
                self._retire(request)

    def _host_estimate(self, request):
        if request.input_bindings is not None:
            key, units = ('input-bind', type(request).__name__, len(request.input_bindings.leases)), 1
        elif request.packet is not None:
            key, units = gpu_submit_key(request.execution_costs, request.transfer_bytes)
        else:
            key = request._service_host_key()
            units = None if key is None else request._service_host_units(key)
            if request._execution_domain() == 'gpu':
                key = gpu_prepare_key(key)
        estimate = (None if key is None else self._costs.host(key) if units is None else
                    self._costs.predict(("host-service", *key), max(1, units)))
        if request.gpu_preparation is not None and estimate is not None:
            estimate = min(estimate, self._max_background_credit())
        booked = None
        if self._reserved_service():
            lane = 'gpu' if request.packet is not None else 'host' if request._execution_domain() == 'gpu' else None
            booked = next((slot.group.owner_ns
                for slot in self._service_calendar.slots.get(self._last_opportunity, ())
                if slot.request is request and (slot.group.domain != 'gpu' if lane is None else slot.group.domain == lane)), None)
        if booked is not None:
            # The reservation already prices the selected subrange. The
            # unsplit cursor's historical price can be much higher.
            estimate = booked if lane == 'host' and _is_transfer_host_key(key) else max(estimate or 0, booked)
        return key, units, estimate, booked is not None

    def _candidate(self, request):
        if request is None:
            return _native._FrameWorkCandidate()
        _, _, estimate, reserved = self._host_estimate(request)
        if reserved and (request.deadline is not None or request.deadline_ns is not None):
            if (estimate or 0) > self._remaining_credit(background=True):
                self._record_wait(request, "host_budget", "remaining host credit cannot fit the reserved service step")
        # A historical host sample is conditional evidence, not a hard lower
        # bound. Best-effort work must retain one legal calibration attempt.
        return _native._FrameWorkCandidate(id(request), max(0, int(estimate or 0)) if reserved else 0, True, reserved)
