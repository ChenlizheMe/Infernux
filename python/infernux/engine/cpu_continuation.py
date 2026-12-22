"""Budgeted CPU/GPU continuation owner and frame-service coordinator."""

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
from ._work_owner_planning import _WorkOwnerPlanningMixin
from ._work_owner_release import _WorkOwnerReleaseMixin, _admission_cost

def _service_cost(function):
    @wraps(function)
    def measured(self, request, *args, **kwargs):
        started = perf_counter_ns()
        parallel_io = kwargs.get("parallel_io", False)
        key, units, estimate, reserved = ((None, None, None, False) if parallel_io else self._host_estimate(request))
        submitting = not parallel_io and request.packet is not None
        binding = request.input_bindings is not None
        preparing = not parallel_io and not submitting and request._execution_domain() == 'gpu'
        io_acceptances = {task: observation.accepted_submission for task, observation in self._io_observations.items()
                          if observation.request is request}
        progress = (request.metrics["completed_elements"], request.metrics.get("gpu_submit_attempts", 0),
                    request.metrics["accepted_submissions"], request.task is not None or request.packet is not None,
                    request.metrics.get("model_io_actions", 0))
        if reserved and estimate is not None and estimate > self._remaining_credit(background=True):
            self._service_calendar = None
            request.metrics.update(service_plan_status="unavailable",
                service_plan_reason="actual remaining host credit cannot fit the profiled service step")
            self._record_wait(request, "host_budget", request.metrics["service_plan_reason"])
            return False
        result = function(self, request, *args, **kwargs)
        elapsed = perf_counter_ns() - started
        for task in request._io_tasks():
            observation = self._io_observations.get(task)
            if (observation is not None and observation.work is not None
                    and observation.opportunity == self._last_opportunity
                    and observation.accepted_submission != io_acceptances.get(task, 0)):
                observation.host_ns = max(observation.host_ns, elapsed)
                self._costs.observe_host(io_host_key(observation.work), elapsed)
        if request.status in ("pending", "published"):
            measured_units, measured_elapsed = units, elapsed
            observed = None
            if binding:
                observed = key if result and request.input_bindings is None else None
            elif preparing:
                request.metrics['gpu_prepare_ns'] = request.metrics.get('gpu_prepare_ns', 0) + elapsed
                if result:
                    if request.preparation_key is None:
                        request.preparation_key, request.preparation_units = key, units
                    request.preparation_ns += elapsed
                    if request.packet is not None:
                        observed, measured_units = request.preparation_key, request.preparation_units
                        # A transfer's host key ends in kind, byte count,
                        # allocation extent and finalization. Sample the range
                        # sealed by the current GPU and byte allowances.
                        if _is_transfer_host_key(observed):
                            observed = (*observed[:-3], request.transfer_bytes, *observed[-2:])
                        measured_elapsed = request.preparation_ns
                        request.metrics['gpu_prepared_packets'] = request.metrics.get('gpu_prepared_packets', 0) + 1
                        request.preparation_key = request.preparation_units = None
                        request.preparation_ns = 0
            elif submitting:
                observed = key if request.packet is not None and request.packet.completion is not None else None
            elif key is not None:
                observed = request._observed_host_key(key, progress)
            if observed is not None:
                self._costs.observe_host(observed, measured_elapsed)
                if measured_units is not None:
                    self._costs.observe(("host-service", *observed), max(1, measured_units), measured_elapsed)
        return result
    return measured


class CpuWorkOwner(_WorkOwnerReleaseMixin, _WorkOwnerPlanningMixin):
    def __init__(self, engine, budget=None):
        if budget is not None and not isinstance(budget, CpuWorkBudget):
            raise TypeError("CPU work requires CpuWorkBudget")
        self._engine = weakref.ref(engine)
        self._frame = engine._frame_work
        self.budget = (CpuWorkBudget(owner_ns=self._frame.owner_ns,
            foreground_reserve_ns=self._frame.foreground_reserve_ns) if budget is None else budget)
        self._budget_locked = budget is not None
        self.current_nn = None
        self.requests = []
        self._accepting = True
        if budget is not None:
            self._frame.configure(budget.owner_ns, budget.foreground_reserve_ns)
        self._configure_resources()
        self.automatic_consumer_ns = 0
        self._started = None
        self._gpu_pending = False
        self._background_completion = None
        self._fifo_receipts = []
        self.command_metrics = dict(accepted_submissions=0, transfer_bytes=0,
                                    device_execution_ns=0, missing_device_samples=0)
        self._costs = ExecutionCosts()
        self._io_observations = {}
        self._service_calendar = None
        self._best_effort_due = False
        self._io_peer_turn = None
        self._plan_dirty = False
        self._planned_progress = self._frame.progress_serial
        self._gpu_service_state = (False, 0, False)
        self._gpu_busy_packets = {}
        self._gpu_busy_frame = None
        self._program_bindings = weakref.WeakSet()
        reference = weakref.ref(self)
        def callback(name, *, description=False):
            def call(*args):
                owner = reference()
                if owner is None:
                    return _native._FrameWorkFacts() if description else False
                return getattr(owner, name)(*args)
            return call
        self._source = self._frame.add_source(callback("_observe"), callback("_describe", description=True),
            callback("_advance"), callback("_refresh"))
        self._commands_source = self._frame.add_source(None, callback("_describe_commands", description=True),
            callback("_advance_commands"))

    @property
    def _last_opportunity(self):
        return self._frame.opportunity

    @property
    def remaining_ns(self):
        return max(0, self._frame.remaining())

    @property
    def owner_ns(self):
        return self._frame.total_ns

    @property
    def owner_overrun_ns(self):
        return self._frame.overrun_ns

    @property
    def opportunities(self):
        return self._frame.opportunity

    def wake(self):
        self._frame.wake(self._source)
        self._frame.wake(self._commands_source)

    def _wake_pending(self, ranges, host):
        queued = self._queued_commands(host) is not None
        if queued:
            self._frame.wake(self._commands_source)
        # The native queue is shared with rendering and physics. Its existence
        # alone does not give these Python sources anything to collect.
        if (queued or ranges or self.requests or self._gpu_pending or self._fifo_receipts
                or self._background_completion is not None or self._io_observations
                or (host is not None and _pending_kernel_retirements())):
            self._frame.wake(self._source)

    def configure_budget(self, budget):
        if isinstance(budget, CpuWorkBudget) and self._budget_locked and budget != self.budget:
            raise ValueError("all CPU requests share one fixed owner budget")
        self.set_budget(budget)

    def set_budget(self, budget):
        self._check_owner()
        if not isinstance(budget, CpuWorkBudget):
            raise TypeError("host work requires CpuWorkBudget")
        smaller_segment = any(getattr(budget, name) < getattr(self.budget, name) for name in
            ('cpu_frame_ns', 'cpu_slice_ns', 'gpu_frame_ns', 'gpu_slice_ns',
             'transfer_frame_bytes', 'segment_operations', 'range_elements'))
        if (smaller_segment or budget.range_terms != self.budget.range_terms or
                budget.owner_ns - budget.foreground_reserve_ns < self._max_background_credit()):
            for request in self.requests:
                request._discard_preparation(self)
        # Automatic maintenance may already have spent this opportunity.
        # Selecting a custom budget never recharges an opportunity in progress.
        self._frame.configure(budget.owner_ns, budget.foreground_reserve_ns)
        self.budget = budget
        self._budget_locked = True
        self._configure_resources()
        self._plan_dirty = True

    def _charge_admission(self, started, result):
        elapsed = self._charge_host_interval(started, result)
        if result is not None:
            result.metrics["admission_owner_ns"] = elapsed

    def _charge_host_interval(self, started, result=None, *, automatic=False):
        elapsed = perf_counter_ns() - started
        if automatic:
            self.automatic_consumer_ns += elapsed
        cost = self._frame.end_scope()
        if result is not None:
            result.metrics["owner_ns"] = result.metrics.get("owner_ns", 0) + elapsed
            result.metrics["owner_overrun_ns"] = result.metrics.get("owner_overrun_ns", 0) + cost.overrun_ns
        return elapsed

    @staticmethod
    def _check_owner():
        from infernux.engine.runtime_dispatch import assert_runtime_owner_thread
        assert_runtime_owner_thread()

    def _configure_resources(self):
        budget = self.budget
        self._frame.configure_resources(budget.cpu_frame_ns, budget.gpu_frame_ns,
                                        budget._io_frame_allowance_ns, budget.transfer_frame_bytes)

    @staticmethod
    def _resource(domain):
        resources = _native._FrameWorkResource
        return {'cpu': resources.CPU, 'gpu': resources.GPU,
                'io': resources.IO, 'transfer': resources.TRANSFER}[domain]

    def _preparation_allowance(self, domain):
        resource = self._resource(domain)
        remaining = self._frame.resource_remaining(resource)
        return remaining if remaining > 0 else self._frame.resource_state(resource)['limit']

    @property
    def transfer_chunk_bytes(self):
        return min(self.budget.transfer_bytes, self.budget.transfer_frame_bytes)

    @staticmethod
    def _execution_prediction(request):
        if not request.execution_costs or any(value is None for _, _, value in request.execution_costs):
            return 0
        return max(1, int(np.ceil(request.execution_prediction)))

    def _can_admit_execution(self, request, domain):
        resource = self._resource(domain)
        prediction = self._execution_prediction(request)
        calibration_blocked = (domain == 'gpu' and not prediction
                               and request.gpu_calibration_floor_ns > self._frame.resource_remaining(resource))
        if calibration_blocked or not self._frame.can_admit_resource(resource, prediction, request.indivisible):
            self._record_wait(request, domain + "_budget", f"{domain.upper()} step cannot fit the execution allowance")
            return False
        if request.transfer_bytes and not self._frame.can_admit_resource(
                self._resource('transfer'), request.transfer_bytes, request.transfer_indivisible):
            self._record_wait(request, "transfer_budget", "transfer cannot fit the byte allowance")
            return False
        return True

    def _admit_execution(self, request, domain):
        prediction = self._execution_prediction(request)
        resource = self._resource(domain)
        request.execution_grant = self._frame.record_accepted_resource(resource, prediction)
        if request.transfer_bytes:
            request.transfer_grant = self._frame.record_accepted_resource(self._resource('transfer'), request.transfer_bytes)
        request.metrics['frame_admitted_'+domain+'_ns'] = (
            request.metrics.get('frame_admitted_'+domain+'_ns', 0)+request.execution_grant)
        request.metrics['frame_calibration_grants'] = request.metrics.get('frame_calibration_grants', 0)+(prediction == 0)

    def _accept(self, window, *, finish_within_ms=None):
        from infernux.application import Application
        self._check_owner()
        engine = self._engine()
        if (not self._accepting or not self._frame.accepting or engine is None or Application._current_engine() is not engine
                or not engine._cpu_range_accepting):
            raise RuntimeError("CPU work requires its active accepting Engine owner")
        if len(self.requests) >= self.budget.max_requests:
            raise RuntimeError("CPU request capacity is busy until an active request retires")
        if window is not None and (type(window) is not int or window <= 0):
            raise ValueError("release window must be positive host frames")
        if finish_within_ms is not None and (type(finish_within_ms) not in (int, float)
                or not isfinite(finish_within_ms) or finish_within_ms <= 0):
            raise ValueError("finish_within_ms must be positive finite milliseconds")
        released_ns = perf_counter_ns()
        release = int(engine._service_opportunity)
        return dict(submission_stamp=ClockStamp("host", id(engine), release),
                    release_opportunity=release, deadline=None if window is None else release + window,
                    released_ns=released_ns,
                    deadline_ns=None if finish_within_ms is None else released_ns + max(1, int(finish_within_ms*1_000_000)),
                    _owner=weakref.ref(self), execution_scope=capture_execution_scope(),
                    step_permission=capture_step_permission())

    @property
    def _gpu_prepare_unit_ns(self):
        return self._costs.host(("gpu", "prepare-operation")) or 0

    def _has_work(self):
        engine = self._engine()
        return (self._gpu_pending or bool(self._fifo_receipts) or self._background_completion is not None and not self._background_completion.done or
                any(request.execution_scope is None or request.execution_scope.state != 'paused'
                    or self._step_permitted(request) or self._accepted_service(request) for request in self.requests)
                or bool(engine is not None and engine._cpu_range_tasks))

    def _admit(self, request):
        capacity = self._capacity(request)
        if capacity > self.budget.capacity_bytes:
            raise ValueError("CPU requests and retained storage exceed numerical capacity")
        self._execution_active(request, self._frame.opportunity)
        request.metrics['submitted_host_frame'] = request.release_opportunity
        if request.deadline_ns is not None:
            request.metrics['completion_target_ms'] = (request.deadline_ns-request.released_ns)/1_000_000
        if request.status != 'pending':
            self._retire(request)
            return request
        self._plan_services(extra=request, capacity_bytes=capacity)
        self.requests.append(request)
        if request.execution_scope is not None:
            request.execution_scope._requests.add(request)
        if request.deadline is None:
            self._best_effort_due = True
        self._frame.wake(self._source)
        self._budget_locked = True
        request.metrics["payload_peak_bytes"] = capacity
        return request

    @staticmethod
    def _accepted_worker_service(request):
        return (request.task is not None and request.task._native is not None and request.task._native.submitted
                or getattr(getattr(request, "file", None), "pending", False)
                or getattr(getattr(request, "program_input", None), "pending", False))

    @staticmethod
    def _accepted_service(request):
        return (request.packet is not None and request.packet.completion is not None
                or CpuWorkOwner._accepted_worker_service(request))

    @staticmethod
    def _step_permitted(request):
        if not step_permission_current(request.step_permission):
            return False
        with step_execution(request.step_permission):
            return request.execution_scope is None or request.execution_scope.state in ('active', 'stepping')

    def _execution_active(self, request, opportunity):
        if request.deadline_ns is not None:
            now = perf_counter_ns()
            request.metrics['remaining_target_ms'] = max(0, request.deadline_ns-now)/1_000_000
            if now >= request.deadline_ns and request.status == 'pending':
                request.metrics['wall_target_missed'] = True
                if self._cancel(request, 'expired', 'millisecond completion target elapsed'):
                    return False
                # An accepted file commit cannot be withdrawn. Its real outcome
                # must still publish and report the missed target, never a fake cancel.
        scope = request.execution_scope
        if scope is None:
            return True
        state = scope.state
        if state == 'paused' and self._step_permitted(request):
            state = 'stepping'
        if request.stepping != (state == 'stepping'):
            self._plan_dirty = True
            self._frame.report_progress()
        request.stepping = state == 'stepping'
        if state == 'closed':
            self._cancel(request, 'cancelled', 'execution owner retired')
            return False
        if state == 'paused':
            if request.paused_at is None:
                request.paused_at = opportunity
                self._plan_dirty = True
                self._frame.report_progress()
            return False
        if request.paused_at is not None:
            if request.deadline is not None:
                request.deadline += max(0, opportunity - request.paused_at)
            request.paused_at = None
            self._plan_dirty = True
            self._frame.report_progress()
        return True

    def _cancel(self, request, status, reason):
        self._check_owner()
        if request.status != "pending":
            return False
        for task in request._io_tasks():
            self._watch_io(request, task)
        if not request._cancel_external():
            return False  # File commit has started; report its real outcome.
        request.status, request.reason = status, reason
        self._plan_dirty = True
        self._frame.report_progress()
        if self._service_calendar is not None:
            self._service_calendar.discard(request)
        request.metrics["terminal_opportunity"] = max(request.release_opportunity, self._last_opportunity)
        if status == "failed":
            request._on_failure(self, reason)
        if request.task is not None:
            request.task.cancel()
        if request.packet is not None:
            self._gpu_busy_packets.pop(request.packet, None)
            from infernux.compute import _cancel_work_commands
            _cancel_work_commands(request.host, request.packet)
        return True

    def _watch_io(self, request, task):
        observation = self._io_observations.get(task)
        if observation is None:
            observation = IoObservation(request, int(task.execution_ns), int(task.submissions))
            self._io_observations[task] = observation
        return observation

    @staticmethod
    def _io_key(work):
        return ("io", work.operation, work.parameter, bool(work.bytes))

    def _observe_io(self, task, observation):
        observation.complete(task, self)

    def _ready_io(self):
        return (request for request in self.requests
                if request.status == "pending" and request.paused_at is None and request._io_ready(self))

    def _advance_io(self, request, task, maximum, opportunity, *, publish=False, batch=None, batch_bytes=0):
        """Admit one native file grant. The original JobSystem owns execution."""
        started = perf_counter_ns()
        maximum_cap = maximum
        if not self._can_continue(request, opportunity):
            return False
        observation = self._watch_io(request, task)
        self._observe_io(task, observation)
        resource = self._resource('io')
        remaining = self._frame.resource_remaining(resource)
        if not remaining:
            self._record_wait(request, "io_budget", "file work has no IO allowance remaining")
            return False
        quantum = self.budget._io_quantum_ns
        target = min(quantum, remaining)
        work = task.describe_work(maximum, publish=True) if publish else task.describe_work(maximum)
        if not work.operation:
            return False
        best_effort = request.deadline is None and request.deadline_ns is None and not self._reserved_service()
        # Opening still has unknown directory facts. A write with reserved
        # service uses its priced cursor steps rather than an aggregate grant.
        directory = batch == "directory"
        batch = directory or (batch == "write" and best_effort and self.budget.io_slice_ns is None)
        buffered = work.operation == "read.buffer"
        timed = buffered or batch
        idle_io = (timed and best_effort and self.budget.io_slice_ns is None
                    and not any(peer is not request for peer in self._ready_io())
                    and not self._frame.peer_work(self._source).io_ready)
        borrowed = idle_io and target < remaining
        if borrowed:
            target = remaining
        # BufferedProfile 0 is Store into an already claimed CPU destination.
        # A writer can also continue while all its inputs are pinned.
        resident_write = batch and not directory and bool(batch_bytes)
        stream = (idle_io and (buffered and work.parameter == 0 or resident_write)
                  and self.budget.io_frame_ns is None
                  and not any(receipt.streaming and reader.pending
                              for reader, receipt in self._io_observations.items()))
        if work.bytes and not timed:
            full = work
            maximum, _ = self._costs.choose(self._io_key(work), work.bytes, work.bytes,
                                             target, probe=True,
                                             probe_target=remaining)
            # A smaller allowance can turn a flush/finalize tail into a plain
            # byte step. Describe the selected real action again, not the old cap.
            work = task.describe_work(maximum)
            if (self._io_key(work) != self._io_key(full) and full.remaining_bytes is not None
                    and full.remaining_bytes > 1):
                # The full span carries completion work. Price the actual prefix
                # with its own history; repeatedly using the tail's tiny profile
                # would never learn from the byte steps it actually submitted.
                prefix = task.describe_work(min(full.bytes, full.remaining_bytes - 1))
                if self._io_key(prefix) == self._io_key(work):
                    maximum, _ = self._costs.choose(self._io_key(prefix), prefix.bytes, prefix.bytes,
                                                     target, probe=True,
                                                     probe_target=remaining)
                    work = task.describe_work(maximum)
        free_capacity = self.budget.capacity_bytes - self._capacity()
        if free_capacity < 0:
            raise ValueError("IO workspace exceeds common numerical capacity")
        # These cursors already stop within the grant, between native steps.
        prediction = target if timed else self._costs.predict(self._io_key(work), work.bytes or 1)
        if not self._can_continue(request, opportunity):
            return False
        if not self._frame.can_admit_resource(resource, max(0, int(np.ceil(prediction or 0))), work.bytes <= 1):
            self._record_wait(request, "io_budget", "file step cannot fit the IO allowance")
            return False
        observation.begin(task, maximum_cap, quantum, regular=not borrowed and not stream, collect_span=not batch)
        submissions = int(task.submissions)
        if publish:
            task.publish()
        elif directory:
            task.advance(maximum, target, min(free_capacity, self.budget.snapshot_bytes))
        elif stream and resident_write:
            task.advance(max(maximum, batch_bytes), target, continuous=True)
        elif timed:
            task.advance(work.bytes if buffered else max(maximum, batch_bytes), 0 if stream else target)
        else:
            task.advance(maximum)
        if int(task.submissions) == submissions:
            return False
        observation.grant = self._frame.record_accepted_resource(resource,
            max(0, int(np.ceil(prediction or 0))))
        observation.target_ns = target if timed else quantum
        observation.streaming = stream
        observation.work = task.submitted_work
        key = self._io_key(observation.work)
        observation.execution_key = (*key, "stream") if stream else (*key, "borrowed") if borrowed else key
        observation.accepted_submission = int(task.submissions)
        observation.opportunity = opportunity
        metrics = request.metrics
        metrics["io_last_operation"] = observation.work.operation
        metrics["io_last_allowance_bytes"] = observation.work.bytes
        metrics["io_last_remaining_span_bytes"] = observation.work.remaining_bytes
        metrics["io_last_predicted_execution_ns"] = None if stream else prediction
        if borrowed:
            metrics["io_borrowed_submissions"] = metrics.get("io_borrowed_submissions", 0) + 1
        if stream:
            metrics["io_stream_submissions"] = metrics.get("io_stream_submissions", 0) + 1
        observation.host_ns = perf_counter_ns() - started
        return True

    def _observe_gpu_packet(self, request):
        packet = request.packet
        if packet.completion is None:
            if packet.native is None and request.status == "pending":
                self._cancel(request, "cancelled", "prepared GPU range was discarded")
            return packet.native is None
        serial = int(packet.completion.submission_serial)
        if serial != request.metrics.get("gpu_submission_serial"):
            request.metrics["gpu_submission_serial"] = serial
            request.metrics["accepted_submissions"] += 1
        if not packet.completion.done:
            return False
        elapsed = packet.completion.device_elapsed_ns
        if elapsed is None:
            request.metrics["missing_device_samples"] = request.metrics.get("missing_device_samples", 0) + 1
        else:
            request.metrics["device_execution_ns"] = request.metrics.get("device_execution_ns", 0) + elapsed
            self._frame.observe_resource(self._resource('gpu'), int(np.ceil(elapsed)),
                request.metrics['service_submitted_opportunity'], request.execution_grant)
        if request.transfer_bytes:
            self._frame.observe_resource(self._resource('transfer'), request.transfer_bytes,
                request.metrics['service_submitted_opportunity'], request.transfer_grant)
            request.transfer_bytes = 0
            request.transfer_grant = 0
        request.execution_grant = 0
        self._record_execution(request, elapsed)
        if request.status == "pending":
            request._consume_gpu()
        request.packet = None
        return True

    def _record_completion(self, request):
        if request.submitted_ns is not None:
            request.metrics["worker_end_to_end_ns"] += perf_counter_ns() - request.submitted_ns
            request.metrics["worker_execution_ns"] += request.task.execution_ns or 0
            self._frame.observe_resource(self._resource('cpu'), request.task.execution_ns or 0,
                request.metrics['service_submitted_opportunity'], request.execution_grant)
            request.execution_grant = 0
            if not request.task._cancelled and request.task._result_code == 0:
                self._record_execution(request, request.task.execution_ns, request.task.operation_execution_ns)
            request.submitted_ns = None

    def _record_execution(self, request, elapsed, operation_times=None):
        costs, request.execution_costs = request.execution_costs, ()
        request.gpu_calibration_floor_ns = 0
        lag = max(0, self._last_opportunity - request.metrics.get("service_submitted_opportunity", self._last_opportunity))
        gpu = bool(costs and costs[0][0][0] == "gpu")
        predicted_packet, request.execution_prediction = request.execution_prediction, 0
        if gpu:
            self._costs.observe_packet(costs, elapsed)
        if operation_times is not None:
            for (key, rows, _), duration in zip(costs, operation_times):
                self._costs.observe(key, rows, duration, lag=lag)
        elif len(costs) == 1:
            key, rows, _ = costs[0]
            separate_initial = (gpu and key[2] != 'transfer' and elapsed is not None
                                and elapsed > self.budget.gpu_slice_ns and not request.indivisible)
            self._costs.observe(key, rows, elapsed, lag=lag, separate_initial=separate_initial)
        elif costs and elapsed is not None:
            # One receipt measures one segment. Never invent per-layer samples.
            for key, _, _ in costs:
                self._costs.observe_lag(key, lag)
        if costs:
            request.metrics["execution_samples"] = request.metrics.get("execution_samples", 0) + (elapsed is not None)
            target = self.budget.gpu_slice_ns if costs[0][0][0] == "gpu" else self.budget.cpu_slice_ns
            request.metrics["configured_slice_overruns"] = request.metrics.get("configured_slice_overruns", 0) + (elapsed is not None and elapsed > target)
            request.metrics["predicted_execution_ns"] = request.metrics.get("predicted_execution_ns", 0) + predicted_packet

    def _retire(self, request):
        if not request._retire_external():
            return False
        if request.packet is not None:
            if not self._observe_gpu_packet(request):
                return False
        if request.task is not None:
            request.task._poll()
            if not request.task._done:
                return False
            self._record_completion(request)
        for task, observation in tuple(self._io_observations.items()):
            if observation.request is request:
                self._observe_io(task, observation)
                del self._io_observations[task]
        request._release_input_bindings()
        if request.gpu_preparation is not None:
            request.gpu_preparation.close()
            request.gpu_preparation = None
        request._release_private()
        self._gpu_busy_packets.pop(request, None)
        request.task = request.packet = request.host = None
        request._forecast_key, request._forecast_work = (), None
        request.reserved_bytes = 0
        if request in self.requests:
            self.requests.remove(request)
        if self._service_calendar is not None:
            self._service_calendar.discard(request)
            self._plan_dirty = True
        if request.execution_scope is not None:
            request.execution_scope._requests.discard(request)
        now = perf_counter_ns()
        host_frame = int(self._frame.opportunity) if self._frame.active else None
        request.metrics.update(retired_ns=now, retired_host_frame=host_frame)
        if request.deadline_ns is not None:
            request.metrics.update(wall_elapsed_ms=(now-request.released_ns)/1_000_000,
                wall_lateness_ms=max(0, now-request.deadline_ns)/1_000_000,
                wall_target_missed=now >= request.deadline_ns)
        request._retired = True
        return True

    def _max_background_credit(self):
        return self._frame.owner_ns - self._frame.foreground_reserve_ns

    def _remaining_credit(self, *, background=False):
        return self._frame.remaining(background)

    def _available(self, *, background=False):
        return self._remaining_credit(background=background) > 0

    def _begin_charge(self):
        self._started = perf_counter_ns()
        self._started_remaining = self._frame.remaining()
        self._frame.begin_scope()

    def _finish_charge(self, request):
        spent = perf_counter_ns() - self._started
        self._frame.end_scope()
        if request is not None:
            request.metrics["owner_ns"] += spent
            request.metrics["owner_overrun_ns"] += max(0, spent - self._started_remaining)
        self._started = None

    def _publish(self, request, opportunity):
        if not self._execution_active(request, opportunity):
            return False
        if not request._is_current(self):
            return self._cancel(request, "cancelled", "source or model changed before publication")
        status = request.status
        request._publish(self, opportunity)
        return request.status != status

    def _can_continue(self, selected, opportunity):
        """Admit work needing a later receipt; host-only completion is inclusive."""
        if not self._execution_active(selected, opportunity):
            return False
        if selected.deadline is not None and opportunity >= selected.deadline:
            self._cancel(selected, "expired", "no later completion observation remains")
            self._retire(selected)
            return False
        if self._available(background=True):
            return True
        self._record_wait(selected, "host_budget", "no background host credit remains")
        return False

    def _check_working_capacity(self, request):
        capacity = self._capacity()
        request.metrics["payload_peak_bytes"] = max(request.metrics["payload_peak_bytes"], capacity)
        if capacity > self.budget.capacity_bytes:
            raise ValueError("prepared numerical work exceeds numerical capacity")

    @_service_cost
    def _advance_request(self, selected, opportunity, engine, *, parallel_io=False):
        if not self._execution_active(selected, opportunity):
            return False
        if not selected._is_current(self):
            self._cancel(selected, "cancelled", "source or model changed before work")
            self._retire(selected)
            return True
        if parallel_io:
            progressed = selected._advance_parallel_io(self, opportunity)
            self._check_working_capacity(selected)
            return progressed
        if selected.input_bindings is not None:
            if not selected.input_bindings.ready or not self._can_continue(selected, opportunity):
                return False
            selected.input_bindings.bind(selected, self)
            selected._release_input_bindings()
            selected.metrics['input_bindings_completed'] = selected.metrics.get('input_bindings_completed', 0) + 1
            self._check_working_capacity(selected)
            return True
        if selected.packet is not None:
            # Mutable transfer sources are rechecked adjacent to the actual Try,
            # including Busy retries; an earlier frame's check is insufficient.
            if not self._can_continue(selected, opportunity):
                return selected.status != "pending"
            return self._try_gpu(selected)
        domain = selected._domain()
        try:
            work, progressed = selected._work(self, opportunity)
        except _BufferCapacityPending:
            selected.residency_deferred = True
            self._gpu_busy_packets[selected] = self._gpu_retry_key()
            self._plan_dirty = True
            metrics = selected.metrics
            metrics["gpu_residency_deferrals"] = metrics.get("gpu_residency_deferrals", 0) + 1
            work, progressed = None, False
        else:
            if selected.residency_deferred and (progressed or work is not None):
                selected.residency_deferred = False
                self._gpu_busy_packets.pop(selected, None)
        if selected.status != "pending":
            return True  # Work may cancel at its last admission gate.
        complete = selected._complete()
        advance = not complete and work is not None and self._can_continue(selected, opportunity)
        if selected.status != "pending":
            return True
        if advance:
            if domain == "gpu":
                progressed |= selected._prepare_gpu(self, work)
            elif not engine._cpu_range_tasks and selected.task is None:
                progressed |= selected._prepare_cpu(self, work)
        # Binding and packet preparation are one owner-thread transaction.
        # Account their final working set once, before execution/publication.
        self._check_working_capacity(selected)
        if complete:
            if self._available(background=True):
                progressed |= self._publish(selected, opportunity)
                if selected.status != "pending":
                    progressed |= self._retire(selected)
            return progressed
        if not advance:
            return progressed or selected.status != "pending"
        if domain == "gpu":
            return progressed or selected.status != "pending"
        if engine._cpu_range_tasks or not self._available(background=True):
            return progressed
        if not self._execution_active(selected, opportunity) or not self._can_admit_execution(selected, 'cpu'):
            return progressed
        submitted = perf_counter_ns()
        try:
            selected.task.submit()
        finally:
            native = selected.task._native
            if native is not None and native.submitted:
                self._admit_execution(selected, 'cpu')
                selected.submitted_ns = submitted
                selected.metrics["service_submitted_opportunity"] = self._last_opportunity
                selected.metrics["accepted_submissions"] += 1
                progressed = True
        return progressed

    def _try_gpu(self, request):
        from infernux.compute import _submit_commands
        request.transfer_bytes = request.packet.transfer_bytes
        if not self._can_admit_execution(request, 'gpu'):
            return False
        started = perf_counter_ns()
        try:
            _submit_commands(request.packet, block=False,
                on_accepted=lambda packet: self._accepted_gpu_packet(request, packet))
        finally:
            request.metrics["gpu_submit_attempts"] = request.metrics.get("gpu_submit_attempts", 0) + 1
            request.metrics["gpu_submit_ns"] = request.metrics.get("gpu_submit_ns", 0) + perf_counter_ns() - started
        if request.packet.completion is None:
            self._gpu_busy_packets[request.packet] = self._gpu_retry_key()
            self._record_wait(request, "gpu_submission", "Vulkan did not accept the prepared packet")
        else:
            self._gpu_busy_packets.pop(request.packet, None)
        return request.packet.completion is not None

    def _accepted_gpu_packet(self, request, packet):
        request.transfer_bytes = packet.transfer_bytes
        self._admit_execution(request, 'gpu')
        request.metrics["service_submitted_opportunity"] = self._last_opportunity
        if any(task.pending for task in request._io_tasks()):
            request.metrics["device_submissions_with_io_in_flight"] = (
                request.metrics.get("device_submissions_with_io_in_flight", 0) + 1)
        self._background_completion = packet.completion
        self._gpu_pending = True

    def _gpu_retry_key(self):
        opportunity = self._frame.opportunity
        if self._gpu_busy_frame != opportunity:
            self._gpu_busy_frame = opportunity
            self._gpu_busy_packets.clear()
        return opportunity, self._frame.progress_serial

    def _gpu_packet_blocked(self, packet):
        key = self._gpu_retry_key()
        return self._gpu_busy_packets.get(packet) == key

    def _ready_request(self, *, gpu):
        candidates = self.requests
        if self._reserved_service():
            calendar = self._service_calendar
            slots = calendar.slots.get(self._last_opportunity, ())
            candidates = tuple(dict.fromkeys(slot.request for slot in slots if (slot.group.domain == 'gpu') == gpu))
            if not gpu:
                candidates += tuple(request for request in self.requests if request not in calendar.demands)
        required = self._required_requests()
        targeted = sorted((request for request in self.requests
                           if request.deadline_ns is not None and request.status == 'pending'),
                          key=lambda request: request.deadline_ns)
        if targeted:
            candidates = tuple(dict.fromkeys((*(predecessor for request in targeted
                for predecessor in self._required_requests(request)), *candidates)))
        if required:
            candidates = tuple(dict.fromkeys((*required, *candidates)))
        for request in candidates:
            if request.status != "pending" or (gpu and request.packet is None):
                continue
            if not self._execution_active(request, self._frame.opportunity):
                continue
            if not gpu and self._parallel_io_ready(request):
                return request
            if request._input_blocked(self):
                continue
            if request.residency_deferred and self._gpu_packet_blocked(request):
                continue
            if request.task is not None and request.task._native.submitted:
                continue
            if request.packet is not None and request.packet.completion is not None:
                continue
            if request.packet is not None and (self._gpu_packet_blocked(request.packet) or
                    not self._can_admit_execution(request, 'gpu')):
                continue
            # Completed GPU values need only publication, not device execution.
            if (request.packet is not None) == gpu:
                return request
        return None

    def _parallel_io_ready(self, request):
        # A profiled calendar currently prices a serial upper bound. Readahead
        # is opportunistic and consumes the same host and IO grants.
        return not self._reserved_service() and request._parallel_io_ready(self)

    def _permit_step(self, request, permission):
        changed = False
        for predecessor in self._required_requests(request):
            if predecessor.step_permission != permission:
                predecessor.step_permission = permission
                changed = True
        if changed:
            self._plan_dirty = True
            self._frame.report_progress()
            self.wake()

    @staticmethod
    def _queued_commands(host):
        if host is None:
            return None
        streams = _command_streams()
        if not streams:
            return None
        stream = streams.get(int(host.identity))
        return stream if stream is not None and stream["failure"] is None and stream["pending"] else None

    def _collect_background_receipt(self):
        remaining, changed = [], False
        for receipt in self._fifo_receipts:
            completion = receipt.completion
            if not completion.done:
                remaining.append(receipt)
                continue
            elapsed = completion.device_elapsed_ns
            if elapsed is not None:
                self._frame.observe_resource(self._resource('gpu'), int(np.ceil(elapsed)),
                    receipt.submitted_frame, receipt.gpu_grant)
                self.command_metrics['device_execution_ns'] += elapsed
            else:
                self.command_metrics['missing_device_samples'] += 1
            if receipt.transfer_bytes:
                self._frame.observe_resource(self._resource('transfer'), receipt.transfer_bytes,
                    receipt.submitted_frame, receipt.transfer_grant)
            self._costs.observe(receipt.key, 1, elapsed,
                lag=max(0, self._frame.opportunity-receipt.submitted_frame))
            changed = True
        self._fifo_receipts = remaining
        completion = self._background_completion
        if completion is not None and completion.done:
            self._background_completion = None
            changed = True
        return changed

    @staticmethod
    def _fifo_cost_key(packet):
        return 'gpu', packet.host_identity, 'fifo', packet.execution_signature, packet.transfer_bytes

    def _fifo_prediction(self, packet):
        return max(0, int(np.ceil(self._costs.predict(self._fifo_cost_key(packet), 1) or 0)))

    def _can_admit_fifo(self, packet):
        staging = int(packet.native.pending_staging_bytes)
        if staging and self._capacity() + staging > self.budget.capacity_bytes:
            self.command_metrics['blocked_reason'] = 'GPU staging exceeds available numerical capacity'
            return False
        self.command_metrics['blocked_reason'] = ''
        return (not self._frame.active or
            self._frame.can_admit_resource(self._resource('gpu'), self._fifo_prediction(packet), True)
            and (not packet.transfer_bytes or self._frame.can_admit_resource(
                self._resource('transfer'), packet.transfer_bytes, True)))

    def _can_prepare_fifo(self, packet, *, block=False):
        reserved = packet.native.preparation_bytes
        needed = reserved + (0 if block else packet.native.pending_staging_bytes)
        allowed = not needed or self._capacity() + needed <= self.budget.capacity_bytes
        self.command_metrics['preparation_reserved_bytes'] = reserved
        self.command_metrics['blocked_reason'] = '' if allowed else 'GPU write candidate exceeds shared compute capacity'
        return allowed

    def _prepare_fifo(self, packet, chunk_bytes, *, block):
        if not self._can_prepare_fifo(packet, block=block):
            if block:
                raise MemoryError("GPU write candidate exceeds shared compute capacity")
            return False
        if packet.prepare_storage(chunk_bytes, managed=not block):
            self._gpu_busy_packets.pop(packet, None)
            return True
        self.command_metrics['blocked_reason'] = 'GPU pipeline or storage preparation is pending'
        self._gpu_busy_packets[packet] = self._gpu_retry_key()
        return False

    def _record_fifo_packet(self, packet):
        gpu_grant = self._frame.record_accepted_resource(self._resource('gpu'), self._fifo_prediction(packet))
        transfer_grant = (self._frame.record_accepted_resource(self._resource('transfer'), packet.transfer_bytes)
                          if packet.transfer_bytes else 0)
        self._fifo_receipts.append(_FifoReceipt(packet.completion, self._fifo_cost_key(packet),
            self._frame.opportunity, gpu_grant, transfer_grant, packet.transfer_bytes, packet.storage_blocks))
        self.command_metrics['accepted_submissions'] += 1
        self.command_metrics['transfer_bytes'] += packet.transfer_bytes
        self._background_completion = packet.completion
        self._gpu_pending = True

    def _poll_receipts(self, engine, host, opportunity, *, validate=False):
        changed = False
        for task, observation in tuple(self._io_observations.items()):
            before = observation.submissions
            self._observe_io(task, observation)
            changed |= before != observation.submissions
        if engine is not None and engine._cpu_range_tasks:
            from infernux.cpu_execution import _poll_cpu_ranges
            _poll_cpu_ranges(engine)
        before_commands = self._gpu_pending
        if host is not None:
            from infernux.compute import _collect_commands
            self._gpu_pending = _collect_commands(host)
        else:
            self._gpu_pending = False
        changed |= before_commands != self._gpu_pending
        # Only a real Python request or unaccepted command needs this service's
        # pressure transition. Foreign physics/render tickets do not advance it.
        if self.requests or self._queued_commands(host) is not None:
            changed |= self._observe_gpu_pressure(host)
        changed |= self._collect_background_receipt()
        late = self._frame.late
        gpu_wait = None
        for request in tuple(self.requests):
            before = request.status, id(request.task), id(request.packet)
            active = self._execution_active(request, opportunity)
            if request.input_bindings is not None:
                changed |= request.input_bindings.poll()
                if request.status == 'pending' and request.input_bindings.error:
                    self._cancel(request, 'failed', request.input_bindings.error)
            request._poll_external(self, opportunity)
            if validate:
                if request.status == 'pending':
                    if active and request.deadline is not None and opportunity > request.deadline:
                        self._cancel(request, 'expired', 'release-to-publication window elapsed')
                    elif not request._is_current(self):
                        self._cancel(request, 'cancelled', 'source or model retired')
            if request.status != 'pending':
                self._retire(request)
            elif request.packet is not None:
                if self._observe_gpu_packet(request) and request.status != 'pending':
                    self._retire(request)
            elif request.task is not None and request.task._done:
                self._record_completion(request)
                if request.task._cancelled or request.task._result_code != 0:
                    self._cancel(request, 'failed', 'worker did not successfully complete the range')
                    self._retire(request)
                else:
                    request._consume_cpu()
                    request.task = None
            if (late and active and request.status == 'pending'
                    and (request.deadline is not None or request.deadline_ns is not None)):
                packet = request.packet
                if gpu_wait is None and packet is not None and packet.completion is None:
                    gpu_wait = self._frame.gpu_unavailable_reason
                    # The coordinator folds accepted source work into the GPU
                    # gate after refresh. Observe those same outstanding tickets.
                    completion = self._background_completion
                    if not gpu_wait and ((completion is not None and not completion.done)
                                         or self._frame.peer_work(self._source).gpu_busy):
                        gpu_wait = "accepted background GPU work has not retired"
                self._observe_request_waits(request, gpu_wait)
            changed |= before != (request.status, id(request.task), id(request.packet))
        return changed

    def _observe(self):
        """Once-per-host lifecycle validation and initial forecast."""
        self._check_owner()
        self._begin_charge()
        try:
            engine = self._engine()
            host = getattr(engine, '_infernux_compute_host', None) if engine is not None else None
            self._poll_receipts(engine, host, self._frame.opportunity, validate=True)
            self._plan_dirty = True  # Describe plans after all sources received their host observation.
        finally:
            self._finish_charge(None)

    def _refresh(self):
        """Collect original completion tickets; no lifecycle tick or eager replan."""
        self._check_owner()
        self._begin_charge()
        try:
            engine = self._engine()
            host = getattr(engine, '_infernux_compute_host', None) if engine is not None else None
            changed = self._poll_receipts(engine, host, self._frame.opportunity)
            self._plan_dirty |= changed
            if changed:
                self._frame.report_progress()
                self._gpu_busy_packets.clear()
        finally:
            self._finish_charge(None)

    def _describe(self):
        if not self.requests:
            # Receipts/ordinary commands still use the original observation path;
            # an empty request set has no numerical service calendar to plan.
            return _native._FrameWorkFacts(pending=self._has_work(),
                gpu_busy=bool(self._fifo_receipts) or self._background_completion is not None and not self._background_completion.done,
                reservation=self._reserved_service())
        for request in tuple(self.requests):
            self._execution_active(request, self._frame.opportunity)
        if self._plan_dirty or self.requests and self._frame.progress_serial != self._planned_progress:
            self._begin_charge()
            try:
                self._update_plan()
            finally:
                self._finish_charge(None)
            self._planned_progress = self._frame.progress_serial
        host_request = self._ready_request(gpu=False)
        return _native._FrameWorkFacts(self._candidate(host_request),
            self._candidate(self._ready_request(gpu=True)), pending=self._has_work(),
            gpu_busy=bool(self._fifo_receipts) or self._background_completion is not None and not self._background_completion.done,
            reservation=self._reserved_service(), observe=bool(self.requests),
            io_ready=host_request is not None and host_request._io_ready(self),
            worker_busy=any((request.task is not None and request.task._native is not None
                             and request.task._native.submitted and not request.task._done)
                            or any(task.pending for task in request._io_tasks())
                            for request in self.requests))

    def _advance(self, gpu, token):
        self._check_owner()
        selected = self._ready_request(gpu=bool(gpu))
        if selected is None or id(selected) != token or not self._accepting:
            return False
        engine = self._engine()
        status = selected.status
        progressed = False
        self._begin_charge()
        try:
            self.requests.remove(selected)
            self.requests.append(selected)
            progressed = self._advance_request(selected, self._last_opportunity, engine,
                parallel_io=not gpu and self._parallel_io_ready(selected))
        except BaseException as error:
            self._cancel(selected, "failed", str(error))
            self._retire(selected)
            progressed = selected.status != status
            if not isinstance(error, Exception):
                raise
        finally:
            self._finish_charge(selected)
        progressed |= selected.status != status
        if progressed and selected.deadline is None:
            self._best_effort_due = False
        self._plan_dirty |= progressed
        return progressed

    def _describe_commands(self):
        engine = self._engine()
        host = getattr(engine, "_infernux_compute_host", None) if engine is not None else None
        stream = self._queued_commands(host)
        packet = None if stream is None else next((p for p in stream["pending"] if p.native.has_work), None)
        if packet is not None and packet.needs_preparation:
            candidate = (_native._FrameWorkCandidate(id(packet), 0, True, False)
                         if not self._gpu_packet_blocked(packet) and self._can_prepare_fifo(packet)
                         else _native._FrameWorkCandidate())
            return _native._FrameWorkFacts(candidate, pending=True)
        work = None if packet is None else packet.submission
        candidate = (_native._FrameWorkCandidate() if work is None or self._gpu_packet_blocked(work) or
                     not self._can_admit_fifo(work) else
                     _native._FrameWorkCandidate(id(work), 0, True, False))
        return _native._FrameWorkFacts(gpu=candidate, pending=packet is not None)

    def _advance_commands(self, gpu, token):
        from infernux.compute import _admit_commands, _fail_command_stream
        engine = self._engine()
        host = getattr(engine, "_infernux_compute_host", None) if engine is not None else None
        stream = self._queued_commands(host)
        packet = None if stream is None else next((p for p in stream["pending"] if p.native.has_work), None)
        if packet is None or not self._accepting:
            return False
        if not gpu:
            if id(packet) != token or not packet.needs_preparation or self._gpu_packet_blocked(packet):
                return False
            self._begin_charge()
            try:
                return self._prepare_fifo(packet,
                    max(4, min(self.transfer_chunk_bytes, self._preparation_allowance('transfer'))), block=False)
            except Exception as exception:
                _fail_command_stream(stream, exception)
                return True
            finally:
                self._finish_charge(None)
        if packet.needs_preparation:
            return False
        work = packet.submission
        if id(work) != token or not self._can_admit_fifo(work):
            return False
        self._begin_charge()
        try:
            _admit_commands(host)
        finally:
            if work.completion is not None:
                self._gpu_busy_packets.pop(work, None)
            elif stream['failure'] is None:
                self._gpu_busy_packets[work] = self._gpu_retry_key()
            self._gpu_pending = True
            self._finish_charge(None)
        return work.completion is not None or stream["failure"] is not None

    def shutdown_begin(self):
        self._check_owner()
        self._accepting = False
        for binding in tuple(self._program_bindings):
            binding.close()
        self.current_nn = None
        for request in self.requests:
            self._cancel(request, "cancelled", "engine exiting")

    def shutdown_finish(self):
        self._check_owner()
        for request in tuple(self.requests):
            if request.packet is not None and request.packet.completion is not None:
                request.packet.completion.wait()
            request._wait_external(self)
            request._poll_external(self, self._last_opportunity)
            if not self._retire(request):
                raise RuntimeError("managed work cannot release storage before its accepted task retires")
        if self._background_completion is not None:
            if not self._background_completion.done:
                self._background_completion.wait()
            self._collect_background_receipt()
        for receipt in self._fifo_receipts:
            receipt.completion.wait()
        self._collect_background_receipt()
        self._frame.remove_source(self._source)
        self._frame.remove_source(self._commands_source)
