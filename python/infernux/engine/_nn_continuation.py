from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
from functools import wraps
import math
from math import isfinite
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

def _model_result_tensor(buffer, shape, **facts):
    from infernux.nn._tensor import Tensor

    # Model outputs own their activations or transfer destinations. Seal the
    # CPU allocation before borrowers receive views of the published value.
    if buffer.device == 'cpu':
        buffer._array.flags.writeable = False
    return Tensor._from_buffer(buffer, shape, **facts)


@dataclass(eq=False, kw_only=True)
class NnRequest(CpuRequest):
    plan: object
    state: tuple
    inputs: tuple | None
    parameter_version: int
    run: object = None
    optimizer: object = None
    target: object = None
    update_spec: object = None
    grad_facts: tuple = ()
    record_loss: bool = False
    objective: object = "mse"
    clear_grad: bool = False
    phase: str = "forward"
    grad_published: bool = False
    gpu_executables: dict = field(default_factory=dict)
    result_device: str | None = None
    outputs: int | tuple[int, ...] | None = None
    output_index: int | None = None
    io: list = field(default_factory=list)
    io_storage: list = field(default_factory=list)
    result_storage: dict = field(default_factory=dict)
    result_ready: bool = False
    service_spans: tuple = ()
    service_signature: tuple = ()
    _output_id: int = field(default=0, init=False)
    _output_leases: weakref.WeakValueDictionary | None = field(default=None, init=False, repr=False)

    def output_source(self, index: int = 0) -> BufferSource:
        """Bind a result port as a deferred input on the Engine owner thread.

        Ports follow the returned value order. A training program that returns
        its loss exposes that scalar as port zero. Closing the source releases
        the caller's reference, and cancelling the request cancels its outputs.
        """
        from infernux.nn._plan import _result_values

        if (owner := self._owner()) is not None:
            owner._check_owner()
        if type(index) is not int or index < 0:
            raise ValueError('model output index must be a nonnegative integer')
        if self.status == 'published':
            ports = () if self.result is None else _result_values(self.result)
        elif self.status == 'pending':
            ports = (tuple(self.plan.result_specs[port] for port in _result_values(self._output_selection()))
                     if self.optimizer is None else (None,) if self.record_loss else ())
        else:
            raise RuntimeError(self.reason or 'model request has no public output')
        if index >= len(ports):
            raise ValueError('model output index is outside the returned ports')
        value = ports[index]
        # Repeated result ports are the same value and share a transfer lease.
        index = next(i for i, port in enumerate(ports) if port is value)
        if self._output_leases is None:
            self._output_id = next(_buffer_output_ids)
            self._output_leases = weakref.WeakValueDictionary()
        lease = self._output_leases.get(index)
        if lease is None:
            shape, dtype = ((), 'float32') if value is None else (value.shape, np.dtype(value.dtype).name)
            producer = self if self.status == 'pending' else None
            lease = _BufferOutputLease(('model-output', self._output_id, index), self._owner,
                shape, dtype, self.result_device, producer, None if producer is not None else value._data)
            self._output_leases[index] = lease
        return BufferSource(lease)

    def _settle_output_sources(self, result, reason=''):
        if not self._output_leases:
            return
        values = result if isinstance(result, tuple) else (result,)
        for index, lease in self._output_leases.items():
            lease.storage = None if result is None else values[index]._data
            lease.failure = reason
            lease.producer = None

    def _publish_result(self, result, opportunity):
        self._settle_output_sources(result)
        self.result = result
        self.status = 'published'
        self.metrics['terminal_opportunity'] = opportunity

    def _bind_inputs(self, values, owner):
        from infernux.nn._tensor import Tensor
        for name, buffer in values.items():
            previous = self.target if name == 'target' else self.inputs[name]
            value = Tensor._from_buffer(buffer, previous.shape, requires_grad=previous.requires_grad)
            if name == 'target':
                self.target = value
            else:
                self.inputs = (*self.inputs[:name], value, *self.inputs[name+1:])
        if self.gpu_executables:
            owner._gpu_admission(self.gpu_executables,
                tuple(value._data for value in (*self.inputs, self.target) if value is not None and value.device == 'gpu'))
        self._configure_io(self.result_device, owner, admitted=True)

    def _service_host_key(self):
        if not self.service_signature:
            self.service_signature = (self.plan.service_identity, self.plan.device, self.optimizer is not None,
                                      self.record_loss, tuple(old is None for _, old in self.grad_facts),
                                      None if self.optimizer is None else self.optimizer._kind, self.objective, self.clear_grad,
                                      self.update_spec is not None and self.update_spec.max_norm is not None,
                                      self.output_index if self.optimizer is not None else self._output_selection())
        if self.io:
            names, cursor = self.io[0]
            step = cursor.next_step(prepared=self.packet is not None)
            return (*self._transfer_service_tag(names), *cursor.host_cost_key(step,
                finalizing=step.domain == "host" and step.end == cursor.nbytes))
        run = self.run
        if run is None:
            phase = "forward"
        elif run.cursor.current() is not None:
            phase = run.phase
        elif run.phase == "forward" and self.optimizer is not None and self.record_loss:
            phase = "loss"
        elif run.phase in ("forward", "loss") and self.optimizer is not None:
            phase = "backward"
        elif run.phase == "backward":
            phase = "update"
        else:
            phase = "result-bind" if self._needs_result_transfer() and not self.result_storage else "publish"
        return (*self.service_signature, phase)

    def _transfer_service_tag(self, names):
        return (("nn-input-transfer", len(names)) if isinstance(names, tuple)
                else ("nn-result-transfer", self.service_signature))

    def _observed_host_key(self, key, progress):
        if _is_transfer_host_key(key):
            if self.metrics.get("model_io_actions", 0) == progress[4]:
                return None
            return key
        if key[-1] == "result-bind":
            return key if self.io and not isinstance(self.io[0][0], tuple) else None
        return _observed_numerical_host_key(self, key, progress)

    def _service_demand(self, owner, opportunity, *, capacity_bytes=None):
        self._service_host_key()
        if not self.service_spans or self.service_terms != owner.budget.range_terms:
            self.service_spans = model_spans(self.plan, self.optimizer, self.grad_facts,
                self.update_spec, self.record_loss, self.gpu_executables, owner.budget.range_terms, self.objective,
                self.clear_grad, output_index=self.output_index,
                frontier=None if self.run is None else (self.run.phase, self.run.cursor, self.ranges))
            self.service_terms = owner.budget.range_terms
            self._forecast_key = ()
        return remaining_model_service(self, owner, opportunity, capacity_bytes=capacity_bytes)

    def _prepared_transfer(self):
        return self.io[0][1] if self.io else None if self.run is None else self.run.cursor.transfer

    def _model_access(self, root):
        return "train" if self.optimizer is not None and self.plan is not None and self.plan.root is root else None

    def _needs_result_transfer(self):
        return (self.result_device is not None and self.result_device != self.plan.device
                and (self.optimizer is None or self.record_loss))

    def _output_selection(self):
        return self.plan.result if self.outputs is None else self.outputs

    def _result_transfer_layouts(self):
        from infernux.nn._plan import _result_values
        if self.optimizer is not None:
            return (("loss", 4, np.dtype("float32")),)
        return tuple((index, self.plan.result_specs[index].nbytes, np.dtype(self.plan.result_specs[index].dtype))
                     for index in dict.fromkeys(_result_values(self._output_selection())))

    def _result_transfer_bytes(self):
        return sum(nbytes for _, nbytes, _ in self._result_transfer_layouts()) if self._needs_result_transfer() else 0

    def _compute_complete(self):
        return (self.run is not None and self.run.cursor.current() is None
                and (self.optimizer is None or self.run.phase == "ready_to_commit"))

    def _domain(self):
        if self.io:
            return self.io[0][1].execution_domain
        if self.run is not None and self.run.phase == "update" and self.run.cursor.current() is None:
            return "cpu"  # Exact final receipt is observed; only host commit preparation remains.
        return "cpu" if self._compute_complete() else self.plan.device

    def _configure_io(self, result_device, owner, *, admitted=False):
        from infernux.compute import _TransferCursor
        if result_device not in (None, "cpu", "gpu"):
            raise ValueError("NN result_device must be 'cpu' or 'gpu'")
        self.result_device = self.plan.device if result_device is None else result_device
        groups = {}
        for name, value in (*enumerate(self.inputs), ("target", self.target)):
            if value is not None and value.device != self.plan.device:
                storage = value._data
                key = _input_transfer_key(value)
                groups.setdefault(key, (storage, []))[1].append(name)
        for storage, names in groups.values():
            # Exact repeated regions share one transfer. Shape remains a fact
            # of each logical input; sharing never packs unrelated fields.
            self.io.append((tuple(names), _TransferCursor(storage, self.plan.device, owner.transfer_chunk_bytes)))
            self.reserved_bytes += storage.nbytes
        self.reserved_bytes += self._result_transfer_bytes()
        if self.io:
            capacity = owner._capacity(None if admitted else self)
            if self.input_bindings is not None:
                capacity -= self.input_bindings.extra_bytes
            peak = max(cursor.prepare_bytes for _, cursor in self.io)
            available = owner.budget.capacity_bytes - capacity + max(0, peak - self._gpu_preparation_bytes())
            for _, cursor in self.io:
                cursor.limit_chunk(available)

    def _adopt_io_input(self, names, cursor):
        from infernux.nn._tensor import Tensor
        target = cursor.target
        for name in names:
            previous = self.target if name == "target" else self.inputs[name]
            value = Tensor._from_buffer(target, previous.shape, requires_grad=previous.requires_grad)
            if name == "target":
                self.target = value
            else:
                self.inputs = (*self.inputs[:name], value, *self.inputs[name + 1:])
            self.io_storage.append(value._data)
            previous._data._close(flush=False)
        cursor.target = None
        target._close(flush=False)
        cursor.close()
        self.io.pop(0)

    def _adopt_io_result(self, index, cursor):
        target = cursor.target
        self.result_storage[index] = target
        self.io_storage.append(target)
        cursor.target = None
        cursor.close()
        self.io.pop(0)

    def _resources(self):
        values = [*(value._data for value in self.inputs or () if not isinstance(value, BufferSource)), *self.state, *_plan_storage(self.plan)]
        private = []
        values.extend(self.io_storage)
        private.extend(self.io_storage)
        native_blocks = list(self.plan.native_blocks)
        io_peak = 0
        for _, cursor in self.io:
            values.extend((cursor.source, cursor.target, cursor.snapshot))
            private.extend((cursor.target, cursor.snapshot))
            native_blocks.extend(cursor.native_blocks)
            if not cursor.readback_ready and not cursor.done and self.packet is None:
                io_peak = max(io_peak, cursor.prepare_bytes)
        if self.run is not None:
            live_group, private_group = self.run.storage_groups()
            values.extend((live_group, *self.run.cursor.carry))
            private.extend((private_group, *self.run.cursor.carry))
        if self.optimizer is not None:
            if self.target is not None and not isinstance(self.target, BufferSource):
                values.append(self.target._data)
            values.extend(self.optimizer._state_values(self.update_spec.state))
            values.extend(gradient._data for _, gradient in self.grad_facts if gradient is not None)
        cold = (self.plan, self.plan._first_outputs or ()) if self.run is None else None
        peak = self._gpu_preparation_bytes() if (self.gpu_executables and self.packet is None
            and self.status == "pending" and not self._compute_complete()) else 0
        private_blocks = _storage_blocks(private)
        reservation = self._reservation(private_blocks)
        return _RequestStorage(values, private_blocks, reservation, cold, max(peak, io_peak), native_blocks)

    def _reservation(self, private_blocks):
        run = self.run
        if run is None or (self.optimizer is not None and run.phase in ("forward", "loss")):
            return self.reserved_bytes
        current = sum(private_blocks.values())
        carry = sum(_storage_blocks(run.cursor.carry).values())
        owner = self._owner()
        scratch = run.cursor.scratch_reservation(owner.budget.range_terms)
        bound = current - carry + max(carry, scratch)
        output = self._result_transfer_bytes() - sum(value.nbytes for value in self.result_storage.values())
        output -= sum(cursor.target.nbytes for name, cursor in self.io
                      if not isinstance(name, tuple) and cursor.target is not None)
        if self.optimizer is None:
            scalar = self.plan.scalar_storage_bytes if run.cursor.current() is not None else 0
            return max(bound + output + scalar, 0)
        if run.phase == "backward":
            parameters = self.plan.root._state
            grad_parameters = self.plan._result_spec(self.output_index).grad_parameters
            candidates = sum(value.nbytes for value, used, (_, old) in zip(
                parameters, grad_parameters, self.grad_facts) if used or (old is not None and not self.clear_grad)) * self.optimizer._candidate_multiplier
            if self.update_spec.max_norm is not None:
                shapes = tuple(value.shape for value, used, (_, old) in zip(
                    parameters, grad_parameters, self.grad_facts) if used or (old is not None and not self.clear_grad))
                candidates += self.optimizer._clip.storage_bytes(shapes, owner.budget.range_terms)
            gradients = sum(_storage_blocks(value._data for _, value in run.backward_bindings.updates).values())
            private_keys = _storage_blocks(self.io_storage)
            input_bytes = sum(size for key, size in _storage_blocks(value._data for value in self.inputs).items() if key in private_keys)
            loss = 0 if run.loss_output is None else run.loss_output.nbytes
            scalar = 4 if self.plan.device == "cpu" else 0
            return max(bound, gradients + candidates + input_bytes + loss + scalar + output)
        scalar = 4 if self.plan.device == "cpu" and run.cursor.current() is not None else 0
        return bound + scalar + output

    def _complete(self):
        return self._compute_complete() and (not self._needs_result_transfer() or self.result_ready)


    def _is_current(self, owner):
        root = self.plan.root
        expected_state = self.state if self.run is None or self.run.published_state is None else self.run.published_state
        valid = (self.plan._is_current()
                 and (self.optimizer is None or root._state is expected_state)
                 and all(not value._data.closed for value in self.inputs or () if not isinstance(value, BufferSource))
                 and all(cursor.is_current() for _, cursor in self.io))
        if self.optimizer is not None:
            from infernux.nn._plan import _grads_current
            facts = self.grad_facts if self.run is None else self.run.grad_facts
            valid = valid and root._optimizer() is self.optimizer and _grads_current(facts)
            if self.run is None or self.run.published_state is None:
                valid = valid and self.optimizer._state is self.update_spec.state
            if valid:
                try:
                    self.optimizer._check_domain()
                except (ValueError, KeyError, TypeError):
                    return False
        return valid

    def _work(self, owner, opportunity):
        if self.io:
            name, cursor = self.io[0]
            before = cursor.completed_bytes
            work, progressed = _advance_transfer(cursor, owner, self)
            adopted = cursor.done
            if adopted:
                if isinstance(name, tuple):
                    self._adopt_io_input(name, cursor)
                else:
                    self._adopt_io_result(name, cursor)
                progressed = True
            if adopted or cursor.completed_bytes != before:
                self.metrics["model_io_actions"] = self.metrics.get("model_io_actions", 0) + 1
            return work, progressed
        if self.result_storage:
            # Price result adoption and publication as separate host actions.
            self.result_ready = True
            return None, False
        progressed = False
        if self.run is None:
            with self.plan.root._lock:
                if not self._is_current(owner):
                    raise RuntimeError("model state changed before forward binding")
                self.run = self.plan._bind_forward(self.inputs, retain_for_backward=self.optimizer is not None,
                                                   state=self.state, managed=bool(self.gpu_executables))
                if self.optimizer is not None:
                    run = self.run
                    run.optimizer, run.target, run.update_spec = self.optimizer, self.target, self.update_spec
                    run.objective = self.objective
                    run.output_index = self.output_index
                    run.clear_grad = self.clear_grad
                    run.grad_facts, run.record_loss = self.grad_facts, self.record_loss
                progressed = True
        phase = self.run.phase
        try:
            operation = self.run._next_operation()
        finally:
            self.phase, self.grad_published = self.run.phase, self.run.grad_published
            if self.optimizer is not None:
                self.grad_facts = self.run.grad_facts
        progressed |= self.run.phase != phase
        if operation is None:
            if self._compute_complete() and self._needs_result_transfer() and not self.result_storage:
                from infernux.compute import _TransferCursor
                for index, _, _ in self._result_transfer_layouts():
                    source = self.run.values[index] if self.optimizer is None else self.run.loss_output
                    self.io.append((index, _TransferCursor(source, self.result_device, owner.transfer_chunk_bytes)))
                peak = max(cursor.prepare_bytes for _, cursor in self.io)
                available = owner.budget.capacity_bytes - owner._capacity() + peak
                for _, cursor in self.io:
                    cursor.limit_chunk(available)
                progressed = True
            return None, progressed
        operation, sliced = _slice_work(self.run.cursor, owner.budget.range_terms)
        progressed |= sliced
        program, params = operation.program, operation.params
        if operation.copy:
            return (None, params, self.run.completed_end, params[0].nbytes), progressed
        if self.gpu_executables:
            program = self.gpu_executables[operation.program, operation.reverse]
            # The local reverse role retains the original primal parameters
            # first; its extra dx/seed bindings are mapped only when sealing.
            count = params[program.artifact.domain_parameter].element_count
        else:
            count = len(params[program.domain_parameter])
        return (program, params, self.run.completed_end, count), progressed

    def _consume_cpu(self):
        self._confirm_ranges()

    def _prepare_cpu(self, owner, work):
        return _prepare_cpu_work_ranges(self, self.run.cursor, owner)

    def _confirm_ranges(self):
        _confirm_work_ranges(self, self.run.cursor)

    def _consume_gpu(self):
        if self.io:
            cursor = self.io[0][1]
            before, end = cursor.completed_bytes, cursor.pending_end
            cursor.consume_execution()
            self.metrics["device_completed_bytes"] = self.metrics.get("device_completed_bytes", 0) + end - before
            return
        if self.run.cursor.current().copy:
            transfer = self.run.cursor.transfer
            before = transfer.completed_bytes
            transfer.consume_execution()
            self.metrics["copy_bytes"] = self.metrics.get("copy_bytes", 0) + transfer.completed_bytes - before
            self.run.cursor.completed_end = transfer.completed_bytes
            if transfer.completed_bytes == transfer.nbytes:
                self.run.cursor.complete()
            return
        self._confirm_ranges()

    def _prepare_gpu(self, owner, work):
        if self.io:
            if _prepare_transfer(self, owner, self.io[0][1], work):
                self.metrics["io_prepared_bytes"] = self.metrics.get("io_prepared_bytes", 0) + self.packet.payload_bytes
                return True
            return False
        program, params, begin, count = work
        if self.run.cursor.current().copy:
            progressed = False
            if self.run.cursor.transfer is None:
                from infernux.compute import _TransferCursor
                source, target = params
                transfer = _TransferCursor(source, target.device, owner.transfer_chunk_bytes)
                transfer.target = target.view()
                self.run.cursor.transfer = transfer
                progressed = True
            transfer = self.run.cursor.transfer
            if _prepare_transfer(self, owner, transfer, transfer.next_range()):
                self.task_end, self.range_count = transfer.pending_end, transfer.nbytes
                progressed = True
            return progressed
        return _prepare_gpu_work_ranges(self, self.run.cursor, self.gpu_executables, owner)

    def _publish(self, owner, opportunity):
        from infernux.nn._plan import _map_result, _result_values
        with self.plan.root._lock:
            if not self._is_current(owner):
                owner._cancel(self, "cancelled", "model state changed before publication")
                return
            if self.optimizer is not None:
                output = self.result_storage["loss"] if self._needs_result_transfer() else self.run.loss_output
                result = None if output is None else _model_result_tensor(output, ())
                try:
                    self.run.published_state = self.run.step_bindings.commit()
                    self.grad_facts = self.run.grad_facts = self.run.step_bindings.facts
                except BaseException:
                    if result is not None:
                        result._data._close(flush=False)
                    raise
                if result is not None:
                    result._data._publish_storage()
                self.run.phase = self.phase = "complete"
                self._publish_result(result, opportunity)
                self.metrics["learning_rate"] = float(self.update_spec.lr)
                return
            outputs = self._output_selection()
            published = {}
            for index in dict.fromkeys(_result_values(outputs)):
                buffer = self.result_storage[index] if self._needs_result_transfer() else self.run.values[index]
                spec = self.plan.result_specs[index]
                tensor = _model_result_tensor(buffer, spec.shape,
                    value_plan=self.plan if buffer.device == self.plan.device else None, value_index=index)
                tensor._data._publish_storage()
                published[index] = tensor
            result = _map_result(outputs, published.__getitem__)
            owner.current_nn = result
        self._publish_result(result, opportunity)

    def _release_private(self):
        if self.status != 'published':
            self._settle_output_sources(None, self.reason)
        for _, cursor in self.io:
            cursor.close()
        self.io.clear()
        from infernux.nn import _primitives as p
        p.retire(self.io_storage, flush=False)
        self.io_storage.clear()
        self.result_storage.clear()
        if self.run is not None:
            self.phase, self.grad_published = self.run.phase, self.run.grad_published
            self.run.retire(flush=False)
        for value in self.inputs or ():
            if not isinstance(value, BufferSource):
                value._data._close(flush=False)
        if self.target is not None and not isinstance(self.target, BufferSource) and not self.target._data.closed:
            self.target._data._close(flush=False)
        self.run = self.inputs = self.state = self.plan = None
        self.target = self.optimizer = self.update_spec = None
        self.grad_facts = ()
        self.gpu_executables = {}
        self.gpu_argument_bytes = 0
        self.ranges = self.execution_costs = ()
        self.service_spans = ()
        self.service_signature = ()

def _plan_storage(plan):
    optimizer = None if plan.root._optimizer is None else plan.root._optimizer()
    graphs = tuple(dict.fromkeys((*plan.root._plans.values(), plan)))
    return (*plan.root._state, *(parameter.grad._data for _, parameter in plan.root._named if parameter.grad is not None),
            *(() if optimizer is None else optimizer._state_values(optimizer._state)),
            *(value for graph in graphs for value in (graph._first_outputs or ())))
