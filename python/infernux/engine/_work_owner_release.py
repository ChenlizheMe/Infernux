from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
from functools import wraps
from itertools import count
import math
from math import isfinite, prod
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

def _admission_cost(function):
    @wraps(function)
    def measured(self, *args, **kwargs):
        self._check_owner()
        from infernux.compute import _command_recording

        started, result = perf_counter_ns(), None
        self._frame.begin_scope()
        depth = getattr(_command_recording, "cost_depth", 0)
        _command_recording.cost_depth = depth + 1
        try:
            result = function(self, *args, **kwargs)
            return result
        finally:
            _command_recording.cost_depth = depth
            self._charge_admission(started, result)
    return measured


class _WorkOwnerReleaseMixin:
    @_admission_cost
    def release_model_save(self, model, optimizer, path, *, window_opportunities, finish_within_ms=None):
        from infernux.engine.model_persistence import ModelSaveRequest

        facts = self._accept(window_opportunities, finish_within_ms=finish_within_ms)
        request = ModelSaveRequest.create(self, facts, model, optimizer, path)
        try:
            return self._admit(request)
        except BaseException:
            request._release_input_bindings()
            request._release_private()
            raise

    @_admission_cost
    def release_model_load(self, path, *, device, kind, programs, window_opportunities, finish_within_ms=None):
        from infernux.engine.model_persistence import ModelLoadRequest

        facts = self._accept(window_opportunities, finish_within_ms=finish_within_ms)
        request = ModelLoadRequest.create(self, facts, path, device, kind, programs)
        try:
            return self._admit(request)
        except BaseException:
            request._release_private()
            raise

    @_admission_cost
    def release_buffer_capture(self, layouts, sample, *, kind, window_opportunities, finish_within_ms):
        facts = self._accept(window_opportunities, finish_within_ms=finish_within_ms)
        rows = sum(shape[0] for shape, _ in layouts)
        nbytes = sum(prod(shape) * np.dtype(dtype).itemsize for shape, dtype in layouts)
        if (rows > self.budget.snapshot_rows or nbytes > self.budget.snapshot_bytes
                or rows * self.budget.snapshot_ns_per_row >= self._max_background_credit()):
            raise ValueError("scene capture exceeds the atomic snapshot budget")
        request = _BufferCaptureRequest(**facts, layouts=layouts, sample=sample, rows=rows, reserved_bytes=nbytes,
                                        service_key=("buffer-capture", kind, layouts))
        return self._admit(request)

    @_admission_cost
    def release_transfer(self, source, *, device, window_opportunities, finish_within_ms=None):
        from infernux.nn._tensor import Tensor, as_tensor

        facts = self._accept(window_opportunities, finish_within_ms=finish_within_ms)
        tb_cls = getattr(_Infernux, "_TensorBuffer", None)
        if tb_cls is not None and isinstance(source, tb_cls):
            source = as_tensor(source)
        temp_buffer_view = None
        if isinstance(source, Tensor):
            temp_buffer_view = source.as_buffer(shape=source.shape or (1,), writable=False)
            source = temp_buffer_view
        try:
            if not isinstance(source, (compute.Buffer, BufferSource)):
                raise TypeError("transfer requires an inx.buffer, Tensor, or TensorBuffer source")
            if device not in {"cpu", "gpu"}:
                raise ValueError("transfer device must be 'cpu' or 'gpu'")
            if compute._explicit_recording_depth():
                raise RuntimeError("managed transfers cannot release inside compute.recording")
            if isinstance(source, compute.Buffer):
                source = compute._pending_managed_source(source) or source
            if isinstance(source, BufferSource):
                from .input_binding import InputBindings
                source_storage, target_storage = source.device, device
                chunk = compute._transfer_chunk_bytes(self.transfer_chunk_bytes, source.dtype.itemsize)
                request = TransferRequest(**facts, cursor=None, destination=device,
                    reserved_bytes=source.nbytes,
                    input_bindings=InputBindings(self, {'source': source}))
                try:
                    available = self.budget.capacity_bytes - self._capacity(request)
                    if available < 0:
                        raise ValueError("transfer source and destination exceed numerical capacity")
                    extent = min(source.nbytes, chunk)
                    fitted = compute._fit_transfer_chunk(extent, source.dtype.itemsize, available,
                                                         source_storage, target_storage)
                    if extent and not fitted:
                        raise ValueError("transfer preparation cannot fit one element in numerical capacity")
                    request.chunk_bytes = fitted or chunk
                    request.input_bindings.extra_bytes = compute._transfer_prepare_bytes(fitted, source_storage,
                                                                                       target_storage)
                    return self._admit(request)
                except BaseException:
                    request._release_input_bindings()
                    raise
            source._require_open()
            if source._array is not None and source.nbytes > self.budget.snapshot_bytes:
                raise ValueError("CPU source capture exceeds the atomic snapshot_bytes limit")
            cursor = compute._TransferCursor(source, device, self.transfer_chunk_bytes)
            request = TransferRequest(**facts, cursor=cursor, host=cursor.host, reserved_bytes=cursor.reserved_bytes)
            try:
                peak = self._capacity(request)
                available = self.budget.capacity_bytes - peak + cursor.prepare_bytes
                if available < 0:
                    raise ValueError("transfer source, snapshot and destination exceed numerical capacity")
                cursor.limit_chunk(available)
                peak = self._capacity(request)
                started = perf_counter_ns()
                cursor.capture_source(self._frame)
                request.metrics["snapshot_ns"] = perf_counter_ns() - started
                request.metrics["snapshot_bytes"] = 0 if cursor.snapshot is None else source.nbytes
                self._admit(request)
                request.metrics["payload_peak_bytes"] = max(peak, request.metrics["payload_peak_bytes"])
                return request
            except BaseException:
                request._release_private()
                request.host = None
                raise
        finally:
            if temp_buffer_view is not None and not temp_buffer_view.closed:
                temp_buffer_view._close(flush=False)

    def _gpu_admission(self, entries, sources):
        """Validate the frozen role closure and already accepted source values."""
        if compute._explicit_recording_depth():
            raise RuntimeError("managed GPU requests cannot release inside compute.recording")
        for value in sources:
            value._require_open()
        host = getattr(self._engine(), "_infernux_compute_host", None)
        if host is not None:
            compute._flush_coalesced(host)
        if (not entries or host is None
                or any(value.device != "gpu" or int(value._host.identity) != int(host.identity) for value in sources)
                or any(entry.artifact is None or entry.host is None or not entry.tasks
                       or int(entry.host.identity) != int(host.identity) for entry in entries.values())):
            raise RuntimeError("cold prepare with the active host before releasing GPU work")
        for entry in entries.values():
            contract = entry.artifact.continuation
            if contract.cost_source != "authored_scalar_slang":
                continue
            if contract.operation_cost <= 0:
                raise NotImplementedError("managed SlangUnary requires acyclic device code with a bounded cost contract")
            if contract.operation_cost > self.budget.range_terms:
                raise compute.ComputeCapabilityError("managed SlangUnary exceeds the per-row range_terms limit")
        if any(int(value._native.last_write_serial) == 0 or not value._native.has_initialized_range(
                value._byte_offset, value.nbytes) for value in sources):
            raise ValueError("GPU inputs, parameters and gradients require an accepted producer for their complete logical range")
        return max(3 * int(entry.artifact.argument_layout["size"]) for entry in entries.values())

    @_admission_cost
    def release_kernel(self, prepared, params, *, window_opportunities, finish_within_ms=None):
        from .kernel_continuation import KernelRequest
        facts = self._accept(window_opportunities, finish_within_ms=finish_within_ms)
        prepared._validate(params, allow_sources=True)
        inputs = list(params)
        for index in prepared.reads:
            value = inputs[index]
            if index not in prepared.writes and isinstance(value, compute.Buffer):
                inputs[index] = compute._pending_managed_source(value) or value
        request = KernelRequest.create(self, facts, prepared, tuple(inputs))
        try:
            if self._capacity(request) > self.budget.capacity_bytes:
                raise ValueError("kernel inputs, outputs and preparation exceed numerical capacity")
            request.freeze(self)
            return self._admit(request)
        except BaseException:
            request._release_input_bindings()
            request._release_private()
            raise

    @_admission_cost
    def release_nn(self, model, x, *, window_opportunities, result_device=None):
        return self._release_model(self._accept(window_opportunities), model, (x,),
                                   result_device=result_device)

    @_admission_cost
    def release_program(self, prepared, arguments, *, window_opportunities, result_device=None, finish_within_ms=None):
        from infernux.nn._plan import _map_result
        from infernux.nn._tensor import Tensor
        facts = self._accept(window_opportunities, finish_within_ms=finish_within_ms)
        inputs = tuple(arguments[name] for name in prepared.inputs)
        target = None if prepared.target is None else arguments[prepared.target]
        if isinstance(target, Tensor) and prepared.detach_target:
            target = target.detach()
        outputs = (_map_result(prepared.predictions, lambda value: value.index)
                   if prepared.predictions is not None else None)
        return self._release_model(facts, prepared.model, inputs, optimizer=prepared.optimizer, target=target,
            record_loss=prepared.record_loss, result_device=result_device, objective=prepared.objective,
            clear_grad=prepared.clear_grad, max_norm=prepared.max_norm, outputs=outputs,
            output_index=prepared.output_index)

    def _training_writer(self, root):
        target_roots = (root, *root._member_roots)
        for request in self.requests:
            if any(request._model_access(r) == "train" for r in target_roots):
                return request
            if getattr(request, "optimizer", None) is not None and getattr(request, "plan", None) is not None:
                req_roots = (request.plan.root, *request.plan.root._member_roots)
                if any(rr is tr for rr in req_roots for tr in target_roots):
                    return request
        return None

    def _training_available(self, root):
        target_roots = (root, *root._member_roots)
        for request in self.requests:
            if any(request._model_access(r) is not None for r in target_roots):
                return False
            if getattr(request, "optimizer", None) is not None and getattr(request, "plan", None) is not None:
                req_roots = (request.plan.root, *request.plan.root._member_roots)
                if any(rr is tr for rr in req_roots for tr in target_roots):
                    return False
        return True

    @_admission_cost
    def release_training(self, model, x, target, optimizer, *, window_opportunities,
                         record_loss=False, result_device=None, objective="mse", clear_grad=False):
        facts = self._accept(window_opportunities)
        from infernux.nn.optim import Optimizer
        if (type(record_loss) is not bool or type(clear_grad) is not bool
                or not isinstance(optimizer, Optimizer) or not optimizer._matches_model(model)):
            raise TypeError("training requires one model/optimizer and a Tensor input")
        return self._release_model(facts, model, (x,), optimizer=optimizer, target=target,
                                   record_loss=record_loss, result_device=result_device, objective=objective, clear_grad=clear_grad)

    def _release_model(self, facts, model, inputs, *, optimizer=None, target=None,
                       record_loss=False, result_device=None, objective="mse", clear_grad=False,
                       max_norm=None, outputs=None, output_index=None):
        from infernux.nn._tensor import Tensor, Parameter, _check_storage, _managed_input
        from infernux.nn._plan import _grad_facts
        from infernux.nn._plan import _objective, _objective_facts, _check_target_layout
        objective = _objective(objective, target)
        from infernux.nn._primitives import program_family
        from infernux.nn.modules import Module
        inputs = tuple(_managed_input(value) for value in inputs)
        target = _managed_input(target)
        if (not isinstance(model, Module) or not inputs
                or any(not isinstance(x, (Tensor, BufferSource)) or isinstance(x, Parameter) for x in inputs)):
            raise TypeError("NN work requires a Module and Tensor values")
        if result_device not in (None, "cpu", "gpu"):
            raise ValueError("NN result_device must be 'cpu' or 'gpu'")
        root = model._bind()
        with root._lock:
            prepared = model._plan
            plan = None if prepared is None else model._prepared_plan(inputs, prepared.device)
            if root._dirty or plan is None:
                raise ValueError("prepare a clean model before release")
            if any(isinstance(x, Tensor) and (x._run is not None or x._loss is not None) for x in inputs):
                raise ValueError("NN work requires a matching leaf/detached input")
            training = optimizer is not None
            if training and not optimizer._matches_model(root):
                raise ValueError("training optimizer does not match the prepared model domain")
            grads = () if not training else _grad_facts(optimizer._params)
            if training:
                result = plan._result_spec(output_index)
                output_index = result.index
                _objective_facts(objective, result.shape)
                if not self._training_available(root):
                    raise RuntimeError("one model permits one outstanding training writer or pending snapshot")
                if result.input_grad or not any(result.grad_parameters):
                    raise ValueError("managed training requires parameter gradients only")
                optimizer._check_domain()
                _check_target_layout(target, objective, result.shape, allow_source=True)
                if target is not None:
                    if target.requires_grad or isinstance(target, Tensor) and (target._run is not None or target._loss is not None):
                        raise ValueError("loss targets must be non-differentiable leaf/detached Tensors")
                    if isinstance(target, Tensor):
                        _check_storage((target._data,))
            for x in inputs:
                if isinstance(x, Tensor):
                    _check_storage((x._data,))

            def pending_source(value):
                if isinstance(value, Tensor):
                    pending = compute._pending_managed_source(value._data, shape=value.shape,
                                                              requires_grad=value.requires_grad)
                    if pending is not None:
                        return pending
                return value

            inputs = tuple(pending_source(value) for value in inputs)
            target = pending_source(target)
            mathematical_sources = (*root._state, *(value._data for _, value in grads if value is not None))
            if mathematical_sources:
                _check_storage(mathematical_sources)
                if mathematical_sources[0].device != plan.device:
                    raise ValueError("model parameters and gradients must use the prepared device")
            entries, gpu_peak = {}, 0
            if plan.device == "cpu":
                if training:
                    if (plan.backward_operations is None or optimizer._update is None
                            or (objective, "gradient", result.shape) not in plan.loss_programs
                            or (record_loss and (objective, "value", result.shape) not in plan.loss_programs)):
                        raise RuntimeError("call optimizer._prepare_training before releasing CPU training")
                    programs = (*plan._training_programs(record_loss, objective, output_index=output_index),
                                *optimizer._update_programs)
                    preparation = "optimizer._prepare_training"
                else:
                    programs = tuple(op[0] for op in plan.operations)
                    preparation = "model.prepare"
                if any(program._c_entry is None for declaration in programs for program in program_family(declaration)):
                    raise RuntimeError(f"call {preparation} before releasing CPU work")
            elif training:
                entries = optimizer._gpu_training_entries(plan, record_loss=record_loss, objective=objective,
                                                          output_index=output_index, root=root)
            else:
                entries = plan._gpu_forward_executables
                if entries is None or any(entry.artifact is None for entry in entries.values()):
                    plan._prepare_gpu_forward()
                    entries = plan._gpu_forward_executables
            if entries:
                gpu_sources = (*(x._data for x in inputs if isinstance(x, Tensor)),
                               *((target._data,) if isinstance(target, Tensor) else ()), *mathematical_sources)
                gpu_peak = self._gpu_admission(entries, tuple(value for value in gpu_sources if value.device == "gpu"))
            needs_gpu = (plan.device == "gpu" or any(x.device == "gpu" for x in inputs) or result_device == "gpu"
                         or (target is not None and target.device == "gpu"))
            host = compute._native_compute_host() if needs_gpu else None
            shared = tuple(x for x in (*inputs, *((target,) if target is not None else ()))
                           if isinstance(x, Tensor) and x.device == 'cpu' and x._shared_input)
            def capture_key(value):
                array = value._data._array
                return array.ctypes.data, array.nbytes, array.dtype.str
            snapshot_bytes = sum(value._data.nbytes for value in {capture_key(x): x for x in shared}.values())
            if snapshot_bytes > self.budget.snapshot_bytes:
                raise ValueError("CPU NN source capture exceeds the atomic snapshot_bytes limit")
            if snapshot_bytes and self._capacity() + snapshot_bytes > self.budget.capacity_bytes:
                raise ValueError("CPU NN source capture exceeds common numerical capacity")
            snapshots = {}
            def capture(value):
                if isinstance(value, BufferSource):
                    return value
                if value.device == 'gpu':
                    return compute._freeze_gpu_buffer(value._data)
                if not value._shared_input:
                    return value._data
                key = capture_key(value)
                if key not in snapshots:
                    snapshots[key] = compute._freeze_cpu_buffer(value._data, self._frame)
                return snapshots[key].view(readonly=True)
            frozen_inputs, frozen_target, request = [], None, None
            try:
                for x in inputs:
                    storage = capture(x)
                    try:
                        frozen_inputs.append(x if isinstance(x, BufferSource) else
                                             Tensor._from_buffer(storage, x.shape, requires_grad=x.requires_grad))
                    finally:
                        if isinstance(storage, Buffer) and storage is not x._data:
                            storage._close(flush=False)
                if target is not None:
                    storage = capture(target)
                    try:
                        frozen_target = target if isinstance(target, BufferSource) else Tensor._from_buffer(storage, target.shape)
                    finally:
                        if isinstance(storage, Buffer) and storage is not target._data:
                            storage._close(flush=False)
                reserve = (plan._training_storage_bytes(grads, record_loss, self.budget.range_terms, optimizer,
                                                        objective, clear_grad, max_norm, output_index=output_index) if training else
                           plan.activation_bytes + plan.scalar_storage_bytes
                           + plan._inner_storage_bytes(self.budget.range_terms))
                request = NnRequest(**facts, plan=plan, state=root._state, parameter_version=root.parameter_version, inputs=tuple(frozen_inputs),
                    optimizer=optimizer, target=frozen_target, update_spec=None if not training else optimizer._step_spec(max_norm),
                    grad_facts=grads, record_loss=record_loss, objective=objective, clear_grad=clear_grad, reserved_bytes=reserve,
                    gpu_executables=entries, gpu_argument_bytes=gpu_peak, host=host,
                    outputs=outputs, output_index=output_index)
                pending = {name: value for name, value in (*enumerate(request.inputs), ('target', request.target))
                           if isinstance(value, BufferSource)}
                if pending:
                    from .input_binding import InputBindings
                    request.result_device = plan.device if result_device is None else result_device
                    io_groups = {_input_transfer_key(value): value for value in (*request.inputs, request.target)
                                 if value is not None and value.device != plan.device}
                    io_bytes = sum(value.nbytes if isinstance(value, BufferSource) else value._data.nbytes
                                   for value in io_groups.values())
                    io_bytes += request._result_transfer_bytes()
                    request.input_bindings = InputBindings(self, pending, extra_bytes=io_bytes)
                else:
                    request._configure_io(result_device, self)
                request.metrics['snapshot_bytes'] = snapshot_bytes
                return self._admit(request)
            except BaseException:
                if request is not None:
                    request._release_input_bindings()
                    request._release_private()
                else:
                    for value in (*frozen_inputs, frozen_target):
                        if isinstance(value, Tensor):
                            value._data._close(flush=False)
                raise
            finally:
                for storage in snapshots.values():
                    storage._close(flush=False)
