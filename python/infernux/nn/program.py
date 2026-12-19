"""Capture a Python training or inference recipe into one static Plan."""

from __future__ import annotations

from contextlib import ExitStack
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import update_wrapper
import inspect
import math
import threading
from typing import Protocol
import weakref

from infernux.compute_source import BufferSource
from infernux.engine.cpu_continuation import CpuWorkBudget as Budget

from . import _primitives as p
from ._grad import _enabled, is_grad_enabled
from ._plan import (
    Plan,
    _Capture as _PlanCapture,
    _CrossEntropy,
    _Definition,
    _Layer,
    _Symbol,
    _capture as _plan_capture_var,
    _map_result,
    _objective_facts,
    _result_values,
    _target_layout,
)
from ._tensor import Parameter, Tensor, _empty, _managed_input, _to_device_batch

_capture_program = ContextVar("infernux_nn_program", default=None)


@dataclass(frozen=True)
class _Prediction:
    index: int
    detached: bool


def _discover_program_models(function) -> tuple:
    """Find model locks held while invoking a synchronous recipe."""
    from .modules import Module
    from .optim import Optimizer

    seen_ids: set[int] = set()
    models = []

    def _visit(obj):
        oid = id(obj)
        if oid in seen_ids:
            return
        if isinstance(obj, Module):
            seen_ids.add(oid)
            root = obj._bind()
            if all(r is not root for r in models):
                models.append(root)
        elif isinstance(obj, Optimizer):
            seen_ids.add(oid)
            for root_cand in getattr(obj, "_roots", ()):
                if isinstance(root_cand, Module):
                    root = root_cand._bind()
                    if all(r is not root for r in models):
                        models.append(root)
            if getattr(obj, "_root", None) is not None and isinstance(obj._root, Module):
                root = obj._root._bind()
                if all(r is not root for r in models):
                    models.append(root)
        elif isinstance(obj, (list, tuple)):
            seen_ids.add(oid)
            for item in obj:
                _visit(item)
        elif isinstance(obj, dict) and len(obj) <= 64:
            seen_ids.add(oid)
            for item in obj.values():
                _visit(item)

    if getattr(function, "__closure__", None):
        for cell in function.__closure__:
            try:
                obj = cell.cell_contents
            except ValueError:
                continue
            _visit(obj)
    code = getattr(function, "__code__", None)
    f_globals = getattr(function, "__globals__", None)
    if code is not None and isinstance(f_globals, dict):
        for name in code.co_names:
            if name in f_globals:
                _visit(f_globals[name])
    return tuple(models)


class _MultiModelRootCoordinator:
    """Use a stable lock order when a synchronous recipe touches several models."""

    def __init__(self, models: tuple) -> None:
        self._models = models
        self._fallback_lock = threading.RLock()

    def lock_all(self) -> ExitStack:
        stack = ExitStack()
        if not self._models:
            stack.enter_context(self._fallback_lock)
            return stack
        for m in sorted(self._models, key=id):
            stack.enter_context(m._lock)
        return stack


class _CoordinatorOwner(Protocol):
    _coordinator: _MultiModelRootCoordinator


class _CompositeLock:
    """Reentrant context-manager lock delegating to _MultiModelRootCoordinator in deterministic ID order."""

    def __init__(self, owner: _CoordinatorOwner) -> None:
        self._owner = owner
        self._local = threading.local()

    def __enter__(self):
        stacks = getattr(self._local, "stacks", None)
        if stacks is None:
            stacks = self._local.stacks = []
        stack = self._owner._coordinator.lock_all()
        stack.__enter__()
        stacks.append(stack)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        stacks = getattr(self._local, "stacks", None)
        if stacks:
            stack = stacks.pop()
            return stack.__exit__(exc_type, exc_val, exc_tb)
        return False


def _build_composite_module_cls():
    from .modules import Module

    class _CompositeProgramModule(Module):
        """Synthetic non-mutating composite root over one or more bound Module roots."""

        def __init__(self, device: str, initial_roots: tuple = ()) -> None:
            super().__init__()
            # Remove base instance attributes that are replaced by dynamic composite properties.
            self.__dict__.pop("_state", None)
            self.__dict__.pop("_dirty", None)
            self.__dict__.pop("_named_buffers_bound", None)
            self.__dict__.pop("_buffer_state", None)

            object.__setattr__(self, "_root_owner", self)
            object.__setattr__(self, "_captured_device", device)
            object.__setattr__(self, "_parameterless_device", device)
            object.__setattr__(self, "_member_roots", ())
            object.__setattr__(self, "_captured_training_modes", ())
            object.__setattr__(self, "_coordinator", _MultiModelRootCoordinator(()))
            object.__setattr__(self, "_lock", _CompositeLock(self))
            object.__setattr__(self, "_named", ())
            object.__setattr__(self, "_param_locations", ())
            object.__setattr__(self, "_identity_single_root", False)
            object.__setattr__(self, "_own_dirty", False)
            object.__setattr__(self, "_active_capture", None)

            object.__setattr__(self, "_cached_member_state_ids", None)
            object.__setattr__(self, "_cached_member_state_refs", None)
            object.__setattr__(self, "_cached_composite_state", None)

            object.__setattr__(self, "_cached_member_buf_ids", None)
            object.__setattr__(self, "_cached_member_buf_refs", None)
            object.__setattr__(self, "_cached_named_buffers", ())
            object.__setattr__(self, "_cached_buffer_state", ())

            for r in initial_roots:
                self._register_member_root(r)

        def _register_member_root(self, root: Module) -> int:
            root = root._bind()
            for idx, existing in enumerate(self._member_roots):
                if existing is root:
                    return idx
            if root._has_eager_submodules(device=self._captured_device):
                raise NotImplementedError("compiled programs cannot capture an eager-only module")
            for _, prm in root._named:
                if prm.device != self._captured_device:
                    raise ValueError("program parameters must share a device")
            for _, buf in getattr(root, "_named_buffers_bound", ()):
                if buf.device != self._captured_device:
                    raise ValueError("program buffers must share a device")
            ri = len(self._member_roots)
            new_roots = (*self._member_roots, root)
            if ri == 0:
                object.__setattr__(self, "training", bool(root.training))
            object.__setattr__(self, "_member_roots", new_roots)
            object.__setattr__(self, "_captured_training_modes", (*self._captured_training_modes, bool(root.training)))
            object.__setattr__(self, "_coordinator", _MultiModelRootCoordinator(new_roots))

            new_locs = list(self._param_locations)
            new_named = list(self._named)
            active_cap = self._active_capture
            base_buf_offset = sum(len(getattr(r, "_named_buffers_bound", ())) for r in new_roots[:-1])

            for slot, (pname, prm) in enumerate(root._named):
                comp_slot = len(new_named)
                new_locs.append((ri, slot))
                new_named.append((f"m{ri}.{pname}", prm))
                if active_cap is not None:
                    active_cap.slots[id(prm)] = comp_slot
                    d_key = id(prm._data._native) if prm._data._native is not None else id(prm._data)
                    active_cap._data_to_param_slot[d_key] = comp_slot

            if active_cap is not None:
                for b_off, (_, buf) in enumerate(getattr(root, "_named_buffers_bound", ())):
                    active_cap.buffer_slots[id(buf)] = base_buf_offset + b_off

            object.__setattr__(self, "_param_locations", tuple(new_locs))
            object.__setattr__(self, "_named", tuple(new_named))
            object.__setattr__(
                self,
                "_identity_single_root",
                len(new_roots) == 1 and tuple(new_locs) == tuple((0, i) for i in range(len(new_named))),
            )
            object.__setattr__(self, "_cached_member_state_ids", None)
            object.__setattr__(self, "_cached_member_buf_ids", None)
            return ri

        def _admit_module_in_capture(self, module: Module) -> bool:
            root = module._bind()
            self._register_member_root(root)
            return True

        def _align_to_optimizer(self, optimizer, layers: tuple[_Layer, ...]) -> tuple[_Layer, ...]:
            """Reorder _named / _param_locations to match optimizer._params 1-to-1 and remap layer parameter slots."""
            if not optimizer._is_full_root_domain or optimizer._uses_general_step:
                raise NotImplementedError("a compiled program requires an optimizer over complete model roots")
            called_set = {id(r) for r in self._member_roots}
            opt_set = {id(r) for r in optimizer._roots}
            if not called_set.issubset(opt_set):
                raise ValueError("the optimizer must cover every model used by the training recipe")
            for r in optimizer._roots:
                self._register_member_root(r)
            if {id(r) for r in self._member_roots} != opt_set:
                raise ValueError("optimizer roots differ from the captured model roots")

            old_slot_by_pid = {id(prm): idx for idx, (_, prm) in enumerate(self._named)}
            if len(old_slot_by_pid) != len(optimizer._params) or any(id(p_opt) not in old_slot_by_pid for p_opt in optimizer._params):
                raise ValueError("optimizer parameters differ from the captured parameters")

            root_idx_by_id = {id(r): ri for ri, r in enumerate(self._member_roots)}
            new_locs = []
            new_named = []
            old_to_new: dict[int, int] = {}
            for new_idx, p_opt in enumerate(optimizer._params):
                old_idx = old_slot_by_pid[id(p_opt)]
                old_to_new[old_idx] = new_idx
                ri = root_idx_by_id[id(p_opt._owner)]
                slot = p_opt._slot
                orig_name = self._member_roots[ri]._named[slot][0]
                new_locs.append((ri, slot))
                new_named.append((f"m{ri}.{orig_name}", p_opt))

            object.__setattr__(self, "_param_locations", tuple(new_locs))
            object.__setattr__(self, "_named", tuple(new_named))
            object.__setattr__(
                self,
                "_identity_single_root",
                len(self._member_roots) == 1 and tuple(new_locs) == tuple((0, i) for i in range(len(new_named))),
            )
            object.__setattr__(self, "_cached_member_state_ids", None)
            object.__setattr__(self, "_optimizer", weakref.ref(optimizer))

            if all(k == v for k, v in old_to_new.items()):
                return layers

            remapped = []
            for lyr in layers:
                w_new = None if lyr.weight is None else old_to_new[lyr.weight]
                b_new = None if lyr.bias is None else old_to_new[lyr.bias]
                if w_new != lyr.weight or b_new != lyr.bias:
                    remapped.append(replace(lyr, weight=w_new, bias=b_new))
                else:
                    remapped.append(lyr)
            return tuple(remapped)

        def _bind(self):
            for r in self._member_roots:
                r._bind()
            return self

        @property
        def _dirty(self) -> bool:
            if self._own_dirty:
                return True
            for r, mode in zip(self._member_roots, self._captured_training_modes):
                if r._dirty or r._state is None or bool(r.training) != mode:
                    return True
                if r._state and r._state[0].device != self._captured_device:
                    return True
            return False

        @_dirty.setter
        def _dirty(self, value: bool) -> None:
            object.__setattr__(self, "_own_dirty", bool(value))

        @property
        def parameter_version(self) -> int:
            return sum(r.parameter_version for r in self._member_roots)

        @property
        def _state(self) -> tuple:
            if not self._member_roots:
                return ()
            if self._identity_single_root:
                return self._member_roots[0]._state
            member_states = tuple(r._state for r in self._member_roots)
            state_ids = tuple(id(s) for s in member_states)
            if state_ids == self._cached_member_state_ids and self._cached_composite_state is not None:
                return self._cached_composite_state
            st = tuple(member_states[ri][slot] for ri, slot in self._param_locations)
            object.__setattr__(self, "_cached_member_state_refs", member_states)
            object.__setattr__(self, "_cached_member_state_ids", state_ids)
            object.__setattr__(self, "_cached_composite_state", st)
            return st

        @_state.setter
        def _state(self, _value) -> None:
            object.__setattr__(self, "_cached_member_state_ids", None)

        def _refresh_buffer_cache(self) -> None:
            for r in self._member_roots:
                r._refresh_bound_buffers()
            buf_states = tuple(getattr(r, "_buffer_state", ()) for r in self._member_roots)
            buf_ids = tuple(id(bs) for bs in buf_states)
            if buf_ids == self._cached_member_buf_ids:
                return
            named_b = tuple(
                (f"m{ri}.{bname}", buf)
                for ri, r in enumerate(self._member_roots)
                for bname, buf in getattr(r, "_named_buffers_bound", ())
            )
            flat_b = tuple(b for bs in buf_states for b in bs)
            object.__setattr__(self, "_cached_member_buf_refs", buf_states)
            object.__setattr__(self, "_cached_member_buf_ids", buf_ids)
            object.__setattr__(self, "_cached_named_buffers", named_b)
            object.__setattr__(self, "_cached_buffer_state", flat_b)

        @property
        def _named_buffers_bound(self) -> tuple:
            self._refresh_buffer_cache()
            return self._cached_named_buffers

        @_named_buffers_bound.setter
        def _named_buffers_bound(self, _value) -> None:
            object.__setattr__(self, "_cached_member_buf_ids", None)

        @property
        def _buffer_state(self) -> tuple:
            self._refresh_buffer_cache()
            return self._cached_buffer_state

        @_buffer_state.setter
        def _buffer_state(self, _value) -> None:
            object.__setattr__(self, "_cached_member_buf_ids", None)

        def named_parameters(self, prefix="", recurse=True, remove_duplicate=True):
            return iter(((prefix + "." if prefix else "") + name, prm) for name, prm in self._named)

        def parameters(self, recurse=True):
            return (prm for _, prm in self._named)

        def __call__(self, *inputs):
            with self._lock:
                plan = self._prepared_plan(inputs)
                if plan is None:
                    raise RuntimeError("composite program Plan is not prepared for these inputs")
                self._plan = plan
                return plan.forward(inputs)

        def prepare(self, *example_inputs, **example_kwargs):
            if example_kwargs:
                raise TypeError("composite program root prepare accepts positional Tensor inputs")
            with self._lock:
                plan = self._prepared_plan(example_inputs)
                if plan is None:
                    raise RuntimeError("composite program Plan is not prepared for these inputs")
                plan._warm_forward(example_inputs)
                self._plan = plan
            return self

    return _CompositeProgramModule


_CompositeProgramModuleCls = None


def _get_composite_module_cls():
    global _CompositeProgramModuleCls
    if _CompositeProgramModuleCls is None:
        _CompositeProgramModuleCls = _build_composite_module_cls()
    return _CompositeProgramModuleCls


class _ProgramSymbol(_Symbol):
    """A dataflow value that can mark the recipe's training objective."""

    def __init__(
        self,
        shape,
        device,
        capture,
        index,
        requires_grad=False,
        dtype="float32",
        *,
        prog_capture=None,
        argument=None,
        kind="computed",
        detached=False,
        deferred_loss=None,
    ):
        _Symbol.__init__(self, shape, device, capture, index, requires_grad, dtype)
        self.prog_capture = prog_capture
        self.argument = argument
        self.kind = kind
        self.detached = detached
        self.detached_from = None
        self._deferred_loss = deferred_loss

    def detach(self):
        sym = self.capture.detach(self)
        sym.detached = True
        sym.argument = self.argument
        sym.kind = self.kind
        sym._deferred_loss = self._deferred_loss
        sym.detached_from = self
        return sym

    def backward(self):
        if self.prog_capture is None:
            raise RuntimeError("backward requires an active program capture")
        self.prog_capture.backward(self)

    def item(self):
        raise TypeError("compiled programs cannot read Tensor values in Python; use a plain function for data-dependent control flow")

    def numpy(self, *args, **kwargs):
        raise TypeError("compiled programs cannot convert Tensor values to NumPy during capture")

    def tolist(self):
        raise TypeError("compiled programs cannot convert Tensor values to lists during capture")

    def __bool__(self):
        raise TypeError("Tensor values cannot control a compiled program's Python branches")


class _CompositeCapture(_PlanCapture):
    """_PlanCapture subclass producing _ProgramSymbol nodes and supporting input-pruned finish."""

    def __init__(self, root, inputs, arg_names: tuple[str, ...], prog_capture: "_CompositeProgramCapture"):
        self.prog_capture = prog_capture
        self.arg_names = arg_names
        super().__init__(root, inputs)
        self.inputs = tuple(
            _ProgramSymbol(
                value.shape,
                self.device,
                self,
                index,
                value.requires_grad,
                value.dtype,
                prog_capture=prog_capture,
                argument=arg_names[index],
                kind="input",
                detached=False,
            )
            for index, value in enumerate(inputs)
        )
        object.__setattr__(root, "_active_capture", self)

    def _append(self, values, layer):
        sym = super()._append(values, layer)
        if isinstance(sym, _ProgramSymbol):
            return sym
        return _ProgramSymbol(
            sym.shape,
            sym.device,
            self,
            sym.index,
            sym.requires_grad,
            sym.dtype,
            prog_capture=self.prog_capture,
            kind="computed",
            detached=not sym.requires_grad and not is_grad_enabled(),
        )

    def finish_pruned(self, output):
        count = len(self.inputs)
        input_results = {}

        def graph_value(value):
            if not isinstance(value, _Symbol) or value.capture is not self:
                raise TypeError("compiled programs must return captured Tensor values")
            if value.index < count:
                if value.index not in input_results:
                    input_results[value.index] = self.reshape(value, value.shape).index
                return input_results[value.index]
            return value.index

        result = _map_result(output, graph_value)
        if not _result_values(result):
            raise ValueError("a program must produce at least one Tensor output")
        needed = set(_result_values(result))
        for index in reversed(range(len(self.layers))):
            if index + count in needed:
                needed.update(self.layers[index].inputs)
        used_input_indices = tuple(i for i in range(count) if i in needed)
        if not used_input_indices:
            used_input_indices = (0,)
        new_count = len(used_input_indices)
        remap = {old_i: new_i for new_i, old_i in enumerate(used_input_indices)}
        layers = []
        for index, layer in enumerate(self.layers):
            if index + count in needed:
                layers.append(replace(layer, inputs=tuple(remap[value] for value in layer.inputs)))
                remap[index + count] = new_count + len(layers) - 1
        return used_input_indices, tuple(layers), _map_result(result, remap.__getitem__), tuple(self.inline_constants)


@dataclass(frozen=True)
class _IndexedLoss:
    program: _CompositeProgramCapture
    prediction: _ProgramSymbol
    target: _ProgramSymbol
    objective: _CrossEntropy
    source: _IndexedLoss | None = None

    @property
    def detached(self):
        return self.source is not None

    @property
    def requires_grad(self):
        return self.prediction.requires_grad and not self.detached

    def backward(self):
        self.program.backward(self)

    def detach(self):
        return self if self.detached else replace(self, source=self)


class _CompositeProgramCapture:
    """Program-level capture coordinator tracing multi-model / multi-loss DAGs into one compiled Plan."""

    def __init__(self, composite_root, arg_names: tuple[str, ...], sample_inputs: tuple[Tensor, ...]):
        self.composite_root = composite_root
        self.arg_names = arg_names
        self.sample_inputs = sample_inputs
        self.samples: list[Tensor] = []
        self.plan_capture = _CompositeCapture(composite_root, sample_inputs, arg_names, self)
        self.optimizer = None
        self.clear_grad = False
        self.max_norm: float | None = None
        self.clipped_param_ids: set[int] | None = None
        self.backward_symbol: _ProgramSymbol | _IndexedLoss | None = None
        self.phase = "start"

    def loss(self, prediction, target, objective):
        if (not isinstance(prediction, _ProgramSymbol) or prediction.capture is not self.plan_capture
                or not isinstance(target, _ProgramSymbol) or target.capture is not self.plan_capture):
            raise TypeError("the loss requires prediction and target values from the compiled program")

        _objective_facts(objective, prediction.shape)
        expected_layout = _target_layout(objective, prediction.shape)
        if (target.shape, target.dtype.name) != expected_layout:
            raise ValueError("program loss target differs from its objective layout")
        if target.requires_grad and not target.detached:
            raise ValueError("a program target must be non-differentiable")

        if isinstance(objective, _CrossEntropy) and objective.indexed:
            if target.argument is None:
                raise NotImplementedError("compiled indexed cross entropy requires a target argument")
            return _IndexedLoss(self, prediction, target, objective)

        if objective == "mse":
            diff = prediction - target
            loss_sym = (diff * diff).mean()
        elif isinstance(objective, _CrossEntropy):
            from . import functional as F

            axis = 0 if len(prediction.shape) == 1 else 1
            rows = -(F.log_softmax(prediction, dim=axis) * target).sum(dim=axis)
            loss_sym = rows.mean() if objective.reduction == "mean" else rows.sum()
        else:
            raise ValueError("unsupported compiled objective")

        if target.kind == "input" and target.argument is not None:
            loss_sym._deferred_loss = (prediction, target.argument, bool(target.detached), objective)
        loss_sym.kind = "loss"
        return loss_sym

    def zero_grad(self, optimizer, set_to_none: bool):
        if self.phase != "start":
            raise ValueError("zero_grad must precede backward in a compiled program")
        if not set_to_none:
            raise NotImplementedError("program zero_grad uses set_to_none=True before its model call")
        if not optimizer._is_full_root_domain or optimizer._uses_general_step:
            raise NotImplementedError("a compiled program requires an optimizer over complete model roots")
        for r in optimizer._roots:
            self.composite_root._register_member_root(r)
        self.optimizer = optimizer
        self.clear_grad = True
        self.phase = "zero"

    def backward(self, value):
        if not ((isinstance(value, _ProgramSymbol) and value.capture is self.plan_capture)
                or (isinstance(value, _IndexedLoss) and value.program is self)):
            raise TypeError("backward requires a loss from the compiled program")
        if self.phase not in ("start", "zero") or self.backward_symbol is not None:
            raise ValueError("a training program backpropagates its scalar loss once")
        if value.detached:
            raise ValueError("a training program backpropagates its scalar loss once")
        if not value.requires_grad:
            raise RuntimeError("backward requires a differentiable model result")
        if isinstance(value, _ProgramSymbol) and value.numel() != 1:
            raise ValueError("scalar training requires a single-element loss output")
        self.backward_symbol = value
        self.phase = "backward"

    def clip_grad_norm(self, parameters, max_norm: float):
        if self.phase != "backward" or self.max_norm is not None:
            raise ValueError("clip_grad_norm must run once after backward")
        self.clipped_param_ids = {id(prm) for prm in parameters}
        self.max_norm = float(max_norm)

    def step(self, optimizer):
        if self.phase != "backward" or (self.optimizer is not None and optimizer is not self.optimizer):
            raise ValueError("step must follow backward and use the same optimizer as zero_grad")
        if not optimizer._is_full_root_domain or optimizer._uses_general_step:
            raise NotImplementedError("a compiled program requires an optimizer over complete model roots")
        self.optimizer = optimizer
        self.phase = "step"

    def _build_plan(self, layers, result, inline_constants, samples):
        root = self.composite_root
        if len(root._member_roots) == 1:
            root._program_source = root._member_roots[0]._program_source
        definition = _Definition.from_module(root, samples, layers, result)
        plan = Plan(root, samples, definition, inline_constants=inline_constants)
        root._plans[plan.key] = plan
        root._plan = plan
        return plan

    def finish(self, output) -> _Prepared:
        object.__setattr__(self.composite_root, "_active_capture", None)
        if not self.composite_root._member_roots:
            raise ValueError("a program must call a model")

        if self.optimizer is None:
            if self.phase != "start":
                raise ValueError("a training program must end with optimizer.step()")

            # A detach on a returned value belongs to the result binding.
            # Keep the graph eligible to link its original compiled kernels.
            def output_value(value):
                while isinstance(value, _ProgramSymbol) and value.detached_from is not None:
                    value = value.detached_from
                return value

            roots = _map_result(output, output_value)
            used_in, layers, result, inline_consts = self.plan_capture.finish_pruned(roots)
            used_samples = tuple(self.sample_inputs[i] for i in used_in)
            plan = self._build_plan(layers, result, inline_consts, used_samples)
            self.composite_root.prepare(*used_samples)

            result_indices = iter(_result_values(plan.result))
            predictions = _map_result(
                output,
                lambda val: _Prediction(next(result_indices), bool(val.detached)),
            )
            return _Prepared(
                self.composite_root,
                plan,
                tuple(self.arg_names[i] for i in used_in),
                None,
                None,
                "mse",
                False,
                False,
                predictions,
                None,
                False,
                None,
            )

        if self.phase != "step" or self.backward_symbol is None:
            raise ValueError("a training program must end with optimizer.step()")
        if self.clipped_param_ids is not None and self.clipped_param_ids != {id(p_opt) for p_opt in self.optimizer._params}:
            raise ValueError("clip_grad_norm must address the optimizer parameter set")

        bwd_sym = self.backward_symbol
        record_loss = output is not None
        if isinstance(bwd_sym, _IndexedLoss):
            if record_loss and not (isinstance(output, _IndexedLoss) and output.source is bwd_sym):
                raise ValueError("a training program returns loss.detach() or None")
            plan_out_sym, target_symbol, objective = bwd_sym.prediction, bwd_sym.target, bwd_sym.objective
            target_name, detach_target = target_symbol.argument, target_symbol.detached
        else:
            if record_loss:
                if not isinstance(output, _ProgramSymbol) or output.capture is not self.plan_capture or not output.detached:
                    raise ValueError("a training program returns loss.detach() or None")
                first_layer = len(self.plan_capture.inputs)
                layer = self.plan_capture.layers[output.index - first_layer] if output.index >= first_layer else None
                if layer is None or layer.kind != "detach" or layer.inputs != (bwd_sym.index,):
                    raise ValueError("a training program returns loss.detach() or None")

            if bwd_sym._deferred_loss is not None:
                pred_sym, target_arg_name, target_detached, native_obj = bwd_sym._deferred_loss
                plan_out_sym = pred_sym
                target_name = target_arg_name
                detach_target = target_detached
                objective = native_obj
            else:
                loss_sym = bwd_sym
                if loss_sym.shape != ():
                    loss_sym = loss_sym.reshape((1,)).sum()
                plan_out_sym = loss_sym
                target_name = None
                detach_target = False
                objective = "scalar"

        used_in, layers, result, inline_consts = self.plan_capture.finish_pruned(plan_out_sym)
        layers = self.composite_root._align_to_optimizer(self.optimizer, layers)
        used_samples = tuple(self.sample_inputs[i] for i in used_in)

        plan = self._build_plan(layers, result, inline_consts, used_samples)

        target_sample = None
        if target_name is not None:
            t_idx = self.arg_names.index(target_name)
            target_sample = self.sample_inputs[t_idx]
            if detach_target:
                target_sample = target_sample.detach()

        self.optimizer._prepare_training(
            used_samples,
            target_sample,
            record_loss=record_loss,
            objective=objective,
            max_norm=self.max_norm,
            output_index=result,
            root=self.composite_root,
        )
        return _Prepared(
            self.composite_root,
            plan,
            tuple(self.arg_names[i] for i in used_in),
            target_name,
            self.optimizer,
            objective,
            self.clear_grad,
            record_loss,
            None,
            result,
            detach_target,
            self.max_norm,
        )


def _compile_program(function, signature: inspect.Signature, bound_args: dict, discovered_roots: tuple) -> _Prepared:
    arg_names = tuple(bound_args.keys())
    if not arg_names:
        raise TypeError("a compiled program requires at least one Tensor argument")

    # Determine target device from discovered models or the first argument
    device = None
    for r in discovered_roots:
        r._bind()
        if r._state:
            device = r._state[0].device
            break
        if getattr(r, "_parameterless_device", None) is not None:
            device = r._parameterless_device
            break
    if device is None:
        first_val = next(iter(bound_args.values()))
        device = first_val.device

    CompositeCls = _get_composite_module_cls()
    composite_root = CompositeCls(device, discovered_roots)
    temp_samples: list[Tensor] = []
    sample_inputs: list[Tensor] = []
    prog_cap = None
    try:
        for name in arg_names:
            val = bound_args[name]
            if isinstance(val, BufferSource) or val.device != device:
                storage = _empty(val.shape, device, val.dtype)
                try:
                    s_t = Tensor._from_buffer(storage, val.shape, requires_grad=val.requires_grad)
                finally:
                    storage._close(flush=False)
                temp_samples.append(s_t)
                sample_inputs.append(s_t)
            else:
                sample_inputs.append(val)

        with composite_root._lock:
            prog_cap = _CompositeProgramCapture(composite_root, arg_names, tuple(sample_inputs))
            prog_cap.samples.extend(temp_samples)
            temp_samples.clear()
            tok_prog = _capture_program.set(prog_cap)
            tok_plan = _plan_capture_var.set(prog_cap.plan_capture)
            tok_grad = _enabled.set(True)
            try:
                proxy_map = {name: sym for name, sym in zip(arg_names, prog_cap.plan_capture.inputs)}
                call = inspect.BoundArguments(signature, proxy_map)
                output = function(*call.args, **call.kwargs)
                return prog_cap.finish(output)
            finally:
                _enabled.reset(tok_grad)
                _plan_capture_var.reset(tok_plan)
                _capture_program.reset(tok_prog)
    finally:
        if prog_cap is not None:
            p.retire((s._data for s in prog_cap.samples), flush=False)
        p.retire((s._data for s in temp_samples), flush=False)


@dataclass(frozen=True)
class _Prepared:
    model: object
    plan: object
    inputs: tuple
    target: object
    optimizer: object
    objective: object
    clear_grad: bool
    record_loss: bool
    predictions: _Prediction | tuple[_Prediction, ...] | None
    output_index: int | None
    detach_target: bool
    max_norm: float | None

    def offline(self, arguments):
        arguments = arguments.copy()
        acquired = []
        try:
            for name in dict.fromkeys((*self.inputs, self.target)):
                if name is not None and isinstance(value := arguments[name], BufferSource):
                    storage = value.buffer()
                    acquired.append(storage)
                    arguments[name] = Tensor._from_buffer(storage, value.shape, shared_input=value.device == "cpu")
            return self._offline(arguments)
        finally:
            p.retire(acquired, flush=False)

    def _offline(self, arguments):
        with self.plan.root._lock:
            self.plan._check_current()
            if self.clear_grad:
                self.optimizer.zero_grad()
            inputs = tuple(arguments[name] for name in self.inputs)
            target = None if self.target is None else arguments[self.target]
            if target is not None and self.detach_target:
                target = target.detach()
            moved = _to_device_batch(inputs if target is None else (*inputs, target), self.plan.device)
            inputs = moved[:len(inputs)]
            target = None if target is None else moved[-1]
            values = dict(zip(_result_values(self.plan.result), _result_values(self.plan.forward(inputs)), strict=True))
            if self.optimizer is None:
                return _map_result(self.predictions,
                    lambda prediction: values[prediction.index].detach() if prediction.detached else values[prediction.index])
            prediction = values[self.output_index]
            if self.record_loss:
                result = self.plan.loss(prediction._run, target, self.objective, output_index=self.output_index)
                result.backward()
                result = result.detach()
            else:
                prediction._run.backward(target, objective=self.objective, output_index=self.output_index)
                result = None
            if self.max_norm is not None:
                from .utils import clip_grad_norm_
                clip_grad_norm_(self.model.parameters(), self.max_norm)
            self.optimizer.step()
            return result


class Program:
    """Capture one static Plan. Data-dependent Python belongs in a regular function."""

    def __init__(self, function):
        self.function = function
        self.signature = inspect.signature(function)
        if any(prm.kind in (prm.VAR_POSITIONAL, prm.VAR_KEYWORD) for prm in self.signature.parameters.values()):
            raise TypeError("program arguments must be explicitly named values")
        self._prepared = {}
        update_wrapper(self, function)

    def _arguments(self, args, kwargs):
        bound = self.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        key = []
        for name, value in bound.arguments.items():
            value = bound.arguments[name] = _managed_input(value)
            if isinstance(value, BufferSource):
                key.append((name, value.shape, value.device, value.requires_grad, str(value.dtype.name)))
            elif (isinstance(value, Tensor) and not isinstance(value, Parameter)
                    and value._run is None and value._loss is None):
                key.append((name, value.shape, value.device, value.requires_grad, str(value._dtype_desc.name)))
            else:
                raise TypeError("program arguments must be leaf Tensors, Buffers, or BufferSources")
        return bound, tuple(key)

    def _prepare_bound(self, bound, key):
        compiled = _compile_program(
            self.function, self.signature, bound.arguments, _discover_program_models(self.function),
        )
        self._prepared[key] = compiled
        return compiled

    def prepare(self, *args, **kwargs):
        bound, key = self._arguments(args, kwargs)
        self._prepare_bound(bound, key)
        return self

    def is_prepared(self, *args, **kwargs):
        _, key = self._arguments(args, kwargs)
        prepared = self._prepared.get(key)
        return prepared is not None and prepared.plan._is_current()

    def __call__(self, *args, **kwargs):
        bound, key = self._arguments(args, kwargs)
        if (prepared := self._prepared.get(key)) is None or not prepared.plan._is_current():
            prepared = self._prepare_bound(bound, key)
        return prepared.offline(bound.arguments)

    def submit(self, *args, finish_within_frames=None, finish_within_ms=None, budget=None, result_device=None,
               expected_parameter_version=None, **kwargs):
        from infernux.application import Application
        bound, key = self._arguments(args, kwargs)
        prepared = self._prepared.get(key)
        if prepared is None or not prepared.plan._is_current():
            raise RuntimeError("call program.prepare with this Tensor signature before submission")
        engine = Application._current_engine()
        if engine is None:
            raise RuntimeError("program submission requires an active Engine")
        with prepared.plan.root._lock:
            if expected_parameter_version is not None:
                if type(expected_parameter_version) is not int or expected_parameter_version < 0:
                    raise TypeError("expected_parameter_version must be a nonnegative integer")
                if prepared.plan.root.parameter_version != expected_parameter_version:
                    raise ValueError("model parameters changed since this input batch was collected")
            prepared.model._plan = prepared.plan
            owner = engine._cpu_work(budget)
            request = owner.release_program(prepared, bound.arguments,
                window_opportunities=finish_within_frames, result_device=result_device,
                finish_within_ms=finish_within_ms)
            return engine._wake_cpu_request(owner, request)

    def bake(self, path, *args, **kwargs):
        from .model import _bake

        bound, key = self._arguments(args, kwargs)
        if (prepared := self._prepared.get(key)) is None or not prepared.plan._is_current():
            prepared = self._prepare_bound(bound, key)
        if prepared.optimizer is not None:
            with prepared.model._lock, prepared.optimizer._lock_roots():
                prev_root = prepared.optimizer._root
                prepared.optimizer._root = prepared.model
                try:
                    return _bake(
                        prepared.model,
                        path,
                        optimizer=prepared.optimizer,
                        objective=prepared.objective,
                        plan=prepared.plan,
                        output_index=prepared.output_index,
                    )
                finally:
                    prepared.optimizer._root = prev_root
        return _bake(prepared.model, path, optimizer=prepared.optimizer,
                     objective=prepared.objective, plan=prepared.plan, output_index=prepared.output_index)

    def schedule(self, arguments, *, clock, every_ticks, overlap="queue", **submit_options):
        from .scheduling import ProgramBinding
        from infernux.execution import Clock
        if not isinstance(clock, Clock):
            raise TypeError("periodic programs require nn.Clock")
        if type(every_ticks) is not int or every_ticks <= 0:
            raise ValueError("every_ticks must be a positive integer")
        return ProgramBinding(self, arguments, clock=clock, period=every_ticks,
                              overlap=overlap, options=submit_options)

    def on(self, signal, arguments, *, overlap="queue", **submit_options):
        from .scheduling import ProgramBinding, Signal
        if not isinstance(signal, Signal):
            raise TypeError("event programs require nn.Signal")
        return ProgramBinding(self, arguments, clock=None, signal=signal,
                              overlap=overlap, options=submit_options)


def program(function):
    return Program(function)
