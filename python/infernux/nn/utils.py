"""Gradient clipping & utility transforms over static WorkItems and general eager Tensor domains."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import math
from types import SimpleNamespace
import weakref

import numpy as np

from infernux._work import _Operation, _ValueLayout

from . import _primitives as p
from ._plan import _bind_cursor, _execute_work, _grad_facts, _grads_current
from ._tensor import Parameter, Tensor, _check_options, _check_storage, _empty

_TILE = 256
_FLOAT_MAX = float(np.finfo(np.float32).max)


@dataclass
class _ClipWork:
    operations: list
    gradients: list
    norm: object


def _clip_work(facts, max_norm, empty, bind):
    operations, norms = [], []
    active = [(parameter, gradient) for parameter, gradient in facts if gradient is not None]
    for _, gradient in active:
        value = gradient._data
        while True:
            count = value.element_count
            width = min(count, _TILE)
            output = empty(((count + width - 1) // width,))
            program = bind(p.norm_tiles, (value, output), _COUNT=count, _WIDTH=width, _MAXIMUM=_FLOAT_MAX)
            operations.append(_Operation(program, (value, output)))
            value = output
            if value.element_count == 1:
                break
        norms.append(value)
    while len(norms) > 1:
        next_level = []
        for index in range(0, len(norms) - 1, 2):
            output = empty(())
            arguments = norms[index], norms[index + 1], output
            operations.append(_Operation(bind(p.norm_merge, arguments, _MAXIMUM=_FLOAT_MAX), arguments))
            next_level.append(output)
        if len(norms) % 2:
            next_level.append(norms[-1])
        norms = next_level
    norm = norms[0] if norms else empty(())
    if not active:
        operations.append(_Operation(bind(p.fill_values, (norm,), _SHIFT=0.0), (norm,)))
    gradients = []
    for parameter, gradient in active:
        output = empty(parameter.shape)
        arguments = gradient._data, norm, output, np.float32(max_norm)
        operations.append(_Operation(bind(p.clip_gradient, arguments), arguments))
        gradients.append((parameter, output))
    return _ClipWork(operations, gradients, norm)


class _ClipPrograms:
    def __init__(self, device, source=None):
        self.device, self.source, self._programs = device, source, {}
        self._storage_sizes = {}
        self._prepared_shapes = set()
        self._host = None

    @property
    def programs(self):
        return tuple(self._programs.values())

    @staticmethod
    def _key(function, facts):
        return function, tuple(sorted(facts.items()))

    def bind(self, function, arguments, **facts):
        return self._programs[self._key(function, facts)]

    def prepare(self, parameters, *, native_entries=False):
        parameters = tuple(parameters)
        if self.device == "gpu":
            from infernux.compute import _native_compute_host
            host = _native_compute_host()
            if self._host is None or self._host() is not host:
                self._prepared_shapes.clear()
                self._host = weakref.ref(host)
        signature = tuple(parameter.shape for parameter in parameters), native_entries
        if signature in self._prepared_shapes:
            return
        temporary = []

        def empty(shape):
            value = _empty(shape, self.device)
            temporary.append(value)
            return value

        def bind(function, arguments, **facts):
            key = self._key(function, facts)
            if key not in self._programs:
                self._programs[key] = p.prepare(function, arguments, own_deferred_samples=True, source=self.source, **facts)
            elif self.device == "gpu":
                p._prepare_gpu_family(self._programs[key], arguments, own_deferred_samples=True)
            return self._programs[key]

        try:
            facts = tuple((parameter, SimpleNamespace(_data=parameter._data)) for parameter in parameters)
            _clip_work(facts, 1.0, empty, bind)
            bind(p.fill_values, (empty(()),), _SHIFT=0.0)
            if native_entries:
                for declaration in self.programs:
                    for program in p.program_family(declaration):
                        program._native_entry()
            if self.device != "gpu" or p._deferred_prepares() is None:
                self._prepared_shapes.add(signature)
        finally:
            p.retire(temporary, flush=False)

    def storage_bytes(self, shapes, term_limit):
        key = tuple(shapes), term_limit
        if key in self._storage_sizes:
            return self._storage_sizes[key]
        total = 0

        def empty(shape):
            nonlocal total
            result = _ValueLayout(shape, self.device)
            total += result.nbytes
            return result

        facts = tuple((SimpleNamespace(shape=shape), SimpleNamespace(_data=_ValueLayout(shape, self.device))) for shape in shapes)
        work = _clip_work(facts, 1.0, empty, self.bind)
        rows = max(
            (
                domain[1]
                for operation in work.operations
                if (domain := p.inner_domain(operation.program, operation.params)) is not None and domain[0] > term_limit
            ),
            default=0,
        )
        size = total + 8 * rows + (8 if rows and self.device == "cpu" else 0)
        self._storage_sizes[key] = size
        return size


def _clip_programs(root, device):
    if root is None:
        return _ClipPrograms(device)
    programs = root._clip_programs.get(device)
    if programs is None:
        programs = root._clip_programs[device] = _ClipPrograms(device, root._program_source)
    return programs


def clip_grad_norm_(parameters, max_norm: float, norm_type: float = 2.0, error_if_nonfinite: bool = False, foreach=None) -> Tensor:
    """Clip gradient norm across single-model, multi-model, or standalone Tensor parameter domains."""
    if isinstance(max_norm, (bool, np.bool_)) or not isinstance(max_norm, (int, float, np.floating)) or max_norm < 0:
        raise ValueError("max_norm must be a nonnegative scalar")
    parameters = (parameters,) if isinstance(parameters, Tensor) else tuple(parameters)
    if any(not isinstance(parameter, Tensor) for parameter in parameters):
        raise TypeError("clip_grad_norm_ requires Tensors")
    from .program import _capture_program
    if (capture := _capture_program.get()) is not None:
        return capture.clip_grad_norm(parameters, float(max_norm))

    parameters = tuple({id(parameter): parameter for parameter in parameters}.values())
    owners = {parameter._owner for parameter in parameters if isinstance(parameter, Parameter) and parameter._owner is not None}
    use_general = (
        norm_type != 2.0
        or any(parameter._dtype_desc.name != "float32" for parameter in parameters)
    )
    if use_general:
        unique_grads = [prm for prm in parameters if prm.grad is not None]
        dev = parameters[0].device if parameters else "cpu"
        if not unique_grads:
            return Tensor(0.0, device=dev)
        if any(prm.device == "gpu" for prm in unique_grads):
            if any(prm.device != "gpu" for prm in unique_grads):
                raise ValueError("clip_grad_norm_ requires all gradients on the same device")
            from . import functional as F

            terms = []
            if math.isinf(norm_type):
                for prm in unique_grads:
                    gf = prm.grad.detach().to(dtype="float32")
                    terms.append(F.amax(gf.abs()).reshape((1,)))
                total_t = F.amax(F.cat(terms, dim=0))
            else:
                p_val = float(norm_type)
                for prm in unique_grads:
                    gf = prm.grad.detach().to(dtype="float32")
                    terms.append((gf.abs() ** p_val).sum().reshape((1,)))
                total_t = F.cat(terms, dim=0).sum() ** (1.0 / p_val)
            total_norm = float(total_t.item())
            if error_if_nonfinite and not math.isfinite(total_norm):
                raise RuntimeError(f"The total norm of order {norm_type} for gradients from `parameters` is non-finite ({total_norm})")
            clip_coef = float(max_norm) / (total_norm + 1e-6)
            if clip_coef < 1.0:
                for prm in unique_grads:
                    gf = prm.grad.detach().to(dtype="float32") * clip_coef
                    prm._grad = gf.to(dtype=prm.grad._dtype_desc) if prm.grad._dtype_desc.name != "float32" else gf
            return Tensor(np.float32(total_norm), device="gpu")

        cpu_grads = [(prm, prm.grad.detach().numpy().astype(np.float32)) for prm in unique_grads]
        if math.isinf(norm_type):
            total_norm = max(float(np.max(np.abs(g))) for _, g in cpu_grads)
        else:
            p_val = float(norm_type)
            total_norm = float(sum(float(np.sum(np.abs(g) ** p_val)) for _, g in cpu_grads) ** (1.0 / p_val))
        if error_if_nonfinite and not math.isfinite(total_norm):
            raise RuntimeError(f"The total norm of order {norm_type} for gradients from `parameters` is non-finite ({total_norm})")
        clip_coef = float(max_norm) / (total_norm + 1e-6)
        if clip_coef < 1.0:
            for prm, g_arr in cpu_grads:
                prm._grad = Tensor(g_arr * clip_coef, dtype=prm.grad._dtype_desc, device=prm.device)
        return Tensor(np.float32(total_norm), device=dev)

    root = next(iter(owners)) if len(owners) == 1 else None
    with ExitStack() as locks:
        for owner in sorted(owners, key=id):
            locks.enter_context(owner._lock)
        facts = _grad_facts(parameters)
        values = tuple(gradient._data for _, gradient in facts if gradient is not None)
        device = values[0].device if values else (parameters[0].device if parameters else "cpu")
        _check_options(None, device)
        if values:
            _check_storage(values)
        programs = _clip_programs(root, device)
        programs.prepare(tuple(parameter for parameter, gradient in facts if gradient is not None))
        pending, gradients, result = [], [], None
        published = False

        def empty(shape):
            value = _empty(shape, device)
            pending.append(value)
            return value

        try:
            work = _clip_work(facts, max_norm, empty, programs.bind)
            gradients = [(parameter, Tensor._from_buffer(value, parameter.shape)) for parameter, value in work.gradients]
            result = Tensor._from_buffer(work.norm, ())
            cursor = _bind_cursor(work.operations, private=pending, retained=(work.norm, *(gradient._data for _, gradient in gradients)))
            _execute_work(cursor, device, programs.programs)
            if error_if_nonfinite and not math.isfinite(norm := result.item()):
                raise RuntimeError(f"The total norm of order {norm_type} is non-finite ({norm})")
            if not _grads_current(facts):
                raise RuntimeError("gradient bindings changed before clipping publication")
            for parameter, gradient in gradients:
                parameter._grad = gradient
            published = True
            return result
        finally:
            p.retire(pending)
            if not published:
                p.retire((*(gradient._data for _, gradient in gradients), None if result is None else result._data))


def clip_grad_value_(parameters, clip_value: float) -> None:
    """Clip gradient elements in-place to ``[-clip_value, +clip_value]``."""
    from .functional import clamp

    limit = float(clip_value)
    if limit < 0:
        raise ValueError("clip_value must be nonnegative")
    params = (parameters,) if isinstance(parameters, Tensor) else tuple(parameters)
    for prm in params:
        if prm.grad is None:
            continue
        prm._grad = clamp(prm.grad.detach(), min=-limit, max=limit)
