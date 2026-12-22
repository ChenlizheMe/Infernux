"""Owned counter streams; numerical draws use the common compute kernels."""
import math
import operator
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np


def _signed(word):
    word &= 0xffffffff
    return word if word < 0x80000000 else word - 0x100000000


class _RandomState:
    def __init__(self):
        self._lock = threading.Lock()
        self._seed, self._counter = time.time_ns() & 0xffffffffffffffff, 0

    def manual_seed(self, seed):
        seed = operator.index(seed)
        if not -(1 << 63) <= seed < (1 << 64):
            raise ValueError("seed must fit a signed or unsigned 64-bit integer")
        with self._lock:
            self._seed, self._counter = seed & 0xffffffffffffffff, 0
        return self

    def reserve(self, count):
        return self.reserve_many((count,))[0]

    def reserve_many(self, counts):
        total = sum(counts)
        with self._lock:
            if any(count < 1 for count in counts) or self._counter + total >= 1 << 64:
                raise ValueError("random counter range exceeds its 64-bit domain")
            keys = []
            for count in counts:
                keys.append(tuple(_signed(word) for word in (
                    self._seed & 0xffffffff, self._seed >> 32,
                    self._counter & 0xffffffff, self._counter >> 32)))
                self._counter += count
        return tuple(keys)

    def get_state(self):
        from ._tensor import Tensor
        with self._lock:
            words = (self._seed & 0xffffffff, self._seed >> 32,
                     self._counter & 0xffffffff, self._counter >> 32)
        return Tensor(words, dtype=np.uint32)

    def set_state(self, state):
        from ._tensor import Tensor
        if not isinstance(state, Tensor) or state.device != "cpu" or state.dtype != np.dtype(np.uint32) or state.shape != (4,):
            raise TypeError("RNG state must be a CPU uint32 Tensor with four words")
        low, high, counter_low, counter_high = (int(word) for word in state.numpy())
        with self._lock:
            self._seed, self._counter = low | high << 32, counter_low | counter_high << 32


_default = _RandomState()
_recompute_state = ContextVar("infernux_nn_random_recompute_state", default=None)


def _world_random_state(world_id):
    """Address the requested live realm without changing the current World."""
    from infernux.application import Application
    engine = Application._current_engine()
    runtime = engine._world_runtimes.get(int(world_id)) if engine is not None else None
    if runtime is None:
        return None
    state = runtime.nn_random
    if state is None:
        state = runtime.nn_random = _RandomState()
    return state


def _current_random_state():
    pinned = _recompute_state.get()
    if pinned is not None:
        return pinned
    from infernux.engine.runtime_worlds import current_world_runtime
    runtime = current_world_runtime()
    if runtime is None:
        return _default
    if runtime.nn_random is None:
        runtime.nn_random = _RandomState()
    return runtime.nn_random


@contextmanager
def _using_random_state(state):
    """Recompute on the original stream even when the caller changed Worlds."""
    token = _recompute_state.set(state)
    try:
        yield
    finally:
        _recompute_state.reset(token)


def manual_seed(seed):
    """Seed the current World's stream, or the host stream outside a World."""
    return _current_random_state().manual_seed(seed)


def get_rng_state():
    return _current_random_state().get_state()


def set_rng_state(state):
    _current_random_state().set_state(state)


def _shape(size):
    shape = tuple(operator.index(value) for value in size)
    if any(value <= 0 for value in shape):
        raise ValueError("random tensors require positive fixed dimensions")
    return shape


def _uniform(shape, lower, upper, device, *, parameter=False, dtype=None):
    from infernux._work import prepare
    from ._tensor import Tensor, Parameter, _check_float_options, _empty
    from . import _primitives as p
    _check_float_options(dtype, device)
    values = _empty(shape, device)
    try:
        params = (values, *_current_random_state().reserve(math.prod(shape)))
        # Eager initialization dispatches here. It must not also queue a cold
        # specialization using the temporary output wrapper.
        program = prepare(p.random_uniform, params, _SCALE=float(upper-lower), _SHIFT=float(lower))
        with p.stage(device, (program,)):
            p.run(program, *params)
        result_type = Parameter if parameter else Tensor
        result = Tensor._from_buffer(values, shape).to(dtype=dtype)
        return result_type._from_buffer(result._data, shape, dtype_desc=result._dtype_desc)
    finally:
        p.retire((values,))


def rand(*size, out=None, dtype=None, layout=None, device=None, requires_grad=False, pin_memory=False):
    """[0,1) samples from the model counter stream, converted to the requested dtype."""
    from ._tensor import _check_float_options
    from ._plan import _capture
    shape = _shape(size[0] if len(size) == 1 and isinstance(size[0], (tuple, list)) else size)
    capture = _capture.get()
    device = capture.device if capture is not None and device is None else (device or "cpu")
    _check_float_options(dtype, device)
    if out is not None or layout is not None or pin_memory:
        raise NotImplementedError("static random tensors use ordinary owned contiguous storage")
    if type(requires_grad) is not bool:
        raise TypeError("requires_grad must be bool")
    if capture is not None:
        from .dtypes import resolve_dtype
        if resolve_dtype(dtype).name != "float32":
            raise NotImplementedError("captured random values require float32 dtype")
        if device != capture.device or requires_grad:
            raise ValueError("captured random values use the graph device and do not introduce gradient leaves")
        return capture.random_uniform(shape)
    result = _uniform(shape, 0., 1., device, dtype=dtype)
    result.requires_grad = requires_grad
    return result
