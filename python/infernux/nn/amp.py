"""Automatic Mixed Precision (AMP): autocast context manager and dynamic GradScaler."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

from .dtypes import DType, float16 as _f16, resolve_dtype


_AUTOCAST_STATE: ContextVar[tuple[bool, DType, str]] = ContextVar(
    "infernux_nn_autocast", default=(False, _f16, "gpu")
)


def is_autocast_enabled(device_type: str | None = None) -> bool:
    enabled, _, active_dev = _AUTOCAST_STATE.get()
    if not enabled:
        return False
    if device_type is not None and active_dev != device_type:
        return False
    return True


def get_autocast_dtype() -> DType:
    return _AUTOCAST_STATE.get()[1]


@contextmanager
def autocast(device_type: str = "gpu", dtype=_f16, enabled: bool = True):
    """Enable automatic mixed precision (``float16`` or ``bfloat16``) inside the ``with`` block."""
    if device_type not in ("gpu", "cpu", "cuda", "vulkan"):
        raise ValueError(f"Unsupported autocast device_type {device_type!r}")
    norm_dev = "cpu" if device_type == "cpu" else "gpu"
    dt = resolve_dtype(dtype)
    if not dt.is_floating_point:
        raise TypeError("autocast dtype must be floating-point (e.g. float16 or bfloat16)")
    token = _AUTOCAST_STATE.set((bool(enabled), dt, norm_dev))
    try:
        yield
    finally:
        _AUTOCAST_STATE.reset(token)


class GradScaler:
    """Dynamic loss scaler preventing FP16 gradient underflow while skipping Inf/NaN steps."""

    def __init__(
        self,
        init_scale: float = 65536.0,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2000,
        enabled: bool = True,
    ) -> None:
        if init_scale <= 0.0 or growth_factor <= 1.0 or not (0.0 < backoff_factor < 1.0) or growth_interval <= 0:
            raise ValueError("Invalid GradScaler hyperparameters")
        self._scale = float(init_scale)
        self._growth_factor = float(growth_factor)
        self._backoff_factor = float(backoff_factor)
        self._growth_interval = int(growth_interval)
        self._enabled = bool(enabled)
        self._growth_tracker = 0
        self._unscaled_optimizers: dict[int, bool] = {}

    def is_enabled(self) -> bool:
        return self._enabled

    def get_scale(self) -> float:
        return self._scale if self._enabled else 1.0

    def scale(self, outputs):
        if not self._enabled:
            return outputs
        if isinstance(outputs, (tuple, list)):
            return type(outputs)(o * self._scale for o in outputs)
        return outputs * self._scale

    def unscale_(self, optimizer) -> bool:
        """Divide optimizer gradients by ``scale``; returns ``True`` iff all grads are finite."""
        if not self._enabled:
            return True
        oid = id(optimizer)
        if oid in self._unscaled_optimizers:
            raise RuntimeError("unscale_() has already been called on this optimizer since the last update()")
        inv_scale = 1.0 / self._scale
        all_finite = True
        gpu_params = []
        cpu_params = []
        for group in optimizer.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.device == "gpu":
                    gpu_params.append(p)
                else:
                    cpu_params.append(p)
        if gpu_params:
            from ._gpu_ops import gpu_unscale_grads

            if not gpu_unscale_grads(gpu_params, inv_scale):
                all_finite = False
        if cpu_params:
            from ._tensor import Tensor

            for p in cpu_params:
                g_arr = p.grad.numpy().astype(np.float32) * inv_scale
                if not np.all(np.isfinite(g_arr)):
                    all_finite = False
                p._grad = Tensor(g_arr, dtype=p._dtype_desc, device="cpu")
        self._unscaled_optimizers[oid] = all_finite
        return all_finite

    def step(self, optimizer, *args, **kwargs):
        if not self._enabled:
            return optimizer.step(*args, **kwargs)
        oid = id(optimizer)
        if oid not in self._unscaled_optimizers:
            self.unscale_(optimizer)
        finite = self._unscaled_optimizers[oid]
        if not finite:
            return None
        return optimizer.step(*args, **kwargs)

    def update(self, new_scale: float | None = None) -> None:
        if not self._enabled:
            return
        if new_scale is not None:
            self._scale = float(new_scale)
            self._growth_tracker = 0
            self._unscaled_optimizers.clear()
            return
        any_inf = any(not ok for ok in self._unscaled_optimizers.values())
        self._unscaled_optimizers.clear()
        if any_inf:
            self._scale = max(1.0, self._scale * self._backoff_factor)
            self._growth_tracker = 0
        else:
            self._growth_tracker += 1
            if self._growth_tracker >= self._growth_interval:
                self._scale *= self._growth_factor
                self._growth_tracker = 0

    def state_dict(self) -> dict[str, float | int | bool]:
        return {
            "scale": self._scale,
            "growth_factor": self._growth_factor,
            "backoff_factor": self._backoff_factor,
            "growth_interval": self._growth_interval,
            "_growth_tracker": self._growth_tracker,
            "enabled": self._enabled,
        }

    def load_state_dict(self, state_dict: dict) -> None:
        self._scale = float(state_dict["scale"])
        self._growth_factor = float(state_dict["growth_factor"])
        self._backoff_factor = float(state_dict["backoff_factor"])
        self._growth_interval = int(state_dict["growth_interval"])
        self._growth_tracker = int(state_dict["_growth_tracker"])
        self._enabled = bool(state_dict.get("enabled", self._enabled))
