"""Neural operators for compiled plans and eager tensors."""

from __future__ import annotations

from collections import namedtuple
from collections.abc import Mapping
import math

import numpy as np

from ._autograd_tape import _unbroadcast, attach_grad_fn
from ._tensor import Parameter, Tensor, _check_storage, as_tensor
from .amp import get_autocast_dtype, is_autocast_enabled
from .dtypes import bool_ as _bool_dt, float32 as _f32, int64 as _i64, resolve_dtype


TopKResult = namedtuple("TopKResult", ["values", "indices"])
SortResult = namedtuple("SortResult", ["values", "indices"])


def _to_f32_np(t: Tensor) -> np.ndarray:
    return t.detach().cpu().numpy().astype(np.float32, copy=False)


def _wrap_like(arr: np.ndarray, ref: Tensor) -> Tensor:
    dt = ref._dtype_desc if ref._dtype_desc.is_floating_point or ref._dtype_desc.is_complex else _f32
    return Tensor(arr, dtype=dt, device=ref.device)


def functional_call(module, parameters, args):
    """Call a root Module with detached values for all its named parameters."""
    from ._plan import _capture
    from .modules import Module
    from .program import _capture_program

    if _capture.get() is not None or _capture_program.get() is not None:
        raise NotImplementedError("functional_call requires an ordinary call outside model or program capture")
    if not isinstance(module, Module) or not isinstance(parameters, Mapping):
        raise TypeError("functional_call requires a Module and a parameter mapping")
    inputs = (args,) if isinstance(args, Tensor) else args
    if (not isinstance(inputs, tuple) or not inputs
            or any(not isinstance(value, Tensor) or isinstance(value, Parameter) for value in inputs)):
        raise TypeError("functional_call inputs must be a Tensor or a nonempty tuple of Tensors")
    if module._root_owner is not None and module._root_owner is not module:
        raise ValueError("functional_call requires a root Module")

    with module._lock:
        named = module._tree()[0] if module._state is None else module._named
        if set(parameters) != {name for name, _ in named}:
            raise ValueError("functional_call requires exactly the names returned by module.named_parameters()")
        state = []
        for name, parameter in named:
            value = parameters[name]
            if not isinstance(value, Tensor) or value.shape != parameter.shape or value.dtype != parameter.dtype:
                raise ValueError(f"functional_call parameter {name!r} must match its Tensor shape and dtype")
            if isinstance(value, Parameter) or value.requires_grad or value._run is not None or value._loss is not None:
                raise ValueError(f"functional_call parameter {name!r} requires a detached Tensor")
            state.append(value._data)
        original = tuple(parameter._data for _, parameter in named)
        _check_storage((*(value._data for value in inputs), *original, *state))
        if inputs[0].device == "gpu":
            from ._gpu_forward import GpuForward
            if GpuForward.storage_layout(state) != GpuForward.storage_layout(original):
                raise ValueError("functional_call parameters must match the model's GPU buffer layouts")
        if module._bind() is not module:
            raise ValueError("functional_call requires a root Module")
        return module._plan_for_call(inputs).forward(inputs, state=tuple(state))


# Pointwise Arithmetic & Higher-Order Differentiable Math


def _ensure_tensor_pair(a, b) -> tuple[Tensor, Tensor]:
    if isinstance(a, Tensor) and isinstance(b, Tensor):
        if a.device != b.device:
            raise ValueError("Tensor operands must reside on the same device")
        return a, b
    if isinstance(a, Tensor):
        dt = a._dtype_desc if a._dtype_desc.is_floating_point else _f32
        return a, Tensor(np.asarray(b, dtype=np.float32), dtype=dt, device=a.device)
    if isinstance(b, Tensor):
        dt = b._dtype_desc if b._dtype_desc.is_floating_point else _f32
        return Tensor(np.asarray(a, dtype=np.float32), dtype=dt, device=b.device), b
    return as_tensor(a), as_tensor(b)


def add(a, b) -> Tensor:
    from ._plan import _Symbol
    if isinstance(a, _Symbol):
        return a + b
    if isinstance(b, _Symbol):
        return b + a
    ta, tb = _ensure_tensor_pair(a, b)
    if ta.device == "gpu":
        from ._gpu_ops import gpu_pointwise_binary
        out = gpu_pointwise_binary(ta, tb, 0)
    else:
        out = _wrap_like(ta.numpy() + tb.numpy(), ta)

    def _bwd(g: Tensor) -> tuple[Tensor | None, Tensor | None]:
        da = _unbroadcast(g, ta.shape, create_graph=g.requires_grad) if ta.requires_grad else None
        db = _unbroadcast(g, tb.shape, create_graph=g.requires_grad) if tb.requires_grad else None
        return da, db

    return attach_grad_fn(out, (ta, tb), _bwd, name="add")


def sub(a, b) -> Tensor:
    from ._plan import _Symbol
    if isinstance(a, _Symbol):
        return a - b
    if isinstance(b, _Symbol):
        return (-b) + a
    ta, tb = _ensure_tensor_pair(a, b)
    if ta.device == "gpu":
        from ._gpu_ops import gpu_pointwise_binary
        out = gpu_pointwise_binary(ta, tb, 1)
    else:
        out = _wrap_like(ta.numpy() - tb.numpy(), ta)

    def _bwd(g: Tensor) -> tuple[Tensor | None, Tensor | None]:
        da = _unbroadcast(g, ta.shape, create_graph=g.requires_grad) if ta.requires_grad else None
        db = _unbroadcast(-g, tb.shape, create_graph=g.requires_grad) if tb.requires_grad else None
        return da, db

    return attach_grad_fn(out, (ta, tb), _bwd, name="sub")


def mul(a, b) -> Tensor:
    from ._plan import _Symbol
    if isinstance(a, _Symbol):
        return a * b
    if isinstance(b, _Symbol):
        return b * a
    ta, tb = _ensure_tensor_pair(a, b)
    if ta.device == "gpu":
        from ._gpu_ops import gpu_pointwise_binary
        out = gpu_pointwise_binary(ta, tb, 2)
    else:
        out = _wrap_like(ta.numpy() * tb.numpy(), ta)

    def _bwd(g: Tensor) -> tuple[Tensor | None, Tensor | None]:
        da = _unbroadcast(g * tb, ta.shape, create_graph=g.requires_grad) if ta.requires_grad else None
        db = _unbroadcast(g * ta, tb.shape, create_graph=g.requires_grad) if tb.requires_grad else None
        return da, db

    return attach_grad_fn(out, (ta, tb), _bwd, name="mul")


def div(a, b) -> Tensor:
    from ._plan import _Symbol
    if isinstance(a, _Symbol):
        return a / b
    if isinstance(b, _Symbol):
        return b.capture.binary("divide", a, b)
    ta, tb = _ensure_tensor_pair(a, b)
    if ta.device == "gpu":
        from ._gpu_ops import gpu_pointwise_binary
        out = gpu_pointwise_binary(ta, tb, 3)
    else:
        out = _wrap_like(ta.numpy() / tb.numpy(), ta)

    def _bwd(g: Tensor) -> tuple[Tensor | None, Tensor | None]:
        da = _unbroadcast(g / tb, ta.shape, create_graph=g.requires_grad) if ta.requires_grad else None
        db = _unbroadcast(-g * ta / (tb * tb), tb.shape, create_graph=g.requires_grad) if tb.requires_grad else None
        return da, db

    return attach_grad_fn(out, (ta, tb), _bwd, name="div")


def neg(x: Tensor) -> Tensor:
    from ._plan import _Symbol
    if isinstance(x, _Symbol):
        return -x
    if x.device == "gpu":
        from ._gpu_ops import gpu_pointwise_unary
        out = gpu_pointwise_unary(x, 0)
    else:
        out = _wrap_like(-x.numpy(), x)
    return attach_grad_fn(out, (x,), lambda g: (-g,), name="neg")


def pow(x: Tensor, exponent: float | int | Tensor) -> Tensor:
    from ._plan import _Symbol
    if isinstance(x, _Symbol):
        return x ** exponent
    if isinstance(exponent, (int, float)):
        e = float(exponent)
        if e == 2.0:
            return x * x
        if x.device == "gpu":
            from ._gpu_ops import gpu_pointwise_unary
            out = gpu_pointwise_unary(x, 17, e, 0.0)
        else:
            out = _wrap_like(np.power(x.numpy().astype(np.float32, copy=False), e), x)
        return attach_grad_fn(out, (x,), lambda g: (g * e * pow(x, e - 1.0),), name="pow")
    tx, te = _ensure_tensor_pair(x, exponent)
    if tx.device == "gpu":
        from ._gpu_ops import gpu_pointwise_binary
        out = gpu_pointwise_binary(tx, te, 4)
    else:
        out = _wrap_like(np.power(tx.numpy().astype(np.float32, copy=False), te.numpy().astype(np.float32, copy=False)), tx)

    def _bwd(g: Tensor) -> tuple[Tensor | None, Tensor | None]:
        dx = g * te * pow(tx, te - 1.0) if tx.requires_grad else None
        de = g * out * log(tx) if te.requires_grad else None
        return dx, de

    return attach_grad_fn(out, (tx, te), _bwd, name="pow")


def abs(x: Tensor) -> Tensor:
    from ._plan import _Symbol
    if isinstance(x, _Symbol):
        return x.abs()
    if x.device == "gpu":
        from ._gpu_ops import gpu_pointwise_unary
        out = gpu_pointwise_unary(x, 1)
        sgn = gpu_pointwise_unary(x, 2)
        return attach_grad_fn(out, (x,), lambda g: (g * sgn,), name="abs")
    arr = x.numpy().astype(np.float32, copy=False)
    out = _wrap_like(np.abs(arr), x)
    sgn = _wrap_like(np.sign(arr), x)
    return attach_grad_fn(out, (x,), lambda g: (g * sgn,), name="abs")


# Activations (Static Plan + GPU Eager Slang + CPU Eager Tape)


def _uses_eager_tape(x) -> bool:
    return isinstance(x, Tensor) and (
        isinstance(x, Parameter)
        or getattr(x, "_grad_fn", None) is not None
        or x._dtype_desc.name != "float32"
        or x.numel() == 0
    )


def _uses_eager_gpu_op(x) -> bool:
    if not isinstance(x, Tensor) or x.device != "gpu" or x.deferred:
        return False
    if x._run is not None or x._loss is not None or x.numel() == 0:
        return False
    from ._plan import _capture
    from .program import _capture_program

    return _capture.get() is None and _capture_program.get() is None


def _activation(input, kind, dim=None):
    from ._plan import _Symbol
    from . import modules
    if isinstance(input, _Symbol):
        return input.capture.unary(kind, input, dim)
    if not _uses_eager_tape(input) and not _uses_eager_gpu_op(input) and input.shape != ():
        return modules._FunctionalUnary(kind, dim)(input)

    x = input
    if x.device == "gpu":
        from ._gpu_ops import gpu_pointwise_binary, gpu_pointwise_unary, gpu_softmax

        if kind == "sigmoid":
            out = gpu_pointwise_unary(x, 10)
            return attach_grad_fn(out, (x,), lambda g: (g * out * (1.0 - out),), name="sigmoid")
        if kind == "tanh":
            out = gpu_pointwise_unary(x, 9)
            return attach_grad_fn(out, (x,), lambda g: (g * (1.0 - out * out),), name="tanh")
        if kind == "sin":
            out = gpu_pointwise_unary(x, 7)
            return attach_grad_fn(out, (x,), lambda g: (g * cos(x),), name="sin")
        if kind == "cos":
            out = gpu_pointwise_unary(x, 8)
            return attach_grad_fn(out, (x,), lambda g: (-g * sin(x),), name="cos")
        if kind == "square":
            return x * x
        if kind == "exp":
            out = gpu_pointwise_unary(x, 3)
            return attach_grad_fn(out, (x,), lambda g: (g * out,), name="exp")
        if kind == "log":
            out = gpu_pointwise_unary(x, 4)
            return attach_grad_fn(out, (x,), lambda g: (g / x,), name="log")
        if kind == "sqrt":
            out = gpu_pointwise_unary(x, 5)
            return attach_grad_fn(out, (x,), lambda g: (g * 0.5 / out,), name="sqrt")
        if kind == "relu":
            from ._gpu_ops import gpu_unary_vjp

            out = gpu_pointwise_unary(x, 11)

            def _relu_bwd(g: Tensor) -> tuple[Tensor | None]:
                if g.requires_grad:
                    zero_t = Tensor.zeros((1,), dtype=x._dtype_desc, device="gpu")
                    mask = gpu_pointwise_binary(x, zero_t, 10)
                    return (g * mask,)
                return (gpu_unary_vjp(x, g, 11),)

            return attach_grad_fn(out, (x,), _relu_bwd, name="relu")
        if kind == "silu":
            from ._gpu_ops import gpu_unary_vjp

            out = gpu_pointwise_unary(x, 12)

            def _silu_bwd(g: Tensor) -> tuple[Tensor | None]:
                if g.requires_grad:
                    sig = sigmoid(x)
                    return (g * sig * (1.0 + x * (1.0 - sig)),)
                return (gpu_unary_vjp(x, g, 12),)

            return attach_grad_fn(out, (x,), _silu_bwd, name="silu")
        if kind in ("softmax", "log_softmax"):
            from ._gpu_ops import gpu_softmax_bwd

            axis = -1 if dim is None else int(dim)
            is_log = kind == "log_softmax"
            out = gpu_softmax(x, axis, log_mode=is_log)
            if not is_log:

                def _softmax_bwd(g: Tensor) -> tuple[Tensor | None]:
                    if g.requires_grad:
                        return (out * (g - (g * out).sum(dim=axis, keepdim=True)),)
                    return (gpu_softmax_bwd(out, g, axis, log_mode=False),)

                return attach_grad_fn(out, (x,), _softmax_bwd, name="softmax")

            def _log_softmax_bwd(g: Tensor) -> tuple[Tensor | None]:
                if g.requires_grad:
                    return (g - exp(out) * g.sum(dim=axis, keepdim=True),)
                return (gpu_softmax_bwd(out, g, axis, log_mode=True),)

            return attach_grad_fn(out, (x,), _log_softmax_bwd, name="log_softmax")

    arr = x.numpy().astype(np.float32, copy=False)
    if kind == "sigmoid":
        s_np = 1.0 / (1.0 + np.exp(-np.clip(arr, -80.0, 80.0)))
        out = _wrap_like(s_np, x)
        return attach_grad_fn(out, (x,), lambda g: (g * out * (1.0 - out),), name="sigmoid")
    if kind == "tanh":
        t_np = np.tanh(arr)
        out = _wrap_like(t_np, x)
        return attach_grad_fn(out, (x,), lambda g: (g * (1.0 - out * out),), name="tanh")
    if kind == "sin":
        out = _wrap_like(np.sin(arr), x)
        return attach_grad_fn(out, (x,), lambda g: (g * cos(x),), name="sin")
    if kind == "cos":
        out = _wrap_like(np.cos(arr), x)
        return attach_grad_fn(out, (x,), lambda g: (-g * sin(x),), name="cos")
    if kind == "square":
        return x * x
    if kind == "exp":
        out = _wrap_like(np.exp(arr), x)
        return attach_grad_fn(out, (x,), lambda g: (g * out,), name="exp")
    if kind == "log":
        out = _wrap_like(np.log(arr), x)
        return attach_grad_fn(out, (x,), lambda g: (g / x,), name="log")
    if kind == "sqrt":
        out = _wrap_like(np.sqrt(arr), x)
        return attach_grad_fn(out, (x,), lambda g: (g * 0.5 / out,), name="sqrt")
    if kind == "relu":
        out = _wrap_like(np.maximum(0.0, arr), x)
        mask = _wrap_like((arr > 0.0).astype(np.float32), x)
        return attach_grad_fn(out, (x,), lambda g: (g * mask,), name="relu")
    if kind == "silu":
        sig = sigmoid(x)
        return x * sig
    if kind in ("softmax", "log_softmax"):
        axis = -1 if dim is None else int(dim)
        shifted = arr - np.max(arr, axis=axis, keepdims=True)
        exps = np.exp(shifted)
        sums = np.sum(exps, axis=axis, keepdims=True)
        if kind == "softmax":
            sm = exps / sums
            out = _wrap_like(sm, x)
            return attach_grad_fn(out, (x,), lambda g: (out * (g - (g * out).sum(dim=axis, keepdim=True)),), name="softmax")
        lsm = shifted - np.log(sums)
        out = _wrap_like(lsm, x)
        return attach_grad_fn(out, (x,), lambda g: (g - exp(out) * g.sum(dim=axis, keepdim=True),), name="log_softmax")
    return modules._FunctionalUnary(kind, dim)(input)


def sigmoid(input):
    return _activation(input, "sigmoid")


def tanh(input):
    return _activation(input, "tanh")


def sin(input):
    return _activation(input, "sin")


def cos(input):
    return _activation(input, "cos")


def square(input):
    return _activation(input, "square")


def exp(input):
    return _activation(input, "exp")


def log(input):
    return _activation(input, "log")


def sqrt(input):
    return _activation(input, "sqrt")


def floor(input: Tensor) -> Tensor:
    if input.device == "gpu":
        from ._gpu_ops import gpu_pointwise_unary

        out = gpu_pointwise_unary(input, 18)
    else:
        out = Tensor(np.floor(input.detach().numpy()).astype(np.float32), dtype=input._dtype_desc, device="cpu")
    if input.requires_grad and input._dtype_desc.can_require_grad:
        return attach_grad_fn(out, (input,), lambda g: (Tensor.zeros(input.shape, dtype=input._dtype_desc, device=input.device),), name="floor")
    return out


def ceil(input: Tensor) -> Tensor:
    if input.device == "gpu":
        from ._gpu_ops import gpu_pointwise_unary

        out = gpu_pointwise_unary(input, 19)
    else:
        out = Tensor(np.ceil(input.detach().numpy()).astype(np.float32), dtype=input._dtype_desc, device="cpu")
    if input.requires_grad and input._dtype_desc.can_require_grad:
        return attach_grad_fn(out, (input,), lambda g: (Tensor.zeros(input.shape, dtype=input._dtype_desc, device=input.device),), name="ceil")
    return out


def relu(input, inplace=False):
    if inplace:
        raise NotImplementedError("activations produce a new value; inplace=True is unsupported")
    return _activation(input, "relu")


def silu(input, inplace=False):
    if inplace:
        raise NotImplementedError("activations produce a new value; inplace=True is unsupported")
    return _activation(input, "silu")


def gelu(input, approximate: str = "none"):
    from ._plan import _Symbol
    if approximate not in ("none", "tanh"):
        raise ValueError("gelu approximate must be 'none' or 'tanh'")
    is_tanh = approximate == "tanh"
    if isinstance(input, _Symbol):
        return input.capture.unary("gelu", input, options=(1.0,) if is_tanh else ())
    x = input
    if isinstance(x, Tensor) and x.device == "gpu":
        from ._gpu_ops import gpu_pointwise_unary, gpu_unary_vjp

        out = gpu_pointwise_unary(x, 13, p0=1.0 if is_tanh else 0.0)
        vjp_code = 20 if is_tanh else 13

        def _gelu_gpu_bwd(g: Tensor) -> tuple[Tensor | None]:
            if g.requires_grad:
                if is_tanh:
                    c = 0.7978845608028654
                    inner = c * (x + 0.044715 * x * x * x)
                    th = tanh(inner)
                    d_inner = c * (1.0 + 0.134145 * x * x)
                    return (g * (0.5 * (1.0 + th) + 0.5 * x * (1.0 - th * th) * d_inner),)
                inv_sqrt2 = 0.7071067811865475
                inv_sqrt2pi = 0.3989422804014327
                u = x * inv_sqrt2
                au = abs(u)
                t = 1.0 / (1.0 + 0.3275911 * au)
                poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t) + 0.254829592) * t
                erf_u = where(u >= 0.0, 1.0, -1.0) * (1.0 - poly * exp(-(au * au)))
                pdf = inv_sqrt2pi * exp(-0.5 * x * x)
                return (g * (0.5 * (1.0 + erf_u) + x * pdf),)
            return (gpu_unary_vjp(x, g, vjp_code),)

        return attach_grad_fn(out, (x,), _gelu_gpu_bwd, name="gelu")
    if is_tanh:
        c = 0.7978845608028654
        inner = c * (x + 0.044715 * x * x * x)
        return 0.5 * x * (1.0 + tanh(inner))
    if isinstance(x, Tensor):
        inv_sqrt2 = 0.7071067811865475
        inv_sqrt2pi = 0.3989422804014327
        x_np = x._eager_np()
        x_f64 = x_np.astype(np.float64, copy=False)
        u = x_f64 * inv_sqrt2
        au = np.abs(u)
        t = 1.0 / (1.0 + 0.3275911 * au)
        poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t) + 0.254829592) * t
        erf_u = np.where(u >= 0.0, 1.0, -1.0) * (1.0 - poly * np.exp(-au * au))
        out_np = (0.5 * x_f64 * (1.0 + erf_u)).astype(x._dtype_desc.np_compute_dtype, copy=False)
        out = Tensor(out_np, dtype=x._dtype_desc, device="cpu")

        def _gelu_cpu_bwd(g: Tensor) -> tuple[Tensor | None]:
            if g.requires_grad:
                u_t = x * inv_sqrt2
                au_t = abs(u_t)
                t_t = 1.0 / (1.0 + 0.3275911 * au_t)
                poly_t = (((((1.061405429 * t_t - 1.453152027) * t_t + 1.421413741) * t_t - 0.284496736) * t_t) + 0.254829592) * t_t
                erf_t = where(u_t >= 0.0, 1.0, -1.0) * (1.0 - poly_t * exp(-(au_t * au_t)))
                pdf_t = inv_sqrt2pi * exp(-0.5 * x * x)
                return (g * (0.5 * (1.0 + erf_t) + x * pdf_t),)
            g_np = g._eager_np().astype(np.float64, copy=False)
            grad_np = (g_np * (0.5 * (1.0 + erf_u) + x_f64 * inv_sqrt2pi * np.exp(-0.5 * x_f64 * x_f64))).astype(
                x._dtype_desc.np_compute_dtype, copy=False
            )
            return (Tensor(grad_np, dtype=x._dtype_desc, device="cpu"),)

        return attach_grad_fn(out, (x,), _gelu_cpu_bwd, name="gelu")
    import math as _math
    return 0.5 * x * (1.0 + _math.erf(x * 0.7071067811865475))


def swiglu(x: Tensor, gate: Tensor | None = None) -> Tensor:
    """SwiGLU activation: ``silu(gate) * x`` (or splits last axis in half if ``gate is None``)."""
    from ._plan import _Symbol, _capture

    if isinstance(x, _Symbol) or isinstance(gate, _Symbol) or _capture.get() is not None:
        if gate is None:
            d = x.shape[-1]
            if d % 2 != 0:
                raise ValueError("Single-argument swiglu requires an even trailing dimension")
            half = d // 2
            sl_a = [slice(None)] * len(x.shape)
            sl_b = [slice(None)] * len(x.shape)
            sl_a[-1] = slice(0, half)
            sl_b[-1] = slice(half, d)
            return silu(x[tuple(sl_a)]) * x[tuple(sl_b)]
        return silu(gate) * x

    if gate is None:
        d = x.shape[-1]
        if d % 2 != 0:
            raise ValueError("Single-argument swiglu requires an even trailing dimension")
        half = d // 2
        sl_a = [slice(None)] * x.ndim
        sl_b = [slice(None)] * x.ndim
        sl_a[-1] = slice(0, half)
        sl_b[-1] = slice(half, d)
        gate_part = x[tuple(sl_a)]
        val_part = x[tuple(sl_b)]
        if x.device == "gpu":
            from ._gpu_ops import gpu_cat, gpu_swiglu_bwd, gpu_swiglu_fwd

            out = gpu_swiglu_fwd(gate_part, val_part)

            def _swiglu1_bwd(g: Tensor) -> tuple[Tensor | None]:
                if g.requires_grad:
                    sig = sigmoid(gate_part)
                    dg = g * val_part * sig * (1.0 + gate_part * (1.0 - sig))
                    dv = g * (gate_part * sig)
                    return (cat([dg, dv], dim=-1),)
                dg, dv = gpu_swiglu_bwd(gate_part, val_part, g, need_dgate=True, need_dval=True)
                return (gpu_cat([dg, dv], x.ndim - 1),)

            return attach_grad_fn(out, (x,), _swiglu1_bwd, name="swiglu")
        return silu(gate_part) * val_part

    if x.device == "gpu" and gate.device == "gpu" and x.shape == gate.shape:
        from ._gpu_ops import gpu_swiglu_bwd, gpu_swiglu_fwd

        out = gpu_swiglu_fwd(gate, x)

        def _swiglu2_bwd(g: Tensor) -> tuple[Tensor | None, Tensor | None]:
            if g.requires_grad:
                sig = sigmoid(gate)
                dx = (g * (gate * sig)) if x.requires_grad else None
                dg = (g * x * sig * (1.0 + gate * (1.0 - sig))) if gate.requires_grad else None
                return dx, dg
            dg, dx = gpu_swiglu_bwd(gate, x, g, need_dgate=gate.requires_grad, need_dval=x.requires_grad)
            return dx, dg

        return attach_grad_fn(out, (x, gate), _swiglu2_bwd, name="swiglu")
    return silu(gate) * x


def dropout(input: Tensor, p: float = 0.5, training: bool = True, inplace: bool = False) -> Tensor:
    if inplace:
        raise NotImplementedError("activations produce a new value; inplace=True is unsupported")
    if not (0.0 <= p <= 1.0):
        raise ValueError("dropout probability must be in [0, 1]")
    from ._plan import _Symbol
    if not training or p == 0.0:
        return input
    if isinstance(input, _Symbol):
        return input.capture.dropout(input, p)
    if p == 1.0:
        return input * 0.0
    from ._random import _uniform

    keep = 1.0 - p
    samples = _uniform(input.shape, 0.0, 1.0, input.device, parameter=False)
    if input.device == "gpu":
        from ._gpu_ops import gpu_pointwise_binary

        thr = Tensor(np.array([keep], dtype=np.float32), device="gpu")
        mask = gpu_pointwise_binary(samples, thr, 8, out_dtype=input._dtype_desc) * (1.0 / keep)
        return input * mask
    mask_np = (samples.numpy() < keep).astype(np.float32) / keep
    mask = _wrap_like(mask_np, input)
    return input * mask


def elu(input, alpha=1.0, inplace=False):
    from ._plan import _Symbol
    from .modules import ELU
    if inplace:
        raise NotImplementedError("static activations produce a new value; inplace=True is unsupported")
    return input.capture.unary("elu", input, options=(alpha,)) if isinstance(input, _Symbol) else ELU(alpha)(input)


def clamp(input, min=None, max=None, *, out=None):
    from ._plan import _Symbol
    from .modules import _FunctionalUnary
    if out is not None or isinstance(min, (Tensor, _Symbol)) or isinstance(max, (Tensor, _Symbol)):
        raise NotImplementedError("clamp uses scalar bounds and a new output value")
    if isinstance(input, _Symbol):
        return input.capture.unary("clamp", input, options=(min, max))
    if _uses_eager_tape(input) or _uses_eager_gpu_op(input) or input.shape == ():
        if input.device == "gpu":
            from ._gpu_ops import gpu_pointwise_binary, gpu_pointwise_unary

            out_t = gpu_pointwise_unary(
                input,
                15,
                0.0 if min is None else float(min),
                0.0 if max is None else float(max),
                has_min=min is not None,
                has_max=max is not None,
            )
            mask_t = ones_like(input)
            if min is not None:
                mask_t = mask_t * gpu_pointwise_binary(input, Tensor(np.array([float(min)], dtype=np.float32), device="gpu"), 11, out_dtype=input._dtype_desc)
            if max is not None:
                mask_t = mask_t * gpu_pointwise_binary(input, Tensor(np.array([float(max)], dtype=np.float32), device="gpu"), 9, out_dtype=input._dtype_desc)
            return attach_grad_fn(out_t, (input,), lambda g: (g * mask_t,), name="clamp")
        arr = input.numpy().astype(np.float32, copy=False)
        clipped = np.clip(arr, -np.inf if min is None else min, np.inf if max is None else max)
        out_t = _wrap_like(clipped, input)
        active = np.ones_like(arr, dtype=np.float32)
        if min is not None:
            active *= (arr >= min)
        if max is not None:
            active *= (arr <= max)
        mask_t = _wrap_like(active, input)
        return attach_grad_fn(out_t, (input,), lambda g: (g * mask_t,), name="clamp")
    return _FunctionalUnary("clamp", options=(min, max))(input)


def _extremum(input, other, kind, out):
    from ._plan import _Symbol
    from .modules import _FunctionalBinary
    if out is not None:
        raise NotImplementedError("extrema produce a new output value")
    if not isinstance(input, (Tensor, _Symbol)) or not isinstance(other, (Tensor, _Symbol)):
        raise TypeError("minimum/maximum require two Tensor operands")
    if isinstance(input, _Symbol) or isinstance(other, _Symbol):
        cap = input.capture if isinstance(input, _Symbol) else other.capture
        return cap.binary(kind, input, other)
    if _uses_eager_tape(input) or _uses_eager_tape(other) or (_uses_eager_gpu_op(input) and _uses_eager_gpu_op(other)):
        if input.device == "gpu":
            from ._gpu_ops import gpu_pointwise_binary

            out_t = gpu_pointwise_binary(input, other, 5 if kind == "minimum" else 6)
            strict = gpu_pointwise_binary(input, other, 8 if kind == "minimum" else 10, out_dtype=input._dtype_desc)
            tie = gpu_pointwise_binary(input, other, 7, out_dtype=input._dtype_desc) * 0.5
            ma = strict + tie
            mb = 1.0 - ma
            return attach_grad_fn(
                out_t,
                (input, other),
                lambda g: (
                    _unbroadcast(g * ma, input.shape, create_graph=g.requires_grad),
                    _unbroadcast(g * mb, other.shape, create_graph=g.requires_grad),
                ),
                name=kind,
            )
        a_np, b_np = input.numpy().astype(np.float32, copy=False), other.numpy().astype(np.float32, copy=False)
        res = np.minimum(a_np, b_np) if kind == "minimum" else np.maximum(a_np, b_np)
        out_t = _wrap_like(res, input)
        if kind == "minimum":
            ma = np.where(a_np < b_np, 1.0, np.where(a_np == b_np, 0.5, 0.0)).astype(np.float32)
        else:
            ma = np.where(a_np > b_np, 1.0, np.where(a_np == b_np, 0.5, 0.0)).astype(np.float32)
        mb = (1.0 - ma).astype(np.float32)
        return attach_grad_fn(
            out_t,
            (input, other),
            lambda g: (
                _unbroadcast(g * _wrap_like(ma, input), input.shape, create_graph=g.requires_grad),
                _unbroadcast(g * _wrap_like(mb, other), other.shape, create_graph=g.requires_grad),
            ),
            name=kind,
        )
    return _FunctionalBinary(kind)(input, other)


def minimum(input, other, *, out=None):
    return _extremum(input, other, "minimum", out)


def maximum(input, other, *, out=None):
    return _extremum(input, other, "maximum", out)


def _floating(input, dtype):
    from ._tensor import _check_float_options
    _check_float_options(dtype, input.device)
    if dtype is not None:
        input = input.to(dtype=dtype)
    return input


def softmax(input, dim=None, _stacklevel=3, dtype=None):
    return _activation(_floating(input, dtype), "softmax", dim)


def log_softmax(input, dim=None, _stacklevel=3, dtype=None):
    return _activation(_floating(input, dtype), "log_softmax", dim)


# Linear algebra and normalizations (RMSNorm, LayerNorm, GroupNorm, BatchNorm)


def linear(input: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    from ._plan import _Symbol, _capture
    if isinstance(input, _Symbol) or _capture.get() is not None:
        cap = input.capture if isinstance(input, _Symbol) else _capture.get()
        out = cap.matmul(input, transpose(cap.materialize(weight), -2, -1))
        if bias is not None:
            out = out + bias
        return out
    if input.device == "gpu" and not input._dtype_desc.is_complex and not weight._dtype_desc.is_complex:
        from ._gpu_ops import gpu_matmul_raw_f32

        out_dt = get_autocast_dtype() if is_autocast_enabled("gpu") else input._dtype_desc
        in_2d = input.reshape((-1, input.shape[-1])) if input.ndim != 2 else input
        y_2d = gpu_matmul_raw_f32(in_2d, weight, trans_a=False, trans_b=True, bias_t=bias, out_dtype=out_dt)
        out = y_2d.reshape((*input.shape[:-1], weight.shape[0])) if input.ndim != 2 else y_2d

        def _lin_bwd(grad_out: Tensor) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
            from .linalg import matmul as _mm

            dx = _mm(grad_out, weight) if input.requires_grad else None
            dw = None
            if weight.requires_grad:
                g_flat = grad_out.reshape((-1, grad_out.shape[-1]))
                x_flat = input.reshape((-1, input.shape[-1]))
                dw = _mm(g_flat.mT, x_flat)
            db = None
            if bias is not None and bias.requires_grad:
                reduce_axes = tuple(range(grad_out.ndim - 1))
                db = grad_out.sum(dim=reduce_axes) if reduce_axes else grad_out
            return dx, dw, db

        return attach_grad_fn(out, (input, weight, bias), _lin_bwd, name="linear")

    from .linalg import matmul
    out = matmul(input, weight.mT)
    if bias is not None:
        out = out + bias
    return out


_COOPVEC_ACT_CODES = {None: 0, "none": 0, "relu": 1, "silu": 2, "gelu": 3}


def coopvec_linear(
    input: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    *,
    activation: str | None = None,
) -> Tensor:
    """Evaluate a compact linear projection using VK_NV_cooperative_vector when supported, with automatic portable fallback."""
    from ._grad import is_grad_enabled
    from ._plan import _Symbol

    if activation not in _COOPVEC_ACT_CODES:
        raise ValueError(f"Unsupported coopvec_linear activation: {activation!r}")
    act_code = _COOPVEC_ACT_CODES[activation]
    needs_grad = is_grad_enabled() and any(
        isinstance(t, Tensor) and t.requires_grad for t in (input, weight, bias)
    )
    if isinstance(input, _Symbol) or isinstance(weight, _Symbol) or isinstance(bias, _Symbol) or input.device != "gpu" or needs_grad:
        y = linear(input, weight, bias)
        if act_code == 1:
            return relu(y)
        if act_code == 2:
            return silu(y)
        if act_code == 3:
            return gelu(y)
        return y

    from ._gpu_ops import gpu_coopvec_linear_f16

    out_dt = get_autocast_dtype() if is_autocast_enabled("gpu") else input._dtype_desc
    return gpu_coopvec_linear_f16(input, weight, bias, act_code=act_code, out_dtype=out_dt)


def matmul(a: Tensor, b: Tensor) -> Tensor:
    from .linalg import matmul as _mm
    return _mm(a, b)


def bmm(a: Tensor, b: Tensor) -> Tensor:
    from .linalg import bmm as _bmm
    return _bmm(a, b)


def einsum(subscripts: str, *operands: Tensor) -> Tensor:
    from .linalg import einsum as _es
    return _es(subscripts, *operands)


def rms_norm(
    x: Tensor,
    normalized_shape: int | tuple[int, ...],
    weight: Tensor | None = None,
    eps: float = 1e-6,
) -> Tensor:
    from ._plan import _Symbol, _capture
    norm_dims = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
    axes = tuple(range(x.ndim - len(norm_dims), x.ndim))
    cap = x.capture if isinstance(x, _Symbol) else _capture.get()
    if (
        cap is not None
        and len(x.shape) >= len(norm_dims)
        and x.shape[len(x.shape) - len(norm_dims) :] == norm_dims
        and weight is not None
        and isinstance(weight, Tensor)
        and id(weight) in cap.slots
        and math.prod(weight.shape) == math.prod(norm_dims)
    ):
        return cap.rms_norm(x, weight, math.prod(norm_dims), float(eps))
    if (
        not isinstance(x, _Symbol)
        and x.device == "gpu"
        and x.ndim >= len(norm_dims)
        and x.shape[x.ndim - len(norm_dims) :] == norm_dims
        and x.numel() > 0
        and (weight is None or weight.shape == norm_dims)
    ):
        from ._gpu_ops import gpu_rms_norm_bwd, gpu_rms_norm_fwd

        norm_size = math.prod(norm_dims)
        out_dt = get_autocast_dtype() if is_autocast_enabled("gpu") else x._dtype_desc
        out, rstd_t = gpu_rms_norm_fwd(x, weight, norm_size, float(eps), out_dtype=out_dt)

        def _rms_gpu_bwd(g: Tensor) -> tuple[Tensor | None, Tensor | None]:
            if g.requires_grad:
                ms_c = (x * x).mean(dim=axes, keepdim=True)
                inv_r = 1.0 / sqrt(ms_c + float(eps))
                gw = g * weight if weight is not None else g
                dx_c = (gw * inv_r - x * (inv_r * inv_r * inv_r) * (gw * x).mean(dim=axes, keepdim=True)) if x.requires_grad else None
                red_ax = tuple(range(x.ndim - len(norm_dims)))
                dw_part = g * x * inv_r
                dw_c = (dw_part.sum(dim=red_ax) if red_ax else dw_part) if (weight is not None and weight.requires_grad) else None
                return dx_c, dw_c
            return gpu_rms_norm_bwd(
                x,
                weight,
                g,
                rstd_t,
                norm_size,
                need_dx=x.requires_grad,
                need_dw=(weight is not None and weight.requires_grad),
            )

        return attach_grad_fn(out, (x, weight), _rms_gpu_bwd, name="rms_norm")

    ms = (x * x).mean(dim=axes, keepdim=True)
    normed = x / sqrt(ms + float(eps))
    return normed * weight if weight is not None else normed


def layer_norm(
    x: Tensor,
    normalized_shape: int | tuple[int, ...],
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    eps: float = 1e-5,
) -> Tensor:
    from ._plan import _Symbol, _capture
    norm_dims = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
    axes = tuple(range(x.ndim - len(norm_dims), x.ndim))
    cap = x.capture if isinstance(x, _Symbol) else _capture.get()
    if (
        cap is not None
        and len(x.shape) >= len(norm_dims)
        and x.shape[len(x.shape) - len(norm_dims) :] == norm_dims
        and weight is not None
        and isinstance(weight, Tensor)
        and id(weight) in cap.slots
        and math.prod(weight.shape) == math.prod(norm_dims)
        and (
            bias is None
            or (isinstance(bias, Tensor) and id(bias) in cap.slots and math.prod(bias.shape) == math.prod(norm_dims))
        )
    ):
        return cap.layer_norm(x, weight, bias, math.prod(norm_dims), float(eps))
    if (
        not isinstance(x, _Symbol)
        and x.device == "gpu"
        and x.ndim >= len(norm_dims)
        and x.shape[x.ndim - len(norm_dims) :] == norm_dims
        and x.numel() > 0
        and (weight is None or weight.shape == norm_dims)
        and (bias is None or bias.shape == norm_dims)
    ):
        from ._gpu_ops import gpu_layer_norm_bwd, gpu_layer_norm_fwd

        norm_size = math.prod(norm_dims)
        out_dt = get_autocast_dtype() if is_autocast_enabled("gpu") else x._dtype_desc
        out, mean_t, rstd_t = gpu_layer_norm_fwd(x, weight, bias, norm_size, float(eps), out_dtype=out_dt)

        def _ln_gpu_bwd(g: Tensor) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
            if g.requires_grad:
                mu_c = x.mean(dim=axes, keepdim=True)
                cent = x - mu_c
                inv_r = 1.0 / sqrt((cent * cent).mean(dim=axes, keepdim=True) + float(eps))
                xhat = cent * inv_r
                gw = g * weight if weight is not None else g
                dx_c = (inv_r * (gw - gw.mean(dim=axes, keepdim=True) - xhat * (gw * xhat).mean(dim=axes, keepdim=True))) if x.requires_grad else None
                red_ax = tuple(range(x.ndim - len(norm_dims)))
                dw_c = ((g * xhat).sum(dim=red_ax) if red_ax else (g * xhat)) if (weight is not None and weight.requires_grad) else None
                db_c = (g.sum(dim=red_ax) if red_ax else g) if (bias is not None and bias.requires_grad) else None
                return dx_c, dw_c, db_c
            return gpu_layer_norm_bwd(
                x,
                weight,
                bias,
                g,
                mean_t,
                rstd_t,
                norm_size,
                need_dx=x.requires_grad,
                need_dw=(weight is not None and weight.requires_grad),
                need_db=(bias is not None and bias.requires_grad),
            )

        return attach_grad_fn(out, (x, weight, bias), _ln_gpu_bwd, name="layer_norm")

    mu = x.mean(dim=axes, keepdim=True)
    centered = x - mu
    var_val = (centered * centered).mean(dim=axes, keepdim=True)
    normed = centered / sqrt(var_val + float(eps))
    if weight is not None:
        normed = normed * weight
    if bias is not None:
        normed = normed + bias
    return normed


def group_norm(
    x: Tensor,
    num_groups: int,
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    eps: float = 1e-5,
) -> Tensor:
    if x.ndim < 2 or x.shape[1] % num_groups != 0:
        raise ValueError(f"group_norm channels ({x.shape[1] if x.ndim >= 2 else 0}) must be divisible by num_groups ({num_groups})")
    B, C = x.shape[0], x.shape[1]
    spatial = x.shape[2:]
    grouped = reshape(x, (B, num_groups, (C // num_groups) * max(1, math.prod(spatial))))
    mu = grouped.mean(dim=-1, keepdim=True)
    centered = grouped - mu
    v = (centered * centered).mean(dim=-1, keepdim=True)
    normed = reshape(centered / sqrt(v + float(eps)), x.shape)
    bcast_shape = (1, C, *((1,) * len(spatial)))
    if weight is not None:
        normed = normed * reshape(weight, bcast_shape)
    if bias is not None:
        normed = normed + reshape(bias, bcast_shape)
    return normed


def batch_norm(
    x: Tensor,
    running_mean: Tensor | None,
    running_var: Tensor | None,
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    training: bool = False,
    momentum: float = 0.1,
    eps: float = 1e-5,
) -> Tensor:
    from ._plan import _Symbol
    C = x.shape[1]
    reduce_axes = (0, *range(2, x.ndim))
    bcast_shape = (1, C, *((1,) * (x.ndim - 2)))
    if isinstance(x, _Symbol):
        cap = x.capture
        if training and running_mean is not None and running_var is not None:
            raise NotImplementedError("static batch_norm cannot update running statistics; use Module.eager()")
        if training or running_mean is None or running_var is None:
            batch_mu = x.mean(dim=reduce_axes, keepdim=False)
            centered = x - reshape(batch_mu, bcast_shape)
            batch_var = (centered * centered).mean(dim=reduce_axes, keepdim=False)
            normed = centered / sqrt(reshape(batch_var, bcast_shape) + float(eps))
        else:
            rm_s = cap.materialize(running_mean)
            rv_s = cap.materialize(running_var)
            normed = (x - reshape(rm_s, bcast_shape)) / sqrt(reshape(rv_s, bcast_shape) + float(eps))
        if weight is not None:
            normed = normed * reshape(cap.materialize(weight), bcast_shape)
        if bias is not None:
            normed = normed + reshape(cap.materialize(bias), bcast_shape)
        return normed

    if training or running_mean is None or running_var is None:
        batch_mu = x.mean(dim=reduce_axes, keepdim=False)
        centered = x - reshape(batch_mu, bcast_shape)
        batch_var = (centered * centered).mean(dim=reduce_axes, keepdim=False)
        if training and running_mean is not None and running_var is not None:
            n = x.numel() // max(1, C)
            bessel = float(n) / float(max(1, n - 1))
            if running_mean.device == "gpu":
                rm_next = running_mean.detach() * (1.0 - momentum) + batch_mu.detach() * momentum
                rv_next = running_var.detach() * (1.0 - momentum) + batch_var.detach() * (momentum * bessel)
                running_mean.copy_(rm_next)
                running_var.copy_(rv_next)
            else:
                unbiased_var = batch_var.detach().numpy() * bessel
                rm_np = (1.0 - momentum) * running_mean.numpy() + momentum * batch_mu.detach().numpy()
                rv_np = (1.0 - momentum) * running_var.numpy() + momentum * unbiased_var
                running_mean._writable_cpu_numpy()[...] = rm_np
                running_var._writable_cpu_numpy()[...] = rv_np
        normed = centered / sqrt(reshape(batch_var, bcast_shape) + float(eps))
    else:
        normed = (x - reshape(running_mean, bcast_shape)) / sqrt(reshape(running_var, bcast_shape) + float(eps))
    if weight is not None:
        normed = normed * reshape(weight, bcast_shape)
    if bias is not None:
        normed = normed + reshape(bias, bcast_shape)
    return normed


# Embedding, Attention & RoPE


def embedding(indices: Tensor, weight: Tensor, padding_idx: int | None = None) -> Tensor:
    from ._plan import _Symbol, _capture
    if isinstance(indices, _Symbol) or _capture.get() is not None:
        cap = indices.capture if isinstance(indices, _Symbol) else _capture.get()
        return cap.embedding(indices, weight, padding_idx=padding_idx)

    if indices.device != weight.device:
        raise ValueError("embedding indices and weight must reside on the same device")
    if not indices._dtype_desc.name.startswith(("int", "uint")) or indices._dtype_desc.is_subbyte:
        raise TypeError("embedding indices must have an integer dtype of at least 8 bits")
    if weight.ndim != 2:
        raise ValueError("embedding weight must have rank 2")
    if weight.device == "gpu":
        from ._gpu_ops import gpu_embedding_bwd, gpu_embedding_fwd

        num_emb, emb_dim = weight.shape
        out, idx_i32 = gpu_embedding_fwd(indices, weight, padding_idx)

        def _gpu_bwd(grad_out: Tensor) -> tuple[None, Tensor | None]:
            if not weight.requires_grad:
                return None, None
            dw = gpu_embedding_bwd(idx_i32, grad_out, num_emb, emb_dim, padding_idx, weight._dtype_desc)
            return None, dw

        return attach_grad_fn(out, (indices, weight), _gpu_bwd, name="embedding")

    idx_np = indices.numpy()
    w_np = weight.numpy()
    num_emb, emb_dim = w_np.shape
    if np.any((idx_np < 0) | (idx_np >= num_emb)):
        raise IndexError(f"embedding index out of range [0, {num_emb})")
    idx_np = idx_np.astype(np.int64)
    out_np = w_np[idx_np]
    if padding_idx is not None:
        out_np = np.where((idx_np == padding_idx)[..., None], 0.0, out_np)
    out = _wrap_like(out_np, weight)

    def _bwd(grad_out: Tensor) -> tuple[None, Tensor | None]:
        if not weight.requires_grad:
            return None, None
        g_np = grad_out.numpy().reshape(-1, emb_dim)
        flat_idx = idx_np.reshape(-1)
        dw_np = np.zeros_like(w_np)
        if padding_idx is not None:
            keep = flat_idx != padding_idx
            np.add.at(dw_np, flat_idx[keep], g_np[keep])
        else:
            np.add.at(dw_np, flat_idx, g_np)
        return None, _wrap_like(dw_np, weight)

    return attach_grad_fn(out, (indices, weight), _bwd, name="embedding")


def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attn_mask: Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> Tensor:
    from .attention import scaled_dot_product_attention as _sdpa
    return _sdpa(
        query,
        key,
        value,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
    )


def apply_rotary_pos_emb(x: Tensor, cos_cache: Tensor, sin_cache: Tensor) -> Tensor:
    from .attention import apply_rotary_pos_emb as _rope
    return _rope(x, cos_cache, sin_cache)


# Spatial convolutions (1D / 2D / 3D + transposed), pooling, and interpolate


def _ntuple(val, n: int) -> tuple[int, ...]:
    return (int(val),) * n if isinstance(val, int) else tuple(int(v) for v in val)


def _im2col_nd(x_pad: np.ndarray, k_dims: tuple[int, ...], s_dims: tuple[int, ...], d_dims: tuple[int, ...], out_dims: tuple[int, ...]) -> np.ndarray:
    B, C = x_pad.shape[:2]
    spatial_strides = x_pad.strides[2:]
    view_shape = (B, C, *out_dims, *k_dims)
    view_strides = (
        x_pad.strides[0],
        x_pad.strides[1],
        *(st * s for st, s in zip(spatial_strides, s_dims)),
        *(st * d for st, d in zip(spatial_strides, d_dims)),
    )
    return np.lib.stride_tricks.as_strided(x_pad, shape=view_shape, strides=view_strides)


def _conv_nd(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    stride,
    padding,
    dilation,
    groups: int,
    spatial_rank: int,
) -> Tensor:
    s_dims = _ntuple(stride, spatial_rank)
    d_dims = _ntuple(dilation, spatial_rank)
    k_dims = weight.shape[2:]
    if isinstance(padding, str):
        if padding == "valid":
            p_dims = (0,) * spatial_rank
        elif padding == "same":
            p_dims = tuple(((k - 1) * d) // 2 for k, d in zip(k_dims, d_dims))
        else:
            raise ValueError(f"Unsupported padding string: {padding!r}")
    else:
        p_dims = _ntuple(padding, spatial_rank)

    B, Cin = x.shape[:2]
    Cout, Cin_g = weight.shape[:2]
    if Cin != Cin_g * groups or Cout % groups != 0:
        raise ValueError("Incompatible convolution channel/group dimensions")
    Cout_g = Cout // groups

    in_dims = x.shape[2:]
    out_dims = tuple((in_dims[i] + 2 * p_dims[i] - (k_dims[i] - 1) * d_dims[i] - 1) // s_dims[i] + 1 for i in range(spatial_rank))
    if any(o <= 0 for o in out_dims):
        raise ValueError(f"Convolution output shape {out_dims} is non-positive")

    out_dt = get_autocast_dtype() if (is_autocast_enabled(x.device) and x._dtype_desc.is_floating_point) else x._dtype_desc

    if x.device == "gpu":
        from ._gpu_ops import _tensor_f32_gpu, gpu_col2im_nd, gpu_im2col_nd, gpu_matmul_raw_f32

        xf, _ = _tensor_f32_gpu(x)
        wf, _ = _tensor_f32_gpu(weight)
        out_sp = math.prod(out_dims)
        k_prod = Cin_g * math.prod(k_dims)
        cols = gpu_im2col_nd(xf, in_dims, out_dims, k_dims, s_dims, p_dims, d_dims, groups)  # (B, G, out_sp, k_prod)
        w_3d = wf.reshape((1, groups, Cout_g, k_prod))
        # (B, G, out_sp, k_prod) @ (1, G, k_prod, Cout_g) -> (B, G, out_sp, Cout_g)
        y_bgoc = gpu_matmul_raw_f32(cols, w_3d, trans_a=False, trans_b=True, out_dtype=_f32)
        y_f32 = y_bgoc.transpose(-2, -1).contiguous().reshape((B, Cout, *out_dims))
        if bias is not None:
            bf, _ = _tensor_f32_gpu(bias)
            y_f32 = y_f32 + bf.reshape((1, Cout, *((1,) * spatial_rank)))
        out = y_f32.to(dtype=out_dt) if out_dt.name != "float32" else y_f32

        def _gpu_bwd(grad_out: Tensor) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
            dyf, _ = _tensor_f32_gpu(grad_out)
            dy_bgco = dyf.reshape((B, groups, Cout_g, out_sp))
            dx = dw = db = None
            if weight.requires_grad:
                # (B, G, Cout_g, out_sp) @ (B, G, out_sp, k_prod) -> (B, G, Cout_g, k_prod), sum over B
                dw_bg = gpu_matmul_raw_f32(dy_bgco, cols, trans_a=False, trans_b=False, out_dtype=_f32)
                dw_g = dw_bg.sum(dim=0, keepdim=False).reshape(weight.shape)
                dw = dw_g.to(dtype=weight._dtype_desc) if weight._dtype_desc.name != "float32" else dw_g
            if bias is not None and bias.requires_grad:
                reduce_ax = (0, *range(2, 2 + spatial_rank))
                db = dyf.sum(dim=reduce_ax, keepdim=False)
                if bias._dtype_desc.name != "float32":
                    db = db.to(dtype=bias._dtype_desc)
            if x.requires_grad:
                # dy_b_goc: (B, G, out_sp, Cout_g) @ (1, G, Cout_g, k_prod) -> (B, G, out_sp, k_prod)
                dy_bgoc = dy_bgco.transpose(-2, -1).contiguous()
                dcols = gpu_matmul_raw_f32(dy_bgoc, w_3d, trans_a=False, trans_b=False, out_dtype=_f32)
                dx = gpu_col2im_nd(dcols, B, Cin, in_dims, out_dims, k_dims, s_dims, p_dims, d_dims, groups, x._dtype_desc)
            return dx, dw, db

        return attach_grad_fn(out, (x, weight, bias), _gpu_bwd, name=f"conv{spatial_rank}d")

    x_np = x.numpy().astype(np.float32, copy=False)
    w_np = weight.numpy().astype(np.float32, copy=False)
    if any(p > 0 for p in p_dims):
        pad_spec = [(0, 0), (0, 0), *((p, p) for p in p_dims)]
        x_pad = np.pad(x_np, pad_spec, mode="constant")
    else:
        x_pad = x_np

    windows = _im2col_nd(x_pad, k_dims, s_dims, d_dims, out_dims)
    out_spatial_prod = math.prod(out_dims)
    k_prod = Cin_g * math.prod(k_dims)
    cols = windows.reshape(B, groups, Cin_g, out_spatial_prod, *k_dims)
    cols_mat = np.moveaxis(cols, 3, 2).reshape(B, groups, out_spatial_prod, k_prod)
    w_mat = w_np.reshape(groups, Cout_g, k_prod)
    y_mat = np.einsum("bgok,gck->bgco", cols_mat, w_mat, optimize=True)
    y_np = y_mat.reshape(B, Cout, *out_dims)
    if bias is not None:
        b_np = bias.numpy().astype(np.float32, copy=False).reshape(1, Cout, *((1,) * spatial_rank))
        y_np = y_np + b_np
    out = Tensor(y_np, dtype=out_dt, device="cpu")

    def _bwd(grad_out: Tensor) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        dy_np = grad_out.numpy().astype(np.float32, copy=False)
        dy_mat = dy_np.reshape(B, groups, Cout_g, out_spatial_prod)
        dx = dw = db = None
        if weight.requires_grad:
            dw_mat = np.einsum("bgco,bgok->gck", dy_mat, cols_mat, optimize=True)
            dw = _wrap_like(dw_mat.reshape(w_np.shape), weight)
        if bias is not None and bias.requires_grad:
            reduce_ax = (0, *range(2, 2 + spatial_rank))
            db = _wrap_like(dy_np.sum(axis=reduce_ax), bias)
        if x.requires_grad:
            # K flattens the input channels and kernel offsets within each group.
            # Keep it before O so splitting K preserves each output position.
            dcols_mat = np.einsum("bgco,gck->bgko", dy_mat, w_mat, optimize=True)
            dcols = dcols_mat.reshape(B, Cin, *k_dims, *out_dims)
            dx_pad = np.zeros_like(x_pad)
            for k_idx in np.ndindex(*k_dims):
                sl = [slice(None), slice(None)]
                for i in range(spatial_rank):
                    start = k_idx[i] * d_dims[i]
                    stop = start + out_dims[i] * s_dims[i]
                    sl.append(slice(start, stop, s_dims[i]))
                contrib = dcols[(slice(None), slice(None), *k_idx)]
                dx_pad[tuple(sl)] += contrib
            if any(p > 0 for p in p_dims):
                crop = [slice(None), slice(None), *(slice(p, p + in_dims[i]) if p > 0 else slice(None) for i, p in enumerate(p_dims))]
                dx_np = dx_pad[tuple(crop)]
            else:
                dx_np = dx_pad
            dx = _wrap_like(dx_np, x)
        return dx, dw, db

    return attach_grad_fn(out, (x, weight, bias), _bwd, name=f"conv{spatial_rank}d")


def conv1d(input: Tensor, weight: Tensor, bias: Tensor | None = None, stride=1, padding=0, dilation=1, groups: int = 1) -> Tensor:
    return _conv_nd(input, weight, bias, stride, padding, dilation, groups, 1)


def conv2d(input: Tensor, weight: Tensor, bias: Tensor | None = None, stride=1, padding=0, dilation=1, groups: int = 1) -> Tensor:
    return _conv_nd(input, weight, bias, stride, padding, dilation, groups, 2)


def conv3d(input: Tensor, weight: Tensor, bias: Tensor | None = None, stride=1, padding=0, dilation=1, groups: int = 1) -> Tensor:
    return _conv_nd(input, weight, bias, stride, padding, dilation, groups, 3)


def _conv_transpose_nd(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    stride,
    padding,
    output_padding,
    groups: int,
    dilation,
    spatial_rank: int,
) -> Tensor:
    s_dims = _ntuple(stride, spatial_rank)
    p_dims = _ntuple(padding, spatial_rank)
    op_dims = _ntuple(output_padding, spatial_rank)
    d_dims = _ntuple(dilation, spatial_rank)
    B, Cin = x.shape[:2]
    Cin_w, Cout_g = weight.shape[:2]
    if Cin != Cin_w or Cin % groups != 0:
        raise ValueError("Incompatible conv_transpose channel/group dimensions")
    Cin_g = Cin // groups
    Cout = Cout_g * groups
    k_dims = weight.shape[2:]
    in_dims = x.shape[2:]
    full_dims = tuple((in_dims[i] - 1) * s_dims[i] + d_dims[i] * (k_dims[i] - 1) + op_dims[i] + 1 for i in range(spatial_rank))
    out_dims = tuple(full_dims[i] - 2 * p_dims[i] for i in range(spatial_rank))
    in_spatial = math.prod(in_dims)
    k_spatial = math.prod(k_dims)

    out_dt = get_autocast_dtype() if (is_autocast_enabled(x.device) and x._dtype_desc.is_floating_point) else x._dtype_desc

    if x.device == "gpu":
        from ._gpu_ops import _tensor_f32_gpu, gpu_col2im_nd, gpu_im2col_nd, gpu_matmul_raw_f32

        xf, _ = _tensor_f32_gpu(x)
        wf, _ = _tensor_f32_gpu(weight)
        x_bgic = xf.reshape((B, groups, Cin_g, in_spatial)).transpose(-2, -1).contiguous()  # (B, G, in_sp, Cin_g)
        w_3d = wf.reshape((1, groups, Cin_g, Cout_g * k_spatial))
        cols = gpu_matmul_raw_f32(x_bgic, w_3d, trans_a=False, trans_b=False, out_dtype=_f32)  # (B, G, in_sp, Cout_g * k_sp)
        y_f32 = gpu_col2im_nd(cols, B, Cout, out_dims, in_dims, k_dims, s_dims, p_dims, d_dims, groups, _f32)
        if bias is not None:
            bf, _ = _tensor_f32_gpu(bias)
            y_f32 = y_f32 + bf.reshape((1, Cout, *((1,) * spatial_rank)))
        out = y_f32.to(dtype=out_dt) if out_dt.name != "float32" else y_f32

        def _gpu_bwd(grad_out: Tensor) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
            dyf, _ = _tensor_f32_gpu(grad_out)
            win = gpu_im2col_nd(dyf, out_dims, in_dims, k_dims, s_dims, p_dims, d_dims, groups)  # (B, G, in_sp, Cout_g * k_sp)
            dx = dw = db = None
            if x.requires_grad:
                # (B, G, in_sp, Cout_g*k_sp) @ (1, G, Cout_g*k_sp, Cin_g) -> (B, G, in_sp, Cin_g)
                dx_bgic = gpu_matmul_raw_f32(win, w_3d, trans_a=False, trans_b=True, out_dtype=_f32)
                dx_f = dx_bgic.transpose(-2, -1).contiguous().reshape(x.shape)
                dx = dx_f.to(dtype=x._dtype_desc) if x._dtype_desc.name != "float32" else dx_f
            if weight.requires_grad:
                # (B, G, Cin_g, in_sp) @ (B, G, in_sp, Cout_g*k_sp) -> (B, G, Cin_g, Cout_g*k_sp)
                dw_bg = gpu_matmul_raw_f32(x_bgic, win, trans_a=True, trans_b=False, out_dtype=_f32)
                dw_f = dw_bg.sum(dim=0, keepdim=False).reshape(weight.shape)
                dw = dw_f.to(dtype=weight._dtype_desc) if weight._dtype_desc.name != "float32" else dw_f
            if bias is not None and bias.requires_grad:
                db = dyf.sum(dim=(0, *range(2, 2 + spatial_rank)), keepdim=False)
                if bias._dtype_desc.name != "float32":
                    db = db.to(dtype=bias._dtype_desc)
            return dx, dw, db

        return attach_grad_fn(out, (x, weight, bias), _gpu_bwd, name=f"conv_transpose{spatial_rank}d")

    x_np = x.numpy().astype(np.float32, copy=False)
    w_np = weight.numpy().astype(np.float32, copy=False)
    x_mat = x_np.reshape(B, groups, Cin_g, in_spatial)
    w_mat = w_np.reshape(groups, Cin_g, Cout_g * k_spatial)
    cols = np.einsum("bgci,gck->bgik", x_mat, w_mat, optimize=True).reshape(B, Cout, *in_dims, *k_dims)

    y_full = np.zeros((B, Cout, *full_dims), dtype=np.float32)
    for k_idx in np.ndindex(*k_dims):
        sl = [slice(None), slice(None)]
        for i in range(spatial_rank):
            start = k_idx[i] * d_dims[i]
            stop = start + in_dims[i] * s_dims[i]
            sl.append(slice(start, stop, s_dims[i]))
        y_full[tuple(sl)] += cols[(slice(None), slice(None), *([slice(None)] * spatial_rank), *k_idx)]

    crop = [slice(None), slice(None), *(slice(p_dims[i], p_dims[i] + out_dims[i]) for i in range(spatial_rank))]
    y_np = y_full[tuple(crop)].copy()
    if bias is not None:
        y_np += bias.numpy().astype(np.float32, copy=False).reshape(1, Cout, *((1,) * spatial_rank))
    out = Tensor(y_np, dtype=out_dt, device="cpu")

    def _bwd(grad_out: Tensor) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        dy_np = grad_out.numpy().astype(np.float32, copy=False)
        dy_full = np.zeros((B, Cout, *full_dims), dtype=np.float32)
        dy_full[tuple(crop)] = dy_np
        windows = _im2col_nd(dy_full, k_dims, s_dims, d_dims, in_dims)
        win_mat = windows.reshape(B, groups, Cout_g, in_spatial, k_spatial)
        win_flat = np.moveaxis(win_mat, 3, 2).reshape(B, groups, in_spatial, Cout_g * k_spatial)
        dx = dw = db = None
        if x.requires_grad:
            dx_mat = np.einsum("bgik,gck->bgci", win_flat, w_mat, optimize=True)
            dx = _wrap_like(dx_mat.reshape(x_np.shape), x)
        if weight.requires_grad:
            dw_mat = np.einsum("bgci,bgik->gck", x_mat, win_flat, optimize=True)
            dw = _wrap_like(dw_mat.reshape(w_np.shape), weight)
        if bias is not None and bias.requires_grad:
            db = _wrap_like(dy_np.sum(axis=(0, *range(2, 2 + spatial_rank))), bias)
        return dx, dw, db

    return attach_grad_fn(out, (x, weight, bias), _bwd, name=f"conv_transpose{spatial_rank}d")


def conv_transpose1d(input: Tensor, weight: Tensor, bias: Tensor | None = None, stride=1, padding=0, output_padding=0, groups: int = 1, dilation=1) -> Tensor:
    return _conv_transpose_nd(input, weight, bias, stride, padding, output_padding, groups, dilation, 1)


def conv_transpose2d(input: Tensor, weight: Tensor, bias: Tensor | None = None, stride=1, padding=0, output_padding=0, groups: int = 1, dilation=1) -> Tensor:
    return _conv_transpose_nd(input, weight, bias, stride, padding, output_padding, groups, dilation, 2)


def conv_transpose3d(input: Tensor, weight: Tensor, bias: Tensor | None = None, stride=1, padding=0, output_padding=0, groups: int = 1, dilation=1) -> Tensor:
    return _conv_transpose_nd(input, weight, bias, stride, padding, output_padding, groups, dilation, 3)


def max_pool2d(input: Tensor, kernel_size, stride=None, padding=0) -> Tensor:
    from ._plan import _Symbol, _capture
    if isinstance(input, _Symbol) or _capture.get() is not None:
        cap = input.capture if isinstance(input, _Symbol) else _capture.get()
        return cap.pool2d("max_pool2d", input, kernel_size, stride=stride, padding=padding)

    kh, kw = _ntuple(kernel_size, 2)
    sh, sw = (kh, kw) if stride is None else _ntuple(stride, 2)
    ph, pw = _ntuple(padding, 2)
    B, C, IH, IW = input.shape
    OH = (IH + 2 * ph - kh) // sh + 1
    OW = (IW + 2 * pw - kw) // sw + 1

    if input.device == "gpu":
        from ._gpu_ops import gpu_pool2d_bwd, gpu_pool2d_fwd

        out, arg_t = gpu_pool2d_fwd(input, OH, OW, kh, kw, sh, sw, ph, pw, 0)
        return attach_grad_fn(
            out,
            (input,),
            lambda g: (gpu_pool2d_bwd(g, arg_t, (B, C, IH, IW), OH, OW, kh, kw, sh, sw, ph, pw, 0, input._dtype_desc),),
            name="max_pool2d",
        )

    x_np = input.numpy().astype(np.float32, copy=False)
    x_pad = np.pad(x_np, ((0, 0), (0, 0), (ph, ph), (pw, pw)), mode="constant", constant_values=-np.inf) if (ph or pw) else x_np
    win = _im2col_nd(x_pad, (kh, kw), (sh, sw), (1, 1), (OH, OW)).reshape(B, C, OH, OW, kh * kw)
    argmax_idx = np.argmax(win, axis=-1)
    out_np = np.take_along_axis(win, argmax_idx[..., None], axis=-1)[..., 0]
    out = _wrap_like(out_np, input)

    def _bwd(grad_out: Tensor) -> tuple[Tensor | None]:
        g_np = grad_out.numpy().astype(np.float32, copy=False)
        dx_pad = np.zeros_like(x_pad)
        for k in range(kh * kw):
            kr, kc = divmod(k, kw)
            sel = (argmax_idx == k).astype(np.float32) * g_np
            dx_pad[:, :, kr : kr + OH * sh : sh, kc : kc + OW * sw : sw] += sel
        dx_np = dx_pad[:, :, ph : ph + IH, pw : pw + IW] if (ph or pw) else dx_pad
        return (_wrap_like(dx_np, input),)

    return attach_grad_fn(out, (input,), _bwd, name="max_pool2d")


def avg_pool2d(input: Tensor, kernel_size, stride=None, padding=0) -> Tensor:
    from ._plan import _Symbol, _capture
    if isinstance(input, _Symbol) or _capture.get() is not None:
        cap = input.capture if isinstance(input, _Symbol) else _capture.get()
        return cap.pool2d("avg_pool2d", input, kernel_size, stride=stride, padding=padding)

    kh, kw = _ntuple(kernel_size, 2)
    sh, sw = (kh, kw) if stride is None else _ntuple(stride, 2)
    ph, pw = _ntuple(padding, 2)
    B, C, IH, IW = input.shape
    OH = (IH + 2 * ph - kh) // sh + 1
    OW = (IW + 2 * pw - kw) // sw + 1

    if input.device == "gpu":
        from ._gpu_ops import gpu_pool2d_bwd, gpu_pool2d_fwd

        out, arg_t = gpu_pool2d_fwd(input, OH, OW, kh, kw, sh, sw, ph, pw, 1)
        return attach_grad_fn(
            out,
            (input,),
            lambda g: (gpu_pool2d_bwd(g, arg_t, (B, C, IH, IW), OH, OW, kh, kw, sh, sw, ph, pw, 1, input._dtype_desc),),
            name="avg_pool2d",
        )

    x_np = input.numpy().astype(np.float32, copy=False)
    x_pad = np.pad(x_np, ((0, 0), (0, 0), (ph, ph), (pw, pw)), mode="constant") if (ph or pw) else x_np
    win = _im2col_nd(x_pad, (kh, kw), (sh, sw), (1, 1), (OH, OW))
    inv_area = 1.0 / float(kh * kw)
    out_np = win.sum(axis=(-2, -1)) * inv_area
    out = _wrap_like(out_np, input)

    def _bwd(grad_out: Tensor) -> tuple[Tensor | None]:
        g_scaled = grad_out.numpy().astype(np.float32, copy=False) * inv_area
        dx_pad = np.zeros_like(x_pad)
        for kr in range(kh):
            for kc in range(kw):
                dx_pad[:, :, kr : kr + OH * sh : sh, kc : kc + OW * sw : sw] += g_scaled
        dx_np = dx_pad[:, :, ph : ph + IH, pw : pw + IW] if (ph or pw) else dx_pad
        return (_wrap_like(dx_np, input),)

    return attach_grad_fn(out, (input,), _bwd, name="avg_pool2d")


def adaptive_avg_pool2d(input: Tensor, output_size) -> Tensor:
    from ._plan import _Symbol, _capture
    if isinstance(input, _Symbol) or _capture.get() is not None:
        cap = input.capture if isinstance(input, _Symbol) else _capture.get()
        return cap.adaptive_avg_pool2d(input, output_size)

    oh, ow = _ntuple(output_size, 2)
    B, C, IH, IW = input.shape
    if (oh, ow) == (1, 1):
        return input.mean(dim=(2, 3), keepdim=True)

    if input.device == "gpu":
        from ._gpu_ops import gpu_pool2d_bwd, gpu_pool2d_fwd

        out, arg_t = gpu_pool2d_fwd(input, oh, ow, 1, 1, 1, 1, 0, 0, 2)
        return attach_grad_fn(
            out,
            (input,),
            lambda g: (gpu_pool2d_bwd(g, arg_t, (B, C, IH, IW), oh, ow, 1, 1, 1, 1, 0, 0, 2, input._dtype_desc),),
            name="adaptive_avg_pool2d",
        )

    x_np = input.numpy().astype(np.float32, copy=False)
    out_np = np.zeros((B, C, oh, ow), dtype=np.float32)
    spans = []
    for r in range(oh):
        r0 = (r * IH) // oh
        r1 = ((r + 1) * IH + oh - 1) // oh
        for c in range(ow):
            c0 = (c * IW) // ow
            c1 = ((c + 1) * IW + ow - 1) // ow
            spans.append((r, c, r0, r1, c0, c1))
            out_np[:, :, r, c] = x_np[:, :, r0:r1, c0:c1].mean(axis=(-2, -1))
    out = _wrap_like(out_np, input)

    def _bwd(grad_out: Tensor) -> tuple[Tensor | None]:
        g_np = grad_out.numpy().astype(np.float32, copy=False)
        dx_np = np.zeros_like(x_np)
        for r, c, r0, r1, c0, c1 in spans:
            area = float((r1 - r0) * (c1 - c0))
            dx_np[:, :, r0:r1, c0:c1] += (g_np[:, :, r, c] / area)[:, :, None, None]
        return (_wrap_like(dx_np, input),)

    return attach_grad_fn(out, (input,), _bwd, name="adaptive_avg_pool2d")


# Shape, Indexing, Sparse / Graph (where, gather, scatter_reduce, topk, sort, scan)


def reshape(input, shape):
    from ._plan import _Symbol, _capture
    from .modules import _TensorOperation
    if isinstance(input, _Symbol):
        return input.capture.reshape(input, shape)
    if (cap := _capture.get()) is not None and isinstance(input, Tensor):
        return cap.reshape(cap.materialize(input), shape)
    if _uses_eager_tape(input) or input.requires_grad or input.device == "gpu":
        orig_shape = input.shape
        contig = input.detach()._contiguous_for_op()
        tgt = tuple(shape)
        if -1 in tgt:
            known = -math.prod(tgt)
            tgt = tuple(contig.numel() // known if v == -1 else v for v in tgt)
        out = Tensor._from_buffer(contig._data, tgt, dtype_desc=input._dtype_desc, quant_spec=input._quant_spec)
        return attach_grad_fn(out, (input,), lambda g: (reshape(g, orig_shape),), name="reshape")
    return _TensorOperation("reshape", shape)(input)


def transpose(input, dim0, dim1):
    from ._plan import _Symbol, _capture
    from .modules import _TensorOperation
    if isinstance(input, _Symbol):
        return input.capture.transpose(input, dim0, dim1)
    if (cap := _capture.get()) is not None and isinstance(input, Tensor):
        return cap.transpose(cap.materialize(input), dim0, dim1)
    if _uses_eager_tape(input) or input.requires_grad or input.device == "gpu":
        if input.device == "gpu":
            rank = input.ndim
            a, b = dim0 % rank, dim1 % rank
            if a == b:
                out = input.detach().clone()
            else:
                st = list(input.strides)
                sh = list(input.shape)
                st[a], st[b] = st[b], st[a]
                sh[a], sh[b] = sh[b], sh[a]
                view = Tensor._from_buffer(
                    input._data, tuple(sh), dtype_desc=input._dtype_desc, strides=tuple(st), storage_offset=input._storage_offset
                )
                out = view.contiguous()
            return attach_grad_fn(out, (input,), lambda g: (transpose(g, dim0, dim1),), name="transpose")
        arr = np.swapaxes(input.numpy(), dim0, dim1).copy()
        out = Tensor(arr, dtype=input._dtype_desc, device="cpu")
        return attach_grad_fn(out, (input,), lambda g: (transpose(g, dim0, dim1),), name="transpose")
    return _TensorOperation("transpose", dim0, dim1)(input)


def permute(input, dims):
    from ._plan import _Symbol, _capture
    from .modules import _TensorOperation
    rank = len(input.shape)
    dims = tuple(dims)
    if len(dims) != rank or any(type(d) is not int or not -rank <= d < rank for d in dims):
        raise ValueError("permute must specify every input axis")
    dims = tuple(d % rank for d in dims)
    if len(set(dims)) != rank:
        raise ValueError("permute axes must be unique")
    if isinstance(input, _Symbol) or (_capture.get() is not None and isinstance(input, Tensor)):
        cap = input.capture if isinstance(input, _Symbol) else _capture.get()
        value = input if isinstance(input, _Symbol) else cap.materialize(input)
        order = list(range(rank))
        for axis, source in enumerate(dims):
            position = order.index(source)
            if axis != position:
                value = transpose(value, axis, position)
                order[axis], order[position] = order[position], order[axis]
        return reshape(value, value.shape) if value is input else value
    if _uses_eager_tape(input) or input.requires_grad or input.device == "gpu":
        inv_dims = tuple(dims.index(i) for i in range(rank))
        if input.device == "gpu":
            new_shape = tuple(input.shape[d] for d in dims)
            new_strides = tuple(input.strides[d] for d in dims)
            view = Tensor._from_buffer(
                input._data, new_shape, dtype_desc=input._dtype_desc, strides=new_strides, storage_offset=input._storage_offset
            )
            out = view.contiguous()
            return attach_grad_fn(out, (input,), lambda g: (permute(g, inv_dims),), name="permute")
        arr = np.transpose(input.numpy(), dims).copy()
        out = Tensor(arr, dtype=input._dtype_desc, device="cpu")
        return attach_grad_fn(out, (input,), lambda g: (permute(g, inv_dims),), name="permute")
    return _TensorOperation("permute", dims)(input)


def _reduce(input, dim, keepdim, dtype, average):
    from ._plan import _Symbol
    from .modules import _TensorOperation
    input = _floating(input, dtype)
    if isinstance(input, _Symbol):
        return input.capture.reduce(input, dim, keepdim, average)
    if _uses_eager_tape(input) or input.shape == () or input.device == "gpu":
        axis = None if dim is None else (dim if isinstance(dim, int) else tuple(dim))
        if input.device == "gpu":
            from ._gpu_ops import gpu_reduce_axis
            out = gpu_reduce_axis(input, axis, 1 if average else 0, keepdim=keepdim)
        else:
            arr = input.numpy()
            res = np.mean(arr, axis=axis, keepdims=keepdim) if average else np.sum(arr, axis=axis, keepdims=keepdim)
            out = _wrap_like(np.asarray(res), input)
        in_shape = input.shape
        denom = float(input.numel() // max(1, out.numel())) if average else 1.0

        def _bwd(g: Tensor) -> tuple[Tensor | None]:
            scale_g = g / denom if average else g
            if not keepdim and axis is not None:
                axes = (axis,) if isinstance(axis, int) else tuple(sorted(a % len(in_shape) for a in axis))
                cur = scale_g
                for ax in axes:
                    cur = unsqueeze(cur, ax)
                scale_g = cur
            ones = Tensor.ones(in_shape, dtype=input._dtype_desc, device=input.device)
            return (ones * scale_g,)

        return attach_grad_fn(out, (input,), _bwd, name="mean" if average else "sum")
    return _TensorOperation("mean" if average else "sum", dim, keepdim, dtype=dtype)(input)


def sum(input, dim=None, keepdim=False, *, dtype=None):
    return _reduce(input, dim, keepdim, dtype, False)


def mean(input, dim=None, keepdim=False, *, dtype=None):
    return _reduce(input, dim, keepdim, dtype, True)


def var(input: Tensor, dim=None, *, correction: int = 1, keepdim: bool = False) -> Tensor:
    mu = mean(input, dim=dim, keepdim=True)
    diff = input - mu
    axes = tuple(range(input.ndim)) if dim is None else ((dim,) if isinstance(dim, int) else tuple(dim))
    n = math.prod(input.shape[a] for a in axes) if axes else 1
    denom = max(1, n - int(correction))
    sq_sum = sum(diff * diff, dim=dim, keepdim=keepdim)
    return sq_sum / float(denom)


def std(input: Tensor, dim=None, *, correction: int = 1, keepdim: bool = False) -> Tensor:
    return sqrt(var(input, dim=dim, correction=correction, keepdim=keepdim) + 1e-12)


def amax(input: Tensor, dim=None, keepdim: bool = False) -> Tensor:
    if input.device == "gpu":
        from ._gpu_ops import gpu_pointwise_binary, gpu_reduce_axis

        out = gpu_reduce_axis(input, dim, 2, keepdim=keepdim)

        def _gpu_bwd(g: Tensor) -> tuple[Tensor | None]:
            res_keep = gpu_reduce_axis(input, dim, 2, keepdim=True)
            ties = gpu_pointwise_binary(input, res_keep, 7, out_dtype=input._dtype_desc)
            tie_sum = gpu_reduce_axis(ties, dim, 0, keepdim=True)
            g_exp = g if (keepdim or dim is None) else unsqueeze(g, dim)
            return (g_exp * ties / clamp(tie_sum, min=1.0),)

        return attach_grad_fn(out, (input,), _gpu_bwd, name="amax")

    arr = input.numpy().astype(np.float32, copy=False)
    res = np.amax(arr, axis=dim, keepdims=keepdim)
    out = _wrap_like(np.asarray(res, dtype=np.float32), input)

    def _bwd(g: Tensor) -> tuple[Tensor | None]:
        res_keep = np.amax(arr, axis=dim, keepdims=True)
        ties = (arr == res_keep).astype(np.float32)
        ties /= np.maximum(np.sum(ties, axis=dim, keepdims=True), 1.0)
        g_np = g.numpy().astype(np.float32, copy=False)
        if not keepdim and dim is not None:
            g_np = np.expand_dims(g_np, axis=dim)
        return (_wrap_like(g_np * ties, input),)

    return attach_grad_fn(out, (input,), _bwd, name="amax")


def amin(input: Tensor, dim=None, keepdim: bool = False) -> Tensor:
    return -amax(-input, dim=dim, keepdim=keepdim)


def argmax(input, dim=None, keepdim=False, *, out=None):
    from ._plan import _Symbol
    from .modules import _TensorOperation
    if out is not None:
        raise NotImplementedError("argmax produces a new value; out is unsupported")
    if isinstance(input, _Symbol):
        return input.capture.argmax(input, dim, keepdim)
    if input.device == "gpu":
        from ._gpu_ops import gpu_reduce_axis
        return gpu_reduce_axis(input, dim, 2, keepdim=keepdim, return_indices=True)
    if input._dtype_desc.name != "float32":
        idx = np.argmax(input.numpy(), axis=dim, keepdims=keepdim).astype(np.int64)
        return Tensor(idx, dtype=_i64, device="cpu")
    return _TensorOperation("argmax", dim, keepdim)(input)


def argmin(input: Tensor, dim=None, keepdim: bool = False) -> Tensor:
    if input.device == "gpu":
        from ._gpu_ops import gpu_reduce_axis
        return gpu_reduce_axis(input, dim, 3, keepdim=keepdim, return_indices=True)
    idx = np.argmin(input.numpy(), axis=dim, keepdims=keepdim).astype(np.int64)
    return Tensor(idx, dtype=_i64, device="cpu")


def flatten(input, start_dim=0, end_dim=-1):
    rank = max(1, len(input.shape))
    if any(type(dim) is not int or not -rank <= dim < rank for dim in (start_dim, end_dim)):
        raise ValueError("flatten axis is outside the input rank")
    start, end = start_dim % rank, end_dim % rank
    if start > end:
        raise ValueError("flatten start_dim must not follow end_dim")
    shape = input.shape or (1,)
    return reshape(input, shape[:start] + (math.prod(shape[start:end + 1]),) + shape[end + 1:])


def squeeze(input, dim=None):
    rank = len(input.shape)
    axes = tuple(range(rank)) if dim is None else (dim,) if type(dim) is int else tuple(dim)
    if any(type(axis) is not int or not -max(1, rank) <= axis < max(1, rank) for axis in axes):
        raise IndexError("squeeze axis is outside the Tensor rank")
    axes = tuple(axis % max(1, rank) for axis in axes)
    if len(set(axes)) != len(axes):
        raise ValueError("squeeze axes must be unique")
    return reshape(input, tuple(size for axis, size in enumerate(input.shape) if axis not in axes or size != 1))


def unsqueeze(input, dim):
    rank = len(input.shape) + 1
    if type(dim) is not int or not -rank <= dim < rank:
        raise IndexError("unsqueeze axis is outside the output rank")
    axis = dim % rank
    return reshape(input, input.shape[:axis] + (1,) + input.shape[axis:])


def _full_like(input, value, dtype, layout, device, requires_grad, memory_format):
    from ._plan import _Symbol
    from ._tensor import _check_options
    device = input.device if device is None else device
    dt = input._dtype_desc if isinstance(input, Tensor) and dtype is None else resolve_dtype(input.dtype if dtype is None else dtype)
    _check_options(dt, device)
    if layout is not None or memory_format is not None:
        raise NotImplementedError("tensors use contiguous layout")
    if isinstance(input, _Symbol):
        if device != input.device or requires_grad:
            raise ValueError("captured constant values use their graph device and have no independent leaf gradient")
        return input.capture.cast(input.capture.constant(input, value), dt.carrier_np_dtype)
    factory = Tensor.ones if value else Tensor.zeros
    return factory(input.shape, dtype=dt, device=device, requires_grad=requires_grad)


def ones_like(input, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=None):
    return _full_like(input, 1.0, dtype, layout, device, requires_grad, memory_format)


def zeros_like(input, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=None):
    return _full_like(input, 0.0, dtype, layout, device, requires_grad, memory_format)


def cat(tensors, dim: int = 0, *, out=None):
    from ._plan import _Symbol, _capture
    values = tuple(tensors)
    if out is not None:
        raise NotImplementedError("cat creates its output; out is unsupported")
    if not values:
        raise ValueError("cat requires a nonempty sequence of Tensors")
    if any(isinstance(v, _Symbol) for v in values) or _capture.get() is not None:
        cap = next((v.capture for v in values if isinstance(v, _Symbol)), None) or _capture.get()
        return cap.cat(values, dim)
    axis = dim + values[0].ndim if dim < 0 else dim
    sizes = [v.shape[axis] for v in values]

    if values[0].device == "gpu":
        from ._gpu_ops import gpu_cat, gpu_split_sections

        out_t = gpu_cat(values, axis)

        def _gpu_bwd(g: Tensor) -> tuple[Tensor | None, ...]:
            splits = gpu_split_sections(g, sizes, axis)
            return tuple(sp if v.requires_grad else None for v, sp in zip(values, splits))

        return attach_grad_fn(out_t, values, _gpu_bwd, name="cat")

    arrs = [v.numpy() for v in values]
    out_t = Tensor(np.concatenate(arrs, axis=axis), dtype=values[0]._dtype_desc, device="cpu")

    def _bwd(g: Tensor) -> tuple[Tensor | None, ...]:
        g_np = g.numpy()
        splits = np.split(g_np, np.cumsum(sizes)[:-1], axis=axis)
        return tuple(
            Tensor(sp, dtype=v._dtype_desc, device="cpu") if v.requires_grad else None
            for v, sp in zip(values, splits)
        )

    return attach_grad_fn(out_t, values, _bwd, name="cat")


def stack(tensors, dim: int = 0, *, out=None):
    values = tuple(tensors)
    if not values or any(v.shape != values[0].shape for v in values):
        raise ValueError("stack requires same-shaped values")
    rank = len(values[0].shape) + 1
    if type(dim) is not int or not -rank <= dim < rank:
        raise ValueError("stack axis is outside the output rank")
    axis = dim % rank
    return cat(tuple(reshape(v, v.shape[:axis] + (1,) + v.shape[axis:]) for v in values), axis, out=out)


def where(condition: Tensor, x: Tensor | float, y: Tensor | float) -> Tensor:
    tx, ty = _ensure_tensor_pair(x, y)
    if condition.device == "gpu":
        from ._gpu_ops import gpu_where

        out = gpu_where(condition, tx, ty)
        z = Tensor.zeros((1,), dtype=tx._dtype_desc, device="gpu")

        def _gpu_bwd(g: Tensor) -> tuple[None, Tensor | None, Tensor | None]:
            dx = _unbroadcast(gpu_where(condition, g, z), tx.shape, create_graph=g.requires_grad) if tx.requires_grad else None
            dy = _unbroadcast(gpu_where(condition, z, g), ty.shape, create_graph=g.requires_grad) if ty.requires_grad else None
            return None, dx, dy

        return attach_grad_fn(out, (condition, tx, ty), _gpu_bwd, name="where")

    cond_np = condition.numpy().astype(bool)
    out_np = np.where(cond_np, tx.numpy(), ty.numpy())
    out = Tensor(out_np, dtype=tx._dtype_desc, device="cpu")

    def _bwd(g: Tensor) -> tuple[None, Tensor | None, Tensor | None]:
        g_np = g.numpy().astype(np.float32, copy=False)
        dx = _unbroadcast(_wrap_like(np.where(cond_np, g_np, 0.0), tx), tx.shape, create_graph=g.requires_grad) if tx.requires_grad else None
        dy = _unbroadcast(_wrap_like(np.where(cond_np, 0.0, g_np), ty), ty.shape, create_graph=g.requires_grad) if ty.requires_grad else None
        return None, dx, dy

    return attach_grad_fn(out, (condition, tx, ty), _bwd, name="where")


def _index_axis(input: Tensor, dim: int, index: Tensor) -> int:
    if type(dim) is not int or not -input.ndim <= dim < input.ndim:
        raise ValueError("index axis is outside the input rank")
    if input.device != index.device:
        raise ValueError("input and index must reside on the same device")
    if not index._dtype_desc.name.startswith(("int", "uint")) or index._dtype_desc.is_subbyte:
        raise TypeError("indices must have an integer dtype of at least 8 bits")
    axis = dim % input.ndim
    if index.ndim != input.ndim or any(index.shape[d] > input.shape[d] for d in range(input.ndim) if d != axis):
        raise ValueError("index must match input rank and not exceed its size outside the indexed axis")
    return axis


def _cpu_index_values(index: Tensor, axis_size: int) -> np.ndarray:
    values = index.detach().numpy()
    if np.any(values >= axis_size) or (index._dtype_desc.is_signed and np.any(values < -axis_size)):
        raise IndexError(f"index is out of bounds for axis of size {axis_size}")
    return values.astype(np.int64)


def gather(input: Tensor, dim: int, index: Tensor) -> Tensor:
    """Gather values with integer indices; negative indices wrap within the indexed axis."""
    axis = _index_axis(input, dim, index)
    if input.device == "gpu":
        from ._gpu_ops import gpu_gather, gpu_scatter_add

        out, idx_i32 = gpu_gather(input, axis, index)
        return attach_grad_fn(
            out,
            (input, index),
            lambda g: (
                gpu_scatter_add(None, input.shape, axis, idx_i32, g, input._dtype_desc, already_normalized=True)
                if input.requires_grad
                else None,
                None,
            ),
            name="gather",
        )

    idx_np = _cpu_index_values(index, input.shape[axis])
    in_np = input.numpy()
    coords = list(np.ogrid[tuple(slice(0, s) for s in idx_np.shape)])
    coords[axis] = idx_np
    out_np = in_np[tuple(coords)]
    out = Tensor(out_np, dtype=input._dtype_desc, device="cpu")

    def _bwd(g: Tensor) -> tuple[Tensor | None, None]:
        dx_np = np.zeros_like(input.numpy())
        g_np = g.numpy()
        grid = np.ogrid[tuple(slice(0, s) for s in idx_np.shape)]
        coords = list(grid)
        coords[axis] = idx_np
        np.add.at(dx_np, tuple(coords), g_np)
        return _wrap_like(dx_np, input), None

    return attach_grad_fn(out, (input, index), _bwd, name="gather")


def scatter_reduce(
    input: Tensor,
    dim: int,
    index: Tensor,
    src: Tensor,
    reduce: str,
    *,
    include_self: bool = True,
) -> Tensor:
    if reduce not in ("sum", "mean", "amax", "amin"):
        raise ValueError(f"scatter_reduce reduce must be 'sum', 'mean', 'amax', or 'amin', got {reduce!r}")
    axis = _index_axis(input, dim, index)

    if input.device != index.device or input.device != src.device:
        raise ValueError("scatter_reduce operands must reside on the same device")
    if src.shape != index.shape:
        raise ValueError("scatter_reduce requires matching index and source shapes")
    if input.device == "gpu":
        if reduce not in ("sum", "mean"):
            raise NotImplementedError(f"scatter_reduce({reduce!r}) requires a CPU Tensor")
        from ._gpu_ops import gpu_gather, gpu_pointwise_binary, gpu_scatter_add, gpu_where
        from ._gpu_ops import gpu_normalize_indices

        idx_i32 = gpu_normalize_indices(index, input.shape[axis])
        base = input if include_self else None
        out_sum = gpu_scatter_add(base, input.shape, axis, idx_i32, src, input._dtype_desc, already_normalized=True)
        zero = Tensor.zeros((1,), dtype=input._dtype_desc, device="gpu")
        result = out_sum
        touched = divisor = None
        if reduce == "mean" or not include_self:
            base_count = ones_like(input, dtype=_f32) if include_self else None
            counts = gpu_scatter_add(
                base_count,
                input.shape,
                axis,
                idx_i32,
                ones_like(src, dtype=_f32),
                _f32,
                already_normalized=True,
            )
            if reduce == "mean":
                divisor = clamp(counts, min=1.0)
                result = out_sum / divisor
            if not include_self:
                touched = gpu_pointwise_binary(counts, zero, 10, out_dtype=_bool_dt)
                result = gpu_where(touched, result, input)

        def _gpu_bwd(g: Tensor) -> tuple[Tensor | None, None, Tensor | None]:
            scaled_g = g if divisor is None else g / divisor
            din = None
            if input.requires_grad:
                din = scaled_g if touched is None else gpu_where(touched, zero, g)
            dsrc = gpu_gather(scaled_g, axis, idx_i32)[0] if src.requires_grad else None
            return din, None, dsrc

        return attach_grad_fn(result, (input, index, src), _gpu_bwd, name=f"scatter_reduce_{reduce}")

    in_np = input.numpy()
    idx_np = _cpu_index_values(index, input.shape[axis])
    src_np = src.numpy()

    grid = list(np.ogrid[tuple(slice(0, s) for s in idx_np.shape)])
    grid[axis] = idx_np
    coords = tuple(grid)
    counts = np.full(in_np.shape, int(include_self), dtype=np.int64)
    np.add.at(counts, coords, 1)
    touched = counts > 0

    if reduce in ("sum", "mean"):
        out_np = in_np.copy() if include_self else np.zeros_like(in_np)
        np.add.at(out_np, coords, src_np)
        if reduce == "mean":
            out_np /= np.maximum(counts, 1)
    elif reduce == "amax":
        identity = np.iinfo(in_np.dtype).min if in_np.dtype.kind in "iu" else (False if in_np.dtype.kind == "b" else -np.inf)
        out_np = in_np.copy() if include_self else np.full_like(in_np, identity)
        np.maximum.at(out_np, coords, src_np)
    else:
        identity = np.iinfo(in_np.dtype).max if in_np.dtype.kind in "iu" else (True if in_np.dtype.kind == "b" else np.inf)
        out_np = in_np.copy() if include_self else np.full_like(in_np, identity)
        np.minimum.at(out_np, coords, src_np)
    out_np = np.where(touched, out_np, in_np)

    out = Tensor(out_np, dtype=input._dtype_desc, device="cpu")

    def _bwd(g: Tensor) -> tuple[Tensor | None, None, Tensor | None]:
        g_np = g.numpy()
        din = dsrc = None
        if reduce == "sum":
            if input.requires_grad:
                din = g if include_self else _wrap_like(np.where(touched, 0.0, g_np), input)
            if src.requires_grad:
                dsrc = _wrap_like(g_np[coords], src)
        elif reduce == "mean":
            safe_cnt = np.maximum(counts, 1.0)
            scaled_g = np.where(counts > 0.0, g_np / safe_cnt, 0.0)
            if input.requires_grad:
                din = _wrap_like(scaled_g if include_self else np.where(touched, 0.0, g_np), input)
            if src.requires_grad:
                dsrc = _wrap_like(scaled_g[coords], src)
        else:
            gathered_out = out_np[coords]
            src_hits = (src_np == gathered_out).astype(np.float32)
            in_hits = ((in_np == out_np).astype(np.float32) if include_self else np.zeros_like(in_np))
            tie_count = in_hits.copy()
            np.add.at(tie_count, coords, src_hits)
            safe_tie = np.maximum(tie_count, 1.0)
            if input.requires_grad:
                weighted = g_np * in_hits / safe_tie
                din = _wrap_like(weighted if include_self else np.where(touched, weighted, g_np), input)
            if src.requires_grad:
                dsrc = _wrap_like((g_np / safe_tie)[coords] * src_hits, src)
        return din, None, dsrc

    return attach_grad_fn(out, (input, index, src), _bwd, name=f"scatter_reduce_{reduce}")


def cumsum(x: Tensor, dim: int = -1) -> Tensor:
    axis = dim + x.ndim if dim < 0 else dim
    if x.device == "gpu":
        from ._gpu_ops import gpu_scan_fiber

        out = gpu_scan_fiber(None, x, axis, 0)
        return attach_grad_fn(out, (x,), lambda g: (gpu_scan_fiber(None, g, axis, 1),), name="cumsum")

    arr = x.numpy().astype(np.float32, copy=False)
    out = _wrap_like(np.cumsum(arr, axis=axis), x)

    def _bwd(g: Tensor) -> tuple[Tensor | None]:
        g_np = g.numpy().astype(np.float32, copy=False)
        rev = np.flip(np.cumsum(np.flip(g_np, axis=axis), axis=axis), axis=axis).copy()
        return (_wrap_like(rev, x),)

    return attach_grad_fn(out, (x,), _bwd, name="cumsum")


def associative_scan(gates: Tensor, tokens: Tensor, dim: int = -1) -> Tensor:
    axis = dim + tokens.ndim if dim < 0 else dim
    if tokens.device == "gpu":
        from ._gpu_ops import gpu_cat, gpu_scan_fiber

        out = gpu_scan_fiber(gates, tokens, axis, 2)

        def _gpu_bwd(g: Tensor) -> tuple[Tensor | None, Tensor | None]:
            dh = gpu_scan_fiber(gates, g, axis, 3)
            dgates = None
            if gates.requires_grad:
                T = tokens.shape[axis]
                if T <= 1:
                    dgates = zeros_like(gates)
                else:
                    sl_prev = [slice(None)] * tokens.ndim
                    sl_prev[axis] = slice(0, T - 1)
                    sl_z = list(tokens.shape)
                    sl_z[axis] = 1
                    h_shifted = gpu_cat(
                        [Tensor.zeros(tuple(sl_z), dtype=tokens._dtype_desc, device="gpu"), out.detach()[tuple(sl_prev)].contiguous()],
                        axis,
                    )
                    dgates = dh * h_shifted
            return dgates, (dh if tokens.requires_grad else None)

        return attach_grad_fn(out, (gates, tokens), _gpu_bwd, name="associative_scan")

    a_np = np.moveaxis(gates.numpy().astype(np.float32, copy=False), axis, 0)
    b_np = np.moveaxis(tokens.numpy().astype(np.float32, copy=False), axis, 0)
    T = b_np.shape[0]
    h_np = np.zeros_like(b_np)
    if T > 0:
        h_np[0] = b_np[0]
        for t in range(1, T):
            h_np[t] = a_np[t] * h_np[t - 1] + b_np[t]
    out_np = np.moveaxis(h_np, 0, axis).copy()
    out = _wrap_like(out_np, tokens)

    def _bwd(g: Tensor) -> tuple[Tensor | None, Tensor | None]:
        g_seq = np.moveaxis(g.numpy().astype(np.float32, copy=False), axis, 0)
        dh = np.zeros_like(b_np)
        da = np.zeros_like(a_np)
        if T > 0:
            dh[T - 1] = g_seq[T - 1]
            for t in range(T - 2, -1, -1):
                dh[t] = g_seq[t] + a_np[t + 1] * dh[t + 1]
            for t in range(1, T):
                da[t] = dh[t] * h_np[t - 1]
        dgates = _wrap_like(np.moveaxis(da, 0, axis).copy(), gates) if gates.requires_grad else None
        dtokens = _wrap_like(np.moveaxis(dh, 0, axis).copy(), tokens) if tokens.requires_grad else None
        return dgates, dtokens

    return attach_grad_fn(out, (gates, tokens), _bwd, name="associative_scan")


def sort(x: Tensor, dim: int = -1, descending: bool = False) -> SortResult:
    axis = dim + x.ndim if dim < 0 else dim
    if x.device == "gpu":
        from ._gpu_ops import gpu_sort

        val_s, idx_t = gpu_sort(x, axis, descending)
        val_t = gather(x, axis, idx_t) if x.requires_grad else val_s
        return SortResult(val_t, idx_t)

    arr = x.numpy()
    idx_np = np.argsort(-arr if descending else arr, axis=axis, kind="stable").astype(np.int64)
    val_np = np.take_along_axis(arr, idx_np, axis=axis)
    idx_t = Tensor(idx_np, dtype=_i64, device="cpu")
    val_t = gather(x, axis, idx_t) if x.requires_grad else Tensor(val_np, dtype=x._dtype_desc, device="cpu")
    return SortResult(val_t, idx_t)


def argsort(x: Tensor, dim: int = -1, descending: bool = False) -> Tensor:
    return sort(x, dim=dim, descending=descending).indices


def topk(x: Tensor, k: int, dim: int = -1, largest: bool = True, sorted: bool = True) -> TopKResult:
    axis = dim + x.ndim if dim < 0 else dim
    if k < 0 or k > x.shape[axis]:
        raise ValueError(f"topk k ({k}) out of bounds for axis size {x.shape[axis]}")
    if not sorted and x.device == "cpu" and 0 < k < x.shape[axis]:
        arr = x.numpy()
        part_idx = np.argpartition(-arr if largest else arr, k - 1, axis=axis)
        sl = [slice(None)] * x.ndim
        sl[axis] = slice(0, k)
        idx_np = np.ascontiguousarray(part_idx[tuple(sl)], dtype=np.int64)
        idx_k = Tensor(idx_np, dtype=_i64, device="cpu")
        vals_k = gather(x, axis, idx_k) if x.requires_grad else Tensor(np.take_along_axis(arr, idx_np, axis=axis), dtype=x._dtype_desc, device="cpu")
        return TopKResult(vals_k, idx_k)
    sorted_vals, sorted_idx = sort(x, dim=axis, descending=largest)
    sl = [slice(None)] * x.ndim
    sl[axis] = slice(0, k)
    idx_k = sorted_idx[tuple(sl)].contiguous()
    vals_k = gather(x, axis, idx_k) if x.requires_grad else sorted_vals[tuple(sl)].contiguous()
    return TopKResult(vals_k, idx_k)


# PixelShuffle, Interpolate & Grid Sample


def pixel_shuffle(input, upscale_factor):
    from ._plan import _Symbol
    from .modules import PixelShuffle
    return input.capture.pixel_shuffle(input, upscale_factor) if isinstance(input, _Symbol) else PixelShuffle(upscale_factor)(input)


def _build_resample_1d_matrix(in_len: int, out_len: int, mode: str, align_corners: bool, antialias: bool) -> np.ndarray:
    if align_corners and out_len > 1:
        coords = np.linspace(0.0, float(in_len - 1), out_len, dtype=np.float32)
    else:
        scale = float(in_len) / float(out_len)
        coords = (np.arange(out_len, dtype=np.float32) + 0.5) * scale - 0.5
    if mode == "nearest":
        idx = np.clip(np.floor(coords + 0.5).astype(np.int64), 0, in_len - 1)
        w = np.zeros((out_len, in_len), dtype=np.float32)
        w[np.arange(out_len), idx] = 1.0
        return w
    scale = float(in_len) / float(out_len)
    src_pos = np.arange(in_len, dtype=np.float32)[None, :]
    dist = (coords[:, None] - src_pos) / (scale if (antialias and scale > 1.0) else 1.0)
    abs_d = np.abs(dist)
    if mode == "bicubic" and not (antialias and scale > 1.0):
        a = -0.75
        w = np.where(
            abs_d <= 1.0,
            ((a + 2.0) * abs_d - (a + 3.0)) * abs_d * abs_d + 1.0,
            np.where(abs_d < 2.0, (((a * abs_d - 5.0 * a) * abs_d + 8.0 * a) * abs_d - 4.0 * a), 0.0),
        )
    else:
        w = np.maximum(0.0, 1.0 - abs_d)
    w_sum = np.sum(w, axis=-1, keepdims=True)
    return np.where(w_sum > 0.0, w / np.maximum(w_sum, 1e-12), 0.0).astype(np.float32)


def interpolate(
    input,
    size=None,
    scale_factor=None,
    mode: str = "nearest",
    align_corners=None,
    recompute_scale_factor=None,
    antialias: bool = False,
):
    from ._plan import _Symbol
    from .modules import _TensorOperation

    if isinstance(input, _Symbol) or (
        len(input.shape) == 4
        and mode in ("nearest", "bilinear")
        and not antialias
        and not _uses_eager_tape(input)
    ):
        if len(input.shape) != 4 or mode not in ("nearest", "bilinear") or antialias:
            raise NotImplementedError("static capture interpolate supports NCHW nearest/bilinear")
        if (size is None) == (scale_factor is None):
            raise ValueError("interpolate requires exactly one of size or scale_factor")
        if mode == "nearest" and align_corners is not None:
            raise ValueError("align_corners applies to linear/bilinear/bicubic/trilinear interpolation")
        if align_corners is not None and type(align_corners) is not bool:
            raise TypeError("align_corners must be bool")
        if scale_factor is not None:
            scales = (scale_factor, scale_factor) if isinstance(scale_factor, (int, float)) else tuple(scale_factor)
            if len(scales) != 2 or any(not isinstance(s, (int, float)) or not math.isfinite(s) or s <= 0 for s in scales):
                raise ValueError("scale_factor requires two positive finite scales")
            if recompute_scale_factor is not True and any(s != int(s) for s in scales):
                raise NotImplementedError("noninteger scales require recompute_scale_factor=True or explicit size")
            size = tuple(math.floor(s * n) for s, n in zip(scales, input.shape[2:]))
        else:
            if recompute_scale_factor:
                raise ValueError("recompute_scale_factor is invalid with an explicit size")
            size = (size, size) if type(size) is int else tuple(size)
        if len(size) != 2 or any(type(s) is not int or s <= 0 for s in size):
            raise ValueError("interpolate output sizes must be two positive integers")
        if isinstance(input, _Symbol):
            return input.capture.resample(input, size, mode, bool(align_corners))
        return _TensorOperation("interpolate", size=size, mode=mode, align_corners=align_corners)(input)

    spatial_rank = input.ndim - 2
    if spatial_rank not in (1, 2, 3):
        raise ValueError("interpolate requires 3D (NCL), 4D (NCHW), or 5D (NCDHW) Tensor")
    if (size is None) == (scale_factor is None):
        raise ValueError("interpolate requires exactly one of size or scale_factor")
    if size is not None:
        target_sz = _ntuple(size, spatial_rank)
    else:
        sf = (float(scale_factor),) * spatial_rank if isinstance(scale_factor, (int, float)) else tuple(float(s) for s in scale_factor)
        target_sz = tuple(max(1, int(math.floor(s * d))) for s, d in zip(sf, input.shape[2:]))
    ac = bool(align_corners)
    eff_mode = "bilinear" if mode in ("linear", "trilinear") else mode

    # Separable linear operator along each spatial axis (runs via GPU matmul on GPU, NumPy matmul on CPU)
    cur = input
    for ax_i, out_d in enumerate(target_sz):
        axis = 2 + ax_i
        in_d = cur.shape[axis]
        if in_d == out_d:
            continue
        w_np = _build_resample_1d_matrix(in_d, out_d, eff_mode, ac, antialias)  # (out_d, in_d)
        w_t = Tensor(w_np.T.copy(), dtype=input._dtype_desc if input._dtype_desc.is_floating_point else _f32, device=input.device)
        perm_to_end = [i for i in range(cur.ndim) if i != axis] + [axis]
        moved = permute(cur, perm_to_end)
        res_end = matmul(moved, w_t)
        inv_perm = [perm_to_end.index(i) for i in range(cur.ndim)]
        cur = permute(res_end, inv_perm)
    return cur


def grid_sample(input, grid, mode: str = "bilinear", padding_mode: str = "zeros", align_corners=None):
    from ._plan import _Symbol
    if mode not in ("nearest", "bilinear") or padding_mode not in ("zeros", "border"):
        raise NotImplementedError("grid_sample supports nearest/bilinear and zeros/border padding")
    if align_corners is not None and type(align_corners) is not bool:
        raise TypeError("align_corners must be bool")
    if isinstance(input, _Symbol):
        return input.capture.grid_sample(input, grid, mode, padding_mode, bool(align_corners))

    if input.device != grid.device:
        raise ValueError("grid_sample requires input and grid on the same device")
    ac = bool(align_corners)
    if input.ndim == 4 and grid.ndim == 4 and grid.shape[-1] == 2:
        if input.device == "gpu" and (_uses_eager_tape(input) or _uses_eager_tape(grid)):
            from ._gpu_ops import gpu_grid_sample_2d_bwd, gpu_grid_sample_2d_fwd

            out_gpu = gpu_grid_sample_2d_fwd(input, grid, mode=mode, padding_mode=padding_mode, align_corners=ac)
            return attach_grad_fn(
                out_gpu,
                (input, grid),
                lambda go: gpu_grid_sample_2d_bwd(
                    go,
                    input,
                    grid,
                    mode=mode,
                    padding_mode=padding_mode,
                    align_corners=ac,
                    need_dx=input.requires_grad,
                    need_dgrid=grid.requires_grad,
                ),
                name="grid_sample2d",
            )
        from .modules import Module

        class _GridSample2DWrapper(Module):
            def forward(self, img, grd):
                return img.capture.grid_sample(img, grd, mode, padding_mode, ac)

        if not _uses_eager_tape(input) and not _uses_eager_tape(grid):
            return _GridSample2DWrapper()(input, grid)

    if input.ndim == 5 and grid.ndim == 5 and grid.shape[-1] == 3 and input.device == "gpu":
        from ._gpu_ops import gpu_grid_sample_3d_bwd, gpu_grid_sample_3d_fwd

        out_gpu3d = gpu_grid_sample_3d_fwd(input, grid, mode=mode, padding_mode=padding_mode, align_corners=ac)
        return attach_grad_fn(
            out_gpu3d,
            (input, grid),
            lambda go: gpu_grid_sample_3d_bwd(
                go,
                input,
                grid,
                mode=mode,
                padding_mode=padding_mode,
                align_corners=ac,
                need_dx=input.requires_grad,
                need_dgrid=grid.requires_grad,
            ),
            name="grid_sample3d",
        )

    x_np = _to_f32_np(input)
    g_np = _to_f32_np(grid)
    spatial_rank = input.ndim - 2
    if spatial_rank not in (2, 3) or g_np.shape[-1] != spatial_rank:
        raise ValueError("grid_sample expects 4D NCHW+NHW2 or 5D NCDHW+NDHW3")

    def _unnorm(coord: np.ndarray, size: int) -> np.ndarray:
        scale = np.float32((size - 1) * 0.5) if ac else np.float32(size * 0.5)
        shift = np.float32((size - 1) * 0.5)
        return coord * scale + shift

    if spatial_rank == 2:
        B, C, IH, IW = x_np.shape
        px = _unnorm(g_np[..., 0], IW)
        py = _unnorm(g_np[..., 1], IH)
        if mode == "nearest":
            ix = np.rint(px).astype(np.int64)
            iy = np.rint(py).astype(np.int64)
            valid = (ix >= 0) & (ix < IW) & (iy >= 0) & (iy < IH)
            ix_c, iy_c = np.clip(ix, 0, IW - 1), np.clip(iy, 0, IH - 1)
            b_idx = np.arange(B)[:, None, None]
            vals = x_np[b_idx, :, iy_c, ix_c].transpose(0, 3, 1, 2)
            if padding_mode == "zeros":
                vals = np.where(valid[:, None, :, :], vals, 0.0)
            out_n = _wrap_like(vals, input)

            def _bwd2d_nearest(grad_out: Tensor) -> tuple[Tensor | None, Tensor | None]:
                go = _to_f32_np(grad_out)
                dx = None
                if input.requires_grad:
                    dx_np = np.zeros_like(x_np)
                    eff_valid = np.ones_like(valid, dtype=np.float32) if padding_mode == "border" else valid.astype(np.float32)
                    contrib = go * eff_valid[:, None, :, :]
                    for b in range(B):
                        for ch in range(C):
                            np.add.at(dx_np[b, ch], (iy_c[b], ix_c[b]), contrib[b, ch])
                    dx = _wrap_like(dx_np, input)
                dg = Tensor.zeros(grid.shape, dtype=grid._dtype_desc, device=grid.device) if grid.requires_grad else None
                return dx, dg

            return attach_grad_fn(out_n, (input, grid), _bwd2d_nearest, name="grid_sample2d_nearest")

        x0 = np.floor(px).astype(np.int64)
        y0 = np.floor(py).astype(np.int64)
        x1 = x0 + 1
        y1 = y0 + 1
        wx = px - x0
        wy = py - y0

        def _gather_pt(ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
            if padding_mode == "border":
                ix_c, iy_c = np.clip(ix, 0, IW - 1), np.clip(iy, 0, IH - 1)
                return np.moveaxis(x_np[np.arange(B)[:, None, None], :, iy_c, ix_c], -1, 1)
            valid = (ix >= 0) & (ix < IW) & (iy >= 0) & (iy < IH)
            ix_c, iy_c = np.clip(ix, 0, IW - 1), np.clip(iy, 0, IH - 1)
            v = np.moveaxis(x_np[np.arange(B)[:, None, None], :, iy_c, ix_c], -1, 1)
            return np.where(valid[:, None, :, :], v, 0.0)

        Ia, Ib, Ic, Id = _gather_pt(x0, y0), _gather_pt(x1, y0), _gather_pt(x0, y1), _gather_pt(x1, y1)
        wa = ((1.0 - wx) * (1.0 - wy))[:, None, :, :]
        wb = (wx * (1.0 - wy))[:, None, :, :]
        wc = ((1.0 - wx) * wy)[:, None, :, :]
        wd = (wx * wy)[:, None, :, :]
        out_np = Ia * wa + Ib * wb + Ic * wc + Id * wd
        out = _wrap_like(out_np, input)

        def _bwd2d(grad_out: Tensor) -> tuple[Tensor | None, Tensor | None]:
            go = _to_f32_np(grad_out)
            dx = dg = None
            if input.requires_grad:
                dx_np = np.zeros_like(x_np)
                for ix, iy, w in ((x0, y0, wa[:, 0]), (x1, y0, wb[:, 0]), (x0, y1, wc[:, 0]), (x1, y1, wd[:, 0])):
                    if padding_mode == "border":
                        ix_c, iy_c = np.clip(ix, 0, IW - 1), np.clip(iy, 0, IH - 1)
                        valid = np.ones_like(w)
                    else:
                        valid = ((ix >= 0) & (ix < IW) & (iy >= 0) & (iy < IH)).astype(np.float32)
                        ix_c, iy_c = np.clip(ix, 0, IW - 1), np.clip(iy, 0, IH - 1)
                    contrib = go * (w * valid)[:, None, :, :]
                    for b in range(B):
                        for ch in range(C):
                            np.add.at(dx_np[b, ch], (iy_c[b], ix_c[b]), contrib[b, ch])
                dx = _wrap_like(dx_np, input)
            if grid.requires_grad:
                sx = float(IW - 1) * 0.5 if ac else float(IW) * 0.5
                sy = float(IH - 1) * 0.5 if ac else float(IH) * 0.5
                dgx = np.sum(go * ((Ib - Ia) * (1.0 - wy)[:, None] + (Id - Ic) * wy[:, None]), axis=1) * sx
                dgy = np.sum(go * ((Ic - Ia) * (1.0 - wx)[:, None] + (Id - Ib) * wx[:, None]), axis=1) * sy
                dg = _wrap_like(np.stack([dgx, dgy], axis=-1), grid)
            return dx, dg

        return attach_grad_fn(out, (input, grid), _bwd2d, name="grid_sample2d")

    B, C, ID, IH, IW = x_np.shape
    px, py, pz = _unnorm(g_np[..., 0], IW), _unnorm(g_np[..., 1], IH), _unnorm(g_np[..., 2], ID)
    if mode == "nearest":
        ix, iy, iz = np.rint(px).astype(np.int64), np.rint(py).astype(np.int64), np.rint(pz).astype(np.int64)
        valid = (ix >= 0) & (ix < IW) & (iy >= 0) & (iy < IH) & (iz >= 0) & (iz < ID)
        xc, yc, zc = np.clip(ix, 0, IW - 1), np.clip(iy, 0, IH - 1), np.clip(iz, 0, ID - 1)
        vals = np.moveaxis(x_np[np.arange(B)[:, None, None, None], :, zc, yc, xc], -1, 1)
        if padding_mode == "zeros":
            vals = np.where(valid[:, None, ...], vals, 0.0)
        out_3dn = _wrap_like(vals, input)

        def _bwd3d_nearest(grad_out: Tensor) -> tuple[Tensor | None, Tensor | None]:
            go = _to_f32_np(grad_out)
            dx = None
            if input.requires_grad:
                dx_np = np.zeros_like(x_np)
                eff_valid = np.ones_like(valid, dtype=np.float32) if padding_mode == "border" else valid.astype(np.float32)
                contrib = go * eff_valid[:, None, ...]
                for b in range(B):
                    for ch in range(C):
                        np.add.at(dx_np[b, ch], (zc[b], yc[b], xc[b]), contrib[b, ch])
                dx = _wrap_like(dx_np, input)
            dg = Tensor.zeros(grid.shape, dtype=grid._dtype_desc, device=grid.device) if grid.requires_grad else None
            return dx, dg

        return attach_grad_fn(out_3dn, (input, grid), _bwd3d_nearest, name="grid_sample3d_nearest")

    x0, y0, z0 = np.floor(px).astype(np.int64), np.floor(py).astype(np.int64), np.floor(pz).astype(np.int64)
    wx, wy, wz = px - x0, py - y0, pz - z0

    def _gather_pt3d(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray) -> np.ndarray:
        if padding_mode == "border":
            xc, yc, zc = np.clip(ix, 0, IW - 1), np.clip(iy, 0, IH - 1), np.clip(iz, 0, ID - 1)
            return np.moveaxis(x_np[np.arange(B)[:, None, None, None], :, zc, yc, xc], -1, 1)
        valid = (ix >= 0) & (ix < IW) & (iy >= 0) & (iy < IH) & (iz >= 0) & (iz < ID)
        xc, yc, zc = np.clip(ix, 0, IW - 1), np.clip(iy, 0, IH - 1), np.clip(iz, 0, ID - 1)
        v = np.moveaxis(x_np[np.arange(B)[:, None, None, None], :, zc, yc, xc], -1, 1)
        return np.where(valid[:, None, ...], v, 0.0)

    v000 = _gather_pt3d(x0, y0, z0)
    v100 = _gather_pt3d(x0 + 1, y0, z0)
    v010 = _gather_pt3d(x0, y0 + 1, z0)
    v110 = _gather_pt3d(x0 + 1, y0 + 1, z0)
    v001 = _gather_pt3d(x0, y0, z0 + 1)
    v101 = _gather_pt3d(x0 + 1, y0, z0 + 1)
    v011 = _gather_pt3d(x0, y0 + 1, z0 + 1)
    v111 = _gather_pt3d(x0 + 1, y0 + 1, z0 + 1)

    out_np = (
        v000 * ((1.0 - wx) * (1.0 - wy) * (1.0 - wz))[:, None]
        + v100 * (wx * (1.0 - wy) * (1.0 - wz))[:, None]
        + v010 * ((1.0 - wx) * wy * (1.0 - wz))[:, None]
        + v110 * (wx * wy * (1.0 - wz))[:, None]
        + v001 * ((1.0 - wx) * (1.0 - wy) * wz)[:, None]
        + v101 * (wx * (1.0 - wy) * wz)[:, None]
        + v011 * ((1.0 - wx) * wy * wz)[:, None]
        + v111 * (wx * wy * wz)[:, None]
    )
    out_3d = _wrap_like(out_np, input)

    def _bwd3d(grad_out: Tensor) -> tuple[Tensor | None, Tensor | None]:
        go = _to_f32_np(grad_out)
        dx = dg = None
        if input.requires_grad:
            dx_np = np.zeros_like(x_np)
            corners = (
                (x0, y0, z0, (1.0 - wx) * (1.0 - wy) * (1.0 - wz)),
                (x0 + 1, y0, z0, wx * (1.0 - wy) * (1.0 - wz)),
                (x0, y0 + 1, z0, (1.0 - wx) * wy * (1.0 - wz)),
                (x0 + 1, y0 + 1, z0, wx * wy * (1.0 - wz)),
                (x0, y0, z0 + 1, (1.0 - wx) * (1.0 - wy) * wz),
                (x0 + 1, y0, z0 + 1, wx * (1.0 - wy) * wz),
                (x0, y0 + 1, z0 + 1, (1.0 - wx) * wy * wz),
                (x0 + 1, y0 + 1, z0 + 1, wx * wy * wz),
            )
            for ix, iy, iz, w in corners:
                if padding_mode == "border":
                    xc, yc, zc = np.clip(ix, 0, IW - 1), np.clip(iy, 0, IH - 1), np.clip(iz, 0, ID - 1)
                    valid = np.ones_like(w)
                else:
                    valid = ((ix >= 0) & (ix < IW) & (iy >= 0) & (iy < IH) & (iz >= 0) & (iz < ID)).astype(np.float32)
                    xc, yc, zc = np.clip(ix, 0, IW - 1), np.clip(iy, 0, IH - 1), np.clip(iz, 0, ID - 1)
                contrib = go * (w * valid)[:, None, ...]
                for b in range(B):
                    for ch in range(C):
                        np.add.at(dx_np[b, ch], (zc[b], yc[b], xc[b]), contrib[b, ch])
            dx = _wrap_like(dx_np, input)
        if grid.requires_grad:
            sx = float(IW - 1) * 0.5 if ac else float(IW) * 0.5
            sy = float(IH - 1) * 0.5 if ac else float(IH) * 0.5
            sz = float(ID - 1) * 0.5 if ac else float(ID) * 0.5
            dgx = np.sum(
                go * (
                    ((v100 - v000) * (1.0 - wy)[:, None] + (v110 - v010) * wy[:, None]) * (1.0 - wz)[:, None]
                    + ((v101 - v001) * (1.0 - wy)[:, None] + (v111 - v011) * wy[:, None]) * wz[:, None]
                ),
                axis=1,
            ) * sx
            dgy = np.sum(
                go * (
                    ((v010 - v000) * (1.0 - wx)[:, None] + (v110 - v100) * wx[:, None]) * (1.0 - wz)[:, None]
                    + ((v011 - v001) * (1.0 - wx)[:, None] + (v111 - v101) * wx[:, None]) * wz[:, None]
                ),
                axis=1,
            ) * sy
            dgz = np.sum(
                go * (
                    ((v001 - v000) * (1.0 - wx)[:, None] + (v101 - v100) * wx[:, None]) * (1.0 - wy)[:, None]
                    + ((v011 - v010) * (1.0 - wx)[:, None] + (v111 - v110) * wx[:, None]) * wy[:, None]
                ),
                axis=1,
            ) * sz
            dg = _wrap_like(np.stack([dgx, dgy, dgz], axis=-1), grid)
        return dx, dg

    return attach_grad_fn(out_3d, (input, grid), _bwd3d, name="grid_sample3d")


# MSE and Cross-Entropy Losses for Compiled and Eager Execution


def _loss_value(input, target, objective):
    from contextlib import nullcontext
    from . import _primitives as p
    from ._grad import is_grad_enabled
    from ._tensor import _empty, _check_storage
    from infernux._work import _WorkCursor, _Operation
    from ._plan import _objective, _objective_values, _check_target_layout, _execute_work
    objective = _objective(objective, target)
    if not isinstance(input, Tensor) or not isinstance(target, Tensor) or input.device != target.device:
        raise ValueError("loss values require Tensors on the same device")
    _check_target_layout(target, objective, input.shape)
    if input.dtype.name != "float32":
        raise TypeError("loss values require float32 predictions")
    if is_grad_enabled() and (input.requires_grad or target.requires_grad):
        raise ValueError("differentiable loss requires a model result and a non-differentiable target")
    _check_storage((input._data, target._data))
    plan = input._value_plan
    values = []

    def empty(shape, dtype="float32"):
        value = _empty(shape, input.device, dtype)
        values.append(value)
        return value

    with plan.root._lock if plan is not None else nullcontext():
        try:
            output = empty(())
            if plan is not None:
                operations = plan._loss_operations(input._data, target, output, empty, objective=objective,
                                                   output_shape=input.shape)
            else:
                operations = tuple(_Operation(p.prepare(function, params, **facts), params)
                    for function, params, facts in _objective_values(objective, input.shape, input._data, target._data, output, empty))
            _execute_work(_WorkCursor(operations), input.device, tuple(op.program for op in operations))
            return Tensor._from_buffer(output, ())
        finally:
            p.retire(values)


def mse_loss(input, target, size_average=None, reduce=None, reduction: str = "mean"):
    if size_average is not None or reduce is not None or reduction not in ("mean", "sum", "none"):
        raise ValueError("mse_loss reduction must be 'mean', 'sum', or 'none'")
    from .program import _capture_program
    if (capture := _capture_program.get()) is not None:
        if reduction == "mean":
            return capture.loss(input, target, "mse")
        diff = input - target
        squared = diff * diff
        return squared.sum() if reduction == "sum" else squared
    from ._grad import is_grad_enabled
    if (
        isinstance(input, Tensor)
        and (getattr(input, "_grad_fn", None) is not None or reduction != "mean" or input._dtype_desc.name != "float32" or target.requires_grad)
    ):
        diff = input - target
        sq = diff * diff
        if reduction == "none":
            return sq
        return sq.mean() if reduction == "mean" else sq.sum()
    if not isinstance(input, Tensor) or input._run is None or not is_grad_enabled():
        return _loss_value(input, target, "mse")
    run = input._run
    with run.plan.root._lock:
        return run.plan.loss(run, target, output_index=input._value_index)


def cross_entropy(
    input,
    target,
    weight=None,
    size_average=None,
    ignore_index: int = -100,
    reduce=None,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
):
    if size_average is not None or reduce is not None or reduction not in ("mean", "sum", "none"):
        raise ValueError("cross_entropy reduction must be 'mean', 'sum', or 'none'")
    if type(ignore_index) is not int or not -(1 << 63) <= ignore_index < (1 << 63):
        raise TypeError("ignore_index must be a signed int64 integer")
    from ._plan import _CrossEntropy
    from .program import _capture_program, _ProgramSymbol
    capture = _capture_program.get()
    if not isinstance(target, Tensor) and not (capture is not None and isinstance(target, _ProgramSymbol)):
        raise TypeError("cross_entropy targets require a Tensor")
    sample = target
    if capture is not None and (label_smoothing != 0.0 or weight is not None or reduction == "none"):
        raise NotImplementedError("compiled cross entropy requires no weights or smoothing and a scalar reduction")
    if (
        capture is None
        and (
            getattr(input, "_grad_fn", None) is not None
            or label_smoothing != 0.0
            or weight is not None
            or reduction == "none"
            or input._run is None and input.requires_grad
        )
    ):
        axis = 0 if input.ndim == 1 else 1
        lsm = log_softmax(input, dim=axis)
        if not sample._dtype_desc.is_floating_point and not sample._dtype_desc.is_complex:
            if input.device == "gpu":
                from ._gpu_ops import gpu_pointwise_binary, gpu_where

                ig_t = Tensor(np.array([float(ignore_index)], dtype=np.float32), device="gpu")
                sf = sample.to(dtype=_f32)
                eq_ig = gpu_pointwise_binary(sf, ig_t, 7, out_dtype=_f32)
                valid_mask = 1.0 - eq_ig
                safe_idx = gpu_where(valid_mask, sf, Tensor.zeros((1,), dtype=_f32, device="gpu")).to(dtype=_i64)
                idx_t = unsqueeze(safe_idx, axis)
                nll = -gather(lsm, axis, idx_t).squeeze(axis)
                if weight is not None:
                    w_tok = gather(weight.reshape((-1,)), 0, safe_idx.reshape((-1,))).reshape(sample.shape)
                    valid_mask = valid_mask * w_tok
                if label_smoothing > 0.0:
                    smooth_loss = -lsm.mean(dim=axis)
                    nll = (1.0 - label_smoothing) * nll + label_smoothing * smooth_loss
                nll = nll * valid_mask
                if reduction == "none":
                    return nll
                if reduction == "sum":
                    return nll.sum()
                denom = clamp(valid_mask.sum(), min=1.0)
                return nll.sum() / denom

            idx_np = sample.numpy().astype(np.int64)
            valid = idx_np != ignore_index
            safe_idx = np.where(valid, idx_np, 0)
            idx_t = Tensor(np.expand_dims(safe_idx, axis=axis), dtype=_i64, device="cpu")
            nll = -gather(lsm, axis, idx_t).squeeze(axis)
            valid_f = valid.astype(np.float32)
            if weight is not None:
                w_np = weight.numpy().astype(np.float32)
                valid_f = valid_f * w_np[safe_idx]
            valid_mask = _wrap_like(valid_f, input)
            if label_smoothing > 0.0:
                smooth_loss = -lsm.mean(dim=axis)
                nll = (1.0 - label_smoothing) * nll + label_smoothing * smooth_loss
            nll = nll * valid_mask
            if reduction == "none":
                return nll
            if reduction == "sum":
                return nll.sum()
            denom = max(1.0, float(np.sum(valid_f)))
            return nll.sum() / denom
        losses = -(lsm * sample).sum(dim=axis)
        if reduction == "none":
            return losses
        return losses.mean() if reduction == "mean" else losses.sum()

    if sample.dtype.name not in ("int64", "float32"):
        raise TypeError("cross_entropy targets require float32 probabilities or int64 class indices")
    objective = _CrossEntropy(sample.dtype.name == "int64", ignore_index, reduction)
    if not objective.indexed and ignore_index != -100:
        raise ValueError("ignore_index applies only to class-index targets")
    if capture is not None:
        return capture.loss(input, target, objective)
    from ._grad import is_grad_enabled
    if not isinstance(input, Tensor) or input._run is None or not is_grad_enabled():
        return _loss_value(input, target, objective)
    run = input._run
    with run.plan.root._lock:
        return run.plan.loss(run, target, objective, output_index=input._value_index)
