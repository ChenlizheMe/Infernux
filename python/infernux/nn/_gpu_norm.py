"""GPU softmax, RMSNorm, and LayerNorm using shared Slang definitions."""

from __future__ import annotations

from functools import cache
from typing import Any
import math

import numpy as np

from infernux import compute

from ._gpu_pointwise import gpu_pointwise_unary
from ._gpu_runtime import (
    _alloc_amp_output,
    _can_use_wave_arith,
    _get_cached_kernel,
    _resolve_static_kernel,
    _SLANG_TENSOR_IO,
    _slang_wave_reduce_prelude,
    _tensor_amp_gpu,
    _workgroups,
    _wrap_amp_output,
    _wrap_f32_gpu_output,
    _wrap_reentrant_gpu_op,
)
from ._gpu_slang import builtin_slang
from ._gpu_tensor_kernels import (
    _as_f32_word_view,
    _as_u32_word_view,
    _float_bits_i32,
    _launch_push,
    _pack_push_meta,
    _slang_push_meta_decl,
    alloc_gpu_f32_slab,
    recycle_gpu_slab,
)
from .dtypes import DType, float32 as _f32


@cache
def _build_norm_slang(
    input_dtype=0,
    weight_dtype=0,
    output_dtype=0,
    *,
    bias_dtype=0,
    gradient_dtype=0,
    centered=False,
    static=False,
    backward=False,
    parameter_grad=False,
    has_bias=False,
    write_mean=False,
    write_rstd=False,
    use_wave=False,
    pair_out=True,
):
    defines = {
        "INPUT": input_dtype,
        "WEIGHT": weight_dtype,
        "BIAS_TYPE": bias_dtype,
        "GRAD": gradient_dtype,
        "OUTPUT": output_dtype,
        "CENTERED": int(centered),
        "STATIC": int(static),
        "BACKWARD": int(backward),
        "PARAM_GRAD": int(parameter_grad),
        "BIAS": int(has_bias),
        "WRITE_MEAN": int(write_mean),
        "WRITE_RSTD": int(write_rstd),
        "PAIR_OUTPUT": int(pair_out),
    }
    header = "".join(f"#define INX_NORM_{name} {value}\n" for name, value in defines.items())
    metadata = "import inx_specialization;\n" if static else _slang_push_meta_decl(2) + _SLANG_TENSOR_IO
    return (header + metadata + _slang_wave_reduce_prelude(use_wave)
            + '\n#line 1 "NN/Normalization.slang"\n' + builtin_slang("normalization"))


def build_static_rms_norm_fwd_op(
    x_buf: Any,
    w_buf: Any,
    y_buf: Any,
    *,
    rows: int,
    norm_size: int,
    eps: float,
    program_source: Any = None,
) -> tuple[compute.Kernel, tuple] | None:
    groups = _workgroups(max(1, rows))
    consts = {
        "ROWS": int(rows),
        "NORM_SIZE": int(norm_size),
        "EPS_BITS": _float_bits_i32(float(eps)),
        "GROUPS_X": int(groups[0]),
    }
    use_wave = _can_use_wave_arith() if program_source is None else False
    name = "static_rms_norm_fwd_wave" if use_wave else "static_rms_norm_fwd"
    kern = _resolve_static_kernel(
        (name, *sorted(consts.items())),
        name,
        _build_norm_slang(static=True, use_wave=use_wave),
        constants=consts,
        complete_writes=("Y",),
        program_source=program_source,
        work_read_indices=(0, 1),
        work_write_indices=(2,),
    )
    if kern is None:
        return None
    return kern, (x_buf, w_buf, y_buf, *groups)


def build_static_rms_norm_dx_op(
    x_buf: Any,
    w_buf: Any,
    dy_buf: Any,
    dx_buf: Any,
    *,
    rows: int,
    norm_size: int,
    eps: float,
    rstd_out_buf: Any = None,
    program_source: Any = None,
) -> tuple[compute.Kernel, tuple] | None:
    groups = _workgroups(max(1, rows))
    consts = {
        "ROWS": int(rows),
        "NORM_SIZE": int(norm_size),
        "EPS_BITS": _float_bits_i32(float(eps)),
        "GROUPS_X": int(groups[0]),
    }
    write_rstd = rstd_out_buf is not None
    use_wave = _can_use_wave_arith() if program_source is None else False
    base_name = "static_rms_norm_dx_rstd" if write_rstd else "static_rms_norm_dx"
    name = f"{base_name}_wave" if use_wave else base_name
    writes = ("dX", "rstd_out") if write_rstd else ("dX",)
    w_idx = (3, 4) if write_rstd else (3,)
    kern = _resolve_static_kernel(
        (name, *sorted(consts.items())),
        name,
        _build_norm_slang(static=True, backward=True, write_rstd=write_rstd, use_wave=use_wave),
        constants=consts,
        complete_writes=writes,
        program_source=program_source,
        work_read_indices=(0, 1, 2),
        work_write_indices=w_idx,
    )
    if kern is None:
        return None
    if write_rstd:
        return kern, (x_buf, w_buf, dy_buf, dx_buf, rstd_out_buf, *groups)
    return kern, (x_buf, w_buf, dy_buf, dx_buf, *groups)


def build_static_rms_norm_dw_op(
    x_buf: Any,
    dy_buf: Any,
    rstd_buf: Any,
    dw_buf: Any,
    *,
    rows: int,
    norm_size: int,
    program_source: Any = None,
) -> tuple[compute.Kernel, tuple] | None:
    groups = _workgroups(max(1, norm_size))
    consts = {"ROWS": int(rows), "NORM_SIZE": int(norm_size), "GROUPS_X": int(groups[0])}
    use_wave = _can_use_wave_arith() if program_source is None else False
    name = "static_rms_norm_dw_wave" if use_wave else "static_rms_norm_dw"
    kern = _resolve_static_kernel(
        (name, *sorted(consts.items())),
        name,
        _build_norm_slang(static=True, parameter_grad=True, use_wave=use_wave),
        constants=consts,
        complete_writes=("dW",),
        program_source=program_source,
        work_read_indices=(0, 1, 2),
        work_write_indices=(3,),
    )
    if kern is None:
        return None
    return kern, (x_buf, dy_buf, rstd_buf, dw_buf, *groups)


def build_static_layer_norm_fwd_op(
    x_buf: Any,
    w_buf: Any,
    b_buf: Any,
    y_buf: Any,
    *,
    rows: int,
    norm_size: int,
    has_bias: bool,
    eps: float,
    program_source: Any = None,
) -> tuple[compute.Kernel, tuple] | None:
    groups = _workgroups(max(1, rows))
    consts = {
        "ROWS": int(rows),
        "NORM_SIZE": int(norm_size),
        "HAS_BIAS": 1 if has_bias else 0,
        "EPS_BITS": _float_bits_i32(float(eps)),
        "GROUPS_X": int(groups[0]),
    }
    use_wave = _can_use_wave_arith() if program_source is None else False
    base = "static_layer_norm_fwd" if has_bias else "static_layer_norm_fwd_nobias"
    name = f"{base}_wave" if use_wave else base
    read_idx = (0, 1, 2) if has_bias else (0, 1)
    write_idx = (3,) if has_bias else (2,)
    kern = _resolve_static_kernel(
        (name, *sorted(consts.items())),
        name,
        _build_norm_slang(centered=True, static=True, has_bias=has_bias, use_wave=use_wave),
        constants=consts,
        complete_writes=("Y",),
        program_source=program_source,
        work_read_indices=read_idx,
        work_write_indices=write_idx,
    )
    if kern is None and program_source is not None and not has_bias:
        kern = _resolve_static_kernel(
            ("static_layer_norm_fwd", *sorted(consts.items())),
            "static_layer_norm_fwd",
            _build_norm_slang(centered=True, static=True, has_bias=True),
            constants=consts,
            complete_writes=("Y",),
            program_source=program_source,
            work_read_indices=read_idx,
            work_write_indices=write_idx,
        )
    if kern is None:
        return None
    inputs = (x_buf, w_buf, b_buf) if has_bias else (x_buf, w_buf)
    return kern, (*inputs, y_buf, *groups)


def build_static_layer_norm_dx_op(
    x_buf: Any,
    w_buf: Any,
    dy_buf: Any,
    dx_buf: Any,
    *,
    rows: int,
    norm_size: int,
    eps: float,
    mu_out_buf: Any = None,
    rstd_out_buf: Any = None,
    program_source: Any = None,
) -> tuple[compute.Kernel, tuple] | None:
    groups = _workgroups(max(1, rows))
    consts = {
        "ROWS": int(rows),
        "NORM_SIZE": int(norm_size),
        "EPS_BITS": _float_bits_i32(float(eps)),
        "GROUPS_X": int(groups[0]),
    }
    w_mu = mu_out_buf is not None
    w_rs = rstd_out_buf is not None
    use_wave = _can_use_wave_arith() if program_source is None else False
    suffix = ("_mu" if w_mu else "") + ("_rstd" if w_rs else "") + ("_wave" if use_wave else "")
    name = f"static_layer_norm_dx{suffix}"
    writes: list[str] = ["dX"]
    extra_bufs: list[Any] = []
    if w_mu:
        writes.append("mu_out")
        extra_bufs.append(mu_out_buf)
    if w_rs:
        writes.append("rstd_out")
        extra_bufs.append(rstd_out_buf)
    write_idx = tuple(range(3, 4 + len(extra_bufs)))
    kern = _resolve_static_kernel(
        (name, *sorted(consts.items())),
        name,
        _build_norm_slang(centered=True, static=True, backward=True,
                          write_mean=w_mu, write_rstd=w_rs, use_wave=use_wave),
        constants=consts,
        complete_writes=tuple(writes),
        program_source=program_source,
        work_read_indices=(0, 1, 2),
        work_write_indices=write_idx,
    )
    if kern is None:
        return None
    return kern, (x_buf, w_buf, dy_buf, dx_buf, *extra_bufs, *groups)


def build_static_layer_norm_dw_op(
    x_buf: Any,
    dy_buf: Any,
    mean_buf: Any,
    rstd_buf: Any,
    dw_buf: Any,
    *,
    rows: int,
    norm_size: int,
    program_source: Any = None,
) -> tuple[compute.Kernel, tuple] | None:
    groups = _workgroups(max(1, norm_size))
    consts = {"ROWS": int(rows), "NORM_SIZE": int(norm_size), "GROUPS_X": int(groups[0])}
    use_wave = _can_use_wave_arith() if program_source is None else False
    name = "static_layer_norm_dw_wave" if use_wave else "static_layer_norm_dw"
    kern = _resolve_static_kernel(
        (name, *sorted(consts.items())),
        name,
        _build_norm_slang(centered=True, static=True, parameter_grad=True, use_wave=use_wave),
        constants=consts,
        complete_writes=("dW",),
        program_source=program_source,
        work_read_indices=(0, 1, 2, 3),
        work_write_indices=(4,),
    )
    if kern is None:
        return None
    return kern, (x_buf, dy_buf, mean_buf, rstd_buf, dw_buf, *groups)


@cache
def _build_softmax_slang(input_dtype=0, output_dtype=0, *, gradient_dtype=0,
                         backward=False, static=False, use_wave=False, pair_out=False):
    defines = {
        "BACKWARD": int(backward),
        "STATIC": int(static),
        "INPUT": input_dtype,
        "GRAD": gradient_dtype,
        "OUTPUT": output_dtype,
        "PAIR_OUTPUT": int(pair_out),
    }
    header = "".join(f"#define INX_SM_{name} {value}\n" for name, value in defines.items())
    metadata = "import inx_specialization;\n" if static else _slang_push_meta_decl(2)
    tensor_io = _SLANG_TENSOR_IO if input_dtype or output_dtype or gradient_dtype else ""
    return (header + metadata + tensor_io + _slang_wave_reduce_prelude(use_wave)
            + '\n#line 1 "NN/Softmax.slang"\n' + builtin_slang("softmax"))


def build_static_softmax_fwd_op(
    x_buf: Any,
    y_buf: Any,
    *,
    rows: int,
    cols: int,
    inner: int = 1,
    log_mode: bool = False,
    program_source: Any = None,
) -> tuple[compute.Kernel, tuple] | None:
    inner_s = max(1, int(inner))
    groups = _workgroups(max(1, rows))
    consts = {
        "ROWS": int(rows),
        "COLS": int(cols),
        "INNER_STRIDE": inner_s,
        "LOG_MODE": 1 if log_mode else 0,
        "GROUPS_X": int(groups[0]),
    }
    use_wave = _can_use_wave_arith() if program_source is None else False
    name = "static_softmax_fwd_wave" if use_wave else "static_softmax_fwd"
    kern = _resolve_static_kernel(
        (name, *sorted(consts.items())),
        name,
        _build_softmax_slang(static=True, use_wave=use_wave),
        constants=consts,
        complete_writes=("Y",),
        program_source=program_source,
        work_read_indices=(0,),
        work_write_indices=(1,),
    )
    if kern is None:
        return None
    return kern, (x_buf, y_buf, *groups)


def build_static_softmax_bwd_op(
    y_buf: Any,
    dy_buf: Any,
    dx_buf: Any,
    *,
    rows: int,
    cols: int,
    inner: int = 1,
    log_mode: bool = False,
    program_source: Any = None,
) -> tuple[compute.Kernel, tuple] | None:
    inner_s = max(1, int(inner))
    groups = _workgroups(max(1, rows))
    consts = {
        "ROWS": int(rows),
        "COLS": int(cols),
        "INNER_STRIDE": inner_s,
        "LOG_MODE": 1 if log_mode else 0,
        "GROUPS_X": int(groups[0]),
    }
    use_wave = _can_use_wave_arith() if program_source is None else False
    name = "static_softmax_bwd_wave" if use_wave else "static_softmax_bwd"
    kern = _resolve_static_kernel(
        (name, *sorted(consts.items())),
        name,
        _build_softmax_slang(backward=True, static=True, use_wave=use_wave),
        constants=consts,
        complete_writes=("dX",),
        program_source=program_source,
        work_read_indices=(0, 1),
        work_write_indices=(2,),
    )
    if kern is None:
        return None
    return kern, (y_buf, dy_buf, dx_buf, *groups)


@_wrap_reentrant_gpu_op
def gpu_softmax(x: Any, dim: int | None, *, log_mode: bool = False):
    from ._tensor import Tensor

    x_in, dt_in, x_tmp = _tensor_amp_gpu(x)
    rank = x_in.ndim
    if rank == 0:
        if x_tmp:
            x_in._data._close(flush=False)
        return gpu_pointwise_unary(x, 16, 0.0, 0.0 if log_mode else 1.0)
    numel = x_in.numel()
    target_dt = x._dtype_desc if x._dtype_desc.is_floating_point else _f32
    if numel == 0:
        if x_tmp:
            x_in._data._close(flush=False)
        return Tensor.zeros(x.shape, dtype=target_dt, device="gpu")

    axis = (-1 if dim is None else int(dim)) % rank
    width = x_in.shape[axis]
    outer = math.prod(x_in.shape[:axis]) if axis > 0 else 1
    inner = math.prod(x_in.shape[axis + 1 :]) if axis + 1 < rank else 1
    fibers = max(1, outer * inner)
    groups = _workgroups(fibers)
    gx = groups[0]

    out_raw, dt_out = _alloc_amp_output(numel, target_dt)
    pair_out = inner == 1 and (width & 1) == 0
    if dt_out != 0 and not pair_out:
        out_raw.zero()
    xv, cx = (_as_f32_word_view(x_in._data, numel) if dt_in == 0 else _as_u32_word_view(x_in._data))
    yv, cy = (_as_f32_word_view(out_raw, numel) if dt_out == 0 else _as_u32_word_view(out_raw))

    use_wave = _can_use_wave_arith()
    writes = ("Y",) if (dt_out == 0 or pair_out) else ()
    kern = _get_cached_kernel(
        ("softmax_fwd_v2", dt_in, dt_out, use_wave, pair_out),
        f"softmax_fwd_i{dt_in}o{dt_out}_w{int(use_wave)}_p{int(pair_out)}",
        _build_softmax_slang(dt_in, dt_out, use_wave=use_wave, pair_out=pair_out),
        complete_writes=writes,
    )
    pc_bytes = _pack_push_meta((fibers, width, inner, 1 if log_mode else 0, gx, 0, 0, 0), 2)
    try:
        _launch_push(kern, (xv, yv), groups, push_constants=pc_bytes)
    finally:
        if cx:
            xv._close(flush=False)
        if cy:
            yv._close(flush=False)
        if x_tmp:
            x_in._data._close(flush=False)
    return _wrap_amp_output(out_raw, x.shape, dt_out, target_dt)


@_wrap_reentrant_gpu_op
def gpu_softmax_bwd(y: Any, grad_out: Any, dim: int | None, *, log_mode: bool = False):
    """Fused GPU Softmax / LogSoftmax backward with wave reduction and native FP16/BF16/FP32 IO."""
    from ._tensor import Tensor

    y_in, dt_y, y_tmp = _tensor_amp_gpu(y)
    dy_in, dt_dy, dy_tmp = _tensor_amp_gpu(grad_out)
    rank = y_in.ndim
    target_dt = y._dtype_desc if y._dtype_desc.is_floating_point else _f32
    if rank == 0:
        if y_tmp:
            y_in._data._close(flush=False)
        if dy_tmp:
            dy_in._data._close(flush=False)
        return gpu_pointwise_unary(grad_out, 16, 0.0, 0.0, out_dtype=target_dt)
    numel = y_in.numel()
    if numel == 0:
        if y_tmp:
            y_in._data._close(flush=False)
        if dy_tmp:
            dy_in._data._close(flush=False)
        return Tensor.zeros(y.shape, dtype=target_dt, device="gpu")

    axis = (-1 if dim is None else int(dim)) % rank
    width = y_in.shape[axis]
    outer = math.prod(y_in.shape[:axis]) if axis > 0 else 1
    inner = math.prod(y_in.shape[axis + 1 :]) if axis + 1 < rank else 1
    fibers = max(1, outer * inner)
    groups = _workgroups(fibers)
    gx = groups[0]

    dx_raw, dt_dx = _alloc_amp_output(numel, target_dt)
    pair_out = inner == 1 and (width & 1) == 0
    if dt_dx != 0 and not pair_out:
        dx_raw.zero()
    yv, cy = (_as_f32_word_view(y_in._data, numel) if dt_y == 0 else _as_u32_word_view(y_in._data))
    dyv, cdy = (_as_f32_word_view(dy_in._data, numel) if dt_dy == 0 else _as_u32_word_view(dy_in._data))
    dxv, cdx = (_as_f32_word_view(dx_raw, numel) if dt_dx == 0 else _as_u32_word_view(dx_raw))

    use_wave = _can_use_wave_arith()
    writes = ("dX",) if (dt_dx == 0 or pair_out) else ()
    kern = _get_cached_kernel(
        ("softmax_bwd_v2", dt_y, dt_dy, dt_dx, use_wave, pair_out),
        f"softmax_bwd_y{dt_y}dy{dt_dy}dx{dt_dx}_w{int(use_wave)}_p{int(pair_out)}",
        _build_softmax_slang(dt_y, dt_dx, gradient_dtype=dt_dy, backward=True, use_wave=use_wave, pair_out=pair_out),
        complete_writes=writes,
    )
    pc_bytes = _pack_push_meta((fibers, width, inner, 1 if log_mode else 0, gx, 0, 0, 0), 2)
    try:
        _launch_push(kern, (yv, dyv, dxv), groups, push_constants=pc_bytes)
    finally:
        if cy:
            yv._close(flush=False)
        if cdy:
            dyv._close(flush=False)
        if cdx:
            dxv._close(flush=False)
        if y_tmp:
            y_in._data._close(flush=False)
        if dy_tmp:
            dy_in._data._close(flush=False)
    return _wrap_amp_output(dx_raw, y.shape, dt_dx, target_dt)


def _gpu_norm_dw_db_reduce(
    x_in: Any,
    dt_x: int,
    dy_in: Any,
    dt_dy: int,
    mean_t: Any | None,
    rstd_t: Any,
    rows: int,
    norm_size: int,
    *,
    weight: Any | None,
    bias: Any | None,
    need_dw: bool,
    need_db: bool,
):
    dw_slab = db_slab = None
    if need_dw and weight is not None:
        dw_buf = compute.Buffer._empty(shape=max(1, norm_size), dtype=np.float32, device="gpu")
    else:
        dw_slab = alloc_gpu_f32_slab(1)
        dw_buf = dw_slab
    if need_db and bias is not None:
        db_buf = compute.Buffer._empty(shape=max(1, norm_size), dtype=np.float32, device="gpu")
    else:
        db_slab = alloc_gpu_f32_slab(1)
        db_buf = db_slab

    xv, cx = _as_u32_word_view(x_in._data)
    dyv, cdy = _as_u32_word_view(dy_in._data)
    rv, cr = _as_f32_word_view(rstd_t._data, max(1, rows))
    if mean_t is not None:
        mv, cm = _as_f32_word_view(mean_t._data, max(1, rows))
        has_mean = 1
    else:
        mv, cm = rv, False
        has_mean = 0
    dwv, cdw = _as_f32_word_view(dw_buf, max(1, norm_size if (need_dw and weight is not None) else 1))
    dbv, cdb = _as_f32_word_view(db_buf, max(1, norm_size if (need_db and bias is not None) else 1))

    groups = _workgroups(max(1, norm_size))
    use_wave = _can_use_wave_arith()
    pc_bytes = _pack_push_meta(
        (rows, int(norm_size), has_mean, 1 if (need_dw and weight is not None) else 0, 1 if (need_db and bias is not None) else 0, groups[0], 0, 0),
        2,
    )
    kern = _get_cached_kernel(
        ("norm_dw_db_v2", dt_x, dt_dy, use_wave),
        f"norm_dw_db_x{dt_x}dy{dt_dy}_w{int(use_wave)}",
        _build_norm_slang(dt_x, gradient_dtype=dt_dy, parameter_grad=True, use_wave=use_wave),
        complete_writes=("dW", "dB"),
    )
    try:
        _launch_push(kern, (xv, dyv, mv, rv, dwv, dbv), groups, push_constants=pc_bytes)
    finally:
        if cx:
            xv._close(flush=False)
        if cdy:
            dyv._close(flush=False)
        if cm:
            mv._close(flush=False)
        if cr:
            rv._close(flush=False)
        if cdw:
            dwv._close(flush=False)
        if cdb:
            dbv._close(flush=False)
        recycle_gpu_slab(dw_slab)
        recycle_gpu_slab(db_slab)

    dw_t = _wrap_f32_gpu_output(dw_buf, weight.shape, weight._dtype_desc) if (need_dw and weight is not None) else None
    db_t = _wrap_f32_gpu_output(db_buf, bias.shape, bias._dtype_desc) if (need_db and bias is not None) else None
    return dw_t, db_t


@_wrap_reentrant_gpu_op
def gpu_rms_norm_fwd(x: Any, weight: Any | None, norm_size: int, eps: float, out_dtype: DType | None = None):
    from ._tensor import Tensor

    x_in, dt_x, x_tmp = _tensor_amp_gpu(x)
    w_in, dt_w, w_tmp = (_tensor_amp_gpu(weight) if weight is not None else (None, 0, False))
    numel = x_in.numel()
    rows = max(1, numel // max(1, norm_size))
    target_dt = out_dtype or x._dtype_desc
    y_raw, dt_out = _alloc_amp_output(numel, target_dt)
    even_d = (int(norm_size) & 1) == 0
    if dt_out != 0 and not even_d:
        y_raw.zero()
    rstd_buf = compute.Buffer._empty(shape=rows, dtype=np.float32, device="gpu")

    xv, cx = _as_u32_word_view(x_in._data)
    if w_in is not None:
        wv, cw = _as_u32_word_view(w_in._data)
        has_w = 1
    else:
        wv, cw = xv, False
        has_w = 0
    yv, cy = (_as_f32_word_view(y_raw, max(1, numel)) if dt_out == 0 else _as_u32_word_view(y_raw))

    groups = _workgroups(rows)
    use_wave = _can_use_wave_arith()
    writes = ("Y", "rstd_buf") if (dt_out == 0 or even_d) else ("rstd_buf",)
    kern = _get_cached_kernel(
        ("rms_norm_fwd_v2", dt_x, dt_w, dt_out, use_wave, even_d),
        f"rms_norm_fwd_x{dt_x}w{dt_w}o{dt_out}_wv{int(use_wave)}_e{int(even_d)}",
        _build_norm_slang(dt_x, dt_w, dt_out, use_wave=use_wave, pair_out=even_d),
        complete_writes=writes,
    )
    pc_bytes = _pack_push_meta((rows, int(norm_size), has_w, _float_bits_i32(float(eps)), groups[0], 0, 0, 0), 2)
    try:
        _launch_push(kern, (xv, wv, yv, rstd_buf), groups, push_constants=pc_bytes)
    finally:
        if cx:
            xv._close(flush=False)
        if cw:
            wv._close(flush=False)
        if cy:
            yv._close(flush=False)
        if x_tmp:
            x_in._data._close(flush=False)
        if w_tmp and w_in is not None:
            w_in._data._close(flush=False)
    rstd_t = Tensor._from_buffer(rstd_buf, (rows, 1), dtype_desc=_f32)
    rstd_buf._close(flush=False)
    return _wrap_amp_output(y_raw, x.shape, dt_out, target_dt), rstd_t


@_wrap_reentrant_gpu_op
def gpu_rms_norm_bwd(
    x: Any,
    weight: Any | None,
    grad_out: Any,
    rstd_t: Any,
    norm_size: int,
    *,
    need_dx: bool,
    need_dw: bool,
):
    x_in, dt_x, x_tmp = _tensor_amp_gpu(x)
    w_in, dt_w, w_tmp = (_tensor_amp_gpu(weight) if weight is not None else (None, 0, False))
    dy_in, dt_dy, dy_tmp = _tensor_amp_gpu(grad_out)
    numel = x_in.numel()
    rows = max(1, numel // max(1, norm_size))
    dx_t = dw_t = None
    try:
        if need_dx:
            dx_raw, dt_dx = _alloc_amp_output(numel, x._dtype_desc)
            even_d = (int(norm_size) & 1) == 0
            if dt_dx != 0 and not even_d:
                dx_raw.zero()
            xv, cx = _as_u32_word_view(x_in._data)
            dyv, cdy = _as_u32_word_view(dy_in._data)
            rv, cr = _as_f32_word_view(rstd_t._data, rows)
            if w_in is not None:
                wv, cw = _as_u32_word_view(w_in._data)
                has_w = 1
            else:
                wv, cw = xv, False
                has_w = 0
            dxv, cdx = (_as_f32_word_view(dx_raw, max(1, numel)) if dt_dx == 0 else _as_u32_word_view(dx_raw))
            groups = _workgroups(rows)
            use_wave = _can_use_wave_arith()
            writes = ("dX",) if (dt_dx == 0 or even_d) else ()
            kern = _get_cached_kernel(
                ("rms_norm_bwd_v2", dt_x, dt_w, dt_dy, dt_dx, use_wave, even_d),
                f"rms_norm_bwd_x{dt_x}w{dt_w}dy{dt_dy}dx{dt_dx}_wv{int(use_wave)}_e{int(even_d)}",
                _build_norm_slang(dt_x, dt_w, dt_dx, gradient_dtype=dt_dy, backward=True,
                                  use_wave=use_wave, pair_out=even_d),
                complete_writes=writes,
            )
            pc_bytes = _pack_push_meta((rows, int(norm_size), has_w, groups[0], 0, 0, 0, 0), 2)
            try:
                _launch_push(kern, (xv, wv, dyv, rv, dxv), groups, push_constants=pc_bytes)
            finally:
                if cx:
                    xv._close(flush=False)
                if cw:
                    wv._close(flush=False)
                if cdy:
                    dyv._close(flush=False)
                if cr:
                    rv._close(flush=False)
                if cdx:
                    dxv._close(flush=False)
            dx_t = _wrap_amp_output(dx_raw, x.shape, dt_dx, x._dtype_desc)
        if need_dw and weight is not None:
            dw_t, _ = _gpu_norm_dw_db_reduce(
                x_in,
                dt_x,
                dy_in,
                dt_dy,
                None,
                rstd_t,
                rows,
                norm_size,
                weight=weight,
                bias=None,
                need_dw=True,
                need_db=False,
            )
    finally:
        if x_tmp:
            x_in._data._close(flush=False)
        if w_tmp and w_in is not None:
            w_in._data._close(flush=False)
        if dy_tmp:
            dy_in._data._close(flush=False)
    return dx_t, dw_t


@_wrap_reentrant_gpu_op
def gpu_layer_norm_fwd(
    x: Any,
    weight: Any | None,
    bias: Any | None,
    norm_size: int,
    eps: float,
    out_dtype: DType | None = None,
):
    from ._tensor import Tensor

    x_in, dt_x, x_tmp = _tensor_amp_gpu(x)
    w_in, dt_w, w_tmp = (_tensor_amp_gpu(weight) if weight is not None else (None, 0, False))
    b_in, dt_b, b_tmp = (_tensor_amp_gpu(bias) if bias is not None else (None, 0, False))
    numel = x_in.numel()
    rows = max(1, numel // max(1, norm_size))
    target_dt = out_dtype or x._dtype_desc
    y_raw, dt_out = _alloc_amp_output(numel, target_dt)
    even_d = (int(norm_size) & 1) == 0
    if dt_out != 0 and not even_d:
        y_raw.zero()
    mean_buf = compute.Buffer._empty(shape=rows, dtype=np.float32, device="gpu")
    rstd_buf = compute.Buffer._empty(shape=rows, dtype=np.float32, device="gpu")

    xv, cx = _as_u32_word_view(x_in._data)
    if w_in is not None:
        wv, cw = _as_u32_word_view(w_in._data)
        has_w = 1
    else:
        wv, cw = xv, False
        has_w = 0
    if b_in is not None:
        bv, cb = _as_u32_word_view(b_in._data)
        has_b = 1
    else:
        bv, cb = xv, False
        has_b = 0
    yv, cy = (_as_f32_word_view(y_raw, max(1, numel)) if dt_out == 0 else _as_u32_word_view(y_raw))

    groups = _workgroups(rows)
    use_wave = _can_use_wave_arith()
    writes = ("Y", "mean_buf", "rstd_buf") if (dt_out == 0 or even_d) else ("mean_buf", "rstd_buf")
    kern = _get_cached_kernel(
        ("layer_norm_fwd_v2", dt_x, dt_w, dt_b, dt_out, use_wave, even_d),
        f"layer_norm_fwd_x{dt_x}w{dt_w}b{dt_b}o{dt_out}_wv{int(use_wave)}_e{int(even_d)}",
        _build_norm_slang(dt_x, dt_w, dt_out, bias_dtype=dt_b, centered=True,
                          use_wave=use_wave, pair_out=even_d),
        complete_writes=writes,
    )
    pc_bytes = _pack_push_meta((rows, int(norm_size), has_w, has_b, _float_bits_i32(float(eps)), groups[0], 0, 0), 2)
    try:
        _launch_push(kern, (xv, wv, bv, yv, mean_buf, rstd_buf), groups, push_constants=pc_bytes)
    finally:
        if cx:
            xv._close(flush=False)
        if cw:
            wv._close(flush=False)
        if cb:
            bv._close(flush=False)
        if cy:
            yv._close(flush=False)
        if x_tmp:
            x_in._data._close(flush=False)
        if w_tmp and w_in is not None:
            w_in._data._close(flush=False)
        if b_tmp and b_in is not None:
            b_in._data._close(flush=False)
    mean_t = Tensor._from_buffer(mean_buf, (rows, 1), dtype_desc=_f32)
    rstd_t = Tensor._from_buffer(rstd_buf, (rows, 1), dtype_desc=_f32)
    mean_buf._close(flush=False)
    rstd_buf._close(flush=False)
    return _wrap_amp_output(y_raw, x.shape, dt_out, target_dt), mean_t, rstd_t


@_wrap_reentrant_gpu_op
def gpu_layer_norm_bwd(
    x: Any,
    weight: Any | None,
    bias: Any | None,
    grad_out: Any,
    mean_t: Any,
    rstd_t: Any,
    norm_size: int,
    *,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
):
    x_in, dt_x, x_tmp = _tensor_amp_gpu(x)
    w_in, dt_w, w_tmp = (_tensor_amp_gpu(weight) if weight is not None else (None, 0, False))
    dy_in, dt_dy, dy_tmp = _tensor_amp_gpu(grad_out)
    numel = x_in.numel()
    rows = max(1, numel // max(1, norm_size))
    dx_t = dw_t = db_t = None
    try:
        if need_dx:
            dx_raw, dt_dx = _alloc_amp_output(numel, x._dtype_desc)
            even_d = (int(norm_size) & 1) == 0
            if dt_dx != 0 and not even_d:
                dx_raw.zero()
            xv, cx = _as_u32_word_view(x_in._data)
            dyv, cdy = _as_u32_word_view(dy_in._data)
            mv, cm = _as_f32_word_view(mean_t._data, rows)
            rv, cr = _as_f32_word_view(rstd_t._data, rows)
            if w_in is not None:
                wv, cw = _as_u32_word_view(w_in._data)
                has_w = 1
            else:
                wv, cw = xv, False
                has_w = 0
            dxv, cdx = (_as_f32_word_view(dx_raw, max(1, numel)) if dt_dx == 0 else _as_u32_word_view(dx_raw))
            groups = _workgroups(rows)
            use_wave = _can_use_wave_arith()
            writes = ("dX",) if (dt_dx == 0 or even_d) else ()
            kern = _get_cached_kernel(
                ("layer_norm_bwd_v2", dt_x, dt_w, dt_dy, dt_dx, use_wave, even_d),
                f"layer_norm_bwd_x{dt_x}w{dt_w}dy{dt_dy}dx{dt_dx}_wv{int(use_wave)}_e{int(even_d)}",
                _build_norm_slang(dt_x, dt_w, dt_dx, gradient_dtype=dt_dy, centered=True,
                                  backward=True, use_wave=use_wave, pair_out=even_d),
                complete_writes=writes,
            )
            pc_bytes = _pack_push_meta((rows, int(norm_size), has_w, groups[0], 0, 0, 0, 0), 2)
            try:
                _launch_push(kern, (xv, wv, dyv, mv, rv, dxv), groups, push_constants=pc_bytes)
            finally:
                if cx:
                    xv._close(flush=False)
                if cw:
                    wv._close(flush=False)
                if cdy:
                    dyv._close(flush=False)
                if cm:
                    mv._close(flush=False)
                if cr:
                    rv._close(flush=False)
                if cdx:
                    dxv._close(flush=False)
            dx_t = _wrap_amp_output(dx_raw, x.shape, dt_dx, x._dtype_desc)
        if (need_dw and weight is not None) or (need_db and bias is not None):
            dw_t, db_t = _gpu_norm_dw_db_reduce(
                x_in,
                dt_x,
                dy_in,
                dt_dy,
                mean_t,
                rstd_t,
                rows,
                norm_size,
                weight=weight,
                bias=bias,
                need_dw=bool(need_dw and weight is not None),
                need_db=bool(need_db and bias is not None),
            )
    finally:
        if x_tmp:
            x_in._data._close(flush=False)
        if w_tmp and w_in is not None:
            w_in._data._close(flush=False)
        if dy_tmp:
            dy_in._data._close(flush=False)
    return dx_t, dw_t, db_t
