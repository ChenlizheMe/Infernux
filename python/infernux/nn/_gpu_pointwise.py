"""GPU pointwise arithmetic, elementwise adjoints, and reductions."""

from __future__ import annotations

from typing import Any
import math

import numpy as np

from infernux import compute

from ._gpu_indexing import gpu_cat
from ._gpu_runtime import (
    _alloc_amp_output,
    _can_use_wave_arith,
    _compute_batch_strides,
    _get_cached_kernel,
    _meta_buf,
    _SLANG_TENSOR_IO,
    _slang_wave_reduce_prelude,
    _tensor_amp_gpu,
    _tensor_f32_gpu,
    _workgroups,
    _workgroups_threads,
    _wrap_amp_output,
    _wrap_f32_gpu_output,
    _wrap_reentrant_gpu_op,
)
from ._gpu_tensor_kernels import (
    _as_f32_word_view,
    _as_u32_word_view,
    _float_bits_i32,
    _launch_push,
    _pack_push_meta,
    _slang_push_meta_decl,
    alloc_gpu_f32_slab,
    alloc_gpu_slab,
    recycle_gpu_slab,
)
from .dtypes import complex64 as _c64, DType, float32 as _f32, int32 as _i32, int64 as _i64


def _build_slang_pw_binary(dt_a: int = 0, dt_b: int = 0, dt_out: int = 0, *, large_meta: bool = False) -> str:
    meta_hdr = "" if large_meta else _slang_push_meta_decl(8)
    meta_bind = "[[vk::binding(2, 0)]] StructuredBuffer<int> meta_buf;\n" if large_meta else ""
    out_bind_idx = 3 if large_meta else 2
    m_get = "meta_buf[idx_m]" if large_meta else "meta_i(uint(idx_m))"
    out_t = "float" if dt_out == 0 else "uint"
    in_a_t = "float" if (dt_a == 0 and dt_b == 0 and dt_out == 0 and not large_meta) else "uint"
    in_b_t = in_a_t

    if in_a_t == "float":
        load_ab = "float a = A[off_a]; float b = B[off_b];"
    else:
        load_ab = f"float a = tio_load(A, off_a, {dt_a}); float b = tio_load(B, off_b, {dt_b});"

    op_switch = r"""
float eval_pw_binary(float a, float b, int op)
{
    switch (op) {
    case 0: return a + b;
    case 1: return a - b;
    case 2: return a * b;
    case 3: return a / b;
    case 4: return pow(a, b);
    case 5: return isnan(a) ? a : (isnan(b) ? b : min(a, b));
    case 6: return isnan(a) ? a : (isnan(b) ? b : max(a, b));
    case 7: return (a == b) ? 1.0f : 0.0f;
    case 8: return (a < b) ? 1.0f : 0.0f;
    case 9: return (a <= b) ? 1.0f : 0.0f;
    case 10: return (a > b) ? 1.0f : 0.0f;
    case 11: return (a >= b) ? 1.0f : 0.0f;
    default: return a + b;
    }
}
"""

    idx_helper = f"""
int pw_m(int idx_m) {{ return {m_get}; }}
void compute_ab_offsets(uint elem_idx, int ndim, int same, out uint off_a, out uint off_b)
{{
    if (same != 0) {{
        off_a = elem_idx;
        off_b = elem_idx;
        return;
    }}
    off_a = 0u;
    off_b = 0u;
    uint rem = elem_idx;
    for (int d = ndim - 1; d >= 0; --d) {{
        uint sz = uint(max(pw_m(5 + d), 1));
        uint c = rem % sz;
        rem = rem / sz;
        off_a += c * uint(pw_m(5 + ndim + d));
        off_b += c * uint(pw_m(5 + 2 * ndim + d));
    }}
}}
"""

    if dt_out == 0:
        main_body = f"""
    uint idx = tid.x + tid.y * uint(max(pw_m(4), 1)) * 256u;
    uint numel = uint(pw_m(0));
    if (idx >= numel) return;
    int op = pw_m(1);
    int ndim = pw_m(2);
    int same = pw_m(3);
    uint off_a, off_b;
    compute_ab_offsets(idx, ndim, same, off_a, off_b);
    {load_ab}
    out_buf[idx] = eval_pw_binary(a, b, op);
"""
    else:
        main_body = f"""
    uint w_idx = tid.x + tid.y * uint(max(pw_m(4), 1)) * 256u;
    uint numel = uint(pw_m(0));
    uint elem0 = w_idx * 2u;
    if (elem0 >= numel) return;
    int op = pw_m(1);
    int ndim = pw_m(2);
    int same = pw_m(3);
    uint off_a, off_b;
    compute_ab_offsets(elem0, ndim, same, off_a, off_b);
    {load_ab}
    float v0 = eval_pw_binary(a, b, op);
    float v1 = 0.0f;
    if (elem0 + 1u < numel) {{
        compute_ab_offsets(elem0 + 1u, ndim, same, off_a, off_b);
        {load_ab}
        v1 = eval_pw_binary(a, b, op);
    }}
    out_buf[w_idx] = tio_pack_pair(v0, v1, {dt_out});
"""

    return (
        meta_hdr
        + (_SLANG_TENSOR_IO if in_a_t != "float" or dt_out != 0 else "")
        + f"""
[[vk::binding(0, 0)]] StructuredBuffer<{in_a_t}> A;
[[vk::binding(1, 0)]] StructuredBuffer<{in_b_t}> B;
{meta_bind}[[vk::binding({out_bind_idx}, 0)]] RWStructuredBuffer<{out_t}> out_buf;
{op_switch}
{idx_helper}
[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{{
{main_body}
}}
"""
    )


_SLANG_POINTWISE_BINARY = _build_slang_pw_binary(0, 0, 0)


def _build_slang_pw_unary(dt_in: int = 0, dt_out: int = 0) -> str:
    in_t = "float" if (dt_in == 0 and dt_out == 0) else "uint"
    out_t = "float" if dt_out == 0 else "uint"
    load_x = "X[idx_e]" if in_t == "float" else f"tio_load(X, idx_e, {dt_in})"
    unary_fn = r"""
float eval_pw_unary(float x, int op, float p0, float p1, int has_min, int has_max)
{
    switch (op) {
    case 0: return -x;
    case 1: return abs(x);
    case 2: return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
    case 3: return exp(x);
    case 4: return log(x);
    case 5: return sqrt(x);
    case 6: return rsqrt(x);
    case 7: return sin(x);
    case 8: return cos(x);
    case 9: return tanh(x);
    case 10: {
        if (x >= 0.0f) { float z = exp(-x); return 1.0f / (1.0f + z); }
        float z = exp(x); return z / (1.0f + z);
    }
    case 11: return max(0.0f, x);
    case 12: {
        if (x >= 0.0f) { float z = exp(-x); return x / (1.0f + z); }
        float z = exp(x); return (x * z) / (1.0f + z);
    }
    case 13: {
        if (p0 != 0.0f) {
            float inner = 0.7978845608f * (x + 0.044715f * x * x * x);
            return 0.5f * x * (1.0f + tanh(inner));
        }
        float u = x * 0.7071067811865475f;
        float au = abs(u);
        float t = 1.0f / (1.0f + 0.3275911f * au);
        float poly = (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t) + 0.254829592f) * t;
        float erf_u = (u >= 0.0f ? 1.0f : -1.0f) * (1.0f - poly * exp(-au * au));
        return 0.5f * x * (1.0f + erf_u);
    }
    case 14: return (x > 0.0f) ? x : (p0 * (exp(x) - 1.0f));
    case 15: {
        float v = (has_min != 0 && x < p0) ? p0 : x;
        return (has_max != 0 && v > p1) ? p1 : v;
    }
    case 16: return x * p0 + p1;
    case 17: return pow(x, p0);
    case 18: return floor(x);
    case 19: return ceil(x);
    default: return x;
    }
}
"""
    if dt_out == 0:
        body = f"""
    uint idx_e = tid.x + tid.y * uint(max(meta_i(6u), 1)) * 256u;
    uint numel = meta_u(0u);
    if (idx_e >= numel) return;
    Y[idx_e] = eval_pw_unary({load_x}, meta_i(1u), meta_f(2u), meta_f(3u), meta_i(4u), meta_i(5u));
"""
    else:
        body = f"""
    uint w_idx = tid.x + tid.y * uint(max(meta_i(6u), 1)) * 256u;
    uint numel = meta_u(0u);
    uint idx_e = w_idx * 2u;
    if (idx_e >= numel) return;
    int op = meta_i(1u);
    float p0 = meta_f(2u);
    float p1 = meta_f(3u);
    int hmin = meta_i(4u);
    int hmax = meta_i(5u);
    float v0 = eval_pw_unary({load_x}, op, p0, p1, hmin, hmax);
    float v1 = 0.0f;
    if (idx_e + 1u < numel) {{
        idx_e += 1u;
        v1 = eval_pw_unary({load_x}, op, p0, p1, hmin, hmax);
    }}
    Y[w_idx] = tio_pack_pair(v0, v1, {dt_out});
"""
    return (
        _slang_push_meta_decl(2)
        + (_SLANG_TENSOR_IO if in_t != "float" or dt_out != 0 else "")
        + f"""
[[vk::binding(0, 0)]] StructuredBuffer<{in_t}> X;
[[vk::binding(1, 0)]] RWStructuredBuffer<{out_t}> Y;
{unary_fn}
[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{{
{body}
}}
"""
    )


_SLANG_POINTWISE_UNARY = _build_slang_pw_unary(0, 0)


def _build_slang_where(*, large_meta: bool = False) -> str:
    meta_hdr = "" if large_meta else _slang_push_meta_decl(8)
    meta_bind = "[[vk::binding(3, 0)]] StructuredBuffer<int> meta_buf;\n" if large_meta else ""
    out_bind = 4 if large_meta else 3
    m_get = "meta_buf[idx_m]" if large_meta else "meta_i(uint(idx_m))"
    return (
        meta_hdr
        + f"""
[[vk::binding(0, 0)]] StructuredBuffer<float> cond_buf;
[[vk::binding(1, 0)]] StructuredBuffer<float> X;
[[vk::binding(2, 0)]] StructuredBuffer<float> Y;
{meta_bind}[[vk::binding({out_bind}, 0)]] RWStructuredBuffer<float> out_buf;

int wh_m(int idx_m) {{ return {m_get}; }}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{{
    uint idx = tid.x + tid.y * uint(max(wh_m(2), 1)) * 256u;
    uint numel = uint(wh_m(0));
    if (idx >= numel) return;
    int ndim = wh_m(1);
    uint oc = 0u, ox = 0u, oy = 0u;
    uint rem = idx;
    for (int d = ndim - 1; d >= 0; --d) {{
        uint sz = uint(max(wh_m(4 + d), 1));
        uint c = rem % sz;
        rem = rem / sz;
        oc += c * uint(wh_m(4 + ndim + d));
        ox += c * uint(wh_m(4 + 2 * ndim + d));
        oy += c * uint(wh_m(4 + 3 * ndim + d));
    }}
    out_buf[idx] = (cond_buf[oc] != 0.0f) ? X[ox] : Y[oy];
}}
"""
    )


_SLANG_WHERE = _build_slang_where(large_meta=False)


@_wrap_reentrant_gpu_op
def gpu_pointwise_binary(a: Any, b: Any, op_code: int, *, out_dtype: DType | None = None):
    from ._tensor import Tensor

    if a._dtype_desc.is_complex or b._dtype_desc.is_complex:
        ac = a.to(dtype=_c64) if not a._dtype_desc.is_complex else a
        bc = b.to(dtype=_c64) if not b._dtype_desc.is_complex else b
        if op_code in (0, 1):
            r = gpu_pointwise_binary(ac.real, bc.real, op_code, out_dtype=_f32)
            im = gpu_pointwise_binary(ac.imag, bc.imag, op_code, out_dtype=_f32)
        elif op_code == 2:
            r = gpu_pointwise_binary(
                gpu_pointwise_binary(ac.real, bc.real, 2, out_dtype=_f32),
                gpu_pointwise_binary(ac.imag, bc.imag, 2, out_dtype=_f32),
                1,
                out_dtype=_f32,
            )
            im = gpu_pointwise_binary(
                gpu_pointwise_binary(ac.real, bc.imag, 2, out_dtype=_f32),
                gpu_pointwise_binary(ac.imag, bc.real, 2, out_dtype=_f32),
                0,
                out_dtype=_f32,
            )
        else:
            denom = gpu_pointwise_binary(
                gpu_pointwise_binary(bc.real, bc.real, 2, out_dtype=_f32),
                gpu_pointwise_binary(bc.imag, bc.imag, 2, out_dtype=_f32),
                0,
                out_dtype=_f32,
            )
            r = gpu_pointwise_binary(
                gpu_pointwise_binary(
                    gpu_pointwise_binary(ac.real, bc.real, 2, out_dtype=_f32),
                    gpu_pointwise_binary(ac.imag, bc.imag, 2, out_dtype=_f32),
                    0,
                    out_dtype=_f32,
                ),
                denom,
                3,
                out_dtype=_f32,
            )
            im = gpu_pointwise_binary(
                gpu_pointwise_binary(
                    gpu_pointwise_binary(ac.imag, bc.real, 2, out_dtype=_f32),
                    gpu_pointwise_binary(ac.real, bc.imag, 2, out_dtype=_f32),
                    1,
                    out_dtype=_f32,
                ),
                denom,
                3,
                out_dtype=_f32,
            )
        return gpu_pack_complex(r, im)

    a_in, dt_a, a_tmp = _tensor_amp_gpu(a)
    b_in, dt_b, b_tmp = _tensor_amp_gpu(b)
    out_shape = tuple(np.broadcast_shapes(a_in.shape, b_in.shape))
    numel = math.prod(out_shape) if out_shape else 1
    target_dt = out_dtype or (a._dtype_desc if a._dtype_desc.is_floating_point else _f32)
    if numel == 0:
        if a_tmp:
            a_in._data._close(flush=False)
        if b_tmp:
            b_in._data._close(flush=False)
        return Tensor.zeros(out_shape, dtype=target_dt, device="gpu")

    out_raw, dt_out = _alloc_amp_output(numel, target_dt)
    threads = numel if dt_out == 0 else ((numel + 1) // 2)
    groups = _workgroups_threads(threads, 256)
    ndim = len(out_shape)
    same = int(a_in.shape == out_shape and b_in.shape == out_shape)
    meta_vals = [numel, int(op_code), ndim, same, groups[0]]
    if not same:
        meta_vals.extend(out_shape)
        meta_vals.extend(_compute_batch_strides(out_shape, a_in.shape, 1))
        meta_vals.extend(_compute_batch_strides(out_shape, b_in.shape, 1))

    large = len(meta_vals) > 32
    all_f32 = dt_a == 0 and dt_b == 0 and dt_out == 0 and not large
    if all_f32:
        av, ca = _as_f32_word_view(a_in._data, max(1, a_in.numel()))
        bv, cb = _as_f32_word_view(b_in._data, max(1, b_in.numel()))
        ov, co = _as_f32_word_view(out_raw, max(1, numel))
    else:
        av, ca = _as_u32_word_view(a_in._data)
        bv, cb = _as_u32_word_view(b_in._data)
        ov, co = (_as_f32_word_view(out_raw, max(1, numel)) if dt_out == 0 else _as_u32_word_view(out_raw))

    kern = _get_cached_kernel(
        ("pw_binary_v2", dt_a, dt_b, dt_out, large),
        f"pw_binary_a{dt_a}b{dt_b}o{dt_out}_l{int(large)}",
        _build_slang_pw_binary(dt_a, dt_b, dt_out, large_meta=large),
        complete_writes=("out_buf",),
    )
    meta_b: compute.Buffer | None = None
    try:
        if large:
            meta_b = _meta_buf(meta_vals)
            _launch_push(kern, (av, bv, meta_b, ov), groups)
        else:
            pc_bytes = _pack_push_meta(meta_vals, 8)
            _launch_push(kern, (av, bv, ov), groups, push_constants=pc_bytes)
    finally:
        if meta_b is not None:
            meta_b._close(flush=False)
        if ca:
            av._close(flush=False)
        if cb:
            bv._close(flush=False)
        if co:
            ov._close(flush=False)
        if a_tmp:
            a_in._data._close(flush=False)
        if b_tmp:
            b_in._data._close(flush=False)
    return _wrap_amp_output(out_raw, out_shape, dt_out, target_dt)


@_wrap_reentrant_gpu_op
def gpu_pointwise_unary(
    x: Any,
    op_code: int,
    p0: float = 0.0,
    p1: float = 0.0,
    *,
    has_min: bool = False,
    has_max: bool = False,
    out_dtype: DType | None = None,
):
    from ._tensor import Tensor

    if x._dtype_desc.is_complex and op_code == 0:
        return gpu_pack_complex(gpu_pointwise_unary(x.real, 0), gpu_pointwise_unary(x.imag, 0))
    x_in, dt_in, x_tmp = _tensor_amp_gpu(x)
    numel = x_in.numel()
    target_dt = out_dtype or (x._dtype_desc if x._dtype_desc.is_floating_point else _f32)
    if numel == 0:
        if x_tmp:
            x_in._data._close(flush=False)
        return Tensor.zeros(x.shape, dtype=target_dt, device="gpu")

    out_raw, dt_out = _alloc_amp_output(numel, target_dt)
    threads = numel if dt_out == 0 else ((numel + 1) // 2)
    groups = _workgroups_threads(threads, 256)
    if dt_in == 0 and dt_out == 0:
        xv, cx = _as_f32_word_view(x_in._data, max(1, numel))
        yv, cy = _as_f32_word_view(out_raw, max(1, numel))
    else:
        xv, cx = _as_u32_word_view(x_in._data)
        yv, cy = (_as_f32_word_view(out_raw, max(1, numel)) if dt_out == 0 else _as_u32_word_view(out_raw))

    pc_bytes = _pack_push_meta(
        (numel, int(op_code), _float_bits_i32(p0), _float_bits_i32(p1), 1 if has_min else 0, 1 if has_max else 0, groups[0], 0),
        2,
    )
    kern = _get_cached_kernel(
        ("pw_unary_v2", dt_in, dt_out),
        f"pw_unary_i{dt_in}o{dt_out}",
        _build_slang_pw_unary(dt_in, dt_out),
        complete_writes=("Y",),
    )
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
def gpu_where(cond: Any, x: Any, y: Any):
    from ._tensor import Tensor

    cf, c_tmp = _tensor_f32_gpu(cond)
    xf, x_tmp = _tensor_f32_gpu(x)
    yf, y_tmp = _tensor_f32_gpu(y)
    out_shape = tuple(np.broadcast_shapes(cf.shape, xf.shape, yf.shape))
    numel = math.prod(out_shape) if out_shape else 1
    target_dt = x._dtype_desc
    if numel == 0:
        if c_tmp:
            cf._data._close(flush=False)
        if x_tmp:
            xf._data._close(flush=False)
        if y_tmp:
            yf._data._close(flush=False)
        return Tensor.zeros(out_shape, dtype=target_dt, device="gpu")
    groups = _workgroups_threads(numel, 256)
    ndim = len(out_shape)
    meta_vals = [
        numel,
        ndim,
        groups[0],
        0,
        *out_shape,
        *_compute_batch_strides(out_shape, cf.shape, 1),
        *_compute_batch_strides(out_shape, xf.shape, 1),
        *_compute_batch_strides(out_shape, yf.shape, 1),
    ]
    large = len(meta_vals) > 32
    out_buf = compute.Buffer._empty(shape=max(1, numel), dtype=np.float32, device="gpu")
    cv, cc = _as_f32_word_view(cf._data, max(1, cf.numel()))
    xv, cx = _as_f32_word_view(xf._data, max(1, xf.numel()))
    yv, cy = _as_f32_word_view(yf._data, max(1, yf.numel()))
    kern = _get_cached_kernel(
        ("where_v2", large),
        f"where_op_l{int(large)}",
        _build_slang_where(large_meta=large),
        complete_writes=("out_buf",),
    )
    meta_b: compute.Buffer | None = None
    try:
        if large:
            meta_b = _meta_buf(meta_vals)
            _launch_push(kern, (cv, xv, yv, meta_b, out_buf), groups)
        else:
            _launch_push(kern, (cv, xv, yv, out_buf), groups, push_constants=_pack_push_meta(meta_vals, 8))
    finally:
        if meta_b is not None:
            meta_b._close(flush=False)
        if cc:
            cv._close(flush=False)
        if cx:
            xv._close(flush=False)
        if cy:
            yv._close(flush=False)
        if c_tmp:
            cf._data._close(flush=False)
        if x_tmp:
            xf._data._close(flush=False)
        if y_tmp:
            yf._data._close(flush=False)
    return _wrap_f32_gpu_output(out_buf, out_shape, target_dt)


@_wrap_reentrant_gpu_op
def gpu_pack_complex(real_t: Any, imag_t: Any):
    from ._tensor import Tensor

    rf, r_tmp = _tensor_f32_gpu(real_t)
    imf, i_tmp = _tensor_f32_gpu(imag_t)
    try:
        stacked = gpu_cat([rf.unsqueeze(-1), imf.unsqueeze(-1)], -1)._contiguous_for_op()
        return Tensor._from_buffer(stacked._data, rf.shape, dtype_desc=_c64)
    finally:
        if r_tmp:
            rf._data._close(flush=False)
        if i_tmp:
            imf._data._close(flush=False)


def _build_slang_reduce_axis(dt_in: int = 0, dt_out: int = 0, *, use_wave: bool = False) -> str:
    """Build axis reduction kernel: wave-accelerated for sum/mean when use_wave=True, index-exact tree for max/min."""
    in_t = "float" if dt_in == 0 else "uint"
    out_t = "float" if dt_out == 0 else "uint"
    load_x = "X[pos]" if dt_in == 0 else f"tio_load(X, pos, {dt_in})"
    store_out = (
        "out_val[fiber] = res;"
        if dt_out == 0
        else f"tio_store_unaligned16(out_val, fiber, res, {dt_out});"
    )
    wave_fast = (
        r"""
    if (op == 0 || op == 1) {
        float tot = wg_reduce_sum_a(local_v, lane);
        if (lane == 0u) {
            float res = (op == 1) ? (tot / float(max(width, 1u))) : tot;
            STORE_OUT_STMT
            out_idx[fiber] = 0;
        }
        return;
    }
""".replace("STORE_OUT_STMT", store_out)
        if use_wave
        else ""
    )

    return (
        _slang_push_meta_decl(2)
        + (_SLANG_TENSOR_IO if dt_in != 0 or dt_out != 0 else "")
        + (_slang_wave_reduce_prelude(True) if use_wave else "")
        + f"""
[[vk::binding(0, 0)]] StructuredBuffer<{in_t}> X;
[[vk::binding(1, 0)]] RWStructuredBuffer<{out_t}> out_val;
[[vk::binding(2, 0)]] RWStructuredBuffer<int> out_idx;

groupshared float sVal[256];
groupshared int sIdx[256];

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{{
    uint lane = gtid.x;
    uint outer_inner = meta_u(0u);
    uint width = meta_u(1u);
    uint inner = meta_u(2u);
    int op = meta_i(3u); // 0=sum, 1=mean, 2=amax/argmax, 3=amin/argmin
    uint groups_x = meta_u(4u);

    uint fiber = gid.y * groups_x + gid.x;
    if (fiber >= outer_inner) return;
    uint outer_i = fiber / inner;
    uint inner_i = fiber % inner;
    uint base = outer_i * width * inner + inner_i;

    float local_v = (op == 0 || op == 1) ? 0.0f : ((op == 2) ? asfloat(0xFF800000u) : asfloat(0x7F800000u));
    int local_k = 0;
    bool has_item = false;

    for (uint k = lane; k < width; k += 256u) {{
        uint pos = base + k * inner;
        float v = {load_x};
        if (op == 0 || op == 1) {{
            local_v += v;
        }} else if (op == 2) {{
            if (!has_item || v > local_v || (isnan(v) && !isnan(local_v)) || (v == local_v && int(k) < local_k)) {{
                local_v = v;
                local_k = int(k);
                has_item = true;
            }}
        }} else {{
            if (!has_item || v < local_v || (isnan(v) && !isnan(local_v)) || (v == local_v && int(k) < local_k)) {{
                local_v = v;
                local_k = int(k);
                has_item = true;
            }}
        }}
    }}
{wave_fast}
    sVal[lane] = local_v;
    sIdx[lane] = has_item ? local_k : 2147483647;
    GroupMemoryBarrierWithGroupSync();

    for (uint s = 128u; s > 0u; s >>= 1u) {{
        if (lane < s) {{
            float vr = sVal[lane + s];
            int kr = sIdx[lane + s];
            if (op == 0 || op == 1) {{
                sVal[lane] += vr;
            }} else if (op == 2) {{
                if (kr != 2147483647 && (sIdx[lane] == 2147483647 || vr > sVal[lane] || (vr == sVal[lane] && kr < sIdx[lane]))) {{
                    sVal[lane] = vr;
                    sIdx[lane] = kr;
                }}
            }} else {{
                if (kr != 2147483647 && (sIdx[lane] == 2147483647 || vr < sVal[lane] || (vr == sVal[lane] && kr < sIdx[lane]))) {{
                    sVal[lane] = vr;
                    sIdx[lane] = kr;
                }}
            }}
        }}
        GroupMemoryBarrierWithGroupSync();
    }}

    if (lane == 0u) {{
        float res = sVal[0];
        if (op == 1) res /= float(max(width, 1u));
        {store_out}
        out_idx[fiber] = (sIdx[0] == 2147483647) ? 0 : sIdx[0];
    }}
}}
"""
    )


_SLANG_REDUCE_AXIS = _build_slang_reduce_axis(0, 0, use_wave=False)


@_wrap_reentrant_gpu_op
def gpu_reduce_axis(x: Any, dim: int | tuple[int, ...] | None, op_code: int, *, keepdim: bool = False, return_indices: bool = False):
    """Reduce ``x`` on GPU along ``dim`` (`0=sum, 1=mean, 2=max, 3=min`)."""
    from ._tensor import Tensor

    x_in, dt_in, x_tmp = _tensor_amp_gpu(x)
    try:
        if dim is None:
            flat = x_in.reshape((max(1, x_in.numel()),))
            res = gpu_reduce_axis(flat, 0, op_code, keepdim=False, return_indices=return_indices)
            target_shape = (1,) * x.ndim if keepdim else ()
            if not return_indices and res._dtype_desc != x._dtype_desc and x._dtype_desc.is_floating_point:
                res = res.to(dtype=x._dtype_desc)
            return res.reshape(target_shape)
        if isinstance(dim, (tuple, list)):
            axes = sorted((d % max(1, x.ndim) for d in dim), reverse=True)
            if not axes:
                return x
            target_dt = x._dtype_desc if x._dtype_desc.is_floating_point else _f32
            if op_code == 1:
                denom = float(math.prod(x.shape[a] for a in axes))
                cur = x_in if dt_in == 0 else x_in.to(dtype=_f32)
                for a in axes:
                    cur = gpu_reduce_axis(cur, a, 0, keepdim=keepdim)
                return gpu_pointwise_unary(cur, 16, 1.0 / max(denom, 1.0), 0.0, out_dtype=target_dt)
            cur = x_in if dt_in == 0 else x_in.to(dtype=_f32)
            for a in axes:
                cur = gpu_reduce_axis(cur, a, op_code, keepdim=keepdim)
            return cur.to(dtype=target_dt) if (not return_indices and cur._dtype_desc != target_dt) else cur

        rank = x.ndim
        if rank == 0:
            if return_indices:
                return Tensor(np.array(0, dtype=np.int64), dtype=_i64, device="gpu")
            return x
        axis = dim % rank
        width = x_in.shape[axis]
        outer = math.prod(x_in.shape[:axis]) if axis > 0 else 1
        inner = math.prod(x_in.shape[axis + 1 :]) if axis + 1 < rank else 1
        fibers = max(1, outer * inner)
        out_shape = x_in.shape[:axis] + ((1,) if keepdim else ()) + x_in.shape[axis + 1 :]

        groups = _workgroups(fibers)
        gx = groups[0]
        target_dt = x._dtype_desc if x._dtype_desc.is_floating_point else _f32
        if return_indices:
            val_slab = alloc_gpu_f32_slab(fibers)
            val_buf, dt_out = val_slab, 0
            idx_buf = compute.Buffer._empty(shape=fibers, dtype=np.int32, device="gpu")
            idx_slab = None
        else:
            val_slab = None
            val_buf, dt_out = _alloc_amp_output(fibers, target_dt)
            if dt_out != 0:
                val_buf.zero()
            idx_slab = alloc_gpu_slab(fibers, np.int32)
            idx_buf = idx_slab

        xv, cx = (_as_f32_word_view(x_in._data, max(1, x_in.numel())) if dt_in == 0 else _as_u32_word_view(x_in._data))
        vv, cv = (_as_f32_word_view(val_buf, fibers) if dt_out == 0 else _as_u32_word_view(val_buf))
        iv, ci = (
            (idx_buf, False)
            if (idx_buf._dtype.scalar == np.dtype(np.int32) and idx_buf.element_count == fibers and len(idx_buf.shape) == 1)
            else (idx_buf.view(offset=0, count=fibers, shape=(fibers,)), True)
        )
        use_wave = _can_use_wave_arith() and op_code in (0, 1) and not return_indices
        writes = ("out_val", "out_idx") if dt_out == 0 else ("out_idx",)
        kern = _get_cached_kernel(
            ("reduce_axis_v2", dt_in, dt_out, use_wave),
            f"reduce_axis_i{dt_in}o{dt_out}_w{int(use_wave)}",
            _build_slang_reduce_axis(dt_in, dt_out, use_wave=use_wave),
            complete_writes=writes,
        )
        pc_bytes = _pack_push_meta((fibers, width, inner, int(op_code), gx, 0, 0, 0), 2)
        try:
            _launch_push(kern, (xv, vv, iv), groups, push_constants=pc_bytes)
        finally:
            if cx:
                xv._close(flush=False)
            if cv:
                vv._close(flush=False)
            if ci:
                iv._close(flush=False)
            recycle_gpu_slab(val_slab)
            recycle_gpu_slab(idx_slab)

        if return_indices:
            idx_i32 = Tensor._from_buffer(idx_buf, out_shape, dtype_desc=_i32)
            idx_buf._close(flush=False)
            return idx_i32.to(dtype=_i64)

        return _wrap_amp_output(val_buf, out_shape, dt_out, target_dt)
    finally:
        if x_tmp:
            x_in._data._close(flush=False)


def _build_slang_unary_vjp(dt_x: int = 0, dt_dy: int = 0, dt_dx: int = 0) -> str:
    dx_t = "float" if dt_dx == 0 else "uint"
    vjp_fn = r"""
float eval_unary_vjp(float x, float g, int op)
{
    if (op == 11) return (x > 0.0f) ? g : 0.0f;
    if (op == 12) {
        float sig = (x >= 0.0f) ? (1.0f / (1.0f + exp(-x))) : (exp(x) / (1.0f + exp(x)));
        return g * sig * (1.0f + x * (1.0f - sig));
    }
    if (op == 13) {
        float u = x * 0.7071067811865475f;
        float au = abs(u);
        float t = 1.0f / (1.0f + 0.3275911f * au);
        float poly = (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t) + 0.254829592f) * t;
        float erf_u = (u >= 0.0f ? 1.0f : -1.0f) * (1.0f - poly * exp(-au * au));
        float pdf = 0.3989422804f * exp(-0.5f * x * x);
        return g * (0.5f * (1.0f + erf_u) + x * pdf);
    }
    if (op == 20) {
        float inner = 0.7978845608f * (x + 0.044715f * x * x * x);
        float th = tanh(clamp(inner, -15.0f, 15.0f));
        float sech2 = 1.0f - th * th;
        float d_inner = 0.7978845608f * (1.0f + 0.134145f * x * x);
        return g * (0.5f * (1.0f + th) + 0.5f * x * sech2 * d_inner);
    }
    return g;
}
"""
    if dt_dx == 0:
        body = f"""
    uint idx = tid.x + tid.y * meta_u(2u) * 256u;
    uint numel = meta_u(0u);
    if (idx >= numel) return;
    dX[idx] = eval_unary_vjp(tio_load(X, idx, {dt_x}), tio_load(dY, idx, {dt_dy}), meta_i(1u));
"""
    else:
        body = f"""
    uint w_idx = tid.x + tid.y * meta_u(2u) * 256u;
    uint numel = meta_u(0u);
    uint idx0 = w_idx * 2u;
    if (idx0 >= numel) return;
    int op = meta_i(1u);
    float v0 = eval_unary_vjp(tio_load(X, idx0, {dt_x}), tio_load(dY, idx0, {dt_dy}), op);
    float v1 = (idx0 + 1u < numel) ? eval_unary_vjp(tio_load(X, idx0 + 1u, {dt_x}), tio_load(dY, idx0 + 1u, {dt_dy}), op) : 0.0f;
    dX[w_idx] = tio_pack_pair(v0, v1, {dt_dx});
"""
    return (
        _slang_push_meta_decl(1)
        + _SLANG_TENSOR_IO
        + f"""
[[vk::binding(0, 0)]] StructuredBuffer<uint> X;
[[vk::binding(1, 0)]] StructuredBuffer<uint> dY;
[[vk::binding(2, 0)]] RWStructuredBuffer<{dx_t}> dX;
{vjp_fn}
[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{{
{body}
}}
"""
    )


_SLANG_UNARY_VJP = _build_slang_unary_vjp(0, 0, 0)


@_wrap_reentrant_gpu_op
def gpu_unary_vjp(x: Any, grad_out: Any, op_code: int):
    from ._tensor import Tensor

    x_in, dt_x, x_tmp = _tensor_amp_gpu(x)
    g_in, dt_dy, g_tmp = _tensor_amp_gpu(grad_out)
    numel = x_in.numel()
    target_dt = x._dtype_desc if x._dtype_desc.is_floating_point else _f32
    if numel == 0:
        if x_tmp:
            x_in._data._close(flush=False)
        if g_tmp:
            g_in._data._close(flush=False)
        return Tensor.zeros(x.shape, dtype=target_dt, device="gpu")

    dx_raw, dt_dx = _alloc_amp_output(numel, target_dt)
    threads = numel if dt_dx == 0 else ((numel + 1) // 2)
    groups = _workgroups_threads(threads, 256)
    xv, cx = _as_u32_word_view(x_in._data)
    gv, cg = _as_u32_word_view(g_in._data)
    dxv, cdx = (_as_f32_word_view(dx_raw, numel) if dt_dx == 0 else _as_u32_word_view(dx_raw))

    pc_bytes = _pack_push_meta((numel, int(op_code), groups[0], 0), 1)
    kern = _get_cached_kernel(
        ("unary_vjp_v2", dt_x, dt_dy, dt_dx),
        f"unary_vjp_x{dt_x}dy{dt_dy}dx{dt_dx}",
        _build_slang_unary_vjp(dt_x, dt_dy, dt_dx),
        complete_writes=("dX",),
    )
    try:
        _launch_push(kern, (xv, gv, dxv), groups, push_constants=pc_bytes)
    finally:
        if cx:
            xv._close(flush=False)
        if cg:
            gv._close(flush=False)
        if cdx:
            dxv._close(flush=False)
        if x_tmp:
            x_in._data._close(flush=False)
        if g_tmp:
            g_in._data._close(flush=False)
    return _wrap_amp_output(dx_raw, x.shape, dt_dx, target_dt)
