"""GPU indexed copies, scans, sorting, and strided updates."""

from __future__ import annotations

from typing import Any, Sequence
import math

import numpy as np

from infernux import compute

from ._gpu_runtime import (
    _alloc_amp_output,
    _AMP_DT_CODE,
    _atomic_f32_target_view,
    _cas_atomic_add_f32_slang,
    _get_atomic_f32_kernel,
    _get_cached_kernel,
    _has_hw_f32_atomic_add,
    _meta_buf,
    _SLANG_TENSOR_IO,
    _tensor_amp_gpu,
    _tensor_f32_gpu,
    _workgroups,
    _workgroups_threads,
    _wrap_amp_output,
    _wrap_f32_gpu_output,
    _wrap_reentrant_gpu_op,
)
from ._gpu_slang import builtin_slang
from ._gpu_tensor_kernels import (
    _alloc_target_gpu_buffer,
    _as_f32_word_view,
    _as_u32_word_view,
    _launch_push,
    _pack_push_meta,
    _slang_push_meta_decl,
    alloc_gpu_f32_slab,
    alloc_gpu_slab,
    recycle_gpu_slab,
)
from .dtypes import DType, float32 as _f32, int32 as _i32, int64 as _i64, resolve_dtype


def _build_slang_axis_copy(dt_src: int = 0, dt_dst: int = 0, *, raw_word_copy: bool = False) -> str:
    if raw_word_copy:
        return (
            _slang_push_meta_decl(2)
            + r"""
[[vk::binding(0, 0)]] StructuredBuffer<uint> src_buf;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> dst_buf;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * meta_u(6u) * 256u;
    uint total = meta_u(0u);
    if (idx >= total) return;
    uint src_ax = meta_u(1u);
    uint dst_ax = meta_u(2u);
    uint inner = meta_u(3u);
    uint col_off = meta_u(4u);
    int dir = meta_i(5u); // 0=cat (write dst at col_off), 1=split (read src at col_off)

    uint span = ((dir == 0) ? src_ax : dst_ax) * inner;
    uint outer_i = idx / span;
    uint rem = idx % span;
    uint s_pos = (dir == 0) ? (outer_i * src_ax * inner + rem) : (outer_i * src_ax * inner + col_off * inner + rem);
    uint d_pos = (dir == 0) ? (outer_i * dst_ax * inner + col_off * inner + rem) : (outer_i * dst_ax * inner + rem);
    dst_buf[d_pos] = src_buf[s_pos];
}
"""
        )

    src_t = "float" if dt_src == 0 else "uint"
    dst_t = "float" if dt_dst == 0 else "uint"
    load_v = "src_buf[s_pos]" if dt_src == 0 else f"tio_load(src_buf, s_pos, {dt_src})"
    store_v = "dst_buf[d_pos] = val;" if dt_dst == 0 else f"tio_store_unaligned16(dst_buf, d_pos, val, {dt_dst});"
    return (
        _slang_push_meta_decl(2)
        + (_SLANG_TENSOR_IO if dt_src != 0 or dt_dst != 0 else "")
        + f"""
[[vk::binding(0, 0)]] StructuredBuffer<{src_t}> src_buf;
[[vk::binding(1, 0)]] RWStructuredBuffer<{dst_t}> dst_buf;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{{
    uint idx = tid.x + tid.y * meta_u(6u) * 256u;
    uint total = meta_u(0u);
    if (idx >= total) return;
    uint src_ax = meta_u(1u);
    uint dst_ax = meta_u(2u);
    uint inner = meta_u(3u);
    uint col_off = meta_u(4u);
    int dir = meta_i(5u);

    uint span = ((dir == 0) ? src_ax : dst_ax) * inner;
    uint outer_i = idx / span;
    uint rem = idx % span;
    uint s_pos = (dir == 0) ? (outer_i * src_ax * inner + rem) : (outer_i * src_ax * inner + col_off * inner + rem);
    uint d_pos = (dir == 0) ? (outer_i * dst_ax * inner + col_off * inner + rem) : (outer_i * dst_ax * inner + rem);
    float val = {load_v};
    {store_v}
}}
"""
    )


_SLANG_AXIS_COPY = _build_slang_axis_copy(0, 0, raw_word_copy=False)


@_wrap_reentrant_gpu_op
def gpu_cat(values: Sequence[Any], axis: int):
    from ._tensor import Tensor

    items = tuple(values)
    if not items:
        raise ValueError("gpu_cat requires a non-empty sequence")
    ref = items[0]
    rank = ref.ndim
    ax = axis % rank if rank > 0 else 0
    target_dt: DType = ref._dtype_desc
    for v in items[1:]:
        if v._dtype_desc != target_dt and v._dtype_desc.is_floating_point and target_dt.is_floating_point:
            if v._dtype_desc.bit_width > target_dt.bit_width:
                target_dt = v._dtype_desc
        elif v._dtype_desc != target_dt:
            target_dt = _f32 if (target_dt.is_floating_point or v._dtype_desc.is_floating_point) else target_dt

    total_ax = sum(int(v.shape[ax]) for v in items)
    out_shape = ref.shape[:ax] + (total_ax,) + ref.shape[ax + 1 :]
    total_numel = math.prod(out_shape) if out_shape else 1
    if total_numel == 0:
        return Tensor.zeros(out_shape, dtype=target_dt, device="gpu")
    if len(items) == 1 and items[0]._dtype_desc == target_dt:
        return items[0].detach().clone()

    outer = math.prod(ref.shape[:ax]) if ax > 0 else 1
    inner = math.prod(ref.shape[ax + 1 :]) if ax + 1 < rank else 1

    # Lossless 32-bit / 64-bit word copy for int32, uint32, int64, uint64, complex64 when dtypes match
    if all(v._dtype_desc == target_dt for v in items) and target_dt.name in ("int32", "uint32", "int64", "uint64", "complex64"):
        words_per_elem = 2 if target_dt.bit_width == 64 else 1
        out_raw, _ = _alloc_target_gpu_buffer(total_numel, target_dt)
        out_raw.zero()
        dv, cd = _as_u32_word_view(out_raw)
        kern = _get_cached_kernel(("axis_copy_u32",), "axis_copy_u32", _build_slang_axis_copy(raw_word_copy=True))
        col_off = 0
        try:
            for v in items:
                vc = v._contiguous_for_op()
                s_ax = int(vc.shape[ax])
                if s_ax == 0:
                    continue
                n_words = outer * s_ax * inner * words_per_elem
                groups = _workgroups_threads(n_words, 256)
                sv, cs = _as_u32_word_view(vc._data)
                pc = _pack_push_meta((n_words, s_ax, total_ax, inner * words_per_elem, col_off, 0, groups[0], 0), 2)
                try:
                    _launch_push(kern, (sv, dv), groups, push_constants=pc)
                finally:
                    if cs:
                        sv._close(flush=False)
                col_off += s_ax
        finally:
            if cd:
                dv._close(flush=False)
        out_t = Tensor._from_buffer(out_raw, out_shape, dtype_desc=target_dt)
        out_raw._close(flush=False)
        return out_t

    # Native AMP path (float32 / float16 / bfloat16) without FP32 cast roundtrips
    if target_dt.name in _AMP_DT_CODE and all(v._dtype_desc.name in _AMP_DT_CODE or v._dtype_desc.is_floating_point for v in items):
        out_raw, dt_dst = _alloc_amp_output(total_numel, target_dt)
        all_same_16 = (
            dt_dst != 0
            and all(v._dtype_desc == target_dt for v in items)
            and ((total_ax * inner) & 1) == 0
            and all(((int(v.shape[ax]) * inner) & 1) == 0 for v in items)
        )
        # Each input dispatch writes a strided subset of the destination.
        # Initialize the shared buffer before the partial writes.
        out_raw.zero()
        if all_same_16:
            dv, cd = _as_u32_word_view(out_raw)
            kern = _get_cached_kernel(("axis_copy_u32",), "axis_copy_u32", _build_slang_axis_copy(raw_word_copy=True))
            word_off = 0
            dst_ax_words = (total_ax * inner) // 2
            try:
                for v in items:
                    vc = v._contiguous_for_op()
                    s_ax = int(vc.shape[ax])
                    if s_ax == 0:
                        continue
                    src_ax_words = (s_ax * inner) // 2
                    n_words = outer * src_ax_words
                    groups = _workgroups_threads(n_words, 256)
                    sv, cs = _as_u32_word_view(vc._data)
                    pc = _pack_push_meta((n_words, src_ax_words, dst_ax_words, 1, word_off, 0, groups[0], 0), 2)
                    try:
                        _launch_push(kern, (sv, dv), groups, push_constants=pc)
                    finally:
                        if cs:
                            sv._close(flush=False)
                    word_off += src_ax_words
            finally:
                if cd:
                    dv._close(flush=False)
            return _wrap_amp_output(out_raw, out_shape, dt_dst, target_dt)

        dv, cd = (_as_f32_word_view(out_raw, max(1, total_numel)) if dt_dst == 0 else _as_u32_word_view(out_raw))
        col_off = 0
        try:
            for v in items:
                v_in, dt_src, v_tmp = _tensor_amp_gpu(v)
                s_ax = int(v_in.shape[ax])
                if s_ax == 0:
                    if v_tmp:
                        v_in._data._close(flush=False)
                    continue
                n_elems = outer * s_ax * inner
                groups = _workgroups_threads(n_elems, 256)
                sv, cs = (_as_f32_word_view(v_in._data, max(1, n_elems)) if dt_src == 0 else _as_u32_word_view(v_in._data))
                kern = _get_cached_kernel(
                    ("axis_copy_amp", dt_src, dt_dst),
                    f"axis_copy_s{dt_src}d{dt_dst}",
                    _build_slang_axis_copy(dt_src, dt_dst, raw_word_copy=False),
                )
                pc = _pack_push_meta((n_elems, s_ax, total_ax, inner, col_off, 0, groups[0], 0), 2)
                try:
                    _launch_push(kern, (sv, dv), groups, push_constants=pc)
                finally:
                    if cs:
                        sv._close(flush=False)
                    if v_tmp:
                        v_in._data._close(flush=False)
                col_off += s_ax
        finally:
            if cd:
                dv._close(flush=False)
        return _wrap_amp_output(out_raw, out_shape, dt_dst, target_dt)

    # General fallback via float32 decode/encode for bool / int8 / uint8 / quantized carriers
    f32_items = [v.to(dtype=_f32) for v in items]
    try:
        cat_f32 = gpu_cat(f32_items, ax)
        return cat_f32.to(dtype=target_dt) if target_dt.name != "float32" else cat_f32
    finally:
        for t_tmp, orig in zip(f32_items, items):
            if t_tmp is not orig:
                t_tmp._data._close(flush=False)


@_wrap_reentrant_gpu_op
def gpu_split_sections(x: Any, sizes: Sequence[int], axis: int) -> tuple[Any, ...]:
    from ._tensor import Tensor

    rank = x.ndim
    ax = axis % rank if rank > 0 else 0
    sec_sizes = [int(s) for s in sizes]
    target_dt: DType = x._dtype_desc
    outer = math.prod(x.shape[:ax]) if ax > 0 else 1
    inner = math.prod(x.shape[ax + 1 :]) if ax + 1 < rank else 1
    src_ax = int(x.shape[ax])
    xc = x._contiguous_for_op()

    if target_dt.name in ("int32", "uint32", "int64", "uint64", "complex64"):
        words_per_elem = 2 if target_dt.bit_width == 64 else 1
        sv, cs = _as_u32_word_view(xc._data)
        kern = _get_cached_kernel(
            ("axis_copy_split_u32",), "axis_copy_split_u32",
            _build_slang_axis_copy(raw_word_copy=True), complete_writes=("dst_buf",),
        )
        results: list[Any] = []
        col_off = 0
        try:
            for sz in sec_sizes:
                part_shape = x.shape[:ax] + (sz,) + x.shape[ax + 1 :]
                part_numel = math.prod(part_shape) if part_shape else 1
                if part_numel == 0:
                    results.append(Tensor.zeros(part_shape, dtype=target_dt, device="gpu"))
                    continue
                out_raw, _ = _alloc_target_gpu_buffer(part_numel, target_dt)
                dv, cd = _as_u32_word_view(out_raw)
                n_words = part_numel * words_per_elem
                groups = _workgroups_threads(n_words, 256)
                pc = _pack_push_meta((n_words, src_ax, sz, inner * words_per_elem, col_off, 1, groups[0], 0), 2)
                try:
                    _launch_push(kern, (sv, dv), groups, push_constants=pc)
                finally:
                    if cd:
                        dv._close(flush=False)
                part_t = Tensor._from_buffer(out_raw, part_shape, dtype_desc=target_dt)
                out_raw._close(flush=False)
                results.append(part_t)
                col_off += sz
        finally:
            if cs:
                sv._close(flush=False)
        return tuple(results)

    if target_dt.name in _AMP_DT_CODE:
        dt_code = _AMP_DT_CODE[target_dt.name]
        sv, cs = (_as_f32_word_view(xc._data, max(1, xc.numel())) if dt_code == 0 else _as_u32_word_view(xc._data))
        results_amp: list[Any] = []
        col_off = 0
        try:
            for sz in sec_sizes:
                part_shape = x.shape[:ax] + (sz,) + x.shape[ax + 1 :]
                part_numel = math.prod(part_shape) if part_shape else 1
                if part_numel == 0:
                    results_amp.append(Tensor.zeros(part_shape, dtype=target_dt, device="gpu"))
                    continue
                out_raw, dt_dst = _alloc_amp_output(part_numel, target_dt)
                if dt_dst != 0 and (((src_ax * inner) & 1) == 0 and ((sz * inner) & 1) == 0 and ((col_off * inner) & 1) == 0):
                    dv, cd = _as_u32_word_view(out_raw)
                    n_words = outer * ((sz * inner) // 2)
                    groups = _workgroups_threads(n_words, 256)
                    kern_w = _get_cached_kernel(
                        ("axis_copy_split_u32",), "axis_copy_split_u32",
                        _build_slang_axis_copy(raw_word_copy=True), complete_writes=("dst_buf",),
                    )
                    pc = _pack_push_meta((n_words, (src_ax * inner) // 2, (sz * inner) // 2, 1, (col_off * inner) // 2, 1, groups[0], 0), 2)
                    try:
                        _launch_push(kern_w, (sv, dv), groups, push_constants=pc)
                    finally:
                        if cd:
                            dv._close(flush=False)
                else:
                    if dt_dst != 0:
                        out_raw.zero()
                    dv, cd = (_as_f32_word_view(out_raw, max(1, part_numel)) if dt_dst == 0 else _as_u32_word_view(out_raw))
                    groups = _workgroups_threads(part_numel, 256)
                    writes = ("dst_buf",) if dt_dst == 0 else ()
                    kern_e = _get_cached_kernel(
                        ("axis_copy_split", dt_code, dt_dst),
                        f"axis_copy_sp_s{dt_code}d{dt_dst}",
                        _build_slang_axis_copy(dt_code, dt_dst, raw_word_copy=False),
                        complete_writes=writes,
                    )
                    pc = _pack_push_meta((part_numel, src_ax, sz, inner, col_off, 1, groups[0], 0), 2)
                    try:
                        _launch_push(kern_e, (sv, dv), groups, push_constants=pc)
                    finally:
                        if cd:
                            dv._close(flush=False)
                results_amp.append(_wrap_amp_output(out_raw, part_shape, dt_dst, target_dt))
                col_off += sz
        finally:
            if cs:
                sv._close(flush=False)
        return tuple(results_amp)

    xf = xc.to(dtype=_f32)
    try:
        splits_f32 = gpu_split_sections(xf, sec_sizes, ax)
        return tuple(sp.to(dtype=target_dt) for sp in splits_f32)
    finally:
        if xf is not xc:
            xf._data._close(flush=False)


_SLANG_VALIDATE_INDICES = (
    _slang_push_meta_decl(2)
    + builtin_slang("validate_indices")
)


@_wrap_reentrant_gpu_op
def gpu_normalize_indices(index: Any, axis_size: int, *, allow_negative: bool = True):
    """Validate and normalize integer indices on GPU into a contiguous ``int32`` Tensor."""
    from ._tensor import Tensor

    numel = int(index.numel())
    if numel == 0:
        return Tensor.zeros(index.shape, dtype=_i32, device="gpu")
    if axis_size <= 0:
        raise IndexError(f"index is out of bounds for axis of size {axis_size}")

    is_signed = 1 if index._dtype_desc.is_signed else 0
    idx_c = index._contiguous_for_op()
    tmp_cast = None
    if idx_c._dtype_desc.name in ("int64", "uint64"):
        src_t = idx_c
        width_words = 2
    elif idx_c._dtype_desc.name in ("int32", "uint32"):
        src_t = idx_c
        width_words = 1
    else:
        tmp_cast = idx_c.to(dtype=_i32 if is_signed else resolve_dtype(np.uint32))
        src_t = tmp_cast
        width_words = 1

    out_buf = compute.Buffer._empty(shape=max(1, numel), dtype=np.int32, device="gpu")
    flag_slab = alloc_gpu_slab(1, np.int32)
    flag_slab.zero()
    sv, cs = _as_u32_word_view(src_t._data)
    fv, cf = (
        (flag_slab, False)
        if (flag_slab._dtype.scalar == np.dtype(np.int32) and flag_slab.element_count == 1 and len(flag_slab.shape) == 1)
        else (flag_slab.view(offset=0, count=1, shape=(1,)), True)
    )
    groups = _workgroups_threads(numel, 256)
    pc_bytes = _pack_push_meta((numel, int(axis_size), is_signed, 1 if allow_negative else 0, groups[0], width_words, 0, 0), 2)
    kern = _get_cached_kernel(
        ("validate_indices_pc",),
        "validate_indices_pc",
        _SLANG_VALIDATE_INDICES,
        complete_writes=("norm_idx",),
    )
    bad = 0
    try:
        _launch_push(kern, (sv, out_buf, fv), groups, push_constants=pc_bytes)
        bad = int(fv.get_data().numpy(copy=False).reshape(-1)[0])
    finally:
        if cs:
            sv._close(flush=False)
        if cf:
            fv._close(flush=False)
        recycle_gpu_slab(flag_slab)
        if tmp_cast is not None:
            tmp_cast._data._close(flush=False)

    if bad != 0:
        out_buf._close(flush=False)
        raise IndexError(f"index is out of bounds for axis of size {axis_size}")
    out_t = Tensor._from_buffer(out_buf, index.shape, dtype_desc=_i32)
    out_buf._close(flush=False)
    return out_t


def _build_slang_gather(dt_io: int = 0, *, raw_words: int = 0, large_meta: bool = False) -> str:
    """Build N-D axis gather kernel (`raw_words in (1, 2)` for lossless 32/64-bit types, else `dt_io in (0, 1, 2)`)."""
    meta_decl = "" if large_meta else _slang_push_meta_decl(8)
    meta_acc = "uint(meta[k])" if large_meta else "meta_u(k)"
    if raw_words in (1, 2):
        buf_in = "StructuredBuffer<uint> X;"
        buf_out = "RWStructuredBuffer<uint> out_buf;"
        copy_stmt = (
            "out_buf[idx] = X[in_off];"
            if raw_words == 1
            else "out_buf[idx * 2u] = X[in_off * 2u]; out_buf[idx * 2u + 1u] = X[in_off * 2u + 1u];"
        )
        tio_block = ""
    else:
        in_t = "float" if dt_io == 0 else "uint"
        out_t = "float" if dt_io == 0 else "uint"
        buf_in = f"StructuredBuffer<{in_t}> X;"
        buf_out = f"RWStructuredBuffer<{out_t}> out_buf;"
        copy_stmt = (
            "out_buf[idx] = X[in_off];"
            if dt_io == 0
            else f"tio_store_unaligned16(out_buf, idx, tio_load(X, in_off, {dt_io}), {dt_io});"
        )
        tio_block = _SLANG_TENSOR_IO if dt_io != 0 else ""

    meta_bind = "[[vk::binding(2, 0)]] StructuredBuffer<int> meta;\n[[vk::binding(3, 0)]] " if large_meta else "[[vk::binding(2, 0)]] "
    return (
        meta_decl
        + tio_block
        + f"""
uint gm_u(uint k) {{ return {meta_acc}; }}

[[vk::binding(0, 0)]] {buf_in}
[[vk::binding(1, 0)]] StructuredBuffer<int> idx_buf;
{meta_bind}{buf_out}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{{
    uint idx = tid.x + tid.y * gm_u(3u) * 256u;
    uint numel = gm_u(0u);
    if (idx >= numel) return;
    uint ndim = gm_u(1u);
    uint axis = gm_u(2u);

    uint rem = idx;
    uint in_off = 0u;
    for (int d = int(ndim) - 1; d >= 0; --d) {{
        uint sz = gm_u(4u + uint(d));
        uint coord = (sz > 0u) ? (rem % sz) : 0u;
        rem = (sz > 0u) ? (rem / sz) : 0u;
        uint c_use = (uint(d) == axis) ? uint(idx_buf[idx]) : coord;
        in_off += c_use * gm_u(4u + ndim + uint(d));
    }}
    {copy_stmt}
}}
"""
    )


_SLANG_GATHER = _build_slang_gather(0, raw_words=0, large_meta=False)


def _build_slang_scatter_add(dt_src: int = 0, *, large_meta: bool = False) -> str:
    meta_decl = "" if large_meta else _slang_push_meta_decl(8)
    meta_acc = "uint(meta[k])" if large_meta else "meta_u(k)"
    src_t = "float" if dt_src == 0 else "uint"
    load_s = "src_buf[idx]" if dt_src == 0 else f"tio_load(src_buf, idx, {dt_src})"
    meta_bind = "[[vk::binding(2, 0)]] StructuredBuffer<int> meta;\n[[vk::binding(3, 0)]] " if large_meta else "[[vk::binding(2, 0)]] "
    return (
        meta_decl
        + (_SLANG_TENSOR_IO if dt_src != 0 else "")
        + f"""
uint sm_u(uint k) {{ return {meta_acc}; }}

[[vk::binding(0, 0)]] StructuredBuffer<int> idx_buf;
[[vk::binding(1, 0)]] StructuredBuffer<{src_t}> src_buf;
{meta_bind}RWStructuredBuffer<Atomic<uint>> out_u32;
"""
        + _cas_atomic_add_f32_slang("out_u32")
        + f"""
[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{{
    uint idx = tid.x + tid.y * sm_u(3u) * 256u;
    uint numel = sm_u(0u);
    if (idx >= numel) return;
    uint ndim = sm_u(1u);
    uint axis = sm_u(2u);

    uint rem = idx;
    uint out_off = 0u;
    for (int d = int(ndim) - 1; d >= 0; --d) {{
        uint sz = sm_u(4u + uint(d));
        uint coord = (sz > 0u) ? (rem % sz) : 0u;
        rem = (sz > 0u) ? (rem / sz) : 0u;
        uint c_use = (uint(d) == axis) ? uint(idx_buf[idx]) : coord;
        out_off += c_use * sm_u(4u + ndim + uint(d));
    }}
    atomic_add_out_u32(out_off, {load_s});
}}
"""
    )


_SLANG_SCATTER_ADD_ND = _build_slang_scatter_add(0, large_meta=False)


@_wrap_reentrant_gpu_op
def gpu_gather(input_t: Any, axis: int, index: Any, *, already_normalized: bool = False):
    from ._tensor import Tensor, _contiguous_strides

    ax = axis % max(1, input_t.ndim)
    idx_i32 = index if (already_normalized and index._dtype_desc.name == "int32") else gpu_normalize_indices(index, input_t.shape[ax])
    numel = int(idx_i32.numel())
    target_dt: DType = input_t._dtype_desc
    if numel == 0:
        return Tensor.zeros(idx_i32.shape, dtype=target_dt, device="gpu"), idx_i32

    xc = input_t._contiguous_for_op()
    in_strides = _contiguous_strides(xc.shape)
    ndim = len(idx_i32.shape)
    groups = _workgroups_threads(numel, 256)
    meta_vals = [numel, ndim, ax, groups[0], *(int(s) for s in idx_i32.shape), *(int(st) for st in in_strides)]
    large = len(meta_vals) > 32

    if target_dt.bit_width in (32, 64):
        raw_w = 2 if target_dt.bit_width == 64 else 1
        out_raw, _ = _alloc_target_gpu_buffer(numel, target_dt)
        xv, cx = _as_u32_word_view(xc._data)
        ov, co = _as_u32_word_view(out_raw)
        kern = _get_cached_kernel(
            ("gather_raw_w", raw_w, large),
            f"gather_rw{raw_w}_l{int(large)}",
            _build_slang_gather(0, raw_words=raw_w, large_meta=large),
            complete_writes=("out_buf",),
        )
        meta_b = None
        try:
            if large:
                meta_b = _meta_buf(meta_vals)
                _launch_push(kern, (xv, idx_i32._data, meta_b, ov), groups)
            else:
                _launch_push(kern, (xv, idx_i32._data, ov), groups, push_constants=_pack_push_meta(meta_vals, 8))
        finally:
            if meta_b is not None:
                meta_b._close(flush=False)
            if cx:
                xv._close(flush=False)
            if co:
                ov._close(flush=False)
        out_t = Tensor._from_buffer(out_raw, idx_i32.shape, dtype_desc=target_dt)
        out_raw._close(flush=False)
        return out_t, idx_i32

    x_in, dt_io, x_tmp = _tensor_amp_gpu(xc)
    out_raw, dt_out = _alloc_amp_output(numel, target_dt if dt_io != 0 else _f32)
    if dt_out != 0:
        out_raw.zero()
    xv, cx = (_as_f32_word_view(x_in._data, max(1, x_in.numel())) if dt_io == 0 else _as_u32_word_view(x_in._data))
    ov, co = (_as_f32_word_view(out_raw, max(1, numel)) if dt_out == 0 else _as_u32_word_view(out_raw))
    writes = ("out_buf",) if dt_out == 0 else ()
    kern = _get_cached_kernel(
        ("gather_amp", dt_io, large),
        f"gather_io{dt_io}_l{int(large)}",
        _build_slang_gather(dt_io, raw_words=0, large_meta=large),
        complete_writes=writes,
    )
    meta_b = None
    try:
        if large:
            meta_b = _meta_buf(meta_vals)
            _launch_push(kern, (xv, idx_i32._data, meta_b, ov), groups)
        else:
            _launch_push(kern, (xv, idx_i32._data, ov), groups, push_constants=_pack_push_meta(meta_vals, 8))
    finally:
        if meta_b is not None:
            meta_b._close(flush=False)
        if cx:
            xv._close(flush=False)
        if co:
            ov._close(flush=False)
        if x_tmp:
            x_in._data._close(flush=False)
    return _wrap_amp_output(out_raw, idx_i32.shape, dt_out, target_dt), idx_i32


@_wrap_reentrant_gpu_op
def gpu_scatter_add(
    base: Any | None,
    out_shape: tuple[int, ...],
    axis: int,
    index: Any,
    src: Any,
    out_dtype: DType,
    *,
    already_normalized: bool = False,
):
    from ._tensor import Tensor, _contiguous_strides

    out_numel = math.prod(out_shape) if out_shape else 1
    if out_numel == 0:
        return Tensor.zeros(out_shape, dtype=out_dtype, device="gpu")
    ax = axis % max(1, len(out_shape))
    idx_i32 = index if (already_normalized and index._dtype_desc.name == "int32") else gpu_normalize_indices(index, out_shape[ax])
    src_numel = int(idx_i32.numel())

    out_buf = compute.Buffer._empty(shape=max(1, out_numel), dtype=np.float32, device="gpu")
    if base is not None:
        bf, b_tmp = _tensor_f32_gpu(base)
        try:
            compute._copy_gpu_into(bf._data, out_buf)
        finally:
            if b_tmp:
                bf._data._close(flush=False)
    else:
        out_buf.zero()

    if src_numel > 0:
        src_in, dt_src, s_tmp = _tensor_amp_gpu(src)
        sv, cs = (_as_f32_word_view(src_in._data, max(1, src_numel)) if dt_src == 0 else _as_u32_word_view(src_in._data))
        hw_f32 = _has_hw_f32_atomic_add()
        ov, co = _atomic_f32_target_view(out_buf, hw_f32)
        out_strides = _contiguous_strides(out_shape)
        ndim = len(idx_i32.shape)
        groups = _workgroups_threads(src_numel, 256)
        meta_vals = [src_numel, ndim, ax, groups[0], *(int(s) for s in idx_i32.shape), *(int(st) for st in out_strides)]
        large = len(meta_vals) > 32
        kern = _get_atomic_f32_kernel(
            ("scatter_add_nd_v2", dt_src, large),
            f"scatter_add_s{dt_src}_l{int(large)}",
            _build_slang_scatter_add(dt_src, large_meta=large),
            "out_u32",
            hw_f32_atomic=hw_f32,
        )
        meta_b = None
        try:
            if large:
                meta_b = _meta_buf(meta_vals)
                _launch_push(kern, (idx_i32._data, sv, meta_b, ov), groups)
            else:
                _launch_push(kern, (idx_i32._data, sv, ov), groups, push_constants=_pack_push_meta(meta_vals, 8))
        finally:
            if meta_b is not None:
                meta_b._close(flush=False)
            if cs:
                sv._close(flush=False)
            if co:
                ov._close(flush=False)
            if s_tmp:
                src_in._data._close(flush=False)

    return _wrap_f32_gpu_output(out_buf, out_shape, out_dtype)


def _build_slang_scan_fiber(dt_g: int = 0, dt_x: int = 0, dt_out: int = 0) -> str:
    """256-thread parallel workgroup affine scan supporting forward/reverse cumsum & associative_scan."""
    g_t = "float" if dt_g == 0 else "uint"
    x_t = "float" if dt_x == 0 else "uint"
    out_t = "float" if dt_out == 0 else "uint"
    load_g_pos = "gates[g_pos]" if dt_g == 0 else f"tio_load(gates, g_pos, {dt_g})"
    load_x_pos = "tokens[t_pos]" if dt_x == 0 else f"tio_load(tokens, t_pos, {dt_x})"
    store_out = "out_buf[t_pos] = h_val;" if dt_out == 0 else f"tio_store_unaligned16(out_buf, t_pos, h_val, {dt_out});"
    return (
        _slang_push_meta_decl(2)
        + (_SLANG_TENSOR_IO if dt_g != 0 or dt_x != 0 or dt_out != 0 else "")
        + f"""
[[vk::binding(0, 0)]] StructuredBuffer<{g_t}> gates;
[[vk::binding(1, 0)]] StructuredBuffer<{x_t}> tokens;
[[vk::binding(2, 0)]] RWStructuredBuffer<{out_t}> out_buf;

groupshared float2 sScan[256]; // 2,048 B: .x = a, .y = b for h' = a * h + b

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{{
    uint lane = gtid.x;
    uint fibers = meta_u(0u);
    uint T = meta_u(1u);
    uint inner = meta_u(2u);
    int mode = meta_i(3u); // 0=cumsum_fwd, 1=cumsum_rev, 2=assoc_fwd, 3=assoc_rev
    uint gx = meta_u(4u);

    uint fiber = gid.y * gx + gid.x;
    if (fiber >= fibers || T == 0u) return;
    uint base = (fiber / inner) * T * inner + (fiber % inner);
    bool is_rev = (mode == 1 || mode == 3);
    bool has_gate = (mode == 2 || mode == 3);

    float carry_val = 0.0f;
    for (uint chunk = 0u; chunk < T; chunk += 256u) {{
        uint r = chunk + lane;
        bool active = (r < T);
        uint t_idx = is_rev ? (T - 1u - min(r, T - 1u)) : min(r, T - 1u);
        uint t_pos = base + t_idx * inner;

        float a_i = 1.0f;
        float b_i = 0.0f;
        if (active) {{
            b_i = {load_x_pos};
            if (!has_gate) {{
                a_i = (r == 0u) ? 0.0f : 1.0f;
            }} else if (mode == 2) {{
                if (r == 0u) {{
                    a_i = 0.0f;
                }} else {{
                    uint g_pos = t_pos;
                    a_i = {load_g_pos};
                }}
            }} else {{
                // mode == 3: dh[t] = g[t] + a[t+1] * dh[t+1]; at r=0 (t=T-1), a_i=0; at r>0, gate at t_idx + 1
                if (r == 0u) {{
                    a_i = 0.0f;
                }} else {{
                    uint g_pos = base + (t_idx + 1u) * inner;
                    a_i = {load_g_pos};
                }}
            }}
        }}
        sScan[lane] = float2(a_i, b_i);
        GroupMemoryBarrierWithGroupSync();

        [ForceUnroll]
        for (uint step = 1u; step < 256u; step <<= 1u) {{
            float2 cur = sScan[lane];
            if (lane >= step) {{
                float2 prev = sScan[lane - step];
                cur = float2(cur.x * prev.x, fma(cur.x, prev.y, cur.y));
            }}
            GroupMemoryBarrierWithGroupSync();
            sScan[lane] = cur;
            GroupMemoryBarrierWithGroupSync();
        }}

        if (active) {{
            float2 scanned = sScan[lane];
            float h_val = fma(scanned.x, carry_val, scanned.y);
            {store_out}
        }}
        uint valid_cnt = min(256u, T - chunk);
        float2 tail_op = sScan[valid_cnt - 1u];
        carry_val = fma(tail_op.x, carry_val, tail_op.y);
        GroupMemoryBarrierWithGroupSync();
    }}
}}
"""
    )


_SLANG_SCAN_FIBER = _build_slang_scan_fiber(0, 0, 0)


@_wrap_reentrant_gpu_op
def gpu_scan_fiber(gates: Any | None, tokens: Any, axis: int, mode: int):
    from ._tensor import Tensor

    t_in, dt_x, t_tmp = _tensor_amp_gpu(tokens)
    g_in, dt_g, g_tmp = (_tensor_amp_gpu(gates) if gates is not None else (None, 0, False))
    numel = int(t_in.numel())
    target_dt = tokens._dtype_desc if tokens._dtype_desc.is_floating_point else _f32
    if numel == 0:
        if t_tmp:
            t_in._data._close(flush=False)
        if g_tmp and g_in is not None:
            g_in._data._close(flush=False)
        return Tensor.zeros(tokens.shape, dtype=target_dt, device="gpu")

    rank = t_in.ndim
    ax = axis % max(1, rank)
    T = int(t_in.shape[ax]) if rank > 0 else 1
    outer = math.prod(t_in.shape[:ax]) if ax > 0 else 1
    inner = math.prod(t_in.shape[ax + 1 :]) if ax + 1 < rank else 1
    fibers = max(1, outer * inner)

    out_raw, dt_out = _alloc_amp_output(numel, target_dt)
    if dt_out != 0:
        out_raw.zero()
    tv, ct = (_as_f32_word_view(t_in._data, max(1, numel)) if dt_x == 0 else _as_u32_word_view(t_in._data))
    if g_in is not None:
        gv, cg = (_as_f32_word_view(g_in._data, max(1, g_in.numel())) if dt_g == 0 else _as_u32_word_view(g_in._data))
    else:
        gv, cg = tv, False
        dt_g = dt_x
    ov, co = (_as_f32_word_view(out_raw, max(1, numel)) if dt_out == 0 else _as_u32_word_view(out_raw))
    groups = _workgroups(fibers)
    pc_bytes = _pack_push_meta((fibers, T, inner, int(mode), groups[0], 0, 0, 0), 2)
    writes = ("out_buf",) if dt_out == 0 else ()
    kern = _get_cached_kernel(
        ("scan_fiber_v2", dt_g, dt_x, dt_out),
        f"scan_fiber_g{dt_g}x{dt_x}o{dt_out}",
        _build_slang_scan_fiber(dt_g, dt_x, dt_out),
        complete_writes=writes,
    )
    try:
        _launch_push(kern, (gv, tv, ov), groups, push_constants=pc_bytes)
    finally:
        if cg:
            gv._close(flush=False)
        if ct:
            tv._close(flush=False)
        if co:
            ov._close(flush=False)
        if t_tmp:
            t_in._data._close(flush=False)
        if g_tmp and g_in is not None:
            g_in._data._close(flush=False)
    return _wrap_amp_output(out_raw, tokens.shape, dt_out, target_dt)


_SLANG_SORT_AXIS_SMEM = (
    _slang_push_meta_decl(2)
    + builtin_slang("sort_axis_smem")
)


_SLANG_SORT_AXIS = _SLANG_SORT_AXIS_SMEM


_SLANG_SORT_GLOBAL_INIT = (
    _slang_push_meta_decl(2)
    + builtin_slang("sort_global_init")
)


_SLANG_SORT_GLOBAL_STEP = (
    _slang_push_meta_decl(2)
    + builtin_slang("sort_global_step")
)


_SLANG_SORT_GLOBAL_EXTRACT = (
    _slang_push_meta_decl(2)
    + builtin_slang("sort_global_extract")
)


@_wrap_reentrant_gpu_op
def gpu_sort(x: Any, axis: int, descending: bool = False):
    from ._tensor import Tensor

    xf, x_tmp = _tensor_f32_gpu(x)
    numel = int(xf.numel())
    target_dt = x._dtype_desc
    if numel == 0:
        if x_tmp:
            xf._data._close(flush=False)
        return Tensor.zeros(x.shape, dtype=target_dt, device="gpu"), Tensor.zeros(x.shape, dtype=_i64, device="gpu")

    rank = xf.ndim
    ax = axis % max(1, rank)
    width = int(xf.shape[ax]) if rank > 0 else 1
    outer = math.prod(xf.shape[:ax]) if ax > 0 else 1
    inner = math.prod(xf.shape[ax + 1 :]) if ax + 1 < rank else 1
    fibers = max(1, outer * inner)
    pad_n = 1
    while pad_n < max(2, width):
        pad_n <<= 1

    val_buf = compute.Buffer._empty(shape=max(1, numel), dtype=np.float32, device="gpu")
    idx_buf = compute.Buffer._empty(shape=max(1, numel), dtype=np.int32, device="gpu")
    xv, cx = _as_f32_word_view(xf._data, max(1, numel))

    try:
        if pad_n <= 1024:
            groups = _workgroups(fibers)
            pc = _pack_push_meta((fibers, width, inner, 1 if descending else 0, pad_n, groups[0], 0, 0), 2)
            kern = _get_cached_kernel(
                ("sort_axis_smem",), "sort_axis_smem", _SLANG_SORT_AXIS_SMEM, complete_writes=("out_val", "out_idx")
            )
            _launch_push(kern, (xv, val_buf, idx_buf), groups, push_constants=pc)
        else:
            total_pad = fibers * pad_n
            half_n = pad_n // 2
            total_pairs = fibers * half_n
            w_val_slab = alloc_gpu_f32_slab(total_pad)
            w_idx_slab = alloc_gpu_slab(total_pad, np.int32)
            wv, cwv = _as_f32_word_view(w_val_slab, total_pad)
            wi, cwi = (
                (w_idx_slab, False)
                if (w_idx_slab._dtype.scalar == np.dtype(np.int32) and w_idx_slab.element_count == total_pad and len(w_idx_slab.shape) == 1)
                else (w_idx_slab.view(offset=0, count=total_pad, shape=(total_pad,)), True)
            )
            try:
                g_init = _workgroups_threads(total_pad, 256)
                k_init = _get_cached_kernel(("sort_g_init",), "sort_g_init", _SLANG_SORT_GLOBAL_INIT, complete_writes=("w_val", "w_idx"))
                _launch_push(k_init, (xv, wv, wi), g_init, push_constants=_pack_push_meta((total_pad, width, inner, pad_n, g_init[0], 0, 0, 0), 2))

                g_step = _workgroups_threads(total_pairs, 256)
                k_step = _get_cached_kernel(("sort_g_step",), "sort_g_step", _SLANG_SORT_GLOBAL_STEP)
                k_sz = 2
                while k_sz <= pad_n:
                    j_sz = k_sz >> 1
                    while j_sz > 0:
                        _launch_push(
                            k_step,
                            (wv, wi),
                            g_step,
                            push_constants=_pack_push_meta((total_pairs, half_n, k_sz, j_sz, 1 if descending else 0, g_step[0], 0, 0), 2),
                        )
                        j_sz >>= 1
                    k_sz <<= 1

                g_ext = _workgroups_threads(numel, 256)
                k_ext = _get_cached_kernel(("sort_g_ext",), "sort_g_ext", _SLANG_SORT_GLOBAL_EXTRACT, complete_writes=("out_val", "out_idx"))
                _launch_push(k_ext, (wv, wi, val_buf, idx_buf), g_ext, push_constants=_pack_push_meta((numel, width, inner, pad_n, g_ext[0], 0, 0, 0), 2))
            finally:
                if cwv:
                    wv._close(flush=False)
                if cwi:
                    wi._close(flush=False)
                recycle_gpu_slab(w_val_slab)
                recycle_gpu_slab(w_idx_slab)
    finally:
        if cx:
            xv._close(flush=False)
        if x_tmp:
            xf._data._close(flush=False)

    val_t = _wrap_f32_gpu_output(val_buf, x.shape, target_dt)
    idx_i32 = Tensor._from_buffer(idx_buf, x.shape, dtype_desc=_i32)
    idx_buf._close(flush=False)
    return val_t, idx_i32.to(dtype=_i64)


def _build_slang_strided_scatter_add(dt_src: int = 0, *, large_meta: bool = False) -> str:
    meta_decl = "" if large_meta else _slang_push_meta_decl(8)
    meta_acc = "uint(meta[k])" if large_meta else "meta_u(k)"
    meta_acc_i = "meta[k]" if large_meta else "meta_i(k)"
    src_t = "float" if dt_src == 0 else "uint"
    load_s = "src_buf[idx]" if dt_src == 0 else f"tio_load(src_buf, idx, {dt_src})"
    meta_bind = "[[vk::binding(1, 0)]] StructuredBuffer<int> meta;\n[[vk::binding(2, 0)]] " if large_meta else "[[vk::binding(1, 0)]] "
    return (
        meta_decl
        + (_SLANG_TENSOR_IO if dt_src != 0 else "")
        + f"""
uint ssa_u(uint k) {{ return {meta_acc}; }}
int ssa_i(uint k) {{ return {meta_acc_i}; }}

[[vk::binding(0, 0)]] StructuredBuffer<{src_t}> src_buf;
{meta_bind}RWStructuredBuffer<Atomic<uint>> out_u32;
"""
        + _cas_atomic_add_f32_slang("out_u32")
        + f"""
[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{{
    uint idx = tid.x + tid.y * ssa_u(3u) * 256u;
    uint numel = ssa_u(0u);
    if (idx >= numel) return;
    uint ndim = ssa_u(1u);
    int base_off = ssa_i(2u);

    uint rem = idx;
    int dst_idx = base_off;
    for (int d = int(ndim) - 1; d >= 0; --d) {{
        uint sz = ssa_u(4u + uint(d));
        uint coord = (sz > 0u) ? (rem % sz) : 0u;
        rem = (sz > 0u) ? (rem / sz) : 0u;
        dst_idx += int(coord) * ssa_i(4u + ndim + uint(d));
    }}
    if (dst_idx >= 0) {{
        atomic_add_out_u32(uint(dst_idx), {load_s});
    }}
}}
"""
    )


_SLANG_STRIDED_SCATTER_ADD = _build_slang_strided_scatter_add(0, large_meta=False)


@_wrap_reentrant_gpu_op
def gpu_strided_scatter_add(
    in_shape: tuple[int, ...],
    view_shape: tuple[int, ...],
    view_strides: tuple[int, ...],
    view_offset: int,
    grad_out: Any,
    out_dtype: DType,
):
    from ._tensor import Tensor

    out_numel = math.prod(in_shape) if in_shape else 1
    if out_numel == 0:
        return Tensor.zeros(in_shape, dtype=out_dtype, device="gpu")
    src_numel = math.prod(view_shape) if view_shape else 1
    out_buf = compute.Buffer._empty(shape=max(1, out_numel), dtype=np.float32, device="gpu")
    out_buf.zero()
    if src_numel == 0:
        return _wrap_f32_gpu_output(out_buf, in_shape, out_dtype)

    g_in, dt_src, g_tmp = _tensor_amp_gpu(grad_out)
    gv, cg = (_as_f32_word_view(g_in._data, max(1, src_numel)) if dt_src == 0 else _as_u32_word_view(g_in._data))
    hw_f32 = _has_hw_f32_atomic_add()
    ov, co = _atomic_f32_target_view(out_buf, hw_f32)

    ndim = len(view_shape)
    groups = _workgroups_threads(src_numel, 256)
    meta_vals = [src_numel, ndim, int(view_offset), groups[0], *(int(s) for s in view_shape), *(int(st) for st in view_strides)]
    large = len(meta_vals) > 32
    kern = _get_atomic_f32_kernel(
        ("strided_scatter_add_v2", dt_src, large),
        f"strided_scatter_add_s{dt_src}_l{int(large)}",
        _build_slang_strided_scatter_add(dt_src, large_meta=large),
        "out_u32",
        hw_f32_atomic=hw_f32,
    )
    meta_b = None
    try:
        if large:
            meta_b = _meta_buf(meta_vals)
            _launch_push(kern, (gv, meta_b, ov), groups)
        else:
            _launch_push(kern, (gv, ov), groups, push_constants=_pack_push_meta(meta_vals, 8))
    finally:
        if meta_b is not None:
            meta_b._close(flush=False)
        if cg:
            gv._close(flush=False)
        if co:
            ov._close(flush=False)
        if g_tmp:
            g_in._data._close(flush=False)
    return _wrap_f32_gpu_output(out_buf, in_shape, out_dtype)


def _build_slang_strided_slice_write(dt_io: int = 0, *, raw_words: int = 0, large_meta: bool = False) -> str:
    meta_decl = "" if large_meta else _slang_push_meta_decl(8)
    meta_acc = "uint(meta[k])" if large_meta else "meta_u(k)"
    meta_acc_i = "meta[k]" if large_meta else "meta_i(k)"
    if raw_words in (1, 2):
        buf_src = "StructuredBuffer<uint> src_buf;"
        buf_dst = "RWStructuredBuffer<uint> dst_buf;"
        write_stmt = (
            "dst_buf[uint(dst_idx)] = src_buf[idx];"
            if raw_words == 1
            else "dst_buf[uint(dst_idx) * 2u] = src_buf[idx * 2u]; dst_buf[uint(dst_idx) * 2u + 1u] = src_buf[idx * 2u + 1u];"
        )
        tio_block = ""
    else:
        io_t = "float" if dt_io == 0 else "uint"
        buf_src = f"StructuredBuffer<{io_t}> src_buf;"
        buf_dst = f"RWStructuredBuffer<{io_t}> dst_buf;"
        write_stmt = (
            "dst_buf[uint(dst_idx)] = src_buf[idx];"
            if dt_io == 0
            else f"tio_store_unaligned16(dst_buf, uint(dst_idx), tio_load(src_buf, idx, {dt_io}), {dt_io});"
        )
        tio_block = _SLANG_TENSOR_IO if dt_io != 0 else ""

    meta_bind = "[[vk::binding(1, 0)]] StructuredBuffer<int> meta;\n[[vk::binding(2, 0)]] " if large_meta else "[[vk::binding(1, 0)]] "
    return (
        meta_decl
        + tio_block
        + f"""
uint ssw_u(uint k) {{ return {meta_acc}; }}
int ssw_i(uint k) {{ return {meta_acc_i}; }}

[[vk::binding(0, 0)]] {buf_src}
{meta_bind}{buf_dst}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{{
    uint idx = tid.x + tid.y * ssw_u(3u) * 256u;
    uint numel = ssw_u(0u);
    if (idx >= numel) return;
    uint ndim = ssw_u(1u);
    int base_off = ssw_i(2u);

    uint rem = idx;
    int dst_idx = base_off;
    for (int d = int(ndim) - 1; d >= 0; --d) {{
        uint sz = ssw_u(4u + uint(d));
        uint coord = (sz > 0u) ? (rem % sz) : 0u;
        rem = (sz > 0u) ? (rem / sz) : 0u;
        dst_idx += int(coord) * ssw_i(4u + ndim + uint(d));
    }}
    if (dst_idx >= 0) {{
        {write_stmt}
    }}
}}
"""
    )


_SLANG_STRIDED_SLICE_WRITE = _build_slang_strided_slice_write(0, raw_words=0, large_meta=False)


@_wrap_reentrant_gpu_op
def gpu_strided_slice_write(
    dst_tensor: Any,
    view_shape: tuple[int, ...],
    view_strides: tuple[int, ...],
    view_offset: int,
    src_tensor: Any,
):
    from ._tensor import Tensor

    dst_c = dst_tensor._contiguous_for_op()
    src_numel = math.prod(view_shape) if view_shape else 1
    if src_numel == 0 or dst_c.numel() == 0:
        return dst_c.detach().clone()

    target_dt: DType = dst_c._dtype_desc
    src_c = src_tensor._contiguous_for_op()
    if src_c._dtype_desc != target_dt:
        src_c = src_c.to(dtype=target_dt)

    ndim = len(view_shape)
    groups = _workgroups_threads(src_numel, 256)
    meta_vals = [src_numel, ndim, int(view_offset), groups[0], *(int(s) for s in view_shape), *(int(st) for st in view_strides)]
    large = len(meta_vals) > 32

    if target_dt.name in ("int32", "uint32", "int64", "uint64", "complex64"):
        raw_w = 2 if target_dt.bit_width == 64 else 1
        out_raw, _ = _alloc_target_gpu_buffer(dst_c.numel(), target_dt)
        compute._copy_gpu_into(dst_c._data, out_raw)
        sv, cs = _as_u32_word_view(src_c._data)
        dv, cd = _as_u32_word_view(out_raw)
        kern = _get_cached_kernel(
            ("strided_slice_write_rw", raw_w, large),
            f"ssw_rw{raw_w}_l{int(large)}",
            _build_slang_strided_slice_write(0, raw_words=raw_w, large_meta=large),
        )
        meta_b = None
        try:
            if large:
                meta_b = _meta_buf(meta_vals)
                _launch_push(kern, (sv, meta_b, dv), groups)
            else:
                _launch_push(kern, (sv, dv), groups, push_constants=_pack_push_meta(meta_vals, 8))
        finally:
            if meta_b is not None:
                meta_b._close(flush=False)
            if cs:
                sv._close(flush=False)
            if cd:
                dv._close(flush=False)
            if src_c is not src_tensor:
                src_c._data._close(flush=False)
        res = Tensor._from_buffer(out_raw, dst_c.shape, dtype_desc=target_dt)
        out_raw._close(flush=False)
        return res

    if target_dt.name in _AMP_DT_CODE:
        dt_io = _AMP_DT_CODE[target_dt.name]
        out_raw, _ = _alloc_amp_output(dst_c.numel(), target_dt)
        compute._copy_gpu_into(dst_c._data, out_raw)
        sv, cs = (_as_f32_word_view(src_c._data, max(1, src_numel)) if dt_io == 0 else _as_u32_word_view(src_c._data))
        dv, cd = (_as_f32_word_view(out_raw, max(1, dst_c.numel())) if dt_io == 0 else _as_u32_word_view(out_raw))
        kern = _get_cached_kernel(
            ("strided_slice_write_amp", dt_io, large),
            f"ssw_io{dt_io}_l{int(large)}",
            _build_slang_strided_slice_write(dt_io, raw_words=0, large_meta=large),
        )
        meta_b = None
        try:
            if large:
                meta_b = _meta_buf(meta_vals)
                _launch_push(kern, (sv, meta_b, dv), groups)
            else:
                _launch_push(kern, (sv, dv), groups, push_constants=_pack_push_meta(meta_vals, 8))
        finally:
            if meta_b is not None:
                meta_b._close(flush=False)
            if cs:
                sv._close(flush=False)
            if cd:
                dv._close(flush=False)
            if src_c is not src_tensor:
                src_c._data._close(flush=False)
        return _wrap_amp_output(out_raw, dst_c.shape, dt_io, target_dt)

    df = dst_c.to(dtype=_f32)
    sf = src_c.to(dtype=_f32)
    try:
        res_f32 = gpu_strided_slice_write(df, view_shape, view_strides, view_offset, sf)
        return res_f32.to(dtype=target_dt)
    finally:
        if df is not dst_c:
            df._data._close(flush=False)
        if sf is not src_c:
            sf._data._close(flush=False)
        if src_c is not src_tensor:
            src_c._data._close(flush=False)
