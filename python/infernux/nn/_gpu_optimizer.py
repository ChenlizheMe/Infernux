"""GPU gradient utilities and optimizer state updates."""

from __future__ import annotations

from typing import Any, Sequence
import math

import numpy as np

from infernux import compute

from ._gpu_runtime import (
    _alloc_amp_output,
    _AMP_DT_CODE,
    _get_cached_kernel,
    _SLANG_TENSOR_IO,
    _tensor_amp_gpu,
    _tensor_f32_gpu,
    _workgroups_threads,
    _wrap_amp_output,
    _wrap_reentrant_gpu_op,
)
from ._gpu_tensor_kernels import (
    _as_f32_word_view,
    _as_u32_word_view,
    _coalesce_commands,
    _float_bits_i32,
    _launch_push,
    _pack_push_meta,
    _slang_push_meta_decl,
    alloc_gpu_slab,
    recycle_gpu_slab,
)
from .dtypes import DType, float32 as _f32


def _build_slang_grad_unscale(dt_io: int = 0) -> str:
    if dt_io == 0:
        return (
            _slang_push_meta_decl(1)
            + r"""
[[vk::binding(0, 0)]] StructuredBuffer<float> G_in;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> G_out;
[[vk::binding(2, 0)]] RWStructuredBuffer<int> bad_flag;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * meta_u(2u) * 256u;
    uint numel = meta_u(0u);
    if (idx >= numel) return;
    float inv_scale = meta_f(1u);
    float v = G_in[idx] * inv_scale;
    if (isnan(v) || isinf(v)) {
        bad_flag[0] = 1;
    }
    G_out[idx] = v;
}
"""
        )

    return (
        _slang_push_meta_decl(1)
        + _SLANG_TENSOR_IO
        + f"""
[[vk::binding(0, 0)]] StructuredBuffer<uint> G_in;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> G_out;
[[vk::binding(2, 0)]] RWStructuredBuffer<int> bad_flag;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{{
    uint pair_idx = tid.x + tid.y * meta_u(2u) * 256u;
    uint numel = meta_u(0u);
    uint i0 = pair_idx * 2u;
    if (i0 >= numel) return;
    float inv_scale = meta_f(1u);

    uint w_in = G_in[pair_idx];
    float v0 = tio_decode16(w_in & 0xFFFFu, {dt_io}) * inv_scale;
    uint e0 = tio_encode16(v0, {dt_io});
    float r0 = tio_decode16(e0, {dt_io});
    bool non_fin = isnan(v0) || isinf(v0) || isnan(r0) || isinf(r0);

    uint e1 = 0u;
    if (i0 + 1u < numel) {{
        float v1 = tio_decode16((w_in >> 16u) & 0xFFFFu, {dt_io}) * inv_scale;
        e1 = tio_encode16(v1, {dt_io});
        float r1 = tio_decode16(e1, {dt_io});
        non_fin = non_fin || isnan(v1) || isinf(v1) || isnan(r1) || isinf(r1);
    }}
    if (non_fin) {{
        bad_flag[0] = 1;
    }}
    G_out[pair_idx] = e0 | (e1 << 16u);
}}
"""
    )


_SLANG_GRAD_UNSCALE = _build_slang_grad_unscale(0)


@_wrap_reentrant_gpu_op
def gpu_unscale_grads(params: Sequence[Any], inv_scale: float) -> bool:
    """Unscale all parameter gradients on GPU in native precision; returns True iff all unscaled grads are finite."""
    active = [p for p in params if getattr(p, "grad", None) is not None]
    if not active:
        return True

    flag_slab = alloc_gpu_slab(1, np.int32)
    flag_slab.zero()
    fv, cf = (
        (flag_slab, False)
        if (flag_slab._dtype.scalar == np.dtype(np.int32) and flag_slab.element_count == 1 and len(flag_slab.shape) == 1)
        else (flag_slab.view(offset=0, count=1, shape=(1,)), True)
    )
    inv_bits = _float_bits_i32(float(inv_scale))
    bad = 0
    try:
        with _coalesce_commands():
            for p in active:
                g = p.grad
                numel = int(g.numel())
                if numel == 0:
                    continue
                g_in, dt_io, g_tmp = _tensor_amp_gpu(g)
                out_raw, dt_out = _alloc_amp_output(numel, g._dtype_desc)
                threads = numel if dt_out == 0 else ((numel + 1) // 2)
                groups = _workgroups_threads(threads, 256)
                if dt_io == 0 and dt_out == 0:
                    giv, cgi = _as_f32_word_view(g_in._data, max(1, numel))
                    gov, cgo = _as_f32_word_view(out_raw, max(1, numel))
                    dt_k = 0
                else:
                    giv, cgi = _as_u32_word_view(g_in._data)
                    gov, cgo = _as_u32_word_view(out_raw)
                    dt_k = dt_out
                kern = _get_cached_kernel(
                    ("grad_unscale_v2", dt_k),
                    f"grad_unscale_dt{dt_k}",
                    _build_slang_grad_unscale(dt_k),
                    complete_writes=("G_out",),
                )
                pc = _pack_push_meta((numel, inv_bits, groups[0], 0), 1)
                try:
                    _launch_push(kern, (giv, gov, fv), groups, push_constants=pc)
                finally:
                    if cgi:
                        giv._close(flush=False)
                    if cgo:
                        gov._close(flush=False)
                    if g_tmp:
                        g_in._data._close(flush=False)
                p._grad = _wrap_amp_output(out_raw, g.shape, dt_out, g._dtype_desc)
        bad = int(fv.get_data().numpy(copy=False).reshape(-1)[0])
    finally:
        if cf:
            fv._close(flush=False)
        recycle_gpu_slab(flag_slab)
    return bad == 0


def _build_slang_add_inplace(dt_dst: int = 0, dt_src: int = 0) -> str:
    if dt_dst == 0:
        src_t = "float" if dt_src == 0 else "uint"
        load_s = "src[idx]" if dt_src == 0 else f"tio_load(src, idx, {dt_src})"
        return (
            _slang_push_meta_decl(1)
            + (_SLANG_TENSOR_IO if dt_src != 0 else "")
            + f"""
[[vk::binding(0, 0)]] RWStructuredBuffer<float> dst;
[[vk::binding(1, 0)]] StructuredBuffer<{src_t}> src;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{{
    uint idx = tid.x + tid.y * meta_u(1u) * 256u;
    uint numel = meta_u(0u);
    if (idx >= numel) return;
    dst[idx] = dst[idx] + ({load_s});
}}
"""
        )

    src_t = "float" if dt_src == 0 else "uint"
    load_s0 = "src[i0]" if dt_src == 0 else f"tio_load(src, i0, {dt_src})"
    load_s1 = "src[i0 + 1u]" if dt_src == 0 else f"tio_load(src, i0 + 1u, {dt_src})"
    return (
        _slang_push_meta_decl(1)
        + _SLANG_TENSOR_IO
        + f"""
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> dst;
[[vk::binding(1, 0)]] StructuredBuffer<{src_t}> src;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{{
    uint pair_idx = tid.x + tid.y * meta_u(1u) * 256u;
    uint numel = meta_u(0u);
    uint i0 = pair_idx * 2u;
    if (i0 >= numel) return;
    uint w_d = dst[pair_idx];
    float d0 = tio_decode16(w_d & 0xFFFFu, {dt_dst}) + ({load_s0});
    uint e0 = tio_encode16(d0, {dt_dst});
    uint e1 = 0u;
    if (i0 + 1u < numel) {{
        float d1 = tio_decode16((w_d >> 16u) & 0xFFFFu, {dt_dst}) + ({load_s1});
        e1 = tio_encode16(d1, {dt_dst});
    }}
    dst[pair_idx] = e0 | (e1 << 16u);
}}
"""
    )


_SLANG_ADD_INPLACE = _build_slang_add_inplace(0, 0)


@_wrap_reentrant_gpu_op
def gpu_add_inplace(dst_tensor: Any, src_tensor: Any):
    numel = int(dst_tensor.numel())
    if numel == 0:
        return dst_tensor
    dt_dst = _AMP_DT_CODE.get(dst_tensor._dtype_desc.name, 0)
    s_in, dt_src, s_tmp = _tensor_amp_gpu(src_tensor)
    raw_dst = dst_tensor._data
    if dt_dst == 0:
        dst_rw = compute.Buffer._wrap_native(
            raw_dst._native,
            shape=(max(1, numel),),
            dtype=np.float32,
            device="gpu",
            byte_offset=int(raw_dst._byte_offset),
            readonly=False,
            host=raw_dst._host,
        )
        threads = numel
    else:
        n_words = max(1, (numel + 1) // 2)
        dst_rw = compute.Buffer._wrap_native(
            raw_dst._native,
            shape=(n_words,),
            dtype=np.uint32,
            device="gpu",
            byte_offset=int(raw_dst._byte_offset),
            readonly=False,
            host=raw_dst._host,
        )
        threads = n_words

    sv, cs = (_as_f32_word_view(s_in._data, max(1, numel)) if dt_src == 0 else _as_u32_word_view(s_in._data))
    groups = _workgroups_threads(threads, 256)
    pc = _pack_push_meta((numel, groups[0], 0, 0), 1)
    kern = _get_cached_kernel(
        ("add_inplace_v2", dt_dst, dt_src),
        f"add_inplace_d{dt_dst}s{dt_src}",
        _build_slang_add_inplace(dt_dst, dt_src),
    )
    try:
        _launch_push(kern, (dst_rw, sv), groups, push_constants=pc)
    finally:
        dst_rw._close(flush=False)
        if cs:
            sv._close(flush=False)
        if s_tmp:
            s_in._data._close(flush=False)
    return dst_tensor


def _can_reuse_opt_writer(writer: compute.Buffer | None, current_ro_view: compute.Buffer | None = None) -> bool:
    """Exact O(1) C++ exclusivity check for optimizer parameter/state buffers."""
    if writer is None or writer.closed:
        return False
    native_buf = getattr(writer, "_native", None)
    if native_buf is None:
        return False
    same_backing = current_ro_view is not None and getattr(current_ro_view, "_native", None) is native_buf
    allowed = 2 if same_backing else 1
    if bool(native_buf.can_reuse_exclusive(allowed)):
        return True
    host = getattr(writer, "_host", None)
    if host is not None:
        host.collect()
        compute._collect_retiring_native_kernels()
    return bool(native_buf.can_reuse_exclusive(allowed))


def _alloc_opt_param_writer(numel: int, dt: DType) -> compute.Buffer:
    code = _AMP_DT_CODE.get(dt.name, 0)
    if code == 0:
        buf = compute.Buffer._empty(shape=max(1, numel), dtype=np.float32, device="gpu")
    else:
        words = max(1, (max(1, numel) + 1) // 2)
        buf = compute.Buffer._empty(shape=words, dtype=np.uint32, device="gpu")
    buf._enable_overwrite_storage_reuse()
    return buf


def _acquire_opt_param_writer(param: Any, st: dict[str, Any], key: str = "_w_writers") -> tuple[compute.Buffer, bool, bool]:
    """Return ``(writer_buf, inplace_w, reused_slot)`` in O(1) without scanning live GPU buffers."""
    numel = max(1, int(param.numel()))
    dt: DType = param._dtype_desc
    cur_ro = param._data
    slots = st.get(key)
    if not isinstance(slots, list) or len(slots) != 2:
        slots = [None, None]
        st[key] = slots

    # 1. Prefer zero-allocation in-place update when current parameter storage is exclusively owned by (writer, cur_ro)
    cur_native = getattr(cur_ro, "_native", None)
    for s in slots:
        if s is not None and getattr(s, "_native", None) is cur_native and _can_reuse_opt_writer(s, cur_ro):
            return s, True, True

    # 2. Reuse alternate ping-pong slot when exclusively owned by (writer,)
    for s in slots:
        if s is not None and getattr(s, "_native", None) is not cur_native and _can_reuse_opt_writer(s, None):
            return s, False, True

    # 3. Populate an empty ping-pong slot (warmup step 1/2) or allocate ephemeral fallback if externally pinned
    new_buf = _alloc_opt_param_writer(numel, dt)
    for i in range(2):
        if slots[i] is None or slots[i].closed:
            slots[i] = new_buf
            return new_buf, False, True
    return new_buf, False, False


def _ensure_inplace_opt_state_buf(
    st: dict[str, Any],
    tensor_key: str,
    writer_key: str,
    shape: tuple[int, ...],
) -> tuple[compute.Buffer, bool]:
    """Return ``(rw_f32_buf, had_previous_state)`` for an in-place float32 optimizer moment buffer."""
    from ._tensor import Tensor

    numel = max(1, math.prod(shape) if shape else 1)
    prev = st.get(tensor_key)
    cached_w: compute.Buffer | None = st.get(writer_key)

    if prev is None:
        if _can_reuse_opt_writer(cached_w, None) and cached_w is not None and cached_w.element_count == numel:
            w_buf = cached_w
        else:
            w_buf = compute.Buffer._empty(shape=numel, dtype=np.float32, device="gpu")
            w_buf._enable_overwrite_storage_reuse()
            compute.launch(compute._gpu_fill_scalar, (w_buf, 0.0))
            st[writer_key] = w_buf
        st[tensor_key] = Tensor._from_buffer(w_buf, shape, dtype_desc=_f32)
        return w_buf, False

    if isinstance(prev, np.ndarray):
        prev_t = Tensor(np.ascontiguousarray(prev, dtype=np.float32), dtype=_f32, device="gpu")
    else:
        prev_t = prev

    if (
        cached_w is not None
        and not cached_w.closed
        and cached_w.element_count == numel
        and getattr(prev_t._data, "_native", None) is getattr(cached_w, "_native", None)
        and _can_reuse_opt_writer(cached_w, prev_t._data)
    ):
        if prev_t is not prev:
            st[tensor_key] = prev_t
        return cached_w, True

    w_buf = compute.Buffer._empty(shape=numel, dtype=np.float32, device="gpu")
    w_buf._enable_overwrite_storage_reuse()
    pf, p_tmp = _tensor_f32_gpu(prev_t)
    try:
        compute._copy_gpu_into(pf._data, w_buf)
    finally:
        if p_tmp:
            pf._data._close(flush=False)
        if prev_t is not prev:
            prev_t._data._close(flush=False)
    st[writer_key] = w_buf
    st[tensor_key] = Tensor._from_buffer(w_buf, shape, dtype_desc=_f32)
    return w_buf, True


def _publish_gpu_param_storage(param: Any, storage: compute.Buffer, *, reused: bool = False) -> None:
    """Publish updated GPU parameter storage into Module slot or standalone Parameter in O(1)."""
    cur_ro = param._data
    if reused:
        if (
            cur_ro is not None
            and not cur_ro.closed
            and getattr(cur_ro, "_native", None) is getattr(storage, "_native", None)
            and cur_ro._readonly
        ):
            ro_view = cur_ro
        else:
            ro_view = storage.view(readonly=True)
    else:
        ro_view = storage.view(readonly=True)
        storage._close(flush=False)

    owner = getattr(param, "_owner", None)
    slot = getattr(param, "_slot", None)
    if owner is not None and slot is not None:
        with owner._lock:
            cur_state = list(owner._state)
            cur_state[slot] = ro_view
            object.__setattr__(owner, "_state", tuple(cur_state))
            object.__setattr__(owner, "_parameter_version", owner._parameter_version + 1)
    else:
        param._values = ro_view


def _build_slang_sgd_step(dt_w: int = 0, dt_g: int = 0, *, inplace_w: bool = True, use_mom: bool = True) -> str:
    """Fused GPU SGD step with <= 4 SSBOs, INX_ROOT_CONSTANTS push constants, and native AMP IO."""
    w_t = "float" if dt_w == 0 else "uint"
    g_t = "float" if dt_g == 0 else "uint"

    bindings: list[str] = []
    if inplace_w:
        bindings.append(f"[[vk::binding(0, 0)]] RWStructuredBuffer<{w_t}> W_io;")
        bindings.append(f"[[vk::binding(1, 0)]] StructuredBuffer<{g_t}> G_in;")
        next_b = 2
    else:
        bindings.append(f"[[vk::binding(0, 0)]] StructuredBuffer<{w_t}> W_in;")
        bindings.append(f"[[vk::binding(1, 0)]] StructuredBuffer<{g_t}> G_in;")
        next_b = 2

    if use_mom:
        bindings.append(f"[[vk::binding({next_b}, 0)]] RWStructuredBuffer<float> M_io;")
        next_b += 1

    if not inplace_w:
        bindings.append(f"[[vk::binding({next_b}, 0)]] RWStructuredBuffer<{w_t}> W_out;")

    w_src_name = "W_io" if inplace_w else "W_in"
    w_dst_name = "W_io" if inplace_w else "W_out"
    load_w_fn = "tio_load_rw" if (inplace_w and dt_w != 0) else "tio_load"

    step_elem = r"""
float sgd_elem_update(float w, float g_raw, uint elem_idx, float lr, float mom, float damp, float wd, int flags)
{
    float g = ((flags & 1) != 0) ? -g_raw : g_raw;
    if (wd != 0.0f) g = fma(wd, w, g);
"""
    if use_mom:
        step_elem += r"""
    float m_new = ((flags & 4) != 0) ? g : fma(mom, M_io[elem_idx], (1.0f - damp) * g);
    M_io[elem_idx] = m_new;
    float dp = ((flags & 2) != 0) ? fma(mom, m_new, g) : m_new;
    return w - lr * dp;
}
"""
    else:
        step_elem += r"""
    return w - lr * g;
}
"""

    if dt_w == 0:
        load_g = "G_in[idx]" if dt_g == 0 else f"tio_load(G_in, idx, {dt_g})"
        body = f"""
    uint idx = tid.x + tid.y * meta_u(1u) * 256u;
    uint numel = meta_u(0u);
    if (idx >= numel) return;
    int flags = meta_i(2u);
    float lr = meta_f(4u);
    float mom = meta_f(5u);
    float damp = meta_f(6u);
    float wd = meta_f(7u);
    float w = {w_src_name}[idx];
    float g = {load_g};
    {w_dst_name}[idx] = sgd_elem_update(w, g, idx, lr, mom, damp, wd, flags);
"""
    else:
        load_g0 = "G_in[i0]" if dt_g == 0 else f"tio_load(G_in, i0, {dt_g})"
        load_g1 = "G_in[i0 + 1u]" if dt_g == 0 else f"tio_load(G_in, i0 + 1u, {dt_g})"
        body = f"""
    uint pair_idx = tid.x + tid.y * meta_u(1u) * 256u;
    uint numel = meta_u(0u);
    uint i0 = pair_idx * 2u;
    if (i0 >= numel) return;
    int flags = meta_i(2u);
    float lr = meta_f(4u);
    float mom = meta_f(5u);
    float damp = meta_f(6u);
    float wd = meta_f(7u);

    float w0 = {load_w_fn}({w_src_name}, i0, {dt_w});
    float nw0 = sgd_elem_update(w0, {load_g0}, i0, lr, mom, damp, wd, flags);
    uint e0 = tio_encode16(nw0, {dt_w});
    uint e1 = 0u;
    if (i0 + 1u < numel) {{
        float w1 = {load_w_fn}({w_src_name}, i0 + 1u, {dt_w});
        float nw1 = sgd_elem_update(w1, {load_g1}, i0 + 1u, lr, mom, damp, wd, flags);
        e1 = tio_encode16(nw1, {dt_w});
    }}
    {w_dst_name}[pair_idx] = e0 | (e1 << 16u);
"""

    return (
        _slang_push_meta_decl(2)
        + (_SLANG_TENSOR_IO if dt_w != 0 or dt_g != 0 else "")
        + "\n".join(bindings)
        + "\n"
        + step_elem
        + f"""
[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{{{body}}}
"""
    )


_SLANG_SGD_STEP = _build_slang_sgd_step(0, 0, inplace_w=False, use_mom=True)


@_wrap_reentrant_gpu_op
def gpu_sgd_step_param(
    param: Any,
    st: dict[str, Any],
    *,
    lr: float,
    mom: float,
    damp: float,
    wd: float,
    nesterov: bool,
    maximize: bool,
) -> None:
    numel = int(param.numel())
    if numel == 0 or param.grad is None:
        return

    dt_p: DType = param._dtype_desc
    if dt_p.name not in _AMP_DT_CODE:
        raise NotImplementedError(f"GPU SGD requires float32/float16/bfloat16 Parameter, got {dt_p.name}")
    dt_w = _AMP_DT_CODE[dt_p.name]
    g_in, dt_g, g_tmp = _tensor_amp_gpu(param.grad)
    use_mom = float(mom) != 0.0

    m_buf = None
    first_mom = False
    if use_mom:
        m_buf, had_m = _ensure_inplace_opt_state_buf(st, "momentum_buffer", "_mom_writer", param.shape)
        first_mom = not had_m

    w_writer, inplace_w, reused_w = _acquire_opt_param_writer(param, st, "_w_writers")
    threads = numel if dt_w == 0 else ((numel + 1) // 2)
    groups = _workgroups_threads(threads, 256)
    flags = (1 if maximize else 0) | (2 if nesterov else 0) | (4 if first_mom else 0)
    pc = _pack_push_meta(
        (
            numel,
            groups[0],
            flags,
            0,
            _float_bits_i32(lr),
            _float_bits_i32(mom),
            _float_bits_i32(damp),
            _float_bits_i32(wd),
        ),
        2,
    )

    gv, cg = (_as_f32_word_view(g_in._data, max(1, numel)) if dt_g == 0 else _as_u32_word_view(g_in._data))
    w_in_v, cw_in = (None, False)
    if not inplace_w:
        w_in_v, cw_in = (_as_f32_word_view(param._data, max(1, numel)) if dt_w == 0 else _as_u32_word_view(param._data))
    w_out_v, cw_out = (_as_f32_word_view(w_writer, max(1, numel)) if dt_w == 0 else _as_u32_word_view(w_writer))

    bufs: list[Any] = [w_out_v if inplace_w else w_in_v, gv]
    if use_mom:
        bufs.append(m_buf)
    if not inplace_w:
        bufs.append(w_out_v)

    writes = () if inplace_w else ("W_out",)
    kern = _get_cached_kernel(
        ("sgd_step_v2", dt_w, dt_g, inplace_w, use_mom),
        f"sgd_step_w{dt_w}g{dt_g}_ip{int(inplace_w)}_m{int(use_mom)}",
        _build_slang_sgd_step(dt_w, dt_g, inplace_w=inplace_w, use_mom=use_mom),
        complete_writes=writes,
    )
    try:
        _launch_push(kern, tuple(bufs), groups, push_constants=pc)
    finally:
        if cg:
            gv._close(flush=False)
        if cw_in and w_in_v is not None:
            w_in_v._close(flush=False)
        if cw_out:
            w_out_v._close(flush=False)
        if g_tmp:
            g_in._data._close(flush=False)

    _publish_gpu_param_storage(param, w_writer, reused=reused_w)


def _build_slang_adam_step(dt_w: int = 0, dt_g: int = 0, *, inplace_w: bool = True, amsgrad: bool = False) -> str:
    """Fused GPU Adam/AdamW step with 4..6 SSBOs (<= 7), INX_ROOT_CONSTANTS push constants, and native AMP IO."""
    w_t = "float" if dt_w == 0 else "uint"
    g_t = "float" if dt_g == 0 else "uint"

    bindings: list[str] = []
    if inplace_w:
        bindings.append(f"[[vk::binding(0, 0)]] RWStructuredBuffer<{w_t}> W_io;")
    else:
        bindings.append(f"[[vk::binding(0, 0)]] StructuredBuffer<{w_t}> W_in;")
    bindings.append(f"[[vk::binding(1, 0)]] StructuredBuffer<{g_t}> G_in;")
    bindings.append("[[vk::binding(2, 0)]] RWStructuredBuffer<float> M_io;")
    bindings.append("[[vk::binding(3, 0)]] RWStructuredBuffer<float> V_io;")
    next_b = 4
    if amsgrad:
        bindings.append(f"[[vk::binding({next_b}, 0)]] RWStructuredBuffer<float> Vmax_io;")
        next_b += 1
    if not inplace_w:
        bindings.append(f"[[vk::binding({next_b}, 0)]] RWStructuredBuffer<{w_t}> W_out;")

    w_src_name = "W_io" if inplace_w else "W_in"
    w_dst_name = "W_io" if inplace_w else "W_out"
    load_w_fn = "tio_load_rw" if (inplace_w and dt_w != 0) else "tio_load"

    vmax_logic = (
        r"""
    float vmax_prev = ((flags & 4) != 0) ? 0.0f : Vmax_io[elem_idx];
    float vmax_new = max(vmax_prev, v_new);
    Vmax_io[elem_idx] = vmax_new;
    float v_hat = vmax_new * inv_bc2;
"""
        if amsgrad
        else "    float v_hat = v_new * inv_bc2;\n"
    )

    step_elem = f"""
float adam_elem_update(
    float w, float g_raw, uint elem_idx,
    float lr, float beta1, float beta2, float eps, float wd, float inv_bc1, float inv_bc2, int flags
)
{{
    float g_sign = ((flags & 1) != 0) ? -g_raw : g_raw;
    float g_eff = g_sign;
    float w_base = w;
    if ((flags & 2) != 0) {{
        if (wd != 0.0f) w_base = w * (1.0f - lr * wd);
    }} else {{
        if (wd != 0.0f) g_eff = fma(wd, w, g_sign);
    }}
    float m_prev = ((flags & 4) != 0) ? 0.0f : M_io[elem_idx];
    float v_prev = ((flags & 4) != 0) ? 0.0f : V_io[elem_idx];
    float m_new = fma(beta1, m_prev, (1.0f - beta1) * g_eff);
    float v_new = fma(beta2, v_prev, (1.0f - beta2) * (g_eff * g_eff));
    M_io[elem_idx] = m_new;
    V_io[elem_idx] = v_new;
    float m_hat = m_new * inv_bc1;
{vmax_logic}    return w_base - lr * m_hat / (sqrt(max(v_hat, 0.0f)) + eps);
}}
"""

    if dt_w == 0:
        load_g = "G_in[idx]" if dt_g == 0 else f"tio_load(G_in, idx, {dt_g})"
        body = f"""
    uint idx = tid.x + tid.y * meta_u(1u) * 256u;
    uint numel = meta_u(0u);
    if (idx >= numel) return;
    int flags = meta_i(2u);
    float lr = meta_f(4u);
    float beta1 = meta_f(5u);
    float beta2 = meta_f(6u);
    float eps = meta_f(7u);
    float wd = meta_f(8u);
    float inv_bc1 = meta_f(9u);
    float inv_bc2 = meta_f(10u);
    float w = {w_src_name}[idx];
    float g = {load_g};
    {w_dst_name}[idx] = adam_elem_update(w, g, idx, lr, beta1, beta2, eps, wd, inv_bc1, inv_bc2, flags);
"""
    else:
        load_g0 = "G_in[i0]" if dt_g == 0 else f"tio_load(G_in, i0, {dt_g})"
        load_g1 = "G_in[i0 + 1u]" if dt_g == 0 else f"tio_load(G_in, i0 + 1u, {dt_g})"
        body = f"""
    uint pair_idx = tid.x + tid.y * meta_u(1u) * 256u;
    uint numel = meta_u(0u);
    uint i0 = pair_idx * 2u;
    if (i0 >= numel) return;
    int flags = meta_i(2u);
    float lr = meta_f(4u);
    float beta1 = meta_f(5u);
    float beta2 = meta_f(6u);
    float eps = meta_f(7u);
    float wd = meta_f(8u);
    float inv_bc1 = meta_f(9u);
    float inv_bc2 = meta_f(10u);

    float w0 = {load_w_fn}({w_src_name}, i0, {dt_w});
    float nw0 = adam_elem_update(w0, {load_g0}, i0, lr, beta1, beta2, eps, wd, inv_bc1, inv_bc2, flags);
    uint e0 = tio_encode16(nw0, {dt_w});
    uint e1 = 0u;
    if (i0 + 1u < numel) {{
        float w1 = {load_w_fn}({w_src_name}, i0 + 1u, {dt_w});
        float nw1 = adam_elem_update(w1, {load_g1}, i0 + 1u, lr, beta1, beta2, eps, wd, inv_bc1, inv_bc2, flags);
        e1 = tio_encode16(nw1, {dt_w});
    }}
    {w_dst_name}[pair_idx] = e0 | (e1 << 16u);
"""

    return (
        _slang_push_meta_decl(3)
        + (_SLANG_TENSOR_IO if dt_w != 0 or dt_g != 0 else "")
        + "\n".join(bindings)
        + "\n"
        + step_elem
        + f"""
[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{{{body}}}
"""
    )


_SLANG_ADAM_STEP = _build_slang_adam_step(0, 0, inplace_w=False, amsgrad=False)


@_wrap_reentrant_gpu_op
def gpu_adam_step_param(
    param: Any,
    st: dict[str, Any],
    *,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    wd: float,
    decoupled: bool,
    amsgrad: bool,
    maximize: bool,
) -> None:
    numel = int(param.numel())
    if numel == 0 or param.grad is None:
        return

    dt_p: DType = param._dtype_desc
    if dt_p.name not in _AMP_DT_CODE:
        raise NotImplementedError(f"GPU Adam/AdamW requires float32/float16/bfloat16 Parameter, got {dt_p.name}")
    dt_w = _AMP_DT_CODE[dt_p.name]
    g_in, dt_g, g_tmp = _tensor_amp_gpu(param.grad)

    step = int(st.get("step", 0)) + 1
    st["step"] = step
    m_buf, had_m = _ensure_inplace_opt_state_buf(st, "exp_avg", "_m_writer", param.shape)
    v_buf, had_v = _ensure_inplace_opt_state_buf(st, "exp_avg_sq", "_v_writer", param.shape)
    vmax_buf = None
    had_vmax = True
    if amsgrad:
        vmax_buf, had_vmax = _ensure_inplace_opt_state_buf(st, "max_exp_avg_sq", "_vmax_writer", param.shape)

    first_step = not (had_m and had_v and had_vmax)
    # If only vmax was freshly added onto an existing state, zero vmax once and keep m/v history
    if not first_step:
        pass
    elif had_m and had_v and amsgrad and not had_vmax and vmax_buf is not None:
        vmax_buf.zero()
        first_step = False
    elif had_m != had_v:
        if not had_m:
            m_buf.zero()
        if not had_v:
            v_buf.zero()
        if amsgrad and not had_vmax and vmax_buf is not None:
            vmax_buf.zero()
        first_step = False

    inv_bc1 = 1.0 / (1.0 - (float(beta1) ** step))
    inv_bc2 = 1.0 / (1.0 - (float(beta2) ** step))

    w_writer, inplace_w, reused_w = _acquire_opt_param_writer(param, st, "_w_writers")
    threads = numel if dt_w == 0 else ((numel + 1) // 2)
    groups = _workgroups_threads(threads, 256)
    flags = (1 if maximize else 0) | (2 if decoupled else 0) | (4 if first_step else 0)
    pc = _pack_push_meta(
        (
            numel,
            groups[0],
            flags,
            0,
            _float_bits_i32(lr),
            _float_bits_i32(beta1),
            _float_bits_i32(beta2),
            _float_bits_i32(eps),
            _float_bits_i32(wd),
            _float_bits_i32(inv_bc1),
            _float_bits_i32(inv_bc2),
            0,
        ),
        3,
    )

    gv, cg = (_as_f32_word_view(g_in._data, max(1, numel)) if dt_g == 0 else _as_u32_word_view(g_in._data))
    w_in_v, cw_in = (None, False)
    if not inplace_w:
        w_in_v, cw_in = (_as_f32_word_view(param._data, max(1, numel)) if dt_w == 0 else _as_u32_word_view(param._data))
    w_out_v, cw_out = (_as_f32_word_view(w_writer, max(1, numel)) if dt_w == 0 else _as_u32_word_view(w_writer))

    bufs: list[Any] = [w_out_v if inplace_w else w_in_v, gv, m_buf, v_buf]
    if amsgrad and vmax_buf is not None:
        bufs.append(vmax_buf)
    if not inplace_w:
        bufs.append(w_out_v)

    writes = () if inplace_w else ("W_out",)
    kern = _get_cached_kernel(
        ("adam_step_v2", dt_w, dt_g, inplace_w, amsgrad),
        f"adam_step_w{dt_w}g{dt_g}_ip{int(inplace_w)}_ams{int(amsgrad)}",
        _build_slang_adam_step(dt_w, dt_g, inplace_w=inplace_w, amsgrad=amsgrad),
        complete_writes=writes,
    )
    try:
        _launch_push(kern, tuple(bufs), groups, push_constants=pc)
    finally:
        if cg:
            gv._close(flush=False)
        if cw_in and w_in_v is not None:
            w_in_v._close(flush=False)
        if cw_out:
            w_out_v._close(flush=False)
        if g_tmp:
            g_in._data._close(flush=False)

    _publish_gpu_param_storage(param, w_writer, reused=reused_w)
