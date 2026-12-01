"""GPU flash-attention dispatch and rotary position embedding."""

from __future__ import annotations

from typing import Any

import numpy as np

from infernux import compute

from ._gpu_flash import (
    _build_slang_flash_bwd_dkv,
    _build_slang_flash_bwd_dq,
    _build_slang_flash_delta,
    _build_slang_flash_fwd,
    build_static_flash_source,
)
from ._gpu_gemm import gpu_matmul
from ._gpu_indexing import gpu_cat
from ._gpu_pointwise import gpu_pointwise_binary, gpu_pointwise_unary, gpu_reduce_axis, gpu_where
from ._gpu_runtime import (
    _alloc_amp_output,
    _can_use_sub_row_shuffle,
    _get_cached_kernel,
    _max_wg_storage_bytes,
    _resolve_static_kernel,
    _SLANG_TENSOR_IO,
    _tensor_amp_gpu,
    _tensor_f32_gpu,
    _workgroups,
    _workgroups_threads,
    _wrap_amp_output,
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
    recycle_gpu_slab,
)
from .dtypes import DType, float32 as _f32


def _flash_tile_config(max_d: int, *, force_portable: bool = False) -> tuple[int, int, int, int, int]:
    """Return ``(d_cap, t_d, br, k_pt, bc)`` for cooperative 128-thread FlashAttention-2 with <16 KiB baseline compliance."""
    if max_d <= 32:
        d_cap, t_d = 32, 8
    elif max_d <= 64:
        d_cap, t_d = 64, 8
    elif max_d <= 128:
        d_cap, t_d = 128, 16
    else:
        d_cap, t_d = 256, 32
    br = 128 // t_d
    k_pt = d_cap // t_d
    large_smem = (not force_portable) and (_max_wg_storage_bytes() >= 24576)
    if large_smem:
        bc = 32 if d_cap <= 64 else (16 if d_cap == 128 else 8)
    else:
        # Baseline shared memory stays below 16,384 B (max 2 * 16 * 66 * 4 + 1024 = 9,472 B).
        bc = 16 if d_cap <= 64 else (8 if d_cap == 128 else 4)
    return d_cap, t_d, br, k_pt, bc


def build_static_flash_attn_fwd_op(
    q_buf: Any,
    k_buf: Any,
    v_buf: Any,
    out_buf: Any,
    *,
    bh: int,
    lq: int,
    lk: int,
    d_dim: int,
    dv_dim: int,
    is_causal: bool,
    sm_scale: float,
    lse_buf: Any = None,
    hkv: int | None = None,
    program_source: Any = None,
) -> tuple[compute.Kernel, tuple] | None:
    max_d = max(int(d_dim), int(dv_dim))
    if max_d <= 0 or max_d > 256:
        return None
    d_cap, t_d, br, _, bc = _flash_tile_config(max_d, force_portable=program_source is not None)
    q_tiles = max(1, (int(lq) + br - 1) // br)
    groups = _workgroups(max(1, int(bh) * q_tiles))
    hkv_count = int(bh) if hkv is None else int(hkv)
    write_lse = lse_buf is not None
    use_shuf = _can_use_sub_row_shuffle(t_d) if program_source is None else False
    consts = {
        "D_CAP": int(d_cap),
        "BC": int(bc),
        "BH_COUNT": int(bh),
        "HKV_COUNT": int(hkv_count),
        "LQ_LEN": int(lq),
        "LK_LEN": int(lk),
        "D_DIM": int(d_dim),
        "DV_DIM": int(dv_dim),
        "Q_TILES": int(q_tiles),
        "IS_CAUSAL": 1 if is_causal else 0,
        "SM_SCALE_BITS": _float_bits_i32(float(sm_scale)),
        "GROUPS_X": int(groups[0]),
    }
    base_name = f"static_flash_attn_fwd_td{t_d}" + ("_lse" if write_lse else "")
    name = f"{base_name}_shuf" if use_shuf else base_name
    writes = ("O_buf", "LSE_buf") if write_lse else ("O_buf",)
    w_idx = (3, 4) if write_lse else (3,)
    kern = _resolve_static_kernel(
        (name, *sorted(consts.items())),
        name,
        build_static_flash_source("forward", t_d, write_lse=write_lse, use_shuffle=use_shuf),
        constants=consts,
        complete_writes=writes,
        program_source=program_source,
        work_read_indices=(0, 1, 2),
        work_write_indices=w_idx,
    )
    if kern is None:
        return None
    if write_lse:
        return kern, (q_buf, k_buf, v_buf, out_buf, lse_buf, *groups)
    return kern, (q_buf, k_buf, v_buf, out_buf, *groups)


def build_static_flash_attn_bwd_ops(
    q_buf: Any,
    k_buf: Any,
    v_buf: Any,
    o_buf: Any,
    do_buf: Any,
    lse_buf: Any,
    dq_buf: Any,
    dk_buf: Any,
    dv_buf: Any,
    *,
    bh: int,
    lq: int,
    lk: int,
    d_dim: int,
    dv_dim: int,
    is_causal: bool,
    sm_scale: float,
    hkv: int | None = None,
    need_dq: bool = True,
    need_dk: bool = True,
    need_dv: bool = True,
    program_source: Any = None,
) -> tuple[tuple[compute.Kernel, tuple], ...] | None:
    """Build cooperative FlashAttention-2 backward operations ``((dq_kern, dq_params), (dkv_kern, dkv_params))`` (<=8 SSBOs)."""
    max_d = max(int(d_dim), int(dv_dim))
    if max_d <= 0 or max_d > 256:
        return None
    d_cap, t_d, br, _, bc = _flash_tile_config(max_d, force_portable=program_source is not None)
    hkv_count = int(bh) if hkv is None else int(hkv)
    use_shuf = _can_use_sub_row_shuffle(t_d) if program_source is None else False
    ops: list[tuple[compute.Kernel, tuple]] = []

    if need_dq and dq_buf is not None:
        q_tiles = max(1, (int(lq) + br - 1) // br)
        groups_q = _workgroups(max(1, int(bh) * q_tiles))
        consts_q = {
            "D_CAP": int(d_cap),
            "BC": int(bc),
            "BH_COUNT": int(bh),
            "HKV_COUNT": int(hkv_count),
            "LQ_LEN": int(lq),
            "LK_LEN": int(lk),
            "D_DIM": int(d_dim),
            "DV_DIM": int(dv_dim),
            "Q_TILES": int(q_tiles),
            "IS_CAUSAL": 1 if is_causal else 0,
            "SM_SCALE_BITS": _float_bits_i32(float(sm_scale)),
            "GROUPS_X": int(groups_q[0]),
        }
        dq_name = f"static_flash_attn_bwd_dq_td{t_d}" + ("_shuf" if use_shuf else "")
        dq_kern = _resolve_static_kernel(
            (dq_name, *sorted(consts_q.items())),
            dq_name,
            build_static_flash_source("query_gradient", t_d, use_shuffle=use_shuf),
            constants=consts_q,
            complete_writes=("dQ_buf",),
            program_source=program_source,
            work_read_indices=(0, 1, 2, 3, 4, 5),
            work_write_indices=(6,),
        )
        if dq_kern is None:
            return None
        ops.append((dq_kern, (q_buf, k_buf, v_buf, o_buf, do_buf, lse_buf, dq_buf, *groups_q)))

    if (need_dk or need_dv) and dk_buf is not None and dv_buf is not None:
        kv_tiles = max(1, (int(lk) + br - 1) // br)
        groups_kv = _workgroups(max(1, int(hkv_count) * kv_tiles))
        consts_kv = {
            "D_CAP": int(d_cap),
            "BC": int(bc),
            "BH_COUNT": int(bh),
            "HKV_COUNT": int(hkv_count),
            "LQ_LEN": int(lq),
            "LK_LEN": int(lk),
            "D_DIM": int(d_dim),
            "DV_DIM": int(dv_dim),
            "KV_TILES": int(kv_tiles),
            "IS_CAUSAL": 1 if is_causal else 0,
            "SM_SCALE_BITS": _float_bits_i32(float(sm_scale)),
            "GROUPS_X": int(groups_kv[0]),
        }
        dkv_name = f"static_flash_attn_bwd_dkv_td{t_d}" + ("_shuf" if use_shuf else "")
        dkv_kern = _resolve_static_kernel(
            (dkv_name, *sorted(consts_kv.items())),
            dkv_name,
            build_static_flash_source("key_value", t_d, use_shuffle=use_shuf),
            constants=consts_kv,
            complete_writes=("dK_buf", "dV_buf"),
            program_source=program_source,
            work_read_indices=(0, 1, 2, 3, 4, 5),
            work_write_indices=(6, 7),
        )
        if dkv_kern is None:
            return None
        ops.append((dkv_kern, (q_buf, k_buf, v_buf, o_buf, do_buf, lse_buf, dk_buf, dv_buf, *groups_kv)))

    return tuple(ops)


def _prepare_flash_mask_4d(mask: Any, B: int, Hq: int, Lq: int, Lk: int) -> tuple[Any, int, int, bool, tuple[int, int, int, int]]:
    """Prepare attention mask in native bool (mode 1) or f32/f16/bf16 (mode 2) without unnecessary float32 upcasts."""
    if mask is None:
        return None, 0, 0, False, (0, 0, 0, 0)
    from ._tensor import Tensor

    m_c = mask._contiguous_for_op() if isinstance(mask, Tensor) else mask
    if m_c._dtype_desc.name == "bool":
        m_sh = (1,) * (4 - m_c.ndim) + m_c.shape
        raw = [0, 0, 0, 0]
        run = 1
        for d in range(3, -1, -1):
            raw[d] = 0 if m_sh[d] == 1 else run
            run *= m_sh[d]
        return m_c, 1, 0, False, (raw[0], raw[1], raw[2], raw[3])
    m_amp, dt_m, is_tmp = _tensor_amp_gpu(m_c)
    m_sh = (1,) * (4 - m_amp.ndim) + m_amp.shape
    raw = [0, 0, 0, 0]
    run = 1
    for d in range(3, -1, -1):
        raw[d] = 0 if m_sh[d] == 1 else run
        run *= m_sh[d]
    return m_amp, 2, dt_m, is_tmp, (raw[0], raw[1], raw[2], raw[3])


@_wrap_reentrant_gpu_op
def gpu_flash_attention_fwd(
    q_t: Any,
    k_t: Any,
    v_t: Any,
    *,
    attn_mask: Any = None,
    is_causal: bool = False,
    sm_scale: float,
    out_dtype: DType | None = None,
):
    """Execute cooperative 128-thread FlashAttention-2 forward with native FP16/BF16/FP32 IO."""
    from ._tensor import Tensor

    B, Hq, Lq, D = q_t.shape
    _, Hkv, Lk, _ = k_t.shape
    _, _, _, Dv = v_t.shape
    target_dt = out_dtype or (q_t._dtype_desc if q_t._dtype_desc.is_floating_point else _f32)
    max_d = max(D, Dv)
    if B * Hq * Lq * Dv == 0 or Lk == 0:
        return (
            Tensor.zeros((B, Hq, Lq, Dv), dtype=target_dt, device="gpu"),
            Tensor.full((B, Hq, Lq), float("-inf"), dtype=_f32, device="gpu"),
        )
    if max_d > 256:
        group_sz = Hq // Hkv
        k_exp = k_t.unsqueeze(2).reshape(B, Hkv, 1, Lk, D)
        v_exp = v_t.unsqueeze(2).reshape(B, Hkv, 1, Lk, Dv)
        if group_sz > 1:
            k_full = gpu_cat([k_exp] * group_sz, dim=2).reshape(B, Hq, Lk, D)
            v_full = gpu_cat([v_exp] * group_sz, dim=2).reshape(B, Hq, Lk, Dv)
        else:
            k_full = k_exp.reshape(B, Hq, Lk, D)
            v_full = v_exp.reshape(B, Hq, Lk, Dv)
        scores = gpu_pointwise_unary(gpu_matmul(q_t, k_full.transpose(-2, -1), out_dtype=_f32), 16, sm_scale, 0.0)
        if is_causal:
            shift = Lk - Lq if Lk >= Lq else 0
            q_i = np.arange(Lq)[:, None] + shift
            k_i = np.arange(Lk)[None, :]
            cm = Tensor(np.where(k_i <= q_i, 0.0, -1e38).astype(np.float32), device="gpu")
            scores = gpu_pointwise_binary(scores, cm, 0)
        if attn_mask is not None:
            if attn_mask._dtype_desc.name == "bool":
                neg_inf = Tensor(np.array([-1e38], dtype=np.float32), device="gpu")
                scores = gpu_where(attn_mask, scores, neg_inf)
            else:
                scores = gpu_pointwise_binary(scores, attn_mask, 0, out_dtype=_f32)
        m_row = gpu_reduce_axis(scores, -1, 2, keepdim=True)
        shifted = gpu_pointwise_binary(scores, m_row, 1)
        exps = gpu_pointwise_unary(shifted, 3, 0.0, 0.0)
        l_row = gpu_reduce_axis(exps, -1, 0, keepdim=True)
        probs = gpu_pointwise_binary(exps, l_row, 3)
        out = gpu_matmul(probs, v_full, out_dtype=target_dt)
        lse = gpu_pointwise_binary(m_row.squeeze(-1), gpu_pointwise_unary(l_row.squeeze(-1), 4, 0.0, 0.0), 0)
        return out, lse

    q_in, dt_q, q_tmp = _tensor_amp_gpu(q_t)
    k_in, dt_k, k_tmp = _tensor_amp_gpu(k_t)
    v_in, dt_v, v_tmp = _tensor_amp_gpu(v_t)
    m_in, m_mode, dt_m, m_tmp, (msb, msh, msq, msk) = _prepare_flash_mask_4d(attn_mask, B, Hq, Lq, Lk)

    d_cap, t_d, br, _, bc = _flash_tile_config(max_d)
    use_shuf = _can_use_sub_row_shuffle(t_d)
    q_tiles = max(1, (Lq + br - 1) // br)
    groups = _workgroups(B * Hq * q_tiles)
    gx = groups[0]

    total_o = B * Hq * Lq * Dv
    o_raw, dt_o = _alloc_amp_output(total_o, target_dt)
    even_dv = (Dv & 1) == 0
    if dt_o != 0 and not even_dv:
        o_raw.zero()
    lse_buf = compute.Buffer._empty(shape=max(1, B * Hq * Lq), dtype=np.float32, device="gpu")

    qv, cq = _as_u32_word_view(q_in._data)
    kv, ck = _as_u32_word_view(k_in._data)
    vv, cv = _as_u32_word_view(v_in._data)
    ov, co = _as_u32_word_view(o_raw)
    if m_in is not None:
        mv, cm = _as_u32_word_view(m_in._data)
    else:
        mv, cm = qv, False

    writes = ("O_buf", "LSE_buf") if (dt_o == 0 or even_dv) else ("LSE_buf",)
    kern = _get_cached_kernel(
        ("flash_fwd_v2", d_cap, t_d, bc, dt_q, dt_k, dt_v, dt_o, dt_m, even_dv, use_shuf),
        f"flash_fwd_d{d_cap}_bc{bc}_q{dt_q}k{dt_k}v{dt_v}o{dt_o}_s{int(use_shuf)}",
        _build_slang_flash_fwd(
            d_cap,
            t_d,
            bc,
            dt_q=dt_q,
            dt_k=dt_k,
            dt_v=dt_v,
            dt_o=dt_o,
            dt_m=dt_m,
            even_dv=even_dv,
            use_shuffle=use_shuf,
        ),
        complete_writes=writes,
    )
    pc_bytes = _pack_push_meta(
        (
            B,
            Hq,
            Hkv,
            Lq,
            Lk,
            D,
            Dv,
            1 if is_causal else 0,
            m_mode,
            _float_bits_i32(sm_scale),
            q_tiles,
            gx,
            msb,
            msh,
            msq,
            msk,
        ),
        4,
    )
    try:
        _launch_push(kern, (qv, kv, vv, mv, ov, lse_buf), groups, push_constants=pc_bytes)
    finally:
        if cq:
            qv._close(flush=False)
        if ck:
            kv._close(flush=False)
        if cv:
            vv._close(flush=False)
        if co:
            ov._close(flush=False)
        if cm:
            mv._close(flush=False)
        if q_tmp:
            q_in._data._close(flush=False)
        if k_tmp:
            k_in._data._close(flush=False)
        if v_tmp:
            v_in._data._close(flush=False)
        if m_tmp and m_in is not None:
            m_in._data._close(flush=False)

    out_t = _wrap_amp_output(o_raw, (B, Hq, Lq, Dv), dt_o, target_dt)
    lse_t = Tensor._from_buffer(lse_buf, (B, Hq, Lq), dtype_desc=_f32)
    lse_buf._close(flush=False)
    return out_t, lse_t


@_wrap_reentrant_gpu_op
def gpu_flash_attention_bwd(
    do_t: Any,
    q_t: Any,
    k_t: Any,
    v_t: Any,
    o_t: Any,
    lse_t: Any,
    *,
    attn_mask: Any = None,
    is_causal: bool = False,
    sm_scale: float,
    need_dq: bool = True,
    need_dk: bool = True,
    need_dv: bool = True,
):
    """Execute cooperative 128-thread FlashAttention-2 backward (<=8 SSBOs, in-kernel GQA, native FP16/BF16/FP32 IO)."""
    from ._tensor import Tensor

    B, Hq, Lq, D = q_t.shape
    _, Hkv, Lk, _ = k_t.shape
    _, _, _, Dv = v_t.shape
    if B * Hq * Lq == 0 or Lk == 0:
        dq = Tensor.zeros(q_t.shape, dtype=q_t._dtype_desc, device="gpu") if need_dq else None
        dk = Tensor.zeros(k_t.shape, dtype=k_t._dtype_desc, device="gpu") if need_dk else None
        dv = Tensor.zeros(v_t.shape, dtype=v_t._dtype_desc, device="gpu") if need_dv else None
        return dq, dk, dv

    q_in, dt_q, q_tmp = _tensor_amp_gpu(q_t)
    k_in, dt_k, k_tmp = _tensor_amp_gpu(k_t)
    v_in, dt_v, v_tmp = _tensor_amp_gpu(v_t)
    o_in, dt_o, o_tmp = _tensor_amp_gpu(o_t)
    do_in, dt_do, do_tmp = _tensor_amp_gpu(do_t)
    lse_f32, lse_tmp = _tensor_f32_gpu(lse_t)
    m_in, m_mode, dt_m, m_tmp, (msb, msh, msq, msk) = _prepare_flash_mask_4d(attn_mask, B, Hq, Lq, Lk)

    total_q_rows = max(1, B * Hq * Lq)
    # Single packed (2, B, Hq, Lq) stats slab buffer holding both LSE and D_vec (1 SSBO instead of 2).
    stats_slab = alloc_gpu_f32_slab(2 * total_q_rows)
    stats_view, close_stats = _as_f32_word_view(stats_slab, 2 * total_q_rows)

    ov, co = _as_u32_word_view(o_in._data)
    dov, cdo = _as_u32_word_view(do_in._data)
    lsev, clse = _as_f32_word_view(lse_f32._data, total_q_rows)

    use_shuf16 = _can_use_sub_row_shuffle(16)
    delta_groups = _workgroups(max(1, (total_q_rows + 15) // 16))
    delta_kern = _get_cached_kernel(
        ("flash_delta_v2", dt_o, dt_do, use_shuf16),
        f"flash_delta_o{dt_o}do{dt_do}_s{int(use_shuf16)}",
        _build_slang_flash_delta(dt_o=dt_o, dt_do=dt_do, use_shuffle=use_shuf16),
        complete_writes=("stats_out",),
    )
    delta_pc = _pack_push_meta((total_q_rows, Dv, delta_groups[0], 0), 1)

    d_cap, t_d, br, _, bc = _flash_tile_config(max(D, Dv))
    use_shuf = _can_use_sub_row_shuffle(t_d)
    even_d = (D & 1) == 0
    even_dv = (Dv & 1) == 0

    qv, cq = _as_u32_word_view(q_in._data)
    kv, ck = _as_u32_word_view(k_in._data)
    vv, cv = _as_u32_word_view(v_in._data)
    mv, cm = (_as_u32_word_view(m_in._data) if m_in is not None else (qv, False))

    dq_out = dk_out = dv_out = None
    try:
        _launch_push(delta_kern, (ov, dov, lsev, stats_view), delta_groups, push_constants=delta_pc)

        if need_dq:
            q_tiles = max(1, (Lq + br - 1) // br)
            groups_q = _workgroups(B * Hq * q_tiles)
            dq_raw, dt_dq = _alloc_amp_output(B * Hq * Lq * D, q_t._dtype_desc)
            if dt_dq != 0 and not even_d:
                dq_raw.zero()
            dqv, cdq = _as_u32_word_view(dq_raw)
            dq_writes = ("dQ_buf",) if (dt_dq == 0 or even_d) else ()
            dq_kern = _get_cached_kernel(
                ("flash_bwd_dq_v2", d_cap, t_d, bc, dt_dq, dt_k, dt_v, dt_do, dt_m, even_d, use_shuf),
                f"flash_bwd_dq_d{d_cap}_bc{bc}_q{dt_dq}k{dt_k}v{dt_v}do{dt_do}_s{int(use_shuf)}",
                _build_slang_flash_bwd_dq(
                    d_cap,
                    t_d,
                    bc,
                    dt_q=dt_dq,
                    dt_k=dt_k,
                    dt_v=dt_v,
                    dt_do=dt_do,
                    dt_m=dt_m,
                    even_d=even_d,
                    use_shuffle=use_shuf,
                ),
                complete_writes=dq_writes,
            )
            pc_q = _pack_push_meta(
                (B, Hq, Hkv, Lq, Lk, D, Dv, 1 if is_causal else 0, m_mode, _float_bits_i32(sm_scale), q_tiles, groups_q[0], msb, msh, msq, msk),
                4,
            )
            try:
                _launch_push(dq_kern, (qv, kv, vv, dov, stats_view, mv, dqv), groups_q, push_constants=pc_q)
            finally:
                if cdq:
                    dqv._close(flush=False)
            dq_out = _wrap_amp_output(dq_raw, (B, Hq, Lq, D), dt_dq, q_t._dtype_desc)

        if need_dk or need_dv:
            kv_tiles = max(1, (Lk + br - 1) // br)
            groups_kv = _workgroups(B * Hkv * kv_tiles)
            if need_dk:
                dk_raw, dt_dk = _alloc_amp_output(B * Hkv * Lk * D, k_t._dtype_desc)
                dk_slab = None
            else:
                dk_slab = alloc_gpu_f32_slab(max(1, B * Hkv * Lk * D))
                dk_raw, dt_dk = dk_slab, 0
            if need_dv:
                dv_raw, dt_dv = _alloc_amp_output(B * Hkv * Lk * Dv, v_t._dtype_desc)
                dv_slab = None
            else:
                dv_slab = alloc_gpu_f32_slab(max(1, B * Hkv * Lk * Dv))
                dv_raw, dt_dv = dv_slab, 0
            if dt_dk != 0 and not even_d:
                dk_raw.zero()
            if dt_dv != 0 and not even_dv:
                dv_raw.zero()
            dkv, cdk = _as_u32_word_view(dk_raw)
            dvv, cdv = _as_u32_word_view(dv_raw)
            dkv_writes: list[str] = []
            if dt_dk == 0 or even_d:
                dkv_writes.append("dK_buf")
            if dt_dv == 0 or even_dv:
                dkv_writes.append("dV_buf")
            dkv_kern = _get_cached_kernel(
                ("flash_bwd_dkv_v2", d_cap, t_d, bc, dt_q, dt_dk, dt_dv, dt_do, dt_m, even_d, even_dv, use_shuf),
                f"flash_bwd_dkv_d{d_cap}_bc{bc}_q{dt_q}k{dt_dk}v{dt_dv}do{dt_do}_s{int(use_shuf)}",
                _build_slang_flash_bwd_dkv(
                    d_cap,
                    t_d,
                    bc,
                    dt_q=dt_q,
                    dt_k=dt_dk,
                    dt_v=dt_dv,
                    dt_do=dt_do,
                    dt_m=dt_m,
                    even_d=even_d,
                    even_dv=even_dv,
                    use_shuffle=use_shuf,
                ),
                complete_writes=tuple(dkv_writes),
            )
            pc_kv = _pack_push_meta(
                (B, Hq, Hkv, Lq, Lk, D, Dv, 1 if is_causal else 0, m_mode, _float_bits_i32(sm_scale), kv_tiles, groups_kv[0], msb, msh, msq, msk),
                4,
            )
            try:
                _launch_push(dkv_kern, (qv, kv, vv, dov, stats_view, mv, dkv, dvv), groups_kv, push_constants=pc_kv)
            finally:
                if cdk:
                    dkv._close(flush=False)
                if cdv:
                    dvv._close(flush=False)
                recycle_gpu_slab(dk_slab)
                recycle_gpu_slab(dv_slab)
            if need_dk:
                dk_out = _wrap_amp_output(dk_raw, (B, Hkv, Lk, D), dt_dk, k_t._dtype_desc)
            if need_dv:
                dv_out = _wrap_amp_output(dv_raw, (B, Hkv, Lk, Dv), dt_dv, v_t._dtype_desc)
    finally:
        if close_stats:
            stats_view._close(flush=False)
        recycle_gpu_slab(stats_slab)
        if co:
            ov._close(flush=False)
        if cdo:
            dov._close(flush=False)
        if clse:
            lsev._close(flush=False)
        if cq:
            qv._close(flush=False)
        if ck:
            kv._close(flush=False)
        if cv:
            vv._close(flush=False)
        if cm:
            mv._close(flush=False)
        if q_tmp:
            q_in._data._close(flush=False)
        if k_tmp:
            k_in._data._close(flush=False)
        if v_tmp:
            v_in._data._close(flush=False)
        if o_tmp:
            o_in._data._close(flush=False)
        if do_tmp:
            do_in._data._close(flush=False)
        if lse_tmp:
            lse_f32._data._close(flush=False)
        if m_tmp and m_in is not None:
            m_in._data._close(flush=False)

    return dq_out, dk_out, dv_out


def _build_slang_rope(dt_x: int = 0, dt_cs: int = 0, dt_out: int = 0) -> str:
    out_t = "float" if dt_out == 0 else "uint"
    eval_fn = f"""
float rope_elem(uint idx, uint D, uint cs_elems, float inv_sign)
{{
    uint half_d = D >> 1u;
    uint d = idx % D;
    uint row_base = idx - d;
    uint pair_d = (d < half_d) ? (d + half_d) : (d - half_d);
    float px = tio_load(X, row_base + pair_d, {dt_x});
    float rot_x = (d < half_d) ? -px : px;
    uint cs_idx = idx % cs_elems;
    float c = tio_load(cos_buf, cs_idx, {dt_cs});
    float s = tio_load(sin_buf, cs_idx, {dt_cs}) * inv_sign;
    return fma(tio_load(X, idx, {dt_x}), c, rot_x * s);
}}
"""
    if dt_out == 0:
        body = """
    uint idx = tid.x + tid.y * meta_u(5u) * 256u;
    uint numel = meta_u(0u);
    if (idx >= numel) return;
    Y[idx] = rope_elem(idx, meta_u(2u), meta_u(3u), float(meta_i(4u)));
"""
    else:
        body = f"""
    uint w_idx = tid.x + tid.y * meta_u(5u) * 256u;
    uint numel = meta_u(0u);
    uint idx0 = w_idx * 2u;
    if (idx0 >= numel) return;
    uint D = meta_u(2u);
    uint cs_elems = meta_u(3u);
    float inv_sign = float(meta_i(4u));
    float y0 = rope_elem(idx0, D, cs_elems, inv_sign);
    float y1 = (idx0 + 1u < numel) ? rope_elem(idx0 + 1u, D, cs_elems, inv_sign) : 0.0f;
    Y[w_idx] = tio_pack_pair(y0, y1, {dt_out});
"""
    return (
        _slang_push_meta_decl(2)
        + _SLANG_TENSOR_IO
        + f"""
[[vk::binding(0, 0)]] StructuredBuffer<uint> X;
[[vk::binding(1, 0)]] StructuredBuffer<uint> cos_buf;
[[vk::binding(2, 0)]] StructuredBuffer<uint> sin_buf;
[[vk::binding(3, 0)]] RWStructuredBuffer<{out_t}> Y;
{eval_fn}
[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{{
{body}
}}
"""
    )


_SLANG_ROPE = _build_slang_rope(0, 0, 0)


@_wrap_reentrant_gpu_op
def gpu_rope(x: Any, cos_t: Any, sin_t: Any, *, inverse: bool = False):
    x_in, dt_x, x_tmp = _tensor_amp_gpu(x)
    c_in, dt_c, c_tmp = _tensor_amp_gpu(cos_t)
    s_in, dt_s, s_tmp = _tensor_amp_gpu(sin_t)
    if dt_c != dt_s:
        if c_tmp:
            c_in._data._close(flush=False)
        if s_tmp:
            s_in._data._close(flush=False)
        c_in, c_tmp = _tensor_f32_gpu(cos_t)
        s_in, s_tmp = _tensor_f32_gpu(sin_t)
        dt_c = dt_s = 0
    numel = x_in.numel()
    if numel == 0:
        if x_tmp:
            x_in._data._close(flush=False)
        if c_tmp:
            c_in._data._close(flush=False)
        if s_tmp:
            s_in._data._close(flush=False)
        return x.clone()

    target_dt = x._dtype_desc if x._dtype_desc.is_floating_point else _f32
    out_raw, dt_out = _alloc_amp_output(numel, target_dt)
    threads = numel if dt_out == 0 else ((numel + 1) // 2)
    groups = _workgroups_threads(threads, 256)

    xv, cx = _as_u32_word_view(x_in._data)
    cv, cc = _as_u32_word_view(c_in._data)
    sv, cs = _as_u32_word_view(s_in._data)
    yv, cy = (_as_f32_word_view(out_raw, numel) if dt_out == 0 else _as_u32_word_view(out_raw))

    L = x_in.shape[-2] if x_in.ndim >= 2 else 1
    D = x_in.shape[-1]
    pc_bytes = _pack_push_meta((numel, L, D, max(1, c_in.numel()), -1 if inverse else 1, groups[0], 0, 0), 2)
    kern = _get_cached_kernel(
        ("rope_v2", dt_x, dt_c, dt_out),
        f"rope_x{dt_x}c{dt_c}o{dt_out}",
        _build_slang_rope(dt_x, dt_c, dt_out),
        complete_writes=("Y",),
    )
    try:
        _launch_push(kern, (xv, cv, sv, yv), groups, push_constants=pc_bytes)
    finally:
        if cx:
            xv._close(flush=False)
        if cc:
            cv._close(flush=False)
        if cs:
            sv._close(flush=False)
        if cy:
            yv._close(flush=False)
        if x_tmp:
            x_in._data._close(flush=False)
        if c_tmp:
            c_in._data._close(flush=False)
        if s_tmp:
            s_in._data._close(flush=False)
    return _wrap_amp_output(out_raw, x.shape, dt_out, target_dt)
