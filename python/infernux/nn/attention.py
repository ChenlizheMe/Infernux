"""Tiled scaled dot-product attention and rotary position embeddings."""

from __future__ import annotations

import math

import numpy as np

from ._autograd_tape import attach_grad_fn
from ._tensor import Tensor
from .amp import get_autocast_dtype, is_autocast_enabled
from .dtypes import float32 as _f32


def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attn_mask: Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
    *,
    block_q: int = 64,
    block_kv: int = 64,
) -> Tensor:
    """Compute scaled dot-product attention with tiled or composed Tensor operators."""
    from ._plan import _Symbol, _capture

    if not 0.0 <= dropout_p <= 1.0:
        raise ValueError("attention dropout probability must be in [0, 1]")
    if isinstance(query, _Symbol) or _capture.get() is not None:
        from . import functional as F

        cap = query.capture if isinstance(query, _Symbol) else _capture.get()
        squeeze_head = len(query.shape) == 3
        q_s = F.unsqueeze(query, 1) if squeeze_head else query
        k_s = F.unsqueeze(key, 1) if len(key.shape) == 3 else key
        v_s = F.unsqueeze(value, 1) if len(value.shape) == 3 else value
        B, Hq, Lq, D = q_s.shape
        _, Hkv, Lk, _ = k_s.shape
        _, _, _, Dv = v_s.shape
        if Hq != Hkv:
            if not enable_gqa or Hq % Hkv != 0:
                raise ValueError(f"Query heads ({Hq}) must be a multiple of KV heads ({Hkv}) for GQA/MQA")
            gs = Hq // Hkv
            k_s = F.reshape(F.cat([F.unsqueeze(k_s, 2)] * gs, dim=2), (B, Hq, Lk, D))
            v_s = F.reshape(F.cat([F.unsqueeze(v_s, 2)] * gs, dim=2), (B, Hq, Lk, Dv))
        sm_scale = (1.0 / math.sqrt(D)) if scale is None else float(scale)
        bh = B * Hq
        q_3d = F.reshape(q_s, (bh, Lq, D))
        k_3d = F.reshape(k_s, (bh, Lk, D))
        v_3d = F.reshape(v_s, (bh, Lk, Dv))
        scores_3d = cap.matmul(q_3d, F.transpose(k_3d, 1, 2)) * sm_scale
        if attn_mask is None and dropout_p == 0.0:
            if is_causal:
                shift = Lk - Lq if Lk >= Lq else 0
                q_idx = np.arange(Lq)[:, None] + shift
                k_idx = np.arange(Lk)[None, :]
                c_mask = np.where(k_idx <= q_idx, 0.0, -1.0e30).astype(np.float32)
                scores_3d = scores_3d + F.reshape(cap.materialize(Tensor(c_mask, device=query.device)), (1, Lq, Lk))
            probs_3d = F.softmax(scores_3d, dim=-1)
            out_3d = cap.matmul(probs_3d, v_3d)
            out_s = F.reshape(out_3d, (B, Hq, Lq, Dv))
            return F.squeeze(out_s, 1) if squeeze_head else out_s

        scores = F.reshape(scores_3d, (B, Hq, Lq, Lk))
        if is_causal:
            shift = Lk - Lq if Lk >= Lq else 0
            q_idx = np.arange(Lq)[:, None] + shift
            k_idx = np.arange(Lk)[None, :]
            c_mask = np.where(k_idx <= q_idx, 0.0, -1.0e30).astype(np.float32)
            scores = scores + cap.materialize(Tensor(c_mask, device=query.device))
        if attn_mask is not None:
            if isinstance(attn_mask, _Symbol):
                if attn_mask.dtype == np.dtype(bool) or attn_mask.dtype.kind in ("i", "u"):
                    mask_sym = (1.0 - attn_mask.float()) * (-1.0e30)
                else:
                    mask_sym = attn_mask.float()
            else:
                if attn_mask._dtype_desc.name == "bool":
                    if attn_mask.device == "gpu":
                        from ._gpu_ops import gpu_where

                        mask_f32 = gpu_where(
                            attn_mask,
                            Tensor(0.0, dtype=_f32, device="gpu"),
                            Tensor(-1.0e30, dtype=_f32, device="gpu"),
                        )
                    else:
                        mask_f32 = Tensor(
                            np.where(attn_mask.numpy(), 0.0, -1.0e30).astype(np.float32),
                            dtype=_f32,
                            device="cpu",
                        )
                    mask_sym = cap.materialize(mask_f32)
                else:
                    mask_t = attn_mask.to(dtype=_f32) if attn_mask._dtype_desc.name != "float32" else attn_mask
                    mask_sym = cap.materialize(mask_t)
            scores = scores + mask_sym
        probs = F.softmax(scores, dim=-1)
        if dropout_p > 0.0:
            probs = F.dropout(probs, p=dropout_p, training=True)
        out_3d = cap.matmul(F.reshape(probs, (bh, Lq, Lk)), v_3d)
        out_s = F.reshape(out_3d, (B, Hq, Lq, Dv))
        return F.squeeze(out_s, 1) if squeeze_head else out_s

    squeeze_head = query.ndim == 3
    q_t = query.unsqueeze(1) if squeeze_head else query
    k_t = key.unsqueeze(1) if key.ndim == 3 else key
    v_t = value.unsqueeze(1) if value.ndim == 3 else value

    if q_t.ndim != 4 or k_t.ndim != 4 or v_t.ndim != 4:
        raise ValueError("scaled_dot_product_attention expects 3D (B, L, D) or 4D (B, H, L, D) tensors")
    B, Hq, Lq, D = q_t.shape
    Bk, Hkv, Lk, Dk = k_t.shape
    Bv, Hvv, Lv, Dv = v_t.shape
    if B != Bk or B != Bv or D != Dk or Lk != Lv or Hkv != Hvv:
        raise ValueError(f"Incompatible Q/K/V shapes: {q_t.shape}, {k_t.shape}, {v_t.shape}")
    if Hq != Hkv:
        if not enable_gqa or Hq % Hkv != 0:
            raise ValueError(f"Query heads ({Hq}) must be a multiple of KV heads ({Hkv}) for GQA/MQA")
    group_size = Hq // Hkv
    sm_scale = (1.0 / math.sqrt(D)) if scale is None else float(scale)

    out_dt = get_autocast_dtype() if (is_autocast_enabled() and query._dtype_desc.is_floating_point) else query._dtype_desc

    if dropout_p > 0.0:
        from . import functional as F

        if group_size > 1:
            k_t = F.cat([k_t.unsqueeze(2)] * group_size, dim=2).reshape((B, Hq, Lk, D))
            v_t = F.cat([v_t.unsqueeze(2)] * group_size, dim=2).reshape((B, Hq, Lk, Dv))
        scores = (q_t @ k_t.mT) * sm_scale
        if is_causal:
            shift = max(0, Lk - Lq)
            if scores.device == "gpu":
                from ._gpu_ops import gpu_pointwise_binary

                q_pos = F.cumsum(Tensor.ones((Lq, 1), dtype=_f32, device="gpu"), dim=0) + float(shift - 1)
                k_pos = F.cumsum(Tensor.ones((1, Lk), dtype=_f32, device="gpu"), dim=1) - 1.0
                allow_g = gpu_pointwise_binary(k_pos, q_pos, 9, out_dtype=scores._dtype_desc)
                excluded_c = Tensor(float("-inf"), dtype=scores.dtype, device="gpu")
                scores = F.where(allow_g.to(dtype="bool"), scores, excluded_c)
            else:
                allow = np.arange(Lk)[None, :] <= np.arange(Lq)[:, None] + shift
                scores = scores + Tensor(np.where(allow, 0.0, -np.inf), dtype=scores.dtype, device=scores.device)
        if attn_mask is not None:
            if attn_mask._dtype_desc.name == "bool":
                excluded = Tensor(float("-inf"), dtype=scores.dtype, device=scores.device)
                scores = F.where(attn_mask, scores, excluded)
            else:
                scores = scores + attn_mask
        # A finite shift makes every weight zero for an entirely masked row.
        row_max = F.amax(scores.detach(), dim=-1, keepdim=True)
        storage_dtype = scores._dtype_desc.numpy_dtype
        if storage_dtype.kind != "f":
            storage_dtype = np.float16
        floor = Tensor(np.finfo(storage_dtype).min, dtype=scores.dtype, device=scores.device)
        weights = F.exp(scores - F.maximum(row_max, floor))
        probs = weights / F.clamp(F.sum(weights, dim=-1, keepdim=True), min=1.0)
        out = (F.dropout(probs, p=dropout_p) @ v_t).to(dtype=out_dt)
        return out.squeeze(1) if squeeze_head else out

    if query.device == "gpu":
        from ._gpu_ops import gpu_flash_attention_bwd, gpu_flash_attention_fwd

        out_4d, lse_3d = gpu_flash_attention_fwd(
            q_t, k_t, v_t, attn_mask=attn_mask, is_causal=is_causal, sm_scale=sm_scale, out_dtype=out_dt
        )
        out = out_4d.squeeze(1) if squeeze_head else out_4d

        def _gpu_bwd(grad_out: Tensor) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
            do_4d = grad_out.unsqueeze(1) if squeeze_head else grad_out
            dq, dk, dv = gpu_flash_attention_bwd(
                do_4d,
                q_t,
                k_t,
                v_t,
                out_4d,
                lse_3d,
                attn_mask=attn_mask,
                is_causal=is_causal,
                sm_scale=sm_scale,
                need_dq=query.requires_grad,
                need_dk=key.requires_grad,
                need_dv=value.requires_grad,
            )
            if dq is not None and squeeze_head:
                dq = dq.squeeze(1)
            if dk is not None and key.ndim == 3:
                dk = dk.squeeze(1)
            if dv is not None and value.ndim == 3:
                dv = dv.squeeze(1)
            return dq, dk, dv

        return attach_grad_fn(out, (query, key, value), _gpu_bwd, name="flash_sdpa")

    # CPU tiled online-softmax execution
    q_np = q_t.numpy().astype(np.float32, copy=False)
    k_np = k_t.numpy().astype(np.float32, copy=False)
    v_np = v_t.numpy().astype(np.float32, copy=False)
    mask_np = None if attn_mask is None else attn_mask.numpy()

    out_np = np.zeros((B, Hq, Lq, Dv), dtype=np.float32)
    lse_np = np.full((B, Hq, Lq), -np.inf, dtype=np.float32)

    for q_start in range(0, Lq, block_q):
        q_end = min(Lq, q_start + block_q)
        br = q_end - q_start
        q_blk = q_np[:, :, q_start:q_end, :]

        m_i = np.full((B, Hq, br), -np.inf, dtype=np.float32)
        l_i = np.zeros((B, Hq, br), dtype=np.float32)
        acc_o = np.zeros((B, Hq, br, Dv), dtype=np.float32)

        causal_shift = Lk - Lq if Lk >= Lq else 0
        max_kv = min(Lk, q_end + causal_shift) if is_causal else Lk

        for kv_start in range(0, max_kv, block_kv):
            kv_end = min(max_kv, kv_start + block_kv)
            k_blk = k_np[:, :, kv_start:kv_end, :]
            v_blk = v_np[:, :, kv_start:kv_end, :]
            if group_size > 1:
                k_blk = np.repeat(k_blk, group_size, axis=1)
                v_blk = np.repeat(v_blk, group_size, axis=1)

            scores = np.matmul(q_blk, np.swapaxes(k_blk, -2, -1)) * sm_scale
            if is_causal:
                q_idx = np.arange(q_start, q_end)[:, None] + causal_shift
                k_idx = np.arange(kv_start, kv_end)[None, :]
                scores = np.where(k_idx <= q_idx, scores, -np.inf)

            if mask_np is not None:
                m_slice = mask_np[..., q_start:q_end, kv_start:kv_end]
                if m_slice.dtype == np.bool_:
                    scores = np.where(m_slice, scores, -np.inf)
                else:
                    scores = scores + m_slice.astype(np.float32)

            blk_max = np.max(scores, axis=-1)
            m_new = np.maximum(m_i, blk_max)
            safe_m_new = np.where(np.isfinite(m_new), m_new, 0.0)
            safe_m_old = np.where(np.isfinite(m_i), m_i, 0.0)
            alpha = np.where(np.isfinite(m_i), np.exp(safe_m_old - safe_m_new), 0.0)
            p_blk = np.where(np.isfinite(scores), np.exp(scores - safe_m_new[..., None]), 0.0)

            l_i = l_i * alpha + np.sum(p_blk, axis=-1)
            acc_o = acc_o * alpha[..., None] + np.matmul(p_blk, v_blk)
            m_i = m_new

        inv_l = np.where(l_i > 0.0, 1.0 / np.where(l_i > 0.0, l_i, 1.0), 0.0)
        out_np[:, :, q_start:q_end, :] = acc_o * inv_l[..., None]
        lse_np[:, :, q_start:q_end] = np.where(l_i > 0.0, m_i + np.log(np.maximum(l_i, 1e-38)), -np.inf)

    final_np = out_np[:, 0, :, :] if squeeze_head else out_np
    out = Tensor(final_np, dtype=out_dt, device="cpu")

    def _cpu_bwd(grad_out: Tensor) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        do_np = grad_out.numpy().astype(np.float32, copy=False)
        if squeeze_head:
            do_np = do_np[:, None, :, :]
        D_vec = np.sum(do_np * out_np, axis=-1)
        dq_np = np.zeros_like(q_np)
        dk_hq = np.zeros((B, Hq, Lk, D), dtype=np.float32)
        dv_hq = np.zeros((B, Hq, Lk, Dv), dtype=np.float32)

        causal_shift = Lk - Lq if Lk >= Lq else 0
        for kv_start in range(0, Lk, block_kv):
            kv_end = min(Lk, kv_start + block_kv)
            k_blk = k_np[:, :, kv_start:kv_end, :]
            v_blk = v_np[:, :, kv_start:kv_end, :]
            if group_size > 1:
                k_blk = np.repeat(k_blk, group_size, axis=1)
                v_blk = np.repeat(v_blk, group_size, axis=1)

            dk_blk = np.zeros_like(k_blk)
            dv_blk = np.zeros_like(v_blk)
            min_q = max(0, kv_start - causal_shift) if is_causal else 0

            for q_start in range(min_q, Lq, block_q):
                q_end = min(Lq, q_start + block_q)
                q_blk = q_np[:, :, q_start:q_end, :]
                do_blk = do_np[:, :, q_start:q_end, :]
                lse_blk = lse_np[:, :, q_start:q_end]
                d_blk = D_vec[:, :, q_start:q_end]

                scores = np.matmul(q_blk, np.swapaxes(k_blk, -2, -1)) * sm_scale
                if is_causal:
                    q_idx = np.arange(q_start, q_end)[:, None] + causal_shift
                    k_idx = np.arange(kv_start, kv_end)[None, :]
                    scores = np.where(k_idx <= q_idx, scores, -np.inf)
                if mask_np is not None:
                    m_slice = mask_np[..., q_start:q_end, kv_start:kv_end]
                    if m_slice.dtype == np.bool_:
                        scores = np.where(m_slice, scores, -np.inf)
                    else:
                        scores = scores + m_slice.astype(np.float32)

                safe_lse = np.where(np.isfinite(lse_blk), lse_blk, 0.0)
                p_blk = np.where(
                    np.isfinite(scores) & np.isfinite(lse_blk[..., None]),
                    np.exp(scores - safe_lse[..., None]),
                    0.0,
                )
                dv_blk += np.matmul(np.swapaxes(p_blk, -2, -1), do_blk)
                dp_blk = np.matmul(do_blk, np.swapaxes(v_blk, -2, -1))
                ds_blk = p_blk * (dp_blk - d_blk[..., None]) * sm_scale

                dq_np[:, :, q_start:q_end, :] += np.matmul(ds_blk, k_blk)
                dk_blk += np.matmul(np.swapaxes(ds_blk, -2, -1), q_blk)

            dk_hq[:, :, kv_start:kv_end, :] = dk_blk
            dv_hq[:, :, kv_start:kv_end, :] = dv_blk

        if group_size > 1:
            dk_np = dk_hq.reshape(B, Hkv, group_size, Lk, D).sum(axis=2)
            dv_np = dv_hq.reshape(B, Hkv, group_size, Lk, Dv).sum(axis=2)
        else:
            dk_np, dv_np = dk_hq, dv_hq

        if squeeze_head:
            dq_np = dq_np[:, 0, :, :]
        if key.ndim == 3:
            dk_np = dk_np[:, 0, :, :]
        if value.ndim == 3:
            dv_np = dv_np[:, 0, :, :]

        dq = Tensor(dq_np, dtype=query._dtype_desc, device="cpu") if query.requires_grad else None
        dk = Tensor(dk_np, dtype=key._dtype_desc, device="cpu") if key.requires_grad else None
        dv = Tensor(dv_np, dtype=value._dtype_desc, device="cpu") if value.requires_grad else None
        return dq, dk, dv

    return attach_grad_fn(out, (query, key, value), _cpu_bwd, name="flash_sdpa")


# 1D / 2D / 3D axial rotary position embeddings (RoPE)


def build_rope_cache(
    shape_or_len: int | tuple[int, ...],
    head_dim: int,
    *,
    base: float = 10000.0,
    device: str = "cpu",
) -> tuple[Tensor, Tensor]:
    """Build 1D ``(L,)``, 2D ``(H, W)``, or 3D ``(T, H, W)`` axial RoPE ``(cos, sin)`` caches."""
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError("RoPE head_dim must be a positive even integer")
    grid = (int(shape_or_len),) if isinstance(shape_or_len, int) else tuple(int(s) for s in shape_or_len)
    ndim_spatial = len(grid)
    if ndim_spatial not in (1, 2, 3):
        raise ValueError("build_rope_cache supports 1D (L,), 2D (H, W), or 3D (T, H, W) grids")

    half = head_dim // 2
    base_chunk = half // ndim_spatial
    chunks = [base_chunk] * ndim_spatial
    chunks[0] += half - sum(chunks)

    axes = [np.arange(s, dtype=np.float32) for s in grid]
    mesh = np.meshgrid(*axes, indexing="ij")
    flat_coords = [m.reshape(-1) for m in mesh]

    angles_parts: list[np.ndarray] = []
    for coord, pairs in zip(flat_coords, chunks):
        if pairs == 0:
            continue
        inv_freq = 1.0 / (base ** (np.arange(0, 2 * pairs, 2, dtype=np.float32) / float(2 * pairs)))
        angles_parts.append(np.outer(coord, inv_freq))

    angles = np.concatenate(angles_parts, axis=-1)
    full_angles = np.concatenate([angles, angles], axis=-1)
    return (
        Tensor(np.cos(full_angles).astype(np.float32), dtype=_f32, device=device),
        Tensor(np.sin(full_angles).astype(np.float32), dtype=_f32, device=device),
    )


def _rotate_half_np(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def apply_rotary_pos_emb(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply rotary position embedding ``x * cos + rotate_half(x) * sin`` with orthogonal inverse VJP."""
    from ._plan import _Symbol, _capture

    if isinstance(x, _Symbol) or _capture.get() is not None:
        from . import functional as F

        cap = x.capture if isinstance(x, _Symbol) else _capture.get()
        xs = cap.materialize(x)
        cs = cap.materialize(cos)
        ss = cap.materialize(sin)
        half = xs.shape[-1] // 2
        x1 = xs[..., :half]
        x2 = xs[..., half:]
        rot = F.cat([-x2, x1], dim=-1)
        return xs * cs + rot * ss

    if x.device == "gpu":
        from ._gpu_ops import gpu_rope

        out = gpu_rope(x, cos, sin, inverse=False)
        return attach_grad_fn(out, (x,), lambda g: (gpu_rope(g, cos, sin, inverse=True),), name="rope")

    x_np = x.numpy().astype(np.float32, copy=False)
    c_np = cos.numpy().astype(np.float32, copy=False)
    s_np = sin.numpy().astype(np.float32, copy=False)
    while c_np.ndim < x_np.ndim:
        c_np = c_np[None, ...]
        s_np = s_np[None, ...]
    out_np = x_np * c_np + _rotate_half_np(x_np) * s_np
    out = Tensor(out_np, dtype=x._dtype_desc, device="cpu")

    def _bwd(grad_out: Tensor) -> tuple[Tensor | None]:
        g_np = grad_out.numpy().astype(np.float32, copy=False)
        dx_np = g_np * c_np - _rotate_half_np(g_np) * s_np
        return (Tensor(dx_np, dtype=x._dtype_desc, device="cpu"),)

    return attach_grad_fn(out, (x,), _bwd, name="rope")
