"""GPU embedding lookup and gradient accumulation on shared Slang kernels."""

from __future__ import annotations

from typing import Any

import numpy as np

from infernux import compute

from ._gpu_indexing import gpu_normalize_indices
from ._gpu_runtime import (
    _atomic_f32_target_view,
    _cas_atomic_add_f32_slang,
    _get_atomic_f32_kernel,
    _get_cached_kernel,
    _has_hw_f32_atomic_add,
    _resolve_static_kernel,
    _tensor_f32_gpu,
    _workgroups_threads,
    _wrap_f32_gpu_output,
    _wrap_reentrant_gpu_op,
)
from ._gpu_slang import builtin_slang
from ._gpu_tensor_kernels import (
    _as_f32_word_view,
    _as_u32_word_view,
    _launch_push,
    _pack_push_meta,
    _slang_push_meta_decl,
)
from .dtypes import DType


_EMBEDDING_STATIC_META = """
import inx_specialization;

uint meta_u(uint slot)
{
    const uint values[6] = { uint(EMB_TOTAL), uint(EMB_ROWS), uint(EMB_DIM),
                             uint(EMB_PADDING), uint(EMB_GROUPS_X), uint(EMB_INDEX_WORDS) };
    return values[slot];
}
"""


_EMBEDDING_BODY = builtin_slang("embedding")


def _embedding_source(*, backward: bool, static: bool) -> str:
    body = _EMBEDDING_BODY
    if backward:
        body = body.replace("// INX_EMBEDDING_ATOMIC", _cas_atomic_add_f32_slang("grad_w"))
    meta = _EMBEDDING_STATIC_META if static else _slang_push_meta_decl(2)
    return f"#define INX_EMBEDDING_GRADIENT {int(backward)}\n" + meta + body


_SLANG_EMBEDDING_FWD = _embedding_source(backward=False, static=False)


_SLANG_EMBEDDING_BWD = _embedding_source(backward=True, static=False)


def build_static_embedding_op(
    indices, values, output, *,
    tokens: int, rows: int, dim: int, padding: int, index_dtype: str, backward: bool,
    program_source=None,
):
    words = 2 if index_dtype == "int64" else 1
    total = tokens * dim
    if max(total, rows * dim) > 2**31 - 1 or tokens * words > 2**30:
        raise ValueError("static embedding exceeds the addressable element count")
    groups = _workgroups_threads(total, 256)
    constants = {
        "EMB_TOTAL": total,
        "EMB_ROWS": rows,
        "EMB_DIM": dim,
        "EMB_PADDING": padding if 0 <= padding < rows else -1,
        "EMB_GROUPS_X": groups[0],
        "EMB_INDEX_WORDS": words,
    }
    name = "static_embedding_dw" if backward else "static_embedding_fwd"
    kern = _resolve_static_kernel(
        (name, *sorted(constants.items())), name,
        _embedding_source(backward=backward, static=True),
        constants=constants, complete_writes=() if backward else ("out_buf",),
        program_source=program_source,
        work_read_indices=(0, 1, 2) if backward else (0, 1),
        work_write_indices=(2,),
    )
    if kern is None:
        return None
    storage = _as_u32_word_view(output)[0] if backward else output
    return kern, (indices, values, storage, *groups)


@_wrap_reentrant_gpu_op
def gpu_embedding_fwd(indices: Any, weight: Any, padding_idx: int | None):
    idx_i32 = gpu_normalize_indices(indices, weight.shape[0], allow_negative=False)
    wf, w_tmp = _tensor_f32_gpu(weight)
    num_emb, emb_dim = wf.shape
    n_tok = idx_i32.numel()
    total = n_tok * emb_dim
    out_shape = (*indices.shape, emb_dim)
    if total == 0:
        if w_tmp:
            wf._data._close(flush=False)
        from ._tensor import Tensor

        return Tensor.zeros(out_shape, dtype=weight._dtype_desc, device="gpu"), idx_i32
    out_buf = compute.Buffer._empty(shape=max(1, total), dtype=np.float32, device="gpu")
    wv, cw = _as_f32_word_view(wf._data, max(1, wf.numel()))
    pad = -1 if padding_idx is None else int(padding_idx)
    groups = _workgroups_threads(total, 256)
    pc_bytes = _pack_push_meta((total, num_emb, emb_dim, pad, groups[0], 1, 0, 0), 2)
    kern = _get_cached_kernel(
        ("emb_fwd_pc",), "emb_fwd_pc", _SLANG_EMBEDDING_FWD, complete_writes=("out_buf",)
    )
    try:
        _launch_push(kern, (idx_i32._data, wv, out_buf), groups, push_constants=pc_bytes)
    finally:
        if cw:
            wv._close(flush=False)
        if w_tmp:
            wf._data._close(flush=False)
    return _wrap_f32_gpu_output(out_buf, out_shape, weight._dtype_desc), idx_i32


@_wrap_reentrant_gpu_op
def gpu_embedding_bwd(idx_i32: Any, grad_out: Any, num_emb: int, emb_dim: int, padding_idx: int | None, out_dt: DType):
    gf, g_tmp = _tensor_f32_gpu(grad_out)
    total = idx_i32.numel() * emb_dim
    dw_buf = compute.Buffer._empty(shape=max(1, num_emb * emb_dim), dtype=np.float32, device="gpu")
    dw_buf.zero()
    if total > 0:
        gv, cg = _as_f32_word_view(gf._data, total)
        hw_f32 = _has_hw_f32_atomic_add()
        dw_view, cdw = _atomic_f32_target_view(dw_buf, hw_f32)
        pad = -1 if padding_idx is None else int(padding_idx)
        groups = _workgroups_threads(total, 256)
        pc_bytes = _pack_push_meta((total, num_emb, emb_dim, pad, groups[0], 1, 0, 0), 2)
        kern = _get_atomic_f32_kernel(
            ("emb_bwd_pc",),
            "emb_bwd_pc",
            _SLANG_EMBEDDING_BWD,
            "grad_w",
            hw_f32_atomic=hw_f32,
        )
        try:
            _launch_push(kern, (idx_i32._data, gv, dw_view), groups, push_constants=pc_bytes)
        finally:
            if cg:
                gv._close(flush=False)
            if cdw:
                dw_view._close(flush=False)
    if g_tmp:
        gf._data._close(flush=False)
    return _wrap_f32_gpu_output(dw_buf, (num_emb, emb_dim), out_dt)
