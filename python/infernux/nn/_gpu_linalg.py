"""GPU matrix utilities and small batched decompositions."""

from __future__ import annotations

from typing import Any
import math

import numpy as np

from infernux import compute

from ._gpu_runtime import (
    _get_cached_kernel,
    _tensor_f32_gpu,
    _workgroups_threads,
    _wrap_f32_gpu_output,
    _wrap_reentrant_gpu_op,
)
from ._gpu_slang import builtin_slang
from ._gpu_tensor_kernels import (
    _as_f32_word_view,
    _launch_push,
    _pack_push_meta,
    _slang_push_meta_decl,
    alloc_gpu_f32_slab,
    alloc_gpu_slab,
    recycle_gpu_slab,
)
from .dtypes import DType


_SLANG_EYE = (
    _slang_push_meta_decl(1)
    + r"""
[[vk::binding(0, 0)]] RWStructuredBuffer<float> out_buf;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * meta_u(2u) * 256u;
    uint total = meta_u(0u);
    if (idx >= total) return;
    uint N = meta_u(1u);
    uint mat = idx % (N * N);
    uint r = mat / N;
    uint c = mat % N;
    out_buf[idx] = (r == c) ? 1.0f : 0.0f;
}
"""
)


@_wrap_reentrant_gpu_op
def gpu_eye_f32(n: int, batch_shape: tuple[int, ...], out_dtype: DType):
    from ._tensor import Tensor

    out_shape = (*batch_shape, int(n), int(n))
    total = math.prod(out_shape) if out_shape else 1
    if total == 0:
        return Tensor.zeros(out_shape, dtype=out_dtype, device="gpu")
    out_buf = compute.Buffer._empty(shape=max(1, total), dtype=np.float32, device="gpu")
    groups = _workgroups_threads(total, 256)
    pc = _pack_push_meta((total, int(n), groups[0], 0), 1)
    kern = _get_cached_kernel(("eye_f32_pc",), "eye_f32_pc", _SLANG_EYE, complete_writes=("out_buf",))
    _launch_push(kern, (out_buf,), groups, push_constants=pc)
    return _wrap_f32_gpu_output(out_buf, out_shape, out_dtype)


_SLANG_TRIL = (
    _slang_push_meta_decl(2)
    + builtin_slang("tril")
)


@_wrap_reentrant_gpu_op
def gpu_tril_f32(x: Any, diagonal: int = 0, *, half_diag: bool = False):
    from ._tensor import Tensor

    xf, x_tmp = _tensor_f32_gpu(x)
    total = int(xf.numel())
    if total == 0:
        if x_tmp:
            xf._data._close(flush=False)
        return Tensor.zeros(x.shape, dtype=x._dtype_desc, device="gpu")
    R, C = xf.shape[-2], xf.shape[-1]
    out_buf = compute.Buffer._empty(shape=max(1, total), dtype=np.float32, device="gpu")
    xv, cx = _as_f32_word_view(xf._data, max(1, total))
    groups = _workgroups_threads(total, 256)
    pc = _pack_push_meta((total, R, C, int(diagonal), 1 if half_diag else 0, groups[0], 0, 0), 2)
    kern = _get_cached_kernel(("tril_f32_pc",), "tril_f32_pc", _SLANG_TRIL, complete_writes=("Y",))
    try:
        _launch_push(kern, (xv, out_buf), groups, push_constants=pc)
    finally:
        if cx:
            xv._close(flush=False)
        if x_tmp:
            xf._data._close(flush=False)
    return _wrap_f32_gpu_output(out_buf, x.shape, x._dtype_desc)


_SLANG_DIAG_EXTRACT = (
    _slang_push_meta_decl(8)
    + builtin_slang("diag_extract")
)


@_wrap_reentrant_gpu_op
def gpu_diag_extract_f32(x: Any, dim1: int, dim2: int):
    from ._tensor import Tensor, _contiguous_strides

    rank = x.ndim
    a0, a1 = dim1 % rank, dim2 % rank
    if a0 == a1 or x.shape[a0] != x.shape[a1]:
        raise ValueError(f"gpu_diag_extract_f32 requires two distinct equal-sized axes, got {dim1}, {dim2} for {x.shape}")
    xf, x_tmp = _tensor_f32_gpu(x)
    in_strides = _contiguous_strides(xf.shape)
    rem_axes = [i for i in range(rank) if i not in (a0, a1)]
    out_shape = (*(xf.shape[i] for i in rem_axes), xf.shape[a0])
    rem_strides = [in_strides[i] for i in rem_axes] + [0]
    diag_stride = in_strides[a0] + in_strides[a1]
    out_ndim = len(out_shape)
    total = math.prod(out_shape) if out_shape else 1
    if total == 0:
        if x_tmp:
            xf._data._close(flush=False)
        return Tensor.zeros(out_shape, dtype=x._dtype_desc, device="gpu")
    if 4 + 2 * out_ndim > 32:
        if x_tmp:
            xf._data._close(flush=False)
        raise NotImplementedError("gpu_diag_extract_f32 supports up to 14 output dimensions")

    out_buf = compute.Buffer._empty(shape=max(1, total), dtype=np.float32, device="gpu")
    xv, cx = _as_f32_word_view(xf._data, max(1, xf.numel()))
    groups = _workgroups_threads(total, 256)
    pc = _pack_push_meta((total, out_ndim, diag_stride, groups[0], *out_shape, *rem_strides), 8)
    kern = _get_cached_kernel(("diag_extract_pc",), "diag_extract_pc", _SLANG_DIAG_EXTRACT, complete_writes=("Y",))
    try:
        _launch_push(kern, (xv, out_buf), groups, push_constants=pc)
    finally:
        if cx:
            xv._close(flush=False)
        if x_tmp:
            xf._data._close(flush=False)
    return _wrap_f32_gpu_output(out_buf, out_shape, x._dtype_desc)


_SLANG_CHOLESKY_F32 = (
    _slang_push_meta_decl(1)
    + builtin_slang("cholesky_f32")
)


@_wrap_reentrant_gpu_op
def gpu_cholesky_f32(A: Any, *, upper: bool = False):
    from ._tensor import Tensor

    if A.ndim < 2 or A.shape[-1] != A.shape[-2]:
        raise ValueError(f"cholesky requires square matrices (..., N, N), got {A.shape}")
    af, a_tmp = _tensor_f32_gpu(A)
    N = int(af.shape[-1])
    batch = max(1, af.numel() // max(1, N * N))
    if af.numel() == 0:
        if a_tmp:
            af._data._close(flush=False)
        return Tensor.zeros(A.shape, dtype=A._dtype_desc, device="gpu")

    out_buf = compute.Buffer._empty(shape=max(1, af.numel()), dtype=np.float32, device="gpu")
    flag_slab = alloc_gpu_slab(1, np.int32)
    flag_slab.zero()
    av, ca = _as_f32_word_view(af._data, max(1, af.numel()))
    fv, cf = (
        (flag_slab, False)
        if (flag_slab._dtype.scalar == np.dtype(np.int32) and flag_slab.element_count == 1 and len(flag_slab.shape) == 1)
        else (flag_slab.view(offset=0, count=1, shape=(1,)), True)
    )
    groups = _workgroups_threads(batch, 64)
    pc = _pack_push_meta((batch, N, 1 if upper else 0, groups[0]), 1)
    kern = _get_cached_kernel(
        ("cholesky_f32_pc",), "cholesky_f32_pc", _SLANG_CHOLESKY_F32, complete_writes=("L_out",)
    )
    bad = 0
    try:
        _launch_push(kern, (av, out_buf, fv), groups, push_constants=pc)
        bad = int(fv.get_data().numpy(copy=False).reshape(-1)[0])
    finally:
        if ca:
            av._close(flush=False)
        if cf:
            fv._close(flush=False)
        recycle_gpu_slab(flag_slab)
        if a_tmp:
            af._data._close(flush=False)
    if bad != 0:
        out_buf._close(flush=False)
        raise np.linalg.LinAlgError("Matrix is not positive definite")
    return _wrap_f32_gpu_output(out_buf, A.shape, A._dtype_desc)


_SLANG_LU_SOLVE_F32 = (
    _slang_push_meta_decl(2)
    + builtin_slang("lu_solve_f32")
)


@_wrap_reentrant_gpu_op
def gpu_lu_solve_f32(A: Any, B: Any):
    from ._tensor import Tensor

    if A.ndim < 2 or A.shape[-1] != A.shape[-2]:
        raise ValueError(f"linalg.solve requires square A (..., N, N), got {A.shape}")
    vec_rhs = B.ndim == A.ndim - 1
    b_mat = B.unsqueeze(-1) if vec_rhs else B
    if b_mat.shape[-2] != A.shape[-1]:
        raise ValueError(f"Incompatible shapes for linalg.solve: {A.shape} and {B.shape}")

    out_bshape = tuple(np.broadcast_shapes(A.shape[:-2], b_mat.shape[:-2]))
    N = int(A.shape[-1])
    nrhs = int(b_mat.shape[-1])
    batch = math.prod(out_bshape) if out_bshape else 1
    out_mat_shape = (*out_bshape, N, nrhs)
    final_shape = (*out_bshape, N) if vec_rhs else out_mat_shape
    target_dt = A._dtype_desc if A._dtype_desc.bit_width >= B._dtype_desc.bit_width else B._dtype_desc
    if batch * N * nrhs == 0:
        return Tensor.zeros(final_shape, dtype=target_dt, device="gpu")

    a_exp = A.expand(*out_bshape, N, N) if A.shape[:-2] not in (out_bshape, (), (1,) * len(A.shape[:-2])) else A
    b_exp = b_mat.expand(*out_bshape, N, nrhs) if b_mat.shape[:-2] not in (out_bshape, (), (1,) * len(b_mat.shape[:-2])) else b_mat

    af, a_tmp = _tensor_f32_gpu(a_exp)
    bf, b_tmp = _tensor_f32_gpu(b_exp)
    a_batches = max(1, af.numel() // max(1, N * N))
    b_batches = max(1, bf.numel() // max(1, N * nrhs))

    work_slab = alloc_gpu_f32_slab(max(1, batch * N * N))
    flag_slab = alloc_gpu_slab(1, np.int32)
    flag_slab.zero()
    out_buf = compute.Buffer._empty(shape=max(1, batch * N * nrhs), dtype=np.float32, device="gpu")

    av, ca = _as_f32_word_view(af._data, max(1, af.numel()))
    bv, cb = _as_f32_word_view(bf._data, max(1, bf.numel()))
    wv, cw = _as_f32_word_view(work_slab, max(1, batch * N * N))
    fv, cf = (
        (flag_slab, False)
        if (flag_slab._dtype.scalar == np.dtype(np.int32) and flag_slab.element_count == 1 and len(flag_slab.shape) == 1)
        else (flag_slab.view(offset=0, count=1, shape=(1,)), True)
    )
    groups = _workgroups_threads(batch, 64)
    pc = _pack_push_meta((batch, N, nrhs, a_batches, b_batches, groups[0], 0, 0), 2)
    kern = _get_cached_kernel(
        ("lu_solve_f32_pc",), "lu_solve_f32_pc", _SLANG_LU_SOLVE_F32, complete_writes=("LU_work", "X_out")
    )
    bad = 0
    try:
        _launch_push(kern, (av, bv, wv, out_buf, fv), groups, push_constants=pc)
        bad = int(fv.get_data().numpy(copy=False).reshape(-1)[0])
    finally:
        if ca:
            av._close(flush=False)
        if cb:
            bv._close(flush=False)
        if cw:
            wv._close(flush=False)
        if cf:
            fv._close(flush=False)
        recycle_gpu_slab(work_slab)
        recycle_gpu_slab(flag_slab)
        if a_tmp:
            af._data._close(flush=False)
        if b_tmp:
            bf._data._close(flush=False)

    if bad != 0:
        out_buf._close(flush=False)
        raise np.linalg.LinAlgError("Singular matrix in linalg.solve")
    return _wrap_f32_gpu_output(out_buf, final_shape, target_dt)


_SLANG_SVD_JACOBI_F32 = (
    _slang_push_meta_decl(2)
    + builtin_slang("svd_jacobi_f32")
)


@_wrap_reentrant_gpu_op
def gpu_svd_jacobi_f32(A: Any, *, full_matrices: bool = False):
    from ._tensor import Tensor

    if A.ndim < 2:
        raise ValueError("linalg.svd requires at least 2D input")
    M_orig, N_orig = int(A.shape[-2]), int(A.shape[-1])
    bshape = A.shape[:-2]
    k_min = min(M_orig, N_orig)
    target_dt = A._dtype_desc
    if A.numel() == 0:
        u_sh = (*bshape, M_orig, M_orig if full_matrices else k_min)
        s_sh = (*bshape, k_min)
        vh_sh = (*bshape, N_orig if full_matrices else k_min, N_orig)
        return (
            Tensor.zeros(u_sh, dtype=target_dt, device="gpu"),
            Tensor.zeros(s_sh, dtype=target_dt, device="gpu"),
            Tensor.zeros(vh_sh, dtype=target_dt, device="gpu"),
        )

    transposed = M_orig < N_orig
    work_in = A.detach().mT.contiguous() if transposed else A.detach()._contiguous_for_op()
    af, a_tmp = _tensor_f32_gpu(work_in)
    M, N = int(af.shape[-2]), int(af.shape[-1])  # Guaranteed M >= N
    batch = max(1, af.numel() // max(1, M * N))
    u_cols = M if full_matrices else N

    w_slab = alloc_gpu_f32_slab(max(1, batch * M * M))
    v_slab = alloc_gpu_f32_slab(max(1, batch * N * N))
    u_buf = compute.Buffer._empty(shape=max(1, batch * M * u_cols), dtype=np.float32, device="gpu")
    s_buf = compute.Buffer._empty(shape=max(1, batch * N), dtype=np.float32, device="gpu")
    vh_buf = compute.Buffer._empty(shape=max(1, batch * N * N), dtype=np.float32, device="gpu")

    av, ca = _as_f32_word_view(af._data, max(1, af.numel()))
    wv, cw = _as_f32_word_view(w_slab, max(1, batch * M * M))
    vv, cv = _as_f32_word_view(v_slab, max(1, batch * N * N))
    groups = _workgroups_threads(batch, 64)
    pc = _pack_push_meta((batch, M, N, 1 if full_matrices else 0, 0, groups[0], 0, 0), 2)
    kern = _get_cached_kernel(
        ("svd_jacobi_f32_pc",),
        "svd_jacobi_f32_pc",
        _SLANG_SVD_JACOBI_F32,
        complete_writes=("W_work", "V_work", "U_out", "S_out", "Vh_out"),
    )
    try:
        _launch_push(kern, (av, wv, vv, u_buf, s_buf, vh_buf), groups, push_constants=pc)
    finally:
        if ca:
            av._close(flush=False)
        if cw:
            wv._close(flush=False)
        if cv:
            vv._close(flush=False)
        recycle_gpu_slab(w_slab)
        recycle_gpu_slab(v_slab)
        if a_tmp:
            af._data._close(flush=False)
        if transposed:
            work_in._data._close(flush=False)

    u_t = _wrap_f32_gpu_output(u_buf, (*bshape, M, u_cols), target_dt)
    s_t = _wrap_f32_gpu_output(s_buf, (*bshape, N), target_dt)
    vh_t = _wrap_f32_gpu_output(vh_buf, (*bshape, N, N), target_dt)
    if transposed:
        # A^T = U_t S Vh_t => A = Vh_t^T S U_t^T
        u_final = vh_t.mT.contiguous()
        vh_final = u_t.mT.contiguous()
        u_t._data._close(flush=False)
        vh_t._data._close(flush=False)
        return u_final, s_t, vh_final
    return u_t, s_t, vh_t
