"""GPU complex Fourier transforms and Hermitian reconstruction."""

from __future__ import annotations

from typing import Any
import math

import numpy as np

from infernux import compute

from ._gpu_indexing import gpu_cat
from ._gpu_pointwise import gpu_pointwise_binary
from ._gpu_runtime import _get_cached_kernel, _tensor_f32_gpu, _workgroups_threads, _wrap_reentrant_gpu_op
from ._gpu_slang import builtin_slang
from ._gpu_tensor_kernels import (
    _alloc_target_gpu_buffer,
    _float_bits_i32,
    _launch_push,
    _pack_push_meta,
    _slang_push_meta_decl,
    alloc_gpu_f32_slab,
    recycle_gpu_slab,
)
from .dtypes import complex64 as _c64, float32 as _f32


def _as_f2_view(buf: Any, complex_count: int) -> tuple[Any, bool]:
    """Zero-copy view of a GPU ``complex64`` / ``float32`` buffer as flat ``vector2`` (`float2`)."""
    if not isinstance(buf, compute.Buffer):
        return buf, False
    if buf._dtype.name == "vector2" and len(buf.shape) == 1 and buf.element_count == complex_count:
        return buf, False
    viewed = object.__new__(compute.Buffer)
    viewed._configure((max(1, complex_count),), "vector2", "gpu")
    viewed._host = buf._host
    viewed._native = buf._native
    viewed._byte_offset = buf._byte_offset
    viewed._readonly = buf._readonly
    viewed._ownership = "borrowed"
    return viewed, True


def _fft_norm_factor(n: int, inverse: bool, norm: str) -> float:
    if n <= 0:
        return 1.0
    if norm == "backward":
        return (1.0 / float(n)) if inverse else 1.0
    if norm == "forward":
        return 1.0 if inverse else (1.0 / float(n))
    if norm == "ortho":
        return 1.0 / math.sqrt(float(n))
    raise ValueError(f"Unsupported FFT norm mode: {norm!r}")


_SLANG_FFT_STOCKHAM_STAGE = (
    _slang_push_meta_decl(2)
    + builtin_slang("fft_stockham_stage")
)


_SLANG_DFT_GENERAL = (
    _slang_push_meta_decl(2)
    + builtin_slang("fft_dft_general")
)


@_wrap_reentrant_gpu_op
def gpu_fft_c64(x: Any, n: int | None = None, dim: int = -1, *, inverse: bool = False, norm: str = "backward"):
    from ._tensor import Tensor
    from ._gpu_tensor_kernels import gpu_complex_from_real_or_imag

    rank = x.ndim
    if rank == 0:
        raise ValueError("FFT requires at least 1D input")
    ax = dim % rank
    cur_len = int(x.shape[ax])
    target_n = cur_len if n is None else int(n)
    if target_n <= 0:
        raise ValueError(f"Invalid FFT length {target_n}")

    # Convert real input to complex64 on GPU without host roundtrip
    tmp_tensors: list[Any] = []
    try:
        if x._dtype_desc.is_complex:
            cur = x._contiguous_for_op()
        else:
            xf, x_tmp = _tensor_f32_gpu(x)
            try:
                c_buf = gpu_complex_from_real_or_imag(xf._data, xf.numel(), imag=False)
                cur = Tensor._from_buffer(c_buf, xf.shape, dtype_desc=_c64)
                c_buf._close(flush=False)
                tmp_tensors.append(cur)
            finally:
                if x_tmp:
                    xf._data._close(flush=False)

        if target_n < cur_len:
            sl = [slice(None)] * rank
            sl[ax] = slice(0, target_n)
            cropped = cur[tuple(sl)].contiguous()
            tmp_tensors.append(cropped)
            cur = cropped
        elif target_n > cur_len:
            pad_shape = list(cur.shape)
            pad_shape[ax] = target_n - cur_len
            zeros_pad = Tensor.zeros(tuple(pad_shape), dtype=_c64, device="gpu")
            tmp_tensors.append(zeros_pad)
            padded = gpu_cat([cur, zeros_pad], ax)
            tmp_tensors.append(padded)
            cur = padded

        out_shape = cur.shape
        numel_c = int(cur.numel())
        if numel_c == 0:
            return Tensor.zeros(out_shape, dtype=_c64, device="gpu")

        scale = _fft_norm_factor(target_n, inverse, norm)
        sign_v = 1.0 if inverse else -1.0
        inner = math.prod(out_shape[ax + 1 :]) if ax + 1 < rank else 1

        if target_n == 1:
            if abs(scale - 1.0) < 1e-12:
                return cur.detach().clone()
            s_t = Tensor(np.array([scale], dtype=np.float32), dtype=_f32, device="gpu")
            try:
                return gpu_pointwise_binary(cur, s_t, 2)
            finally:
                s_t._data._close(flush=False)

        out_buf, _ = _alloc_target_gpu_buffer(numel_c, _c64)
        is_pow2 = (target_n & (target_n - 1)) == 0
        if is_pow2:
            stages = int(round(math.log2(target_n)))
            half_total = (numel_c // target_n) * (target_n // 2)
            groups = _workgroups_threads(half_total, 256)
            kern = _get_cached_kernel(
                ("fft_stockham_pc",), "fft_stockham_pc", _SLANG_FFT_STOCKHAM_STAGE, complete_writes=("dst",)
            )
            slab_ping = alloc_gpu_f32_slab(numel_c * 2) if stages > 1 else None
            in_v, cin = _as_f2_view(cur._data, numel_c)
            out_v, cout = _as_f2_view(out_buf, numel_c)
            ping_v, cping = (_as_f2_view(slab_ping, numel_c) if slab_ping is not None else (None, False))
            try:
                for st in range(stages):
                    m_val = 1 << (st + 1)
                    st_scale = scale if (st == stages - 1) else 1.0
                    # Choose src/dst so the final stage always lands in out_v
                    rem_after = (stages - 1) - st
                    if st == 0:
                        src_b = in_v
                        dst_b = out_v if (rem_after % 2 == 0) else ping_v
                    else:
                        prev_was_out = ((rem_after + 1) % 2 == 0)
                        src_b = out_v if prev_was_out else ping_v
                        dst_b = ping_v if prev_was_out else out_v
                    pc = _pack_push_meta(
                        (half_total, target_n, inner, m_val, _float_bits_i32(sign_v), _float_bits_i32(st_scale), groups[0], 0),
                        2,
                    )
                    _launch_push(kern, (src_b, dst_b), groups, push_constants=pc)
            finally:
                if cin:
                    in_v._close(flush=False)
                if cout:
                    out_v._close(flush=False)
                if cping and ping_v is not None:
                    ping_v._close(flush=False)
                recycle_gpu_slab(slab_ping)
        else:
            groups = _workgroups_threads(numel_c, 256)
            kern = _get_cached_kernel(("dft_general_pc",), "dft_general_pc", _SLANG_DFT_GENERAL, complete_writes=("dst",))
            in_v, cin = _as_f2_view(cur._data, numel_c)
            out_v, cout = _as_f2_view(out_buf, numel_c)
            pc = _pack_push_meta(
                (numel_c, target_n, inner, _float_bits_i32(sign_v), _float_bits_i32(scale), groups[0], 0, 0),
                2,
            )
            try:
                _launch_push(kern, (in_v, out_v), groups, push_constants=pc)
            finally:
                if cin:
                    in_v._close(flush=False)
                if cout:
                    out_v._close(flush=False)

        res = Tensor._from_buffer(out_buf, out_shape, dtype_desc=_c64)
        out_buf._close(flush=False)
        return res
    finally:
        for t in tmp_tensors:
            t._data._close(flush=False)


_SLANG_HERMITIAN_EXPAND_C64 = (
    _slang_push_meta_decl(2)
    + builtin_slang("fft_hermitian_expand")
)


@_wrap_reentrant_gpu_op
def gpu_hermitian_expand(half_spec: Any, out_len: int, axis: int):
    from ._tensor import Tensor

    hc = half_spec._contiguous_for_op()
    if not hc._dtype_desc.is_complex:
        hc = hc.to(dtype=_c64)
    rank = hc.ndim
    ax = axis % max(1, rank)
    k_bins = int(hc.shape[ax])
    out_shape = hc.shape[:ax] + (int(out_len),) + hc.shape[ax + 1 :]
    total = math.prod(out_shape) if out_shape else 1
    if total == 0:
        return Tensor.zeros(out_shape, dtype=_c64, device="gpu")

    inner = math.prod(hc.shape[ax + 1 :]) if ax + 1 < rank else 1
    out_buf, _ = _alloc_target_gpu_buffer(total, _c64)
    hv, ch = _as_f2_view(hc._data, max(1, hc.numel()))
    ov, co = _as_f2_view(out_buf, total)
    groups = _workgroups_threads(total, 256)
    pc = _pack_push_meta((total, k_bins, int(out_len), inner, groups[0], 0, 0, 0), 2)
    kern = _get_cached_kernel(
        ("hermitian_expand_pc",), "hermitian_expand_pc", _SLANG_HERMITIAN_EXPAND_C64, complete_writes=("full_spec",)
    )
    try:
        _launch_push(kern, (hv, ov), groups, push_constants=pc)
    finally:
        if ch:
            hv._close(flush=False)
        if co:
            ov._close(flush=False)
    res = Tensor._from_buffer(out_buf, out_shape, dtype_desc=_c64)
    out_buf._close(flush=False)
    return res
