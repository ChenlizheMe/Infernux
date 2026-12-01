"""Portable ahead-of-time shader catalogue for GPU neural operators."""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_activations import _SLANG_SWIGLU_BWD, _SLANG_SWIGLU_FWD
from ._gpu_attention import _SLANG_ROPE
from ._gpu_convolution import _SLANG_COL2IM_ND, _SLANG_IM2COL_ND, _SLANG_POOL2D_BWD, _SLANG_POOL2D_FWD
from ._gpu_embedding import _SLANG_EMBEDDING_BWD, _SLANG_EMBEDDING_FWD
from ._gpu_fft import _SLANG_DFT_GENERAL, _SLANG_FFT_STOCKHAM_STAGE, _SLANG_HERMITIAN_EXPAND_C64
from ._gpu_flash import (
    _build_slang_flash_bwd_dkv,
    _build_slang_flash_bwd_dq,
    _build_slang_flash_delta,
    _build_slang_flash_fwd,
)
from ._gpu_gemm import _SLANG_SKINNY_GEMM, _SLANG_TILED_GEMM
from ._gpu_indexing import (
    _SLANG_AXIS_COPY,
    _SLANG_GATHER,
    _SLANG_SCAN_FIBER,
    _SLANG_SCATTER_ADD_ND,
    _SLANG_SORT_AXIS,
    _SLANG_STRIDED_SCATTER_ADD,
    _SLANG_STRIDED_SLICE_WRITE,
    _SLANG_VALIDATE_INDICES,
)
from ._gpu_norm import _build_norm_slang, _build_softmax_slang
from ._gpu_optimizer import (
    _build_slang_adam_step,
    _build_slang_sgd_step,
    _SLANG_ADAM_STEP,
    _SLANG_ADD_INPLACE,
    _SLANG_GRAD_UNSCALE,
    _SLANG_SGD_STEP,
)
from ._gpu_pointwise import (
    _SLANG_POINTWISE_BINARY,
    _SLANG_POINTWISE_UNARY,
    _SLANG_REDUCE_AXIS,
    _SLANG_UNARY_VJP,
    _SLANG_WHERE,
)
from ._gpu_sampling import (
    _SLANG_GRID_SAMPLE_2D_BWD,
    _SLANG_GRID_SAMPLE_2D_FWD,
    _SLANG_GRID_SAMPLE_3D_BWD,
    _SLANG_GRID_SAMPLE_3D_FWD,
)


def iter_nn_aot_slang_specs(include_backward: bool = False) -> tuple[tuple[str, str, str | None, tuple[Any, ...], tuple[str, ...]], ...]:
    """Yield self-contained 5-tuple AOT specs ``(name, src, domain, raw_params, complete_writes)`` for SPIR-V & WGSL pre-baking."""
    from infernux.math import vector2

    f32 = np.float32
    u32 = np.uint32
    i32 = np.int32

    fwd_specs: list[tuple[str, str, str | None, tuple[Any, ...], tuple[str, ...]]] = [
        ("tiled_gemm_d0_v0", _SLANG_TILED_GEMM, None, (u32, u32, u32, u32, 1, 1, 1), ("C",)),
        ("skinny_gemm_w0", _SLANG_SKINNY_GEMM, None, (u32, u32, u32, u32, 1, 1, 1), ("C",)),
        ("pw_unary_i0o0", _SLANG_POINTWISE_UNARY, None, (f32, f32, 1, 1, 1), ("Y",)),
        ("pw_binary_a0b0o0_l0", _SLANG_POINTWISE_BINARY, None, (f32, f32, f32, 1, 1, 1), ("out_buf",)),
        ("where_op_l0", _SLANG_WHERE, None, (f32, f32, f32, f32, 1, 1, 1), ("out_buf",)),
        ("reduce_axis_i0o0_w0", _SLANG_REDUCE_AXIS, None, (f32, f32, i32, 1, 1, 1), ("out_val", "out_idx")),
        ("softmax_fwd_i0o0_w0_p1", _build_softmax_slang(), None, (f32, f32, 1, 1, 1), ("Y",)),
        ("rms_norm_fwd_x0w0o0_wv0_e1", _build_norm_slang(), None, (u32, u32, f32, f32, 1, 1, 1), ("Y", "rstd_buf")),
        ("layer_norm_fwd_x0w0b0o0_wv0_e1", _build_norm_slang(centered=True), None, (u32, u32, u32, f32, f32, f32, 1, 1, 1), ("Y", "mean_buf", "rstd_buf")),
        ("swiglu_fwd_g0v0o0", _SLANG_SWIGLU_FWD, None, (u32, u32, f32, 1, 1, 1), ("out_buf",)),
        ("rope_x0c0o0", _SLANG_ROPE, None, (u32, u32, u32, f32, 1, 1, 1), ("Y",)),
        ("flash_fwd_d64_bc16_q0k0v0o0_s0", _build_slang_flash_fwd(64, 8, 16), None, (u32, u32, u32, u32, u32, f32, 1, 1, 1), ("O_buf", "LSE_buf")),
        ("flash_fwd_d128_bc8_q0k0v0o0_s0", _build_slang_flash_fwd(128, 16, 8), None, (u32, u32, u32, u32, u32, f32, 1, 1, 1), ("O_buf", "LSE_buf")),
        ("emb_fwd_pc", _SLANG_EMBEDDING_FWD, None, (i32, f32, f32, 1, 1, 1), ("out_buf",)),
        ("im2col_nd_pc", _SLANG_IM2COL_ND, None, (f32, f32, 1, 1, 1), ("cols",)),
        ("pool2d_fwd_i0o0_m1", _SLANG_POOL2D_FWD, None, (f32, f32, i32, 1, 1, 1), ("Y", "arg_idx")),
        ("axis_copy_s0d0", _SLANG_AXIS_COPY, None, (f32, f32, 1, 1, 1), ()),
        ("validate_indices_pc", _SLANG_VALIDATE_INDICES, None, (u32, i32, i32, 1, 1, 1), ("norm_idx",)),
        ("gather_io0_l0", _SLANG_GATHER, None, (f32, i32, f32, 1, 1, 1), ("out_buf",)),
        ("scan_fiber_g0x0o0", _SLANG_SCAN_FIBER, None, (f32, f32, f32, 1, 1, 1), ("out_buf",)),
        ("sort_axis_smem", _SLANG_SORT_AXIS, None, (f32, f32, i32, 1, 1, 1), ("out_val", "out_idx")),
        ("fft_stockham_pc", _SLANG_FFT_STOCKHAM_STAGE, None, (vector2, vector2, 1, 1, 1), ("dst",)),
        ("dft_general_pc", _SLANG_DFT_GENERAL, None, (vector2, vector2, 1, 1, 1), ("dst",)),
        ("hermitian_expand_pc", _SLANG_HERMITIAN_EXPAND_C64, None, (vector2, vector2, 1, 1, 1), ("full_spec",)),
        ("grid_sample_2d_fwd_pc", _SLANG_GRID_SAMPLE_2D_FWD, None, (f32, f32, f32, 1, 1, 1), ("out_buf",)),
        ("grid_sample_3d_fwd_pc", _SLANG_GRID_SAMPLE_3D_FWD, None, (f32, f32, f32, 1, 1, 1), ("out_buf",)),
    ]
    if include_backward:
        fwd_specs.extend(
            [
                ("softmax_bwd_y0dy0dx0_w0_p1", _build_softmax_slang(backward=True), None, (f32, f32, f32, 1, 1, 1), ("dX",)),
                ("unary_vjp_x0dy0dx0", _SLANG_UNARY_VJP, None, (u32, u32, f32, 1, 1, 1), ("dX",)),
                ("swiglu_bwd_g0v0dy0_dg0dv0_11", _SLANG_SWIGLU_BWD, None, (u32, u32, u32, f32, f32, 1, 1, 1), ("dGate", "dVal")),
                ("rms_norm_bwd_x0w0dy0dx0_wv0_e1", _build_norm_slang(backward=True), None, (u32, u32, u32, f32, f32, 1, 1, 1), ("dX",)),
                ("layer_norm_bwd_x0w0dy0dx0_wv0_e1", _build_norm_slang(centered=True, backward=True), None, (u32, u32, u32, f32, f32, f32, 1, 1, 1), ("dX",)),
                ("norm_dw_db_x0dy0_w0", _build_norm_slang(parameter_grad=True), None, (u32, u32, f32, f32, f32, f32, 1, 1, 1), ("dW", "dB")),
                ("flash_delta_o0do0_s0", _build_slang_flash_delta(dt_o=0, dt_do=0, use_shuffle=False), None, (u32, u32, f32, f32, 1, 1, 1), ("stats_out",)),
                ("flash_bwd_dq_d64_bc16_q0k0v0do0_s0", _build_slang_flash_bwd_dq(64, 8, 16), None, (u32, u32, u32, u32, f32, u32, u32, 1, 1, 1), ("dQ_buf",)),
                ("flash_bwd_dkv_d64_bc16_q0k0v0do0_s0", _build_slang_flash_bwd_dkv(64, 8, 16), None, (u32, u32, u32, u32, f32, u32, u32, u32, 1, 1, 1), ("dK_buf", "dV_buf")),
                ("emb_bwd_pc", _SLANG_EMBEDDING_BWD, None, (i32, f32, u32, 1, 1, 1), ()),
                ("col2im_nd_o0", _SLANG_COL2IM_ND, None, (f32, f32, 1, 1, 1), ("img",)),
                ("pool2d_bwd_dy0dx0", _SLANG_POOL2D_BWD, None, (f32, i32, f32, 1, 1, 1), ("dX",)),
                ("scatter_add_s0_l0", _SLANG_SCATTER_ADD_ND, None, (i32, f32, u32, 1, 1, 1), ()),
                ("grad_unscale_dt0", _SLANG_GRAD_UNSCALE, None, (f32, f32, i32, 1, 1, 1), ("G_out",)),
                ("add_inplace_d0s0", _SLANG_ADD_INPLACE, None, (f32, f32, 1, 1, 1), ()),
                ("sgd_step_w0g0_ip0_m1", _SLANG_SGD_STEP, None, (f32, f32, f32, f32, 1, 1, 1), ("W_out",)),
                ("sgd_step_w0g0_ip1_m1", _build_slang_sgd_step(0, 0, inplace_w=True, use_mom=True), None, (f32, f32, f32, 1, 1, 1), ()),
                ("adam_step_w0g0_ip0_ams0", _SLANG_ADAM_STEP, None, (f32, f32, f32, f32, f32, 1, 1, 1), ("W_out",)),
                ("adam_step_w0g0_ip1_ams0", _build_slang_adam_step(0, 0, inplace_w=True, amsgrad=False), None, (f32, f32, f32, f32, 1, 1, 1), ()),
                ("strided_scatter_add_s0_l0", _SLANG_STRIDED_SCATTER_ADD, None, (f32, u32, 1, 1, 1), ()),
                ("ssw_io0_l0", _SLANG_STRIDED_SLICE_WRITE, None, (f32, f32, 1, 1, 1), ()),
                ("grid_sample_2d_bwd_dg1", _SLANG_GRID_SAMPLE_2D_BWD, None, (f32, f32, f32, u32, f32, 1, 1, 1), ("dGrid",)),
                ("grid_sample_3d_bwd_dg1", _SLANG_GRID_SAMPLE_3D_BWD, None, (f32, f32, f32, u32, f32, 1, 1, 1), ("dGrid",)),
            ]
        )
    return tuple(fwd_specs)
