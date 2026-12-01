"""GPU neural operators shared by eager, static Plan, and Player cooking."""

from ._gpu_activations import (
    build_static_swiglu_bwd_op as build_static_swiglu_bwd_op,
    build_static_swiglu_op as build_static_swiglu_op,
    gpu_swiglu_bwd as gpu_swiglu_bwd,
    gpu_swiglu_fwd as gpu_swiglu_fwd,
)
from ._gpu_aot import iter_nn_aot_slang_specs as iter_nn_aot_slang_specs
from ._gpu_attention import (
    _flash_tile_config as _flash_tile_config,
    build_static_flash_attn_bwd_ops as build_static_flash_attn_bwd_ops,
    build_static_flash_attn_fwd_op as build_static_flash_attn_fwd_op,
    gpu_flash_attention_bwd as gpu_flash_attention_bwd,
    gpu_flash_attention_fwd as gpu_flash_attention_fwd,
    gpu_rope as gpu_rope,
)
from ._gpu_convolution import (
    build_static_conv_db_op as build_static_conv_db_op,
    build_static_conv_dw_op as build_static_conv_dw_op,
    build_static_conv_dx_op as build_static_conv_dx_op,
    build_static_conv_fwd_op as build_static_conv_fwd_op,
    gpu_col2im_nd as gpu_col2im_nd,
    gpu_im2col_nd as gpu_im2col_nd,
    gpu_pool2d_bwd as gpu_pool2d_bwd,
    gpu_pool2d_fwd as gpu_pool2d_fwd,
)
from ._gpu_embedding import (
    _embedding_source as _embedding_source,
    build_static_embedding_op as build_static_embedding_op,
    gpu_embedding_bwd as gpu_embedding_bwd,
    gpu_embedding_fwd as gpu_embedding_fwd,
)
from ._gpu_fft import gpu_fft_c64 as gpu_fft_c64, gpu_hermitian_expand as gpu_hermitian_expand
from ._gpu_flash import (
    _build_slang_flash_bwd_dkv as _build_slang_flash_bwd_dkv,
    _build_slang_flash_bwd_dq as _build_slang_flash_bwd_dq,
    _build_slang_flash_fwd as _build_slang_flash_fwd,
)
from ._gpu_gemm import (
    build_static_col_sum_op as build_static_col_sum_op,
    build_static_tiled_gemm_op as build_static_tiled_gemm_op,
    gpu_coopvec_linear_f16 as gpu_coopvec_linear_f16,
    gpu_matmul as gpu_matmul,
    gpu_matmul_raw_f32 as gpu_matmul_raw_f32,
)
from ._gpu_indexing import (
    gpu_cat as gpu_cat,
    gpu_gather as gpu_gather,
    gpu_normalize_indices as gpu_normalize_indices,
    gpu_scan_fiber as gpu_scan_fiber,
    gpu_scatter_add as gpu_scatter_add,
    gpu_sort as gpu_sort,
    gpu_split_sections as gpu_split_sections,
    gpu_strided_scatter_add as gpu_strided_scatter_add,
    gpu_strided_slice_write as gpu_strided_slice_write,
)
from ._gpu_linalg import (
    gpu_cholesky_f32 as gpu_cholesky_f32,
    gpu_diag_extract_f32 as gpu_diag_extract_f32,
    gpu_eye_f32 as gpu_eye_f32,
    gpu_lu_solve_f32 as gpu_lu_solve_f32,
    gpu_svd_jacobi_f32 as gpu_svd_jacobi_f32,
    gpu_tril_f32 as gpu_tril_f32,
)
from ._gpu_norm import (
    build_static_layer_norm_dw_op as build_static_layer_norm_dw_op,
    build_static_layer_norm_dx_op as build_static_layer_norm_dx_op,
    build_static_layer_norm_fwd_op as build_static_layer_norm_fwd_op,
    build_static_rms_norm_dw_op as build_static_rms_norm_dw_op,
    build_static_rms_norm_dx_op as build_static_rms_norm_dx_op,
    build_static_rms_norm_fwd_op as build_static_rms_norm_fwd_op,
    build_static_softmax_bwd_op as build_static_softmax_bwd_op,
    build_static_softmax_fwd_op as build_static_softmax_fwd_op,
    gpu_layer_norm_bwd as gpu_layer_norm_bwd,
    gpu_layer_norm_fwd as gpu_layer_norm_fwd,
    gpu_rms_norm_bwd as gpu_rms_norm_bwd,
    gpu_rms_norm_fwd as gpu_rms_norm_fwd,
    gpu_softmax as gpu_softmax,
    gpu_softmax_bwd as gpu_softmax_bwd,
)
from ._gpu_optimizer import (
    _build_slang_adam_step as _build_slang_adam_step,
    gpu_adam_step_param as gpu_adam_step_param,
    gpu_add_inplace as gpu_add_inplace,
    gpu_sgd_step_param as gpu_sgd_step_param,
    gpu_unscale_grads as gpu_unscale_grads,
)
from ._gpu_pointwise import (
    gpu_pack_complex as gpu_pack_complex,
    gpu_pointwise_binary as gpu_pointwise_binary,
    gpu_pointwise_unary as gpu_pointwise_unary,
    gpu_reduce_axis as gpu_reduce_axis,
    gpu_unary_vjp as gpu_unary_vjp,
    gpu_where as gpu_where,
)
from ._gpu_runtime import (
    _has_hw_f32_atomic_add as _has_hw_f32_atomic_add,
    _resolve_static_kernel as _resolve_static_kernel,
    _tensor_f32_gpu as _tensor_f32_gpu,
    _workgroups as _workgroups,
    portable_kernel_scope as portable_kernel_scope,
)
from ._gpu_sampling import (
    build_static_grid_sample_dx_op as build_static_grid_sample_dx_op,
    gpu_bilinear_sample_hwc_bwd as gpu_bilinear_sample_hwc_bwd,
    gpu_bilinear_sample_hwc_fwd as gpu_bilinear_sample_hwc_fwd,
    gpu_grid_sample_2d_bwd as gpu_grid_sample_2d_bwd,
    gpu_grid_sample_2d_fwd as gpu_grid_sample_2d_fwd,
    gpu_grid_sample_3d_bwd as gpu_grid_sample_3d_bwd,
    gpu_grid_sample_3d_fwd as gpu_grid_sample_3d_fwd,
)
from ._gpu_tensor_kernels import _as_u32_word_view as _as_u32_word_view
