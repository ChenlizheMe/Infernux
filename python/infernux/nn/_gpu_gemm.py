"""GPU matrix products and dense linear kernels for eager and static execution."""

from __future__ import annotations

from typing import Any
import math

import numpy as np

from infernux import compute

from ._gpu_pointwise import gpu_pack_complex, gpu_pointwise_binary, gpu_reduce_axis
from ._gpu_runtime import (
    _AMP_DT_CODE,
    _as_f4_view,
    _can_use_coopmat_gemm,
    _can_use_coopvec,
    _can_use_sub_row_shuffle,
    _can_use_wave_arith,
    _compute_batch_strides,
    _get_cached_kernel,
    _max_wg_storage_bytes,
    _resolve_static_kernel,
    _slang_wave_reduce_prelude,
    _tensor_f32_gpu,
    _workgroups,
    _workgroups_threads,
    _wrap_f32_gpu_output,
    _wrap_reentrant_gpu_op,
)
from ._gpu_slang import builtin_slang
from ._gpu_tensor_kernels import (
    _alloc_target_gpu_buffer,
    _as_f32_word_view,
    _as_u32_word_view,
    _coalesce_commands,
    _launch_push,
    _pack_push_meta,
    _slang_push_meta_decl,
    alloc_gpu_f32_slab,
    recycle_gpu_slab,
)
from .dtypes import complex64 as _c64, DType, float32 as _f32


_GEMM_DIRECT_DT = {"float32": 1, "tf32": 1, "float16": 3, "bfloat16": 4}


_SLANG_GEMM_EPILOGUE_HELPERS = builtin_slang("gemm_epilogue")


def _build_slang_tiled_gemm(*, dbl_buf: bool = False, vec4_load: bool = False) -> str:
    """Build 64x64x16 register-blocked tiled GEMM with optional 128-bit float4 loads and register-staged double buffering."""
    ab_decl = (
        "[[vk::binding(0, 0)]] StructuredBuffer<float4> A;\n[[vk::binding(1, 0)]] StructuredBuffer<float4> B;"
        if vec4_load
        else "[[vk::binding(0, 0)]] StructuredBuffer<uint> A;\n[[vk::binding(1, 0)]] StructuredBuffer<uint> B;"
    )
    shared_decl = (
        "groupshared float As[2][16][65];\ngroupshared float Bs[2][16][65];"
        if dbl_buf
        else "groupshared float As[1][16][65];\ngroupshared float Bs[1][16][65];"
    )
    if vec4_load:
        load_tile_fn = r"""
void fetch_tile_ab_regs(
    uint linear_tid, uint tile_m, uint tile_n, uint k_base,
    uint M, uint N, uint K, int transA, int transB, uint a_base, uint b_base,
    out float stage_a[4], out float stage_b[4]
)
{
    // 128-bit float4 global loads: each of 256 threads loads one float4 of A and one float4 of B.
    if (transA == 0) {
        uint am = linear_tid >> 2u;
        uint ak0 = (linear_tid & 3u) * 4u;
        uint gm = tile_m * 64u + am;
        uint gk = k_base + ak0;
        if (gm < M && gk + 3u < K) {
            float4 v = A[(a_base + gm * K + gk) >> 2u];
            stage_a[0] = v.x; stage_a[1] = v.y; stage_a[2] = v.z; stage_a[3] = v.w;
        } else {
            stage_a[0] = 0.0f; stage_a[1] = 0.0f; stage_a[2] = 0.0f; stage_a[3] = 0.0f;
        }
    } else {
        uint ak = linear_tid >> 4u;
        uint am0 = (linear_tid & 15u) * 4u;
        uint gk = k_base + ak;
        uint gm0 = tile_m * 64u + am0;
        if (gk < K && gm0 + 3u < M) {
            float4 v = A[(a_base + gk * M + gm0) >> 2u];
            stage_a[0] = v.x; stage_a[1] = v.y; stage_a[2] = v.z; stage_a[3] = v.w;
        } else {
            stage_a[0] = 0.0f; stage_a[1] = 0.0f; stage_a[2] = 0.0f; stage_a[3] = 0.0f;
        }
    }

    if (transB == 0) {
        uint bk = linear_tid >> 4u;
        uint bn0 = (linear_tid & 15u) * 4u;
        uint gk = k_base + bk;
        uint gn0 = tile_n * 64u + bn0;
        if (gk < K && gn0 + 3u < N) {
            float4 v = B[(b_base + gk * N + gn0) >> 2u];
            stage_b[0] = v.x; stage_b[1] = v.y; stage_b[2] = v.z; stage_b[3] = v.w;
        } else {
            stage_b[0] = 0.0f; stage_b[1] = 0.0f; stage_b[2] = 0.0f; stage_b[3] = 0.0f;
        }
    } else {
        uint bn = linear_tid >> 2u;
        uint bk0 = (linear_tid & 3u) * 4u;
        uint gn = tile_n * 64u + bn;
        uint gk0 = k_base + bk0;
        if (gn < N && gk0 + 3u < K) {
            float4 v = B[(b_base + gn * K + gk0) >> 2u];
            stage_b[0] = v.x; stage_b[1] = v.y; stage_b[2] = v.z; stage_b[3] = v.w;
        } else {
            stage_b[0] = 0.0f; stage_b[1] = 0.0f; stage_b[2] = 0.0f; stage_b[3] = 0.0f;
        }
    }
}

void commit_tile_ab_shared(uint buf_slot, uint linear_tid, int transA, int transB, float stage_a[4], float stage_b[4])
{
    if (transA == 0) {
        uint am = linear_tid >> 2u;
        uint ak0 = (linear_tid & 3u) * 4u;
        As[buf_slot][ak0 + 0u][am] = stage_a[0];
        As[buf_slot][ak0 + 1u][am] = stage_a[1];
        As[buf_slot][ak0 + 2u][am] = stage_a[2];
        As[buf_slot][ak0 + 3u][am] = stage_a[3];
    } else {
        uint ak = linear_tid >> 4u;
        uint am0 = (linear_tid & 15u) * 4u;
        As[buf_slot][ak][am0 + 0u] = stage_a[0];
        As[buf_slot][ak][am0 + 1u] = stage_a[1];
        As[buf_slot][ak][am0 + 2u] = stage_a[2];
        As[buf_slot][ak][am0 + 3u] = stage_a[3];
    }
    if (transB == 0) {
        uint bk = linear_tid >> 4u;
        uint bn0 = (linear_tid & 15u) * 4u;
        Bs[buf_slot][bk][bn0 + 0u] = stage_b[0];
        Bs[buf_slot][bk][bn0 + 1u] = stage_b[1];
        Bs[buf_slot][bk][bn0 + 2u] = stage_b[2];
        Bs[buf_slot][bk][bn0 + 3u] = stage_b[3];
    } else {
        uint bn = linear_tid >> 2u;
        uint bk0 = (linear_tid & 3u) * 4u;
        Bs[buf_slot][bk0 + 0u][bn] = stage_b[0];
        Bs[buf_slot][bk0 + 1u][bn] = stage_b[1];
        Bs[buf_slot][bk0 + 2u][bn] = stage_b[2];
        Bs[buf_slot][bk0 + 3u][bn] = stage_b[3];
    }
}
"""
    else:
        load_tile_fn = r"""
void fetch_tile_ab_regs(
    uint linear_tid, uint tile_m, uint tile_n, uint k_base,
    uint M, uint N, uint K, int transA, int transB, uint a_base, uint b_base, int dt_a, int dt_b,
    out float stage_a[4], out float stage_b[4]
)
{
    [ForceUnroll]
    for (uint ld = 0u; ld < 4u; ++ld) {
        uint idx_a = linear_tid * 4u + ld;
        uint am = idx_a >> 4u;
        uint ak = idx_a & 15u;
        uint gm = tile_m * 64u + am;
        uint gk_a = k_base + ak;
        float va = 0.0f;
        if (gm < M && gk_a < K) {
            uint a_idx = (transA == 0) ? (a_base + gm * K + gk_a) : (a_base + gk_a * M + gm);
            va = load_gemm_elem(A, a_idx, dt_a);
        }
        stage_a[ld] = va;

        uint idx_b = linear_tid * 4u + ld;
        uint bk = idx_b >> 6u;
        uint bn = idx_b & 63u;
        uint gk_b = k_base + bk;
        uint gn = tile_n * 64u + bn;
        float vb = 0.0f;
        if (gk_b < K && gn < N) {
            uint b_idx = (transB == 0) ? (b_base + gk_b * N + gn) : (b_base + gn * K + gk_b);
            vb = load_gemm_elem(B, b_idx, dt_b);
        }
        stage_b[ld] = vb;
    }
}

void commit_tile_ab_shared(uint buf_slot, uint linear_tid, int transA, int transB, float stage_a[4], float stage_b[4])
{
    [ForceUnroll]
    for (uint ld = 0u; ld < 4u; ++ld) {
        uint idx = linear_tid * 4u + ld;
        As[buf_slot][idx & 15u][idx >> 4u] = stage_a[ld];
        Bs[buf_slot][idx >> 6u][idx & 63u] = stage_b[ld];
    }
}
"""
    fetch_call_0 = (
        "fetch_tile_ab_regs(linear_tid, tile_m, tile_n, 0u, M, N, K, transA, transB, a_base, b_base, stage_a, stage_b);"
        if vec4_load
        else "fetch_tile_ab_regs(linear_tid, tile_m, tile_n, 0u, M, N, K, transA, transB, a_base, b_base, dt_a, dt_b, stage_a, stage_b);"
    )
    fetch_call_next = (
        "fetch_tile_ab_regs(linear_tid, tile_m, tile_n, (kt + 1u) * 16u, M, N, K, transA, transB, a_base, b_base, stage_a, stage_b);"
        if vec4_load
        else "fetch_tile_ab_regs(linear_tid, tile_m, tile_n, (kt + 1u) * 16u, M, N, K, transA, transB, a_base, b_base, dt_a, dt_b, stage_a, stage_b);"
    )
    fetch_call_kt = (
        "fetch_tile_ab_regs(linear_tid, tile_m, tile_n, kt * 16u, M, N, K, transA, transB, a_base, b_base, stage_a, stage_b);"
        if vec4_load
        else "fetch_tile_ab_regs(linear_tid, tile_m, tile_n, kt * 16u, M, N, K, transA, transB, a_base, b_base, dt_a, dt_b, stage_a, stage_b);"
    )

    if dbl_buf:
        loop_body = f"""
    if (num_k_tiles > 0u) {{
        float stage_a[4];
        float stage_b[4];
        {fetch_call_0}
        commit_tile_ab_shared(0u, linear_tid, transA, transB, stage_a, stage_b);
        GroupMemoryBarrierWithGroupSync();

        for (uint kt = 0u; kt + 1u < num_k_tiles; ++kt) {{
            uint cur_s = kt & 1u;
            uint nxt_s = cur_s ^ 1u;
            {fetch_call_next}
            [ForceUnroll]
            for (uint kk = 0u; kk < 16u; ++kk) {{
                float a0 = As[cur_s][kk][ty * 4u + 0u];
                float a1 = As[cur_s][kk][ty * 4u + 1u];
                float a2 = As[cur_s][kk][ty * 4u + 2u];
                float a3 = As[cur_s][kk][ty * 4u + 3u];
                float b0 = Bs[cur_s][kk][tx * 4u + 0u];
                float b1 = Bs[cur_s][kk][tx * 4u + 1u];
                float b2 = Bs[cur_s][kk][tx * 4u + 2u];
                float b3 = Bs[cur_s][kk][tx * 4u + 3u];
                acc00 = fma(a0, b0, acc00); acc01 = fma(a0, b1, acc01); acc02 = fma(a0, b2, acc02); acc03 = fma(a0, b3, acc03);
                acc10 = fma(a1, b0, acc10); acc11 = fma(a1, b1, acc11); acc12 = fma(a1, b2, acc12); acc13 = fma(a1, b3, acc13);
                acc20 = fma(a2, b0, acc20); acc21 = fma(a2, b1, acc21); acc22 = fma(a2, b2, acc22); acc23 = fma(a2, b3, acc23);
                acc30 = fma(a3, b0, acc30); acc31 = fma(a3, b1, acc31); acc32 = fma(a3, b2, acc32); acc33 = fma(a3, b3, acc33);
            }}
            commit_tile_ab_shared(nxt_s, linear_tid, transA, transB, stage_a, stage_b);
            GroupMemoryBarrierWithGroupSync();
        }}

        uint last_s = (num_k_tiles - 1u) & 1u;
        [ForceUnroll]
        for (uint kk = 0u; kk < 16u; ++kk) {{
            float a0 = As[last_s][kk][ty * 4u + 0u];
            float a1 = As[last_s][kk][ty * 4u + 1u];
            float a2 = As[last_s][kk][ty * 4u + 2u];
            float a3 = As[last_s][kk][ty * 4u + 3u];
            float b0 = Bs[last_s][kk][tx * 4u + 0u];
            float b1 = Bs[last_s][kk][tx * 4u + 1u];
            float b2 = Bs[last_s][kk][tx * 4u + 2u];
            float b3 = Bs[last_s][kk][tx * 4u + 3u];
            acc00 = fma(a0, b0, acc00); acc01 = fma(a0, b1, acc01); acc02 = fma(a0, b2, acc02); acc03 = fma(a0, b3, acc03);
            acc10 = fma(a1, b0, acc10); acc11 = fma(a1, b1, acc11); acc12 = fma(a1, b2, acc12); acc13 = fma(a1, b3, acc13);
            acc20 = fma(a2, b0, acc20); acc21 = fma(a2, b1, acc21); acc22 = fma(a2, b2, acc22); acc23 = fma(a2, b3, acc23);
            acc30 = fma(a3, b0, acc30); acc31 = fma(a3, b1, acc31); acc32 = fma(a3, b2, acc32); acc33 = fma(a3, b3, acc33);
        }}
    }}
"""
    else:
        loop_body = f"""
    for (uint kt = 0u; kt < num_k_tiles; ++kt) {{
        float stage_a[4];
        float stage_b[4];
        {fetch_call_kt}
        commit_tile_ab_shared(0u, linear_tid, transA, transB, stage_a, stage_b);
        GroupMemoryBarrierWithGroupSync();

        [ForceUnroll]
        for (uint kk = 0u; kk < 16u; ++kk) {{
            float a0 = As[0u][kk][ty * 4u + 0u];
            float a1 = As[0u][kk][ty * 4u + 1u];
            float a2 = As[0u][kk][ty * 4u + 2u];
            float a3 = As[0u][kk][ty * 4u + 3u];
            float b0 = Bs[0u][kk][tx * 4u + 0u];
            float b1 = Bs[0u][kk][tx * 4u + 1u];
            float b2 = Bs[0u][kk][tx * 4u + 2u];
            float b3 = Bs[0u][kk][tx * 4u + 3u];
            acc00 = fma(a0, b0, acc00); acc01 = fma(a0, b1, acc01); acc02 = fma(a0, b2, acc02); acc03 = fma(a0, b3, acc03);
            acc10 = fma(a1, b0, acc10); acc11 = fma(a1, b1, acc11); acc12 = fma(a1, b2, acc12); acc13 = fma(a1, b3, acc13);
            acc20 = fma(a2, b0, acc20); acc21 = fma(a2, b1, acc21); acc22 = fma(a2, b2, acc22); acc23 = fma(a2, b3, acc23);
            acc30 = fma(a3, b0, acc30); acc31 = fma(a3, b1, acc31); acc32 = fma(a3, b2, acc32); acc33 = fma(a3, b3, acc33);
        }}
        GroupMemoryBarrierWithGroupSync();
    }}
"""

    return (
        _slang_push_meta_decl(7)
        + f"""
{ab_decl}
[[vk::binding(2, 0)]] StructuredBuffer<uint> bias_buf;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> C;

{shared_decl}
{_SLANG_GEMM_EPILOGUE_HELPERS}
{load_tile_fn}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{{
    uint linear_tid = gtid.x;

    uint B_out = meta_u(0u);
    uint M = meta_u(1u);
    uint N = meta_u(2u);
    uint K = meta_u(3u);
    int transA = meta_i(4u);
    int transB = meta_i(5u);
    int has_bias = meta_i(6u);
    int act_code = meta_i(7u);
    uint tiles_m = meta_u(8u);
    uint tiles_n = meta_u(9u);
    uint groups_x = meta_u(10u);
    int b_ndim = meta_i(11u);
    int dt_a = meta_i(24u);
    int dt_b = meta_i(25u);
    int dt_c = meta_i(26u);
    int dt_bias = meta_i(27u);

    uint wg = gid.y * groups_x + gid.x;
    uint tiles_mn = tiles_m * tiles_n;
    uint batch = wg / tiles_mn;
    if (batch >= B_out) return;
    uint rem_tile = wg % tiles_mn;
    uint tile_m = rem_tile / tiles_n;
    uint tile_n = rem_tile % tiles_n;

    uint a_base = 0u;
    uint b_base = 0u;
    uint b_rem = batch;
    for (int d = b_ndim - 1; d >= 0; --d) {{
        uint b_sz = uint(max(meta_i(uint(12 + d)), 1));
        uint coord = b_rem % b_sz;
        b_rem = b_rem / b_sz;
        a_base += coord * meta_u(uint(16 + d));
        b_base += coord * meta_u(uint(20 + d));
    }}
    uint c_base = batch * M * N;

    uint ty = linear_tid >> 4u;
    uint tx = linear_tid & 15u;
    float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
    float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
    float acc20 = 0.0f, acc21 = 0.0f, acc22 = 0.0f, acc23 = 0.0f;
    float acc30 = 0.0f, acc31 = 0.0f, acc32 = 0.0f, acc33 = 0.0f;

    uint num_k_tiles = (K + 15u) >> 4u;
{loop_body}

    float r0[4] = {{ acc00, acc01, acc02, acc03 }};
    float r1[4] = {{ acc10, acc11, acc12, acc13 }};
    float r2[4] = {{ acc20, acc21, acc22, acc23 }};
    float r3[4] = {{ acc30, acc31, acc32, acc33 }};
    uint base_m = tile_m * 64u + ty * 4u;
    uint base_n = tile_n * 64u + tx * 4u;

    if (dt_c == 1) {{
        [ForceUnroll]
        for (uint j = 0u; j < 4u; ++j) {{
            uint gn = base_n + j;
            if (gn < N) {{
                float bv = (has_bias != 0) ? load_gemm_elem(bias_buf, gn, dt_bias) : 0.0f;
                if (base_m + 0u < M) C[c_base + (base_m + 0u) * N + gn] = asuint(apply_epilogue(r0[j] + bv, act_code));
                if (base_m + 1u < M) C[c_base + (base_m + 1u) * N + gn] = asuint(apply_epilogue(r1[j] + bv, act_code));
                if (base_m + 2u < M) C[c_base + (base_m + 2u) * N + gn] = asuint(apply_epilogue(r2[j] + bv, act_code));
                if (base_m + 3u < M) C[c_base + (base_m + 3u) * N + gn] = asuint(apply_epilogue(r3[j] + bv, act_code));
            }}
        }}
    }} else {{
        [ForceUnroll]
        for (uint p = 0u; p < 2u; ++p) {{
            uint gn0 = base_n + p * 2u;
            if (gn0 + 1u < N) {{
                float bv0 = (has_bias != 0) ? load_gemm_elem(bias_buf, gn0, dt_bias) : 0.0f;
                float bv1 = (has_bias != 0) ? load_gemm_elem(bias_buf, gn0 + 1u, dt_bias) : 0.0f;
                uint j0 = p * 2u;
                uint j1 = j0 + 1u;
                if (base_m + 0u < M) C[(c_base + (base_m + 0u) * N + gn0) >> 1u] = pack_gemm_pair(apply_epilogue(r0[j0] + bv0, act_code), apply_epilogue(r0[j1] + bv1, act_code), dt_c);
                if (base_m + 1u < M) C[(c_base + (base_m + 1u) * N + gn0) >> 1u] = pack_gemm_pair(apply_epilogue(r1[j0] + bv0, act_code), apply_epilogue(r1[j1] + bv1, act_code), dt_c);
                if (base_m + 2u < M) C[(c_base + (base_m + 2u) * N + gn0) >> 1u] = pack_gemm_pair(apply_epilogue(r2[j0] + bv0, act_code), apply_epilogue(r2[j1] + bv1, act_code), dt_c);
                if (base_m + 3u < M) C[(c_base + (base_m + 3u) * N + gn0) >> 1u] = pack_gemm_pair(apply_epilogue(r3[j0] + bv0, act_code), apply_epilogue(r3[j1] + bv1, act_code), dt_c);
            }}
        }}
    }}
}}
"""
    )


_SLANG_TILED_GEMM = _build_slang_tiled_gemm(dbl_buf=False, vec4_load=False)


def _build_slang_skinny_gemm(*, use_wave_shuffle: bool = False, split_k_mode: bool = False) -> str:
    """Build full-range 1 <= M < 16 Skinny GEMM with shared sA[16][64] (4,096 B) reused across BN=32 columns."""
    red_decl = "" if use_wave_shuffle else "groupshared float sRed[256];"
    if use_wave_shuffle:
        reduce_k_expr = r"""
        val += WaveReadLaneAt(val, WaveGetLaneIndex() ^ 4u);
        val += WaveReadLaneAt(val, WaveGetLaneIndex() ^ 2u);
        val += WaveReadLaneAt(val, WaveGetLaneIndex() ^ 1u);
"""
    else:
        reduce_k_expr = r"""
        sRed[linear_tid] = val;
        GroupMemoryBarrierWithGroupSync();
        if (k_lane < 4u) sRed[linear_tid] += sRed[linear_tid + 4u];
        GroupMemoryBarrierWithGroupSync();
        if (k_lane < 2u) sRed[linear_tid] += sRed[linear_tid + 2u];
        GroupMemoryBarrierWithGroupSync();
        if (k_lane == 0u) val = sRed[linear_tid] + sRed[linear_tid + 1u];
        GroupMemoryBarrierWithGroupSync();
"""

    if split_k_mode:
        bindings_decl = """[[vk::binding(0, 0)]] StructuredBuffer<uint> A;
[[vk::binding(1, 0)]] StructuredBuffer<uint> B;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> partials_out;"""
    else:
        bindings_decl = """[[vk::binding(0, 0)]] StructuredBuffer<uint> A;
[[vk::binding(1, 0)]] StructuredBuffer<uint> B;
[[vk::binding(2, 0)]] StructuredBuffer<uint> bias_buf;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> C;"""

    if split_k_mode:
        store_block = f"""
    for (uint m = 0u; m < M; ++m) {{
        float val = acc[m];
{reduce_k_expr}
        if (k_lane == 0u && gn < N) {{
            partials_out[((split_idx * B_out + batch) * M + m) * N + gn] = val;
        }}
    }}
"""
    else:
        store_block = f"""
    GroupMemoryBarrierWithGroupSync();
    for (uint m = 0u; m < M; ++m) {{
        float val = acc[m];
{reduce_k_expr}
        if (k_lane == 0u) {{
            float final_v = 0.0f;
            if (gn < N) {{
                float bv = (has_bias != 0) ? load_gemm_elem(bias_buf, gn, dt_bias) : 0.0f;
                final_v = apply_epilogue(val + bv, act_code);
                if (dt_c == 1) {{
                    C[c_base + m * N + gn] = asuint(final_v);
                }}
            }}
            sA[m * 32u + col_local] = final_v;
        }}
    }}
    if (dt_c != 1) {{
        GroupMemoryBarrierWithGroupSync();
        uint total_pairs = M * 16u;
        for (uint p_idx = linear_tid; p_idx < total_pairs; p_idx += 256u) {{
            uint m = p_idx >> 4u;
            uint c0 = (p_idx & 15u) * 2u;
            uint gn0 = tile_n * 32u + c0;
            if (gn0 + 1u < N) {{
                C[(c_base + m * N + gn0) >> 1u] = pack_gemm_pair(
                    sA[m * 32u + c0],
                    sA[m * 32u + c0 + 1u],
                    dt_c
                );
            }}
        }}
    }}
"""

    return (
        _slang_push_meta_decl(7)
        + f"""
{bindings_decl}

groupshared float sA[1024]; // 16 x 64 = 4,096 B
{red_decl}
{_SLANG_GEMM_EPILOGUE_HELPERS}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{{
    uint linear_tid = gtid.x;
    uint col_local = linear_tid >> 3u; // 0..31 (BN = 32)
    uint k_lane = linear_tid & 7u;     // 0..7  (TK = 8)

    uint B_out = meta_u(0u);
    uint M = meta_u(1u);
    uint N = meta_u(2u);
    uint K = meta_u(3u);
    int transA = meta_i(4u);
    int transB = meta_i(5u);
    int has_bias = meta_i(6u);
    int act_code = meta_i(7u);
    uint split_k = uint(max(meta_i(8u), 1));
    uint tiles_n = meta_u(9u);
    uint groups_x = meta_u(10u);
    int b_ndim = meta_i(11u);
    int dt_a = meta_i(24u);
    int dt_b = meta_i(25u);
    int dt_c = meta_i(26u);
    int dt_bias = meta_i(27u);

    uint wg = gid.y * groups_x + gid.x;
    uint total_wgs = split_k * B_out * tiles_n;
    if (wg >= total_wgs) return;

    uint tile_n = wg % tiles_n;
    uint rem_wg = wg / tiles_n;
    uint batch = rem_wg % B_out;
    uint split_idx = rem_wg / B_out;
    uint gn = tile_n * 32u + col_local;

    uint a_base = 0u;
    uint b_base = 0u;
    uint b_rem = batch;
    for (int d = b_ndim - 1; d >= 0; --d) {{
        uint b_sz = uint(max(meta_i(uint(12 + d)), 1));
        uint coord = b_rem % b_sz;
        b_rem = b_rem / b_sz;
        a_base += coord * meta_u(uint(16 + d));
        b_base += coord * meta_u(uint(20 + d));
    }}
    uint c_base = batch * M * N;

    uint k_chunk = ((K + split_k - 1u) / split_k + 63u) & ~63u;
    uint k_start = min(split_idx * k_chunk, K);
    uint k_end = min(k_start + k_chunk, K);

    float acc[16];
    [ForceUnroll]
    for (uint m = 0u; m < 16u; ++m) acc[m] = 0.0f;

    uint a_tile_elems = M * 64u;
    for (uint k_blk = k_start; k_blk < k_end; k_blk += 64u) {{
        for (uint idx = linear_tid; idx < a_tile_elems; idx += 256u) {{
            uint am = idx >> 6u;
            uint ak = idx & 63u;
            uint gk = k_blk + ak;
            float va = 0.0f;
            if (gk < k_end) {{
                uint a_idx = (transA == 0) ? (a_base + am * K + gk) : (a_base + gk * M + am);
                va = load_gemm_elem(A, a_idx, dt_a);
            }}
            sA[am * 64u + ak] = va;
        }}
        GroupMemoryBarrierWithGroupSync();

        if (gn < N) {{
            [ForceUnroll]
            for (uint sub = 0u; sub < 8u; ++sub) {{
                uint kk = sub * 8u + k_lane;
                uint gk = k_blk + kk;
                if (gk < k_end) {{
                    uint b_idx = (transB == 0) ? (b_base + gk * N + gn) : (b_base + gn * K + gk);
                    float vb = load_gemm_elem(B, b_idx, dt_b);
                    [ForceUnroll]
                    for (uint m = 0u; m < 16u; ++m) {{
                        if (m < M) {{
                            acc[m] = fma(sA[m * 64u + kk], vb, acc[m]);
                        }}
                    }}
                }}
            }}
        }}
        GroupMemoryBarrierWithGroupSync();
    }}

{store_block}
}}
"""
    )


_SLANG_SKINNY_GEMM = _build_slang_skinny_gemm(use_wave_shuffle=False, split_k_mode=False)


_SLANG_SKINNY_SPLITK_REDUCE = (
    _slang_push_meta_decl(2)
    + _SLANG_GEMM_EPILOGUE_HELPERS
    + builtin_slang("gemm_skinny_splitk_reduce")
)


def _build_coopmat_gemm_slang(sg_size: int) -> str:
    num_threads = 4 * int(sg_size)
    return (
        _slang_push_meta_decl(7)
        + f"""
[[vk::binding(0, 0)]] StructuredBuffer<uint> A;
[[vk::binding(1, 0)]] StructuredBuffer<uint> B;
[[vk::binding(2, 0)]] StructuredBuffer<uint> bias_buf;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> C;

groupshared half sA[1536];
groupshared half sB[1152];
groupshared float sC[4352];

{_SLANG_GEMM_EPILOGUE_HELPERS}

typealias CoopMatA = linalg.CoopMat<half, MemoryScope.Subgroup, 16, 16, linalg.CoopMatMatrixUse.MatrixA>;
typealias CoopMatB = linalg.CoopMat<half, MemoryScope.Subgroup, 16, 16, linalg.CoopMatMatrixUse.MatrixB>;
typealias CoopMatC = linalg.CoopMat<float, MemoryScope.Subgroup, 16, 16, linalg.CoopMatMatrixUse.MatrixAccumulator>;

[shader("compute")]
[numthreads({num_threads}, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{{
    uint linear_tid = gtid.x;

    uint B_out = meta_u(0u);
    uint M = meta_u(1u);
    uint N = meta_u(2u);
    uint K = meta_u(3u);
    int transA = meta_i(4u);
    int transB = meta_i(5u);
    int has_bias = meta_i(6u);
    int act_code = meta_i(7u);
    uint tiles_m = meta_u(8u);
    uint tiles_n = meta_u(9u);
    uint groups_x = meta_u(10u);
    int b_ndim = meta_i(11u);
    int dt_a = meta_i(24u);
    int dt_b = meta_i(25u);
    int dt_c = meta_i(26u);
    int dt_bias = meta_i(27u);

    uint wg = gid.y * groups_x + gid.x;
    uint tiles_mn = tiles_m * tiles_n;
    uint batch = wg / tiles_mn;
    if (batch >= B_out) return;
    uint rem_tile = wg % tiles_mn;
    uint tile_m = rem_tile / tiles_n;
    uint tile_n = rem_tile % tiles_n;

    uint a_base = 0u;
    uint b_base = 0u;
    uint b_rem = batch;
    for (int d = b_ndim - 1; d >= 0; --d) {{
        uint b_sz = uint(max(meta_i(uint(12 + d)), 1));
        uint coord = b_rem % b_sz;
        b_rem = b_rem / b_sz;
        a_base += coord * meta_u(uint(16 + d));
        b_base += coord * meta_u(uint(20 + d));
    }}
    uint c_base = batch * M * N;

    uint sg_id = linear_tid / {int(sg_size)}u;
    uint sg_m = sg_id >> 1u;
    uint sg_n = sg_id & 1u;

    CoopMatC acc00 = CoopMatC(0.0f);
    CoopMatC acc01 = CoopMatC(0.0f);
    CoopMatC acc10 = CoopMatC(0.0f);
    CoopMatC acc11 = CoopMatC(0.0f);

    uint num_k_tiles = (K + 15u) >> 4u;
    for (uint kt = 0u; kt < num_k_tiles; ++kt) {{
        uint k_base = kt * 16u;
        for (uint idx = linear_tid; idx < 1024u; idx += {num_threads}u) {{
            uint am = idx >> 4u;
            uint ak = idx & 15u;
            uint gm = tile_m * 64u + am;
            uint gk_a = k_base + ak;
            float va = 0.0f;
            if (gm < M && gk_a < K) {{
                uint a_idx = (transA == 0) ? (a_base + gm * K + gk_a) : (a_base + gk_a * M + gm);
                va = load_gemm_elem(A, a_idx, dt_a);
            }}
            sA[am * 24u + ak] = half(va);

            uint bk = idx >> 6u;
            uint bn = idx & 63u;
            uint gk_b = k_base + bk;
            uint gn = tile_n * 64u + bn;
            float vb = 0.0f;
            if (gk_b < K && gn < N) {{
                uint b_idx = (transB == 0) ? (b_base + gk_b * N + gn) : (b_base + gn * K + gk_b);
                vb = load_gemm_elem(B, b_idx, dt_b);
            }}
            sB[bk * 72u + bn] = half(vb);
        }}
        GroupMemoryBarrierWithGroupSync();

        CoopMatA fragA0 = CoopMatA.Load<linalg.CoopMatMatrixLayout.RowMajor>(sA, (sg_m * 32u) * 24u, 24u);
        CoopMatA fragA1 = CoopMatA.Load<linalg.CoopMatMatrixLayout.RowMajor>(sA, (sg_m * 32u + 16u) * 24u, 24u);
        CoopMatB fragB0 = CoopMatB.Load<linalg.CoopMatMatrixLayout.RowMajor>(sB, sg_n * 32u, 72u);
        CoopMatB fragB1 = CoopMatB.Load<linalg.CoopMatMatrixLayout.RowMajor>(sB, sg_n * 32u + 16u, 72u);

        acc00 = linalg.coopMatMulAdd<float, false, half, half, float, MemoryScope.Subgroup, 16, 16, 16>(fragA0, fragB0, acc00);
        acc01 = linalg.coopMatMulAdd<float, false, half, half, float, MemoryScope.Subgroup, 16, 16, 16>(fragA0, fragB1, acc01);
        acc10 = linalg.coopMatMulAdd<float, false, half, half, float, MemoryScope.Subgroup, 16, 16, 16>(fragA1, fragB0, acc10);
        acc11 = linalg.coopMatMulAdd<float, false, half, half, float, MemoryScope.Subgroup, 16, 16, 16>(fragA1, fragB1, acc11);
        GroupMemoryBarrierWithGroupSync();
    }}

    acc00.Store<linalg.CoopMatMatrixLayout.RowMajor>(sC, (sg_m * 32u) * 68u + sg_n * 32u, 68u);
    acc01.Store<linalg.CoopMatMatrixLayout.RowMajor>(sC, (sg_m * 32u) * 68u + sg_n * 32u + 16u, 68u);
    acc10.Store<linalg.CoopMatMatrixLayout.RowMajor>(sC, (sg_m * 32u + 16u) * 68u + sg_n * 32u, 68u);
    acc11.Store<linalg.CoopMatMatrixLayout.RowMajor>(sC, (sg_m * 32u + 16u) * 68u + sg_n * 32u + 16u, 68u);
    GroupMemoryBarrierWithGroupSync();

    if (dt_c == 1) {{
        for (uint out_idx = linear_tid; out_idx < 4096u; out_idx += {num_threads}u) {{
            uint rm = out_idx >> 6u;
            uint rn = out_idx & 63u;
            uint gm = tile_m * 64u + rm;
            uint gn = tile_n * 64u + rn;
            if (gm < M && gn < N) {{
                float bv = (has_bias != 0) ? load_gemm_elem(bias_buf, gn, dt_bias) : 0.0f;
                C[c_base + gm * N + gn] = asuint(apply_epilogue(sC[rm * 68u + rn] + bv, act_code));
            }}
        }}
    }} else {{
        for (uint pair_idx = linear_tid; pair_idx < 2048u; pair_idx += {num_threads}u) {{
            uint rm = pair_idx >> 5u;
            uint rn0 = (pair_idx & 31u) * 2u;
            uint gm = tile_m * 64u + rm;
            uint gn0 = tile_n * 64u + rn0;
            if (gm < M && gn0 + 1u < N) {{
                float bv0 = (has_bias != 0) ? load_gemm_elem(bias_buf, gn0, dt_bias) : 0.0f;
                float bv1 = (has_bias != 0) ? load_gemm_elem(bias_buf, gn0 + 1u, dt_bias) : 0.0f;
                C[(c_base + gm * N + gn0) >> 1u] = pack_gemm_pair(
                    apply_epilogue(sC[rm * 68u + rn0] + bv0, act_code),
                    apply_epilogue(sC[rm * 68u + rn0 + 1u] + bv1, act_code),
                    dt_c
                );
            }}
        }}
    }}
}}
"""
    )


_SLANG_COOPVEC_LINEAR_F16 = (
    """import inx_specialization;\n"""
    + _slang_push_meta_decl(2)
    + _SLANG_GEMM_EPILOGUE_HELPERS
    + builtin_slang("linear_coopvec_f16")
)


def _tensor_gemm_input_gpu(t: Any):
    """Prepare a contiguous GPU tensor in float32, float16, or bfloat16 without upcasting packed 16-bit storage."""
    from ._tensor import Tensor

    t_c = t._contiguous_for_op() if isinstance(t, Tensor) else t
    code = _GEMM_DIRECT_DT.get(t_c._dtype_desc.name)
    if code is not None:
        return t_c, code, False
    t_f32, is_tmp = _tensor_f32_gpu(t_c)
    return t_f32, 1, is_tmp


@_wrap_reentrant_gpu_op
def gpu_matmul_raw_f32(
    a_t: Any,
    b_t: Any,
    *,
    trans_a: bool = False,
    trans_b: bool = False,
    bias_t: Any = None,
    act_code: int = 0,
    out_dtype: DType | None = None,
    allow_fp16_tc: bool = False,
):
    """Execute 2D/batched GEMM via CoopMat 16x16x16, Skinny-M (+ Split-K), or vectorized double-buffered 2D-tiled GEMM."""
    from ._tensor import Tensor

    if out_dtype is not None and out_dtype.name == "float64":
        raise NotImplementedError("GPU matmul does not implement float64 arithmetic; cast explicitly to a supported dtype.")
    a_in, dt_a, a_tmp = _tensor_gemm_input_gpu(a_t)
    b_in, dt_b, b_tmp = _tensor_gemm_input_gpu(b_t)
    bias_in, dt_bias, bias_tmp = (_tensor_gemm_input_gpu(bias_t) if bias_t is not None else (None, 1, False))

    a_bshape = a_in.shape[:-2]
    b_bshape = b_in.shape[:-2]
    M = a_in.shape[-1] if trans_a else a_in.shape[-2]
    Ka = a_in.shape[-2] if trans_a else a_in.shape[-1]
    Kb = b_in.shape[-1] if trans_b else b_in.shape[-2]
    N = b_in.shape[-2] if trans_b else b_in.shape[-1]
    if Ka != Kb:
        raise ValueError(f"matmul inner dimensions mismatch: {Ka} vs {Kb}")
    K = Ka

    out_bshape = tuple(np.broadcast_shapes(a_bshape, b_bshape))
    if len(out_bshape) > 4:
        raise ValueError("GPU matmul supports up to 4 batch dimensions")

    B_out = max(1, math.prod(out_bshape)) if out_bshape else 1
    out_shape = (*out_bshape, M, N)
    target_dt = out_dtype or (a_t._dtype_desc if a_t._dtype_desc.bit_width >= b_t._dtype_desc.bit_width else b_t._dtype_desc)
    if not target_dt.is_floating_point:
        target_dt = _f32

    total_out = B_out * M * N
    if total_out == 0 or K == 0:
        if a_tmp:
            a_in._data._close(flush=False)
        if b_tmp:
            b_in._data._close(flush=False)
        if bias_tmp and bias_in is not None:
            bias_in._data._close(flush=False)
        return Tensor.zeros(out_shape, dtype=target_dt, device="gpu")

    b_ndim = len(out_bshape)
    a_bstrides = _compute_batch_strides(out_bshape, a_bshape, M * K)
    b_bstrides = _compute_batch_strides(out_bshape, b_bshape, K * N)
    pad_bshape = list(out_bshape) + [1] * (4 - b_ndim)
    pad_astride = a_bstrides + [0] * (4 - b_ndim)
    pad_bstride = b_bstrides + [0] * (4 - b_ndim)

    use_skinny = 1 <= M < 16
    direct_pack_out = target_dt.name in ("float16", "bfloat16") and ((N & 1) == 0)
    dt_c = _GEMM_DIRECT_DT[target_dt.name] if direct_pack_out else 1
    if direct_pack_out:
        c_raw, _ = _alloc_target_gpu_buffer(total_out, target_dt)
    else:
        c_raw = compute.Buffer._empty(shape=max(1, total_out), dtype=np.float32, device="gpu")

    a_u32, ca_u32 = _as_u32_word_view(a_in._data)
    b_u32, cb_u32 = _as_u32_word_view(b_in._data)
    c_view, cc = _as_u32_word_view(c_raw)
    if bias_in is not None:
        bias_view, cbias = _as_u32_word_view(bias_in._data)
        has_bias = 1
    else:
        bias_view, cbias = a_u32, False
        has_bias = 0

    coop_ok = False
    coop_sg = 0
    if (
        not use_skinny
        and M >= 16
        and N >= 16
        and K >= 16
        and dt_a != 4
        and dt_b != 4
        and (dt_a == 3 or dt_b == 3 or allow_fp16_tc)
    ):
        coop_ok, coop_sg = _can_use_coopmat_gemm()

    a_f4 = b_f4 = None
    ca_f4 = cb_f4 = False
    partials_slab: compute.Buffer | None = None
    partials_view: compute.Buffer | None = None
    close_partials_view = False

    with _coalesce_commands():
        try:
            if use_skinny:
                tiles_n = max(1, (N + 31) // 32)
                use_shuf = _can_use_sub_row_shuffle(8)
                split_k = min(16, K // 1024) if (K >= 4096 and B_out * N <= 2048 and K // 1024 >= 2) else 1
                total_wgs = split_k * B_out * tiles_n
                groups = _workgroups(total_wgs)
                gx = groups[0]
                pc_bytes = _pack_push_meta(
                    (
                        B_out,
                        M,
                        N,
                        K,
                        1 if trans_a else 0,
                        1 if trans_b else 0,
                        has_bias,
                        int(act_code),
                        split_k,
                        tiles_n,
                        gx,
                        b_ndim,
                        *pad_bshape,
                        *pad_astride,
                        *pad_bstride,
                        dt_a,
                        dt_b,
                        dt_c,
                        dt_bias,
                    ),
                    7,
                )
                if split_k > 1:
                    partials_slab = alloc_gpu_f32_slab(split_k * total_out)
                    partials_view, close_partials_view = _as_f32_word_view(partials_slab, split_k * total_out)
                    sk_kern = _get_cached_kernel(
                        ("skinny_gemm_splitk", use_shuf),
                        f"skinny_gemm_sk_w{int(use_shuf)}",
                        _build_slang_skinny_gemm(use_wave_shuffle=use_shuf, split_k_mode=True),
                        complete_writes=("partials_out",),
                    )
                    _launch_push(sk_kern, (a_u32, b_u32, partials_view), groups, push_constants=pc_bytes)
                    red_threads = total_out if dt_c == 1 else (total_out // 2)
                    rgroups = _workgroups_threads(red_threads, 256)
                    red_pc = _pack_push_meta(
                        (total_out, N, split_k, has_bias, int(act_code), dt_c, dt_bias, rgroups[0]),
                        2,
                    )
                    red_kern = _get_cached_kernel(
                        ("skinny_splitk_reduce",),
                        "skinny_splitk_reduce",
                        _SLANG_SKINNY_SPLITK_REDUCE,
                        complete_writes=("C",),
                    )
                    _launch_push(red_kern, (partials_view, bias_view, c_view), rgroups, push_constants=red_pc)
                else:
                    kern = _get_cached_kernel(
                        ("skinny_gemm", use_shuf),
                        f"skinny_gemm_w{int(use_shuf)}",
                        _build_slang_skinny_gemm(use_wave_shuffle=use_shuf, split_k_mode=False),
                        complete_writes=("C",),
                    )
                    _launch_push(kern, (a_u32, b_u32, bias_view, c_view), groups, push_constants=pc_bytes)
            elif coop_ok:
                tiles_m = (M + 63) // 64
                tiles_n = (N + 63) // 64
                groups = _workgroups(B_out * tiles_m * tiles_n)
                gx = groups[0]
                pc_bytes = _pack_push_meta(
                    (
                        B_out,
                        M,
                        N,
                        K,
                        1 if trans_a else 0,
                        1 if trans_b else 0,
                        has_bias,
                        int(act_code),
                        tiles_m,
                        tiles_n,
                        gx,
                        b_ndim,
                        *pad_bshape,
                        *pad_astride,
                        *pad_bstride,
                        dt_a,
                        dt_b,
                        dt_c,
                        dt_bias,
                    ),
                    7,
                )
                kern = _get_cached_kernel(
                    ("coopmat_gemm_f16_acc_f32", coop_sg),
                    f"coopmat_gemm_sg{coop_sg}",
                    _build_coopmat_gemm_slang(coop_sg),
                    complete_writes=("C",),
                )
                _launch_push(kern, (a_u32, b_u32, bias_view, c_view), groups, push_constants=pc_bytes)
            else:
                tiles_m = (M + 63) // 64
                tiles_n = (N + 63) // 64
                groups = _workgroups(B_out * tiles_m * tiles_n)
                gx = groups[0]
                dbl_buf = _max_wg_storage_bytes() >= 17000
                can_vec4 = (
                    dt_a == 1
                    and dt_b == 1
                    and (K & 3) == 0
                    and (N & 3) == 0
                    and (not trans_a or (M & 3) == 0)
                    and all((s & 3) == 0 for s in pad_astride)
                    and all((s & 3) == 0 for s in pad_bstride)
                    and int(a_in._data.nbytes) >= 16
                    and (int(a_in._data.nbytes) & 15) == 0
                    and (int(a_in._data._byte_offset) & 15) == 0
                    and int(b_in._data.nbytes) >= 16
                    and (int(b_in._data.nbytes) & 15) == 0
                    and (int(b_in._data._byte_offset) & 15) == 0
                )
                pc_bytes = _pack_push_meta(
                    (
                        B_out,
                        M,
                        N,
                        K,
                        1 if trans_a else 0,
                        1 if trans_b else 0,
                        has_bias,
                        int(act_code),
                        tiles_m,
                        tiles_n,
                        gx,
                        b_ndim,
                        *pad_bshape,
                        *pad_astride,
                        *pad_bstride,
                        dt_a,
                        dt_b,
                        dt_c,
                        dt_bias,
                    ),
                    7,
                )
                kern = _get_cached_kernel(
                    ("tiled_gemm", dbl_buf, can_vec4),
                    f"tiled_gemm_d{int(dbl_buf)}_v{int(can_vec4)}",
                    _build_slang_tiled_gemm(dbl_buf=dbl_buf, vec4_load=can_vec4),
                    complete_writes=("C",),
                )
                if can_vec4:
                    a_f4, ca_f4 = _as_f4_view(a_in._data)
                    b_f4, cb_f4 = _as_f4_view(b_in._data)
                    _launch_push(kern, (a_f4, b_f4, bias_view, c_view), groups, push_constants=pc_bytes)
                else:
                    _launch_push(kern, (a_u32, b_u32, bias_view, c_view), groups, push_constants=pc_bytes)
        finally:
            if close_partials_view and partials_view is not None:
                partials_view._close(flush=False)
            recycle_gpu_slab(partials_slab)
            if ca_f4 and a_f4 is not None:
                a_f4._close(flush=False)
            if cb_f4 and b_f4 is not None:
                b_f4._close(flush=False)
            if ca_u32:
                a_u32._close(flush=False)
            if cb_u32:
                b_u32._close(flush=False)
            if cc:
                c_view._close(flush=False)
            if cbias:
                bias_view._close(flush=False)
            if a_tmp:
                a_in._data._close(flush=False)
            if b_tmp:
                b_in._data._close(flush=False)
            if bias_tmp and bias_in is not None:
                bias_in._data._close(flush=False)

        if direct_pack_out:
            out_t = Tensor._from_buffer(c_raw, out_shape, dtype_desc=target_dt)
            c_raw._close(flush=False)
            return out_t
        return _wrap_f32_gpu_output(c_raw, out_shape, target_dt)


@_wrap_reentrant_gpu_op
def gpu_coopvec_linear_f16(
    x_t: Any,
    weight_t: Any,
    bias_t: Any = None,
    *,
    act_code: int = 0,
    out_dtype: DType | None = None,
):
    """Evaluate a small FP16 Linear layer via VK_NV_cooperative_vector when supported, with automatic GEMM fallback."""
    from ._tensor import Tensor

    if weight_t.ndim != 2:
        raise ValueError(f"gpu_coopvec_linear_f16 expects 2D weight (N, K), got {weight_t.shape}")
    n_out, k_dim = int(weight_t.shape[0]), int(weight_t.shape[1])
    if x_t.ndim < 1 or int(x_t.shape[-1]) != k_dim:
        raise ValueError(f"gpu_coopvec_linear_f16 shape mismatch: input {x_t.shape} vs weight {weight_t.shape}")

    orig_bshape = x_t.shape[:-1]
    rows = max(1, math.prod(orig_bshape)) if orig_bshape else 1
    out_shape = (*orig_bshape, n_out)
    target_dt = out_dtype or x_t._dtype_desc
    if not target_dt.is_floating_point:
        target_dt = _f32

    if rows * n_out == 0 or k_dim == 0:
        return Tensor.zeros(out_shape, dtype=target_dt, device="gpu")

    x_2d = x_t.reshape((rows, k_dim))
    if (
        not _can_use_coopvec()
        or weight_t._dtype_desc.name != "float16"
        or x_t._dtype_desc.name == "bfloat16"
        or (k_dim % 8) != 0
        or k_dim < 8
        or k_dim > 128
        or n_out < 1
        or n_out > 128
    ):
        y_2d = gpu_matmul_raw_f32(
            x_2d,
            weight_t,
            trans_a=False,
            trans_b=True,
            bias_t=bias_t,
            act_code=act_code,
            out_dtype=target_dt,
        )
        return y_2d.reshape(out_shape)

    x_in, dt_x, x_tmp = _tensor_gemm_input_gpu(x_2d)
    w_in = weight_t._contiguous_for_op()
    bias_in, dt_bias, bias_tmp = (_tensor_gemm_input_gpu(bias_t) if bias_t is not None else (None, 1, False))

    direct_pack_out = target_dt.name in ("float16", "bfloat16") and ((n_out & 1) == 0)
    dt_y = _GEMM_DIRECT_DT[target_dt.name] if direct_pack_out else 1
    total_out = rows * n_out
    if direct_pack_out:
        y_raw, _ = _alloc_target_gpu_buffer(total_out, target_dt)
    else:
        y_raw = compute.Buffer._empty(shape=max(1, total_out), dtype=np.float32, device="gpu")

    x_view, cx = _as_u32_word_view(x_in._data)
    w_view, cw = _as_u32_word_view(w_in._data)
    y_view, cy = _as_u32_word_view(y_raw)
    if bias_in is not None:
        bias_view, cbias = _as_u32_word_view(bias_in._data)
        has_bias = 1
    else:
        bias_view, cbias = x_view, False
        has_bias = 0

    groups = _workgroups((rows + 63) // 64)
    consts = {"K_DIM": k_dim, "N_OUT": n_out}
    kern = _get_cached_kernel(
        ("coopvec_linear_f16", k_dim, n_out),
        f"coopvec_linear_{n_out}x{k_dim}",
        _SLANG_COOPVEC_LINEAR_F16,
        constants=consts,
        complete_writes=("Y_u32",),
    )

    with _coalesce_commands():
        pc_bytes = _pack_push_meta((rows, has_bias, int(act_code), groups[0], dt_x, dt_y, dt_bias, 0), 2)
        try:
            _launch_push(kern, (x_view, w_view, bias_view, y_view), groups, push_constants=pc_bytes)
        finally:
            if cx:
                x_view._close(flush=False)
            if cw:
                w_view._close(flush=False)
            if cy:
                y_view._close(flush=False)
            if cbias:
                bias_view._close(flush=False)
            if x_tmp:
                x_in._data._close(flush=False)
            if bias_tmp and bias_in is not None:
                bias_in._data._close(flush=False)
        if direct_pack_out:
            out_t = Tensor._from_buffer(y_raw, out_shape, dtype_desc=target_dt)
            y_raw._close(flush=False)
            return out_t
        return _wrap_f32_gpu_output(y_raw, out_shape, target_dt)


def _extract_trans2d(t: Any) -> tuple[Any, bool]:
    """Detect zero-copy 2D/batched transpose views to fuse directly into transA/transB."""
    if getattr(t, "ndim", 0) >= 2 and not t.is_contiguous() and getattr(t, "_grad_fn", None) is None:
        st = t.strides
        sh = t.shape
        if st[-2] == 1 and st[-1] == sh[-2] and t._storage_offset == 0:
            from ._tensor import Tensor, _contiguous_strides

            base_shape = (*sh[:-2], sh[-1], sh[-2])
            if st[:-2] == _contiguous_strides(base_shape)[:-2]:
                base_t = Tensor._from_buffer(t._data, base_shape, dtype_desc=t._dtype_desc)
                return base_t, True
    return t, False


@_wrap_reentrant_gpu_op
def gpu_matmul(a: Any, b: Any, *, out_dtype: DType | None = None):
    """General 1D/2D/batched N-D GPU matmul (including complex64)."""
    from ._tensor import Tensor

    unsupported = next((t._dtype_desc.name for t in (a, b) if t._dtype_desc.name in ("float64", "int32", "uint32", "int64", "uint64")), None)
    if unsupported is not None or (out_dtype is not None and out_dtype.name == "float64"):
        raise NotImplementedError(f"GPU matmul does not implement {unsupported or 'float64'} arithmetic; cast explicitly to a supported dtype.")
    if a._dtype_desc.is_complex or b._dtype_desc.is_complex:
        ac = a.to(dtype=_c64) if not a._dtype_desc.is_complex else a
        bc = b.to(dtype=_c64) if not b._dtype_desc.is_complex else b
        ar, ai = ac.real, ac.imag
        br, bi = bc.real, bc.imag
        real_part = gpu_matmul(ar, br, out_dtype=_f32) - gpu_matmul(ai, bi, out_dtype=_f32)
        imag_part = gpu_matmul(ar, bi, out_dtype=_f32) + gpu_matmul(ai, br, out_dtype=_f32)
        return gpu_pack_complex(real_part, imag_part)

    squeeze_a = a.ndim == 1
    squeeze_b = b.ndim == 1
    if squeeze_a and squeeze_b:
        if a.shape[0] != b.shape[0]:
            raise ValueError(f"1D dot shape mismatch: {a.shape} vs {b.shape}")
        prod = gpu_pointwise_binary(a, b, 2)
        return gpu_reduce_axis(prod, 0, 0, keepdim=False)
    a2 = a.unsqueeze(0) if squeeze_a else a
    b2 = b.unsqueeze(-1) if squeeze_b else b
    a_base, trans_a = _extract_trans2d(a2)
    b_base, trans_b = _extract_trans2d(b2)
    res = gpu_matmul_raw_f32(a_base, b_base, trans_a=trans_a, trans_b=trans_b, out_dtype=out_dtype)
    if squeeze_a:
        res = res.squeeze(-2)
    if squeeze_b:
        res = res.squeeze(-1)
    return res


def _static_dt_code(dt_name: str) -> int:
    code = _AMP_DT_CODE.get(str(dt_name))
    if code is None:
        raise ValueError(f"Unsupported static kernel dtype {dt_name!r}; expected float32, float16, or bfloat16")
    return code


def _static_buf_elem_helpers(prefix: str, buf_name: str, dt_code: int, *, rw: bool = False) -> tuple[str, str]:
    """Return ``(binding_type_str, helper_funcs_str)`` for a static Slang buffer in float32 (0), float16 (1), or bfloat16 (2)."""
    if dt_code == 0:
        btype = f"RWStructuredBuffer<float> {buf_name};" if rw else f"StructuredBuffer<float> {buf_name};"
        helpers = f"float load_{prefix}(uint idx) {{ return {buf_name}[idx]; }}\n"
        if rw:
            helpers += f"void store_{prefix}(uint idx, float v) {{ {buf_name}[idx] = v; }}\n"
        return btype, helpers
    btype = f"RWStructuredBuffer<uint> {buf_name};" if rw else f"StructuredBuffer<uint> {buf_name};"
    helpers = f"""
float load_{prefix}(uint idx)
{{
    uint w = {buf_name}[idx >> 1u];
    uint b16 = (w >> ((idx & 1u) * 16u)) & 0xFFFFu;
    return ({dt_code} == 1) ? unpackHalf2x16ToFloat(b16).x : asfloat(b16 << 16u);
}}
"""
    if rw:
        helpers += f"""
uint enc16_{prefix}(float val)
{{
    if ({dt_code} == 1) return packHalf2x16(float2(val, 0.0f)) & 0xFFFFu;
    if (isnan(val)) return 0x7FC0u;
    uint u = asuint(val);
    return ((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u) & 0xFFFFu;
}}
void store_pair_{prefix}(uint base_even_idx, float v0, float v1)
{{
    {buf_name}[base_even_idx >> 1u] = enc16_{prefix}(v0) | (enc16_{prefix}(v1) << 16u);
}}
void store_{prefix}(uint idx, float val)
{{
    uint w_idx = idx >> 1u;
    uint shift = (idx & 1u) * 16u;
    uint mask = ~(0xFFFFu << shift);
    uint bits = enc16_{prefix}(val) << shift;
    uint expected = {buf_name}[w_idx];
    [allow_uav_condition]
    while (true) {{
        uint desired = (expected & mask) | bits;
        if (desired == expected) break;
        uint orig = 0u;
        InterlockedCompareExchange({buf_name}[w_idx], expected, desired, orig);
        if (orig == expected) break;
        expected = orig;
    }}
}}
"""
    return btype, helpers


def _build_static_tiled_gemm_slang(
    *,
    dt_a: int = 0,
    dt_b: int = 0,
    dt_c: int = 0,
    dt_bias: int = 0,
    dt_res: int = 0,
    has_bias: bool = True,
    has_res: bool = False,
    dbl_buf: bool = False,
    aligned4: bool = False,
    even_n: bool = True,
) -> str:
    decl_x, h_x = _static_buf_elem_helpers("x", "x", dt_a)
    decl_w, h_w = _static_buf_elem_helpers("w", "weight", dt_b)
    bind_lines = [
        f"[[vk::binding(0, 0)]] {decl_x}",
        f"[[vk::binding(1, 0)]] {decl_w}",
    ]
    helper_blocks = [h_x, h_w]
    next_b = 2
    if has_bias:
        decl_bi, h_bi = _static_buf_elem_helpers("bias", "bias_buf", dt_bias)
        bind_lines.append(f"[[vk::binding({next_b}, 0)]] {decl_bi}")
        helper_blocks.append(h_bi)
        next_b += 1
        bias_expr = "load_bias(gn)"
    else:
        bias_expr = "0.0f"
    if has_res:
        decl_rs, h_rs = _static_buf_elem_helpers("res", "residual_buf", dt_res)
        bind_lines.append(f"[[vk::binding({next_b}, 0)]] {decl_rs}")
        helper_blocks.append(h_rs)
        next_b += 1
        res_fn = """
float apply_static_gemm_output(float acc_plus_bias, uint out_idx)
{
    if (HAS_RESIDUAL == 1) return apply_static_epilogue(acc_plus_bias + load_res(out_idx));
    float act_val = apply_static_epilogue(acc_plus_bias);
    if (HAS_RESIDUAL == 2) return act_val + load_res(out_idx);
    return act_val;
}
"""
    else:
        res_fn = """
float apply_static_gemm_output(float acc_plus_bias, uint out_idx)
{
    return apply_static_epilogue(acc_plus_bias);
}
"""
    decl_y, h_y = _static_buf_elem_helpers("y", "y", dt_c, rw=True)
    bind_lines.append(f"[[vk::binding({next_b}, 0)]] {decl_y}")
    helper_blocks.append(h_y)

    shared_decl = (
        "groupshared float As[2][16][65];\ngroupshared float Bs[2][16][65];"
        if dbl_buf
        else "groupshared float As[1][16][65];\ngroupshared float Bs[1][16][65];"
    )

    if aligned4:
        fetch_fn = r"""
void fetch_static_ab(
    uint linear_tid, uint tile_m, uint tile_n, uint k_base,
    uint M, uint N, uint K, uint a_base, uint b_base,
    out float sa[4], out float sb[4]
)
{
    if (TRANS_A == 0) {
        uint am = linear_tid >> 2u;
        uint ak0 = (linear_tid & 3u) * 4u;
        uint gm = tile_m * 64u + am;
        uint gk = k_base + ak0;
        if (gm < M && gk + 3u < K) {
            uint off = a_base + gm * K + gk;
            sa[0] = load_x(off + 0u); sa[1] = load_x(off + 1u); sa[2] = load_x(off + 2u); sa[3] = load_x(off + 3u);
        } else {
            sa[0] = 0.0f; sa[1] = 0.0f; sa[2] = 0.0f; sa[3] = 0.0f;
        }
    } else {
        uint ak = linear_tid >> 4u;
        uint am0 = (linear_tid & 15u) * 4u;
        uint gk = k_base + ak;
        uint gm0 = tile_m * 64u + am0;
        if (gk < K && gm0 + 3u < M) {
            uint off = a_base + gk * M + gm0;
            sa[0] = load_x(off + 0u); sa[1] = load_x(off + 1u); sa[2] = load_x(off + 2u); sa[3] = load_x(off + 3u);
        } else {
            sa[0] = 0.0f; sa[1] = 0.0f; sa[2] = 0.0f; sa[3] = 0.0f;
        }
    }
    if (TRANS_B == 0) {
        uint bk = linear_tid >> 4u;
        uint bn0 = (linear_tid & 15u) * 4u;
        uint gk = k_base + bk;
        uint gn0 = tile_n * 64u + bn0;
        if (gk < K && gn0 + 3u < N) {
            uint off = b_base + gk * N + gn0;
            sb[0] = load_w(off + 0u); sb[1] = load_w(off + 1u); sb[2] = load_w(off + 2u); sb[3] = load_w(off + 3u);
        } else {
            sb[0] = 0.0f; sb[1] = 0.0f; sb[2] = 0.0f; sb[3] = 0.0f;
        }
    } else {
        uint bn = linear_tid >> 2u;
        uint bk0 = (linear_tid & 3u) * 4u;
        uint gn = tile_n * 64u + bn;
        uint gk0 = k_base + bk0;
        if (gn < N && gk0 + 3u < K) {
            uint off = b_base + gn * K + gk0;
            sb[0] = load_w(off + 0u); sb[1] = load_w(off + 1u); sb[2] = load_w(off + 2u); sb[3] = load_w(off + 3u);
        } else {
            sb[0] = 0.0f; sb[1] = 0.0f; sb[2] = 0.0f; sb[3] = 0.0f;
        }
    }
}

void commit_static_ab(uint slot, uint linear_tid, float sa[4], float sb[4])
{
    if (TRANS_A == 0) {
        uint am = linear_tid >> 2u;
        uint ak0 = (linear_tid & 3u) * 4u;
        As[slot][ak0 + 0u][am] = sa[0]; As[slot][ak0 + 1u][am] = sa[1];
        As[slot][ak0 + 2u][am] = sa[2]; As[slot][ak0 + 3u][am] = sa[3];
    } else {
        uint ak = linear_tid >> 4u;
        uint am0 = (linear_tid & 15u) * 4u;
        As[slot][ak][am0 + 0u] = sa[0]; As[slot][ak][am0 + 1u] = sa[1];
        As[slot][ak][am0 + 2u] = sa[2]; As[slot][ak][am0 + 3u] = sa[3];
    }
    if (TRANS_B == 0) {
        uint bk = linear_tid >> 4u;
        uint bn0 = (linear_tid & 15u) * 4u;
        Bs[slot][bk][bn0 + 0u] = sb[0]; Bs[slot][bk][bn0 + 1u] = sb[1];
        Bs[slot][bk][bn0 + 2u] = sb[2]; Bs[slot][bk][bn0 + 3u] = sb[3];
    } else {
        uint bn = linear_tid >> 2u;
        uint bk0 = (linear_tid & 3u) * 4u;
        Bs[slot][bk0 + 0u][bn] = sb[0]; Bs[slot][bk0 + 1u][bn] = sb[1];
        Bs[slot][bk0 + 2u][bn] = sb[2]; Bs[slot][bk0 + 3u][bn] = sb[3];
    }
}
"""
    else:
        fetch_fn = r"""
void fetch_static_ab(
    uint linear_tid, uint tile_m, uint tile_n, uint k_base,
    uint M, uint N, uint K, uint a_base, uint b_base,
    out float sa[4], out float sb[4]
)
{
    [ForceUnroll]
    for (uint ld = 0u; ld < 4u; ++ld) {
        uint idx = linear_tid * 4u + ld;
        uint am = idx >> 4u;
        uint ak = idx & 15u;
        uint gm = tile_m * 64u + am;
        uint gk_a = k_base + ak;
        sa[ld] = (gm < M && gk_a < K)
            ? ((TRANS_A == 0) ? load_x(a_base + gm * K + gk_a) : load_x(a_base + gk_a * M + gm))
            : 0.0f;
        uint bk = idx >> 6u;
        uint bn = idx & 63u;
        uint gk_b = k_base + bk;
        uint gn = tile_n * 64u + bn;
        sb[ld] = (gk_b < K && gn < N)
            ? ((TRANS_B == 0) ? load_w(b_base + gk_b * N + gn) : load_w(b_base + gn * K + gk_b))
            : 0.0f;
    }
}

void commit_static_ab(uint slot, uint linear_tid, float sa[4], float sb[4])
{
    [ForceUnroll]
    for (uint ld = 0u; ld < 4u; ++ld) {
        uint idx = linear_tid * 4u + ld;
        As[slot][idx & 15u][idx >> 4u] = sa[ld];
        Bs[slot][idx >> 6u][idx & 63u] = sb[ld];
    }
}
"""

    if dbl_buf:
        loop_code = r"""
    if (num_k_tiles > 0u) {
        float sa[4];
        float sb[4];
        fetch_static_ab(linear_tid, tile_m, tile_n, 0u, M, N, K, a_base, b_base, sa, sb);
        commit_static_ab(0u, linear_tid, sa, sb);
        GroupMemoryBarrierWithGroupSync();

        for (uint kt = 0u; kt + 1u < num_k_tiles; ++kt) {
            uint cs = kt & 1u;
            uint ns = cs ^ 1u;
            fetch_static_ab(linear_tid, tile_m, tile_n, (kt + 1u) * 16u, M, N, K, a_base, b_base, sa, sb);
            [ForceUnroll]
            for (uint kk = 0u; kk < 16u; ++kk) {
                float a0 = As[cs][kk][ty * 4u + 0u];
                float a1 = As[cs][kk][ty * 4u + 1u];
                float a2 = As[cs][kk][ty * 4u + 2u];
                float a3 = As[cs][kk][ty * 4u + 3u];
                float b0 = Bs[cs][kk][tx * 4u + 0u];
                float b1 = Bs[cs][kk][tx * 4u + 1u];
                float b2 = Bs[cs][kk][tx * 4u + 2u];
                float b3 = Bs[cs][kk][tx * 4u + 3u];
                acc00 = fma(a0, b0, acc00); acc01 = fma(a0, b1, acc01); acc02 = fma(a0, b2, acc02); acc03 = fma(a0, b3, acc03);
                acc10 = fma(a1, b0, acc10); acc11 = fma(a1, b1, acc11); acc12 = fma(a1, b2, acc12); acc13 = fma(a1, b3, acc13);
                acc20 = fma(a2, b0, acc20); acc21 = fma(a2, b1, acc21); acc22 = fma(a2, b2, acc22); acc23 = fma(a2, b3, acc23);
                acc30 = fma(a3, b0, acc30); acc31 = fma(a3, b1, acc31); acc32 = fma(a3, b2, acc32); acc33 = fma(a3, b3, acc33);
            }
            commit_static_ab(ns, linear_tid, sa, sb);
            GroupMemoryBarrierWithGroupSync();
        }
        uint ls = (num_k_tiles - 1u) & 1u;
        [ForceUnroll]
        for (uint kk = 0u; kk < 16u; ++kk) {
            float a0 = As[ls][kk][ty * 4u + 0u];
            float a1 = As[ls][kk][ty * 4u + 1u];
            float a2 = As[ls][kk][ty * 4u + 2u];
            float a3 = As[ls][kk][ty * 4u + 3u];
            float b0 = Bs[ls][kk][tx * 4u + 0u];
            float b1 = Bs[ls][kk][tx * 4u + 1u];
            float b2 = Bs[ls][kk][tx * 4u + 2u];
            float b3 = Bs[ls][kk][tx * 4u + 3u];
            acc00 = fma(a0, b0, acc00); acc01 = fma(a0, b1, acc01); acc02 = fma(a0, b2, acc02); acc03 = fma(a0, b3, acc03);
            acc10 = fma(a1, b0, acc10); acc11 = fma(a1, b1, acc11); acc12 = fma(a1, b2, acc12); acc13 = fma(a1, b3, acc13);
            acc20 = fma(a2, b0, acc20); acc21 = fma(a2, b1, acc21); acc22 = fma(a2, b2, acc22); acc23 = fma(a2, b3, acc23);
            acc30 = fma(a3, b0, acc30); acc31 = fma(a3, b1, acc31); acc32 = fma(a3, b2, acc32); acc33 = fma(a3, b3, acc33);
        }
    }
"""
    else:
        loop_code = r"""
    for (uint kt = 0u; kt < num_k_tiles; ++kt) {
        float sa[4];
        float sb[4];
        fetch_static_ab(linear_tid, tile_m, tile_n, kt * 16u, M, N, K, a_base, b_base, sa, sb);
        commit_static_ab(0u, linear_tid, sa, sb);
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll]
        for (uint kk = 0u; kk < 16u; ++kk) {
            float a0 = As[0u][kk][ty * 4u + 0u];
            float a1 = As[0u][kk][ty * 4u + 1u];
            float a2 = As[0u][kk][ty * 4u + 2u];
            float a3 = As[0u][kk][ty * 4u + 3u];
            float b0 = Bs[0u][kk][tx * 4u + 0u];
            float b1 = Bs[0u][kk][tx * 4u + 1u];
            float b2 = Bs[0u][kk][tx * 4u + 2u];
            float b3 = Bs[0u][kk][tx * 4u + 3u];
            acc00 = fma(a0, b0, acc00); acc01 = fma(a0, b1, acc01); acc02 = fma(a0, b2, acc02); acc03 = fma(a0, b3, acc03);
            acc10 = fma(a1, b0, acc10); acc11 = fma(a1, b1, acc11); acc12 = fma(a1, b2, acc12); acc13 = fma(a1, b3, acc13);
            acc20 = fma(a2, b0, acc20); acc21 = fma(a2, b1, acc21); acc22 = fma(a2, b2, acc22); acc23 = fma(a2, b3, acc23);
            acc30 = fma(a3, b0, acc30); acc31 = fma(a3, b1, acc31); acc32 = fma(a3, b2, acc32); acc33 = fma(a3, b3, acc33);
        }
        GroupMemoryBarrierWithGroupSync();
    }
"""

    if dt_c != 0 and even_n:
        bias_pair_0 = "load_bias(gn0)" if has_bias else "0.0f"
        bias_pair_1 = "load_bias(gn0 + 1u)" if has_bias else "0.0f"
        epilogue_store = f"""
    [ForceUnroll]
    for (uint p = 0u; p < 2u; ++p) {{
        uint gn0 = base_n + p * 2u;
        if (gn0 + 1u < N) {{
            float bv0 = {bias_pair_0};
            float bv1 = {bias_pair_1};
            uint j0 = p * 2u;
            uint j1 = j0 + 1u;
            if (base_m + 0u < M) {{ uint o0 = c_base + (base_m + 0u) * N + gn0; store_pair_y(o0, apply_static_gemm_output(r0[j0] + bv0, o0), apply_static_gemm_output(r0[j1] + bv1, o0 + 1u)); }}
            if (base_m + 1u < M) {{ uint o1 = c_base + (base_m + 1u) * N + gn0; store_pair_y(o1, apply_static_gemm_output(r1[j0] + bv0, o1), apply_static_gemm_output(r1[j1] + bv1, o1 + 1u)); }}
            if (base_m + 2u < M) {{ uint o2 = c_base + (base_m + 2u) * N + gn0; store_pair_y(o2, apply_static_gemm_output(r2[j0] + bv0, o2), apply_static_gemm_output(r2[j1] + bv1, o2 + 1u)); }}
            if (base_m + 3u < M) {{ uint o3 = c_base + (base_m + 3u) * N + gn0; store_pair_y(o3, apply_static_gemm_output(r3[j0] + bv0, o3), apply_static_gemm_output(r3[j1] + bv1, o3 + 1u)); }}
        }}
    }}
"""
    else:
        epilogue_store = f"""
    [ForceUnroll]
    for (uint j = 0u; j < 4u; ++j) {{
        uint gn = base_n + j;
        if (gn < N) {{
            float bv = {bias_expr};
            if (base_m + 0u < M) {{ uint o0 = c_base + (base_m + 0u) * N + gn; store_y(o0, apply_static_gemm_output(r0[j] + bv, o0)); }}
            if (base_m + 1u < M) {{ uint o1 = c_base + (base_m + 1u) * N + gn; store_y(o1, apply_static_gemm_output(r1[j] + bv, o1)); }}
            if (base_m + 2u < M) {{ uint o2 = c_base + (base_m + 2u) * N + gn; store_y(o2, apply_static_gemm_output(r2[j] + bv, o2)); }}
            if (base_m + 3u < M) {{ uint o3 = c_base + (base_m + 3u) * N + gn; store_y(o3, apply_static_gemm_output(r3[j] + bv, o3)); }}
        }}
    }}
"""

    bindings_text = "\n".join(bind_lines)
    helpers_text = "\n".join(helper_blocks)
    return f"""import inx_specialization;

{bindings_text}

{shared_decl}
{helpers_text}

float apply_static_epilogue(float v)
{{
    if (ACT_CODE == 1) return max(0.0f, v);
    if (ACT_CODE == 2) {{
        if (v >= 0.0f) {{ float z = exp(-v); return v / (1.0f + z); }}
        float z = exp(v); return (v * z) / (1.0f + z);
    }}
    if (ACT_CODE == 3) {{
        float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
        return 0.5f * v * (1.0f + tanh(clamp(inner, -15.0f, 15.0f)));
    }}
    return v;
}}
{res_fn}
{fetch_fn}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{{
    uint linear_tid = gtid.x;
    uint B_out = uint(B_BATCH);
    uint M = uint(M_ROWS);
    uint N = uint(N_COLS);
    uint K = uint(K_DIM);
    uint tiles_m = uint(TILES_M);
    uint tiles_n = uint(TILES_N);
    uint groups_x = uint(GROUPS_X);

    uint wg = gid.y * groups_x + gid.x;
    uint tiles_mn = tiles_m * tiles_n;
    uint batch = wg / tiles_mn;
    if (batch >= B_out) return;
    uint rem_tile = wg % tiles_mn;
    uint tile_m = rem_tile / tiles_n;
    uint tile_n = rem_tile % tiles_n;

    uint a_base = batch * uint(STRIDE_A_B);
    uint b_base = batch * uint(STRIDE_B_B);
    uint c_base = batch * M * N;

    uint ty = linear_tid >> 4u;
    uint tx = linear_tid & 15u;
    float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
    float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
    float acc20 = 0.0f, acc21 = 0.0f, acc22 = 0.0f, acc23 = 0.0f;
    float acc30 = 0.0f, acc31 = 0.0f, acc32 = 0.0f, acc33 = 0.0f;

    uint num_k_tiles = (K + 15u) >> 4u;
{loop_code}

    float r0[4] = {{ acc00, acc01, acc02, acc03 }};
    float r1[4] = {{ acc10, acc11, acc12, acc13 }};
    float r2[4] = {{ acc20, acc21, acc22, acc23 }};
    float r3[4] = {{ acc30, acc31, acc32, acc33 }};
    uint base_m = tile_m * 64u + ty * 4u;
    uint base_n = tile_n * 64u + tx * 4u;
{epilogue_store}
}}
"""


_SLANG_STATIC_TILED_GEMM = _build_static_tiled_gemm_slang()


def _build_static_skinny_gemm_slang(
    *,
    dt_a: int = 0,
    dt_b: int = 0,
    dt_c: int = 0,
    dt_bias: int = 0,
    dt_res: int = 0,
    has_bias: bool = True,
    has_res: bool = False,
    use_wave_shuffle: bool = False,
    even_n: bool = True,
) -> str:
    decl_x, h_x = _static_buf_elem_helpers("x", "x", dt_a)
    decl_w, h_w = _static_buf_elem_helpers("w", "weight", dt_b)
    bind_lines = [
        f"[[vk::binding(0, 0)]] {decl_x}",
        f"[[vk::binding(1, 0)]] {decl_w}",
    ]
    helper_blocks = [h_x, h_w]
    next_b = 2
    if has_bias:
        decl_bi, h_bi = _static_buf_elem_helpers("bias", "bias_buf", dt_bias)
        bind_lines.append(f"[[vk::binding({next_b}, 0)]] {decl_bi}")
        helper_blocks.append(h_bi)
        next_b += 1
        bias_expr = "load_bias(gn)"
    else:
        bias_expr = "0.0f"
    if has_res:
        decl_rs, h_rs = _static_buf_elem_helpers("res", "residual_buf", dt_res)
        bind_lines.append(f"[[vk::binding({next_b}, 0)]] {decl_rs}")
        helper_blocks.append(h_rs)
        next_b += 1
        res_fn = """
float apply_static_gemm_output(float acc_plus_bias, uint out_idx)
{
    if (HAS_RESIDUAL == 1) return apply_static_epilogue(acc_plus_bias + load_res(out_idx));
    float act_val = apply_static_epilogue(acc_plus_bias);
    if (HAS_RESIDUAL == 2) return act_val + load_res(out_idx);
    return act_val;
}
"""
    else:
        res_fn = """
float apply_static_gemm_output(float acc_plus_bias, uint out_idx)
{
    return apply_static_epilogue(acc_plus_bias);
}
"""
    decl_y, h_y = _static_buf_elem_helpers("y", "y", dt_c, rw=True)
    bind_lines.append(f"[[vk::binding({next_b}, 0)]] {decl_y}")
    helper_blocks.append(h_y)

    red_decl = "" if use_wave_shuffle else "groupshared float sRed[256];"
    if use_wave_shuffle:
        red_body = r"""
        val += WaveReadLaneAt(val, WaveGetLaneIndex() ^ 4u);
        val += WaveReadLaneAt(val, WaveGetLaneIndex() ^ 2u);
        val += WaveReadLaneAt(val, WaveGetLaneIndex() ^ 1u);
"""
    else:
        red_body = r"""
        sRed[linear_tid] = val;
        GroupMemoryBarrierWithGroupSync();
        if (k_lane < 4u) sRed[linear_tid] += sRed[linear_tid + 4u];
        GroupMemoryBarrierWithGroupSync();
        if (k_lane < 2u) sRed[linear_tid] += sRed[linear_tid + 2u];
        GroupMemoryBarrierWithGroupSync();
        if (k_lane == 0u) val = sRed[linear_tid] + sRed[linear_tid + 1u];
        GroupMemoryBarrierWithGroupSync();
"""

    if dt_c != 0 and even_n:
        write_tail = f"""
    GroupMemoryBarrierWithGroupSync();
    for (uint m = 0u; m < M; ++m) {{
        float val = acc[m];
{red_body}
        if (k_lane == 0u) {{
            float out_v = 0.0f;
            if (gn < N) {{
                uint o_idx = c_base + m * N + gn;
                out_v = apply_static_gemm_output(val + {bias_expr}, o_idx);
            }}
            sA[m * 32u + col_local] = out_v;
        }}
    }}
    GroupMemoryBarrierWithGroupSync();
    uint total_pairs = M * 16u;
    for (uint p_idx = linear_tid; p_idx < total_pairs; p_idx += 256u) {{
        uint m = p_idx >> 4u;
        uint c0 = (p_idx & 15u) * 2u;
        uint gn0 = tile_n * 32u + c0;
        if (gn0 + 1u < N) {{
            store_pair_y(c_base + m * N + gn0, sA[m * 32u + c0], sA[m * 32u + c0 + 1u]);
        }}
    }}
"""
    else:
        write_tail = f"""
    for (uint m = 0u; m < M; ++m) {{
        float val = acc[m];
{red_body}
        if (k_lane == 0u && gn < N) {{
            uint o_idx = c_base + m * N + gn;
            store_y(o_idx, apply_static_gemm_output(val + {bias_expr}, o_idx));
        }}
    }}
"""

    bindings_text = "\n".join(bind_lines)
    helpers_text = "\n".join(helper_blocks)
    return f"""import inx_specialization;

{bindings_text}

groupshared float sA[1024];
{red_decl}
{helpers_text}

float apply_static_epilogue(float v)
{{
    if (ACT_CODE == 1) return max(0.0f, v);
    if (ACT_CODE == 2) {{
        if (v >= 0.0f) {{ float z = exp(-v); return v / (1.0f + z); }}
        float z = exp(v); return (v * z) / (1.0f + z);
    }}
    if (ACT_CODE == 3) {{
        float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
        return 0.5f * v * (1.0f + tanh(clamp(inner, -15.0f, 15.0f)));
    }}
    return v;
}}
{res_fn}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{{
    uint linear_tid = gtid.x;
    uint col_local = linear_tid >> 3u;
    uint k_lane = linear_tid & 7u;

    uint B_out = uint(B_BATCH);
    uint M = uint(M_ROWS);
    uint N = uint(N_COLS);
    uint K = uint(K_DIM);
    uint tiles_n = uint(TILES_N);
    uint groups_x = uint(GROUPS_X);

    uint wg = gid.y * groups_x + gid.x;
    if (wg >= B_out * tiles_n) return;
    uint batch = wg / tiles_n;
    uint tile_n = wg % tiles_n;
    uint gn = tile_n * 32u + col_local;

    uint a_base = batch * uint(STRIDE_A_B);
    uint b_base = batch * uint(STRIDE_B_B);
    uint c_base = batch * M * N;

    float acc[16];
    [ForceUnroll]
    for (uint m = 0u; m < 16u; ++m) acc[m] = 0.0f;

    uint a_tile_elems = M * 64u;
    for (uint k_blk = 0u; k_blk < K; k_blk += 64u) {{
        for (uint idx = linear_tid; idx < a_tile_elems; idx += 256u) {{
            uint am = idx >> 6u;
            uint ak = idx & 63u;
            uint gk = k_blk + ak;
            sA[am * 64u + ak] = (gk < K)
                ? ((TRANS_A == 0) ? load_x(a_base + am * K + gk) : load_x(a_base + gk * M + am))
                : 0.0f;
        }}
        GroupMemoryBarrierWithGroupSync();

        if (gn < N) {{
            [ForceUnroll]
            for (uint sub = 0u; sub < 8u; ++sub) {{
                uint kk = sub * 8u + k_lane;
                uint gk = k_blk + kk;
                if (gk < K) {{
                    float vb = (TRANS_B == 0) ? load_w(b_base + gk * N + gn) : load_w(b_base + gn * K + gk);
                    [ForceUnroll]
                    for (uint m = 0u; m < 16u; ++m) {{
                        if (m < M) acc[m] = fma(sA[m * 64u + kk], vb, acc[m]);
                    }}
                }}
            }}
        }}
        GroupMemoryBarrierWithGroupSync();
    }}
{write_tail}
}}
"""


def _build_static_coopmat_gemm_slang(
    sg_size: int,
    *,
    dt_c: int = 0,
    dt_bias: int = 0,
    dt_res: int = 0,
    has_bias: bool = True,
    has_res: bool = False,
    even_n: bool = True,
) -> str:
    num_threads = 4 * int(sg_size)
    decl_x, h_x = _static_buf_elem_helpers("x", "x", 1)
    decl_w, h_w = _static_buf_elem_helpers("w", "weight", 1)
    bind_lines = [
        f"[[vk::binding(0, 0)]] {decl_x}",
        f"[[vk::binding(1, 0)]] {decl_w}",
    ]
    helper_blocks = [h_x, h_w]
    next_b = 2
    if has_bias:
        decl_bi, h_bi = _static_buf_elem_helpers("bias", "bias_buf", dt_bias)
        bind_lines.append(f"[[vk::binding({next_b}, 0)]] {decl_bi}")
        helper_blocks.append(h_bi)
        next_b += 1
        bias_expr = "load_bias(gn)"
    else:
        bias_expr = "0.0f"
    if has_res:
        decl_rs, h_rs = _static_buf_elem_helpers("res", "residual_buf", dt_res)
        bind_lines.append(f"[[vk::binding({next_b}, 0)]] {decl_rs}")
        helper_blocks.append(h_rs)
        next_b += 1
        res_fn = """
float apply_static_gemm_output(float acc_plus_bias, uint out_idx)
{
    if (HAS_RESIDUAL == 1) return apply_static_epilogue(acc_plus_bias + load_res(out_idx));
    float act_val = apply_static_epilogue(acc_plus_bias);
    if (HAS_RESIDUAL == 2) return act_val + load_res(out_idx);
    return act_val;
}
"""
    else:
        res_fn = """
float apply_static_gemm_output(float acc_plus_bias, uint out_idx)
{
    return apply_static_epilogue(acc_plus_bias);
}
"""
    decl_y, h_y = _static_buf_elem_helpers("y", "y", dt_c, rw=True)
    bind_lines.append(f"[[vk::binding({next_b}, 0)]] {decl_y}")
    helper_blocks.append(h_y)

    if dt_c != 0 and even_n:
        b0_e = "load_bias(gn0)" if has_bias else "0.0f"
        b1_e = "load_bias(gn0 + 1u)" if has_bias else "0.0f"
        store_code = f"""
    for (uint pair_idx = linear_tid; pair_idx < 2048u; pair_idx += {num_threads}u) {{
        uint rm = pair_idx >> 5u;
        uint rn0 = (pair_idx & 31u) * 2u;
        uint gm = tile_m * 64u + rm;
        uint gn0 = tile_n * 64u + rn0;
        if (gm < M && gn0 + 1u < N) {{
            uint o0 = c_base + gm * N + gn0;
            store_pair_y(
                o0,
                apply_static_gemm_output(sC[rm * 68u + rn0] + {b0_e}, o0),
                apply_static_gemm_output(sC[rm * 68u + rn0 + 1u] + {b1_e}, o0 + 1u)
            );
        }}
    }}
"""
    else:
        store_code = f"""
    for (uint out_idx = linear_tid; out_idx < 4096u; out_idx += {num_threads}u) {{
        uint rm = out_idx >> 6u;
        uint rn = out_idx & 63u;
        uint gm = tile_m * 64u + rm;
        uint gn = tile_n * 64u + rn;
        if (gm < M && gn < N) {{
            uint o_idx = c_base + gm * N + gn;
            store_y(o_idx, apply_static_gemm_output(sC[rm * 68u + rn] + {bias_expr}, o_idx));
        }}
    }}
"""

    bindings_text = "\n".join(bind_lines)
    helpers_text = "\n".join(helper_blocks)
    return f"""import inx_specialization;

{bindings_text}

groupshared half sA[1536];
groupshared half sB[1152];
groupshared float sC[4352];
{helpers_text}

float apply_static_epilogue(float v)
{{
    if (ACT_CODE == 1) return max(0.0f, v);
    if (ACT_CODE == 2) {{
        if (v >= 0.0f) {{ float z = exp(-v); return v / (1.0f + z); }}
        float z = exp(v); return (v * z) / (1.0f + z);
    }}
    if (ACT_CODE == 3) {{
        float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
        return 0.5f * v * (1.0f + tanh(clamp(inner, -15.0f, 15.0f)));
    }}
    return v;
}}
{res_fn}

typealias CoopMatA = linalg.CoopMat<half, MemoryScope.Subgroup, 16, 16, linalg.CoopMatMatrixUse.MatrixA>;
typealias CoopMatB = linalg.CoopMat<half, MemoryScope.Subgroup, 16, 16, linalg.CoopMatMatrixUse.MatrixB>;
typealias CoopMatC = linalg.CoopMat<float, MemoryScope.Subgroup, 16, 16, linalg.CoopMatMatrixUse.MatrixAccumulator>;

[shader("compute")]
[numthreads({num_threads}, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{{
    uint linear_tid = gtid.x;
    uint B_out = uint(B_BATCH);
    uint M = uint(M_ROWS);
    uint N = uint(N_COLS);
    uint K = uint(K_DIM);
    uint tiles_m = uint(TILES_M);
    uint tiles_n = uint(TILES_N);
    uint groups_x = uint(GROUPS_X);

    uint wg = gid.y * groups_x + gid.x;
    uint tiles_mn = tiles_m * tiles_n;
    uint batch = wg / tiles_mn;
    if (batch >= B_out) return;
    uint rem_tile = wg % tiles_mn;
    uint tile_m = rem_tile / tiles_n;
    uint tile_n = rem_tile % tiles_n;

    uint a_base = batch * uint(STRIDE_A_B);
    uint b_base = batch * uint(STRIDE_B_B);
    uint c_base = batch * M * N;

    uint sg_id = linear_tid / {int(sg_size)}u;
    uint sg_m = sg_id >> 1u;
    uint sg_n = sg_id & 1u;

    CoopMatC acc00 = CoopMatC(0.0f);
    CoopMatC acc01 = CoopMatC(0.0f);
    CoopMatC acc10 = CoopMatC(0.0f);
    CoopMatC acc11 = CoopMatC(0.0f);

    uint num_k_tiles = (K + 15u) >> 4u;
    for (uint kt = 0u; kt < num_k_tiles; ++kt) {{
        uint k_base = kt * 16u;
        for (uint idx = linear_tid; idx < 1024u; idx += {num_threads}u) {{
            uint am = idx >> 4u;
            uint ak = idx & 15u;
            uint gm = tile_m * 64u + am;
            uint gk_a = k_base + ak;
            sA[am * 24u + ak] = (gm < M && gk_a < K)
                ? half((TRANS_A == 0) ? load_x(a_base + gm * K + gk_a) : load_x(a_base + gk_a * M + gm))
                : half(0.0f);
            uint bk = idx >> 6u;
            uint bn = idx & 63u;
            uint gk_b = k_base + bk;
            uint gn = tile_n * 64u + bn;
            sB[bk * 72u + bn] = (gk_b < K && gn < N)
                ? half((TRANS_B == 0) ? load_w(b_base + gk_b * N + gn) : load_w(b_base + gn * K + gk_b))
                : half(0.0f);
        }}
        GroupMemoryBarrierWithGroupSync();

        CoopMatA fragA0 = CoopMatA.Load<linalg.CoopMatMatrixLayout.RowMajor>(sA, (sg_m * 32u) * 24u, 24u);
        CoopMatA fragA1 = CoopMatA.Load<linalg.CoopMatMatrixLayout.RowMajor>(sA, (sg_m * 32u + 16u) * 24u, 24u);
        CoopMatB fragB0 = CoopMatB.Load<linalg.CoopMatMatrixLayout.RowMajor>(sB, sg_n * 32u, 72u);
        CoopMatB fragB1 = CoopMatB.Load<linalg.CoopMatMatrixLayout.RowMajor>(sB, sg_n * 32u + 16u, 72u);

        acc00 = linalg.coopMatMulAdd<float, false, half, half, float, MemoryScope.Subgroup, 16, 16, 16>(fragA0, fragB0, acc00);
        acc01 = linalg.coopMatMulAdd<float, false, half, half, float, MemoryScope.Subgroup, 16, 16, 16>(fragA0, fragB1, acc01);
        acc10 = linalg.coopMatMulAdd<float, false, half, half, float, MemoryScope.Subgroup, 16, 16, 16>(fragA1, fragB0, acc10);
        acc11 = linalg.coopMatMulAdd<float, false, half, half, float, MemoryScope.Subgroup, 16, 16, 16>(fragA1, fragB1, acc11);
        GroupMemoryBarrierWithGroupSync();
    }}

    acc00.Store<linalg.CoopMatMatrixLayout.RowMajor>(sC, (sg_m * 32u) * 68u + sg_n * 32u, 68u);
    acc01.Store<linalg.CoopMatMatrixLayout.RowMajor>(sC, (sg_m * 32u) * 68u + sg_n * 32u + 16u, 68u);
    acc10.Store<linalg.CoopMatMatrixLayout.RowMajor>(sC, (sg_m * 32u + 16u) * 68u + sg_n * 32u, 68u);
    acc11.Store<linalg.CoopMatMatrixLayout.RowMajor>(sC, (sg_m * 32u + 16u) * 68u + sg_n * 32u + 16u, 68u);
    GroupMemoryBarrierWithGroupSync();
{store_code}
}}
"""


def _infer_buf_dt_name(buf: Any, fallback: str) -> str:
    dt = getattr(buf, "dtype", None)
    if isinstance(dt, str) and dt in _AMP_DT_CODE:
        return dt
    return fallback


def build_static_tiled_gemm_op(
    x_buf: Any,
    w_buf: Any,
    bias_buf: Any,
    y_buf: Any,
    *,
    batch: int,
    m_rows: int,
    n_cols: int,
    k_dim: int,
    trans_a: bool = False,
    trans_b: bool = True,
    has_bias: bool = True,
    act_code: int = 0,
    residual_buf: Any = None,
    residual_mode: int = 0,
    stride_a_b: int | None = None,
    stride_b_b: int | None = None,
    dt_a: str = "float32",
    dt_b: str = "float32",
    dt_c: str = "float32",
    dt_bias: str | None = None,
    dt_residual: str | None = None,
    program_source: Any = None,
) -> tuple[compute.Kernel, tuple] | None:
    """Build a specialized static-shape GEMM (Skinny / CoopMat / Vectorized Double-Buffered Tiled) for GpuForward / Plan."""
    if batch <= 0 or m_rows <= 0 or n_cols <= 0 or k_dim <= 0:
        return None
    ca = _static_dt_code(dt_a)
    cb = _static_dt_code(dt_b)
    cc = _static_dt_code(dt_c)
    cbi = _static_dt_code(_infer_buf_dt_name(bias_buf, dt_c) if dt_bias is None else dt_bias) if has_bias else 0
    res_code = int(residual_mode) if residual_buf is not None else 0
    has_res = res_code != 0 and residual_buf is not None
    crs = _static_dt_code(_infer_buf_dt_name(residual_buf, dt_c) if dt_residual is None else dt_residual) if has_res else 0
    even_n = (int(n_cols) & 1) == 0
    if cc != 0 and not even_n:
        # Unaligned odd-N 16-bit writes use half-word CAS rather than complete_writes.
        complete_y: tuple[str, ...] = ()
    else:
        complete_y = ("y",)

    sab = (int(m_rows) * int(k_dim)) if stride_a_b is None else int(stride_a_b)
    sbb = 0 if stride_b_b is None else int(stride_b_b)

    inputs: list[Any] = [x_buf, w_buf]
    if has_bias:
        inputs.append(bias_buf)
    if has_res:
        inputs.append(residual_buf)
    y_idx = len(inputs)
    read_idx = tuple(range(len(inputs))) if complete_y else (*range(len(inputs)), y_idx)
    write_idx = (y_idx,)

    if 1 <= int(m_rows) < 16:
        tiles_n = max(1, (int(n_cols) + 31) // 32)
        groups = _workgroups(max(1, int(batch) * tiles_n))
        use_shuf = _can_use_sub_row_shuffle(8) if program_source is None else False
        consts = {
            "B_BATCH": int(batch),
            "M_ROWS": int(m_rows),
            "N_COLS": int(n_cols),
            "K_DIM": int(k_dim),
            "TRANS_A": 1 if trans_a else 0,
            "TRANS_B": 1 if trans_b else 0,
            "HAS_BIAS": 1 if has_bias else 0,
            "ACT_CODE": int(act_code),
            "HAS_RESIDUAL": res_code,
            "TILES_N": int(tiles_n),
            "GROUPS_X": int(groups[0]),
            "STRIDE_A_B": sab,
            "STRIDE_B_B": sbb,
        }
        src = _build_static_skinny_gemm_slang(
            dt_a=ca,
            dt_b=cb,
            dt_c=cc,
            dt_bias=cbi,
            dt_res=crs,
            has_bias=bool(has_bias),
            has_res=has_res,
            use_wave_shuffle=use_shuf,
            even_n=even_n,
        )
        name = f"static_skinny_gemm_a{ca}b{cb}c{cc}_bi{int(bool(has_bias))}{cbi}_r{int(has_res)}{crs}_w{int(use_shuf)}"
        kern = _resolve_static_kernel(
            (name, even_n, *sorted(consts.items())),
            name,
            src,
            constants=consts,
            complete_writes=complete_y,
            program_source=program_source,
            work_read_indices=read_idx,
            work_write_indices=write_idx,
        )
        if kern is None:
            return None
        return kern, (*inputs, y_buf, *groups)

    tiles_m = max(1, (int(m_rows) + 63) // 64)
    tiles_n = max(1, (int(n_cols) + 63) // 64)
    groups = _workgroups(max(1, int(batch) * tiles_m * tiles_n))
    consts = {
        "B_BATCH": int(batch),
        "M_ROWS": int(m_rows),
        "N_COLS": int(n_cols),
        "K_DIM": int(k_dim),
        "TRANS_A": 1 if trans_a else 0,
        "TRANS_B": 1 if trans_b else 0,
        "HAS_BIAS": 1 if has_bias else 0,
        "ACT_CODE": int(act_code),
        "HAS_RESIDUAL": res_code,
        "TILES_M": int(tiles_m),
        "TILES_N": int(tiles_n),
        "GROUPS_X": int(groups[0]),
        "STRIDE_A_B": sab,
        "STRIDE_B_B": sbb,
    }

    coop_ok, coop_sg = (
        _can_use_coopmat_gemm()
        if (program_source is None and ca == 1 and cb == 1 and m_rows >= 16 and n_cols >= 16 and k_dim >= 16)
        else (False, 0)
    )
    if coop_ok:
        src = _build_static_coopmat_gemm_slang(
            coop_sg,
            dt_c=cc,
            dt_bias=cbi,
            dt_res=crs,
            has_bias=bool(has_bias),
            has_res=has_res,
            even_n=even_n,
        )
        name = f"static_coopmat_gemm_sg{coop_sg}_c{cc}_bi{int(bool(has_bias))}{cbi}_r{int(has_res)}{crs}"
        kern = _resolve_static_kernel(
            (name, even_n, *sorted(consts.items())),
            name,
            src,
            constants=consts,
            complete_writes=complete_y,
            program_source=program_source,
            work_read_indices=read_idx,
            work_write_indices=write_idx,
        )
        if kern is not None:
            return kern, (*inputs, y_buf, *groups)

    dbl_buf = (_max_wg_storage_bytes() >= 17000) if program_source is None else False
    aligned4 = (int(k_dim) & 3) == 0 and (int(n_cols) & 3) == 0 and (not trans_a or (int(m_rows) & 3) == 0)
    src = _build_static_tiled_gemm_slang(
        dt_a=ca,
        dt_b=cb,
        dt_c=cc,
        dt_bias=cbi,
        dt_res=crs,
        has_bias=bool(has_bias),
        has_res=has_res,
        dbl_buf=dbl_buf,
        aligned4=aligned4,
        even_n=even_n,
    )
    is_legacy_f32 = ca == 0 and cb == 0 and cc == 0 and cbi == 0 and crs == 0 and not dbl_buf and not aligned4
    name = (
        "static_tiled_gemm"
        if is_legacy_f32 and has_bias and has_res
        else f"static_tiled_gemm_a{ca}b{cb}c{cc}_bi{int(bool(has_bias))}{cbi}_r{int(has_res)}{crs}_d{int(dbl_buf)}_v{int(aligned4)}"
    )
    kern = _resolve_static_kernel(
        (name, even_n, *sorted(consts.items())),
        name,
        src,
        constants=consts,
        complete_writes=complete_y,
        program_source=program_source,
        work_read_indices=read_idx,
        work_write_indices=write_idx,
    )
    if kern is None and program_source is not None and ca == 0 and cb == 0 and cc == 0:
        kern = _resolve_static_kernel(
            ("static_tiled_gemm", *sorted(consts.items())),
            "static_tiled_gemm",
            _SLANG_STATIC_TILED_GEMM,
            constants=consts,
            complete_writes=complete_y,
            program_source=program_source,
            work_read_indices=read_idx,
            work_write_indices=write_idx,
        )
    if kern is None:
        return None
    return kern, (*inputs, y_buf, *groups)


def _build_static_col_sum_slang(use_wave: bool) -> str:
    return (
        """import inx_specialization;

[[vk::binding(0, 0)]] StructuredBuffer<float> dy;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> db;
"""
        + _slang_wave_reduce_prelude(use_wave)
        + r"""
[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint lane = gtid.x;
    uint col = gid.y * uint(GROUPS_X) + gid.x;
    uint rows = uint(M_ROWS);
    uint cols = uint(N_COLS);
    if (col >= cols) return;

    float acc = 0.0f;
    for (uint r = lane; r < rows; r += 256u) {
        acc += dy[r * cols + col];
    }
    float total = wg_reduce_sum_a(acc, lane);
    if (lane == 0u) {
        db[col] = total;
    }
}
"""
    )


_SLANG_STATIC_COL_SUM = _build_static_col_sum_slang(False)


def build_static_col_sum_op(
    dy_buf: Any,
    db_buf: Any,
    *,
    rows: int,
    cols: int,
    program_source: Any = None,
) -> tuple[compute.Kernel, tuple] | None:
    """Build a 256-thread wave/shared column reduction for Linear/Norm pull_db on GPU."""
    groups = _workgroups(max(1, cols))
    consts = {
        "M_ROWS": int(rows),
        "N_COLS": int(cols),
        "GROUPS_X": int(groups[0]),
    }
    use_wave = _can_use_wave_arith() if program_source is None else False
    name = "static_col_sum_wave" if use_wave else "static_col_sum"
    kern = _resolve_static_kernel(
        (name, *sorted(consts.items())),
        name,
        _build_static_col_sum_slang(use_wave),
        constants=consts,
        complete_writes=("db",),
        program_source=program_source,
        work_read_indices=(0,),
        work_write_indices=(1,),
    )
    if kern is None:
        return None
    return kern, (dy_buf, db_buf, *groups)
