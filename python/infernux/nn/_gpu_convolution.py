"""GPU convolution and pooling, including static implicit-GEMM builders."""

from __future__ import annotations

from typing import Any, Sequence
import math

import numpy as np

from infernux import compute

from ._gpu_runtime import (
    _alloc_amp_output,
    _can_use_wave_arith,
    _get_cached_kernel,
    _resolve_static_kernel,
    _SLANG_TENSOR_IO,
    _slang_wave_reduce_prelude,
    _tensor_amp_gpu,
    _tensor_f32_gpu,
    _workgroups,
    _workgroups_threads,
    _wrap_amp_output,
    _wrap_reentrant_gpu_op,
)
from ._gpu_slang import builtin_slang
from ._gpu_tensor_kernels import (
    _as_f32_word_view,
    _as_u32_word_view,
    _launch_push,
    _pack_push_meta,
    _slang_push_meta_decl,
    alloc_gpu_slab,
    recycle_gpu_slab,
)
from .dtypes import DType, float32 as _f32, int32 as _i32


def _parse_static_conv_geometry(
    in_shape: Sequence[int],
    weight_shape: Sequence[int],
    out_shape: Sequence[int],
    options: Sequence[Any],
) -> dict[str, int] | None:
    if len(in_shape) == 4 and len(weight_shape) == 4 and len(out_shape) == 4:
        b_sz, ci, ih, iw = (int(v) for v in in_shape)
        co, cig, kh, kw = (int(v) for v in weight_shape)
        _, _, oh, ow = (int(v) for v in out_shape)
        if len(options) == 5:
            sh, sw, dh, dw, groups = (int(v) for v in options)
            pt = pl = 0
        elif len(options) == 7:
            sh, sw, dh, dw, groups, pt, pl = (int(v) for v in options)
        elif len(options) >= 9:
            sh, sw, dh, dw, groups, pt, _, pl, _ = (int(v) for v in options[:9])
        else:
            return None
        id_in, od, kd, sd, dd, pd = 1, 1, 1, 1, 1, 0
    elif len(in_shape) == 5 and len(weight_shape) == 5 and len(out_shape) == 5:
        b_sz, ci, id_in, ih, iw = (int(v) for v in in_shape)
        co, cig, kd, kh, kw = (int(v) for v in weight_shape)
        _, _, od, oh, ow = (int(v) for v in out_shape)
        if len(options) < 10:
            return None
        sd, sh, sw, dd, dh, dw, groups, pd, pt, pl = (int(v) for v in options[:10])
    else:
        return None
    if groups <= 0 or ci != cig * groups or co % groups != 0:
        return None
    return {
        "B_SZ": b_sz,
        "CI": ci,
        "CO": co,
        "GROUPS_C": groups,
        "CIG": cig,
        "COG": co // groups,
        "ID": id_in,
        "IH": ih,
        "IW": iw,
        "OD": od,
        "OH": oh,
        "OW": ow,
        "KD": kd,
        "KH": kh,
        "KW": kw,
        "SD": sd,
        "SH": sh,
        "SW": sw,
        "DD": dd,
        "DH": dh,
        "DW": dw,
        "PD": pd,
        "PH": pt,
        "PW": pl,
    }


def _build_static_conv_fwd_slang(*, has_bias: bool, has_res: bool) -> str:
    bind_lines = [
        "[[vk::binding(0, 0)]] StructuredBuffer<float> x;",
        "[[vk::binding(1, 0)]] StructuredBuffer<float> w;",
    ]
    nb = 2
    if has_bias:
        bind_lines.append(f"[[vk::binding({nb}, 0)]] StructuredBuffer<float> b_buf;")
        nb += 1
        bias_expr = "b_buf[co]"
    else:
        bias_expr = "0.0f"
    if has_res:
        bind_lines.append(f"[[vk::binding({nb}, 0)]] StructuredBuffer<float> res_buf;")
        nb += 1
        res_fn = """
float apply_conv_output(float val, uint out_idx)
{
    if (HAS_RESIDUAL == 1) return apply_conv_act(val + res_buf[out_idx]);
    float av = apply_conv_act(val);
    if (HAS_RESIDUAL == 2) return av + res_buf[out_idx];
    return av;
}
"""
    else:
        res_fn = """
float apply_conv_output(float val, uint out_idx)
{
    return apply_conv_act(val);
}
"""
    bind_lines.append(f"[[vk::binding({nb}, 0)]] RWStructuredBuffer<float> y;")
    binds_str = "\n".join(bind_lines)
    return f"""import inx_specialization;

{binds_str}

groupshared float As[16][65];
groupshared float Bs[16][65];

float apply_conv_act(float v)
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
    uint out_sp = uint(OD) * uint(OH) * uint(OW);
    uint M = uint(B_SZ) * out_sp;
    uint N = uint(COG);
    uint k_sp = uint(KD) * uint(KH) * uint(KW);
    uint K = uint(CIG) * k_sp;
    uint tiles_m = uint(TILES_M);
    uint tiles_n = uint(TILES_N);

    uint wg = gid.y * uint(GROUPS_X) + gid.x;
    uint tiles_mn = tiles_m * tiles_n;
    uint grp = wg / tiles_mn;
    if (grp >= uint(GROUPS_C)) return;
    uint rem_t = wg % tiles_mn;
    uint tile_m = rem_t / tiles_n;
    uint tile_n = rem_t % tiles_n;

    uint ty = linear_tid >> 4u;
    uint tx = linear_tid & 15u;
    float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
    float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
    float acc20 = 0.0f, acc21 = 0.0f, acc22 = 0.0f, acc23 = 0.0f;
    float acc30 = 0.0f, acc31 = 0.0f, acc32 = 0.0f, acc33 = 0.0f;

    uint in_sp = uint(ID) * uint(IH) * uint(IW);
    uint num_k_tiles = (K + 15u) >> 4u;
    for (uint kt = 0u; kt < num_k_tiles; ++kt) {{
        uint k_base = kt * 16u;
        [ForceUnroll]
        for (uint ld = 0u; ld < 4u; ++ld) {{
            uint idx = linear_tid * 4u + ld;
            uint am = idx >> 4u;
            uint ak = idx & 15u;
            uint gm = tile_m * 64u + am;
            uint gk = k_base + ak;
            float va = 0.0f;
            if (gm < M && gk < K) {{
                uint b = gm / out_sp;
                uint sp = gm % out_sp;
                uint ow = sp % uint(OW);
                uint oh = (sp / uint(OW)) % uint(OH);
                uint od = sp / (uint(OH) * uint(OW));
                uint cig = gk / k_sp;
                uint kr = gk % k_sp;
                uint kw = kr % uint(KW);
                uint kh = (kr / uint(KW)) % uint(KH);
                uint kd = kr / (uint(KH) * uint(KW));
                int id_i = int(od * uint(SD) + kd * uint(DD)) - PD;
                int ih_i = int(oh * uint(SH) + kh * uint(DH)) - PH;
                int iw_i = int(ow * uint(SW) + kw * uint(DW)) - PW;
                if (id_i >= 0 && uint(id_i) < uint(ID) && ih_i >= 0 && uint(ih_i) < uint(IH) && iw_i >= 0 && uint(iw_i) < uint(IW)) {{
                    uint cin = grp * uint(CIG) + cig;
                    va = x[((b * uint(CI) + cin) * in_sp) + (uint(id_i) * uint(IH) + uint(ih_i)) * uint(IW) + uint(iw_i)];
                }}
            }}
            As[ak][am] = va;

            uint bk = idx >> 6u;
            uint bn = idx & 63u;
            uint gk_b = k_base + bk;
            uint gn = tile_n * 64u + bn;
            Bs[bk][bn] = (gk_b < K && gn < N) ? w[(grp * N + gn) * K + gk_b] : 0.0f;
        }}
        GroupMemoryBarrierWithGroupSync();

        [ForceUnroll]
        for (uint kk = 0u; kk < 16u; ++kk) {{
            float a0 = As[kk][ty * 4u + 0u];
            float a1 = As[kk][ty * 4u + 1u];
            float a2 = As[kk][ty * 4u + 2u];
            float a3 = As[kk][ty * 4u + 3u];
            float b0 = Bs[kk][tx * 4u + 0u];
            float b1 = Bs[kk][tx * 4u + 1u];
            float b2 = Bs[kk][tx * 4u + 2u];
            float b3 = Bs[kk][tx * 4u + 3u];
            acc00 = fma(a0, b0, acc00); acc01 = fma(a0, b1, acc01); acc02 = fma(a0, b2, acc02); acc03 = fma(a0, b3, acc03);
            acc10 = fma(a1, b0, acc10); acc11 = fma(a1, b1, acc11); acc12 = fma(a1, b2, acc12); acc13 = fma(a1, b3, acc13);
            acc20 = fma(a2, b0, acc20); acc21 = fma(a2, b1, acc21); acc22 = fma(a2, b2, acc22); acc23 = fma(a2, b3, acc23);
            acc30 = fma(a3, b0, acc30); acc31 = fma(a3, b1, acc31); acc32 = fma(a3, b2, acc32); acc33 = fma(a3, b3, acc33);
        }}
        GroupMemoryBarrierWithGroupSync();
    }}

    float r0[4] = {{ acc00, acc01, acc02, acc03 }};
    float r1[4] = {{ acc10, acc11, acc12, acc13 }};
    float r2[4] = {{ acc20, acc21, acc22, acc23 }};
    float r3[4] = {{ acc30, acc31, acc32, acc33 }};
    uint base_m = tile_m * 64u + ty * 4u;
    uint base_n = tile_n * 64u + tx * 4u;

    [ForceUnroll]
    for (uint j = 0u; j < 4u; ++j) {{
        uint gn = base_n + j;
        if (gn < N) {{
            uint co = grp * N + gn;
            float bv = {bias_expr};
            if (base_m + 0u < M) {{ uint m0 = base_m + 0u; uint o0 = ((m0 / out_sp) * uint(CO) + co) * out_sp + (m0 % out_sp); y[o0] = apply_conv_output(r0[j] + bv, o0); }}
            if (base_m + 1u < M) {{ uint m1 = base_m + 1u; uint o1 = ((m1 / out_sp) * uint(CO) + co) * out_sp + (m1 % out_sp); y[o1] = apply_conv_output(r1[j] + bv, o1); }}
            if (base_m + 2u < M) {{ uint m2 = base_m + 2u; uint o2 = ((m2 / out_sp) * uint(CO) + co) * out_sp + (m2 % out_sp); y[o2] = apply_conv_output(r2[j] + bv, o2); }}
            if (base_m + 3u < M) {{ uint m3 = base_m + 3u; uint o3 = ((m3 / out_sp) * uint(CO) + co) * out_sp + (m3 % out_sp); y[o3] = apply_conv_output(r3[j] + bv, o3); }}
        }}
    }}
}}
"""


_SLANG_STATIC_CONV_DX = builtin_slang("conv_dx")


_SLANG_STATIC_CONV_DW = builtin_slang("conv_dw")


def _build_static_conv_db_slang(use_wave: bool) -> str:
    return (
        """import inx_specialization;

[[vk::binding(0, 0)]] StructuredBuffer<float> dy;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> db;
"""
        + _slang_wave_reduce_prelude(use_wave)
        + r"""
[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint lane = gtid.x;
    uint co = gid.y * uint(GROUPS_X) + gid.x;
    uint CO_c = uint(CO);
    if (co >= CO_c) return;
    uint out_sp = uint(OUT_SP);
    uint total = uint(B_SZ) * out_sp;

    float acc = 0.0f;
    for (uint idx = lane; idx < total; idx += 256u) {
        uint b = idx / out_sp;
        uint sp = idx % out_sp;
        acc += dy[(b * CO_c + co) * out_sp + sp];
    }
    float sum_v = wg_reduce_sum_a(acc, lane);
    if (lane == 0u) db[co] = sum_v;
}
"""
    )


def build_static_conv_fwd_op(
    x_buf: Any,
    w_buf: Any,
    b_buf: Any,
    y_buf: Any,
    *,
    in_shape: Sequence[int],
    weight_shape: Sequence[int],
    out_shape: Sequence[int],
    options: Sequence[Any],
    has_bias: bool = True,
    act_code: int = 0,
    residual_buf: Any = None,
    residual_mode: int = 0,
    program_source: Any = None,
) -> tuple[compute.Kernel, tuple] | None:
    """Build 2D/3D shared-memory tiled Implicit-GEMM convolution forward operation (zero im2col allocation)."""
    geom = _parse_static_conv_geometry(in_shape, weight_shape, out_shape, options)
    if geom is None:
        return None
    m_conv = geom["B_SZ"] * geom["OD"] * geom["OH"] * geom["OW"]
    n_conv = geom["COG"]
    if m_conv <= 0 or n_conv <= 0:
        return None
    tiles_m = max(1, (m_conv + 63) // 64)
    tiles_n = max(1, (n_conv + 63) // 64)
    groups = _workgroups(max(1, geom["GROUPS_C"] * tiles_m * tiles_n))
    res_code = int(residual_mode) if residual_buf is not None else 0
    has_res = res_code != 0 and residual_buf is not None
    consts = {
        **geom,
        "ACT_CODE": int(act_code),
        "HAS_RESIDUAL": res_code,
        "TILES_M": int(tiles_m),
        "TILES_N": int(tiles_n),
        "GROUPS_X": int(groups[0]),
    }
    inputs: list[Any] = [x_buf, w_buf]
    if has_bias:
        inputs.append(b_buf)
    if has_res:
        inputs.append(residual_buf)
    read_idx = tuple(range(len(inputs)))
    write_idx = (len(inputs),)
    name = f"static_conv_fwd_bi{int(bool(has_bias))}_r{int(has_res)}"
    kern = _resolve_static_kernel(
        (name, *sorted(consts.items())),
        name,
        _build_static_conv_fwd_slang(has_bias=bool(has_bias), has_res=has_res),
        constants=consts,
        complete_writes=("y",),
        program_source=program_source,
        work_read_indices=read_idx,
        work_write_indices=write_idx,
    )
    if kern is None:
        return None
    return kern, (*inputs, y_buf, *groups)


def build_static_conv_dx_op(
    dy_buf: Any,
    w_buf: Any,
    dx_buf: Any,
    *,
    in_shape: Sequence[int],
    weight_shape: Sequence[int],
    out_shape: Sequence[int],
    options: Sequence[Any],
    program_source: Any = None,
) -> tuple[compute.Kernel, tuple] | None:
    """Build 2D/3D shared-memory tiled Implicit-GEMM convolution input-gradient operation (zero atomics, zero col2im)."""
    geom = _parse_static_conv_geometry(in_shape, weight_shape, out_shape, options)
    if geom is None:
        return None
    m_dx = geom["B_SZ"] * geom["ID"] * geom["IH"] * geom["IW"]
    n_dx = geom["CIG"]
    if m_dx <= 0 or n_dx <= 0:
        return None
    tiles_m = max(1, (m_dx + 63) // 64)
    tiles_n = max(1, (n_dx + 63) // 64)
    groups = _workgroups(max(1, geom["GROUPS_C"] * tiles_m * tiles_n))
    consts = {
        **geom,
        "TILES_M": int(tiles_m),
        "TILES_N": int(tiles_n),
        "GROUPS_X": int(groups[0]),
    }
    kern = _resolve_static_kernel(
        ("static_conv_dx", *sorted(consts.items())),
        "static_conv_dx",
        _SLANG_STATIC_CONV_DX,
        constants=consts,
        complete_writes=("dx",),
        program_source=program_source,
        work_read_indices=(0, 1),
        work_write_indices=(2,),
    )
    if kern is None:
        return None
    return kern, (dy_buf, w_buf, dx_buf, *groups)


def build_static_conv_dw_op(
    x_buf: Any,
    dy_buf: Any,
    dw_buf: Any,
    *,
    in_shape: Sequence[int],
    weight_shape: Sequence[int],
    out_shape: Sequence[int],
    options: Sequence[Any],
    program_source: Any = None,
) -> tuple[compute.Kernel, tuple] | None:
    """Build 2D/3D shared-memory tiled Implicit-GEMM convolution weight-gradient operation (zero atomics, zero im2col)."""
    geom = _parse_static_conv_geometry(in_shape, weight_shape, out_shape, options)
    if geom is None:
        return None
    m_dw = geom["COG"]
    n_dw = geom["CIG"] * geom["KD"] * geom["KH"] * geom["KW"]
    if m_dw <= 0 or n_dw <= 0:
        return None
    tiles_m = max(1, (m_dw + 63) // 64)
    tiles_n = max(1, (n_dw + 63) // 64)
    groups = _workgroups(max(1, geom["GROUPS_C"] * tiles_m * tiles_n))
    consts = {
        **geom,
        "TILES_M": int(tiles_m),
        "TILES_N": int(tiles_n),
        "GROUPS_X": int(groups[0]),
    }
    kern = _resolve_static_kernel(
        ("static_conv_dw", *sorted(consts.items())),
        "static_conv_dw",
        _SLANG_STATIC_CONV_DW,
        constants=consts,
        complete_writes=("dw",),
        program_source=program_source,
        work_read_indices=(0, 1),
        work_write_indices=(2,),
    )
    if kern is None:
        return None
    return kern, (x_buf, dy_buf, dw_buf, *groups)


def build_static_conv_db_op(
    dy_buf: Any,
    db_buf: Any,
    *,
    out_shape: Sequence[int],
    program_source: Any = None,
) -> tuple[compute.Kernel, tuple] | None:
    """Build 256-thread wave/shared reduction for 2D/3D convolution bias gradient."""
    if len(out_shape) < 3:
        return None
    b_sz = int(out_shape[0])
    co = int(out_shape[1])
    out_sp = math.prod(int(s) for s in out_shape[2:])
    if co <= 0 or b_sz * out_sp <= 0:
        return None
    groups = _workgroups(max(1, co))
    consts = {
        "B_SZ": b_sz,
        "CO": co,
        "OUT_SP": int(out_sp),
        "GROUPS_X": int(groups[0]),
    }
    use_wave = _can_use_wave_arith() if program_source is None else False
    name = "static_conv_db_wave" if use_wave else "static_conv_db"
    kern = _resolve_static_kernel(
        (name, *sorted(consts.items())),
        name,
        _build_static_conv_db_slang(use_wave),
        constants=consts,
        complete_writes=("db",),
        program_source=program_source,
        work_read_indices=(0,),
        work_write_indices=(1,),
    )
    if kern is None:
        return None
    return kern, (dy_buf, db_buf, *groups)


def _pad3(seq: Sequence[int], fill: int) -> tuple[int, int, int]:
    vals = tuple(int(v) for v in seq)
    if len(vals) == 1:
        return (fill, fill, vals[0])
    if len(vals) == 2:
        return (fill, vals[0], vals[1])
    if len(vals) == 3:
        return (vals[0], vals[1], vals[2])
    raise ValueError(f"Expected 1D, 2D, or 3D spatial tuple, got length {len(vals)}")


_SLANG_IM2COL_ND = (
    _slang_push_meta_decl(7)
    + builtin_slang("conv_im2col_nd")
)


def _build_slang_col2im_nd(dt_out: int = 0) -> str:
    out_t = "float" if dt_out == 0 else "uint"
    store_stmt = "img[idx] = acc;" if dt_out == 0 else f"tio_store_unaligned16(img, idx, acc, {dt_out});"
    return (
        _slang_push_meta_decl(7)
        + (_SLANG_TENSOR_IO if dt_out != 0 else "")
        + f"""
[[vk::binding(0, 0)]] StructuredBuffer<float> cols;
[[vk::binding(1, 0)]] RWStructuredBuffer<{out_t}> img;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{{
    uint idx = tid.x + tid.y * meta_u(8u) * 256u;
    uint total = meta_u(0u);
    if (idx >= total) return;

    uint C = meta_u(2u);
    uint C_g = meta_u(4u);
    uint win_sp = meta_u(5u);
    uint k_sp = meta_u(6u);
    uint k_prod = meta_u(7u);

    uint ID = meta_u(9u), IH = meta_u(10u), IW = meta_u(11u);
    uint OD = meta_u(12u), OH = meta_u(13u), OW = meta_u(14u);
    uint KD = meta_u(15u), KH = meta_u(16u), KW = meta_u(17u);
    uint SD = meta_u(18u), SH = meta_u(19u), SW = meta_u(20u);
    int PD = meta_i(21u), PH = meta_i(22u), PW = meta_i(23u);
    uint DD = meta_u(24u), DH = meta_u(25u), DW = meta_u(26u);

    uint img_sp = ID * IH * IW;
    uint sp = idx % img_sp;
    uint bc = idx / img_sp;
    uint c = bc % C;
    uint b = bc / C;
    uint grp = c / C_g;
    uint cg = c % C_g;

    uint iw = sp % IW;
    uint ih = (sp / IW) % IH;
    uint id_i = sp / (IH * IW);

    uint groups = C / C_g;
    uint col_bg_base = (b * groups + grp) * win_sp * k_prod;
    float acc = 0.0f;

    for (uint kd = 0u; kd < KD; ++kd) {{
        int nd = int(id_i) + PD - int(kd * DD);
        if (nd < 0 || (uint(nd) % SD) != 0u) continue;
        uint od = uint(nd) / SD;
        if (od >= OD) continue;
        for (uint kh = 0u; kh < KH; ++kh) {{
            int nh = int(ih) + PH - int(kh * DH);
            if (nh < 0 || (uint(nh) % SH) != 0u) continue;
            uint oh = uint(nh) / SH;
            if (oh >= OH) continue;
            for (uint kw = 0u; kw < KW; ++kw) {{
                int nw = int(iw) + PW - int(kw * DW);
                if (nw < 0 || (uint(nw) % SW) != 0u) continue;
                uint ow = uint(nw) / SW;
                if (ow >= OW) continue;
                uint osp = (od * OH + oh) * OW + ow;
                uint k_lin = cg * k_sp + (kd * KH + kh) * KW + kw;
                acc += cols[col_bg_base + osp * k_prod + k_lin];
            }}
        }}
    }}
    {store_stmt}
}}
"""
    )


_SLANG_COL2IM_ND = _build_slang_col2im_nd(0)


@_wrap_reentrant_gpu_op
def gpu_im2col_nd(
    x_f32: Any,
    in_dims: Sequence[int],
    out_dims: Sequence[int],
    k_dims: Sequence[int],
    s_dims: Sequence[int],
    p_dims: Sequence[int],
    d_dims: Sequence[int],
    groups_c: int,
):
    from ._tensor import Tensor

    xf, x_tmp = _tensor_f32_gpu(x_f32)
    B, Cin = xf.shape[:2]
    g_cnt = max(1, int(groups_c))
    cin_g = Cin // g_cnt
    out_sp = math.prod(int(v) for v in out_dims)
    k_sp = math.prod(int(v) for v in k_dims)
    k_prod = cin_g * k_sp
    total = B * g_cnt * out_sp * k_prod
    out_shape = (B, g_cnt, out_sp, k_prod)
    if total == 0:
        if x_tmp:
            xf._data._close(flush=False)
        return Tensor.zeros(out_shape, dtype=_f32, device="gpu")

    id3 = _pad3(in_dims, 1)
    od3 = _pad3(out_dims, 1)
    kd3 = _pad3(k_dims, 1)
    sd3 = _pad3(s_dims, 1)
    pd3 = _pad3(p_dims, 0)
    dd3 = _pad3(d_dims, 1)

    out_buf = compute.Buffer._empty(shape=max(1, total), dtype=np.float32, device="gpu")
    xv, cx = _as_f32_word_view(xf._data, max(1, xf.numel()))
    groups = _workgroups_threads(total, 256)
    pc_bytes = _pack_push_meta(
        (total, B, Cin, g_cnt, cin_g, out_sp, k_sp, k_prod, groups[0], *id3, *od3, *kd3, *sd3, *pd3, *dd3, 0),
        7,
    )
    kern = _get_cached_kernel(("im2col_nd_pc",), "im2col_nd_pc", _SLANG_IM2COL_ND, complete_writes=("cols",))
    try:
        _launch_push(kern, (xv, out_buf), groups, push_constants=pc_bytes)
    finally:
        if cx:
            xv._close(flush=False)
        if x_tmp:
            xf._data._close(flush=False)
    out_t = Tensor._from_buffer(out_buf, out_shape, dtype_desc=_f32)
    out_buf._close(flush=False)
    return out_t


@_wrap_reentrant_gpu_op
def gpu_col2im_nd(
    cols_f32: Any,
    batch: int,
    channels: int,
    img_dims: Sequence[int],
    win_dims: Sequence[int],
    k_dims: Sequence[int],
    s_dims: Sequence[int],
    p_dims: Sequence[int],
    d_dims: Sequence[int],
    groups_c: int,
    out_dtype: DType,
):
    from ._tensor import Tensor

    cf, c_tmp = _tensor_f32_gpu(cols_f32)
    B = int(batch)
    C = int(channels)
    g_cnt = max(1, int(groups_c))
    c_g = C // g_cnt
    img_sp = math.prod(int(v) for v in img_dims)
    win_sp = math.prod(int(v) for v in win_dims)
    k_sp = math.prod(int(v) for v in k_dims)
    k_prod = c_g * k_sp
    total = B * C * img_sp
    out_shape = (B, C, *(int(v) for v in img_dims))
    if total == 0:
        if c_tmp:
            cf._data._close(flush=False)
        return Tensor.zeros(out_shape, dtype=out_dtype, device="gpu")

    id3 = _pad3(img_dims, 1)
    od3 = _pad3(win_dims, 1)
    kd3 = _pad3(k_dims, 1)
    sd3 = _pad3(s_dims, 1)
    pd3 = _pad3(p_dims, 0)
    dd3 = _pad3(d_dims, 1)

    out_raw, dt_out = _alloc_amp_output(total, out_dtype)
    if dt_out != 0:
        out_raw.zero()
    cv, cc = _as_f32_word_view(cf._data, max(1, cf.numel()))
    ov, co = (_as_f32_word_view(out_raw, max(1, total)) if dt_out == 0 else _as_u32_word_view(out_raw))
    groups = _workgroups_threads(total, 256)
    pc_bytes = _pack_push_meta(
        (total, B, C, g_cnt, c_g, win_sp, k_sp, k_prod, groups[0], *id3, *od3, *kd3, *sd3, *pd3, *dd3, 0),
        7,
    )
    writes = ("img",) if dt_out == 0 else ()
    kern = _get_cached_kernel(
        ("col2im_nd_pc", dt_out),
        f"col2im_nd_o{dt_out}",
        _build_slang_col2im_nd(dt_out),
        complete_writes=writes,
    )
    try:
        _launch_push(kern, (cv, ov), groups, push_constants=pc_bytes)
    finally:
        if cc:
            cv._close(flush=False)
        if co:
            ov._close(flush=False)
        if c_tmp:
            cf._data._close(flush=False)
    return _wrap_amp_output(out_raw, out_shape, dt_out, out_dtype)


def _build_slang_pool2d_fwd(dt_in: int = 0, dt_out: int = 0) -> str:
    in_t = "float" if dt_in == 0 else "uint"
    out_t = "float" if dt_out == 0 else "uint"
    load_x = "X[in_idx]" if dt_in == 0 else f"tio_load(X, in_idx, {dt_in})"
    store_y = "Y[idx] = out_v;" if dt_out == 0 else f"tio_store_unaligned16(Y, idx, out_v, {dt_out});"
    return (
        _slang_push_meta_decl(4)
        + (_SLANG_TENSOR_IO if dt_in != 0 or dt_out != 0 else "")
        + f"""
[[vk::binding(0, 0)]] StructuredBuffer<{in_t}> X;
[[vk::binding(1, 0)]] RWStructuredBuffer<{out_t}> Y;
[[vk::binding(2, 0)]] RWStructuredBuffer<int> arg_idx;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{{
    uint idx = tid.x + tid.y * meta_u(14u) * 256u;
    uint total = meta_u(0u);
    if (idx >= total) return;

    uint C = meta_u(2u);
    uint IH = meta_u(3u), IW = meta_u(4u);
    uint OH = meta_u(5u), OW = meta_u(6u);
    uint KH = meta_u(7u), KW = meta_u(8u);
    uint SH = meta_u(9u), SW = meta_u(10u);
    int PH = meta_i(11u), PW = meta_i(12u);
    int mode = meta_i(13u); // 0=max, 1=avg, 2=adaptive_avg

    uint ow = idx % OW;
    uint tmp = idx / OW;
    uint oh = tmp % OH;
    uint bc = tmp / OH;
    uint in_base = bc * IH * IW;

    float out_v = 0.0f;
    if (mode == 0) {{
        float best_v = asfloat(0xFF800000u);
        int best_k = 0;
        for (uint kr = 0u; kr < KH; ++kr) {{
            int ih = int(oh * SH + kr) - PH;
            for (uint kc = 0u; kc < KW; ++kc) {{
                int iw = int(ow * SW + kc) - PW;
                float v = asfloat(0xFF800000u);
                if (ih >= 0 && uint(ih) < IH && iw >= 0 && uint(iw) < IW) {{
                    uint in_idx = in_base + uint(ih) * IW + uint(iw);
                    v = {load_x};
                }}
                int cur_k = int(kr * KW + kc);
                if (v > best_v || (isnan(v) && !isnan(best_v))) {{
                    best_v = v;
                    best_k = cur_k;
                }}
            }}
        }}
        out_v = best_v;
        arg_idx[idx] = best_k;
    }} else if (mode == 1) {{
        float sum_v = 0.0f;
        for (uint kr = 0u; kr < KH; ++kr) {{
            int ih = int(oh * SH + kr) - PH;
            if (ih < 0 || uint(ih) >= IH) continue;
            for (uint kc = 0u; kc < KW; ++kc) {{
                int iw = int(ow * SW + kc) - PW;
                if (iw < 0 || uint(iw) >= IW) continue;
                uint in_idx = in_base + uint(ih) * IW + uint(iw);
                sum_v += {load_x};
            }}
        }}
        out_v = sum_v / float(max(KH * KW, 1u));
    }} else {{
        uint r0 = (oh * IH) / OH;
        uint r1 = ((oh + 1u) * IH + OH - 1u) / OH;
        uint c0 = (ow * IW) / OW;
        uint c1 = ((ow + 1u) * IW + OW - 1u) / OW;
        float sum_v = 0.0f;
        for (uint r = r0; r < r1; ++r) {{
            for (uint c = c0; c < c1; ++c) {{
                uint in_idx = in_base + r * IW + c;
                sum_v += {load_x};
            }}
        }}
        float area = float(max((r1 - r0) * (c1 - c0), 1u));
        out_v = sum_v / area;
    }}
    {store_y}
}}
"""
    )


_SLANG_POOL2D_FWD = _build_slang_pool2d_fwd(0, 0)


def _build_slang_pool2d_bwd(dt_dy: int = 0, dt_dx: int = 0) -> str:
    dy_t = "float" if dt_dy == 0 else "uint"
    dx_t = "float" if dt_dx == 0 else "uint"
    load_dy = "dY[out_idx]" if dt_dy == 0 else f"tio_load(dY, out_idx, {dt_dy})"
    store_dx = "dX[idx] = acc;" if dt_dx == 0 else f"tio_store_unaligned16(dX, idx, acc, {dt_dx});"
    return (
        _slang_push_meta_decl(4)
        + (_SLANG_TENSOR_IO if dt_dy != 0 or dt_dx != 0 else "")
        + f"""
[[vk::binding(0, 0)]] StructuredBuffer<{dy_t}> dY;
[[vk::binding(1, 0)]] StructuredBuffer<int> arg_idx;
[[vk::binding(2, 0)]] RWStructuredBuffer<{dx_t}> dX;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{{
    uint idx = tid.x + tid.y * meta_u(14u) * 256u;
    uint total = meta_u(0u);
    if (idx >= total) return;

    uint IH = meta_u(3u), IW = meta_u(4u);
    uint OH = meta_u(5u), OW = meta_u(6u);
    uint KH = meta_u(7u), KW = meta_u(8u);
    uint SH = meta_u(9u), SW = meta_u(10u);
    int PH = meta_i(11u), PW = meta_i(12u);
    int mode = meta_i(13u);

    uint iw = idx % IW;
    uint tmp = idx / IW;
    uint ih = tmp % IH;
    uint bc = tmp / IH;
    uint out_base = bc * OH * OW;

    float acc = 0.0f;
    if (mode == 0 || mode == 1) {{
        float inv_area = 1.0f / float(max(KH * KW, 1u));
        for (uint kr = 0u; kr < KH; ++kr) {{
            int nh = int(ih) + PH - int(kr);
            if (nh < 0 || (uint(nh) % SH) != 0u) continue;
            uint oh = uint(nh) / SH;
            if (oh >= OH) continue;
            for (uint kc = 0u; kc < KW; ++kc) {{
                int nw = int(iw) + PW - int(kc);
                if (nw < 0 || (uint(nw) % SW) != 0u) continue;
                uint ow = uint(nw) / SW;
                if (ow >= OW) continue;
                uint out_idx = out_base + oh * OW + ow;
                if (mode == 0) {{
                    if (arg_idx[out_idx] == int(kr * KW + kc)) {{
                        acc += {load_dy};
                    }}
                }} else {{
                    acc += ({load_dy}) * inv_area;
                }}
            }}
        }}
    }} else {{
        uint r_start = (ih * OH) / max(IH, 1u);
        uint r_end = min(OH - 1u, ((ih + 1u) * OH - 1u) / max(IH, 1u));
        uint c_start = (iw * OW) / max(IW, 1u);
        uint c_end = min(OW - 1u, ((iw + 1u) * OW - 1u) / max(IW, 1u));
        for (uint oh = r_start; oh <= r_end; ++oh) {{
            uint r0 = (oh * IH) / OH;
            uint r1 = ((oh + 1u) * IH + OH - 1u) / OH;
            if (ih < r0 || ih >= r1) continue;
            for (uint ow = c_start; ow <= c_end; ++ow) {{
                uint c0 = (ow * IW) / OW;
                uint c1 = ((ow + 1u) * IW + OW - 1u) / OW;
                if (iw < c0 || iw >= c1) continue;
                uint out_idx = out_base + oh * OW + ow;
                float area = float(max((r1 - r0) * (c1 - c0), 1u));
                acc += ({load_dy}) / area;
            }}
        }}
    }}
    {store_dx}
}}
"""
    )


_SLANG_POOL2D_BWD = _build_slang_pool2d_bwd(0, 0)


@_wrap_reentrant_gpu_op
def gpu_pool2d_fwd(
    x: Any,
    oh: int,
    ow: int,
    kh: int,
    kw: int,
    sh: int,
    sw: int,
    ph: int,
    pw: int,
    mode: int,
):
    from ._tensor import Tensor

    x_in, dt_in, x_tmp = _tensor_amp_gpu(x)
    B, C, IH, IW = x_in.shape
    total = B * C * int(oh) * int(ow)
    out_shape = (B, C, int(oh), int(ow))
    target_dt = x._dtype_desc if x._dtype_desc.is_floating_point else _f32
    if total == 0:
        if x_tmp:
            x_in._data._close(flush=False)
        return Tensor.zeros(out_shape, dtype=target_dt, device="gpu"), None

    out_raw, dt_out = _alloc_amp_output(total, target_dt)
    if dt_out != 0:
        out_raw.zero()
    arg_slab = None
    if int(mode) == 0:
        arg_buf = compute.Buffer._empty(shape=max(1, total), dtype=np.int32, device="gpu")
    else:
        arg_slab = alloc_gpu_slab(1, np.int32)
        arg_buf = arg_slab

    xv, cx = (_as_f32_word_view(x_in._data, max(1, x_in.numel())) if dt_in == 0 else _as_u32_word_view(x_in._data))
    yv, cy = (_as_f32_word_view(out_raw, max(1, total)) if dt_out == 0 else _as_u32_word_view(out_raw))
    av, ca = (
        (arg_buf, False)
        if (arg_buf._dtype.scalar == np.dtype(np.int32) and len(arg_buf.shape) == 1)
        else (arg_buf.view(offset=0, count=arg_buf.element_count, shape=(arg_buf.element_count,)), True)
    )
    groups = _workgroups_threads(total, 256)
    pc_bytes = _pack_push_meta(
        (total, B, C, IH, IW, int(oh), int(ow), int(kh), int(kw), int(sh), int(sw), int(ph), int(pw), int(mode), groups[0], 0),
        4,
    )
    writes: list[str] = []
    if dt_out == 0:
        writes.append("Y")
    if int(mode) == 0:
        writes.append("arg_idx")
    kern = _get_cached_kernel(
        ("pool2d_fwd_v2", dt_in, dt_out, int(mode) == 0),
        f"pool2d_fwd_i{dt_in}o{dt_out}_m{int(int(mode) == 0)}",
        _build_slang_pool2d_fwd(dt_in, dt_out),
        complete_writes=tuple(writes),
    )
    try:
        _launch_push(kern, (xv, yv, av), groups, push_constants=pc_bytes)
    finally:
        if cx:
            xv._close(flush=False)
        if cy:
            yv._close(flush=False)
        if ca:
            av._close(flush=False)
        recycle_gpu_slab(arg_slab)
        if x_tmp:
            x_in._data._close(flush=False)

    out_t = _wrap_amp_output(out_raw, out_shape, dt_out, target_dt)
    if int(mode) == 0:
        arg_t = Tensor._from_buffer(arg_buf, out_shape, dtype_desc=_i32)
        arg_buf._close(flush=False)
    else:
        arg_t = None
    return out_t, arg_t


@_wrap_reentrant_gpu_op
def gpu_pool2d_bwd(
    grad_out: Any,
    arg_t: Any | None,
    in_shape: tuple[int, int, int, int],
    oh: int,
    ow: int,
    kh: int,
    kw: int,
    sh: int,
    sw: int,
    ph: int,
    pw: int,
    mode: int,
    out_dtype: DType,
):
    from ._tensor import Tensor

    dy_in, dt_dy, dy_tmp = _tensor_amp_gpu(grad_out)
    B, C, IH, IW = (int(v) for v in in_shape)
    total = B * C * IH * IW
    if total == 0:
        if dy_tmp:
            dy_in._data._close(flush=False)
        return Tensor.zeros(in_shape, dtype=out_dtype, device="gpu")

    dx_raw, dt_dx = _alloc_amp_output(total, out_dtype)
    if dt_dx != 0:
        dx_raw.zero()
    arg_slab = None
    if arg_t is not None:
        arg_src = arg_t._data
    else:
        arg_slab = alloc_gpu_slab(1, np.int32)
        arg_src = arg_slab

    dyv, cdy = (_as_f32_word_view(dy_in._data, max(1, dy_in.numel())) if dt_dy == 0 else _as_u32_word_view(dy_in._data))
    dxv, cdx = (_as_f32_word_view(dx_raw, max(1, total)) if dt_dx == 0 else _as_u32_word_view(dx_raw))
    av, ca = (
        (arg_src, False)
        if (arg_src._dtype.scalar == np.dtype(np.int32) and len(arg_src.shape) == 1)
        else (arg_src.view(offset=0, count=arg_src.element_count, shape=(arg_src.element_count,)), True)
    )
    groups = _workgroups_threads(total, 256)
    pc_bytes = _pack_push_meta(
        (total, B, C, IH, IW, int(oh), int(ow), int(kh), int(kw), int(sh), int(sw), int(ph), int(pw), int(mode), groups[0], 0),
        4,
    )
    writes = ("dX",) if dt_dx == 0 else ()
    kern = _get_cached_kernel(
        ("pool2d_bwd_v2", dt_dy, dt_dx),
        f"pool2d_bwd_dy{dt_dy}dx{dt_dx}",
        _build_slang_pool2d_bwd(dt_dy, dt_dx),
        complete_writes=writes,
    )
    try:
        _launch_push(kern, (dyv, av, dxv), groups, push_constants=pc_bytes)
    finally:
        if cdy:
            dyv._close(flush=False)
        if cdx:
            dxv._close(flush=False)
        if ca:
            av._close(flush=False)
        recycle_gpu_slab(arg_slab)
        if dy_tmp:
            dy_in._data._close(flush=False)
    return _wrap_amp_output(dx_raw, in_shape, dt_dx, out_dtype)
