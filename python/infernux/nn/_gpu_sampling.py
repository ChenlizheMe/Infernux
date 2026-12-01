"""GPU bilinear and grid sampling kernels and their adjoints."""

from __future__ import annotations

from typing import Any

import numpy as np

from infernux import compute

from ._gpu_runtime import (
    _atomic_f32_target_view,
    _cas_atomic_add_f32_slang,
    _get_atomic_f32_kernel,
    _get_cached_kernel,
    _has_hw_f32_atomic_add,
    _tensor_f32_gpu,
    _workgroups,
    _workgroups_threads,
    _wrap_f32_gpu_output,
    _wrap_reentrant_gpu_op,
)
from ._gpu_slang import builtin_slang
from ._gpu_tensor_kernels import (
    _as_f32_word_view,
    _float_bits_i32,
    _launch_push,
    _pack_push_meta,
    _slang_push_meta_decl,
    alloc_gpu_f32_slab,
    recycle_gpu_slab,
)


_SLANG_STATIC_GRID_SAMPLE_DX = (
    r"""
import inx_specialization;

[[vk::binding(0, 0)]] StructuredBuffer<float> grid_buf;
[[vk::binding(1, 0)]] StructuredBuffer<float> dy_buf;
[[vk::binding(2, 0)]] RWStructuredBuffer<Atomic<uint>> dx_u32;
"""
    + _cas_atomic_add_f32_slang("dx_u32")
    + builtin_slang("grid_sample_static_dx")
)


def build_static_grid_sample_dx_op(
    grid_buf: Any,
    dy_buf: Any,
    dx_buf: Any,
    *,
    input_shape: tuple[int, ...],
    output_shape: tuple[int, ...],
    options: tuple[Any, ...],
    program_source: Any = None,
) -> tuple[compute.Kernel, tuple] | None:
    """Build an atomic-scatter GPU kernel for static Plan 2D grid_sample input gradients."""
    mode, padding, align = options
    b_sz, ci, ih, iw = input_shape
    _, _, oh, ow = output_shape
    pad = int(padding == "zeros")
    scale_x = (iw - 2 * pad - int(align)) / 2.0
    scale_y = (ih - 2 * pad - int(align)) / 2.0
    shift_x = scale_x + pad - (0.0 if align else 0.5)
    shift_y = scale_y + pad - (0.0 if align else 0.5)
    limit_x = float(iw - 1)
    limit_y = float(ih - 1)
    n_pts = b_sz * oh * ow
    groups = _workgroups(max(1, (n_pts + 255) // 256))
    consts = {
        "N_PTS": int(n_pts),
        "CI": int(ci),
        "IH": int(ih),
        "IW": int(iw),
        "OH": int(oh),
        "OW": int(ow),
        "PAD": int(pad),
        "INTERP": int(mode == "bilinear"),
        "GROUPS_X": int(groups[0]),
        "XS_BITS": _float_bits_i32(scale_x),
        "YS_BITS": _float_bits_i32(scale_y),
        "XSH_BITS": _float_bits_i32(shift_x),
        "YSH_BITS": _float_bits_i32(shift_y),
        "XL_BITS": _float_bits_i32(limit_x),
        "YL_BITS": _float_bits_i32(limit_y),
    }
    if program_source is not None:
        for cand_name, is_hw in (("static_grid_sample_dx_f32atomic", True), ("static_grid_sample_dx", False)):
            if is_hw and not _has_hw_f32_atomic_add():
                continue
            kern = program_source.find_inline_kernel(cand_name, None, consts, ())
            if kern is not None:
                dx_view, _ = _atomic_f32_target_view(dx_buf, is_hw)
                return kern, (grid_buf, dy_buf, dx_view, *groups)
        return None
    key = ("static_grid_sample_dx", *sorted(consts.items()))
    hw_f32 = _has_hw_f32_atomic_add()
    kern = _get_atomic_f32_kernel(
        key,
        "static_grid_sample_dx",
        _SLANG_STATIC_GRID_SAMPLE_DX,
        "dx_u32",
        hw_f32_atomic=hw_f32,
        constants=consts,
        work_read_indices=(0, 1, 2),
        work_write_indices=(2,),
    )
    dx_view, _ = _atomic_f32_target_view(dx_buf, hw_f32)
    return kern, (grid_buf, dy_buf, dx_view, *groups)


_SLANG_BILINEAR_HWC_FWD = (
    _slang_push_meta_decl(2)
    + builtin_slang("bilinear_hwc_fwd")
)


_SLANG_BILINEAR_HWC_BWD = (
    _slang_push_meta_decl(2)
    + r"""
[[vk::binding(0, 0)]] StructuredBuffer<float> grad_out;
[[vk::binding(1, 0)]] StructuredBuffer<float> tex_hwc;
[[vk::binding(2, 0)]] StructuredBuffer<float> uv_buf;
[[vk::binding(3, 0)]] RWStructuredBuffer<Atomic<uint>> d_tex;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> d_uv;
"""
    + _cas_atomic_add_f32_slang("d_tex")
    + builtin_slang("bilinear_hwc_bwd")
)


@_wrap_reentrant_gpu_op
def gpu_bilinear_sample_hwc_fwd(tex_hwc: Any, uv: Any, *, align_corners: bool = False, wrap_mode: str = "clamp"):
    from ._tensor import Tensor

    tf, t_tmp = _tensor_f32_gpu(tex_hwc)
    uf, u_tmp = _tensor_f32_gpu(uv)
    H, W, C = tf.shape
    n_pts = uf.numel() // 2
    total = n_pts * C
    out_shape = (*uv.shape[:-1], C)
    if total == 0:
        if t_tmp:
            tf._data._close(flush=False)
        if u_tmp:
            uf._data._close(flush=False)
        return Tensor.zeros(out_shape, dtype=tex_hwc._dtype_desc, device="gpu")

    out_buf = compute.Buffer._empty(shape=max(1, total), dtype=np.float32, device="gpu")
    tv, ct = _as_f32_word_view(tf._data, max(1, tf.numel()))
    uv_v, cu = _as_f32_word_view(uf._data, max(1, uf.numel()))
    groups = _workgroups_threads(total, 256)
    wm = 1 if wrap_mode == "repeat" else 0
    pc = _pack_push_meta((total, H, W, C, 1 if align_corners else 0, wm, groups[0], 0), 2)
    kern = _get_cached_kernel(
        ("bilinear_hwc_fwd_pc",), "bilinear_hwc_fwd_pc", _SLANG_BILINEAR_HWC_FWD, complete_writes=("out_buf",)
    )
    try:
        _launch_push(kern, (tv, uv_v, out_buf), groups, push_constants=pc)
    finally:
        if ct:
            tv._close(flush=False)
        if cu:
            uv_v._close(flush=False)
        if t_tmp:
            tf._data._close(flush=False)
        if u_tmp:
            uf._data._close(flush=False)
    return _wrap_f32_gpu_output(out_buf, out_shape, tex_hwc._dtype_desc)


@_wrap_reentrant_gpu_op
def gpu_bilinear_sample_hwc_bwd(
    grad_out: Any,
    tex_hwc: Any,
    uv: Any,
    *,
    align_corners: bool = False,
    wrap_mode: str = "clamp",
    need_dtex: bool = True,
    need_duv: bool = True,
):
    gf, g_tmp = _tensor_f32_gpu(grad_out)
    tf, t_tmp = _tensor_f32_gpu(tex_hwc)
    uf, u_tmp = _tensor_f32_gpu(uv)
    H, W, C = tf.shape
    n_pts = uf.numel() // 2

    dtex_slab = duv_slab = None
    if need_dtex:
        dtex_buf = compute.Buffer._empty(shape=max(1, H * W * C), dtype=np.float32, device="gpu")
        dtex_buf.zero()
    else:
        dtex_slab = alloc_gpu_f32_slab(1)
        dtex_buf = dtex_slab
    if need_duv:
        duv_buf = compute.Buffer._empty(shape=max(1, n_pts * 2), dtype=np.float32, device="gpu")
    else:
        duv_slab = alloc_gpu_f32_slab(1)
        duv_buf = duv_slab

    if n_pts > 0 and (need_dtex or need_duv):
        gv, cg = _as_f32_word_view(gf._data, max(1, gf.numel()))
        tv, ct = _as_f32_word_view(tf._data, max(1, tf.numel()))
        uv_v, cu = _as_f32_word_view(uf._data, max(1, uf.numel()))
        hw_f32 = _has_hw_f32_atomic_add()
        dtv, cdt = _atomic_f32_target_view(dtex_buf, hw_f32)
        duv_v, cduv = _as_f32_word_view(duv_buf, max(1, n_pts * 2 if need_duv else 1))
        groups = _workgroups_threads(n_pts, 256)
        flags = (1 if need_dtex else 0) | (2 if need_duv else 0)
        wm = 1 if wrap_mode == "repeat" else 0
        pc = _pack_push_meta((n_pts, H, W, C, 1 if align_corners else 0, wm, flags, groups[0]), 2)
        kern = _get_atomic_f32_kernel(
            ("bilinear_hwc_bwd_pc", need_duv),
            f"bilinear_hwc_bwd_duv{int(need_duv)}",
            _SLANG_BILINEAR_HWC_BWD,
            "d_tex",
            hw_f32_atomic=hw_f32,
            complete_writes=("d_uv",) if need_duv else (),
        )
        try:
            _launch_push(kern, (gv, tv, uv_v, dtv, duv_v), groups, push_constants=pc)
        finally:
            if cg:
                gv._close(flush=False)
            if ct:
                tv._close(flush=False)
            if cu:
                uv_v._close(flush=False)
            if cdt:
                dtv._close(flush=False)
            if cduv:
                duv_v._close(flush=False)

    recycle_gpu_slab(dtex_slab)
    recycle_gpu_slab(duv_slab)
    if g_tmp:
        gf._data._close(flush=False)
    if t_tmp:
        tf._data._close(flush=False)
    if u_tmp:
        uf._data._close(flush=False)

    dtex_t = _wrap_f32_gpu_output(dtex_buf, tex_hwc.shape, tex_hwc._dtype_desc) if need_dtex else None
    duv_t = _wrap_f32_gpu_output(duv_buf, uv.shape, uv._dtype_desc) if need_duv else None
    return dtex_t, duv_t


_SLANG_GRID_SAMPLE_2D_FWD = (
    _slang_push_meta_decl(3)
    + builtin_slang("grid_sample_2d_fwd")
)


_SLANG_GRID_SAMPLE_2D_BWD = (
    _slang_push_meta_decl(3)
    + r"""
[[vk::binding(0, 0)]] StructuredBuffer<float> grad_out;
[[vk::binding(1, 0)]] StructuredBuffer<float> X;
[[vk::binding(2, 0)]] StructuredBuffer<float> grid;
[[vk::binding(3, 0)]] RWStructuredBuffer<Atomic<uint>> dX;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> dGrid;
"""
    + _cas_atomic_add_f32_slang("dX")
    + builtin_slang("grid_sample_2d_bwd")
)


@_wrap_reentrant_gpu_op
def gpu_grid_sample_2d_fwd(
    input_t: Any,
    grid: Any,
    *,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = False,
):
    from ._tensor import Tensor

    xf, x_tmp = _tensor_f32_gpu(input_t)
    gf, g_tmp = _tensor_f32_gpu(grid)
    B, C, IH, IW = xf.shape
    _, OH, OW, _ = gf.shape
    total = B * C * OH * OW
    out_shape = (B, C, OH, OW)
    if total == 0:
        if x_tmp:
            xf._data._close(flush=False)
        if g_tmp:
            gf._data._close(flush=False)
        return Tensor.zeros(out_shape, dtype=input_t._dtype_desc, device="gpu")

    out_buf = compute.Buffer._empty(shape=max(1, total), dtype=np.float32, device="gpu")
    xv, cx = _as_f32_word_view(xf._data, max(1, xf.numel()))
    gv, cg = _as_f32_word_view(gf._data, max(1, gf.numel()))
    groups = _workgroups_threads(total, 256)
    interp = 1 if mode == "bilinear" else 0
    pad_m = 1 if padding_mode == "border" else 0
    pc = _pack_push_meta((total, B, C, IH, IW, OH, OW, interp, pad_m, groups[0], 1 if align_corners else 0, 0), 3)
    kern = _get_cached_kernel(
        ("grid_sample_2d_fwd_pc",), "grid_sample_2d_fwd_pc", _SLANG_GRID_SAMPLE_2D_FWD, complete_writes=("out_buf",)
    )
    try:
        _launch_push(kern, (xv, gv, out_buf), groups, push_constants=pc)
    finally:
        if cx:
            xv._close(flush=False)
        if cg:
            gv._close(flush=False)
        if x_tmp:
            xf._data._close(flush=False)
        if g_tmp:
            gf._data._close(flush=False)
    return _wrap_f32_gpu_output(out_buf, out_shape, input_t._dtype_desc)


@_wrap_reentrant_gpu_op
def gpu_grid_sample_2d_bwd(
    grad_out: Any,
    input_t: Any,
    grid: Any,
    *,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = False,
    need_dx: bool = True,
    need_dgrid: bool = True,
):
    gof, go_tmp = _tensor_f32_gpu(grad_out)
    xf, x_tmp = _tensor_f32_gpu(input_t)
    gf, g_tmp = _tensor_f32_gpu(grid)
    B, C, IH, IW = xf.shape
    _, OH, OW, _ = gf.shape
    n_pts = B * OH * OW

    dx_slab = dg_slab = None
    if need_dx:
        dx_buf = compute.Buffer._empty(shape=max(1, B * C * IH * IW), dtype=np.float32, device="gpu")
        dx_buf.zero()
    else:
        dx_slab = alloc_gpu_f32_slab(1)
        dx_buf = dx_slab
    if need_dgrid:
        dg_buf = compute.Buffer._empty(shape=max(1, n_pts * 2), dtype=np.float32, device="gpu")
    else:
        dg_slab = alloc_gpu_f32_slab(1)
        dg_buf = dg_slab

    if n_pts > 0 and (need_dx or need_dgrid):
        gov, cgo = _as_f32_word_view(gof._data, max(1, gof.numel()))
        xv, cx = _as_f32_word_view(xf._data, max(1, xf.numel()))
        gv, cg = _as_f32_word_view(gf._data, max(1, gf.numel()))
        hw_f32 = _has_hw_f32_atomic_add()
        dxv, cdx = _atomic_f32_target_view(dx_buf, hw_f32)
        dgv, cdg = _as_f32_word_view(dg_buf, max(1, n_pts * 2 if need_dgrid else 1))
        groups = _workgroups_threads(n_pts, 256)
        interp = 1 if mode == "bilinear" else 0
        pad_m = 1 if padding_mode == "border" else 0
        flags = (1 if need_dx else 0) | (2 if need_dgrid else 0)
        pc = _pack_push_meta((n_pts, B, C, IH, IW, OH, OW, interp, pad_m, groups[0], 1 if align_corners else 0, flags), 3)
        kern = _get_atomic_f32_kernel(
            ("grid_sample_2d_bwd_pc", need_dgrid),
            f"grid_sample_2d_bwd_dg{int(need_dgrid)}",
            _SLANG_GRID_SAMPLE_2D_BWD,
            "dX",
            hw_f32_atomic=hw_f32,
            complete_writes=("dGrid",) if need_dgrid else (),
        )
        try:
            _launch_push(kern, (gov, xv, gv, dxv, dgv), groups, push_constants=pc)
        finally:
            if cgo:
                gov._close(flush=False)
            if cx:
                xv._close(flush=False)
            if cg:
                gv._close(flush=False)
            if cdx:
                dxv._close(flush=False)
            if cdg:
                dgv._close(flush=False)

    recycle_gpu_slab(dx_slab)
    recycle_gpu_slab(dg_slab)
    if go_tmp:
        gof._data._close(flush=False)
    if x_tmp:
        xf._data._close(flush=False)
    if g_tmp:
        gf._data._close(flush=False)

    dx_t = _wrap_f32_gpu_output(dx_buf, input_t.shape, input_t._dtype_desc) if need_dx else None
    dg_t = _wrap_f32_gpu_output(dg_buf, grid.shape, grid._dtype_desc) if need_dgrid else None
    return dx_t, dg_t


_SLANG_GRID_SAMPLE_3D_FWD = (
    _slang_push_meta_decl(4)
    + builtin_slang("grid_sample_3d_fwd")
)


_SLANG_GRID_SAMPLE_3D_BWD = (
    _slang_push_meta_decl(4)
    + r"""
[[vk::binding(0, 0)]] StructuredBuffer<float> grad_out;
[[vk::binding(1, 0)]] StructuredBuffer<float> X;
[[vk::binding(2, 0)]] StructuredBuffer<float> grid;
[[vk::binding(3, 0)]] RWStructuredBuffer<Atomic<uint>> dX;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> dGrid;
"""
    + _cas_atomic_add_f32_slang("dX")
    + builtin_slang("grid_sample_3d_bwd")
)


@_wrap_reentrant_gpu_op
def gpu_grid_sample_3d_fwd(
    input_t: Any,
    grid: Any,
    *,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = False,
):
    from ._tensor import Tensor

    xf, x_tmp = _tensor_f32_gpu(input_t)
    gf, g_tmp = _tensor_f32_gpu(grid)
    B, C, ID, IH, IW = xf.shape
    _, OD, OH, OW, _ = gf.shape
    total = B * C * OD * OH * OW
    out_shape = (B, C, OD, OH, OW)
    if total == 0:
        if x_tmp:
            xf._data._close(flush=False)
        if g_tmp:
            gf._data._close(flush=False)
        return Tensor.zeros(out_shape, dtype=input_t._dtype_desc, device="gpu")

    out_buf = compute.Buffer._empty(shape=max(1, total), dtype=np.float32, device="gpu")
    xv, cx = _as_f32_word_view(xf._data, max(1, xf.numel()))
    gv, cg = _as_f32_word_view(gf._data, max(1, gf.numel()))
    groups = _workgroups_threads(total, 256)
    interp = 1 if mode == "bilinear" else 0
    pad_m = 1 if padding_mode == "border" else 0
    pc = _pack_push_meta((total, B, C, ID, IH, IW, OD, OH, OW, interp, pad_m, groups[0], 1 if align_corners else 0, 0, 0, 0), 4)
    kern = _get_cached_kernel(
        ("grid_sample_3d_fwd_pc",), "grid_sample_3d_fwd_pc", _SLANG_GRID_SAMPLE_3D_FWD, complete_writes=("out_buf",)
    )
    try:
        _launch_push(kern, (xv, gv, out_buf), groups, push_constants=pc)
    finally:
        if cx:
            xv._close(flush=False)
        if cg:
            gv._close(flush=False)
        if x_tmp:
            xf._data._close(flush=False)
        if g_tmp:
            gf._data._close(flush=False)
    return _wrap_f32_gpu_output(out_buf, out_shape, input_t._dtype_desc)


@_wrap_reentrant_gpu_op
def gpu_grid_sample_3d_bwd(
    grad_out: Any,
    input_t: Any,
    grid: Any,
    *,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = False,
    need_dx: bool = True,
    need_dgrid: bool = True,
):
    gof, go_tmp = _tensor_f32_gpu(grad_out)
    xf, x_tmp = _tensor_f32_gpu(input_t)
    gf, g_tmp = _tensor_f32_gpu(grid)
    B, C, ID, IH, IW = xf.shape
    _, OD, OH, OW, _ = gf.shape
    n_pts = B * OD * OH * OW

    dx_slab = dg_slab = None
    if need_dx:
        dx_buf = compute.Buffer._empty(shape=max(1, B * C * ID * IH * IW), dtype=np.float32, device="gpu")
        dx_buf.zero()
    else:
        dx_slab = alloc_gpu_f32_slab(1)
        dx_buf = dx_slab
    if need_dgrid:
        dg_buf = compute.Buffer._empty(shape=max(1, n_pts * 3), dtype=np.float32, device="gpu")
    else:
        dg_slab = alloc_gpu_f32_slab(1)
        dg_buf = dg_slab

    if n_pts > 0 and (need_dx or need_dgrid):
        gov, cgo = _as_f32_word_view(gof._data, max(1, gof.numel()))
        xv, cx = _as_f32_word_view(xf._data, max(1, xf.numel()))
        gv, cg = _as_f32_word_view(gf._data, max(1, gf.numel()))
        hw_f32 = _has_hw_f32_atomic_add()
        dxv, cdx = _atomic_f32_target_view(dx_buf, hw_f32)
        dgv, cdg = _as_f32_word_view(dg_buf, max(1, n_pts * 3 if need_dgrid else 1))
        groups = _workgroups_threads(n_pts, 256)
        interp = 1 if mode == "bilinear" else 0
        pad_m = 1 if padding_mode == "border" else 0
        flags = (1 if need_dx else 0) | (2 if need_dgrid else 0)
        pc = _pack_push_meta((n_pts, B, C, ID, IH, IW, OD, OH, OW, interp, pad_m, groups[0], 1 if align_corners else 0, flags, 0, 0), 4)
        kern = _get_atomic_f32_kernel(
            ("grid_sample_3d_bwd_pc", need_dgrid),
            f"grid_sample_3d_bwd_dg{int(need_dgrid)}",
            _SLANG_GRID_SAMPLE_3D_BWD,
            "dX",
            hw_f32_atomic=hw_f32,
            complete_writes=("dGrid",) if need_dgrid else (),
        )
        try:
            _launch_push(kern, (gov, xv, gv, dxv, dgv), groups, push_constants=pc)
        finally:
            if cgo:
                gov._close(flush=False)
            if cx:
                xv._close(flush=False)
            if cg:
                gv._close(flush=False)
            if cdx:
                dxv._close(flush=False)
            if cdg:
                dgv._close(flush=False)

    recycle_gpu_slab(dx_slab)
    recycle_gpu_slab(dg_slab)
    if go_tmp:
        gof._data._close(flush=False)
    if x_tmp:
        xf._data._close(flush=False)
    if g_tmp:
        gf._data._close(flush=False)

    dx_t = _wrap_f32_gpu_output(dx_buf, input_t.shape, input_t._dtype_desc) if need_dx else None
    dg_t = _wrap_f32_gpu_output(dg_buf, grid.shape, grid._dtype_desc) if need_dgrid else None
    return dx_t, dg_t
