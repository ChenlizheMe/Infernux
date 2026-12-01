"""GPU SwiGLU forward and derivative kernels."""

from __future__ import annotations

from typing import Any

from infernux import compute

from ._gpu_runtime import (
    _alloc_amp_output,
    _get_cached_kernel,
    _resolve_static_kernel,
    _SLANG_TENSOR_IO,
    _tensor_amp_gpu,
    _workgroups,
    _workgroups_threads,
    _wrap_amp_output,
    _wrap_reentrant_gpu_op,
)
from ._gpu_tensor_kernels import (
    _as_f32_word_view,
    _as_u32_word_view,
    _launch_push,
    _pack_push_meta,
    _slang_push_meta_decl,
    alloc_gpu_f32_slab,
    recycle_gpu_slab,
)
from .dtypes import float32 as _f32


_SLANG_STATIC_SWIGLU = r"""
import inx_specialization;

[[vk::binding(0, 0)]] StructuredBuffer<float> gate_buf;
[[vk::binding(1, 0)]] StructuredBuffer<float> val_buf;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> y;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * uint(GROUPS_X) * 256u;
    if (idx >= uint(NUMEL)) return;
    float g = gate_buf[idx];
    float sig = (g >= 0.0f) ? (1.0f / (1.0f + exp(-g))) : (exp(g) / (1.0f + exp(g)));
    y[idx] = (g * sig) * val_buf[idx];
}
"""


_SLANG_STATIC_SWIGLU_BWD = r"""
import inx_specialization;

[[vk::binding(0, 0)]] StructuredBuffer<float> gate_buf;
[[vk::binding(1, 0)]] StructuredBuffer<float> up_buf;
[[vk::binding(2, 0)]] StructuredBuffer<float> dy_buf;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> dGate;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> dUp;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * uint(GROUPS_X) * 256u;
    if (idx >= uint(NUMEL)) return;
    float g = gate_buf[idx];
    float u = up_buf[idx];
    float dy = dy_buf[idx];
    float sig = (g >= 0.0f) ? (1.0f / (1.0f + exp(-g))) : (exp(g) / (1.0f + exp(g)));
    dGate[idx] = dy * u * sig * (1.0f + g * (1.0f - sig));
    dUp[idx] = dy * (g * sig);
}
"""


def build_static_swiglu_op(
    gate_buf: Any,
    val_buf: Any,
    y_buf: Any,
    *,
    numel: int,
    program_source: Any = None,
) -> tuple[compute.Kernel, tuple] | None:
    groups = _workgroups(max(1, (int(numel) + 255) // 256))
    consts = {"NUMEL": int(numel), "GROUPS_X": int(groups[0])}
    kern = _resolve_static_kernel(
        ("static_swiglu", *sorted(consts.items())),
        "static_swiglu",
        _SLANG_STATIC_SWIGLU,
        constants=consts,
        complete_writes=("y",),
        program_source=program_source,
        work_read_indices=(0, 1),
        work_write_indices=(2,),
    )
    if kern is None:
        return None
    return kern, (gate_buf, val_buf, y_buf, *groups)


def build_static_swiglu_bwd_op(
    gate_buf: Any,
    up_buf: Any,
    dy_buf: Any,
    dgate_buf: Any,
    dup_buf: Any,
    *,
    numel: int,
    program_source: Any = None,
) -> tuple[compute.Kernel, tuple] | None:
    groups = _workgroups(max(1, (int(numel) + 255) // 256))
    consts = {"NUMEL": int(numel), "GROUPS_X": int(groups[0])}
    kern = _resolve_static_kernel(
        ("static_swiglu_bwd", *sorted(consts.items())),
        "static_swiglu_bwd",
        _SLANG_STATIC_SWIGLU_BWD,
        constants=consts,
        complete_writes=("dGate", "dUp"),
        program_source=program_source,
        work_read_indices=(0, 1, 2),
        work_write_indices=(3, 4),
    )
    if kern is None:
        return None
    return kern, (gate_buf, up_buf, dy_buf, dgate_buf, dup_buf, *groups)


def _build_slang_swiglu_fwd(dt_g: int = 0, dt_v: int = 0, dt_out: int = 0) -> str:
    out_t = "float" if dt_out == 0 else "uint"
    fn_txt = """
float eval_swiglu(float g, float v)
{
    float sig = (g >= 0.0f) ? (1.0f / (1.0f + exp(-g))) : (exp(g) / (1.0f + exp(g)));
    return (g * sig) * v;
}
"""
    if dt_out == 0:
        body = f"""
    uint idx = tid.x + tid.y * meta_u(1u) * 256u;
    uint numel = meta_u(0u);
    if (idx >= numel) return;
    out_buf[idx] = eval_swiglu(tio_load(gate_buf, idx, {dt_g}), tio_load(val_buf, idx, {dt_v}));
"""
    else:
        body = f"""
    uint w_idx = tid.x + tid.y * meta_u(1u) * 256u;
    uint numel = meta_u(0u);
    uint idx0 = w_idx * 2u;
    if (idx0 >= numel) return;
    float y0 = eval_swiglu(tio_load(gate_buf, idx0, {dt_g}), tio_load(val_buf, idx0, {dt_v}));
    float y1 = (idx0 + 1u < numel) ? eval_swiglu(tio_load(gate_buf, idx0 + 1u, {dt_g}), tio_load(val_buf, idx0 + 1u, {dt_v})) : 0.0f;
    out_buf[w_idx] = tio_pack_pair(y0, y1, {dt_out});
"""
    return (
        _slang_push_meta_decl(1)
        + _SLANG_TENSOR_IO
        + f"""
[[vk::binding(0, 0)]] StructuredBuffer<uint> gate_buf;
[[vk::binding(1, 0)]] StructuredBuffer<uint> val_buf;
[[vk::binding(2, 0)]] RWStructuredBuffer<{out_t}> out_buf;
{fn_txt}
[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{{
{body}
}}
"""
    )


_SLANG_SWIGLU_FWD = _build_slang_swiglu_fwd(0, 0, 0)


def _build_slang_swiglu_bwd(dt_g: int = 0, dt_v: int = 0, dt_dy: int = 0, dt_dg: int = 0, dt_dv: int = 0) -> str:
    dg_t = "float" if dt_dg == 0 else "uint"
    dv_t = "float" if dt_dv == 0 else "uint"
    fn_txt = """
float2 eval_swiglu_bwd(float g, float v, float dy)
{
    float sig = (g >= 0.0f) ? (1.0f / (1.0f + exp(-g))) : (exp(g) / (1.0f + exp(g)));
    return float2(dy * v * sig * (1.0f + g * (1.0f - sig)), dy * (g * sig));
}
"""
    if dt_dg == 0 and dt_dv == 0:
        body = f"""
    uint idx = tid.x + tid.y * meta_u(1u) * 256u;
    uint numel = meta_u(0u);
    if (idx >= numel) return;
    float2 gv = eval_swiglu_bwd(tio_load(gate_buf, idx, {dt_g}), tio_load(val_buf, idx, {dt_v}), tio_load(dY, idx, {dt_dy}));
    if (meta_i(2u) != 0) dGate[idx] = gv.x;
    if (meta_i(3u) != 0) dVal[idx] = gv.y;
"""
    else:
        store_dg = (
            "if (meta_i(2u) != 0) { dGate[idx0] = r0.x; if (idx0 + 1u < numel) dGate[idx0 + 1u] = r1.x; }"
            if dt_dg == 0
            else f"if (meta_i(2u) != 0) dGate[w_idx] = tio_pack_pair(r0.x, r1.x, {dt_dg});"
        )
        store_dv = (
            "if (meta_i(3u) != 0) { dVal[idx0] = r0.y; if (idx0 + 1u < numel) dVal[idx0 + 1u] = r1.y; }"
            if dt_dv == 0
            else f"if (meta_i(3u) != 0) dVal[w_idx] = tio_pack_pair(r0.y, r1.y, {dt_dv});"
        )
        body = f"""
    uint w_idx = tid.x + tid.y * meta_u(1u) * 256u;
    uint numel = meta_u(0u);
    uint idx0 = w_idx * 2u;
    if (idx0 >= numel) return;
    float2 r0 = eval_swiglu_bwd(tio_load(gate_buf, idx0, {dt_g}), tio_load(val_buf, idx0, {dt_v}), tio_load(dY, idx0, {dt_dy}));
    float2 r1 = float2(0.0f, 0.0f);
    if (idx0 + 1u < numel) {{
        r1 = eval_swiglu_bwd(tio_load(gate_buf, idx0 + 1u, {dt_g}), tio_load(val_buf, idx0 + 1u, {dt_v}), tio_load(dY, idx0 + 1u, {dt_dy}));
    }}
    {store_dg}
    {store_dv}
"""
    return (
        _slang_push_meta_decl(1)
        + _SLANG_TENSOR_IO
        + f"""
[[vk::binding(0, 0)]] StructuredBuffer<uint> gate_buf;
[[vk::binding(1, 0)]] StructuredBuffer<uint> val_buf;
[[vk::binding(2, 0)]] StructuredBuffer<uint> dY;
[[vk::binding(3, 0)]] RWStructuredBuffer<{dg_t}> dGate;
[[vk::binding(4, 0)]] RWStructuredBuffer<{dv_t}> dVal;
{fn_txt}
[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{{
{body}
}}
"""
    )


_SLANG_SWIGLU_BWD = _build_slang_swiglu_bwd(0, 0, 0, 0, 0)


@_wrap_reentrant_gpu_op
def gpu_swiglu_fwd(gate: Any, val: Any):
    from ._tensor import Tensor

    g_in, dt_g, g_tmp = _tensor_amp_gpu(gate)
    v_in, dt_v, v_tmp = _tensor_amp_gpu(val)
    numel = g_in.numel()
    target_dt = val._dtype_desc if val._dtype_desc.is_floating_point else _f32
    if numel == 0:
        if g_tmp:
            g_in._data._close(flush=False)
        if v_tmp:
            v_in._data._close(flush=False)
        return Tensor.zeros(val.shape, dtype=target_dt, device="gpu")

    out_raw, dt_out = _alloc_amp_output(numel, target_dt)
    threads = numel if dt_out == 0 else ((numel + 1) // 2)
    groups = _workgroups_threads(threads, 256)
    gv, cg = _as_u32_word_view(g_in._data)
    vv, cv = _as_u32_word_view(v_in._data)
    ov, co = (_as_f32_word_view(out_raw, numel) if dt_out == 0 else _as_u32_word_view(out_raw))

    pc_bytes = _pack_push_meta((numel, groups[0], 0, 0), 1)
    kern = _get_cached_kernel(
        ("swiglu_fwd_v2", dt_g, dt_v, dt_out),
        f"swiglu_fwd_g{dt_g}v{dt_v}o{dt_out}",
        _build_slang_swiglu_fwd(dt_g, dt_v, dt_out),
        complete_writes=("out_buf",),
    )
    try:
        _launch_push(kern, (gv, vv, ov), groups, push_constants=pc_bytes)
    finally:
        if cg:
            gv._close(flush=False)
        if cv:
            vv._close(flush=False)
        if co:
            ov._close(flush=False)
        if g_tmp:
            g_in._data._close(flush=False)
        if v_tmp:
            v_in._data._close(flush=False)
    return _wrap_amp_output(out_raw, val.shape, dt_out, target_dt)


@_wrap_reentrant_gpu_op
def gpu_swiglu_bwd(gate: Any, val: Any, grad_out: Any, *, need_dgate: bool, need_dval: bool):
    from ._tensor import Tensor

    g_in, dt_g, g_tmp = _tensor_amp_gpu(gate)
    v_in, dt_v, v_tmp = _tensor_amp_gpu(val)
    dy_in, dt_dy, dy_tmp = _tensor_amp_gpu(grad_out)
    numel = g_in.numel()
    if numel == 0 or (not need_dgate and not need_dval):
        if g_tmp:
            g_in._data._close(flush=False)
        if v_tmp:
            v_in._data._close(flush=False)
        if dy_tmp:
            dy_in._data._close(flush=False)
        dg = Tensor.zeros(gate.shape, dtype=gate._dtype_desc, device="gpu") if need_dgate else None
        dv = Tensor.zeros(val.shape, dtype=val._dtype_desc, device="gpu") if need_dval else None
        return dg, dv

    dg_slab = dv_slab = None
    if need_dgate:
        dg_raw, dt_dg = _alloc_amp_output(numel, gate._dtype_desc)
    else:
        dg_slab = alloc_gpu_f32_slab(1)
        dg_raw, dt_dg = dg_slab, 0
        dg_raw.zero()
    if need_dval:
        dv_raw, dt_dv = _alloc_amp_output(numel, val._dtype_desc)
    else:
        dv_slab = alloc_gpu_f32_slab(1)
        dv_raw, dt_dv = dv_slab, 0
        dv_raw.zero()

    threads = numel if (dt_dg == 0 and dt_dv == 0) else ((numel + 1) // 2)
    groups = _workgroups_threads(threads, 256)
    gv, cg = _as_u32_word_view(g_in._data)
    vv, cv = _as_u32_word_view(v_in._data)
    dyv, cdy = _as_u32_word_view(dy_in._data)
    dgv, cdg = (_as_f32_word_view(dg_raw, numel if need_dgate else 1) if dt_dg == 0 else _as_u32_word_view(dg_raw))
    dvv, cdv = (_as_f32_word_view(dv_raw, numel if need_dval else 1) if dt_dv == 0 else _as_u32_word_view(dv_raw))

    writes: list[str] = []
    if need_dgate:
        writes.append("dGate")
    if need_dval:
        writes.append("dVal")
    pc_bytes = _pack_push_meta((numel, groups[0], 1 if need_dgate else 0, 1 if need_dval else 0), 1)
    kern = _get_cached_kernel(
        ("swiglu_bwd_v2", dt_g, dt_v, dt_dy, dt_dg, dt_dv, need_dgate, need_dval),
        f"swiglu_bwd_g{dt_g}v{dt_v}dy{dt_dy}_dg{dt_dg}dv{dt_dv}_{int(need_dgate)}{int(need_dval)}",
        _build_slang_swiglu_bwd(dt_g, dt_v, dt_dy, dt_dg, dt_dv),
        complete_writes=tuple(writes),
    )
    try:
        _launch_push(kern, (gv, vv, dyv, dgv, dvv), groups, push_constants=pc_bytes)
    finally:
        if cg:
            gv._close(flush=False)
        if cv:
            vv._close(flush=False)
        if cdy:
            dyv._close(flush=False)
        if cdg:
            dgv._close(flush=False)
        if cdv:
            dvv._close(flush=False)
        recycle_gpu_slab(dg_slab)
        recycle_gpu_slab(dv_slab)
        if g_tmp:
            g_in._data._close(flush=False)
        if v_tmp:
            v_in._data._close(flush=False)
        if dy_tmp:
            dy_in._data._close(flush=False)

    dg_out = _wrap_amp_output(dg_raw, gate.shape, dt_dg, gate._dtype_desc) if need_dgate else None
    dv_out = _wrap_amp_output(dv_raw, val.shape, dt_dv, val._dtype_desc) if need_dval else None
    return dg_out, dv_out
