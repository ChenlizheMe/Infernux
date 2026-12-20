"""Shared Slang kernel cache, dispatch geometry, numerical storage, and device capabilities."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import Any, Sequence, TYPE_CHECKING

import numpy as np

from infernux import compute
from infernux._compute_recording import _coalesce_commands

from ._gpu_slang import builtin_slang
from ._gpu_tensor_kernels import (
    _alloc_target_gpu_buffer,
    _as_f32_word_view,
    _as_u32_word_view,
    _ring_meta_buf,
    _try_native_host,
)
from .dtypes import bfloat16 as _bf16, DType, float16 as _f16, float32 as _f32

if TYPE_CHECKING:
    from ._gpu_programs import GpuProgramSource


_KERNEL_CACHE: dict[tuple[Any, ...], compute.Kernel] = {}


def _make_inline_slang_kernel(
    name: str,
    src: str,
    entry_point: str = "main",
    domain: str | None = None,
    *,
    constants: dict[str, int] | None = None,
    complete_writes: tuple[str, ...] = (),
    work_read_indices: tuple[int, ...] | None = None,
    work_write_indices: tuple[int, ...] | None = None,
) -> compute.Kernel:
    return compute.Kernel._from_inline_slang(
        src, entry_point, name=name, domain=domain, constants=constants or {},
        complete_writes=complete_writes,
        work_read_indices=work_read_indices,
        work_write_indices=work_write_indices,
    )


def _get_cached_kernel(
    key: tuple[Any, ...],
    name: str,
    src: str,
    domain: str | None = None,
    *,
    constants: dict[str, int] | None = None,
    complete_writes: tuple[str, ...] = (),
    work_read_indices: tuple[int, ...] | None = None,
    work_write_indices: tuple[int, ...] | None = None,
) -> compute.Kernel:
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    kern = _make_inline_slang_kernel(
        name,
        src,
        "main",
        domain,
        constants=constants,
        complete_writes=complete_writes,
        work_read_indices=work_read_indices,
        work_write_indices=work_write_indices,
    )
    _KERNEL_CACHE[key] = kern
    return kern


def _resolve_static_kernel(
    key: tuple[Any, ...],
    name: str,
    src: str,
    domain: str | None = None,
    *,
    constants: dict[str, int] | None = None,
    complete_writes: tuple[str, ...] = (),
    program_source: GpuProgramSource | None = None,
    work_read_indices: tuple[int, ...] | None = None,
    work_write_indices: tuple[int, ...] | None = None,
) -> compute.Kernel | None:
    if program_source is not None:
        return program_source.find_inline_kernel(name, domain, constants, complete_writes)
    return _get_cached_kernel(
        key,
        name,
        src,
        domain,
        constants=constants,
        complete_writes=complete_writes,
        work_read_indices=work_read_indices,
        work_write_indices=work_write_indices,
    )


def _workgroups(count: int) -> tuple[int, int, int]:
    host = _try_native_host()
    max_x = int(host.max_dispatch_groups_x) if host is not None else 65535
    c = max(1, int(count))
    groups_x = min(c, max_x)
    return groups_x, max(1, (c + groups_x - 1) // groups_x), 1


def _workgroups_threads(threads: int, block_size: int = 256) -> tuple[int, int, int]:
    return _workgroups(max(1, (max(1, int(threads)) + block_size - 1) // block_size))


def _meta_buf(ints: Sequence[int]) -> compute.Buffer:
    """Persistent ring-slab metadata buffer fallback for >128B (>32 int32) layouts."""
    return _ring_meta_buf(ints)


_PORTABLE_KERNEL_ONLY = ContextVar("infernux_nn_portable_kernel_only", default=False)


@contextmanager
def portable_kernel_scope(enabled: bool = True):
    """Select portable kernels for this context during offline baking."""
    token = _PORTABLE_KERNEL_ONLY.set(bool(enabled))
    try:
        yield
    finally:
        _PORTABLE_KERNEL_ONLY.reset(token)


def _max_wg_storage_bytes() -> int:
    if _PORTABLE_KERNEL_ONLY.get():
        return 16384
    host = _try_native_host()
    if host is None:
        return 16384
    caps = host.device_capabilities
    return int(caps.get("max_workgroup_storage_bytes") or 16384)


def _can_use_wave_arith() -> bool:
    if _PORTABLE_KERNEL_ONLY.get():
        return False
    host = _try_native_host()
    if host is None or host.shader_target != "spirv":
        return False
    caps = host.device_capabilities
    if not bool(caps.get("subgroup_compute_arithmetic", False)):
        return False
    sg = int(caps.get("subgroup_size") or 0)
    min_sg = int(caps.get("min_subgroup_size") or sg)
    max_sg = int(caps.get("max_subgroup_size") or sg)
    return sg >= 4 and min_sg == sg and max_sg == sg and (256 % sg) == 0


def _can_use_sub_row_shuffle(t_d: int) -> bool:
    if _PORTABLE_KERNEL_ONLY.get():
        return False
    host = _try_native_host()
    if host is None or host.shader_target != "spirv":
        return False
    caps = host.device_capabilities
    if not bool(caps.get("subgroup_compute_shuffle", False)):
        return False
    sg = int(caps.get("subgroup_size") or 0)
    min_sg = int(caps.get("min_subgroup_size") or sg)
    max_sg = int(caps.get("max_subgroup_size") or sg)
    return sg >= t_d and min_sg == sg and max_sg == sg and (sg % t_d) == 0


_AMP_DT_CODE: dict[str, int] = {"float32": 0, "tf32": 0, "float16": 1, "bfloat16": 2}


_AMP_CODE_TO_DTYPE: dict[int, DType] = {0: _f32, 1: _f16, 2: _bf16}


def _tensor_f32_gpu(t: Any):
    """Ensure ``t`` is a contiguous float32 GPU Tensor without CPU roundtrips."""
    from ._tensor import Tensor

    if t._dtype_desc.name in ("float64", "int32", "uint32", "int64", "uint64", "complex64"):
        raise NotImplementedError(
            f"This GPU operation uses float32 arithmetic and cannot preserve {t._dtype_desc.name} values. "
            "Cast explicitly to float32 if reduced precision is intended."
        )
    t_c = t._contiguous_for_op() if isinstance(t, Tensor) else t
    if t_c._dtype_desc.name == "float32":
        return t_c, False
    return t_c.to(dtype=_f32), True


def _tensor_amp_gpu(t: Any) -> tuple[Any, int, bool]:
    """Prepare a contiguous GPU Tensor in float32 (0), float16 (1), or bfloat16 (2) without upcasting."""
    from ._tensor import Tensor

    if t._dtype_desc.name in ("float64", "int32", "uint32", "int64", "uint64", "complex64"):
        raise NotImplementedError(
            f"This GPU operation uses floating-point arithmetic and cannot preserve {t._dtype_desc.name} values. "
            "Cast explicitly to float32 if reduced precision is intended."
        )
    t_c = t._contiguous_for_op() if isinstance(t, Tensor) else t
    code = _AMP_DT_CODE.get(t_c._dtype_desc.name)
    if code is not None:
        return t_c, code, False
    t_f32 = t_c.to(dtype=_f32)
    return t_f32, 0, True


def _alloc_amp_output(numel: int, target_dt: DType) -> tuple[compute.Buffer, int]:
    """Allocate output buffer natively for float32/float16/bfloat16 (or float32 fallback for custom dtypes)."""
    code = _AMP_DT_CODE.get(target_dt.name)
    if code is not None:
        dt_alloc = _f32 if code == 0 else target_dt
        buf, _ = _alloc_target_gpu_buffer(max(1, numel), dt_alloc)
        return buf, code
    buf = compute.Buffer._empty(shape=max(1, numel), dtype=np.float32, device="gpu")
    return buf, 0


def _wrap_amp_output(buf: compute.Buffer, shape: tuple[int, ...], dt_out: int, target_dt: DType):
    from ._tensor import Tensor

    if dt_out != 0 and target_dt.name in ("float16", "bfloat16"):
        out_t = Tensor._from_buffer(buf, shape, dtype_desc=target_dt)
        buf._close(flush=False)
        return out_t
    return _wrap_f32_gpu_output(buf, shape, target_dt)


def _wrap_f32_gpu_output(buf: compute.Buffer, shape: tuple[int, ...], target_dt: DType):
    from ._tensor import Tensor

    t_f32 = Tensor._from_buffer(buf, shape, dtype_desc=_f32)
    buf._close(flush=False)
    if target_dt.name == "float32":
        return t_f32
    return t_f32.to(dtype=target_dt)


def _as_f4_view(buf: Any) -> tuple[Any, bool]:
    """Zero-copy view of a 16-byte-aligned GPU Buffer as flat ``vector4`` (128-bit ``float4``)."""
    if not isinstance(buf, compute.Buffer):
        return buf, False
    if buf._dtype.name == "vector4" and len(buf.shape) == 1:
        return buf, False
    nbytes = int(buf.nbytes)
    if nbytes < 16 or (nbytes & 15) != 0 or (int(buf._byte_offset) & 15) != 0:
        return buf, False
    viewed = object.__new__(compute.Buffer)
    viewed._configure((nbytes // 16,), "vector4", "gpu")
    viewed._host = buf._host
    viewed._native = buf._native
    viewed._byte_offset = buf._byte_offset
    viewed._readonly = buf._readonly
    viewed._ownership = "borrowed"
    return viewed, True


_SLANG_TENSOR_IO = builtin_slang("tensor_io")


def _slang_wave_reduce_prelude(use_wave: bool) -> str:
    """Emit workgroup 256-thread sum/sum2/max helpers using subgroup intrinsics (1 barrier) or portable shared tree."""
    if use_wave:
        return r"""
groupshared float s_waves_a[64];
groupshared float s_waves_b[64];
groupshared float2 s_waves2_a[64];
groupshared float2 s_waves2_b[64];

float wg_reduce_sum_a(float val, uint lane)
{
    float w = WaveActiveSum(val);
    uint sg_sz = WaveGetLaneCount();
    uint sg_ln = WaveGetLaneIndex();
    uint num_w = 256u / sg_sz;
    if (sg_ln == 0u) s_waves_a[lane / sg_sz] = w;
    GroupMemoryBarrierWithGroupSync();
    float acc = 0.0f;
    for (uint i = sg_ln; i < num_w; i += sg_sz) acc += s_waves_a[i];
    return WaveActiveSum(acc);
}

float wg_reduce_sum_b(float val, uint lane)
{
    float w = WaveActiveSum(val);
    uint sg_sz = WaveGetLaneCount();
    uint sg_ln = WaveGetLaneIndex();
    uint num_w = 256u / sg_sz;
    if (sg_ln == 0u) s_waves_b[lane / sg_sz] = w;
    GroupMemoryBarrierWithGroupSync();
    float acc = 0.0f;
    for (uint i = sg_ln; i < num_w; i += sg_sz) acc += s_waves_b[i];
    return WaveActiveSum(acc);
}

float wg_reduce_max_a(float val, uint lane)
{
    float w = WaveActiveMax(val);
    uint sg_sz = WaveGetLaneCount();
    uint sg_ln = WaveGetLaneIndex();
    uint num_w = 256u / sg_sz;
    if (sg_ln == 0u) s_waves_a[lane / sg_sz] = w;
    GroupMemoryBarrierWithGroupSync();
    float acc = asfloat(0xFF800000u);
    for (uint i = sg_ln; i < num_w; i += sg_sz) acc = max(acc, s_waves_a[i]);
    return WaveActiveMax(acc);
}

float2 wg_reduce_sum2_a(float2 val, uint lane)
{
    float2 w = WaveActiveSum(val);
    uint sg_sz = WaveGetLaneCount();
    uint sg_ln = WaveGetLaneIndex();
    uint num_w = 256u / sg_sz;
    if (sg_ln == 0u) s_waves2_a[lane / sg_sz] = w;
    GroupMemoryBarrierWithGroupSync();
    float2 acc = float2(0.0f, 0.0f);
    for (uint i = sg_ln; i < num_w; i += sg_sz) acc += s_waves2_a[i];
    return WaveActiveSum(acc);
}

float2 wg_reduce_sum2_b(float2 val, uint lane)
{
    float2 w = WaveActiveSum(val);
    uint sg_sz = WaveGetLaneCount();
    uint sg_ln = WaveGetLaneIndex();
    uint num_w = 256u / sg_sz;
    if (sg_ln == 0u) s_waves2_b[lane / sg_sz] = w;
    GroupMemoryBarrierWithGroupSync();
    float2 acc = float2(0.0f, 0.0f);
    for (uint i = sg_ln; i < num_w; i += sg_sz) acc += s_waves2_b[i];
    return WaveActiveSum(acc);
}
"""
    return r"""
groupshared float s_red_a[256];
groupshared float s_red_b[256];
// A second reduction can start before every subgroup has read the first pair.
groupshared float s_red_c[256];
groupshared float s_red_d[256];

float wg_reduce_sum_a(float val, uint lane)
{
    s_red_a[lane] = val;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lane < s) s_red_a[lane] += s_red_a[lane + s];
        GroupMemoryBarrierWithGroupSync();
    }
    return s_red_a[0];
}

float wg_reduce_sum_b(float val, uint lane)
{
    s_red_b[lane] = val;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lane < s) s_red_b[lane] += s_red_b[lane + s];
        GroupMemoryBarrierWithGroupSync();
    }
    return s_red_b[0];
}

float wg_reduce_max_a(float val, uint lane)
{
    s_red_a[lane] = val;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lane < s) s_red_a[lane] = max(s_red_a[lane], s_red_a[lane + s]);
        GroupMemoryBarrierWithGroupSync();
    }
    return s_red_a[0];
}

float2 wg_reduce_sum2_a(float2 val, uint lane)
{
    s_red_a[lane] = val.x;
    s_red_b[lane] = val.y;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lane < s) {
            s_red_a[lane] += s_red_a[lane + s];
            s_red_b[lane] += s_red_b[lane + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    return float2(s_red_a[0], s_red_b[0]);
}

float2 wg_reduce_sum2_b(float2 val, uint lane)
{
    s_red_c[lane] = val.x;
    s_red_d[lane] = val.y;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lane < s) {
            s_red_c[lane] += s_red_c[lane + s];
            s_red_d[lane] += s_red_d[lane + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    return float2(s_red_c[0], s_red_d[0]);
}
"""


def _cas_atomic_add_f32_slang(buf_name: str) -> str:
    return f"""
void atomic_add_{buf_name}(uint idx, float delta)
{{
    if (delta == 0.0f) return;
    uint orig = {buf_name}[idx].load();
    [allow_uav_condition]
    for (;;) {{
        uint assumed = orig;
        orig = {buf_name}[idx].compareExchange(assumed, asuint(asfloat(assumed) + delta));
        if (orig == assumed) break;
    }}
}}
"""


def _hw_atomic_add_f32_slang(buf_name: str) -> str:
    return f"""
void atomic_add_{buf_name}(uint idx, float delta)
{{
    if (delta == 0.0f) return;
    InterlockedAdd({buf_name}[idx], delta);
}}
"""


def _has_hw_f32_atomic_add() -> bool:
    if _PORTABLE_KERNEL_ONLY.get():
        return False
    host = _try_native_host()
    return bool(
        host is not None
        and host.shader_target == "spirv"
        and host.shader_buffer_float32_atomic_add
    )


def _atomic_f32_target_view(f32_buf: Any, hw_f32_atomic: bool) -> tuple[Any, bool]:
    if not isinstance(f32_buf, compute.Buffer):
        return f32_buf, False
    if hw_f32_atomic:
        return _as_f32_word_view(f32_buf, max(1, int(f32_buf.element_count)))
    return _as_u32_word_view(f32_buf)


def _get_atomic_f32_kernel(
    key: tuple[Any, ...],
    name: str,
    cas_src: str,
    buf_name: str,
    domain: str | None = None,
    *,
    hw_f32_atomic: bool,
    constants: dict[str, int] | None = None,
    complete_writes: tuple[str, ...] = (),
    work_read_indices: tuple[int, ...] | None = None,
    work_write_indices: tuple[int, ...] | None = None,
) -> compute.Kernel:
    full_key = (*key, "hw_f32" if hw_f32_atomic else "cas_u32")
    cached = _KERNEL_CACHE.get(full_key)
    if cached is not None:
        return cached
    if hw_f32_atomic:
        flag_decl = (
            "static const int INX_ENABLE_FLOAT32_ATOMIC_ADD = 1;\n"
            if "INX_ENABLE_FLOAT32_ATOMIC_ADD" not in cas_src
            else ""
        )
        src = cas_src.replace(
            f"RWStructuredBuffer<Atomic<uint>> {buf_name};",
            f"RWStructuredBuffer<float> {buf_name};",
            1,
        ).replace(
            f"RWStructuredBuffer<uint> {buf_name};",
            f"RWStructuredBuffer<float> {buf_name};",
            1,
        ).replace(
            _cas_atomic_add_f32_slang(buf_name),
            flag_decl + _hw_atomic_add_f32_slang(buf_name),
            1,
        )
        kern_name = f"{name}_f32atomic"
    else:
        src = cas_src
        kern_name = name
    kern = _make_inline_slang_kernel(
        kern_name,
        src,
        "main",
        domain,
        constants=constants,
        complete_writes=complete_writes,
        work_read_indices=work_read_indices,
        work_write_indices=work_write_indices,
    )
    _KERNEL_CACHE[full_key] = kern
    return kern


def _can_use_coopmat_gemm() -> tuple[bool, int]:
    """Return ``(supported, subgroup_size)`` when 16x16x16 FP16->FP32 CoopMat is hardware-supported and within workgroup limits."""
    if _PORTABLE_KERNEL_ONLY.get():
        return False, 0
    host = _try_native_host()
    if host is None or host.shader_target != "spirv" or not host.cooperative_matrix_fp16_acc_fp32_16x16x16:
        return False, 0
    caps = host.device_capabilities
    sg = int(caps.get("subgroup_size") or 0)
    min_sg = int(caps.get("min_subgroup_size") or sg)
    max_sg = int(caps.get("max_subgroup_size") or sg)
    if sg not in (32, 64) or min_sg != sg or max_sg != sg:
        return False, 0
    if int(caps.get("max_workgroup_storage_bytes") or 0) < 22784:
        return False, 0
    if int(caps.get("max_workgroup_invocations") or 0) < 4 * sg:
        return False, 0
    return True, sg


def _can_use_coopvec() -> bool:
    if _PORTABLE_KERNEL_ONLY.get():
        return False
    host = _try_native_host()
    return bool(
        host is not None
        and host.shader_target == "spirv"
        and host.cooperative_vector_fp16
    )


def _compute_batch_strides(bshape: tuple[int, ...], operand_bshape: tuple[int, ...], mat_elems: int) -> list[int]:
    ndim = len(bshape)
    padded = (1,) * (ndim - len(operand_bshape)) + operand_bshape
    raw_strides = [0] * ndim
    running = mat_elems
    for d in range(ndim - 1, -1, -1):
        raw_strides[d] = 0 if padded[d] == 1 else running
        running *= padded[d]
    return raw_strides


def _wrap_reentrant_gpu_op(fn):
    @wraps(fn)
    def _wrapped(*args, **kwargs):
        with _coalesce_commands():
            return fn(*args, **kwargs)

    return _wrapped
