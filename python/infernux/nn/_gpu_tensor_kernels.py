"""GPU kernels for strided tensor copies, dtype conversion, and block quantization."""

from __future__ import annotations

import math
import struct
import threading
from typing import Any, Sequence

import numpy as np

from infernux import compute
from infernux._compiler.kernel_contract import ARRAY_KINDS
from infernux._compute_recording import _coalesce_commands as _coalesce_commands

from .arena import (
    alloc_gpu_f32_slab as alloc_gpu_f32_slab,
    alloc_gpu_slab as alloc_gpu_slab,
    recycle_gpu_slab as recycle_gpu_slab,
)
from .dtypes import CUSTOM_ENCODED_DTYPES, DType, QuantizationSpec, resolve_dtype


# Canonical dtype integer codes shared with Slang kernels
_DT_CODE: dict[str, int] = {
    "float64": 0,
    "float32": 1,
    "tf32": 2,
    "float16": 3,
    "bfloat16": 4,
    "float8_e4m3fn": 5,
    "float8_e5m2": 6,
    "int64": 7,
    "uint64": 8,
    "int32": 9,
    "uint32": 10,
    "int16": 11,
    "uint16": 12,
    "int8": 13,
    "uint8": 14,
    "int4": 15,
    "uint4": 16,
    "nf4": 17,
    "bool": 18,
    "complex64": 19,
}

_KERNEL_CACHE: dict[str, compute.Kernel] = {}
_RING_META_LOCK = threading.Lock()
_RING_META_POOL: dict[tuple[int, int], compute.Buffer] = {}


def _try_native_host():
    try:
        return compute._native_compute_host()
    except compute.ComputeCapabilityError:
        return None


def _workgroups_1d(threads: int, block_size: int = 256) -> tuple[int, int, int]:
    total_groups = max(1, (max(1, int(threads)) + block_size - 1) // block_size)
    host = _try_native_host()
    max_x = int(host.max_dispatch_groups_x) if host is not None else 65535
    gx = min(total_groups, max_x)
    gy = max(1, (total_groups + gx - 1) // gx)
    return gx, gy, 1


def _slang_push_meta_decl(num_vec4: int) -> str:
    if not 1 <= num_vec4 <= 8:
        raise ValueError(f"Push constant Meta requires 1..8 int4 vectors (<= 128B), got {num_vec4}")
    if num_vec4 == 1:
        return r"""
struct Meta { int4 v0; };
INX_ROOT_CONSTANTS ConstantBuffer<Meta> meta;
int meta_i(uint k)
{
    int4 q = meta.v0;
    uint lane = k & 3u;
    return (lane == 0u) ? q.x : ((lane == 1u) ? q.y : ((lane == 2u) ? q.z : q.w));
}
uint meta_u(uint k) { return uint(meta_i(k)); }
float meta_f(uint k) { return asfloat(uint(meta_i(k))); }
"""
    return f"""
struct Meta {{ int4 v[{num_vec4}]; }};
INX_ROOT_CONSTANTS ConstantBuffer<Meta> meta;
int meta_i(uint k)
{{
    int4 q = meta.v[k >> 2u];
    uint lane = k & 3u;
    return (lane == 0u) ? q.x : ((lane == 1u) ? q.y : ((lane == 2u) ? q.z : q.w));
}}
uint meta_u(uint k) {{ return uint(meta_i(k)); }}
float meta_f(uint k) {{ return asfloat(uint(meta_i(k))); }}
"""


def _pack_push_meta(vals: Sequence[int], num_vec4: int) -> bytes:
    total_ints = 4 * num_vec4
    n = len(vals)
    if n > total_ints:
        raise ValueError(f"Metadata count {n} exceeds {total_ints} int32 slots")
    padded = [int(v) for v in vals]
    if n < total_ints:
        padded.extend([0] * (total_ints - n))
    return struct.pack(f"<{total_ints}i", *padded)


def _launch_push(
    kern: compute.Kernel,
    bufs: tuple[Any, ...],
    groups: tuple[int, int, int] | None = None,
    *,
    push_constants: bytes | None = None,
) -> None:
    compute.launch(kern, bufs, *(groups or ()), push_constants=push_constants or b"")


def _ring_meta_buf(ints: Sequence[int]) -> compute.Buffer:
    """Persistent disjoint-ring-reused metadata buffer for exotic >128B (>13D) tensor layouts."""
    arr = np.asarray(ints, dtype=np.int32)
    req = max(4, ((int(arr.size) + 15) // 16) * 16)
    host = _try_native_host()
    host_id = int(host.identity) if host is not None else 0
    key = (host_id, req)
    with _RING_META_LOCK:
        backing = _RING_META_POOL.get(key)
        if backing is None or backing.closed:
            backing = compute.Buffer._empty(shape=req, dtype=np.int32, device="gpu")
            ring_fn = getattr(backing._native, "enable_disjoint_ring_storage_reuse", None)
            if ring_fn is not None:
                ring_fn()
            else:
                backing._enable_overwrite_storage_reuse()
            _RING_META_POOL[key] = backing
        if arr.size < req:
            pad = np.zeros((req,), dtype=np.int32)
            pad[: arr.size] = arr
            backing.set_data(pad)
        else:
            backing.set_data(arr)
        return backing.view(offset=0, count=max(1, int(arr.size)), readonly=True)


_SLANG_CODEC_HELPERS = r"""
uint load_u16_lane(StructuredBuffer<uint> buf, uint elem_idx)
{
    uint word = buf[elem_idx >> 1u];
    return (word >> ((elem_idx & 1u) * 16u)) & 0xFFFFu;
}

uint load_u8_lane(StructuredBuffer<uint> buf, uint elem_idx)
{
    uint word = buf[elem_idx >> 2u];
    return (word >> ((elem_idx & 3u) * 8u)) & 0xFFu;
}

uint load_u4_lane(StructuredBuffer<uint> buf, uint elem_idx)
{
    uint byte_val = load_u8_lane(buf, elem_idx >> 1u);
    return (byte_val >> ((elem_idx & 1u) * 4u)) & 0x0Fu;
}

float nf4_lookup(uint idx)
{
    switch (idx & 15u) {
    case 0u: return -1.0f;
    case 1u: return -0.69619280f;
    case 2u: return -0.52507305f;
    case 3u: return -0.39491749f;
    case 4u: return -0.28444138f;
    case 5u: return -0.18477343f;
    case 6u: return -0.09105004f;
    case 7u: return 0.0f;
    case 8u: return 0.07958030f;
    case 9u: return 0.16093020f;
    case 10u: return 0.24611230f;
    case 11u: return 0.33791524f;
    case 12u: return 0.44070983f;
    case 13u: return 0.56261700f;
    case 14u: return 0.72295684f;
    default: return 1.0f;
    }
}

uint nf4_quantize_nibble(float v)
{
    if (v <= -0.84809640f) return 0u;
    if (v <= -0.61063293f) return 1u;
    if (v <= -0.45999527f) return 2u;
    if (v <= -0.33967943f) return 3u;
    if (v <= -0.23460741f) return 4u;
    if (v <= -0.13791173f) return 5u;
    if (v <= -0.04552502f) return 6u;
    if (v <= 0.03979015f) return 7u;
    if (v <= 0.12025525f) return 8u;
    if (v <= 0.20352125f) return 9u;
    if (v <= 0.29201377f) return 10u;
    if (v <= 0.38931254f) return 11u;
    if (v <= 0.50166342f) return 12u;
    if (v <= 0.64278692f) return 13u;
    if (v <= 0.86147842f) return 14u;
    return 15u;
}

float decode_f64_words_to_f32(uint lo, uint hi)
{
    uint sign = (hi >> 31u) << 31u;
    int exp64 = int((hi >> 20u) & 0x7FFu);
    uint mant_hi = hi & 0xFFFFFu;
    if (exp64 == 0x7FF) {
        uint is_nan = (mant_hi != 0u || lo != 0u) ? 0x00400000u : 0u;
        return asfloat(sign | 0x7F800000u | is_nan);
    }
    if (exp64 == 0) {
        return asfloat(sign);
    }
    int exp32 = exp64 - 1023 + 127;
    if (exp32 >= 255) {
        return asfloat(sign | 0x7F800000u);
    }
    if (exp32 <= 0) {
        if (exp32 < -23) return asfloat(sign);
        uint full_m = 0x00800000u | (mant_hi << 3u) | (lo >> 29u);
        uint shifted = full_m >> uint(1 - exp32);
        return asfloat(sign | shifted);
    }
    uint mant23 = (mant_hi << 3u) | (lo >> 29u);
    uint guard = (lo >> 28u) & 1u;
    uint sticky = (lo & 0x0FFFFFFFu) != 0u ? 1u : 0u;
    if (guard != 0u && (sticky != 0u || (mant23 & 1u) != 0u)) {
        mant23 += 1u;
        if (mant23 >= 0x00800000u) {
            mant23 = 0u;
            exp32 += 1;
            if (exp32 >= 255) return asfloat(sign | 0x7F800000u);
        }
    }
    return asfloat(sign | (uint(exp32) << 23u) | mant23);
}

uint2 encode_f32_to_f64_words(float val)
{
    uint f = asuint(val);
    uint sign = (f >> 31u) << 31u;
    uint exp32 = (f >> 23u) & 0xFFu;
    uint mant23 = f & 0x007FFFFFu;
    if (exp32 == 0xFFu) {
        uint hi_nan = mant23 != 0u ? 0x00080000u : 0u;
        return uint2(0u, sign | 0x7FF00000u | hi_nan);
    }
    if (exp32 == 0u) {
        if (mant23 == 0u) return uint2(0u, sign);
        int e = 1 - 127;
        while ((mant23 & 0x00800000u) == 0u) {
            mant23 <<= 1u;
            e -= 1;
        }
        mant23 &= 0x007FFFFFu;
        uint exp64 = uint(e + 1023);
        return uint2((mant23 & 7u) << 29u, sign | (exp64 << 20u) | (mant23 >> 3u));
    }
    uint exp64 = (exp32 - 127u) + 1023u;
    return uint2((mant23 & 7u) << 29u, sign | (exp64 << 20u) | (mant23 >> 3u));
}

uint encode_f32_to_bf16_bits(float val)
{
    if (isnan(val)) return 0x7FC0u;
    uint u = asuint(val);
    uint lsb = (u >> 16u) & 1u;
    return ((u + 0x7FFFu + lsb) >> 16u) & 0xFFFFu;
}

float decode_fp8_e4m3fn(uint b)
{
    float s = ((b & 0x80u) != 0u) ? -1.0f : 1.0f;
    uint e = (b >> 3u) & 0x0Fu;
    uint m = b & 0x07u;
    if (e == 15u && m == 7u) return asfloat(0x7FC00000u);
    if (e == 0u) return s * (float(m) * (1.0f / 512.0f));
    return s * ldexp(1.0f + float(m) * 0.125f, int(e) - 7);
}

uint encode_f32_to_fp8_e4m3fn(float val)
{
    uint f = asuint(val);
    uint sign = ((f >> 31u) & 1u) << 7u;
    if (isnan(val)) return sign | 0x7Fu;
    float av = abs(val);
    if (av >= 448.0f) return sign | 0x7Eu;
    if (av < (1.0f / 512.0f)) return sign;
    if (av < (1.0f / 64.0f)) {
        int m = clamp(int(round(av * 512.0f)), 0, 7);
        return sign | uint(m);
    }
    int eu = clamp(int(floor(log2(av))), -6, 8);
    float scaled = av / exp2(float(eu)) - 1.0f;
    int m = int(round(scaled * 8.0f));
    int carry = (m >= 8) ? 1 : 0;
    if (carry != 0) m = 0;
    int eb = eu + 7 + carry;
    if (eb > 15 || (eb == 15 && m == 7)) return sign | 0x7Eu;
    return sign | (uint(eb) << 3u) | uint(m);
}

float decode_fp8_e5m2(uint b)
{
    return unpackHalf2x16ToFloat((b & 0xFFu) << 8u).x;
}

uint encode_f32_to_fp8_e5m2(float val)
{
    uint f = asuint(val);
    uint sign = ((f >> 31u) & 1u) << 7u;
    if (isnan(val)) return sign | 0x7Fu;
    if (isinf(val)) return sign | 0x7Cu;
    uint u16 = packHalf2x16(float2(val, 0.0f)) & 0xFFFFu;
    uint lsb = (u16 >> 8u) & 1u;
    uint rounded = u16 + 0x7Fu + lsb;
    uint fp8 = (rounded >> 8u) & 0xFFu;
    if (((fp8 >> 2u) & 0x1Fu) == 0x1Fu) return sign | 0x7Cu;
    return fp8;
}

float decode_element_to_f32(StructuredBuffer<uint> src, uint elem_idx, int dt_code)
{
    switch (dt_code) {
    case 0: return decode_f64_words_to_f32(src[elem_idx * 2u], src[elem_idx * 2u + 1u]);
    case 1:
    case 2: return asfloat(src[elem_idx]);
    case 3: return unpackHalf2x16ToFloat(load_u16_lane(src, elem_idx)).x;
    case 4: return asfloat(load_u16_lane(src, elem_idx) << 16u);
    case 5: return decode_fp8_e4m3fn(load_u8_lane(src, elem_idx));
    case 6: return decode_fp8_e5m2(load_u8_lane(src, elem_idx));
    case 7: {
        uint lo = src[elem_idx * 2u];
        int hi = asint(src[elem_idx * 2u + 1u]);
        return float(hi) * 4294967296.0f + float(lo);
    }
    case 8: {
        uint lo = src[elem_idx * 2u];
        uint hi = src[elem_idx * 2u + 1u];
        return float(hi) * 4294967296.0f + float(lo);
    }
    case 9: return float(asint(src[elem_idx]));
    case 10: return float(src[elem_idx]);
    case 11: {
        uint u = load_u16_lane(src, elem_idx);
        int s = (u >= 32768u) ? (int(u) - 65536) : int(u);
        return float(s);
    }
    case 12: return float(load_u16_lane(src, elem_idx));
    case 13: {
        uint u = load_u8_lane(src, elem_idx);
        int s = (u >= 128u) ? (int(u) - 256) : int(u);
        return float(s);
    }
    case 14: return float(load_u8_lane(src, elem_idx));
    case 15: {
        uint nib = load_u4_lane(src, elem_idx);
        int s = (nib >= 8u) ? (int(nib) - 16) : int(nib);
        return float(s);
    }
    case 16: return float(load_u4_lane(src, elem_idx));
    case 17: return nf4_lookup(load_u4_lane(src, elem_idx));
    case 18: return (load_u8_lane(src, elem_idx) != 0u) ? 1.0f : 0.0f;
    default: return asfloat(src[elem_idx]);
    }
}
"""


def _get_strided_kernel() -> compute.Kernel:
    key = "strided_contiguous_pc"
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    src = (
        _SLANG_CODEC_HELPERS
        + _slang_push_meta_decl(8)
        + r"""
[[vk::binding(0, 0)]] StructuredBuffer<uint> src;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> dst;

uint compute_strided_index(uint linear_idx, int ndim, int storage_offset)
{
    uint rem = linear_idx;
    int offset = storage_offset;
    for (int d = ndim - 1; d >= 0; --d) {
        uint sz = uint(max(meta_i(uint(6 + d)), 1));
        uint coord = rem % sz;
        rem = rem / sz;
        offset += int(coord) * meta_i(uint(6 + ndim + d));
    }
    return uint(max(offset, 0));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * meta_u(4u) * 256u;
    uint numel = meta_u(0u);
    int ndim = meta_i(1u);
    int storage_offset = meta_i(2u);
    int width_bits = meta_i(3u);

    if (width_bits == 32) {
        if (idx >= numel) return;
        uint s = compute_strided_index(idx, ndim, storage_offset);
        dst[idx] = src[s];
    } else if (width_bits == 64) {
        uint pair_idx = idx >> 1u;
        if (pair_idx >= numel) return;
        uint lane = idx & 1u;
        uint s = compute_strided_index(pair_idx, ndim, storage_offset);
        dst[idx] = src[s * 2u + lane];
    } else if (width_bits == 16) {
        uint base_elem = idx * 2u;
        if (base_elem >= numel) return;
        uint s0 = compute_strided_index(base_elem, ndim, storage_offset);
        uint lo = load_u16_lane(src, s0);
        uint hi = 0u;
        if (base_elem + 1u < numel) {
            uint s1 = compute_strided_index(base_elem + 1u, ndim, storage_offset);
            hi = load_u16_lane(src, s1);
        }
        dst[idx] = lo | (hi << 16u);
    } else if (width_bits == 8) {
        uint base_elem = idx * 4u;
        if (base_elem >= numel) return;
        uint packed = 0u;
        for (uint k = 0u; k < 4u; ++k) {
            if (base_elem + k < numel) {
                uint sk = compute_strided_index(base_elem + k, ndim, storage_offset);
                packed |= (load_u8_lane(src, sk) << (k * 8u));
            }
        }
        dst[idx] = packed;
    }
}
"""
    )
    kern = compute.Kernel._from_inline_slang(key, src, "main", None, complete_writes=("dst",))
    _KERNEL_CACHE[key] = kern
    return kern


def _get_strided_kernel_large() -> compute.Kernel:
    key = "strided_contiguous_large"
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    src = _SLANG_CODEC_HELPERS + r"""
[[vk::binding(0, 0)]] StructuredBuffer<uint> src;
[[vk::binding(1, 0)]] StructuredBuffer<int> meta;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> dst;

uint compute_strided_index(uint linear_idx, int ndim, int storage_offset)
{
    uint rem = linear_idx;
    int offset = storage_offset;
    for (int d = ndim - 1; d >= 0; --d) {
        uint sz = uint(max(meta[6 + d], 1));
        uint coord = rem % sz;
        rem = rem / sz;
        offset += int(coord) * meta[6 + ndim + d];
    }
    return uint(max(offset, 0));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * uint(meta[4]) * 256u;
    uint numel = uint(meta[0]);
    int ndim = meta[1];
    int storage_offset = meta[2];
    int width_bits = meta[3];

    if (width_bits == 32) {
        if (idx >= numel) return;
        uint s = compute_strided_index(idx, ndim, storage_offset);
        dst[idx] = src[s];
    } else if (width_bits == 64) {
        uint pair_idx = idx >> 1u;
        if (pair_idx >= numel) return;
        uint lane = idx & 1u;
        uint s = compute_strided_index(pair_idx, ndim, storage_offset);
        dst[idx] = src[s * 2u + lane];
    } else if (width_bits == 16) {
        uint base_elem = idx * 2u;
        if (base_elem >= numel) return;
        uint s0 = compute_strided_index(base_elem, ndim, storage_offset);
        uint lo = load_u16_lane(src, s0);
        uint hi = 0u;
        if (base_elem + 1u < numel) {
            uint s1 = compute_strided_index(base_elem + 1u, ndim, storage_offset);
            hi = load_u16_lane(src, s1);
        }
        dst[idx] = lo | (hi << 16u);
    } else if (width_bits == 8) {
        uint base_elem = idx * 4u;
        if (base_elem >= numel) return;
        uint packed = 0u;
        for (uint k = 0u; k < 4u; ++k) {
            if (base_elem + k < numel) {
                uint sk = compute_strided_index(base_elem + k, ndim, storage_offset);
                packed |= (load_u8_lane(src, sk) << (k * 8u));
            }
        }
        dst[idx] = packed;
    }
}
"""
    kern = compute.Kernel._from_inline_slang(key, src, "main", None, complete_writes=("dst",))
    _KERNEL_CACHE[key] = kern
    return kern


def _get_decode_to_f32_kernel() -> compute.Kernel:
    key = "decode_to_f32_pc"
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    src = (
        _SLANG_CODEC_HELPERS
        + _slang_push_meta_decl(1)
        + r"""
[[vk::binding(0, 0)]] StructuredBuffer<uint> src;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> dst;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * meta_u(2u) * 256u;
    uint numel = meta_u(0u);
    if (idx >= numel) return;
    int dt_code = meta_i(1u);
    dst[idx] = decode_element_to_f32(src, idx, dt_code);
}
"""
    )
    kern = compute.Kernel._from_inline_slang(key, src, "main", None, complete_writes=("dst",))
    _KERNEL_CACHE[key] = kern
    return kern


def _get_encode_from_f32_kernel() -> compute.Kernel:
    key = "encode_from_f32_pc"
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    src = (
        _SLANG_CODEC_HELPERS
        + _slang_push_meta_decl(1)
        + r"""
[[vk::binding(0, 0)]] StructuredBuffer<float> src;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> dst;

uint encode_u16_elem(float v, int dt_code)
{
    if (dt_code == 3) return packHalf2x16(float2(v, 0.0f)) & 0xFFFFu;
    if (dt_code == 4) return encode_f32_to_bf16_bits(v);
    if (dt_code == 11) {
        int q = clamp(int(trunc(v)), -32768, 32767);
        return uint(q) & 0xFFFFu;
    }
    uint u = uint(clamp(trunc(v), 0.0f, 65535.0f));
    return u & 0xFFFFu;
}

uint encode_u8_elem(float v, int dt_code, int round_mode)
{
    if (dt_code == 5) return encode_f32_to_fp8_e4m3fn(v);
    if (dt_code == 6) return encode_f32_to_fp8_e5m2(v);
    if (dt_code == 13) {
        float fv = (round_mode != 0) ? round(v) : trunc(v);
        int q = clamp(int(fv), -128, 127);
        return uint(q) & 0xFFu;
    }
    if (dt_code == 14) {
        float fv = (round_mode != 0) ? round(v) : trunc(v);
        uint q = uint(clamp(fv, 0.0f, 255.0f));
        return q & 0xFFu;
    }
    return (v != 0.0f && !isnan(v)) ? 1u : 0u;
}

uint encode_u4_elem(float v, int dt_code)
{
    if (dt_code == 15) {
        int q = clamp(int(round(v)), -8, 7);
        return uint(q) & 0x0Fu;
    }
    if (dt_code == 16) {
        uint q = uint(clamp(round(v), 0.0f, 15.0f));
        return q & 0x0Fu;
    }
    return nf4_quantize_nibble(v);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * meta_u(3u) * 256u;
    uint numel = meta_u(0u);
    int dt_code = meta_i(1u);
    int round_mode = meta_i(2u);

    if (dt_code == 0) {
        uint elem = idx >> 1u;
        if (elem >= numel) return;
        uint2 words = encode_f32_to_f64_words(src[elem]);
        dst[idx] = ((idx & 1u) == 0u) ? words.x : words.y;
    } else if (dt_code == 1 || dt_code == 2) {
        if (idx >= numel) return;
        dst[idx] = asuint(src[idx]);
    } else if (dt_code == 7) {
        uint elem = idx >> 1u;
        if (elem >= numel) return;
        float v = trunc(src[elem]);
        if ((idx & 1u) == 0u) {
            int s = int(v);
            dst[idx] = asuint(s);
        } else {
            dst[idx] = (v < 0.0f) ? 0xFFFFFFFFu : 0u;
        }
    } else if (dt_code == 8) {
        uint elem = idx >> 1u;
        if (elem >= numel) return;
        float v = max(trunc(src[elem]), 0.0f);
        dst[idx] = ((idx & 1u) == 0u) ? uint(v) : 0u;
    } else if (dt_code == 9) {
        if (idx >= numel) return;
        dst[idx] = asuint(int(trunc(src[idx])));
    } else if (dt_code == 10) {
        if (idx >= numel) return;
        dst[idx] = uint(max(trunc(src[idx]), 0.0f));
    } else if (dt_code == 3 || dt_code == 4 || dt_code == 11 || dt_code == 12) {
        uint base = idx * 2u;
        if (base >= numel) return;
        uint lo = encode_u16_elem(src[base], dt_code);
        uint hi = (base + 1u < numel) ? encode_u16_elem(src[base + 1u], dt_code) : 0u;
        dst[idx] = lo | (hi << 16u);
    } else if (dt_code == 5 || dt_code == 6 || dt_code == 13 || dt_code == 14 || dt_code == 18) {
        uint base = idx * 4u;
        if (base >= numel) return;
        uint packed = 0u;
        for (uint k = 0u; k < 4u; ++k) {
            if (base + k < numel) {
                packed |= (encode_u8_elem(src[base + k], dt_code, round_mode) << (k * 8u));
            }
        }
        dst[idx] = packed;
    } else if (dt_code == 15 || dt_code == 16 || dt_code == 17) {
        uint base = idx * 8u;
        if (base >= numel) return;
        uint packed = 0u;
        for (uint k = 0u; k < 8u; ++k) {
            if (base + k < numel) {
                packed |= (encode_u4_elem(src[base + k], dt_code) << (k * 4u));
            }
        }
        dst[idx] = packed;
    }
}
"""
    )
    kern = compute.Kernel._from_inline_slang(key, src, "main", None, complete_writes=("dst",))
    _KERNEL_CACHE[key] = kern
    return kern


def _get_int_exact_cast_kernel() -> compute.Kernel:
    key = "int_exact_cast_pc"
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    src = (
        _slang_push_meta_decl(1)
        + r"""
[[vk::binding(0, 0)]] StructuredBuffer<uint> src;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> dst;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * meta_u(3u) * 256u;
    uint numel = meta_u(0u);
    int src_code = meta_i(1u);
    int dst_code = meta_i(2u);

    if (dst_code == 7 || dst_code == 8) {
        uint elem = idx >> 1u;
        if (elem >= numel) return;
        uint lo = 0u;
        uint hi = 0u;
        if (src_code == 7 || src_code == 8) {
            lo = src[elem * 2u];
            hi = src[elem * 2u + 1u];
        } else if (src_code == 9) {
            int v = asint(src[elem]);
            lo = asuint(v);
            hi = (v < 0) ? 0xFFFFFFFFu : 0u;
        } else {
            lo = src[elem];
            hi = 0u;
        }
        dst[idx] = ((idx & 1u) == 0u) ? lo : hi;
    } else {
        if (idx >= numel) return;
        if (src_code == 7 || src_code == 8) {
            dst[idx] = src[idx * 2u];
        } else {
            dst[idx] = src[idx];
        }
    }
}
"""
    )
    kern = compute.Kernel._from_inline_slang(key, src, "main", None, complete_writes=("dst",))
    _KERNEL_CACHE[key] = kern
    return kern


def _get_quant_scale_apply_kernel() -> compute.Kernel:
    key = "quant_scale_apply_pc"
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    src = (
        _slang_push_meta_decl(3)
        + r"""
[[vk::binding(0, 0)]] StructuredBuffer<float> src;
[[vk::binding(1, 0)]] StructuredBuffer<float> scales;
[[vk::binding(2, 0)]] StructuredBuffer<float> zp_buf;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> dst;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * meta_u(8u) * 256u;
    uint numel = meta_u(0u);
    if (idx >= numel) return;

    int mode = meta_i(1u);      // 0 = quantize (x / s + zp), 1 = dequantize ((x - zp) * s)
    int scheme = meta_i(2u);    // 0 = per_tensor, 1 = per_channel, 2 = block
    uint inner_stride = uint(max(meta_i(3u), 1));
    uint axis_dim = uint(max(meta_i(4u), 1));
    uint group_size = uint(max(meta_i(5u), 1));
    float max_q = meta_f(6u);
    int flags = meta_i(7u);
    bool is_asym = (flags & 1) != 0;
    bool has_zp = (flags & 2) != 0;

    uint scale_idx = 0u;
    if (scheme == 1) {
        scale_idx = (idx / inner_stride) % axis_dim;
    } else if (scheme == 2) {
        scale_idx = idx / group_size;
    }

    float raw_s = scales[scale_idx];
    float x = src[idx];
    if (mode == 0) {
        if (is_asym) {
            float vmin = scales[0];
            float vmax = zp_buf[0];
            float sc = max((vmax - vmin) / max_q, 1e-12f);
            float zp = clamp(round(-vmin / sc), 0.0f, max_q);
            dst[idx] = x / sc + zp;
        } else {
            float sc = max(raw_s / max_q, 1e-12f);
            dst[idx] = x / sc;
        }
    } else {
        float sc = raw_s;
        float zp = has_zp ? zp_buf[0] : 0.0f;
        dst[idx] = (x - zp) * sc;
    }
}
"""
    )
    kern = compute.Kernel._from_inline_slang(key, src, "main", None, complete_writes=("dst",))
    _KERNEL_CACHE[key] = kern
    return kern


def _get_asym_params_kernel() -> compute.Kernel:
    key = "quant_asym_params_pc"
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    src = (
        _slang_push_meta_decl(1)
        + r"""
[[vk::binding(0, 0)]] StructuredBuffer<float> vmin_buf;
[[vk::binding(1, 0)]] StructuredBuffer<float> vmax_buf;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> out_scale;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> out_zp;

[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x > 0u) return;
    float vmin = vmin_buf[0];
    float vmax = vmax_buf[0];
    float max_q = meta_f(0u);
    float sc = max((vmax - vmin) / max_q, 1e-12f);
    float zp = clamp(round(-vmin / sc), 0.0f, max_q);
    out_scale[0] = sc;
    out_zp[0] = zp;
}
"""
    )
    kern = compute.Kernel._from_inline_slang(
        key, src, "main", None, complete_writes=("out_scale", "out_zp")
    )
    _KERNEL_CACHE[key] = kern
    return kern


def _get_scale_div_kernel() -> compute.Kernel:
    key = "quant_scale_div_pc"
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    src = (
        _slang_push_meta_decl(1)
        + r"""
[[vk::binding(0, 0)]] StructuredBuffer<float> amax_buf;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> out_scale;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * meta_u(2u) * 256u;
    uint n = meta_u(0u);
    if (idx >= n) return;
    float max_q = meta_f(1u);
    out_scale[idx] = max(amax_buf[idx] / max_q, 1e-12f);
}
"""
    )
    kern = compute.Kernel._from_inline_slang(key, src, "main", None, complete_writes=("out_scale",))
    _KERNEL_CACHE[key] = kern
    return kern


def _get_complex_kernel() -> compute.Kernel:
    key = "complex64_ops_pc"
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    src = (
        _slang_push_meta_decl(1)
        + r"""
[[vk::binding(0, 0)]] StructuredBuffer<float> src;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> dst;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * meta_u(2u) * 256u;
    uint numel = meta_u(0u);
    int op = meta_i(1u); // 0=conj (2*numel), 1=real (numel), 2=imag (numel), 3=real_to_c64 (2*numel), 4=imag_to_c64 (2*numel)
    if (op == 0) {
        if (idx >= numel * 2u) return;
        float v = src[idx];
        dst[idx] = ((idx & 1u) == 1u) ? -v : v;
    } else if (op == 1) {
        if (idx >= numel) return;
        dst[idx] = src[idx * 2u];
    } else if (op == 2) {
        if (idx >= numel) return;
        dst[idx] = src[idx * 2u + 1u];
    } else if (op == 3) {
        if (idx >= numel * 2u) return;
        dst[idx] = ((idx & 1u) == 0u) ? src[idx >> 1u] : 0.0f;
    } else if (op == 4) {
        if (idx >= numel * 2u) return;
        dst[idx] = ((idx & 1u) == 1u) ? src[idx >> 1u] : 0.0f;
    }
}
"""
    )
    kern = compute.Kernel._from_inline_slang(key, src, "main", None, complete_writes=("dst",))
    _KERNEL_CACHE[key] = kern
    return kern


def _as_u32_word_view(buf: Any) -> tuple[Any, bool]:
    """View any GPU ``compute.Buffer`` as a flat ``uint32`` word buffer without copying."""
    if not isinstance(buf, compute.Buffer):
        return buf, False
    if buf._dtype.scalar == np.dtype(np.uint32) and buf._dtype.lanes == 1 and len(buf.shape) == 1:
        return buf, False
    n_words = max(1, int(buf.nbytes) // 4)
    viewed = object.__new__(compute.Buffer)
    viewed._configure((n_words,), np.uint32, "gpu")
    viewed._host = buf._host
    viewed._native = buf._native
    viewed._byte_offset = buf._byte_offset
    viewed._readonly = buf._readonly
    viewed._ownership = "borrowed"
    return viewed, True


def _as_f32_word_view(buf: Any, count: int) -> tuple[Any, bool]:
    if not isinstance(buf, compute.Buffer):
        return buf, False
    if buf._dtype.scalar == np.dtype(np.float32) and buf._dtype.lanes == 1 and len(buf.shape) == 1 and buf.element_count == count:
        return buf, False
    viewed = object.__new__(compute.Buffer)
    viewed._configure((max(1, count),), np.float32, "gpu")
    viewed._host = buf._host
    viewed._native = buf._native
    viewed._byte_offset = buf._byte_offset
    viewed._readonly = buf._readonly
    viewed._ownership = "borrowed"
    return viewed, True


def _alloc_target_gpu_buffer(numel: int, dt: DType) -> tuple[compute.Buffer, int]:
    """Allocate output GPU buffer matching ``Tensor`` storage conventions + return uint32 word count."""
    if dt.name in ARRAY_KINDS:
        elems = max(1, numel)
        buf = compute.Buffer._empty(shape=elems, dtype=dt.carrier_np_dtype, device="gpu")
        words = (elems * int(dt.carrier_np_dtype.itemsize)) // 4
        return buf, words
    total_bytes = max(4, ((dt.storage_bytes(numel) + 3) // 4) * 4)
    words = total_bytes // 4
    buf = compute.Buffer._empty(shape=words, dtype=np.uint32, device="gpu")
    return buf, words


def _float_bits_i32(val: float) -> int:
    return struct.unpack("<i", struct.pack("<f", float(val)))[0]


def gpu_strided_contiguous(tensor: Any) -> compute.Buffer:
    """Materialize any non-contiguous / offset N-D GPU Tensor into a contiguous GPU Buffer."""
    dt: DType = tensor._dtype_desc
    numel = int(tensor.numel())
    dst_buf, dst_words = _alloc_target_gpu_buffer(numel, dt)
    if numel == 0:
        zeros = np.zeros(dst_buf.shape, dtype=dst_buf.dtype)
        dst_buf.set_data(zeros)
        return dst_buf

    width_bits = 64 if dt.bit_width == 64 else (32 if dt.bit_width == 32 else (16 if dt.bit_width == 16 else 8))
    ndim = len(tensor.shape)
    groups = _workgroups_1d(dst_words, 256)
    meta_list = [numel, ndim, int(tensor._storage_offset), width_bits, groups[0], 0]
    meta_list.extend(int(s) for s in tensor.shape)
    meta_list.extend(int(st) for st in tensor.strides)

    src_u32, close_src = _as_u32_word_view(tensor._data)
    dst_u32, close_dst = _as_u32_word_view(dst_buf)
    with _coalesce_commands():
        if len(meta_list) <= 32:
            pc_bytes = _pack_push_meta(meta_list, 8)
            try:
                _launch_push(_get_strided_kernel(), (src_u32, dst_u32), groups, push_constants=pc_bytes)
            finally:
                if close_src:
                    src_u32._close(flush=False)
                if close_dst:
                    dst_u32._close(flush=False)
        else:
            meta_buf = _ring_meta_buf(meta_list)
            try:
                _launch_push(_get_strided_kernel_large(), (src_u32, meta_buf, dst_u32), groups)
            finally:
                meta_buf._close(flush=False)
                if close_src:
                    src_u32._close(flush=False)
                if close_dst:
                    dst_u32._close(flush=False)
    return dst_buf


def _decode_into_f32_buffer(contig_buf: compute.Buffer, out_f32: compute.Buffer, numel: int, src_dt: DType) -> None:
    if numel == 0:
        out_f32.set_data(np.zeros((1,), dtype=np.float32))
        return
    groups = _workgroups_1d(numel, 256)
    pc_bytes = _pack_push_meta((numel, _DT_CODE[src_dt.name], groups[0], 0), 1)
    src_u32, close_src = _as_u32_word_view(contig_buf)
    dst_f32, close_dst = _as_f32_word_view(out_f32, max(1, numel))
    with _coalesce_commands():
        try:
            _launch_push(_get_decode_to_f32_kernel(), (src_u32, dst_f32), groups, push_constants=pc_bytes)
        finally:
            if close_src:
                src_u32._close(flush=False)
            if close_dst:
                dst_f32._close(flush=False)


def gpu_decode_to_f32_buffer(contig_buf: compute.Buffer, numel: int, src_dt: DType) -> compute.Buffer:
    """Decode a contiguous GPU storage buffer of *src_dt* into a flat ``float32`` GPU buffer."""
    out_f32 = compute.Buffer._empty(shape=max(1, numel), dtype=np.float32, device="gpu")
    _decode_into_f32_buffer(contig_buf, out_f32, numel, src_dt)
    return out_f32


def gpu_encode_from_f32_buffer(
    f32_buf: compute.Buffer,
    numel: int,
    target_dt: DType,
    *,
    round_integers: bool = False,
) -> compute.Buffer:
    """Encode a flat ``float32`` GPU buffer into *target_dt* carrier GPU storage."""
    dst_buf, dst_words = _alloc_target_gpu_buffer(numel, target_dt)
    if numel == 0:
        dst_buf.set_data(np.zeros(dst_buf.shape, dtype=dst_buf.dtype))
        return dst_buf
    groups = _workgroups_1d(dst_words, 256)
    pc_bytes = _pack_push_meta(
        (numel, _DT_CODE[target_dt.name], 1 if round_integers else 0, groups[0]),
        1,
    )
    src_f32, close_src = _as_f32_word_view(f32_buf, max(1, numel))
    dst_u32, close_dst = _as_u32_word_view(dst_buf)
    with _coalesce_commands():
        try:
            _launch_push(_get_encode_from_f32_kernel(), (src_f32, dst_u32), groups, push_constants=pc_bytes)
        finally:
            if close_src:
                src_f32._close(flush=False)
            if close_dst:
                dst_u32._close(flush=False)
    return dst_buf


def gpu_cast_dtype(tensor: Any, target_dt: DType) -> compute.Buffer:
    """Cast a GPU tensor to the target dtype."""
    contig = tensor._contiguous_for_op()
    src_dt: DType = contig._dtype_desc
    numel = int(contig.numel())
    if src_dt == target_dt:
        return compute._copy_buffers((contig._data,), "gpu")[0]

    with _coalesce_commands():
        if target_dt.name == "complex64":
            f32_slab = alloc_gpu_f32_slab(max(1, numel))
            try:
                _decode_into_f32_buffer(contig._data, f32_slab, numel, src_dt)
                return gpu_complex_from_real_or_imag(f32_slab, numel, imag=False)
            finally:
                recycle_gpu_slab(f32_slab)

        if src_dt.name == "complex64":
            real_slab = alloc_gpu_f32_slab(max(1, numel))
            try:
                _complex_extract_into(contig._data, real_slab, numel, imag=False)
                return gpu_encode_from_f32_buffer(real_slab, numel, target_dt)
            finally:
                recycle_gpu_slab(real_slab)

        # Exact 32/64-bit integer casts without float24 mantissa truncation
        int_32_64 = {"int64", "uint64", "int32", "uint32"}
        if src_dt.name in int_32_64 and target_dt.name in int_32_64 and numel > 0:
            dst_buf, dst_words = _alloc_target_gpu_buffer(numel, target_dt)
            groups = _workgroups_1d(dst_words, 256)
            pc_bytes = _pack_push_meta((numel, _DT_CODE[src_dt.name], _DT_CODE[target_dt.name], groups[0]), 1)
            src_u32, close_src = _as_u32_word_view(contig._data)
            dst_u32, close_dst = _as_u32_word_view(dst_buf)
            try:
                _launch_push(_get_int_exact_cast_kernel(), (src_u32, dst_u32), groups, push_constants=pc_bytes)
            finally:
                if close_src:
                    src_u32._close(flush=False)
                if close_dst:
                    dst_u32._close(flush=False)
            return dst_buf

        f32_slab = alloc_gpu_f32_slab(max(1, numel))
        try:
            _decode_into_f32_buffer(contig._data, f32_slab, numel, src_dt)
            return gpu_encode_from_f32_buffer(f32_slab, numel, target_dt)
        finally:
            recycle_gpu_slab(f32_slab)


def gpu_quantize(
    tensor: Any,
    target_dtype: DType | str,
    *,
    scheme: str = "per_tensor",
    axis: int = 0,
    group_size: int = 32,
) -> tuple[compute.Buffer, tuple[int, ...], QuantizationSpec]:
    """Quantize a GPU tensor to FP8, INT8, UINT8, INT4, UINT4, or NF4."""
    from ._tensor import Tensor

    dt = resolve_dtype(target_dtype)
    if scheme == "groupwise":
        scheme = "block"
    max_q = {
        "float8_e4m3fn": 448.0,
        "float8_e5m2": 57344.0,
        "int8": 127.0,
        "uint8": 255.0,
        "int4": 7.0,
        "uint4": 15.0,
        "nf4": 1.0,
    }.get(dt.name)
    if max_q is None:
        raise ValueError(f"gpu_quantize requires a quantized target dtype, got {dt.name}")

    shape = tensor.shape
    numel = int(tensor.numel())
    if numel == 0:
        dst_buf, _ = _alloc_target_gpu_buffer(0, dt)
        dst_buf.set_data(np.zeros(dst_buf.shape, dtype=dst_buf.dtype))
        spec = QuantizationSpec(
            scale=Tensor(np.array(1.0, dtype=np.float32), device="gpu"),
            scheme=scheme,  # type: ignore[arg-type]
            axis=axis if scheme == "per_channel" else None,
            group_size=group_size if scheme == "block" else None,
        )
        return dst_buf, shape, spec

    with _coalesce_commands():
        f32_t = tensor.detach().contiguous()
        if f32_t._dtype_desc.name != "float32":
            f32_t = f32_t.to(dtype="float32")

        is_asym = 1 if (scheme == "per_tensor" and dt.name in {"uint8", "uint4"}) else 0
        inner_stride = 1
        axis_dim = 1
        zp_spec_tensor: Tensor | None = None
        raw_zp_buf: compute.Buffer | None = None
        max_q_bits = _float_bits_i32(max_q)

        if scheme == "per_tensor":
            scheme_code = 0
            if is_asym:
                vmin_t = f32_t.amin()
                vmax_t = f32_t.amax()
                raw_scales_buf = vmin_t._data
                raw_zp_buf = vmax_t._data
                out_sc_buf = compute.Buffer._empty(shape=1, dtype=np.float32, device="gpu")
                out_zp_buf = compute.Buffer._empty(shape=1, dtype=np.float32, device="gpu")
                pmeta_bytes = _pack_push_meta((max_q_bits, 0, 0, 0), 1)
                _launch_push(
                    _get_asym_params_kernel(),
                    (raw_scales_buf, raw_zp_buf, out_sc_buf, out_zp_buf),
                    (1, 1, 1),
                    push_constants=pmeta_bytes,
                )
                scale_spec_tensor = Tensor._from_buffer(out_sc_buf, (), dtype_desc=resolve_dtype("float32"))
                zp_spec_tensor = Tensor._from_buffer(out_zp_buf, (), dtype_desc=resolve_dtype("float32"))
                out_sc_buf._close(flush=False)
                out_zp_buf._close(flush=False)
            else:
                amax_t = f32_t.abs().amax()
                raw_scales_buf = amax_t._data
                out_sc_buf = compute.Buffer._empty(shape=1, dtype=np.float32, device="gpu")
                smeta_bytes = _pack_push_meta((1, max_q_bits, 1, 0), 1)
                _launch_push(
                    _get_scale_div_kernel(),
                    (raw_scales_buf, out_sc_buf),
                    (1, 1, 1),
                    push_constants=smeta_bytes,
                )
                scale_spec_tensor = Tensor._from_buffer(out_sc_buf, (), dtype_desc=resolve_dtype("float32"))
                out_sc_buf._close(flush=False)
        elif scheme == "per_channel":
            scheme_code = 1
            ax = axis if axis >= 0 else f32_t.ndim + axis
            if ax < 0 or ax >= f32_t.ndim:
                raise IndexError(f"quantize axis {axis} out of bounds for ndim {f32_t.ndim}")
            axis_dim = int(shape[ax])
            inner_stride = math.prod(shape[ax + 1 :]) if ax + 1 < len(shape) else 1
            outer_dim = math.prod(shape[:ax]) if ax > 0 else 1
            abs_3d = f32_t.abs().view(outer_dim, axis_dim, inner_stride)
            chan_amax = abs_3d.amax(dim=2).amax(dim=0)
            raw_scales_buf = chan_amax._data
            out_sc_buf = compute.Buffer._empty(shape=max(1, axis_dim), dtype=np.float32, device="gpu")
            sgroups = _workgroups_1d(max(1, axis_dim), 256)
            smeta_bytes = _pack_push_meta((axis_dim, max_q_bits, sgroups[0], 0), 1)
            _launch_push(
                _get_scale_div_kernel(),
                (raw_scales_buf, out_sc_buf),
                sgroups,
                push_constants=smeta_bytes,
            )
            scale_spec_tensor = Tensor._from_buffer(out_sc_buf, (axis_dim,), dtype_desc=resolve_dtype("float32"))
            out_sc_buf._close(flush=False)
        elif scheme == "block":
            scheme_code = 2
            flat_t = f32_t.abs().view(numel)
            pad = (-numel) % group_size
            if pad:
                from .functional import cat

                pad_zeros = Tensor.zeros((pad,), dtype="float32", device="gpu")
                padded = cat((flat_t, pad_zeros), dim=0)
            else:
                padded = flat_t
            n_blocks = (numel + group_size - 1) // group_size
            block_amax = padded.view(n_blocks, group_size).amax(dim=1)
            raw_scales_buf = block_amax._data
            out_sc_buf = compute.Buffer._empty(shape=max(1, n_blocks), dtype=np.float32, device="gpu")
            sgroups = _workgroups_1d(max(1, n_blocks), 256)
            smeta_bytes = _pack_push_meta((n_blocks, max_q_bits, sgroups[0], 0), 1)
            _launch_push(
                _get_scale_div_kernel(),
                (raw_scales_buf, out_sc_buf),
                sgroups,
                push_constants=smeta_bytes,
            )
            scale_spec_tensor = Tensor._from_buffer(out_sc_buf, (n_blocks,), dtype_desc=resolve_dtype("float32"))
            out_sc_buf._close(flush=False)
        else:
            raise ValueError(f"Unknown quantization scheme {scheme!r}")

        scaled_f32 = alloc_gpu_f32_slab(numel)
        src_f32, close_src = _as_f32_word_view(f32_t._data, numel)
        sc_f32, close_sc = _as_f32_word_view(raw_scales_buf, max(1, raw_scales_buf.element_count))
        if raw_zp_buf is not None:
            zp_f32, close_zp = _as_f32_word_view(raw_zp_buf, 1)
        else:
            zp_f32, close_zp = sc_f32, False
        scaled_view, close_scaled = _as_f32_word_view(scaled_f32, numel)
        qgroups = _workgroups_1d(numel, 256)
        flags = is_asym | (2 if raw_zp_buf is not None else 0)
        qmeta_bytes = _pack_push_meta(
            (numel, 0, scheme_code, inner_stride, axis_dim, group_size, max_q_bits, flags, qgroups[0]),
            3,
        )
        try:
            _launch_push(
                _get_quant_scale_apply_kernel(),
                (src_f32, sc_f32, zp_f32, scaled_view),
                qgroups,
                push_constants=qmeta_bytes,
            )
            packed_buf = gpu_encode_from_f32_buffer(scaled_view, numel, dt, round_integers=True)
        finally:
            if close_scaled:
                scaled_view._close(flush=False)
            recycle_gpu_slab(scaled_f32)
            if close_src:
                src_f32._close(flush=False)
            if close_sc:
                sc_f32._close(flush=False)
            if close_zp:
                zp_f32._close(flush=False)

    spec = QuantizationSpec(
        scale=scale_spec_tensor,
        zero_point=zp_spec_tensor,
        scheme=scheme,  # type: ignore[arg-type]
        axis=axis if scheme == "per_channel" else None,
        group_size=group_size if scheme == "block" else None,
    )
    return packed_buf, shape, spec


def gpu_dequantize(tensor: Any, out_dt: DType) -> Any:
    """Dequantize a GPU tensor to the output dtype using its stored quantization parameters."""
    from ._tensor import Tensor

    contig = tensor._contiguous_for_op()
    numel = int(contig.numel())
    shape = contig.shape
    if numel == 0:
        return Tensor.empty(shape, dtype=out_dt, device="gpu")

    with _coalesce_commands():
        decoded_f32 = alloc_gpu_f32_slab(numel)
        spec: QuantizationSpec | None = contig._quant_spec
        if spec is None:
            try:
                _decode_into_f32_buffer(contig._data, decoded_f32, numel, contig._dtype_desc)
                out_buf = gpu_encode_from_f32_buffer(decoded_f32, numel, out_dt)
            finally:
                recycle_gpu_slab(decoded_f32)
            try:
                return Tensor._from_buffer(out_buf, shape, dtype_desc=out_dt)
            finally:
                out_buf.close()

        if isinstance(spec.scale, Tensor):
            sc_tensor = spec.scale.detach().to(device="gpu", dtype="float32").contiguous()
        else:
            sc_arr = np.asarray(spec.scale, dtype=np.float32).reshape(-1)
            sc_tensor = Tensor(sc_arr, dtype="float32", device="gpu")

        zp_tensor: Tensor | None = None
        if spec.zero_point is not None:
            if isinstance(spec.zero_point, Tensor):
                zp_tensor = spec.zero_point.detach().to(device="gpu", dtype="float32").contiguous()
            else:
                zp_arr = np.asarray(spec.zero_point, dtype=np.float32).reshape(-1)
                zp_tensor = Tensor(zp_arr, dtype="float32", device="gpu")

        scheme = spec.scheme
        scheme_code = 0 if scheme == "per_tensor" else (1 if scheme == "per_channel" else 2)
        inner_stride = 1
        axis_dim = 1
        if scheme == "per_channel":
            ax = int(spec.axis or 0)
            if ax < 0:
                ax += len(shape)
            axis_dim = int(shape[ax])
            inner_stride = math.prod(shape[ax + 1 :]) if ax + 1 < len(shape) else 1
        group_size = int(spec.group_size or 32)

        restored_f32 = alloc_gpu_f32_slab(numel)
        dec_view, close_dec = _as_f32_word_view(decoded_f32, numel)
        res_view, close_res = _as_f32_word_view(restored_f32, numel)
        sc_f32, close_sc = _as_f32_word_view(sc_tensor._data, max(1, sc_tensor.numel()))
        if zp_tensor is not None:
            zp_f32, close_zp = _as_f32_word_view(zp_tensor._data, max(1, zp_tensor.numel()))
            flags = 2
        else:
            zp_f32, close_zp = sc_f32, False
            flags = 0
        qgroups = _workgroups_1d(numel, 256)
        qmeta_bytes = _pack_push_meta(
            (numel, 1, scheme_code, inner_stride, axis_dim, group_size, 0, flags, qgroups[0]),
            3,
        )
        try:
            _decode_into_f32_buffer(contig._data, dec_view, numel, contig._dtype_desc)
            _launch_push(
                _get_quant_scale_apply_kernel(),
                (dec_view, sc_f32, zp_f32, res_view),
                qgroups,
                push_constants=qmeta_bytes,
            )
            out_buf = gpu_encode_from_f32_buffer(res_view, numel, out_dt)
        finally:
            if close_dec:
                dec_view._close(flush=False)
            if close_res:
                res_view._close(flush=False)
            recycle_gpu_slab(decoded_f32)
            recycle_gpu_slab(restored_f32)
            if close_sc:
                sc_f32._close(flush=False)
            if close_zp:
                zp_f32._close(flush=False)

    try:
        return Tensor._from_buffer(out_buf, shape, dtype_desc=out_dt)
    finally:
        out_buf.close()


def gpu_complex_conj(contig_buf: compute.Buffer, numel: int) -> compute.Buffer:
    dst_buf = compute.Buffer._empty(shape=max(2, numel * 2), dtype=np.uint32, device="gpu")
    if numel == 0:
        dst_buf.set_data(np.zeros((2,), dtype=np.uint32))
        return dst_buf
    groups = _workgroups_1d(numel * 2, 256)
    pc_bytes = _pack_push_meta((numel, 0, groups[0], 0), 1)
    src_f32, cs = _as_f32_word_view(contig_buf, numel * 2)
    dst_f32, cd = _as_f32_word_view(dst_buf, numel * 2)
    with _coalesce_commands():
        try:
            _launch_push(_get_complex_kernel(), (src_f32, dst_f32), groups, push_constants=pc_bytes)
        finally:
            if cs:
                src_f32._close(flush=False)
            if cd:
                dst_f32._close(flush=False)
    return dst_buf


def _complex_extract_into(contig_buf: compute.Buffer, dst_buf: compute.Buffer, numel: int, *, imag: bool) -> None:
    if numel == 0:
        dst_buf.set_data(np.zeros((1,), dtype=np.float32))
        return
    op = 2 if imag else 1
    groups = _workgroups_1d(numel, 256)
    pc_bytes = _pack_push_meta((numel, op, groups[0], 0), 1)
    src_f32, cs = _as_f32_word_view(contig_buf, numel * 2)
    dst_f32, cd = _as_f32_word_view(dst_buf, max(1, numel))
    with _coalesce_commands():
        try:
            _launch_push(_get_complex_kernel(), (src_f32, dst_f32), groups, push_constants=pc_bytes)
        finally:
            if cs:
                src_f32._close(flush=False)
            if cd:
                dst_f32._close(flush=False)


def gpu_complex_extract(contig_buf: compute.Buffer, numel: int, *, imag: bool) -> compute.Buffer:
    dst_buf = compute.Buffer._empty(shape=max(1, numel), dtype=np.float32, device="gpu")
    _complex_extract_into(contig_buf, dst_buf, numel, imag=imag)
    return dst_buf


def gpu_complex_from_real_or_imag(f32_buf: compute.Buffer, numel: int, *, imag: bool) -> compute.Buffer:
    dst_buf = compute.Buffer._empty(shape=max(2, numel * 2), dtype=np.uint32, device="gpu")
    if numel == 0:
        dst_buf.set_data(np.zeros((2,), dtype=np.uint32))
        return dst_buf
    op = 4 if imag else 3
    groups = _workgroups_1d(numel * 2, 256)
    pc_bytes = _pack_push_meta((numel, op, groups[0], 0), 1)
    src_f32, cs = _as_f32_word_view(f32_buf, max(1, numel))
    dst_f32, cd = _as_f32_word_view(dst_buf, numel * 2)
    with _coalesce_commands():
        try:
            _launch_push(_get_complex_kernel(), (src_f32, dst_f32), groups, push_constants=pc_bytes)
        finally:
            if cs:
                src_f32._close(flush=False)
            if cd:
                dst_f32._close(flush=False)
    return dst_buf
