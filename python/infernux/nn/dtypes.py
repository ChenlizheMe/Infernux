"""Tensor dtype descriptors and codecs for packed and quantized values."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np


# QLoRA 16-entry NormalFloat4 (NF4) canonical quantization levels in [-1.0, 1.0].
NF4_CODEBOOK: np.ndarray = np.array(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ],
    dtype=np.float32,
)
_NF4_THRESHOLDS: np.ndarray = 0.5 * (NF4_CODEBOOK[:-1] + NF4_CODEBOOK[1:])


@dataclass(frozen=True, slots=True)
class DType:
    """Describe the storage and value types of numerical and quantized dtypes."""

    name: str
    bit_width: int
    carrier_np_dtype: np.dtype
    is_floating_point: bool
    is_complex: bool = False
    is_signed: bool = True
    is_subbyte: bool = False
    elements_per_carrier: int = 1

    @property
    def bits(self) -> int:
        return self.bit_width

    @property
    def itemsize(self) -> int:
        """Byte size per carrier element (for sub-byte types, 1 packed byte = 2 elems)."""
        return int(self.carrier_np_dtype.itemsize)

    def storage_bytes(self, numel: int) -> int:
        if numel <= 0:
            return 0
        if self.is_subbyte:
            return (numel * self.bit_width + 7) // 8
        return numel * int(self.carrier_np_dtype.itemsize)

    @property
    def can_require_grad(self) -> bool:
        return self.is_floating_point or self.is_complex

    @property
    def numpy_dtype(self) -> np.dtype:
        """Return exact NumPy dtype when natively representable, else carrier dtype."""
        return self.carrier_np_dtype

    def __eq__(self, other: object) -> bool:
        if isinstance(other, DType):
            return self.name == other.name
        if isinstance(other, np.dtype) and self.name in {
            "float64", "float32", "float16",
            "int64", "uint64", "int32", "uint32", "int16", "uint16", "int8", "uint8",
            "bool", "complex64",
        }:
            return self.carrier_np_dtype == other
        return False

    def __hash__(self) -> int:
        if self.name in {
            "float64", "float32", "float16",
            "int64", "uint64", "int32", "uint32", "int16", "uint16", "int8", "uint8",
            "bool", "complex64",
        }:
            return hash(self.carrier_np_dtype)
        return hash(("inx.DType", self.name))

    def __repr__(self) -> str:
        return f"inx.{self.name}"

    def __str__(self) -> str:
        return self.name


# Canonical DType singletons

float64 = DType("float64", 64, np.dtype(np.float64), is_floating_point=True)
float32 = DType("float32", 32, np.dtype(np.float32), is_floating_point=True)
tf32 = DType("tf32", 32, np.dtype(np.float32), is_floating_point=True)
float16 = DType("float16", 16, np.dtype(np.float16), is_floating_point=True)
bfloat16 = DType("bfloat16", 16, np.dtype(np.uint16), is_floating_point=True)
float8_e4m3fn = DType("float8_e4m3fn", 8, np.dtype(np.uint8), is_floating_point=True)
float8_e5m2 = DType("float8_e5m2", 8, np.dtype(np.uint8), is_floating_point=True)

int64 = DType("int64", 64, np.dtype(np.int64), is_floating_point=False, is_signed=True)
uint64 = DType("uint64", 64, np.dtype(np.uint64), is_floating_point=False, is_signed=False)
int32 = DType("int32", 32, np.dtype(np.int32), is_floating_point=False, is_signed=True)
uint32 = DType("uint32", 32, np.dtype(np.uint32), is_floating_point=False, is_signed=False)
int16 = DType("int16", 16, np.dtype(np.int16), is_floating_point=False, is_signed=True)
uint16 = DType("uint16", 16, np.dtype(np.uint16), is_floating_point=False, is_signed=False)
int8 = DType("int8", 8, np.dtype(np.int8), is_floating_point=False, is_signed=True)
uint8 = DType("uint8", 8, np.dtype(np.uint8), is_floating_point=False, is_signed=False)

int4 = DType(
    "int4", 4, np.dtype(np.uint8),
    is_floating_point=False, is_signed=True, is_subbyte=True, elements_per_carrier=2,
)
uint4 = DType(
    "uint4", 4, np.dtype(np.uint8),
    is_floating_point=False, is_signed=False, is_subbyte=True, elements_per_carrier=2,
)
nf4 = DType(
    "nf4", 4, np.dtype(np.uint8),
    is_floating_point=False, is_signed=True, is_subbyte=True, elements_per_carrier=2,
)

bool_ = DType("bool", 8, np.dtype(np.bool_), is_floating_point=False, is_signed=False)
complex64 = DType("complex64", 64, np.dtype(np.complex64), is_floating_point=False, is_complex=True)

ALL_DTYPES: dict[str, DType] = {
    d.name: d
    for d in (
        float64, float32, tf32, float16, bfloat16, float8_e4m3fn, float8_e5m2,
        int64, uint64, int32, uint32, int16, uint16, int8, uint8,
        int4, uint4, nf4, bool_, complex64,
    )
}

_ALIASES: dict[Any, DType] = {
    "fp64": float64,
    "f64": float64,
    "double": float64,
    "fp32": float32,
    "f32": float32,
    "float": float32,
    float: float32,
    "fp16": float16,
    "f16": float16,
    "half": float16,
    "bf16": bfloat16,
    "fp8_e4m3fn": float8_e4m3fn,
    "fp8_e4m3": float8_e4m3fn,
    "e4m3fn": float8_e4m3fn,
    "e4m3": float8_e4m3fn,
    "fp8_e5m2": float8_e5m2,
    "e5m2": float8_e5m2,
    "i64": int64,
    "long": int64,
    "u64": uint64,
    "i32": int32,
    "int": int32,
    int: int32,
    "u32": uint32,
    "i16": int16,
    "short": int16,
    "u16": uint16,
    "i8": int8,
    "u8": uint8,
    "byte": uint8,
    "bool": bool_,
    "bool_": bool_,
    bool: bool_,
    "c64": complex64,
    complex: complex64,
}

_NATIVE_NP_DTYPES: dict[np.dtype, DType] = {
    np.dtype(np.float64): float64,
    np.dtype(np.float32): float32,
    np.dtype(np.float16): float16,
    np.dtype(np.int64): int64,
    np.dtype(np.uint64): uint64,
    np.dtype(np.int32): int32,
    np.dtype(np.uint32): uint32,
    np.dtype(np.int16): int16,
    np.dtype(np.uint16): uint16,
    np.dtype(np.int8): int8,
    np.dtype(np.uint8): uint8,
    np.dtype(np.bool_): bool_,
    np.dtype(np.complex64): complex64,
}

CUSTOM_ENCODED_DTYPES = frozenset({
    "bfloat16", "float8_e4m3fn", "float8_e5m2", "int4", "uint4", "nf4",
})


def resolve_dtype(spec: Any) -> DType:
    """Resolve a ``DType``, ``np.dtype``, string alias, or Python scalar type."""
    if isinstance(spec, DType):
        return spec
    if spec is None:
        return float32
    if isinstance(spec, str):
        key = spec.strip().lower()
        if key in ALL_DTYPES:
            return ALL_DTYPES[key]
        if key in _ALIASES:
            return _ALIASES[key]
    if spec in _ALIASES:
        return _ALIASES[spec]
    try:
        np_dt = np.dtype(spec)
    except TypeError as exc:
        raise TypeError(f"Unsupported Infernux dtype: {spec!r}") from exc
    found = _NATIVE_NP_DTYPES.get(np_dt)
    if found is None:
        raise TypeError(f"Unsupported Infernux dtype: {spec!r}")
    return found


# Bit-level vectorized codecs for BF16 / FP8 / INT4 / UINT4 / NF4

def float32_to_bfloat16_bits(arr: np.ndarray) -> np.ndarray:
    """Convert float32 ndarray to IEEE round-to-nearest-even bfloat16 uint16 bits."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    isnan = np.isnan(f32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = u32 + rounding_bias
    bf16 = (rounded >> np.uint32(16)).astype(np.uint16)
    bf16 = np.where(isnan, np.uint16(0x7FC0), bf16)
    return bf16


def bfloat16_bits_to_float32(bits: np.ndarray) -> np.ndarray:
    """Unpack bfloat16 uint16 bits to float32 ndarray."""
    u32 = np.asarray(bits, dtype=np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def float32_to_fp8_e4m3fn_bits(arr: np.ndarray) -> np.ndarray:
    """Encode float32 values into OCP float8_e4m3fn (finite max ±448.0, NaN=0x7F/0xFF)."""
    f32 = np.asarray(arr, dtype=np.float32)
    orig_shape = f32.shape
    flat = f32.reshape(-1)
    bits32 = flat.view(np.uint32)
    sign = ((bits32 >> np.uint32(31)) & np.uint32(1)).astype(np.uint8) << np.uint8(7)
    abs_val = np.abs(flat)

    out = np.zeros(flat.shape, dtype=np.uint8)
    nan_mask = np.isnan(flat)
    sat_mask = (~nan_mask) & (abs_val >= 448.0)
    zero_mask = (~nan_mask) & (abs_val < (2.0 ** -9))
    norm_mask = (~nan_mask) & (~sat_mask) & (~zero_mask)

    out[nan_mask] = sign[nan_mask] | np.uint8(0x7F)
    out[sat_mask] = sign[sat_mask] | np.uint8(0x7E)  # S.1111.110 = ±448.0
    out[zero_mask] = sign[zero_mask]

    if np.any(norm_mask):
        vals = abs_val[norm_mask]
        sub_mask = vals < (2.0 ** -6)
        res = np.zeros(vals.shape, dtype=np.uint8)
        if np.any(sub_mask):
            mant = np.clip(np.rint(vals[sub_mask] * (2.0 ** 9)).astype(np.int32), 0, 7)
            res[sub_mask] = mant.astype(np.uint8)
        if np.any(~sub_mask):
            nv = vals[~sub_mask]
            exp_unbiased = np.floor(np.log2(nv)).astype(np.int32)
            exp_unbiased = np.clip(exp_unbiased, -6, 8)
            scaled = nv / np.ldexp(np.ones_like(nv), exp_unbiased) - 1.0
            mant = np.rint(scaled * 8.0).astype(np.int32)
            carry = mant >= 8
            mant = np.where(carry, 0, mant)
            exp_biased = exp_unbiased + 7 + carry.astype(np.int32)
            overflow = (exp_biased > 15) | ((exp_biased == 15) & (mant == 7))
            encoded = ((exp_biased.astype(np.uint8) << np.uint8(3)) | mant.astype(np.uint8))
            res[~sub_mask] = np.where(overflow, np.uint8(0x7E), encoded)
        out[norm_mask] = sign[norm_mask] | res

    return out.reshape(orig_shape)


def fp8_e4m3fn_bits_to_float32(bits: np.ndarray) -> np.ndarray:
    """Decode OCP float8_e4m3fn uint8 bits into float32."""
    u8 = np.asarray(bits, dtype=np.uint8)
    sign = np.where((u8 & np.uint8(0x80)) != 0, np.float32(-1.0), np.float32(1.0))
    exp = ((u8 >> np.uint8(3)) & np.uint8(0x0F)).astype(np.int32)
    mant = (u8 & np.uint8(0x07)).astype(np.float32)

    is_nan = (exp == 15) & (mant == 7)
    is_sub = exp == 0
    norm_val = np.ldexp(1.0 + mant / 8.0, exp - 7).astype(np.float32)
    sub_val = (mant * np.float32(2.0 ** -9)).astype(np.float32)
    mag = np.where(is_sub, sub_val, norm_val)
    res = (sign * mag).astype(np.float32)
    return np.where(is_nan, np.float32(np.nan), res)


def float32_to_fp8_e5m2_bits(arr: np.ndarray) -> np.ndarray:
    """Encode float32 into IEEE-like float8_e5m2 (1 sign, 5 exp bias 15, 2 mantissa)."""
    f16 = np.asarray(arr, dtype=np.float32).astype(np.float16)
    u16 = f16.view(np.uint16)
    isnan = np.isnan(f16)
    isinf = np.isinf(f16)
    sign = ((u16 >> np.uint16(15)) & np.uint16(1)).astype(np.uint8) << np.uint8(7)
    lsb = (u16 >> np.uint16(8)) & np.uint16(1)
    rounded = u16.astype(np.uint32) + np.uint32(0x7F) + lsb.astype(np.uint32)
    fp8 = (rounded >> np.uint32(8)).astype(np.uint8)
    fp8 = np.where(isinf, sign | np.uint8(0x7C), fp8)
    fp8 = np.where(isnan, sign | np.uint8(0x7F), fp8)
    return fp8


def fp8_e5m2_bits_to_float32(bits: np.ndarray) -> np.ndarray:
    """Decode float8_e5m2 uint8 bits into float32 via exact IEEE float16 upper-byte alignment."""
    u16 = np.asarray(bits, dtype=np.uint16) << np.uint16(8)
    return u16.view(np.float16).astype(np.float32)


def pack_subbyte_4bit(values: np.ndarray, kind: Literal["int4", "uint4", "nf4"]) -> np.ndarray:
    """Pack flat or N-D array into uint8 bytes (2 nibbles per byte: lo=even, hi=odd)."""
    flat = np.asarray(values).reshape(-1)
    if kind == "int4":
        q = np.clip(np.rint(flat).astype(np.int16), -8, 7)
        nibbles = (q & 0x0F).astype(np.uint8)
    elif kind == "uint4":
        q = np.clip(np.rint(flat).astype(np.int16), 0, 15)
        nibbles = q.astype(np.uint8)
    elif kind == "nf4":
        nibbles = np.searchsorted(_NF4_THRESHOLDS, np.asarray(flat, dtype=np.float32)).astype(np.uint8)
    else:
        raise ValueError(f"Unsupported 4-bit format {kind!r}")

    if nibbles.size % 2 != 0:
        nibbles = np.concatenate([nibbles, np.zeros(1, dtype=np.uint8)])
    if nibbles.size == 0:
        return np.empty((0,), dtype=np.uint8)
    lo = nibbles[0::2]
    hi = nibbles[1::2]
    return (lo | (hi << np.uint8(4))).astype(np.uint8)


def unpack_subbyte_4bit(
    packed: np.ndarray,
    numel: int,
    kind: Literal["int4", "uint4", "nf4"],
    shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Unpack uint8 nibble-packed array back to int8 (int4), uint8 (uint4), or float32 (nf4)."""
    if numel == 0:
        out_dt = np.float32 if kind == "nf4" else (np.int8 if kind == "int4" else np.uint8)
        out = np.empty((0,), dtype=out_dt)
        return out.reshape(shape) if shape is not None else out

    raw = np.asarray(packed, dtype=np.uint8).reshape(-1)
    lo = raw & np.uint8(0x0F)
    hi = (raw >> np.uint8(4)) & np.uint8(0x0F)
    nibbles = np.empty(raw.size * 2, dtype=np.uint8)
    nibbles[0::2] = lo
    nibbles[1::2] = hi
    nibbles = nibbles[:numel]

    if kind == "uint4":
        out = nibbles
    elif kind == "int4":
        signed = nibbles.astype(np.int8)
        out = np.where(signed >= 8, signed - np.int8(16), signed).astype(np.int8)
    elif kind == "nf4":
        out = NF4_CODEBOOK[nibbles]
    else:
        raise ValueError(f"Unsupported 4-bit format {kind!r}")
    return out.reshape(shape) if shape is not None else out


def encode_host_array_to_bytes(data: Any, dt: DType, shape: tuple[int, ...]) -> tuple[bytes, tuple[int, ...]]:
    """Encode arbitrary array-like input into raw carrier bytes for *dt*."""
    if dt.name == "bfloat16":
        arr = np.asarray(data, dtype=np.float32)
        actual_shape = arr.shape if not shape else shape
        bits = float32_to_bfloat16_bits(arr.reshape(actual_shape))
        return bits.tobytes(order="C"), actual_shape
    if dt.name == "float8_e4m3fn":
        arr = np.asarray(data, dtype=np.float32)
        actual_shape = arr.shape if not shape else shape
        bits = float32_to_fp8_e4m3fn_bits(arr.reshape(actual_shape))
        return bits.tobytes(order="C"), actual_shape
    if dt.name == "float8_e5m2":
        arr = np.asarray(data, dtype=np.float32)
        actual_shape = arr.shape if not shape else shape
        bits = float32_to_fp8_e5m2_bits(arr.reshape(actual_shape))
        return bits.tobytes(order="C"), actual_shape
    if dt.is_subbyte:
        arr = np.asarray(data, dtype=np.float32 if dt.name == "nf4" else np.int16)
        actual_shape = arr.shape if not shape else shape
        packed = pack_subbyte_4bit(arr.reshape(actual_shape), dt.name)  # type: ignore[arg-type]
        return packed.tobytes(order="C"), actual_shape

    arr = np.ascontiguousarray(np.asarray(data, dtype=dt.carrier_np_dtype))
    actual_shape = arr.shape if not shape else shape
    arr = arr.reshape(actual_shape)
    return arr.tobytes(order="C"), actual_shape


def decode_bytes_to_host_array(raw_bytes: bytes | memoryview | np.ndarray, dt: DType, shape: tuple[int, ...]) -> np.ndarray:
    """Decode raw carrier bytes back into a logical NumPy array of *shape*."""
    numel = int(np.prod(shape)) if shape else 1
    if numel == 0:
        logical_np = (
            np.float32 if dt.name in {"bfloat16", "float8_e4m3fn", "float8_e5m2", "nf4"}
            else (np.int8 if dt.name == "int4" else (np.uint8 if dt.name == "uint4" else dt.carrier_np_dtype))
        )
        return np.empty(shape, dtype=logical_np)

    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    nbytes = dt.storage_bytes(numel)
    buf = buf[:nbytes]

    if dt.name == "bfloat16":
        return bfloat16_bits_to_float32(buf.view(np.uint16)).reshape(shape)
    if dt.name == "float8_e4m3fn":
        return fp8_e4m3fn_bits_to_float32(buf).reshape(shape)
    if dt.name == "float8_e5m2":
        return fp8_e5m2_bits_to_float32(buf).reshape(shape)
    if dt.is_subbyte:
        return unpack_subbyte_4bit(buf, numel, dt.name, shape=shape)  # type: ignore[arg-type]
    return buf.view(dt.carrier_np_dtype).reshape(shape).copy()


# Quantization metadata & block-wise / per-channel / per-tensor helpers

@dataclass(frozen=True, slots=True)
class QuantizationSpec:
    """Scaling and zero-point metadata attached to quantized FP8 / INT8 / INT4 / NF4 tensors."""

    scale: Any  # float or Tensor/ndarray of scales
    zero_point: Any = None
    scheme: Literal["per_tensor", "per_channel", "block"] = "per_tensor"
    axis: int | None = None
    group_size: int | None = None
    amax: float | None = None


def quantize_array(
    data: np.ndarray,
    target_dtype: DType | str,
    *,
    scheme: Literal["per_tensor", "per_channel", "block"] = "per_tensor",
    axis: int = 0,
    group_size: int = 32,
) -> tuple[bytes, tuple[int, ...], QuantizationSpec]:
    """Quantize float32/float64 array into FP8, INT8, UINT8, INT4, UINT4, or NF4 with scale metadata."""
    dt = resolve_dtype(target_dtype)
    if scheme == "groupwise":
        scheme = "block"  # type: ignore[assignment]
    f32 = np.asarray(data, dtype=np.float32)
    shape = f32.shape
    if f32.size == 0:
        spec = QuantizationSpec(scale=np.float32(1.0), scheme=scheme, axis=axis, group_size=group_size, amax=0.0)
        return b"", shape, spec

    amax = float(np.max(np.abs(f32)))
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
        raise ValueError(f"quantize_array requires a quantized target dtype, got {dt.name}")

    zero_point = None
    if scheme == "per_tensor":
        if dt.name in {"uint8", "uint4"}:
            vmin, vmax = float(np.min(f32)), float(np.max(f32))
            scale_val = max((vmax - vmin) / max_q, 1e-12)
            zp = int(np.clip(np.rint(-vmin / scale_val), 0, int(max_q)))
            zero_point = np.int32(zp)
            scaled = f32 / scale_val + zp
        else:
            scale_val = max(amax / max_q, 1e-12)
            scaled = f32 / scale_val
        scale_meta: Any = np.float32(scale_val)
    elif scheme == "per_channel":
        ax = axis if axis >= 0 else f32.ndim + axis
        reduce_axes = tuple(i for i in range(f32.ndim) if i != ax)
        chan_amax = np.max(np.abs(f32), axis=reduce_axes, keepdims=True)
        scale_arr = np.maximum(chan_amax / max_q, np.float32(1e-12)).astype(np.float32)
        scaled = f32 / scale_arr
        scale_meta = scale_arr.squeeze(reduce_axes) if reduce_axes else scale_arr
    elif scheme == "block":
        flat = f32.reshape(-1)
        pad = (-flat.size) % group_size
        padded = np.pad(flat, (0, pad)) if pad else flat
        blocks = padded.reshape(-1, group_size)
        block_amax = np.maximum(np.max(np.abs(blocks), axis=1, keepdims=True), np.float32(1e-12))
        scale_arr = (block_amax / max_q).astype(np.float32)
        scaled_blocks = (blocks / scale_arr).reshape(-1)[: flat.size]
        scaled = scaled_blocks.reshape(shape)
        scale_meta = scale_arr.squeeze(-1)
    else:
        raise ValueError(f"Unknown quantization scheme {scheme!r}")

    if dt.name == "int8":
        scaled = np.clip(np.rint(scaled), -128, 127).astype(np.int8)
    elif dt.name == "uint8":
        scaled = np.clip(np.rint(scaled), 0, 255).astype(np.uint8)

    raw_bytes, _ = encode_host_array_to_bytes(scaled, dt, shape)
    spec = QuantizationSpec(
        scale=scale_meta,
        zero_point=zero_point,
        scheme=scheme,
        axis=axis if scheme == "per_channel" else None,
        group_size=group_size if scheme == "block" else None,
        amax=amax,
    )
    return raw_bytes, shape, spec


def dequantize_array(raw_bytes: bytes, dt: DType, shape: tuple[int, ...], spec: QuantizationSpec | None) -> np.ndarray:
    """Dequantize carrier bytes back to float32 using *spec*."""
    decoded = decode_bytes_to_host_array(raw_bytes, dt, shape).astype(np.float32)
    if spec is None or decoded.size == 0:
        return decoded
    if spec.zero_point is not None:
        decoded = decoded - np.asarray(spec.zero_point, dtype=np.float32)
    scale = np.asarray(spec.scale, dtype=np.float32)
    if spec.scheme == "per_tensor":
        return decoded * scale
    if spec.scheme == "per_channel":
        ax = int(spec.axis or 0)
        if ax < 0:
            ax += decoded.ndim
        bcast = [1] * decoded.ndim
        bcast[ax] = decoded.shape[ax]
        return decoded * scale.reshape(bcast)
    if spec.scheme == "block":
        g = int(spec.group_size or 32)
        flat = decoded.reshape(-1)
        pad = (-flat.size) % g
        padded = np.pad(flat, (0, pad)) if pad else flat
        restored = (padded.reshape(-1, g) * scale.reshape(-1, 1)).reshape(-1)[: flat.size]
        return restored.reshape(shape)
    return decoded


__all__ = [
    "DType",
    "QuantizationSpec",
    "NF4_CODEBOOK",
    "ALL_DTYPES",
    "CUSTOM_ENCODED_DTYPES",
    "resolve_dtype",
    "float64",
    "float32",
    "tf32",
    "float16",
    "bfloat16",
    "float8_e4m3fn",
    "float8_e5m2",
    "int64",
    "uint64",
    "int32",
    "uint32",
    "int16",
    "uint16",
    "int8",
    "uint8",
    "int4",
    "uint4",
    "nf4",
    "bool_",
    "complex64",
    "float32_to_bfloat16_bits",
    "bfloat16_bits_to_float32",
    "float32_to_fp8_e4m3fn_bits",
    "fp8_e4m3fn_bits_to_float32",
    "float32_to_fp8_e5m2_bits",
    "fp8_e5m2_bits_to_float32",
    "pack_subbyte_4bit",
    "unpack_subbyte_4bit",
    "encode_host_array_to_bytes",
    "decode_bytes_to_host_array",
    "quantize_array",
    "dequantize_array",
]
