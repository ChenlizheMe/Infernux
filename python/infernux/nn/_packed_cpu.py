"""Typed CPU WorkItem sources for packed-to-float32 conversions."""

import math

import infernux as inx

# Set by the WorkItem specialization for the packed input format.
_SRC_CODE = 5


def packed_unpack_8bit_to_f32(src, dst):
    i = inx.compute.index(dst)
    b = (src[i // 4] >> ((i % 4) * 8)) & 255
    if _SRC_CODE == 5:
        dst[i] = (float(b) - 256.0) if b >= 128 else float(b)
    else:
        dst[i] = float(b)


def packed_unpack_4bit_to_f32(src, dst):
    i = inx.compute.index(dst)
    nib = (src[i // 8] >> ((i % 8) * 4)) & 15
    if _SRC_CODE == 7:
        dst[i] = (float(nib) - 16.0) if nib >= 8 else float(nib)
    elif _SRC_CODE == 8:
        dst[i] = float(nib)
    else:
        dst[i] = (
            -1.0 if nib == 0 else
            -0.6961928009986877 if nib == 1 else
            -0.5250730514526367 if nib == 2 else
            -0.39491748809814453 if nib == 3 else
            -0.28444138169288635 if nib == 4 else
            -0.18477343022823334 if nib == 5 else
            -0.09105003625154495 if nib == 6 else
            0.0 if nib == 7 else
            0.07958029955625534 if nib == 8 else
            0.16093020141124725 if nib == 9 else
            0.24611230194568634 if nib == 10 else
            0.33791524171829224 if nib == 11 else
            0.44070982933044434 if nib == 12 else
            0.5626170039176941 if nib == 13 else
            0.7229568362236023 if nib == 14 else
            1.0
        )


def packed_unpack_16bit_to_f32(src, dst):
    i = inx.compute.index(dst)
    h = (src[i // 2] >> ((i % 2) * 16)) & 65535
    sign = -1.0 if (h & 32768) != 0 else 1.0
    if _SRC_CODE == 1:
        exp = (h >> 10) & 31
        mant = h & 1023
        dst[i] = sign * (
            (float(mant) * 0.000000059604644775390625)
            if exp == 0
            else ((1.0 + float(mant) * 0.0009765625) * math.exp((float(exp) - 15.0) * 0.6931471805599453))
        )
    else:
        exp = (h >> 7) & 255
        mant = h & 127
        dst[i] = (
            0.0
            if (exp == 0 and mant == 0)
            else sign * (
                (float(mant) * 9.183549615799121e-41)
                if exp == 0
                else ((1.0 + float(mant) * 0.0078125) * math.exp((float(exp) - 127.0) * 0.6931471805599453))
            )
        )


_CPU_PACKED_UNPACK_FNS = {
    "int8": packed_unpack_8bit_to_f32,
    "uint8": packed_unpack_8bit_to_f32,
    "int4": packed_unpack_4bit_to_f32,
    "uint4": packed_unpack_4bit_to_f32,
    "nf4": packed_unpack_4bit_to_f32,
    "float16": packed_unpack_16bit_to_f32,
    "bfloat16": packed_unpack_16bit_to_f32,
}
