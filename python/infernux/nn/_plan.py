"""Fixed-shape dataflow and invocation composition over the shared WorkItems."""
from contextlib import ExitStack
from contextvars import ContextVar
from collections import Counter
from dataclasses import asdict, dataclass, replace
from graphlib import TopologicalSorter
import json
import math
import hashlib
from types import SimpleNamespace

import numpy as np

from . import _gpu_ops as gpu
from . import _primitives as p
from ._tensor import Tensor, _empty, _check_options, _check_storage
from ._grad import is_grad_enabled
from ._packed_cpu import _CPU_PACKED_UNPACK_FNS
from .dtypes import NF4_CODEBOOK, resolve_dtype
from infernux.compute import Buffer, _storage_blocks, _automatic_cost
from infernux._work import _Operation, _ValueLayout, _WorkRange, _WorkCursor, _binding_storage_blocks
from infernux._compiler.dataflow import Access, Dataflow

_capture = ContextVar("infernux_nn_capture", default=None)
_jvp_scope = ContextVar("infernux_nn_jvp_scope", default=None)

_UNIT_DOMAIN = SimpleNamespace(element_count=1)


class _NativeDispatchParams(tuple):
    """Tuple wrapper returning a 1-element domain descriptor when indexed with ``None``."""

    __slots__ = ()

    def __getitem__(self, key):
        if key is None:
            return _UNIT_DOMAIN
        return super().__getitem__(key)


_ARRAY_DTYPE_NAMES = frozenset({"float32", "int32", "uint32", "int64"})
_CAST_DT_CODES = {
    "float32": 0,
    "float16": 1,
    "bfloat16": 2,
    "int32": 3,
    "uint32": 4,
    "int8": 5,
    "uint8": 6,
    "int4": 7,
    "uint4": 8,
    "nf4": 9,
}


def _storage_bytes(shape: tuple[int, ...], dtype) -> int:
    dt = resolve_dtype(dtype)
    return dt.storage_bytes(math.prod(shape))


def _empty_layout(shape: tuple[int, ...], device: str, dtype="float32") -> _ValueLayout:
    dt = resolve_dtype(dtype)
    numel = math.prod(shape)
    if dt.name in _ARRAY_DTYPE_NAMES:
        return _ValueLayout((max(1, numel),), device, dtype=dt.name)
    words = max(1, (max(4, dt.storage_bytes(numel)) + 3) // 4)
    return _ValueLayout((words,), device, dtype="uint32")


def _slang_buf_elem_type(dtype_name: str) -> str:
    if dtype_name == "float32":
        return "float"
    if dtype_name == "int32":
        return "int"
    return "uint"


def _build_cast_slang_source(src_elem: str, dst_elem: str) -> str:
    nf4_vals = ", ".join(f"{float(v):.9f}f" for v in NF4_CODEBOOK)
    load_word = (
        "asuint(src_buf[w])"
        if src_elem != "uint"
        else "src_buf[w]"
    )
    load_scalar = (
        "src_buf[idx]"
        if src_elem == "float"
        else ("float(src_buf[idx])" if src_elem == "int" else "float(src_buf[idx])")
    )
    store_scalar = (
        "dst_buf[idx] = v;"
        if dst_elem == "float"
        else (
            "dst_buf[idx] = int(v);"
            if dst_elem == "int"
            else "dst_buf[idx] = uint(max(0.0f, v));"
        )
    )
    store_word = "dst_buf[w_idx] = packed;" if dst_elem == "uint" else (
        "dst_buf[w_idx] = asfloat(packed);" if dst_elem == "float" else "dst_buf[w_idx] = int(packed);"
    )
    return f"""
import inx_specialization;

[[vk::binding(0, 0)]] StructuredBuffer<{src_elem}> src_buf;
[[vk::binding(1, 0)]] RWStructuredBuffer<{dst_elem}> dst_buf;

static const float NF4_LUT[16] = {{ {nf4_vals} }};

float load_src_val(uint idx)
{{
    if (SRC_CODE == 0 || SRC_CODE == 3 || SRC_CODE == 4) {{
        return {load_scalar};
    }}
    if (SRC_CODE == 1 || SRC_CODE == 2) {{
        uint w = idx >> 1u;
        uint word = {load_word};
        uint bits16 = (word >> ((idx & 1u) * 16u)) & 0xFFFFu;
        return (SRC_CODE == 1) ? unpackHalf2x16ToFloat(bits16).x : asfloat(bits16 << 16u);
    }}
    if (SRC_CODE == 5 || SRC_CODE == 6) {{
        uint w = idx >> 2u;
        uint word = {load_word};
        uint byte_v = (word >> ((idx & 3u) * 8u)) & 0xFFu;
        if (SRC_CODE == 5) {{
            int sb = (byte_v >= 128u) ? (int(byte_v) - 256) : int(byte_v);
            return float(sb);
        }}
        return float(byte_v);
    }}
    // 4-bit packed: int4 (7), uint4 (8), nf4 (9)
    uint w = idx >> 3u;
    uint word = {load_word};
    uint nib = (word >> ((idx & 7u) * 4u)) & 0xFu;
    if (SRC_CODE == 7) {{
        int sn = (nib >= 8u) ? (int(nib) - 16) : int(nib);
        return float(sn);
    }}
    if (SRC_CODE == 8) {{
        return float(nib);
    }}
    return NF4_LUT[nib];
}}

uint pack_half_pair(float v0, float v1)
{{
    if (DST_CODE == 1) {{
        return packHalf2x16(float2(v0, v1));
    }}
    uint u0 = asuint(v0);
    uint u1 = asuint(v1);
    uint lo_b = isnan(v0) ? 0x7FC0u : (((u0 + 0x7FFFu + ((u0 >> 16u) & 1u)) >> 16u) & 0xFFFFu);
    uint hi_b = isnan(v1) ? 0x7FC0u : (((u1 + 0x7FFFu + ((u1 >> 16u) & 1u)) >> 16u) & 0xFFFFu);
    return lo_b | (hi_b << 16u);
}}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{{
    uint linear_id = tid.x + tid.y * uint(GROUPS_X) * 256u;
    uint numel = uint(NUMEL);
    if (DST_CODE == 1 || DST_CODE == 2) {{
        uint num_words = (numel + 1u) >> 1u;
        if (linear_id >= num_words) return;
        uint i0 = linear_id * 2u;
        float v0 = (i0 < numel) ? load_src_val(i0) : 0.0f;
        float v1 = (i0 + 1u < numel) ? load_src_val(i0 + 1u) : 0.0f;
        uint packed = pack_half_pair(v0, v1);
        uint w_idx = linear_id;
        {store_word}
        return;
    }}
    uint idx = linear_id;
    if (idx >= numel) return;
    float v = load_src_val(idx);
    {store_scalar}
}}
"""


def _build_static_cast_op(
    src_buf,
    dst_buf,
    *,
    numel: int,
    src_dtype: str,
    dst_dtype: str,
    program_source=None,
):
    src_dt = resolve_dtype(src_dtype).name
    dst_dt = resolve_dtype(dst_dtype).name
    if src_dt not in _CAST_DT_CODES or dst_dt not in _CAST_DT_CODES:
        return None
    if dst_dt not in ("float32", "int32", "uint32", "float16", "bfloat16"):
        return None
    src_code = _CAST_DT_CODES[src_dt]
    dst_code = _CAST_DT_CODES[dst_dt]
    work_items = ((numel + 1) // 2) if dst_dt in ("float16", "bfloat16") else max(1, numel)
    groups = gpu._workgroups(max(1, (work_items + 255) // 256))
    src_elem = _slang_buf_elem_type(src_dt)
    dst_elem = _slang_buf_elem_type(dst_dt)
    kern_name = f"static_cast_{src_elem}_to_{dst_elem}"
    consts = {
        "NUMEL": int(numel),
        "SRC_CODE": int(src_code),
        "DST_CODE": int(dst_code),
        "GROUPS_X": int(groups[0]),
    }
    kern = gpu._resolve_static_kernel(
        (kern_name, *sorted(consts.items())),
        kern_name,
        _build_cast_slang_source(src_elem, dst_elem),
        constants=consts,
        complete_writes=("dst_buf",),
        program_source=program_source,
        work_read_indices=(0,),
        work_write_indices=(1,),
    )
    if kern is None:
        return None
    return kern, _NativeDispatchParams((src_buf, dst_buf, *groups))


@dataclass(frozen=True)
class _UnaryOperation:
    forward: object
    backward: object
    local_ad: bool = True
    output_gradient: bool = False
    dimension: bool = False


_LOSS_TILE = 256
_GRID_SAMPLE_TILE = 64

_UNARY = {
    "sigmoid": _UnaryOperation(p.sigmoid, p.sigmoid_vjp),
    "slang_unary": _UnaryOperation(p.copy_values, None),
    "relu": _UnaryOperation(p.relu, p.relu_vjp),
    "gelu": _UnaryOperation(p.gelu, p.gelu_vjp, False),
    "elu": _UnaryOperation(p.elu, p.elu_vjp, False),
    "clamp": _UnaryOperation(p.clamp, p.clamp_vjp, False),
    "tanh": _UnaryOperation(p.tanh, p.tanh_vjp),
    "silu": _UnaryOperation(p.silu, p.silu_vjp),
    "sin": _UnaryOperation(p.sine, p.sine_vjp, False),
    "cos": _UnaryOperation(p.cosine, p.cosine_vjp, False),
    "square": _UnaryOperation(p.square, p.square_vjp, False),
    "exp": _UnaryOperation(p.exponential, p.exponential_vjp, False, True),
    "log": _UnaryOperation(p.logarithm, p.logarithm_vjp, False),
    "sqrt": _UnaryOperation(p.square_root, p.square_root_vjp, False, True),
    "softmax": _UnaryOperation(p.softmax, p.softmax_vjp, False, True, True),
    "log_softmax": _UnaryOperation(p.log_softmax, p.log_softmax_vjp, False, True, True),
    "probability_log": _UnaryOperation(p.probability_log, p.probability_log_vjp, False),
}
_BINARY = {"subtract": 0, "multiply": 1, "divide": 2, "minimum": 3, "maximum": 4}
_VALUE_KINDS = {
    "affine", "reshape", "expand", "cat", "pad2d", "pixel_shuffle", "sum", "transpose",
    "slice", "resample", "detach", "constant", "cast", "argmax", "grid_sample",
    "categorical_select", "categorical_entropy", "categorical_sample", "random_uniform",
    "matmul", "dropout_mask", "max_pool2d", "avg_pool2d", "adaptive_avg_pool2d",
    "buffer", "inline_constant",
    *_BINARY,
}
_TYPED_VALUES = {"reshape", "expand", "cat", "transpose", "slice", "detach"}
_STOP_GRADIENT = {
    "detach", "constant", "argmax", "random_uniform", "categorical_sample",
    "dropout_mask", "buffer", "inline_constant",
}
_PARAMETER_OPS = {
    "linear": (p.linear, p.pull_dx, p.pull_dw, p.pull_db),
    "conv2d": (p.conv2d, p.conv2d_dx, p.conv2d_dw, p.conv2d_db),
    "conv3d": (p.conv3d, p.conv3d_dx, p.conv3d_dw, p.conv3d_db),
    "conv_transpose2d": (p.conv_transpose2d, p.conv_transpose2d_dx, p.conv_transpose2d_dw, p.conv_transpose2d_db),
    "embedding": (p.embedding_fwd, None, p.embedding_dw, None),
    "rms_norm": (p.rms_norm_fwd, p.rms_norm_dx, p.rms_norm_dw, None),
    "layer_norm": (p.layer_norm_fwd, p.layer_norm_dx, p.layer_norm_dw, p.pull_db),
    "parameter": (p.copy_values, None, None, None),
}


def _gradient_sides(layer):
    if layer.kind in _STOP_GRADIENT or layer.kind in ("parameter", "embedding"):
        return ()
    if layer.kind == "cast":
        return (0,) if resolve_dtype(layer.dtype).is_floating_point else ()
    return (0,) if layer.kind == "categorical_select" else range(len(layer.inputs))


def _image_facts(layer):
    batch, ci, ih, iw = layer.input_shape
    _, co, oh, ow = layer.output_shape
    return dict(_B=batch, _CI=ci, _CO=co, _IH=ih, _IW=iw, _OH=oh, _OW=ow)


def _parameter_facts(layer, parameters):
    if layer.kind == "parameter":
        return {}
    if layer.kind == "embedding":
        num_emb, dim = parameters[layer.weight].shape
        pad_idx = -1 if not layer.options or layer.options[0] is None else int(layer.options[0])
        return dict(_NUM_EMB=num_emb, _DIM=dim, _TOKENS=math.prod(layer.input_shape), _PAD_IDX=pad_idx)
    if layer.kind == "linear":
        return dict(_B=math.prod(layer.input_shape[:-1]), _K=layer.input_shape[-1], _M=layer.output_shape[-1])
    if layer.kind in ("rms_norm", "layer_norm"):
        norm_sz, eps_v = layer.options
        rows = max(1, math.prod(layer.input_shape) // int(norm_sz))
        return dict(
            _B=rows,
            _M=int(norm_sz),
            _INV_N=1.0 / float(max(1, int(norm_sz))),
            _EPS=float(eps_v),
            _HAS_BIAS=int(layer.bias is not None),
        )
    if layer.kind == "conv3d":
        batch, ci, id_in, ih, iw = layer.input_shape
        _, co, od, oh, ow = layer.output_shape
        sd, sh, sw, dd, dh, dw, groups, pad_front, pad_top, pad_left = layer.options
        _, cig, kd, kh, kw = parameters[layer.weight].shape
        return dict(
            _B=batch, _CI=ci, _CO=co, _ID=id_in, _IH=ih, _IW=iw, _OD=od, _OH=oh, _OW=ow,
            _CIG=cig, _COG=co // groups, _KD=kd, _KH=kh, _KW=kw,
            _SD=sd, _SH=sh, _SW=sw, _DD=dd, _DH=dh, _DW=dw,
            _PAD_FRONT=pad_front, _PAD_TOP=pad_top, _PAD_LEFT=pad_left,
            _D_SHIFT=((kd * dd + od * sd - 1) // (od * sd)) * od * sd,
            _H_SHIFT=((kh * dh + oh * sh - 1) // (oh * sh)) * oh * sh,
            _W_SHIFT=((kw * dw + ow * sw - 1) // (ow * sw)) * ow * sw,
        )
    if layer.kind == "conv_transpose2d":
        facts = _image_facts(layer)
        sh, sw, dh, dw, groups, pad_top, pad_left, _, _ = layer.options
        _, cog, kh, kw = parameters[layer.weight].shape
        ih, iw = layer.input_shape[2:]
        return dict(
            **facts, _CIG=layer.input_shape[1] // groups, _COG=cog, _KH=kh, _KW=kw,
            _SH=sh, _SW=sw, _DH=dh, _DW=dw, _PAD_TOP=pad_top, _PAD_LEFT=pad_left,
            _H_SHIFT=((kh * dh + ih * sh - 1) // (ih * sh)) * ih * sh,
            _W_SHIFT=((kw * dw + iw * sw - 1) // (iw * sw)) * iw * sw,
        )
    facts = _image_facts(layer)
    if len(layer.options) == 5:
        sh, sw, dh, dw, groups = layer.options
        pad_top = pad_left = 0
    else:
        sh, sw, dh, dw, groups, pad_top, _, pad_left, _ = layer.options
    _, cig, kh, kw = parameters[layer.weight].shape
    oh, ow = layer.output_shape[2:]
    return dict(**facts, _CIG=cig, _COG=layer.output_shape[1] // groups, _KH=kh, _KW=kw,
                _SH=sh, _SW=sw, _DH=dh, _DW=dw, _PAD_TOP=pad_top, _PAD_LEFT=pad_left,
                _H_SHIFT=((kh * dh + oh * sh - 1) // (oh * sh)) * oh * sh,
                _W_SHIFT=((kw * dw + ow * sw - 1) // (ow * sw)) * ow * sw)


def _parameter_forward_args(layer, sample, state, output):
    weight = state[layer.weight]
    if layer.kind == "parameter":
        return weight, output
    if layer.kind == "embedding":
        return sample, weight, output
    bias = weight if layer.bias is None else state[layer.bias]
    return sample, weight, bias, output


@dataclass(frozen=True)
class _CrossEntropy:
    indexed: bool = False
    ignore_index: int = -100
    reduction: str = "mean"


def _objective(kind, target=None):
    if kind == "cross_entropy":
        return _CrossEntropy(target is not None and target.dtype == np.dtype(np.int64))
    return kind


def _target_layout(kind, shape):
    if kind == "scalar":
        return None
    kind = _objective(kind)
    if isinstance(kind, _CrossEntropy) and kind.indexed:
        axis = 0 if len(shape) == 1 else 1
        return (*shape[:axis], *shape[axis + 1:]), "int64"
    return shape, "float32"


def _check_target_layout(target, kind, shape, *, allow_source=False):
    layout = _target_layout(kind, shape)
    if layout is None:
        if target is not None:
            raise ValueError("scalar training takes its loss from the model output, without a target")
        return
    from infernux.compute_source import BufferSource
    if (not isinstance(target, (Tensor, BufferSource) if allow_source else Tensor)
            or (target.shape, target.dtype.name) != layout):
        raise ValueError(f"loss requires a {layout[1]} target with shape {layout[0]}")


def _objective_facts(kind, shape):
    kind = _objective(kind)
    count = math.prod(shape)
    if kind == "scalar":
        if shape != ():
            raise ValueError("scalar training requires a rank-zero model output")
        return {}
    if kind == "mse":
        return dict(_COUNT=count, _INV_N=1. / count)
    if not isinstance(kind, _CrossEntropy) or not shape:
        raise ValueError("objective must be mse or cross_entropy with a class axis")
    axis = 0 if len(shape) == 1 else 1
    facts = dict(_COUNT=count, _WIDTH=shape[axis], _STRIDE=math.prod(shape[axis + 1:]),
                 _INV_N=shape[axis] / count if kind.reduction == "mean" else 1.)
    if kind.indexed:
        facts.update(_SAMPLES=count // shape[axis], _IGNORE_INDEX=kind.ignore_index,
                     _MEAN=int(kind.reduction == "mean"))
    return facts


def _tiled_sum_recipes(first_fn, first_inputs, first_facts, count, final_output, empty):
    num_tiles = (count + _LOSS_TILE - 1) // _LOSS_TILE
    current = empty((num_tiles,))
    steps = [(first_fn, (*first_inputs, current), dict(**first_facts, _WIDTH=_LOSS_TILE))]
    cur_count = num_tiles
    while cur_count > 1:
        next_tiles = (cur_count + _LOSS_TILE - 1) // _LOSS_TILE
        dest = final_output if next_tiles == 1 else empty((next_tiles,))
        steps.append((p.reduce_sum_tiles, (current, dest), dict(_COUNT=cur_count, _WIDTH=min(cur_count, _LOSS_TILE))))
        current = dest
        cur_count = next_tiles
    return tuple(steps)


def _tiled_sum_scratch_bytes(count):
    if count <= _LOSS_TILE:
        return 0
    total_elems = 0
    cur = (count + _LOSS_TILE - 1) // _LOSS_TILE
    while True:
        total_elems += cur
        if cur <= _LOSS_TILE:
            break
        cur = (cur + _LOSS_TILE - 1) // _LOSS_TILE
    return total_elems * 4


def _class_labels(target, facts):
    # Class indices fit in one word, but an ignore label can use all 64 bits.
    # Bind the original storage without requiring optional shaderInt64 arithmetic.
    if target.device == "cpu":
        return target
    from ._gpu_tensor_kernels import _as_u32_word_view
    ignore = facts["_IGNORE_INDEX"]
    facts.update(_LABEL_WORDS=2, _IGNORE_INDEX=ignore & 0xffffffff, _IGNORE_HIGH=(ignore >> 32) & 0xffffffff)
    if isinstance(target, _ValueLayout):
        return _ValueLayout((target.element_count * 2,), target.device, dtype="uint32")
    return _as_u32_word_view(target)[0]


def _objective_values(kind, shape, prediction, target, loss, empty):
    kind = _objective(kind)
    facts = _objective_facts(kind, shape)
    if kind == "scalar":
        return ((p.copy_values, (prediction, loss), {}),)
    if kind == "mse":
        if facts["_COUNT"] > _LOSS_TILE:
            return _tiled_sum_recipes(p.mse_tiles, (prediction, target), facts, facts["_COUNT"], loss, empty)
        return ((p.mse_mean, (prediction, target, loss), facts),)
    log_probability = empty(shape)
    log_softmax = (p.log_softmax, (prediction, log_probability), dict(_WIDTH=facts['_WIDTH'], _STRIDE=facts['_STRIDE']))
    if kind.indexed:
        target = _class_labels(target, facts)
        rows = empty(_target_layout(kind, shape)[0])
        scale = empty(())
        samples = facts["_SAMPLES"]
        if samples > _LOSS_TILE:
            sum_buf = empty(())
            tile_ops = _tiled_sum_recipes(p.class_loss_tiles, (rows,), dict(_SAMPLES=samples), samples, sum_buf, empty)
            return (log_softmax, (p.indexed_log_rows, (log_probability, target, rows), facts),
                    _class_scale(kind, target, scale, facts),
                    *tile_ops,
                    (p.finalize_class_loss, (sum_buf, scale, loss), dict(_MEAN=facts["_MEAN"])))
        return (log_softmax, (p.indexed_log_rows, (log_probability, target, rows), facts),
                _class_scale(kind, target, scale, facts),
                (p.scaled_class_loss, (rows, scale, loss), facts))
    if facts["_COUNT"] > _LOSS_TILE:
        tile_ops = _tiled_sum_recipes(p.weighted_log_tiles, (log_probability, target), facts, facts["_COUNT"], loss, empty)
        return (log_softmax, *tile_ops)
    return (log_softmax, (p.weighted_log_mean, (log_probability, target, loss), facts))


def _objective_gradients(kind, shape, prediction, target, gradient, empty):
    kind = _objective(kind)
    facts = _objective_facts(kind, shape)
    if kind == "scalar":
        return ((p.fill_values, (gradient,), dict(_SHIFT=1.)),)
    if isinstance(kind, _CrossEntropy) and kind.indexed:
        target = _class_labels(target, facts)
        scale = empty(())
        return (_class_scale(kind, target, scale, facts),
                (p.indexed_cross_entropy_vjp, (prediction, target, scale, gradient), facts))
    return (((p.mse_vjp if kind == "mse" else p.cross_entropy_vjp),
             (prediction, target, gradient), facts),)


def _class_scale(kind, target, scale, facts):
    return ((p.class_normalization, (target, scale), facts) if kind.reduction == "mean" else
            (p.fill_values, (scale,), dict(_SHIFT=1.)))


def _unary_facts(layer):
    if layer.kind == "slang_unary":
        return dict(_SCALAR_SLANG=layer.options)
    if layer.kind == "gelu":
        return dict(_APPROX_TANH=int(bool(layer.options and layer.options[0])))
    if layer.kind == "elu":
        return dict(_ALPHA=layer.options[0])
    if layer.kind == "clamp":
        lower, upper = layer.options
        return dict(_HAS_MINIMUM=int(lower is not None), _HAS_MAXIMUM=int(upper is not None),
                    _MINIMUM=0. if lower is None else lower, _MAXIMUM=0. if upper is None else upper)
    if not _UNARY[layer.kind].dimension:
        return {}
    axis, = layer.options
    return dict(_WIDTH=layer.input_shape[axis] if layer.input_shape else 1,
                _STRIDE=math.prod(layer.input_shape[axis + 1:]))


def _softmax_geometry(layer):
    shape = layer.input_shape
    axis = layer.options[0]
    cols = shape[axis] if shape else 1
    return max(1, math.prod(shape) // max(1, cols)), cols, math.prod(shape[axis + 1:])


def _pointwise_options(kind, options):
    if kind == "slang_unary":
        if len(options) not in (2, 3):
            raise ValueError("invalid Slang scalar operation configuration")
        return p.scalar_slang_definition(*options)
    if kind == "gelu":
        if len(options) not in (0, 1):
            raise ValueError("invalid GELU option configuration")
        return tuple(float(v) for v in options)
    count = {"elu": 1, "clamp": 2}.get(kind, 0)
    if len(options) != count:
        raise ValueError("invalid pointwise operation configuration")
    if kind == "clamp" and all(value is None for value in options):
        raise ValueError("clamp requires at least one scalar bound")
    values = []
    for value in options:
        if value is None and kind == "clamp":
            values.append(None)
        elif isinstance(value, (int, float, np.number)) and math.isfinite(value) and abs(value) <= np.finfo(np.float32).max:
            values.append(float(value))
        else:
            raise ValueError("pointwise constants must be finite representable float32 scalars")
    return tuple(values)


def _value_forward(layer):
    kind = layer.kind
    if kind in ("buffer", "inline_constant"):
        return p.copy_values, {}
    if kind == "matmul":
        B, M, K = layer.input_shape
        N = layer.output_shape[-1]
        sa, sb = layer.options
        return p.matmul, dict(_B=B, _M=M, _K=K, _N_COLS=N, _SA=sa, _SB=sb)
    if kind == "dropout_mask":
        keep = float(layer.options[0])
        return p.dropout_mask, dict(_KEEP=keep, _INV_KEEP=1.0 / keep)
    if kind in ("max_pool2d", "avg_pool2d"):
        kh, kw, sh, sw, ph, pw = layer.options
        _, ci, ih, iw = layer.input_shape
        _, _, oh, ow = layer.output_shape
        facts = dict(_CI=ci, _IH=ih, _IW=iw, _OH=oh, _OW=ow, _KH=kh, _KW=kw, _SH=sh, _SW=sw, _PAD_TOP=ph, _PAD_LEFT=pw)
        if kind == "avg_pool2d":
            facts["_INV_N"] = 1.0 / float(kh * kw)
            return p.avg_pool2d, facts
        return p.max_pool2d, facts
    if kind == "adaptive_avg_pool2d":
        _, ci, ih, iw = layer.input_shape
        _, _, oh, ow = layer.output_shape
        return p.adaptive_avg_pool2d, dict(_CI=ci, _IH=ih, _IW=iw, _OH=oh, _OW=ow)
    if kind == "random_uniform":
        return p.random_uniform, dict(_SCALE=1., _SHIFT=0.)
    if kind == "categorical_sample":
        return p.categorical_sample, dict(_WIDTH=layer.input_shape[-1], _BATCH=math.prod(layer.input_shape[:-1]))
    if kind == "categorical_select":
        return p.categorical_select, dict(_WIDTH=layer.input_shape[-1])
    if kind == "categorical_entropy":
        return p.categorical_entropy, dict(_WIDTH=layer.input_shape[-1], _FROM_PROBS=int(layer.options[0]))
    if kind == "cast":
        return p.copy_values, {}
    if kind == "grid_sample":
        mode, padding, align = layer.options
        _, channels, height, width = layer.input_shape
        pad = int(padding == "zeros")
        scale_x, scale_y = (width - 2*pad - int(align)) / 2, (height - 2*pad - int(align)) / 2
        return p.grid_sample, dict(_CI=channels, _IH=height, _IW=width,
            _OH=layer.output_shape[2], _OW=layer.output_shape[3], _PAD=pad,
            _X_SCALE=scale_x, _Y_SCALE=scale_y, _X_SHIFT=scale_x + pad - (0. if align else .5),
            _Y_SHIFT=scale_y + pad - (0. if align else .5), _X_LIMIT=float(width - 1),
            _Y_LIMIT=float(height - 1), _INTERPOLATE=int(mode == "bilinear"))
    if kind in ("slice", "resample"):
        axis, *options = layer.options
        facts = dict(_WIDTH=layer.input_shape[axis], _COUNT=layer.output_shape[axis],
                     _STRIDE=math.prod(layer.input_shape[axis + 1:]))
        if kind == "slice":
            return p.slice_axis, dict(**facts, _START=options[0], _STEP=options[1])
        mode, align = options
        width, count = facts['_WIDTH'], facts['_COUNT']
        return p.resample_axis, dict(**facts, _NUMERATOR=2 * (width - 1 if align else width),
            _DENOMINATOR=2 * (max(1, count - 1) if align else count),
            _BIAS=width - 1 if align else count if mode == "bilinear" else width,
            _INTERPOLATE=int(mode == "bilinear"),
            _INV_DENOMINATOR=(1. / (2 * (max(1, count - 1) if align else count))) if mode == "bilinear" else 0.)
    if kind in ("sum", "argmax"):
        axis, _ = layer.options
        return (p.reduce_axis if kind == "sum" else p.argmax_axis), dict(
            _WIDTH=layer.input_shape[axis], _STRIDE=math.prod(layer.input_shape[axis + 1:]))
    if kind == "transpose":
        a, b = layer.options
        return p.transpose, dict(_AXIS_A=layer.input_shape[a], _AXIS_B=layer.input_shape[b],
                                 _BETWEEN=math.prod(layer.input_shape[a + 1:b]), _TAIL=math.prod(layer.input_shape[b + 1:]))
    if kind in ("pad2d", "pixel_shuffle"):
        facts = _image_facts(layer)
        if kind == "pad2d":
            return p.pad2d, dict(**facts, _LEFT=layer.options[0], _TOP=layer.options[2])
        return p.pixel_shuffle, dict(**facts, _FACTOR=layer.options[0])
    if kind in _BINARY:
        return p.binary, dict(_BINARY_OP=_BINARY[kind])
    if kind == "affine":
        return p.affine, dict(_SCALE=layer.options[0], _SHIFT=layer.options[1])
    if kind in ("reshape", "detach"):
        return p.copy_values, {}
    if kind == "constant":
        return p.fill_values, dict(_SHIFT=layer.options[0])
    axis, = layer.options
    width, stride = layer.output_shape[axis], math.prod(layer.output_shape[axis + 1:])
    if kind == "expand":
        return p.expand_axis, dict(_WIDTH=width, _STRIDE=stride)
    left = layer.input_shape[axis]
    return p.concatenate, dict(_WIDTH=width, _STRIDE=stride, _LEFT=left, _RIGHT=width - left)


def _binary_pull(layer, inputs, seed, output, side):
    return p.binary_vjp, (*inputs, seed, output), dict(_BINARY_OP=_BINARY[layer.kind], _SIDE=side)


def _value_pulls(layer, inputs, gradient, empty, input_shapes=None):
    """The same VJP bindings prepare programs, execute and describe demand."""
    shape_of = (lambda s: input_shapes[s]) if input_shapes is not None else (lambda s: inputs[s].shape)
    if layer.kind == "matmul":
        _, facts = _value_forward(layer)
        yield 0, p.matmul_da, (inputs[1], gradient, empty(shape_of(0))), facts
        yield 1, p.matmul_db, (inputs[0], gradient, empty(shape_of(1))), facts
        return
    if layer.kind == "max_pool2d":
        _, facts = _value_forward(layer)
        argmax = empty(layer.output_shape, "int32")
        yield None, p.max_pool2d_argmax, (inputs[0], argmax), facts
        yield 0, p.max_pool2d_vjp, (argmax, gradient, empty(shape_of(0))), facts
        return
    if layer.kind == "avg_pool2d":
        _, facts = _value_forward(layer)
        yield 0, p.avg_pool2d_vjp, (gradient, empty(shape_of(0))), facts
        return
    if layer.kind == "adaptive_avg_pool2d":
        _, facts = _value_forward(layer)
        yield 0, p.adaptive_avg_pool2d_vjp, (gradient, empty(shape_of(0))), facts
        return
    if layer.kind == "grid_sample":
        _, facts = _value_forward(layer)
        out_total = layer.output_shape[2] * layer.output_shape[3]
        if out_total >= _GRID_SAMPLE_TILE:
            n4 = layer.input_shape[0] * out_total * 4
            coords = empty((n4,), "int32")
            weights = empty((n4,), "float32")
            yield None, p.grid_sample_precompute_coords, (inputs[1], coords), facts
            yield None, p.grid_sample_precompute_weights, (inputs[1], weights), facts
            yield 0, p.grid_sample_dx_fast, (coords, weights, gradient, empty(shape_of(0))), facts
            yield 1, p.grid_sample_dgrid, (*inputs, gradient, empty(shape_of(1))), facts
            return
        yield 0, p.grid_sample_dx, (inputs[1], gradient, empty(shape_of(0))), facts
        yield 1, p.grid_sample_dgrid, (*inputs, gradient, empty(shape_of(1))), facts
        return
    if layer.kind == "cast":
        return
    for side in _gradient_sides(layer):
        output = empty(shape_of(side))
        if layer.kind == "categorical_select":
            yield side, p.categorical_select_vjp, (inputs[1], gradient, output), dict(_WIDTH=layer.input_shape[-1])
        elif layer.kind == "categorical_entropy":
            _, facts = _value_forward(layer)
            yield side, p.categorical_entropy_vjp, (*inputs, gradient, output), facts
        elif layer.kind in ("slice", "resample"):
            _, facts = _value_forward(layer)
            function = p.slice_axis_vjp if layer.kind == "slice" else p.resample_axis_vjp
            yield side, function, (gradient, output), facts
        elif layer.kind == "sum":
            _, facts = _value_forward(layer)
            yield side, p.expand_axis, (gradient, output), facts
        elif layer.kind == "transpose":
            _, facts = _value_forward(replace(layer, input_shape=layer.output_shape, output_shape=layer.input_shape))
            yield side, p.transpose, (gradient, output), facts
        elif layer.kind in ("pad2d", "pixel_shuffle"):
            _, facts = _value_forward(layer)
            function = p.pad2d_vjp if layer.kind == "pad2d" else p.pixel_shuffle_vjp
            yield side, function, (gradient, output), facts
        elif layer.kind in _BINARY:
            fn, prm, fct = _binary_pull(layer, inputs, gradient, output, side)
            yield side, fn, prm, fct
        elif layer.kind == "affine":
            yield side, p.affine_vjp, (gradient, output), dict(_SCALE=layer.options[0])
        elif layer.kind == "reshape":
            yield side, p.copy_values, (gradient, output), {}
        else:
            axis, = layer.options
            width, stride = layer.output_shape[axis], math.prod(layer.output_shape[axis + 1:])
            if layer.kind == "expand":
                yield side, p.expand_axis_vjp, (gradient, output), dict(_WIDTH=width, _STRIDE=stride)
            else:
                left = layer.input_shape[axis]
                yield side, p.concatenate_vjp, (gradient, output), dict(_WIDTH=width, _STRIDE=stride,
                    _PART=left if side == 0 else width - left, _OFFSET=0 if side == 0 else left)


class _Symbol:
    def __init__(self, shape, device, capture, index, requires_grad=False, dtype="float32"):
        self.shape, self.device, self.capture, self.index = shape, device, capture, index
        self.requires_grad = requires_grad
        self.dtype = resolve_dtype(dtype)

    def __add__(self, other):
        return self.capture.binary("add", self, other)

    __radd__ = __add__

    def __sub__(self, other):
        return self.capture.binary("subtract", self, other)

    def __rsub__(self, other):
        return self.capture.affine(self, -1., float(other))

    def __mul__(self, other):
        return self.capture.binary("multiply", self, other)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self.capture.binary("divide", self, other)

    def __neg__(self):
        return self.capture.affine(self, -1., 0.)

    def __matmul__(self, other):
        return self.capture.matmul(self, other)

    def __rmatmul__(self, other):
        return self.capture.matmul(other, self)

    def __rtruediv__(self, other):
        return self.capture.binary("divide", self.capture.constant(self, float(other)), self)

    def __pow__(self, exponent):
        if isinstance(exponent, (int, float)) and float(exponent) == 2.0:
            return self.square()
        from . import functional as F
        return F.exp(F.log(self) * exponent)

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def _dtype_desc(self):
        from .dtypes import resolve_dtype
        return resolve_dtype(self.dtype)

    @property
    def T(self):
        if len(self.shape) < 2:
            return self
        return self.transpose(-2, -1)

    @property
    def mT(self):
        return self.transpose(-2, -1)

    def contiguous(self):
        return self

    def numel(self):
        return math.prod(self.shape) if self.shape else 1

    def abs(self):
        from . import functional as F
        return F.maximum(self, -self)

    def __getitem__(self, key):
        return self.capture.slice(self, key)

    def detach(self):
        return self.capture.detach(self)

    def squeeze(self, dim=None):
        from .functional import squeeze
        return squeeze(self, dim)

    def unsqueeze(self, dim):
        from .functional import unsqueeze
        return unsqueeze(self, dim)

    def float(self):
        return self.capture.cast(self, "float32")

    def half(self):
        return self.capture.cast(self, "float16")

    def bfloat16(self):
        return self.capture.cast(self, "bfloat16")

    def dequantize(self, *, dtype="float32"):
        return self.capture.cast(self, dtype)

    def int(self):
        return self.capture.cast(self, "int32")

    def long(self):
        return self.capture.cast(self, "int64")

    def argmax(self, dim=None, keepdim=False):
        return self.capture.argmax(self, dim, keepdim)

    def to(self, device=None, *, dtype=None):
        if device not in (None, self.device):
            raise ValueError("one model graph executes on one device")
        return self.capture.cast(self, self.dtype if dtype is None else dtype)

    def interpolate(self, *args, **kwargs):
        from .functional import interpolate
        return interpolate(self, *args, **kwargs)

    def reshape(self, *shape):
        return self.capture.reshape(self, shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape)

    def flatten(self, start_dim=0, end_dim=-1):
        from .functional import flatten
        return flatten(self, start_dim, end_dim)

    def transpose(self, dim0, dim1):
        return self.capture.transpose(self, dim0, dim1)

    def permute(self, *dims):
        from .functional import permute
        return permute(self, dims[0] if len(dims) == 1 and isinstance(dims[0], (tuple, list)) else dims)

    def sum(self, dim=None, keepdim=False, *, dtype=None):
        from .functional import sum
        return sum(self, dim, keepdim, dtype=dtype)

    def mean(self, dim=None, keepdim=False, *, dtype=None):
        from .functional import mean
        return mean(self, dim, keepdim, dtype=dtype)

    def square(self):
        return self.capture.unary("square", self)

    def tanh(self):
        return self.capture.unary("tanh", self)

    def sigmoid(self):
        return self.capture.unary("sigmoid", self)

    def clamp(self, min=None, max=None):
        from .functional import clamp
        return clamp(self, min, max)

    def minimum(self, other):
        return self.capture.binary("minimum", self, other)

    def maximum(self, other):
        return self.capture.binary("maximum", self, other)

    def sin(self):
        return self.capture.unary("sin", self)

    def cos(self):
        return self.capture.unary("cos", self)

    def exp(self):
        return self.capture.unary("exp", self)

    def log(self):
        return self.capture.unary("log", self)

    def sqrt(self):
        return self.capture.unary("sqrt", self)

    def _no_value(self, *args, **kwargs):
        raise TypeError("Tensor data cannot control a static Module capture")

    __bool__ = __float__ = __int__ = item = numpy = _no_value


@dataclass(frozen=True)
class _Layer:
    kind: str
    input_shape: tuple
    output_shape: tuple
    weight: int | None = None
    bias: int | None = None
    inputs: tuple = ()
    options: tuple = ()
    dtype: str = "float32"


@dataclass(frozen=True)
class _ParameterSpec:
    name: str
    shape: tuple
    requires_grad: bool


@dataclass(frozen=True)
class _InputSpec:
    shape: tuple
    requires_grad: bool
    dtype: str

    @classmethod
    def from_value(cls, value):
        return cls(value.shape, value.requires_grad, value.dtype.name)


def _result_values(result):
    if isinstance(result, tuple):
        return tuple(value for child in result for value in _result_values(child))
    return (result,)


def _map_result(result, convert):
    if isinstance(result, (tuple, list)):
        return tuple(_map_result(child, convert) for child in result)
    return convert(result)


@dataclass(frozen=True)
class _Definition:
    """Portable fixed value graph; no code, model, buffer or execution state."""
    inputs: tuple
    training: bool
    parameters: tuple
    layers: tuple
    result: int | tuple

    @classmethod
    def from_module(cls, module, inputs, layers, result):
        root = module._bind()
        return cls(tuple(_InputSpec.from_value(x) for x in inputs), module.training,
                   tuple(_ParameterSpec(name, parameter.shape, parameter.requires_grad)
                         for name, parameter in root._named), tuple(layers), result)

    def __post_init__(self):
        def shape(value):
            if not isinstance(value, tuple) or any(type(size) is not int or size <= 0 for size in value):
                raise ValueError("fixed model shapes require positive integer dimensions")
        if not self.inputs or type(self.training) is not bool or not self.layers:
            raise ValueError("fixed model requires an explicit capture mode and a nonempty graph")
        for spec in self.inputs:
            shape(spec.shape)
            _check_options(spec.dtype, "cpu")
            if type(spec.requires_grad) is not bool or (
                spec.requires_grad and spec.dtype not in ("float32", "float16", "bfloat16")
            ):
                raise ValueError("model input gradient flags require floating storage")
        names = set()
        for spec in self.parameters:
            if type(spec.name) is not str or not spec.name or spec.name in names or type(spec.requires_grad) is not bool:
                raise ValueError("fixed model parameter names/gradient flags are invalid")
            shape(spec.shape)
            names.add(spec.name)
        values = [spec.shape for spec in self.inputs]
        dtypes = [spec.dtype for spec in self.inputs]
        for layer in self.layers:
            if layer.kind not in _PARAMETER_OPS and layer.kind != "add" and layer.kind not in _UNARY and layer.kind not in _VALUE_KINDS:
                raise ValueError("unknown fixed model operation: " + str(layer.kind))
            arity = 2 if layer.kind in ("add", "cat", "grid_sample", "categorical_select", "categorical_sample", "matmul", *_BINARY) else 1
            if len(layer.inputs) != arity or any(type(index) is not int or not 0 <= index < len(values)
                                                for index in layer.inputs):
                raise ValueError("fixed model input must refer to an earlier value")
            before = values[layer.inputs[0]]
            _check_options(layer.dtype, "cpu")
            if layer.kind in _TYPED_VALUES:
                if any(dtypes[index] != layer.dtype for index in layer.inputs):
                    raise ValueError("shape and copy operations retain their input dtype")
            elif layer.kind in ("argmax", "categorical_sample"):
                if layer.dtype != "int64":
                    raise ValueError("index operations produce int64 values")
                if layer.kind == "categorical_sample" and any(dtypes[index] != "float32" for index in layer.inputs):
                    raise ValueError("categorical sampling requires float32 probabilities and random values")
            elif layer.kind in ("constant", "parameter", "buffer", "inline_constant"):
                pass
            elif layer.kind in ("linear", "matmul"):
                if layer.dtype not in ("float32", "float16", "bfloat16") or any(
                    dtypes[index] not in ("float32", "float16", "bfloat16") for index in layer.inputs
                ):
                    raise ValueError("matrix operations require floating-point values")
            elif layer.kind == "embedding":
                if layer.dtype != "float32" or dtypes[layer.inputs[0]] not in ("int32", "uint32", "int64"):
                    raise ValueError("embedding requires integer indices and float32 weights")
            elif layer.kind == "random_uniform":
                if layer.dtype != "float32":
                    raise ValueError("random values require float32 storage")
            elif layer.kind == "categorical_select":
                if (layer.dtype != "float32" or dtypes[layer.inputs[0]] != "float32"
                        or dtypes[layer.inputs[1]] not in ("int32", "uint32", "int64")):
                    raise ValueError("categorical log_prob requires floating logits and integer actions")
            elif layer.kind != "cast" and (layer.dtype != "float32" or
                                           any(dtypes[index] != "float32" for index in layer.inputs)):
                raise ValueError("floating model operations require float32 values")
            shape(layer.input_shape)
            shape(layer.output_shape)
            if layer.input_shape != before:
                raise ValueError("fixed model input shape differs from its producer")
            if layer.kind == "parameter":
                if type(layer.weight) is not int or not 0 <= layer.weight < len(self.parameters) or layer.bias is not None:
                    raise ValueError("parameter materialization requires a valid parameter slot")
                expected = self.parameters[layer.weight].shape
            elif layer.kind == "embedding":
                if type(layer.weight) is not int or not 0 <= layer.weight < len(self.parameters) or layer.bias is not None:
                    raise ValueError("Embedding requires a valid weight slot")
                weight = self.parameters[layer.weight].shape
                if len(weight) != 2 or (
                    layer.options and (
                        (layer.options[0] is not None and type(layer.options[0]) is not int)
                        or layer.options[1:] not in ((), ("scatter",))
                    )
                ):
                    raise ValueError("Embedding requires a matrix and valid padding/kernel options")
                expected = (*before, weight[1])
            elif layer.kind == "linear":
                if type(layer.weight) is not int or not 0 <= layer.weight < len(self.parameters):
                    raise ValueError("Linear requires a valid canonical weight slot")
                weight = self.parameters[layer.weight].shape
                if not before or len(weight) != 2 or before[-1] != weight[1]:
                    raise ValueError("fixed Linear input/weight shapes differ")
                expected = (*before[:-1], weight[0])
                if layer.bias is not None and (type(layer.bias) is not int or not 0 <= layer.bias < len(self.parameters)
                                               or self.parameters[layer.bias].shape != (weight[0],)):
                    raise ValueError("fixed Linear bias shape/slot differs")
            elif layer.kind == "conv2d":
                if type(layer.weight) is not int or not 0 <= layer.weight < len(self.parameters):
                    raise ValueError("Conv2d requires a canonical weight slot")
                weight = self.parameters[layer.weight].shape
                if len(before) != 4 or len(weight) != 4 or len(layer.options) not in (5, 9):
                    raise ValueError("Conv2d requires NCHW input, OIHW weights and stride/dilation/groups")
                if len(layer.options) == 5:
                    sh, sw, dh, dw, groups = layer.options
                    top = bottom = left = right = 0
                else:
                    sh, sw, dh, dw, groups, top, bottom, left, right = layer.options
                if (any(type(v) is not int or v <= 0 for v in (sh, sw, dh, dw, groups))
                        or any(type(p_v) is not int or p_v < 0 for p_v in (top, bottom, left, right))
                        or before[1] != weight[1] * groups or weight[0] % groups):
                    raise ValueError("Conv2d channel groups, nonnegative paddings, and positive strides/dilations must match")
                oh = (before[2] + top + bottom - (weight[2] - 1) * dh - 1) // sh + 1
                ow = (before[3] + left + right - (weight[3] - 1) * dw - 1) // sw + 1
                if min(oh, ow) <= 0:
                    raise ValueError("Conv2d kernel exceeds its input")
                expected = before[0], weight[0], oh, ow
                if layer.bias is not None and (type(layer.bias) is not int or not 0 <= layer.bias < len(self.parameters)
                                               or self.parameters[layer.bias].shape != (weight[0],)):
                    raise ValueError("Conv2d bias shape/slot differs")
            elif layer.kind in ("conv3d", "conv_transpose2d"):
                expected = layer.output_shape
            elif layer.kind in ("rms_norm", "layer_norm"):
                if type(layer.weight) is not int or not 0 <= layer.weight < len(self.parameters):
                    raise ValueError(f"{layer.kind} requires a valid weight slot")
                if (
                    len(layer.options) != 2
                    or type(layer.options[0]) is not int
                    or layer.options[0] <= 0
                    or type(layer.options[1]) not in (float, int)
                    or not math.isfinite(layer.options[1])
                    or layer.options[1] < 0
                ):
                    raise ValueError(f"{layer.kind} requires (norm_size, eps) options")
                norm_sz = layer.options[0]
                if math.prod(before) % norm_sz or math.prod(self.parameters[layer.weight].shape) != norm_sz:
                    raise ValueError(f"{layer.kind} weight size must divide the input element count")
                if layer.kind == "rms_norm" and layer.bias is not None:
                    raise ValueError("rms_norm does not accept a bias slot")
                if layer.bias is not None and (
                    type(layer.bias) is not int
                    or not 0 <= layer.bias < len(self.parameters)
                    or math.prod(self.parameters[layer.bias].shape) != norm_sz
                ):
                    raise ValueError("layer_norm bias slot/shape differs")
                expected = before
            else:
                expected = before
                if layer.weight is not None or layer.bias is not None:
                    raise ValueError("only parameter operations use model parameter slots")
                if layer.kind in ("add", *_BINARY) and values[layer.inputs[1]] != before:
                    raise ValueError("fixed binary arithmetic requires expanded input shapes")
                if layer.kind in ("random_uniform", "constant", "buffer", "inline_constant", "matmul", "max_pool2d", "avg_pool2d", "adaptive_avg_pool2d", "dropout_mask"):
                    expected = layer.output_shape
                elif layer.kind == "categorical_sample":
                    expected = values[layer.inputs[1]]
                    if not before or len(expected) < len(before)-1 or expected[len(expected)-len(before)+1:] != before[:-1]:
                        raise ValueError("categorical samples must retain the parameter batch shape")
                elif layer.kind == "reshape":
                    if math.prod(before) != math.prod(layer.output_shape):
                        raise ValueError("fixed reshape must retain the element count")
                    expected = layer.output_shape
                elif layer.kind == "expand":
                    padded = (1,) * (len(layer.output_shape) - len(before)) + before
                    axis, = layer.options
                    if (len(padded) != len(layer.output_shape) or type(axis) is not int
                            or not 0 <= axis < len(padded) or padded[axis] != 1
                            or any(a != b for i, (a, b) in enumerate(zip(padded, layer.output_shape)) if i != axis)):
                        raise ValueError("fixed expand requires one singleton input axis")
                    expected = layer.output_shape
                elif layer.kind == "cat":
                    axis, = layer.options
                    right = values[layer.inputs[1]]
                    if (type(axis) is not int or not 0 <= axis < len(before) or len(right) != len(before)
                            or any(a != b for i, (a, b) in enumerate(zip(before, right)) if i != axis)):
                        raise ValueError("fixed cat requires matching non-concatenated axes")
                    expected = before[:axis] + (before[axis] + right[axis],) + before[axis + 1:]
                elif layer.kind == "pad2d":
                    if len(before) != 4 or len(layer.options) != 4 or any(type(v) is not int or v < 0 for v in layer.options):
                        raise ValueError("pad2d requires NCHW and four nonnegative padding sizes")
                    left, right, top, bottom = layer.options
                    expected = before[:2] + (before[2] + top + bottom, before[3] + left + right)
                elif layer.kind == "pixel_shuffle":
                    if len(before) != 4 or len(layer.options) != 1 or type(layer.options[0]) is not int or layer.options[0] <= 0:
                        raise ValueError("PixelShuffle requires NCHW and a positive factor")
                    factor, = layer.options
                    if before[1] % (factor * factor):
                        raise ValueError("PixelShuffle channels must divide the squared factor")
                    expected = before[0], before[1] // (factor * factor), before[2] * factor, before[3] * factor
                elif layer.kind == "grid_sample":
                    grid = values[layer.inputs[1]]
                    if (len(before) != 4 or len(grid) != 4 or grid[0] != before[0] or grid[-1] != 2
                            or len(layer.options) != 3 or layer.options[0] not in ("nearest", "bilinear")
                            or layer.options[1] not in ("zeros", "border") or type(layer.options[2]) is not bool):
                        raise ValueError("grid_sample requires NCHW, matching NHW2 grid and fixed sampling options")
                    if layer.options[1] == "zeros" and min(before[2:]) <= 2:
                        raise ValueError("zero sampling requires the declared one-pixel source padding")
                    expected = before[:2] + grid[1:3]
                elif layer.kind == "categorical_select":
                    if not before or values[layer.inputs[1]] != before[:-1]:
                        raise ValueError("categorical inputs must have matching batch and class dimensions")
                    expected = before[:-1]
                elif layer.kind == "categorical_entropy":
                    if not before or len(layer.options) != 1 or type(layer.options[0]) is not bool:
                        raise ValueError("categorical entropy requires a class axis and parameterization")
                    expected = before[:-1]
                elif layer.kind == "transpose":
                    if (len(layer.options) != 2 or any(type(v) is not int for v in layer.options)
                            or not 0 <= layer.options[0] < layer.options[1] < len(before)):
                        raise ValueError("transpose requires two ordered axes")
                    a, b = layer.options
                    result = list(before)
                    result[a], result[b] = result[b], result[a]
                    expected = tuple(result)
                elif layer.kind in ("sum", "argmax"):
                    if (len(layer.options) != 2 or type(layer.options[0]) is not int or type(layer.options[1]) is not bool
                            or not 0 <= layer.options[0] < len(before)):
                        raise ValueError("sum requires one axis and a boolean keepdim")
                    axis, keepdim = layer.options
                    expected = before[:axis] + ((1,) if keepdim else ()) + before[axis + 1:]
                elif layer.kind in ("slice", "resample"):
                    axis, *options = layer.options
                    if type(axis) is not int or not 0 <= axis < len(before) or len(layer.output_shape) != len(before):
                        raise ValueError("axis sampling requires a valid fixed rank and axis")
                    count = layer.output_shape[axis]
                    if layer.kind == "slice":
                        if (len(options) != 2 or any(type(v) is not int for v in options)
                                or options[0] < 0 or options[1] <= 0
                                or options[0] + (count - 1) * options[1] >= before[axis]):
                            raise ValueError("slice addresses must fit the input axis")
                    elif len(options) != 2 or options[0] not in ("nearest", "bilinear") or type(options[1]) is not bool:
                        raise ValueError("resample requires an explicit mode and alignment")
                    expected = before[:axis] + (count,) + before[axis + 1:]
            if layer.kind in _UNARY and _UNARY[layer.kind].dimension:
                if len(layer.options) != 1 or type(layer.options[0]) is not int or not 0 <= layer.options[0] < max(1, len(before)):
                    raise ValueError("fixed normalization requires a valid axis")
            elif layer.kind in _UNARY:
                _pointwise_options(layer.kind, layer.options)
            elif layer.kind in ("affine", "constant"):
                if len(layer.options) != (2 if layer.kind == "affine" else 1) or any(type(v) not in (float, int) or not math.isfinite(v) for v in layer.options):
                    raise ValueError("fixed affine constants must be finite numbers")
            elif layer.kind not in (
                "expand", "cat", "pad2d", "pixel_shuffle", "conv2d", "conv3d", "conv_transpose2d",
                "embedding", "parameter", "buffer", "inline_constant", "matmul", "dropout_mask",
                "max_pool2d", "avg_pool2d", "adaptive_avg_pool2d", "rms_norm", "layer_norm",
                "transpose", "sum", "argmax", "slice", "resample", "grid_sample", "categorical_entropy",
            ) and layer.options:
                raise ValueError("operation has no configuration options")
            if layer.output_shape != expected:
                raise ValueError("fixed model output shape differs from the operation")
            values.append(expected)
            dtypes.append(layer.dtype)
        returns = _result_values(self.result)
        if not returns or any(type(value) is not int or not len(self.inputs) <= value < len(values)
                              for value in returns):
            raise ValueError("fixed model results must name graph values")
        needed = set(returns)
        for index in reversed(range(len(self.layers))):
            if index + len(self.inputs) not in needed:
                raise ValueError("fixed model graph must omit dead operations")
            needed.update(self.layers[index].inputs)

    @property
    def used_parameters(self):
        return {slot for layer in self.layers if layer.kind in _PARAMETER_OPS
                for slot in (layer.weight, layer.bias) if slot is not None}

    def backward_values(self, result):
        needed = {result}
        for index in reversed(range(len(self.layers))):
            layer = self.layers[index]
            if index + len(self.inputs) in needed and layer.kind not in _STOP_GRADIENT:
                needed.update(layer.inputs[side] for side in _gradient_sides(layer))
        return needed


def _bind_cursor(operations, *, private=(), retained=()):
    """Release only private allocations after all their real consumers finish."""
    groups = {}
    storage = _binding_storage_blocks()
    for value in private:
        for key in storage(value):
            groups.setdefault(key, {})[id(value)] = value
    def release(keys):
        values = {}
        for key in keys:
            values.update(groups.pop(key, {}))
        p.retire(values.values(), flush=False)
    return _WorkCursor(operations, retained=(key for value in retained for key in storage(value)),
                       release=release, storage=storage)


def _execute_cpu_work(cursor):
    from infernux.cpu_execution import _CpuRangeBinding
    from infernux.jit import _PortableCpuRange

    while cursor.current() is not None:
        if cursor.current().copy:
            source,target=cursor.current().params
            np.copyto(target._array,source._array,casting="no")
            cursor.complete()
            continue
        if isinstance(cursor.current().program, _PortableCpuRange):
            op = cursor.current()
            prog = op.program
            prog(*op.params, begin=0, end=len(op.params[prog.domain_parameter]))
            cursor.complete()
            continue
        ranges=[]
        binding=None
        try:
            for index in cursor.graph.order[cursor._flow.completed:]:
                operation=cursor.operations[index]
                if operation.copy:
                    break
                program=operation.program
                ranges.append((program,operation.params,0,len(operation.params[program.domain_parameter])))
            binding=_CpuRangeBinding(ranges)
            status,_,durations=binding.execute()
            completed=len(ranges) if status==0 else len(durations)-1
            for _ in range(completed):
                cursor.complete()
            if status:
                raise RuntimeError(f"native CPU range failed with status {status}; output is invalid")
        finally:
            ranges.clear()
            binding=None


def _execute_work(cursor, device, programs, *, gpu_entries=None):
    """The existing synchronous boundary consumes the same bound operations."""
    if device=="cpu":
        _execute_cpu_work(cursor)
        return
    copies = []
    override_programs = []
    for idx in cursor.graph.order:
        ov = cursor.operations[idx].gpu_override
        if ov is not None:
            override_programs.append(ov[0])
    stage_programs = tuple(dict.fromkeys((*programs, *override_programs))) if override_programs else programs
    def execute(operation):
        if operation.copy:
            source, target = operation.params
            from infernux.compute import _copy_gpu_into
            copies.append(_copy_gpu_into(source, target))
        elif operation.gpu_override is not None:
            from infernux import compute
            ov_kern, ov_params = operation.gpu_override
            compute.launch(ov_kern, ov_params)
        else:
            p.run(operation.program, *operation.params, reverse=operation.reverse,
                  executable=None if gpu_entries is None else gpu_entries[operation.program, operation.reverse])
    with p.stage(device, stage_programs):
        # Offline GPU execution lowers a whole graph into the existing
        # ordered recording path. Recording does not complete consumers.
        for index in cursor.graph.order:
            execute(cursor.operations[index])
    for packet in copies:
        if not packet.completion.done:
            packet.completion.wait()
    # p.stage completed the kernels; copy-only graphs also waited above.
    while cursor.current() is not None:
        cursor.complete()


def _grad_facts(destinations):
    return tuple((destination, destination.grad) for destination in destinations)


def _grads_current(facts):
    return all(destination.grad is gradient for destination, gradient in facts)


def _probe_native_half_gemm(
    device: str,
    batch: int,
    m_rows: int,
    n_cols: int,
    k_dim: int,
    dt_a: str,
    dt_b: str,
    dt_c: str,
    prog_src=None,
) -> bool:
    if device != "gpu":
        return False
    if dt_c != "float32" and (n_cols & 1) != 0:
        return False
    da = _empty((2,), "gpu", dt_a)
    db = _empty((2,), "gpu", dt_b)
    dc = _empty((2,), "gpu", dt_c)
    df = _empty((1,), "gpu", "float32")
    try:
        built = gpu.build_static_tiled_gemm_op(
            da,
            db,
            df,
            dc,
            batch=batch,
            m_rows=m_rows,
            n_cols=n_cols,
            k_dim=k_dim,
            trans_a=False,
            trans_b=True,
            has_bias=False,
            dt_a=dt_a,
            dt_b=dt_b,
            dt_c=dt_c,
            program_source=prog_src,
        )
        return built is not None
    finally:
        p.retire((da, db, dc, df), flush=False)


class _Capture:
    def __init__(self, root, inputs):
        from .amp import get_autocast_dtype, is_autocast_enabled

        self.root = root
        self.device = inputs[0].device
        self.amp_enabled = bool(self.device == "gpu" and is_autocast_enabled("gpu"))
        self.amp_dtype = get_autocast_dtype().name if self.amp_enabled else "float32"
        self.inputs = tuple(_Symbol(value.shape, self.device, self, index, value.requires_grad, value.dtype)
                            for index, value in enumerate(inputs))
        self.layers = []
        self.slots = {id(parameter): index for index, (_, parameter) in enumerate(root._named)}
        self.buffer_slots = {
            id(buf): index for index, (_, buf) in enumerate(getattr(root, "_named_buffers_bound", ()))
        }
        self._data_to_param_slot = {
            id(parameter._data._native) if parameter._data._native is not None else id(parameter._data): index
            for index, (_, parameter) in enumerate(root._named)
        }
        self._materialized_cache = {}
        self.inline_constants = []

    def _ensure_f32(self, sym: _Symbol) -> _Symbol:
        if sym.dtype.name == "float32":
            return sym
        if sym.dtype.is_floating_point:
            return self.cast(sym, "float32")
        return sym

    def _inline_f32_constant(self, arr_f32: np.ndarray) -> _Symbol:
        anchor = self.inputs[0]
        contig = Tensor(np.ascontiguousarray(arr_f32, dtype=np.float32), device=self.device)
        c_idx = len(self.inline_constants)
        self.inline_constants.append(contig._data.view(readonly=True))
        return self._append((anchor,), _Layer("inline_constant", anchor.shape, contig.shape or (1,), options=(c_idx,), dtype="float32"))

    def dequantize_buffer(self, value: Tensor, out_dtype="float32") -> _Symbol:
        target_dt = resolve_dtype(out_dtype)
        cache_key = (value, target_dt.name)
        cached = self._materialized_cache.get(cache_key)
        if cached is not None:
            return cached
        anchor = self.inputs[0]
        bslot = self.buffer_slots[id(value)]
        raw_sym = self._append(
            (anchor,),
            _Layer("buffer", anchor.shape, value.shape or (1,), options=(bslot,), dtype=value._dtype_desc.name),
        )
        codes_f32 = self.cast(raw_sym, "float32")
        spec = value._quant_spec
        if spec is None:
            res = codes_f32 if target_dt.name == "float32" else self.cast(codes_f32, target_dt)
            self._materialized_cache[cache_key] = res
            return res
        scheme = spec.scheme
        scale_arr = np.asarray(spec.scale, dtype=np.float32)
        zp_arr = np.asarray(spec.zero_point, dtype=np.float32) if spec.zero_point is not None else np.zeros((1,), dtype=np.float32)
        has_zp = bool(np.any(zp_arr != 0.0))
        if scheme == "per_tensor" or scale_arr.size == 1:
            s_val = float(scale_arr.reshape(-1)[0])
            zp_val = float(zp_arr.reshape(-1)[0]) if zp_arr.size else 0.0
            deq = self.affine(codes_f32, s_val, -s_val * zp_val)
        elif scheme == "per_channel":
            ndim = max(1, len(value.shape))
            axis = int(spec.axis) % ndim
            b_shape = tuple(value.shape[i] if i == axis else 1 for i in range(ndim))
            cur = codes_f32
            if has_zp:
                zp_sym = self._inline_f32_constant(zp_arr.reshape(b_shape))
                cur = self.binary("subtract", cur, zp_sym)
            scale_sym = self._inline_f32_constant(scale_arr.reshape(b_shape))
            deq = self.binary("multiply", cur, scale_sym)
        else:
            gs = int(spec.group_size)
            total = math.prod(value.shape) if value.shape else 1
            n_groups = max(1, total // gs)
            grouped = self.reshape(codes_f32, (n_groups, gs))
            if has_zp:
                zp_sym = self._inline_f32_constant(zp_arr.reshape(n_groups, 1))
                grouped = self.binary("subtract", grouped, zp_sym)
            scale_sym = self._inline_f32_constant(scale_arr.reshape(n_groups, 1))
            grouped = self.binary("multiply", grouped, scale_sym)
            deq = self.reshape(grouped, value.shape or (1,))
        res = deq if target_dt.name == "float32" else self.cast(deq, target_dt)
        self._materialized_cache[cache_key] = res
        return res

    def materialize(self, value):
        if isinstance(value, _Symbol) and value.capture is self:
            return value
        if isinstance(value, (int, float, np.number)):
            return self.constant(self.inputs[0], float(value), shape=(1,))
        if not isinstance(value, Tensor):
            raise ValueError("cannot materialize non-Tensor into captured graph")
        cached = self._materialized_cache.get(value)
        if cached is not None:
            return cached
        anchor = self.inputs[0]
        if id(value) in self.slots:
            slot = self.slots[id(value)]
            sym = self._append((anchor,), _Layer("parameter", anchor.shape, value.shape or (1,), weight=slot, dtype=value._dtype_desc.name))
            self._materialized_cache[value] = sym
            return sym
        if value._grad_fn is not None and value._grad_fn.name == "transpose" and len(value._grad_fn.inputs) == 1:
            base_sym = self.materialize(value._grad_fn.inputs[0])
            sym = self.transpose(base_sym, -2, -1)
            self._materialized_cache[value] = sym
            return sym
        if not value.is_contiguous() and value.ndim == 2 and value.strides == (1, value.shape[0]) and value._storage_offset == 0:
            key = id(value._data._native) if value._data._native is not None else id(value._data)
            if key in self._data_to_param_slot:
                pslot = self._data_to_param_slot[key]
                _, prm = self.root._named[pslot]
                if prm.shape == (value.shape[1], value.shape[0]):
                    base_sym = self.materialize(prm)
                    sym = self.transpose(base_sym, 0, 1)
                    self._materialized_cache[value] = sym
                    return sym
        if id(value) in self.buffer_slots:
            if value._quant_spec is not None:
                sym = self.dequantize_buffer(value, "float32")
            else:
                bslot = self.buffer_slots[id(value)]
                sym = self._append((anchor,), _Layer("buffer", anchor.shape, value.shape or (1,), options=(bslot,), dtype=value._dtype_desc.name))
            self._materialized_cache[value] = sym
            return sym
        if not value.requires_grad and value._grad_fn is None and value.dtype_info.name in (
            "float32", "int32", "uint32", "float16", "bfloat16"
        ):
            orig_dt = value._dtype_desc
            storage_dtype = orig_dt.name if orig_dt.name in _ARRAY_DTYPE_NAMES else "float32"
            contig = value.to(device=self.device, dtype=storage_dtype)._contiguous_for_op()
            c_idx = len(self.inline_constants)
            self.inline_constants.append(contig._data.view(readonly=True))
            sym = self._append((anchor,), _Layer("inline_constant", anchor.shape, contig.shape or (1,),
                                               options=(c_idx,), dtype=storage_dtype))
            if orig_dt.name != storage_dtype:
                sym = self.cast(sym, orig_dt)
            self._materialized_cache[value] = sym
            return sym
        if value.requires_grad or value._grad_fn is not None:
            raise NotImplementedError(
                "static capture requires differentiable tensors to be inputs or registered parameters; "
                "pass the tensor explicitly or use Module.eager()"
            )
        raise NotImplementedError(
            f"static capture cannot embed a {value.dtype_info.name} tensor constant; "
            "register a buffer or pass the tensor explicitly"
        )

    def _append(self, values, layer):
        if any(not isinstance(value, _Symbol) or value.capture is not self for value in values):
            raise ValueError("a captured operation requires values from its own graph")
        if layer.kind in _TYPED_VALUES:
            if any(value.dtype != values[0].dtype for value in values):
                raise TypeError("shape and copy operations require matching input dtypes")
            layer = replace(layer, dtype=values[0].dtype.name)
        elif layer.kind == "categorical_select":
            if values[0].dtype.is_floating_point and values[0].dtype.name != "float32":
                values = (self._ensure_f32(values[0]), values[1])
            if values[0].dtype.name != "float32" or values[1].dtype.name not in ("int32", "uint32", "int64"):
                raise TypeError("categorical log_prob requires float32 logits and integer actions")
        elif layer.kind == "embedding":
            if values[0].dtype.name not in ("int32", "uint32", "int64"):
                raise TypeError("embedding requires integer token indices")
        elif layer.kind in ("linear", "matmul"):
            if any(not value.dtype.is_floating_point for value in values):
                raise TypeError("matrix operations require floating-point inputs")
        elif layer.kind not in ("cast", "argmax", "random_uniform", "constant", "parameter", "buffer", "inline_constant"):
            if any(not value.dtype.is_floating_point for value in values):
                raise TypeError("floating model operations require float32; convert integer features with .float()")
            if any(value.dtype.name != "float32" for value in values):
                values = tuple(self._ensure_f32(v) for v in values)
        layer = replace(layer, inputs=tuple(value.index for value in values))
        self.layers.append(layer)
        requires_grad = layer.kind not in _STOP_GRADIENT and (any(values[side].requires_grad for side in _gradient_sides(layer))
            or any(self.root._named[slot][1].requires_grad for slot in (layer.weight, layer.bias) if slot is not None))
        output = _Symbol(layer.output_shape, self.device, self, len(self.inputs) + len(self.layers) - 1,
                         requires_grad, layer.dtype)
        return self.detach(output) if requires_grad and not is_grad_enabled() else output

    def inline_definition(self, module, values, definition, constants):
        """Import validated fixed layers into this capture's value and storage domains."""
        parameter_slots = tuple(self.slots[id(parameter)] for _, parameter in module._named)
        constant_base = len(self.inline_constants)
        self.inline_constants.extend(value.view(readonly=True) for value in constants)
        for layer in definition.layers:
            options = layer.options
            if layer.kind == "buffer":
                buffer = module._named_buffers_bound[options[0]][1]
                options = (self.buffer_slots[id(buffer)],)
            elif layer.kind == "inline_constant":
                options = (constant_base + options[0],)
            weight = None if layer.weight is None else parameter_slots[layer.weight]
            bias = None if layer.bias is None else parameter_slots[layer.bias]
            values.append(self._append(tuple(values[index] for index in layer.inputs),
                                       replace(layer, weight=weight, bias=bias, options=options)))
        return _map_result(definition.result, values.__getitem__)

    def cast(self, value, dtype):
        target_dt = _check_options(dtype, self.device)
        if value.dtype == target_dt:
            return value
        # Bridge int64 <-> packed sub-32-bit types through float32 so native Slang casts stay 32-bit word-typed.
        if (value.dtype.name == "int64" and target_dt.name not in _ARRAY_DTYPE_NAMES) or (
            target_dt.name == "int64" and value.dtype.name not in _ARRAY_DTYPE_NAMES
        ):
            mid = self._append((value,), _Layer("cast", value.shape, value.shape, dtype="float32"))
            return self._append((mid,), _Layer("cast", mid.shape, mid.shape, dtype=target_dt.name))
        return self._append((value,), _Layer("cast", value.shape, value.shape, dtype=target_dt.name))

    def categorical_select(self, logits, second):
        logits = self._ensure_f32(logits)
        shape = np.broadcast_shapes(logits.shape[:-1], second.shape)
        logits = self._expand(logits, shape + (logits.shape[-1],))
        second = self._expand(second, shape)
        return self._append((logits, second), _Layer("categorical_select", logits.shape, shape))

    def categorical_entropy(self, params, from_probs):
        params = self._ensure_f32(params)
        return self._append((params,), _Layer("categorical_entropy", params.shape, params.shape[:-1], options=(from_probs,)))

    def random_uniform(self, shape):
        # This is a shape-domain anchor, like constant(), not a numerical read.
        anchor = self.inputs[0]
        return self._append((anchor,), _Layer("random_uniform", anchor.shape, shape))

    def categorical_sample(self, probs, sample_shape):
        probs = self._ensure_f32(probs)
        shape = sample_shape + probs.shape[:-1]
        uniform = self.random_uniform(shape)
        return self._append((probs, uniform), _Layer("categorical_sample", probs.shape, shape, dtype="int64"))

    def argmax(self, value, dim, keepdim):
        if value.dtype.name not in _ARRAY_DTYPE_NAMES:
            value = self.cast(value, "float32")
        if type(keepdim) is not bool:
            raise TypeError("argmax keepdim must be bool")
        if dim is None:
            result = self.argmax(self.reshape(value, (math.prod(value.shape),)), 0, False)
            return self.reshape(result, (1,) * len(value.shape) if keepdim else ())
        rank = max(1, len(value.shape))
        if type(dim) is not int or not -rank <= dim < rank:
            raise IndexError("argmax axis is outside the input rank")
        if not value.shape:
            return self.reshape(self.argmax(self.reshape(value, (1,)), 0, False), ())
        axis = dim % rank
        shape = value.shape[:axis] + ((1,) if keepdim else ()) + value.shape[axis + 1:]
        return self._append((value,), _Layer("argmax", value.shape, shape, options=(axis, keepdim), dtype="int64"))

    def detach(self, value):
        return self._append((value,), _Layer("detach", value.shape, value.shape))

    def constant(self, value, fill, *, shape=None, dtype=None):
        shape = value.shape if shape is None else tuple(shape)
        dt = (resolve_dtype("float32") if value.dtype.name not in _ARRAY_DTYPE_NAMES else value.dtype) if dtype is None else resolve_dtype(dtype)
        if dt.name not in _ARRAY_DTYPE_NAMES:
            base = self._append((value,), _Layer("constant", value.shape, shape, options=(float(fill),), dtype="float32"))
            return self.cast(base, dt)
        return self._append((value,), _Layer("constant", value.shape, shape, options=(float(fill),), dtype=dt.name))

    def linear(self, module, x):
        if not isinstance(x, _Symbol) or not x.shape or x.shape[-1] != module.in_features:
            raise ValueError("Linear input's last dimension must match in_features")
        if module.weight.shape != (module.out_features, module.in_features):
            raise ValueError("Linear weight must have shape (out_features, in_features)")
        if module.bias is not None and module.bias.shape != (module.out_features,):
            raise ValueError("Linear bias must have shape (out_features,)")
        slots = []
        for parameter in (module.weight, module.bias):
            if parameter is None:
                slots.append(None)
                continue
            slot = self.slots.get(id(parameter))
            if slot is None:
                raise ValueError("a Parameter must belong to the captured model")
            slots.append(slot)
        w_dt = module.weight._dtype_desc.name
        b_dt = None if module.bias is None else module.bias._dtype_desc.name
        x_dt = x.dtype.name
        if self.amp_enabled:
            out_dt = self.amp_dtype
            req_x_dt = self.amp_dtype
        elif x_dt == w_dt and x_dt in ("float16", "bfloat16"):
            out_dt = x_dt
            req_x_dt = x_dt
        elif w_dt in ("float16", "bfloat16") and x_dt == "float32":
            out_dt = "float32"
            req_x_dt = "float32"
        elif x_dt in ("float16", "bfloat16") and w_dt == "float32":
            out_dt = "float32"
            req_x_dt = x_dt
        else:
            out_dt = "float32"
            req_x_dt = "float32"

        if req_x_dt == "float32" and w_dt == "float32" and out_dt == "float32" and b_dt in (None, "float32"):
            x_in = self._ensure_f32(x)
            return self._append((x_in,), _Layer("linear", x_in.shape, (*x_in.shape[:-1], module.out_features), *slots))

        m_rows = math.prod(x.shape[:-1])
        n_cols = module.out_features
        k_dim = module.in_features
        gemm_out_dt = out_dt if (out_dt == "float32" or (n_cols & 1) == 0) else "float32"
        if _probe_native_half_gemm(
            self.device, 1, m_rows, n_cols, k_dim, req_x_dt, w_dt, gemm_out_dt, self.root._program_source
        ):
            x_in = self.cast(x, req_x_dt) if x.dtype.name != req_x_dt else x
            use_direct_bias = slots[1] is not None and b_dt == "float32"
            lin_out = self._append(
                (x_in,),
                _Layer(
                    "linear",
                    x_in.shape,
                    (*x_in.shape[:-1], module.out_features),
                    slots[0],
                    slots[1] if use_direct_bias else None,
                    dtype=gemm_out_dt,
                ),
            )
            if slots[1] is not None and not use_direct_bias:
                b_sym = self._ensure_f32(self.materialize(module.bias))
                lin_out = self.binary("add", self._ensure_f32(lin_out), b_sym)
            return self.cast(lin_out, out_dt) if lin_out.dtype.name != out_dt else lin_out

        # Portable decomposed path via static cast + float32 GEMM/Linear + static cast
        x_use = self.cast(x, req_x_dt) if (self.amp_enabled and x.dtype.name != req_x_dt) else x
        x_f32 = self._ensure_f32(x_use)
        if w_dt == "float32" and b_dt in (None, "float32"):
            out_f32 = self._append((x_f32,), _Layer("linear", x_f32.shape, (*x_f32.shape[:-1], module.out_features), *slots))
        else:
            w_f32 = self._ensure_f32(self.materialize(module.weight))
            out_f32 = self._matmul_f32(x_f32, self.transpose(w_f32, 0, 1))
            if module.bias is not None:
                b_f32 = self._ensure_f32(self.materialize(module.bias))
                out_f32 = self.binary("add", out_f32, b_f32)
        return self.cast(out_f32, out_dt) if out_dt != "float32" else out_f32

    def conv2d(self, module, x):
        if not isinstance(x, _Symbol) or len(x.shape) != 4 or x.shape[1] != module.in_channels:
            raise ValueError("Conv2d requires NCHW with matching input channels")
        if module.padding == "same":
            if module.stride != (1, 1):
                raise ValueError("padding='same' requires unit stride")
            ph, pw = ((k - 1) * d for k, d in zip(module.kernel_size, module.dilation))
            padding = pw // 2, pw - pw // 2, ph // 2, ph - ph // 2
        elif module.padding == "valid":
            padding = (0, 0, 0, 0)
        else:
            ph, pw = module.padding
            padding = pw, pw, ph, ph
        left, right, top, bottom = padding
        kh, kw = module.kernel_size
        sh, sw = module.stride
        dh, dw = module.dilation
        expected_weight = module.out_channels, module.in_channels // module.groups, kh, kw
        if module.weight.shape != expected_weight or (module.bias is not None and module.bias.shape != (module.out_channels,)):
            raise ValueError("Conv2d parameters differ from the declared channels/kernel")
        self._require_f32_convolution(module)
        orig_dt = x.dtype.name
        x_f32 = self._ensure_f32(x)
        oh = (x_f32.shape[2] + top + bottom - (kh - 1) * dh - 1) // sh + 1
        ow = (x_f32.shape[3] + left + right - (kw - 1) * dw - 1) // sw + 1
        shape = x_f32.shape[0], module.out_channels, oh, ow
        conv_opts = (
            (sh, sw, dh, dw, module.groups, top, bottom, left, right)
            if any(padding)
            else (sh, sw, dh, dw, module.groups)
        )
        out = self._append((x_f32,), _Layer("conv2d", x_f32.shape, shape, self.slots[id(module.weight)],
            None if module.bias is None else self.slots[id(module.bias)], options=conv_opts))
        if not self.amp_enabled and orig_dt in ("float16", "bfloat16"):
            return self.cast(out, orig_dt)
        return out

    def pixel_shuffle(self, x, factor):
        if not isinstance(x, _Symbol) or len(x.shape) != 4 or type(factor) is not int or factor <= 0 or x.shape[1] % (factor * factor):
            raise ValueError("PixelShuffle requires NCHW and channels divisible by a positive squared factor")
        orig_dt = x.dtype.name
        x_f32 = self._ensure_f32(x)
        shape = x_f32.shape[0], x_f32.shape[1] // (factor * factor), x_f32.shape[2] * factor, x_f32.shape[3] * factor
        out = self._append((x_f32,), _Layer("pixel_shuffle", x_f32.shape, shape, options=(factor,)))
        return self.cast(out, orig_dt) if orig_dt in ("float16", "bfloat16") else out

    def rms_norm(self, x, weight, norm_size: int, eps: float):
        x_sym = self.materialize(x)
        orig_dt = x_sym.dtype.name
        x_f32 = self._ensure_f32(x_sym)
        if weight.dtype_info.name != "float32":
            return self._mixed_norm(x_f32, weight, None, norm_size, eps, center=False, dtype=orig_dt)
        w_slot = self.slots[id(weight)]
        out = self._append(
            (x_f32,),
            _Layer("rms_norm", x_f32.shape, x_f32.shape, weight=w_slot, options=(int(norm_size), float(eps))),
        )
        if not self.amp_enabled and orig_dt in ("float16", "bfloat16"):
            return self.cast(out, orig_dt)
        return out

    def layer_norm(self, x, weight, bias, norm_size: int, eps: float):
        x_sym = self.materialize(x)
        orig_dt = x_sym.dtype.name
        x_f32 = self._ensure_f32(x_sym)
        if weight.dtype_info.name != "float32" or (bias is not None and bias.dtype_info.name != "float32"):
            return self._mixed_norm(x_f32, weight, bias, norm_size, eps, center=True, dtype=orig_dt)
        w_slot = self.slots[id(weight)]
        b_slot = None if bias is None else self.slots[id(bias)]
        out = self._append(
            (x_f32,),
            _Layer(
                "layer_norm",
                x_f32.shape,
                x_f32.shape,
                weight=w_slot,
                bias=b_slot,
                options=(int(norm_size), float(eps)),
            ),
        )
        if not self.amp_enabled and orig_dt in ("float16", "bfloat16"):
            return self.cast(out, orig_dt)
        return out

    def _mixed_norm(self, x, weight, bias, norm_size, eps, *, center, dtype):
        rows = self.reshape(x, (math.prod(x.shape) // norm_size, norm_size))
        centered = rows - rows.mean(dim=-1, keepdim=True) if center else rows
        mean_square = (centered * centered).mean(dim=-1, keepdim=True)
        scale = self.reshape(self._ensure_f32(self.materialize(weight)), (norm_size,))
        result = centered / (mean_square + eps).sqrt() * scale
        if bias is not None:
            offset = self.reshape(self._ensure_f32(self.materialize(bias)), (norm_size,))
            result = result + offset
        result = self.reshape(result, x.shape)
        target_dtype = self.amp_dtype if self.amp_enabled else dtype
        return self.cast(result, target_dtype) if target_dtype != "float32" else result

    def grid_sample(self, image, grid, mode, padding, align):
        if (not isinstance(image, _Symbol) or not isinstance(grid, _Symbol) or image.capture is not self or grid.capture is not self
                or len(image.shape) != 4 or len(grid.shape) != 4 or image.shape[0] != grid.shape[0] or grid.shape[-1] != 2):
            raise ValueError("grid_sample requires NCHW image and NHW2 coordinates from the same graph")
        orig_dt = image.dtype.name
        image = self._ensure_f32(image)
        grid = self._ensure_f32(grid)
        if padding == "zeros":
            shape = image.shape[:2] + (image.shape[2] + 2, image.shape[3] + 2)
            image = self._append((image,), _Layer("pad2d", image.shape, shape, options=(1, 1, 1, 1)))
        shape = image.shape[:2] + grid.shape[1:3]
        out = self._append((image, grid), _Layer("grid_sample", image.shape, shape, options=(mode, padding, align)))
        if not self.amp_enabled and orig_dt in ("float16", "bfloat16"):
            return self.cast(out, orig_dt)
        return out

    def unary(self, kind, x, dim=None, *, options=()):
        if not isinstance(x, _Symbol):
            raise TypeError("activation requires the captured Tensor")
        orig_dt = x.dtype.name
        x_f32 = self._ensure_f32(x)
        if _UNARY[kind].dimension:
            rank = max(1, len(x_f32.shape))
            dim = (0 if rank in (0, 1, 3) else 1) if dim is None else dim
            if type(dim) is not int or not -rank <= dim < rank:
                raise ValueError("normalization axis is outside the input rank")
            options = (dim % rank,)
        else:
            options = _pointwise_options(kind, options)
        out = self._append((x_f32,), _Layer(kind, x_f32.shape, x_f32.shape, options=options))
        if not self.amp_enabled and orig_dt in ("float16", "bfloat16") and kind not in ("softmax", "log_softmax", "exp", "log"):
            return self.cast(out, orig_dt)
        return out

    def sigmoid(self, x):
        return self.unary("sigmoid", x)

    def affine(self, value, scale, shift):
        orig_dt = value.dtype.name
        v_f32 = self._ensure_f32(value)
        out = self._append((v_f32,), _Layer("affine", v_f32.shape, v_f32.shape, options=(scale, shift)))
        if not self.amp_enabled and orig_dt in ("float16", "bfloat16"):
            return self.cast(out, orig_dt)
        return out

    def reshape(self, value, shape):
        shape = tuple(shape)
        if any(type(v) is not int or v == 0 or v < -1 for v in shape) or shape.count(-1) > 1:
            raise ValueError("reshape requires positive sizes and at most one inferred -1")
        count = math.prod(value.shape)
        if -1 in shape:
            known = -math.prod(shape)
            if count % known:
                raise ValueError("reshape sizes must divide the input element count")
            shape = tuple(count // known if v == -1 else v for v in shape)
        if math.prod(shape) != count:
            raise ValueError("reshape must retain the element count")
        return self._append((value,), _Layer("reshape", value.shape, shape))

    def transpose(self, value, dim0, dim1):
        rank = max(1, len(value.shape))
        if any(type(dim) is not int or not -rank <= dim < rank for dim in (dim0, dim1)):
            raise ValueError("transpose axis is outside the input rank")
        a, b = sorted((dim0 % rank, dim1 % rank))
        if a == b:
            return self.reshape(value, value.shape)
        orig_dt = value.dtype
        if orig_dt.name not in _ARRAY_DTYPE_NAMES:
            value = self.cast(value, "float32")
        shape = list(value.shape)
        shape[a], shape[b] = shape[b], shape[a]
        out = self._append((value,), _Layer("transpose", value.shape, tuple(shape), options=(a, b)))
        return self.cast(out, orig_dt) if orig_dt.name not in _ARRAY_DTYPE_NAMES else out

    def slice(self, value, key):
        keys = key if isinstance(key, tuple) else (key,)
        consumed = sum(item is not None and item is not Ellipsis for item in keys)
        if sum(item is Ellipsis for item in keys) > 1 or consumed > len(value.shape):
            raise IndexError("too many indices for the Tensor")
        missing = len(value.shape) - consumed
        if any(item is Ellipsis for item in keys):
            keys = tuple(part for item in keys for part in ((slice(None),) * missing if item is Ellipsis else (item,)))
        else:
            keys += (slice(None),) * missing
        orig_dt = value.dtype
        needs_cast = False
        axis, shape = 0, []
        for item in keys:
            if item is None:
                shape.append(1)
                continue
            size = value.shape[axis]
            if type(item) is int:
                start = item + size if item < 0 else item
                if not 0 <= start < size:
                    raise IndexError("Tensor index is outside its axis")
                count, step = 1, 1
            elif isinstance(item, slice):
                start, stop, step = item.indices(size)
                if step <= 0:
                    raise ValueError("Tensor slices require a positive step")
                count = len(range(start, stop, step))
                if not count:
                    raise ValueError("empty Tensor slices are unsupported")
                shape.append(count)
            else:
                raise TypeError("static Tensor indices must be integers, slices, None or ellipsis")
            if start != 0 or count != size or step != 1:
                if orig_dt.name not in _ARRAY_DTYPE_NAMES and not needs_cast:
                    value = self.cast(value, "float32")
                    needs_cast = True
                sampled = value.shape[:axis] + (count,) + value.shape[axis + 1:]
                value = self._append((value,), _Layer("slice", value.shape, sampled, options=(axis, start, step)))
            axis += 1
        res = self.reshape(value, tuple(shape))
        return self.cast(res, orig_dt) if needs_cast else res

    def resample(self, value, size, mode, align):
        orig_dt = value.dtype
        value = self._ensure_f32(value)
        for axis, count in zip((2, 3), size):
            if count != value.shape[axis]:
                shape = value.shape[:axis] + (count,) + value.shape[axis + 1:]
                value = self._append((value,), _Layer("resample", value.shape, shape, options=(axis, mode, align)))
        res = self.reshape(value, value.shape)
        if not self.amp_enabled and orig_dt.name in ("float16", "bfloat16"):
            return self.cast(res, orig_dt)
        return res

    def reduce(self, value, dim, keepdim, average):
        value = self._ensure_f32(value)
        rank = len(value.shape)
        axes = tuple(range(rank)) if dim is None else ((dim,) if type(dim) is int else tuple(dim))
        if not axes:
            axes = tuple(range(rank))  # Torch's empty dimension list also reduces all axes.
        if type(keepdim) is not bool or any(type(v) is not int or not -max(1, rank) <= v < max(1, rank) for v in axes):
            raise ValueError("sum/mean requires valid axes and a boolean keepdim")
        axes = tuple(v % max(1, rank) for v in axes)
        if len(set(axes)) != len(axes):
            raise ValueError("reduction axes must be unique")
        if rank == 0 or not axes:
            return self.reshape(value, value.shape)
        count = math.prod(value.shape[axis] for axis in axes)
        for axis in sorted(axes, reverse=True):
            shape = value.shape[:axis] + ((1,) if keepdim else ()) + value.shape[axis + 1:]
            value = self._append((value,), _Layer("sum", value.shape, shape, options=(axis, keepdim)))
        return self.affine(value, 1. / count, 0.) if average else value

    def _expand(self, value, shape):
        orig_dt = value.dtype
        padded = (1,) * (len(shape) - len(value.shape)) + value.shape
        needs_expand = any(padded[axis] != size for axis, size in enumerate(shape))
        if needs_expand and orig_dt.name not in _ARRAY_DTYPE_NAMES:
            value = self.cast(value, "float32")
        for axis, size in enumerate(shape):
            if padded[axis] != size:
                expanded = padded[:axis] + (size,) + padded[axis + 1:]
                value = self._append((value,), _Layer("expand", value.shape, expanded, options=(axis,)))
                padded = expanded
        res = self.reshape(value, shape) if value.shape != shape else value
        return self.cast(res, orig_dt) if (needs_expand and orig_dt.name not in _ARRAY_DTYPE_NAMES) else res

    def binary(self, kind, left, right):
        if not isinstance(left, _Symbol):
            left = self.materialize(left)
        if isinstance(right, (int, float, np.number)):
            if kind in ("minimum", "maximum"):
                raise TypeError("minimum/maximum require two Tensor operands")
            value = float(right)
            scale, shift = {"add": (1., value), "subtract": (1., -value),
                            "multiply": (value, 0.)}.get(kind, (None, None))
            if kind == "divide":
                scale, shift = 1. / value, 0.
            return self.affine(left, scale, shift)
        if not isinstance(right, _Symbol) or right.capture is not self:
            if isinstance(right, Tensor):
                right = self.materialize(right)
            else:
                raise ValueError("captured arithmetic requires values from one graph or a scalar constant")
        orig_dt = left.dtype.name if left.dtype == right.dtype else "float32"
        left = self._ensure_f32(left)
        right = self._ensure_f32(right)
        if not left.shape:
            left = self.reshape(left, (1,))
        if not right.shape:
            right = self.reshape(right, (1,))
        shape = np.broadcast_shapes(left.shape, right.shape)
        left, right = self._expand(left, shape), self._expand(right, shape)
        out = self._append((left, right), _Layer(kind, shape, shape))
        if not self.amp_enabled and orig_dt in ("float16", "bfloat16"):
            return self.cast(out, orig_dt)
        return out

    def _matmul_f32(self, a_sym: _Symbol, b_sym: _Symbol) -> _Symbol:
        a_sym = self._ensure_f32(a_sym)
        b_sym = self._ensure_f32(b_sym)
        squeeze_a = len(a_sym.shape) == 1
        squeeze_b = len(b_sym.shape) == 1
        if squeeze_a and squeeze_b:
            prod = self.binary("multiply", a_sym, b_sym)
            return self.reduce(prod, 0, False, False)
        if squeeze_a:
            a_sym = self.reshape(a_sym, (1, a_sym.shape[0]))
        if squeeze_b:
            b_sym = self.reshape(b_sym, (*b_sym.shape, 1))
        M, K = a_sym.shape[-2], a_sym.shape[-1]
        Kb, N = b_sym.shape[-2], b_sym.shape[-1]
        if K != Kb:
            raise ValueError(f"captured matmul inner dimensions mismatch: {K} vs {Kb}")
        out_bshape = tuple(np.broadcast_shapes(a_sym.shape[:-2], b_sym.shape[:-2]))
        B_flat = max(1, math.prod(out_bshape)) if out_bshape else 1
        if a_sym.shape[:-2] != out_bshape and out_bshape:
            a_sym = self._expand(a_sym, (*out_bshape, M, K))
        if b_sym.shape[:-2] != out_bshape and out_bshape:
            b_sym = self._expand(b_sym, (*out_bshape, K, N))
        a_shape = (B_flat, M, K)
        b_shape = (B_flat, K, N)
        a_3d = a_sym if a_sym.shape == a_shape else self.reshape(a_sym, a_shape)
        b_3d = b_sym if b_sym.shape == b_shape else self.reshape(b_sym, b_shape)
        sa = M * K if B_flat > 1 else 0
        sb = K * N if B_flat > 1 else 0
        c_3d = self._append((a_3d, b_3d), _Layer("matmul", (B_flat, M, K), (B_flat, M, N), options=(sa, sb)))
        out_shape = (*out_bshape, M, N)
        res = self.reshape(c_3d, out_shape) if c_3d.shape != out_shape else c_3d
        if squeeze_a:
            res = self.reshape(res, (*out_bshape, N))
        if squeeze_b:
            res = self.reshape(res, (*out_bshape, M))
        return res

    def matmul(self, a, b):
        a_sym = self.materialize(a)
        b_sym = self.materialize(b)
        squeeze_a = len(a_sym.shape) == 1
        squeeze_b = len(b_sym.shape) == 1
        if squeeze_a and squeeze_b:
            prod = self.binary("multiply", a_sym, b_sym)
            return self.reduce(prod, 0, False, False)
        if self.amp_enabled:
            target_dt = self.amp_dtype
            req_a_dt = self.amp_dtype
            req_b_dt = self.amp_dtype
        elif a_sym.dtype == b_sym.dtype and a_sym.dtype.name in ("float16", "bfloat16"):
            target_dt = a_sym.dtype.name
            req_a_dt = a_sym.dtype.name
            req_b_dt = b_sym.dtype.name
        else:
            target_dt = "float32"
            req_a_dt = a_sym.dtype.name if a_sym.dtype.name in ("float32", "float16", "bfloat16") else "float32"
            req_b_dt = b_sym.dtype.name if b_sym.dtype.name in ("float32", "float16", "bfloat16") else "float32"

        if (req_a_dt, req_b_dt, target_dt) == ("float32", "float32", "float32"):
            return self._matmul_f32(a_sym, b_sym)

        a_w = self.reshape(a_sym, (1, a_sym.shape[0])) if squeeze_a else a_sym
        b_w = self.reshape(b_sym, (*b_sym.shape, 1)) if squeeze_b else b_sym
        M, K = a_w.shape[-2], a_w.shape[-1]
        Kb, N = b_w.shape[-2], b_w.shape[-1]
        if K != Kb:
            raise ValueError(f"captured matmul inner dimensions mismatch: {K} vs {Kb}")
        out_bshape = tuple(np.broadcast_shapes(a_w.shape[:-2], b_w.shape[:-2]))
        B_flat = max(1, math.prod(out_bshape)) if out_bshape else 1
        gemm_out_dt = target_dt if (target_dt == "float32" or (N & 1) == 0) else "float32"
        if _probe_native_half_gemm(
            self.device, B_flat, M, N, K, req_a_dt, req_b_dt, gemm_out_dt, self.root._program_source
        ):
            a_c = self.cast(a_w, req_a_dt) if a_w.dtype.name != req_a_dt else a_w
            b_c = self.cast(b_w, req_b_dt) if b_w.dtype.name != req_b_dt else b_w
            if a_c.shape[:-2] != out_bshape and out_bshape:
                a_c = self._expand(a_c, (*out_bshape, M, K))
            if b_c.shape[:-2] != out_bshape and out_bshape:
                b_c = self._expand(b_c, (*out_bshape, K, N))
            a_3d = self.reshape(a_c, (B_flat, M, K))
            b_3d = self.reshape(b_c, (B_flat, K, N))
            sa = M * K if B_flat > 1 else 0
            sb = K * N if B_flat > 1 else 0
            c_3d = self._append(
                (a_3d, b_3d),
                _Layer("matmul", (B_flat, M, K), (B_flat, M, N), options=(sa, sb), dtype=gemm_out_dt),
            )
            out_shape = (*out_bshape, M, N)
            res = self.reshape(c_3d, out_shape) if c_3d.shape != out_shape else c_3d
            if squeeze_a:
                res = self.reshape(res, (*out_bshape, N))
            if squeeze_b:
                res = self.reshape(res, (*out_bshape, M))
            return self.cast(res, target_dt) if res.dtype.name != target_dt else res

        a_use = self.cast(a_sym, req_a_dt) if (self.amp_enabled and a_sym.dtype.name != req_a_dt) else a_sym
        b_use = self.cast(b_sym, req_b_dt) if (self.amp_enabled and b_sym.dtype.name != req_b_dt) else b_sym
        out_f32 = self._matmul_f32(a_use, b_use)
        return self.cast(out_f32, target_dt) if target_dt != "float32" else out_f32

    def dropout(self, x, p: float):
        if p <= 0.0:
            return x
        if p >= 1.0:
            return self.binary("multiply", x, 0.0)
        u = self.random_uniform(x.shape)
        mask = self._append((u,), _Layer("dropout_mask", u.shape, u.shape, options=(1.0 - float(p),)))
        return self.binary("multiply", x, mask)

    def embedding(self, indices, weight, padding_idx=None):
        idx_sym = self.materialize(indices)
        slot = self.slots.get(id(weight))
        if slot is None or weight.ndim != 2 or weight.dtype_info.name != "float32":
            raise NotImplementedError("static embedding requires a registered float32 matrix parameter")
        if self.device == "cpu" and weight.shape[0] > 2048:
            raise NotImplementedError("large CPU embeddings require eager execution")
        out_shape = (*idx_sym.shape, weight.shape[1])
        pad = -1 if padding_idx is None else int(padding_idx)
        # Older exported graphs store only padding and reference their original kernels.
        return self._append((idx_sym,), _Layer("embedding", idx_sym.shape, out_shape, weight=slot, options=(pad, "scatter")))

    def pool2d(self, kind, x, kernel_size, stride=None, padding=0):
        x_sym = self.materialize(x)
        orig_dt = x_sym.dtype.name
        x_f32 = self._ensure_f32(x_sym)
        kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
        sh, sw = (kh, kw) if stride is None else ((stride, stride) if isinstance(stride, int) else tuple(stride))
        ph, pw = (padding, padding) if isinstance(padding, int) else tuple(padding)
        B, C, IH, IW = x_f32.shape
        oh = (IH + 2 * ph - kh) // sh + 1
        ow = (IW + 2 * pw - kw) // sw + 1
        out = self._append((x_f32,), _Layer(kind, x_f32.shape, (B, C, oh, ow), options=(kh, kw, sh, sw, ph, pw)))
        if not self.amp_enabled and orig_dt in ("float16", "bfloat16"):
            return self.cast(out, orig_dt)
        return out

    def adaptive_avg_pool2d(self, x, output_size):
        x_sym = self.materialize(x)
        orig_dt = x_sym.dtype.name
        x_f32 = self._ensure_f32(x_sym)
        oh, ow = (output_size, output_size) if isinstance(output_size, int) else tuple(output_size)
        if (oh, ow) == (1, 1):
            out = self.reduce(x_f32, (2, 3), True, True)
        else:
            B, C, _, _ = x_f32.shape
            out = self._append((x_f32,), _Layer("adaptive_avg_pool2d", x_f32.shape, (B, C, oh, ow)))
        if not self.amp_enabled and orig_dt in ("float16", "bfloat16"):
            return self.cast(out, orig_dt)
        return out

    @staticmethod
    def _require_f32_convolution(module):
        if module.weight.dtype_info.name != "float32" or (
            module.bias is not None and module.bias.dtype_info.name != "float32"
        ):
            raise NotImplementedError("static convolution requires float32 parameters")

    def conv3d(self, module, x):
        self._require_f32_convolution(module)
        x_sym = self.materialize(x)
        orig_dt = x_sym.dtype.name
        x_f32 = self._ensure_f32(x_sym)
        if module.padding == "same":
            pd, ph, pw = (((k - 1) * d) // 2 for k, d in zip(module.kernel_size, module.dilation))
        elif module.padding == "valid":
            pd = ph = pw = 0
        else:
            pd, ph, pw = module.padding
        kd, kh, kw = module.kernel_size
        sd, sh, sw = module.stride
        dd, dh, dw = module.dilation
        B, _, ID, IH, IW = x_f32.shape
        od = (ID + 2 * pd - (kd - 1) * dd - 1) // sd + 1
        oh = (IH + 2 * ph - (kh - 1) * dh - 1) // sh + 1
        ow = (IW + 2 * pw - (kw - 1) * dw - 1) // sw + 1
        opts = (sd, sh, sw, dd, dh, dw, module.groups, pd, ph, pw)
        out = self._append(
            (x_f32,),
            _Layer(
                "conv3d",
                x_f32.shape,
                (B, module.out_channels, od, oh, ow),
                self.slots[id(module.weight)],
                None if module.bias is None else self.slots[id(module.bias)],
                options=opts,
            ),
        )
        if not self.amp_enabled and orig_dt in ("float16", "bfloat16"):
            return self.cast(out, orig_dt)
        return out

    def conv_transpose2d(self, module, x):
        self._require_f32_convolution(module)
        x_sym = self.materialize(x)
        orig_dt = x_sym.dtype.name
        x_f32 = self._ensure_f32(x_sym)
        kh, kw = module.kernel_size
        sh, sw = module.stride
        ph, pw = module.padding
        oph, opw = module.output_padding
        dh, dw = module.dilation
        B, _, IH, IW = x_f32.shape
        oh = (IH - 1) * sh - 2 * ph + dh * (kh - 1) + oph + 1
        ow = (IW - 1) * sw - 2 * pw + dw * (kw - 1) + opw + 1
        opts = (sh, sw, dh, dw, module.groups, ph, pw, oph, opw)
        out = self._append(
            (x_f32,),
            _Layer(
                "conv_transpose2d",
                x_f32.shape,
                (B, module.out_channels, oh, ow),
                self.slots[id(module.weight)],
                None if module.bias is None else self.slots[id(module.bias)],
                options=opts,
            ),
        )
        if not self.amp_enabled and orig_dt in ("float16", "bfloat16"):
            return self.cast(out, orig_dt)
        return out

    def add(self, left, right):
        return self.binary("add", left, right)

    def cat(self, values, dim):
        values = tuple(self.materialize(v) if isinstance(v, Tensor) else v for v in values)
        if not values or any(not isinstance(v, _Symbol) or v.capture is not self for v in values):
            raise ValueError("cat requires nonempty values from one captured graph")
        rank = len(values[0].shape)
        if type(dim) is not int or not -rank <= dim < rank:
            raise ValueError("cat axis is outside the input rank")
        orig_dt = values[0].dtype
        needs_cast = orig_dt.name not in _ARRAY_DTYPE_NAMES and len(values) > 1
        if needs_cast:
            values = tuple(self.cast(v, "float32") for v in values)
        axis, left = dim % rank, values[0]
        if len(values) == 1:
            return self.reshape(left, left.shape)
        for right in values[1:]:
            if len(right.shape) != rank or any(a != b for i, (a, b) in enumerate(zip(left.shape, right.shape)) if i != axis):
                raise ValueError("cat requires matching sizes outside the concatenation axis")
            shape = left.shape[:axis] + (left.shape[axis] + right.shape[axis],) + left.shape[axis + 1:]
            left = self._append((left, right), _Layer("cat", left.shape, shape, options=(axis,)))
        return self.cast(left, orig_dt) if needs_cast else left

    def finish(self, output):
        count = len(self.inputs)
        input_results = {}

        def graph_value(value):
            if not isinstance(value, _Symbol) or value.capture is not self:
                raise ValueError("forward must return graph values from this model")
            if value.index < count:
                if value.index not in input_results:
                    input_results[value.index] = self.reshape(value, value.shape).index
                return input_results[value.index]
            return value.index

        result = _map_result(output, graph_value)
        if not _result_values(result):
            raise ValueError("forward must return at least one graph value")
        needed = set(_result_values(result))
        for index in reversed(range(len(self.layers))):
            if index + count in needed:
                needed.update(self.layers[index].inputs)
        remap, layers = {index: index for index in range(count)}, []
        for index, layer in enumerate(self.layers):
            if index + count in needed:
                layers.append(replace(layer, inputs=tuple(remap[value] for value in layer.inputs)))
                remap[index + count] = count + len(layers) - 1
        return tuple(layers), _map_result(result, remap.__getitem__), tuple(self.inline_constants)


@dataclass(frozen=True)
class _ResultSpec:
    index: int
    shape: tuple
    dtype: str
    backward_values: frozenset
    grad_parameters: tuple
    input_grad: bool
    requires_grad: bool

    @property
    def nbytes(self):
        return _storage_bytes(self.shape, self.dtype)


@dataclass(frozen=True)
class _Cotangent:
    output_index: int | None
    target: Tensor | None = None
    objective: str | _CrossEntropy = "mse"
    seed: Buffer | None = None
    multiplier: Buffer | None = None


class Plan:
    @classmethod
    def capture(cls, entry, inputs, *, binding_precompiled=False, _call_spec=None):
        root = entry._bind()
        if entry._has_eager_submodules(device=inputs[0].device):
            raise NotImplementedError("static Plan is unavailable for a module that requires eager execution")
        _check_options(None, inputs[0].device, allow_automatic_recording=binding_precompiled)
        buf_state = getattr(root, "_buffer_state", ())
        _check_storage((*(x._data for x in inputs), *root._state, *buf_state))
        if any(parameter.device != inputs[0].device for _, parameter in root._named):
            raise ValueError("model parameters and input must use the same device")
        if _call_spec is None:
            definition, inline_constants = entry._capture_definition_with_constants(inputs)
        else:
            definition, inline_constants = entry._capture_definition_with_constants(inputs, _call_spec=_call_spec)
        return cls(entry, inputs, definition, inline_constants=inline_constants, _call_spec=_call_spec)

    def __init__(self, entry, inputs, definition, *, inline_constants=(), _call_spec=None):
        root = entry._bind()
        self.entry, self.key = entry, entry._plan_key(inputs, _call_spec=_call_spec)
        self.root, self.inputs = root, definition.inputs
        self.inline_constants = tuple(inline_constants)
        self.input_count = len(inputs)
        self.input_grad = any(spec.requires_grad for spec in self.inputs)
        self.device = inputs[0].device
        programs = root._program_source
        self._specialized_gpu = self.device == "gpu" and (programs is None or programs.specialized_plan)
        self.definition = definition
        self.used_buffers = {layer.options[0] for layer in definition.layers if layer.kind == "buffer"}
        # Portable structure is cold metadata. Online persistence only encodes
        # current SGD/gradient facts, rather than traversing this graph again.
        self.definition_bytes = json.dumps(asdict(definition), ensure_ascii=False, allow_nan=False,
                                          separators=(",", ":")).encode("utf-8")
        self.service_identity = hashlib.sha256(self.definition_bytes).hexdigest()
        self.layers = layers = definition.layers
        self._layer_input_shapes = tuple(
            tuple(self._value_shape(i) for i in layer.inputs) for layer in layers
        )
        self._has_authored_slang = any(layer.kind == "slang_unary" for layer in layers)
        # Forward values are SSA slots: inputs/parameters are read-only and
        # every activation has its own allocation. Compile dependency/lifetime
        # structure once; binding another invocation need not rediscover it
        # from physical addresses.
        self.forward_graph = Dataflow(tuple(Access(frozenset(layer.inputs), frozenset((index + self.input_count,)))
                                            for index, layer in enumerate(layers)),
                                      initialized=range(self.input_count))
        self.result = definition.result
        self.random_layers = tuple((index, math.prod(layer.output_shape)) for index, layer in enumerate(layers)
                                   if layer.kind == "random_uniform")
        self.activation_bytes = sum(_storage_bytes(layer.output_shape, layer.dtype) for layer in layers)
        self.result_specs = {}
        for result in dict.fromkeys(_result_values(self.result)):
            layer = layers[result - self.input_count]
            backward = frozenset(definition.backward_values(result))
            parameters = {slot for index, op in enumerate(layers)
                          if index + self.input_count in backward and op.kind in _PARAMETER_OPS
                          for slot in (op.weight, op.bias) if slot is not None}
            grads = tuple(index in parameters and parameter.requires_grad
                          for index, (_, parameter) in enumerate(root._named))
            is_float_out = layer.dtype in ("float32", "float16", "bfloat16")
            input_grad = is_float_out and any(
                spec.requires_grad and index in backward for index, spec in enumerate(self.inputs))
            requires_grad = input_grad or (is_float_out and any(grads))
            self.result_specs[result] = _ResultSpec(result, layer.output_shape, layer.dtype, backward, grads,
                                                    input_grad, requires_grad)
        self.backward_values = frozenset().union(*(spec.backward_values for spec in self.result_specs.values()
                                                   if spec.requires_grad))
        self.programs, self.operations = (), []
        self._inner_domains = {}
        self._gpu_fwd_static: dict[int, tuple] = {}
        self._gpu_bwd_static: dict[tuple, tuple] = {}
        self._non_retained_layer_indices: frozenset[int] = frozenset()
        self._training_arena_plan = None
        outputs = []
        values = [x._data for x in inputs]
        buf_state = getattr(root, "_buffer_state", ())
        try:
            for layer_idx, layer in enumerate(layers):
                sample = values[layer.inputs[0]]
                output = _empty(layer.output_shape, self.device, layer.dtype)
                outputs.append(output)
                if self._specialized_gpu:
                    promoted = self._prepare_static_gpu_forward_layer(layer_idx, layer, values, root._state, output)
                    if promoted is not None:
                        self.operations.append((promoted,))
                        values.append(output)
                        continue
                if layer.kind in _PARAMETER_OPS:
                    facts = _parameter_facts(layer, definition.parameters)
                    if layer.bias is None and layer.kind not in ("parameter", "embedding"):
                        facts["_HAS_BIAS"] = 0
                    args = _parameter_forward_args(layer, sample, root._state, output)
                    self.operations.append((self._prepare(_PARAMETER_OPS[layer.kind][0], args, **facts),))
                elif layer.kind == "add":
                    self.operations.append((self._prepare(p.add, (sample, values[layer.inputs[1]], output)),))
                elif layer.kind == "buffer":
                    self.operations.append((self._prepare(p.copy_values, (buf_state[layer.options[0]], output)),))
                elif layer.kind == "inline_constant":
                    self.operations.append((self._prepare(p.copy_values, (self.inline_constants[layer.options[0]], output)),))
                elif layer.kind == "cast" and self.device == "cpu" and (
                    self._value_dtype(layer.inputs[0]) not in _ARRAY_DTYPE_NAMES or layer.dtype not in _ARRAY_DTYPE_NAMES
                ):
                    src_dt = self._value_dtype(layer.inputs[0])
                    if src_dt not in _CPU_PACKED_UNPACK_FNS or layer.dtype != "float32":
                        raise RuntimeError(f"unsupported CPU static cast from {src_dt} to {layer.dtype}")
                    self.operations.append((
                        self._prepare(_CPU_PACKED_UNPACK_FNS[src_dt], (sample, output), _SRC_CODE=_CAST_DT_CODES[src_dt]),
                    ))
                elif layer.kind in _VALUE_KINDS:
                    function, facts = _value_forward(layer)
                    l_inputs = () if layer.kind in ("constant", "random_uniform") else tuple(values[i] for i in layer.inputs)
                    params = (*l_inputs, output, 0, 0, 0, 0) if layer.kind == "random_uniform" else (*l_inputs, output)
                    self.operations.append((self._prepare(function, params, **facts),))
                else:
                    self.operations.append((self._prepare(_UNARY[layer.kind].forward, (sample, output),
                                                         **_unary_facts(layer)),))
                values.append(output)
            self._first_outputs = tuple(outputs) if self.device == "cpu" else None
            if self.device == "gpu":
                p.retire(outputs, flush=False)
            self.operations = tuple(self.operations)
            self._forward_bindings = tuple(self._prepare_forward_binding(i) for i in range(len(self.operations)))
        except BaseException:
            p.retire(outputs, flush=False)
            self.programs, self.operations = (), ()
            self._gpu_fwd_static.clear()
            self._inner_domains.clear()
            raise
        self.loss_programs = {}
        self._aux_programs = {}
        self._tangent_programs = {}
        self.scalar_storage_bytes = (max((4 * (len(program.parameter_kinds)-len(program.array_parameters))
                                         for program in self.programs), default=0) if self.device == "cpu" else 0)
        self.add = self.zero = None
        self.backward_operations = None
        self._gpu_forward_executables = None
        self._native_forward = None
        self._native_forward_train = None
        self._gpu_reverse_programs = ()
        self._forward_scratch = {}
        self._transient_arena = None
        self._forward_scratch_version = None

    def _value_shape(self, val_id: int) -> tuple[int, ...]:
        if val_id < self.input_count:
            return self.inputs[val_id].shape
        return self.layers[val_id - self.input_count].output_shape

    def _value_dtype(self, val_id: int) -> str:
        if val_id < self.input_count:
            return self.inputs[val_id].dtype
        return self.layers[val_id - self.input_count].dtype

    def _require_static_gpu_dispatch(self, index, role, built):
        if built is None:
            reason = ("the baked model is missing the required program recipe"
                      if self.root._program_source is not None else "the selected builder produced no program")
        else:
            kern, _ = built
            if kern._work_access is not None and kern._work_access[1]:
                return built
            reason = "the selected program declares no output bindings"
        layer = self.layers[index]
        raise RuntimeError(f"static GPU layer {index} ({layer.kind}, {layer.output_shape}, {layer.dtype}) {role}: {reason}")

    def _prepare_static_gpu_forward(self, index, built):
        kern, raw_params = self._require_static_gpu_dispatch(index, "forward", built)
        p._prepare_gpu(kern, tuple(raw_params), own_deferred_samples=True)
        if kern not in self.programs:
            self.programs += (kern,)
        return kern, raw_params

    def _prepare_static_gpu_forward_layer(self, layer_idx: int, layer: _Layer, values, state, output):
        from ._gpu_ops import (
            build_static_layer_norm_fwd_op,
            build_static_rms_norm_fwd_op,
            portable_kernel_scope,
        )

        prog_src = self.root._program_source
        sample = values[layer.inputs[0]]

        if layer.kind == "cast":
            src_dt = self._value_dtype(layer.inputs[0])
            if src_dt not in _ARRAY_DTYPE_NAMES or layer.dtype not in _ARRAY_DTYPE_NAMES:
                built = _build_static_cast_op(
                    sample,
                    output,
                    numel=math.prod(layer.output_shape),
                    src_dtype=src_dt,
                    dst_dtype=layer.dtype,
                    program_source=prog_src,
                )
                kern, raw_params = self._prepare_static_gpu_forward(layer_idx, built)
                groups_tail = tuple(raw_params[2:])
                src_idx = layer.inputs[0]
                out_idx = layer_idx + self.input_count
                self._gpu_fwd_static[layer_idx] = (
                    kern,
                    lambda run, s=src_idx, o=out_idx, g=groups_tail: _NativeDispatchParams((run.values[s], run.values[o], *g)),
                )
                return kern
            return None

        with portable_kernel_scope(True):
            if layer.kind == "embedding" and layer.options[1:] == ("scatter",):
                params = _parameter_facts(layer, self.definition.parameters)
                source, weight, dest = layer.inputs[0], layer.weight, layer_idx + self.input_count
                built = gpu.build_static_embedding_op(
                    sample, state[weight], output, tokens=params["_TOKENS"], rows=params["_NUM_EMB"],
                    dim=params["_DIM"], padding=params["_PAD_IDX"], index_dtype=self._value_dtype(source),
                    backward=False, program_source=prog_src,
                )
                kernel, arguments = self._prepare_static_gpu_forward(layer_idx, built)
                groups = arguments[3:]
                def bind(run):
                    return _NativeDispatchParams((run.values[source], run.state[weight], run.values[dest], *groups))
                self._gpu_fwd_static[layer_idx] = kernel, bind
                return kernel
            if layer.kind == "linear":
                dt_a = self._value_dtype(layer.inputs[0])
                dt_b = self.root._named[layer.weight][1]._dtype_desc.name
                m_r = math.prod(layer.input_shape[:-1])
                k_d = layer.input_shape[-1]
                if k_d >= 16 or m_r < 16 or dt_a != "float32" or dt_b != "float32" or layer.dtype != "float32":
                    w_b = state[layer.weight]
                    b_b = w_b if layer.bias is None else state[layer.bias]
                    built = gpu.build_static_tiled_gemm_op(
                        sample,
                        w_b,
                        b_b,
                        output,
                        batch=1,
                        m_rows=m_r,
                        n_cols=layer.output_shape[-1],
                        k_dim=k_d,
                        trans_a=False,
                        trans_b=True,
                        has_bias=(layer.bias is not None),
                        act_code=0,
                        dt_a=dt_a,
                        dt_b=dt_b,
                        dt_c=layer.dtype,
                        program_source=prog_src,
                    )
                    kern, raw_params = self._prepare_static_gpu_forward(layer_idx, built)
                    has_b = layer.bias is not None
                    groups_tail = tuple(raw_params[(4 if has_b else 3):])
                    s_i, w_i, b_i, o_i = layer.inputs[0], layer.weight, layer.bias, layer_idx + self.input_count
                    if has_b:
                        fn_p = lambda run, s=s_i, w=w_i, b=b_i, o=o_i, g=groups_tail: _NativeDispatchParams(
                            (run.values[s], run.state[w], run.state[b], run.values[o], *g)
                        )
                    else:
                        fn_p = lambda run, s=s_i, w=w_i, o=o_i, g=groups_tail: _NativeDispatchParams(
                            (run.values[s], run.state[w], run.values[o], *g)
                        )
                    self._gpu_fwd_static[layer_idx] = (kern, fn_p)
                    return kern
            elif layer.kind == "matmul":
                dt_a = self._value_dtype(layer.inputs[0])
                dt_b = self._value_dtype(layer.inputs[1])
                B_batch, M_rows, K_dim = layer.input_shape
                N_cols = layer.output_shape[-1]
                sa, sb = layer.options
                if K_dim >= 16 or M_rows < 16 or dt_a != "float32" or dt_b != "float32" or layer.dtype != "float32":
                    b_in = values[layer.inputs[1]]
                    built = gpu.build_static_tiled_gemm_op(
                        sample,
                        b_in,
                        sample,
                        output,
                        batch=B_batch,
                        m_rows=M_rows,
                        n_cols=N_cols,
                        k_dim=K_dim,
                        trans_a=False,
                        trans_b=False,
                        has_bias=False,
                        stride_a_b=sa,
                        stride_b_b=sb,
                        dt_a=dt_a,
                        dt_b=dt_b,
                        dt_c=layer.dtype,
                        program_source=prog_src,
                    )
                    kern, raw_params = self._prepare_static_gpu_forward(layer_idx, built)
                    groups_tail = tuple(raw_params[3:])
                    i0, i1, o_i = layer.inputs[0], layer.inputs[1], layer_idx + self.input_count
                    self._gpu_fwd_static[layer_idx] = (
                        kern,
                        lambda run, a=i0, b=i1, o=o_i, g=groups_tail: _NativeDispatchParams(
                            (run.values[a], run.values[b], run.values[o], *g)
                        ),
                    )
                    return kern
            elif layer.kind in ("conv2d", "conv3d") and layer.dtype == "float32":
                w_b = state[layer.weight]
                b_b = w_b if layer.bias is None else state[layer.bias]
                w_shp = self.definition.parameters[layer.weight].shape
                built = gpu.build_static_conv_fwd_op(
                    sample,
                    w_b,
                    b_b,
                    output,
                    in_shape=layer.input_shape,
                    weight_shape=w_shp,
                    out_shape=layer.output_shape,
                    options=layer.options,
                    has_bias=(layer.bias is not None),
                    act_code=0,
                    program_source=prog_src,
                )
                kern, raw_params = self._prepare_static_gpu_forward(layer_idx, built)
                n_bufs = sum(1 for item in raw_params if isinstance(item, Buffer))
                groups_tail = tuple(raw_params[n_bufs:])
                s_i, w_i, b_i, o_i = layer.inputs[0], layer.weight, layer.bias, layer_idx + self.input_count
                if n_bufs == 4:
                    fn_p = lambda run, s=s_i, w=w_i, b=b_i, o=o_i, g=groups_tail: _NativeDispatchParams(
                        (run.values[s], run.state[w], run.state[w] if b is None else run.state[b], run.values[o], *g)
                    )
                else:
                    fn_p = lambda run, s=s_i, w=w_i, o=o_i, g=groups_tail: _NativeDispatchParams(
                        (run.values[s], run.state[w], run.values[o], *g)
                    )
                self._gpu_fwd_static[layer_idx] = (kern, fn_p)
                return kern
            elif layer.kind == "rms_norm":
                norm_sz, eps_v = layer.options
                rows_n = max(1, math.prod(layer.input_shape) // norm_sz)
                built = build_static_rms_norm_fwd_op(
                    sample,
                    state[layer.weight],
                    output,
                    rows=rows_n,
                    norm_size=norm_sz,
                    eps=eps_v,
                    program_source=prog_src,
                )
                kern, raw_params = self._prepare_static_gpu_forward(layer_idx, built)
                groups_tail = tuple(raw_params[3:])
                s_i, w_i, o_i = layer.inputs[0], layer.weight, layer_idx + self.input_count
                self._gpu_fwd_static[layer_idx] = (
                    kern,
                    lambda run, s=s_i, w=w_i, o=o_i, g=groups_tail: _NativeDispatchParams(
                        (run.values[s], run.state[w], run.values[o], *g)
                    ),
                )
                return kern
            elif layer.kind == "layer_norm":
                norm_sz, eps_v = layer.options
                rows_n = max(1, math.prod(layer.input_shape) // norm_sz)
                w_b = state[layer.weight]
                b_b = w_b if layer.bias is None else state[layer.bias]
                built = build_static_layer_norm_fwd_op(
                    sample,
                    w_b,
                    b_b,
                    output,
                    rows=rows_n,
                    norm_size=norm_sz,
                    has_bias=(layer.bias is not None),
                    eps=eps_v,
                    program_source=prog_src,
                )
                kern, raw_params = self._prepare_static_gpu_forward(layer_idx, built)
                has_b = layer.bias is not None
                groups_tail = tuple(raw_params[(4 if has_b else 3):])
                s_i, w_i, b_i, o_i = layer.inputs[0], layer.weight, layer.bias, layer_idx + self.input_count
                if has_b:
                    fn_p = lambda run, s=s_i, w=w_i, b=b_i, o=o_i, g=groups_tail: _NativeDispatchParams(
                        (run.values[s], run.state[w], run.state[b], run.values[o], *g)
                    )
                else:
                    fn_p = lambda run, s=s_i, w=w_i, o=o_i, g=groups_tail: _NativeDispatchParams(
                        (run.values[s], run.state[w], run.values[o], *g)
                    )
                self._gpu_fwd_static[layer_idx] = (kern, fn_p)
                return kern
            elif layer.kind in ("softmax", "log_softmax") and layer.dtype == "float32":
                rows_sm, cols_sm, stride = _softmax_geometry(layer)
                built = gpu.build_static_softmax_fwd_op(
                    sample,
                    output,
                    rows=rows_sm,
                    cols=cols_sm,
                    log_mode=(layer.kind == "log_softmax"),
                    program_source=prog_src,
                    inner=stride,
                )
                kern, raw_params = self._prepare_static_gpu_forward(layer_idx, built)
                groups_tail = tuple(raw_params[2:])
                s_i, o_i = layer.inputs[0], layer_idx + self.input_count
                self._gpu_fwd_static[layer_idx] = (
                    kern,
                    lambda run, s=s_i, o=o_i, g=groups_tail: _NativeDispatchParams(
                        (run.values[s], run.values[o], *g)
                    ),
                )
                return kern
        return None

    def _compute_saved_for_backward_ids(self, fused_chains: dict[int, tuple] | None = None) -> set[int]:
        """Compute exact value IDs genuinely read by ``_pullback_work`` during training."""
        saved: set[int] = set()
        chains = fused_chains or {}
        covered_steps: set[int] = set()
        for start_step, (fkind, final_step, elided_steps, fpayload) in chains.items():
            covered_steps.add(start_step)
            covered_steps.add(final_step)
            covered_steps.update(elided_steps)
            if (final_step + self.input_count) not in self.backward_values:
                continue
            if fkind == "swiglu":
                gate_id, up_id, _ = fpayload
                saved.add(gate_id)
                saved.add(up_id)
            elif fkind == "flash_sdpa":
                q_id, k_id, v_id = fpayload[:3]
                saved.update((q_id, k_id, v_id, final_step + self.input_count))
            elif fkind in ("linear_epilogue", "conv_epilogue"):
                act_code, _, _ = fpayload
                start_lyr = self.layers[start_step]
                if start_lyr.weight is not None and self.definition.parameters[start_lyr.weight].requires_grad:
                    saved.add(start_lyr.inputs[0])
                if act_code == 1:
                    saved.add(final_step + self.input_count)

        for idx, layer in enumerate(self.layers):
            if idx in covered_steps:
                continue
            val_id = idx + self.input_count
            if val_id not in self.backward_values or layer.kind in _STOP_GRADIENT:
                continue
            if layer.kind in ("add", "cast", "parameter", "buffer", "inline_constant", "constant"):
                continue
            if layer.kind in (
                "affine",
                "reshape",
                "transpose",
                "slice",
                "resample",
                "expand",
                "cat",
                "pad2d",
                "pixel_shuffle",
                "sum",
                "avg_pool2d",
                "adaptive_avg_pool2d",
            ):
                continue
            if layer.kind in ("matmul", "max_pool2d", "grid_sample", "categorical_entropy", *_BINARY):
                saved.update(layer.inputs)
            elif layer.kind == "categorical_select":
                saved.add(layer.inputs[1])
            elif layer.kind in ("linear", "conv2d", "conv3d", "conv_transpose2d"):
                if layer.weight is not None and self.definition.parameters[layer.weight].requires_grad:
                    saved.add(layer.inputs[0])
            elif layer.kind in ("rms_norm", "layer_norm", "embedding"):
                saved.add(layer.inputs[0])
            elif layer.kind in _UNARY:
                spec = _UNARY[layer.kind]
                if self.device == "gpu" and spec.local_ad and (idx, "unary_bwd") not in self._gpu_bwd_static:
                    saved.add(layer.inputs[0])
                    saved.add(val_id)
                elif spec.output_gradient:
                    saved.add(val_id)
                else:
                    saved.add(layer.inputs[0])
            else:
                saved.update(layer.inputs)
        return saved

    def release_scratch(self):
        if self._native_forward is not None:
            self._native_forward.close()
            self._native_forward = None
        if getattr(self, "_native_forward_train", None) is not None:
            self._native_forward_train.close()
            self._native_forward_train = None
        self._non_retained_layer_indices = frozenset()
        self._training_arena_plan = None
        p.retire(self._forward_scratch.values(), flush=False)
        self._forward_scratch.clear()
        if self._transient_arena is not None:
            self._transient_arena.close(flush=False)
            self._transient_arena = None
        self._forward_scratch_version = None

    @property
    def native_blocks(self):
        source = self.root._program_source
        blocks = () if source is None else source.native_blocks
        if self._native_forward is not None:
            blocks = (*blocks, *self._native_forward.storage.storage_blocks.items())
        if getattr(self, "_native_forward_train", None) is not None:
            blocks = (*blocks, *self._native_forward_train.storage.storage_blocks.items())
        return blocks

    def _is_causal_mask_constant(self, const_idx: int, lq: int, lk: int) -> bool:
        cache = getattr(self, "_causal_mask_cache", None)
        if cache is None:
            cache = self._causal_mask_cache = {}
        key = (int(const_idx), int(lq), int(lk))
        if key in cache:
            return cache[key]
        if not (0 <= const_idx < len(self.inline_constants)):
            cache[key] = False
            return False
        buf = self.inline_constants[const_idx]
        if buf.element_count != lq * lk:
            cache[key] = False
            return False
        host_buf = buf.get_data() if buf.device == "gpu" else buf
        try:
            arr = host_buf.numpy(copy=False).reshape(lq, lk)
            shift = lk - lq if lk >= lq else 0
            q_i = np.arange(lq)[:, None] + shift
            k_i = np.arange(lk)[None, :]
            allow = k_i <= q_i
            ok = bool(
                np.all(arr[allow] == 0.0)
                and np.all((arr[~allow] <= -1.0e29) | np.isneginf(arr[~allow]))
            )
        finally:
            if host_buf is not buf:
                host_buf._close(flush=False)
        cache[key] = ok
        return ok

    def _collect_gpu_accelerated_programs(self, *, include_backward: bool = False):
        """Prepare and return all inline Slang GPU kernels used by GpuForward and Plan backward."""
        from ._gpu_forward import GpuForward

        if self.device != "gpu":
            return ()
        if self._gpu_forward_executables is None:
            self._prepare_gpu_forward()
        samples = []
        collected = []
        gf_infer = gf_train = None

        def empty(shape, dtype="float32"):
            buf = _empty(shape, "gpu", dtype)
            samples.append(buf)
            return buf

        try:
            synth_inputs = tuple(
                Tensor._from_buffer(
                    empty(spec.shape, spec.dtype),
                    spec.shape,
                    requires_grad=spec.requires_grad,
                    dtype_desc=resolve_dtype(spec.dtype),
                )
                for spec in self.inputs
            )
            gf_infer = GpuForward(self, synth_inputs, run=None)
            collected.extend(gf_infer._accelerated_kernels)
            if include_backward:
                synth_vals = (
                    *(x._data for x in synth_inputs),
                    *(empty(lyr.output_shape, lyr.dtype) for lyr in self.layers),
                )
                synth_run = SimpleNamespace(
                    plan=self,
                    values=synth_vals,
                    state=self.root._state,
                    inputs=synth_inputs,
                    managed=False,
                    explicit_state=False,
                    random_keys={index: (0, 0, 0, 0) for index, _ in self.random_layers},
                )
                gf_train = GpuForward(self, synth_inputs, run=synth_run)
                synth_run._fused_backward = gf_train.fused_backward
                synth_run._flash_lse = {
                    s_idx: empty(shp, "float32") for s_idx, shp in gf_train.flash_lse_shapes.items()
                }
                collected.extend(gf_train._accelerated_kernels)
                prev = {id(prm): None for _, prm in self.root._named}
                prev.update({id(x): None for x in synth_inputs if x.requires_grad})
                bwd_ops = []
                for out_idx in self.result_specs:
                    if self.result_specs[out_idx].requires_grad:
                        _pullback_work(
                            synth_run,
                            (_Cotangent(out_idx, seed=empty(self.result_specs[out_idx].shape, self.result_specs[out_idx].dtype)),),
                            prev,
                            empty,
                            bwd_ops,
                        )
                for op in bwd_ops:
                    if op.gpu_override is not None:
                        ov_k, ov_p = op.gpu_override
                        p._prepare_gpu(ov_k, tuple(ov_p), own_deferred_samples=True)
                        collected.append(ov_k)
                    elif op.program is not None:
                        if getattr(op.program, "_slang_source", None) is not None:
                            p._prepare_gpu(op.program, tuple(op.params), own_deferred_samples=True)
                            collected.append(op.program)
                        elif op.program not in self.programs:
                            self.programs += (op.program,)
            return tuple(dict.fromkeys(collected))
        finally:
            if gf_infer is not None:
                gf_infer.close()
            if gf_train is not None:
                gf_train.close()
            p.retire(samples, flush=False)

    def _gpu_entries(self, programs, *, reverse_programs=(), required=True):
        """Read the exact cold role closure; never compile during admission."""
        entries = {}
        roles = tuple((variant, False) for program in programs for variant in p.program_family(program)) + tuple(
            (program, True) for program in reverse_programs)
        for program, reverse in roles:
            mode, mask = ("reverse", (0, 1)) if reverse else ("none", ())
            candidates = [executable for executable in program._executables.values()
                          if executable.artifact is not None
                          and executable.artifact.autodiff_mode == mode
                          and executable.artifact.gradient_parameters == mask]
            if len(candidates) != 1:
                if not candidates and not required:
                    return
                raise RuntimeError("GPU cold preparation is not complete")
            executable = candidates[0]
            contract = executable.artifact.continuation
            is_native = executable.artifact.native_dispatch
            if not reverse and (
                (not contract.eligible and not is_native)
                or not contract.output_parameters
                or (not is_native and set(contract.output_parameters) != set(contract.fully_written_output_parameters))
            ):
                raise TypeError("managed GPU work requires complete independent output rows")
            size = int(executable.artifact.argument_layout["size"])
            if not is_native and (not 0 < size <= 65536 or size % 4):
                raise TypeError("managed GPU work requires an aligned inline argument upload")
            entries[program, reverse] = executable
        return entries

    def _warm_forward(self, inputs):
        if self.device == "gpu":
            self._prepare_gpu_forward(required=False)
            if self._gpu_forward_executables is not None:
                self._prepare_native_forward(inputs)
            return
        from infernux.jit import _jit_runtime_available

        if self.root._program_source is not None or _jit_runtime_available():
            for operations in self.operations:
                for program in p.program_family(operations[0]):
                    program._native_entry()

    def _prepare_gpu_forward(self, *, required=True):
        programs = tuple(operation[0] for operation in self.operations)
        entries = self._gpu_entries(programs, required=required)
        if entries is not None:
            self._gpu_forward_executables = entries

    def _prepare_native_forward(self, inputs, *, run=None, for_training: bool = False):
        from ._gpu_forward import GpuForward

        is_train = (run is not None) or bool(for_training)
        slot_attr = "_native_forward_train" if is_train else "_native_forward"
        current = getattr(self, slot_attr, None)
        if current is None or current.layout != GpuForward.input_layout(inputs):
            if current is not None:
                current.close()
                setattr(self, slot_attr, None)
            current = GpuForward(self, inputs, run=run, for_training=is_train)
            setattr(self, slot_attr, current)
            if is_train:
                self._non_retained_layer_indices = current.non_retained_layer_indices
                self._training_arena_plan = current.arena_plan
        return current

    def _prepare(self, function, params, **facts):
        native = p.prepare(function, params, own_deferred_samples=True, source=self.root._program_source, **facts)
        if (domain := p.inner_domain(native, params)) is not None:
            self._inner_domains[native] = domain
        self.programs += (native,)
        return native

    def _result_spec(self, index=None):
        if index is None:
            if len(self.result_specs) != 1:
                raise ValueError("select a model result for this operation")
            return next(iter(self.result_specs.values()))
        return self.result_specs[index]

    def _training_programs(self, record_loss, objective="mse", *, output_index=None):
        """The fixed training closure, with its optional scalar observation."""
        shape = self._result_spec(output_index).shape
        loss_programs = {program for programs in self.loss_programs.values() for program in programs}
        return (tuple(program for program in self.programs if program not in loss_programs)
                + self.loss_programs[objective, "gradient", shape]
                + (self.loss_programs[objective, "value", shape] if record_loss else ()))

    def _prepare_backward(self, values, state, target=None, *, native_entries=False, objective="mse",
                          output_index=None):
        result = self._result_spec(output_index)
        if self.backward_operations is not None:
            if target is not None or objective == "scalar":
                self._prepare_loss_gradient(values[result.index], target, result.shape,
                                            native_entries=native_entries, objective=objective)
            if native_entries:
                for program in self.programs:
                    for variant in p.program_family(program):
                        variant._native_entry()
            return
        programs, operations, samples, reverse_candidates, reverse_programs = [], [], [], [], []
        bwd_static: dict[tuple, tuple] = {}
        inner_domains = {}
        gradient_programs = ()
        add = zero = stage = None
        pending = p._deferred_prepares()
        pending_start = 0 if pending is None else len(pending)

        def empty(shape, dtype="float32"):
            value = _empty(shape, self.device, dtype)
            samples.append(value)
            return value

        def prepare(function, params, **facts):
            native = p.prepare(function, params, own_deferred_samples=True, source=self.root._program_source, **facts)
            try:
                if native_entries:
                    for variant in p.program_family(native):
                        variant._native_entry()
            except BaseException:
                native = variant = None
                raise
            programs.append(native)
            if (domain := p.inner_domain(native, params)) is not None:
                inner_domains[native] = domain
            return native

        external_buf_ids = {id(b) for b in (*values, *state) if isinstance(b, Buffer)}

        def register_bwd_static(role_key: tuple, built):
            index, role = role_key
            kern, raw_params = self._require_static_gpu_dispatch(index, f"backward {role}", built)
            for item in raw_params:
                if (
                    isinstance(item, Buffer)
                    and id(item) not in external_buf_ids
                    and all(item is not s for s in samples)
                ):
                    samples.append(item)
            p._prepare_gpu(kern, tuple(raw_params), own_deferred_samples=True)
            if kern not in programs and kern not in self.programs:
                programs.append(kern)
            groups_tail = tuple(item for item in raw_params if not isinstance(item, Buffer))
            bwd_static[role_key] = (kern, groups_tail)
            return kern

        try:
            prog_src = self.root._program_source
            if self.device == "gpu":
                from ._gpu_ops import (
                    build_static_col_sum_op,
                    build_static_grid_sample_dx_op,
                    build_static_layer_norm_dw_op,
                    build_static_layer_norm_dx_op,
                    build_static_rms_norm_dw_op,
                    build_static_rms_norm_dx_op,
                    portable_kernel_scope,
                )

                # Pre-compile static cast kernels for non-float32 seeds and leaf gradients
                for r_spec in self.result_specs.values():
                    if r_spec.requires_grad and r_spec.dtype not in _ARRAY_DTYPE_NAMES:
                        s_buf = empty(r_spec.shape, r_spec.dtype)
                        d_buf = empty(r_spec.shape, "float32")
                        built_c = _build_static_cast_op(
                            s_buf, d_buf, numel=math.prod(r_spec.shape),
                            src_dtype=r_spec.dtype, dst_dtype="float32", program_source=prog_src,
                        )
                        if built_c is not None:
                            p._prepare_gpu(built_c[0], tuple(built_c[1]), own_deferred_samples=True)
                            if built_c[0] not in programs and built_c[0] not in self.programs:
                                programs.append(built_c[0])
                for _, prm in self.root._named:
                    if prm.requires_grad and prm._dtype_desc.name != "float32":
                        f_buf = empty(prm.shape, "float32")
                        h_buf = empty(prm.shape, prm._dtype_desc.name)
                        for b_c in (
                            _build_static_cast_op(f_buf, h_buf, numel=math.prod(prm.shape), src_dtype="float32", dst_dtype=prm._dtype_desc.name, program_source=prog_src),
                            _build_static_cast_op(h_buf, f_buf, numel=math.prod(prm.shape), src_dtype=prm._dtype_desc.name, dst_dtype="float32", program_source=prog_src),
                        ):
                            if b_c is not None:
                                p._prepare_gpu(b_c[0], tuple(b_c[1]), own_deferred_samples=True)
                                if b_c[0] not in programs and b_c[0] not in self.programs:
                                    programs.append(b_c[0])
                for i_spec in self.inputs:
                    if i_spec.requires_grad and i_spec.dtype != "float32":
                        f_buf = empty(i_spec.shape, "float32")
                        h_buf = empty(i_spec.shape, i_spec.dtype)
                        for b_c in (
                            _build_static_cast_op(f_buf, h_buf, numel=math.prod(i_spec.shape), src_dtype="float32", dst_dtype=i_spec.dtype, program_source=prog_src),
                            _build_static_cast_op(h_buf, f_buf, numel=math.prod(i_spec.shape), src_dtype=i_spec.dtype, dst_dtype="float32", program_source=prog_src),
                        ):
                            if b_c is not None:
                                p._prepare_gpu(b_c[0], tuple(b_c[1]), own_deferred_samples=True)
                                if b_c[0] not in programs and b_c[0] not in self.programs:
                                    programs.append(b_c[0])

            for index, layer in enumerate(self.layers):
                if index + self.input_count not in self.backward_values or layer.kind in _STOP_GRADIENT:
                    operations.append(())
                    continue
                if layer.kind in ("add", "cast"):
                    operations.append(())
                    continue
                if layer.kind in _VALUE_KINDS:
                    in_shapes = self._layer_input_shapes[index]
                    sample_inputs = tuple(
                        empty(shp, self._value_dtype(src_i))
                        for src_i, shp in zip(layer.inputs, in_shapes)
                    )
                    dy_s = empty(layer.output_shape, "float32")
                    if self._specialized_gpu and layer.kind == "matmul":
                        with portable_kernel_scope(True):
                            B_batch, M_rows, K_dim = layer.input_shape
                            N_cols = layer.output_shape[-1]
                            sa, sb = layer.options
                            s_dy = M_rows * N_cols if B_batch > 1 else 0
                            dt_a = self._value_dtype(layer.inputs[0])
                            dt_b = self._value_dtype(layer.inputs[1])
                            da_s = empty(in_shapes[0], "float32")
                            db_s = empty(in_shapes[1], "float32")
                            register_bwd_static(
                                (index, "mm_da"),
                                gpu.build_static_tiled_gemm_op(
                                    dy_s, sample_inputs[1], dy_s, da_s,
                                    batch=B_batch, m_rows=M_rows, n_cols=K_dim, k_dim=N_cols,
                                    trans_a=False, trans_b=True, has_bias=False,
                                    stride_a_b=s_dy, stride_b_b=sb,
                                    dt_a="float32", dt_b=dt_b, dt_c="float32",
                                    program_source=prog_src,
                                ),
                            )
                            register_bwd_static(
                                (index, "mm_db"),
                                gpu.build_static_tiled_gemm_op(
                                    sample_inputs[0], dy_s, dy_s, db_s,
                                    batch=B_batch, m_rows=K_dim, n_cols=N_cols, k_dim=M_rows,
                                    trans_a=True, trans_b=False, has_bias=False,
                                    stride_a_b=sa, stride_b_b=s_dy,
                                    dt_a=dt_a, dt_b="float32", dt_c="float32",
                                    program_source=prog_src,
                                ),
                            )
                            operations.append((bwd_static[index, "mm_da"][0], bwd_static[index, "mm_db"][0]))
                            continue
                    if self._specialized_gpu and layer.kind == "grid_sample":
                        with portable_kernel_scope(True):
                            dx_gs = empty(in_shapes[0], "float32")
                            register_bwd_static(
                                (index, "gs_dx"),
                                build_static_grid_sample_dx_op(
                                    sample_inputs[1],
                                    dy_s,
                                    dx_gs,
                                    input_shape=layer.input_shape,
                                    output_shape=layer.output_shape,
                                    options=layer.options,
                                    program_source=prog_src,
                                ),
                            )
                            _, gs_facts = _value_forward(layer)
                            z_gs = prepare(p.zero, (dx_gs,))
                            dgrid_gs = prepare(
                                p.grid_sample_dgrid,
                                (*sample_inputs, dy_s, empty(in_shapes[1], "float32")),
                                **gs_facts,
                            )
                            operations.append((z_gs, bwd_static[index, "gs_dx"][0], dgrid_gs))
                            continue
                    operations.append(tuple(prepare(function, params, **facts) for _, function, params, facts in
                        _value_pulls(layer, sample_inputs, dy_s, empty, input_shapes=in_shapes)))
                    continue
                before_dt = self._value_dtype(layer.inputs[0])
                before = empty(layer.input_shape, before_dt)
                output = empty(layer.output_shape, "float32")
                dx = empty(layer.input_shape, "float32")
                if layer.kind in _PARAMETER_OPS:
                    if layer.kind == "parameter":
                        operations.append(())
                        continue
                    weight = state[layer.weight]
                    w_shape = self.definition.parameters[layer.weight].shape
                    facts = _parameter_facts(layer, self.definition.parameters)
                    _, pull_dx, pull_dw, pull_db = _PARAMETER_OPS[layer.kind]
                    if layer.kind == "embedding":
                        dw = empty(w_shape)
                        if self._specialized_gpu and layer.options[1:] == ("scatter",):
                            built = gpu.build_static_embedding_op(
                                before, output, dw, tokens=facts["_TOKENS"], rows=facts["_NUM_EMB"],
                                dim=facts["_DIM"], padding=facts["_PAD_IDX"], index_dtype=before_dt,
                                backward=True, program_source=prog_src,
                            )
                            register_bwd_static((index, 'embedding_dw'), built)
                            operations.append((None, prepare(p.zero, (dw,)), None))
                        else:
                            operations.append((None, prepare(pull_dw, (before, output, dw), **facts), None))
                        continue
                    if layer.kind == "rms_norm":
                        rows_n = facts["_B"]
                        norm_sz, eps_v = layer.options
                        rstd_s, dot_s = empty((rows_n,)), empty((rows_n,))
                        if self._specialized_gpu:
                            with portable_kernel_scope(True):
                                register_bwd_static(
                                    (index, "rms_dx_stats"),
                                    build_static_rms_norm_dx_op(
                                        before, weight, output, dx,
                                        rows=rows_n, norm_size=norm_sz, eps=eps_v,
                                        rstd_out_buf=rstd_s, program_source=prog_src,
                                    ),
                                )
                                register_bwd_static(
                                    (index, "rms_dx"),
                                    build_static_rms_norm_dx_op(
                                        before, weight, output, dx,
                                        rows=rows_n, norm_size=norm_sz, eps=eps_v, program_source=prog_src,
                                    ),
                                )
                                register_bwd_static(
                                    (index, "rms_dw"),
                                    build_static_rms_norm_dw_op(
                                        before, output, rstd_s, empty(w_shape),
                                        rows=rows_n, norm_size=norm_sz, program_source=prog_src,
                                    ),
                                )
                                operations.append((None, bwd_static[index, "rms_dx_stats"][0], bwd_static[index, "rms_dw"][0], None))
                                continue
                        operations.append((
                            prepare(p.rms_norm_stats, (before, weight, output, rstd_s, dot_s), **facts),
                            prepare(pull_dx, (before, weight, output, rstd_s, dot_s, dx), **facts),
                            prepare(pull_dw, (before, output, rstd_s, empty(w_shape)), **facts),
                            None,
                        ))
                        continue
                    if layer.kind == "layer_norm":
                        rows_n = facts["_B"]
                        norm_sz, eps_v = layer.options
                        mu_s, rstd_s, c1_s, c2_s = (empty((rows_n,)) for _ in range(4))
                        if self._specialized_gpu:
                            with portable_kernel_scope(True):
                                register_bwd_static(
                                    (index, "ln_dx_stats"),
                                    build_static_layer_norm_dx_op(
                                        before, weight, output, dx,
                                        rows=rows_n, norm_size=norm_sz, eps=eps_v,
                                        mu_out_buf=mu_s, rstd_out_buf=rstd_s, program_source=prog_src,
                                    ),
                                )
                                register_bwd_static(
                                    (index, "ln_dx"),
                                    build_static_layer_norm_dx_op(
                                        before, weight, output, dx,
                                        rows=rows_n, norm_size=norm_sz, eps=eps_v, program_source=prog_src,
                                    ),
                                )
                                register_bwd_static(
                                    (index, "ln_dw"),
                                    build_static_layer_norm_dw_op(
                                        before, output, mu_s, rstd_s, empty(w_shape),
                                        rows=rows_n, norm_size=norm_sz, program_source=prog_src,
                                    ),
                                )
                                if layer.bias is not None:
                                    b_shp = self.definition.parameters[layer.bias].shape
                                    register_bwd_static(
                                        (index, "ln_db"),
                                        build_static_col_sum_op(output, empty(b_shp), rows=rows_n, cols=norm_sz, program_source=prog_src),
                                    )
                                operations.append((
                                    None,
                                    bwd_static[index, "ln_dx_stats"][0],
                                    bwd_static[index, "ln_dw"][0],
                                    bwd_static[index, "ln_db"][0] if layer.bias is not None else None,
                                ))
                                continue
                        operations.append((
                            prepare(p.layer_norm_stats, (before, weight, output, mu_s, rstd_s, c1_s, c2_s), **facts),
                            prepare(pull_dx, (before, weight, output, mu_s, rstd_s, c1_s, c2_s, dx), **facts),
                            prepare(pull_dw, (before, output, mu_s, rstd_s, empty(w_shape)), **facts),
                            prepare(pull_db, (output, empty(self.definition.parameters[layer.bias].shape)), **facts)
                            if layer.bias is not None else None,
                        ))
                        continue
                    if self._specialized_gpu and layer.kind == "linear":
                        with portable_kernel_scope(True):
                            b_rows = math.prod(layer.input_shape[:-1])
                            k_dim = layer.input_shape[-1]
                            m_cols = layer.output_shape[-1]
                            w_dt = self.root._named[layer.weight][1]._dtype_desc.name
                            register_bwd_static(
                                (index, "lin_dx"),
                                gpu.build_static_tiled_gemm_op(
                                    output, weight, output, dx,
                                    batch=1, m_rows=b_rows, n_cols=k_dim, k_dim=m_cols,
                                    trans_a=False, trans_b=False, has_bias=False,
                                    dt_a="float32", dt_b=w_dt, dt_c="float32",
                                    program_source=prog_src,
                                ),
                            )
                            register_bwd_static(
                                (index, "lin_dw"),
                                gpu.build_static_tiled_gemm_op(
                                    output, before, output, empty(w_shape),
                                    batch=1, m_rows=m_cols, n_cols=k_dim, k_dim=b_rows,
                                    trans_a=True, trans_b=False, has_bias=False,
                                    dt_a="float32", dt_b=before_dt, dt_c="float32",
                                    program_source=prog_src,
                                ),
                            )
                            if layer.bias is not None:
                                b_shp = self.definition.parameters[layer.bias].shape
                                register_bwd_static(
                                    (index, "lin_db"),
                                    build_static_col_sum_op(output, empty(b_shp), rows=b_rows, cols=m_cols, program_source=prog_src),
                                )
                            operations.append((
                                bwd_static[index, "lin_dx"][0],
                                bwd_static[index, "lin_dw"][0],
                                bwd_static[index, "lin_db"][0] if layer.bias is not None else None,
                            ))
                            continue
                    if self._specialized_gpu and layer.kind in ("conv2d", "conv3d"):
                        with portable_kernel_scope(True):
                            conv_kw = dict(
                                in_shape=layer.input_shape,
                                weight_shape=w_shape,
                                out_shape=layer.output_shape,
                                options=layer.options,
                                program_source=prog_src,
                            )
                            register_bwd_static(
                                (index, "conv_dx"),
                                gpu.build_static_conv_dx_op(output, weight, dx, **conv_kw),
                            )
                            register_bwd_static(
                                (index, "conv_dw"),
                                gpu.build_static_conv_dw_op(before, output, empty(w_shape), **conv_kw),
                            )
                            if layer.bias is not None:
                                b_shp = self.definition.parameters[layer.bias].shape
                                register_bwd_static(
                                    (index, "conv_db"),
                                    gpu.build_static_conv_db_op(
                                        output, empty(b_shp), out_shape=layer.output_shape, program_source=prog_src,
                                    ),
                                )
                            operations.append((
                                bwd_static[index, "conv_dx"][0],
                                bwd_static[index, "conv_dw"][0],
                                bwd_static[index, "conv_db"][0] if layer.bias is not None else None,
                            ))
                            continue
                    operations.append((
                        prepare(pull_dx, (weight, output, dx), **facts),
                        prepare(pull_dw, (before, output, empty(w_shape)), **facts),
                        prepare(pull_db, (output, empty(self.definition.parameters[layer.bias].shape)), **facts)
                        if layer.bias is not None else None))
                elif self._specialized_gpu and layer.kind in ("softmax", "log_softmax"):
                    rows_sm, cols_sm, stride = _softmax_geometry(layer)
                    with portable_kernel_scope(True):
                        kernel = register_bwd_static(
                            (index, "unary_bwd"),
                            gpu.build_static_softmax_bwd_op(
                                output, output, dx,
                                rows=rows_sm, cols=cols_sm,
                                log_mode=(layer.kind == "log_softmax"),
                                program_source=prog_src,
                                inner=stride,
                            ),
                        )
                    operations.append((kernel,))
                elif self.device == "gpu" and _UNARY[layer.kind].local_ad:
                    declaration = self.operations[index][0]
                    previous = set(declaration._executables)
                    try:
                        p.prepare_reverse(declaration, (before, output))
                    finally:
                        reverse_candidates.extend((declaration, key) for key in declaration._executables if key not in previous)
                    operations.append((declaration,))
                    reverse_programs.append(declaration)
                else:
                    spec = _UNARY[layer.kind]
                    operations.append((prepare(spec.backward, (output if spec.output_gradient else before, output, dx),
                                               **_unary_facts(layer)),))
            if target is not None or objective == "scalar":
                gradient_programs = tuple(prepare(function, params, **facts) for function, params, facts in
                    _objective_gradients(objective, result.shape, values[result.index],
                        None if target is None else target._data, empty(result.shape), empty))
            add = prepare(p.add, tuple(empty((1,)) for _ in range(3)))
            if self.device == "gpu" and any(layer.kind in _UNARY and _UNARY[layer.kind].local_ad for layer in self.layers):
                zero = prepare(p.zero, (empty((1,)),))
            stage = self.programs + tuple(programs), tuple(operations), add, zero, tuple(reverse_programs)
        except BaseException:
            if pending is not None:
                del pending[pending_start:]  # Preserve earlier startup work.
            for declaration, key in reverse_candidates:
                declaration._executables.pop(key).close()
            programs.clear()
            operations.clear()
            reverse_candidates.clear()
            reverse_programs.clear()
            inner_domains.clear()
            gradient_programs = ()
            add = zero = stage = None
            raise
        finally:
            p.retire(samples, flush=False)
            samples.clear()
            dx = None
        (self.programs, self.backward_operations, self.add,
         self.zero, self._gpu_reverse_programs) = stage
        self._gpu_bwd_static.update(bwd_static)
        self._inner_domains.update(inner_domains)

        if gradient_programs:
            self.loss_programs[objective, "gradient", result.shape] = gradient_programs

    @property
    def arena_plan(self):
        """Static LivenessIntervalArenaPlanner offset schedule for non-result transient activations."""
        cached = getattr(self, "_cached_arena_plan", None)
        if cached is not None:
            return cached
        from .arena import ArenaSlotSpec, LivenessArenaPlanner

        specs = []
        for idx, layer in enumerate(self.layers):
            val_id = idx + self.input_count
            if val_id in self.result_specs:
                continue
            last_use = idx
            for consumer_idx in range(idx + 1, len(self.layers)):
                if val_id in self.layers[consumer_idx].inputs:
                    last_use = consumer_idx
            nbytes = _storage_bytes(layer.output_shape, layer.dtype)
            specs.append(ArenaSlotSpec(slot_id=idx, nbytes=nbytes, first_step=idx, last_step=last_use, name=layer.kind))
        cached = LivenessArenaPlanner().plan(specs)
        self._cached_arena_plan = cached
        return cached

    def _target(self, target, objective="mse", *, output_index=None):
        result = self._result_spec(output_index)
        if result.dtype != "float32":
            raise TypeError("training losses require a float32 model output")
        _objective_facts(objective, result.shape)
        _check_target_layout(target, objective, result.shape)
        if target is None:
            return None
        if target.device != self.device:
            raise ValueError("loss requires prediction and target on the same device")
        if target.requires_grad or target._run is not None or target._loss is not None:
            raise ValueError("loss targets must be non-differentiable leaf/detached Tensors")
        _check_storage((target._data,))
        return Tensor._from_buffer(target._data, target.shape, dtype_desc=target._dtype_desc)

    def _loss_bind(self, objective, role, shape, recipes, *, native_entries=False):
        key = objective, role, shape
        programs = self.loss_programs.get(key)
        if programs is None:
            programs = tuple(p.prepare(function, params, own_deferred_samples=True,
                source=self.root._program_source, **facts) for function, params, facts in recipes)
            self.loss_programs[key] = programs
            self.programs += programs
            for program, (_, params, _) in zip(programs, recipes):
                if (domain := p.inner_domain(program, params)) is not None:
                    self._inner_domains[program] = domain
        if native_entries:
            for program in programs:
                for variant in p.program_family(program):
                    variant._native_entry()
        return tuple(_Operation(program, params) for program, (_, params, _) in zip(programs, recipes))

    def _prepare_loss_gradient(self, output, target, shape, *, native_entries=False, objective="mse"):
        programs = self.loss_programs.get((objective, "gradient", shape))
        if programs is not None:
            if native_entries:
                for program in programs:
                    for variant in p.program_family(program):
                        variant._native_entry()
            return
        samples = []
        def empty(shape, dtype="float32"):
            value = _empty(shape, self.device, dtype)
            samples.append(value)
            return value
        try:
            recipes = _objective_gradients(objective, shape,
                output, None if target is None else target._data, empty(shape), empty)
            self._loss_bind(objective, "gradient", shape, recipes, native_entries=native_entries)
        finally:
            p.retire(samples, flush=False)

    def _loss_operations(self, output, target, loss, empty, *, native_entries=False, objective="mse",
                         output_shape=None):
        shape = self._result_spec().shape if output_shape is None else output_shape
        recipes = _objective_values(objective, shape, output,
                                   None if target is None else target._data, loss, empty)
        return self._loss_bind(objective, "value", shape, recipes, native_entries=native_entries)

    def _inner_storage_bytes(self, term_limit):
        rows = max((rows for terms, rows in self._inner_domains.values() if terms > term_limit), default=0)
        return rows * 8 + (8 if rows and self.device == "cpu" else 0)

    def _training_storage_bytes(self, facts, record_loss, term_limit, optimizer, objective="mse", clear_grad=False,
                                max_norm=None, *, output_index=None):
        """Conservative simultaneous private storage, excluding borrowed input/state."""
        result = self._result_spec(output_index)
        grad_parameters = result.grad_parameters
        backward_layers = tuple((index, layer) for index, layer in enumerate(self.layers, self.input_count)
                                if index in result.backward_values and layer.kind not in _STOP_GRADIENT)
        if clear_grad:
            facts = tuple((parameter, None) for parameter, _ in facts)
        sizes = tuple(max(4, prm._dtype_desc.storage_bytes(prm.numel())) for _, prm in self.root._named)
        activations = self.activation_bytes
        value_sizes = (*(_storage_bytes(spec.shape, spec.dtype) for spec in self.inputs),
                       *(_storage_bytes(layer.output_shape, layer.dtype) for layer in self.layers))
        consumers = Counter(value for _, layer in backward_layers for value in layer.inputs)
        parameter_uses = Counter(slot for _, layer in backward_layers if layer.kind in _PARAMETER_OPS
                                 for slot in (layer.weight, layer.bias)
                                 if slot is not None and grad_parameters[slot])
        adjoints = max(4, 4 * math.prod(result.shape)) + sum(
            max(4, 4 * math.prod(self._value_shape(source)))
            for _, layer in backward_layers
            if layer.kind not in ("add", "cast")
            for source in layer.inputs
        )
        adjoints += sum(
            32 * layer.input_shape[0] * layer.output_shape[2] * layer.output_shape[3]
            for _, layer in backward_layers
            if layer.kind == "grid_sample" and layer.output_shape[2] * layer.output_shape[3] >= _GRID_SAMPLE_TILE
        )
        adjoints += sum(
            4 * math.prod(layer.output_shape)
            for _, layer in backward_layers
            if layer.kind == "max_pool2d"
        )
        adjoints += sum(
            (8 if layer.kind == "rms_norm" else 16) * max(1, math.prod(layer.input_shape) // layer.options[0])
            for _, layer in backward_layers
            if layer.kind in ("rms_norm", "layer_norm")
        )
        adjoints += sum((uses - 1) * max(4, 4 * math.prod(self._value_shape(value))) for value, uses in consumers.items()
                        if uses > 1 and (value >= self.input_count or self.inputs[value].requires_grad))
        if self.device == "gpu":
            adjoints += sum(value_sizes[index] for index, layer in backward_layers
                            if layer.kind in _UNARY and _UNARY[layer.kind].local_ad)
        gradients = sum(size for size, used in zip(sizes, grad_parameters) if used)
        contributions = sum((2 * uses - 1) * max(4, 4 * self.root._named[slot][1].numel()) for slot, uses in parameter_uses.items())
        accumulation = sum(max(4, 4 * parameter.numel()) for used, (parameter, old) in zip(grad_parameters, facts)
                           if used and old is not None)
        candidates = sum(size for size, used, (_, old) in zip(sizes, grad_parameters, facts)
                          if used or old is not None) * optimizer._candidate_multiplier
        clip = (0 if max_norm is None else optimizer._clip.storage_bytes(tuple(
            parameter.shape for used, (parameter, old) in zip(grad_parameters, facts) if used or old is not None), term_limit))
        loss_scratch = result.nbytes if isinstance(objective, _CrossEntropy) and record_loss else 0
        if record_loss:
            total_out_elems = math.prod(result.shape)
            if objective == "mse":
                loss_scratch += _tiled_sum_scratch_bytes(total_out_elems)
            elif isinstance(objective, _CrossEntropy) and not objective.indexed:
                loss_scratch += _tiled_sum_scratch_bytes(total_out_elems)
        if isinstance(objective, _CrossEntropy) and objective.indexed:
            adjoints += 4  # One private normalization scalar, including loss-free training.
            if record_loss:
                samples = math.prod(result.shape) // _objective_facts(objective, result.shape)['_WIDTH']
                loss_scratch += 4 * samples + 4 + (_tiled_sum_scratch_bytes(samples) + 4 if samples > _LOSS_TILE else 0)
        return max(activations + adjoints + contributions + accumulation + self._inner_storage_bytes(term_limit) + self.scalar_storage_bytes,
                   activations + loss_scratch + self.scalar_storage_bytes, gradients + accumulation + candidates + clip + 4) + (4 if record_loss else 0)

    def _check_current(self):
        _check_options(None, self.device)
        if not self._is_current():
            raise RuntimeError("model structure/gradient requirements changed; call recompile()")

    def _is_current(self):
        return not self.root._dirty and self.root._plans.get(self.key) is self

    def _new_activations(self, *, managed=False, reuse_scratch=False, use_gpu_forward_arena=False):
        values = []
        non_retained = self._non_retained_layer_indices if (use_gpu_forward_arena and not managed) else frozenset()
        try:
            if reuse_scratch and not managed and self._transient_arena is None and self.arena_plan.placements:
                from .arena import TransientArena

                self._transient_arena = TransientArena(self.arena_plan, device=self.device)
            for index, layer in enumerate(self.layers):
                value = self._forward_scratch.get(index) if reuse_scratch else None
                if value is None:
                    if (
                        reuse_scratch
                        and not managed
                        and self._transient_arena is not None
                        and index in self.arena_plan.placements
                        and layer.dtype in _ARRAY_DTYPE_NAMES
                    ):
                        flat_count = max(1, math.prod(layer.output_shape))
                        value = self._transient_arena.slice_buffer(index, (flat_count,), layer.dtype)
                        self._forward_scratch[index] = value
                    elif index in non_retained:
                        value = _empty((1,), self.device, layer.dtype, managed=managed)
                    else:
                        value = _empty(layer.output_shape, self.device, layer.dtype, managed=managed)
                        if reuse_scratch and index + self.input_count not in self.result_specs:
                            self._forward_scratch[index] = value
                values.append(value)
            return tuple(values)
        except BaseException:
            scratch = {id(value) for value in self._forward_scratch.values()}
            p.retire((value for value in values if id(value) not in scratch), flush=False)
            raise

    def _check_forward_inputs(self, inputs, *, state=None, managed=False):
        self._check_current()
        if (tuple(_InputSpec.from_value(x) for x in inputs) != self.inputs
                or any(x.device != self.device for x in inputs)):
            raise ValueError("input shape/device/gradient requirements differ from capture; call recompile()")
        if managed and any(x._run is not None or x._loss is not None for x in inputs):
            raise ValueError("managed model inputs require leaf or detached Tensors")
        eff_state = self.root._state if state is None else state
        if eff_state is self.root._state and eff_state:
            _check_storage((*(x._data for x in inputs), eff_state[0]))
        else:
            _check_storage((*(x._data for x in inputs), *eff_state))

    def _bind_forward(self, inputs, *, state, retain_for_backward=True, managed=False,
                      reuse_scratch=False, explicit_state=False, use_gpu_forward_arena=False,
                      saved_for_backward=None):
        self._check_forward_inputs(inputs, state=state, managed=managed)
        if retain_for_backward and any(x.requires_grad and x._loss is not None for x in inputs):
            raise NotImplementedError("loss-valued inputs require detach(); use nn.autograd.grad for multiple loss outputs")
        if reuse_scratch and self._forward_scratch_version != self.root.parameter_version:
            p.release_bindings(self._forward_scratch.values())
            self._forward_scratch_version = self.root.parameter_version
        outputs, self._first_outputs = self._first_outputs, None
        if outputs is None:
            outputs = self._new_activations(
                managed=managed,
                reuse_scratch=reuse_scratch,
                use_gpu_forward_arena=use_gpu_forward_arena,
            )
        elif reuse_scratch:
            self._forward_scratch.update((index, value) for index, value in enumerate(outputs)
                                         if index + self.input_count not in self.result_specs)
        shared_inputs = tuple(x._data for x in inputs if x._data.readonly) if reuse_scratch else ()
        values = tuple(x._data if reuse_scratch and x._data.readonly else x._data.view(readonly=True)
                       for x in inputs)
        return _Run(self, state, inputs, (*values, *outputs),
                    retain_for_backward=retain_for_backward, managed=managed, explicit_state=explicit_state,
                    saved_for_backward=saved_for_backward,
                    borrowed=(*self._forward_scratch.values(), *shared_inputs) if reuse_scratch else ())

    def _prepare_forward_binding(self, index):
        """Freeze the operand layout, never the input aliases or state buffers."""
        if index in self._gpu_fwd_static:
            return self._gpu_fwd_static[index]
        layer = self.layers[index]
        inputs = layer.inputs
        output = index + self.input_count
        if layer.kind in _PARAMETER_OPS:
            def bind(run):
                return _parameter_forward_args(layer, run.values[inputs[0]], run.state, run.values[output])
        elif layer.kind == "buffer":
            slot = layer.options[0]
            def bind(run):
                buffers = getattr(run, "buffer_state", None)
                if buffers is None:
                    buffers = run.plan.root._buffer_state
                return buffers[slot], run.values[output]
        elif layer.kind == "inline_constant":
            slot = layer.options[0]
            def bind(run):
                constants = getattr(run, "inline_constants", None)
                if constants is None:
                    constants = run.plan.inline_constants
                return constants[slot], run.values[output]
        elif layer.kind == "random_uniform":
            def bind(run):
                return (run.values[output], *run.random_keys[index])
        elif len(inputs) > 1:
            def bind(run):
                return (*(run.values[value] for value in inputs), run.values[output])
        elif layer.kind == "constant":
            def bind(run):
                return (run.values[output],)
        else:
            def bind(run):
                return run.values[inputs[0]], run.values[output]
        return self.operations[index][0], bind

    def _forward_operation(self, run, index):
        program, bind = self._forward_bindings[index]
        return program, bind(run)

    def _workload(self, optimizer=None, facts=(), update_spec=None, *, record_loss=False, objective="mse",
                  clear_grad=False, output_index=None):
        """Walk the execution bindings with layouts instead of allocating a Run."""
        def empty(shape, dtype="float32"):
            return _empty_layout(shape, self.device, dtype=dtype)
        state = tuple(
            empty(prm.shape, prm._dtype_desc.name)
            for _, prm in self.root._named
        )
        buf_state = tuple(
            empty(buf.shape, buf._dtype_desc.name)
            for _, buf in getattr(self.root, "_named_buffers_bound", ())
        )
        const_state = tuple(empty((c.element_count,), c.dtype) for c in self.inline_constants)
        values = (*(empty(spec.shape, spec.dtype) for spec in self.inputs),
                  *(empty(layer.output_shape, layer.dtype) for layer in self.layers))
        run = SimpleNamespace(plan=self, state=state, buffer_state=buf_state, inline_constants=const_state,
                              values=values, explicit_state=False, managed=True,
                              random_keys={index:(0, 0, 0, 0) for index, _ in self.random_layers},
                              inputs=tuple(SimpleNamespace(shape=spec.shape, requires_grad=spec.requires_grad,
                                                           _dtype_desc=resolve_dtype(spec.dtype), _data=values[index])
                                           for index, spec in enumerate(self.inputs)))
        operations = [("forward", _Operation(*self._forward_operation(run, index)))
                      for index in range(len(self.operations))]
        if optimizer is None:
            return tuple(operations)
        result = self._result_spec(output_index)
        target_layout = _target_layout(objective, result.shape)
        target = None if target_layout is None else SimpleNamespace(_data=empty(*target_layout))
        if record_loss:
            recipes = _objective_values(objective, result.shape, values[result.index],
                                       None if target is None else target._data, empty(()), empty)
            operations.extend(("loss", _Operation(program, params)) for program, (_, params, _) in
                              zip(self.loss_programs[objective, "value", result.shape], recipes))
        gradients = tuple(
            (parameter, None if old is None else SimpleNamespace(_data=empty(old.shape, parameter._dtype_desc.name), device=self.device))
            for parameter, old in facts
        )
        cotangents = (_Cotangent(output_index, target=target, objective=objective),)
        backward, updates = _backward_work(run, cotangents, gradients, empty, clear_grad=clear_grad)
        operations.extend(("backward", operation) for operation in backward)
        published = {id(parameter): SimpleNamespace(_data=value, device=self.device)
                     for parameter, value in updates}
        step_facts = tuple((parameter, published.get(id(parameter), None if clear_grad else old)) for parameter, old in gradients)
        from .optim import _step_work
        steps = _step_work(optimizer, state, step_facts, update_spec, empty,
                           lambda program, *params: program,
                           lambda value: empty(value.shape, value.dtype))
        operations.extend(("update", operation) for operation in steps.operations)
        return tuple(operations)

    @_automatic_cost
    def forward(self, inputs, *, state=None):
        explicit_state = state is not None
        state = self.root._state if state is None else state
        gradients = is_grad_enabled()
        def requires_grad(result):
            return gradients and (result.input_grad if explicit_state else result.requires_grad)
        track = any(requires_grad(result) for result in self.result_specs.values())
        if self.device == "gpu" and not track:
            self._check_forward_inputs(inputs, state=state)
            if self._gpu_forward_executables is None:
                self._prepare_gpu_forward()
            return self._prepare_native_forward(inputs).forward(inputs, state=state)
        if self.device == "gpu":
            self._check_forward_inputs(inputs, state=state)
            if self._gpu_forward_executables is None:
                self._prepare_gpu_forward()
            native_fwd = self._prepare_native_forward(inputs, for_training=True)
        else:
            native_fwd = None
        run = self._bind_forward(
            inputs,
            state=state,
            retain_for_backward=track,
            reuse_scratch=not track,
            explicit_state=explicit_state,
            use_gpu_forward_arena=(self.device == "gpu"),
            saved_for_backward=None if native_fwd is None else native_fwd.saved_for_backward,
        )
        try:
            if self.device == "gpu":
                assert native_fwd is not None
                native_fwd.forward_run(run)
            else:
                _execute_work(run.cursor, self.device, self.programs)
            def tensor(index):
                result = self.result_specs[index]
                track_result = requires_grad(result)
                return Tensor._from_buffer(
                    run.values[index],
                    result.shape,
                    requires_grad=track_result,
                    run=run if track_result else None,
                    value_plan=self,
                    value_index=index,
                    dtype_desc=resolve_dtype(result.dtype),
                )
            return _map_result(self.result, tensor)
        except BaseException:
            p.retire(run.owned_values)
            raise
        finally:
            p.release_bindings(run.owned_values)
            if not track:
                run.retire()

    def loss(self, run, target, objective="mse", *, output_index=None):
        objective = _objective(objective, target)
        self._check_current()
        if run.consumed:
            raise RuntimeError("the forward execution was already consumed")
        result = self._result_spec(output_index)
        target = self._target(target, objective, output_index=result.index)
        prediction = run.values[result.index]
        _check_storage((prediction, *((target._data,) if target is not None else ())))
        output = _empty((), self.device)
        scratch = []
        def empty(shape, dtype="float32"):
            value = _empty(shape, self.device, dtype)
            scratch.append(value)
            return value
        try:
            operations = self._loss_operations(prediction, target, output, empty, objective=objective,
                                               output_shape=result.shape)
            _execute_work(_WorkCursor(operations), self.device, tuple(op.program for op in operations))
            track = is_grad_enabled() and result.requires_grad
            return Tensor._from_buffer(output, (), requires_grad=track,
                                       loss=(run, target, objective, result.index) if track else None)
        finally:
            p.retire((output, *scratch))


def _combine_gradients(values, add, empty, operations):
    total = values[0]
    for value in values[1:]:
        output = empty(total.shape)
        operations.append(_Operation(add, (total, value, output)))
        total = output
    return total


def _append_gradients(contributions, destination, values):
    contributions.setdefault(id(destination), (destination, []))[1].extend(values)


def _emit_cast_buffer_op(plan, src_buf, dst_buf, *, numel: int, src_dtype: str, dst_dtype: str, operations):
    if src_dtype == dst_dtype:
        return
    if plan.device == "gpu":
        built = _build_static_cast_op(
            src_buf,
            dst_buf,
            numel=numel,
            src_dtype=src_dtype,
            dst_dtype=dst_dtype,
            program_source=plan.root._program_source,
        )
        if built is None:
            raise RuntimeError(f"unable to build GPU static cast from {src_dtype} to {dst_dtype}")
        operations.append(_Operation(built[0], built[1]))
        return
    if src_dtype not in _ARRAY_DTYPE_NAMES and dst_dtype == "float32":
        key = ("cpu_unpack", src_dtype)
        prog = plan._aux_programs.get(key)
        if prog is None:
            prog = plan._aux_programs[key] = plan._prepare(
                _CPU_PACKED_UNPACK_FNS[src_dtype], (src_buf, dst_buf), _SRC_CODE=_CAST_DT_CODES[src_dtype]
            )
        operations.append(_Operation(prog, (src_buf, dst_buf)))
        return
    key = ("copy_cast", src_dtype, dst_dtype)
    prog = plan._aux_programs.get(key)
    if prog is None:
        prog = plan._aux_programs[key] = plan._prepare(p.copy_values, (src_buf, dst_buf))
    operations.append(_Operation(prog, (src_buf, dst_buf)))


def _gradient_updates(contributions, previous, add, empty, operations, *, plan=None):
    for identity, (destination, values) in contributions.items():
        dest_dt = destination._dtype_desc.name if hasattr(destination, "_dtype_desc") else "float32"
        value = _combine_gradients(values, add, empty, operations)
        old = previous[identity]
        if old is not None:
            old_buf = old._data
            if dest_dt != "float32" and plan is not None:
                old_f32 = empty(destination.shape, "float32")
                _emit_cast_buffer_op(
                    plan, old_buf, old_f32,
                    numel=math.prod(destination.shape), src_dtype=dest_dt, dst_dtype="float32",
                    operations=operations,
                )
                old_buf = old_f32
            value = _combine_gradients((old_buf, value), add, empty, operations)
        if dest_dt != "float32" and plan is not None:
            out_cast = empty(destination.shape, dest_dt)
            _emit_cast_buffer_op(
                plan, value, out_cast,
                numel=math.prod(destination.shape), src_dtype="float32", dst_dtype=dest_dt,
                operations=operations,
            )
            value = out_cast
        yield destination, value


def _pullback_work(run, cotangents, requested, empty, operations):
    """Bind one Plan's VJP and return contributions at its input and parameter ports."""
    plan, gradients = run.plan, {}
    parameters = () if run.explicit_state else tuple(parameter for _, parameter in plan.root._named)
    requested_slots = tuple(slot for slot, parameter in enumerate(parameters) if id(parameter) in requested)
    fused_bwd = getattr(run, "_fused_backward", None) or {}
    skip_fused_steps: set[int] = set()

    adjoints, grad_parameters = {}, set()
    for cotangent in cotangents:
        result = plan._result_spec(cotangent.output_index)
        grad_parameters.update(slot for slot in requested_slots if result.grad_parameters[slot])
        gradient = cotangent.seed
        if gradient is None:
            prediction = run.values[result.index]
            gradient = empty(result.shape)
            target = None if cotangent.target is None else cotangent.target._data
            objective = cotangent.objective
            recipes = _objective_gradients(objective, result.shape, prediction, target, gradient, empty)
            operations.extend(_Operation(program, params) for program, (_, params, _) in
                              zip(plan.loss_programs[objective, "gradient", result.shape], recipes))
        elif result.dtype != "float32":
            seed_f32 = empty(result.shape, "float32")
            _emit_cast_buffer_op(
                plan, gradient, seed_f32,
                numel=math.prod(result.shape), src_dtype=result.dtype, dst_dtype="float32",
                operations=operations,
            )
            gradient = seed_f32
        if cotangent.multiplier is not None:
            scaled = empty(result.shape)
            params = (gradient, cotangent.multiplier, scaled)
            key = "seed_multiplier", result.shape
            program = plan._aux_programs.get(key)
            if program is None:
                program = plan._aux_programs[key] = plan._prepare(p.scale_values, params)
            operations.append(_Operation(program, params))
            gradient = scaled
        adjoints.setdefault(result.index, []).append(gradient)

    for index in reversed(range(len(plan.layers))):
        if index in skip_fused_steps:
            continue
        layer, programs = plan.layers[index], plan.backward_operations[index]
        if index in fused_bwd:
            fkind, start_step, elided_steps, fpayload = fused_bwd[index]
            if index + plan.input_count not in adjoints:
                if fkind in ("swiglu", "flash_sdpa"):
                    skip_fused_steps.update(elided_steps)
                continue
            gradient = _combine_gradients(adjoints.pop(index + plan.input_count), plan.add, empty, operations)
            prog_src = plan.root._program_source
            if fkind == "swiglu":
                from ._gpu_ops import build_static_swiglu_bwd_op

                gate_id, up_id, numel_sw = fpayload
                dgate = empty(plan._value_shape(gate_id), "float32")
                dup = empty(plan._value_shape(up_id), "float32")
                built_sw = build_static_swiglu_bwd_op(
                    run.values[gate_id], run.values[up_id], gradient, dgate, dup,
                    numel=numel_sw, program_source=prog_src,
                )
                kernel, arguments = plan._require_static_gpu_dispatch(index, "fused SwiGLU backward", built_sw)
                operations.append(_Operation(kernel, _NativeDispatchParams(arguments)))
                adjoints.setdefault(gate_id, []).append(dgate)
                adjoints.setdefault(up_id, []).append(dup)
                skip_fused_steps.update(elided_steps)
                continue
            if fkind == "flash_sdpa":
                from ._gpu_ops import build_static_flash_attn_bwd_ops

                q_id, k_id, v_id, bh_a, lq_a, lk_a, d_a, dv_a, is_c, sm_sc = fpayload
                lse_buf = run._flash_lse[start_step]
                o_buf = run.values[index + plan.input_count]
                dq = empty(plan._value_shape(q_id), "float32")
                dk = empty(plan._value_shape(k_id), "float32")
                dv = empty(plan._value_shape(v_id), "float32")
                bwd_ops = build_static_flash_attn_bwd_ops(
                    run.values[q_id], run.values[k_id], run.values[v_id],
                    o_buf, gradient, lse_buf, dq, dk, dv,
                    bh=bh_a, lq=lq_a, lk=lk_a, d_dim=d_a, dv_dim=dv_a,
                    is_causal=is_c, sm_scale=sm_sc, program_source=prog_src,
                )
                if bwd_ops is None:
                    plan._require_static_gpu_dispatch(index, "fused FlashAttention backward", None)
                for built in bwd_ops:
                    kernel, arguments = plan._require_static_gpu_dispatch(index, "fused FlashAttention backward", built)
                    operations.append(_Operation(kernel, _NativeDispatchParams(arguments)))
                adjoints.setdefault(q_id, []).append(dq)
                adjoints.setdefault(k_id, []).append(dk)
                adjoints.setdefault(v_id, []).append(dv)
                skip_fused_steps.update(elided_steps)
                continue
            if fkind in ("linear_epilogue", "conv_epilogue"):
                act_code, res_val, _ = fpayload
                if act_code == 0 and res_val is not None:
                    adjoints.setdefault(res_val, []).append(gradient)
                    adjoints.setdefault(start_step + plan.input_count, []).append(gradient)
                    continue
                if act_code == 1 and res_val is None:
                    d_pre = empty(layer.output_shape, "float32")
                    out_val = run.values[index + plan.input_count]
                    rkey = ("relu_vjp", layer.output_shape)
                    rprog = plan._aux_programs.get(rkey)
                    if rprog is None:
                        rprog = plan._aux_programs[rkey] = plan._prepare(p.relu_vjp, (out_val, gradient, d_pre))
                    operations.append(_Operation(rprog, (out_val, gradient, d_pre)))
                    adjoints.setdefault(start_step + plan.input_count, []).append(d_pre)
                    continue

        if index + plan.input_count not in adjoints or layer.kind in _STOP_GRADIENT:
            continue
        gradient = _combine_gradients(adjoints.pop(index + plan.input_count), plan.add, empty, operations)
        if layer.kind == "add":
            for source in layer.inputs:
                adjoints.setdefault(source, []).append(gradient)
            continue
        if layer.kind == "cast":
            src_dt = resolve_dtype(plan._value_dtype(layer.inputs[0]))
            dst_dt = resolve_dtype(layer.dtype)
            if src_dt.is_floating_point and dst_dt.is_floating_point:
                adjoints.setdefault(layer.inputs[0], []).append(gradient)
            continue
        if layer.kind in _VALUE_KINDS:
            inputs = tuple(run.values[i] for i in layer.inputs)
            in_shapes = plan._layer_input_shapes[index]
            if plan._specialized_gpu and layer.kind == "matmul":
                da_buf = empty(in_shapes[0], "float32")
                db_buf = empty(in_shapes[1], "float32")
                k_da, g_da = plan._gpu_bwd_static[index, "mm_da"]
                k_db, g_db = plan._gpu_bwd_static[index, "mm_db"]
                operations.append(_Operation(k_da, _NativeDispatchParams((gradient, inputs[1], da_buf, *g_da))))
                operations.append(_Operation(k_db, _NativeDispatchParams((inputs[0], gradient, db_buf, *g_db))))
                adjoints.setdefault(layer.inputs[0], []).append(da_buf)
                adjoints.setdefault(layer.inputs[1], []).append(db_buf)
                continue
            if plan._specialized_gpu and layer.kind == "grid_sample":
                dx_buf = empty(in_shapes[0], "float32")
                dgrid_buf = empty(in_shapes[1], "float32")
                dx_u32, borrowed = gpu._as_u32_word_view(dx_buf)
                track_fn = getattr(empty, "_track", None)
                if borrowed and track_fn is not None:
                    track_fn(dx_u32)
                k_gs, g_gs = plan._gpu_bwd_static[index, "gs_dx"]
                operations.append(_Operation(programs[0], (dx_buf,)))
                operations.append(_Operation(k_gs, _NativeDispatchParams((inputs[1], gradient, dx_u32, *g_gs))))
                operations.append(_Operation(programs[2], (inputs[0], inputs[1], gradient, dgrid_buf)))
                adjoints.setdefault(layer.inputs[0], []).append(dx_buf)
                adjoints.setdefault(layer.inputs[1], []).append(dgrid_buf)
                continue
            pulls = _value_pulls(layer, inputs, gradient, empty, input_shapes=in_shapes)
            for program, (side, _, params, _) in zip(programs, pulls, strict=True):
                operations.append(_Operation(program, params))
                if side is not None:
                    adjoints.setdefault(layer.inputs[side], []).append(params[-1])
            continue
        source = layer.inputs[0]
        before = run.values[source]
        if layer.kind == "parameter":
            if layer.weight in grad_parameters:
                gradients.setdefault(layer.weight, []).append(gradient)
            continue
        if layer.kind == "embedding":
            if layer.weight in grad_parameters:
                dw = empty(run.state[layer.weight].shape)
                if plan._specialized_gpu and layer.options[1:] == ("scatter",):
                    kernel, groups = plan._gpu_bwd_static[index, "embedding_dw"]
                    raw_dw, borrowed = gpu._as_u32_word_view(dw)
                    track = getattr(empty, "_track", None)
                    if borrowed and track is not None:
                        track(raw_dw)
                    operations.append(_Operation(programs[1], (dw,)))
                    operations.append(_Operation(kernel, _NativeDispatchParams((before, gradient, raw_dw, *groups))))
                else:
                    operations.append(_Operation(programs[1], (before, gradient, dw)))
                gradients.setdefault(layer.weight, []).append(dw)
            continue
        dx = empty(layer.input_shape, "float32")
        if layer.kind in ("rms_norm", "layer_norm"):
            centered = layer.kind == "layer_norm"
            norm_size, _ = layer.options
            rows = math.prod(layer.input_shape) // norm_size
            weight = run.state[layer.weight]
            want_weight_grad = layer.weight in grad_parameters
            want_bias_grad = layer.bias in grad_parameters
            if plan._specialized_gpu:
                prefix = "ln" if centered else "rms"
                stats = tuple(empty((rows,)) for _ in range(2 if centered else 1)) if want_weight_grad else ()
                dx_role = f"{prefix}_dx_stats" if want_weight_grad else f"{prefix}_dx"
                kernel, groups = plan._gpu_bwd_static[index, dx_role]
                operations.append(_Operation(kernel, _NativeDispatchParams((before, weight, gradient, dx, *stats, *groups))))
                if want_weight_grad:
                    dw = empty(weight.shape)
                    kernel, groups = plan._gpu_bwd_static[index, f"{prefix}_dw"]
                    operations.append(_Operation(kernel, _NativeDispatchParams((before, gradient, *stats, dw, *groups))))
                    gradients.setdefault(layer.weight, []).append(dw)
                if want_bias_grad:
                    db = empty(run.state[layer.bias].shape)
                    kernel, groups = plan._gpu_bwd_static[index, "ln_db"]
                    operations.append(_Operation(kernel, _NativeDispatchParams((gradient, db, *groups))))
                    gradients.setdefault(layer.bias, []).append(db)
            else:
                stats = tuple(empty((rows,)) for _ in range(4 if centered else 2))
                operations.append(_Operation(programs[0], (before, weight, gradient, *stats)))
                operations.append(_Operation(programs[1], (before, weight, gradient, *stats, dx)))
                if want_weight_grad:
                    dw = empty(weight.shape)
                    normalization_stats = stats[:2] if centered else stats[:1]
                    operations.append(_Operation(programs[2], (before, gradient, *normalization_stats, dw)))
                    gradients.setdefault(layer.weight, []).append(dw)
                if want_bias_grad:
                    db = empty(run.state[layer.bias].shape)
                    operations.append(_Operation(programs[3], (gradient, db)))
                    gradients.setdefault(layer.bias, []).append(db)
        elif layer.kind in _PARAMETER_OPS:
            weight = run.state[layer.weight]
            if plan._specialized_gpu and layer.kind in ("linear", "conv2d", "conv3d"):
                prefix = "lin" if layer.kind == "linear" else "conv"
                kernel, groups = plan._gpu_bwd_static[index, f"{prefix}_dx"]
                operations.append(_Operation(kernel, _NativeDispatchParams((gradient, weight, dx, *groups))))
                if layer.weight in grad_parameters:
                    dw = empty(plan.definition.parameters[layer.weight].shape)
                    kernel, groups = plan._gpu_bwd_static[index, f"{prefix}_dw"]
                    operands = (gradient, before) if layer.kind == "linear" else (before, gradient)
                    operations.append(_Operation(kernel, _NativeDispatchParams((*operands, dw, *groups))))
                    gradients.setdefault(layer.weight, []).append(dw)
                if layer.bias in grad_parameters:
                    db = empty(plan.definition.parameters[layer.bias].shape)
                    kernel, groups = plan._gpu_bwd_static[index, f"{prefix}_db"]
                    operations.append(_Operation(kernel, _NativeDispatchParams((gradient, db, *groups))))
                    gradients.setdefault(layer.bias, []).append(db)
            else:
                operations.append(_Operation(programs[0], (weight, gradient, dx)))
                if layer.weight in grad_parameters:
                    dw = empty(plan.definition.parameters[layer.weight].shape)
                    operations.append(_Operation(programs[1], (before, gradient, dw)))
                    gradients.setdefault(layer.weight, []).append(dw)
                if layer.bias in grad_parameters:
                    db = empty(plan.definition.parameters[layer.bias].shape)
                    operations.append(_Operation(programs[2], (gradient, db)))
                    gradients.setdefault(layer.bias, []).append(db)
        elif plan._specialized_gpu and layer.kind in ("softmax", "log_softmax"):
            k_ub, g_ub = plan._gpu_bwd_static[index, "unary_bwd"]
            operations.append(_Operation(k_ub, _NativeDispatchParams((run.values[index + plan.input_count], gradient, dx, *g_ub))))
        elif plan.device == "gpu" and _UNARY[layer.kind].local_ad:
            seed = empty(gradient.shape)
            operations.append(_Operation(None, (gradient, seed), copy=True))
            operations.append(_Operation(plan.zero, (dx,)))
            operations.append(_Operation(programs[0], (before, run.values[index + plan.input_count], dx, seed), True))
        else:
            primal = run.values[index + plan.input_count] if _UNARY[layer.kind].output_gradient else before
            operations.append(_Operation(programs[0], (primal, gradient, dx)))
        adjoints.setdefault(source, []).append(dx)
    return ([(parameters[slot], values) for slot, values in gradients.items()],
            [(value, adjoints[index]) for index, value in enumerate(run.inputs)
             if value.requires_grad and index in adjoints])


def _backward_work(run, cotangents, facts, empty, *, clear_grad=False):
    """One gradient recipe for managed bindings and storage-free service analysis."""
    input_ids = {id(value) for value in run.inputs}
    previous = {id(destination): value if not clear_grad or id(destination) in input_ids else None
                for destination, value in facts}
    operations, contributions = [], {}
    parameters, inputs = _pullback_work(run, cotangents, previous, empty, operations)
    for destination, values in (*parameters, *inputs):
        if id(destination) in previous:
            value = _combine_gradients(values, run.plan.add, empty, operations)
            _append_gradients(contributions, destination, (value,))
    updates = list(_gradient_updates(contributions, previous, run.plan.add, empty, operations, plan=run.plan))
    return operations, updates


def _invocation_graph(sources, *, scope=None):
    """Identify the producer runs and leaf destinations reachable from these outputs."""
    pending = list(sources)
    outputs, dependencies, leaves = {}, {}, {}
    while pending:
        run, output_index = pending.pop()
        operands = run.inputs
        if run.consumed or operands is None:
            raise RuntimeError("backward execution is already consumed")
        plan = run.plan
        result = plan._result_spec(output_index)
        visited = outputs.setdefault(run, {})
        if result.index in visited:
            continue
        visited[result.index] = None
        producers = dependencies.setdefault(run, {})
        for index, (value, spec) in enumerate(zip(operands, plan.inputs)):
            if not spec.requires_grad or index not in result.backward_values:
                continue
            producer = value._run
            if producer is None or (scope is not None and producer.jvp_scope is not scope):
                leaves[id(value)] = value
            else:
                producers[producer] = None
                pending.append((producer, value._value_index))
        if not run.explicit_state:
            for (_, parameter), tracked in zip(plan.root._named, result.grad_parameters):
                if tracked:
                    leaves[id(parameter)] = parameter
    order = tuple(TopologicalSorter(dependencies).static_order())
    return order, outputs, leaves


def _check_gradient_run(run, action="backward"):
    plan = run.plan
    plan._check_current()
    if (run.consumed or (not run.explicit_state and plan.root._state is not run.state)
            or any(value.requires_grad != spec.requires_grad for value, spec in zip(run.inputs, plan.inputs))):
        raise RuntimeError(f"{action} execution is already consumed or its parameter state has changed")


def _reverse_runs(sources, *, inputs=None, allow_unused=False):
    """Collect cotangents at each invocation and submit their VJPs as one Work cursor."""
    sources = tuple(sources)
    forward_order, outputs, leaves = _invocation_graph((run, cotangent.output_index) for run, cotangent in sources)
    order = forward_order[::-1]
    requested_ids = None if inputs is None else {id(v) for v in inputs}
    eager_bridges = tuple(
        v
        for v in leaves.values()
        if getattr(v, "_grad_fn", None) is not None and (requested_ids is None or id(v) not in requested_ids)
    )
    eager_bridge_ids = {id(v) for v in eager_bridges}
    roots = {id(run.plan.root): run.plan.root for run in order}
    bridge_pairs: list[tuple[Tensor, Tensor]] = []
    direct_results = None
    with ExitStack() as locks:
        for identity in sorted(roots):
            locks.enter_context(roots[identity]._lock)
        for run in order:
            _check_gradient_run(run)
        _check_storage(tuple(run.values[index] for run, indices in outputs.items() for index in indices))
        if inputs is None:
            direct_leaves = tuple(v for v in leaves.values() if id(v) not in eager_bridge_ids)
            facts = (*_grad_facts(direct_leaves), *((v, None) for v in eager_bridges))
        else:
            if not allow_unused and not eager_bridges and any(id(value) not in leaves for value in inputs):
                raise RuntimeError("a requested input was unused in the outputs; set allow_unused=True to return its missing gradient")
            direct_inputs = tuple(v for v in inputs if id(v) in leaves)
            facts = (*((value, None) for value in direct_inputs), *((v, None) for v in eager_bridges))
        previous = {id(destination): value for destination, value in facts}
        storage, seeds, operations = [], [], []
        pending, contributions, updates = {}, {}, {}
        completed = False
        device = order[0].plan.device

        def empty(shape, dtype="float32"):
            value = _empty(shape, device, dtype)
            storage.append(value)
            return value

        empty._track = storage.append

        try:
            for run, cotangent in sources:
                if cotangent.seed is not None:
                    seed = cotangent.seed.view(readonly=True)
                    seeds.append(seed)
                    cotangent = replace(cotangent, seed=seed)
                if cotangent.multiplier is not None:
                    multiplier = cotangent.multiplier.view(readonly=True)
                    seeds.append(multiplier)
                    cotangent = replace(cotangent, multiplier=multiplier)
                pending.setdefault(run, []).append(cotangent)
            for run in order:
                cotangents = pending.pop(run)
                plan = run.plan
                for cotangent in cotangents:
                    plan._prepare_backward(run.values, run.state, cotangent.target,
                                           objective=cotangent.objective, output_index=cotangent.output_index)
                parameters, operands = _pullback_work(run, cotangents, previous, empty, operations)
                for destination, values in parameters:
                    value = _combine_gradients(values, plan.add, empty, operations)
                    _append_gradients(contributions, destination, (value,))
                for operand, values in operands:
                    producer = operand._run
                    if producer is not None:
                        pending.setdefault(producer, []).extend(
                            _Cotangent(operand._value_index, seed=value) for value in values)
                    elif id(operand) in previous:
                        value = _combine_gradients(values, plan.add, empty, operations)
                        _append_gradients(contributions, operand, (value,))
            for destination, value in _gradient_updates(contributions, previous, order[0].plan.add, empty, operations, plan=order[0].plan):
                updates[id(destination)] = (
                    destination,
                    Tensor._from_buffer(value, destination.shape, dtype_desc=destination._dtype_desc),
                )
            values = (value for run in order for value in run.values[run.plan.input_count:])
            cursor = _bind_cursor(operations, private=(*storage, *values),
                                  retained=(value._data for _, value in updates.values()))
            programs = tuple(dict.fromkeys(operation.program for operation in operations if operation.program is not None))
            _execute_work(cursor, device, programs)
            if inputs is None:
                for run in order:
                    _check_gradient_run(run)
                direct_facts = tuple((d, g) for d, g in facts if id(d) not in eager_bridge_ids)
                if not _grads_current(direct_facts):
                    raise RuntimeError("backward gradient bindings changed before publication")
                for destination, value in updates.values():
                    if id(destination) in eager_bridge_ids:
                        bridge_pairs.append((destination, value))
                    else:
                        destination._grad = value
            else:
                for destination, value in updates.values():
                    if id(destination) in eager_bridge_ids:
                        bridge_pairs.append((destination, value))
                direct_results = {
                    identity: val for identity, (_, val) in updates.items() if identity not in eager_bridge_ids
                }
            completed = True
        finally:
            if not completed:
                p.retire((value._data for _, value in updates.values()))
            targets = (cotangent.target._data for _, cotangent in sources if cotangent.target is not None)
            p.retire((*storage, *seeds, *targets))
            for run in order:
                run.retire()

    if inputs is None:
        if bridge_pairs:
            from ._autograd_tape import run_tape_backward

            run_tape_backward(
                tuple(b_out for b_out, _ in bridge_pairs),
                tuple(b_grad for _, b_grad in bridge_pairs),
                accumulate_leaf_grads=True,
                allow_unused=True,
            )
        return None

    assert direct_results is not None
    bridged_grads = (None,) * len(inputs)
    if bridge_pairs:
        from ._autograd_tape import run_tape_backward

        bridged_grads = run_tape_backward(
            tuple(b_out for b_out, _ in bridge_pairs),
            tuple(b_grad for _, b_grad in bridge_pairs),
            inputs=inputs,
            accumulate_leaf_grads=False,
            allow_unused=True,
        )
    merged = []
    for inp, b_grad in zip(inputs, bridged_grads):
        d_grad = direct_results.get(id(inp))
        if d_grad is not None and b_grad is not None:
            merged.append(d_grad + b_grad)
        elif d_grad is not None:
            merged.append(d_grad)
        else:
            merged.append(b_grad)
    if not allow_unused and any(g is None for g in merged):
        raise RuntimeError("a requested input was unused in the outputs; set allow_unused=True to return its missing gradient")
    return tuple(merged)


class _BackwardBindings:
    """One backward's private writes and frozen gradient publication domain."""
    def __init__(self, run, cotangents, facts, *, clear_grad=False):
        self.run, self.facts = run, facts
        self.clear_grad = clear_grad
        self.storage, self.updates, operations = [], [], []
        self.published = False
        def empty(shape, dtype="float32"):
            value = _empty(shape, run.plan.device, dtype, managed=run.managed)
            self.storage.append(value)
            return value

        empty._track = self.storage.append

        try:
            operations, updates = _backward_work(run, cotangents, facts, empty, clear_grad=clear_grad)
            self.updates = [
                (destination, Tensor._from_buffer(value, destination.shape, dtype_desc=destination._dtype_desc))
                for destination, value in updates
            ]
            self.cursor = _bind_cursor(operations, private=(*self.storage, *run.values[run.plan.input_count:]),
                                       retained=(value._data for _, value in self.updates))
        except BaseException:
            self.retire(flush=False)  # Candidate binding has never submitted work.
            operations.clear()
            raise

    def commit(self):
        run, root = self.run, self.run.plan.root
        with root._lock:
            run.plan._check_current()
            if (root._state is not run.state or not _grads_current(self.facts)
                    or any(value.requires_grad != spec.requires_grad for value, spec in zip(run.inputs, run.plan.inputs))):
                raise RuntimeError("backward parameter/gradient bindings changed before publication")
            if run.managed:
                for _, value in self.updates:
                    value._data._publish_storage()
            if self.clear_grad:
                for _, parameter in root._named:
                    parameter._grad = None
            for destination, value in self.updates:
                destination._grad = value
            self.published = True

    def retire(self, *, flush=True):
        p.retire(self.storage, flush=flush)
        if not self.published:
            p.retire((value._data for _, value in self.updates), flush=flush)
        self.storage.clear()
        self.updates.clear()
        self.cursor = None
        self.run = self.facts = None


class _Run:
    """One execution's storage and operation cursor, never an executor or queue."""
    def __init__(self, plan, state, inputs, values, *, retain_for_backward, managed,
                 borrowed=(), explicit_state=False, saved_for_backward=None):
        self.plan, self.state, self.inputs, self.values = plan, state, inputs, values
        self.explicit_state = explicit_state
        # Runs from outside the transformed callable are captured constants.
        self.jvp_scope = _jvp_scope.get()
        self._borrowed = frozenset(id(value) for value in borrowed)
        self.managed = managed
        self.output_index = None
        from ._random import _current_random_state
        keys = (_current_random_state().reserve_many(tuple(count for _, count in plan.random_layers))
                if plan.random_layers else ())
        self.random_keys = {index:key for (index, _), key in zip(plan.random_layers, keys)}
        retained = set(plan.result_specs)
        if retain_for_backward:
            retained.update(plan._compute_saved_for_backward_ids() if saved_for_backward is None else saved_for_backward)
            retained.update(
                index + plan.input_count
                for index, layer in enumerate(plan.layers)
                if layer.kind in _UNARY and plan.device == "gpu" and _UNARY[layer.kind].local_ad
            )
        private = {index:value for index,value in enumerate(values) if index >= plan.input_count
                   and id(value) not in self._borrowed}
        def release(indices):
            p.retire((private.pop(index) for index in indices if index in private), flush=False)
        self.cursor = _WorkCursor((_Operation(program, bind(self)) for program, bind in plan._forward_bindings),
                                 retained=retained, release=release, graph=plan.forward_graph)
        self.consumed = False
        self.phase = "forward"
        self.optimizer = self.target = self.update_spec = self.loss_output = None
        self.objective, self.loss_scratch = "mse", []
        self.clear_grad = False
        self.backward_bindings = self.step_bindings = None
        self.grad_facts = ()
        self.record_loss = self.grad_published = False
        self.published_state = None
        self.training_gradients = ()
        self._storage_cursor = None
        self._storage_groups = ()
        self._flash_lse = None
        self._fused_backward = None

    @property
    def owned_values(self):
        return (value for value in self.values if id(value) not in self._borrowed)

    @property
    def completed_end(self):
        return self.cursor.completed_end

    def _complete_range(self, end, count):
        self.cursor.complete_range(end, count)

    def _current(self):
        root = self.plan.root
        expected = self.state if self.published_state is None else self.published_state
        return (self.plan._is_current() and root._state is expected
                and (self.optimizer is None or (root._optimizer() is self.optimizer and _grads_current(self.grad_facts)
                     and (self.published_state is not None or self.optimizer._state is self.update_spec.state))))

    def _begin_backward(self):
        p.retire(self.loss_scratch, flush=False)
        self.loss_scratch.clear()
        cotangents = (_Cotangent(self.output_index, target=self.target, objective=self.objective),)
        self.backward_bindings = _BackwardBindings(self, cotangents, self.grad_facts, clear_grad=self.clear_grad)
        self.cursor = self.backward_bindings.cursor
        self.phase = "backward"

    def _begin_loss(self):
        values = []

        def empty(shape):
            value = _empty(shape, self.plan.device, managed=self.managed)
            values.append(value)
            return value

        try:
            result = self.plan._result_spec(self.output_index)
            output = empty(())
            operations = self.plan._loss_operations(self.values[result.index], self.target, output, empty,
                                                    objective=self.objective, output_shape=result.shape)
            scratch = values[1:]
            self.cursor = _bind_cursor(operations, private=scratch, retained=(output,))
        except BaseException:
            p.retire(values, flush=False)
            raise
        self.loss_output, self.loss_scratch = output, scratch
        self.phase = "loss"

    def _begin_update(self):
        backward = self.backward_bindings
        if not backward.published:
            backward.commit()
            self.grad_published = True
            self.training_gradients = tuple(value._data for _, value in backward.updates)
            self.grad_facts = _grad_facts(self.optimizer._params)
            lse_vals = tuple((self._flash_lse or {}).values())
            p.retire((*self.values, *lse_vals, None if self.target is None else self.target._data), flush=False)
            self.values, self.target = (), None
            if self._flash_lse:
                self._flash_lse.clear()
        self.step_bindings = self.optimizer._bind_step((self.state,), self.grad_facts, self.update_spec,
                                                       managed=self.managed, root=self.plan.root)
        backward.retire(flush=False)
        self.backward_bindings = None
        self.cursor = self.step_bindings.cursor
        self.phase = "update"

    def _next_operation(self):
        while self.cursor.current() is None:
            if self.optimizer is None or self.phase in ("ready_to_commit", "complete"):
                return None
            with self.plan.root._lock:
                if not self._current():
                    raise RuntimeError("training parameter/gradient bindings changed")
                if self.phase == "forward" and self.record_loss:
                    self._begin_loss()
                elif self.phase in ("forward", "loss"):
                    self._begin_backward()
                elif self.phase == "backward":
                    self._begin_update()
                elif self.phase == "update":
                    # Finishing candidates does not publish parameters. The owner
                    # still needs credit and publication eligibility in _publish.
                    self.phase = "ready_to_commit"
        return self.cursor.current()

    def live_values(self):
        values = [*self.values, *(self._flash_lse or {}).values(), *self.state, self.loss_output, *self.loss_scratch, *self.cursor.carry]
        if self.target is not None:
            values.append(self.target._data)
        values.extend(value._data for _, value in self.grad_facts if value is not None)
        if self.backward_bindings is not None:
            values.extend(self.backward_bindings.storage)
        if self.step_bindings is not None:
            values.extend(self.step_bindings.live_values())
        return values

    def storage_groups(self):
        # Each phase binds its complete work set once. Weak native endpoints
        # observe retirement and allocation replacement without a Python scan.
        from infernux.compute import _StorageGroup

        if self._storage_cursor is not self.cursor:
            self._storage_groups = (_StorageGroup(self.live_values()), _StorageGroup(self.private_values()))
            self._storage_cursor = self.cursor
        return self._storage_groups

    def private_values(self):
        values = [
            *self.values[self.plan.input_count:],
            *(self._flash_lse or {}).values(),
            self.loss_output,
            *self.loss_scratch,
            *self.training_gradients,
            *self.cursor.carry,
        ]
        if self.backward_bindings is not None:
            values.extend(self.backward_bindings.storage)
        if self.step_bindings is not None:
            values.extend(self.step_bindings.pending)
        return values

    def retire(self, *, flush=True):
        """Only after the accepted native ticket has actually retired."""
        self.cursor.retire()
        if self.backward_bindings is not None:
            self.backward_bindings.retire(flush=flush)
        if self.step_bindings is not None:
            self.step_bindings.retire(flush=flush)
        lse_vals = tuple((self._flash_lse or {}).values())
        p.retire((*self.owned_values, *lse_vals, self.loss_output, *self.loss_scratch, None if self.target is None else self.target._data), flush=flush)
        if self._flash_lse:
            self._flash_lse.clear()
        self.values = ()
        self.state = self.inputs = self.target = self.loss_output = None
        self.cursor = self.backward_bindings = self.step_bindings = None
        self.optimizer = self.update_spec = None
        self.grad_facts = ()
        self.training_gradients = ()
        self._storage_cursor = None
        self._storage_groups = ()
        self.loss_scratch.clear()
        self.consumed = True

    def backward(self, target=None, *, objective="mse", output_index=None):
        if target is not None:
            target = self.plan._target(target, objective, output_index=output_index)
        self._reverse((_Cotangent(output_index, target=target, objective=objective),))

    def _reverse(self, cotangents, *, inputs=None, allow_unused=False):
        return _reverse_runs(((self, cotangent) for cotangent in cotangents), inputs=inputs, allow_unused=allow_unused)
