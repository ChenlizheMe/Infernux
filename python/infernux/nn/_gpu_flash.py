"""Build the static and eager ABI variants of the same attention kernels."""

from functools import cache

from ._gpu_slang import builtin_slang
from ._gpu_tensor_kernels import _slang_push_meta_decl


@cache
def _flash_source(
    stage: str,
    lanes: int,
    *,
    static: bool = False,
    capacity: int = 0,
    tile: int = 0,
    query_type: int = 0,
    key_type: int = 0,
    value_type: int = 0,
    output_type: int = 0,
    grad_type: int = 0,
    mask_type: int = 0,
    output_aligned: bool = True,
    key_aligned: bool = True,
    value_aligned: bool = True,
    write_lse: bool = False,
    use_shuffle: bool = False,
) -> str:
    delta = stage == "delta"
    key_value = stage == "key_value"
    defines = {
        "STATIC": int(static),
        "BACKWARD": int(stage == "query_gradient"),
        "KEY_VALUE": int(key_value),
        "DELTA": int(delta),
        "LANES": lanes,
        "SHUFFLE": int(use_shuffle),
        "CAPACITY": capacity,
        "TILE": tile,
        "QUERY_TYPE": query_type,
        "KEY_TYPE": key_type,
        "VALUE_TYPE": value_type,
        "OUTPUT_TYPE": output_type,
        "GRAD_TYPE": grad_type,
        "MASK_TYPE": mask_type,
        "OUTPUT_ALIGNED": int(output_aligned),
        "KEY_ALIGNED": int(key_aligned),
        "VALUE_ALIGNED": int(value_aligned),
        "WRITE_LSE": int(write_lse),
    }
    header = "".join(f"#define FA_{name} {value}\n" for name, value in defines.items())
    metadata = "import inx_specialization;\n" if static else _slang_push_meta_decl(1 if delta else 4)
    io = "" if static else builtin_slang("tensor_io")
    kernel = "flash_delta" if delta else "flash_key_value" if key_value else "flash_query"
    return (header + metadata + io + '\n#line 1 "NN/flash_common.slang"\n'
            + builtin_slang("flash_common") + f'\n#line 1 "NN/{kernel}.slang"\n' + builtin_slang(kernel))


def build_static_flash_source(stage, lanes, *, write_lse=False, use_shuffle=False):
    return _flash_source(stage, lanes, static=True, write_lse=write_lse, use_shuffle=use_shuffle)


def _build_slang_flash_fwd(d_cap, t_d, bc, *, dt_q=0, dt_k=0, dt_v=0, dt_o=0, dt_m=0,
                           even_dv=True, use_shuffle=False):
    return _flash_source("forward", t_d, capacity=d_cap, tile=bc, query_type=dt_q, key_type=dt_k,
                         value_type=dt_v, output_type=dt_o, mask_type=dt_m, output_aligned=even_dv,
                         use_shuffle=use_shuffle)


def _build_slang_flash_delta(dt_o=0, dt_do=0, *, use_shuffle=False):
    return _flash_source("delta", 16, output_type=dt_o, grad_type=dt_do, use_shuffle=use_shuffle)


def _build_slang_flash_bwd_dq(d_cap, t_d, bc, *, dt_q=0, dt_k=0, dt_v=0, dt_do=0, dt_m=0,
                              even_d=True, use_shuffle=False):
    return _flash_source("query_gradient", t_d, capacity=d_cap, tile=bc, query_type=dt_q, key_type=dt_k,
                         value_type=dt_v, output_type=dt_q, grad_type=dt_do, mask_type=dt_m,
                         output_aligned=even_d, use_shuffle=use_shuffle)


def _build_slang_flash_bwd_dkv(d_cap, t_d, bc, *, dt_q=0, dt_k=0, dt_v=0, dt_do=0, dt_m=0,
                               even_d=True, even_dv=True, use_shuffle=False):
    return _flash_source("key_value", t_d, capacity=d_cap, tile=bc, query_type=dt_q, key_type=dt_k,
                         value_type=dt_v, grad_type=dt_do, mask_type=dt_m, key_aligned=even_d,
                         value_aligned=even_dv, use_shuffle=use_shuffle)
