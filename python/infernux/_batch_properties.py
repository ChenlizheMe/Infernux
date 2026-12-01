"""CPU and GPU Buffer/Tensor destinations and deferred capture for the batch property API."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod
import weakref

import numpy as np

from infernux import batch, compute
from infernux.compute import Buffer


_HINGE_MOTION = ("current_angle", "current_angular_velocity")
_BODY_PROPERTIES = {
    "position": ("position", (3,)),
    "rotation": ("rotation", (4,)),
    "velocity": ("linear_velocity", (3,)),
    "linear_velocity": ("linear_velocity", (3,)),
    "angular_velocity": ("angular_velocity", (3,)),
    "world_center_of_mass": ("center_of_mass", (3,)),
    "inverse_mass": ("inverse_mass", (3,)),
    "inverse_inertia": ("inverse_inertia", (3, 3)),
}
_BODY_MOTION_RESET_MAP = {
    "position": "position",
    "rotation": "rotation",
    "velocity": "linear_velocity",
    "linear_velocity": "linear_velocity",
    "angular_velocity": "angular_velocity",
}
_MATERIAL_FLOATS = {
    "Float": ((), "float"),
    "Float2": ((2,), "vector2"),
    "Float3": ((3,), "vector3"),
    "Float4": ((4,), "vector4"),
    "Color": ((4,), "color"),
}
_MATERIAL_LAYOUTS = {
    **{kind: (shape, "float32") for kind, (shape, _) in _MATERIAL_FLOATS.items()},
    "Bool": ((), "uint32"),
    "Int": ((), "int32"),
    "UInt": ((), "uint32"),
    "Mat3": ((3, 3), "float32"),
    "Mat4": ((4, 4), "float32"),
}

# CDS DataType codes backed by 4-byte words suitable for direct GPU mirror gather/scatter.
_CDS_WORD_WIDTHS = {
    3: 2,   # Vec2 (2 x f32)
    4: 3,   # Vec3 (3 x f32)
    5: 4,   # Vec4 / Color (4 x f32)
    6: 1,   # Float32
    7: 1,   # Int32
    8: 1,   # UInt32
    16: 16, # Mat4 (16 x f32)
}

_SLANG_CDS_GATHER_WORDS = r"""
[[vk::binding(0, 0)]] StructuredBuffer<uint> col_words;
[[vk::binding(1, 0)]] StructuredBuffer<uint> local_slots;
[[vk::binding(2, 0)]] StructuredBuffer<uint> out_rows;
[[vk::binding(3, 0)]] StructuredBuffer<int> meta;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> dst_words;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x;
    uint total = uint(meta[0]);
    if (idx >= total) return;
    uint width = uint(meta[1]);
    uint r = idx / width;
    uint w = idx % width;
    uint slot = local_slots[r];
    uint dst_r = out_rows[r];
    dst_words[dst_r * width + w] = col_words[slot * width + w];
}
"""

_SLANG_CDS_GATHER_STRIDED = r"""
[[vk::binding(0, 0)]] StructuredBuffer<uint> col_words;
[[vk::binding(1, 0)]] StructuredBuffer<uint> local_slots;
[[vk::binding(2, 0)]] StructuredBuffer<uint> out_rows;
[[vk::binding(3, 0)]] StructuredBuffer<int> meta;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> dst_words;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x;
    uint total = uint(meta[0]);
    if (idx >= total) return;
    uint width = uint(meta[1]);
    uint dst_stride = uint(meta[2]);
    uint dst_base = uint(meta[3]);
    uint r = idx / width;
    uint w = idx % width;
    uint slot = local_slots[r];
    uint dst_r = out_rows[r];
    dst_words[dst_base + dst_r * dst_stride + w] = col_words[slot * width + w];
}
"""

_SLANG_CDS_SCATTER_WORDS = r"""
[[vk::binding(0, 0)]] StructuredBuffer<uint> src_words;
[[vk::binding(1, 0)]] StructuredBuffer<uint> local_slots;
[[vk::binding(2, 0)]] StructuredBuffer<uint> src_rows;
[[vk::binding(3, 0)]] StructuredBuffer<int> meta;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> col_words;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x;
    uint total = uint(meta[0]);
    if (idx >= total) return;
    uint width = uint(meta[1]);
    uint src_stride = uint(meta[2]);
    uint src_base = uint(meta[3]);
    uint r = idx / width;
    uint w = idx % width;
    uint slot = local_slots[r];
    uint src_r = src_rows[r];
    col_words[slot * width + w] = src_words[src_base + src_r * src_stride + w];
}
"""

_SLANG_CDS_SCATTER_MASKED = r"""
[[vk::binding(0, 0)]] StructuredBuffer<uint> src_words;
[[vk::binding(1, 0)]] StructuredBuffer<uint> local_slots;
[[vk::binding(2, 0)]] StructuredBuffer<uint> src_rows;
[[vk::binding(3, 0)]] StructuredBuffer<uint> mask_words;
[[vk::binding(4, 0)]] StructuredBuffer<int> meta;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> col_words;

bool load_mask_truth(uint idx, uint byte_base, uint elem_bytes)
{
    uint b_pos = byte_base + idx * elem_bytes;
    if (elem_bytes == 1u)
        return ((mask_words[b_pos >> 2u] >> ((b_pos & 3u) * 8u)) & 0xFFu) != 0u;
    if (elem_bytes == 2u)
        return ((mask_words[b_pos >> 2u] >> ((b_pos & 2u) * 8u)) & 0xFFFFu) != 0u;
    if (elem_bytes == 8u)
    {
        uint w0 = mask_words[b_pos >> 2u];
        uint w1 = mask_words[(b_pos >> 2u) + 1u];
        return (w0 | w1) != 0u;
    }
    return mask_words[b_pos >> 2u] != 0u;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x;
    uint total = uint(meta[0]);
    if (idx >= total) return;
    uint width = uint(meta[1]);
    uint src_stride = uint(meta[2]);
    uint src_base = uint(meta[3]);
    uint mask_byte_base = uint(meta[4]);
    uint mask_elem_bytes = uint(meta[5]);
    uint r = idx / width;
    uint w = idx % width;
    uint src_r = src_rows[r];
    if (!load_mask_truth(src_r, mask_byte_base, mask_elem_bytes))
        return;
    uint slot = local_slots[r];
    col_words[slot * width + w] = src_words[src_base + src_r * src_stride + w];
}
"""

_SLANG_CDS_SCATTER_INDEXED = r"""
[[vk::binding(0, 0)]] StructuredBuffer<uint> src_words;
[[vk::binding(1, 0)]] StructuredBuffer<uint> target_slots;
[[vk::binding(2, 0)]] StructuredBuffer<uint> idx_words;
[[vk::binding(3, 0)]] StructuredBuffer<int> meta;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> col_words;

int load_index_val(uint pos, uint byte_base, uint elem_bytes)
{
    uint w_off = (byte_base >> 2u) + pos * (elem_bytes >> 2u);
    return int(idx_words[w_off]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x;
    uint total = uint(meta[0]);
    if (idx >= total) return;
    uint width = uint(meta[1]);
    uint src_stride = uint(meta[2]);
    uint src_base = uint(meta[3]);
    uint idx_byte_base = uint(meta[4]);
    uint idx_elem_bytes = uint(meta[5]);
    int n_targets = meta[6];
    uint src_is_full = uint(meta[7]);
    uint sel_pos = idx / width;
    uint w = idx % width;
    int t_idx = load_index_val(sel_pos, idx_byte_base, idx_elem_bytes);
    if (t_idx < 0)
        t_idx += n_targets;
    if (t_idx < 0 || t_idx >= n_targets)
        return;
    uint slot = target_slots[uint(t_idx)];
    if (slot == 0xFFFFFFFFu)
        return;
    uint src_r = src_is_full != 0u ? uint(t_idx) : sel_pos;
    col_words[slot * width + w] = src_words[src_base + src_r * src_stride + w];
}
"""

_SLANG_PACK_COLUMNS = r"""
[[vk::binding(0, 0)]] StructuredBuffer<uint> col_words;
[[vk::binding(1, 0)]] StructuredBuffer<int> meta;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> dst_words;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x;
    uint total = uint(meta[0]);
    if (idx >= total) return;
    uint col_w = uint(meta[1]);
    uint total_w = uint(meta[2]);
    uint col_off = uint(meta[3]);
    uint r = idx / col_w;
    uint c = idx % col_w;
    dst_words[r * total_w + col_off + c] = col_words[idx];
}
"""

_SUPPORTED_BUFFER_DTYPES = {"float32", "int32", "uint32", "int64"}
_CDS_GPU_KERNELS: dict[str, compute.Kernel] = {}
# Key: (host_identity, arena_id, class_id, field_id) -> (weakref(host), Buffer, cap_slots, width_words, last_slots)
_CDS_GPU_MIRRORS: dict[tuple[int, int, int, int], tuple[object, Buffer, int, int, int]] = {}
_CDS_GPU_ROUTE_CACHE: dict[tuple[int, int, bytes, bytes], tuple[object, Buffer, Buffer]] = {}
_CDS_GPU_META_CACHE: dict[tuple[int, tuple[int, ...]], tuple[object, Buffer]] = {}
_CDS_GPU_SYNC_REGISTERED = False


def _has_active_undo_write_barrier() -> bool:
    import sys

    mod = sys.modules.get("infernux.engine.undo")
    if mod is None:
        return False
    undo_cls = getattr(mod, "UndoManager", None)
    if undo_cls is None:
        return False
    mgr = undo_cls.instance()
    return mgr is not None and bool(getattr(mgr, "has_active_write_barrier", False))


def _pull_cds_gpu_mirror_to_cpu(class_id: int, field_id: int, arena_id: int) -> None:
    nat = batch._get_lib()._Infernux
    slot_count = int(nat._cds_arena_slot_count(int(class_id), int(arena_id)))
    if slot_count <= 0:
        return
    for (host_id, a_id, c_id, f_id), entry in list(_CDS_GPU_MIRRORS.items()):
        if a_id != int(arena_id) or c_id != int(class_id) or f_id != int(field_id):
            continue
        host_ref, mirror_buf, _cap, width_words, _last_slots = entry
        host = host_ref()
        if host is None or mirror_buf.closed or mirror_buf._native is None or not mirror_buf._native.belongs_to(host):
            _CDS_GPU_MIRRORS.pop((host_id, a_id, c_id, f_id), None)
            continue
        n_words = min(int(mirror_buf.element_count), slot_count * int(width_words))
        if n_words <= 0:
            continue
        snap = mirror_buf.get_data(offset=0, count=n_words)
        try:
            raw_u8 = np.ascontiguousarray(snap.numpy(copy=False).view(np.uint8))
            nat._cds_import_arena_column(int(class_id), int(field_id), int(arena_id), 0, raw_u8, False)
        finally:
            snap._close(flush=False)
        break


def _ensure_cds_gpu_sync_registered() -> None:
    global _CDS_GPU_SYNC_REGISTERED
    if _CDS_GPU_SYNC_REGISTERED:
        return
    nat = batch._get_lib()._Infernux
    if hasattr(nat, "_cds_set_gpu_sync_callback"):
        nat._cds_set_gpu_sync_callback(_pull_cds_gpu_mirror_to_cpu)
    _CDS_GPU_SYNC_REGISTERED = True


def _get_cached_cds_meta(host, values: tuple[int, ...]) -> Buffer:
    key = (int(host.identity), values)
    entry = _CDS_GPU_META_CACHE.get(key)
    if entry is not None:
        href, buf = entry
        if href() is host and not buf.closed and buf._native is not None and buf._native.belongs_to(host):
            return buf
        if not buf.closed:
            buf._close(flush=False)
        _CDS_GPU_META_CACHE.pop(key, None)
    if len(_CDS_GPU_META_CACHE) >= 256:
        old_key, (_, old_buf) = next(iter(_CDS_GPU_META_CACHE.items()))
        if not old_buf.closed:
            old_buf._close(flush=False)
        _CDS_GPU_META_CACHE.pop(old_key, None)
    buf = Buffer(shape=(len(values),), dtype=np.int32, device="gpu", data=np.asarray(values, dtype=np.int32), host=host)
    _CDS_GPU_META_CACHE[key] = (weakref.ref(host), buf)
    return buf


def _get_cached_cds_route(host, arena_id: int, sub_slots: np.ndarray, row_indices: np.ndarray) -> tuple[Buffer, Buffer]:
    key = (int(host.identity), int(arena_id), sub_slots.tobytes(), row_indices.tobytes())
    entry = _CDS_GPU_ROUTE_CACHE.get(key)
    if entry is not None:
        href, s_buf, r_buf = entry
        if (
            href() is host
            and not s_buf.closed
            and not r_buf.closed
            and s_buf._native is not None
            and s_buf._native.belongs_to(host)
        ):
            return s_buf, r_buf
        if not s_buf.closed:
            s_buf._close(flush=False)
        if not r_buf.closed:
            r_buf._close(flush=False)
        _CDS_GPU_ROUTE_CACHE.pop(key, None)
    if len(_CDS_GPU_ROUTE_CACHE) >= 128:
        old_key, (_, os_b, or_b) = next(iter(_CDS_GPU_ROUTE_CACHE.items()))
        if not os_b.closed:
            os_b._close(flush=False)
        if not or_b.closed:
            or_b._close(flush=False)
        _CDS_GPU_ROUTE_CACHE.pop(old_key, None)
    n_sub = int(sub_slots.size)
    s_buf = Buffer(shape=(max(1, n_sub),), dtype=np.uint32, device="gpu", data=sub_slots, host=host)
    r_buf = Buffer(shape=(max(1, n_sub),), dtype=np.uint32, device="gpu", data=row_indices, host=host)
    _CDS_GPU_ROUTE_CACHE[key] = (weakref.ref(host), s_buf, r_buf)
    return s_buf, r_buf


def _get_cds_kernel(kind: str) -> compute.Kernel:
    kern = _CDS_GPU_KERNELS.get(kind)
    if kern is None:
        if kind == "gather":
            kern = compute.Kernel._from_inline_slang(
                "cds_gather_words",
                _SLANG_CDS_GATHER_WORDS,
                "main",
                None,
                complete_writes=("dst_words",),
            )
        elif kind == "gather_strided":
            kern = compute.Kernel._from_inline_slang(
                "cds_gather_strided",
                _SLANG_CDS_GATHER_STRIDED,
                "main",
                None,
            )
        elif kind == "pack_cols":
            kern = compute.Kernel._from_inline_slang(
                "cds_pack_columns",
                _SLANG_PACK_COLUMNS,
                "main",
                None,
            )
        elif kind == "scatter_masked":
            kern = compute.Kernel._from_inline_slang(
                "cds_scatter_masked",
                _SLANG_CDS_SCATTER_MASKED,
                "main",
                None,
            )
        elif kind == "scatter_indexed":
            kern = compute.Kernel._from_inline_slang(
                "cds_scatter_indexed",
                _SLANG_CDS_SCATTER_INDEXED,
                "main",
                None,
            )
        else:
            kern = compute.Kernel._from_inline_slang("cds_scatter_words", _SLANG_CDS_SCATTER_WORDS, "main", None)
        _CDS_GPU_KERNELS[kind] = kern
    return kern


def _sync_cds_gpu_mirror(host, class_id: int, field_id: int, arena_id: int, width_words: int) -> Buffer:
    _ensure_cds_gpu_sync_registered()
    nat = batch._get_lib()._Infernux
    slot_count = int(nat._cds_arena_slot_count(class_id, arena_id))
    dirty_words = np.asarray(nat._cds_consume_dirty_tiles(class_id, field_id, arena_id), dtype=np.uint64)
    key = (int(host.identity), int(arena_id), int(class_id), int(field_id))
    entry = _CDS_GPU_MIRRORS.get(key)
    mirror_buf = None
    cap_slots = 0
    last_slots = 0
    if entry is not None:
        host_ref, prev_buf, prev_cap, prev_w, prev_slots = entry
        if (
            host_ref() is host
            and prev_w == width_words
            and not prev_buf.closed
            and prev_buf._native is not None
            and prev_buf._native.belongs_to(host)
        ):
            mirror_buf = prev_buf
            cap_slots = prev_cap
            last_slots = prev_slots
        else:
            if not prev_buf.closed:
                prev_buf._close(flush=False)
            _CDS_GPU_MIRRORS.pop(key, None)

    req_slots = max(1, slot_count)
    if mirror_buf is None or cap_slots < req_slots or slot_count < last_slots:
        if mirror_buf is not None and not mirror_buf.closed:
            mirror_buf._close(flush=False)
        new_cap = max(64, 1 << (req_slots - 1).bit_length())
        mirror_buf = Buffer._empty(shape=new_cap * width_words, dtype=np.uint32, device="gpu", host=host)
        mirror_buf.zero()
        if slot_count > 0:
            raw = np.asarray(nat._cds_export_arena_column(class_id, field_id, arena_id, 0, slot_count), dtype=np.uint8)
            mirror_buf.set_data(raw.view(np.uint32), offset=0)
        _CDS_GPU_MIRRORS[key] = (weakref.ref(host), mirror_buf, new_cap, width_words, slot_count)
        return mirror_buf

    dirty_tiles = np.flatnonzero(dirty_words)
    if dirty_tiles.size > 0 and slot_count > 0:
        idx = 0
        n_dirty = int(dirty_tiles.size)
        while idx < n_dirty:
            t_start = int(dirty_tiles[idx])
            t_end = t_start
            while idx + 1 < n_dirty and int(dirty_tiles[idx + 1]) == t_end + 1:
                idx += 1
                t_end = int(dirty_tiles[idx])
            idx += 1
            s0 = t_start * 64
            if s0 >= slot_count:
                break
            s1 = min(slot_count, (t_end + 1) * 64)
            raw = np.asarray(nat._cds_export_arena_column(class_id, field_id, arena_id, s0, s1 - s0), dtype=np.uint8)
            mirror_buf.set_data(raw.view(np.uint32), offset=s0 * width_words)
    if slot_count != last_slots:
        _CDS_GPU_MIRRORS[key] = (weakref.ref(host), mirror_buf, cap_slots, width_words, slot_count)
    return mirror_buf


def _names(prop, fields):
    if (prop is None) == (fields is None):
        raise TypeError("specify a property or fields")
    if isinstance(fields, str):
        raise TypeError("fields requires a sequence of property names")
    names = tuple(batch._resolve_property_name(name) for name in ((prop,) if fields is None else fields))
    if not names or len(set(names)) != len(names):
        raise ValueError("batch fields must be nonempty and unique")
    return names


def _targets(targets):
    from infernux.core.material import Material

    if isinstance(targets, batch._get_lib().TransformBatchHandle):
        if targets.is_compact or not len(targets):
            raise ValueError("buffer batches require a nonempty strict Transform batch")
        return targets, "transform"
    objects = (targets,) if isinstance(targets, Material) else tuple(targets)
    if objects and isinstance(objects[0], Material):
        if not all(isinstance(value, Material) for value in objects):
            raise TypeError("material batches require only Material instances")
        return objects, "material"
    batch._validate_targets(objects)
    return objects, "transform" if batch._is_transform_list(objects) else "component"


def _hinge_binding(joints):
    return batch._get_lib()._Infernux._HingeJointBatch([joint._require_cpp_component() for joint in joints])


def _component_layout(metadata):
    shape, dtype = batch._field_shape_dtype(metadata)
    return shape, {"bool": "uint32", "float64": "float32"}.get(dtype.name, dtype.name)


def _material_layout(kind):
    if kind not in _MATERIAL_LAYOUTS:
        raise TypeError(f"material property type {kind} has no fixed numeric Buffer layout")
    return _MATERIAL_LAYOUTS[kind]


def _property_trailing_shape(targets, prop_name: str) -> tuple[int, ...]:
    objs, kind = _targets(targets)
    layout, _ = _read_plan(objs, (prop_name,), kind)
    return layout[prop_name][0]


def _allocate_gpu_destinations(targets, prop, fields):
    from infernux.nn._tensor import Tensor

    names = _names(prop, fields)
    objs, kind = _targets(targets)
    layout, _ = _read_plan(objs, names, kind)
    rows = len(objs)
    values = {}
    for name in names:
        shp, dt_name = layout[name]
        if dt_name in _SUPPORTED_BUFFER_DTYPES:
            values[name] = Buffer._empty(shape=(rows, *(shp or (1,))), dtype=dt_name, device="gpu")
        else:
            values[name] = Tensor.empty((rows, *shp), dtype=dt_name, device="gpu")
    return values[names[0]] if prop is not None else values


def _read_component_plan(targets, names):
    from infernux.components.builtin import HingeJoint, Rigidbody
    from infernux.execution import ClockStamp

    hinge_fields = tuple(name for name in names if isinstance(targets[0], HingeJoint) and name in _HINGE_MOTION)
    body_fields = {name: _BODY_PROPERTIES[name] for name in names
                   if isinstance(targets[0], Rigidbody) and name in _BODY_PROPERTIES}
    ordinary = tuple(name for name in names if name not in hinge_fields and name not in body_fields)
    layout = {name: ((), "float32") for name in hinge_fields}
    layout.update({name: (shape, "float32") for name, (_, shape) in body_fields.items()})
    for name in ordinary:
        layout[name] = _component_layout(batch._component_metadata(targets, name))
    hinge = _hinge_binding(targets) if hinge_fields else None

    def sample(columns, packed):
        stamp = None
        if hinge is not None:
            direct = (packed is not None and names == _HINGE_MOTION and packed.dtype == np.float32
                      and packed.flags.c_contiguous)
            motion = packed if direct else np.empty((len(targets), 2), dtype=np.float32)
            step = hinge.read_motion(motion)
            np.rad2deg(motion, out=motion)
            if not direct:
                for name in hinge_fields:
                    columns[name][:, 0] = motion[:, _HINGE_MOTION.index(name)]
            stamp = ClockStamp("physics", hinge.simulation_epoch, step, world_id=hinge.world_id)
        if body_fields:
            from infernux.physics import Physics

            output = {key: columns[name] for name, (key, _) in body_fields.items()}
            direct = all(value.flags.c_contiguous and value.dtype == np.float32 for value in output.values())
            observed = Physics.get_rigidbody_states(targets, out=output if direct else None, fields=tuple(output))
            for name, (key, _) in body_fields.items():
                if not direct or observed[key] is not columns[name]:
                    columns[name][:] = observed[key]
        for name in ordinary:
            value = batch._batch_read_array(targets, name)
            columns[name][:] = value.reshape(columns[name].shape)
        return stamp

    return layout, sample


def _read_plan(targets, names, kind):
    if kind == "component":
        return _read_component_plan(targets, names)
    if kind == "transform":
        handle = targets if isinstance(targets, batch._get_lib().TransformBatchHandle) else batch.create_batch_handle(list(targets))
        layout = {name: ((handle._field_width(name),), "float32") for name in names}

        def sample(columns, packed):
            native = {name: value if value.flags.c_contiguous and value.dtype == np.float32
                      else np.empty(value.shape, dtype=np.float32) for name, value in columns.items()}
            handle._snapshot_fields((None, name, None, value) for name, value in native.items())
            for name, value in native.items():
                if value is not columns[name]:
                    columns[name][:] = value

        return layout, sample

    kinds = {name: targets[0]._native._property_kind(name) for name in names}
    layout = {name: _material_layout(value) for name, value in kinds.items()}

    def sample(columns, packed):
        floats = {name: value for name, value in kinds.items() if value in _MATERIAL_FLOATS}
        if floats:
            native = {name: columns[name] if columns[name].dtype == np.float32
                      else np.empty(columns[name].shape, dtype=np.float32) for name in floats}
            batch._get_lib()._Infernux._snapshot_material_fields(
                [value._native for value in targets],
                ((_MATERIAL_FLOATS[kind][1], name, native[name]) for name, kind in floats.items()),
            )
            for name, value in native.items():
                if value is not columns[name]:
                    columns[name][:] = value
        for name in kinds.keys() - floats.keys():
            columns[name][:] = np.asarray([target.get_property(name) for target in targets],
                                           dtype=layout[name][1]).reshape(columns[name].shape)

    return layout, sample


def _is_gpu_storage(value) -> bool:
    from infernux.nn._tensor import Tensor

    return isinstance(value, (Buffer, Tensor)) and value.device == "gpu"


def _gpu_dest_buffer_view(value, rows: int, trailing: tuple[int, ...], expected_dtype: str) -> tuple[Buffer, bool]:
    """Return a writable GPU Buffer view of shape (rows * width,) over ``value``."""
    from infernux.nn._tensor import Tensor

    width = prod(trailing or (1,))
    req_elems = rows * width
    exp_dt = np.dtype(expected_dtype)

    if isinstance(value, Tensor):
        if value.device != "gpu":
            raise TypeError("GPU batch destination requires a GPU Tensor")
        if not value.is_contiguous():
            raise ValueError("GPU Tensor batch destination must be contiguous")
        if value._dtype_desc.carrier_np_dtype != exp_dt:
            raise TypeError(f"GPU Tensor dtype {value.dtype} does not match field dtype {expected_dtype}")
        if value.numel() < req_elems:
            raise ValueError(f"GPU Tensor destination capacity {value.numel()} < required {req_elems}")
        buf = Buffer._wrap_native(
            value._data._native,
            shape=(req_elems,),
            dtype=exp_dt,
            device="gpu",
            byte_offset=value._data._byte_offset + int(value._storage_offset) * int(exp_dt.itemsize),
            readonly=False,
            host=value._data._host,
        )
        return buf, True

    if isinstance(value, Buffer) and value.device == "gpu":
        value._require_writable()
        if value._dtype.scalar != exp_dt:
            raise TypeError(f"GPU Buffer scalar dtype {value._dtype.scalar} does not match {exp_dt}")
        total_scalars = value.element_count * value._dtype.lanes
        if total_scalars < req_elems:
            raise ValueError(f"GPU Buffer destination capacity {total_scalars} < required {req_elems}")
        buf = Buffer._wrap_native(
            value._native,
            shape=(req_elems,),
            dtype=exp_dt,
            device="gpu",
            byte_offset=value._byte_offset,
            readonly=False,
            host=value._host,
        )
        return buf, True

    raise TypeError("GPU batch destination must be a GPU Buffer or Tensor")


def _try_gpu_cds_gather_field(
    targets,
    prop_name: str,
    dst_flat_buf: Buffer,
    *,
    dst_stride_words: int | None = None,
    dst_col_offset_words: int = 0,
) -> bool:
    """Gather a 4-byte-word CDS field directly on GPU from the dirty-tile arena mirror."""
    from infernux.components._cds_bridge import get_class_info

    cls = type(targets[0])
    info = get_class_info(cls)
    if info is None:
        return False
    class_id, field_map = info
    entry = field_map.get(prop_name)
    if entry is None:
        return False
    field_id, type_code = entry
    width_words = _CDS_WORD_WIDTHS.get(type_code)
    if width_words is None:
        return False

    slots = batch._cds_slots(targets, class_id)
    nat = batch._get_lib()._Infernux
    nat._cds_validate_slots(int(class_id), slots)

    packed_indices = slots[:, 0]
    arena_ids = packed_indices >> 18
    local_slots = (packed_indices & ((1 << 18) - 1)).astype(np.uint32)
    unique_arenas = np.unique(arena_ids)

    host = dst_flat_buf._host
    stride_w = width_words if dst_stride_words is None else int(dst_stride_words)
    dst_base_words = (int(dst_flat_buf._byte_offset) // 4) + int(dst_col_offset_words)
    full_dst_words = max(1, int(dst_flat_buf._native.byte_size) // 4)
    can_complete_write = (
        stride_w == width_words
        and dst_base_words == 0
        and len(unique_arenas) == 1
        and len(targets) * width_words == full_dst_words
    )
    dst_u32 = Buffer._wrap_native(
        dst_flat_buf._native,
        shape=(full_dst_words,),
        dtype=np.uint32,
        device="gpu",
        byte_offset=0,
        readonly=False,
        host=host,
    )
    kern = _get_cds_kernel("gather" if can_complete_write else "gather_strided")
    try:
        with compute._record_commands():
            for arena_id in unique_arenas:
                rows_mask = arena_ids == arena_id
                out_row_idx = np.flatnonzero(rows_mask).astype(np.uint32)
                sub_slots = np.ascontiguousarray(local_slots[rows_mask], dtype=np.uint32)
                n_sub = int(sub_slots.size)
                if n_sub == 0:
                    continue
                mirror = _sync_cds_gpu_mirror(host, int(class_id), int(field_id), int(arena_id), width_words)
                slots_gpu, rows_gpu = _get_cached_cds_route(host, int(arena_id), sub_slots, out_row_idx)
                meta_vals = (
                    (n_sub * width_words, width_words)
                    if can_complete_write
                    else (n_sub * width_words, width_words, stride_w, dst_base_words)
                )
                meta_gpu = _get_cached_cds_meta(host, meta_vals)
                groups_x = (n_sub * width_words + 255) // 256
                compute.launch(kern, params=(mirror, slots_gpu, rows_gpu, meta_gpu, dst_u32, groups_x, 1, 1))
        if compute._recording_depth() == 0:
            compute._flush_commands(host)
    finally:
        dst_u32._close(flush=False)
    return True


def _can_gpu_gather_all_fields(targets, names, kind) -> bool:
    from infernux.components._cds_bridge import get_class_info
    from infernux.components.builtin import Rigidbody

    if kind != "component" or not targets:
        return False
    if isinstance(targets[0], Rigidbody) and all(name in _BODY_PROPERTIES for name in names):
        return len({_BODY_PROPERTIES[name][0] for name in names}) == len(names)
    info = get_class_info(type(targets[0]))
    if info is None:
        return False
    _, field_map = info
    return all(name in field_map and field_map[name][1] in _CDS_WORD_WIDTHS for name in names)


def _can_gpu_cds_gather_only(targets, names, kind) -> bool:
    from infernux.components._cds_bridge import get_class_info
    from infernux.components.builtin import Rigidbody

    if kind != "component" or not targets or isinstance(targets[0], Rigidbody):
        return False
    info = get_class_info(type(targets[0]))
    if info is None:
        return False
    _, field_map = info
    return all(name in field_map and field_map[name][1] in _CDS_WORD_WIDTHS for name in names)


def _read_gpu_destinations(targets, names, kind, out, prop):
    from infernux.components.builtin import Rigidbody
    from infernux.math import vector3, vector4
    from infernux.nn._tensor import Tensor
    from infernux.physics import Physics

    rows = len(targets)
    layout, sample = _read_plan(targets, names, kind)

    if isinstance(out, Mapping):
        if out.keys() != set(names):
            raise ValueError("batch field buffers must match the requested field names")
        dest_map = dict(out)
    elif len(names) == 1:
        dest_map = {names[0]: out}
    else:
        widths = [prod(layout[name][0] or (1,)) for name in names]
        total_w = sum(widths)
        flat_dst, close_dst = _gpu_dest_buffer_view(out, rows, (total_w,), "float32")
        try:
            if all(layout[name][1] == "float32" for name in names) and _can_gpu_cds_gather_only(targets, names, kind):
                flat_dst.zero()
                with compute._record_commands():
                    col_off = 0
                    for name, w in zip(names, widths):
                        _try_gpu_cds_gather_field(
                            targets,
                            name,
                            flat_dst,
                            dst_stride_words=total_w,
                            dst_col_offset_words=col_off,
                        )
                        col_off += w
                if compute._recording_depth() == 0:
                    compute._flush_commands(flat_dst._host)
                return out
            if all(layout[name][1] == "float32" for name in names) and _can_gpu_gather_all_fields(targets, names, kind):
                col_bufs = {
                    name: Buffer._empty(shape=(rows, *(layout[name][0] or (1,))), dtype="float32", device="gpu")
                    for name in names
                }
                full_dst_words = max(1, int(flat_dst._native.byte_size) // 4)
                dst_u32 = Buffer._wrap_native(
                    flat_dst._native,
                    shape=(full_dst_words,),
                    dtype=np.uint32,
                    device="gpu",
                    byte_offset=0,
                    readonly=False,
                    host=flat_dst._host,
                )
                base_off = int(flat_dst._byte_offset) // 4
                pack_k = _get_cds_kernel("pack_cols")
                try:
                    flat_dst.zero()
                    _read_gpu_destinations(targets, names, kind, col_bufs, None)
                    with compute._record_commands():
                        col_off = 0
                        for name, w in zip(names, widths):
                            cb = col_bufs[name]
                            cb_u32 = Buffer._wrap_native(
                                cb._native,
                                shape=(rows * w,),
                                dtype=np.uint32,
                                device="gpu",
                                byte_offset=0,
                                readonly=True,
                                host=cb._host,
                            )
                            meta = _get_cached_cds_meta(cb._host, (rows * w, w, total_w, base_off + col_off))
                            groups_x = (rows * w + 255) // 256
                            try:
                                compute.launch(pack_k, params=(cb_u32, meta, dst_u32, groups_x, 1, 1))
                            finally:
                                cb_u32._close(flush=False)
                            col_off += w
                    if compute._recording_depth() == 0:
                        compute._flush_commands(flat_dst._host)
                    return out
                except (TypeError, ValueError, RuntimeError):
                    pass
                finally:
                    dst_u32._close(flush=False)
                    for cb in col_bufs.values():
                        if not cb.closed:
                            cb._close(flush=False)

            packed_host = np.empty((rows, total_w), dtype=np.float32)
            cols = {}
            begin = 0
            for name, w in zip(names, widths):
                shp, _ = layout[name]
                cols[name] = packed_host[:, begin : begin + w].reshape(rows, *(shp or (1,)))
                begin += w
            stamp = sample(cols, packed_host)
            flat_dst.set_data(packed_host.reshape(-1))
        finally:
            if close_dst:
                flat_dst._close(flush=False)
        if isinstance(out, Buffer):
            out._stamp = stamp
        else:
            out._data._stamp = stamp
        return out

    if any(not _is_gpu_storage(v) for v in dest_map.values()):
        raise TypeError("batch destinations cannot mix CPU and GPU storage in one call")

    # 1. Rigidbody fast path on GPU
    if (
        kind == "component"
        and isinstance(targets[0], Rigidbody)
        and all(name in _BODY_PROPERTIES for name in names)
        and len({_BODY_PROPERTIES[name][0] for name in names}) == len(names)
    ):
        key_map = {name: _BODY_PROPERTIES[name][0] for name in names}
        try:
            Physics.get_rigidbody_states(
                targets,
                out={key: dest_map[name] for name, key in key_map.items()},
                fields=tuple(key_map.values()),
            )
            return out
        except (TypeError, ValueError, RuntimeError):
            pass

        gpu_temps: dict[str, Buffer] = {}
        try:
            for _name, (phys_key, shp) in ((n, _BODY_PROPERTIES[n]) for n in names):
                if shp == (3,):
                    gpu_temps[phys_key] = Buffer._empty(shape=(rows,), dtype=vector3, device="gpu")
                elif shp == (4,):
                    gpu_temps[phys_key] = Buffer._empty(shape=(rows,), dtype=vector4, device="gpu")
                else:
                    gpu_temps[phys_key] = Buffer._empty(shape=(rows * 9,), dtype=np.float32, device="gpu")
            Physics.get_rigidbody_states(targets, out=gpu_temps, fields=tuple(gpu_temps.keys()))
            for name in names:
                phys_key, shp = _BODY_PROPERTIES[name]
                src_tmp = gpu_temps[phys_key]
                dst_view, close_dst = _gpu_dest_buffer_view(dest_map[name], rows, shp, "float32")
                src_flat = Buffer._wrap_native(
                    src_tmp._native,
                    shape=(rows * prod(shp),),
                    dtype=np.float32,
                    device="gpu",
                    byte_offset=src_tmp._byte_offset,
                    readonly=True,
                    host=src_tmp._host,
                )
                try:
                    compute._copy_gpu_into(src_flat, dst_view)
                    if compute._recording_depth() == 0:
                        compute._flush_commands(src_flat._host)
                finally:
                    src_flat._close(flush=False)
                    if close_dst:
                        dst_view._close(flush=False)
            return out
        except (TypeError, ValueError, RuntimeError):
            cpu_states = Physics.get_rigidbody_states(targets, fields=tuple(key_map.values()))
            for name in names:
                phys_key, shp = _BODY_PROPERTIES[name]
                dst_view, close_dst = _gpu_dest_buffer_view(dest_map[name], rows, shp, "float32")
                try:
                    dst_view.set_data(np.ascontiguousarray(cpu_states[phys_key], dtype=np.float32).reshape(-1))
                finally:
                    if close_dst:
                        dst_view._close(flush=False)
            return out
        finally:
            for tmp_b in gpu_temps.values():
                if not tmp_b.closed:
                    tmp_b._close(flush=False)

    # 2. CDS component fields (dirty-tile GPU mirror + Slang gather) and fallback fields
    remaining_names = []
    for name in names:
        shp, dt_name = layout[name]
        if dt_name not in _SUPPORTED_BUFFER_DTYPES:
            remaining_names.append(name)
            continue
        dst_view, close_dst = _gpu_dest_buffer_view(dest_map[name], rows, shp, dt_name)
        try:
            if kind == "component" and _try_gpu_cds_gather_field(targets, name, dst_view):
                continue
        finally:
            if close_dst:
                dst_view._close(flush=False)
        remaining_names.append(name)

    if remaining_names:
        sub_layout, sub_sample = _read_plan(targets, tuple(remaining_names), kind)
        host_cols = {
            name: np.empty((rows, *(sub_layout[name][0] or (1,))), dtype=sub_layout[name][1])
            for name in remaining_names
        }
        stamp = sub_sample(host_cols, None)
        for name in remaining_names:
            shp, dt_name = sub_layout[name]
            dest_val = dest_map[name]
            if dt_name not in _SUPPORTED_BUFFER_DTYPES and isinstance(dest_val, Tensor):
                col_arr = np.ascontiguousarray(host_cols[name]).reshape(dest_val.shape[:1] + shp if dest_val.shape == (rows, *shp) else (-1,))
                uploaded = Tensor(col_arr, dtype=dest_val._dtype_desc, device="gpu")
                if dest_val.numel() == uploaded.numel():
                    dest_val.reshape(uploaded.shape).copy_(uploaded)
                else:
                    dest_val[:rows].copy_(uploaded.reshape(dest_val[:rows].shape))
                continue
            dst_view, close_dst = _gpu_dest_buffer_view(dest_val, rows, shp, dt_name)
            try:
                dst_view.set_data(np.ascontiguousarray(host_cols[name]).reshape(-1))
            finally:
                if close_dst:
                    dst_view._close(flush=False)
        for v in dest_map.values():
            if isinstance(v, Buffer):
                v._stamp = stamp
            else:
                v._data._stamp = stamp

    return out


def _array(value, writable):
    from infernux.nn._tensor import Tensor

    if isinstance(value, Tensor):
        if value.device != "cpu":
            if writable:
                raise TypeError("CPU batch destination requires a CPU Tensor")
            return value.detach().cpu().numpy()
        if writable:
            return value._writable_cpu_numpy()
        return value.numpy()
    if isinstance(value, Buffer):
        if value.device != "cpu":
            if writable:
                raise TypeError("CPU batch destination requires a CPU Buffer")
            snap = value.get_data()
            try:
                return snap.numpy(copy=True)
            finally:
                snap._close(flush=False)
        if writable:
            value._require_writable()
        value = value.numpy(copy=False)
    if not isinstance(value, np.ndarray) or (writable and not value.flags.writeable):
        raise TypeError("batch fields require Tensors, Buffers, or NumPy arrays with appropriate access")
    return value


def _columns(values, names, layout, rows, *, writing):
    def checked(value, shape, dtype):
        trailing = shape or (1,)
        if not shape and value.ndim == 1:
            value = value.reshape(-1, 1)
        if value.shape[1:] != trailing or value.shape[0] < rows:
            raise ValueError(f"batch field requires shape (capacity, {trailing}) for {rows} rows")
        dtype = np.dtype(dtype)
        if not (np.can_cast(value.dtype if writing else dtype, dtype if writing else value.dtype, casting="safe")
                or (writing and value.dtype.kind == dtype.kind == "f")):
            raise TypeError(f"batch field dtype {value.dtype} is incompatible with {dtype}")
        return value[:rows]

    if isinstance(values, Mapping):
        if values.keys() != set(names):
            raise ValueError("batch field buffers must match the requested field names")
        columns = {name: checked(_array(values[name], not writing), *layout[name]) for name in names}
        if not writing:
            listed = tuple(columns.values())
            if any(np.shares_memory(value, other) for index, value in enumerate(listed) for other in listed[:index]):
                raise ValueError("batch output fields overlap")
        return columns, None

    packed = _array(values, not writing)
    if len(names) == 1:
        name = names[0]
        return {name: checked(packed, *layout[name])}, None
    widths = [prod(layout[name][0] or (1,)) for name in names]
    if packed.ndim != 2 or packed.shape[0] < rows or packed.shape[1] != sum(widths):
        raise ValueError("packed batch requires (capacity, total field width)")
    if not packed.flags.c_contiguous:
        raise ValueError("packed batch requires contiguous storage")
    packed = packed[:rows]
    columns = {}
    begin = 0
    for name, width in zip(names, widths):
        shape, dtype = layout[name]
        column = packed[:, begin:begin + width].reshape(rows, *(shape or (1,)))
        columns[name] = checked(column, shape, dtype)
        begin += width
    return columns, packed


def read(targets, prop, fields, out, *, deferred, finish_within_frames, finish_within_ms, budget, leading_shape=None):
    from infernux.nn._tensor import Tensor

    names = _names(prop, fields)
    targets, kind = _targets(targets)
    if out is not None:
        dest_items = tuple(out.values()) if isinstance(out, Mapping) else (out,)
        if any(_is_gpu_storage(v) for v in dest_items):
            if deferred:
                raise ValueError("deferred reads publish their own CPU snapshot buffers")
            return _read_gpu_destinations(targets, names, kind, out, prop)

    layout, sample = _read_plan(targets, names, kind)
    rows = len(targets)
    layouts = tuple(((rows, *(layout[name][0] or (1,))), layout[name][1]) for name in names)
    if deferred:
        from infernux.compute_source import _capture_cpu_fields

        if out is not None:
            raise ValueError("deferred reads publish their own snapshot buffers")
        values = _capture_cpu_fields(layouts, lambda arrays: sample(dict(zip(names, arrays)), None), kind=kind,
                                    finish_within_frames=finish_within_frames, finish_within_ms=finish_within_ms,
                                    budget=budget)
        return values[0] if prop is not None else dict(zip(names, values))
    if out is None:
        values = {name: Buffer._empty(shape=shape, dtype=dtype, device="cpu")
                  for name, (shape, dtype) in zip(names, layouts)}
        out = values[names[0]] if prop is not None else values

    flat_out = out
    copy_back = []
    written_views = []
    if leading_shape is not None:
        def flatten(value):
            view = _array(value, writable=True)
            if view.shape[:len(leading_shape)] == leading_shape:
                flattened = view.reshape((rows, *view.shape[len(leading_shape):]))
                written_views.append(view)
                if view.size and not np.shares_memory(view, flattened):
                    copy_back.append((view, flattened))
                return flattened
            written_views.append(view[:rows])
            return view

        flat_out = ({name: flatten(value) for name, value in out.items()}
                    if isinstance(out, Mapping) else flatten(out))

    columns, packed = _columns(flat_out, names, layout, rows, writing=False)
    if copy_back and any(np.shares_memory(value, other) for index, value in enumerate(written_views)
                         for other in written_views[:index]):
        raise ValueError("batch output fields overlap")
    stamp = sample(columns, packed)
    for destination, flattened in copy_back:
        destination[...] = flattened.reshape(destination.shape)
    for value in (out.values() if isinstance(out, Mapping) else (out,)):
        if isinstance(value, (Buffer, Tensor)):
            if isinstance(value, Buffer):
                value._stamp = stamp
            else:
                value._data._stamp = stamp
    return out


def _gpu_word_source(gpu_val, expected_rows: int, trailing: tuple[int, ...], expected_dtype: str):
    """Validate and wrap a GPU Tensor or Buffer as a full-allocation uint32 word view + word offset."""
    from infernux.nn._tensor import Tensor
    from infernux.nn.dtypes import resolve_dtype

    width = prod(trailing or (1,))
    exp_dt = np.dtype(expected_dtype)

    if isinstance(gpu_val, Tensor):
        if gpu_val.device != "gpu":
            raise TypeError("GPU scatter source must reside on GPU")
        val_shape = gpu_val.shape
        if not trailing and len(val_shape) == 1:
            if val_shape[0] < expected_rows:
                raise ValueError(f"batch field requires shape (capacity, (1,)) for {expected_rows} rows")
        else:
            exp_tail = trailing or (1,)
            if val_shape[1:] != exp_tail or val_shape[0] < expected_rows:
                raise ValueError(f"batch field requires shape (capacity, {exp_tail}) for {expected_rows} rows")
        src_t = gpu_val.detach()
        if src_t._dtype_desc.carrier_np_dtype != exp_dt:
            if src_t._dtype_desc.is_floating_point and exp_dt.kind == "f":
                src_t = src_t.to(dtype=resolve_dtype(expected_dtype))
            elif np.can_cast(src_t._dtype_desc.carrier_np_dtype, exp_dt, casting="safe"):
                src_t = src_t.to(dtype=resolve_dtype(expected_dtype))
            else:
                raise TypeError(f"batch field dtype {gpu_val.dtype} is incompatible with {exp_dt}")
        if not src_t.is_contiguous():
            src_t = src_t._contiguous_for_op()
        byte_off = int(src_t._data._byte_offset) + int(src_t._storage_offset) * int(exp_dt.itemsize)
        host = src_t._data._host
        full_words = max(1, int(src_t._data._native.byte_size) // 4)
        buf = Buffer._wrap_native(
            src_t._data._native,
            shape=(full_words,),
            dtype=np.uint32,
            device="gpu",
            byte_offset=0,
            readonly=True,
            host=host,
        )
        return buf, byte_off // 4, src_t

    if isinstance(gpu_val, Buffer) and gpu_val.device == "gpu":
        gpu_val._require_open()
        scalar_dt = gpu_val._dtype.scalar
        lanes = int(gpu_val._dtype.lanes)
        if scalar_dt != exp_dt:
            raise TypeError(f"batch field dtype {scalar_dt} is incompatible with {exp_dt}")
        b_shape = gpu_val.shape
        if lanes > 1:
            if len(b_shape) != 1 or lanes != width or b_shape[0] < expected_rows:
                raise ValueError(f"batch field requires shape (capacity, {trailing or (1,)}) for {expected_rows} rows")
        else:
            if not trailing and len(b_shape) == 1:
                if b_shape[0] < expected_rows:
                    raise ValueError(f"batch field requires shape (capacity, (1,)) for {expected_rows} rows")
            else:
                exp_tail = trailing or (1,)
                if b_shape[1:] != exp_tail or b_shape[0] < expected_rows:
                    raise ValueError(f"batch field requires shape (capacity, {exp_tail}) for {expected_rows} rows")
        host = gpu_val._host
        full_words = max(1, int(gpu_val._native.byte_size) // 4)
        buf = Buffer._wrap_native(
            gpu_val._native,
            shape=(full_words,),
            dtype=np.uint32,
            device="gpu",
            byte_offset=0,
            readonly=True,
            host=host,
        )
        return buf, int(gpu_val._byte_offset) // 4, gpu_val

    raise TypeError("GPU scatter source must be a GPU Tensor or Buffer")


def _extract_gpu_mask_or_indices(sel_val, *, is_mask: bool, expected_len: int, host):
    """Return (u32_full_buf, byte_offset, elem_bytes, count, keepalive) on GPU without host readback."""
    from infernux.nn._tensor import Tensor

    if isinstance(sel_val, Tensor) and sel_val.device == "gpu":
        t = sel_val.detach()
        if not t.is_contiguous():
            t = t._contiguous_for_op()
        count = int(t.numel())
        if is_mask and count != expected_len:
            raise ValueError(f"Channel mask length {count} != {expected_len}")
        elem_bytes = int(t._dtype_desc.carrier_np_dtype.itemsize)
        if not is_mask and t._dtype_desc.name not in ("int32", "uint32", "int64"):
            raise TypeError(f"GPU Channel indices require int32, uint32, or int64 Tensor, got {t.dtype}")
        if elem_bytes not in (1, 2, 4, 8):
            raise TypeError(f"Unsupported GPU selection dtype {t.dtype}")
        if int(t._data._host.identity) != int(host.identity):
            raise ValueError("GPU selection and payload must belong to the same compute host")
        byte_off = int(t._data._byte_offset) + int(t._storage_offset) * elem_bytes
        full_words = max(1, (int(t._data._native.byte_size) + 3) // 4)
        u32_buf = Buffer._wrap_native(
            t._data._native,
            shape=(full_words,),
            dtype=np.uint32,
            device="gpu",
            byte_offset=0,
            readonly=True,
            host=host,
        )
        return u32_buf, byte_off, elem_bytes, count, t

    if isinstance(sel_val, Buffer) and sel_val.device == "gpu":
        sel_val._require_open()
        if int(sel_val._dtype.lanes) != 1:
            raise ValueError("GPU selection Buffer must be scalar")
        count = int(sel_val.element_count)
        if is_mask and count != expected_len:
            raise ValueError(f"Channel mask length {count} != {expected_len}")
        elem_bytes = int(sel_val._dtype.scalar.itemsize)
        if not is_mask and sel_val._dtype.scalar.name not in ("int32", "uint32", "int64"):
            raise TypeError(f"GPU Channel indices require int32, uint32, or int64 Buffer, got {sel_val.dtype}")
        if int(sel_val._host.identity) != int(host.identity):
            raise ValueError("GPU selection and payload must belong to the same compute host")
        full_words = max(1, (int(sel_val._native.byte_size) + 3) // 4)
        u32_buf = Buffer._wrap_native(
            sel_val._native,
            shape=(full_words,),
            dtype=np.uint32,
            device="gpu",
            byte_offset=0,
            readonly=True,
            host=host,
        )
        return u32_buf, int(sel_val._byte_offset), elem_bytes, count, sel_val

    arr = np.asarray(sel_val)
    if is_mask:
        arr_u32 = np.ascontiguousarray(arr.astype(bool).reshape(-1), dtype=np.uint32)
        if arr_u32.size != expected_len:
            raise ValueError(f"Channel mask length {arr_u32.size} != {expected_len}")
        tmp = Buffer(shape=(max(1, arr_u32.size),), dtype=np.uint32, device="gpu", data=arr_u32 if arr_u32.size else np.zeros(1, np.uint32), host=host)
        return tmp, 0, 4, int(arr_u32.size), tmp
    arr_i32 = np.ascontiguousarray(arr.reshape(-1), dtype=np.int32)
    tmp = Buffer(shape=(max(1, arr_i32.size),), dtype=np.uint32, device="gpu", data=arr_i32.view(np.uint32) if arr_i32.size else np.zeros(1, np.uint32), host=host)
    return tmp, 0, 4, int(arr_i32.size), tmp


def _try_gpu_cds_write_direct(targets, data, names, layout, *, mask=None, indices=None) -> bool:
    """Scatter GPU Tensor/Buffer data directly into CDS GPU arena mirrors with zero CPU roundtrip."""
    from infernux.components._cds_bridge import get_class_info
    from infernux.components.builtin import HingeJoint, Rigidbody

    if not targets or isinstance(targets[0], (Rigidbody, HingeJoint)) or _has_active_undo_write_barrier():
        return False
    info = get_class_info(type(targets[0]))
    if info is None:
        return False
    class_id, field_map = info
    if not all(name in field_map and field_map[name][1] in _CDS_WORD_WIDTHS and layout[name][1] in _SUPPORTED_BUFFER_DTYPES for name in names):
        return False

    if isinstance(data, Mapping):
        if data.keys() != set(names):
            raise ValueError("batch field buffers must match the requested field names")
        if not all(_is_gpu_storage(data[name]) for name in names):
            return False
    else:
        if not _is_gpu_storage(data):
            return False
        if len(names) > 1 and any(layout[name][1] != "float32" for name in names):
            return False

    n_targets = len(targets)
    slots = batch._cds_slots(targets, class_id)
    nat = batch._get_lib()._Infernux
    nat._cds_validate_slots(int(class_id), slots)

    packed_indices = slots[:, 0]
    arena_ids = packed_indices >> 18
    local_slots = (packed_indices & ((1 << 18) - 1)).astype(np.uint32)
    unique_arenas = np.unique(arena_ids)

    expected_src_rows = n_targets
    if indices is not None:
        from infernux.nn._tensor import Tensor as _T

        if isinstance(indices, _T):
            idx_count = int(indices.numel())
        elif isinstance(indices, Buffer):
            idx_count = int(indices.element_count)
        else:
            idx_count = int(np.asarray(indices).size)
        if idx_count == 0:
            return True
        sample_val = next(iter(data.values())) if isinstance(data, Mapping) else data
        lead = int(sample_val.shape[0])
        expected_src_rows = n_targets if lead == n_targets else idx_count

    wrapped_cols: list[tuple[str, int, int, Buffer, int, int, object]] = []
    sel_u32 = None
    sel_keep = None
    try:
        if isinstance(data, Mapping):
            for name in names:
                fid, tcode = field_map[name]
                w_words = _CDS_WORD_WIDTHS[tcode]
                shp, dt_name = layout[name]
                u32_buf, base_w, keep = _gpu_word_source(data[name], expected_src_rows, shp, dt_name)
                wrapped_cols.append((name, int(fid), int(w_words), u32_buf, int(w_words), int(base_w), keep))
        elif len(names) == 1:
            name = names[0]
            fid, tcode = field_map[name]
            w_words = _CDS_WORD_WIDTHS[tcode]
            shp, dt_name = layout[name]
            u32_buf, base_w, keep = _gpu_word_source(data, expected_src_rows, shp, dt_name)
            wrapped_cols.append((name, int(fid), int(w_words), u32_buf, int(w_words), int(base_w), keep))
        else:
            widths = [prod(layout[name][0] or (1,)) for name in names]
            total_w = sum(widths)
            u32_buf, base_w, keep = _gpu_word_source(data, expected_src_rows, (total_w,), "float32")
            col_off = 0
            for name, w_words in zip(names, widths):
                fid, _ = field_map[name]
                wrapped_cols.append((name, int(fid), int(w_words), u32_buf.view(), int(total_w), int(base_w + col_off), keep))
                col_off += w_words

        host = wrapped_cols[0][3]._host
        for _, _, _, b_view, _, _, _ in wrapped_cols[1:]:
            if int(b_view._host.identity) != int(host.identity):
                raise ValueError("GPU batch write sources must belong to the same compute host")

        if mask is not None:
            sel_u32, sel_b_off, sel_eb, sel_cnt, sel_keep = _extract_gpu_mask_or_indices(
                mask, is_mask=True, expected_len=n_targets, host=host
            )
            if sel_cnt == 0:
                return True
        elif indices is not None:
            sel_u32, sel_b_off, sel_eb, sel_cnt, sel_keep = _extract_gpu_mask_or_indices(
                indices, is_mask=False, expected_len=n_targets, host=host
            )
            if sel_cnt == 0:
                return True

        with compute._record_commands():
            for _name, fid, w_words, src_u32, src_stride, src_base, _keep in wrapped_cols:
                for arena_id in unique_arenas:
                    rows_mask = arena_ids == arena_id
                    n_sub = int(np.count_nonzero(rows_mask))
                    if n_sub == 0:
                        continue
                    mirror = _sync_cds_gpu_mirror(host, int(class_id), fid, int(arena_id), w_words)
                    if indices is not None:
                        arena_target_slots = np.where(rows_mask, local_slots, np.uint32(0xFFFFFFFF)).astype(np.uint32)
                        slots_gpu, _ = _get_cached_cds_route(
                            host, int(arena_id), arena_target_slots, np.zeros(1, dtype=np.uint32)
                        )
                        src_is_full = 1 if expected_src_rows == n_targets else 0
                        meta_gpu = _get_cached_cds_meta(
                            host,
                            (sel_cnt * w_words, w_words, src_stride, src_base, sel_b_off, sel_eb, n_targets, src_is_full),
                        )
                        kern = _get_cds_kernel("scatter_indexed")
                        groups_x = (sel_cnt * w_words + 255) // 256
                        compute.launch(kern, params=(src_u32, slots_gpu, sel_u32, meta_gpu, mirror, groups_x, 1, 1))
                    elif mask is not None:
                        src_row_idx = np.flatnonzero(rows_mask).astype(np.uint32)
                        sub_slots = np.ascontiguousarray(local_slots[rows_mask], dtype=np.uint32)
                        slots_gpu, rows_gpu = _get_cached_cds_route(host, int(arena_id), sub_slots, src_row_idx)
                        meta_gpu = _get_cached_cds_meta(
                            host,
                            (n_sub * w_words, w_words, src_stride, src_base, sel_b_off, sel_eb),
                        )
                        kern = _get_cds_kernel("scatter_masked")
                        groups_x = (n_sub * w_words + 255) // 256
                        compute.launch(
                            kern, params=(src_u32, slots_gpu, rows_gpu, sel_u32, meta_gpu, mirror, groups_x, 1, 1)
                        )
                    else:
                        src_row_idx = np.flatnonzero(rows_mask).astype(np.uint32)
                        sub_slots = np.ascontiguousarray(local_slots[rows_mask], dtype=np.uint32)
                        slots_gpu, rows_gpu = _get_cached_cds_route(host, int(arena_id), sub_slots, src_row_idx)
                        meta_gpu = _get_cached_cds_meta(host, (n_sub * w_words, w_words, src_stride, src_base))
                        kern = _get_cds_kernel("scatter")
                        groups_x = (n_sub * w_words + 255) // 256
                        compute.launch(kern, params=(src_u32, slots_gpu, rows_gpu, meta_gpu, mirror, groups_x, 1, 1))
                    nat._cds_mark_gpu_authoritative(int(class_id), int(fid), int(arena_id))
        if compute._recording_depth() == 0:
            compute._flush_commands(host)
    finally:
        for _, _, _, b_view, _, _, _ in wrapped_cols:
            if not b_view.closed:
                b_view._close(flush=False)
        if sel_u32 is not None and not sel_u32.closed:
            sel_u32._close(flush=False)
        del sel_keep
    return True


def write(targets, data, prop, fields, *, expected_stamp, mask=None, indices=None):
    from infernux.components.builtin import HingeJoint, Rigidbody

    names = _names(prop, fields)
    targets, kind = _targets(targets)
    hinge = kind == "component" and isinstance(targets[0], HingeJoint) and "motor_target_angle" in names
    body = kind == "component" and isinstance(targets[0], Rigidbody)
    if expected_stamp is not None and not hinge:
        raise ValueError("a physics observation stamp requires hinge motor targets")
    kinds, layout = {}, {}
    for name in names:
        if kind == "material":
            kinds[name] = targets[0]._native._property_kind(name)
            layout[name] = _material_layout(kinds[name])
        elif kind == "transform":
            layout[name] = ((batch._get_lib().TransformBatchHandle._field_width(name),), "float32")
        elif body and name in _BODY_PROPERTIES:
            if name in ("world_center_of_mass", "inverse_mass", "inverse_inertia"):
                raise AttributeError(f"Rigidbody.{name} is read-only")
            layout[name] = (_BODY_PROPERTIES[name][1], "float32")
        elif hinge and name == "motor_target_angle":
            layout[name] = ((), "float32")
        else:
            metadata = batch._component_metadata(targets, name)
            if metadata.readonly:
                raise AttributeError(f"{name} is read-only")
            layout[name] = _component_layout(metadata)

    if (
        kind == "component"
        and not hinge
        and not body
        and expected_stamp is None
        and _try_gpu_cds_write_direct(targets, data, names, layout, mask=mask, indices=indices)
    ):
        return

    columns, _ = _columns(data, names, layout, len(targets), writing=True)
    binding = _hinge_binding(targets) if hinge else None
    if expected_stamp is not None and (expected_stamp.kind != "physics" or expected_stamp.world_id != binding.world_id
                                       or expected_stamp.epoch != binding.simulation_epoch):
        raise ValueError("hinge motor targets belong to a different physics world or session")
    if binding is not None:
        radians = np.ascontiguousarray(np.deg2rad(columns.pop("motor_target_angle")[:, 0]), dtype=np.float32)
        binding.set_motor_targets(radians, expected_step=None if expected_stamp is None else expected_stamp.tick)

    # Batch full 4-field Rigidbody motion resets through C++ Physics.reset_rigidbodies when in Play Mode
    if body:
        body_cols = {
            _BODY_MOTION_RESET_MAP[name]: columns[name]
            for name in list(columns.keys())
            if name in _BODY_MOTION_RESET_MAP
        }
        if set(body_cols.keys()) == {"position", "rotation", "linear_velocity", "angular_velocity"}:
            from infernux.physics import Physics

            try:
                Physics.reset_rigidbodies(
                    targets,
                    {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in body_cols.items()},
                )
                for name in list(columns.keys()):
                    if name in _BODY_MOTION_RESET_MAP:
                        columns.pop(name)
            except (RuntimeError, ValueError):
                pass

    for name, column in columns.items():
        if kind == "material":
            for target, value in zip(targets, column):
                if layout[name][0]:
                    target.set_param(name, value.tolist())
                else:
                    target.set_param(name, bool(value[0]) if kinds[name] == "Bool" else value[0].item())
        elif body and name in _BODY_PROPERTIES:
            for target, value in zip(targets, column):
                setattr(target, name, value.tolist())
        else:
            value = column if layout[name][0] else column[:, 0]
            native_targets = list(targets) if kind == "transform" and isinstance(targets, tuple) else targets
            batch._batch_write_array(native_targets, np.ascontiguousarray(value), name)
