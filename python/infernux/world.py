"""Public management of independent runtime worlds in the current Play session.

Component object operations keep their implicit owner. Only this explicit API
manages other worlds; native SceneManager remains the sole collection owner.
"""
from __future__ import annotations

from dataclasses import dataclass
import base64
import json
import random
import struct
import sys
import weakref

_PY_STATE_MAGIC_V1 = b"INXPYST1"
_PY_STATE_MAGIC = b"INXPYST2"
_UNSERIALIZABLE = object()

_TAG_NONE = 0
_TAG_FALSE = 1
_TAG_TRUE = 2
_TAG_INT64 = 3
_TAG_BIGINT = 4
_TAG_FLOAT64 = 5
_TAG_STR = 6
_TAG_BYTES = 7
_TAG_BYTEARRAY = 8
_TAG_NPSCALAR = 9
_TAG_NDARRAY = 10
_TAG_TENSOR = 11
_TAG_VEC2 = 12
_TAG_VEC3 = 13
_TAG_VEC4 = 14
_TAG_QUAT = 15
_TAG_LIST = 16
_TAG_TUPLE = 17
_TAG_SET = 18
_TAG_FROZENSET = 19
_TAG_DICT = 20

_FRAMEWORK_COMPONENT_DICT_KEYS = frozenset({
    "_reload_owner",
    "_script_path",
    "_component_id",
    "_game_object",
    "_game_object_ref",
    "_game_object_bound_version",
    "_transform_cache",
    "_transform_bound_version",
    "_cpp_component",
    "_native_handle",
    "_native_scene",
    "_bound_structure_version",
    "_native_game_object_handle",
    "_enabled",
    "_execution_order",
    "_has_started",
    "_awake_called",
    "_is_destroyed",
    "_is_destroying",
    "_component_name",
    "_script_guid",
    "_registered_go_id",
    "_native_generation",
    "_coroutine_scheduler",
    "_runtime_coroutine_scheduler",
    "_cds_slot",
    "_cds_class_id",
    "_cds_key",
    "_cds_finalizer",
    "_native_cleanup_binding",
    "_initialization_error",
    "_field_values",
})


def _iter_world_scenes(world_id: int):
    from infernux.lib import SceneManager, _Infernux
    manager = SceneManager.instance()
    with _Infernux._RuntimeWorldScope(world_id):
        scenes = [(slot, manager.get_scene_at(slot)) for slot in range(manager.scene_count)]
        persistent = manager.get_runtime_persistent_scene()
        if persistent is not None:
            scenes.append((-1, persistent))
    return scenes


def _world_random_module(world_id: int):
    """Find an already imported stdlib random in the requested script realm."""
    from infernux.application import Application

    engine = Application._current_engine()
    runtime = engine._world_runtimes.get(int(world_id)) if engine is not None else None
    if runtime is None:
        return None
    module = runtime.modules.modules.get("random")
    spec = getattr(module, "__spec__", None)
    if spec is None or spec.origin != random.__spec__.origin:
        return None  # A project's own module named random is ordinary script state.
    return module


def _encode_py_value(val, _depth: int = 0):
    if _depth > 32:
        return _UNSERIALIZABLE
    if val is None or type(val) in (bool, int, str):
        return val
    if type(val) is float:
        import math
        if math.isnan(val):
            return {"__t__": "float_special", "v": "nan"}
        if math.isinf(val):
            return {"__t__": "float_special", "v": "inf" if val > 0 else "-inf"}
        return val
    if type(val) in (bytes, bytearray):
        return {"__t__": "bytes" if type(val) is bytes else "bytearray", "b": base64.b64encode(bytes(val)).decode("ascii")}

    import numpy as np
    if isinstance(val, np.generic):
        arr = np.asarray(val)
        return {
            "__t__": "npscalar",
            "dt": str(arr.dtype),
            "b": base64.b64encode(arr.tobytes()).decode("ascii"),
        }
    if isinstance(val, np.ndarray):
        arr = np.ascontiguousarray(val)
        if arr.dtype.hasobject:
            return _UNSERIALIZABLE
        return {
            "__t__": "ndarray",
            "dt": str(arr.dtype),
            "sh": list(arr.shape),
            "b": base64.b64encode(arr.tobytes(order="C")).decode("ascii"),
        }

    tensor_mod = sys.modules.get("infernux.nn._tensor")
    tensor_cls = getattr(tensor_mod, "Tensor", ())
    if tensor_cls and isinstance(val, tensor_cls):
        arr = np.ascontiguousarray(val.detach().cpu().numpy())
        return {
            "__t__": "tensor",
            "dt": val.dtype_info.name,
            "array_dtype": arr.dtype.str,
            "sh": list(val.shape),
            "dev": val.device,
            "rg": bool(val.requires_grad),
            "b": base64.b64encode(arr.tobytes(order="C")).decode("ascii"),
        }

    from infernux.lib import Vector2, Vector3, quatf, vec4f
    if isinstance(val, Vector2):
        return {"__t__": "vec2", "v": [float(val.x), float(val.y)]}
    if isinstance(val, Vector3):
        return {"__t__": "vec3", "v": [float(val.x), float(val.y), float(val.z)]}
    if isinstance(val, vec4f):
        return {"__t__": "vec4", "v": [float(val.x), float(val.y), float(val.z), float(val.w)]}
    if isinstance(val, quatf):
        return {"__t__": "quat", "v": [float(val.x), float(val.y), float(val.z), float(val.w)]}

    if type(val) in (list, tuple, set, frozenset):
        items = []
        for item in val:
            enc = _encode_py_value(item, _depth + 1)
            if enc is _UNSERIALIZABLE:
                return _UNSERIALIZABLE
            items.append(enc)
        if type(val) is list:
            return {"__t__": "list", "v": items}
        return {"__t__": type(val).__name__, "v": items}

    if type(val) is dict:
        pairs = []
        for k, v in val.items():
            ek = _encode_py_value(k, _depth + 1)
            ev = _encode_py_value(v, _depth + 1)
            if ek is _UNSERIALIZABLE or ev is _UNSERIALIZABLE:
                return _UNSERIALIZABLE
            pairs.append([ek, ev])
        return {"__t__": "dict", "v": pairs}

    return _UNSERIALIZABLE


def _decode_py_value(obj):
    if obj is None or type(obj) in (bool, int, float, str):
        return obj
    if type(obj) is dict and "__t__" in obj:
        tag = obj["__t__"]
        if tag == "float_special":
            return float(obj["v"])
        if tag == "bytes":
            return base64.b64decode(obj["b"])
        if tag == "bytearray":
            return bytearray(base64.b64decode(obj["b"]))
        if tag == "npscalar":
            import numpy as np
            dt = np.dtype(obj["dt"])
            return np.frombuffer(base64.b64decode(obj["b"]), dtype=dt)[0]
        if tag == "ndarray":
            import numpy as np
            dt = np.dtype(obj["dt"])
            raw = base64.b64decode(obj["b"])
            return np.frombuffer(raw, dtype=dt).reshape(tuple(obj["sh"])).copy()
        if tag == "tensor":
            import numpy as np
            from infernux.nn._tensor import Tensor
            np_dt = np.dtype(obj["array_dtype"])
            raw = base64.b64decode(obj["b"])
            arr = np.frombuffer(raw, dtype=np_dt).reshape(tuple(obj["sh"])).copy()
            return Tensor(arr, dtype=obj["dt"], device=obj["dev"], requires_grad=bool(obj["rg"]))
        if tag == "vec2":
            from infernux.lib import Vector2
            x, y = obj["v"]
            return Vector2(x, y)
        if tag == "vec3":
            from infernux.lib import Vector3
            x, y, z = obj["v"]
            return Vector3(x, y, z)
        if tag == "vec4":
            from infernux.lib import vec4f
            x, y, z, w = obj["v"]
            return vec4f(x, y, z, w)
        if tag == "quat":
            from infernux.lib import quatf
            x, y, z, w = obj["v"]
            return quatf(x, y, z, w)
        if tag == "list":
            return [_decode_py_value(x) for x in obj["v"]]
        if tag == "tuple":
            return tuple(_decode_py_value(x) for x in obj["v"])
        if tag == "set":
            return {_decode_py_value(x) for x in obj["v"]}
        if tag == "frozenset":
            return frozenset(_decode_py_value(x) for x in obj["v"])
        if tag == "dict":
            return {_decode_py_value(k): _decode_py_value(v) for k, v in obj["v"]}
    if type(obj) is list:
        return [_decode_py_value(x) for x in obj]
    return obj


def _write_bin_str(out: bytearray, s: str) -> None:
    raw = s.encode("utf-8")
    out.extend(struct.pack("<I", len(raw)))
    out.extend(raw)


def _read_bin_str(mv: memoryview, pos: int) -> tuple[str, int]:
    (n,) = struct.unpack_from("<I", mv, pos)
    pos += 4
    return bytes(mv[pos : pos + n]).decode("utf-8"), pos + n


def _pack_bin_value(val, out: bytearray, _depth: int = 0) -> bool:
    if _depth > 32:
        return False
    if val is None:
        out.append(_TAG_NONE)
        return True
    if type(val) is bool:
        out.append(_TAG_TRUE if val else _TAG_FALSE)
        return True
    if type(val) is int:
        if -0x8000000000000000 <= val <= 0x7FFFFFFFFFFFFFFF:
            out.append(_TAG_INT64)
            out.extend(struct.pack("<q", val))
        else:
            out.append(_TAG_BIGINT)
            _write_bin_str(out, str(val))
        return True
    if type(val) is float:
        out.append(_TAG_FLOAT64)
        out.extend(struct.pack("<d", val))
        return True
    if type(val) is str:
        out.append(_TAG_STR)
        _write_bin_str(out, val)
        return True
    if type(val) in (bytes, bytearray):
        out.append(_TAG_BYTES if type(val) is bytes else _TAG_BYTEARRAY)
        out.extend(struct.pack("<I", len(val)))
        out.extend(val)
        return True

    import numpy as np

    if isinstance(val, np.generic):
        arr = np.asarray(val)
        raw = arr.tobytes()
        out.append(_TAG_NPSCALAR)
        _write_bin_str(out, arr.dtype.str)
        out.extend(struct.pack("<I", len(raw)))
        out.extend(raw)
        return True
    if isinstance(val, np.ndarray):
        arr = np.ascontiguousarray(val)
        if arr.dtype.hasobject:
            return False
        raw = arr.tobytes(order="C")
        out.append(_TAG_NDARRAY)
        _write_bin_str(out, arr.dtype.str)
        out.extend(struct.pack("<I", arr.ndim))
        if arr.ndim:
            out.extend(struct.pack(f"<{arr.ndim}Q", *arr.shape))
        out.extend(struct.pack("<Q", len(raw)))
        out.extend(raw)
        return True

    tensor_mod = sys.modules.get("infernux.nn._tensor")
    tensor_cls = getattr(tensor_mod, "Tensor", ())
    if tensor_cls and isinstance(val, tensor_cls):
        arr = np.ascontiguousarray(val.detach().cpu().numpy())
        raw = arr.tobytes(order="C")
        out.append(_TAG_TENSOR)
        _write_bin_str(out, val.dtype_info.name)
        _write_bin_str(out, arr.dtype.str)
        _write_bin_str(out, val.device)
        out.append(1 if val.requires_grad else 0)
        out.extend(struct.pack("<I", arr.ndim))
        if arr.ndim:
            out.extend(struct.pack(f"<{arr.ndim}Q", *arr.shape))
        out.extend(struct.pack("<Q", len(raw)))
        out.extend(raw)
        return True

    from infernux.lib import Vector2, Vector3, quatf, vec4f

    if isinstance(val, Vector2):
        out.append(_TAG_VEC2)
        out.extend(struct.pack("<2f", float(val.x), float(val.y)))
        return True
    if isinstance(val, Vector3):
        out.append(_TAG_VEC3)
        out.extend(struct.pack("<3f", float(val.x), float(val.y), float(val.z)))
        return True
    if isinstance(val, vec4f):
        out.append(_TAG_VEC4)
        out.extend(struct.pack("<4f", float(val.x), float(val.y), float(val.z), float(val.w)))
        return True
    if isinstance(val, quatf):
        out.append(_TAG_QUAT)
        out.extend(struct.pack("<4f", float(val.x), float(val.y), float(val.z), float(val.w)))
        return True

    if type(val) in (list, tuple, set, frozenset):
        tag = {list: _TAG_LIST, tuple: _TAG_TUPLE, set: _TAG_SET, frozenset: _TAG_FROZENSET}[type(val)]
        mark = len(out)
        out.append(tag)
        items = list(val)
        out.extend(struct.pack("<I", len(items)))
        for item in items:
            if not _pack_bin_value(item, out, _depth + 1):
                del out[mark:]
                return False
        return True

    if type(val) is dict:
        mark = len(out)
        out.append(_TAG_DICT)
        out.extend(struct.pack("<I", len(val)))
        for k, v in val.items():
            if not _pack_bin_value(k, out, _depth + 1) or not _pack_bin_value(v, out, _depth + 1):
                del out[mark:]
                return False
        return True

    return False


def _unpack_bin_value(mv: memoryview, pos: int) -> tuple[object, int]:
    tag = mv[pos]
    pos += 1
    if tag == _TAG_NONE:
        return None, pos
    if tag == _TAG_FALSE:
        return False, pos
    if tag == _TAG_TRUE:
        return True, pos
    if tag == _TAG_INT64:
        (v,) = struct.unpack_from("<q", mv, pos)
        return v, pos + 8
    if tag == _TAG_BIGINT:
        s, pos = _read_bin_str(mv, pos)
        return int(s), pos
    if tag == _TAG_FLOAT64:
        (v,) = struct.unpack_from("<d", mv, pos)
        return v, pos + 8
    if tag == _TAG_STR:
        return _read_bin_str(mv, pos)
    if tag in (_TAG_BYTES, _TAG_BYTEARRAY):
        (n,) = struct.unpack_from("<I", mv, pos)
        pos += 4
        b = bytes(mv[pos : pos + n])
        return (b if tag == _TAG_BYTES else bytearray(b)), pos + n
    if tag == _TAG_NPSCALAR:
        import numpy as np

        dt_str, pos = _read_bin_str(mv, pos)
        (n,) = struct.unpack_from("<I", mv, pos)
        pos += 4
        return np.frombuffer(mv[pos : pos + n], dtype=np.dtype(dt_str))[0], pos + n
    if tag == _TAG_NDARRAY:
        import numpy as np

        dt_str, pos = _read_bin_str(mv, pos)
        (ndim,) = struct.unpack_from("<I", mv, pos)
        pos += 4
        shape = struct.unpack_from(f"<{ndim}Q", mv, pos) if ndim else ()
        pos += 8 * ndim
        (n,) = struct.unpack_from("<Q", mv, pos)
        pos += 8
        arr = np.frombuffer(mv[pos : pos + n], dtype=np.dtype(dt_str)).reshape(shape).copy()
        return arr, pos + n
    if tag == _TAG_TENSOR:
        import numpy as np
        from infernux.nn._tensor import Tensor

        dt_name, pos = _read_bin_str(mv, pos)
        arr_dt_str, pos = _read_bin_str(mv, pos)
        dev, pos = _read_bin_str(mv, pos)
        rg = bool(mv[pos])
        pos += 1
        (ndim,) = struct.unpack_from("<I", mv, pos)
        pos += 4
        shape = struct.unpack_from(f"<{ndim}Q", mv, pos) if ndim else ()
        pos += 8 * ndim
        (n,) = struct.unpack_from("<Q", mv, pos)
        pos += 8
        arr = np.frombuffer(mv[pos : pos + n], dtype=np.dtype(arr_dt_str)).reshape(shape).copy()
        return Tensor(arr, dtype=dt_name, device=dev, requires_grad=rg), pos + n
    if tag == _TAG_VEC2:
        from infernux.lib import Vector2

        x, y = struct.unpack_from("<2f", mv, pos)
        return Vector2(x, y), pos + 8
    if tag == _TAG_VEC3:
        from infernux.lib import Vector3

        x, y, z = struct.unpack_from("<3f", mv, pos)
        return Vector3(x, y, z), pos + 12
    if tag == _TAG_VEC4:
        from infernux.lib import vec4f

        x, y, z, w = struct.unpack_from("<4f", mv, pos)
        return vec4f(x, y, z, w), pos + 16
    if tag == _TAG_QUAT:
        from infernux.lib import quatf

        x, y, z, w = struct.unpack_from("<4f", mv, pos)
        return quatf(x, y, z, w), pos + 16
    if tag in (_TAG_LIST, _TAG_TUPLE, _TAG_SET, _TAG_FROZENSET):
        (count,) = struct.unpack_from("<I", mv, pos)
        pos += 4
        items = []
        for _ in range(count):
            item, pos = _unpack_bin_value(mv, pos)
            items.append(item)
        if tag == _TAG_LIST:
            return items, pos
        if tag == _TAG_TUPLE:
            return tuple(items), pos
        if tag == _TAG_SET:
            return set(items), pos
        return frozenset(items), pos
    if tag == _TAG_DICT:
        (count,) = struct.unpack_from("<I", mv, pos)
        pos += 4
        d = {}
        for _ in range(count):
            k, pos = _unpack_bin_value(mv, pos)
            v, pos = _unpack_bin_value(mv, pos)
            d[k] = v
        return d, pos
    raise ValueError(f"Unknown binary Python snapshot tag {tag}")


def _capture_python_world_state(world_id: int) -> bytes:
    import numpy as np

    out = bytearray(_PY_STATE_MAGIC)
    comp_entries: list[bytes] = []
    for slot, scene in _iter_world_scenes(world_id):
        if scene is None:
            continue
        for go in scene._get_py_component_objects():
            if go is None:
                continue
            go_id = int(go.id)
            for idx, comp in enumerate(go.get_py_components()):
                if comp is None:
                    continue
                cpp_comp = getattr(comp, "_cpp_component", None)
                native_cid = int(cpp_comp.component_id) if cpp_comp is not None else int(comp.component_id)
                entry_buf = bytearray()
                entry_buf.extend(struct.pack("<iQQIB", int(slot), go_id, native_cid, int(idx), 1 if comp.enabled else 0))

                attr_buf = bytearray()
                attr_count = 0
                skipped_keys: list[str] = []
                for k, v in comp.__dict__.items():
                    if k in _FRAMEWORK_COMPONENT_DICT_KEYS:
                        continue
                    mark = len(attr_buf)
                    _write_bin_str(attr_buf, k)
                    if _pack_bin_value(v, attr_buf):
                        attr_count += 1
                    else:
                        del attr_buf[mark:]
                        skipped_keys.append(k)

                entry_buf.extend(struct.pack("<I", attr_count))
                entry_buf.extend(attr_buf)
                entry_buf.extend(struct.pack("<I", len(skipped_keys)))
                for sk in skipped_keys:
                    _write_bin_str(entry_buf, sk)

                field_buf = bytearray()
                field_count = 0
                raw_fields = comp.__dict__.get("_field_values")
                if isinstance(raw_fields, dict):
                    for fk, fv in raw_fields.items():
                        mark = len(field_buf)
                        _write_bin_str(field_buf, fk)
                        if _pack_bin_value(fv, field_buf):
                            field_count += 1
                        else:
                            del field_buf[mark:]
                entry_buf.extend(struct.pack("<I", field_count))
                entry_buf.extend(field_buf)
                comp_entries.append(bytes(entry_buf))

    out.extend(struct.pack("<I", len(comp_entries)))
    for ce in comp_entries:
        out.extend(ce)

    rng_items: list[tuple[str, object]] = [
        ("py", random.getstate()),
        ("np", np.random.get_state()),
    ]
    world_random = _world_random_module(world_id)
    if world_random is not None:
        rng_items.append(("world_py", world_random.getstate()))
    nn_mod = sys.modules.get("infernux.nn")
    if nn_mod is not None and hasattr(nn_mod, "get_rng_state"):
        from infernux.nn._random import _default, _world_random_state

        world_nn = _world_random_state(world_id)
        rng_items.append(("world_nn" if world_nn is not None else "nn", (world_nn if world_nn is not None else _default).get_state()))

    rng_buf = bytearray()
    rng_count = 0
    for rk, rv in rng_items:
        mark = len(rng_buf)
        _write_bin_str(rng_buf, rk)
        if _pack_bin_value(rv, rng_buf):
            rng_count += 1
        else:
            del rng_buf[mark:]
    out.extend(struct.pack("<I", rng_count))
    out.extend(rng_buf)
    return bytes(out)


def _restore_python_world_state_v1(world_id: int, raw: bytes, *, restore_global_rng: bool) -> None:
    envelope = json.loads(raw[len(_PY_STATE_MAGIC_V1):].decode("utf-8"))
    saved_map = {}
    for entry in envelope.get("comps", ()):
        saved_map[(int(entry["slot"]), int(entry["go"]), int(entry["cid"]), int(entry["idx"]))] = entry

    if saved_map:
        for slot, scene in _iter_world_scenes(world_id):
            if scene is None:
                continue
            for go in scene._get_py_component_objects():
                if go is None:
                    continue
                go_id = int(go.id)
                for idx, comp in enumerate(go.get_py_components()):
                    if comp is None:
                        continue
                    cpp_comp = getattr(comp, "_cpp_component", None)
                    native_cid = int(cpp_comp.component_id) if cpp_comp is not None else int(comp.component_id)
                    entry = saved_map.get((slot, go_id, native_cid, idx))
                    if entry is None:
                        continue
                    if bool(comp.enabled) != bool(entry["en"]):
                        comp.enabled = bool(entry["en"])
                    keep_skipped = set(entry.get("skip", ()))
                    saved_attrs = entry.get("attrs", {})
                    to_delete = [
                        k for k in comp.__dict__
                        if k not in _FRAMEWORK_COMPONENT_DICT_KEYS and k not in saved_attrs and k not in keep_skipped
                    ]
                    for k in to_delete:
                        comp.__dict__.pop(k, None)
                    for k, enc_v in saved_attrs.items():
                        comp.__dict__[k] = _decode_py_value(enc_v)
                    saved_fields = entry.get("fields")
                    if saved_fields:
                        target_fields = comp.__dict__.setdefault("_field_values", {})
                        for fk, enc_fv in saved_fields.items():
                            target_fields[fk] = _decode_py_value(enc_fv)

    rng = envelope.get("rng", {})
    if "world_py" in rng:
        world_random = _world_random_module(world_id)
        if world_random is None:
            raise RuntimeError("WorldSnapshot private random module is no longer available")
        world_random.setstate(_decode_py_value(rng["world_py"]))

    if "world_nn" in rng:
        from infernux.nn._random import _world_random_state
        world_nn = _world_random_state(world_id)
        if world_nn is None:
            raise RuntimeError("WorldSnapshot NN random owner is no longer available")
        world_nn.set_state(_decode_py_value(rng["world_nn"]))

    if restore_global_rng:
        import numpy as np
        if "py" in rng:
            random.setstate(_decode_py_value(rng["py"]))
        if "np" in rng:
            np.random.set_state(_decode_py_value(rng["np"]))
        if "nn" in rng:
            from infernux.nn._random import _default
            _default.set_state(_decode_py_value(rng["nn"]))


def _restore_python_world_state(world_id: int, raw: bytes, *, restore_global_rng: bool) -> None:
    if not raw:
        return
    if raw.startswith(_PY_STATE_MAGIC_V1):
        _restore_python_world_state_v1(world_id, raw, restore_global_rng=restore_global_rng)
        return
    if not raw.startswith(_PY_STATE_MAGIC):
        raise ValueError("Invalid WorldSnapshot Python state header")

    mv = memoryview(raw)
    pos = len(_PY_STATE_MAGIC)
    (comp_count,) = struct.unpack_from("<I", mv, pos)
    pos += 4
    saved_map = {}
    for _ in range(comp_count):
        slot, go_id, native_cid, idx, en = struct.unpack_from("<iQQIB", mv, pos)
        pos += struct.calcsize("<iQQIB")
        (attr_count,) = struct.unpack_from("<I", mv, pos)
        pos += 4
        attrs = {}
        for _ in range(attr_count):
            ak, pos = _read_bin_str(mv, pos)
            av, pos = _unpack_bin_value(mv, pos)
            attrs[ak] = av
        (skip_count,) = struct.unpack_from("<I", mv, pos)
        pos += 4
        skipped = set()
        for _ in range(skip_count):
            sk, pos = _read_bin_str(mv, pos)
            skipped.add(sk)
        (field_count,) = struct.unpack_from("<I", mv, pos)
        pos += 4
        fields = {}
        for _ in range(field_count):
            fk, pos = _read_bin_str(mv, pos)
            fv, pos = _unpack_bin_value(mv, pos)
            fields[fk] = fv
        saved_map[(slot, go_id, native_cid, idx)] = (bool(en), attrs, skipped, fields)

    if saved_map:
        for slot, scene in _iter_world_scenes(world_id):
            if scene is None:
                continue
            for go in scene._get_py_component_objects():
                if go is None:
                    continue
                go_id = int(go.id)
                for idx, comp in enumerate(go.get_py_components()):
                    if comp is None:
                        continue
                    cpp_comp = getattr(comp, "_cpp_component", None)
                    native_cid = int(cpp_comp.component_id) if cpp_comp is not None else int(comp.component_id)
                    entry = saved_map.get((slot, go_id, native_cid, idx))
                    if entry is None:
                        continue
                    en, saved_attrs, keep_skipped, saved_fields = entry
                    if bool(comp.enabled) != en:
                        comp.enabled = en
                    to_delete = [
                        k for k in comp.__dict__
                        if k not in _FRAMEWORK_COMPONENT_DICT_KEYS and k not in saved_attrs and k not in keep_skipped
                    ]
                    for k in to_delete:
                        comp.__dict__.pop(k, None)
                    comp.__dict__.update(saved_attrs)
                    if saved_fields:
                        target_fields = comp.__dict__.setdefault("_field_values", {})
                        target_fields.update(saved_fields)

    (rng_count,) = struct.unpack_from("<I", mv, pos)
    pos += 4
    rng = {}
    for _ in range(rng_count):
        rk, pos = _read_bin_str(mv, pos)
        rv, pos = _unpack_bin_value(mv, pos)
        rng[rk] = rv

    if "world_py" in rng:
        world_random = _world_random_module(world_id)
        if world_random is None:
            raise RuntimeError("WorldSnapshot private random module is no longer available")
        world_random.setstate(rng["world_py"])

    if "world_nn" in rng:
        from infernux.nn._random import _world_random_state
        world_nn = _world_random_state(world_id)
        if world_nn is None:
            raise RuntimeError("WorldSnapshot NN random owner is no longer available")
        world_nn.set_state(rng["world_nn"])

    if restore_global_rng:
        import numpy as np
        if "py" in rng:
            random.setstate(rng["py"])
        if "np" in rng:
            np.random.set_state(rng["np"])
        if "nn" in rng:
            from infernux.nn._random import _default
            _default.set_state(rng["nn"])


def _owner_session():
    from infernux.application import Application
    from infernux.engine.runtime_dispatch import assert_runtime_owner_thread
    assert_runtime_owner_thread()
    engine = Application._current_engine()
    session = engine._runtime_world_session if engine is not None else None
    if session is None or session.closed:
        raise RuntimeError('WorldManager requires an active Play session')
    from infernux.lib import SceneManager
    manager = SceneManager.instance()
    owner = int(manager._current_runtime_world_id)
    if owner != int(manager._authoring_runtime_world_id):
        if int(manager._get_runtime_world_handle(owner).management_session) != session.identity:
            raise RuntimeError('WorldManager callback belongs to a retired Play session')
    return session


def _post(session, name, action):
    from infernux.host.commands import MainThreadCommandQueue
    # A prior Play's accepted command can never mutate the next Play session.
    MainThreadCommandQueue.instance().post(name, lambda: action() if not session.closed else None)


@dataclass(eq=False, init=False)
class World:
    """Stable world handle returned immediately, including during preparation.

    state is preparing, ready, retiring, failed, cancelled or destroyed. Graph
    access requires ready. error remains available after failed/cancelled;
    handles remain inspectable after Stop without keeping native worlds alive.
    """
    _session_ref: object
    _handle: object

    def __init__(self, session, handle):
        # A retained terminal handle must not retain the initial template,
        # Engine, native graph, Python realms or shared GPU arena through it.
        self._session_ref = weakref.ref(session)
        self._handle = handle

    @property
    def _session(self):
        return self._session_ref()

    @property
    def id(self) -> int:
        return int(self._handle.id)

    @property
    def state(self) -> str:
        return self._handle.state

    @property
    def is_ready(self) -> bool:
        return self.state == 'ready'

    @property
    def error(self) -> str:
        return self._handle.error

    @property
    def pending_primary(self) -> bool:
        return self._handle.pending_primary

    @property
    def destroy_requested(self) -> bool:
        return self._handle.destroy_requested

    @property
    def display_in_game(self) -> bool:
        return self._handle.display_in_game

    @display_in_game.setter
    def display_in_game(self, value: bool):
        self._require_current()
        if type(value) is not bool:
            raise TypeError('display_in_game must be bool')
        if self.state not in {'preparing', 'ready'} or self.destroy_requested:
            raise RuntimeError('the world is no longer available for display')
        # Presentation metadata only: this never changes simulation scheduling.
        self._handle.display_in_game = value

    def _require_current(self):
        if _owner_session() is not self._session:
            raise ValueError('the world belongs to a different Play session')

    def get_scenes(self) -> tuple:
        """Return fully published loaded Scenes in this world's own order."""
        self._require_current()
        if not self.is_ready or self.destroy_requested:
            raise RuntimeError('the world scene graph is not available')
        from infernux.lib import SceneManager, _Infernux
        manager = SceneManager.instance()
        with _Infernux._RuntimeWorldScope(self.id):
            return tuple(manager.get_scene_at(index) for index in range(manager.scene_count))

    def get_active_scene(self):
        self._require_current()
        if not self.is_ready or self.destroy_requested:
            raise RuntimeError('the world scene graph is not available')
        from infernux.lib import SceneManager, _Infernux
        with _Infernux._RuntimeWorldScope(self.id):
            return SceneManager.instance().get_active_scene()

    def destroy(self) -> bool:
        return WorldManager.destroy_world(self)

    def save_snapshot(self) -> "WorldSnapshot":
        """Capture this live CPU/GPU world at a completed publication boundary.

        GPU capture synchronizes bounded device readbacks of resident solver state,
        including warm starts and sleep history. Publish physics authoring changes
        first; queued authored movement must finish an accepted fixed step.
        Snapshots require the same live world and unchanged published physical
        parameters and layout. Custom PhysicsParticipant private state is currently
        unsupported. CDS component columns, serializable Python component attributes,
        and initialized world-private stdlib and NN random state are included.
        Shared host Python/NumPy RNG state retains its all-world reset behavior.
        """
        self._require_current()
        if not self.is_ready or self.destroy_requested:
            raise RuntimeError('the world is not ready for snapshot capture')
        from infernux.lib import SceneManager
        native = SceneManager.instance()._save_world_snapshot(self.id)
        native._python_state_bytes = _capture_python_world_state(self.id)
        return WorldSnapshot(native)

    def restore_snapshot(self, snapshot: "WorldSnapshot") -> None:
        """Restore this live CPU/GPU world while retaining publication sequences.

        GPU restore completes the uploads for solver and participant state.
        Scene, component, and participant topology must still match the saved world.
        """
        if not isinstance(snapshot, WorldSnapshot):
            raise TypeError('restore_snapshot requires a WorldSnapshot')
        self._require_current()
        if not self.is_ready or self.destroy_requested:
            raise RuntimeError('the world is not ready for snapshot restore')
        from infernux.lib import SceneManager
        SceneManager.instance()._restore_world_snapshot(self.id, snapshot._native)
        _restore_python_world_state(self.id, bytes(snapshot._native._python_state_bytes), restore_global_rng=True)

    def __eq__(self, other):
        return isinstance(other, World) and self.id == other.id

    def __hash__(self, ):
        return hash(self.id)


class WorldSnapshot:
    """Transforms, solver and participant state, components, clocks, and random streams."""

    __slots__ = ("_native",)

    def __init__(self, native) -> None:
        self._native = native

    @property
    def source_world_id(self) -> int:
        return int(self._native.source_world_id)

    @property
    def uses_gpu_physics(self) -> bool:
        return bool(self._native.uses_gpu_physics)

    @property
    def transform_count(self) -> int:
        return int(self._native.transform_count)

    @property
    def rigidbody_count(self) -> int:
        return int(self._native.rigidbody_count)

    @property
    def jolt_byte_size(self) -> int:
        return int(self._native.jolt_byte_size)

    def to_bytes(self) -> bytes:
        return bytes(self._native.to_bytes())

    @classmethod
    def from_bytes(cls, payload: bytes) -> "WorldSnapshot":
        from infernux.lib import _Infernux
        return cls(_Infernux._WorldSnapshot.from_bytes(bytes(payload)))


class WorldManager:
    """One native runtime collection, shared by scripts, GUI and Host commands.

    Mutations are accepted in call order and committed at the next safe owner
    boundary. Background transports enter via MainThreadCommandQueue.run_sync;
    ordinary component calls receive World/tuple/bool, never CommandFuture.
    """

    @staticmethod
    def create_world() -> World:
        return WorldManager.create_worlds(1)[0]

    @staticmethod
    def create_worlds(count: int) -> tuple[World, ...]:
        if type(count) is not int or count < 0:
            raise ValueError('world count must be a non-negative integer')
        session = _owner_session()
        worlds = []
        for _ in range(count):
            handle = session.reserve()
            world = World(session, handle)
            worlds.append(world)
        if worlds:
            handles = tuple(world._handle for world in worlds)
            _post(session, 'WorldManager.create_worlds', lambda: session.request_create(handles))
        return tuple(worlds)

    @staticmethod
    def destroy_world(world: World) -> bool:
        if not isinstance(world, World):
            raise TypeError('destroy_world requires a World')
        world._require_current()
        session = world._session
        if world.destroy_requested or not session.can_retire_world(world._handle):
            return False
        world._handle.destroy_requested = True
        _post(session, 'WorldManager.destroy_world', lambda: session.destroy(world._handle))
        return True

    @staticmethod
    def set_primary_world(world: World) -> None:
        if not isinstance(world, World):
            raise TypeError('set_primary_world requires a World')
        world._require_current()
        from infernux.lib import SceneManager
        SceneManager.instance()._request_runtime_world_primary(world._handle)
        _post(world._session, 'WorldManager.set_primary_world',
              lambda: world._session.apply_primary(world._handle))

    @staticmethod
    def get_worlds() -> tuple[World, ...]:
        session = _owner_session()
        from infernux.lib import SceneManager
        handles = SceneManager.instance()._published_runtime_world_handles
        return tuple(World(session, handle) for handle in handles)

    @staticmethod
    def get_primary_world() -> World | None:
        session = _owner_session()
        from infernux.lib import SceneManager
        primary = SceneManager.instance()._primary_runtime_world_handle
        return World(session, primary) if primary is not None else None

    @staticmethod
    def get_current_world() -> World | None:
        """Return the runtime owner; an explicit authoring scope returns None.

        Native SceneManager already selects primary when no scope is present.
        """
        session = _owner_session()
        from infernux.lib import SceneManager
        manager = SceneManager.instance()
        identity = int(manager._current_runtime_world_id)
        if identity == int(manager._authoring_runtime_world_id):
            return None
        return World(session, manager._get_runtime_world_handle(identity))

    @staticmethod
    def set_world_count(count: int) -> tuple[World, ...]:
        """Idempotently request the total, including pending initial instances."""
        if type(count) is not int or count < 0:
            raise ValueError('world count must be a non-negative integer')
        session = _owner_session()
        from infernux.lib import SceneManager
        handles = SceneManager.instance()._managed_runtime_world_handles
        published = [handle for handle in handles if handle.state == 'ready' and not handle.destroy_requested]
        preparing = sorted((handle for handle in handles if handle.state == 'preparing'
                            and not handle.destroy_requested), key=lambda handle: handle.id)
        worlds = tuple(World(session, handle) for handle in (*published, *preparing))
        if len(worlds) < count:
            return worlds + WorldManager.create_worlds(count - len(worlds))
        for world in reversed(worlds[count:]):
            WorldManager.destroy_world(world)
        return worlds[:count]

    @staticmethod
    def get_world_statuses() -> tuple[World, ...]:
        """Return native current-Play management state, including lightweight terminals.

        Published worlds lead in actual primary order; preparing, retiring and
        terminal records follow. Terminal history ends at Stop; retaining a World
        keeps its metadata inspectable without keeping its graph or domain alive.
        """
        session = _owner_session()
        from infernux.lib import SceneManager
        return tuple(World(session, handle) for handle in SceneManager.instance()._managed_runtime_world_handles)

    @staticmethod
    def reset_masked(
        mask,
        snapshots: WorldSnapshot | list[WorldSnapshot] | tuple[WorldSnapshot, ...],
        *,
        worlds: tuple[World, ...] | list[World] | None = None,
        physics_only: bool = False,
    ) -> int:
        """Restore each selected CPU/GPU world from its own snapshot at a frame boundary.

        All selected snapshots are validated before any restoration starts. Supply
        one snapshot per world when selecting several worlds. Masks may reside on
        either CPU or GPU (``np.ndarray``, ``nn.Tensor``, ``compute.Buffer``, or sequence).
        When ``physics_only=True`` and ``mask`` resides on GPU, restoration executes
        on the GPU without reading ``mask`` back to the host. This path validates
        every candidate and returns the number of submitted worlds. Host masks
        return the number of selected worlds.
        """
        import numpy as np
        from infernux import compute
        from infernux.compute import Buffer
        from infernux.lib import SceneManager
        tensor_module = sys.modules.get("infernux.nn._tensor")
        tensor_type = getattr(tensor_module, "Tensor", ())

        target_worlds = tuple(worlds) if worlds is not None else WorldManager.get_worlds()
        for world in target_worlds:
            world._require_current()
        world_ids = [int(w.id) for w in target_worlds]

        if isinstance(snapshots, WorldSnapshot):
            snap_seq = (snapshots,)
            native_snaps = [snapshots._native]
        else:
            snap_seq = tuple(snapshots)
            if any(not isinstance(s, WorldSnapshot) for s in snap_seq):
                raise TypeError("snapshots must be WorldSnapshot or sequence of WorldSnapshot")
            native_snaps = [s._native for s in snap_seq]

        if physics_only and world_ids:
            gpu_buf = None
            byte_off = 0
            mask_mode = 1
            if isinstance(mask, Buffer) and mask.device == "gpu":
                if mask.element_count != len(world_ids):
                    raise ValueError(f"reset_masked mask length {mask.element_count} != world count {len(world_ids)}")
                if mask.dtype in ("int32", "uint32"):
                    gpu_buf = mask
                    byte_off = int(mask._byte_offset)
                    mask_mode = 1
            elif tensor_type and isinstance(mask, tensor_type) and mask.device == "gpu":
                if mask.numel() != len(world_ids):
                    raise ValueError(f"reset_masked mask length {mask.numel()} != world count {len(world_ids)}")
                m_contig = mask._contiguous_for_op()
                dt_name = m_contig._dtype_desc.name
                if dt_name in ("bool", "uint8", "int8"):
                    gpu_buf = m_contig._data
                    byte_off = int(gpu_buf._byte_offset) + int(m_contig._storage_offset)
                    mask_mode = 0
                elif dt_name in ("int32", "uint32"):
                    gpu_buf = m_contig._data
                    byte_off = int(gpu_buf._byte_offset) + int(m_contig._storage_offset) * 4
                    mask_mode = 1
                else:
                    from infernux.nn.dtypes import int32 as _i32

                    m_i32 = (m_contig != 0).to(dtype=_i32)
                    gpu_buf = m_i32._data
                    byte_off = int(gpu_buf._byte_offset)
                    mask_mode = 1
            if gpu_buf is not None and gpu_buf._native is not None:
                if gpu_buf._host is not None:
                    compute._flush_commands(gpu_buf._host)
                return int(
                    SceneManager.instance()._reset_worlds_gpu_masked(
                        world_ids, gpu_buf._native, byte_off, mask_mode, native_snaps
                    )
                )

        if isinstance(mask, Buffer):
            mask = mask.get_data().numpy(copy=False) if mask.device == "gpu" else mask.numpy(copy=False)
        elif tensor_type and isinstance(mask, tensor_type):
            mask = mask.detach().cpu().numpy() if mask.device == "gpu" else mask.detach().numpy()
        mask_np = (np.asarray(mask) != 0).astype(np.uint8).reshape(-1)

        if mask_np.shape[0] != len(world_ids):
            raise ValueError(f"reset_masked mask length {mask_np.shape[0]} != world count {len(world_ids)}")

        restored = int(SceneManager.instance()._reset_worlds_masked(world_ids, mask_np, native_snaps))
        if physics_only:
            return restored
        restore_rng = restored > 0 and bool(np.all(mask_np != 0))
        rng_restored = False
        for i, wid in enumerate(world_ids):
            if not mask_np[i]:
                continue
            snap_obj = snap_seq[0] if len(snap_seq) == 1 else snap_seq[i]
            _restore_python_world_state(
                wid,
                bytes(snap_obj._native._python_state_bytes),
                restore_global_rng=(restore_rng and not rng_restored),
            )
            rng_restored = True
        return restored

    @staticmethod
    def reset_physics_masked(
        mask,
        snapshots: WorldSnapshot | list[WorldSnapshot] | tuple[WorldSnapshot, ...],
        *,
        worlds: tuple[World, ...] | list[World] | None = None,
    ) -> int:
        """Restore physics with a device mask without reading it back.

        The world's current fixed timestep and gravity remain in effect.
        Host consumers of watched joints use the restored reaction publication
        when they next query a joint or advance the world.
        """
        return WorldManager.reset_masked(mask, snapshots, worlds=worlds, physics_only=True)

    @staticmethod
    def step_worlds_parallel(
        delta_time: float | None = None,
        *,
        worlds: tuple[World, ...] | list[World] | None = None,
        run_fixed_update: bool = True,
    ) -> int:
        """Advance multiple Play worlds by one fixed step concurrently.

        CPU Jolt worlds step in parallel across JobSystem worker threads; GPU worlds
        dispatch together in one batched InxPhyGpu submission. Fixed clocks and step
        indices advance identically across CPU and GPU worlds. If a world fails,
        independent worlds finish publishing their step before the error is raised.
        """
        _owner_session()
        from infernux.lib import SceneManager
        manager = SceneManager.instance()
        target_worlds = tuple(worlds) if worlds is not None else WorldManager.get_worlds()
        if not target_worlds:
            return 0
        for world in target_worlds:
            if not isinstance(world, World):
                raise TypeError("worlds must contain World instances")
            world._require_current()
            if not world.is_ready or world.destroy_requested:
                raise RuntimeError("step_worlds_parallel requires ready worlds")
        dt = float(manager.get_fixed_time_step() if delta_time is None else delta_time)
        world_ids = [int(w.id) for w in target_worlds]
        return int(manager._step_worlds_parallel(world_ids, dt, bool(run_fixed_update)))


__all__ = ['World', 'WorldSnapshot', 'WorldManager']
