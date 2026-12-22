"""Read and write .inm v3 model assets and share loaded weights across worlds."""

from __future__ import annotations

import json
import math
import os
from typing import Any, Callable

import numpy as np

from .dtypes import QuantizationSpec, resolve_dtype as normalize_dtype
from ._tensor import Tensor
from .modules import Module


_DTYPE_EXT_MAP: dict[str, str] = {
    "float32": ".f32",
    "tf32": ".f32",
    "float16": ".f16",
    "bfloat16": ".bf16",
    "float8_e4m3fn": ".e4m3",
    "float8_e5m2": ".e5m2",
    "int8": ".i8",
    "uint8": ".u8",
    "int4": ".i4",
    "uint4": ".u4",
    "nf4": ".nf4",
    "int16": ".i16",
    "uint16": ".u16",
    "int32": ".i32",
    "uint32": ".u32",
    "int64": ".i64",
    "uint64": ".u64",
    "float64": ".f64",
    "complex64": ".c64",
    "bool": ".u8",
}


def _raw_tensor_bytes(tensor: Tensor) -> np.ndarray:
    """Return a 1D uint8 NumPy view of a Tensor's raw packed storage on CPU."""
    from ._tensor import _read_raw_storage_bytes

    t_cpu = tensor.detach().cpu() if tensor.device != "cpu" else tensor.detach()
    t_contig = t_cpu._contiguous_for_op()
    raw_b = _read_raw_storage_bytes(t_contig._data, int(t_contig.nbytes))
    return np.frombuffer(raw_b, dtype=np.uint8)


def _quant_to_dict(qspec: QuantizationSpec | None) -> dict[str, Any] | None:
    if qspec is None:
        return None
    d: dict[str, Any] = {
        "scheme": qspec.scheme,
        "group_size": int(qspec.group_size or 0),
    }
    if qspec.axis is not None:
        d["axis"] = int(qspec.axis)
    if qspec.amax is not None:
        d["amax"] = float(qspec.amax)
    if isinstance(qspec.scale, (int, float, np.floating)):
        d["scale"] = float(qspec.scale)
    elif qspec.scale is not None:
        arr = qspec.scale.detach().cpu().numpy() if isinstance(qspec.scale, Tensor) else np.asarray(qspec.scale, dtype=np.float32)
        if arr.ndim == 0:
            d["scale"] = float(arr)
        else:
            d["scale_list"] = arr.reshape(-1).tolist()
            d["scale_shape"] = list(arr.shape)
    if isinstance(qspec.zero_point, (int, float, np.integer)):
        d["zero_point"] = int(qspec.zero_point)
    return d


def _quant_from_dict(d: dict[str, Any] | None) -> QuantizationSpec | None:
    if not d:
        return None
    scale: Any = d.get("scale", 1.0)
    if "scale_list" in d:
        scale = np.asarray(d["scale_list"], dtype=np.float32).reshape(tuple(d.get("scale_shape", (-1,))))
    zp = d.get("zero_point", 0)
    return QuantizationSpec(
        scale=scale,
        zero_point=zp,
        group_size=int(d.get("group_size", 0)),
        scheme=str(d.get("scheme", "per_tensor")),
        axis=None if d.get("axis") is None else int(d["axis"]),
        amax=None if d.get("amax") is None else float(d["amax"]),
    )


def _tensor_from_raw_bytes(
    raw_u8: np.ndarray | memoryview | bytes,
    shape: tuple[int, ...],
    dtype_name: str,
    *,
    device: str = "cpu",
    requires_grad: bool = False,
    qspec: QuantizationSpec | None = None,
    shared_buffer=None,
) -> Tensor:
    import math
    from ._tensor import _allocate_packed_storage

    dt = normalize_dtype(dtype_name)
    if shared_buffer is not None and device == "cpu":
        return Tensor._from_buffer(
            shared_buffer,
            tuple(int(d) for d in shape),
            dtype_desc=dt,
            requires_grad=requires_grad,
            quant_spec=qspec,
        )
    raw_b = bytes(raw_u8)
    buf = _allocate_packed_storage(raw_b, dt, math.prod(shape) if shape else 1, device)
    try:
        return Tensor._from_buffer(
            buf,
            tuple(int(d) for d in shape),
            dtype_desc=dt,
            requires_grad=requires_grad,
            quant_spec=qspec,
        )
    finally:
        buf.close()


def _tensor_from_borrowed_cpu_blob(
    blob_view: memoryview,
    shape: tuple[int, ...],
    dtype_name: str,
    *,
    owner_handle: Any,
    qspec: QuantizationSpec | None = None,
) -> Tensor:
    """Wrap a read-only mmap/blob memoryview on CPU without copying when 4-byte aligned."""
    from infernux._compiler.kernel_contract import ARRAY_KINDS
    from infernux import compute
    from .dtypes import resolve_dtype

    dt = resolve_dtype(dtype_name)
    numel = math.prod(shape) if shape else 1
    if numel > 0 and len(blob_view) > 0:
        u8_arr = np.frombuffer(blob_view, dtype=np.uint8)
        ptr = int(u8_arr.ctypes.data)
        if dt.name in ARRAY_KINDS and ptr % int(dt.carrier_np_dtype.itemsize) == 0:
            carrier = u8_arr.view(dt.carrier_np_dtype).reshape((numel,))
            carrier.flags.writeable = False
            buf = object.__new__(compute.Buffer)
            buf._configure((numel,), compute._buffer_dtype(dt.carrier_np_dtype), "cpu")
            buf._array = carrier
            buf._readonly = True
            buf._ownership = "borrowed"
            buf._mmap_owner = owner_handle  # type: ignore[attr-defined]
            return Tensor._from_buffer(
                buf,
                tuple(int(d) for d in shape),
                dtype_desc=dt,
                requires_grad=False,
                quant_spec=qspec,
                shared_input=True,
                _adopt_readonly=True,
            )
        if dt.name not in ARRAY_KINDS and len(blob_view) % 4 == 0 and ptr % 4 == 0:
            words = u8_arr.view(np.uint32).reshape((len(blob_view) // 4,))
            words.flags.writeable = False
            buf = object.__new__(compute.Buffer)
            buf._configure((words.size,), compute._buffer_dtype(np.uint32), "cpu")
            buf._array = words
            buf._readonly = True
            buf._ownership = "borrowed"
            buf._mmap_owner = owner_handle  # type: ignore[attr-defined]
            return Tensor._from_buffer(
                buf,
                tuple(int(d) for d in shape),
                dtype_desc=dt,
                requires_grad=False,
                quant_spec=qspec,
                shared_input=True,
                _adopt_readonly=True,
            )
    return _tensor_from_raw_bytes(
        blob_view,
        shape,
        dtype_name,
        device="cpu",
        requires_grad=False,
        qspec=qspec,
    )


class NeuralAsset:
    """Loaded .inm v3 asset with shared weight storage."""

    def __init__(
        self,
        asset_key: str,
        header: dict[str, Any],
        shared_tensors: dict[str, Tensor],
        *,
        native_handle=None,
    ) -> None:
        self.asset_key = asset_key
        self.header = header
        self._shared_tensors = shared_tensors
        self._native_handle = native_handle

    @property
    def tensor_names(self) -> tuple[str, ...]:
        return tuple(self._shared_tensors.keys())

    @property
    def resident_bytes(self) -> int:
        if self._native_handle is not None:
            return int(self._native_handle.resident_bytes)
        return sum(int(t.nbytes) for t in self._shared_tensors.values())

    def get_tensor(self, name: str, *, writable_copy: bool = False) -> Tensor:
        """Return a read-only shared view, or an independent writable copy."""
        t = self._shared_tensors[name]
        if writable_copy:
            return t.clone()
        view = t.detach()
        view._shared_input = True
        return view

    def state_dict(self, *, writable_copy: bool = False) -> dict[str, Tensor]:
        return {k: self.get_tensor(k, writable_copy=writable_copy) for k in self._shared_tensors}

    def bind_shared_module(
        self,
        module_or_factory: Module | Callable[[], Module],
        *,
        world_id: int = 0,
        trainable: bool = False,
        strict: bool = True,
    ) -> Module:
        """Bind a module to the asset's shared weight buffers."""
        mod = module_or_factory() if callable(module_or_factory) and not isinstance(module_or_factory, Module) else module_or_factory
        mod.load_state_dict(self.state_dict(writable_copy=trainable), strict=strict, assign=not trainable)
        for _, prm in mod.named_parameters():
            prm.requires_grad = bool(trainable and prm._dtype_desc.can_require_grad)
        mod.train(self.header.get("training", self.header.get("definition", {}).get("training", True)))
        object.__setattr__(mod, "_bound_world_id", int(world_id))
        object.__setattr__(mod, "_neural_asset_key", self.asset_key)
        return mod


def save_neural_asset(
    model: Module,
    path: str | os.PathLike[str],
    *,
    optimizer: Any = None,
    page_align: bool = True,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save named tensor state to INM3, including optional optimizer state.

    This state format requires an authored Module to execute. Use ``export`` or
    ``bake`` for the executable fixed graph accepted by ``nn.load``.
    """
    from infernux import lib
    from infernux.core.document_store import PathWriteScope
    from .model import _model_path

    resolved = _model_path(path, writing=True)
    tensors_meta: list[dict[str, Any]] = []
    sources: list[tuple[str, np.ndarray]] = []
    pinned_arrays: list[np.ndarray] = []

    param_map = dict(model.named_parameters())
    buffer_map = {name: buf for name, _, _, buf in model._buffer_tree(include_non_persistent=False)}
    if optimizer is not None:
        for group in optimizer.param_groups:
            optimizer._settings(group)
        if any(id(prm) not in {id(p) for p in param_map.values()} for prm in optimizer._params):
            raise ValueError("checkpoint optimizer contains parameters outside the saved model")
        optimizer._require_idle()

    for idx, (name, prm) in enumerate(param_map.items()):
        dt_name = prm._dtype_desc.name
        ext = _DTYPE_EXT_MAP.get(dt_name, ".bin")
        entry_path = f"tensors/p_{idx}{ext}"
        raw = _raw_tensor_bytes(prm).copy()
        pinned_arrays.append(raw)
        sources.append((entry_path, raw))
        tensors_meta.append(
            {
                "name": name,
                "entry": entry_path,
                "dtype": dt_name,
                "shape": list(prm.shape),
                "bytes": int(raw.size),
                "requires_grad": bool(prm.requires_grad),
                "is_buffer": False,
                "quant": _quant_to_dict(prm._quant_spec),
            }
        )
        if optimizer is not None and prm.grad is not None:
            g_dt_name = prm.grad._dtype_desc.name
            g_ext = _DTYPE_EXT_MAP.get(g_dt_name, ".bin")
            g_entry = f"gradients/g_{idx}{g_ext}"
            g_raw = _raw_tensor_bytes(prm.grad).copy()
            pinned_arrays.append(g_raw)
            sources.append((g_entry, g_raw))
            tensors_meta.append(
                {
                    "name": f"__grad__:{name}",
                    "entry": g_entry,
                    "dtype": g_dt_name,
                    "shape": list(prm.grad.shape),
                    "bytes": int(g_raw.size),
                    "requires_grad": False,
                    "is_buffer": True,
                    "quant": None,
                }
            )

    for idx, (name, buf) in enumerate(buffer_map.items()):
        if buf is None:
            continue
        b_dt_name = buf._dtype_desc.name
        ext = _DTYPE_EXT_MAP.get(b_dt_name, ".bin")
        entry_path = f"buffers/b_{idx}{ext}"
        raw = _raw_tensor_bytes(buf).copy()
        pinned_arrays.append(raw)
        sources.append((entry_path, raw))
        tensors_meta.append(
            {
                "name": name,
                "entry": entry_path,
                "dtype": b_dt_name,
                "shape": list(buf.shape),
                "bytes": int(raw.size),
                "requires_grad": False,
                "is_buffer": True,
                "quant": _quant_to_dict(buf._quant_spec),
            }
        )

    opt_meta: dict[str, Any] | None = None
    if optimizer is not None:
        opt_kind = type(optimizer).__name__.lower()
        opt_slots: list[dict[str, Any]] = []
        id_to_name = {id(p): name for name, p in param_map.items()}
        for s_idx, (pname, prm) in enumerate(param_map.items()):
            st_dict = optimizer.get_param_state(prm) if hasattr(optimizer, "get_param_state") else (getattr(optimizer, "_eager_state", None) or {}).get(id(prm))
            if not st_dict:
                continue
            slot_record: dict[str, Any] = {"param": pname, "step": int(st_dict.get("step", 0))}
            for m_key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer", "velocity"):
                val = st_dict.get(m_key)
                if val is None:
                    continue
                arr = np.asarray(val, dtype=np.float32) if not isinstance(val, Tensor) else val.detach().cpu().numpy().astype(np.float32)
                raw = np.ascontiguousarray(arr).view(np.uint8).reshape(-1).copy()
                pinned_arrays.append(raw)
                m_entry = f"optim/o_{s_idx}_{m_key}.f32"
                sources.append((m_entry, raw))
                slot_record[m_key] = {"entry": m_entry, "shape": list(arr.shape), "bytes": int(raw.size)}
            opt_slots.append(slot_record)

        groups_meta = []
        for grp in getattr(optimizer, "param_groups", ()):
            g_copy = {k: v for k, v in grp.items() if k != "params"}
            g_copy["param_names"] = [id_to_name.get(id(p), "") for p in grp.get("params", ())]
            groups_meta.append(g_copy)
        opt_meta = {
            "kind": opt_kind,
            "committed_steps": int(getattr(optimizer, "_committed_steps", 0)),
            "param_groups": groups_meta,
            "slots": opt_slots,
        }
        if hasattr(optimizer, "_decoupled"):
            opt_meta["decoupled_weight_decay"] = bool(optimizer._decoupled)

    header_dict: dict[str, Any] = {
        "format": "inm3",
        "kind": "checkpoint_v3" if optimizer is not None else "neural_asset_v3",
        "training": bool(getattr(model, "training", True)),
        "tensors": tensors_meta,
    }
    if opt_meta is not None:
        header_dict["optimizer_v3"] = opt_meta
    if extra_metadata:
        header_dict["metadata"] = extra_metadata

    header_bytes = json.dumps(header_dict, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    with PathWriteScope.begin_write([resolved]):
        return lib._Infernux._inxpack_write(
            sources,
            resolved,
            profile="development",
            text_header=header_bytes.decode("utf-8"),
            page_align=bool(page_align),
            force_store=True,
        )


def _asset_specs(header: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize named-state and fixed-graph INM weight capabilities."""
    if header.get("format") == "inm3":
        if header.get("kind") not in ("neural_asset_v3", "checkpoint_v3") or not isinstance(header.get("tensors"), list):
            raise ValueError("invalid INM3 named tensor state header")
        specs = header["tensors"]
    elif header.get("kind") in ("model", "checkpoint") and header.get("dtype") == "float32-le":
        from .model import _read_facts

        definition, _ = _read_facts(header, header["kind"])
        specs = [dict(name=spec.name, entry=f"parameters/{index}.f32", dtype="float32",
                      shape=list(spec.shape), bytes=math.prod(spec.shape) * 4,
                      requires_grad=spec.requires_grad, is_buffer=False)
                 for index, spec in enumerate(definition.parameters)]
        specs += [dict(row, entry=f"buffers/{index}.f32", bytes=math.prod(row["shape"]) * 4,
                       is_buffer=True) for index, row in enumerate(header.get("buffers", ()))]
    else:
        raise ValueError("unsupported INM neural asset format or capabilities")
    names, entries = set(), set()
    if type(header.get("training", header.get("definition", {}).get("training"))) is not bool:
        raise ValueError("INM capture training flag must be bool")
    for spec in specs:
        shape = spec["shape"]
        dtype = normalize_dtype(spec["dtype"])
        if (not isinstance(spec["name"], str) or not spec["name"] or spec["name"] in names
                or not isinstance(spec["entry"], str) or not spec["entry"] or spec["entry"] in entries
                or not isinstance(shape, (list, tuple)) or any(type(d) is not int or d < 0 for d in shape)
                or type(spec["bytes"]) is not int or spec["bytes"] != dtype.storage_bytes(math.prod(shape))):
            raise ValueError("invalid INM tensor names, dimensions or byte sizes")
        names.add(spec["name"])
        entries.add(spec["entry"])
    return specs


def load_neural_asset(
    path_or_vfs_uri: str | os.PathLike[str],
    *,
    asset_key: str | None = None,
    device: str = "cpu",
    vfs=None,
    prefer_mmap: bool = True,
) -> NeuralAsset:
    """Load named weights from INM3 state or an exported fixed graph.

    The returned asset binds to an authored Module; only fixed graph files
    also support class-independent execution through ``nn.load``.
    """
    from infernux import lib

    uri_str = os.fsdecode(path_or_vfs_uri)
    if vfs is not None and vfs.exists(uri_str):
        import struct

        # Stream only the INM envelope prefix and TOC from the VFS mount without reading the full archive.
        probe = vfs.read_range(uri_str, 0, 4096)
        if not probe.startswith(b"INM2\n"):
            raise ValueError(f"Invalid INM header on VFS asset: {uri_str}")
        nl1 = probe.index(b"\n", 5)
        hdr_len = int(probe[5:nl1].decode("ascii"))
        hdr_start = nl1 + 1
        hdr_bytes = (
            probe[hdr_start : hdr_start + hdr_len]
            if hdr_start + hdr_len <= len(probe)
            else vfs.read_range(uri_str, hdr_start, hdr_len)
        )
        header = json.loads(hdr_bytes.decode("utf-8"))
        specs = _asset_specs(header)
        bin_base = hdr_start + hdr_len + 1
        inx_hdr = vfs.read_range(uri_str, bin_base, 88)
        magic, _hdr_sz, _flags, entry_sz, _r0, toc_off, toc_bytes, pay_off, _pay_b, entry_cnt, _str_bytes, _raw_b = (
            struct.unpack_from("<8sIIIIQQQQQQQ", inx_hdr, 0)
        )
        if magic != b"INXPKG\x00\x00":
            raise ValueError("Invalid embedded InxPack magic in VFS INM stream")
        toc_buf = vfs.read_range(uri_str, bin_base + toc_off, toc_bytes)
        str_table_rel = 24 + entry_cnt * entry_sz
        entry_offsets: dict[str, tuple[int, int]] = {}
        for i in range(entry_cnt):
            p_off, p_len, _ef, e_pay_off, _e_stored, e_raw, e_codec = struct.unpack_from(
                "<QIIQQQB", toc_buf, 24 + i * entry_sz
            )
            epath = toc_buf[str_table_rel + p_off : str_table_rel + p_off + p_len].decode("utf-8")
            if e_codec != 0:
                raise ValueError(f"Expected uncompressed Store tensor entry in INM3: {epath}")
            entry_offsets[epath] = (bin_base + pay_off + e_pay_off, e_raw)

        shared_map: dict[str, Tensor] = {}
        for spec in specs:
            tname = spec["name"]
            if tname.startswith("__grad__:"):
                continue
            off, rlen = entry_offsets[spec["entry"]]
            if rlen != spec["bytes"]:
                raise ValueError("INM tensor entry size differs from its specification")
            slice_u8 = vfs.stream_mip_or_lod_chunk(uri_str, off, rlen, dtype=np.uint8)
            shared_map[tname] = _tensor_from_raw_bytes(
                slice_u8,
                tuple(spec["shape"]),
                spec["dtype"],
                device=device,
                requires_grad=False,
                qspec=_quant_from_dict(spec.get("quant")),
            )
        for tensor in shared_map.values():
            tensor._shared_input = True
        return NeuralAsset(asset_key or uri_str, header, shared_map)

    from .model import _model_path

    resolved = _model_path(uri_str, writing=False)
    key = asset_key or os.path.normcase(os.path.abspath(resolved))
    stat = os.stat(resolved)
    generation = (os.path.normcase(os.path.abspath(resolved)), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    if _PYTHON_SHARED_ASSET_SOURCES.get(key) != generation:
        lib._Infernux._neural_registry_evict(key)
        for cached_key in tuple(_PYTHON_SHARED_ASSET_CACHE):
            if cached_key[0] == key:
                del _PYTHON_SHARED_ASSET_CACHE[cached_key]
    _PYTHON_SHARED_ASSET_SOURCES[key] = generation
    native_asset = lib._Infernux._neural_registry_load_or_get(key, resolved, bool(prefer_mmap))
    header = json.loads(native_asset.metadata_json)
    specs = _asset_specs(header)

    # Cache read-only CPU buffers by asset and device so worlds can share storage.
    cache_key = (key, device)
    cached = _PYTHON_SHARED_ASSET_CACHE.get(cache_key)
    if cached is not None and cached._native_handle is native_asset:
        return cached

    shared_tensors: dict[str, Tensor] = {}
    for spec in specs:
        tname = spec["name"]
        if tname.startswith("__grad__:"):
            continue
        blob_view = native_asset.blob_memoryview(tname)
        if blob_view.nbytes != spec["bytes"]:
            raise ValueError("INM tensor entry size differs from its specification")
        qspec_obj = _quant_from_dict(spec.get("quant"))
        if device == "cpu":
            shared_tensors[tname] = _tensor_from_borrowed_cpu_blob(
                blob_view,
                tuple(spec["shape"]),
                spec["dtype"],
                owner_handle=native_asset,
                qspec=qspec_obj,
            )
        else:
            shared_tensors[tname] = _tensor_from_raw_bytes(
                blob_view,
                tuple(spec["shape"]),
                spec["dtype"],
                device=device,
                requires_grad=False,
                qspec=qspec_obj,
            )
        shared_tensors[tname]._shared_input = True

    asset_obj = NeuralAsset(key, header, shared_tensors, native_handle=native_asset)
    _PYTHON_SHARED_ASSET_CACHE[cache_key] = asset_obj
    return asset_obj


def load_neural_checkpoint(
    path: str | os.PathLike[str],
    model: Module,
    optimizer: Any = None,
    *,
    device: str = "cpu",
    strict: bool = True,
) -> dict[str, Any]:
    """Restore multi-precision weights, gradients, buffers, and ``AdamW``/``SGD`` optimizer state from ``.inm`` v3."""
    from infernux import lib
    from .model import _model_path

    resolved = _model_path(path, writing=False)
    reader = lib._Infernux._InxPackReader(resolved)
    try:
        manifest = reader.manifest
        th = manifest["text_header"]
        header = json.loads(th.decode("utf-8") if isinstance(th, bytes) else th)
        if header.get("format") != "inm3" or header.get("kind") != "checkpoint_v3":
            raise ValueError("load_neural_checkpoint expects an inm3 checkpoint file")
        specs = _asset_specs(header)
        entries = {row["path"]: row["raw_bytes"] for row in manifest["files"]}
        for spec in specs:
            if entries.get(spec["entry"]) != spec["bytes"]:
                raise ValueError("checkpoint tensor entry size differs from its specification")

        sd: dict[str, Tensor] = {}
        grads: dict[str, Tensor] = {}
        for spec in specs:
            raw = np.empty((int(spec["bytes"]),), dtype=np.uint8)
            if raw.size > 0:
                reader.read_into(spec["entry"], raw)
            t = _tensor_from_raw_bytes(
                raw,
                tuple(spec["shape"]),
                spec["dtype"],
                device=device,
                requires_grad=bool(spec.get("requires_grad", False)),
                qspec=_quant_from_dict(spec.get("quant")),
            )
            name = spec["name"]
            if name.startswith("__grad__:"):
                grads[name[len("__grad__:") :]] = t
            else:
                sd[name] = t

        param_map = dict(model.named_parameters())
        for pname, gradient in grads.items():
            if pname in param_map and (gradient.shape != param_map[pname].shape
                                       or gradient._dtype_desc != param_map[pname]._dtype_desc):
                raise ValueError("checkpoint gradient shape or dtype differs from its parameter")
        opt_info = header.get("optimizer_v3")
        if not isinstance(opt_info, dict):
            raise ValueError("INM3 checkpoint is missing optimizer state")
        opt_state = None
        if optimizer is not None and opt_info is not None:
            optimizer._require_idle()
            if opt_info["kind"] != optimizer._kind:
                raise ValueError("checkpoint optimizer kind differs from the requested optimizer")
            param_ids = {id(prm): index for index, prm in enumerate(optimizer._params)}
            groups = []
            if len(opt_info["param_groups"]) != len(optimizer.param_groups):
                raise ValueError("checkpoint optimizer parameter groups differ")
            for saved, current in zip(opt_info["param_groups"], optimizer.param_groups):
                names = saved["param_names"]
                if (any(name not in param_map for name in names)
                        or tuple(id(param_map[name]) for name in names) != tuple(id(prm) for prm in current["params"])):
                    raise ValueError("checkpoint optimizer parameter names or ordering differ")
                group = {key: value for key, value in saved.items() if key != "param_names"}
                optimizer._settings(group)
                group["params"] = [param_ids[id(param_map[name])] for name in names]
                groups.append(group)
            committed = opt_info["committed_steps"]
            if type(committed) is not int or committed < 0:
                raise ValueError("invalid checkpoint optimizer step count")
            state = {}
            for slot in opt_info.get("slots", ()):
                pname = slot["param"]
                prm = param_map.get(pname)
                if prm is None or id(prm) not in param_ids:
                    raise ValueError("checkpoint optimizer slot refers to an unknown parameter")
                if param_ids[id(prm)] in state:
                    raise ValueError("checkpoint optimizer contains duplicate parameter slots")
                step = slot.get("step", 0)
                if type(step) is not int or step < 0:
                    raise ValueError("invalid checkpoint optimizer slot step")
                st_entry: dict[str, Any] = {"step": step}
                if optimizer._kind in ("adam", "adamw") and not all(key in slot for key in ("exp_avg", "exp_avg_sq")):
                    raise ValueError("checkpoint Adam slot is missing its moment tensors")
                for m_key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer", "velocity"):
                    if m_key in slot:
                        m_info = slot[m_key]
                        if (tuple(m_info["shape"]) != prm.shape
                                or m_info["bytes"] != math.prod(prm.shape) * 4
                                or entries.get(m_info["entry"]) != m_info["bytes"]):
                            raise ValueError("checkpoint optimizer slot shape or byte size differs")
                        raw_m = np.empty((int(m_info["bytes"]),), dtype=np.uint8)
                        if raw_m.size > 0:
                            reader.read_into(m_info["entry"], raw_m)
                        st_entry[m_key] = Tensor(raw_m.view("<f4").reshape(tuple(m_info["shape"])), device=device)
                state[param_ids[id(prm)]] = st_entry
            opt_state = dict(kind=opt_info["kind"], committed_steps=committed, param_groups=groups, state=state)

        model.load_state_dict(sd, strict=strict, assign=False)
        for pname, prm in param_map.items():
            gradient = grads.get(pname)
            prm._grad = None if gradient is None else gradient.to(device=prm.device, dtype=prm._dtype_desc)
        for spec in specs:
            if not spec.get("is_buffer") and spec["name"] in param_map:
                param_map[spec["name"]].requires_grad = bool(spec.get("requires_grad", False))
        model.train(header["training"])
        if opt_state is not None:
            groups = opt_state["param_groups"]
            if optimizer._kind == "sgd":
                general = any(g.get("momentum", 0) or g.get("weight_decay", 0)
                              or g.get("nesterov", False) or g.get("maximize", False) for g in groups)
            else:
                general = any(g.get("amsgrad", False) or g.get("maximize", False) for g in groups)
                optimizer._decoupled = bool(opt_info.get("decoupled_weight_decay", optimizer._kind == "adamw"))
            optimizer._uses_general_step = general
            optimizer._eager_state.clear()
            optimizer._state = (None,) * len(optimizer._params)
            optimizer.load_state_dict(opt_state)
            optimizer._clear_programs()
        return header
    finally:
        reader.close()


def clear_shared_neural_asset_cache() -> None:
    from infernux import lib

    _PYTHON_SHARED_ASSET_CACHE.clear()
    _PYTHON_SHARED_ASSET_SOURCES.clear()
    lib._Infernux._neural_registry_clear()


_PYTHON_SHARED_ASSET_CACHE: dict[tuple[str, str], NeuralAsset] = {}
_PYTHON_SHARED_ASSET_SOURCES: dict[str, tuple] = {}


__all__ = [
    "NeuralAsset",
    "clear_shared_neural_asset_cache",
    "load_neural_asset",
    "load_neural_checkpoint",
    "save_neural_asset",
]
