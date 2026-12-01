"""Bind component, Transform, physics, and Material properties to unified CPU/GPU batch containers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


class Channel:
    """An ordered field selection supporting CPU and GPU Tensor, Buffer, and NumPy I/O."""

    def __init__(
        self,
        targets: Sequence,
        prop=None,
        *,
        fields: Sequence[str] | None = None,
        dtype=None,
        device: str | None = None,
    ) -> None:
        from infernux._batch_properties import _names

        targets = tuple(targets)
        if not targets:
            raise ValueError("Channel requires at least one target or world group")
        if device not in (None, "cpu", "gpu"):
            raise ValueError(f"Unsupported Channel device {device!r}")
        names = _names(prop, fields)
        self._prop = names[0] if prop is not None else None
        self._fields = names if fields is not None else None
        self._dtype = dtype
        self._device = device

        self.is_multi_world = isinstance(targets[0], (list, tuple))
        if self.is_multi_world:
            groups = tuple(tuple(group) for group in targets)
            self.num_worlds = len(groups)
            self.num_entities = len(groups[0])
            if not self.num_entities or any(len(group) != self.num_entities for group in groups):
                raise ValueError("Channel requires equally sized, nonempty world groups")
            self._targets = tuple(target for group in groups for target in group)
        else:
            self.num_worlds, self.num_entities = 1, len(targets)
            self._targets = targets

        self._transform_handle = None
        from infernux import batch as _batch_mod

        if self._targets and not isinstance(self._targets[0], _batch_mod._get_lib().TransformBatchHandle):
            try:
                if _batch_mod._is_transform_list(self._targets):
                    self._transform_handle = _batch_mod.create_batch_handle(list(self._targets))
            except Exception:
                self._transform_handle = None

    @property
    def leading_shape(self) -> tuple[int, ...]:
        return (self.num_worlds, self.num_entities) if self.is_multi_world else (self.num_entities,)

    def __len__(self) -> int:
        return len(self._targets)

    def read(self, *, out=None, as_tensor=False, device=None, deferred=False,
             finish_within_frames=None, finish_within_ms=None, budget=None):
        """Gather fresh target values into a batch destination or return newly allocated values."""
        from infernux._batch_properties import _allocate_gpu_destinations
        from infernux.batch import batch_read
        from infernux.compute import Buffer
        from infernux.nn import as_tensor as to_tensor

        device = self._device if device is None else device
        if device not in (None, "cpu", "gpu"):
            raise ValueError(f"Unsupported Channel device {device!r}")
        if device == "gpu" and deferred:
            raise TypeError("Deferred reads publish CPU snapshot buffers")
        if device is not None and out is not None:
            destinations = out.values() if isinstance(out, Mapping) else (out,)
            if any(getattr(value, "device", "cpu") != device for value in destinations):
                raise TypeError(f"Channel destination must reside on {device}")
        if deferred and (as_tensor or self._dtype is not None):
            raise TypeError("convert the snapshot Buffer after the deferred batch read")

        allocated_gpu = False
        if device == "gpu" and out is None:
            out = _allocate_gpu_destinations(self._targets, self._prop, self._fields)
            allocated_gpu = True

        batch_targets = self._transform_handle if self._transform_handle is not None else self._targets
        values = batch_read(
            batch_targets,
            self._prop,
            fields=self._fields,
            out=out,
            deferred=deferred,
            finish_within_frames=finish_within_frames,
            finish_within_ms=finish_within_ms,
            budget=budget,
            leading_shape=self.leading_shape if self.is_multi_world else None,
        )
        if deferred:
            return values
        if out is not None and not allocated_gpu:
            if as_tensor:
                def _to_t(val):
                    dev = getattr(val, "device", "cpu")
                    return to_tensor(val, dtype=self._dtype, device=dev)

                return {k: _to_t(v) for k, v in values.items()} if isinstance(values, Mapping) else _to_t(values)
            return values

        def wrap(value):
            trailing = value.shape[1:]
            if trailing == (1,) and self._prop is not None and isinstance(value, Buffer):
                from infernux._batch_properties import _property_trailing_shape

                prop_trailing = _property_trailing_shape(self._targets, self._prop)
                if not prop_trailing:
                    trailing = ()
            target_shape = (*self.leading_shape, *trailing) if (self.is_multi_world or not trailing) else value.shape
            if isinstance(value, Buffer):
                if value.shape != target_shape:
                    reshaped = value.view(shape=target_shape)
                    if allocated_gpu:
                        value._close(flush=False)
                    value = reshaped
            elif hasattr(value, "reshape") and value.shape != target_shape:
                value = value.reshape(target_shape)

            target_dev = "gpu" if allocated_gpu else "cpu"
            if as_tensor:
                res_t = to_tensor(value, dtype=self._dtype, device=target_dev)
                if allocated_gpu and isinstance(value, Buffer) and not value.closed:
                    value._close(flush=False)
                return res_t
            if allocated_gpu and self._dtype is not None:
                res_t = to_tensor(value, dtype=self._dtype, device="gpu")
                if isinstance(value, Buffer) and not value.closed:
                    value._close(flush=False)
                return res_t
            if self._dtype is not None:
                from infernux.nn._tensor import Tensor
                from infernux.nn.dtypes import resolve_dtype

                if isinstance(value, Tensor):
                    return value.to(dtype=self._dtype)
                cpu = value.numpy(copy=False) if isinstance(value, Buffer) else value
                return cpu.astype(resolve_dtype(self._dtype).numpy_dtype, copy=False)
            return value

        if isinstance(values, Mapping):
            out_dict = {}
            from infernux._batch_properties import _property_trailing_shape
            from infernux.nn._tensor import Tensor

            for name, val in values.items():
                prop_tr = _property_trailing_shape(self._targets, name)
                t_shape = (*self.leading_shape, *prop_tr) if (self.is_multi_world or not prop_tr) else val.shape
                if isinstance(val, Buffer) and val.shape != t_shape:
                    rv = val.view(shape=t_shape)
                    if allocated_gpu:
                        val._close(flush=False)
                    val = rv
                elif not isinstance(val, Buffer) and val.shape != t_shape:
                    val = val.reshape(t_shape)
                target_dev = "gpu" if allocated_gpu else "cpu"
                if as_tensor:
                    t_res = to_tensor(val, dtype=self._dtype, device=target_dev)
                    if allocated_gpu and isinstance(val, Buffer) and not val.closed:
                        val._close(flush=False)
                    out_dict[name] = t_res
                elif allocated_gpu and self._dtype is not None:
                    t_res = to_tensor(val, dtype=self._dtype, device="gpu")
                    if isinstance(val, Buffer) and not val.closed:
                        val._close(flush=False)
                    out_dict[name] = t_res
                elif self._dtype is not None:
                    from infernux.nn.dtypes import resolve_dtype

                    if isinstance(val, Tensor):
                        out_dict[name] = val.to(dtype=self._dtype)
                    else:
                        cpu = val.numpy(copy=False) if isinstance(val, Buffer) else val
                        out_dict[name] = cpu.astype(resolve_dtype(self._dtype).numpy_dtype, copy=False)
                else:
                    out_dict[name] = val
            return out_dict
        return wrap(values)

    def write(self, data, *, mask=None, indices=None, expected_stamp=None) -> None:
        """Apply a batch write from a CPU or GPU Tensor, Buffer, or NumPy array."""
        from infernux.batch import batch_write
        from infernux.compute import Buffer
        from infernux.nn import Tensor

        if mask is not None and indices is not None:
            raise ValueError("Specify at most one of `mask` or `indices`")

        def _flatten_multi_world(value):
            if value.shape[:2] != self.leading_shape:
                return value
            flat_shape = (len(self), *value.shape[2:])
            if isinstance(value, Buffer):
                return value.view(shape=flat_shape)
            if isinstance(value, Tensor):
                return value.reshape(flat_shape)
            return np.asarray(value).reshape(flat_shape)

        def _normalize_item(item):
            if isinstance(item, (Buffer, Tensor)):
                return item
            return np.asarray(item)

        payload = (
            {name: _normalize_item(val) for name, val in data.items()}
            if isinstance(data, Mapping)
            else _normalize_item(data)
        )
        if self.is_multi_world:
            payload = (
                {name: _flatten_multi_world(val) for name, val in payload.items()}
                if isinstance(payload, Mapping)
                else _flatten_multi_world(payload)
            )

        targets = self._targets
        from infernux import _batch_properties

        payload_items = tuple(payload.values()) if isinstance(payload, Mapping) else (payload,)
        if expected_stamp is None and all(_batch_properties._is_gpu_storage(v) for v in payload_items):
            from infernux.components.builtin import HingeJoint, Rigidbody

            if self.is_multi_world and mask is not None and hasattr(mask, "shape") and mask.shape[:2] == self.leading_shape:
                mask = _flatten_multi_world(mask)
            names = _batch_properties._names(self._prop, self._fields)
            resolved_targets, kind = _batch_properties._targets(targets)
            if kind == "component" and not isinstance(resolved_targets[0], (Rigidbody, HingeJoint)):
                layout = {}
                for name in names:
                    metadata = _batch_properties.batch._component_metadata(resolved_targets, name)
                    if metadata.readonly:
                        raise AttributeError(f"{name} is read-only")
                    layout[name] = _batch_properties._component_layout(metadata)
                if _batch_properties._try_gpu_cds_write_direct(
                    resolved_targets, payload, names, layout, mask=mask, indices=indices
                ):
                    return

        if mask is not None or indices is not None:
            if mask is not None:
                selection = np.asarray(_host_array(mask), dtype=bool).reshape(-1)
                if selection.size != len(self):
                    raise ValueError(f"Channel mask length {selection.size} != {len(self)}")
                selected = np.flatnonzero(selection)
            else:
                selected = np.asarray(_host_array(indices), dtype=np.intp).reshape(-1)
            if not selected.size:
                return
            targets = tuple(targets[int(index)] for index in selected)

            def _subset(value):
                if value.shape[0] != len(self):
                    return value
                if isinstance(value, Tensor):
                    idx_t = Tensor(selected.astype(np.int64), device=value.device)
                    return value[idx_t]
                if isinstance(value, Buffer):
                    if value.device == "gpu":
                        from infernux.nn._tensor import as_tensor

                        idx_t = Tensor(selected.astype(np.int64), device="gpu")
                        return as_tensor(value)[idx_t]
                    return value.numpy(copy=False)[selected]
                return value[selected]

            payload = (
                {name: _subset(val) for name, val in payload.items()}
                if isinstance(payload, Mapping)
                else _subset(payload)
            )

        batch_write(targets, payload, self._prop, fields=self._fields, expected_stamp=expected_stamp)


def _host_array(value: Any) -> np.ndarray:
    from infernux.compute import Buffer
    from infernux.nn import Tensor

    if isinstance(value, Buffer):
        if value.device == "gpu":
            snap = value.get_data()
            try:
                return snap.numpy(copy=True)
            finally:
                snap._close(flush=False)
        return value.numpy(copy=False)
    if isinstance(value, Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def load(
    source: Any,
    index_or_prop: Any = None,
    *,
    fields: Sequence[str] | None = None,
    out: Any = None,
    as_tensor: bool = False,
    device: str | None = None,
) -> Any:
    """Read one element by index from a Channel/sequence, or read a single target's property."""
    if (
        isinstance(index_or_prop, (int, np.integer))
        and not isinstance(index_or_prop, bool)
        and fields is None
        and out is None
        and not as_tensor
        and device is None
    ):
        index = int(index_or_prop)
        if isinstance(source, Channel):
            n = len(source)
            idx = index + n if index < 0 else index
            if idx < 0 or idx >= n:
                raise IndexError(f"Channel index {index} out of range for length {n}")
            from infernux.batch import batch_read

            single = batch_read((source._targets[idx],), source._prop, fields=source._fields)
            if isinstance(single, Mapping):
                return {k: v[0] for k, v in single.items()}
            return single[0]
        return source[index]

    ch = source if isinstance(source, Channel) else Channel((source,), index_or_prop, fields=fields, device=device)
    return ch.read(out=out, as_tensor=as_tensor, device=device)


def store(
    dest: Any,
    index_or_data: Any,
    value_or_prop: Any = None,
    *,
    fields: Sequence[str] | None = None,
) -> None:
    """Write one element by index to a Channel/sequence, or write a single target's property."""
    if (
        isinstance(index_or_data, (int, np.integer))
        and not isinstance(index_or_data, bool)
        and fields is None
        and (isinstance(dest, Channel) or hasattr(dest, "__setitem__"))
    ):
        index = int(index_or_data)
        if isinstance(dest, Channel):
            n = len(dest)
            idx = index + n if index < 0 else index
            if idx < 0 or idx >= n:
                raise IndexError(f"Channel index {index} out of range for length {n}")
            from infernux.batch import batch_write

            payload = (
                {k: np.asarray([v]) for k, v in value_or_prop.items()}
                if isinstance(value_or_prop, Mapping)
                else np.asarray([value_or_prop])
            )
            batch_write((dest._targets[idx],), payload, dest._prop, fields=dest._fields)
            return
        dest[index] = value_or_prop
        return

    ch = dest if isinstance(dest, Channel) else Channel((dest,), value_or_prop, fields=fields)
    ch.write(index_or_data)


__all__ = ["Channel", "load", "store"]
