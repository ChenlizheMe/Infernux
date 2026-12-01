"""Strided tensors backed by typed CPU or GPU buffers."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from infernux import compute
from infernux._compiler.kernel_contract import ARRAY_KINDS
from .dtypes import (
    ALL_DTYPES,
    CUSTOM_ENCODED_DTYPES,
    DType,
    QuantizationSpec,
    decode_bytes_to_host_array,
    dequantize_array,
    encode_host_array_to_bytes,
    float16 as _dt_f16,
    float32 as _dt_f32,
    float64 as _dt_f64,
    bfloat16 as _dt_bf16,
    int32 as _dt_i32,
    int64 as _dt_i64,
    quantize_array,
    resolve_dtype,
)


_SCALAR_NP_DTYPES = {
    "float64": np.dtype(np.float64),
    "float32": np.dtype(np.float32),
    "float16": np.dtype(np.float16),
    "int64": np.dtype(np.int64),
    "uint64": np.dtype(np.uint64),
    "int32": np.dtype(np.int32),
    "uint32": np.dtype(np.uint32),
    "int16": np.dtype(np.int16),
    "uint16": np.dtype(np.uint16),
    "int8": np.dtype(np.int8),
    "uint8": np.dtype(np.uint8),
    "bool": np.dtype(np.bool_),
    "complex64": np.dtype(np.complex64),
}


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    running = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = running
        running *= max(1, shape[i])
    return tuple(strides)


def _check_options(
    dtype,
    device,
    *,
    allow_automatic_recording=False,
    require_unrecorded=False,
) -> DType:
    dt = resolve_dtype(dtype)
    if device not in (None, "cpu", "gpu"):
        raise ValueError("infernux.nn device must be 'cpu' or 'gpu'")
    if device == "gpu":
        compute.assert_runtime_owner_thread()
        if require_unrecorded and (
            compute._explicit_recording_depth()
            or (not allow_automatic_recording and compute._recording_depth())
        ):
            raise RuntimeError("synchronous offline nn cannot run inside compute.recording")
    return dt


def _empty(shape, device, dtype=np.float32, *, managed=False):
    dt = resolve_dtype(dtype)
    count = max(1, math.prod(shape))
    if dt.name in ARRAY_KINDS:
        allocate = compute._managed_empty if managed else compute.Buffer._empty
        return allocate(shape=count, dtype=dt.carrier_np_dtype, device=device)
    total_bytes = max(4, ((dt.storage_bytes(math.prod(shape)) + 3) // 4) * 4)
    words = total_bytes // 4
    allocate = compute._managed_empty if managed else compute.Buffer._empty
    return allocate(shape=words, dtype=np.uint32, device=device)


def _check_float_options(dtype, device):
    dt = _check_options(dtype, device)
    if not dt.is_floating_point:
        raise TypeError("this operation requires a floating-point dtype")


def _check_storage(values):
    """Validate a logical execution domain before allocating or recording work."""
    first = values[0]
    for value in values:
        value._require_open()
        if value.device != first.device:
            raise ValueError("nn storage must use the same device")
        if first.device == "gpu" and int(value._host.identity) != int(first._host.identity):
            raise ValueError("nn GPU storage must belong to the same compute host")


def _allocate_packed_storage(raw_bytes: bytes, dt: DType, numel: int, device: str) -> compute.Buffer:
    """Allocate a buffer for the requested dtype, byte count, and device."""
    if dt.name in ARRAY_KINDS and numel > 0:
        arr = np.frombuffer(raw_bytes, dtype=dt.carrier_np_dtype).copy()
        return compute.Buffer(shape=numel, dtype=dt.carrier_np_dtype, device=device, data=arr)
    if dt.name in ARRAY_KINDS and numel == 0:
        return compute.Buffer._empty(shape=1, dtype=dt.carrier_np_dtype, device=device)
    # Store packed values in uint32 words on CPU, Vulkan, and WebGPU.
    padded_len = max(4, ((len(raw_bytes) + 3) // 4) * 4)
    padded = raw_bytes.ljust(padded_len, b"\x00")
    words = np.frombuffer(padded, dtype=np.uint32).copy()
    return compute.Buffer(shape=words.size, dtype=np.uint32, device=device, data=words)


def _read_raw_storage_bytes(buf: compute.Buffer, nbytes: int) -> bytes:
    if nbytes == 0:
        return b""
    if buf.device == "cpu":
        return buf.numpy(copy=False).view(np.uint8)[:nbytes].tobytes()
    cpu_copy = compute._copy_buffers((buf,), "cpu")[0]
    try:
        return cpu_copy.numpy(copy=False).view(np.uint8)[:nbytes].tobytes()
    finally:
        cpu_copy._close(flush=False)


def _copy_storage(source, device, dtype=None):
    """Host transfers and native device copies use the existing engine FIFO."""
    _check_options(None, device)
    _check_options(None, source.device)
    source._require_open()
    if dtype is not None:
        dt = resolve_dtype(dtype)
        if dt.name in ARRAY_KINDS and source.dtype in ARRAY_KINDS and dt.carrier_np_dtype != np.dtype(source.dtype):
            from . import _primitives as p

            moved = source if source.device == device else _copy_storage(source, device)
            result = _empty((source.element_count,), device, dt.carrier_np_dtype)
            try:
                program = p.prepare(p.copy_values, (moved, result))
                p.run(program, moved, result)
                return result
            except BaseException:
                p.retire((result,))
                raise
            finally:
                if moved is not source:
                    p.retire((moved,))
    return compute._copy_buffers((source,), device)[0]


def _copy_storage_batch(sources, device):
    sources = tuple(sources)
    _check_options(None, device)
    for source in sources:
        _check_options(None, source.device)
    return compute._copy_buffers(sources, device)


def _to_device_batch(values, device):
    """Move program operands together, preserving ordinary Tensor.to semantics."""
    values = tuple(values)
    _check_options(None, device)
    moving = []
    for index, value in enumerate(values):
        if value.device == device:
            continue
        if (value._run is not None or value._loss is not None) and value._dtype_desc.can_require_grad:
            raise RuntimeError("detach a computed Tensor before moving it between devices")
        moving.append(index)
    storage = _copy_storage_batch((values[index]._contiguous_for_op()._data for index in moving), device)
    results = list(values)
    try:
        for index, buffer in zip(moving, storage, strict=True):
            value = values[index]
            results[index] = Tensor._from_buffer(
                buffer,
                value.shape,
                requires_grad=value.requires_grad,
                dtype_desc=value._dtype_desc,
                quant_spec=value._quant_spec,
            )
        return tuple(results)
    except BaseException:
        for index in moving:
            if results[index] is not values[index]:
                results[index]._data._close(flush=False)
        results.clear()
        raise
    finally:
        for buffer in storage:
            buffer._close(flush=False)


class _DLPackCapsuleOwner:
    """Zero-copy CPU DLPack export/import shim via NumPy's native __dlpack__ protocol."""

    __slots__ = ("_array",)

    def __init__(self, array: np.ndarray) -> None:
        self._array = array

    def __dlpack__(self, *, stream=None):
        return self._array.__dlpack__(stream=stream)

    def __dlpack_device__(self):
        return self._array.__dlpack_device__()


class Tensor:
    def __init__(
        self,
        data,
        *,
        dtype=None,
        device=None,
        requires_grad: bool = False,
        quant_spec: QuantizationSpec | None = None,
    ):
        from infernux.compute_source import BufferSource
        from infernux.lib import _Infernux

        tb_cls = getattr(_Infernux, "_TensorBuffer", None)
        if isinstance(data, BufferSource):
            data = compute.Buffer._from_source(data)
            data._require_open()
        if isinstance(data, (Tensor, compute.Buffer)) and device is None:
            device = data.device
        elif tb_cls is not None and isinstance(data, tb_cls) and device is None:
            device = data.device
        device = "cpu" if device is None else device
        if dtype is None:
            if isinstance(data, Tensor):
                dt = data._dtype_desc
            elif isinstance(data, compute.Buffer):
                dt = resolve_dtype(data._dtype.scalar)
            elif tb_cls is not None and isinstance(data, tb_cls):
                dt = resolve_dtype(data.dtype)
            elif isinstance(data, np.ndarray) and data.dtype in (
                np.dtype(np.float16), np.dtype(np.float64), np.dtype(np.int8), np.dtype(np.uint8),
                np.dtype(np.int16), np.dtype(np.uint16), np.dtype(np.int32), np.dtype(np.uint32),
                np.dtype(np.int64), np.dtype(np.bool_), np.dtype(np.complex64),
            ):
                # Preserve supported ndarray dtypes except float64, which defaults to float32.
                if data.dtype == np.dtype(np.float64):
                    dt = _dt_f32
                else:
                    dt = resolve_dtype(data.dtype)
            else:
                dt = _dt_f32
        else:
            dt = resolve_dtype(dtype)

        _check_options(dt, device)
        if type(requires_grad) is not bool:
            raise TypeError("requires_grad must be bool")
        if requires_grad and not dt.can_require_grad:
            raise TypeError("integer and non-floating Tensors do not require gradients")

        if tb_cls is not None and isinstance(data, tb_cls):
            data = as_tensor(data)

        if isinstance(data, compute.Buffer):
            data._require_open()
            src_view = as_tensor(data)
            if dt != src_view._dtype_desc or device != src_view.device:
                moved_t = src_view.to(device=device, dtype=dt).contiguous()
                storage = moved_t._data.view(readonly=True)
                shape = moved_t.shape
            else:
                storage = _copy_storage(src_view._data, device, None)
                shape = src_view.shape
        elif isinstance(data, Tensor):
            shape = data.shape
            if quant_spec is None and dt == data._dtype_desc:
                quant_spec = data._quant_spec
            if data.is_contiguous() and data._storage_offset == 0 and dt == data._dtype_desc:
                storage = _copy_storage(data._data, device, None)
            elif data.device == "gpu" and device == "gpu":
                from ._gpu_tensor_kernels import gpu_cast_dtype, gpu_strided_contiguous

                if dt == data._dtype_desc:
                    storage = gpu_strided_contiguous(data)
                else:
                    storage = gpu_cast_dtype(data, dt)
            elif data.device == "gpu" and device == "cpu":
                gpu_tmp = data.detach().contiguous()
                if dt != gpu_tmp._dtype_desc:
                    gpu_tmp = gpu_tmp.to(dtype=dt)
                storage = _copy_storage(gpu_tmp._data, "cpu", None)
            elif data.device == "cpu" and device == "gpu":
                cpu_tmp = data.detach().contiguous()
                storage = _copy_storage(cpu_tmp._data, "gpu", None)
                if dt != cpu_tmp._dtype_desc:
                    from ._gpu_tensor_kernels import gpu_cast_dtype

                    gpu_src = Tensor._from_buffer(storage, shape, dtype_desc=cpu_tmp._dtype_desc)
                    storage.close()
                    storage = gpu_cast_dtype(gpu_src, dt)
            else:
                host_arr = data.detach().cpu().numpy()
                raw_bytes, shape = encode_host_array_to_bytes(host_arr, dt, shape)
                storage = _allocate_packed_storage(raw_bytes, dt, math.prod(shape), device)
        else:
            raw_bytes, shape = encode_host_array_to_bytes(data, dt, ())
            storage = _allocate_packed_storage(raw_bytes, dt, math.prod(shape), device)

        self._shape = tuple(shape)
        self._strides = _contiguous_strides(self._shape)
        self._storage_offset = 0
        self._dtype_desc = dt
        self._quant_spec = quant_spec
        self._values = storage.view(readonly=True)
        storage.close()
        self.requires_grad = requires_grad
        self._grad = self._run = self._loss = None
        self._grad_fn = None
        self._value_plan = None
        self._value_index = None
        self._shared_input = False
        self._native_tensor_buffer = None

    @classmethod
    def _from_buffer(
        cls,
        values,
        shape,
        *,
        requires_grad=False,
        run=None,
        loss=None,
        value_plan=None,
        value_index=None,
        shared_input=False,
        _adopt_readonly=False,
        dtype_desc: DType | None = None,
        strides: tuple[int, ...] | None = None,
        storage_offset: int = 0,
        quant_spec: QuantizationSpec | None = None,
        native_tensor_buffer=None,
    ):
        result = object.__new__(cls)
        if values._deferred_source is not None:
            result._values = compute.Buffer._from_source(values._deferred_source)
        else:
            result._values = values if _adopt_readonly else values.view(readonly=True)
        result._shape = tuple(shape)
        result._strides = _contiguous_strides(result._shape) if strides is None else tuple(strides)
        result._storage_offset = int(storage_offset)
        result._dtype_desc = resolve_dtype(values.dtype) if dtype_desc is None else dtype_desc
        result._quant_spec = quant_spec
        result._grad = None
        result._grad_fn = None
        result._run, result._loss = run, loss
        result._value_plan = value_plan
        result._value_index = value_index
        result._shared_input = shared_input
        result._native_tensor_buffer = native_tensor_buffer
        result.requires_grad = requires_grad
        return result

    @classmethod
    def empty(cls, *shape, dtype=None, device="cpu", requires_grad: bool = False) -> "Tensor":
        shp = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        shp = tuple(int(d) for d in shp)
        if any(d < 0 for d in shp):
            raise ValueError("Tensor dimensions must be non-negative")
        dt = _check_options(dtype, device)
        if requires_grad and not dt.can_require_grad:
            raise TypeError("integer and non-floating Tensors do not require gradients")
        storage = _empty(shp, device, dt)
        try:
            return cls._from_buffer(storage, shp, requires_grad=requires_grad, dtype_desc=dt)
        finally:
            storage.close()

    @classmethod
    def zeros(cls, *shape, dtype=None, device="cpu", requires_grad: bool = False) -> "Tensor":
        shp = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        shp = tuple(int(d) for d in shp)
        dt = _check_options(dtype, device)
        if requires_grad and not dt.can_require_grad:
            raise TypeError("integer and non-floating Tensors do not require gradients")
        if device == "gpu" and dt.name not in {"int4", "uint4", "nf4"}:
            storage = _empty(shp, "gpu", dt)
            try:
                storage.zero()
                return cls._from_buffer(storage, shp, requires_grad=requires_grad, dtype_desc=dt)
            finally:
                storage.close()
        out = cls(np.zeros(shp, dtype=np.float32 if dt.name in CUSTOM_ENCODED_DTYPES else dt.carrier_np_dtype),
                  dtype=dt, device=device, requires_grad=requires_grad)
        if shp == ():
            out._shape = ()
            out._strides = ()
        return out

    @classmethod
    def ones(cls, *shape, dtype=None, device="cpu", requires_grad: bool = False) -> "Tensor":
        shp = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        shp = tuple(int(d) for d in shp)
        dt = _check_options(dtype, device)
        if requires_grad and not dt.can_require_grad:
            raise TypeError("integer and non-floating Tensors do not require gradients")
        if device == "gpu" and math.prod(shp) > 0:
            if dt.name in {"float32", "int32", "uint32", "int64"}:
                storage = _empty(shp, "gpu", dt)
                try:
                    storage.fill(1.0 if dt.name == "float32" else 1)
                    return cls._from_buffer(storage, shp, requires_grad=requires_grad, dtype_desc=dt)
                finally:
                    storage.close()
            if dt.name in {"float16", "bfloat16"}:
                f32_ones = cls.ones(shp, dtype=_dt_f32, device="gpu", requires_grad=False)
                out = f32_ones.to(dtype=dt)
                out.requires_grad = requires_grad
                return out
        out = cls(np.ones(shp, dtype=np.float32 if dt.name in CUSTOM_ENCODED_DTYPES else dt.carrier_np_dtype),
                  dtype=dt, device=device, requires_grad=requires_grad)
        if shp == ():
            out._shape = ()
            out._strides = ()
        return out

    def clone(self) -> "Tensor":
        contig = self._contiguous_for_op()
        storage = _copy_storage(contig._data, self.device, None)
        try:
            out = Tensor._from_buffer(
                storage,
                self._shape,
                requires_grad=self.requires_grad,
                dtype_desc=self._dtype_desc,
                quant_spec=self._quant_spec,
            )
        finally:
            storage.close()
        if self.requires_grad and self._dtype_desc.can_require_grad:
            from ._autograd_tape import attach_grad_fn

            return attach_grad_fn(out, (self,), lambda g: (g,), name="clone")
        return out

    def copy_(self, src: "Tensor") -> "Tensor":
        if not isinstance(src, Tensor):
            src = Tensor(src, dtype=self._dtype_desc, device=self.device)
        if src.shape != self.shape:
            raise ValueError(f"copy_ shape mismatch: dst {self.shape} vs src {src.shape}")
        moved = src.detach()
        if moved.device != self.device or moved._dtype_desc != self._dtype_desc:
            moved = moved.to(device=self.device, dtype=self._dtype_desc)
        moved = moved._contiguous_for_op()
        if self.device == "cpu" and self._dtype_desc.name not in CUSTOM_ENCODED_DTYPES and getattr(self, "_owner", None) is None:
            self._writable_cpu_numpy()[...] = moved.numpy()
            return self
        storage = _copy_storage(moved._data, self.device, None)
        try:
            ro_view = storage.view(readonly=True)
        finally:
            storage.close()
        owner = getattr(self, "_owner", None)
        slot = getattr(self, "_slot", None)
        if owner is not None and slot is not None:
            with owner._lock:
                cur_state = list(owner._state)
                cur_state[slot] = ro_view
                object.__setattr__(owner, "_state", tuple(cur_state))
                object.__setattr__(owner, "_parameter_version", owner._parameter_version + 1)
        else:
            self._values = ro_view
            self._strides = _contiguous_strides(self._shape)
            self._storage_offset = 0
        self._native_tensor_buffer = None
        return self

    @property
    def _data(self):
        return self._values

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def strides(self) -> tuple[int, ...]:
        return self._strides

    def stride(self, dim: int | None = None) -> tuple[int, ...] | int:
        if dim is None:
            return self._strides
        return self._strides[dim]

    @property
    def storage_offset(self) -> int:
        return self._storage_offset

    @property
    def dtype_info(self) -> DType:
        return self._dtype_desc

    @property
    def quant_spec(self) -> QuantizationSpec | None:
        return self._quant_spec

    @property
    def dtype(self):
        if self._dtype_desc.name in CUSTOM_ENCODED_DTYPES:
            return self._dtype_desc
        return _SCALAR_NP_DTYPES.get(self._dtype_desc.name) or self._dtype_desc.carrier_np_dtype

    @property
    def device(self):
        return self._data.device

    @property
    def nbytes(self) -> int:
        return self._dtype_desc.storage_bytes(self.numel())

    @property
    def ready(self):
        return self._data.ready

    @property
    def done(self):
        return self._data.done

    @property
    def error(self):
        return self._data.error

    @property
    def deferred(self):
        return self._data.deferred

    @property
    def stamp(self):
        return self._data.stamp

    def is_contiguous(self) -> bool:
        if self.numel() <= 1:
            return True
        expected = 1
        for sz, st in zip(reversed(self._shape), reversed(self._strides)):
            if sz == 1:
                continue
            if st != expected:
                return False
            expected *= sz
        return True

    def _is_traced_or_computed(self) -> bool:
        return self._run is not None or self._loss is not None or self._value_plan is not None

    def _make_strided_view(self, new_shape: tuple[int, ...], new_strides: tuple[int, ...], new_offset: int) -> "Tensor":
        if self._dtype_desc.is_subbyte and (new_offset != 0 or new_strides != _contiguous_strides(new_shape)):
            raise ValueError("sub-byte 4-bit quantized Tensors require contiguous storage before non-contiguous view")
        adopt_ro = self._data._deferred_source is None and bool(getattr(self._data, "_readonly", False))
        return Tensor._from_buffer(
            self._data,
            new_shape,
            requires_grad=self.requires_grad,
            dtype_desc=self._dtype_desc,
            strides=new_strides,
            storage_offset=new_offset,
            quant_spec=self._quant_spec,
            shared_input=self._shared_input,
            _adopt_readonly=adopt_ro,
        )

    @property
    def tensor_buffer(self):
        """Return or construct the C++ ``_TensorBuffer`` descriptor backing this Tensor."""
        from infernux.lib import _Infernux

        native_cls = getattr(_Infernux, "_TensorBuffer", None)
        if native_cls is None:
            return None
        raw_buf = self._data
        if raw_buf._deferred_source is not None:
            if not raw_buf.ready:
                return None
            raw_buf._require_open()
        cache_sig = (
            id(raw_buf),
            getattr(raw_buf, "_generation", None),
            self._shape,
            self._strides,
            int(self._storage_offset),
            self._dtype_desc.name,
        )
        cached = getattr(self, "_native_tensor_buffer", None)
        if cached is not None and getattr(self, "_native_tensor_buffer_sig", None) == cache_sig:
            return cached
        is_ro = bool(self._shared_input and getattr(raw_buf, "_readonly", False))
        if self.device == "gpu":
            if raw_buf._native is None:
                return None
            tb = native_cls.from_compute_buffer(
                raw_buf._native,
                list(self._shape),
                list(self._strides),
                int(self._storage_offset),
                int(raw_buf._byte_offset),
                self._dtype_desc.name,
                is_ro,
            )
        else:
            raw_arr = raw_buf._array
            if raw_arr is None:
                return None
            arr_for_borrow = raw_arr
            if not is_ro and not raw_arr.flags.writeable:
                owner = raw_arr
                while isinstance(owner.base, np.ndarray):
                    owner = owner.base
                if owner.flags.writeable:
                    byte_delta = int(raw_arr.ctypes.data) - int(owner.ctypes.data)
                    arr_for_borrow = owner.reshape(-1).view(np.uint8)[byte_delta : byte_delta + raw_arr.nbytes]
                else:
                    is_ro = True
            tb = native_cls.borrow_cpu(
                arr_for_borrow,
                list(self._shape),
                list(self._strides),
                int(self._storage_offset),
                self._dtype_desc.name,
                is_ro,
            )
        self._native_tensor_buffer = tb
        self._native_tensor_buffer_sig = cache_sig
        return tb

    def _ensure_native_tensor_buffer(self):
        tb = self.tensor_buffer
        if tb is None:
            raise RuntimeError("Tensor has no materialized native _TensorBuffer")
        return tb

    def contiguous(self) -> "Tensor":
        if self.is_contiguous() and self._storage_offset == 0:
            return self
        if self.device == "cpu":
            arr = np.ascontiguousarray(self.numpy())
            out = Tensor(arr, dtype=self._dtype_desc, device="cpu", requires_grad=self.requires_grad,
                         quant_spec=self._quant_spec)
            if self.requires_grad and self._dtype_desc.can_require_grad:
                from ._autograd_tape import attach_grad_fn

                return attach_grad_fn(out, (self,), lambda g: (g,), name="contiguous")
            return out
        from ._gpu_tensor_kernels import gpu_strided_contiguous

        storage = gpu_strided_contiguous(self)
        try:
            out = Tensor._from_buffer(
                storage,
                self._shape,
                requires_grad=self.requires_grad,
                dtype_desc=self._dtype_desc,
                quant_spec=self._quant_spec,
            )
        finally:
            storage.close()
        if self.requires_grad and self._dtype_desc.can_require_grad:
            from ._autograd_tape import attach_grad_fn

            return attach_grad_fn(out, (self,), lambda g: (g,), name="contiguous")
        return out

    def _contiguous_for_op(self) -> "Tensor":
        return self if (self.is_contiguous() and self._storage_offset == 0) else self.contiguous()

    @property
    def requires_grad(self):
        return self._requires_grad

    @requires_grad.setter
    def requires_grad(self, value):
        if type(value) is not bool:
            raise TypeError("requires_grad must be bool")
        dt = getattr(self, "_dtype_desc", None)
        if value and dt is not None and not dt.can_require_grad:
            raise TypeError("integer Tensors do not require gradients")
        owner = getattr(self, "_owner", None)
        if owner is not None and owner._plans and value != getattr(self, "_requires_grad", False):
            owner._dirty = True
        self._requires_grad = value

    def requires_grad_(self, mode: bool = True) -> "Tensor":
        """In-place toggle of ``requires_grad``."""
        self.requires_grad = bool(mode)
        return self

    @classmethod
    def from_float_quantized(
        cls,
        data,
        *,
        dtype: DType | str,
        scheme: str | None = None,
        axis: int = 0,
        group_size: int = 32,
        device: str = "cpu",
    ) -> "Tensor":
        """Construct a quantized Tensor from floating-point data."""
        dt = resolve_dtype(dtype)
        if isinstance(data, Tensor) and (data.device == "gpu" or device == "gpu"):
            gpu_in = data if data.device == "gpu" else data.to("gpu")
            resolved_scheme = scheme
            if resolved_scheme is None:
                numel = gpu_in.numel()
                resolved_scheme = "block" if (dt.is_subbyte and numel >= group_size and numel % group_size == 0) else "per_tensor"
            elif resolved_scheme == "groupwise":
                resolved_scheme = "block"
            q_gpu = gpu_in.quantize(dt, scheme=resolved_scheme, axis=axis, group_size=group_size)
            return q_gpu if device == "gpu" else q_gpu.to("cpu")

        arr = data.numpy().astype(np.float32) if isinstance(data, Tensor) else np.asarray(data, dtype=np.float32)
        resolved_scheme = scheme
        if resolved_scheme is None:
            resolved_scheme = "block" if (dt.is_subbyte and arr.size >= group_size and arr.size % group_size == 0) else "per_tensor"
        elif resolved_scheme == "groupwise":
            resolved_scheme = "block"
        raw_bytes, shp, spec = quantize_array(arr, dt, scheme=resolved_scheme, axis=axis, group_size=group_size)  # type: ignore[arg-type]
        storage = _allocate_packed_storage(raw_bytes, dt, math.prod(shp), device)
        try:
            return cls._from_buffer(storage, shp, dtype_desc=dt, quant_spec=spec)
        finally:
            storage.close()

    @property
    def grad(self):
        return self._grad

    @grad.setter
    def grad(self, value):
        if value is not None and (
            not self._dtype_desc.can_require_grad
            or not isinstance(value, Tensor)
            or value._dtype_desc != self._dtype_desc
            or value.shape != self.shape
            or value.device != self.device
        ):
            raise ValueError("gradient must be None or a Tensor with the same shape, dtype, and device")
        self._grad = value

    def numel(self) -> int:
        return math.prod(self.shape)

    def view(self, *shape) -> "Tensor":
        """Return a reshape view of a compatible contiguous tensor."""
        target = tuple(shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape)
        inferred = list(target)
        neg_idx = -1
        known = 1
        for i, d in enumerate(inferred):
            d = int(d)
            inferred[i] = d
            if d == -1:
                if neg_idx != -1:
                    raise ValueError("only one dimension can be inferred (-1)")
                neg_idx = i
            elif d < 0:
                raise ValueError(f"invalid view dimension {d}")
            else:
                known *= d
        total = self.numel()
        if neg_idx != -1:
            if known == 0 or total % known != 0:
                raise ValueError(f"cannot infer dimension for shape {target} from numel {total}")
            inferred[neg_idx] = total // known
        final_shape = tuple(inferred)
        if math.prod(final_shape) != total:
            raise ValueError(f"shape {final_shape} is invalid for input of size {total}")
        if not self.is_contiguous():
            raise RuntimeError("view size is not compatible with input tensor's size and stride; use .reshape() instead")
        out = self._make_strided_view(final_shape, _contiguous_strides(final_shape), self._storage_offset)
        if self.requires_grad and self._dtype_desc.can_require_grad:
            from ._autograd_tape import attach_grad_fn
            from .functional import reshape

            return attach_grad_fn(out, (self,), lambda g: (reshape(g, self.shape),), name="view")
        return out

    def reshape(self, *shape):
        target = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        if not self._is_traced_or_computed() and not self.requires_grad:
            if self.is_contiguous():
                return self.view(*target)
            return self.contiguous().view(*target)
        from .functional import reshape
        return reshape(self._contiguous_for_op(), target)

    def __getitem__(self, key):
        if self._run is not None or self._loss is not None:
            from .modules import _TensorOperation
            return _TensorOperation("__getitem__", key)(self._contiguous_for_op())
        if not self._dtype_desc.is_subbyte:
            if not self.requires_grad and getattr(self, "_grad_fn", None) is None:
                viewed = self._try_strided_getitem(key)
                if viewed is not None:
                    return viewed
            else:
                base = self._contiguous_for_op()
                viewed = base._try_strided_getitem(key)
                if viewed is not None:
                    out = viewed.detach()
                    if base.requires_grad and base._dtype_desc.can_require_grad:
                        from ._autograd_tape import attach_grad_fn

                        in_shape = base.shape
                        in_dt = base._dtype_desc
                        v_shape = out.shape
                        v_strides = out.strides
                        v_offset = out.storage_offset

                        def _strided_slice_bwd(grad_out: "Tensor") -> tuple["Tensor | None"]:
                            if grad_out.device == "gpu":
                                from ._gpu_ops import gpu_strided_scatter_add

                                return (
                                    gpu_strided_scatter_add(
                                        in_shape, v_shape, v_strides, v_offset, grad_out._contiguous_for_op(), in_dt
                                    ),
                                )
                            g_np = grad_out.detach().numpy()
                            dx = np.zeros(in_shape, dtype=g_np.dtype)
                            np.add.at(dx, key, g_np)
                            return (Tensor(dx, dtype=in_dt, device=base.device),)

                        return attach_grad_fn(out, (base,), _strided_slice_bwd, name="getitem_slice")
                    return out

        if self.device == "gpu":
            gpu_indexed = self._try_gpu_index_select(key)
            if gpu_indexed is not None:
                return gpu_indexed
            raise NotImplementedError("GPU Tensor indexing supports strided slices and one one-dimensional integer index")

        # CPU indexing supports boolean masks and multi-axis indexing.
        arr = self.detach().numpy()
        np_key = (
            tuple(k.detach().numpy() if isinstance(k, Tensor) else k for k in key)
            if isinstance(key, tuple)
            else (key.detach().numpy() if isinstance(key, Tensor) else key)
        )
        sliced = np.array(arr[np_key], copy=True)
        out = Tensor(sliced, dtype=self._dtype_desc, device=self.device)
        if self.requires_grad and self._dtype_desc.can_require_grad:
            from ._autograd_tape import attach_grad_fn
            in_shape = self.shape

            def _slice_bwd(grad_out: "Tensor") -> tuple["Tensor | None"]:
                g_np = grad_out.detach().numpy()
                dx = np.zeros(in_shape, dtype=g_np.dtype)
                np.add.at(dx, np_key, g_np)
                return (Tensor(dx, dtype=self._dtype_desc, device=self.device),)

            return attach_grad_fn(out, (self,), _slice_bwd, name="getitem")
        return out

    def _try_gpu_index_select(self, key) -> "Tensor | None":
        keys = key if isinstance(key, tuple) else (key,)
        if any(k is Ellipsis or k is None for k in keys):
            return None
        seq_positions = []
        for pos, item in enumerate(keys):
            if isinstance(item, Tensor):
                if item._dtype_desc.name == "bool":
                    return None
                seq_positions.append(pos)
            elif isinstance(item, (list, np.ndarray)):
                arr_chk = np.asarray(item)
                if arr_chk.dtype == np.bool_:
                    return None
                seq_positions.append(pos)
            elif not (isinstance(item, slice) or (isinstance(item, int) and not isinstance(item, bool))):
                return None
        if len(seq_positions) != 1:
            return None

        seq_pos = seq_positions[0]
        pre_keys = []
        ax_in_cur = 0
        for pos, item in enumerate(keys):
            if pos == seq_pos:
                pre_keys.append(slice(None))
            else:
                pre_keys.append(item)
                if pos < seq_pos and not (isinstance(item, int) and not isinstance(item, bool)):
                    ax_in_cur += 1
        cur = self[tuple(pre_keys)] if any(k != slice(None) for k in pre_keys) else self
        if cur.ndim == 0 or ax_in_cur >= cur.ndim:
            return None

        raw_idx = keys[seq_pos]
        if isinstance(raw_idx, Tensor):
            idx_t = raw_idx.to(device="gpu", dtype=_dt_i32)
        else:
            idx_np = np.asarray(raw_idx, dtype=np.int64)
            dim_sz = cur.shape[ax_in_cur]
            idx_np = np.where(idx_np < 0, idx_np + dim_sz, idx_np).astype(np.int32)
            idx_t = Tensor(idx_np, dtype=_dt_i32, device="gpu")

        perm_to_front = (ax_in_cur, *[i for i in range(cur.ndim) if i != ax_in_cur])
        cur_front = cur.permute(*perm_to_front)._contiguous_for_op() if ax_in_cur != 0 else cur._contiguous_for_op()
        vocab = cur_front.shape[0]
        trailing = cur_front.shape[1:]
        feat = max(1, math.prod(trailing))
        cur_2d = cur_front.reshape(vocab, feat) if trailing else cur_front.reshape(vocab, 1)

        from .functional import embedding

        selected_2d = embedding(idx_t.reshape(-1), cur_2d)
        front_shaped = selected_2d.reshape(*idx_t.shape, *trailing)
        if ax_in_cur == 0 or idx_t.ndim == 0:
            if idx_t.ndim == 0 and front_shaped.ndim > len(trailing):
                return front_shaped.squeeze(0)
            return front_shaped
        k_ndim = idx_t.ndim
        inv_perm = (
            *range(k_ndim, k_ndim + ax_in_cur),
            *range(0, k_ndim),
            *range(k_ndim + ax_in_cur, front_shaped.ndim),
        )
        return front_shaped.permute(*inv_perm)

    def _try_strided_getitem(self, key) -> "Tensor | None":
        keys = key if isinstance(key, tuple) else (key,)
        if any(isinstance(k, (list, np.ndarray, Tensor)) for k in keys):
            return None
        if any(k is Ellipsis for k in keys):
            if sum(1 for k in keys if k is Ellipsis) > 1:
                return None
            non_none = sum(1 for k in keys if k is not None and k is not Ellipsis)
            missing = max(0, self.ndim - non_none)
            expanded = []
            for k in keys:
                if k is Ellipsis:
                    expanded.extend([slice(None)] * missing)
                else:
                    expanded.append(k)
            keys = tuple(expanded)
        new_shape: list[int] = []
        new_strides: list[int] = []
        offset = self._storage_offset
        dim = 0
        for item in keys:
            if item is None:
                new_shape.append(1)
                new_strides.append(0)
                continue
            if dim >= self.ndim:
                raise IndexError("too many indices for tensor")
            size = self._shape[dim]
            st = self._strides[dim]
            if isinstance(item, int) and not isinstance(item, bool):
                idx = item + size if item < 0 else item
                if idx < 0 or idx >= size:
                    raise IndexError(f"index {item} is out of bounds for dimension {dim} with size {size}")
                offset += idx * st
                dim += 1
            elif isinstance(item, slice):
                start, stop, step = item.indices(size)
                if step <= 0:
                    return None
                length = max(0, (stop - start + step - 1) // step)
                offset += start * st
                new_shape.append(length)
                new_strides.append(st * step)
                dim += 1
            else:
                return None
        while dim < self.ndim:
            new_shape.append(self._shape[dim])
            new_strides.append(self._strides[dim])
            dim += 1
        return self._make_strided_view(tuple(new_shape), tuple(new_strides), offset)

    def squeeze(self, dim=None):
        if not self._is_traced_or_computed() and not self.requires_grad:
            if dim is None:
                pairs = [(s, st) for s, st in zip(self._shape, self._strides) if s != 1]
            else:
                d = dim + self.ndim if dim < 0 else dim
                if d < 0 or d >= self.ndim:
                    raise IndexError("dimension out of range")
                pairs = [(s, st) for i, (s, st) in enumerate(zip(self._shape, self._strides)) if not (i == d and s == 1)]
            ns = tuple(p[0] for p in pairs)
            nst = tuple(p[1] for p in pairs)
            return self._make_strided_view(ns, nst, self._storage_offset)
        from .functional import squeeze
        return squeeze(self, dim)

    def unsqueeze(self, dim: int):
        if not self._is_traced_or_computed() and not self.requires_grad:
            out_ndim = self.ndim + 1
            d = dim + out_ndim if dim < 0 else dim
            if d < 0 or d >= out_ndim:
                raise IndexError("dimension out of range")
            ns = list(self._shape)
            nst = list(self._strides)
            stride_val = nst[d] * ns[d] if d < self.ndim else 1
            ns.insert(d, 1)
            nst.insert(d, stride_val)
            return self._make_strided_view(tuple(ns), tuple(nst), self._storage_offset)
        from .functional import unsqueeze
        return unsqueeze(self, dim)

    def transpose(self, dim0: int, dim1: int):
        if not self._is_traced_or_computed() and not self.requires_grad:
            d0 = dim0 + self.ndim if dim0 < 0 else dim0
            d1 = dim1 + self.ndim if dim1 < 0 else dim1
            if d0 < 0 or d0 >= self.ndim or d1 < 0 or d1 >= self.ndim:
                raise IndexError("transpose dimension out of range")
            ns = list(self._shape)
            nst = list(self._strides)
            ns[d0], ns[d1] = ns[d1], ns[d0]
            nst[d0], nst[d1] = nst[d1], nst[d0]
            return self._make_strided_view(tuple(ns), tuple(nst), self._storage_offset)
        from .functional import transpose
        return transpose(self, dim0, dim1)

    @property
    def T(self) -> "Tensor":
        if self.ndim < 2:
            return self
        return self.permute(*reversed(range(self.ndim)))

    @property
    def mT(self) -> "Tensor":
        if self.ndim < 2:
            raise RuntimeError("tensor.mT is only supported on matrices or batches of matrices (ndim >= 2)")
        return self.transpose(-2, -1)

    def permute(self, *dims):
        order = tuple(dims[0] if len(dims) == 1 and isinstance(dims[0], (tuple, list)) else dims)
        if not self._is_traced_or_computed() and not self.requires_grad:
            norm = tuple(d + self.ndim if d < 0 else d for d in order)
            if len(norm) != self.ndim or set(norm) != set(range(self.ndim)):
                raise ValueError(f"invalid permutation {order} for ndim {self.ndim}")
            return self._make_strided_view(
                tuple(self._shape[d] for d in norm),
                tuple(self._strides[d] for d in norm),
                self._storage_offset,
            )
        from .functional import permute
        return permute(self, order)

    def expand(self, *sizes) -> "Tensor":
        """Return a broadcast view with zero strides on expanded singleton axes."""
        target = tuple(sizes[0] if len(sizes) == 1 and isinstance(sizes[0], (tuple, list)) else sizes)
        if len(target) < self.ndim:
            raise ValueError(f"expand shape {target} has fewer dimensions than tensor shape {self.shape}")
        pad = len(target) - self.ndim
        padded_shape = (1,) * pad + self._shape
        padded_strides = (0,) * pad + self._strides
        out_shape: list[int] = []
        out_strides: list[int] = []
        for idx, (cur_s, cur_st, req_s) in enumerate(zip(padded_shape, padded_strides, target)):
            req = cur_s if req_s == -1 else int(req_s)
            if req < 0:
                raise ValueError(f"invalid expand size {req_s} at dim {idx}")
            if cur_s == req:
                out_shape.append(req)
                out_strides.append(cur_st)
            elif cur_s == 1:
                out_shape.append(req)
                out_strides.append(0)
            else:
                raise ValueError(f"expanded size ({req}) must match existing size ({cur_s}) at non-singleton dim {idx}")
        out = self._make_strided_view(tuple(out_shape), tuple(out_strides), self._storage_offset)
        if self.requires_grad and self._dtype_desc.can_require_grad:
            from ._autograd_tape import _unbroadcast, attach_grad_fn

            return attach_grad_fn(
                out, (self,), lambda g: (_unbroadcast(g, self.shape, create_graph=g.requires_grad),), name="expand"
            )
        return out

    # Precision & Quantization conversions

    def float(self):
        return self.to(dtype=_dt_f32)

    def double(self):
        return self.to(dtype=_dt_f64)

    def half(self):
        return self.to(dtype=_dt_f16)

    def bfloat16(self):
        return self.to(dtype=_dt_bf16)

    def int(self):
        return self.to(dtype=_dt_i32)

    def long(self):
        return self.to(dtype=_dt_i64)

    def quantize(
        self,
        target_dtype: DType | str,
        *,
        scheme: str = "per_tensor",
        axis: int = 0,
        group_size: int = 32,
    ) -> "Tensor":
        """Quantize tensor into FP8 / INT8 / UINT8 / INT4 / UINT4 / NF4 with attached QuantizationSpec."""
        dt = resolve_dtype(target_dtype)
        if self.device == "gpu":
            from ._gpu_tensor_kernels import gpu_quantize

            storage, shp, spec = gpu_quantize(self, dt, scheme=scheme, axis=axis, group_size=group_size)
            try:
                return Tensor._from_buffer(storage, shp, dtype_desc=dt, quant_spec=spec)
            finally:
                storage.close()
        f32_arr = self.numpy().astype(np.float32)
        raw_bytes, shp, spec = quantize_array(f32_arr, dt, scheme=scheme, axis=axis, group_size=group_size)  # type: ignore[arg-type]
        storage = _allocate_packed_storage(raw_bytes, dt, math.prod(shp), self.device)
        try:
            return Tensor._from_buffer(storage, shp, dtype_desc=dt, quant_spec=spec)
        finally:
            storage.close()

    def dequantize(self, *, dtype=np.float32) -> "Tensor":
        """Dequantize back to floating-point Tensor using attached QuantizationSpec."""
        out_dt = resolve_dtype(dtype)
        from ._plan import _capture

        cap = _capture.get()
        if cap is not None and id(self) in cap.buffer_slots:
            return cap.dequantize_buffer(self, out_dt)
        if self.device == "gpu":
            from ._gpu_tensor_kernels import gpu_dequantize

            return gpu_dequantize(self, out_dt)
        raw = _read_raw_storage_bytes(self._contiguous_for_op()._data, self.nbytes)
        f32_arr = dequantize_array(raw, self._dtype_desc, self.shape, self._quant_spec)
        return Tensor(f32_arr, dtype=out_dt, device=self.device)

    # Arithmetic, Matrix, Reductions & Indexing Operators

    def __add__(self, other):
        from .functional import add
        return add(self, other)

    def __radd__(self, other):
        from .functional import add
        return add(other, self)

    def __sub__(self, other):
        from .functional import sub
        return sub(self, other)

    def __rsub__(self, other):
        from .functional import sub
        return sub(other, self)

    def __mul__(self, other):
        from .functional import mul
        return mul(self, other)

    def __rmul__(self, other):
        from .functional import mul
        return mul(other, self)

    def __truediv__(self, other):
        from .functional import div
        return div(self, other)

    def __rtruediv__(self, other):
        from .functional import div
        return div(other, self)

    def __neg__(self):
        from .functional import neg
        return neg(self)

    def __pow__(self, exponent):
        from .functional import pow as tensor_pow
        return tensor_pow(self, exponent)

    def __matmul__(self, other):
        from .linalg import matmul
        return matmul(self, other)

    def __rmatmul__(self, other):
        from .linalg import matmul
        return matmul(other, self)

    def matmul(self, other):
        from .linalg import matmul
        return matmul(self, other)

    def bmm(self, other):
        from .linalg import bmm
        return bmm(self, other)

    def abs(self):
        from .functional import abs as tensor_abs
        return tensor_abs(self)

    __abs__ = abs

    def conj(self) -> "Tensor":
        if not self._dtype_desc.is_complex:
            return self
        if self.device == "gpu":
            from ._gpu_tensor_kernels import gpu_complex_conj

            contig = self._contiguous_for_op()
            storage = gpu_complex_conj(contig._data, contig.numel())
            try:
                out = Tensor._from_buffer(storage, self.shape, dtype_desc=self._dtype_desc)
            finally:
                storage.close()
        else:
            arr = np.conj(self.numpy())
            out = Tensor(arr, dtype=self._dtype_desc, device="cpu")
        from ._autograd_tape import attach_grad_fn
        return attach_grad_fn(out, (self,), lambda g: (g.conj(),), name="conj")

    @property
    def real(self) -> "Tensor":
        if not self._dtype_desc.is_complex:
            return self
        if self.device == "gpu":
            from ._gpu_tensor_kernels import gpu_complex_extract, gpu_complex_from_real_or_imag

            contig = self._contiguous_for_op()
            storage = gpu_complex_extract(contig._data, contig.numel(), imag=False)
            try:
                out = Tensor._from_buffer(storage, self.shape, dtype_desc=_dt_f32)
            finally:
                storage.close()

            def _real_bwd_gpu(g: "Tensor"):
                gc = g._contiguous_for_op()
                sb = gpu_complex_from_real_or_imag(gc._data, gc.numel(), imag=False)
                try:
                    return (Tensor._from_buffer(sb, self.shape, dtype_desc=self._dtype_desc),)
                finally:
                    sb.close()

            from ._autograd_tape import attach_grad_fn
            return attach_grad_fn(out, (self,), _real_bwd_gpu, name="real")

        arr = np.real(self.numpy()).astype(np.float32)
        out = Tensor(arr, dtype=_dt_f32, device="cpu")
        from ._autograd_tape import attach_grad_fn
        return attach_grad_fn(
            out,
            (self,),
            lambda g: (Tensor(g.numpy().astype(np.complex64), dtype=self._dtype_desc, device="cpu"),),
            name="real",
        )

    @property
    def imag(self) -> "Tensor":
        if not self._dtype_desc.is_complex:
            return Tensor.zeros(self.shape, dtype=self._dtype_desc, device=self.device)
        if self.device == "gpu":
            from ._gpu_tensor_kernels import gpu_complex_extract, gpu_complex_from_real_or_imag

            contig = self._contiguous_for_op()
            storage = gpu_complex_extract(contig._data, contig.numel(), imag=True)
            try:
                out = Tensor._from_buffer(storage, self.shape, dtype_desc=_dt_f32)
            finally:
                storage.close()

            def _imag_bwd_gpu(g: "Tensor"):
                gc = g._contiguous_for_op()
                sb = gpu_complex_from_real_or_imag(gc._data, gc.numel(), imag=True)
                try:
                    return (Tensor._from_buffer(sb, self.shape, dtype_desc=self._dtype_desc),)
                finally:
                    sb.close()

            from ._autograd_tape import attach_grad_fn
            return attach_grad_fn(out, (self,), _imag_bwd_gpu, name="imag")

        arr = np.imag(self.numpy()).astype(np.float32)
        out = Tensor(arr, dtype=_dt_f32, device="cpu")
        from ._autograd_tape import attach_grad_fn
        return attach_grad_fn(
            out,
            (self,),
            lambda g: (Tensor((1j * g.numpy()).astype(np.complex64), dtype=self._dtype_desc, device="cpu"),),
            name="imag",
        )

    def relu(self):
        from .functional import relu
        return relu(self)

    def gelu(self, approximate: str = "none"):
        from .functional import gelu
        return gelu(self, approximate=approximate)

    def silu(self):
        from .functional import silu
        return silu(self)

    def argmax(self, dim=None, keepdim=False):
        from .functional import argmax
        return argmax(self._contiguous_for_op(), dim, keepdim)

    def argmin(self, dim=None, keepdim=False):
        from .functional import argmin
        return argmin(self._contiguous_for_op(), dim, keepdim)

    def amax(self, dim=None, keepdim=False):
        from .functional import amax
        return amax(self, dim=dim, keepdim=keepdim)

    def amin(self, dim=None, keepdim=False):
        from .functional import amin
        return amin(self, dim=dim, keepdim=keepdim)

    def max(self, dim=None, keepdim=False):
        return self.amax(dim=dim, keepdim=keepdim)

    def min(self, dim=None, keepdim=False):
        return self.amin(dim=dim, keepdim=keepdim)

    def floor(self):
        from .functional import floor
        return floor(self)

    def ceil(self):
        from .functional import ceil
        return ceil(self)

    def var(self, dim=None, *, correction: int = 1, keepdim: bool = False):
        from .functional import var
        return var(self, dim=dim, correction=correction, keepdim=keepdim)

    def std(self, dim=None, *, correction: int = 1, keepdim: bool = False):
        from .functional import std
        return std(self, dim=dim, correction=correction, keepdim=keepdim)

    def cumsum(self, dim: int = -1):
        from .functional import cumsum
        return cumsum(self, dim=dim)

    def topk(self, k: int, dim: int = -1, largest: bool = True, sorted: bool = True):
        from .functional import topk
        return topk(self, k=k, dim=dim, largest=largest, sorted=sorted)

    def sort(self, dim: int = -1, descending: bool = False):
        from .functional import sort
        return sort(self, dim=dim, descending=descending)

    def argsort(self, dim: int = -1, descending: bool = False):
        from .functional import argsort
        return argsort(self, dim=dim, descending=descending)

    def gather(self, dim: int, index: "Tensor"):
        from .functional import gather
        return gather(self, dim=dim, index=index)

    def scatter_reduce(self, dim: int, index: "Tensor", src: "Tensor", reduce: str, *, include_self: bool = True):
        from .functional import scatter_reduce
        return scatter_reduce(self, dim=dim, index=index, src=src, reduce=reduce, include_self=include_self)

    def flatten(self, start_dim=0, end_dim=-1):
        from .functional import flatten
        return flatten(self._contiguous_for_op(), start_dim, end_dim)

    def sum(self, dim=None, keepdim=False, *, dtype=None):
        from .functional import sum
        return sum(self._contiguous_for_op(), dim, keepdim, dtype=dtype)

    def mean(self, dim=None, keepdim=False, *, dtype=None):
        from .functional import mean
        return mean(self._contiguous_for_op(), dim, keepdim, dtype=dtype)

    def square(self):
        from .functional import square
        return square(self._contiguous_for_op())

    def tanh(self):
        from .functional import tanh
        return tanh(self._contiguous_for_op())

    def sigmoid(self):
        from .functional import sigmoid
        return sigmoid(self._contiguous_for_op())

    def clamp(self, min=None, max=None):
        from .functional import clamp
        return clamp(self._contiguous_for_op(), min, max)

    def minimum(self, other):
        from .functional import minimum
        return minimum(self._contiguous_for_op(), other)

    def maximum(self, other):
        from .functional import maximum
        return maximum(self._contiguous_for_op(), other)

    def sin(self):
        from .functional import sin
        return sin(self._contiguous_for_op())

    def cos(self):
        from .functional import cos
        return cos(self._contiguous_for_op())

    def exp(self):
        from .functional import exp
        return exp(self._contiguous_for_op())

    def log(self):
        from .functional import log
        return log(self._contiguous_for_op())

    def sqrt(self):
        from .functional import sqrt
        return sqrt(self._contiguous_for_op())

    def as_buffer(self, *, shape: int | tuple[int, ...] | None = None, writable: bool = False):
        """Return a zero-copy ``compute.Buffer`` view when contiguous (or materialize if non-contiguous)."""
        if writable:
            if not self.is_contiguous():
                raise ValueError("writable as_buffer() requires a contiguous Tensor")
            if self._is_traced_or_computed() or getattr(self, "_owner", None) is not None:
                raise RuntimeError("cannot expose a writable Buffer view over a live autograd output or bound Parameter")
            if self._shared_input and getattr(self._data, "_readonly", False):
                raise ValueError("cannot expose a writable Buffer view over a read-only borrowed Tensor")
        contig = self if self.is_contiguous() else self.contiguous()
        raw_buf = contig._data
        raw_buf._require_open()
        n_elems = contig.numel()
        if n_elems == 0:
            if writable:
                raise ValueError("cannot expose a writable Buffer view over a 0-element Tensor")
            return raw_buf.view(count=1, readonly=True)
        if contig._dtype_desc.name in ARRAY_KINDS:
            eff_offset = int(contig._storage_offset)
            if not writable:
                return raw_buf.view(offset=eff_offset, count=n_elems, readonly=True, shape=shape)
            target_shape = (n_elems,) if shape is None else compute._logical_shape(shape)
            if math.prod(target_shape) != n_elems:
                raise ValueError("as_buffer shape must match Tensor element count")
            item_bytes = int(contig._dtype_desc.carrier_np_dtype.itemsize)
            if contig.device == "gpu":
                return compute.Buffer._wrap_native(
                    raw_buf._native,
                    shape=target_shape,
                    dtype=contig._dtype_desc.carrier_np_dtype,
                    device="gpu",
                    byte_offset=int(raw_buf._byte_offset) + eff_offset * item_bytes,
                    readonly=False,
                    host=raw_buf._host,
                )
            arr_view = contig._writable_cpu_numpy().reshape(target_shape)
            out_buf = object.__new__(compute.Buffer)
            out_buf._configure(target_shape, contig._dtype_desc.carrier_np_dtype, "cpu")
            out_buf._array = arr_view
            out_buf._byte_offset = int(raw_buf._byte_offset) + eff_offset * item_bytes
            out_buf._readonly = False
            out_buf._ownership = "borrowed"
            return out_buf

        if contig._dtype_desc.is_subbyte:
            byte_off = int(contig._storage_offset) // 2
        else:
            byte_off = int(contig._storage_offset) * int(contig._dtype_desc.carrier_np_dtype.itemsize)
        byte_len = int(contig.nbytes)
        if byte_off % 4 != 0 or byte_len % 4 != 0:
            if writable:
                raise ValueError("sub-32-bit writable Buffer carrier requires 4-byte-aligned offset and byte length")
            contig = contig.contiguous()
            raw_buf = contig._data
            byte_off = 0
            byte_len = max(4, ((int(contig.nbytes) + 3) // 4) * 4)
        word_off = byte_off // 4
        word_cnt = max(1, byte_len // 4)
        if not writable:
            return raw_buf.view(offset=word_off, count=word_cnt, readonly=True)
        if contig.device == "gpu":
            return compute.Buffer._wrap_native(
                raw_buf._native,
                shape=(word_cnt,),
                dtype=np.uint32,
                device="gpu",
                byte_offset=int(raw_buf._byte_offset) + byte_off,
                readonly=False,
                host=raw_buf._host,
            )
        w_u8 = contig._writable_cpu_numpy().reshape(-1).view(np.uint8)
        out_buf = object.__new__(compute.Buffer)
        out_buf._configure((word_cnt,), np.uint32, "cpu")
        out_buf._array = w_u8.view(np.uint32)
        out_buf._byte_offset = int(raw_buf._byte_offset) + byte_off
        out_buf._readonly = False
        out_buf._ownership = "borrowed"
        return out_buf

    def _cached_compute_buffer(self):
        """Return a cached zero-copy ``compute.Buffer`` parameter view for ``compute.launch`` / ``prepare``."""
        if not self.is_contiguous():
            raise ValueError("compute kernel Tensor parameters must be contiguous; call .contiguous() first")
        raw_buf = self._data
        raw_buf._require_open()
        can_write = (
            not self._is_traced_or_computed()
            and getattr(self, "_owner", None) is None
            and not (self._shared_input and getattr(raw_buf, "_readonly", False))
            and self.numel() > 0
            and (
                self._dtype_desc.name in ARRAY_KINDS
                or (
                    not self._dtype_desc.is_subbyte
                    and (int(self._storage_offset) * int(self._dtype_desc.carrier_np_dtype.itemsize)) % 4 == 0
                    and int(self.nbytes) % 4 == 0
                )
            )
        )
        sig = (
            id(raw_buf),
            getattr(raw_buf, "_generation", None),
            self._shape,
            int(self._storage_offset),
            self._dtype_desc.name,
            can_write,
        )
        cached = getattr(self, "_compute_param_cache", None)
        if cached is not None and cached[0] == sig and not cached[1].closed:
            return cached[1]
        target_shape = (self._shape or (1,)) if self._dtype_desc.name in ARRAY_KINDS else None
        view = self.as_buffer(shape=target_shape, writable=can_write)
        self._compute_param_cache = (sig, view)
        return view

    def to_buffer(self, *, shape: int | tuple[int, ...] | None = None, writable: bool = False):
        """Alias for :meth:`as_buffer` returning a zero-copy ``compute.Buffer`` view when contiguous."""
        return self.as_buffer(shape=shape, writable=writable)

    @classmethod
    def from_buffer(
        cls,
        buffer: compute.Buffer,
        *,
        shape: tuple[int, ...] | None = None,
        dtype=None,
        requires_grad: bool = False,
    ) -> "Tensor":
        """Create a zero-copy ``Tensor`` view over a CPU or GPU ``compute.Buffer``."""
        if not isinstance(buffer, compute.Buffer):
            raise TypeError(f"Tensor.from_buffer expects a compute.Buffer, got {type(buffer).__name__}")
        t = as_tensor(buffer, dtype=dtype, device=buffer.device)
        if shape is not None and tuple(shape) != t.shape:
            t = t.view(*shape)
        if requires_grad:
            t.requires_grad = True
        return t

    def copy_to_texture(self, texture, *, mip_level: int = 0, array_layer: int = 0, wait: bool = False) -> bool:
        """Copy a contiguous GPU Tensor into a ``RenderTexture`` without host roundtrips."""
        if self.device != "gpu" or not self.is_contiguous():
            raise ValueError("copy_to_texture requires a contiguous GPU Tensor")
        compute.flush()
        tb = self._ensure_native_tensor_buffer()
        rt_native = texture._native if hasattr(texture, "_native") else texture
        host = self._data._host or compute._native_compute_host()
        ok = bool(tb.copy_to_texture(host, rt_native, int(mip_level), int(array_layer), bool(wait)))
        if not ok:
            raise ValueError("Tensor byte size or alignment is incompatible with the destination RenderTexture")
        return ok

    def copy_from_texture(self, texture, *, mip_level: int = 0, array_layer: int = 0, wait: bool = False) -> "Tensor":
        """Copy a ``RenderTexture`` mip/layer directly into this writable contiguous GPU Tensor."""
        if self.device != "gpu" or not self.is_contiguous():
            raise ValueError("copy_from_texture requires a contiguous GPU Tensor")
        if self._is_traced_or_computed() or getattr(self, "_owner", None) is not None:
            raise RuntimeError("cannot copy_from_texture into a live autograd output or bound Parameter")
        if self._shared_input and getattr(self._data, "_readonly", False):
            raise ValueError("cannot copy_from_texture into a read-only borrowed Tensor")
        compute.flush()
        tb = self._ensure_native_tensor_buffer()
        rt_native = texture._native if hasattr(texture, "_native") else texture
        host = self._data._host or compute._native_compute_host()
        ok = bool(tb.copy_from_texture(host, rt_native, int(mip_level), int(array_layer), bool(wait)))
        if not ok:
            raise ValueError("Tensor byte size or alignment is incompatible with the source RenderTexture")
        return self

    def _writable_cpu_numpy(self) -> np.ndarray:
        """Return a writable view into underlying CPU array for batch_read(out=tensor)."""
        if self.device != "cpu":
            raise RuntimeError("GPU Tensor cannot expose a direct host numpy pointer")
        if self._is_traced_or_computed() or getattr(self, "_owner", None) is not None:
            raise RuntimeError("cannot batch_read directly into a live autograd intermediate or bound Parameter")
        if self._dtype_desc.name in CUSTOM_ENCODED_DTYPES:
            raise TypeError(f"Direct in-place host buffer write unsupported for packed {self._dtype_desc.name}")
        if self.numel() == 0:
            return np.empty(self.shape, dtype=self._dtype_desc.carrier_np_dtype)
        raw_arr = self._data._array
        if raw_arr is None:
            raise RuntimeError("CPU Tensor storage is closed")
        if self._shared_input and getattr(self._data, "_readonly", False):
            raise ValueError("assignment destination is a read-only borrowed Tensor")
        if raw_arr.flags.writeable:
            byte_view = raw_arr.reshape(-1).view(np.uint8)
        else:
            owner = raw_arr
            while isinstance(owner.base, np.ndarray):
                owner = owner.base
            if not owner.flags.writeable:
                raise ValueError("assignment destination is read-only")
            byte_delta = int(raw_arr.ctypes.data) - int(owner.ctypes.data)
            byte_view = owner.reshape(-1).view(np.uint8)[byte_delta : byte_delta + raw_arr.nbytes]
        elem_bytes = int(self._dtype_desc.carrier_np_dtype.itemsize)
        typed_flat = byte_view[: self._storage_offset * elem_bytes + self._max_linear_extent() * elem_bytes].view(
            self._dtype_desc.carrier_np_dtype
        )
        byte_strides = tuple(st * elem_bytes for st in self._strides)
        return np.lib.stride_tricks.as_strided(
            typed_flat[self._storage_offset :],
            shape=self._shape,
            strides=byte_strides,
            writeable=True,
        )

    def _max_linear_extent(self) -> int:
        if not self._shape or self.numel() == 0:
            return 1
        return 1 + sum((s - 1) * st for s, st in zip(self._shape, self._strides) if s > 1)

    def numpy(self) -> np.ndarray:
        """Observe a CPU value; detach().cpu().numpy() explicitly reads GPU data."""
        if self.device != "cpu":
            raise RuntimeError("GPU Tensor.numpy requires an explicit detach().cpu() transfer")
        if self.numel() == 0:
            return decode_bytes_to_host_array(b"", self._dtype_desc, self.shape)
        if self._dtype_desc.name in CUSTOM_ENCODED_DTYPES:
            needed_elems = self._storage_offset + self._max_linear_extent()
            raw = _read_raw_storage_bytes(self._data, self._dtype_desc.storage_bytes(needed_elems))
            base_arr = decode_bytes_to_host_array(raw, self._dtype_desc, (needed_elems,))
            byte_strides = tuple(st * base_arr.dtype.itemsize for st in self._strides)
            return np.lib.stride_tricks.as_strided(
                base_arr[self._storage_offset :],
                shape=self._shape,
                strides=byte_strides,
                writeable=False,
            ).copy()

        raw_u8 = self._data.numpy(copy=False).view(np.uint8)
        elem_size = int(self._dtype_desc.carrier_np_dtype.itemsize)
        total_elems = raw_u8.size // elem_size
        typed_flat = raw_u8[: total_elems * elem_size].view(self._dtype_desc.carrier_np_dtype)
        byte_strides = tuple(st * elem_size for st in self._strides)
        viewed = np.lib.stride_tricks.as_strided(
            typed_flat[self._storage_offset :],
            shape=self._shape,
            strides=byte_strides,
            writeable=False,
        )
        return viewed

    def item(self):
        if self.numel() != 1:
            raise ValueError("item requires exactly one element")
        return self.detach().cpu().numpy().reshape(-1)[0].item()

    def detach(self) -> "Tensor":
        return Tensor._from_buffer(
            self._data,
            self.shape,
            value_plan=self._value_plan,
            value_index=self._value_index,
            shared_input=self._shared_input,
            dtype_desc=self._dtype_desc,
            strides=self._strides,
            storage_offset=self._storage_offset,
            quant_spec=self._quant_spec,
        )

    def to(self, device=None, *, dtype=None):
        """Copy or convert leaf/detached value across devices and dtypes."""
        if dtype is None and device is not None and not isinstance(device, str):
            dtype = device
            device = None
        target_dev = self.device if device is None else device
        target_dt = self._dtype_desc if dtype is None else resolve_dtype(dtype)
        _check_options(target_dt, target_dev)
        from ._plan import _capture

        cap = _capture.get()
        if cap is not None and target_dev == self.device and (id(self) in cap.slots or id(self) in cap.buffer_slots):
            sym = cap.materialize(self)
            return sym if target_dt == self._dtype_desc else cap.cast(sym, target_dt)
        if target_dev == self.device and target_dt == self._dtype_desc:
            return self
        if (
            target_dev != self.device
            and (self._run is not None or self._loss is not None)
            and self._dtype_desc.can_require_grad
        ):
            raise RuntimeError("detach a computed Tensor before moving it between devices")
        from ._grad import is_grad_enabled

        same_dev_diff_cast = (
            target_dev == self.device
            and target_dt != self._dtype_desc
            and is_grad_enabled()
            and self.requires_grad
            and self._dtype_desc.can_require_grad
            and target_dt.can_require_grad
        )
        leaf_req = False if same_dev_diff_cast else (self.requires_grad and target_dt.can_require_grad and self._grad_fn is None and self._run is None and self._loss is None)

        def _finish_cast(out: "Tensor") -> "Tensor":
            if same_dev_diff_cast:
                from ._autograd_tape import attach_grad_fn

                src_dt = self._dtype_desc
                return attach_grad_fn(out, (self,), lambda g: (g.to(dtype=src_dt),), name="to_dtype")
            return out

        if target_dt == self._dtype_desc and self.is_contiguous() and self._storage_offset == 0:
            storage = _copy_storage(self._data, target_dev, None)
            try:
                return Tensor._from_buffer(
                    storage,
                    self.shape,
                    requires_grad=leaf_req,
                    dtype_desc=target_dt,
                    quant_spec=self._quant_spec,
                )
            finally:
                storage.close()
        if (
            self.is_contiguous()
            and self._storage_offset == 0
            and self.numel() > 0
            and self._dtype_desc.name in ARRAY_KINDS
            and target_dt.name in ARRAY_KINDS
        ):
            storage = _copy_storage(self._data, target_dev, target_dt)
            try:
                return _finish_cast(
                    Tensor._from_buffer(
                        storage,
                        self.shape,
                        requires_grad=leaf_req,
                        dtype_desc=target_dt,
                    )
                )
            finally:
                storage.close()
        if self.device == "gpu" or target_dev == "gpu":
            from ._gpu_tensor_kernels import gpu_cast_dtype

            gpu_src = self if self.device == "gpu" else Tensor._from_buffer(
                _copy_storage(self._contiguous_for_op()._data, "gpu", None),
                self.shape,
                dtype_desc=self._dtype_desc,
                quant_spec=self._quant_spec,
            )
            try:
                if target_dt == gpu_src._dtype_desc:
                    gpu_contig = gpu_src._contiguous_for_op()
                    gpu_buf = _copy_storage(gpu_contig._data, target_dev, None)
                else:
                    cast_gpu_buf = gpu_cast_dtype(gpu_src, target_dt)
                    if target_dev == "gpu":
                        gpu_buf = cast_gpu_buf
                    else:
                        try:
                            gpu_buf = _copy_storage(cast_gpu_buf, "cpu", None)
                        finally:
                            cast_gpu_buf.close()
                try:
                    return _finish_cast(
                        Tensor._from_buffer(
                            gpu_buf,
                            self.shape,
                            requires_grad=leaf_req,
                            dtype_desc=target_dt,
                            quant_spec=self._quant_spec if target_dt == self._dtype_desc else None,
                        )
                    )
                finally:
                    gpu_buf.close()
            finally:
                if gpu_src is not self:
                    gpu_src._data._close(flush=False)
        host_arr = self.numpy()
        return _finish_cast(
            Tensor(
                host_arr,
                dtype=target_dt,
                device=target_dev,
                requires_grad=leaf_req,
            )
        )

    def cpu(self):
        return self.to("cpu")

    # DLPack & NumPy Array Protocol Interop

    def __array__(self, dtype=None, copy=None):
        arr = self.numpy()
        if dtype is not None:
            return arr.astype(dtype, copy=bool(copy))
        if copy:
            return arr.copy()
        return arr

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        own_dev = self.__dlpack_device__()
        req_dev = own_dev if dl_device is None else tuple(dl_device)
        if req_dev not in {(1, 0), (7, 0), (15, 0)}:
            raise BufferError(f"Unsupported requested dl_device {dl_device!r}")

        if req_dev != own_dev:
            if copy is False:
                raise BufferError(f"Cannot export Tensor on {own_dev!r} to {req_dev!r} with copy=False")
            target_dev = "cpu" if req_dev == (1, 0) else "gpu"
            src = self.detach().to(target_dev).contiguous()
            if target_dev == "gpu":
                compute.flush()
                tb = src.tensor_buffer
                if tb is None:
                    raise BufferError("GPU Tensor has no native TensorBuffer for DLPack export")
                return tb.export_dlpack()
            copy = False
        elif self.device == "gpu":
            compute.flush()
            src = self.detach().clone() if copy else self
            tb = src.tensor_buffer
            if tb is None:
                raise BufferError("GPU Tensor has no native TensorBuffer for DLPack export")
            return tb.export_dlpack()
        else:
            src = self

        needs_ro_protection = (
            src._is_traced_or_computed()
            or getattr(src, "_owner", None) is not None
            or (src._shared_input and getattr(src._data, "_readonly", False))
        )
        if copy or (needs_ro_protection and max_version is None):
            src = src.detach().clone()
            tb = src.tensor_buffer
            if tb is not None and not src._dtype_desc.is_subbyte:
                return tb.export_dlpack()
        if src._dtype_desc.name in {"bfloat16", "float8_e4m3fn", "float8_e5m2"}:
            tb = src.tensor_buffer
            if tb is not None:
                return tb.export_dlpack()
        if max_version is None and copy is None and dl_device is None:
            tb = src.tensor_buffer
            if tb is not None and not src._dtype_desc.is_subbyte:
                return tb.export_dlpack()
        if (
            src._dtype_desc.name not in CUSTOM_ENCODED_DTYPES
            and not src._is_traced_or_computed()
            and getattr(src, "_owner", None) is None
            and not (src._shared_input and getattr(src._data, "_readonly", False))
        ):
            arr = src._writable_cpu_numpy()
        else:
            arr = src.numpy()
            if not arr.flags.writeable and max_version is None:
                arr = arr.copy()
        kwargs: dict[str, Any] = {"stream": stream}
        if max_version is not None:
            kwargs["max_version"] = max_version
        if dl_device is not None:
            kwargs["dl_device"] = req_dev
        if copy is not None:
            kwargs["copy"] = copy
        try:
            return arr.__dlpack__(**kwargs)
        except TypeError:
            return arr.__dlpack__(stream=stream)

    def __dlpack_device__(self) -> tuple[int, int]:
        if self.device == "cpu":
            return (1, 0)  # kDLCPU, device_id=0
        host = getattr(self._data, "_host", None)
        if host is not None and getattr(host, "shader_target", "spirv") == "wgsl":
            return (15, 0)  # kDLWebGPU, device_id=0
        return (7, 0)      # kDLVulkan, device_id=0

    # Autograd backward

    def _has_upstream_eager_grad_fn(self) -> bool:
        root_run = self._run
        if root_run is None and self._loss is not None:
            root_run = self._loss[0]
        if root_run is None:
            return False
        seen: set[int] = set()
        stack = [root_run]
        while stack:
            cur = stack.pop()
            cid = id(cur)
            if cid in seen:
                continue
            seen.add(cid)
            for inp in getattr(cur, "inputs", None) or ():
                if not getattr(inp, "requires_grad", False):
                    continue
                if getattr(inp, "_grad_fn", None) is not None:
                    return True
                if getattr(inp, "_run", None) is not None:
                    stack.append(inp._run)
                elif getattr(inp, "_loss", None) is not None:
                    stack.append(inp._loss[0])
        return False

    def backward(self, gradient=None, retain_graph=None, create_graph=False, inputs=None):
        uses_tape = (
            getattr(self, "_grad_fn", None) is not None
            or retain_graph not in (None, False)
            or bool(create_graph)
            or inputs is not None
            or self._has_upstream_eager_grad_fn()
        )
        if uses_tape:
            from ._autograd_tape import run_tape_backward

            inp_seq = None if inputs is None else ((inputs,) if isinstance(inputs, Tensor) else tuple(inputs))
            run_tape_backward(
                (self,),
                None if gradient is None else (gradient,),
                inputs=inp_seq,
                retain_graph=retain_graph,
                create_graph=bool(create_graph),
                accumulate_leaf_grads=True,
                allow_unused=False,
            )
            return
        run, cotangent = self._backward_source(gradient)
        run._reverse((cotangent,))

    def _backward_source(self, gradient):
        from ._plan import _Cotangent

        if not self.requires_grad or (self._loss is None and self._run is None):
            raise RuntimeError("backward requires a differentiable result from a static model")
        if self._loss is not None:
            run, target, objective, output_index = self._loss
            multiplier = None
            if gradient is not None:
                if (not isinstance(gradient, Tensor) or self.shape != () or gradient.shape != ()
                        or gradient.device != self.device or gradient.dtype != self.dtype or gradient.requires_grad):
                    raise ValueError("loss gradient must be a detached scalar of the same dtype and device")
                multiplier = gradient._contiguous_for_op()._data
                _check_storage((multiplier,))
            return run, _Cotangent(output_index, target=target, objective=objective, multiplier=multiplier)
        if gradient is None:
            if self.numel() != 1:
                raise ValueError("a non-scalar output requires an explicit gradient Tensor")
            if self.shape == ():
                return self._run, _Cotangent(self._value_index, objective="scalar")
            gradient = Tensor.ones(self.shape, dtype=self._dtype_desc, device=self.device)
        if (
            isinstance(gradient, Tensor)
            and self.shape == ()
            and gradient.shape == (1,)
            and gradient._run is None
            and gradient._loss is None
            and not gradient.requires_grad
        ):
            gradient = gradient.reshape(())
        if (
            not isinstance(gradient, Tensor)
            or gradient.shape != self.shape
            or gradient.device != self.device
            or gradient._dtype_desc != self._dtype_desc
            or gradient.requires_grad
            or gradient._run is not None
            or gradient._loss is not None
        ):
            raise ValueError("gradient must be a detached Tensor with the same output shape, dtype and device")
        _check_storage((self._data, gradient._data))
        return self._run, _Cotangent(self._value_index, seed=gradient._contiguous_for_op()._data)


class Parameter(Tensor):
    def __init__(self, data, *, dtype=None, device=None, requires_grad=True):
        if isinstance(data, Tensor) and not data._dtype_desc.is_floating_point and dtype is None:
            raise TypeError("model parameters require floating-point storage")
        super().__init__(data, dtype=dtype, device=device, requires_grad=requires_grad)
        if not self._dtype_desc.is_floating_point:
            raise TypeError("model parameters require floating-point storage")
        self._owner = None
        self._slot = None

    @classmethod
    def _from_buffer(cls, values, shape, *, requires_grad=True, dtype_desc=None):
        result = super()._from_buffer(values, shape, requires_grad=requires_grad, dtype_desc=dtype_desc)
        result._owner = result._slot = None
        return result

    @property
    def _data(self):
        if self._owner is None:
            return self._values
        return self._owner._state[self._slot]


def tensor(data, *, dtype=None, device=None, requires_grad=False):
    return Tensor(data, dtype=dtype, device=device, requires_grad=requires_grad)


def zeros(*shape, dtype=None, device="cpu", requires_grad: bool = False) -> Tensor:
    return Tensor.zeros(*shape, dtype=dtype, device=device, requires_grad=requires_grad)


def ones(*shape, dtype=None, device="cpu", requires_grad: bool = False) -> Tensor:
    return Tensor.ones(*shape, dtype=dtype, device=device, requires_grad=requires_grad)


def empty(*shape, dtype=None, device="cpu", requires_grad: bool = False) -> Tensor:
    return Tensor.empty(*shape, dtype=dtype, device=device, requires_grad=requires_grad)


def _tensor_from_native_tb(tb) -> Tensor:
    dt_desc = resolve_dtype(tb.dtype)
    if tb.device == "gpu":
        gpu_native = tb.gpu_buffer
        base_off = int(tb.base_byte_offset)
        total_b = int(gpu_native.byte_size)
        rem_b = max(0, total_b - base_off)
        if dt_desc.name in ARRAY_KINDS:
            item_b = int(dt_desc.carrier_np_dtype.itemsize)
            if rem_b >= item_b and base_off <= total_b - item_b:
                rem_elems = rem_b // item_b
                storage = compute.Buffer._wrap_native(
                    gpu_native,
                    shape=(rem_elems,),
                    dtype=dt_desc.carrier_np_dtype,
                    device="gpu",
                    byte_offset=base_off,
                    readonly=bool(tb.is_readonly),
                )
            else:
                storage = _empty(tb.shape, "gpu", dt_desc)
        else:
            if rem_b >= 4 and base_off <= total_b - 4:
                storage = compute.Buffer._wrap_native(
                    gpu_native,
                    shape=(rem_b // 4,),
                    dtype=np.uint32,
                    device="gpu",
                    byte_offset=base_off,
                    readonly=bool(tb.is_readonly),
                )
            else:
                storage = _empty(tb.shape, "gpu", dt_desc)
        try:
            return Tensor._from_buffer(
                storage,
                tb.shape,
                dtype_desc=dt_desc,
                strides=tb.strides,
                storage_offset=int(tb.storage_offset),
                shared_input=bool(tb.is_readonly),
                native_tensor_buffer=tb,
            )
        finally:
            storage._close(flush=False)

    mv = tb.cpu_memoryview()
    raw_u8 = np.frombuffer(mv, dtype=np.uint8)
    if dt_desc.name in ARRAY_KINDS and raw_u8.size > 0 and raw_u8.size % dt_desc.carrier_np_dtype.itemsize == 0:
        storage = object.__new__(compute.Buffer)
        typed = raw_u8.view(dt_desc.carrier_np_dtype)
        storage._configure((typed.size,), dt_desc.carrier_np_dtype, "cpu")
        storage._array = typed
        storage._readonly = bool(tb.is_readonly)
        storage._ownership = "borrowed"
    elif not dt_desc.is_subbyte and raw_u8.size > 0 and raw_u8.size % dt_desc.carrier_np_dtype.itemsize == 0:
        storage = object.__new__(compute.Buffer)
        storage._configure((max(1, (raw_u8.size + 3) // 4),), np.uint32, "cpu")
        storage._array = raw_u8
        storage._readonly = bool(tb.is_readonly)
        storage._ownership = "borrowed"
    elif raw_u8.size > 0:
        storage = _allocate_packed_storage(bytes(mv), dt_desc, int(tb.numel), "cpu")
    else:
        storage = _empty(tb.shape, "cpu", dt_desc)
    try:
        return Tensor._from_buffer(
            storage,
            tb.shape,
            dtype_desc=dt_desc,
            strides=tb.strides,
            storage_offset=int(tb.storage_offset),
            shared_input=bool(tb.is_readonly),
            native_tensor_buffer=tb,
        )
    finally:
        storage._close(flush=False)


def from_dlpack(ext_tensor: Any) -> Tensor:
    """Zero-copy import from a DLPack provider or raw 'dltensor' PyCapsule."""
    from infernux.lib import _Infernux

    native_cls = getattr(_Infernux, "_TensorBuffer", None)
    if native_cls is not None and isinstance(ext_tensor, native_cls):
        return _tensor_from_native_tb(ext_tensor)
    if native_cls is not None:
        try:
            tb = native_cls.from_dlpack(ext_tensor)
        except BufferError:
            dlpack_fn = getattr(ext_tensor, "__dlpack__", None)
            if callable(dlpack_fn):
                try:
                    cpu_capsule = dlpack_fn(dl_device=(1, 0))
                except TypeError:
                    raise
                tb = native_cls.from_dlpack(cpu_capsule)
            else:
                raise
        return _tensor_from_native_tb(tb)

    arr = np.from_dlpack(ext_tensor)
    return as_tensor(arr)


def from_buffer(buffer: compute.Buffer, *, shape: tuple[int, ...] | None = None, dtype=None, requires_grad: bool = False) -> Tensor:
    """Create a zero-copy ``Tensor`` view over an engine ``compute.Buffer``."""
    return Tensor.from_buffer(buffer, shape=shape, dtype=dtype, requires_grad=requires_grad)


def as_tensor(data, *, dtype=None, device=None):
    """Reuse contiguous/strided CPU arrays, ``_TensorBuffer``, or engine ``Buffer`` storage without copying when possible."""
    from infernux.compute_source import BufferSource
    from infernux.lib import _Infernux

    if isinstance(data, Tensor):
        target_dt = data._dtype_desc if dtype is None else resolve_dtype(dtype)
        if target_dt == data._dtype_desc and (device is None or device == data.device):
            return data
        return data.to(device=data.device if device is None else device, dtype=target_dt)

    tb_cls = getattr(_Infernux, "_TensorBuffer", None)
    if tb_cls is not None and isinstance(data, tb_cls):
        t = _tensor_from_native_tb(data)
        target_dt = t._dtype_desc if dtype is None else resolve_dtype(dtype)
        if target_dt == t._dtype_desc and (device is None or device == t.device):
            return t
        return t.to(device=t.device if device is None else device, dtype=target_dt)

    if isinstance(data, BufferSource):
        data = compute.Buffer._from_source(data)

    if hasattr(data, "__dlpack__") and not isinstance(data, (np.ndarray, compute.Buffer)):
        try:
            t = from_dlpack(data)
        except (BufferError, TypeError, ValueError, RuntimeError):
            t = as_tensor(np.from_dlpack(data))
        target_dt = t._dtype_desc if dtype is None else resolve_dtype(dtype)
        if target_dt == t._dtype_desc and (device is None or device == t.device):
            return t
        return t.to(device=t.device if device is None else device, dtype=target_dt)

    storage = None
    shape = None
    dt_desc = None
    src_readonly = True
    if isinstance(data, compute.Buffer):
        dt_desc = resolve_dtype(data._dtype.scalar) if dtype is None else resolve_dtype(dtype)
        if data.deferred and (device is None or device == data.device) and dt_desc == resolve_dtype(data._dtype.scalar):
            _check_options(dt_desc, data.device, allow_automatic_recording=True)
            return Tensor._from_buffer(data, data._storage_shape, dtype_desc=dt_desc)
        data._require_open()
        src_readonly = bool(data.readonly)
        shape = data.shape
        storage = data.view(readonly=src_readonly)
        if data._dtype.lanes != 1:
            shape = data._storage_shape
            storage._shape = storage._storage_shape = data._storage_shape
            storage._dtype = compute._buffer_dtype(data._dtype.scalar)
            if storage._array is not None:
                storage._array = storage._array.reshape(storage._shape)
            storage._description = None
        dt_desc = resolve_dtype(storage._dtype.scalar)
    elif isinstance(data, np.ndarray):
        shape = data.shape
        chosen_dt = resolve_dtype(data.dtype) if dtype is None else resolve_dtype(dtype)
        target_dev = "cpu" if device is None else device
        _check_options(chosen_dt, target_dev)
        if (
            target_dev == "cpu"
            and chosen_dt.name in ARRAY_KINDS
            and data.dtype == chosen_dt.carrier_np_dtype
            and data.size > 0
            and data.flags.c_contiguous
        ):
            storage = object.__new__(compute.Buffer)
            storage._configure(data.shape or (1,), chosen_dt.carrier_np_dtype, "cpu")
            storage._array = data.reshape(storage._storage_shape).view()
            storage._readonly = not data.flags.writeable
            storage._ownership = "borrowed"
            dt_desc = chosen_dt
        elif (
            target_dev == "cpu"
            and chosen_dt.name not in CUSTOM_ENCODED_DTYPES
            and data.dtype == chosen_dt.carrier_np_dtype
            and data.size > 0
            and data.flags.c_contiguous
        ):
            # Borrow the CPU array through a uint8 or uint32 storage view.
            raw_u8 = data.view(np.uint8).reshape(-1)
            if raw_u8.size % 4 == 0:
                words = raw_u8.view(np.uint32)
                storage = object.__new__(compute.Buffer)
                storage._configure((words.size,), np.uint32, "cpu")
                storage._array = words
                storage._readonly = not data.flags.writeable
                storage._ownership = "borrowed"
                dt_desc = chosen_dt

    if storage is None:
        return Tensor(data, dtype=dtype, device=device)

    adopted = False
    scalar_view = not isinstance(data, compute.Buffer) or data._dtype.lanes == 1
    req_dt = dt_desc if dtype is None else resolve_dtype(dtype)
    is_ro = bool(storage._readonly)
    try:
        _check_options(dt_desc, storage.device, allow_automatic_recording=True)
        if (device is None or device == storage.device) and req_dt == dt_desc:
            if scalar_view:
                adopted = True
                return Tensor._from_buffer(
                    storage, shape, shared_input=is_ro and storage.device == "cpu", _adopt_readonly=True, dtype_desc=dt_desc
                )
            return Tensor._from_buffer(storage, shape, shared_input=is_ro and storage.device == "cpu", dtype_desc=dt_desc)
        value = Tensor._from_buffer(storage, shape, shared_input=is_ro and storage.device == "cpu", dtype_desc=dt_desc)
        return value.to(device=value.device if device is None else device, dtype=req_dt)
    finally:
        if not adopted:
            storage._close(flush=False)


def _managed_input(value):
    """Resolve the public value's layout to the runtime input protocol."""
    if isinstance(value, compute.Buffer):
        return value._deferred_source if value.deferred else as_tensor(value)
    if isinstance(value, Tensor) and value.deferred:
        source = value._data._deferred_source
        if value.requires_grad or value.shape != source.shape:
            raise TypeError("deferred inputs must keep their observed layout and carry no input gradient")
        return source
    return value
