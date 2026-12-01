"""Neural network modules, parameter and buffer registration, and execution plans."""

from __future__ import annotations

from collections import OrderedDict, namedtuple
from collections.abc import Iterable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
import inspect
import math
import struct
import threading
import weakref

import numpy as np

from . import functional as F
from ._tensor import Parameter, Tensor, _check_options, _copy_storage, _copy_storage_batch, _to_device_batch, as_tensor
from .dtypes import float32 as _f32, resolve_dtype


IncompatibleKeys = namedtuple("IncompatibleKeys", ["missing_keys", "unexpected_keys"])
_IncompatibleKeys = IncompatibleKeys

_eager_modules: ContextVar[frozenset[int]] = ContextVar("infernux_nn_eager_modules", default=frozenset())


def _positional_call_range(parameters: tuple[inspect.Parameter, ...]) -> tuple[int, int | None] | None:
    required = count = 0
    variadic = False
    for parameter in parameters:
        if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            count += 1
            required += parameter.default is inspect.Parameter.empty
        elif parameter.kind is inspect.Parameter.KEYWORD_ONLY and parameter.default is inspect.Parameter.empty:
            return None
        elif parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            variadic = True
    return required, None if variadic else count


def _accepts_positional_count(bounds: tuple[int, int | None] | None, count: int) -> bool:
    if bounds is None:
        return False
    minimum, maximum = bounds
    return count >= minimum and (maximum is None or count <= maximum)


def _is_immutable_constant(value) -> bool:
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if isinstance(value, tuple):
        return all(_is_immutable_constant(item) for item in value)
    return False


def _constant_key(value):
    if value is None:
        return ("none",)
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("int", int(value))
    if isinstance(value, float):
        return ("float", struct.pack("!d", value).hex())
    if isinstance(value, str):
        return ("str", value)
    if isinstance(value, tuple):
        return ("tuple", tuple(_constant_key(item) for item in value))
    raise TypeError(f"unsupported constant type {type(value).__name__}")


@dataclass(frozen=True)
class _CallSpec:
    pos_template: tuple
    kw_template: tuple
    plan_key: tuple

    def bind_symbols(self, sym_inputs: tuple):
        pos_args = tuple(
            sym_inputs[item[1]] if item[0] == "tensor" else item[1]
            for item in self.pos_template
        )
        kw_args = {
            item[0]: (sym_inputs[item[2]] if item[1] == "tensor" else item[2])
            for item in self.kw_template
        }
        return pos_args, kw_args


def _ntuple(value, n: int, name: str, minimum: int = 1) -> tuple[int, ...]:
    seq = (value,) * n if type(value) is int else tuple(value)
    if len(seq) != n or any(type(v) is not int or v < minimum for v in seq):
        raise ValueError(f"{name} requires {n} integers >= {minimum}")
    return seq


def _pair(value, name: str, minimum: int = 1) -> tuple[int, int]:
    return _ntuple(value, 2, name, minimum)


class Module:
    _member_roots = ()
    _forward_sig = None
    _forward_positional_range = None
    _prefers_eager = False
    _static_parameter_dtypes: frozenset[str] | None = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        definition = cls.__dict__.get("forward")
        if definition is None:
            return
        cls._forward_sig = inspect.signature(definition)
        parameters = tuple(cls._forward_sig.parameters.values())[1:]
        cls._forward_positional_range = _positional_call_range(parameters)

        @wraps(definition)
        def forward(self, *inputs, **f_kwargs):
            from ._plan import _capture
            capture = _capture.get()
            if capture is None:
                if id(self) in _eager_modules.get():
                    return definition(self, *inputs, **f_kwargs)
                return self(*inputs, **f_kwargs)
            if not capture.root._admit_module_in_capture(self):
                raise ValueError("forward called a Module outside the captured tree")
            return definition(self, *inputs, **f_kwargs)

        cls.forward = forward

    def __init__(self):
        self._parameters: dict[str, Parameter | None] = {}
        self._buffers: dict[str, Tensor | None] = {}
        self._non_persistent_buffers_set: set[str] = set()
        self._modules: dict[str, Module] = {}
        self._root_owner = None
        self._plan = None
        self._plans = {}
        self._parameterless_device = None
        self._dirty = False
        self._state = None
        self._parameter_version = 0
        self._named = ()
        self._optimizer = None
        self._program_source = None
        self._clip_programs = {}
        self._lock = threading.RLock()
        self._named_buffers_bound = ()
        self._buffer_state = ()
        self.training = True

    def register_buffer(self, name: str, tensor: Tensor | None, persistent: bool = True) -> None:
        """Register a non-trainable state Tensor (e.g. BatchNorm running stats, RoPE cache, causal mask)."""
        if not isinstance(name, str) or not name or "." in name:
            raise KeyError(f"Invalid buffer name: {name!r}")
        if tensor is not None and not isinstance(tensor, Tensor):
            raise TypeError(f"cannot assign {type(tensor).__name__!r} object to buffer {name!r} (nn.Tensor or None required)")
        if isinstance(tensor, Parameter):
            raise TypeError("cannot register a Parameter as a buffer; use Parameter assignment instead")
        if name in self._parameters or name in self._modules:
            raise KeyError(f"attribute {name!r} already exists as a parameter or submodule")
        self._buffers[name] = tensor
        if persistent:
            self._non_persistent_buffers_set.discard(name)
        else:
            self._non_persistent_buffers_set.add(name)
        object.__setattr__(self, name, tensor)

    def register_parameter(self, name: str, param: Parameter | None) -> None:
        if not isinstance(name, str) or not name or "." in name:
            raise KeyError(f"Invalid parameter name: {name!r}")
        if param is not None and not isinstance(param, Parameter):
            raise TypeError("register_parameter expects nn.Parameter or None")
        setattr(self, name, param)

    def add_module(self, name: str, module: "Module | None") -> None:
        if not isinstance(name, str) or not name or "." in name:
            raise KeyError(f"Invalid module name: {name!r}")
        if module is not None and not isinstance(module, Module):
            raise TypeError("add_module expects nn.Module or None")
        if module is None:
            self._modules.pop(name, None)
            object.__setattr__(self, name, None)
        else:
            setattr(self, name, module)

    def __setattr__(self, name, value):
        if not name.startswith("_") and "_parameters" in self.__dict__:
            if name in self._buffers:
                if value is not None and not isinstance(value, Tensor):
                    raise TypeError(f"registered buffer {name!r} must be a Tensor or None")
                self._buffers[name] = value
                object.__setattr__(self, name, value)
                return
            registered = name in self._parameters or name in self._modules or isinstance(value, (Parameter, Module))
            if name in self._parameters and value is not None and not isinstance(value, Parameter):
                raise TypeError("a registered parameter must be a Parameter or None")
            self._parameters.pop(name, None)
            self._modules.pop(name, None)
            if isinstance(value, Parameter):
                self._parameters[name] = value
            elif isinstance(value, Module):
                self._modules[name] = value
            root = self._root_owner or self
            if root._plans:
                from ._plan import _capture
                capture = _capture.get()
                if registered or capture is None or capture.root is not root:
                    root._dirty = True
        object.__setattr__(self, name, value)

    def __delattr__(self, name):
        if not name.startswith("_"):
            root = self._root_owner or self
            if root._plans:
                root._dirty = True
            self._parameters.pop(name, None)
            self._buffers.pop(name, None)
            self._non_persistent_buffers_set.discard(name)
            self._modules.pop(name, None)
        object.__delattr__(self, name)

    def _tree(self):
        named, modules, seen_parameters, seen_modules, active = [], [], set(), set(), set()

        def visit(module, prefix):
            if id(module) in active:
                raise ValueError("a Module tree cannot contain a cycle")
            if id(module) in seen_modules:
                return
            seen_modules.add(id(module))
            active.add(id(module))
            modules.append(module)
            for name, parameter in module._parameters.items():
                if parameter is None or id(parameter) in seen_parameters:
                    continue
                seen_parameters.add(id(parameter))
                named.append((prefix + name, parameter))
            for name, child in module._modules.items():
                if child is not None:
                    visit(child, prefix + name + ".")
            active.remove(id(module))

        visit(self, "")
        return tuple(named), modules

    def _buffer_tree(self, *, include_non_persistent: bool = True):
        named_bufs, seen_bufs, seen_modules = [], set(), set()

        def visit(module, prefix):
            if id(module) in seen_modules:
                return
            seen_modules.add(id(module))
            for name, buf in module._buffers.items():
                if buf is None or id(buf) in seen_bufs:
                    continue
                if not include_non_persistent and name in module._non_persistent_buffers_set:
                    continue
                seen_bufs.add(id(buf))
                named_bufs.append((prefix + name, module, name, buf))
            for name, child in module._modules.items():
                if child is not None:
                    visit(child, prefix + name + ".")

        visit(self, "")
        return tuple(named_bufs)

    def _requires_eager(self, device: str | None) -> bool:
        allowed = self._static_parameter_dtypes
        return self._prefers_eager or (
            allowed is not None and any(
                p is not None and p.dtype_info.name not in allowed for p in self._parameters.values()
            )
        )

    def _has_eager_submodules(self, device=None) -> bool:
        named, mods = self._tree()
        if any(m._requires_eager(device) for m in mods):
            return True
        if device == "gpu":
            return any(p._dtype_desc.name not in ("float32", "float16", "bfloat16") for _, p in named)
        if device == "cpu":
            return any(p._dtype_desc.name != "float32" for _, p in named)
        return any(
            p._dtype_desc.name not in (("float32", "float16", "bfloat16") if p.device == "gpu" else ("float32",))
            for _, p in named
        )

    def _refresh_bound_buffers(self) -> None:
        rows = self._buffer_tree(include_non_persistent=True)
        bound = tuple(
            (full_name, buf)
            for full_name, _, _, buf in rows
            if buf is not None
            and buf._dtype_desc.name in (
                "float32",
                "float16",
                "bfloat16",
                "int32",
                "uint32",
                "int64",
                "uint8",
                "int8",
                "nf4",
                "int4",
                "uint4",
            )
        )
        self._named_buffers_bound = bound
        self._buffer_state = tuple(buf._contiguous_for_op()._data for _, buf in bound)

    def _normalize_call_args(self, inputs: tuple, kwargs: dict | None = None, *, convert_buffers: bool = True):
        from infernux.compute import Buffer
        from infernux.compute_source import BufferSource

        def _is_tensor_arg(v) -> bool:
            return isinstance(v, (Tensor, Buffer, BufferSource)) and not isinstance(v, Parameter)

        def _coerce_tensor(v):
            if convert_buffers and isinstance(v, Buffer):
                return as_tensor(v)
            if isinstance(v, Tensor) and not v.deferred:
                return v._contiguous_for_op()
            return v

        sig = type(self)._forward_sig
        positional_range = type(self)._forward_positional_range
        if (not kwargs and inputs and _accepts_positional_count(positional_range, len(inputs))
                and all(_is_tensor_arg(v) for v in inputs)):
            return tuple(_coerce_tensor(v) for v in inputs), None

        if sig is None:
            raise TypeError(f"{type(self).__name__} must implement forward")
        bound = sig.bind(self, *inputs, **(kwargs or {}))
        bound.apply_defaults()
        params = tuple(sig.parameters.values())[1:]
        tensor_inputs: list = []
        pos_template: list = []
        kw_template: list = []

        for param in params:
            val = bound.arguments[param.name]
            if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
                if _is_tensor_arg(val):
                    pos_template.append(("tensor", len(tensor_inputs)))
                    tensor_inputs.append(_coerce_tensor(val))
                elif _is_immutable_constant(val):
                    pos_template.append(("const", val, _constant_key(val)))
                else:
                    return None, None
            elif param.kind == inspect.Parameter.VAR_POSITIONAL:
                for item in val:
                    if _is_tensor_arg(item):
                        pos_template.append(("tensor", len(tensor_inputs)))
                        tensor_inputs.append(_coerce_tensor(item))
                    elif _is_immutable_constant(item):
                        pos_template.append(("const", item, _constant_key(item)))
                    else:
                        return None, None
            elif param.kind == inspect.Parameter.KEYWORD_ONLY:
                if _is_tensor_arg(val):
                    kw_template.append((param.name, "tensor", len(tensor_inputs)))
                    tensor_inputs.append(_coerce_tensor(val))
                elif _is_immutable_constant(val):
                    kw_template.append((param.name, "const", val, _constant_key(val)))
                else:
                    return None, None
            elif param.kind == inspect.Parameter.VAR_KEYWORD:
                for k in sorted(val.keys()):
                    item = val[k]
                    if _is_tensor_arg(item):
                        kw_template.append((k, "tensor", len(tensor_inputs)))
                        tensor_inputs.append(_coerce_tensor(item))
                    elif _is_immutable_constant(item):
                        kw_template.append((k, "const", item, _constant_key(item)))
                    else:
                        return None, None

        if not tensor_inputs:
            return None, None

        tensor_tuple = tuple(tensor_inputs)
        # Check if positional call with tensor_tuple alone produces identical bound arguments
        if _accepts_positional_count(positional_range, len(tensor_tuple)):
            default_bound = sig.bind(self, *tensor_tuple)
            default_bound.apply_defaults()
            same = True
            for p_info in params:
                v1 = bound.arguments[p_info.name]
                v2 = default_bound.arguments[p_info.name]
                if p_info.kind == inspect.Parameter.VAR_POSITIONAL:
                    if len(v1) != len(v2) or any(
                        (a is not b if _is_tensor_arg(a) or _is_tensor_arg(b) else _constant_key(a) != _constant_key(b))
                        for a, b in zip(v1, v2)
                    ):
                        same = False
                        break
                elif p_info.kind == inspect.Parameter.VAR_KEYWORD:
                    if v1 or v2:
                        same = False
                        break
                elif _is_tensor_arg(v1) or _is_tensor_arg(v2):
                    # Compare slot correspondence rather than coerced copy identity
                    if not (_is_tensor_arg(v1) and _is_tensor_arg(v2)):
                        same = False
                        break
                else:
                    if _constant_key(v1) != _constant_key(v2):
                        same = False
                        break
            if same:
                # Verify tensor slot order matches 0..N-1 in default_bound
                default_tensors = []
                for p_info in params:
                    dv = default_bound.arguments[p_info.name]
                    if p_info.kind == inspect.Parameter.VAR_POSITIONAL:
                        default_tensors.extend(x for x in dv if _is_tensor_arg(x))
                    elif p_info.kind != inspect.Parameter.VAR_KEYWORD and _is_tensor_arg(dv):
                        default_tensors.append(dv)
                if len(default_tensors) == len(tensor_tuple) and all(a is b for a, b in zip(default_tensors, tensor_tuple)):
                    return tensor_tuple, None

        pos_key = tuple(
            ("tensor", item[1]) if item[0] == "tensor" else ("const", item[2])
            for item in pos_template
        )
        kw_key = tuple(
            (item[0], "tensor", item[2]) if item[1] == "tensor" else (item[0], "const", item[3])
            for item in kw_template
        )
        return tensor_tuple, _CallSpec(tuple(pos_template), tuple(kw_template), (pos_key, kw_key))

    def _bind(self):
        root = self._root_owner or self
        if root is not self:
            return root._bind()
        if self._state is not None and self._plans and not self._dirty:
            return self
        named, modules = self._tree()
        if self._state is not None:
            if named != self._named:
                raise RuntimeError("parameter topology is fixed; create a new model/optimizer for changed parameters")
            for module in modules:
                if module._root_owner not in (None, self):
                    raise ValueError("a Module cannot belong to two model instances")
                object.__setattr__(module, "_root_owner", self)
            self._refresh_bound_buffers()
            return self
        if any(p._owner not in (None, self) for _, p in named):
            raise ValueError("a Parameter cannot belong to two model instances")
        if any(m._root_owner not in (None, self) for m in modules):
            raise ValueError("a Module cannot belong to two model instances")
        self._named = named
        self._state = tuple(p._data for _, p in named)
        for index, (_, parameter) in enumerate(named):
            parameter._owner, parameter._slot = self, index
            parameter._values = None
        for module in modules:
            object.__setattr__(module, "_root_owner", self)
        self._refresh_bound_buffers()
        return self

    def _plan_key(self, inputs, device=None, *, _call_spec: _CallSpec | None = None):
        from .amp import get_autocast_dtype, is_autocast_enabled

        target = inputs[0].device if device is None else device
        host_identity = None
        if target == "gpu":
            from infernux import compute
            host = (inputs[0]._data._host if isinstance(inputs[0], Tensor) and inputs[0].device == "gpu"
                    else compute._native_compute_host())
            host_identity = None if host is None else weakref.ref(host)
        base = (
            id(self),
            host_identity,
            tuple(
                (value.shape, value.device if device is None else device, value.requires_grad, resolve_dtype(value.dtype).name)
                for value in inputs
            ),
        )
        amp_enabled = bool(is_autocast_enabled(target))
        if not amp_enabled and _call_spec is None:
            return base
        return (*base, (amp_enabled, get_autocast_dtype().name), None if _call_spec is None else _call_spec.plan_key)

    def _prepared_plan(self, inputs, device=None, *, _call_spec: _CallSpec | None = None):
        root = self._root_owner or self
        return root._plans.get(self._plan_key(inputs, device, _call_spec=_call_spec))

    def _clear_plans(self):
        for plan in self._plans.values():
            plan.release_scratch()
            plan.entry._plan = None
        self._plans.clear()

    def named_parameters(self, prefix="", recurse=True, remove_duplicate=True):
        self._bind()
        if not recurse:
            items = [(n, p) for n, p in self._parameters.items() if p is not None]
            return iter(((prefix + "." if prefix else "") + n, p) for n, p in items)
        if remove_duplicate:
            named, _ = self._tree()
            return iter(((prefix + "." if prefix else "") + name, parameter) for name, parameter in named)

        def _walk_all():
            for mod_prefix, mod in self.named_modules(prefix=prefix, remove_duplicate=False):
                for name, param in mod._parameters.items():
                    if param is not None:
                        yield (mod_prefix + "." if mod_prefix else "") + name, param

        return _walk_all()

    def parameters(self, recurse=True):
        return (parameter for _, parameter in self.named_parameters(recurse=recurse))

    def named_buffers(self, prefix="", recurse=True, remove_duplicate=True):
        if not recurse:
            return iter(
                ((prefix + "." if prefix else "") + n, b)
                for n, b in self._buffers.items()
                if b is not None
            )
        if remove_duplicate:
            rows = self._buffer_tree(include_non_persistent=True)
            return iter(((prefix + "." if prefix else "") + full_name, buf) for full_name, _, _, buf in rows)

        def _walk_all_buffers():
            for mod_prefix, mod in self.named_modules(prefix=prefix, remove_duplicate=False):
                for name, buf in mod._buffers.items():
                    if buf is not None:
                        yield (mod_prefix + "." if mod_prefix else "") + name, buf

        return _walk_all_buffers()

    def buffers(self, recurse=True):
        return (buf for _, buf in self.named_buffers(recurse=recurse))

    def named_modules(self, memo=None, prefix: str = "", remove_duplicate: bool = True):
        if memo is None:
            memo = set()
        if self not in memo:
            if remove_duplicate:
                memo.add(self)
            yield prefix, self
            for name, module in self._modules.items():
                if module is None:
                    continue
                sub_prefix = prefix + ("." if prefix else "") + name
                yield from module.named_modules(memo, sub_prefix, remove_duplicate)

    def modules(self):
        for _, m in self.named_modules():
            yield m

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.parameters():
            if set_to_none:
                p._grad = None
            elif p._grad is not None:
                p._grad = F.zeros_like(p._grad)

    @property
    def parameter_version(self):
        return (self._root_owner or self)._parameter_version

    def _run_eager(self, *inputs, **kwargs):
        _, all_mods = self._tree()
        scope = _eager_modules.set(_eager_modules.get().union(map(id, all_mods)))
        try:
            return self.forward(*inputs, **kwargs)
        finally:
            _eager_modules.reset(scope)

    def _admit_module_in_capture(self, module):
        return module is self or module._root_owner is self

    def eager(self, *inputs, **kwargs):
        """Run forward once with concrete tensors and the eager autograd tape."""
        from infernux.compute import Buffer
        from ._plan import _capture

        if _capture.get() is not None:
            raise RuntimeError("Module.eager() cannot run inside a static capture")
        inputs = tuple(as_tensor(value) if isinstance(value, Buffer) else value for value in inputs)
        root = self._bind()
        with root._lock:
            return self._run_eager(*inputs, **kwargs)

    def __call__(self, *inputs, **kwargs):
        if id(self) in _eager_modules.get():
            return self.forward(*inputs, **kwargs)

        from ._plan import _capture

        capture = _capture.get()
        if capture is not None:
            if not capture.root._admit_module_in_capture(self):
                raise ValueError("forward called a Module outside the captured tree")
            return self.forward(*inputs, **kwargs)

        from infernux.compute import Buffer
        from .amp import get_autocast_dtype, is_autocast_enabled

        coerced_inputs = tuple(as_tensor(value) if isinstance(value, Buffer) else value for value in inputs)
        norm_inputs, call_spec = self._normalize_call_args(coerced_inputs, kwargs, convert_buffers=True)
        root = self._bind()

        if norm_inputs is None or any(not isinstance(x, Tensor) or isinstance(x, Parameter) for x in norm_inputs):
            if not coerced_inputs or any(not isinstance(x, Tensor) or isinstance(x, Parameter) for x in coerced_inputs):
                if not kwargs and not self._has_eager_submodules():
                    raise TypeError("model inputs must be nn.Tensor or Buffer values")
            return self._run_eager(*coerced_inputs, **kwargs)

        target_dev = norm_inputs[0].device
        allowed_input_dtypes = (
            ("float32", "float16", "bfloat16", "int32", "uint32", "int64")
            if target_dev == "gpu"
            else ("float32", "int32", "uint32", "int64")
        )
        unsupported_amp = (
            target_dev != "gpu"
            and is_autocast_enabled(target_dev)
            and get_autocast_dtype().name != "float32"
        ) or (
            target_dev == "gpu"
            and is_autocast_enabled("gpu")
            and get_autocast_dtype().name not in ("float32", "float16", "bfloat16")
        )

        # Use eager execution when the inputs, target device, or submodules require it.
        must_eager = (
            unsupported_amp
            or any(
                x.device != target_dev
                or x._dtype_desc.name not in allowed_input_dtypes
                or x.numel() == 0
                for x in norm_inputs
            )
            or self._has_eager_submodules(device=target_dev)
        )
        if must_eager:
            return self._run_eager(*coerced_inputs, **kwargs)

        with root._lock:
            plan = self._plan_for_call(norm_inputs, _call_spec=call_spec)
            self._plan = plan
            return plan.forward(norm_inputs)

    def _plan_for_call(self, inputs, *, _call_spec: _CallSpec | None = None):
        from ._plan import Plan

        root = self._root_owner
        if root._dirty:
            raise RuntimeError("model structure changed; call recompile() before execution")
        plan = self._prepared_plan(inputs, _call_spec=_call_spec)
        if plan is None:
            plan = Plan.capture(self, inputs, _call_spec=_call_spec)
            root._plans[plan.key] = plan
        return plan

    def forward(self, *inputs):
        from ._plan import _capture
        if _capture.get() is None and id(self) not in _eager_modules.get():
            return self(*inputs)
        raise NotImplementedError("define forward in your Module")

    def _capture_definition_with_constants(self, inputs, *, _call_spec: _CallSpec | None = None):
        from ._plan import _Capture, _Definition, _capture
        from ._grad import _enabled
        root = self._bind()
        capture = _Capture(root, inputs)
        token = _capture.set(capture)
        grad_token = _enabled.set(True)
        try:
            if _call_spec is None:
                output = self.forward(*capture.inputs)
            else:
                f_args, f_kwargs = _call_spec.bind_symbols(capture.inputs)
                output = self.forward(*f_args, **f_kwargs)
        finally:
            _enabled.reset(grad_token)
            _capture.reset(token)
        layers, result, inline_constants = capture.finish(output)
        root._bind()
        return _Definition.from_module(self, inputs, layers, result), inline_constants

    def _capture_definition(self, inputs, *, _call_spec: _CallSpec | None = None):
        definition, _ = self._capture_definition_with_constants(inputs, _call_spec=_call_spec)
        return definition

    def prepare(self, *example_inputs, **example_kwargs):
        """Cold fixed-shape forward preparation; no inference or scene work."""
        from ._plan import Plan
        norm_inputs, call_spec = self._normalize_call_args(example_inputs, example_kwargs, convert_buffers=False)
        root = self._bind()
        if norm_inputs is None or any(not isinstance(x, Tensor) or isinstance(x, Parameter) for x in norm_inputs):
            raise TypeError("prepare requires nn.Tensor examples")
        with root._lock:
            if root._dirty:
                raise RuntimeError("model structure changed; call recompile() before preparation")
            plan = self._prepared_plan(norm_inputs, _call_spec=call_spec)
            if plan is None:
                plan = Plan.capture(
                    self,
                    norm_inputs,
                    binding_precompiled=root._program_source is not None,
                    _call_spec=call_spec,
                )
            plan._warm_forward(norm_inputs)
            root._plans[plan.key] = plan
            self._plan = plan
        return self

    def prepare_work(self, *example_inputs, **example_kwargs):
        from infernux import compute

        norm_inputs, _ = self._normalize_call_args(example_inputs, example_kwargs, convert_buffers=False)
        if norm_inputs is None or any(not isinstance(x, Tensor) or x.device != "gpu" for x in norm_inputs):
            raise TypeError("prepare_work requires GPU Tensor examples")
        self.prepare(*example_inputs, **example_kwargs)
        if self._plan.random_layers:
            raise ValueError("stochastic models require nn.program execution; fixed GPU Work recipes have no invocation RNG state")
        with self._root_owner._lock:
            run = self._plan._bind_forward(norm_inputs, state=self._plan.root._state, retain_for_backward=False)
        operations = work = None
        try:
            operations = tuple((op.program, op.params) for op in run.cursor.operations)
            used = {id(value) for _, params in operations for value in params if isinstance(value, compute.Buffer)}
            private = tuple(value for value in run.values if id(value) in used)
            private_values = {id(value) for value in private}
            private_resources = {(value.description.resource_index, value.description.resource_generation)
                                 for value in private}
            if any(isinstance(value, compute.Buffer) and id(value) not in private_values
                   and (value.description.resource_index, value.description.resource_generation) in private_resources
                   for _, params in operations for value in params):
                raise ValueError("NN work private storage cannot share an allocation with model parameters")
            result = run.plan.result
            outputs = ({f"output{slot}": run.values[index] for slot, index in enumerate(result)}
                       if isinstance(result, tuple) else {"output": run.values[result]})
            work = compute.prepare_work(operations, private_buffers=private,
                inputs={("input" if len(norm_inputs) == 1 else f"input{index}"): run.values[index]
                        for index in range(len(norm_inputs)) if id(run.values[index]) in used}, outputs=outputs)
            with self._root_owner._lock:
                if not run._current():
                    raise RuntimeError("model changed during work preparation; prepare the current model again")
            return work
        finally:
            work = operations = None
            try:
                run.retire()
            finally:
                run = None

    def recompile(self):
        root = self._bind()
        with root._lock:
            root._clear_plans()
            root._dirty = False
        return self

    def train(self, mode=True):
        if type(mode) is not bool:
            raise TypeError("training mode must be bool")
        root = self._root_owner or self
        with root._lock:
            _, modules = self._tree()
            for module in modules:
                if module.training != mode:
                    object.__setattr__(module, "training", mode)
                    root._clear_plans()
        return self

    def eval(self):
        return self.train(False)

    def state_dict(self):
        """Snapshot all named parameters and persistent buffers into an OrderedDict."""
        root = self._bind()
        with root._lock:
            out = OrderedDict(
                (name, Tensor._from_buffer(p._data, p.shape, dtype_desc=p._dtype_desc, quant_spec=p._quant_spec))
                for name, p in self.named_parameters()
            )
            for buf_name, _, _, buf in self._buffer_tree(include_non_persistent=False):
                out[buf_name] = Tensor._from_buffer(
                    buf._data,
                    buf.shape,
                    dtype_desc=buf._dtype_desc,
                    strides=buf._strides,
                    storage_offset=buf._storage_offset,
                    quant_spec=buf._quant_spec,
                )
            return out

    def load_state_dict(self, state_dict: Mapping[str, Tensor], strict: bool = True, assign: bool = False):
        """Load parameters and persistent buffers; supports ``strict=False`` (LoRA/partial) & ``assign=True``."""
        root = self._bind()
        if root is not self:
            raise RuntimeError("load state_dict on the root Module")
        with root._lock:
            param_map = {name: (idx, param) for idx, (name, param) in enumerate(root._named)}
            buf_rows = self._buffer_tree(include_non_persistent=False)
            buf_map = {full_name: (owner_mod, attr_name, buf) for full_name, owner_mod, attr_name, buf in buf_rows}

            expected_keys = set(param_map) | set(buf_map)
            provided_keys = set(state_dict.keys())
            missing_keys = sorted(expected_keys - provided_keys)
            unexpected_keys = sorted(provided_keys - expected_keys)

            if strict and (missing_keys or unexpected_keys):
                parts = []
                if missing_keys:
                    parts.append(f"Missing key(s) in state_dict: {missing_keys}")
                if unexpected_keys:
                    parts.append(f"Unexpected key(s) in state_dict: {unexpected_keys}")
                raise RuntimeError("Error(s) in loading state_dict:\n\t" + "\n\t".join(parts))

            # Validate shapes and dtypes before applying any updates.
            matched_params = []
            for name in provided_keys & set(param_map):
                idx, parameter = param_map[name]
                value = state_dict[name]
                if not isinstance(value, Tensor) or value.shape != parameter.shape or value._dtype_desc != parameter._dtype_desc:
                    raise ValueError(f"state_dict shape/dtype mismatch for parameter {name!r}: expected {parameter.shape}/{parameter._dtype_desc}, got {getattr(value, 'shape', None)}/{getattr(value, '_dtype_desc', None)}")
                matched_params.append((idx, parameter, value))

            matched_bufs = []
            for name in provided_keys & set(buf_map):
                owner_mod, attr_name, cur_buf = buf_map[name]
                value = state_dict[name]
                if not isinstance(value, Tensor) or value.shape != cur_buf.shape:
                    raise ValueError(f"state_dict shape mismatch for buffer {name!r}: expected {cur_buf.shape}, got {getattr(value, 'shape', None)}")
                matched_bufs.append((owner_mod, attr_name, cur_buf, value))

            from . import _primitives as p
            candidates = list(root._state)
            storage = []
            created_views = []
            try:
                if matched_params:
                    if assign:
                        for idx, parameter, value in matched_params:
                            v_contig = value._contiguous_for_op()
                            if v_contig.device == parameter.device:
                                view = v_contig._data.view(readonly=True)
                            else:
                                copied = _copy_storage(v_contig._data, parameter.device)
                                storage.append(copied)
                                view = copied.view(readonly=True)
                            created_views.append(view)
                            candidates[idx] = view
                    else:
                        groups: dict[str, list[tuple[int, object]]] = {}
                        for idx, parameter, value in matched_params:
                            groups.setdefault(parameter.device, []).append((idx, value._contiguous_for_op()._data))
                        for device, values in groups.items():
                            copied = _copy_storage_batch((v for _, v in values), device)
                            storage.extend(copied)
                            for (idx, _), copied_buf in zip(values, copied, strict=True):
                                view = copied_buf.view(readonly=True)
                                created_views.append(view)
                                candidates[idx] = view

                for owner_mod, attr_name, cur_buf, value in matched_bufs:
                    new_buf = value.detach().to(device=cur_buf.device, dtype=cur_buf._dtype_desc) if not assign else value.to(device=cur_buf.device, dtype=cur_buf._dtype_desc)
                    owner_mod._buffers[attr_name] = new_buf
                    object.__setattr__(owner_mod, attr_name, new_buf)
                if matched_bufs:
                    root._refresh_bound_buffers()

                if matched_params:
                    root._state = tuple(candidates)
                    for _, parameter, value in matched_params:
                        parameter._quant_spec = value._quant_spec
                    root._parameter_version += 1
            except BaseException:
                p.retire(created_views)
                created_views.clear()
                raise
            finally:
                p.retire(storage, flush=False)

        return IncompatibleKeys(missing_keys, unexpected_keys)

    def to(self, device=None, *, dtype=None):
        """Move parameters AND registered buffers across devices (and optional floating dtype)."""
        if dtype is None and device is not None and not isinstance(device, str):
            dtype, device = device, None
        target_dev = device
        target_dt = None if dtype is None else resolve_dtype(dtype)
        _check_options(target_dt, target_dev)
        if target_dt is not None and not target_dt.is_floating_point:
            raise TypeError("Module.to requires a floating-point dtype")
        root = self._bind()
        if root is not self:
            raise RuntimeError("move the complete model root")
        with root._lock:
            optimizer = None if root._optimizer is None else root._optimizer()
            dtype_changed = target_dt is not None and any(
                parameter._dtype_desc != target_dt for _, parameter in root._named)
            if optimizer is not None:
                optimizer._require_idle()
                if dtype_changed:
                    raise ValueError("convert model dtype before creating a static optimizer")
                if (target_dev is not None and optimizer._root is None
                        and any(value.device != target_dev for value in root._state)):
                    raise ValueError("move models to their target device before creating a multi-model optimizer")
            if root._program_source is not None:
                if dtype_changed:
                    raise ValueError("a precompiled model requires its original parameter dtype")
                if target_dev is not None:
                    root._program_source.require_device(target_dev)
            if dtype_changed:
                # Build all replacements first so failed casts leave the model intact.
                from . import _primitives as p
                candidates, converted, gradients, buffers = [], [], [], []
                published = False
                try:
                    for _, parameter in root._named:
                        value = parameter.detach().to(
                            device=parameter.device if target_dev is None else target_dev, dtype=target_dt)
                        converted.append(value)
                        candidates.append(value._data.view(readonly=True))
                        gradients.append(None if parameter.grad is None else parameter.grad.detach().to(
                            device=value.device, dtype=target_dt))
                    for _, owner_mod, attr_name, buf in self._buffer_tree(include_non_persistent=True):
                        buffers.append((owner_mod, attr_name, buf.to(
                            device=buf.device if target_dev is None else target_dev,
                            dtype=target_dt if buf._dtype_desc.is_floating_point else None)))
                    root._clear_plans()
                    root._state = tuple(candidates)
                    published = True
                    root._parameter_version += 1
                    for (_, parameter), value, gradient in zip(root._named, converted, gradients, strict=True):
                        parameter._dtype_desc, parameter._quant_spec = value._dtype_desc, value._quant_spec
                        parameter._grad = gradient
                    for owner_mod, attr_name, value in buffers:
                        owner_mod._buffers[attr_name] = value
                        object.__setattr__(owner_mod, attr_name, value)
                    root._refresh_bound_buffers()
                except BaseException:
                    if not published:
                        p.retire(candidates, flush=False)
                    raise
                return self
            # Move the registered buffers along with the parameters.
            for _, owner_mod, attr_name, buf in self._buffer_tree(include_non_persistent=True):
                new_dt = dtype if (dtype is not None and buf._dtype_desc.is_floating_point) else None
                moved_buf = buf.to(device=buf.device if target_dev is None else target_dev, dtype=new_dt)
                owner_mod._buffers[attr_name] = moved_buf
                object.__setattr__(owner_mod, attr_name, moved_buf)
            self._refresh_bound_buffers()

            if target_dev is None:
                return self

            if not root._state:
                if root._parameterless_device != target_dev and any(plan.device != target_dev for plan in root._plans.values()):
                    root._clear_plans()
                root._parameterless_device = target_dev
                return self
            if all(value.device == target_dev for value in root._state):
                return self
            from . import _primitives as p
            candidates, gradients, storage, moved = [], [], (), None
            try:
                storage = _copy_storage_batch(root._state, target_dev)
                candidates.extend(value.view(readonly=True) for value in storage)
                present = [parameter.grad for _, parameter in root._named if parameter.grad is not None]
                moved = iter(_to_device_batch(present, target_dev))
                gradients = [None if parameter.grad is None else next(moved) for _, parameter in root._named]
                optimizer_state = None if optimizer is None else optimizer._copy_state(target_dev)
                root._state = tuple(candidates)
                for (_, parameter), gradient in zip(root._named, gradients):
                    parameter._grad = gradient
                root._clear_plans()
                if optimizer is not None:
                    optimizer._state = optimizer_state
                    optimizer._clear_programs()
            except BaseException:
                p.retire(candidates)
                candidates.clear()
                gradients.clear()
                raise
            finally:
                p.retire(storage, flush=False)
                moved = None
        return self

    def cpu(self):
        return self.to("cpu")


# Core Layers (Linear, Convolutions, Pooling, Activations, Norms, Containers)


class Linear(Module):
    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None):
        super().__init__()
        from ._tensor import _check_float_options
        _check_float_options(dtype, device)
        if any(type(v) is not int or v <= 0 for v in (in_features, out_features)) or type(bias) is not bool:
            raise ValueError("Linear requires positive integer widths and a bool bias")
        self.in_features, self.out_features = in_features, out_features
        bound = 1.0 / np.sqrt(in_features)
        from ._random import _uniform
        self.weight = _uniform((out_features, in_features), -bound, bound, device or "cpu", parameter=True, dtype=dtype)
        self.bias = _uniform((out_features,), -bound, bound, device or "cpu", parameter=True, dtype=dtype) if bias else None

    def forward(self, x):
        from ._plan import _capture
        cap = _capture.get()
        if cap is not None:
            return cap.linear(self, x)
        return F.linear(x, self.weight, self.bias)


class Conv1d(Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size, stride=1, padding=0, dilation=1, groups: int = 1, bias: bool = True, device=None, dtype=None):
        super().__init__()
        self.in_channels, self.out_channels, self.groups = int(in_channels), int(out_channels), int(groups)
        self.kernel_size = _ntuple(kernel_size, 1, "kernel_size")
        self.stride = _ntuple(stride, 1, "stride")
        self.dilation = _ntuple(dilation, 1, "dilation")
        self.padding = padding if isinstance(padding, str) else _ntuple(padding, 1, "padding", minimum=0)
        shape = (self.out_channels, self.in_channels // self.groups, *self.kernel_size)
        bound = 1.0 / math.sqrt(math.prod(shape[1:]))
        from ._random import _uniform
        self.weight = _uniform(shape, -bound, bound, device or "cpu", parameter=True, dtype=dtype)
        self.bias = _uniform((self.out_channels,), -bound, bound, device or "cpu", parameter=True, dtype=dtype) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        from ._plan import _Layer, _capture
        cap = _capture.get()
        if cap is not None:
            x4 = F.unsqueeze(x, 2)  # (B, C, 1, L)
            kw = self.kernel_size[0]
            sw = self.stride[0]
            dw = self.dilation[0]
            if self.padding == "same":
                if sw != 1:
                    raise ValueError("padding='same' requires unit stride")
                pw = (kw - 1) * dw
                left, right = pw // 2, pw - pw // 2
            elif self.padding == "valid":
                left = right = 0
            else:
                left = right = self.padding[0]
            ow = (x4.shape[3] + left + right - (kw - 1) * dw - 1) // sw + 1
            if left or right:
                x4 = cap._append((x4,), _Layer("pad2d", x4.shape, (x4.shape[0], x4.shape[1], 1, x4.shape[3] + left + right), options=(left, right, 0, 0)))
            x_pad = F.squeeze(x4, 2)  # (B, C, L_pad)
            B = x_pad.shape[0]
            w_sym = cap.materialize(self.weight)  # (Cout, Cin_g, kw)
            if self.groups == 1:
                win_parts = [x_pad[:, :, k * dw : k * dw + ow * sw : sw] for k in range(kw)]
                cols_ck = F.reshape(F.stack(win_parts, dim=2), (B, self.in_channels * kw, ow))
                cols_t = F.transpose(cols_ck, 1, 2)  # (B, ow, Cin * kw)
                w_2d = F.transpose(F.reshape(w_sym, (self.out_channels, self.in_channels * kw)), 0, 1)
                y_t = cap.matmul(cols_t, w_2d)  # (B, ow, Cout)
                y = F.transpose(y_t, 1, 2)
            else:
                cin_g = self.in_channels // self.groups
                cout_g = self.out_channels // self.groups
                win_parts = [x_pad[:, :, k * dw : k * dw + ow * sw : sw] for k in range(kw)]
                cols_g = F.reshape(F.stack(win_parts, dim=2), (B, self.groups, cin_g * kw, ow))
                cols_gt = F.transpose(cols_g, 2, 3)  # (B, G, ow, cin_g * kw)
                w_g = F.transpose(F.reshape(w_sym, (1, self.groups, cout_g, cin_g * kw)), 2, 3)
                y_gt = cap.matmul(cols_gt, w_g)  # (B, G, ow, cout_g)
                y = F.reshape(F.transpose(y_gt, 2, 3), (B, self.out_channels, ow))
            if self.bias is not None:
                y = y + F.reshape(cap.materialize(self.bias), (1, self.out_channels, 1))
            return y
        return F.conv1d(x, self.weight, self.bias, stride=self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups)


class Conv2d(Module):
    _static_parameter_dtypes = frozenset(("float32",))

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 dilation=1, groups=1, bias=True, padding_mode="zeros", device=None, dtype=None):
        super().__init__()
        from ._tensor import _check_float_options
        _check_float_options(dtype, device)
        if (any(type(v) is not int or v <= 0 for v in (in_channels, out_channels, groups))
                or in_channels % groups or out_channels % groups or type(bias) is not bool):
            raise ValueError("Conv2d channels must divide its positive group count")
        if padding_mode != "zeros":
            raise NotImplementedError("Conv2d currently supports zero padding")
        self.in_channels, self.out_channels, self.groups = in_channels, out_channels, groups
        self.kernel_size, self.stride, self.dilation = _pair(kernel_size, "kernel_size"), _pair(stride, "stride"), _pair(dilation, "dilation")
        if isinstance(padding, str):
            if padding not in ("same", "valid"):
                raise ValueError("padding must be a pair, 'same' or 'valid'")
            self.padding = padding
        else:
            self.padding = _pair(padding, "padding", minimum=0)
        shape = out_channels, in_channels // groups, *self.kernel_size
        bound = 1.0 / np.sqrt(np.prod(shape[1:]))
        from ._random import _uniform
        self.weight = _uniform(shape, -bound, bound, device or "cpu", parameter=True, dtype=dtype)
        self.bias = _uniform((out_channels,), -bound, bound, device or "cpu", parameter=True, dtype=dtype) if bias else None

    def forward(self, x):
        from ._plan import _capture
        cap = _capture.get()
        if cap is not None:
            return cap.conv2d(self, x)
        return F.conv2d(x, self.weight, self.bias, stride=self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups)


class Conv3d(Module):
    _static_parameter_dtypes = frozenset(("float32",))

    def __init__(self, in_channels: int, out_channels: int, kernel_size, stride=1, padding=0, dilation=1, groups: int = 1, bias: bool = True, device=None, dtype=None):
        super().__init__()
        self.in_channels, self.out_channels, self.groups = int(in_channels), int(out_channels), int(groups)
        self.kernel_size = _ntuple(kernel_size, 3, "kernel_size")
        self.stride = _ntuple(stride, 3, "stride")
        self.dilation = _ntuple(dilation, 3, "dilation")
        self.padding = padding if isinstance(padding, str) else _ntuple(padding, 3, "padding", minimum=0)
        shape = (self.out_channels, self.in_channels // self.groups, *self.kernel_size)
        bound = 1.0 / math.sqrt(math.prod(shape[1:]))
        from ._random import _uniform
        self.weight = _uniform(shape, -bound, bound, device or "cpu", parameter=True, dtype=dtype)
        self.bias = _uniform((self.out_channels,), -bound, bound, device or "cpu", parameter=True, dtype=dtype) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        from ._plan import _capture
        cap = _capture.get()
        if cap is not None:
            return cap.conv3d(self, x)
        return F.conv3d(x, self.weight, self.bias, stride=self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups)


class ConvTranspose1d(Module):
    _prefers_eager = True

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        padding=0,
        output_padding=0,
        groups: int = 1,
        bias: bool = True,
        dilation=1,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.in_channels, self.out_channels, self.groups = int(in_channels), int(out_channels), int(groups)
        self.kernel_size = _ntuple(kernel_size, 1, "kernel_size")
        self.stride = _ntuple(stride, 1, "stride")
        self.padding = _ntuple(padding, 1, "padding", minimum=0)
        self.output_padding = _ntuple(output_padding, 1, "output_padding", minimum=0)
        self.dilation = _ntuple(dilation, 1, "dilation")
        shape = (self.in_channels, self.out_channels // self.groups, *self.kernel_size)
        bound = 1.0 / math.sqrt(math.prod(shape[1:]))
        from ._random import _uniform

        self.weight = _uniform(shape, -bound, bound, device or "cpu", parameter=True, dtype=dtype)
        self.bias = _uniform((self.out_channels,), -bound, bound, device or "cpu", parameter=True, dtype=dtype) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        return F.conv_transpose1d(
            x,
            self.weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            output_padding=self.output_padding,
            groups=self.groups,
            dilation=self.dilation,
        )


class ConvTranspose2d(Module):
    _static_parameter_dtypes = frozenset(("float32",))

    def __init__(self, in_channels: int, out_channels: int, kernel_size, stride=1, padding=0, output_padding=0, groups: int = 1, bias: bool = True, dilation=1, device=None, dtype=None):
        super().__init__()
        self.in_channels, self.out_channels, self.groups = int(in_channels), int(out_channels), int(groups)
        self.kernel_size = _pair(kernel_size, "kernel_size")
        self.stride = _pair(stride, "stride")
        self.padding = _pair(padding, "padding", minimum=0)
        self.output_padding = _pair(output_padding, "output_padding", minimum=0)
        self.dilation = _pair(dilation, "dilation")
        shape = (self.in_channels, self.out_channels // self.groups, *self.kernel_size)
        bound = 1.0 / math.sqrt(math.prod(shape[1:]))
        from ._random import _uniform
        self.weight = _uniform(shape, -bound, bound, device or "cpu", parameter=True, dtype=dtype)
        self.bias = _uniform((self.out_channels,), -bound, bound, device or "cpu", parameter=True, dtype=dtype) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        from ._plan import _capture
        cap = _capture.get()
        if cap is not None:
            return cap.conv_transpose2d(self, x)
        return F.conv_transpose2d(
            x,
            self.weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            output_padding=self.output_padding,
            groups=self.groups,
            dilation=self.dilation,
        )


class ConvTranspose3d(Module):
    _prefers_eager = True

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        padding=0,
        output_padding=0,
        groups: int = 1,
        bias: bool = True,
        dilation=1,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.in_channels, self.out_channels, self.groups = int(in_channels), int(out_channels), int(groups)
        self.kernel_size = _ntuple(kernel_size, 3, "kernel_size")
        self.stride = _ntuple(stride, 3, "stride")
        self.padding = _ntuple(padding, 3, "padding", minimum=0)
        self.output_padding = _ntuple(output_padding, 3, "output_padding", minimum=0)
        self.dilation = _ntuple(dilation, 3, "dilation")
        shape = (self.in_channels, self.out_channels // self.groups, *self.kernel_size)
        bound = 1.0 / math.sqrt(math.prod(shape[1:]))
        from ._random import _uniform

        self.weight = _uniform(shape, -bound, bound, device or "cpu", parameter=True, dtype=dtype)
        self.bias = _uniform((self.out_channels,), -bound, bound, device or "cpu", parameter=True, dtype=dtype) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        return F.conv_transpose3d(
            x,
            self.weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            output_padding=self.output_padding,
            groups=self.groups,
            dilation=self.dilation,
        )


class PixelShuffle(Module):
    def __init__(self, upscale_factor):
        super().__init__()
        if type(upscale_factor) is not int or upscale_factor <= 0:
            raise ValueError("upscale_factor must be a positive integer")
        self.upscale_factor = upscale_factor

    def forward(self, x):
        from ._plan import _capture
        cap = _capture.get()
        if cap is not None:
            return cap.pixel_shuffle(x, self.upscale_factor)
        r = self.upscale_factor
        B, C, H, W = x.shape
        x_r = F.reshape(x, (B, C // (r * r), r, r, H, W))
        x_p = F.permute(x_r, (0, 1, 4, 2, 5, 3))
        return F.reshape(x_p, (B, C // (r * r), H * r, W * r))


class MaxPool2d(Module):
    def __init__(self, kernel_size, stride=None, padding=0):
        super().__init__()
        self.kernel_size, self.stride, self.padding = kernel_size, stride, padding

    def forward(self, x: Tensor) -> Tensor:
        return F.max_pool2d(x, self.kernel_size, stride=self.stride, padding=self.padding)


class AvgPool2d(Module):
    def __init__(self, kernel_size, stride=None, padding=0):
        super().__init__()
        self.kernel_size, self.stride, self.padding = kernel_size, stride, padding

    def forward(self, x: Tensor) -> Tensor:
        return F.avg_pool2d(x, self.kernel_size, stride=self.stride, padding=self.padding)


class AdaptiveAvgPool2d(Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x: Tensor) -> Tensor:
        return F.adaptive_avg_pool2d(x, self.output_size)


class _Activation(Module):
    def forward(self, x):
        from ._plan import _capture
        cap = _capture.get()
        if cap is not None:
            return cap.unary(self._kind, x, getattr(self, "dim", None), options=getattr(self, "options", ()))
        return F._activation(x, self._kind, getattr(self, "dim", None))


class _FunctionalUnary(_Activation):
    def __init__(self, kind, dim=None, *, options=()):
        super().__init__()
        self._kind, self.dim = kind, dim
        self.options = options


class _FunctionalBinary(Module):
    def __init__(self, kind):
        super().__init__()
        self._kind = kind

    def forward(self, left, right):
        return left.capture.binary(self._kind, left, right)


class Sigmoid(_Activation):
    _kind = "sigmoid"


class SlangUnary(_Activation):
    """Apply a pure Slang scalar function to a float32 GPU tensor."""

    _kind = "slang_unary"

    def __init__(self, source, *, entry_point="forward", libraries=None):
        from ._primitives import scalar_slang_definition
        from infernux import compute

        super().__init__()
        modules = ()
        if isinstance(source, compute._LibraryReference):
            if libraries is not None:
                raise TypeError("ShaderLib imports are declared by the referenced library")
            from infernux._compiler.slang import scalar_library_definition

            source, modules = scalar_library_definition(source, entry_point)
        elif libraries:
            from infernux._compiler.kernel_contract import slang_asset_path
            from infernux._compiler.slang import read_slang_libraries

            modules = read_slang_libraries((name, slang_asset_path(path)) for name, path in libraries.items())
        self.options = scalar_slang_definition(entry_point, source, modules)


class Tanh(_Activation):
    _kind = "tanh"


class ReLU(_Activation):
    _kind = "relu"

    def __init__(self, inplace=False):
        super().__init__()
        if inplace:
            raise NotImplementedError("static activations produce a new value; inplace=True is unsupported")


class SiLU(ReLU):
    _kind = "silu"


class GELU(_Activation):
    _kind = "gelu"

    def __init__(self, approximate: str = "none"):
        super().__init__()
        if approximate not in ("none", "tanh"):
            raise ValueError("gelu approximate must be 'none' or 'tanh'")
        self.approximate = approximate
        self.options = (1.0,) if approximate == "tanh" else ()

    def forward(self, x):
        from ._plan import _capture

        cap = _capture.get()
        if cap is not None:
            return cap.unary("gelu", x, options=self.options)
        return F.gelu(x, approximate=self.approximate)


class ELU(ReLU):
    _kind = "elu"

    def __init__(self, alpha=1.0, inplace=False):
        super().__init__(inplace)
        self.alpha = alpha

    def forward(self, x):
        from ._plan import _capture
        cap = _capture.get()
        if cap is not None:
            return cap.unary(self._kind, x, options=(self.alpha,))
        if x.device == "gpu":
            from ._gpu_ops import gpu_pointwise_binary, gpu_pointwise_unary
            from ._autograd_tape import attach_grad_fn

            out = gpu_pointwise_unary(x, 14, float(self.alpha), 0.0)
            pos = gpu_pointwise_binary(x, Tensor.zeros((1,), dtype=x._dtype_desc, device="gpu"), 10, out_dtype=x._dtype_desc)
            neg_d = gpu_pointwise_unary(x, 3) * float(self.alpha)
            deriv = pos + (1.0 - pos) * neg_d
            return attach_grad_fn(out, (x,), lambda g: (g * deriv,), name="elu")
        arr = x.numpy().astype(np.float32)
        y = np.where(arr > 0.0, arr, self.alpha * (np.exp(arr) - 1.0))
        out = Tensor(y, dtype=x._dtype_desc, device="cpu")
        from ._autograd_tape import attach_grad_fn
        deriv = Tensor(np.where(arr > 0.0, 1.0, self.alpha * np.exp(arr)).astype(np.float32), dtype=x._dtype_desc, device="cpu")
        return attach_grad_fn(out, (x,), lambda g: (g * deriv,), name="elu")


class SwiGLU(Module):
    """Gated linear unit ``silu(W_gate x) * (W_up x) -> W_down``."""

    def __init__(self, in_features: int, hidden_features: int, out_features: int | None = None, bias: bool = False, device=None):
        super().__init__()
        out_f = in_features if out_features is None else int(out_features)
        self.w_gate = Linear(in_features, hidden_features, bias=bias, device=device)
        self.w_up = Linear(in_features, hidden_features, bias=bias, device=device)
        self.w_down = Linear(hidden_features, out_f, bias=bias, device=device)

    def forward(self, x: Tensor) -> Tensor:
        return self.w_down(F.swiglu(self.w_up(x), self.w_gate(x)))


class Dropout(Module):
    def __init__(self, p: float = 0.5, inplace: bool = False):
        super().__init__()
        if not (0.0 <= p <= 1.0):
            raise ValueError("Dropout probability must be in [0, 1]")
        self.p = float(p)

    def forward(self, x: Tensor) -> Tensor:
        return F.dropout(x, p=self.p, training=self.training)


class Softmax(_Activation):
    _kind = "softmax"

    def __init__(self, dim=None):
        super().__init__()
        self.dim = dim


class LogSoftmax(Softmax):
    _kind = "log_softmax"


# Normalization, Embedding, Attention, Sequence & Recurrent Modules


class RMSNorm(Module):
    def __init__(self, normalized_shape: int | tuple[int, ...], eps: float = 1e-6, elementwise_affine: bool = True, device=None):
        super().__init__()
        self.normalized_shape = (int(normalized_shape),) if isinstance(normalized_shape, int) else tuple(int(d) for d in normalized_shape)
        self.eps = float(eps)
        self.weight = Parameter(Tensor.ones(self.normalized_shape, device=device or "cpu")) if elementwise_affine else None

    def forward(self, x: Tensor) -> Tensor:
        return F.rms_norm(x, self.normalized_shape, self.weight, eps=self.eps)


class LayerNorm(Module):
    def __init__(self, normalized_shape: int | tuple[int, ...], eps: float = 1e-5, elementwise_affine: bool = True, bias: bool = True, device=None):
        super().__init__()
        self.normalized_shape = (int(normalized_shape),) if isinstance(normalized_shape, int) else tuple(int(d) for d in normalized_shape)
        self.eps = float(eps)
        dev = device or "cpu"
        self.weight = Parameter(Tensor.ones(self.normalized_shape, device=dev)) if elementwise_affine else None
        self.bias = Parameter(Tensor.zeros(self.normalized_shape, device=dev)) if (elementwise_affine and bias) else None

    def forward(self, x: Tensor) -> Tensor:
        return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, eps=self.eps)


class GroupNorm(Module):
    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5, affine: bool = True, device=None):
        super().__init__()
        if num_channels % num_groups != 0:
            raise ValueError("num_channels must be divisible by num_groups")
        self.num_groups, self.num_channels, self.eps = int(num_groups), int(num_channels), float(eps)
        dev = device or "cpu"
        self.weight = Parameter(Tensor.ones((num_channels,), device=dev)) if affine else None
        self.bias = Parameter(Tensor.zeros((num_channels,), device=dev)) if affine else None

    def forward(self, x: Tensor) -> Tensor:
        return F.group_norm(x, self.num_groups, self.weight, self.bias, eps=self.eps)


class BatchNorm2d(Module):
    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1, affine: bool = True, track_running_stats: bool = True, device=None):
        super().__init__()
        self.num_features, self.eps, self.momentum = int(num_features), float(eps), float(momentum)
        self.track_running_stats = bool(track_running_stats)
        dev = device or "cpu"
        self.weight = Parameter(Tensor.ones((num_features,), device=dev)) if affine else None
        self.bias = Parameter(Tensor.zeros((num_features,), device=dev)) if affine else None
        if track_running_stats:
            self.register_buffer("running_mean", Tensor.zeros((num_features,), device=dev))
            self.register_buffer("running_var", Tensor.ones((num_features,), device=dev))
        else:
            self.register_buffer("running_mean", None)
            self.register_buffer("running_var", None)

    def forward(self, x: Tensor) -> Tensor:
        return F.batch_norm(
            x,
            self.running_mean,
            self.running_var,
            self.weight,
            self.bias,
            training=self.training,
            momentum=self.momentum,
            eps=self.eps,
        )

    def _requires_eager(self, device: str | None) -> bool:
        # Training updates both registered running statistics in place.
        return super()._requires_eager(device) or (
            self.training and self.running_mean is not None and self.running_var is not None
        )


class Embedding(Module):
    _static_parameter_dtypes = frozenset(("float32",))

    def __init__(self, num_embeddings: int, embedding_dim: int, padding_idx: int | None = None, device=None):
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.padding_idx = padding_idx
        from ._random import _uniform
        w = _uniform((self.num_embeddings, self.embedding_dim), -0.02, 0.02, device or "cpu", parameter=False)
        if padding_idx is not None:
            pad_row = int(padding_idx) % self.num_embeddings
            if w.device == "gpu":
                row_view = w[pad_row].as_buffer(writable=True)
                try:
                    row_view.zero()
                finally:
                    row_view._close(flush=False)
            else:
                w._writable_cpu_numpy()[pad_row] = 0.0
        self.weight = Parameter(w)

    def forward(self, indices: Tensor) -> Tensor:
        return F.embedding(indices, self.weight, padding_idx=self.padding_idx)

    def _requires_eager(self, device: str | None) -> bool:
        # The CPU eager kernel scatters by token. The static CPU kernel gathers
        # each weight gradient, which is only economical for small tables.
        return super()._requires_eager(device) or (
            (device or self.weight.device) == "cpu" and self.weight.shape[0] > 2048
        )


class RoPE(Module):
    """1D / 2D / 3D Rotary Position Embedding module storing precomputed ``cos`` / ``sin`` buffers."""

    def __init__(self, head_dim: int, max_shape: int | tuple[int, ...] = 2048, *, base: float = 10000.0, device: str = "cpu"):
        super().__init__()
        from .attention import build_rope_cache
        self.head_dim = int(head_dim)
        self.base = float(base)
        cos_t, sin_t = build_rope_cache(max_shape, head_dim, base=base, device=device)
        self.register_buffer("cos_cached", cos_t, persistent=False)
        self.register_buffer("sin_cached", sin_t, persistent=False)

    def forward(self, x: Tensor, start_pos: int = 0) -> Tensor:
        from ._plan import _capture
        seq_len = x.shape[-2]
        cap = _capture.get()
        if cap is not None:
            cos_slice = cap.materialize(self.cos_cached)[start_pos : start_pos + seq_len]
            sin_slice = cap.materialize(self.sin_cached)[start_pos : start_pos + seq_len]
            return F.apply_rotary_pos_emb(x, cos_slice, sin_slice)
        cos_slice = self.cos_cached[start_pos : start_pos + seq_len]
        sin_slice = self.sin_cached[start_pos : start_pos + seq_len]
        return F.apply_rotary_pos_emb(x, cos_slice, sin_slice)


class MultiheadAttention(Module):
    """Multi-Head and Grouped-Query Attention (MHA / GQA / MQA)."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_kv_heads: int | None = None,
        dropout: float = 0.0,
        bias: bool = True,
        is_causal: bool = False,
        device=None,
    ):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        kv_h = num_heads if num_kv_heads is None else int(num_kv_heads)
        if num_heads % kv_h != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.num_kv_heads = kv_h
        self.head_dim = embed_dim // num_heads
        self.dropout = float(dropout)
        self.is_causal = bool(is_causal)

        self.q_proj = Linear(embed_dim, embed_dim, bias=bias, device=device)
        self.k_proj = Linear(embed_dim, kv_h * self.head_dim, bias=bias, device=device)
        self.v_proj = Linear(embed_dim, kv_h * self.head_dim, bias=bias, device=device)
        self.out_proj = Linear(embed_dim, embed_dim, bias=bias, device=device)

    def forward(
        self,
        query: Tensor,
        key: Tensor | None = None,
        value: Tensor | None = None,
        *,
        attn_mask: Tensor | None = None,
        is_causal: bool | None = None,
    ) -> Tensor:
        k_in = query if key is None else key
        v_in = k_in if value is None else value
        B, Lq, _ = query.shape
        Lk = k_in.shape[1]

        q = F.permute(F.reshape(self.q_proj(query), (B, Lq, self.num_heads, self.head_dim)), (0, 2, 1, 3))
        k = F.permute(F.reshape(self.k_proj(k_in), (B, Lk, self.num_kv_heads, self.head_dim)), (0, 2, 1, 3))
        v = F.permute(F.reshape(self.v_proj(v_in), (B, Lk, self.num_kv_heads, self.head_dim)), (0, 2, 1, 3))

        causal_flag = self.is_causal if is_causal is None else bool(is_causal)
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=causal_flag,
            enable_gqa=(self.num_heads != self.num_kv_heads),
        )
        merged = F.reshape(F.permute(attn_out, (0, 2, 1, 3)), (B, Lq, self.embed_dim))
        return self.out_proj(merged)


class GRU(Module):
    """Multi-layer Gated Recurrent Unit supporting ``batch_first=True|False``."""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1, bias: bool = True, batch_first: bool = True, device=None):
        super().__init__()
        # The fixed graph has no recurrent loop. Unrolling timesteps into a
        # fixed graph makes compilation grow with sequence length.
        self._prefers_eager = True
        self.input_size, self.hidden_size, self.num_layers = int(input_size), int(hidden_size), int(num_layers)
        self.batch_first = bool(batch_first)
        for layer_idx in range(num_layers):
            in_d = input_size if layer_idx == 0 else hidden_size
            setattr(self, f"ih_l{layer_idx}", Linear(in_d, 3 * hidden_size, bias=bias, device=device))
            setattr(self, f"hh_l{layer_idx}", Linear(hidden_size, 3 * hidden_size, bias=bias, device=device))

    def forward(self, x: Tensor, h0: Tensor | None = None) -> tuple[Tensor, Tensor]:
        from ._plan import _Symbol
        if isinstance(x, _Symbol):
            raise NotImplementedError("Compiling a GRU requires recurrent loop support")
        seq = F.transpose(x, 0, 1) if self.batch_first else x
        T, B, _ = seq.shape
        H = self.hidden_size
        if h0 is None:
            h_layers = [Tensor.zeros((B, H), dtype=x._dtype_desc, device=x.device) for _ in range(self.num_layers)]
        else:
            h_layers = [h0[i] for i in range(self.num_layers)]

        final_h = []
        for l_idx in range(self.num_layers):
            ih_proj: Linear = getattr(self, f"ih_l{l_idx}")
            hh_proj: Linear = getattr(self, f"hh_l{l_idx}")
            inputs = ih_proj(seq)
            h_t = h_layers[l_idx]
            next_seq = []
            for t in range(T):
                gi = inputs[t]
                gh = hh_proj(h_t)
                r = F.sigmoid(gi[:, :H] + gh[:, :H])
                z = F.sigmoid(gi[:, H : 2 * H] + gh[:, H : 2 * H])
                n = F.tanh(gi[:, 2 * H :] + r * gh[:, 2 * H :])
                h_t = (1.0 - z) * n + z * h_t
                next_seq.append(h_t)
            seq = F.stack(next_seq, dim=0)
            final_h.append(h_t)

        out_seq = F.transpose(seq, 0, 1) if self.batch_first else seq
        return out_seq, F.stack(final_h, dim=0)


class LSTM(Module):
    """Multi-layer Long Short-Term Memory supporting ``batch_first=True|False``."""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1, bias: bool = True, batch_first: bool = True, device=None):
        super().__init__()
        self._prefers_eager = True
        self.input_size, self.hidden_size, self.num_layers = int(input_size), int(hidden_size), int(num_layers)
        self.batch_first = bool(batch_first)
        for layer_idx in range(num_layers):
            in_d = input_size if layer_idx == 0 else hidden_size
            setattr(self, f"ih_l{layer_idx}", Linear(in_d, 4 * hidden_size, bias=bias, device=device))
            setattr(self, f"hh_l{layer_idx}", Linear(hidden_size, 4 * hidden_size, bias=bias, device=device))

    def forward(self, x: Tensor, hx: tuple[Tensor, Tensor] | None = None) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        from ._plan import _Symbol
        if isinstance(x, _Symbol):
            raise NotImplementedError("Compiling an LSTM requires recurrent loop support")
        seq = F.transpose(x, 0, 1) if self.batch_first else x
        T, B, _ = seq.shape
        H = self.hidden_size
        if hx is None:
            h_layers = [Tensor.zeros((B, H), dtype=x._dtype_desc, device=x.device) for _ in range(self.num_layers)]
            c_layers = [Tensor.zeros((B, H), dtype=x._dtype_desc, device=x.device) for _ in range(self.num_layers)]
        else:
            h_layers = [hx[0][i] for i in range(self.num_layers)]
            c_layers = [hx[1][i] for i in range(self.num_layers)]

        final_h, final_c = [], []
        for l_idx in range(self.num_layers):
            ih_proj: Linear = getattr(self, f"ih_l{l_idx}")
            hh_proj: Linear = getattr(self, f"hh_l{l_idx}")
            inputs = ih_proj(seq)
            h_t, c_t = h_layers[l_idx], c_layers[l_idx]
            next_seq = []
            for t in range(T):
                gates = inputs[t] + hh_proj(h_t)
                i_g = F.sigmoid(gates[:, :H])
                f_g = F.sigmoid(gates[:, H : 2 * H])
                g_g = F.tanh(gates[:, 2 * H : 3 * H])
                o_g = F.sigmoid(gates[:, 3 * H :])
                c_t = f_g * c_t + i_g * g_g
                h_t = o_g * F.tanh(c_t)
                next_seq.append(h_t)
            seq = F.stack(next_seq, dim=0)
            final_h.append(h_t)
            final_c.append(c_t)

        out_seq = F.transpose(seq, 0, 1) if self.batch_first else seq
        return out_seq, (F.stack(final_h, dim=0), F.stack(final_c, dim=0))


# Structural Containers (Sequential, ModuleList, ModuleDict, ParameterList)


class _TensorOperation(Module):
    def __init__(self, operation, *args, **kwargs):
        super().__init__()
        self._operation, self._args, self._kwargs = operation, args, kwargs

    def forward(self, x):
        return getattr(x, self._operation)(*self._args, **self._kwargs)


class Flatten(Module):
    def __init__(self, start_dim=1, end_dim=-1):
        super().__init__()
        self.start_dim, self.end_dim = start_dim, end_dim

    def forward(self, x):
        return x.flatten(self.start_dim, self.end_dim)


class Sequential(Module):
    def __init__(self, *args):
        super().__init__()
        items = args[0].items() if len(args) == 1 and isinstance(args[0], OrderedDict) else enumerate(args)
        for name, module in items:
            name = str(name)
            if not isinstance(module, Module) or not name or "." in name or hasattr(self, name):
                raise ValueError("Sequential requires uniquely named Module children")
            setattr(self, name, module)

    def __len__(self) -> int:
        return len(self._modules)

    def __iter__(self):
        return iter(self._modules.values())

    def __getitem__(self, index):
        return tuple(self._modules.values())[index]

    def forward(self, x):
        for module in self._modules.values():
            x = module(x)
        return x


class ModuleList(Module):
    def __init__(self, modules: Iterable[Module] | None = None):
        super().__init__()
        if modules is not None:
            self.extend(modules)

    def append(self, module: Module) -> "ModuleList":
        if not isinstance(module, Module):
            raise TypeError("ModuleList requires Module elements")
        setattr(self, str(len(self._modules)), module)
        return self

    def extend(self, modules: Iterable[Module]) -> "ModuleList":
        for m in modules:
            self.append(m)
        return self

    def __len__(self) -> int:
        return len(self._modules)

    def __iter__(self):
        return iter(self._modules.values())

    def __getitem__(self, idx: int) -> Module:
        vals = tuple(self._modules.values())
        return vals[idx]


class ModuleDict(Module):
    def __init__(self, modules: Mapping[str, Module] | None = None):
        super().__init__()
        if modules is not None:
            self.update(modules)

    def __setitem__(self, key: str, module: Module) -> None:
        if not isinstance(module, Module):
            raise TypeError("ModuleDict values must be Modules")
        setattr(self, key, module)

    def __getitem__(self, key: str) -> Module:
        return self._modules[key]

    def __contains__(self, key: str) -> bool:
        return key in self._modules

    def __len__(self) -> int:
        return len(self._modules)

    def keys(self):
        return self._modules.keys()

    def values(self):
        return self._modules.values()

    def items(self):
        return self._modules.items()

    def update(self, modules: Mapping[str, Module]) -> None:
        for k, v in modules.items():
            self[k] = v


class ParameterList(Module):
    def __init__(self, parameters: Iterable[Parameter] | None = None):
        super().__init__()
        if parameters is not None:
            for p in parameters:
                self.append(p)

    def append(self, parameter: Parameter) -> "ParameterList":
        if not isinstance(parameter, Parameter):
            raise TypeError("ParameterList requires Parameter elements")
        setattr(self, str(len(self._parameters)), parameter)
        return self

    def __len__(self) -> int:
        return len(self._parameters)

    def __iter__(self):
        return iter(self._parameters.values())

    def __getitem__(self, idx: int) -> Parameter:
        return tuple(self._parameters.values())[idx]  # type: ignore[return-value]
