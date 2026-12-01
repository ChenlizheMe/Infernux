"""Custom differentiable operator supporting Slang compute kernels, push constants, and multi-IO VJPs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import re
from typing import Any

import numpy as np

from ._autograd_tape import attach_grad_fn, attach_multi_output_grad_fn
from ._grad import is_grad_enabled
from ._tensor import Tensor
from .dtypes import DType, resolve_dtype


_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")
_RW_BUF_RE = re.compile(
    r"\b(?:RWStructuredBuffer|RWByteAddressBuffer)\s*(?:<[^>]+>)?\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_EXPLICIT_BWD_CANDS = ("backward", "bwd_main")


def _extract_identifiers(source: str) -> set[str]:
    return set(_IDENT_RE.findall(source))


def _infer_output_specs(
    tensor_inputs: tuple[Tensor, ...],
    output_shape_fn: Callable[..., Any] | None,
    output_dtypes: Any,
    num_outputs: int | None,
    extra_kwargs: dict[str, Any],
) -> tuple[list[tuple[int, ...]], list[DType], bool]:
    default_dt = next(
        (x._dtype_desc for x in tensor_inputs if x._dtype_desc.can_require_grad),
        tensor_inputs[0]._dtype_desc,
    )
    is_multi = False
    if output_shape_fn is not None:
        in_shapes = tuple(x.shape for x in tensor_inputs)
        raw = output_shape_fn(*in_shapes, **extra_kwargs)
        if isinstance(raw, (tuple, list)) and raw and isinstance(raw[0], (tuple, list)):
            out_shapes = [tuple(int(d) for d in shp) for shp in raw]
            is_multi = True if num_outputs is None else (num_outputs > 1 or len(out_shapes) > 1)
        else:
            out_shapes = [tuple(int(d) for d in raw)]
            is_multi = bool(num_outputs is not None and num_outputs > 1)
            if is_multi and len(out_shapes) == 1:
                out_shapes = out_shapes * int(num_outputs)
    elif num_outputs is not None and num_outputs > 1:
        out_shapes = [tensor_inputs[0].shape] * int(num_outputs)
        is_multi = True
    else:
        out_shapes = [tensor_inputs[0].shape]
        is_multi = False

    n_out = len(out_shapes)
    if output_dtypes is None:
        out_dts = [default_dt] * n_out
    elif isinstance(output_dtypes, (tuple, list)):
        if len(output_dtypes) != n_out:
            raise ValueError(f"CustomOp output_dtypes length {len(output_dtypes)} != num_outputs {n_out}")
        out_dts = [resolve_dtype(dt) for dt in output_dtypes]
    else:
        out_dts = [resolve_dtype(output_dtypes)] * n_out
    return out_shapes, out_dts, is_multi


def _alloc_op_buffer(shape: tuple[int, ...], device: str, dt: DType):
    if device == "gpu":
        from .arena import alloc_gpu_slab

        return alloc_gpu_slab(shape or (1,), dt)
    from ._tensor import _empty

    return _empty(shape, device, dt)


class CustomOp:
    """Wrap a custom differentiable operation with single or multiple Tensor inputs/outputs.

    Supply Python forward and backward callables, an ``@inx.compute.kernel``,
    or inline ``slang_source`` compiled lazily for GPU execution (supporting both
    explicit ``bwd_entry_point`` and automatic ``[Differentiable]`` Slang kernels,
    plus ``push_constants`` and ``dispatch_groups``).

    Python callbacks receive operator keyword arguments as passed by the caller.
    Shape callbacks receive the input shapes and the operator keyword arguments.
    """

    def __init__(
        self,
        *,
        name: str = "custom_op",
        forward_fn: Callable[..., Any] | None = None,
        backward_fn: Callable[..., Any] | None = None,
        compute_kernel: Any = None,
        bwd_compute_kernel: Any = None,
        output_shape_fn: Callable[..., Any] | None = None,
        output_dtypes: Any = None,
        num_outputs: int | None = None,
        slang_source: str | None = None,
        entry_point: str = "forward",
        bwd_entry_point: str | None = None,
        domain: str | None = "out_buf",
        complete_writes: tuple[str, ...] = ("out_buf",),
        constants: dict[str, int] | Sequence[tuple[str, int]] = (),
        libraries: Sequence[tuple[str, str]] = (),
    ) -> None:
        if forward_fn is None and compute_kernel is None and slang_source is None:
            raise ValueError("CustomOp requires at least one of forward_fn, compute_kernel, or slang_source")
        self.name = str(name)
        self.forward_fn = forward_fn
        self.backward_fn = backward_fn
        self.compute_kernel = compute_kernel
        self.bwd_compute_kernel = bwd_compute_kernel
        self.output_shape_fn = output_shape_fn
        self.output_dtypes = output_dtypes
        self.num_outputs = num_outputs
        self.slang_source = slang_source
        self.entry_point = entry_point
        self.bwd_entry_point = bwd_entry_point
        self.domain = domain
        self.complete_writes = tuple(complete_writes)
        self.constants = dict(constants) if constants else {}
        self.libraries = tuple(libraries)
        self._compiled_slang_kernel: Any = None
        self._compiled_explicit_domain: bool | None = None

    def _ensure_kernel(self, *, has_dispatch_groups: bool = False):
        if self.compute_kernel is not None:
            return self.compute_kernel
        if self.slang_source is None:
            return None
        from infernux import compute

        idents = _extract_identifiers(self.slang_source)
        eff_domain = self.domain
        if has_dispatch_groups and eff_domain == "out_buf" and "out_buf" not in idents:
            eff_domain = None
        elif eff_domain is not None and eff_domain not in idents:
            rw_matches = _RW_BUF_RE.findall(self.slang_source)
            eff_domain = rw_matches[0] if (rw_matches and not has_dispatch_groups) else None

        if self._compiled_slang_kernel is not None and self._compiled_explicit_domain == (eff_domain is None):
            return self._compiled_slang_kernel

        eff_complete = tuple(w for w in self.complete_writes if w in idents)
        mod_name = f"custom_op_{self.name}"
        self._compiled_slang_kernel = compute.Kernel._from_inline_slang(
            self.slang_source,
            self.entry_point,
            name=mod_name,
            domain=eff_domain,
            constants=self.constants,
            complete_writes=eff_complete,
            bwd_entry_point=self.bwd_entry_point,
            libraries=self.libraries,
        )
        self._compiled_explicit_domain = eff_domain is None
        return self._compiled_slang_kernel

    def _has_explicit_slang_bwd(self) -> bool:
        if self.bwd_entry_point is not None:
            return True
        if not self.slang_source:
            return False
        idents = _extract_identifiers(self.slang_source)
        cands = (f"{self.entry_point}_bwd", f"bwd_{self.entry_point}", *_EXPLICIT_BWD_CANDS)
        return any(c != self.entry_point and c in idents for c in cands)

    def __call__(self, *args: Any, **kwargs: Any) -> Tensor | tuple[Tensor, ...]:
        tensor_positions: list[int] = []
        tensor_inputs: list[Tensor] = []
        scalar_args: list[Any] = []
        trailing_pc_arg: bytes | None = None

        for idx, arg in enumerate(args):
            if isinstance(arg, Tensor):
                tensor_positions.append(idx)
                tensor_inputs.append(arg)
            elif isinstance(arg, (bool, int, float, np.integer, np.floating)):
                scalar_args.append(arg)
            elif isinstance(arg, (bytes, bytearray, memoryview)) and idx == len(args) - 1:
                trailing_pc_arg = bytes(arg)
            else:
                raise TypeError(
                    f"CustomOp positional arguments must be Tensor, numeric scalar, or trailing push_constants bytes; "
                    f"got {type(arg).__name__} at position {idx}"
                )

        if not tensor_inputs:
            raise TypeError("CustomOp expects at least one Tensor positional argument")
        device = tensor_inputs[0].device
        if any(x.device != device for x in tensor_inputs[1:]):
            raise ValueError("All CustomOp Tensor inputs must reside on the same device")

        has_groups = "dispatch_groups" in kwargs and kwargs["dispatch_groups"] is not None
        kernel_obj = self._ensure_kernel(has_dispatch_groups=has_groups) if (device == "gpu" or self.forward_fn is None) else None
        if kernel_obj is not None and (device == "gpu" or self.forward_fn is None):
            return self._run_compute_kernel(
                tuple(tensor_inputs),
                tuple(scalar_args),
                kernel_obj,
                kwargs,
                trailing_pc=trailing_pc_arg,
            )

        if self.forward_fn is None:
            raise RuntimeError(f"CustomOp '{self.name}' has no host forward_fn for device='{device}'")

        fwd_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k not in ("dispatch_groups", "bwd_dispatch_groups", "bwd_push_constants")
        }
        if trailing_pc_arg is not None and "push_constants" not in fwd_kwargs:
            fwd_kwargs["push_constants"] = trailing_pc_arg

        detached_args = tuple(a.detach() if isinstance(a, Tensor) else a for a in args)
        if trailing_pc_arg is not None:
            detached_args = detached_args[:-1]
        raw_out = self.forward_fn(*detached_args, **fwd_kwargs)
        is_multi = isinstance(raw_out, (tuple, list))
        raw_seq = tuple(raw_out) if is_multi else (raw_out,)
        outs: list[Tensor] = [
            o if isinstance(o, Tensor) else Tensor(o, dtype=tensor_inputs[0]._dtype_desc, device=device)
            for o in raw_seq
        ]

        if self.backward_fn is not None and is_grad_enabled() and any(x.requires_grad for x in tensor_inputs):
            saved_outs = tuple(o.detach() for o in outs)
            t_inputs = tuple(tensor_inputs)

            if is_multi:
                def _host_multi_bwd(grad_outs: tuple[Tensor, ...]) -> tuple[Tensor | None, ...]:
                    res = self.backward_fn(grad_outs, *t_inputs, *saved_outs, **fwd_kwargs)
                    return res if isinstance(res, tuple) else (res,)

                return attach_multi_output_grad_fn(outs, t_inputs, _host_multi_bwd, name=self.name)

            def _host_single_bwd(grad_out: Tensor) -> tuple[Tensor | None, ...]:
                res = self.backward_fn(grad_out, *t_inputs, saved_outs[0], **fwd_kwargs)
                return res if isinstance(res, tuple) else (res,)

            return attach_grad_fn(outs[0], t_inputs, _host_single_bwd, name=self.name)

        return tuple(outs) if is_multi else outs[0]

    def _run_compute_kernel(
        self,
        inputs: tuple[Tensor, ...],
        scalar_args: tuple[Any, ...],
        kernel_obj: Any,
        kwargs: dict[str, Any] | None = None,
        *,
        trailing_pc: bytes | None = None,
    ) -> Tensor | tuple[Tensor, ...]:
        from infernux import compute

        call_kwargs = {} if kwargs is None else dict(kwargs)
        dispatch_groups = call_kwargs.pop("dispatch_groups", None)
        bwd_dispatch_groups = call_kwargs.pop("bwd_dispatch_groups", dispatch_groups)
        raw_pc = call_kwargs.pop("push_constants", None)
        if raw_pc is not None and trailing_pc is not None:
            raise ValueError("CustomOp push_constants supplied both positionally and by keyword")
        fwd_pc = bytes(raw_pc) if raw_pc is not None else (trailing_pc if trailing_pc is not None else b"")
        raw_bwd_pc = call_kwargs.pop("bwd_push_constants", None)
        bwd_pc = bytes(raw_bwd_pc) if raw_bwd_pc is not None else fwd_pc

        # Remaining numeric scalar kwargs for @compute.kernel work items if no push_constants
        extra_scalars: list[Any] = list(scalar_args)
        if kernel_obj._slang_source is None and not fwd_pc:
            for k, v in call_kwargs.items():
                if isinstance(v, (bool, int, float, np.integer, np.floating)):
                    extra_scalars.append(v)

        out_shapes, out_dts, is_multi = _infer_output_specs(
            inputs, self.output_shape_fn, self.output_dtypes, self.num_outputs, call_kwargs
        )
        device = inputs[0].device
        grid_tuple = tuple(int(g) for g in dispatch_groups) if dispatch_groups is not None else ()
        bwd_grid_tuple = tuple(int(g) for g in bwd_dispatch_groups) if bwd_dispatch_groups is not None else grid_tuple

        out_bufs = [_alloc_op_buffer(shp, device, dt) for shp, dt in zip(out_shapes, out_dts)]
        in_contig = [x._contiguous_for_op() for x in inputs]
        in_bufs = [x._data.view() for x in in_contig]
        try:
            with compute._coalesce_commands():
                compute.launch(
                    kernel_obj,
                    (*in_bufs, *extra_scalars, *out_bufs),
                    *grid_tuple,
                    push_constants=fwd_pc,
                )
            outs = [
                Tensor._from_buffer(ob, shp, dtype_desc=dt)
                for ob, shp, dt in zip(out_bufs, out_shapes, out_dts)
            ]
        finally:
            for b in in_bufs:
                b._close(flush=False)
            for ob in out_bufs:
                ob._close(flush=False)

        needs_grad = (
            is_grad_enabled()
            and any(x.requires_grad for x in inputs)
            and any(o._dtype_desc.can_require_grad for o in outs)
        )
        if not needs_grad:
            return tuple(outs) if is_multi else outs[0]

        in_req_grad = tuple(bool(x.requires_grad) for x in inputs)
        saved_inputs = tuple(x.detach() for x in inputs)
        saved_outs = tuple(o.detach() for o in outs)
        explicit_slang_bwd = self._has_explicit_slang_bwd()

        def _exec_bwd(grad_outs: tuple[Tensor, ...]) -> tuple[Tensor | None, ...]:
            if self.backward_fn is not None:
                if is_multi:
                    res = self.backward_fn(grad_outs, *inputs, *saved_outs, **call_kwargs)
                else:
                    res = self.backward_fn(grad_outs[0], *inputs, saved_outs[0], **call_kwargs)
                return res if isinstance(res, tuple) else (res,)

            in_views = [x._contiguous_for_op()._data.view() for x in saved_inputs]
            out_views = [o._contiguous_for_op()._data.view() for o in saved_outs]
            dout_views = [g._contiguous_for_op()._data.view() for g in grad_outs]
            grad_in_slots: list[tuple[int, Any, bool]] = []
            grad_map: dict[int, Any] = {}
            n_in = len(saved_inputs)
            n_scalar = len(extra_scalars)
            out_base = n_in + n_scalar

            try:
                for idx, x in enumerate(saved_inputs):
                    req_x = in_req_grad[idx]
                    alloc_grad = req_x or (explicit_slang_bwd and x._dtype_desc.can_require_grad)
                    if alloc_grad:
                        gb = _alloc_op_buffer(x.shape, device, x._dtype_desc)
                        gb.zero()
                        grad_in_slots.append((idx, gb, req_x))
                        grad_map[idx] = gb
                    else:
                        grad_in_slots.append((idx, None, False))

                for o_idx, o_t in enumerate(saved_outs):
                    if o_t._dtype_desc.can_require_grad:
                        grad_map[out_base + o_idx] = dout_views[o_idx]

                with compute._coalesce_commands():
                    if self.bwd_compute_kernel is not None:
                        bwd_grad_bufs = [gb for _, gb, _ in grad_in_slots if gb is not None]
                        if getattr(self, "_bwd_omits_saved_outs", False):
                            compute.launch(
                                self.bwd_compute_kernel,
                                (*in_views, *extra_scalars, *dout_views, *bwd_grad_bufs),
                                *bwd_grid_tuple,
                                push_constants=bwd_pc,
                            )
                        else:
                            try:
                                compute.launch(
                                    self.bwd_compute_kernel,
                                    (*in_views, *extra_scalars, *out_views, *dout_views, *bwd_grad_bufs),
                                    *bwd_grid_tuple,
                                    push_constants=bwd_pc,
                                )
                            except ValueError as exc:
                                if out_views and "match the dispatch signature" in str(exc):
                                    self._bwd_omits_saved_outs = True
                                    compute.launch(
                                        self.bwd_compute_kernel,
                                        (*in_views, *extra_scalars, *dout_views, *bwd_grad_bufs),
                                        *bwd_grid_tuple,
                                        push_constants=bwd_pc,
                                    )
                                else:
                                    raise
                    else:
                        compute.launch(
                            kernel_obj,
                            (*in_views, *extra_scalars, *out_views),
                            *bwd_grid_tuple,
                            push_constants=bwd_pc,
                            autodiff_mode="reverse",
                            gradients=grad_map,
                        )

                results: list[Tensor | None] = []
                for idx, gb, keep in grad_in_slots:
                    if gb is None or not keep:
                        results.append(None)
                        if gb is not None:
                            from .arena import recycle_gpu_slab

                            recycle_gpu_slab(gb)
                    else:
                        results.append(
                            Tensor._from_buffer(gb, saved_inputs[idx].shape, dtype_desc=saved_inputs[idx]._dtype_desc)
                        )
                return tuple(results)
            finally:
                for v in in_views:
                    v._close(flush=False)
                for v in out_views:
                    v._close(flush=False)
                for v in dout_views:
                    v._close(flush=False)
                for _, gb, keep in grad_in_slots:
                    if gb is not None and keep and not gb.closed:
                        gb._close(flush=False)

        saved_bundle = (*saved_inputs, *saved_outs)
        if is_multi:
            return attach_multi_output_grad_fn(
                outs, inputs, _exec_bwd, name=self.name, saved=saved_bundle
            )

        def _single_bwd(grad_out: Tensor) -> tuple[Tensor | None, ...]:
            return _exec_bwd((grad_out,))

        return attach_grad_fn(
            outs[0], inputs, _single_bwd, name=self.name, saved=saved_bundle
        )
