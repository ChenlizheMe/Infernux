"""General differentiable GPU RenderGraph / Slang pass bridge for ``infernux.nn`` autograd.

Bridges forward and backward GPU ``RenderGraph`` / ``compute.Work`` / Slang passes
with ``nn.Tensor`` reverse-mode autograd zero-copy (zero host readbacks, automatic
gradient buffer zero-initialization before backward dispatch, push-constant and
workgroup-grid forwarding, and single- or multi-Tensor input/output support).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from infernux import compute
from infernux.nn._autograd_tape import attach_grad_fn, attach_multi_output_grad_fn
from infernux.nn._grad import is_grad_enabled
from infernux.nn._tensor import Tensor
from infernux.nn.arena import alloc_gpu_slab, recycle_gpu_slab
from infernux.nn.dtypes import DType, resolve_dtype


def _resolve_output_specs(
    tensor_inputs: tuple[Tensor, ...],
    output_shapes: Any,
    output_shape_fn: Callable[..., Any] | None,
    output_dtypes: Any,
    extra_kwargs: dict[str, Any],
) -> tuple[list[tuple[int, ...]], list[DType], bool]:
    default_dt = next(
        (x._dtype_desc for x in tensor_inputs if x._dtype_desc.can_require_grad),
        tensor_inputs[0]._dtype_desc,
    )
    raw = output_shapes
    if raw is None and output_shape_fn is not None:
        in_shapes = tuple(x.shape for x in tensor_inputs)
        raw = output_shape_fn(*in_shapes, **extra_kwargs)

    if raw is None:
        out_shapes_list = [tensor_inputs[0].shape]
        is_multi = False
    elif isinstance(raw, (tuple, list)) and raw and isinstance(raw[0], (tuple, list)):
        out_shapes_list = [tuple(int(d) for d in shp) for shp in raw]
        is_multi = True
    else:
        out_shapes_list = [tuple(int(d) for d in raw)]
        is_multi = False

    n_out = len(out_shapes_list)
    if output_dtypes is None:
        out_dts = [default_dt] * n_out
    elif isinstance(output_dtypes, (tuple, list)):
        if len(output_dtypes) != n_out:
            raise ValueError(f"DifferentiablePass output_dtypes length {len(output_dtypes)} != {n_out}")
        out_dts = [resolve_dtype(dt) for dt in output_dtypes]
    else:
        out_dts = [resolve_dtype(output_dtypes)] * n_out

    return out_shapes_list, out_dts, is_multi


def _alloc_pass_buffer(shape: tuple[int, ...], device: str, dt: DType) -> compute.Buffer:
    if device == "gpu":
        return alloc_gpu_slab(shape or (1,), dt)
    from infernux.nn._tensor import _empty

    return _empty(shape, device, dt)


def _tensor_to_pass_view(t: Tensor) -> compute.Buffer:
    contig = t._contiguous_for_op()
    return contig._data.view()


class DifferentiablePass:
    """Zero-copy autograd bridge for paired forward + backward GPU passes.

    Supports three composable GPU execution modes (plus optional CPU fallback):
    1. ``forward_pass`` + ``backward_pass`` Python callables receiving zero-copy
       ``compute.Buffer`` views ``(in_buffers, out_buffers, **kwargs)`` and
       ``(grad_out_buffers, in_buffers, out_buffers, grad_in_buffers, **kwargs)``
       (e.g., recording into a ``RenderGraph`` or launching multi-stage tile/raster
       compute pipelines).
    2. ``fwd_kernel`` + optional ``bwd_kernel`` (``compute.Kernel`` declarations;
       when ``bwd_kernel`` is omitted, ``fwd_kernel`` is dispatched with
       ``autodiff_mode="reverse"``).
    3. Inline ``slang_source`` (+ optional ``bwd_slang_source`` or ``bwd_entry_point``
       or automatic ``[Differentiable]`` Slang synthesis).

    Shape and CPU callbacks receive pass keyword arguments as passed by the caller.
    """

    def __init__(
        self,
        *,
        name: str = "differentiable_pass",
        forward_pass: Callable[..., Any] | None = None,
        backward_pass: Callable[..., Any] | None = None,
        fwd_kernel: compute.Kernel | None = None,
        bwd_kernel: compute.Kernel | None = None,
        slang_source: str | None = None,
        bwd_slang_source: str | None = None,
        entry_point: str = "forward",
        bwd_entry_point: str | None = None,
        domain: str | None = None,
        complete_writes: Sequence[str] = (),
        bwd_complete_writes: Sequence[str] = (),
        constants: dict[str, int] | Sequence[tuple[str, int]] = (),
        libraries: Sequence[tuple[str, str]] = (),
        output_shapes: Any = None,
        output_shape_fn: Callable[..., Any] | None = None,
        output_dtypes: Any = None,
        cpu_forward_fn: Callable[..., Any] | None = None,
        cpu_backward_fn: Callable[..., Any] | None = None,
    ) -> None:
        if (
            forward_pass is None
            and fwd_kernel is None
            and slang_source is None
            and cpu_forward_fn is None
        ):
            raise ValueError(
                "DifferentiablePass requires forward_pass, fwd_kernel, slang_source, or cpu_forward_fn"
            )
        self.name = str(name)
        self.forward_pass = forward_pass
        self.backward_pass = backward_pass
        self.fwd_kernel = fwd_kernel
        self.bwd_kernel = bwd_kernel
        self.slang_source = slang_source
        self.bwd_slang_source = bwd_slang_source
        self.entry_point = entry_point
        self.bwd_entry_point = bwd_entry_point
        self.domain = domain
        self.complete_writes = tuple(complete_writes)
        self.bwd_complete_writes = tuple(bwd_complete_writes)
        self.constants = dict(constants) if constants else {}
        self.libraries = tuple(libraries)
        self.output_shapes = output_shapes
        self.output_shape_fn = output_shape_fn
        self.output_dtypes = output_dtypes
        self.cpu_forward_fn = cpu_forward_fn
        self.cpu_backward_fn = cpu_backward_fn
        self._compiled_fwd: compute.Kernel | None = None
        self._compiled_bwd: compute.Kernel | None = None
        self._bwd_omits_saved_outs: bool = False

    def _ensure_kernels(self) -> tuple[compute.Kernel | None, compute.Kernel | None]:
        fwd = self.fwd_kernel
        bwd = self.bwd_kernel
        if fwd is None and self.slang_source is not None:
            if self._compiled_fwd is None:
                self._compiled_fwd = compute.Kernel._from_inline_slang(
                    self.slang_source,
                    self.entry_point,
                    name=f"rg_diff_{self.name}_fwd",
                    domain=self.domain,
                    constants=self.constants,
                    complete_writes=self.complete_writes,
                    bwd_entry_point=self.bwd_entry_point if self.bwd_slang_source is None else None,
                    libraries=self.libraries,
                )
            fwd = self._compiled_fwd
        if bwd is None and self.bwd_slang_source is not None:
            if self._compiled_bwd is None:
                self._compiled_bwd = compute.Kernel._from_inline_slang(
                    self.bwd_slang_source,
                    self.bwd_entry_point or "backward",
                    name=f"rg_diff_{self.name}_bwd",
                    domain=None,
                    constants=self.constants,
                    complete_writes=self.bwd_complete_writes,
                    libraries=self.libraries,
                )
            bwd = self._compiled_bwd
        return fwd, bwd

    def __call__(
        self,
        *inputs: Tensor,
        aux_buffers: Sequence[compute.Buffer | Tensor] = (),
        push_constants: bytes = b"",
        bwd_push_constants: bytes | None = None,
        dispatch_groups: Sequence[int] | None = None,
        bwd_dispatch_groups: Sequence[int] | None = None,
        output_shapes: Any = None,
        **kwargs: Any,
    ) -> Tensor | tuple[Tensor, ...]:
        if not inputs or any(not isinstance(x, Tensor) for x in inputs):
            raise TypeError("DifferentiablePass expects one or more Tensor positional inputs")
        device = inputs[0].device
        if any(x.device != device for x in inputs[1:]):
            raise ValueError("All DifferentiablePass Tensor inputs must reside on the same device")

        if device == "cpu":
            return self._run_cpu(
                inputs,
                aux_buffers=aux_buffers,
                push_constants=push_constants,
                output_shapes=output_shapes,
                kwargs=kwargs,
            )

        eff_shapes = self.output_shapes if output_shapes is None else output_shapes
        out_shapes_list, out_dts, is_multi = _resolve_output_specs(
            inputs, eff_shapes, self.output_shape_fn, self.output_dtypes, kwargs
        )

        fwd_pc = bytes(push_constants) if push_constants else b""
        bwd_pc = bytes(bwd_push_constants) if bwd_push_constants is not None else fwd_pc
        fwd_grid = tuple(int(g) for g in dispatch_groups) if dispatch_groups is not None else ()
        bwd_grid = tuple(int(g) for g in bwd_dispatch_groups) if bwd_dispatch_groups is not None else fwd_grid

        in_views = [_tensor_to_pass_view(x) for x in inputs]
        aux_views: list[compute.Buffer] = []
        aux_owned: list[compute.Buffer] = []
        out_bufs = [_alloc_pass_buffer(shp, "gpu", dt) for shp, dt in zip(out_shapes_list, out_dts)]

        try:
            for ab in aux_buffers:
                if isinstance(ab, Tensor):
                    v = _tensor_to_pass_view(ab)
                    aux_views.append(v)
                    aux_owned.append(v)
                elif isinstance(ab, compute.Buffer):
                    aux_views.append(ab)
                else:
                    raise TypeError(f"Unsupported aux_buffer type: {type(ab).__name__}")

            fwd_kern, bwd_kern = self._ensure_kernels()
            if self.forward_pass is not None:
                pass_kw = dict(kwargs)
                if aux_views:
                    pass_kw.setdefault("aux_buffers", tuple(aux_views))
                if fwd_pc:
                    pass_kw.setdefault("push_constants", fwd_pc)
                if fwd_grid:
                    pass_kw.setdefault("dispatch_groups", fwd_grid)
                self.forward_pass(tuple(in_views), tuple(out_bufs), **pass_kw)
            elif fwd_kern is not None:
                with compute._coalesce_commands():
                    compute.launch(
                        fwd_kern,
                        (*in_views, *aux_views, *out_bufs),
                        *fwd_grid,
                        push_constants=fwd_pc,
                    )
            else:
                raise RuntimeError(f"DifferentiablePass '{self.name}' has no GPU forward implementation")

            outs = [
                Tensor._from_buffer(ob, shp, dtype_desc=dt)
                for ob, shp, dt in zip(out_bufs, out_shapes_list, out_dts)
            ]
        finally:
            for v in in_views:
                v._close(flush=False)
            for v in aux_owned:
                v._close(flush=False)
            for ob in out_bufs:
                ob._close(flush=False)

        track_grad = (
            is_grad_enabled()
            and any(x.requires_grad for x in inputs)
            and any(o._dtype_desc.can_require_grad for o in outs)
        )
        if not track_grad:
            return tuple(outs) if is_multi else outs[0]

        in_req_grad = tuple(bool(x.requires_grad) for x in inputs)
        saved_inputs = tuple(x.detach() for x in inputs)
        saved_outs = tuple(o.detach() for o in outs)
        saved_aux = tuple(ab.detach() if isinstance(ab, Tensor) else ab for ab in aux_buffers)

        def _gpu_bwd(grad_outs: tuple[Tensor, ...]) -> tuple[Tensor | None, ...]:
            bwd_in_views = [_tensor_to_pass_view(x) for x in saved_inputs]
            bwd_out_views = [_tensor_to_pass_view(o) for o in saved_outs]
            dout_views = [_tensor_to_pass_view(g) for g in grad_outs]
            bwd_aux_views: list[compute.Buffer] = []
            bwd_aux_owned: list[compute.Buffer] = []

            grad_in_slots: list[tuple[int, compute.Buffer | None, bool]] = []
            grad_map: dict[int, compute.Buffer] = {}

            try:
                for ab in saved_aux:
                    if isinstance(ab, Tensor):
                        v = _tensor_to_pass_view(ab)
                        bwd_aux_views.append(v)
                        bwd_aux_owned.append(v)
                    else:
                        bwd_aux_views.append(ab)

                # Always zero-initialize gradient buffers before backward pass / atomic scatter
                alloc_all_float = (
                    self.backward_pass is not None
                    or bwd_kern is not None
                    or self.bwd_entry_point is not None
                )
                for idx, x in enumerate(saved_inputs):
                    req_x = in_req_grad[idx]
                    if req_x or (alloc_all_float and x._dtype_desc.can_require_grad):
                        gb = _alloc_pass_buffer(x.shape, "gpu", x._dtype_desc)
                        gb.zero()
                        grad_in_slots.append((idx, gb, req_x))
                        grad_map[idx] = gb
                    else:
                        grad_in_slots.append((idx, None, False))

                out_base = len(saved_inputs) + len(bwd_aux_views)
                for o_idx, o_t in enumerate(saved_outs):
                    if o_t._dtype_desc.can_require_grad:
                        grad_map[out_base + o_idx] = dout_views[o_idx]

                if self.backward_pass is not None:
                    bwd_kw = dict(kwargs)
                    if bwd_aux_views:
                        bwd_kw.setdefault("aux_buffers", tuple(bwd_aux_views))
                    if bwd_pc:
                        bwd_kw.setdefault("push_constants", bwd_pc)
                    if bwd_grid:
                        bwd_kw.setdefault("dispatch_groups", bwd_grid)
                    grad_in_tuple = tuple(gb for _, gb, _ in grad_in_slots)
                    self.backward_pass(
                        tuple(dout_views),
                        tuple(bwd_in_views),
                        tuple(bwd_out_views),
                        grad_in_tuple,
                        **bwd_kw,
                    )
                elif bwd_kern is not None:
                    active_gbs = [gb for _, gb, _ in grad_in_slots if gb is not None]
                    with compute._coalesce_commands():
                        if self._bwd_omits_saved_outs:
                            bwd_params = (*bwd_in_views, *bwd_aux_views, *dout_views, *active_gbs)
                            compute.launch(
                                bwd_kern,
                                bwd_params,
                                *bwd_grid,
                                push_constants=bwd_pc,
                            )
                        else:
                            full_params = (*bwd_in_views, *bwd_aux_views, *bwd_out_views, *dout_views, *active_gbs)
                            try:
                                compute.launch(
                                    bwd_kern,
                                    full_params,
                                    *bwd_grid,
                                    push_constants=bwd_pc,
                                )
                            except ValueError as exc:
                                if bwd_out_views and "match the dispatch signature" in str(exc):
                                    self._bwd_omits_saved_outs = True
                                    compute.launch(
                                        bwd_kern,
                                        (*bwd_in_views, *bwd_aux_views, *dout_views, *active_gbs),
                                        *bwd_grid,
                                        push_constants=bwd_pc,
                                    )
                                else:
                                    raise
                elif fwd_kern is not None:
                    with compute._coalesce_commands():
                        compute.launch(
                            fwd_kern,
                            (*bwd_in_views, *bwd_aux_views, *bwd_out_views),
                            *bwd_grid,
                            push_constants=bwd_pc,
                            autodiff_mode="reverse",
                            gradients=grad_map,
                        )
                else:
                    raise RuntimeError(f"DifferentiablePass '{self.name}' has no GPU backward implementation")

                results: list[Tensor | None] = []
                for idx, gb, keep in grad_in_slots:
                    if gb is None or not keep:
                        results.append(None)
                        if gb is not None:
                            recycle_gpu_slab(gb)
                    else:
                        results.append(
                            Tensor._from_buffer(gb, saved_inputs[idx].shape, dtype_desc=saved_inputs[idx]._dtype_desc)
                        )
                return tuple(results)
            finally:
                for v in bwd_in_views:
                    v._close(flush=False)
                for v in bwd_out_views:
                    v._close(flush=False)
                for v in dout_views:
                    v._close(flush=False)
                for v in bwd_aux_owned:
                    v._close(flush=False)
                for _, gb, keep in grad_in_slots:
                    if gb is not None and keep and not gb.closed:
                        gb._close(flush=False)

        saved_bundle = (*saved_inputs, *saved_outs)
        if is_multi:
            return attach_multi_output_grad_fn(
                outs, inputs, _gpu_bwd, name=self.name, saved=saved_bundle
            )

        def _single_bwd(grad_out: Tensor) -> tuple[Tensor | None, ...]:
            return _gpu_bwd((grad_out,))

        return attach_grad_fn(outs[0], inputs, _single_bwd, name=self.name, saved=saved_bundle)

    def _run_cpu(
        self,
        inputs: tuple[Tensor, ...],
        *,
        aux_buffers: Sequence[compute.Buffer | Tensor],
        push_constants: bytes,
        output_shapes: Any,
        kwargs: dict[str, Any],
    ) -> Tensor | tuple[Tensor, ...]:
        if self.cpu_forward_fn is None:
            raise RuntimeError(f"DifferentiablePass '{self.name}' requires GPU Tensors or cpu_forward_fn")
        detached_in = tuple(x.detach() for x in inputs)
        call_kw = dict(kwargs)
        if aux_buffers:
            call_kw.setdefault("aux_buffers", tuple(aux_buffers))
        if push_constants:
            call_kw.setdefault("push_constants", bytes(push_constants))
        raw_out = self.cpu_forward_fn(*detached_in, **call_kw)
        is_multi = isinstance(raw_out, (tuple, list))
        raw_seq = tuple(raw_out) if is_multi else (raw_out,)
        outs = [
            o if isinstance(o, Tensor) else Tensor(np.asarray(o), dtype=inputs[0]._dtype_desc, device="cpu")
            for o in raw_seq
        ]
        if self.cpu_backward_fn is not None and is_grad_enabled() and any(x.requires_grad for x in inputs):
            saved_outs = tuple(o.detach() for o in outs)

            if is_multi:
                def _cpu_multi_bwd(grad_outs: tuple[Tensor, ...]) -> tuple[Tensor | None, ...]:
                    res = self.cpu_backward_fn(grad_outs, *detached_in, *saved_outs, **call_kw)
                    return res if isinstance(res, tuple) else (res,)

                return attach_multi_output_grad_fn(outs, inputs, _cpu_multi_bwd, name=self.name)

            def _cpu_single_bwd(grad_out: Tensor) -> tuple[Tensor | None, ...]:
                res = self.cpu_backward_fn(grad_out, *detached_in, saved_outs[0], **call_kw)
                return res if isinstance(res, tuple) else (res,)

            return attach_grad_fn(outs[0], inputs, _cpu_single_bwd, name=self.name)

        return tuple(outs) if is_multi else outs[0]


def differentiable_pass(
    forward_pass: Callable[..., Any] | None = None,
    *,
    name: str = "differentiable_pass",
    backward_pass: Callable[..., Any] | None = None,
    fwd_kernel: compute.Kernel | None = None,
    bwd_kernel: compute.Kernel | None = None,
    slang_source: str | None = None,
    bwd_slang_source: str | None = None,
    entry_point: str = "forward",
    bwd_entry_point: str | None = None,
    domain: str | None = None,
    complete_writes: Sequence[str] = (),
    bwd_complete_writes: Sequence[str] = (),
    constants: dict[str, int] | Sequence[tuple[str, int]] = (),
    libraries: Sequence[tuple[str, str]] = (),
    output_shapes: Any = None,
    output_shape_fn: Callable[..., Any] | None = None,
    output_dtypes: Any = None,
    cpu_forward_fn: Callable[..., Any] | None = None,
    cpu_backward_fn: Callable[..., Any] | None = None,
) -> DifferentiablePass:
    """Create a general zero-copy differentiable RenderGraph / Slang GPU pass."""
    return DifferentiablePass(
        name=name,
        forward_pass=forward_pass,
        backward_pass=backward_pass,
        fwd_kernel=fwd_kernel,
        bwd_kernel=bwd_kernel,
        slang_source=slang_source,
        bwd_slang_source=bwd_slang_source,
        entry_point=entry_point,
        bwd_entry_point=bwd_entry_point,
        domain=domain,
        complete_writes=complete_writes,
        bwd_complete_writes=bwd_complete_writes,
        constants=constants,
        libraries=libraries,
        output_shapes=output_shapes,
        output_shape_fn=output_shape_fn,
        output_dtypes=output_dtypes,
        cpu_forward_fn=cpu_forward_fn,
        cpu_backward_fn=cpu_backward_fn,
    )


__all__ = ["DifferentiablePass", "differentiable_pass"]
