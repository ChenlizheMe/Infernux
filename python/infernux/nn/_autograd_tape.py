"""Reverse-mode differentiation for eager tensors and compiled plans."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any
import weakref

import numpy as np

from ._grad import is_grad_enabled, set_grad_enabled

if TYPE_CHECKING:
    from ._tensor import Tensor


def _recycle_saved_slabs(obj: Any, *, _from_inputs: bool = False) -> None:
    """Recycle slab-backed buffers owned by released forward activations."""
    if obj is None:
        return
    from infernux import compute
    from .arena import default_slab_allocator

    alloc = default_slab_allocator()

    def _visit(item: Any, is_input: bool) -> None:
        if item is None:
            return
        if isinstance(item, compute.Buffer):
            if getattr(item, "_slab_backing", None) is not None and not item.closed:
                alloc.recycle_shared(item)
            return
        # Check Tensor-like object without cyclic top-level import if needed
        vals = getattr(item, "_values", None)
        if isinstance(vals, compute.Buffer):
            # Never recycle leaf Parameter / external input storage via node.inputs
            if is_input and getattr(item, "_grad_fn", None) is None:
                return
            if getattr(vals, "_slab_backing", None) is not None and not vals.closed:
                alloc.recycle_shared(vals)
            return
        if isinstance(item, (tuple, list)):
            for sub in item:
                _visit(sub, is_input)
        elif isinstance(item, dict):
            for sub in item.values():
                _visit(sub, is_input)

    _visit(obj, _from_inputs)


class _MultiGradGroup:
    """Shared reverse-mode VJP coordinator for multi-output operations."""

    __slots__ = ("inputs", "backward_fn", "name", "saved", "output_ids", "output_metas", "nodes")

    def __init__(
        self,
        outputs: tuple["Tensor", ...],
        inputs: tuple["Tensor | None", ...],
        backward_fn: Callable[[tuple["Tensor", ...]], tuple["Tensor | None", ...]],
        *,
        name: str = "multi_op",
        saved: Any = None,
    ) -> None:
        self.inputs = inputs
        self.backward_fn = backward_fn
        self.name = name
        self.saved = saved
        self.output_ids = tuple(id(o) for o in outputs)
        self.output_metas = tuple((o.shape, o._dtype_desc, o.device) for o in outputs)
        self.nodes: list[weakref.ReferenceType[_GradNode]] = []

    def invoke(self, grad_outs: tuple["Tensor", ...]) -> tuple["Tensor | None", ...]:
        fn = self.backward_fn
        if fn is None:
            raise RuntimeError(
                "Trying to backward through the graph a second time after intermediate buffers were freed. "
                "Specify retain_graph=True if you need to backward through the graph multiple times."
            )
        return fn(grad_outs)

    def release(self) -> None:
        _recycle_saved_slabs(self.saved, _from_inputs=False)
        _recycle_saved_slabs(self.inputs, _from_inputs=True)
        self.backward_fn = None
        self.saved = None
        self.inputs = ()
        for nref in self.nodes:
            node = nref()
            if node is not None:
                node.backward_fn = None
                node.saved = None
                node.inputs = ()
                node.group = None
        self.nodes.clear()


class _GradNode:
    """Single reverse-mode VJP node attached to an eager computed Tensor."""

    __slots__ = ("inputs", "backward_fn", "name", "saved", "group", "output_slot", "__weakref__")

    def __init__(
        self,
        inputs: tuple["Tensor | None", ...],
        backward_fn: Callable[[Any], tuple["Tensor | None", ...]] | None,
        *,
        name: str = "op",
        group: _MultiGradGroup | None = None,
        output_slot: int = 0,
    ) -> None:
        self.inputs = inputs
        self.backward_fn = backward_fn
        self.name = name
        self.saved: Any = None
        self.group = group
        self.output_slot = output_slot

    def release(self) -> None:
        if self.group is not None:
            grp = self.group
            self.group = None
            grp.release()
            return
        _recycle_saved_slabs(self.saved, _from_inputs=False)
        _recycle_saved_slabs(self.inputs, _from_inputs=True)
        self.backward_fn = None
        self.saved = None
        self.inputs = ()


def attach_grad_fn(
    output: "Tensor",
    inputs: Sequence["Tensor | None"],
    backward_fn: Callable[["Tensor"], tuple["Tensor | None", ...]],
    *,
    name: str = "op",
    saved: Any = None,
) -> "Tensor":
    """Attach a VJP backward rule to *output* when grad is enabled and any input requires grad."""
    if not is_grad_enabled() or not output._dtype_desc.can_require_grad:
        return output
    active = any(inp is not None and inp.requires_grad for inp in inputs)
    if not active:
        return output
    output.requires_grad = True
    node = _GradNode(tuple(inputs), backward_fn, name=name)
    node.saved = saved
    output._grad_fn = node
    return output


def attach_multi_output_grad_fn(
    outputs: Sequence["Tensor"],
    inputs: Sequence["Tensor | None"],
    backward_fn: Callable[[tuple["Tensor", ...]], tuple["Tensor | None", ...]],
    *,
    name: str = "multi_op",
    saved: Any = None,
) -> tuple["Tensor", ...]:
    """Share one VJP across outputs. The rule receives gradients in output order."""
    out_tuple = tuple(outputs)
    if not out_tuple or not is_grad_enabled():
        return out_tuple
    if not any(o._dtype_desc.can_require_grad for o in out_tuple):
        return out_tuple
    in_tuple = tuple(inputs)
    if not any(inp is not None and inp.requires_grad for inp in in_tuple):
        return out_tuple

    group = _MultiGradGroup(out_tuple, in_tuple, backward_fn, name=name, saved=saved)
    for slot, out in enumerate(out_tuple):
        if not out._dtype_desc.can_require_grad:
            continue
        out.requires_grad = True
        node = _GradNode(in_tuple, backward_fn, name=name, group=group, output_slot=slot)
        group.nodes.append(weakref.ref(node))
        out._grad_fn = node
    return out_tuple


def _ones_like_seed(tensor: "Tensor") -> "Tensor":
    from ._tensor import Tensor

    return Tensor.ones(tensor.shape, dtype=tensor._dtype_desc, device=tensor.device)


def _zeros_like_detached(tensor: "Tensor") -> "Tensor":
    from ._tensor import Tensor

    return Tensor.zeros(tensor.shape, dtype=tensor._dtype_desc, device=tensor.device)


def _accumulate_grad(existing: "Tensor | None", delta: "Tensor | None", *, create_graph: bool) -> "Tensor | None":
    if delta is None:
        return existing
    if not create_graph:
        delta = delta.detach()
    if existing is None:
        return delta
    if (
        not create_graph
        and existing.device == "gpu"
        and delta.device == "gpu"
        and existing._dtype_desc.name == "float32"
        and delta._dtype_desc.name == "float32"
        and existing.shape == delta.shape
        and existing.is_contiguous()
        and delta.is_contiguous()
        and existing._storage_offset == 0
        and delta._storage_offset == 0
        and getattr(existing, "_owner", None) is None
        and not getattr(existing, "_shared_input", False)
        and existing._data._is_unleased
    ):
        from ._gpu_ops import gpu_add_inplace

        gpu_add_inplace(existing, delta)
        return existing
    with set_grad_enabled(create_graph):
        return existing + delta


def run_tape_backward(
    outputs: Sequence["Tensor"],
    grad_outputs: Sequence["Tensor | None"] | None = None,
    *,
    inputs: Sequence["Tensor"] | None = None,
    retain_graph: bool | None = None,
    create_graph: bool = False,
    accumulate_leaf_grads: bool = True,
    allow_unused: bool = False,
) -> tuple["Tensor | None", ...]:
    """Execute topological reverse-mode AD across arbitrary Tensor DAGs and static Plan boundaries."""
    from ._tensor import Tensor

    if retain_graph is None:
        retain_graph = bool(create_graph)

    out_list = list(outputs)
    if not out_list:
        raise ValueError("backward/grad requires at least one output Tensor")

    seeds: list[Tensor] = []
    if grad_outputs is None:
        for out in out_list:
            if out.numel() != 1:
                raise ValueError("grad can be implicitly created only for scalar outputs")
            seeds.append(_ones_like_seed(out))
    else:
        if len(grad_outputs) != len(out_list):
            raise ValueError("grad_outputs length must match outputs length")
        for out, g in zip(out_list, grad_outputs):
            if g is None:
                if out.numel() != 1:
                    raise ValueError("None grad_output is only valid for scalar outputs")
                seeds.append(_ones_like_seed(out))
            else:
                if not isinstance(g, Tensor) or g.shape != out.shape or g.device != out.device:
                    raise ValueError("grad_output must be a Tensor matching output shape and device")
                seeds.append(g if create_graph else g.detach())

    # Build reverse topological post-order over reachable Tensors
    visited: set[int] = set()
    topo: list[Tensor] = []

    def _dfs(t: Tensor) -> None:
        tid = id(t)
        if tid in visited:
            return
        visited.add(tid)
        node = getattr(t, "_grad_fn", None)
        if node is not None:
            if node.backward_fn is None:
                raise RuntimeError(
                    "Trying to backward through the graph a second time after intermediate buffers were freed. "
                    "Specify retain_graph=True if you need to backward through the graph multiple times."
                )
            for child in node.inputs:
                if child is not None and child.requires_grad:
                    _dfs(child)
        topo.append(t)

    for out in out_list:
        if not out.requires_grad:
            raise RuntimeError("element of tensors does not require grad and does not have a grad_fn")
        _dfs(out)

    from contextlib import nullcontext
    from infernux import compute

    has_checkpoint = any(getattr(getattr(t, "_grad_fn", None), "name", "") == "checkpoint" for t in topo)
    has_gpu_tape = any(t.device == "gpu" for t in out_list) and not has_checkpoint
    cotangents: dict[int, Tensor] = {}
    tensor_by_id: dict[int, Tensor] = {id(t): t for t in topo}
    target_ids = {id(inp) for inp in inputs} if inputs is not None else None
    static_plan_batches: dict[int, tuple[Any, list[Any]]] = {}

    group_trigger_tid: dict[int, int] = {}
    for t in reversed(topo):
        node_chk = getattr(t, "_grad_fn", None)
        if node_chk is not None and node_chk.group is not None:
            group_trigger_tid[id(node_chk.group)] = id(t)

    with (compute._record_commands() if has_gpu_tape else nullcontext()):
        for out, seed in zip(out_list, seeds):
            oid = id(out)
            cotangents[oid] = _accumulate_grad(cotangents.get(oid), seed, create_graph=create_graph)  # type: ignore[assignment]

        for t in reversed(topo):
            tid = id(t)
            node: _GradNode | None = getattr(t, "_grad_fn", None)
            if node is not None and node.group is not None:
                grp = node.group
                if group_trigger_tid.get(id(grp)) != tid:
                    continue
                if not any(cotangents.get(sid) is not None for sid in grp.output_ids):
                    continue
                grad_outs = tuple(
                    cotangents[sid]
                    if sid in cotangents
                    else Tensor.zeros(shp, dtype=dt, device=dev)
                    for sid, (shp, dt, dev) in zip(grp.output_ids, grp.output_metas)
                )
                with set_grad_enabled(create_graph):
                    in_grads = grp.invoke(grad_outs)
                for inp, g_in in zip(grp.inputs, in_grads):
                    if inp is not None and inp.requires_grad and g_in is not None:
                        if g_in.shape != inp.shape:
                            g_in = _unbroadcast(g_in, inp.shape, create_graph=create_graph)
                        if g_in._dtype_desc != inp._dtype_desc:
                            g_in = g_in.to(dtype=inp._dtype_desc)
                        iid = id(inp)
                        cotangents[iid] = _accumulate_grad(cotangents.get(iid), g_in, create_graph=create_graph)  # type: ignore[assignment]
                if not retain_graph:
                    grp.release()
                continue

            g_out = cotangents.get(tid)
            if g_out is None:
                continue
            if node is not None and node.backward_fn is not None:
                with set_grad_enabled(create_graph):
                    in_grads = node.backward_fn(g_out)
                if not isinstance(in_grads, tuple):
                    in_grads = (in_grads,)
                for inp, g_in in zip(node.inputs, in_grads):
                    if inp is not None and inp.requires_grad and g_in is not None:
                        if g_in.shape != inp.shape:
                            g_in = _unbroadcast(g_in, inp.shape, create_graph=create_graph)
                        if g_in._dtype_desc != inp._dtype_desc:
                            g_in = g_in.to(dtype=inp._dtype_desc)
                        iid = id(inp)
                        cotangents[iid] = _accumulate_grad(cotangents.get(iid), g_in, create_graph=create_graph)  # type: ignore[assignment]
                if not retain_graph:
                    node.release()
            elif (t._run is not None or t._loss is not None) and not create_graph:
                # Accumulate gradients at compiled plan boundaries.
                seed = g_out.detach()
                if t._loss is not None and t.shape == ():
                    seed = seed.reshape(())
                run, cot = t._backward_source(seed)
                rid = id(run)
                if rid not in static_plan_batches:
                    static_plan_batches[rid] = (run, [])
                static_plan_batches[rid][1].append(cot)

    # Evaluate reached compiled plans in topological order on each device.
    if static_plan_batches:
        from ._plan import _reverse_runs

        by_device: dict[str, list[tuple[Any, Any]]] = {}
        for run, cots in static_plan_batches.values():
            dev = str(run.plan.device)
            bucket = by_device.setdefault(dev, [])
            for cot in cots:
                bucket.append((run, cot))

        def _collect_upstream_eager_operands(sources_list: list[tuple[Any, Any]]) -> list[Tensor]:
            seen_runs: set[int] = set()
            seen_ops: set[int] = set()
            found: list[Tensor] = []
            stack = [r for r, _ in sources_list]
            while stack:
                cur = stack.pop()
                if id(cur) in seen_runs or cur.inputs is None:
                    continue
                seen_runs.add(id(cur))
                for op in cur.inputs:
                    if not getattr(op, "requires_grad", False):
                        continue
                    if op._run is not None:
                        stack.append(op._run)
                    elif getattr(op, "_grad_fn", None) is not None and id(op) not in seen_ops:
                        seen_ops.add(id(op))
                        found.append(op)
            return found

        for dev_sources in by_device.values():
            eager_bridges = _collect_upstream_eager_operands(dev_sources)
            if target_ids is not None and not accumulate_leaf_grads:
                req_list: list[Tensor] = []
                req_seen: set[int] = set()
                for cand in (*(inputs or ()), *eager_bridges):
                    if id(cand) not in req_seen and getattr(cand, "requires_grad", False):
                        req_seen.add(id(cand))
                        req_list.append(cand)
                if req_list:
                    grads = _reverse_runs(dev_sources, inputs=tuple(req_list), allow_unused=True)
                    bridge_outs: list[Tensor] = []
                    bridge_grads: list[Tensor] = []
                    for cand, g in zip(req_list, grads):
                        if g is None:
                            continue
                        if getattr(cand, "_grad_fn", None) is not None and (target_ids is None or id(cand) not in target_ids):
                            bridge_outs.append(cand)
                            bridge_grads.append(g)
                        else:
                            cotangents[id(cand)] = _accumulate_grad(cotangents.get(id(cand)), g, create_graph=False)  # type: ignore[assignment]
                    if bridge_outs:
                        sub_grads = run_tape_backward(
                            bridge_outs,
                            bridge_grads,
                            retain_graph=retain_graph,
                            create_graph=False,
                            inputs=inputs,
                            allow_unused=True,
                            accumulate_leaf_grads=False,
                        )
                        for inp, sg in zip(inputs or (), sub_grads):
                            if sg is not None:
                                cotangents[id(inp)] = _accumulate_grad(cotangents.get(id(inp)), sg, create_graph=False)  # type: ignore[assignment]
                    continue

            _reverse_runs(dev_sources)
            if eager_bridges:
                bridge_outs = []
                bridge_grads = []
                for eb in eager_bridges:
                    if eb._grad is not None:
                        bridge_outs.append(eb)
                        bridge_grads.append(eb._grad)
                        eb._grad = None
                if bridge_outs:
                    run_tape_backward(
                        bridge_outs,
                        bridge_grads,
                        retain_graph=retain_graph,
                        create_graph=False,
                        inputs=inputs,
                        allow_unused=True,
                        accumulate_leaf_grads=accumulate_leaf_grads,
                    )

    if accumulate_leaf_grads:
        for tid, t in tensor_by_id.items():
            is_leaf = getattr(t, "_grad_fn", None) is None and t._run is None and t._loss is None
            if not is_leaf or not t.requires_grad:
                continue
            if target_ids is not None and tid not in target_ids:
                continue
            g = cotangents.get(tid)
            if g is not None:
                t._grad = _accumulate_grad(t._grad, g, create_graph=create_graph)

    if inputs is not None:
        result: list[Tensor | None] = []
        for inp in inputs:
            g = cotangents.get(id(inp))
            if g is None:
                if not allow_unused:
                    raise RuntimeError(
                        "One of the differentiated Tensors appears to not have been used in the graph. "
                        "Set allow_unused=True if this is desired."
                    )
                result.append(None)
            else:
                result.append(g)
        return tuple(result)
    return ()


def _unbroadcast(grad: "Tensor", target_shape: tuple[int, ...], *, create_graph: bool) -> "Tensor":
    """Sum out broadcasted leading and singleton dimensions so ``grad.shape == target_shape``."""
    if grad.shape == target_shape:
        return grad
    if not create_graph and grad.device == "gpu":
        from ._gpu_ops import gpu_reduce_axis

        g = grad.detach()
        lead = g.ndim - len(target_shape)
        if lead > 0:
            g = gpu_reduce_axis(g, tuple(range(lead)), 0, keepdim=False)
        if g.ndim > 0:
            singleton_axes = tuple(ax for ax, (gs, ts) in enumerate(zip(g.shape, target_shape)) if ts == 1 and gs != 1)
            if singleton_axes:
                g = gpu_reduce_axis(g, singleton_axes, 0, keepdim=True)
        return g.reshape(target_shape) if g.shape != target_shape else g
    if not create_graph:
        from ._tensor import Tensor

        arr = grad.detach().cpu().numpy().astype(np.float32)
        while arr.ndim > len(target_shape):
            arr = np.sum(arr, axis=0)
        if hasattr(arr, "shape") and arr.ndim > 0:
            for axis, (gs, ts) in enumerate(zip(arr.shape, target_shape)):
                if ts == 1 and gs != 1:
                    arr = np.sum(arr, axis=axis, keepdims=True)
        arr = np.asarray(arr, dtype=np.float32).reshape(target_shape)
        return Tensor(arr, dtype=grad._dtype_desc, device=grad.device)
    with set_grad_enabled(create_graph):
        g = grad
        while g.ndim > len(target_shape):
            g = g.sum(dim=0, keepdim=False)
        for axis, (gs, ts) in enumerate(zip(g.shape, target_shape)):
            if ts == 1 and gs != 1:
                g = g.sum(dim=axis, keepdim=True)
        if g.shape != target_shape:
            g = g.reshape(target_shape)
        return g
