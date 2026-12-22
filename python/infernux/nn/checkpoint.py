"""Gradient checkpointing by recomputing forward segments during backward."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext

from ._autograd_tape import _GradNode, attach_grad_fn, run_tape_backward
from ._grad import is_grad_enabled, no_grad, set_grad_enabled
from ._tensor import Tensor


def _capture_all_rng_state():
    import random
    import numpy as np
    from ._random import _current_random_state

    stream = _current_random_state()
    return (
        random.getstate(),
        np.random.get_state(),
        (stream, stream.get_state()),
    )


def _restore_all_rng_state(state) -> None:
    import random
    import numpy as np

    py_state, np_state, inx_state = state
    random.setstate(py_state)
    np.random.set_state(np_state)
    stream, words = inx_state
    stream.set_state(words)


def checkpoint(function: Callable, *args, use_reentrant: bool = False, preserve_rng_state: bool = True, **kwargs):
    """Run ``function(*args, **kwargs)`` without storing intermediate activations, recomputing in backward."""
    if use_reentrant:
        raise NotImplementedError("checkpoint(use_reentrant=True) is not supported; pass use_reentrant=False")
    tensor_positions = [i for i, a in enumerate(args) if isinstance(a, Tensor)]
    tensor_inputs = [args[i] for i in tensor_positions]

    fwd_rng_state = _capture_all_rng_state() if preserve_rng_state else None
    with no_grad():
        detached_args = [a.detach() if isinstance(a, Tensor) else a for a in args]
        out = function(*detached_args, **kwargs)

    if not is_grad_enabled() or not any(t.requires_grad for t in tensor_inputs):
        return out

    def _recompute_grads(grad_outputs: tuple[Tensor, ...], out_indices: tuple[int, ...]) -> tuple[Tensor | None, ...]:
        fresh_inputs: list[Tensor] = []
        recompute_args = list(args)
        for pos in tensor_positions:
            orig = args[pos]
            leaf = orig.detach()
            leaf.requires_grad = orig.requires_grad
            fresh_inputs.append(leaf)
            recompute_args[pos] = leaf

        from ._random import _using_random_state
        rng_scope = (_using_random_state(fwd_rng_state[2][0])
                     if fwd_rng_state is not None else nullcontext())
        with rng_scope:
            caller_rng_state = _capture_all_rng_state() if fwd_rng_state is not None else None
            if fwd_rng_state is not None:
                _restore_all_rng_state(fwd_rng_state)
            try:
                with set_grad_enabled(True):
                    recomputed = function(*recompute_args, **kwargs)
            finally:
                if caller_rng_state is not None:
                    _restore_all_rng_state(caller_rng_state)

        active_pairs = [(idx, leaf) for idx, leaf in enumerate(fresh_inputs) if leaf.requires_grad]
        if not active_pairs:
            return (None,) * len(tensor_inputs)

        if isinstance(recomputed, Tensor):
            rec_tensors = (recomputed,)
        else:
            seq = tuple(recomputed)
            rec_tensors = tuple(seq[i] for i in out_indices)

        create_g = any(g.requires_grad for g in grad_outputs)
        grads = run_tape_backward(
            rec_tensors,
            grad_outputs,
            inputs=[leaf for _, leaf in active_pairs],
            retain_graph=False,
            create_graph=create_g,
            accumulate_leaf_grads=False,
            allow_unused=True,
        )
        full_grads: list[Tensor | None] = [None] * len(tensor_inputs)
        for (idx, _), g in zip(active_pairs, grads):
            full_grads[idx] = g
        return tuple(full_grads)

    if isinstance(out, Tensor):
        return attach_grad_fn(
            out,
            tensor_inputs,
            lambda grad_out: _recompute_grads((grad_out,), (0,)),
            name="checkpoint",
        )

    if isinstance(out, (tuple, list)):
        out_seq = list(out)
        for out_idx, item in enumerate(out_seq):
            if isinstance(item, Tensor):
                cloned = item.clone()
                cloned.requires_grad = True
                cloned._grad_fn = _GradNode(
                    tuple(tensor_inputs),
                    lambda grad_out, _idx=out_idx: _recompute_grads((grad_out,), (_idx,)),
                    name=f"checkpoint_{out_idx}",
                )
                out_seq[out_idx] = cloned
        return tuple(out_seq) if isinstance(out, tuple) else out_seq

    return out


def checkpoint_sequential(functions: Sequence[Callable], segments: int, input_tensor: Tensor) -> Tensor:
    """Apply activation checkpointing across ``segments`` contiguous chunks of ``functions``."""
    funcs = list(functions)
    if segments <= 0:
        raise ValueError("segments must be a positive integer")
    n = len(funcs)
    if n == 0:
        return input_tensor
    seg_size = max(1, (n + segments - 1) // segments)
    x = input_tensor
    for start in range(0, n, seg_size):
        chunk = funcs[start : start + seg_size]

        def _run_chunk(inp: Tensor, _chunk=chunk) -> Tensor:
            cur = inp
            for fn in _chunk:
                cur = fn(cur)
            return cur

        if start + seg_size < n:
            x = checkpoint(_run_chunk, x)
        else:
            x = _run_chunk(x)
    return x
