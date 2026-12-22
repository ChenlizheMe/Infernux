"""First-order and higher-order differentiation of NN values."""

from ._autograd_tape import run_tape_backward
from ._jvp import jvp
from ._tensor import Tensor


def grad(
    outputs,
    inputs,
    grad_outputs=None,
    retain_graph=None,
    create_graph: bool = False,
    only_inputs: bool = True,
    allow_unused=None,
    is_grads_batched: bool = False,
    materialize_grads: bool = False,
):
    """Return the sum of the vector-Jacobian products for the requested inputs.

    Supports compiled plans and eager tensor graphs. Set `create_graph=True`
    to differentiate the result. Existing `.grad` values are left untouched.
    """
    if is_grads_batched or only_inputs is not True:
        raise NotImplementedError("grad requires unbatched grad_outputs and only_inputs=True")
    if allow_unused is None:
        allow_unused = materialize_grads
    if materialize_grads and not allow_unused:
        raise ValueError("materialize_grads requires allow_unused=True")

    outputs = (outputs,) if isinstance(outputs, Tensor) else tuple(outputs)
    inputs = (inputs,) if isinstance(inputs, Tensor) else tuple(inputs)
    if not outputs or any(not isinstance(value, Tensor) for value in outputs):
        raise TypeError("grad outputs must be a Tensor or a nonempty sequence of Tensors")
    if not inputs or any(not isinstance(value, Tensor) for value in inputs):
        raise TypeError("grad inputs must be a Tensor or a nonempty sequence of Tensors")
    if any(not value.requires_grad for value in inputs):
        raise RuntimeError("grad inputs must require gradients")

    if grad_outputs is None:
        grad_seeds = (None,) * len(outputs)
    elif isinstance(grad_outputs, Tensor):
        grad_seeds = (grad_outputs,)
    else:
        grad_seeds = tuple(grad_outputs)
    if len(outputs) != len(grad_seeds):
        raise ValueError("grad_outputs must provide one seed per output")

    uses_tape = (
        create_graph
        or retain_graph
        or any(getattr(o, "_grad_fn", None) is not None for o in outputs)
        or any(getattr(i, "_grad_fn", None) is not None for i in inputs)
    )
    if uses_tape:
        gradients = run_tape_backward(
            outputs,
            grad_seeds,
            inputs=inputs,
            retain_graph=retain_graph,
            create_graph=bool(create_graph),
            accumulate_leaf_grads=False,
            allow_unused=bool(allow_unused),
        )
    else:
        if any(value._run is not None or value._loss is not None for value in inputs):
            raise NotImplementedError("static Plan grad inputs must be leaf Tensors or Parameters")
        from ._plan import _reverse_runs

        sources = tuple(value._backward_source(seed) for value, seed in zip(outputs, grad_seeds))
        gradients = _reverse_runs(sources, inputs=inputs, allow_unused=allow_unused)

    if materialize_grads:
        from .functional import zeros_like

        return tuple(zeros_like(value) if gradient is None else gradient for value, gradient in zip(inputs, gradients))
    return gradients


__all__ = ["grad", "jvp"]
