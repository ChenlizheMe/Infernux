"""Differentiation of InxPhyGPU's production rigid-body operators."""

from __future__ import annotations

from math import prod
from typing import TYPE_CHECKING, NamedTuple
from weakref import WeakKeyDictionary

from infernux import compute
from infernux.lib import Physics as _CppPhysics
from infernux.nn._autograd_tape import attach_multi_output_grad_fn, is_grad_enabled
from infernux.nn._tensor import Tensor

if TYPE_CHECKING:
    from infernux.lib._Infernux import _RecordedConstraintWorld


_kernel_cache = WeakKeyDictionary()


def _kernels(host, contact_mode):
    variants = _kernel_cache.setdefault(host, {})
    kernels = variants.get(contact_mode)
    if kernels is None:
        if contact_mode is None:
            kernels = _CppPhysics._scene_rigid_step_kernels(host)
        else:
            kernels = _CppPhysics._contact_force_adjoint_kernels(host, contact_mode == "coulomb")
        variants[contact_mode] = kernels
    return kernels


def _bindings(host, values, *, capture=False):
    buffers, copies = [], []
    for value in values:
        source = value._contiguous_for_op()._data
        if capture or source._byte_offset:
            target = compute.Buffer._empty(shape=value.shape, dtype=source.dtype, device="gpu", host=host)
            copies.append((source._native, target._native, source._byte_offset, 0, target.nbytes))
            buffers.append(target)
        else:
            buffers.append(source)
    if copies:
        compute._queue_gpu_copies(host, copies)
    return tuple(buffers)


def _dispatch(kernel, host, inputs, shapes, count):
    reads = _bindings(host, inputs)
    writes = tuple(compute.Buffer._empty(shape=shape, device="gpu", host=host) for shape in shapes)
    buffers = reads + writes
    native_buffers = tuple(buffer._native for buffer in buffers)
    read_sizes = tuple(4 * prod(value.shape) for value in inputs)
    write_sizes = tuple(buffer.nbytes for buffer in writes)
    slices = tuple((0, size) for size in read_sizes + write_sizes)
    proof = (
        tuple((i, 0, size) for i, size in enumerate(read_sizes)),
        tuple((i, 0, size) for i, size in enumerate(write_sizes, start=len(reads))),
    )
    groups = (count + 63) // 64
    width = min(groups, 65535)
    height = (groups + width - 1) // width
    access = ("read",) * len(reads) + ("write",) * len(writes)
    stream = compute._command_stream(host)
    stream["dispatches"].append((kernel, native_buffers, access, b"", width, height, 1, proof, None, slices))
    stream["referenced"].update(map(id, native_buffers))
    compute._record_activity()
    if compute._recording_depth() == 0:
        if compute._coalesce_depth() == 0:
            compute.flush(host)
        else:
            compute._maybe_flush_coalesced_streams()
    return tuple(Tensor._from_buffer(storage, shape) for storage, shape in zip(writes, shapes, strict=True))


def _require_gpu_tensors(operation, values):
    if any(not isinstance(value, Tensor) or value.device != "gpu" or value.deferred for value in values):
        raise TypeError(f"{operation} requires concrete GPU Tensors")
    compute.assert_runtime_owner_thread()
    host = values[0]._data._host
    if any(int(value._data._host.identity) != int(host.identity) for value in values):
        raise ValueError(f"{operation} inputs must belong to the same compute host")
    return host


def _apply(operator, host, kernels, values, output_shapes, input_count):
    forward, backward = kernels
    count = values[0].shape[0]
    inputs = values[:input_count]
    if not is_grad_enabled() or not any(value.requires_grad for value in inputs):
        return _dispatch(forward, host, values, output_shapes, count)
    # A Tensor may wrap a writable compute.Buffer. Preserve the values read
    # by the forward pass, including writes already recorded on this queue.
    saved = tuple(Tensor._from_buffer(buffer, value.shape)
                  for buffer, value in zip(_bindings(host, values, capture=True), values, strict=True))
    outputs = _dispatch(forward, host, saved, output_shapes, count)
    gradient_shapes = tuple(value.shape for value in inputs)

    def vjp(seeds):
        if is_grad_enabled():
            raise NotImplementedError(f"{operator} supports first-order gradients")
        return _dispatch(backward, host, saved + seeds, gradient_shapes, count)

    return attach_multi_output_grad_fn(outputs, inputs, vjp, name=operator, saved=saved)


class ConstraintGradients(NamedTuple):
    """Resident VJP outputs and the convergence report for one substep."""

    generalized_force: Tensor
    reference_acceleration: Tensor
    diagnostics: compute.Buffer


class RecordedConstraintStep:
    """Immutable contact linearizations from one accepted InxPhyGPU fixed tick."""

    __slots__ = ("_native",)

    def __init__(self, native: _RecordedConstraintWorld):
        self._native = native

    @staticmethod
    def record(enabled: bool = True) -> None:
        """Request snapshots at subsequent fixed ticks in the current GPU world."""
        _CppPhysics._record_constraint_tape(enabled)

    @classmethod
    def latest(cls) -> RecordedConstraintStep | None:
        """Return the current world's latest accepted recording, if available."""
        native = _CppPhysics._latest_constraint_step()
        return None if native is None else cls(native)

    @property
    def fixed_step(self) -> int:
        return self._native.fixed_step

    @property
    def substep_count(self) -> int:
        return self._native.substep_count

    @property
    def dofs(self) -> int:
        return self._native.dofs

    def vjp(self, substep: int, seed: Tensor, *, iterations: int = 64,
            tolerance: float = 1e-5) -> ConstraintGradients:
        """Backpropagate solved-acceleration sensitivity through an accepted substep.

        The float32 GPU seed and generalized-force gradient use the solver's
        DOF order. The reference gradient is with respect to an additive acceleration
        target for each compact constraint row, with zeros in unused rows.
        Mass, the Jacobian and the recorded contact
        region (including Coulomb bounds) are held fixed. The implicit derivative
        solves stationarity and the active constraint laws at the recorded state.
        Its accuracy against the finite AVBD sweeps depends on their convergence.

        The GPU report contains four uint32 words: status (1 converged,
        2 tolerance not met, 3 breakdown), update count, and the float32 bit
        patterns of the squared KKT residual and squared seed norms. The residual
        includes both momentum and constraint equations of the adjoint solve.
        """
        host = _require_gpu_tensors("Constraint adjoint", (seed,))
        if seed.shape != (self.dofs,) or seed.dtype_info.name != "float32":
            raise ValueError("Constraint adjoint seed requires a float32 vector with one value per DOF")
        captured, = _bindings(host, (seed,), capture=True)
        batch, force, reference, diagnostics = self._native.prepare_adjoint(
            host, substep, captured._native, iterations, tolerance)
        stream = compute._command_stream(host)
        compute._seal_commands(stream)
        stream["pending"].append(compute._PreparedCommands(batch, int(host.identity)))
        compute._record_activity()
        if compute._recording_depth() == 0 and compute._coalesce_depth() == 0:
            compute.flush(host)

        def tensor(storage, shape):
            view = compute.Buffer._wrap_native(storage, shape=shape, readonly=True, host=host)
            return Tensor._from_buffer(view, shape)

        report = compute.Buffer._wrap_native(diagnostics, shape=(4,), readonly=True, host=host)
        return ConstraintGradients(tensor(force, seed.shape), tensor(reference, (self._native.row_capacity,)), report)


def differentiable_rigid_step(
    qpos: Tensor, qvel: Tensor, solved_acceleration: Tensor, body_parameters: Tensor, frozen_axes: Tensor,
) -> tuple[Tensor, Tensor]:
    """Apply InxPhyGPU's rigid-body advance to resident GPU state and solved acceleration.

    Rows of `qpos` are body-origin xyz and quaternion wxyz. Rows of `qvel`
    and `solved_acceleration` are world-space origin xyz and local angular xyz.
    `body_parameters` is one float32 row per body with local center of mass
    xyz, linear and angular speed limits, and the timestep in seconds.
    `frozen_axes` is uint32, with xyz translation bits 0–2 and xyz world
    rotation bits 3–5. Quaternions must be nonzero.

    Gradients flow to poses, velocities, and the supplied acceleration. The
    acceleration already includes any constraint solve and scene damping.
    Body parameters, frozen axes, contacts, and sleep decisions are fixed.
    The adjoint supports first-order derivatives.
    """
    values = (qpos, qvel, solved_acceleration, body_parameters, frozen_axes)
    host = _require_gpu_tensors("differentiable_rigid_step", values)
    count = qpos.shape[0] if qpos.ndim else 0
    if not 0 < count <= (2**32 - 1) // 7:
        raise ValueError("differentiable_rigid_step requires a nonempty uint32-addressable body batch")
    expected = ((count, 7), (count, 6), (count, 6), (count, 6), (count,))
    if tuple(value.shape for value in values) != expected:
        raise ValueError(f"differentiable_rigid_step expects shapes {expected}")
    if tuple(value._dtype_desc.name for value in values) != ("float32",) * 4 + ("uint32",):
        raise TypeError("differentiable_rigid_step expects float32 state and uint32 frozen axes")
    if body_parameters.requires_grad:
        raise ValueError("rigid-body configuration is constant for this adjoint")
    return _apply("inxphygpu_rigid_step", host, _kernels(host, None), values, expected[:2], 3)


def differentiable_contact_force(
    residual: Tensor, diagonal: Tensor, coefficients: Tensor, *, mode: str,
) -> Tensor:
    """Evaluate InxPhyGPU's local contact force and its first-order VJP.

    Inputs are float32 GPU tensors of shape (contacts, 6), ordered normal,
    two sliding directions, spin and two rolling directions. Each residual
    is J*a - reference. Active diagonals are positive. Pad unused axes
    at the end with zero diagonals and coefficients.

    For `mode="coulomb"`, coefficients store the fixed Coulomb force bound
    at index 1 for the sliding pair and at indices 3–5 for scalar friction.
    For `mode="elliptic"`, index 0 is the normal cone coefficient and the
    remaining entries are the friction scales per active axis.

    Gradients flow to the residual, diagonal and supplied coefficients
    within the current contact region. The axis layout is held fixed.
    """
    if mode not in ("coulomb", "elliptic"):
        raise ValueError("contact force mode must be 'coulomb' or 'elliptic'")
    values = (residual, diagonal, coefficients)
    host = _require_gpu_tensors("differentiable_contact_force", values)
    shape = residual.shape
    if (residual.ndim != 2 or shape[1] != 6 or not 0 < shape[0] <= (2**32 - 1) // 6
            or any(value.shape != shape for value in values[1:])):
        raise ValueError("differentiable_contact_force requires equal (contacts, 6) shapes")
    if any(value._dtype_desc.name != "float32" for value in values):
        raise TypeError("differentiable_contact_force requires float32 inputs")
    return _apply("inxphygpu_contact_force", host, _kernels(host, mode), values, (shape,), 3)[0]
