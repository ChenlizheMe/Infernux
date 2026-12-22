"""Kernel preparation, deferred startup prepares, and reusable native Work recipes."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

from infernux.engine.runtime_dispatch import assert_runtime_owner_thread

from . import compute as _c
from .compute import (
    ComputeCapabilityError,
    Kernel,
    _BoundKernel,
    _PreparedCommands,
    _command_stream,
    _deferred_prepare_state,
    _discard_buffer_launches,
    _drain_commands,
    _fail_command_stream,
    _flush_commands,
    _gpu_works,
    _remove_empty_stream,
    _seal_commands,
)


@contextmanager
def defer_prepares():
    """Capture prepare requests so a host can materialize them over later frames."""
    stack = getattr(_deferred_prepare_state, "stack", None)
    if stack is None:
        stack = []
        _deferred_prepare_state.stack = stack
    pending = []
    stack.append(pending)
    try:
        yield pending
    finally:
        if not stack or stack[-1] is not pending:
            raise RuntimeError("inx.compute deferred prepare scopes must be nested")
        stack.pop()


def prepare(
    declaration: Kernel,
    params,
    *grid: int,
    push_constants: bytes = b"",
    autodiff_mode="none",
    gradient_parameters=(),
) -> None:
    """Compile one specialization and create its native pipelines without dispatching it.

    Call this from an owning component's preparation/start boundary when the
    first gameplay interaction must not pay compiler or pipeline creation
    cost. Argument values are not uploaded and authored kernel code is not
    executed; the following :func:`launch` remains the first data operation.
    For local differentiation, use ``autodiff_mode='forward'`` or
    ``autodiff_mode='reverse'`` and list the positions with derivative buffers
    in ``gradient_parameters``.
    """
    if not isinstance(declaration, Kernel):
        raise TypeError("inx.compute.prepare requires an @inx.compute.kernel declaration")
    if not isinstance(params, tuple):
        raise TypeError("inx.compute.prepare params must be a tuple")
    params, _grid_override, _pc = _c._unpack_launch_params(declaration, params, grid, push_constants)
    gradient_parameters = tuple(gradient_parameters)
    stack = getattr(_deferred_prepare_state, "stack", None)
    if stack:
        if any(isinstance(value, _c.Buffer) and getattr(value, "_native", None) is not None for value in params):
            assert_runtime_owner_thread()
        # Keep the exact declaration and buffer identities alive until the
        # owner-thread startup queue materializes this specialization.
        stack[-1].append((declaration, params, autodiff_mode, gradient_parameters))
        return
    _prepare_now(declaration, params, autodiff_mode, gradient_parameters)


def _unpack_work_operation(entry):
    if not isinstance(entry, tuple) or len(entry) not in (2, 3):
        raise TypeError("compute work operations must be (Kernel, params) or (Kernel, params, options)")
    declaration = entry[0]
    params = entry[1]
    options = entry[2] if len(entry) == 3 else None
    if options is not None and not isinstance(options, dict):
        raise TypeError("compute work operation options must be a dict")
    opts = {} if options is None else dict(options)
    unknown = set(opts) - {"autodiff_mode", "gradients", "grid", "push_constants"}
    if unknown:
        raise TypeError(f"Unknown compute work operation options: {sorted(unknown)}")
    autodiff_mode = opts.get("autodiff_mode", "none")
    raw_grads = opts.get("gradients")
    gradients = None if raw_grads is None else {int(k): _c._coerce_compute_param(v) for k, v in dict(raw_grads).items()}
    grid = tuple(opts.get("grid", ()))
    push_constants = opts.get("push_constants", b"")
    if not isinstance(declaration, Kernel) or not isinstance(params, tuple):
        raise TypeError("compute work operations must contain a Kernel and a params tuple")
    unpacked_params, grid_override, pc_bytes = _c._unpack_launch_params(
        declaration, params, grid, push_constants
    )
    return declaration, unpacked_params, autodiff_mode, gradients, grid_override, pc_bytes


def prepare_continuation(declaration: Kernel, params):
    """Cold prepare a CPU/Vulkan work item for budgeted, cross-frame execution.

    The returned fixed-signature program exposes submit(params,
    finish_within_frames=..., budget=...). Output parameters are layout
    prototypes: completed readonly Buffers appear by name in request.result.
    CPU inputs are snapshotted at submission. GPU inputs retain their accepted
    value or the value of their preceding writer in an automatic engine callback.
    Later writers preserve that value through the common FIFO.
    """
    from ._work import Continuation
    if isinstance(declaration, Kernel) and declaration._slang_source is not None:
        raise TypeError(f"Native Slang entry '{declaration.__qualname__}' requires a whole dispatch; use prepare_work")
    return Continuation(declaration, params)


def _prepare_now(declaration: Kernel, params, autodiff_mode="none", gradient_parameters=()) -> None:
    request = {"autodiff_mode": autodiff_mode, "gradient_parameters": gradient_parameters}
    if isinstance(declaration, _BoundKernel):
        declaration._resolve(params, **request)
    else:
        declaration._executable(params, **request)


@dataclass(slots=True)
class _PendingKernelPrepare:
    declaration: Kernel
    key: tuple
    host: object
    params: tuple
    request: object
    ticket: object

    def finish(self) -> bool:
        if not self.ticket.done:
            return False
        assert_runtime_owner_thread()
        declaration = self.declaration
        with declaration._lock:
            if self.key in declaration._executables:
                return True
            with declaration._compilation_errors():
                result = self.ticket.result()
                if result is None:
                    raise RuntimeError("GPU preparation was canceled before pipeline creation")
                artifact = self.request.finish(result)
            declaration._install_executable(self.key, artifact, self.host, self.params)
        return True

    def cancel(self):
        self.ticket.cancel()


class Work:
    """A fixed native resource/program recipe, not an executor or ready result.

    Create with :func:`prepare_work`. Private storage is cloned per native
    instance without copying prototype contents. External CPU values are
    captured and GPU resources pinned; input ports require complete writers
    supplied by the eventual caller.
    """

    def __init__(self, native, host):
        self._native, self._host = native, host
        self._device = "cpu" if host is None else "gpu"
        self._ports = tuple(native.ports)
        _gpu_works.add(self)

    @property
    def closed(self) -> bool:
        return self._native is None

    @property
    def device(self) -> str:
        return self._device

    @property
    def inputs(self) -> tuple[str, ...]:
        return tuple(port[0] for port in self._ports if port[4])

    @property
    def outputs(self) -> tuple[str, ...]:
        return tuple(port[0] for port in self._ports if not port[4])

    def _require_open(self):
        if self.closed:
            raise RuntimeError("compute work is closed")
        assert_runtime_owner_thread()
        return self._native

    def close(self) -> None:
        if self.closed:
            return
        assert_runtime_owner_thread()
        self._native = self._host = None
        _gpu_works.discard(self)


def _admit_work_arguments(host, updates) -> None:
    """Use the original FIFO for one cold upload-only packet, never inference."""
    if not updates:
        return
    stream = _command_stream(host)
    packet = None
    try:
        _seal_commands(stream)
        packet = _PreparedCommands(host.prepare_batch((), updates), int(host.identity))
        stream["pending"].append(packet)
        _drain_commands(stream, block=True, until=packet)
        _remove_empty_stream(stream)
    except Exception as error:
        _fail_command_stream(stream, error)
        raise
    finally:
        packet = host = updates = None


def prepare_work(operations, *, private_buffers=(), inputs=None, outputs=None) -> Work:
    """Freeze finite ``(Kernel, params_tuple)`` operations without running them.

    CPU work uses proved flat scalar row kernels and durable native code. GPU
    work uses a compiler row proof or a whole Slang dispatch. Slang entries
    require initialized resources, including writable
    bindings, through an input port or an earlier proven writer.
    ``private_buffers`` declares allocations to clone; logical input/output
    mappings name their exact views.
    A kernel using ``index(payload, count=count)`` can produce or consume
    the same device-counted prefix within this work. Output ports still
    require a complete writer for the entire view.
    External resources retain their actual owners and must have accepted
    producers. Their valid contents remain a caller/producer precondition.

    ShaderLib World queries run in a render graph compute pass. Bind the
    corresponding ports from ``RayTracingContext(graph).world.materials``
    with the pass's ``set_buffer`` and ``set_texture`` methods. Each pass
    captures its World publications; the numerical recipe stays reusable.

    A Work recipe driven by a graph texture can omit numeric storage and
    buffer ports. The render graph supplies the texture and dispatch extent.

    Operations may include an options dict with ``autodiff_mode``, ``gradients``,
    ``grid`` and ``push_constants``. Explicit workgroup counts apply to Slang
    entries without an inferred domain; existing trailing group parameters are
    also retained. Push constants follow the reflected byte layout.

    Cold argument initialization is ordered through the existing strict FIFO.
    This can wait for admission when that queue is full, but does not wait for
    the prepared work to execute, dispatch inference or read GPU results.
    """
    return _prepare_work(operations, private_buffers=private_buffers, inputs=inputs, outputs=outputs)


def _cpu_work_layout(value):
    """Complete contiguous scalar storage shared by CPU Work and controls."""
    import numpy as np

    if not isinstance(value, _c.Buffer):
        raise TypeError("CPU work array operands must be compute.Buffer values")
    value._require_open()
    array = value._array
    if (value.device != "cpu" or value.dtype not in ("float32", "int32", "uint32", "int64")
            or len(value.shape) != 1 or array is None or not array.flags.c_contiguous or not array.flags.aligned):
        raise ComputeCapabilityError("CPU Work requires contiguous one-dimensional scalar CPU Buffers")
    owner = array
    while isinstance(owner.base, np.ndarray):
        owner = owner.base
    address = int(array.ctypes.data)
    if value._byte_offset or address != int(owner.ctypes.data) or array.nbytes != owner.nbytes:
        raise ComputeCapabilityError("CPU Work requires complete Buffer allocations; partial views are unsupported")
    return address, int(array.nbytes), value.dtype


def _cpu_work_tensor(value):
    """Borrow only cold layout/source metadata; native recipes own runtime state."""
    from infernux.lib import _Infernux as native

    _cpu_work_layout(value)
    return native._TensorBuffer.borrow_cpu(
        value._array, list(value.shape), [1], 0, value._dtype.scalar.name,
        value.readonly or not value._array.flags.writeable)


def _prepare_cpu_work(operations, private_buffers, inputs, outputs):
    """Lower proved flat CPU kernels to the common native recipe ABI."""
    import numpy as np
    from infernux.lib import _Infernux as native
    from ._compiler.cpu_native import prepare_work_program, build_work_module

    slots, ports, kinds, lowered, programs = [], [], [], [], []
    slot_indices, arrays = {}, {}

    private_keys = {_cpu_work_layout(value) for value in private_buffers}
    if any(_cpu_work_layout(value) not in private_keys for value in (*inputs.values(), *outputs.values())):
        raise ValueError("compute work ports must name declared per-instance allocations")

    def array_slot(value, kind):
        key = _cpu_work_layout(value)
        if key not in slot_indices:
            address, size, dtype = key
            if any(size and other[1] and address < other[0] + other[1] and other[0] < address + size
                   for other in slot_indices):
                raise ComputeCapabilityError("CPU Work does not support overlapping Buffer allocation views")
            index = slot_indices[key] = len(slots)
            prototype = _cpu_work_tensor(value)
            slots.append((prototype, key in private_keys))
            kinds.append(kind)
            arrays[index] = value
        index = slot_indices[key]
        if kinds[index] != kind:
            raise TypeError("CPU Work allocation is used with conflicting scalar types")
        return index

    for op_entry in operations:
        if not isinstance(op_entry, tuple) or len(op_entry) != 2:
            raise TypeError("CPU compute work operations must contain a Kernel and a params tuple")
        declaration, params = op_entry
        if not isinstance(declaration, Kernel) or not isinstance(params, tuple):
            raise TypeError("compute work operations must contain a Kernel and a params tuple")
        params = _c._coerce_compute_params(params)
        if isinstance(declaration, _BoundKernel):
            receiver, effective = declaration._effective_params(params)
            author = declaration._declaration
        else:
            author, receiver, effective = declaration, None, params
        if author._slang_source is not None:
            raise ComputeCapabilityError("CPU Work requires the proved Python kernel body, not a GPU Slang dispatch")
        with author._compilation_errors():
            program = prepare_work_program(author.function, effective, receiver_fields=receiver)
        operands = []
        for parameter, (kind, writable) in enumerate(program._native_layout):
            value = effective[parameter]
            if kind < 4:
                index = array_slot(value, kind)
                if writable:
                    value._require_writable()
                if writable and not slots[index][1]:
                    raise ValueError("CPU Work external buffers are read-only; declare writable storage private")
            else:
                dtype = "float32" if kind == 4 else "int32"
                payload = np.asarray([value], dtype=dtype).tobytes()
                index = len(slots)
                slots.append((native._TensorBuffer.create_cpu([1], dtype, payload), False))
                kinds.append(kind)
            operands.append((index, writable))
        programs.append(program)
        lowered.append((program, tuple(effective), operands))

    if private_keys - set(slot_indices):
        raise ValueError("compute work private allocations must participate in its operations")
    for is_input, values in ((True, inputs), (False, outputs)):
        for name, value in values.items():
            ports.append((name, slot_indices[_cpu_work_layout(value)], 0, value.nbytes, is_input))
    initialized = {index for index, (_, private) in enumerate(slots) if not private}
    initialized.update(port[1] for port in ports if port[4])
    operations_with_proof = []
    for program, effective, operands in lowered:
        proof = program.continuation_plan
        names = program.parameter_names
        for parameter, name in enumerate(names):
            if name in proof.inputs and operands[parameter][0] not in initialized:
                raise ValueError(f"CPU Work reads '{name}' without an input port or prior complete writer")
        count = effective[program.domain_parameter].element_count
        extents = {extent.parameter: extent for extent in proof.resource_extents}
        complete = []
        for parameter, (index, writable) in enumerate(operands):
            if not writable:
                continue
            extent = extents.get(parameter)
            if (names[parameter] in proof.fully_written_outputs and extent is not None
                    and extent.exact_domain and arrays[index].element_count == count):
                complete.append(parameter)
                initialized.add(index)
            elif index not in initialized:
                raise ValueError(f"CPU Work partial output '{names[parameter]}' lacks initialized storage")
        operations_with_proof.append((program, operands, complete))
    if any(port[1] not in initialized for port in ports if not port[4]):
        raise ValueError("CPU Work outputs require a complete writer")
    module = build_work_module(programs)
    native_operations = [(module, "inx_cpu_" + program.cost_identity, operands,
                          program.domain_parameter, complete)
                         for program, operands, complete in operations_with_proof]
    return Work(native._CpuWorkRecipe(slots, ports, kinds, native_operations), None)


def _satisfies_work_buffer_contract(executable) -> bool:
    return all(
        binding.get("resource_kind") in ("arguments", "external_buffer")
        for _native, bindings, _threads in executable.tasks
        for binding in bindings
    )


def _prepare_work(operations, *, private_buffers, inputs, outputs, argument_ports=None, logical_slots=None):
    """Common recipe builder; invocation uniforms may be private input ports."""
    assert_runtime_owner_thread()
    argument_ports = {} if argument_ports is None else argument_ports
    logical_slots = {} if logical_slots is None else logical_slots
    operations = tuple(operations)
    private_buffers = tuple(_c._coerce_compute_param(v) for v in private_buffers)
    inputs = {} if inputs is None else {k: _c._coerce_compute_param(v) for k, v in dict(inputs).items()}
    outputs = {} if outputs is None else {k: _c._coerce_compute_param(v) for k, v in dict(outputs).items()}
    if not operations:
        raise ValueError("prepare_work requires at least one operation")
    if set(inputs) & set(outputs) or any(not isinstance(name, str) or not name for name in (*inputs, *outputs)):
        raise ValueError("compute work port names must be nonempty and unique")
    op_buf_list = []
    for entry in operations:
        if isinstance(entry, tuple) and len(entry) >= 2 and isinstance(entry[1], tuple):
            for v in entry[1]:
                cv = _c._coerce_compute_param(v)
                if isinstance(cv, _c.Buffer):
                    op_buf_list.append(cv)
            if len(entry) == 3 and isinstance(entry[2], dict) and entry[2].get("gradients"):
                for gv in dict(entry[2]["gradients"]).values():
                    cgv = _c._coerce_compute_param(gv)
                    if isinstance(cgv, _c.Buffer):
                        op_buf_list.append(cgv)
    operation_buffers = tuple(op_buf_list)
    devices = {value.device for value in (*private_buffers, *inputs.values(), *outputs.values(), *operation_buffers)
               if isinstance(value, _c.Buffer)}
    if "cpu" in devices:
        if devices != {"cpu"}:
            raise ComputeCapabilityError("compute Work buffers must use one device")
        if argument_ports or logical_slots:
            raise ComputeCapabilityError("CPU Work does not support GPU argument-port or logical-slot overrides")
        return _prepare_cpu_work(operations, private_buffers, inputs, outputs)
    for value in (*private_buffers, *inputs.values(), *outputs.values()):
        if not isinstance(value, _c.Buffer):
            raise TypeError("compute work storage and ports must be inx.compute.Buffer values")
        value._require_open()
        if value.device != "gpu" or value._native is None:
            raise ComputeCapabilityError("compute work requires native GPU storage")
    host = private_buffers[0]._host if private_buffers else _c._native_compute_host()
    if any(int(value._host.identity) != int(host.identity)
           for value in (*private_buffers, *inputs.values(), *outputs.values())):
        raise ValueError("compute work storage must belong to one host")

    def identity(value):
        # Slots describe logical endpoints. Frozen values may share storage
        # now and diverge after a later writer without becoming the same slot.
        return logical_slots.get(value._generation, id(value._native))

    private_keys = {identity(value) for value in private_buffers}
    if any(identity(value) not in private_keys for value in (*inputs.values(), *outputs.values())):
        raise ValueError("compute work ports must name declared per-instance allocations")
    slots, ports, work_dispatches, argument_updates = [], [], [], []
    argument_templates = {}
    private_views = list(private_buffers)
    slot_indices, updated = {}, set()
    uses_texture_domain = False
    executable = native_recipe = declaration = effective = task = dispatch = resource = resources = None
    updates = dispatches = None

    def slot_for(native, *, key=None, private_argument=False):
        key = id(native) if key is None else key
        if key not in slot_indices:
            slot_indices[key] = len(slots)
            slots.append((native, key in private_keys or private_argument))
        return slot_indices[key]

    try:
        # Admit older authored writes before inspecting immutable argument
        # initialization serials. Preparation never jumps ahead of that FIFO.
        _flush_commands(host, block=True)
        for operation_index, op_entry in enumerate(operations):
            declaration, params, autodiff_mode, op_gradients, grid_override, pc_bytes = _unpack_work_operation(op_entry)
            req = {}
            if autodiff_mode != "none" or op_gradients:
                req = {
                    "autodiff_mode": autodiff_mode,
                    "gradient_parameters": tuple(op_gradients or ()),
                }
            if isinstance(declaration, _BoundKernel):
                executable, effective = declaration._resolve(params, **req)
            else:
                effective = params
                executable = declaration._executable(effective, **req)
            for value in (*effective, *(op_gradients.values() if op_gradients else ())):
                if isinstance(value, _c.Buffer) and value._native is not None and identity(value) in private_keys:
                    private_views.append(value)
            if not isinstance(executable, _c._KernelExecutable) or int(executable.host.identity) != int(host.identity):
                raise ComputeCapabilityError("compute work requires compiled kernels on the same native GPU host")
            artifact = executable.artifact
            count_parameter = artifact.count_parameter
            ranged = artifact.continuation.eligible
            differentiated = artifact.autodiff_mode != "none" or bool(artifact.gradient_parameters)
            if differentiated:
                if not _satisfies_work_buffer_contract(executable):
                    raise TypeError("Differentiated compute work requires all bindings to satisfy the ComputeWork buffer contract")
                if op_gradients is None:
                    raise ValueError("Differentiated compute work operation requires explicit 'gradients' bindings")
            elif not ranged and not artifact.native_dispatch and not artifact.graph_dispatch:
                diagnostics = "; ".join(artifact.continuation.diagnostics)
                raise TypeError("compute work requires the shared forward row contract" +
                                (": " + diagnostics if diagnostics else ""))
            texture_domain = artifact.graph_domain
            uses_texture_domain |= texture_domain is not None
            domain_parameter = artifact.domain_parameter
            domain_count = None if domain_parameter is None else int(effective[domain_parameter].element_count)
            if domain_count is not None and domain_count <= 0:
                raise ValueError("compute work execution domain must be positive")
            bounds = {"begin": 0, "end": domain_count} if (ranged or (differentiated and not artifact.native_dispatch and domain_count is not None)) else {}
            updates, dispatches = executable.prepare(
                effective,
                gradients=op_gradients,
                for_graph=True,
                push_constants=pc_bytes,
                grid_override=grid_override,
                **bounds,
            )
            for update in updates:
                key = id(update[0])
                if key not in updated:
                    argument_updates.append(update)
                    updated.add(key)
            for task, dispatch in zip(executable.tasks, dispatches, strict=True):
                native_kernel, resources, accesses, constants, gx, gy, gz, proof = dispatch[:8]
                slices = dispatch[9] if len(dispatch) == 10 else ()
                bindings = []
                count_binding = payload_binding = None
                for position, (metadata, resource, access) in enumerate(zip(task[1], resources, accesses, strict=True)):
                    kind = metadata["resource_kind"]
                    dynamic_argument = kind == "arguments" and operation_index in argument_ports
                    if kind == "arguments":
                        slot = slot_for(resource, private_argument=dynamic_argument)
                        offset, length = 0, int(resource.byte_size)
                        if dynamic_argument and operation_index not in argument_templates:
                            arguments = artifact.argument_bytes(
                                effective, bounds=(0, domain_count), gradients=op_gradients, host=host
                            )
                            argument_templates[operation_index] = slot, arguments
                            ports.append((argument_ports[operation_index], slot, offset, length, True))
                    elif kind == "external_buffer":
                        parameter = executable._argument_index(metadata)
                        value = op_gradients[parameter] if metadata.get("is_grad", False) else effective[parameter]
                        slot = slot_for(resource, key=identity(value))
                        offset, length = int(value.description.byte_offset), value.nbytes
                        if count_parameter is not None:
                            if parameter == count_parameter:
                                count_binding = position
                            elif parameter == artifact.domain_parameter:
                                payload_binding = position
                    else:
                        raise TypeError(f"compute work does not support compiler resource kind {kind!r}")
                    binding = (slot, offset, length, access)
                    if slices and slices[position][1]:
                        binding += (True,)
                    bindings.append(binding)
                proof_writes = () if proof is None else proof[1]
                operation = (native_kernel, bindings, proof_writes, constants, gx, gy, gz)
                if count_parameter is not None:
                    if count_binding is None or payload_binding is None:
                        raise RuntimeError("Counted compute entry is missing the count or payload binding")
                    operation += (None, (count_binding, payload_binding, artifact.task_metadata[0]["workgroup_size"]))
                elif texture_domain is not None:
                    operation += (None, None, texture_domain)
                work_dispatches.append(operation)
        if not uses_texture_domain and (not private_buffers or not outputs):
            raise ValueError("Buffer-domain Work requires private storage and an output port")
        if private_keys - set(slot_indices):
            raise ValueError("compute work private allocations must participate in its operations")
        for is_input, values in ((True, inputs), (False, outputs)):
            for name, value in values.items():
                ports.append((name, slot_indices[identity(value)], int(value.description.byte_offset),
                              value.nbytes, is_input))
        _admit_work_arguments(host, argument_updates)
        native_recipe = host.prepare_work(slots, ports, work_dispatches)
        work = Work(native_recipe, host)
        work._argument_templates = argument_templates
        return work
    finally:
        # The recipe owns only real native kernels/external resources, not a
        # prototype Run or its private launch-cache pins. Do not close user data.
        for value in private_views:
            if not value.closed:
                _discard_buffer_launches(value)
        private_views.clear()
        slots.clear()
        ports.clear()
        work_dispatches.clear()
        argument_updates.clear()
        slot_indices.clear()
        updated.clear()
        inputs.clear()
        outputs.clear()
        operations = private_buffers = ()
        params = value = host = artifact = None
        executable = native_recipe = declaration = effective = task = dispatch = resource = resources = None
        updates = dispatches = native_kernel = update = None


def _execute_work_instance(instance, host, updates=(), *, wait: bool = True):
    """Submit a bound graph through the ordinary FIFO and optionally wait."""
    try:
        _execute_work_batch(host, lambda: (instance.prepare_batch(updates), None), wait=wait)
    finally:
        instance = host = None
        updates = ()


def _execute_work_batch(host, prepare, *, wait):
    """Seal earlier writes before preparing and submitting the next work batch."""
    stream = _command_stream(host)
    packet = batch = result = None
    try:
        _seal_commands(stream)
        batch, result = prepare()
        packet = _PreparedCommands(batch, int(host.identity))
        stream["pending"].append(packet)
        _drain_commands(stream, block=True, until=packet)
        if wait:
            packet.completion.wait()
        return result
    except Exception as error:
        _fail_command_stream(stream, error)
        raise
    finally:
        _remove_empty_stream(stream)
        packet = batch = result = host = stream = prepare = None
