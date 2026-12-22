"""Self-contained INM text headers and binary checkpoint data on native IO.

Ordinary calls are explicit synchronous boundaries. A completion window selects
the same codec through the Engine's managed snapshot, transfer and IO pipeline.
Model code uses the existing CPU ABI or GPU artifact on the same Plan.
"""
import json
import math
import os

import numpy as np

from . import _primitives as p
from ._plan import _Definition, _InputSpec, _Layer, _ParameterSpec
from ._tensor import Parameter, Tensor, _empty, _copy_storage, _check_options, _check_storage
from .modules import Module
from .optim import Optimizer, SGD, Adam, AdamW


class _FixedModule(Module):
    """A captured value graph with canonical named parameters, no author class."""
    def __init__(self, definition, parameters, gradients, device, *, buffers=(), constants=()):
        super().__init__()
        self._frozen_definition = definition
        if not definition.parameters:
            self._parameterless_device = device
        object.__setattr__(self, "training", definition.training)
        temporary = []
        try:
            for name, value, shape, dtype in buffers:
                if value.device != device:
                    value = _copy_storage(value, device)
                    temporary.append(value)
                self._buffers[name] = Tensor._from_buffer(value, shape, dtype_desc=dtype)
            self._frozen_constants = tuple(constants)
            for spec, value, gradient in zip(definition.parameters, parameters, gradients):
                if value.device != device:
                    value = _copy_storage(value, device)
                    temporary.append(value)
                parameter = Parameter._from_buffer(value, spec.shape, requires_grad=spec.requires_grad)
                self._parameters[spec.name] = parameter
                if gradient is not None:
                    if gradient.device != device:
                        gradient = _copy_storage(gradient, device)
                        temporary.append(gradient)
                    parameter._grad = Tensor._from_buffer(gradient, spec.shape)
            self._bind()
        except BaseException:
            p.retire((parameter._data for parameter in self._parameters.values()), flush=False)
            p.retire((parameter.grad._data for parameter in self._parameters.values() if parameter.grad is not None), flush=False)
            self._parameters.clear()
            self._state = None
            raise
        finally:
            p.retire(temporary, flush=False)

    def _capture_definition_with_constants(self, inputs):
        definition = self._frozen_definition
        if tuple(_InputSpec.from_value(x) for x in inputs) != definition.inputs:
            raise ValueError("loaded model requires its exported input shape and gradient signature")
        if self.training != definition.training:
            raise ValueError("loaded model only contains its exported capture mode")
        return (_Definition.from_module(self, inputs, definition.layers, definition.result),
                self._frozen_constants)

    def forward(self, *inputs):
        from ._plan import _capture

        capture = _capture.get()
        values = [capture.materialize(value) for value in inputs]
        definition = self._frozen_definition
        if tuple(_InputSpec.from_value(value) for value in values) != definition.inputs:
            raise ValueError("loaded model requires its exported input shape and gradient signature")
        return capture.inline_definition(self, values, definition, self._frozen_constants)

    def train(self, mode=True):
        if type(mode) is not bool:
            raise TypeError("training mode must be bool")
        if mode != self._frozen_definition.training:
            raise ValueError("loaded model only contains its exported capture mode")
        return super().train(mode)

    def to(self, device=None, *, dtype=None):
        if dtype is not None:
            from .dtypes import resolve_dtype

            if resolve_dtype(dtype).name != "float32":
                raise ValueError("loaded fixed graphs retain their exported float32 parameter encoding")
        moved = []
        try:
            constants = []
            for value in self._frozen_constants:
                if device is not None and value.device != device:
                    value = _copy_storage(value, device)
                    moved.append(value)
                constants.append(value.view(readonly=True))
            super().to(device, dtype=dtype)
            self._frozen_constants = tuple(constants)
        finally:
            p.retire(moved, flush=False)
        return self


def _snapshot(model, optimizer, *, plan=None, work_owner=None):
    from infernux.application import Application

    if not isinstance(model, Module) or (optimizer is not None and not isinstance(optimizer, Optimizer)):
        raise TypeError("model IO requires a Module and its optimizer")
    root = model._bind()
    with root._lock:
        plan = root._plan if plan is None else plan
        if root is not model or plan is None or plan.entry is not root or not plan._is_current():
            raise ValueError("prepare a clean model before exporting its fixed graph")
        _check_options(None, plan.device, require_unrecorded=True)
        engine = Application._current_engine()
        owner = None if engine is None else engine._cpu_work_owner
        if owner is not None and owner._training_writer(root) is not None:
            raise RuntimeError("cold model save requires the active training writer to retire")
        if optimizer is not None:
            if optimizer._root is not root:
                raise ValueError("checkpoint optimizer belongs to another model")
            optimizer._check_domain()
            if getattr(optimizer, "_uses_general_step", False):
                raise ValueError("fixed graph checkpoints require a static SGD/Adam/AdamW update; use save_neural_asset for general optimizer state")
        record = dict(kind="model" if optimizer is None else "checkpoint", dtype="float32-le")
        # Captured buffers and anonymous tensor constants are graph inputs too.
        # Persist raw 32-bit lanes so integer buffers retain their exact bits.
        auxiliary = []
        for kind, rows in (("buffers", root._named_buffers_bound),
                           ("constants", tuple((str(i), value) for i, value in enumerate(plan.inline_constants)))):
            specs = []
            for index, (name, value) in enumerate(rows):
                storage = value._data if isinstance(value, Tensor) else value
                dtype = value._dtype_desc.name if isinstance(value, Tensor) else np.dtype(storage.dtype).name
                shape = value.shape if isinstance(value, Tensor) else tuple(storage.shape)
                if np.dtype(storage.dtype).itemsize != 4:
                    raise ValueError("fixed INM capture requires 32-bit buffer and constant storage")
                specs.append(dict(name=name, shape=list(shape), dtype=dtype))
                auxiliary.append((f"{kind}/{index}.f32", storage))
            if specs:
                record[kind] = specs
        gradients = [parameter.grad for _, parameter in root._named] if optimizer is not None else ()
        shared = {index for index, grad in enumerate(gradients)
                  if grad is not None and grad._shared_input and grad.device == "cpu"}
        copied_bytes = (sum(gradients[index]._data.nbytes for index in shared)
                        + sum(storage.nbytes for _, storage in auxiliary if storage.device == "cpu"))
        if work_owner is not None and copied_bytes:
            if copied_bytes > work_owner.budget.snapshot_bytes:
                raise ValueError("model tensor capture exceeds the atomic snapshot_bytes limit")
            if work_owner._capacity() + copied_bytes > work_owner.budget.capacity_bytes:
                raise ValueError("model tensor snapshot exceeds numerical capacity")
        if optimizer is not None:
            record["optimizer"] = optimizer._record()
            record["gradients"] = [grad is not None for grad in gradients]
        values, pinned = [], []
        try:
            for index, storage in enumerate(root._state):
                value = storage.view(readonly=True)
                pinned.append(value)
                values.append((f"parameters/{index}.f32", value))
            for name, storage in auxiliary:
                if storage.device != "cpu":
                    value = storage.view(readonly=True)
                elif work_owner is not None:
                    from infernux.compute import _freeze_cpu_buffer

                    value = _freeze_cpu_buffer(storage, work_owner._frame)
                else:
                    value = _copy_storage(storage, "cpu")
                pinned.append(value)
                values.append((name, value))
            for index, grad in enumerate(gradients):
                if grad is None:
                    continue
                if index not in shared:
                    value = grad._data.view(readonly=True)
                elif work_owner is not None:
                    from infernux.compute import _freeze_cpu_buffer

                    value = _freeze_cpu_buffer(grad._data, work_owner._frame)
                else:
                    value = _copy_storage(grad._data, "cpu")
                pinned.append(value)
                values.append((f"gradients/{index}.f32", value))
            if optimizer is not None:
                for name, storage in optimizer._checkpoint_values():
                    value = storage.view(readonly=True)
                    pinned.append(value)
                    values.append((name, value))
            if pinned:
                _check_storage(pinned)
            facts = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
            metadata = facts[:-1] + b',"definition":' + plan.definition_bytes + b'}'
            return metadata, values, None if optimizer is None else optimizer._committed_steps, copied_bytes
        except BaseException:
            p.retire(pinned, flush=False)
            values.clear()
            pinned.clear()
            raise


def _save(model, optimizer, path, *, programs=None, program_files=(), plan=None):
    from infernux import lib

    path = _model_path(path, writing=True)
    from infernux.core.document_store import PathWriteScope

    with PathWriteScope.begin_write([path]):
        metadata, values, _, _ = _snapshot(model, optimizer, plan=plan)
        temporary, sources = [], []
        try:
            if programs is not None:
                metadata = metadata[:-1] + b',"programs":' + json.dumps(
                    programs, allow_nan=False, separators=(",", ":")).encode("utf-8") + b'}'
            sources.extend(program_files)
            for name, value in values:
                if value.device == "gpu":
                    value = value.get_data()  # Existing explicit readback; cold, not a managed frame operation.
                    temporary.append(value)
                array = value.numpy(copy=False)
                # The archive's lane size is four bytes, including integer graph inputs.
                sources.append((name, np.asarray(array, dtype=array.dtype.newbyteorder("<")).view(np.uint8)))
            # Borrow contiguous bytes; no full-model string or tensor temporary files.
            lib._Infernux._inxpack_write(sources, path, text_header=metadata)
        finally:
            sources.clear()
            p.retire((*temporary, *(value for _, value in values)), flush=False)
            temporary.clear()
            values.clear()


def bake(model, path, *, optimizer=None, objective="mse", targets=None):
    """Cold-build a fixed CPU/Vulkan/WebGPU model and its declared program closure.

    With its optimizer, include loss/backward/update and zero_grad(False) programs without
    executing training. This is a model asset, not optimizer/checkpoint state.
    Authored GPU models with a differentiable float32 input signature also
    collect the supported JVP programs for that fixed graph without executing it.
    Programs for the model's device are stored with its portable definition; pass
    ``targets=('spirv', 'wgsl')`` on GPU to seal both Vulkan and WebGPU shaders.
    Loading matching code needs no source compiler. CPU code materializes in the common program cache.
    Player cook is a separate step; this explicit cold call is not frame work.
    """
    return _bake(model, path, optimizer=optimizer, objective=objective, targets=targets)


def _bake(model, path, *, optimizer=None, objective="mse", plan=None, output_index=None, targets=None):
    from pathlib import Path
    from ._plan import _objective, _target_layout
    objective = _objective(objective)

    path = _model_path(path, writing=True)
    from infernux.core.document_store import PathWriteScope

    with PathWriteScope.begin_write([path]):
        root = model._bind()
        with root._lock:
            plan = root._plan if plan is None else plan
            _, pinned, _, _ = _snapshot(model, optimizer, plan=plan)  # Also rejects an active managed writer.
            p.retire((value for _, value in pinned), flush=False)
            if optimizer is not None:
                if plan._result_spec(output_index).input_grad:
                    raise ValueError("training bake requires a loss without input gradients")
                # Cold shapes only; prepare performs no forward/backward/state update.
                inputs = tuple(Tensor._from_buffer(_empty(spec.shape, plan.device, spec.dtype), spec.shape)
                               for spec in plan.inputs)
                result = plan._result_spec(output_index)
                target_layout = _target_layout(objective, result.shape)
                target = (None if target_layout is None else
                          Tensor._from_buffer(_empty(target_layout[0], plan.device, target_layout[1]), target_layout[0]))
                zero_sample = _empty((1,), plan.device)
                try:
                    optimizer._prepare_training(inputs, target, record_loss=True, objective=objective,
                                                output_index=result.index)
                    optimizer._prepare_zero(zero_sample)
                finally:
                    p.retire((*(x._data for x in inputs), None if target is None else target._data, zero_sample), flush=False)
            directory = Path(os.fsdecode(path)).resolve().parent
            programs = (*plan.programs, *(() if optimizer is None else (*optimizer._update_programs, optimizer._zero)))
            if root._program_source is not None:
                record, files = root._program_source.stage()
            elif plan.device == "gpu":
                from ._gpu_ops import portable_kernel_scope
                from ._gpu_programs import build

                with portable_kernel_scope(True):
                    accel_programs = plan._collect_gpu_accelerated_programs(include_backward=optimizer is not None)
                    programs = tuple(dict.fromkeys((*programs, *accel_programs)))
                    if plan._has_authored_slang:
                        from ._jvp import _prepare_tangents
                        programs = (*programs, *_prepare_tangents(plan))
                    plan._gpu_entries(programs, reverse_programs=plan._gpu_reverse_programs)
                    record, files = build(programs, targets=targets)
            else:
                from infernux._compiler.cpu_native import build
                record, files = build(programs, directory)
            _save(model, None, path, programs=record, program_files=files, plan=plan)


def _managed_save(model, optimizer, path, window, budget, finish_within_ms):
    from infernux.application import Application

    engine = Application._current_engine()
    if engine is None:
        raise RuntimeError("managed model saves require an active Engine")
    owner = engine._cpu_work(budget)
    request = owner.release_model_save(model, optimizer, path, window_opportunities=window,
                                       finish_within_ms=finish_within_ms)
    return engine._wake_cpu_request(owner, request)


def export(model, path, *, finish_within_frames=None, finish_within_ms=None, budget=None):
    """Export the prepared fixed graph and current weights.

    The file contains one capture mode/signature. It retains registered unused
    parameters and shared slots, captured buffers and tensor constants, but not
    gradients or optimizer state. Use ``save_neural_asset`` for named tensor
    state without a prepared executable graph. A
    budget, host-frame window or millisecond target selects managed snapshot/IO; otherwise
    this call blocks. An ``Assets/...`` destination is relative to the active
    authoring project. The Editor's asset path becomes readable through its
    catalogue after the asset is imported. In a Player, save to a writable path such as
    :meth:`Application.persistent_data_path` instead.
    """
    if any(value is not None for value in (finish_within_frames, finish_within_ms, budget)):
        return _managed_save(model, None, path, finish_within_frames, budget, finish_within_ms)
    _save(model, None, path)


def save_checkpoint(model, optimizer, path, *, finish_within_frames=None, finish_within_ms=None, budget=None):
    """Save published weights, gradients and optimizer state at an idle writer boundary.

    A budget, host-frame window or millisecond target returns a managed request. It waits for an outstanding
    training writer, freezes published generations, then advances transfer/IO
    under the common budget. No implicit zero_grad or extra step runs. External
    data order, random generators and world state remain outside this file.
    """
    if any(value is not None for value in (finish_within_frames, finish_within_ms, budget)):
        return _managed_save(model, optimizer, path, finish_within_frames, budget, finish_within_ms)
    _save(model, optimizer, path)


def _definition(record):
    from ._plan import _map_result

    parameters = tuple(_ParameterSpec(row["name"], tuple(row["shape"]), row["requires_grad"])
                       for row in record["parameters"])
    layers = []
    for row in record["layers"]:
        fields = {key: tuple(value) if isinstance(value, list) else value for key, value in row.items()}
        if fields["kind"] == "slang_unary" and len(fields["options"]) == 3:
            fields["options"] = p.scalar_slang_definition(*fields["options"])
        layers.append(_Layer(**fields))
    inputs = tuple(_InputSpec(tuple(row["shape"]), row["requires_grad"], row["dtype"]) for row in record["inputs"])
    result = _map_result(record.get("result"), lambda value: value)
    return _Definition(inputs, record["training"], parameters, tuple(layers),
                       result)


def _read_facts(record, kind):
    """One metadata/graph contract for cold and managed input drivers."""
    if record.get("format") == "inm3":
        raise ValueError("this INM contains named tensor state, not an executable fixed graph; use load_neural_asset or load_neural_checkpoint with an authored Module")
    if record.get("kind") != kind or record.get("dtype") != "float32-le":
        raise ValueError("model file kind or float32 encoding differs from the requested load")
    definition = _definition(record["definition"])
    from .dtypes import resolve_dtype
    for category in ("buffers", "constants"):
        rows = record.get(category, ())
        names = set()
        for row in rows:
            shape = row["shape"]
            dtype = resolve_dtype(row["dtype"])
            if (not isinstance(row["name"], str) or row["name"] in names
                    or any(type(dim) is not int or dim <= 0 for dim in shape)
                    or dtype.bits != 32):
                raise ValueError("invalid fixed graph buffer or constant specification")
            names.add(row["name"])
    for layer in definition.layers:
        category = {"buffer": "buffers", "inline_constant": "constants"}.get(layer.kind)
        if category is not None and not 0 <= layer.options[0] < len(record.get(category, ())):
            raise ValueError("fixed graph is missing its captured buffers or constants")
    if kind == "checkpoint" and "programs" in record:
        raise ValueError("checkpoint files contain state; built programs belong to a model asset")
    flags = tuple(record["gradients"]) if kind == "checkpoint" else (False,) * len(definition.parameters)
    if len(flags) != len(definition.parameters) or any(type(value) is not bool for value in flags):
        raise ValueError("checkpoint gradient slots differ from the parameter table")
    if kind == "checkpoint":
        facts = record["optimizer"]
        if (not definition.parameters or type(facts["committed_steps"]) is not int or facts["committed_steps"] < 0
                or isinstance(facts["lr"], bool) or not isinstance(facts["lr"], (int, float))
                or not np.isfinite(facts["lr"]) or not 0 <= facts["lr"] <= np.finfo(np.float32).max):
            raise ValueError("checkpoint optimizer state is invalid")
        if facts["kind"] not in ("sgd", "adam", "adamw"):
            raise ValueError("unknown checkpoint optimizer")
        if facts["kind"] in ("adam", "adamw") and (len(facts["steps"]) != len(definition.parameters)
                or any(type(step) is not int or step < 0 for step in facts["steps"])):
            raise ValueError("Adam counters must match the model parameter table")
    return definition, flags


def _checkpoint_programs(programs, device):
    if programs is None:
        return None, None
    if not isinstance(programs, _FixedModule) or programs._program_source is None:
        raise ValueError("checkpoint programs require a built fixed model")
    source = programs._program_source
    source.require_device(device)
    return programs._frozen_definition, source


def _model_entries(definition, flags, optimizer=None, record=None):
    entries = tuple((f"{kind}/{index}.f32", index, kind, spec.shape)
                 for index, spec in enumerate(definition.parameters)
                 for kind in (("parameters", "gradients") if flags[index] else ("parameters",)))
    if optimizer is not None and optimizer["kind"] in ("adam", "adamw"):
        entries += tuple((f"optimizer/{index}/{name}.f32", index, name, spec.shape)
                         for index, (spec, step) in enumerate(zip(definition.parameters, optimizer["steps"]))
                         if step for name in ("first", "second"))
    if record is not None:
        entries += tuple((f"{kind}/{index}.f32", index, kind, tuple(row["shape"]))
                         for kind in ("buffers", "constants")
                         for index, row in enumerate(record.get(kind, ())))
    return entries


def _check_entries(manifest, entries, program_files=()):
    expected = dict(program_files)
    expected.update((name, math.prod(shape) * 4) for name, _, _, shape in entries)
    if expected != manifest:
        raise ValueError("model tensor entries or sizes differ from the fixed definition")


def _loaded_result(definition, values, device, record, source):
    from .dtypes import resolve_dtype
    parameters = [values[index, "parameters"] for index in range(len(definition.parameters))]
    gradients = [values.get((index, "gradients")) for index in range(len(parameters))]
    buffers, constants, temporary = [], [], []
    try:
        for category in ("buffers", "constants"):
            for index, row in enumerate(record.get(category, ())):
                value = values[index, category]
                dtype = resolve_dtype(row["dtype"])
                if category == "buffers":
                    buffers.append((row["name"], value, tuple(row["shape"]), dtype))
                else:
                    if value.device != device:
                        value = _copy_storage(value, device)
                        temporary.append(value)
                    constants.append(value.view(readonly=True))
        model = _FixedModule(definition, parameters, gradients, device, buffers=buffers, constants=constants)
    finally:
        p.retire(temporary, flush=False)
    model._program_source = source
    if record["kind"] == "model":
        return model
    facts = record["optimizer"]
    if facts["kind"] == "sgd":
        optimizer = SGD(model.parameters(), lr=facts["lr"])
    else:
        optimizer_type = AdamW if facts["kind"] == "adamw" else Adam
        optimizer = optimizer_type(model.parameters(), lr=facts["lr"], betas=facts["betas"],
                         eps=facts["eps"], weight_decay=facts["weight_decay"])
        state, temporary = [], []
        try:
            for index, step in enumerate(facts["steps"]):
                if not step:
                    state.append(None)
                    continue
                moments = []
                for name in ("first", "second"):
                    storage = values[index, name]
                    if storage.device != device:
                        storage = _copy_storage(storage, device)
                        temporary.append(storage)
                    moments.append(storage.view(readonly=True))
                state.append((step, *moments))
            optimizer._state = tuple(state)
        finally:
            p.retire(temporary, flush=False)
    optimizer._committed_steps = facts["committed_steps"]
    return model, optimizer


def _model_path(path, *, writing=False):
    from infernux.application import Application
    from infernux.engine.path_utils import (
        is_lexical_path_within, resolve_destination_path, resolve_project_path, resolved_path,
    )

    path = os.fsdecode(path)
    if os.path.splitext(path)[1].casefold() != ".inm":
        raise ValueError("Infernux neural models and checkpoints require the .inm suffix")
    project = Application.data_path()
    root, separator, relative = path.replace("\\", "/").partition("/")
    if project and separator and root.casefold() == "assets":
        authored = "Assets/" + relative
        if not writing:
            return os.path.abspath(Application.asset_path(authored))
        if Application.is_player():
            raise ValueError("Player model output requires a writable path outside packaged Assets")
        from infernux.core.assets import AssetManager

        AssetManager._validate_author_asset_pattern(authored)
        destination = resolve_project_path(authored, project, destination=True)
        if not is_lexical_path_within(destination, resolved_path(os.path.join(project, "Assets")), allow_root=False):
            raise ValueError("model asset destination must stay within the project's Assets directory")
        return destination
    return resolve_destination_path(path) if writing else os.path.abspath(path)


def _read_header(manifest):
    header = manifest["text_header"]
    if header is None:
        raise ValueError("an INM model requires a text header followed by binary ckpt data")
    return json.loads(header)


def _read(path, device, kind, programs=None):
    from infernux import lib

    _check_options(None, device)
    path = _model_path(path)
    reader = lib._Infernux._InxPackReader(path)
    buffers, values = [], {}
    array = None
    source = owned_source = None
    complete = False
    try:
        facts = reader.manifest
        record = _read_header(facts)
        definition, flags = _read_facts(record, kind)
        manifest = {row["path"]: row["raw_bytes"] for row in facts["files"]}
        program_files = ()
        if "programs" in record:
            from pathlib import Path
            from ._programs import load_programs, select_source

            source, sizes = select_source(record["programs"], device)
            owned_source = source
            program_files = sizes.items()
        entries = _model_entries(definition, flags, record.get("optimizer"), record)
        _check_entries(manifest, entries, program_files)
        if owned_source is not None:
            load_programs(Path(os.fsdecode(path)).resolve().parent, owned_source, reader)
        if programs is not None:
            expected, source = _checkpoint_programs(programs, device)
            if kind != "checkpoint" or expected != definition:
                raise ValueError("checkpoint programs require a built model with the same fixed definition")
        for name, index, kind, shape in entries:
            dtype = record[kind][index]["dtype"] if kind in ("buffers", "constants") else "float32"
            storage = _empty(shape, "cpu", dtype)
            buffers.append(storage)
            array = storage.numpy(copy=False)
            reader.read_into(name, array)
            if not np.little_endian:
                array.byteswap(inplace=True)
            values[index, kind] = storage
        result = _loaded_result(definition, values, device, record, source)
        if owned_source is not None:
            owned_source._publish()
        complete = True
        return result
    finally:
        if not complete and owned_source is not None:
            owned_source._discard_unpublished()  # Never release a borrowed provider on load failure.
        array = None  # A retained IO exception must not retain the last numerical allocation.
        reader.close()
        p.retire(buffers, flush=False)
        buffers.clear()
        values.clear()


def _managed_load(path, device, kind, programs, window, budget, finish_within_ms):
    from infernux.application import Application

    engine = Application._current_engine()
    if engine is None:
        raise RuntimeError("managed model input requires an active Engine")
    owner = engine._cpu_work(budget)
    request = owner.release_model_load(path, device=device, kind=kind, programs=programs,
                                      window_opportunities=window, finish_within_ms=finish_within_ms)
    return engine._wake_cpu_request(owner, request)


def load(path, *, device="cpu", finish_within_frames=None, finish_within_ms=None, budget=None):
    """Load a fixed graph/weights without importing its author class.

    Files written by ``save_neural_asset`` contain named tensor state and need
    an authored Module through ``load_neural_asset`` instead.

    A baked file with programs for the requested device and target uses them on
    the ordinary Plan. If its catalogue identifies a different device, CPU
    platform or shader target, the fixed definition and weights load alone and
    compile on first prepare.
    A budget, host-frame window or millisecond target schedules input and parameter
    transfers on the same managed owner. The result publishes the complete Module.
    Player cook is a separate step.
    """
    if any(value is not None for value in (finish_within_frames, finish_within_ms, budget)):
        return _managed_load(path, device, "model", None, finish_within_frames, budget, finish_within_ms)
    return _read(path, device, "model")


def load_checkpoint(path, *, device="cpu", programs=None, finish_within_frames=None, finish_within_ms=None, budget=None):
    """Return (fixed Module, optimizer), retaining published gradient accumulation.

    Pass a loaded baked model as programs to reuse its code without a compiler.
    The checkpoint remains portable state, independent of the code directory.
    A budget, host-frame window or millisecond target returns a managed request: directory reads, decoding and GPU
    transfers use the common owner, then result publishes the complete tuple.
    It borrows existing programs and never prepares or compiles a model during
    loading. Without built programs, the caller explicitly prepares later.
    """
    if any(value is not None for value in (finish_within_frames, finish_within_ms, budget)):
        return _managed_load(path, device, "checkpoint", programs, finish_within_frames, budget, finish_within_ms)
    return _read(path, device, "checkpoint", programs)
