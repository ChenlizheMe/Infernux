"""Neural network optimizers and learning rate schedules."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import math
from types import SimpleNamespace
import weakref

import numpy as np

from infernux._work import _Operation

from . import _primitives as p
from ._plan import _bind_cursor, _execute_work, _grad_facts, _grads_current
from ._tensor import Parameter, Tensor, _allocate_packed_storage, _check_options, _check_storage, _copy_storage_batch, _empty
from .dtypes import encode_host_array_to_bytes

_FLOAT32_MAX = float(np.finfo(np.float32).max)


@dataclass(frozen=True)
class _StepSpec:
    settings: tuple
    state: tuple
    committed_steps: int
    max_norm: float | None = None

    @property
    def lr(self):
        return self.settings[0]


@dataclass
class _StepWork:
    operations: list
    parameters: list
    changed: list
    state: tuple
    gradients: tuple = ()


def _copy_optimizer_state(state, device):
    result, views, owned = [], [], ()
    try:
        owned = _copy_storage_batch((value for entry in state if entry is not None for value in entry[1:]), device)
        views = [value.view(readonly=True) for value in owned]
        storage = iter(views)
        for entry in state:
            if entry is None:
                result.append(None)
                continue
            arity = len(entry) - 1
            result.append((entry[0], *(next(storage) for _ in range(arity))))
        return tuple(result)
    except BaseException:
        p.retire(views, flush=False)
        raise
    finally:
        p.retire(owned, flush=False)


def _step_work(optimizer, state, facts, spec, empty, prepare, borrow=lambda value: value):
    clip = None
    if spec.max_norm is not None:
        from .utils import _clip_work
        clip = _clip_work(facts, spec.max_norm, empty, optimizer._clip.bind)
        gradients = {id(parameter): value for parameter, value in clip.gradients}
        facts = tuple((parameter, None if gradient is None else SimpleNamespace(
            _data=gradients[id(parameter)], device=parameter.device)) for parameter, gradient in facts)
    work = optimizer._step_work(state, facts, spec, empty, prepare, borrow)
    if clip is not None:
        work.operations[:0] = clip.operations
        work.gradients = tuple(clip.gradients)
    return work


def _sgd_work(optimizer, state, facts, spec, empty, prepare, borrow):
    candidates, changed, operations = list(state), [], []
    for index, (parameter, gradient) in enumerate(facts):
        if gradient is None or not parameter.requires_grad:
            continue
        if gradient.device != parameter.device:
            raise ValueError("optimizer gradients and parameters must use the same device")
        data = empty(parameter.shape)
        changed.append(index)
        candidates[index] = data
        params = state[index], gradient._data, data, spec.lr
        operations.append(_Operation(prepare(optimizer._update, *params), params))
    return _StepWork(operations, candidates, changed, spec.state)


class _StepBindings:
    """Private parameter and optimizer candidates, published together for static root domains."""

    def __init__(self, optimizer, root_states, values, facts, spec, *, managed, published_root=None):
        self.optimizer, self.values, self.facts, self.spec = optimizer, values, facts, spec
        self.root_states = root_states
        self.published_root = published_root
        self.managed = managed
        self.candidates, self.pending, self.changed = list(values), [], []
        self.next_state = ()
        self.gradients = []
        self.published = False
        operations = []

        def empty(shape):
            value = _empty(shape, optimizer._params[0].device, managed=managed)
            self.pending.append(value)
            return value

        def prepare(program, *params):
            return program

        try:
            work = _step_work(optimizer, values, facts, spec, empty, prepare)
            operations, self.candidates, self.changed = work.operations, work.parameters, work.changed
            self.gradients = [(parameter, Tensor._from_buffer(value, parameter.shape))
                              for parameter, value in work.gradients]
            self.next_state = tuple(
                None if entry is None else (entry[0], *(buf.view(readonly=True) for buf in entry[1:]))
                for entry in work.state
            )
            for index in self.changed:
                self.candidates[index] = self.candidates[index].view(readonly=True)
            self.cursor = _bind_cursor(
                operations,
                private=self.pending,
                retained=(
                    *self.candidates,
                    *optimizer._state_values(self.next_state),
                    *(gradient._data for _, gradient in self.gradients),
                ),
            )
        except BaseException:
            self.retire(flush=False)
            operations.clear()
            raise

    def commit(self):
        optimizer = self.optimizer
        with optimizer._lock_roots():
            optimizer._check_domain()
            if (any(root._state is not state for root, state in zip(optimizer._roots, self.root_states, strict=True))
                    or optimizer._state is not self.spec.state
                    or optimizer._committed_steps != self.spec.committed_steps
                    or not _grads_current(self.facts)):
                raise RuntimeError("optimizer parameter/gradient/state bindings changed before publication")
            changed = set(self.changed)
            publications = tuple(
                (root, tuple(self.candidates[index] for index in indices), root._parameter_version + 1)
                for root, indices in zip(optimizer._roots, optimizer._root_indices, strict=True)
                if not changed.isdisjoint(indices)
            )
            next_step = self.spec.committed_steps + 1
            clipped = {id(parameter): gradient for parameter, gradient in self.gradients}
            next_facts = tuple((parameter, clipped.get(id(parameter), gradient)) for parameter, gradient in self.facts)
            if self.managed:
                for value in (
                    *(self.candidates[index] for index in self.changed),
                    *optimizer._state_values(self.next_state),
                    *(gradient._data for _, gradient in self.gradients),
                ):
                    value._publish_storage()
            if changed:
                for root, state, version in publications:
                    object.__setattr__(root, "_state", state)
                    object.__setattr__(root, "_parameter_version", version)
                optimizer._state, optimizer._committed_steps = self.next_state, next_step
            for parameter, gradient in self.gradients:
                parameter._grad = gradient
            self.facts = next_facts
            self.published = True
            target_root = self.published_root if self.published_root is not None else optimizer._root
            return None if target_root is None else target_root._state

    def live_values(self):
        return (
            *self.values,
            *self.optimizer._state_values(self.spec.state),
            *(gradient._data for _, gradient in self.facts if gradient is not None),
            *self.pending,
        )

    def retire(self, *, flush=True):
        p.retire(self.pending, flush=flush)
        if not self.published:
            p.retire((gradient._data for _, gradient in self.gradients), flush=flush)
            p.retire((self.candidates[index] for index in self.changed if self.candidates[index] is not self.values[index]), flush=flush)
            p.retire(self.optimizer._state_values(self.next_state), flush=flush)
        self.pending.clear()
        self.candidates.clear()
        self.gradients.clear()
        self.cursor = self.root_states = self.values = self.facts = None
        self.next_state = self.spec = None


def _publish_updated_tensor(param: Tensor, new_arr: np.ndarray) -> None:
    """Publish updated float values into either a Module-owned slot or a standalone leaf Tensor/Parameter."""
    from infernux import compute

    if param.device == "cpu" and param._dtype_desc.name == "float32":
        flat = np.ascontiguousarray(new_arr, dtype=np.float32).reshape(-1)
        storage = compute.Buffer._empty(shape=max(1, flat.size), dtype=np.float32, device="cpu")
        if flat.size > 0:
            np.copyto(storage._array, flat)
        try:
            ro_view = storage.view(readonly=True)
        finally:
            storage.close()
    else:
        raw_bytes, shp = encode_host_array_to_bytes(new_arr, param._dtype_desc, param.shape)
        storage = _allocate_packed_storage(raw_bytes, param._dtype_desc, math.prod(shp), param.device)
        try:
            ro_view = storage.view(readonly=True)
        finally:
            storage.close()

    owner = getattr(param, "_owner", None)
    slot = getattr(param, "_slot", None)
    if owner is not None and slot is not None:
        with owner._lock:
            cur_state = list(owner._state)
            cur_state[slot] = ro_view
            object.__setattr__(owner, "_state", tuple(cur_state))
            object.__setattr__(owner, "_parameter_version", owner._parameter_version + 1)
    else:
        param._values = ro_view


class Optimizer:
    """Base class for optimizers over a module or explicit parameter groups."""

    _candidate_multiplier = 1
    _uses_general_step = False

    def __init__(self, params, defaults: dict):
        raw_items = list(params)
        if not raw_items:
            raise ValueError("optimizer got an empty parameter list")

        self.defaults = dict(defaults)
        self._group_fields = frozenset(defaults)
        self.param_groups: list[dict] = []
        seen_ids: set[int] = set()
        all_params: list[Tensor] = []

        if isinstance(raw_items[0], Mapping):
            for group_dict in raw_items:
                if not isinstance(group_dict, Mapping) or "params" not in group_dict:
                    raise TypeError("optimizer param_groups entries must be dicts containing 'params'")
                g_params = [ group_dict["params"] ] if isinstance(group_dict["params"], Tensor) else list(group_dict["params"])
                if not g_params:
                    continue
                for prm in g_params:
                    if not isinstance(prm, Tensor):
                        raise TypeError("optimizer parameters must be Tensors or Parameters")
                    if id(prm) in seen_ids:
                        raise ValueError("some parameters appear in more than one parameter group")
                    seen_ids.add(id(prm))
                    all_params.append(prm)
                merged = {**defaults, **group_dict, "params": g_params}
                self.param_groups.append(merged)
        else:
            for prm in raw_items:
                if not isinstance(prm, Tensor):
                    raise TypeError("optimizer parameters must be Tensors or Parameters")
                if id(prm) in seen_ids:
                    raise ValueError("optimizer requires distinct Parameters")
                seen_ids.add(id(prm))
                all_params.append(prm)
            self.param_groups = [{"params": list(all_params), **defaults}]

        self._params = tuple(all_params)
        self._committed_steps = 0
        self._state = (None,) * len(self._params)
        self._eager_state: dict[int, dict] = {}
        self._update = self._zero = self._clip = None

        # Detect whether this optimizer covers complete bound root Module(s) in exact order
        # (enabling compiled C++/GPU _StepBindings, model.bake, and model.save_checkpoint)
        owner_set = {getattr(prm, "_owner", None) for prm in self._params}
        for m_owner in list(owner_set):
            if m_owner is not None:
                m_owner._bind()
        roots = sorted(
            {getattr(prm, "_owner", None) for prm in self._params if getattr(prm, "_owner", None) is not None},
            key=id,
        )
        self._roots = tuple(roots)
        self._is_full_root_domain = False
        self._root = None
        self._root_indices = ()

        if (
            len(self.param_groups) == 1
            and self._roots
            and all(isinstance(prm, Parameter) and prm._owner is not None and prm._dtype_desc.name == "float32" for prm in self._params)
        ):
            slots = {id(prm): idx for idx, prm in enumerate(self._params)}
            with self._lock_roots():
                indices = []
                complete_ok = True
                for root in self._roots:
                    root._bind()
                    if any(id(val) not in slots for _, val in root._named):
                        complete_ok = False
                        break
                    indices.append(tuple(slots[id(val)] for _, val in root._named))
                if complete_ok and sum(map(len, indices)) == len(self._params):
                    if len(self._roots) > 1 or indices[0] == tuple(range(len(self._params))):
                        if all(root._optimizer is None or root._optimizer() is None for root in self._roots):
                            self._is_full_root_domain = True
                            self._root = self._roots[0] if len(self._roots) == 1 else None
                            self._root_indices = tuple(indices)
                            ref = weakref.ref(self)
                            for root in self._roots:
                                object.__setattr__(root, "_optimizer", ref)

        for group in self.param_groups:
            self._settings(group)

    @contextmanager
    def _lock_roots(self):
        with ExitStack() as locks:
            for root in self._roots:
                locks.enter_context(root._lock)
            yield

    @property
    def _program_source(self):
        return None if self._root is None else self._root._program_source

    def _matches_model(self, model) -> bool:
        if model is None:
            return False
        if self._root is model:
            return True
        if model._member_roots and self._is_full_root_domain:
            return (
                set(model._member_roots) == set(self._roots)
                and tuple(prm for _, prm in model._named) == self._params
            )
        return False

    def _parameter_values(self, states):
        if self._root is not None or (len(states) == 1 and len(states[0]) == len(self._params)):
            return states[0]
        values = [None] * len(self._params)
        for indices, state in zip(self._root_indices, states, strict=True):
            for index, value in zip(indices, state, strict=True):
                values[index] = value
        return tuple(values)

    def _check_domain(self):
        if not self._is_full_root_domain:
            return
        if len(self.param_groups) != 1 or tuple(self.param_groups[0]["params"]) != self._params:
            raise ValueError("optimizer parameter groups cannot replace a static model's publication domain")
        for root, indices in zip(self._roots, self._root_indices, strict=True):
            if (root._optimizer is None or root._optimizer() is not self
                    or tuple(value for _, value in root._named) != tuple(self._params[index] for index in indices)):
                raise ValueError("optimizer requires its original model parameter domain")

    def _learning_rate(self, group=None):
        group = self.param_groups[0] if group is None else group
        lr = group["lr"]
        if isinstance(lr, (bool, np.bool_)) or not isinstance(lr, (int, float, np.floating)) or not np.isfinite(lr) or lr < 0:
            raise ValueError("optimizer lr must be finite and nonnegative")
        if lr > _FLOAT32_MAX:
            raise ValueError("optimizer lr exceeds float32 range")
        return np.float32(lr)

    def _settings(self, group=None):
        return (self._learning_rate(group),)

    def _has_active_background_writer(self) -> bool:
        from infernux.application import Application

        engine = Application._current_engine()
        owner = None if engine is None else engine._cpu_work_owner
        return owner is not None and any(owner._training_writer(root) is not None for root in self._roots)

    def _sync_root_state_from_eager(self) -> None:
        if not self._is_full_root_domain or not self._eager_state:
            return
        if self._kind not in ("adam", "adamw"):
            return
        updated_state = list(self._state)
        any_synced = False
        for idx, prm in enumerate(self._params):
            st = self._eager_state.get(id(prm))
            if st is None:
                continue
            m_val = st.get("exp_avg")
            v_val = st.get("exp_avg_sq")
            step_val = int(st.get("step", 0))
            if isinstance(m_val, Tensor) and isinstance(v_val, Tensor) and step_val > 0:
                if updated_state[idx] is not None:
                    p.retire(updated_state[idx][1:], flush=False)
                updated_state[idx] = (step_val, m_val._data.view(readonly=True), v_val._data.view(readonly=True))
                any_synced = True
        if any_synced:
            self._state = tuple(updated_state)

    def _prepare_eager_from_root_state(self) -> None:
        if not self._is_full_root_domain or not any(e is not None for e in self._state):
            return
        if not self._eager_state and self._kind in ("adam", "adamw"):
            from .dtypes import float32 as _f32

            for prm, entry in zip(self._params, self._state):
                if entry is not None and len(entry) == 3:
                    step_val, b1, b2 = entry
                    self._eager_state[id(prm)] = {
                        "step": int(step_val),
                        "exp_avg": Tensor._from_buffer(
                            b1.view(readonly=True), prm.shape, dtype_desc=_f32, _adopt_readonly=True
                        ),
                        "exp_avg_sq": Tensor._from_buffer(
                            b2.view(readonly=True), prm.shape, dtype_desc=_f32, _adopt_readonly=True
                        ),
                    }
        p.retire(self._state_values(self._state), flush=False)
        self._state = (None,) * len(self._params)

    def _clear_eager_writers(self) -> None:
        for st in self._eager_state.values():
            for wk in ("_w_writer", "_m_writer", "_v_writer", "_vm_writer", "_meta_adam", "_meta_sgd"):
                buf = st.pop(wk, None)
                if buf is not None and not getattr(buf, "closed", True):
                    buf._close(flush=False)
        self._eager_state.clear()

    def _step_spec(self, max_norm=None):
        self._sync_root_state_from_eager()
        return _StepSpec(self._settings(), self._state, self._committed_steps, max_norm)

    @staticmethod
    def _state_values(state):
        return tuple(value for entry in state if entry is not None for value in entry[1:])

    @property
    def _update_programs(self):
        return (() if self._update is None else (self._update,)) + (() if self._clip is None else self._clip.programs)

    def _copy_state(self, device):
        self._sync_root_state_from_eager()
        copied = _copy_optimizer_state(self._state, device)
        self._clear_eager_writers()
        return copied

    def _require_idle(self):
        from infernux.application import Application

        engine = Application._current_engine()
        owner = None if engine is None else engine._cpu_work_owner
        if owner is not None and any(owner._training_writer(root) is not None for root in self._roots):
            raise RuntimeError("finish the model's training request before transferring optimizer state")

    def add_param_group(self, param_group: dict) -> None:
        if self._is_full_root_domain:
            self._is_full_root_domain = False
            for root in self._roots:
                if root._optimizer is not None and root._optimizer() is self:
                    object.__setattr__(root, "_optimizer", None)
            self._root = None
        g_params = [param_group["params"]] if isinstance(param_group["params"], Tensor) else list(param_group["params"])
        existing = {id(prm) for prm in self._params}
        for prm in g_params:
            if id(prm) in existing:
                raise ValueError("some parameters appear in more than one parameter group")
            existing.add(id(prm))
        merged = {**self.defaults, **param_group, "params": g_params}
        self._settings(merged)
        self.param_groups.append(merged)
        self._params = (*self._params, *g_params)
        self._state = (*self._state, *((None,) * len(g_params)))

    def get_param_state(self, param: Tensor) -> dict | None:
        """Return a normalized dict view ``{'step', 'exp_avg', 'exp_avg_sq', ...}`` for ``param``."""
        pid = id(param)
        if pid in self._eager_state:
            st = self._eager_state[pid]
            return {
                k: (v.detach().cpu().numpy().astype(np.float32).copy() if isinstance(v, Tensor) else (v.copy() if isinstance(v, np.ndarray) else v))
                for k, v in st.items()
            }
        for idx, p_cand in enumerate(self._params):
            if id(p_cand) == pid and idx < len(self._state) and self._state[idx] is not None:
                entry = self._state[idx]
                if len(entry) == 3:
                    step_v, b1, b2 = entry
                    a1 = np.asarray(b1.get_data().numpy(copy=False) if b1.device == "gpu" else b1.numpy(copy=False), dtype=np.float32).reshape(param.shape).copy()
                    a2 = np.asarray(b2.get_data().numpy(copy=False) if b2.device == "gpu" else b2.numpy(copy=False), dtype=np.float32).reshape(param.shape).copy()
                    return {"step": int(step_v), "exp_avg": a1, "exp_avg_sq": a2}
        return None

    def state_dict(self):
        if self._is_full_root_domain and not self._uses_general_step:
            with self._lock_roots():
                self._check_domain()
                self._require_idle()
                self._sync_root_state_from_eager()
                record = self._record()
                group = {key: value for key, value in record.items() if key not in ("kind", "committed_steps", "steps")}
                group["params"] = list(range(len(self._params)))
                state = {
                    index: dict(
                        step=entry[0],
                        exp_avg=Tensor._from_buffer(entry[1], parameter.shape),
                        exp_avg_sq=Tensor._from_buffer(entry[2], parameter.shape),
                    )
                    for index, (parameter, entry) in enumerate(zip(self._params, self._state))
                    if entry is not None and len(entry) == 3
                }
                return dict(state=state, param_groups=[group], kind=self._kind, committed_steps=self._committed_steps)

        idx_by_id = {id(prm): i for i, prm in enumerate(self._params)}
        serialized_groups = []
        for g in self.param_groups:
            g_copy = {k: v for k, v in g.items() if k != "params"}
            g_copy["params"] = [idx_by_id[id(prm)] for prm in g["params"]]
            serialized_groups.append(g_copy)
        serialized_state = {}
        for prm_id, st in self._eager_state.items():
            if prm_id in idx_by_id:
                idx = idx_by_id[prm_id]
                prm = self._params[idx]
                serialized_state[idx] = {
                    k: (Tensor(v.copy(), dtype=prm._dtype_desc, device=prm.device) if isinstance(v, np.ndarray) else v)
                    for k, v in st.items()
                    if not str(k).startswith("_")
                }
        return dict(state=serialized_state, param_groups=serialized_groups, kind=self._kind, committed_steps=self._committed_steps)

    def load_state_dict(self, state_dict: dict):
        if (self._is_full_root_domain and not self._uses_general_step
                and len(state_dict.get("param_groups", ())) == 1 and len(self.param_groups) == 1):
            with self._lock_roots():
                self._check_domain()
                self._require_idle()
                if state_dict["kind"] != self._kind:
                    raise ValueError("optimizer state requires matching optimizer kind")
                group = dict(state_dict["param_groups"][0])
                ids, state, committed = tuple(group["params"]), state_dict["state"], state_dict["committed_steps"]
                group["params"] = list(self._params)
                settings = self._settings(group)
                new_group = dict(params=list(self._params), lr=float(settings[0]))
                if self._kind in ("adam", "adamw"):
                    new_group.update(betas=tuple(settings[1:3]), eps=float(settings[3]), weight_decay=float(settings[4]))
                incoming = []
                if self._kind in ("adam", "adamw"):
                    for index, _parameter in zip(ids, self._params):
                        if index not in state:
                            incoming.append(None)
                            continue
                        value = state[index]
                        step, first, second = value["step"], value["exp_avg"], value["exp_avg_sq"]
                        incoming.append((step, first._data, second._data))
                copied = _copy_optimizer_state(incoming, self._params[0].device) if incoming else (None,) * len(self._params)
                self._clear_eager_writers()
                p.retire(self._state_values(self._state), flush=False)
                self.param_groups = [new_group]
                self._state = copied
                self._committed_steps = committed
                return

        self._committed_steps = int(state_dict.get("committed_steps", 0))
        for cur_g, saved_g in zip(self.param_groups, state_dict["param_groups"]):
            for k, v in saved_g.items():
                if k != "params":
                    cur_g[k] = v
        self._clear_eager_writers()
        for idx, st in state_dict.get("state", {}).items():
            prm = self._params[int(idx)]
            if prm.device == "gpu":
                from .dtypes import float32 as _f32

                self._eager_state[id(prm)] = {
                    k: (v.detach().to(device="gpu", dtype=_f32).clone() if isinstance(v, Tensor) else v)
                    for k, v in st.items()
                    if not str(k).startswith("_")
                }
            else:
                self._eager_state[id(prm)] = {
                    k: (v.detach().cpu().numpy().astype(np.float32).copy() if isinstance(v, Tensor) else v)
                    for k, v in st.items()
                    if not str(k).startswith("_")
                }

    def _clear_programs(self):
        self._update = self._zero = self._clip = None

    def _record(self):
        self._sync_root_state_from_eager()
        return dict(kind=self._kind, lr=float(self._learning_rate()), committed_steps=self._committed_steps)

    def _checkpoint_values(self):
        self._sync_root_state_from_eager()
        return tuple(
            (f"optimizer/{index}/{name}.f32", value)
            for index, entry in enumerate(self._state)
            if entry is not None
            for name, value in zip(("first", "second"), entry[1:])
        )

    def _checkpoint_specs(self):
        return tuple(
            (f"optimizer/{index}/{name}.f32", parameter._data.nbytes, False)
            for index, parameter in enumerate(self._params)
            for name in (("first", "second") if self._kind in ("adam", "adamw") else ())
        )

    def _prepare_update(self, current, gradient, output, lr, *, native_entry=False):
        if self._update is None:
            update = p.prepare(p.sgd, (current, gradient, output, lr), own_deferred_samples=True, source=self._program_source)
            if native_entry:
                update._native_entry()
            self._update = update
        elif native_entry:
            self._update._native_entry()

    def _prepare_training(self, example_input, example_target=None, *, record_loss=False, objective="mse",
                          max_norm=None, output_index=None, root=None):
        from ._plan import _objective
        objective = _objective(objective, example_target)
        if type(record_loss) is not bool:
            raise TypeError("record_loss must be bool")
        inputs = (example_input,) if isinstance(example_input, Tensor) else tuple(example_input)
        if not inputs or any(not isinstance(x, Tensor) for x in inputs):
            raise ValueError("training continuation requires Tensor inputs")
        eff_root = self._root if root is None else root
        if eff_root is None or not self._matches_model(eff_root):
            raise ValueError("managed training requires one root model's optimizer")
        with eff_root._lock:
            self._check_domain()
            eff_root.prepare(*inputs)
            plan = eff_root._plan
            result = plan._result_spec(output_index)
            if result.input_grad:
                raise ValueError("training continuation requires a loss without input gradients")
            from infernux.jit import _jit_runtime_available
            native_entries = plan.device == "cpu" and (eff_root._program_source is not None or _jit_runtime_available())
            if not any(result.grad_parameters):
                raise ValueError("training requires a differentiable parameter path")
            target = plan._target(example_target, objective, output_index=result.index)
            temporary = []
            try:
                outputs = plan._first_outputs
                if outputs is None:
                    outputs = plan._new_activations()
                    temporary.extend(outputs)
                values = (*(x._data for x in inputs), *outputs)
                plan._prepare_backward(values, eff_root._state, target, native_entries=native_entries, objective=objective,
                                       output_index=result.index)
                if record_loss:
                    loss = _empty((), plan.device)
                    temporary.append(loss)

                    def empty(shape, dtype="float32"):
                        value = _empty(shape, plan.device, dtype)
                        temporary.append(value)
                        return value

                    plan._loss_operations(
                        values[result.index], target, loss, empty, native_entries=native_entries,
                        objective=objective, output_shape=result.shape
                    )
                current = eff_root._state[0]
                updated = _empty(current.shape, plan.device)
                temporary.append(updated)
                self._prepare_update(current, current, updated, self._learning_rate(), native_entry=native_entries)
                if max_norm is not None:
                    from .utils import _clip_programs
                    if self._clip is None:
                        self._clip = _clip_programs(eff_root, plan.device)
                    self._clip.prepare(self._params, native_entries=native_entries)
                if plan.device == "gpu":
                    self._gpu_training_entries(plan, record_loss=record_loss, required=False, objective=objective,
                                               output_index=result.index, root=eff_root)
            finally:
                p.retire((*temporary, None if target is None else target._data), flush=False)
                temporary.clear()
        return self

    def _gpu_training_entries(self, plan, *, record_loss, required=True, objective="mse", output_index=None, root=None):
        shape = None if plan is None else plan._result_spec(output_index).shape
        if (plan is None or plan.backward_operations is None or self._update is None
                or (objective, "gradient", shape) not in plan.loss_programs
                or (record_loss and (objective, "value", shape) not in plan.loss_programs)):
            raise RuntimeError("call optimizer._prepare_training before releasing GPU training")
        return plan._gpu_entries(
            (*plan._training_programs(record_loss, objective, output_index=output_index), *self._update_programs),
            reverse_programs=plan._gpu_reverse_programs,
            required=required,
        )

    def _bind_step(self, root_states, facts, spec, *, managed=False, root=None):
        self._check_domain()
        values = self._parameter_values(root_states)
        member_states = (
            tuple(r._state for r in self._roots)
            if ((root is not None and root._member_roots)
                or (self._root is None and len(root_states) != len(self._roots)))
            else root_states
        )
        _check_storage((*values, *self._state_values(spec.state),
                        *(gradient._data for _, gradient in facts if gradient is not None)))
        return _StepBindings(
            self,
            member_states,
            values,
            facts,
            spec,
            managed=managed,
            published_root=self._root if root is None else root,
        )

    def _prepare_zero(self, data):
        if self._zero is None:
            self._zero = p.prepare(p.zero, (data,), source=self._program_source)

    def zero_grad(self, set_to_none: bool = True):
        if type(set_to_none) is not bool:
            raise TypeError("set_to_none must be bool")
        from .program import _capture_program
        if (capture := _capture_program.get()) is not None:
            return capture.zero_grad(self, set_to_none)
        with self._lock_roots():
            if set_to_none:
                for parameter in self._params:
                    parameter._grad = None
                return
            for parameter in self._params:
                if parameter.grad is not None:
                    parameter._grad = Tensor.zeros(parameter.shape, dtype=parameter._dtype_desc, device=parameter.device)

    def _step_general_groups(self) -> None:
        raise NotImplementedError

    def step(self, closure=None):
        loss = None
        if closure is not None:
            from ._grad import enable_grad
            with enable_grad():
                loss = closure()
        from .program import _capture_program
        if (capture := _capture_program.get()) is not None:
            return capture.step(self)

        use_gpu_lease_inplace = (
            self._program_source is None
            and bool(self._params)
            and all(prm.device == "gpu" for prm in self._params)
            and not self._has_active_background_writer()
        )
        if (
            not self._is_full_root_domain
            or self._uses_general_step
            or any(r._prefers_eager for r in self._roots)
            or use_gpu_lease_inplace
        ):
            if use_gpu_lease_inplace:
                with self._lock_roots():
                    for root in self._roots:
                        root._bind()
                    self._check_domain()
                    for grp in self.param_groups:
                        self._settings(grp)
                    for grp in self.param_groups:
                        for prm in grp["params"]:
                            if prm.requires_grad and prm.grad is not None and prm.grad.device != prm.device:
                                raise ValueError("optimizer gradients and parameters must use the same device")
                    self._prepare_eager_from_root_state()
            self._step_general_groups()
            self._committed_steps += 1
            return loss

        with self._lock_roots():
            for root in self._roots:
                root._bind()
            self._check_domain()
            spec = self._step_spec()
            device = self._params[0].device
            _check_options(None, device)
            states = tuple(root._state for root in self._roots)
            facts = _grad_facts(self._params)
            _check_storage((*(value for state in states for value in state),
                            *(gradient._data for _, gradient in facts if gradient is not None)))
            bindings = None
            try:
                if self._update is None and any(gradient is not None for _, gradient in facts):
                    current = self._params[0]._data
                    scratch = _empty(current.shape, device)
                    try:
                        self._prepare_update(current, current, scratch, spec.lr)
                    finally:
                        scratch.close()
                bindings = self._bind_step(states, facts, spec)
                _execute_work(bindings.cursor, device, self._update_programs)
                bindings.commit()
            finally:
                if bindings is not None:
                    bindings.retire()
        return loss


class SGD(Optimizer):
    """Stochastic Gradient Descent supporting momentum, dampening, weight_decay, and Nesterov."""

    _kind = "sgd"
    _step_work = _sgd_work

    def __init__(
        self,
        params,
        lr: float = 0.001,
        momentum: float = 0.0,
        dampening: float = 0.0,
        weight_decay: float = 0.0,
        nesterov: bool = False,
        *,
        maximize: bool = False,
        foreach=None,
        differentiable: bool = False,
        fused=None,
    ):
        if differentiable:
            raise NotImplementedError("differentiable=True is not supported; use functional_call for differentiable updates")
        if nesterov and (momentum <= 0.0 or dampening != 0.0):
            raise ValueError("Nesterov momentum requires positive momentum and zero dampening")
        self._uses_general_step = bool(momentum != 0.0 or weight_decay != 0.0 or nesterov or maximize)
        super().__init__(
            params,
            dict(
                lr=float(lr),
                momentum=float(momentum),
                dampening=float(dampening),
                weight_decay=float(weight_decay),
                nesterov=bool(nesterov),
                maximize=bool(maximize),
            ),
        )

    def _step_general_groups(self) -> None:
        from infernux import compute
        from ._grad import no_grad

        has_gpu = any(
            prm.requires_grad and prm.grad is not None and prm.device == "gpu"
            for group in self.param_groups
            for prm in group["params"]
        )
        gpu_sgd_fn = None
        if has_gpu:
            from . import _gpu_ops

            gpu_sgd_fn = getattr(_gpu_ops, "gpu_sgd_step_param", None)
        ctx = compute.recording() if (has_gpu and gpu_sgd_fn is not None) else contextmanager(lambda: (yield))()
        with ctx, no_grad():
            for group in self.param_groups:
                lr = float(group["lr"])
                mom = float(group.get("momentum", 0.0))
                damp = float(group.get("dampening", 0.0))
                wd = float(group.get("weight_decay", 0.0))
                nesterov = bool(group.get("nesterov", False))
                maximize = bool(group.get("maximize", False))
                for prm in group["params"]:
                    if not prm.requires_grad or prm.grad is None:
                        continue
                    st = self._eager_state.setdefault(id(prm), {})
                    if prm.device == "gpu":
                        if gpu_sgd_fn is not None:
                            gpu_sgd_fn(
                                prm,
                                st,
                                lr=lr,
                                mom=mom,
                                damp=damp,
                                wd=wd,
                                nesterov=nesterov,
                                maximize=maximize,
                            )
                            continue
                        w_t = prm.detach().to(dtype="float32")
                        g_t = prm.grad.detach().to(dtype="float32")
                        g_work_t = -g_t if maximize else g_t
                        if wd != 0.0:
                            g_work_t = g_work_t + w_t * wd
                        if mom != 0.0:
                            mbuf = st.get("momentum_buffer")
                            if not isinstance(mbuf, Tensor) or mbuf.device != "gpu":
                                mbuf = g_work_t.clone()
                            else:
                                mbuf = mbuf * mom + g_work_t * (1.0 - damp)
                            st["momentum_buffer"] = mbuf
                            dp_t = (g_work_t + mbuf * mom) if nesterov else mbuf
                        else:
                            dp_t = g_work_t
                        prm.copy_(w_t - dp_t * lr)
                        continue
                    w = prm.numpy().astype(np.float32, copy=False)
                    g = prm.grad.numpy().astype(np.float32, copy=False)
                    if maximize or wd != 0.0:
                        g_work = -g if maximize else g.copy()
                        if wd != 0.0:
                            g_work = g_work + wd * w
                    else:
                        g_work = g
                    if mom != 0.0:
                        buf = st.get("momentum_buffer")
                        if buf is None:
                            buf = g_work.copy()
                            st["momentum_buffer"] = buf
                        else:
                            buf *= mom
                            buf += (1.0 - damp) * g_work
                        d_p = (g_work + mom * buf) if nesterov else buf
                    else:
                        d_p = g_work
                    w_new = w - lr * d_p
                    _publish_updated_tensor(prm, w_new)
        if has_gpu:
            compute.flush()


class Adam(Optimizer):
    """Adam optimizer supporting both coupled L2 decay and decoupled AdamW weight decay."""

    _kind = "adam"
    _candidate_multiplier = 3

    def __init__(
        self,
        params,
        lr: float = 0.001,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        amsgrad: bool = False,
        *,
        foreach=None,
        maximize: bool = False,
        capturable: bool = False,
        differentiable: bool = False,
        fused=None,
        decoupled_weight_decay: bool = False,
    ):
        if differentiable:
            raise NotImplementedError("differentiable=True is not supported; use functional_call for differentiable updates")
        self._decoupled = bool(decoupled_weight_decay)
        self._uses_general_step = bool(amsgrad or maximize)
        super().__init__(
            params,
            dict(
                lr=float(lr),
                betas=tuple(betas),
                eps=float(eps),
                weight_decay=float(weight_decay),
                amsgrad=bool(amsgrad),
                maximize=bool(maximize),
            ),
        )
        self._moments = ()
        self._fused_adam = False

    def _settings(self, group=None):
        group = self.param_groups[0] if group is None else group
        betas = tuple(group["betas"])
        if len(betas) != 2 or any(not np.isfinite(value) or not 0 <= value < 1 for value in betas):
            raise ValueError("Adam betas require two finite values in [0,1)")
        if any(not np.isfinite(group[name]) or not 0 <= group[name] <= _FLOAT32_MAX for name in ("eps", "weight_decay")):
            raise ValueError("Adam epsilon and weight_decay must be finite nonnegative float32 values")
        return self._learning_rate(group), float(betas[0]), float(betas[1]), np.float32(group["eps"]), np.float32(group["weight_decay"])

    @property
    def _update_programs(self):
        return (*self._moments, *super()._update_programs)

    def _clear_programs(self):
        super()._clear_programs()
        self._moments = ()
        self._fused_adam = False

    def _record(self):
        lr, beta1, beta2, epsilon, decay = self._settings()
        return dict(
            kind=self._kind,
            lr=float(lr),
            betas=(beta1, beta2),
            eps=float(epsilon),
            weight_decay=float(decay),
            committed_steps=self._committed_steps,
            steps=[0 if entry is None else entry[0] for entry in self._state],
        )

    def _prepare_update(self, current, gradient, output, lr, *, native_entry=False):
        if self._update is None:
            settings = self._settings()
            fused_fn = p.adamw_fused_step if self._decoupled else p.adam_fused_step
            use_fused = self._program_source is None or any(
                row.get("recipe", {}).get("operation") == fused_fn.__name__
                for row in self._program_source.record.get("recipes", ())
            )
            if use_fused:
                self._moments = ()
                self._fused_adam = True
                first_out_tmp = _empty(output.shape, output.device)
                second_out_tmp = _empty(output.shape, output.device)
                try:
                    self._update = p.prepare(
                        fused_fn,
                        (
                            current,
                            gradient,
                            current,
                            current,
                            first_out_tmp,
                            second_out_tmp,
                            output,
                            lr,
                            np.float32(settings[1]),
                            np.float32(1 - settings[1]),
                            np.float32(settings[2]),
                            np.float32(1 - settings[2]),
                            np.float32(1),
                            np.float32(1),
                            settings[3],
                            settings[4],
                            np.float32(1),
                        ),
                        own_deferred_samples=True,
                        source=self._program_source,
                    )
                finally:
                    p.retire((first_out_tmp, second_out_tmp), flush=False)
            else:
                self._fused_adam = False
                coupled_wd = np.float32(0.0) if self._decoupled else settings[4]
                self._moments = tuple(
                    p.prepare(
                        p.adam_moment,
                        (current, gradient, current, output, np.float32(beta), np.float32(1 - beta), coupled_wd, np.float32(1)),
                        _MOMENT_POWER=power,
                        own_deferred_samples=True,
                        source=self._program_source,
                    )
                    for power, beta in enumerate(settings[1:3], 1)
                )
                if self._decoupled:
                    self._update = p.prepare(
                        p.adamw_update,
                        (current, current, current, output, lr, np.float32(1), np.float32(1), settings[3], settings[4]),
                        own_deferred_samples=True,
                        source=self._program_source,
                    )
                else:
                    self._update = p.prepare(
                        p.adam_update,
                        (current, current, current, output, lr, np.float32(1), np.float32(1), settings[3]),
                        own_deferred_samples=True,
                        source=self._program_source,
                    )
        if native_entry:
            for program in self._update_programs:
                for variant in p.program_family(program):
                    variant._native_entry()

    def _step_work(self, state, facts, spec, empty, prepare, borrow):
        lr, beta1, beta2, epsilon, decay = spec.settings
        coupled_wd = np.float32(0.0) if self._decoupled else decay
        operations, candidates, changed = [], list(state), []
        moments = list(spec.state)
        for index, (parameter, gradient) in enumerate(facts):
            if gradient is None or not parameter.requires_grad:
                continue
            old = spec.state[index]
            step = 1 if old is None else old[0] + 1
            first, second, updated = (empty(parameter.shape) for _ in range(3))
            c1 = np.float32(1.0 / (1.0 - beta1 ** step))
            c2 = np.float32(1.0 / (1.0 - beta2 ** step))
            if self._fused_adam:
                prev_m, prev_v = (state[index], state[index]) if old is None else old[1:]
                params = (
                    state[index],
                    gradient._data,
                    prev_m,
                    prev_v,
                    first,
                    second,
                    updated,
                    lr,
                    np.float32(beta1),
                    np.float32(1 - beta1),
                    np.float32(beta2),
                    np.float32(1 - beta2),
                    c1,
                    c2,
                    epsilon,
                    decay,
                    np.float32(old is None),
                )
                operations.append(_Operation(prepare(self._update, *params), params))
            else:
                for program, output, beta, previous in zip(
                    self._moments,
                    (first, second),
                    (beta1, beta2),
                    (state[index], state[index]) if old is None else old[1:],
                ):
                    params = (
                        state[index],
                        gradient._data,
                        previous,
                        output,
                        np.float32(beta),
                        np.float32(1 - beta),
                        coupled_wd,
                        np.float32(old is None),
                    )
                    operations.append(_Operation(prepare(program, *params), params))
                if self._decoupled:
                    params = (state[index], first, second, updated, lr, c1, c2, epsilon, decay)
                else:
                    params = (state[index], first, second, updated, lr, c1, c2, epsilon)
                operations.append(_Operation(prepare(self._update, *params), params))
            changed.append(index)
            candidates[index] = updated
            moments[index] = step, borrow(first), borrow(second)
        return _StepWork(operations, candidates, changed, tuple(moments))

    def _step_general_groups(self) -> None:
        from infernux import compute
        from ._grad import no_grad

        has_gpu = any(
            prm.requires_grad and prm.grad is not None and prm.device == "gpu"
            for group in self.param_groups
            for prm in group["params"]
        )
        gpu_adam_fn = None
        if has_gpu:
            from . import _gpu_ops

            gpu_adam_fn = getattr(_gpu_ops, "gpu_adam_step_param", None)
        ctx = compute.recording() if (has_gpu and gpu_adam_fn is not None) else contextmanager(lambda: (yield))()
        with ctx, no_grad():
            for group in self.param_groups:
                lr = float(group["lr"])
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                wd = float(group["weight_decay"])
                amsgrad = bool(group.get("amsgrad", False))
                maximize = bool(group.get("maximize", False))
                for prm in group["params"]:
                    if not prm.requires_grad or prm.grad is None:
                        continue
                    st = self._eager_state.setdefault(id(prm), {})
                    if prm.device == "gpu":
                        if gpu_adam_fn is not None:
                            gpu_adam_fn(
                                prm,
                                st,
                                lr=lr,
                                beta1=beta1,
                                beta2=beta2,
                                eps=eps,
                                wd=wd,
                                decoupled=self._decoupled,
                                amsgrad=amsgrad,
                                maximize=maximize,
                            )
                            continue
                        w_t = prm.detach().to(dtype="float32")
                        g_t = prm.grad.detach().to(dtype="float32")
                        g_sign_t = -g_t if maximize else g_t
                        step = int(st.get("step", 0)) + 1
                        m_t = st.get("exp_avg")
                        v_t = st.get("exp_avg_sq")
                        if not isinstance(m_t, Tensor) or m_t.device != "gpu":
                            m_t = Tensor.zeros(prm.shape, dtype="float32", device="gpu")
                            v_t = Tensor.zeros(prm.shape, dtype="float32", device="gpu")
                        if self._decoupled:
                            g_eff_t = g_sign_t
                            w_base_t = w_t * (1.0 - lr * wd) if wd != 0.0 else w_t
                        else:
                            g_eff_t = (g_sign_t + w_t * wd) if wd != 0.0 else g_sign_t
                            w_base_t = w_t
                        m_new = m_t * beta1 + g_eff_t * (1.0 - beta1)
                        v_new = v_t * beta2 + (g_eff_t * g_eff_t) * (1.0 - beta2)
                        st["exp_avg"] = m_new
                        st["exp_avg_sq"] = v_new
                        st["step"] = step
                        m_hat_t = m_new * (1.0 / (1.0 - beta1 ** step))
                        if amsgrad:
                            from . import functional as F

                            vm_prev = st.get("max_exp_avg_sq")
                            v_max_t = F.maximum(vm_prev, v_new) if (isinstance(vm_prev, Tensor) and vm_prev.device == "gpu") else v_new
                            st["max_exp_avg_sq"] = v_max_t
                            v_hat_t = v_max_t * (1.0 / (1.0 - beta2 ** step))
                        else:
                            v_hat_t = v_new * (1.0 / (1.0 - beta2 ** step))
                        prm.copy_(w_base_t - (m_hat_t / (v_hat_t.sqrt() + eps)) * lr)
                        continue
                    w_src = prm.numpy().astype(np.float32, copy=False)
                    g = prm.grad.numpy().astype(np.float32, copy=False)
                    g_sign = -g if maximize else g
                    step = int(st.get("step", 0)) + 1
                    m = st.get("exp_avg")
                    v = st.get("exp_avg_sq")
                    if m is None:
                        m = np.zeros_like(w_src)
                        v = np.zeros_like(w_src)
                        st["exp_avg"] = m
                        st["exp_avg_sq"] = v
                    if self._decoupled:
                        g_eff = g_sign
                        w_base = w_src * (1.0 - lr * wd) if wd != 0.0 else w_src
                    else:
                        g_eff = g_sign + wd * w_src if wd != 0.0 else g_sign
                        w_base = w_src
                    m *= beta1
                    m += (1.0 - beta1) * g_eff
                    v *= beta2
                    v += (1.0 - beta2) * (g_eff * g_eff)
                    st["step"] = step
                    m_hat = m * (1.0 / (1.0 - beta1 ** step))
                    if amsgrad:
                        v_max = st.get("max_exp_avg_sq")
                        if v_max is None:
                            v_max = v.copy()
                            st["max_exp_avg_sq"] = v_max
                        else:
                            np.maximum(v_max, v, out=v_max)
                        v_hat = v_max * (1.0 / (1.0 - beta2 ** step))
                    else:
                        v_hat = v * (1.0 / (1.0 - beta2 ** step))
                    w_new = w_base - lr * m_hat / (np.sqrt(v_hat) + eps)
                    _publish_updated_tensor(prm, w_new)
        if has_gpu:
            compute.flush()


class AdamW(Adam):
    """Fused decoupled weight-decay AdamW (Loshchilov & Hutter, ICLR 2019)."""

    _kind = "adamw"

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        amsgrad: bool = False,
        *,
        maximize: bool = False,
        foreach=None,
        capturable: bool = False,
        differentiable: bool = False,
        fused=None,
    ):
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
            foreach=foreach,
            maximize=maximize,
            capturable=capturable,
            differentiable=differentiable,
            fused=fused,
            decoupled_weight_decay=True,
        )


# Learning Rate Schedulers (LRScheduler, StepLR, LinearLR, CosineAnnealingLR, SequentialLR)


class LRScheduler:
    def __init__(self, optimizer: Optimizer, last_epoch: int = -1) -> None:
        if not isinstance(optimizer, Optimizer):
            raise TypeError(f"{type(optimizer).__name__} is not an Optimizer")
        self.optimizer = optimizer
        self.base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
        self.last_epoch = int(last_epoch)
        self._last_lr = list(self.base_lrs)
        if last_epoch == -1:
            self.last_epoch = 0
            self._apply_lrs(self.get_lr())
        else:
            self.step()

    def get_lr(self) -> list[float]:
        raise NotImplementedError

    def get_last_lr(self) -> list[float]:
        return list(self._last_lr)

    def _apply_lrs(self, lrs: Sequence[float]) -> None:
        self._last_lr = [float(v) for v in lrs]
        for group, lr_val in zip(self.optimizer.param_groups, self._last_lr):
            group["lr"] = float(lr_val)

    def step(self, epoch: int | None = None) -> None:
        self.last_epoch = (self.last_epoch + 1) if epoch is None else int(epoch)
        self._apply_lrs(self.get_lr())

    def state_dict(self) -> dict:
        return {"base_lrs": list(self.base_lrs), "last_epoch": self.last_epoch, "_last_lr": list(self._last_lr)}

    def load_state_dict(self, state_dict: dict) -> None:
        self.base_lrs = list(state_dict["base_lrs"])
        self.last_epoch = int(state_dict["last_epoch"])
        self._last_lr = list(state_dict["_last_lr"])
        self._apply_lrs(self._last_lr)


class StepLR(LRScheduler):
    def __init__(self, optimizer: Optimizer, step_size: int, gamma: float = 0.1, last_epoch: int = -1) -> None:
        self.step_size = max(1, int(step_size))
        self.gamma = float(gamma)
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> list[float]:
        factor = self.gamma ** (self.last_epoch // self.step_size)
        return [base * factor for base in self.base_lrs]


class LinearLR(LRScheduler):
    def __init__(
        self,
        optimizer: Optimizer,
        start_factor: float = 1.0 / 3.0,
        end_factor: float = 1.0,
        total_iters: int = 5,
        last_epoch: int = -1,
    ) -> None:
        self.start_factor = float(start_factor)
        self.end_factor = float(end_factor)
        self.total_iters = max(1, int(total_iters))
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> list[float]:
        alpha = min(1.0, max(0.0, self.last_epoch / float(self.total_iters)))
        factor = self.start_factor + alpha * (self.end_factor - self.start_factor)
        return [base * factor for base in self.base_lrs]


class CosineAnnealingLR(LRScheduler):
    def __init__(self, optimizer: Optimizer, T_max: int, eta_min: float = 0.0, last_epoch: int = -1) -> None:
        self.T_max = max(1, int(T_max))
        self.eta_min = float(eta_min)
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> list[float]:
        progress = min(self.last_epoch, self.T_max) / float(self.T_max)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [self.eta_min + (base - self.eta_min) * cosine for base in self.base_lrs]


class SequentialLR:
    """Chains warmup + decay schedulers across explicit step milestones."""

    def __init__(self, optimizer: Optimizer, schedulers: Sequence[LRScheduler], milestones: Sequence[int]) -> None:
        if len(schedulers) != len(milestones) + 1:
            raise ValueError("SequentialLR expects len(schedulers) == len(milestones) + 1")
        self.optimizer = optimizer
        self.schedulers = list(schedulers)
        self.milestones = [int(m) for m in milestones]
        self.last_epoch = 0
        self._last_lr = self.schedulers[0].get_last_lr()
        self.schedulers[0]._apply_lrs(self._last_lr)

    def get_last_lr(self) -> list[float]:
        return list(self._last_lr)

    def step(self) -> None:
        self.last_epoch += 1
        idx = 0
        for m in self.milestones:
            if self.last_epoch >= m:
                idx += 1
        sched = self.schedulers[idx]
        local_epoch = self.last_epoch if idx == 0 else (self.last_epoch - self.milestones[idx - 1])
        sched.step(epoch=local_epoch)
        self._last_lr = sched.get_last_lr()
