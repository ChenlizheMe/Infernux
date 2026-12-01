"""Coordinate two-phase hot reload of component fields, GPU columns, model state, and compiled code."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import hashlib
import os
from typing import Any, Callable, Iterable, Mapping
import weakref

import numpy as np


# Field rename history for undo and redo, keyed by stable class identity so
# class-object replacement during hot reload preserves transitive rename chains.

_CLASS_FIELD_EVOLUTION: dict[str, dict[str, str]] = {}


def _evolution_key(cls: type) -> str:
    get_guid = getattr(cls, "_get_type_guid", None)
    if callable(get_guid):
        try:
            guid = get_guid()
            if isinstance(guid, str) and guid:
                return f"guid:{guid}"
        except (AttributeError, TypeError, RuntimeError):
            pass
    return f"qual:{getattr(cls, '__module__', '')}:{getattr(cls, '__qualname__', cls.__name__)}"


def _compose_rename_map(existing: Mapping[str, str], renames: Mapping[str, str]) -> dict[str, str]:
    moves = {old: new for old, new in renames.items() if old and new and old != new}
    updated = {source: moves.get(current, current) for source, current in existing.items()}
    updated.update(moves)
    return updated


def register_field_rename_chain(
    component_type: type,
    renames: Mapping[str, str],
) -> None:
    """Record ``old_field_name -> new_field_name`` transitions for a hot-reloaded component class."""
    if not renames:
        return
    key = _evolution_key(component_type)
    _CLASS_FIELD_EVOLUTION[key] = _compose_rename_map(
        _CLASS_FIELD_EVOLUTION.get(key, {}), renames
    )


def resolve_evolved_field_name(
    target_or_type: Any,
    field_name: str,
    *,
    field_id: str | None = None,
) -> str:
    """Resolve an authored/historical Undo field name to its current live field name."""
    cls = target_or_type if isinstance(target_or_type, type) else (type(target_or_type) if target_or_type is not None else None)
    if cls is not None:
        try:
            from infernux.components.fields import get_serialized_fields

            live_fields = get_serialized_fields(cls)
            if field_id is not None:
                for name, metadata in live_fields.items():
                    if (metadata.field_id or name) == field_id:
                        return name
                raise RuntimeError(f"History field id '{field_id}' is no longer declared on {cls.__name__}")
            if field_name in live_fields:
                return field_name
        except (ImportError, AttributeError, TypeError):
            if hasattr(cls, field_name):
                return field_name
        table = _CLASS_FIELD_EVOLUTION.get(_evolution_key(cls))
        if table and field_name in table:
            return table[field_name]
    return field_name


def clear_field_rename_chains() -> None:
    _CLASS_FIELD_EVOLUTION.clear()


# GPU-owned component columns

_GPU_AUTH_COLUMNS: dict[tuple[type, str], Any] = {}


def mark_column_gpu_authoritative(component_type: type, field_name: str, gpu_tensor_or_buffer: Any) -> None:
    """Mark ``(component_type, field_name)`` as currently authoritative on GPU."""
    _GPU_AUTH_COLUMNS[(component_type, str(field_name))] = gpu_tensor_or_buffer


def clear_column_gpu_authoritative(component_type: type, field_name: str | None = None) -> None:
    if field_name is None:
        for key in [k for k in _GPU_AUTH_COLUMNS if k[0] is component_type]:
            _GPU_AUTH_COLUMNS.pop(key, None)
    else:
        _GPU_AUTH_COLUMNS.pop((component_type, str(field_name)), None)


def get_gpu_authoritative_column(component_type: type, field_name: str) -> Any | None:
    return _GPU_AUTH_COLUMNS.get((component_type, str(field_name)))


def _resize_column_tensor(buf: Any, new_row_count: int) -> Any:
    from infernux.nn._tensor import Tensor

    if not (isinstance(buf, Tensor) and buf.ndim >= 1 and buf.shape[0] != new_row_count):
        return buf
    new_shape = (int(new_row_count), *buf.shape[1:])
    out = Tensor.zeros(*new_shape, dtype=buf._dtype_desc, device=buf.device)
    keep = min(int(buf.shape[0]), int(new_row_count))
    if keep > 0:
        if out.device == "gpu":
            from infernux.nn._gpu_ops import gpu_strided_slice_write

            src_rows = buf[:keep]._contiguous_for_op()
            out = gpu_strided_slice_write(out, src_rows.shape, out.strides, 0, src_rows)
        else:
            out._writable_cpu_numpy()[:keep] = buf.detach().numpy()[:keep]
    return out


def migrate_gpu_authoritative_columns(
    component_type: type,
    renames: Mapping[str, str],
    removed_fields: Iterable[str] = (),
    new_row_count: int | None = None,
) -> dict[str, Any]:
    """Migrate GPU column bindings across renamed fields or expanded row ranges."""
    for key, value in _gpu_column_changes(_GPU_AUTH_COLUMNS, component_type, renames, removed_fields).items():
        if value is None:
            _GPU_AUTH_COLUMNS.pop(key, None)
        else:
            _GPU_AUTH_COLUMNS[key] = value

    migrated: dict[str, Any] = {}
    for (cls, fname), buf in list(_GPU_AUTH_COLUMNS.items()):
        if cls is not component_type:
            continue
        if new_row_count is not None:
            buf = _resize_column_tensor(buf, int(new_row_count))
            _GPU_AUTH_COLUMNS[(cls, fname)] = buf
        migrated[fname] = buf
    return migrated


def _gpu_column_changes(columns, component_type, renames, removed_fields):
    moves = {old: new for old, new in renames.items() if old and new and old != new}
    changes = {(component_type, name): None for name in (*removed_fields, *moves)}
    for old, new in moves.items():
        value = columns.get((component_type, old))
        if value is not None:
            changes[(component_type, new)] = value
    return changes


# Model and optimizer state


@dataclass(frozen=True)
class GraftReport:
    zero_copy_transferred: tuple[str, ...]
    sliced_resized: tuple[str, ...]
    freshly_initialized: tuple[str, ...]
    dropped_parameters: tuple[str, ...]
    optimizer_slots_preserved: int


def _copy_intersection_slice(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Copy overlapping leading hyper-rectangle ``[:min(s0, d0), ...]`` into a copy of ``dst``."""
    out = dst.copy()
    if src.ndim != dst.ndim or src.size == 0 or dst.size == 0:
        return out
    slices = tuple(slice(0, min(int(s), int(d))) for s, d in zip(src.shape, dst.shape))
    out[slices] = src[slices]
    return out


def _copy_intersection_slice_tensor(src_t: Any, dst_t: Any):
    """Copy overlapping leading hyper-rectangle from ``src_t`` into a clone of ``dst_t`` on device."""
    from infernux.nn._tensor import Tensor, _contiguous_strides

    out = dst_t.detach().clone()
    if src_t.ndim != dst_t.ndim or src_t.numel() == 0 or dst_t.numel() == 0:
        return out
    overlap_shape = tuple(min(int(s), int(d)) for s, d in zip(src_t.shape, dst_t.shape))
    slices = tuple(slice(0, k) for k in overlap_shape)
    if out.device == "gpu":
        from infernux.nn._gpu_ops import gpu_strided_slice_write

        src_sub = src_t.detach().to(device="gpu", dtype=out._dtype_desc)[slices]._contiguous_for_op()
        dst_strides = _contiguous_strides(out.shape)
        return gpu_strided_slice_write(out, overlap_shape, dst_strides, 0, src_sub)
    merged_np = _copy_intersection_slice(
        src_t.detach().cpu().numpy(),
        out.detach().numpy(),
    )
    return Tensor(merged_np, dtype=out._dtype_desc, device="cpu")


@dataclass
class _PreparedGraftPlan:
    new_module: Any
    target_optimizer: Any
    param_replacements: dict[str, Any]
    buffer_replacements: dict[str, Any]
    optimizer_groups: tuple[list[Any], ...]
    new_eager_state: dict[int, dict[str, Any]] | None
    committed_steps: int
    report: GraftReport
    before_new_params: dict[str, Any]
    before_new_buffers: dict[str, Any]
    before_opt_state: tuple[Any, ...] | None


def _set_submodule_attr(root: Any, dotted: str, val: Any, dict_attr: str) -> None:
    parts = dotted.split(".")
    cur = root
    for part in parts[:-1]:
        cur = getattr(cur, part)
    getattr(cur, dict_attr)[parts[-1]] = val
    object.__setattr__(cur, parts[-1], val)


def _reset_module_bindings(mod_root: Any) -> None:
    named, modules = mod_root._tree()
    for _, parameter in named:
        parameter._values = parameter._data
        parameter._owner = parameter._slot = None
    mod_root._clear_plans()
    object.__setattr__(mod_root, "_state", None)
    object.__setattr__(mod_root, "_named", ())
    object.__setattr__(mod_root, "_dirty", False)
    for module in modules:
        object.__setattr__(module, "_root_owner", None)


def _prepare_module_graft(
    old_module: Any,
    new_module: Any,
    *,
    old_optimizer: Any = None,
    new_optimizer: Any = None,
    rename_map: Mapping[str, str] | None = None,
) -> _PreparedGraftPlan:
    """Stage all parameter, buffer, and optimizer graft buffers without mutating live modules."""
    from infernux.nn._tensor import Parameter, Tensor

    renames = dict(rename_map or {})
    inv_renames = {v: k for k, v in renames.items()}

    old_params = dict(old_module.named_parameters())
    new_params = dict(new_module.named_parameters())
    old_buffers = dict(old_module.named_buffers())
    new_buffers = dict(new_module.named_buffers())

    zero_copy: list[str] = []
    resized: list[str] = []
    fresh: list[str] = []
    claimed_old: set[str] = set()

    param_replacements: dict[str, Parameter] = {}
    old_param_to_new_param: dict[int, tuple[Parameter, bool]] = {}

    for new_name, new_p in new_params.items():
        src_name = new_name if new_name in old_params else inv_renames.get(new_name, "")
        if not src_name or src_name not in old_params:
            fresh.append(new_name)
            continue
        claimed_old.add(src_name)
        old_p = old_params[src_name]
        if old_p.shape == new_p.shape and old_p.dtype == new_p.dtype and old_p.device == new_p.device:
            grafted_p = Parameter._from_buffer(
                old_p._data, old_p.shape, dtype_desc=old_p._dtype_desc, requires_grad=new_p.requires_grad
            )
            if old_p.grad is not None and new_p.requires_grad:
                grafted_p._grad = old_p.grad.detach()
            param_replacements[new_name] = grafted_p
            old_param_to_new_param[id(old_p)] = (grafted_p, False)
            zero_copy.append(new_name)
        elif old_p.ndim == new_p.ndim:
            merged_t = _copy_intersection_slice_tensor(old_p, new_p)
            grafted_p = Parameter(merged_t, dtype=new_p._dtype_desc, device=new_p.device, requires_grad=new_p.requires_grad)
            if old_p.grad is not None and new_p.requires_grad:
                grad_dt = new_p.grad._dtype_desc if new_p.grad is not None else new_p._dtype_desc
                grad_zero = Tensor.zeros(new_p.shape, dtype=grad_dt, device=new_p.device)
                grafted_p._grad = _copy_intersection_slice_tensor(old_p.grad, grad_zero)
            param_replacements[new_name] = grafted_p
            old_param_to_new_param[id(old_p)] = (grafted_p, True)
            resized.append(new_name)
        else:
            fresh.append(new_name)

    buffer_replacements: dict[str, Any] = {}
    for bname, new_b in new_buffers.items():
        src_bname = bname if bname in old_buffers else inv_renames.get(bname, "")
        if not src_bname or src_bname not in old_buffers or old_buffers[src_bname] is None or new_b is None:
            continue
        old_b = old_buffers[src_bname]
        if old_b.shape == new_b.shape and old_b.dtype == new_b.dtype and old_b.device == new_b.device:
            buffer_replacements[bname] = old_b.detach().clone()
        elif old_b.ndim == new_b.ndim:
            buffer_replacements[bname] = _copy_intersection_slice_tensor(old_b, new_b)

    preserved_opt_slots = 0
    target_opt = new_optimizer if new_optimizer is not None else old_optimizer
    new_eager: dict[int, dict[str, Any]] | None = None
    before_opt_state: tuple[Any, ...] | None = None
    optimizer_groups: tuple[list[Any], ...] = ()
    committed_steps = int(getattr(old_optimizer, "_committed_steps", 0)) if old_optimizer is not None else 0

    if target_opt is not None:
        before_eager = getattr(target_opt, "_eager_state", None)
        before_group_params = tuple(list(group["params"]) for group in target_opt.param_groups)
        before_opt_state = (
            {k: dict(v) for k, v in before_eager.items()} if isinstance(before_eager, dict) else None,
            getattr(target_opt, "_is_full_root_domain", False),
            int(getattr(target_opt, "_committed_steps", 0)),
            getattr(target_opt, "_params", ()),
            before_group_params,
            getattr(target_opt, "_root", None),
            getattr(target_opt, "_state", ()),
        )
        if target_opt is old_optimizer:
            owned_before = {id(p) for p in old_params.values()}
            replacements = {key: pair[0] for key, pair in old_param_to_new_param.items()}
        else:
            owned_before = set()
            replacements = {id(new_params[name]): value for name, value in param_replacements.items()}
        optimizer_groups = tuple(
            [replacements.get(id(param), param) for param in group
             if id(param) not in owned_before or id(param) in replacements]
            for group in before_group_params
        )
        if (target_opt is old_optimizer and len(optimizer_groups) == 1
                and {id(param) for param in before_group_params[0]} == owned_before):
            optimizer_groups[0].extend(new_params[name] for name in fresh)
        old_eager: dict[int, dict[str, Any]] = {}
        for p_old in list(getattr(old_optimizer, "_params", ())):
            st_d = (
                old_optimizer.get_param_state(p_old)
                if hasattr(old_optimizer, "get_param_state")
                else (getattr(old_optimizer, "_eager_state", None) or {}).get(id(p_old))
            )
            if st_d is not None:
                old_eager[id(p_old)] = st_d

        new_eager = {}
        for old_pid, st_dict in old_eager.items():
            mapped = old_param_to_new_param.get(old_pid)
            if mapped is None:
                continue
            target_p, was_resized = mapped
            new_slot: dict[str, Any] = {"step": int(st_dict.get("step", 0))}
            for m_key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer", "velocity"):
                if m_key not in st_dict or st_dict[m_key] is None:
                    continue
                m_val = st_dict[m_key]
                if isinstance(m_val, Tensor):
                    if was_resized and m_val.shape != target_p.shape:
                        base_z = Tensor.zeros(target_p.shape, dtype=m_val._dtype_desc, device=target_p.device)
                        new_slot[m_key] = _copy_intersection_slice_tensor(m_val, base_z)
                    else:
                        new_slot[m_key] = m_val.detach().clone()
                else:
                    m_arr = np.asarray(m_val, dtype=np.float32)
                    if was_resized and m_arr.shape != target_p.shape:
                        base_zeros = np.zeros(target_p.shape, dtype=np.float32)
                        m_arr = _copy_intersection_slice(m_arr, base_zeros)
                    else:
                        m_arr = m_arr.copy()
                    new_slot[m_key] = Tensor(m_arr, device="gpu") if target_p.device == "gpu" else m_arr
            new_eager[id(target_p)] = new_slot
            preserved_opt_slots += 1

    dropped = tuple(k for k in old_params if k not in claimed_old)
    report = GraftReport(
        zero_copy_transferred=tuple(zero_copy),
        sliced_resized=tuple(resized),
        freshly_initialized=tuple(fresh),
        dropped_parameters=dropped,
        optimizer_slots_preserved=preserved_opt_slots,
    )
    return _PreparedGraftPlan(
        new_module=new_module,
        target_optimizer=target_opt,
        param_replacements=param_replacements,
        buffer_replacements=buffer_replacements,
        optimizer_groups=optimizer_groups,
        new_eager_state=new_eager,
        committed_steps=committed_steps,
        report=report,
        before_new_params=new_params,
        before_new_buffers=new_buffers,
        before_opt_state=before_opt_state,
    )


def _commit_prepared_graft(plan: _PreparedGraftPlan) -> GraftReport:
    _reset_module_bindings(plan.new_module)
    for pname, p_obj in plan.param_replacements.items():
        _set_submodule_attr(plan.new_module, pname, p_obj, "_parameters")
    for bname, b_obj in plan.buffer_replacements.items():
        _set_submodule_attr(plan.new_module, bname, b_obj, "_buffers")

    plan.new_module._bind()

    if plan.target_optimizer is not None and plan.new_eager_state is not None:
        target_opt = plan.target_optimizer
        target_opt._eager_state = plan.new_eager_state
        target_opt._is_full_root_domain = False
        target_opt._committed_steps = plan.committed_steps
        for group, params in zip(target_opt.param_groups, plan.optimizer_groups):
            group["params"] = params
        target_opt._params = tuple(param for params in plan.optimizer_groups for param in params)
        target_opt._root = plan.new_module
        target_opt._state = (None,) * len(target_opt._params)
    return plan.report


def _rollback_prepared_graft(plan: _PreparedGraftPlan) -> None:
    _reset_module_bindings(plan.new_module)
    for pname, orig_p in plan.before_new_params.items():
        _set_submodule_attr(plan.new_module, pname, orig_p, "_parameters")
    for bname, orig_b in plan.before_new_buffers.items():
        _set_submodule_attr(plan.new_module, bname, orig_b, "_buffers")
    plan.new_module._bind()
    if plan.target_optimizer is not None and plan.before_opt_state is not None:
        (
            eager_before,
            full_domain,
            steps_before,
            params_before,
            original_groups,
            root_before,
            state_before,
        ) = plan.before_opt_state
        plan.target_optimizer._eager_state = eager_before
        plan.target_optimizer._is_full_root_domain = full_domain
        plan.target_optimizer._committed_steps = steps_before
        plan.target_optimizer._params = params_before
        for group, params in zip(plan.target_optimizer.param_groups, original_groups):
            group["params"] = params
        plan.target_optimizer._root = root_before
        plan.target_optimizer._state = state_before


def graft_module_and_optimizer_state(
    old_module: Any,
    new_module: Any,
    *,
    old_optimizer: Any = None,
    new_optimizer: Any = None,
    rename_map: Mapping[str, str] | None = None,
) -> GraftReport:
    """Transfer live parameters, gradients, registered buffers, and optimizer state."""
    plan = _prepare_module_graft(
        old_module,
        new_module,
        old_optimizer=old_optimizer,
        new_optimizer=new_optimizer,
        rename_map=rename_map,
    )
    return _commit_prepared_graft(plan)


# Dependency hashes and compiled kernel invalidation


def compute_normalized_ast_hash(source: bytes | str) -> str:
    """Compute a docstring/comment/line-number-insensitive normalized AST SHA-256 digest."""
    text = source.decode("utf-8", errors="replace") if isinstance(source, bytes) else str(source)
    try:
        tree = ast.parse(text)
        dumped = ast.dump(tree, annotate_fields=True, include_attributes=False)
        return hashlib.sha256(dumped.encode("utf-8")).hexdigest()
    except SyntaxError:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


class TransitiveIrCacheRegistry:
    """Tracks compiled ``@inx.jit`` / ``@inx.compute.kernel`` / Slang caches keyed by source Merkle hash."""

    def __init__(self) -> None:
        self._merkle_by_path: dict[str, str] = {}
        self._invalidators: dict[str, list[Callable[[str, str], None]]] = {}
        self.invalidation_events: list[tuple[str, str, str]] = []

    @staticmethod
    def _norm(path: str) -> str:
        return os.path.normcase(os.path.abspath(path))

    def register_kernel_invalidator(self, source_path: str, callback: Callable[[str, str], None]) -> None:
        key = self._norm(source_path)
        self._invalidators.setdefault(key, []).append(callback)

    def clear_invalidators(self, source_path: str | None = None) -> None:
        if source_path is None:
            self._invalidators.clear()
        else:
            self._invalidators.pop(self._norm(source_path), None)

    def compute_merkle_closure(
        self,
        sources_by_path: Mapping[str, bytes | str],
        dependencies_by_path: Mapping[str, Iterable[str]],
    ) -> dict[str, str]:
        """Compute transitive Merkle hashes across a static/runtime import graph (handling cycles safely)."""
        ast_hashes: dict[str, str] = {}
        norm_deps: dict[str, tuple[str, ...]] = {}
        for p, src in sources_by_path.items():
            np_key = self._norm(p)
            ast_hashes[np_key] = compute_normalized_ast_hash(src)
            norm_deps[np_key] = tuple(sorted({self._norm(d) for d in dependencies_by_path.get(p, ()) if d}))

        memo: dict[str, str] = {}
        visiting: set[str] = set()

        def _merkle(node: str) -> str:
            if node in memo:
                return memo[node]
            if node in visiting:
                return ast_hashes.get(node, self._merkle_by_path.get(node, ""))
            visiting.add(node)
            h = hashlib.sha256()
            h.update(b"self:")
            h.update(ast_hashes.get(node, self._merkle_by_path.get(node, "")).encode("ascii"))
            for dep in norm_deps.get(node, ()):
                h.update(b"|dep:")
                h.update(dep.encode("utf-8"))
                h.update(b"=")
                h.update(_merkle(dep).encode("ascii"))
            visiting.remove(node)
            digest = h.hexdigest()
            memo[node] = digest
            return digest

        return {node: _merkle(node) for node in ast_hashes}

    def prepare_invalidation(
        self,
        sources_by_path: Mapping[str, bytes | str],
        dependencies_by_path: Mapping[str, Iterable[str]],
    ) -> tuple[dict[str, str], dict[str, str | None], tuple[tuple[str, str, str], ...]]:
        """Compute staged Merkle digests and invalidated paths without mutating live registry state."""
        new_merkles = self.compute_merkle_closure(sources_by_path, dependencies_by_path)
        before_merkles: dict[str, str | None] = {}
        events: list[tuple[str, str, str]] = []
        for norm_p, new_digest in new_merkles.items():
            old_digest = self._merkle_by_path.get(norm_p)
            before_merkles[norm_p] = old_digest
            if old_digest is not None and old_digest != new_digest:
                events.append((norm_p, old_digest, new_digest))
        return new_merkles, before_merkles, tuple(events)

    def apply_prepared_invalidation(
        self,
        new_merkles: Mapping[str, str],
        events: Iterable[tuple[str, str, str]],
    ) -> tuple[str, ...]:
        for norm_p, new_digest in new_merkles.items():
            self._merkle_by_path[norm_p] = new_digest
        invalidated: list[str] = []
        for norm_p, old_digest, new_digest in events:
            invalidated.append(norm_p)
            self.invalidation_events.append((norm_p, old_digest, new_digest))
            for cb in tuple(self._invalidators.get(norm_p, ())):
                cb(norm_p, new_digest)
        return tuple(invalidated)

    def restore_merkles(self, before_merkles: Mapping[str, str | None], event_count_before: int) -> None:
        for norm_p, old_digest in before_merkles.items():
            if old_digest is None:
                self._merkle_by_path.pop(norm_p, None)
            else:
                self._merkle_by_path[norm_p] = old_digest
        del self.invalidation_events[event_count_before:]

    def update_and_invalidate(
        self,
        sources_by_path: Mapping[str, bytes | str],
        dependencies_by_path: Mapping[str, Iterable[str]],
    ) -> tuple[str, ...]:
        """Recompute dependency hashes and invalidate modules whose hashes changed."""
        new_merkles, _before, events = self.prepare_invalidation(sources_by_path, dependencies_by_path)
        return self.apply_prepared_invalidation(new_merkles, events)


IR_CACHE_REGISTRY = TransitiveIrCacheRegistry()


# Two-phase reload transaction


@dataclass
class PreloadPluginUnit:
    plugin_id: str
    preload_fn: Callable[[], Any]
    unload_fn: Callable[[], None] | None = None
    _active: bool = False
    _teardown_callbacks: list[Callable[[], None]] = field(default_factory=list)

    def register_teardown(self, fn: Callable[[], None]) -> None:
        self._teardown_callbacks.append(fn)

    def unload(self) -> None:
        errors: list[Exception] = []
        for fn in reversed(self._teardown_callbacks):
            try:
                fn()
            except Exception as exc:
                errors.append(exc)
        self._teardown_callbacks.clear()
        if self.unload_fn is not None and self._active:
            try:
                self.unload_fn()
            except Exception as exc:
                errors.append(exc)
        self._active = False
        if errors:
            if len(errors) == 1:
                raise errors[0]
            raise ExceptionGroup(f"PreloadPluginUnit '{self.plugin_id}' unload failed", errors)

    def load(self) -> Any:
        if self._active:
            return None
        self._active = True
        try:
            res = self.preload_fn()
        except Exception as error:
            try:
                self.unload()
            except Exception as cleanup_error:
                raise ExceptionGroup("Preload and cleanup failed", [error, cleanup_error]) from None
            raise
        if callable(res):
            self._teardown_callbacks.append(res)
        return res


class EpochReloadTransaction:
    """Two-phase (prepare -> commit / rollback) coordinator for reload state transitions.

    Phase 1 (``prepare``) validates inputs, computes Merkle hashes, captures exact
    before-images, and allocates shadow resized GPU/CPU columns and parameter buffers
    without mutating live tables or modules.
    Phase 2 (``commit``) swaps the prepared state atomically and rolls back every
    live table and plugin unit on failure.
    """

    _epoch_counter: int = 0

    def __init__(self) -> None:
        self._staged_renames: list[tuple[type, dict[str, str], tuple[str, ...], int | None]] = []
        self._staged_grafts: list[tuple[Any, Any, Any, Any, dict[str, str] | None]] = []
        self._staged_preloads: list[tuple[PreloadPluginUnit | None, PreloadPluginUnit]] = []
        self._staged_sources: dict[str, bytes | str] = {}
        self._staged_deps: dict[str, tuple[str, ...]] = {}

        self._prepared = False
        self._committed = False
        self._rolled_back = False

        self._before_class_evolution: dict[str, dict[str, str] | None] = {}
        self._prepared_class_evolution: dict[str, dict[str, str]] = {}

        self._before_gpu_columns: dict[tuple[type, str], tuple[bool, Any]] = {}
        self._prepared_gpu_columns: dict[tuple[type, str], Any | None] = {}

        self._prepared_graft_plans: list[_PreparedGraftPlan] = []
        self._prepared_merkles: dict[str, str] = {}
        self._before_merkles: dict[str, str | None] = {}
        self._prepared_ir_events: tuple[tuple[str, str, str], ...] = ()
        self._ir_event_count_before: int = 0

        self._unloaded_units: list[PreloadPluginUnit] = []
        self._activated_units: list[PreloadPluginUnit] = []
        self._grafts_applied_count: int = 0
        self._tables_swapped = False
        self._ir_applied = False

        self.graft_reports: list[GraftReport] = []
        self.invalidated_ir_paths: tuple[str, ...] = ()
        self.rollback_errors: list[Exception] = []
        self.epoch_id: int = 0

    @property
    def prepared(self) -> bool:
        return self._prepared and not self._rolled_back

    @property
    def committed(self) -> bool:
        return self._committed and not self._rolled_back

    @property
    def rolled_back(self) -> bool:
        return self._rolled_back

    def _ensure_mutable_staging(self) -> None:
        if self._committed:
            raise RuntimeError("EpochReloadTransaction has already been committed")
        if self._rolled_back:
            raise RuntimeError("EpochReloadTransaction has already been rolled back")
        if self._prepared:
            raise RuntimeError("EpochReloadTransaction is already prepared; stage inputs before prepare()")

    def stage_field_renames(
        self,
        component_type: type,
        renames: Mapping[str, str],
        *,
        removed_fields: Iterable[str] = (),
        new_row_count: int | None = None,
    ) -> None:
        self._ensure_mutable_staging()
        if not isinstance(component_type, type):
            raise TypeError(f"component_type must be a class, got {type(component_type).__name__}")
        clean_renames = {str(k): str(v) for k, v in renames.items() if k and v and k != v}
        targets = list(clean_renames.values())
        if len(targets) != len(set(targets)):
            raise ValueError(f"Ambiguous duplicate target field names in rename map for {component_type.__name__}")
        self._staged_renames.append(
            (component_type, clean_renames, tuple(str(r) for r in removed_fields), new_row_count)
        )

    def stage_module_graft(
        self,
        old_module: Any,
        new_module: Any,
        *,
        old_optimizer: Any = None,
        new_optimizer: Any = None,
        rename_map: Mapping[str, str] | None = None,
    ) -> None:
        self._ensure_mutable_staging()
        if old_module is None or new_module is None:
            raise ValueError("stage_module_graft requires non-None old_module and new_module")
        self._staged_grafts.append(
            (old_module, new_module, old_optimizer, new_optimizer, dict(rename_map) if rename_map else None)
        )

    def stage_plugin_preload(
        self,
        previous_unit: PreloadPluginUnit | None,
        next_unit: PreloadPluginUnit,
    ) -> None:
        self._ensure_mutable_staging()
        if not isinstance(next_unit, PreloadPluginUnit) or not callable(next_unit.preload_fn):
            raise TypeError("next_unit must be a PreloadPluginUnit with a callable preload_fn")
        self._staged_preloads.append((previous_unit, next_unit))

    def stage_source_closure(
        self,
        sources_by_path: Mapping[str, bytes | str],
        dependencies_by_path: Mapping[str, Iterable[str]],
    ) -> None:
        self._ensure_mutable_staging()
        self._staged_sources.update(sources_by_path)
        for k, deps in dependencies_by_path.items():
            self._staged_deps[k] = tuple(deps)

    def prepare(self) -> None:
        """Phase 1: validate staged operations, capture before-images, and build shadow buffers."""
        if self._rolled_back:
            raise RuntimeError("EpochReloadTransaction has already been rolled back")
        if self._committed:
            raise RuntimeError("EpochReloadTransaction has already been committed")
        if self._prepared:
            return

        # 1. Stage field rename evolution tables and shadow GPU column buffers without mutating globals.
        working_class_evo: dict[type, dict[str, str]] = {}
        working_gpu_cols: dict[tuple[type, str], Any | None] = {}

        affected_types = {comp_cls for comp_cls, _r, _rem, _rows in self._staged_renames}
        for comp_cls in affected_types:
            evo_key = _evolution_key(comp_cls)
            existing_cls = _CLASS_FIELD_EVOLUTION.get(evo_key)
            self._before_class_evolution[evo_key] = dict(existing_cls) if existing_cls is not None else None
            working_class_evo[evo_key] = dict(existing_cls) if existing_cls is not None else {}

            for (cls_key, fname), buf in _GPU_AUTH_COLUMNS.items():
                if cls_key is comp_cls:
                    self._before_gpu_columns[(cls_key, fname)] = (True, buf)
                    working_gpu_cols[(cls_key, fname)] = buf

        for comp_cls, renames, removed_fields, new_row_count in self._staged_renames:
            evo_key = _evolution_key(comp_cls)
            if renames:
                working_class_evo[evo_key] = _compose_rename_map(working_class_evo[evo_key], renames)
            changes = _gpu_column_changes(working_gpu_cols, comp_cls, renames, removed_fields)
            for key in changes:
                self._before_gpu_columns.setdefault(key, (key in _GPU_AUTH_COLUMNS, _GPU_AUTH_COLUMNS.get(key)))
            working_gpu_cols.update(changes)
            if new_row_count is not None:
                for (cls_key, fname), cur_buf in list(working_gpu_cols.items()):
                    if cls_key is comp_cls and cur_buf is not None:
                        working_gpu_cols[(cls_key, fname)] = _resize_column_tensor(cur_buf, int(new_row_count))

        self._prepared_class_evolution = working_class_evo
        self._prepared_gpu_columns = working_gpu_cols

        # 2. Stage shadow parameter/buffer/optimizer grafts without mutating live modules.
        self._prepared_graft_plans = [
            _prepare_module_graft(old_m, new_m, old_optimizer=old_opt, new_optimizer=new_opt, rename_map=rmap)
            for old_m, new_m, old_opt, new_opt, rmap in self._staged_grafts
        ]

        # 3. Precompute transitive AST Merkle digests without mutating IR_CACHE_REGISTRY.
        if self._staged_sources:
            self._ir_event_count_before = len(IR_CACHE_REGISTRY.invalidation_events)
            (
                self._prepared_merkles,
                self._before_merkles,
                self._prepared_ir_events,
            ) = IR_CACHE_REGISTRY.prepare_invalidation(self._staged_sources, self._staged_deps)

        self._prepared = True

    def commit(self) -> int:
        """Phase 2: atomically publish prepared state; restore exact before-image on failure."""
        if self._rolled_back:
            raise RuntimeError("EpochReloadTransaction has already been rolled back")
        if self._committed:
            return self.epoch_id
        if not self._prepared:
            self.prepare()

        try:
            for prev_unit, _next_unit in self._staged_preloads:
                if prev_unit is not None and prev_unit._active:
                    self._unloaded_units.append(prev_unit)
                    prev_unit.unload()

            for _prev_unit, next_unit in self._staged_preloads:
                if not next_unit._active:
                    next_unit.load()
                    self._activated_units.append(next_unit)

            self._tables_swapped = True
            for comp_cls, table in self._prepared_class_evolution.items():
                if table:
                    _CLASS_FIELD_EVOLUTION[comp_cls] = dict(table)
            for key, buf_or_none in self._prepared_gpu_columns.items():
                if buf_or_none is None:
                    _GPU_AUTH_COLUMNS.pop(key, None)
                else:
                    _GPU_AUTH_COLUMNS[key] = buf_or_none

            self.graft_reports.clear()
            for graft_plan in self._prepared_graft_plans:
                self._grafts_applied_count += 1
                report = _commit_prepared_graft(graft_plan)
                self.graft_reports.append(report)

            if self._staged_sources:
                self._ir_applied = True
                self.invalidated_ir_paths = IR_CACHE_REGISTRY.apply_prepared_invalidation(
                    self._prepared_merkles, self._prepared_ir_events
                )

            EpochReloadTransaction._epoch_counter += 1
            self.epoch_id = EpochReloadTransaction._epoch_counter
            self._committed = True
            return self.epoch_id
        except Exception as error:
            self.rollback()
            if self.rollback_errors:
                raise ExceptionGroup("Reload and rollback failed", [error, *self.rollback_errors]) from None
            raise

    def rollback(self) -> None:
        """Restore exact pre-commit state across plugins, schemas, GPU columns, modules, and IR caches."""
        if self._rolled_back:
            return

        errors: list[Exception] = []

        if self._ir_applied:
            try:
                IR_CACHE_REGISTRY.restore_merkles(self._before_merkles, self._ir_event_count_before)
                self.invalidated_ir_paths = ()
            except Exception as exc:
                errors.append(exc)
            self._ir_applied = False

        for idx in range(self._grafts_applied_count - 1, -1, -1):
            try:
                _rollback_prepared_graft(self._prepared_graft_plans[idx])
            except Exception as exc:
                errors.append(exc)
        self._grafts_applied_count = 0
        self.graft_reports.clear()

        if self._tables_swapped:
            for key, (was_present, orig_buf) in self._before_gpu_columns.items():
                if was_present:
                    _GPU_AUTH_COLUMNS[key] = orig_buf
                else:
                    _GPU_AUTH_COLUMNS.pop(key, None)
            for comp_cls, prev_table in self._before_class_evolution.items():
                if prev_table is None:
                    _CLASS_FIELD_EVOLUTION.pop(comp_cls, None)
                else:
                    _CLASS_FIELD_EVOLUTION[comp_cls] = dict(prev_table)
            self._tables_swapped = False

        for unit in reversed(self._activated_units):
            try:
                unit.unload()
            except Exception as exc:
                errors.append(exc)
        self._activated_units.clear()

        for prev_unit in reversed(self._unloaded_units):
            try:
                prev_unit.load()
            except Exception as exc:
                errors.append(exc)
        self._unloaded_units.clear()

        self._committed = False
        self._rolled_back = True
        if errors:
            self.rollback_errors.extend(errors)
            try:
                from infernux.debug import Debug

                for err in errors:
                    Debug.log_warning(f"EpochReloadTransaction rollback diagnostic: {err}")
            except ImportError:
                pass


__all__ = [
    "EpochReloadTransaction",
    "GraftReport",
    "IR_CACHE_REGISTRY",
    "PreloadPluginUnit",
    "TransitiveIrCacheRegistry",
    "clear_column_gpu_authoritative",
    "clear_field_rename_chains",
    "compute_normalized_ast_hash",
    "get_gpu_authoritative_column",
    "graft_module_and_optimizer_state",
    "mark_column_gpu_authoritative",
    "migrate_gpu_authoritative_columns",
    "register_field_rename_chain",
    "resolve_evolved_field_name",
]
