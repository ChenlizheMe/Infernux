"""Immutable runtime dispatch epochs for Python component execution.

The editor and Player publish one :class:`RuntimeRevisionEpoch` at an owner
safe point.  A frame keeps a strong reference to the epoch it captured, so a
body reload cannot change fixed/physics/update phases halfway through a
frame.  This module is intentionally independent from the component lifecycle
mixins; it is the single owner of revision-aware dispatch state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from contextlib import contextmanager, nullcontext
from functools import partial
from types import FunctionType, MappingProxyType, MethodType
import inspect
import sys
import threading
import weakref
from infernux.execution import capture_execution_scope, component_execution
from .runtime_worlds import current_world_runtime
from typing import Any, Callable, Iterable, Mapping, Optional


RUNTIME_PHASE_NAMES = (
    "update",
    "fixed_update",
    "late_update",
    "physics_pre_step",
    "physics_post_step",
    "animation_update",
)
RUNTIME_SCHEDULER_PHASES = (
    "fixed_update", "physics_pre_step", "physics_post_step",
    "update", "animation_update", "late_update",
)
_MOUSE_CALLBACKS = (
    "on_mouse_enter", "on_mouse_over", "on_mouse_exit", "on_mouse_down",
    "on_mouse_drag", "on_mouse_up", "on_mouse_up_as_button",
)
_MOUSE_HOVER_CALLBACKS = frozenset(("on_mouse_enter", "on_mouse_over", "on_mouse_exit"))
_MISSING = object()
_PHASE_INDEX = {name: index for index, name in enumerate(RUNTIME_PHASE_NAMES)}


def _missing_runtime_phase(*_args: Any) -> None:
    return None


# Each component publishes its own epoch, but the inherited callbacks are
# often the very same function. Keep only immutable signature inputs here.
_simple_contracts = weakref.WeakKeyDictionary()


def _method_call_contract(raw: Any, kind: str) -> tuple[str, tuple[int, ...]]:
    # Binding a class method creates a new object for each subclass. Its
    # signature depends on the function and binding mode, not the subclass.
    bound = type(raw) is MethodType
    function = raw.__func__ if bound else raw
    if type(function) is not FunctionType or function.__kwdefaults__:
        return _inspect_method_call_contract(raw, kind)
    attributes = function.__dict__
    if attributes and not (len(attributes) == 1 and "__infernux_default_lifecycle__" in attributes):
        return _inspect_method_call_contract(raw, kind)
    defaults = function.__defaults__
    if defaults and any(value is not None and type(value) is not bool and type(value) is not str for value in defaults):
        return _inspect_method_call_contract(raw, kind)
    # Never retain user-defined annotation objects or mutable defaults. Their
    # repr can change in place, and they can retain a whole reload generation.
    annotations = tuple(function.__annotations__.items())
    for name, value in annotations:
        if type(name) is not str or not (type(value) is str or value is None or value is Any or
                                         value is int or value is float or value is str or value is bool):
            return _inspect_method_call_contract(raw, kind)
    stamp = (function.__code__, kind, bound, defaults, annotations)
    previous = _simple_contracts.get(function)
    if previous is not None and previous[0] == stamp:
        return previous[1]
    contract = _inspect_method_call_contract(raw, kind)
    _simple_contracts[function] = (stamp, contract)
    return contract


def _inspect_method_call_contract(raw: Any, kind: str) -> tuple[str, tuple[int, ...]]:
    """Describe the bound signature and positional runtime event call forms."""
    try:
        signature = inspect.signature(raw)
    except (TypeError, ValueError):
        return "<unknown>", ()
    parameters = tuple(signature.parameters.values())
    bindable = kind != "instance" or bool(parameters)
    try:
        if kind == "instance" and parameters:
            parameters = parameters[1:]
            signature = signature.replace(parameters=parameters)
        display = str(signature)
    except (TypeError, ValueError):
        display = "<unknown>"

    if not bindable:
        return display, ()
    minimum = maximum = 0
    variadic = False
    for parameter in parameters:
        if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            maximum += 1
            minimum += parameter.default is inspect.Parameter.empty
        elif parameter.kind == inspect.Parameter.VAR_POSITIONAL:
            variadic = True
        elif parameter.kind == inspect.Parameter.KEYWORD_ONLY and parameter.default is inspect.Parameter.empty:
            return display, ()
    # Runtime events carry at most three positional values.
    maximum = 3 if variadic else min(3, maximum)
    return display, tuple(range(minimum, maximum + 1))


@dataclass(frozen=True)
class RuntimeMethodDescriptor:
    """One method as it existed when its owning epoch was built."""

    name: str
    raw: Any
    kind: str
    signature: str = field(init=False)
    accepted_arg_counts: tuple[int, ...] = field(init=False)

    def __post_init__(self) -> None:
        signature, counts = _method_call_contract(self.raw, self.kind)
        object.__setattr__(self, "signature", signature)
        object.__setattr__(self, "accepted_arg_counts", counts)

    @property
    def bind_instance(self) -> bool:
        return self.kind == "instance"

    def invoke(self, instance: Any, *args: Any) -> Any:
        if self.kind == "instance":
            return self.raw(instance, *args)
        return self.raw(*args)

    def bind(self, instance: Any) -> Any:
        if self.kind == "instance":
            return self.raw.__get__(instance, type(instance))
        return self.raw

    def accepts_arg_count(self, count: int) -> bool:
        """Return whether the already-built descriptor accepts *count* args."""
        return int(count) in self.accepted_arg_counts

    def preferred_arg_count(self, maximum: int) -> Optional[int]:
        """Choose the largest accepted arity not exceeding *maximum*."""
        maximum = int(maximum)
        for count in reversed(self.accepted_arg_counts):
            if count <= maximum:
                return count
        return None


@dataclass(frozen=True)
class RuntimeTypeDispatchDescriptor:
    """Immutable phase and helper lookup table for one component type."""

    component_type: type
    epoch_id: int
    phase_methods: tuple[Optional[RuntimeMethodDescriptor], ...]
    methods: Mapping[str, RuntimeMethodDescriptor]
    _phase_dispatch: tuple[tuple[Any, bool], ...] = field(init=False, repr=False, compare=False)
    _phase_invokers: tuple[Any, ...] = field(init=False, repr=False, compare=False)
    _phase_fast_invokers: tuple[Any, ...] = field(init=False, repr=False, compare=False)
    _phase_presence: tuple[bool, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if len(self.phase_methods) != len(RUNTIME_PHASE_NAMES):
            raise ValueError("runtime phase descriptor has an invalid phase count")
        object.__setattr__(self, "methods", MappingProxyType(dict(self.methods)))
        object.__setattr__(
            self, "_phase_presence", tuple(method is not None for method in self.phase_methods)
        )
        dispatch = []
        invokers = []
        fast_invokers = []
        for phase, method in zip(RUNTIME_PHASE_NAMES, self.phase_methods):
            if method is None:
                dispatch.append((_missing_runtime_phase, True))
                invokers.append(_missing_runtime_phase)
                fast_invokers.append(_missing_runtime_phase)
                continue

            dispatch.append((method.raw, method.bind_instance))
            def invoke(instance: Any, value: Any, _raw=method.raw, _bind=method.bind_instance, _phase=phase) -> Any:
                with component_execution(instance):
                    result = _raw(instance, value) if _bind else _raw(value)
                if instance.__dict__.get("_failed_lifecycle_callbacks"):
                    instance._resolve_lifecycle_exception(_phase)
                return result

            def fast_invoke(instance: Any, value: Any, _raw=method.raw, _bind=method.bind_instance, _phase=phase) -> Any:
                result = _raw(instance, value) if _bind else _raw(value)
                if instance.__dict__.get("_failed_lifecycle_callbacks"):
                    instance._resolve_lifecycle_exception(_phase)
                return result

            invokers.append(invoke)
            fast_invokers.append(fast_invoke)
        object.__setattr__(self, "_phase_dispatch", tuple(dispatch))
        object.__setattr__(self, "_phase_invokers", tuple(invokers))
        object.__setattr__(self, "_phase_fast_invokers", tuple(fast_invokers))

    @property
    def phase_fast_invokers(self) -> tuple[Any, ...]:
        return self._phase_fast_invokers

    @property
    def phase_dispatch(self) -> tuple[tuple[Any, bool], ...]:
        return self._phase_dispatch

    @property
    def phase_presence(self) -> tuple[bool, ...]:
        """Whether each authoritative runtime phase exists in this descriptor."""
        return self._phase_presence

    @property
    def phase_invokers(self) -> tuple[Any, ...]:
        return self._phase_invokers

    def has_phase(self, phase: str) -> bool:
        index = _PHASE_INDEX.get(phase)
        if index is None:
            raise ValueError(f"unknown runtime phase: {phase}")
        return self.phase_methods[index] is not None

    def resolve_method(self, instance: Any, name: str) -> Any:
        descriptor = self.methods.get(str(name))
        return None if descriptor is None else descriptor.bind(instance)


@dataclass(frozen=True)
class RuntimeRevisionEpoch:
    """An immutable publication of all runtime dispatch descriptors."""

    epoch_id: int
    descriptors: Mapping[type, RuntimeTypeDispatchDescriptor]
    retired_types: frozenset[type] = frozenset()
    has_mouse_receivers: bool = field(init=False, repr=False, compare=False)
    has_mouse_hover_receivers: bool = field(init=False, repr=False, compare=False)
    has_mouse_click_receivers: bool = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "epoch_id", int(self.epoch_id))
        object.__setattr__(self, "descriptors", MappingProxyType(dict(self.descriptors)))
        object.__setattr__(self, "retired_types", frozenset(self.retired_types))
        callbacks = frozenset(
            name for descriptor in self.descriptors.values()
            for name in _MOUSE_CALLBACKS
            if (method := descriptor.methods.get(name)) is not None
            and not getattr(method.raw, "__infernux_default_lifecycle__", False)
        )
        object.__setattr__(self, "has_mouse_receivers", bool(callbacks))
        object.__setattr__(self, "has_mouse_hover_receivers", not callbacks.isdisjoint(_MOUSE_HOVER_CALLBACKS))
        object.__setattr__(self, "has_mouse_click_receivers", "on_mouse_up_as_button" in callbacks)

    def descriptor_for(self, component_type: type) -> Optional[RuntimeTypeDispatchDescriptor]:
        return self.descriptors.get(component_type)

    def require_descriptor(self, component_type: type) -> RuntimeTypeDispatchDescriptor:
        descriptor = self.descriptor_for(component_type)
        if descriptor is not None:
            return descriptor
        status = "retired" if component_type in self.retired_types else "unpublished"
        raise RuntimeError(
            f"runtime component type is {status}: "
            f"{getattr(component_type, '__qualname__', component_type)}"
        )

    def has_phase(self, component_type: type, phase: str) -> bool:
        descriptor = self.descriptor_for(component_type)
        return bool(descriptor and descriptor.has_phase(phase))

    def resolve_method(self, instance: Any, name: str) -> Any:
        descriptor = self.descriptor_for(type(instance))
        return None if descriptor is None else descriptor.resolve_method(instance, name)


@dataclass(frozen=True)
class RuntimeOwnerIdentity:
    """Stable identity used by a reloadable bound callback."""

    component_id: int
    native_generation: int


@dataclass(frozen=True)
class CallbackResolution:
    """Explicit result of resolving a callback reference."""

    status: str
    callback: Optional[Callable[..., Any]] = None
    message: str = ""

    @property
    def resolved(self) -> bool:
        return self.status in {"resolved", "direct"}


@dataclass(frozen=True)
class CallbackInvocation:
    """Result returned by a registry dispatch attempt."""

    reference: "ReloadableCallbackRef"
    status: str
    message: str = ""


_registration = threading.local()


@contextmanager
def _callback_source_batch():
    """Resolve script origins once for registrations in one synchronous dispatch.

    Bound methods still validate their owner and declaration individually. Drop
    the filesystem snapshot before yielding to the next phase or editor reload.
    """
    previous = getattr(_registration, "sources", None)
    _registration.sources = {}
    try:
        yield
    finally:
        _registration.sources = previous


def _is_callback_script(path):
    from infernux.engine.project_context import get_project_root, get_project_script_roots, is_project_component_script

    sources = getattr(_registration, "sources", None)
    if sources is None:
        return is_project_component_script(path)
    root = get_project_root()
    if root not in sources:
        sources[root] = get_project_script_roots(), {}
    roots, paths = sources[root]
    if path not in paths:
        paths[path] = is_project_component_script(path, _source_roots=roots)
    return paths[path]


@dataclass(frozen=True, eq=False)
class _PublishedPythonCallback:
    """Look up a named project callback from its owner or published module."""

    module_name: str
    name: str
    owner: object = None

    @classmethod
    def bind(cls, callback):
        owner = getattr(callback, "__self__", None)
        if owner is None:
            if type(callback) is not FunctionType or callback.__qualname__ != callback.__name__:
                return None
            declaration = callback
            name = callback.__name__
        else:
            function = getattr(callback, "__func__", None)
            if type(function) is not FunctionType:
                return None
            declaration = owner if isinstance(owner, type) else type(owner)
            if declaration.__qualname__ != declaration.__name__:
                return None
            name = function.__name__
            attribute = inspect.getattr_static(owner, name, None)
            if isinstance(attribute, classmethod):
                attribute = attribute.__func__
            if attribute is not function:
                return None

        module = sys.modules.get(declaration.__module__)
        if module is None or vars(module).get(declaration.__name__) is not declaration:
            return None
        path = getattr(module, "__file__", None)
        if path and _is_callback_script(path):
            return cls(module.__name__, name, owner)
        return None

    def resolve(self):
        module = sys.modules.get(self.module_name)
        if self.owner is None:
            return getattr(module, self.name, None)
        declaration = self.owner if isinstance(self.owner, type) else type(self.owner)
        if module is None or vars(module).get(declaration.__name__) is not declaration:
            return None
        return getattr(self.owner, self.name, None)

    def matches(self, callback) -> bool:
        if self.owner is None:
            return (
                type(callback) is FunctionType
                and callback.__module__ == self.module_name
                and callback.__qualname__ == self.name
            )
        return (
            getattr(callback, "__self__", None) is self.owner
            and getattr(getattr(callback, "__func__", None), "__name__", None) == self.name
        )

    def invoke_if_available(self, *args, **kwargs):
        callback = self.resolve()
        if callable(callback):
            return callback(*args, **kwargs)
        return None

    def __call__(self, *args, **kwargs):
        callback = self.resolve()
        if not callable(callback):
            raise RuntimeError(f"Registered script callback '{self.module_name}.{self.name}' is unavailable")
        return callback(*args, **kwargs)


_PartialArguments = tuple[tuple[tuple, dict], ...]


def _partial_callback_target(callback):
    if type(callback) is not partial:
        return callback, ()
    arguments = []
    while type(callback) is partial:
        arguments.append((callback.args, callback.keywords))
        callback = callback.func
    return callback, tuple(reversed(arguments))


def _apply_partial_arguments(callback, arguments: _PartialArguments):
    for args, keywords in arguments:
        callback = partial(callback, *args, **keywords)
    return callback


@dataclass(frozen=True, eq=False)
class ReloadableCallbackRef:
    """A persistent reference to a registered callback.

    Component methods resolve through the current epoch. Named project functions
    and project helper methods follow their published definitions, including
    calls with arguments bound by functools.partial. Closures,
    lambdas and external callables keep their original identity.
    """

    owner_ref: Optional[weakref.ReferenceType[Any]]
    owner_identity: Optional[RuntimeOwnerIdentity]
    owner_type: Optional[type]
    method_name: str
    expected_signature: str
    registration_epoch: int
    direct_callable: Optional[Callable[..., Any]] = None
    execution_scope: Any = None
    python_binding: _PublishedPythonCallback | None = None
    partial_source: weakref.ReferenceType | None = None
    partial_arguments: _PartialArguments = ()
    reload_owner: Any = None

    @property
    def is_direct(self) -> bool:
        return self.direct_callable is not None

    @classmethod
    def normalize(
        cls,
        callback: Callable[..., Any],
        *,
        expected_signature: Optional[str] = None,
        epoch: Optional[RuntimeRevisionEpoch] = None,
    ) -> "ReloadableCallbackRef":
        if not callable(callback):
            raise TypeError("callback must be callable")
        original = callback
        from infernux.engine.reload.owners import owner_for

        reload_owner = owner_for(callback)
        callback, partial_arguments = _partial_callback_target(callback)
        partial_source = weakref.ref(original) if partial_arguments else None
        selected_epoch = current_runtime_epoch() if epoch is None else epoch
        registration_epoch = selected_epoch.epoch_id
        owner = getattr(callback, "__self__", None)
        function = getattr(callback, "__func__", None)
        try:
            from infernux.components.component import InxComponent

            reloadable_owner = function is not None and isinstance(owner, InxComponent)
        except (ImportError, TypeError):
            reloadable_owner = False
        if not reloadable_owner:
            binding = _PublishedPythonCallback.bind(callback)
            return cls(
                owner_ref=None,
                owner_identity=None,
                owner_type=None,
                method_name=str(getattr(function, "__name__", "") or ""),
                expected_signature=str(expected_signature or _safe_signature(original)),
                registration_epoch=registration_epoch,
                direct_callable=original if binding is None else None,
                python_binding=binding,
                execution_scope=capture_execution_scope(),
                reload_owner=reload_owner,
                partial_source=partial_source if binding is not None else None,
                partial_arguments=partial_arguments if binding is not None else (),
            )

        try:
            owner_ref = weakref.ref(owner)
        except TypeError as exc:
            raise TypeError(
                "reloadable bound callbacks require a weak-referenceable owner"
            ) from exc
        method_name = str(getattr(function, "__name__", "") or "")
        if not method_name:
            raise TypeError("bound callback has no stable method name")
        descriptor = selected_epoch.require_descriptor(type(owner))
        method = descriptor.methods.get(method_name)
        if method is None:
            raise ValueError(
                f"callback method '{method_name}' is not a reloadable method"
            )
        expected = str(method.signature if partial_arguments else expected_signature or method.signature)
        if method.signature != expected:
            raise ValueError(
                f"callback signature mismatch for '{method_name}': "
                f"expected {expected}, got {method.signature}"
            )
        return cls(
            owner_ref=owner_ref,
            owner_identity=_owner_identity(owner),
            owner_type=type(owner),
            method_name=method_name,
            expected_signature=expected,
            registration_epoch=registration_epoch,
            execution_scope=capture_execution_scope(owner),
            partial_source=partial_source,
            partial_arguments=partial_arguments,
            reload_owner=reload_owner,
        )

    def resolve(self, epoch: Optional[RuntimeRevisionEpoch] = None) -> CallbackResolution:
        if self.reload_owner is not None and not self.reload_owner.active:
            return CallbackResolution("owner_invalid" if self.reload_owner.closed else "owner_pending")
        if self.is_direct:
            return CallbackResolution("direct", self.direct_callable)
        if self.python_binding is not None:
            callback = self.python_binding.resolve()
            if callable(callback):
                if self.partial_arguments:
                    callback = _apply_partial_arguments(callback, self.partial_arguments)
                return CallbackResolution("resolved", callback)
            return CallbackResolution("method_missing", message=f"callback '{self.python_binding.name}' is unavailable")
        owner = self.owner_ref() if self.owner_ref is not None else None
        if owner is None:
            return CallbackResolution("owner_unavailable", message="callback owner was collected")
        if bool(getattr(owner, "_is_destroyed", False)):
            return CallbackResolution("owner_invalid", message="callback owner was destroyed")
        if _owner_identity(owner) != self.owner_identity:
            return CallbackResolution("owner_invalid", message="callback owner identity changed")
        selected_epoch = current_runtime_epoch() if epoch is None else epoch
        descriptor = selected_epoch.descriptor_for(type(owner))
        if descriptor is None or descriptor.component_type is not type(owner):
            return CallbackResolution(
                "method_missing",
                message=f"callback type '{type(owner).__name__}' has no runtime descriptor",
            )
        method = descriptor.methods.get(self.method_name)
        if method is None:
            return CallbackResolution(
                "method_missing",
                message=f"callback method '{self.method_name}' is unavailable",
            )
        callback = descriptor.resolve_method(owner, self.method_name)
        if method.signature != self.expected_signature:
            return CallbackResolution(
                "signature_mismatch",
                message=(
                    f"callback signature changed for '{self.method_name}': "
                    f"expected {self.expected_signature}, got {method.signature}"
                ),
            )
        if self.partial_arguments:
            callback = _apply_partial_arguments(callback, self.partial_arguments)
        return CallbackResolution("resolved", callback)

    def invoke(
        self,
        *args: Any,
        epoch: Optional[RuntimeRevisionEpoch] = None,
        propagate_exceptions: bool = False,
    ) -> CallbackInvocation:
        resolution = self.resolve(epoch)
        if not resolution.resolved:
            return CallbackInvocation(self, resolution.status, resolution.message)
        if self.execution_scope is not None:
            state = self.execution_scope.state
            if state == 'closed':
                return CallbackInvocation(self, 'owner_unavailable', 'callback execution scope has closed')
            if state == 'paused':
                return CallbackInvocation(self, 'owner_paused', 'callback execution scope is paused')
        try:
            owner = self.reload_owner
            with (owner.enter() if owner is not None else nullcontext()), component_execution(self.execution_scope):
                resolution.callback(*args)
        except Exception as exc:
            if propagate_exceptions:
                raise
            return CallbackInvocation(self, "exception", f"{type(exc).__name__}: {exc}")
        return CallbackInvocation(self, resolution.status, resolution.message)

    def matches(self, callback: Callable[..., Any]) -> bool:
        if self.is_direct:
            return self.direct_callable is callback or self.direct_callable == callback
        if self.partial_source is not None:
            return self.partial_source() is callback
        if self.python_binding is not None:
            return self.python_binding.matches(callback)
        owner = getattr(callback, "__self__", None)
        function = getattr(callback, "__func__", None)
        return (
            owner is not None
            and function is not None
            and _owner_identity(owner) == self.owner_identity
            and str(getattr(function, "__name__", "") or "") == self.method_name
        )

    def matches_owner_method(self, owner: Any, method_name: str) -> bool:
        """Match a persistent owner/path without inspecting the current body."""
        method_name = str(method_name or "")
        if self.python_binding is not None:
            return self.python_binding.owner is owner and self.python_binding.name == method_name
        if self.is_direct:
            callback = getattr(owner, method_name, None)
            return callable(callback) and (
                self.direct_callable is callback or self.direct_callable == callback
            )
        return (
            owner is not None
            and self.owner_identity == _owner_identity(owner)
            and self.owner_type is type(owner)
            and self.method_name == method_name
        )


class ReloadableCallbackRegistry:
    """Central adapter for runtime listener lists without strong owners."""

    _live_registries: "weakref.WeakSet[ReloadableCallbackRegistry]" = weakref.WeakSet()

    def __init__(self) -> None:
        self._callbacks: list[ReloadableCallbackRef] = []
        self._live_registries.add(self)

    def add_listener(
        self,
        callback: Callable[..., Any],
        *,
        expected_signature: Optional[str] = None,
    ) -> ReloadableCallbackRef:
        reference = ReloadableCallbackRef.normalize(
            callback,
            expected_signature=expected_signature,
        )
        for existing in self._callbacks:
            if existing.matches(callback):
                return existing
        self._callbacks.append(reference)
        owner = reference.reload_owner
        if owner is not None:
            registry = weakref.ref(self)

            def unregister():
                current = registry()
                if current is not None:
                    current.remove_listener(reference)

            owner.add_cleanup(unregister)
        return reference

    def remove_listener(self, callback: Callable[..., Any] | ReloadableCallbackRef) -> None:
        if isinstance(callback, ReloadableCallbackRef):
            self._callbacks = [item for item in self._callbacks if item != callback]
            return
        self._callbacks = [item for item in self._callbacks if not item.matches(callback)]

    def remove_all_listeners(self) -> None:
        self._callbacks.clear()

    def invoke(
        self,
        *args: Any,
        epoch: Optional[RuntimeRevisionEpoch] = None,
        propagate_exceptions: bool = False,
    ) -> tuple[CallbackInvocation, ...]:
        # Resolve the epoch once per batch.  Callers that already captured an
        # owner-safe-point epoch can pass it explicitly.
        selected_epoch = current_runtime_epoch() if epoch is None else epoch
        results = []
        for reference in tuple(self._callbacks):
            result = reference.invoke(
                *args,
                epoch=selected_epoch,
                propagate_exceptions=propagate_exceptions,
            )
            results.append(result)
            if result.status in {"owner_unavailable", "owner_invalid"}:
                self.remove_listener(reference)
        return tuple(results)

    @property
    def listener_count(self) -> int:
        return len(self._callbacks)

    def validate_epoch(
        self,
        epoch: RuntimeRevisionEpoch,
        component_types: Iterable[type],
    ) -> None:
        touched = set(component_types)
        for reference in tuple(self._callbacks):
            if reference.is_direct or reference.owner_type not in touched:
                continue
            owner = reference.owner_ref() if reference.owner_ref is not None else None
            if owner is None or bool(getattr(owner, "_is_destroyed", False)):
                continue
            resolution = reference.resolve(epoch)
            if resolution.status in {"method_missing", "signature_mismatch"}:
                raise RuntimeError(resolution.message)


def _safe_signature(callback: Callable[..., Any]) -> str:
    try:
        return str(inspect.signature(callback))
    except (TypeError, ValueError):
        return "<unknown>"


def _owner_identity(owner: Any) -> RuntimeOwnerIdentity:
    return RuntimeOwnerIdentity(
        int(getattr(owner, "component_id", 0) or id(owner)),
        int(getattr(owner, "_native_generation", 0) or 0),
    )


def validate_runtime_callback_bindings(
    epoch: RuntimeRevisionEpoch,
    component_types: Iterable[type],
) -> None:
    """Reject a publication that would orphan an active bound callback."""
    for registry in tuple(ReloadableCallbackRegistry._live_registries):
        registry.validate_epoch(epoch, component_types)


class RuntimeDispatchPublication:
    """Owner-side publication token that can restore the previous epoch."""

    __slots__ = (
        "before",
        "_world_domain",
        "after",
        "_defer_commit",
        "_published",
        "_scheduler_changes",
        "_scheduler_notified",
        "_rolled_back",
        "_committed",
    )

    def __init__(
        self,
        before: RuntimeRevisionEpoch,
        after: RuntimeRevisionEpoch,
        *,
        defer_commit: bool = False,
        published: bool = True,
        scheduler_changes: tuple[object, ...] = (),
    ) -> None:
        from .runtime_worlds import current_world_runtime
        self._world_domain = current_world_runtime()
        self.before = before
        self.after = after
        self._defer_commit = bool(defer_commit)
        self._published = bool(published)
        self._scheduler_changes = scheduler_changes
        self._scheduler_notified = False
        self._rolled_back = False
        self._committed = False

    def _owner_epoch(self):
        return self._world_domain.epoch if self._world_domain is not None else _current_epoch

    def _publish_owner_epoch(self, epoch):
        if self._world_domain is not None:
            self._world_domain.epoch = epoch
        else:
            global _current_epoch
            _current_epoch = epoch

    @property
    def committed(self) -> bool:
        return self._committed and not self._rolled_back

    @property
    def rolled_back(self) -> bool:
        return self._rolled_back

    def commit(self) -> None:
        if self._rolled_back:
            raise RuntimeError("runtime dispatch publication has been rolled back")
        if self._committed:
            return
        if self._defer_commit:
            with _EPOCH_LOCK:
                if self._owner_epoch() is not self.before:
                    raise RuntimeError(
                        "runtime dispatch publication lost its owner transaction ordering"
                    )
                self._publish_owner_epoch(self.after)
                self._published = True
        self._committed = True
        self._notify_scheduler_changes()
        _notify_coroutine_epoch(self.after, self._world_domain)

    def _notify_scheduler_changes(self) -> None:
        if self._scheduler_notified:
            return
        for scheduler, component_type, phase_presence_changed in self._scheduler_changes:
            scheduler.mark_type_body_reload(
                component_type,
                phase_presence_changed=phase_presence_changed,
            )
        self._scheduler_notified = True

    def rollback(self) -> None:
        if self._rolled_back:
            return
        with _EPOCH_LOCK:
            # Publications are owner-serialized.  Do not overwrite a later
            # publication if a caller violates that contract.
            if self._published and self._owner_epoch() is self.after:
                self._publish_owner_epoch(self.before)
        if self._scheduler_notified:
            # The scheduler invalidation is deliberately symmetric: a
            # committed rollback is another topology/body publication from
            # the scheduler's perspective, including retired types.
            for scheduler, component_type, phase_presence_changed in self._scheduler_changes:
                try:
                    scheduler.mark_type_body_reload(
                        component_type,
                        phase_presence_changed=phase_presence_changed,
                    )
                except Exception as exc:
                    # Epoch publication is already restored. Scheduler
                    # invalidation is an observer and cannot own rollback.
                    from infernux.debug import Debug
                    Debug.log_suppressed("RuntimeDispatch.scheduler_rollback", exc)
            self._scheduler_notified = False
        self._committed = False
        self._rolled_back = True
        _notify_coroutine_epoch(self.before, self._world_domain)


_EPOCH_LOCK = threading.RLock()
_current_epoch = RuntimeRevisionEpoch(0, {})
_owner_thread_id: Optional[int] = None


def current_runtime_epoch() -> RuntimeRevisionEpoch:
    """Return the current immutable epoch reference."""
    with _EPOCH_LOCK:
        domain = current_world_runtime()
        return domain.epoch if domain is not None else _current_epoch


def bind_runtime_dispatch_owner() -> None:
    """Bind publication explicitly when the Engine/Player owner starts."""
    global _owner_thread_id
    current = threading.get_ident()
    with _EPOCH_LOCK:
        if _owner_thread_id is not None and _owner_thread_id != current:
            raise RuntimeError("runtime dispatch already belongs to another owner thread")
        _owner_thread_id = current


def assert_runtime_owner_thread() -> None:
    """Require the Engine/Player owner without restricting active frame work."""
    current_thread_id = threading.get_ident()
    with _EPOCH_LOCK:
        owner = _owner_thread_id if _owner_thread_id is not None else threading.main_thread().ident
        if owner != current_thread_id:
            raise RuntimeError(
                "runtime operations require the owner thread; "
                f"owner={owner}, current={current_thread_id}"
            )


def assert_runtime_dispatch_safe_point() -> None:
    """Reject publication while any scheduler still owns an execution frame."""
    assert_runtime_owner_thread()
    try:
        from infernux.components._component_lifecycle import RuntimeExecutionScheduler
    except ImportError:
        return
    _assert_dispatch_schedulers_idle(tuple(RuntimeExecutionScheduler._live_schedulers))


def _assert_dispatch_schedulers_idle(schedulers) -> None:
    for scheduler in schedulers:
        if getattr(scheduler, "_native_frame", None) is not None:
            raise RuntimeError(
                "runtime dispatch publication requires an owner safe point; "
                "a native frame is still active"
            )
        active_frames = getattr(scheduler, "_active_frames", ())
        if tuple(active_frames):
            raise RuntimeError(
                "runtime dispatch publication requires an owner safe point; "
                "an execution frame is still active"
            )


def _assert_world_dispatch_safe_point(domain) -> None:
    """Private realm creation may coexist with unrelated worlds' pinned frames."""
    assert_runtime_owner_thread()
    from infernux.components._component_lifecycle import RuntimeExecutionScheduler
    _assert_dispatch_schedulers_idle(scheduler for scheduler in tuple(RuntimeExecutionScheduler._live_schedulers)
                                    if scheduler.world_id == domain.identity)


def initial_runtime_world_epoch(shared_types) -> RuntimeRevisionEpoch:
    """Copy accepted engine descriptors into a fresh, world-owned epoch zero."""
    with _EPOCH_LOCK:
        return RuntimeRevisionEpoch(0, {component_type: descriptor
            for component_type in shared_types
            if (descriptor := _current_epoch.descriptor_for(component_type)) is not None})


def _private_initial_publication_domain(types, retired, before):
    """Recognize add-only private declarations, never a published class body edit."""
    domain = current_world_runtime()
    if domain is None or not domain.initializing or not types or retired:
        return None
    from infernux.lib import SceneManager
    handle = SceneManager.instance()._get_runtime_world_handle(domain.identity)
    if handle.state not in {'preparing', 'ready'} or handle.destroy_requested:
        return None
    prefix = domain.modules.prefix + '.'
    existing_identities = {component_type._get_type_guid() for component_type in before.descriptors}
    existing_identities.update(component_type._get_type_guid() for component_type in before.retired_types)
    if any(not component_type.__module__.startswith(prefix)
           or component_type in before.descriptors or component_type in before.retired_types
           or component_type._get_type_guid() in existing_identities for component_type in types):
        return None
    return domain


def build_type_dispatch_descriptor(
    component_type: type,
    *,
    epoch_id: int = 0,
) -> RuntimeTypeDispatchDescriptor:
    """Build a descriptor from the current stable class body, without publish."""
    from infernux.engine.project_context import get_project_script_roots, is_project_component_script

    script_sources = {}
    # Multiple inherited method sources share a canonical root snapshot.
    classify_source = partial(is_project_component_script, _source_roots=get_project_script_roots())
    pin = partial(_pin_script_method, script_sources=script_sources, classify_source=classify_source)
    phase_methods: list[Optional[RuntimeMethodDescriptor]] = []
    for phase in RUNTIME_PHASE_NAMES:
        raw = _find_raw_method(component_type, phase)
        phase_methods.append(
            None if raw is _MISSING else _make_method_descriptor(component_type, phase, raw, pin)
        )

    methods: dict[str, RuntimeMethodDescriptor] = {}
    # First MRO hit matches normal Python attribute resolution.  Persistent
    # component callbacks may intentionally use a single leading underscore
    # (for example an asset invalidation hook), so only dunder implementation
    # names are excluded here.  This table is built at publication time; it
    # does not add reflection to the frame hot path.
    for base in component_type.__mro__:
        for name, raw in base.__dict__.items():
            if name in methods or name in RUNTIME_PHASE_NAMES:
                continue
            if name.startswith("__"):
                continue
            if isinstance(raw, property) or not isinstance(
                raw, (staticmethod, classmethod)
            ) and not callable(raw):
                continue
            methods[name] = _make_method_descriptor(component_type, name, raw, pin)

    return RuntimeTypeDispatchDescriptor(
        component_type=component_type,
        epoch_id=int(epoch_id),
        phase_methods=tuple(phase_methods),
        methods=methods,
    )


def _find_raw_method(component_type: type, name: str) -> Any:
    for base in component_type.__mro__:
        candidate = base.__dict__.get(name, _MISSING)
        if candidate is not _MISSING:
            if bool(getattr(candidate, "__infernux_default_lifecycle__", False)):
                return _MISSING
            return candidate
    return _MISSING


def _copy_function_body(function: FunctionType, code=None, namespace=None) -> FunctionType:
    code = function.__code__ if code is None else code
    namespace = function.__globals__ if namespace is None else namespace
    body = FunctionType(code, namespace, function.__name__,
                        function.__defaults__, function.__closure__)
    body.__kwdefaults__ = function.__kwdefaults__
    body.__qualname__ = function.__qualname__
    body.__annotations__ = function.__annotations__
    body.__type_params__ = function.__type_params__
    body.__doc__ = function.__doc__
    body.__module__ = function.__module__
    body.__dict__.update(function.__dict__)
    return body


def _pin_script_method(function, *, script_sources, classify_source):
    if type(function) is not FunctionType:
        return function
    path = function.__globals__.get("__file__")
    if not path:
        return function
    if path not in script_sources:
        script_sources[path] = classify_source(path)
    # A raw method retained by user code may be forwarded on reload. The frame
    # dispatch table keeps the body selected when this epoch was published.
    return _copy_function_body(function) if script_sources[path] else function


def _make_method_descriptor(component_type: type, name: str, raw: Any, pin) -> RuntimeMethodDescriptor:
    if isinstance(raw, staticmethod):
        return RuntimeMethodDescriptor(name, pin(raw.__func__), "static")
    if isinstance(raw, classmethod):
        body = pin(raw.__func__)
        bound = getattr(component_type, name) if body is raw.__func__ else MethodType(body, component_type)
        return RuntimeMethodDescriptor(name, bound, "class")
    return RuntimeMethodDescriptor(name, pin(raw), "instance")


def _set_current_epoch(epoch: RuntimeRevisionEpoch) -> None:
    domain = current_world_runtime()
    if domain is not None:
        domain.epoch = epoch
    else:
        global _current_epoch
        _current_epoch = epoch


def _notify_coroutine_epoch(epoch: RuntimeRevisionEpoch, world_domain) -> None:
    """Publish committed epoch state to coroutine diagnostics."""
    try:
        from infernux.coroutine import notify_runtime_epoch_published

        notify_runtime_epoch_published(epoch, world_domain=world_domain)
    except Exception as exc:
        # Coroutine epoch observation is diagnostic/cache state, not the
        # publication authority.  It must never make commit/rollback partial.
        from infernux.debug import Debug
        Debug.log_suppressed("RuntimeDispatch.coroutine_epoch", exc)


def ensure_runtime_dispatch_types(component_types: Iterable[type]) -> RuntimeRevisionEpoch:
    """Publish descriptors for types not yet present in the current epoch."""
    types = tuple(dict.fromkeys(component_types))
    current = current_runtime_epoch()
    missing = tuple(
        component_type
        for component_type in types
        if component_type not in current.descriptors
        and component_type not in current.retired_types
    )
    if not missing:
        return current
    publication = publish_runtime_dispatch_epoch(missing)
    publication.commit()
    return publication.after


def publish_runtime_dispatch_epoch(
    component_types: Iterable[type],
    *,
    retired_types: Iterable[type] = (),
    defer_commit: bool = False,
) -> RuntimeDispatchPublication:
    """Atomically stage one owner-side epoch publication.

    ``retired_types`` removes types from the new epoch.  With
    ``defer_commit=True`` the new immutable epoch is staged and becomes
    current only at ``publication.commit()``. Script move/delete transactions
    use this so a failed transaction cannot retire a type early.
    """
    types = tuple(dict.fromkeys(component_types))
    requested_retirements = tuple(retired_types)
    retired = tuple(
        component_type
        for component_type in dict.fromkeys(requested_retirements)
        if component_type not in types
    )
    changed_types = tuple(dict.fromkeys((*types, *retired)))
    assert_runtime_owner_thread()
    with _EPOCH_LOCK:
        before = current_runtime_epoch()
        private_domain = _private_initial_publication_domain(types, requested_retirements, before)
        if changed_types:
            if private_domain is not None:
                _assert_world_dispatch_safe_point(private_domain)
            else:
                assert_runtime_dispatch_safe_point()
        if not changed_types:
            return RuntimeDispatchPublication(before, before, published=True)
        next_id = before.epoch_id + 1
        descriptors = dict(before.descriptors)
        for component_type in types:
            descriptor = build_type_dispatch_descriptor(component_type, epoch_id=next_id)
            descriptors[component_type] = descriptor
        for component_type in retired:
            descriptors.pop(component_type, None)
        retired_state = set(before.retired_types)
        retired_state.update(retired)
        retired_state.difference_update(types)
        after = RuntimeRevisionEpoch(next_id, descriptors, frozenset(retired_state))
        validate_runtime_callback_bindings(after, types)
        if not defer_commit:
            _set_current_epoch(after)

    # Body reload changes dispatch, not topology.  Scheduler invalidation is
    # stored in the publication and runs only after commit.
    scheduler_changes = []
    try:
        from infernux.components._component_lifecycle import RuntimeExecutionScheduler
        from infernux.lib import SceneManager
        domain = current_world_runtime()
        owner_world_ids = ((domain.identity,) if domain is not None
                           else (int(SceneManager.instance()._authoring_runtime_world_id), 0))
        schedulers = tuple(scheduler for identity in owner_world_ids
                           for scheduler in RuntimeExecutionScheduler._schedulers_by_world.get(identity, ()))
        for scheduler in schedulers:
            for component_type in changed_types:
                before_descriptor = before.descriptor_for(component_type)
                after_descriptor = after.descriptor_for(component_type)
                phase_changed = (
                    before_descriptor is None
                    or after_descriptor is None
                    or before_descriptor.phase_presence != after_descriptor.phase_presence
                )
                scheduler_changes.append(
                    (scheduler, component_type, phase_changed)
                )
    except ImportError:
        pass
    return RuntimeDispatchPublication(
        before,
        after,
        defer_commit=defer_commit,
        published=not defer_commit,
        scheduler_changes=tuple(scheduler_changes),
    )


def resolve_runtime_method(
    instance: Any,
    name: str,
    *,
    epoch: Optional[RuntimeRevisionEpoch] = None,
) -> Any:
    """Resolve a public helper against a chosen epoch.

    Passing a frame's epoch makes helper lookup observe the same revision as
    its phase callbacks.  ``None`` uses the current owner-published epoch.
    """
    selected = current_runtime_epoch() if epoch is None else epoch
    return selected.resolve_method(instance, name)


def has_runtime_phase(component_type: type, phase: str) -> bool:
    """Return whether *component_type* overrides one runtime phase."""
    index = _PHASE_INDEX.get(phase)
    if index is None:
        raise ValueError(f"unknown runtime phase: {phase}")
    return runtime_phase_presence(component_type)[index]


_NO_PHASES = (False,) * len(RUNTIME_PHASE_NAMES)


def _declared_phase_presence(component_type: type) -> tuple[bool, ...]:
    presence = []
    for phase in RUNTIME_PHASE_NAMES:
        raw = _find_raw_method(component_type, phase)
        if raw is _MISSING:
            presence.append(False)
        elif isinstance(raw, (staticmethod, classmethod)):
            presence.append(True)
        else:
            presence.append(callable(raw))
    return tuple(presence)


def runtime_phase_presence(component_type: type) -> tuple[bool, ...]:
    """Return the immutable phase-presence tuple for this type and epoch.

    The descriptor already holds the complete tuple. Numeric epoch IDs can
    repeat between worlds and after a publication is rolled back.
    """
    epoch = current_runtime_epoch()
    descriptor = epoch.descriptor_for(component_type)
    if descriptor is not None:
        return descriptor.phase_presence
    if component_type in epoch.retired_types:
        return _NO_PHASES
    return _declared_phase_presence(component_type)


def runtime_descriptor_diagnostic(component_type: type) -> dict[str, Any]:
    """Return descriptor status for the current runtime epoch."""
    epoch = current_runtime_epoch()
    descriptor = epoch.descriptor_for(component_type)
    if descriptor is None:
        return {
            "epoch_id": epoch.epoch_id,
            "type_name": getattr(component_type, "__qualname__", str(component_type)),
            "status": (
                "retired"
                if component_type in epoch.retired_types
                else "absent"
            ),
            "phase_presence": (False, False, False),
            "method_count": 0,
        }
    return {
        "epoch_id": epoch.epoch_id,
        "type_name": getattr(component_type, "__qualname__", str(component_type)),
        "status": "live",
        "phase_presence": descriptor.phase_presence,
        "method_count": len(descriptor.methods),
    }
