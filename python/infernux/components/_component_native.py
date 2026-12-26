"""ComponentNativeMixin — extracted from InxComponent."""
from __future__ import annotations


from typing import Optional, Any, TYPE_CHECKING
import weakref

from infernux.execution import close_component_execution
from infernux.lib import GameObject
from infernux.physics.participant import _retire_component_physics
from ._component_lifecycle import notify_runtime_component_added, notify_runtime_component_removed
from . import fields as _fields

if TYPE_CHECKING:
    from infernux.lib import Transform


class ComponentNativeMixin:
    """ComponentNativeMixin method group for InxComponent."""

    def _invoke_native_cleanup(self, callback, native_component, game_object, being_destroyed):
        """Use the native caller's live graph for the duration of cleanup only.

        Retained-world publication has already replaced the scene's ID indexes.
        Resolving an old handle there would select the replacement or invalidate
        this instance. The native lifecycle caller owns these exact pointers
        until the callback returns; ordinary reference resolution is unchanged.
        """
        previous = self.__dict__.get("_native_cleanup_binding")
        self.__dict__["_native_cleanup_binding"] = (native_component, game_object, being_destroyed)
        try:
            return callback()
        finally:
            if previous is None:
                self.__dict__.pop("_native_cleanup_binding", None)
            else:
                self.__dict__["_native_cleanup_binding"] = previous

    @staticmethod
    def _is_native_game_object_alive(game_object: Optional['GameObject']) -> bool:
        """Return True when a native GameObject wrapper still points to live data."""
        if game_object is None:
            return False
        try:
            return isinstance(game_object, GameObject) and int(game_object.id) > 0
        except RuntimeError:
            return False

    @staticmethod
    def _is_native_component_alive(component: Any) -> bool:
        """Return True when a native Component wrapper still points to live data."""
        if component is None:
            return False
        try:
            return int(component.component_id) > 0
        except RuntimeError:
            return False

    def _try_get_game_object(self) -> Optional['GameObject']:
        """Return the owning GameObject, or None when the component is unbound."""
        cleanup_binding = self.__dict__.get("_native_cleanup_binding")
        if cleanup_binding is not None:
            return cleanup_binding[1]
        if self._is_destroyed:
            return None
        cached = self.__dict__.get("_game_object")
        if cached is not None:
            version = self.__dict__.get("_game_object_bound_version")
            scene = getattr(self, "_native_scene", None)
            if version is not None and scene is not None:
                try:
                    valid = bool(getattr(cached, "is_valid", True))
                    # Script lifecycles invalidate their owner binding directly.
                    if valid and not self._tracks_scene_structure_binding():
                        return cached
                    current = self._native_binding_scene_revision()
                except (RuntimeError, TypeError, ValueError):
                    current, valid = None, False
                if valid and current == version:
                    return cached
        cpp_component = self._get_bound_native_component()
        if cpp_component is not None:
            try:
                go = cpp_component.game_object
            except RuntimeError:
                self._invalidate_native_binding()
                return None
            if go is None:
                self._invalidate_native_binding()
                return None
            if self._game_object is not go:
                self._game_object = go
                self._game_object_ref = weakref.ref(go)
            self._game_object_bound_version = self._native_binding_scene_revision()
            return go
        # Use weak reference if available for safety
        if self._game_object_ref is not None:
            go = self._game_object_ref()
            if go is None:
                # GameObject was destroyed, mark component as invalid
                self._game_object = None
                return None
            if not self._is_native_game_object_alive(go):
                self._invalidate_native_binding()
                return None
            return go
        if self._game_object is not None and not self._is_native_game_object_alive(self._game_object):
            self._invalidate_native_binding()
            return None
        return self._game_object

    def _try_get_transform(self) -> Optional['Transform']:
        """Return the attached Transform, or None when the component is invalid.

        The native Transform identity is stable for as long as the component is
        bound to the same GameObject, so the wrapper is cached on the instance.
        Rebinding or invalidation drops the cache; a retired native wrapper is
        still protected by the global lifetime guard on first use.
        """
        cleanup_binding = self.__dict__.get("_native_cleanup_binding")
        if cleanup_binding is not None:
            return cleanup_binding[1].get_transform()
        if self._is_destroyed:
            return None
        cached = self.__dict__.get("_transform_cache")
        if cached is not None:
            return cached
        cpp_component = self._get_bound_native_component()
        if cpp_component is not None:
            try:
                transform = cpp_component.get_transform()
            except RuntimeError:
                self._invalidate_native_binding()
                return None
        else:
            go = self._try_get_game_object()
            if go is None:
                return None
            try:
                transform = go.get_transform()
            except RuntimeError:
                self._invalidate_native_binding()
                return None
        self.__dict__["_transform_cache"] = transform
        return transform

    def _set_game_object(self, game_object: Optional['GameObject']):
        """Internal: Set the owning GameObject. Called by the engine."""
        # A different owner means a different native Transform.
        self.__dict__.pop("_transform_cache", None)
        # ---- Update active-instances registry ----
        self._remove_from_active_registry()

        self._game_object = game_object
        if game_object is not None:
            # Formal attach boundary; only reference declarations are visited.
            # Numeric lists are never read/walked here or by field getters.
            if references := _fields._owner_fields(type(self)):
                from .value_ownership import object_owner, bind_scene_value
                identity = object_owner(game_object)
                for name, metadata in references:
                    raw = _fields.get_raw_field_value(self, name)
                    bound = bind_scene_value(raw, metadata, identity)
                    if bound is not raw:
                        setattr(self, name, bound)
        self.__dict__.pop("_game_object_bound_version", None)
        # Also store weak reference for safe access
        if game_object is not None:
            self._game_object_ref = weakref.ref(game_object)
            if self._registers_active_instance:
                go_id = game_object.id
                _registry = type(self)._active_instances
                lst = _registry.get(go_id)
                if lst is None:
                    _registry[go_id] = [self]
                elif all(item is not self for item in lst):
                    lst.append(self)
                self._registered_go_id = go_id
                notify_runtime_component_added(self)
        else:
            self._game_object_ref = None

    def _remove_from_active_registry(self):
        """Remove this component from the active-instance registry."""
        old_id = getattr(self, '_registered_go_id', None)
        if old_id is None:
            return

        _registry = type(self)._active_instances
        lst = _registry.get(old_id)
        if lst is not None:
            for index, item in enumerate(lst):
                if item is self:
                    del lst[index]
                    break
            if not lst:
                _registry.pop(old_id, None)
        self._registered_go_id = None
        notify_runtime_component_removed(self)

    def _bind_native_component(self, cpp_component, game_object=None):
        """Bind this Python instance to its native lifecycle authority."""
        if (
            self._is_builtin_component_wrapper
            and self._cpp_component is None
            and cpp_component is not None
            and isinstance(game_object, GameObject)
            and not self._registers_active_instance
            and not _fields._owner_fields(type(self))
        ):
            self._cpp_component = cpp_component
            self._native_handle = cpp_component.handle
            scene = game_object.scene
            self._native_scene = scene
            fget = ComponentNativeMixin._cached_scene_structure_fget
            if scene is not None and fget is not None and type(scene) is ComponentNativeMixin._cached_scene_cls:
                try:
                    rev = int(fget(scene))
                except (TypeError, ValueError, AttributeError, RuntimeError):
                    rev = None
            else:
                rev = self._native_binding_scene_revision()
            self._bound_structure_version = rev
            self._native_game_object_handle = game_object.handle
            self._native_generation = 1
            self._is_destroyed = False
            self._game_object = game_object
            self._game_object_ref = weakref.ref(game_object)
            self._game_object_bound_version = rev
            self._component_id = int(cpp_component.component_id)
            self._execution_order = int(cpp_component.execution_order)
            self._enabled = bool(cpp_component.enabled)
            self.__dict__['_physics_preparing'] = not cpp_component._preparation_ready
            return

        # DontDestroyOnLoad refreshes world-scoped handles by rebinding the
        # same proxy.  Registered callbacks still belong to this component.
        same_native_proxy = self._cpp_component is cpp_component and cpp_component is not None
        previous_physics = self.__dict__.get('_physics_build_plan')
        self._cpp_component = cpp_component
        self._native_handle = getattr(cpp_component, "handle", None) if cpp_component is not None else None
        self._native_scene = getattr(game_object, "scene", None) if game_object is not None else None
        self._capture_bound_structure_version()
        self._native_game_object_handle = getattr(game_object, "handle", None) if game_object is not None else None
        if not same_native_proxy:
            self._native_generation += 1
        if cpp_component is not None:
            self._is_destroyed = False
        if game_object is not None:
            self._set_game_object(game_object)

        if cpp_component is not None:
            self._component_id = int(cpp_component.component_id)
            self._execution_order = int(cpp_component.execution_order)
            self._enabled = bool(cpp_component.enabled)
            self._sync_coroutine_scheduler_state()
            self.__dict__['_physics_preparing'] = not cpp_component._preparation_ready
            if previous_physics is not None and '_play_domain_retirement_owner' not in self.__dict__:
                from infernux.engine.runtime_worlds import component_world_id
                world = previous_physics._world()
                if not same_native_proxy or world is None or world.identity != component_world_id(self):
                    from infernux.physics.participant import _queue_component_physics
                    _queue_component_physics(self, rebuild=True)

    def _sync_native_state(
        self,
        enabled: bool,
        awake_called: bool,
        has_started: bool,
        is_destroyed: bool,
        execution_order: int,
    ):
        """Mirror native lifecycle state into Python for diagnostics and tooling."""
        self._enabled = bool(enabled)
        self._awake_called = bool(awake_called)
        self._has_started = bool(has_started)
        self._is_destroyed = bool(is_destroyed)
        self._execution_order = int(execution_order)

    def _refresh_native_handle(self):
        """Refresh identity after an explicit native component-ID re-key."""
        cpp_component = getattr(self, '_cpp_component', None)
        if cpp_component is None:
            self._native_handle = None
            return
        self._native_handle = cpp_component.handle

    def _invalidate_native_binding(self, *, release_fields: bool = True):
        """Invalidate native references after scene rebuild/destruction."""
        state = self.__dict__
        state.pop("_transform_cache", None)
        if release_fields:
            # A destroy callback can acquire fresh work after the first close.
            owner = state.get("_reload_owner")
            if "_runtime_execution_scope" in state or (owner is not None and not owner.closed):
                close_component_execution(self)
            _retire_component_physics(self)
            self._release_component_data_slot()
        # Only private data owned by the native binding. Avoid running the
        # UI/serialized-field assignment machinery for every cleared handle.
        state.update(_cpp_component=None, _native_handle=None, _native_scene=None,
                     _bound_structure_version=None, _native_game_object_handle=None,
                     _enabled=False, _awake_called=False, _has_started=False, _is_destroyed=True)
        if state.get('_registered_go_id') is not None:
            self._remove_from_active_registry()
        state['_game_object'] = state['_game_object_ref'] = None
        state.pop("_game_object_bound_version", None)

    def _detach_native_binding_for_replacement(self):
        """Detach for script reload without invoking the user's on_destroy hook."""
        if "_play_domain_retirement_owner" in self.__dict__:
            # Play publication must retain old fields and coroutine handles
            # until it either commits cleanup or restores this exact instance.
            self._invalidate_native_binding(release_fields=False)
            return
        scheduler = getattr(self, '_coroutine_scheduler', None)
        if scheduler is not None:
            scheduler.stop_all()
            self._sync_coroutine_scheduler_state()
            self._coroutine_scheduler = None
        self._invalidate_native_binding()

    def _begin_play_domain_replacement(self, game_object) -> None:
        """Retain the transaction-owned native owner for committed cleanup."""
        if "_play_domain_retirement_owner" in self.__dict__:
            raise RuntimeError("Play domain replacement is already pending")
        self.__dict__["_play_domain_retirement_owner"] = game_object

    def _cancel_play_domain_replacement(self) -> None:
        """Release the cleanup owner after rollback has rebound this instance."""
        self.__dict__.pop("_play_domain_retirement_owner", None)
        if self.__dict__.get('_physics_build_plan') is not None:
            from infernux.physics.participant import _restore_component_physics_activation
            _restore_component_physics_activation(self)

    def _tracks_scene_structure_binding(self) -> bool:
        """Inspector builtin wrappers may need a Play-rebuild rebind.

        ``Scene.structure_version`` also advances for ordinary mutations
        (activate, instantiate, reparent).  That is an Inspector hint, not
        proof that a cached Rigidbody/Light wrapper is dead.
        """
        return bool(getattr(self, "_is_builtin_component_wrapper", False))

    _cached_scene_cls = None
    _cached_scene_structure_fget = None

    def _capture_bound_structure_version(self) -> None:
        if not self._tracks_scene_structure_binding():
            self._bound_structure_version = None
            return
        self._bound_structure_version = self._native_binding_scene_revision()

    def _native_binding_scene_revision(self):
        scene = self.__dict__.get("_native_scene")
        if scene is None:
            return None
        cls = type(scene)
        if cls is ComponentNativeMixin._cached_scene_cls:
            try:
                return int(ComponentNativeMixin._cached_scene_structure_fget(scene))
            except (TypeError, ValueError, AttributeError, RuntimeError):
                return None
        prop = getattr(cls, "_component_lifetime_version", None)
        if prop is None:
            prop = getattr(cls, "structure_version", None)
        fget = getattr(prop, "fget", None)
        if fget is not None:
            ComponentNativeMixin._cached_scene_cls = cls
            ComponentNativeMixin._cached_scene_structure_fget = fget
            try:
                return int(fget(scene))
            except (TypeError, ValueError, AttributeError, RuntimeError):
                return None
        try:
            rev = getattr(scene, "_component_lifetime_version", None)
            if rev is None:
                rev = getattr(scene, "structure_version")
            return int(rev)
        except (TypeError, ValueError, AttributeError, RuntimeError):
            return None

    def _is_native_binding_stale(self) -> bool:
        """Return True when this wrapper outlived a scene-graph replacement.

        Play Mode rebuilds preserve authored component IDs.  The wrapper cache
        therefore cannot use identity alone: a pointer that still looks live
        may belong to the destroyed pre-rebuild Light/Camera/….
        """
        if bool(getattr(self, "_is_destroyed", False)):
            return True
        if getattr(self, "_cpp_component", None) is None:
            return True
        if not self._tracks_scene_structure_binding():
            return False
        bound = getattr(self, "_bound_structure_version", None)
        if bound is None:
            return False
        current = self._native_binding_scene_revision()
        if current is None:
            return False
        return int(bound) != current

    def _get_bound_native_component(self):
        """Return the native component if still alive, otherwise invalidate it."""
        inst_dict = self.__dict__
        if "_native_cleanup_binding" in inst_dict and not self._is_destroyed:
            return inst_dict["_native_cleanup_binding"][0]
        cpp_component = self._cpp_component
        if cpp_component is None:
            return None
        if not self._is_builtin_component_wrapper:
            return cpp_component
        if self._is_destroyed:
            self._invalidate_native_binding()
            return None
        bound = self._bound_structure_version
        scene = inst_dict.get("_native_scene")
        current_rev = None
        if scene is not None:
            fget = ComponentNativeMixin._cached_scene_structure_fget
            if fget is not None and type(scene) is ComponentNativeMixin._cached_scene_cls:
                try:
                    current_rev = fget(scene)
                    if bound is not None and current_rev == bound:
                        return cpp_component
                except RuntimeError:
                    current_rev = None
            else:
                current_rev = self._native_binding_scene_revision()
                if bound is not None and current_rev == bound:
                    return cpp_component
        handle = self._native_handle
        if handle is not None and scene is not None:
            try:
                resolved = scene._resolve_native_component(handle, self)
            except RuntimeError:
                resolved = None
            if resolved is None:
                self._invalidate_native_binding()
                return None
            self._cpp_component = resolved
            self._bound_structure_version = (
                int(current_rev) if current_rev is not None else self._native_binding_scene_revision()
            )
            return resolved
        try:
            comp_id = int(cpp_component.component_id)
        except RuntimeError:
            self._invalidate_native_binding()
            return None
        if comp_id <= 0:
            self._invalidate_native_binding()
            return None
        return cpp_component

