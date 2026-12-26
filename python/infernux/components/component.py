"""
InxComponent - Base class for all Python-defined components.

Provides Unity-style lifecycle methods and property injection.
Users inherit from this class to create custom game logic.

Example:
    from infernux.components import InxComponent, serialized_field
    
    class PlayerController(InxComponent):
        speed: float = serialized_field(default=5.0)
        
        def start(self):
            print("Player started!")
        
        def update(self, delta_time: float):
            pos = self.transform.position
            self.transform.position = Vector3(pos.x + self.speed * delta_time, pos.y, pos.z)
"""

from typing import Optional, Dict, Any, TYPE_CHECKING, List
import threading
import weakref

# Loading the Engine package eagerly would import components during their
# own bootstrap. Resolve the module once, but look up ownership per instance.
_reload_owners = None


def _default_lifecycle_method(function):
    """Mark framework no-ops so runtime dispatch only schedules real overrides."""
    function.__infernux_default_lifecycle__ = True
    return function


class per_instance:
    """Class-level default for private mutable runtime state.

    ``_cache = per_instance(dict)`` gives every instance its own value on first
    read, so state written before ``awake()`` never leaks into the class (a bare
    ``= {}`` would be shared by every unawakened instance). Assignment stores on
    the instance as usual.
    """

    __slots__ = ("_factory", "_name")

    def __init__(self, factory):
        self._factory = factory
        self._name = ""

    def __set_name__(self, owner, name):
        self._name = name

    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        value = instance.__dict__[self._name] = self._factory()
        return value

from infernux.lib import GameObject

if TYPE_CHECKING:
    from infernux.lib import GameObject, Transform

from ._component_native import ComponentNativeMixin
from ._component_lifecycle import ComponentLifecycleMixin, _empty_lifecycle_hook
from ._component_physics import ComponentPhysicsMixin
from ._component_coroutine import ComponentCoroutineMixin
from ._component_serialization import ComponentSerializationMixin
from . import fields as _fields


class InxComponent(ComponentNativeMixin, ComponentLifecycleMixin, ComponentPhysicsMixin, ComponentCoroutineMixin, ComponentSerializationMixin):
    """
    Base class for Python-defined components.
    
    Lifecycle methods (override as needed):
        - awake(): Called when the component first becomes active in the hierarchy
        - start(): Called before first update, after all awake()
        - update(delta_time): Called every frame
        - late_update(delta_time): Called after all update()
        - on_destroy(): Called when component is removed/destroyed
        - on_enable(): Called when component becomes enabled
        - on_disable(): Called when component becomes disabled
    
    Serialized fields:
        - Use class-level ``serialized_field()`` declarations.

    Injected properties (read-only):
        - game_object: The GameObject this component is attached to
        - transform: Shortcut to game_object.get_transform()
        - enabled: Whether this component is active
        - component_id: Stable unique ID for this component instance
    """
    
    # Class-level storage for serialized field metadata
    _serialized_fields_: Dict[str, Any] = {}

    # Active instance registry: go_id (int) → list of live InxComponent instances.
    # Used by GizmosCollector to skip the expensive get_all_objects() + get_py_components()
    # scene walk — instead we iterate only objects that actually have Python components.
    # Populated by _set_game_object(), removed by _call_on_destroy() or
    # _invalidate_native_binding() during scene rebuild/destruction.
    # Use a plain dict (not WeakValueDictionary) so we hold strong refs; instances
    # remove themselves from the registry in _call_on_destroy().
    _active_instances: Dict[int, List['InxComponent']] = {}

    # Python script components need a strong lifecycle registry and numeric-field
    # storage. Native component facades override both flags because C++ owns their
    # lifetime and property data.
    _registers_active_instance: bool = True
    _uses_component_data_store: bool = True

    # Component category for the Add Component menu.
    # Override in subclasses to group related components together.
    # Examples: "Physics", "Rendering", "Audio", "UI", etc.
    # When empty, script components default to the "Scripts" group.
    _component_category_: str = ""

    _intrinsic_script_guid_: str = ""
    _type_guid_: str = ""
    _asset_script_guid_: str = ""
    _execute_in_edit_mode_: bool = False
    _is_broken: bool = False

    # Gizmo visibility: when True, on_draw_gizmos() is called every frame
    # for this component.  When False, on_draw_gizmos() is only called when
    # the owning GameObject (or one of its ancestors) is selected.
    # Subclasses can override: ``_always_show = False``
    _always_show: bool = True
    
    # Thread-safe component ID generator
    _next_component_id: int = 1
    _id_lock: threading.Lock = threading.Lock()

    @classmethod
    def reserve_instances(cls, count: int) -> None:
        """Preallocate numeric-field storage for bulk creation of this component type."""
        from ._cds_bridge import reserve_class

        reserve_class(cls, count)
    
    def __init_subclass__(cls, **kwargs):
        """
        Called when a subclass is created. Collect class-level fields as serialized fields.
        
        This enables Unity-style field declaration:
            class Kobe(InxComponent):
                speed = 5.0
                count = int_field(10)
        """
        super().__init_subclass__(**kwargs)

        from .component_identity import component_type_guid, intrinsic_script_guid
        cls._intrinsic_script_guid_ = intrinsic_script_guid(cls.__module__)
        cls._type_guid_ = component_type_guid(cls.__module__, cls.__qualname__)
        cls._asset_script_guid_ = ""

        # ---- Enforce lifecycle: forbid __init__ override ----
        if '__init__' in cls.__dict__:
            raise TypeError(
                f"{cls.__qualname__} overrides __init__, which is forbidden. "
                f"InxComponent manages its own initialization internally. "
                f"Use awake() for one-time setup or start() for deferred init."
            )
        
        from .fields import _compile_serialized_fields

        _compile_serialized_fields(cls)

        from ._cds_bridge import prepare_numeric_descriptors
        prepare_numeric_descriptors(cls)

        from ._component_registration import record_candidate_component_definition

        is_reload_candidate = record_candidate_component_definition(cls)
        if not is_reload_candidate:
            # Ordinary engine imports and direct class definitions retain the
            # immediate registration contract. Candidate execution publishes
            # both registries only from its owner transaction commit.
            from ._cds_bridge import register_class as _cds_register
            _cds_register(cls)

            from .registry import register_component_type
            register_component_type(cls)

    def __init__(self):
        """Internal framework initialization — **do not override**.

        Subclasses must use lifecycle methods instead:
        - ``awake()`` — called once when the component is first created
        - ``start()`` — called before the first ``update()``, after all ``awake()``
        - ``on_destroy()`` — called when the component is removed / scene unloaded

        Overriding ``__init__`` is enforced as a ``TypeError`` at class
        creation time (see ``__init_subclass__``).
        """
        cls = self.__class__
        if getattr(cls, "_is_builtin_component_wrapper", False):
            self._reload_owner = None
            self._script_path = ""
            self._component_id = 0
            self._game_object = None
            self._game_object_ref = None
            self._cpp_component = None
            self._native_handle = None
            self._native_scene = None
            self._bound_structure_version = None
            self._native_game_object_handle = None
            self._enabled = True
            self._execution_order = 0
            self._has_started = False
            self._awake_called = False
            self._is_destroyed = False
            self._component_name = cls.__name__
            self._script_guid = cls._asset_script_guid_ or cls._intrinsic_script_guid_
            self._registered_go_id = None
            self._native_generation = 0
            self._coroutine_scheduler = None
            self._cds_slot = None
            self._cds_class_id = None
            self._cds_key = None
            self._cds_finalizer = None
            if _fields._default_fields(cls):
                self._init_serialized_fields()
            return

        global _reload_owners
        if _reload_owners is None:
            from infernux.engine.reload import owners as _reload_owners
        reload_owner = _reload_owners.owner_for(cls)
        self._reload_owner = reload_owner.child() if reload_owner is not None else None
        self._script_path = ""
        if reload_owner is not None:
            if reload_owner.coordinator is not None:
                source = reload_owner.coordinator.graph.module_for_name(cls.__module__)
                if source is not None:
                    self._script_path = source.source_path
            if not self._script_path:
                # 050 binds a source owner per published script without a
                # coordinator; the owner still carries the canonical path.
                paths = getattr(reload_owner, "paths", ())
                self._script_path = next(iter(paths), "") if paths else ""
        # Generate stable component ID immediately (thread-safe)
        with InxComponent._id_lock:
            self._component_id = InxComponent._next_component_id
            InxComponent._next_component_id += 1
        
        self._game_object: Optional['GameObject'] = None  # Reference to the owning GameObject
        self._game_object_ref: Optional[weakref.ref] = None  # Weak reference for safety
        self._cpp_component = None  # Native lifecycle authority (PyComponentProxy or built-in C++ component)
        self._native_handle = None
        self._native_scene = None
        self._bound_structure_version = None
        self._native_game_object_handle = None
        self._enabled = True
        self._execution_order = 0
        self._has_started = False
        self._awake_called = False
        self._is_destroyed = False  # Track destruction state
        self._component_name = cls.__name__
        self._script_guid: str = (
            cls._asset_script_guid_ or cls._intrinsic_script_guid_
        )
        self._registered_go_id: Optional[int] = None  # go_id this comp is registered under
        self._native_generation: int = 0
        
        # Coroutine scheduler (lazy-created on first start_coroutine call)
        self._coroutine_scheduler = None

        self._cds_slot: Optional[tuple[int, int]] = None
        self._cds_class_id: Optional[int] = None
        self._cds_key: Optional[tuple[int, tuple[int, int]]] = None
        self._cds_finalizer = None
        if self._uses_component_data_store:
            from ._cds_bridge import allocate_slot as _cds_alloc, get_class_id as _cds_class_id
            self._set_component_data_slot(_cds_alloc(cls), _cds_class_id(cls))

        # Initialize serialized fields with defaults (from class-level declarations)
        if _fields._default_fields(cls):
            self._init_serialized_fields()

    @classmethod
    def _get_type_guid(cls) -> str:
        return cls._type_guid_

    @classmethod
    def _get_intrinsic_script_guid(cls) -> str:
        return cls._intrinsic_script_guid_

    def _init_serialized_fields(self):
        """Initialize all serialized fields with their default values."""
        for name, metadata, descriptor in _fields._default_fields(type(self)):
            default_value = _fields.copy_serialized_field_default(metadata)

            if descriptor is not None:
                # CDS-backed fields: write default to C++ store.
                if (descriptor._cds_class_id is not None
                        and self._cds_slot is not None
                        and descriptor._cds_class_id == self._cds_class_id):
                    from ._cds_bridge import cds_set
                    cds_set(descriptor._cds_class_id, descriptor._cds_field_id,
                            descriptor._cds_type_code, self._cds_slot, default_value)
                else:
                    # Non-CDS field: per-instance storage owned by the component.
                    values = self.__dict__.get("_field_values")
                    if values is None:
                        values = {}
                        self.__dict__["_field_values"] = values
                    values[name] = default_value
            elif metadata.default is not None:
                setattr(self, name, default_value)

    # ========================================================================
    # Property Injection (set by the engine)
    # ========================================================================

    @property
    def game_object(self) -> 'GameObject':
        """Get the owning GameObject during normal component lifetime."""
        go = self._try_get_game_object()
        if go is None:
            raise RuntimeError(
                f"{self.__class__.__name__}.game_object is unavailable because the component is not bound to a live GameObject"
            )
        return go

    @property
    def transform(self) -> 'Transform':
        """Get the attached Transform during normal component lifetime."""
        transform = self._try_get_transform()
        if transform is None:
            raise RuntimeError(
                f"{self.__class__.__name__}.transform is unavailable because the component is not bound to a live GameObject"
            )
        return transform
    
    @property
    def is_valid(self) -> bool:
        """Check if this component is still valid (not destroyed, has game_object)."""
        return not self._is_destroyed and self._try_get_game_object() is not None
    
    @property
    def enabled(self) -> bool:
        """Check if this component is enabled."""
        cpp_component = self._get_bound_native_component()
        if cpp_component is not None:
            try:
                self._enabled = bool(cpp_component.enabled)
            except RuntimeError:
                self._invalidate_native_binding()
        return self._enabled
    
    @enabled.setter
    def enabled(self, value: bool):
        """Enable or disable this component.

        Native lifecycle is always authoritative once the component is bound.
        Before binding, the value is simply staged on the Python instance and
        will be consumed by the native proxy when attached.
        """
        if self._is_destroyed:
            return
        value = bool(value)
        if value and self.__dict__.get('_initialization_error') is not None:
            # Repairing the source reconstructs a fresh component. Toggling a
            # failed instance cannot bypass its incomplete initialization.
            return
        previous = bool(self._enabled)
        if self._enabled == value and getattr(self, '_cpp_component', None) is None:
            return

        cpp_component = getattr(self, '_cpp_component', None)
        if cpp_component is not None:
            cpp_component.enabled = value
            # Keep the Python mirror authoritative for direct lifecycle calls
            # made before the next native state synchronization.  The native
            # proxy remains authoritative for the actual scene traversal.
            self._enabled = value and self.__dict__.get('_initialization_error') is None
            if previous != value:
                from ._component_lifecycle import notify_runtime_component_changed
                notify_runtime_component_changed(self)
            return

        self._enabled = value
        if previous != value:
            from ._component_lifecycle import notify_runtime_component_changed
            notify_runtime_component_changed(self)
    
    @property
    def type_name(self) -> str:
        """Get the component type name."""
        return self._component_name

    @property
    def execution_order(self) -> int:
        """Execution order (lower value runs earlier)."""
        cpp_component = self._get_bound_native_component()
        if cpp_component is not None:
            try:
                return int(cpp_component.execution_order)
            except RuntimeError:
                self._invalidate_native_binding()
                return int(getattr(self, '_execution_order', 0))
        return int(getattr(self, '_execution_order', 0))

    @execution_order.setter
    def execution_order(self, value: int):
        value = int(value)
        previous = int(getattr(self, '_execution_order', 0))
        cpp_component = getattr(self, '_cpp_component', None)
        if cpp_component is not None:
            cpp_component.execution_order = value
            self._execution_order = value
            if previous != value:
                from ._component_lifecycle import notify_runtime_component_structure_changed
                notify_runtime_component_structure_changed(self)
            return
        self._execution_order = value
        if previous != value:
            from ._component_lifecycle import notify_runtime_component_structure_changed
            notify_runtime_component_structure_changed(self)

    @property
    def component_id(self) -> int:
        """Get the stable component ID (assigned at construction)."""
        return self._component_id

    @property
    def is_active_and_enabled(self) -> bool:
        """Return True when both this component is enabled and its GameObject is active in hierarchy (Unity Behaviour.isActiveAndEnabled)."""
        if self._is_destroyed or not self.enabled:
            return False
        go = self._try_get_game_object()
        return bool(go is not None and go.is_active_in_hierarchy())

    @property
    def name(self) -> str:
        """Get the name of the attached GameObject (Unity Component.name)."""
        go = self._try_get_game_object()
        if go is not None:
            return go.name
        return self._component_name

    @name.setter
    def name(self, value: str) -> None:
        """Set the name of the attached GameObject (Unity Component.name)."""
        self.game_object.name = str(value)

    # ========================================================================
    # Unity-aligned component lookup & attachment shortcuts (snake_case)
    # ========================================================================

    def get_component(self, component_type: Any) -> Any:
        """Return the component of *component_type* attached to the same GameObject, or None."""
        return self.game_object.get_component(component_type)

    def try_get_component(self, component_type: Any) -> tuple[bool, Any]:
        """Return ``(found, component)`` for *component_type* on the same GameObject."""
        return self.game_object.try_get_component(component_type)

    def get_components(self, component_type: Any = None) -> List[Any]:
        """Return all matching components attached to the same GameObject."""
        return self.game_object.get_components(component_type)

    def get_component_in_children(self, component_type: Any, include_inactive: bool = False) -> Any:
        """Return the first matching component on this GameObject or any of its children."""
        return self.game_object.get_component_in_children(component_type, include_inactive)

    def get_components_in_children(self, component_type: Any = None, include_inactive: bool = False) -> List[Any]:
        """Return all matching components on this GameObject and its children."""
        return self.game_object.get_components_in_children(component_type, include_inactive)

    def get_component_in_parent(self, component_type: Any, include_inactive: bool = False) -> Any:
        """Return the first matching component on this GameObject or any of its ancestors."""
        return self.game_object.get_component_in_parent(component_type, include_inactive)

    def get_components_in_parent(self, component_type: Any = None, include_inactive: bool = False) -> List[Any]:
        """Return all matching components on this GameObject and its ancestors."""
        return self.game_object.get_components_in_parent(component_type, include_inactive)

    def add_component(self, component_type: Any) -> Any:
        """Attach a new component of *component_type* to the same GameObject."""
        return self.game_object.add_component(component_type)
    
    # ========================================================================
    # Internal methods (called by the engine)
    # ========================================================================
    
    # ------------------------------------------------------------------
    # Internal helper: safely call a user-overridden lifecycle method,
    # routing any exception to the engine Console so it is visible in
    # the editor (not just stderr).
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Physics collision / trigger callbacks (Unity-style)
    # ------------------------------------------------------------------

    # ========================================================================
    # Lifecycle methods (override in subclasses)
    # ========================================================================
    
    def build_physics(self, plan):
        """Cold declaration after owner/fields/assets are ready, before Awake.

        Register public compute.Work recipes and named persistent state through
        the provided PhysicsBuildPlan. Runtime stages execute natively; do not
        query or advance physics here. Runtime attach uses the Host preparation
        service; its result is available before Awake. Accepted schema changes
        or a new native/World binding create a fresh initialized generation.
        Ordinary disable/enable preserves the same state.
        """
        pass

    @_empty_lifecycle_hook
    def awake(self):
        """
        Called when the component first becomes active in the hierarchy.
        Use for initialization that doesn't depend on other components.
        """
        pass
    
    @_empty_lifecycle_hook
    def start(self):
        """
        Called before the first update, after all awake() calls.
        Use for initialization that depends on other components being ready.
        """
        pass
    
    @_default_lifecycle_method
    def update(self, delta_time: float):
        """
        Called every frame.
        
        Args:
            delta_time: Time in seconds since last frame
        """
        pass

    @_default_lifecycle_method
    def fixed_update(self, fixed_delta_time: float):
        """
        Called at a fixed time step (default 50 Hz).
        Use for physics and deterministic logic.
        
        Args:
            fixed_delta_time: Fixed time step in seconds
        """
        pass

    @_default_lifecycle_method
    def physics_pre_step(self, fixed_delta_time: float):
        """Called after Collider input is synchronized and before the physics backend steps.

        Use this boundary for batched custom-solver work and impulses that must
        affect the current fixed step. It uses the same immutable lifecycle
        snapshot as ``fixed_update``.
        """
        pass

    @_default_lifecycle_method
    def physics_post_step(self, fixed_delta_time: float):
        """Called after the physics backend publishes results and Rigidbody transforms.

        Use this boundary to consume solved poses or schedule work for the next
        fixed step. Do not start a second physics loop from this callback.
        """
        pass

    @_default_lifecycle_method
    def animation_update(self, delta_time: float):
        """Evaluate animation after Update and before LateUpdate bone overrides."""
        pass

    @_default_lifecycle_method
    def late_update(self, delta_time: float):
        """
        Called every frame after all update() calls.
        Useful for camera follow, physics cleanup, etc.
        
        Args:
            delta_time: Time in seconds since last frame
        """
        pass

    # Unity-compatible 3D pointer hooks. The runtime event layer can invoke
    # these on the component attached to a hit Collider; no extra interaction
    # component is required.
    @_default_lifecycle_method
    def on_mouse_enter(self):
        pass

    @_default_lifecycle_method
    def on_mouse_over(self):
        pass

    @_default_lifecycle_method
    def on_mouse_exit(self):
        pass

    @_default_lifecycle_method
    def on_mouse_down(self):
        pass

    @_default_lifecycle_method
    def on_mouse_drag(self):
        pass

    @_default_lifecycle_method
    def on_mouse_up(self):
        pass

    @_default_lifecycle_method
    def on_mouse_up_as_button(self):
        pass

    
    def destroy(self):
        """Remove this component from its owning GameObject (Unity-style).

        The component's ``on_destroy`` lifecycle hook will be called.
        After this call the component is considered destroyed and should
        not be used further.
        """
        if self._is_destroyed or self.__dict__.get("_is_destroying", False):
            return
        go = self._try_get_game_object()
        if go is None:
            return
        # Use the C++ binding appropriate for the component type
        cpp = self._get_bound_native_component()
        if cpp is not None:
            go.remove_component(cpp)
        else:
            go.remove_py_component(self)

    @_empty_lifecycle_hook
    def on_destroy(self):
        """
        Called when the component is being destroyed.
        Use for cleanup (unsubscribe events, release resources).
        """
        pass

    @_empty_lifecycle_hook
    def on_enable(self):
        """
        Called when the component becomes enabled.
        Use for subscribing to events, starting coroutines, etc.
        """
        pass

    @_empty_lifecycle_hook
    def on_disable(self):
        """
        Called when the component becomes disabled.
        Use for unsubscribing from events and releasing active subscriptions.
        Disabling the script itself does not stop Unity-style coroutines; deactivating
        the owning GameObject does.
        """
        pass

    @_default_lifecycle_method
    def on_application_focus(self, has_focus: bool):
        """Called when gameplay gains or loses focus (Unity OnApplicationFocus)."""
        pass

    @_default_lifecycle_method
    def on_application_pause(self, pause_status: bool):
        """Called when gameplay simulation pauses or resumes (Unity OnApplicationPause)."""
        pass

    @_default_lifecycle_method
    def on_application_quit(self):
        """Called on active components before gameplay stops or exits (Unity OnApplicationQuit)."""
        pass

    def on_inspector_gui(self, ctx) -> None:
        """
        Override to draw a fully custom inspector for this component.

        When this method is overridden in a subclass, the engine will call
        it instead of auto-generating the inspector from serialized fields.
        ``ctx`` is an :class:`InxGUIContext` providing the full ImGui API.

        Return *None*.  The default implementation returns
        :data:`NotImplemented` to signal "use the auto-generated inspector".

        Example::

            class MyComponent(InxComponent):
                health: float = serialized_field(default=100.0)

                def on_inspector_gui(self, ctx):
                    ctx.label("Custom Inspector")
                    new_val = ctx.float_slider("##health", self.health, 0, 200)
                    if abs(new_val - self.health) > 1e-5:
                        self.health = new_val

        NOTE: This is editor-only; it is never called during play mode in
        standalone builds.
        """
        return NotImplemented

    def on_validate(self):
        """
        Called in the editor when the component is loaded or a value changes.
        Use for validation and clamping of serialized values.
        NOTE: This is editor-only; do not use for gameplay logic.
        """
        pass

    def reset(self):
        """
        Called in the editor when the user selects "Reset" on the component.
        Use to restore default values.
        NOTE: This is editor-only; do not use for gameplay logic.
        """
        pass

    @_empty_lifecycle_hook
    def on_after_deserialize(self):
        """
        Called after component fields have been deserialized.
        Use to rebuild runtime references that weren't serialized.
        
        Example:
            def on_after_deserialize(self):
                # Rebuild cached references
                self._cached_renderer = self.game_object.get_component(MeshRenderer)
        """
        pass

    @_empty_lifecycle_hook
    def on_before_serialize(self):
        """
        Called before component fields are serialized.
        Use to prepare data for serialization.
        """
        pass

    def on_script_reload(self):
        """Refresh owned runtime state after a script update is published."""
        pass

    # ========================================================================
    # Physics collision / trigger callbacks (Unity-style)
    # ========================================================================

    def on_collision_enter(self, collision):
        """
        Called when this collider starts touching another collider.

        Args:
            collision: CollisionInfo with contact details (collider,
                       game_object, contact_point, contact_normal,
                       relative_velocity).
        """
        pass

    def on_collision_stay(self, collision):
        """
        Called every fixed-update while two colliders remain in contact.

        Args:
            collision: CollisionInfo with contact details.
        """
        pass

    def on_collision_exit(self, collision):
        """
        Called when two colliders stop touching.

        Args:
            collision: CollisionInfo with contact details.
        """
        pass

    def on_trigger_enter(self, other):
        """
        Called when another collider enters this trigger volume.

        Args:
            other: The other Collider that entered.
        """
        pass

    def on_trigger_stay(self, other):
        """
        Called every fixed-update while another collider is inside this trigger.

        Args:
            other: The other Collider that is inside.
        """
        pass

    def on_trigger_exit(self, other):
        """
        Called when another collider exits this trigger volume.

        Args:
            other: The other Collider that exited.
        """
        pass

    def on_joint_break(self, joint):
        """Called when a Joint on this GameObject breaks in a completed fixed step."""
        pass

    def on_draw_gizmos(self):
        """
        Called every frame in the editor to draw gizmos for this component.

        Override this to draw custom visual aids (wireframes, lines, etc.)
        using the ``Gizmos`` API.  When ``always_show`` is False on this
        component, this callback is only invoked when the owning
        GameObject (or one of its ancestors) is selected.

        Example::

            from infernux.gizmos import Gizmos

            def on_draw_gizmos(self):
                Gizmos.color = (0, 1, 0)
                Gizmos.draw_wire_sphere(self.transform.position, 2.0)
        """
        pass

    def on_draw_gizmos_selected(self):
        """
        Called each editor frame while the object is selected.

        Use this for gizmos that should only appear when the user is
        inspecting this specific object.

        Example::

            from infernux.gizmos import Gizmos

            def on_draw_gizmos_selected(self):
                Gizmos.color = (1, 1, 0)
                Gizmos.draw_wire_cube(self.transform.position, (1, 1, 1))
        """
        pass

    # ========================================================================
    # Coroutine support (Unity-style)
    # ========================================================================

    # ========================================================================
    # Serialization (used by Play Mode snapshot)
    # ========================================================================
    
    # ========================================================================
    # Utility methods
    # ========================================================================
    
    # ========================================================================
    # Tag & Layer convenience properties
    # ========================================================================

    @property
    def tag(self) -> str:
        """Get the tag of the attached GameObject."""
        go = self._try_get_game_object()
        if go is not None and hasattr(go, 'tag'):
            return go.tag
        return "Untagged"

    @tag.setter
    def tag(self, value: str):
        """Set the tag of the attached GameObject."""
        go = self._try_get_game_object()
        if go is not None and hasattr(go, 'tag'):
            go.tag = value

    @property
    def game_object_layer(self) -> int:
        """Get the layer of the attached GameObject."""
        go = self._try_get_game_object()
        if go is not None and hasattr(go, 'layer'):
            return go.layer
        return 0

    @game_object_layer.setter
    def game_object_layer(self, value: int):
        """Set the layer of the attached GameObject."""
        go = self._try_get_game_object()
        if go is not None and hasattr(go, 'layer'):
            go.layer = value

    def compare_tag(self, tag: str) -> bool:
        """Returns True if the attached GameObject's tag matches the given tag."""
        go = self._try_get_game_object()
        if go is not None and hasattr(go, 'compare_tag'):
            return go.compare_tag(tag)
        return False

    def __repr__(self) -> str:
        return f"<{self._component_name} id={self._component_id} enabled={self.enabled}>"
