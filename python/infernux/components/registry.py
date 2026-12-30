"""
Authoritative registry and lookup for Python component types.

Component classes register at definition time. Project scripts additionally
publish source descriptors after background validation, so editor menus never
scan the filesystem or execute user modules on demand.

Usage:
    from infernux.components import get_type, T

    # Get component type by name
    TestCache = get_type("testcache")
    comp = self.game_object.get_component(TestCache)

    # Or use the T shorthand
    comp = self.game_object.get_component(T.testcache)
"""

from dataclasses import dataclass, field
from functools import lru_cache
import ast
import importlib
import os
import sys
import threading
from typing import Dict, Type, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .component import InxComponent


@dataclass(frozen=True)
class ComponentRegistration:
    """Immutable description consumed by the Add Component menu."""

    type_name: str
    category: str
    menu_path: str
    script_path: str
    component_type: Optional[Type['InxComponent']]
    project_script: bool
    allow_multiple: bool = True
    user_addable: bool = True
    removable: bool = True
    intrinsic: bool = False
    required_types: tuple[object, ...] = ()
    incompatible_types: tuple[object, ...] = ()
    exclusive_groups: tuple[str, ...] = ()
    satisfied_types: tuple[str, ...] = ()
    _script_key: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        from infernux.engine.path_utils import lexical_path_key

        # Both publishers resolve script_path before creating a record.
        object.__setattr__(self, "_script_key", lexical_path_key(self.script_path))


@dataclass(frozen=True)
class ComponentScriptRegistrySnapshot:
    """Exact registry state owned by one component script path."""

    type_registrations: tuple[tuple[str, ComponentRegistration], ...]
    script_registration: Optional[ComponentRegistration]


@dataclass(frozen=True)
class ComponentRegistryStateSnapshot:
    """Complete registry state used by multi-script reload transactions."""

    type_registrations: tuple[tuple[str, ComponentRegistration], ...]
    script_registrations: tuple[tuple[str, ComponentRegistration], ...]
    registration_revision: int


_registration_lock = threading.RLock()
_author_type_registrations: dict[str, ComponentRegistration] = {}
_author_script_registrations: dict[str, ComponentRegistration] = {}
_registration_revision = 0


def _type_table():
    from infernux.engine.runtime_worlds import current_world_runtime
    domain = current_world_runtime()
    return domain.type_registrations if domain is not None else _author_type_registrations


def _script_table():
    from infernux.engine.runtime_worlds import current_world_runtime
    domain = current_world_runtime()
    return domain.script_registrations if domain is not None else _author_script_registrations

_engine_catalog_loaded = False

_ENGINE_COMPONENT_MODULES = (
    "infernux.components.particle_system",
    "infernux.components.skeletal_animator",
    "infernux.components.sprite_animator",
    "infernux.components.timeline_action",
    "infernux.renderstack.render_stack",
    "infernux.ui.ui_canvas",
    "infernux.ui.ui_text",
    "infernux.ui.ui_image",
    "infernux.ui.ui_button",
)


def ensure_engine_component_catalog_loaded() -> None:
    """Load every engine-owned, user-addable Python component exactly once."""
    global _engine_catalog_loaded
    with _registration_lock:
        if _engine_catalog_loaded:
            return
        _engine_catalog_loaded = True
    try:
        for module_name in _ENGINE_COMPONENT_MODULES:
            importlib.import_module(module_name)
    except Exception:
        with _registration_lock:
            _engine_catalog_loaded = False
        raise


def _normalized_path(path: str) -> str:
    from infernux.engine.project_context import script_path_key

    return script_path_key(path) if path else ""


def _module_file(component_type: type) -> str:
    from infernux.engine.project_context import _script_path

    module = sys.modules.get(component_type.__module__)
    return _script_path(getattr(module, "__file__", "") or "") if module else ""


def _is_project_script(path: str) -> bool:
    if not path:
        return False
    from infernux.engine.project_context import is_project_component_script

    return is_project_component_script(path)


def _bump_revision() -> None:
    global _registration_revision
    _registration_revision += 1


def _build_component_registration(
    component_type: Type['InxComponent'],
    *,
    script_path: str = "",
) -> tuple[str, ComponentRegistration] | None:
    if getattr(component_type, "_is_broken", False):
        return None
    identity = getattr(component_type, "_get_type_guid", None)
    if not callable(identity):
        return None
    from infernux.engine.project_context import _script_path

    path = _script_path(script_path) if script_path else _module_file(component_type)
    project_script = bool(script_path) or _is_project_script(path)
    menu_path = str(getattr(component_type, "_component_menu_path_", "") or "")
    category = str(getattr(component_type, "_component_category_", "") or "")
    if not category:
        category = "Scripts" if project_script else (menu_path.rsplit("/", 1)[0] if "/" in menu_path else "Engine")
    registration = ComponentRegistration(
        type_name=component_type.__name__,
        category=category,
        menu_path=menu_path,
        script_path=path if project_script else "",
        component_type=component_type,
        project_script=project_script,
        allow_multiple=not bool(getattr(component_type, "_disallow_multiple_", False)),
        user_addable=bool(getattr(component_type, "_component_user_addable_", True)),
        removable=bool(getattr(component_type, "_component_removable_", True)),
        intrinsic=bool(getattr(component_type, "_component_intrinsic_", False)),
        required_types=tuple(getattr(component_type, "_require_components_", ()) or ()),
        incompatible_types=tuple(getattr(component_type, "_incompatible_components_", ()) or ()),
        exclusive_groups=tuple(getattr(component_type, "_component_exclusive_groups_", ()) or ()),
        satisfied_types=tuple(getattr(component_type, "_component_satisfied_types_", ()) or ()),
    )
    return str(identity()), registration


def register_component_type(component_type: Type['InxComponent'], *, script_path: str = "") -> None:
    """Register and publish one current Python component type."""
    from ._component_registration import stage_candidate_component_type

    if stage_candidate_component_type(component_type):
        return
    built = _build_component_registration(component_type, script_path=script_path)
    if built is None:
        return
    type_key, registration = built
    global _registration_revision
    with _registration_lock:
        before_types = tuple(_type_table().items())
        before_scripts = tuple(_script_table().items())
        before_revision = _registration_revision
        if registration._script_key:
            normalized = registration._script_key
            for key, previous in tuple(_type_table().items()):
                if previous._script_key == normalized:
                    _type_table().pop(key, None)
        _type_table()[type_key] = registration
        if registration._script_key:
            _script_table()[registration._script_key] = registration
        _bump_revision()
    from infernux.engine.runtime_dispatch import publish_runtime_dispatch_epoch

    try:
        publication = publish_runtime_dispatch_epoch((component_type,))
        publication.commit()
    except Exception:
        with _registration_lock:
            _type_table().clear()
            _type_table().update(before_types)
            _script_table().clear()
            _script_table().update(before_scripts)
            _registration_revision = before_revision
        raise


def snapshot_component_script_registry(file_path: str) -> ComponentScriptRegistrySnapshot:
    """Capture every registry entry currently owned by *file_path*."""
    normalized = _normalized_path(file_path)
    with _registration_lock:
        type_entries = tuple(
            (key, registration)
            for key, registration in _type_table().items()
            if registration.project_script and registration._script_key == normalized
        )
        script_entry = _script_table().get(normalized)
    return ComponentScriptRegistrySnapshot(type_entries, script_entry)


def restore_component_script_registry(
    file_path: str,
    snapshot: ComponentScriptRegistrySnapshot,
) -> None:
    """Restore one script registry snapshot after candidate execution."""
    normalized = _normalized_path(file_path)
    with _registration_lock:
        for key, registration in tuple(_type_table().items()):
            if registration.project_script and registration._script_key == normalized:
                _type_table().pop(key, None)
        _type_table().update(snapshot.type_registrations)
        if snapshot.script_registration is None:
            _script_table().pop(normalized, None)
        else:
            _script_table()[normalized] = snapshot.script_registration
        _bump_revision()


def snapshot_component_registry_state() -> ComponentRegistryStateSnapshot:
    """Capture every component registration without executing user code."""
    with _registration_lock:
        return ComponentRegistryStateSnapshot(
            tuple(_type_table().items()),
            tuple(_script_table().items()),
            _registration_revision,
        )


def restore_component_registry_state(snapshot: ComponentRegistryStateSnapshot) -> None:
    """Restore a complete registry snapshot exactly, including its revision."""
    if not isinstance(snapshot, ComponentRegistryStateSnapshot):
        raise TypeError("snapshot must be a ComponentRegistryStateSnapshot")
    global _registration_revision
    with _registration_lock:
        _type_table().clear()
        _type_table().update(snapshot.type_registrations)
        _script_table().clear()
        _script_table().update(snapshot.script_registrations)
        _registration_revision = snapshot.registration_revision


def publish_component_script_types(
    file_path: str,
    component_types: tuple[Type['InxComponent'], ...],
) -> tuple[Type['InxComponent'], ...]:
    """Atomically publish all loaded component types owned by one script."""
    return publish_component_script_types_batch(((file_path, component_types),))


def publish_component_script_types_batch(
    entries: tuple[tuple[str, tuple[Type['InxComponent'], ...]], ...],
    *,
    remove_paths: tuple[str, ...] = (),
    cds_prepared: bool = False,
) -> tuple[Type['InxComponent'], ...]:
    """Publish several script descriptors under one registry lock.

    ``remove_paths`` is used by an atomic script move: the candidate is
    registered at its destination while the old path is retired in the same
    registry critical section.  Callers that do not relocate a script keep
    the default empty tuple.
    """
    built_by_path = []
    publish_types = []
    for file_path, component_types in entries:
        normalized = _normalized_path(file_path)
        built = []
        for component_type in component_types:
            registration = _build_component_registration(
                component_type,
                script_path=file_path,
            )
            if registration is not None:
                built.append(registration)
                publish_types.append(component_type)
        built_by_path.append((normalized, built))

    if not cds_prepared:
        # Ordinary Edit-mode publication keeps the immediate registration
        # contract. Play/Pause schema reloads prepare every class and live slot
        # through one CDSSchemaPublication before entering this registry edge.
        from ._cds_bridge import publish_class

        for component_type in dict.fromkeys(publish_types):
            publish_class(component_type)

    with _registration_lock:
        paths = {normalized for normalized, _built in built_by_path}
        paths.update(_normalized_path(path) for path in remove_paths)
        retired_types = tuple(
            dict.fromkeys(
                registration.component_type
                for registration in _type_table().values()
                if registration.project_script
                and registration.component_type is not None
                and registration._script_key in paths
                and registration.component_type not in publish_types
            )
        )
        for key, registration in tuple(_type_table().items()):
            if (
                registration.project_script
                and registration._script_key in paths
            ):
                _type_table().pop(key, None)

        for normalized, built in built_by_path:
            for key, registration in built:
                _type_table()[key] = registration
            if len(built) == 1:
                _script_table()[normalized] = built[0][1]
            else:
                # Runtime identity lookup is carried by the type table for
                # multi-type files; the Add Component catalog is one-file/one-entry.
                _script_table().pop(normalized, None)
        _bump_revision()

    from ._component_registration import mark_component_registration_published

    for component_type in dict.fromkeys(publish_types):
        mark_component_registration_published(component_type)
    return retired_types


def _direct_component_declarations(
    file_path: str,
    *,
    source: bytes | str | None = None,
) -> tuple[str, ...]:
    """Read direct InxComponent declarations without executing user code."""
    try:
        if source is None:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as stream:
                tree = ast.parse(stream.read(), filename=file_path)
        else:
            payload = source.encode("utf-8") if isinstance(source, str) else bytes(source)
            tree = compile(payload, file_path, "exec", flags=ast.PyCF_ONLY_AST)
    except (OSError, SyntaxError, UnicodeError):
        return ()

    names = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        for base in node.bases:
            base_name = base.id if isinstance(base, ast.Name) else (
                base.attr if isinstance(base, ast.Attribute) else ""
            )
            if base_name == "InxComponent":
                names.append(node.name)
                break
    return tuple(names)


def register_component_script(
    file_path: str,
    *,
    source: bytes | str | None = None,
) -> bool:
    """Index one validated project script in the component registry."""
    from infernux.engine.path_utils import resolved_path

    path = resolved_path(file_path)
    declarations = _direct_component_declarations(path, source=source)
    key = _normalized_path(path)
    with _registration_lock:
        if len(declarations) != 1:
            if _script_table().pop(key, None) is not None:
                _bump_revision()
            return False
        previous = _script_table().get(key)
        registration = ComponentRegistration(
            type_name=declarations[0],
            category="Scripts",
            menu_path="",
            script_path=path,
            component_type=(
                previous.component_type
                if previous is not None and previous.type_name == declarations[0]
                else None
            ),
            project_script=True,
            allow_multiple=(previous.allow_multiple if previous is not None else True),
            user_addable=(previous.user_addable if previous is not None else True),
            removable=(previous.removable if previous is not None else True),
            intrinsic=(previous.intrinsic if previous is not None else False),
            required_types=(previous.required_types if previous is not None else ()),
            incompatible_types=(previous.incompatible_types if previous is not None else ()),
            exclusive_groups=(previous.exclusive_groups if previous is not None else ()),
            satisfied_types=(previous.satisfied_types if previous is not None else ()),
        )
        if previous != registration:
            _script_table()[key] = registration
            _bump_revision()
    return True


def component_types_for_script_path(
    file_path: str,
) -> tuple[Type['InxComponent'], ...]:
    """Return live Python types currently owned by one script path."""
    normalized = _normalized_path(file_path)
    with _registration_lock:
        types = tuple(
            dict.fromkeys(
                registration.component_type
                for registration in _type_table().values()
                if registration.project_script
                and registration.component_type is not None
                and registration._script_key == normalized
            )
        )
    if len(types) < 2:
        return types

    # A script's declaration order is part of its observable lifecycle
    # contract. Registry publication can replace entries independently, so
    # dictionary insertion order is not a stable source of that order after a
    # reload. Read the direct declarations once and use the class name as the
    # identity key; any type not present in the current source is ordered after
    # live declarations by its qualified name while it is being retired.
    declarations = _direct_component_declarations(normalized)
    declaration_order = {name: index for index, name in enumerate(declarations)}
    return tuple(
        sorted(
            types,
            key=lambda component_type: (
                declaration_order.get(component_type.__name__, len(declarations)),
                component_type.__module__,
                component_type.__qualname__,
            ),
        )
    )


def unregister_component_script(
    file_path: str,
) -> tuple[Type['InxComponent'], ...]:
    """Remove a deleted or invalid project script from the menu registry."""
    key = _normalized_path(file_path)
    retired_types = component_types_for_script_path(file_path)
    snapshot = snapshot_component_registry_state()
    with _registration_lock:
        changed = _script_table().pop(key, None) is not None
        for type_key, registration in tuple(_type_table().items()):
            if registration.project_script and registration._script_key == key:
                _type_table().pop(type_key, None)
                changed = True
        if changed:
            _bump_revision()
    if retired_types:
        try:
            from infernux.engine.runtime_dispatch import publish_runtime_dispatch_epoch

            publication = publish_runtime_dispatch_epoch(
                (),
                retired_types=retired_types,
                defer_commit=True,
            )
            publication.commit()
        except Exception:
            restore_component_registry_state(snapshot)
            raise
    return retired_types


def get_component_registrations(*, project_root: str = "") -> tuple[ComponentRegistration, ...]:
    """Return one stable Add Component snapshot without filesystem work."""
    from infernux.engine.project_context import is_project_component_script

    ensure_engine_component_catalog_loaded()

    with _registration_lock:
        engine_entries = [
            entry
            for entry in _type_table().values()
            if not entry.project_script and entry.menu_path
            and entry.user_addable and not entry.intrinsic
        ]
        project_entries = [
            entry for entry in _script_table().values()
            if entry.user_addable and not entry.intrinsic
        ]
    if project_root:
        project_entries = [
            entry for entry in project_entries
            if entry.script_path
            and is_project_component_script(entry.script_path, project_root)
        ]
    merged = {entry.type_name: entry for entry in engine_entries}
    merged.update({entry.type_name: entry for entry in project_entries})
    return tuple(sorted(merged.values(), key=lambda entry: (entry.category.casefold(), entry.type_name.casefold())))


def get_component_registration_revision() -> int:
    with _registration_lock:
        return _registration_revision


def get_component_constraints(component_type: type) -> ComponentRegistration:
    """Return the final decorator-aware registry record for a loaded type."""
    if not isinstance(component_type, type):
        raise TypeError("component constraints require a component type")
    identity = getattr(component_type, "_get_type_guid", None)
    if not callable(identity):
        raise TypeError("component type has no stable registry identity")
    type_key = str(identity())
    with _registration_lock:
        registration = _type_table().get(type_key)
    if registration is None or registration.component_type is not component_type:
        register_component_type(component_type)
        with _registration_lock:
            registration = _type_table().get(type_key)
    if registration is None:
        raise LookupError(f"component type '{component_type.__name__}' is not registered")
    return registration


def component_constraint_type_id(value: object) -> str:
    """Return the canonical constraint token for a component declaration.

    Class references are exact identities. String declarations intentionally
    remain semantic aliases (for example ``"Collider"``).
    """
    if isinstance(value, str):
        return value
    cpp_name = str(getattr(value, "_cpp_type_name", "") or "")
    if cpp_name:
        return f"native:{cpp_name}"
    identity = getattr(value, "_get_type_guid", None)
    if callable(identity):
        type_guid = str(identity() or "")
        if type_guid:
            return f"python:{type_guid}"
    return str(getattr(value, "__name__", "") or "")


def _component_instance_matches_type(component: object, component_type: type) -> bool:
    if isinstance(component, component_type):
        return True
    expected = component_constraint_type_id(component_type)
    return bool(expected) and expected == component_constraint_type_id(type(component))


def get_python_attachment_blockers(game_object, component_type: type) -> tuple[str, ...]:
    """Evaluate one loaded Python type against an object's live components."""
    registration = get_component_constraints(component_type)
    blockers = []
    if registration.intrinsic:
        blockers.append("intrinsic components cannot be attached")
    if not registration.user_addable:
        blockers.append("component is not user-addable")
    scene_owner = getattr(component_type, "_scene_singleton_owner", None)
    if scene_owner is not None:
        owner = scene_owner(game_object.scene)
        if owner is not None:
            blockers.append(f"only one instance is allowed per Scene (on '{owner.game_object.name}')")
    existing = tuple(game_object.get_py_components() or ())
    if not registration.allow_multiple and any(
        _component_instance_matches_type(component, component_type)
        for component in existing
    ):
        blockers.append("only one instance is allowed per GameObject")

    candidate_incompatible = {
        component_constraint_type_id(value)
        for value in registration.incompatible_types
        if component_constraint_type_id(value)
    }
    for component in existing:
        existing_type = type(component)
        existing_registration = get_component_constraints(existing_type)
        existing_name = existing_type.__name__
        existing_identity = component_constraint_type_id(existing_type)
        candidate_identity = component_constraint_type_id(component_type)
        existing_incompatible = {
            component_constraint_type_id(value)
            for value in existing_registration.incompatible_types
            if component_constraint_type_id(value)
        }
        existing_aliases = {
            existing_name,
            existing_identity,
            *(component_constraint_type_id(value) for value in existing_registration.satisfied_types),
        }
        candidate_aliases = {
            component_type.__name__,
            candidate_identity,
            *(component_constraint_type_id(value) for value in registration.satisfied_types),
        }
        if candidate_incompatible & existing_aliases or existing_incompatible & candidate_aliases:
            blockers.append(f"incompatible with existing component '{existing_name}'")
        if set(registration.exclusive_groups) & set(existing_registration.exclusive_groups):
            blockers.append(
                f"exclusive component group already owned by '{existing_name}'"
            )
    return tuple(sorted(set(blockers)))


def get_type(name: str) -> Optional[Type['InxComponent']]:
    """
    Get a component class by its name.

    Reads the latest loaded definition from the component registry.

    Args:
        name: The class name (e.g., "testcache", "PlayerController")

    Returns:
        The component class, or None if not found
    """
    with _registration_lock:
        matches = [
            entry.component_type
            for entry in _type_table().values()
            if entry.type_name == name and entry.component_type is not None
        ]
    return matches[-1] if matches else None


def get_type_registration(name: str) -> Optional[ComponentRegistration]:
    """Return the newest registration for one exact component type name.

    Unlike the Add Component catalog this includes multi-type project scripts.
    Callers that instantiate an explicitly requested Python component need the
    owning script path so they can bind the class to its AssetDatabase GUID
    before the component enters scene history.
    """
    with _registration_lock:
        matches = [
            entry
            for entry in _type_table().values()
            if entry.type_name == name and entry.component_type is not None
        ]
    return matches[-1] if matches else None


def get_type_by_identity(
    name: str,
    script_guid: str,
    type_guid: str,
) -> Optional[Type['InxComponent']]:
    """Resolve exactly one component class by its complete stable identity."""
    with _registration_lock:
        registration = _type_table().get(type_guid)
        component_type = registration.component_type if registration is not None else None
        if (
            component_type is not None
            and component_type.__name__ == name
            and type_guid == component_type._get_type_guid()
            and script_guid in (
                component_type._get_intrinsic_script_guid(),
                getattr(component_type, "_asset_script_guid_", ""),
            )
        ):
            # Publication replaces this GUID's entry atomically. Historical
            # class objects may remain alive, but cannot win a new lookup.
            return component_type
    return None


@lru_cache(maxsize=128)
def _in_engine_package(source: str) -> bool:
    # Only the installed engine is stable for the interpreter's lifetime.
    # Project sources may change ownership during preload or project switches.
    from infernux.engine.path_utils import is_path_within

    return is_path_within(source, os.path.dirname(os.path.dirname(__file__)), allow_root=False)


def _is_builtin_component(component_type: type) -> bool:
    name = component_type.__module__
    if not name.startswith("infernux."):
        return False
    source = getattr(sys.modules.get(name), "__file__", None)
    return bool(source and _in_engine_package(source))


def resolve_published_type(component_type: Type['InxComponent']) -> Type['InxComponent']:
    """Resolve a class handle against the currently published script revision.

    Editor preloads can retain a class imported before the first asset-backed
    publication. That provisional handle is identified by module and qualname,
    never by its short class name alone. Normal bound types use the GUID index.
    """
    if not component_type._asset_script_guid_ and not _is_builtin_component(component_type):
        from infernux.engine.path_utils import is_lexical_path_within
        from infernux.engine.project_context import get_project_script_roots, is_project_component_script

        path = _module_file(component_type)
        roots = get_project_script_roots() if path else ()
        if (roots and is_lexical_path_within(path, roots[0], allow_root=False)
                and is_project_component_script(path, _source_roots=roots)):
            normalized = _normalized_path(path)
            with _registration_lock:
                for registration in _type_table().values():
                    current = registration.component_type
                    if (registration.project_script and current is not None and current._asset_script_guid_
                            and registration._script_key == normalized
                            and current.__qualname__ == component_type.__qualname__):
                        return current
            from infernux.core.assets import AssetManager
            from .script_loader import ScriptLoadError, _load_asset_component_types

            # A provisional registration can predate project activation. Resolve
            # its asset before the intrinsic GUID fast path strands that class.
            published, _guid = _load_asset_component_types(path, AssetManager.require_asset_database())
            current = next((candidate for candidate in published
                            if candidate.__qualname__ == component_type.__qualname__), None)
            if current is None:
                raise ScriptLoadError(
                    f"Script '{path}' does not publish component '{component_type.__qualname__}'"
                )
            return current
    with _registration_lock:
        registration = _type_table().get(component_type._get_type_guid())
        if registration is not None and registration.component_type is not None:
            return registration.component_type
        if not component_type._asset_script_guid_:
            for registration in _type_table().values():
                current = registration.component_type
                if (registration.project_script and current is not None
                        and current.__module__ == component_type.__module__
                        and current.__qualname__ == component_type.__qualname__):
                    return current
    return component_type


def get_all_types() -> Dict[str, Type['InxComponent']]:
    """
    Get all known InxComponent subclass types.

    Returns:
        Dictionary of class_name -> class_type
    """
    with _registration_lock:
        registrations = tuple(_type_table().values())
    return {
        entry.type_name: entry.component_type
        for entry in registrations
        if entry.component_type is not None
    }


class _TypeAccessor:
    """
    Dynamic attribute accessor for component types.

    Allows accessing component types as attributes:
        T.testcache  -> get_type("testcache")
        T.Movement   -> get_type("Movement")
    """

    def __getattr__(self, name: str) -> Optional[Type['InxComponent']]:
        """Get component type by attribute access."""
        result = get_type(name)
        if result is None:
            return None
        return result

    def __repr__(self) -> str:
        types = list(get_all_types().keys())
        return f"<ComponentTypes: {types}>"


# Global instance for easy access: T.MyComponent
T = _TypeAccessor()
