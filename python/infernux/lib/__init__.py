try:
    import ctypes
except ModuleNotFoundError:
    # CPython's Emscripten build intentionally has no dynamic-loader module.
    # All native Player bindings are statically registered by the browser host.
    ctypes = None
import glob
import importlib
import importlib.machinery
import importlib.util
from inspect import isabstract
import os
import sys


lib_dir = os.path.join(os.path.dirname(__file__))
lib_dir = os.path.abspath(lib_dir)
native_dir = lib_dir

_dll_dir_handles = []


def _native_loader_path(path: str) -> str:
    """Use extended Win32 paths only at DLL/import boundaries."""
    absolute = os.path.abspath(path)
    if sys.platform != "win32" or absolute.startswith("\\\\?\\"):
        return absolute
    return "\\\\?\\UNC\\" + absolute[2:] if absolute.startswith("\\\\") else "\\\\?\\" + absolute


def _register_native_search_dir(path: str) -> None:
    if not path or not os.path.isdir(path):
        return

    norm = os.path.abspath(path)
    if norm not in sys.path:
        sys.path.insert(0, norm)

    if sys.platform == "win32":
        handle = os.add_dll_directory(_native_loader_path(norm))
        _dll_dir_handles.append(handle)
    elif sys.platform == "darwin":
        dyld_path = os.environ.get("DYLD_LIBRARY_PATH", "")
        parts = dyld_path.split(":") if dyld_path else []
        if norm not in parts:
            os.environ["DYLD_LIBRARY_PATH"] = norm + ((":" + dyld_path) if dyld_path else "")
    else:
        ld_path = os.environ.get("LD_LIBRARY_PATH", "")
        parts = ld_path.split(":") if ld_path else []
        if norm not in parts:
            os.environ["LD_LIBRARY_PATH"] = norm + ((":" + ld_path) if ld_path else "")


def _register_native_module_override() -> str | None:
    global native_dir

    override = os.environ.get("INFERNUX_NATIVE_MODULE_DIR")
    if not override:
        return None

    native_dir = os.path.abspath(override)
    if not os.path.isdir(native_dir):
        raise ImportError(f"INFERNUX_NATIVE_MODULE_DIR is not a directory: {native_dir}")
    if native_dir not in __path__:
        __path__.insert(0, native_dir)
    _register_native_search_dir(native_dir)
    return native_dir


def _register_default_native_search_dir(override_dir: str | None) -> None:
    """Register the package library directory only when no override is active."""
    if override_dir is None:
        _register_native_search_dir(lib_dir)


def _native_module_candidate(directory: str) -> str:
    for suffix in importlib.machinery.EXTENSION_SUFFIXES:
        candidate = os.path.join(directory, f"_Infernux{suffix}")
        if os.path.isfile(candidate):
            return _native_loader_path(candidate)
    suffixes = ", ".join(importlib.machinery.EXTENSION_SUFFIXES)
    raise ImportError(
        f"No ABI-compatible _Infernux extension found under {directory}; "
        f"expected one of: {suffixes}"
    )


def _load_native_module_from_dir(directory: str):
    """Load the package-qualified native module from an explicit directory."""

    module_name = f"{__name__}._Infernux"
    module_path = _native_module_candidate(directory)
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create an extension loader for {module_path}")

    previous = sys.modules.get(module_name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if previous is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = previous
        raise
    return module


def _load_native_module(override_dir: str | None):
    if override_dir is not None:
        return _load_native_module_from_dir(override_dir)
    if sys.platform == "win32":
        __path__[:] = [_native_loader_path(path) for path in __path__]
    return importlib.import_module(f"{__name__}._Infernux")


def _export_native_module(module) -> None:
    globals()["_Infernux"] = module
    export_names = getattr(module, "__all__", None)
    if export_names is None:
        export_names = [name for name in vars(module) if not name.startswith("_")]
    globals().update({name: getattr(module, name) for name in export_names})


def _iter_dev_native_search_dirs():
    repo_root = os.path.abspath(os.path.join(lib_dir, "..", "..", ".."))
    if lib_dir != os.path.join(repo_root, "python", "infernux", "lib") or not os.path.isfile(
        os.path.join(repo_root, "CMakeLists.txt")
    ):
        return
    build_root = os.path.join(repo_root, "out", "build")
    configs = ("RelWithDebInfo", "Release", "Debug")

    # Preset build trees stage an ABI-complete runtime in python-sync. Prefer
    # the most recently built compatible directory so switching Python ABIs or
    # CMake presets does not require copying binaries into the source package.
    preset_candidates = glob.glob(os.path.join(build_root, "*", "python-sync"))
    for config in configs:
        preset_candidates.extend(
            glob.glob(os.path.join(build_root, "*", config))
        )

    def newest_compatible_module(directory: str) -> float:
        for suffix in importlib.machinery.EXTENSION_SUFFIXES:
            candidate = os.path.join(directory, f"_Infernux{suffix}")
            if os.path.isfile(candidate):
                return os.path.getmtime(candidate)
        return -1.0

    seen = set()
    for candidate in sorted(
        preset_candidates, key=newest_compatible_module, reverse=True
    ):
        normalized = os.path.abspath(candidate)
        if normalized in seen or newest_compatible_module(normalized) < 0:
            continue
        seen.add(normalized)
        yield normalized

_SYSTEM_DLL_CHECKS = (
    ("MSVCP140.dll", "Install or repair the Microsoft Visual C++ Redistributable."),
    ("VCRUNTIME140.dll", "Install or repair the Microsoft Visual C++ Redistributable."),
    ("VCRUNTIME140_1.dll", "Install or repair the Microsoft Visual C++ Redistributable."),
    ("vulkan-1.dll", "Install a current GPU driver or the Vulkan Runtime."),
)

_ENGINE_DLLS = (
    "SDL3.dll",
    "Jolt.dll",
)


def _collect_windows_native_load_hints():
    if sys.platform != "win32":
        return []

    hints = []

    for dll_name, remedy in _SYSTEM_DLL_CHECKS:
        try:
            ctypes.WinDLL(dll_name)
        except OSError:
            hints.append(f"Missing system DLL: {dll_name}. {remedy}")

    if not glob.glob(os.path.join(native_dir, "_Infernux*.pyd")):
        hints.append(f"Missing _Infernux*.pyd under {native_dir}. Reinstall the Infernux wheel.")

    for dll_name in _ENGINE_DLLS:
        full = os.path.join(native_dir, dll_name)
        if not os.path.isfile(full):
            hints.append(f"Missing engine DLL: {dll_name}. Reinstall the Infernux wheel.")
        else:
            try:
                ctypes.WinDLL(_native_loader_path(full))
            except OSError as e:
                hint = (
                    f"Engine DLL present but failed to load: {dll_name} ({e}). "
                    f"A dependency of this DLL may be missing."
                )
                hints.append(hint)

    return hints


def _list_lib_dir_contents():
    try:
        entries = sorted(os.listdir(native_dir))
        dlls = [e for e in entries if e.lower().endswith((".dll", ".pyd", ".so", ".dylib"))]
        return dlls
    except OSError:
        return []


def _raise_native_import_error(exc):
    lines = [
        "Failed to load the Infernux native module.",
        f"Native directory: {native_dir}",
        f"Original error: {exc}",
    ]

    hints = _collect_windows_native_load_hints()
    if hints:
        lines.append("Diagnostic results:")
        lines.extend(f"  - {hint}" for hint in hints)
    elif sys.platform == "darwin":
        if not glob.glob(os.path.join(native_dir, "_Infernux*.so")):
            lines.append(f"Missing _Infernux*.so under {native_dir}. Build the native module first.")
        lines.append(
            "Likely causes: missing Vulkan SDK (MoltenVK), or the native module was not built for this architecture."
        )
    elif sys.platform == "win32":
        lines.append(
            "Likely causes: a missing Vulkan runtime or missing Microsoft Visual C++ runtime DLLs."
        )

    found = _list_lib_dir_contents()
    if found:
        lines.append(f"Native files found in lib directory ({len(found)}):")
        lines.extend(f"  {f}" for f in found)
    else:
        lines.append("WARNING: No native files found in lib directory!")

    raise ImportError("\n".join(lines)) from exc


def _preload_bundled_crt_dlls() -> None:
    """Pre-load MSVC CRT DLLs bundled alongside ``_Infernux.pyd``.

    On machines without a system-wide Visual C++ Redistributable install,
    ``os.add_dll_directory()`` alone is not always sufficient —
    ``_Infernux.pyd`` (and the engine DLLs it depends on) may still fail
    to resolve ``vcruntime140.dll`` / ``msvcp140.dll`` at load time.

    Explicitly loading them via ``ctypes.WinDLL`` before the native module
    guarantees they are resident in the process and the dynamic linker can
    satisfy the dependency.
    """
    if sys.platform != "win32":
        return

    # Order matters: vcruntime first, then msvcp / concrt (they depend
    # on vcruntime).
    _CRT_LOAD_ORDER = (
        "vcruntime140.dll",
        "vcruntime140_1.dll",
        "msvcp140.dll",
        "msvcp140_1.dll",
        "msvcp140_2.dll",
        "msvcp140_atomic_wait.dll",
        "msvcp140_codecvt_ids.dll",
        "concrt140.dll",
    )

    for name in _CRT_LOAD_ORDER:
        full = os.path.join(native_dir, name)
        if os.path.isfile(full):
            try:
                ctypes.WinDLL(_native_loader_path(full))
            except OSError:
                # The native import below owns the final dependency diagnostic.
                pass


_native_override_dir = _register_native_module_override()
_register_default_native_search_dir(_native_override_dir)
_preload_bundled_crt_dlls()

try:
    _native_module = _load_native_module(_native_override_dir)
except (ModuleNotFoundError, ImportError, OSError) as _initial_native_error:
    if _native_override_dir is not None:
        _raise_native_import_error(_initial_native_error)
    _native_module = None
    _last_native_error = _initial_native_error
    for candidate in _iter_dev_native_search_dirs():
        _register_native_search_dir(candidate)
        native_dir = candidate
        _preload_bundled_crt_dlls()
        try:
            _native_module = _load_native_module_from_dir(candidate)
            break
        except (ModuleNotFoundError, ImportError, OSError) as exc:
            _last_native_error = exc
    if _native_module is None:
        _raise_native_import_error(_last_native_error)

_export_native_module(_native_module)
# Cooked programs and runtime libraries belong to the selected binary build,
# including preset builds loaded from a source checkout.
lib_dir = native_dir

from ._Infernux import (
    AssetRegistry, CollisionInfo, GameObject, InvalidNativeObjectError,
    RaycastHit, Scene, Transform, Vector3, quatf,
)

_SceneDocumentReadTicket = _native_module._SceneDocumentReadTicket
_preflight_scene_resource_dependencies = (
    _native_module._preflight_scene_resource_dependencies
)
_collect_scene_resource_dependencies = (
    _native_module._collect_scene_resource_dependencies
)
_schedule_scene_document_read = _native_module._schedule_scene_document_read
_resolve_imported_scene_meshes = _native_module._resolve_imported_scene_meshes
_cook_scene_mesh_artifacts = _native_module._cook_scene_mesh_artifacts
_pump_inline_jobs = _native_module._pump_inline_jobs

# `import *` skips underscore-prefixed names.  Re-export internal C++
# helpers so that `from infernux import lib; lib._cds_register_class`
# works for the Python-side CDS bridge and batch API.
for _internal_name in (
    "_cds_register_class",
    "_cds_retire_class",
    "_cds_register_field",
    "_cds_schema_begin",
    "_cds_schema_prepare_class",
    "_cds_schema_prepare_field",
    "_cds_schema_has_class",
    "_cds_schema_find_class",
    "_cds_schema_get_field_id",
    "_cds_schema_discard_class",
    "_cds_schema_reserve",
    "_cds_schema_alloc",
    "_cds_schema_free",
    "_cds_schema_is_alive",
    "_cds_schema_get",
    "_cds_schema_set",
    "_cds_schema_migrate_slot",
    "_cds_schema_seal",
    "_cds_schema_final_class_id",
    "_cds_schema_commit",
    "_cds_schema_finalize",
    "_cds_schema_rollback",
    "_cds_schema_active",
    "_cds_alloc",
    "_cds_free",
    "_cds_is_alive",
    "_cds_reserve",
    "_cds_capacity",
    "_cds_alive_count",
    "_cds_get",
    "_cds_set",
    "_cds_batch_gather",
    "_cds_batch_scatter",
    "_transform_batch_read",
    "_transform_batch_write",
    "_create_scene_transform_batch_handle",
):
    globals()[_internal_name] = getattr(_native_module, _internal_name)


def _transform_vector_property(native_property):
    def _set(self, value):
        if isinstance(value, (tuple, list)) and len(value) == 3:
            value = Vector3(*map(float, value))
        native_property.fset(self, value)

    return property(native_property.fget, _set, doc=native_property.__doc__)


for _property_name in (
    "position", "local_position", "euler_angles", "local_euler_angles", "local_scale",
):
    setattr(Transform, _property_name, _transform_vector_property(getattr(Transform, _property_name)))


_native_game_object_add_component = GameObject.add_component
_native_game_object_remove_component = GameObject.remove_component
_native_game_object_can_remove_component = GameObject.can_remove_component
_native_game_object_get_remove_component_blockers = GameObject.get_remove_component_blockers
_native_game_object_get_py_component = GameObject.get_py_component
_native_game_object_get_component = GameObject.get_component
_native_game_object_get_components = GameObject.get_components
_native_game_object_get_component_in_children = GameObject.get_component_in_children
_native_game_object_get_component_in_parent = GameObject.get_component_in_parent


def _native_game_object_instantiate(
    original,
    parent=None,
    instantiate_in_world_space=False,
    position=None,
    rotation=None,
):
    scene = parent.scene if parent is not None else original.scene
    if scene is None:
        raise RuntimeError("instantiate(): destination GameObject is detached from a Scene")
    from infernux.engine.component_restore import clone_game_object_transactionally

    return clone_game_object_transactionally(
        scene,
        original,
        parent,
        instantiate_in_world_space=instantiate_in_world_space,
        position=position,
        rotation=rotation,
    )


def _call_native_game_object(method_name: str, native_method, game_object, *args):
    return native_method(game_object, *args)


def _game_object_deserialize_document(self, document, *, remap_local_ids=False):
    """Replace this subtree only after its complete candidate is admitted.

    The target GameObject and Transform retain their logical identities.
    By default, document identities are preserved and its root must match this
    target. Use ``remap_local_ids=True`` for a newly generated graph: positive
    source-local IDs are remapped to fresh child/component identities. Authored
    active/enabled states are retained. No physics step is run by this call.
    """
    from infernux.engine.runtime_dispatch import assert_runtime_owner_thread
    from infernux.components.value_ownership import scene_owner, value_world
    from infernux.engine.component_restore import deserialize_game_object_document_transactionally

    assert_runtime_owner_thread()
    if not isinstance(document, dict):
        raise TypeError("deserialize_document requires an ObjectGraph dictionary")
    if type(remap_local_ids) is not bool:
        raise TypeError("remap_local_ids must be a bool")
    scene = self.scene
    if scene is None:
        raise RuntimeError("deserialize_document requires a GameObject attached to a Scene")
    if not remap_local_ids:
        def require_published_ids(node):
            if "local_id" in node:
                raise ValueError("Source-local object IDs require remap_local_ids=True")
            for child in node.get("children", ()):
                require_published_ids(child)

        require_published_ids(document)
        transform = document.get("transform")
        if (document.get("id") != int(self.id) or not isinstance(transform, dict) or
                transform.get("component_id") != int(self.transform.component_id)):
            raise ValueError("In-place document root identities must match the target; "
                             "use remap_local_ids=True for source-local identities")
    with value_world(scene_owner(scene)):
        return bool(deserialize_game_object_document_transactionally(
            self, document, preserve_document_ids=not remap_local_ids))


def _is_vector3_like(value) -> bool:
    return value is not None and hasattr(value, "x") and hasattr(value, "y") and hasattr(value, "z") and not hasattr(value, "w")


def _is_quat_like(value) -> bool:
    return value is not None and hasattr(value, "x") and hasattr(value, "y") and hasattr(value, "z") and hasattr(value, "w")


def _resolve_game_object_instantiate_source(original):
    if isinstance(original, GameObject):
        return "game_object", original

    from infernux.components.ref_wrappers import GameObjectRef, PrefabRef

    if isinstance(original, PrefabRef):
        return "prefab", original
    if isinstance(original, GameObjectRef):
        return "game_object", original.resolve()

    resolver = getattr(original, "resolve", None)
    if callable(resolver):
        resolved = resolver()
        if isinstance(resolved, GameObject):
            return "game_object", resolved

    return "game_object", None


def _coerce_parent_game_object(parent):
    if parent is None:
        return None
    if isinstance(parent, GameObject):
        return parent

    from infernux.components.ref_wrappers import GameObjectRef

    if isinstance(parent, GameObjectRef):
        return parent.resolve()

    game_object = getattr(parent, "game_object", None)
    if isinstance(game_object, GameObject):
        return game_object

    raise TypeError(
        "instantiate(): parent must be a GameObject, Transform, GameObjectRef, or None"
    )


def _instantiate_prefab_reference(
    prefab_ref,
    parent=None,
    instantiate_in_world_space=False,
    configure_created=None,
):
    guid = str(getattr(prefab_ref, "guid", "") or "").strip()
    if not guid:
        return None

    from infernux.engine.prefab_manager import instantiate_prefab

    registry = AssetRegistry.instance()
    asset_database = registry.get_asset_database() if registry else None
    return instantiate_prefab(
        guid=guid,
        parent=parent,
        asset_database=asset_database,
        instantiate_in_world_space=instantiate_in_world_space,
        configure_created=configure_created,
    )


def _pop_instantiate_world_space(kwargs, default=None):
    if "instantiate_in_world_space" in kwargs and "instantiateInWorldSpace" in kwargs:
        raise TypeError("instantiate(): multiple values for instantiate_in_world_space")
    if "instantiate_in_world_space" in kwargs:
        return kwargs.pop("instantiate_in_world_space")
    return kwargs.pop("instantiateInWorldSpace", default)


def _parse_instantiate_arguments(args, kwargs):
    if len(args) > 3:
        raise TypeError("instantiate(): expected at most 4 arguments including original")

    keyword_names = set(kwargs)
    if "instantiateInWorldSpace" in keyword_names:
        keyword_names.add("instantiate_in_world_space")
    position_rotation_overload = len(args) == 2 and _is_vector3_like(args[0]) and _is_quat_like(args[1])
    positional_names = ()
    if len(args) == 1:
        positional_names = ("parent",)
    elif len(args) == 2:
        positional_names = ("position", "rotation") if position_rotation_overload else ("parent", "instantiate_in_world_space")
    elif len(args) == 3:
        positional_names = ("position", "rotation", "parent")
    for name in positional_names:
        if name in keyword_names:
            raise TypeError(f"instantiate(): multiple values for {name}")

    position = kwargs.pop("position", None)
    rotation = kwargs.pop("rotation", None)
    parent_was_keyword = "parent" in kwargs
    parent = kwargs.pop("parent", None)
    instantiate_in_world_space = _pop_instantiate_world_space(kwargs)
    if kwargs:
        unexpected = ", ".join(sorted(kwargs.keys()))
        raise TypeError(f"instantiate(): unexpected keyword arguments: {unexpected}")

    if len(args) == 1:
        parent = args[0]
        if instantiate_in_world_space is None:
            instantiate_in_world_space = False
    elif len(args) == 2:
        if position_rotation_overload:
            position, rotation = args
        else:
            parent = args[0]
            instantiate_in_world_space = args[1]
    elif len(args) == 3:
        position, rotation, parent = args
        if instantiate_in_world_space is None:
            instantiate_in_world_space = True

    if position is not None and not _is_vector3_like(position):
        raise TypeError("instantiate(): position must be a Vector3")
    if rotation is not None and not _is_quat_like(rotation):
        raise TypeError("instantiate(): rotation must be a quatf")
    if instantiate_in_world_space is None:
        instantiate_in_world_space = not (
            parent_was_keyword
            and position is None
            and rotation is None
        )
    if not isinstance(instantiate_in_world_space, bool):
        raise TypeError("instantiate(): instantiate_in_world_space must be a bool")

    return position, rotation, parent, instantiate_in_world_space


def _game_object_instantiate(original, *args, **kwargs):
    batch_positions = kwargs.pop("positions", None)
    if batch_positions is not None:
        if args:
            raise TypeError("instantiate(): batch positions cannot be combined with positional overloads")
        batch_rotations = kwargs.pop("rotations", None)
        batch_scales = kwargs.pop("scales", None)
        parent_arg = kwargs.pop("parent", None)
        instantiate_in_world_space = _pop_instantiate_world_space(kwargs, True)
        return_objects = kwargs.pop("return_objects", True)
        if kwargs:
            unexpected = ", ".join(sorted(kwargs.keys()))
            raise TypeError(f"instantiate(): unexpected keyword arguments: {unexpected}")
        if not isinstance(instantiate_in_world_space, bool):
            raise TypeError("instantiate(): instantiate_in_world_space must be a bool")
        if not isinstance(return_objects, bool):
            raise TypeError("instantiate(): return_objects must be a bool")

        import numpy as np

        positions = np.ascontiguousarray(batch_positions, dtype=np.float32)
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise TypeError("instantiate(): positions must have shape (N, 3)")
        rotations = None
        if batch_rotations is not None:
            rotations = np.ascontiguousarray(batch_rotations, dtype=np.float32)
            if rotations.shape != (positions.shape[0], 4):
                raise TypeError("instantiate(): rotations must have shape (N, 4) in x, y, z, w order")
        scales = None
        if batch_scales is not None:
            scales = np.ascontiguousarray(batch_scales, dtype=np.float32)
            if scales.shape != (positions.shape[0], 3):
                raise TypeError("instantiate(): scales must have shape (N, 3)")

        parent = _coerce_parent_game_object(parent_arg) if parent_arg is not None else None
        source_kind, source = _resolve_game_object_instantiate_source(original)
        if source_kind == "game_object" and source is None:
            return []

        if source_kind == "game_object":
            destination = parent.scene if parent is not None else source.scene
            has_py = source._has_py_components_in_subtree()
            if has_py:
                from infernux.engine.component_restore import clone_game_objects_transactionally

                result = clone_game_objects_transactionally(
                    destination, source, positions, rotations, scales, parent, instantiate_in_world_space,
                )
                return result if return_objects else len(result)
            result = destination._clone_game_objects(
                source,
                positions,
                rotations,
                scales,
                parent,
                instantiate_in_world_space,
                return_objects,
            )
            return result if isinstance(result, list) or not return_objects else list(result)

        result = []
        for index in range(positions.shape[0]):
            position = Vector3(*map(float, positions[index]))
            rotation = None if rotations is None else quatf(*map(float, rotations[index]))
            local_scale = None if scales is None else Vector3(*map(float, scales[index]))
            scalar_kwargs = {
                "position": position,
                "parent": parent,
                "instantiate_in_world_space": instantiate_in_world_space,
            }
            if rotation is not None:
                scalar_kwargs["rotation"] = rotation
            instance = _game_object_instantiate(original, **scalar_kwargs)
            if instance is None:
                continue
            if local_scale is not None:
                instance.transform.local_scale = local_scale
            result.append(instance)
        return result if return_objects else len(result)

    position, rotation, parent_arg, instantiate_in_world_space = _parse_instantiate_arguments(args, kwargs)
    parent = _coerce_parent_game_object(parent_arg) if parent_arg is not None else None

    def _configure_created(instance):
        if position is not None:
            instance.transform.position = position
        if rotation is not None:
            instance.transform.rotation = rotation

    source_kind, source = _resolve_game_object_instantiate_source(original)
    if source_kind == "prefab":
        instance = _instantiate_prefab_reference(
            source,
            parent,
            instantiate_in_world_space,
            configure_created=_configure_created,
        )
    else:
        if source is None:
            return None
        instance = _call_native_game_object(
            "instantiate",
            _native_game_object_instantiate,
            source,
            parent,
            instantiate_in_world_space,
            position,
            rotation,
        )

    if instance is None:
        return None

    return instance


def _resolve_component_api_types():
    from infernux.components.component import InxComponent
    from infernux.components.builtin_component import BuiltinComponent
    from infernux.components.registry import get_type

    return InxComponent, BuiltinComponent, get_type


def _resolve_builtin_wrapper(component_type):
    _, BuiltinComponent, _ = _resolve_component_api_types()

    if isinstance(component_type, type) and issubclass(component_type, BuiltinComponent):
        return component_type
    if isinstance(component_type, str):
        return BuiltinComponent._builtin_registry.get(component_type)

    cpp_type_name = getattr(component_type, "_cpp_type_name", "")
    if cpp_type_name:
        return BuiltinComponent._builtin_registry.get(cpp_type_name)

    type_name = getattr(component_type, "__name__", "")
    if type_name:
        return BuiltinComponent._builtin_registry.get(type_name)

    return None


def _resolve_python_component_class(component_type):
    InxComponent, BuiltinComponent, get_type = _resolve_component_api_types()

    if isinstance(component_type, type) and issubclass(component_type, InxComponent):
        if issubclass(component_type, BuiltinComponent):
            return None
        from infernux.components.registry import resolve_published_type
        return resolve_published_type(component_type)

    if isinstance(component_type, str):
        component_cls = get_type(component_type)
        if component_cls is not None and not issubclass(component_cls, BuiltinComponent):
            return component_cls

    return None


def _find_python_component_by_name(game_object, type_name: str):
    for component in game_object.get_py_components() or []:
        component_name = getattr(component.__class__, "__name__", "")
        if component_name == type_name or getattr(component, "type_name", "") == type_name:
            return component
    return None


def _find_python_components_by_name(game_object, type_name: str):
    return [
        component
        for component in (game_object.get_py_components() or [])
        if getattr(component.__class__, "__name__", "") == type_name
        or getattr(component, "type_name", "") == type_name
    ]


def _wrap_builtin_component(game_object, wrapper_cls, cpp_component):
    if cpp_component is None:
        return None
    if isabstract(wrapper_cls) or not wrapper_cls._cpp_type_name:
        return _wrap_native_builtin_component(cpp_component)
    return wrapper_cls._get_or_create_wrapper(cpp_component, game_object)


def _wrap_builtin_component_list(game_object, wrapper_cls, cpp_components):
    return [_wrap_builtin_component(game_object, wrapper_cls, component) for component in cpp_components]


def _wrap_native_builtin_component(component):
    """Expose one native result through the authoritative public wrapper cache."""
    if component is None:
        return None
    wrapper_cls = _resolve_builtin_wrapper(type(component))
    if wrapper_cls is None:
        raise TypeError(f"No public builtin wrapper for {type(component).__name__}")
    return wrapper_cls._get_or_create_wrapper(component, component.game_object)


_native_collision_collider = CollisionInfo.collider
_native_raycast_collider = RaycastHit.collider


def _collision_collider(self):
    return _wrap_native_builtin_component(_native_collision_collider.__get__(self))


def _raycast_collider(self):
    return _wrap_native_builtin_component(_native_raycast_collider.__get__(self))


CollisionInfo.collider = property(_collision_collider, doc="The public Collider involved in this contact")
RaycastHit.collider = property(_raycast_collider, doc="The public Collider hit by this query")

_native_collision_rigidbody = CollisionInfo.rigidbody
_native_raycast_rigidbody = RaycastHit.rigidbody


def _collision_rigidbody(self):
    return _wrap_native_builtin_component(_native_collision_rigidbody.__get__(self))


def _raycast_rigidbody(self):
    return _wrap_native_builtin_component(_native_raycast_rigidbody.__get__(self))


CollisionInfo.rigidbody = property(_collision_rigidbody)
RaycastHit.rigidbody = property(_raycast_rigidbody)



_native_scene_main_camera = Scene.main_camera
_get_native_game_camera = Scene.effective_game_camera.fget
_native_scene_active_game_cameras = Scene.active_game_cameras


def _scene_main_camera(self):
    return _wrap_native_builtin_component(_native_scene_main_camera.__get__(self))


def _scene_set_main_camera(self, camera):
    from infernux.components.builtin.camera import Camera as PublicCamera

    if isinstance(camera, PublicCamera):
        camera = camera._require_cpp_component()
    _native_scene_main_camera.__set__(self, camera)


def _scene_effective_game_camera(self):
    return _wrap_native_builtin_component(_get_native_game_camera(self))


def _scene_active_game_cameras(self):
    return [_wrap_native_builtin_component(camera)
            for camera in _native_scene_active_game_cameras.__get__(self)]


Scene.main_camera = property(
    _scene_main_camera, _scene_set_main_camera,
    doc="The explicitly preferred public Camera component for this scene",
)
Scene.effective_game_camera = property(
    _scene_effective_game_camera,
    doc="The preferred active public Camera, or the first active camera by depth",
)
Scene.active_game_cameras = property(
    _scene_active_game_cameras,
    doc="Active public Camera components in stable depth order",
)


def _record_component_dependency(component):
    """A script result creates the same source edge as an obtained service."""
    provider = getattr(component, "_reload_owner", None)
    if provider is not None:
        from infernux.engine.reload.owners import current_owner

        consumer = current_owner()
        if (consumer is not None and consumer.coordinator is not None
                and consumer.coordinator is provider.coordinator
                and consumer.source_owner is not provider.source_owner):
            consumer.coordinator.record_owner_dependency(consumer, provider)
    return component


def _resolve_public_component(component):
    if component is None:
        return None

    py_component_getter = getattr(component, "get_py_component", None)
    if callable(py_component_getter):
        try:
            return _record_component_dependency(py_component_getter())
        except InvalidNativeObjectError:
            return None

    if _resolve_builtin_wrapper(type(component)) is not None:
        return _wrap_native_builtin_component(component)

    return _record_component_dependency(component)


def _unwrap_component_argument(game_object, component):
    native_getter = getattr(component, "_get_bound_native_component", None)
    if callable(native_getter):
        native_component = native_getter()
        if native_component is not None:
            return (native_component, False)

    for py_component in game_object.get_py_components() or []:
        if py_component is component:
            return (component, True)

    return (component, False)


_CONCRETE_BUILTIN_WRAPPERS: dict = {}


def _game_object_add_component(self, component_type):
    if isinstance(component_type, type):
        cpp_type_name = _CONCRETE_BUILTIN_WRAPPERS.get(component_type)
        if cpp_type_name is not None:
            cpp_component = _call_native_game_object(
                "add_component", _native_game_object_add_component, self, cpp_type_name
            )
            if cpp_component is None:
                return None
            return component_type._get_or_create_wrapper(cpp_component, self)

    python_component_cls = _resolve_python_component_class(component_type)
    if python_component_cls is not None:
        return self.add_py_component(python_component_cls())

    builtin_wrapper_cls = _resolve_builtin_wrapper(component_type)
    if builtin_wrapper_cls is not None:
        cpp_type_name = builtin_wrapper_cls._cpp_type_name
        if isabstract(builtin_wrapper_cls) or not cpp_type_name:
            raise TypeError(f"Cannot add abstract component {builtin_wrapper_cls.__name__}")
        if component_type is builtin_wrapper_cls:
            _CONCRETE_BUILTIN_WRAPPERS[builtin_wrapper_cls] = cpp_type_name
        cpp_component = _call_native_game_object(
            "add_component", _native_game_object_add_component, self, cpp_type_name
        )
        return _wrap_builtin_component(self, builtin_wrapper_cls, cpp_component)

    return _call_native_game_object("add_component", _native_game_object_add_component, self, component_type)


def _game_object_get_component(self, component_type):
    if isinstance(component_type, type):
        cpp_type_name = _CONCRETE_BUILTIN_WRAPPERS.get(component_type)
        if cpp_type_name is not None:
            cpp_component = self.get_cpp_component(cpp_type_name)
            if cpp_component is None:
                return None
            return component_type._get_or_create_wrapper(cpp_component, self)

    builtin_wrapper_cls = _resolve_builtin_wrapper(component_type)
    if builtin_wrapper_cls is not None:
        cpp_type_name = builtin_wrapper_cls._cpp_type_name or builtin_wrapper_cls.__name__
        if (
            component_type is builtin_wrapper_cls
            and builtin_wrapper_cls._cpp_type_name
            and not isabstract(builtin_wrapper_cls)
        ):
            _CONCRETE_BUILTIN_WRAPPERS[builtin_wrapper_cls] = builtin_wrapper_cls._cpp_type_name
        cpp_component = self.get_cpp_component(cpp_type_name)
        return _wrap_builtin_component(self, builtin_wrapper_cls, cpp_component)

    if isinstance(component_type, str):
        python_component = _find_python_component_by_name(self, component_type)
        if python_component is not None:
            return _record_component_dependency(python_component)

    python_component_cls = _resolve_python_component_class(component_type)
    if python_component_cls is not None:
        python_component = self.get_py_component(python_component_cls)
        if python_component is not None:
            return python_component

    resolved_type_name = getattr(component_type, "_cpp_type_name", "") or getattr(component_type, "__name__", "")
    if resolved_type_name:
        return _record_component_dependency(
            _call_native_game_object("get_component", _native_game_object_get_component, self, resolved_type_name))

    return _record_component_dependency(
        _call_native_game_object("get_component", _native_game_object_get_component, self, component_type))


def _python_component_matches_type(component, component_type) -> bool:
    try:
        if isinstance(component, component_type):
            return True
    except TypeError:
        return False
    requested_identity = getattr(component_type, "_get_type_guid", None)
    actual_identity = getattr(type(component), "_get_type_guid", None)
    if not callable(requested_identity) or not callable(actual_identity):
        return False
    requested_guid = str(requested_identity() or "")
    return bool(requested_guid) and requested_guid == str(actual_identity() or "")


def _game_object_get_py_component(self, component_type):
    component = _native_game_object_get_py_component(self, component_type)
    if component is not None:
        return _record_component_dependency(component)
    for candidate in self.get_py_components() or ():
        if _python_component_matches_type(candidate, component_type):
            return _record_component_dependency(candidate)
    return None


def _game_object_get_components(self, component_type=None):
    if component_type is None:
        raw_components = _call_native_game_object("get_components", _native_game_object_get_components, self)
        public_components = []
        for component in raw_components or []:
            public_component = _resolve_public_component(component)
            if public_component is not None:
                public_components.append(public_component)
        return public_components

    builtin_wrapper_cls = _resolve_builtin_wrapper(component_type)
    if builtin_wrapper_cls is not None:
        cpp_type_name = builtin_wrapper_cls._cpp_type_name or builtin_wrapper_cls.__name__
        cpp_components = self.get_cpp_components(cpp_type_name)
        return _wrap_builtin_component_list(self, builtin_wrapper_cls, cpp_components)

    if isinstance(component_type, str):
        python_components = _find_python_components_by_name(self, component_type)
        if python_components:
            return [_record_component_dependency(component) for component in python_components]

    python_component_cls = _resolve_python_component_class(component_type)
    if python_component_cls is not None:
        python_components = [
            component
            for component in (self.get_py_components() or [])
            if _python_component_matches_type(component, python_component_cls)
        ]
        if python_components:
            return [_record_component_dependency(component) for component in python_components]

    if isinstance(component_type, str):
        return self.get_cpp_components(component_type)

    type_name = getattr(component_type, "__name__", "")
    if type_name:
        return self.get_cpp_components(type_name)
    return []


def _game_object_get_component_in_children(self, component_type, include_inactive=False):
    result = _call_native_game_object(
        "get_component_in_children",
        _native_game_object_get_component_in_children,
        self,
        component_type,
        include_inactive,
    )
    builtin_wrapper_cls = _resolve_builtin_wrapper(component_type)
    if builtin_wrapper_cls is None and result is not None:
        return _record_component_dependency(result)
    python_component_cls = _resolve_python_component_class(component_type)
    if builtin_wrapper_cls is None and python_component_cls is not None:
        def find_python_component(current):
            if include_inactive or current.is_active_in_hierarchy():
                component = current.get_py_component(python_component_cls)
                if component is not None:
                    return component
            for child in current.get_children() or ():
                component = find_python_component(child)
                if component is not None:
                    return component
            return None

        return find_python_component(self)
    if builtin_wrapper_cls is None:
        return None
    result_game_object = getattr(result, "game_object", self)
    return _wrap_builtin_component(result_game_object, builtin_wrapper_cls, result)


def _game_object_get_component_in_parent(self, component_type, include_inactive=False):
    result = _call_native_game_object(
        "get_component_in_parent",
        _native_game_object_get_component_in_parent,
        self,
        component_type,
        include_inactive,
    )
    builtin_wrapper_cls = _resolve_builtin_wrapper(component_type)
    if builtin_wrapper_cls is None and result is not None:
        return _record_component_dependency(result)
    python_component_cls = _resolve_python_component_class(component_type)
    if builtin_wrapper_cls is None and python_component_cls is not None:
        current = self
        while current is not None:
            if include_inactive or current.is_active_in_hierarchy():
                component = current.get_py_component(python_component_cls)
                if component is not None:
                    return component
            current = current.get_parent()
        return None
    if builtin_wrapper_cls is None:
        return None
    result_game_object = getattr(result, "game_object", self)
    return _wrap_builtin_component(result_game_object, builtin_wrapper_cls, result)


def _game_object_remove_component(self, component):
    unwrapped_component, is_python_component = _unwrap_component_argument(self, component)
    if is_python_component:
        return self.remove_py_component(unwrapped_component)
    return _call_native_game_object("remove_component", _native_game_object_remove_component, self, unwrapped_component)


def _game_object_can_remove_component(self, component):
    unwrapped_component, is_python_component = _unwrap_component_argument(self, component)
    if is_python_component:
        return True
    return _call_native_game_object(
        "can_remove_component", _native_game_object_can_remove_component, self, unwrapped_component
    )


def _game_object_get_remove_component_blockers(self, component):
    unwrapped_component, is_python_component = _unwrap_component_argument(self, component)
    if is_python_component:
        return []
    return _call_native_game_object(
        "get_remove_component_blockers",
        _native_game_object_get_remove_component_blockers,
        self,
        unwrapped_component,
    )


def _game_object_try_get_component(self, component_type):
    component = _game_object_get_component(self, component_type)
    return (component is not None, component)


def _game_object_get_components_in_children(self, component_type=None, include_inactive=False):
    results = []

    def _collect(current):
        if not include_inactive and not current.is_active_in_hierarchy():
            return
        results.extend(_game_object_get_components(current, component_type))
        for child in current.get_children() or ():
            _collect(child)

    _collect(self)
    return results


def _game_object_get_components_in_parent(self, component_type=None, include_inactive=False):
    results = []
    current = self
    while current is not None:
        if include_inactive or current.is_active_in_hierarchy():
            results.extend(_game_object_get_components(current, component_type))
        current = current.get_parent()
    return results


GameObject.add_component = _game_object_add_component
GameObject.remove_component = _game_object_remove_component
GameObject.can_remove_component = _game_object_can_remove_component
GameObject.get_remove_component_blockers = _game_object_get_remove_component_blockers
GameObject.get_py_component = _game_object_get_py_component
GameObject.get_component = _game_object_get_component
GameObject.try_get_component = _game_object_try_get_component
GameObject.get_components = _game_object_get_components
GameObject.get_component_in_children = _game_object_get_component_in_children
GameObject.get_components_in_children = _game_object_get_components_in_children
GameObject.get_component_in_parent = _game_object_get_component_in_parent
GameObject.get_components_in_parent = _game_object_get_components_in_parent
GameObject.instantiate = staticmethod(_game_object_instantiate)
GameObject.deserialize_document = _game_object_deserialize_document


def _game_object_self_alias(self):
    object_id = int(getattr(self, "id", 0) or 0)
    if object_id <= 0:
        return None
    return self


GameObject.game_object = property(
    _game_object_self_alias,
    doc="Unity-style self alias so GameObject fields can be accessed via .game_object.",
)
