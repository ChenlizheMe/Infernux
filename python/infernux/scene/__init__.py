"""
Infernux Scene Utilities — Unity-style static query API.

Provides top-level helper classes for finding GameObjects by tag/layer,
plus LayerMask utilities for constructing bitmasks, and a SceneManager
for loading scenes by name or build index (aligned with Unity's
``UnityEngine.SceneManagement.SceneManager``).

Example:
    from infernux.scene import GameObjectQuery, LayerMask, SceneManager

    player = GameObjectQuery.find_with_tag("Player")
    enemies = GameObjectQuery.find_game_objects_with_tag("Enemy")
    ui_objects = GameObjectQuery.find_game_objects_in_layer(5)

    mask = LayerMask.get_mask("Default", "Water")

    # Load a scene by build index or name
    SceneManager.load_scene(0)
    SceneManager.load_scene("MainMenu")

    # Get the active scene
    scene = SceneManager.get_active_scene()
"""

import os
from enum import Enum
from typing import Union, Optional, List

from infernux.lib import SceneManager as _NativeSceneManager, TagLayerManager
from infernux.debug import Debug


class GameObjectQuery:
    """
    Static helper methods for Unity-style GameObject queries.
    
    Operates on the shared World formed by every loaded scene.
    """

    @staticmethod
    def find(name: str):
        """Find a GameObject by name across loaded scenes."""
        return _NativeSceneManager.instance().find_runtime_object(name)

    @staticmethod
    def find_with_tag(tag: str):
        """Find the first GameObject with a given tag across loaded scenes."""
        return _NativeSceneManager.instance().find_runtime_object_with_tag(tag)

    @staticmethod
    def find_game_objects_with_tag(tag: str) -> list:
        """Find all GameObjects with a given tag across loaded scenes."""
        return _NativeSceneManager.instance().find_runtime_objects_with_tag(tag)

    @staticmethod
    def find_game_objects_in_layer(layer: int) -> list:
        """Find all GameObjects in a given layer across loaded scenes."""
        return _NativeSceneManager.instance().find_runtime_objects_in_layer(layer)

    @staticmethod
    def find_by_id(object_id: int):
        """Find a GameObject by its unique ID."""
        return _NativeSceneManager.instance().find_runtime_object_by_id(object_id)


class LayerMask:
    """
    Unity-style layer mask utilities.
    
    Layers are integers 0-31. A LayerMask is a 32-bit bitmask where
    bit N corresponds to layer N.
    
    Example:
        mask = LayerMask.get_mask("Default", "Water", "UI")
        if mask & LayerMask.get_mask("Default"):
            print("Default layer is in the mask")
    """

    @staticmethod
    def get_mask(*layer_names: str) -> int:
        """Create a layer mask from one or more layer names."""
        mgr = TagLayerManager.instance()
        mask = 0
        for name in layer_names:
            idx = mgr.get_layer_by_name(name)
            if idx >= 0:
                mask |= (1 << idx)
        return mask

    @staticmethod
    def layer_to_name(layer: int) -> str:
        """Convert a layer index to its name."""
        return TagLayerManager.instance().get_layer_name(layer)

    @staticmethod
    def name_to_layer(name: str) -> int:
        """Convert a layer name to its index (-1 if not found)."""
        return TagLayerManager.instance().get_layer_by_name(name)


# ---------------------------------------------------------------------------
# SceneManager — Unity-aligned scene loading & query API
# ---------------------------------------------------------------------------

class LoadSceneMode(Enum):
    """Whether a scene replaces the active scene or joins the loaded World."""

    SINGLE = "single"
    ADDITIVE = "additive"


class RuntimeSceneLoadState:
    def __init__(self):
        self._pending_scene_load = None  # resolved file path
        self._pending_scene_load_mode = LoadSceneMode.SINGLE
        self._active_scene_transaction = None
        self._active_scene_load_path = None
        self._active_scene_load_mode = LoadSceneMode.SINGLE
        self._active_scene_target = None
        self._active_scene_file_manager = None
        self._active_scene_wait_for_ready = False
        self._active_scene_hold_for_activation = False
        self._held_scene_last_service = None
        self._scene_load_generation = 0
        self._active_scene_load_generation = 0
        self._runtime_scene_service = None


_AUTHOR_SCENE_LOAD_STATE = RuntimeSceneLoadState()


class SceneManager:
    """
    Unity-style scene management API, aligned with
    ``UnityEngine.SceneManagement.SceneManager``.

    Scenes must first be added to the build list via the Build Settings panel.
    At runtime (play mode), use this class to load scenes by name or build
    index.

    Scene loading during play mode is **deferred** to the end of the current
    frame (just like Unity's ``SceneManager.LoadScene``).  This prevents
    crashes caused by modifying the scene hierarchy while C++ is iterating
    over it during lifecycle callbacks (``Start``/``Update``).

    Example::

        from infernux.scene import SceneManager

        # Load by build index
        SceneManager.load_scene(0)

    # Load by scene name (filename without extension)
    SceneManager.load_scene("Level_01")

    # Prepare in the background, then switch at a safe frame boundary
    SceneManager.wait_for_load_scene("Level_02")

        # Get the active scene
        scene = SceneManager.get_active_scene()

        # Query available scenes
        print(SceneManager.scene_count)
        for i, name in enumerate(SceneManager.get_all_scene_names()):
            print(f"  {i}: {name}")
    """

    @staticmethod
    def _load_state():
        from infernux.engine.runtime_worlds import current_world_runtime
        domain = current_world_runtime()
        return domain.scene_loads if domain is not None else _AUTHOR_SCENE_LOAD_STATE

    @staticmethod
    def _coerce_load_mode(mode) -> LoadSceneMode:
        if isinstance(mode, LoadSceneMode):
            return mode
        try:
            return LoadSceneMode(str(mode).strip().lower())
        except ValueError as exc:
            raise ValueError("mode must be LoadSceneMode.SINGLE or LoadSceneMode.ADDITIVE") from exc

    @staticmethod
    def install_runtime_service(service) -> None:
        """Install the packaged Player scene owner."""
        if service is None:
            raise ValueError("runtime scene service is required")
        SceneManager._load_state()._runtime_scene_service = service

    @staticmethod
    def remove_runtime_service(service) -> None:
        if SceneManager._load_state()._runtime_scene_service is service:
            SceneManager._load_state()._runtime_scene_service = None

    # ------------------------------------------------------------------
    # Unity-aligned API
    # ------------------------------------------------------------------

    active_scene = None  # overwritten by the property below

    class _ActiveSceneDescriptor:
        """Static property descriptor — ``SceneManager.active_scene``."""
        def __get__(self, obj, objtype=None):
            return _NativeSceneManager.instance().get_active_scene()

    active_scene = _ActiveSceneDescriptor()

    @staticmethod
    def get_active_scene():
        """Return the currently active Scene (Unity: ``SceneManager.GetActiveScene()``)."""
        return _NativeSceneManager.instance().get_active_scene()

    @staticmethod
    def get_scene_by_name(name: str):
        """Return a currently loaded scene by name."""
        return _NativeSceneManager.instance().get_scene(str(name))

    @staticmethod
    def get_scene_by_world_id(world_id: int):
        """Return a loaded scene by its stable runtime World identity."""
        return _NativeSceneManager.instance().get_scene_by_world_id(int(world_id))

    @staticmethod
    def get_scene_by_build_index(build_index: int):
        """Return the loaded scene corresponding to a build-list entry."""
        scenes = SceneManager._load_build_list()
        if 0 <= build_index < len(scenes):
            display_path = SceneManager._build_scene_display_path(scenes[build_index])
            name = os.path.splitext(os.path.basename(display_path))[0]
            return _NativeSceneManager.instance().get_scene(name)
        return None

    @staticmethod
    def get_scene_at(index: int):
        """Return a scene from the current loaded-scene list."""
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            return None
        return _NativeSceneManager.instance().get_scene_at(index)

    @staticmethod
    def set_active_scene(scene) -> None:
        """Select the loaded Scene that receives newly authored objects."""
        runtime_service = SceneManager._load_state()._runtime_scene_service
        if runtime_service is not None:
            runtime_service.set_active_scene(scene)
            return
        from infernux.engine.scene_manager import SceneFileManager

        scene_files = SceneFileManager.instance()
        if scene_files is not None and scene_files.is_loading:
            raise RuntimeError("cannot change the active Scene during an editor scene transaction")
        if scene_files is not None and scene_files.document_id_for_scene(scene):
            if not scene_files.activate_loaded_scene(scene):
                raise RuntimeError("failed to activate the Scene authoring document")
            return
        _NativeSceneManager.instance().set_active_scene(scene)

    @staticmethod
    def unload_scene(scene) -> None:
        """Unload one resident Scene without changing the others."""
        runtime_service = SceneManager._load_state()._runtime_scene_service
        if runtime_service is not None:
            runtime_service.unload_scene(scene)
            return
        from infernux.engine.scene_manager import SceneFileManager

        scene_files = SceneFileManager.instance()
        native = _NativeSceneManager.instance()
        if scene_files is not None:
            if scene_files.is_loading:
                raise RuntimeError("cannot unload a Scene during an editor scene transaction")
            # The world identifies its editor document until native destruction.
            scene_files.unregister_loaded_scene(scene)
        native.unload_scene(scene)
        if scene_files is not None:
            active = native.get_active_scene()
            if active is not None and scene_files.document_id_for_scene(active):
                scene_files.activate_loaded_scene(active)

    @staticmethod
    def move_game_object_to_scene(game_object, destination) -> None:
        """Move a root hierarchy to another loaded Scene without cloning it."""
        _NativeSceneManager.instance().move_game_object_to_scene(game_object, destination)

    # ------------------------------------------------------------------
    # Scene loading
    # ------------------------------------------------------------------

    @staticmethod
    def _load_build_list() -> List[str]:
        """Return build scene GUIDs in Player, resolved paths in Editor."""
        from infernux.engine.build_settings import (
            load_build_settings,
            normalize_build_settings,
        )

        scene_guids = list(
            normalize_build_settings(load_build_settings())["scene_guids"]
        )
        if SceneManager._load_state()._runtime_scene_service is not None:
            return scene_guids
        from infernux.core.assets import AssetManager

        database = AssetManager.require_asset_database()
        return [
            str(database.get_path_from_guid(guid) or "")
            for guid in scene_guids
        ]

    @staticmethod
    def _build_scene_display_path(identity: str) -> str:
        if SceneManager._load_state()._runtime_scene_service is None:
            return identity
        # A packaged Player has no authoring AssetDatabase.  Resolve the
        # display/source alias from its immutable runtime catalog so Unity-
        # style name and filename loads remain usable without scanning Assets.
        runtime_catalog = getattr(SceneManager._load_state()._runtime_scene_service, "_runtime_catalog", None)
        source_path_for_guid = getattr(runtime_catalog, "source_path_for_guid", None)
        if callable(source_path_for_guid):
            source_path = str(source_path_for_guid(identity) or "")
            if source_path:
                return source_path
        from infernux.core.assets import AssetManager

        return str(
            AssetManager.require_asset_database().get_path_from_guid(identity) or ""
        )

    @staticmethod
    def _resolve_build_scene(reference: str, scenes: List[str]) -> Optional[str]:
        """Resolve a Unity-style scene name, filename, or project path."""
        from infernux.engine.path_utils import portable_path, relative_path, same_path
        from infernux.engine.project_context import get_project_root

        value = str(reference or "").strip()
        if not value:
            return None
        if value in scenes:
            return value

        root = get_project_root()
        target = portable_path(value).casefold()
        path_reference = "/" in target or os.path.isabs(value)

        if path_reference:
            if root:
                absolute_target = value if os.path.isabs(value) else os.path.join(root, value)
                for candidate in scenes:
                    display_path = SceneManager._build_scene_display_path(candidate)
                    if display_path and same_path(display_path, absolute_target):
                        return candidate

            for candidate in scenes:
                display_path = SceneManager._build_scene_display_path(candidate)
                candidate_keys = {portable_path(display_path).casefold()}
                if root:
                    try:
                        candidate_keys.add(relative_path(display_path, root).casefold())
                    except ValueError:
                        pass
                if target in candidate_keys:
                    return candidate
            return None

        target_filename = os.path.basename(value).casefold()
        target_has_extension = target_filename.endswith(".scene")
        for candidate in scenes:
            display_path = SceneManager._build_scene_display_path(candidate)
            filename = os.path.basename(display_path).casefold()
            if target_has_extension:
                if filename == target_filename:
                    return candidate
            elif os.path.splitext(filename)[0] == target_filename:
                return candidate
        return None

    @staticmethod
    def _resolve_load_path(scene: Union[int, str]) -> Optional[str]:
        """Resolve and validate one public scene-load request."""
        scenes = SceneManager._load_build_list()
        runtime = SceneManager._load_state()._runtime_scene_service
        if isinstance(scene, str) and runtime is not None:
            scenes.extend(getattr(runtime, "additional_scene_guids", ()))
        if not scenes:
            Debug.log_warning("SceneManager: Build list is empty.")
            return None

        path: Optional[str] = None

        if isinstance(scene, int):
            if 0 <= scene < len(scenes):
                path = scenes[scene]
            else:
                Debug.log_warning(
                    f"SceneManager: Build index {scene} out of range "
                    f"(0..{len(scenes) - 1})."
                )
                return None
        elif isinstance(scene, str):
            path = SceneManager._resolve_build_scene(scene, scenes)
            if path is None:
                Debug.log_warning(
                    f"SceneManager: Scene '{scene}' is unavailable."
                )
                return None
        else:
            Debug.log_warning("SceneManager: scene must be int or str.")
            return None

        # The Player service resolves the selected identity to its cooked scene.
        if runtime is not None:
            return path

        # Validate authoring file exists.
        if not os.path.isfile(path):
            Debug.log_warning(f"SceneManager: Scene file not found: {path}")
            return None
        return path

    @staticmethod
    def load_scene(
        scene: Union[int, str], mode: LoadSceneMode = LoadSceneMode.SINGLE
    ) -> bool:
        """Load a built scene or a scene from published Player content.

        During play mode the request starts at the next safe frame boundary.
        Use :meth:`wait_for_load_scene` when the scene should begin preparing
        immediately while the current scene keeps running.
        """
        import time
        requested_ns = time.perf_counter_ns()
        load_mode = SceneManager._coerce_load_mode(mode)
        path = SceneManager._resolve_load_path(scene)
        if path is None:
            return False

        runtime_service = SceneManager._load_state()._runtime_scene_service
        if runtime_service is not None:
            from infernux.engine.player_log import profile_scene_request
            if load_mode is LoadSceneMode.SINGLE:
                accepted = bool(runtime_service.request_load(path))
            else:
                accepted = bool(runtime_service.request_load(path, mode=load_mode.value))
            profile_scene_request("load", requested_ns, runtime_service, target=path, mode=load_mode.value,
                                  accepted=accepted)
            return accepted

        # --- Defer during play mode to avoid invalidating C++ iterators ---
        if SceneManager._is_in_play_mode():
            generation = SceneManager._begin_scene_load_request()
            if generation is None:
                return False
            SceneManager._load_state()._pending_scene_load = path
            SceneManager._load_state()._pending_scene_load_mode = load_mode
            return True

        # --- Not in play mode: load immediately (editor double-click, etc.) ---
        return SceneManager._do_load(path, mode=load_mode)

    @staticmethod
    def wait_for_load_scene(
        scene: Union[int, str], mode: LoadSceneMode = LoadSceneMode.SINGLE
    ) -> bool:
        """Prepare a scene in the background and switch when it is ready.

        File IO and native document validation begin immediately on the engine
        JobSystem. The current scene remains active until the prepared document
        reaches a safe frame boundary, where resource/script preflight and the
        final scene replacement are completed transactionally. ``Awake`` and
        ``Start`` therefore never run on a worker thread.

        The method is intentionally non-blocking; ``True`` means preparation
        was accepted. Use :meth:`is_scene_load_pending` to observe completion.
        Outside Play mode it behaves like :meth:`load_scene`.
        """
        import time
        requested_ns = time.perf_counter_ns()
        load_mode = SceneManager._coerce_load_mode(mode)
        path = SceneManager._resolve_load_path(scene)
        if path is None:
            return False

        runtime_service = SceneManager._load_state()._runtime_scene_service
        if runtime_service is not None:
            from infernux.engine.player_log import profile_scene_request
            if load_mode is LoadSceneMode.SINGLE:
                accepted = bool(runtime_service.request_prepared_load(path))
            else:
                accepted = bool(runtime_service.request_prepared_load(path, mode=load_mode.value))
            profile_scene_request("load_prepared", requested_ns, runtime_service, target=path,
                                  mode=load_mode.value, accepted=accepted)
            return accepted

        if not SceneManager._is_in_play_mode():
            return SceneManager._do_load(path, mode=load_mode)
        generation = SceneManager._begin_scene_load_request()
        if generation is None:
            return False
        return SceneManager._start_runtime_load(
            path, wait_for_ready=True, generation=generation, mode=load_mode
        )

    @staticmethod
    def prepare_scene(
        scene: Union[int, str], mode: LoadSceneMode = LoadSceneMode.SINGLE,
        *, preload_modules: tuple[str, ...] = (),
    ) -> bool:
        """Prepare a scene while the current scene remains active.

        Reading and preflight advance in the background. Call
        :meth:`activate_prepared_scene` when ready to publish the prepared scene.
        Optional absolute module names are imported in order on the owning
        World before component construction, with a yield between expensive
        imports. Use declaration-only modules. Like normal imports, completed
        modules stay in the World cache if the transition is cancelled.
        """
        if not isinstance(preload_modules, (tuple, list)):
            raise TypeError("preload_modules must be a sequence of absolute module names")
        preload_modules = tuple(preload_modules)
        if any(not isinstance(name, str) or not name or name.startswith(".") for name in preload_modules):
            raise ValueError("preload_modules requires non-empty absolute module names")
        import time
        requested_ns = time.perf_counter_ns()
        load_mode = SceneManager._coerce_load_mode(mode)
        path = SceneManager._resolve_load_path(scene)
        if path is None:
            return False

        runtime_service = SceneManager._load_state()._runtime_scene_service
        if runtime_service is not None:
            from infernux.engine.player_log import profile_scene_request
            kwargs = {"hold_for_activation": True}
            if preload_modules:
                kwargs["preload_modules"] = preload_modules
            if load_mode is LoadSceneMode.ADDITIVE:
                kwargs["mode"] = load_mode.value
            accepted = bool(runtime_service.request_prepared_load(path, **kwargs))
            profile_scene_request("prepare", requested_ns, runtime_service, target=path, mode=load_mode.value,
                                  accepted=accepted)
            return accepted

        if not SceneManager._is_in_play_mode():
            return False
        generation = SceneManager._begin_scene_load_request()
        if generation is None:
            return False
        return SceneManager._start_runtime_load(
            path,
            wait_for_ready=True,
            hold_for_activation=True,
            preload_modules=preload_modules,
            generation=generation,
            mode=load_mode,
        )

    @staticmethod
    def is_scene_prepared() -> bool:
        """Return whether a held scene transaction is ready to publish."""
        runtime_service = SceneManager._load_state()._runtime_scene_service
        if runtime_service is not None:
            return bool(runtime_service.is_prepared)
        transaction = SceneManager._load_state()._active_scene_transaction
        return bool(
            SceneManager._load_state()._active_scene_hold_for_activation
            and transaction is not None
            and getattr(transaction, "status", "") == "ready_to_commit"
        )

    @staticmethod
    def cancel_prepared_scene() -> bool:
        """Release a held preparation without disturbing an activated or ordinary load."""
        state = SceneManager._load_state()
        service = state._runtime_scene_service
        if service is not None:
            return service.cancel_prepared_load()
        if not state._active_scene_hold_for_activation:
            return False
        return SceneManager._begin_scene_load_request() is not None

    @staticmethod
    def activate_prepared_scene() -> bool:
        """Publish the scene previously prepared by :meth:`prepare_scene`."""
        import time
        requested_ns = time.perf_counter_ns()
        runtime_service = SceneManager._load_state()._runtime_scene_service
        if runtime_service is not None:
            from infernux.engine.player_log import profile_scene_request
            accepted = bool(runtime_service.activate_prepared_load())
            profile_scene_request("activate", requested_ns, runtime_service, accepted=accepted)
            return accepted
        if not SceneManager.is_scene_prepared():
            return False
        SceneManager._load_state()._active_scene_hold_for_activation = False
        return True

    @staticmethod
    def _is_in_play_mode() -> bool:
        """Check whether the engine is currently in play mode.

        The editor owns this state through ``PlayModeManager``. Packaged
        Players intentionally do not construct that editor service, so the
        native scene manager is the authoritative fallback there.
        """
        if SceneManager._load_state()._runtime_scene_service is not None:
            return bool(_NativeSceneManager.instance().is_playing())
        from infernux.engine.play_mode import PlayModeManager, PlayModeState
        pm = PlayModeManager.instance()
        if pm is not None:
            return pm.state != PlayModeState.EDIT
        return bool(_NativeSceneManager.instance().is_playing())

    @staticmethod
    def _do_load(
        path: str, *, mode: LoadSceneMode = LoadSceneMode.SINGLE
    ) -> bool:
        """Perform the actual scene file load (must be called outside C++ iteration)."""
        load_mode = SceneManager._coerce_load_mode(mode)
        runtime_service = SceneManager._load_state()._runtime_scene_service
        if runtime_service is not None:
            if load_mode is LoadSceneMode.SINGLE:
                return bool(runtime_service.load_initial(path))
            return bool(runtime_service.load_initial(path, mode=load_mode.value))
        # Use the editor SceneFileManager if available (handles Python component
        # restore, etc.), otherwise fall back to raw C++ _NativeSceneManager.
        from infernux.engine.scene_manager import SceneFileManager
        sfm = SceneFileManager.instance()
        if sfm and load_mode is LoadSceneMode.SINGLE:
            return sfm.open_scene(path)
        if sfm and load_mode is LoadSceneMode.ADDITIVE:
            return sfm.load_scene_additive_immediate(path)

        # Runtime/current-schema path. Python component validation must happen
        # before the native staging graph commits.
        sm = _NativeSceneManager.instance()
        active = sm.get_active_scene()
        if load_mode is LoadSceneMode.ADDITIVE:
            target = sm.create_scene(os.path.splitext(os.path.basename(path))[0])
        else:
            target = active or sm.create_scene("Scene")
        from infernux.lib import AssetRegistry
        asset_database = AssetRegistry.instance().get_asset_database()
        from infernux.engine.scene_document_transaction import SceneDocumentTransaction
        transaction = SceneDocumentTransaction(
            target,
            path=path,
            asset_database=asset_database,
            clear_registries=load_mode is LoadSceneMode.SINGLE,
            before_commit=(
                getattr(sm, "prepare_active_scene_replacement", None)
                if load_mode is LoadSceneMode.SINGLE
                else None
            ),
        )
        loaded = transaction.run_to_completion(raise_on_failure=False)
        if not loaded:
            if load_mode is LoadSceneMode.ADDITIVE:
                sm.unload_scene(target)
            Debug.log_warning(f"SceneManager: failed to load {path}: {transaction.error}")
            return False
        if load_mode is LoadSceneMode.SINGLE:
            SceneManager._unload_other_scenes(target)
        return True

    @staticmethod
    def _unload_other_scenes(kept_scene) -> None:
        """Finish a successful Single load by retiring every other Scene."""
        sm = _NativeSceneManager.instance()
        kept_world = int(kept_scene.world_id) if kept_scene is not None else 0
        for index in range(int(sm.scene_count) - 1, -1, -1):
            scene = sm.get_scene_at(index)
            if scene is not None and int(scene.world_id) != kept_world:
                sm.unload_scene(scene)
        if kept_scene is not None:
            sm.set_active_scene(kept_scene)

    @staticmethod
    def _create_runtime_load_transaction(
        path: str, *, mode: LoadSceneMode = LoadSceneMode.SINGLE
    ):
        """Create a transaction without changing the live scene."""
        from infernux.engine.scene_manager import SceneFileManager

        load_mode = SceneManager._coerce_load_mode(mode)
        sfm = SceneFileManager.instance()
        if sfm is not None and load_mode is LoadSceneMode.SINGLE:
            # A running World loads against its accepted script publication.
            # The editor's source watcher owns updates to that publication.
            return (
                sfm._create_open_scene_transaction(
                    path, publish_disk_scripts=False, interactive=False
                ),
                sfm,
                None,
            )

        sm = _NativeSceneManager.instance()
        if load_mode is LoadSceneMode.ADDITIVE:
            scene = sm.create_scene(os.path.splitext(os.path.basename(path))[0])
        else:
            scene = sm.get_active_scene()
            if scene is None:
                scene = sm.create_scene("Scene")
        from infernux.lib import AssetRegistry
        from infernux.engine.scene_document_transaction import SceneDocumentTransaction

        asset_database = AssetRegistry.instance().get_asset_database()
        return (
            SceneDocumentTransaction(
                scene,
                path=path,
                asset_database=asset_database,
                clear_registries=load_mode is LoadSceneMode.SINGLE,
                interactive=False,
                publish_disk_scripts=False,
                before_commit=(
                    getattr(sm, "prepare_active_scene_replacement", None)
                    if load_mode is LoadSceneMode.SINGLE
                    else None
                ),
            ),
            None,
            scene if load_mode is LoadSceneMode.ADDITIVE else None,
        )

    @staticmethod
    def _clear_runtime_load_state() -> None:
        SceneManager._load_state()._pending_scene_load = None
        SceneManager._load_state()._pending_scene_load_mode = LoadSceneMode.SINGLE
        SceneManager._load_state()._active_scene_transaction = None
        SceneManager._load_state()._active_scene_load_path = None
        SceneManager._load_state()._active_scene_load_mode = LoadSceneMode.SINGLE
        SceneManager._load_state()._active_scene_target = None
        SceneManager._load_state()._active_scene_file_manager = None
        SceneManager._load_state()._active_scene_wait_for_ready = False
        SceneManager._load_state()._active_scene_hold_for_activation = False
        SceneManager._load_state()._active_scene_load_generation = 0
        SceneManager._load_state()._held_scene_last_service = None

    @staticmethod
    def _is_runtime_load_transaction_complete(transaction) -> bool:
        """Return terminal state without requiring the concrete transaction type."""
        complete = getattr(transaction, "is_complete", None)
        if complete is not None:
            return bool(complete() if callable(complete) else complete)
        return str(getattr(transaction, "status", "")).strip().lower() in {
            "completed",
            "failed",
            "cancelled",
        }

    @staticmethod
    def _begin_scene_load_request() -> Optional[int]:
        """Supersede unfinished preparation and return the newest request token."""
        transaction = SceneManager._load_state()._active_scene_transaction
        if transaction is not None and not SceneManager._is_runtime_load_transaction_complete(
            transaction
        ):
            try:
                if not transaction.cancel():
                    Debug.log_warning(
                        "SceneManager: the active scene transaction is already committing."
                    )
                    return None
                SceneManager._discard_active_additive_target()
            except Exception as exc:
                Debug.log_error(f"SceneManager: failed to cancel stale scene load: {exc}")
                return None
        SceneManager._clear_runtime_load_state()
        SceneManager._load_state()._scene_load_generation += 1
        return SceneManager._load_state()._scene_load_generation

    @staticmethod
    def _discard_active_additive_target() -> None:
        if SceneManager._load_state()._active_scene_load_mode is not LoadSceneMode.ADDITIVE:
            return
        target = SceneManager._load_state()._active_scene_target
        if target is not None:
            _NativeSceneManager.instance().unload_scene(target)
        SceneManager._load_state()._active_scene_target = None

    @staticmethod
    def _start_runtime_load(
        path: str,
        *,
        wait_for_ready: bool,
        hold_for_activation: bool = False,
        preload_modules: tuple[str, ...] = (),
        generation: Optional[int] = None,
        mode: LoadSceneMode = LoadSceneMode.SINGLE,
    ) -> bool:
        """Start background preparation now; live-scene mutation happens later."""
        if generation is None:
            generation = SceneManager._load_state()._scene_load_generation
        if generation != SceneManager._load_state()._scene_load_generation:
            return False
        load_mode = SceneManager._coerce_load_mode(mode)
        target = None
        try:
            created = (
                SceneManager._create_runtime_load_transaction(path)
                if load_mode is LoadSceneMode.SINGLE
                else SceneManager._create_runtime_load_transaction(path, mode=load_mode)
            )
            if len(created) == 2:
                transaction, sfm = created
                target = None
            else:
                transaction, sfm, target = created
            if transaction is None:
                if target is not None:
                    _NativeSceneManager.instance().unload_scene(target)
                return False
            if preload_modules:
                transaction.start(preload_modules=preload_modules)
            else:
                transaction.start()
        except Exception as exc:
            if target is not None:
                _NativeSceneManager.instance().unload_scene(target)
            Debug.log_error(f"SceneManager: failed to start scene load: {exc}")
            return False
        SceneManager._load_state()._active_scene_transaction = transaction
        SceneManager._load_state()._active_scene_load_path = path
        SceneManager._load_state()._active_scene_load_mode = load_mode
        SceneManager._load_state()._active_scene_target = target
        SceneManager._load_state()._active_scene_file_manager = sfm
        SceneManager._load_state()._active_scene_wait_for_ready = bool(wait_for_ready)
        SceneManager._load_state()._active_scene_hold_for_activation = bool(hold_for_activation)
        SceneManager._load_state()._active_scene_load_generation = generation
        return True

    @staticmethod
    def process_pending_load():
        """Process a deferred scene load if one is pending.

        Called by ``PlayModeManager.tick()`` once per frame, after C++
        lifecycle calls (Update / LateUpdate / EndFrame) have finished.
        """
        runtime_service = SceneManager._load_state()._runtime_scene_service
        if runtime_service is not None:
            runtime_service.process_pending_load()
            return

        transaction = SceneManager._load_state()._active_scene_transaction
        if transaction is None:
            path = SceneManager._load_state()._pending_scene_load
            if path is None:
                return
            load_mode = SceneManager._load_state()._pending_scene_load_mode
            SceneManager._load_state()._pending_scene_load = None
            SceneManager._load_state()._pending_scene_load_mode = LoadSceneMode.SINGLE
            SceneManager._start_runtime_load(
                path,
                wait_for_ready=False,
                generation=SceneManager._load_state()._scene_load_generation,
                mode=load_mode,
            )
            return

        active_generation = SceneManager._load_state()._active_scene_load_generation
        if (
            active_generation > 0
            and active_generation != SceneManager._load_state()._scene_load_generation
        ):
            if not SceneManager._is_runtime_load_transaction_complete(transaction):
                transaction.cancel()
            SceneManager._discard_active_additive_target()
            SceneManager._clear_runtime_load_state()
            return

        if (
            SceneManager._load_state()._active_scene_hold_for_activation
            and getattr(transaction, "status", "") == "ready_to_commit"
        ):
            return

        # Advance one transaction phase per frame.  In particular, never spin
        # here while a JobSystem asset ticket is outstanding: doing so turns
        # wait_for_load_scene() into a main-thread busy wait and freezes the
        # frame that initiated an otherwise asynchronous scene load.
        if not transaction.poll():
            return

        path = SceneManager._load_state()._active_scene_load_path
        sfm = SceneManager._load_state()._active_scene_file_manager
        load_mode = SceneManager._load_state()._active_scene_load_mode
        target = SceneManager._load_state()._active_scene_target
        succeeded = bool(transaction.succeeded)
        error = transaction.error
        if not succeeded:
            SceneManager._discard_active_additive_target()
        SceneManager._clear_runtime_load_state()
        if not succeeded:
            Debug.log_error(f"SceneManager: runtime scene load failed for {path}: {error}")
            return
        if sfm is not None and load_mode is LoadSceneMode.SINGLE:
            sfm._finish_open_scene(path, runtime_load=True, content_prepared=True)

        sm = _NativeSceneManager.instance()
        if load_mode is LoadSceneMode.ADDITIVE:
            if target is None:
                raise RuntimeError("additive scene transaction completed without its target Scene")
            sm._start_scene_for_play(target)
        else:
            scene = sm.get_active_scene()
            SceneManager._unload_other_scenes(scene)
            if scene:
                sm._start_active_scene_for_play()

    @staticmethod
    def is_scene_load_pending() -> bool:
        """Return whether a deferred runtime scene load is queued or executing."""
        runtime_service = SceneManager._load_state()._runtime_scene_service
        if runtime_service is not None:
            return bool(runtime_service.is_load_pending)
        return (
            SceneManager._load_state()._pending_scene_load is not None
            or SceneManager._load_state()._active_scene_transaction is not None
        )

    # ------------------------------------------------------------------
    # Loaded-scene and Build Settings queries
    # ------------------------------------------------------------------

    @staticmethod
    def get_scene_count() -> int:
        """Return the number of currently loaded scenes."""
        return int(_NativeSceneManager.instance().scene_count)

    @staticmethod
    def get_scene_count_in_build_settings() -> int:
        """Return the number of scenes available through Build Settings."""
        return len(SceneManager._load_build_list())

    @staticmethod
    def get_scene_name(build_index: int) -> Optional[str]:
        """Return the scene name for a build index, or None if out of range."""
        scenes = SceneManager._load_build_list()
        if 0 <= build_index < len(scenes):
            display_path = SceneManager._build_scene_display_path(scenes[build_index])
            return os.path.splitext(os.path.basename(display_path))[0]
        return None

    @staticmethod
    def get_scene_path(build_index: int) -> Optional[str]:
        """Return the absolute scene file path for a build index."""
        scenes = SceneManager._load_build_list()
        if 0 <= build_index < len(scenes):
            return SceneManager._build_scene_display_path(scenes[build_index])
        return None

    @staticmethod
    def get_build_index(name: str) -> int:
        """Return the build index for a scene name, or -1 if not found."""
        target = name.lower()
        for i, p in enumerate(SceneManager._load_build_list()):
            display_path = SceneManager._build_scene_display_path(p)
            n = os.path.splitext(os.path.basename(display_path))[0]
            if n.lower() == target:
                return i
        return -1

    @staticmethod
    def get_all_scene_names() -> List[str]:
        """Return a list of all scene names in build order."""
        return [
            os.path.splitext(
                os.path.basename(SceneManager._build_scene_display_path(p))
            )[0]
            for p in SceneManager._load_build_list()
        ]

    @staticmethod
    def dont_destroy_on_load(game_object) -> None:
        """Mark *game_object* so it survives scene loads (Unity: ``DontDestroyOnLoad``)."""
        _NativeSceneManager.instance().dont_destroy_on_load(game_object)


__all__ = [
    "GameObjectQuery",
    "LayerMask",
    "LoadSceneMode",
    "TagLayerManager",
    "SceneManager",
]
