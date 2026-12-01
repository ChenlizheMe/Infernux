"""
PlayMode - Runtime/Editor mode manager for infernux.

Manages the play mode state machine:
- Edit Mode: Normal editor state, scene changes are persistent
- Play Mode: Runtime simulation, scene changes are temporary
- Pause Mode: Runtime paused, can step frame by frame

Handles:
- Scene state save/restore for play mode isolation (Unity-style)
- Delta time management
- Python component recreation after scene restore
"""

from infernux.engine.i18n import t

import math
import time
import os
import types
from collections import deque
from enum import Enum, auto
from typing import Optional, List, Any, Callable, Iterable
from dataclasses import dataclass
from infernux.debug import Debug
from infernux.lib import InputManager as _NativeInputManager
from infernux.engine.project_context import resolve_script_path


def _control_world_group(scene_manager, control: Callable[[], None]) -> None:
    """Session controls address the whole Play group, including from a component."""
    if not hasattr(scene_manager, "_authoring_runtime_world_id"):
        control()
        return
    from infernux.lib import _Infernux
    with _Infernux._RuntimeWorldScope(scene_manager._authoring_runtime_world_id):
        control()


class PlayModeState(Enum):
    """Play mode states."""
    EDIT = auto()      # Normal editor mode
    PLAYING = auto()   # Runtime playing
    PAUSED = auto()    # Runtime paused
    RESTORING = auto()  # Simulation stopped; authored scenes are not published yet
    RECOVERY_REQUIRED = auto()  # Restore failed; retain the snapshot and block authoring saves
    ENTERING = auto()  # Snapshot retained; runtime preparation is not published yet


@dataclass
class PlayModeEvent:
    """Event data for play mode state changes."""
    old_state: PlayModeState
    new_state: PlayModeState
    timestamp: float


@dataclass(frozen=True)
class _PlaySceneBackup:
    """One resident Scene and its editor-document state at the Play boundary."""

    world_id: int
    name: str
    scene: Any
    snapshot: Any
    document_id: str = ""
    resource_path: Optional[str] = None
    revision: int = 0
    saved_revision: int = 0
    document_state: Any = None
    was_active: bool = False


@dataclass(frozen=True)
class ScriptReloadOutcome:
    """Result of applying one validated script revision to live components."""

    success: bool
    had_live_targets: bool
    reloaded_count: int = 0
    error: str = ""


@dataclass(frozen=True)
class ScriptReloadBatchInput:
    """One frontend script revision offered to the Play/Pause batch API."""

    file_path: str
    script_guid: str = ""
    source: bytes | str | None = None
    code: types.CodeType | None = None
    retire_script_paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScriptReloadBatchMember:
    file_path: str
    script_guid: str
    had_live_targets: bool
    target_count: int


@dataclass
class ScriptReloadBatch:
    """Prepared multi-script transaction owned by one PlayModeManager."""

    transaction: object
    members: tuple[ScriptReloadBatchMember, ...]

    @property
    def had_live_targets(self) -> bool:
        return bool(getattr(self.transaction, "had_live_targets", False))

    @property
    def committed(self) -> bool:
        return bool(getattr(self.transaction, "committed", False))

    @property
    def rolled_back(self) -> bool:
        return bool(getattr(self.transaction, "rolled_back", False))

    def commit(self) -> dict[type, tuple[str, ...]]:
        return self.transaction.commit()

    def rollback(self) -> None:
        self.transaction.rollback()

    def finalize(self) -> None:
        finalize = getattr(self.transaction, "finalize", None)
        if callable(finalize):
            finalize()


@dataclass(frozen=True)
class EditComponentReloadMember:
    """One fully prepared Edit-mode replacement, before scene mutation."""

    object_id: int
    old_component: object
    new_component: object
    component_index: int


@dataclass(frozen=True)
class _MissingScriptRecoveryMember:
    object_id: int
    component_index: int
    missing_component: object
    file_path: str
    script_guid: str
    state: dict
    enabled: bool
    previous_enabled: bool
    awake_called: bool
    has_started: bool
    execution_order: int


class _MissingScriptRecoveryTransaction:
    """Replace unavailable script instances and initialize repairs after publication."""

    def __init__(
        self,
        manager: "PlayModeManager",
        body_transaction: object,
        members: tuple[_MissingScriptRecoveryMember, ...],
    ) -> None:
        self.manager = manager
        self.body_transaction = body_transaction
        self.members = members
        self.had_live_targets = bool(
            getattr(body_transaction, "had_live_targets", False) or members
        )
        self._prepared: list[tuple[_MissingScriptRecoveryMember, object]] = []
        self._replaced: list[tuple[_MissingScriptRecoveryMember, object]] = []
        self._committed = False
        self._rolled_back = False
        self._finalized = False

    @property
    def committed(self) -> bool:
        return self._committed and not self._rolled_back

    @property
    def rolled_back(self) -> bool:
        return self._rolled_back

    @property
    def finalized(self) -> bool:
        return self._finalized

    @property
    def recovered_count(self) -> int:
        return len(self._replaced) if self.committed else 0

    def _candidate_type(self, member: _MissingScriptRecoveryMember) -> type:
        candidates = []
        for _path, component_types in getattr(
            self.body_transaction, "registry_entries", ()
        ):
            for component_type in component_types:
                if str(getattr(component_type, "_asset_script_guid_", "") or "") != member.script_guid:
                    continue
                candidates.append(component_type)

        type_guid = str(member.state.get("type_guid") or "")
        exact_guid = [
            component_type
            for component_type in candidates
            if str(component_type._get_type_guid() or "") == type_guid
        ]
        if len(exact_guid) == 1:
            return exact_guid[0]

        qualified_name = str(member.state.get("qualified_name") or "")
        exact_qualified = [
            component_type
            for component_type in candidates
            if component_type.__qualname__ == qualified_name
        ]
        if len(exact_qualified) == 1:
            return exact_qualified[0]

        type_name = str(member.state.get("type_name") or "")
        exact_name = [
            component_type
            for component_type in candidates
            if component_type.__name__ == type_name
        ]
        if len(exact_name) == 1:
            return exact_name[0]
        if not exact_name:
            raise RuntimeError(
                f"restored script does not define component type '{type_name}'"
            )
        raise RuntimeError(
            f"restored script defines ambiguous component type '{type_name}'"
        )

    @staticmethod
    def _needs_lifecycle_reinit(member: _MissingScriptRecoveryMember) -> bool:
        return (
            member.missing_component.__dict__.get("_initialization_error") is not None
            or not member.awake_called
        )

    def _prepare_replacements(self) -> None:
        from infernux.components.script_loader import create_component_instance

        for member in self.members:
            reinit = self._needs_lifecycle_reinit(member)
            component_type = self._candidate_type(member)
            instance = create_component_instance(component_type)
            instance._script_guid = member.script_guid
            instance._script_path = member.file_path
            self.manager._apply_py_component_state(instance, member.state)
            self.manager._copy_replacement_lifecycle_state(
                member.missing_component,
                instance,
                enabled=member.enabled,
                awake_called=False if reinit else member.awake_called,
                has_started=False if reinit else member.has_started,
                execution_order=member.execution_order,
            )
            self._prepared.append((member, instance))

    @staticmethod
    def _discard_prepared(instances: Iterable[tuple[_MissingScriptRecoveryMember, object]]) -> None:
        for _member, instance in instances:
            detach = getattr(instance, "_detach_native_binding_for_replacement", None)
            if callable(detach):
                detach()

    def commit(self) -> dict[type, tuple[str, ...]]:
        if self._rolled_back:
            raise RuntimeError("MissingScript recovery transaction has been rolled back")
        if self._committed:
            return {}
        from infernux.engine.runtime_dispatch import assert_runtime_dispatch_safe_point

        assert_runtime_dispatch_safe_point()
        try:
            changed_by_type = self.body_transaction.commit()
            self._prepare_replacements()
            for member, instance in self._prepared:
                reinit = self._needs_lifecycle_reinit(member)
                obj = self.manager._find_runtime_object_for_script_reload(
                    member.object_id
                )
                if obj is None:
                    raise RuntimeError(
                        f"GameObject {member.object_id} disappeared during MissingScript recovery"
                    )
                self.manager._replace_edit_component_exact(
                    obj,
                    member.missing_component,
                    instance,
                )
                self.manager._copy_replacement_lifecycle_state(
                    member.missing_component,
                    instance,
                    enabled=member.enabled,
                    awake_called=False if reinit else member.awake_called,
                    has_started=False if reinit else member.has_started,
                    execution_order=member.execution_order,
                )
                self._replaced.append((member, instance))
            for _member, instance in self._replaced:
                callback = getattr(instance, "_call_on_after_deserialize", None)
                if callable(callback):
                    callback()
            self._committed = True
            return changed_by_type
        except Exception:
            self.rollback()
            raise

    def rollback(self) -> None:
        if self._rolled_back:
            return
        if self._finalized:
            raise RuntimeError(
                "finalized MissingScript recovery transaction cannot be rolled back"
            )
        rollback_errors = []
        for member, instance in reversed(self._replaced):
            try:
                obj = self.manager._find_runtime_object_for_script_reload(
                    member.object_id
                )
                if obj is None:
                    raise RuntimeError(f"GameObject {member.object_id} disappeared")
                self.manager._replace_edit_component_exact(
                    obj,
                    instance,
                    member.missing_component,
                )
                self.manager._copy_replacement_lifecycle_state(
                    instance,
                    member.missing_component,
                    enabled=member.previous_enabled,
                    awake_called=member.awake_called,
                    has_started=member.has_started,
                    execution_order=member.execution_order,
                )
            except Exception as exc:
                rollback_errors.append(str(exc))
        if rollback_errors:
            raise RuntimeError(
                "failed to restore MissingScript scene state: "
                + "; ".join(rollback_errors)
            )
        # Release candidate-owned instance state while its provisional schema
        # is still published, then roll back module/registry/dispatch/CDS.
        self._discard_prepared(self._prepared)
        self.body_transaction.rollback()
        self._prepared.clear()
        self._replaced.clear()
        self._committed = False
        self._rolled_back = True

    def finalize(self) -> None:
        if self._rolled_back:
            raise RuntimeError("MissingScript recovery transaction has been rolled back")
        if not self._committed:
            raise RuntimeError("MissingScript recovery transaction must commit first")
        if self._finalized:
            return
        self.body_transaction.finalize()
        for member, instance in self._replaced:
            member.missing_component._retire_lifecycle_diagnostics()
            native = instance._get_bound_native_component()
            if native is not None:
                if self._needs_lifecycle_reinit(member):
                    native._initialize_recovered_script(member.enabled)
                else:
                    instance.enabled = member.enabled
        self._prepared.clear()
        self._replaced.clear()
        self._finalized = True


class WorldScriptDeleteBatch:
    def __init__(self, publication):
        self.publication = publication

    @property
    def committed(self):
        return self.publication.committed

    @property
    def rolled_back(self):
        return self.publication.rolled_back

    @property
    def had_live_targets(self):
        return self.publication.had_live_targets

    def commit(self):
        return self.publication.commit()

    def rollback(self):
        self.publication.rollback()

    def finalize(self):
        self.publication.finalize()


class ScriptDeleteBatch:
    """Transactional conversion of live script components to MissingScript."""

    def __init__(
        self,
        manager: "PlayModeManager",
        members: tuple[EditComponentReloadMember, ...],
        *,
        retired_types: tuple[type, ...] = (),
    ):
        self.manager = manager
        self.members = members
        self._replaced: list[EditComponentReloadMember] = []
        self._committed = False
        self._rolled_back = False
        self.retired_types = tuple(retired_types)
        self._dispatch_publication = None

    @property
    def committed(self) -> bool:
        return self._committed and not self._rolled_back

    @property
    def rolled_back(self) -> bool:
        return self._rolled_back

    @property
    def had_live_targets(self) -> bool:
        return bool(self.members)

    def commit(self) -> int:
        if self._rolled_back:
            raise RuntimeError("script delete batch has been rolled back")
        if self._committed:
            return len(self._replaced)
        from infernux.engine.runtime_dispatch import assert_runtime_dispatch_safe_point

        assert_runtime_dispatch_safe_point()
        try:
            for member in self.members:
                obj = self.manager._find_runtime_object_for_script_reload(
                    member.object_id
                )
                if obj is None:
                    raise RuntimeError(
                        f"GameObject {member.object_id} disappeared during script deletion"
                    )
                self.manager._replace_edit_component_exact(
                    obj,
                    member.old_component,
                    member.new_component,
                )
                self._replaced.append(member)
            from infernux.engine.runtime_dispatch import publish_runtime_dispatch_epoch

            self._dispatch_publication = publish_runtime_dispatch_epoch(
                (),
                retired_types=self.retired_types,
                defer_commit=True,
            )
            self._dispatch_publication.commit()
            self._committed = True
            return len(self._replaced)
        except Exception:
            self.rollback()
            raise

    def finalize(self) -> None:
        from infernux.execution import close_component_execution

        for member in self._replaced:
            close_component_execution(member.old_component)

    def rollback(self) -> None:
        if self._rolled_back:
            return
        errors = []
        try:
            if self._dispatch_publication is not None:
                self._dispatch_publication.rollback()
            for member in reversed(self._replaced):
                obj = self.manager._find_runtime_object_for_script_reload(
                    member.object_id
                )
                if obj is None:
                    errors.append(f"GameObject {member.object_id} disappeared")
                    continue
                try:
                    self.manager._replace_edit_component_exact(
                        obj,
                        member.new_component,
                        member.old_component,
                    )
                except Exception as exc:
                    errors.append(str(exc))
        finally:
            self._replaced.clear()
            self._committed = False
            self._rolled_back = True
        if errors:
            raise RuntimeError("failed to roll back script deletion: " + "; ".join(errors))


def _get_scene_manager():
    """Get the SceneManager singleton from C++ bindings."""
    from infernux.lib import SceneManager
    return SceneManager.instance()

from ._play_mode_serialization import PlayModeSerializationMixin


class PlayModeManager(PlayModeSerializationMixin):
    """
    Manages the runtime/editor play mode.
    
    Implements Unity-style scene isolation:
    - On Play: Capture authored scenes and create a separate runtime world
    - During Play: Runtime objects and project Python state remain isolated
    - On Stop: Retire runtime worlds and reactivate the retained authored graph
    
    Handles:
    - State transitions (Edit ↔ Play ↔ Pause)
    - Runtime scene cloning through the native document transaction
    - Per-world Python component and module lifetimes
    - Timing for UI display
    - (Lifecycle is driven by C++)
    
    Usage:
        play_mode = PlayModeManager()
        
        # Start play mode
        play_mode.enter_play_mode()
        
        # In game loop
        play_mode.tick(delta_time)
        
        # Stop and restore
        play_mode.exit_play_mode()
    """
    
    _instance: Optional['PlayModeManager'] = None
    
    def __init__(self):
        self._state = PlayModeState.EDIT

        # These modules are stable process-level services.  Cache their
        # classes once at manager construction so the frame callback does not
        # repeat import resolution before every timing/load check.
        from infernux.scene import SceneManager as _SceneManagerAPI
        from infernux.timing import Time as _TimeAPI
        self._scene_manager_api = _SceneManagerAPI
        self._time_api = _TimeAPI
        
        # Monotonic within one Play session.  A paused editor frame does not
        # advance Time.frame_count and may not consume a fixed physics step,
        # so automation needs an explicit completion sequence for Step.
        self._step_sequence: int = 0
        self._step_completion = None
        self._step_deltas: deque[float | None] = deque()
        
        # Typed scene document captured before entering play mode.
        self._scene_backup: Optional[Any] = None
        self._scene_backups: tuple[_PlaySceneBackup, ...] = ()
        self._runtime_world_session = None
        # Authored -> runtime identity retained across the Stop world swap.
        self._retained_object_id_map: dict[int, int] = {}
        self._retained_component_id_map: dict[int, int] = {}
        self._initial_world_count = 1
        self._prefab_sources_during_play: dict[str, dict] = {}
        # Original scene file path (to restore correct scene on Stop)
        self._scene_path_backup: Optional[str] = None
        self._scene_document_id_backup: str = ""
        self._scene_revision_backup: int = 0
        self._scene_saved_revision_backup: int = 0
        self._scene_document_state_backup = None
        
        # Event listeners
        self._state_change_listeners: List[Callable[[PlayModeEvent], None]] = []
        
        # Store singleton reference
        PlayModeManager._instance = self

        # Asset database for GUID-based script lookup
        self._asset_database = None
        self._runtime_hidden_object_ids: set[int] = set()
        self._runtime_hidden_listeners: list[Callable[[], None]] = []
        self._last_rebuild_timings_ms: dict[str, float] = {}
        self._last_transition_timings_ms: dict[str, Any] = {}
        self._enter_stop_callbacks: list[Callable[[bool], None]] | None = None

        # C++ engine handle for renderer-level play mode signalling
        self._native_engine = None
        self._gc_disabled_for_play = False

    def _suspend_cyclic_gc_for_play(self) -> None:
        import gc
        if gc.isenabled():
            gc.collect(0)
            gc.freeze()
            gc.disable()
            self._gc_disabled_for_play = True

    def _restore_cyclic_gc_after_play(self, *, full_collect: bool = False) -> None:
        import gc
        if self._gc_disabled_for_play:
            self._gc_disabled_for_play = False
            gc.unfreeze()
            gc.enable()
            if full_collect:
                gc.collect()
        elif full_collect and gc.isenabled():
            gc.unfreeze()
            gc.collect()
    
    @classmethod
    def instance(cls) -> Optional['PlayModeManager']:
        """Get the singleton instance if it exists."""
        return cls._instance
    
    @property
    def initial_world_count(self) -> int:
        """Temporary Editor Play quantity, independent of Player launch settings."""
        return self._initial_world_count

    @initial_world_count.setter
    def initial_world_count(self, count: int):
        if type(count) is not int or count < 1:
            raise ValueError('initial world count must be a positive integer')
        if self._state != PlayModeState.EDIT:
            raise RuntimeError('set the initial world count before entering Play')
        self._initial_world_count = count

    def _get_scene_manager(self):
        """Get the SceneManager singleton."""
        return _get_scene_manager()

    def set_asset_database(self, asset_database):
        """Set AssetDatabase for GUID-based script resolution."""
        self._asset_database = asset_database

    def clear_runtime_hidden_object_ids(self):
        if not self._runtime_hidden_object_ids:
            return
        self._runtime_hidden_object_ids.clear()
        self._notify_runtime_hidden_changed()

    def register_runtime_hidden_object(self, game_object) -> None:
        if game_object is None:
            return
        object_id = int(game_object.id)
        if object_id > 0:
            previous_count = len(self._runtime_hidden_object_ids)
            self._runtime_hidden_object_ids.add(object_id)
            if len(self._runtime_hidden_object_ids) != previous_count:
                self._notify_runtime_hidden_changed()

    def add_runtime_hidden_listener(self, callback: Callable[[], None]) -> None:
        if callback not in self._runtime_hidden_listeners:
            self._runtime_hidden_listeners.append(callback)

    def remove_runtime_hidden_listener(self, callback: Callable[[], None]) -> None:
        try:
            self._runtime_hidden_listeners.remove(callback)
        except ValueError:
            pass

    def _notify_runtime_hidden_changed(self) -> None:
        for callback in tuple(self._runtime_hidden_listeners):
            callback()

    def get_runtime_hidden_object_ids(self) -> set[int]:
        return set(self._runtime_hidden_object_ids)

    def is_runtime_hidden_object_id(self, object_id: int) -> bool:
        return int(object_id) in self._runtime_hidden_object_ids
    
    # ========================================================================
    # Properties
    # ========================================================================
    
    @property
    def state(self) -> PlayModeState:
        """Current play mode state."""
        return self._state
    
    @property
    def is_playing(self) -> bool:
        """True if in play or paused mode."""
        return self._state in (PlayModeState.PLAYING, PlayModeState.PAUSED)
    
    @property
    def is_paused(self) -> bool:
        """True if currently paused."""
        return self._state == PlayModeState.PAUSED
    
    @property
    def is_edit_mode(self) -> bool:
        """True if in edit mode."""
        return self._state == PlayModeState.EDIT

    @property
    def is_entering(self) -> bool:
        """True from Play acceptance through runtime initialization."""
        from infernux.engine.deferred_task import DeferredTaskRunner

        return self._state == PlayModeState.ENTERING or (
            self.is_edit_mode and DeferredTaskRunner.instance().active_task_name == "Enter Play Mode"
        )

    @property
    def is_restoring(self) -> bool:
        """True while the deferred Stop transaction owns the scene graph."""
        return self._state == PlayModeState.RESTORING

    @property
    def play_object_id_map(self) -> dict[int, int]:
        """Authored Scene object id -> Play Mode runtime object id.

        Populated while the runtime World is cloned and retained until Stop has
        rebound the authored Scenes, so the Editor can carry its selection
        across Enter Play and translate it back on Stop.
        """
        if self._retained_object_id_map:
            return dict(self._retained_object_id_map)
        session = self._runtime_world_session
        return dict(session.object_id_remap) if session is not None else {}

    @property
    def play_component_id_map(self) -> dict[int, int]:
        """Authored component id -> Play Mode runtime component id."""
        if self._retained_component_id_map:
            return dict(self._retained_component_id_map)
        session = self._runtime_world_session
        return dict(session.component_id_remap) if session is not None else {}
    
    @property
    def delta_time(self) -> float:
        """Time since last frame in seconds."""
        return self._time_api.delta_time
    
    @property
    def time_scale(self) -> float:
        """Time scale factor (1.0 = normal speed)."""
        return self._time_api.time_scale
    
    @time_scale.setter
    def time_scale(self, value: float):
        """Set the native gameplay time scale."""
        self._time_api.time_scale = value
    
    @property
    def total_play_time(self) -> float:
        """Total time elapsed since entering play mode."""
        return self._time_api.time

    @property
    def step_sequence(self) -> int:
        """Number of completed paused Step commands in this Play session."""
        return self._step_sequence

    @property
    def pending_step_requests(self) -> int:
        return len(self._step_deltas)

    @property
    def last_transition_timings_ms(self) -> dict[str, Any]:
        """Timing breakdown for the most recently completed Play Mode transition."""
        timings = dict(self._last_transition_timings_ms)
        phases = timings.get("phases")
        if isinstance(phases, dict):
            timings["phases"] = dict(phases)
        return timings
    
    # ========================================================================
    # State Transitions
    # ========================================================================
    
    def enter_play_mode(self) -> bool:
        """
        Enter play mode from edit mode.
        Saves scene state and initializes components.
        
        Returns:
            True if the deferred Play request was accepted.
        """
        if self._state != PlayModeState.EDIT:
            Debug.log_warning("Cannot enter play mode: not in edit mode")
            return False

        # Block play mode while editing a prefab
        from infernux.engine.scene_manager import SceneFileManager
        sfm = SceneFileManager.instance()
        if sfm and sfm.is_prefab_mode:
            Debug.log_warning("Cannot enter Play mode while in Prefab Mode. Exit Prefab Mode first.")
            return False
        if sfm and sfm.is_loading:
            Debug.log_warning("Cannot enter Play mode while an editor scene transaction is pending.")
            return False

        from infernux.engine.deferred_task import DeferredTaskRunner
        runner = DeferredTaskRunner.instance()
        if runner.is_busy:
            if runner.active_task_name == "Enter Play Mode":
                return True
            Debug.log_warning(
                "Cannot enter play mode while deferred task "
                f"'{runner.active_task_name or runner.active_step_label or 'unknown'}' is running"
            )
            return False

        # Play must consume saved script revisions before rebuilding the scene.
        from infernux.engine.resources_manager import ResourcesManager
        from infernux.lib import RuntimeMode

        resources = ResourcesManager.instance()
        deferred_scripts = (
            self._native_engine is not None
            and self._native_engine.runtime_mode == RuntimeMode.Graphical
        )
        if resources is not None and not deferred_scripts:
            try:
                resources.prepare_play_scripts()
            except (OSError, RuntimeError, ValueError) as exc:
                Debug.log_error(f"Play Mode blocked: saved scripts could not be published. {exc}")
                return False

        # Pre-flight check: block play if any script has load errors
        from infernux.components.script_loader import has_script_errors, get_script_errors
        def scripts_ready():
            if not has_script_errors():
                return True
            errors = get_script_errors()
            for path, tb in errors.items():
                Debug.log_error(
                    f"Cannot enter Play Mode — script error in "
                    f"{os.path.basename(path)}:\n{tb.splitlines()[-1]}",
                    source_file=path,
                )
            Debug.log_error(
                f"Play Mode blocked: {len(errors)} script(s) have errors. "
                "Fix all script errors before playing."
            )
            return False

        if not deferred_scripts and not scripts_ready():
            return False

        from infernux.application import Application
        from infernux.engine.runtime_worlds import RuntimeWorldInitializationCancelled
        from infernux.engine.ui.engine_status import EngineStatus

        self._enter_stop_callbacks = None
        show_progress = deferred_scripts and Application.is_editor()

        def continue_initialization():
            if self._enter_stop_callbacks is not None:
                raise RuntimeWorldInitializationCancelled("Stopped while entering Play")

        def report_progress(value, message):
            if show_progress:
                EngineStatus.set(message, value, source="play_transition", priority=11)

        def step_enter():
            """Capture authored scenes, publish a runtime clone, and activate Play."""
            from infernux.engine.interaction.previews import close_editor_previews

            close_editor_previews()
            transition_started = time.perf_counter()
            # Capture authoring before any preparation can modify the graph.
            # Capture failure leaves Edit untouched and must not reuse an old backup.
            snapshot_started = time.perf_counter()
            self._save_scene_state()
            snapshot_ms = (time.perf_counter() - snapshot_started) * 1000.0
            from infernux.core.assets import AssetManager
            from infernux.core.material import Material
            from infernux.renderstack.render_effect import RenderEffect

            self._state = PlayModeState.ENTERING
            Material._suppress_auto_save = True
            RenderEffect._suppress_auto_save = True
            try:
                self._step_sequence = 0
                self._step_deltas.clear()
                self._step_completion = None


                # Clear-on-Play is a preparation event, before lifecycle logs.
                notify_started = time.perf_counter()
                self._notify_state_change(PlayModeState.EDIT, PlayModeState.ENTERING)
                continue_initialization()
                notify_ms = (time.perf_counter() - notify_started) * 1000.0
                sprite_init_started = time.perf_counter()
                from infernux.components.builtin.sprite_renderer import SpriteRenderer
                report_progress(0.2, "Preparing sprite resources")
                for scene in self._loaded_scenes():
                    SpriteRenderer.init_all_in_scene(scene)
                sprite_init_ms = (time.perf_counter() - sprite_init_started) * 1000.0

                # Keep the author graph intact. The document transaction creates
                # fresh runtime objects and a separate project scripting domain.
                rebuild_started = time.perf_counter()
                report_progress(0.4, "Preparing script components")
                prepared = self._prepare_loaded_scenes_for_play()
                if not prepared:
                    raise RuntimeError("Play scripting-domain preparation was rejected")
                session = self._runtime_world_session
                handle = session.initial_handle
                while handle.state == 'preparing':
                    yield
                    continue_initialization()
                if not session.initialization_current(handle):
                    raise RuntimeWorldInitializationCancelled(handle.error or 'World preparation cancelled')
                rebuild_ms = (time.perf_counter() - rebuild_started) * 1000.0

                scene_manager = self._get_scene_manager()
                if scene_manager is None:
                    raise RuntimeError("Cannot enter Play Mode without SceneManager")
                native_start_started = time.perf_counter()
                from infernux.engine.startup_warmup import run_project_script_warmups, run_component_warmups
                from infernux.engine.project_context import get_project_root
                session = self._runtime_world_session
                handle = scene_manager._get_runtime_world_handle(scene_manager._runtime_world_ids[0])
                report_progress(0.6, "Warming project scripts")
                run_project_script_warmups(
                    project_path=get_project_root(), scope="editor-startup",
                    can_continue=lambda: self._enter_stop_callbacks is None and session.initialization_current(handle),
                )
                continue_initialization()
                if not session.initialization_current(handle):
                    raise RuntimeWorldInitializationCancelled('Editor project warmup cancelled Play')
                report_progress(0.75, "Starting scene components")
                session.release_initial_components()
                _control_world_group(scene_manager, scene_manager.play)
                continue_initialization()
                if not session.initialization_current(handle, started=True):
                    raise RuntimeWorldInitializationCancelled('Editor Start cancelled Play')
                from infernux.components.component import InxComponent
                from infernux.engine.runtime_worlds import component_world_id
                report_progress(0.9, "Warming component resources")
                run_component_warmups(
                    (
                        component
                        for values in InxComponent._active_instances.values()
                        for component in values
                        if component_world_id(component) in scene_manager._runtime_world_ids
                    ),
                    scope="editor-play",
                    project_path=get_project_root(),
                    can_continue=lambda: self._enter_stop_callbacks is None and session.initialization_current(handle, started=True),
                )
                continue_initialization()
                if not session.initialization_current(handle, started=True):
                    raise RuntimeWorldInitializationCancelled('Editor warmup cancelled Play')
                session.finish_initialization()
                self._mark_native_scene_temporal_discontinuity()
                native_start_ms = (time.perf_counter() - native_start_started) * 1000.0
                notify_started = time.perf_counter()
                self._suspend_cyclic_gc_for_play()
                self._state = PlayModeState.PLAYING
                self._notify_state_change(PlayModeState.ENTERING, PlayModeState.PLAYING)
                notify_ms += (time.perf_counter() - notify_started) * 1000.0
            except BaseException as enter_error:
                self._restore_cyclic_gc_after_play(full_collect=False)
                self._state = PlayModeState.RESTORING
                try:
                    scene_manager = self._get_scene_manager()
                    if scene_manager is not None:
                        _control_world_group(scene_manager, scene_manager.stop)
                    from infernux.input import Input
                    Input.set_game_focused(False)
                    Input.set_cursor_locked(False)
                    _NativeInputManager.instance().set_editor_cursor_capture_allowed(False)
                    self._cancel_runtime_scene_loads()
                    if self._runtime_world_session is not None:
                        self._runtime_world_session.close()
                        self._runtime_world_session = None

                    restored = self._restore_loaded_scenes_after_play()
                    self._mark_native_scene_temporal_discontinuity()
                    if not restored:
                        raise RuntimeError("Authored scene restoration was rejected")
                    self._state = PlayModeState.EDIT
                    self._notify_state_change(PlayModeState.ENTERING, PlayModeState.EDIT)
                    Material._suppress_auto_save = False
                    RenderEffect._suppress_auto_save = False
                    self._step_deltas.clear()
                    self._step_completion = None
                except Exception as restore_error:
                    self._state = PlayModeState.RECOVERY_REQUIRED
                    if self._native_engine is not None:
                        self._native_engine.set_play_mode_rendering(False)
                    raise RuntimeError(
                        f"Play initialization failed ({enter_error}); authored scene recovery "
                        f"also failed ({restore_error}). Snapshot retained; repair and use Stop."
                    ) from restore_error
                if isinstance(enter_error, RuntimeWorldInitializationCancelled):
                    return
                raise
            total_ms = (time.perf_counter() - transition_started) * 1000.0
            self._last_transition_timings_ms = {
                "transition": "enter",
                "total": total_ms,
                "snapshot": snapshot_ms,
                "rebuild": rebuild_ms,
                "native_start": native_start_ms,
                "sprite_init": sprite_init_ms,
                "notify": notify_ms,
            }

        def enter_with_progress():
            if self._enter_stop_callbacks is not None:
                return
            try:
                if deferred_scripts:
                    report_progress(0.0, "Publishing saved scripts")
                    try:
                        yield
                        continue_initialization()
                        if resources is not None:
                            preparation = resources.prepare_play_scripts_deferred()
                            try:
                                for _ in preparation:
                                    yield
                                    continue_initialization()
                            finally:
                                preparation.close()
                        continue_initialization()
                    except RuntimeWorldInitializationCancelled:
                        return
                    except (OSError, RuntimeError, ValueError) as exc:
                        Debug.log_error(f"Play Mode blocked: saved scripts could not be published. {exc}")
                        return False
                    if not scripts_ready():
                        return False
                    report_progress(0.05, "Saving the authored scene")
                    yield
                    if self._enter_stop_callbacks is not None:
                        return
                yield from step_enter()
            finally:
                EngineStatus.clear(source="play_transition")

        def on_done(ok):
            from infernux.engine.ui.engine_status import EngineStatus
            stop_callbacks, self._enter_stop_callbacks = self._enter_stop_callbacks, None
            if stop_callbacks is not None:
                self._restore_cyclic_gc_after_play(full_collect=False)
                restored = ok and self.is_edit_mode
                if restored:
                    EngineStatus.flash(t("editor.status.stopped"), 1.0, duration=1.5)
                for callback in stop_callbacks:
                    self._complete_stop_callback(callback, restored)
                if restored:
                    return
            if ok and self.is_playing:
                if self._state == PlayModeState.PLAYING:
                    self._suspend_cyclic_gc_for_play()
                EngineStatus.flash(t("editor.status.playing"), 1.0, duration=1.5)
            elif not ok:
                self._restore_cyclic_gc_after_play(full_collect=False)
                EngineStatus.flash(t("editor.status.play_failed"), 0.0, duration=2.0)

        runner.submit("Enter Play Mode", [
            ("启动运行模式 Entering play mode...", 0.5, enter_with_progress),
        ], on_done=on_done)
        return True
    
    def exit_play_mode(self, on_complete: Optional[Callable[[bool], None]] = None) -> bool:
        """
        Exit play mode and return to edit mode.
        Restores scene state to before play mode.
        
        Returns:
            True if the Stop request was accepted. ``on_complete`` reports restoration success.
        """
        if self.is_entering:
            if self._enter_stop_callbacks is None:
                self._enter_stop_callbacks = []
            if on_complete is not None:
                self._enter_stop_callbacks.append(on_complete)
            return True
        if self._state == PlayModeState.EDIT:
            Debug.log_warning("Cannot exit play mode: already in edit mode")
            return False
        
        from infernux.engine.deferred_task import DeferredTaskRunner
        runner = DeferredTaskRunner.instance()
        if runner.is_busy:
            if runner.active_task_name == "Exit Play Mode":
                return True
            Debug.log_warning(
                "Cannot exit play mode while deferred task "
                f"'{runner.active_task_name or runner.active_step_label or 'unknown'}' is running"
            )
            return False

        # Freeze displayed images before retiring their runtime World. The
        # presentation listeners retain pixels until authored outputs are ready.
        old_state = self._state
        self._state = PlayModeState.RESTORING
        self._step_deltas.clear()
        self._step_completion = None
        from infernux.core.material import Material
        from infernux.renderstack.render_effect import RenderEffect
        Material._suppress_auto_save = True
        RenderEffect._suppress_auto_save = True
        self._notify_state_change(old_state, PlayModeState.RESTORING)

        # ── Immediate actions (same frame as button click) ───────────
        # 1. Stop C++ gameplay loop immediately so no further Update /
        #    FixedUpdate / LateUpdate runs on the play-mode scene.
        #    This prevents an extra simulation frame between the Stop
        #    click and the deferred restore, eliminating a class of bugs
        #    where user scripts modify state after the user expected
        #    simulation to end.
        scene_manager = self._get_scene_manager()
        if scene_manager and old_state in (
            PlayModeState.PLAYING, PlayModeState.PAUSED, PlayModeState.RECOVERY_REQUIRED,
        ):
            if old_state in (PlayModeState.PLAYING, PlayModeState.PAUSED):
                from infernux.components._component_lifecycle import dispatch_application_lifecycle
                dispatch_application_lifecycle(
                    "on_application_quit",
                    world_ids=getattr(scene_manager, "_runtime_world_ids", None),
                )
            _control_world_group(scene_manager, scene_manager.stop)

        # Stop owns the editor cursor boundary even when the Game View is
        # hidden and therefore cannot run its normal per-frame input route.
        from infernux.input import Input
        Input.set_game_focused(False)
        Input.set_cursor_locked(False)
        _NativeInputManager.instance().set_editor_cursor_capture_allowed(False)

        # Discard runtime scene loads queued during the last play frame.
        self._cancel_runtime_scene_loads()

        from infernux.lib import RuntimeMode
        graphical = self._native_engine is not None and self._native_engine.runtime_mode == RuntimeMode.Graphical

        # ── Deferred step (single frame to avoid flicker) ─────────

        def step_exit():
            """Retire runtime clones and rebind the retained authored graph."""
            transition_started = time.perf_counter()
            from infernux.core.assets import AssetManager
            if self._runtime_world_session is not None:
                self._runtime_world_session.close(defer_retirement=graphical)
                self._runtime_world_session = None

            # Rebind the retained authoring graph after runtime retirement.
            rebuild_started = time.perf_counter()
            restore_ok = self._restore_loaded_scenes_after_play()
            self._mark_native_scene_temporal_discontinuity()
            rebuild_ms = (time.perf_counter() - rebuild_started) * 1000.0
            if not restore_ok:
                raise RuntimeError(
                    "Cannot restore authored scenes after Play Mode; the snapshot is retained. "
                    "Resolve the error and use Stop to restore again."
                )

            # Rebinding preserves the document identity and exact revision pair.
            # A second dirty-baseline write would discard that revision data.
            notify_started = time.perf_counter()
            from infernux.engine.undo import UndoManager

            undo = UndoManager.instance()
            if undo is not None:
                undo.discard_retired_world_entries()
            self._state = PlayModeState.EDIT
            self._notify_state_change(PlayModeState.RESTORING, PlayModeState.EDIT)
            Material._suppress_auto_save = False
            RenderEffect._suppress_auto_save = False
            notify_ms = (time.perf_counter() - notify_started) * 1000.0
            total_ms = (time.perf_counter() - transition_started) * 1000.0
            self._last_transition_timings_ms = {
                "transition": "exit",
                "total": total_ms,
                "rebuild": rebuild_ms,
                "notify": notify_ms,
                "phases": dict(self._last_rebuild_timings_ms),
            }

        def on_done(ok):
            from infernux.engine.ui.engine_status import EngineStatus
            self._restore_cyclic_gc_after_play(full_collect=bool(ok and not graphical))
            if ok:
                EngineStatus.flash(t("editor.status.stopped"), 1.0, duration=1.5)
            else:
                self._state = PlayModeState.RECOVERY_REQUIRED
                Material._suppress_auto_save = True
                RenderEffect._suppress_auto_save = True
                if self._native_engine is not None:
                    self._native_engine.set_play_mode_rendering(False)
                EngineStatus.flash(t("editor.status.restore_failed"), 0.0, duration=4.0)
            if on_complete:
                self._complete_stop_callback(on_complete, ok)

        runner.submit("Exit Play Mode", [
            ("恢复编辑模式 Restoring edit mode...", 0.5, step_exit),
        ], on_done=on_done)
        return True

    @staticmethod
    def _complete_stop_callback(callback: Callable[[bool], None], completed: bool) -> None:
        try:
            callback(completed)
        except Exception as exc:
            Debug.log_error(f"exit_play_mode on_complete callback failed: {exc}")
    
    def pause(self) -> bool:
        """
        Pause play mode.
        
        Returns:
            True if successfully paused
        """
        if self._state != PlayModeState.PLAYING:
            Debug.log_warning("Cannot pause: not currently playing")
            return False
        
        scene_manager = self._get_scene_manager()
        if scene_manager:
            from infernux.components._component_lifecycle import dispatch_application_lifecycle
            dispatch_application_lifecycle(
                "on_application_pause",
                True,
                world_ids=getattr(scene_manager, "_runtime_world_ids", None),
            )
            _control_world_group(scene_manager, scene_manager.pause)

        from infernux.input import Input
        Input.set_game_focused(False)
        _NativeInputManager.instance().set_editor_cursor_capture_allowed(False)
        self._restore_cyclic_gc_after_play(full_collect=False)

        old_state = self._state
        self._state = PlayModeState.PAUSED
        
        self._notify_state_change(old_state, self._state)
        return True
    
    def resume(self) -> bool:
        """
        Resume from pause.
        
        Returns:
            True if successfully resumed
        """
        if self._state != PlayModeState.PAUSED:
            Debug.log_warning("Cannot resume: not currently paused")
            return False
        
        self._step_deltas.clear()
        self._step_completion = None
        scene_manager = self._get_scene_manager()
        if scene_manager:
            _control_world_group(scene_manager, scene_manager.play)

        self._suspend_cyclic_gc_for_play()
        old_state = self._state
        self._state = PlayModeState.PLAYING
        if scene_manager:
            from infernux.components._component_lifecycle import dispatch_application_lifecycle
            dispatch_application_lifecycle(
                "on_application_pause",
                False,
                world_ids=getattr(scene_manager, "_runtime_world_ids", None),
            )
        
        self._notify_state_change(old_state, self._state)
        return True
    
    def toggle_pause(self) -> bool:
        """Toggle between playing and paused states."""
        if self._state == PlayModeState.PLAYING:
            return self.pause()
        elif self._state == PlayModeState.PAUSED:
            return self.resume()
        return False
    
    def step_frame(self):
        """
        Execute a single frame while paused.
        Useful for debugging frame-by-frame.
        """
        if self._state != PlayModeState.PAUSED:
            Debug.log_warning("Step only works when paused")
            return
        
        self._step_deltas.append(None)
        return True

    def step_fixed(self, delta_time: float) -> bool:
        """Request one paused step whose logical frame delta is ``delta_time``.

        The next admitted step uses this explicit delta instead of the last
        wall-clock frame delta, so a manual driver can advance exactly one
        fixed physics step (the engine manual-step interface). The override is consumed
        by exactly one request.
        """
        if self._state != PlayModeState.PAUSED:
            return False
        delta = float(delta_time)
        if not math.isfinite(delta) or delta <= 0.0:
            raise ValueError("step_fixed requires a finite positive delta")
        self._step_deltas.append(delta)
        return True

    def _observe_pending_step(self, manager=None) -> bool:
        """Return whether an admitted group still needs a completion observation."""
        if self._state != PlayModeState.PAUSED:
            self._step_completion = None
        if self._step_completion is None:
            return False
        if manager is None:
            manager = self._get_scene_manager()
        if manager is None:
            return True
        from infernux.lib._Infernux import _RuntimeStepStatus
        status = manager._observe_paused_runtime_step(self._step_completion)
        if status == _RuntimeStepStatus.Pending:
            return True
        if status == _RuntimeStepStatus.Completed:
            self._step_sequence += 1
        else:
            Debug.log_warning("Paused group Step cancelled because a member left its admitted Play frame")
        self._step_completion = None
        return False

    def process_pending_step(self) -> bool:
        """Admit one paused group command at the owner safe point."""
        if self._state != PlayModeState.PAUSED:
            self._step_completion = None
            return False
        if not self._step_deltas and self._step_completion is None:
            return False
        manager = self._get_scene_manager()
        if manager is None or self._observe_pending_step(manager) or not self._step_deltas:
            return False
        if not hasattr(manager, "_request_paused_runtime_step"):
            delta = self._step_deltas.popleft()
            manager.step(delta)
            self._step_sequence += 1
            return True
        # An explicit duration belongs to the group command, including retries.
        group = manager._request_paused_runtime_step(self._step_deltas[0])
        if group is None:
            return False
        self._step_deltas.popleft()
        if group:
            self._step_completion = group
            return True
        return False

    def _prepare_active_scene_for_play(self, snapshot: Optional[Any]) -> bool:
        """Refresh Python component instances while preserving native objects."""
        if not snapshot:
            raise ValueError("Cannot prepare scene for Play Mode: empty snapshot")
        scene_manager = self._get_scene_manager()
        scene = scene_manager.get_active_scene() if scene_manager else None
        if scene is None:
            raise RuntimeError("Cannot prepare scene for Play Mode: no active scene")

        return self._prepare_scene_for_play(scene, snapshot)

    def _prepare_scene_for_play(self, scene, snapshot: Optional[Any]) -> bool:
        if scene is None or not snapshot:
            raise ValueError("Play Mode preparation requires a Scene snapshot")
        from infernux.engine.component_restore import replace_scene_python_components_for_play
        from infernux.renderstack.render_stack import RenderStack

        replace_scene_python_components_for_play(
            scene,
            snapshot,
            asset_database=self._asset_database,
        )
        RenderStack.clear_active_instance(scene)
        scene.set_playing(True)
        return True

    def _prepare_loaded_scenes_for_play(self) -> bool:
        from infernux.application import Application
        from infernux.engine.runtime_worlds import RuntimeWorldSession
        self.clear_runtime_hidden_object_ids()
        self._runtime_world_session = RuntimeWorldSession(Application._current_engine(), self._scene_backups)
        self._runtime_world_session.create(self.initial_world_count)
        return True

    @staticmethod
    def _cancel_runtime_scene_loads() -> None:
        from infernux.scene import SceneManager as RuntimeSceneManager
        from infernux.application import Application
        from infernux.lib import _Infernux
        engine = Application._current_engine()
        for identity in tuple(engine._world_runtimes):
            with _Infernux._RuntimeWorldScope(identity):
                state = RuntimeSceneManager._load_state()
                state._scene_load_generation += 1
                transaction = state._active_scene_transaction
                if transaction is not None and not transaction.is_complete:
                    transaction.cancel()
                RuntimeSceneManager._clear_runtime_load_state()

    # ========================================================================
    # Game Loop Integration
    # ========================================================================
    
    def prepare_frame(self) -> None:
        """Advance each owner's queued scene transaction before frame admission."""
        if not self.is_playing:
            return
        from infernux.lib import _Infernux
        manager = self._get_scene_manager()
        domains = self._runtime_world_session.engine._world_runtimes
        for identity in manager._runtime_world_ids:
            state = domains[identity].scene_loads
            if state._pending_scene_load is not None or state._active_scene_transaction is not None:
                with _Infernux._RuntimeWorldScope(identity):
                    self._scene_manager_api.process_pending_load()

    def _rebuild_active_scene(
        self,
        snapshot: Optional[Any],
        *,
        for_play: bool,
        restore_scene_path: bool = False,
    ) -> bool:
        """Restore *snapshot* into the active scene and recreate Python components.

        This is the core of the unified component mode: play/edit transitions no
        longer try to reset lifecycle flags on existing objects. Instead, the
        active scene is rebuilt from serialized data, producing a fresh native
        component graph and fresh Python component instances.
        """
        if not snapshot:
            Debug.log_warning("Cannot rebuild scene: empty snapshot")
            return False

        scene_manager = self._get_scene_manager()
        if not scene_manager:
            Debug.log_warning("Cannot rebuild scene: no SceneManager")
            return False

        scene = scene_manager.get_active_scene()
        if not scene:
            Debug.log_warning("Cannot rebuild scene: no active scene")
            return False

        return self._rebuild_scene(scene, snapshot, for_play=for_play,
                                   restore_scene_path=restore_scene_path)

    def _rebuild_scene(
        self,
        scene,
        snapshot: Optional[Any],
        *,
        for_play: bool,
        restore_scene_path: bool = False,
    ) -> bool:
        if scene is None or not snapshot:
            Debug.log_warning("Cannot rebuild scene: missing Scene snapshot")
            return False

        from infernux.renderstack.render_stack import RenderStack

        def before_commit():
            # The incoming scene owns a fresh RenderStack instance. Clear the
            # previous scene's singleton before component deserialization so
            # on_after_deserialize() can promote the replacement naturally.
            RenderStack.clear_active_instance(scene)

        def after_publish():
            self.clear_runtime_hidden_object_ids()
            RenderStack.refresh_active_instance(scene)
            if for_play:
                scene.set_playing(True)
            from infernux.components.builtin.sprite_renderer import SpriteRenderer
            SpriteRenderer.init_all_in_scene(scene)

        from infernux.engine.scene_document_transaction import SceneDocumentTransaction
        transaction = SceneDocumentTransaction(
            scene,
            document=snapshot,
            asset_database=self._asset_database,
            clear_registries=True,
            borrow_document=True,
            prefer_loaded_types=True,
            before_commit=before_commit,
            after_publish=after_publish,
        )
        if not transaction.run_to_completion(raise_on_failure=False):
            self._last_rebuild_timings_ms = transaction.phase_timings_ms
            Debug.log_error(f"Cannot rebuild scene: document transaction failed: {transaction.error}")
            return False
        self._last_rebuild_timings_ms = transaction.phase_timings_ms

        # A play/edit transition replaces native objects while preserving
        # their authored IDs. Cached editor projections therefore cannot use
        # identity alone to detect the replacement. Publish the rebuild once
        # so Inspector, render extraction, and other revision consumers all
        # observe the fresh graph on the next frame.
        from infernux.engine.runtime_change_journal import (
            RuntimeChangeDomain,
            runtime_change_journal,
        )

        change_journal = runtime_change_journal()
        change_journal.publish(RuntimeChangeDomain.SCENE_TOPOLOGY, broad=True)
        change_journal.publish(RuntimeChangeDomain.COMPONENT_STRUCTURE, broad=True)
        change_journal.publish(RuntimeChangeDomain.TRANSFORM_LOCAL, broad=True)
        change_journal.publish(RuntimeChangeDomain.TRANSFORM_WORLD, broad=True)
        if restore_scene_path:
            self._restore_scene_file_path()

        return True

    def _restore_loaded_scenes_after_play(self) -> bool:
        """Reactivate the authored graph retained throughout this Play session."""
        scene_manager = self._get_scene_manager()
        if scene_manager is None:
            raise RuntimeError("Cannot reactivate authored scenes without SceneManager")

        from infernux.lib import _Infernux
        from infernux.renderstack.render_stack import RenderStack
        from infernux.components.builtin.sprite_renderer import SpriteRenderer

        with _Infernux._RuntimeWorldScope(scene_manager._authoring_runtime_world_id):
            restored_scenes = {}
            for backup in self._scene_backups:
                scene = scene_manager.get_scene_by_world_id(backup.world_id)
                if scene is not backup.scene:
                    raise RuntimeError(f"Retained authored Scene '{backup.name}' is no longer resident")
                restored_scenes[backup.world_id] = scene

            self.clear_runtime_hidden_object_ids()
            for scene in restored_scenes.values():
                # Play retains the authored Scene. Reuse its graph unless its
                # authoring stack actually changed ownership while it was away.
                if RenderStack.instance(scene) is None:
                    RenderStack.refresh_active_instance(scene)
                SpriteRenderer.init_all_in_scene(scene)
            self._last_rebuild_timings_ms = {}
            self._restore_scene_documents_after_play(restored_scenes)
            self._restore_reloaded_prefabs(restored_scenes.values())
        return True

    def _restore_reloaded_prefabs(self, scenes) -> None:
        if not self._prefab_sources_during_play:
            return
        from infernux.engine.scene_manager import SceneFileManager

        # Rebase the restored authored scene, keeping its pre-Play overrides.
        # Retain only documents that successfully reached the live world.
        sources = self._prefab_sources_during_play
        SceneFileManager.instance()._sync_prefab_scenes(
            scenes, affected_guids=sources.keys(), source_documents=sources,
        )
        sources.clear()

    # ========================================================================
    # Python component helpers (serialization / reload)
    # ========================================================================

    def reload_components_from_script_result(
        self,
        file_path: str,
        *,
        source: bytes | str | None = None,
        code: types.CodeType | None = None,
    ) -> ScriptReloadOutcome:
        """
        Reload all Python components and report whether publication was applied.

        Edit, Play, and Pause all publish through the same stable-class
        transaction.  Existing component/native identities and cross-component
        references therefore never depend on which editor mode observed the
        source revision.
        """
        if self._state in (
            PlayModeState.EDIT,
            PlayModeState.PLAYING,
            PlayModeState.PAUSED,
            PlayModeState.RECOVERY_REQUIRED,
        ):
            return self._reload_play_component_body(
                file_path,
                source=source,
                code=code,
            )
        raise RuntimeError(f"unsupported Play Mode state: {self._state!r}")

    def _get_active_scene_for_script_reload(self):
        scene_manager = self._get_scene_manager()
        return scene_manager.get_active_scene() if scene_manager else None

    def _scenes_for_script_reload(self) -> tuple[Any, ...]:
        scenes = list(self._loaded_scenes())
        scene_manager = self._get_scene_manager()
        get_persistent = (
            getattr(scene_manager, "get_runtime_persistent_scene", None)
            if scene_manager is not None
            else None
        )
        persistent = get_persistent() if callable(get_persistent) else None
        if persistent is not None and persistent not in scenes:
            scenes.append(persistent)
        return tuple(scenes)

    def _find_runtime_object_for_script_reload(self, object_id: int):
        scene_manager = self._get_scene_manager()
        find = (
            getattr(scene_manager, "find_runtime_object_by_id", None)
            if scene_manager is not None
            else None
        )
        if callable(find):
            return find(int(object_id))
        for scene in self._scenes_for_script_reload():
            obj = scene.find_by_id(int(object_id))
            if obj is not None:
                return obj
        return None

    def _replace_edit_component_exact(
        self,
        obj,
        old_component,
        new_component,
    ) -> None:
        """Replace one component while preserving native identity/order."""
        replace = obj.replace_py_component
        try:
            result = replace(old_component, new_component)
            if result is not new_component:
                raise RuntimeError(
                    f"component replacement was rejected on GameObject {obj.id}"
                )
        except Exception:
            # A native binding may have published before reporting a failure.
            # Reverse that partial commit before the outer batch rolls back its
            # earlier members.
            attached = tuple(obj.get_py_components() or ())
            if new_component in attached and old_component not in attached:
                restored = replace(new_component, old_component)
                if restored is not old_component:
                    raise RuntimeError(
                        "component replacement failed and its partial commit "
                        "could not be reversed"
                    )
            raise

    @staticmethod
    def _copy_replacement_lifecycle_state(
        source,
        destination,
        *,
        enabled: bool | None = None,
        awake_called: bool | None = None,
        has_started: bool | None = None,
        execution_order: int | None = None,
    ) -> None:
        """Stage lifecycle mirrors without invoking user lifecycle methods."""
        destination._enabled = bool(
            getattr(source, "_enabled", True) if enabled is None else enabled
        )
        destination._awake_called = bool(
            getattr(source, "_awake_called", False)
            if awake_called is None
            else awake_called
        )
        destination._has_started = bool(
            getattr(source, "_has_started", False)
            if has_started is None
            else has_started
        )
        destination._is_destroyed = False
        destination._execution_order = int(
            getattr(source, "_execution_order", 0)
            if execution_order is None
            else execution_order
        )

    def prepare_script_delete_batch(self, script_guid, file_path, *, error=None):
        from contextlib import nullcontext
        from infernux.lib import _Infernux
        from infernux.engine.runtime_worlds import WorldScriptPublication
        manager = self._get_scene_manager()
        identities = (
            (manager._authoring_runtime_world_id, *manager._runtime_world_ids)
            if hasattr(manager, "_authoring_runtime_world_id")
            else (None,)
        )
        prepared = []
        try:
            for identity in identities:
                scope = _Infernux._RuntimeWorldScope(identity) if identity is not None else nullcontext()
                with scope:
                    batch = self._prepare_script_delete_current_world(script_guid, file_path, error=error)
                    prepared.append((identity, batch))
        except BaseException:
            WorldScriptPublication(prepared, deletion=True).rollback()
            raise
        return WorldScriptDeleteBatch(WorldScriptPublication(prepared, deletion=True))

    def _prepare_script_delete_current_world(
        self,
        script_guid: str,
        file_path: str,
        *,
        error: str | None = None,
    ) -> ScriptDeleteBatch:
        """Stage missing-script replacements for Edit or Play mode."""
        if self._state not in (
            PlayModeState.EDIT, PlayModeState.PLAYING, PlayModeState.PAUSED,
            PlayModeState.RECOVERY_REQUIRED,
        ):
            raise RuntimeError("script deletion is unavailable during scene restoration")
        target_guid = str(script_guid or "").strip()
        if not target_guid:
            raise ValueError("script deletion requires an asset GUID")
        scenes = self._scenes_for_script_reload()
        if not scenes and error is None:
            raise RuntimeError("no resident scene for script deletion")
        from infernux.components.missing_script import MissingScript, create_missing_script_component
        from infernux.components.registry import component_types_for_script_path

        members = []
        for scene in scenes:
            for obj in scene.get_all_objects():
                for index, component in enumerate(list(obj.get_py_components() or ())):
                    if str(getattr(component, "_script_guid", "") or "") != target_guid:
                        continue
                    if error is not None and isinstance(component, MissingScript):
                        component._broken_error = error
                        continue
                    state = self._serialize_py_component(component)
                    fields = dict(state.get("fields", {}))
                    fields["__type_name__"] = state["type_name"]
                    fields["__component_id__"] = state["component_id"]
                    missing = create_missing_script_component(
                        type_name=state["type_name"],
                        script_guid=target_guid,
                        type_guid=state["type_guid"],
                        module_name=state.get("module_name", ""),
                        qualified_name=state.get("qualified_name", ""),
                        fields=fields,
                        error=error or f"Script asset is missing: {file_path}",
                    )
                    missing._reload_enabled = component.__dict__.get("_reload_enabled", state["enabled"])
                    missing.enabled = bool(state["enabled"])
                    missing._script_path = str(file_path or "")
                    missing._deserialize_fields_document(
                        fields,
                        _skip_on_after_deserialize=True,
                    )
                    self._copy_replacement_lifecycle_state(component, missing)
                    if not callable(getattr(obj, "replace_py_component", None)):
                        raise RuntimeError(
                            f"GameObject {obj.id} cannot transactionally replace Python components"
                        )
                    members.append(
                        EditComponentReloadMember(
                            obj.id,
                            component,
                            missing,
                            index,
                        )
                    )
        return ScriptDeleteBatch(
            self,
            tuple(members),
            retired_types=component_types_for_script_path(file_path),
        )

    def commit_script_delete_batch(self, batch: ScriptDeleteBatch) -> int:
        if not isinstance(batch, (ScriptDeleteBatch, WorldScriptDeleteBatch)):
            raise TypeError("batch must be a ScriptDeleteBatch")
        return batch.commit()

    def rollback_script_delete_batch(self, batch: ScriptDeleteBatch) -> None:
        if not isinstance(batch, (ScriptDeleteBatch, WorldScriptDeleteBatch)):
            raise TypeError("batch must be a ScriptDeleteBatch")
        batch.rollback()

    def prepare_script_reload_batch(self, revisions, *, replacing_scene=None, rebuild_helpers=False):
        from contextlib import nullcontext
        from infernux.lib import _Infernux
        from infernux.engine.runtime_worlds import WorldScriptPublication
        manager = self._get_scene_manager()
        identities = (
            (manager._authoring_runtime_world_id, *manager._runtime_world_ids)
            if hasattr(manager, "_authoring_runtime_world_id")
            else (None,)
        )
        revisions = tuple(revisions)
        prepared, members = [], []
        try:
            for identity in identities:
                scope = _Infernux._RuntimeWorldScope(identity) if identity is not None else nullcontext()
                with scope:
                    batch = self._prepare_script_reload_current_world(
                        revisions, replacing_scene=replacing_scene, rebuild_helpers=rebuild_helpers)
                    prepared.append((identity, batch.transaction))
                    members.extend(batch.members)
        except BaseException:
            WorldScriptPublication(prepared).rollback()
            raise
        return ScriptReloadBatch(WorldScriptPublication(prepared), tuple(members))

    def _prepare_script_reload_current_world(
        self,
        revisions: Iterable[ScriptReloadBatchInput],
        *,
        replacing_scene=None,
        rebuild_helpers: bool = False,
    ) -> ScriptReloadBatch:
        """Collect resident-scene targets and stage one stable-class batch."""
        from infernux.components.script_loader import (
            ComponentBodyReloadRequest,
            ScriptReloadRejected,
            stage_component_body_reload_batch,
        )

        if self._state not in (
            PlayModeState.EDIT,
            PlayModeState.PLAYING,
            PlayModeState.PAUSED,
            PlayModeState.RECOVERY_REQUIRED,
        ):
            raise ScriptReloadRejected(
                "batch body reload is unavailable during scene restoration"
            )

        targets_by_guid: dict[str, dict[type, list[object]]] = {}
        missing_by_guid: dict[str, list[tuple[int, int, object, dict]]] = {}
        from infernux.components.missing_script import MissingScript

        for scene in self._scenes_for_script_reload():
            for obj in scene.get_all_objects():
                if not hasattr(obj, "get_py_components"):
                    continue
                for index, component in enumerate(obj.get_py_components() or ()):
                    guid = str(getattr(component, "_script_guid", "") or "")
                    if not guid:
                        continue
                    if (isinstance(component, MissingScript)
                            or component.__dict__.get("_initialization_error") is not None):
                        missing_by_guid.setdefault(guid, []).append(
                            (
                                obj.id,
                                index,
                                component,
                                self._serialize_py_component(component),
                            )
                        )
                        continue
                    targets_by_guid.setdefault(guid, {}).setdefault(
                        type(component),
                        [],
                    ).append(component)
        inputs = tuple(revisions)
        if not inputs:
            raise ValueError("at least one script revision is required")
        requests = []
        members = []
        recovery_members = []
        seen_guids: set[str] = set()
        for revision in inputs:
            if not isinstance(revision, ScriptReloadBatchInput):
                raise TypeError("revisions must contain ScriptReloadBatchInput values")
            path = resolve_script_path(revision.file_path)
            guid = revision.script_guid
            if not guid and self._asset_database and path:
                guid = self._asset_database.get_guid_from_path(path) or ""
            guid = str(guid or "")
            if guid and guid in seen_guids:
                raise ScriptReloadRejected(f"duplicate script GUID in reload batch: {guid}")
            if guid:
                seen_guids.add(guid)
            grouped = targets_by_guid.get(guid, {})
            missing = tuple(missing_by_guid.get(guid, ()))
            instances_by_type = {
                component_type: tuple(instances)
                for component_type, instances in grouped.items()
            }
            target_types = tuple(instances_by_type)
            requests.append(
                ComponentBodyReloadRequest(
                    file_path=path or revision.file_path,
                    target_types=target_types,
                    instances_by_type=instances_by_type,
                    script_guid=guid,
                    source=revision.source,
                    code=revision.code,
                    retire_script_paths=tuple(revision.retire_script_paths),
                )
            )
            members.append(
                ScriptReloadBatchMember(
                    file_path=path or revision.file_path,
                    script_guid=guid,
                    had_live_targets=bool(target_types or missing),
                    target_count=(
                        sum(len(values) for values in instances_by_type.values())
                        + len(missing)
                    ),
                )
            )
            for object_id, index, component, state in missing:
                recovery_members.append(
                    _MissingScriptRecoveryMember(
                        object_id=object_id,
                        component_index=index,
                        missing_component=component,
                        file_path=path or revision.file_path,
                        script_guid=guid,
                        state=state,
                        enabled=bool(component.__dict__.get("_reload_enabled", state.get("enabled", True))),
                        previous_enabled=bool(state.get("enabled", True)),
                        awake_called=bool(getattr(component, "_awake_called", False)),
                        has_started=bool(getattr(component, "_has_started", False)),
                        execution_order=int(getattr(component, "_execution_order", 0)),
                    )
                )
        transaction = stage_component_body_reload_batch(
            tuple(requests),
            replacing_scene=replacing_scene,
            rebuild_helpers=rebuild_helpers and self._state is PlayModeState.EDIT,
        )
        if recovery_members:
            transaction = _MissingScriptRecoveryTransaction(
                self,
                transaction,
                tuple(recovery_members),
            )
        return ScriptReloadBatch(transaction, tuple(members))

    def commit_script_reload_batch(
        self,
        batch: ScriptReloadBatch,
    ) -> ScriptReloadOutcome:
        """Commit one prepared batch and refresh dispatch only after all plans apply."""
        if not isinstance(batch, ScriptReloadBatch):
            raise TypeError("batch must be a ScriptReloadBatch")
        try:
            changed_by_type = batch.commit()
        except Exception as exc:
            return ScriptReloadOutcome(
                False,
                batch.had_live_targets,
                0,
                str(exc),
            )
        if changed_by_type:
            from infernux.engine.undo import _bump_inspector_structure
            _bump_inspector_structure()
        recovered_count = int(getattr(batch.transaction, "recovered_count", 0) or 0)
        return ScriptReloadOutcome(
            True,
            batch.had_live_targets,
            len(changed_by_type) + recovered_count,
            "",
        )

    def rollback_script_reload_batch(self, batch: ScriptReloadBatch) -> None:
        """Explicitly undo a successful or failed batch publication."""
        if not isinstance(batch, ScriptReloadBatch):
            raise TypeError("batch must be a ScriptReloadBatch")
        batch.rollback()

    def finalize_script_reload_batch(self, batch: ScriptReloadBatch) -> None:
        """Finalize native schema publication after the outer LKG commit."""
        if not isinstance(batch, ScriptReloadBatch):
            raise TypeError("batch must be a ScriptReloadBatch")
        batch.finalize()

    def _reload_play_component_body(
        self,
        file_path: str,
        *,
        source: bytes | str | None = None,
        code: types.CodeType | None = None,
    ) -> ScriptReloadOutcome:
        """Apply a body-only reload and report publication success explicitly."""
        if self._asset_database is None:
            raise RuntimeError("script reload requires AssetDatabase")

        script_path_abs = resolve_script_path(file_path)
        if not script_path_abs or not os.path.isfile(script_path_abs):
            raise FileNotFoundError(f"script reload source was not found: {file_path}")
        target_guid = self._asset_database.get_guid_from_path(script_path_abs)
        if not target_guid:
            raise RuntimeError(
                f"script reload source is not registered in AssetDatabase: {script_path_abs}"
            )

        from infernux.components.script_loader import (
            ScriptReloadRejected,
            get_script_error_by_path,
            set_script_error,
        )

        try:
            batch = self.prepare_script_reload_batch((
                ScriptReloadBatchInput(
                    file_path=script_path_abs,
                    script_guid=target_guid,
                    source=source,
                    code=code,
                ),
            ))
            outcome = self.commit_script_reload_batch(batch)
            if not outcome.success:
                raise ScriptReloadRejected(outcome.error or "batch body reload failed")
            self.finalize_script_reload_batch(batch)
            return outcome
        except Exception as exc:
            diagnostic = get_script_error_by_path(script_path_abs)
            message = diagnostic or str(exc)
            if isinstance(exc, ScriptReloadRejected) or not diagnostic:
                set_script_error(script_path_abs, message)
            Debug.log_error(
                f"Script hot reload rejected for {os.path.basename(script_path_abs)}: {message}",
                source_file=script_path_abs,
            )
            return ScriptReloadOutcome(False, True, 0, message)


    def mark_components_missing_for_script(self, script_guid: str, file_path: str, *, error=None) -> int:
        """Replace instances of an unavailable source while retaining their authored fields."""
        batch = self.prepare_script_delete_batch(script_guid, file_path, error=error)
        replaced = self.commit_script_delete_batch(batch)
        batch.finalize()
        if replaced:
            from infernux.engine.undo import _bump_inspector_structure

            _bump_inspector_structure()
        return replaced

    # ========================================================================
    # Scene Snapshot (for runtime isolation)
    # ========================================================================

    # ========================================================================
    # Python Component Restoration (after C++ scene deserialize)
    # ========================================================================

    # ========================================================================
    # Scene State Management  
    # ========================================================================
    
    def _save_scene_state(self):
        """
        Save scene state before entering play mode.
        Uses the typed C++ Scene document which includes:
        - All GameObjects with their hierarchy
        - Transform data
        - C++ components (MeshRenderer, etc.)
        - Python component metadata (script GUID, fields)
        Also saves the current scene file path so we can return to
        the correct scene if the user switches scenes during play.
        """
        scene_manager = self._get_scene_manager()
        if scene_manager is None:
            raise RuntimeError("Cannot enter Play Mode without SceneManager")
        active_scene = scene_manager.get_active_scene()
        if active_scene is None:
            raise RuntimeError("Cannot enter Play Mode without an active scene")

        from infernux.engine.scene_manager import SceneFileManager

        sfm = SceneFileManager.instance()
        if sfm is None:
            raise RuntimeError("Cannot enter Play Mode without SceneFileManager")
        from infernux.engine.interaction import DocumentRegistry

        registry = DocumentRegistry.instance()
        backups = []
        for scene in self._loaded_scenes():
            snapshot = scene._capture_play_mode_snapshot()
            document_id = sfm.document_id_for_scene(scene)
            if not document_id and scene is active_scene:
                document_id = sfm.document_id
            document = registry.get(document_id) if document_id else None
            backups.append(
                _PlaySceneBackup(
                    world_id=int(getattr(scene, "world_id", 0) or 0),
                    name=str(getattr(scene, "name", "Scene") or "Scene"),
                    scene=scene,
                    snapshot=snapshot,
                    document_id=document_id,
                    resource_path=(
                        sfm._binding_for_document(document_id).resource_path
                        if document_id and sfm._binding_for_document(document_id) is not None
                        else sfm.current_scene_path if scene is active_scene else None
                    ),
                    revision=document.revision if document is not None else 0,
                    saved_revision=document.saved_revision if document is not None else 0,
                    document_state=document.state if document is not None else None,
                    was_active=scene is active_scene,
                )
            )
        self._scene_backups = tuple(backups)
        self._prefab_sources_during_play.clear()
        active_backup = next(backup for backup in backups if backup.was_active)
        self._scene_backup = active_backup.snapshot
        self._scene_path_backup = active_backup.resource_path
        self._scene_document_id_backup = active_backup.document_id
        self._scene_revision_backup = active_backup.revision
        self._scene_saved_revision_backup = active_backup.saved_revision
        self._scene_document_state_backup = active_backup.document_state

    def _loaded_scenes(self) -> tuple[Any, ...]:
        scene_manager = self._get_scene_manager()
        if scene_manager is None:
            return ()
        get_scene_at = getattr(scene_manager, "get_scene_at", None)
        count = int(getattr(scene_manager, "scene_count", 0) or 0)
        if callable(get_scene_at) and count > 0:
            return tuple(
                scene
                for index in range(count)
                if (scene := get_scene_at(index)) is not None
            )
        get_active_scene = getattr(scene_manager, "get_active_scene", None)
        if not callable(get_active_scene):
            return ()
        active = get_active_scene()
        return (active,) if active is not None else ()

    def _restore_scene_documents_after_play(
        self,
        restored_scenes: dict[int, Any],
    ) -> None:
        from infernux.engine.scene_manager import SceneFileManager
        from infernux.engine.interaction import DocumentRegistry, DocumentState

        sfm = SceneFileManager.instance()
        if sfm is None:
            raise RuntimeError("Cannot restore Play Mode scenes without SceneFileManager")
        registry = DocumentRegistry.instance()
        sfm.restore_loaded_scene_bindings(
            (
                restored_scenes[backup.world_id],
                backup.resource_path or "",
                backup.document_id,
            )
            for backup in self._scene_backups
            if backup.document_id
        )
        active_backup = None
        for backup in self._scene_backups:
            if backup.document_id:
                document = registry.require(backup.document_id)
                registry.restore_revision_state(
                    backup.document_id,
                    revision=backup.revision,
                    saved_revision=backup.saved_revision,
                    state=(document.state if DocumentState.CONFLICT in (document.state, backup.document_state)
                           else backup.document_state or DocumentState.READY),
                )
            if backup.was_active:
                active_backup = backup
        if active_backup is None:
            raise RuntimeError("Play Mode snapshot has no active Scene")
        active_scene = restored_scenes[active_backup.world_id]
        if not sfm.activate_loaded_scene(active_scene):
            raise RuntimeError("Cannot restore the active Scene document after Play Mode")
        if sfm.current_scene_path:
            # The Scene view owns its navigation state across Play sessions.
            sfm._remember_last_scene(sfm.current_scene_path)

    def _restore_scene_file_path(self):
        """Restore the exact editor Scene document identity after Play Mode."""
        if not self._scene_document_id_backup:
            return
        from infernux.engine.scene_manager import SceneFileManager
        sfm = SceneFileManager.instance()
        if sfm is None:
            raise RuntimeError("Cannot restore Play Mode scene without SceneFileManager")
        from infernux.engine.interaction import (
            DocumentIdentityKind,
            DocumentRegistry,
            DocumentState,
        )

        registry = DocumentRegistry.instance()
        document = registry.require(self._scene_document_id_backup)
        current_path = (
            sfm._scene_path_for_guid(document.key.identity)
            if document.key.identity_kind is DocumentIdentityKind.ASSET_GUID
            else self._scene_path_backup
        )
        path_changed = sfm.current_scene_path != current_path
        sfm._current_scene_path = current_path
        sfm._scene_document_id = document.document_id
        registry.restore_revision_state(
            document.document_id,
            revision=self._scene_revision_backup,
            saved_revision=self._scene_saved_revision_backup,
            state=(document.state if DocumentState.CONFLICT in (document.state, self._scene_document_state_backup)
                   else self._scene_document_state_backup or DocumentState.READY),
        )
        if path_changed and sfm._on_scene_changed:
            sfm._on_scene_changed()
        # Reassert the authored scene at the Stop boundary so the next Editor
        # launch returns to the pre-play document.
        if sfm.current_scene_path:
            sfm._remember_last_scene(sfm.current_scene_path)
    
    # ========================================================================
    # Event System
    # ========================================================================
    
    def add_state_change_listener(self, callback: Callable[[PlayModeEvent], None]):
        """Add a listener for play mode state changes."""
        if callback not in self._state_change_listeners:
            self._state_change_listeners.append(callback)
    
    def remove_state_change_listener(self, callback: Callable[[PlayModeEvent], None]):
        """Remove a state change listener."""
        if callback in self._state_change_listeners:
            self._state_change_listeners.remove(callback)
    
    def _mark_native_scene_temporal_discontinuity(self) -> None:
        """Ask the renderer to drop Game/Scene caches on the next frame."""
        from infernux.lib import SceneManager as NativeSceneManager

        native = NativeSceneManager.instance()
        if native is not None:
            native.mark_temporal_discontinuity()

    def _notify_state_change(self, old_state: PlayModeState, new_state: PlayModeState):
        """Notify all listeners of state change."""
        # Retain the authored -> runtime identity table for the whole Play
        # session: Stop retires the runtime World before the authored Scenes are
        # rebound, so the selection translation needs the ids after that close.
        if new_state is PlayModeState.PLAYING and self._runtime_world_session is not None:
            self._retained_object_id_map = dict(self._runtime_world_session.object_id_remap)
            self._retained_component_id_map = dict(self._runtime_world_session.component_id_remap)
        # Tell the C++ renderer whether we're in play mode so it can
        # bypass the editor FPS cap and idle sleep.
        is_playing = new_state in (PlayModeState.PLAYING, PlayModeState.PAUSED)
        if self._native_engine is not None:
            self._native_engine.set_play_mode_rendering(is_playing)

        event = PlayModeEvent(
            old_state=old_state,
            new_state=new_state,
            timestamp=time.time()
        )
        
        try:
            for listener in self._state_change_listeners:
                listener(event)
        finally:
            if new_state is PlayModeState.EDIT:
                self._retained_object_id_map.clear()
                self._retained_component_id_map.clear()
    
