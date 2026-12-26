"""ParticleGraph runtime component."""

from __future__ import annotations

import copy
import math
import os
import struct
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Optional
from weakref import WeakValueDictionary

if TYPE_CHECKING:
    import numpy as np

from infernux.application import Application
from infernux.core.asset_ref import ParticleGraphRef
from infernux.core.shader import Shader
from infernux.debug import Debug
from infernux.graph import (
    AssetReference,
    ValueType,
)
from infernux.graph.ramp import AnimationCurve, Gradient
from infernux.particle import (
    GpuParticleEmitterController,
    EmitterShapeKind,
    ParticleArtifactRegistry,
    ParticleGraphAsset,
    ParticleRuntimeCompatibility,
    classify_emitter_update,
)
from infernux.components._gizmo_ids import ICON_KIND_PARTICLE
from infernux.lib import Vector3
from .component import InxComponent
from .decorators import add_component_menu, disallow_multiple
from .fields import get_raw_field_value, serialized_field
from ._particle_publication import _GpuParticlePublication, _GpuParticlePublicationBatch
from ._particle_system_gpu_graph import _EmitterSnapshot, _ParticleGpuGraphMixin
from ._particle_system_gizmos import _ParticleGizmoMixin
from ._particle_system_bindings import _ParticleGpuBindingMixin
from ._particle_system_overrides import _ParticleOverrideMixin
from ._particle_system_support import (  # noqa: F401
    _RUNTIME_BATCH_IDS,
    _RUNTIME_BATCH_ID_LOCK,
    _particle_numpy,
    _is_skinned_mesh_source_document,
    _normalize_mesh_source_value,
    _resolve_skinned_mesh_source,
    _allocate_runtime_batch_id,
    ParticleBoundsMode,
    ParticleOffscreenPolicy,
    _decode_gpu_state_value,
)


@disallow_multiple
@add_component_menu("VFX/Particle System")
class ParticleSystem(_ParticleGpuGraphMixin, _ParticleGizmoMixin, _ParticleGpuBindingMixin, _ParticleOverrideMixin, InxComponent):
    _display_name_key = "component.particle_system"
    _PREROLL_STEP_SECONDS = 1.0 / 60.0
    _MAX_PREROLL_STEPS = 4096
    _native_publication_batch_depth = 0
    _hot_reload_systems = WeakValueDictionary()
    _native_publication_batch: dict[int, _GpuParticlePublication] = {}
    _native_publication_batch_error: Exception | None = None

    @classmethod
    def _begin_native_publication_batch(cls) -> None:
        if cls._native_publication_batch_depth == 0:
            cls._native_publication_batch = {}
            cls._native_publication_batch_error = None
        cls._native_publication_batch_depth += 1

    @classmethod
    def _end_native_publication_batch(cls, *, commit: bool) -> None:
        if cls._native_publication_batch_depth <= 0:
            return
        if not commit and cls._native_publication_batch_error is None:
            cls._native_publication_batch_error = RuntimeError("particle scene publication was cancelled")
        cls._native_publication_batch_depth -= 1
        if cls._native_publication_batch_depth:
            return
        pending = tuple(cls._native_publication_batch.values())
        failure = cls._native_publication_batch_error
        cls._native_publication_batch = {}
        cls._native_publication_batch_error = None
        if not commit:
            for item in pending:
                item.component._restore_serialized_overrides()
            return
        batch = None
        try:
            if failure is not None:
                raise RuntimeError("particle scene publication preparation failed") from failure
            if not pending:
                return
            batch = _GpuParticlePublicationBatch(pending)
            batch.bind()
            batch.advance()
        except Exception as exc:
            if batch is not None:
                batch.cancel()
            else:
                for item in pending:
                    item.component._restore_serialized_overrides()
            for item in pending:
                item.component._report_compile_failure(exc)
            raise

    def _submit_gpu_publication(self, publication: _GpuParticlePublication) -> None:
        request = publication.request
        programs, removed = request['programs'], request['remove_ids']
        if programs:
            ParticleSystem._hot_reload_systems[id(self)] = self
        if type(self)._native_publication_batch_depth:
            pending = type(self)._native_publication_batch
            previous = pending.get(self._batch_id)
            if previous is not None:
                live_ids = {program["id"] for program in programs}
                request["remove_ids"] = sorted((set(previous.request["remove_ids"]) | set(removed)) - live_ids)
            pending[self._batch_id] = publication
            return
        batch = _GpuParticlePublicationBatch((publication,))
        batch.bind()
        try:
            batch.advance()
        except Exception:
            batch.cancel()
            raise

    def _advance_pending_gpu_publication(self) -> None:
        batch = self._pending_gpu_publication
        if batch is None:
            return
        pending = batch.items
        try:
            batch.advance()
        except Exception as exc:
            batch.cancel()
            for item in pending:
                component = item.component
                component._report_compile_failure(exc)

    def _restore_serialized_overrides(self) -> None:
        self._parameter_overrides = self._decode_parameter_overrides()
        self._emitter_overrides = self._decode_emitter_overrides()

    def _has_unpublished_candidate(self) -> bool:
        return (self._runtime_rebuild_pending or self._pending_gpu_publication is not None
                or self._batch_id in type(self)._native_publication_batch)

    def _publication_authoring_state(self) -> tuple:
        return (
            get_raw_field_value(self, '_parameter_overrides_json'),
            get_raw_field_value(self, '_emitter_overrides_json'),
            self._playing, self._explicit_playback, self._instance_random_seed(),
            self._authored_should_autoplay(), bool(get_raw_field_value(self, 'prewarm')),
            copy.deepcopy(self._parameter_overrides), copy.deepcopy(self._emitter_overrides),
        )

    def _authoring_metadata(self):
        metadata = self._particle_metadata
        if metadata is not None:
            return metadata
        # Initial scene lifecycle callbacks may inspect the prepared schema to
        # author instance fields. Runtime controllers remain unpublished.
        pending = type(self)._native_publication_batch.get(self._batch_id)
        if pending is None and self._pending_gpu_publication is not None:
            pending = next((item for item in self._pending_gpu_publication.items if item.component is self), None)
        return pending.metadata if pending is not None else None

    # Scene icon: particle burst billboard at the system origin, so an emitter
    # stays selectable even when it is not currently emitting anything.
    _gizmo_icon_color = (0.62, 0.82, 1.0)
    _gizmo_icon_kind = ICON_KIND_PARTICLE
    graph: ParticleGraphRef = serialized_field(
        default=None,
        asset_type="ParticleGraph",
        tooltip="ParticleGraph or ParticleScript asset",
        display_name_key="particle_system.graph",
    )
    simulation_speed: float = serialized_field(
        default=1.0,
        range=(0.0, 10.0),
        display_name_key="particle_system.simulation_speed",
    )
    play_on_awake: bool = serialized_field(
        default=True,
        display_name_key="particle_system.play_on_awake",
    )
    random_seed: int = serialized_field(
        default=0,
        range=(0, 2147483647),
        display_name_key="particle_system.random_seed",
        tooltip="Fixed scene-instance seed. Emitter seeds remain part of the ParticleGraph asset.",
    )
    prewarm: bool = serialized_field(
        default=False,
        display_name_key="particle_system.prewarm",
        tooltip="Simulate one complete loop on the GPU before the first visible frame.",
    )
    offscreen_policy: ParticleOffscreenPolicy = serialized_field(
        default=ParticleOffscreenPolicy.ALWAYS_SIMULATE,
        display_name_key="particle_system.offscreen_policy",
        enum_labels=[
            "particle_system.offscreen_policy.always_simulate",
            "particle_system.offscreen_policy.pause_when_offscreen",
        ],
        tooltip="Always Simulate preserves gameplay timing. Pause When Offscreen skips GPU simulation when no camera sees the system.",
    )
    bounds_mode: ParticleBoundsMode = serialized_field(
        default=ParticleBoundsMode.AUTOMATIC,
        display_name_key="particle_system.bounds_mode",
        enum_labels=[
            "particle_system.bounds_mode.automatic",
            "particle_system.bounds_mode.manual",
        ],
        tooltip="Automatic reduces live GPU particles; Manual uses the local bounds below.",
    )
    manual_bounds_center: Vector3 = serialized_field(
        default=Vector3(0.0, 0.0, 0.0),
        display_name_key="particle_system.manual_bounds_center",
    )
    manual_bounds_size: Vector3 = serialized_field(
        default=Vector3(10.0, 10.0, 10.0),
        display_name_key="particle_system.manual_bounds_size",
        tooltip="Local-space full size. Negative components are treated as their absolute size.",
    )
    _parameter_overrides_json: str = serialized_field(default="{}", hidden=True)
    _emitter_overrides_json: str = serialized_field(default="{}", hidden=True)

    _gpu_controllers: list[GpuParticleEmitterController]
    _gpu_emitter_ids: list[int]
    _gpu_emitter_indices: list[int]
    _emitter_reload_compatibility: tuple[ParticleRuntimeCompatibility | None, ...]
    _particle_kernel = None
    _particle_gpu_layouts: tuple[dict, ...]
    _particle_metadata = None
    _particle_event_types: tuple[dict, ...]
    _artifact_revision: int = 0
    _artifact_registry_revision: int = 0
    _artifact_source_key: str = ""
    _graph_simulation_time_ticks: int = 0
    _unsubmitted_simulation_seconds: float = 0.0
    _unsubmitted_emitter_seconds: dict[int, float]
    _emitter_to_world_cache: Optional[_EmitterSnapshot] = None
    _gpu_transform_buffers: dict[bool, "np.ndarray"]
    _batch_id: int = 0
    _gpu_diagnostic_requests: set[int]
    _gpu_view_diagnostic_requests: set[tuple[str, int, int]]
    _parameter_overrides: dict[str, object]
    _emitter_overrides: dict[str, dict[str, bool]]
    _prewarm_pending_emitters: set[str]
    _pending_seek_seconds: dict[str, float]
    _serialized_parameter_overrides_cache: str
    _serialized_emitter_overrides_cache: str
    _playing: bool = False
    _explicit_playback: bool = False
    _playback_policy_ready: bool = False
    _editor_preview_active: bool = False
    _editor_preview_play_requested: bool = True
    _editor_preview_muted_emitters: set[str]
    _editor_preview_solo_emitters: set[str]
    _emitter_mesh_gizmo_bounds: dict[str, tuple[float, ...]]
    _gpu_update_dirty: bool = True
    _compile_retry_at: float = 0.0
    _last_compile_error: str = ""
    _last_compile_error_log_at: float = 0.0
    _INSTANCE_OVERRIDE_FIELDS = frozenset(
        {"_parameter_overrides_json", "_emitter_overrides_json"}
    )

    def __setattr__(self, name, value):
        # Inspector/undo writes go through the serialized descriptor.  Mark
        # only the two instance-policy documents dirty here so update() can
        # skip two descriptor reads and JSON comparisons on stable frames.
        if name in type(self)._INSTANCE_OVERRIDE_FIELDS:
            self.__dict__["_instance_overrides_dirty"] = True
        super().__setattr__(name, value)
    _runtime_definition_signature: tuple
    _runtime_rebuild_pending: bool = False
    _pending_gpu_publication: _GpuParticlePublicationBatch | None = None
    _output_materials: dict[tuple[str, str], object]

    def awake(self):
        if hasattr(self, "_gpu_controllers"):
            self._remove_native_batch()
        # Instantiated copies can deserialize and bind before Awake. Auto-play
        # must wait until the copied play_on_awake value is the live policy.
        self._explicit_playback = False
        self._sync_authored_playback_policy()
        self._initialize_runtime_state(bool(self._playing))
        self._playback_policy_ready = True

    def _initialize_runtime_state(self, playing: bool) -> None:
        ParticleSystem._hot_reload_systems.pop(id(self), None)
        self._gpu_controllers = []
        self._gpu_emitter_ids = []
        self._gpu_emitter_indices = []
        self._emitter_reload_compatibility = ()
        self._particle_kernel = None
        self._particle_gpu_layouts = ()
        self._particle_metadata = None
        self._particle_event_types = ()
        self._artifact_revision = 0
        self._shader_runtime_revision = Shader._runtime_revision
        self._artifact_registry_revision = int(
            getattr(ParticleArtifactRegistry, "_revision", 0)
        )
        self._artifact_source_key = ""
        self._graph_simulation_time_ticks = 0
        self._unsubmitted_simulation_seconds = 0.0
        self._unsubmitted_emitter_seconds = {}
        self._emitter_to_world_cache = None
        self._gpu_transform_buffers = {}
        self._gpu_diagnostic_requests = set()
        self._gpu_view_diagnostic_requests = set()
        self._serialized_parameter_overrides_cache = str(
            get_raw_field_value(self, "_parameter_overrides_json") or "{}"
        )
        self._serialized_emitter_overrides_cache = str(
            get_raw_field_value(self, "_emitter_overrides_json") or "{}"
        )
        self._instance_overrides_dirty = False
        self._parameter_overrides = self._decode_parameter_overrides()
        self._emitter_overrides = self._decode_emitter_overrides()
        self._published_emitter_overrides = copy.deepcopy(self._emitter_overrides)
        self._prewarm_pending_emitters = set()
        self._pending_seek_seconds = {}
        self._batch_id = _allocate_runtime_batch_id()
        self._playing = bool(playing)
        self._editor_preview_active = False
        self._editor_preview_play_requested = True
        self._editor_preview_muted_emitters = set()
        self._editor_preview_solo_emitters = set()
        self._emitter_mesh_gizmo_bounds = {}
        self._gpu_update_dirty = True
        self._compile_retry_at = 0.0
        self._last_compile_error = ""
        self._last_compile_error_log_at = 0.0
        self._runtime_definition_signature = self._definition_signature()
        self._runtime_rebuild_pending = False
        self._pending_gpu_publication = None
        self._output_materials = {}

    def _ensure_runtime_state(self, *, playing: bool = False) -> None:
        if not hasattr(self, "_gpu_controllers"):
            self._initialize_runtime_state(playing)
            return

        # Inactive components may be deserialized without receiving awake().
        # Editor preview and diagnostics can still touch them, so the native
        # graph identity is part of the runtime-state invariant, not merely an
        # awake-time detail.
        if int(self._batch_id) <= 0:
            if getattr(self, "_gpu_controllers", ()) or getattr(
                self, "_gpu_emitter_ids", ()
            ):
                raise RuntimeError(
                    "ParticleSystem has resident GPU state without a valid graph identity"
                )
            self._initialize_runtime_state(
                bool(playing or self._playing)
            )
            return

        # Undo/redo restores serialized fields on the existing component. Older
        # or partially initialized instances can therefore retain native GPU
        # state while missing decoded authoring caches. Repair those caches
        # without destroying the live particle graph.
        if not hasattr(self, "_serialized_parameter_overrides_cache"):
            self._serialized_parameter_overrides_cache = str(
                get_raw_field_value(self, "_parameter_overrides_json") or "{}"
            )
            self._instance_overrides_dirty = True
        if not hasattr(self, "_serialized_emitter_overrides_cache"):
            self._serialized_emitter_overrides_cache = str(
                get_raw_field_value(self, "_emitter_overrides_json") or "{}"
            )
            self._instance_overrides_dirty = True
        if not hasattr(self, "_parameter_overrides"):
            self._parameter_overrides = self._decode_parameter_overrides()
        if not hasattr(self, "_emitter_overrides"):
            self._emitter_overrides = self._decode_emitter_overrides()
        if not hasattr(self, "_output_materials"):
            self._output_materials = {}
        if not hasattr(self, "_gpu_update_dirty"):
            self._gpu_update_dirty = True

    def _deserialized_play_state(self) -> bool:
        """Resolve the initial runtime state for a freshly restored instance."""
        playing = bool(self._playing)
        if int(self._batch_id) > 0:
            return playing
        from infernux.application import Application

        if Application.is_player():
            return bool(get_raw_field_value(self, "play_on_awake"))
        try:
            from infernux.engine.play_mode import PlayModeManager

            manager = PlayModeManager.instance()
            if manager is not None and manager.is_playing:
                return bool(get_raw_field_value(self, "play_on_awake"))
        except (ImportError, AttributeError, ReferenceError, RuntimeError):
            pass
        return playing

    def on_before_serialize(self) -> None:
        """Persist live instance overrides before clone, save, or undo snapshots."""
        if self._has_unpublished_candidate():
            return
        if hasattr(self, "_parameter_overrides"):
            self._store_parameter_overrides()
        if hasattr(self, "_emitter_overrides"):
            self._store_emitter_overrides()

    def on_after_deserialize(self) -> None:
        """Reconcile serialized authoring state after load, undo, or redo."""
        self._ensure_runtime_state(playing=self._deserialized_play_state())
        self._sync_serialized_instance_overrides()
        self.on_validate()

    def _detach_native_binding_for_replacement(self) -> None:
        """Retire native GPU state before replacing the Python component mirror."""
        if hasattr(self, "_gpu_controllers"):
            self._remove_native_batch()
            self._clear_runtime_state()
        super()._detach_native_binding_for_replacement()

    def _authored_should_autoplay(self) -> bool:
        return bool(get_raw_field_value(self, "play_on_awake"))

    def _sync_authored_playback_policy(self) -> None:
        if self._explicit_playback:
            return
        self._playing = self._authored_should_autoplay()

    def start(self):
        self._sync_authored_playback_policy()
        if not self._playback_policy_ready:
            return
        if not self._has_runtime():
            self._load_saved_artifact()

    def on_enable(self):
        self._sync_authored_playback_policy()
        if not self._playback_policy_ready:
            return
        if hasattr(self, "_gpu_controllers") and not self._has_runtime():
            self._load_saved_artifact()

    def play(self, emitter: int | str | None = None) -> bool:
        self._explicit_playback = True
        if not self._has_runtime() and not self._load_saved_artifact(force=True):
            return False
        if emitter is None:
            self._playing = True
            self._gpu_update_dirty = True
            runtimes = tuple(getattr(self, "_gpu_controllers", ()))
            for emitter_index, runtime in zip(
                getattr(self, "_gpu_emitter_indices", ()), runtimes
            ):
                runtime.play()
                self._set_gpu_emitter_playing(emitter_index, True)
            return bool(runtimes)
        emitter_index = self._resolve_emitter_index(emitter)
        if emitter_index is None:
            return False
        runtime = self._runtime_at(emitter_index)
        if runtime is None:
            return False
        self._playing = True
        self._gpu_update_dirty = True
        runtime.play()
        self._set_gpu_emitter_playing(emitter_index, True)
        return True

    def pause(self, emitter: int | str | None = None) -> bool:
        if emitter is None:
            self._playing = False
            self._gpu_update_dirty = True
            runtimes = tuple(getattr(self, "_gpu_controllers", ()))
            for emitter_index, runtime in zip(
                getattr(self, "_gpu_emitter_indices", ()), runtimes
            ):
                runtime.pause()
                self._set_gpu_emitter_playing(emitter_index, False)
            return bool(runtimes)
        emitter_index = self._resolve_emitter_index(emitter)
        if emitter_index is None:
            return False
        runtime = self._runtime_at(emitter_index)
        if runtime is None:
            return False
        runtime.pause()
        self._gpu_update_dirty = True
        self._set_gpu_emitter_playing(emitter_index, False)
        return True

    def stop(self, emitter: int | str | None = None) -> bool:
        if emitter is None:
            self._explicit_playback = False
            self._playing = False
            self._gpu_update_dirty = True
            self._graph_simulation_time_ticks = 0
            self._prewarm_pending_emitters.clear()
            self._pending_seek_seconds.clear()
            for emitter_index, runtime in zip(
                getattr(self, "_gpu_emitter_indices", ()),
                getattr(self, "_gpu_controllers", ()),
            ):
                runtime.reset(playing=False)
                self._set_gpu_emitter_playing(emitter_index, False)
            self._reset_gpu_emitters()
            return bool(self._gpu_controllers)
        emitter_index = self._resolve_emitter_index(emitter)
        if emitter_index is None:
            return False
        runtime = self._runtime_at(emitter_index)
        if runtime is None:
            return False
        runtime.reset(playing=False)
        self._gpu_update_dirty = True
        self._set_gpu_emitter_playing(emitter_index, False)
        stable_id = self._emitter_stable_id(emitter_index)
        self._prewarm_pending_emitters.discard(stable_id)
        self._pending_seek_seconds.pop(stable_id, None)
        self._reset_gpu_emitters(emitter_index)
        return True

    def has_parameter(self, name: str) -> bool:
        return self._find_exposed_parameter(name, compile_if_needed=True) is not None

    def exposed_parameter_schema(self) -> list[dict]:
        """Return the current instance-editable ParticleGraph parameter schema."""
        self._sync_serialized_instance_overrides()
        if self._authoring_metadata() is None:
            self._load_saved_artifact()
        metadata = self._authoring_metadata()
        result = []
        for parameter in getattr(metadata, "parameters", ()):
            if not parameter.exposed:
                continue
            value = self._parameter_overrides.get(
                parameter.stable_id, parameter.default
            )
            result.append(
                {
                    "stable_id": parameter.stable_id,
                    "name": parameter.name,
                    "type": parameter.value_type.value_type.value,
                    "default": copy.deepcopy(parameter.default),
                    "value": copy.deepcopy(value),
                    "category": parameter.category,
                    "tooltip": parameter.tooltip,
                    "hdr": bool(getattr(parameter, "hdr", False)),
                }
            )
        return result

    def emitter_instance_schema(self) -> list[dict]:
        """Return per-component playback controls for every graph emitter."""
        self._sync_serialized_instance_overrides()
        if self._authoring_metadata() is None:
            self._load_saved_artifact()
        metadata = self._authoring_metadata()
        result = []
        for index, emitter in enumerate(getattr(metadata, "emitters", ())):
            options = self._emitter_instance_options(emitter.stable_id)
            result.append(
                {
                    "index": index,
                    "stable_id": emitter.stable_id,
                    "name": str(getattr(emitter, "name", emitter.stable_id)),
                    "enabled": options["enabled"],
                    "play_on_start": options["play_on_start"],
                }
            )
        return result

    def set_emitter_options(
        self,
        emitter: int | str,
        *,
        enabled: bool | None = None,
        play_on_start: bool | None = None,
    ) -> bool:
        """Set scene-instance emitter policy without modifying the graph asset."""
        if enabled is not None and type(enabled) is not bool:
            raise TypeError("particle emitter enabled must be a boolean")
        if play_on_start is not None and type(play_on_start) is not bool:
            raise TypeError("particle emitter play_on_start must be a boolean")
        self._sync_serialized_instance_overrides()
        emitter_index = self._resolve_emitter_index(emitter)
        if emitter_index is None:
            return False
        stable_id = self._emitter_stable_id(emitter_index)
        previous = self._emitter_instance_options(stable_id)
        updated = {
            "enabled": previous["enabled"] if enabled is None else enabled,
            "play_on_start": (
                previous["play_on_start"]
                if play_on_start is None
                else play_on_start
            ),
        }
        if updated == previous:
            return False
        self._emitter_overrides[stable_id] = updated
        if self._has_unpublished_candidate():
            return True
        self._store_emitter_overrides()
        self._apply_emitter_instance_options(emitter_index)
        self._gpu_update_dirty = True
        return True

    def set_parameter(self, name: str, value) -> None:
        parameter = self._require_exposed_parameter(name)
        self._set_resolved_parameter(parameter, value)

    def _set_resolved_parameter(self, parameter, value) -> None:
        normalized = self._normalize_parameter_value(parameter, value)
        current = self._parameter_overrides.get(parameter.stable_id, parameter.default)
        if current == normalized:
            if self._has_unpublished_candidate():
                return
            if parameter.value_type.value_type not in {ValueType.TEXTURE2D, ValueType.MESH}:
                # An explicit setter still authors this range after the GPU
                # has changed it; the CPU override is not a GPU readback.
                self._upload_parameter_overrides((parameter.stable_id,))
                self._refresh_parameter_material_bindings((parameter.stable_id,))
            return
        marker = object()
        previous = self._parameter_overrides.get(parameter.stable_id, marker)
        self._parameter_overrides[parameter.stable_id] = normalized
        if self._has_unpublished_candidate():
            return  # The retained candidate absorbs edits; the live graph stays unchanged.
        if (
            parameter.value_type.value_type in {ValueType.TEXTURE2D, ValueType.MESH}
            and self._has_runtime()
            and not self._load_saved_artifact(force=True)
        ):
            if previous is marker:
                self._parameter_overrides.pop(parameter.stable_id, None)
            else:
                self._parameter_overrides[parameter.stable_id] = previous
            raise RuntimeError(
                f"particle resource parameter {parameter.name!r} could not rebuild the GPU binding"
            )
        if parameter.value_type.value_type not in {ValueType.TEXTURE2D, ValueType.MESH}:
            try:
                self._upload_parameter_overrides((parameter.stable_id,))
            except Exception:
                if previous is marker:
                    self._parameter_overrides.pop(parameter.stable_id, None)
                else:
                    self._parameter_overrides[parameter.stable_id] = previous
                raise
        if self._pending_gpu_publication is None:
            self._store_parameter_overrides()
        self._gpu_update_dirty = True
        if parameter.value_type.value_type not in {ValueType.TEXTURE2D, ValueType.MESH}:
            self._refresh_parameter_material_bindings((parameter.stable_id,))

    def get_parameter(self, name: str):
        parameter = self._require_exposed_parameter(name)
        value = self._parameter_overrides.get(parameter.stable_id, parameter.default)
        return copy.deepcopy(value)

    def reset_parameter(self, name: str) -> bool:
        parameter = self._require_exposed_parameter(name)
        if parameter.stable_id not in self._parameter_overrides:
            if self._has_unpublished_candidate():
                return False
            if parameter.value_type.value_type not in {ValueType.TEXTURE2D, ValueType.MESH}:
                self._upload_parameter_overrides((parameter.stable_id,))
                self._refresh_parameter_material_bindings((parameter.stable_id,))
            return False
        previous = self._parameter_overrides.pop(parameter.stable_id)
        if self._has_unpublished_candidate():
            return True
        if (
            parameter.value_type.value_type in {ValueType.TEXTURE2D, ValueType.MESH}
            and self._has_runtime()
            and not self._load_saved_artifact(force=True)
        ):
            self._parameter_overrides[parameter.stable_id] = previous
            return False
        if parameter.value_type.value_type not in {ValueType.TEXTURE2D, ValueType.MESH}:
            try:
                self._upload_parameter_overrides((parameter.stable_id,))
            except Exception:
                self._parameter_overrides[parameter.stable_id] = previous
                raise
        if self._pending_gpu_publication is None:
            self._store_parameter_overrides()
        self._gpu_update_dirty = True
        if parameter.value_type.value_type not in {ValueType.TEXTURE2D, ValueType.MESH}:
            self._refresh_parameter_material_bindings((parameter.stable_id,))
        return True

    def set_texture(self, name: str, value) -> None:
        self._set_typed_parameter(name, value, ValueType.TEXTURE2D)

    def get_texture(self, name: str) -> AssetReference:
        value = self._get_typed_parameter(
            name, ValueType.TEXTURE2D, AssetReference().to_dict()
        )
        return AssetReference.from_dict(value)

    def set_curve(self, name: str, value: AnimationCurve | dict) -> None:
        self._set_typed_parameter(name, value, ValueType.CURVE)

    def get_curve(self, name: str) -> AnimationCurve:
        value = self._get_typed_parameter(
            name, ValueType.CURVE, AnimationCurve().to_dict()
        )
        return AnimationCurve.from_dict(value)

    def set_gradient(self, name: str, value: Gradient | dict) -> None:
        self._set_typed_parameter(name, value, ValueType.GRADIENT)

    def get_gradient(self, name: str) -> Gradient:
        value = self._get_typed_parameter(
            name, ValueType.GRADIENT, Gradient().to_dict()
        )
        return Gradient.from_dict(value)

    def set_bool(self, name: str, value: bool) -> None:
        self._set_typed_parameter(name, value, ValueType.BOOL)

    def get_bool(self, name: str, default: bool = False) -> bool:
        return bool(self._get_typed_parameter(name, ValueType.BOOL, default))

    def set_int(self, name: str, value: int) -> None:
        self._set_typed_parameter(name, value, ValueType.I32)

    def get_int(self, name: str, default: int = 0) -> int:
        return int(self._get_typed_parameter(name, ValueType.I32, default))

    def set_uint(self, name: str, value: int) -> None:
        self._set_typed_parameter(name, value, ValueType.U32)

    def get_uint(self, name: str, default: int = 0) -> int:
        return int(self._get_typed_parameter(name, ValueType.U32, default))

    def set_float(self, name: str, value: float) -> None:
        self._set_typed_parameter(name, value, ValueType.F32)

    def get_float(self, name: str, default: float = 0.0) -> float:
        return float(self._get_typed_parameter(name, ValueType.F32, default))

    def set_vector2(self, name: str, x: float, y: float) -> None:
        self._set_typed_parameter(name, [x, y], ValueType.VEC2)

    def get_vector2(self, name: str) -> tuple[float, float]:
        return tuple(self._get_typed_parameter(name, ValueType.VEC2, (0.0, 0.0)))

    def set_vector3(self, name: str, x: float, y: float, z: float) -> None:
        self._set_typed_parameter(name, [x, y, z], ValueType.VEC3)

    def get_vector3(self, name: str) -> tuple[float, float, float]:
        return tuple(
            self._get_typed_parameter(name, ValueType.VEC3, (0.0, 0.0, 0.0))
        )

    def set_vector4(self, name: str, x: float, y: float, z: float, w: float) -> None:
        self._set_typed_parameter(name, [x, y, z, w], ValueType.VEC4)

    def get_vector4(self, name: str) -> tuple[float, float, float, float]:
        return tuple(
            self._get_typed_parameter(name, ValueType.VEC4, (0.0, 0.0, 0.0, 0.0))
        )

    def set_color(
        self, name: str, r: float, g: float, b: float, a: float = 1.0
    ) -> None:
        self._set_typed_parameter(name, [r, g, b, a], ValueType.COLOR)

    def get_color(self, name: str) -> tuple[float, float, float, float]:
        return tuple(
            self._get_typed_parameter(name, ValueType.COLOR, (0.0, 0.0, 0.0, 1.0))
        )

    def runtime_event_schema(self) -> list[dict]:
        """Describe the graph-defined per-particle event schemas."""
        self._ensure_runtime_state()
        return [
            {
                key: (
                    [dict(field) for field in value]
                    if key == "fields"
                    else value
                )
                for key, value in event_type.items()
                if not key.startswith("_")
            }
            for event_type in getattr(self, "_particle_event_types", ())
        ]

    def runtime_diagnostics(self) -> dict:
        """Return the on-demand particle control-plane state without GPU readback."""
        self._ensure_runtime_state()
        metadata = self._particle_metadata
        compatibility = tuple(
            getattr(self, "_emitter_reload_compatibility", ())
        )
        gpu = {
            index: (emitter_id, controller)
            for index, emitter_id, controller in zip(
                getattr(self, "_gpu_emitter_indices", ()),
                getattr(self, "_gpu_emitter_ids", ()),
                getattr(self, "_gpu_controllers", ()),
            )
        }
        native = self._native_engine()
        emitters = []
        any_resident = False
        any_playing = False
        for index, emitter in enumerate(
            getattr(metadata, "emitters", ()) if metadata is not None else ()
        ):
            runtime = None
            emitter_id = 0
            if index in gpu:
                emitter_id, runtime = gpu[index]
            play_requested = bool(getattr(runtime, "is_playing", False))
            artifact_revision = 0
            state_preserved = False
            if emitter_id and native is not None:
                artifact_revision = int(
                    native._gpu_particle_artifact_revision(emitter_id)
                )
                state_preserved = bool(
                    native._gpu_particle_state_was_preserved(emitter_id)
                )
            resident = artifact_revision > 0
            enabled = self._emitter_instance_options(emitter.stable_id)["enabled"]
            playing = resident and enabled and play_requested
            any_resident = any_resident or resident
            any_playing = any_playing or playing
            item = {
                "index": index,
                "stable_id": emitter.stable_id,
                "name": str(getattr(emitter, "name", emitter.stable_id)),
                "enabled": enabled,
                "play_on_start": self._emitter_instance_options(
                    emitter.stable_id
                )["play_on_start"],
                "play_requested": play_requested,
                "resident": resident,
                "playing": playing,
                "simulation_step": int(getattr(runtime, "simulation_step", 0)),
                "simulation_time_ticks": int(
                    getattr(runtime, "simulation_time_ticks", 0)
                ),
                "simulation_time_seconds": float(
                    getattr(runtime, "simulation_time_ticks", 0)
                )
                / 1_000_000_000.0,
                "seek_pending_seconds": self._pending_seek_seconds.get(
                    str(emitter.stable_id)
                ),
                "reload_compatibility": (
                    compatibility[index].value
                    if index < len(compatibility)
                    and compatibility[index] is not None
                    else ""
                ),
            }
            if emitter_id:
                item["gpu_emitter_id"] = int(emitter_id)
                item["artifact_revision"] = artifact_revision
                item["state_preserved"] = state_preserved
            emitters.append(item)

        return {
            "batch_id": int(self._batch_id),
            "random_seed": self._instance_random_seed(),
            "play_requested": bool(self._playing),
            "resident": any_resident,
            "playing": any_playing,
            "editor_preview_active": bool(
                self._editor_preview_active
            ),
            "editor_preview_play_requested": bool(
                self._editor_preview_play_requested
            ),
            "editor_preview_controls_allowed": (
                self._editor_preview_controls_allowed()
            ),
            "artifact_revision": int(self._artifact_revision),
            "graph_simulation_time_ticks": int(
                self._graph_simulation_time_ticks
            ),
            "last_compile_error": str(self._last_compile_error),
            "parameters": self.exposed_parameter_schema(),
            "events": self.runtime_event_schema(),
            "emitters": emitters,
        }

    @property
    def is_resident(self) -> bool:
        """Whether this system currently owns valid native GPU runtime state."""
        self._ensure_runtime_state()
        metadata = self._particle_metadata
        emitters = getattr(metadata, "emitters", None) if metadata is not None else None
        if not emitters:
            return False
        emitter_ids = getattr(self, "_gpu_emitter_ids", ())
        if not emitter_ids:
            return False
        native = self._native_engine()
        if native is None:
            return False
        num_emitters = len(emitters)
        for index, emitter_id in zip(getattr(self, "_gpu_emitter_indices", ()), emitter_ids):
            if 0 <= index < num_emitters and emitter_id and int(native._gpu_particle_artifact_revision(emitter_id)) > 0:
                return True
        return False

    @property
    def is_playing(self) -> bool:
        """Whether at least one enabled resident emitter is advancing."""
        self._ensure_runtime_state()
        metadata = self._particle_metadata
        emitters = getattr(metadata, "emitters", None) if metadata is not None else None
        if not emitters:
            return False
        emitter_ids = getattr(self, "_gpu_emitter_ids", ())
        if not emitter_ids:
            return False
        native = self._native_engine()
        if native is None:
            return False
        num_emitters = len(emitters)
        for index, emitter_id, runtime in zip(
            getattr(self, "_gpu_emitter_indices", ()),
            emitter_ids,
            getattr(self, "_gpu_controllers", ()),
        ):
            if not (0 <= index < num_emitters) or not emitter_id:
                continue
            if not getattr(runtime, "is_playing", False):
                continue
            if not self._emitter_instance_options(emitters[index].stable_id)["enabled"]:
                continue
            if int(native._gpu_particle_artifact_revision(emitter_id)) > 0:
                return True
        return False

    @property
    def time(self) -> float:
        """Authoritative graph simulation time in seconds."""
        return int(self._graph_simulation_time_ticks) / 1_000_000_000.0

    @property
    def last_compile_error(self) -> str:
        """Most recent graph compilation error, or an empty string."""
        return str(self._last_compile_error)

    def capture_gpu_state(self, attribute: str | Sequence[str], *, rows: int, emitter: int | str = 0,
                          first_row: int = 0):
        """Return deferred ``(values, identities)`` buffers from one particle publication.

        Select rows from the emitter's GPU live list. One attribute name returns
        a buffer, and a sequence returns a dictionary of buffers keyed by name.
        Each identity contains ``(slot, spawn_generation, lifecycle_flags)``.
        Empty rows have zero values, zero flags and slot 0xffffffff. Row order
        can vary between snapshots. All fields and identities refer to the same
        emitter state and publish together when there is enough GPU allowance.
        """
        from infernux.components._particle_capture import particle_state_sources
        from infernux.engine.runtime_dispatch import assert_runtime_owner_thread
        from infernux.lib import ComputeScalarType

        assert_runtime_owner_thread()
        engine = Application._current_engine()
        if engine is None:
            raise RuntimeError("GPU particle state captures require an active Engine")
        if type(rows) is not int or rows <= 0 or type(first_row) is not int or first_row < 0:
            raise ValueError("choose a positive row count and a nonnegative first row")
        single = isinstance(attribute, str)
        names = (attribute,) if single else tuple(attribute)
        if not names or len(set(names)) != len(names):
            raise ValueError("select one or more distinct particle attributes")
        self._ensure_runtime_state()
        index = self._resolve_emitter_index(emitter)
        if index not in self._gpu_emitter_indices:
            raise ValueError("GPU particle state capture requires an active emitter")
        emitter_id = self._gpu_emitter_ids[self._gpu_emitter_indices.index(index)]
        layout = self._particle_gpu_layouts[index]
        offsets = {field["stable_id"]: field["offset"] for field in layout["attribute_fields"]}
        types = {name: kind.value_type for name, kind, _ in self._particle_kernel.emitters[index].attributes}
        float_components = {ValueType.F32: 1, ValueType.VEC2: 2, ValueType.VEC3: 3, ValueType.VEC4: 4,
                            ValueType.COLOR: 4, ValueType.MAT4: 16}
        selection = []
        fields = []
        for name in names:
            if name not in offsets:
                raise ValueError(f"unknown particle attribute {name!r}")
            attribute_type = types[name]
            if attribute_type in (ValueType.BOOL, ValueType.U32):
                scalar, dtype, components = ComputeScalarType.UINT32, 'uint32', 1
            elif attribute_type is ValueType.I32:
                scalar, dtype, components = ComputeScalarType.INT32, 'int32', 1
            elif attribute_type in float_components:
                scalar, dtype, components = ComputeScalarType.FLOAT32, 'float32', float_components[attribute_type]
            else:
                raise ValueError(f"particle capture requires a contiguous numeric field, got {attribute_type.value}")
            selection.append((offsets[name] // 4, components, scalar))
            fields.append((name, components, dtype))
        ports = engine.get_native_engine()._capture_gpu_particle_state(
            self._batch_id, emitter_id, self._artifact_revision, first_row, rows, selection)
        values, identities = particle_state_sources(ports, engine, rows, fields)
        return (values[attribute] if single else values), identities

    def request_gpu_diagnostics(
        self, sample_frames: int = 60, state_sample_count: int = 0
    ) -> int:
        """Request one asynchronous GPU counter, bounds, and optional state snapshot.

        Collision counters start at zero for every request and accumulate only
        across that request's sample window. Optional state sampling gathers
        up to 64 rows per emitter from its GPU live list and reads back only
        the gathered rows. The list order can change between snapshots. Use
        the slot index and spawn generation to identify a particle.
        """
        self._ensure_runtime_state()
        if type(sample_frames) is not int or not 1 <= sample_frames <= 4096:
            raise ValueError("sample_frames must be an integer between 1 and 4096")
        if type(state_sample_count) is not int or not 0 <= state_sample_count <= 64:
            raise ValueError("state_sample_count must be an integer between 0 and 64")
        native = self._native_engine()
        if native is None or not hasattr(native, "_request_gpu_particle_diagnostics"):
            raise RuntimeError("GPU particle diagnostics are unavailable")
        request_id = int(
            native._request_gpu_particle_diagnostics(
                self._batch_id, sample_frames, state_sample_count
            )
        )
        if request_id <= 0:
            raise RuntimeError("GPU particle diagnostic request was rejected")
        self._gpu_diagnostic_requests.add(request_id)
        return request_id

    def poll_gpu_diagnostics(self, request_id: int) -> dict:
        """Poll a snapshot requested by :meth:`request_gpu_diagnostics`."""
        self._ensure_runtime_state()
        if type(request_id) is not int or request_id not in self._gpu_diagnostic_requests:
            raise ValueError("GPU particle diagnostic request does not belong to this component")
        native = self._native_engine()
        if native is None or not hasattr(native, "_poll_gpu_particle_diagnostics"):
            raise RuntimeError("GPU particle diagnostics are unavailable")
        result = dict(native._poll_gpu_particle_diagnostics(request_id))
        if int(result.get("graph_instance_id", 0)) not in {0, self._batch_id}:
            raise RuntimeError("GPU particle diagnostic response belongs to another graph")

        metadata = self._particle_metadata
        emitter_names = tuple(
            emitter.stable_id for emitter in getattr(metadata, "emitters", ())
        )
        for emitter in result.get("emitters", ()):
            index = int(emitter.get("emitter_index", -1))
            emitter["stable_id"] = (
                emitter_names[index] if 0 <= index < len(emitter_names) else ""
            )
            overflow_counts = tuple(
                int(value) for value in emitter.pop("event_overflow_counts", ())
            )
            enqueue_counts = tuple(
                int(value) for value in emitter.pop("event_enqueue_counts", ())
            )
            complete_counts = tuple(
                int(value) for value in emitter.pop("event_complete_counts", ())
            )
            event_types = getattr(self, "_particle_event_types", ())
            if not all(
                len(values) == len(event_types)
                for values in (overflow_counts, enqueue_counts, complete_counts)
            ):
                raise RuntimeError(
                    "GPU particle event diagnostics do not match the event ABI "
                    f"for emitter index {index}: expected {len(event_types)} "
                    "event slots, got "
                    f"overflow={len(overflow_counts)}, "
                    f"enqueue={len(enqueue_counts)}, "
                    f"complete={len(complete_counts)}"
                )
            emitter["event_diagnostics"] = [
                {
                    "event_type_index": event_index,
                    "stable_id": event_type["stable_id"],
                    "name": event_type["name"],
                    "queue_capacity": int(event_type["queue_capacity"]),
                    "enqueue_count": enqueue_counts[event_index],
                    "complete_count": complete_counts[event_index],
                    "overflow_count": overflow_counts[event_index],
                }
                for event_index, event_type in enumerate(event_types)
            ]
            self._decode_gpu_state_samples(index, emitter)

        return result

    def _decode_gpu_state_samples(self, emitter_index: int, emitter: dict) -> None:
        samples = emitter.get("state_samples", ())
        if not samples:
            emitter["state_samples"] = []
            return
        layouts = getattr(self, "_particle_gpu_layouts", ())
        kernel = self._particle_kernel
        if not 0 <= emitter_index < len(layouts) or kernel is None:
            raise RuntimeError("GPU particle state samples have no matching compiled layout")
        layout = layouts[emitter_index]
        fields = layout.get("attribute_fields") if isinstance(layout, dict) else None
        stride = layout.get("state_stride") if isinstance(layout, dict) else None
        if type(fields) is not list or type(stride) is not int or stride <= 0:
            raise RuntimeError("GPU particle state sample layout is invalid")
        try:
            attribute_types = {
                stable_id: value_type.value_type
                for stable_id, value_type, _default in kernel.emitters[
                    emitter_index
                ].attributes
            }
        except (AttributeError, IndexError, TypeError) as exc:
            raise RuntimeError(
                "GPU particle state sample attribute schema is unavailable"
            ) from exc

        for sample in samples:
            words = sample.pop("raw_words", None)
            if (
                type(words) is not list
                or len(words) * 4 != stride
                or not all(type(word) is int and 0 <= word <= 0xFFFFFFFF for word in words)
            ):
                raise RuntimeError("GPU particle state sample payload is invalid")
            raw = struct.pack(f"<{len(words)}I", *words)
            decoded = {}
            for field in fields:
                if type(field) is not dict:
                    raise RuntimeError("GPU particle state sample field layout is invalid")
                stable_id = field.get("stable_id")
                offset = field.get("offset")
                byte_size = field.get("byte_size")
                value_type = attribute_types.get(stable_id)
                if (
                    type(stable_id) is not str
                    or type(offset) is not int
                    or type(byte_size) is not int
                    or value_type is None
                    or offset < 0
                    or byte_size <= 0
                    or offset + byte_size > len(raw)
                ):
                    raise RuntimeError("GPU particle state sample field does not match its ABI")
                decoded[stable_id] = _decode_gpu_state_value(raw, offset, value_type)
            sample["attributes"] = decoded

    def request_gpu_view_diagnostics(
        self, view: str, camera_component_id: int = 0
    ) -> int:
        """Request one asynchronous cull-and-draw snapshot for Scene or Game."""
        self._ensure_runtime_state()
        normalized_view = str(view).strip().lower()
        if normalized_view not in {"scene", "game"}:
            raise ValueError("particle diagnostic view must be 'scene' or 'game'")
        camera_component_id = int(camera_component_id)
        if camera_component_id < 0 or (
            normalized_view == "scene" and camera_component_id != 0
        ):
            raise ValueError(
                "camera_component_id must be zero for Scene diagnostics and non-negative for Game diagnostics"
            )
        native = self._native_engine()
        if native is None or not hasattr(
            native, "_request_gpu_particle_view_diagnostics"
        ):
            raise RuntimeError("GPU particle view diagnostics are unavailable")
        request_id = int(
            native._request_gpu_particle_view_diagnostics(
                self._batch_id, normalized_view, camera_component_id
            )
        )
        if request_id <= 0:
            raise RuntimeError("GPU particle view diagnostic request was rejected")
        self._gpu_view_diagnostic_requests.add(
            (normalized_view, camera_component_id, request_id)
        )
        return request_id

    def poll_gpu_view_diagnostics(
        self, view: str, request_id: int, camera_component_id: int = 0
    ) -> dict:
        """Poll a snapshot requested by :meth:`request_gpu_view_diagnostics`."""
        self._ensure_runtime_state()
        normalized_view = str(view).strip().lower()
        camera_component_id = int(camera_component_id)
        if (
            normalized_view not in {"scene", "game"}
            or type(request_id) is not int
            or (normalized_view, camera_component_id, request_id)
            not in self._gpu_view_diagnostic_requests
        ):
            raise ValueError(
                "GPU particle view diagnostic request does not belong to this component/view"
            )
        native = self._native_engine()
        if native is None or not hasattr(
            native, "_poll_gpu_particle_view_diagnostics"
        ):
            raise RuntimeError("GPU particle view diagnostics are unavailable")
        result = dict(
            native._poll_gpu_particle_view_diagnostics(
                normalized_view, request_id, camera_component_id
            )
        )
        if int(result.get("graph_instance_id", 0)) not in {0, self._batch_id}:
            raise RuntimeError(
                "GPU particle view diagnostic response belongs to another graph"
            )
        metadata = self._particle_metadata
        emitter_names = tuple(
            emitter.stable_id for emitter in getattr(metadata, "emitters", ())
        )
        for output in result.get("outputs", ()):
            index = int(output.get("emitter_index", -1))
            output["emitter_stable_id"] = (
                emitter_names[index] if 0 <= index < len(emitter_names) else ""
            )
        return result

    def restart(
        self,
        emitter: int | str | None = None,
        *,
        honor_play_on_start: bool = False,
    ) -> bool:
        self._explicit_playback = True
        if emitter is None:
            self._playing = True
            self._gpu_update_dirty = True
            self._graph_simulation_time_ticks = 0
            restarted = False
            for index, runtime in zip(
                getattr(self, "_gpu_emitter_indices", ()),
                getattr(self, "_gpu_controllers", ()),
            ):
                should_play = self._emitter_should_play(
                    index, honor_play_on_start=honor_play_on_start
                )
                runtime.reset(playing=should_play)
                self._set_gpu_emitter_playing(index, should_play)
                self._pending_seek_seconds.pop(
                    self._emitter_stable_id(index), None
                )
                self._set_emitter_prewarm_pending(index, should_play)
                restarted = restarted or should_play
            self._reset_gpu_emitters()
            return restarted
        emitter_index = self._resolve_emitter_index(emitter)
        if emitter_index is None:
            return False
        runtime = self._runtime_at(emitter_index)
        if runtime is None:
            return False
        # A graph containing one emitter has no sibling timeline to preserve.
        # Reset its authoritative clock together with the emitter so a burst at
        # t=0 cannot be advanced back to the graph's old elapsed time on the
        # next frame. This is the common pooled impact-effect path.
        if len(getattr(self, "_gpu_controllers", ())) == 1:
            self._graph_simulation_time_ticks = 0
        runtime.reset(playing=True)
        self._playing = True
        self._gpu_update_dirty = True
        self._set_gpu_emitter_playing(emitter_index, True)
        self._pending_seek_seconds.pop(
            self._emitter_stable_id(emitter_index), None
        )
        # Prewarm is a graph-wide startup transaction. Replaying one emitter
        # in isolation would let it observe a different parameter/event
        # history from the other emitters while sharing the same graph clock.
        self._prewarm_pending_emitters.discard(
            self._emitter_stable_id(emitter_index)
        )
        self._reset_gpu_emitters(emitter_index)
        return True

    def seek(
        self,
        time_seconds: float,
        emitter: int | str | None = None,
    ) -> bool:
        """Deterministically replay enabled GPU emitters from time zero."""
        if isinstance(time_seconds, bool):
            raise TypeError("particle seek time must be a number")
        time_seconds = float(time_seconds)
        if not math.isfinite(time_seconds) or time_seconds < 0.0:
            raise ValueError("particle seek time must be finite and non-negative")
        required_steps = int(math.ceil(time_seconds / self._PREROLL_STEP_SECONDS))
        if required_steps > self._MAX_PREROLL_STEPS:
            raise ValueError(
                f"particle seek requires {required_steps} fixed steps; maximum is "
                f"{self._MAX_PREROLL_STEPS}"
            )
        if not self._has_runtime() and not self._load_saved_artifact():
            return False

        if emitter is None:
            targets = list(getattr(self, "_gpu_emitter_indices", ()))
        else:
            emitter_index = self._resolve_emitter_index(emitter)
            targets = [] if emitter_index is None else [emitter_index]

        accepted = False
        for emitter_index in targets:
            if not self._emitter_is_enabled(emitter_index):
                continue
            runtime = self._runtime_at(emitter_index)
            if runtime is None:
                continue
            stable_id = self._emitter_stable_id(emitter_index)
            self._pending_seek_seconds[stable_id] = time_seconds
            self._prewarm_pending_emitters.discard(stable_id)
            self._reset_gpu_emitters(emitter_index)
            accepted = True
        if accepted:
            if emitter is None or len(self._gpu_controllers) == 1:
                self._unsubmitted_simulation_seconds = 0.0
            self._gpu_update_dirty = True
            from infernux.lib import SceneManager

            SceneManager.instance().mark_temporal_discontinuity()
        return accepted

    def reset_simulation(self, emitter: int | str | None = None) -> bool:
        """Reset particle simulation time while preserving emitter play state."""
        return self.seek(0.0, emitter)

    def start_emitter(self, emitter: int | str) -> bool:
        return self.play(emitter)

    def pause_emitter(self, emitter: int | str) -> bool:
        return self.pause(emitter)

    def terminate_emitter(self, emitter: int | str) -> bool:
        return self.stop(emitter)

    def emitter_reload_compatibility(
        self, emitter_index: int
    ) -> ParticleRuntimeCompatibility | None:
        """Return the compatibility class used by the last published reload."""
        if type(emitter_index) is not int:
            return None
        compatibility = getattr(self, "_emitter_reload_compatibility", ())
        return (
            compatibility[emitter_index]
            if 0 <= emitter_index < len(compatibility)
            else None
        )

    def update(self, delta_time: float):
        self._sync_serialized_instance_overrides()
        self._advance_pending_gpu_publication()
        self._apply_pending_runtime_rebuild()
        if not self._has_runtime() and not self._load_saved_artifact():
            return
        self._reload_published_artifact_if_needed()
        scaled_delta_time = float(delta_time) * float(self.simulation_speed)
        if scaled_delta_time < 0.0:
            return
        if self._gpu_controllers:
            self._update_gpu_particle_graph(scaled_delta_time)

    def editor_preview_begin(self) -> bool:
        """Prepare this component for Scene View simulation outside Play mode."""
        if not self._editor_preview_controls_allowed():
            return False
        self._ensure_runtime_state(playing=True)
        self._explicit_playback = True
        self._playback_policy_ready = True
        self._editor_preview_active = True
        if self._editor_preview_play_requested:
            self._playing = True
        ready, rebuilt = self._ensure_editor_preview_runtime()
        if not ready:
            return False
        if self._editor_preview_play_requested:
            if rebuilt:
                # Scene View preview is explicit editor playback.  Emitter
                # Play On Start only controls runtime scene startup and must
                # not leave a selected effect partially stopped after the
                # Play Mode scene has been restored.
                self.restart(honor_play_on_start=False)
            else:
                self.play()
        return True

    def editor_preview_update(self, delta_time: float, speed: float = 1.0) -> bool:
        self._advance_pending_gpu_publication()
        if not self._editor_preview_controls_allowed():
            return False
        if not self._editor_preview_active:
            return False
        if not self._editor_preview_play_requested:
            self._reload_published_artifact_if_needed()
            return self._gpu_runtime_resident()
        ready, rebuilt = self._ensure_editor_preview_runtime()
        if not ready:
            return False
        if rebuilt:
            self.restart(honor_play_on_start=False)
        self.update(max(0.0, float(delta_time)) * max(0.0, float(speed)))
        return self._gpu_runtime_resident()

    def editor_preview_play(self) -> bool:
        if not self._editor_preview_controls_allowed():
            return False
        self._ensure_runtime_state(playing=True)
        self._explicit_playback = True
        self._playback_policy_ready = True
        self._editor_preview_active = True
        self._editor_preview_play_requested = True
        self._playing = True
        ready, _rebuilt = self._ensure_editor_preview_runtime()
        if not ready:
            return False
        return self.play()

    def editor_preview_pause(self) -> bool:
        if not self._editor_preview_controls_allowed():
            return False
        if not self._editor_preview_active:
            return False
        self._editor_preview_play_requested = False
        return self.pause()

    def editor_preview_suspend(self) -> bool:
        """Pause for editor selection changes without changing user intent."""
        if not self._editor_preview_controls_allowed():
            return False
        if not self._editor_preview_active:
            return False
        return self.pause()

    def editor_preview_is_playing(self) -> bool:
        return bool(
            self._editor_preview_controls_allowed()
            and self._editor_preview_play_requested
            and self._gpu_runtime_resident()
            and any(
                controller.is_playing
                for controller in getattr(self, "_gpu_controllers", ())
            )
        )

    def editor_preview_is_ready(self) -> bool:
        return bool(
            self._editor_preview_controls_allowed()
            and self._editor_preview_active
            and self._gpu_runtime_resident()
        )

    def editor_preview_time_seconds(self) -> float:
        # Preview is a view over the same graph runtime used by Play Mode. Its
        # timeline must therefore expose the authoritative graph clock rather
        # than reconstructing time from individual emitter controllers.
        return int(self._graph_simulation_time_ticks) / 1_000_000_000.0

    def editor_preview_duration_seconds(self) -> float:
        metadata = self._particle_metadata
        return max(
            (
                float(emitter.settings.start_delay) + float(emitter.settings.duration)
                for emitter in getattr(metadata, "emitters", ())
            ),
            default=1.0,
        )

    def editor_preview_seek(self, time_seconds: float) -> bool:
        if not self._editor_preview_controls_allowed():
            return False
        play_requested = bool(
            self._editor_preview_play_requested
        )
        self._ensure_runtime_state(playing=play_requested)
        self._editor_preview_active = True
        self._playing = play_requested
        ready, _rebuilt = self._ensure_editor_preview_runtime()
        if not ready or not self.seek(time_seconds):
            return False
        # A paused preview does not tick, so submit the queued deterministic
        # replay immediately. The controller restores the prior play state.
        self.update(0.0)
        return self._gpu_runtime_resident()

    def editor_preview_stop(self) -> bool:
        if not self._editor_preview_controls_allowed():
            return False
        self._ensure_runtime_state(playing=False)
        self._editor_preview_active = True
        self._editor_preview_play_requested = False
        had_runtime = self.stop()
        # Resetting the simulation is recorded on the next GPU submission.
        # Removing the preview graph also drops its draw registrations now,
        # so Stop clears the Scene View in the same editor frame.
        self._remove_native_batch()
        self._playing = False
        return had_runtime

    def editor_preview_set_emitter_muted(
        self, emitter_index: int, muted: bool
    ) -> bool:
        if not self._editor_preview_controls_allowed():
            return False
        if not self._valid_emitter_index(emitter_index) or type(muted) is not bool:
            return False
        stable_id = self._emitter_stable_id(emitter_index)
        if muted:
            self._editor_preview_muted_emitters.add(stable_id)
            self._editor_preview_solo_emitters.discard(stable_id)
        else:
            self._editor_preview_muted_emitters.discard(stable_id)
        self._apply_editor_preview_visibility(emitter_index)
        self._gpu_update_dirty = True
        return True

    def editor_preview_set_emitter_solo(
        self, emitter_index: int, solo: bool
    ) -> bool:
        if not self._editor_preview_controls_allowed():
            return False
        if not self._valid_emitter_index(emitter_index) or type(solo) is not bool:
            return False
        stable_id = self._emitter_stable_id(emitter_index)
        if solo:
            self._editor_preview_solo_emitters.add(stable_id)
            self._editor_preview_muted_emitters.discard(stable_id)
        else:
            self._editor_preview_solo_emitters.discard(stable_id)
        self._apply_editor_preview_visibility()
        self._gpu_update_dirty = True
        return True

    def editor_preview_restart_emitter(self, emitter_index: int) -> bool:
        if not self._editor_preview_controls_allowed():
            return False
        if not self._editor_preview_active:
            return False
        self._editor_preview_play_requested = True
        resident = self._gpu_runtime_resident()
        if not resident:
            # A global Stop removes the GPU graph.  Recreate it paused so a
            # per-emitter restart cannot accidentally start its siblings.
            self._playing = False
        ready, _rebuilt = self._ensure_editor_preview_runtime()
        if not ready:
            return False
        self._playing = True
        return self.restart(emitter_index)

    def editor_preview_emitter_states(self) -> list[dict]:
        metadata = self._particle_metadata
        result = []
        for index, emitter in enumerate(getattr(metadata, "emitters", ())):
            runtime = self._runtime_at(index)
            stable_id = emitter.stable_id
            result.append(
                {
                    "index": index,
                    "stable_id": stable_id,
                    "name": emitter.name,
                    "enabled": self._emitter_instance_options(stable_id)["enabled"],
                    "play_on_start": self._emitter_instance_options(stable_id)[
                        "play_on_start"
                    ],
                    "muted": stable_id in self._editor_preview_muted_emitters,
                    "solo": stable_id in self._editor_preview_solo_emitters,
                    "visible": self._editor_preview_emitter_visible(index),
                    "playing": bool(
                        self._emitter_is_enabled(index)
                        and getattr(runtime, "is_playing", False)
                    ),
                }
            )
        return result

    def editor_preview_end(self) -> None:
        if not self._editor_preview_controls_allowed():
            return
        if self._editor_preview_active:
            self.editor_preview_suspend()
            self._editor_preview_active = False
            self._editor_preview_muted_emitters.clear()
            self._editor_preview_solo_emitters.clear()
            self._apply_editor_preview_visibility()

    def on_draw_gizmos_selected(self) -> None:
        """Draw every enabled emitter shape using its current authored settings."""
        metadata = self._particle_metadata
        try:
            transform = self.transform
        except (AttributeError, ReferenceError, RuntimeError):
            return
        if metadata is None or transform is None:
            return

        from infernux.gizmos import Gizmos

        old_matrix = Gizmos.matrix
        old_color = Gizmos.color
        try:
            for index, emitter in enumerate(metadata.emitters):
                if not self._emitter_is_enabled(index):
                    continue
                shape = emitter.settings.shape
                Gizmos.matrix = (
                    self._sdf_emitter_shape_gizmo_matrix(emitter, shape)
                    if shape.kind is EmitterShapeKind.SDF
                    else self._emitter_shape_gizmo_matrix(shape.space.value)
                )
                Gizmos.color = self._emitter_gizmo_color(index)
                self._draw_emitter_shape_gizmo(Gizmos, shape)
            raw_bounds_mode = get_raw_field_value(self, "bounds_mode")
            if raw_bounds_mode is ParticleBoundsMode.MANUAL or str(raw_bounds_mode) == "manual":
                center = get_raw_field_value(self, "manual_bounds_center")
                size = get_raw_field_value(self, "manual_bounds_size")
                Gizmos.matrix = list(transform.local_to_world_matrix())
                Gizmos.color = (0.22, 0.82, 1.0)
                Gizmos.draw_wire_cube(
                    (float(center.x), float(center.y), float(center.z)),
                    (abs(float(size.x)), abs(float(size.y)), abs(float(size.z))),
                )
        finally:
            Gizmos.color = old_color
            Gizmos.matrix = old_matrix

    def on_disable(self):
        self._remove_native_batch()
        self._clear_runtime_state()

    def on_destroy(self):
        self._remove_native_batch()
        self._clear_runtime_state()

    def on_validate(self):
        signature = self._definition_signature()
        if signature == getattr(self, "_runtime_definition_signature", None):
            return
        self._runtime_definition_signature = signature
        self._runtime_rebuild_pending = True

    def _definition_signature(self) -> tuple:
        """Identify authored fields that require a new native particle program."""
        graph = get_raw_field_value(self, "graph")
        if isinstance(graph, ParticleGraphAsset):
            graph_key = ("memory", id(graph))
        else:
            graph_key = (
                "asset",
                str(getattr(graph, "guid", "") or ""),
            )
        return graph_key, int(get_raw_field_value(self, "random_seed") or 0)

    def _apply_pending_runtime_rebuild(self) -> None:
        if (not self._runtime_rebuild_pending or self._pending_gpu_publication is not None
                or time.monotonic() < self._compile_retry_at):
            return
        self._runtime_rebuild_pending = False
        self._gpu_update_dirty = True
        graph = get_raw_field_value(self, "graph")
        if graph is None or not (
            isinstance(graph, ParticleGraphAsset)
            or bool(graph)
        ):
            self._remove_native_batch()
            self._clear_runtime_state()
            return
        # Artifact replacement is transactional: a failed load leaves the
        # previous valid native graph resident instead of blanking the frame.
        if not self._load_saved_artifact(force=True):
            self._runtime_rebuild_pending = True

    def _load_saved_artifact(self, *, force: bool = False) -> bool:
        if self._try_get_game_object() is None:
            return False
        if self._pending_gpu_publication is not None and not force:
            return True  # Accepted candidate; its original owner will retry publication.
        # Headless is an authoring/simulation host with no graphical renderer.
        # ParticleGraph source and AOT assets remain available to tooling, but
        # a ParticleSystem must not repeatedly attempt to publish a GPU batch
        # while a scene is restored or ticked there.
        if Application.is_headless():
            return False
        self._ensure_runtime_state(playing=bool(self._playing))
        graph_ref = get_raw_field_value(self, "graph")
        if ParticleArtifactRegistry.error(guid=getattr(graph_ref, "guid", "")):
            return False
        now = time.monotonic()
        if not force and now < self._compile_retry_at:
            guid = str(getattr(graph_ref, "guid", "") or "").strip()
            if not guid or ParticleArtifactRegistry.get(guid=guid) is None:
                return False
        if graph_ref is not None and (
            isinstance(graph_ref, ParticleGraphAsset)
            or bool(graph_ref)
            or (
                callable(getattr(graph_ref, "resolve", None))
                and graph_ref.resolve() is not None
            )
        ):
            loaded = self._load_particle_graph_artifact(graph_ref)
            if loaded:
                if not type(self)._native_publication_batch_depth:
                    self._compile_retry_at = 0.0
                    self._last_compile_error = ""
            elif self._compile_retry_at <= now:
                self._compile_retry_at = now + 1.0
            return loaded
        return False

    def _report_compile_failure(self, exc: Exception) -> None:
        now = time.monotonic()
        message = str(exc)
        self._compile_retry_at = now + 1.0
        if (
            message != self._last_compile_error
            or now - self._last_compile_error_log_at >= 5.0
        ):
            Debug.log_error(f"[ParticleSystem] ParticleGraph AOT load failed: {message}")
            self._last_compile_error = message
            self._last_compile_error_log_at = now

    def _load_particle_graph_artifact(self, graph_ref: ParticleGraphRef) -> bool:
        try:
            guid = str(getattr(graph_ref, "guid", "") or "").strip()
            if not guid:
                raise RuntimeError(
                    "ParticleGraph runtime requires a saved AOT artifact; save "
                    "the ParticleGraph before Play"
                )
            if Application.is_editor():
                path = self._particle_source_path(graph_ref)
                if not path or not os.path.isfile(path):
                    raise RuntimeError(
                        "ParticleGraph GUID is not registered to an authoring source"
                    )
                schema_revision = max(
                    (Shader._surface_schemas.get(Shader._fragment_key(material), ((), 0))[1]
                     for material in self._output_materials.values()),
                    default=0,
                )
                artifact = ParticleArtifactRegistry._compile_for_shader_schema(path, guid, schema_revision)
            else:
                artifact = ParticleArtifactRegistry.get(guid=guid)
                if artifact is None:
                    artifact = ParticleArtifactRegistry.load_runtime_reference(guid=guid)
            if artifact is None:
                raise RuntimeError(
                    "ParticleGraph AOT artifact is missing or stale; save the "
                    "ParticleGraph before Play"
                )

            metadata, kernel, decoded_emitters = (
                ParticleArtifactRegistry.decode_runtime_artifact(artifact)
            )
            previous_metadata = self._particle_metadata
            previous_kernel = self._particle_kernel
            reload_compatibility = [None] * len(metadata.emitters)
            if previous_metadata is not None and previous_kernel is not None:
                previous_emitters = {
                    emitter.stable_id: (emitter, kernel_emitter)
                    for emitter, kernel_emitter in (
                        zip(previous_metadata.emitters, previous_kernel.emitters)
                    )
                }
                for emitter_index, (emitter, kernel_emitter) in enumerate(
                    zip(metadata.emitters, kernel.emitters)
                ):
                    previous = previous_emitters.get(emitter.stable_id)
                    if previous is None:
                        continue
                    previous_emitter, previous_kernel_emitter = previous
                    compatibility = classify_emitter_update(
                        previous_kernel_emitter,
                        kernel_emitter,
                        previous_emitter.settings,
                        emitter.settings,
                    )
                    reload_compatibility[emitter_index] = compatibility
            self._publish_gpu_particle_graph(
                artifact,
                metadata,
                kernel,
                reload_compatibility,
                decoded_emitters,
            )
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            if type(self)._native_publication_batch_depth:
                type(self)._native_publication_batch_error = exc
            self._report_compile_failure(exc)
            return False
        return True

    def _reload_published_artifact_if_needed(self) -> None:
        if not self._artifact_source_key or self._pending_gpu_publication is not None:
            return
        registry_revision = int(getattr(ParticleArtifactRegistry, "_revision", 0))
        shader_revision = Shader._runtime_revision
        if registry_revision == self._artifact_registry_revision and shader_revision == self._shader_runtime_revision:
            return
        graph_ref = get_raw_field_value(self, "graph")
        artifact = ParticleArtifactRegistry.get(
            guid=getattr(graph_ref, "guid", ""),
        )
        if artifact is None and ParticleArtifactRegistry.error(guid=getattr(graph_ref, "guid", "")):
            if self._has_runtime():
                source = self._artifact_source_key
                self._remove_gpu_emitters()
                self._clear_runtime_state()
                self._artifact_source_key = source
                ParticleSystem._hot_reload_systems[id(self)] = self
            return
        materials = self._output_materials.values()
        schema_changed = shader_revision != self._shader_runtime_revision and any(
            Shader._surface_schemas.get(Shader._fragment_key(material), ((), 0))[1] > self._shader_runtime_revision
            for material in materials
        )
        if artifact is not None and (artifact.revision != self._artifact_revision or schema_changed):
            if time.monotonic() >= self._compile_retry_at:
                self._load_particle_graph_artifact(graph_ref)
            return
        if shader_revision != self._shader_runtime_revision:
            # The renderer already refreshed the linked program for its live
            # materials. Apply the new routing defaults to the same outputs.
            for material in materials:
                if Shader._runtime_revisions.get(Shader._fragment_key(material), 0) > self._shader_runtime_revision:
                    Shader._apply_published_surface(material)
        self._artifact_registry_revision = registry_revision
        self._shader_runtime_revision = shader_revision

    @classmethod
    def _refresh_idle_gpu_publications(cls) -> None:
        """Publish asset changes while the editor is not running simulation."""
        for system in tuple(cls._hot_reload_systems.values()):
            system._advance_pending_gpu_publication()
            if system._has_runtime():
                system._sync_serialized_instance_overrides()
                system._apply_pending_runtime_rebuild()
            system._reload_published_artifact_if_needed()

    def _runtime_at(self, emitter_index: int):
        if type(emitter_index) is not int:
            return None
        indices = getattr(self, "_gpu_emitter_indices", ())
        runtimes = getattr(self, "_gpu_controllers", ())
        try:
            runtime_index = indices.index(emitter_index)
        except ValueError:
            return None
        return runtimes[runtime_index]

    def _resolve_emitter_index(self, emitter: int | str) -> int | None:
        """Resolve an emitter index, authored name, or stable ID without raising."""
        metadata = self._authoring_metadata()
        emitters = getattr(metadata, "emitters", ())
        if type(emitter) is int:
            return emitter if 0 <= emitter < len(emitters) else None
        if type(emitter) is not str:
            return None
        selector = emitter.strip()
        if not selector:
            return None
        for index, candidate in enumerate(emitters):
            if candidate.name == selector or candidate.stable_id == selector:
                return index
        return None

    def _valid_emitter_index(self, emitter_index: int) -> bool:
        metadata = self._particle_metadata
        return bool(
            type(emitter_index) is int
            and 0 <= emitter_index < len(getattr(metadata, "emitters", ()))
        )

    def _emitter_stable_id(self, emitter_index: int) -> str:
        metadata = self._authoring_metadata()
        return str(metadata.emitters[emitter_index].stable_id)

    def _instance_random_seed(self) -> int:
        value = get_raw_field_value(self, "random_seed")
        if type(value) is not int or not 0 <= value <= 0x7FFFFFFF:
            raise ValueError("particle random_seed must be an integer from 0 to 2147483647")
        return value

    def _set_emitter_prewarm_pending(
        self, emitter_index: int, should_play: bool, *, metadata=None
    ) -> None:
        metadata = metadata or self._particle_metadata
        emitters = getattr(metadata, "emitters", ())
        if not 0 <= emitter_index < len(emitters):
            return
        emitter = emitters[emitter_index]
        stable_id = str(emitter.stable_id)
        if (
            bool(get_raw_field_value(self, "prewarm"))
            and bool(should_play)
            and bool(emitter.settings.loop)
            and int(self._graph_simulation_time_ticks) == 0
        ):
            self._prewarm_pending_emitters.add(stable_id)
        else:
            self._prewarm_pending_emitters.discard(stable_id)

    def _editor_preview_emitter_visible(self, emitter_index: int) -> bool:
        if not self._editor_preview_controls_allowed():
            return True
        if not self._editor_preview_active:
            return True
        if not self._valid_emitter_index(emitter_index):
            return False
        stable_id = self._emitter_stable_id(emitter_index)
        if self._editor_preview_solo_emitters:
            return stable_id in self._editor_preview_solo_emitters
        return stable_id not in self._editor_preview_muted_emitters

    @staticmethod
    def _editor_preview_controls_allowed() -> bool:
        """Keep Scene preview controls completely outside Play Mode."""
        from infernux.application import Application

        if Application.is_player():
            return False
        try:
            from infernux.engine.play_mode import PlayModeManager

            manager = PlayModeManager.instance()
            return manager is None or bool(manager.is_edit_mode)
        except (AttributeError, RuntimeError):
            return False

    def _apply_editor_preview_visibility(
        self, emitter_index: int | None = None
    ) -> None:
        # GPU visibility is consumed when the next frame schedule is built;
        # simulation continues so unmuting does not restart the emitter.
        return

    def _emitter_is_enabled(self, emitter_index: int, *, metadata=None) -> bool:
        if type(emitter_index) is not int:
            return False
        metadata = metadata or self._particle_metadata
        emitters = getattr(metadata, "emitters", ())
        if not 0 <= emitter_index < len(emitters):
            return False
        return self._emitter_instance_options(emitters[emitter_index].stable_id,
                                               overrides=self._published_emitter_overrides)[
            "enabled"
        ]

    def _emitter_should_play(
        self,
        emitter_index: int,
        *,
        honor_play_on_start: bool,
        metadata=None,
        emitter_overrides=None,
    ) -> bool:
        metadata = metadata or self._particle_metadata
        emitters = getattr(metadata, "emitters", ())
        if not 0 <= emitter_index < len(emitters):
            return False
        emitter = emitters[emitter_index]
        options = self._emitter_instance_options(emitter.stable_id, overrides=(
            self._published_emitter_overrides if emitter_overrides is None else emitter_overrides))
        playing = bool(self._playing)
        if not self._explicit_playback:
            playing = playing and self._authored_should_autoplay()
        return bool(
            playing
            and (options["play_on_start"] or not honor_play_on_start)
        )

    def _has_runtime(self) -> bool:
        return bool(getattr(self, "_gpu_controllers", ()))

    def _gpu_runtime_resident(self) -> bool:
        """Return whether every Python controller still has a native GPU peer."""
        emitter_ids = tuple(getattr(self, "_gpu_emitter_ids", ()))
        if not self._has_runtime() or not emitter_ids:
            return False
        native = self._native_engine()
        revision = getattr(native, "_gpu_particle_artifact_revision", None)
        if not callable(revision):
            return True
        try:
            return all(int(revision(emitter_id)) > 0 for emitter_id in emitter_ids)
        except (ReferenceError, RuntimeError, TypeError, ValueError):
            return False

    def _ensure_editor_preview_runtime(self) -> tuple[bool, bool]:
        """Re-publish stale GPU residency after Play Mode recreates the scene."""
        self._advance_pending_gpu_publication()
        had_controllers = self._has_runtime()
        if had_controllers and self._gpu_runtime_resident():
            return True, False
        if had_controllers:
            # Scene restore can preserve Python fields after the native graph
            # was removed. Do not let those stale controllers suppress AOT
            # publication of the replacement graph.
            self._gpu_controllers = []
            self._gpu_emitter_ids = []
            self._gpu_emitter_indices = []
        loaded = self._load_saved_artifact(force=had_controllers)
        return bool(loaded and self._gpu_runtime_resident()), bool(loaded)

    def _gpu_transform_buffer(self, local_simulation: bool, emitter_to_world):
        cached = self._gpu_transform_buffers.get(local_simulation)
        if cached is not None:
            return cached
        np = _particle_numpy()
        if np is None:
            emitter_values = tuple(float(value) for value in emitter_to_world)
            world_to_emitter = tuple(
                float(value) for value in self.transform.world_to_local_matrix()
            )
            identity = (
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 1.0,
            )
            simulation_to_world = emitter_values if local_simulation else identity
            world_to_simulation = world_to_emitter if local_simulation else identity
            result = emitter_values + world_to_emitter + simulation_to_world + world_to_simulation
            self._gpu_transform_buffers[local_simulation] = result
            return result

        world_to_emitter = np.asarray(
            self.transform.world_to_local_matrix(), dtype=np.float32
        ).reshape((4, 4), order="F")
        identity = np.identity(4, dtype=np.float32)
        simulation_to_world = emitter_to_world if local_simulation else identity
        world_to_simulation = world_to_emitter if local_simulation else identity
        result = np.ascontiguousarray(
            np.concatenate(
                [
                    emitter_to_world.reshape(16, order="F"),
                    world_to_emitter.reshape(16, order="F"),
                    simulation_to_world.reshape(16, order="F"),
                    world_to_simulation.reshape(16, order="F"),
                ]
            ),
            dtype=np.float32,
        )
        self._gpu_transform_buffers[local_simulation] = result
        return result

    def _reset_gpu_emitters(self, emitter_index: int | None = None) -> None:
        native = self._native_engine()
        if native is None or not hasattr(native, "_reset_gpu_particle_emitter"):
            return
        emitter_ids = getattr(self, "_gpu_emitter_ids", ())
        if emitter_index is None:
            selected = emitter_ids
        else:
            try:
                runtime_index = getattr(self, "_gpu_emitter_indices", ()).index(
                    emitter_index
                )
            except ValueError:
                return
            selected = (emitter_ids[runtime_index],)
        for emitter_id in selected:
            self._unsubmitted_emitter_seconds.pop(emitter_id, None)
            native._reset_gpu_particle_emitter(emitter_id)
        if emitter_index is None or len(emitter_ids) == 1:
            self._unsubmitted_simulation_seconds = 0.0

    def _set_gpu_emitter_playing(
        self, emitter_index: int, playing: bool
    ) -> bool:
        native = self._native_engine()
        if native is None or not hasattr(
            native, "_set_gpu_particle_emitter_playing"
        ):
            return False
        try:
            runtime_index = getattr(self, "_gpu_emitter_indices", ()).index(
                emitter_index
            )
        except ValueError:
            return False
        emitter_ids = getattr(self, "_gpu_emitter_ids", ())
        if not 0 <= runtime_index < len(emitter_ids):
            return False
        return bool(
            native._set_gpu_particle_emitter_playing(
                emitter_ids[runtime_index], bool(playing)
            )
        )

    def _remove_gpu_emitters(self) -> None:
        if self._pending_gpu_publication is not None:
            self._pending_gpu_publication.cancel(rebuild=True)
        native = self._native_engine()
        emitter_ids = list(getattr(self, "_gpu_emitter_ids", ()))
        unpublished = type(self)._native_publication_batch.pop(self._batch_id, None)
        if unpublished is not None:
            emitter_ids = sorted(set(emitter_ids) | set(unpublished.request['remove_ids']))
        if emitter_ids and native is not None:
            self._submit_gpu_publication(_GpuParticlePublication(
                native, self, dict(graph_instance_id=self._batch_id, programs=[], remove_ids=emitter_ids), lambda: None,
            ))
        self._gpu_emitter_ids = []
        self._gpu_emitter_indices = []
        self._gpu_controllers = []

    def _clear_runtime_state(self) -> None:
        ParticleSystem._hot_reload_systems.pop(id(self), None)
        self._gpu_controllers = []
        self._gpu_emitter_ids = []
        self._gpu_emitter_indices = []
        self._emitter_reload_compatibility = ()
        self._particle_kernel = None
        self._particle_gpu_layouts = ()
        self._particle_metadata = None
        self._particle_event_types = ()
        self._artifact_revision = 0
        self._artifact_registry_revision = int(
            getattr(ParticleArtifactRegistry, "_revision", 0)
        )
        self._artifact_source_key = ""
        self._graph_simulation_time_ticks = 0
        self._unsubmitted_simulation_seconds = 0.0
        self._unsubmitted_emitter_seconds.clear()
        self._emitter_to_world_cache = None
        self._gpu_transform_buffers = {}
        self._compile_retry_at = 0.0
        self._last_compile_error = ""
        self._last_compile_error_log_at = 0.0

    @staticmethod
    def _native_engine():
        from infernux.runtime_services import get_runtime_service

        service = get_runtime_service("gpu-particles")
        if service is not None:
            return service
        from infernux.application import Application

        engine = Application._current_engine()
        if engine is not None:
            return engine.get_native_engine()
        try:
            from infernux.engine.play_mode import PlayModeManager

            manager = PlayModeManager.instance()
            return getattr(manager, "_native_engine", None) if manager else None
        except Exception:
            return None

    def _remove_native_batch(self) -> None:
        self._remove_gpu_emitters()


__all__ = ["ParticleSystem"]
