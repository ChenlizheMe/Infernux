"""ParticleGraph runtime component."""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import os
import struct
import threading
import time
from collections.abc import Sequence
from enum import Enum
from functools import cache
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
    CoordinateSpace,
    ValueType,
    builtin_mesh_name,
)
from infernux.graph.ramp import AnimationCurve, Gradient
from infernux.graph.types import PORTABLE_TYPE_SYSTEM
from infernux.particle import (
    GpuParticleEmitterController,
    EmitterShapeKind,
    ParticleArtifactRegistry,
    ParticleGraphAsset,
    ParticleRuntimeCompatibility,
    SdfVolume,
    VectorField,
    build_gpu_particle_migration,
    classify_emitter_update,
    pack_gpu_particle_parameters,
    pack_gpu_particle_parameter_updates,
)
from infernux.particle.data_interface import MeshResourceBinding
from infernux.components._gizmo_ids import ICON_KIND_PARTICLE
from infernux.lib import Vector3
from .component import InxComponent
from .decorators import add_component_menu, disallow_multiple
from .fields import get_raw_field_value, serialized_field
from .value_document import is_component_ref_document
from ._particle_publication import _GpuParticlePublication, _GpuParticlePublicationBatch


_RUNTIME_BATCH_IDS = itertools.count(1)
_RUNTIME_BATCH_ID_LOCK = threading.Lock()


@cache
def _particle_numpy():
    """Load NumPy when a particle transform needs it. Web may omit it."""
    try:
        import numpy
    except ModuleNotFoundError as exc:
        if exc.name != "numpy":
            raise
        return None
    return numpy


def _is_skinned_mesh_source_document(value) -> bool:
    return is_component_ref_document(value, "SkinnedMeshRenderer")


def _normalize_mesh_source_value(value, parameter_name: str) -> dict:
    """Normalize one Mesh value without turning it into particle state.

    Mesh parameters intentionally accept either an asset reference or a live
    SkinnedMeshRenderer reference. Both are graph-level values consumed by
    Sample Mesh; neither form is a per-particle attribute.
    """
    from infernux.components.ref_wrappers import ComponentRef

    if isinstance(value, ComponentRef):
        if value.component_type != "SkinnedMeshRenderer":
            raise TypeError(
                f"particle Mesh parameter {parameter_name!r} requires a Mesh asset "
                "or SkinnedMeshRenderer"
            )
        return value._serialize()
    if _is_skinned_mesh_source_document(value):
        return dict(value)
    if isinstance(value, AssetReference):
        return value.to_dict()
    if type(value) is dict:
        if value.get("$type") == "component_ref":
            raise TypeError(
                f"particle Mesh parameter {parameter_name!r} requires a Mesh asset "
                "or SkinnedMeshRenderer"
            )
        try:
            return AssetReference.from_dict(value).to_dict()
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"particle Mesh parameter {parameter_name!r} requires a Mesh asset "
                "or SkinnedMeshRenderer"
            ) from exc
    raise TypeError(
        f"particle Mesh parameter {parameter_name!r} requires a Mesh asset "
        "or SkinnedMeshRenderer"
    )


def _resolve_skinned_mesh_source(value, purpose: str):
    if not _is_skinned_mesh_source_document(value):
        return None
    from infernux.components.ref_wrappers import ComponentRef

    reference = ComponentRef._from_dict(value)
    component = reference.resolve()
    if component is None:
        raise RuntimeError(f"{purpose} cannot resolve its SkinnedMeshRenderer")
    native_getter = getattr(component, "_get_bound_native_component", None)
    native = native_getter() if callable(native_getter) else component
    if native is None or type(native).__name__ != "SkinnedMeshRenderer":
        raise RuntimeError(f"{purpose} requires a live SkinnedMeshRenderer")
    return native


def _allocate_runtime_batch_id() -> int:
    """Return a process-unique native graph identity.

    Scene object/component IDs are local to a serialized scene and can be
    reused while the previous scene is still being retired. Native particle
    lifetime therefore needs a separate process identity.
    """
    with _RUNTIME_BATCH_ID_LOCK:
        return next(_RUNTIME_BATCH_IDS)


class ParticleBoundsMode(str, Enum):
    AUTOMATIC = "automatic"
    MANUAL = "manual"


class ParticleOffscreenPolicy(str, Enum):
    ALWAYS_SIMULATE = "always_simulate"
    PAUSE_WHEN_OFFSCREEN = "pause_when_offscreen"


def _decode_gpu_state_value(raw: bytes, offset: int, value_type: ValueType):
    if value_type is ValueType.BOOL:
        return bool(struct.unpack_from("<I", raw, offset)[0])
    if value_type is ValueType.I32:
        return struct.unpack_from("<i", raw, offset)[0]
    if value_type is ValueType.U32:
        return struct.unpack_from("<I", raw, offset)[0]
    if value_type is ValueType.F32:
        return struct.unpack_from("<f", raw, offset)[0]
    component_count = {
        ValueType.VEC2: 2,
        ValueType.VEC3: 3,
        ValueType.VEC4: 4,
        ValueType.COLOR: 4,
    }.get(value_type)
    if component_count is not None:
        return tuple(struct.unpack_from(f"<{component_count}f", raw, offset))
    if value_type is ValueType.MAT3:
        return tuple(
            component
            for column in range(3)
            for component in struct.unpack_from("<3f", raw, offset + column * 16)
        )
    if value_type is ValueType.MAT4:
        return tuple(struct.unpack_from("<16f", raw, offset))
    raise RuntimeError(
        f"GPU particle state sample cannot decode {value_type.value!r} attributes"
    )


@disallow_multiple
@add_component_menu("VFX/Particle System")
class ParticleSystem(InxComponent):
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
    _emitter_to_world_cache: Optional["np.ndarray"] = None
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
        normalized = self._normalize_parameter_value(parameter, value)
        current = self._parameter_overrides.get(parameter.stable_id, parameter.default)
        if current == normalized:
            if self._has_unpublished_candidate():
                return
            if parameter.value_type.value_type not in {ValueType.TEXTURE2D, ValueType.MESH}:
                # An explicit setter still authors this range after the GPU
                # has changed it; the CPU override is not a GPU readback.
                self._upload_parameter_overrides((parameter.stable_id,))
                self._refresh_parameter_material_bindings()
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
            self._refresh_parameter_material_bindings()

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
                self._refresh_parameter_material_bindings()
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
            self._refresh_parameter_material_bindings()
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
        return bool(self.runtime_diagnostics()["resident"])

    @property
    def is_playing(self) -> bool:
        """Whether at least one enabled resident emitter is advancing."""
        return bool(self.runtime_diagnostics()["playing"])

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
            if not self._playing and not self._gpu_update_dirty:
                # A paused graph keeps its last GPU draw registration. Only
                # inspect the emitter transform here so moving the owner while
                # paused still refreshes world-space particles without building
                # controllers, bounds, and a full batch every frame.
                emitter_to_world = self._emitter_matrix()
                if self._emitter_to_world_cache is not None and self._matrix_equal(
                    emitter_to_world, self._emitter_to_world_cache
                ):
                    return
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

    def _publish_gpu_particle_graph(
        self, artifact, metadata, kernel, reload_compatibility, decoded_emitters
    ) -> None:
        self._submit_gpu_publication(self._prepare_gpu_particle_graph(
            artifact, metadata, kernel, reload_compatibility, decoded_emitters,
        ))

    def _prepare_gpu_particle_graph(
        self, artifact, metadata, kernel, reload_compatibility, decoded_emitters
    ) -> _GpuParticlePublication:
        if artifact is None:
            raise RuntimeError("GPU ParticleGraph execution requires an AOT artifact")
        native = self._native_engine()
        if native is None:
            raise RuntimeError("GPU ParticleGraph execution requires a graphical renderer")
        source_emitters = artifact.gpu_source.get("emitters")
        if type(source_emitters) is not list or len(source_emitters) != len(metadata.emitters):
            raise RuntimeError("ParticleGraph GPU emitter metadata is incomplete")
        if len(decoded_emitters) != len(metadata.emitters):
            raise RuntimeError("ParticleGraph decoded GPU programs are incomplete")

        parameter_overrides = self._reconciled_parameter_overrides(metadata.parameters)
        emitter_overrides = self._reconciled_emitter_overrides(metadata.emitters)
        parameter_json = json.dumps(parameter_overrides, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
        emitter_json = json.dumps(emitter_overrides, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
        output_materials = {}
        registry_revision = int(ParticleArtifactRegistry._revision)
        shader_revision = Shader._runtime_revision
        programs = []
        controllers = []
        preserve_states = []
        emitter_ids = []
        emitter_indices = []
        previous_controller_slots = {}
        previous_layouts = {}
        previous_runtime_metadata = {}
        instance_seed = self._instance_random_seed()
        previous_metadata = self._particle_metadata
        if previous_metadata is not None:
            previous_runtime_metadata = {
                emitter.stable_id: emitter for emitter in previous_metadata.emitters
            }
            previous_controller_slots = {
                previous_metadata.emitters[emitter_index].stable_id: slot
                for slot, emitter_index in enumerate(self._gpu_emitter_indices)
                if 0 <= emitter_index < len(previous_metadata.emitters)
            }
            previous_layouts = {
                emitter.stable_id: layout
                for emitter, layout in zip(
                    previous_metadata.emitters,
                    getattr(self, "_particle_gpu_layouts", ()),
                )
            }
        for index, (emitter, source_emitter) in enumerate(
            zip(metadata.emitters, source_emitters)
        ):
            if any(output.output_type not in {"sprite", "mesh", "ribbon"} for output in emitter.outputs):
                raise RuntimeError("the GPU particle renderer received an unsupported output type")
            if (
                type(source_emitter) is not dict
                or source_emitter.get("stable_id") != emitter.stable_id
                or type(source_emitter.get("state_stride")) is not int
                or type(source_emitter.get("event_type_count")) is not int
                or source_emitter["event_type_count"] != len(kernel.events.event_types)
                or type(source_emitter.get("collision_enabled")) is not bool
                or source_emitter["collision_enabled"]
                != emitter.settings.collision_enabled
                or "continuation" not in source_emitter
            ):
                raise RuntimeError("ParticleGraph GPU layout does not match its runtime schedule")
            decoded = decoded_emitters[index]
            source_update_render_fusion = source_emitter.get("update_render_fusion")
            decoded_update_render_fusion = decoded.get("update_render_fusion")
            if type(source_update_render_fusion) is not dict or type(decoded_update_render_fusion) is not dict or source_update_render_fusion != decoded_update_render_fusion:
                raise RuntimeError("ParticleGraph GPU update_render_fusion metadata is missing or mismatched")
            continuation_source = source_emitter["continuation"]
            continuation_binary = decoded.get("continuation")
            if (continuation_source is None) != (continuation_binary is None):
                raise RuntimeError(
                    "ParticleGraph GPU continuation source and binary disagree"
                )
            continuation_program = None
            if continuation_source is not None:
                if (
                    type(continuation_source) is not dict
                    or type(continuation_binary) is not dict
                    or type(continuation_source.get("record_stride")) is not int
                    or type(continuation_source.get("lane_count")) is not int
                    or type(continuation_source.get("join_count")) is not int
                    or continuation_source["record_stride"]
                    != continuation_binary.get("record_stride")
                    or continuation_source["lane_count"]
                    != continuation_binary.get("lane_count")
                    or continuation_source["join_count"]
                    != continuation_binary.get("join_count")
                    or type(continuation_binary.get("stages")) is not dict
                    or set(continuation_binary["stages"])
                    != {"prepare", "classify", "dispatch"}
                ):
                    raise RuntimeError(
                        "ParticleGraph GPU continuation metadata is incomplete"
                    )
                continuation_capacity = (
                    int(emitter.settings.capacity)
                    * int(continuation_source["lane_count"])
                )
                if not 0 < continuation_capacity <= (1 << 24):
                    raise RuntimeError(
                        "ParticleGraph GPU continuation capacity exceeds the native bounded pool"
                    )
                continuation_program = {
                    "capacity": continuation_capacity,
                    "record_stride": continuation_source["record_stride"],
                    "lane_count": continuation_source["lane_count"],
                    "join_count": continuation_source["join_count"],
                    "prepare": continuation_binary["stages"]["prepare"],
                    "classify": continuation_binary["stages"]["classify"],
                    "dispatch": continuation_binary["stages"]["dispatch"],
                }
            emitter_id = self._gpu_emitter_id(emitter.stable_id)
            previous_slot = previous_controller_slots.get(emitter.stable_id)
            previous_controller = self._gpu_controllers[previous_slot] if previous_slot is not None else None
            migration = None
            previous_layout = previous_layouts.get(emitter.stable_id)
            if (
                previous_controller is not None
                and isinstance(previous_layout, dict)
                and previous_layout.get("event_type_count")
                != source_emitter["event_type_count"]
            ):
                reload_compatibility[index] = (
                    ParticleRuntimeCompatibility.EMITTER_RESTART
                )
            if (
                previous_controller is not None
                and reload_compatibility[index]
                is ParticleRuntimeCompatibility.LAYOUT_MIGRATABLE
            ):
                try:
                    migration = build_gpu_particle_migration(
                        previous_layout,
                        source_emitter,
                        kernel.emitters[index],
                    )
                except (KeyError, TypeError, ValueError):
                    reload_compatibility[index] = (
                        ParticleRuntimeCompatibility.EMITTER_RESTART
                    )
            preserve_state = (
                previous_controller is not None
                and reload_compatibility[index]
                in {
                    ParticleRuntimeCompatibility.PARAMETER_ONLY,
                    ParticleRuntimeCompatibility.KERNEL_COMPATIBLE,
                    ParticleRuntimeCompatibility.LAYOUT_MIGRATABLE,
                }
            )
            programs.append(
                {
                    "id": emitter_id,
                    "graph_instance_id": self._batch_id,
                    "graph_emitter_index": index,
                    "owner_object_id": int(self.game_object.id),
                    "owner_layer_mask": 1 << int(self.game_object.layer),
                    "artifact_revision": artifact.revision,
                    "kernel_hash": source_emitter["kernel_hash"],
                    "kernel_sources": dict(source_emitter["stages"]),
                    "stable_id": emitter.stable_id,
                    "capacity": emitter.settings.capacity,
                    "state_stride": source_emitter["state_stride"],
                    "event_type_count": source_emitter["event_type_count"],
                    "collision_enabled": source_emitter["collision_enabled"],
                    "update_render_fusion": dict(source_update_render_fusion),
                    "continuation": continuation_program,
                    "parameter_words": list(
                        pack_gpu_particle_parameters(
                            kernel.parameters,
                            parameter_overrides,
                        )
                    ),
                    "preserve_state": preserve_state,
                    "migration": migration,
                    "data_interface_layout": self._gpu_data_interface_layout(
                        kernel.emitters[index], source_emitter, metadata.parameters,
                        parameter_overrides=parameter_overrides,
                    ),
                    "stages": decoded["stages"],
                    "outputs": [
                        {
                            "id": self._gpu_output_id(emitter.stable_id, output.output_id),
                            "stable_id": output.output_id,
                            "output_type": output.output_type,
                            "mesh": self._gpu_mesh_binding(
                                output,
                                metadata.parameters,
                                emitter.stable_id,
                                parameter_overrides=parameter_overrides,
                            ),
                            "material": self._gpu_material_binding(
                                output, emitter.stable_id, metadata.parameters,
                                parameter_overrides=parameter_overrides, materials=output_materials,
                            ),
                            "receive_scene_lighting": output.receive_scene_lighting,
                            "receive_shadows": output.receive_shadows,
                            "cast_shadows": output.cast_shadows,
                            "soft_particles": output.soft_particles,
                            "soft_distance": output.soft_distance,
                            "sort_mode": output.sort_mode,
                            "ribbon_uv_mode": output.ribbon_uv_mode,
                            "ribbon_uv_scale": output.ribbon_uv_scale,
                            "flipbook_columns": output.flipbook_columns,
                            "flipbook_rows": output.flipbook_rows,
                            "sprite_alignment": output.sprite_alignment,
                            "alignment_axis": list(output.alignment_axis),
                        }
                        for output in emitter.outputs
                    ],
                }
            )
            if preserve_state:
                controller = previous_controller.migrate_to(emitter.settings)
            else:
                previous_emitter = previous_runtime_metadata.get(emitter.stable_id)
                preserve_play_state = bool(
                    previous_controller is not None and previous_emitter is not None
                )
                controller = GpuParticleEmitterController(
                    emitter.settings,
                    system_seed=instance_seed,
                    playing=(
                        previous_controller.is_playing
                        if preserve_play_state
                        else self._emitter_should_play(
                            index,
                            honor_play_on_start=True,
                            metadata=metadata,
                            emitter_overrides=emitter_overrides,
                        )
                    ),
                )
            controllers.append(controller)
            preserve_states.append(preserve_state)
            emitter_ids.append(emitter_id)
            emitter_indices.append(index)

        removed = sorted(set(getattr(self, "_gpu_emitter_ids", ())) - set(emitter_ids))
        event_metadata = artifact.hir.get("events")
        if type(event_metadata) is not dict:
            raise RuntimeError("ParticleGraph event ABI metadata is missing")
        event_types = event_metadata.get("event_types")
        event_abi_hash = event_metadata.get("event_abi_hash")
        if (
            type(event_types) is not list
            or type(event_abi_hash) is not str
        ):
            raise RuntimeError("ParticleGraph event ABI metadata is invalid")
        runtime_event_types = self._build_runtime_event_schema(
            artifact.hir, kernel
        )
        def apply():
            # Only the accepted native publication may replace live Python and
            # serialized instance state. Preparation never mutates that state.
            # The resident graph can keep ticking while the candidate waits for
            # GPU resources. Migrate the state at publication, including IDs
            # reserved and playback changes made during that wait.
            for emitter, controller, preserved in zip(metadata.emitters, controllers, preserve_states):
                previous_slot = previous_controller_slots.get(emitter.stable_id)
                if previous_slot is None:
                    continue
                previous = self._gpu_controllers[previous_slot]
                if preserved:
                    controller._restore(previous._checkpoint())
                else:
                    controller.reset(playing=previous.is_playing)
            self._parameter_overrides = parameter_overrides
            self._emitter_overrides = emitter_overrides
            self._published_emitter_overrides = copy.deepcopy(emitter_overrides)
            self._parameter_overrides_json = parameter_json
            self._emitter_overrides_json = emitter_json
            self._serialized_parameter_overrides_cache = parameter_json
            self._serialized_emitter_overrides_cache = emitter_json
            self._instance_overrides_dirty = False
            self._output_materials = output_materials
            self._gpu_controllers = controllers
            self._gpu_emitter_ids = emitter_ids
            self._gpu_emitter_indices = emitter_indices
            self._unsubmitted_emitter_seconds = {
                emitter_id: self._unsubmitted_emitter_seconds[emitter_id]
                for emitter_id, preserved in zip(emitter_ids, preserve_states)
                if preserved and emitter_id in self._unsubmitted_emitter_seconds
            }
            if not any(preserve_states):
                self._unsubmitted_simulation_seconds = 0.0
            self._particle_event_types = runtime_event_types
            self._particle_kernel = kernel
            self._particle_gpu_layouts = tuple(source_emitters)
            self._particle_metadata = metadata
            self._emitter_reload_compatibility = tuple(reload_compatibility)
            self._artifact_revision = artifact.revision
            self._artifact_registry_revision = registry_revision
            self._shader_runtime_revision = shader_revision
            self._artifact_source_key = artifact.source_key
            self._emitter_to_world_cache = None
            self._compile_retry_at = 0.0
            self._last_compile_error = ""
            self._runtime_rebuild_pending = False
            self._publish_native_playback_states()
            live_stable_ids = {str(emitter.stable_id) for emitter in metadata.emitters}
            self._prewarm_pending_emitters.intersection_update(live_stable_ids)
            self._pending_seek_seconds = {
                stable_id: seconds
                for stable_id, seconds in self._pending_seek_seconds.items()
                if stable_id in live_stable_ids
            }
            for index, (emitter, controller, preserved) in enumerate(zip(metadata.emitters, controllers, preserve_states)):
                if not preserved:
                    self._set_emitter_prewarm_pending(index, controller.is_playing, metadata=metadata)

        definition = self._definition_signature()
        def current():
            if self._try_get_game_object() is None or self._definition_signature() != definition:
                return False
            graph_ref = get_raw_field_value(self, 'graph')
            latest = ParticleArtifactRegistry.get(guid=str(getattr(graph_ref, 'guid', '') or ''))
            return latest is not None and (latest.source_key, latest.revision, latest.source_hash) == (
                artifact.source_key, artifact.revision, artifact.source_hash)

        return _GpuParticlePublication(
            native, self, dict(graph_instance_id=self._batch_id, programs=programs, remove_ids=removed), apply,
            metadata, self._publication_authoring_state(),
            lambda: self._prepare_gpu_particle_graph(
                artifact, metadata, kernel, list(reload_compatibility), decoded_emitters,
            ),
            current,
        )

    def _publish_native_playback_states(self) -> None:
        for emitter_index, controller in zip(
            getattr(self, "_gpu_emitter_indices", ()),
            getattr(self, "_gpu_controllers", ()),
        ):
            self._set_gpu_emitter_playing(emitter_index, controller.is_playing)

    @staticmethod
    def _build_runtime_event_schema(hir: dict, kernel) -> tuple[dict, ...]:
        events = hir.get("events")
        emitters = hir.get("emitters")
        if type(events) is not dict or type(emitters) is not list:
            raise RuntimeError("ParticleGraph runtime event metadata is incomplete")
        encoded_types = events.get("event_types")
        if type(encoded_types) is not list:
            raise RuntimeError("ParticleGraph runtime event metadata is invalid")
        result = []
        if len(encoded_types) != len(kernel.events.event_types):
            raise RuntimeError("ParticleGraph runtime event types do not match the GPU ABI")
        for event_type, kernel_type in zip(encoded_types, kernel.events.event_types):
            if (
                type(event_type) is not dict
                or event_type.get("stable_id") != kernel_type.stable_id
            ):
                raise RuntimeError("ParticleGraph runtime event type order is invalid")
            fields = event_type.get("fields")
            if type(fields) is not list:
                raise RuntimeError("ParticleGraph runtime event fields are invalid")
            result.append(
                {
                    "stable_id": event_type["stable_id"],
                    "name": event_type["name"],
                    "event_type_index": int(kernel_type.type_index),
                    "queue_capacity": int(event_type["queue_capacity"]),
                    "fields": tuple(
                        {
                            "stable_id": field["stable_id"],
                            "name": field["name"],
                            "type": dict(field["type"]),
                            "default": field["default"],
                        }
                        for field in fields
                    ),
                }
            )
        return tuple(result)

    def _update_gpu_particle_graph(self, delta_time: float) -> None:
        native = self._native_engine()
        metadata = self._particle_metadata
        if native is None or metadata is None:
            return
        emitter_to_world = self._emitter_matrix()
        if self._emitter_to_world_cache is None or not self._matrix_equal(
            emitter_to_world, self._emitter_to_world_cache
        ):
            self._emitter_to_world_cache = emitter_to_world
            self._gpu_transform_buffers = {}

        frame_items = []
        if _particle_numpy() is None:
            emitter_position = tuple(float(emitter_to_world[index]) for index in (12, 13, 14))
        else:
            emitter_position = tuple(float(value) for value in emitter_to_world[0:3, 3])
        bounds_mode, manual_bounds_lower, manual_bounds_upper = (
            self._gpu_bounds_request(emitter_to_world)
        )
        raw_offscreen_policy = get_raw_field_value(self, "offscreen_policy")
        try:
            offscreen_policy = (
                raw_offscreen_policy
                if isinstance(raw_offscreen_policy, ParticleOffscreenPolicy)
                else ParticleOffscreenPolicy(str(raw_offscreen_policy))
            )
        except ValueError:
            offscreen_policy = ParticleOffscreenPolicy.ALWAYS_SIMULATE
        transactional_controllers = []
        rollback_controllers = []
        completed_prewarm = set()
        completed_seek = set()
        instance_seed = self._instance_random_seed()
        live_stable_ids = {str(emitter.stable_id) for emitter in metadata.emitters}
        replay_seconds = [
            float(seconds)
            for stable_id, seconds in self._pending_seek_seconds.items()
            if stable_id in live_stable_ids
        ]
        graph_running = bool(self._playing)
        executing_any = graph_running and any(
            controller.is_playing and self._emitter_is_enabled(emitter_index)
            for emitter_index, controller in zip(
                self._gpu_emitter_indices, self._gpu_controllers
            )
        )
        graph_ticks = int(self._graph_simulation_time_ticks)
        startup_prewarm_seconds = max(
            (
                float(emitter.settings.start_delay)
                + float(emitter.settings.duration)
                for emitter in metadata.emitters
                if str(emitter.stable_id) in self._prewarm_pending_emitters
                and bool(emitter.settings.loop)
            ),
            default=0.0,
        )
        graph_prewarm = bool(
            graph_running
            and bool(get_raw_field_value(self, "prewarm"))
            and graph_ticks == 0
            and startup_prewarm_seconds > 0.0
        )
        if graph_prewarm:
            replay_seconds.append(startup_prewarm_seconds)
        replay_end_ticks = max(
            [graph_ticks]
            + [
                int(round(seconds * 1_000_000_000.0))
                for seconds in replay_seconds
            ]
        )
        next_graph_ticks = replay_end_ticks
        if executing_any:
            next_graph_ticks = min(
                0xFFFFFFFFFFFFFFFF,
                replay_end_ticks
                + int(round((delta_time + self._unsubmitted_simulation_seconds) * 1_000_000_000.0)),
            )
        for controller_slot, (emitter_id, emitter_index, controller) in enumerate(
            zip(
                self._gpu_emitter_ids,
                self._gpu_emitter_indices,
                self._gpu_controllers,
            )
        ):
            emitter = metadata.emitters[emitter_index]
            enabled = self._emitter_is_enabled(emitter_index)
            stable_id = str(emitter.stable_id)
            seek_seconds = self._pending_seek_seconds.get(stable_id)
            if seek_seconds is not None and not enabled:
                self._pending_seek_seconds.pop(stable_id, None)
                seek_seconds = None
            wants_prewarm = bool(
                graph_prewarm and enabled and controller.is_playing
            )
            preroll_steps = []
            force_render_after_preroll = False
            if seek_seconds is not None:
                was_playing = controller.is_playing
                working_controller = GpuParticleEmitterController(
                    emitter.settings,
                    playing=True,
                    system_seed=instance_seed,
                )
                preroll_steps = self._build_gpu_preroll_steps(
                    working_controller,
                    seek_seconds,
                    emitter_position,
                    operation="seek",
                    end_time_ticks=replay_end_ticks,
                )
                if not was_playing:
                    working_controller.pause()
                transactional_controllers.append(
                    (controller_slot, working_controller)
                )
                completed_seek.add(stable_id)
                force_render_after_preroll = True
            elif wants_prewarm and enabled and controller.is_playing:
                working_controller = copy.deepcopy(controller)
                preroll_steps = self._build_gpu_preroll_steps(
                    working_controller,
                    startup_prewarm_seconds,
                    emitter_position,
                    operation="prewarm",
                    end_time_ticks=replay_end_ticks,
                )
                transactional_controllers.append(
                    (controller_slot, working_controller)
                )
                completed_prewarm.add(stable_id)
            else:
                working_controller = controller
                rollback_controllers.append(
                    (working_controller, working_controller._checkpoint())
                )
            schedule = working_controller.tick(
                delta_time + self._unsubmitted_emitter_seconds.get(emitter_id, 0.0),
                emitter_position,
                enabled=enabled,
                runtime_managed_playing=executing_any and seek_seconds is None,
                simulation_time_ticks=next_graph_ticks,
            )
            transforms = self._gpu_transform_buffer(
                emitter.settings.simulation_space.value == "local"
            )
            frame_items.append(
                {
                    "emitter_id": emitter_id,
                    "preroll_steps": preroll_steps,
                    "owner_layer_mask": 1 << int(self.game_object.layer),
                    "spawn_count": schedule.spawn_count,
                    "spawn_base_id": schedule.spawn_base_id,
                    "spawn_generation": schedule.spawn_generation,
                    "system_seed": schedule.system_seed,
                    "simulation_step": schedule.simulation_step,
                    "simulation_time_ticks": schedule.simulation_time_ticks,
                    "delta_time": schedule.delta_time,
                    "transforms": transforms,
                    "simulate": schedule.simulate,
                    "render": (schedule.render or force_render_after_preroll)
                    and enabled
                    and self._editor_preview_emitter_visible(emitter_index),
                    "offscreen_policy": offscreen_policy.value,
                    # A paused seek still needs one export-only GPU pass.
                    # Force visibility policy for that pass while keeping
                    # simulate=False, so state/time do not advance again.
                    "force_simulation": force_render_after_preroll
                    and not schedule.simulate,
                    "bounds_mode": bounds_mode,
                    "manual_bounds_lower": manual_bounds_lower,
                    "manual_bounds_upper": manual_bounds_upper,
                }
            )
        if frame_items:
            accepted = False
            try:
                accepted = bool(
                    native._begin_gpu_particle_batch(self._batch_id, frame_items)
                )
            finally:
                if not accepted:
                    for controller, checkpoint in rollback_controllers:
                        controller._restore(checkpoint)
            if accepted:
                if executing_any or replay_seconds:
                    self._graph_simulation_time_ticks = next_graph_ticks
                if executing_any:
                    self._unsubmitted_simulation_seconds = 0.0
                    if self._unsubmitted_emitter_seconds:
                        for item in frame_items:
                            if item["simulate"]:
                                self._unsubmitted_emitter_seconds.pop(item["emitter_id"], None)
                for controller_slot, controller in transactional_controllers:
                    self._gpu_controllers[controller_slot] = controller
                self._prewarm_pending_emitters.difference_update(completed_prewarm)
                for stable_id in completed_seek:
                    self._pending_seek_seconds.pop(stable_id, None)
                self._gpu_update_dirty = False
            elif executing_any:
                # The GPU still owns the previous draw. Carry this elapsed
                # interval to the next particle request that can be accepted.
                self._unsubmitted_simulation_seconds += delta_time
                self._unsubmitted_emitter_seconds.update(
                    (item["emitter_id"], item["delta_time"])
                    for item in frame_items if item["simulate"]
                )

    def _build_gpu_preroll_steps(
        self,
        controller,
        total_seconds: float,
        emitter_position,
        *,
        operation: str,
        end_time_ticks: int,
    ) -> list[dict]:
        total_seconds = float(total_seconds)
        step_seconds = float(self._PREROLL_STEP_SECONDS)
        step_count = int(math.ceil(total_seconds / step_seconds))
        if step_count > self._MAX_PREROLL_STEPS:
            raise RuntimeError(
                f"particle {operation} requires {step_count} fixed steps; maximum is "
                f"{self._MAX_PREROLL_STEPS}"
            )
        result = []
        remaining = total_seconds
        total_ticks = int(round(total_seconds * 1_000_000_000.0))
        start_ticks = max(0, int(end_time_ticks) - total_ticks)
        elapsed_ticks = 0
        for _ in range(step_count):
            delta_time = min(step_seconds, remaining)
            elapsed_ticks += int(round(delta_time * 1_000_000_000.0))
            schedule = controller.tick(
                delta_time,
                emitter_position,
                enabled=True,
                simulation_time_ticks=min(
                    int(end_time_ticks), start_ticks + elapsed_ticks
                ),
            )
            result.append(
                {
                    "spawn_count": schedule.spawn_count,
                    "spawn_base_id": schedule.spawn_base_id,
                    "spawn_generation": schedule.spawn_generation,
                    "system_seed": schedule.system_seed,
                    "simulation_step": schedule.simulation_step,
                    "simulation_time_ticks": schedule.simulation_time_ticks,
                    "delta_time": schedule.delta_time,
                }
            )
            remaining = max(0.0, remaining - delta_time)
        return result

    def _gpu_bounds_request(self, emitter_to_world) -> tuple[str, list[float], list[float]]:
        raw_mode = get_raw_field_value(self, "bounds_mode")
        try:
            mode = (
                raw_mode
                if isinstance(raw_mode, ParticleBoundsMode)
                else ParticleBoundsMode(str(raw_mode))
            )
        except ValueError:
            mode = ParticleBoundsMode.AUTOMATIC
        if mode is ParticleBoundsMode.AUTOMATIC:
            return mode.value, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]

        center_value = get_raw_field_value(self, "manual_bounds_center")
        size_value = get_raw_field_value(self, "manual_bounds_size")
        center_values = tuple(float(value) for value in (center_value.x, center_value.y, center_value.z))
        half_size_values = tuple(abs(float(value)) * 0.5 for value in (size_value.x, size_value.y, size_value.z))
        if not all(math.isfinite(value) for value in center_values + half_size_values):
            raise ValueError("particle manual bounds must contain finite values")

        np = _particle_numpy()
        if np is None:
            matrix = tuple(float(value) for value in emitter_to_world)
            world_corners = []
            for sx, sy, sz in (
                (-1.0, -1.0, -1.0),
                (-1.0, -1.0, 1.0),
                (-1.0, 1.0, -1.0),
                (-1.0, 1.0, 1.0),
                (1.0, -1.0, -1.0),
                (1.0, -1.0, 1.0),
                (1.0, 1.0, -1.0),
                (1.0, 1.0, 1.0),
            ):
                x = center_values[0] + sx * half_size_values[0]
                y = center_values[1] + sy * half_size_values[1]
                z = center_values[2] + sz * half_size_values[2]
                world_corners.append(
                    (
                        matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12],
                        matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13],
                        matrix[2] * x + matrix[6] * y + matrix[10] * z + matrix[14],
                    )
                )
            if not all(math.isfinite(value) for corner in world_corners for value in corner):
                raise ValueError("particle manual bounds transform produced non-finite values")
            return (
                mode.value,
                [min(corner[axis] for corner in world_corners) for axis in range(3)],
                [max(corner[axis] for corner in world_corners) for axis in range(3)],
            )

        center = np.asarray(center_values, dtype=np.float32)
        half_size = np.asarray(half_size_values, dtype=np.float32)

        signs = np.asarray(
            [
                (-1.0, -1.0, -1.0),
                (-1.0, -1.0, 1.0),
                (-1.0, 1.0, -1.0),
                (-1.0, 1.0, 1.0),
                (1.0, -1.0, -1.0),
                (1.0, -1.0, 1.0),
                (1.0, 1.0, -1.0),
                (1.0, 1.0, 1.0),
            ],
            dtype=np.float32,
        )
        local_corners = center + signs * half_size
        homogeneous = np.concatenate(
            [local_corners, np.ones((8, 1), dtype=np.float32)], axis=1
        )
        world_corners = (emitter_to_world @ homogeneous.T).T[:, :3]
        if not np.all(np.isfinite(world_corners)):
            raise ValueError("particle manual bounds transform produced non-finite values")
        lower = np.min(world_corners, axis=0)
        upper = np.max(world_corners, axis=0)
        return mode.value, lower.tolist(), upper.tolist()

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

    def _emitter_shape_gizmo_matrix(self, shape_space: str) -> list[float]:
        if shape_space != "world":
            return list(self.transform.local_to_world_matrix())
        position = self.transform.position
        return [
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            float(position.x),
            float(position.y),
            float(position.z),
            1.0,
        ]

    def _sdf_emitter_shape_gizmo_matrix(self, emitter, shape) -> list[float]:
        interface = next(
            (
                item
                for item in emitter.data_interfaces
                if isinstance(item, SdfVolume)
                and item.stable_id == shape.sdf_interface
            ),
            None,
        )
        if interface is None:
            return self._emitter_shape_gizmo_matrix(shape.space.value)
        np = _particle_numpy()
        field_to_space = np.asarray(
            interface.field_to_space, dtype=np.float32
        ).reshape(4, 4)
        if interface.space is CoordinateSpace.WORLD:
            field_to_world = field_to_space
        else:
            emitter_to_world = np.asarray(
                self.transform.local_to_world_matrix(), dtype=np.float32
            ).reshape(4, 4, order="F")
            field_to_world = emitter_to_world @ field_to_space
        if not np.all(np.isfinite(field_to_world)):
            return self._emitter_shape_gizmo_matrix(shape.space.value)
        return field_to_world.reshape(-1, order="F").tolist()

    @staticmethod
    def _emitter_gizmo_color(index: int) -> tuple[float, float, float]:
        palette = (
            (1.0, 0.68, 0.22),
            (0.32, 0.82, 1.0),
            (0.56, 0.92, 0.42),
            (0.92, 0.48, 0.78),
        )
        return palette[index % len(palette)]

    def _draw_emitter_shape_gizmo(self, gizmos, shape) -> None:
        kind = shape.kind
        if kind is EmitterShapeKind.SPHERE:
            gizmos.draw_wire_sphere((0.0, 0.0, 0.0), float(shape.radius))
            return
        if kind is EmitterShapeKind.BOX:
            gizmos.draw_wire_cube((0.0, 0.0, 0.0), tuple(shape.dimensions))
            return
        if kind is EmitterShapeKind.CONE:
            ParticleSystem._draw_cone_emitter_gizmo(
                gizmos, float(shape.radius), float(shape.angle_degrees)
            )
            return
        if kind is EmitterShapeKind.MESH:
            bounds = self._mesh_emitter_gizmo_bounds(shape)
            if bounds is None:
                self._draw_emitter_origin_gizmo(gizmos)
                return
            minimum = bounds[:3]
            maximum = bounds[3:]
            center = tuple((low + high) * 0.5 for low, high in zip(minimum, maximum))
            size = tuple(max(0.0, high - low) for low, high in zip(minimum, maximum))
            gizmos.draw_wire_cube(center, size)
            return
        if kind is EmitterShapeKind.SDF:
            gizmos.draw_wire_cube((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
            return

        self._draw_emitter_origin_gizmo(gizmos)

    @staticmethod
    def _draw_emitter_origin_gizmo(gizmos) -> None:
        marker = 0.2
        gizmos.draw_line((-marker, 0.0, 0.0), (marker, 0.0, 0.0))
        gizmos.draw_line((0.0, -marker, 0.0), (0.0, marker, 0.0))
        gizmos.draw_line((0.0, 0.0, -marker), (0.0, 0.0, marker))

    def _mesh_emitter_gizmo_bounds(self, shape) -> tuple[float, ...] | None:
        reference = shape.mesh
        key = str(reference.guid or "").strip()
        if not key:
            return None
        cache = getattr(self, "_emitter_mesh_gizmo_bounds", None)
        if cache is None:
            cache = self._emitter_mesh_gizmo_bounds = {}
        if key in cache:
            return cache[key]
        try:
            mesh = self._resolve_mesh_shape(shape)
            bounds = tuple(float(value) for value in mesh.get_bounds())
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
            return None
        if len(bounds) != 6 or not all(math.isfinite(value) for value in bounds):
            return None
        cache[key] = bounds
        return bounds

    @staticmethod
    def _draw_cone_emitter_gizmo(gizmos, radius: float, angle_degrees: float) -> None:
        segments = 24
        radius = max(0.0, radius)
        gizmos.draw_wire_arc((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), radius, segments=segments)

        direction_length = max(1.0, radius * 2.0)
        if angle_degrees >= 90.0:
            gizmos.draw_wire_sphere((0.0, 0.0, 0.0), direction_length, segments=segments)
            return

        spread = math.tan(math.radians(max(0.0, angle_degrees))) * direction_length
        gizmos.draw_wire_arc(
            (0.0, 0.0, direction_length),
            (0.0, 0.0, 1.0),
            spread,
            segments=segments,
        )
        for index in range(8):
            angle = math.tau * index / 8.0
            end = (
                math.cos(angle) * spread,
                math.sin(angle) * spread,
                direction_length,
            )
            gizmos.draw_line((0.0, 0.0, 0.0), end)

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

    @staticmethod
    def _matrix_equal(left, right) -> bool:
        np = _particle_numpy()
        if np is None:
            return tuple(left) == tuple(right)
        return bool(np.array_equal(left, right))

    def _emitter_matrix(self):
        flat = self.transform.local_to_world_matrix()
        np = _particle_numpy()
        if np is None:
            return tuple(float(value) for value in flat)
        return np.asarray(flat, dtype=np.float32).reshape((4, 4), order="F")

    def _gpu_transform_buffer(self, local_simulation: bool):
        cached = self._gpu_transform_buffers.get(local_simulation)
        if cached is not None:
            return cached
        emitter_to_world = self._emitter_to_world_cache
        if emitter_to_world is None:
            emitter_to_world = self._emitter_matrix()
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

    @staticmethod
    def _particle_source_path(graph_ref: ParticleGraphRef) -> str:
        if graph_ref is None:
            return ""
        guid = str(getattr(graph_ref, "guid", "") or "").strip()
        if not guid:
            return ""
        try:
            from infernux.core.asset_ref import _get_asset_database

            database = _get_asset_database()
            return str(database.get_path_from_guid(guid) or "") if database else ""
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
            return ""

    def _gpu_emitter_id(self, stable_id: str) -> int:
        identity = f"{int(self._batch_id) & 0xFFFFFFFFFFFFFFFF}:{stable_id}"
        value = int.from_bytes(
            hashlib.blake2b(identity.encode("utf-8"), digest_size=8).digest(),
            "little",
        )
        return value or 1

    def _gpu_output_id(self, emitter_stable_id: str, output_stable_id: str) -> int:
        identity = (
            f"{int(self._batch_id) & 0xFFFFFFFFFFFFFFFF}:"
            f"{emitter_stable_id}:{output_stable_id}"
        )
        value = int.from_bytes(
            hashlib.blake2b(identity.encode("utf-8"), digest_size=8).digest(),
            "little",
        )
        return value or 1

    @staticmethod
    def _particle_texture_guid(value) -> str:
        """Preserve the asset reference, including an unassigned shader input."""
        if isinstance(value, AssetReference):
            reference = value
        elif isinstance(value, dict):
            reference = AssetReference.from_dict(value)
        else:
            if type(value) is str and value.strip() in {"", "white", "black", "normal"}:
                return value.strip()
            raise TypeError("particle surface texture requires an asset reference or a builtin token")

        return str(reference.guid or "").strip()

    @staticmethod
    def _create_gpu_output_material(output, emitter_id: str):
        from infernux.core.material import Material

        template = None if output.output_type == "mesh" else Material.get("ParticleSpriteMaterial")
        if template is None:
            material = Material.from_shader(output.shader, f"ParticleOutput:{emitter_id}:{output.output_id}")
        else:
            material = template.clone()
            material.vert_shader_name = ""
            material.frag_shader_name = str(output.shader)
        Shader._apply_published_surface(material)
        return material

    @classmethod
    def _prepare_scene_graphics(cls, scene, engine) -> None:
        outputs = {}
        for owner in scene.get_all_objects():
            if not owner.is_active_in_hierarchy():
                continue
            for component in owner.get_py_components():
                if not isinstance(component, cls) or not component.enabled:
                    continue
                graph = get_raw_field_value(component, "graph")
                artifact = ParticleArtifactRegistry.get(guid=getattr(graph, "guid", ""))
                if artifact is None:
                    continue
                metadata, _, _ = ParticleArtifactRegistry.decode_runtime_artifact(artifact)
                for emitter in metadata.emitters:
                    for output in emitter.outputs:
                        key = (output.output_type, output.shader, output.receive_scene_lighting,
                               output.cast_shadows, output.soft_particles)
                        if key in outputs:
                            continue
                        try:
                            outputs[key] = cls._create_gpu_output_material(output, emitter.stable_id)
                        except (OSError, RuntimeError, ValueError) as exc:
                            Debug.log_error(f"Particle output shader preparation failed for {output.shader!r}: {exc}")
        sources = [
            (kind, material.native, lit, shadow, soft)
            for (kind, _, lit, shadow, soft), material in outputs.items()
        ]
        try:
            engine._prepare_authoring_particle_programs(sources)
        except (OSError, RuntimeError, ValueError) as exc:
            engine._prepare_authoring_particle_programs([])
            Debug.log_error(f"Particle shader preparation failed: {exc}")

    def _gpu_material_binding(
        self, output, emitter_id: str = "", parameters=(), *, parameter_overrides=None, materials=None
    ) -> dict[str, object]:
        overrides = self._parameter_overrides if parameter_overrides is None else parameter_overrides
        cache = self._output_materials if materials is None else materials
        is_mesh = output.output_type == "mesh"
        state: dict[str, object] = {
            "render_queue": 2000 if is_mesh else 3000,
            "blend_enabled": not is_mesh,
            "depth_test_enabled": True,
            "depth_write_enabled": is_mesh,
            "native": None,
        }
        try:
            cache_key = (str(emitter_id), str(output.output_id))
            material = cache.get(cache_key)
            if material is None and materials is not None:
                previous = self._output_materials.get(cache_key)
                if previous is not None and not previous.vert_shader_name and previous.frag_shader_name == output.shader:
                    material = previous.clone()
                    cache[cache_key] = material
            if (
                material is None
                or material.vert_shader_name
                or material.frag_shader_name != output.shader
            ):
                material = self._create_gpu_output_material(output, emitter_id)
                cache[cache_key] = material
            elif materials is not None:
                Shader._apply_published_surface(material)
            parameters_by_id = {parameter.stable_id: parameter for parameter in parameters}
            for binding in output.shader_properties:
                # A connected graph parameter owns the value even before the
                # first override, and after reset. Shader defaults only apply
                # to unconnected shader inputs.
                if binding.parameter_id:
                    parameter = parameters_by_id[binding.parameter_id]
                    value = overrides.get(binding.parameter_id, parameter.default)
                    if parameter.value_type.value_type is not binding.value_type.value_type:
                        value = PORTABLE_TYPE_SYSTEM.resize_numeric_value(value, parameter.value_type, binding.value_type)
                else:
                    value = binding.default
                kind = binding.value_type.value_type
                if kind is ValueType.TEXTURE2D:
                    material.native.set_texture_guid(
                        binding.name, self._particle_texture_guid(value)
                    )
                elif kind is ValueType.F32:
                    material.native.set_float(binding.name, float(value))
                elif kind is ValueType.I32:
                    material.native.set_int(binding.name, int(value))
                elif kind is ValueType.VEC2:
                    material.native.set_vector2(binding.name, value)
                elif kind is ValueType.VEC3:
                    material.native.set_vector3(binding.name, value)
                elif kind is ValueType.COLOR:
                    material.native.set_color(binding.name, value)
                elif kind is ValueType.VEC4:
                    material.native.set_vector4(binding.name, value)
                elif kind is ValueType.MAT4:
                    material.native.set_matrix(binding.name, value)
            if material is not None:
                state.update(
                    render_queue=int(material.render_queue),
                    blend_enabled=bool(material.blend_enable),
                    depth_test_enabled=bool(material.depth_test_enable),
                    depth_write_enabled=bool(material.depth_write_enable),
                    native=material.native,
                )
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
            raise RuntimeError(
                f"GPU particle output {getattr(output, 'output_id', '<unknown>')!r} "
                f"could not create its {getattr(output, 'shader', '<unknown>')!r} material: {exc}"
            ) from exc
        if state["native"] is None:
            raise RuntimeError(
                f"GPU particle output {getattr(output, 'output_id', '<unknown>')!r} "
                "did not produce a native material"
            )
        if not is_mesh and bool(getattr(output, "soft_particles", False)):
            from infernux.lib import EngineConfig

            state.update(
                render_queue=max(
                    int(state["render_queue"]),
                    int(EngineConfig.get().transparent_queue_min),
                ),
                blend_enabled=True,
                depth_write_enabled=False,
            )
        return state

    def _gpu_mesh_binding(
        self,
        output,
        parameters=(),
        emitter_id: str = "",
        *,
        parameter_overrides=None,
    ) -> object:
        if output.output_type != "mesh":
            return None
        overrides = self._parameter_overrides if parameter_overrides is None else parameter_overrides
        reference = output.mesh
        if output.mesh_parameter:
            parameter = next(
                (
                    item
                    for item in parameters
                    if item.stable_id == output.mesh_parameter
                ),
                None,
            )
            if (
                parameter is None
                or parameter.value_type.value_type is not ValueType.MESH
            ):
                raise RuntimeError(
                    f"ParticleGraph Mesh Output parameter {output.mesh_parameter!r} is missing"
                )
            value = overrides.get(
                output.mesh_parameter,
                parameter.default,
            )
            if _is_skinned_mesh_source_document(value):
                raise RuntimeError(
                    "ParticleGraph Static Mesh Output cannot consume a live "
                    "SkinnedMeshRenderer; use the Mesh asset itself"
                )
            reference = AssetReference.from_dict(value)
        return self._resolve_mesh_reference(
            reference, "ParticleGraph Mesh Output"
        )

    @classmethod
    def _resolve_mesh_reference(cls, reference, purpose: str):
        from infernux.lib import AssetRegistry, get_builtin_primitive_mesh

        builtin_name = builtin_mesh_name(reference)
        if builtin_name:
            return get_builtin_primitive_mesh(builtin_name)

        registry = AssetRegistry.instance()
        native = registry.load_mesh_by_guid(reference.guid) if reference.guid else None
        if native is None:
            identity = reference.guid or "<empty reference>"
            raise RuntimeError(f"{purpose} cannot load {identity!r}")
        return native

    @classmethod
    def _resolve_mesh_shape(cls, shape):
        return cls._resolve_mesh_reference(
            shape.mesh, "ParticleGraph Mesh emitter shape"
        )

    def _gpu_data_interface_layout(
        self, emitter, source_emitter, parameters, *, parameter_overrides=None
    ) -> dict[str, object]:
        overrides = self._parameter_overrides if parameter_overrides is None else parameter_overrides
        layout = source_emitter.get("data_interface_layout")
        if type(layout) is not dict:
            raise RuntimeError("ParticleGraph GPU data interface layout is missing")
        volume_layouts = layout.get("volume_interfaces")
        if type(volume_layouts) is not list:
            raise RuntimeError("ParticleGraph GPU volume-interface layout is invalid")
        texture_layouts = layout.get("texture2d_parameters")
        if type(texture_layouts) is not list:
            raise RuntimeError("ParticleGraph GPU Texture2D parameter layout is invalid")
        mesh_layouts = layout.get("mesh_interfaces")
        if type(mesh_layouts) is not list:
            raise RuntimeError("ParticleGraph GPU Mesh resource layout is invalid")
        if not volume_layouts and not texture_layouts and not mesh_layouts:
            return dict(layout)

        from infernux.lib import AssetRegistry

        registry = AssetRegistry.instance()
        result = dict(layout)
        volumes = {
            interface.stable_id: interface
            for interface in emitter.data_interfaces
            if isinstance(interface, (VectorField, SdfVolume))
        }
        decoded_volumes = []
        for encoded in volume_layouts:
            if type(encoded) is not dict:
                raise RuntimeError("ParticleGraph GPU volume-interface layout is invalid")
            stable_id = encoded.get("stable_id")
            interface = volumes.get(stable_id)
            if interface is None:
                raise RuntimeError(
                    f"ParticleGraph GPU volume interface {stable_id!r} is missing"
                )
            reference = interface.texture
            if not reference.guid:
                raise RuntimeError(
                    f"ParticleGraph GPU volume interface {stable_id!r} requires an imported texture GUID"
                )
            native = registry.load_texture_by_guid(reference.guid)
            if native is None:
                raise RuntimeError(
                    f"ParticleGraph GPU volume interface {stable_id!r} cannot load {reference.guid!r}"
                )
            expected_semantic = (
                "vector_field" if isinstance(interface, VectorField) else "signed_distance_field"
            )
            if native.dimension != "3d" or native.semantic != expected_semantic:
                raise RuntimeError(
                    f"ParticleGraph GPU volume interface {stable_id!r} requires a {expected_semantic} Texture3D"
                )
            np = _particle_numpy()
            field_to_space = np.asarray(interface.field_to_space, dtype=np.float32).reshape(4, 4)
            bake_basis = np.asarray(native.bake_basis, dtype=np.float32).reshape(4, 4)
            decoded = dict(encoded)
            decoded.update(
                texture_guid=reference.guid,
                space=interface.space.value,
                field_to_space=(field_to_space @ bake_basis).reshape(-1).tolist(),
                filtering=interface.filtering.value,
                native=native,
            )
            if isinstance(interface, VectorField):
                decoded.update(
                    vector_scale=interface.vector_scale,
                    boundary=interface.boundary.value,
                )
            else:
                decoded.update(distance_scale=interface.distance_scale)
            decoded_volumes.append(decoded)
        result["volume_interfaces"] = decoded_volumes
        parameter_by_id = {
            parameter.stable_id: parameter for parameter in parameters
        }
        decoded_textures = []
        for encoded in texture_layouts:
            if type(encoded) is not dict:
                raise RuntimeError(
                    "ParticleGraph GPU Texture2D parameter layout is invalid"
                )
            stable_id = str(encoded.get("stable_id") or "")
            parameter = parameter_by_id.get(stable_id)
            if (
                parameter is None
                or parameter.value_type.value_type is not ValueType.TEXTURE2D
            ):
                raise RuntimeError(
                    f"ParticleGraph GPU Texture2D parameter {stable_id!r} is missing"
                )
            default = AssetReference.from_dict(parameter.default)
            reference = AssetReference.from_dict(
                overrides.get(stable_id, default.to_dict())
            )
            native = (
                registry.load_texture_by_guid(reference.guid)
                if reference.guid
                else None
            )
            if reference.guid and (
                native is None or str(native.dimension).lower() != "2d"
            ):
                raise RuntimeError(
                    f"ParticleGraph Texture2D parameter {parameter.name!r} cannot load a Texture2D from {reference.guid!r}"
                )
            decoded = dict(encoded)
            decoded.update(
                texture_guid=reference.guid or "white",
                native=native,
            )
            decoded_textures.append(decoded)
        result["texture2d_parameters"] = decoded_textures
        mesh_by_id = {
            interface.stable_id: interface
            for interface in emitter.data_interfaces
            if isinstance(interface, MeshResourceBinding)
        }
        decoded_meshes = []
        for encoded in mesh_layouts:
            if type(encoded) is not dict:
                raise RuntimeError("ParticleGraph GPU Mesh resource layout is invalid")
            try:
                stable_id = str(encoded["stable_id"])
                interface = mesh_by_id.get(stable_id)
                reference = (
                    interface.mesh
                    if interface is not None
                    else AssetReference.from_dict(encoded["mesh"])
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise RuntimeError(
                    "ParticleGraph GPU Mesh resource reference is invalid"
                ) from exc
            if stable_id != "__emitter_shape_mesh" and interface is None:
                raise RuntimeError(
                    f"ParticleGraph GPU Mesh resource binding {stable_id!r} is missing"
                )
            decoded = dict(encoded)
            if interface is not None:
                reference = interface.mesh
                if interface.mesh_parameter:
                    parameter = parameter_by_id.get(interface.mesh_parameter)
                    if (
                        parameter is None
                        or parameter.value_type.value_type is not ValueType.MESH
                    ):
                        raise RuntimeError(
                            f"ParticleGraph Mesh resource parameter "
                            f"{interface.mesh_parameter!r} is missing"
                        )
                    authored = AssetReference.from_dict(parameter.default)
                    override = overrides.get(
                        interface.mesh_parameter, authored.to_dict()
                    )
                    skinned_source = _resolve_skinned_mesh_source(
                        override,
                        "ParticleGraph GPU Mesh resource binding",
                    )
                    if skinned_source is not None:
                        decoded.update(
                            source_kind="skinned_renderer",
                            native_skinned_renderer=skinned_source,
                            native=None,
                            space="world",
                            mesh_to_space=list(interface.mesh_to_space),
                            mesh=authored.to_dict(),
                            mesh_parameter=interface.mesh_parameter,
                        )
                        decoded_meshes.append(decoded)
                        continue
                    overridden = AssetReference.from_dict(override)
                    if overridden.guid:
                        reference = overridden
                decoded.update(
                    source_kind="asset",
                    space=interface.space.value,
                    mesh_to_space=list(interface.mesh_to_space),
                    mesh=reference.to_dict(),
                    mesh_parameter=interface.mesh_parameter,
                )
            else:
                decoded["source_kind"] = "asset"
            decoded["native"] = self._resolve_mesh_reference(
                reference, "ParticleGraph GPU Mesh resource binding"
            )
            decoded_meshes.append(decoded)
        result["mesh_interfaces"] = decoded_meshes
        return result

    def _resolve_vector_field(self, emitter_id: str, interface: VectorField):
        from infernux.lib import AssetRegistry

        reference = interface.texture
        if not reference.guid:
            raise RuntimeError(
                f"ParticleGraph Vector Field {interface.stable_id!r} requires an imported texture GUID"
            )
        native = AssetRegistry.instance().load_texture_by_guid(reference.guid)
        if native is None or native.dimension != "3d" or native.semantic != "vector_field":
            raise RuntimeError(
                f"ParticleGraph Vector Field {interface.stable_id!r} cannot load a VectorField Texture3D from {reference.guid!r}"
            )
        return native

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

    def _decode_parameter_overrides(self) -> dict[str, object]:
        raw = get_raw_field_value(self, "_parameter_overrides_json")
        try:
            value = json.loads(raw or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            Debug.log_warning("[ParticleSystem] Invalid serialized parameter overrides were discarded")
            return {}
        if type(value) is not dict or any(type(key) is not str for key in value):
            Debug.log_warning("[ParticleSystem] Invalid serialized parameter overrides were discarded")
            return {}
        return value

    def _decode_emitter_overrides(self) -> dict[str, dict[str, bool]]:
        raw = get_raw_field_value(self, "_emitter_overrides_json")
        try:
            value = json.loads(raw or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            Debug.log_warning(
                "[ParticleSystem] Invalid serialized emitter overrides were discarded"
            )
            return {}
        if type(value) is not dict:
            return {}
        result = {}
        for stable_id, options in value.items():
            if (
                type(stable_id) is str
                and type(options) is dict
                and type(options.get("enabled")) is bool
                and type(options.get("play_on_start")) is bool
            ):
                result[stable_id] = {
                    "enabled": options["enabled"],
                    "play_on_start": options["play_on_start"],
                }
        return result

    def _store_parameter_overrides(self) -> None:
        if self._has_unpublished_candidate():
            return
        encoded = json.dumps(
            self._parameter_overrides,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        if get_raw_field_value(self, "_parameter_overrides_json") != encoded:
            self._parameter_overrides_json = encoded
        self._serialized_parameter_overrides_cache = str(
            get_raw_field_value(self, "_parameter_overrides_json") or "{}"
        )
        self._parameter_overrides = self._decode_parameter_overrides()
        self._instance_overrides_dirty = False

    def _store_emitter_overrides(self) -> None:
        if self._has_unpublished_candidate():
            return
        encoded = json.dumps(
            self._emitter_overrides,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        if get_raw_field_value(self, "_emitter_overrides_json") != encoded:
            self._emitter_overrides_json = encoded
        self._serialized_emitter_overrides_cache = str(
            get_raw_field_value(self, "_emitter_overrides_json") or "{}"
        )
        self._emitter_overrides = self._decode_emitter_overrides()
        self._published_emitter_overrides = copy.deepcopy(self._emitter_overrides)
        self._instance_overrides_dirty = False

    def _sync_serialized_instance_overrides(self) -> None:
        if not self.__dict__.get("_instance_overrides_dirty", True):
            return
        if not hasattr(self, "_parameter_overrides"):
            self._ensure_runtime_state()
            return
        parameter_raw = str(
            get_raw_field_value(self, "_parameter_overrides_json") or "{}"
        )
        if parameter_raw != self._serialized_parameter_overrides_cache:
            previous = self._parameter_overrides
            previous_serialized = self._serialized_parameter_overrides_cache
            self._serialized_parameter_overrides_cache = parameter_raw
            self._parameter_overrides = self._decode_parameter_overrides()
            if self._has_runtime():
                metadata = self._particle_metadata
                resource_ids = {
                    parameter.stable_id
                    for parameter in getattr(metadata, "parameters", ())
                    if parameter.exposed
                    and parameter.value_type.value_type
                    in {ValueType.TEXTURE2D, ValueType.MESH}
                }
                resource_changed = any(
                    previous.get(stable_id) != self._parameter_overrides.get(stable_id)
                    for stable_id in resource_ids
                )
                if resource_changed:
                    self._load_saved_artifact(force=True)
                else:
                    missing = object()
                    changed_ids = tuple(
                        parameter.stable_id
                        for parameter in getattr(metadata, "parameters", ())
                        if parameter.stable_id not in resource_ids
                        and previous.get(parameter.stable_id, missing)
                        != self._parameter_overrides.get(parameter.stable_id, missing)
                    )
                    try:
                        self._upload_parameter_overrides(changed_ids)
                    except Exception:
                        self._parameter_overrides = previous
                        self._serialized_parameter_overrides_cache = previous_serialized
                        raise
                    if changed_ids:
                        self._refresh_parameter_material_bindings()
        emitter_raw = str(
            get_raw_field_value(self, "_emitter_overrides_json") or "{}"
        )
        if emitter_raw != self._serialized_emitter_overrides_cache:
            self._serialized_emitter_overrides_cache = emitter_raw
            self._emitter_overrides = self._decode_emitter_overrides()
            if not self._has_unpublished_candidate():
                self._published_emitter_overrides = copy.deepcopy(self._emitter_overrides)
            for emitter_index in getattr(self, "_gpu_emitter_indices", ()):
                self._apply_emitter_instance_options(emitter_index)
        self._instance_overrides_dirty = False

    def _emitter_instance_options(self, stable_id: str, *, overrides=None) -> dict[str, bool]:
        values = getattr(self, "_emitter_overrides", {}) if overrides is None else overrides
        options = values.get(str(stable_id), {})
        return {
            "enabled": bool(options.get("enabled", True)),
            "play_on_start": bool(options.get("play_on_start", True)),
        }

    def _apply_emitter_instance_options(self, emitter_index: int) -> None:
        # Enabled is consumed with playback state when the next frame request
        # is built. No second user-facing Active state exists.
        return

    def _reconciled_parameter_overrides(self, parameters) -> dict:
        # This is called only for a decoded artifact. An empty schema is known
        # to have no parameters; it is distinct from not having loaded a graph.
        by_id = {
            parameter.stable_id: parameter
            for parameter in parameters
            if parameter.exposed
        }
        reconciled = {}
        # Resource setters prepare a new binding before serializing their
        # proposed value. A directly restored document instead invalidates the
        # decoded cache; read that document without changing published state.
        overrides = self._parameter_overrides
        if str(get_raw_field_value(self, "_parameter_overrides_json") or "{}") != self._serialized_parameter_overrides_cache:
            overrides = self._decode_parameter_overrides()
        for stable_id, value in overrides.items():
            parameter = by_id.get(stable_id)
            if parameter is None:
                continue
            try:
                reconciled[stable_id] = self._normalize_parameter_value(
                    parameter, value
                )
            except (TypeError, ValueError):
                continue
        return reconciled

    def _reconciled_emitter_overrides(self, emitters) -> dict:
        valid_ids = {str(emitter.stable_id) for emitter in emitters}
        overrides = self._emitter_overrides
        if str(get_raw_field_value(self, "_emitter_overrides_json") or "{}") != self._serialized_emitter_overrides_cache:
            overrides = self._decode_emitter_overrides()
        reconciled = {
            stable_id: options
            for stable_id, options in overrides.items()
            if stable_id in valid_ids
        }
        return reconciled

    def _find_exposed_parameter(self, name: str, *, compile_if_needed: bool):
        if type(name) is not str or not name:
            return None
        metadata = self._authoring_metadata()
        if metadata is None and compile_if_needed:
            self._ensure_runtime_state()
            self._load_saved_artifact(force=True)
            metadata = self._authoring_metadata()
        parameters = getattr(metadata, "parameters", ())
        for parameter in parameters:
            if parameter.exposed and parameter.stable_id == name:
                return parameter
        for parameter in parameters:
            if parameter.exposed and parameter.name == name:
                return parameter
        return None

    def _require_exposed_parameter(self, name: str):
        parameter = self._find_exposed_parameter(name, compile_if_needed=True)
        if parameter is None:
            raise KeyError(f"ParticleGraph has no exposed parameter {name!r}")
        return parameter

    @staticmethod
    def _normalize_parameter_value(parameter, value):
        kind = parameter.value_type.value_type
        if kind is ValueType.CURVE:
            try:
                curve = (
                    value
                    if isinstance(value, AnimationCurve)
                    else AnimationCurve.from_dict(value)
                )
            except (TypeError, ValueError) as exc:
                raise TypeError(
                    f"particle parameter {parameter.name!r} requires a Curve"
                ) from exc
            return curve.to_dict()
        if kind is ValueType.GRADIENT:
            try:
                gradient = (
                    value
                    if isinstance(value, Gradient)
                    else Gradient.from_dict(value)
                )
            except (TypeError, ValueError) as exc:
                raise TypeError(
                    f"particle parameter {parameter.name!r} requires a Gradient"
                ) from exc
            return gradient.to_dict()
        if kind is ValueType.MESH:
            return _normalize_mesh_source_value(value, parameter.name)
        if kind is ValueType.TEXTURE2D:
            if isinstance(value, AssetReference):
                reference = value
            elif type(value) is dict:
                reference = AssetReference.from_dict(value)
            else:
                raise TypeError(
                    f"particle parameter {parameter.name!r} requires an asset reference"
                )
            return reference.to_dict()
        if kind is ValueType.BOOL:
            if type(value) is not bool:
                raise TypeError(f"particle parameter {parameter.name!r} requires a bool")
            return value
        if kind in {ValueType.I32, ValueType.U32}:
            if type(value) is not int:
                raise TypeError(f"particle parameter {parameter.name!r} requires an integer")
            if kind is ValueType.U32 and value < 0:
                raise ValueError(f"particle parameter {parameter.name!r} cannot be negative")
            return int(value)
        dimension = {
            ValueType.F32: 1,
            ValueType.VEC2: 2,
            ValueType.VEC3: 3,
            ValueType.VEC4: 4,
            ValueType.COLOR: 4,
        }.get(kind)
        values = [value] if dimension == 1 else value
        if (
            dimension is None
            or not isinstance(values, (list, tuple))
            or len(values) != dimension
            or any(type(item) not in {int, float} for item in values)
        ):
            raise TypeError(f"particle parameter {parameter.name!r} has an invalid value")
        normalized = [float(item) for item in values]
        if not all(math.isfinite(item) for item in normalized):
            raise ValueError(f"particle parameter {parameter.name!r} must be finite")
        return normalized[0] if dimension == 1 else normalized

    def _set_typed_parameter(self, name: str, value, expected: ValueType) -> None:
        parameter = self._require_exposed_parameter(name)
        if parameter.value_type.value_type is not expected:
            raise TypeError(
                f"particle parameter {parameter.name!r} is {parameter.value_type.value_type.value}, "
                f"not {expected.value}"
            )
        self.set_parameter(parameter.stable_id, value)

    def _get_typed_parameter(self, name: str, expected: ValueType, default):
        parameter = self._find_exposed_parameter(name, compile_if_needed=True)
        if parameter is None:
            return default
        if parameter.value_type.value_type is not expected:
            raise TypeError(
                f"particle parameter {parameter.name!r} is {parameter.value_type.value_type.value}, "
                f"not {expected.value}"
            )
        return self._parameter_overrides.get(parameter.stable_id, parameter.default)

    def _upload_parameter_overrides(self, parameter_ids: tuple[str, ...]) -> None:
        if self._has_unpublished_candidate():
            return
        kernel = self._particle_kernel
        if kernel is None or not self._has_runtime() or not parameter_ids:
            return
        updates = pack_gpu_particle_parameter_updates(
            kernel.parameters, self._parameter_overrides, parameter_ids,
        )
        native = self._native_engine()
        if native is None or not hasattr(native, "_update_gpu_particle_parameters"):
            raise RuntimeError("GPU particle parameter updates require the native particle runtime")
        error = native._update_gpu_particle_parameters(self._batch_id, updates)
        if error:
            raise RuntimeError(error)

    def _refresh_parameter_material_bindings(self) -> None:
        if not self._has_runtime() or self._has_unpublished_candidate():
            return
        metadata = self._particle_metadata
        for emitter in metadata.emitters:
            for output in emitter.outputs:
                self._gpu_material_binding(output, emitter.stable_id, metadata.parameters)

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
