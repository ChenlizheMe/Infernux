"""ParticleSystem GPU graph preparation, per-frame update and bounds requests.

Mixed into :class:`infernux.components.particle_system.ParticleSystem`; methods use its state."""

from __future__ import annotations

import copy
import json
import math
from typing import NamedTuple

from infernux.core.shader import Shader
from infernux.particle import (
    GpuParticleEmitterController,
    ParticleArtifactRegistry,
    ParticleRuntimeCompatibility,
    build_gpu_particle_migration,
    pack_gpu_particle_parameters,
)
from .fields import get_raw_field_value
from ._particle_publication import _GpuParticlePublication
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


class _EmitterSnapshot(NamedTuple):
    values: list[float]
    matrix: object
    layer_mask: int
    position: tuple[float, float, float]


class _ParticleGpuGraphMixin:
    """Prepare, publish and advance the GPU particle graph."""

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
            emitter_ir = kernel.emitters[index]
            rendering_writes_spawn = any(
                inst.opcode in {"store_parameter", "burst_enqueue", "emitter_set_playing"}
                for inst in emitter_ir.rendering.instructions
            )
            fused_writes_spawn = rendering_writes_spawn or any(
                inst.opcode in {"store_parameter", "burst_enqueue", "emitter_set_playing"}
                for inst in emitter_ir.update.instructions
            )
            export_reads_only_spawn_domain = (
                not fused_writes_spawn
                if source_update_render_fusion.get("eligible")
                else not rendering_writes_spawn
            )
            programs.append(
                {
                    "id": emitter_id,
                    "graph_instance_id": self._batch_id,
                    "graph_emitter_index": index,
                    "owner_object_id": int(self.game_object.id),
                    "owner_layer_mask": 1 << int(self.game_object.layer),
                    "artifact_revision": artifact.revision,
                    "stable_id": emitter.stable_id,
                    "capacity": emitter.settings.capacity,
                    "state_stride": source_emitter["state_stride"],
                    "event_type_count": source_emitter["event_type_count"],
                    "collision_enabled": source_emitter["collision_enabled"],
                    "update_render_fusion": dict(source_update_render_fusion),
                    "export_reads_only_spawn_domain": export_reads_only_spawn_domain,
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
            for index, (_emitter, controller, preserved) in enumerate(zip(metadata.emitters, controllers, preserve_states)):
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
        metadata = self._particle_metadata
        if metadata is None:
            return
        if (
            not self._playing
            and not self._gpu_update_dirty
            and self._graph_simulation_time_ticks == 0
            and not self._pending_seek_seconds
            and all(getattr(c, "simulation_step", 0) == 0 for c in self._gpu_controllers)
        ):
            return
        # The native getter returns a fresh column-major list of 16 floats.
        # Compare before boxing it as a NumPy matrix, once for the whole graph.
        owner = self.game_object
        layer_mask = 1 << int(owner.layer)
        values = owner.transform.local_to_world_matrix()
        snapshot = self._emitter_to_world_cache
        if snapshot is None or values != snapshot.values:
            np = _particle_numpy()
            matrix = tuple(values) if np is None else np.asarray(values, dtype=np.float32).reshape((4, 4), order="F")
            self._gpu_transform_buffers.clear()
            snapshot = self._emitter_to_world_cache = _EmitterSnapshot(values, matrix, layer_mask, tuple(values[12:15]))
            self._gpu_update_dirty = True
        elif layer_mask != snapshot.layer_mask:
            snapshot = self._emitter_to_world_cache = snapshot._replace(layer_mask=layer_mask)
            self._gpu_update_dirty = True
        # A moved paused emitter still needs a draw. Keep it dirty until
        # batch acceptance, even when the GPU is busy on the first submit.
        if not self._playing and not self._gpu_update_dirty:
            return
        native = self._native_engine()
        if native is None:
            return

        frame_items = []
        emitter_to_world, emitter_position = snapshot.matrix, snapshot.position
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
        graph_running = bool(self._playing)
        executing_any = graph_running and any(
            controller.is_playing and self._emitter_is_enabled(emitter_index)
            for emitter_index, controller in zip(
                self._gpu_emitter_indices, self._gpu_controllers
            )
        )
        graph_ticks = int(self._graph_simulation_time_ticks)
        startup_prewarm_seconds = 0.0
        if (graph_running and graph_ticks == 0 and self._prewarm_pending_emitters
                and get_raw_field_value(self, "prewarm")):
            startup_prewarm_seconds = max((
                float(emitter.settings.start_delay) + float(emitter.settings.duration)
                for emitter in metadata.emitters
                if str(emitter.stable_id) in self._prewarm_pending_emitters and emitter.settings.loop
            ), default=0.0)
        graph_prewarm = startup_prewarm_seconds > 0.0
        replay_end_ticks = round(startup_prewarm_seconds * 1_000_000_000.0) if graph_prewarm else graph_ticks
        if self._pending_seek_seconds:
            for emitter in metadata.emitters:
                seconds = self._pending_seek_seconds.get(str(emitter.stable_id))
                if seconds is not None:
                    replay_end_ticks = max(replay_end_ticks, round(float(seconds) * 1_000_000_000.0))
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
                emitter.settings.simulation_space.value == "local", emitter_to_world
            )
            frame_items.append(
                {
                    "emitter_id": emitter_id,
                    "preroll_steps": preroll_steps,
                    "owner_layer_mask": layer_mask,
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
