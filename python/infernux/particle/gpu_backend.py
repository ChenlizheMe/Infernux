"""AOT lowering from portable particle Kernel IR to portable Slang compute programs."""

from __future__ import annotations

from dataclasses import dataclass, field
from array import array
import base64
import hashlib
import math
import re
import struct
from typing import Any, Mapping
import zlib

from infernux.components.value_document import is_component_ref_document
from infernux.graph.types import AssetReference, CoordinateSpace, TypeRef, ValueType
from infernux.graph.ramp import (
    CURVE_WRAP_MODES,
    GRADIENT_MODES,
    MAX_RAMP_KEYS,
    AnimationCurve,
    Gradient,
)

from ._gpu_contact_shader import _contact_prepare_main, _contact_solve_main
from ._gpu_continuation_shader import _continuation_bindings_slang, _continuation_classify_slang, _continuation_prepare_slang
from ._gpu_shader_prelude import (
    GpuParticleCompileError,
    _shader_prelude,
    _slang_type,
    _storage_type,
    _texture_resource_handle,
)
from .data_interface import MeshResourceBinding, SdfVolume, VectorField
from .hir import ParticleStage
from .kernel_ir import (
    KernelParameter,
    KernelCompileError,
    KernelInstruction,
    ParticleEmitterKernelIR,
    ParticleKernelFunction,
    ParticleKernelProgram,
    _event_payload_state_id,
    _event_state_prefix,
)
from .kernel_semantics import KernelStage


_SLANG_TARGET_CACHE: dict[tuple[str, str], str] = {}
PARTICLE_SPIRV_TARGET = "vulkan1.2-spirv1.5"
PARTICLE_WGSL_TARGET = "wgsl"
_CURVE_MIN_SPAN = array("f", (0.0001,))[0]


def _update_render_fusion_capability(
    emitter: ParticleEmitterKernelIR,
) -> dict[str, Any]:
    return emitter.update_render_fusion_capability()




@dataclass(frozen=True)
class GpuParticleContinuationSource:
    record_stride: int
    lane_count: int
    join_count: int
    prepare: str
    classify: str
    dispatch: str

    def __post_init__(self) -> None:
        if (
            type(self.record_stride) is not int
            or self.record_stride < 64
            or self.record_stride % 16
            or type(self.lane_count) is not int
            or self.lane_count <= 0
            or type(self.join_count) is not int
            or self.join_count < 0
            or not all(
                type(source) is str and source
                for source in (self.prepare, self.classify, self.dispatch)
            )
        ):
            raise GpuParticleCompileError("GPU continuation source is invalid")

    def stages(self) -> dict[str, str]:
        return {
            "prepare": self.prepare,
            "classify": self.classify,
            "dispatch": self.dispatch,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_stride": self.record_stride,
            "lane_count": self.lane_count,
            "join_count": self.join_count,
            "stages": self.stages(),
        }


@dataclass(frozen=True)
class GpuParticleEmitterSource:
    stable_id: str
    kernel_hash: str
    attribute_fields: tuple[tuple[str, str, str, int, int], ...]
    state_stride: int
    event_type_count: int
    collision_enabled: bool
    bootstrap: str
    init: str
    update: str
    contact_prepare: str
    contact_solve: str
    contact_dispatch: str
    render_reset: str
    rendering: str
    update_rendering_fused: str
    update_render_fusion: dict[str, Any]
    continuation: GpuParticleContinuationSource | None
    data_interfaces: tuple[dict[str, Any], ...] = ()
    data_interface_layout: dict[str, Any] = field(default_factory=dict)

    def stages(self) -> dict[str, str]:
        stages = {
            "bootstrap": self.bootstrap,
            "init": self.init,
            "update": self.update,
            "contact_prepare": self.contact_prepare,
            "contact_solve": self.contact_solve,
            "contact_dispatch": self.contact_dispatch,
            "render_reset": self.render_reset,
            "rendering": self.rendering,
        }
        if self.update_render_fusion.get("fused_stage") == "update_rendering_fused":
            stages["update_rendering_fused"] = self.update_rendering_fused
        return stages

    def to_dict(self) -> dict[str, Any]:
        return {
            "stable_id": self.stable_id,
            "kernel_hash": self.kernel_hash,
            "attribute_fields": [
                {
                    "stable_id": stable_id,
                    "field": field,
                    "storage_type": storage_type,
                    "offset": offset,
                    "byte_size": byte_size,
                }
                for stable_id, field, storage_type, offset, byte_size in self.attribute_fields
            ],
            "state_stride": self.state_stride,
            "event_type_count": self.event_type_count,
            "collision_enabled": self.collision_enabled,
            "update_render_fusion": dict(self.update_render_fusion),
            "data_interfaces": [dict(value) for value in self.data_interfaces],
            "data_interface_layout": dict(self.data_interface_layout),
            "continuation": (
                self.continuation.to_dict() if self.continuation is not None else None
            ),
            "stages": self.stages(),
        }


@dataclass(frozen=True)
class GpuParticleProgramSource:
    kernel_hash: str
    parameters: tuple[KernelParameter, ...]
    emitters: tuple[GpuParticleEmitterSource, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "$schema": "infernux.particle_gpu_slang",
            "kernel_hash": self.kernel_hash,
            "parameters": [parameter.to_dict() for parameter in self.parameters],
            "emitters": [emitter.to_dict() for emitter in self.emitters],
        }


class GpuParticleLowerer:
    """Lower typed particle programs directly to portable Slang compute sources."""

    def lower(self, program: ParticleKernelProgram) -> GpuParticleProgramSource:
        if not isinstance(program, ParticleKernelProgram):
            raise TypeError("GPU particle lowering requires ParticleKernelProgram")
        return GpuParticleProgramSource(
            program.kernel_hash,
            program.parameters,
            tuple(
                self._lower_emitter(
                    program.kernel_hash,
                    emitter,
                    program.events,
                    program.parameters,
                    emitter_index,
                )
                for emitter_index, emitter in enumerate(program.emitters)
            ),
        )

    def _lower_emitter(
        self,
        kernel_hash: str,
        emitter: ParticleEmitterKernelIR,
        events,
        parameters: tuple[KernelParameter, ...],
        emitter_index: int,
    ) -> GpuParticleEmitterSource:
        fields = _attribute_fields(emitter)
        collision_enabled = any(
            instruction.opcode == "collide_scene"
            for instruction in emitter.update.instructions
        )
        attribute_layout, state_stride = _state_attribute_layout(fields)
        event_type_count = len(events.event_types)
        parameter_slots, _parameter_slot_count = _parameter_slot_layout(parameters)
        data_interface_layout = _data_interface_layout(
            emitter,
            parameters,
            parameter_slots,
        )
        prelude = _shader_prelude(
            fields,
            emitter.random_seed,
            data_interface_layout,
            parameter_slots,
            emitter_index,
        )
        update_prelude = _shader_prelude(
            fields,
            emitter.random_seed,
            data_interface_layout,
            parameter_slots,
            emitter_index,
            contact_enabled=collision_enabled,
        )
        continuation_lane_indices = {
            stable_id: index
            for index, stable_id in enumerate(
                sorted({item.lane_stable_id for item in emitter.suspensions})
            )
        }
        continuation_join_indices = {
            (flow.lifecycle_stage, flow.flow_id, join.source_node_uid): index
            for index, (flow, join) in enumerate(
                (flow, join) for flow in emitter.flows for join in flow.joins
            )
        }
        init_flows = tuple(
            flow for flow in emitter.flows if flow.kernel_stage is KernelStage.INIT
        )
        update_flows = tuple(
            flow for flow in emitter.flows if flow.kernel_stage is KernelStage.UPDATE
        )
        contact_flows = tuple(
            flow for flow in emitter.flows if flow.kernel_stage is KernelStage.CONTACT
        )
        rendering_flows = tuple(
            flow for flow in emitter.flows if flow.kernel_stage is KernelStage.RENDERING
        )
        bootstrap = prelude + _bootstrap_main(event_type_count)
        init_body, _ = _StageCompiler(
            emitter,
            fields,
            data_interface_layout,
            events,
            emitter_index,
            parameter_slots=parameter_slots,
            continuation_lane_indices=continuation_lane_indices,
            continuation_join_indices=continuation_join_indices,
        ).compile(emitter.init, init_flows)
        update_render_fusion = _update_render_fusion_capability(emitter)
        update_body, _ = _StageCompiler(
            emitter,
            fields,
            data_interface_layout,
            events,
            emitter_index,
            parameter_slots=parameter_slots,
            continuation_lane_indices=continuation_lane_indices,
            continuation_join_indices=continuation_join_indices,
            flow_entry_guards={
                (ParticleStage.UPDATE, ""): (
                    "state.update_resume_step != pc.simulation_step"
                ),
            },
        ).compile(emitter.update, update_flows)
        contact_body, _ = _StageCompiler(
            emitter,
            fields,
            data_interface_layout,
            events,
            emitter_index,
            parameter_slots=parameter_slots,
            continuation_lane_indices=continuation_lane_indices,
            continuation_join_indices=continuation_join_indices,
            flow_entry_guards={
                (ParticleStage.COLLISION_ENTER, ""): "inx_contact_lifecycle == 0u",
                (ParticleStage.COLLISION_STAY, ""): "inx_contact_lifecycle == 1u",
                (ParticleStage.COLLISION_EXIT, ""): "inx_contact_lifecycle == 2u",
            },
            force_flow_aware=bool(contact_flows),
        ).compile(emitter.contact, contact_flows)
        rendering_body, exports = _StageCompiler(
            emitter,
            fields,
            data_interface_layout,
            events,
            emitter_index,
            parameter_slots=parameter_slots,
            continuation_lane_indices=continuation_lane_indices,
            continuation_join_indices=continuation_join_indices,
            entry_guard="state.rendering_resume_step != pc.simulation_step",
        ).compile(emitter.rendering, rendering_flows)
        required = {
            "builtin.position",
            "builtin.size",
            "builtin.color",
            "builtin.rotation",
        }
        if not required.issubset(exports):
            missing = ", ".join(sorted(required - set(exports)))
            raise GpuParticleCompileError(
                f"particle rendering stage does not export {missing}"
            )
        continuation = _continuation_source(
            emitter,
            fields,
            data_interface_layout,
            events,
            emitter_index,
            parameter_slots,
            continuation_lane_indices,
            continuation_join_indices,
        )
        continuation_bindings = (
            _continuation_bindings_slang(5) if continuation is not None else ""
        )
        update_state_write = _function_has_state_effect(emitter.update)
        update_rendering_fused = ""
        if update_render_fusion["eligible"]:
            fused_update_body, _ = _StageCompiler(
                emitter,
                fields,
                data_interface_layout,
                events,
                emitter_index,
                parameter_slots=parameter_slots,
                continuation_lane_indices=continuation_lane_indices,
                continuation_join_indices=continuation_join_indices,
                symbol_prefix="update_",
            ).compile(emitter.update, update_flows)
            fused_rendering_body, fused_exports = _StageCompiler(
                emitter,
                fields,
                data_interface_layout,
                events,
                emitter_index,
                parameter_slots=parameter_slots,
                continuation_lane_indices=continuation_lane_indices,
                continuation_join_indices=continuation_join_indices,
                symbol_prefix="render_",
            ).compile(emitter.rendering, rendering_flows)
            update_rendering_fused = prelude + _update_rendering_fused_main(
                fused_update_body,
                fused_rendering_body,
                emitter,
                fields,
                fused_exports,
                update_state_write=update_state_write,
            )
        contact_continuation_bindings = (
            _continuation_bindings_slang(5, contact_context=True)
            if continuation is not None
            else ""
        )
        contact_prepare = (
            update_prelude + _contact_prepare_main()
            if collision_enabled
            else prelude + _empty_compute_main()
        )
        contact_solve = (
            update_prelude + _contact_solve_main()
            if collision_enabled
            else prelude + _empty_compute_main()
        )
        contact_dispatch = (
            update_prelude
            + contact_continuation_bindings
            + _contact_dispatch_main(
                contact_body, emitter, fields, has_continuation=continuation is not None
            )
            if collision_enabled
            else prelude + _empty_compute_main()
        )
        return GpuParticleEmitterSource(
            emitter.stable_id,
            kernel_hash,
            tuple(
                (stable_id, field, _storage_type(value_type), offset, byte_size)
                for stable_id, value_type, field, offset, byte_size in attribute_layout
            ),
            state_stride,
            event_type_count,
            collision_enabled,
            bootstrap,
            prelude + continuation_bindings + _init_main(init_body, emitter, fields),
            update_prelude
            + continuation_bindings
            + _update_main(update_body, emitter, fields),
            contact_prepare,
            contact_solve,
            contact_dispatch,
            prelude + _render_reset_main(),
            prelude + continuation_bindings + _rendering_main(rendering_body, exports),
            update_rendering_fused,
            update_render_fusion,
            continuation,
            tuple(interface.to_dict() for interface in emitter.data_interfaces),
            data_interface_layout,
        )


def _compile_cached_programs(
    native,
    sources: Mapping[str, str],
    label: str,
    target: str,
) -> dict[str, str]:
    result = {}
    for stage, source in sources.items():
        key = (target, source)
        encoded = _SLANG_TARGET_CACHE.get(key)
        if encoded is None:
            compiled = native._compile_shader_program(
                source,
                f"<{label}:{stage}>",
                f"particle_{stage.replace('.', '_')}",
                targets=[target], root_constants=True, archive_targets=True,
            )
            archive = compiled["targets"][0]["archive"]
            encoded = base64.b64encode(zlib.compress(archive, 9)).decode("ascii")
            _SLANG_TARGET_CACHE[key] = encoded
        result[stage] = encoded
    return result




def compile_gpu_particle_spirv(program: GpuParticleProgramSource) -> dict[str, Any]:
    """Compile simulation kernels; the native renderer owns shared geometry."""
    return _compile_gpu_particle_target(
        program.to_dict(), list(pack_gpu_particle_parameters(program.parameters)), target="spirv"
    )


def _compile_gpu_particle_target(
    program: Mapping[str, Any], parameter_words: list[int], *, target: str
) -> dict[str, Any]:
    from infernux.lib import _Infernux as native

    emitters = []
    for emitter in program["emitters"]:
        sources = dict(emitter["stages"])
        if target == PARTICLE_WGSL_TARGET:
            # The Web runtime dispatches update and render export separately.
            sources.pop("update_rendering_fused", None)
        continuation_source = emitter["continuation"]
        if continuation_source is not None:
            sources.update(
                {
                    f"continuation.{stage}": source
                    for stage, source in continuation_source["stages"].items()
                }
            )
        binaries = _compile_cached_programs(
            native, sources, f"particle:{emitter['stable_id']}", target
        )
        continuation = None
        if continuation_source is not None:
            continuation = {
                **continuation_source,
                "stages": {
                    stage: binaries[f"continuation.{stage}"]
                    for stage in continuation_source["stages"]
                },
            }
        emitters.append(
            {
                "stable_id": emitter["stable_id"],
                "collision_enabled": emitter["collision_enabled"],
                "update_render_fusion": dict(emitter["update_render_fusion"]),
                "stages": {
                    stage: value
                    for stage, value in binaries.items()
                    if not stage.startswith("continuation.")
                },
                "continuation": continuation,
            }
        )
    return {
        "$schema": "infernux.particle_slang_targets",
        "target": PARTICLE_SPIRV_TARGET if target == "spirv" else PARTICLE_WGSL_TARGET,
        "kernel_hash": program["kernel_hash"],
        "parameters": program["parameters"],
        "parameter_words": parameter_words,
        "emitters": emitters,
    }


def validate_gpu_particle_spirv(
    value: Any, program: GpuParticleProgramSource
) -> dict[str, Any]:
    """Strictly validate a persisted GPU binary payload without recompiling it."""
    expected_top = {
        "$schema",
        "target",
        "kernel_hash",
        "parameters",
        "parameter_words",
        "emitters",
    }
    if type(value) is not dict or set(value) != expected_top:
        raise GpuParticleCompileError("particle GPU SPIR-V payload is invalid")
    if (
        value["$schema"] != "infernux.particle_slang_targets"
        or value["target"] != PARTICLE_SPIRV_TARGET
        or value["kernel_hash"] != program.kernel_hash
        or value["parameters"]
        != [parameter.to_dict() for parameter in program.parameters]
        or value["parameter_words"]
        != list(pack_gpu_particle_parameters(program.parameters))
        or type(value["emitters"]) is not list
        or len(value["emitters"]) != len(program.emitters)
    ):
        raise GpuParticleCompileError("particle GPU SPIR-V header is incompatible")
    for encoded, source in zip(value["emitters"], program.emitters):
        if type(encoded) is not dict or set(encoded) != {
            "stable_id",
            "collision_enabled",
            "update_render_fusion",
            "stages",
            "continuation",
        }:
            raise GpuParticleCompileError(
                "particle GPU emitter binary entry is invalid"
            )
        stages = encoded["stages"]
        if (
            encoded["stable_id"] != source.stable_id
            or type(encoded["collision_enabled"]) is not bool
            or encoded["collision_enabled"] != source.collision_enabled
            or type(stages) is not dict
        ):
            raise GpuParticleCompileError(
                "particle GPU emitter binary identity is invalid"
            )
        if encoded["update_render_fusion"] != source.update_render_fusion:
            raise GpuParticleCompileError(
                "particle GPU emitter fusion metadata is incompatible"
            )
        if set(stages) != set(source.stages()):
            raise GpuParticleCompileError(
                "particle GPU emitter binary stages are incomplete"
            )
        if any(type(archive) is not str for archive in stages.values()):
            raise GpuParticleCompileError("particle GPU stage archives are invalid")
        continuation = encoded["continuation"]
        if source.continuation is None:
            if continuation is not None:
                raise GpuParticleCompileError(
                    "particle GPU emitter unexpectedly contains continuation binaries"
                )
        else:
            if type(continuation) is not dict or set(continuation) != {
                "record_stride",
                "lane_count",
                "join_count",
                "stages",
            }:
                raise GpuParticleCompileError(
                    "particle GPU continuation binary entry is invalid"
                )
            if (
                continuation["record_stride"] != source.continuation.record_stride
                or continuation["lane_count"] != source.continuation.lane_count
                or continuation["join_count"] != source.continuation.join_count
                or type(continuation["stages"]) is not dict
                or set(continuation["stages"]) != set(source.continuation.stages())
            ):
                raise GpuParticleCompileError(
                    "particle GPU continuation binary metadata is incompatible"
                )
            if any(type(archive) is not str for archive in continuation["stages"].values()):
                raise GpuParticleCompileError("particle GPU continuation archives are invalid")
    return value


def decode_gpu_particle_target(value: Any, emitter_index: int) -> dict[str, Any]:
    """Decompress the Slang target archives for one emitter."""
    if type(emitter_index) is not int or emitter_index < 0:
        raise GpuParticleCompileError("particle GPU emitter index is invalid")
    emitters = value.get("emitters") if type(value) is dict else None
    parameters = value.get("parameters") if type(value) is dict else None
    parameter_words = value.get("parameter_words") if type(value) is dict else None
    if (
        type(emitters) is not list
        or emitter_index >= len(emitters)
        or type(emitters[emitter_index]) is not dict
        or type(emitters[emitter_index].get("update_render_fusion")) is not dict
        or type(emitters[emitter_index].get("stages")) is not dict
        or type(parameters) is not list
        or type(parameter_words) is not list
        or any(
            type(word) is not int or not 0 <= word <= 0xFFFFFFFF
            for word in parameter_words
        )
    ):
        raise GpuParticleCompileError("particle GPU emitter payload is invalid")

    def decode(encoded: str, stage: str) -> bytes:
        try:
            return zlib.decompress(base64.b64decode(encoded, validate=True))
        except (TypeError, ValueError, zlib.error) as exc:
            raise GpuParticleCompileError(f"particle GPU stage archive {stage!r} is corrupt") from exc

    emitter = emitters[emitter_index]
    continuation = emitter.get("continuation")
    if continuation is not None and (
        type(continuation) is not dict
        or set(continuation)
        != {
            "record_stride",
            "lane_count",
            "join_count",
            "stages",
        }
        or type(continuation["stages"]) is not dict
    ):
        raise GpuParticleCompileError("particle GPU continuation payload is invalid")
    return {
        "stable_id": emitter.get("stable_id", ""),
        "collision_enabled": emitter.get("collision_enabled"),
        "update_render_fusion": emitter.get("update_render_fusion"),
        "parameters": parameters,
        "parameter_words": parameter_words,
        "continuation": (
            {
                "record_stride": continuation["record_stride"],
                "lane_count": continuation["lane_count"],
                "join_count": continuation["join_count"],
                "stages": {
                    stage: decode(descriptor, f"continuation.{stage}")
                    for stage, descriptor in continuation["stages"].items()
                },
            }
            if continuation is not None
            else None
        ),
        "stages": {
            stage: decode(descriptor, stage)
            for stage, descriptor in emitter["stages"].items()
        },

    }


class _StageCompiler:
    def __init__(
        self,
        emitter: ParticleEmitterKernelIR,
        fields: tuple[tuple[str, TypeRef, str], ...],
        data_interface_layout: dict[str, Any],
        events,
        emitter_index: int,
        *,
        parameter_slots: Mapping[str, tuple[int, TypeRef]] | None = None,
        continuation_lane_indices: Mapping[str, int] | None = None,
        continuation_join_indices: (
            Mapping[tuple[ParticleStage, str, str], int] | None
        ) = None,
        existing_continuation_lane: int | None = None,
        entry_guard: str = "true",
        flow_entry_guards: Mapping[tuple[ParticleStage, str], str] | None = None,
        force_flow_aware: bool = False,
        symbol_prefix: str = "",
    ) -> None:
        self._emitter = emitter
        self._fields = {
            stable_id: (value_type, field) for stable_id, value_type, field in fields
        }
        self._values: dict[str, str] = {}
        self._exports: dict[str, str] = {}
        self._lines: list[str] = []
        self._events = events
        self._emitter_index = int(emitter_index)
        self._parameter_slots = dict(parameter_slots or {})
        self._continuation_lane_indices = dict(continuation_lane_indices or {})
        self._continuation_join_indices = dict(continuation_join_indices or {})
        self._existing_continuation_lane = existing_continuation_lane
        self._entry_guard = str(entry_guard)
        self._flow_entry_guards = dict(flow_entry_guards or {})
        self._force_flow_aware = bool(force_flow_aware)
        self._symbol_prefix = str(symbol_prefix)
        self._active_lane_var: str | None = None
        self._suspension_join_contexts: dict[str, tuple[int, int]] = {}
        self._volume_interfaces = {
            interface["stable_id"]: interface["interface_index"]
            for interface in data_interface_layout.get("volume_interfaces", ())
        }
        self._mesh_interfaces = {
            interface["stable_id"]: interface["interface_index"]
            for interface in data_interface_layout.get("mesh_interfaces", ())
        }
        self._texture_parameters = {
            parameter["stable_id"]: parameter
            for parameter in data_interface_layout.get("texture2d_parameters", ())
        }

    def compile(
        self,
        function: ParticleKernelFunction,
        flows=(),
    ) -> tuple[str, dict[str, str]]:
        if self._force_flow_aware or (
            self._continuation_lane_indices
            and any(
                instruction.opcode
                in {
                    "suspend_frames",
                    "suspend_seconds",
                    "until_frames",
                    "until_seconds",
                }
                for instruction in function.instructions
            )
        ):
            self._compile_flow_aware(function, tuple(flows))
        else:
            for instruction in function.instructions:
                self._compile_instruction(instruction)
        return (
            "\n".join(f"    {line}" for line in self._lines),
            dict(self._exports),
        )

    def _compile_flow_aware(self, function: ParticleKernelFunction, flows) -> None:
        if not flows:
            raise GpuParticleCompileError(
                "GPU Wait lowering requires lifecycle flow metadata"
            )
        entries = []
        lane_names: dict[tuple[int, int], str] = {}
        joins = {}
        runtime_joins = {}
        lane_arrivals: dict[tuple[int, int], list[tuple[int, int]]] = {}
        lane_waits: dict[tuple[int, int], set[int]] = {}

        def is_descendant(flow, lane_index: int, ancestor_index: int) -> bool:
            current = lane_index
            while current >= 0:
                if current == ancestor_index:
                    return True
                current = flow.lanes[current].parent_index
            return False

        for flow_index, flow in enumerate(flows):
            prefix = re.sub(r"[^a-zA-Z0-9_]", "_", flow.lifecycle_stage.value)
            for lane in flow.lanes:
                lane_names[(flow_index, lane.index)] = (
                    f"{self._symbol_prefix}inx_lane_{prefix}_{flow_index}_{lane.index}_active"
                )
            joins.update(
                {(flow_index, join.output_lane_index): join for join in flow.joins}
            )
            block_order = {
                block.source_node_uid: order for order, block in enumerate(flow.blocks)
            }
            join_order = {
                join.source_node_uid: block_order[join.source_node_uid]
                for join in flow.joins
            }
            flow_suspensions = tuple(
                item
                for item in self._emitter.suspensions
                if item.lifecycle_stage is flow.lifecycle_stage
                and item.flow_id == flow.flow_id
            )
            for suspension in flow_suspensions:
                lane_waits.setdefault((flow_index, suspension.lane_index), set()).add(
                    self._continuation_lane_indices[suspension.lane_stable_id]
                )
            for join in flow.joins:
                if len(join.input_lane_indices) > 32:
                    raise GpuParticleCompileError(
                        "GPU Join All supports at most 32 input lanes"
                    )
                crossed = any(
                    any(
                        is_descendant(flow, input_lane, suspension.lane_index)
                        for input_lane in join.input_lane_indices
                    )
                    for suspension in flow_suspensions
                )
                if not crossed:
                    continue
                try:
                    global_join_index = self._continuation_join_indices[
                        (flow.lifecycle_stage, flow.flow_id, join.source_node_uid)
                    ]
                except KeyError as exc:
                    raise GpuParticleCompileError(
                        "GPU continuation Join All index is missing"
                    ) from exc
                expected_mask = (1 << len(join.input_lane_indices)) - 1
                runtime_joins[(flow_index, join.output_lane_index)] = (
                    join,
                    global_join_index,
                    expected_mask,
                )
                for bit, input_lane in enumerate(join.input_lane_indices):
                    lane_arrivals.setdefault((flow_index, input_lane), []).append(
                        (global_join_index, 1 << bit)
                    )
            for suspension in flow_suspensions:
                candidates = []
                for join in flow.joins:
                    runtime = runtime_joins.get((flow_index, join.output_lane_index))
                    if runtime is None or not any(
                        is_descendant(flow, input_lane, suspension.lane_index)
                        for input_lane in join.input_lane_indices
                    ):
                        continue
                    candidates.append((join_order[join.source_node_uid], runtime))
                if candidates:
                    _order, (_join, global_join_index, expected_mask) = min(
                        candidates, key=lambda item: item[0]
                    )
                    self._suspension_join_contexts[suspension.lane_stable_id] = (
                        global_join_index,
                        expected_mask,
                    )
            entries.extend(
                (
                    block.instruction_begin,
                    flow_index,
                    block_order[block.source_node_uid],
                    block,
                )
                for block in flow.blocks
            )
        entries.sort(key=lambda item: (item[0], item[1], item[2]))
        for flow_index, flow in enumerate(flows):
            for lane in flow.lanes:
                initial = (
                    self._flow_entry_guards.get(
                        (flow.lifecycle_stage, flow.flow_id), self._entry_guard
                    )
                    if lane.index == 0
                    else "false"
                )
                guards = []
                for runtime_lane in sorted(
                    lane_waits.get((flow_index, lane.index), ())
                ):
                    guards.append(
                        f"!inx_continuation_lane_pending(particle_index, {runtime_lane}u)"
                    )
                for join_index, arrival_bit in lane_arrivals.get(
                    (flow_index, lane.index), ()
                ):
                    guards.append(
                        "!inx_continuation_join_has_arrived("
                        f"particle_index, state.spawn_generation, {join_index}u, "
                        f"{arrival_bit}u)"
                    )
                if guards:
                    initial = f"({initial}) && " + " && ".join(guards)
                self._lines.append(
                    f"bool {lane_names[(flow_index, lane.index)]} = {initial};"
                )

        initialized = {(index, 0) for index in range(len(flows))}
        cursor = 0
        for begin, flow_index, _order, block in entries:
            if begin < cursor:
                raise GpuParticleCompileError(
                    "GPU lifecycle instruction ranges overlap"
                )
            for instruction in function.instructions[cursor:begin]:
                self._active_lane_var = None
                self._compile_instruction(instruction)
            lane_key = (flow_index, block.lane_index)
            lane_var = lane_names[lane_key]
            if lane_key not in initialized:
                runtime_join = runtime_joins.get(lane_key)
                join = joins.get(lane_key)
                if runtime_join is not None:
                    join, join_index, expected_mask = runtime_join
                    arrivals = " | ".join(
                        f"({lane_names[(flow_index, value)]} ? {1 << bit}u : 0u)"
                        for bit, value in enumerate(join.input_lane_indices)
                    )
                    condition = (
                        "inx_continuation_join_arrive("
                        f"particle_index, state.spawn_generation, {join_index}u, 0u, "
                        f"{expected_mask}u, ({arrivals}))"
                    )
                elif join is not None:
                    condition = " && ".join(
                        lane_names[(flow_index, value)]
                        for value in join.input_lane_indices
                    )
                else:
                    lane = flows[flow_index].lanes[block.lane_index]
                    condition = lane_names[(flow_index, lane.parent_index)]
                    guards = []
                    for runtime_lane in sorted(lane_waits.get(lane_key, ())):
                        guards.append(
                            f"!inx_continuation_lane_pending(particle_index, {runtime_lane}u)"
                        )
                    for join_index, arrival_bit in lane_arrivals.get(lane_key, ()):
                        guards.append(
                            "!inx_continuation_join_has_arrived("
                            f"particle_index, state.spawn_generation, {join_index}u, "
                            f"{arrival_bit}u)"
                        )
                    if guards:
                        condition = f"({condition}) && " + " && ".join(guards)
                self._lines.append(f"{lane_var} = ({condition});")
                initialized.add(lane_key)
            if block.instruction_begin == block.instruction_end:
                cursor = begin
                continue
            self._lines.append(f"if ({lane_var}) {{")
            self._active_lane_var = lane_var
            for instruction in function.instructions[
                block.instruction_begin : block.instruction_end
            ]:
                self._compile_instruction(instruction)
            self._lines.append("}")
            cursor = block.instruction_end
        for instruction in function.instructions[cursor:]:
            self._active_lane_var = None
            self._compile_instruction(instruction)
        self._active_lane_var = None

    def compile_resume(
        self,
        function: ParticleKernelFunction,
        flow,
        suspension,
    ) -> str:
        block_order = {
            block.source_node_uid: order for order, block in enumerate(flow.blocks)
        }
        try:
            resume_order = block_order[suspension.resume_node_uid]
        except KeyError as exc:
            raise GpuParticleCompileError(
                "GPU continuation resume block is absent from its lifecycle schedule"
            ) from exc

        def is_descendant(lane_index: int, ancestor_index: int) -> bool:
            current = lane_index
            while current >= 0:
                if current == ancestor_index:
                    return True
                current = flow.lanes[current].parent_index
            return False

        selected_lanes = {
            lane.index
            for lane in flow.lanes
            if is_descendant(lane.index, suspension.lane_index)
        }
        reached_joins = []
        changed = True
        while changed:
            changed = False
            for join in flow.joins:
                if join in reached_joins or not any(
                    lane in selected_lanes for lane in join.input_lane_indices
                ):
                    continue
                if len(join.input_lane_indices) > 32:
                    raise GpuParticleCompileError(
                        "GPU Join All supports at most 32 input lanes"
                    )
                reached_joins.append(join)
                before = len(selected_lanes)
                selected_lanes.update(
                    lane.index
                    for lane in flow.lanes
                    if is_descendant(lane.index, join.output_lane_index)
                )
                changed = changed or len(selected_lanes) != before
        selected_blocks = [
            block
            for block in flow.blocks
            if block_order[block.source_node_uid] >= resume_order
            and block.lane_index in selected_lanes
        ]
        selected_blocks.sort(key=lambda block: block_order[block.source_node_uid])
        if (
            not selected_blocks
            or selected_blocks[0].source_node_uid != suspension.resume_node_uid
        ):
            raise GpuParticleCompileError(
                "GPU continuation resume schedule is not reachable from its lane"
            )

        selected_instruction_indices = {
            index
            for block in selected_blocks
            for index in range(block.instruction_begin, block.instruction_end)
        }
        producer_by_value = {
            instruction.result_id: index
            for index, instruction in enumerate(function.instructions)
            if instruction.result_id
        }
        prerequisite_indices: set[int] = set()
        if flow.lifecycle_stage is ParticleStage.EVENT:
            event_index = next(
                (
                    index
                    for index, event_type in enumerate(self._events.event_types)
                    if event_type.stable_id == flow.flow_id
                ),
                -1,
            )
            if event_index < 0:
                raise GpuParticleCompileError(
                    f"GPU continuation references unknown event flow {flow.flow_id!r}"
                )
            event_guard = next(
                (
                    instruction
                    for instruction in function.instructions
                    if instruction.opcode == "event_begin"
                    and int(instruction.immediate_dict()["event_type_index"])
                    == event_index
                ),
                None,
            )
            if event_guard is None or not event_guard.result_id:
                raise GpuParticleCompileError(
                    f"GPU continuation event flow {flow.flow_id!r} has no invocation guard"
                )
            # A resumed Event continuation belongs to the invocation that set
            # the per-particle active flag. Re-running event_begin would see
            # active=1, produce false, and suppress every post-Wait block.
            self._values[event_guard.result_id] = "true"
        pending_values = [
            operand.value_id
            for index in sorted(selected_instruction_indices)
            for operand in function.instructions[index].operands
            if operand.value_id
        ]
        while pending_values:
            value_id = pending_values.pop()
            if value_id in self._values:
                continue
            producer_index = producer_by_value.get(value_id)
            if producer_index is None:
                raise GpuParticleCompileError(
                    f"GPU continuation references unknown SSA value {value_id!r}"
                )
            if (
                producer_index in selected_instruction_indices
                or producer_index in prerequisite_indices
            ):
                continue
            producer = function.instructions[producer_index]
            if producer.opcode == "event_payload":
                raise GpuParticleCompileError(
                    "GPU Event Payload values cannot remain live across Wait; "
                    "copy the value into a particle attribute first"
                )
            prerequisite_indices.add(producer_index)
            pending_values.extend(
                operand.value_id for operand in producer.operands if operand.value_id
            )

        # Resume shaders are separate entry points. Rebuild only the pure SSA
        # dependency slice required by post-Wait blocks; stage stores, kills,
        # events and suspension side effects are deliberately not replayed.
        for index in sorted(prerequisite_indices):
            self._active_lane_var = None
            self._compile_instruction(function.instructions[index])

        lane_names = {
            lane.index: self._symbol(f"inx_resume_lane_{lane.index}_active")
            for lane in flow.lanes
            if lane.index in selected_lanes
        }
        for lane_index, lane_var in lane_names.items():
            initial = "true" if lane_index == suspension.lane_index else "false"
            self._lines.append(f"bool {lane_var} = {initial};")
        initialized = {suspension.lane_index}
        joins_by_output = {join.output_lane_index: join for join in reached_joins}
        join_orders = {
            join.source_node_uid: block_order[join.source_node_uid]
            for join in reached_joins
        }
        for candidate_suspension in self._emitter.suspensions:
            if (
                candidate_suspension.lifecycle_stage is not flow.lifecycle_stage
                or candidate_suspension.flow_id != flow.flow_id
            ):
                continue
            candidates = [
                join
                for join in reached_joins
                if any(
                    is_descendant(input_lane, candidate_suspension.lane_index)
                    for input_lane in join.input_lane_indices
                )
            ]
            if not candidates:
                continue
            nearest = min(
                candidates, key=lambda join: join_orders[join.source_node_uid]
            )
            nearest_index = self._continuation_join_indices[
                (flow.lifecycle_stage, flow.flow_id, nearest.source_node_uid)
            ]
            self._suspension_join_contexts[candidate_suspension.lane_stable_id] = (
                nearest_index,
                (1 << len(nearest.input_lane_indices)) - 1,
            )
        for block in selected_blocks:
            lane = flow.lanes[block.lane_index]
            lane_var = lane_names[block.lane_index]
            if block.lane_index not in initialized:
                join = joins_by_output.get(block.lane_index)
                if join is not None:
                    join_index = self._continuation_join_indices[
                        (flow.lifecycle_stage, flow.flow_id, join.source_node_uid)
                    ]
                    expected_mask = (1 << len(join.input_lane_indices)) - 1
                    arrivals = (
                        " | ".join(
                            f"({lane_names[value]} ? {1 << bit}u : 0u)"
                            for bit, value in enumerate(join.input_lane_indices)
                            if value in lane_names
                        )
                        or "0u"
                    )
                    token = (
                        "(inx_continuation_record_join_index == "
                        f"{join_index}u ? inx_continuation_record_branch_token : 0u)"
                    )
                    self._lines.append(
                        f"{lane_var} = inx_continuation_join_arrive("
                        f"particle_index, state.spawn_generation, {join_index}u, "
                        f"{token}, {expected_mask}u, ({arrivals}));"
                    )
                elif lane.parent_index not in lane_names:
                    raise GpuParticleCompileError(
                        "GPU continuation descendant lane lost its parent"
                    )
                else:
                    self._lines.append(
                        f"{lane_var} = ({lane_names[lane.parent_index]});"
                    )
                initialized.add(block.lane_index)
            if block.instruction_begin == block.instruction_end:
                continue
            self._lines.append(f"if ({lane_var}) {{")
            self._active_lane_var = lane_var
            for instruction in function.instructions[
                block.instruction_begin : block.instruction_end
            ]:
                self._compile_instruction(instruction)
            self._lines.append("}")
        self._active_lane_var = None
        return "\n".join(f"            {line}" for line in self._lines)

    def _compile_instruction(self, instruction: KernelInstruction) -> None:
        try:
            self._compile_instruction_impl(instruction)
        except GpuParticleCompileError as exc:
            location = instruction.source.describe()
            message = str(exc)
            if location and not message.startswith(location):
                raise GpuParticleCompileError(f"{location}: {message}") from exc
            raise

    def _compile_instruction_impl(self, instruction: KernelInstruction) -> None:
        opcode = instruction.opcode
        immediate = instruction.immediate_dict()
        try:
            operands = [self._values[item.value_id] for item in instruction.operands]
        except KeyError as exc:
            raise GpuParticleCompileError(
                f"GPU instruction {opcode!r} references unavailable SSA value "
                f"{exc.args[0]!r}"
            ) from exc
        result = (
            _value_name(instruction.result_id, self._symbol_prefix)
            if instruction.result_id
            else ""
        )
        result_type = instruction.result_type
        source = instruction.source
        if source.node_uid or source.operation:
            label = source.node_uid or source.operation
            if source.source_name or source.line:
                label += f" @ {source.describe()}"
            self._lines.append(f"// {label}")

        expression = ""
        if opcode == "constant":
            if result_type.value_type is ValueType.TEXTURE2D:
                self._values[instruction.result_id] = "0u"
                return
            expression = _slang_literal(immediate["value"], result_type)
        elif opcode == "load_attribute":
            value_type, field = self._field(immediate["attribute"])
            expression = _storage_decode(f"state.{field}", value_type)
        elif opcode == "load_uniform":
            if immediate["name"] != "delta_time":
                raise GpuParticleCompileError(
                    f"GPU backend does not implement uniform {immediate['name']!r}"
                )
            expression = "pc.delta_time"
        elif opcode == "load_parameter":
            stable_id = str(immediate["parameter"])
            parameter = self._parameter_slots.get(stable_id)
            if parameter is None or parameter[1] != result_type:
                raise GpuParticleCompileError(
                    f"GPU backend cannot resolve parameter {stable_id!r}"
                )
            if result_type.value_type is ValueType.TEXTURE2D:
                resource = self._texture_parameters.get(stable_id)
                if resource is None:
                    raise GpuParticleCompileError(
                        f"GPU backend cannot resolve Texture2D parameter {stable_id!r}"
                    )
                self._values[instruction.result_id] = (
                    f"{_texture_resource_handle(stable_id)}u"
                )
                return
            if result_type.value_type in {ValueType.CURVE, ValueType.GRADIENT}:
                self._values[instruction.result_id] = f"{parameter[0]}u"
                return
            expression = _parameter_load_slang(parameter[0], result_type)
        elif opcode == "store_parameter":
            stable_id = str(immediate["parameter"])
            parameter = self._parameter_slots.get(stable_id)
            if parameter is None or len(operands) != 1:
                raise GpuParticleCompileError(
                    f"GPU backend cannot write parameter {stable_id!r}"
                )
            self._lines.append(
                _parameter_store_slang(parameter[0], parameter[1], operands[0])
            )
            return
        elif opcode == "event_payload":
            event_index = int(immediate["event_type_index"])
            if not 0 <= event_index < len(self._events.event_types):
                raise GpuParticleCompileError(
                    "GPU event payload references an unknown event"
                )
            event_type = self._events.event_types[event_index]
            field_id = str(immediate["field_stable_id"])
            head_field = self._field(f"{_event_state_prefix(event_index)}.head")[1]
            default = _slang_literal(immediate["default"], result_type)
            expression = default
            for slot in range(event_type.queue_capacity - 1, -1, -1):
                payload_field = self._field(
                    _event_payload_state_id(event_index, slot, field_id)
                )[1]
                payload = _storage_decode(f"state.{payload_field}", result_type)
                expression = (
                    f"(state.{head_field} == {slot}u ? {payload} : {expression})"
                )
        elif opcode == "event_begin":
            event_index = int(immediate["event_type_index"])
            prefix = _event_state_prefix(event_index)
            count_field = self._field(f"{prefix}.count")[1]
            active_field = self._field(f"{prefix}.active")[1]
            variable = self._symbol(f"inx_event_begin_{len(self._lines)}")
            self._lines.extend(
                (
                    f"bool {variable} = state.{active_field} == 0u && state.{count_field} > 0u;",
                    f"if ({variable}) {{",
                    f"    state.{active_field} = 1u;",
                    f"    state.{count_field} -= 1u;",
                    "}",
                )
            )
            self._values[instruction.result_id] = variable
            return
        elif opcode == "event_enqueue":
            event_index = int(immediate["event_type_index"])
            capacity = int(immediate["queue_capacity"])
            event_type_count = len(self._events.event_types)
            event_type = self._events.event_types[event_index]
            prefix = _event_state_prefix(event_index)
            tail_field = self._field(f"{prefix}.tail")[1]
            count_field = self._field(f"{prefix}.count")[1]
            active_field = self._field(f"{prefix}.active")[1]
            # The active invocation keeps owning its head payload slot until
            # event_complete advances head. Count it against capacity so a
            # producer cannot wrap tail around and overwrite suspended work.
            self._lines.extend(
                (
                    f"if ({operands[0]}) {{",
                    (
                        f"    if (state.{count_field} + state.{active_field} "
                        f"< {capacity}u) {{"
                    ),
                )
            )
            for slot in range(capacity):
                keyword = "if" if slot == 0 else "else if"
                self._lines.append(
                    f"        {keyword} (state.{tail_field} == {slot}u) {{"
                )
                for field, value in zip(event_type.fields, operands[1:]):
                    payload_field = self._field(
                        _event_payload_state_id(event_index, slot, field.stable_id)
                    )[1]
                    encoded = _storage_encode(value, field.value_type)
                    self._lines.append(
                        f"            state.{payload_field} = {encoded};"
                    )
                self._lines.append("        }")
            self._lines.extend(
                (
                    f"        state.{tail_field} = (state.{tail_field} + 1u) % {capacity}u;",
                    f"        state.{count_field} += 1u;",
                    f"        counters_words[13u + {event_type_count + event_index}u].add(1u);",
                    "    } else {",
                    f"        counters_words[13u + {event_index}u].add(1u);",
                    "    }",
                    "}",
                )
            )
            return
        elif opcode == "burst_enqueue":
            target_index = int(immediate["target_emitter_index"])
            self._lines.append(f"inx_enqueue_burst({target_index}u, {operands[0]});")
            return
        elif opcode == "emitter_set_playing":
            target_index = int(immediate["target_emitter_index"])
            self._lines.append(
                f"inx_request_emitter_playing({target_index}u, {operands[0]});"
            )
            return
        elif opcode == "event_complete":
            event_index = int(immediate["event_type_index"])
            capacity = int(immediate["queue_capacity"])
            event_type_count = len(self._events.event_types)
            flow_id = str(immediate["flow_id"])
            prefix = _event_state_prefix(event_index)
            head_field = self._field(f"{prefix}.head")[1]
            active_field = self._field(f"{prefix}.active")[1]
            pending_lanes = sorted(
                {
                    self._continuation_lane_indices[item.lane_stable_id]
                    for item in self._emitter.suspensions
                    if item.lifecycle_stage is ParticleStage.EVENT
                    and item.flow_id == flow_id
                }
            )
            pending_guard = "".join(
                f" && !inx_continuation_lane_pending(particle_index, {lane}u)"
                for lane in pending_lanes
            )
            self._lines.extend(
                (
                    f"if ({operands[0]}{pending_guard}) {{",
                    f"    state.{active_field} = 0u;",
                    f"    state.{head_field} = (state.{head_field} + 1u) % {capacity}u;",
                    f"    counters_words[13u + {event_type_count * 2 + event_index}u].add(1u);",
                    "}",
                )
            )
            return
        elif opcode == "numeric_resize":
            expression = _numeric_resize_slang(
                operands[0], instruction.operands[0].value_type, result_type
            )
        elif opcode in {"compose_vec2", "compose_vec3", "compose_vec4"}:
            expression = f"{_slang_type(result_type)}({', '.join(operands)})"
        elif opcode == "split_component":
            expression = f"({operands[0]}).{'xyzw'[int(immediate['component'])]}"
        elif opcode == "add":
            expression = f"({operands[0]} + {operands[1]})"
        elif opcode == "subtract":
            expression = f"({operands[0]} - {operands[1]})"
        elif opcode == "multiply":
            matrix = any(
                operand.value_type.value_type in {ValueType.MAT3, ValueType.MAT4}
                for operand in instruction.operands
            )
            expression = (
                f"mul({operands[0]}, {operands[1]})"
                if matrix
                else f"({operands[0]} * {operands[1]})"
            )
        elif opcode == "divide":
            expression = f"({operands[0]} / {operands[1]})"
        elif opcode == "normalized_age":
            expression = (
                f"clamp({operands[0]} / max({operands[1]}, 0.000001), 0.0, 1.0)"
            )
        elif opcode == "lerp":
            expression = f"lerp({operands[0]}, {operands[1]}, {operands[2]})"
        elif opcode == "less_than":
            expression = f"({operands[0]} < {operands[1]})"
        elif opcode == "less_equal":
            expression = f"({operands[0]} <= {operands[1]})"
        elif opcode == "greater_than":
            expression = f"({operands[0]} > {operands[1]})"
        elif opcode == "greater_equal":
            expression = f"({operands[0]} >= {operands[1]})"
        elif opcode == "equal":
            expression = f"({operands[0]} == {operands[1]})"
        elif opcode == "not_equal":
            expression = f"({operands[0]} != {operands[1]})"
        elif opcode == "logical_and":
            expression = f"({operands[0]} && {operands[1]})"
        elif opcode == "logical_or":
            expression = f"({operands[0]} || {operands[1]})"
        elif opcode == "logical_not":
            expression = f"!({operands[0]})"
        elif opcode == "begin_if":
            self._lines.append(f"if ({operands[0]}) {{")
            return
        elif opcode == "end_if":
            self._lines.append("}")
            return
        elif opcode == "normalize":
            expression = f"inx_safe_normalize({operands[0]})"
        elif opcode == "minimum":
            expression = f"min({operands[0]}, {operands[1]})"
        elif opcode == "maximum":
            expression = f"max({operands[0]}, {operands[1]})"
        elif opcode == "power":
            expression = f"pow({operands[0]}, {operands[1]})"
        elif opcode == "clamp":
            expression = f"clamp({operands[0]}, {operands[1]}, {operands[2]})"
        elif opcode == "saturate":
            expression = f"clamp({operands[0]}, 0.0, 1.0)"
        elif opcode == "absolute":
            expression = f"abs({operands[0]})"
        elif opcode in {"floor", "ceil"}:
            expression = f"{opcode}({operands[0]})"
        elif opcode == "fraction":
            expression = f"frac({operands[0]})"
        elif opcode == "square_root":
            expression = f"sqrt({operands[0]})"
        elif opcode == "sine":
            expression = f"sin({operands[0]})"
        elif opcode == "cosine":
            expression = f"cos({operands[0]})"
        elif opcode == "length":
            expression = f"length({operands[0]})"
        elif opcode == "dot":
            expression = f"dot({operands[0]}, {operands[1]})"
        elif opcode == "cross":
            expression = f"cross({operands[0]}, {operands[1]})"
        elif opcode == "target_position_velocity":
            expression = f"inx_target_position_velocity({', '.join(operands)})"
        elif opcode == "random_f32":
            expression = (
                f"inx_random_range({operands[0]}, {operands[1]}, {operands[2]}, "
                f"{int(immediate['random_slot'])}u, state.{self._field('builtin.id')[1]}, "
                "state.spawn_generation)"
            )
        elif opcode == "sample_curve":
            curve = AnimationCurve.from_dict(immediate["curve"])
            sample_time = f"{result}_time"
            self._lines.append(
                f"float {sample_time} = {_slang_wrapped_curve_time(operands[0], curve)};"
            )
            expression = _slang_curve_sample(sample_time, curve)
        elif opcode == "sample_curve_parameter":
            expression = f"inx_sample_curve_parameter({operands[0]}, {operands[1]})"
        elif opcode == "sample_gradient":
            gradient = Gradient.from_dict(immediate["gradient"])
            sample_time = f"{result}_time"
            self._lines.append(
                f"float {sample_time} = clamp({operands[0]}, "
                f"{_float_literal(gradient.keys[0].time)}, "
                f"{_float_literal(gradient.keys[-1].time)});"
            )
            expression = _slang_gradient_sample(sample_time, gradient)
        elif opcode == "sample_gradient_parameter":
            expression = f"inx_sample_gradient_parameter({operands[0]}, {operands[1]})"
        elif opcode == "sample_texture2d":
            expression = f"inx_sample_parameter_texture({operands[0]}, {operands[1]})"
        elif opcode == "value_noise_3d":
            expression = (
                f"inx_value_noise_3d({operands[0]}, {operands[1]}, {operands[2]})"
            )
        elif opcode == "vector_noise_3d":
            expression = (
                f"inx_vector_noise_3d({operands[0]}, {operands[1]}, {operands[2]})"
            )
        elif opcode.startswith("sample_shape_"):
            mode = "position" if opcode.endswith("position") else "direction"
            slots = immediate["random_slots"]
            if immediate["shape"] == "mesh":
                if mode != "position":
                    raise GpuParticleCompileError(
                        "automatic Mesh emitter shape only samples particle position"
                    )
                expression = f"inx_sample_mesh_shape_position(inx_shape_random(uint3({int(slots[0])}u, {int(slots[1])}u, {int(slots[2])}u), state.{self._field('builtin.id')[1]}, state.spawn_generation))"
            elif immediate["shape"] == "sdf":
                if mode != "position":
                    raise GpuParticleCompileError(
                        "automatic SDF emitter shape only samples particle position"
                    )
                stable_id = immediate["sdf_interface"]
                try:
                    sample_index = self._volume_interfaces[stable_id]
                except KeyError as exc:
                    raise GpuParticleCompileError(
                        f"GPU SDF emitter shape layout is missing {stable_id!r}"
                    ) from exc
                expression = f"inx_sample_sdf_shape_position_{sample_index}(inx_shape_random(uint3({int(slots[0])}u, {int(slots[1])}u, {int(slots[2])}u), state.{self._field('builtin.id')[1]}, state.spawn_generation), {'true' if str(immediate['sdf_mode']) == 'surface' else 'false'})"
            else:
                expression = f"inx_sample_shape_{mode}({_shape_kind(immediate['shape'])}u, {_float_literal(immediate['radius'])}, {_float_literal(immediate['angle_degrees'])}, {_vector_literal(immediate['dimensions'], 3)}, uint3({int(slots[0])}u, {int(slots[1])}u, {int(slots[2])}u), state.{self._field('builtin.id')[1]}, state.spawn_generation)"
        elif opcode == "sample_vector_field":
            stable_id = immediate["interface"]
            try:
                sample_index = self._volume_interfaces[stable_id]
            except KeyError as exc:
                raise GpuParticleCompileError(
                    f"GPU vector field sample layout is missing {stable_id!r}"
                ) from exc
            expression = f"inx_sample_vector_field_{sample_index}({operands[0]})"
        elif opcode in {"sample_sdf_distance", "sample_sdf_gradient"}:
            stable_id = immediate["interface"]
            try:
                sample_index = self._volume_interfaces[stable_id]
            except KeyError as exc:
                raise GpuParticleCompileError(
                    f"GPU SDF sample layout is missing {stable_id!r}"
                ) from exc
            expression = f"inx_{opcode}_{sample_index}({operands[0]})"
        elif opcode == "sample_mesh":
            stable_id = immediate["interface"]
            try:
                sample_index = self._mesh_interfaces[stable_id]
            except KeyError as exc:
                raise GpuParticleCompileError(
                    f"GPU Mesh resource sample layout is missing {stable_id!r}"
                ) from exc
            sample_value = (
                operands[0]
                if operands
                else (
                    f"float3(inx_random01({int(immediate['seed'])}u, 0u, particle_index, 0u), inx_random01({int(immediate['seed'])}u, 1u, particle_index, 0u), inx_random01({int(immediate['seed'])}u, 2u, particle_index, 0u))"
                )
            )
            expression = (
                f"inx_sample_mesh_{sample_index}({sample_value}, "
                f"INX_MESH_SAMPLE_{str(immediate['mode']).upper()})."
                f"{str(immediate['output'])}"
            )
        elif opcode == "convert_space":
            expression = _space_conversion(operands[0], result_type, immediate)
        elif opcode == "store_attribute":
            value_type, field = self._field(immediate["attribute"])
            value = _storage_encode(operands[0], value_type)
            self._lines.append(f"state.{field} = {value};")
            return
        elif opcode == "kill_if":
            self._lines.append(f"particle_alive = particle_alive && !({operands[0]});")
            return
        elif opcode in {
            "suspend_frames",
            "suspend_seconds",
            "until_frames",
            "until_seconds",
        }:
            if self._active_lane_var is None:
                raise GpuParticleCompileError(
                    "GPU Wait instruction is not owned by an execution lane"
                )
            lane_stable_id = str(immediate["lane_stable_id"])
            try:
                lane_index = self._continuation_lane_indices[lane_stable_id]
            except KeyError as exc:
                raise GpuParticleCompileError(
                    f"GPU continuation lane {lane_stable_id!r} is not registered"
                ) from exc
            existing_record = (
                "inx_continuation_record_index"
                if self._existing_continuation_lane == lane_index
                else "INX_INVALID_INDEX"
            )
            join_index, expected_mask = self._suspension_join_contexts.get(
                lane_stable_id,
                (0xFFFFFFFF, 0),
            )
            helper = {
                "suspend_frames": "inx_suspend_frames",
                "suspend_seconds": "inx_suspend_seconds",
                "until_frames": "inx_until_frames",
                "until_seconds": "inx_until_seconds",
            }[opcode]
            self._lines.append(
                f"if ({helper}(particle_index, state.spawn_generation, {lane_index}u, "
                f"{int(immediate['resume_program_counter'])}u, {operands[0]}, "
                f"{join_index}u, {expected_mask}u, {existing_record})) {{"
            )
            self._lines.append("    inx_stage_suspended = true;")
            self._lines.append(f"    {self._active_lane_var} = false;")
            if self._existing_continuation_lane == lane_index:
                self._lines.append("    inx_continuation_resuspended = true;")
            self._lines.append("}")
            return
        elif opcode == "collide_scene":
            position_type, position_field = self._field(immediate["position_attribute"])
            velocity_type, velocity_field = self._field(immediate["velocity_attribute"])
            if (
                position_type.value_type is not ValueType.VEC3
                or velocity_type.value_type is not ValueType.VEC3
            ):
                raise GpuParticleCompileError(
                    "Emitter collider collision requires float3 position and velocity attributes"
                )
            suffix = len(self._lines)
            position_name = self._symbol(f"inx_scene_position_{suffix}")
            velocity_name = self._symbol(f"inx_scene_velocity_{suffix}")
            normal_name = self._symbol(f"inx_scene_normal_{suffix}")
            point_name = self._symbol(f"inx_scene_point_{suffix}")
            relative_velocity_name = self._symbol(
                f"inx_scene_relative_velocity_{suffix}"
            )
            penetration_name = self._symbol(f"inx_scene_penetration_{suffix}")
            trigger_name = self._symbol(f"inx_scene_trigger_{suffix}")
            material_name = self._symbol(f"inx_scene_material_{suffix}")
            collider_id_name = self._symbol(f"inx_scene_collider_id_{suffix}")
            hit_name = self._symbol(f"inx_scene_hit_{suffix}")
            self._lines.extend(
                (
                    f"float3 {position_name} = {operands[0]};",
                    f"float3 {velocity_name} = {operands[1]};",
                    f"float3 {normal_name} = float3(0.0);",
                    f"float3 {point_name} = float3(0.0);",
                    f"float3 {relative_velocity_name} = float3(0.0);",
                    f"float {penetration_name} = 0.0;",
                    f"bool {trigger_name} = false;",
                    f"float4 {material_name} = float4(0.0);",
                    f"uint2 {collider_id_name} = uint2(0u);",
                    f"bool {hit_name} = inx_collide_scene(particle_index, "
                    f"{position_name}, {velocity_name}, {', '.join(operands[2:])}, "
                    f"{normal_name}, {point_name}, {relative_velocity_name}, "
                    f"{penetration_name}, {trigger_name}, {material_name}, "
                    f"{collider_id_name});",
                    f"state.{position_field} = {position_name};",
                    f"state.{velocity_field} = {velocity_name};",
                )
            )
            hit_attribute = immediate["hit_attribute"]
            if hit_attribute:
                hit_type, hit_field = self._field(hit_attribute)
                if hit_type.value_type is not ValueType.BOOL:
                    raise GpuParticleCompileError(
                        "Emitter collider collision hit output requires a bool attribute"
                    )
                self._lines.append(
                    f"state.{hit_field} = (state.{hit_field} != 0u || {hit_name}) ? 1u : 0u;"
                )
            normal_attribute = immediate["normal_attribute"]
            if normal_attribute:
                normal_type, normal_field = self._field(normal_attribute)
                if normal_type != TypeRef(ValueType.VEC3, CoordinateSpace.SIMULATION):
                    raise GpuParticleCompileError(
                        "Emitter collider collision normal output requires a simulation-space float3 attribute"
                    )
                self._lines.append(
                    f"if ({hit_name}) state.{normal_field} = {normal_name};"
                )
            context_outputs = (
                (
                    "point_attribute",
                    TypeRef(ValueType.VEC3, CoordinateSpace.SIMULATION),
                    point_name,
                ),
                (
                    "relative_velocity_attribute",
                    TypeRef(ValueType.VEC3, CoordinateSpace.SIMULATION),
                    relative_velocity_name,
                ),
                ("penetration_attribute", TypeRef(ValueType.F32), penetration_name),
                ("trigger_attribute", TypeRef(ValueType.BOOL), trigger_name),
                ("material_attribute", TypeRef(ValueType.VEC4), material_name),
            )
            for key, expected_type, value_name in context_outputs:
                attribute = immediate[key]
                if not attribute:
                    continue
                value_type, field = self._field(attribute)
                if value_type != expected_type:
                    raise GpuParticleCompileError(
                        f"Emitter collider collision {key} requires {expected_type}"
                    )
                encoded = _storage_encode(value_name, expected_type)
                self._lines.append(f"if ({hit_name}) state.{field} = {encoded};")
            for key, component in (
                ("collider_id_low_attribute", "x"),
                ("collider_id_high_attribute", "y"),
            ):
                attribute = immediate[key]
                if not attribute:
                    continue
                value_type, field = self._field(attribute)
                if value_type.value_type is not ValueType.U32:
                    raise GpuParticleCompileError(
                        f"Emitter collider collision {key} requires u32"
                    )
                self._lines.append(f"state.{field} = {collider_id_name}.{component};")
            return
        elif opcode == "collide_plane_position":
            expression = f"inx_collide_plane_position({', '.join(operands)})"
        elif opcode == "collide_plane_velocity":
            expression = f"inx_collide_plane_velocity({', '.join(operands)})"
        elif opcode == "collide_sphere_position":
            expression = f"inx_collide_sphere_position({', '.join(operands)})"
        elif opcode == "collide_sphere_velocity":
            expression = f"inx_collide_sphere_velocity({', '.join(operands)})"
        elif opcode in {"collide_sdf_position", "collide_sdf_velocity"}:
            try:
                interface_index = self._volume_interfaces[immediate["interface"]]
            except KeyError as exc:
                raise GpuParticleCompileError(
                    f"GPU kernel references unknown SDF interface {immediate['interface']!r}"
                ) from exc
            inverted = "true" if immediate["inverted"] else "false"
            expression = (
                f"inx_{opcode}_{interface_index}({', '.join(operands)}, {inverted})"
            )
        elif opcode == "export_attribute":
            self._exports[immediate["attribute"]] = operands[0]
            return
        else:
            raise GpuParticleCompileError(
                f"GPU backend does not implement kernel opcode {opcode!r}"
            )

        if not instruction.result_id or result_type is None:
            raise KernelCompileError(
                f"kernel opcode {opcode!r} did not produce a value"
            )
        self._lines.append(f"{_slang_type(result_type)} {result} = {expression};")
        self._values[instruction.result_id] = result

    def _field(self, stable_id: str) -> tuple[TypeRef, str]:
        try:
            return self._fields[stable_id]
        except KeyError as exc:
            raise GpuParticleCompileError(
                f"GPU kernel references unknown attribute {stable_id!r}"
            ) from exc

    def _symbol(self, name: str) -> str:
        return f"{self._symbol_prefix}{name}"


def _slang_curve_wrap(value: str, first: float, last: float, mode: str) -> str:
    span = last - first
    offset = f"({value} - {_float_literal(first)})"
    if mode in ("repeat", "default"):
        return f"({_float_literal(first)} + {offset} - {_float_literal(span)} * floor({offset} / {_float_literal(span)}))"
    period = _float_literal(span * 2.0)
    return (
        f"({_float_literal(first)} + {_float_literal(span)} - "
        f"abs({offset} - {period} * floor({offset} / {period}) - {_float_literal(span)}))"
    )


def _slang_wrapped_curve_time(source: str, curve: AnimationCurve) -> str:
    if not curve.keys:
        return "0.0"
    first = curve.keys[0].time
    last = curve.keys[-1].time
    if first == last:
        return source
    before_source = f"({source} < {_float_literal(first)})"
    after_source = f"({source} >= {_float_literal(last)})"
    before = (
        source
        if curve.pre_wrap in ("clamp", "once")
        else _slang_curve_wrap(source, first, last, curve.pre_wrap)
    )
    after = (
        source
        if curve.post_wrap in ("clamp", "once")
        else _slang_curve_wrap(source, first, last, curve.post_wrap)
    )
    return f"({before_source} ? {before} : ({after_source} ? {after} : {source}))"


def _slang_curve_segment(sample_time: str, left, right) -> str:
    import math

    if math.isinf(left.out_tangent) or math.isinf(right.in_tangent):
        value = (
            left.value
            if left.out_tangent == math.inf or right.in_tangent == math.inf
            else right.value
        )
        return _float_literal(value)

    def key(k):
        # The other two slopes are unused by this segment and may be steps.
        return _vector_literal(
            (
                k.time,
                k.value,
                k.in_tangent if k is right else 0.0,
                k.out_tangent if k is left else 0.0,
            ),
            4,
        )

    def weights(k):
        return _vector_literal(
            (k.in_weight, k.out_weight, float(int(k.weighted_mode) & 3)), 3
        )

    inverse = _float_literal(_curve_inverse_span(left, right))
    return f"inx_curve_segment({sample_time}, {key(left)}, {key(right)}, {weights(left)}, {weights(right)}, {inverse})"


def _curve_inverse_span(left, right) -> float:
    if int(left.weighted_mode) & 2 or int(right.weighted_mode) & 1:
        return 0.0
    # Authoring/upload work only. Array conversion preserves native float32
    # rounding and overflow without a platform-specific numerical dependency.
    duration = array("f", (right.time - left.time,))[0]
    return array("f", (1.0 / max(duration, _CURVE_MIN_SPAN),))[0]


def _slang_curve_sample(sample_time: str, curve: AnimationCurve) -> str:
    if not curve.keys:
        return "0.0"
    if len(curve.keys) == 1:
        return _float_literal(curve.keys[0].value)
    expression = _float_literal(curve.keys[-1].value)
    for left, right in reversed(tuple(zip(curve.keys, curve.keys[1:]))):
        segment = _slang_curve_segment(sample_time, left, right)
        expression = (
            f"({sample_time} < {_float_literal(right.time)} ? {segment} : {expression})"
        )
    comparison = (
        "<="
        if curve.keys[1].time == curve.keys[0].time
        and curve.keys[-1].time != curve.keys[0].time
        else "<"
    )
    return f"({sample_time} {comparison} {_float_literal(curve.keys[0].time)} ? {_float_literal(curve.keys[0].value)} : {expression})"


def _slang_gradient_sample(sample_time: str, gradient: Gradient) -> str:
    if len(gradient.keys) == 1:
        return _vector_literal(gradient.keys[0].color, 4)
    expression = _vector_literal(gradient.keys[-1].color, 4)
    for left, right in reversed(tuple(zip(gradient.keys, gradient.keys[1:]))):
        if gradient.mode == "fixed":
            segment = _vector_literal(left.color, 4)
        else:
            factor = (
                f"(({sample_time} - {_float_literal(left.time)}) / "
                f"{_float_literal(right.time - left.time)})"
            )
            function = (
                "inx_mix_perceptual_gradient"
                if gradient.mode == "perceptual_blend"
                else "mix"
            )
            segment = (
                f"{function}({_vector_literal(left.color, 4)}, "
                f"{_vector_literal(right.color, 4)}, {factor})"
            )
        expression = (
            f"({sample_time} < {_float_literal(right.time)} ? {segment} : {expression})"
        )
    return expression


def _data_interface_layout(
    emitter: ParticleEmitterKernelIR,
    parameters: tuple[KernelParameter, ...],
    parameter_slots: Mapping[str, tuple[int, TypeRef]],
) -> dict[str, Any]:
    layout = {
        "metadata_binding": 0,
    }
    layout.update(_volume_interface_layout(emitter))
    layout.update(
        _texture_parameter_layout(
            emitter,
            parameters,
            parameter_slots,
            layout,
        )
    )
    layout["mesh_interfaces"] = _mesh_interface_layout(emitter)
    return layout


def _texture_parameter_layout(
    emitter: ParticleEmitterKernelIR,
    parameters: tuple[KernelParameter, ...],
    parameter_slots: Mapping[str, tuple[int, TypeRef]],
    layout: Mapping[str, Any],
) -> dict[str, Any]:
    by_id = {
        parameter.stable_id: parameter
        for parameter in parameters
        if parameter.value_type.value_type is ValueType.TEXTURE2D
    }
    sampled = set()
    texture_sampling = False
    for function in (
        emitter.init,
        emitter.update,
        emitter.contact,
        emitter.rendering,
    ):
        for instruction in function.instructions:
            if instruction.opcode == "sample_texture2d":
                texture_sampling = True
            if (
                instruction.opcode == "load_parameter"
                and instruction.result_type is not None
                and instruction.result_type.value_type is ValueType.TEXTURE2D
            ):
                stable_id = str(instruction.immediate_dict()["parameter"])
                if stable_id not in by_id:
                    raise GpuParticleCompileError(
                        f"GPU kernel references unknown Texture2D parameter {stable_id!r}"
                    )
                sampled.add(stable_id)
    volume_count = len(layout.get("volume_interfaces", ()))
    if volume_count + len(sampled) > 15:
        raise GpuParticleCompileError(
            "GPU particle emitters support at most fifteen sampled Texture2D and volume resources"
        )
    handles = [_texture_resource_handle(stable_id) for stable_id in sampled]
    if len(handles) != len(set(handles)):
        raise GpuParticleCompileError(
            "GPU Texture2D parameter identities produced a resource-handle collision"
        )
    return {
        "texture2d_sampling": texture_sampling,
        "texture2d_parameters": [
            {
                "stable_id": stable_id,
                "name": by_id[stable_id].name,
                "parameter_slot": parameter_slots[stable_id][0],
                "resource_index": index,
                "texture_binding": volume_count + index + 1,
                "default": dict(by_id[stable_id].default),
            }
            for index, stable_id in enumerate(sorted(sampled))
        ],
    }


def _mesh_shape_instruction(emitter: ParticleEmitterKernelIR):
    return next(
        (
            instruction
            for instruction in emitter.init.instructions
            if instruction.opcode == "sample_shape_position"
            and instruction.immediate_dict()["shape"] == "mesh"
        ),
        None,
    )


def _mesh_interface_layout(emitter: ParticleEmitterKernelIR) -> list[dict[str, Any]]:
    interfaces = {
        interface.stable_id: interface
        for interface in emitter.data_interfaces
        if isinstance(interface, MeshResourceBinding)
    }
    sampled = set()
    for function in (emitter.init, emitter.update, emitter.contact, emitter.rendering):
        for sample in function.instructions:
            if sample.opcode != "sample_mesh":
                continue
            stable_id = str(sample.immediate_dict()["interface"])
            if stable_id not in interfaces:
                raise GpuParticleCompileError(
                    f"GPU kernel references unknown Mesh resource binding {stable_id!r}"
                )
            sampled.add(stable_id)

    result: list[dict[str, Any]] = []
    instruction = _mesh_shape_instruction(emitter)
    if instruction is not None:
        immediate = instruction.immediate_dict()
        result.append(
            {
                "stable_id": "__emitter_shape_mesh",
                "name": "Emitter Shape Mesh",
                "mesh": dict(immediate["mesh"]),
                "space": immediate["shape_space"],
                "mesh_to_space": [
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
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ],
                "interface_index": 0,
                "metadata_offset": 0,
                "vertex_binding": 1,
                "triangle_binding": 2,
                "influence_binding": 3,
                "palette_binding": 4,
                "shape_mode": immediate["mesh_mode"],
            }
        )
    for stable_id in sorted(sampled):
        interface = interfaces[stable_id]
        index = len(result)
        if index >= 7:
            raise GpuParticleCompileError(
                "GPU particle emitters support at most seven Mesh resource bindings"
            )
        result.append(
            {
                "stable_id": stable_id,
                "name": interface.name,
                "mesh": interface.mesh.to_dict(),
                "mesh_parameter": interface.mesh_parameter,
                "space": interface.space.value,
                "mesh_to_space": list(interface.mesh_to_space),
                "interface_index": index,
                "metadata_offset": index * 32,
                "vertex_binding": index * 4 + 1,
                "triangle_binding": index * 4 + 2,
                "influence_binding": index * 4 + 3,
                "palette_binding": index * 4 + 4,
            }
        )
    return result


def _volume_interface_layout(emitter: ParticleEmitterKernelIR) -> dict[str, Any]:
    interfaces = {
        interface.stable_id: interface
        for interface in emitter.data_interfaces
        if isinstance(interface, VectorField)
    }
    sdf_interfaces = {
        interface.stable_id: interface
        for interface in emitter.data_interfaces
        if isinstance(interface, SdfVolume)
    }
    sampled: dict[str, str] = {}
    for function in (
        emitter.init,
        emitter.update,
        emitter.contact,
        emitter.rendering,
    ):
        for instruction in function.instructions:
            if instruction.opcode != "sample_vector_field":
                if instruction.opcode not in {
                    "sample_sdf_distance",
                    "sample_sdf_gradient",
                    "collide_sdf_position",
                    "collide_sdf_velocity",
                }:
                    continue
                stable_id = instruction.immediate_dict()["interface"]
                if stable_id not in sdf_interfaces:
                    raise GpuParticleCompileError(
                        f"GPU kernel references unknown SDF interface {stable_id!r}"
                    )
                sampled[stable_id] = "sdf"
                continue
            stable_id = instruction.immediate_dict()["interface"]
            if stable_id not in interfaces:
                raise GpuParticleCompileError(
                    f"GPU kernel references unknown vector field interface {stable_id!r}"
                )
            sampled[stable_id] = "vector_field"
    sdf_shape = next(
        (
            instruction
            for instruction in emitter.init.instructions
            if instruction.opcode == "sample_shape_position"
            and instruction.immediate_dict()["shape"] == "sdf"
        ),
        None,
    )
    if sdf_shape is not None:
        stable_id = str(sdf_shape.immediate_dict()["sdf_interface"])
        if stable_id not in sdf_interfaces:
            raise GpuParticleCompileError(
                f"GPU SDF emitter shape references unknown interface {stable_id!r}"
            )
        sampled[stable_id] = "sdf"
    if len(sampled) > 15:
        raise GpuParticleCompileError(
            "GPU particle emitters currently support at most fifteen sampled volume interfaces"
        )
    return {
        "volume_metadata_binding": 0,
        "volume_stride_words": 32,
        "volume_interfaces": [
            (
                {
                    "kind": sampled[stable_id],
                    "stable_id": stable_id,
                    "interface_index": index,
                    "texture_binding": index + 1,
                    "boundary": interfaces[stable_id].boundary.value,
                    "filtering": interfaces[stable_id].filtering.value,
                }
                if sampled[stable_id] == "vector_field"
                else {
                    "kind": "sdf",
                    "stable_id": stable_id,
                    "interface_index": index,
                    "texture_binding": index + 1,
                    "filtering": sdf_interfaces[stable_id].filtering.value,
                }
            )
            for index, stable_id in enumerate(sorted(sampled))
        ],
    }


def _attribute_fields(
    emitter: ParticleEmitterKernelIR,
) -> tuple[tuple[str, TypeRef, str], ...]:
    used: set[str] = set()
    result = []
    for stable_id, value_type, _default in emitter.attributes:
        if value_type.value_type in {
            ValueType.STRING,
            ValueType.ASSET_REF,
        }:
            raise GpuParticleCompileError(
                f"attribute {stable_id!r} cannot be stored in a GPU particle buffer"
            )
        base = "a_" + re.sub(r"[^a-zA-Z0-9_]", "_", stable_id)
        field = base
        suffix = 2
        while field in used:
            field = f"{base}_{suffix}"
            suffix += 1
        used.add(field)
        result.append((stable_id, value_type, field))
    required = {"builtin.id", "builtin.position", "builtin.size", "builtin.color"}
    if not required.issubset(stable_id for stable_id, _type, _field in result):
        raise GpuParticleCompileError(
            "GPU particles require the standard builtin attributes"
        )
    return tuple(result)


_STATE_STORAGE_LAYOUT = {
    ValueType.BOOL: (4, 4),
    ValueType.I32: (4, 4),
    ValueType.U32: (4, 4),
    ValueType.F32: (4, 4),
    ValueType.VEC2: (8, 8),
    ValueType.VEC3: (16, 12),
    ValueType.VEC4: (16, 16),
    ValueType.COLOR: (16, 16),
    ValueType.MAT3: (16, 48),
    ValueType.MAT4: (16, 64),
}


def _state_attribute_layout(
    fields: tuple[tuple[str, TypeRef, str], ...],
) -> tuple[tuple[tuple[str, TypeRef, str, int, int], ...], int]:
    # Internal lifecycle flags, generation, and per-stage resume stamps.
    offset = 16
    struct_alignment = 4
    result = []
    for stable_id, value_type, field in fields:
        try:
            alignment, byte_size = _STATE_STORAGE_LAYOUT[value_type.value_type]
        except KeyError as exc:
            raise GpuParticleCompileError(
                f"attribute {stable_id!r} has no std430 storage layout"
            ) from exc
        offset = _align_up(offset, alignment)
        result.append((stable_id, value_type, field, offset, byte_size))
        offset += byte_size
        struct_alignment = max(struct_alignment, alignment)
    return tuple(result), _align_up(offset, struct_alignment)


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def build_gpu_particle_migration(
    previous_layout: dict[str, Any],
    next_layout: dict[str, Any],
    next_kernel: ParticleEmitterKernelIR,
) -> dict[str, Any]:
    """Build raw-word copy ranges and defaults for one layout migration."""
    if not isinstance(previous_layout, dict) or not isinstance(next_layout, dict):
        raise GpuParticleCompileError(
            "GPU particle migration requires two layout documents"
        )
    if previous_layout.get("stable_id") != next_layout.get("stable_id"):
        raise GpuParticleCompileError("GPU particle migration emitter identity changed")
    old_stride = previous_layout.get("state_stride")
    new_stride = next_layout.get("state_stride")
    if (
        type(old_stride) is not int
        or old_stride <= 0
        or old_stride % 4
        or type(new_stride) is not int
        or new_stride <= 0
        or new_stride % 4
    ):
        raise GpuParticleCompileError(
            "GPU particle migration state strides are invalid"
        )

    previous_fields = _decode_attribute_layout(previous_layout)
    next_fields = _decode_attribute_layout(next_layout)
    kernel_schema = {
        stable_id: (value_type, default)
        for stable_id, value_type, default in next_kernel.attributes
    }
    if set(next_fields) != set(kernel_schema):
        raise GpuParticleCompileError(
            "GPU particle migration layout does not match Kernel IR"
        )

    defaults = bytearray(new_stride)
    struct.pack_into("<II", defaults, 8, 0xFFFFFFFF, 0xFFFFFFFF)
    for stable_id, (value_type, default) in kernel_schema.items():
        _slang_type_name, offset, _byte_size = next_fields[stable_id]
        _pack_state_default(defaults, offset, value_type, default)

    copy_ranges = []
    for stable_id, (new_type, new_offset, new_size) in next_fields.items():
        previous = previous_fields.get(stable_id)
        if previous is None:
            continue
        old_type, old_offset, old_size = previous
        if old_type != new_type or old_size != new_size:
            raise GpuParticleCompileError(
                f"GPU particle attribute {stable_id!r} changed storage type"
            )
        copy_ranges.append(
            {
                "source_offset": old_offset,
                "destination_offset": new_offset,
                "byte_size": new_size,
            }
        )
    copy_ranges.sort(key=lambda item: item["destination_offset"])
    return {
        "source_stride": old_stride,
        "destination_stride": new_stride,
        "copy_ranges": copy_ranges,
        "default_state_words": list(struct.unpack(f"<{new_stride // 4}I", defaults)),
    }


def _decode_attribute_layout(
    layout: dict[str, Any],
) -> dict[str, tuple[str, int, int]]:
    fields = layout.get("attribute_fields")
    stride = layout.get("state_stride")
    if type(fields) is not list or type(stride) is not int:
        raise GpuParticleCompileError("GPU particle attribute layout is incomplete")
    result = {}
    expected_keys = {
        "stable_id",
        "field",
        "storage_type",
        "offset",
        "byte_size",
    }
    for field in fields:
        if type(field) is not dict or set(field) != expected_keys:
            raise GpuParticleCompileError(
                "GPU particle attribute layout entry is invalid"
            )
        stable_id = field["stable_id"]
        storage_type = field["storage_type"]
        offset = field["offset"]
        byte_size = field["byte_size"]
        if (
            type(stable_id) is not str
            or not stable_id
            or stable_id in result
            or type(storage_type) is not str
            or type(offset) is not int
            or offset < 16
            or offset % 4
            or type(byte_size) is not int
            or byte_size <= 0
            or byte_size % 4
            or offset + byte_size > stride
        ):
            raise GpuParticleCompileError(
                "GPU particle attribute layout entry is invalid"
            )
        result[stable_id] = (storage_type, offset, byte_size)
    return result


def _pack_state_default(
    destination: bytearray,
    offset: int,
    value_type: TypeRef,
    value: Any,
) -> None:
    kind = value_type.value_type
    if kind is ValueType.BOOL:
        struct.pack_into("<I", destination, offset, 1 if value else 0)
    elif kind is ValueType.I32:
        struct.pack_into("<i", destination, offset, int(value))
    elif kind is ValueType.U32:
        struct.pack_into("<I", destination, offset, int(value))
    elif kind is ValueType.F32:
        struct.pack_into("<f", destination, offset, float(value))
    elif kind in {ValueType.VEC2, ValueType.VEC3, ValueType.VEC4, ValueType.COLOR}:
        count = {
            ValueType.VEC2: 2,
            ValueType.VEC3: 3,
            ValueType.VEC4: 4,
            ValueType.COLOR: 4,
        }[kind]
        struct.pack_into(
            f"<{count}f", destination, offset, *(float(item) for item in value)
        )
    elif kind is ValueType.MAT3:
        values = [float(item) for item in value]
        for column in range(3):
            struct.pack_into(
                "<3f",
                destination,
                offset + column * 16,
                *values[column * 3 : column * 3 + 3],
            )
    elif kind is ValueType.MAT4:
        struct.pack_into("<16f", destination, offset, *(float(item) for item in value))
    else:
        raise GpuParticleCompileError(
            f"GPU particle default for {kind.value!r} has no std430 encoding"
        )


def _empty_compute_main() -> str:
    return """
[shader("compute")][numthreads(256, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_thread_id : SV_GroupThreadID,
          uint group_index : SV_GroupIndex) {
    inx_dispatch_id = dispatch_id;
    inx_group_thread_id = group_thread_id;
    inx_group_index = group_index;}
"""


def _contact_dispatch_main(
    body: str,
    emitter: ParticleEmitterKernelIR,
    fields: tuple[tuple[str, TypeRef, str], ...],
    *,
    has_continuation: bool,
) -> str:
    field_by_id = {stable_id: field for stable_id, _value_type, field in fields}

    def field(stable_id: str) -> str:
        try:
            return field_by_id[stable_id]
        except KeyError as exc:
            raise GpuParticleCompileError(
                f"contact dispatch requires particle attribute {stable_id!r}"
            ) from exc

    finite = _finite_state_check(emitter.contact, fields)
    continuation_context = (
        """
        inx_continuation_context_kind = INX_CONTINUATION_CONTEXT_CONTACT;
        inx_continuation_context_lifecycle = inx_contact_lifecycle;
        inx_continuation_context_generation = contact.metadata.w;
        inx_continuation_context_identity_low = contact.identity.z;
        inx_continuation_context_identity_high = contact.identity.w;
        inx_continuation_context_lifetime = contact.lifetime;
        inx_continuation_context_record_index = record_index;
"""
        if has_continuation
        else ""
    )
    return f"""
[shader("compute")][numthreads(256, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_thread_id : SV_GroupThreadID,
          uint group_index : SV_GroupIndex) {{
    inx_dispatch_id = dispatch_id;
    inx_group_thread_id = group_thread_id;
    inx_group_index = group_index;
    if (!inx_current_emitter_playing()) return;
    uint particle_index = inx_dispatch_id.x;
    if (particle_index >= pc.capacity) return;
    ParticleState state = states[particle_index];
    if ((state.lifecycle_flags & INX_PARTICLE_ALIVE) == 0u) return;

    uint particle_generation = state.spawn_generation;
    uint packed_work_range = contact_particle_states[particle_index].w;
    uint work_base = packed_work_range >> INX_CONTACT_WORK_COUNT_BITS;
    uint work_count = packed_work_range & INX_CONTACT_WORK_COUNT_MASK;
    bool particle_alive = true;
    bool inx_stage_suspended = false;
    bool inx_continuation_resuspended = false;

    for (uint local_work = 0u;
         local_work < work_count;
         ++local_work) {{
        uint work_index = work_base + local_work;
        InxParticleContactWorkItem work = contact_work_items[work_index];
        if (work.identity.x == INX_CONTACT_INVALID_INDEX) continue;
        if (work.identity.x != particle_index
            || work.identity.y != particle_generation
            || work.dispatch.z != pc.simulation_step) continue;
        uint record_index = work.dispatch.y;
        if (record_index >= inx_contact_record_capacity() * 2u) continue;
        InxParticleContactRecord contact = contact_records[record_index];
        if (!all((contact.identity == work.identity))) continue;
        if (contact.metadata.w != work.dispatch.w)
            continue;

        uint inx_contact_lifecycle = work.dispatch.x;
{continuation_context}
        state.{field('builtin.collision_hit')} =
            inx_contact_lifecycle == 2u ? 0u : 1u;
        state.{field('builtin.collision_point')} = contact.point_penetration.xyz;
        state.{field('builtin.collision_penetration')} =
            contact.point_penetration.w;
        state.{field('builtin.collision_normal')} = contact.normal_speed.xyz;
        state.{field('builtin.collision_relative_velocity')} =
            contact.relative_velocity.xyz;
        state.{field('builtin.collision_is_trigger')} = contact.metadata.x;
        state.{field('builtin.collision_material')} = contact.material;
        state.{field('builtin.collision_collider_id_low')} = contact.identity.z;
        state.{field('builtin.collision_collider_id_high')} = contact.identity.w;

        inx_stage_suspended = false;
        inx_continuation_resuspended = false;
        {{
{body}
        }}
        if ((pc.diagnostic_flags & 1u) != 0u) {{
            if (inx_contact_lifecycle == 0u)
                counters_words[7].add(1u);
            else if (inx_contact_lifecycle == 1u)
                counters_words[8].add(1u);
            else if (inx_contact_lifecycle == 2u)
                counters_words[9].add(1u);
        }}
        particle_alive = particle_alive && ({finite});
        if (!particle_alive) break;
    }}

    if (!particle_alive)
        state.lifecycle_flags &= ~INX_PARTICLE_ALIVE;
    states[particle_index] = state;
}}
"""


def _continuation_dispatch_slang(
    emitter: ParticleEmitterKernelIR,
    fields: tuple[tuple[str, TypeRef, str], ...],
    data_interface_layout: dict[str, Any],
    events,
    emitter_index: int,
    parameter_slots: Mapping[str, tuple[int, TypeRef]],
    continuation_lane_indices: Mapping[str, int],
    continuation_join_indices: Mapping[tuple[ParticleStage, str, str], int],
) -> str:
    collision_enabled = any(
        instruction.opcode == "collide_scene"
        for instruction in emitter.update.instructions
    )
    field_by_id = {stable_id: field for stable_id, _value_type, field in fields}

    def contact_field(stable_id: str) -> str:
        try:
            return field_by_id[stable_id]
        except KeyError as exc:
            raise GpuParticleCompileError(
                f"contact continuation requires particle attribute {stable_id!r}"
            ) from exc

    contact_validation = (
        """
    if (continuation_record_words[record_base + 10u].load()
        == INX_CONTINUATION_CONTEXT_CONTACT) {
        uint snapshot_base = inx_continuation_record_index * 28u;
        if (contact_continuation_snapshot_words[snapshot_base + 0u].load()
                != particle_index
            || contact_continuation_snapshot_words[snapshot_base + 1u].load()
                != particle_generation
            || contact_continuation_snapshot_words[snapshot_base + 23u].load()
                != continuation_record_words[record_base + 15u].load()) {
            continuation_counters_words[5].add(1u);
            inx_finish_continuation(
                inx_continuation_record_index, particle_index, lane_index
            );
            return;
        }
    }
"""
        if collision_enabled
        else ""
    )
    contact_restore = (
        f"""
    if (inx_continuation_context_kind == INX_CONTINUATION_CONTEXT_CONTACT) {{
        uint snapshot_base = inx_continuation_record_index * 28u;
        inx_continuation_context_identity_low =
            contact_continuation_snapshot_words[snapshot_base + 2u].load();
        inx_continuation_context_identity_high =
            contact_continuation_snapshot_words[snapshot_base + 3u].load();
        inx_continuation_context_lifetime = uint4(
            contact_continuation_snapshot_words[snapshot_base + 24u].load(),
            contact_continuation_snapshot_words[snapshot_base + 25u].load(),
            contact_continuation_snapshot_words[snapshot_base + 26u].load(),
            contact_continuation_snapshot_words[snapshot_base + 27u].load());
        state.{contact_field('builtin.collision_hit')} =
            inx_contact_lifecycle == 2u ? 0u : 1u;
        state.{contact_field('builtin.collision_point')} = float3(
            asfloat(contact_continuation_snapshot_words[snapshot_base + 4u].load()),
            asfloat(contact_continuation_snapshot_words[snapshot_base + 5u].load()),
            asfloat(contact_continuation_snapshot_words[snapshot_base + 6u].load()));
        state.{contact_field('builtin.collision_penetration')} =
            asfloat(contact_continuation_snapshot_words[snapshot_base + 7u].load());
        state.{contact_field('builtin.collision_normal')} = float3(
            asfloat(contact_continuation_snapshot_words[snapshot_base + 8u].load()),
            asfloat(contact_continuation_snapshot_words[snapshot_base + 9u].load()),
            asfloat(contact_continuation_snapshot_words[snapshot_base + 10u].load()));
        state.{contact_field('builtin.collision_relative_velocity')} = float3(
            asfloat(contact_continuation_snapshot_words[snapshot_base + 12u].load()),
            asfloat(contact_continuation_snapshot_words[snapshot_base + 13u].load()),
            asfloat(contact_continuation_snapshot_words[snapshot_base + 14u].load()));
        state.{contact_field('builtin.collision_material')} = float4(
            asfloat(contact_continuation_snapshot_words[snapshot_base + 16u].load()),
            asfloat(contact_continuation_snapshot_words[snapshot_base + 17u].load()),
            asfloat(contact_continuation_snapshot_words[snapshot_base + 18u].load()),
            asfloat(contact_continuation_snapshot_words[snapshot_base + 19u].load()));
        state.{contact_field('builtin.collision_is_trigger')} =
            contact_continuation_snapshot_words[snapshot_base + 20u].load();
        state.{contact_field('builtin.collision_collider_id_low')} =
            contact_continuation_snapshot_words[snapshot_base + 2u].load();
        state.{contact_field('builtin.collision_collider_id_high')} =
            contact_continuation_snapshot_words[snapshot_base + 3u].load();
    }}
"""
        if collision_enabled
        else ""
    )
    flow_by_stage = {
        (flow.lifecycle_stage, flow.flow_id): flow for flow in emitter.flows
    }
    function_by_stage = {
        KernelStage.INIT: emitter.init,
        KernelStage.UPDATE: emitter.update,
        KernelStage.CONTACT: emitter.contact,
        KernelStage.RENDERING: emitter.rendering,
    }
    cases = []
    for suspension in sorted(
        emitter.suspensions, key=lambda value: value.resume_program_counter
    ):
        flow = flow_by_stage[(suspension.lifecycle_stage, suspension.flow_id)]
        function = function_by_stage[flow.kernel_stage]
        runtime_lane = continuation_lane_indices[suspension.lane_stable_id]
        if suspension.resume_instruction_index < 0:
            body = ""
        else:
            if any(
                instruction.opcode == "event_payload"
                for instruction in function.instructions[
                    suspension.resume_instruction_index :
                ]
            ):
                raise GpuParticleCompileError(
                    "GPU Event Payload values cannot remain live across Wait; "
                    "copy the value into a particle attribute first"
                )
            compiler = _StageCompiler(
                emitter,
                fields,
                data_interface_layout,
                events,
                emitter_index,
                parameter_slots=parameter_slots,
                continuation_lane_indices=continuation_lane_indices,
                continuation_join_indices=continuation_join_indices,
                existing_continuation_lane=runtime_lane,
            )
            body = compiler.compile_resume(function, flow, suspension)
        finite = _finite_state_check(function, fields)
        if suspension.lifecycle_stage is ParticleStage.INIT:
            other_init_lanes = sorted(
                {
                    continuation_lane_indices[item.lane_stable_id]
                    for item in emitter.suspensions
                    if item.lifecycle_stage is ParticleStage.INIT
                    and continuation_lane_indices[item.lane_stable_id] != runtime_lane
                }
            )
            pending_guard = "".join(
                f" && !inx_continuation_lane_pending(particle_index, {index}u)"
                for index in other_init_lanes
            )
            completion = (
                "            if (!inx_continuation_resuspended"
                f"{pending_guard}) state.lifecycle_flags |= INX_PARTICLE_INIT_COMPLETE;"
            )
        elif suspension.lifecycle_stage is ParticleStage.RENDERING:
            completion = (
                "            if (!inx_continuation_resuspended) "
                "state.rendering_resume_step = pc.simulation_step;"
            )
        elif suspension.lifecycle_stage is ParticleStage.EVENT:
            event_index = next(
                index
                for index, event_type in enumerate(events.event_types)
                if event_type.stable_id == suspension.flow_id
            )
            event_type = events.event_types[event_index]
            prefix = _event_state_prefix(event_index)
            head_field = next(
                field
                for stable_id, _type, field in fields
                if stable_id == f"{prefix}.head"
            )
            active_field = next(
                field
                for stable_id, _type, field in fields
                if stable_id == f"{prefix}.active"
            )
            other_lanes = sorted(
                {
                    continuation_lane_indices[item.lane_stable_id]
                    for item in emitter.suspensions
                    if item.lifecycle_stage is ParticleStage.EVENT
                    and item.flow_id == suspension.flow_id
                    and item.lane_stable_id != suspension.lane_stable_id
                }
            )
            pending_guard = "".join(
                f" && !inx_continuation_lane_pending(particle_index, {lane}u)"
                for lane in other_lanes
            )
            completion = (
                "            if (!inx_continuation_resuspended"
                f"{pending_guard}) {{ state.{active_field} = 0u; "
                f"state.{head_field} = (state.{head_field} + 1u) % "
                f"{event_type.queue_capacity}u; }}"
            )
        elif suspension.lifecycle_stage in {
            ParticleStage.COLLISION_ENTER,
            ParticleStage.COLLISION_STAY,
            ParticleStage.COLLISION_EXIT,
        }:
            completion = "            // Contact invocation completed independently."
        else:
            completion = (
                "            if (!inx_continuation_resuspended) "
                "state.update_resume_step = pc.simulation_step;"
            )
        cases.append(
            f"""        case {suspension.resume_program_counter}u: {{
{body}
            particle_alive = particle_alive && ({finite});
{completion}
            break;
        }}"""
        )
    prelude = _shader_prelude(
        fields,
        emitter.random_seed,
        data_interface_layout,
        parameter_slots,
        emitter_index,
        continuation_dispatch=True,
        contact_enabled=collision_enabled,
    )
    bindings = _continuation_bindings_slang(5, contact_context=collision_enabled)
    switch_cases = "\n".join(cases)
    return (
        prelude
        + bindings
        + f"""
void inx_finish_continuation(uint record_index, uint particle_index, uint lane_index) {{
    uint base = inx_continuation_record_base(record_index);
    bool uses_lane_slot = continuation_record_words[base + 10u].load() == 0u;
    if (uses_lane_slot
        && particle_index < continuation_counters_words[17].load()
        && lane_index < continuation_counters_words[14].load()) {{
        uint lane_slot = particle_index * continuation_counters_words[14].load() + lane_index;
        continuation_lane_slots[lane_slot].compareExchange(record_index + 1u, 0u);
    }}
    inx_continuation_push_free(record_index);
}}

[shader("compute")][numthreads(256, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_thread_id : SV_GroupThreadID,
          uint group_index : SV_GroupIndex) {{
    inx_dispatch_id = dispatch_id;
    inx_group_thread_id = group_thread_id;
    inx_group_index = group_index;
    uint ready_index = inx_continuation_linear_index();
    if (ready_index >= continuation_counters_words[3].load()) return;
    uint inx_continuation_record_index = continuation_ready_records[ready_index].load();
    if (inx_continuation_record_index >= pc.continuation_capacity) return;
    uint record_base = inx_continuation_record_base(inx_continuation_record_index);
    uint particle_index = continuation_record_words[record_base + 0u].load();
    uint particle_generation = continuation_record_words[record_base + 1u].load();
    uint record_program_generation = continuation_record_words[record_base + 2u].load();
    uint resume_program_counter = continuation_record_words[record_base + 3u].load();
    uint lane_index = continuation_record_words[record_base + 7u].load();
    uint inx_continuation_record_branch_token = continuation_record_words[record_base + 8u].load();
    uint inx_continuation_record_join_index = continuation_record_words[record_base + 9u].load();
    if (record_program_generation != pc.continuation_program_generation
        || particle_index >= pc.capacity
        || lane_index >= pc.continuation_lane_count
        || (states[particle_index].lifecycle_flags & INX_PARTICLE_ALIVE) == 0u
        || states[particle_index].spawn_generation != particle_generation) {{
        continuation_counters_words[5].add(1u);
        inx_finish_continuation(
            inx_continuation_record_index, particle_index, lane_index
        );
        return;
    }}
    if (!inx_current_emitter_playing()) {{
        if (!inx_continuation_append_active(inx_continuation_record_index)) {{
            continuation_counters_words[4].add(1u);
            inx_finish_continuation(
                inx_continuation_record_index, particle_index, lane_index
            );
        }}
        return;
    }}
{contact_validation}

    uint previous_lifecycle_flags = states[particle_index].lifecycle_flags.or(INX_PARTICLE_CONTINUATION_LOCK);
    if ((previous_lifecycle_flags & INX_PARTICLE_CONTINUATION_LOCK) != 0u) {{
        if (!inx_continuation_append_active(inx_continuation_record_index)) {{
            continuation_counters_words[4].add(1u);
            inx_finish_continuation(
                inx_continuation_record_index, particle_index, lane_index
            );
        }}
        return;
    }}
    DeviceMemoryBarrier();

    ParticleState state = states[particle_index];
    inx_continuation_context_kind = continuation_record_words[record_base + 10u].load();
    uint inx_contact_lifecycle = continuation_record_words[record_base + 14u].load();
    inx_continuation_context_lifecycle = inx_contact_lifecycle;
    inx_continuation_context_generation = continuation_record_words[record_base + 15u].load();
    inx_continuation_context_record_index = INX_CONTINUATION_INVALID_INDEX;
{contact_restore}
    bool particle_alive = true;
    bool inx_stage_suspended = false;
    bool inx_continuation_resuspended = false;
    switch (resume_program_counter) {{
{switch_cases}
        default:
            continuation_counters_words[5].add(1u);
            break;
    }}
    state.lifecycle_flags = particle_alive
        ? (state.lifecycle_flags | INX_PARTICLE_CONTINUATION_LOCK)
        : INX_PARTICLE_CONTINUATION_LOCK;
    states[particle_index] = state;
    DeviceMemoryBarrier();
    states[particle_index].lifecycle_flags.and(~INX_PARTICLE_CONTINUATION_LOCK);
    if (!inx_continuation_resuspended) {{
        inx_finish_continuation(
            inx_continuation_record_index, particle_index, lane_index
        );
        continuation_counters_words[7].add(1u);
    }} else {{
        continuation_counters_words[6].add(1u);
    }}
}}
"""
    )


def _continuation_source(
    emitter: ParticleEmitterKernelIR,
    fields: tuple[tuple[str, TypeRef, str], ...],
    data_interface_layout: dict[str, Any],
    events,
    emitter_index: int,
    parameter_slots: Mapping[str, tuple[int, TypeRef]],
    continuation_lane_indices: Mapping[str, int],
    continuation_join_indices: Mapping[tuple[ParticleStage, str, str], int],
) -> GpuParticleContinuationSource | None:
    if not emitter.suspensions:
        return None
    if not continuation_lane_indices:
        raise GpuParticleCompileError(
            "GPU continuation has no statically bounded execution lanes"
        )
    join_count = sum(len(flow.joins) for flow in emitter.flows)
    return GpuParticleContinuationSource(
        64,
        len(continuation_lane_indices),
        join_count,
        _continuation_prepare_slang(),
        _continuation_classify_slang(),
        _continuation_dispatch_slang(
            emitter,
            fields,
            data_interface_layout,
            events,
            emitter_index,
            parameter_slots,
            continuation_lane_indices,
            continuation_join_indices,
        ),
    )


def _bootstrap_main(event_type_count: int) -> str:
    return """
[shader("compute")][numthreads(256, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_thread_id : SV_GroupThreadID,
          uint group_index : SV_GroupIndex) {
    inx_dispatch_id = dispatch_id;
    inx_group_thread_id = group_thread_id;
    inx_group_index = group_index;
    uint index = inx_dispatch_id.x;
    if (index < INX_EVENT_COUNTER_COUNTu) counters_words[13u + index].store(0u);
    if (index >= pc.capacity) return;
    states[index].lifecycle_flags = 0u;
    states[index].spawn_generation = 0u;
    states[index].update_resume_step = 0xffffffffu;
    states[index].rendering_resume_step = 0xffffffffu;
    free_slots[index].store(index);
    if (index == 0u) {
        counters_words[0].store(pc.capacity);
        counters_words[1].store(0u);
        counters_words[2].store(0u);
        counters_words[3].store(0u);
        counters_words[4].store(0u);
        counters_words[5].store(0u);
        counters_words[6].store(0u);
        counters_words[7].store(0u);
        counters_words[8].store(0u);
        counters_words[9].store(0u);
        counters_words[10].store(0u);
        counters_words[11].store(0u);
        counters_words[12].store(0u);
        indirect_args_words[0].store(6u);
        indirect_args_words[1].store(0u);
        indirect_args_words[2].store(0u);
        indirect_args_words[3].store(0u);
        alive_control_words[0u + 0].store(0u);
        alive_control_words[0u + 1].store(0u);
        alive_dispatch_args[0] = uint4(0u, 1u, 1u, 0u);
        alive_dispatch_args[1] = uint4(0u, 1u, 1u, 0u);
    }
}
""".replace(
        "INX_EVENT_COUNTER_COUNT", str(event_type_count * 3)
    )


def _init_main(
    body: str,
    emitter: ParticleEmitterKernelIR,
    fields: tuple[tuple[str, TypeRef, str], ...],
) -> str:
    id_field = next(field for stable, _type, field in fields if stable == "builtin.id")
    finite = _finite_state_check(emitter.init, fields)
    return f"""
[shader("compute")][numthreads(256, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_thread_id : SV_GroupThreadID,
          uint group_index : SV_GroupIndex) {{
    inx_dispatch_id = dispatch_id;
    inx_group_thread_id = group_thread_id;
    inx_group_index = group_index;
    uint invocation = inx_dispatch_id.x;
    uint group_first_invocation = invocation - inx_group_index;
    if (inx_group_index == 0u) {{
        uint authoritative_spawn_count = pc.reserved != 0u
            ? pc.invocation_count
            : emitter_spawn[0].spawn_count;
        uint requested_count = 0u;
        // Spawn Prepare is the authority for this frame. Rechecking mutable
        // play/simulation state here can discard a burst that was already
        // accepted and encoded into the indirect dispatch. Portable hosts
        // without Spawn Prepare explicitly select the push-constant schedule.
        if (group_first_invocation < authoritative_spawn_count) {{
            requested_count = min(
                uint3(256, 1, 1).x,
                authoritative_spawn_count - group_first_invocation);
        }}
        inx_particle_init_accepted_count = inx_reserve_free_block(
            requested_count, inx_particle_init_old_free_count);
        counters_words[3].add(inx_particle_init_accepted_count);
        uint dropped_count = requested_count - inx_particle_init_accepted_count;
        if (dropped_count > 0u)
            counters_words[2].add(dropped_count);
    }}
    GroupMemoryBarrierWithGroupSync();
    if (inx_group_index >= inx_particle_init_accepted_count) return;
    uint particle_index = free_slots[
        inx_particle_init_old_free_count - 1u - inx_group_index].load();
    ParticleState state = states[particle_index];
    state.lifecycle_flags = INX_PARTICLE_ALIVE;
    state.update_resume_step = 0xffffffffu;
    state.rendering_resume_step = 0xffffffffu;
    uint authoritative_spawn_base_id = pc.reserved != 0u
        ? pc.spawn_base_id
        : emitter_spawn[0].spawn_base_id;
    uint authoritative_spawn_generation = pc.reserved != 0u
        ? pc.spawn_generation
        : emitter_spawn[0].spawn_generation;
    uint particle_id = authoritative_spawn_base_id + invocation;
    state.{id_field} = particle_id;
    state.spawn_generation = authoritative_spawn_generation + uint(particle_id < authoritative_spawn_base_id);
    bool particle_alive = true;
    bool inx_stage_suspended = false;
{body}
    bool initialized_state_finite = ({finite});
    particle_alive = particle_alive && initialized_state_finite;
    if (!initialized_state_finite) counters_words[2].add(1u);
    if (!inx_stage_suspended) state.lifecycle_flags |= INX_PARTICLE_INIT_COMPLETE;
    // Init only consumes free slots. Returning a rejected slot here could
    // overwrite a different workgroup's reservation before it reads the slot.
    // Update owns reclamation after this dispatch completes, including when
    // rebuilding an alive list with a full-capacity scan after migration.
    state.lifecycle_flags = particle_alive ? state.lifecycle_flags : INX_PARTICLE_RECYCLE_PENDING;
    states[particle_index] = state;
    if (pc.use_alive_list != 0u && !inx_append_alive(pc.alive_read_slot, particle_index)) {{
        state.lifecycle_flags = INX_PARTICLE_RECYCLE_PENDING;
        states[particle_index] = state;
        counters_words[2].add(1u);
    }}
}}
"""


def _alive_compact_tail(candidate: str, particle_index: str) -> str:
    return f"""
    uint inx_alive_output = inx_reserve_active(alive_control_words[pc.alive_write_slot], {candidate});
    if ({candidate})
        inx_store_alive(pc.alive_write_slot, inx_alive_output, {particle_index});
"""


def _update_main(
    body: str,
    emitter: ParticleEmitterKernelIR,
    fields: tuple[tuple[str, TypeRef, str], ...],
) -> str:
    finite = _finite_state_check(emitter.update, fields)
    alive_compact = _alive_compact_tail(
        "inx_particle_active_candidate", "particle_index"
    )
    return f"""
[shader("compute")][numthreads(256, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_thread_id : SV_GroupThreadID,
          uint group_index : SV_GroupIndex) {{
    inx_dispatch_id = dispatch_id;
    inx_group_thread_id = group_thread_id;
    inx_group_index = group_index;
    uint invocation = inx_dispatch_id.x;
    uint input_count = pc.use_alive_list != 0u
        ? inx_alive_count(pc.alive_read_slot)
        : pc.capacity;
    bool inx_particle_active_candidate = invocation < input_count;
    uint particle_index = inx_particle_active_candidate
        ? (pc.use_alive_list != 0u
            ? inx_alive_index(pc.alive_read_slot, invocation)
            : invocation)
        : 0u;
    ParticleState state = {{}};
    bool particle_alive = false;
    bool particle_was_alive = false;
    bool particle_pending_recycle = false;
    bool inx_stage_suspended = false;
    if (inx_particle_active_candidate) {{
        state = states[particle_index];
        particle_alive = (state.lifecycle_flags & INX_PARTICLE_ALIVE) != 0u;
        particle_was_alive = particle_alive;
        particle_pending_recycle = (state.lifecycle_flags & INX_PARTICLE_RECYCLE_PENDING) != 0u;
        bool run_update = particle_alive
            && (state.lifecycle_flags & INX_PARTICLE_INIT_COMPLETE) != 0u
            && simulation_control[0].simulation_allowed != 0u
            && inx_current_emitter_playing();
        if (run_update) {{
{body}
            particle_alive = particle_alive && ({finite});
        }}
        state.lifecycle_flags = particle_alive ? state.lifecycle_flags : 0u;
        states[particle_index] = state;
        if (!particle_alive && (particle_was_alive || particle_pending_recycle || pc.use_alive_list != 0u))
            inx_push_free(particle_index);
    }}
    inx_particle_active_candidate = inx_particle_active_candidate && particle_alive;
{alive_compact}
}}
"""


def _render_reset_main() -> str:
    return """
[shader("compute")][numthreads(256, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_thread_id : SV_GroupThreadID,
          uint group_index : SV_GroupIndex) {
    inx_dispatch_id = dispatch_id;
    inx_group_thread_id = group_thread_id;
    inx_group_index = group_index;
    if (inx_dispatch_id.x != 0u) return;
    if ((pc.diagnostic_flags & 8u) != 0u)
        alive_control_words[0u + pc.alive_write_slot].store(0u);
    uint alive_count = pc.use_alive_list != 0u
        ? inx_alive_count(pc.alive_read_slot)
        : pc.capacity;
    alive_dispatch_args[pc.alive_read_slot] = uint4(
        (alive_count + 255u) / 256u, 1u, 1u, 0u);
    if ((pc.diagnostic_flags & 2u) != 0u) {
        counters_words[4].store(0u);
        counters_words[5].store(0u);
        counters_words[6].store(0u);
        counters_words[7].store(0u);
        counters_words[8].store(0u);
        counters_words[9].store(0u);
        counters_words[10].store(0u);
        counters_words[11].store(0u);
        counters_words[12].store(0u);
    }
    if (simulation_control[0].simulation_allowed == 0u) return;
    counters_words[1].store(0u);
    indirect_args_words[0].store(6u);
    indirect_args_words[1].store(0u);
    indirect_args_words[2].store(0u);
    indirect_args_words[3].store(0u);
}
"""


def _render_instance_write(
    exports: dict[str, str], *, output_index: str, particle_index: str
) -> str:
    position = exports["builtin.position"]
    size = exports["builtin.size"]
    color = exports["builtin.color"]
    rotation = exports["builtin.rotation"]
    age = exports["builtin.age"]
    lifetime = exports["builtin.lifetime"]
    orientation = exports.get("builtin.orientation", "float3(0.0)")
    scale = exports.get("builtin.scale", "float3(1.0)")
    particle_id = exports["builtin.id"]
    ribbon_strip_id = exports.get("builtin.ribbon_strip_id", "0u")
    ribbon_order = exports.get("builtin.ribbon_order", particle_id)
    ribbon_break = exports.get("builtin.ribbon_break", "false")
    flipbook_frame = exports.get("builtin.flipbook_frame", "0.0")
    velocity = exports["builtin.velocity"]
    world_position = (
        f"(mul(transforms.simulation_to_world, float4({position}, 1.0))).xyz"
    )
    world_velocity = (
        f"(mul(transforms.simulation_to_world, float4({velocity}, 0.0))).xyz"
    )
    world_scale = "float3(length(transpose(transforms.simulation_to_world)[0].xyz), length(transpose(transforms.simulation_to_world)[1].xyz), length(transpose(transforms.simulation_to_world)[2].xyz))"
    return f"""
            ParticleRenderInstance previous_instance = instances[{particle_index}];
            bool history_valid = previous_instance.ribbon_data.w == {particle_id} &&
                asuint(previous_instance.previous_position_history.w) == state.spawn_generation;
            float visibility_radius = abs({size}) * max(
                max(abs((({scale}) * {world_scale}).x), abs((({scale}) * {world_scale}).y)),
                abs((({scale}) * {world_scale}).z)) * 1.41421356237;
            instances[{particle_index}].position_size = float4({world_position}, {size});
            visibility[{particle_index}].position_radius = float4({world_position}, visibility_radius);
            instances[{particle_index}].color = {color};
            instances[{particle_index}].rotation_custom = float4({rotation}, {orientation});
            float normalized_age = clamp(({age}) / max(({lifetime}), 0.000001), 0.0, 1.0);
            instances[{particle_index}].scale_custom = float4(({scale}) * {world_scale}, normalized_age);
            instances[{particle_index}].ribbon_data = uint4(
                {ribbon_strip_id}, {ribbon_order}, ({ribbon_break}) ? 1u : 0u, {particle_id});
            instances[{particle_index}].custom_data = float4({flipbook_frame}, {world_velocity});
            instances[{particle_index}].previous_position_history = float4(
                history_valid ? previous_instance.position_size.xyz : {world_position},
                asfloat(state.spawn_generation));
            render_indices[{output_index}].store({particle_index});
"""


def _render_compact_tail(instance_write: str) -> str:
    return f"""
    uint output_index = inx_reserve_visible(counters_words[1], indirect_args_words[1],
                                            inx_particle_render_candidate, pc.capacity);
    if (inx_particle_render_candidate && output_index < pc.capacity) {{
{instance_write}
    }}
"""


def _fused_compact_tail(instance_write: str) -> str:
    return _alive_compact_tail(
        "inx_particle_active_candidate", "particle_index"
    ) + _render_compact_tail(instance_write)


def _rendering_finite(exports: dict[str, str]) -> str:
    return " && ".join(
        (
            _finite_expression(exports["builtin.position"], TypeRef(ValueType.VEC3)),
            _finite_expression(exports["builtin.size"], TypeRef(ValueType.F32)),
            _finite_expression(exports["builtin.color"], TypeRef(ValueType.COLOR)),
            _finite_expression(exports["builtin.rotation"], TypeRef(ValueType.F32)),
            _finite_expression(exports["builtin.age"], TypeRef(ValueType.F32)),
            _finite_expression(exports["builtin.lifetime"], TypeRef(ValueType.F32)),
            _finite_expression(
                exports.get("builtin.orientation", "float3(0.0)"),
                TypeRef(ValueType.VEC3),
            ),
            _finite_expression(
                exports.get("builtin.scale", "float3(1.0)"), TypeRef(ValueType.VEC3)
            ),
            _finite_expression(
                exports.get("builtin.flipbook_frame", "0.0"), TypeRef(ValueType.F32)
            ),
        )
    )


def _render_export_snapshots(
    exports: dict[str, str],
) -> tuple[str, str, dict[str, str]]:
    export_types = (
        ("builtin.position", "float3", "float3(0.0)"),
        ("builtin.velocity", "float3", "float3(0.0)"),
        ("builtin.size", "float", "0.0"),
        ("builtin.color", "float4", "float4(0.0)"),
        ("builtin.rotation", "float", "0.0"),
        ("builtin.age", "float", "0.0"),
        ("builtin.lifetime", "float", "0.0"),
        ("builtin.orientation", "float3", "float3(0.0)"),
        ("builtin.scale", "float3", "float3(1.0)"),
        ("builtin.id", "uint", "0u"),
        ("builtin.ribbon_strip_id", "uint", "0u"),
        ("builtin.ribbon_order", "uint", "0u"),
        ("builtin.ribbon_break", "bool", "false"),
        ("builtin.flipbook_frame", "float", "0.0"),
    )
    declarations = []
    assignments = []
    snapshots = {}
    for stable_id, storage_type, default in export_types:
        expression = exports.get(stable_id)
        if expression is None:
            continue
        name = f"inx_render_export_{stable_id.removeprefix('builtin.')}"
        declarations.append(f"    {storage_type} {name} = {default};")
        assignments.append(f"                {name} = {expression};")
        snapshots[stable_id] = name
    return "\n".join(declarations), "\n".join(assignments), snapshots


def _rendering_main(body: str, exports: dict[str, str]) -> str:
    finite = _rendering_finite(exports)
    snapshot_declarations, snapshot_assignments, snapshot_exports = (
        _render_export_snapshots(exports)
    )
    instance_write = _render_instance_write(
        snapshot_exports,
        output_index="output_index",
        particle_index="particle_index",
    )
    compact_tail = _render_compact_tail(instance_write)
    return f"""
[shader("compute")][numthreads(256, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_thread_id : SV_GroupThreadID,
          uint group_index : SV_GroupIndex) {{
    inx_dispatch_id = dispatch_id;
    inx_group_thread_id = group_thread_id;
    inx_group_index = group_index;
    uint invocation = inx_dispatch_id.x;
    uint input_count = pc.use_alive_list != 0u
        ? inx_alive_count(pc.alive_read_slot)
        : pc.capacity;
    uint particle_index = invocation < input_count
        ? (pc.use_alive_list != 0u
            ? inx_alive_index(pc.alive_read_slot, invocation)
            : invocation)
        : 0u;
    bool inx_particle_render_candidate =
        simulation_control[0].simulation_allowed != 0u
        && invocation < input_count;
    ParticleState state = {{}};
{snapshot_declarations}
    bool particle_alive = false;
    bool inx_stage_suspended = false;
    if (inx_particle_render_candidate) {{
        state = states[particle_index];
        inx_particle_render_candidate =
            (state.lifecycle_flags & INX_PARTICLE_ALIVE) != 0u
            && (state.lifecycle_flags & INX_PARTICLE_INIT_COMPLETE) != 0u;
        if (inx_particle_render_candidate) {{
            particle_alive = true;
{body}
            particle_alive = particle_alive && ({finite});
            if (particle_alive) {{
{snapshot_assignments}
            }}
            if (!particle_alive) {{
                state.lifecycle_flags = 0u;
                states[particle_index] = state;
            }}
        }}
    }}
    inx_particle_render_candidate = inx_particle_render_candidate && particle_alive;
{compact_tail}
}}
"""


def _update_rendering_fused_main(
    update_body: str,
    rendering_body: str,
    emitter: ParticleEmitterKernelIR,
    fields: tuple[tuple[str, TypeRef, str], ...],
    exports: dict[str, str],
    *,
    update_state_write: bool,
) -> str:
    update_finite = _finite_state_check(emitter.update, fields)
    render_finite = _rendering_finite(exports)
    snapshot_declarations, snapshot_assignments, snapshot_exports = (
        _render_export_snapshots(exports)
    )
    instance_write = _render_instance_write(
        snapshot_exports,
        output_index="output_index",
        particle_index="particle_index",
    )
    compact_tail = _fused_compact_tail(instance_write)
    state_commit = "states[particle_index] = state;" if update_state_write else ""
    return f"""
[shader("compute")][numthreads(256, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_thread_id : SV_GroupThreadID,
          uint group_index : SV_GroupIndex) {{
    inx_dispatch_id = dispatch_id;
    inx_group_thread_id = group_thread_id;
    inx_group_index = group_index;
    uint invocation = inx_dispatch_id.x;
    uint input_count = pc.use_alive_list != 0u
        ? inx_alive_count(pc.alive_read_slot)
        : pc.capacity;
    bool inx_particle_active_candidate = invocation < input_count;
    uint particle_index = inx_particle_active_candidate
        ? (pc.use_alive_list != 0u
            ? inx_alive_index(pc.alive_read_slot, invocation)
            : invocation)
        : 0u;
    bool inx_particle_render_candidate = false;
    ParticleState state = {{}};
{snapshot_declarations}
    bool particle_alive = false;
    bool particle_was_alive = false;
    bool particle_pending_recycle = false;
    bool inx_stage_suspended = false;
    if (inx_particle_active_candidate) {{
        state = states[particle_index];
        particle_was_alive = (state.lifecycle_flags & INX_PARTICLE_ALIVE) != 0u;
        particle_pending_recycle = (state.lifecycle_flags & INX_PARTICLE_RECYCLE_PENDING) != 0u;
        particle_alive = particle_was_alive;
        inx_particle_render_candidate =
            particle_was_alive
            && (state.lifecycle_flags & INX_PARTICLE_INIT_COMPLETE) != 0u
            && simulation_control[0].simulation_allowed != 0u
            && inx_current_emitter_playing();
        if (inx_particle_render_candidate) {{
{update_body}
            particle_alive = particle_alive && ({update_finite});
            if (particle_alive) {{
                {state_commit}
{rendering_body}
                particle_alive = particle_alive && ({render_finite});
                if (particle_alive) {{
{snapshot_assignments}
                }}
            }}
        }}
        if (!particle_alive) {{
            state.lifecycle_flags = 0u;
            states[particle_index] = state;
            if (particle_was_alive || particle_pending_recycle || pc.use_alive_list != 0u)
                inx_push_free(particle_index);
        }}
    }}
    inx_particle_render_candidate = inx_particle_render_candidate && particle_alive;
    inx_particle_active_candidate = inx_particle_active_candidate && particle_alive;
{compact_tail}
}}
"""


def _finite_state_check(
    function: ParticleKernelFunction,
    fields: tuple[tuple[str, TypeRef, str], ...],
) -> str:
    schema = {stable: (value_type, field) for stable, value_type, field in fields}
    checks = []
    for stable_id in function.written_attributes:
        value_type, field = schema[stable_id]
        checks.append(_finite_expression(f"state.{field}", value_type))
    return " && ".join(checks) or "true"


def _function_has_state_effect(function: ParticleKernelFunction) -> bool:
    # State writes and kill decisions are the only eligible Update effects that
    # require publishing the local ParticleState before Rendering runs.
    return any(
        instruction.opcode in {"store_attribute", "kill_if"}
        for instruction in function.instructions
    )


def _finite_expression(expression: str, value_type: TypeRef) -> str:
    kind = value_type.value_type
    if kind in {ValueType.BOOL, ValueType.I32, ValueType.U32}:
        return "true"
    if kind in {
        ValueType.F32,
        ValueType.VEC2,
        ValueType.VEC3,
        ValueType.VEC4,
        ValueType.COLOR,
    }:
        return f"inx_finite({expression})"
    if kind is ValueType.MAT3:
        return " && ".join(f"inx_finite(({expression})[{index}])" for index in range(3))
    if kind is ValueType.MAT4:
        return " && ".join(f"inx_finite(({expression})[{index}])" for index in range(4))
    raise GpuParticleCompileError(f"GPU finite check does not support {kind.value}")


def _space_conversion(
    expression: str, result_type: TypeRef | None, immediate: dict[str, Any]
) -> str:
    if result_type is None or result_type.value_type is not ValueType.VEC3:
        raise GpuParticleCompileError("GPU space conversion requires float3")
    source = CoordinateSpace(immediate["from"])
    target = CoordinateSpace(immediate["to"])
    if source is target or CoordinateSpace.NONE in {source, target}:
        return expression
    matrices = {
        CoordinateSpace.EMITTER_LOCAL: (
            "transforms.emitter_to_world",
            "transforms.world_to_emitter",
        ),
        CoordinateSpace.SIMULATION: (
            "transforms.simulation_to_world",
            "transforms.world_to_simulation",
        ),
        CoordinateSpace.WORLD: (None, None),
    }
    try:
        source_to_world = matrices[source][0]
        world_to_target = matrices[target][1]
    except KeyError as error:
        raise GpuParticleCompileError(
            f"GPU space conversion {source.value} -> {target.value} is not supported"
        ) from error
    semantic = str(immediate.get("semantic") or "direction")
    if semantic == "direction":
        matrix = (
            f"mul({world_to_target}, {source_to_world})"
            if source_to_world and world_to_target
            else source_to_world or world_to_target
        )
        return f"mul(inx_rotation({matrix}), ({expression}))"
    homogeneous = "1.0" if semantic == "position" else "0.0"
    world = (
        f"mul({source_to_world}, float4({expression}, {homogeneous})).xyz"
        if source_to_world
        else expression
    )
    return (
        f"mul({world_to_target}, float4({world}, {homogeneous})).xyz"
        if world_to_target
        else world
    )


def _numeric_resize_slang(
    expression: str,
    source_type: TypeRef,
    target_type: TypeRef | None,
) -> str:
    if target_type is None:
        raise GpuParticleCompileError("numeric resize is missing its result type")
    dimensions = {
        ValueType.I32: 1,
        ValueType.U32: 1,
        ValueType.F32: 1,
        ValueType.VEC2: 2,
        ValueType.VEC3: 3,
        ValueType.VEC4: 4,
        ValueType.COLOR: 4,
    }
    try:
        source_dimension = dimensions[source_type.value_type]
        target_dimension = dimensions[target_type.value_type]
    except KeyError as exc:
        raise GpuParticleCompileError(
            "numeric resize only supports scalar and vector values"
        ) from exc

    if target_dimension == 1:
        value = expression if source_dimension == 1 else f"({expression}).x"
        if target_type.value_type is ValueType.F32 and source_type.value_type in {
            ValueType.I32,
            ValueType.U32,
        }:
            return f"float({value})"
        return value

    target_slang = _slang_type(target_type)
    if source_dimension == 1:
        scalar = expression
        if source_type.value_type in {ValueType.I32, ValueType.U32}:
            scalar = f"float({scalar})"
        return f"{target_slang}({scalar})"
    if source_dimension == target_dimension:
        return expression
    if source_dimension > target_dimension:
        return f"({expression}).{'xyzw'[:target_dimension]}"
    zero_tail = ", ".join("0.0" for _ in range(target_dimension - source_dimension))
    return f"{target_slang}({expression}, {zero_tail})"


def _parameter_load_slang(slot: int, value_type: TypeRef | None) -> str:
    if value_type is None:
        raise GpuParticleCompileError("parameter load is missing its result type")
    words = f"parameter_words[{int(slot)}]"
    kind = value_type.value_type
    if kind is ValueType.BOOL:
        return f"({words}.x != 0u)"
    if kind is ValueType.I32:
        return f"int({words}.x)"
    if kind is ValueType.U32:
        return f"{words}.x"
    if kind is ValueType.F32:
        return f"asfloat({words}.x)"
    swizzles = {
        ValueType.VEC2: "xy",
        ValueType.VEC3: "xyz",
        ValueType.VEC4: "xyzw",
        ValueType.COLOR: "xyzw",
    }
    swizzle = swizzles.get(kind)
    if swizzle is None:
        raise GpuParticleCompileError(f"GPU parameters do not support {kind.value!r}")
    return f"asfloat({words}.{swizzle})"


def _parameter_store_slang(slot: int, value_type: TypeRef, expression: str) -> str:
    words = f"parameter_words[{int(slot)}]"
    kind = value_type.value_type
    if kind is ValueType.BOOL:
        encoded = f"uint4(({expression}) ? 1u : 0u, 0u, 0u, 0u)"
    elif kind is ValueType.I32:
        encoded = f"uint4(uint({expression}), 0u, 0u, 0u)"
    elif kind is ValueType.U32:
        encoded = f"uint4({expression}, 0u, 0u, 0u)"
    elif kind is ValueType.F32:
        encoded = f"uint4(asuint({expression}), 0u, 0u, 0u)"
    elif kind is ValueType.VEC2:
        encoded = f"uint4(asuint({expression}), 0u, 0u)"
    elif kind is ValueType.VEC3:
        encoded = f"uint4(asuint({expression}), 0u)"
    elif kind in {ValueType.VEC4, ValueType.COLOR}:
        encoded = f"asuint({expression})"
    else:
        raise GpuParticleCompileError(
            f"GPU writable parameters do not support {kind.value!r}"
        )
    return f"{words} = {encoded};"


def _parameter_slot_width(value_type: TypeRef) -> int:
    kind = value_type.value_type
    if kind is ValueType.CURVE:
        return 1 + MAX_RAMP_KEYS * 2
    if kind is ValueType.GRADIENT:
        return 1 + MAX_RAMP_KEYS * 2
    return 1


def _parameter_slot_layout(
    parameters: tuple[KernelParameter, ...],
) -> tuple[dict[str, tuple[int, TypeRef]], int]:
    slots: dict[str, tuple[int, TypeRef]] = {}
    cursor = 0
    for parameter in parameters:
        slots[parameter.stable_id] = (cursor, parameter.value_type)
        cursor += _parameter_slot_width(parameter.value_type)
    return slots, cursor


def pack_gpu_particle_parameters(
    parameters: tuple[KernelParameter, ...],
    overrides: Mapping[str, Any] | None = None,
) -> tuple[int, ...]:
    """Pack graph parameters into a deterministic, fixed-width GPU ABI."""
    overrides = dict(overrides or {})
    known = {parameter.stable_id for parameter in parameters}
    unknown = set(overrides) - known
    if unknown:
        raise GpuParticleCompileError(
            f"particle parameter overrides reference unknown ids: {sorted(unknown)}"
        )
    words: list[int] = []
    for parameter in parameters:
        value = overrides.get(parameter.stable_id, parameter.default)
        kind = parameter.value_type.value_type
        slot_width = _parameter_slot_width(parameter.value_type)
        if kind is ValueType.CURVE:
            try:
                curve = AnimationCurve.from_dict(value)
            except (TypeError, ValueError) as exc:
                raise GpuParticleCompileError(
                    f"particle parameter {parameter.name!r} requires a Curve"
                ) from exc
            if curve.length > MAX_RAMP_KEYS:
                raise GpuParticleCompileError(
                    f"particle curve parameter {parameter.name!r} exceeds the {MAX_RAMP_KEYS}-key GPU parameter capacity; "
                    "use a literal curve or explicitly bake a reduced parameter curve"
                )
            encoded = [
                len(curve.keys),
                CURVE_WRAP_MODES.index(curve.pre_wrap),
                CURVE_WRAP_MODES.index(curve.post_wrap),
                0,
            ]
            keys = curve.keys
            for index, key in enumerate(keys):
                encoded.extend(
                    struct.unpack(
                        "<4I",
                        struct.pack(
                            "<4f",
                            key.time,
                            key.value,
                            key.in_tangent,
                            key.out_tangent,
                        ),
                    )
                )
                inverse = (
                    _curve_inverse_span(key, keys[index + 1])
                    if index + 1 < len(keys)
                    else 0.0
                )
                encoded.extend(
                    struct.unpack(
                        "<4I",
                        struct.pack(
                            "<4f",
                            key.in_weight,
                            key.out_weight,
                            float(int(key.weighted_mode) & 3),
                            inverse,
                        ),
                    )
                )
        elif kind is ValueType.GRADIENT:
            try:
                gradient = Gradient.from_dict(value)
            except (TypeError, ValueError) as exc:
                raise GpuParticleCompileError(
                    f"particle parameter {parameter.name!r} requires a Gradient"
                ) from exc
            encoded = [
                len(gradient.keys),
                GRADIENT_MODES.index(gradient.mode),
                0,
                0,
            ]
            for key in gradient.keys:
                encoded.extend(
                    struct.unpack(
                        "<4I",
                        struct.pack(
                            "<4f",
                            key.time,
                            key.color[0],
                            key.color[1],
                            key.color[2],
                        ),
                    )
                )
                encoded.extend(
                    struct.unpack(
                        "<4I",
                        struct.pack("<4f", key.color[3], 0.0, 0.0, 0.0),
                    )
                )
        elif kind is ValueType.TEXTURE2D:
            try:
                AssetReference.from_dict(value)
            except (TypeError, ValueError) as exc:
                raise GpuParticleCompileError(
                    f"particle parameter {parameter.name!r} requires an asset reference"
                ) from exc
            encoded = []
        elif kind is ValueType.MESH:
            if not is_component_ref_document(value, "SkinnedMeshRenderer"):
                if type(value) is dict and value.get("$type") == "component_ref":
                    raise GpuParticleCompileError(
                        f"particle Mesh parameter {parameter.name!r} requires a Mesh "
                        "asset or SkinnedMeshRenderer"
                    )
                try:
                    AssetReference.from_dict(value)
                except (TypeError, ValueError) as exc:
                    raise GpuParticleCompileError(
                        f"particle Mesh parameter {parameter.name!r} requires a Mesh "
                        "asset or SkinnedMeshRenderer"
                    ) from exc
            encoded = []
        elif kind is ValueType.BOOL:
            if type(value) is not bool:
                raise GpuParticleCompileError(
                    f"particle parameter {parameter.name!r} requires a bool"
                )
            encoded = [1 if value else 0]
        elif kind in {ValueType.I32, ValueType.U32}:
            if type(value) is not int:
                raise GpuParticleCompileError(
                    f"particle parameter {parameter.name!r} requires an integer"
                )
            encoded = [int(value) & 0xFFFFFFFF]
        else:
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
                raise GpuParticleCompileError(
                    f"particle parameter {parameter.name!r} has an invalid value"
                )
            encoded = [
                struct.unpack("<I", struct.pack("<f", float(item)))[0]
                for item in values
            ]
        expected_words = slot_width * 4
        if len(encoded) > expected_words:
            raise GpuParticleCompileError(
                f"particle parameter {parameter.name!r} exceeds its fixed GPU layout"
            )
        words.extend(encoded)
        words.extend([0] * (expected_words - len(encoded)))
    return tuple(words)


def pack_gpu_particle_parameter_updates(
    parameters: tuple[KernelParameter, ...],
    overrides: Mapping[str, Any],
    parameter_ids: tuple[str, ...],
) -> tuple[tuple[int, tuple[int, ...]], ...]:
    """Pack only explicitly authored parameters, in canonical ABI order.

    CPU overrides are not a mirror of GPU parameter state. Diffing a full CPU
    block cannot express writing the same value again after a GPU mutation.
    """
    slots, _ = _parameter_slot_layout(parameters)
    selected = set(parameter_ids)
    unknown = (selected | set(overrides)) - slots.keys()
    if unknown:
        raise GpuParticleCompileError(
            f"particle parameter updates reference unknown ids: {sorted(unknown)}"
        )
    updates = []
    for parameter in parameters:
        stable_id = parameter.stable_id
        if stable_id not in selected:
            continue
        if parameter.value_type.value_type in {ValueType.TEXTURE2D, ValueType.MESH}:
            raise GpuParticleCompileError(
                "particle resource parameters require a GPU binding rebuild"
            )
        value = overrides.get(stable_id, parameter.default)
        words = pack_gpu_particle_parameters((parameter,), {stable_id: value})
        updates.append((slots[stable_id][0] * 4, words))
    return tuple(updates)


def _storage_encode(expression: str, value_type: TypeRef) -> str:
    """Encode a logical value for the fixed std430 particle state ABI."""
    return (
        f"({expression} ? 1u : 0u)"
        if value_type.value_type is ValueType.BOOL
        else expression
    )


def _storage_decode(expression: str, value_type: TypeRef) -> str:
    return (
        f"({expression} != 0u)"
        if value_type.value_type is ValueType.BOOL
        else expression
    )


def _value_name(value_id: str, prefix: str = "") -> str:
    if not value_id.startswith("%") or not value_id[1:].isdigit():
        raise GpuParticleCompileError(f"invalid SSA value id {value_id!r}")
    return f"{prefix}v{value_id[1:]}"


def _slang_literal(value: Any, value_type: TypeRef | None) -> str:
    if value_type is None:
        raise GpuParticleCompileError("constant is missing its type")
    kind = value_type.value_type
    if kind is ValueType.BOOL:
        return "true" if value else "false"
    if kind is ValueType.I32:
        return str(int(value))
    if kind is ValueType.U32:
        return f"{int(value)}u"
    if kind is ValueType.F32:
        return _float_literal(value)
    component_count = {
        ValueType.VEC2: 2,
        ValueType.VEC3: 3,
        ValueType.VEC4: 4,
        ValueType.COLOR: 4,
        ValueType.MAT3: 9,
        ValueType.MAT4: 16,
    }.get(kind)
    if component_count is None:
        raise GpuParticleCompileError(f"GPU literal does not support {kind.value}")
    literal = (
        f"{_slang_type(value_type)}("
        + ", ".join(_float_literal(item) for item in value)
        + ")"
    )
    return (
        f"transpose({literal})" if kind in {ValueType.MAT3, ValueType.MAT4} else literal
    )


def _float_literal(value: Any) -> str:
    value = float(value)
    if not math.isfinite(value):
        bits = struct.unpack("<I", struct.pack("<f", value))[0]
        return f"asfloat(0x{bits:08x}u)"
    result = format(value, ".9g")
    if "." not in result and "e" not in result.lower():
        result += ".0"
    return result


def _vector_literal(values: Any, count: int) -> str:
    return f"float{count}(" + ", ".join(_float_literal(item) for item in values) + ")"


def _shape_kind(value: str) -> int:
    try:
        return {"point": 0, "sphere": 1, "box": 2, "cone": 3, "mesh": 4, "sdf": 5}[
            value
        ]
    except KeyError as exc:
        raise GpuParticleCompileError(f"unsupported particle shape {value!r}") from exc


__all__ = [
    "GpuParticleCompileError",
    "GpuParticleContinuationSource",
    "GpuParticleEmitterSource",
    "GpuParticleLowerer",
    "GpuParticleProgramSource",
    "build_gpu_particle_migration",
    "compile_gpu_particle_spirv",
    "decode_gpu_particle_target",
    "pack_gpu_particle_parameters",
    "pack_gpu_particle_parameter_updates",
    "validate_gpu_particle_spirv",
]
