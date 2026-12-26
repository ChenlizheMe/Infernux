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

    def decode(encoded: str | bytes, stage: str) -> bytes:
        if isinstance(encoded, bytes):
            return encoded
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
    if (simulation_control[0].simulation_allowed == 0u || (pc.diagnostic_flags & 16u) != 0u) return;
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
    custom0 = exports.get("builtin.custom0", "")
    custom1 = exports.get("builtin.custom1", "float4(0.0)")
    velocity = exports["builtin.velocity"]
    world_position = (
        f"(mul(transforms.simulation_to_world, float4({position}, 1.0))).xyz"
    )
    world_velocity = (
        f"(mul(transforms.simulation_to_world, float4({velocity}, 0.0))).xyz"
    )
    world_scale = "float3(length(transpose(transforms.simulation_to_world)[0].xyz), length(transpose(transforms.simulation_to_world)[1].xyz), length(transpose(transforms.simulation_to_world)[2].xyz))"
    custom_data_expr = custom0 if custom0 else f"float4({flipbook_frame}, {world_velocity})"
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
            instances[{particle_index}].custom_data = {custom_data_expr};
            instances[{particle_index}].custom_data1 = {custom1};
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
            _finite_expression(
                exports.get("builtin.custom0", "float4(0.0)"), TypeRef(ValueType.VEC4)
            ),
            _finite_expression(
                exports.get("builtin.custom1", "float4(0.0)"), TypeRef(ValueType.VEC4)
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
        ("builtin.custom0", "float4", "float4(0.0)"),
        ("builtin.custom1", "float4", "float4(0.0)"),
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


# Kernel parameter tuples are immutable publications shared by every update
# of one graph. Keep the layout beside its tuple so per-call setters do not
# rebuild it; the strong reference keeps the identity key unique.
_SLOT_LAYOUT_CACHE: dict[int, tuple[tuple, dict[str, tuple[int, TypeRef]]]] = {}
_SLOT_LAYOUT_CACHE_LIMIT = 256


def _shared_parameter_slots(
    parameters: tuple[KernelParameter, ...],
) -> dict[str, tuple[int, TypeRef]]:
    """Return a read-only slot table for *parameters*."""
    if type(parameters) is not tuple:
        return _parameter_slot_layout(parameters)[0]
    cached = _SLOT_LAYOUT_CACHE.get(id(parameters))
    if cached is not None and cached[0] is parameters:
        return cached[1]
    slots, _ = _parameter_slot_layout(parameters)
    if len(_SLOT_LAYOUT_CACHE) >= _SLOT_LAYOUT_CACHE_LIMIT:
        _SLOT_LAYOUT_CACHE.clear()
    _SLOT_LAYOUT_CACHE[id(parameters)] = (parameters, slots)
    return slots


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
    slots = _shared_parameter_slots(parameters)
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



from ._gpu_stage_compiler import (  # noqa: E402, F401
    _StageCompiler,
    _slang_curve_wrap,
    _slang_wrapped_curve_time,
    _slang_curve_segment,
    _curve_inverse_span,
    _slang_curve_sample,
    _slang_gradient_sample,
    _data_interface_layout,
    _texture_parameter_layout,
    _mesh_shape_instruction,
    _mesh_interface_layout,
    _volume_interface_layout,
    _attribute_fields,
    _STATE_STORAGE_LAYOUT,
    _state_attribute_layout,
    _align_up,
)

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
