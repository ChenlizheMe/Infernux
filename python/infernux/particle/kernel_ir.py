"""Portable typed SSA IR shared by particle execution backends."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import math
from typing import Any, Mapping

from infernux.graph.types import (
    PORTABLE_TYPE_SYSTEM,
    CoordinateSpace,
    TypeRef,
    ValueType,
)

from .hir import (
    ParticleEmitterHIR,
    ParticleEventSchedule,
    ParticleEventTypeHIR,
    ParticleProgramHIR,
    ParticleStage,
    ParticleStageHIR,
    ParticleSuspensionKind,
)
from .data_interface import (
    MeshResourceBinding,
    ParticleRuntimeResource,
    SdfVolume,
    VectorField,
    particle_runtime_resource_from_dict,
)
from .nodes import ATTRIBUTE_OPERATION_SPECS, particle_event_payload_port_id
from .kernel_semantics import (
    KernelCapability,
    KernelRuntimeContract,
    KernelSemanticError,
    KernelStage,
    validate_instruction_semantics,
)


KERNEL_IR_SCHEMA = "infernux.particle_kernel_ir"


class KernelCompileError(ValueError):
    pass


def _finish_decode(steps):
    """Synchronous readers use the same validation and ordering as frame-sliced loads."""
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


@dataclass(frozen=True)
class KernelSourceRef:
    node_uid: str = ""
    port_id: str = ""
    operation: str = ""
    source_name: str = ""
    line: int = 0
    column: int = 0
    end_line: int = 0
    end_column: int = 0

    def __post_init__(self) -> None:
        if not all(
            type(value) is str
            for value in (
                self.node_uid,
                self.port_id,
                self.operation,
                self.source_name,
            )
        ):
            raise KernelCompileError("kernel source fields must be strings")
        coordinates = (self.line, self.column, self.end_line, self.end_column)
        if any(type(value) is not int or value < 0 for value in coordinates):
            raise KernelCompileError(
                "kernel source coordinates must be non-negative integers"
            )
        if self.line == 0 and any(coordinates[1:]):
            raise KernelCompileError("kernel source coordinates require a start line")

    def describe(self) -> str:
        location = self.source_name
        if self.line:
            location = f"{location or '<particle-source>'}:{self.line}"
            if self.column:
                location += f":{self.column}"
        identity = self.node_uid + (f".{self.port_id}" if self.port_id else "")
        if identity:
            location += f"{' ' if location else ''}[{identity}]"
        return location

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_uid": self.node_uid,
            "port_id": self.port_id,
            "operation": self.operation,
            "source_name": self.source_name,
            "line": self.line,
            "column": self.column,
            "end_line": self.end_line,
            "end_column": self.end_column,
        }

    @classmethod
    def from_dict(cls, value: Any) -> "KernelSourceRef":
        _exact_dict(
            value,
            {
                "node_uid",
                "port_id",
                "operation",
                "source_name",
                "line",
                "column",
                "end_line",
                "end_column",
            },
            "kernel source",
        )
        if not all(
            type(value[name]) is str
            for name in ("node_uid", "port_id", "operation", "source_name")
        ):
            raise KernelCompileError("kernel source fields must be strings")
        return cls(
            value["node_uid"],
            value["port_id"],
            value["operation"],
            value["source_name"],
            value["line"],
            value["column"],
            value["end_line"],
            value["end_column"],
        )


@dataclass(frozen=True)
class KernelOperand:
    value_type: TypeRef
    value_id: str = ""
    literal: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.value_type, TypeRef):
            raise KernelCompileError("kernel operand requires a TypeRef")
        if type(self.value_id) is not str:
            raise KernelCompileError("kernel operand value_id must be a string")
        if bool(self.value_id) == (self.literal is not None):
            raise KernelCompileError("kernel operand requires exactly one value_id or literal")
        if not self.value_id:
            _finite_json(self.literal)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.value_type.to_dict(),
            "value_id": self.value_id,
            "literal": self.literal,
        }

    @classmethod
    def from_dict(cls, value: Any) -> "KernelOperand":
        _exact_dict(value, {"type", "value_id", "literal"}, "kernel operand")
        try:
            value_type = TypeRef.from_dict(value["type"])
        except (TypeError, ValueError) as exc:
            raise KernelCompileError("kernel operand type is invalid") from exc
        if type(value["value_id"]) is not str:
            raise KernelCompileError("kernel operand value_id must be a string")
        return cls(value_type, value["value_id"], value["literal"])


@dataclass(frozen=True)
class KernelInstruction:
    opcode: str
    result_id: str = ""
    result_type: TypeRef | None = None
    operands: tuple[KernelOperand, ...] = ()
    immediates: tuple[tuple[str, Any], ...] = ()
    capability: KernelCapability = KernelCapability.PORTABLE
    source: KernelSourceRef = KernelSourceRef()

    def __post_init__(self) -> None:
        if type(self.opcode) is not str or not self.opcode:
            raise KernelCompileError("kernel instruction opcode cannot be empty")
        if type(self.result_id) is not str:
            raise KernelCompileError("kernel instruction result_id must be a string")
        if bool(self.result_id) != (self.result_type is not None):
            raise KernelCompileError("kernel instruction result id and type must appear together")
        if self.result_type is not None and not isinstance(self.result_type, TypeRef):
            raise KernelCompileError("kernel instruction result type is invalid")
        if not all(isinstance(item, KernelOperand) for item in self.operands):
            raise KernelCompileError("kernel instruction operands are invalid")
        object.__setattr__(self, "capability", KernelCapability(self.capability))
        if not isinstance(self.source, KernelSourceRef):
            raise KernelCompileError("kernel instruction source map is invalid")
        names = [name for name, _value in self.immediates]
        if len(names) != len(set(names)) or any(type(name) is not str or not name for name in names):
            raise KernelCompileError("kernel instruction immediates require unique names")
        for _name, value in self.immediates:
            _finite_json(value)
        try:
            validate_instruction_semantics(
                self.opcode,
                self.result_type,
                tuple(operand.value_type for operand in self.operands),
                self.immediate_dict(),
                self.capability,
            )
        except KernelSemanticError as exc:
            raise KernelCompileError(str(exc)) from exc

    def immediate_dict(self) -> dict[str, Any]:
        return dict(self.immediates)

    def to_dict(self, *, include_source: bool = True) -> dict[str, Any]:
        result = {
            "opcode": self.opcode,
            "result_id": self.result_id,
            "result_type": self.result_type.to_dict() if self.result_type is not None else None,
            "operands": [operand.to_dict() for operand in self.operands],
            "immediates": [[name, value] for name, value in self.immediates],
            "capability": self.capability.value,
        }
        if include_source:
            result["source"] = self.source.to_dict()
        return result

    @classmethod
    def from_dict(cls, value: Any) -> "KernelInstruction":
        _exact_dict(
            value,
            {
                "opcode",
                "result_id",
                "result_type",
                "operands",
                "immediates",
                "capability",
                "source",
            },
            "kernel instruction",
        )
        if type(value["operands"]) is not list or type(value["immediates"]) is not list:
            raise KernelCompileError("kernel instruction operands and immediates must be arrays")
        result_type = None
        if value["result_type"] is not None:
            try:
                result_type = TypeRef.from_dict(value["result_type"])
            except (TypeError, ValueError) as exc:
                raise KernelCompileError("kernel instruction result type is invalid") from exc
        immediates = []
        for item in value["immediates"]:
            if type(item) is not list or len(item) != 2 or type(item[0]) is not str:
                raise KernelCompileError("kernel instruction immediate entries are invalid")
            immediates.append((item[0], item[1]))
        return cls(
            value["opcode"],
            value["result_id"],
            result_type,
            tuple(KernelOperand.from_dict(item) for item in value["operands"]),
            tuple(immediates),
            value["capability"],
            KernelSourceRef.from_dict(value["source"]),
        )


@dataclass(frozen=True)
class ParticleKernelFunction:
    stage: KernelStage
    instructions: tuple[KernelInstruction, ...]
    read_attributes: tuple[str, ...]
    written_attributes: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "stage", KernelStage(self.stage))
        if not all(isinstance(item, KernelInstruction) for item in self.instructions):
            raise KernelCompileError("kernel function instructions are invalid")
        if not all(type(item) is str for item in self.read_attributes + self.written_attributes):
            raise KernelCompileError("kernel function attribute summaries must contain strings")
        defined: set[str] = set()
        for instruction in self.instructions:
            try:
                validate_instruction_semantics(
                    instruction.opcode,
                    instruction.result_type,
                    tuple(operand.value_type for operand in instruction.operands),
                    instruction.immediate_dict(),
                    instruction.capability,
                    stage=self.stage,
                )
            except KernelSemanticError as exc:
                raise KernelCompileError(str(exc)) from exc
            for operand in instruction.operands:
                if operand.value_id and operand.value_id not in defined:
                    raise KernelCompileError(
                        f"kernel instruction {instruction.opcode!r} reads undefined SSA value {operand.value_id!r}"
                    )
            if instruction.result_id:
                if instruction.result_id in defined:
                    raise KernelCompileError(f"duplicate SSA result {instruction.result_id!r}")
                defined.add(instruction.result_id)
        object.__setattr__(self, "read_attributes", tuple(sorted(set(self.read_attributes))))
        object.__setattr__(self, "written_attributes", tuple(sorted(set(self.written_attributes))))

    def to_dict(self, *, include_source: bool = True) -> dict[str, Any]:
        return {
            "stage": self.stage.value,
            "instructions": [
                instruction.to_dict(include_source=include_source)
                for instruction in self.instructions
            ],
            "read_attributes": list(self.read_attributes),
            "written_attributes": list(self.written_attributes),
        }

    @classmethod
    def from_dict(cls, value: Any) -> "ParticleKernelFunction":
        return _finish_decode(cls._decode_steps(value))

    @classmethod
    def _decode_steps(cls, value):
        _exact_dict(
            value,
            {"stage", "instructions", "read_attributes", "written_attributes"},
            "kernel function",
        )
        for name in ("instructions", "read_attributes", "written_attributes"):
            if type(value[name]) is not list:
                raise KernelCompileError(f"kernel function {name} must be an array")
        if not all(type(item) is str for item in value["read_attributes"] + value["written_attributes"]):
            raise KernelCompileError("kernel function attribute summaries must contain strings")
        instructions = []
        for item in value["instructions"]:
            instructions.append(KernelInstruction.from_dict(item))
            if len(instructions) % 32 == 0:
                yield
        return cls(
            value["stage"],
            tuple(instructions),
            tuple(value["read_attributes"]),
            tuple(value["written_attributes"]),
        )


@dataclass(frozen=True)
class KernelExecutionLane:
    stable_id: str
    index: int
    parent_index: int
    source_node_uid: str
    source_port_id: str

    def __post_init__(self) -> None:
        if (
            type(self.stable_id) is not str
            or not self.stable_id
            or type(self.index) is not int
            or self.index < 0
            or type(self.parent_index) is not int
            or type(self.source_node_uid) is not str
            or not self.source_node_uid
            or type(self.source_port_id) is not str
        ):
            raise KernelCompileError("kernel execution lane is invalid")

    def to_dict(self, *, include_source: bool = True) -> dict[str, Any]:
        return {
            "stable_id": self.stable_id if include_source else "",
            "index": self.index,
            "parent_index": self.parent_index,
            "source_node_uid": self.source_node_uid if include_source else "",
            "source_port_id": self.source_port_id if include_source else "",
        }

    @classmethod
    def from_dict(cls, value: Any) -> "KernelExecutionLane":
        _exact_dict(
            value,
            {
                "stable_id",
                "index",
                "parent_index",
                "source_node_uid",
                "source_port_id",
            },
            "kernel execution lane",
        )
        return cls(
            value["stable_id"],
            value["index"],
            value["parent_index"],
            value["source_node_uid"],
            value["source_port_id"],
        )


@dataclass(frozen=True)
class KernelFlowBlock:
    source_node_uid: str
    lane_index: int
    instruction_begin: int
    instruction_end: int

    def __post_init__(self) -> None:
        if (
            type(self.source_node_uid) is not str
            or not self.source_node_uid
            or type(self.lane_index) is not int
            or self.lane_index < 0
            or type(self.instruction_begin) is not int
            or type(self.instruction_end) is not int
            or self.instruction_begin < 0
            or self.instruction_end < self.instruction_begin
        ):
            raise KernelCompileError("kernel flow block is invalid")

    def to_dict(self, *, include_source: bool = True) -> dict[str, Any]:
        return {
            "source_node_uid": self.source_node_uid if include_source else "",
            "lane_index": self.lane_index,
            "instruction_begin": self.instruction_begin,
            "instruction_end": self.instruction_end,
        }

    @classmethod
    def from_dict(cls, value: Any) -> "KernelFlowBlock":
        _exact_dict(
            value,
            {
                "source_node_uid",
                "lane_index",
                "instruction_begin",
                "instruction_end",
            },
            "kernel flow block",
        )
        return cls(
            value["source_node_uid"],
            value["lane_index"],
            value["instruction_begin"],
            value["instruction_end"],
        )


@dataclass(frozen=True)
class KernelJoinAll:
    source_node_uid: str
    input_lane_indices: tuple[int, ...]
    output_lane_index: int

    def __post_init__(self) -> None:
        if (
            type(self.source_node_uid) is not str
            or not self.source_node_uid
            or len(self.input_lane_indices) < 2
            or not all(type(value) is int and value >= 0 for value in self.input_lane_indices)
            or len(set(self.input_lane_indices)) != len(self.input_lane_indices)
            or type(self.output_lane_index) is not int
            or self.output_lane_index < 0
        ):
            raise KernelCompileError("kernel Join All descriptor is invalid")

    def to_dict(self, *, include_source: bool = True) -> dict[str, Any]:
        return {
            "source_node_uid": self.source_node_uid if include_source else "",
            "input_lane_indices": list(self.input_lane_indices),
            "output_lane_index": self.output_lane_index,
        }

    @classmethod
    def from_dict(cls, value: Any) -> "KernelJoinAll":
        _exact_dict(
            value,
            {"source_node_uid", "input_lane_indices", "output_lane_index"},
            "kernel Join All",
        )
        if type(value["input_lane_indices"]) is not list:
            raise KernelCompileError("kernel Join All input lanes must be an array")
        return cls(
            value["source_node_uid"],
            tuple(value["input_lane_indices"]),
            value["output_lane_index"],
        )


@dataclass(frozen=True)
class KernelLifecycleFlow:
    lifecycle_stage: ParticleStage
    kernel_stage: KernelStage
    flow_id: str
    entry_node_uid: str
    lanes: tuple[KernelExecutionLane, ...]
    blocks: tuple[KernelFlowBlock, ...]
    joins: tuple[KernelJoinAll, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "lifecycle_stage", ParticleStage(self.lifecycle_stage))
        object.__setattr__(self, "kernel_stage", KernelStage(self.kernel_stage))
        expected_kernel_stage = {
            ParticleStage.INIT: KernelStage.INIT,
            ParticleStage.UPDATE: KernelStage.UPDATE,
            ParticleStage.COLLISION_ENTER: KernelStage.CONTACT,
            ParticleStage.COLLISION_STAY: KernelStage.CONTACT,
            ParticleStage.COLLISION_EXIT: KernelStage.CONTACT,
            ParticleStage.EVENT: KernelStage.UPDATE,
            ParticleStage.RENDERING: KernelStage.RENDERING,
        }[self.lifecycle_stage]
        if self.kernel_stage is not expected_kernel_stage:
            raise KernelCompileError("kernel lifecycle flow targets the wrong function stage")
        if type(self.flow_id) is not str or (
            self.lifecycle_stage is ParticleStage.EVENT and not self.flow_id
        ):
            raise KernelCompileError("kernel lifecycle flow identity is invalid")
        if type(self.entry_node_uid) is not str or not self.entry_node_uid:
            raise KernelCompileError("kernel lifecycle flow entry cannot be empty")
        if not self.lanes or not all(isinstance(item, KernelExecutionLane) for item in self.lanes):
            raise KernelCompileError("kernel lifecycle flow requires execution lanes")
        if tuple(lane.index for lane in self.lanes) != tuple(range(len(self.lanes))):
            raise KernelCompileError("kernel execution lane indices must be dense")
        if len({lane.stable_id for lane in self.lanes}) != len(self.lanes):
            raise KernelCompileError("kernel execution lane identities must be unique")
        for lane in self.lanes:
            if lane.index == 0:
                if lane.parent_index != -1:
                    raise KernelCompileError("kernel root lane cannot have a parent")
            elif not 0 <= lane.parent_index < lane.index:
                raise KernelCompileError("kernel execution lane parent is invalid")
        if not self.blocks or not all(isinstance(item, KernelFlowBlock) for item in self.blocks):
            raise KernelCompileError("kernel lifecycle flow requires blocks")
        if len({block.source_node_uid for block in self.blocks}) != len(self.blocks):
            raise KernelCompileError("kernel flow block source nodes must be unique")
        if self.blocks[0].source_node_uid != self.entry_node_uid:
            raise KernelCompileError("kernel lifecycle flow root block is invalid")
        if any(not 0 <= block.lane_index < len(self.lanes) for block in self.blocks):
            raise KernelCompileError("kernel flow block lane is invalid")
        block_by_node = {block.source_node_uid: block for block in self.blocks}
        previous_end = None
        for block in self.blocks:
            if previous_end is not None and block.instruction_begin < previous_end:
                raise KernelCompileError(
                    "kernel flow instruction ranges do not follow block order"
                )
            previous_end = block.instruction_end
        if not all(isinstance(item, KernelJoinAll) for item in self.joins):
            raise KernelCompileError("kernel lifecycle Join All metadata is invalid")
        if len({join.source_node_uid for join in self.joins}) != len(self.joins):
            raise KernelCompileError("kernel lifecycle Join All nodes must be unique")
        for join in self.joins:
            block = block_by_node.get(join.source_node_uid)
            if block is None or block.lane_index != join.output_lane_index:
                raise KernelCompileError("kernel Join All output block is inconsistent")
            if any(value >= len(self.lanes) for value in join.input_lane_indices):
                raise KernelCompileError("kernel Join All input lane is invalid")
            if join.output_lane_index >= len(self.lanes):
                raise KernelCompileError("kernel Join All output lane is invalid")

    def to_dict(self, *, include_source: bool = True) -> dict[str, Any]:
        return {
            "lifecycle_stage": self.lifecycle_stage.value,
            "kernel_stage": self.kernel_stage.value,
            "flow_id": self.flow_id,
            "entry_node_uid": self.entry_node_uid if include_source else "",
            "lanes": [
                lane.to_dict(include_source=include_source) for lane in self.lanes
            ],
            "blocks": [
                block.to_dict(include_source=include_source) for block in self.blocks
            ],
            "joins": [
                join.to_dict(include_source=include_source) for join in self.joins
            ],
        }

    @classmethod
    def from_dict(cls, value: Any) -> "KernelLifecycleFlow":
        _exact_dict(
            value,
            {
                "lifecycle_stage",
                "kernel_stage",
                "flow_id",
                "entry_node_uid",
                "lanes",
                "blocks",
                "joins",
            },
            "kernel lifecycle flow",
        )
        for name in ("lanes", "blocks", "joins"):
            if type(value[name]) is not list:
                raise KernelCompileError(f"kernel lifecycle flow {name} must be an array")
        return cls(
            value["lifecycle_stage"],
            value["kernel_stage"],
            value["flow_id"],
            value["entry_node_uid"],
            tuple(KernelExecutionLane.from_dict(item) for item in value["lanes"]),
            tuple(KernelFlowBlock.from_dict(item) for item in value["blocks"]),
            tuple(KernelJoinAll.from_dict(item) for item in value["joins"]),
        )


@dataclass(frozen=True)
class KernelSuspensionPoint:
    lifecycle_stage: ParticleStage
    flow_id: str
    kind: ParticleSuspensionKind
    lane_index: int
    lane_stable_id: str
    resume_program_counter: int
    stage_resume_program_counter: int
    resume_instruction_index: int
    suspend_instruction_index: int
    source_node_uid: str
    resume_node_uid: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "lifecycle_stage", ParticleStage(self.lifecycle_stage))
        object.__setattr__(self, "kind", ParticleSuspensionKind(self.kind))
        terminal = (
            self.resume_instruction_index == -1
            and self.resume_node_uid == ""
        )
        if (
            type(self.flow_id) is not str
            or (self.lifecycle_stage is ParticleStage.EVENT and not self.flow_id)
            or type(self.lane_index) is not int
            or self.lane_index < 0
            or type(self.lane_stable_id) is not str
            or not self.lane_stable_id
            or type(self.resume_program_counter) is not int
            or self.resume_program_counter <= 0
            or type(self.stage_resume_program_counter) is not int
            or self.stage_resume_program_counter <= 0
            or type(self.resume_instruction_index) is not int
            or type(self.suspend_instruction_index) is not int
            or self.suspend_instruction_index < 0
            or type(self.source_node_uid) is not str
            or not self.source_node_uid
            or type(self.resume_node_uid) is not str
            or (
                not terminal
                and (
                    self.resume_instruction_index < 0
                    or not self.resume_node_uid
                )
            )
            or (
                self.resume_node_uid == ""
                and not terminal
            )
        ):
            raise KernelCompileError("kernel suspension point is invalid")

    def to_dict(self, *, include_source: bool = True) -> dict[str, Any]:
        return {
            "lifecycle_stage": self.lifecycle_stage.value,
            "flow_id": self.flow_id,
            "kind": self.kind.value,
            "lane_index": self.lane_index,
            "lane_stable_id": self.lane_stable_id,
            "resume_program_counter": self.resume_program_counter,
            "stage_resume_program_counter": self.stage_resume_program_counter,
            "resume_instruction_index": self.resume_instruction_index,
            "suspend_instruction_index": self.suspend_instruction_index,
            "source_node_uid": self.source_node_uid if include_source else "",
            "resume_node_uid": self.resume_node_uid if include_source else "",
        }

    @classmethod
    def from_dict(cls, value: Any) -> "KernelSuspensionPoint":
        _exact_dict(
            value,
            {
                "lifecycle_stage",
                "flow_id",
                "kind",
                "lane_index",
                "lane_stable_id",
                "resume_program_counter",
                "stage_resume_program_counter",
                "resume_instruction_index",
                "suspend_instruction_index",
                "source_node_uid",
                "resume_node_uid",
            },
            "kernel suspension point",
        )
        return cls(
            value["lifecycle_stage"],
            value["flow_id"],
            value["kind"],
            value["lane_index"],
            value["lane_stable_id"],
            value["resume_program_counter"],
            value["stage_resume_program_counter"],
            value["resume_instruction_index"],
            value["suspend_instruction_index"],
            value["source_node_uid"],
            value["resume_node_uid"],
        )


_UPDATE_RENDER_FUSION_FORBIDDEN_OPCODES = frozenset(
    {
        "suspend_frames", "suspend_seconds", "until_frames", "until_seconds",
        "event_payload", "event_enqueue", "event_begin", "event_complete",
        "burst_enqueue", "emitter_set_playing", "collide_scene",
        "sample_vector_field", "sample_sdf_distance", "sample_sdf_gradient",
        "sample_mesh", "collide_sdf_position", "collide_sdf_velocity",
        "eval_neural_force", "collide_neural_sdf_position", "collide_neural_sdf_velocity",
        "store_parameter",
    }
)


@dataclass(frozen=True)
class ParticleEmitterKernelIR:
    stable_id: str
    random_seed: int
    attributes: tuple[tuple[str, TypeRef, Any], ...]
    init: ParticleKernelFunction
    update: ParticleKernelFunction
    contact: ParticleKernelFunction
    rendering: ParticleKernelFunction
    flows: tuple[KernelLifecycleFlow, ...]
    data_interfaces: tuple[ParticleRuntimeResource, ...] = ()
    suspensions: tuple[KernelSuspensionPoint, ...] = ()
    supports_fused_update_rendering: bool = False

    def update_render_fusion_capability(self) -> dict[str, Any]:
        """Describe the current Update+Rendering fusion capability."""

        def result(eligible: bool, reason_code: str) -> dict[str, Any]:
            return {
                "schema": "infernux.particle_update_render_fusion",
                "eligible": eligible,
                "reason_code": reason_code,
                "fused_stage": "",
            }

        if self.suspensions:
            return result(False, "continuation")
        if self.data_interfaces:
            return result(False, "data_interface")
        if any(
            instruction.opcode.startswith("event_")
            or instruction.opcode.startswith("collide_")
            for function in (self.init, self.update, self.contact, self.rendering)
            for instruction in function.instructions
        ):
            return result(False, "stage_boundary_side_effect")
        if any(
            instruction.opcode in _UPDATE_RENDER_FUSION_FORBIDDEN_OPCODES
            for function in (self.update, self.rendering)
            for instruction in function.instructions
        ):
            return result(False, "stage_boundary_side_effect")
        if any(
            flow.lifecycle_stage not in {
                ParticleStage.INIT,
                ParticleStage.UPDATE,
                ParticleStage.RENDERING,
            }
            or flow.flow_id
            or len(flow.lanes) != 1
            or not flow.blocks
            or any(block.lane_index != 0 for block in flow.blocks)
            or flow.joins
            for flow in self.flows
        ):
            return result(False, "nonlinear_lifecycle")
        update_flows = [
            flow for flow in self.flows if flow.lifecycle_stage is ParticleStage.UPDATE
        ]
        rendering_flows = [
            flow
            for flow in self.flows
            if flow.lifecycle_stage is ParticleStage.RENDERING
        ]
        if len(update_flows) != 1 or len(rendering_flows) != 1:
            return result(False, "missing_primary_flow")
        result_value = result(True, "eligible")
        result_value["fused_stage"] = "update_rendering_fused"
        return result_value

    def __post_init__(self) -> None:
        from .data_interface import ExternalTensorInterface

        interfaces = tuple(self.data_interfaces)
        if type(self.stable_id) is not str or not self.stable_id:
            raise KernelCompileError("kernel emitter stable_id cannot be empty")
        if type(self.random_seed) is not int or not 0 <= self.random_seed <= 0xFFFFFFFF:
            raise KernelCompileError("kernel emitter random_seed must be an unsigned 32-bit integer")
        if type(self.supports_fused_update_rendering) is not bool:
            raise KernelCompileError(
                "kernel emitter fused update/rendering support must be a boolean"
            )
        if len({stable_id for stable_id, _type, _default in self.attributes}) != len(self.attributes):
            raise KernelCompileError("kernel emitter attribute stable ids must be unique")
        if not all(
            isinstance(
                interface,
                (VectorField, SdfVolume, MeshResourceBinding, ExternalTensorInterface),
            )
            for interface in interfaces
        ):
            raise KernelCompileError("kernel emitter data interfaces are invalid")
        interfaces = tuple(sorted(interfaces, key=lambda value: value.stable_id))
        object.__setattr__(self, "data_interfaces", interfaces)
        flows = tuple(self.flows)
        object.__setattr__(self, "flows", flows)
        suspensions = tuple(self.suspensions)
        object.__setattr__(self, "suspensions", suspensions)
        if len({interface.stable_id for interface in interfaces}) != len(interfaces):
            raise KernelCompileError("kernel emitter data-interface stable ids must be unique")
        for stable_id, value_type, default in self.attributes:
            if type(stable_id) is not str or not stable_id or not isinstance(value_type, TypeRef):
                raise KernelCompileError("kernel emitter attribute schema is invalid")
            _finite_json(default)
        expected_stages = (
            (self.init, KernelStage.INIT),
            (self.update, KernelStage.UPDATE),
            (self.contact, KernelStage.CONTACT),
            (self.rendering, KernelStage.RENDERING),
        )
        for function, expected_stage in expected_stages:
            if function.stage is not expected_stage:
                raise KernelCompileError(
                    f"kernel emitter {expected_stage.value} function has stage {function.stage.value}"
                )
            self._validate_attribute_access(function)
            self._validate_data_interface_access(function)
        if not all(isinstance(item, KernelLifecycleFlow) for item in flows):
            raise KernelCompileError("kernel emitter lifecycle flow metadata is invalid")
        flow_by_stage = {
            (flow.lifecycle_stage, flow.flow_id): flow for flow in flows
        }
        if len(flow_by_stage) != len(flows):
            raise KernelCompileError("kernel emitter lifecycle flow identities must be unique")
        mandatory_stages = {
            ParticleStage.INIT,
            ParticleStage.UPDATE,
            ParticleStage.RENDERING,
        }
        if not {(stage, "") for stage in mandatory_stages}.issubset(flow_by_stage):
            raise KernelCompileError("kernel emitter is missing a mandatory lifecycle flow")
        lifecycle_order = {
            ParticleStage.INIT: 0,
            ParticleStage.UPDATE: 1,
            ParticleStage.COLLISION_ENTER: 2,
            ParticleStage.COLLISION_STAY: 3,
            ParticleStage.COLLISION_EXIT: 4,
            ParticleStage.EVENT: 5,
            ParticleStage.RENDERING: 6,
        }
        if tuple((flow.lifecycle_stage, flow.flow_id) for flow in flows) != tuple(
            sorted(
                flow_by_stage,
                key=lambda value: (lifecycle_order[value[0]], value[1]),
            )
        ):
            raise KernelCompileError("kernel emitter lifecycle flows are not canonically ordered")
        function_by_kernel_stage = {
            KernelStage.INIT: self.init,
            KernelStage.UPDATE: self.update,
            KernelStage.CONTACT: self.contact,
            KernelStage.RENDERING: self.rendering,
        }
        for flow in flows:
            function = function_by_kernel_stage[flow.kernel_stage]
            for block in flow.blocks:
                if block.instruction_end > len(function.instructions):
                    raise KernelCompileError(
                        "kernel flow block instruction range exceeds its function"
                    )
        if not all(isinstance(item, KernelSuspensionPoint) for item in suspensions):
            raise KernelCompileError("kernel emitter suspension metadata is invalid")
        if len({item.resume_program_counter for item in suspensions}) != len(suspensions):
            raise KernelCompileError(
                "kernel emitter continuation program counters must be unique"
            )
        function_by_stage = {
            ParticleStage.INIT: self.init,
            ParticleStage.UPDATE: self.update,
            ParticleStage.COLLISION_ENTER: self.contact,
            ParticleStage.COLLISION_STAY: self.contact,
            ParticleStage.COLLISION_EXIT: self.contact,
            ParticleStage.EVENT: self.update,
            ParticleStage.RENDERING: self.rendering,
        }
        for suspension in suspensions:
            function = function_by_stage.get(suspension.lifecycle_stage)
            flow = flow_by_stage.get((suspension.lifecycle_stage, suspension.flow_id))
            if (
                function is None
                or flow is None
                or suspension.suspend_instruction_index >= len(function.instructions)
            ):
                raise KernelCompileError("kernel suspension instruction target is invalid")
            instruction = function.instructions[suspension.suspend_instruction_index]
            expected_opcode = {
                ParticleSuspensionKind.FRAMES: "suspend_frames",
                ParticleSuspensionKind.SECONDS: "suspend_seconds",
                ParticleSuspensionKind.UNTIL_FRAMES: "until_frames",
                ParticleSuspensionKind.UNTIL_SECONDS: "until_seconds",
            }[suspension.kind]
            if (
                instruction.opcode != expected_opcode
                or instruction.source.node_uid != suspension.source_node_uid
                or instruction.immediate_dict()["resume_program_counter"]
                != suspension.resume_program_counter
            ):
                raise KernelCompileError(
                    "kernel suspension metadata does not match its instruction"
                )
            block_by_node = {
                block.source_node_uid: block
                for block in flow.blocks
            }
            source_block = next(
                (
                    block
                    for block in flow.blocks
                    if block.source_node_uid == suspension.source_node_uid
                ),
                None,
            )
            resume_block = block_by_node.get(suspension.resume_node_uid)
            terminal = (
                suspension.resume_instruction_index == -1
                and suspension.resume_node_uid == ""
            )
            if (
                source_block is None
                or source_block.lane_index != suspension.lane_index
                or flow.lanes[suspension.lane_index].stable_id
                != suspension.lane_stable_id
                or not (
                    source_block.instruction_begin
                    <= suspension.suspend_instruction_index
                    < source_block.instruction_end
                )
                or (
                    not terminal
                    and (
                        resume_block is None
                        or resume_block.source_node_uid
                        != suspension.resume_node_uid
                        or resume_block.instruction_begin
                        != suspension.resume_instruction_index
                    )
                )
            ):
                raise KernelCompileError(
                    "kernel suspension metadata is inconsistent with lifecycle flow"
                )
        if (
            self.supports_fused_update_rendering
            and not self.update_render_fusion_capability()["eligible"]
        ):
            raise KernelCompileError(
                "kernel emitter fused update/rendering support is not eligible"
            )

    def _validate_data_interface_access(self, function: ParticleKernelFunction) -> None:
        from .data_interface import ExternalTensorInterface

        interfaces = {interface.stable_id: interface for interface in self.data_interfaces}
        for instruction in function.instructions:
            if instruction.opcode not in {
                "sample_vector_field",
                "sample_sdf_distance",
                "sample_sdf_gradient",
                "sample_mesh",
                "load_external_buffer",
                "collide_sdf_position",
                "collide_sdf_velocity",
            }:
                continue
            stable_id = instruction.immediate_dict()["interface"]
            interface = interfaces.get(stable_id)
            if interface is None:
                raise KernelCompileError(
                    f"kernel references unknown data interface {stable_id!r}"
                )
            expected_type = (
                VectorField
                if instruction.opcode == "sample_vector_field"
                else MeshResourceBinding
                if instruction.opcode == "sample_mesh"
                else ExternalTensorInterface
                if instruction.opcode == "load_external_buffer"
                else SdfVolume
            )
            if not isinstance(interface, expected_type):
                raise KernelCompileError(
                    f"kernel data interface {stable_id!r} is not a {expected_type.__name__}"
                )

    def _validate_attribute_access(self, function: ParticleKernelFunction) -> None:
        schema = {stable_id: value_type for stable_id, value_type, _default in self.attributes}
        reads: set[str] = set()
        writes: set[str] = set()
        for instruction in function.instructions:
            if instruction.opcode == "collide_scene":
                immediate = instruction.immediate_dict()
                writes.update(
                    stable_id
                    for stable_id in (
                        immediate["position_attribute"],
                        immediate["velocity_attribute"],
                        immediate["hit_attribute"],
                        immediate["normal_attribute"],
                        immediate["point_attribute"],
                        immediate["relative_velocity_attribute"],
                        immediate["penetration_attribute"],
                        immediate["trigger_attribute"],
                        immediate["material_attribute"],
                        immediate["collider_id_low_attribute"],
                        immediate["collider_id_high_attribute"],
                    )
                    if stable_id
                )
                continue
            if instruction.opcode not in {
                "load_attribute",
                "store_attribute",
                "export_attribute",
            }:
                continue
            stable_id = instruction.immediate_dict()["attribute"]
            expected = schema.get(stable_id)
            if expected is None:
                raise KernelCompileError(f"kernel references unknown attribute {stable_id!r}")
            if instruction.opcode == "load_attribute":
                reads.add(stable_id)
                actual = instruction.result_type
            else:
                actual = instruction.operands[0].value_type
                if instruction.opcode == "store_attribute":
                    writes.add(stable_id)
            if actual != expected:
                raise KernelCompileError(
                    f"kernel attribute {stable_id!r} expected {expected}, got {actual}"
                )
        if reads != set(function.read_attributes):
            raise KernelCompileError("kernel read attribute summary does not match instructions")
        if writes != set(function.written_attributes):
            raise KernelCompileError("kernel written attribute summary does not match instructions")

    def to_dict(self, *, include_source: bool = True) -> dict[str, Any]:
        return {
            "stable_id": self.stable_id,
            "random_seed": self.random_seed,
            "attributes": [
                {"stable_id": stable_id, "type": value_type.to_dict(), "default": default}
                for stable_id, value_type, default in self.attributes
            ],
            "data_interfaces": [
                interface.to_dict() for interface in self.data_interfaces
            ],
            "init": self.init.to_dict(include_source=include_source),
            "update": self.update.to_dict(include_source=include_source),
            "contact": self.contact.to_dict(include_source=include_source),
            "rendering": self.rendering.to_dict(include_source=include_source),
            "flows": [
                flow.to_dict(include_source=include_source) for flow in self.flows
            ],
            "suspensions": [
                suspension.to_dict(include_source=include_source)
                for suspension in self.suspensions
            ],
            "supports_fused_update_rendering": self.supports_fused_update_rendering,
            "update_render_fusion": self.update_render_fusion_capability(),
        }

    @classmethod
    def from_dict(cls, value: Any) -> "ParticleEmitterKernelIR":
        return _finish_decode(cls._decode_steps(value))

    @classmethod
    def _decode_steps(cls, value):
        expected = {
            "stable_id",
            "random_seed",
            "attributes",
            "data_interfaces",
            "init",
            "update",
            "contact",
            "rendering",
            "flows",
            "suspensions",
        }
        expected |= {"supports_fused_update_rendering", "update_render_fusion"}
        if type(value) is not dict or set(value) != expected:
            raise KernelCompileError("kernel emitter keys do not match the schema")
        if type(value["supports_fused_update_rendering"]) is not bool:
            raise KernelCompileError(
                "kernel emitter fused update/rendering support must be a boolean"
            )
        if (
            type(value["attributes"]) is not list
            or type(value["data_interfaces"]) is not list
            or type(value["flows"]) is not list
            or type(value["suspensions"]) is not list
        ):
            raise KernelCompileError(
                "kernel emitter attributes, data interfaces, flows, and suspensions must be arrays"
            )
        attributes = []
        for item in value["attributes"]:
            _exact_dict(item, {"stable_id", "type", "default"}, "kernel attribute")
            try:
                value_type = TypeRef.from_dict(item["type"])
            except (TypeError, ValueError) as exc:
                raise KernelCompileError("kernel attribute type is invalid") from exc
            attributes.append((item["stable_id"], value_type, item["default"]))
        functions = []
        for stage in ("init", "update", "contact", "rendering"):
            functions.append((yield from ParticleKernelFunction._decode_steps(value[stage])))
            yield
        emitter = cls(
            value["stable_id"],
            value["random_seed"],
            tuple(attributes),
            *functions,
            tuple(KernelLifecycleFlow.from_dict(item) for item in value["flows"]),
            tuple(
                particle_runtime_resource_from_dict(
                    item, f"kernel emitter data_interfaces[{index}]"
                )
                for index, item in enumerate(value["data_interfaces"])
            ),
            tuple(
                KernelSuspensionPoint.from_dict(item)
                for item in value["suspensions"]
            ),
            value["supports_fused_update_rendering"],
        )
        expected_support = emitter.update_render_fusion_capability()["eligible"]
        if emitter.supports_fused_update_rendering and not expected_support:
            raise KernelCompileError(
                "kernel emitter fused update/rendering support is not eligible"
            )
        if value["update_render_fusion"] != emitter.update_render_fusion_capability():
            raise KernelCompileError("kernel emitter update/render fusion metadata is stale")
        return emitter


@dataclass(frozen=True)
class KernelEventField:
    stable_id: str
    value_type: TypeRef
    word_offset: int
    word_count: int
    default: Any

    def __post_init__(self) -> None:
        if type(self.stable_id) is not str or not self.stable_id:
            raise KernelCompileError("kernel event field stable_id cannot be empty")
        if not isinstance(self.value_type, TypeRef):
            raise KernelCompileError("kernel event field type is invalid")
        if type(self.word_offset) is not int or self.word_offset < 0:
            raise KernelCompileError("kernel event field word_offset is invalid")
        if type(self.word_count) is not int or self.word_count <= 0:
            raise KernelCompileError("kernel event field word_count is invalid")
        _finite_json(self.default)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stable_id": self.stable_id,
            "type": self.value_type.to_dict(),
            "word_offset": self.word_offset,
            "word_count": self.word_count,
            "default": self.default,
        }

    @classmethod
    def from_dict(cls, value: Any) -> "KernelEventField":
        _exact_dict(
            value,
            {"stable_id", "type", "word_offset", "word_count", "default"},
            "kernel event field",
        )
        try:
            value_type = TypeRef.from_dict(value["type"])
        except (TypeError, ValueError) as exc:
            raise KernelCompileError("kernel event field type is invalid") from exc
        return cls(
            value["stable_id"],
            value_type,
            value["word_offset"],
            value["word_count"],
            value["default"],
        )


@dataclass(frozen=True)
class KernelEventType:
    stable_id: str
    type_index: int
    stable_type_hash: int
    queue_capacity: int
    payload_stride_words: int
    fields: tuple[KernelEventField, ...]

    def __post_init__(self) -> None:
        if type(self.stable_id) is not str or not self.stable_id:
            raise KernelCompileError("kernel event type stable_id cannot be empty")
        if type(self.type_index) is not int or self.type_index < 0:
            raise KernelCompileError("kernel event type index is invalid")
        if (
            type(self.stable_type_hash) is not int
            or not 0 <= self.stable_type_hash <= 0xFFFFFFFFFFFFFFFF
        ):
            raise KernelCompileError("kernel event stable type hash is invalid")
        if type(self.queue_capacity) is not int or not 1 <= self.queue_capacity <= 64:
            raise KernelCompileError("kernel event queue capacity is invalid")
        if type(self.payload_stride_words) is not int or self.payload_stride_words < 0:
            raise KernelCompileError("kernel event payload stride is invalid")
        if not all(isinstance(field, KernelEventField) for field in self.fields):
            raise KernelCompileError("kernel event fields are invalid")
        if len({field.stable_id for field in self.fields}) != len(self.fields):
            raise KernelCompileError("kernel event field stable ids must be unique")
        cursor = 0
        for field in self.fields:
            if field.word_offset != cursor:
                raise KernelCompileError("kernel event fields must use a contiguous payload layout")
            cursor += field.word_count
        if cursor != self.payload_stride_words:
            raise KernelCompileError("kernel event payload stride does not match its fields")

    def to_dict(self) -> dict[str, Any]:
        return {
            "stable_id": self.stable_id,
            "type_index": self.type_index,
            "stable_type_hash": self.stable_type_hash,
            "queue_capacity": self.queue_capacity,
            "payload_stride_words": self.payload_stride_words,
            "fields": [field.to_dict() for field in self.fields],
        }

    @classmethod
    def from_dict(cls, value: Any) -> "KernelEventType":
        _exact_dict(
            value,
            {
                "stable_id",
                "type_index",
                "stable_type_hash",
                "queue_capacity",
                "payload_stride_words",
                "fields",
            },
            "kernel event type",
        )
        if type(value["fields"]) is not list:
            raise KernelCompileError("kernel event fields must be an array")
        return cls(
            value["stable_id"],
            value["type_index"],
            value["stable_type_hash"],
            value["queue_capacity"],
            value["payload_stride_words"],
            tuple(KernelEventField.from_dict(field) for field in value["fields"]),
        )


@dataclass(frozen=True)
class KernelEventABI:
    abi_hash: str
    event_types: tuple[KernelEventType, ...]

    def __post_init__(self) -> None:
        if type(self.abi_hash) is not str or len(self.abi_hash) != 64 or any(
            character not in "0123456789abcdef" for character in self.abi_hash
        ):
            raise KernelCompileError("kernel event ABI hash must be a lowercase SHA-256")
        if not all(isinstance(value, KernelEventType) for value in self.event_types):
            raise KernelCompileError("kernel event types are invalid")
        if tuple(value.type_index for value in self.event_types) != tuple(
            range(len(self.event_types))
        ):
            raise KernelCompileError("kernel event type indices must be dense and ordered")
        if len({value.stable_id for value in self.event_types}) != len(self.event_types):
            raise KernelCompileError("kernel event type stable ids must be unique")

    def to_dict(self) -> dict[str, Any]:
        return {
            "abi_hash": self.abi_hash,
            "event_types": [value.to_dict() for value in self.event_types],
        }

    @classmethod
    def from_dict(cls, value: Any) -> "KernelEventABI":
        _exact_dict(value, {"abi_hash", "event_types"}, "kernel event ABI")
        if type(value["event_types"]) is not list:
            raise KernelCompileError("kernel event ABI types must be an array")
        return cls(
            value["abi_hash"],
            tuple(KernelEventType.from_dict(item) for item in value["event_types"]),
        )


@dataclass(frozen=True)
class KernelParameter:
    stable_id: str
    name: str
    value_type: TypeRef
    default: Any
    exposed: bool
    writable: bool
    slot: int

    def __post_init__(self) -> None:
        if type(self.stable_id) is not str or not self.stable_id:
            raise KernelCompileError("kernel parameter stable_id cannot be empty")
        if type(self.name) is not str or not self.name:
            raise KernelCompileError("kernel parameter name cannot be empty")
        if not isinstance(self.value_type, TypeRef):
            raise KernelCompileError("kernel parameter type is invalid")
        if (
            type(self.exposed) is not bool
            or type(self.writable) is not bool
            or type(self.slot) is not int
            or self.slot < 0
        ):
            raise KernelCompileError("kernel parameter runtime metadata is invalid")
        _finite_json(self.default)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stable_id": self.stable_id,
            "name": self.name,
            "type": self.value_type.to_dict(),
            "default": self.default,
            "exposed": self.exposed,
            "writable": self.writable,
            "slot": self.slot,
        }

    @classmethod
    def from_dict(cls, value: Any) -> "KernelParameter":
        _exact_dict(
            value,
            {"stable_id", "name", "type", "default", "exposed", "writable", "slot"},
            "kernel parameter",
        )
        return cls(
            value["stable_id"],
            value["name"],
            TypeRef.from_dict(value["type"]),
            value["default"],
            value["exposed"],
            value["writable"],
            value["slot"],
        )


@dataclass(frozen=True)
class ParticleKernelProgram:
    source_behavior_hash: str
    kernel_hash: str
    parameters: tuple[KernelParameter, ...]
    emitters: tuple[ParticleEmitterKernelIR, ...]
    events: KernelEventABI
    contract: KernelRuntimeContract = KernelRuntimeContract()

    def __post_init__(self) -> None:
        for label, value in (
            ("source_behavior_hash", self.source_behavior_hash),
            ("kernel_hash", self.kernel_hash),
        ):
            if type(value) is not str or len(value) != 64 or any(
                character not in "0123456789abcdef" for character in value
            ):
                raise KernelCompileError(f"particle kernel {label} must be a lowercase SHA-256")
        if not all(isinstance(emitter, ParticleEmitterKernelIR) for emitter in self.emitters):
            raise KernelCompileError("particle kernel emitters are invalid")
        if not all(isinstance(parameter, KernelParameter) for parameter in self.parameters):
            raise KernelCompileError("particle kernel parameters are invalid")
        if tuple(parameter.slot for parameter in self.parameters) != tuple(range(len(self.parameters))):
            raise KernelCompileError("particle kernel parameter slots must be dense and ordered")
        if len({parameter.stable_id for parameter in self.parameters}) != len(self.parameters):
            raise KernelCompileError("particle kernel parameter ids must be unique")
        if len({emitter.stable_id for emitter in self.emitters}) != len(self.emitters):
            raise KernelCompileError("particle kernel emitter stable ids must be unique")
        if not isinstance(self.events, KernelEventABI):
            raise KernelCompileError("particle kernel event ABI is invalid")
        if not isinstance(self.contract, KernelRuntimeContract):
            raise KernelCompileError("particle kernel runtime contract is invalid")
        self._validate_parameter_access()
        self._validate_event_access()
        self._validate_spawn_access()
        if self.kernel_hash != _kernel_semantic_hash(
            self.parameters, self.emitters, self.events, self.contract
        ):
            raise KernelCompileError("particle kernel hash does not match its semantic payload")

    def _validate_parameter_access(self) -> None:
        parameters = {
            parameter.stable_id: parameter
            for parameter in self.parameters
        }
        for emitter in self.emitters:
            for function in (
                emitter.init,
                emitter.update,
                emitter.contact,
                emitter.rendering,
            ):
                for instruction in function.instructions:
                    if instruction.opcode not in {"load_parameter", "store_parameter"}:
                        continue
                    stable_id = instruction.immediate_dict()["parameter"]
                    parameter = parameters.get(stable_id)
                    if instruction.opcode == "load_parameter" and (
                        parameter is None or parameter.value_type != instruction.result_type
                    ):
                        raise KernelCompileError(
                            f"kernel references unknown or mismatched parameter {stable_id!r}"
                        )
                    if instruction.opcode == "store_parameter" and (
                        parameter is None
                        or not parameter.writable
                        or len(instruction.operands) != 1
                        or instruction.operands[0].value_type != parameter.value_type
                    ):
                        raise KernelCompileError(
                            f"kernel writes unknown, read-only, or mismatched parameter {stable_id!r}"
                        )

    def _validate_event_access(self) -> None:
        for emitter in self.emitters:
            for function in (
                emitter.init,
                emitter.update,
                emitter.contact,
                emitter.rendering,
            ):
                for instruction in function.instructions:
                    if instruction.opcode not in {
                        "event_payload",
                        "event_enqueue",
                        "event_begin",
                        "event_complete",
                    }:
                        continue
                    immediate = instruction.immediate_dict()
                    event_index = immediate.get("event_type_index")
                    if type(event_index) is not int or not 0 <= event_index < len(
                        self.events.event_types
                    ):
                        raise KernelCompileError("kernel event instruction references an unknown event")
                    event_type = self.events.event_types[event_index]
                    if instruction.opcode == "event_enqueue":
                        payload_types = tuple(
                            operand.value_type for operand in instruction.operands[1:]
                        )
                        if payload_types != tuple(
                            field.value_type for field in event_type.fields
                        ):
                            raise KernelCompileError(
                                "kernel event enqueue payload does not match its event"
                            )
                    elif instruction.opcode == "event_payload":
                        field = next(
                            (
                                value
                                for value in event_type.fields
                                if value.word_offset == immediate["word_offset"]
                            ),
                            None,
                        )
                        if field is None or field.value_type != instruction.result_type:
                            raise KernelCompileError(
                                "kernel event payload does not match its event field"
                            )

    def _validate_spawn_access(self) -> None:
        for emitter in self.emitters:
            for function in (
                emitter.init,
                emitter.update,
                emitter.contact,
                emitter.rendering,
            ):
                for instruction in function.instructions:
                    if instruction.opcode not in {
                        "burst_enqueue",
                        "emitter_set_playing",
                    }:
                        continue
                    immediate = instruction.immediate_dict()
                    target_index = immediate["target_emitter_index"]
                    if not 0 <= target_index < len(self.emitters):
                        raise KernelCompileError(
                            "kernel cross-emitter instruction references an unknown emitter"
                        )

    def to_dict(self, *, include_source: bool = True) -> dict[str, Any]:
        return {
            "$schema": KERNEL_IR_SCHEMA,
            "source_behavior_hash": self.source_behavior_hash,
            "kernel_hash": self.kernel_hash,
            "parameters": [parameter.to_dict() for parameter in self.parameters],
            "contract": self.contract.to_dict(),
            "events": self.events.to_dict(),
            "emitters": [
                emitter.to_dict(include_source=include_source)
                for emitter in self.emitters
            ],
        }

    @classmethod
    def from_dict(cls, value: Any) -> "ParticleKernelProgram":
        return _finish_decode(cls._decode_steps(value))

    @classmethod
    def _decode_steps(cls, value):
        _exact_dict(
            value,
            {
                "$schema",
                "source_behavior_hash",
                "kernel_hash",
                "parameters",
                "contract",
                "events",
                "emitters",
            },
            "particle kernel program",
        )
        if value["$schema"] != KERNEL_IR_SCHEMA:
            raise KernelCompileError("particle kernel schema is unsupported")
        if type(value["emitters"]) is not list or type(value["parameters"]) is not list:
            raise KernelCompileError("particle kernel collections must be arrays")
        try:
            contract = KernelRuntimeContract.from_dict(value["contract"])
        except KernelSemanticError as exc:
            raise KernelCompileError(str(exc)) from exc
        parameters = tuple(KernelParameter.from_dict(item) for item in value["parameters"])
        emitters = []
        for item in value["emitters"]:
            emitters.append((yield from ParticleEmitterKernelIR._decode_steps(item)))
            yield
        return cls(
            value["source_behavior_hash"],
            value["kernel_hash"],
            parameters,
            tuple(emitters),
            KernelEventABI.from_dict(value["events"]),
            contract,
        )


def _authored_source_ref(
    stage: ParticleStageHIR,
    node_uid: str,
    port_id: str = "",
    operation: str = "",
) -> KernelSourceRef:
    location = stage.source_location(node_uid)
    return KernelSourceRef(
        node_uid,
        port_id,
        operation,
        location.source_name,
        location.line,
        location.column,
        location.end_line,
        location.end_column,
    )


def _finite_json(value: Any) -> None:
    # Scalar immediates dominate a cooked graph. Keep the encoder's checks
    # for containers, non-standard types and oversized integers.
    kind = type(value)
    if value is None or kind is str or kind is bool:
        return
    if kind is float:
        if not math.isfinite(value):
            raise KernelCompileError("kernel values must be finite JSON data")
        return
    if kind is int and value.bit_length() <= 64:
        return
    try:
        json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise KernelCompileError("kernel values must be finite JSON data") from exc


def _event_state_prefix(event_type_index: int) -> str:
    return f"internal.event.{int(event_type_index)}"


def _event_payload_state_id(
    event_type_index: int, slot: int, field_stable_id: str
) -> str:
    digest = hashlib.sha256(str(field_stable_id).encode("utf-8")).hexdigest()[:16]
    return f"{_event_state_prefix(event_type_index)}.payload.{int(slot)}.{digest}"


def _exact_dict(value: Any, expected: set[str], label: str) -> None:
    if type(value) is not dict or set(value) != expected:
        raise KernelCompileError(f"{label} keys do not match the schema")


def _lower_event_abi(events: ParticleEventSchedule) -> KernelEventABI:
    return KernelEventABI(
        events.event_abi_hash,
        tuple(
            KernelEventType(
                event_type.stable_id,
                event_type.type_index,
                event_type.stable_type_hash,
                event_type.queue_capacity,
                event_type.payload_stride_words,
                tuple(
                    KernelEventField(
                        field.stable_id,
                        field.value_type,
                        field.word_offset,
                        field.word_count,
                        field.default,
                    )
                    for field in event_type.fields
                ),
            )
            for event_type in events.event_types
        ),
    )


def _attribute_space_semantic(stable_id: str) -> str:
    if str(stable_id) in {"builtin.position", "builtin.collision_point"}:
        return "position"
    return "direction"


def _kernel_semantic_hash(
    parameters: tuple[KernelParameter, ...],
    emitters: tuple[ParticleEmitterKernelIR, ...],
    events: KernelEventABI,
    contract: KernelRuntimeContract,
) -> str:
    semantic = {
        "$schema": KERNEL_IR_SCHEMA,
        "parameters": [
            {
                "stable_id": parameter.stable_id,
                "type": parameter.value_type.to_dict(),
                "slot": parameter.slot,
            }
            for parameter in parameters
        ],
        "contract": contract.to_dict(),
        "events": events.to_dict(),
        "emitters": [emitter.to_dict(include_source=False) for emitter in emitters],
    }
    encoded = json.dumps(semantic, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()



from ._kernel_ir_lowerer import (  # noqa: E402, F401
    ParticleKernelLowerer,
    _PURE_KERNEL_VALUE_OPCODES,
    _is_numeric_literal,
    _map_literal,
    _map_binary_literal,
    _fold_kernel_value,
    _KernelBuilder,
)

__all__ = [
    "KERNEL_IR_SCHEMA",
    "KernelCapability",
    "KernelCompileError",
    "KernelInstruction",
    "KernelExecutionLane",
    "KernelEventABI",
    "KernelEventField",
    "KernelEventType",
    "KernelOperand",
    "KernelParameter",
    "KernelFlowBlock",
    "KernelJoinAll",
    "KernelLifecycleFlow",
    "KernelSourceRef",
    "KernelSuspensionPoint",
    "KernelStage",
    "ParticleEmitterKernelIR",
    "ParticleKernelFunction",
    "ParticleKernelLowerer",
    "ParticleKernelProgram",
]
