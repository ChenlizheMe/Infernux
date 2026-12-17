"""Stage Slang codegen and resource layout helpers for GPU particles."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace

from .kernel_ir import KernelOperand
from .gpu_backend import (
    AnimationCurve,
    Any,
    CoordinateSpace,
    GpuParticleCompileError,
    Gradient,
    KernelCompileError,
    KernelInstruction,
    KernelParameter,
    Mapping,
    MeshResourceBinding,
    ParticleEmitterKernelIR,
    ParticleKernelFunction,
    ParticleStage,
    SdfVolume,
    TypeRef,
    ValueType,
    VectorField,
    _CURVE_MIN_SPAN,
    _event_payload_state_id,
    _event_state_prefix,
    _float_literal,
    _numeric_resize_slang,
    _parameter_load_slang,
    _parameter_store_slang,
    _shape_kind,
    _slang_literal,
    _slang_type,
    _space_conversion,
    _storage_decode,
    _storage_encode,
    _texture_resource_handle,
    _value_name,
    _vector_literal,
    array,
    math,
    re,
)

_STATELESS_PURE_OPCODES: frozenset[str] = frozenset(
    {
        "constant",
        "load_uniform",
        "numeric_resize",
        "compose_vec2",
        "compose_vec3",
        "compose_vec4",
        "split_component",
        "add",
        "subtract",
        "multiply",
        "divide",
        "normalized_age",
        "lerp",
        "less_than",
        "less_equal",
        "greater_than",
        "greater_equal",
        "equal",
        "not_equal",
        "logical_and",
        "logical_or",
        "logical_not",
        "normalize",
        "minimum",
        "maximum",
        "power",
        "clamp",
        "saturate",
        "absolute",
        "floor",
        "ceil",
        "fraction",
        "square_root",
        "sine",
        "cosine",
        "length",
        "dot",
        "cross",
        "target_position_velocity",
        "sample_curve",
        "sample_curve_parameter",
        "sample_gradient",
        "sample_gradient_parameter",
        "sample_texture2d",
        "value_noise_3d",
        "vector_noise_3d",
        "sample_vector_field",
        "sample_sdf_distance",
        "sample_sdf_gradient",
        "sample_mesh",
        "convert_space",
        "collide_plane_position",
        "collide_plane_velocity",
        "collide_sphere_position",
        "collide_sphere_velocity",
        "force_stack_velocity",
        "load_external_buffer",
        "collide_sdf_position",
        "collide_sdf_velocity",
    }
)

_COLLIDE_SCENE_WRITTEN_ATTR_KEYS: tuple[str, ...] = (
    "position_attribute",
    "velocity_attribute",
    "hit_attribute",
    "normal_attribute",
    "point_attribute",
    "relative_velocity_attribute",
    "penetration_attribute",
    "trigger_attribute",
    "material_attribute",
    "collider_id_low_attribute",
    "collider_id_high_attribute",
)


def _freeze_immediate(value: Any) -> Any:
    if isinstance(value, dict):
        return tuple((k, _freeze_immediate(value[k])) for k in sorted(value))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_immediate(item) for item in value)
    return (type(value), value)


def _slang_zero_literal(type_ref: TypeRef) -> str:
    vt = type_ref.value_type
    if vt is ValueType.BOOL:
        return "false"
    if vt is ValueType.I32:
        return "0"
    if vt is ValueType.U32:
        return "0u"
    if vt is ValueType.F32:
        return "0.0"
    if vt in {ValueType.VEC2, ValueType.VEC3, ValueType.VEC4, ValueType.MAT3, ValueType.MAT4}:
        return f"{_slang_type(type_ref)}(0.0)"
    return f"({_slang_type(type_ref)})0"


@dataclass
class _OptInstNode:
    uid: int
    inst: KernelInstruction
    is_pure: bool
    result_id: str
    used_values: frozenset[str]
    read_attrs: frozenset[str]
    read_params: frozenset[str]
    write_attrs: frozenset[str]
    write_params: frozenset[str]


@dataclass
class _OptIfNode:
    uid: int
    cond_id: str
    begin_inst: KernelInstruction
    end_inst: KernelInstruction
    body: deque[Any]
    body_used_values: set[str]
    write_attrs: set[str]
    write_params: set[str]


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
        self._predeclared_results: set[str] = set()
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
        self._external_tensor_slots = {
            interface["stable_id"]: int(interface["binding_slot"])
            for interface in data_interface_layout.get(
                "external_tensor_interfaces", ()
            )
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
            self._compile_optimized_linear(
                self._optimize_linear_instructions(function.instructions)
            )
        return (
            "\n".join(f"    {line}" for line in self._lines),
            dict(self._exports),
        )

    def _compile_optimized_linear(
        self, instructions: list[KernelInstruction]
    ) -> None:
        n = len(instructions)
        if n == 0:
            return

        # Build conjunct sets for boolean SSA values and track top-level pure instructions.
        conjuncts: dict[str, frozenset[str]] = {}
        top_level_def_index: dict[str, int] = {}
        enclosing_conds: list[frozenset[str]] = []
        top_pure_flags: list[bool] = [False] * n
        defined_values: set[str] = set()
        cond_stack: list[frozenset[str]] = []
        depth = 0

        for idx, inst in enumerate(instructions):
            opcode = inst.opcode
            if opcode == "begin_if":
                enclosing_conds.append(
                    cond_stack[-1] if cond_stack else frozenset()
                )
                cond_id = inst.operands[0].value_id if inst.operands else ""
                c_set = conjuncts.get(
                    cond_id, frozenset({cond_id}) if cond_id else frozenset()
                )
                merged = (cond_stack[-1] | c_set) if cond_stack else c_set
                cond_stack.append(merged)
                depth += 1
                continue
            if opcode == "end_if":
                if cond_stack:
                    cond_stack.pop()
                depth = max(depth - 1, 0)
                enclosing_conds.append(
                    cond_stack[-1] if cond_stack else frozenset()
                )
                continue

            enclosing_conds.append(cond_stack[-1] if cond_stack else frozenset())
            is_pure, _, _ = self._classify_pure_instruction(inst, defined_values)
            if (
                depth == 0
                and is_pure
                and inst.result_type is not None
                and inst.result_type.value_type
                not in {ValueType.TEXTURE2D, ValueType.CURVE, ValueType.GRADIENT}
            ):
                top_pure_flags[idx] = True

            if inst.result_id:
                defined_values.add(inst.result_id)
                if depth == 0:
                    top_level_def_index[inst.result_id] = idx
                if (
                    inst.result_type is not None
                    and inst.result_type.value_type is ValueType.BOOL
                ):
                    if opcode == "logical_and" and len(inst.operands) == 2:
                        op0 = inst.operands[0].value_id
                        op1 = inst.operands[1].value_id
                        s0 = conjuncts.get(
                            op0, frozenset({op0}) if op0 else frozenset()
                        )
                        s1 = conjuncts.get(
                            op1, frozenset({op1}) if op1 else frozenset()
                        )
                        conjuncts[inst.result_id] = s0 | s1 | {inst.result_id}
                    else:
                        conjuncts[inst.result_id] = frozenset({inst.result_id})

        # Backward propagation of common dominating top-level boolean conjuncts.
        use_guards: dict[str, frozenset[str]] = {}
        chosen_guard: list[str | None] = [None] * n
        for idx in range(n - 1, -1, -1):
            inst = instructions[idx]
            eff = enclosing_conds[idx]
            if top_pure_flags[idx]:
                req = use_guards.get(inst.result_id, frozenset())
                candidates = [
                    g
                    for g in req
                    if g in top_level_def_index and top_level_def_index[g] < idx
                ]
                if candidates:
                    best = min(candidates, key=lambda g: top_level_def_index[g])
                    chosen_guard[idx] = best
                    eff = conjuncts.get(best, frozenset({best}))
            for op in inst.operands:
                u = op.value_id
                if not u:
                    continue
                if u not in use_guards:
                    use_guards[u] = eff
                else:
                    use_guards[u] = use_guards[u] & eff

        # Partition contiguous runs of top-level pure instructions by chosen_guard
        # so shared constants execute first and each guard wraps one unified block.
        reordered: list[tuple[str | None, KernelInstruction]] = []
        cursor = 0
        while cursor < n:
            if not top_pure_flags[cursor]:
                reordered.append((None, instructions[cursor]))
                cursor += 1
                continue
            end = cursor + 1
            while end < n and top_pure_flags[end]:
                end += 1
            segment = [
                (chosen_guard[k], instructions[k]) for k in range(cursor, end)
            ]
            if any(g is not None for g, _ in segment):
                segment.sort(
                    key=lambda pair: (
                        0 if pair[0] is None else 1,
                        0 if pair[0] is None else top_level_def_index[pair[0]],
                    )
                )
            reordered.extend(segment)
            cursor = end

        last_use: dict[str, int] = {}
        for idx, (_guard, inst) in enumerate(reordered):
            for op in inst.operands:
                if op.value_id:
                    last_use[op.value_id] = idx

        cursor = 0
        m = len(reordered)
        while cursor < m:
            guard, inst = reordered[cursor]
            if guard is None:
                self._compile_instruction(inst)
                cursor += 1
                continue
            end = cursor + 1
            while end < m and reordered[end][0] == guard:
                end += 1
            # Only guard blocks with nontrivial work (>= 4 instructions) to avoid
            # branching overhead on single scalar expressions.
            if end - cursor < 4:
                for k in range(cursor, end):
                    self._compile_instruction(reordered[k][1])
                cursor = end
                continue
            for k in range(cursor, end):
                g_inst = reordered[k][1]
                res_id = g_inst.result_id
                if (
                    res_id
                    and g_inst.result_type is not None
                    and last_use.get(res_id, -1) >= end
                ):
                    var_name = _value_name(res_id, self._symbol_prefix)
                    self._lines.append(
                        f"{_slang_type(g_inst.result_type)} {var_name} = "
                        f"{_slang_zero_literal(g_inst.result_type)};"
                    )
                    self._predeclared_results.add(res_id)
            guard_expr = self._values[guard]
            self._lines.append(f"if ({guard_expr}) {{")
            for k in range(cursor, end):
                self._compile_instruction(reordered[k][1])
            self._lines.append("}")
            cursor = end

    def _classify_pure_instruction(
        self,
        inst: KernelInstruction,
        defined_values: set[str],
    ) -> tuple[bool, frozenset[str], frozenset[str]]:
        if not inst.result_id or inst.result_type is None:
            return False, frozenset(), frozenset()
        for op in inst.operands:
            if op.value_id and op.value_id not in defined_values:
                return False, frozenset(), frozenset()
        opcode = inst.opcode
        imm = inst.immediate_dict()
        if opcode == "load_attribute":
            attr = str(imm.get("attribute", ""))
            if attr not in self._fields:
                return False, frozenset(), frozenset()
            return True, frozenset({attr}), frozenset()
        if opcode == "load_parameter":
            stable_id = str(imm.get("parameter", ""))
            param = self._parameter_slots.get(stable_id)
            if param is None or param[1] != inst.result_type:
                return False, frozenset(), frozenset()
            if (
                inst.result_type.value_type is ValueType.TEXTURE2D
                and stable_id not in self._texture_parameters
            ):
                return False, frozenset(), frozenset()
            return True, frozenset(), frozenset({stable_id})
        if opcode == "random_f32":
            if "builtin.id" not in self._fields:
                return False, frozenset(), frozenset()
            return True, frozenset({"builtin.id"}), frozenset()
        if opcode.startswith("sample_shape_"):
            if "builtin.id" not in self._fields:
                return False, frozenset(), frozenset()
            shape = imm.get("shape")
            if shape == "mesh" and not opcode.endswith("position"):
                return False, frozenset(), frozenset()
            if shape == "sdf" and (
                not opcode.endswith("position")
                or imm.get("sdf_interface") not in self._volume_interfaces
            ):
                return False, frozenset(), frozenset()
            return True, frozenset({"builtin.id"}), frozenset()
        if opcode not in _STATELESS_PURE_OPCODES:
            return False, frozenset(), frozenset()
        if opcode == "load_uniform" and imm.get("name") != "delta_time":
            return False, frozenset(), frozenset()
        if (
            opcode
            in {
                "sample_vector_field",
                "sample_sdf_distance",
                "sample_sdf_gradient",
                "collide_sdf_position",
                "collide_sdf_velocity",
            }
            and imm.get("interface") not in self._volume_interfaces
        ):
            return False, frozenset(), frozenset()
        if opcode == "sample_mesh" and imm.get("interface") not in self._mesh_interfaces:
            return False, frozenset(), frozenset()
        if (
            opcode == "load_external_buffer"
            and imm.get("interface") not in self._external_tensor_slots
        ):
            return False, frozenset(), frozenset()
        return True, frozenset(), frozenset()

    def _written_state(
        self, inst: KernelInstruction
    ) -> tuple[frozenset[str], frozenset[str]]:
        opcode = inst.opcode
        if opcode == "store_attribute":
            return frozenset({str(inst.immediate_dict().get("attribute", ""))}), frozenset()
        if opcode == "store_parameter":
            return frozenset(), frozenset({str(inst.immediate_dict().get("parameter", ""))})
        if opcode == "collide_scene":
            imm = inst.immediate_dict()
            attrs = frozenset(
                str(imm[key])
                for key in _COLLIDE_SCENE_WRITTEN_ATTR_KEYS
                if imm.get(key)
            )
            return attrs, frozenset()
        if opcode in {"event_begin", "event_enqueue", "event_complete"}:
            imm = inst.immediate_dict()
            prefix = _event_state_prefix(int(imm["event_type_index"]))
            attrs = frozenset(k for k in self._fields if k.startswith(prefix))
            return attrs, frozenset()
        return frozenset(), frozenset()

    def _cse_pass(
        self, instructions: tuple[KernelInstruction, ...] | list[KernelInstruction]
    ) -> list[KernelInstruction]:
        remap: dict[str, str] = {}
        scope_stack: list[dict[Any, str]] = [{}]
        attr_version: dict[str, int] = {}
        param_version: dict[str, int] = {}
        defined_values: set[str] = set()
        out: list[KernelInstruction] = []

        for inst in instructions:
            if inst.operands and any(op.value_id in remap for op in inst.operands):
                new_operands = tuple(
                    KernelOperand(op.value_type, remap.get(op.value_id, op.value_id), op.literal)
                    if op.value_id in remap
                    else op
                    for op in inst.operands
                )
                inst = replace(inst, operands=new_operands)

            opcode = inst.opcode
            if opcode == "begin_if":
                scope_stack.append({})
                out.append(inst)
                continue
            if opcode == "end_if":
                if len(scope_stack) > 1:
                    scope_stack.pop()
                out.append(inst)
                continue

            is_pure, read_attrs, read_params = self._classify_pure_instruction(
                inst, defined_values
            )
            if is_pure:
                key = (
                    opcode,
                    inst.result_type,
                    tuple((k, _freeze_immediate(v)) for k, v in inst.immediates),
                    tuple(
                        (op.value_type, op.value_id, _freeze_immediate(op.literal))
                        for op in inst.operands
                    ),
                    tuple((a, attr_version.get(a, 0)) for a in sorted(read_attrs)),
                    tuple((p, param_version.get(p, 0)) for p in sorted(read_params)),
                )
                existing_id: str | None = None
                for scope in reversed(scope_stack):
                    found = scope.get(key)
                    if found is not None:
                        existing_id = found
                        break
                if existing_id is not None:
                    remap[inst.result_id] = existing_id
                    continue
                scope_stack[-1][key] = inst.result_id
                defined_values.add(inst.result_id)
                out.append(inst)
                continue

            w_attrs, w_params = self._written_state(inst)
            for a in w_attrs:
                attr_version[a] = attr_version.get(a, 0) + 1
            for p in w_params:
                param_version[p] = param_version.get(p, 0) + 1
            if inst.result_id:
                defined_values.add(inst.result_id)
            out.append(inst)

        return out

    def _optimize_linear_instructions(
        self, instructions: tuple[KernelInstruction, ...]
    ) -> list[KernelInstruction]:
        if len(instructions) < 2:
            return list(instructions)
        depth = 0
        for inst in instructions:
            if inst.opcode in {
                "suspend_frames",
                "suspend_seconds",
                "until_frames",
                "until_seconds",
            }:
                return list(instructions)
            if inst.opcode == "begin_if":
                if len(inst.operands) != 1 or not inst.operands[0].value_id:
                    return list(instructions)
                depth += 1
            elif inst.opcode == "end_if":
                depth -= 1
                if depth < 0:
                    return list(instructions)
        if depth != 0:
            return list(instructions)

        pass1 = self._cse_pass(instructions)
        has_if = any(inst.opcode == "begin_if" for inst in pass1)
        if not has_if:
            # Pure backward DCE on straight-line stages.
            defined_values: set[str] = set()
            pure_flags: list[bool] = []
            for inst in pass1:
                is_pure, _, _ = self._classify_pure_instruction(inst, defined_values)
                pure_flags.append(is_pure)
                if inst.result_id:
                    defined_values.add(inst.result_id)
            live: set[str] = set()
            kept_rev: list[KernelInstruction] = []
            for inst, is_pure in zip(reversed(pass1), reversed(pure_flags)):
                if is_pure and inst.result_id not in live:
                    continue
                for op in inst.operands:
                    if op.value_id:
                        live.add(op.value_id)
                kept_rev.append(inst)
            kept_rev.reverse()
            return kept_rev

        # Build nested _OptIfNode / _OptInstNode tree.
        next_uid = 0
        defined_values = set()
        frames: list[tuple[KernelInstruction, list[Any], set[str], set[str], set[str]]] = []
        root_items: list[Any] = []

        for inst in pass1:
            if inst.opcode == "begin_if":
                frames.append((inst, [], set(), set(), set()))
                continue
            if inst.opcode == "end_if":
                begin_inst, body_list, b_used, b_w_attrs, b_w_params = frames.pop()
                cond_id = begin_inst.operands[0].value_id
                node = _OptIfNode(
                    uid=next_uid,
                    cond_id=cond_id,
                    begin_inst=begin_inst,
                    end_inst=inst,
                    body=deque(body_list),
                    body_used_values=b_used,
                    write_attrs=b_w_attrs,
                    write_params=b_w_params,
                )
                next_uid += 1
                if frames:
                    parent = frames[-1]
                    parent[1].append(node)
                    parent[2].add(cond_id)
                    parent[2].update(b_used)
                    parent[3].update(b_w_attrs)
                    parent[4].update(b_w_params)
                else:
                    root_items.append(node)
                continue

            is_pure, r_attrs, r_params = self._classify_pure_instruction(
                inst, defined_values
            )
            w_attrs, w_params = (
                (frozenset(), frozenset()) if is_pure else self._written_state(inst)
            )
            if inst.result_id:
                defined_values.add(inst.result_id)
            used_vals = frozenset(
                op.value_id for op in inst.operands if op.value_id
            )
            inode = _OptInstNode(
                uid=next_uid,
                inst=inst,
                is_pure=is_pure,
                result_id=inst.result_id,
                used_values=used_vals,
                read_attrs=r_attrs,
                read_params=r_params,
                write_attrs=w_attrs,
                write_params=w_params,
            )
            next_uid += 1
            if frames:
                parent = frames[-1]
                parent[1].append(inode)
                parent[2].update(used_vals)
                parent[3].update(w_attrs)
                parent[4].update(w_params)
            else:
                root_items.append(inode)

        def optimize_block(items: list[Any]) -> list[Any]:
            kept: list[Any] = []
            pos_in_kept: dict[int, int] = {}
            cond_or_inst_users: dict[str, int] = {}
            body_users: dict[str, set[int]] = {}

            for item in reversed(items):
                if isinstance(item, _OptIfNode):
                    if not item.body:
                        continue
                    if (
                        kept
                        and isinstance(kept[-1], _OptIfNode)
                        and kept[-1].cond_id == item.cond_id
                    ):
                        target: _OptIfNode = kept[-1]
                        target.body.extendleft(reversed(item.body))
                        for u in item.body_used_values:
                            target.body_used_values.add(u)
                            body_users.setdefault(u, set()).add(target.uid)
                        target.write_attrs.update(item.write_attrs)
                        target.write_params.update(item.write_params)
                        continue

                    pos_in_kept[item.uid] = len(kept)
                    kept.append(item)
                    cond_or_inst_users[item.cond_id] = (
                        cond_or_inst_users.get(item.cond_id, 0) + 1
                    )
                    for u in item.body_used_values:
                        body_users.setdefault(u, set()).add(item.uid)
                    continue

                # _OptInstNode
                if not item.is_pure:
                    pos_in_kept[item.uid] = len(kept)
                    kept.append(item)
                    for u in item.used_values:
                        cond_or_inst_users[u] = cond_or_inst_users.get(u, 0) + 1
                    continue

                res = item.result_id
                if cond_or_inst_users.get(res, 0) == 0:
                    b_set = body_users.get(res)
                    if not b_set:
                        # Dead pure instruction.
                        continue
                    if len(b_set) == 1:
                        target_uid = next(iter(b_set))
                        target_idx = pos_in_kept[target_uid]
                        target_if: _OptIfNode = kept[target_idx]
                        can_sink = True
                        if item.read_attrs or item.read_params:
                            for k in range(len(kept) - 1, target_idx, -1):
                                intervening = kept[k]
                                if (item.read_attrs & intervening.write_attrs) or (
                                    item.read_params & intervening.write_params
                                ):
                                    can_sink = False
                                    break
                        if can_sink:
                            target_if.body.appendleft(item)
                            for u in item.used_values:
                                target_if.body_used_values.add(u)
                                body_users.setdefault(u, set()).add(target_uid)
                            continue

                pos_in_kept[item.uid] = len(kept)
                kept.append(item)
                for u in item.used_values:
                    cond_or_inst_users[u] = cond_or_inst_users.get(u, 0) + 1

            kept.reverse()
            final_items: list[Any] = []
            for item in kept:
                if isinstance(item, _OptIfNode):
                    opt_body = optimize_block(list(item.body))
                    if not opt_body:
                        continue
                    item.body = deque(opt_body)
                final_items.append(item)
            return final_items

        optimized_tree = optimize_block(root_items)

        flattened: list[KernelInstruction] = []

        def emit_tree(items: Any) -> None:
            for item in items:
                if isinstance(item, _OptIfNode):
                    flattened.append(item.begin_inst)
                    emit_tree(item.body)
                    flattened.append(item.end_inst)
                else:
                    flattened.append(item.inst)

        emit_tree(optimized_tree)
        return self._cse_pass(flattened)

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
        elif opcode == "force_stack_velocity":
            expression = f"inx_force_stack_velocity({', '.join(operands)})"
        elif opcode == "load_external_buffer":
            try:
                slot = self._external_tensor_slots[immediate["interface"]]
            except KeyError as exc:
                raise GpuParticleCompileError(
                    f"GPU kernel references unknown ExternalTensorInterface {immediate['interface']!r}"
                ) from exc
            expression = f"inx_load_external_buffer_{slot}({operands[0]})"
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
        if instruction.result_id in self._predeclared_results:
            self._lines.append(f"{result} = {expression};")
        else:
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
    layout["external_tensor_interfaces"] = _external_tensor_interface_layout(emitter)
    return layout


def _external_tensor_interface_layout(
    emitter: ParticleEmitterKernelIR,
) -> list[dict[str, Any]]:
    from .data_interface import ExternalTensorInterface

    interfaces = {
        interface.stable_id: interface
        for interface in emitter.data_interfaces
        if isinstance(interface, ExternalTensorInterface)
    }
    sampled: set[str] = set()
    for function in (
        emitter.init,
        emitter.update,
        emitter.contact,
        emitter.rendering,
    ):
        for instruction in function.instructions:
            if instruction.opcode != "load_external_buffer":
                continue
            stable_id = str(instruction.immediate_dict()["interface"])
            if stable_id not in interfaces:
                raise GpuParticleCompileError(
                    f"GPU kernel references unknown ExternalTensorInterface {stable_id!r}"
                )
            sampled.add(stable_id)
    by_slot: dict[int, ExternalTensorInterface] = {}
    result: list[dict[str, Any]] = []
    for stable_id in sorted(sampled):
        iface = interfaces[stable_id]
        prev = by_slot.get(iface.binding_slot)
        if prev is not None and prev.stable_id != iface.stable_id:
            raise GpuParticleCompileError(
                f"ExternalTensorInterface binding_slot {iface.binding_slot} is claimed by multiple interfaces "
                f"({prev.name!r} vs {iface.name!r})"
            )
        by_slot[iface.binding_slot] = iface
        result.append(iface.to_dict())
    return result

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

