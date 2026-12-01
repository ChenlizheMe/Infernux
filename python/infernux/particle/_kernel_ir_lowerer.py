"""HIR-to-Kernel-IR lowering pass for particle graphs."""

from __future__ import annotations

from .kernel_ir import (
    ATTRIBUTE_OPERATION_SPECS,
    Any,
    CoordinateSpace,
    KernelCapability,
    KernelCompileError,
    KernelExecutionLane,
    KernelFlowBlock,
    KernelInstruction,
    KernelJoinAll,
    KernelLifecycleFlow,
    KernelOperand,
    KernelParameter,
    KernelRuntimeContract,
    KernelSourceRef,
    KernelStage,
    KernelSuspensionPoint,
    Mapping,
    PORTABLE_TYPE_SYSTEM,
    ParticleEmitterHIR,
    ParticleEmitterKernelIR,
    ParticleEventTypeHIR,
    ParticleKernelFunction,
    ParticleKernelProgram,
    ParticleProgramHIR,
    ParticleStage,
    ParticleStageHIR,
    TypeRef,
    ValueType,
    _attribute_space_semantic,
    _authored_source_ref,
    _event_payload_state_id,
    _event_state_prefix,
    _kernel_semantic_hash,
    _lower_event_abi,
    math,
    particle_event_payload_port_id,
    replace,
)

class ParticleKernelLowerer:
    """Lower Particle Program HIR into backend-neutral executable kernels."""

    def lower(self, program: ParticleProgramHIR) -> ParticleKernelProgram:
        parameters = tuple(
            KernelParameter(
                parameter.stable_id,
                parameter.name,
                parameter.value_type,
                parameter.default,
                parameter.exposed,
                parameter.writable,
                parameter.slot,
            )
            for parameter in program.parameters
        )
        parameter_types = {
            parameter.stable_id: parameter.value_type
            for parameter in parameters
        }
        event_types = {
            event_type.type_index: event_type
            for event_type in program.events.event_types
        }
        emitters = tuple(
            self._lower_emitter(emitter, event_types, parameter_types)
            for emitter in program.emitters
        )
        events = _lower_event_abi(program.events)
        contract = KernelRuntimeContract()
        return ParticleKernelProgram(
            program.behavior_hash,
            _kernel_semantic_hash(parameters, emitters, events, contract),
            parameters,
            emitters,
            events,
            contract,
        )

    def _lower_emitter(
        self,
        emitter: ParticleEmitterHIR,
        event_types: Mapping[int, ParticleEventTypeHIR],
        parameter_types: Mapping[str, TypeRef],
    ) -> ParticleEmitterKernelIR:
        schema = list(
            (attribute.stable_id, attribute.value_type, attribute.default)
            for attribute in emitter.attributes
        )
        event_type_by_id = {
            event_type.stable_id: event_type for event_type in event_types.values()
        }
        event_flows = tuple(
            sorted(emitter.event_flows, key=lambda value: value.flow_id)
        )
        for event_flow in event_flows:
            event_type = event_type_by_id[event_flow.flow_id]
            prefix = _event_state_prefix(event_type.type_index)
            schema.extend(
                (
                    (f"{prefix}.head", TypeRef(ValueType.U32), 0),
                    (f"{prefix}.tail", TypeRef(ValueType.U32), 0),
                    (f"{prefix}.count", TypeRef(ValueType.U32), 0),
                    (f"{prefix}.active", TypeRef(ValueType.BOOL), False),
                )
            )
            for slot in range(event_type.queue_capacity):
                for field in event_type.fields:
                    schema.append(
                        (
                            _event_payload_state_id(
                                event_type.type_index, slot, field.stable_id
                            ),
                            field.value_type,
                            field.default,
                        )
                    )
        schema = tuple(schema)
        types = {stable_id: value_type for stable_id, value_type, _default in schema}
        defaults = {stable_id: default for stable_id, _value_type, default in schema}
        lifecycle_stages = tuple(
            stage
            for stage in (
                emitter.init,
                emitter.update,
                emitter.collision_enter,
                emitter.collision_stay,
                emitter.collision_exit,
                *event_flows,
                emitter.rendering,
            )
            if stage is not None
        )
        continuation_program_counters = {}
        suspension_sources = []
        for program_counter, (stage, suspension) in enumerate(
            (
                (stage, item)
                for stage in lifecycle_stages
                for item in stage.flow.suspensions
            ),
            start=1,
        ):
            key = (stage.stage, stage.flow_id, suspension.node_uid)
            continuation_program_counters[key] = program_counter
            suspension_sources.append((stage, suspension, program_counter))
        operation_instruction_ranges = {}
        init = self._lower_init(
            emitter,
            types,
            defaults,
            event_types,
            parameter_types,
            continuation_program_counters,
            operation_instruction_ranges,
        )
        update = self._lower_update(
            emitter,
            types,
            event_types,
            parameter_types,
            continuation_program_counters,
            operation_instruction_ranges,
        )
        contact = self._lower_contact(
            emitter,
            types,
            event_types,
            parameter_types,
            continuation_program_counters,
            operation_instruction_ranges,
        )
        rendering = self._lower_rendering(
            emitter,
            types,
            event_types,
            parameter_types,
            continuation_program_counters,
            operation_instruction_ranges,
        )
        flows = tuple(
            self._lower_lifecycle_flow(
                stage,
                {
                    ParticleStage.INIT: init,
                    ParticleStage.UPDATE: update,
                    ParticleStage.COLLISION_ENTER: contact,
                    ParticleStage.COLLISION_STAY: contact,
                    ParticleStage.COLLISION_EXIT: contact,
                    ParticleStage.EVENT: update,
                    ParticleStage.RENDERING: rendering,
                }[stage.stage],
                operation_instruction_ranges,
            )
            for stage in lifecycle_stages
        )
        flow_by_stage = {
            (flow.lifecycle_stage, flow.flow_id): flow for flow in flows
        }
        instruction_locations = {}
        for function in (init, update, contact, rendering):
            for instruction_index, instruction in enumerate(function.instructions):
                if instruction.opcode not in {
                    "suspend_frames",
                    "suspend_seconds",
                    "until_frames",
                    "until_seconds",
                }:
                    continue
                lifecycle_stage = ParticleStage(
                    instruction.immediate_dict()["lifecycle_stage"]
                )
                flow_id = str(instruction.immediate_dict().get("flow_id", ""))
                instruction_locations[(lifecycle_stage, flow_id, instruction.source.node_uid)] = (
                    instruction_index
                )
        suspensions = tuple(
            KernelSuspensionPoint(
                stage.stage,
                stage.flow_id,
                suspension.kind,
                suspension.lane_index,
                suspension.lane_stable_id,
                program_counter,
                suspension.resume_program_counter,
                (
                    next(
                        block.instruction_begin
                        for block in flow_by_stage[(stage.stage, stage.flow_id)].blocks
                        if block.source_node_uid == suspension.resume_node_uid
                    )
                    if suspension.resume_node_uid
                    else -1
                ),
                instruction_locations[(stage.stage, stage.flow_id, suspension.node_uid)],
                suspension.node_uid,
                suspension.resume_node_uid,
            )
            for stage, suspension, program_counter in suspension_sources
        )
        emitter_ir = ParticleEmitterKernelIR(
            emitter.stable_id,
            emitter.settings.seed,
            schema,
            init,
            update,
            contact,
            rendering,
            flows,
            emitter.data_interfaces,
            suspensions,
        )
        return replace(
            emitter_ir,
            supports_fused_update_rendering=bool(
                emitter_ir.update_render_fusion_capability()["eligible"]
            ),
        )

    @staticmethod
    def _lower_lifecycle_flow(
        stage_hir: ParticleStageHIR,
        function: ParticleKernelFunction,
        operation_instruction_ranges: Mapping[
            tuple[ParticleStage, str, str], tuple[int, int]
        ],
    ) -> KernelLifecycleFlow:
        block_ranges: list[tuple[int, int] | None] = []
        for block in stage_hir.flow.blocks:
            ranges = []
            for operation in block.operations:
                instruction_range = operation_instruction_ranges.get(
                    (stage_hir.stage, stage_hir.flow_id, operation.source_node_uid)
                )
                if instruction_range is None:
                    raise KernelCompileError(
                        "kernel lifecycle operation "
                        f"{stage_hir.stage.value}:{operation.source_node_uid!r} "
                        "has no instruction range"
                    )
                ranges.append(instruction_range)
            block_ranges.append(
                (ranges[0][0], ranges[-1][1]) if ranges else None
            )
        next_instruction = len(function.instructions)
        resolved_ranges = [None] * len(block_ranges)
        for index in range(len(block_ranges) - 1, -1, -1):
            instruction_range = block_ranges[index]
            if instruction_range is None:
                resolved_ranges[index] = (next_instruction, next_instruction)
            else:
                resolved_ranges[index] = instruction_range
                next_instruction = instruction_range[0]
        blocks = tuple(
            KernelFlowBlock(
                block.node_uid,
                block.lane_index,
                resolved_ranges[index][0],
                resolved_ranges[index][1],
            )
            for index, block in enumerate(stage_hir.flow.blocks)
        )
        return KernelLifecycleFlow(
            stage_hir.stage,
            function.stage,
            stage_hir.flow_id,
            stage_hir.flow.entry_node_uid,
            tuple(
                KernelExecutionLane(
                    lane.stable_id,
                    lane.index,
                    lane.parent_index,
                    lane.source_node_uid,
                    lane.source_port_id,
                )
                for lane in stage_hir.flow.lanes
            ),
            blocks,
            tuple(
                KernelJoinAll(
                    join.node_uid,
                    join.input_lane_indices,
                    join.output_lane_index,
                )
                for join in stage_hir.flow.joins
            ),
        )

    @staticmethod
    def _lower_suspension(
        builder,
        stage_hir,
        operation,
        expression_values,
        source,
        continuation_program_counters,
    ) -> None:
        suspension = next(
            (
                item
                for item in stage_hir.flow.suspensions
                if item.node_uid == operation.source_node_uid
            ),
            None,
        )
        if suspension is None:
            raise KernelCompileError(
                f"Wait operation {operation.source_node_uid!r} has no HIR suspension descriptor"
            )
        program_counter = continuation_program_counters.get(
            (stage_hir.stage, stage_hir.flow_id, operation.source_node_uid)
        )
        if program_counter is None:
            raise KernelCompileError(
                f"Wait operation {operation.source_node_uid!r} has no emitter continuation program counter"
            )
        parameter_name = "frames" if operation.opcode.endswith("_frames") else "seconds"
        value_type = TypeRef(
            ValueType.I32
            if operation.opcode.endswith("_frames")
            else ValueType.F32
        )
        duration = builder.operation_value(
            parameter_name,
            dict(operation.value_bindings),
            expression_values,
            operation.parameter_dict(),
            value_type,
            source,
        )
        builder.emit_void(
            {
                "control.wait_frames": "suspend_frames",
                "control.wait_seconds": "suspend_seconds",
                "control.until_frames": "until_frames",
                "control.until_seconds": "until_seconds",
            }[operation.opcode],
            (duration,),
            {
                "lifecycle_stage": stage_hir.stage.value,
                "flow_id": stage_hir.flow_id,
                "lane_index": suspension.lane_index,
                "lane_stable_id": suspension.lane_stable_id,
                "resume_program_counter": program_counter,
            },
            source,
        )

    @staticmethod
    def _lower_operation_expressions(builder, stage, operation) -> dict[str, str]:
        required_outputs = {
            result_id
            for _property_id, result_id in operation.value_bindings
        }
        required_outputs.update(
            predicate.value_id
            for predicate in operation.execution_predicates
            if predicate.value_id
        )
        return builder.lower_expressions(stage, required_outputs)

    @staticmethod
    def _lower_attribute_modification(
        builder,
        operation,
        expression_values,
        attribute_types,
        source,
    ) -> None:
        parameters = operation.parameter_dict()
        if operation.opcode in {"attribute.modify_cache", "attribute.modify_named"}:
            stable_id = str(parameters["attribute"])
            property_name = "value"
            degrees_input = False
        else:
            stable_id, property_name, degrees_input = ATTRIBUTE_OPERATION_SPECS[
                operation.opcode
            ]
        value = builder.operation_value(
            property_name,
            dict(operation.value_bindings),
            expression_values,
            parameters,
            attribute_types[stable_id],
            source,
            space_semantic=_attribute_space_semantic(stable_id),
        )
        if degrees_input:
            value = builder.emit(
                "multiply",
                attribute_types[stable_id],
                (
                    value,
                    builder.constant(TypeRef(ValueType.F32), math.pi / 180.0, source),
                ),
                {},
                source,
            )
        composition = str(parameters.get("composition", "set"))
        if composition != "set":
            current = builder.load(stable_id, source)
            value = builder.emit(
                {"add": "add", "multiply": "multiply"}[composition],
                attribute_types[stable_id],
                (current, value),
                {},
                source,
            )
        builder.store(stable_id, value, source)

    @staticmethod
    def _lower_attribute_capture(builder, operation, source) -> None:
        parameters = operation.parameter_dict()
        value = builder.load(str(parameters["attribute"]), source)
        builder.store(str(parameters["snapshot"]), value, source)

    @staticmethod
    def _lower_force_stack(
        builder,
        operation,
        expression_values,
        attribute_types,
        delta_time,
        source,
    ) -> None:
        parameters = operation.parameter_dict()
        bindings = dict(operation.value_bindings)
        vec3_sim = attribute_types["builtin.velocity"]
        scalar_type = TypeRef(ValueType.F32)
        position = builder.load("builtin.position", source)
        velocity = builder.load("builtin.velocity", source)
        gravity = builder.operation_value(
            "gravity", bindings, expression_values, parameters, vec3_sim, source
        )
        drag = builder.operation_value(
            "drag", bindings, expression_values, parameters, scalar_type, source
        )
        vortex_axis = builder.operation_value(
            "vortex_axis", bindings, expression_values, parameters, vec3_sim, source
        )
        vortex_strength = builder.operation_value(
            "vortex_strength", bindings, expression_values, parameters, scalar_type, source
        )
        attractor_target = builder.operation_value(
            "attractor_target",
            bindings,
            expression_values,
            parameters,
            vec3_sim,
            source,
            space_semantic="position",
        )
        attractor_strength = builder.operation_value(
            "attractor_strength",
            bindings,
            expression_values,
            parameters,
            scalar_type,
            source,
        )
        next_velocity = builder.emit(
            "force_stack_velocity",
            vec3_sim,
            (
                position,
                velocity,
                gravity,
                drag,
                vortex_axis,
                vortex_strength,
                attractor_target,
                attractor_strength,
                delta_time,
            ),
            {},
            source,
        )
        builder.store("builtin.velocity", next_velocity, source)

    @staticmethod
    def _lower_target_position(
        builder,
        operation,
        expression_values,
        attribute_types,
        delta_time,
        source,
    ) -> None:
        parameters = operation.parameter_dict()
        bindings = dict(operation.value_bindings)
        vector_type = attribute_types["builtin.position"]
        scalar_type = TypeRef(ValueType.F32)
        position = builder.load("builtin.position", source)
        velocity = builder.load("builtin.velocity", source)
        target = builder.operation_value(
            "target",
            bindings,
            expression_values,
            parameters,
            vector_type,
            source,
            space_semantic="position",
        )
        controls = tuple(
            builder.operation_value(
                name,
                bindings,
                expression_values,
                parameters,
                scalar_type,
                source,
            )
            for name in ("speed", "responsiveness", "arrival_radius")
        )
        steered_velocity = builder.emit(
            "target_position_velocity",
            attribute_types["builtin.velocity"],
            (position, velocity, target, *controls, delta_time),
            {},
            source,
        )
        builder.store("builtin.velocity", steered_velocity, source)

    @staticmethod
    def _lower_emitter_shape(builder, operation, attribute_types, source) -> None:
        parameters = operation.parameter_dict()
        shape_parameters = {
            "shape": parameters["shape"],
            "shape_space": parameters["shape_space"],
            "radius": parameters["shape_radius"],
            "angle_degrees": parameters["shape_angle_degrees"],
            "dimensions": parameters["shape_dimensions"],
            "mesh": parameters["shape_mesh"],
            "mesh_mode": parameters["shape_mesh_mode"],
            "sdf_interface": parameters["shape_sdf_interface"],
            "sdf_mode": parameters["shape_sdf_mode"],
            "random_slots": list(builder.next_random_slots(3)),
        }
        shape_space = (
            CoordinateSpace.SIMULATION
            if parameters["shape"] == "sdf"
            else CoordinateSpace(parameters["shape_space"])
        )
        shape_type = TypeRef(ValueType.VEC3, shape_space)
        position = builder.emit(
            "sample_shape_position",
            shape_type,
            (),
            shape_parameters,
            source,
        )
        if shape_type != attribute_types["builtin.position"]:
            position = builder.emit(
                "convert_space",
                attribute_types["builtin.position"],
                (position,),
                {
                    "from": shape_type.space.value,
                    "to": attribute_types["builtin.position"].space.value,
                    "semantic": "position",
                },
                source,
            )
        builder.store("builtin.position", position, source)

    @staticmethod
    def _integrate_update_position(builder, attribute_types, delta_time) -> None:
        source = KernelSourceRef(operation="update.integrate_position")
        position = builder.load("builtin.position", source)
        velocity = builder.load("builtin.velocity", source)
        displacement = builder.emit(
            "multiply",
            attribute_types["builtin.position"],
            (velocity, delta_time),
            {},
            source,
        )
        position = builder.emit(
            "add",
            attribute_types["builtin.position"],
            (position, displacement),
            {},
            source,
        )
        builder.store("builtin.position", position, source)

    @staticmethod
    def _lower_collision(
        builder,
        operation,
        expression_values,
        attribute_types,
        source,
    ) -> None:
        parameters = operation.parameter_dict()
        bindings = dict(operation.value_bindings)
        position = builder.load("builtin.position", source)
        velocity = builder.load("builtin.velocity", source)
        if operation.opcode == "collision.plane":
            point = builder.operation_value(
                "point",
                bindings,
                expression_values,
                parameters,
                attribute_types["builtin.position"],
                source,
                space_semantic="position",
            )
            normal = builder.operation_value(
                "normal",
                bindings,
                expression_values,
                parameters,
                attribute_types["builtin.position"],
                source,
            )
            radius = builder.operation_value(
                "radius",
                bindings,
                expression_values,
                parameters,
                TypeRef(ValueType.F32),
                source,
            )
            collision_operands = (position, velocity, point, normal, radius)
        elif operation.opcode == "collision.sphere":
            center = builder.operation_value(
                "center",
                bindings,
                expression_values,
                parameters,
                attribute_types["builtin.position"],
                source,
                space_semantic="position",
            )
            sphere_radius = builder.operation_value(
                "sphere_radius",
                bindings,
                expression_values,
                parameters,
                TypeRef(ValueType.F32),
                source,
            )
            particle_radius = builder.operation_value(
                "particle_radius",
                bindings,
                expression_values,
                parameters,
                TypeRef(ValueType.F32),
                source,
            )
            collision_operands = (
                position,
                velocity,
                center,
                sphere_radius,
                particle_radius,
            )
        elif operation.opcode == "collision.sdf":
            particle_radius = builder.operation_value(
                "particle_radius",
                bindings,
                expression_values,
                parameters,
                TypeRef(ValueType.F32),
                source,
            )
            collision_operands = (position, velocity, particle_radius)
        else:
            raise KernelCompileError(
                f"unsupported Update collision operation {operation.opcode!r}"
            )
        restitution = builder.operation_value(
            "restitution",
            bindings,
            expression_values,
            parameters,
            TypeRef(ValueType.F32),
            source,
        )
        friction = builder.operation_value(
            "friction",
            bindings,
            expression_values,
            parameters,
            TypeRef(ValueType.F32),
            source,
        )
        collision_operands += (restitution, friction)
        opcode_prefix = operation.opcode.replace("collision.", "collide_")
        immediates = (
            {
                "interface": parameters["interface"],
                "inverted": parameters["inverted"],
            }
            if operation.opcode == "collision.sdf"
            else {}
        )
        resolved_position = builder.emit(
            f"{opcode_prefix}_position",
            attribute_types["builtin.position"],
            collision_operands,
            immediates,
            source,
        )
        resolved_velocity = builder.emit(
            f"{opcode_prefix}_velocity",
            attribute_types["builtin.velocity"],
            collision_operands,
            immediates,
            source,
        )
        builder.store("builtin.position", resolved_position, source)
        builder.store("builtin.velocity", resolved_velocity, source)

    @staticmethod
    def _collect_scene_contacts(builder, attribute_types, settings) -> None:
        source = KernelSourceRef(operation="update.collect_scene_contacts")
        position = builder.load("builtin.position", source)
        velocity = builder.load("builtin.velocity", source)
        size = builder.load("builtin.size", source)
        half = builder.constant(TypeRef(ValueType.F32), 0.5, source)
        radius = builder.emit(
            "multiply", TypeRef(ValueType.F32), (size, half), {}, source
        )
        layer_mask = builder.constant(
            TypeRef(ValueType.U32), settings.collision_layer_mask, source
        )
        include_triggers = builder.constant(
            TypeRef(ValueType.BOOL), settings.collision_include_triggers, source
        )
        bounce_scale = builder.constant(
            TypeRef(ValueType.F32), float(settings.collision_bounce_scale), source
        )
        friction_scale = builder.constant(
            TypeRef(ValueType.F32), float(settings.collision_friction_scale), source
        )
        builder.emit_void(
            "collide_scene",
            (
                position,
                velocity,
                radius,
                layer_mask,
                include_triggers,
                bounce_scale,
                friction_scale,
            ),
            {
                "position_attribute": "builtin.position",
                "velocity_attribute": "builtin.velocity",
                "hit_attribute": "builtin.collision_hit",
                "normal_attribute": "builtin.collision_normal",
                "point_attribute": "builtin.collision_point",
                "relative_velocity_attribute": "builtin.collision_relative_velocity",
                "penetration_attribute": "builtin.collision_penetration",
                "trigger_attribute": "builtin.collision_is_trigger",
                "material_attribute": "builtin.collision_material",
                "collider_id_low_attribute": "builtin.collision_collider_id_low",
                "collider_id_high_attribute": "builtin.collision_collider_id_high",
            },
            source,
        )
        builder.written_attributes.update(
            {
                "builtin.position",
                "builtin.velocity",
                "builtin.collision_hit",
                "builtin.collision_normal",
                "builtin.collision_point",
                "builtin.collision_relative_velocity",
                "builtin.collision_penetration",
                "builtin.collision_is_trigger",
                "builtin.collision_material",
                "builtin.collision_collider_id_low",
                "builtin.collision_collider_id_high",
            }
        )

    def _lower_init(
        self,
        emitter,
        attribute_types,
        defaults,
        event_types,
        parameter_types,
        continuation_program_counters,
        operation_instruction_ranges,
    ) -> ParticleKernelFunction:
        builder = _KernelBuilder(KernelStage.INIT, attribute_types, parameter_types)
        delta_time = builder.emit(
            "load_uniform",
            TypeRef(ValueType.F32),
            (),
            {"name": "delta_time"},
            KernelSourceRef(operation="init.delta_time"),
        )
        for stable_id in sorted(defaults):
            if stable_id == "builtin.id":
                continue
            value = builder.constant(
                attribute_types[stable_id],
                defaults[stable_id],
                KernelSourceRef(operation="attribute.default"),
            )
            builder.store(stable_id, value, KernelSourceRef(operation="attribute.default"))

        for operation in emitter.init.flow.iter_operations():
            instruction_begin = len(builder.instructions)
            source = _authored_source_ref(
                emitter.init,
                operation.source_node_uid,
                operation=f"init.{operation.opcode}",
            )
            expression_values = self._lower_operation_expressions(
                builder, emitter.init, operation
            )
            parameters = operation.parameter_dict()
            bindings = dict(operation.value_bindings)
            if operation.opcode in {"control.if", "control.join_all", "control.merge"}:
                operation_instruction_ranges[
                    (emitter.init.stage, emitter.init.flow_id, operation.source_node_uid)
                ] = (instruction_begin, len(builder.instructions))
                continue
            guard = builder.execution_guard(operation, expression_values, source)
            builder.begin_guard(guard, source)
            if operation.opcode in {
                "control.wait_frames",
                "control.wait_seconds",
                "control.until_frames",
                "control.until_seconds",
            }:
                self._lower_suspension(
                    builder,
                    emitter.init,
                    operation,
                    expression_values,
                    source,
                    continuation_program_counters,
                )
            elif operation.opcode == "emitter.sample_shape":
                self._lower_emitter_shape(
                    builder, operation, attribute_types, source
                )
            elif operation.opcode in ATTRIBUTE_OPERATION_SPECS or operation.opcode in {
                "attribute.modify_cache",
                "attribute.modify_named",
            }:
                self._lower_attribute_modification(
                    builder,
                    operation,
                    expression_values,
                    attribute_types,
                    source,
                )
            elif operation.opcode == "attribute.capture":
                self._lower_attribute_capture(builder, operation, source)
            elif operation.opcode == "motion.target_position":
                self._lower_target_position(
                    builder,
                    operation,
                    expression_values,
                    attribute_types,
                    delta_time,
                    source,
                )
            elif operation.opcode == "motion.force_stack":
                self._lower_force_stack(
                    builder,
                    operation,
                    expression_values,
                    attribute_types,
                    delta_time,
                    source,
                )
            elif operation.opcode == "lifecycle.kill_if":
                condition = builder.operation_value(
                    "condition",
                    bindings,
                    expression_values,
                    parameters,
                    TypeRef(ValueType.BOOL),
                    source,
                )
                builder.emit_void("kill_if", (condition,), {}, source)
            elif operation.opcode == "event.trigger":
                self._lower_event_trigger(
                    builder,
                    operation,
                    expression_values,
                    event_types,
                    source,
                )
            elif operation.opcode == "emitter.burst":
                self._lower_emitter_burst(builder, operation, expression_values, source)
            elif operation.opcode == "emitter.set_playing":
                self._lower_emitter_playing(builder, operation, expression_values, source)
            elif operation.opcode == "parameter.store":
                self._lower_parameter_store(
                    builder, operation, expression_values, parameter_types, source
                )
            elif operation.opcode in {
                "collision.plane",
                "collision.sphere",
                "collision.sdf",
            }:
                self._lower_collision(
                    builder,
                    operation,
                    expression_values,
                    attribute_types,
                    source,
                )
            else:
                raise KernelCompileError(f"unsupported Init operation {operation.opcode!r}")
            builder.end_guard(guard, source)
            operation_instruction_ranges[
                (emitter.init.stage, emitter.init.flow_id, operation.source_node_uid)
            ] = (instruction_begin, len(builder.instructions))
        return builder.finish()

    def _lower_update(
        self,
        emitter,
        attribute_types,
        event_types,
        parameter_types,
        continuation_program_counters,
        operation_instruction_ranges,
    ) -> ParticleKernelFunction:
        builder = _KernelBuilder(KernelStage.UPDATE, attribute_types, parameter_types)
        delta_time = builder.emit(
            "load_uniform",
            TypeRef(ValueType.F32),
            (),
            {"name": "delta_time"},
            KernelSourceRef(operation="update.delta_time"),
        )
        age = builder.load("builtin.age", KernelSourceRef(operation="update.age"))
        new_age = builder.emit(
            "add", TypeRef(ValueType.F32), (age, delta_time), {}, KernelSourceRef(operation="update.age")
        )
        builder.store("builtin.age", new_age, KernelSourceRef(operation="update.age"))
        if "builtin.collision_hit" in attribute_types:
            builder.store(
                "builtin.collision_hit",
                builder.constant(
                    TypeRef(ValueType.BOOL),
                    False,
                    KernelSourceRef(operation="update.reset_collision"),
                ),
                KernelSourceRef(operation="update.reset_collision"),
            )
        collision_opcodes = {
            "collision.plane",
            "collision.sphere",
            "collision.sdf",
        }
        operation_stream = tuple(
            (emitter.update, operation)
            for operation in emitter.update.flow.iter_operations()
        ) + tuple(
            (event_flow, operation)
            for event_flow in emitter.event_flows
            for operation in event_flow.flow.iter_operations()
        )
        event_types_by_id = {
            event_type.stable_id: event_type for event_type in event_types.values()
        }
        event_guards = {
            event_flow.flow_id: builder.emit(
                "event_begin",
                TypeRef(ValueType.BOOL),
                (),
                {
                    "event_type_index": event_types_by_id[event_flow.flow_id].type_index,
                    "queue_capacity": event_types_by_id[event_flow.flow_id].queue_capacity,
                },
                KernelSourceRef(operation=f"event.{event_flow.flow_id}.begin"),
            )
            for event_flow in emitter.event_flows
        }
        position_integrated = False

        for stage_hir, operation in operation_stream:
            if operation.opcode in collision_opcodes and not position_integrated:
                self._integrate_update_position(builder, attribute_types, delta_time)
                position_integrated = True
            instruction_begin = len(builder.instructions)
            source = _authored_source_ref(
                stage_hir,
                operation.source_node_uid,
                operation=f"{stage_hir.stage.value}.{operation.opcode}",
            )
            expression_values = self._lower_operation_expressions(
                builder, stage_hir, operation
            )
            parameters = operation.parameter_dict()
            bindings = dict(operation.value_bindings)
            if operation.opcode in {"control.if", "control.join_all", "control.merge"}:
                operation_instruction_ranges[
                    (stage_hir.stage, stage_hir.flow_id, operation.source_node_uid)
                ] = (instruction_begin, len(builder.instructions))
                continue
            guard = builder.execution_guard(operation, expression_values, source)
            if stage_hir.stage is ParticleStage.EVENT:
                event_guard = event_guards[stage_hir.flow_id]
                guard = (
                    builder.emit(
                        "logical_and",
                        TypeRef(ValueType.BOOL),
                        (event_guard, guard),
                        {},
                        source,
                    )
                    if guard
                    else event_guard
                )
            builder.begin_guard(guard, source)
            if operation.opcode in {
                "control.wait_frames",
                "control.wait_seconds",
                "control.until_frames",
                "control.until_seconds",
            }:
                self._lower_suspension(
                    builder,
                    stage_hir,
                    operation,
                    expression_values,
                    source,
                    continuation_program_counters,
                )
            elif operation.opcode in ATTRIBUTE_OPERATION_SPECS or operation.opcode in {
                "attribute.modify_cache",
                "attribute.modify_named",
            }:
                self._lower_attribute_modification(
                    builder,
                    operation,
                    expression_values,
                    attribute_types,
                    source,
                )
            elif operation.opcode == "motion.target_position":
                self._lower_target_position(
                    builder,
                    operation,
                    expression_values,
                    attribute_types,
                    delta_time,
                    source,
                )
            elif operation.opcode == "motion.force_stack":
                self._lower_force_stack(
                    builder,
                    operation,
                    expression_values,
                    attribute_types,
                    delta_time,
                    source,
                )
            elif operation.opcode == "attribute.capture":
                self._lower_attribute_capture(builder, operation, source)
            elif operation.opcode == "emitter.sample_shape":
                self._lower_emitter_shape(
                    builder, operation, attribute_types, source
                )
            elif operation.opcode == "lifecycle.kill_if":
                condition = builder.operation_value(
                    "condition",
                    bindings,
                    expression_values,
                    parameters,
                    TypeRef(ValueType.BOOL),
                    source,
                )
                builder.emit_void("kill_if", (condition,), {}, source)
            elif operation.opcode == "event.trigger":
                self._lower_event_trigger(
                    builder,
                    operation,
                    expression_values,
                    event_types,
                    source,
                )
            elif operation.opcode == "emitter.burst":
                self._lower_emitter_burst(builder, operation, expression_values, source)
            elif operation.opcode == "emitter.set_playing":
                self._lower_emitter_playing(builder, operation, expression_values, source)
            elif operation.opcode == "parameter.store":
                self._lower_parameter_store(
                    builder, operation, expression_values, parameter_types, source
                )
            elif operation.opcode in collision_opcodes:
                self._lower_collision(
                    builder,
                    operation,
                    expression_values,
                    attribute_types,
                    source,
                )
            else:
                raise KernelCompileError(f"unsupported Update operation {operation.opcode!r}")
            builder.end_guard(guard, source)
            operation_instruction_ranges[
                (stage_hir.stage, stage_hir.flow_id, operation.source_node_uid)
            ] = (instruction_begin, len(builder.instructions))

        for event_flow in emitter.event_flows:
            event_type = event_types_by_id[event_flow.flow_id]
            builder.emit_void(
                "event_complete",
                (event_guards[event_flow.flow_id],),
                {
                    "event_type_index": event_type.type_index,
                    "queue_capacity": event_type.queue_capacity,
                    "flow_id": event_flow.flow_id,
                },
                KernelSourceRef(operation=f"event.{event_flow.flow_id}.complete"),
            )

        if emitter.settings.collision_enabled:
            if not position_integrated:
                self._integrate_update_position(builder, attribute_types, delta_time)
                position_integrated = True
            self._collect_scene_contacts(
                builder, attribute_types, emitter.settings
            )
        if not position_integrated:
            self._integrate_update_position(builder, attribute_types, delta_time)
        lifetime = builder.load("builtin.lifetime", KernelSourceRef(operation="update.kill_expired"))
        alive = builder.emit(
            "less_than",
            TypeRef(ValueType.BOOL),
            (new_age, lifetime),
            {},
            KernelSourceRef(operation="update.kill_expired"),
        )
        expired = builder.emit(
            "logical_not",
            TypeRef(ValueType.BOOL),
            (alive,),
            {},
            KernelSourceRef(operation="update.kill_expired"),
        )
        builder.emit_void(
            "kill_if",
            (expired,),
            {},
            KernelSourceRef(operation="update.kill_expired"),
        )
        return builder.finish()

    def _lower_contact(
        self,
        emitter,
        attribute_types,
        event_types,
        parameter_types,
        continuation_program_counters,
        operation_instruction_ranges,
    ) -> ParticleKernelFunction:
        builder = _KernelBuilder(KernelStage.CONTACT, attribute_types, parameter_types)
        delta_time = builder.emit(
            "load_uniform",
            TypeRef(ValueType.F32),
            (),
            {"name": "delta_time"},
            KernelSourceRef(operation="contact.delta_time"),
        )
        lifecycles = tuple(
            stage
            for stage in (
                emitter.collision_enter,
                emitter.collision_stay,
                emitter.collision_exit,
            )
            if stage is not None
        )
        for stage_hir in lifecycles:
            for operation in stage_hir.flow.iter_operations():
                instruction_begin = len(builder.instructions)
                source = _authored_source_ref(
                    stage_hir,
                    operation.source_node_uid,
                    operation=f"{stage_hir.stage.value}.{operation.opcode}",
                )
                expression_values = self._lower_operation_expressions(
                    builder, stage_hir, operation
                )
                parameters = operation.parameter_dict()
                bindings = dict(operation.value_bindings)
                if operation.opcode in {"control.if", "control.join_all", "control.merge"}:
                    operation_instruction_ranges[
                        (stage_hir.stage, stage_hir.flow_id, operation.source_node_uid)
                    ] = (instruction_begin, len(builder.instructions))
                    continue
                guard = builder.execution_guard(operation, expression_values, source)
                builder.begin_guard(guard, source)
                if operation.opcode in {
                    "control.wait_frames",
                    "control.wait_seconds",
                    "control.until_frames",
                    "control.until_seconds",
                }:
                    self._lower_suspension(
                        builder,
                        stage_hir,
                        operation,
                        expression_values,
                        source,
                        continuation_program_counters,
                    )
                elif (
                    operation.opcode in ATTRIBUTE_OPERATION_SPECS
                    or operation.opcode
                    in {"attribute.modify_cache", "attribute.modify_named"}
                ):
                    self._lower_attribute_modification(
                        builder,
                        operation,
                        expression_values,
                        attribute_types,
                        source,
                    )
                elif operation.opcode == "attribute.capture":
                    self._lower_attribute_capture(builder, operation, source)
                elif operation.opcode == "emitter.sample_shape":
                    self._lower_emitter_shape(
                        builder, operation, attribute_types, source
                    )
                elif operation.opcode == "motion.target_position":
                    self._lower_target_position(
                        builder,
                        operation,
                        expression_values,
                        attribute_types,
                        delta_time,
                        source,
                    )
                elif operation.opcode == "motion.force_stack":
                    self._lower_force_stack(
                        builder,
                        operation,
                        expression_values,
                        attribute_types,
                        delta_time,
                        source,
                    )
                elif operation.opcode == "lifecycle.kill_if":
                    condition = builder.operation_value(
                        "condition",
                        bindings,
                        expression_values,
                        parameters,
                        TypeRef(ValueType.BOOL),
                        source,
                    )
                    builder.emit_void("kill_if", (condition,), {}, source)
                elif operation.opcode == "event.trigger":
                    self._lower_event_trigger(
                        builder,
                        operation,
                        expression_values,
                        event_types,
                        source,
                    )
                elif operation.opcode == "emitter.burst":
                    self._lower_emitter_burst(
                        builder, operation, expression_values, source
                    )
                elif operation.opcode == "emitter.set_playing":
                    self._lower_emitter_playing(
                        builder, operation, expression_values, source
                    )
                elif operation.opcode == "parameter.store":
                    self._lower_parameter_store(
                        builder, operation, expression_values, parameter_types, source
                    )
                elif operation.opcode in {
                    "collision.plane",
                    "collision.sphere",
                    "collision.sdf",
                    "neural.sdf_collision",
                }:
                    self._lower_collision(
                        builder,
                        operation,
                        expression_values,
                        attribute_types,
                        source,
                    )
                else:
                    raise KernelCompileError(
                        f"unsupported Contact operation {operation.opcode!r}"
                    )
                builder.end_guard(guard, source)
                operation_instruction_ranges[
                    (stage_hir.stage, stage_hir.flow_id, operation.source_node_uid)
                ] = (instruction_begin, len(builder.instructions))
        return builder.finish()

    def _lower_rendering(
        self,
        emitter,
        attribute_types,
        event_types,
        parameter_types,
        continuation_program_counters,
        operation_instruction_ranges,
    ) -> ParticleKernelFunction:
        builder = _KernelBuilder(KernelStage.RENDERING, attribute_types, parameter_types)
        delta_time = builder.emit(
            "load_uniform",
            TypeRef(ValueType.F32),
            (),
            {"name": "delta_time"},
            KernelSourceRef(operation="rendering.delta_time"),
        )
        for operation in emitter.rendering.flow.iter_operations():
            instruction_begin = len(builder.instructions)
            source = _authored_source_ref(
                emitter.rendering,
                operation.source_node_uid,
                operation=f"rendering.{operation.opcode}",
            )
            # Rendering Output value ports configure the render descriptor. They
            # are not per-particle kernel work and resource parameters such as a
            # Mesh must never be lowered into the numeric parameter buffer.
            if operation.opcode.startswith("render."):
                operation_instruction_ranges[
                    (emitter.rendering.stage, emitter.rendering.flow_id, operation.source_node_uid)
                ] = (instruction_begin, instruction_begin)
                continue
            expression_values = self._lower_operation_expressions(
                builder, emitter.rendering, operation
            )
            if operation.opcode in {"control.if", "control.join_all", "control.merge"}:
                operation_instruction_ranges[
                    (emitter.rendering.stage, emitter.rendering.flow_id, operation.source_node_uid)
                ] = (instruction_begin, len(builder.instructions))
                continue
            guard = builder.execution_guard(operation, expression_values, source)
            builder.begin_guard(guard, source)
            if operation.opcode in {
                "control.wait_frames",
                "control.wait_seconds",
                "control.until_frames",
                "control.until_seconds",
            }:
                self._lower_suspension(
                    builder,
                    emitter.rendering,
                    operation,
                    expression_values,
                    source,
                    continuation_program_counters,
                )
            elif operation.opcode in ATTRIBUTE_OPERATION_SPECS or operation.opcode in {
                "attribute.modify_cache",
                "attribute.modify_named",
            }:
                self._lower_attribute_modification(
                    builder,
                    operation,
                    expression_values,
                    attribute_types,
                    source,
                )
            elif operation.opcode == "attribute.capture":
                self._lower_attribute_capture(builder, operation, source)
            elif operation.opcode == "emitter.sample_shape":
                self._lower_emitter_shape(
                    builder, operation, attribute_types, source
                )
            elif operation.opcode == "motion.target_position":
                self._lower_target_position(
                    builder,
                    operation,
                    expression_values,
                    attribute_types,
                    delta_time,
                    source,
                )
            elif operation.opcode == "motion.force_stack":
                self._lower_force_stack(
                    builder,
                    operation,
                    expression_values,
                    attribute_types,
                    delta_time,
                    source,
                )
            elif operation.opcode == "lifecycle.kill_if":
                parameters = operation.parameter_dict()
                bindings = dict(operation.value_bindings)
                condition = builder.operation_value(
                    "condition",
                    bindings,
                    expression_values,
                    parameters,
                    TypeRef(ValueType.BOOL),
                    source,
                )
                builder.emit_void("kill_if", (condition,), {}, source)
            elif operation.opcode == "event.trigger":
                self._lower_event_trigger(
                    builder,
                    operation,
                    expression_values,
                    event_types,
                    source,
                )
            elif operation.opcode == "emitter.burst":
                self._lower_emitter_burst(builder, operation, expression_values, source)
            elif operation.opcode == "emitter.set_playing":
                self._lower_emitter_playing(builder, operation, expression_values, source)
            elif operation.opcode == "parameter.store":
                self._lower_parameter_store(
                    builder, operation, expression_values, parameter_types, source
                )
            elif operation.opcode in {
                "collision.plane",
                "collision.sphere",
                "collision.sdf",
            }:
                self._lower_collision(
                    builder,
                    operation,
                    expression_values,
                    attribute_types,
                    source,
                )
            else:
                raise KernelCompileError(
                    f"unsupported Rendering operation {operation.opcode!r}"
                )
            builder.end_guard(guard, source)
            operation_instruction_ranges[
                (emitter.rendering.stage, emitter.rendering.flow_id, operation.source_node_uid)
            ] = (instruction_begin, len(builder.instructions))
        for stable_id in (
            "builtin.position",
            "builtin.velocity",
            "builtin.size",
            "builtin.scale",
            "builtin.color",
            "builtin.rotation",
            "builtin.orientation",
            "builtin.age",
            "builtin.lifetime",
            "builtin.flipbook_frame",
            "builtin.id",
            "builtin.ribbon_strip_id",
            "builtin.ribbon_order",
            "builtin.ribbon_break",
            "builtin.custom0",
            "builtin.custom1",
        ):
            if stable_id not in attribute_types:
                continue
            value = builder.load(stable_id, KernelSourceRef(operation="render.export"))
            builder.emit_void(
                "export_attribute",
                (value,),
                {"attribute": stable_id},
                KernelSourceRef(operation="render.export"),
            )
        return builder.finish()

    @staticmethod
    def _lower_event_trigger(
        builder,
        operation,
        expression_values,
        event_types,
        source,
    ) -> None:
        parameters = operation.parameter_dict()
        bindings = dict(operation.value_bindings)
        event_id = str(parameters.get("event", ""))
        if not event_id:
            return
        event_type = next(
            (value for value in event_types.values() if value.stable_id == event_id),
            None,
        )
        if event_type is None:
            raise KernelCompileError(
                f"Trigger Event references unavailable event {event_id!r}"
            )
        condition = builder.operation_value(
            "condition",
            bindings,
            expression_values,
            parameters,
            TypeRef(ValueType.BOOL),
            source,
        )
        payload_values = []
        payload_layout = []
        for field in event_type.fields:
            port_id = particle_event_payload_port_id(field.stable_id)
            payload_values.append(
                builder.operation_value(
                    port_id,
                    bindings,
                    expression_values,
                    parameters,
                    field.value_type,
                    source,
                )
            )
            payload_layout.append(
                {
                    "stable_id": field.stable_id,
                    "type": field.value_type.to_dict(),
                    "word_offset": field.word_offset,
                    "word_count": field.word_count,
                }
            )
        builder.emit_void(
            "event_enqueue",
            (condition, *payload_values),
            {
                "event_type_index": event_type.type_index,
                "queue_capacity": event_type.queue_capacity,
                "payload_layout": payload_layout,
            },
            source,
        )

    @staticmethod
    def _lower_emitter_burst(builder, operation, expression_values, source) -> None:
        parameters = operation.parameter_dict()
        count = builder.operation_value(
            "count",
            dict(operation.value_bindings),
            expression_values,
            parameters,
            TypeRef(ValueType.U32),
            source,
        )
        builder.emit_void(
            "burst_enqueue",
            (count,),
            {
                "target_emitter_index": int(parameters["target_emitter_index"]),
                "target_capacity": int(parameters["target_capacity"]),
            },
            source,
        )

    @staticmethod
    def _lower_emitter_playing(builder, operation, expression_values, source) -> None:
        parameters = operation.parameter_dict()
        playing = builder.operation_value(
            "playing",
            dict(operation.value_bindings),
            expression_values,
            parameters,
            TypeRef(ValueType.BOOL),
            source,
        )
        builder.emit_void(
            "emitter_set_playing",
            (playing,),
            {"target_emitter_index": int(parameters["target_emitter_index"])},
            source,
        )

    @staticmethod
    def _lower_parameter_store(
        builder, operation, expression_values, parameter_types, source
    ) -> None:
        parameters = operation.parameter_dict()
        stable_id = str(parameters.get("parameter", ""))
        value_type = parameter_types.get(stable_id)
        if value_type is None:
            raise KernelCompileError(
                f"Set Parameter references unknown parameter {stable_id!r}"
            )
        value = builder.operation_value(
            "value",
            dict(operation.value_bindings),
            expression_values,
            parameters,
            value_type,
            source,
        )
        builder.emit_void(
            "store_parameter", (value,), {"parameter": stable_id}, source
        )

_PURE_KERNEL_VALUE_OPCODES = frozenset(
    {
        "add",
        "subtract",
        "multiply",
        "divide",
        "minimum",
        "maximum",
        "logical_and",
        "logical_or",
        "logical_not",
        "absolute",
        "clamp",
        "saturate",
    }
)

def _is_numeric_literal(value: Any) -> bool:
    if type(value) not in {int, float}:
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False

def _map_literal(value: Any, operation) -> Any:
    if isinstance(value, (list, tuple)):
        mapped = [_map_literal(item, operation) for item in value]
        return tuple(mapped) if isinstance(value, tuple) else mapped
    return operation(value)

def _map_binary_literal(left: Any, right: Any, operation) -> Any | None:
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        if not isinstance(left, (list, tuple)) or not isinstance(right, (list, tuple)):
            return None
        if len(left) != len(right):
            return None
        mapped = []
        for left_item, right_item in zip(left, right):
            item = _map_binary_literal(left_item, right_item, operation)
            if item is None:
                return None
            mapped.append(item)
        return tuple(mapped) if isinstance(left, tuple) else mapped
    if not (_is_numeric_literal(left) and _is_numeric_literal(right)):
        return None
    try:
        result = operation(left, right)
        return result if _is_numeric_literal(result) else None
    except (ArithmeticError, ValueError, TypeError):
        return None

def _fold_kernel_value(opcode: str, values: tuple[Any, ...]) -> Any | None:
    """Fold only finite, side-effect-free literals."""
    if opcode == "logical_not" and len(values) == 1 and type(values[0]) is bool:
        return not values[0]
    if opcode in {"logical_and", "logical_or"} and len(values) == 2:
        if type(values[0]) is bool and type(values[1]) is bool:
            return (
                values[0] and values[1]
                if opcode == "logical_and"
                else values[0] or values[1]
            )
    if opcode in {"add", "subtract", "multiply", "divide", "minimum", "maximum"}:
        if len(values) != 2:
            return None
        operations = {
            "add": lambda left, right: left + right,
            "subtract": lambda left, right: left - right,
            "multiply": lambda left, right: left * right,
            "divide": lambda left, right: left / right,
            "minimum": min,
            "maximum": max,
        }
        return _map_binary_literal(values[0], values[1], operations[opcode])
    if opcode == "absolute" and len(values) == 1:
        if isinstance(values[0], (list, tuple)):
            return _map_literal(values[0], abs)
        return abs(values[0]) if _is_numeric_literal(values[0]) else None
    if opcode == "saturate" and len(values) == 1:
        if isinstance(values[0], (list, tuple)):
            return _map_literal(values[0], lambda item: max(0.0, min(1.0, item)))
        return max(0.0, min(1.0, values[0])) if _is_numeric_literal(values[0]) else None
    if opcode == "clamp" and len(values) == 3:
        value, lower, upper = values
        raised = _map_binary_literal(value, lower, max)
        return _map_binary_literal(raised, upper, min) if raised is not None else None
    return None

class _KernelBuilder:
    def __init__(
        self,
        stage: KernelStage,
        attribute_types: Mapping[str, TypeRef],
        parameter_types: Mapping[str, TypeRef],
    ) -> None:
        self.stage = stage
        self.attribute_types = dict(attribute_types)
        self.parameter_types = dict(parameter_types)
        self.instructions: list[KernelInstruction] = []
        self.read_attributes: set[str] = set()
        self.written_attributes: set[str] = set()
        self._value_types: dict[str, TypeRef] = {}
        self._constant_values: dict[str, Any] = {}
        self._runtime_predicates: dict[str, str] = {}
        self._random_slot = 0

    def set_runtime_predicate(self, name: str, value: str) -> None:
        if self._value_types.get(value) != TypeRef(ValueType.BOOL):
            raise KernelCompileError(
                f"runtime predicate {name!r} must reference a bool value"
            )
        self._runtime_predicates[str(name)] = value

    def emit(
        self,
        opcode: str,
        result_type: TypeRef,
        values: tuple[str, ...],
        immediates: Mapping[str, Any],
        source: KernelSourceRef,
    ) -> str:
        if opcode in _PURE_KERNEL_VALUE_OPCODES:
            if not immediates:
                if opcode == "add" and len(values) == 2:
                    if self._is_zero_value(values[0]):
                        return values[1]
                    if self._is_zero_value(values[1]):
                        return values[0]
                elif opcode == "subtract" and len(values) == 2 and self._is_zero_value(values[1]):
                    return values[0]
                elif opcode == "multiply" and len(values) == 2:
                    if self._is_one_value(values[0]):
                        return values[1]
                    if self._is_one_value(values[1]):
                        return values[0]
                elif opcode == "divide" and len(values) == 2 and self._is_one_value(values[1]):
                    return values[0]
                elif opcode == "logical_and" and len(values) == 2:
                    if self._is_boolean_value(values[0], True):
                        return values[1]
                    if self._is_boolean_value(values[1], True):
                        return values[0]
                elif opcode == "logical_or" and len(values) == 2:
                    if self._is_boolean_value(values[0], False):
                        return values[1]
                    if self._is_boolean_value(values[1], False):
                        return values[0]

                constant_values = []
                for value in values:
                    if value not in self._constant_values:
                        break
                    constant_values.append(self._constant_values[value])
                else:
                    folded = _fold_kernel_value(opcode, tuple(constant_values))
                    if folded is not None:
                        return self.constant(result_type, folded, source)

        result_id = f"%{len(self._value_types)}"
        operands = tuple(KernelOperand(self._value_types[value], value_id=value) for value in values)
        instruction = KernelInstruction(
            opcode,
            result_id,
            result_type,
            operands,
            tuple(sorted(immediates.items())),
            KernelCapability.PORTABLE,
            source,
        )
        self.instructions.append(instruction)
        self._value_types[result_id] = result_type
        return result_id

    def emit_void(
        self,
        opcode: str,
        values: tuple[str, ...],
        immediates: Mapping[str, Any],
        source: KernelSourceRef,
    ) -> None:
        self.instructions.append(
            KernelInstruction(
                opcode,
                operands=tuple(KernelOperand(self._value_types[value], value_id=value) for value in values),
                immediates=tuple(sorted(immediates.items())),
                source=source,
            )
        )

    def constant(self, value_type: TypeRef, literal: Any, source: KernelSourceRef) -> str:
        result = self.emit("constant", value_type, (), {"value": literal}, source)
        self._constant_values[result] = literal
        return result

    def _is_zero_value(self, value_id: str) -> bool:
        literal = self._constant_values.get(value_id)
        return literal == 0 and type(literal) in {int, float}

    def _is_one_value(self, value_id: str) -> bool:
        literal = self._constant_values.get(value_id)
        return literal == 1 and type(literal) in {int, float}

    def _is_boolean_value(self, value_id: str, expected: bool) -> bool:
        return self._constant_values.get(value_id) is expected

    def load(self, stable_id: str, source: KernelSourceRef) -> str:
        value_type = self.attribute_types.get(stable_id)
        if value_type is None:
            raise KernelCompileError(f"kernel reads unknown attribute {stable_id!r}")
        self.read_attributes.add(stable_id)
        return self.emit("load_attribute", value_type, (), {"attribute": stable_id}, source)

    def store(self, stable_id: str, value: str, source: KernelSourceRef) -> None:
        expected = self.attribute_types.get(stable_id)
        actual = self._value_types.get(value)
        if expected is None or actual != expected:
            raise KernelCompileError(
                f"kernel store type mismatch for {stable_id!r}: expected {expected}, got {actual}"
            )
        self.written_attributes.add(stable_id)
        self.emit_void("store_attribute", (value,), {"attribute": stable_id}, source)

    def random_range(
        self,
        minimum: float,
        maximum: float,
        source: KernelSourceRef,
    ) -> str:
        if minimum == maximum:
            return self.constant(TypeRef(ValueType.F32), minimum, source)
        low = self.constant(TypeRef(ValueType.F32), minimum, source)
        high = self.constant(TypeRef(ValueType.F32), maximum, source)
        node_seed = self.constant(TypeRef(ValueType.U32), 0, source)
        return self.emit(
            "random_f32",
            TypeRef(ValueType.F32),
            (low, high, node_seed),
            {"random_slot": self.next_random_slot()},
            source,
        )

    def next_random_slot(self) -> int:
        result = self._random_slot
        self._random_slot += 1
        return result

    def next_random_slots(self, count: int) -> tuple[int, ...]:
        return tuple(self.next_random_slot() for _index in range(count))

    def execution_guard(
        self,
        operation,
        expression_values: Mapping[str, str],
        source: KernelSourceRef,
    ) -> str:
        values = []
        for predicate in operation.execution_predicates:
            if predicate.runtime_condition:
                try:
                    value = self._runtime_predicates[predicate.runtime_condition]
                except KeyError as exc:
                    raise KernelCompileError(
                        f"runtime execution predicate {predicate.runtime_condition!r} "
                        "is unavailable"
                    ) from exc
            elif predicate.value_id:
                try:
                    value = expression_values[predicate.value_id]
                except KeyError as exc:
                    raise KernelCompileError(
                        f"execution predicate {predicate.value_id!r} is unavailable"
                    ) from exc
            else:
                value = self.constant(
                    TypeRef(ValueType.BOOL), predicate.literal, source
                )
            if self._value_types[value] != TypeRef(ValueType.BOOL):
                raise KernelCompileError("particle execution predicate must be bool")
            if not predicate.expected:
                value = self.emit(
                    "logical_not",
                    TypeRef(ValueType.BOOL),
                    (value,),
                    {},
                    source,
                )
            values.append(value)
        if not values:
            return ""
        result = values[0]
        for value in values[1:]:
            result = self.emit(
                "logical_and",
                TypeRef(ValueType.BOOL),
                (result, value),
                {},
                source,
            )
        return result

    def begin_guard(self, guard: str, source: KernelSourceRef) -> None:
        if guard:
            self.emit_void("begin_if", (guard,), {}, source)

    def end_guard(self, guard: str, source: KernelSourceRef) -> None:
        if guard:
            self.emit_void("end_if", (), {}, source)

    def lower_expressions(
        self,
        stage: ParticleStageHIR,
        required_outputs: set[str] | None = None,
    ) -> dict[str, str]:
        instructions = stage.expressions.instructions
        if required_outputs is not None:
            by_result = {
                instruction.result_id: instruction
                for instruction in instructions
            }
            required = set()

            def include(result_id: str) -> None:
                if result_id in required:
                    return
                instruction = by_result.get(result_id)
                if instruction is None:
                    raise KernelCompileError(
                        f"expression output {result_id!r} is unavailable"
                    )
                required.add(result_id)
                for operand in instruction.operands:
                    if operand.value_id:
                        include(operand.value_id)

            for result_id in required_outputs:
                include(result_id)
            instructions = tuple(
                instruction
                for instruction in instructions
                if instruction.result_id in required
            )
        lowered: dict[str, str] = {}
        for instruction in instructions:
            source = _authored_source_ref(
                stage,
                instruction.source_node_uid,
                instruction.source_port_id,
                f"expression.{instruction.opcode}",
            )
            if instruction.opcode == "constant":
                value = self.constant(instruction.result_type, instruction.operands[0].literal, source)
            elif instruction.opcode == "load_attribute":
                value = self.load(instruction.immediate_dict()["attribute"], source)
                if self._value_types[value] != instruction.result_type:
                    raise KernelCompileError(
                        f"expression attribute type mismatch for "
                        f"{instruction.immediate_dict()['attribute']!r}"
                    )
            elif instruction.opcode == "load_parameter":
                stable_id = str(instruction.immediate_dict()["parameter"])
                value_type = self.parameter_types.get(stable_id)
                if value_type is None or value_type != instruction.result_type:
                    raise KernelCompileError(
                        f"expression parameter type mismatch for {stable_id!r}"
                    )
                value = self.emit(
                    "load_parameter",
                    value_type,
                    (),
                    {"parameter": stable_id},
                    source,
                )
            elif instruction.opcode == "normalized_age":
                if instruction.operands or instruction.immediate_dict():
                    raise KernelCompileError(
                        "normalized age expression cannot define authored inputs"
                    )
                age = self.load("builtin.age", source)
                lifetime = self.load("builtin.lifetime", source)
                value = self.emit(
                    "normalized_age",
                    TypeRef(ValueType.F32),
                    (age, lifetime),
                    {},
                    source,
                )
            elif instruction.opcode == "delta_time":
                if instruction.operands or instruction.immediate_dict():
                    raise KernelCompileError(
                        "delta time expression cannot define authored inputs"
                    )
                value = self.emit(
                    "load_uniform",
                    TypeRef(ValueType.F32),
                    (),
                    {"name": "delta_time"},
                    source,
                )
            elif instruction.opcode == "sample_mesh":
                if len(instruction.operands) not in {0, 1}:
                    raise KernelCompileError(
                        "resolved Sample Mesh accepts at most one explicit sample-coordinate input"
                    )
                authored = instruction.immediate_dict()
                seeded_sample = bool(authored["seeded_sample"])
                if seeded_sample != (not instruction.operands):
                    raise KernelCompileError(
                        "resolved Sample Mesh seeded-sample contract is inconsistent"
                    )
                operands = ()
                if instruction.operands:
                    sample_operand = instruction.operands[0]
                    if not sample_operand.value_id:
                        raise KernelCompileError(
                            "explicit Sample Mesh coordinates require a connected value"
                        )
                    try:
                        sample_value = lowered[sample_operand.value_id]
                    except KeyError as exc:
                        raise KernelCompileError(
                            f"Sample Mesh reads unavailable value "
                            f"{sample_operand.value_id!r}"
                        ) from exc
                    operands = (sample_value,)
                value = self.emit(
                    "sample_mesh",
                    instruction.result_type,
                    operands,
                    {
                        "interface": authored["interface"],
                        "mode": authored["mode"],
                        "output": authored["output"],
                        "seed": authored["seed"],
                    },
                    source,
                )
            elif instruction.opcode in {"sample_curve", "sample_gradient"}:
                ramp_operand, sample_operand = instruction.operands
                if sample_operand.value_id:
                    try:
                        sample_value = lowered[sample_operand.value_id]
                    except KeyError as exc:
                        raise KernelCompileError(
                            f"expression reads unavailable value {sample_operand.value_id!r}"
                        ) from exc
                else:
                    sample_value = self.constant(
                        sample_operand.value_type,
                        sample_operand.literal,
                        source,
                    )
                if ramp_operand.value_id:
                    try:
                        ramp_value = lowered[ramp_operand.value_id]
                    except KeyError as exc:
                        raise KernelCompileError(
                            f"expression reads unavailable value {ramp_operand.value_id!r}"
                        ) from exc
                    value = self.emit(
                        f"{instruction.opcode}_parameter",
                        instruction.result_type,
                        (ramp_value, sample_value),
                        {},
                        source,
                    )
                else:
                    immediate_name = (
                        "curve" if instruction.opcode == "sample_curve" else "gradient"
                    )
                    value = self.emit(
                        instruction.opcode,
                        instruction.result_type,
                        (sample_value,),
                        {immediate_name: ramp_operand.literal},
                        source,
                    )
            else:
                values = []
                for operand in instruction.operands:
                    if operand.value_id:
                        try:
                            values.append(lowered[operand.value_id])
                        except KeyError as exc:
                            raise KernelCompileError(
                                f"expression reads unavailable value {operand.value_id!r}"
                            ) from exc
                    else:
                        values.append(self.constant(operand.value_type, operand.literal, source))
                immediates = instruction.immediate_dict()
                if instruction.opcode == "random_f32":
                    if immediates:
                        raise KernelCompileError("random expression cannot define authored immediates")
                    immediates = {"random_slot": self.next_random_slot()}
                value = self.emit(
                    instruction.opcode,
                    instruction.result_type,
                    tuple(values),
                    immediates,
                    source,
                )
            lowered[instruction.result_id] = value
        return lowered

    def operation_value(
        self,
        property_id: str,
        bindings: Mapping[str, str],
        expression_values: Mapping[str, str],
        parameters: Mapping[str, Any],
        expected_type: TypeRef,
        source: KernelSourceRef,
        *,
        space_semantic: str = "direction",
    ) -> str:
        expression_id = bindings.get(property_id, "")
        if expression_id:
            try:
                value = expression_values[expression_id]
            except KeyError as exc:
                raise KernelCompileError(f"operation binding {expression_id!r} is unavailable") from exc
            actual = self._value_types[value]
            if actual == expected_type:
                return value
            try:
                for opcode, result_type, immediates in PORTABLE_TYPE_SYSTEM.adaptation_ops(
                    actual,
                    expected_type,
                    semantic=space_semantic,
                ):
                    value = self.emit(
                        opcode,
                        result_type,
                        (value,),
                        immediates,
                        source,
                    )
                return value
            except TypeError as exc:
                raise KernelCompileError(
                    f"operation {property_id!r} expected {expected_type}, got {actual}"
                ) from exc
        return self.constant(expected_type, parameters[property_id], source)

    def finish(self) -> ParticleKernelFunction:
        return ParticleKernelFunction(
            self.stage,
            tuple(self.instructions),
            tuple(self.read_attributes),
            tuple(self.written_attributes),
        )

