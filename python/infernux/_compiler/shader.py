"""Static GPU author fields, typed inputs and functions lowered to native Slang."""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

from .shader_library import (LibraryGraph, Module, ShaderEmitter, declarations, engine_imports,
                             uses_surface_lighting, using_shader_id_resolver)
from .shader_types import RESOURCE_BINDINGS, RESOURCE_MODULE
from .shading_model import default_shading_model, read_shading_model
from .shader_info import INFO_DEFAULTS, info_field, read_shader_info
from .shader_parameters import ParameterAuthor, ShaderInput, ShaderParameter, resource_symbol
from .slang_ast import add_module_imports
from .vertex import read_vertex


_RAY_LIT_MODULE = "inx_ray_lit"
_WORLD_RAY_INPUTS = tuple(ShaderInput(name, name, kind) for name, kind in (
    ("world_ray_geometry", "WorldBuffer"),
    ("world_ray_meshes", "WorldBuffer"),
    ("ray_lit_materials", "WorldBuffer"),
    ("ray_color_pages", "Color2DArray"),
    ("ray_data_pages", "Color2DArray"),
))


@dataclass(frozen=True)
class ShaderDefinition:
    name: str
    source_path: str
    module_name: str
    parameters: tuple[ShaderParameter, ...]
    generated_source: str
    libraries: tuple[tuple[str, str, str], ...] = ()
    inputs: tuple[ShaderInput, ...] = ()
    source_ranges: tuple = ()
    domain: str = "fullscreen"
    surface: bool = False
    shading_model: str | None = None
    deferred_model: str | None = None
    info: dict | None = None
    vertex_source: str | None = None
    color_outputs: tuple[str, ...] = ()
    ray_surfaces: tuple = ()
    ray_surface_catalog: tuple | None = None

    def compile(self, targets=("spirv", "wgsl")):
        from infernux.lib import _Infernux
        return _Infernux._compile_shader_program(
            self.generated_source, self.source_path, self.module_name, self.libraries, targets,
            source_ranges=self.source_ranges,
            input_kinds=(
                tuple((field.name, field.kind) for field in self.inputs)
                + tuple((field.name, field.kind) for field in self.parameters if field.kind == "texture_2d")
            ),
            root_constants=self.domain in {"screen_ui", "world_ui"},
        )


class _Author(ParameterAuthor):
    uses_surface_sampling = False
    ray_entry = None
    ray_material_type = "InxRayLitMaterial"
    ray_sampling_type = "InxRayLitSampling"
    ray_entry_visibility = ""
    color_outputs = ()
    tuple_outputs = ()
    temporal_aa_quad = False

    def for_loop_attribute(self, node):
        if self.temporal_aa_quad and any(
            isinstance(item, ast.Call) and self.qualified(item.func) == f"{self.alias}._taa_color_tap"
            for item in ast.walk(node)
        ):
            return "[ForceUnroll]"
        return super().for_loop_attribute(node)

    _surface_sampling_operations = {
        "_surface_sample": ("sample", "float4", ("InxColor2D", "float2")),
        "_surface_differentials": ("differentials", "InxSurfaceDifferentials", ("InxMeshInput", "float2", "float2")),
    }

    def _surface_sampling_operation(self, node):
        name = self.qualified(node.func)
        operation = self.symbol(name)
        return self._surface_sampling_operations.get(operation) if operation != name else None

    def infer(self, node):
        if isinstance(node, ast.Call) and (operation := self._surface_sampling_operation(node)) is not None:
            return operation[1]
        return super().infer(node)

    def visit_Call(self, node):
        operation = self._surface_sampling_operation(node)
        if operation is None:
            return super().visit_Call(node)
        if not self.is_surface:
            self.error(node, "Material sampling context is available in the Surface entry", code="author.stage")
        method, _, arguments = operation
        if node.keywords or tuple(self.infer(arg) for arg in node.args) != arguments:
            self.error(node, "Material sampling arguments must match the typed Surface context", code="author.type")
        self.uses_surface_sampling = True
        return f"inx_surface_sampling.{method}(" + ", ".join(self.visit(arg) for arg in node.args) + ")"

    def visit_Attribute(self, node):
        if self.ray_entry and isinstance(node.value, ast.Name) and node.value.id == "self":
            field = self.fields.get(node.attr)
            if isinstance(field, ShaderParameter):
                if field.kind == "buffer":
                    self.error(node, "Ray surface entries cannot address a mesh material buffer", code="author.resource")
                if field.kind == "texture_2d":
                    return f"inx_ray_material.{field.name}"
                value = f"inx_ray_material.values.{field.name}"
                return f"({value} != 0u)" if field.kind == "bool" else value
        return super().visit_Attribute(node)

    def visit_Return(self, node):
        if not self.tuple_outputs:
            return super().visit_Return(node)
        if not isinstance(node.value, ast.Tuple) or len(node.value.elts) != len(self.tuple_outputs):
            self.error(node, f"Fullscreen main returns a tuple of {len(self.tuple_outputs)} color outputs",
                       code="author.output")
        for value, kind in zip(node.value.elts, self.tuple_outputs):
            if self.infer(value) != kind:
                self.error(value, f"Fullscreen output requires {kind}", code="author.type")
        self.line("return {" + ", ".join(self.visit(value) for value in node.value.elts) + "};")

    def function(self, main):
        if main.decorator_list or main.args.vararg or main.args.kwarg or main.args.kwonlyargs or main.args.defaults:
            self.error(main, "Shader entry parameters have a fixed typed signature")
        arguments = main.args.args
        if (self.is_surface or self.domain in {"screen_ui", "world_ui"}) and len(arguments) != 2:
            self.error(main, "This shader entry accepts self and its typed context")
        if not arguments or arguments[0].arg != "self":
            self.error(main, "Shader main is an instance method")
        if len(arguments) > 2:
            self.error(main, "Shader main accepts self and one typed stage input")
        signature = ""
        if len(arguments) == 2:
            uv = arguments[1]
            kind = self.annotation(uv.annotation) if uv.annotation is not None else None
            expected = ({"InxUIContext"} if self.domain == "screen_ui" else {"InxWorldUIContext"} if self.domain == "world_ui" else {"InxMeshInput"} if self.domain == "mesh" else {"InxParticleInput"} if self.domain == "particle"
                        else {"float2", "InxFragmentInput", "InxMultisampleInput"})
            if kind not in expected:
                self.error(uv, {"mesh": "Mesh input is shader.mesh_input",
                                "particle": "Particle input is shader.ParticleContext",
                                "screen_ui": "Screen UI input is shader.UIContext", "world_ui": "World UI input is shader.WorldUIContext"}.get(
                                    self.domain, "Fullscreen input is shader.vec2, shader.fragment_input or shader.multisample_input"))
            signature = kind + " " + self.bind_value(uv.arg) + (" : TEXCOORD0" if kind == "float2" else "")
            self.types[uv.arg] = kind
        tuple_return = (isinstance(main.returns, ast.Subscript)
                        and self.qualified(main.returns.value) == "tuple")
        if tuple_return:
            if self.domain != "fullscreen":
                self.error(main.returns, "Tuple color outputs belong to shader.fullscreen", code="author.stage")
            elements = main.returns.slice.elts if isinstance(main.returns.slice, ast.Tuple) else [main.returns.slice]
            if not 1 <= len(elements) <= 8:
                self.error(main.returns, "Fullscreen tuples declare between one and eight color outputs",
                           code="author.output")
            kinds = tuple(self.annotation(element) for element in elements)
            if any(kind not in {"float4", "uint4"} for kind in kinds):
                self.error(main.returns, "Fullscreen tuple elements are shader.vec4 or shader.uvec4",
                           code="author.output")
            self.tuple_outputs = self.color_outputs = kinds
            result = "InxFullscreenOutput"
        else:
            result = self.annotation(main.returns) if main.returns is not None else None
        expected = {"InxSurfaceData"} if self.is_surface else {"float4", "InxFragmentOutput"}
        if self.domain == "fullscreen":
            expected.update(("uint4", "InxFullscreenOutput"))
            if not tuple_return:
                self.color_outputs = ("float4" if result == "InxFragmentOutput" else result,)
        if result not in expected:
            permitted = "shader.vec4, shader.uvec4 or shader.FragmentOutput" if self.domain == "fullscreen" else "shader.vec4 or shader.FragmentOutput"
            self.error(main, "Surface returns shader.SurfaceData" if self.is_surface else f"Fragment main returns {permitted}")
        self.aliases = (self.alias,)
        if self.domain == "particle":
            self.lighting_mode = "tiled_lighting"
            self.particle_evaluate_color = "inx_evaluate_color"
            self.particle_coverage_expr = "inx_evaluate_color"
        self.declare_locals(main.body, parameters=(field.arg for field in arguments[1:]))
        self.local_declarations()
        if self.domain == "particle":
            self._emit_particle_body(main.body, result, arguments[1].arg if len(arguments) == 2 else None)
            self.particle_coverage_expr = None
        else:
            self.block(main.body)
        semantic = " : SV_Target0" if result in {"float4", "uint4"} else ""
        if self.domain in {"mesh", "particle"} and not self.is_surface:
            argument = self.value_names[arguments[1].arg] if len(arguments) == 2 else ""
            alpha = "color.color.a" if result == "InxFragmentOutput" else "color.a"
            entry = "inx_evaluate_particle" if self.domain == "particle" else "inx_evaluate_fragment"
            threshold = "max(inx_parameters._alpha_clip_threshold, 0.0001)" if self.domain == "particle" else "inx_parameters._alpha_clip_threshold"
            evaluation_signature = signature or ("InxParticleInput inx_input" if self.domain == "particle" else "")
            coverage = ["    if (!(" + (argument or "inx_input") + ".alpha > 0.0)) discard;"] if self.domain == "particle" else []
            inline = ["[ForceInline]"] if self.domain == "particle" else []
            specialization = "<let tiled_lighting : bool, let inx_evaluate_color : bool = true>" if self.domain == "particle" else ""
            arguments_specialization = "<tiled_lighting, inx_evaluate_color>" if self.domain == "particle" else ""
            evaluator = [self.source_directive(main), *inline,
                    result + " inx_author_fragment" + specialization + "(" + signature + ")",
                    "{", *self.lines, "}", *inline,
                    result + " " + entry + specialization + "(" + evaluation_signature + ")", "{", *coverage,
                    "    " + result + " color = inx_author_fragment" + arguments_specialization + "(" + argument + ");",
                    "    clip(" + alpha + " - " + threshold + ");", "    return color;", "}"]
            if self.domain == "mesh":
                evaluator += ['[shader("fragment")]', f"{result} fragment_main({signature}){semantic}",
                              "{", f"    return {entry}({argument});", "}"]
            return evaluator
        if self.domain in {"screen_ui", "world_ui"}:
            return [self.source_directive(main), result + " inx_author_ui(" + signature + ")", "{", *self.lines, "}"]
        if self.ray_entry:
            sampling = f", {self.ray_sampling_type} inx_surface_sampling" if self.ray_sampling_type else ""
            declaration = (f"{self.ray_entry_visibility}InxSurfaceData {self.ray_entry}({signature}, {self.ray_material_type} inx_ray_material"
                           f"{sampling})")
        elif self.is_surface:
            sampling = "<Sampling : InxSurfaceSampling>" if self.uses_surface_sampling else ""
            sampling_argument = ", Sampling inx_surface_sampling" if self.uses_surface_sampling else ""
            declaration = f"InxSurfaceData inx_author_surface{sampling}({signature}{sampling_argument})"
        else:
            declaration = result + " fragment_main(" + signature + ")" + semantic
        outputs = (["struct InxFullscreenOutput {",
                    *(f"    {kind} target_{slot} : SV_Target{slot};" for slot, kind in enumerate(self.tuple_outputs)),
                    "};"] if tuple_return else [])
        return outputs + ([self.source_directive(main)] if self.is_surface else ['[shader("fragment")]', self.source_directive(main)]) + [
            declaration, "{", *self.lines, "}"]



    def _plan_particle_coverage_hoist(self, body, ctx_arg):
        if len(body) < 2 or not isinstance(body[-1], ast.Return):
            return None
        ret_val = body[-1].value
        if (not isinstance(ret_val, ast.Call) or ret_val.keywords
                or self.qualified(ret_val.func) != self.alias + ".vec4"
                or len(ret_val.args) not in {2, 4}):
            return None
        alpha_ast = ret_val.args[-1]
        for stmt in body[:-1]:
            if any(isinstance(n, (ast.Return, ast.While, ast.For)) for n in ast.walk(stmt)):
                return None

        def is_pure_math(expr) -> bool:
            for n in ast.walk(expr):
                if isinstance(n, ast.Call):
                    q = self.qualified(n.func)
                    op = self.symbol(q)
                    if op == q or op not in _PURE_PARTICLE_ALPHA_OPS:
                        return False
            return True

        if not is_pure_math(alpha_ast):
            return None
        lighting_targets = {self.alias + ".lighting.particle_pbr", self.alias + ".lighting.six_way_smoke"}
        lighting_idxs = {
            i for i, stmt in enumerate(body[:-1])
            if any(isinstance(n, ast.Call) and self.qualified(n.func) in lighting_targets for n in ast.walk(stmt))
        }
        if not lighting_idxs:
            return None
        first_light = min(lighting_idxs)
        store_counts: dict[str, int] = {}
        defs: dict[str, set[int]] = {}
        for i, stmt in enumerate(body[:-1]):
            for n in ast.walk(stmt):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                    store_counts[n.id] = store_counts.get(n.id, 0) + 1
                    defs.setdefault(n.id, set()).add(i)
        if "self" in store_counts or (ctx_arg and ctx_arg in store_counts):
            return None
        hoist_set: set[int] = set()
        visited_vars: set[str] = set()
        ignored_names = {"self", ctx_arg, self.alias, *self.aliases}
        queue = [
            n.id for n in ast.walk(alpha_ast)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in ignored_names
        ]
        while queue:
            var = queue.pop()
            if var in visited_vars:
                continue
            visited_vars.add(var)
            var_defs = defs.get(var)
            if not var_defs or (var_defs & lighting_idxs):
                return None
            if all(d < first_light for d in var_defs):
                continue
            if len(var_defs) != 1 or store_counts.get(var, 0) != 1:
                return None
            idx = next(iter(var_defs))
            stmt = body[idx]
            if (not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1
                    or not isinstance(stmt.targets[0], ast.Name) or not is_pure_math(stmt.value)):
                return None
            hoist_set.add(idx)
            for n in ast.walk(stmt.value):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in ignored_names:
                    queue.append(n.id)

        non_derivative_ops = _PURE_PARTICLE_ALPHA_OPS | {
            "sample_level", "load", "dimensions", "sample_count",
            "particle_pbr", "six_way_smoke", "lighting.particle_pbr", "lighting.six_way_smoke", "SurfaceData",
            "view", "camera", "frame_time", "frame_delta_time",
            "normalize", "cross", "reflect", "refract", "atan2", "asin", "acos",
            "_view_jitter_pixels", "_view_jitter_delta_uv",
        }

        def stmt_may_use_derivatives(stmt) -> bool:
            for n in ast.walk(stmt):
                if isinstance(n, ast.Call):
                    q = self.qualified(n.func)
                    op = self.symbol(q)
                    if op == q or op not in non_derivative_ops:
                        return True
            return False

        last_deriv = max((i for i, stmt in enumerate(body) if stmt_may_use_derivatives(stmt)), default=-1)
        can_early_discard = last_deriv < first_light
        if can_early_discard:
            last_pre_dep = max(
                (d for var in visited_vars for d in defs.get(var, ()) if d < first_light),
                default=-1,
            )
            hoist_point = min(first_light, max(last_deriv + 1, last_pre_dep + 1))
        else:
            hoist_point = first_light
        return hoist_point, sorted(hoist_set), alpha_ast, can_early_discard

    def _emit_particle_body(self, body, result, ctx_arg):
        plan = self._plan_particle_coverage_hoist(body, ctx_arg) if result == "float4" else None
        if plan is None:
            self.block(body)
            return
        hoist_point, hoist_indices, alpha_ast, can_early_discard = plan
        hoist_lookup = set(hoist_indices)
        self.block(body[:hoist_point])
        self.block([body[idx] for idx in hoist_indices])
        if self.infer(alpha_ast) == "float":
            alpha_slang = self.visit(alpha_ast)
            if can_early_discard:
                self.line(f"float _inx_particle_alpha = {alpha_slang};")
                self.line("if (!(_inx_particle_alpha >= max(inx_parameters._alpha_clip_threshold, 0.0001))) discard;")
                self.line("if (!inx_evaluate_color) return float4(0.0, 0.0, 0.0, _inx_particle_alpha);")
            else:
                self.line(
                    f"bool _inx_particle_covered = inx_evaluate_color && "
                    f"(({alpha_slang}) >= max(inx_parameters._alpha_clip_threshold, 0.0001));"
                )
                self.particle_coverage_expr = "_inx_particle_covered"
        self.block([body[idx] for idx in range(hoist_point, len(body)) if idx not in hoist_lookup])


def _particle_passes(result):
    call = "inx_evaluate_particle<false, false>(input)"
    depth = result == "InxFragmentOutput"
    color_depth = "float depth : SV_Depth;" if depth else ""
    picking_result = "InxParticlePickingOutput" if depth else "uint2"
    motion_result = "InxParticleMotionOutput" if depth else "float2"
    outputs = ("struct InxParticlePickingOutput { uint2 identity : SV_Target0; " + color_depth + " };\n"
               "struct InxParticleMotionOutput { float2 motion : SV_Target0; " + color_depth + " };\n") if depth else ""
    picking_value = ("InxParticlePickingOutput output; output.identity = inx_particle_owner_id(); "
                     "output.depth = value.depth; return output;") if depth else "return inx_particle_owner_id();"
    motion_value = ("InxParticleMotionOutput output; output.motion = input.motion_vector; "
                    "output.depth = value.depth; return output;") if depth else "return input.motion_vector;"
    color = "value.color" if depth else "value"
    color_passes = []
    for prefix, tiled in (("fragment", "false"), ("fragment_forward_plus", "true")):
        color_call = f"inx_evaluate_particle<{tiled}, true>(input)"
        entry = "fragment_main" if tiled == "false" else prefix
        color_passes.append(f"""
[shader("fragment")]
{result} {entry}(InxParticleInput input){"" if depth else " : SV_Target0"} {{ return {color_call}; }}
[shader("fragment")]
{result} {prefix}_soft_depth(InxParticleInput input){"" if depth else " : SV_Target0"} {{
    {result} value = {color_call};
    {color} = inx_particle_apply_soft_coverage({color}, inx_particle_soft_coverage<true>(input));
    return value;
}}
[shader("fragment")]
{result} {prefix}_soft_color(InxParticleInput input){"" if depth else " : SV_Target0"} {{
    {result} value = {color_call};
    {color} = inx_particle_apply_soft_coverage({color}, inx_particle_soft_coverage<false>(input));
    return value;
}}
""")
    return outputs + "".join(color_passes) + f"""
[shader("fragment")]
{picking_result} fragment_picking(InxParticleInput input){"" if depth else " : SV_Target0"} {{
    {result} value = {call}; {picking_value}
}}
[shader("fragment")]
{motion_result} fragment_motion(InxParticleInput input){"" if depth else " : SV_Target0"} {{
    {result} value = {call}; {motion_value}
}}
[shader("fragment")]
{"float" if depth else "void"} fragment_depth(InxParticleInput input){" : SV_Depth" if depth else ""} {{
    {result} value = {call}; {"return value.depth;" if depth else ""}
}}
"""


_FULLSCREEN_VERTEX = """
struct FullscreenVertex { float4 position : SV_Position; float2 uv : TEXCOORD0; };
[shader("vertex")]
FullscreenVertex vertex_main(uint id : SV_VulkanVertexID)
{
    float2 uv = float2((id << 1) & 2, id & 2);
    FullscreenVertex result;
    result.position = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    result.uv = uv;
    return result;
}
"""

_MESH_RESOURCES = """
[[vk::binding(1, 2)]] StructuredBuffer<InxModelMatrix> inx_models;
[[vk::binding(2, 2)]] StructuredBuffer<InxSkinState> inx_skins;
[[vk::binding(3, 2)]] StructuredBuffer<InxModelMatrix> inx_bones;
[[vk::binding(4, 2)]] StructuredBuffer<InxInstanceData> inx_instances;
[[vk::binding(5, 2)]] StructuredBuffer<InxModelMatrix> inx_previous_models;
[[vk::binding(6, 2)]] StructuredBuffer<InxWorldBounds> inx_pose_bounds;
float4x4 inx_current_model(uint instance)
{
    InxInstanceData data = inx_instances[instance];
    return inx_models[(data.object_flags & 4u) != 0u ? data.pose_indices.x : instance].value;
}
float4x4 inx_previous_model(InxInstanceData data)
{
    return (data.object_flags & 4u) != 0u ? inx_previous_models[data.pose_indices.y].value : data.previous_model;
}
bool inx_bounds_halfspace(float4 plane, float3 center, float3 extent)
{
    return dot(plane.xyz, center) + plane.w + dot(abs(plane.xyz), extent) >= 0.0;
}
void inx_clip_device_bounds_mesh_data(inout InxMeshInput result, InxInstanceData data, bool ignore_near = false)
{
    if ((data.object_flags & 4u) == 0u) return;
    InxWorldBounds bounds = inx_pose_bounds[data.pose_indices.z];
    float3 center = (bounds.minimum.xyz + bounds.maximum.xyz) * 0.5;
    float3 extent = (bounds.maximum.xyz - bounds.minimum.xyz) * 0.5;
    float4x4 clip = mul(inx_view.projection, inx_view.view);
    bool visible = inx_bounds_halfspace(clip[3] + clip[0], center, extent)
        && inx_bounds_halfspace(clip[3] - clip[0], center, extent)
        && inx_bounds_halfspace(clip[3] + clip[1], center, extent)
        && inx_bounds_halfspace(clip[3] - clip[1], center, extent)
        && inx_bounds_halfspace(clip[2], center, extent)
        && (ignore_near || inx_bounds_halfspace(clip[3] - clip[2], center, extent));
    if (!visible) result.position = float4(2.0, 2.0, 2.0, 1.0);
}
void inx_clip_device_bounds(inout InxMeshInput result, uint instance, bool ignore_near = false)
{
    inx_clip_device_bounds_mesh_data(result, inx_instances[instance], ignore_near);
}
void inx_clip_device_bounds_data(inout float4 clip_position, InxInstanceData data, bool ignore_near = false)
{
    if ((data.object_flags & 4u) == 0u) return;
    InxWorldBounds bounds = inx_pose_bounds[data.pose_indices.z];
    float3 center = (bounds.minimum.xyz + bounds.maximum.xyz) * 0.5;
    float3 extent = (bounds.maximum.xyz - bounds.minimum.xyz) * 0.5;
    float4x4 clip = mul(inx_view.projection, inx_view.view);
    bool visible = inx_bounds_halfspace(clip[3] + clip[0], center, extent)
        && inx_bounds_halfspace(clip[3] - clip[0], center, extent)
        && inx_bounds_halfspace(clip[3] + clip[1], center, extent)
        && inx_bounds_halfspace(clip[3] - clip[1], center, extent)
        && inx_bounds_halfspace(clip[2], center, extent)
        && (ignore_near || inx_bounds_halfspace(clip[3] - clip[2], center, extent));
    if (!visible) clip_position = float4(2.0, 2.0, 2.0, 1.0);
}
void inx_clip_device_bounds_position(inout float4 clip_position, uint instance, bool ignore_near = false)
{
    inx_clip_device_bounds_data(clip_position, inx_instances[instance], ignore_near);
}
float3 inx_skin_position_only(InxVertexInput input, InxSkinState skin, StructuredBuffer<InxModelMatrix> bones)
{
    if ((skin.flags & 1u) != 0u && skin.bone_count != 0u && input.bone_indices.w != 0x4C494E45u)
    {
        uint4 index = skin.bone_offset + min(input.bone_indices, skin.bone_count - 1u);
        float4x4 matrix = input.bone_weights.x * bones[index.x].value
                       + input.bone_weights.y * bones[index.y].value
                       + input.bone_weights.z * bones[index.z].value
                       + input.bone_weights.w * bones[index.w].value;
        return mul(matrix, float4(input.position, 1.0)).xyz;
    }
    return input.position;
}
float3 inx_expand_line_world_position(InxVertexInput input, float3 world_xyz, float4x4 model, float4x4 view)
{
    if (input.bone_indices.w == 0x4C494E45u)
    {
        float3 normal = inx_transform_normal(model, input.normal);
        float3 tangent = normalize(mul((float3x3)model, input.tangent.xyz));
        float3 right = view[0].xyz;
        float3 up = view[1].xyz;
        float3 facing = input.bone_indices.z == 0u ? -view[2].xyz : normal;
        float3 fallback = right - tangent * dot(right, tangent);
        if (dot(fallback, fallback) < 1.0e-8)
            fallback = up - tangent * dot(up, tangent);
        if (dot(fallback, fallback) < 1.0e-10)
            fallback = abs(tangent.x) < 0.9 ? cross(tangent, float3(1, 0, 0)) : cross(tangent, float3(0, 1, 0));
        fallback = normalize(fallback);
        float3 side = cross(facing, tangent);
        float side_length = length(side);
        if (side_length > 0.20)
            side /= side_length;
        else if (side_length > 1.0e-6)
        {
            side /= side_length;
            if (dot(fallback, side) < 0.0) fallback = -fallback;
            side = normalize(lerp(fallback, side, smoothstep(0.025, 0.20, side_length)));
        }
        else side = fallback;
        world_xyz += side * input.bone_weights.x;
    }
    return world_xyz;
}
"""

_VERTEX_DEFORM = """
[ForceInline]
InxVertexInput inx_apply_vertex_data(InxVertexInput input, InxInstanceData data, float time, float4x4 model)
{
    InxVertexContext context;
    context.time = time;
    context.delta_time = inx_globals.time.w;
    context.object_id = data.object_id;
    context.layer_mask = data.layer_mask;
    context.model_matrix = model;
    InxVertexData vertex = inx_vertex_author::deform(inx_vertex_data(input), context);
    input.position = vertex.position_os;
    input.normal = vertex.normal_os;
    input.tangent = vertex.tangent_os;
    input.color = vertex.color;
    input.uv0 = vertex.uv0;
    input.uv1 = vertex.uv1;
    return input;
}
[ForceInline]
InxVertexInput inx_apply_vertex(InxVertexInput input, uint instance, float time, float4x4 model)
{
    return inx_apply_vertex_data(input, inx_instances[instance], time, model);
}
"""


_VERTEX_PROJECT = """
float4 inx_project_vertex(InxMeshInput vertex)
{
    InxProjectionContext context;
    context.view_matrix = inx_view.view;
    context.projection_matrix = inx_canonical_projection(inx_view.projection);
    return inx_vertex_author::project(vertex, context);
}
"""


_VERTEX_LOC_FIELDS = {
    0: ("float3", "position", "TEXCOORD0"),
    1: ("float3", "normal", "TEXCOORD1"),
    2: ("float4", "tangent", "TEXCOORD2"),
    3: ("float3", "color", "TEXCOORD3"),
    4: ("float2", "uv0", "TEXCOORD4"),
    5: ("uint4", "bone_indices", "TEXCOORD5"),
    6: ("float4", "bone_weights", "TEXCOORD6"),
    7: ("float2", "uv1", "TEXCOORD7"),
}
_RIGID_MESH_LOCS = (0, 1, 2, 3, 4, 7)


def _narrow_vertex_input(locs: tuple[int, ...], emitted: set[tuple[int, ...]]) -> tuple[str, str, str]:
    canonical = tuple(sorted(set(locs)))
    if canonical == (0, 1, 2, 3, 4, 5, 6, 7):
        return "", "InxVertexInput", ""
    suffix = "".join(str(loc) for loc in canonical)
    struct_name = f"InxVertexInput_{suffix}"
    widen_name = f"_inx_widen_vertex_{suffix}"
    decl = ""
    if canonical not in emitted:
        emitted.add(canonical)
        fields = "\n".join(
            f"    [[vk::location({loc})]] {_VERTEX_LOC_FIELDS[loc][0]} {_VERTEX_LOC_FIELDS[loc][1]} : {_VERTEX_LOC_FIELDS[loc][2]};"
            for loc in canonical
        )
        copies = "\n".join(
            f"    v.{_VERTEX_LOC_FIELDS[loc][1]} = src.{_VERTEX_LOC_FIELDS[loc][1]};"
            for loc in canonical
        )
        decl = (
            f"\nstruct {struct_name}\n{{\n{fields}\n}};\n"
            f"[ForceInline]\nInxVertexInput {widen_name}({struct_name} src)\n{{\n"
            f"    InxVertexInput v = (InxVertexInput)0;\n{copies}\n    return v;\n}}\n"
        )
    return decl, struct_name, widen_name


def _deform_vertex_locs(vertex) -> frozenset[int]:
    if vertex is None:
        return frozenset()
    if len(vertex.methods) != 1 or vertex.methods[0].name != "deform" or vertex.dependencies:
        return frozenset(_RIGID_MESH_LOCS)
    method = vertex.methods[0]
    if len(method.args.args) != 3:
        return frozenset(_RIGID_MESH_LOCS)
    v_arg = method.args.args[1].arg
    attr_to_loc = {"position_os": 0, "normal_os": 1, "tangent_os": 2, "color": 3, "uv0": 4, "uv1": 7}
    parent_map = {child: parent for parent in ast.walk(method) for child in ast.iter_child_nodes(parent)}
    read_locs: set[int] = set()
    for node in ast.walk(method):
        if isinstance(node, ast.Name) and node.id == v_arg:
            if isinstance(node.ctx, ast.Store):
                return frozenset(_RIGID_MESH_LOCS)
            parent = parent_map.get(node)
            if isinstance(parent, ast.Return) and parent.value is node:
                continue
            if isinstance(parent, ast.Attribute) and parent.value is node and parent.attr in attr_to_loc:
                if not isinstance(parent.ctx, ast.Store):
                    read_locs.add(attr_to_loc[parent.attr])
                continue
            return frozenset(_RIGID_MESH_LOCS)
    return frozenset(read_locs)


def _mesh_instance_entries(entry, implementation, result_type="InxMeshInput", semantics="",
                           visible_implementation=None, *, input_locs=None, visible_locs=None, emitted_structs=None):
    vis_impl = visible_implementation or implementation
    emitted = emitted_structs if emitted_structs is not None else set()
    decl_a, type_a, widen_a = (
        _narrow_vertex_input(input_locs, emitted) if input_locs is not None else ("", "InxVertexInput", "")
    )
    decl_b, type_b, widen_b = (
        _narrow_vertex_input(visible_locs, emitted) if visible_locs is not None else ("", "InxVertexInput", "")
    )
    arg_a = f"{widen_a}(input)" if widen_a else "input"
    arg_b = f"{widen_b}(input)" if widen_b else "input"
    return f"""{decl_a}{decl_b}
[shader("vertex")]
{result_type} {entry}({type_a} input, uint instance : SV_VulkanInstanceID){semantics}
{{
    return {implementation}({arg_a}, instance);
}}
[shader("vertex")]
{result_type} {entry}_visible({type_b} input, [[vk::location(8)]] uint instance : TEXCOORD8){semantics}
{{
    return {vis_impl}({arg_b}, instance);
}}
"""


def _mesh_vertex(*, deform=False, project=False, emitted_structs=None):
    deformation = ("input = inx_apply_vertex(input, instance, inx_globals.time.x, inx_current_model(instance));"
                   if deform else "")
    rigid_deformation = ("input = inx_apply_vertex_data(input, data, inx_globals.time.x, model);"
                         if deform else "")
    projection = "result.position = inx_project_vertex(result);" if project else ""
    return _MESH_RESOURCES + f'''
InxMeshInput inx_mesh_vertex(InxVertexInput input, uint instance)
{{
    {deformation}
    input = inx_skin_vertex(input, inx_skins[instance], inx_bones);
    return inx_transform_vertex(input, inx_current_model(instance), inx_view.view, inx_view.projection, inx_instances[instance]);
}}
InxMeshInput inx_mesh_rigid_vertex(InxVertexInput input, uint instance, out InxInstanceData data)
{{
    data = inx_instances[instance];
    float4x4 model = inx_models[(data.object_flags & 4u) != 0u ? data.pose_indices.x : instance].value;
    {rigid_deformation}
    return inx_transform_rigid_vertex(input, model, inx_view.view, inx_view.projection, data);
}}
{_VERTEX_PROJECT if project else ""}
InxMeshInput inx_finish_mesh_vertex(InxVertexInput input, uint instance)
{{
    InxMeshInput result = inx_mesh_vertex(input, instance);
    {projection}
    inx_clip_device_bounds(result, instance);
    return result;
}}
InxMeshInput inx_finish_mesh_rigid_vertex(InxVertexInput input, uint instance)
{{
    InxInstanceData data;
    InxMeshInput result = inx_mesh_rigid_vertex(input, instance, data);
    {projection}
    inx_clip_device_bounds_mesh_data(result, data);
    return result;
}}
''' + _mesh_instance_entries("vertex_main", "inx_finish_mesh_vertex",
                             visible_implementation="inx_finish_mesh_rigid_vertex",
                             visible_locs=_RIGID_MESH_LOCS, emitted_structs=emitted_structs)


_SURFACE_PASSES = """
[[vk::binding(7, 1)]] ConstantBuffer<InxShadowParameters> inx_shadow_parameters;
InxMeshInput inx_finish_shadow_vertex(InxVertexInput input, uint instance)
{
    InxMeshInput result = inx_mesh_vertex(input, instance);
    if (input.bone_indices.w == 0x4C494E45u && input.bone_weights.z > 0.0)
    {
        float4 light = inx_shadow_parameters.light_vector;
        float3 toward_light = light.w < 0.5 ? light.xyz : light.xyz - result.position_ws;
        result.position_ws -= normalize(toward_light) * (2.0 * abs(input.bone_weights.x) * input.bone_weights.z);
        result.position = mul(inx_view.projection, mul(inx_view.view, float4(result.position_ws, 1.0)));
        result.position.y = -result.position.y;
    }
    if (inx_shadow_parameters.light_vector.w < 0.5)
        result.position.z = min(result.position.z, result.position.w);
    result.view_depth = 0.0;
    inx_clip_device_bounds(result, instance, inx_shadow_parameters.light_vector.w < 0.5);
    return result;
}
InxMeshInput inx_finish_shadow_rigid_vertex(InxVertexInput input, uint instance)
{
    InxInstanceData data;
    InxMeshInput result = inx_mesh_rigid_vertex(input, instance, data);
    bool ignore_near = inx_shadow_parameters.light_vector.w < 0.5;
    if (ignore_near)
        result.position.z = min(result.position.z, result.position.w);
    result.view_depth = 0.0;
    inx_clip_device_bounds_mesh_data(result, data, ignore_near);
    return result;
}
InxMeshInput inx_finish_motion_vertex(InxVertexInput input, uint instance)
{
    InxMeshInput result = inx_mesh_vertex(input, instance);
    InxInstanceData history = inx_instances[instance];
    result.motion_current_clip = float4(result.position.x, -result.position.y, result.position.zw);
    result.motion_previous_clip = result.motion_current_clip;
    if ((history.object_flags & 1u) != 0u)
    {
        InxSkinState skin = inx_skins[instance];
        skin.bone_offset = skin.previous_bone_offset;
        float3 previous_local = inx_skin_vertex(input, skin, inx_bones).position;
        float4 previous_clip = mul(inx_view.previous_view_projection, mul(inx_previous_model(history), float4(previous_local, 1.0)));
        result.motion_previous_clip = previous_clip;
    }
    inx_clip_device_bounds(result, instance);
    return result;
}
InxMeshInput inx_finish_motion_rigid_vertex(InxVertexInput input, uint instance)
{
    InxVertexInput raw_input = input;
    InxInstanceData history;
    InxMeshInput result = inx_mesh_rigid_vertex(input, instance, history);
    result.motion_current_clip = float4(result.position.x, -result.position.y, result.position.zw);
    result.motion_previous_clip = result.motion_current_clip;
    if ((history.object_flags & 1u) != 0u)
    {
        InxVertexInput prev_input = raw_input;
        // $MOTION_PREV_RIGID_DEFORM
        float4 previous_clip = mul(inx_view.previous_view_projection, mul(inx_previous_model(history), float4(prev_input.position, 1.0)));
        result.motion_previous_clip = previous_clip;
    }
    inx_clip_device_bounds_mesh_data(result, history);
    return result;
}
struct InxOpaqueMotionInput
{
    float4 position : SV_Position;
    float3 position_ws : TEXCOORD0;
    nointerpolation uint object_flags : TEXCOORD1;
    nointerpolation uint surface_id : TEXCOORD2;
    float4 motion_current_clip : TEXCOORD3;
    float4 motion_previous_clip : TEXCOORD4;
};
float4 inx_finish_shadow_position_only(inout InxVertexInput input, uint instance)
{
    float4x4 model = inx_current_model(instance);
    // $SHADOW_DEFORM
    float3 local_pos = inx_skin_position_only(input, inx_skins[instance], inx_bones);
    float3 world_pos = mul(model, float4(local_pos, 1.0)).xyz;
    world_pos = inx_expand_line_world_position(input, world_pos, model, inx_view.view);
    if (input.bone_indices.w == 0x4C494E45u && input.bone_weights.z > 0.0)
    {
        float4 light = inx_shadow_parameters.light_vector;
        float3 toward_light = light.w < 0.5 ? light.xyz : light.xyz - world_pos;
        world_pos -= normalize(toward_light) * (2.0 * abs(input.bone_weights.x) * input.bone_weights.z);
    }
    float4 clip_pos = mul(inx_view.projection, mul(inx_view.view, float4(world_pos, 1.0)));
    clip_pos.y = -clip_pos.y;
    if (inx_shadow_parameters.light_vector.w < 0.5)
        clip_pos.z = min(clip_pos.z, clip_pos.w);
    inx_clip_device_bounds_position(clip_pos, instance, inx_shadow_parameters.light_vector.w < 0.5);
    return clip_pos;
}
float4 inx_finish_shadow_position_only_rigid(inout InxVertexInput input, uint instance)
{
    InxInstanceData data = inx_instances[instance];
    float4x4 model = inx_models[(data.object_flags & 4u) != 0u ? data.pose_indices.x : instance].value;
    // $SHADOW_RIGID_DEFORM
    float3 world_pos = mul(model, float4(input.position, 1.0)).xyz;
    float4 clip_pos = mul(inx_view.projection, mul(inx_view.view, float4(world_pos, 1.0)));
    clip_pos.y = -clip_pos.y;
    bool ignore_near = inx_shadow_parameters.light_vector.w < 0.5;
    if (ignore_near)
        clip_pos.z = min(clip_pos.z, clip_pos.w);
    inx_clip_device_bounds_data(clip_pos, data, ignore_near);
    return clip_pos;
}
float4 inx_finish_shadow_opaque_vertex(InxVertexInput input, uint instance)
{
    return inx_finish_shadow_position_only(input, instance);
}
float4 inx_finish_shadow_opaque_rigid_vertex(InxVertexInput input, uint instance)
{
    return inx_finish_shadow_position_only_rigid(input, instance);
}
InxOpaqueMotionInput inx_finish_motion_position_only(inout InxVertexInput input, uint instance)
{
    InxVertexInput raw_input = input;
    float4x4 model = inx_current_model(instance);
    // $SHADOW_DEFORM
    InxSkinState current_skin = inx_skins[instance];
    float3 local_pos = inx_skin_position_only(input, current_skin, inx_bones);
    float3 world_pos = mul(model, float4(local_pos, 1.0)).xyz;
    world_pos = inx_expand_line_world_position(input, world_pos, model, inx_view.view);
    float4 raw_clip = mul(inx_view.projection, mul(inx_view.view, float4(world_pos, 1.0)));
    InxInstanceData history = inx_instances[instance];
    InxOpaqueMotionInput result;
    result.position = float4(raw_clip.x, -raw_clip.y, raw_clip.zw);
    result.position_ws = world_pos;
    result.object_flags = history.object_flags;
    result.surface_id = history.pose_indices.w;
    result.motion_current_clip = raw_clip;
    result.motion_previous_clip = raw_clip;
    if ((history.object_flags & 1u) != 0u)
    {
        InxSkinState prev_skin = current_skin;
        prev_skin.bone_offset = prev_skin.previous_bone_offset;
        InxVertexInput prev_input = raw_input;
        // $MOTION_PREV_DEFORM
        float3 previous_local = inx_skin_position_only(prev_input, prev_skin, inx_bones);
        result.motion_previous_clip = mul(inx_view.previous_view_projection, mul(inx_previous_model(history), float4(previous_local, 1.0)));
    }
    inx_clip_device_bounds_position(result.position, instance);
    return result;
}
InxOpaqueMotionInput inx_finish_motion_position_only_rigid(inout InxVertexInput input, uint instance)
{
    InxVertexInput raw_input = input;
    InxInstanceData history = inx_instances[instance];
    float4x4 model = inx_models[(history.object_flags & 4u) != 0u ? history.pose_indices.x : instance].value;
    // $MOTION_RIGID_DEFORM
    float3 world_pos = mul(model, float4(input.position, 1.0)).xyz;
    float4 raw_clip = mul(inx_view.projection, mul(inx_view.view, float4(world_pos, 1.0)));
    InxOpaqueMotionInput result;
    result.position = float4(raw_clip.x, -raw_clip.y, raw_clip.zw);
    result.position_ws = world_pos;
    result.object_flags = history.object_flags;
    result.surface_id = history.pose_indices.w;
    result.motion_current_clip = raw_clip;
    result.motion_previous_clip = raw_clip;
    if ((history.object_flags & 1u) != 0u)
    {
        InxVertexInput prev_input = raw_input;
        // $MOTION_PREV_RIGID_DEFORM
        result.motion_previous_clip = mul(inx_view.previous_view_projection, mul(inx_previous_model(history), float4(prev_input.position, 1.0)));
    }
    inx_clip_device_bounds_data(result.position, history);
    return result;
}
InxOpaqueMotionInput inx_finish_motion_opaque_vertex(InxVertexInput input, uint instance)
{
    return inx_finish_motion_position_only(input, instance);
}
InxOpaqueMotionInput inx_finish_motion_opaque_rigid_vertex(InxVertexInput input, uint instance)
{
    return inx_finish_motion_position_only_rigid(input, instance);
}
bool inx_opaque_motion_has_history(InxOpaqueMotionInput input)
{
    return (input.object_flags & 1u) != 0u &&
           input.motion_current_clip.w > 0.0 && input.motion_previous_clip.w > 0.0;
}
float2 inx_opaque_motion_vector(InxOpaqueMotionInput input)
{
    return inx_opaque_motion_has_history(input)
        ? inx_raster_motion(input.motion_current_clip, input.motion_previous_clip) : float2(0.0);
}
[shader("fragment")]
float4 fragment_main(InxMeshInput input, bool front_facing : SV_IsFrontFace) : SV_Target0
{
    return inx_shade_surface<false>(input, front_facing);
}
[shader("fragment")]
float4 fragment_forward_plus(InxMeshInput input, bool front_facing : SV_IsFrontFace) : SV_Target0
{
    return inx_shade_surface<true>(input, front_facing);
}
[shader("fragment")]
void fragment_depth(InxMeshInput input, bool front_facing : SV_IsFrontFace)
{
    $coverage_guardinx_evaluate_surface(input, front_facing);
}
[shader("fragment")]
void fragment_shadow(InxMeshInput input, bool front_facing : SV_IsFrontFace)
{
    // The single-sample atlas uses the rasterizer's depth at the texel center.
    // Retain alpha discard without exporting depth, so occluded fragments can test depth early.
    $coverage_guardinx_evaluate_surface(input, front_facing);
}
[shader("fragment")]
void fragment_shadow_opaque()
{
}
[shader("fragment")]
uint2 fragment_picking(InxMeshInput input, bool front_facing : SV_IsFrontFace) : SV_Target0
{
    $coverage_guardinx_evaluate_surface(input, front_facing);
    return input.object_id;
}
[shader("fragment")]
uint2 fragment_picking_opaque(InxMeshInput input) : SV_Target0
{
    return input.object_id;
}
[shader("fragment")]
float2 fragment_motion(InxMeshInput input, bool front_facing : SV_IsFrontFace) : SV_Target0
{
    $coverage_guardinx_evaluate_surface(input, front_facing);
    return inx_mesh_has_motion_history(input)
        ? inx_mesh_motion(input) - inx_view_jitter_delta_uv() : float2(0.0);
}
[shader("fragment")]
float2 fragment_motion_opaque(InxOpaqueMotionInput input) : SV_Target0
{
    return inx_opaque_motion_has_history(input)
        ? inx_raster_motion(input.motion_current_clip, input.motion_previous_clip) - inx_view_jitter_delta_uv() : float2(0.0);
}
[shader("fragment")]
float4 fragment_normal(InxMeshInput input, bool front_facing : SV_IsFrontFace) : SV_Target0
{
    return float4(inx_evaluate_surface(input, front_facing).normal_ws * 0.5 + 0.5, 1.0);
}
[shader("fragment")]
float4 fragment_base_color(InxMeshInput input, bool front_facing : SV_IsFrontFace) : SV_Target0
{
    InxSurfaceData surface = inx_evaluate_surface(input, front_facing);
    return float4(surface.albedo, surface.alpha);
}
"""


_SURFACE_SAMPLING = """
struct InxSurfaceDifferentials
{
    float3 position_dx;
    float3 position_dy;
    float2 uv_dx;
    float2 uv_dy;
};
interface InxSurfaceSampling
{
    float4 sample(InxColor2D image, float2 uv);
    InxSurfaceDifferentials differentials(InxMeshInput input, float2 uv, float2 uv_scale);
}
struct InxRasterSurfaceSampling : InxSurfaceSampling
{
    float4 sample(InxColor2D image, float2 uv)
    {
        return image.texture.Sample(image.sampler, uv);
    }
    InxSurfaceDifferentials differentials(InxMeshInput input, float2 uv, float2 uv_scale)
    {
        return {ddx(input.position_ws), ddy(input.position_ws), ddx(uv), ddy(uv)};
    }
};
struct InxSecondarySurfaceSampling : InxSurfaceSampling
{
    float lod;
    // Corresponding world-position and raw UV1 edges of the hit triangle.
    float3 edge_u_ws;
    float3 edge_v_ws;
    float2 edge_u_uv1;
    float2 edge_v_uv1;

    float4 sample(InxColor2D image, float2 uv)
    {
        return image.texture.SampleLevel(image.sampler, uv, lod);
    }
    InxSurfaceDifferentials differentials(InxMeshInput input, float2 uv, float2 uv_scale)
    {
        // Orient the cotangent frame by the shading normal, independent of the triangle winding.
        float orientation = dot(cross(edge_u_ws, edge_v_ws), input.normal_ws) < 0.0 ? -1.0 : 1.0;
        return {edge_u_ws, edge_v_ws * orientation, edge_u_uv1 * uv_scale, edge_v_uv1 * (uv_scale * orientation)};
    }
};
"""


_SURFACE_COVERAGE = """
bool inx_surface_covered(InxSurfaceData surface, float threshold)
{
    return !(threshold > 0.0 && surface.alpha < threshold);
}
"""


def _surface_evaluation(uses_surface_sampling):
    raster_arguments = "input, InxRasterSurfaceSampling()" if uses_surface_sampling else "input"
    source = _SURFACE_COVERAGE + f"""
InxSurfaceData inx_evaluate_surface(InxMeshInput input, bool front_facing)
{{
    InxSurfaceData surface = inx_prepare_surface(inx_author_surface({raster_arguments}), input, front_facing);
    if (!inx_surface_covered(surface, inx_parameters._alpha_clip_threshold)) discard;
    return surface;
}}
"""
    if uses_surface_sampling:
        source += """
bool inx_evaluate_secondary_surface(InxMeshInput input, bool front_facing, InxSecondarySurfaceSampling sampling,
                                    out InxSurfaceData surface)
{
    surface = inx_prepare_surface(inx_author_surface(input, sampling), input, front_facing);
    return inx_surface_covered(surface, inx_parameters._alpha_clip_threshold);
}
"""
    return source


_RAY_TEXTURE_PAGES = """
public Texture2DArray<float4> ray_color_pages;
public Texture2DArray<float4> ray_data_pages;
SamplerState ray_color_sampler;
SamplerState ray_data_sampler;

public float4 inx_ray_sample_texture(uint texture_ref, float2 uv, float lod)
{
    float3 coordinates = float3(uv, float(texture_ref >> 3u));
    switch (texture_ref & 7u)
    {
    case 0u: return ray_color_pages.SampleLevel(ray_color_sampler, coordinates, lod);
    case 1u: return ray_data_pages.SampleLevel(ray_data_sampler, coordinates, lod);
    case 2u: return float4(1.0);
    case 3u: return float4(0.0, 0.0, 0.0, 1.0);
    case 4u: return float4(128.0 / 255.0, 128.0 / 255.0, 1.0, 1.0);
    default: return float4(asfloat(0x7fc00000u | texture_ref));
    }
}
"""
_RAY_TEXTURE_MODULE = ("inx_ray_texture_pages", "<infernux/shader/ray-texture-pages>", _RAY_TEXTURE_PAGES)

_RAY_LIT_SAMPLING = """
struct InxRayLitSampling
{
    InxSecondarySurfaceSampling footprint;
    float4 sample(uint texture_ref, float2 uv)
    {
        return inx_ray_sample_texture(texture_ref, uv, footprint.lod);
    }
    InxSurfaceDifferentials differentials(InxMeshInput input, float2 uv, float2 uv_scale)
    {
        return footprint.differentials(input, uv, uv_scale);
    }
};
"""


_SURFACE_LIGHTING = """
float4 inx_shade_surface<let tiled_lighting : bool>(InxMeshInput input, bool front_facing)
{
    InxShadingContext context = inx_shading_context(input);
    InxSurfaceData surface = inx_evaluate_surface(input, front_facing);
    context.normal_variance = inx_normal_variance(surface.normal_ws);
    context.receives_shadows = context.receives_shadows && INX_RECEIVE_SHADOWS;
    return float4(inx_shading_model::shade<tiled_lighting>(surface, context), surface.alpha);
}
"""

_SURFACE_GBUFFER = """
[shader("fragment")]
InxGBufferOutput fragment_gbuffer(InxMeshInput input, bool front_facing : SV_IsFrontFace)
{
    return inx_pack_gbuffer<INX_GBUFFER_PBR>(inx_evaluate_surface(input, front_facing), input.surface_id);
}

// Raster depth determines coverage. A ray starts on the original triangle:
// subpixel snapping can place its unprojected depth on either side of that plane.
float inx_ray_receiver_depth(float4 clip_position, float3 position_ws, float3 plane_normal)
{
    float2 ndc = clip_position.xy * inx_globals.screen_params.zw * 2.0 - 1.0;
    float4 point = mul(inx_view.inverse_view_projection, float4(ndc, clip_position.z, 1.0));
    float4 step_z = mul(inx_view.inverse_view_projection, float4(0.0, 0.0, 1.0, 0.0));
    float residual = dot(plane_normal, position_ws * point.w - point.xyz);
    float slope = dot(plane_normal, step_z.xyz - position_ws * step_z.w);
    return slope != 0.0 ? saturate(clip_position.z + residual / slope) : clip_position.z;
}

struct InxRaySurfaceOutput
{
    uint4 witness : SV_Target0;
    float2 motion : SV_Target1;
};

[shader("fragment")]
InxRaySurfaceOutput fragment_ray_surface(InxMeshInput input, bool front_facing : SV_IsFrontFace)
{
    // Form the plane before coverage can discard a lane in this derivative quad.
    float3 normal = cross(ddx(input.position_ws), ddy(input.position_ws));
    $coverage_guardinx_evaluate_surface(input, front_facing);
    bool has_history = inx_mesh_has_motion_history(input);
    float2 raw_motion = inx_mesh_motion(input);
    float2 out_motion = has_history ? raw_motion - inx_view_jitter_delta_uv() : float2(0.0);
    float length_squared = dot(normal, normal);
    if (!(length_squared > 0.0))
        return {uint4(0u), out_motion};
    float3 toward_eye = inx_camera_toward_eye(input.position_ws);
    normal *= (dot(normal, toward_eye) < 0.0 ? -1.0 : 1.0) * rsqrt(length_squared);
    float2 encoded = inx_encode_surface_normal(normal);
    uint depth_and_motion = $depth::pack_ray_surface_depth(
        input.position.z, inx_ray_receiver_depth(input.position, input.position_ws, normal),
        input.motion_previous_clip, has_history);
    return {uint4(input.surface_id, packHalf2x16(encoded), packHalf2x16(raw_motion), depth_and_motion), out_motion};
}
[shader("fragment")]
InxRaySurfaceOutput fragment_ray_surface_opaque(InxOpaqueMotionInput input)
{
    float3 normal = cross(ddx(input.position_ws), ddy(input.position_ws));
    bool has_history = inx_opaque_motion_has_history(input);
    float2 raw_motion = has_history ? inx_raster_motion(input.motion_current_clip, input.motion_previous_clip) : float2(0.0);
    float2 out_motion = has_history ? raw_motion - inx_view_jitter_delta_uv() : float2(0.0);
    float length_squared = dot(normal, normal);
    if (!(length_squared > 0.0))
        return {uint4(0u), out_motion};
    float3 toward_eye = inx_camera_toward_eye(input.position_ws);
    normal *= (dot(normal, toward_eye) < 0.0 ? -1.0 : 1.0) * rsqrt(length_squared);
    float2 encoded = inx_encode_surface_normal(normal);
    uint depth_and_motion = $depth::pack_ray_surface_depth(
        input.position.z, inx_ray_receiver_depth(input.position, input.position_ws, normal),
        input.motion_previous_clip, has_history);
    return {uint4(input.surface_id, packHalf2x16(encoded), packHalf2x16(raw_motion), depth_and_motion), out_motion};
}
"""

@dataclass
class _FragmentSource:
    author: _Author
    graph: LibraryGraph
    declaration: ast.ClassDef
    main: ast.FunctionDef
    helpers: list
    shading_model: tuple | None
    dependencies: tuple
    info: dict


def _read_fragment(source, source_path, reader=None, graph=None, *, author_type=_Author, ray_surfaces=()):
    info = read_shader_info(source, source_path)
    author = author_type(source, source_path)
    author.alias, imports, body = declarations(source, source_path)
    author.aliases = (author.alias,)
    if len(body) != 1 or not isinstance(body[0], ast.ClassDef):
        author.error(ast.Constant(lineno=1, col_offset=0), "Declare one shader class")
    declaration = body[0]
    bases = {author.alias + ".fullscreen": "fullscreen", author.alias + ".frag": "mesh",
             author.alias + ".surface": "mesh", author.alias + ".particle": "particle",
             author.alias + ".screen_ui": "screen_ui", author.alias + ".world_ui": "world_ui"}
    if declaration.decorator_list or len(declaration.bases) != 1 or author.qualified(declaration.bases[0]) not in bases:
        author.error(declaration, "Declare a fullscreen, mesh, particle, screen UI or world UI shader")
    author.domain = bases[author.qualified(declaration.bases[0])]
    graph = graph if graph is not None else LibraryGraph(reader, allow_world_rays=author.domain == "fullscreen", ray_surfaces=ray_surfaces)
    author.functions, dependencies = graph.imports(imports, author)
    author.lighting_mode = "true" if author.domain == "fullscreen" else "false"
    author.is_surface = author.qualified(declaration.bases[0]) == author.alias + ".surface"
    entry_name = "surface" if author.is_surface else "main"
    main, helpers, shading_model = None, [], None
    for statement in declaration.body:
        if info_field(statement) in INFO_DEFAULTS:
            continue
        if (author.domain == "mesh" and isinstance(statement, ast.Assign) and len(statement.targets) == 1
                and author.qualified(statement.targets[0]) == "shading_model"):
            if shading_model is not None or not author.is_surface:
                author.error(statement, "Declare one shading model on a Surface", code="author.reference")
            shading_model = (graph.reference(statement.value, author, stage="shadingmodel", suffix=".shadingmodel.py"), statement)
        elif isinstance(statement, ast.Assign) and any(author.qualified(target) == "vertex_shader" for target in statement.targets):
            author.error(statement, "Choose the vertex shader on the material; fragment authors do not select a vertex asset", code="author.reference")
        elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
            author.parameter(statement)
        elif isinstance(statement, ast.FunctionDef) and statement.name == entry_name and main is None:
            main = statement
        elif isinstance(statement, ast.FunctionDef) and statement.name != entry_name:
            author.functions["self." + statement.name] = author.signature(statement, statement.name, method=True)
            helpers.append(statement)
        elif isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant) and isinstance(statement.value.value, str):
            pass
        else:
            author.error(statement, "Expected a shader parameter or typed method")
    if main is None:
        author.error(declaration, "Shader class needs a " + entry_name + " entry")
    if uses_surface_lighting(body, author.alias, author.functions):
        for helper in helpers:
            name = "self." + helper.name
            author.functions[name] = replace(author.functions[name], lighting_specialization=True)
    if author.domain in {"mesh", "particle"}:
        author.fields["_alpha_clip_threshold"] = ShaderParameter("_alpha_clip_threshold", "float", 0.0, "", internal=True)
        author.field_nodes["_alpha_clip_threshold"] = declaration
        author.field_sources["_alpha_clip_threshold"] = (author, declaration)
    if author.is_surface and shading_model is None:
        shading_model = (default_shading_model(), declaration)
    return _FragmentSource(author, graph, declaration, main, helpers, shading_model, dependencies, info)


_UV_ONLY_SHADOW_OPS = frozenset({
    "sample", "sample_level", "_surface_sample",
    "vec2", "vec3", "vec4", "float", "int", "uint", "bool",
    "sin", "cos", "tan", "abs", "min", "max", "clamp", "saturate",
    "lerp", "mix", "smoothstep", "step", "dot", "length", "distance",
    "frac", "floor", "ceil", "round", "sqrt", "rsqrt", "pow",
    "exp", "exp2", "log", "log2", "fmod", "select",
})
_PURE_PARTICLE_ALPHA_OPS = _UV_ONLY_SHADOW_OPS - frozenset({"sample", "sample_level", "_surface_sample"})


def _shadow_alpha_uv_analysis(fragment: _FragmentSource) -> tuple[bool, bool, bool, frozenset[str]]:
    shader_id = fragment.info["shader_id"]
    if shader_id == "infernux/lit":
        return True, True, True, frozenset()
    if shader_id == "infernux/unlit":
        return True, True, False, frozenset()
    if fragment.helpers or len(fragment.main.args.args) != 2:
        return False, False, False, frozenset()
    author = fragment.author
    ctx_name = fragment.main.args.args[1].arg
    assigned: dict[str, list[ast.AST]] = {}
    alphas: list[ast.AST] = []

    def walk_stmts(stmts, conds) -> bool:
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                next_conds = (*conds, stmt.test)
                if not walk_stmts(stmt.body, next_conds) or not walk_stmts(stmt.orelse, next_conds):
                    return False
            elif isinstance(stmt, ast.While):
                next_conds = (*conds, stmt.test)
                if not walk_stmts(stmt.body, next_conds) or not walk_stmts(stmt.orelse, next_conds):
                    return False
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    for sub in ast.walk(target):
                        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                            assigned.setdefault(sub.id, []).extend((*conds, stmt.value))
            elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
                for sub in ast.walk(stmt.target):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store) and stmt.value is not None:
                        assigned.setdefault(sub.id, []).extend((*conds, stmt.value))
            elif isinstance(stmt, ast.Return):
                val = stmt.value
                if not isinstance(val, ast.Call) or author.symbol(author.qualified(val.func)) != "SurfaceData" or val.args:
                    return False
                alpha = next((kw.value for kw in val.keywords if kw.arg == "alpha"), None)
                if alpha is not None:
                    alphas.extend((*conds, alpha))
                elif conds:
                    alphas.extend(conds)
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
                continue
            else:
                return False
        return True

    if not walk_stmts(fragment.main.body, ()) or ctx_name in assigned or "self" in assigned:
        return False, False, False, frozenset()
    uses_uv0 = False
    uses_uv1 = False
    visited_vars: set[str] = set()
    queue = list(alphas)
    while queue:
        expr = queue.pop()
        if isinstance(expr, ast.Call):
            q = author.qualified(expr.func)
            op = author.symbol(q)
            if op == q or op not in _UV_ONLY_SHADOW_OPS:
                return False, False, False, frozenset()
            queue.extend(expr.args)
            queue.extend(kw.value for kw in expr.keywords)
        elif isinstance(expr, ast.Attribute):
            if isinstance(expr.value, ast.Name) and expr.value.id == ctx_name:
                if expr.attr == "uv0":
                    uses_uv0 = True
                elif expr.attr == "uv1":
                    uses_uv1 = True
                else:
                    return False, False, False, frozenset()
            elif isinstance(expr.value, ast.Name) and expr.value.id == "self":
                if expr.attr not in author.fields:
                    return False, False, False, frozenset()
            else:
                queue.append(expr.value)
        elif isinstance(expr, ast.Name):
            if expr.id in {ctx_name, "self"}:
                return False, False, False, frozenset()
            if expr.id in assigned:
                if expr.id not in visited_vars:
                    visited_vars.add(expr.id)
                    queue.extend(assigned[expr.id])
            else:
                return False, False, False, frozenset()
        else:
            queue.extend(ast.iter_child_nodes(expr))
    return True, uses_uv0, uses_uv1, frozenset(visited_vars)


def _shadow_alpha_uv_mask(fragment: _FragmentSource) -> tuple[bool, bool, bool]:
    ok, uses_uv0, uses_uv1, _ = _shadow_alpha_uv_analysis(fragment)
    return ok, uses_uv0, uses_uv1


def _emit_surface_alpha_clip_helper(fragment: _FragmentSource, source: str, body_path: str,
                                    visited_vars: frozenset[str]) -> str:
    shader_id = fragment.info["shader_id"]
    if shader_id == "infernux/lit":
        tex = resource_symbol("albedo_map")
        return (
            "void inx_clip_surface_alpha(float2 uv0, float2 uv1, float line_alpha)\n{\n"
            "    float2 uv = (inx_parameters.base_color_uv_set == 1 ? uv1 : uv0) * inx_parameters.albedo_map_st.xy + inx_parameters.albedo_map_st.zw;\n"
            f"    float alpha = {tex}.texture.Sample({tex}.sampler, uv).a * inx_parameters.base_color.a * line_alpha;\n"
            "    if (inx_parameters._alpha_clip_threshold > 0.0 && alpha < inx_parameters._alpha_clip_threshold) discard;\n}\n"
        )
    if shader_id == "infernux/unlit":
        tex = resource_symbol("albedo_map")
        return (
            "void inx_clip_surface_alpha(float2 uv0, float2 uv1, float line_alpha)\n{\n"
            "    float2 uv = uv0 * inx_parameters.albedo_map_st.xy + inx_parameters.albedo_map_st.zw;\n"
            f"    float alpha = {tex}.texture.Sample({tex}.sampler, uv).a * inx_parameters.base_color.a * line_alpha;\n"
            "    if (inx_parameters._alpha_clip_threshold > 0.0 && alpha < inx_parameters._alpha_clip_threshold) discard;\n}\n"
        )

    def slice_stmts(stmts):
        out = []
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                b = slice_stmts(stmt.body)
                o = slice_stmts(stmt.orelse)
                if b is None or o is None:
                    return None
                if not b and not o:
                    continue
                if not b and o:
                    return None
                out.append(ast.copy_location(ast.If(test=stmt.test, body=b, orelse=o), stmt))
            elif isinstance(stmt, ast.While):
                b = slice_stmts(stmt.body)
                o = slice_stmts(stmt.orelse)
                if b is None or o is None or o:
                    return None
                if not b:
                    continue
                out.append(ast.copy_location(ast.While(test=stmt.test, body=b, orelse=[]), stmt))
            elif isinstance(stmt, ast.Assign):
                stored = {
                    sub.id for t in stmt.targets for sub in ast.walk(t)
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store)
                }
                if not (stored & visited_vars):
                    continue
                if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                    return None
                out.append(stmt)
            elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
                if not isinstance(stmt.target, ast.Name):
                    return None
                if stmt.target.id not in visited_vars:
                    continue
                out.append(stmt)
            elif isinstance(stmt, ast.Return):
                val = stmt.value
                alpha = next((kw.value for kw in val.keywords if kw.arg == "alpha"), None)
                ret_val = alpha if alpha is not None else ast.copy_location(ast.Constant(value=1.0), stmt)
                out.append(ast.copy_location(ast.Return(value=ret_val), stmt))
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
                continue
            else:
                return None
        return out

    sliced = slice_stmts(fragment.main.body)
    if sliced:
        author = fragment.author
        ctx_arg = fragment.main.args.args[1].arg
        emitter = _Author(source, body_path)
        emitter.alias = author.alias
        emitter.aliases = (author.alias,)
        emitter.fields = author.fields
        emitter.domain = author.domain
        emitter.is_surface = True
        emitter.types = {k: v for k, v in author.types.items() if k.startswith("self.")}
        emitter.types[ctx_arg] = "InxMeshInput"
        emitter.functions = author.functions
        ctx_slang = emitter.bind_value(ctx_arg)
        emitter.declare_locals(sliced, parameters=(ctx_arg,))
        emitter.local_declarations()
        emitter.block(sliced)
        sampling_gen = "<Sampling : InxSurfaceSampling>" if emitter.uses_surface_sampling else ""
        sampling_param = ", Sampling inx_surface_sampling" if emitter.uses_surface_sampling else ""
        sampling_arg = ", InxRasterSurfaceSampling()" if emitter.uses_surface_sampling else ""
        if emitter.uses_surface_sampling:
            author.uses_surface_sampling = True
        author.required_modules.update(emitter.required_modules)
        body_lines = "\n".join(emitter.lines)
        return (
            f"float inx_author_surface_alpha{sampling_gen}(InxMeshInput {ctx_slang}{sampling_param})\n{{\n"
            f"{body_lines}\n}}\n"
            "void inx_clip_surface_alpha(float2 uv0, float2 uv1, float line_alpha)\n{\n"
            "    InxMeshInput input = (InxMeshInput)0;\n"
            "    input.uv0 = uv0;\n"
            "    input.uv1 = uv1;\n"
            f"    float alpha = inx_author_surface_alpha(input{sampling_arg}) * line_alpha;\n"
            "    if (inx_parameters._alpha_clip_threshold > 0.0 && alpha < inx_parameters._alpha_clip_threshold) discard;\n}\n"
        )

    return (
        "void inx_clip_surface_alpha(float2 uv0, float2 uv1, float line_alpha)\n{\n"
        "    InxMeshInput input = (InxMeshInput)0;\n"
        "    input.uv0 = uv0;\n"
        "    input.uv1 = uv1;\n"
        "    input.line_color = float4(1.0, 1.0, 1.0, line_alpha);\n"
        "    inx_evaluate_surface(input, true);\n}\n"
    )


def _shadow_alpha_uv_only(fragment: _FragmentSource) -> bool:
    return _shadow_alpha_uv_mask(fragment)[0]


def parse_shader(source: str, source_path: str, module_name: str, *, reader=None, vertex_path=None, ray_surfaces=()) -> ShaderDefinition:
    body_path = Path(source_path)
    variant_info = None
    if body_path.name == "temporal_aa_quad.frag.py":
        info = read_shader_info(source, source_path)
        if info["shader_id"] == "infernux/internal/temporal_aa_quad":
            variant_info = info
            body_path = body_path.with_name("temporal_aa.frag.py")
            source = reader(str(body_path)) if reader else body_path.read_text(encoding="utf-8-sig")
            if source is None:
                raise FileNotFoundError(body_path)
    fragment = _read_fragment(source.removeprefix("\ufeff"), str(body_path), reader, ray_surfaces=ray_surfaces)
    author, graph, declaration = fragment.author, fragment.graph, fragment.declaration
    builtin_taa = body_path.name == "temporal_aa.frag.py" and fragment.info["shader_id"] == "infernux/post/temporal_aa"
    if variant_info and not builtin_taa:
        author.error(declaration, "The private temporal AA variant requires the built-in temporal AA shader")
    model = None
    if fragment.shading_model:
        model_path, location = fragment.shading_model
        model = read_shading_model(model_path, graph, author, location)
    vertex = None
    if vertex_path is not None:
        if author.domain != "mesh":
            author.error(declaration, "A material vertex can only be paired with a mesh fragment", code="author.reference")
        location = declaration
        vertex = read_vertex(vertex_path, graph, author, location)
        if author.is_surface and "self.project" in vertex.author.functions:
            author.error(location, "A projected vertex pairs with shader.frag; shader.surface shares engine projection across geometry passes",
                         code="author.reference")
        for name, field in vertex.author.fields.items():
            previous = author.fields.get(name)
            if previous is not None:
                if replace(previous, stages=field.stages) != field:
                    author.error(location, "Vertex and fragment declarations disagree on material field: " + name, code="author.parameter")
                field = replace(previous, stages=("vertex", "fragment"))
            author.fields[name] = field
            if previous is None:
                author.field_nodes[name] = vertex.author.field_nodes[name]
                author.field_sources[name] = vertex.author.field_sources[name]
            author.types["self." + name] = vertex.author.types["self." + name]
    ParameterAuthor.validate_parameter_ui(author)
    parameters = tuple(field for field in author.fields.values() if isinstance(field, ShaderParameter))
    inputs = tuple(field for field in author.fields.values() if isinstance(field, ShaderInput))
    if author.domain in {"mesh", "particle", "screen_ui", "world_ui"}:
        if inputs:
            author.error(declaration, "Material image resources are declared as material properties")
    dependencies = tuple(dict.fromkeys((*fragment.dependencies, *(vertex.dependencies if vertex else ()))))
    code = ["import " + RESOURCE_MODULE[0] + ";", "import inx_geometry;", *("import " + name + ";" for name in dependencies)]
    code.extend(engine_imports((declaration,), author.alias, graph=graph, owner=author))
    if graph.ray_lit is not None:
        for field in _WORLD_RAY_INPUTS:
            if field.name in author.fields:
                author.error(author.field_nodes[field.name], "World ray input name is reserved: " + field.name,
                             code="author.parameter")
    if vertex or author.is_surface:
        code.append("import inx_frame;")
    if author.domain == "mesh":
        code.append("import inx_camera;")
    elif author.domain == "particle":
        code.append("import inx_particle;")
    code = list(dict.fromkeys(code))
    if author.is_surface:
        code.insert(0, "import inx_surface_model;")
    for field in inputs:
        code.extend([author.source_directive(author.field_nodes[field.name]),
                     ("ByteAddressBuffer" if field.kind == "Buffer" else RESOURCE_BINDINGS[field.kind]) + " " + resource_symbol(field.name) + ";"])
    code.extend(author.parameter_declarations(parameters))
    emitted_vertex_structs: set[tuple[int, ...]] = set()
    vertex_ranges = ()
    if vertex:
        vertex_code, vertex_ranges, vertex_modules = vertex.emit()
        author.required_modules.update(vertex_modules)
        code.extend([vertex_code, _VERTEX_DEFORM])
        code.append(_mesh_vertex(deform=True, project="self.project" in vertex.author.functions,
                                 emitted_structs=emitted_vertex_structs))
    else:
        if author.domain == "mesh":
            code.append(_mesh_vertex(emitted_structs=emitted_vertex_structs))
        elif author.domain == "fullscreen":
            code.append(_FULLSCREEN_VERTEX)
    if builtin_taa:
        from ._builtin_temporal_aa import stencil_source
        author.temporal_aa_quad = variant_info is not None
        code.append(stencil_source(author, quad=author.temporal_aa_quad))
    for helper in fragment.helpers:
        emitter = _Author(source, str(body_path))
        emitter.alias = author.alias
        emitter.aliases = (author.alias,)
        emitter.fields = author.fields
        emitter.domain = author.domain
        emitter.types = author.types.copy()
        emitter.functions = author.functions
        code.extend(emitter.emit_function(helper, author.functions["self." + helper.name], method=True))
        author.uses_discard |= emitter.uses_discard
        author.source_ranges.extend(emitter.source_ranges)
        author.required_modules.update(emitter.required_modules)
    entry = author.function(fragment.main)
    if author.uses_discard and author.domain == "mesh":
        variant_info = dict(variant_info or fragment.info, authored_clip=True)
    if author.uses_surface_sampling:
        code.append(_SURFACE_SAMPLING)
    code.extend(entry)
    if author.domain in {"screen_ui", "world_ui"}:
        from infernux.lib import _Infernux
        code.append(_Infernux._shader_ui_author_source(
            author.domain == "world_ui", author.annotation(fragment.main.returns) == "InxFragmentOutput"))
    if author.domain == "particle":
        code.append(_particle_passes(author.annotation(fragment.main.returns)))
    if author.is_surface:
        builtin_uv_shadow, uses_uv0, uses_uv1, alpha_vars = _shadow_alpha_uv_analysis(fragment)
        # Authored clip() also runs with the material alpha test disabled.
        # A reduced UV-only alpha evaluation would lose that side effect.
        if author.uses_discard:
            builtin_uv_shadow = False
        alpha_clip_helper = (
            _emit_surface_alpha_clip_helper(fragment, source, str(body_path), alpha_vars)
            if builtin_uv_shadow else ""
        )
        if author.uses_surface_sampling and _SURFACE_SAMPLING not in code:
            code.insert(len(code) - len(entry), _SURFACE_SAMPLING)
        code.append("static const bool INX_RECEIVE_SHADOWS = " + ("true" if fragment.info["receive_shadows"] else "false") + ";")
        code.append(_surface_evaluation(author.uses_surface_sampling))
        if alpha_clip_helper:
            code.append(alpha_clip_helper)
        code.append(_SURFACE_LIGHTING)
        coverage_guard = "" if author.uses_discard else "[branch] if (inx_parameters._alpha_clip_threshold > 0.0)\n        "
        passes = _SURFACE_PASSES.replace("$coverage_guard", coverage_guard)
        if vertex:
            passes = passes.replace("float3 previous_local = inx_skin_vertex(input, skin, inx_bones).position;",
                                    "InxVertexInput previous = inx_apply_vertex(input, instance, inx_globals.frame_params.w, inx_previous_model(history));\n"
                                    "        float3 previous_local = inx_skin_vertex(previous, skin, inx_bones).position;")
            passes = passes.replace("// $SHADOW_DEFORM",
                                    "input = inx_apply_vertex(input, instance, inx_globals.time.x, model);")
            passes = passes.replace("// $SHADOW_RIGID_DEFORM",
                                    "input = inx_apply_vertex_data(input, data, inx_globals.time.x, model);")
            passes = passes.replace("// $MOTION_RIGID_DEFORM",
                                    "input = inx_apply_vertex_data(input, history, inx_globals.time.x, model);")
            passes = passes.replace("// $MOTION_PREV_DEFORM",
                                    "prev_input = inx_apply_vertex(prev_input, instance, inx_globals.frame_params.w, inx_previous_model(history));")
            passes = passes.replace("// $MOTION_PREV_RIGID_DEFORM",
                                    "prev_input = inx_apply_vertex_data(prev_input, history, inx_globals.frame_params.w, inx_previous_model(history));")
        if builtin_uv_shadow:
            rigid_uv_expr = (
                f"float4({'input.uv0' if uses_uv0 else 'float2(0.0)'}, "
                f"{'input.uv1' if uses_uv1 else 'float2(0.0)'})"
            )
            passes = passes.replace(
                "[shader(\"fragment\")]\n"
                "void fragment_depth(InxMeshInput input, bool front_facing : SV_IsFrontFace)\n{\n"
                "    [branch] if (inx_parameters._alpha_clip_threshold > 0.0)\n"
                "        inx_evaluate_surface(input, front_facing);\n}",
                "[shader(\"fragment\")]\n"
                "void fragment_depth(InxMeshInput input, bool front_facing : SV_IsFrontFace)\n{\n"
                "    [branch] if (inx_parameters._alpha_clip_threshold > 0.0)\n"
                "        inx_clip_surface_alpha(input.uv0, input.uv1, input.line_color.a);\n}"
            )
            passes = passes.replace(
                "[shader(\"fragment\")]\n"
                "uint2 fragment_picking(InxMeshInput input, bool front_facing : SV_IsFrontFace) : SV_Target0\n{\n"
                "    [branch] if (inx_parameters._alpha_clip_threshold > 0.0)\n"
                "        inx_evaluate_surface(input, front_facing);\n"
                "    return input.object_id;\n}",
                "[shader(\"fragment\")]\n"
                "uint2 fragment_picking(InxMeshInput input, bool front_facing : SV_IsFrontFace) : SV_Target0\n{\n"
                "    [branch] if (inx_parameters._alpha_clip_threshold > 0.0)\n"
                "        inx_clip_surface_alpha(input.uv0, input.uv1, input.line_color.a);\n"
                "    return input.object_id;\n}"
            )
            passes = passes.replace(
                "[shader(\"fragment\")]\n"
                "void fragment_shadow(InxMeshInput input, bool front_facing : SV_IsFrontFace)\n{\n"
                "    // The single-sample atlas uses the rasterizer's depth at the texel center.\n"
                "    // Retain alpha discard without exporting depth, so occluded fragments can test depth early.\n"
                "    [branch] if (inx_parameters._alpha_clip_threshold > 0.0)\n"
                "        inx_evaluate_surface(input, front_facing);\n}",
                "struct InxBuiltinShadowInput\n{\n"
                "    float4 position : SV_Position;\n"
                "    float4 uv01 : TEXCOORD0;\n"
                "    float line_alpha : TEXCOORD1;\n};\n"
                "InxBuiltinShadowInput inx_finish_builtin_shadow_vertex(InxVertexInput input, uint instance)\n{\n"
                "    InxBuiltinShadowInput result;\n"
                "    result.position = inx_finish_shadow_position_only(input, instance);\n"
                "    result.uv01 = float4(input.uv0, input.uv1);\n"
                "    result.line_alpha = input.bone_indices.w == 0x4C494E45u ? input.bone_weights.y : 1.0;\n"
                "    return result;\n}\n"
                "InxBuiltinShadowInput inx_finish_builtin_shadow_rigid_vertex(InxVertexInput input, uint instance)\n{\n"
                "    InxBuiltinShadowInput result;\n"
                "    result.position = inx_finish_shadow_position_only_rigid(input, instance);\n"
                f"    result.uv01 = {rigid_uv_expr};\n"
                "    result.line_alpha = 1.0;\n"
                "    return result;\n}\n"
                "[shader(\"fragment\")]\n"
                "void fragment_shadow(InxBuiltinShadowInput shadow_in)\n{\n"
                "    [branch] if (inx_parameters._alpha_clip_threshold > 0.0)\n"
                "        inx_clip_surface_alpha(shadow_in.uv01.xy, shadow_in.uv01.zw, shadow_in.line_alpha);\n}"
            )
            passes = passes.replace(
                "[shader(\"fragment\")]\n"
                "float2 fragment_motion(InxMeshInput input, bool front_facing : SV_IsFrontFace) : SV_Target0\n{\n"
                "    [branch] if (inx_parameters._alpha_clip_threshold > 0.0)\n"
                "        inx_evaluate_surface(input, front_facing);\n"
                "    return inx_mesh_has_motion_history(input)\n"
                "        ? inx_mesh_motion(input) - inx_view_jitter_delta_uv() : float2(0.0);\n}",
                "struct InxUvMotionInput\n{\n"
                "    float4 position : SV_Position;\n"
                "    float3 position_ws : TEXCOORD0;\n"
                "    nointerpolation uint2 flags_and_surface : TEXCOORD1;\n"
                "    float4 motion_current_clip : TEXCOORD2;\n"
                "    float4 motion_previous_clip : TEXCOORD3;\n"
                "    float4 uv01 : TEXCOORD4;\n"
                "    float line_alpha : TEXCOORD5;\n};\n"
                "InxUvMotionInput inx_finish_uv_motion_vertex(InxVertexInput input, uint instance)\n{\n"
                "    InxOpaqueMotionInput base = inx_finish_motion_position_only(input, instance);\n"
                "    InxUvMotionInput result;\n"
                "    result.position = base.position;\n"
                "    result.position_ws = base.position_ws;\n"
                "    result.flags_and_surface = uint2(base.object_flags, base.surface_id);\n"
                "    result.motion_current_clip = base.motion_current_clip;\n"
                "    result.motion_previous_clip = base.motion_previous_clip;\n"
                "    result.uv01 = float4(input.uv0, input.uv1);\n"
                "    result.line_alpha = input.bone_indices.w == 0x4C494E45u ? input.bone_weights.y : 1.0;\n"
                "    return result;\n}\n"
                "InxUvMotionInput inx_finish_uv_motion_rigid_vertex(InxVertexInput input, uint instance)\n{\n"
                "    InxOpaqueMotionInput base = inx_finish_motion_position_only_rigid(input, instance);\n"
                "    InxUvMotionInput result;\n"
                "    result.position = base.position;\n"
                "    result.position_ws = base.position_ws;\n"
                "    result.flags_and_surface = uint2(base.object_flags, base.surface_id);\n"
                "    result.motion_current_clip = base.motion_current_clip;\n"
                "    result.motion_previous_clip = base.motion_previous_clip;\n"
                f"    result.uv01 = {rigid_uv_expr};\n"
                "    result.line_alpha = 1.0;\n"
                "    return result;\n}\n"
                "[shader(\"fragment\")]\n"
                "float2 fragment_motion(InxUvMotionInput motion_in) : SV_Target0\n{\n"
                "    [branch] if (inx_parameters._alpha_clip_threshold > 0.0)\n"
                "        inx_clip_surface_alpha(motion_in.uv01.xy, motion_in.uv01.zw, motion_in.line_alpha);\n"
                "    bool has_history = (motion_in.flags_and_surface.x & 1u) != 0u &&\n"
                "                       motion_in.motion_current_clip.w > 0.0 && motion_in.motion_previous_clip.w > 0.0;\n"
                "    return has_history\n"
                "        ? inx_raster_motion(motion_in.motion_current_clip, motion_in.motion_previous_clip) - inx_view_jitter_delta_uv() : float2(0.0);\n}"
            )
            shadow_uv_locs = tuple(sorted({0} | _deform_vertex_locs(vertex) | ({4} if uses_uv0 else set()) | ({7} if uses_uv1 else set())))
            shadow_entries = (
                _mesh_instance_entries("vertex_shadow", "inx_finish_builtin_shadow_vertex", "InxBuiltinShadowInput",
                                       visible_implementation="inx_finish_builtin_shadow_rigid_vertex",
                                       visible_locs=shadow_uv_locs, emitted_structs=emitted_vertex_structs)
                + _mesh_instance_entries("vertex_shadow_rigid", "inx_finish_builtin_shadow_rigid_vertex", "InxBuiltinShadowInput",
                                         input_locs=shadow_uv_locs, visible_locs=shadow_uv_locs,
                                         emitted_structs=emitted_vertex_structs)
            )
            motion_entries = _mesh_instance_entries(
                "vertex_motion", "inx_finish_uv_motion_vertex", "InxUvMotionInput",
                visible_implementation="inx_finish_uv_motion_rigid_vertex",
                visible_locs=shadow_uv_locs, emitted_structs=emitted_vertex_structs
            )
        else:
            shadow_entries = (
                _mesh_instance_entries("vertex_shadow", "inx_finish_shadow_vertex",
                                       visible_implementation="inx_finish_shadow_rigid_vertex",
                                       visible_locs=_RIGID_MESH_LOCS, emitted_structs=emitted_vertex_structs)
                + _mesh_instance_entries("vertex_shadow_rigid", "inx_finish_shadow_rigid_vertex",
                                         input_locs=_RIGID_MESH_LOCS, visible_locs=_RIGID_MESH_LOCS,
                                         emitted_structs=emitted_vertex_structs)
            )
            motion_entries = _mesh_instance_entries(
                "vertex_motion", "inx_finish_motion_vertex",
                visible_implementation="inx_finish_motion_rigid_vertex",
                visible_locs=_RIGID_MESH_LOCS, emitted_structs=emitted_vertex_structs
            )
        opaque_pos_locs = tuple(sorted({0} | _deform_vertex_locs(vertex)))
        code.extend((passes,
                     shadow_entries,
                     _mesh_instance_entries("vertex_shadow_opaque", "inx_finish_shadow_opaque_vertex", "float4", " : SV_Position",
                                            visible_implementation="inx_finish_shadow_opaque_rigid_vertex",
                                            visible_locs=opaque_pos_locs, emitted_structs=emitted_vertex_structs),
                     _mesh_instance_entries("vertex_shadow_opaque_rigid", "inx_finish_shadow_opaque_rigid_vertex", "float4", " : SV_Position",
                                            input_locs=opaque_pos_locs, visible_locs=opaque_pos_locs,
                                            emitted_structs=emitted_vertex_structs),
                     motion_entries,
                     _mesh_instance_entries("vertex_motion_opaque", "inx_finish_motion_opaque_vertex", "InxOpaqueMotionInput",
                                            visible_implementation="inx_finish_motion_opaque_rigid_vertex",
                                            visible_locs=opaque_pos_locs, emitted_structs=emitted_vertex_structs)))
        if model.deferred_model:
            depth_layout = graph.load_reference("infernux.shader.lib.ray_surface_depth", 0, author, declaration)
            code.insert(0, "import " + depth_layout.name + ";")
            pbr = "true" if model.deferred_model == "PBR" else "false"
            code.append(f"static const bool INX_GBUFFER_PBR = {pbr};")
            gbuffer_source = _SURFACE_GBUFFER.replace("$depth", depth_layout.name)
            gbuffer_source = gbuffer_source.replace("$coverage_guard", coverage_guard)
            if builtin_uv_shadow:
                gbuffer_source = gbuffer_source.replace(
                    "[shader(\"fragment\")]\n"
                    "InxRaySurfaceOutput fragment_ray_surface(InxMeshInput input, bool front_facing : SV_IsFrontFace)\n{\n"
                    "    // Form the plane before coverage can discard a lane in this derivative quad.\n"
                    "    float3 normal = cross(ddx(input.position_ws), ddy(input.position_ws));\n"
                    "    [branch] if (inx_parameters._alpha_clip_threshold > 0.0)\n"
                    "        inx_evaluate_surface(input, front_facing);\n"
                    "    bool has_history = inx_mesh_has_motion_history(input);\n"
                    "    float2 raw_motion = inx_mesh_motion(input);\n"
                    "    float2 out_motion = has_history ? raw_motion - inx_view_jitter_delta_uv() : float2(0.0);\n"
                    "    float length_squared = dot(normal, normal);\n"
                    "    if (!(length_squared > 0.0))\n"
                    "        return {uint4(0u), out_motion};\n"
                    "    float3 toward_eye = inx_camera_toward_eye(input.position_ws);\n"
                    "    normal *= (dot(normal, toward_eye) < 0.0 ? -1.0 : 1.0) * rsqrt(length_squared);\n"
                    "    float2 encoded = inx_encode_surface_normal(normal);\n"
                    "    uint depth_and_motion = " + depth_layout.name + "::pack_ray_surface_depth(\n"
                    "        input.position.z, inx_ray_receiver_depth(input.position, input.position_ws, normal),\n"
                    "        input.motion_previous_clip, has_history);\n"
                    "    return {uint4(input.surface_id, packHalf2x16(encoded), packHalf2x16(raw_motion), depth_and_motion), out_motion};\n}",
                    "[shader(\"fragment\")]\n"
                    "InxRaySurfaceOutput fragment_ray_surface(InxUvMotionInput motion_in)\n{\n"
                    "    float3 normal = cross(ddx(motion_in.position_ws), ddy(motion_in.position_ws));\n"
                    "    [branch] if (inx_parameters._alpha_clip_threshold > 0.0)\n"
                    "        inx_clip_surface_alpha(motion_in.uv01.xy, motion_in.uv01.zw, motion_in.line_alpha);\n"
                    "    bool has_history = (motion_in.flags_and_surface.x & 1u) != 0u &&\n"
                    "                       motion_in.motion_current_clip.w > 0.0 && motion_in.motion_previous_clip.w > 0.0;\n"
                    "    float2 raw_motion = has_history\n"
                    "        ? inx_raster_motion(motion_in.motion_current_clip, motion_in.motion_previous_clip) : float2(0.0);\n"
                    "    float2 out_motion = has_history ? raw_motion - inx_view_jitter_delta_uv() : float2(0.0);\n"
                    "    float length_squared = dot(normal, normal);\n"
                    "    if (!(length_squared > 0.0))\n"
                    "        return {uint4(0u), out_motion};\n"
                    "    float3 toward_eye = inx_camera_toward_eye(motion_in.position_ws);\n"
                    "    normal *= (dot(normal, toward_eye) < 0.0 ? -1.0 : 1.0) * rsqrt(length_squared);\n"
                    "    float2 encoded = inx_encode_surface_normal(normal);\n"
                    "    uint depth_and_motion = " + depth_layout.name + "::pack_ray_surface_depth(\n"
                    "        motion_in.position.z, inx_ray_receiver_depth(motion_in.position, motion_in.position_ws, normal),\n"
                    "        motion_in.motion_previous_clip, has_history);\n"
                    "    return {uint4(motion_in.flags_and_surface.y, packHalf2x16(encoded), packHalf2x16(raw_motion), depth_and_motion), out_motion};\n}"
                )
            code.append(gbuffer_source)
    libraries = graph.sources()
    if model:
        libraries = (*libraries, ("inx_surface_model", model.path, model.source))
    add_module_imports(code, author.required_modules)
    return ShaderDefinition(declaration.name, source_path, module_name, parameters,
                            "\n".join(code), libraries, (*inputs, *_WORLD_RAY_INPUTS) if graph.ray_lit else inputs,
                            tuple(dict.fromkeys((*graph.ranges(), *(model.source_ranges if model else ()), *vertex_ranges,
                                                 *(vertex.author.source_ranges if vertex else ()), *author.source_ranges))),
                            author.domain, author.is_surface, model.name if model else None, model.deferred_model if model else None,
                            variant_info or fragment.info, vertex.path if vertex else None, author.color_outputs,
                            getattr(graph.ray_lit, "manifests", ()),
                            graph.ray_surfaces if graph.ray_lit else None)


def read_shader(path: Path, module_name: str) -> ShaderDefinition:
    return parse_shader(path.read_text(encoding="utf-8-sig"), str(path), module_name)


def _prepare_ray_lit(reader=None, *, _graph=None):
    """Compile the raster-authored surfaces against the shared ray material table."""
    graph = _graph if _graph is not None else LibraryGraph(reader)
    entries, dependencies, ranges = [], [], []
    graph.ordered.append(Module(*_RAY_TEXTURE_MODULE, {}))
    fragments = {}
    for name in ("lit", "unlit"):
        path = default_shading_model().with_name(name + ".frag.py")
        source = graph.reader(str(path))
        if source is None:
            raise FileNotFoundError(path)
        fragment = _read_fragment(source.removeprefix("\ufeff"), str(path), graph=graph)
        author = fragment.author
        author.ray_entry = "inx_ray_author_" + name
        entries.extend(author.function(fragment.main))
        dependencies.extend(fragment.dependencies)
        ranges.extend(author.source_ranges)
        fragments[name] = fragment

    unlit = fragments["unlit"]
    model_path, location = unlit.shading_model
    response_name = "inx_ray_unlit_response"
    model = read_shading_model(model_path, graph, unlit.author, location, namespace=response_name)
    graph.ordered.append(Module(response_name, model.path, model.source, {}, model.source_ranges))
    dependencies.append(response_name)
    lit = fragments["lit"].author
    parameters = tuple(lit.fields.values())
    values = [field for field in parameters if field.kind not in {"texture_2d", "buffer"}]
    textures = [field for field in parameters if field.kind == "texture_2d"]
    from .shader_ray_surface import optional_ray_surface, parameter_slot_declarations
    adapters, manifests = [], []
    for guid, path in graph.ray_surfaces:
        source = graph.reader(path)
        if source is None:
            raise FileNotFoundError(path)
        module_name = "inx_ray_surface_" + guid.replace("-", "_")
        adapter, diagnostic = optional_ray_surface(source, path, module_name, graph.reader,
                                                   schema_binding=len(adapters) + 1)
        if adapter is None:
            continue
        adapters.append(adapter)
        manifests.append(dict(adapter.manifest, guid=guid, entry_index=len(adapters) + 1))
        existing = {RESOURCE_MODULE[0], *(module.name for module in graph.ordered)}
        for name, library_path, library_source in adapter.libraries:
            if name not in existing:
                graph.ordered.append(Module(name, library_path, library_source, {}, ()))
                existing.add(name)
        graph.ordered.append(Module(adapter.module_name, adapter.source_path, adapter.generated_source, {},
                                    adapter.source_ranges))
    value_offsets = {field.name: index * 16 for index, field in enumerate(values)}
    texture_offsets = {field.name: len(values) * 16 + 4 + index * 4 for index, field in enumerate(textures)}
    base_alpha_offset = value_offsets["base_color"] + 12
    st_offset = value_offsets["albedo_map_st"]
    uv_set_offset = value_offsets["base_color_uv_set"]
    albedo_map_offset = texture_offsets["albedo_map"]
    dispatch = ["InxSurfaceData inx_ray_author_surface(InxMeshInput input, uint4 header, InxRayLitSampling sampling)",
                "{", "    switch (header.z)", "    {",
                "    case 0u: return inx_ray_author_lit(input, inx_ray_builtin_material(header.y), sampling);",
                "    case 1u: return inx_ray_author_unlit(input, inx_ray_builtin_material(header.y), sampling);"]
    for index, adapter in enumerate(adapters, 2):
        dispatch.append("    case " + str(index) + "u: return " + adapter.manifest["entry"] +
                        "(input, " + adapter.module_name + "_load(ray_lit_materials, header.y));")
    dispatch += ["    }", "    return (InxSurfaceData)0;", "}"]
    alpha_adapters = [(index, adapter) for index, adapter in enumerate(adapters, 2)
                      if adapter.manifest.get("may_alpha_clip", True)]
    alpha_dispatch = [
        "float inx_ray_builtin_alpha(uint byte_offset, uint entry_index, float4 uv01, float lod)",
        "{",
        f"    float base_alpha = asfloat(ray_lit_materials.Load(byte_offset + {base_alpha_offset}u));",
        f"    uint albedo_tex = ray_lit_materials.Load(byte_offset + {albedo_map_offset}u);",
        "    if ((albedo_tex & 7u) == 2u)",
        "        return base_alpha;",
        f"    float4 st = asfloat(ray_lit_materials.Load4(byte_offset + {st_offset}u));",
        f"    int uv_set = entry_index == 0u ? asint(ray_lit_materials.Load(byte_offset + {uv_set_offset}u)) : 0;",
        "    float2 uv = (uv_set == 1 ? uv01.zw : uv01.xy) * st.xy + st.zw;",
        "    return inx_ray_sample_texture(albedo_tex, uv, lod).a * base_alpha;",
        "}",
        "float inx_ray_author_alpha(RayPage page, TraceRay ray, RayHit candidate, uint4 header, float lod)",
        "{",
        "    if (header.z <= 1u)",
        "        return inx_ray_builtin_alpha(header.y, header.z, ray_triangle_uv_at_hit(page, candidate), lod);",
    ]
    if alpha_adapters:
        alpha_dispatch += [
            "    switch (header.z)",
            "    {",
        ]
        for index, adapter in alpha_adapters:
            alpha_dispatch += [
                f"    case {index}u:",
                "    {",
                "        RaySurfaceHit attributes = ray_surface_at_hit_fast(page, ray, candidate);",
                "        InxMeshInput input = (InxMeshInput)0;",
                "        input.surface_id = candidate.surface_id;",
                "        input.position_ws = attributes.position_ws;",
                "        input.normal_ws = attributes.normal_ws;",
                "        input.tangent_ws = attributes.tangent_ws;",
                "        input.color = attributes.color.rgb;",
                "        input.uv0 = attributes.uv0;",
                "        input.uv1 = attributes.uv1;",
                "        input.line_color = float4(1.0);",
                "        return " + adapter.manifest["entry"] + "(input, " + adapter.module_name + "_load(ray_lit_materials, header.y)).alpha;",
                "    }",
            ]
        alpha_dispatch.append("    }")
    alpha_dispatch += ["    return 1.0;", "}"]
    code = ["import " + RESOURCE_MODULE[0] + ";", "import inx_geometry;", "import inx_ray_traversal;",
            "import inx_ray_bsdf;", "import inx_ray_texture_pages;", "import inx_camera;", "import inx_lighting;", "import inx_frame;",
            *("import " + name + ";" for name in dict.fromkeys(dependencies)),
            *("import " + adapter.module_name + ";" for adapter in adapters),
            *parameter_slot_declarations(values, "InxRayBuiltin"),
            "struct ShaderParameters {", *lit.parameter_field_declarations(values), "};",
            "struct InxRayBuiltinValues {",
            *("    InxRayBuiltin_Slot_" + field.kind + " " + field.name + ";" for field in values), "};",
            "struct InxRayBuiltinPayload { InxRayBuiltinValues values; uint participation;",
            *("    uint " + field.name + ";" for field in textures), "};",
            "struct InxRayLitMaterial {", "    ShaderParameters values;", "    uint participation;",
            *("    uint " + field.name + ";" for field in textures), "};",
            "[[vk::binding(0, 3)]] StructuredBuffer<InxRayBuiltinPayload> inx_ray_schema_builtin;",
            "ByteAddressBuffer ray_lit_materials;",
            "uint4 inx_ray_material_header(uint id) { return ray_lit_materials.Load<uint4>(id * 16u); }",
            "uint inx_ray_participation(uint id) { return inx_ray_material_header(id).x; }",
            "InxRayLitMaterial inx_ray_builtin_material(uint byte_offset) {",
            "    let payload = ray_lit_materials.Load<InxRayBuiltinPayload>(byte_offset);",
            "    InxRayLitMaterial result = (InxRayLitMaterial)0;",
            *("    result.values." + field.name + " = payload.values." + field.name + ".value;" for field in values),
            *("    result." + field.name + " = payload." + field.name + ";" for field in textures),
            "    return result;", "}",
            _SURFACE_SAMPLING, _RAY_LIT_SAMPLING, *entries, *dispatch, *alpha_dispatch, _SURFACE_COVERAGE, '#include "inx_ray_transport.slang"']
    return ShaderDefinition("Lit", lit.path, _RAY_LIT_MODULE, parameters, "\n".join(code), graph.sources(),
                            source_ranges=(*graph.ranges(), *ranges), domain="mesh", surface=True, info=fragments["lit"].info,
                            ray_surfaces=tuple(manifests))


def _world_ray_module(graph, owner, location):
    if not graph.allow_world_rays:
        owner.error(location, "World ray queries require a graphics or graph compute program", code="author.stage")
    if graph.ray_lit is None:
        # Materials keep the graphics author contract. Their dependencies share
        # this graph's module identities; only the calling numerical library is
        # constrained to compute operations.
        numerical_context = graph.compute_autodiff
        graph.compute_autodiff = None
        try:
            lit = _prepare_ray_lit(_graph=graph)
        finally:
            graph.compute_autodiff = numerical_context
        library_paths = {module.path for module in graph.ordered}
        ranges = tuple(span for span in lit.source_ranges if span[0] not in library_paths)
        graph.ray_lit = Module(lit.module_name, lit.source_path, lit.generated_source, {}, ranges)
        graph.ray_lit.manifests = lit.ray_surfaces
        graph.ordered.append(graph.ray_lit)
    return graph.ray_lit


def _prepare_source(source, source_path, module_name, reader, *, metadata_only=False,
                    vertex_source=None, ray_surfaces=(), resolve_id=None):
    """Return a plain native preparation snapshot; no Python object enters GPU work."""
    with using_shader_id_resolver(resolve_id):
        return _lower_source(source, source_path, module_name, reader, metadata_only, vertex_source, ray_surfaces)


def _lower_source(source, source_path, module_name, reader, metadata_only, vertex_source, ray_surfaces):
    from infernux._source_kinds import source_extension

    source = source.removeprefix("\ufeff")
    if metadata_only:
        return "", (), json.dumps(read_shader_info(source, source_path), ensure_ascii=False), ()
    if source_extension(source_path) == ".vert.py":
        graph = LibraryGraph(reader)
        owner = ShaderEmitter(source, source_path)
        vertex = read_vertex(source_path, graph, owner, ast.Constant(value=None, lineno=1, col_offset=0), source=source)
        parameters = tuple(vertex.author.fields.values())
        code, ranges, modules = vertex.emit()
        prefix = ["import " + RESOURCE_MODULE[0] + ";", "import inx_geometry;",
                  *engine_imports(vertex.methods, vertex.author.alias, graph=graph, owner=vertex.author),
                  *("import " + name + ";" for name in vertex.dependencies),
                  *vertex.author.parameter_declarations(parameters)]
        add_module_imports(prefix, modules)
        schema = {"name": vertex.name, "domain": "vertex", "info": vertex.info,
                  "parameters": [asdict(field) for field in parameters], "inputs": []}
        return "\n".join([*prefix, code]), graph.sources(), json.dumps(schema, ensure_ascii=False), (*graph.ranges(), *vertex.author.source_ranges, *ranges)
    if source_extension(source_path) == ".shadingmodel.py":
        graph = LibraryGraph(reader)
        owner = ShaderEmitter(source, source_path)
        model = read_shading_model(source_path, graph, owner, ast.Constant(value=None, lineno=1, col_offset=0), source=source)
        schema = {"name": model.name, "domain": "shadingmodel", "lighting_contract": model.contract,
                  "info": model.info,
                  "parameters": [], "inputs": []}
        return model.source, graph.sources(), json.dumps(schema, ensure_ascii=False), (*graph.ranges(), *model.source_ranges)
    if source_extension(source_path) == ".shaderlib.py":
        graph = LibraryGraph(reader, allow_world_rays=True)
        owner = ShaderEmitter(source, source_path)
        module = graph.load(Path(source_path), owner, ast.Constant(value=None, lineno=1, col_offset=0), source=source)
        schema = {"name": Path(source_path).name[:-len(".shaderlib.py")], "domain": "library",
                  "info": read_shader_info(source, source_path),
                  "parameters": [], "inputs": [],
                  "functions": [{"name": name, "return_type": function.result, "arguments": function.arguments,
                                 "requires": function.effects, "signature": function.source_signature,
                                 "documentation": function.documentation}
                                for name, function in module.functions.items()]}
        libraries = tuple(item for item in graph.sources() if item[0] != module.name)
        return module.source, libraries, json.dumps(schema, ensure_ascii=False), graph.ranges()
    vertex_path = None
    if vertex_source is not None:
        vertex_path, vertex_text = vertex_source
        source_reader = reader
        def reader(path):
            if Path(path) == Path(vertex_path):
                return vertex_text
            return source_reader(path) if source_reader is not None else Path(path).read_text(encoding="utf-8-sig")
    definition = parse_shader(source.removeprefix("\ufeff"), source_path, module_name, reader=reader, vertex_path=vertex_path, ray_surfaces=ray_surfaces)
    schema = {"name": definition.name, "domain": definition.domain, "surface": definition.surface,
              "color_outputs": definition.color_outputs,
              "info": definition.info,
              "shading_model": definition.shading_model, "deferred_model": definition.deferred_model,
              "vertex_source": definition.vertex_source,
              "parameters": [asdict(field) for field in definition.parameters],
              "inputs": [asdict(field) for field in definition.inputs],
              "ray_surfaces": definition.ray_surfaces,
              "ray_surface_catalog": None if definition.ray_surface_catalog is None else
                                     [guid for guid, _ in definition.ray_surface_catalog]}
    if definition.surface and definition.info["shader_id"] not in {"infernux/lit", "infernux/unlit"}:
        from .shader_ray_surface import optional_ray_surface
        adapter, diagnostic = optional_ray_surface(source, source_path, module_name + "_secondary", reader)
        schema["ray_surface"] = adapter.manifest if adapter else None
        schema["ray_surface_diagnostic"] = diagnostic
    return definition.generated_source, definition.libraries, json.dumps(schema, ensure_ascii=False), definition.source_ranges
