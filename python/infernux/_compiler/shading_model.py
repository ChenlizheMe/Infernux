"""Typed surface-lighting responses compiled without executing host Python."""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
from pathlib import Path

from .shader_library import Module, ShaderEmitter, builtin_shader_root, declarations, engine_imports
from .slang_ast import add_module_imports, qualified
from .shader_info import INFO_DEFAULTS, info_field, read_shader_info


_LIGHTING = {
    "lighting.pbr": ("inx_shade_pbr<tiled_lighting>", "float3", ("InxSurfaceData", "InxShadingContext")),
    "lighting.pbr_indirect": ("inx_pbr_indirect", "float3", ("InxSurfaceData", "InxShadingContext")),
    "lighting.main_light": ("inx_main_light<tiled_lighting>", "InxLight", ("InxShadingContext", "float3")),
    "lighting.view_direction": ("inx_view_direction", "float3", ("InxShadingContext",)),
    "lighting.direct": ("inx_author_direct<tiled_lighting>", "float3", ("InxSurfaceData", "InxShadingContext")),
    "lighting.ambient": ("inx_ambient_irradiance", "float3", ("InxShadingContext", "float3")),
}


_DIRECT_RESPONSE = """
public struct InxAuthorLightResponse<let tiled_lighting : bool> : IInxLightResponse
{
    InxSurfaceData surface;
    InxShadingContext context;
    public float3 evaluate(InxLight light)
    {
        return shade_light<tiled_lighting>(surface, context, light);
    }
};
float3 inx_author_direct<let tiled_lighting : bool>(InxSurfaceData surface, InxShadingContext context)
{
    InxAuthorLightResponse<tiled_lighting> response;
    response.surface = surface;
    response.context = context;
    return inx_direct_lighting<tiled_lighting, InxAuthorLightResponse<tiled_lighting>>(
        context, context.shadow_plane_ws, response);
}
"""


class _ModelEmitter(ShaderEmitter):
    def __init__(self, *args, contract, **kwargs):
        super().__init__(*args, **kwargs)
        self.contract = contract
        self.lighting_mode = "tiled_lighting"

    def infer(self, node):
        if (isinstance(node, ast.Call) and self.symbol(qualified(node.func)) != qualified(node.func)
                and self.symbol(qualified(node.func)) in _LIGHTING):
            return _LIGHTING[self.symbol(qualified(node.func))][1]
        return super().infer(node)

    def visit_Call(self, node):
        operation = self.symbol(qualified(node.func))
        if operation == qualified(node.func):
            return super().visit_Call(node)
        if self.contract == "unlit" and operation == "lighting.shade":
            self.error(node, "An unlit shading model does not request lighting resources", code="author.capability")
        if operation not in _LIGHTING:
            return super().visit_Call(node)
        if self.contract == "unlit":
            self.error(node, "An unlit shading model does not request lighting resources", code="author.capability")
        symbol, _, arguments = _LIGHTING[operation]
        if node.keywords or len(node.args) != len(arguments):
            self.error(node, "Lighting arguments must match the typed signature", code="author.type")
        for value, expected in zip(node.args, arguments):
            if self.infer(value) != expected:
                self.error(value, "Lighting argument requires " + expected, code="author.type")
        return symbol + "(" + ", ".join(self.visit(value) for value in node.args) + ")"


@dataclass(frozen=True)
class ShadingModel:
    name: str
    path: str
    contract: str
    source: str
    dependencies: tuple[str, ...]
    source_ranges: tuple
    deferred_model: str | None
    info: dict


def read_shading_model(path, graph, owner, location, *, source=None, namespace="inx_shading_model"):
    path = Path(path).resolve()
    if source is None:
        try:
            source = graph.reader(str(path))
        except FileNotFoundError:
            source = None
        if source is None:
            owner.error(location, "Shading model source does not exist: " + str(path), code="author.reference")
    source = source.removeprefix("\ufeff")
    alias, imports, body = declarations(source, str(path))
    author = ShaderEmitter(source, str(path), aliases=(alias,))
    if len(body) != 1 or not isinstance(body[0], ast.ClassDef):
        author.error(ast.Constant(value=None, lineno=1, col_offset=0), "Declare one shader.shadingmodel class")
    declaration = body[0]
    if declaration.decorator_list or len(declaration.bases) != 1 or qualified(declaration.bases[0]) != alias + ".shadingmodel":
        author.error(declaration, "Declare a shader.shadingmodel class")
    contract, methods = None, []
    for statement in declaration.body:
        if info_field(statement) in INFO_DEFAULTS:
            continue
        if (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                and qualified(statement.targets[0]) == "lighting_contract" and contract is None):
            if not isinstance(statement.value, ast.Constant) or statement.value.value not in {
                "standard_pbr", "unlit", "custom_response",
            }:
                author.error(statement, "lighting_contract is standard_pbr, unlit or custom_response", code="author.capability")
            contract = statement.value.value
        elif isinstance(statement, ast.FunctionDef):
            methods.append(statement)
        elif isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant) and isinstance(statement.value.value, str):
            pass
        else:
            author.error(statement, "Shading models contain a lighting_contract and typed methods")
    if contract is None:
        author.error(declaration, "Shading models declare their lighting_contract", code="author.capability")
    functions, dependencies = graph.imports(imports, author)
    for method in methods:
        name = "self." + method.name
        if name in functions:
            author.error(method, "Duplicate shading model method: " + method.name)
        functions[name] = replace(author.signature(method, namespace + "::" + method.name, method=True),
                                  lighting_specialization=True)
    entry = functions.get("self.shade")
    if entry is None or entry.arguments != ("InxSurfaceData", "InxShadingContext") or entry.result != "float3":
        author.error(declaration, "shade(self, surface: shader.SurfaceData, ctx: shader.ShadingContext) returns shader.vec3",
                     code="author.type")
    direct_calls = [node for method in methods for node in ast.walk(method)
                    if isinstance(node, ast.Call) and qualified(node.func) == alias + ".lighting.direct"]
    if direct_calls:
        response = functions.get("self.shade_light")
        if (response is None or response.arguments != ("InxSurfaceData", "InxShadingContext", "InxLight")
                or response.result != "float3"):
            author.error(direct_calls[0], "lighting.direct requires shade_light(self, surface: shader.SurfaceData, "
                         "ctx: shader.ShadingContext, light: shader.LightData) -> shader.vec3", code="author.type")
    code = ["import inx_geometry;", *engine_imports(body, alias, graph=graph, owner=author), *("import " + name + ";" for name in dependencies)]
    if contract != "unlit":
        code.append("import inx_lighting;")
    code.append("namespace " + namespace + " {")
    ranges = []
    for method in methods:
        emitter = _ModelEmitter(source, str(path), aliases=(alias,), functions=functions, contract=contract)
        code.extend(emitter.emit_function(method, functions["self." + method.name], method=True, public=True))
        ranges.extend(emitter.source_ranges)
        author.required_modules.update(emitter.required_modules)
    if direct_calls:
        code.append(_DIRECT_RESPONSE)
    code.append("}")
    add_module_imports(code, author.required_modules)
    builtin_models = {builtin_shader_root().joinpath(name + ".shadingmodel.py").resolve(): model
                      for name, model in (("pbr", "PBR"), ("unlit", "Unlit"), ("toon", "Toon"))}
    return ShadingModel(declaration.name, str(path), contract, "\n".join(code), dependencies, tuple(ranges),
                        builtin_models.get(path), read_shader_info(source, str(path)))


def default_shading_model():
    return builtin_shader_root() / "pbr.shadingmodel.py"


def surface_lighting_module(graph, owner, location):
    """Link the same model responses used by Surface into a material evaluator."""
    if graph.lighting_registry is not None:
        return graph.lighting_registry
    module = Module("inx_material_lighting", "<infernux/shader/material_lighting>", "", {})
    graph.lighting_registry = module
    imports, branches = [], []
    for name in ("pbr", "unlit", "toon"):
        namespace = "inx_response_" + name
        model = read_shading_model(builtin_shader_root() / (name + ".shadingmodel.py"), graph, owner, location,
                                   namespace=namespace)
        response = Module(namespace, model.path, model.source, {}, model.source_ranges)
        graph.ordered.append(response)
        imports.append("import " + response.name + ";")
        branches.append("    if (model_id == INX_" + name.upper() + "_MODEL_ID) return " + namespace
                        + "::shade<tiled_lighting>(surface, context);")
    module.source = "\n".join(["import inx_geometry;", "import inx_lighting;", *imports,
        "float3 inx_evaluate_non_pbr_material<let tiled_lighting : bool>(",
        "    InxSurfaceData surface, InxShadingContext context, uint model_id)", "{",
        *branches[1:], "    return float3(0.0);", "}",
        "public float3 inx_evaluate_material<let tiled_lighting : bool>(",
        "    InxSurfaceData surface, InxShadingContext context, uint model_id)", "{",
        branches[0],
        "    return inx_evaluate_non_pbr_material<tiled_lighting>(surface, context, model_id);", "}",
        "public float3 inx_evaluate_material_ray<let tiled_lighting : bool>(",
        "    InxSurfaceData surface, InxShadingContext context, uint model_id, float4 diffuse)",
        "{",
        "    if (model_id == INX_PBR_MODEL_ID)",
        "        return inx_shade_pbr_ray<tiled_lighting>(surface, context, diffuse);",
        "    return inx_evaluate_non_pbr_material<tiled_lighting>(surface, context, model_id);",
        "}",
        "public float3 inx_evaluate_material_ray_mobile<let tiled_lighting : bool>(",
        "    InxSurfaceData surface, InxShadingContext context, uint model_id, float4 diffuse)",
        "{",
        "    if (model_id == INX_PBR_MODEL_ID)",
        "        return inx_shade_pbr_ray_mobile<tiled_lighting>(surface, context, diffuse);",
        "    return inx_evaluate_non_pbr_material<tiled_lighting>(surface, context, model_id);",
        "}",
        "public float3 inx_evaluate_indirect_delta(InxSurfaceData surface, InxShadingContext context,",
        "    uint model_id, float visibility, float4 diffuse)",
        "{",
        "    InxSurfaceData corrected = surface;",
        "    corrected.occlusion *= visibility;",
        "    if (model_id == INX_PBR_MODEL_ID)",
        "    {",
        "        if (diffuse.a > 0.0)",
        "            return inx_shade_pbr_ray<false>(corrected, context, diffuse)",
        "                 - inx_shade_pbr<false>(surface, context);",
        "        return inx_pbr_indirect(corrected, context) - inx_pbr_indirect(surface, context);",
        "    }",
        "    if (model_id == INX_TOON_MODEL_ID)",
        "        return inx_response_toon::ambient<false>(corrected, context)",
        "             - inx_response_toon::ambient<false>(surface, context);",
        "    return float3(0.0);",
        "}"])
    graph.ordered.append(module)
    return module
