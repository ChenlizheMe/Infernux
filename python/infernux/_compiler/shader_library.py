"""Static ShaderLib imports and typed functions shared by GPU author domains."""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path

from infernux.shader._language import INTRINSICS, TYPES
from .slang_ast import SlangEmitter, add_module_imports, qualified
from .shader_types import (
    BUFFER_ELEMENTS, BUFFER_TYPES, MULTISAMPLED_TYPES, RESOURCE_DIMENSIONS,
    RESOURCE_ELEMENTS, RESOURCE_MODULE, RESOURCE_TYPES, STRUCT_FIELDS, STRUCT_TYPES, SURFACE_FIELDS,
)
from .diagnostics import parse_gpu_module


@dataclass(frozen=True)
class _CookShaderSources:
    resource_root: Path
    by_id: dict[tuple[str, str], str | None]
    project_libraries: dict[Path, Path] | None
    ray_surfaces: Callable[[], Iterable[tuple[str, str]]] | None


# A package build can run alongside an open Editor with a different catalog.
_cook_catalog: ContextVar[_CookShaderSources | None] = ContextVar("shader_cook_catalog", default=None)
_author_id_resolver: ContextVar[Callable[[str, str], str] | None] = ContextVar("shader_author_id_resolver", default=None)


@contextmanager
def using_shader_id_resolver(resolve_id):
    token = _author_id_resolver.set(resolve_id)
    try:
        yield
    finally:
        _author_id_resolver.reset(token)


@contextmanager
def using_cooked_shader_sources(resource_root, paths_by_id, *, project_libraries=None, ray_surfaces=None):
    token = _cook_catalog.set(_CookShaderSources(Path(resource_root).resolve(), paths_by_id,
                                                 project_libraries, ray_surfaces))
    try:
        yield
    finally:
        _cook_catalog.reset(token)


def project_surface_sources():
    catalog = _cook_catalog.get()
    if catalog is not None and catalog.ray_surfaces is not None:
        return catalog.ray_surfaces()
    from infernux.lib import _Infernux

    return _Infernux._shader_project_surface_sources()


def builtin_shader_root():
    from infernux import resources

    catalog = _cook_catalog.get()
    if catalog is not None:
        return catalog.resource_root / "shaders"
    if resources._player_shader_root is not None:
        return Path(resources._player_shader_root)
    return Path(resources.resources_path) / "shaders"


def cooked_shader_library_path(source: Path) -> Path | None:
    """Resolve source from the current cook while retaining its author location."""
    catalog = _cook_catalog.get()
    if catalog is None or catalog.project_libraries is None:
        return None
    if source.is_relative_to(catalog.resource_root / "shaders"):
        return source
    path = catalog.project_libraries.get(source)
    if path is None:
        raise FileNotFoundError(f"ShaderLib is absent from the Player asset catalog: {source}")
    return path


_RAY_ARGUMENTS = ("float3", "float3", "float", "float", "uint", "float")
_RAY_FUNCTIONS = {"ray.trace_closest": ("inx_world_ray_closest", "InxRaySurfaceHit", _RAY_ARGUMENTS),
                  "ray.trace_visibility": ("inx_world_ray_visibility", "bool", _RAY_ARGUMENTS),
                  "ray._diffuse_candidates": ("inx_ray_diffuse_sample", "InxDiffuseCandidate", (
                      "float3", "float3", "float3", "uint2", "bool", "float4")),
                  "ray._trace_diffuse_world": ("inx_trace_diffuse_world", "InxDiffuseCandidate", ("uint4", "uint4")),
                  "ray._diffuse_sample": ("inx_ray_diffuse_sample", "InxRaySignal", (
                      "uint2", "bool", "uint4", "uint4", "uint4", "InxBuffer_uint4")),
                  "ray._trace_probe": ("inx_trace_probe", "InxProbeHit", ("float3", "float3")),
                  "ray._probe_radiance": ("inx_ray_probe_radiance", "float4", (
                      "float3", "uint4", "uint", "InxBuffer_uint4", "uint")),
                  "ray._reference_radiance": ("inx_ray_reference_radiance", "float4", (
                      "float3", "float3", "InxBuffer_uint4", "uint", "uint"))}
_ENGINE_FUNCTIONS = {"frame_time": ("inx_frame_time", "float", ()),
                     "frame_delta_time": ("inx_frame_delta_time", "float", ()),
                     "_previous_ray_geometry_serial": ("inx_previous_ray_geometry_serial", "uint", ()),
                     "_ray_lighting_changed": ("inx_ray_lighting_changed", "bool", ()),
                     "_ray_proposals_changed": ("inx_ray_proposals_changed", "bool", ()),
                     "_view_sample_index": ("inx_view_sample_index", "uint", ()),
                     "_view_jitter_delta_uv": ("inx_view_jitter_delta_uv", "float2", ()),
                     "_view_jitter_pixels": ("inx_view_jitter_pixels", "float2", ()),
                     "_resolved_shading_context": ("inx_shading_context", "InxShadingContext",
                                                   ("float3", "float3", "float", "float2", "uint", "bool", "float")),
                     "view": ("inx_view_context", "InxViewContext", ()),
                     "camera": ("inx_camera_context", "InxCameraContext", ()), **_RAY_FUNCTIONS}
_ENGINE_FUNCTIONS.update({
    "lighting._shade_ray": ("inx_evaluate_material_ray", "float3", (
        "InxSurfaceData", "InxShadingContext", "uint", "float4")),
    "lighting._shade_ray_mobile": ("inx_evaluate_material_ray_mobile", "float3", (
        "InxSurfaceData", "InxShadingContext", "uint", "float4")),
    "lighting._indirect_delta": ("inx_evaluate_indirect_delta", "float3", (
        "InxSurfaceData", "InxShadingContext", "uint", "float", "float4")),
    "lighting._sun_shadow": ("inx_sun_shadow_moments", "float4", ("float3", "float3", "float", "float2")),
    "lighting._sun_shadow_fast": ("inx_sun_shadow_moments_fast", "float4", ("float3", "float3", "float", "float2")),
    "lighting._sun_shadow_low": ("inx_sun_shadow_moments_low", "float4", ("float3", "float3", "float", "float2")),
    "lighting.sun": ("inx_sun", "float4", ()),
    "lighting.sun_radiance": ("inx_sun_radiance", "float3", ()),
    "lighting.time_of_day": ("inx_time_of_day", "float", ()),
    "lighting.sky_horizon": ("inx_sky_horizon", "float3", ()),
    "lighting.sky_zenith": ("inx_sky_zenith", "float3", ()),
    "lighting.sky_ground": ("inx_sky_ground", "float3", ()),
    "lighting.sky_tint": ("inx_sky_tint", "float3", ("float3",)),
    "lighting.sun_disc": ("inx_sun_disc", "float3", ("float3",)),
    "lighting.sky_gradient": ("inx_sky_gradient", "float3", ("float3",)),
    "lighting.sky": ("inx_sky", "float3", ("float3",)),
    "lighting.particle_pbr": ("inx_particle_pbr", "float3", ("InxSurfaceData", "InxParticleInput")),
    "lighting.six_way_smoke": ("inx_particle_six_way_smoke", "float3", (
        "InxParticleInput", "float3", "float3", "float3", "float", "float", "float", "float", "float")),
})
_ENGINE_MODULES = {"inx_ui_context": ("UIContext", "WorldUIContext"),
                   "inx_particle": ("ParticleContext",),
                   "inx_particle_lighting": ("lighting.particle_pbr", "lighting.six_way_smoke"),
                   "inx_frame": ("frame_time", "frame_delta_time", "_previous_ray_geometry_serial",
                                 "_ray_lighting_changed", "_ray_proposals_changed", "_view_jitter_delta_uv",
                                 "_view_jitter_pixels", "_view_sample_index", "view", "ViewContext"),
                   "inx_camera": ("camera", "CameraContext"),
                   "inx_lighting": ("lighting._sun_shadow", "lighting._sun_shadow_fast", "lighting._sun_shadow_low",
                                    "lighting.sun", "lighting.sun_radiance",
                                    "lighting.time_of_day", "lighting.sky_horizon", "lighting.sky_zenith",
                                    "lighting.sky_ground", "lighting.sky_tint", "lighting.sun_disc",
                                    "lighting.sky_gradient", "lighting.sky"),
                   "inx_math": ("inverse", "matrix_comp_mult", "outer_product")}
_CONSTRUCTORS = {"ShadingContext": ("InxShadingContext", "inx_shading_context"),
                 "FragmentOutput": ("InxFragmentOutput", "inx_fragment_output"),
}


def engine_imports(body, alias, *, graph, owner):
    names = {
        qualified(node): node
        for declaration in body for node in ast.walk(declaration)
        if isinstance(node, ast.Attribute)
    }
    modules = [module for module, exports in _ENGINE_MODULES.items()
               if any(alias + "." + name in names for name in exports)]
    ray_use = next((names[alias + "." + name] for name in _RAY_FUNCTIONS
                    if alias + "." + name in names), None)
    if ray_use is not None:
        from .shader import _world_ray_module

        modules.append(_world_ray_module(graph, owner, ray_use).name)
    if any(alias + "." + name in names for name in (
        "lighting.shade", "lighting._shade_ray", "lighting._shade_ray_mobile", "lighting._indirect_delta",
    )):
        from .shading_model import surface_lighting_module

        modules.append(surface_lighting_module(graph, owner, body[0]).name)
    return tuple("import " + module + ";" for module in modules)


def uses_surface_lighting(body, alias, functions):
    return any(function.lighting_specialization for function in functions.values()) or any(
        isinstance(node, ast.Call) and qualified(node.func) in {
            alias + ".lighting.shade", alias + ".lighting._shade_ray", alias + ".lighting._shade_ray_mobile",
            alias + ".lighting._indirect_delta",
            alias + ".lighting.particle_pbr",
            alias + ".lighting.six_way_smoke"}
        for declaration in body for node in ast.walk(declaration)
    )


@dataclass(frozen=True)
class Function:
    symbol: str
    result: str
    arguments: tuple[str, ...]
    lighting_specialization: bool = False
    effects: tuple[str, ...] = ()
    source_signature: str = ""
    documentation: str = ""
    differentiable: bool = False


def lib(_fn=None, *, differentiable: bool = False):
    """Declare a pure GPU ShaderLib helper or library class with optional Slang ``[Differentiable]`` emission."""
    if not isinstance(differentiable, bool):
        raise TypeError("shader.lib differentiable option must be a bool")

    def _decorate(target):
        setattr(target, "_infernux_shader_lib_differentiable", differentiable)
        setattr(target, "_infernux_differentiable", differentiable)
        return target

    return _decorate if _fn is None else _decorate(_fn)


import infernux.shader as _shader_module
if not hasattr(_shader_module, "lib"):
    setattr(_shader_module, "lib", lib)


def _parse_lib_decorators(node, aliases, owner, *, default_differentiable: bool = False) -> bool:
    if not node.decorator_list:
        return bool(default_differentiable)
    lib_names = {f"{alias}.lib" for alias in aliases} | {"lib", "shader.lib"}
    differentiable = bool(default_differentiable)
    for dec in node.decorator_list:
        if isinstance(dec, (ast.Name, ast.Attribute)) and qualified(dec) in lib_names:
            continue
        if isinstance(dec, ast.Call) and qualified(dec.func) in lib_names:
            if dec.args or any(kw.arg != "differentiable" for kw in dec.keywords):
                owner.error(dec, "shader.lib accepts only keyword option differentiable=True/False", code="author.decorator")
            for kw in dec.keywords:
                if not isinstance(kw.value, ast.Constant) or not isinstance(kw.value.value, bool):
                    owner.error(kw.value, "shader.lib differentiable must be a boolean literal", code="author.decorator")
                differentiable = bool(kw.value.value)
            continue
        owner.error(node, "GPU helpers use a fixed typed positional signature", code="author.decorator")
    return differentiable


_FRAGMENT_EFFECTS = {"ddx": "derivatives", "ddy": "derivatives", "fwidth": "derivatives",
                     "sample": "implicit_lod", "sample_bias": "implicit_lod", "clip": "discard"}


def typed_function_call(owner, node, function, *, lighting_mode="false"):
    if node.keywords or len(node.args) != len(function.arguments):
        owner.error(node, "Shader helper arguments must match its typed positional signature")
    specialization = "<" + lighting_mode + ">" if function.lighting_specialization else ""
    return function.symbol + specialization + "(" + ", ".join(owner.visit(arg) for arg in node.args) + ")"


def _function_calls(definition):
    return tuple(qualified(node.func) for node in ast.walk(definition) if isinstance(node, ast.Call))


def function_effects(definitions, functions, owner, *, method=False):
    """Propagate effects through local and already-resolved imported calls."""
    definitions = {("self." if method else "") + definition.name: definition for definition in definitions}
    calls = {name: _function_calls(definition) for name, definition in definitions.items()}
    direct = {name: {_FRAGMENT_EFFECTS[owner.symbol(call)] for call in targets
                     if owner.symbol(call) != call and owner.symbol(call) in _FRAGMENT_EFFECTS}
              for name, targets in calls.items()}
    effects = direct.copy()
    while True:
        propagated = {name: direct[name].union(*(effects[call] if call in effects else functions[call].effects
                                                for call in targets if call in functions))
                      for name, targets in calls.items()}
        if propagated == effects:
            break
        effects = propagated
    return {name: replace(function, effects=tuple(sorted(effects[name]))) if name in effects else function
            for name, function in functions.items()}


@dataclass
class Module:
    name: str
    path: str
    source: str
    functions: dict[str, Function]
    source_ranges: tuple = ()


@dataclass(slots=True)
class _LibrarySource:
    module: Module
    text: str
    alias: str
    definitions: list[ast.FunctionDef]
    functions: dict[str, Function]
    header: list[str]

    def emit(self, emitter_type, *, differentiable=()):
        code = list(self.header)
        ranges = []
        modules = set()
        for definition in self.definitions:
            function = self.module.functions[definition.name]
            emitter = emitter_type(self.text, self.module.path, aliases=(self.alias,), functions=self.functions)
            emit_diff = bool(function.differentiable or function.symbol in differentiable)
            code.extend(emitter.emit_function(definition, function, public=True,
                                              differentiable=emit_diff))
            ranges.extend(emitter.source_ranges)
            modules.update(emitter.required_modules)
        add_module_imports(code, modules)
        code.append("}")
        self.module.source = "\n".join(code)
        self.module.source_ranges = tuple(ranges)


class ShaderEmitter(SlangEmitter):
    lighting_mode = "false"
    stage = None
    uses_discard = False

    def __init__(self, source, path, *, aliases=("shader",), functions=None, types=None):
        super().__init__(source, path, aliases=aliases, types=types)
        self.functions = dict(functions or {})

    def visit_Attribute(self, node):
        if self.infer(node.value) in STRUCT_FIELDS:
            self.infer(node)
        return super().visit_Attribute(node)

    def infer(self, node):
        if isinstance(node, ast.Subscript):
            element = BUFFER_ELEMENTS.get(self.infer(node.value))
            if element is not None:
                return element
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "len"
                and len(node.args) == 1 and self.infer(node.args[0]) in BUFFER_ELEMENTS):
            return "uint"
        if (isinstance(node, ast.Call) and self.symbol(qualified(node.func)) != qualified(node.func)
                and self.symbol(qualified(node.func)) == "lighting.shade"):
            return "float3"
        if (isinstance(node, ast.Call) and self.symbol(qualified(node.func)) != qualified(node.func)
                and self.symbol(qualified(node.func)) in _CONSTRUCTORS):
            return _CONSTRUCTORS[self.symbol(qualified(node.func))][0]
        if (isinstance(node, ast.Call) and self.symbol(qualified(node.func)) != qualified(node.func)
                and self.symbol(qualified(node.func)) in _ENGINE_FUNCTIONS):
            return _ENGINE_FUNCTIONS[self.symbol(qualified(node.func))][1]
        if (isinstance(node, ast.Call) and self.symbol(qualified(node.func)) == "SurfaceData"
                and self.symbol(qualified(node.func)) != qualified(node.func)):
            return "InxSurfaceData"
        if isinstance(node, ast.Attribute):
            fields = STRUCT_FIELDS.get(self.infer(node.value))
            if fields is not None:
                if node.attr not in fields:
                    self.error(node, "Unknown shader stage input: " + node.attr, code="author.type")
                return fields[node.attr]
        if (isinstance(node, ast.Call) and self.symbol(qualified(node.func)) != qualified(node.func)
                and self.symbol(qualified(node.func)) in {"sample", "sample_level", "sample_bias", "sample_grad", "load"}):
            if not node.args:
                self.error(node, "A texture operation needs a declared GPU image", code="author.type")
            return RESOURCE_ELEMENTS.get(self.infer(node.args[0]))
        if (isinstance(node, ast.Call) and self.symbol(qualified(node.func)) != qualified(node.func)
                and self.symbol(qualified(node.func)) == "dimensions"):
            if not node.args or (kind := self.infer(node.args[0])) not in RESOURCE_DIMENSIONS:
                self.error(node, "dimensions receives a declared GPU image", code="author.type")
            return "uint" + str(RESOURCE_DIMENSIONS[kind])
        if (isinstance(node, ast.Call) and self.symbol(qualified(node.func)) == "sample_count"
                and self.symbol(qualified(node.func)) != qualified(node.func)):
            return "uint"
        if isinstance(node, ast.Call) and (function := self.functions.get(qualified(node.func))):
            return function.result
        return super().infer(node)

    def visit_Call(self, node):
        if isinstance(node.func, ast.Name) and node.func.id == "len" and len(node.args) == 1:
            if node.keywords or self.infer(node.args[0]) not in BUFFER_ELEMENTS:
                self.error(node, "len receives a typed GPU Buffer", code="author.type")
            return "inx_buffer_length(" + self.visit(node.args[0]) + ")"
        operation = self.symbol(qualified(node.func))
        intrinsic = operation != qualified(node.func)
        effects = ((_FRAGMENT_EFFECTS[operation],) if intrinsic and operation in _FRAGMENT_EFFECTS else
                   self.functions[qualified(node.func)].effects if qualified(node.func) in self.functions else ())
        if "discard" in effects:
            self.uses_discard = True
        if self.stage not in {None, "fragment"} and effects:
            self.error(node, qualified(node.func) + " requires the fragment stage (" + ", ".join(effects) + ")",
                       code="author.stage")
        if intrinsic and operation == "vec4" and self.stage != "compute":
            # Each argument is evaluated once. Scalar lanes remain separable
            # when an auxiliary pass needs alpha but not color.
            value = super().visit_Call(node)
            return "inx_make_float4" + value[len("float4"):]
        if intrinsic and operation == "lighting.shade":
            expected = ("InxSurfaceData", "InxShadingContext", "uint")
            if node.keywords or len(node.args) != len(expected):
                self.error(node, "lighting.shade takes a SurfaceData, ShadingContext and uint model ID", code="author.type")
            for value, kind in zip(node.args, expected):
                if self.infer(value) != kind:
                    self.error(value, "Lighting argument requires " + kind, code="author.type")
            return "inx_evaluate_material<" + self.lighting_mode + ">(" + ", ".join(self.visit(value) for value in node.args) + ")"
        if intrinsic and operation in _CONSTRUCTORS:
            kind, constructor = _CONSTRUCTORS[operation]
            fields = STRUCT_FIELDS[kind]
            values = {keyword.arg: keyword.value for keyword in node.keywords}
            if kind == "InxShadingContext" and "shadow_plane_ws" not in values:
                fields = {name: field for name, field in fields.items() if name != "shadow_plane_ws"}
            if node.args or values.keys() != fields.keys() or len(values) != len(node.keywords):
                self.error(node, operation + " declares named fields: " + ", ".join(fields), code="author.type")
            for name, kind in fields.items():
                if self.infer(values[name]) != kind:
                    self.error(values[name], operation + "." + name + " requires " + kind, code="author.type")
            return constructor + "(" + ", ".join(self.visit(values[name]) for name in fields) + ")"
        if intrinsic and operation == "clip":
            if node.keywords or len(node.args) != 1:
                self.error(node, "shader.clip takes one signed clipping distance", code="author.type")
            return "clip(" + self.visit(node.args[0]) + ")"
        if operation in _ENGINE_FUNCTIONS and operation != qualified(node.func):
            symbol, _, arguments = _ENGINE_FUNCTIONS[operation]
            if node.keywords or len(node.args) != len(arguments):
                count = str(len(arguments)) if arguments else "no"
                self.error(node, "shader." + operation + " takes " + count + " arguments", code="author.type")
            for value, kind in zip(node.args, arguments):
                if self.infer(value) != kind:
                    self.error(value, "shader." + operation + " requires " + kind, code="author.type")
            if operation == "lighting.particle_pbr" and getattr(self, "particle_coverage_expr", None):
                return (
                    f"inx_particle_pbr_masked<{self.lighting_mode}, {self.particle_evaluate_color}>("
                    + ", ".join(self.visit(value) for value in node.args)
                    + f", {self.particle_coverage_expr})"
                )
            specialization = "<" + self.lighting_mode + ">" if operation in {
                "lighting._shade_ray", "lighting._shade_ray_mobile", "lighting.particle_pbr", "lighting.six_way_smoke"} else ""
            return symbol + specialization + "(" + ", ".join(self.visit(value) for value in node.args) + ")"
        if operation == "SurfaceData" and operation != qualified(node.func):
            values = {keyword.arg: keyword.value for keyword in node.keywords}
            if node.args or values.keys() - SURFACE_FIELDS.keys() or len(values) != len(node.keywords):
                self.error(node, "SurfaceData uses named surface fields", code="author.type")
            fields = (self.visit(values[name]) if name in values else default
                      for name, (_, default) in SURFACE_FIELDS.items())
            return "inx_surface_data(" + ", ".join(fields) + ")"
        if intrinsic and operation == "sample_count":
            if node.keywords or len(node.args) != 1 or self.infer(node.args[0]) not in MULTISAMPLED_TYPES:
                self.error(node, "sample_count receives a multisampled image", code="author.type")
            return "inx_image_samples(" + self.visit(node.args[0]) + ")"
        image_operations = {"sample": (2, "Sample"), "sample_level": (3, "SampleLevel"), "sample_bias": (3, "SampleBias"),
                            "sample_grad": (4, "SampleGrad"), "load": (3, "Load"), "dimensions": (2, "GetDimensions")}
        if operation in image_operations and operation != qualified(node.func):
            arity, intrinsic = image_operations[operation]
            kind = self.infer(node.args[0]) if node.args else None
            if operation == "dimensions" and kind in MULTISAMPLED_TYPES:
                arity = 1
            if node.keywords or len(node.args) != arity:
                self.error(node, f"shader.{operation} takes {arity} typed positional arguments")
            if kind not in RESOURCE_ELEMENTS:
                self.error(node, "Texture operations receive a declared GPU image")
            if (RESOURCE_ELEMENTS[kind] == "uint4" or kind in MULTISAMPLED_TYPES) and operation not in {"load", "dimensions"}:
                self.error(node, "Integer and multisampled images use shader.load with pixel coordinates", code="author.type")
            image, *arguments = (self.visit(argument) for argument in node.args)
            if operation == "dimensions":
                if kind in MULTISAMPLED_TYPES:
                    return f"inx_image_dimensions({image})"
                return f"inx_image_dimensions({image}, uint({arguments[0]}))"
            if operation == "load":
                if kind in MULTISAMPLED_TYPES:
                    return f"{image}.texture.Load(int2({arguments[0]}), int({arguments[1]}))"
                if RESOURCE_DIMENSIONS[kind] == 3:
                    return f"{image}.texture.Load(int4({arguments[0]}, {arguments[1]}))"
                return f"{image}.texture.Load(int3({arguments[0]}, {arguments[1]}))"
            return image + ".texture." + intrinsic + "(" + ", ".join([image + ".sampler", *arguments]) + ")"
        function = self.functions.get(qualified(node.func))
        if function is None:
            return super().visit_Call(node)
        return typed_function_call(self, node, function, lighting_mode=self.lighting_mode)

    def annotation(self, node):
        if isinstance(node, ast.Subscript):
            if qualified(node.value) not in {alias + ".Buffer" for alias in self.aliases}:
                self.error(node, "GPU buffer types use shader.Buffer[element]", code="author.type")
            element = self.annotation(node.slice)
            if element not in BUFFER_TYPES:
                self.error(node, "Buffer elements use 32-bit float, int, uint or their vectors", code="author.type")
            return BUFFER_TYPES[element]
        spelling = qualified(node)
        name = spelling.rsplit(".", 1)[-1]
        if spelling not in {"float", "int", "bool"} and not any(spelling.startswith(alias + ".") for alias in self.aliases):
            self.error(node, "GPU value types come from infernux.shader", code="author.type")
        if name in STRUCT_TYPES:
            return STRUCT_TYPES[name]
        return RESOURCE_TYPES[name] if name in RESOURCE_TYPES else super().annotation(node)

    def visit_Subscript(self, node):
        if self.infer(node.value) in BUFFER_ELEMENTS:
            if isinstance(node.ctx, ast.Store):
                self.error(node, "Shader Buffer inputs are read-only; update them in Compute", code="author.resource")
            if self.infer(node.slice) not in {"int", "uint"}:
                self.error(node.slice, "Buffer indices use int or uint", code="author.type")
            return "inx_buffer_load(" + self.visit(node.value) + ", uint(" + self.visit(node.slice) + "))"
        return super().visit_Subscript(node)

    def signature(self, definition, symbol, *, method=False, default_differentiable: bool = False):
        arguments = definition.args
        if (arguments.vararg or arguments.kwarg
                or arguments.kwonlyargs or arguments.defaults or arguments.posonlyargs):
            self.error(definition, "GPU helpers use a fixed typed positional signature")
        if method and definition.decorator_list:
            self.error(definition, "GPU helpers use a fixed typed positional signature")
        is_diff = _parse_lib_decorators(
            definition, self.aliases, self, default_differentiable=default_differentiable
        ) if not method else bool(default_differentiable)
        fields = arguments.args
        if method:
            if not fields or fields[0].arg != "self":
                self.error(definition, "Shader helpers are instance methods")
            fields = fields[1:]
        for field in fields:
            if field.annotation is None:
                self.error(field, "GPU helper parameters need type annotations")
        if definition.returns is None:
            self.error(definition, "GPU helpers need a return type annotation")
        signature = definition.name + "(" + ", ".join(field.arg + ": " + ast.unparse(field.annotation) for field in fields)
        signature += ") -> " + ast.unparse(definition.returns)
        ret_type = self.annotation(definition.returns)
        arg_types = tuple(self.annotation(field.annotation) for field in fields)
        if is_diff and any(t not in TYPES.values() for t in (ret_type, *arg_types)):
            self.error(definition, "Differentiable ShaderLib helpers require scalar, vector or matrix value types",
                       code="author.derivative")
        return Function(symbol, ret_type,
                        arg_types,
                        source_signature=signature, documentation=ast.get_docstring(definition) or "",
                        differentiable=is_diff)

    def emit_function(self, definition, function, *, method=False, public=False, differentiable=False):
        if function.lighting_specialization:
            self.lighting_mode = "tiled_lighting"
        fields = definition.args.args[1:] if method else definition.args.args
        self.types.update((field.arg, kind) for field, kind in zip(fields, function.arguments))
        parameters = ", ".join(kind + " " + self.bind_value(field.arg) for field, kind in zip(fields, function.arguments))
        self.declare_locals(definition.body, parameters=(field.arg for field in fields))
        self.local_declarations()
        self.block(definition.body)
        specialization = "<let tiled_lighting : bool>" if function.lighting_specialization else ""
        derivative = ["[Differentiable]"] if differentiable else []
        inline = ["[ForceInline]"] if function.result in {"float4", "InxFragmentOutput"} else []
        return [*derivative, self.source_directive(definition), *inline,
                f'{"public " if public else ""}{function.result} {definition.name}{specialization}({parameters})',
                "{", *self.lines, "}"]


class _ComputeLibraryEmitter(ShaderEmitter):
    stage = "compute"

    def annotation(self, node):
        kind = super().annotation(node)
        if kind not in TYPES.values():
            self.error(node, "Compute ShaderLibs use scalar, vector or matrix value types", code="author.type")
        return kind

    def visit_Call(self, node):
        name = qualified(node.func)
        operation = self.symbol(name)
        if (operation != name and operation not in TYPES and operation not in INTRINSICS
                and operation not in _FRAGMENT_EFFECTS):
            self.error(node, "Compute ShaderLibs receive their inputs as values; cannot use " + name,
                       code="author.stage")
        return super().visit_Call(node)


class _GraphComputeLibraryEmitter(_ComputeLibraryEmitter):
    def visit_Call(self, node):
        name = qualified(node.func)
        operation = self.symbol(name)
        if operation != name and operation in _RAY_FUNCTIONS:
            return ShaderEmitter.visit_Call(self, node)
        return super().visit_Call(node)


def declarations(source, path):
    """Separate GPU declarations without importing or executing their Python module."""
    emitter = ShaderEmitter(source, path)
    imports, body, aliases = [], [], []
    for statement in parse_gpu_module(source, path).body:
        if isinstance(statement, ast.Import):
            for alias in statement.names:
                if alias.name != "infernux.shader":
                    emitter.error(statement, "GPU files import infernux.shader and static ShaderLib declarations; use GPU value types instead of NumPy or host modules",
                                  code="author.import")
                aliases.append(alias.asname or alias.name)
        elif isinstance(statement, ast.ImportFrom):
            imports.append(statement)
        elif isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant) and isinstance(statement.value.value, str):
            pass
        elif isinstance(statement, (ast.ClassDef, ast.FunctionDef)):
            body.append(statement)
        else:
            emitter.error(statement, "GPU files contain static declarations; host statements are not executed")
    if len(aliases) != 1:
        emitter.error(ast.Constant(lineno=1, col_offset=0), "Import infernux.shader once in each GPU source")
    return aliases[0], imports, body


class LibraryGraph:
    def __init__(self, reader=None, *, compute_autodiff=None, allow_world_rays=False,
                 module_prefix="inx_library_", ray_surfaces=()):
        self.modules: dict[Path, Module] = {}
        self.ordered: list[Module] = []
        self.loading: set[Path] = set()
        self.lighting_registry: Module | None = None
        self.ray_lit: Module | None = None
        self.allow_world_rays = allow_world_rays
        self._ray_surface_reader = ray_surfaces
        self._ray_surface_catalog = None
        self.reader = reader or (lambda path: Path(path).read_text(encoding="utf-8-sig"))
        self.compute_autodiff = compute_autodiff
        self.module_prefix = module_prefix
        self._derivative_sources: list[_LibrarySource] = []

    @property
    def ray_surfaces(self):
        if self._ray_surface_catalog is None:
            source = self._ray_surface_reader
            self._ray_surface_catalog = tuple(source() if callable(source) else source)
        return self._ray_surface_catalog

    def reference(self, call, owner, *, stage, suffix):
        if (not isinstance(call, ast.Call) or owner.qualified(call.func) != owner.alias + ".ref"
                or call.keywords or len(call.args) != 1):
            owner.error(call, "GPU stages refer to one asset with shader.ref", code="author.reference")
        reference = owner.literal(call.args[0])
        if not isinstance(reference, str):
            owner.error(call, "A GPU asset reference uses a registered ID or " + suffix + " path", code="author.reference")
        if reference.endswith(suffix):
            return (Path(owner.path).parent / reference).resolve()
        from infernux.core._shader_catalog import get_shader_file_path

        try:
            catalog = _cook_catalog.get()
            resolve_id = _author_id_resolver.get()
            if catalog is not None:
                resolved = catalog.by_id.get((reference, suffix))
            elif resolve_id is not None:
                resolved = resolve_id(reference, stage)
            else:
                resolved = get_shader_file_path(reference, suffix[:-3])
        except (RuntimeError, ValueError) as error:
            owner.error(call, str(error), code="author.reference")
        if not resolved:
            owner.error(call, "GPU asset ID is not registered: " + reference, code="author.reference")
        return Path(resolved)

    def _import_base(self, module, level, owner, location, *, declaring_path=None):
        if level:
            base = Path(declaring_path or owner.path).parent
            for _ in range(level - 1):
                base = base.parent
            return base.joinpath(*(module or "").split("."))
        if module and module.startswith("infernux.shader.lib."):
            return builtin_shader_root().joinpath("lib", *module.split(".")[3:])
        owner.error(location, "ShaderLib imports use a relative path or infernux.shader.lib")

    def load_reference(self, module, level, owner, location, *, declaring_path=None):
        base = self._import_base(module, level, owner, location, declaring_path=declaring_path)
        return self.load(base.with_name(base.name + ".shaderlib.py"), owner, location)

    def imports(self, imports, owner: ShaderEmitter):
        functions, dependencies = {}, []
        for statement in imports:
            if any(item.name == "*" for item in statement.names):
                owner.error(statement, "ShaderLib imports name explicit exports")
            if statement.module:
                module = self.load_reference(statement.module, statement.level, owner, statement)
                dependencies.append(module.name)
                for alias in statement.names:
                    if alias.name not in module.functions:
                        name = statement.module.rsplit(".", 1)[-1]
                        owner.error(statement, f"ShaderLib {name!r} has no export {alias.name!r}")
                    name = alias.asname or alias.name
                    if name in functions:
                        owner.error(statement, "Duplicate imported ShaderLib name: " + name)
                    functions[name] = module.functions[alias.name]
            else:
                base = self._import_base(None, statement.level, owner, statement)
                for alias in statement.names:
                    module = self.load(base / (alias.name + ".shaderlib.py"), owner, statement)
                    dependencies.append(module.name)
                    for name, function in module.functions.items():
                        functions[(alias.asname or alias.name) + "." + name] = function
        return functions, tuple(dict.fromkeys(dependencies))

    def load(self, path, owner, location, *, source=None):
        path = path.resolve()
        if path in self.loading:
            owner.error(location, "ShaderLib import cycle reaches " + str(path))
        if path in self.modules:
            return self.modules[path]
        if source is None:
            try:
                source = self.reader(str(path))
            except FileNotFoundError:
                owner.error(location, "ShaderLib source does not exist: " + str(path))
        if source is None:
            owner.error(location, "ShaderLib source does not exist: " + str(path))
        source = source.removeprefix("\ufeff")
        alias, imports, body = declarations(source, str(path))
        numeric_only = self.compute_autodiff is not None
        graph_compute = numeric_only and self.allow_world_rays
        emitter_type = (_GraphComputeLibraryEmitter if graph_compute else
                        _ComputeLibraryEmitter if numeric_only else ShaderEmitter)
        emitter = emitter_type(source, str(path), aliases=(alias,))
        module = Module(self.module_prefix + str(len(self.modules)), str(path), "", {})
        self.modules[path] = module
        self.loading.add(path)
        functions, dependencies = self.imports(imports, emitter)
        expanded_body: list[tuple[ast.FunctionDef, bool]] = []
        for item in body:
            if isinstance(item, ast.ClassDef):
                cls_diff = _parse_lib_decorators(item, (alias,), emitter, default_differentiable=False)
                if item.bases or item.keywords:
                    emitter.error(item, "ShaderLib classes do not inherit from bases")
                for member in item.body:
                    if isinstance(member, ast.Expr) and isinstance(member.value, ast.Constant) and isinstance(member.value.value, str):
                        continue
                    if not isinstance(member, ast.FunctionDef):
                        emitter.error(member, "ShaderLib exports typed functions")
                    expanded_body.append((member, cls_diff))
            elif isinstance(item, ast.FunctionDef):
                expanded_body.append((item, False))
            else:
                emitter.error(item, "ShaderLib exports typed functions")
        fn_defs = [fn_def for fn_def, _ in expanded_body]
        lighting = uses_surface_lighting(fn_defs, alias, functions)
        for definition, cls_diff in expanded_body:
            if definition.name in functions:
                emitter.error(definition, "Duplicate ShaderLib function: " + definition.name)
            function = replace(
                emitter.signature(definition, module.name + "::" + definition.name, default_differentiable=cls_diff),
                lighting_specialization=lighting,
            )
            module.functions[definition.name] = functions[definition.name] = function
        functions = function_effects(fn_defs, functions, emitter)
        for definition, _ in expanded_body:
            fn_obj = functions[definition.name]
            if fn_obj.differentiable and (fn_obj.effects or fn_obj.lighting_specialization):
                emitter.error(
                    definition,
                    "Differentiable ShaderLib helpers must be pure value functions without fragment or scene effects",
                    code="author.derivative",
                )
        module.functions = {definition.name: functions[definition.name] for definition in fn_defs}
        code = ["import inx_geometry;"] if numeric_only else ["import " + RESOURCE_MODULE[0] + ";", "import inx_geometry;"]
        if not numeric_only or graph_compute:
            code.extend(engine_imports(fn_defs, alias, graph=self, owner=emitter))
        if graph_compute and self.ray_lit is not None:
            code.insert(0, "import " + RESOURCE_MODULE[0] + ";")
        code.extend("import " + name + ";" for name in dependencies)
        code.append("namespace " + module.name + " {")
        library = _LibrarySource(module, source, alias, fn_defs, functions, code)
        if self.compute_autodiff not in {None, "none"}:
            self._derivative_sources.append(library)
        else:
            has_explicit_diff = any(f.differentiable for f in module.functions.values())
            if has_explicit_diff:
                explicit_roots = [f for f in module.functions.values() if f.differentiable]
                # Propagate [Differentiable] across local helper call closure in this module
                local_calls = {
                    module.functions[d.name].symbol: tuple(
                        functions[n].symbol for n in _function_calls(d) if n in functions
                    )
                    for d in fn_defs
                }
                diff_syms = set()
                stack = [f.symbol for f in explicit_roots]
                while stack:
                    sym = stack.pop()
                    if sym not in diff_syms:
                        diff_syms.add(sym)
                        stack.extend(local_calls.get(sym, ()))
                library.emit(emitter_type, differentiable=diff_syms)
            else:
                library.emit(emitter_type)
        self.loading.remove(path)
        self.ordered.append(module)
        return module

    def scalar_function(self, module, name, owner, location):
        function = module.functions.get(name)
        if function is None:
            owner.error(location, f"ShaderLib {module.path!r} has no export {name!r}", code="author.reference")
        if function.arguments != ("float",) or function.result != "float":
            library = next(item for item in self._derivative_sources if item.module is module)
            definition = next(item for item in library.definitions if item.name == name)
            ShaderEmitter(library.text, module.path).error(
                definition, "A scalar ShaderLib export must have one float parameter and return float",
                code="author.type")
        self.prepare_derivatives((function,))
        return function

    def prepare_derivatives(self, roots):
        """Emit Slang derivatives for the resolved helper call closure."""
        calls = {}
        explicit = []
        for library in self._derivative_sources:
            for definition in library.definitions:
                fn_obj = library.module.functions[definition.name]
                symbol = fn_obj.symbol
                if fn_obj.differentiable:
                    explicit.append(symbol)
                calls[symbol] = tuple(library.functions[name].symbol for name in _function_calls(definition)
                                      if name in library.functions)
        pending = [function.symbol for function in roots] + explicit
        differentiable = set()
        while pending:
            symbol = pending.pop()
            if symbol not in differentiable:
                differentiable.add(symbol)
                pending.extend(calls[symbol])
        for library in self._derivative_sources:
            library.emit(_ComputeLibraryEmitter, differentiable=differentiable)
        self._derivative_sources.clear()

    def sources(self):
        builtins = () if self.compute_autodiff is not None and self.ray_lit is None else (RESOURCE_MODULE,)
        return (*builtins, *((module.name, module.path, module.source) for module in self.ordered))

    def ranges(self):
        return tuple(location for module in self.ordered for location in module.source_ranges)
