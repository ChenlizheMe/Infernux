"""Numerical WorkItem lowering through the engine's resident Slang compiler."""
from __future__ import annotations

import ast
import base64
import copy
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from types import ModuleType
from typing import Callable

import numpy as np

from .slang_ast import SlangEmitter, common_type, qualified
from .shader_library import (
    Function, LibraryGraph, builtin_shader_root, cooked_shader_library_path, project_surface_sources, typed_function_call,
)
from .value_types import SCALAR_STORAGE_TYPES
from .work_item import WorkItem, normalize_work_item
from .cache import compiler_cache_root, prune_cache_files
from .kernel_contract import WORK_ITEM_FAST_MATH
from .gpu_artifact import (_CACHE_ABI, ArtifactFormatError, CompilerArtifact, RangeContract, parameter_key, _specialization_identity,
                           _compilation_request, _decode_artifact, _encode_artifact, _validate_device_count)


@dataclass(slots=True)
class KernelCompilationPlan:
    artifact_key: str
    definition: ast.FunctionDef
    helpers: list[ast.FunctionDef]
    globals_map: dict
    domain_parameter: int
    autodiff_mode: str
    gradient_parameters: tuple[int, ...]
    work_item: WorkItem
    continuation: RangeContract
    target: str
    fast_math: bool = WORK_ITEM_FAST_MATH
    generated_source: str = ""
    lowering: object = None
    source_locations: tuple[dict, ...] = ()
    libraries: tuple[tuple[str, str, str], ...] = ()
    library_functions: dict = field(default_factory=dict)
    author_schema: str = ""


def _work_item_proof(work_item, params, *, value_calls=()):
    from infernux.compute import Buffer
    from infernux.jit_hir import TypeRef, ValueType

    names = tuple(argument.arg for argument in (*work_item.definition.args.posonlyargs, *work_item.definition.args.args))
    types = {name: TypeRef(ValueType.ARRAY if isinstance(value, Buffer) else
                           ValueType.FLOAT if isinstance(value, (float, np.floating)) else ValueType.INT)
             for name, value in zip(names, params)}
    return work_item.analyze(argument_types=types, value_calls=value_calls).continuation_plan


def _continuation_contract(work_item, params, *, autodiff_mode, gradient_parameters, proof=None):
    from infernux.compute import Buffer
    from infernux._compiler.kernel_contract import ARRAY_KINDS

    names = tuple(argument.arg for argument in (*work_item.definition.args.posonlyargs, *work_item.definition.args.args))
    proof = _work_item_proof(work_item, params) if proof is None else proof
    diagnostics = [item.format() for item in proof.diagnostics]
    if work_item.library_calls:
        diagnostics.append("ShaderLib calls require a proven operation bound for continuation")
    if autodiff_mode != "none" or gradient_parameters:
        role = "JVP" if autodiff_mode == "forward" else "VJP"
        diagnostics.append(f"local {role} parameters do not have a proven range ABI")
    inner = proof.inner_range
    if inner is not None:
        inner.validate(params[inner.begin_parameter], params[inner.end_parameter])
    if any((len(value.shape) != 1 or str(value._dtype.scalar) not in ARRAY_KINDS or value._dtype.lanes != 1)
           if isinstance(value, Buffer) else not isinstance(value, (float, np.floating, int, np.integer))
           for value in params):
        diagnostics.append("continuation requires typed POD buffers and float32/int32 scalars")
    count = len(params)
    return RangeContract(count if not diagnostics else None, count + 1 if not diagnostics else None,
        tuple(sorted(names.index(name) for name in proof.inputs if name in names)),
        tuple(sorted(names.index(name) for name in proof.outputs if name in names)),
        proof.operation_cost, tuple(diagnostics),
        tuple(sorted(names.index(name) for name in proof.fully_written_outputs)) if not diagnostics else (),
        resource_extents=proof.resource_extents if not diagnostics else (),
        gathered=proof.gathered if not diagnostics else False,
        inner_range=inner if not diagnostics else None)


def _graph_memory_contract(item, params, continuation):
    """Prove row storage separately from the unknown cost of a World query.

    ShaderLib exports accept POD values and reflected World inputs are read-only.
    An opaque pure call therefore preserves argument reads without exposing its
    result as an affine index or pretending traversal has a fixed row cost.
    """
    proof = _work_item_proof(item, params, value_calls=item.library_calls)
    if not proof.eligible:
        raise TypeError("Graph compute requires an independent row memory contract: " +
                        "; ".join(diagnostic.format() for diagnostic in proof.diagnostics))
    names = tuple(argument.arg for argument in (*item.definition.args.posonlyargs, *item.definition.args.args))
    return replace(continuation,
                   input_parameters=tuple(sorted(names.index(name) for name in proof.inputs if name in names)),
                   output_parameters=tuple(sorted(names.index(name) for name in proof.outputs if name in names)),
                   fully_written_output_parameters=tuple(sorted(names.index(name) for name in proof.fully_written_outputs)),
                   resource_extents=proof.resource_extents, gathered=proof.gathered, inner_range=proof.inner_range)


_SOURCE_DIRECTIVE = re.compile(r'^(#line [0-9]+ )("(?:[^"\\\r\n]|\\.)*")$', re.MULTILINE)


def _kernel_source_identity(plan):
    from infernux import __file__ as package_init
    from infernux.engine.project_context import get_project_root

    root = get_project_root()
    shader_root = builtin_shader_root().resolve()
    package = Path(package_init).resolve().parent
    project = Path(root) if root else None

    def logical_path(path):
        source = Path(path)
        if source.is_relative_to(shader_root):
            return "infernux/resources/shaders/" + source.relative_to(shader_root).as_posix()
        if source.is_relative_to(package):
            return "infernux/" + source.relative_to(package).as_posix()
        if project is not None and source.is_relative_to(project):
            return source.relative_to(project).as_posix()
        return source.as_posix()

    paths = {location["path"]: logical_path(location["path"]) for location in plan.source_locations}
    paths.update((path, logical_path(path)) for _, path, _ in plan.libraries)
    literals = {json.dumps(path, ensure_ascii=False): json.dumps(logical, ensure_ascii=False)
                for path, logical in paths.items() if path != logical}

    def identify(source):
        if not literals:
            return source
        return _SOURCE_DIRECTIVE.sub(lambda match: match[1] + literals.get(match[2], match[2]), source)

    plan.source_locations = tuple({**location, "path": paths[location["path"]]} for location in plan.source_locations)
    return identify(plan.generated_source), tuple((name, paths[path], identify(source))
                                                  for name, path, source in plan.libraries)


def prepare_kernel(function, params, *, target="spirv", receiver_fields=None, autodiff_mode="none", gradient_parameters=(),
                   _lowered=None, _scalar_slang=None, _scalar_slang_jvp=False):
    from infernux.compute import Buffer
    from infernux.lib import _Infernux

    gradients = _compilation_request(params, autodiff_mode, gradient_parameters)
    item = (normalize_work_item(function, len(params), receiver_fields=receiver_fields, allow_device_count=True)
            if _lowered is None else _lowered.item)
    domain = params[item.domain_parameter]
    if not isinstance(domain, Buffer) or domain.device != "gpu" or len(domain.shape) != 1:
        raise TypeError("inx.compute.index requires a one-dimensional GPU buffer")
    continuation = _continuation_contract(item, params, autodiff_mode=autodiff_mode, gradient_parameters=gradients,
                                          proof=None if _lowered is None else _lowered.continuation)
    if item.count_parameter is not None:
        _validate_device_count(params[item.count_parameter])
        if (not continuation.eligible or continuation.gathered or continuation.inner_range is not None
                or item.count_parameter in (*continuation.input_parameters, *continuation.output_parameters)):
            raise TypeError("Device-counted compute work requires independent same-row accesses and a separate count")
        reads = item.domain_parameter in continuation.input_parameters
        writes = item.domain_parameter in continuation.output_parameters
        if reads == writes or (writes and item.domain_parameter not in continuation.fully_written_output_parameters):
            raise TypeError("A counted domain must be read-only or written completely at every active row")
    plan = KernelCompilationPlan("", copy.deepcopy(item.definition), copy.deepcopy(item.helpers), dict(item.globals_map),
                                 item.domain_parameter, autodiff_mode, gradients, item, continuation, target)
    entry = _source_location(item.origin, item.definition, role="entry")
    if continuation.inner_range is not None:
        entry["function"] += "#" + continuation.inner_range.kind
    plan.source_locations = (entry, *(_source_location(item.helper_origins[helper.name], helper, role="helper")
                                     for helper in item.helpers))
    if item.library_calls:
        graph, plan.library_functions = _link_libraries(item, autodiff_mode)
        plan.libraries = graph.sources()
        if graph.ray_lit is not None:
            plan.continuation = _graph_memory_contract(item, params, continuation)
            continuation = plan.continuation
            plan.author_schema = json.dumps({"domain": "compute", "inputs": [], "parameters": [],
                                            "ray_surfaces": graph.ray_lit.manifests,
                                            "ray_surface_catalog": [guid for guid, _ in graph.ray_surfaces]})
        plan.source_locations += tuple({"role": "library", "path": module.path, "line": 1, "column": 1}
                                       for module in graph.ordered)
    if _scalar_slang is not None:
        _link_scalar_row(plan, _scalar_slang, jvp=_scalar_slang_jvp)
    plan.generated_source, plan.lowering = _source(plan, params)
    # Keep source ranges portable across the Editor and staged Player. The
    # compiler still receives the original directives for live diagnostics.
    source_identity, library_identity = _kernel_source_identity(plan)
    identity = {
        "abi": _CACHE_ABI, "compiler": _Infernux._slang_version(), "source": source_identity, "target": target,
        "declarations": plan.source_locations,
        "parameters": parameter_key(params), "continuation": asdict(continuation),
        "autodiff": autodiff_mode, "gradients": gradients, "precise": True,
    }
    if library_identity:
        identity["libraries"] = library_identity
    if plan.author_schema:
        identity["author_schema"] = plan.author_schema
    if _scalar_slang is not None:
        identity["scalar_dispatch_cost"] = 1
    if item.library_calls:
        plan.lowering.source_ranges.extend(graph.ranges())
    plan.artifact_key = hashlib.blake2b(json.dumps(identity, sort_keys=True).encode(), digest_size=16).hexdigest()
    plan.lowering.plan = None
    return plan


def _link_scalar_row(plan, definition, *, jvp):
    """Substitute a scalar call while retaining the row wrapper's buffer accesses."""
    entry_point, source, *dependencies = definition
    (assignment,) = plan.definition.body
    if not isinstance(assignment, ast.Assign):
        raise ValueError("A linked Slang scalar requires a direct row-copy wrapper")
    module = "inx_nn_scalar"
    path = "NN/SlangUnary.slang"
    symbol = "_infernux_nn_scalar"
    value = assignment.value
    function = f"{module}::{entry_point}"
    library = f'namespace {module} {{\n#line 1 "{path}"\n{source}\n}}'
    arguments = [value]
    if jvp:
        if not isinstance(value, ast.BinOp) or not isinstance(value.op, ast.Add):
            raise ValueError("A linked Slang JVP requires a two-input pointwise row wrapper")
        arguments = [value.left, value.right]
        module = "inx_nn_scalar_jvp"
        library += f'''
namespace {module} {{
#line 1 "NN/SlangUnaryJVP.slang"
public float directional(float x, float dx) {{
    let result = fwd_diff({function})(diffPair(x, dx));
    return result.d;
}}
}}
'''
        function = f"{module}::directional"
    if not all(isinstance(argument, ast.Subscript) for argument in arguments):
        raise ValueError("A linked Slang scalar requires direct buffer row inputs")
    assignment.value = ast.copy_location(ast.Call(ast.Name(symbol, ast.Load()), arguments, []), value)
    plan.library_functions[symbol] = Function(function, "float", ("float",) * len(arguments))
    modules = dependencies[0] if dependencies else ()
    plan.libraries = ((module, path, library), *modules)
    plan.source_locations += ({"role": "library", "path": path, "function": entry_point, "line": 1, "column": 1},)
    plan.source_locations += tuple({"role": "library", "path": origin, "line": 1, "column": 1}
                                   for _, origin, _ in modules)
    # The row-address contract holds before linking. Cost is determined from
    # the emitted body, including library calls and generated derivatives.
    plan.continuation = replace(plan.continuation, operation_cost=0, cost_source="authored_scalar_slang")


def _source_location(origin, definition, *, role):
    return {"function": origin.function, "path": origin.path, "role": role,
            "line": origin.line_offset + definition.lineno, "column": definition.col_offset + 1}


def _decode_slang_source(payload: bytes) -> str:
    # Match read_text() used by the Player cook when hashing the same source.
    return payload.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")


def _read_library_source(path):
    from infernux.application import Application
    from infernux.engine.platform_player_bootstrap import read_project_bytes
    from infernux.resources import resources_path

    source = Path(path)
    cooked = cooked_shader_library_path(source)
    if cooked is not None:
        return cooked.read_text(encoding="utf-8-sig")
    if Application.is_player() and not source.is_relative_to(Path(resources_path).resolve()):
        # Keep the author location in Slang diagnostics while reading the
        # payload selected by the Player asset catalog.
        root = Path(Application.data_path())
        parts = source.relative_to(root).parts if source.is_relative_to(root) else source.parts
        assets = next((index for index, part in enumerate(parts) if part.casefold() == "assets"), None)
        if assets is not None:
            return _read_slang_asset("/".join(parts[assets:]))
    return _decode_slang_source(read_project_bytes(source))


def _load_library(graph, reference, owner, location):
    from infernux.engine.project_context import get_project_root

    declaring_path = Path(reference.declaring_path)
    project_root = get_project_root()
    if project_root and not declaring_path.is_absolute():
        declaring_path = Path(project_root) / declaring_path
    return graph.load_reference(reference.module, reference.level, owner, location, declaring_path=declaring_path)


def scalar_library_definition(reference, entry_point):
    """Freeze one typed ShaderLib function for the existing scalar row ABI."""
    graph = LibraryGraph(_read_library_source, compute_autodiff="reverse")
    owner = SlangEmitter("", reference.declaring_path)
    location = ast.Constant(value=None, lineno=1, col_offset=0)
    module = _load_library(graph, reference, owner, location)
    function = graph.scalar_function(module, entry_point, owner, location)
    source = (f"import {module.name};\n[Differentiable]\n"
              f"public float {entry_point}(float value) {{ return {function.symbol}(value); }}\n")
    return source, graph.sources()


def _link_libraries(item, autodiff_mode):
    graph = LibraryGraph(_read_library_source, compute_autodiff=autodiff_mode,
                         allow_world_rays=autodiff_mode == "none",
                         ray_surfaces=project_surface_sources)
    functions = {}
    definitions = ((item.definition, item.origin),
                   *((helper, item.helper_origins[helper.name]) for helper in item.helpers))
    for definition, origin in definitions:
        owner = SlangEmitter(origin.source, origin.path)
        owner.line_offset = origin.line_offset
        for node in ast.walk(definition):
            if not isinstance(node, ast.Call):
                continue
            name = qualified(node.func)
            if name in functions or name not in item.library_calls:
                continue
            reference, export = item.library_calls[name]
            module = _load_library(graph, reference, owner, node)
            if export not in module.functions:
                owner.error(node, f"ShaderLib {reference.module!r} has no export {export!r}",
                            code="author.reference")
            functions[name] = module.functions[export]
    if autodiff_mode != "none":
        graph.prepare_derivatives(functions.values())
    return graph, functions


_SCALAR_TYPES = SCALAR_STORAGE_TYPES


def _element_type(value):
    scalar = _SCALAR_TYPES[value._dtype.scalar.name]
    return scalar if value._dtype.lanes == 1 else scalar + str(value._dtype.lanes)


@dataclass(frozen=True)
class _BufferSchema:
    itemsize: int
    rank: int
    scalar_type: str
    scalar_bytes: int


def _constant(value):
    value = value.item() if isinstance(value, np.generic) else value
    if isinstance(value, float) and not np.isfinite(value):
        bits = np.float32(value).view(np.uint32).item()
        return f"asfloat({bits}u)"
    return json.dumps(value)


class _NumericalEmitter(SlangEmitter):
    """Keep Python math's integer results in kernels and imported helpers."""
    def __init__(self, *args, math_aliases=(), math_symbols=None, library_functions=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.math_aliases = math_aliases
        self.math_symbols = dict(math_symbols or {})
        self.library_functions = {} if library_functions is None else library_functions

    def symbol(self, name):
        return self.math_symbols.get(name, super().symbol(name))

    def _integer_math_call(self, node):
        name = qualified(node.func)
        module, _, function = name.rpartition(".")
        matched = (self.math_symbols.get(name) in {"ceil", "floor", "trunc"}
                   or module in self.math_aliases and function in {"ceil", "floor", "trunc"})
        if matched and (len(node.args) != 1 or node.keywords):
            self.error(node, "Python math rounding takes one positional scalar", code="author.call")
        return matched

    def infer(self, node):
        if isinstance(node, ast.Call):
            function = self.library_functions.get(qualified(node.func))
            if function is not None:
                return function.result
            if self._integer_math_call(node):
                kind = self.infer(node.args[0])
                return kind if kind in {"int", "uint", "int64_t"} else "int"
        return super().infer(node)

    def visit_Call(self, node):
        function = self.library_functions.get(qualified(node.func))
        if function is not None:
            return typed_function_call(self, node, function)
        if self._integer_math_call(node):
            if self.infer(node.args[0]) in {"int", "uint", "int64_t"}:
                return self.visit(node.args[0])
            return "int(" + super().visit_Call(node) + ")"
        return super().visit_Call(node)

    def visit_BinOp(self, node):
        if isinstance(node.op, ast.Mod):
            return f"inx_mod({self.visit(node.left)}, {self.visit(node.right)})"
        return super().visit_BinOp(node)


class _KernelEmitter(_NumericalEmitter):
    def __init__(self, plan, params, path, source):
        module_aliases = []
        for name, value in plan.globals_map.items():
            if isinstance(value, ModuleType):
                if value.__name__ in {"math", "infernux.shader", "infernux.compute"}:
                    module_aliases.append(name)
                elif value.__name__ == "infernux":
                    module_aliases.extend((name + ".shader", name + ".compute"))
        super().__init__(source, path, aliases=("math", "shader", "inx.compute", "compute", "infernux.compute",
                                               *module_aliases),
                         math_aliases=tuple(name for name, value in plan.globals_map.items()
                                            if isinstance(value, ModuleType) and value.__name__ == "math"),
                         math_symbols={name: value.__name__ for name, value in plan.globals_map.items()
                                       if getattr(value, "__module__", None) == "math"},
                         library_functions=plan.library_functions)
        from infernux.compute import Buffer

        self.plan = plan
        self.buffers = {}
        self.accesses = {}
        self.gradient_accesses = {}
        self.argument_fields = []
        self.constants = []
        self.constant_arrays = {}
        self.constant_symbols = {}
        self.helpers = {function.name: function for function in plan.helpers}
        self.helper_sources = {}
        self.helper_return_types = {}
        names = [arg.arg for arg in (*plan.definition.args.posonlyargs, *plan.definition.args.args)]
        self.names = names
        # Reflection is positional. Keep Python arguments out of the Slang resource namespace.
        self.argument_symbols = {name: f"inx_arg_{i}" for i, name in enumerate(names)}
        for index, (name, value) in enumerate(zip(names, params)):
            symbol = self.argument_symbols[name]
            fields = []
            if isinstance(value, Buffer):
                self.buffers[name] = (index, _BufferSchema(value._dtype.itemsize, len(value.shape),
                                                         _SCALAR_TYPES[value._dtype.scalar.name], value._dtype.scalar.itemsize))
                self.types[name] = _element_type(value)
                fields.extend(("int", f"{symbol}_shape_{axis}") for axis in range(len(value.shape)))
                fields.append(("uint", symbol + "_byte_offset"))
                if index in plan.gradient_parameters:
                    fields.append(("uint", symbol + "_grad_byte_offset"))
            else:
                kind = "int" if isinstance(value, (bool, int, np.integer)) else "float"
                self.types[name] = kind
                fields.append((kind, symbol))
            self.argument_fields.extend(fields)
        if plan.continuation.eligible:
            self.argument_fields.extend([("int", "inx_range_begin"), ("int", "inx_range_end")])
        self.types[plan.work_item.index_name] = "int"
        self.bind_value(plan.work_item.index_name)
        self.atomic_buffers = {
            node.args[0].value.id
            for node in ast.walk(plan.definition)
            if isinstance(node, ast.Call) and self.symbol(qualified(node.func)) == "atomic_add"
            and node.args and isinstance(node.args[0], ast.Subscript)
            and isinstance(node.args[0].value, ast.Name)
            and node.args[0].value.id in self.buffers
        }
        for name, value in plan.globals_map.items():
            if isinstance(value, (bool, int, float, np.number)):
                kind = "bool" if isinstance(value, (bool, np.bool_)) else "int" if isinstance(value, (int, np.integer)) else "float"
                self.types[name] = kind
                symbol = self.constant_symbols[name] = self.bind_value(name)
                self.constants.append(f"static const {kind} {symbol} = {_constant(value)};")
            elif isinstance(value, (tuple, list, np.ndarray)):
                values = np.asarray(value)
                kind = "float" if values.dtype.kind == "f" else "int"
                self.types[name] = kind
                self.constant_arrays[name] = values.shape
                symbol = self.constant_symbols[name] = self.bind_value(name)
                payload = ", ".join(_constant(item) for item in values.ravel())
                self.constants.append(f"static const {kind} {symbol}[{values.size}] = {{{payload}}};")

    def infer(self, node):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            if node.value.id in self.buffers or node.value.id in self.constant_arrays:
                return self.types[node.value.id]
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "shape":
            return "int"
        if isinstance(node, ast.Call):
            name = qualified(node.func)
            if self.symbol(name) == "atomic_add":
                return self.types[self._atomic_target(node)[0]]
            if name == "len":
                return "int"
            if name in self.helpers:
                return self._helper(node)[1]
        return super().infer(node)

    def visit_Name(self, node):
        name = node.id
        if name in self.argument_symbols and name not in self.buffers:
            return "inx_args." + self.argument_symbols[name]
        return super().visit_Name(node)

    def _address(self, name, indices, *, derivative=False):
        _, value = self.buffers[name]
        symbol = self.argument_symbols[name]
        indices = indices.elts if isinstance(indices, ast.Tuple) else [indices]
        linear = "0"
        for axis, index in enumerate(indices):
            if self.infer(index) not in {"int", "uint", "int64_t"}:
                self.error(index, "GPU buffer indices must be integers")
            linear = f"(({linear}) * inx_args.{symbol}_shape_{axis} + ({self.visit(index)}))"
        field = symbol + ("_grad_byte_offset" if derivative else "_byte_offset")
        return f"(inx_args.{field} + uint({linear}) * {value.itemsize}u)"

    def visit_Subscript(self, node):
        if isinstance(node.value, ast.Name) and node.value.id in self.buffers:
            name = node.value.id
            symbol = self.argument_symbols[name]
            address = self._address(name, node.slice)
            self.accesses[name] = self.accesses.get(name, 0) | 1
            if name in self.atomic_buffers:
                return f"inx_atomic_load_{self.types[name]}({symbol}, {address})"
            return f"{symbol}.Load<{self.types[name]}>({address})"
        if isinstance(node.value, ast.Attribute) and node.value.attr == "shape" and isinstance(node.value.value, ast.Name):
            name = node.value.value.id
            axis = ast.literal_eval(node.slice)
            return f"inx_args.{self.argument_symbols[name]}_shape_{axis}"
        return super().visit_Subscript(node)

    def assign(self, target, value):
        if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Subscript):
            element = target.value
            if isinstance(element.value, ast.Name) and element.value.id in self.buffers:
                name = element.value.id
                schema = self.buffers[name][1]
                address = self._address(name, element.slice)
                self.accesses[name] = self.accesses.get(name, 0) | 2
                self.line(f"{self.argument_symbols[name]}.Store<{schema.scalar_type}>({address} + uint({self.visit(target.slice)}) * {schema.scalar_bytes}u, {schema.scalar_type}({value}));")
                return
        if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id in self.buffers:
            name = target.value.id
            symbol = self.argument_symbols[name]
            address = self._address(name, target.slice)
            self.accesses[name] = self.accesses.get(name, 0) | 2
            if name in self.atomic_buffers:
                self.line(f"inx_atomic_store_{self.types[name]}({symbol}, {address}, {self.types[name]}({value}));")
            else:
                self.line(f"{symbol}.Store<{self.types[name]}>({address}, {self.types[name]}({value}));")
        else:
            super().assign(target, value)

    def _helper(self, call, caller=None):
        caller = self if caller is None else caller
        function = self.helpers[qualified(call.func)]
        arguments = list(call.args)
        parameters = [*function.args.posonlyargs, *function.args.args]
        defaults = dict(zip([arg.arg for arg in parameters[-len(function.args.defaults):]], function.args.defaults))
        keywords = {keyword.arg: keyword.value for keyword in call.keywords}
        keyword_names = {argument.arg for argument in function.args.args}
        supplied_names = {argument.arg for argument in parameters[:len(arguments)]}
        if keywords.keys() - keyword_names or keywords.keys() & supplied_names:
            caller.error(call, "GPU helper keywords do not match its declaration")
        arguments.extend(keywords.get(arg.arg, defaults.get(arg.arg)) for arg in parameters[len(arguments):])
        if any(argument is None for argument in arguments) or len(arguments) != len(parameters):
            caller.error(call, "GPU helper arguments do not match its declaration")
        types = tuple(caller.infer(argument) for argument in arguments)
        key = function.name, types
        if key not in self.helper_sources:
            emitter = _HelperEmitter(self, function)
            signature = list(zip(parameters, types))
            emitter.types.update({argument.arg: kind for argument, kind in signature})
            parameter_list = ", ".join(kind + " " + emitter.bind_value(arg.arg) for arg, kind in signature)
            emitter.declare_locals(function.body, parameters=(argument.arg for argument, _ in signature))
            results = [emitter.infer(node.value) for node in ast.walk(function) if isinstance(node, ast.Return)]
            emitter.local_declarations()
            emitter.block(function.body)
            if not results or any(kind is None for kind in results):
                emitter.error(function, "GPU helpers return a numeric value")
            result = results[0]
            for kind in results[1:]:
                result = common_type(result, kind)
            name = "inx_helper_" + str(len(self.helper_sources))
            attributes = ["[Differentiable]"] if self.plan.autodiff_mode != "none" else []
            self.helper_sources[key] = "\n".join([*attributes, emitter.source_directive(function),
                                                  f"{result} {name}({parameter_list}) {{", *emitter.lines, "}"])
            self.helper_return_types[key] = name, result
            self.source_ranges.extend(emitter.source_ranges)
            self.required_modules.update(emitter.required_modules)
        return (*self.helper_return_types[key], arguments)

    def _atomic_target(self, node):
        if len(node.args) != 2 or node.keywords:
            self.error(node, "atomic_add takes a buffer element and an increment")
        target = node.args[0]
        if not isinstance(target, ast.Subscript) or not isinstance(target.value, ast.Name) or target.value.id not in self.buffers:
            self.error(target, "atomic_add writes one buffer element")
        buffer = target.value.id
        if self.types[buffer] not in {"int", "uint", "float"}:
            self.error(target, "atomic_add requires a scalar int32, uint32 or float32 buffer element")
        return buffer, target.slice

    def visit_Call(self, node):
        name = qualified(node.func)
        if self.symbol(name) == "atomic_add":
            buffer, indices = self._atomic_target(node)
            address = self._address(buffer, indices)
            self.accesses[buffer] = 3
            return f"inx_atomic_add({self.argument_symbols[buffer]}, {address}, {self.types[buffer]}({self.visit(node.args[1])}))"
        if name == "len" and len(node.args) == 1 and isinstance(node.args[0], ast.Name) and node.args[0].id in self.buffers:
            return "inx_args." + self.argument_symbols[node.args[0].id] + "_shape_0"
        if name in self.helpers:
            symbol, _, arguments = self._helper(node)
            return symbol + "(" + ", ".join(self.visit(arg) for arg in arguments) + ")"
        return super().visit_Call(node)

    def declarations(self):
        fields = "\n".join("    " + kind + " " + name + ";" for kind, name in self.argument_fields)
        result = ["struct Arguments {\n" + fields + "\n};", "ConstantBuffer<Arguments> inx_args;", *self.constants]
        for name, access in self.accesses.items():
            symbol = self.argument_symbols[name]
            if name in self.atomic_buffers:
                result.append(f"RWStructuredBuffer<Atomic<uint>> {symbol};")
            else:
                prefix = "RW" if access & 2 else ""
                result.append(f"{prefix}ByteAddressBuffer {symbol};")
        for name, access in self.gradient_accesses.items():
            prefix = "RW" if access & 2 else ""
            result.append(f"{prefix}ByteAddressBuffer inx_grad_{self.argument_symbols[name]};")
        return result


class _HelperEmitter(_NumericalEmitter):
    def __init__(self, parent, function):
        origin = parent.plan.work_item.helper_origins[function.name]
        super().__init__(origin.source, origin.path, aliases=parent.aliases, types=parent.types,
                         math_aliases=parent.math_aliases, math_symbols=parent.math_symbols,
                         library_functions=parent.library_functions)
        self.line_offset = origin.line_offset
        self.parent = parent
        self.value_names.update(parent.constant_symbols)

    def infer(self, node):
        if isinstance(node, ast.Call) and qualified(node.func) in self.parent.helpers:
            return self.parent._helper(node, self)[1]
        return super().infer(node)

    def visit_Call(self, node):
        if qualified(node.func) in self.parent.helpers:
            symbol, _, arguments = self.parent._helper(node, self)
            return symbol + "(" + ", ".join(self.visit(arg) for arg in arguments) + ")"
        return super().visit_Call(node)


class _LocalEmitter(_KernelEmitter):
    """The local differentiable function receives values, not GPU resources."""
    def __init__(self, *args, selected_names=(), output_names=(), **kwargs):
        super().__init__(*args, **kwargs)
        self._selected_names = set(selected_names)
        self._output_names = set(output_names)
        self._nodiff_global_buffers = set()

    def visit_Subscript(self, node):
        if isinstance(node.value, ast.Name) and node.value.id in self.buffers:
            name = node.value.id
            is_curr_row = isinstance(node.slice, ast.Name) and node.slice.id == self.plan.work_item.index_name
            if not is_curr_row:
                if name not in self._selected_names and name not in self._output_names:
                    self._nodiff_global_buffers.add(name)
                    return super().visit_Subscript(node)
                self.error(node, "Local differentiation reads the current row", code="author.derivative")
            return "inx_local_" + self.argument_symbols[name]
        return super().visit_Subscript(node)

    def assign(self, target, value):
        if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id in self.buffers:
            if not isinstance(target.slice, ast.Name) or target.slice.id != self.plan.work_item.index_name:
                self.error(target, "Local differentiation writes the current row", code="author.derivative")
            self.line("inx_local_" + self.argument_symbols[target.value.id] + " = " + value + ";")
        else:
            base = target
            while isinstance(base, (ast.Subscript, ast.Attribute)):
                base = base.value
            if isinstance(base, ast.Name) and base.id in self.buffers:
                self.error(target, "Local differentiation writes complete buffer rows", code="author.derivative")
            super().assign(target, value)


def _local_derivative_source(plan, params, primal):
    raw_inputs = [name for name in primal.names if primal.accesses.get(name, 0) & 1]
    outputs = [name for name in primal.names if primal.accesses.get(name, 0) & 2]
    index = plan.work_item.index_name
    selected = {primal.names[position] for position in plan.gradient_parameters}
    forward = plan.autodiff_mode == "forward"
    if set(raw_inputs) & set(outputs) or not outputs:
        primal.error(plan.definition, "Local differentiation requires separate input and output buffers",
                     code="author.derivative")
    if forward:
        from infernux.jit_hir import _definite_row_writes

        if not selected.intersection(outputs):
            primal.error(plan.definition, "Local JVP requires an output tangent buffer", code="author.derivative")
        if selected.difference(raw_inputs, outputs):
            primal.error(plan.definition, "Local JVP tangent buffers require a corresponding row input or output",
                         code="author.derivative")
        complete = _definite_row_writes(plan.definition.body, index, outputs)
        if missing := sorted(set(outputs).difference(complete)):
            primal.error(plan.definition, "Local JVP requires every row to write " + ", ".join(missing),
                         code="author.derivative")
    for node in ast.walk(plan.definition):
        if isinstance(node, ast.Name) and node.id == index and isinstance(node.ctx, ast.Store):
            primal.error(node, "Local differentiation keeps the execution-domain index fixed", code="author.derivative")
    local = _LocalEmitter(plan, params, primal.path, plan.work_item.origin.source,
                          selected_names=selected, output_names=outputs)
    local.line_offset = primal.line_offset
    local.declare_locals(plan.definition.body)
    local.local_declarations()
    types = primal.types
    symbols = primal.argument_symbols
    for name in outputs:
        local.line(f"{types[name]} inx_local_{symbols[name]};")
    local.block(plan.definition.body)
    inputs = [name for name in raw_inputs if name not in local._nodiff_global_buffers]
    local.line("LocalOutputs result;")
    for name in outputs:
        local.line(f"result.{symbols[name]} = inx_local_{symbols[name]};")
    local.line("return result;")
    # The discrete row index has no differential.
    parameters = ["no_diff int " + local.value_names[index]]
    for name in inputs:
        qualifier = "" if name in selected else "no_diff "
        parameters.append(f"{qualifier}{types[name]} inx_local_{symbols[name]}")
    fields = " ".join(f"{types[name]} {symbols[name]};" for name in outputs)
    local_function = "struct LocalOutputs : IDifferentiable { " + fields + " };\n[Differentiable]\nLocalOutputs inx_primal(" + ", ".join(parameters) + ") {\n" + "\n".join(local.lines) + "\n}"
    primal.lines.clear()
    primal.accesses.clear()
    for name in local._nodiff_global_buffers:
        primal.accesses[name] = 1
    index_node = ast.Name(id=index, ctx=ast.Load())
    arguments = [primal.value_names[index]]
    for name in inputs:
        symbol = symbols[name]
        kind = types[name]
        address = primal._address(name, index_node)
        primal.accesses[name] = 1
        if name in selected:
            tangent = f"{kind}(0.0)"
            if forward:
                tangent_address = primal._address(name, index_node, derivative=True)
                tangent = f"inx_grad_{symbol}.Load<{kind}>({tangent_address})"
                primal.gradient_accesses[name] = 1
            primal.line(f"DifferentialPair<{kind}> inx_pair_{symbol} = diffPair({symbol}.Load<{kind}>({address}), {tangent});")
            arguments.append("inx_pair_" + symbol)
        else:
            arguments.append(f"{symbol}.Load<{kind}>({address})")
    if forward:
        primal.line("let inx_result = fwd_diff(inx_primal)(" + ", ".join(arguments) + ");")
        for name in outputs:
            symbol = symbols[name]
            kind = types[name]
            address = primal._address(name, index_node)
            primal.accesses[name] = 2
            primal.line(f"{symbol}.Store<{kind}>({address}, inx_result.p.{symbol});")
            if name in selected:
                tangent_address = primal._address(name, index_node, derivative=True)
                primal.gradient_accesses[name] = 2
                primal.line(f"inx_grad_{symbol}.Store<{kind}>({tangent_address}, inx_result.d.{symbol});")
    else:
        primal.line("LocalOutputs.Differential seed;")
        for name in outputs:
            symbol = symbols[name]
            kind = types[name]
            seed = f"{kind}(0.0)"
            if name in selected:
                address = primal._address(name, index_node, derivative=True)
                primal.gradient_accesses[name] = 1
                seed = f"inx_grad_{symbol}.Load<{kind}>({address})"
            primal.line(f"seed.{symbol} = {seed};")
        primal.line("bwd_diff(inx_primal)(" + ", ".join([*arguments, "seed"]) + ");")
        for name in inputs:
            if name in selected:
                symbol = symbols[name]
                kind = types[name]
                address = primal._address(name, index_node, derivative=True)
                primal.gradient_accesses[name] = 3
                primal.line(f"inx_grad_{symbol}.Store<{kind}>({address}, inx_grad_{symbol}.Load<{kind}>({address}) + inx_pair_{symbol}.d);")
    primal.required_modules.update(local.required_modules)
    primal.helper_sources.update(local.helper_sources)
    primal.source_ranges.extend(local.source_ranges)
    return local_function


_ARITHMETIC = """
int inx_mod(int a, int b) { int r = a - (a / b) * b; return r != 0 && (r < 0) != (b < 0) ? r + b : r; }
uint inx_mod(uint a, uint b) { return a % b; }
float inx_mod(float a, float b) { return a - floor(a / b) * b; }
int inx_atomic_load_int(RWStructuredBuffer<Atomic<uint>> buffer, uint address) {
    return asint(buffer[address / 4u].load());
}
uint inx_atomic_load_uint(RWStructuredBuffer<Atomic<uint>> buffer, uint address) {
    return buffer[address / 4u].load();
}
float inx_atomic_load_float(RWStructuredBuffer<Atomic<uint>> buffer, uint address) {
    return asfloat(buffer[address / 4u].load());
}
void inx_atomic_store_int(RWStructuredBuffer<Atomic<uint>> buffer, uint address, int value) {
    buffer[address / 4u].store(asuint(value));
}
void inx_atomic_store_uint(RWStructuredBuffer<Atomic<uint>> buffer, uint address, uint value) {
    buffer[address / 4u].store(value);
}
void inx_atomic_store_float(RWStructuredBuffer<Atomic<uint>> buffer, uint address, float value) {
    buffer[address / 4u].store(asuint(value));
}
int inx_atomic_add(RWStructuredBuffer<Atomic<uint>> buffer, uint address, int value) {
    return asint(buffer[address / 4u].add(asuint(value)));
}
uint inx_atomic_add(RWStructuredBuffer<Atomic<uint>> buffer, uint address, uint value) {
    return buffer[address / 4u].add(value);
}
float inx_atomic_add(RWStructuredBuffer<Atomic<uint>> buffer, uint address, float value) {
    uint original = buffer[address / 4u].load();
    for (;;) {
        uint assumed = original;
        original = buffer[address / 4u].compareExchange(assumed, asuint(asfloat(assumed) + value));
        if (original == assumed) return asfloat(assumed);
    }
}
"""


def _source(plan, params):
    origin = plan.work_item.origin
    emitter = _KernelEmitter(plan, params, origin.path, origin.source)
    emitter.line_offset = origin.line_offset
    emitter.declare_locals(plan.definition.body)
    emitter.local_declarations()
    emitter.block(plan.definition.body)
    derivative = _local_derivative_source(plan, params, emitter) if plan.autodiff_mode != "none" else ""
    index = emitter.value_names[plan.work_item.index_name]
    domain = emitter.argument_symbols[plan.work_item.domain_name]
    first = "inx_args.inx_range_begin" if plan.continuation.eligible else "0"
    last = "inx_args.inx_range_end" if plan.continuation.eligible else f"inx_args.{domain}_shape_0"
    extent = f"uint(({last}) - ({first}))"
    if plan.work_item.count_parameter is not None:
        count = emitter.names[plan.work_item.count_parameter]
        count_value = emitter.visit(ast.Subscript(ast.Name(count, ast.Load()), ast.Constant(0), ast.Load()))
        extent = f"min({extent}, {count_value})"
    entry = f'''{emitter.source_directive(plan.definition)}
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    if (tid.x >= {extent}) return;
    int {index} = int(tid.x) + ({first});
'''
    imports = dict.fromkeys("import " + function.symbol.split("::", 1)[0] + ";"
                            for function in plan.library_functions.values())
    code = "\n".join([
        *imports, *(f"import {module};" for module in sorted(emitter.required_modules)),
        *emitter.declarations(), _ARITHMETIC, *emitter.helper_sources.values(),
        derivative, entry, *emitter.lines, "}",
    ])
    return code, emitter


def _artifact(compiled, emitter, plan, params, *, resource_free=False):
    from infernux.compute import Buffer

    resources = {item["name"]: item for item in compiled["resources"]}
    arguments = resources["inx_args"]["value"]
    fields = {field["name"]: field for field in arguments["fields"]}
    layouts = []
    for index, (name, value) in enumerate(zip(emitter.names, params)):
        symbol = emitter.argument_symbols[name]
        if isinstance(value, Buffer):
            layout = {"kind": "external_buffer", "shape_offsets": [fields[f"{symbol}_shape_{axis}"]["offset"] for axis in range(len(value.shape))],
                            "byte_offset_offset": fields[symbol + "_byte_offset"]["offset"], "byte_offset_width": 4,
                            "needs_grad": index in plan.gradient_parameters}
            if index in plan.gradient_parameters:
                layout["grad_byte_offset_offset"] = fields[symbol + "_grad_byte_offset"]["offset"]
            layouts.append(layout)
        else:
            layouts.append({"kind": "int32" if emitter.types[name] == "int" else "float32", "offset": fields[symbol]["offset"]})
    if plan.continuation.eligible:
        layouts.extend({"kind": "int32", "offset": fields[name]["offset"]} for name in ("inx_range_begin", "inx_range_end"))
    bindings = [{"binding": resources["inx_args"]["binding"], "binding_type": "uniform", "resource_kind": "arguments", "access": 1}]
    for name, access in emitter.accesses.items():
        bindings.append({"binding": resources[emitter.argument_symbols[name]]["binding"], "binding_type": "storage" if access & 2 else "read_only_storage",
                         "resource_kind": "external_buffer", "argument_indices": [emitter.names.index(name)], "is_grad": False, "access": access})
    for name, access in emitter.gradient_accesses.items():
        bindings.append({"binding": resources["inx_grad_" + emitter.argument_symbols[name]]["binding"], "binding_type": "storage" if access & 2 else "read_only_storage",
                         "resource_kind": "external_buffer", "argument_indices": [emitter.names.index(name)], "is_grad": True, "access": access})
    entry = compiled["entries"][0]
    metadata = {"entry_point": entry["name"], "threads_per_group": entry["workgroup_size"][0], "buffer_bindings": bindings,
                "task_type": "range_for", "range": {"begin_source": "constant", "begin": 0, "const_begin": True,
                                                       "const_end": False, "end_source": "arguments"}}
    active = {tuple(address) for address in entry["bindings"]}
    numerical = {(0, binding["binding"]) for binding in bindings}
    if resource_free and active != numerical:
        raise TypeError("NN Slang functions must be resource-free scalar operations")
    continuation = plan.continuation
    if resource_free:
        from .slang_cost import scalar_dispatch_cost

        continuation = replace(continuation, operation_cost=scalar_dispatch_cost(
            compiled["target"], entry["code"], entry["name"]))
    if active - numerical:
        metadata["graph_metadata"] = base64.b64encode(compiled["graph_metadata"]).decode("ascii")
    if plan.work_item.count_parameter is not None:
        metadata.update(count_parameter=plan.work_item.count_parameter, workgroup_size=entry["workgroup_size"])
    locations = tuple({**location, "entry_point": entry["name"]} for location in plan.source_locations)
    return CompilerArtifact(target=compiled["target"], tasks=(entry["code"],), task_metadata=(metadata,), domain_parameter=plan.domain_parameter,
        argument_layout={"size": arguments["byte_size"], "parameters": layouts},
        # SPIR-V carries SignedZeroInfNanPreserve execution modes. WGSL uses
        # its native finite-f32 contract; it cannot promise those IEEE values.
        required_capabilities={
            "shader_int64": any(isinstance(value, Buffer) and value._dtype.scalar.name == "int64" for value in params),
            "shader_float32_preserve": compiled["target"] == "spirv",
        },
        diagnostic_locations=locations,
        continuation=continuation, fast_math=WORK_ITEM_FAST_MATH, autodiff_mode=plan.autodiff_mode,
        gradient_parameters=plan.gradient_parameters, identity=plan.artifact_key)


@dataclass(frozen=True, slots=True)
class _ArtifactRequest:
    source: str
    path: str
    target: str
    libraries: tuple
    finalize: Callable[[dict], CompilerArtifact]
    source_ranges: tuple = ()
    entry_point: str | None = None
    author_schema: str = ""
    graph_metadata: bool = False

    def _invoke(self, compiler):
        author = {"author_schema": self.author_schema} if self.author_schema else {}
        if self.graph_metadata:
            author["graph_metadata"] = True
        return compiler(self.source, self.path, "inx_kernel", libraries=self.libraries, targets=[self.target],
                        precise=True, source_ranges=self.source_ranges, entry_point=self.entry_point, **author)

    def compile(self):
        from infernux.lib import _Infernux

        return self.finalize(self._invoke(_Infernux._compile_shader_program)["targets"][0])

    def begin(self):
        from infernux.lib import _Infernux

        return self._invoke(_Infernux._begin_compile_shader_program)


@dataclass(frozen=True, slots=True)
class _CachedArtifactRequest:
    request: _ArtifactRequest
    specialization: str
    path: Path
    player: bool

    def _cache_path(self):
        if not self.player:
            return self.path
        from infernux.application import Application

        return Path(Application.persistent_data_path()) / "Cache" / "Compute" / "GPU" / self.path.name

    def load(self):
        if self.player:
            artifact = _decode_artifact(self.path, specialization=self.specialization)
            if artifact is not None:
                return artifact
        try:
            return _decode_artifact(self._cache_path(), specialization=self.specialization)
        except ArtifactFormatError:
            # Only writable cache entries can be regenerated from the frozen request.
            return None

    def store(self, artifact):
        from infernux.engine.filesystem import replace_path

        path = self._cache_path()
        root = path.parent
        payload = _encode_artifact(artifact, self.specialization)
        root.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(prefix="slang-", suffix=".tmp", dir=root)
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, "wb") as destination:
                destination.write(payload)
            replace_path(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        prune_cache_files(root, "*.inxgpu", file_limit=128, byte_limit=256 * 1024 * 1024)
        return artifact

    def compile(self):
        artifact = self.load()
        return artifact if artifact is not None else self.store(self.request.compile())

    def begin(self):
        return self.request.begin()

    def finish(self, result):
        return self.store(self.request.finalize(result["targets"][0]))


def _cache_artifact_request(request, specialization, key):
    from infernux.application import Application

    path = compiler_cache_root() / (key + ".inxgpu")
    return _CachedArtifactRequest(request, specialization, path, Application.is_player())


def _prepare_kernel_artifact(function, params, *, target="spirv", receiver_fields=None, autodiff_mode="none",
                             gradient_parameters=(), _lowered=None, _scalar_slang=None, _scalar_slang_jvp=False):
    plan = prepare_kernel(function, params, target=target, receiver_fields=receiver_fields, autodiff_mode=autodiff_mode,
                          gradient_parameters=gradient_parameters, _lowered=_lowered, _scalar_slang=_scalar_slang,
                          _scalar_slang_jvp=_scalar_slang_jvp)
    specialization = _specialization_identity(params, target=target, autodiff_mode=autodiff_mode, gradient_parameters=plan.gradient_parameters)

    def finalize(code):
        return _artifact(code, plan.lowering, plan, params, resource_free=_scalar_slang is not None)

    request = _ArtifactRequest(plan.generated_source, plan.work_item.origin.path, target,
                               plan.libraries, finalize, tuple(plan.lowering.source_ranges),
                               author_schema=plan.author_schema)
    return _cache_artifact_request(request, specialization, plan.artifact_key)


def compile_kernel(function, params, **options):
    return _prepare_kernel_artifact(function, params, **options).compile()


_SLANG_CONSTANTS_MODULE = "inx_specialization"
_SLANG_DIFF_MODULE = "infernux_diff"
_SLANG_DISPATCH_ABI = 3


def _build_infernux_diff_module(*, target: str = "spirv", hw_f32_atomic: bool = False) -> str:
    """Return the built-in ``infernux_diff`` Slang library source for ``target``."""
    hw_block = ""
    if target == "spirv" and hw_f32_atomic:
        hw_block = """
static const int INX_ENABLE_FLOAT32_ATOMIC_ADD = 1;
public void diff_atomic_add_f32(RWStructuredBuffer<float> buf, uint idx, float delta)
{
    if (delta == 0.0f) return;
    InterlockedAdd(buf[idx], delta);
}
"""
    bab_block = ""
    if target == "spirv":
        bab_block = """
public void diff_atomic_add_f32(RWByteAddressBuffer buf, uint byte_offset, float delta)
{
    if (delta == 0.0f) return;
    uint expected;
    buf.InterlockedAdd(byte_offset, 0u, expected);
    [allow_uav_condition]
    for (;;) {
        uint desired = asuint(asfloat(expected) + delta);
        uint original = 0u;
        buf.InterlockedCompareExchange(byte_offset, expected, desired, original);
        if (original == expected) break;
        expected = original;
    }
}
"""
    return (
        hw_block
        + bab_block
        + """
public void diff_atomic_add_f32(RWStructuredBuffer<Atomic<uint>> buf, uint idx, float delta)
{
    if (delta == 0.0f) return;
    uint orig = buf[idx].load();
    for (;;) {
        uint assumed = orig;
        orig = buf[idx].compareExchange(assumed, asuint(asfloat(assumed) + delta));
        if (orig == assumed) break;
    }
}

public void diff_atomic_add_f32(RWStructuredBuffer<uint> buf, uint idx, float delta)
{
    if (delta == 0.0f) return;
    uint expected = buf[idx];
    [allow_uav_condition]
    while (true) {
        uint desired = asuint(asfloat(expected) + delta);
        uint original = 0u;
        InterlockedCompareExchange(buf[idx], expected, desired, original);
        if (original == expected) break;
        expected = original;
    }
}

[Differentiable]
public float diff_lerp_2d(float v00, float v10, float v01, float v11, float2 w)
{
    float top = v00 * (1.0f - w.x) + v10 * w.x;
    float bot = v01 * (1.0f - w.x) + v11 * w.x;
    return top * (1.0f - w.y) + bot * w.y;
}

[Differentiable]
public float4 diff_lerp_2d(float4 v00, float4 v10, float4 v01, float4 v11, float2 w)
{
    float4 top = v00 * (1.0f - w.x) + v10 * w.x;
    float4 bot = v01 * (1.0f - w.x) + v11 * w.x;
    return top * (1.0f - w.y) + bot * w.y;
}

void _bilinear_coords_2d(int height, int width, float2 uv, bool align_corners,
                         out int x0, out int y0, out int x1, out int y1,
                         out float wx, out float wy, out float sx, out float sy)
{
    sx = align_corners ? float(max(width - 1, 0)) : float(width);
    sy = align_corners ? float(max(height - 1, 0)) : float(height);
    float fx = align_corners ? (uv.x * sx) : (uv.x * sx - 0.5f);
    float fy = align_corners ? (uv.y * sy) : (uv.y * sy - 0.5f);
    int ix = int(floor(fx));
    int iy = int(floor(fy));
    wx = fx - float(ix);
    wy = fy - float(iy);
    x0 = clamp(ix, 0, max(width - 1, 0));
    y0 = clamp(iy, 0, max(height - 1, 0));
    x1 = clamp(ix + 1, 0, max(width - 1, 0));
    y1 = clamp(iy + 1, 0, max(height - 1, 0));
    if (ix < 0 || ix >= width - 1) wx = (ix < 0) ? 0.0f : 0.0f;
    if (iy < 0 || iy >= height - 1) wy = (iy < 0) ? 0.0f : 0.0f;
}

public void diff_sample_bilinear_2d_uv_bwd(
    StructuredBuffer<float> img, int height, int width,
    inout DifferentialPair<float2> uv, bool align_corners, float d_out)
{
    if (height <= 0 || width <= 0) return;
    float sx = align_corners ? float(max(width - 1, 0)) : float(width);
    float sy = align_corners ? float(max(height - 1, 0)) : float(height);
    float fx = align_corners ? (uv.p.x * sx) : (uv.p.x * sx - 0.5f);
    float fy = align_corners ? (uv.p.y * sy) : (uv.p.y * sy - 0.5f);
    int ix = int(floor(fx));
    int iy = int(floor(fy));
    float wx = fx - float(ix);
    float wy = fy - float(iy);
    int x0 = clamp(ix, 0, width - 1);
    int y0 = clamp(iy, 0, height - 1);
    int x1 = clamp(ix + 1, 0, width - 1);
    int y1 = clamp(iy + 1, 0, height - 1);
    uint uw = uint(width);
    float v00 = img[uint(y0) * uw + uint(x0)];
    float v10 = img[uint(y0) * uw + uint(x1)];
    float v01 = img[uint(y1) * uw + uint(x0)];
    float v11 = img[uint(y1) * uw + uint(x1)];
    float dfx = ((v10 - v00) * (1.0f - wy) + (v11 - v01) * wy) * d_out;
    float dfy = ((v01 - v00) * (1.0f - wx) + (v11 - v10) * wx) * d_out;
    if (ix < 0 || ix >= width - 1) dfx = 0.0f;
    if (iy < 0 || iy >= height - 1) dfy = 0.0f;
    uv = diffPair(uv.p, uv.d + float2(dfx * sx, dfy * sy));
}

[BackwardDerivative(diff_sample_bilinear_2d_uv_bwd)]
public float diff_sample_bilinear_2d(
    StructuredBuffer<float> img, int height, int width, float2 uv, no_diff bool align_corners = false)
{
    if (height <= 0 || width <= 0) return 0.0f;
    float sx = align_corners ? float(max(width - 1, 0)) : float(width);
    float sy = align_corners ? float(max(height - 1, 0)) : float(height);
    float fx = align_corners ? (uv.x * sx) : (uv.x * sx - 0.5f);
    float fy = align_corners ? (uv.y * sy) : (uv.y * sy - 0.5f);
    int ix = int(floor(fx));
    int iy = int(floor(fy));
    float wx = fx - float(ix);
    float wy = fy - float(iy);
    int x0 = clamp(ix, 0, width - 1);
    int y0 = clamp(iy, 0, height - 1);
    int x1 = clamp(ix + 1, 0, width - 1);
    int y1 = clamp(iy + 1, 0, height - 1);
    uint uw = uint(width);
    float v00 = img[uint(y0) * uw + uint(x0)];
    float v10 = img[uint(y0) * uw + uint(x1)];
    float v01 = img[uint(y1) * uw + uint(x0)];
    float v11 = img[uint(y1) * uw + uint(x1)];
    return diff_lerp_2d(v00, v10, v01, v11, float2(wx, wy));
}

public void diff_sample_bilinear_2d_bwd(
    StructuredBuffer<float> img, RWStructuredBuffer<Atomic<uint>> d_img,
    int height, int width, float2 uv, float d_out, out float2 d_uv, bool align_corners = false)
{
    d_uv = float2(0.0f, 0.0f);
    if (height <= 0 || width <= 0) return;
    float sx = align_corners ? float(max(width - 1, 0)) : float(width);
    float sy = align_corners ? float(max(height - 1, 0)) : float(height);
    float fx = align_corners ? (uv.x * sx) : (uv.x * sx - 0.5f);
    float fy = align_corners ? (uv.y * sy) : (uv.y * sy - 0.5f);
    int ix = int(floor(fx));
    int iy = int(floor(fy));
    float wx = fx - float(ix);
    float wy = fy - float(iy);
    int x0 = clamp(ix, 0, width - 1);
    int y0 = clamp(iy, 0, height - 1);
    int x1 = clamp(ix + 1, 0, width - 1);
    int y1 = clamp(iy + 1, 0, height - 1);
    uint uw = uint(width);
    uint i00 = uint(y0) * uw + uint(x0);
    uint i10 = uint(y0) * uw + uint(x1);
    uint i01 = uint(y1) * uw + uint(x0);
    uint i11 = uint(y1) * uw + uint(x1);
    float v00 = img[i00];
    float v10 = img[i10];
    float v01 = img[i01];
    float v11 = img[i11];
    diff_atomic_add_f32(d_img, i00, d_out * (1.0f - wx) * (1.0f - wy));
    diff_atomic_add_f32(d_img, i10, d_out * wx * (1.0f - wy));
    diff_atomic_add_f32(d_img, i01, d_out * (1.0f - wx) * wy);
    diff_atomic_add_f32(d_img, i11, d_out * wx * wy);
    float dfx = (ix < 0 || ix >= width - 1) ? 0.0f : ((v10 - v00) * (1.0f - wy) + (v11 - v01) * wy) * d_out;
    float dfy = (iy < 0 || iy >= height - 1) ? 0.0f : ((v01 - v00) * (1.0f - wx) + (v11 - v10) * wx) * d_out;
    d_uv = float2(dfx * sx, dfy * sy);
}

public void diff_sample_bilinear_2d_bwd(
    StructuredBuffer<float> img, RWStructuredBuffer<uint> d_img,
    int height, int width, float2 uv, float d_out, out float2 d_uv, bool align_corners = false)
{
    d_uv = float2(0.0f, 0.0f);
    if (height <= 0 || width <= 0) return;
    float sx = align_corners ? float(max(width - 1, 0)) : float(width);
    float sy = align_corners ? float(max(height - 1, 0)) : float(height);
    float fx = align_corners ? (uv.x * sx) : (uv.x * sx - 0.5f);
    float fy = align_corners ? (uv.y * sy) : (uv.y * sy - 0.5f);
    int ix = int(floor(fx));
    int iy = int(floor(fy));
    float wx = fx - float(ix);
    float wy = fy - float(iy);
    int x0 = clamp(ix, 0, width - 1);
    int y0 = clamp(iy, 0, height - 1);
    int x1 = clamp(ix + 1, 0, width - 1);
    int y1 = clamp(iy + 1, 0, height - 1);
    uint uw = uint(width);
    uint i00 = uint(y0) * uw + uint(x0);
    uint i10 = uint(y0) * uw + uint(x1);
    uint i01 = uint(y1) * uw + uint(x0);
    uint i11 = uint(y1) * uw + uint(x1);
    float v00 = img[i00];
    float v10 = img[i10];
    float v01 = img[i01];
    float v11 = img[i11];
    diff_atomic_add_f32(d_img, i00, d_out * (1.0f - wx) * (1.0f - wy));
    diff_atomic_add_f32(d_img, i10, d_out * wx * (1.0f - wy));
    diff_atomic_add_f32(d_img, i01, d_out * (1.0f - wx) * wy);
    diff_atomic_add_f32(d_img, i11, d_out * wx * wy);
    float dfx = (ix < 0 || ix >= width - 1) ? 0.0f : ((v10 - v00) * (1.0f - wy) + (v11 - v01) * wy) * d_out;
    float dfy = (iy < 0 || iy >= height - 1) ? 0.0f : ((v01 - v00) * (1.0f - wx) + (v11 - v10) * wx) * d_out;
    d_uv = float2(dfx * sx, dfy * sy);
}
"""
    )


def _mask_slang_comments_and_strings(text: str) -> str:
    """Replace comments and string literals with equal-length spaces for token/brace scanning."""
    out = list(text)
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                out[i] = " "
                i += 1
        elif ch == "/" and i + 1 < n and text[i + 1] == "*":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n:
                if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                    break
                if text[i] != "\n":
                    out[i] = " "
                i += 1
        elif ch in ('"', "'"):
            quote = ch
            out[i] = " "
            i += 1
            while i < n:
                c2 = text[i]
                if c2 != "\n":
                    out[i] = " "
                i += 1
                if c2 == "\\" and i < n:
                    if text[i] != "\n":
                        out[i] = " "
                    i += 1
                    continue
                if c2 == quote:
                    break
        else:
            i += 1
    return "".join(out)


def _find_slang_entry_candidates(source_text: str, candidates: tuple[str, ...]) -> str | None:
    masked = _mask_slang_comments_and_strings(source_text)
    for cand in candidates:
        pattern = re.compile(rf"\bvoid\s+{re.escape(cand)}\s*\(")
        if pattern.search(masked):
            return cand
    return None


def _extract_slang_function_body(source_text: str, fn_name: str) -> tuple[str, str]:
    masked = _mask_slang_comments_and_strings(source_text)
    match = re.search(rf"\bvoid\s+{re.escape(fn_name)}\s*\(([^)]*)\)\s*\{{", masked)
    if match is None:
        raise ValueError(f"Cannot locate Slang entry point '{fn_name}' for automatic differentiation")
    params_raw = source_text[match.start(1) : match.end(1)]
    brace_open = match.end() - 1
    depth = 1
    pos = brace_open + 1
    n = len(masked)
    while pos < n and depth > 0:
        if masked[pos] == "{":
            depth += 1
        elif masked[pos] == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        raise ValueError(f"Unbalanced braces in Slang entry point '{fn_name}'")
    body_raw = source_text[brace_open + 1 : pos - 1]
    return params_raw, body_raw


def _rewrite_buffer_subscripts_load(body: str, buf_names: set[str]) -> str:
    """Rewrite ``buf[idx_expr]`` reads to ``__inx_load_buf(uint(idx_expr))`` handling nested brackets."""
    if not buf_names:
        return body
    ident_pat = re.compile(r"\b(" + "|".join(re.escape(n) for n in sorted(buf_names, key=len, reverse=True)) + r")\s*\[")
    out: list[str] = []
    pos = 0
    n = len(body)
    masked = _mask_slang_comments_and_strings(body)
    while pos < n:
        m = ident_pat.search(masked, pos)
        if m is None:
            out.append(body[pos:])
            break
        # Ensure not preceded by '.' (member access)
        start = m.start()
        k = start - 1
        while k >= 0 and masked[k].isspace():
            k -= 1
        if k >= 0 and masked[k] == ".":
            out.append(body[pos : m.end()])
            pos = m.end()
            continue
        bname = m.group(1)
        bracket_open = m.end() - 1
        depth = 1
        cur = bracket_open + 1
        while cur < n and depth > 0:
            if masked[cur] == "[":
                depth += 1
            elif masked[cur] == "]":
                depth -= 1
            cur += 1
        if depth != 0:
            out.append(body[pos:])
            break
        inner = _rewrite_buffer_subscripts_load(body[bracket_open + 1 : cur - 1], buf_names)
        out.append(body[pos:start])
        out.append(f"__inx_load_{bname}(uint({inner}))")
        pos = cur
    return "".join(out)


def _rewrite_output_stores(body: str, diff_outs: set[str], undiff_outs: set[str], *, forward_mode: bool) -> str:
    all_outs = diff_outs | undiff_outs
    if not all_outs:
        return body
    ident_pat = re.compile(r"\b(" + "|".join(re.escape(n) for n in sorted(all_outs, key=len, reverse=True)) + r")\s*\[")
    out: list[str] = []
    pos = 0
    n = len(body)
    masked = _mask_slang_comments_and_strings(body)
    while pos < n:
        m = ident_pat.search(masked, pos)
        if m is None:
            out.append(body[pos:])
            break
        start = m.start()
        bname = m.group(1)
        bracket_open = m.end() - 1
        depth = 1
        cur = bracket_open + 1
        while cur < n and depth > 0:
            if masked[cur] == "[":
                depth += 1
            elif masked[cur] == "]":
                depth -= 1
            cur += 1
        if depth != 0:
            out.append(body[pos:])
            break
        idx_expr = body[bracket_open + 1 : cur - 1]
        after = cur
        while after < n and masked[after].isspace():
            after += 1
        op = None
        if after + 1 < n and masked[after : after + 2] == "+=":
            op = "+="
            rhs_start = after + 2
        elif after < n and masked[after] == "=" and (after + 1 >= n or masked[after + 1] != "="):
            op = "="
            rhs_start = after + 1
        if op is None:
            out.append(body[pos:cur])
            pos = cur
            continue
        p_depth = 0
        semi = rhs_start
        while semi < n:
            ch = masked[semi]
            if ch in "([{":
                p_depth += 1
            elif ch in ")]}":
                p_depth = max(0, p_depth - 1)
            elif ch == ";" and p_depth == 0:
                break
            semi += 1
        if semi >= n:
            out.append(body[pos:])
            break
        rhs_expr = body[rhs_start:semi].strip()
        out.append(body[pos:start])
        if bname in diff_outs:
            if forward_mode:
                store_fn = f"__inx_add_store_{bname}" if op == "+=" else f"__inx_store_{bname}"
                out.append(f"{store_fn}(uint({idx_expr}), {rhs_expr});")
            else:
                out.append(f"__inx_loss_acc += __inx_dot_seed({rhs_expr}, no_diff __inx_seed_{bname}(uint({idx_expr})));")
        else:
            out.append(f"{{ let __inx_unused = ({rhs_expr}); }}")
        pos = semi + 1
    return "".join(out)


def _synthesize_slang_autodiff_source(
    source_text: str,
    entry_point: str,
    workgroup_size: list[int] | tuple[int, ...],
    fwd_layouts: list[dict],
    fwd_writes: set[int],
    gradient_parameters: tuple[int, ...],
    autodiff_mode: str,
    next_binding: int,
) -> tuple[str, str, dict[str, int]]:
    """Synthesize a ``bwd_diff`` or ``fwd_diff`` Slang compute entry wrapping ``entry_point``."""
    slang_elem = {
        "float32": ("float", 1),
        "vector2": ("float2", 2),
        "vector3": ("float3", 3),
        "vector4": ("float4", 4),
    }
    params_raw, body_raw = _extract_slang_function_body(source_text, entry_point)

    # Parse entry parameters into (no_diff param decls, arg names)
    nodiff_decls: list[str] = []
    arg_names: list[str] = []
    for chunk in params_raw.split(","):
        cleaned = chunk.split(":", 1)[0].strip()
        if not cleaned:
            continue
        tokens = cleaned.split()
        arg_name = tokens[-1]
        type_part = " ".join(tokens[:-1])
        if not type_part.startswith("no_diff "):
            type_part = "no_diff " + type_part
        nodiff_decls.append(f"{type_part} {arg_name}")
        arg_names.append(arg_name)

    diff_inputs: dict[str, tuple[int, str, int]] = {}
    diff_outputs: dict[str, tuple[int, str, int]] = {}
    undiff_outputs: set[str] = set()
    for idx, layout in enumerate(fwd_layouts):
        if layout["kind"] != "external_buffer":
            continue
        bname = layout["name"]
        dt = layout["dtype"]
        if idx in fwd_writes:
            if idx in gradient_parameters:
                if dt not in slang_elem:
                    raise TypeError(f"Slang autodiff output '{bname}' requires float/float2/float3/float4 elements")
                diff_outputs[bname] = (idx, *slang_elem[dt])
            else:
                undiff_outputs.add(bname)
        elif idx in gradient_parameters:
            if dt not in slang_elem:
                raise TypeError(f"Slang autodiff input '{bname}' requires float/float2/float3/float4 elements")
            diff_inputs[bname] = (idx, *slang_elem[dt])

    if not diff_outputs:
        raise ValueError(f"Slang autodiff on '{entry_point}' requires at least one output gradient parameter")

    forward_mode = autodiff_mode == "forward"
    grad_binding_map: dict[str, int] = {}
    extra_lines: list[str] = [
        "",
        "[Differentiable] float __inx_dot_seed(float a, no_diff float b) { return a * b; }",
        "[Differentiable] float __inx_dot_seed(float2 a, no_diff float2 b) { return a.x * b.x + a.y * b.y; }",
        "[Differentiable] float __inx_dot_seed(float3 a, no_diff float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }",
        "[Differentiable] float __inx_dot_seed(float4 a, no_diff float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }",
        "void __inx_atomic_add_word(RWStructuredBuffer<Atomic<uint>> buf, uint idx, float delta) {",
        "    if (delta == 0.0f) return;",
        "    uint orig = buf[idx].load();",
        "    for (;;) {",
        "        uint assumed = orig;",
        "        orig = buf[idx].compareExchange(assumed, asuint(asfloat(assumed) + delta));",
        "        if (orig == assumed) break;",
        "    }",
        "}",
    ]

    cur_bind = int(next_binding)
    for bname, (param_idx, stype, _) in diff_outputs.items():
        gname = f"__inx_d_{bname}"
        grad_binding_map[gname] = param_idx
        if forward_mode:
            extra_lines.append(f"[[vk::binding({cur_bind}, 0)]] RWStructuredBuffer<{stype}> {gname};")
            extra_lines.append(
                f"void __inx_store_{bname}_fwd(uint idx, DifferentialPair<{stype}> v) {{ {bname}[idx] = v.p; {gname}[idx] = v.d; }}"
            )
            extra_lines.append(
                f"[ForwardDerivative(__inx_store_{bname}_fwd)] void __inx_store_{bname}(no_diff uint idx, {stype} v) {{ {bname}[idx] = v; }}"
            )
            extra_lines.append(
                f"void __inx_add_store_{bname}_fwd(uint idx, DifferentialPair<{stype}> v) {{ {bname}[idx] += v.p; {gname}[idx] += v.d; }}"
            )
            extra_lines.append(
                f"[ForwardDerivative(__inx_add_store_{bname}_fwd)] void __inx_add_store_{bname}(no_diff uint idx, {stype} v) {{ {bname}[idx] += v; }}"
            )
        else:
            extra_lines.append(f"[[vk::binding({cur_bind}, 0)]] StructuredBuffer<{stype}> {gname};")
            extra_lines.append(f"{stype} __inx_seed_{bname}(uint idx) {{ return {gname}[idx]; }}")
        cur_bind += 1

    for bname, (param_idx, stype, lanes) in diff_inputs.items():
        gname = f"__inx_d_{bname}"
        grad_binding_map[gname] = param_idx
        if forward_mode:
            extra_lines.append(f"[[vk::binding({cur_bind}, 0)]] StructuredBuffer<{stype}> {gname};")
            extra_lines.append(
                f"DifferentialPair<{stype}> __inx_load_{bname}_fwd(uint idx) {{ return diffPair({bname}[idx], {gname}[idx]); }}"
            )
            extra_lines.append(
                f"[ForwardDerivative(__inx_load_{bname}_fwd)] {stype} __inx_load_{bname}(no_diff uint idx) {{ return {bname}[idx]; }}"
            )
        else:
            extra_lines.append(f"[[vk::binding({cur_bind}, 0)]] RWStructuredBuffer<Atomic<uint>> {gname};")
            if lanes == 1:
                extra_lines.append(
                    f"void __inx_load_{bname}_bwd(uint idx, float d) {{ __inx_atomic_add_word({gname}, idx, d); }}"
                )
            else:
                acc_stmts = " ".join(
                    f"__inx_atomic_add_word({gname}, idx * {lanes}u + {ln}u, d[{ln}]);" for ln in range(lanes)
                )
                extra_lines.append(f"void __inx_load_{bname}_bwd(uint idx, {stype} d) {{ {acc_stmts} }}")
            extra_lines.append(
                f"[BackwardDerivative(__inx_load_{bname}_bwd)] {stype} __inx_load_{bname}(no_diff uint idx) {{ return {bname}[idx]; }}"
            )
        cur_bind += 1

    rewritten = body_raw
    if not forward_mode:
        for bname in diff_outputs:
            rewritten = re.sub(rf"\b{re.escape(bname)}\s*\.\s*GetDimensions\b", f"__inx_d_{bname}.GetDimensions", rewritten)
    rewritten = _rewrite_output_stores(
        rewritten,
        set(diff_outputs),
        undiff_outputs if not forward_mode else set(),
        forward_mode=forward_mode,
    )
    rewritten = _rewrite_buffer_subscripts_load(rewritten, set(diff_inputs))

    wgx, wgy, wgz = int(workgroup_size[0]), int(workgroup_size[1]), int(workgroup_size[2])
    synth_entry = "__inx_auto_fwd_main" if forward_mode else "__inx_auto_bwd_main"
    call_args = ", ".join(arg_names)
    if forward_mode:
        extra_lines.append("[Differentiable]")
        extra_lines.append(f"void __inx_auto_primal({', '.join(nodiff_decls)}) {{")
        extra_lines.append(rewritten)
        extra_lines.append("}")
        extra_lines.append('[shader("compute")]')
        extra_lines.append(f"[numthreads({wgx}, {wgy}, {wgz})]")
        extra_lines.append(f"void {synth_entry}({params_raw}) {{")
        extra_lines.append(f"    fwd_diff(__inx_auto_primal)({call_args});")
        extra_lines.append("}")
    else:
        rewritten = re.sub(r"\breturn\s*;", "return __inx_loss_acc;", rewritten)
        extra_lines.append("[Differentiable]")
        extra_lines.append(f"float __inx_surrogate_loss({', '.join(nodiff_decls)}) {{")
        extra_lines.append("    float __inx_loss_acc = 0.0f;")
        extra_lines.append(rewritten)
        extra_lines.append("    return __inx_loss_acc;")
        extra_lines.append("}")
        extra_lines.append('[shader("compute")]')
        extra_lines.append(f"[numthreads({wgx}, {wgy}, {wgz})]")
        extra_lines.append(f"void {synth_entry}({params_raw}) {{")
        sep = ", " if call_args else ""
        extra_lines.append(f"    bwd_diff(__inx_surrogate_loss)({call_args}{sep}1.0f);")
        extra_lines.append("}")

    return source_text + "\n" + "\n".join(extra_lines) + "\n", synth_entry, grad_binding_map


def _push_constant_sizes(root_constants: dict | None) -> tuple[int, int]:
    if root_constants is None:
        return 0, 0
    pc_bytes = int(root_constants["byte_size"])
    if pc_bytes < 0 or pc_bytes > 256:
        raise ValueError(f"Slang push constants ({pc_bytes} bytes) exceed the 256-byte limit")
    fields = root_constants.get("fields", ())
    if fields:
        min_bytes = max(int(f["offset"]) + int(f["byte_size"]) for f in fields)
    else:
        min_bytes = pc_bytes
    return pc_bytes, min(pc_bytes, max(0, min_bytes))


@dataclass(frozen=True, slots=True)
class _SlangKernelSource:
    path: str
    entry_point: str
    domain: str | None
    source: str
    modules: tuple[tuple[str, str, str], ...]
    constants: tuple[tuple[str, int], ...]
    graph_inputs: tuple[str, ...]
    complete_writes: tuple[str, ...] = ()
    bwd_entry_point: str | None = None
    fwd_entry_point: str | None = None

    def _linked_modules_for(self, target: str = "spirv", *, hw_f32_atomic: bool = False):
        mods = list(self.modules)
        existing = {name for name, _, _ in mods}
        if _SLANG_DIFF_MODULE not in existing and _SLANG_DIFF_MODULE in self.source:
            mods.append((_SLANG_DIFF_MODULE, f"{_SLANG_DIFF_MODULE}.slang",
                         _build_infernux_diff_module(target=target, hw_f32_atomic=hw_f32_atomic)))
        if self.constants:
            name = _SLANG_CONSTANTS_MODULE
            text = "\n".join(f"export static const int {key} = {value};" for key, value in self.constants)
            mods.append((name, f"{name}.slang", text))
        return tuple(mods)

    @property
    def _linked_modules(self):
        return self._linked_modules_for("spirv", hw_f32_atomic=False)

    def artifact_key(self, specialization, *, hw_f32_atomic: bool = False, target: str = "spirv"):
        from infernux.lib import _Infernux

        linked = self._linked_modules_for(target, hw_f32_atomic=hw_f32_atomic)
        identity = (_CACHE_ABI, _SLANG_DISPATCH_ABI, _Infernux._slang_version(), self.path, self.entry_point, self.domain,
                    self.source, linked, specialization, True)
        if self.graph_inputs:
            identity += (self.graph_inputs,)
        if self.complete_writes:
            identity += (("complete_writes", self.complete_writes),)
        if self.bwd_entry_point or self.fwd_entry_point:
            identity += (("deriv_entries", self.bwd_entry_point, self.fwd_entry_point),)
        return hashlib.blake2b(json.dumps(identity).encode(), digest_size=16).hexdigest()

    def _request(self, target, key, *, autodiff_mode: str = "none", gradient_parameters: tuple[int, ...] = (),
                 hw_f32_atomic: bool = False):
        linked = self._linked_modules_for(target, hw_f32_atomic=hw_f32_atomic)
        if autodiff_mode == "none" and not gradient_parameters:
            def finalize(result):
                return _slang_dispatch_artifact(result, self.path, self.entry_point, self.domain, self.modules, key,
                                                self.graph_inputs, self.complete_writes, source_text=self.source)

            return _ArtifactRequest(self.source, self.path, target, linked, finalize,
                                    entry_point=self.entry_point, graph_metadata=bool(self.graph_inputs))

        # Compile/reflect forward entry first to capture primal layout and bindings
        from infernux.lib import _Infernux

        fwd_raw = _Infernux._compile_shader_program(
            self.source, self.path, "inx_kernel", libraries=linked, targets=[target],
            precise=True, entry_point=self.entry_point, graph_metadata=bool(self.graph_inputs),
        )["targets"][0]
        fwd_artifact = _slang_dispatch_artifact(
            fwd_raw, self.path, self.entry_point, self.domain, self.modules, key + "_fwd",
            self.graph_inputs, self.complete_writes, source_text=self.source,
        )
        fwd_layouts = list(fwd_artifact.argument_layout["parameters"])
        fwd_buf_layouts = [ly for ly in fwd_layouts if ly["kind"] == "external_buffer"]
        fwd_writes = set(fwd_artifact.continuation.output_parameters)
        max_group0_bind = max(
            (int(r["binding"]) for r in fwd_raw["resources"] if int(r["set"]) == 0),
            default=-1,
        )

        explicit_entry = self.bwd_entry_point if autodiff_mode == "reverse" else self.fwd_entry_point
        if explicit_entry is None:
            cands = (
                (f"{self.entry_point}_bwd", f"bwd_{self.entry_point}", "bwd_main", "backward")
                if autodiff_mode == "reverse"
                else (f"{self.entry_point}_fwd", f"fwd_{self.entry_point}", "fwd_main", "forward_diff")
            )
            cands = tuple(c for c in cands if c != self.entry_point)
            explicit_entry = _find_slang_entry_candidates(self.source, cands)

        if explicit_entry is not None:
            compile_src = self.source
            compile_entry = explicit_entry
            synth_grad_map: dict[str, int] = {}
        else:
            wg_size = fwd_raw["entries"][0]["workgroup_size"]
            compile_src, compile_entry, synth_grad_map = _synthesize_slang_autodiff_source(
                self.source,
                self.entry_point,
                wg_size,
                fwd_buf_layouts,
                fwd_writes,
                gradient_parameters,
                autodiff_mode,
                max_group0_bind + 1,
            )

        def finalize_deriv(result):
            return _slang_deriv_dispatch_artifact(
                result,
                self.path,
                self.entry_point,
                compile_entry,
                self.modules,
                key,
                fwd_artifact,
                gradient_parameters,
                autodiff_mode,
                synth_grad_map=synth_grad_map,
                source_text=compile_src,
            )

        return _ArtifactRequest(compile_src, self.path, target, linked, finalize_deriv,
                                entry_point=compile_entry, graph_metadata=bool(self.graph_inputs))

    def compile(self, target, key, *, autodiff_mode: str = "none", gradient_parameters: tuple[int, ...] = (),
                hw_f32_atomic: bool = False):
        return self._request(
            target, key, autodiff_mode=autodiff_mode, gradient_parameters=gradient_parameters,
            hw_f32_atomic=hw_f32_atomic,
        ).compile()


def _read_slang_kernel_source(path, entry_point, domain, libraries, constants, graph_inputs, *, read_source,
                              inline_source=None, complete_writes=(), bwd_entry_point=None, fwd_entry_point=None):
    if constants and any(name == _SLANG_CONSTANTS_MODULE for name, _ in libraries):
        raise ValueError(f"Slang library name '{_SLANG_CONSTANTS_MODULE}' is used for link constants")
    modules = read_slang_libraries(libraries, read_source=read_source)
    text = inline_source if inline_source is not None else read_source(path)
    return _SlangKernelSource(path, entry_point, domain, text, modules, constants, graph_inputs,
                              tuple(complete_writes), bwd_entry_point=bwd_entry_point, fwd_entry_point=fwd_entry_point)


def _read_slang_asset(asset):
    from infernux.engine.platform_player_bootstrap import read_project_bytes
    from infernux.engine.project_context import resolve_asset_path

    # Application.asset_path materializes files for external readers. Slang
    # inputs already have a VFS-aware reader, including linked libraries.
    path = resolve_asset_path(asset)
    if not path:
        raise FileNotFoundError(f"Project asset is not available at runtime: {asset}")
    return _decode_slang_source(read_project_bytes(path))


def read_slang_libraries(libraries, *, read_source=_read_slang_asset):
    return tuple((name, asset, read_source(asset)) for name, asset in libraries)


def _prepare_slang_artifact(path, entry_point, domain, libraries, constants, graph_inputs, params, *, target,
                            inline_source=None, complete_writes=(), autodiff_mode="none", gradient_parameters=(),
                            bwd_entry_point=None, fwd_entry_point=None, hw_f32_atomic=False):
    grad_indices = _compilation_request(params, autodiff_mode, gradient_parameters)
    source = _read_slang_kernel_source(path, entry_point, domain, libraries, constants, graph_inputs,
                                       read_source=_read_slang_asset, inline_source=inline_source,
                                       complete_writes=complete_writes, bwd_entry_point=bwd_entry_point,
                                       fwd_entry_point=fwd_entry_point)
    specialization = _specialization_identity(
        params, target=target, autodiff_mode=autodiff_mode, gradient_parameters=grad_indices,
    )
    key = source.artifact_key(specialization, hw_f32_atomic=bool(hw_f32_atomic), target=target)
    request = source._request(
        target, key, autodiff_mode=autodiff_mode, gradient_parameters=grad_indices,
        hw_f32_atomic=bool(hw_f32_atomic),
    )
    return _cache_artifact_request(request, specialization, key)


def compile_slang_kernel(path, entry_point, domain, libraries, constants, graph_inputs, params, *, target,
                         inline_source=None, complete_writes=(), autodiff_mode="none", gradient_parameters=(),
                         bwd_entry_point=None, fwd_entry_point=None, hw_f32_atomic=False):
    return _prepare_slang_artifact(
        path, entry_point, domain, libraries, constants, graph_inputs, params,
        target=target, inline_source=inline_source, complete_writes=complete_writes,
        autodiff_mode=autodiff_mode, gradient_parameters=gradient_parameters,
        bwd_entry_point=bwd_entry_point, fwd_entry_point=fwd_entry_point,
        hw_f32_atomic=hw_f32_atomic,
    ).compile()


_SLANG_STRUCTURED_DTYPES = {
    (0, 2, 1): "int32",
    (0, 3, 1): "uint32",
    (0, 7, 1): "float32",
    (1, 2, 2): "int32",
    (1, 2, 3): "int3",
    (1, 2, 4): "int32",
    (1, 3, 2): "uint32",
    (1, 3, 3): "uint3",
    (1, 3, 4): "uint32",
    (1, 7, 2): "vector2",
    (1, 7, 3): "vector3",
    (1, 7, 4): "vector4",
}


def _reflect_slang_buffer_resource(resource: dict, target_name: str):
    """Validate and classify one group-0 Slang buffer binding."""
    name = resource["name"]
    rtype = int(resource["type"])
    value = resource["value"]
    if rtype == 0:  # UniformBuffer (ConstantBuffer<T>)
        min_bytes = max(4, int(resource["min_buffer_binding_size"] or value["byte_size"]))
        return "uniform", "any", True, min_bytes
    if rtype != 1:
        return None
    # ByteAddressBuffer / RWByteAddressBuffer reflect scalar==0 and element_stride==4
    if int(value["kind"]) == 0 and int(value["scalar"]) == 0 and int(resource["element_stride"]) == 4:
        return ("read_only_storage" if resource["read_only"] else "storage"), "any", False, 4
    dtype = _SLANG_STRUCTURED_DTYPES.get((int(value["kind"]), int(value["scalar"]), int(value["columns"])))
    if dtype is None:
        return None
    stride = int(resource["element_stride"])
    packed_stride = 4 * int(value["columns"])
    if stride != packed_stride:
        raise ValueError(f"Slang binding '{name}' uses {stride}-byte elements on {target_name}; "
                         f"inx.buffer {dtype} requires {packed_stride}-byte elements")
    return ("read_only_storage" if resource["read_only"] else "storage"), dtype, False, packed_stride


def _slang_dispatch_artifact(compiled, path, entry_point, domain, modules, key, graph_inputs, complete_writes=(),
                             *, source_text=""):
    entry, = compiled["entries"]
    push_constant_bytes, push_constant_min_bytes = _push_constant_sizes(entry["root_constants"])

    resources = {(item["set"], item["binding"]): item for item in compiled["resources"]}
    bindings, layouts, writes = [], [], []
    complete_write_set = set(complete_writes)
    complete_write_indices = []
    graph_bindings = set()
    texture_domain = None
    for group, binding in sorted(entry["bindings"]):
        resource = resources[group, binding]
        name = resource["name"]
        graph_input = name in graph_inputs
        # RhiDescriptors.h defines SampledTexture = 2, StorageTexture = 3, and Sampler = 4.
        if graph_input and resource["type"] in (2, 3, 4):
            if group != 0 or resource["count"] != 1:
                raise ValueError(f"Slang graph input '{name}' requires one texture or sampler in group 0")
            graph_bindings.add(name)
            if name == domain:
                # TextureViewDimension declares Texture2D = 2 and Texture3D = 4.
                if resource["type"] == 4 or resource["dimension"] not in (2, 4):
                    raise ValueError(f"Slang graph dispatch domain '{name}' requires a 2D or 3D texture")
                texture_domain = name
            continue
        if group != 0 or resource["count"] != 1:
            raise ValueError(f"Slang binding '{name}' requires one buffer resource in group 0")
        classified = _reflect_slang_buffer_resource(resource, compiled["target"])
        if classified is None:
            raise ValueError(
                f"Slang binding '{name}' requires a float32, int32, uint32, float2, float3, float4, "
                "ByteAddressBuffer, or ConstantBuffer resource in group 0"
            )
        binding_type, dtype, is_uniform, min_bytes = classified
        read_only = binding_type in ("uniform", "read_only_storage")
        if graph_input:
            if not read_only:
                raise ValueError(f"Slang graph input '{name}' must be a read-only buffer")
            graph_bindings.add(name)
            continue
        index = len(layouts)
        is_complete_write = (not read_only) and (name in complete_write_set)
        ly = {"kind": "external_buffer", "name": name, "dtype": dtype}
        if dtype == "any":
            ly["min_bytes"] = min_bytes
            if is_uniform:
                ly["uniform"] = True
        layouts.append(ly)
        bindings.append({"binding": binding, "binding_type": binding_type,
                         "resource_kind": "external_buffer", "argument_indices": [index],
                         "is_grad": False,
                         "access": 1 if read_only else (2 if is_complete_write else 3)})
        if not read_only:
            writes.append(index)
            if is_complete_write:
                complete_write_indices.append(index)
    missing = set(graph_inputs) - graph_bindings
    if missing:
        raise ValueError(f"Slang entry '{entry_point}' does not reflect graph inputs: {', '.join(sorted(missing))}")
    domain_index = next((index for index, layout in enumerate(layouts) if layout["name"] == domain), None)
    if domain is not None and domain_index is None and texture_domain is None:
        raise ValueError(f"Slang dispatch domain '{domain}' must name a reflected buffer or graph texture "
                         f"of entry '{entry_point}'")

    # An authored dispatch can use group barriers and arbitrary storage
    # indexing. Reflect its accesses and require complete incoming contents.
    read_indices = tuple(i for i in range(len(layouts)) if i not in complete_write_indices)
    contract = RangeContract(None, None, read_indices, tuple(writes), 0,
        (f"Slang entry '{entry_point}' executes as a whole dispatch",), tuple(complete_write_indices))
    workgroup_size = entry["workgroup_size"]
    metadata = {"entry_point": entry["name"], "threads_per_group": workgroup_size[0], "workgroup_size": workgroup_size,
                "buffer_bindings": bindings, "task_type": "native_dispatch"}
    if push_constant_bytes > 0:
        metadata["push_constant_bytes"] = push_constant_bytes
        metadata["push_constant_min_bytes"] = push_constant_min_bytes
    if domain is None:
        metadata["explicit_dispatch"] = True
        layouts.extend({"kind": "int32", "name": name} for name in ("groups_x", "groups_y", "groups_z"))
    if graph_inputs:
        metadata["graph_metadata"] = base64.b64encode(compiled["graph_metadata"]).decode("ascii")
    if texture_domain is not None:
        metadata["graph_domain"] = texture_domain
    locations = ({"role": "entry", "path": path, "function": entry_point, "entry_point": entry_point, "line": 1, "column": 1},
                 *({"role": "library", "path": asset, "line": 1, "column": 1} for _, asset, _ in modules))
    is_spirv = compiled["target"] == "spirv"
    is_coop_mat = "CoopMat<" in source_text
    is_coop_vec = "CoopVec<" in source_text or "inx_neural_coopvec" in source_text
    req_caps = {
        "shader_float32_preserve": is_spirv and not (is_coop_mat or is_coop_vec),
    }
    if is_spirv and "INX_ENABLE_FLOAT32_ATOMIC_ADD" in _mask_slang_comments_and_strings(source_text):
        req_caps["shader_buffer_float32_atomic_add"] = True
    if is_spirv and is_coop_mat:
        req_caps["cooperative_matrix_fp16_acc_fp32_16x16x16"] = True
    if is_spirv and is_coop_vec:
        req_caps["cooperative_vector_fp16"] = True
    return CompilerArtifact(
        compiled["target"], (entry["code"],), (metadata,), domain_index,
        {"size": 0, "parameters": layouts}, req_caps,
        locations, contract, WORK_ITEM_FAST_MATH, identity=key,
        push_constant_bytes=push_constant_bytes,
        push_constant_min_bytes=push_constant_min_bytes,
    )


def _slang_deriv_dispatch_artifact(
    compiled,
    path: str,
    primal_entry_point: str,
    deriv_entry_point: str,
    modules,
    key: str,
    fwd_artifact: CompilerArtifact,
    gradient_parameters: tuple[int, ...],
    autodiff_mode: str,
    *,
    synth_grad_map: dict[str, int],
    source_text: str = "",
) -> CompilerArtifact:
    """Build a ``CompilerArtifact`` for a forward- or reverse-differentiated Slang compute entry."""
    entry, = compiled["entries"]
    push_constant_bytes, push_constant_min_bytes = _push_constant_sizes(entry["root_constants"])
    resources = {(item["set"], item["binding"]): item for item in compiled["resources"]}

    fwd_params = list(fwd_artifact.argument_layout["parameters"])
    fwd_bufs = [(idx, ly) for idx, ly in enumerate(fwd_params) if ly["kind"] == "external_buffer"]
    fwd_name_to_idx = {ly["name"]: idx for idx, ly in fwd_bufs}
    fwd_writes = set(fwd_artifact.continuation.output_parameters)

    # Naming aliases for explicit backward/forward entry points
    alias_to_grad_idx: dict[str, int] = dict(synth_grad_map)
    for idx in gradient_parameters:
        fname = fwd_params[idx]["name"]
        for alias in (
            f"d_{fname}",
            f"grad_{fname}",
            f"d{fname}",
            f"{fname}_grad",
            f"{fname}_bwd",
            f"{fname}_fwd",
            f"d_{fname}_u32",
            f"grad_{fname}_u32",
        ):
            alias_to_grad_idx.setdefault(alias, idx)

    if autodiff_mode == "reverse":
        unmatched_ro_grads = [idx for idx in gradient_parameters if idx in fwd_writes]
        unmatched_rw_grads = [idx for idx in gradient_parameters if idx not in fwd_writes]
    else:
        unmatched_ro_grads = [idx for idx in gradient_parameters if idx not in fwd_writes]
        unmatched_rw_grads = [idx for idx in gradient_parameters if idx in fwd_writes]

    bindings = []
    for group, binding in sorted(entry["bindings"]):
        resource = resources[group, binding]
        name = resource["name"]
        if group != 0 or resource["count"] != 1:
            raise ValueError(f"Differentiated Slang binding '{name}' requires one resource in group 0")
        classified = _reflect_slang_buffer_resource(resource, compiled["target"])
        if classified is None:
            raise ValueError(f"Differentiated Slang binding '{name}' has unsupported buffer type")
        binding_type, _dtype, _is_uniform, _min_bytes = classified
        read_only = binding_type in ("uniform", "read_only_storage")

        if name in fwd_name_to_idx:
            param_idx = fwd_name_to_idx[name]
            is_grad = False
        elif name in alias_to_grad_idx:
            param_idx = alias_to_grad_idx[name]
            is_grad = True
            if param_idx in unmatched_ro_grads:
                unmatched_ro_grads.remove(param_idx)
            if param_idx in unmatched_rw_grads:
                unmatched_rw_grads.remove(param_idx)
        else:
            pool = unmatched_ro_grads if read_only else unmatched_rw_grads
            if not pool:
                raise ValueError(
                    f"Cannot match differentiated Slang binding '{name}' in '{deriv_entry_point}' "
                    "to a primal or gradient parameter"
                )
            param_idx = pool.pop(0)
            is_grad = True

        bindings.append({
            "binding": binding,
            "binding_type": binding_type,
            "resource_kind": "external_buffer",
            "argument_indices": [param_idx],
            "is_grad": is_grad,
            "access": 1 if read_only else 3,
        })

    workgroup_size = entry["workgroup_size"]
    metadata = {
        "entry_point": entry["name"],
        "threads_per_group": workgroup_size[0],
        "workgroup_size": workgroup_size,
        "buffer_bindings": bindings,
        "task_type": "native_dispatch",
    }
    if push_constant_bytes > 0:
        metadata["push_constant_bytes"] = push_constant_bytes
        metadata["push_constant_min_bytes"] = push_constant_min_bytes
    if fwd_artifact.explicit_dispatch:
        metadata["explicit_dispatch"] = True

    locations = (
        {"role": "entry", "path": path, "function": primal_entry_point, "entry_point": entry["name"], "line": 1, "column": 1},
        *({"role": "library", "path": asset, "line": 1, "column": 1} for _, asset, _ in modules),
    )
    is_spirv = compiled["target"] == "spirv"
    req_caps = {"shader_float32_preserve": is_spirv}
    if is_spirv and "INX_ENABLE_FLOAT32_ATOMIC_ADD" in _mask_slang_comments_and_strings(source_text):
        req_caps["shader_buffer_float32_atomic_add"] = True
    contract = RangeContract(
        None,
        None,
        fwd_artifact.continuation.input_parameters,
        fwd_artifact.continuation.output_parameters,
        0,
        (f"Slang differentiated entry '{entry['name']}' executes as a whole dispatch",),
        (),
    )
    return CompilerArtifact(
        compiled["target"],
        (entry["code"],),
        (metadata,),
        fwd_artifact.domain_parameter,
        dict(fwd_artifact.argument_layout),
        req_caps,
        locations,
        contract,
        WORK_ITEM_FAST_MATH,
        autodiff_mode=autodiff_mode,
        gradient_parameters=gradient_parameters,
        identity=key,
        push_constant_bytes=push_constant_bytes,
        push_constant_min_bytes=push_constant_min_bytes,
    )

