"""Seal editor-compiled GPU kernels into source-less Player content."""

from __future__ import annotations

import ast
import __future__
import json
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
from infernux._source_kinds import is_host_python_source, source_extension

from infernux.engine.path_utils import resolved_path
from infernux.engine.project_context import get_script_module_name
from infernux._compiler.source_metadata import compute_decorator_names, embed_compute_sources
from infernux._compiler.kernel_contract import (
    WORK_ITEM_FAST_MATH,
    attribute_name,
    implicit_receiver_attribute,
    implicit_receiver_name,
    kernel_diagnostic,
    receiver_field_names,
)


class ComputeAotBuildError(RuntimeError):
    """The selected Player closure has no complete GPU kernel artifact set."""

    def __init__(self, message: str, *, missing: tuple[str, ...] = (), diagnostics=()) -> None:
        super().__init__(message)
        self.missing = missing
        self.diagnostics = tuple(diagnostics)


@dataclass(frozen=True, slots=True)
class ComputeAotResult:
    artifact_count: int
    kernel_count: int


def _gpu_buffer_descriptor(shape: tuple[int, ...], dtype):
    """Create a compiler-only GPU buffer descriptor without acquiring an RHI."""
    from infernux import compute

    value = object.__new__(compute.Buffer)
    value._dtype = compute._buffer_dtype(dtype)
    value._shape = shape
    value._device = "gpu"
    return value


def _engine_specializations():
    from infernux import compute
    from infernux.math import vector3

    domain = _gpu_buffer_descriptor((1,), np.int32)
    vector_values = _gpu_buffer_descriptor((1,), vector3)
    vertices = _gpu_buffer_descriptor((1, 25), np.float32)
    triangles = _gpu_buffer_descriptor((1, 3), np.int32)
    adjacency = _gpu_buffer_descriptor((1, 1), np.int32)
    counts = _gpu_buffer_descriptor((1,), np.int32)
    return (
        (compute._transform_anchor_points, (domain, vector_values, *([0.0] * 20))),
        (compute._transform_anchor_vectors, (domain, vector_values, *([0.0] * 14))),
        (
            compute._mesh_attribute_kernel,
            (domain, vertices, triangles, adjacency, counts, 1, 1, 1),
        ),
    )


def _builtin_work_item_specializations():
    from infernux import compute

    f32_buf = _gpu_buffer_descriptor((1,), np.float32)
    i32_buf = _gpu_buffer_descriptor((1,), np.int32)
    u32_buf = _gpu_buffer_descriptor((1,), np.uint32)
    return (
        (compute._gpu_fill_scalar, (f32_buf, 0.0)),
        (compute._gpu_fill_scalar, (i32_buf, 0)),
        (compute._gpu_fill_scalar, (u32_buf, 0)),
    )


def _builtin_slang_spec(name, source, domain, params, writes):
    descriptors = tuple(value if isinstance(value, (int, float)) else _gpu_buffer_descriptor((1,), value)
                        for value in params)
    return (f"infernux/nn/slang/{name}.slang", "main", domain, (), descriptors, writes, source)


def _inline_kernel_spec(kernel, params):
    path, entry, domain, _, constants, _ = kernel._slang_source
    options = kernel._inline_slang_options
    return (path, entry, domain, constants, params, tuple(options["complete_writes"]), options["inline_source"])


def _collect_builtin_slang_specs(*, include_backward: bool = True):
    """Collect NN, codec, scan/sort, and physics inline Slang AOT specializations."""
    from infernux import compute
    from infernux.nn import _gpu_ops, _gpu_tensor_kernels

    f32_buf = _gpu_buffer_descriptor((1,), np.float32)
    u32_buf = _gpu_buffer_descriptor((1,), np.uint32)
    i32_buf = _gpu_buffer_descriptor((1,), np.int32)

    specs = [
        _builtin_slang_spec(*item)
        for item in _gpu_ops.iter_nn_aot_slang_specs(include_backward=include_backward)
    ]

    # Built-in compute.py prefix_sum and radix_sort_pairs Slang kernels
    for slang_t, t_buf in (("float", np.float32), ("int", np.int32), ("uint", np.uint32)):
        specs.append(_builtin_slang_spec(
            f"inx_block_scan_{slang_t}",
            f"typealias T = {slang_t};\n" + compute._SLANG_BLOCK_SCAN,
            None,
            (t_buf, np.int32, t_buf, t_buf, 1, 1, 1),
            ("dst", "block_sums"),
        ))
        specs.append(_builtin_slang_spec(
            f"inx_block_add_{slang_t}",
            f"typealias T = {slang_t};\n" + compute._SLANG_BLOCK_ADD,
            None,
            (t_buf, np.int32, t_buf, 1, 1, 1),
            (),
        ))

    specs.append(_builtin_slang_spec(
        "inx_radix_key_prep",
        compute._SLANG_RADIX_KEY_PREP,
        None,
        (np.uint32, np.int32, np.uint32, 1, 1, 1),
        ("dst",),
    ))
    specs.append(_builtin_slang_spec(
        "inx_radix_hist",
        compute._SLANG_RADIX_HIST,
        None,
        (np.uint32, np.int32, np.uint32, 1, 1, 1),
        ("hist",),
    ))
    specs.append(_builtin_slang_spec(
        "inx_radix_scatter",
        compute._SLANG_RADIX_SCATTER,
        None,
        (np.uint32, np.uint32, np.uint32, np.int32, np.uint32, np.uint32, 1, 1, 1),
        ("keys_out", "vals_out"),
    ))

    # Built-in _gpu_tensor_kernels.py strided, dtype codec, quantization, and complex kernels
    codec_factories = (
        (_gpu_tensor_kernels._get_strided_kernel, (u32_buf, u32_buf, 1, 1, 1)),
        (_gpu_tensor_kernels._get_strided_kernel_large, (u32_buf, i32_buf, u32_buf, 1, 1, 1)),
        (_gpu_tensor_kernels._get_decode_to_f32_kernel, (u32_buf, f32_buf, 1, 1, 1)),
        (_gpu_tensor_kernels._get_encode_from_f32_kernel, (f32_buf, u32_buf, 1, 1, 1)),
        (_gpu_tensor_kernels._get_int_exact_cast_kernel, (u32_buf, u32_buf, 1, 1, 1)),
        (_gpu_tensor_kernels._get_quant_scale_apply_kernel, (f32_buf, f32_buf, f32_buf, f32_buf, 1, 1, 1)),
        (_gpu_tensor_kernels._get_asym_params_kernel, (f32_buf, f32_buf, f32_buf, f32_buf, 1, 1, 1)),
        (_gpu_tensor_kernels._get_scale_div_kernel, (f32_buf, f32_buf, 1, 1, 1)),
        (_gpu_tensor_kernels._get_complex_kernel, (f32_buf, f32_buf, 1, 1, 1)),
    )
    specs.extend(_inline_kernel_spec(factory(), params) for factory, params in codec_factories)

    # Deduplicate by (virtual_path, entry_point, constants, param_key)
    deduped = []
    seen = set()
    from infernux._compiler.gpu_artifact import parameter_key

    for spec in specs:
        vpath, entry_point, domain, consts, params, writes, _src = spec
        sig = (vpath, entry_point, domain, consts, parameter_key(params), writes)
        if sig not in seen:
            seen.add(sig)
            deduped.append(spec)
    return tuple(deduped)


def _closure_uses_nn_or_builtin_compute(
    root: Path,
    data: Path,
    snapshots: dict[Path, str],
) -> bool:
    """Detect whether the frozen Player closure uses ``infernux.nn``, neural assets, or built-in GPU compute ops."""
    # 1. Check staged RuntimeAssetRecords.json and project/data directories for .inm / .neural assets
    catalog = data / "Library" / "RuntimeAssetRecords.json"
    if catalog.is_file():
        try:
            text = catalog.read_text(encoding="utf-8")
            if ".inm" in text or ".neural" in text:
                return True
        except OSError:
            pass
    for base_dir in (root / "Assets", data / "Assets"):
        if base_dir.is_dir():
            if any(base_dir.rglob("*.inm")) or any(base_dir.rglob("*.neural")):
                return True

    # 2. Inspect script ASTs for infernux.nn / infernux.physics / built-in GPU compute primitives
    trigger_calls = {"prefix_sum", "radix_sort_pairs", "diff_step", "differentiable_pass", "CustomOp"}
    for path, source in snapshots.items():
        try:
            tree = ast.parse(source, filename=str(path))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in ("infernux.nn", "infernux.physics") or alias.name.startswith(
                        ("infernux.nn.", "infernux.physics.")
                    ):
                        return True
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod in ("infernux.nn", "infernux.physics") or mod.startswith(
                    ("infernux.nn.", "infernux.physics.")
                ):
                    return True
                if mod in ("infernux", "infernux.compute", "infernux.rendergraph"):
                    for alias in node.names:
                        if alias.name in ("nn", "physics", "prefix_sum", "radix_sort_pairs", "differentiable_pass", "DifferentiablePass"):
                            return True
            elif isinstance(node, ast.Attribute):
                full = _attribute_name(node)
                if (
                    full in ("inx.nn", "infernux.nn", "inx.physics", "infernux.physics")
                    or full.startswith(("inx.nn.", "infernux.nn.", "inx.physics.", "infernux.physics."))
                    or node.attr in ("prefix_sum", "radix_sort_pairs", "differentiable_pass")
                ):
                    return True
            elif isinstance(node, ast.Name) and node.id in trigger_calls:
                return True
    return False


def ensure_nn_compute_artifacts(
    project_root: str | Path,
    *,
    target: str | None = None,
    include_backward: bool = True,
) -> float:
    """Compile built-in ``infernux.nn``, codec, and ``compute`` GPU kernels into the shader cache."""
    from infernux._compiler.slang import compile_kernel, compile_slang_kernel
    from infernux.engine.project_context import using_project_root

    started = time.perf_counter()
    targets = (target,) if target else ("spirv", "wgsl")
    slang_specs = _collect_builtin_slang_specs(include_backward=include_backward)
    work_item_specs = _builtin_work_item_specializations()
    try:
        with using_project_root(project_root):
            for vpath, entry_point, domain, constants_tup, params, writes, src in slang_specs:
                for tgt in targets:
                    compile_slang_kernel(
                        vpath,
                        entry_point,
                        domain,
                        (),
                        constants_tup,
                        (),
                        params,
                        target=tgt,
                        inline_source=src,
                        complete_writes=writes,
                    )
            for declaration, params in work_item_specs:
                for tgt in targets:
                    compile_kernel(declaration.function, params, target=tgt)
    except Exception as error:
        raise ComputeAotBuildError(f"NN GPU AOT prewarm failed: {error}") from error
    return (time.perf_counter() - started) * 1000.0


def ensure_engine_compute_artifacts(project_root: str | Path, *, target: str | None = None) -> float:
    """Compile every engine-owned Player compute specialization into Library."""
    from infernux._compiler.slang import compile_kernel
    from infernux.engine.project_context import using_project_root

    started = time.perf_counter()
    try:
        with using_project_root(project_root):
            for declaration, params in _engine_specializations():
                compile_kernel(declaration.function, params, **({"target": target} if target else {}))
    except Exception as error:
        raise ComputeAotBuildError(
            f"Engine GPU AOT prewarm failed: {error}"
        ) from error
    return (time.perf_counter() - started) * 1000.0


def _attribute_name(node: ast.expr) -> str:
    return attribute_name(node)


def _compute_decorator_names(tree: ast.Module) -> set[str]:
    return compute_decorator_names(tree, kinds=("kernel",))


def _kernel_source_diagnostic(
    source_path: Path,
    qualified: str,
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    reason: str,
    advice: str,
    *,
    target: str,
    line: int | None = None,
    column: int | None = None,
) -> str:
    return kernel_diagnostic(
        source_path,
        qualified,
        node,
        target=target,
        reason=reason,
        advice=advice,
        line=line,
        column=column,
    )


def _validate_class_kernel_source(
    source_path: Path,
    qualified: str,
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    target: str,
    declared_fields: frozenset[str] = frozenset(),
) -> None:
    """Reject implicit Python receivers before AOT artifact lookup.

    A class method using the conventional ``self``/``cls`` receiver is legal
    only when every receiver field is explicitly declared as an engine-owned
    scalar or ``inx.buffer``.  The runtime descriptor lowers those fields into
    the fixed GPU ABI; the AOT pass mirrors that contract from source so
    Android/Web diagnostics have the same identity and location as Editor
    compilation.  A ``@staticmethod`` declaration remains explicit and legal.
    """
    first = implicit_receiver_name(node, in_class=True)
    if first is not None:
        fields = receiver_field_names(node)
        if not fields:
            raise ComputeAotBuildError(_kernel_source_diagnostic(
                source_path,
                qualified,
                node,
                f"class-contained kernels cannot use an implicit instance receiver '{first}'",
                "put @staticmethod above @inx.compute.kernel (decorator order: @staticmethod, then @inx.compute.kernel) or move the kernel to module scope",
                target=target,
            ), missing=(qualified,))
        missing = tuple(name for name in fields if name not in declared_fields)
        if not missing:
            return
        missing_name = missing[0]
        if not declared_fields:
            access = implicit_receiver_attribute(node)
            receiver, attribute = access if access is not None else (first, node)
            raise ComputeAotBuildError(_kernel_source_diagnostic(
                source_path,
                qualified,
                node,
                f"class-contained kernels cannot access unbound receiver field '{receiver}.{getattr(attribute, 'attr', missing_name)}'",
                "pass the required scalar or inx.buffer explicitly, or declare an engine-owned receiver field",
                target=target,
                line=getattr(attribute, "lineno", None),
                column=(getattr(attribute, "col_offset", 0) + 1),
            ), missing=(qualified,))
        raise ComputeAotBuildError(_kernel_source_diagnostic(
            source_path,
            qualified,
            node,
            f"class-contained kernel receiver field '{first}.{missing_name}' is not declared as an engine-owned scalar or inx.buffer",
            "declare the field with a numeric annotation/class value, pass it explicitly, or put @staticmethod above @inx.compute.kernel",
            target=target,
        ), missing=(qualified,))
    access = implicit_receiver_attribute(node)
    if access is not None:
        receiver, attribute = access
        raise ComputeAotBuildError(_kernel_source_diagnostic(
            source_path,
            qualified,
            node,
            f"class-contained kernels cannot access unbound receiver field '{receiver}.{attribute.attr}'",
            "pass the required scalar or inx.buffer explicitly, or put @staticmethod above @inx.compute.kernel",
            target=target,
            line=attribute.lineno,
            column=attribute.col_offset + 1,
        ), missing=(qualified,))


def declared_kernel_names(
    source_paths: tuple[str | Path, ...],
    project_root: str | Path,
    *,
    target: str = "Player/AOT",
    _source_snapshots: dict[Path, str] | None = None,
) -> tuple[str, ...]:
    """Return runtime-qualified Python work items in the selected closure."""
    return _inspect_kernels(source_paths, project_root, target, _source_snapshots)[0]


def _inspect_kernels(source_paths, project_root, target, source_snapshots):
    root = Path(resolved_path(Path(project_root).expanduser()))
    names: set[str] = set()
    native_names: set[str] = set()
    for source_path in sorted(
        (Path(resolved_path(Path(path).expanduser())) for path in source_paths),
        key=lambda value: value.as_posix().casefold(),
    ):
        if not is_host_python_source(source_path):
            continue
        module_name = get_script_module_name(str(source_path), project_root=str(root))
        if not module_name:
            continue
        try:
            source = (source_snapshots[source_path] if source_snapshots is not None
                      else source_path.read_text(encoding="utf-8"))
            tree = ast.parse(source, filename=str(source_path))
        except (OSError, UnicodeError, SyntaxError) as error:
            raise ComputeAotBuildError(
                f"GPU AOT cannot inspect selected script: {source_path}: {error}"
            ) from error
        decorators = _compute_decorator_names(tree)

        class Collector(ast.NodeVisitor):
            def __init__(self) -> None:
                self.scope: list[tuple[str, bool, frozenset[str]]] = []

            def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
                if any(
                    _attribute_name(item.func if isinstance(item, ast.Call) else item)
                    in decorators
                    for item in node.decorator_list
                ):
                    qualified: list[str] = []
                    for scope_name, is_function, _ in self.scope:
                        qualified.append(scope_name)
                        if is_function:
                            qualified.append("<locals>")
                    qualified.append(node.name)
                    runtime_name = f"{module_name}.{'.'.join(qualified)}"
                    classes = [fields for _, is_function, fields in self.scope if not is_function]
                    if classes:
                        _validate_class_kernel_source(
                            source_path,
                            runtime_name,
                            node,
                            target=target,
                            declared_fields=classes[-1],
                        )
                    names.add(runtime_name)
                self.scope.append((node.name, True, frozenset()))
                self.generic_visit(node)
                self.scope.pop()

            visit_FunctionDef = _visit_function
            visit_AsyncFunctionDef = _visit_function

            def _visit_assignment(self, node):
                call = node.value
                if (not isinstance(call, ast.Call) or _attribute_name(call.func) not in decorators
                        or any(is_function for _, is_function, _ in self.scope)
                        or not {"entry_point", "domain"}.issubset(keyword.arg for keyword in call.keywords)):
                    return
                targets = [node.target] if isinstance(node, ast.AnnAssign) else node.targets
                scope = [module_name, *(name for name, _, _ in self.scope)]
                native_names.update(".".join((*scope, target.id)) for target in targets if isinstance(target, ast.Name))

            visit_Assign = _visit_assignment
            visit_AnnAssign = _visit_assignment

            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                fields: set[str] = set()
                for statement in node.body:
                    if isinstance(statement, (ast.AnnAssign, ast.Assign)):
                        targets = [statement.target] if isinstance(statement, ast.AnnAssign) else statement.targets
                        for target_node in targets:
                            if isinstance(target_node, ast.Name):
                                fields.add(target_node.id)
                    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        for item in ast.walk(statement):
                            if (
                                isinstance(item, ast.Attribute)
                                and isinstance(item.value, ast.Name)
                                and item.value.id in {"self", "cls"}
                                and isinstance(item.ctx, ast.Store)
                            ):
                                fields.add(item.attr)
                self.scope.append((node.name, False, frozenset(fields)))
                self.generic_visit(node)
                self.scope.pop()

        Collector().visit(tree)
    return tuple(sorted(names)), tuple(sorted(native_names))


def _artifact_record(path: Path):
    from infernux._compiler.gpu_artifact import _read_artifact_payload

    try:
        payload = path.read_bytes()
        header, artifact = _read_artifact_payload(payload, path=str(path))
        functions = tuple(
            str(item["function"])
            for item in artifact.diagnostic_locations
            if item.get("role", "entry") == "entry" and item.get("function")
        )
        if not functions:
            raise ValueError("missing kernel identity")
        return functions, header["specialization"], artifact, payload
    except FileNotFoundError:
        return None
    except (KeyError, OSError, TypeError, UnicodeError, ValueError, RuntimeError) as error:
        raise ComputeAotBuildError(
            f"GPU AOT artifact is unreadable: {path}: {error}"
        ) from error


def _specialization_parameters(specialization: str) -> tuple:
    """Recreate ABI descriptors, never runtime buffers or guessed scalar values."""
    result = []
    from infernux.math import vector2, vector3, vector4
    from infernux._compiler.gpu_artifact import _compilation_request

    dtypes = {
        "int": int,
        "int32": np.int32,
        "uint32": np.uint32,
        "int64": np.int64,
        "float": float,
        "float32": np.float32,
        "vector2": vector2,
        "vector3": vector3,
        "vector4": vector4,
    }
    identity = json.loads(specialization)
    if not isinstance(identity, dict) or set(identity) != {"parameters", "autodiff_mode", "gradient_parameters", "fast_math", "target"}:
        raise ValueError("invalid GPU specialization identity")
    if type(identity["fast_math"]) is not bool or identity["fast_math"] is not WORK_ITEM_FAST_MATH:
        raise ValueError("GPU specialization changed the fixed WorkItem floating-point policy")
    records = identity["parameters"]
    if not isinstance(records, list):
        raise ValueError("invalid GPU specialization")
    for record in records:
        if record == ["int32"]:
            result.append(1)
        elif record == ["float32"]:
            result.append(0.0)
        elif (isinstance(record, list) and len(record) == 3 and record[0] == "buffer"
              and type(record[2]) is int and 1 <= record[2] <= 8):
            result.append(_gpu_buffer_descriptor((1,) * record[2], dtypes.get(record[1], record[1])))
        else:
            raise ValueError(f"invalid GPU specialization parameter: {record!r}")
    params = tuple(result)
    gradients = _compilation_request(params, identity["autodiff_mode"], identity["gradient_parameters"])
    return params, {"target": identity["target"], "autodiff_mode": identity["autodiff_mode"], "gradient_parameters": gradients}


def _native_layout_matches_params(artifact, params, parameter_key_fn) -> bool:
    pkeys = parameter_key_fn(params)
    expected_params = artifact.argument_layout["parameters"]
    if len(pkeys) != len(expected_params):
        return False
    for pk, entry in zip(pkeys, expected_params):
        kind = entry["kind"]
        if kind == "external_buffer":
            if pk[0] != "buffer":
                return False
            dt = entry.get("dtype", "any")
            if dt != "any" and pk[1] != dt:
                if not (dt in ("int3", "uint3") and pk[1] in ("int32", "uint32")):
                    return False
        else:
            if pk != (kind,):
                return False
    return True


def _select_current_artifacts(
    root,
    data,
    snapshots,
    expected,
    native_names,
    *,
    shader_target,
    include_nn_builtins: bool = False,
):
    """Select only artifacts prepared from this build's current source closure.

    Candidate imports are private and never borrow the editor's published
    project modules. A same-named LKG function is not a valid build input.
    """
    from infernux import compute
    from infernux._compiler import slang as frontend
    from infernux._compiler.gpu_artifact import (
        ArtifactAbiMismatchError, _encode_artifact, _specialization_identity, parameter_key,
    )
    from infernux._compiler.work_item import _parse_function_source, capture_function_source
    from infernux.engine.candidate_import import CandidateImportTransaction
    from infernux.components._component_registration import candidate_component_registration_scope
    from infernux.engine.project_context import using_project_root

    class BuildSourceImports(CandidateImportTransaction):
        def _reuse_project_lkg(self, name):
            return None

        def _has_lkg_descendant(self, name):
            return False

    cache = root / "Library/Artifacts/Compute"
    specializations: dict[str, set[str]] = {name: set() for name in expected}
    native_specializations: dict[tuple[str, str], set[str]] = {}
    for path in sorted(cache.glob("*.inxgpu")):
        try:
            record = _artifact_record(path)
        except ComputeAotBuildError as error:
            # Historical ABIs cannot describe this build's current closure.
            # Missing contracts/corrupt current artifacts still fail strictly.
            if isinstance(error.__cause__, ArtifactAbiMismatchError):
                continue
            raise
        if record is None:
            continue
        functions, specialization, artifact, _ = record
        if artifact.native_dispatch:
            entry = next(item for item in artifact.diagnostic_locations if item["role"] == "entry")
            native_specializations.setdefault((entry["path"], entry["entry_point"]), set()).add(specialization)
        else:
            for name in set(functions).intersection(specializations):
                specializations[name].add(specialization)

    selected: dict[str, bytes] = {}
    manifest = []
    missing: set[str] = set()
    declarations = set(expected)

    def publish(name, specialization, filename, payload):
        is_new = filename not in selected
        selected[filename] = payload
        if is_new or not any(m["artifact"] == filename and m["function"] == name for m in manifest):
            manifest.append({"function": name, "specialization": specialization, "artifact": filename})

    def select(function, params, *, target="spirv", bindings=None, autodiff_mode="none", gradient_parameters=()):
        name = f"{function.__module__}.{function.__qualname__}"
        options = dict(autodiff_mode=autodiff_mode, gradient_parameters=gradient_parameters)
        warmed = frontend._prepare_kernel_artifact(function, params, target=target, receiver_fields=bindings, **options)
        record = _artifact_record(warmed.path)
        if record is None:
            return False
        functions, specialization, artifact, payload = record
        if name not in functions or specialization != warmed.specialization or artifact.identity != warmed.path.stem:
            raise ComputeAotBuildError(f"GPU AOT artifact identity disagrees with its source: {warmed.path}")
        if shader_target is None or target == shader_target:
            publish(name, specialization, warmed.path.name, payload)
            return True

        try:
            cooked = frontend._prepare_kernel_artifact(function, params, target=shader_target,
                                                       receiver_fields=bindings, **options)
            if cooked.path.name not in selected:
                # Compile from the frozen closure without evicting the editor's
                # warm files while other artifacts are still being staged.
                artifact = cooked.request.compile()
                publish(name, cooked.specialization, cooked.path.name, _encode_artifact(artifact, cooked.specialization))
        except (RuntimeError, SyntaxError, ValueError, TypeError) as error:
            raise ComputeAotBuildError(f"GPU AOT cannot prepare {name} for {shader_target}: {error}",
                                       diagnostics=getattr(error, "diagnostics", ())) from error
        return True

    def select_native(name, declaration):
        source_args = declaration._slang_source
        candidates = native_specializations.get(source_args[:2])
        if not candidates:
            return False
        target = shader_target or "spirv"
        published = set()
        extra_opts = dict(declaration._inline_slang_options or {})

        def read_source(asset):
            return (data / asset).read_text(encoding="utf-8-sig")

        try:
            source = frontend._read_slang_kernel_source(*source_args, read_source=read_source, **extra_opts)
            for specialization in sorted(candidates, key=lambda value: (json.loads(value)["target"] != target, value)):
                spec_target = json.loads(specialization)["target"]
                key = source.artifact_key(specialization, target=spec_target)
                warmed = cache / f"{key}.inxgpu"
                record = _artifact_record(warmed)
                if record is None:
                    continue
                params, request = _specialization_parameters(specialization)
                _, recorded, artifact, warmed_payload = record
                if recorded != specialization or artifact.identity != key or not artifact.native_dispatch:
                    raise ValueError(f"cached Slang artifact identity disagrees with its source: {warmed}")
                if (not _native_layout_matches_params(artifact, params, parameter_key)
                        or (artifact.domain_parameter is not None
                            and len(params[artifact.domain_parameter].shape) > 3)):
                    continue  # A failed editor binding may have compiled a cache entry before validation.

                target_specialization = _specialization_identity(
                    params,
                    target=target,
                    autodiff_mode=request["autodiff_mode"],
                    gradient_parameters=request["gradient_parameters"],
                )
                target_key = source.artifact_key(target_specialization, target=target)
                filename = f"{target_key}.inxgpu"
                if filename in published:
                    continue
                payload = selected.get(filename)
                if payload is None:
                    if request["target"] == target:
                        payload = warmed_payload
                    else:
                        target_artifact = source.compile(
                            target,
                            target_key,
                            autodiff_mode=request["autodiff_mode"],
                            gradient_parameters=request["gradient_parameters"],
                        )
                        if target_artifact.argument_layout != artifact.argument_layout:
                            raise ValueError(f"{target} bindings disagree with the prepared Slang buffer signature")
                        payload = _encode_artifact(target_artifact, target_specialization)
                publish(name, target_specialization, filename, payload)
                published.add(filename)
        except (OSError, TypeError, ValueError, RuntimeError) as error:
            raise ComputeAotBuildError(f"GPU AOT cannot prepare Slang declaration {name}: {error}",
                                       diagnostics=getattr(error, "diagnostics", ())) from error
        return bool(published)

    def select_builtin_slang(vpath, entry_point, domain, constants_tup, params, writes, inline_src):
        targets = (shader_target,) if shader_target else ("spirv",)
        fn_label = f"{vpath}::{entry_point}"
        for tgt in targets:
            warmed = frontend._prepare_slang_artifact(
                vpath,
                entry_point,
                domain,
                (),
                constants_tup,
                (),
                params,
                target=tgt,
                inline_source=inline_src,
                complete_writes=writes,
            )
            record = _artifact_record(warmed.path)
            if record is not None:
                _, specialization, _art, payload = record
                publish(fn_label, specialization, warmed.path.name, payload)
            else:
                compiled_art = warmed.compile()
                publish(fn_label, warmed.specialization, warmed.path.name, _encode_artifact(compiled_art, warmed.specialization))

    with using_project_root(root), candidate_component_registration_scope():
        broker = BuildSourceImports()
        try:
            modules = {}
            for path, source in snapshots.items():
                module_name = get_script_module_name(str(path), project_root=str(root))
                if not module_name:
                    continue
                broker.register(module_name, str(path), source=embed_compute_sources(source))
                modules[module_name] = path
            owners: dict[str, list[str]] = {}
            for name in sorted(declarations | set(native_names)):
                module_name = max((module for module in modules if name.startswith(module + ".")), key=len)
                owners.setdefault(module_name, []).append(name)
            for module_name, names in owners.items():
                path = modules[module_name]
                module = broker.load(module_name)
                sources = {name: record for (name, _), record in
                           module.__dict__.get("__infernux_compute_sources__", {}).items()}
                for name in names:
                    qualified = name[len(module_name) + 1:]
                    if name in native_names:
                        declaration = module
                        for attribute in qualified.split("."):
                            declaration = getattr(declaration, attribute, None)
                        if isinstance(declaration, compute.Kernel) and declaration._slang_source is not None:
                            declarations.add(name)
                            if not select_native(name, declaration):
                                missing.add(name)
                            continue
                        if name not in declarations:
                            continue
                    record = sources.get(qualified)
                    if record is None:
                        raise ComputeAotBuildError(f"GPU AOT source is missing: {name}", missing=(name,))
                    definition = _parse_function_source(record[0])
                    if definition.args.defaults or any(value is not None for value in definition.args.kw_defaults):
                        raise ComputeAotBuildError(f"GPU kernel requires parameters without defaults: {name}")
                    fields = receiver_field_names(definition) if implicit_receiver_name(definition, in_class=True) else None
                    definition.decorator_list = []
                    namespace = dict(module.__dict__)
                    namespace.pop("__infernux_compute_sources__", None)
                    # Rebuild the declaration without instantiating components or
                    # calling factories. Closure captures cannot have warm artifacts.
                    tree = ast.Module(body=[definition], type_ignores=[])
                    exec(compile(tree, str(path), "exec", flags=__future__.annotations.compiler_flag,
                                 dont_inherit=True), namespace)
                    function = namespace[definition.name]
                    function.__qualname__ = qualified
                    capture_function_source(function, record=record)
                    matched = False
                    for specialization in sorted(specializations[name],
                                                 key=lambda value: (json.loads(value)["target"] != shader_target, value)):
                        params, request = _specialization_parameters(specialization)
                        bindings = tuple(zip(fields, params)) if fields is not None else None
                        expected_count = len(definition.args.posonlyargs) + len(definition.args.args)
                        if fields is not None:
                            expected_count += len(fields) - 1
                        # Historical arities do not describe the current declaration.
                        if len(params) != expected_count:
                            continue
                        selected_request = select(function, params, bindings=bindings, **request)
                        # Public @compute.kernel launches the default primal.
                        # Additional AD requests cannot satisfy that closure.
                        if request["autodiff_mode"] == "none" and not request["gradient_parameters"]:
                            matched = selected_request or matched
                    if not matched:
                        missing.add(name)
            for declaration, params in _engine_specializations():
                if not select(declaration.function, params, target=shader_target or "spirv"):
                    missing.add(f"{declaration.function.__module__}.{declaration.function.__qualname__}")
            if include_nn_builtins:
                for declaration, params in _builtin_work_item_specializations():
                    select(declaration.function, params, target=shader_target or "spirv")
                for spec in _collect_builtin_slang_specs(include_backward=True):
                    select_builtin_slang(*spec)
        finally:
            broker.rollback()
    return selected, manifest, tuple(sorted(missing)), len(declarations)


def stage_compute_artifacts(
    project_root: str | Path,
    source_paths: tuple[str | Path, ...],
    data_directory: str | Path,
    *,
    target: str = "Player/AOT",
    source_snapshots: dict[str, str] | None = None,
    resource_root: str | Path | None = None,
) -> ComputeAotResult:
    """Stage matching prewarmed kernels plus engine and NN compute primitives.

    Both Python WorkItems and native Slang declarations take their signatures
    from editor preparation and compile the current frozen source closure for
    the Player's target. The Player retains source for new configurations.
    """

    root = Path(resolved_path(Path(project_root).expanduser()))
    paths = {Path(resolved_path(Path(path).expanduser())) for path in source_paths
             if is_host_python_source(path)}
    if source_snapshots is None:
        snapshots = {path: path.read_text(encoding="utf-8") for path in sorted(paths)}
    else:
        snapshots = {Path(resolved_path(path)): source for path, source in source_snapshots.items()}
        if set(snapshots) != paths:
            raise ComputeAotBuildError("GPU AOT source snapshots disagree with the frozen Player closure")
    expected, native_names = _inspect_kernels(source_paths, root, target, snapshots)
    data = Path(resolved_path(Path(data_directory).expanduser()))
    destination = data / "Library" / "Artifacts" / "Compute"
    uses_nn_or_builtins = _closure_uses_nn_or_builtin_compute(root, data, snapshots)
    if not expected and not native_names and not uses_nn_or_builtins:
        _clear_staged_gpu_artifacts(destination)
        return ComputeAotResult(0, 0)

    shader_target = {
        "Web/Player": "wgsl",
        "Android/AOT": "spirv",
        "Player/Linux": "spirv",
        "Player/Windows": "spirv",
    }.get(target)
    engine_elapsed_ms = ensure_engine_compute_artifacts(root, target=shader_target)
    if uses_nn_or_builtins:
        engine_elapsed_ms += ensure_nn_compute_artifacts(root, target=shader_target)
    from infernux._compiler.shader_library import using_cooked_shader_sources
    from infernux.lib import _Infernux
    from infernux.resources import resources_path

    resources = Path(resources_path) if resource_root is None else Path(resource_root)
    catalog = data / "Library" / "RuntimeAssetRecords.json"
    shader_paths = {}
    project_libraries = None
    if resource_root is not None:
        from infernux.engine.build.shader_programs import _cooked_shader_sources

        records, paths, shader_paths, _ = _cooked_shader_sources(data, catalog, resources)
        project_libraries = {
            (root / record["runtime_path"]).resolve(): paths[guid]
            for guid, record in records.items()
            if source_extension(record["runtime_path"]) == ".shaderlib.py"
        }
    with using_cooked_shader_sources(
            resources, shader_paths, project_libraries=project_libraries,
            ray_surfaces=lambda: _Infernux._shader_project_surface_sources(str(data), str(resources), str(catalog))):
        selected, manifest_records, runtime_kernels, kernel_count = _select_current_artifacts(
            root,
            data,
            snapshots,
            expected,
            native_names,
            shader_target=shader_target,
            include_nn_builtins=uses_nn_or_builtins,
        )

    _clear_staged_gpu_artifacts(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for filename, payload in selected.items():
        (destination / filename).write_bytes(payload)
    manifest_records.sort(key=lambda item: (item["function"], item["specialization"]))
    (destination / "AotManifest.json").write_text(
        json.dumps({"artifacts": manifest_records}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        "INFERNUX_BUILD_GPU_AOT_READY "
        f"target={target} project_kernels={kernel_count} artifacts={len(selected)} "
        f"runtime_kernels={len(runtime_kernels)} engine_prewarm_ms={engine_elapsed_ms:.1f}"
    )
    return ComputeAotResult(len(selected), kernel_count)


def _clear_staged_gpu_artifacts(destination: Path) -> None:
    """Replace GPU-owned files without deleting the sibling CPU JIT cache."""
    if not destination.is_dir():
        return
    for artifact in destination.glob("*.inxgpu"):
        artifact.unlink()
    (destination / "AotManifest.json").unlink(missing_ok=True)
    if not any(destination.iterdir()):
        destination.rmdir()


__all__ = [
    "ComputeAotBuildError",
    "ComputeAotResult",
    "declared_kernel_names",
    "ensure_engine_compute_artifacts",
    "ensure_nn_compute_artifacts",
    "stage_compute_artifacts",
]
