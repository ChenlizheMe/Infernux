"""One typed ShaderLib definition can become the existing NN scalar row."""
from contextvars import Context
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from infernux import nn
from infernux._compiler import slang
from infernux._compiler.diagnostics import ShaderSourceError
from infernux.engine.build.compute_aot import _gpu_buffer_descriptor
from infernux.engine.project_context import using_project_root
from infernux.nn import _primitives as primitive


def test_builtin_aot_producer_error_reaches_player_build(monkeypatch):
    from infernux.engine.build.compute_aot import _collect_builtin_slang_specs
    from infernux.nn import _gpu_ops

    calls = []

    def broken_catalog(*, include_backward=False):
        calls.append(include_backward)
        raise TypeError("injected AOT catalog failure")

    monkeypatch.setattr(_gpu_ops, "iter_nn_aot_slang_specs", broken_catalog)
    with pytest.raises(TypeError, match="injected AOT catalog failure"):
        _collect_builtin_slang_specs(include_backward=True)
    assert calls == [True]


def test_portable_kernel_scope_is_local_to_shader_compilation(monkeypatch):
    from infernux.nn import _gpu_runtime as runtime

    class Host:
        device_capabilities = {"max_workgroup_storage_bytes": 32768}

    monkeypatch.setattr(runtime, "_try_native_host", Host)
    assert runtime._max_wg_storage_bytes() == 32768
    with runtime.portable_kernel_scope():
        assert runtime._max_wg_storage_bytes() == 16384
        assert Context().run(runtime._max_wg_storage_bytes) == 32768
        with runtime.portable_kernel_scope(False):
            assert runtime._max_wg_storage_bytes() == 32768
        assert runtime._max_wg_storage_bytes() == 16384
    assert runtime._max_wg_storage_bytes() == 32768


def test_optional_native_host_propagates_engine_contract_errors(monkeypatch):
    from infernux import compute
    from infernux.nn._gpu_tensor_kernels import _try_native_host

    def missing_host():
        raise compute.ComputeCapabilityError("no GPU")

    def wrong_owner():
        raise RuntimeError("runtime operations require the owner thread")

    monkeypatch.setattr(compute, "_native_compute_host", missing_host)
    assert _try_native_host() is None
    monkeypatch.setattr(compute, "_native_compute_host", wrong_owner)
    with pytest.raises(RuntimeError, match="owner thread"):
        _try_native_host()


@pytest.fixture
def library(tmp_path):
    root = tmp_path / 'project'
    scripts = root / 'Assets' / 'Scripts'
    shaders = root / 'Assets' / 'Shaders'
    scripts.mkdir(parents=True)
    shaders.mkdir()
    caller = scripts / 'network.py'
    caller.write_text(
        'from infernux import compute\ncurve = compute.library("..Shaders.curve")\n', encoding='utf-8')
    leaf = shaders / 'leaf.shaderlib.py'
    leaf.write_text('import infernux.shader as shader\n'
                    'def bend(value: float) -> float:\n'
                    '    return shader.sin(value)\n', encoding='utf-8')
    entry = shaders / 'curve.shaderlib.py'
    entry.write_text('import infernux.shader as shader\nfrom .leaf import bend\n'
                     'def curve(value: float) -> float:\n'
                     '    return bend(value) + value * value * 0.125\n', encoding='utf-8')
    module = ModuleType('Scripts.network')
    # Cooked scripts may keep a project-relative filename in their bytecode.
    exec(compile(caller.read_text(encoding='utf-8'), 'Assets/Scripts/network.py', 'exec'), vars(module))
    return root, module.curve, entry, leaf


@pytest.mark.parametrize('target', ['spirv', 'wgsl'])
def test_nn_shaderlib_freezes_transitive_source_and_compiles_supported_derivatives(library, target):
    root, reference, entry, leaf = library
    with using_project_root(root):
        model = nn.SlangUnary(reference, entry_point='curve')
        original = model.options
        leaf.write_text(leaf.read_text(encoding='utf-8').replace('shader.sin', 'shader.cos'), encoding='utf-8')
        changed = nn.SlangUnary(reference, entry_point='curve')
        assert changed.options != original
        assert model.options == original
        modules = {Path(path): source for _, path, source in original[2]}
        assert set(modules) == {entry, leaf}
        assert all('[Differentiable]' in source for source in modules.values())
        assert 'return sin(' in modules[leaf]
        descriptor = _gpu_buffer_descriptor((17,), np.float32)
        for mode in ('none', 'reverse'):
            artifact = slang.compile_kernel(
                primitive.copy_values, (descriptor, descriptor), target=target,
                autodiff_mode=mode, gradient_parameters=(0, 1) if mode == 'reverse' else (),
                _scalar_slang=original)
            assert artifact.target == target and artifact.tasks
            assert 0 < artifact.continuation.operation_cost <= 1024
        tangent = slang.compile_kernel(primitive.add, (descriptor,) * 3, target=target,
                                       _scalar_slang=original, _scalar_slang_jvp=True)
        assert tangent.target == target and tangent.tasks
        assert 0 < tangent.continuation.operation_cost <= 1024


@pytest.mark.parametrize("target", ["spirv", "wgsl"])
def test_nn_managed_cost_does_not_admit_unproven_loops(tmp_path, target):
    model = nn.SlangUnary("""
    [Differentiable]
    public float forward(float x) {
        float y = x;
        [MaxIters(16)]
        for (int i = 0; i < int(x); ++i)
            y = sin(y) + 0.5;
        return y;
    }
    """)
    descriptor = _gpu_buffer_descriptor((17,), np.float32)
    with using_project_root(tmp_path):
        artifact = slang.compile_kernel(primitive.copy_values, (descriptor, descriptor), target=target,
                                        _scalar_slang=model.options)
    assert artifact.tasks and artifact.continuation.eligible
    assert artifact.continuation.operation_cost == 0


@pytest.mark.parametrize('source,line,code', [
    ('def curve(value: float) -> shader.vec2:\n    return shader.vec2(value)\n', 2, 'author.type'),
    ('def curve(value: shader.vec2) -> float:\n    return value.x\n', 2, 'author.type'),
])
def test_nn_shaderlib_reports_original_typed_signature(library, source, line, code):
    root, reference, entry, leaf = library
    entry.write_text('import infernux.shader as shader\n' + source, encoding='utf-8')
    with using_project_root(root), pytest.raises(ShaderSourceError) as failure:
        nn.SlangUnary(reference, entry_point='curve')
    diagnostic, = failure.value.diagnostics
    assert Path(diagnostic['path']) == entry
    assert (diagnostic['line'], diagnostic['code']) == (line, code)


def test_nn_shaderlib_rejects_stage_only_function_at_its_source(library):
    root, reference, entry, leaf = library
    leaf.write_text('import infernux.shader as shader\n'
                    'def bend(value: float) -> float:\n'
                    '    return shader.ddx(value)\n', encoding='utf-8')
    with using_project_root(root), pytest.raises(ShaderSourceError) as failure:
        nn.SlangUnary(reference, entry_point='curve')
    diagnostic, = failure.value.diagnostics
    assert Path(diagnostic['path']) == leaf
    assert (diagnostic['line'], diagnostic['code']) == (3, 'author.stage')


def test_nn_raw_slang_definition_keeps_existing_syntax():
    source = '[Differentiable] public float forward(float value) { return sin(value); }'
    assert nn.SlangUnary(source).options == ('forward', source)
