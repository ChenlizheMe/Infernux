"""Current-source AOT selection and actual source-less Vulkan execution."""
from concurrent.futures import ThreadPoolExecutor
import json
import linecache
import sys
from threading import Barrier
import types

import numpy as np
import pytest

from infernux import compute
from infernux.application import Application
from infernux._compiler.source_metadata import embed_compute_sources
from infernux._compiler import slang as frontend
from infernux.lib import _Infernux
from infernux.engine.build.compute_aot import (
    ComputeAotBuildError, _gpu_buffer_descriptor, stage_compute_artifacts,
)
from infernux.engine.game_builder import GameBuilder
from infernux.engine.project_context import using_project_root


def source_text(value, kind="body"):
    prefix = "import infernux as inx\n"
    expression = str(value)
    if kind == "constant":
        prefix += f"GAIN = {value}\n"
        expression = "GAIN"
    elif kind == "helper":
        prefix += f"@inx.compute.function\ndef gain(value):\n    return value + {value}\n"
        expression = "gain(0)"
    return (prefix + "@inx.compute.kernel\ndef solve(values):\n"
            "    i = inx.compute.index(values)\n" + f"    values[i] += {expression}\n")


def load_source(path, source):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    linecache.clearcache()
    module = types.ModuleType("Scripts.Work")
    module.__file__ = str(path)
    exec(compile(embed_compute_sources(source), str(path), "exec"), module.__dict__)
    return module


def warm(root, declaration, *, receiver=False):
    params = (_gpu_buffer_descriptor((4,), np.int32),)
    bindings = None
    if receiver:
        bindings, params = declaration._effective_params(params)
    with using_project_root(root):
        return frontend.compile_kernel(declaration.function, params, receiver_fields=bindings)


def project_records(data):
    document = json.loads((data / "Library/Artifacts/Compute/AotManifest.json").read_text(encoding="utf-8"))
    return [row for row in document["artifacts"] if row["function"].startswith("Scripts.")]


@pytest.mark.parametrize("kind", ["body", "helper", "constant"])
def test_aot_selects_only_current_warmed_revision(tmp_path, kind):
    path = tmp_path / "Assets/Scripts/Work.py"
    old = warm(tmp_path, load_source(path, source_text(1, kind)).solve)
    latest = warm(tmp_path, load_source(path, source_text(2, kind)).solve)
    data = tmp_path / "build/Data"
    stage_compute_artifacts(tmp_path, (path,), data)
    records = project_records(data)
    assert len(records) == 1
    artifact = frontend._decode_artifact(data / "Library/Artifacts/Compute" / records[0]["artifact"])
    assert artifact.tasks == latest.tasks != old.tasks


def test_web_player_cooks_vulkan_warmed_python_kernel_from_frozen_sources(tmp_path, monkeypatch):
    path = tmp_path / "Assets/Scripts/Work.py"
    source = source_text(2, "helper")
    module = load_source(path, source)
    warmed = warm(tmp_path, module.solve)
    assert warmed.target == "spirv"
    data = tmp_path / "build/Data"

    # Disk now has a different revision. Both source matching and target
    # generation must use the snapshot already selected by the Player cook.
    path.write_text(source_text(9, "helper"), encoding="utf-8")
    stage_compute_artifacts(tmp_path, (path,), data, target="Web/Player", source_snapshots={str(path): source})
    record, = project_records(data)
    assert json.loads(record["specialization"])["target"] == "wgsl"
    output = data / "Library/Artifacts/Compute"
    artifact = frontend._decode_artifact(output / record["artifact"])
    assert artifact.target == "wgsl"
    assert [item["function"] for item in artifact.diagnostic_locations] == ["Scripts.Work.solve", "Scripts.Work.gain"]
    assert {item["path"] for item in artifact.diagnostic_locations} == {"Assets/Scripts/Work.py"}

    cooked_module = types.ModuleType("Scripts.Work")
    exec(compile(embed_compute_sources(source), "Assets/Scripts/Work.py", "exec"), cooked_module.__dict__)
    monkeypatch.setattr(Application, "is_player", staticmethod(lambda: True))
    monkeypatch.setattr(_Infernux, "_compile_shader_program",
                        lambda *args, **kwargs: pytest.fail("A warmed Web program compiled again at runtime"))
    with using_project_root(data):
        selected = frontend.compile_kernel(cooked_module.solve.function, (_gpu_buffer_descriptor((4,), np.int32),),
                                           target="wgsl")
    assert selected.identity == artifact.identity and selected.tasks == artifact.tasks


@pytest.mark.parametrize("kind", ["body", "helper", "constant"])
def test_unwarmed_source_edit_is_prepared_from_cooked_player_source(tmp_path, monkeypatch, kind):
    path = tmp_path / "Assets/Scripts/Work.py"
    old_module = load_source(path, source_text(1, kind))
    warm(tmp_path, old_module.solve)
    # The editor has a valid but stale published module. Build must read disk.
    monkeypatch.setitem(sys.modules, "Scripts.Work", old_module)
    data = tmp_path / "build/Data"
    stage_compute_artifacts(tmp_path, (path,), data)
    path.write_text(source_text(2, kind), encoding="utf-8")
    stage_compute_artifacts(tmp_path, (path,), data)
    assert project_records(data) == []
    current = load_source(path, source_text(2, kind))
    path.unlink()
    linecache.clearcache()
    monkeypatch.setattr(Application, "is_player", staticmethod(lambda: True))
    monkeypatch.setattr(Application, "persistent_data_path", staticmethod(lambda: str(tmp_path / "runtime")))
    with using_project_root(data):
        artifact = frontend.compile_kernel(current.solve.function, (_gpu_buffer_descriptor((4,), np.int32),))
    assert artifact.target == 'spirv' and artifact.tasks
    assert sys.modules["Scripts.Work"] is old_module


@pytest.mark.parametrize('import_line,receiver,parenthesized', [
    ('from infernux import compute as gpu', False, False),
    ('import infernux.compute as gpu', True, False),
    ('import infernux as owner\ngpu = owner.compute', True, False),
    ('from infernux import compute as gpu', False, True),
])
def test_cooked_source_less_public_prepare_and_launch(tmp_path, engine, monkeypatch, import_line, receiver, parenthesized):
    # The last form keeps a supported explicit root decorator spelling.
    decorator = "owner.compute" if "gpu =" in import_line else "gpu"
    lines = f"import infernux as inx\n{import_line}\n"
    if receiver:
        lines += ("class Controller:\n    scale: int = 2\n"
                  f"    @{decorator}.kernel\n    def solve(self, values):\n"
                  "        i = inx.compute.index(values)\n        values[i] += self.scale\n")
    else:
        lines += (f"@{decorator}.kernel\ndef solve(values):\n"
                  "    i = inx.compute.index(values)\n    values[i] += 2\n")
    if parenthesized:
        lines = lines.replace(f'@{decorator}.kernel', f'@(\n{decorator}.kernel\n)')
    path = tmp_path / "Assets/Scripts/Work.py"
    module = load_source(path, lines)
    if parenthesized:
        # Compare live inspect-source preparation with the cooked source map.
        module.__dict__.pop('__infernux_compute_sources__')
    declaration = module.Controller().solve if receiver else module.solve
    warm(tmp_path, declaration, receiver=receiver)
    data = tmp_path / "build/Data"
    stage_compute_artifacts(tmp_path, (path,), data)

    builder = GameBuilder(str(tmp_path), str(tmp_path / "output"), game_name="AotTest")
    builder.include_jit_runtime = False
    cooked = builder._cook_compute_source(lines)
    namespace = {"__name__": "Scripts.Work"}
    exec(compile(cooked, path.relative_to(tmp_path).as_posix(), "exec"), namespace)
    path.unlink()
    linecache.clearcache()
    declaration = namespace["Controller"]().solve if receiver else namespace["solve"]
    monkeypatch.setattr(Application, "is_player", staticmethod(lambda: True))
    monkeypatch.setattr(_Infernux, "_compile_shader_program", lambda *args, **kwargs: pytest.fail("Prewarmed Player program should reuse its compiled target"))
    host = engine._acquire_compute_host()
    monkeypatch.setattr(compute, "_native_compute_host", lambda: host)
    values = compute.buffer(shape=4, dtype=np.int32, device="gpu", data=[10, 20, 30, 40])
    try:
        with using_project_root(data):
            compute.prepare(declaration, (values,))
            compute.launch(declaration, (values,))
        readback = values.get_data()
        try:
            np.testing.assert_array_equal(readback.numpy(), [12, 22, 32, 42])
        finally:
            readback.close()
    finally:
        declaration._release_engine_resources()
        values.close()


def test_same_source_has_same_artifact_identity_across_clean_project_roots(tmp_path):
    records = []
    binaries = []
    for directory in ("author A", "author B"):
        root = tmp_path / directory
        path = root / "Assets/Scripts/Work.py"
        module = load_source(path, source_text(2, "helper"))
        artifact = warm(root, module.solve)
        data = root / "build/Data"
        stage_compute_artifacts(root, (path,), data)
        records.append(project_records(data))
        binaries.append(artifact.tasks)
    assert [row['specialization'] for row in records[0]] == [row['specialization'] for row in records[1]]
    assert binaries[0] == binaries[1]


def test_concurrent_gpu_cache_publishers_use_private_staging_files(tmp_path, monkeypatch):
    from infernux.engine import filesystem

    path = tmp_path / "Assets/Scripts/Work.py"
    declaration = load_source(path, source_text(1)).solve
    params = (_gpu_buffer_descriptor((4,), np.int32),)
    with using_project_root(tmp_path):
        request = frontend._prepare_kernel_artifact(declaration.function, params)
        artifact = request.request.compile()

    replace_path = filesystem.replace_path
    writers_ready = Barrier(2)

    def publish(source, destination):
        writers_ready.wait(timeout=10)
        replace_path(source, destination)

    with monkeypatch.context() as guard:
        guard.setattr(filesystem, "replace_path", publish)
        with ThreadPoolExecutor(max_workers=2) as workers:
            list(workers.map(request.store, (artifact, artifact)))
    assert request.load().tasks == artifact.tasks
    assert list(request.path.parent.iterdir()) == [request.path]


def test_player_prepares_new_source_instead_of_reusing_an_old_program(tmp_path, monkeypatch):
    path = tmp_path / "Assets/Scripts/Work.py"
    old = warm(tmp_path, load_source(path, source_text(1)).solve)
    data = tmp_path / "build/Data"
    stage_compute_artifacts(tmp_path, (path,), data)
    current = load_source(path, source_text(2))
    storage = tmp_path / "runtime"
    monkeypatch.setattr(Application, "is_player", staticmethod(lambda: True))
    monkeypatch.setattr(Application, "persistent_data_path", staticmethod(lambda: str(storage)))
    params = (_gpu_buffer_descriptor((4,), np.int32),)
    with using_project_root(data):
        prepared = frontend.compile_kernel(current.solve.function, params)
        monkeypatch.setattr(_Infernux, "_compile_shader_program",
                            lambda *args, **kwargs: pytest.fail("Player did not read its runtime cache"))
        reloaded = frontend.compile_kernel(current.solve.function, params)
    assert prepared.identity != old.identity and prepared.tasks != old.tasks
    assert reloaded.identity == prepared.identity and reloaded.tasks == prepared.tasks
    name = prepared.identity + ".inxgpu"
    assert (storage / "Cache/Compute/GPU" / name).is_file()
    assert not (data / "Library/Artifacts/Compute" / name).exists()


def test_aot_uses_the_frozen_cooked_source_instead_of_a_later_disk_edit(tmp_path):
    path = tmp_path / "Assets/Scripts/Work.py"
    cooked_source = source_text(1)
    compiled = warm(tmp_path, load_source(path, cooked_source).solve)
    path.write_text(source_text(2), encoding="utf-8")
    data = tmp_path / "build/Data"
    stage_compute_artifacts(tmp_path, (path,), data, source_snapshots={str(path): cooked_source})
    row, = project_records(data)
    assert frontend._decode_artifact(data / "Library/Artifacts/Compute" / row["artifact"]).tasks == compiled.tasks
    with pytest.raises(ComputeAotBuildError, match="snapshots disagree"):
        stage_compute_artifacts(tmp_path, (path,), data, source_snapshots={})


def test_new_signature_does_not_publish_or_require_historical_arities(tmp_path):
    path = tmp_path / "Assets/Scripts/Work.py"
    warm(tmp_path, load_source(path, source_text(1)).solve)
    current = source_text(2).replace("solve(values)", "solve(values, amount)").replace("+= 2", "+= amount")
    module = load_source(path, current)
    with using_project_root(tmp_path):
        frontend.compile_kernel(module.solve.function, (_gpu_buffer_descriptor((4,), np.int32), 2))
    data = tmp_path / "build/Data"
    stage_compute_artifacts(tmp_path, (path,), data)
    row, = project_records(data)
    assert json.loads(row["specialization"])["parameters"][-1] == ["int32"]


def test_imported_helper_edit_is_read_from_current_private_closure(tmp_path, monkeypatch):
    from infernux.engine.candidate_import import CandidateImportTransaction

    path = tmp_path / "Assets/Scripts/Work.py"
    source = ("import infernux as inx\nfrom Scripts.Shared import gain\n"
              "@inx.compute.kernel\ndef solve(values):\n"
              "    i = inx.compute.index(values)\n    values[i] += gain(0)\n")
    helper = path.with_name("Shared.py")
    path.parent.mkdir(parents=True)
    path.write_text(source, encoding="utf-8")
    original = None
    for value in (1, 2):
        helper_source = ("import infernux as inx\n@inx.compute.function\n"
                         f"def gain(value):\n    return value + {value}\n")
        helper.write_text(helper_source, encoding="utf-8")
        with using_project_root(tmp_path):
            broker = CandidateImportTransaction()
            try:
                broker.register("Scripts.Shared", str(helper), source=embed_compute_sources(helper_source))
                broker.register("Scripts.Work", str(path), source=embed_compute_sources(source))
                module = broker.load("Scripts.Work")
                compiled = warm(tmp_path, module.solve)
                if value == 1:
                    original = compiled
                    # Keep the editor's old helper published while disk advances.
                    monkeypatch.setitem(sys.modules, "Scripts.Shared", broker.module_for("Scripts.Shared"))
            finally:
                broker.rollback()
    data = tmp_path / "build/Data"
    stage_compute_artifacts(tmp_path, (path, helper), data)
    row, = project_records(data)
    selected = frontend._decode_artifact(data / "Library/Artifacts/Compute" / row["artifact"])
    assert selected.tasks == compiled.tasks != original.tasks


def test_player_keeps_distinct_same_name_helper_definitions(tmp_path, engine, monkeypatch):
    from infernux.engine.candidate_import import CandidateImportTransaction

    path = tmp_path / 'Assets/Scripts/Work.py'
    library = path.with_name('Math.py')
    source = ('import infernux.compute as gpu\nimport Scripts.Math as math\n'
              '@gpu.kernel\ndef solve(values):\n'
              '    i = gpu.index(values)\n    values[i] = math.combine(values[i])\n')
    helpers = ('import infernux as inx\n'
               '@(\n    inx.compute.function\n)\ndef gain(value):\n    return value + 2\n'
               'first = gain\n'
               '@inx.compute.function\ndef gain(value):\n    return value + 9\n'
               '@inx.compute.function\ndef combine(value):\n    return first(value) * 10 + gain(value)\n')
    path.parent.mkdir(parents=True)
    sources = [('Scripts.Work', path, source), ('Scripts.Math', library, helpers)]
    for _, file, text in sources:
        file.write_text(text, encoding='utf-8')
    with using_project_root(tmp_path):
        live = CandidateImportTransaction()
        try:
            for name, file, text in sources:
                live.register(name, str(file), source=text)
            artifact = warm(tmp_path, live.load('Scripts.Work').solve)
        finally:
            live.rollback()
    assert [(row['function'], row['line']) for row in artifact.diagnostic_locations] == [
        ('Scripts.Work.solve', 4), ('Scripts.Math.gain', 5),
        ('Scripts.Math.gain', 9), ('Scripts.Math.combine', 12),
    ]

    data = tmp_path / 'build/Data'
    stage_compute_artifacts(tmp_path, (path, library), data)
    record, = project_records(data)
    assert record['function'] == 'Scripts.Work.solve'
    # The transaction captures import roots at construction. Never borrow the
    # editor project's Scripts package while preparing the Player namespace.
    with using_project_root(data):
        cooked = CandidateImportTransaction()
        for name, file, text in sources:
            code = compile(embed_compute_sources(text), file.relative_to(tmp_path).as_posix(), 'exec')
            cooked.register(name, str(file), code=code)
            file.unlink()
    linecache.clearcache()
    monkeypatch.setattr(Application, 'is_player', staticmethod(lambda: True))
    monkeypatch.setattr(_Infernux, '_compile_shader_program',
                        lambda *args, **kwargs: pytest.fail('Player should reuse the warmed helper closure'))
    host = engine._acquire_compute_host()
    monkeypatch.setattr(compute, '_native_compute_host', lambda: host)
    values = compute.buffer(shape=4, dtype=np.int32, device='gpu', data=[10, 20, 30, 40])
    declaration = None
    try:
        with using_project_root(data):
            declaration = cooked.load('Scripts.Work').solve
            compute.prepare(declaration, (values,))
            compute.launch(declaration, (values,))
        readback = values.get_data()
        try:
            np.testing.assert_array_equal(readback.numpy(), [139, 249, 359, 469])
        finally:
            readback.close()
    finally:
        if declaration is not None:
            declaration._release_engine_resources()
        values.close()
        host._release_lease()
        cooked.rollback()


def test_nested_closure_free_kernel_preserves_qualified_source_in_player(tmp_path, monkeypatch):
    source = ("import infernux.compute as gpu\nimport infernux as inx\n"
              "def factory():\n    @gpu.kernel\n    def solve(values):\n"
              "        i = inx.compute.index(values)\n        values[i] += 2\n"
              "    return solve\n")
    path = tmp_path / "Assets/Scripts/Work.py"
    module = load_source(path, source)
    compiled = warm(tmp_path, module.factory())
    data = tmp_path / "build/Data"
    stage_compute_artifacts(tmp_path, (path,), data)
    row, = project_records(data)
    assert row["function"] == "Scripts.Work.factory.<locals>.solve"
    runtime = types.ModuleType("Scripts.Work")
    exec(compile(embed_compute_sources(source), path.relative_to(tmp_path).as_posix(), "exec"), runtime.__dict__)
    path.unlink()
    monkeypatch.setattr(_Infernux, "_compile_shader_program", lambda *args, **kwargs: pytest.fail("Prewarmed Player program should reuse its compiled target"))
    with using_project_root(data):
        loaded = frontend.compile_kernel(runtime.factory().function, (_gpu_buffer_descriptor((4,), np.int32),))
    assert loaded.tasks == compiled.tasks


@pytest.mark.parametrize('failed_import', [False, True])
def test_aot_component_import_never_publishes_editor_types(tmp_path, failed_import):
    from infernux.components._component_registration import candidate_component_registration_scope
    from infernux.components.registry import snapshot_component_registry_state
    from infernux.engine.runtime_dispatch import current_runtime_epoch

    path = tmp_path / "Assets/Scripts/Work.py"
    text = source_text(2) + "\nclass BuildOnlyController(inx.InxComponent):\n    speed: float = 1.0\n"
    with candidate_component_registration_scope():
        module = load_source(path, text)
        expected = warm(tmp_path, module.solve)
    before_types = snapshot_component_registry_state()
    before_epoch = current_runtime_epoch()
    if failed_import:
        path.write_text(text + "\nraise RuntimeError('candidate import failed')\n", encoding='utf-8')
        with pytest.raises(RuntimeError, match='candidate import failed'):
            stage_compute_artifacts(tmp_path, (path,), tmp_path / "build/Data")
    else:
        data = tmp_path / "build/Data"
        stage_compute_artifacts(tmp_path, (path,), data)
        row, = project_records(data)
        selected = frontend._decode_artifact(data / "Library/Artifacts/Compute" / row['artifact'])
        assert selected.tasks == expected.tasks
    assert snapshot_component_registry_state() == before_types
    assert current_runtime_epoch() is before_epoch
