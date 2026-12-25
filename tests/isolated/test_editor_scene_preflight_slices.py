"""Owner-thread scene preparation yields without changing publication boundaries."""
from contextlib import nullcontext
from types import SimpleNamespace as S

import pytest

from infernux.engine import component_restore, runtime_scene_transaction as runtime
from infernux.engine import scene_document_transaction as editor
from infernux.engine.resources_manager import ResourcesManager


class Clock:
    value = 0.0

    def perf_counter(self):
        return self.value

    def work(self, seconds):
        self.value += seconds


def transaction():
    result = editor.SceneDocumentTransaction(S(), path='load.scene', native_engine=S(has_renderer=True), interactive=True)
    result._document = {'objects': []}
    result._state = runtime.SceneDocumentTransactionState.RESOURCES_READY
    return result


def test_ready_mesh_publishes_while_shader_and_audio_are_loading(monkeypatch):
    from infernux import lib

    def ticket(name, ready):
        return S(resource_type=getattr(lib.ResourceType, name), guid=name, complete=ready, committed=False)

    shader, material, audio, mesh = (ticket('Shader', False), ticket('Material', True),
                                     ticket('Audio', False), ticket('Mesh', True))
    publications = []

    def publish(item):
        publications.append(item.guid)
        item.committed = True
        return True

    registry = S(try_commit_asset_load=publish, is_loaded=publications.__contains__)
    monkeypatch.setattr(lib, 'AssetRegistry', S(instance=lambda: registry))
    load = transaction()
    load._asset_load_tickets = [shader, material, audio, mesh]
    assert not load._poll_asset_preloads()
    assert publications == ['Mesh']
    shader.complete = True
    assert not load._poll_asset_preloads()
    assert publications == ['Mesh', 'Shader', 'Material']
    audio.complete = True
    assert load._poll_asset_preloads()
    assert publications == ['Mesh', 'Shader', 'Material', 'Audio']


def test_component_imports_yield_and_cancel_before_document_construction(monkeypatch):
    from infernux.components import value_ownership
    from infernux.engine import runtime_worlds

    clock = Clock()
    imported = []

    def load_module(name):
        imported.append(name)
        clock.work(.004)

    world = S(modules=S(import_module=load_module))
    monkeypatch.setattr(runtime, "time", clock)
    monkeypatch.setattr(runtime_worlds, "current_world_runtime", lambda: world)
    monkeypatch.setattr(value_ownership, "value_world", lambda *_: nullcontext())
    monkeypatch.setattr(value_ownership, "scene_owner", lambda *_: 0)
    load = runtime.SceneDocumentTransaction(S(), document={"objects": []}, native_engine=S(has_renderer=True))
    load.start(preload_modules=("Actors", "Actors", "Landscape", "Unused"))
    load._state = runtime.SceneDocumentTransactionState.RESOURCES_READY
    assert not imported
    assert not load.poll()
    assert imported == ["Actors"]
    assert not load.poll()
    assert imported == ["Actors", "Landscape"]
    assert load.cancel()
    assert load.poll()
    assert imported == ["Actors", "Landscape"]


def test_unchanged_disk_scene_yields_python_preflight_and_cancel_closes_cursor(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(runtime, 'time', clock)
    monkeypatch.setattr(editor, 'time', clock)
    from infernux.components import value_ownership
    monkeypatch.setattr(value_ownership, 'value_world', lambda *_: nullcontext())
    monkeypatch.setattr(value_ownership, 'scene_owner', lambda *_: 0)
    prepared, closed = [], []

    def preflight(*_args, **_kwargs):
        try:
            for index in range(30):
                clock.work(.004)
                prepared.append(index)
                yield
        finally:
            closed.append(True)

    def disk_check(*_args):
        if False:
            yield
        return None

    monkeypatch.setattr(component_restore, '_iter_preflight_scene_python_components', preflight)
    monkeypatch.setattr(ResourcesManager, 'instance', classmethod(lambda _: S(iter_prepare_disk_scene_scripts=disk_check)))
    load = transaction()
    assert not load.poll()
    assert load.state is runtime.SceneDocumentTransactionState.PREFLIGHTING
    assert 0 < len(prepared) < 30
    assert load.phase_timings_ms['python_preflight_max_poll'] < 16.1
    assert load.cancel()
    assert closed == [True]
    assert load.state is runtime.SceneDocumentTransactionState.CANCELLED


@pytest.mark.parametrize("interactive", [False, True])
def test_disk_preflight_waits_for_the_same_worker_once(interactive):
    waits = []
    ticket = S(result=lambda: waits.append(True))
    def prepare(*_):
        yield ticket
        return "prepared"
    load = transaction()
    resources = S(iter_prepare_disk_scene_scripts=prepare)
    result = load._poll_disk_script_preflight(resources, bounded=interactive)
    if interactive:
        assert result == (False, None) and not waits
        result = load._poll_disk_script_preflight(resources, bounded=True)
    else:
        assert waits == [True]
    assert result == (True, "prepared")


def test_disk_check_cursor_is_bounded_and_cancel_never_publishes_schema(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(editor, 'time', clock)
    checked, closed, published = [], [], []

    def disk_check(*_args):
        try:
            for index in range(30):
                clock.work(.004)
                checked.append(index)
                yield
            published.append(True)
            return object()
        finally:
            closed.append(True)

    monkeypatch.setattr(ResourcesManager, 'instance', classmethod(lambda _: S(iter_prepare_disk_scene_scripts=disk_check)))
    load = transaction()
    assert not load.poll()
    assert 0 < len(checked) < 30
    assert load.state is runtime.SceneDocumentTransactionState.RESOURCES_READY
    assert load.cancel()
    assert closed == [True] and published == []


@pytest.mark.parametrize('success', [False, True])
def test_changed_schema_keeps_original_atomic_commit_and_physics_boundary(monkeypatch, success):
    calls, finished = [], []
    schema = object()

    def disk_check(*_args):
        if False:
            yield
        return schema

    def poll(load, *, admit_assets, wait_for_physics):
        assert load._atomic_script_preflight
        calls.append(wait_for_physics)
        load._state = (runtime.SceneDocumentTransactionState.READY_TO_COMMIT if len(calls) == 1 else
                       runtime.SceneDocumentTransactionState.COMPLETED if success else runtime.SceneDocumentTransactionState.FAILED)
        return len(calls) == 2

    resources = S(iter_prepare_disk_scene_scripts=disk_check,
                  finish_disk_scene_scripts=lambda state, *, published: finished.append((state, published)))
    monkeypatch.setattr(ResourcesManager, 'instance', classmethod(lambda _: resources))
    monkeypatch.setattr(runtime.SceneDocumentTransaction, 'poll', poll)
    load = transaction()
    assert load.poll()
    assert calls == [False, True]
    assert finished == [(schema, success)]
    assert not load._atomic_script_preflight


def test_interactive_models_yield_and_apply_one_native_projection_with_unique_ids(monkeypatch):
    from infernux.engine import model_instance_sync
    import infernux.lib as native

    clock = Clock()
    monkeypatch.setattr(runtime, 'time', clock)
    monkeypatch.setattr(native, 'AssetRegistry', S(instance=lambda: S()))
    calls, allocations = [], []

    class Snapshot:
        def _to_dict(self):
            raise AssertionError('A full DOM conversion is not needed')

        def _unreconciled_model_candidate_root_indices(self, _database):
            return list(range(12))

        def _extract_model_candidate_document_subset(self, indices):
            return indices, dict(objects=[{'root': index} for index in indices],
                                 nextObjectId=100, nextComponentId=1000,
                                 _initialNextObjectId=100, _initialNextComponentId=1000,
                                 authoring_identity={'objects': {}, 'components': {}})

        def _with_reconciled_model_candidates(self, indices, document):
            calls.append((indices, document))
            return S(ready=True)

    def reconcile(document, _database):
        clock.work(.004)
        identifier = document['nextObjectId']
        allocations.append(identifier)
        document['objects'][0]['allocated'] = identifier
        document['authoring_identity']['objects'][str(identifier)] = str(identifier)
        document['nextObjectId'] += 1
        document['nextComponentId'] += 1
        return 1

    monkeypatch.setattr(model_instance_sync, 'reconcile_scene_document_model_instances', reconcile)
    monkeypatch.setattr(model_instance_sync, 'reconcile_scene_document_model_source_graphs', lambda *_: 0)
    load = transaction()
    load._asset_database = object()
    load._model_source_document = Snapshot()
    assert not load._prepare_model_document(bounded=True)
    polls = 0
    while True:
        before = clock.value
        done = load._prepare_model_document(bounded=True)
        polls += 1
        assert clock.value - before < .0161
        if done:
            break
        assert not calls
    assert polls > 1
    assert allocations == list(range(100, 112))
    assert len(calls) == 1
    indices, document = calls[0]
    assert indices == list(range(12))
    assert document['nextObjectId'] == 112 and document['nextComponentId'] == 1012
    assert len(document['authoring_identity']['objects']) == 12
    assert load._document.ready and load.document_reconciliation_count == 12


@pytest.mark.parametrize('worker_complete', [False, True])
def test_linked_shader_publication_uses_time_slice_without_spinning_on_worker(monkeypatch, worker_complete):
    clock = Clock()
    monkeypatch.setattr(runtime, 'time', clock)
    ticket = S(complete=worker_complete, committed=False, superseded=False)
    publications = []

    def commit(_ticket, count):
        assert count == 1
        if not worker_complete:
            publications.append('pending')
            return False
        clock.work(.007)
        publications.append(len(publications))
        ticket.committed = len(publications) == 5
        return ticket.committed

    load = transaction()
    load._native_engine.try_commit_linked_shader_programs = commit
    load._linked_shader_ticket = ticket
    assert not load._poll_linked_shader_preload(bounded=True)
    if not worker_complete:
        assert publications == ['pending']
        return
    assert len(publications) == 2
    assert not load._poll_linked_shader_preload(bounded=True)
    assert len(publications) == 4
    assert load._poll_linked_shader_preload(bounded=True)
    assert len(publications) == 5 and load._linked_shader_ticket is None


def test_disk_scene_check_reuses_observed_bytes_and_sees_unobserved_external_edit(monkeypatch, tmp_path):
    import builtins
    import os
    from infernux.engine.play_mode import PlayModeManager
    from infernux.engine.resources_manager import ResourceChangeHandler

    assets = tmp_path / 'Assets'
    assets.mkdir()
    path = assets / 'scene_script.py'
    path.write_bytes(b'value = 1\n')
    database = S(catalog_generation=1, get_all_asset_paths=lambda: [str(path)], get_guid_from_path=lambda _: 'script-guid')
    handler = ResourceChangeHandler(S(get_asset_database=lambda: database), project_path=str(tmp_path))
    handler.dependency_graph.index_assets()
    handler._read_play_script_source(str(path), {}, {})
    monkeypatch.setattr(PlayModeManager, 'instance', classmethod(lambda _: object()))
    monkeypatch.setattr(component_restore, '_collect_scene_document_python_descriptors',
                        lambda _: (set(), set(), [(None, 'script', {})]))
    monkeypatch.setattr(component_restore, '_decode_python_component_record',
                        lambda *_: ('script-guid', 'type-guid', 'scene_script', 'C', 'C'))
    monkeypatch.setattr(component_restore, 'resolve_script_from_guid', lambda *_: str(path))
    reads, published = [], []
    original_open = builtins.open

    def observe(file, *args, **kwargs):
        if os.fspath(file) == str(path):
            reads.append(str(path))
        return original_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, 'open', observe)
    monkeypatch.setattr(handler, '_publish_script_transaction',
                        lambda state, ready, **_: published.extend(item.source for item in ready)
                        or S(graph_transaction=None))
    assert handler.prepare_disk_scene_scripts(None, {}) is None
    assert reads == [] and published == []
    previous = path.stat()
    path.write_bytes(b'value = 2\n')
    os.utime(path, ns=(previous.st_atime_ns, previous.st_mtime_ns))
    state = handler.prepare_disk_scene_scripts(None, {})
    assert state is not None and reads
    assert published == [b'value = 2\n']
