"""Completed graph hints warm only matching revisions, without selecting a graph."""
import json
import os
from types import SimpleNamespace as S

import pytest

from infernux.engine.scene_shader_preload import SceneShaderPreloadHints


@pytest.fixture
def hints(monkeypatch, tmp_path):
    import infernux.lib as lib

    paths = {}
    for guid, name in [('scene', 'Scene.scene'), ('other', 'Other.scene'),
                       ('shader', 'Selected.frag.py'), ('helper', 'helper.shaderlib.py'),
                       ('script', 'pipeline.py'), ('unused', 'Unused.frag.py')]:
        path = tmp_path / name
        path.write_text(guid, encoding='utf-8')
        paths[guid] = str(path)
    revisions = {guid: guid for guid in paths}
    bypath = {os.path.normcase(os.path.abspath(path)): guid for guid, path in paths.items()}
    database = S(catalog_generation=1,
                 get_all_asset_paths=lambda: (_ for _ in ()).throw(AssertionError('Do not scan the catalog')),
                 get_guid_from_path=lambda path: bypath.get(os.path.normcase(os.path.abspath(path)), ''),
                 get_guid_from_catalog_path=lambda path: bypath.get(os.path.normcase(os.path.abspath(path)), ''),
                 get_path_from_guid=lambda guid: paths.get(guid, ''),
                 get_meta_by_guid=lambda guid: S(get_string=lambda _: revisions[guid]))
    started = []

    def begin(guid):
        ticket = S(guid=guid, ready=False)
        started.append(ticket)
        return ticket

    registry = S(begin_load_shader_by_guid=begin, is_loaded=lambda _: False,
                 try_commit_asset_load=lambda ticket: ticket.ready)
    monkeypatch.setattr(lib, 'AssetRegistry', S(instance=lambda: registry))
    monkeypatch.setattr(lib, 'AssetDependencyGraph', S(instance=lambda: S(
        get_dependencies=lambda guid: ('helper',) if guid == 'shader' else ())))
    native = S(_acquire_compute_host=lambda: S(device_capabilities={'device_id': 42, 'driver_version': 1}))

    def create():
        result = SceneShaderPreloadHints(tmp_path, native, database)
        return result

    yield S(cache=create(), create=create, database=database, paths=paths, started=started,
            revisions=revisions)


def test_completed_receipt_reopens_as_incremental_hint_without_unused_shaders(hints):
    p = hints.paths
    assert not hints.cache.begin(p['scene'], (p['scene'],))
    hints.cache.record(p['scene'], (p['scene'],), ['shader'], 1, (p['script'],))
    reopened = hints.create()
    assert reopened.begin(p['scene'], (p['scene'],))
    assert [ticket.guid for ticket in hints.started] == ['shader']
    reopened.poll()
    assert len(reopened._tickets) == 1  # Pending work does not wait on the owner.
    assert reopened.begin(p['scene'], (p['scene'],))
    assert len(hints.started) == 1
    hints.started[0].ready = True
    reopened.poll()
    assert reopened._tickets == []
    assert 'unused' not in json.dumps(reopened.entries)


@pytest.mark.parametrize('change', ['scene', 'script', 'helper', 'catalog_revision', 'device', 'residents', 'reference_set'])
def test_source_pipeline_reference_device_and_resident_changes_invalidate(hints, change):
    p, cache = hints.paths, hints.cache
    cache.record(p['scene'], (p['scene'],), ['shader'], 1, (p['script'],))
    if change in ('scene', 'script', 'helper'):
        with open(p[change], 'a', encoding='utf-8') as stream:
            stream.write(' changed')
        hints.revisions[change] += '-published'
    elif change == 'catalog_revision':
        # Authoritative import revision catches equal-size/restored-timestamp saves.
        hints.revisions['script'] = 'new-published-content'
    elif change == 'device':
        cache.device = {'device_id': 42, 'driver_version': 2}
    elif change == 'reference_set':
        cache.dependencies = lambda guid: ('helper', 'unused') if guid == 'shader' else ()
    residents = (p['scene'], p['other']) if change == 'residents' else (p['scene'],)
    assert not cache.begin(p['scene'], residents)
    assert hints.started == []


def test_dirty_worlds_are_not_replaced_by_receipts_and_shared_work_is_not_cancelled(hints):
    p, cache = hints.paths, hints.cache
    cache.record(p['scene'], (p['scene'], p['other']), ['shader'], 1)
    assert not cache.begin(p['scene'], (p['scene'],))
    assert cache.begin(p['scene'], (p['other'], p['scene']))
    shared = hints.started[0]
    cache.close()
    assert cache._tickets == [] and not shared.ready


def test_single_and_additive_shader_hints_survive_reopening(hints):
    p, cache = hints.paths, hints.cache
    single = (p['scene'],)
    additive = (p['other'], p['scene'])
    cache.record(p['scene'], single, ['shader'], 1)
    cache.record(p['scene'], additive, ['unused'], 2)

    reopened = hints.create()
    assert reopened.begin(p['scene'], single)
    assert [ticket.guid for ticket in hints.started] == ['shader']
    assert reopened.begin(p['scene'], reversed(additive))
    assert [ticket.guid for ticket in hints.started] == ['shader', 'unused']


def test_corrupt_optional_cache_is_a_miss(hints):
    hints.cache.path.parent.mkdir()
    hints.cache.path.write_text('{broken', encoding='utf-8')
    cache = hints.create()
    assert cache.entries == {}
    assert not cache.begin(hints.paths['scene'], (hints.paths['scene'],))


def test_hint_check_is_independent_of_unrelated_catalog_size_and_reuses_record(hints):
    p, cache = hints.paths, hints.cache
    sources = []
    cache.record(p['scene'], (p['scene'],), ['shader'], 1,
                 lambda: sources.append('actual pipeline') or (p['script'],))
    cache.record(p['scene'], (p['scene'],), ['shader'], 1,
                 lambda: (_ for _ in ()).throw(AssertionError('Unchanged graph was not rebuilt')))
    get_meta = hints.database.get_meta_by_guid
    lookups = []
    hints.database.get_meta_by_guid = lambda guid: lookups.append(guid) or get_meta(guid)
    # A real registry may contain thousands of unrelated assets. Hint checks
    # query only the four published revisions in this actual graph receipt.
    assert cache.begin(p['scene'], (p['scene'],))
    assert set(lookups) == {'scene', 'script', 'shader', 'helper'}
    assert len(lookups) == 4 and sources == ['actual pipeline']
