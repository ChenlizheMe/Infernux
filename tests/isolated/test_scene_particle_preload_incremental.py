"""Late particle shaders extend the load plan without discarding independent IO."""
from concurrent.futures import Future
from types import SimpleNamespace as S

import pytest

from infernux import lib
from infernux.engine import runtime_scene_transaction as runtime


@pytest.fixture
def preload(monkeypatch):
    clock = S(value=0.0)
    monkeypatch.setattr(runtime, 'time', S(perf_counter=lambda: clock.value))
    calls, tickets, publications = [], {}, []
    def schedule(kind, guid, **kwargs):
        clock.value += .02
        calls.append((kind, guid))
        ticket = S(guid=guid, resource_type=getattr(lib.ResourceType, kind), complete=False, committed=False)
        tickets[guid] = ticket
        return ticket
    def publish(ticket):
        publications.append(ticket.guid)
        ticket.committed = True
        return True
    database = S(get_path_from_guid=lambda guid: 'asset/' + guid,
                 find_shader_path_by_id=lambda shader, stage: 'shader/' + shader,
                 get_guid_from_path=lambda path: path.split('/')[-1])
    registry = S(get_asset_database=lambda: database, try_commit_asset_load=publish,
                 is_loaded=lambda guid: guid in publications)
    for kind in ('Material', 'PhysicMaterial', 'Audio', 'Mesh', 'Shader'):
        setattr(registry, 'begin_load_' + {'PhysicMaterial': 'physic_material'}.get(kind, kind.lower()) + '_by_guid',
                lambda guid, _kind=kind, **kwargs: schedule(_kind, guid, **kwargs))
    monkeypatch.setattr(lib, 'AssetRegistry', S(instance=lambda: registry))
    load = runtime.SceneDocumentTransaction(S(), path='candidate.scene', native_engine=S(has_renderer=True))
    load._resource_dependencies = (('existing', 'Shader'), ('material', 'Material'),
                                   ('audio', 'Audio'), ('mesh', 'Mesh'))
    cancelled = []
    linked = S(cancel=lambda: cancelled.append(True))
    def particles(shaders):
        future = Future()
        future.set_result(([], shaders, ('texture',)))
        load._particle_preload = future
    return S(load=load, calls=calls, tickets=tickets, publications=publications, registry=registry,
             linked=linked, cancelled=cancelled, particles=particles)


@pytest.mark.parametrize('bounded', [False, True])
def test_late_particle_shaders_keep_existing_io_and_linked_preparation(preload, bounded):
    f = preload
    f.load._start_asset_preloads(prefer_published=True, bounded=bounded)
    original = tuple(f.load._asset_load_tickets)
    f.load._linked_shader_preload_started = True
    f.load._linked_shader_ticket = f.linked
    f.particles(['particle_b', 'particle_a', 'particle_a'])
    assert not f.load._poll_particle_preload(admit=not bounded)
    while not f.load._schedule_pending_asset_preloads(bounded=bounded):
        pass
    assert not f.cancelled and f.load._linked_shader_ticket is f.linked
    assert all(any(ticket is item for item in f.load._asset_load_tickets) for ticket in original)
    assert sorted(f.calls) == sorted([('Shader', 'existing'), ('Shader', 'particle_a'), ('Shader', 'particle_b'),
                                      ('Material', 'material'), ('Audio', 'audio'), ('Mesh', 'mesh')])
    assert f.load._particle_texture_guids == ('texture',)
    for ticket in f.load._asset_load_tickets:
        ticket.complete = ticket.guid not in {'particle_a', 'particle_b'}
    assert not f.load._poll_asset_preloads()
    assert 'material' not in f.publications and {'mesh', 'audio'} <= set(f.publications)
    f.tickets['particle_a'].complete = f.tickets['particle_b'].complete = True
    while not f.load._poll_asset_preloads():
        pass
    assert f.publications.index('particle_a') < f.publications.index('material')
    assert f.publications.index('particle_b') < f.publications.index('material')
    assert f.load.cancel()
    assert f.cancelled == [True] and not f.load._asset_load_tickets


def test_already_known_particle_shader_does_not_restart_or_reschedule(preload):
    f = preload
    f.load._start_asset_preloads()
    original = tuple(f.load._asset_load_tickets)
    f.load._linked_shader_preload_started = True
    f.load._linked_shader_ticket = f.linked
    f.particles(['existing', 'existing'])
    assert f.load._poll_particle_preload(admit=False)
    assert tuple(f.load._asset_load_tickets) == original and len(f.calls) == 4
    assert not f.cancelled and f.load._linked_shader_ticket is f.linked


def test_real_asset_supersession_still_restarts_the_original_plan(preload):
    f = preload
    f.load._start_asset_preloads()
    f.load._linked_shader_preload_started = True
    f.load._linked_shader_ticket = f.linked
    f.tickets['existing'].complete = True
    def superseded(ticket):
        raise lib.AssetLoadSuperseded('External shader edit')
    f.registry.try_commit_asset_load = superseded
    assert not f.load._poll_asset_preloads()
    assert f.cancelled == [True] and f.load._linked_shader_ticket is None
    assert len(f.calls) == 8


def test_invalid_shader_is_reported_once_while_other_assets_finish(preload, monkeypatch):
    from infernux.core import asset_load_reporting

    f = preload
    f.load._start_asset_preloads()
    f.tickets['existing'].complete = True
    publish = f.registry.try_commit_asset_load
    reports = []
    def commit(ticket):
        if ticket is f.tickets['existing']:
            raise ValueError('Invalid shader')
        return publish(ticket)
    f.registry.try_commit_asset_load = commit
    monkeypatch.setattr(asset_load_reporting, 'report_asset_load_error', lambda path, error: reports.append(path))

    assert not f.load._poll_asset_preloads()
    for ticket in f.tickets.values():
        ticket.complete = True
    assert f.load._poll_asset_preloads()
    assert reports == ['asset/existing']
    assert 'material' in f.publications


def test_sync_takeover_keeps_prepared_resources_and_linked_programs(preload, monkeypatch):
    f = preload
    f.load._state = runtime.SceneDocumentTransactionState.RESOURCE_PREFLIGHTING
    f.load._start_asset_preloads()
    for ticket in f.tickets.values():
        ticket.complete = True
    f.linked.committed = True
    f.load._linked_shader_preload_started = True
    f.load._linked_shader_ticket = f.linked
    # Stop at publication; this fixture supplies assets, not a Scene document.
    monkeypatch.setattr(f.load, '_finish_resource_preflight',
                        lambda: setattr(f.load, '_state', runtime.SceneDocumentTransactionState.COMPLETED))
    monkeypatch.setattr(runtime, '_pump_inline_jobs', lambda budget: 0)
    assert f.load.run_to_completion()
    assert len(f.calls) == 4 and not f.cancelled
    assert sorted(f.publications) == ['audio', 'existing', 'material', 'mesh']
