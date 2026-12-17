"""The normal public request clock includes validation and preserves failed activation attempts."""
import json
from types import SimpleNamespace as S

import pytest

from infernux.engine import player_log
from infernux.scene import SceneManager, LoadSceneMode


class Service:
    _request_generation = 7
    _transaction_path = 'resolved.scene'
    _transaction_mode = 'single'

    def __init__(self, clock):
        self.clock = clock
        self.calls = []
        self.ready = False

    def request_load(self, path, **kwargs):
        self.clock.value += 70
        self.calls.append(('load', path, kwargs))
        return True

    def request_prepared_load(self, path, **kwargs):
        self.clock.value += 70
        self.calls.append(('prepare', path, kwargs))
        return True

    def activate_prepared_load(self):
        self.clock.value += 70
        return self.ready


@pytest.fixture
def requests(monkeypatch):
    clock = S(value=1000)
    service = Service(clock)
    lines = []
    monkeypatch.setenv('INFERNUX_PROFILE_STARTUP', '1')
    monkeypatch.setattr(player_log.time, 'perf_counter_ns', lambda: clock.value)
    monkeypatch.setattr(player_log, 'write_player_log', lines.append)
    def resolve(scene):
        clock.value += 40
        return 'resolved.scene'
    monkeypatch.setattr(SceneManager, '_resolve_load_path', staticmethod(resolve))
    monkeypatch.setattr(SceneManager, '_load_state', staticmethod(lambda: S(_runtime_scene_service=service)))
    return clock, service, lines


@pytest.mark.parametrize('entry,mode,kind,kwargs', [
    ('load_scene', LoadSceneMode.SINGLE, 'load', {}),
    ('wait_for_load_scene', LoadSceneMode.ADDITIVE, 'load_prepared', {'mode': 'additive'}),
    ('prepare_scene', LoadSceneMode.SINGLE, 'prepare', {'hold_for_activation': True}),
])
def test_public_request_clock_precedes_resolution_and_keeps_service_arguments(requests, entry, mode, kind, kwargs):
    clock, service, lines = requests
    assert getattr(SceneManager, entry)('Scene', mode)
    event = json.loads(lines[0].removeprefix('[SceneRequest] '))
    assert event == {'kind': kind, 'requested_ns': 1000, 'returned_ns': 1110,
                     'generation': 7, 'target': 'resolved.scene', 'mode': mode.value, 'accepted': True}
    assert service.calls[0][2] == kwargs


def test_rejected_and_accepted_activation_keep_their_actual_separate_entry_clocks(requests):
    clock, service, lines = requests
    assert not SceneManager.activate_prepared_scene()
    clock.value = 2000
    service.ready = True
    assert SceneManager.activate_prepared_scene()
    attempts = [json.loads(line.removeprefix('[SceneRequest] ')) for line in lines]
    assert [(item['requested_ns'], item['returned_ns'], item['accepted']) for item in attempts] == [
        (1000, 1070, False), (2000, 2070, True)]
    assert all(item['target'] == 'resolved.scene' and item['generation'] == 7 for item in attempts)


def test_profiling_disabled_does_not_write_a_request_log(requests, monkeypatch):
    _, service, lines = requests
    monkeypatch.delenv('INFERNUX_PROFILE_STARTUP')
    assert SceneManager.prepare_scene('Scene')
    assert service.calls and not lines


def test_initial_request_precedes_validation_and_keeps_publish_order(requests, monkeypatch):
    from infernux.engine.player_scene import PlayerSceneService

    clock, _, lines = requests
    calls = []
    service = PlayerSceneService()
    def validate(path):
        clock.value += 40
        return 'resolved.scene'
    def complete(**kwargs):
        clock.value += 70
        calls.append(('complete', kwargs))
        return True
    monkeypatch.setattr(service, '_validated_scene_path', validate)
    monkeypatch.setattr(service, '_new_transaction', lambda path: S(run_to_completion=complete))
    monkeypatch.setattr(service, '_log_transaction_timings', lambda *args, **kwargs: calls.append('timings'))
    monkeypatch.setattr(service, '_publish_completed_scene', lambda *args, **kwargs: calls.append('publish'))
    assert service.load_initial('Scene')
    event = json.loads(lines[0].removeprefix('[SceneRequest] '))
    assert event['kind'] == 'initial' and event['requested_ns'] == 1000 and event['returned_ns'] == 1110
    assert event['target'] == 'resolved.scene'
    assert calls == [('complete', {'raise_on_failure': False, 'on_tick': None}), 'timings', 'publish']
