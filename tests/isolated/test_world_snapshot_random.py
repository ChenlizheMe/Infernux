"""World checkpoint RNG ownership without starting a renderer or physics solver."""
from types import SimpleNamespace
import random

import numpy as np
import pytest

from infernux.application import Application
from infernux.engine.runtime_worlds import ProjectModules
from infernux.lib import SceneManager
from infernux import world as world_api


@pytest.fixture
def random_worlds(tmp_path, monkeypatch):
    from infernux.engine import project_context

    monkeypatch.setattr(project_context, "get_project_script_roots", lambda: (str(tmp_path),))
    manager = SceneManager.instance()
    identities = [int(manager._begin_runtime_world()) for _ in range(2)]
    realms = [ProjectModules(identity, {}) for identity in identities]
    engine = SimpleNamespace(_world_runtimes={
        identity: SimpleNamespace(modules=realm, nn_random=None) for identity, realm in zip(identities, realms)
    })
    monkeypatch.setattr(Application, "_current_engine", classmethod(lambda cls: engine))
    host_py, host_np = random.getstate(), np.random.get_state()
    try:
        yield identities, realms
    finally:
        for realm in realms:
            realm.close()
        for identity in identities:
            manager._begin_runtime_world_retirement(identity)
            assert manager._retire_runtime_world_scenes(identity)
            assert manager._finish_runtime_world_retirement(identity)
        random.setstate(host_py)
        np.random.set_state(host_np)


def test_snapshot_restores_selected_private_random_without_touching_neighbor_or_host(random_worlds):
    identities, realms = random_worlds
    streams = [realm.load("random") for realm in realms]
    assert streams[0] is not streams[1] and all(stream is not random for stream in streams)
    for seed, stream in enumerate(streams, 174):
        stream.seed(seed)
        stream.gauss(0, 1)  # Include the Gaussian cache in addition to MT state.
    checkpoint_py, checkpoint_np = random.getstate(), np.random.get_state()
    payloads = [world_api._capture_python_world_state(identity) for identity in identities]
    expected = [(stream.random(), stream.gauss(0, 1)) for stream in streams]
    for stream in streams:
        stream.random()
    random.random()
    np.random.random()
    neighbor_state = streams[1].getstate()
    host_py, host_np = random.getstate(), np.random.get_state()

    # This is the per-selected-world restore used by a partial reset mask.
    world_api._restore_python_world_state(identities[0], payloads[0], restore_global_rng=False)

    assert (streams[0].random(), streams[0].gauss(0, 1)) == expected[0]
    assert streams[1].getstate() == neighbor_state
    assert random.getstate() == host_py
    actual_np = np.random.get_state()
    assert actual_np[0] == host_np[0] and actual_np[2:] == host_np[2:]
    np.testing.assert_array_equal(actual_np[1], host_np[1])

    # The all-worlds reset branch restores shared RNG once, but both private streams.
    for index, identity in enumerate(identities):
        world_api._restore_python_world_state(identity, payloads[index], restore_global_rng=index == 0)
    assert [(stream.random(), stream.gauss(0, 1)) for stream in streams] == expected
    assert random.getstate() == checkpoint_py
    actual_np = np.random.get_state()
    assert actual_np[0] == checkpoint_np[0] and actual_np[2:] == checkpoint_np[2:]
    np.testing.assert_array_equal(actual_np[1], checkpoint_np[1])


def test_snapshot_resolves_requested_realm_even_when_another_world_is_current(random_worlds):
    from infernux.lib import _Infernux

    identities, realms = random_worlds
    streams = [realm.load("random") for realm in realms]
    streams[0].seed(103)
    streams[1].seed(207)
    with _Infernux._RuntimeWorldScope(identities[1]):
        payload = world_api._capture_python_world_state(identities[0])
        expected = streams[0].random()
        streams[0].random()
        neighbor = streams[1].getstate()
        world_api._restore_python_world_state(identities[0], payload, restore_global_rng=False)
    assert streams[0].random() == expected
    assert streams[1].getstate() == neighbor


def test_checkpoint_does_not_import_an_unused_private_random_module(random_worlds):
    identities, realms = random_worlds
    payload = world_api._capture_python_world_state(identities[0])
    world_api._restore_python_world_state(identities[0], payload, restore_global_rng=False)
    assert "random" not in realms[0].modules
    assert "random" not in realms[1].modules


def test_project_module_named_random_is_not_treated_as_stdlib_rng(random_worlds, tmp_path):
    identities, realms = random_worlds
    (tmp_path / "random.py").write_text("counter = 3\n", encoding="utf-8")
    project_random = realms[0].load("random")
    payload = world_api._capture_python_world_state(identities[0])
    world_api._restore_python_world_state(identities[0], payload, restore_global_rng=False)
    assert project_random.counter == 3


@pytest.fixture
def nn_random_worlds(random_worlds, tmp_path):
    from infernux import nn
    from infernux.engine.project_context import using_project_root
    from infernux.nn._random import _default

    host_state = _default.get_state()
    try:
        with using_project_root(str(tmp_path)):
            yield random_worlds[0], nn
    finally:
        _default.set_state(host_state)


def test_nn_seed_and_eager_draws_are_world_private(nn_random_worlds):
    from infernux.lib import _Infernux
    from infernux.nn._random import _default

    identities, nn = nn_random_worlds
    assert nn.manual_seed(181) is _default
    host = _default.get_state().numpy().copy()
    with _Infernux._RuntimeWorldScope(identities[0]):
        explicit_stream = nn.manual_seed(317)
        before = nn.get_rng_state()
        expected = nn.rand(8).numpy().copy()
        after = nn.get_rng_state().numpy().copy()
    with _Infernux._RuntimeWorldScope(identities[1]):
        assert nn.manual_seed(317) is not explicit_stream
        np.testing.assert_array_equal(nn.rand(8).numpy(), expected)
        nn.rand(29)
    with _Infernux._RuntimeWorldScope(identities[0]):
        np.testing.assert_array_equal(nn.get_rng_state().numpy(), after)
        nn.set_rng_state(before)
        np.testing.assert_array_equal(nn.rand(8).numpy(), expected)
    np.testing.assert_array_equal(_default.get_state().numpy(), host)


@pytest.mark.parametrize("restore_global_rng", [False, True])
@pytest.mark.parametrize("initialize", [False, True])
def test_nn_snapshot_addresses_target_world_and_leaves_neighbor_and_host_untouched(
    nn_random_worlds, restore_global_rng, initialize,
):
    from infernux.lib import _Infernux
    from infernux.nn._random import _default

    identities, nn = nn_random_worlds
    if initialize:
        for seed, identity in enumerate(identities, 733):
            with _Infernux._RuntimeWorldScope(identity):
                nn.manual_seed(seed)
                nn.rand(3)
    # Capture/restore names A explicitly even while native execution is in B.
    with _Infernux._RuntimeWorldScope(identities[1]):
        payload = world_api._capture_python_world_state(identities[0])
    with _Infernux._RuntimeWorldScope(identities[0]):
        expected = nn.rand(8).numpy().copy()
        nn.rand(13)
    with _Infernux._RuntimeWorldScope(identities[1]):
        nn.rand(17)
        neighbor = nn.get_rng_state().numpy().copy()
        host = _default.get_state().numpy().copy()
        world_api._restore_python_world_state(
            identities[0], payload, restore_global_rng=restore_global_rng,
        )
        np.testing.assert_array_equal(nn.get_rng_state().numpy(), neighbor)
    with _Infernux._RuntimeWorldScope(identities[0]):
        np.testing.assert_array_equal(nn.rand(8).numpy(), expected)
    np.testing.assert_array_equal(_default.get_state().numpy(), host)


def test_nn_captured_plan_uses_execution_world_stream(nn_random_worlds):
    from infernux.lib import _Infernux
    from infernux.nn._random import _default

    identities, nn = nn_random_worlds

    class Noisy(nn.Module):
        def forward(self, values):
            return values + nn.rand(values.shape)

    model = Noisy()
    values = nn.zeros(8)
    host = _default.get_state().numpy().copy()
    with _Infernux._RuntimeWorldScope(identities[0]):
        nn.manual_seed(957)
        expected = model(values).numpy().copy()
        assert model._plan_for_call((values,)).random_layers
        after = nn.get_rng_state().numpy().copy()
    with _Infernux._RuntimeWorldScope(identities[1]):
        nn.manual_seed(957)
        np.testing.assert_array_equal(model(values).numpy(), expected)
        model(values)
    with _Infernux._RuntimeWorldScope(identities[0]):
        np.testing.assert_array_equal(nn.get_rng_state().numpy(), after)
        nn.manual_seed(957)
        np.testing.assert_array_equal(model(values).numpy(), expected)
    np.testing.assert_array_equal(_default.get_state().numpy(), host)


def test_nn_checkpoint_recompute_retains_original_stream_when_world_changes(nn_random_worlds):
    from infernux.lib import _Infernux
    from infernux.nn._random import _default

    identities, nn = nn_random_worlds
    host = _default.get_state().numpy().copy()
    values = nn.ones(8, requires_grad=True)
    with _Infernux._RuntimeWorldScope(identities[0]):
        nn.manual_seed(1181)
        output = nn.checkpoint(lambda x: x * nn.rand(x.shape), values)
        expected_gradient = output.numpy().copy()
        nn.rand(7)
        after = nn.get_rng_state().numpy().copy()
    with _Infernux._RuntimeWorldScope(identities[1]):
        nn.manual_seed(1297)
        neighbor = nn.get_rng_state().numpy().copy()
        output.sum().backward()
        np.testing.assert_array_equal(nn.get_rng_state().numpy(), neighbor)
    np.testing.assert_array_equal(values.grad.numpy(), expected_gradient)
    with _Infernux._RuntimeWorldScope(identities[0]):
        np.testing.assert_array_equal(nn.get_rng_state().numpy(), after)
    np.testing.assert_array_equal(_default.get_state().numpy(), host)
