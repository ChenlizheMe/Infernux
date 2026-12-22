"""Authoring queues and registry updates publish one complete current candidate."""

import pytest

from infernux.core.asset_reference_types import AssetReferenceType, AssetTypeRegistry
from infernux.core.assets import AssetManager
from infernux.core.animation_timeline import AnimationTimeline


@pytest.mark.parametrize("replace", [False, True])
def test_failed_alias_registration_preserves_the_complete_registry(replace):
    registry = AssetTypeRegistry()
    first = AssetReferenceType("First", "First", frozenset({".one"}), ("FIRST",), "first", aliases=("occupied",))
    second = AssetReferenceType("Second", "Second", frozenset({".two"}), ("SECOND",), "second", aliases=("original",))
    registry.register(first)
    if replace:
        registry.register(second)
    names = ("First", "Second", "original", "partial", "occupied", "OCCUPIED")
    baseline = registry.values(), tuple(registry.get(name) for name in names)
    candidate = AssetReferenceType(
        "Second", "New Second", frozenset({".new"}), ("SECOND",), "second", aliases=("partial", "OCCUPIED")
    )
    with pytest.raises(ValueError, match="belongs to both"):
        registry.register(candidate, replace=replace)
    assert (registry.values(), tuple(registry.get(name) for name in names)) == baseline
    assert registry.get("New Second") is None


@pytest.mark.parametrize("mode", ["replace", "next_flush", "cancel"])
def test_debounced_asset_save_writes_latest_resource(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(AssetManager, "_scheduled_saves", {})
    path = tmp_path / "Shared.animtimeline"
    older = AnimationTimeline(duration=2.0, file_path=str(path))
    newer = AnimationTimeline(duration=7.0, file_path=str(path))
    delay = 0.0 if mode == "next_flush" else 60.0
    if mode == "callback_then_asset":
        AssetManager.schedule_save(str(path), older.save, debounce_sec=delay)
    else:
        AssetManager.schedule_asset_save("animtimeline", str(path), older, debounce_sec=delay)
    if mode == "next_flush":
        assert not AssetManager.flush_scheduled_saves(str(path))
    if mode == "same":
        older.duration = 7.0
        newer = older
    AssetManager.schedule_asset_save("animtimeline", str(path), newer, debounce_sec=delay)
    if mode == "cancel":
        assert AssetManager.cancel_scheduled_save(str(path))
        assert not AssetManager.flush_scheduled_saves(str(path), force=True)
        assert not path.exists()
        return
    assert AssetManager.flush_scheduled_saves(str(path), force=mode != "next_flush")
    assert AnimationTimeline.load(str(path)).duration == 7.0
    assert not AssetManager.flush_scheduled_saves(str(path), force=True)


def test_idle_asset_inspector_does_not_resolve_filesystem_paths(monkeypatch):
    import infernux.core.assets as assets_module

    monkeypatch.setattr(AssetManager, "_scheduled_saves", {})
    monkeypatch.setattr(AssetManager, "_pending_document_write_records", {})

    def resolve_unexpectedly(_path):
        pytest.fail("An idle Inspector must not issue filesystem path queries")

    monkeypatch.setattr(assets_module, "path_key", resolve_unexpectedly)
    assert AssetManager.flush_scheduled_saves("Assets/Idle.mat") is False


def test_inspector_flush_retains_the_exact_pending_write_receipt(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from infernux.engine.path_utils import path_key

    path = str(tmp_path / "Pending.mat")
    ticket = object()
    monkeypatch.setattr(AssetManager, "_scheduled_saves", {})
    monkeypatch.setattr(AssetManager, "_pending_document_write_records", {
        path_key(path): [SimpleNamespace(ticket=ticket)],
    })
    assert AssetManager.flush_scheduled_saves(path) is ticket


def test_asset_inspector_and_logging_use_host_state_without_a_viewed_world(monkeypatch):
    from types import SimpleNamespace

    import infernux.lib as lib
    from infernux.application import Application
    from infernux.engine import runtime_dispatch

    runtime = SimpleNamespace(data_assets={}, epoch=object())
    engine = SimpleNamespace(_world_runtimes={2: runtime})
    manager = SimpleNamespace(_current_runtime_world_id=0, _authoring_runtime_world_id=1)
    monkeypatch.setattr(Application, "_current_engine", staticmethod(lambda: engine))
    monkeypatch.setattr(lib, "SceneManager", SimpleNamespace(instance=lambda: manager))

    assert AssetManager._runtime_data_asset_cache() is None
    assert runtime_dispatch.current_runtime_epoch() is runtime_dispatch._current_epoch

    manager._current_runtime_world_id = 2
    assert AssetManager._runtime_data_asset_cache() is runtime.data_assets
    assert runtime_dispatch.current_runtime_epoch() is runtime.epoch
