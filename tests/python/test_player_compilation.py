import json
import runpy
import sys
from types import ModuleType, SimpleNamespace

from infernux.engine import player_compilation
from infernux.engine.player_compilation import PlayerCompilation
from infernux.engine.path_utils import resolved_path


def test_web_scene_warmup_without_desktop_worker_modules(monkeypatch, tmp_path):
    # The Web archive includes Future but omits the thread pool and subprocess.
    monkeypatch.setitem(sys.modules, "concurrent.futures", ModuleType("concurrent.futures"))
    monkeypatch.setitem(sys.modules, "subprocess", None)
    schedule = runpy.run_path(player_compilation.__file__)["PlayerCompilation"]
    path = resolved_path(tmp_path / "web")
    catalog = SimpleNamespace(resolve_scene=lambda guid: path)
    plans = [{"scene": "web", "graphics": [], "physics_gpu": False, "component_types": ["a"]}]
    compilation = schedule(None, catalog, plans, [{"type_guid": "a"}, {"type_guid": "b"}])
    compilation.pump()
    assert compilation.ready(path)
    assert compilation.warmup_records(path) == ({"type_guid": "a"},)
    compilation.close()


def test_player_compilation_prioritizes_requested_scene_and_shares_pipelines(monkeypatch, tmp_path):
    monkeypatch.delenv("_INFERNUX_PLAYER_DATA_ROOT", raising=False)
    queued = []
    completed = []
    native = SimpleNamespace(
        _prepare_startup_graphics=lambda document: queued.extend(json.loads(document)),
        _poll_startup_graphics=lambda: completed.copy(),
    )
    catalog = SimpleNamespace(resolve_scene=lambda guid: str(tmp_path / guid))
    plans = [
        {"scene": "first", "graphics": [{"shader": "first"}], "physics_gpu": False, "component_types": ["a"]},
        {"scene": "second", "graphics": [{"shader": "shared"}], "physics_gpu": True, "component_types": ["b"]},
        {"scene": "third", "graphics": [{"shader": "shared"}], "physics_gpu": False, "component_types": []},
    ]
    compilation = PlayerCompilation(native, catalog, plans, [{"type_guid": "a"}, {"type_guid": "b"}])
    first, second, third = (resolved_path(tmp_path / name) for name in ("first", "second", "third"))

    class Owner:
        pass

    owner = Owner()
    compilation.request(owner, second, urgent=True)
    compilation.pump()
    assert [item["shader"] for item in queued] == ["shared", "first"]
    completed.append(queued[0]["id"])
    compilation.pump()
    assert not compilation.ready(first)
    assert not compilation.ready(second)
    assert compilation.ready(third)
    compilation.physics_ready = True
    assert compilation.ready(second)
    assert compilation.warmup_records(first) == ({"type_guid": "a"},)
    assert compilation.warmup_records(second) == ({"type_guid": "b"},)


def test_post_passes_wait_for_their_scene_and_share_the_shader_read(monkeypatch, tmp_path):
    import infernux.lib

    # A desktop package with only ordinary fullscreen passes must not spin
    # up a compiler process or need the process cache on first run.
    monkeypatch.setenv("_INFERNUX_PLAYER_DATA_ROOT", str(tmp_path))
    queued, reads, done = [], [], []
    native = SimpleNamespace(
        _prepare_startup_graphics=lambda document: queued.extend(json.loads(document)),
        _poll_startup_graphics=lambda: list(done),
    )
    ticket = SimpleNamespace(complete=False)
    registry = SimpleNamespace(
        is_loaded=lambda guid: guid == "published",
        begin_load_shader_by_guid=lambda guid: reads.append(guid) or ticket,
        try_commit_asset_load=lambda t: t.complete,
    )
    monkeypatch.setattr(infernux.lib, "AssetRegistry", SimpleNamespace(instance=lambda: registry))
    catalog = SimpleNamespace(resolve_scene=lambda guid: str(tmp_path / guid))
    film = {"shader": "film", "preload_guid": "published"}
    ink = {"shader": "ink", "preload_guid": "ink-guid", "samples": 1}
    plans = [
        {"scene": "title", "graphics": [film], "physics_gpu": False, "component_types": []},
        {"scene": "field", "graphics": [film, ink, dict(ink, samples=4)], "physics_gpu": False,
         "component_types": []},
    ]
    compilation = PlayerCompilation(native, catalog, plans, [])
    title, field = (resolved_path(tmp_path / name) for name in ("title", "field"))

    class Owner:
        pass

    owner = Owner()
    compilation.pump()
    assert not queued and not reads
    compilation.request(owner, title, urgent=True)
    compilation.pump()
    assert [item["shader"] for item in queued] == ["film"]
    done.append(queued[0]["id"])
    compilation.pump()
    assert compilation.ready(title) and not compilation.ready(field)
    assert not reads
    compilation.request(owner, field, urgent=False)
    compilation.pump()
    compilation.pump()
    assert reads == ["ink-guid"] and len(queued) == 1
    ticket.complete = True
    compilation.pump()
    assert reads == ["ink-guid"]
    assert [item["samples"] for item in queued[1:]] == [1, 4]
    assert not compilation.ready(field)
    done.extend(item["id"] for item in queued[1:])
    compilation.pump()
    assert compilation.ready(field)
    compilation.close()


def test_post_passes_coexist_with_desktop_workers_and_cancelled_reads(monkeypatch, tmp_path):
    import infernux.lib

    native_work, workers, identities = [], [], []
    native = SimpleNamespace(
        _prepare_startup_graphics=lambda document: native_work.extend(json.loads(document)),
        _poll_startup_graphics=lambda: [item["id"] for item in native_work],
    )
    registry = SimpleNamespace(
        is_loaded=lambda guid: False,
        begin_load_shader_by_guid=lambda guid: guid,
        try_commit_asset_load=lambda guid: guid == "film",
    )
    monkeypatch.setattr(infernux.lib, "AssetRegistry", SimpleNamespace(instance=lambda: registry))

    def configure(schedule, entries):
        identities.extend(json.loads(entry)["shader"] for entry in entries)
        schedule._use_processes = True

    def launch(schedule, indices):
        workers.extend(schedule._pipelines[i]["shader"] for i in indices)
        schedule._running.update(indices)

    monkeypatch.setattr(PlayerCompilation, "_configure_process_cache", configure)
    monkeypatch.setattr(PlayerCompilation, "_launch", launch)
    catalog = SimpleNamespace(resolve_scene=lambda guid: str(tmp_path / guid))
    plans = [{"scene": key, "graphics": [recipe], "physics_gpu": False, "component_types": []}
             for key, recipe in (("map", {"shader": "film", "preload_guid": "film"}),
                                 ("world", {"shader": "ray"}),
                                 ("unused", {"shader": "off", "preload_guid": "off"}))]
    compilation = PlayerCompilation(native, catalog, plans, [])

    class Owner:
        pass

    owner = Owner()
    route, world, unused = (resolved_path(tmp_path / name) for name in ("map", "world", "unused"))
    compilation.request(owner, unused, urgent=False)
    compilation.pump()
    assert workers == identities == ["ray"]
    assert not native_work and compilation._shader_loads
    compilation.release(owner)
    compilation.pump()
    assert not compilation._shader_loads
    compilation.request(owner, route, urgent=True)
    compilation.pump()
    compilation.pump()
    assert workers == ["ray"] and [item["shader"] for item in native_work] == ["film"]
    assert compilation.ready(route) and not compilation.ready(world) and not compilation.ready(unused)
    compilation.close()
