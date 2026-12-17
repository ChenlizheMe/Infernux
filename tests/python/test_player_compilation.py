import json
from types import SimpleNamespace

from infernux.engine.player_compilation import PlayerCompilation
from infernux.engine.path_utils import resolved_path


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
