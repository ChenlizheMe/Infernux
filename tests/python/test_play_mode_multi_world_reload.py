"""Play Mode script reload must publish to every World, not only the active one.

The editor prepares one transaction per World (authoring plus each runtime
World) and commits them under that World's scope. This test pins the coverage
without a native engine by substituting the scope object and the scene manager.
"""

from __future__ import annotations

import infernux.lib
from infernux.engine import play_mode


class _Scope:
    def __init__(self, identity, entered):
        self.identity = int(identity)
        self._entered = entered

    def __enter__(self):
        self._entered.append(('enter', self.identity))
        return self

    def __exit__(self, *exc_info):
        self._entered.append(('exit', self.identity))
        return False


class _Transaction:
    def __init__(self, identity, events):
        self.identity = int(identity)
        self.events = events
        self.had_live_targets = True
        self.recovered_count = 0

    def commit(self):
        self.events.append(('commit', self.identity))
        return {}

    def rollback(self):
        self.events.append(('rollback', self.identity))

    def finalize(self):
        self.events.append(('finalize', self.identity))


class _Batch:
    def __init__(self, identity, events):
        self.transaction = _Transaction(identity, events)
        self.members = ()


class _SceneManager:
    _authoring_runtime_world_id = 11
    _runtime_world_ids = [21, 31]


def test_reload_prepares_and_commits_each_world(monkeypatch):
    events = []
    entered = []

    class _FakeNative:
        @staticmethod
        def _RuntimeWorldScope(identity):
            return _Scope(identity, entered)

    monkeypatch.setattr(infernux.lib, '_Infernux', _FakeNative, raising=False)
    monkeypatch.setattr(play_mode, '_get_scene_manager', lambda: _SceneManager())

    manager = play_mode.PlayModeManager()
    manager._state = play_mode.PlayModeState.EDIT

    def scoped_prepare(revisions, *, replacing_scene=None, rebuild_helpers=False):
        assert entered and entered[-1][0] == 'enter'
        return _Batch(entered[-1][1], events)

    monkeypatch.setattr(manager, '_prepare_script_reload_current_world', scoped_prepare)

    batch = manager.prepare_script_reload_batch((object(),))
    prepared = [event[1] for event in entered if event[0] == 'enter']
    assert prepared == [11, 21, 31], prepared

    result = manager.commit_script_reload_batch(batch)
    assert result.success
    committed = [event[1] for event in events if event[0] == 'commit']
    assert committed == [11, 21, 31], committed


def test_cooked_imports_keep_package_precedence_and_read_mounted_bytes(tmp_path, monkeypatch):
    import py_compile
    from infernux.engine import project_context, platform_player_bootstrap
    from infernux.engine.runtime_worlds import ProjectModules
    from infernux.engine.script_source import prepare_module_code

    assets = tmp_path / 'Assets'
    package = assets / 'nested' / 'shared'
    package.mkdir(parents=True)
    source = assets / 'nested' / 'shared.py'
    source.write_text('value = 42', encoding='utf8')
    compiled = package / '__init__.pyc'
    py_compile.compile(str(source), cfile=str(compiled), doraise=True)
    archive = {str(compiled): compiled.read_bytes()}
    compiled.write_bytes(b'not the mounted version')
    monkeypatch.setenv('_INFERNUX_PLAYER_VFS_PROJECT_ROOT', str(tmp_path.resolve()))
    monkeypatch.setattr(project_context, 'get_project_script_roots', lambda: (assets,))
    from types import SimpleNamespace
    registry = SimpleNamespace(exists=archive.__contains__, read_all=archive.__getitem__)
    monkeypatch.setattr(platform_player_bootstrap, 'mounted_project_vfs', lambda path: registry)
    world = ProjectModules(-813, {})
    try:
        assert world._path('nested') == assets / 'nested'
        assert world._path('nested.shared') == compiled
        assert world._path('nested.unknown') is None
        assert world._player_dirs
        code = prepare_module_code('nested.shared', str(compiled))
        namespace = {}
        code.execute(namespace)
        assert namespace['value'] == 42
        from contextlib import nullcontext
        from infernux.components import script_loader, value_ownership
        monkeypatch.setattr(value_ownership, 'value_world', nullcontext)
        cooked = world.load('nested.shared')
        assert cooked.value == 42
        assert cooked not in script_loader._module_literal_defaults
        assert cooked.__infernux_reload_owner__ is not None
        editable = world.load_file('editable', source)
        assert editable in script_loader._module_literal_defaults
    finally:
        world.close()


def test_world_restore_releases_scope_between_slices_and_discards_in_owner(monkeypatch):
    from types import SimpleNamespace
    from infernux.engine import runtime_worlds
    from infernux.components import value_ownership

    events = []
    times = iter(range(30))
    monkeypatch.setattr(runtime_worlds, 'time', SimpleNamespace(perf_counter=lambda: next(times)))
    monkeypatch.setattr(infernux.lib._Infernux, '_RuntimeWorldScope', lambda i: _Scope(i, events))
    monkeypatch.setattr(value_ownership, 'value_world', lambda i: _Scope(i, events))

    def records():
        try:
            events.append('restored')
            yield
            return 'graph'
        finally:
            events.append('released')

    for cancel in (True, False):
        events.clear()
        work = runtime_worlds._prepare_world_components(17, records())
        next(work)
        assert events == [('enter', 17)] * 2 + ['restored'] + [('exit', 17)] * 2
        if cancel:
            work.close()
        else:
            result = []
            def consume():
                result.append((yield from work))
            assert list(consume()) == []
            assert result == ['graph']
        assert events.count('released') == 1
        assert events[5:10] == [('enter', 17)] * 2 + ['released'] + [('exit', 17)] * 2


def test_repeated_world_import_does_not_probe_the_source(monkeypatch):
    from types import ModuleType
    from infernux.engine.runtime_worlds import ProjectModules

    world = ProjectModules(-812, {})
    try:
        loaded = ModuleType("fixtures.words")
        loaded.label = "before"
        world.modules[loaded.__name__] = loaded

        def unexpected_probe(name):
            raise AssertionError(f"already published module was re-resolved: {name}")

        monkeypatch.setattr(world, "_path", unexpected_probe)
        namespace = {"__package__": world.prefix + ".fixtures"}
        assert world._import("words", namespace, fromlist=("label",), level=1) is loaded
        updated = ModuleType("fixtures.words")
        updated.label = "after"
        world.modules[updated.__name__] = updated
        assert world._import("fixtures.words", fromlist=("label",)) is updated
    finally:
        world.close()
