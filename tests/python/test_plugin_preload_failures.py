"""A real installed package never reports success after preload discovery fails."""
import json
from pathlib import Path
import sys

import pytest

from infernux.engine import player_package_native
from infernux.plugins import InxPackage, PluginManager
from infernux.plugins.preload import _ensure_script_guid
from infernux.version import ENGINE_COMPATIBILITY_VERSION


def test_player_startup_and_preloads_do_not_import_editor_services(tmp_path, monkeypatch):
    root = tmp_path / "Player"
    (root / "Assets").mkdir(parents=True)
    (root / "ProjectSettings").mkdir()
    source = root / "Assets/PlayerBoot.py"
    source.write_text(
        "from pathlib import Path\n"
        "from infernux.lifecycle import InxPreload\n"
        "class PlayerBoot(InxPreload):\n"
        "    def preload(self, context):\n"
        "        Path(context.project_root, 'player-ready.txt').write_text('ready')\n",
        encoding="utf-8",
    )
    _ensure_script_guid(str(source), str(root))
    for name in ("infernux.engine.resources_manager", "infernux.engine._play_mode_serialization",
                 "infernux.engine.reload.components"):
        monkeypatch.setitem(sys.modules, name, None)
    manager = PluginManager.startup(str(root), runtime=True)
    try:
        assert (root / "player-ready.txt").read_text() == "ready"
        assert not manager.preloads.failures
        assert manager.preloads._owns_reload
    finally:
        manager.shutdown()


@pytest.fixture
def package_project(tmp_path, monkeypatch):
    assert not player_package_native.using_test_backend()
    root = tmp_path / 'Project'
    (root / 'Assets').mkdir(parents=True)
    (root / 'ProjectSettings').mkdir()
    monkeypatch.setenv('INFERNUX_PACKAGE_CACHE_ROOT', str(tmp_path / 'cache'))
    manager = PluginManager(str(root))

    def install(reference, sources):
        source = tmp_path / ('source-' + reference.replace('/', '-'))
        source.mkdir()
        (source / 'inx_package.json').write_text(json.dumps({
            'reference': reference, 'version': '1.0.0', 'engine': '==' + ENGINE_COMPATIBILITY_VERSION,
        }), encoding='utf-8')
        for name, content in sources.items():
            path = source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding='utf-8')
        archive = InxPackage.export_source(str(source), str(source.with_suffix('.inxpkg')))
        return manager.install_package(archive.package_path, install_dependencies=False)

    try:
        yield root, manager, install
    finally:
        manager.shutdown()


GOOD_SOURCE = '''from infernux.lifecycle import InxPreload
class Startup(InxPreload):
    def preload(self, context):
        self.ready = True
'''
FAILURES = {
    'import': "raise RuntimeError('preload-import-rejected')\n" + GOOD_SOURCE,
    'syntax': GOOD_SOURCE + '\ndef invalid(:\n',
    'body': GOOD_SOURCE.replace('self.ready = True', "raise RuntimeError('preload-body-rejected')"),
    'constructor': GOOD_SOURCE + "    def __init__(self):\n        raise RuntimeError('preload-constructor-rejected')\n",
}


@pytest.mark.parametrize('failure', list(FAILURES))
def test_installed_package_failure_is_reported_and_repair_clears_diagnostics(package_project, failure):
    root, manager, install = package_project
    state = install('test/preload-failure', {'runtime/startup.py': FAILURES[failure]})
    assert not state.loaded
    assert state.error
    assert ('SyntaxError' if failure == 'syntax' else 'preload-' + failure + '-rejected') in state.error
    for _ in range(2):
        manager.reload_all()
        state = manager.states['test/preload-failure']
        assert not state.loaded and state.error
    source = root / 'Packages/test/preload-failure/runtime/startup.py'
    source.write_text(GOOD_SOURCE, encoding='utf-8')
    state = manager.reload('test/preload-failure')
    assert state.loaded and not state.error
    assert len(state.lifecycle) == 1 and state.lifecycle[0]['loaded']
    assert not manager.preloads.failures


def test_unchanged_syntax_failure_survives_declaration_catalog_cache(package_project):
    _root, manager, install = package_project
    install('test/invalid-syntax', {'runtime/startup.py': FAILURES['syntax']})
    assert manager.preloads.failures
    for _ in range(2):
        manager.reload_all()
        assert manager.preloads.failures
        assert any('SyntaxError' in error for error in manager.preloads.failures.values())


def test_package_failure_does_not_poison_healthy_or_resource_only_packages(package_project):
    _root, manager, install = package_project
    install('test/broken', {'runtime/startup.py': FAILURES['import']})
    install('test/healthy', {'runtime/startup.py': GOOD_SOURCE})
    install('test/resources', {'runtime/data.txt': 'ready'})
    for refresh in (lambda: None, manager.reload_all):
        refresh()
        broken, healthy, resources = (manager.states['test/' + name] for name in ('broken', 'healthy', 'resources'))
        assert not broken.loaded and 'preload-import-rejected' in broken.error
        assert healthy.loaded and not healthy.error and len(healthy.lifecycle) == 1
        assert resources.loaded and not resources.error and not resources.lifecycle


def test_catch_up_publishes_failure_even_when_no_lifecycle_was_created(package_project):
    root, manager, install = package_project
    state = install('test/catchup', {'runtime/data.txt': 'ready'})
    assert state.loaded
    source = root / 'Packages/test/catchup/runtime/startup.py'
    source.write_text(FAILURES['import'], encoding='utf-8')
    _ensure_script_guid(str(source), str(root))
    assert manager.catch_up_preloads() == ()
    state = manager.states['test/catchup']
    assert not state.loaded and 'preload-import-rejected' in state.error
    source.write_text(GOOD_SOURCE, encoding='utf-8')
    state = manager.reload('test/catchup')
    assert state.loaded and not state.error and len(state.lifecycle) == 1


def test_catch_up_activates_dependencies_once_and_isolates_failed_sources(package_project):
    root, manager, _install = package_project
    library = root / 'StartupLibrary'
    library.mkdir()
    (library / 'PublishedStartupLibrary.py').write_text('value = 19\n', encoding='utf-8')
    sources = {
        'AAStartupLibrary': '''from infernux.lifecycle import InxPreload
from pathlib import Path
import sys
class AAStartupLibrary(InxPreload):
    def preload(self, context):
        root = str(Path(context.project_root) / 'StartupLibrary')
        sys.path.insert(0, root)
        __import__('PublishedStartupLibrary')
        context.add_cleanup(lambda: sys.modules.pop('PublishedStartupLibrary', None))
''',
        'StartupProvider': '''from infernux.lifecycle import InxPreload
class StartupProvider(InxPreload):
    ready = False
    calls = 0
    def preload(self, context):
        type(self).calls += 1
        type(self).ready = True
''',
        'StartupConsumer': '''from infernux.lifecycle import InxPreload
from StartupProvider import StartupProvider
class StartupConsumer(InxPreload):
    def preload(self, context):
        assert StartupProvider.ready and StartupProvider.calls == 1
        self.ready = True
''',
        'StartupBroken': FAILURES['body'],
        'StartupHealthy': GOOD_SOURCE,
        'ZZStartupLibraryConsumer': '''from infernux.lifecycle import InxPreload
from PublishedStartupLibrary import value
class ZZStartupLibraryConsumer(InxPreload):
    def preload(self, context):
        assert value == 19
        self.ready = True
''',
    }
    for name, source in sources.items():
        path = root / 'Assets' / (name + '.py')
        path.write_text(source, encoding='utf-8')
        _ensure_script_guid(str(path), str(root))
    try:
        manager.catch_up_preloads()
        states = {Path(state.source_path).stem: state for state in manager.preloads.states.values()}
        assert states['StartupProvider'].loaded and states['StartupProvider'].instance.calls == 1
        assert states['StartupConsumer'].loaded and states['StartupConsumer'].instance.ready
        assert states['StartupHealthy'].loaded
        assert states['ZZStartupLibraryConsumer'].loaded and states['ZZStartupLibraryConsumer'].instance.ready
        assert any('preload-body-rejected' in error for error in manager.preloads.failures.values())
        manager.catch_up_preloads()
        assert states['StartupProvider'].instance.calls == 1
        assert manager.preloads.states[states['StartupConsumer'].identity] is states['StartupConsumer']
    finally:
        manager.preloads.unload_all()
        for name in sources:
            sys.modules.pop(name, None)
        sys.modules.pop('PublishedStartupLibrary', None)


def test_failed_reload_retires_live_service_and_reports_current_source(package_project):
    root, manager, install = package_project
    state = install('test/live-service', {'runtime/startup.py': GOOD_SOURCE})
    identity = state.lifecycle[0]['identity']
    original = manager.preloads.states[identity].instance
    source = root / 'Packages/test/live-service/runtime/startup.py'
    source.write_text(FAILURES['syntax'], encoding='utf-8')
    for _ in range(2):
        state = manager.reload('test/live-service')
        assert not state.loaded and 'SyntaxError' in state.error
        assert identity not in manager.preloads.states
        assert not state.lifecycle
    source.write_text(GOOD_SOURCE, encoding='utf-8')
    state = manager.reload('test/live-service')
    assert state.loaded and not state.error
    assert manager.preloads.states[identity].instance is not original


def test_reload_releases_shared_library_serializable_types(package_project):
    from infernux.components.serializable_object import get_serializable_class

    _root, manager, install = package_project
    reference = "test/serializable-provider"
    type_id = "tests.serializable_provider.options"
    state = install(reference, {
        "runtime/startup.py": """
from infernux.lifecycle import InxPreload
class Startup(InxPreload):
    def preload(self, context):
        context.own_python_library("runtime/serializable_provider")
        from serializable_provider import Options
        self.options = Options
""",
        "runtime/serializable_provider/__init__.py": f"""
from infernux.components import SerializableObject
class Options(SerializableObject):
    __serialized_type_id__ = {type_id!r}
""",
    })
    assert state.loaded and not state.error, state.error
    original = get_serializable_class(type_id)
    assert original is not None
    state = manager.reload(reference)
    assert state.loaded and not state.error, state.error
    current = get_serializable_class(type_id)
    assert current is not None and current is not original
    assert current.__module__ == original.__module__
    manager.uninstall(reference)
    assert get_serializable_class(type_id) is None
