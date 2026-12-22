"""Normal Single opens consume preloaded Worlds without a second disk transaction."""
from types import SimpleNamespace as S
import os
import subprocess
import sys

import pytest

from infernux.engine.interaction import DocumentRegistry, DocumentState
from infernux.engine.scene_manager import SceneFileManager


@pytest.fixture
def resident_editor(monkeypatch, tmp_path):
    import infernux.lib as native_module
    from infernux.engine.interaction import previews
    from infernux.gizmos import collector

    scenes = [S(world_id=i, name=f'Scene{i}') for i in (101, 102, 103)]

    class Native:
        active = scenes[0]

        @property
        def scene_count(self):
            return len(scenes)

        def get_scene_at(self, index):
            return scenes[index]

        def get_scene_by_world_id(self, identity):
            return next((scene for scene in scenes if scene.world_id == identity), None)

        def get_active_scene(self):
            return self.active

        def set_active_scene(self, scene):
            self.active = scene

        def unload_scene(self, scene):
            assert scene is not self.active
            scenes.remove(scene)

    native = Native()
    monkeypatch.setattr(native_module, 'SceneManager', S(instance=lambda: native))
    monkeypatch.setattr(previews, 'close_editor_previews', lambda: None)
    monkeypatch.setattr(collector, 'notify_scene_changed', lambda: None)
    previous_registry, previous_manager = DocumentRegistry._instance, SceneFileManager._instance
    try:
        registry = DocumentRegistry()
        manager = SceneFileManager()
        paths = {}
        for scene in scenes:
            path = tmp_path / f'{scene.name}.scene'
            path.write_text('{}', encoding='utf-8')
            paths[f'guid-{scene.world_id}'] = str(path.resolve())
        manager.set_asset_database(S(
            get_guid_from_path=lambda path: next((guid for guid, value in paths.items() if value == path), ''),
            get_path_from_guid=lambda guid: paths.get(guid, ''),
            clear_runtime_load_failure=lambda _: None,
            get_import_error=lambda _: '',
        ))
        manager._current_scene_path = paths['guid-101']
        original = manager._replace_scene_document(
            kind='scene', resource_path=paths['guid-101'], title='Original', dirty=False)
        registry.attach_view(original.document_id, 'game_view')
        for scene in scenes[1:]:
            manager.register_loaded_scene(scene, paths[f'guid-{scene.world_id}'])
        target = scenes[1]
        document = registry.require(manager.document_id_for_scene(target))
        document.durable_file_state = baseline = object()
        retired, disk, callbacks = [], [], []
        monkeypatch.setattr(manager, '_can_replace_scene', lambda: not manager.is_loading)
        monkeypatch.setattr(manager, '_is_play_mode', lambda: False)
        monkeypatch.setattr(manager, '_is_under_assets', lambda _: True)
        monkeypatch.setattr(manager, '_save_camera_state', lambda _: None)
        monkeypatch.setattr(manager, '_restore_camera_state', lambda _: None)
        monkeypatch.setattr(manager, '_remember_last_scene', lambda _: None)
        monkeypatch.setattr(manager, '_prepare_native_scene_swap', lambda: callbacks.append('retire-views'))
        monkeypatch.setattr(manager, '_retire_scene_history', lambda ids: retired.extend(ids))
        monkeypatch.setattr(manager, '_notify_scene_changed', lambda: callbacks.append('changed'))
        monkeypatch.setattr(manager, '_create_open_scene_transaction', lambda path: (
            disk.append(path) or S(start=lambda: None)))
        yield S(manager=manager, registry=registry, native=native, scenes=scenes,
                target=target, document=document, baseline=baseline, paths=paths,
                retired=retired, disk=disk, callbacks=callbacks, original=original)
    finally:
        SceneFileManager._instance, DocumentRegistry._instance = previous_manager, previous_registry


def test_normal_single_open_reuses_target_and_retires_other_worlds(resident_editor):
    state = resident_editor
    files = state.manager
    departing = set(files._scene_history_owners(files.loaded_scene_document_ids())) - {state.document.stable_id}
    assert files.open_scene(state.paths['guid-102'])
    assert state.native.active.world_id == 101 and len(state.scenes) == 3
    assert state.callbacks == []  # The UI command does not mutate Worlds mid-frame.
    files.poll_deferred_load()
    assert state.disk == []
    assert state.scenes == [state.target]
    assert state.native.active is state.target
    assert state.registry.document_for_view('game_view') is state.document
    assert files._last_loaded_file_state is state.baseline
    assert set(state.retired) == departing
    assert state.document.stable_id not in state.retired
    assert not files.is_loading and files.last_scene_load['status'] == 'loaded'


@pytest.mark.parametrize('state', ['dirty', 'conflict', 'unloaded'])
def test_resident_changed_after_request_uses_normal_disk_transaction(resident_editor, state):
    sample = resident_editor
    assert sample.manager.open_scene(sample.paths['guid-102'])
    if state == 'dirty':
        sample.registry.mark_changed(sample.document.document_id)
    elif state == 'conflict':
        sample.document.state = DocumentState.CONFLICT
    else:
        sample.scenes.remove(sample.target)
    sample.manager.poll_deferred_load()
    assert sample.disk == [sample.paths['guid-102']]
    assert sample.native.active.world_id == 101
    assert sample.retired == []


def test_explicit_reload_and_discard_open_require_disk(resident_editor):
    sample = resident_editor
    files = sample.manager
    assert files.reload_current_scene()
    files.poll_deferred_load()
    assert sample.disk == [sample.paths['guid-101']]
    files._scene_transaction = None
    files._scene_transaction_path = None
    assert files.open_scene(sample.paths['guid-102'], discard_changes=True)
    files.poll_deferred_load()
    assert sample.disk == [sample.paths['guid-101'], sample.paths['guid-102']]
    assert len(sample.scenes) == 3 and sample.retired == []


def test_published_native_target_keeps_world_objects_and_document(tmp_path):
    from tests.isolated import engine_python_path

    child = subprocess.run(
        [sys.executable, '-X', 'faulthandler', '-c',
         'from pathlib import Path; from tests.isolated.test_editor_resident_single_open import '
         '_native_resident_single_open; import sys; _native_resident_single_open(Path(sys.argv[1]))', str(tmp_path)],
        env=dict(os.environ, PYTHONPATH=engine_python_path()), capture_output=True,
        text=True, encoding='utf-8', errors='replace', timeout=60,
    )
    assert child.returncode == 0, child.stdout + child.stderr


def _native_resident_single_open(project):
    from infernux.core.assets import AssetManager
    from infernux.engine.engine import Engine
    from infernux.lib import LogLevel, RuntimeMode, SceneManager

    (project / 'Assets').mkdir()
    (project / 'ProjectSettings').mkdir()
    engine = Engine(LogLevel.Warn, RuntimeMode.Headless)
    try:
        engine.init_headless(str(project), gpu=False)
        assert not engine.get_native_engine().has_renderer
        native = SceneManager.instance()
        files = SceneFileManager.instance()
        paths = []
        for name in ('Original', 'Prepared'):
            scene = native.create_scene(name)
            scene.create_game_object(name + ' object')
            path = project / 'Assets' / (name + '.scene')
            path.write_text(scene.serialize_asset(), encoding='utf-8')
            native.unload_scene(scene)
            imported = AssetManager.import_asset(str(path), database=engine.get_asset_database())
            assert imported, imported.error
            paths.append(str(path))

        def finish():
            import time
            deadline = time.monotonic() + 15
            while files.is_loading:
                assert time.monotonic() < deadline
                engine.tick(0)

        assert files.open_scene(paths[0], discard_changes=True)
        finish()
        assert files.open_scene_additive(paths[1])
        finish()
        target = native.get_active_scene()
        world_id = target.world_id
        marker = target.find('Prepared object')
        document_id = files.document_id_for_scene(target)
        files.activate_loaded_scene(native.get_scene('Original'))
        assert native.scene_count == 2
        files._create_open_scene_transaction = lambda _: (_ for _ in ()).throw(
            AssertionError('A published clean target must not create a disk transaction'))
        assert files.open_scene(paths[1])
        finish()
        assert native.scene_count == 1
        assert native.get_active_scene() is target
        assert target.world_id == world_id and target.find('Prepared object') is marker
        assert files.document_id == document_id
    finally:
        engine.exit()
