"""Real multi-scene Play/Stop, with no window or GPU device."""
from pathlib import Path
import json
import sys
import time


def check(case, root):
    from infernux.core.assets import AssetManager
    from infernux.debug import DebugConsole
    from infernux.engine.deferred_task import DeferredTaskRunner
    from infernux.engine.engine import Engine
    from infernux.engine.interaction import EditorInteractionCore, SelectionDomain
    from infernux.engine.preferences_store import PreferencesStore
    from infernux.engine.scene_manager import SceneFileManager
    from infernux.lib import LogLevel, PhysicsBackend, RuntimeMode, SceneManager, _Infernux

    (root / 'Assets').mkdir(parents=True)
    (root / 'ProjectSettings').mkdir()
    PreferencesStore()._path = str(root / 'preferences.json')
    engine = Engine(LogLevel.Warn, RuntimeMode.Headless)
    runner = DeferredTaskRunner.instance()
    details = {'case': case, 'samples': []}

    def advance(probe):
        deadline = time.monotonic() + 15.0
        while not probe():
            assert time.monotonic() < deadline, 'Headless operation did not finish'
            engine.tick(0.0)

    try:
        engine.init_headless(str(root), gpu=False)
        native = engine.get_native_engine()
        assert not native.has_renderer and not native.has_gpu_compute
        manager = SceneManager.instance()
        files = SceneFileManager.instance()
        core = EditorInteractionCore.instance()
        core.panels.register_selection_authority('hierarchy', (SelectionDomain.SCENE_OBJECT,))
        paths = []
        for name, count in [('A', 50), ('B', 75)]:
            scene = manager.create_scene(name)
            if name == 'B' and case == 'mixed_load':
                scene._set_authoring_physics_backend(PhysicsBackend.GPU)
            for index in range(count):
                obj = scene.create_game_object(f'{name}-object-{index}')
                if index == 0:
                    body = obj.add_component('Rigidbody')
                    body.is_kinematic = True
                    obj.add_component('BoxCollider')
            path = root / f'Assets/{name}.scene'
            path.write_text(scene.serialize_asset(), encoding='utf-8')
            manager.unload_scene(scene)
            imported = AssetManager.import_asset(str(path), database=engine.get_asset_database())
            assert imported, imported.error
            paths.append(path)
        assert files.open_scene(str(paths[0]), discard_changes=True)
        advance(lambda: not files.is_loading)
        assert files.open_scene_additive(str(paths[1]))
        advance(lambda: not files.is_loading)
        if case == 'mixed_load':
            assert manager.scene_count == 1
            assert manager.get_active_scene().name == 'A'
            assert manager.get_active_scene().physics_backend == PhysicsBackend.CPU
            errors = [entry.message for entry in DebugConsole.instance().get_filtered_entries(
                show_logs=False, show_warnings=False)]
            assert any('Cannot load B.scene' in message for message in errors), errors
            assert not native.has_gpu_compute
            details.update(passed=True, rejected=True, errors=errors)
            return
        assert manager.scene_count == 2
        scenes = tuple(manager.get_scene(name) for name in ('A', 'B'))
        if case == 'mixed_play':
            scenes[1]._set_authoring_physics_backend(PhysicsBackend.GPU)
        originals = tuple(scene.serialize_asset() for scene in scenes)
        file_bytes = tuple(path.read_bytes() for path in paths)
        backends = tuple(scene.physics_backend for scene in scenes)
        play = engine.get_play_mode_manager()
        active = scenes[0 if case == 'active_a' else 1]
        assert files.activate_loaded_scene(active)
        selected_ids = [scene.find(f'{scene.name}-object-0').id for scene in scenes]
        core.selection.replace_scene_objects(selected_ids, owner_id='hierarchy',
            primary_object_id=selected_ids[1], anchor_object_id=selected_ids[0], record_history=False)
        selection = core.selection.snapshot
        documents = tuple(core.documents.require(files.document_id_for_scene(scene)) for scene in scenes)
        revisions = tuple((doc.revision, doc.saved_revision, doc.state) for doc in documents)
        details['before_dirty'] = [doc.is_dirty for doc in documents]

        import gc
        gc_enabled = gc.isenabled()
        for repeat in range(1 if case == 'mixed_play' else 3):
            requested = time.perf_counter()
            accepted = play.enter_play_mode()
            assert accepted is (case != 'mixed_play')
            advance(lambda: not runner.is_busy)
            elapsed = (time.perf_counter() - requested) * 1000.0
            if case == 'mixed_play':
                assert play.is_edit_mode and not manager._runtime_world_ids
                errors = [entry.message for entry in DebugConsole.instance().get_filtered_entries(
                    show_logs=False, show_warnings=False)]
                assert any('physics backend' in message for message in errors), errors
                assert not native.has_gpu_compute
                details.update(rejected=True, errors=errors, rejected_ms=elapsed)
                break
            assert play.is_playing
            assert gc.isenabled() == gc_enabled
            identities = manager._runtime_world_ids
            assert len(identities) == 1
            with _Infernux._RuntimeWorldScope(int(identities[0])):
                clones = tuple(manager.get_scene(name) for name in ('A', 'B'))
                assert all(clone is not author for clone, author in zip(clones, scenes))
                assert {int(clone._runtime_world_id) for clone in clones} == {int(identities[0])}
                assert manager.get_active_scene().name == active.name
                assert all(clone.physics_backend == PhysicsBackend.CPU for clone in clones)
                clones[0].find('A-object-0').name = 'Runtime mutation'
            assert core.selection.snapshot == selection
            assert set(selected_ids) <= play.play_object_id_map.keys()
            entered = play.last_transition_timings_ms
            requested = time.perf_counter()
            assert play.exit_play_mode()
            advance(lambda: not runner.is_busy)
            stopped_ms = (time.perf_counter() - requested) * 1000.0
            assert play.is_edit_mode and not manager._runtime_world_ids
            assert manager.get_active_scene() is active
            assert tuple(manager.get_scene(name) for name in ('A', 'B')) == scenes
            assert core.selection.snapshot == selection
            assert not engine._world_runtimes
            details['samples'].append({'enter_ms': elapsed, 'stop_ms': stopped_ms,
                                       'enter': entered, 'stop': play.last_transition_timings_ms})
        assert tuple(scene.physics_backend for scene in scenes) == backends
        assert tuple(scene.serialize_asset() for scene in scenes) == originals
        assert tuple(path.read_bytes() for path in paths) == file_bytes
        assert tuple((doc.revision, doc.saved_revision, doc.state) for doc in documents) == revisions
        details['after_dirty'] = [doc.is_dirty for doc in documents]
        assert not native.has_renderer and not native.has_gpu_compute
        details['passed'] = True
    finally:
        runner.cancel()
        engine.exit()
        if details.get('passed'):
            (root / 'result.json').write_text(json.dumps(details, indent=2), encoding='utf-8')


if __name__ == '__main__':
    check(sys.argv[1], Path(sys.argv[2]).resolve())
