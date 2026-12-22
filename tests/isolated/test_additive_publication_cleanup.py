"""Additive publication failures retire only their finalized candidate World."""
from types import SimpleNamespace

import pytest

from infernux.engine.interaction import DocumentKey, DocumentKind, DocumentRegistry
from infernux.engine.scene_manager import SceneFileManager


@pytest.mark.parametrize('failure', ['removed_guid', 'activation_callback', 'existing_document'])
def test_failed_additive_publication_restores_original_owner(monkeypatch, tmp_path, failure):
    import infernux.lib as native_module

    original = SimpleNamespace(world_id=101, name='Original')
    candidate = SimpleNamespace(world_id=102, name='Candidate')

    class NativeScenes:
        active = original
        scenes = [original, candidate]

        @property
        def scene_count(self):
            return len(self.scenes)

        def get_scene_at(self, index):
            return self.scenes[index]

        def get_active_scene(self):
            return self.active

        def set_active_scene(self, scene):
            self.active = scene

        def unload_scene(self, scene):
            assert scene is not self.active
            self.scenes.remove(scene)

    native = NativeScenes()
    monkeypatch.setattr(native_module, 'SceneManager', SimpleNamespace(instance=lambda: native))
    monkeypatch.setattr(native_module, '_pump_inline_jobs', lambda *_: None)
    previous_registry = DocumentRegistry._instance
    previous_manager = SceneFileManager._instance
    try:
        registry = DocumentRegistry()
        manager = SceneFileManager()
        source = str((tmp_path / 'Original.scene').resolve())
        destination = str((tmp_path / 'Candidate.scene').resolve())
        by_guid = {'original-guid': source, 'candidate-guid': destination}
        database = SimpleNamespace(
            get_guid_from_path=lambda path: next((guid for guid, value in by_guid.items() if value == path), ''),
            get_path_from_guid=lambda guid: by_guid.get(guid, ''),
        )
        manager.set_asset_database(database)
        owner = manager._replace_scene_document(
            kind='scene', resource_path=source, title='Original', dirty=False)
        manager._current_scene_path = source
        registry.attach_view(owner.document_id, 'scene_view')
        registry.attach_view(owner.document_id, 'game_view')
        baseline = object()
        manager._last_loaded_file_state = baseline
        failures = []
        monkeypatch.setattr(manager, '_scene_load_failed', lambda path, error: failures.append((path, error)))

        existing = None
        inspector = object()
        if failure == 'existing_document':
            existing, _ = registry.open_or_create(
                DocumentKey.asset(DocumentKind.SCENE, 'candidate-guid'), 'Candidate',
                resource_path=destination, controller=inspector)
            registry.attach_view(existing.document_id, 'project_inspector')

        def scene_changed():
            for view_id in ('scene_view', 'game_view'):
                registry.attach_view(manager.document_id, view_id)
            if native.active is candidate:
                raise RuntimeError('publication callback failed')

        manager.set_on_scene_changed(scene_changed)
        if failure == 'removed_guid':
            del by_guid['candidate-guid']
        manager._additive_scene_transaction = SimpleNamespace(
            succeeded=True, _scene=candidate, poll=lambda: True,
            file_state=object(), document_reconciliation_count=0, content_reconciliation_count=0)
        manager._additive_scene_transaction_path = destination
        manager._additive_scene_transaction_guid = 'candidate-guid'

        manager.poll_deferred_load()

        assert failures and ('no longer registered' if failure == 'removed_guid' else 'callback failed') in failures[0][1]
        assert native.scenes == [original]
        assert native.active is original
        assert manager.document_id == owner.document_id
        assert manager.current_scene_path == source
        assert manager._last_loaded_file_state is baseline
        assert tuple(manager._loaded_scene_documents) == (original.world_id,)
        assert manager.scene_for_document(owner.document_id) is original
        assert all(registry.document_for_view(view_id) is owner for view_id in ('scene_view', 'game_view'))
        assert not manager.is_loading
        if existing is not None:
            assert registry.require(existing.document_id) is existing
            assert existing.controller is inspector
            assert registry.document_for_view('project_inspector') is existing
        else:
            assert not registry.documents_for_resource(destination, guid='candidate-guid')
    finally:
        SceneFileManager._instance = previous_manager
        DocumentRegistry._instance = previous_registry
