"""The real Project selection/open callbacks preserve unrelated Redo."""
from types import SimpleNamespace as S

from infernux.engine._bootstrap_selection import BootstrapSelectionMixin
from infernux.engine._bootstrap_wiring import BootstrapWiringMixin
from infernux.engine.interaction import CommandSource, EditorInteractionCore, SelectionDomain, SelectionTarget
from infernux.engine.ui.window_manager import WindowManager, WindowState
from infernux.engine.undo import LambdaCommand, UndoManager


def test_project_scene_click_and_open_preserve_redo_and_other_asset_history(monkeypatch):
    from infernux.engine import _bootstrap_selection
    from infernux.engine.ui import asset_resource_preview

    class Bootstrap(BootstrapSelectionMixin, BootstrapWiringMixin):
        pass

    bootstrap = Bootstrap()
    core = EditorInteractionCore()
    core.panels.register_selection_authority('project', (SelectionDomain.ASSET,))
    manager = UndoManager()
    bootstrap.interaction_core = core
    bootstrap.engine = S(_play_mode_manager=None)
    bootstrap.window_manager = S(get_window_instance=lambda _: None, get_registered_types=lambda: {}, reset_layout=lambda: None)
    bootstrap._present_selection_snapshot = lambda snapshot: presented.append(snapshot)
    monkeypatch.setattr(asset_resource_preview, 'release_all_preview_authoring', lambda: None)
    monkeypatch.setattr(_bootstrap_selection, '_selection_asset_database', lambda: S(
        get_guid_from_path=lambda path: 'scene-guid' if path.endswith('.scene') else 'material-guid'))
    calls, presented, focus_changes = [], [], []
    manager.set_context_hooks(core.capture_context, lambda *_: True)
    core.selection.add_listener(bootstrap._on_global_selection_changed)
    core.focus.add_change_listener(bootstrap._on_global_focus_changed)
    core.focus.add_change_listener(focus_changes.append)
    monkeypatch.setattr(core.project_asset_interactions, 'open', lambda kind, path: calls.append((kind, path)) or True)
    bootstrap._register_core_editor_commands(
        bootstrap.window_manager, S(new_scene=lambda: calls.append(('new', ''))))
    journal = manager.action_journal
    unrelated = LambdaCommand('Edit unrelated asset', lambda: None, lambda: None)
    journal.record(unrelated)
    journal.commit_undo(journal.peek_undo())
    original_redo = journal.peek_redo()
    revision = journal.revision
    core.focus.activate_panel('console', view_id='console', record_history=False)
    try:
        # Native EditorPanel publishes focus before the file click. An
        # already-visible Project transfers keyboard focus without history.
        visible_project = S(
            _window_states={'project': WindowState.OPEN}, _window_type_ids={'project': 'project'},
            _window_instances={}, _records_focus_history=lambda *_: True,
            _instance_has_content_visibility=lambda _: True,
            _instance_reports_content_visible=lambda *_, **__: True,
            _notify_state_changed=lambda: None)
        WindowManager.observe_native_panel_focus(
            visible_project, 'project', True, view_id='project', user_activated=True)
        assert focus_changes[-1].record_history is False
        # Both pointer clicks still select the asset and publish Inspector state.
        bootstrap._on_project_selection_changed(('Assets/Two.scene',), 'Assets/Two.scene')
        bootstrap._on_project_selection_changed(('Assets/Two.scene',), 'Assets/Two.scene')
        assert core.selection.snapshot.primary == SelectionTarget.asset('scene-guid')
        assert presented and presented[-1] == core.selection.snapshot
        command = core.commands.get('file.open_scene')
        assert command.creates_user_action is False
        assert core.commands.execute('file.open_scene', source=CommandSource.POINTER,
                                     payload={'path': 'Assets/Two.scene'}).accepted
        assert calls == [('scene', 'Assets/Two.scene')]
        assert journal.revision == revision and journal.peek_redo() is original_redo
        assert core.commands.get('file.new_scene').creates_user_action is False
        assert core.commands.execute('file.new_scene', source=CommandSource.MENU).accepted
        assert journal.peek_redo() is original_redo and journal.revision == revision
        assert core.commands.get('asset.open').creates_user_action is True
        # Other asset selection continues to produce its existing history.
        bootstrap._on_project_selection_changed(('Assets/Test.mat',), 'Assets/Test.mat')
        assert journal.can_undo and journal.peek_undo().action.description == 'Change Selection'
        assert not journal.can_redo
    finally:
        manager.shutdown()
        core.shutdown()
