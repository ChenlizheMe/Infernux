"""Stop must publish Edit only after the authored Scene snapshot is restored."""
from pathlib import Path
import time
from types import SimpleNamespace

import pytest

from infernux.core.assets import AssetManager
from infernux.core.material import Material
from infernux.engine import project_context
from infernux.engine.deferred_task import DeferredTaskRunner
from infernux.engine.interaction import EditorInteractionCore
from infernux.engine.play_mode import PlayModeManager, PlayModeState
from infernux.engine.scene_manager import SceneFileManager
from infernux.engine.undo import UndoManager
from infernux.lib import SceneManager, _Infernux
from infernux.renderstack.render_effect import RenderEffect


def finish_play_preparation(host, runner):
    deadline = time.monotonic() + 10.0
    while runner.is_busy:
        assert time.monotonic() < deadline, "Play preparation did not complete"
        runner.tick()
        host.tick(0.0)


@pytest.fixture
def playing_author(engine, scene, tmp_path, monkeypatch, play_host):
    from infernux.components import script_loader

    # This fixture composes a fresh editor project on the shared native Engine;
    # script failures belonging to another test project must not leak into it.
    monkeypatch.setattr(script_loader, "_script_errors", {})
    monkeypatch.setattr(script_loader, "_script_error_revision", 0)
    database = engine.get_asset_database()
    monkeypatch.setattr(AssetManager, "_asset_database", database)
    monkeypatch.setattr(SceneFileManager, "_instance", None)
    monkeypatch.setattr(UndoManager, "_instance", None)
    runner = DeferredTaskRunner()
    monkeypatch.setattr(DeferredTaskRunner, "_instance", runner)
    previous_root = project_context.get_project_root()
    project_context.set_project_root(database.project_root)
    core = EditorInteractionCore()
    UndoManager(core.action_journal)
    files = SceneFileManager()
    files.set_asset_database(database)
    core.project_assets.configure(database.project_root, database)
    obj = scene.create_game_object("AuthorDoor")
    object_id = obj.id
    second_id = scene.create_game_object("AuthorKey").id
    folder = Path(database.assets_root) / tmp_path.name
    folder.mkdir()
    path = folder / "Author.scene"
    path.write_text(scene.serialize_asset(), encoding="utf-8")
    assert database.import_asset(str(path)).succeeded
    files.register_loaded_scene(scene, str(path))
    assert files.activate_loaded_scene(scene)
    manager = PlayModeManager()
    manager.set_asset_database(database)
    manager._native_engine = engine
    play_host._play_mode_manager = manager
    native = SceneManager.instance()
    try:
        assert manager.enter_play_mode()
        finish_play_preparation(play_host, runner)
        assert manager.state is PlayModeState.PLAYING and native.is_playing()
        identities = tuple(native._runtime_world_ids)
        assert len(identities) == 1
        with _Infernux._RuntimeWorldScope(int(identities[0])):
            runtime_scene = native.get_scene(scene.name)
            assert runtime_scene is not None and runtime_scene is not scene
            runtime_obj = runtime_scene.find("AuthorDoor")
            runtime_second = runtime_scene.find("AuthorKey")
            assert runtime_obj is not None and runtime_obj is not obj
            assert runtime_second is not None
            assert runtime_obj.id != object_id and runtime_second.id != second_id
            assert runtime_obj.transform.component_id != obj.transform.component_id
            runtime_obj.name = "RuntimeDoor"
        assert scene.find_by_id(object_id) is obj and obj.name == "AuthorDoor"
        yield SimpleNamespace(manager=manager, runner=runner, files=files, scene=scene,
                              native=native, host=play_host, author_object=obj,
                              runtime_scene=runtime_scene, runtime_object_id=runtime_obj.id,
                              runtime_second_id=runtime_second.id, runtime_world_id=int(identities[0]),
                              object_id=object_id, second_id=second_id, path=path,
                              original_bytes=path.read_bytes())
    finally:
        runner.cancel()
        if native.is_playing():
            native.stop()
        if manager._runtime_world_session is not None:
            manager._runtime_world_session.close()
            manager._runtime_world_session = None
        Material._suppress_auto_save = False
        RenderEffect._suppress_auto_save = False
        engine.set_play_mode_rendering(False)
        core.shutdown()
        project_context.set_project_root(previous_root)


def test_stop_records_request_and_actual_world_retirement_separately(playing_author):
    state = playing_author
    entered = state.manager.last_transition_timings_ms
    assert entered["transition"] == "enter" and entered["completed"]
    assert entered["total"] >= entered["phases"]["scripts"]
    assert {"project_warmup", "component_start", "component_warmup", "render_assets"} <= entered["phases"].keys()

    assert state.manager.exit_play_mode()
    state.runner.tick()
    restored = state.manager.last_transition_timings_ms
    assert restored["transition"] == "exit" and restored["completed"]
    assert restored["total"] >= restored["phases"]["synchronous_stop"]
    assert restored["retirement"]["pending_worlds"] == 1
    assert not restored["retirement"]["completed"]
    assert state.native.get_scene_by_world_id(state.scene.world_id) is state.scene
    finish_play_preparation(state.host, state.runner)
    state.host.tick(0.0)
    retired = state.manager.last_transition_timings_ms["retirement"]
    assert retired["completed"] and retired["pending_worlds"] == 0
    assert retired["total"] >= restored["total"]
    assert state.native.get_scene_by_world_id(state.scene.world_id) is state.scene
    assert not state.manager._stop_retirement_observations


def test_renderstack_effect_undo_replays_in_its_play_world(playing_author):
    from infernux.core.asset_ref import RenderEffectRef
    from infernux.engine.interaction import ContextRestoreStatus
    from infernux.engine.undo import LambdaCommand
    from infernux.renderstack import EffectSlot, RenderStack

    state = playing_author
    core = EditorInteractionCore.instance()
    undo = UndoManager.instance()
    earlier = []
    assert undo.execute(LambdaCommand("Earlier edit", earlier.pop, lambda: earlier.append("edited"), marks_dirty=False))
    effect = RenderEffectRef(guid="1234567890abcdef1234567890abcdef")
    slot = EffectSlot(effect=effect)
    with _Infernux._RuntimeWorldScope(state.runtime_world_id):
        owner = state.runtime_scene.find_by_id(state.runtime_object_id)
        stack = owner.add_component(RenderStack)
        assert core.render_stacks.set_effect_stage_slots(stack, "final", [slot])
        undo.undo(defer=True)

    # Editor safe-point replay runs under the authoring World even when the
    # Inspector submitted the edit from a Play World.
    with _Infernux._RuntimeWorldScope(state.native._authoring_runtime_world_id):
        assert state.native.find_runtime_object_by_id(owner.id) is None
        assert undo.process_pending_replay() is ContextRestoreStatus.READY
        assert stack.get_effect_stage_slots("final") == ()
        undo.redo()
        restored, = stack.get_effect_stage_slots("final")
        assert restored.slot_id == slot.slot_id
        assert restored.effect_ref.guid == effect.guid

    assert state.manager.exit_play_mode()
    state.runner.tick()
    assert state.manager.is_edit_mode
    assert state.runtime_world_id not in state.native._runtime_world_ids
    assert undo.undo_description == "Earlier edit"
    undo.undo()
    assert earlier == []
    assert undo.redo_description == "Earlier edit"


def test_play_world_component_history_keeps_its_scope(playing_author):
    from infernux.components import InxComponent, serialized_field
    from infernux.engine.interaction import ContextRestoreStatus
    from infernux.engine.undo import LambdaCommand, SetPropertyCommand
    from infernux.lib import Vector3

    class PlayHistoryProbe(InxComponent):
        count: int = serialized_field(default=1)

    state = playing_author
    core = EditorInteractionCore.instance()
    undo = UndoManager.instance()
    persistent = []
    replay_worlds = []
    undo.set_context_hooks(
        core.capture_context,
        lambda _context, phase: replay_worlds.append((phase, state.native._current_runtime_world_id)),
    )
    with _Infernux._RuntimeWorldScope(state.runtime_world_id):
        owner = state.runtime_scene.find_by_id(state.runtime_object_id)
        light = core.components.add(owner, "Light")
        light_id = light.component_id
        script = owner.add_py_component(PlayHistoryProbe())
        old_position = Vector3(*owner.transform.position)
        new_position = Vector3(1.0, 2.0, 3.0)
        with undo.user_action("Edit Play components"):
            assert undo.execute(SetPropertyCommand(light, "enabled", True, False))
            assert core.components.set_field(script, "count", 4)
            owner.transform.position = new_position
            assert core.components.record_applied_property_changes(
                [(owner.transform, "position", old_position, new_position, "Move")], description="Move",
            )
        assert undo.execute(LambdaCommand(
            "Edit asset", persistent.pop, lambda: persistent.append("asset"), marks_dirty=False,
        ))

    with _Infernux._RuntimeWorldScope(state.native._authoring_runtime_world_id):
        undo.undo()
        assert persistent == []
        undo.undo(defer=True)
        assert undo.process_pending_replay() is ContextRestoreStatus.READY
        assert replay_worlds[-2:] == [("prepare_undo", state.runtime_world_id), ("undo_complete", state.runtime_world_id)]
        assert light.enabled and script.count == 1
        assert tuple(owner.transform.position) == tuple(old_position)
        undo.undo()
        assert owner.get_component("Light") is None
        undo.redo()
        assert owner.get_component("Light").component_id == light_id
        undo.redo()
        assert not owner.get_component("Light").enabled and script.count == 4
        assert tuple(owner.transform.position) == tuple(new_position)
        undo.redo()
        assert persistent == ["asset"]

    with _Infernux._RuntimeWorldScope(state.runtime_world_id):
        assert core.components.remove(owner, owner.get_component("Light"))
        undo.undo(defer=True)
    with _Infernux._RuntimeWorldScope(state.native._authoring_runtime_world_id):
        assert undo.process_pending_replay() is ContextRestoreStatus.READY
        assert owner.get_component("Light").component_id == light_id
        assert undo.can_redo

    assert state.manager.exit_play_mode()
    state.runner.tick()
    assert state.manager.is_edit_mode
    assert not undo.can_redo
    assert [entry.action.description for entry in undo.action_journal.entries] == ["Edit asset"]
    undo.undo()
    assert persistent == []
    undo.undo()
    assert not undo.can_undo
    undo.redo()
    assert persistent == ["asset"]
    assert state.author_object.get_component("Light") is None


@pytest.fixture
def selection_author(playing_author):
    """Real Stop and scene callbacks; only panel display sinks are isolated."""
    from infernux.engine.bootstrap import EditorBootstrap
    from infernux.engine.interaction import SelectionDomain
    state = playing_author
    core = EditorInteractionCore.instance()
    for owner, domain in [('hierarchy', SelectionDomain.SCENE_OBJECT),
                          ('inspector', SelectionDomain.COMPONENT),
                          ('project', SelectionDomain.ASSET)]:
        core.panels.register_selection_authority(owner, (domain,))
    bootstrap = EditorBootstrap.__new__(EditorBootstrap)
    bootstrap.scene_file_manager = state.files
    bound = []
    bootstrap.scene_view = SimpleNamespace(bind_document=lambda *a, **kw: bound.append(a))
    bootstrap.game_view = SimpleNamespace(bind_document=lambda *a, **kw: bound.append(a))
    bootstrap.ui_editor = SimpleNamespace(bind_document=lambda *a, **kw: bound.append(a))
    projected, ui_projected = [], []
    bootstrap._present_selection_snapshot = projected.append
    bootstrap._project_ui_editor_selection = ui_projected.append
    bootstrap._setup_scene_change_cleanup()
    def project(change):
        projected.append(change.after)
        ui_projected.append(change.after)
    core.selection.add_listener(project)
    state.selection = core.selection
    state.projected = projected
    state.ui_projected = ui_projected
    try:
        yield state
    finally:
        core.selection.remove_listener(project)


@pytest.mark.parametrize('case', ['single', 'multiple', 'mixed', 'runtime_clone', 'runtime_only', 'empty', 'asset', 'component', 'runtime_component'])
@pytest.mark.parametrize('paused', [False, True])
def test_stop_preserves_current_selection_by_authored_identity(selection_author, case, paused):
    from infernux.engine.interaction import SelectionSnapshot, SelectionTarget
    state = selection_author
    if paused:
        assert state.manager.pause()
    first = SelectionTarget.scene_object(state.object_id)
    second = SelectionTarget.scene_object(state.second_id)
    owner = 'hierarchy'
    expected = targets = [second]
    if case == 'multiple':
        expected = targets = [second, first]
    elif case == 'runtime_clone':
        targets = [SelectionTarget.scene_object(state.runtime_object_id)]
        expected = [first]
    elif case in ('mixed', 'runtime_only'):
        runtime = state.runtime_scene.create_game_object('RuntimeSelection')
        runtime_target = SelectionTarget.scene_object(runtime.id)
        targets = [runtime_target, second] if case == 'mixed' else [runtime_target]
        expected = [second] if case == 'mixed' else []
    elif case == 'empty':
        expected = targets = []
    elif case == 'asset':
        owner = 'project'
        expected = targets = [SelectionTarget.asset(state.manager._asset_database.get_guid_from_path(str(state.path)))]
    elif case in ('component', 'runtime_component'):
        owner = 'inspector'
        obj = (state.scene.find_by_id(state.object_id) if case == 'component'
               else state.runtime_scene.find_by_id(state.runtime_object_id))
        component = obj.transform if case == 'component' else obj.add_component('BoxCollider')
        targets = [SelectionTarget.component(obj.id, component.component_id)]
        expected = targets if case == 'component' else []
    snapshot = SelectionSnapshot.create(targets, owner_id=owner if targets else '',
                                        primary=targets[0] if targets else None,
                                        anchor=targets[-1] if targets else None)
    state.selection.apply_snapshot(snapshot, record_history=False)
    journal = EditorInteractionCore.instance().action_journal
    before_history = len(tuple(journal.applied_entries()))
    changes = []
    state.selection.add_listener(changes.append)
    assert state.manager.exit_play_mode()
    state.runner.tick()
    assert state.manager.is_edit_mode
    restored = state.selection.snapshot
    assert restored.targets == tuple(expected)
    if expected == targets:
        assert restored == snapshot
    if expected:
        assert state.projected[-1] == restored
        assert state.ui_projected[-1] == restored
    assert not any(change.record_history for change in changes)
    assert len(tuple(journal.applied_entries())) == before_history
    assert state.scene.find_by_id(state.object_id) is state.author_object
    assert state.scene.find_by_id(state.object_id).name == 'AuthorDoor'
    assert state.path.read_bytes() == state.original_bytes


def test_normal_scene_activation_still_clears_selection(selection_author):
    state = selection_author
    state.selection.select_scene_object(state.object_id, owner_id='hierarchy', record_history=False)
    assert state.files.activate_loaded_scene(state.scene)
    assert state.selection.snapshot.is_empty


def test_stop_preserves_selection_across_loaded_scenes(selection_author):
    state = selection_author
    assert state.manager.exit_play_mode()
    state.runner.tick()
    peer = state.native.create_scene('AuthorPeer')
    peer_id = peer.create_game_object('AuthorDoor').id
    state.files.register_loaded_scene(peer, '', dirty=True)
    assert state.manager.enter_play_mode()
    finish_play_preparation(state.host, state.runner)
    selected_ids = [peer_id, state.object_id, state.second_id]
    state.selection.replace_scene_objects(selected_ids, owner_id='hierarchy',
        primary_object_id=peer_id, anchor_object_id=state.second_id, record_history=False)
    before = state.selection.snapshot
    assert state.manager.exit_play_mode()
    state.runner.tick()
    assert state.manager.is_edit_mode
    assert state.selection.snapshot == before
    assert list(state.selection.scene_object_ids()) == selected_ids
    assert state.native.get_active_scene() is state.scene
    assert state.native.find_runtime_object_by_id(peer_id).scene is peer


def test_failed_stop_does_not_discard_selection_before_explicit_recovery(selection_author, monkeypatch):
    state = selection_author
    state.selection.select_scene_object(state.second_id, owner_id='hierarchy', record_history=False)
    before = state.selection.snapshot
    restore = state.manager._restore_loaded_scenes_after_play
    monkeypatch.setattr(state.manager, '_restore_loaded_scenes_after_play', lambda *a, **kw: False)
    assert state.manager.exit_play_mode()
    state.runner.tick()
    assert state.manager.state is PlayModeState.RECOVERY_REQUIRED
    assert state.selection.snapshot == before
    monkeypatch.setattr(state.manager, '_restore_loaded_scenes_after_play', restore)
    assert state.manager.exit_play_mode()
    state.runner.tick()
    assert state.manager.is_edit_mode
    assert state.selection.snapshot == before
    assert state.projected[-1] == before


@pytest.mark.parametrize("paused", [False, True])
def test_stop_keeps_authoring_locked_until_restore_finishes(playing_author, paused):
    state = playing_author
    if paused:
        assert state.manager.pause()
        assert state.manager.step_frame()
        assert state.manager.pending_step_requests == 1
    completed = []
    assert state.manager.exit_play_mode(on_complete=completed.append)
    assert not state.native.is_playing()
    assert not state.manager.is_edit_mode
    assert completed == []
    assert state.manager.pending_step_requests == 0
    assert Material._suppress_auto_save and RenderEffect._suppress_auto_save
    assert not state.files.save_current_scene()
    assert state.path.read_bytes() == state.original_bytes
    state.runner.tick()
    assert completed == [True]
    assert state.manager.is_edit_mode
    assert state.scene.find_by_id(state.object_id) is state.author_object
    assert state.scene.find_by_id(state.object_id).name == "AuthorDoor"
    assert not Material._suppress_auto_save and not RenderEffect._suppress_auto_save


@pytest.mark.parametrize("paused", [False, True])
def test_stop_notifies_presentation_before_retiring_runtime_world(playing_author, paused):
    state = playing_author
    if paused:
        assert state.manager.pause()
    observed = []

    def observe(event):
        observed.append((event.old_state, event.new_state))
        if event.new_state is PlayModeState.RESTORING:
            assert state.manager.state is PlayModeState.RESTORING
            assert state.runtime_world_id in state.native._runtime_world_ids
            assert state.runtime_scene.find_by_id(state.runtime_object_id) is not None
            assert Material._suppress_auto_save and RenderEffect._suppress_auto_save
        elif event.new_state is PlayModeState.EDIT:
            assert not state.native._runtime_world_ids
            assert state.scene.find_by_id(state.object_id) is state.author_object

    state.manager.add_state_change_listener(observe)
    initial = state.manager.state
    assert state.manager.exit_play_mode()
    assert observed == [(initial, PlayModeState.RESTORING)]
    assert not state.native.is_playing()
    state.runner.tick()
    assert observed == [(initial, PlayModeState.RESTORING),
                        (PlayModeState.RESTORING, PlayModeState.EDIT)]


@pytest.mark.parametrize("failure", ["rejected", "raised", "notification"])
def test_failed_stop_keeps_snapshot_and_requires_explicit_recovery(playing_author, monkeypatch, failure):
    state = playing_author
    backups = state.manager._scene_backups
    restore = state.manager._restore_loaded_scenes_after_play
    notify = state.manager._notify_state_change

    def reject():
        # Real Stop boundary: runtime retirement precedes retained author
        # document rebinding and EDIT publication.
        assert state.native.get_scene_by_world_id(state.scene.world_id) is state.scene
        assert state.scene.find_by_id(state.object_id) is state.author_object
        if failure == "raised":
            raise RuntimeError("injected scene restoration failure")
        return False

    def reject_notification(old, new):
        if new is PlayModeState.EDIT:
            raise RuntimeError("injected restored-state notification failure")
        return notify(old, new)

    if failure == "notification":
        monkeypatch.setattr(state.manager, "_notify_state_change", reject_notification)
    else:
        monkeypatch.setattr(state.manager, "_restore_loaded_scenes_after_play", reject)
    completed = []
    assert state.manager.exit_play_mode(on_complete=completed.append)
    state.runner.tick()
    assert completed == [False]
    assert not state.manager.is_edit_mode and not state.native.is_playing()
    assert not state.runner.is_busy
    assert state.manager._scene_backups is backups
    assert Material._suppress_auto_save and RenderEffect._suppress_auto_save
    assert not state.files.save_current_scene()
    assert not state.manager.enter_play_mode()
    assert not state.manager.resume()
    assert not state.manager.step_frame()
    elapsed = state.manager.total_play_time
    state.host.tick(3.0)
    assert state.manager.total_play_time == elapsed
    assert state.path.read_bytes() == state.original_bytes
    monkeypatch.setattr(state.manager, "_restore_loaded_scenes_after_play", restore)
    monkeypatch.setattr(state.manager, "_notify_state_change", notify)
    assert state.manager.exit_play_mode(on_complete=completed.append)
    state.runner.tick()
    assert completed == [False, True]
    assert state.manager.is_edit_mode and not state.native.is_playing()
    assert state.scene.find_by_id(state.object_id) is state.author_object
    assert state.scene.find_by_id(state.object_id).name == "AuthorDoor"
    assert state.path.read_bytes() == state.original_bytes
    assert not Material._suppress_auto_save and not RenderEffect._suppress_auto_save


@pytest.mark.parametrize("paused", [False, True])
@pytest.mark.parametrize("operation", ["open", "new", "confirmed_open", "confirmed_new"])
def test_editor_scene_replacement_cannot_retire_play_document(playing_author, paused, operation):
    state = playing_author
    from infernux.engine.interaction import DocumentRegistry

    registry = DocumentRegistry.instance()
    document = registry.require(state.files.document_id)
    revisions = (document.revision, document.saved_revision)
    if paused:
        assert state.manager.pause()
    if operation == "open":
        assert not state.files.open_scene(str(state.path))
    elif operation == "new":
        state.files.new_scene()
    elif operation == "confirmed_open":
        state.files._begin_deferred_open(str(state.path))
    else:
        state.files._begin_deferred_new()
    assert not state.files.is_loading
    state.files.poll_deferred_load()
    assert registry.require(document.document_id) is document
    assert state.files.document_id == document.document_id
    assert state.runtime_scene.find_by_id(state.runtime_object_id).name == "RuntimeDoor"
    assert state.scene.find_by_id(state.object_id) is state.author_object
    assert state.author_object.name == "AuthorDoor"
    for _ in range(3):
        assert state.manager.exit_play_mode()
        state.runner.tick()
        assert state.manager.is_edit_mode
        assert state.scene.find_by_id(state.object_id) is state.author_object
        assert state.scene.find_by_id(state.object_id).name == "AuthorDoor"
        assert registry.require(document.document_id) is document
        assert (document.revision, document.saved_revision) == revisions
        assert state.path.read_bytes() == state.original_bytes
        assert state.manager.enter_play_mode()
        finish_play_preparation(state.host, state.runner)
        assert state.manager.is_playing


def test_pending_play_request_locks_editor_scene_replacement(playing_author):
    state = playing_author
    assert state.manager.exit_play_mode()
    state.runner.tick()
    assert state.manager.enter_play_mode()
    assert state.manager.is_edit_mode and state.runner.is_busy
    assert not state.files.open_scene(str(state.path))
    state.files.new_scene()
    assert not state.files.is_loading
    finish_play_preparation(state.host, state.runner)
    assert state.manager.is_playing
    assert state.manager.exit_play_mode()
    state.runner.tick()
    assert state.manager.is_edit_mode


def test_pending_editor_scene_load_blocks_play_snapshot(playing_author):
    state = playing_author
    assert state.manager.exit_play_mode()
    state.runner.tick()
    assert state.files.open_scene(str(state.path))
    assert state.files.is_loading
    assert not state.manager.enter_play_mode()
    assert state.manager.is_edit_mode and not state.runner.is_busy
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        state.files.poll_deferred_load()
        if not state.files.is_loading:
            break
        time.sleep(0.005)
    assert not state.files.is_loading
    assert state.manager.enter_play_mode()
    finish_play_preparation(state.host, state.runner)
    assert state.manager.is_playing
    assert state.manager.exit_play_mode()
    state.runner.tick()
    assert state.manager.is_edit_mode
