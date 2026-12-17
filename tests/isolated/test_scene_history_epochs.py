"""Scene history lifetime regressions without initializing a window or device."""

from types import SimpleNamespace

import pytest

from infernux.engine.interaction import (
    ContextRestoreStatus, ContinuousEditService, DocumentKey,
    DocumentKind, DocumentLocator, EditorActionJournal, EditorContextSnapshot,
    FocusSnapshot, SelectionSnapshot, SelectionTarget,
)
from infernux.engine.interaction.history import HistoryModel
from infernux.engine.undo._base import UndoCommand
from infernux.engine.undo._manager import UndoManager
from infernux.engine.undo._structural_commands import PrefabApplyOverridesCommand


def locator(owner, kind=DocumentKind.SCENE):
    return DocumentLocator(owner, DocumentKey.session(kind, owner))


class Action(UndoCommand):
    def __init__(self, name, events, worlds=()):
        super().__init__(name)
        self.events = events
        self.worlds = worlds

    def scene_world_ids(self):
        return self.worlds

    def uses_scene_world(self):
        return bool(self.worlds)

    def execute(self):
        self.events.append((self.description, "execute"))

    def undo(self):
        self.events.append((self.description, "undo"))

    def dispose(self):
        self.events.append((self.description, "dispose"))


@pytest.fixture
def manager(monkeypatch):
    # Only native world/UI dependencies are replaced. Journal, manager,
    # transaction, gesture and context code below are the production modules.
    import infernux.lib
    import infernux.engine.undo._manager as module

    native = SimpleNamespace(_current_runtime_world_id=0,
                             _authoring_runtime_world_id=0, _runtime_world_ids=())
    monkeypatch.setattr(infernux.lib, "SceneManager", SimpleNamespace(instance=lambda: native))
    monkeypatch.setattr(module, "_inspector_snapshot_revision", lambda: 0)
    monkeypatch.setattr(module, "_bump_inspector_values", lambda *args: None)
    result = UndoManager()
    monkeypatch.setattr(result, "_sync_play_mode_session", result._drop_retired_pending_replay)
    monkeypatch.setattr(result, "_scene_revision_target", lambda *args: None)
    owners = {1: locator("A"), 2: locator("B"), 3: locator("C")}
    monkeypatch.setattr(result, "_scene_revision_target_for_world",
                        lambda world=0: (SimpleNamespace(revision=0), owners[world or 1]))
    ContinuousEditService()
    yield result
    result.shutdown()
    ContinuousEditService._instance = None


def test_retirement_does_not_traverse_or_dispose_history_and_caches_queries(monkeypatch):
    events = []
    journal = EditorActionJournal()
    for index in range(200):
        journal.record(Action(str(index), events), scene_epochs=journal.scene_history.capture(("A",)))
    stored = journal._entries
    before = tuple(stored)
    calls = []
    current = journal.is_entry_current
    monkeypatch.setattr(journal, "is_entry_current", lambda entry: calls.append(entry) or current(entry))
    journal.scene_history.retire(("A",))
    assert calls == [] and journal._entries is stored and tuple(stored) == before
    assert not journal.can_undo and len(calls) == 200
    for _ in range(100):
        assert journal.peek_undo() is None and journal.peek_redo() is None
        assert not journal.can_undo and not journal.can_redo
    assert len(calls) == 200 and events == []


def test_scene_redo_expires_but_global_undo_can_still_redo(manager):
    events = []
    manager.execute(Action("asset", events))
    manager.execute(Action("scene-A", events, (1,)))
    manager.undo()
    assert manager.redo_description == "scene-A"
    manager.retire_scene_history(("A",))
    assert not manager.can_redo and manager.redo_description == ""
    assert manager.undo_description == "asset"
    manager.undo()
    assert manager.redo_description == "asset"
    manager.redo()
    assert manager.can_undo and not manager.can_redo
    assert events == [("asset", "execute"), ("scene-A", "execute"),
                      ("scene-A", "undo"), ("asset", "undo"), ("asset", "execute")]


def test_retiring_active_additive_owner_keeps_other_resident_history_and_reload_is_new(manager):
    events = []
    manager.execute(Action("C-resident", events, (3,)))
    manager.execute(Action("A-old", events, (1,)))
    manager.retire_scene_history(("A",))
    assert manager.undo_description == "C-resident"
    manager.execute(Action("A-reloaded", events, (1,)))
    assert manager.action_journal.peek_undo().scene_epochs == (("A", 1),)
    manager.undo()
    manager.redo()
    manager.retire_scene_history(("A",))
    assert manager.undo_description == "C-resident"
    assert [entry.action.description for entry in manager.action_journal.entries] == ["C-resident"]
    snapshot = HistoryModel(manager.action_journal).snapshot
    assert snapshot.cursor == snapshot.total == 1 and snapshot.entries[0].is_next_undo


def test_global_context_cannot_restore_a_departed_scene(manager):
    scene = locator("A")
    material = locator("mat", DocumentKind.MATERIAL)
    context = EditorContextSnapshot(FocusSnapshot("inspector", "view", "doc-A"),
                                    SelectionSnapshot("hierarchy", (SelectionTarget.scene_object(9),)),
                                    scene, scene=scene)
    restored = []
    manager.set_context_hooks(lambda: context, lambda snapshot, phase: restored.append(snapshot))
    events = []
    manager.execute(Action("project-setting", events))
    manager.retire_scene_history(("A",))
    manager.undo()
    manager.redo()
    assert len(restored) == 4
    assert all(c.scene is None and c.document is None and c.selection.is_empty
               and c.focus.active_document_id == "" for c in restored)
    asset_context = EditorContextSnapshot(document=material, scene=scene)
    assert asset_context.for_scene_owners(frozenset()).document is material


@pytest.mark.parametrize("stage", ["prepare", "finalize"])
def test_pending_replay_retirement_never_runs_or_compensates_old_scene(manager, stage):
    events = []
    manager.set_context_hooks(lambda: EditorContextSnapshot(scene=locator("A")),
                              lambda _context, phase: ContextRestoreStatus.PENDING
                              if phase == ("prepare_undo" if stage == "prepare" else "undo_complete")
                              else ContextRestoreStatus.READY)
    manager.execute(Action("old", events, (1,)))
    manager.undo()
    expected = list(events)
    manager.retire_scene_history(("A",))
    assert manager.process_pending_replay() is ContextRestoreStatus.READY
    assert events == expected and not manager.can_undo and not manager.can_redo


def test_retirement_during_context_restore_stops_action_before_execution(manager):
    events = []
    def restore(_context, _phase):
        manager.retire_scene_history(("A",))
        return ContextRestoreStatus.READY
    manager.set_context_hooks(lambda: EditorContextSnapshot(scene=locator("A")), restore)
    manager.execute(Action("old", events, (1,)))
    manager.undo()
    assert events == [("old", "execute")]


def test_prefab_apply_mixed_owner_retires_atomically_but_pure_asset_survives(manager):
    state = {"value": 0}
    def command(worlds):
        return PrefabApplyOverridesCommand(lambda: state["value"],
            lambda: state.update(value=state["value"] + 1) or True,
            lambda value: state.update(value=value), scene_world_ids=worlds)
    manager.execute(command(()))
    manager.execute(command((1, 3)))
    assert manager.action_journal.peek_undo().scene_epochs == (("A", 0), ("C", 0))
    manager.retire_scene_history(("A",))
    assert len(manager.action_journal.entries) == 1
    assert manager.action_journal.peek_undo().scene_epochs == ()
    manager.undo()
    manager.redo()
    assert state["value"] == 1


def test_transaction_and_user_operation_crossing_retirement_cannot_rebind_old_owner(manager):
    events = []
    with manager.transaction("old transaction") as tx:
        tx.execute(Action("old", events, (1,)))
        manager.retire_scene_history(("A",))
    assert events == [("old", "execute"), ("old", "dispose")]
    assert not manager.can_undo
    with manager.user_action("mixed operation"):
        manager.execute(Action("scene", events, (1,)))
        manager.retire_scene_history(("A",))
        manager.execute(Action("asset", events))
    assert not manager.can_undo and len(manager.action_journal._entries) == 1


@pytest.mark.parametrize("before_panel", ["scene", "project"])
def test_scene_navigation_does_not_create_context_history(manager, before_panel):
    current = [EditorContextSnapshot(FocusSnapshot(before_panel, "old-view", "doc-A"), document=locator("A"), scene=locator("A"))]
    manager.set_context_hooks(lambda: current[0], None)
    with manager.user_action("Open Scene"):
        manager.retire_scene_history(("A",))
        current[0] = EditorContextSnapshot(FocusSnapshot("scene", "view", "doc-B"), document=locator("B"), scene=locator("B"))
    assert not manager.can_undo and manager.action_journal.entries == ()


def test_explicit_prefab_preview_world_does_not_inherit_active_scene_owner(manager, monkeypatch):
    manager.set_context_hooks(lambda: EditorContextSnapshot(scene=locator("A")), None)
    monkeypatch.setattr(manager, "_scene_revision_target_for_world", lambda world=0: None)
    events = []
    manager.execute(Action("prefab-preview", events, (777,)))
    assert manager.action_journal.peek_undo().scene_epochs == ()
    manager.retire_scene_history(("A",))
    assert manager.undo_description == "prefab-preview"
    manager.undo()
    manager.redo()
    assert manager.can_undo


def test_context_scene_selection_follows_its_owned_document_not_unrelated_active_scene():
    context = EditorContextSnapshot(document=locator("C"), scene=locator("A"),
                                    selection=SelectionSnapshot.create((SelectionTarget.scene_object(19),), owner_id="hierarchy"))
    owned = context.for_scene_owners(frozenset(("C",)))
    assert owned.scene is None and owned.document.stable_id == "C"
    assert owned.selection == context.selection


@pytest.mark.parametrize("boundary", ["update", "commit", "cancel"])
def test_continuous_edit_retired_owner_does_not_commit_or_cancel_into_replacement(manager, monkeypatch, boundary):
    monkeypatch.setattr(manager, "capture_document_scene_epochs",
                        lambda document: manager._scene_history.capture(("A",)) if document == "scene-A" else ())
    edits = ContinuousEditService.instance()
    callbacks = []
    edits.begin("scene-edit", owner_id="inspector", document_id="scene-A", description="Transform",
                initial_value=0, on_commit=lambda session: callbacks.append("commit"),
                on_cancel=lambda session: callbacks.append("cancel"))
    edits.begin("asset-edit", owner_id="asset", document_id="material", description="Material",
                initial_value=0, on_commit=lambda session: callbacks.append("asset"))
    edits.update("scene-edit", 1)
    manager.retire_scene_history(("A",))
    assert not (edits.update("scene-edit", 2) if boundary == "update" else getattr(edits, boundary)("scene-edit"))
    assert callbacks == []
    edits.update("asset-edit", 1)
    assert edits.commit("asset-edit") and callbacks == ["asset"]
