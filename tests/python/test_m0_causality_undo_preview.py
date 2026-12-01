"""Regression tests for undo state, GUI mutation ordering, and material previews."""

from __future__ import annotations

import math
import numpy as np
import pytest

from infernux.engine.interaction import (
    ActionOrigin,
    EditorActionJournal,
    PostGuiMutationQueue,
)
from infernux.engine.ui.inspector_components import (
    _COMPONENT_EXTRA_RENDERERS,
    _COMPONENT_RENDERERS,
    _PY_COMPONENT_EXTRA_RENDERERS,
    _PY_COMPONENT_RENDERERS,
    register_component_extra_renderer,
    register_component_renderer,
    register_py_component_extra_renderer,
    register_py_component_renderer,
    unregister_inspector_owner,
)
from infernux.engine.ui.inspector_utils import has_field_changed
from infernux.engine.undo import (
    ComponentFieldDeltaCommand,
    LambdaCommand,
    MaterialParamDeltaCommand,
    SetPropertyCommand,
    UndoManager,
    capture_write_barrier_value,
    safe_values_equal,
    try_apply_material_document_delta,
)
from infernux.components.fields import FieldType
from infernux.lib import InxMaterial


class _DummyTarget:
    def __init__(self) -> None:
        self.items = [1, 2, {"nested": np.array([3.0, 4.0], dtype=np.float32)}]
        self.sibling = "untouched"


def test_write_barrier_prevents_in_place_mutation_corruption():
    journal = EditorActionJournal(64)
    mgr = UndoManager(journal)
    target = _DummyTarget()

    before = capture_write_barrier_value(target.items)
    mutated = target.items
    mutated.append("as")
    mutated[2]["nested"][0] = 99.0

    cmd = SetPropertyCommand(target, "items", before, mutated, "Mutate Items")
    assert mgr.execute(cmd)
    # Mutate the live list after the command captures its snapshot.
    target.items.append("post_record_leak")

    mgr.undo()
    assert target.items[:2] == [1, 2]
    assert np.array_equal(target.items[2]["nested"], np.array([3.0, 4.0], dtype=np.float32))

    mgr.redo()
    assert target.items[:2] == [1, 2]
    assert target.items[3] == "as"
    assert len(target.items) == 4
    assert float(target.items[2]["nested"][0]) == 99.0


def test_safe_values_equal_and_has_field_changed_nan_and_ndarray():
    assert safe_values_equal(float("nan"), float("nan"))
    assert not has_field_changed(FieldType.FLOAT, float("nan"), float("nan"))

    arr_a = np.array([1.0, float("nan"), 3.0], dtype=np.float32)
    arr_b = np.array([1.0, float("nan"), 3.0], dtype=np.float32)
    arr_c = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    assert safe_values_equal(arr_a, arr_b)
    assert not has_field_changed(FieldType.LIST, [arr_a], [arr_b])
    assert has_field_changed(FieldType.LIST, [arr_a], [arr_c])


def test_play_mode_session_preserves_edit_redo_stack():
    journal = EditorActionJournal(64)
    mgr = UndoManager(journal)
    edit_state = {"x": 0}
    play_state = {"y": 0}

    mgr.execute(
        LambdaCommand(
            "Edit 1",
            undo_fn=lambda: edit_state.__setitem__("x", 0),
            redo_fn=lambda: edit_state.__setitem__("x", 1),
            marks_dirty=False,
        )
    )
    mgr.execute(
        LambdaCommand(
            "Edit 2",
            undo_fn=lambda: edit_state.__setitem__("x", 1),
            redo_fn=lambda: edit_state.__setitem__("x", 2),
            marks_dirty=False,
        )
    )
    mgr.undo()
    assert edit_state["x"] == 1
    assert mgr.can_redo

    with mgr.play_mode_session():
        assert not mgr.can_redo
        mgr.execute(
            LambdaCommand(
                "Play Mutation",
                undo_fn=lambda: play_state.__setitem__("y", 0),
                redo_fn=lambda: play_state.__setitem__("y", 10),
                marks_dirty=False,
            )
        )
        assert play_state["y"] == 10
        mgr.undo()
        assert play_state["y"] == 0

    # Leaving Play restores both Edit history stacks.
    assert mgr.can_undo
    assert mgr.can_redo
    mgr.redo()
    assert edit_state["x"] == 2


def test_transaction_does_not_leak_replay_flag_and_user_action_folds_mixed_world_and_global():
    journal = EditorActionJournal(64)
    mgr = UndoManager(journal)
    observed_replay_flags: list[bool] = []

    with mgr.transaction("Batch Op") as tx:
        observed_replay_flags.append(mgr.is_replay_executing)
        tx.execute(
            LambdaCommand(
                "Inner",
                undo_fn=lambda: None,
                redo_fn=lambda: observed_replay_flags.append(mgr.is_replay_executing),
                marks_dirty=False,
            )
        )

    assert observed_replay_flags == [False, False]

    # Fold mixed global (world_id=0) + single-world command inside one user_action
    log: list[str] = []

    class _WorldCmd(LambdaCommand):
        def uses_scene_world(self) -> bool:
            return False

    with mgr.user_action("Combined Action"):
        mgr.execute(
            LambdaCommand(
                "Global Part",
                undo_fn=lambda: log.append("undo_global"),
                redo_fn=lambda: log.append("redo_global"),
                marks_dirty=False,
            )
        )
        mgr.execute(
            _WorldCmd(
                "Second Part",
                undo_fn=lambda: log.append("undo_second"),
                redo_fn=lambda: log.append("redo_second"),
                marks_dirty=False,
            )
        )
        # Simulate one entry bound to world 7 and one global (world 0)
        entries = journal.operation_entries(mgr._user_action_id)
        assert len(entries) == 2
        entries[1].runtime_world_id = 7

    assert len(journal._entries) == 2  # Batch Op + folded Combined Action
    folded = journal.peek_undo()
    assert folded is not None
    assert folded.action.description == "Combined Action"
    assert folded.runtime_world_id == 7


def test_component_field_delta_preserves_sibling_fields():
    class _MockNativeDocComponent:
        component_id = 42
        type_name = "MockNative"

        def __init__(self) -> None:
            self._doc = {"speed": 1.0, "health": 100}

        def serialize_document(self) -> dict:
            return dict(self._doc)

        def deserialize_document(self, doc: dict) -> bool:
            self._doc = dict(doc)
            return True

    journal = EditorActionJournal(64)
    mgr = UndoManager(journal)
    comp = _MockNativeDocComponent()

    cmd = ComponentFieldDeltaCommand(
        comp,
        "speed",
        1.0,
        5.5,
        field_kind="native_document",
    )
    assert mgr.execute(cmd)
    assert comp._doc == {"speed": 5.5, "health": 100}

    # Undoing a speed edit preserves a later change to health.
    comp._doc["health"] = 250
    mgr.undo()
    assert comp._doc == {"speed": 1.0, "health": 250}
    mgr.redo()
    assert comp._doc == {"speed": 5.5, "health": 250}


def test_post_gui_mutation_queue_defers_during_gui_draw_and_coalesces():
    q = PostGuiMutationQueue.instance()
    q.clear()
    events: list[str] = []

    with q.gui_draw_scope():
        assert q.is_in_gui_draw
        ran_now = q.run_or_enqueue(lambda: events.append("v1"), coalesce_key="comp:remove:1")
        assert not ran_now
        q.run_or_enqueue(lambda: events.append("v2"), coalesce_key="comp:remove:1")
        q.enqueue(lambda: events.append("second"))
        assert events == []
        assert q.pending_count == 2

    assert not q.is_in_gui_draw
    drained = q.drain()
    assert drained == 2
    assert events == ["v2", "second"]


def test_plugin_inspector_owner_unregister_cleans_all_tables():
    owner = "plugin.test_m0_owner"
    register_component_renderer("_TestNativeA", lambda ctx, c: None, owner=owner)
    register_component_extra_renderer("_TestNativeB", lambda ctx, c: None, owner=owner)
    register_py_component_renderer("_TestPyA", lambda ctx, c: None, owner=owner)
    register_py_component_extra_renderer("_TestPyB", lambda ctx, c: None, owner=owner)

    assert "_TestNativeA" in _COMPONENT_RENDERERS
    assert "_TestNativeB" in _COMPONENT_EXTRA_RENDERERS
    assert "_TestPyA" in _PY_COMPONENT_RENDERERS
    assert "_TestPyB" in _PY_COMPONENT_EXTRA_RENDERERS

    removed = unregister_inspector_owner(owner)
    assert removed == 4
    assert "_TestNativeA" not in _COMPONENT_RENDERERS
    assert "_TestNativeB" not in _COMPONENT_EXTRA_RENDERERS
    assert "_TestPyA" not in _PY_COMPONENT_RENDERERS
    assert "_TestPyB" not in _PY_COMPONENT_EXTRA_RENDERERS


def test_inx_material_preview_overlay_and_param_delta(tmp_path):
    mat = InxMaterial("OverlayTestMat")
    mat.set_float("roughness", 0.25)
    mat.set_float("metallic", 0.8)
    mat_path = tmp_path / "overlay_test.mat"
    assert mat.save_to(str(mat_path))

    assert not mat.has_preview_overlay()
    mat.begin_preview_overlay()
    assert mat.has_preview_overlay()
    assert mat.preview_overlay_depth == 1

    # Scrubbing updates the preview without changing the authoring document.
    mat.set_float("roughness", 0.9)
    assert math.isclose(mat.get_float("roughness"), 0.9, rel_tol=1e-5)
    authored_doc = mat.serialize_authoring_document()
    assert math.isclose(authored_doc["properties"]["roughness"]["value"], 0.25, rel_tol=1e-5)

    # Cancelling overlay restores base state
    mat.end_preview_overlay(False)
    assert not mat.has_preview_overlay()
    assert math.isclose(mat.get_float("roughness"), 0.25, rel_tol=1e-5)

    # Committing overlay keeps new state
    mat.begin_preview_overlay()
    mat.set_float("roughness", 0.65)
    mat.end_preview_overlay(True)
    assert not mat.has_preview_overlay()
    assert math.isclose(mat.get_float("roughness"), 0.65, rel_tol=1e-5)

    # Applying the delta preserves sibling material properties.
    journal = EditorActionJournal(32)
    mgr = UndoManager(journal)
    cmd = MaterialParamDeltaCommand(
        mat,
        "property.roughness",
        0.65,
        0.1,
        ptype=0,
        persist=False,
    )
    assert mgr.execute(cmd)
    mat.set_float("metallic", 0.35)
    mgr.undo()
    assert math.isclose(mat.get_float("roughness"), 0.65, rel_tol=1e-5)
    assert math.isclose(mat.get_float("metallic"), 0.35, rel_tol=1e-5)

    # Document delta helper preserves sibling state
    before_doc = mat.serialize_document()
    after_doc = mat.serialize_document()
    after_doc["properties"]["roughness"]["value"] = 0.42
    mat.set_float("metallic", 0.95)
    assert try_apply_material_document_delta(mat, before_doc, after_doc, "property.roughness")
    assert math.isclose(mat.get_float("roughness"), 0.42, rel_tol=1e-5)
    assert math.isclose(mat.get_float("metallic"), 0.95, rel_tol=1e-5)
