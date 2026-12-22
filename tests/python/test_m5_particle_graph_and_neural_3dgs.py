"""Regression tests for particle graph compilation, external buffer bindings, and user-space GPU 3DGS primitives."""

from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import pytest

import infernux as inx
from infernux import nn
from infernux.graph.document import GraphDocument, GraphLinkRecord, GraphNodeRecord
from infernux.graph.registry import PortKind
from infernux.graph.types import TypeRef, ValueType
from infernux.particle import (
    ExternalTensorInterface,
    ParticleEmitterAsset,
    ParticleGraphAsset,
    ParticleGraphCompiler,
    ParticleKernelLowerer,
    ParticleParameter,
    node_search_aliases,
    particle_named_attribute_id,
)
from infernux.particle.gpu_backend import GpuParticleLowerer
from infernux.particle.nodes import particle_graph_node_definitions
from infernux.engine.ui.graph_document_authoring import (
    ParticleEmitterGraphAuthoringModel,
)
from infernux.engine.ui.imgui_keys import (
    KEY_ENTER,
    KEY_SPACE,
)
from infernux.engine.ui.node_graph_view import NodeGraphView
from infernux.engine.ui.particle_graph_editor_panel import ParticleGraphEditorPanel


# Particle graph semantics


def test_m5_1_cross_stage_pure_expression_sharing_and_reroute() -> None:
    """One pure expression DAG (`Constant -> Reroute -> Multiply` + `Parameter`) feeds BOTH `Init` and `Update`."""
    param = ParticleParameter(
        stable_id="param_boost",
        name="Boost",
        value_type=TypeRef(ValueType.F32),
        default=2.5,
    )
    emitter = ParticleEmitterAsset(stable_id="em_main", name="Main")
    asset = ParticleGraphAsset(
        stable_id="g_cross",
        name="CrossStageGraph",
        emitters=(emitter,),
        parameters=(param,),
    )
    defs = particle_graph_node_definitions(asset)
    model = ParticleEmitterGraphAuthoringModel(emitter, definition_set=defs)

    # Connect a pure Init node to consumers in both stages.
    const_node = model.add_node("common.constant.f32", 40.0, 10.0, value=1.5)
    reroute_node = model.add_node("common.reroute", 140.0, 10.0)
    param_node = model.add_node(
        "particle.parameter", 40.0, 80.0, parameter="param_boost"
    )
    mul_node = model.add_node("common.math.multiply", 240.0, 30.0)

    init_size = model.add_node("particle.attribute.size", 420.0, 0.0)
    update_size = model.add_node("particle.attribute.size", 420.0, 230.0)

    assert model.add_link("init::root.init", "out", init_size.uid, "in") is not None
    assert model.add_link("update::root.update", "out", update_size.uid, "in") is not None
    assert model.add_link(const_node.uid, "value", reroute_node.uid, "value") is not None
    assert model.add_link(reroute_node.uid, "out", mul_node.uid, "a") is not None
    assert model.add_link(param_node.uid, "value", mul_node.uid, "b") is not None

    # Connect pure multiply output to Init and across stage boundary to Update
    assert model.validate_link(mul_node.uid, "result", init_size.uid, "value")
    assert model.add_link(mul_node.uid, "result", init_size.uid, "value") is not None
    assert model.validate_link(mul_node.uid, "result", update_size.uid, "value")
    assert model.add_link(mul_node.uid, "result", update_size.uid, "value") is not None

    # Compact reroute presentation check
    reroute_typedef = model.get_node_type(reroute_node)
    assert reroute_typedef is not None and reroute_typedef.min_width <= 96.0

    docs = model.to_documents()
    rebuilt_emitter = replace(
        emitter,
        init=docs["init"],
        update=docs["update"],
        rendering=docs["rendering"],
    )
    compiled_asset = replace(asset, emitters=(rebuilt_emitter,))
    hir = ParticleGraphCompiler().compile(compiled_asset)
    kernel = ParticleKernelLowerer().lower(hir)
    gpu_program = GpuParticleLowerer().lower(kernel)
    assert len(gpu_program.emitters[0].init) > 100
    assert len(gpu_program.emitters[0].update) > 100


def test_m5_1_named_attribute_blackboard_merge_diamond_and_custom_vec4() -> None:
    """Named Blackboard attribute (`energy`), `If -> True/False -> Merge -> Custom0/Custom1`, and `Force Stack`."""
    init_doc = GraphDocument(
        "particle.init",
        (
            GraphNodeRecord("root.init", "particle.root.init", (0.0, 0.0)),
            GraphNodeRecord(
                "set_energy_init",
                "particle.attribute.set_named",
                (220.0, 0.0),
                {"name": "energy", "value_type": "f32", "composition": "set", "value": 4.0},
            ),
        ),
        (
            GraphLinkRecord("l0", "root.init", "out", "set_energy_init", "in", PortKind.EXEC),
        ),
    )
    update_doc = GraphDocument(
        "particle.update",
        (
            GraphNodeRecord("root.update", "particle.root.update", (0.0, 0.0)),
            GraphNodeRecord(
                "fstack",
                "particle.force.stack",
                (180.0, 0.0),
                {
                    "gravity": [0.0, -9.81, 0.0],
                    "drag": 0.2,
                    "vortex_axis": [0.0, 1.0, 0.0],
                    "vortex_strength": 1.5,
                    "attractor_target": [0.0, 2.0, 0.0],
                    "attractor_strength": 3.0,
                },
            ),
            GraphNodeRecord("if_branch", "particle.control.if", (380.0, 0.0), {"condition": True}),
            GraphNodeRecord(
                "add_energy_t",
                "particle.attribute.set_named",
                (580.0, -60.0),
                {"name": "energy", "value_type": "f32", "composition": "add", "value": 1.0},
            ),
            GraphNodeRecord(
                "add_energy_f",
                "particle.attribute.set_named",
                (580.0, 60.0),
                {"name": "energy", "value_type": "f32", "composition": "add", "value": 0.25},
            ),
            GraphNodeRecord("merge_1", "particle.control.merge", (800.0, 0.0)),
            GraphNodeRecord(
                "get_energy",
                "particle.attribute.get",
                (800.0, 120.0),
                {"attribute": particle_named_attribute_id("energy")},
            ),
            GraphNodeRecord(
                "set_c0",
                "particle.attribute.custom0",
                (1020.0, 0.0),
                {"composition": "set", "value": [1.0, 2.0, 3.0, 4.0]},
            ),
            GraphNodeRecord(
                "set_c1",
                "particle.attribute.custom1",
                (1240.0, 0.0),
                {"composition": "set", "value": [0.5, 0.5, 0.5, 1.0]},
            ),
        ),
        (
            GraphLinkRecord("u0", "root.update", "out", "fstack", "in", PortKind.EXEC),
            GraphLinkRecord("u1", "fstack", "out", "if_branch", "in", PortKind.EXEC),
            GraphLinkRecord("u2", "if_branch", "true", "add_energy_t", "in", PortKind.EXEC),
            GraphLinkRecord("u3", "if_branch", "false", "add_energy_f", "in", PortKind.EXEC),
            GraphLinkRecord("u4", "add_energy_t", "out", "merge_1", "in0", PortKind.EXEC),
            GraphLinkRecord("u5", "add_energy_f", "out", "merge_1", "in1", PortKind.EXEC),
            GraphLinkRecord("u6", "merge_1", "out", "set_c0", "in", PortKind.EXEC),
            GraphLinkRecord("u7", "set_c0", "out", "set_c1", "in", PortKind.EXEC),
            # Scalar energy promotes onto custom0 vec4 port
            GraphLinkRecord("u8", "get_energy", "value", "set_c0", "value", PortKind.VALUE),
        ),
    )
    emitter = ParticleEmitterAsset(
        stable_id="em_bb",
        name="BlackboardEmitter",
        init=init_doc,
        update=update_doc,
    )
    asset = ParticleGraphAsset(stable_id="g_bb", name="BlackboardGraph", emitters=(emitter,))
    hir = ParticleGraphCompiler().compile(asset)

    # Verify Merge simplified complementary If branches back to unconditional predicates
    set_c0_op = next(
        op for op in hir.emitters[0].update.flow.iter_operations() if op.source_node_uid == "set_c0"
    )
    assert set_c0_op.execution_predicates == ()

    # Verify named attribute + custom0 + custom1 allocated and exported to GPU Slang
    attr_ids = {a.stable_id for a in hir.emitters[0].attributes}
    assert particle_named_attribute_id("energy") in attr_ids
    assert "builtin.custom0" in attr_ids
    assert "builtin.custom1" in attr_ids

    kernel = ParticleKernelLowerer().lower(hir)
    gpu_program = GpuParticleLowerer().lower(kernel)
    assert "inx_force_stack_velocity" in gpu_program.emitters[0].update
    assert "custom_data" in gpu_program.emitters[0].rendering


# Particle graph editing


class _DummyGUIContext:
    """Minimal headless ImGui double for testing NodeGraphView & Inspector interactions."""

    def __init__(self) -> None:
        self.semantic_capture_enabled = False
        self.mouse_x = 220.0
        self.mouse_y = 180.0
        self.mouse_down = {0: False, 1: False, 2: False}
        self.mouse_clicked = {0: False, 1: False, 2: False}
        self.drag_dx = 0.0
        self.drag_dy = 0.0
        self.keys_pressed: set[int] = set()
        self.keys_down: set[int] = set()
        self.search_query = ""
        self.popup_open = False
        self.drawn_labels: list[str] = []
        self.tooltips: list[str] = []
        self.checkbox_overrides: dict[str, bool] = {}

    def get_content_region_avail_width(self) -> float:
        return 960.0

    def get_content_region_avail_height(self) -> float:
        return 640.0

    def begin_child(self, *_args, **_kwargs) -> bool:
        return True

    def end_child(self) -> None:
        pass

    def set_scroll_x(self, _v: float) -> None:
        pass

    def set_scroll_y(self, _v: float) -> None:
        pass

    def is_window_hovered(self) -> bool:
        return True

    def get_window_pos_x(self) -> float:
        return 0.0

    def get_window_pos_y(self) -> float:
        return 0.0

    def push_draw_list_clip_rect(self, *_args) -> None:
        pass

    def pop_draw_list_clip_rect(self) -> None:
        pass

    def draw_filled_rect(self, *_args) -> None:
        pass

    def draw_rect(self, *_args) -> None:
        pass

    def draw_line(self, *_args) -> None:
        pass

    def draw_triangle_filled(self, *_args) -> None:
        pass

    def draw_text(self, *_args) -> None:
        pass

    def draw_text_aligned(self, *_args) -> None:
        pass

    def calc_text_size(self, text: str, font_size: float = 16.0):
        return (len(str(text)) * font_size * 0.5, font_size)

    def get_mouse_pos_x(self) -> float:
        return self.mouse_x

    def get_mouse_pos_y(self) -> float:
        return self.mouse_y

    def get_mouse_wheel_delta(self) -> float:
        return 0.0

    def is_mouse_button_down(self, btn: int) -> bool:
        return self.mouse_down.get(btn, False)

    def is_mouse_button_clicked(self, btn: int) -> bool:
        return self.mouse_clicked.get(btn, False)

    def get_mouse_drag_delta_x(self, _btn: int) -> float:
        return self.drag_dx

    def get_mouse_drag_delta_y(self, _btn: int) -> float:
        return self.drag_dy

    def reset_mouse_drag_delta(self, _btn: int) -> None:
        self.drag_dx = 0.0
        self.drag_dy = 0.0

    def is_key_pressed(self, key: int) -> bool:
        return key in self.keys_pressed

    def is_key_down(self, key: int) -> bool:
        return key in self.keys_down

    def get_cursor_pos_x(self) -> float:
        return 0.0

    def get_cursor_pos_y(self) -> float:
        return 0.0

    def set_cursor_pos_x(self, _v: float) -> None:
        pass

    def set_cursor_pos_y(self, _v: float) -> None:
        pass

    def set_cursor_screen_pos(self, _x: float, _y: float) -> None:
        pass

    def set_window_font_scale(self, _s: float) -> None:
        pass

    def push_style_var_vec2(self, *_args) -> None:
        pass

    def push_style_var_float(self, *_args) -> None:
        pass

    def pop_style_var(self, _n: int = 1) -> None:
        pass

    def push_style_color(self, *_args) -> None:
        pass

    def pop_style_color(self, _n: int = 1) -> None:
        pass

    def push_id_str(self, _s: str) -> None:
        pass

    def pop_id(self) -> None:
        pass

    def dummy(self, _w: float, _h: float) -> None:
        pass

    def set_next_item_width(self, _w: float) -> None:
        pass

    def is_item_active(self) -> bool:
        return False

    def is_item_hovered(self) -> bool:
        return False

    def checkbox(self, label: str, val: bool) -> bool:
        self.drawn_labels.append(label)
        return self.checkbox_overrides.get(label, val)

    def input_int_semantic(self, label: str, val: int, _sid: str) -> int:
        self.drawn_labels.append(label)
        return val

    def input_uint_semantic(self, label: str, val: int, _sid: str) -> int:
        self.drawn_labels.append(label)
        return val

    def drag_float_semantic(self, label: str, val: float, *_args) -> float:
        self.drawn_labels.append(label)
        return val

    def drag_float(self, label: str, val: float, *_args) -> float:
        self.drawn_labels.append(label)
        return val

    def combo(self, label: str, idx: int, _items, _h: int = -1) -> int:
        self.drawn_labels.append(label)
        return idx

    def text_input(self, label: str, val: str, _cap: int = 256) -> str:
        self.drawn_labels.append(label)
        return val

    def label(self, text: str) -> None:
        self.drawn_labels.append(text)

    def separator(self) -> None:
        pass

    def begin_drag_drop_target_rect(self, *_args) -> bool:
        return False

    def begin_popup_context_window(self, *_args) -> bool:
        return False

    def open_popup(self, _popup_id: str) -> None:
        self.popup_open = True

    def begin_popup(self, _popup_id: str) -> bool:
        return self.popup_open

    def end_popup(self) -> None:
        pass

    def close_current_popup(self) -> None:
        self.popup_open = False

    def set_keyboard_focus_here(self) -> None:
        pass

    def input_text_with_hint(self, _id: str, _hint: str, _cur: str, _cap: int) -> str:
        return self.search_query

    def begin_disabled(self, _d: bool) -> None:
        pass

    def end_disabled(self) -> None:
        pass

    def selectable(self, _label: str, _selected: bool) -> bool:
        return False

    def set_tooltip(self, msg: str) -> None:
        self.tooltips.append(msg)

    def color_swatch(self, *_args, **_kwargs) -> bool:
        return False

    def same_line(self, *_args, **_kwargs) -> None:
        pass

    def is_item_clicked(self, *_args, **_kwargs) -> bool:
        return False

    def render_object_field_chrome(self, *_args, **_kwargs) -> int:
        return 0

    def begin_drag_drop_target(self, *_args, **_kwargs) -> bool:
        return False

    def end_drag_drop_target(self, *_args, **_kwargs) -> None:
        pass

    def begin_popup_context_item(self, *_args, **_kwargs) -> bool:
        return False


def test_m5_2_canvas_swimlanes_marquee_multidrag_cursor_space_and_zero_copy_ramps() -> None:
    """Verify swimlanes, box marquee selection, synchronized multi-drag, Space+alias+Enter, and 0-copy Curve/Gradient."""
    asset = ParticleGraphAsset()
    defs = particle_graph_node_definitions(asset)
    model = ParticleEmitterGraphAuthoringModel(asset.emitters[0], definition_set=defs)
    lanes = model.stage_swimlanes()
    assert [lane["stage"] for lane in lanes] == ["init", "update", "rendering"]

    n1 = model.add_node("common.constant.f32", 80.0, 20.0, value=1.0)
    n2 = model.add_node("common.constant.f32", 80.0, 110.0, value=2.0)
    curve_node = model.add_node("common.curve.sample", 320.0, 20.0)
    grad_node = model.add_node("common.gradient.sample", 320.0, 120.0)
    assert any(f.data_type == "curve" for f in model.get_node_type(curve_node).inline_fields)
    assert any(f.data_type == "gradient" for f in model.get_node_type(grad_node).inline_fields)

    view = NodeGraphView()
    view.bind_graph(model)
    view.on_selection_changed = lambda nodes, link, _rec: (
        view.project_selection(nodes, link) or True
    )
    drag_events: list[tuple[str, str]] = []
    view.on_node_drag_start = lambda uid: drag_events.append(("start", uid))
    view.on_node_drag_end = lambda uid: drag_events.append(("end", uid))
    created_payloads: list[dict] = []
    view.on_node_creation_command = lambda payload: (
        created_payloads.append(payload) or True
    )

    ctx = _DummyGUIContext()

    # After warming the cache, rendering the idle graph should issue no deep copies.
    view.render(ctx)
    deepcopy_calls: list[object] = []
    orig_deepcopy = copy.deepcopy

    def _spy_deepcopy(obj, memo=None):
        deepcopy_calls.append(type(obj).__name__)
        return orig_deepcopy(obj, memo)

    copy.deepcopy = _spy_deepcopy
    try:
        view.render(ctx)
    finally:
        copy.deepcopy = orig_deepcopy
    assert deepcopy_calls == []

    # 2. Marquee box selection across n1 and n2 (starting in empty space above all nodes)
    l1 = view.get_layout(n1.uid)
    l2 = view.get_layout(n2.uid)
    assert l1 is not None and l2 is not None
    top_empty_y = min(lay.sy for lay in view._layouts.values()) - 20.0
    ctx.mouse_x = l1.sx + 10.0
    ctx.mouse_y = max(2.0, top_empty_y)
    ctx.mouse_clicked[0] = True
    ctx.mouse_down[0] = True
    view.render(ctx)

    ctx.mouse_clicked[0] = False
    ctx.mouse_x = l1.sx + l1.w - 10.0
    ctx.mouse_y = l2.sy + l2.h + 10.0
    view.render(ctx)
    ctx.mouse_down[0] = False
    view.render(ctx)
    assert n1.uid in view.selected_nodes and n2.uid in view.selected_nodes

    # 3. Synchronized multi-node drag moves both n1 and n2 together
    before_p1 = (n1.pos_x, n1.pos_y)
    before_p2 = (n2.pos_x, n2.pos_y)
    view.render(ctx)
    l1 = view.get_layout(n1.uid)
    ctx.mouse_x = l1.sx + l1.w * 0.5
    ctx.mouse_y = l1.sy + 12.0
    ctx.mouse_clicked[0] = True
    ctx.mouse_down[0] = True
    view.render(ctx)

    ctx.mouse_clicked[0] = False
    ctx.drag_dx = 45.0
    ctx.drag_dy = 30.0
    view.render(ctx)
    ctx.mouse_down[0] = False
    view.render(ctx)
    assert np.isclose(n1.pos_x - before_p1[0], 45.0) and np.isclose(n1.pos_y - before_p1[1], 30.0)
    assert np.isclose(n2.pos_x - before_p2[0], 45.0) and np.isclose(n2.pos_y - before_p2[1], 30.0)

    # 4. Space opens creation palette at mouse cursor + alias search ("set4") + Enter spawns Sample External Buffer
    assert "set4" in node_search_aliases("particle.buffer.load")
    assert "*" in node_search_aliases("common.math.multiply")
    assert model._definitions.get("particle.output.gaussian_splat") is None
    assert model._definitions.get("particle.neural.force_field") is None
    ctx.mouse_x = 612.0
    ctx.mouse_y = 488.0
    expected_gx, expected_gy = view.screen_to_graph(612.0, 488.0)
    ctx.keys_pressed = {KEY_SPACE}
    view.render(ctx)
    ctx.keys_pressed = set()
    assert view._node_create_request is not None
    assert np.isclose(view._node_create_request["gx"], expected_gx)
    assert np.isclose(view._node_create_request["gy"], expected_gy)

    ctx.search_query = "set4"
    ctx.keys_pressed = {KEY_ENTER}
    view.render(ctx)
    ctx.keys_pressed = set()
    assert len(created_payloads) == 1
    assert created_payloads[0]["type_id"] == "particle.buffer.load"


def test_m5_2_inspector_no_flicker_unlocked_interfaces_and_150ms_live_preview() -> None:
    """Verify Inspector renders all widgets without mid-loop early return, unlocks Data Interfaces, and runs 150ms save-free live compile."""
    assert ParticleGraphEditorPanel._HIDDEN_INTERNAL_RESOURCE_NODE_TYPES == frozenset()
    vf = ParticleGraphEditorPanel._new_data_interface("vector_field", "WindVF")
    sdf = ParticleGraphEditorPanel._new_data_interface("sdf", "ObstacleSDF")
    ext = ParticleGraphEditorPanel._new_data_interface(
        "external_tensor", "ForceLUT", binding_slot=2, element_count=16
    )
    assert vf.kind == "vector_field" and sdf.kind == "sdf_volume" and ext.kind == "external_tensor"

    panel = ParticleGraphEditorPanel()
    assert panel._model is not None

    # Add Sprite Output in rendering and test Inspector property loop does not early-return
    out_node = next(n for n in panel._model.nodes if n.type_id == "particle.output.sprite")
    panel._select_canvas_node(out_node.uid)
    ctx = _DummyGUIContext()
    changes: list[tuple[str, str, object, object]] = []
    panel._on_node_data_changed = lambda uid, k, old, new: changes.append((uid, k, old, new))
    from infernux.engine.i18n import t
    label = t("particle_graph_editor.property_receive_scene_lighting")
    ctx.checkbox_overrides[f"{label}##particle_node_receive_scene_lighting"] = True
    panel._render_node_properties(ctx)
    assert len(changes) == 1 and changes[0][1] == "receive_scene_lighting"
    assert any("soft_distance" in lbl for lbl in ctx.drawn_labels)
    assert any("particle_node_sort" in lbl for lbl in ctx.drawn_labels)

    # Test 150ms debounced save-free live preview compilation on valid graph
    panel.request_live_preview_compile(now_s=10.0)
    assert panel.tick_live_preview_compile(now_s=10.05) is False
    assert panel.tick_live_preview_compile(now_s=10.20) is True
    assert panel._live_preview_program is not None
    assert panel._draft_compile_error == ""
    assert panel._view.error_nodes == {}
    assert panel._file_path == ""

    # An unbound Sample External Buffer node connected into Update highlights its node.
    update_sources = {lk.source_node for lk in panel._model.links if lk.source_pin == "out"}
    update_tail = next(
        n.uid
        for n in panel._model.nodes
        if panel._model.stage_for_uid(n.uid) == "update" and n.uid not in update_sources
    )
    bad_load = panel._model.add_node("particle.buffer.load", 320.0, 230.0, interface="")
    set_c0 = panel._model.add_node("particle.attribute.custom0", 520.0, 230.0)
    panel._model.add_link(update_tail, "out", set_c0.uid, "in")
    panel._model.add_link(bad_load.uid, "value", set_c0.uid, "value")
    panel.request_live_preview_compile(now_s=20.0)
    assert panel.tick_live_preview_compile(now_s=20.20) is False
    assert "ExternalTensorInterface" in panel._draft_compile_error
    assert bad_load.uid in panel._view.error_nodes

    panel._view.render(ctx)
    bad_layout = panel._view.get_layout(bad_load.uid)
    assert bad_layout is not None
    ctx.mouse_x = bad_layout.sx + 10.0
    ctx.mouse_y = bad_layout.sy + 10.0
    panel._view.render(ctx)
    assert any("ExternalTensorInterface" in tip for tip in ctx.tooltips)


# External buffer bindings and user-space GPU 3DGS primitives


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_external_tensor_binding_publishes_a_generation_until_explicit_rebind(device: str, engine, monkeypatch) -> None:
    from infernux import compute
    from infernux.components import ParticleSystem

    host = engine._acquire_compute_host()
    monkeypatch.setattr(compute, "_native_compute_host", lambda: host)
    try:
        interface = ExternalTensorInterface(stable_id="snapshot-weights", element_count=16)
        source = nn.tensor(np.zeros((16, 4), dtype=np.float32), device=device)
        system = ParticleSystem()
        system.set_external_tensor(interface.stable_id, source)
        source.copy_(nn.tensor(np.ones(source.shape, dtype=np.float32), device=device))
        np.testing.assert_array_equal(system.get_external_tensor(interface.stable_id).cpu().numpy(), 0)
        system._resolve_external_tensor_gpu_buffer(interface.to_dict())
        published = system._gpu_external_tensor_cache[interface.stable_id]
        assert published.device == "gpu"
        system._runtime_rebuild_pending = False
        source.copy_(nn.tensor(np.full(source.shape, 2.0, dtype=np.float32), device=device))
        np.testing.assert_array_equal(published.cpu().numpy(), 0)
        assert not system._runtime_rebuild_pending
        system.set_external_tensor(interface.stable_id, source)
        assert system._runtime_rebuild_pending
        system._resolve_external_tensor_gpu_buffer(interface.to_dict())
        np.testing.assert_array_equal(system._gpu_external_tensor_cache[interface.stable_id].cpu().numpy(), 2)
        np.testing.assert_array_equal(published.cpu().numpy(), 0)

        # Direct compute.Buffer binding is also supported without converting to NumPy.
        buf = compute.buffer(np.full((16, 4), 5.0, dtype=np.float32), dtype="float4", device=device)
        system.set_external_tensor(interface.stable_id, buf)
        system._resolve_external_tensor_gpu_buffer(interface.to_dict())
        np.testing.assert_array_equal(system._gpu_external_tensor_cache[interface.stable_id].cpu().numpy(), 5)
    finally:
        host._release_lease()


def test_particle_general_set4_buffer_load_compiles_to_spirv() -> None:
    from infernux.particle.gpu_backend import compile_gpu_particle_spirv

    lut_a = ExternalTensorInterface(stable_id="iface_a", name="VelocityLUT", binding_slot=0, element_count=32)
    lut_b = ExternalTensorInterface(stable_id="iface_b", name="ColorLUT", binding_slot=1, element_count=32)
    update_doc = GraphDocument(
        "particle.update",
        (
            GraphNodeRecord("root.update", "particle.root.update", (0.0, 0.0)),
            GraphNodeRecord("idx0", "common.constant.i32", (20.0, 80.0), {"value": 3}),
            GraphNodeRecord("load_a", "particle.buffer.load", (180.0, 80.0), {"interface": "iface_a"}),
            GraphNodeRecord("load_b", "particle.buffer.load", (180.0, 180.0), {"interface": "iface_b"}),
            GraphNodeRecord("set_c0", "particle.attribute.custom0", (420.0, 0.0), {"composition": "set"}),
            GraphNodeRecord("set_col", "particle.attribute.color", (640.0, 0.0), {"composition": "set"}),
        ),
        (
            GraphLinkRecord("l0", "root.update", "out", "set_c0", "in", PortKind.EXEC),
            GraphLinkRecord("l1", "set_c0", "out", "set_col", "in", PortKind.EXEC),
            GraphLinkRecord("v0", "idx0", "value", "load_a", "index", PortKind.VALUE),
            GraphLinkRecord("v1", "load_a", "value", "set_c0", "value", PortKind.VALUE),
            GraphLinkRecord("v2", "load_b", "value", "set_col", "value", PortKind.VALUE),
        ),
    )
    emitter = ParticleEmitterAsset(
        stable_id="em_buf_load",
        name="ExternalBufferEmitter",
        data_interfaces=(lut_a, lut_b),
        update=update_doc,
    )
    asset = ParticleGraphAsset(stable_id="g_buf_load", name="ExternalBufferGraph", emitters=(emitter,))
    restored = ParticleGraphAsset.from_json(asset.canonical_json())
    assert restored == asset

    hir = ParticleGraphCompiler().compile(restored)
    kernel = ParticleKernelLowerer().lower(hir)
    gpu_program = GpuParticleLowerer().lower(kernel)
    em_gpu = gpu_program.emitters[0]
    assert "[[vk::binding(0, 4)]] StructuredBuffer<float4> inx_external_tensor_0;" in em_gpu.update
    assert "[[vk::binding(1, 4)]] StructuredBuffer<float4> inx_external_tensor_1;" in em_gpu.update
    assert "inx_load_external_buffer_0(" in em_gpu.update
    assert "inx_load_external_buffer_1(" in em_gpu.update

    spirv = compile_gpu_particle_spirv(gpu_program)
    assert len(spirv["emitters"][0]["stages"]["update"]) > 0
    assert len(spirv["emitters"][0]["stages"]["rendering"]) > 0


def test_user_space_gpu_3dgs_pipeline_via_engine_primitives(engine, tmp_path, monkeypatch) -> None:
    """Build a complete GPU tile-based 3D Gaussian Splatting pipeline purely from general engine primitives."""
    from infernux import compute
    from infernux.engine.project_context import using_project_root
    import infernux._compiler.slang as _slang_mod

    host = engine._acquire_compute_host()
    monkeypatch.setattr(compute, "_native_compute_host", lambda: host)
    monkeypatch.setattr(_slang_mod, "compiler_cache_root", lambda: tmp_path)
    using_ctx = using_project_root(tmp_path)
    using_ctx.__enter__()
    try:
        # 6 anisotropic 3D Gaussians projected onto a 16x16 framebuffer (2x2 tiles of 8x8 pixels)
        W, H, TILE = 16, 16, 8
        TILES_X, TILES_Y = W // TILE, H // TILE
        NUM_TILES = TILES_X * TILES_Y
        N = 6

        means_np = np.array(
            [
                [4.0, 4.0, 1.2],
                [4.5, 4.5, 2.5],
                [11.0, 5.0, 1.8],
                [8.0, 8.0, 3.0],
                [12.0, 12.0, 1.5],
                [7.5, 7.5, 0.9],
            ],
            dtype=np.float32,
        )
        inv_var_np = np.array(
            [
                [0.25, 0.30],
                [0.20, 0.20],
                [0.35, 0.15],
                [0.12, 0.12],
                [0.28, 0.28],
                [0.18, 0.22],
            ],
            dtype=np.float32,
        )
        rgba_np = np.array(
            [
                [0.9, 0.2, 0.1, 0.75],
                [0.1, 0.8, 0.3, 0.65],
                [0.2, 0.4, 0.95, 0.80],
                [0.85, 0.85, 0.2, 0.55],
                [0.7, 0.2, 0.9, 0.70],
                [0.2, 0.9, 0.9, 0.60],
            ],
            dtype=np.float32,
        )

        # 1. GPU count-tiles kernel -> compute.prefix_sum -> emit (tile|depth, idx) -> compute.radix_sort_pairs
        count_kernel = compute.Kernel._from_inline_slang(
            "gs_count_tiles",
            r"""
            [[vk::binding(0, 0)]] StructuredBuffer<float> means;
            [[vk::binding(1, 0)]] StructuredBuffer<float> inv_var;
            [[vk::binding(2, 0)]] StructuredBuffer<int> meta;
            [[vk::binding(3, 0)]] RWStructuredBuffer<uint> counts;
            [shader("compute")]
            [numthreads(64, 1, 1)]
            void main(uint3 tid : SV_DispatchThreadID) {
                uint n = uint(meta[0]);
                uint tiles_x = uint(meta[1]);
                uint tiles_y = uint(meta[2]);
                uint tile_sz = uint(meta[3]);
                uint i = tid.x;
                if (i >= n) return;
                float mx = means[i * 3u + 0u];
                float my = means[i * 3u + 1u];
                float rx = 3.0f / sqrt(max(inv_var[i * 2u + 0u], 1e-4f));
                float ry = 3.0f / sqrt(max(inv_var[i * 2u + 1u], 1e-4f));
                int tx0 = clamp(int(floor((mx - rx) / float(tile_sz))), 0, int(tiles_x) - 1);
                int tx1 = clamp(int(floor((mx + rx) / float(tile_sz))), 0, int(tiles_x) - 1);
                int ty0 = clamp(int(floor((my - ry) / float(tile_sz))), 0, int(tiles_y) - 1);
                int ty1 = clamp(int(floor((my + ry) / float(tile_sz))), 0, int(tiles_y) - 1);
                counts[i] = uint((tx1 - tx0 + 1) * (ty1 - ty0 + 1));
            }
            """,
            "main",
            None,
            complete_writes=("counts",),
        )

        emit_kernel = compute.Kernel._from_inline_slang(
            "gs_emit_pairs",
            r"""
            [[vk::binding(0, 0)]] StructuredBuffer<float> means;
            [[vk::binding(1, 0)]] StructuredBuffer<float> inv_var;
            [[vk::binding(2, 0)]] StructuredBuffer<uint> offsets;
            [[vk::binding(3, 0)]] StructuredBuffer<int> meta;
            [[vk::binding(4, 0)]] RWStructuredBuffer<uint> out_keys;
            [[vk::binding(5, 0)]] RWStructuredBuffer<uint> out_vals;
            [shader("compute")]
            [numthreads(64, 1, 1)]
            void main(uint3 tid : SV_DispatchThreadID) {
                uint n = uint(meta[0]);
                uint tiles_x = uint(meta[1]);
                uint tiles_y = uint(meta[2]);
                uint tile_sz = uint(meta[3]);
                uint i = tid.x;
                if (i >= n) return;
                float mx = means[i * 3u + 0u];
                float my = means[i * 3u + 1u];
                float mz = means[i * 3u + 2u];
                float rx = 3.0f / sqrt(max(inv_var[i * 2u + 0u], 1e-4f));
                float ry = 3.0f / sqrt(max(inv_var[i * 2u + 1u], 1e-4f));
                int tx0 = clamp(int(floor((mx - rx) / float(tile_sz))), 0, int(tiles_x) - 1);
                int tx1 = clamp(int(floor((mx + rx) / float(tile_sz))), 0, int(tiles_x) - 1);
                int ty0 = clamp(int(floor((my - ry) / float(tile_sz))), 0, int(tiles_y) - 1);
                int ty1 = clamp(int(floor((my + ry) / float(tile_sz))), 0, int(tiles_y) - 1);
                uint depth_u16 = min(uint(clamp(mz, 0.0f, 16.0f) * 4095.0f), 65535u);
                uint cursor = offsets[i];
                for (int ty = ty0; ty <= ty1; ++ty) {
                    for (int tx = tx0; tx <= tx1; ++tx) {
                        uint tile_id = uint(ty) * tiles_x + uint(tx);
                        out_keys[cursor] = (tile_id << 16u) | depth_u16;
                        out_vals[cursor] = i;
                        cursor += 1u;
                    }
                }
            }
            """,
            "main",
            None,
            complete_writes=("out_keys", "out_vals"),
        )

        raster_kernel = compute.Kernel._from_inline_slang(
            "gs_tile_raster",
            r"""
            [[vk::binding(0, 0)]] StructuredBuffer<float> means;
            [[vk::binding(1, 0)]] StructuredBuffer<float> inv_var;
            [[vk::binding(2, 0)]] StructuredBuffer<float> rgba;
            [[vk::binding(3, 0)]] StructuredBuffer<uint> sorted_keys;
            [[vk::binding(4, 0)]] StructuredBuffer<uint> sorted_vals;
            [[vk::binding(5, 0)]] StructuredBuffer<int> meta;
            [[vk::binding(6, 0)]] RWStructuredBuffer<float> out_img;
            [shader("compute")]
            [numthreads(64, 1, 1)]
            void main(uint3 tid : SV_DispatchThreadID) {
                uint width = uint(meta[0]);
                uint height = uint(meta[1]);
                uint tiles_x = uint(meta[2]);
                uint tile_sz = uint(meta[3]);
                uint pair_count = uint(meta[4]);
                uint pix = tid.x;
                if (pix >= width * height) return;
                uint px = pix % width;
                uint py = pix / width;
                uint tile_id = (py / tile_sz) * tiles_x + (px / tile_sz);
                float fx = float(px) + 0.5f;
                float fy = float(py) + 0.5f;
                float T = 1.0f;
                float3 acc = float3(0.0f, 0.0f, 0.0f);
                for (uint k = 0u; k < pair_count; ++k) {
                    uint key_tile = sorted_keys[k] >> 16u;
                    if (key_tile != tile_id) continue;
                    uint gid = sorted_vals[k];
                    float dx = fx - means[gid * 3u + 0u];
                    float dy = fy - means[gid * 3u + 1u];
                    float power = -0.5f * (inv_var[gid * 2u + 0u] * dx * dx + inv_var[gid * 2u + 1u] * dy * dy);
                    float alpha = min(0.99f, rgba[gid * 4u + 3u] * exp(power));
                    if (alpha < 1.0f / 255.0f) continue;
                    float3 col = float3(rgba[gid * 4u + 0u], rgba[gid * 4u + 1u], rgba[gid * 4u + 2u]);
                    acc += T * alpha * col;
                    T *= (1.0f - alpha);
                }
                uint base = pix * 4u;
                out_img[base + 0u] = acc.x;
                out_img[base + 1u] = acc.y;
                out_img[base + 2u] = acc.z;
                out_img[base + 3u] = 1.0f - T;
            }
            """,
            "main",
            None,
            complete_writes=("out_img",),
        )

        means_buf = compute.buffer(means_np.reshape(-1), dtype=np.float32, device="gpu")
        inv_var_buf = compute.buffer(inv_var_np.reshape(-1), dtype=np.float32, device="gpu")
        rgba_buf = compute.buffer(rgba_np.reshape(-1), dtype=np.float32, device="gpu")
        counts_buf = compute.buffer(shape=N, dtype=np.uint32, device="gpu")
        grid_meta = compute.buffer(np.asarray([N, TILES_X, TILES_Y, TILE], dtype=np.int32), device="gpu")

        compute.launch(count_kernel, (means_buf, inv_var_buf, grid_meta, counts_buf, 1, 1, 1))
        excl_offsets = compute.prefix_sum(counts_buf, exclusive=True)
        incl_offsets = compute.prefix_sum(counts_buf, exclusive=False)
        total_pairs = int(incl_offsets.get_data(offset=N - 1, count=1).numpy(copy=False)[0])
        assert total_pairs >= N

        keys_buf = compute.buffer(shape=total_pairs, dtype=np.uint32, device="gpu")
        vals_buf = compute.buffer(shape=total_pairs, dtype=np.uint32, device="gpu")
        compute.launch(emit_kernel, (means_buf, inv_var_buf, excl_offsets, grid_meta, keys_buf, vals_buf, 1, 1, 1))
        sorted_keys, sorted_vals = compute.radix_sort_pairs(keys_buf, vals_buf)

        # Also verify Tensor-level prefix_sum and radix_sort_pairs interop on GPU without host roundtrips
        t_keys = nn.Tensor(sorted_keys.get_data().numpy(copy=False)[::-1].copy(), dtype="uint32", device="gpu")
        t_vals = nn.Tensor(np.arange(total_pairs, dtype=np.uint32), dtype="uint32", device="gpu")
        t_sk, t_sv = compute.radix_sort_pairs(t_keys, t_vals)
        assert isinstance(t_sk, nn.Tensor) and t_sk.device == "gpu"
        np.testing.assert_array_equal(t_sk.cpu().numpy(), sorted_keys.get_data().numpy(copy=False))

        sk_np = sorted_keys.get_data().numpy(copy=False)
        assert np.all(sk_np[:-1] <= sk_np[1:])

        out_tensor = nn.Tensor.zeros((H, W, 4), dtype="float32", device="gpu")
        raster_meta = compute.buffer(np.asarray([W, H, TILES_X, TILE, total_pairs], dtype=np.int32), device="gpu")
        compute.launch(
            raster_kernel,
            (means_buf, inv_var_buf, rgba_buf, sorted_keys, sorted_vals, raster_meta, out_tensor, (W * H + 63) // 64, 1, 1),
        )
        compute.flush()
        gpu_img = out_tensor.cpu().numpy()

        # Reference NumPy front-to-back splat rasterizer
        order = np.argsort(np.minimum((np.clip(means_np[:, 2], 0.0, 16.0) * 4095.0).astype(np.uint32), 65535), kind="stable")
        yy, xx = np.meshgrid(np.arange(H, dtype=np.float32) + 0.5, np.arange(W, dtype=np.float32) + 0.5, indexing="ij")
        ref_rgb = np.zeros((H, W, 3), dtype=np.float32)
        ref_T = np.ones((H, W), dtype=np.float32)
        for gid in order:
            rx = 3.0 / np.sqrt(max(float(inv_var_np[gid, 0]), 1e-4))
            ry = 3.0 / np.sqrt(max(float(inv_var_np[gid, 1]), 1e-4))
            tx0 = int(np.clip(np.floor((means_np[gid, 0] - rx) / TILE), 0, TILES_X - 1))
            tx1 = int(np.clip(np.floor((means_np[gid, 0] + rx) / TILE), 0, TILES_X - 1))
            ty0 = int(np.clip(np.floor((means_np[gid, 1] - ry) / TILE), 0, TILES_Y - 1))
            ty1 = int(np.clip(np.floor((means_np[gid, 1] + ry) / TILE), 0, TILES_Y - 1))
            tile_mask = (
                ((xx // TILE) >= tx0)
                & ((xx // TILE) <= tx1)
                & ((yy // TILE) >= ty0)
                & ((yy // TILE) <= ty1)
            )
            dx = xx - means_np[gid, 0]
            dy = yy - means_np[gid, 1]
            power = -0.5 * (inv_var_np[gid, 0] * dx * dx + inv_var_np[gid, 1] * dy * dy)
            alpha = np.where(tile_mask, np.minimum(0.99, rgba_np[gid, 3] * np.exp(power)), 0.0)
            alpha = np.where(alpha >= (1.0 / 255.0), alpha, 0.0)
            ref_rgb += (ref_T * alpha)[..., None] * rgba_np[gid, :3]
            ref_T *= (1.0 - alpha)
        ref_img = np.concatenate([ref_rgb, (1.0 - ref_T)[..., None]], axis=-1)
        np.testing.assert_allclose(gpu_img, ref_img, rtol=1e-4, atol=1e-4)
        assert NUM_TILES == 4
    finally:
        using_ctx.__exit__(None, None, None)
        host._release_lease()
