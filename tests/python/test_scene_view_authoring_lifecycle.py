"""Scene View gestures and ownership using native objects and camera rays.

The tests call the production gesture/lifecycle entry points. They do not
replace picking with a claim about GUI hit testing or particle GPU output.
"""

from types import SimpleNamespace

import pytest

from infernux.components import ParticleSystem
from infernux.components.builtin import Camera
from infernux.engine.interaction import EditorInteractionCore
from infernux.engine.interaction.selection import ScenePickMode
from infernux.engine.ui.core_panel_interactions import hierarchy_panel_interaction, scene_view_panel_interaction
from infernux.engine.ui.scene_view_panel import SceneViewPanel, TOOL_SCALE
from infernux.engine.undo import UndoManager
from infernux.lib import InputManager, SceneManager, Vector3


class _NativeViewportHost:
    def __init__(self, engine):
        self.native = engine

    def get_native_engine(self):
        return self.native

    def __getattr__(self, name):
        return getattr(self.native, name)


class _CameraRays:
    def __init__(self, camera):
        self.camera = camera
        self.editor_camera = SimpleNamespace(position=camera.transform.position)

    def screen_to_world_ray(self, x, y, width, height):
        origin, direction = self.camera.screen_point_to_ray(x, y, width, height)
        return (*origin, *direction)


@pytest.fixture
def viewport(engine, scene):
    previous_undo = UndoManager.instance()
    core = EditorInteractionCore()
    undo = UndoManager(core.action_journal)
    panel = SceneViewPanel(engine=_NativeViewportHost(engine))
    core.panels.register_type("hierarchy", hierarchy_panel_interaction(core.scene_objects))
    core.panels.register_type("scene_view", scene_view_panel_interaction(core.scene_objects))
    core.panels.bind_view("scene_view", "scene_view", panel)
    core.focus.activate_panel("scene_view", view_id="scene_view", record_history=False)
    panel.on_enable()
    try:
        yield panel, core, undo, scene
    finally:
        panel.on_disable()
        core.shutdown()
        UndoManager._instance = previous_undo


def test_point_pick_cycles_visible_surfaces_and_only_the_front_prefab_root(viewport):
    panel, core, _, scene = viewport
    a, b, c, d, off_ray = [scene.create_game_object(name) for name in "ABCDE"]
    b.set_parent(a)
    off_ray.set_parent(a)
    c.set_parent(a)
    d.set_parent(b)
    c.add_component("MeshRenderer")
    d.add_component("MeshRenderer")

    # Empty grouping nodes must never displace the visible surface.
    host = panel._engine
    host.pick_scene_icon_object_ids = lambda *_: ()
    host.pick_scene_object_ids = lambda *_: [c.id, d.id]
    host.screen_to_world_ray = lambda *_: None
    host.request_scene_object_pick = lambda *_: 1
    host.query_scene_object_pick = lambda _: {"status": "completed", "object_id": d.id}
    vp = SimpleNamespace(width=800, height=600)
    picked = []
    def publish(oid, mode):
        picked.append((oid, mode))
        if mode == ScenePickMode.REPLACE:
            core.selection.select_scene_object(oid, owner_id="scene_view")

    panel.set_on_object_picked(publish)

    def click(expected, x=40, mode=ScenePickMode.REPLACE):
        panel._select_scene_point(vp, (x, 30), mode)
        assert not picked
        panel._poll_scene_object_pick()
        assert picked.pop() == (expected.id if expected else 0, mode)

    click(d)
    click(c, x=50)
    click(d)
    a.prefab_guid = b.prefab_guid = d.prefab_guid = "prefab"
    a.prefab_root = True
    core.selection.clear()
    for expected in (a, d, c, a):
        click(expected)

    # Choosing the root via the tree lets the next Scene click enter it.
    core.selection.select_scene_object(a.id, owner_id="hierarchy")
    click(d)
    click(d, mode=ScenePickMode.TOGGLE)
    click(d, mode=ScenePickMode.EXTEND)
    click(a)

    panel._select_scene_point(vp, (100, 30))
    core.selection.select_scene_object(off_ray.id, owner_id="scene_view", record_history=False)
    panel._poll_scene_object_pick()
    assert not picked

    # An empty pixel through an oversized mesh bound must also miss its parent.
    host.query_scene_object_pick = lambda _: {"status": "completed", "object_id": 0}
    click(None, x=100)


def test_modified_picks_preserve_active_object_and_prefab_membership(viewport):
    _, core, _, scene = viewport
    root, child, other = [scene.create_game_object(name) for name in ("Root", "Child", "Other")]
    child.set_parent(root)
    root.prefab_guid = child.prefab_guid = "prefab"
    root.prefab_root = True
    selection = core.selection
    selection.select_scene_object(other.id, owner_id="hierarchy")
    selection.modify_scene_pick(child, ScenePickMode.EXTEND)
    assert selection.scene_object_ids() == (other.id, root.id)
    selection.modify_scene_pick(child, ScenePickMode.EXTEND)
    assert selection.primary_scene_object_id() == child.id
    selection.modify_scene_pick(other, ScenePickMode.EXTEND)
    assert selection.scene_object_ids() == (other.id, root.id, child.id)
    assert selection.primary_scene_object_id() == other.id
    selection.modify_scene_pick(child, ScenePickMode.TOGGLE)
    assert selection.scene_object_ids() == (other.id,)
    selection.modify_scene_pick(other, ScenePickMode.EXTEND)
    assert not selection.scene_object_ids()


def _begin_scale(viewport, scale, space, handle):
    panel, core, _, scene = viewport
    owner = scene.create_game_object("Scaled Object")
    owner.transform.local_scale = Vector3(*scale)
    camera_owner = scene.create_game_object("Ray Camera")
    camera_owner.transform.position = Vector3(0.0, 0.0, -10.0)
    rays = _CameraRays(camera_owner.add_component(Camera))
    panel._coord_space = space
    panel._gizmo_tool_mode = TOOL_SCALE
    core.selection.select_scene_object(owner.id, owner_id="scene_view", record_history=False)
    assert panel._start_gizmo_drag(
        rays, handle, SimpleNamespace(is_key_down=lambda _key: False), 60.0, 40.0, 100.0, 100.0, TOOL_SCALE
    )
    return owner, rays


@pytest.mark.parametrize("space,handle", [(1, 1), (0, 4)])
def test_scale_preserves_mirroring_and_undo_redo(viewport, space, handle):
    panel, _, undo, _ = viewport
    owner, rays = _begin_scale(viewport, (-2.0, 3.0, -4.0), space, handle)
    before = tuple(owner.transform.local_scale)
    panel._drag_scale(rays, 70.0, 30.0, 100.0, 100.0)
    changed = tuple(owner.transform.local_scale)
    panel._update_gizmo_drag_transaction()
    panel._finish_gizmo_drag(TOOL_SCALE, commit=True)
    assert changed != pytest.approx(before)
    assert changed[0] < 0 and changed[1] > 0 and changed[2] < 0
    undo.undo()
    assert tuple(owner.transform.local_scale) == pytest.approx(before)
    undo.redo()
    assert tuple(owner.transform.local_scale) == pytest.approx(changed)


@pytest.mark.parametrize("transition", ["hidden", "hidden_tab_measurement", "disable", "visible_focus_loss"])
def test_camera_capture_ends_when_scene_view_retires(viewport, transition):
    panel, core, _, _ = viewport
    context = SimpleNamespace(get_global_mouse_pos_x=lambda: 150.0, get_global_mouse_pos_y=lambda: 250.0)
    panel._begin_camera_capture(context)
    assert InputManager.instance().is_editor_mouse_capture_active
    assert core.focus.snapshot.capture_owner_id == "scene_view.camera"
    core.focus.activate_panel("game_view", view_id="game_view", record_history=False)
    if transition == "hidden":
        panel._on_not_visible(context)
        panel._on_not_visible(context)
    elif transition == "hidden_tab_measurement":
        panel._content_presented_this_frame = False
        panel._content_visible_previous_frame = True
        panel._on_visible_pre(context)
        panel.on_render_content(context)
        assert not panel._scene_viewport_presented
    elif transition == "visible_focus_loss":
        panel._content_presented_this_frame = True
        panel._on_visible_pre(context)
    else:
        panel.on_disable()
    assert not panel._camera_capture_active
    assert not InputManager.instance().is_editor_mouse_capture_active
    assert not core.focus.snapshot.capture_owner_id
    assert panel._camera_capture_restore_pos is None


@pytest.mark.parametrize("owner_state", ["additive", "inactive"])
def test_particle_preview_resolves_selected_loaded_scene(viewport, owner_state):
    panel, core, _, active = viewport
    manager = SceneManager.instance()
    other = manager.create_scene("Additive Preview")
    manager.set_active_scene(active)
    owner_scene = other if owner_state == "additive" else active
    owner = owner_scene.create_game_object("Selected Emitter")
    component = owner.add_component(ParticleSystem)
    if owner_state == "inactive":
        owner.active = False
    core.selection.select_scene_object(owner.id, owner_id="scene_view", record_history=False)
    assert manager.get_active_scene().world_id == active.world_id
    if owner_state == "inactive":
        assert panel._particle_preview_component is None
        return
    assert panel._particle_preview_component is component
    assert panel._particle_preview_object.id == owner.id
    if owner_state == "additive":
        manager.set_active_scene(other)
        panel._restore_particle_preview_selection()
        assert panel._particle_preview_component is component
        manager.set_active_scene(active)
        panel._restore_particle_preview_selection()
        assert panel._particle_preview_component is component
        manager.unload_scene(other)
        panel._restore_particle_preview_selection()
        assert panel._particle_preview_component is None
    else:
        owner.active = False
        panel._tick_particle_preview(0.0)
        assert panel._particle_preview_component is None


def test_scene_view_error_and_presentation_across_engine_wrappers():
    from infernux.engine.engine import Engine

    wrapper = object.__new__(Engine)
    wrapper._engine = None
    assert wrapper._get_scene_view_error() == ""
    assert wrapper._editor_scene_presentation() == (0, 0, False, 0)

    fake_native = SimpleNamespace(
        has_renderer=True,
        _get_scene_view_error=lambda: "Shader compilation failed",
        _editor_scene_presentation=lambda: (42, 7, True, 7),
    )
    wrapper._engine = fake_native
    assert wrapper._get_scene_view_error() == "Shader compilation failed"
    assert wrapper._editor_scene_presentation() == (42, 7, True, 7)

    panel_none = SceneViewPanel(engine=None)
    assert panel_none._query_scene_view_error() == ""
    assert panel_none._query_scene_presentation() == (0, 0, False, 0)

    panel_wrapped = SceneViewPanel(engine=wrapper)
    assert panel_wrapped._query_scene_view_error() == "Shader compilation failed"
    assert panel_wrapped._query_scene_presentation() == (42, 7, True, 7)

    unready_native = SimpleNamespace(
        has_renderer=False,
        _get_scene_view_error=lambda: (_ for _ in ()).throw(RuntimeError("no renderer")),
        _editor_scene_presentation=lambda: (_ for _ in ()).throw(RuntimeError("no renderer")),
    )
    wrapper._engine = unready_native
    assert wrapper._get_scene_view_error() == ""
    assert wrapper._editor_scene_presentation() == (0, 0, False, 0)
    assert panel_wrapped._query_scene_view_error() == ""
    assert panel_wrapped._query_scene_presentation() == (0, 0, False, 0)
