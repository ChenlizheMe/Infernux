from __future__ import annotations

import importlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from infernux.engine.project_view_settings import (
    load_project_view_settings,
    project_view_settings_path,
    write_project_view_settings_section,
)


def test_local_project_view_settings_preserve_other_sections(tmp_path):
    path = project_view_settings_path(str(tmp_path))

    write_project_view_settings_section(path, "UIEditor", {"zoom": "1.25"})
    write_project_view_settings_section(path, "GameView", {"preset_index": "2"})
    parser = load_project_view_settings(path)
    assert parser["UIEditor"]["zoom"] == "1.25"
    assert parser["GameView"]["preset_index"] == "2"

    write_project_view_settings_section(path, "UIEditor", {"zoom": "0.75"})
    parser = load_project_view_settings(path)
    assert parser["UIEditor"]["zoom"] == "0.75"
    assert parser["GameView"]["preset_index"] == "2"


@pytest.mark.parametrize(
    "panel_module,class_name,loader",
    [
        ("game_view_panel", "GameViewPanel", "_load_resolution_settings"),
        ("ui_editor_panel", "UIEditorPanel", "_load_view_settings"),
    ],
)
def test_opening_editor_views_does_not_create_shared_settings(tmp_path, monkeypatch, panel_module, class_name, loader):
    module = importlib.import_module("infernux.engine.ui." + panel_module)
    monkeypatch.setattr(module, "get_project_root", lambda: str(tmp_path))
    panel = getattr(module, class_name)()
    getattr(panel, loader)()
    assert panel._settings_ini_path() == project_view_settings_path(str(tmp_path))
    assert not (tmp_path / "ProjectSettings").exists()
    assert not (tmp_path / "Library" / "GameView.ini").exists()


def test_fixed_project_output_does_not_lock_user_game_view_resolution(tmp_path, monkeypatch, scene):
    from infernux.lib import InxGUIContext, SceneManager
    from infernux.engine.interaction import ViewCommandService
    from infernux.engine.ui import game_view_panel as module
    from infernux.engine.undo import UndoManager

    monkeypatch.setattr(module, "get_project_root", lambda: str(tmp_path))
    monkeypatch.setattr(UndoManager, "_instance", None)
    monkeypatch.setattr(ViewCommandService, "_instance", None)
    resized = []
    requested = []
    manager = SceneManager.instance()
    world = manager._current_runtime_world_id
    sample = SimpleNamespace(world_id=world, generation=1, simulation_epoch=manager.simulation_epoch,
                             active_scene_id=scene.world_id, active_scene_revision=scene.temporal_discontinuity_revision)
    engine = SimpleNamespace(
        _track_runtime_input_view=lambda panel: None,
        get_play_mode_manager=lambda: None,
        resize_game_render_target=lambda width, height, **options: resized.append((width, height, options)),
        _request_game_screen=lambda _, world, width, height, *, nearest: requested.append((world, width, height, nearest)),
        _acquire_game_screen=lambda _: sample,
        _game_screen_status=lambda _: {"generation": 1, "no_camera": False, "error": ""},
        _game_screen_live_image=lambda _: 1,
    )
    world_view = SimpleNamespace(mode=module.PlayModeState.EDIT, layout=0, input_mode=0, world_id=world, ordinals={world: 1})
    panel = module.GameViewPanel(engine=engine, world_view=world_view)
    panel._display_scale, panel._fit_mode = 0.375, False
    panel._apply_project_output({"build": {"render_output": {"width": 480, "height": 270, "filter": "nearest"}}})

    class Toolbar:
        selected = 0
        combos = []
        drags = []

        def combo(self, name, current, choices, height):
            self.combos.append((name, current, tuple(choices)))
            return self.selected

        def set_next_item_width(self, width):
            pass

        def same_line(self, *args):
            pass

        def label(self, text):
            pass

        def drag_int(self, name, current, *args):
            self.drags.append(name)
            return 1600 if name == "##CW" else 1000

    toolbar = Toolbar()
    for selected, expected in ((0, (1920, 1080)), (2, (2560, 1440)), (5, (1600, 1000))):
        toolbar.selected = selected
        panel._render_resolution_toolbar(toolbar, 1.0)
        assert toolbar.combos and toolbar.combos[-1][0] == "##Resolution"
        assert panel._current_target_resolution() == expected
        panel.prepare_render_target()
        assert resized[-1] == (*expected, {"point_filter": True})
        assert panel.render_target_size == expected

    selected_state = panel._capture_view_state()
    panel._apply_project_output({"build": {"render_output": {"width": 960, "height": 540, "filter": "linear"}}})
    assert panel._capture_view_state() == selected_state
    panel.prepare_render_target()
    assert resized[-1] == (1600, 1000, {"point_filter": False})
    assert panel._display_scale == 0.375 and panel._fit_mode is False
    assert len(toolbar.combos) == 3

    undo = UndoManager()
    toolbar.selected = panel._AUTO_RESOLUTION_INDEX
    panel._render_resolution_toolbar(toolbar, 1.0)
    assert toolbar.combos[-1][2][5:] == ("Custom", "Auto")
    assert toolbar.drags == ["##CW", "##CH"]
    assert panel._fit_mode is True
    assert panel._current_target_resolution() == (0, 0)
    before_measurement = len(resized)
    panel.prepare_render_target()
    assert len(resized) == before_measurement
    assert panel._render_scale_toolbar(toolbar, 1.0) == (0, 0, None)

    screen = SimpleNamespace(logical_width=1200, logical_height=800,
                             framebuffer_width=2400, framebuffer_height=1600, pixel_ratio=3.0)
    published_rects = []
    native = SimpleNamespace(screen_state=screen, get_mouse_button=lambda _: False,
                             _set_world_game_view=lambda *_: None,
                             set_editor_game_viewport=lambda *rects: published_rects.append(rects))
    monkeypatch.setattr(module, "_NativeInputManager", SimpleNamespace(instance=lambda: native))
    monkeypatch.setattr(module.Input, "_game_viewport_origin", (0.0, 0.0))
    monkeypatch.setattr(module.Input, "_game_viewport_size", (0.0, 0.0))
    routed_sizes = []
    monkeypatch.setattr(panel, "_route_game_input", lambda ctx, w, h, clicked: routed_sizes.append((w, h)))

    class Viewport:
        semantic_capture_enabled = False
        available = (600.0, 300.0)
        child = False
        images = []

        def begin_child(self, *args):
            self.child = True
            return True

        def get_dpi_scale(self):
            return 1.0

        def get_item_rect_min_x(self):
            return 20 + self.x

        def get_item_rect_min_y(self):
            return 30 + self.y

        def is_item_hovered(self):
            return False

        def end_child(self):
            self.child = False

        def get_content_region_avail_width(self):
            return self.available[0] if self.child else 1100.0

        def get_content_region_avail_height(self):
            return self.available[1] if self.child else 750.0

        def get_cursor_pos_x(self):
            return 0.0

        get_cursor_pos_y = get_cursor_pos_x

        def set_cursor_pos_x(self, value):
            self.x = value

        def set_cursor_pos_y(self, value):
            self.y = value

        def image(self, texture, width, height, *uv):
            self.images.append((width, height))

        def invisible_button(self, name, width, height):
            assert (width, height) == self.images[-1]

        def record_semantic_item(self, *args):
            pass

        def record_semantic_rect(self, *args):
            semantic_rects.append(args)

        def is_item_clicked(self, button):
            return False

        def get_item_visible_rect(self):
            width, height = self.images[-1]
            return (20 + self.x, 30 + self.y, min(width, self.available[0]), min(height, self.available[1]))

    from infernux.ui import UIButton, UICanvas
    owner = scene.create_game_object("Canvas")
    owner.add_py_component(UICanvas())
    child = scene.create_game_object("Resume")
    child.set_parent(owner)
    child.add_py_component(UIButton())
    semantic_rects = []
    viewport = Viewport()
    for available, expected, capture in (((600.0, 300.0), (1200, 600), False), ((400.0, 500.0), (800, 1000), True)):
        viewport.available = available
        viewport.semantic_capture_enabled = capture
        sample.width, sample.height = expected
        panel._render_game_viewport(viewport, *panel._current_target_resolution(), None,
                                    world_rows=((world, 'ready', '', True),))
        assert requested[-1] == (world, *expected, False)
        assert panel.render_target_size == expected == routed_sizes[-1]
        assert viewport.images[-1] == available
        assert (viewport.x, viewport.y) == (0., 0.)
        assert published_rects[-1][0] == (20, 30, *available)
        assert panel._display_scale == 0.5
        assert [row[-1] for row in semantic_rects] == ([f"game_view.ui_button.{child.id}"] if capture else [])

    assert panel._render_scale_toolbar(toolbar, 1.0) == (800, 1000, None)
    auto_state = panel._capture_view_state()
    panel._apply_project_output({"build": {"render_output": {"width": 480, "height": 270, "filter": "nearest"}}})
    assert panel._capture_view_state() == auto_state
    panel.prepare_render_target()
    assert resized[-1] == (800, 1000, {"point_filter": True})
    panel._save_resolution_settings()
    assert load_project_view_settings(panel._settings_ini_path())["GameView"].getint("preset_index") == panel._AUTO_RESOLUTION_INDEX
    undo.undo()
    assert panel._current_target_resolution() == (1600, 1000)
    assert panel._fit_mode is False
    undo.redo()
    assert panel._current_target_resolution() == (0, 0)
    assert panel._fit_mode is True
    panel._set_resolution_preset(2)
    assert panel._current_target_resolution() == (2560, 1440)
    assert panel._fit_mode is True

    # Zoom changes both the image and its hit rectangle, never the GPU request.
    scale_bar = Mock(spec=InxGUIContext)
    scale_bar.is_item_active.return_value = scale_bar.is_item_deactivated_after_edit.return_value = False
    scale_bar.calc_text_size.return_value = (36., 16.)
    scale_bar.calc_text_width.return_value = 32.
    scale_bar.get_item_rect_max_x.return_value = 160.
    scale_bar.get_window_pos_x.return_value = scale_bar.get_cursor_pos_x.return_value = 0.
    scale_bar.get_window_width.return_value = 920.
    viewport.semantic_capture_enabled = False
    viewport.available = (920., 600.)
    sample.width, sample.height = panel._current_target_resolution()
    requests = len(requested)
    for zoom, size, offset in ((.25, (640., 360.), (140., 120.)),
                               (.5, (1280., 720.), (0., 0.)),
                               (None, (920., 517.5), (0., 41.25))):
        if zoom is None:
            scale_bar.button.side_effect = lambda label, callback, **kwargs: callback()
        else:
            scale_bar.float_slider.return_value = zoom
        settings = panel._render_scale_toolbar(scale_bar, 1.)
        assert settings == (sample.width, sample.height, zoom)
        assert panel._fit_mode is (zoom is None)
        panel._render_game_viewport(viewport, *settings,
                                    world_rows=((world, 'ready', '', True),))
        assert (viewport.x, viewport.y) == offset
        assert viewport.images[-1] == size
        origin = (20. + offset[0], 30. + offset[1])
        visible = tuple(min(a, b) for a, b in zip(viewport.available, size))
        assert published_rects[-1] == ((*origin, *size), (*origin, *visible))
        assert panel.render_target_size == routed_sizes[-1] == (2560, 1440)
        assert len(requested) == requests + 1
    assert panel._display_scale == pytest.approx(920. / 2560.)

    # A new aspect ratio must use the same manual zoom, with independent clipping on each axis.
    scale_bar.button.side_effect = None
    scale_bar.float_slider.return_value = .5
    for preset, target, preview in ((4, (1080, 1920), (190., 0., 540., 960.)),
                                    (5, (1600, 1000), (60., 50., 800., 500.))):
        panel._set_resolution_preset(preset)
        sample.width, sample.height = target
        panel._render_game_viewport(viewport, *panel._render_scale_toolbar(scale_bar, 1.),
                                    world_rows=((world, 'ready', '', True),))
        assert (viewport.x, viewport.y, *viewport.images[-1]) == preview
        assert panel.render_target_size == routed_sizes[-1] == target
