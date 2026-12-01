from __future__ import annotations

from types import SimpleNamespace

import pytest

from infernux.engine.ui.scene_view_panel import SceneViewPanel
from infernux.engine.ui._scene_view_worlds import WorldViewState


def test_planar_focus_does_not_hide_mesh_read_failure():
    class MeshRenderer:
        @staticmethod
        def get_positions():
            raise RuntimeError("mesh storage unavailable")

    with pytest.raises(RuntimeError, match="mesh storage unavailable"):
        SceneViewPanel._planar_visible_side(SimpleNamespace(), MeshRenderer())


def test_transform_only_object_has_explicit_point_bounds():
    game_object = SimpleNamespace(
        get_cpp_component=lambda _name: None,
        get_children=lambda: [],
        transform=SimpleNamespace(position=SimpleNamespace(x=1.0, y=2.0, z=3.0)),
    )

    assert SceneViewPanel._compute_object_bounds(game_object) == (
        (1.0, 2.0, 3.0),
        1.0,
    )


def test_scene_render_progress_requires_a_continuous_gap_and_resets_on_recovery():
    view = WorldViewState()
    view.world_id = 1
    assert not view.sample_scene_render(25, 0.0)
    assert not view.sample_scene_render(26, 0.75)
    assert not view.sample_scene_render(26, 1.50)
    assert view.sample_scene_render(26, 1.75)
    assert view.scene_fps_text == 'Scene FPS: 0'
    assert not view.sample_scene_render(27, 2.0)
    assert view.scene_fps_text == 'Scene FPS: --'
    assert view.sample_scene_render(27, 3.0)

    view.reset_scene_render_sample()
    assert not view.sample_scene_render(27, 5.0)
    assert view.sample_scene_render(27, 6.0)
    view.world_id = 2
    assert not view.sample_scene_render(27, 6.1)
    assert not view.sample_scene_render(1, 7.2)
