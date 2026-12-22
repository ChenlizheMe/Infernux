"""Waiting presentation never substitutes an old World image for readiness."""
from types import SimpleNamespace as S
from contextlib import nullcontext
import pytest

from infernux.engine.play_mode import PlayModeState
from infernux.engine.ui.viewport_utils import ViewActivityDelay, play_view_load_stage


def test_wait_delay_is_per_world_generation_and_fast_operations_stay_quiet():
    delay = ViewActivityDelay()
    assert not delay.visible(((1, 3),), 1.0)
    assert not delay.visible(((1, 3),), 1.09)
    assert not delay.visible((), 1.1)
    assert not delay.visible(((2, 3),), 1.2)
    assert delay.visible(((2, 3),), 1.41)
    assert not delay.visible(((2, 4),), 1.42)
    assert not delay.visible(((2, 4), (3, 1)), 1.5)
    assert delay.visible(((2, 4), (3, 1)), 1.63)
    assert not delay.visible(((3, 1),), 1.64)
    assert delay.visible(((3, 1),), 1.71)
    assert not delay.visible((), 1.72)


def test_play_waits_for_current_world_generation_without_overlay(monkeypatch):
    from infernux.engine.ui import game_view_panel as game, viewport_utils

    now, current = [1.0], [None]
    previous = S(world_id=1, generation=8)
    status = dict(generation=3, no_camera=False, error="", wait_reason="")
    native = S(get_mouse_button=lambda _: False, set_editor_game_viewport=lambda *_: None)
    monkeypatch.setattr(game, "_NativeInputManager", S(instance=lambda: native))
    from infernux.lib import _Infernux
    scene = S(world_id=7, temporal_discontinuity_revision=4)
    manager = S(get_active_scene=lambda: scene, simulation_epoch=2)
    monkeypatch.setattr(game, "_SM", S(instance=lambda: manager))
    monkeypatch.setattr(_Infernux, "_RuntimeWorldScope", lambda _world: nullcontext())
    monkeypatch.setattr(game, "_pc", lambda: now[0])
    monkeypatch.setattr(game.Input, "set_game_focused", lambda *_: None)
    monkeypatch.setattr(game.Input, "set_game_viewport_size", lambda *_: None)
    cards, retained, routes = [], [], []
    monkeypatch.setattr(viewport_utils, "draw_view_load_progress", lambda *args: cards.append(args[-1]))
    panel = S(
        _world_view=S(world_id=2, layout=0, ordinals={2: 1}, mode=PlayModeState.PLAYING),
        _play_presentation_samples=((1, 1, previous),), _play_preparing=False,
        _play_ready_worlds=None, _single_screen_world=0,
        _engine=S(_acquire_game_screen=lambda _: current[0], _game_screen_status=lambda _: status),
        _statistics=S(visible=False), _screen_consumers={}, _captured_world_id=0,
        _load_activity_delay=ViewActivityDelay(),
        _viewport_cells=lambda *_: (640, 360, 0, 0, 1), _screen_extent=lambda *_: (640, 360),
        _request_screen=lambda world, _w, _h, requested: requested.add(world),
        _draw_retained_presentation=lambda _ctx, samples, *_: retained.append(samples),
        _publish_game_routing=lambda _native, worlds, _routes: routes.append(worlds),
        _is_current_game_screen=game.GameViewPanel._is_current_game_screen,
        _hidden_screen_sample=None, _begin_single_world_handoff=lambda _world: None,
    )
    ended, labels = [], []
    ctx = S(begin_child=lambda *_: True, end_child=lambda: ended.append(True),
            get_content_region_avail_width=lambda: 640, get_content_region_avail_height=lambda: 360,
            get_cursor_pos_x=lambda: 0, get_cursor_pos_y=lambda: 0, label=labels.append)

    def draw():
        game.GameViewPanel._render_game_viewport(panel, ctx, 640, 360, 1.0,
                                               world_rows=((2, "ready", "", True),))

    draw()
    assert panel._play_ready_worlds is None
    assert not cards and not labels
    assert retained[-1][0][2] is previous and routes[-1] == ()
    now[0] = 1.21
    draw()
    assert not cards and panel._play_ready_worlds is None
    assert retained[-1][0][2] is previous
    retained_samples = panel._play_presentation_samples
    panel._play_presentation_samples = ()
    draw()
    assert not labels
    panel._play_presentation_samples = None
    status["wait_reason"] = "Waiting for a new completed World frame"
    draw()
    assert not labels
    panel._play_presentation_samples = retained_samples
    # A completed sample from an older generation still cannot end the wait.
    current[0] = S(world_id=2, generation=2)
    now[0] = 1.3
    draw()
    assert panel._play_ready_worlds is None
    # The prior Scene in the same World can retain the same raster generation.
    current[0] = S(world_id=2, generation=3, simulation_epoch=2,
                   active_scene_id=7, active_scene_revision=3)
    now[0] = 1.4
    draw()
    assert panel._play_ready_worlds is None
    current[0].active_scene_revision = 4
    now[0] = 1.5
    draw()
    assert panel._play_ready_worlds == (2,)
    assert not cards and not labels
    assert len(ended) == 7


def test_play_stage_uses_only_play_progress_and_clears_on_stop(monkeypatch):
    from infernux.engine.deferred_task import DeferredTaskRunner
    from infernux.engine.i18n import t
    from infernux.engine.ui.engine_status import EngineStatus

    runner = S(active_task_name="Enter Play Mode")
    monkeypatch.setattr(DeferredTaskRunner, "_instance", runner)
    monkeypatch.setattr(EngineStatus, "_entries", {})
    title = t("editor.status.play_loading")
    EngineStatus.set("Reading next scene", 0.25, source="background", priority=20)
    assert play_view_load_stage(PlayModeState.EDIT) == (title, None)
    EngineStatus.set("Preparing scripts", 0.6, source="play_transition", priority=11)
    assert play_view_load_stage(PlayModeState.ENTERING) == (title, 0.6)
    assert EngineStatus.get()[0] == "Reading next scene"
    assert play_view_load_stage(PlayModeState.PLAYING, waiting_for_first_frame=True) == (title, None)
    assert play_view_load_stage(PlayModeState.RESTORING, waiting_for_first_frame=True) is None
    runner.active_task_name = ""
    assert play_view_load_stage(PlayModeState.EDIT, waiting_for_first_frame=True) is None


def test_screen_identity_recovers_after_stop_snapshot_restore_and_active_scene_switch(monkeypatch):
    from infernux.engine.ui import game_view_panel as game
    from infernux.lib import _Infernux

    scene = S(world_id=8, temporal_discontinuity_revision=1)
    manager = S(get_active_scene=lambda: scene, simulation_epoch=3)
    scoped = []
    monkeypatch.setattr(game, "_SM", S(instance=lambda: manager))
    monkeypatch.setattr(_Infernux, "_RuntimeWorldScope", lambda world: scoped.append(world) or nullcontext())
    sample = S(world_id=2, generation=1, active_scene_id=8, active_scene_revision=1, simulation_epoch=3)
    current = game.GameViewPanel._is_current_game_screen
    assert current(2, sample, {'generation': 1})
    manager.simulation_epoch += 1
    assert not current(2, sample, {'generation': 1})
    sample.simulation_epoch = manager.simulation_epoch
    assert current(2, sample, {'generation': 1})
    scene.temporal_discontinuity_revision += 1
    assert not current(2, sample, {'generation': 1})
    sample.active_scene_revision = scene.temporal_discontinuity_revision
    assert current(2, sample, {'generation': 1})
    scene.world_id = 9
    assert not current(2, sample, {'generation': 1})
    sample.active_scene_id = 9
    assert current(2, sample, {'generation': 1})
    assert not current(3, sample, {'generation': 1})
    assert all(world in (2, 3) for world in scoped)


def test_completed_scene_image_is_not_reported_as_preparing_when_idle(monkeypatch):
    from infernux.engine.scene_manager import SceneFileManager
    from infernux.engine.ui._scene_view_worlds import SceneViewWorldsMixin, WorldViewState

    monkeypatch.setattr(SceneFileManager, "_instance", None)
    view = WorldViewState()
    view.mode, view.world_id = PlayModeState.EDIT, 1
    native = S(has_renderer=True, get_scene_render_graph=lambda: S(execution_count=1))
    panel = S(_world_view=view, _engine=S(), _scene_viewport_presented=True,
              _native_scene_engine=lambda: native, _query_scene_view_error=lambda: "")
    assert not SceneViewWorldsMixin._should_show_scene_render_progress(panel, True)
    assert SceneViewWorldsMixin._should_show_scene_render_progress(panel, False)


@pytest.mark.parametrize("retained", [None, (), ((1, 1, S(world_id=1)),)])
def test_failed_stop_ends_loading_card_and_reports_recovery_without_marking_ready(monkeypatch, retained):
    from infernux.engine.ui import game_view_panel as game, viewport_utils

    native = S(get_mouse_button=lambda _: False, set_editor_game_viewport=lambda *_: None)
    monkeypatch.setattr(game, "_NativeInputManager", S(instance=lambda: native))
    monkeypatch.setattr(game, "_pc", lambda: 2.0)
    monkeypatch.setattr(game.Input, "set_game_focused", lambda *_: None)
    monkeypatch.setattr(game.Input, "set_game_viewport_size", lambda *_: None)
    cards, labels, images = [], [], []
    monkeypatch.setattr(viewport_utils, "draw_view_load_progress", lambda *args: cards.append(args[-1]))
    delay = ViewActivityDelay()
    delay.visible(((0, "play_preparing"),), 1.0)
    panel = S(
        _world_view=S(world_id=0, layout=0, ordinals={}, mode=PlayModeState.RECOVERY_REQUIRED),
        _play_presentation_samples=retained, _play_preparing=True, _play_ready_worlds=(9,),
        _single_screen_world=0, _engine=S(), _statistics=S(visible=False), _screen_consumers={},
        _captured_world_id=0, _load_activity_delay=delay,
        _begin_single_world_handoff=lambda *_: None,
        _draw_retained_presentation=lambda _ctx, samples, *_: images.append(samples),
        _publish_game_routing=lambda *_: None,
    )
    ctx = S(begin_child=lambda *_: True, end_child=lambda: None,
            get_content_region_avail_width=lambda: 640, get_content_region_avail_height=lambda: 360,
            get_cursor_pos_x=lambda: 0, get_cursor_pos_y=lambda: 0, label=labels.append)
    game.GameViewPanel._render_game_viewport(panel, ctx, 640, 360, 1.0, world_rows=())
    assert not panel._play_preparing and panel._play_ready_worlds is None
    assert not cards and not delay._pending_since
    assert game.t("editor.status.restore_failed") in labels
    assert game.t("game_view.waiting_image") not in labels
    assert images == ([retained] if retained else [])
