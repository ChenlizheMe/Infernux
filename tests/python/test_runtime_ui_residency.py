"""Real native Scene residency drives the shared UI submission domain."""
from types import SimpleNamespace

import pytest

from infernux.lib import SceneManager
from infernux.ui import UICanvas, UIButton
from infernux.ui.ui_texture_cache import UITextureCache
from infernux.engine.runtime_screen_ui import RuntimeScreenUISubmission
from test_runtime_screen_ui_submission import _Engine, _Renderer
from tests.python.test_player_resident_scene_api import player_runtime, player_worlds


def canvas_with_button(scene, name, order=0):
    owner = scene.create_game_object(name)
    canvas = UICanvas()
    owner.add_py_component(canvas)
    canvas.sort_order = order
    child = scene.create_game_object(name + "Button")
    child.set_parent(owner)
    button = UIButton()
    child.add_py_component(button)
    return owner, canvas, button


@pytest.fixture
def submission(monkeypatch):
    import infernux.engine.runtime_screen_ui as module

    renderer = _Renderer()
    engine = _Engine(renderer)
    submitted = []
    texture_cache = UITextureCache()
    texture_cache.get_bound = lambda _engine: lambda _path: 0
    monkeypatch.setattr(module, "_get_tex_cache", lambda: texture_cache)
    monkeypatch.setattr(module, "_ui_dispatch", lambda element, *_a, **_kw: submitted.append(element))
    return engine, RuntimeScreenUISubmission(engine), submitted


def test_submission_includes_loaded_peers_and_excludes_preview(scene, submission):
    manager = SceneManager.instance()
    peer = manager.create_scene("Other room")
    preview = manager._create_preview_scene("Inspector preview")
    _, first, first_button = canvas_with_button(scene, "Room A")
    _, second, second_button = canvas_with_button(peer, "Room B", 10)
    canvas_with_button(preview, "Not runtime")
    engine, submit, submitted = submission
    try:
        manager.set_active_scene(scene)
        assert submit.submit()
        assert submitted == [first_button, second_button]
        submitted.clear()
        manager.set_active_scene(peer)
        assert not submit.submit(), "Active selection must not rebuild unchanged runtime UI"
        assert submitted == []
        engine.renderer.screen_calls.clear()
        manager.unload_scene(peer)
        assert submit.submit()
        assert submitted == [], "The surviving button can reuse its recorded draw packet"
        assert [call[0] for call in engine.renderer.screen_calls] == [first_button.game_object]
    finally:
        manager._close_preview_scene(preview)


def test_submission_reorders_cached_canvases_after_sort_order_edit(scene, submission):
    _, first, first_button = canvas_with_button(scene, "First", 0)
    _, second, second_button = canvas_with_button(scene, "Second", 10)
    engine, submit, submitted = submission
    assert submit.submit()
    assert submitted == [first_button, second_button]
    submitted.clear()
    second.sort_order = -1
    assert submit.submit()
    assert submitted == [second_button, first_button]


def test_persistent_canvas_remains_visible_without_an_active_scene(player_worlds, submission):
    manager = player_worlds.native
    owner, _, button = canvas_with_button(player_worlds.first, "Persistent HUD")
    engine, submit, submitted = submission
    assert submit.submit()
    assert submitted == [button]
    manager.dont_destroy_on_load(owner)
    manager.prepare_active_scene_replacement()
    assert owner.scene is manager.get_runtime_persistent_scene()
    manager.set_active_scene(None)
    assert manager.get_active_scene() is None
    engine.renderer.screen_calls.clear()
    assert submit.submit()
    assert [call[0] for call in engine.renderer.screen_calls] == [button.game_object]


def test_world_ui_and_cached_membership_follow_moves_and_unload(scene, submission, monkeypatch):
    from infernux.ui import UIText
    from infernux.ui.ui_canvas_utils import runtime_ui_scenes
    from infernux.engine.runtime_screen_ui import collect_runtime_ui_input_surfaces, WorldUIElementTarget
    import infernux.ui.ui_canvas_utils as canvas_utils

    manager = SceneManager.instance()
    peer = manager.create_scene("Room with world UI")
    owner, canvas, button = canvas_with_button(peer, "Room HUD")
    world_owner = peer.create_game_object("World label")
    world_text = UIText()
    world_owner.add_py_component(world_text)
    engine, submit, submitted = submission
    assert submit.submit()
    assert submitted == [world_text, button]
    surfaces = collect_runtime_ui_input_surfaces(*runtime_ui_scenes(manager))
    assert isinstance(surfaces[0], WorldUIElementTarget)
    assert surfaces[0].element is world_text
    assert surfaces[1:] == (canvas,)

    # Warming must retain discovery, even if the active selection changes.
    original = canvas_utils._registered_canvas_entries
    scans = []
    monkeypatch.setattr(canvas_utils, "_registered_canvas_entries",
                        lambda *scenes: scans.append(scenes) or original(*scenes))
    for index in range(40):
        manager.set_active_scene(peer if index % 2 else scene)
        assert not submit.submit()
        assert collect_runtime_ui_input_surfaces(*runtime_ui_scenes(manager)) is surfaces
    assert scans == []

    assert canvas_utils.collect_canvases(peer) == [canvas]
    manager.move_game_object_to_scene(owner, scene)
    # Scene-scoped collection must retire the old membership immediately.
    assert canvas_utils.collect_canvases(peer) == []
    assert canvas_utils.collect_runtime_canvases_with_go(peer) == []
    assert canvas_utils.collect_runtime_canvases_with_go(scene) == [(owner, canvas)]
    manager.unload_scene(peer)
    submitted.clear()
    assert submit.submit()
    assert submitted == [button]
    assert collect_runtime_ui_input_surfaces(*runtime_ui_scenes(manager)) == (canvas,)


@pytest.mark.parametrize("host", ["player", "game_view"])
def test_host_input_hits_nonactive_canvas_and_observes_sort_order(scene, monkeypatch, host, editor_project):
    import infernux.engine.runtime_input_state as input_state
    import infernux.input as input_module
    from infernux.input import Input
    from infernux.ui.ui_event_data import PointerType
    from infernux.engine.runtime_event_queue import drain, clear

    manager = SceneManager.instance()
    peer = manager.create_scene("Peer UI")
    _, first, first_button = canvas_with_button(scene, "Back HUD", 0)
    _, second, second_button = canvas_with_button(peer, "Front HUD", 10)
    manager.set_active_scene(scene)
    x, y, width, height = second_button.get_rect(1920, 1080)
    mouse = [x + width / 2, y + height / 2, 0, 0, False, False, False]
    viewport = (1000.5, 701.25)
    mouse[:2] = [mouse[0] * viewport[0] / 1920, mouse[1] * viewport[1] / 1080]
    monkeypatch.setattr(Input, "get_game_mouse_frame_state",
                        lambda button: tuple(mouse) if button == 0 else (*mouse[:4], False, False, False))
    world = manager._current_runtime_world_id
    input_frame = SimpleNamespace(
        frame_index=1, _read_world_id=world, _read_owner=SimpleNamespace(retired=False),
        _sampled_pointer_active=True, _sampled_game_focused=True, _sampled_game_render_size=(1920, 1080),
        _sampled_game_viewport_size=viewport, _sampled_touch_viewport=(0, 0, 1, 1), touch_count=0,
        get_touches=lambda: (), set_editor_cursor_capture_allowed=lambda _: None, _set_game_focused=lambda _: None,
    )
    input_manager = SimpleNamespace(instance=lambda: input_frame)
    monkeypatch.setattr(input_module, "_NativeInputManager", input_manager)
    monkeypatch.setattr(input_state, "InputManager", input_manager)
    if host == "player":
        import infernux.engine.player_gui as player_gui
        panel = player_gui.PlayerGUI(SimpleNamespace(_track_runtime_input_view=lambda view: None))
        monkeypatch.setattr(player_gui, "InputManager", input_manager)
    else:
        import infernux.engine.ui.game_view_panel as game_view
        from infernux.engine.ui.game_view_panel import GameViewPanel
        monkeypatch.setattr(game_view, "_NativeInputManager", input_manager)
        panel = GameViewPanel(engine=None)
        panel._is_playing = lambda: False
        from infernux.ui import UIText

        decoration_owner = peer.create_game_object("Noninteractive HUD text")
        decoration_owner.set_parent(second.game_object)
        decoration = UIText()
        decoration.raycast_target = False
        decoration_owner.add_py_component(decoration)
        semantics = []
        context = SimpleNamespace(record_semantic_rect=lambda *args: semantics.append(args))
        with monkeypatch.context() as capture_patch:
            capture_patch.setattr(decoration, "get_rect", lambda *_: pytest.fail("noninteractive layout"))
            panel._record_game_ui_buttons(context, manager._current_runtime_world_id,
                                          SimpleNamespace(width=1920, height=1080),
                                          (12, 8, 960, 540), True)
        assert [row[-1] for row in semantics] == [
            f"game_view.ui_button.{button.game_object.id}" for button in (first_button, second_button)
        ]
        assert all(not row[-2] for row in semantics)
        semantics.clear()
        panel._is_playing = lambda: True
        panel._record_game_ui_buttons(context, world, SimpleNamespace(width=1920, height=1080),
                                      (12, 8, 960, 540), False)
        assert [row[-1] for row in semantics] == [
            f"game_view.world.{world}.ui_button.{button.game_object.id}" for button in (first_button, second_button)
        ]
        assert all(row[-2] for row in semantics)
    key = (PointerType.Mouse, -1)
    clear()
    try:
        panel.process_runtime_input()
        processor = panel._world_pointer_states[world].ui
        assert processor._pointers[key].hover_target is second_button
        mouse[4:7] = [True, True, False]
        input_frame.frame_index += 1
        panel.process_runtime_input()
        queued = processor._queued_callback_count
        panel.process_runtime_input()
        assert processor._queued_callback_count == queued
        assert processor._pointers[key].press_target is second_button
        mouse[4:7] = [False, False, True]
        input_frame.frame_index += 1
        panel.process_runtime_input()
        drain()
        second.sort_order = -1
        mouse[4:7] = [False, False, False]
        input_frame.frame_index += 1
        panel.process_runtime_input()
        assert processor._pointers[key].hover_target is first_button
    finally:
        for pointer in panel._world_pointer_states.values():
            pointer.discard()
        clear()


def test_web_submission_and_pointer_collection_use_the_same_resident_worlds(scene, submission):
    import ast
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "external/plugins/infernux_web/native/bootstrap.py"
    parsed = ast.parse(path.read_text(encoding="utf-8"))
    names = {"_WebUICommands", "_WebRuntimeUISubmission", "_WebScreenUIList", "_process_screen_ui_events"}
    definitions = [node for node in parsed.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                   and node.name in names]
    namespace = {}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), namespace)
    manager = SceneManager.instance()
    peer = manager.create_scene("Web peer")
    _, first, first_button = canvas_with_button(scene, "Web A")
    _, second, second_button = canvas_with_button(peer, "Web B", 10)
    engine, _, submitted = submission
    engine.renderer._host = SimpleNamespace(
        screen_ui_texture_revision=lambda: 1,
        screen_ui_capture_completed=lambda context, retained: retained or tuple(engine.renderer.screen_calls),
    )
    namespace.update(
        _player_scene_manager=manager, _screen_ui_renderer=engine.renderer,
        _screen_ui_texture_cache=SimpleNamespace(
            begin_capture=lambda: None, has_pending=False, guids=(), get=lambda _path: 0,
        ),
        _screen_width=1920, _screen_height=1080,
    )
    web_submission = namespace["_WebRuntimeUISubmission"]()
    world = manager._current_runtime_world_id
    epoch = manager.simulation_epoch
    size = (1920, 1080)
    context = SimpleNamespace(_has_screen_ui_snapshot=False)
    web_submission.submit(world_id=world, target_size=size, camera_size=size, capture_key=(world, epoch, 1, 0, 0))
    assert web_submission.capture_completed(context)
    assert submitted == [first_button, second_button]
    submitted.clear()
    manager.set_active_scene(peer)
    web_submission.submit(world_id=world, target_size=size, camera_size=size, capture_key=(world, epoch, 2, 0, 0))
    assert web_submission.capture_completed(context)
    assert submitted == []
    manager.set_active_scene(scene)
    # Run the actual browser bridge until the pointer processor boundary.
    surfaces_seen = []
    namespace.update(
        _input_scene_token=None,
        _screen_ui_event_processor=SimpleNamespace(
            discard=lambda: None, reset=lambda: None,
            process_pointers=lambda surfaces, *_: surfaces_seen.append(surfaces),
        ),
        _mouse_event_dispatcher=SimpleNamespace(discard=lambda: None, needs_scene_hit=lambda: False),
    )
    namespace["_process_screen_ui_events"](0.01)
    assert surfaces_seen[-1] == (first, second)
