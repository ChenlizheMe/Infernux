"""Drive the real Play lifecycle in isolated engine processes."""

from contextlib import contextmanager
import time


def _pump_until(engine, ready, description):
    deadline = time.monotonic() + 20
    while not ready():
        if time.monotonic() >= deadline:
            raise AssertionError(f"Timed out waiting for {description}")
        engine.tick(0.0)
        time.sleep(0.001)


@contextmanager
def engine_world(engine, project, *, graphical=False, play=True, contacts=False):
    from infernux.lib import SceneManager

    try:
        if graphical:
            from infernux.engine.scene_manager import SceneFileManager

            engine.init_renderer(64, 64, str(project))
            files = SceneFileManager()
            files.set_asset_database(engine.get_asset_database())
            files.set_engine(engine.get_native_engine())
        else:
            engine.init_headless(str(project))
        if play:
            with play_world(engine, contacts=contacts) as manager:
                yield manager
        else:
            yield SceneManager.instance()
    finally:
        engine.exit()


@contextmanager
def play_world(engine, *, contacts=False):
    from infernux.lib import SceneManager, _Infernux
    from infernux.physics import Physics

    manager = SceneManager.instance()
    mode = engine.get_play_mode_manager()
    assert mode.enter_play_mode()
    _pump_until(engine, lambda: mode.is_playing, "Play")
    try:
        world_id, = manager._runtime_world_ids
        with _Infernux._RuntimeWorldScope(world_id):
            if contacts:
                Physics.set_contact_event_stream_enabled(True, include_triggers=True)
            try:
                yield manager
            finally:
                if contacts:
                    Physics.set_contact_event_stream_enabled(False)
    finally:
        assert mode.exit_play_mode()
        _pump_until(engine, lambda: mode.is_edit_mode, "Stop")


def fixed_step(engine, manager):
    # A submitted step can still have callbacks and pose publication pending.
    target = manager.completed_fixed_step_index + 1
    engine.tick(manager.get_fixed_time_step())
    _pump_until(engine, lambda: manager.completed_fixed_step_index >= target, "Fixed")
    assert manager.completed_fixed_step_index == manager.published_fixed_step_index == target
