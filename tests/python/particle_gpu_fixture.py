"""Run particle pixel fixtures in the ordinary prepared Play World."""
from contextlib import contextmanager
from time import monotonic
from functools import wraps

from infernux.lib import _Infernux


def finish_transition(state):
    deadline = monotonic() + 30.0
    while state.runner.is_busy:
        assert monotonic() < deadline, state.manager.state
        state.runner.tick()
        state.host.tick(0.0)


@contextmanager
def playing_particle_world(state, width, height, pipeline):
    from infernux.engine.runtime_screen_ui import RuntimeScreenUISubmission
    # A complete World publication includes its immutable empty UI packet too.
    previous = state.host._screen_ui_submission
    state.host._screen_ui_submission = RuntimeScreenUISubmission(state.host)
    try:
        state.host.set_render_pipeline(pipeline)
        assert state.manager.enter_play_mode()
        finish_transition(state)
        assert state.manager.is_playing
        engine = state.host.get_native_engine()
        try:
            identities = tuple(state.native._runtime_world_ids)
            assert len(identities) == 1
            # The viewport follows the Play clone, not the retained document.
            engine._request_game_screen("particle_gpu_fixture", identities[0], width, height, required=True)
            with _Infernux._RuntimeWorldScope(identities[0]):
                runtime_scene = state.native.get_active_scene()
                assert runtime_scene is not state.scene
            yield runtime_scene
        finally:
            engine._release_game_screen("particle_gpu_fixture")
            assert state.manager.exit_play_mode()
            finish_transition(state)
            assert state.manager.is_edit_mode
    finally:
        state.host.set_render_pipeline(None)
        state.host._screen_ui_submission = previous


def particle_callback(state):
    # Keep the native owner loop outside a World query/mutation scope.
    world_id, = state.native._runtime_world_ids

    def decorate(callback):
        @wraps(callback)
        def scoped(*args):
            with _Infernux._RuntimeWorldScope(world_id):
                return callback(*args)
        return scoped
    return decorate


def wait_for_particle_residency(state, component):
    # Entering Play publishes the World before a cold particle pipeline
    # necessarily has native controllers. Keep the one-shot burst at t=0.
    deadline = monotonic() + 60.0
    while not component.is_resident:
        assert not component.last_compile_error, component.last_compile_error
        assert monotonic() < deadline, component.runtime_diagnostics()
        state.host.tick(0.0)


def run_particle_frames(state, finished, *, frame_index=None):
    deadline = monotonic() + 60.0
    previous = None
    while not finished():
        assert monotonic() < deadline, state.host.get_native_engine().renderer_frame_snapshot
        # Identity probes must not age their burst while polling the same GPU frame.
        current = frame_index() if frame_index is not None else None
        advance = frame_index is None or current != previous
        previous = current
        state.host.tick(1.0 / 120.0 if advance else 0.0)
