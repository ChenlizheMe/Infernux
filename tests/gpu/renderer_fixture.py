"""Count rendered frames in standalone renderer fixtures."""
from time import monotonic

from infernux.lib import SceneManager


class SceneFrames:
    """Scene publication and retirement advance on graph execution, not UI callbacks."""

    def __init__(self, engine):
        self.engine = engine
        self.previous = 0

    def advance(self):
        execution = self.engine.renderer_frame_snapshot["scene_render_graph_execution_count"]
        if not execution or execution == self.previous:
            return False
        self.previous = execution
        return True


class GameFrames:
    """Do not count owner-loop iterations while the first GPU graph is preparing."""

    def __init__(self, engine, *, timeout=60.0):
        self.engine = engine
        self.deadline = monotonic() + timeout
        self.previous = None

    def advance(self):
        # Some fixtures enter a Play World after creating the counter.
        world = SceneManager.instance()._current_runtime_world_id
        snapshot = self.engine._game_screen_status(world)
        if monotonic() > self.deadline:
            raise AssertionError(f"Game GPU fixture timed out: {snapshot}")
        # Presentation can use an in-flight sample. Pixel readback needs a completed one.
        sequence = snapshot["completed_sequence"]
        if not sequence or (world, sequence) == self.previous or not self.engine.game_presentation_ready:
            return False
        self.previous = (world, sequence)
        return True
