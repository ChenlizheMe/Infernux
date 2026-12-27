"""Observe rendered work independently of host callback cadence."""
import os
from time import monotonic

from infernux.lib import SceneManager


def render_deadline(seconds):
    """CTest allows CPU rasterizers more time for the same rendered workload."""
    return monotonic() + seconds * int(os.environ.get("INFERNUX_GPU_TEST_TIME_SCALE", "1"))


def run_render_frames(engine, after_draw, failures):
    """Run a shared native host through the last readback and detach its callback."""
    engine.set_post_draw_callback(after_draw)
    try:
        engine.run()
    finally:
        engine.set_post_draw_callback(None)
    if failures:
        raise failures[0]


class SceneFrames:
    """Scene publication and retirement advance on graph execution, not UI callbacks."""

    def __init__(self, engine):
        self.engine = engine
        self.previous = self._stamp()

    def _stamp(self):
        frame = self.engine.renderer_frame_snapshot
        return frame["scene_render_view_id"], frame["scene_render_graph_execution_count"]

    def advance(self):
        stamp = self._stamp()
        if not stamp[1] or stamp == self.previous:
            return False
        self.previous = stamp
        return True


class TemporalReadback:
    """Hold an exact accumulated image until its asynchronous readback completes."""

    def __init__(self, engine, consumer, width, height):
        self.engine = engine
        self.consumer = consumer
        self.world = SceneManager.instance()._current_runtime_world_id
        self.size = width, height
        # A second visible subscription would keep submitting past the target.
        engine.set_game_camera_enabled(False)
        self.resume()

    def resume(self):
        self.target = None
        self.engine._request_game_screen(self.consumer, self.world, *self.size, hidden=False)

    def ready(self, cameras, *, monitor=None):
        """Call after warmup on every callback, including those without a new image."""
        screen = self.engine._game_screen_status(self.world)
        if self.target is None:
            for camera in cameras:
                camera.reset_history()
            # A monitor scheduled ahead of its inputs reads the preceding write.
            previous = monitor is not None and monitor.depth < cameras[0].depth
            if monitor is not None:
                assert all((monitor.depth < cam.depth) == previous for cam in cameras)
            self.target = screen["accepted_sequence"] + 8 + int(previous)
            return False
        assert screen["accepted_sequence"] <= self.target, screen
        if screen["accepted_sequence"] < self.target:
            return False
        self.engine._request_game_screen(self.consumer, self.world, *self.size, hidden=True)
        return screen["completed_sequence"] == self.target

    def release(self):
        self.engine._release_game_screen(self.consumer)


class GameFrames:
    """Count distinct completed samples for the current World and raster."""

    def __init__(self, engine, *, timeout=60.0, producers=(), meshes=()):
        self.engine = engine
        self.deadline = render_deadline(timeout)
        self.previous = None
        self.uploads = {obj.id for obj in meshes}
        self.mark_changed(producers=producers)

    def _writes(self, camera_id):
        graph = self.engine.get_camera_render_graph(camera_id)
        return graph.execution_count if graph is not None else 0

    def mark_changed(self, *, producers=None):
        """Exclude already submitted images, even if they finish after an edit."""
        if producers is not None:
            self.producers = tuple(camera.component_id for camera in producers)
        world = SceneManager.instance()._current_runtime_world_id
        screen = self.engine._game_screen_status(world)
        self.boundary = (world, screen["generation"], screen["accepted_sequence"])
        self.pending = {camera_id: self._writes(camera_id) for camera_id in self.producers}

    def advance(self):
        # Some fixtures enter a Play World after creating the counter.
        world = SceneManager.instance()._current_runtime_world_id
        snapshot = self.engine._game_screen_status(world)
        if monotonic() > self.deadline:
            raise AssertionError(f"Game GPU fixture timed out: {snapshot}, cameras={self.pending}, meshes={self.uploads}")
        if self.uploads:
            for obj_id in tuple(self.uploads):
                try:
                    self.engine.get_object_mesh_index_gpu_info(obj_id)
                except IndexError:
                    continue  # No resident index buffer yet.
                self.uploads.remove(obj_id)
            if not self.uploads:
                self.mark_changed()
            return False
        if self.pending:
            # The monitor can render before its offscreen inputs. Even when
            # all writes are accepted, that screen may precede the last write.
            for camera_id, before in tuple(self.pending.items()):
                writes = self._writes(camera_id)
                if writes and writes != before:
                    del self.pending[camera_id]
            self.boundary = (world, snapshot["generation"], snapshot["accepted_sequence"])
            return False
        # A resize may retain a completed image from the old raster while a new
        # one is already presentation-ready. Never hold a slot between polls.
        sample = self.engine._acquire_game_screen(world)
        if sample is None or sample.generation != snapshot["generation"]:
            return False
        if (world, sample.generation) == self.boundary[:2] and sample.sequence <= self.boundary[2]:
            return False
        key = (world, sample.output_id, sample.generation, sample.sequence)
        if key == self.previous or not self.engine.game_presentation_ready:
            return False
        self.previous = key
        return True
