"""Optional statistics overlay for the selected Game screen."""

from time import perf_counter

from infernux.engine.i18n import t
from infernux.lib import SceneManager, _Infernux

from .theme import Theme


def _data_size(count):
    if count >= 1024 * 1024:
        return f"{count / (1024 * 1024):.1f} MiB"
    if count >= 1024:
        return f"{count / 1024:.1f} KiB"
    return f"{count:,} B"


def _milliseconds(value):
    return f"{value:.2f}".rstrip("0").rstrip(".") + "ms"


def _frame_interval(fps, wait=None):
    if not fps:
        return "—"
    total = _milliseconds(1000.0 / fps)
    return f"{total}(delay: {_milliseconds(wait)})" if wait is not None else total


def _scene_physics_backend(world):
    if not world:
        return "—"
    manager = SceneManager.instance()
    if world != manager._authoring_runtime_world_id and world not in manager._runtime_world_ids:
        return "—"
    with _Infernux._RuntimeWorldScope(world):
        scene = manager.get_active_scene()
        return scene.physics_backend.name if scene is not None else "—"


class GameViewStatistics:
    def __init__(self):
        self.visible = False
        self._world = 0
        self._sample = None
        self._sample_time = 0.0
        self._fps = None
        self._vsync_wait_ms = None
        self._physics_backend = "—"
        self._draw_counters_available = False

    def release(self, engine):
        if self._world and self._draw_counters_available:
            engine.get_native_engine()._game_screen_statistics(0)
        self._world = 0
        self._sample = self._fps = None
        self._vsync_wait_ms = None
        self._sample_time = 0.0
        self._physics_backend = "—"

    def _sample_screen(self, native, world):
        now = perf_counter()
        if world == self._world and now - self._sample_time < 0.25:
            return
        read_statistics = getattr(native, "_game_screen_statistics", None)
        self._draw_counters_available = read_statistics is not None
        if read_statistics is not None:
            current = read_statistics(world)
        elif world:
            status = native._game_screen_status(world)
            sequence = status["completed_sequence"]
            current = {"generation": status["generation"], "sequence": sequence} if sequence else None
        else:
            current = None
        previous = self._sample
        self._vsync_wait_ms = None
        if (world == self._world and current and previous
                and current["generation"] == previous["generation"]
                and current.get("simulation_epoch") == previous.get("simulation_epoch")):
            frames = current["sequence"] - previous["sequence"]
            self._fps = frames / (now - self._sample_time)
            wait_total = current.get("vsync_wait_total_ms")
            previous_wait_total = previous.get("vsync_wait_total_ms")
            if (frames > 0 and wait_total is not None and previous_wait_total is not None
                    and wait_total >= previous_wait_total):
                self._vsync_wait_ms = (wait_total - previous_wait_total) / frames
        else:
            self._fps = None
        self._world = world
        self._sample = current
        self._sample_time = now
        self._physics_backend = _scene_physics_backend(world)

    def draw(self, ctx, native, world, ordinal, dpi, right, top, avail_width, avail_height):
        self._sample_screen(native, world)
        sample = self._sample or {}
        fps = self._fps
        frame_rows = [
            ("fps", f"{fps:,.0f}" if fps is not None else "—"),
            ("physics_backend", self._physics_backend),
            ("frame_time", _frame_interval(fps, self._vsync_wait_ms)),
        ]
        if (logic := sample.get("logic_ms")) is not None:
            frame_rows.append(("logic_ms", _milliseconds(logic)))
        mesh_rows = []
        if "draw_calls" in sample:
            recording = sample.get("cpu_record_ms")
            frame_rows.extend((
                ("cpu_record_ms", f"{recording:.2f} ms" if recording is not None else "—"),
                ("resolution", f"{sample['width']} × {sample['height']}"),
                ("msaa", f"{sample['samples']}×" if sample["samples"] > 1 else t("game_view.stats.off")),
            ))
            for key in ("cameras", "graphics_passes", "compute_passes", "pipeline_binds"):
                count = sample.get(key)
                frame_rows.append((key, f"{count:,}" if count is not None else "—"))
            for key in ("scene_mesh_upload_bytes", "graph_buffer_copy_bytes"):
                count = sample.get(key)
                frame_rows.append((key, _data_size(count) if count is not None else "—"))
            for key in (
                "draw_calls", "indirect_draws", "shadow_draws", "saved_draws", "mesh_triangles",
                "shadow_mesh_triangles", "mesh_indices",
                "cpu_mesh_candidates", "cpu_mesh_visible",
                "gpu_mesh_candidates", "gpu_mesh_culled",
            ):
                if key == "shadow_mesh_triangles" and key not in sample:
                    continue
                count = sample.get(key)
                mesh_rows.append((key, f"{count:,}" if count is not None else "—"))
        elif sample and not self._draw_counters_available:
            frame_rows.append(("runtime_update", ""))
        else:
            frame_rows.append(("waiting", ""))

        inset = 10.0 * dpi
        available = avail_width - 2 * inset
        wide = mesh_rows and available >= 410.0 * dpi
        width = min((610.0 if wide else 292.0) * dpi, available)
        if width <= 0.0:
            return
        top += inset
        left = right - width
        padding, header, row_height = 12.0 * dpi, 29.0 * dpi, 19.0 * dpi
        columns = (frame_rows, mesh_rows) if wide else (frame_rows + mesh_rows,)
        max_rows = max(0, int((avail_height - 2 * inset - header - padding) / row_height))
        row_count = min(max_rows, max(map(len, columns)))
        if not row_count:
            return
        bottom = top + header + row_height * row_count + padding
        ctx.draw_filled_rect(left, top, right, bottom, *Theme.POPUP_BG)
        ctx.draw_rect(left, top, right, bottom, *Theme.BORDER)
        ctx.draw_line(left, top + header, right, top + header, *Theme.BORDER)

        title = t("game_view.stats.title")
        mid = left + width * 0.63
        ctx.draw_text_aligned(left + padding, top, mid, top + header, title, *Theme.TEXT,
                              align_y=0.5, clip=True)
        if ordinal is not None:
            ctx.draw_text_aligned(mid, top, right - padding, top + header, f'{t("scene_view.world")} {ordinal}',
                                  *Theme.TEXT_DIM, align_x=1.0, align_y=0.5, clip=True)
        column_width = width / len(columns)
        for index, rows in enumerate(columns):
            start = left + index * column_width
            end = start + column_width
            value_right = end - padding
            y = top + header + 4.0 * dpi
            if index:
                ctx.draw_line(start, y, start, bottom - padding, *Theme.BORDER)
            for key, value in rows[:row_count]:
                label = "FPS" if key == "fps" else t(f"game_view.stats.{key}")
                label_right = value_right
                if value:
                    label_right = max(start + padding, value_right - ctx.calc_text_size(value)[0] - 8.0 * dpi)
                ctx.draw_text_aligned(start + padding, y, label_right, y + row_height,
                                      label, *Theme.TEXT_DIM, align_y=0.5, clip=True)
                if value:
                    # Keep the clip at the column edge, not the measured glyph width.
                    ctx.draw_text_aligned(start + padding, y, value_right, y + row_height,
                                          value, *Theme.TEXT, align_x=1.0, align_y=0.5, clip=True)
                y += row_height
        if ctx.semantic_capture_enabled:
            ctx.record_semantic_rect("performance", title, left, top, width, bottom - top,
                                     False, "game_view.statistics")
