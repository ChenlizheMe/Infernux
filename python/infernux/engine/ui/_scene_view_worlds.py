"""Scene-owned World selection shared by editor views."""
from time import perf_counter

from infernux.engine.i18n import t
from infernux.engine.play_mode import PlayModeState
from .dpi import editor_dpi_scale
from .editor_modal import render_editor_activity_progress, render_editor_activity_status
from .theme import Theme, ImGuiCol, ImGuiStyleVar, ImGuiWindowFlags


def _format_view_rate(name, frames, elapsed):
    if frames < 0:
        return f'{name} FPS: --'
    if frames == 0:
        return f'{name} FPS: 0'
    return f'{name} FPS: {frames / elapsed:.0f} ({1000 * elapsed / frames:.2f} ms)'


class WorldViewState:
    def __init__(self):
        self.rows = ()
        self.ordinals = {}
        self.world_id = 0
        self.mode = None
        self.layout = 0
        self.input_mode = 0
        self.reset_scene_render_sample()

    def reset_scene_render_sample(self):
        self.scene_fps_text = 'Scene FPS: --'
        self._sample_key = None
        self._sample_count = self._last_scene_count = 0
        self._sample_time = 0.0
        self._last_scene_frame_time = 0.0

    def prepare(self, manager):
        self.mode = manager.state
        if manager.is_edit_mode:
            from infernux.lib import SceneManager
            self.rows = ((int(SceneManager.instance()._authoring_runtime_world_id), 'ready', '', True),)
        elif manager.state in (PlayModeState.PLAYING, PlayModeState.PAUSED, PlayModeState.ENTERING):
            from infernux import WorldManager
            self.rows = tuple((world.id, world.state, world.error, world.display_in_game)
                              for world in WorldManager.get_world_statuses() if not world.destroy_requested)
        else:
            self.rows = ()
        self.ordinals = {world: index + 1 for index, world in enumerate(
            world for world, state, _error, _display in self.rows if state in ('ready', 'preparing'))}
        visible = tuple(world for world, state, _error, display in self.rows
                        if display and state in ('ready', 'preparing'))
        if self.world_id not in visible:
            self.world_id = visible[0] if visible else 0

    def sample_scene_render(self, scene: int, now: float) -> bool:
        """Sample the accepted Scene graph count and detect a continuous one-second gap."""
        key = (self.world_id, self.mode)
        if key != self._sample_key or scene < self._last_scene_count:
            self.reset_scene_render_sample()
            self._sample_key = key
            self._sample_count = self._last_scene_count = scene
            self._sample_time = self._last_scene_frame_time = now
            return False
        stalled = now - self._last_scene_frame_time >= 1.0
        if scene != self._last_scene_count:
            if stalled:
                self.scene_fps_text = 'Scene FPS: --'
                self._sample_count, self._sample_time = scene, now
            self._last_scene_count = scene
            self._last_scene_frame_time = now
            stalled = False
        elapsed = now - self._sample_time
        if elapsed >= 1.0:
            self.scene_fps_text = _format_view_rate('Scene', scene - self._sample_count, elapsed)
            self._sample_count, self._sample_time = scene, now
        if stalled:
            self.scene_fps_text = 'Scene FPS: 0'
        return stalled

    def select(self, world_id):
        world_id = int(world_id)
        if not any(world == world_id and display and state in ('ready', 'preparing')
                   for world, state, _error, display in self.rows):
            raise ValueError(f'World {world_id} is not available for viewing')
        self.world_id = world_id


class SceneViewWorldsMixin:
    @property
    def world_view(self):
        return self._world_view

    @property
    def viewed_world_id(self):
        """Lifetime World ID viewed by Scene and Game, independent of the primary."""
        return self._world_view.world_id

    @viewed_world_id.setter
    def viewed_world_id(self, world_id):
        self._world_view.select(world_id)

    def _native_scene_engine(self):
        engine = self._engine
        if engine is None:
            return None
        get_native = getattr(engine, 'get_native_engine', None)
        return get_native() if callable(get_native) else engine

    def _query_scene_presentation(self):
        engine = self._engine
        if engine is None:
            return (0, 0, False, 0)
        native = self._native_scene_engine()
        if native is not None and not getattr(native, 'has_renderer', True):
            return (0, 0, False, 0)
        present = getattr(engine, '_editor_scene_presentation', None)
        if callable(present):
            return present()
        if native is not None:
            native_present = getattr(native, '_editor_scene_presentation', None)
            if callable(native_present):
                return native_present()
        return (0, 0, False, 0)

    def _query_scene_view_error(self) -> str:
        engine = self._engine
        if engine is None:
            return ''
        native = self._native_scene_engine()
        if native is not None and not getattr(native, 'has_renderer', True):
            return ''
        getter = getattr(engine, '_get_scene_view_error', None)
        if callable(getter):
            return str(getter() or '')
        if native is not None:
            native_getter = getattr(native, '_get_scene_view_error', None)
            if callable(native_getter):
                return str(native_getter() or '')
        return ''

    def _should_show_scene_render_progress(self, scene_interactive):
        view = self._world_view
        if not self._engine or not self._scene_viewport_presented or not view.world_id:
            view.reset_scene_render_sample()
            return False
        native = self._native_scene_engine()
        if native is None or not getattr(native, 'has_renderer', True):
            view.reset_scene_render_sample()
            return False
        get_graph = getattr(native, 'get_scene_render_graph', None)
        graph = get_graph() if callable(get_graph) else None
        stalled = view.sample_scene_render(graph.execution_count if graph is not None else 0, perf_counter())
        if not stalled or (view.mode is PlayModeState.PAUSED and scene_interactive):
            return False
        from infernux.engine.scene_manager import SceneFileManager

        scene_files = SceneFileManager.instance()
        load_failed = scene_files is not None and scene_files.last_scene_load['status'] == 'failed'
        return not load_failed and not self._query_scene_view_error()

    def _draw_scene_render_progress(self, ctx, x, y, width, height):
        dpi = editor_dpi_scale(ctx)
        card_width = min(360.0 * dpi, width - 24.0 * dpi)
        card_height = 68.0 * dpi
        if card_width < 140.0 * dpi or height < card_height:
            return
        old_x, old_y = ctx.get_cursor_pos_x(), ctx.get_cursor_pos_y()
        ctx.set_cursor_pos_x(x + (width - card_width) * 0.5)
        ctx.set_cursor_pos_y(y + (height - card_height) * 0.5)
        ctx.push_style_color(ImGuiCol.ChildBg, *Theme.POPUP_BG)
        visible = ctx.begin_child('##SceneRenderProgress', card_width, card_height, True,
                                  ImGuiWindowFlags.NoInputs | ImGuiWindowFlags.NoScrollbar, True)
        try:
            if visible:
                title = t('scene_view.preparing_render')
                render_editor_activity_status(ctx, title)
                render_editor_activity_progress(ctx, None, height=18.0)
                ctx.record_semantic_item('progress', title, False, 'scene_view.render_progress')
        finally:
            ctx.end_child()
            ctx.pop_style_color(1)
            ctx.set_cursor_pos_x(old_x)
            ctx.set_cursor_pos_y(old_y)

    def _draw_world_controls(self, ctx, vp, cursor_x, cursor_y, scene_height):
        dpi = editor_dpi_scale(ctx)
        old_x, old_y = ctx.get_cursor_pos_x(), ctx.get_cursor_pos_y()
        ctx.set_cursor_pos_x(cursor_x + 8.0 * dpi)
        ctx.set_cursor_pos_y(cursor_y + scene_height - 34.0 * dpi)
        view = self._world_view
        ordinal = view.ordinals.get(view.world_id)
        label = f'{t("scene_view.world")} {ordinal} / {len(view.ordinals)}' if ordinal is not None else t('game_view.no_worlds')
        ctx.push_style_color(ImGuiCol.Button, *Theme.SCENE_OVERLAY_COMBO_BG)
        ctx.push_style_var_float(ImGuiStyleVar.FrameRounding, Theme.SCENE_OVERLAY_ROUNDING * dpi)
        if ctx.button(label + '##scene_world_controls'):
            ctx.open_popup('SceneWorldSettings')
        ctx.record_semantic_item('button', label, True, 'scene_view.world_controls')
        hovered = ctx.is_item_hovered()
        ctx.pop_style_var(1)
        ctx.pop_style_color(1)
        ctx.same_line()
        ctx.label(view.scene_fps_text)
        if ctx.begin_popup('SceneWorldSettings'):
            self._draw_world_settings(ctx, dpi)
            ctx.end_popup()
            hovered = True
        ctx.set_cursor_pos_x(old_x)
        ctx.set_cursor_pos_y(old_y)
        return hovered

    def _draw_world_settings(self, ctx, dpi):
        from infernux import WorldManager
        view, manager = self._world_view, self._play_mode_manager
        active = manager.state in (PlayModeState.PLAYING, PlayModeState.PAUSED)
        if not self._world_count_editing:
            self._world_count_draft = len(view.ordinals) if active else manager.initial_world_count
        ctx.set_next_item_width(170.0 * dpi)
        self._world_count_draft = int(ctx.input_int(t('game_view.worlds') + '##scene_world_count', self._world_count_draft))
        committed = ctx.is_item_deactivated_after_edit()
        self._world_count_editing = ctx.is_item_active()
        if committed and manager.state != PlayModeState.ENTERING:
            target = max(0 if active else 1, self._world_count_draft)
            if active:
                WorldManager.set_world_count(target)
            elif manager.is_edit_mode:
                manager.initial_world_count = target
        selectable = tuple(world for world, state, _error, display in view.rows
                           if display and state in ('ready', 'preparing'))
        if selectable:
            selected = selectable.index(view.world_id)
            ctx.set_next_item_width(170.0 * dpi)
            selected = ctx.combo('##scene_world_selected', selected,
                                 [f'{t("scene_view.world")} {view.ordinals[world]}' for world in selectable], -1)
            self.viewed_world_id = selectable[selected]
        ctx.set_next_item_width(170.0 * dpi)
        view.layout = ctx.combo('##scene_world_layout', view.layout,
                               [t('game_view.selected'), t('game_view.grid')], -1)
        ctx.set_next_item_width(170.0 * dpi)
        view.input_mode = ctx.combo('##scene_world_input', view.input_mode,
                                   [t('game_view.broadcast'), t('game_view.selected_input')], -1)
        ready = sum(state == 'ready' for _, state, _, _ in view.rows)
        preparing = sum(state == 'preparing' for _, state, _, _ in view.rows)
        ctx.label(f'{ready} / {preparing} ' + t('game_view.ready_preparing'))
        for _world, _state, error, _display in view.rows:
            if error:
                ctx.label(error)
