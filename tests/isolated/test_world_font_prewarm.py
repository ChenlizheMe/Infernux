"""Font warming shares exact successful requests and obeys native content epochs."""
from types import SimpleNamespace as S
from contextlib import nullcontext

import pytest

from infernux.engine import runtime_screen_ui as runtime


class Renderer:
    def __init__(self):
        self.epoch = (1, 10, 100)
        self.calls = []
        self.fail_once = False

    def command_packet_epoch(self):
        return self.epoch

    def measure_text(self, *args):
        self.calls.append(args)
        if self.fail_once:
            self.fail_once = False
            raise RuntimeError('Font preparation unavailable')
        return (1, 1)


def submission():
    result = runtime.RuntimeScreenUISubmission.__new__(runtime.RuntimeScreenUISubmission)
    result._world_font_prewarm = {}
    result._warmed_world_scales = set()
    result._warmed_world_fonts = {}
    result._font_prewarm_renderer = None
    result._font_prewarm_epoch = None
    return result


def requests(text, configs):
    return tuple((*config, text) for config in configs)


def test_startup_requests_are_reused_by_actual_canvas_scale_without_changing_glyphs(monkeypatch):
    ui, renderer = submission(), Renderer()
    glyphs = 'ASCII 中é e\u0301 👨\u200d👩'
    raw = [(24.0, 'primary.ttf', ('fallback-a.ttf', 'fallback-b.ttf'))]
    ui.register_world_font_prewarm(7, requests(glyphs, raw))
    initial = [(24.0, raw[0][1], raw[0][2]), (48.0, raw[0][1], raw[0][2])]
    ui.prewarm_world_fonts(7, renderer, requests(glyphs, initial))
    monkeypatch.setattr(runtime, '_canvas_metrics', lambda canvas, *size: (0, 0, canvas.scale, 100, 100))
    canvases = [S(scale=1.0, render_mode=None), S(scale=2.0, render_mode=None)]
    ui._prepare_native_layouts(canvases, (), renderer, (100, 100), (100, 100), 7)
    assert renderer.calls == [(glyphs, size, 0.0, path, 1.0, 0.0, list(fallbacks))
                              for size, path, fallbacks in initial]
    canvases[0].scale = 1.5
    ui._prepare_native_layouts(canvases, (), renderer, (100, 100), (100, 100), 7)
    assert renderer.calls[-1] == (glyphs, 36.0, 0.0, raw[0][1], 1.0, 0.0, list(raw[0][2]))
    assert len(renderer.calls) == 3


@pytest.mark.parametrize('epoch', [(2, 10, 100), (1, 10, 101)])
def test_font_content_or_default_face_change_invalidates_successful_requests(epoch):
    ui, renderer = submission(), Renderer()
    configs = [(20.0, '', ('fallback.ttf',))]
    ui.register_world_font_prewarm(3, requests('中A', configs))
    ui.prewarm_world_fonts(3, renderer, requests('中A', configs))
    renderer.epoch = epoch
    ui.prewarm_world_fonts(3, renderer, requests('中A', configs))
    assert len(renderer.calls) == 2


def test_atlas_growth_keeps_font_content_warm_but_renderer_replacement_does_not():
    ui, renderer = submission(), Renderer()
    configs = [(20.0, 'primary.ttf', ())]
    ui.register_world_font_prewarm(3, requests('ABC', configs))
    ui.prewarm_world_fonts(3, renderer, requests('ABC', configs))
    renderer.epoch = (1, 999, 100)
    ui.prewarm_world_fonts(3, renderer, requests('ABC', configs))
    assert len(renderer.calls) == 1
    replacement = Renderer()
    ui.prewarm_world_fonts(3, replacement, requests('ABC', configs))
    assert len(replacement.calls) == 1


def test_new_glyphs_fallback_order_and_world_retirement_keep_independent_ownership():
    ui, renderer = submission(), Renderer()
    raw = [(20.0, 'primary.ttf', ('a.ttf', 'b.ttf'))]
    for world in (3, 4):
        ui.register_world_font_prewarm(world, requests('ABC', raw))
        ui.prewarm_world_fonts(world, renderer, requests('ABC', raw))
    ui.register_world_font_prewarm(3, requests('ABC中', raw))
    ui.prewarm_world_fonts(3, renderer, requests('ABC中', raw))
    ui.prewarm_world_fonts(3, renderer, requests('ABC中', [(20.0, 'primary.ttf', ('b.ttf', 'a.ttf'))]))
    assert [row[0] for row in renderer.calls] == ['ABC', 'ABC', 'ABC中', 'ABC中']
    ui._completed_view_packets = S(retire_world=lambda _: None)
    ui._presentation_packets = {}
    ui.retire_world(3)
    assert 3 not in ui._warmed_world_fonts and 4 in ui._warmed_world_fonts
    ui.prewarm_world_fonts(4, renderer, requests('ABC', raw))
    assert len(renderer.calls) == 4
    ui.retire_world(4)
    assert ui._font_prewarm_renderer is None and ui._font_prewarm_epoch is None
    ui.register_world_font_prewarm(3, requests('ABC', raw))
    ui.prewarm_world_fonts(3, renderer, requests('ABC', raw))
    assert len(renderer.calls) == 5


def test_repeated_declaration_retains_success_but_failed_measurement_does_not():
    ui, renderer = submission(), Renderer()
    configs = [(20.0, 'primary.ttf', ('fallback.ttf',))]
    ui.register_world_font_prewarm(3, requests('ABC', configs))
    renderer.fail_once = True
    ui.prewarm_world_fonts(3, renderer, requests('ABC', configs))
    ui.prewarm_world_fonts(3, renderer, requests('ABC', configs))
    ui.register_world_font_prewarm(3, requests('ABC', configs))
    ui.prewarm_world_fonts(3, renderer, requests('ABC', configs))
    assert len(renderer.calls) == 2


def test_scale_preparation_retries_failure_and_font_content_changes(monkeypatch):
    ui, renderer = submission(), Renderer()
    ui.register_world_font_prewarm(3, requests('ABC', [(20.0, '', ())]))
    monkeypatch.setattr(runtime, '_canvas_metrics', lambda *args: (0, 0, 1.0, 100, 100))
    canvases = [S(render_mode=None)]
    renderer.fail_once = True
    for _ in range(3):
        ui._prepare_native_layouts(canvases, (), renderer, (100, 100), (100, 100), 3)
    assert len(renderer.calls) == 2
    renderer.epoch = (2, 10, 100)
    ui._prepare_native_layouts(canvases, (), renderer, (100, 100), (100, 100), 3)
    assert len(renderer.calls) == 3


def test_renderer_without_font_epoch_keeps_measuring_instead_of_caching_unknown_content():
    ui, renderer = submission(), Renderer()
    renderer.command_packet_epoch = None
    for _ in range(2):
        ui.prewarm_world_fonts(3, renderer, requests('ABC', [(20.0, '', ())]))
    assert len(renderer.calls) == 2


def test_declaration_owns_fallback_order_and_rechecks_epoch_changed_during_measure():
    ui, renderer = submission(), Renderer()
    fallbacks = ['a.ttf', 'b.ttf']
    configs = [(20.0, '', fallbacks)]
    ui.register_world_font_prewarm(3, requests('ABC', configs))
    fallbacks.reverse()
    assert ui._world_font_prewarm[3] == ((20.0, '', ('a.ttf', 'b.ttf'), 'ABC'),)
    measure = renderer.measure_text

    def change_epoch(*args):
        measure(*args)
        if args[1] == 30.0:
            renderer.epoch = (2, 20, 100)

    renderer.measure_text = change_epoch
    configs = [(20.0, '', ()), (30.0, '', ())]
    assert not ui.prewarm_world_fonts(3, renderer, requests('ABC', configs))
    assert ui.prewarm_world_fonts(3, renderer, requests('ABC', configs))
    assert [call[1] for call in renderer.calls] == [20.0, 30.0, 20.0]


def test_world_prepare_warms_only_authored_text_at_each_face_and_size(monkeypatch):
    from infernux.lib import _Infernux
    from infernux.ui import ui_font_asset

    ui, renderer = submission(), Renderer()
    packets = []
    renderer.begin_command_packet = lambda: packets.append('begin')
    renderer.add_text = lambda *args: packets.append(('text', args))
    renderer.end_command_packet = lambda: packets.append('end')
    renderer.abort_command_packet = lambda: packets.append('abort')
    body = S(get_canvas=lambda: None, resolve_text_layout=lambda: None,
             text='正文中e\u0301', font_size=20.0)
    title = S(get_canvas=lambda: None, resolve_text_layout=lambda: None,
              text='大.远.征', font_size=176.0)
    scene = S(get_all_objects=lambda: [S(get_py_components=lambda: [body, title])])
    native = S(has_renderer=True, _game_screen_status=lambda _: {})
    engine = S(get_native_engine=lambda: native, get_screen_ui_renderer=lambda: renderer,
               _screen_ui_submission=ui)
    monkeypatch.setattr(_Infernux, '_RuntimeWorldScope', lambda _: nullcontext())
    monkeypatch.setattr(runtime, 'SceneManager', S(instance=lambda: None))
    monkeypatch.setattr(runtime, 'runtime_ui_scenes', lambda _: (scene,))
    monkeypatch.setattr(runtime, 'is_ui_screen_component', lambda _: True)
    monkeypatch.setattr(runtime, '_resolve_text_layout', lambda *args: None)
    monkeypatch.setattr(ui_font_asset, 'ui_font_paths',
                        lambda elem: ('body.ttf', ['a.ttf', 'b.ttf']) if elem is body else ('title.ttf', []))
    for _ in range(2):
        runtime.prepare_world_ui_assets(engine, 3)
    assert renderer.calls == [
        (body.text, 20.0, 0.0, 'body.ttf', 1.0, 0.0, ['a.ttf', 'b.ttf']),
        (title.text, 176.0, 0.0, 'title.ttf', 1.0, 0.0, []),
    ]
    assert packets[0] == packets[3] == 'begin'
    assert packets[2] == packets[5] == 'end'
    assert packets[1][1][5] == packets[4][1][5] == body.text[:1]
    monkeypatch.setattr(runtime, '_canvas_metrics', lambda *args: (0, 0, 1.0, 100, 100))
    ui._prepare_native_layouts([S(render_mode=None)], (), renderer, (100, 100), (100, 100), 3)
    assert len(renderer.calls) == 2
