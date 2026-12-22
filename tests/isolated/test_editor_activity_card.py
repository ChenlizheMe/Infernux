"""Shared activity content preserves DPI, order and caller-owned modality."""
import pytest

from infernux.engine.ui.editor_modal import render_editor_activity_card, render_editor_activity_progress
from tests.python.test_editor_restart_and_progress_modal import _FakeGuiContext


@pytest.mark.parametrize('dpi', [1.0, 1.5, 2.0])
@pytest.mark.parametrize('native', [False, True])
def test_determinate_and_indeterminate_use_the_same_pixel_height(dpi, native):
    ctx = _FakeGuiContext(with_native_activity=native)
    ctx.get_dpi_scale = lambda: dpi
    render_editor_activity_progress(ctx, .3, height=22, overlay='Compiling')
    render_editor_activity_progress(ctx, None, height=22)
    bars = [call for call in ctx.calls if call[0].endswith('_bar')]
    if native:
        # The native API owns conversion from logical units to screen pixels.
        assert bars[0] == ('native_bar', .3, 22.0, 'Compiling')
        assert bars[1] == ('native_bar', -1.0, 22.0, '')
    else:
        assert bars[0] == ('fallback_bar', .3, -1.0, 22*dpi, 'Compiling')
        assert bars[1][0] == 'fallback_bar' and bars[1][1] < 0
        assert bars[1][2:4] == (-1.0, 22*dpi)


@pytest.mark.parametrize('fraction,expected', [(-.2, 0.0), (0.0, 0.0), (.5, .5), (1.2, 1.0)])
def test_shared_card_keeps_order_without_opening_a_modal(fraction, expected):
    ctx = _FakeGuiContext()
    ctx.spacing = lambda: ctx.calls.append(('space',))
    render_editor_activity_card(ctx, 'Loading scene', fraction, detail='Preparing resources', status='File path')
    assert ctx.calls == [
        ('native_row', 'Loading scene'), ('space',), ('native_bar', expected, 22.0, ''),
        ('space',), ('text_wrapped', 'Preparing resources'), ('space',), ('text_wrapped', 'File path'),
    ]


def test_minimal_card_omits_empty_rows_and_indeterminate_style_unwinds_on_error():
    ctx = _FakeGuiContext()
    render_editor_activity_card(ctx, '', .4)
    assert ctx.calls == [('native_bar', .4, 22.0, '')]
    ctx = _FakeGuiContext(with_native_activity=False)
    styles = []
    ctx.push_style_color = lambda *_: styles.append('push')
    ctx.pop_style_color = lambda *_: styles.append('pop')
    ctx.progress_bar = lambda *_: (_ for _ in ()).throw(RuntimeError('GUI draw failed'))
    with pytest.raises(RuntimeError, match='GUI draw failed'):
        render_editor_activity_progress(ctx, None)
    assert styles == ['push', 'pop']


def test_clearing_foreground_progress_reveals_the_running_background_build(monkeypatch):
    from infernux.engine.ui.engine_status import EngineStatus

    monkeypatch.setattr(EngineStatus, "_entries", {})
    EngineStatus.update_activity("build", ("Packaging Player", .4), priority=20)
    EngineStatus.update_activity("editor_scene", ("Preparing scene", None), priority=25)
    assert EngineStatus.get() == ("Preparing scene", -1, "activity")
    assert EngineStatus.get(source="build") == ("Packaging Player", .4, "progress")
    EngineStatus.update_activity("editor_scene", None, priority=25)
    assert EngineStatus.get() == ("Packaging Player", .4, "progress")
