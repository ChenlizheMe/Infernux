"""Real Inspector preview consumers share activity presentation without modal IO."""
from types import SimpleNamespace as S

import pytest

from infernux.engine.ui import asset_resource_preview as preview
from infernux.engine.ui import editor_modal, render_texture_inspector
from infernux.engine.ui.asset_load_errors import AssetLoadErrors
from infernux.engine.ui.editor_services import EditorServices


class Context:
    def __init__(self, visible=True):
        self.visible = visible
        self.children, self.errors, self.tooltips, self.semantics = [], [], [], []
        self.ends = 0

    def begin_child(self, *args):
        self.children.append(args)
        return self.visible

    def end_child(self):
        self.ends += 1

    def record_semantic_item(self, *args, **kwargs):
        self.semantics.append((args, kwargs))

    def empty_state(self, *args):
        self.errors.append(args)

    def is_item_hovered(self):
        return True

    def set_tooltip(self, text):
        self.tooltips.append(text)

    def separator(self):
        pass

    def get_content_region_avail_width(self):
        return 320.0


@pytest.fixture
def cards(monkeypatch):
    rows = []
    monkeypatch.setattr(editor_modal, 'render_editor_activity_card',
                        lambda ctx, message, fraction, **kwargs: rows.append((message, fraction, kwargs)))
    monkeypatch.setattr(AssetLoadErrors, 'instance', staticmethod(lambda: None))
    return rows


def test_pending_resource_preview_preserves_its_rectangle_and_uses_shared_nonmodal_activity(cards):
    from infernux.engine.ui.theme import ImGuiWindowFlags

    ctx = Context()
    preview.render_preview_placeholder(ctx, 'asset.mat', 'material', 180.0)
    assert len(cards) == 1 and cards[0][1] is None
    assert ctx.children[0][1:4] == (0.0, 180.0, False)
    assert ctx.children[0][4] & ImGuiWindowFlags.NoInputs
    assert ctx.ends == 1 and not ctx.errors and not ctx.tooltips
    assert ctx.semantics[0][1]['string_value'] == 'asset.mat'


def test_failed_preview_keeps_existing_error_and_does_not_claim_background_work(cards, monkeypatch):
    monkeypatch.setattr(AssetLoadErrors, 'instance', staticmethod(lambda: S(error=lambda path: 'Import rejected')))
    ctx = Context()
    preview.render_preview_placeholder(ctx, 'asset.fbx', 'model_3d', 160.0)
    assert not cards and not ctx.children
    assert ctx.errors[0][1] == 'warning' and ctx.tooltips == ['Import rejected']


def test_clipped_activity_region_still_balances_child_without_drawing(cards):
    ctx = Context(visible=False)
    preview.render_preview_placeholder(ctx, 'asset.png', 'texture', 160.0)
    assert ctx.ends == 1 and not cards


@pytest.mark.parametrize('texture_id', [0, 42])
def test_render_texture_first_frame_wait_is_shared_and_never_requeries_native(cards, monkeypatch, texture_id):
    queries, images = [], []
    native = S(_get_render_texture_preview=lambda guid: (queries.append(guid) or texture_id, 128, 128))
    monkeypatch.setattr(EditorServices, 'instance', staticmethod(lambda: S(native_engine=native)))
    monkeypatch.setattr(preview, '_draw_preview_image', lambda *args: images.append(args))
    ctx = Context()
    render_texture_inspector.render_preview(ctx, None, S(meta={'guid': 'rt-guid'}))
    assert queries == ['rt-guid']
    assert bool(cards) == (texture_id == 0)
    assert bool(images) == (texture_id != 0)
