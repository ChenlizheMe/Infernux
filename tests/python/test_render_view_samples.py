"""Camera output contracts specialize topology, never author parameters."""

import pytest
import re
from pathlib import Path

from infernux.core.asset_ref import RenderEffectRef
from infernux.core.assets import AssetManager
from infernux.renderstack.render_effect import RenderEffect
from infernux.renderstack.render_effect_asset import RenderEffectAsset
from infernux.renderstack.render_pipeline import RenderPipeline
from infernux.renderstack.render_stack import RenderStack
from infernux.renderstack.render_stack_pipeline import RenderStackPipeline


def _stack(pipeline=None):
    stack = RenderStack()
    if pipeline is not None:
        stack._pipeline = pipeline
        pipeline._render_stack = stack
    stack.add_effect_slot(
        "final", RenderEffectRef(effect=RenderEffect(RenderEffectAsset(feature_type="infernux.post.temporal_aa")))
    )
    return stack


def _assert_motion_samples(description, samples):
    assert description.msaa_samples == samples
    assert description.temporal_jitter is True
    textures = {texture.name: texture for texture in description.textures}
    resolve, = (p for p in description.passes if p.name.endswith("/TAA_Resolve"))
    history = dict(resolve.write_colors)[0]
    assert history.endswith("/_taa_history/write")
    assert any(history in p.read_textures for p in description.passes)
    motion_passes = [p for p in description.passes if p.name.endswith("/Motion")]
    assert motion_passes
    motion_outputs = set()
    for p in motion_passes:
        motion_output = dict(p.write_colors)[0]
        color = textures[motion_output]
        assert color.samples == samples
        assert not p.resolve_color
        for name in p.read_textures:
            texture = textures[name]
            if texture.is_depth:
                assert (texture.samples or description.msaa_samples) == samples
        resolve_name = p.name.removesuffix("/Motion") + "/ResolveMotion"
        resolve_passes = [candidate for candidate in description.passes if candidate.name == resolve_name]
        if samples > 1:
            motion_resolve, = resolve_passes
            assert set(motion_resolve.read_textures) == {motion_output, *p.read_textures}
            motion_output = dict(motion_resolve.write_colors)[0]
            assert textures[motion_output].samples == 1
        else:
            assert not resolve_passes
        motion_outputs.add(motion_output)
    assert motion_outputs.intersection(resolve.read_textures)


class _DslPipeline(RenderPipeline):
    name = "View samples DSL test"

    def define(self, pipeline):
        pipeline.frame(hdr=True, msaa=4)
        pipeline.opaque().forward()
        pipeline.effects("final")
        pipeline.screen_ui()


@pytest.mark.parametrize("samples", [1, 8])
def test_taa_motion_and_resolves_follow_camera_target(samples):
    stack = _stack(_DslPipeline())
    _assert_motion_samples(stack.build_graph(output_samples=samples), samples)
    # Building a target variant cannot rewrite the author's screen quality.
    _assert_motion_samples(stack.build_graph(), 4)


def test_builtin_forward_anti_aliasing_replaces_the_temporal_effect():
    from infernux.renderstack.forward_parameters import AntiAliasing

    stack = _stack()
    description = stack.build_graph()
    # The default Forward pipeline keeps MSAA; a TAA effect slot adds nothing to it.
    assert description.msaa_samples == 4 and description.temporal_jitter is False
    assert not any(p.name.endswith("TAA_Resolve") for p in description.passes)

    stack.pipeline.anti_aliasing = AntiAliasing.TAA
    description = stack.build_graph()
    assert description.msaa_samples == 1 and description.temporal_jitter is True
    resolve, = (p for p in description.passes if p.name.endswith("TAA_Resolve"))
    assert dict(resolve.write_colors)[0].endswith("_taa_history/write")
    order = [p.name.rsplit("/", 1)[-1] for p in description.passes]
    assert order.index("SkyboxPass") < order.index("TAA_Resolve") < order.index("TAA_Commit") < order.index("TransparentPass")
    assert int(stack.pipeline.msaa_samples) == 4


class _Context:
    def __init__(self, samples, graph_id):
        self.output_samples = samples
        self.graph_instance_id = graph_id
        self.description = None
        self.applied = []
        self.parameter_updates = []

    def cull(self):
        return object()

    def apply_graph(self, description):
        self.description = description
        self.applied.append(description.source_revision)
        return True

    def submit_culling(self, culling):
        pass

    def is_graph_revision_current(self, revision):
        return self.description is not None and self.description.source_revision == revision

    def render_with_graph(self, description, updates=()):
        if not self.is_graph_revision_current(description.source_revision):
            self.apply_graph(description)
        self.update_parameter_blocks(updates)
        return True

    def update_parameter_blocks(self, updates):
        assert self.description is not None
        declared = {command.parameter_block for render_pass in self.description.passes
                    for command in render_pass.commands}
        assert all(update.id in declared for update in updates)
        self.parameter_updates.extend(updates)


def test_effect_parameter_uploads_belong_to_variant_and_native_view(monkeypatch):
    monkeypatch.setattr(AssetManager, "refresh_pending", staticmethod(lambda: False))
    stack = RenderStack()
    effect = RenderEffect(RenderEffectAsset(feature_type="infernux.post.tonemapping"))
    stack.add_effect_slot("final", RenderEffectRef(effect=effect))
    contexts = [_Context(1, 10), _Context(4, 11), _Context(1, 12)]
    for _ in range(2):
        for context in contexts:
            stack.render(context, object())
    for context in contexts:
        context.parameter_updates.clear()
    effect.set_float("exposure", 2.0)
    for context in contexts:
        stack.render(context, object())
        assert any(dict(update.values).get("exposure") == 2.0 for update in context.parameter_updates)
        assert len(context.applied) == 1
    # A new view and a rebuilt view both receive current values in their first
    # submission, even when the shared effect revision has not changed.
    late_view = _Context(1, 13)
    for occurrence in range(2):
        late_view.description = None
        late_view.parameter_updates.clear()
        stack.render(late_view, object())
        assert any(dict(update.values).get("exposure") == 2.0 for update in late_view.parameter_updates)
        assert len(late_view.applied) == occurrence + 1
