import json
import os
from pathlib import Path

import pytest

from infernux.core.asset_ref import RenderEffectRef
from infernux.core.assets import AssetManager
from infernux.renderstack.effect_slot import EffectSlot
from infernux.renderstack.render_effect import RenderEffect
from infernux.renderstack.render_effect_asset import (
    EffectAssetReference,
    RenderEffectAsset,
    RenderEffectGroupAsset,
    RenderEffectGroupEntry,
    dump_render_effect_document,
)
from infernux.renderstack.render_effect_compiler import (
    RenderEffectArtifactRegistry,
    RenderEffectCompileError,
    expand_render_effect_reference,
    publish_live_effect_group_document,
)
from infernux.renderstack.render_stack import RenderStack
from infernux.renderstack.render_pipeline import RenderPipeline


@pytest.fixture
def effect_catalog(monkeypatch):
    """Small GUID catalog for managed RenderEffect references in unit tests."""
    paths_by_guid = {}
    guids_by_path = {}

    class Catalog:
        @staticmethod
        def register(path):
            resolved = str(Path(path).resolve())
            existing = guids_by_path.get(resolved)
            if existing:
                return existing
            guid = f"effect-{len(paths_by_guid) + 1:024x}"
            paths_by_guid[guid] = resolved
            guids_by_path[resolved] = guid
            return guid

        @staticmethod
        def get_path_from_guid(guid):
            return paths_by_guid.get(str(guid), "")

        @staticmethod
        def get_guid_from_path(path):
            return guids_by_path.get(str(Path(path).resolve()), "")

        @classmethod
        def ref(cls, path):
            return RenderEffectRef(guid=cls.register(path), path_hint=str(path))

        @classmethod
        def asset(cls, path):
            return EffectAssetReference(guid=cls.register(path))

    monkeypatch.setattr(AssetManager, "_asset_database", Catalog())
    return Catalog


class _SingleCameraPipeline(RenderPipeline):
    name = "Single Camera Contract"

    def define_topology(self, graph):
        graph.create_texture("color", camera_target=True)
        with graph.add_pass("Opaque") as render_pass:
            render_pass.write_color("color")
            render_pass.draw_renderers()
        graph.set_output("color")


class _BufferedSingleCameraPipeline(RenderPipeline):
    name = "Buffered Single Camera Contract"

    def define_topology(self, graph):
        from infernux.rendergraph.graph import Format

        color = graph.create_texture("color", camera_target=True)
        depth = graph.create_texture("depth", format=Format.D32_SFLOAT)
        normal = graph.create_texture("normal", format=Format.RGBA16_SFLOAT)
        motion = graph.create_texture("motion", format=Format.RG16_SFLOAT)
        with graph.add_pass("Opaque") as render_pass:
            render_pass.write_color(color)
            render_pass.write_depth(depth)
            render_pass.draw_renderers()
        result = graph.publish_pass_result(
            "opaque",
            {
                "color": color,
                "depth": depth,
                "normal": normal,
                "motion": motion,
            },
        )
        with graph.pass_result(result):
            graph.injection_point(
                "after_opaque",
                resources={"color", "depth", "normal", "motion"},
            )
        graph.set_output(color)


class _SingleCameraContext:
    output_samples = 0

    def __init__(self):
        self.calls = []
        self.current_revision = 0

    def setup_camera_properties(self, camera):
        self.calls.append(("setup", camera))

    def cull(self, camera):
        self.calls.append(("cull", camera))
        return "culling"

    def is_graph_revision_current(self, revision):
        self.calls.append(("is_current", revision))
        return self.current_revision == revision

    def apply_graph(self, description):
        self.calls.append(("apply", description.source_revision))
        self.current_revision = description.source_revision

    def submit_culling(self, culling):
        self.calls.append(("submit", culling))


def test_successful_parameter_revisions_do_not_touch_source_paths(monkeypatch):
    from infernux.renderstack import render_effect_compiler as compiler

    aliases = []
    monkeypatch.setattr(compiler, "path_key", lambda path: aliases.append(path) or path.lower())
    monkeypatch.setattr(RenderEffectArtifactRegistry, "_failed_sources", {})
    assert not RenderEffectArtifactRegistry.error("Film.effect", "film")
    assert not RenderEffectArtifactRegistry.error("Film.effect")
    assert not aliases
    RenderEffectArtifactRegistry._failed_sources.update({"film": "guid error", "film.effect": "path error"})
    assert RenderEffectArtifactRegistry.error("Film.effect", "film") == "guid error"
    assert not aliases
    assert RenderEffectArtifactRegistry.error("Film.effect", "other") == "path error"
    assert aliases == ["Film.effect"]


def test_stack_compiles_declared_stages_without_reentering_the_pipeline(monkeypatch):
    stack = RenderStack()
    stack.set_pipeline(_SingleCameraPipeline.name)
    pipeline = stack.pipeline
    define = pipeline.define_topology
    calls = []

    def record(graph):
        calls.append(graph)
        define(graph)
        graph.effect_stage("final")
        assert pipeline._defining_graph is graph

    monkeypatch.setattr(pipeline, "define_topology", record)
    stack.build_graph()
    assert len(calls) == 1
    assert not stack.effect_compile_errors
    with pytest.raises(ValueError, match="does not declare"):
        stack.get_effect_stage_slots("missing_stage")


def test_render_effect_clone_is_runtime_only_and_parameter_isolated():
    shared = RenderEffect(
        RenderEffectAsset(
            feature_type="infernux.post.bloom",
            parameters={"intensity": 0.5},
        ),
        file_path="Assets/Effects/Bloom.effect",
        guid="bloom-guid",
    )

    instance = shared.clone()
    instance.set_float("intensity", 2.0)

    assert shared.get_float("intensity") == pytest.approx(0.5)
    assert instance.get_float("intensity") == pytest.approx(2.0)
    assert instance.guid == ""
    assert instance.file_path == ""


def test_render_effect_save_and_load_round_trip(tmp_path):
    path = tmp_path / "Bloom.effect"
    effect = RenderEffect(
        RenderEffectAsset(
            feature_type="infernux.post.bloom",
            parameters={"threshold": 1.0},
        )
    )
    assert effect.save(str(path))

    loaded = RenderEffect.load(str(path))

    assert loaded is not None
    assert loaded.feature_type == "infernux.post.bloom"
    assert loaded.get_float("threshold") == pytest.approx(1.0)


def _write_effect(path: Path, *, intensity=0.5, max_iterations=3, extra=None):
    parameters = {
        "intensity": intensity,
        "max_iterations": max_iterations,
    }
    parameters.update(extra or {})
    path.write_text(
        dump_render_effect_document(
            RenderEffectAsset(
                feature_type="infernux.post.bloom",
                parameters=parameters,
            )
        ),
        encoding="utf-8",
    )


def test_render_effect_aot_artifact_distinguishes_dynamic_and_structural_edits(
    tmp_path,
    monkeypatch,
):
    from infernux.engine import project_context

    RenderEffectArtifactRegistry.clear()
    monkeypatch.setattr(project_context, "get_project_root", lambda: str(tmp_path))
    path = tmp_path / "Assets" / "Bloom.effect"
    path.parent.mkdir()
    _write_effect(path, intensity=0.5, max_iterations=3)

    first, _ = RenderEffectArtifactRegistry.compile_and_publish(str(path), guid="bloom-guid")
    first_generation = RenderEffectArtifactRegistry.topology_generation()
    assert Path(first.artifact_path).is_file()

    _write_effect(path, intensity=1.5, max_iterations=3)
    dynamic, _ = RenderEffectArtifactRegistry.compile_and_publish(str(path), guid="bloom-guid")
    assert dynamic.revision > first.revision
    assert dynamic.structural_hash == first.structural_hash
    assert RenderEffectArtifactRegistry.topology_generation() == first_generation

    _write_effect(path, intensity=1.5, max_iterations=5)
    structural, _ = RenderEffectArtifactRegistry.compile_and_publish(str(path), guid="bloom-guid")
    assert structural.structural_hash != dynamic.structural_hash
    assert RenderEffectArtifactRegistry.topology_generation() == first_generation + 1


def test_render_effect_failed_compile_retires_runtime_artifact_until_repair(
    tmp_path,
    monkeypatch,
):
    from infernux.engine import project_context

    RenderEffectArtifactRegistry.clear()
    monkeypatch.setattr(project_context, "get_project_root", lambda: str(tmp_path))
    path = tmp_path / "Assets" / "Bloom.effect"
    path.parent.mkdir()
    _write_effect(path)
    published, _ = RenderEffectArtifactRegistry.compile_and_publish(str(path), guid="bloom-guid")
    artifact_text = Path(published.artifact_path).read_text(encoding="utf-8")

    _write_effect(path, extra={"not_a_bloom_parameter": 1.0})
    with pytest.raises(RenderEffectCompileError, match="unknown parameters"):
        RenderEffectArtifactRegistry.compile_and_publish(str(path), guid="bloom-guid")

    assert RenderEffectArtifactRegistry.get(str(path), "bloom-guid") is None
    assert "unknown parameters" in RenderEffectArtifactRegistry.error(str(path), "bloom-guid")
    assert Path(published.artifact_path).read_text(encoding="utf-8") == artifact_text
    _write_effect(path)
    repaired, _ = RenderEffectArtifactRegistry.compile_and_publish(str(path), guid="bloom-guid")
    assert RenderEffectArtifactRegistry.get(str(path), "bloom-guid") is repaired
    assert not RenderEffectArtifactRegistry.error(str(path), "bloom-guid")


def test_asset_publish_updates_loaded_render_effect_in_place(tmp_path, monkeypatch):
    from infernux.core.assets import AssetManager
    from infernux.engine import project_context

    RenderEffectArtifactRegistry.clear()
    monkeypatch.setattr(project_context, "get_project_root", lambda: str(tmp_path))
    path = tmp_path / "Assets" / "Bloom.effect"
    path.parent.mkdir()
    _write_effect(path, intensity=0.5)
    loaded = RenderEffect.load(str(path))
    assert loaded is not None
    monkeypatch.setattr(
        AssetManager,
        "_get_cached",
        classmethod(lambda _cls, guid: loaded if guid == "bloom-guid" else None),
    )

    assert AssetManager._compile_render_effect_runtime(str(path), "bloom-guid") == ""
    first_revision = loaded.artifact_revision
    original = path.stat()
    _write_effect(path, intensity=2.0)
    # Reproduce two equal-length saves within one filesystem clock tick.
    assert path.stat().st_size == original.st_size
    os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
    assert AssetManager._compile_render_effect_runtime(str(path), "bloom-guid") == ""

    assert loaded.get_float("intensity") == pytest.approx(2.0)
    assert loaded.artifact_revision > first_revision
    updated_revision = loaded.artifact_revision
    assert AssetManager._compile_render_effect_runtime(str(path), "bloom-guid") == ""
    assert loaded.artifact_revision == updated_revision


def test_effect_group_expands_in_order_with_non_destructive_overrides(tmp_path, effect_catalog):
    bloom_path = tmp_path / "Bloom.effect"
    tone_path = tmp_path / "Tone.effect"
    bloom_path.write_text(
        dump_render_effect_document(
            RenderEffectAsset(
                feature_type="infernux.post.bloom",
                parameters={"intensity": 0.5, "max_iterations": 2},
            )
        ),
        encoding="utf-8",
    )
    tone_path.write_text(
        dump_render_effect_document(
            RenderEffectAsset(
                feature_type="infernux.post.tonemapping",
                parameters={"exposure": 1.0},
            )
        ),
        encoding="utf-8",
    )
    group_path = tmp_path / "Post.effectgroup"
    group_path.write_text(
        dump_render_effect_document(
            RenderEffectGroupAsset(
                entries=(
                    RenderEffectGroupEntry(
                        "bloom",
                        effect_catalog.asset(bloom_path),
                        overrides={"intensity": 0.9},
                    ),
                    RenderEffectGroupEntry(
                        "tone",
                        effect_catalog.asset(tone_path),
                    ),
                )
            )
        ),
        encoding="utf-8",
    )

    effects = expand_render_effect_reference(effect_catalog.ref(group_path))

    assert [effect.feature_type for effect in effects] == [
        "infernux.post.bloom",
        "infernux.post.tonemapping",
    ]
    assert effects[0].get_float("intensity") == pytest.approx(0.9)


def test_editor_effect_source_adds_script_defaults_on_import_and_reload(tmp_path, monkeypatch, effect_catalog):
    from infernux.application import Application
    from infernux.components.fields import Color, serialized_field
    from infernux.engine import project_context
    from infernux.math import Vector3
    from infernux.renderstack.fullscreen_effect import FullScreenEffect
    from infernux.renderstack.render_effect_asset import read_render_effect_document
    from infernux.renderstack.render_effect_compiler import register_render_effect_feature

    def feature(version):
        class Weather(FullScreenEffect):
            name = "Weather"
            injection_point = "final"
            amount: float = serialized_field(default=0.5)
            tint: Color = serialized_field(default=Color(0.8, 0.9, 1.0, 1.0))
            if version == 2:
                wind: Vector3 = serialized_field(default=Vector3(1, 0, 2))

        return Weather

    RenderEffectArtifactRegistry.clear()
    monkeypatch.setattr(project_context, "get_project_root", lambda: str(tmp_path))
    monkeypatch.setattr(project_context, "get_assets_root", lambda: str(tmp_path))
    monkeypatch.setattr(Application, "is_editor", lambda: True)
    feature_type = "tests.effect.weather_sync"
    register_render_effect_feature(feature_type, feature(1))
    path = tmp_path / "Weather.effect"
    guid = effect_catalog.register(path)
    path.write_text(dump_render_effect_document(RenderEffectAsset(feature_type, {"amount": 0.8})), encoding="utf-8")
    RenderEffectArtifactRegistry.compile_and_publish(str(path), guid=guid)
    assert read_render_effect_document(str(path)).parameters == {"amount": 0.8, "tint": [0.8, 0.9, 1, 1]}

    group_path = tmp_path / "Weather.effectgroup"
    group_ref = effect_catalog.ref(group_path)
    group = RenderEffectGroupAsset(entries=(
        RenderEffectGroupEntry("weather", effect_catalog.asset(path), overrides={"wind": [2, 0, 3]}),
    ))
    group_path.write_text(dump_render_effect_document(group), encoding="utf-8")
    with pytest.raises(RenderEffectCompileError, match="overrides unknown parameter 'wind'"):
        RenderEffectArtifactRegistry.compile_and_publish(str(group_path), guid=group_ref.guid)

    register_render_effect_feature(feature_type, feature(2))
    original = path.read_bytes()
    with monkeypatch.context() as dirty:
        dirty.setattr(AssetManager, "has_pending_local_revision", lambda _path: True)
        AssetManager.poll_pending_asset_writes()
        assert path.read_bytes() == original
    AssetManager.poll_pending_asset_writes()
    assert read_render_effect_document(str(path)).parameters == {
        "amount": 0.8, "tint": [0.8, 0.9, 1, 1], "wind": [1, 0, 2],
    }
    assert not RenderEffectArtifactRegistry.error(str(group_path), group_ref.guid)
    assert expand_render_effect_reference(group_ref)[0].get_vector3("wind") == (2, 0, 3)


def test_sparse_effect_accepts_a_declared_override_and_shows_unknown_override_inline(tmp_path, effect_catalog):
    from types import SimpleNamespace
    from infernux.engine.ui.inspector_renderstack_view import _effect_cards

    RenderEffectArtifactRegistry.clear()
    bloom_path = tmp_path / "Bloom.effect"
    _write_effect(bloom_path)
    group_path = tmp_path / "Post.effectgroup"
    reference = effect_catalog.ref(group_path)

    def write_group(parameter):
        entry = RenderEffectGroupEntry("bloom", effect_catalog.asset(bloom_path), overrides={parameter: 1.5})
        group_path.write_text(dump_render_effect_document(RenderEffectGroupAsset(entries=(entry,))), encoding="utf-8")

    write_group("threshold")
    assert expand_render_effect_reference(reference)[0].get_float("threshold") == 1.5

    RenderEffectArtifactRegistry.clear()
    write_group("typo")
    messages = []
    _effect_cards(SimpleNamespace(text_wrapped=messages.append), SimpleNamespace(effect_ref=reference), "test")
    assert messages == ["effect group entry 'bloom' overrides unknown parameter 'typo'"]


def test_effect_group_parameter_publication_reaches_compiled_render_stack(tmp_path, effect_catalog):
    RenderEffectArtifactRegistry.clear()
    bloom_path = tmp_path / "Bloom.effect"
    bloom_path.write_text(
        dump_render_effect_document(
            RenderEffectAsset(
                feature_type="infernux.post.bloom",
                parameters={"intensity": 0.5, "max_iterations": 2},
            )
        ),
        encoding="utf-8",
    )
    group_path = tmp_path / "World.effectgroup"
    original = RenderEffectGroupAsset(
        entries=(
            RenderEffectGroupEntry(
                "bloom",
                effect_catalog.asset(bloom_path),
                overrides={"intensity": 0.75},
            ),
        )
    )
    group_path.write_text(
        dump_render_effect_document(original),
        encoding="utf-8",
    )

    reference = effect_catalog.ref(group_path)
    projection = expand_render_effect_reference(reference)[0]
    previous_revision = projection.revision
    stack = RenderStack()
    stack.add_effect_slot(
        "final",
        effect_catalog.ref(group_path),
    )
    stack._graph_state.description = stack.build_graph()

    class Context:
        graph_instance_id = 41

    requires_rebuild, initial = stack._collect_effect_parameter_updates(Context())
    assert requires_rebuild is False
    assert any(dict(update.values).get("intensity") == pytest.approx(0.75) for update in initial)
    assert stack._collect_effect_parameter_updates(Context()) == (False, [])

    edited = RenderEffectGroupAsset(
        entries=(
            RenderEffectGroupEntry(
                "bloom",
                effect_catalog.asset(bloom_path),
                overrides={"intensity": 1.5},
            ),
        )
    )
    publish_live_effect_group_document(str(group_path), edited)
    assert expand_render_effect_reference(reference)[0] is projection
    assert projection.revision > previous_revision
    requires_rebuild, updates = stack._collect_effect_parameter_updates(Context())

    assert requires_rebuild is False
    assert any(dict(update.values).get("intensity") == pytest.approx(1.5) for update in updates)


@pytest.mark.parametrize("levels", [1, 3, 8])
def test_bloom_and_tonemapping_use_ordered_parameter_blocks(levels):
    from infernux.rendergraph.graph import RenderGraph
    from infernux.renderstack.render_effect_compiler import _compile_effect
    from infernux.renderstack.resource_bus import ResourceBus

    graph = RenderGraph("Post effects")
    target = graph.create_texture("color", camera_target=True)
    bus = ResourceBus({"color": target}, graph=graph)
    bloom = RenderEffect(RenderEffectAsset("infernux.post.bloom", {"max_iterations": levels}))
    tone = RenderEffect(RenderEffectAsset("infernux.post.tonemapping"))
    pyramid = _compile_effect(bloom, graph, bus, binding_id="post/bloom")
    mapping = _compile_effect(tone, graph, bus, binding_id="post/tone")
    assert pyramid.parameter_context is mapping.parameter_context is None
    assert graph.pass_count == 2 * levels + 1
    assert [b.pass_index for b in pyramid.blocks] == [0, *range(levels, 2 * levels)]

    bloom.set_float("threshold", 1.25)
    bloom.set_float("scatter", 0.375)
    bloom.set_float("intensity", 0.625)
    rebuild, updates = pyramid.collect_updates()
    assert not rebuild
    values = [dict(update.values) for update in updates]
    assert values[0]["threshold"] == 1.25
    assert values[1:-1] == [{"scatter": 0.375}] * (levels - 1)
    assert values[-1]["intensity"] == 0.625
    tone.set_float("exposure", 1.5)
    rebuild, (update,) = mapping.collect_updates()
    assert not rebuild and dict(update.values)["exposure"] == 1.5
    bloom.set_int("max_iterations", 2)
    assert pyramid.collect_updates() == (True, [])


def test_effect_replay_uses_published_lighting_and_rebuilds_for_a_new_input():
    from infernux.components.fields import serialized_field
    from infernux.rendergraph.graph import RenderGraph
    from infernux.renderstack.fullscreen_effect import FullScreenEffect
    from infernux.renderstack.ray_tracer import RayTracingSignal
    from infernux.renderstack.render_effect_compiler import _compile_effect, register_render_effect_feature
    from infernux.renderstack.resource_bus import ResourceBus

    graph = RenderGraph("Project lighting")
    target = graph.create_texture("color", camera_target=True)
    bus = ResourceBus({"color": target}, graph=graph)
    calls = []

    def light(name):
        calls.append(name)
        image = graph.create_texture(name)
        with graph.add_pass(name) as p:
            p.write_color(image)
            p.set_param("gain", 1.0)
            p.fullscreen_quad("test/light")
        return image

    signal = RayTracingSignal(lambda: light("diffuse"))
    graph.publish_pass_result("lighting", {}, providers={
        "diffuse": lambda: signal.radiance, "mirror": lambda: light("mirror"),
    })

    recorded_gains = []

    class Tint(FullScreenEffect):
        name = "Tint"
        injection_point = "before_post_process"
        default_order = 1
        gain: float = serialized_field(default=1.0)

        def setup_passes(self, graph, bus):
            recorded_gains.append(self.gain)
            graph.injection_point("tint_input")
            graph.effect_stage("tint_output")
            with graph.add_pass("Tint") as p:
                layer = "mirror" if self.gain > 2.0 else "diffuse"
                p.set_texture("light", graph.get_pass_result("lighting").sample(layer))
                p.set_param("gain", self.gain)
                p.write_color(bus.require_texture("color"))
                p.fullscreen_quad("test/tint")
            if self.gain < 0.0:
                raise ValueError("negative gain")

    feature = "tests.post.lazy_input"
    register_render_effect_feature(feature, Tint)
    source = RenderEffect(RenderEffectAsset(feature, parameters={"gain": -1.0}))
    with pytest.raises(ValueError, match="negative gain"):
        _compile_effect(source, graph, bus, binding_id="post/tint")
    assert not graph.has_injection_point("tint_input")
    assert not graph.has_effect_stage("tint_output")
    source.set_float("gain", 1.0)
    binding = _compile_effect(source, graph, bus, binding_id="post/tint")
    assert [p.name for p in graph.build().passes] == ["diffuse", "effects/post/tint/Tint"]
    assert len(binding.blocks) == 1
    _, previous = binding.collect_updates()
    source.set_float("gain", 2.0)
    rebuild, updates = binding.collect_updates()
    assert not rebuild and dict(updates[0].values) == {"gain": 2.0}
    # Two captured views need complete values. Only the edit runs setup again.
    assert binding.collect_updates() == (False, updates)
    assert recorded_gains.count(2.0) == 1
    assert dict(previous[0].values) == {"gain": 1.0}
    source.set_float("gain", 3.0)
    assert binding.collect_updates() == (True, [])
    assert calls == ["diffuse"]


def test_failed_effect_compile_rolls_back_partial_graph_mutation():
    from infernux.renderstack.fullscreen_effect import FullScreenEffect
    from infernux.renderstack.render_effect_compiler import register_render_effect_feature

    class BrokenEffect(FullScreenEffect):
        name = "Broken Test Effect"
        injection_point = "after_post_process"
        default_order = 1

        def setup_passes(self, graph, bus):
            graph.create_texture("partial")
            with graph.add_pass("Partial") as render_pass:
                render_pass.write_color("partial")
                render_pass.fullscreen_quad("infernux/internal/fullscreen_blit")
            raise ValueError("intentional compile failure")

    register_render_effect_feature("tests.post.broken", BrokenEffect)
    stack = RenderStack()
    stack.add_effect_slot(
        "final",
        RenderEffectRef(effect=RenderEffect(RenderEffectAsset("tests.post.broken"))),
    )

    description = stack.build_graph()

    assert not any("Partial" in render_pass.name for render_pass in description.passes)
    assert any("intentional compile failure" in error for error in stack.effect_compile_errors)
