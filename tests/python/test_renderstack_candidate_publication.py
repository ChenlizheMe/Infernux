"""Rejected current pipelines stop submitting and wait for a real change."""
from datetime import datetime
import inspect

import pytest

from infernux.core.assets import AssetManager
from infernux.core.shader import Shader
from infernux.debug import DebugConsole, LogEntry, LogType
from infernux.lib import ConsolePanel, RenderGraphDescription
from infernux.renderstack.render_effect_compiler import RenderEffectArtifactRegistry
from infernux.renderstack.render_stack import RenderStack


class PublicationContext:
    def __init__(self, samples=0):
        self.output_samples = samples
        self.applied = []
        self.reject = None
        self._graph_rejection = ""
        self.current_revision = None
        self.submitted = 0

    def cull(self):
        return object()

    def apply_graph(self, graph):
        self.applied.append(graph)
        if graph is self.reject:
            self.current_revision = None
            return False
        self.current_revision = graph.source_revision
        return True

    def submit_culling(self, culling):
        self.submitted += 1

    def is_graph_revision_current(self, revision):
        return self.current_revision == revision

    def render_with_graph(self, graph, updates=()):
        if not self.is_graph_revision_current(graph.source_revision) and not self.apply_graph(graph):
            return False
        self.submit_culling(None)
        return True


def description(name, revision):
    result = RenderGraphDescription()
    result.name = name
    result.source_revision = revision
    return result


@pytest.fixture
def publication(monkeypatch):
    generation = [10]
    monkeypatch.setattr(AssetManager, "refresh_pending", staticmethod(lambda: False))
    monkeypatch.setattr(RenderEffectArtifactRegistry, "topology_generation", classmethod(lambda cls: generation[0]))
    previous_console = DebugConsole._instance
    console = DebugConsole()
    panel = ConsolePanel()
    console.set_native_console(panel)
    stack = RenderStack()
    stack.pipeline
    monkeypatch.setattr(stack, "_collect_effect_parameter_updates", lambda context, *, force=False: (False, []))
    try:
        yield stack, generation, console, panel
    finally:
        console.set_native_console(None)
        console.clear()
        DebugConsole._instance = previous_console


def seed_current_graph(stack, samples=0):
    stack._select_graph_state(samples)
    state = stack._graph_state
    state.description = description("previous", 1)
    state.artifact_generation = 9
    return state


def _record_lighting_builds(stack, generation, monkeypatch):
    builds = []

    def build(**kwargs):
        graph = description(f"lighting-{len(builds)}", len(builds) + 1)
        builds.append(graph)
        state = stack._graph_state
        state.artifact_generation = generation[0]
        state.bindings = [object()]
        state.upload_revisions = {"retained": len(builds)}
        return graph

    monkeypatch.setattr(stack, "build_graph", build)
    return builds


@pytest.mark.parametrize("pipeline_name", ["Default Forward", "Default Deferred"])
def test_lighting_toggle_reuses_complete_graph_states_per_output(publication, monkeypatch, pipeline_name):
    stack, generation, _console, _panel = publication
    if pipeline_name == "Default Deferred":
        from infernux.renderstack.default_deferred_pipeline import DefaultDeferredPipeline

        stack.pipeline_class_name = pipeline_name
        stack._pipeline = DefaultDeferredPipeline()
        stack._pipeline._render_stack = stack
    builds = _record_lighting_builds(stack, generation, monkeypatch)
    contexts = [PublicationContext(samples) for samples in (0, 4)]
    original = {}
    for context in contexts:
        stack.render(context, object())
        state = stack._graph_state
        original[context.output_samples] = (state, state.description, state.bindings, state.upload_revisions)
    stack.set_pipeline_parameter("global_illumination", True)
    for context in contexts:
        stack.render(context, object())
    assert len(builds) == 4

    stack.set_pipeline_parameter("global_illumination", False)
    for context in contexts:
        stack.render(context, object())
        state, graph, bindings, uploads = original[context.output_samples]
        assert stack._graph_state is state
        assert state.description is graph and state.bindings is bindings and state.upload_revisions is uploads
        assert context.current_revision == graph.source_revision
    assert len(builds) == 4


def test_lighting_signature_only_depends_on_active_profile_overrides(publication, monkeypatch):
    stack, *_ = publication
    monkeypatch.delenv("INFERNUX_RENDER_PROFILE", raising=False)
    desktop = stack._lighting_graph_signature(stack.pipeline)
    monkeypatch.setenv("INFERNUX_MOBILE_MAX_SHADOW_RESOLUTION", "1024")
    assert desktop == stack._lighting_graph_signature(stack.pipeline)
    monkeypatch.setenv("INFERNUX_RENDER_PROFILE", " Mobile ")
    mobile = stack._lighting_graph_signature(stack.pipeline)
    assert mobile != desktop
    monkeypatch.setenv("INFERNUX_MOBILE_MAX_SHADOW_RESOLUTION", "512")
    assert mobile != stack._lighting_graph_signature(stack.pipeline)


def test_custom_lighting_pipeline_keeps_ordinary_invalidation(publication, monkeypatch):
    from infernux.renderstack.default_forward_pipeline import DefaultForwardPipeline

    class CustomLighting(DefaultForwardPipeline):
        pass

    stack, generation, _console, _panel = publication
    stack._pipeline = CustomLighting()
    stack._pipeline._render_stack = stack
    builds = _record_lighting_builds(stack, generation, monkeypatch)
    context = PublicationContext()
    stack.render(context, object())
    stack.set_pipeline_parameter("global_illumination", True)
    stack.render(context, object())
    stack.set_pipeline_parameter("global_illumination", False)
    stack.render(context, object())
    assert len(builds) == 3
    assert stack._lighting_graph_variants is None


def test_lighting_quality_toggle_and_same_value_do_not_rebuild(publication, monkeypatch):
    from infernux.renderstack.ray_tracer import RayTracingQuality

    stack, generation, _console, _panel = publication
    builds = _record_lighting_builds(stack, generation, monkeypatch)
    context = PublicationContext()
    stack.set_pipeline_parameter("global_illumination", True)
    stack.render(context, object())
    high = stack._graph_state
    stack.set_pipeline_parameter("global_illumination", True)
    stack.set_pipeline_parameter("ray_quality", RayTracingQuality.HIGH)
    stack.render(context, object())
    assert stack._graph_state is high and len(builds) == 1

    stack.set_pipeline_parameter("ray_quality", RayTracingQuality.LIGHTWEIGHT)
    stack.render(context, object())
    assert len(builds) == 2 and stack._graph_state is not high
    stack.set_pipeline_parameter("ray_quality", RayTracingQuality.HIGH)
    stack.render(context, object())
    assert stack._graph_state is high and len(builds) == 2


def test_direct_pipeline_lighting_assignment_uses_the_same_variant_cache(publication, monkeypatch):
    stack, generation, _console, _panel = publication
    builds = _record_lighting_builds(stack, generation, monkeypatch)
    context = PublicationContext()
    stack.render(context, object())
    off = stack._graph_state
    stack.pipeline.global_illumination = True
    stack.render(context, object())
    assert stack._graph_state is not off
    stack.pipeline.global_illumination = False
    stack.render(context, object())
    assert stack._graph_state is off and len(builds) == 2


@pytest.mark.parametrize("change", ["shader", "effect", "parameter", "platform", "explicit"])
def test_lighting_variants_never_survive_source_or_other_configuration_changes(publication, monkeypatch, change):
    stack, generation, _console, _panel = publication
    builds = _record_lighting_builds(stack, generation, monkeypatch)
    context = PublicationContext()
    stack.render(context, object())
    off = stack._graph_state.description
    stack.set_pipeline_parameter("global_illumination", True)
    stack.render(context, object())
    assert stack._lighting_graph_variants
    if change == "shader":
        monkeypatch.setattr(Shader, "_runtime_revision", Shader._runtime_revision + 1)
    elif change == "effect":
        generation[0] += 1
    elif change == "parameter":
        stack.set_pipeline_parameter("gi_intensity", 2.0)
    elif change == "platform":
        monkeypatch.setenv("INFERNUX_RENDER_PROFILE", "mobile")
    else:
        stack.invalidate_graph()
    stack.set_pipeline_parameter("global_illumination", False)
    stack.render(context, object())
    assert len(builds) == 3 and stack._graph_state.description is not off


def test_rejected_effect_generation_waits_for_an_actual_change(publication, monkeypatch):
    stack, generation, console, panel = publication
    state = seed_current_graph(stack)
    calls = []

    def rejected(**kwargs):
        calls.append(kwargs)
        raise ValueError("incompatible route effect policies for stages [route_probe]")

    monkeypatch.setattr(stack, "build_graph", rejected)
    context = PublicationContext()
    for _ in range(6):
        stack.render(context, object())
    assert len(calls) == 1
    assert state.description is None
    assert context.applied == [] and context.submitted == 0
    assert "route_probe" in " ".join(stack.effect_compile_errors)
    assert panel.get_error_count() == 1

    generation[0] += 1
    stack.render(context, object())
    stack.render(context, object())
    assert len(calls) == 2
    assert panel.get_error_count() == 1


def test_initial_rejection_recovers_when_the_effect_generation_changes(publication, monkeypatch):
    stack, generation, console, panel = publication
    calls = []
    candidate = description("candidate", 2)

    def build(**kwargs):
        calls.append(kwargs)
        if generation[0] == 10:
            raise ValueError("initial effect contract rejected")
        stack._graph_state.artifact_generation = generation[0]
        return candidate

    monkeypatch.setattr(stack, "build_graph", build)
    context = PublicationContext()
    stack.render(context, object())
    stack.render(context, object())
    assert len(calls) == 1
    assert stack._graph_state.description is None
    generation[0] += 1
    stack.render(context, object())
    assert len(calls) == 2
    assert stack._graph_state.description is candidate
    assert stack.effect_compile_errors == ()


def test_runtime_failure_is_deduplicated_and_clears_after_all_views_publish(publication, monkeypatch):
    stack, generation, console, panel = publication
    source = inspect.getsourcefile(type(stack.pipeline))
    console.log(LogEntry("authored runtime error", LogType.ERROR, datetime.now(), source_file=source))
    stack._build_full_topology_probe()
    seed_current_graph(stack, 0)
    seed_current_graph(stack, 4)

    def rejected(**kwargs):
        raise ValueError("duplicate stage declaration")

    monkeypatch.setattr(stack, "build_graph", rejected)
    monkeypatch.setattr(stack.pipeline, "define_topology", lambda graph: (_ for _ in ()).throw(ValueError("duplicate stage declaration")))
    stack.invalidate_graph()
    with pytest.raises(ValueError, match="duplicate stage declaration"):
        stack._build_full_topology_probe()
    for samples in (0, 4):
        stack.render(PublicationContext(samples), object())
    diagnostics = [entry for entry in console.get_entries() if "duplicate stage declaration" in entry.message]
    assert len(diagnostics) == 1
    assert diagnostics[0].source_file == source
    assert diagnostics[0].stack_trace == ""
    assert panel.get_error_count() == 2

    monkeypatch.undo()
    # A successful Inspector probe cannot certify publication of the runtime graph.
    stack._build_full_topology_probe()
    assert panel.get_error_count() == 2
    monkeypatch.setattr(stack, "_collect_effect_parameter_updates", lambda context, *, force=False: (False, []))
    monkeypatch.setattr(AssetManager, "refresh_pending", staticmethod(lambda: False))
    monkeypatch.setattr(RenderEffectArtifactRegistry, "topology_generation", classmethod(lambda cls: generation[0]))

    def valid(**kwargs):
        stack._graph_state.artifact_generation = generation[0]
        return description("candidate", 2)

    monkeypatch.setattr(stack, "build_graph", valid)
    stack.invalidate_graph()
    stack.render(PublicationContext(0), object())
    assert panel.get_error_count() == 2
    stack.render(PublicationContext(4), object())
    assert stack.effect_compile_errors == ()
    assert [entry.message for entry in console.get_entries()] == ["authored runtime error"]
    assert [entry["message"] for entry in panel._get_visible_log_snapshot(10)] == ["authored runtime error"]


@pytest.mark.parametrize("recover_by_shader_publication", [False, True])
def test_valid_probe_does_not_hide_native_publication_rejection(
    publication, monkeypatch, recover_by_shader_publication
):
    stack, generation, console, panel = publication
    state = seed_current_graph(stack)
    candidate = description("candidate", 2)
    builds = []

    def build(**kwargs):
        builds.append(kwargs)
        stack._graph_state.artifact_generation = generation[0]
        return candidate

    monkeypatch.setattr(stack, "build_graph", build)
    context = PublicationContext()
    context.reject = candidate
    context._graph_rejection = "BrokenFullscreen.frag.py:7: unsupported color output"
    stack.render(context, object())
    assert state.description is None
    assert context.submitted == 0
    stack._build_full_topology_probe()
    assert "native graph rejected" in " ".join(stack.effect_compile_errors)
    assert context._graph_rejection in " ".join(stack.effect_compile_errors)
    assert panel.get_error_count() == 1
    for _ in range(3):
        stack.render(context, object())
    assert len(builds) == 1
    assert context.applied == [candidate]
    assert context.submitted == 0
    context.reject = None
    if recover_by_shader_publication:
        monkeypatch.setattr(Shader, "_runtime_revision", Shader._runtime_revision + 1)
    else:
        stack.invalidate_graph()
    stack.render(context, object())
    assert state.description is candidate
    assert stack.effect_compile_errors == ()
    assert panel.get_error_count() == 0
