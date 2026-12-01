"""
Base classes for the Scriptable Render Pipeline.

Users extend RenderPipeline to define custom rendering logic.
RenderPipelineAsset acts as a factory for pipeline instances.

RenderStack integration:
    Subclasses implement ``define_topology(graph)`` to declare passes
    and stable EffectStages inline on the ``RenderGraph``. Injection points
    remain available for mounted RenderPass instances. The system
    auto-records the topology sequence. ScreenUI/post-process section is
    inserted explicitly by calling ``graph.screen_ui_section()``.

Exposing parameters:
    RenderPipeline supports the same ``serialized_field`` mechanism as
    ``InxComponent``.  Declare class-level attributes and they will be
    collected automatically, shown in the RenderStack inspector, and
    available to ``define_topology()``::

        class MyPipeline(RenderPipeline):
            name = "My Pipeline"
            shadow_resolution: int = serialized_field(default=4096, range=(512, 8192))
            enable_bloom: bool = True
"""

from __future__ import annotations

from typing import Any, Dict, TYPE_CHECKING

from infernux.renderstack._serialized_field_mixin import SerializedFieldCollectorMixin
from infernux.renderstack.geometry_buffers import (
    GeometryBufferProviderContext,
    GeometryBufferTopologyError,
    GeometryStagePhase,
    BASE_COLOR,
    DEPTH,
    MOTION,
    NORMAL,
    geometry_buffer,
    provider_specs,
    requirement_closure,
    topological_provider_order,
)
from infernux.renderstack.pass_result import BufferHandle, PassResult

if TYPE_CHECKING:
    from infernux.rendergraph.graph import RenderGraph


class RenderPipelineAsset:
    """
    Factory for creating RenderPipeline instances.

    Override ``create_pipeline()`` to return your custom RenderPipeline.

    Usage::

        class MyPipelineAsset(RenderPipelineAsset):
            def create_pipeline(self):
                return MyPipeline()

        engine.set_render_pipeline(MyPipelineAsset())
    """

    def create_pipeline(self) -> "RenderPipeline":
        raise NotImplementedError("Subclass must implement create_pipeline()")


# Reserved attribute names that should never be treated as serialized fields.
_RESERVED_ATTRS = frozenset({
    "name",
})


class RenderPipeline(SerializedFieldCollectorMixin):
    """
    Base class for scriptable render pipelines.

    The minimal subclass only needs ``define_topology()`` and optionally
    ``render_view()`` for per-view custom logic::

        class MyPipeline(RenderPipeline):
            name = "My Pipeline"

            def define_topology(self, graph):
                graph.create_texture("color", camera_target=True)
                graph.create_texture("depth", format=Format.D32_SFLOAT, camera_target=True)
                with graph.add_pass("OpaquePass") as p:
                    p.write_color("color")
                    p.write_depth("depth")
                    p.draw_renderers(queue_range=(0, 2500))
                graph.set_output("color")

    Exposable parameters:
        Use class-level attributes (plain values or ``serialized_field()``)
        just like ``InxComponent``::

            class MyPipeline(RenderPipeline):
                shadow_resolution: int = serialized_field(default=2048, range=(256, 8192))
                enable_ssao: bool = True

        These are collected into ``_serialized_fields_`` and rendered by
        the RenderStack inspector.

    RenderStack integration:
        Subclasses implement ``define_topology(graph)`` to declare passes
        and ``graph.effects(stable_id, ...)`` attachment stages inline. The
        ``RenderGraph`` auto-records the topology sequence; scene RenderStacks
        may only bind effects to those declarations.
    """

    # Display name for Editor UI and discovery. Subclasses should override.
    name: str = "Unnamed Pipeline"

    # Class-level storage for serialized field metadata (same pattern as InxComponent)
    _serialized_fields_: Dict[str, Any] = {}

    # Pipeline routing constants describe the implementation and must not be
    # serialized as user-facing pipeline parameters.
    _reserved_attrs_ = frozenset({"name", "material_pass"})

    # Optional back-reference to owning RenderStack (set when pipeline is
    # created by RenderStack, used to invalidate_graph on param change).
    _render_stack: Any = None

    # ------------------------------------------------------------------
    # Instance init: set field defaults
    # ------------------------------------------------------------------

    def __init__(self):
        super().__init__()
        self._render_stack = None
        self._standalone_graphs = {}
        self._standalone_rejected_textures = {}
        self._standalone_desc = None
        # Initialize serialized fields with defaults
        from infernux.components.fields import copy_serialized_field_default, get_serialized_fields
        for field_name, meta in get_serialized_fields(self.__class__).items():
            # If descriptor already provides the default via __get__, skip.
            # But we need to ensure instance storage is primed.
            if not hasattr(self, f"_sf_{field_name}"):
                # Trigger descriptor __set__ so instance value is stored
                try:
                    setattr(self, field_name, copy_serialized_field_default(meta))
                except Exception as e:
                    from infernux.debug import Debug
                    Debug.log_warning(f"RenderPipeline: failed to set default for '{field_name}': {e}")

    def require_buffer(self, semantic: str) -> BufferHandle:
        """Declare one semantic required from the unified geometry stage."""
        handle = BufferHandle(semantic)
        graph = getattr(self, "_defining_graph", None)
        if graph is None:
            raise RuntimeError("require_buffer() is only valid while defining a pipeline")
        graph.require_geometry_buffers({handle.name})
        return handle

    def sample_buffer(
        self,
        result: PassResult,
        semantic: str | BufferHandle,
    ):
        """Sample a semantic from one explicit pass/stage result."""
        if not isinstance(result, PassResult):
            raise TypeError("sample_buffer() requires a PassResult source")
        return result.sample(semantic)

    def publish_result(self, source: str, buffers) -> PassResult:
        """Publish the initial named-buffer result of a stage or pass."""
        graph = getattr(self, "_defining_graph", None)
        if graph is None:
            raise RuntimeError("publish_result() is only valid while defining a pipeline")
        return graph.publish_pass_result(source, buffers)

    def write_buffer(
        self,
        result: PassResult,
        semantic: str | BufferHandle,
        texture,
        *,
        source: str,
    ) -> PassResult:
        """Publish a new result revision after a pass writes one buffer.

        The parent remains valid, so later code may deliberately sample either
        the pre-pass or post-pass resource set.
        """
        graph = getattr(self, "_defining_graph", None)
        if graph is None:
            raise RuntimeError("write_buffer() is only valid while defining a pipeline")
        if not isinstance(result, PassResult):
            raise TypeError("write_buffer() requires a PassResult parent")
        name = semantic.name if isinstance(semantic, BufferHandle) else semantic
        return graph.write_buffer(source, result, name, texture)

    @geometry_buffer(BASE_COLOR, phase=GeometryStagePhase.OPAQUE, dependencies={DEPTH})
    def _provide_builtin_base_color(self, context: GeometryBufferProviderContext):
        from infernux.renderstack._pipeline_common import add_base_color_buffer_pass

        return add_base_color_buffer_pass(
            context.graph,
            source=context.source,
            depth=context.sample(DEPTH),
            queue_range=context.queue_range,
            msaa_samples=context.msaa_samples,
        )

    @geometry_buffer(NORMAL, phase=GeometryStagePhase.OPAQUE, dependencies={DEPTH})
    def _provide_builtin_normal(self, context: GeometryBufferProviderContext):
        from infernux.renderstack._pipeline_common import add_normal_buffer_pass

        return add_normal_buffer_pass(
            context.graph,
            source=context.source,
            depth=context.sample(DEPTH),
            queue_range=context.queue_range,
            msaa_samples=context.msaa_samples,
        )

    @geometry_buffer(MOTION, phase=GeometryStagePhase.OPAQUE, dependencies={DEPTH})
    def _provide_builtin_motion(self, context: GeometryBufferProviderContext):
        from infernux.renderstack._pipeline_common import add_motion_vector_pass

        return add_motion_vector_pass(
            context.graph,
            source=context.source,
            depth=context.sample(DEPTH),
            queue_range=context.queue_range,
            clear=context.clear,
            sort_mode=context.sort_mode,
            msaa_samples=context.msaa_samples,
        )

    @geometry_buffer("ray_surface_motion")
    def _provide_ray_surface_motion(self, context):
        from infernux.renderstack.default_ray_tracer import draw_surface_replay

        return draw_surface_replay(context)

    @geometry_buffer("ray_surface_depth", dependencies={"ray_surface_motion"})
    def _provide_ray_surface_depth(self, context):
        # The standard motion producer also publishes its matching depth. Only
        # a project supplying motion alone reaches this separate depth request.
        from infernux.renderstack.default_ray_tracer import draw_surface_replay

        draw_surface_replay(context)
        return context.sample("ray_surface_depth")

    @geometry_buffer("ray_primary_surface", dependencies={"depth", "surface", "surface_frame", "ray_surface_motion", "ray_surface_depth"})
    def _provide_ray_primary_surface(self, context):
        from infernux.rendergraph.graph import Format
        from infernux.renderstack.default_ray_tracer import provide_ray_primary_surface

        # Write the surface straight into its history; reprojection reads the previous one.
        graph = context.graph
        stem = f"_result/{context.source}/ray_primary"
        previous = graph.get_texture(f"{stem}/read")
        if previous is None:
            previous, _ = graph.create_temporal_history(stem, format=Format.RGBA32_UINT)
        fuse = (
            RenderPipeline._provide_ray_surface_reprojection in context._planned
            and (
                RenderPipeline._provide_previous_ray_surface in context._planned
                or (context.has("ray_previous_primary_surface")
                    and context.sample("ray_previous_primary_surface") is previous)
            )
        )
        return provide_ray_primary_surface(context, previous=previous if fuse else None)

    @geometry_buffer("ray_previous_primary_surface", dependencies={"ray_primary_surface"})
    def _provide_previous_ray_surface(self, context):
        from infernux.rendergraph.graph import Format

        graph = context.graph
        stem = f"_result/{context.source}/ray_primary"
        primary = context.sample("ray_primary_surface")
        previous = graph.get_texture(f"{stem}/read")
        if previous is None:
            previous, target = graph.create_temporal_history(stem, format=Format.RGBA32_UINT)
            # The author may have produced the surface before temporal history was requested.
            graph.add_copy_pass(f"{context.source}/Record Ray Primary").copy_texture(primary, target)
        return previous

    @geometry_buffer("ray_diffuse_guide", dependencies={"depth", "surface_frame", "emission"})
    def _provide_ray_diffuse_guide(self, context):
        from infernux.renderstack._diffuse_irradiance import provide_diffuse_guide

        return provide_diffuse_guide(context)

    @geometry_buffer("ray_surface_reprojection", dependencies={
        "ray_diffuse_guide", "ray_primary_surface", "ray_previous_primary_surface", "ray_surface_motion",
    })
    def _provide_ray_surface_reprojection(self, context):
        from infernux.renderstack._diffuse_irradiance import provide_surface_reprojection

        return provide_surface_reprojection(context)

    @geometry_buffer("ambient_visibility", dependencies={"ray_diffuse_guide"})
    def _provide_ambient_visibility(self, context):
        from infernux.renderstack._diffuse_irradiance import provide_ambient_visibility

        return provide_ambient_visibility(context, self._ambient_visibility_radius)

    @property
    def _ambient_visibility_radius(self) -> float:
        """World-space reach of screen-space ambient occlusion."""
        return 0.5

    def _required_geometry_buffers(
        self, graph, *, phase: GeometryStagePhase | str = GeometryStagePhase.OPAQUE,
    ) -> frozenset[str]:
        """Plan this phase's inputs before declaring built-in producers."""
        return requirement_closure(
            graph.geometry_buffer_requirements, provider_specs(type(self)), phase=phase,
        )

    def geometry_stage(
        self,
        graph,
        source: str,
        *,
        phase: GeometryStagePhase | str = GeometryStagePhase.OPAQUE,
        buffers,
        queue_range,
        msaa_samples: int = 1,
        sort_mode: str = "front_to_back",
        clear: bool = False,
        materialize_requirements: bool = True,
    ) -> PassResult:
        """Publish one geometry result and lazily materialize requested buffers.

        Private captures can defer eager stage-effect requirements to the
        pipeline's public geometry result.
        """

        normalized_phase = GeometryStagePhase(phase)
        specs = provider_specs(type(self))
        # Dependencies are resolved from this result's seeds and phase by
        # materialize(). Only explicit demand belongs to the graph: expanding
        # it here would leak another phase's inputs and run providers whose
        # semantic is already supplied by the caller.
        requirements = graph.geometry_buffer_requirements if materialize_requirements else ()
        result: PassResult | None = None

        def materialize(_result: PassResult, semantic: str):
            context = GeometryBufferProviderContext(
                self,
                graph,
                source=_result.source,
                phase=normalized_phase,
                seed=_result.snapshot,
                queue_range=queue_range,
                msaa_samples=msaa_samples,
                sort_mode=sort_mode,
                clear=clear,
                publish_resource=_result._publish_materialized,
            )
            order = topological_provider_order(
                {semantic},
                available=context._buffers,
                phase=normalized_phase,
                providers=specs,
                source=_result.source,
            )
            context._planned = tuple(getattr(type(self), spec.method_name) for spec in order)
            for spec in order:
                if context.has(spec.semantic):
                    continue
                value = getattr(self, spec.method_name)(context)
                if value is None:
                    raise GeometryBufferTopologyError(
                        f"geometry buffer provider {spec.method_name!r} returned no "
                        f"resource for {spec.semantic!r} in source {_result.source!r}"
                    )
                context.publish(spec.semantic, value)
            return _result.sample(semantic)

        result = graph.publish_pass_result(
            source,
            buffers,
            materialize=materialize,
        )
        for semantic in sorted(requirements):
            result.sample(semantic)
        return result

    # ==================================================================
    # Standalone render entry point (without RenderStack)
    # ==================================================================

    def render(self, context, view):
        """Render one view through its dedicated context.

        The native view entry selects participation through
        ``should_render_view()`` before UI capture. This method builds the
        selected view's graph from ``define_topology()``, then calls
        ``render_view()``.

        The renderer owns multi-view enumeration and creates a distinct
        context and RenderView for every view. Pipelines must never loop
        cameras inside one context. For view filtering, override
        ``should_render_view()``.
        """
        self._render_standalone(context, view)

    def _render_standalone(self, context, view, *, prepare_screen_ui=None):
        from infernux.rendergraph.graph import RenderGraph, _rejected_render_texture_inputs

        samples = context.output_samples
        rejected = self._standalone_rejected_textures.get(samples)
        if rejected:
            if all(texture.revision == revision for texture, revision in rejected):
                return
            del self._standalone_rejected_textures[samples]
        self._standalone_desc = self._standalone_graphs.get(samples)
        if self._standalone_desc is None or not self._standalone_desc._render_texture_layouts_current():
            if prepare_screen_ui is not None and not prepare_screen_ui(context, view):
                return
            g = RenderGraph(self.name, output_samples=samples)
            self._defining_graph = g
            try:
                self.define_topology(g)
                self._standalone_desc = self._standalone_graphs[samples] = g.build()
            except Exception as error:
                rejected = _rejected_render_texture_inputs(error, self._standalone_desc)
                if not rejected:
                    raise
                from infernux.debug import Debug

                self._standalone_rejected_textures[samples] = rejected
                Debug.log_error(f"Pipeline '{self.name}' could not import its RenderTexture attachments. {error}")
                return
            finally:
                self._defining_graph = None
        elif prepare_screen_ui is not None:
            # The native plan can also retain a previous graph during a shader transition.
            if self._apply_standalone_graph(context) and (
                context._try_omit_screen_ui() or prepare_screen_ui(context, view)
            ):
                context._submit_prepared_graph()
            return
        culling = context.cull()
        self.render_view(context, view, culling)

    def prepare_world_ui(self, context) -> bool:
        return True

    def prepare_view_ui(self, context, view) -> bool:
        return True

    def collect_presentation_pose_objects(self):
        return [], []

    def should_render_view(self, view) -> bool:
        """Decide whether *view* should be rendered this frame.

        Override to filter project cameras by their GameObject names::

            def should_render_view(self, view):
                return view.name != "Preview Camera"

        Returns ``True`` by default.
        """
        return True

    def get_view_pipeline(self, view) -> "RenderPipeline | None":
        """Return a standalone pipeline for an auxiliary view, or use the RenderStack graph."""
        return None

    def render_view(self, context, view, culling):
        """Per-view render hook.

        The default implementation applies the compiled graph and submits
        culling results.  Override to inject custom per-view logic
        (e.g. per-view shadow passes, view-specific post-process).

        Args:
            context: The render context provided by the engine.
            view: The current view being rendered.
            culling: Culling results from ``context.cull()``.
        """
        if self._apply_standalone_graph(context):
            context.submit_culling(culling)

    def _apply_standalone_graph(self, context) -> bool:
        return context.is_graph_revision_current(self._standalone_desc.source_revision) or context.apply_graph(
            self._standalone_desc
        )

    def dispose(self):
        """Override to release resources when the pipeline is replaced."""
        self._standalone_desc = None
        self._standalone_graphs.clear()
        self._standalone_rejected_textures.clear()

    # ==================================================================
    # RenderStack integration
    # ==================================================================

    def define_topology(self, graph: "RenderGraph") -> None:
        """Define the rendering topology on *graph*.

        Subclass implementation should:
        1. Create textures via ``graph.create_texture(...)``
        2. Add passes via ``graph.add_pass(...)``
        3. Declare user stages via ``graph.effects(...)``
        4. Call ``graph.set_output(...)``

        **Rules**:
        - No injection point before the first pass (validated by system).

        Args:
            graph: The ``RenderGraph`` builder to populate.
        """
        from infernux.renderstack.pipeline_compiler import compile_pipeline_definition
        from infernux.renderstack.pipeline_dsl import PipelineBuilder

        self._defining_graph = graph
        try:
            builder = PipelineBuilder()
            self.define(builder)
            definition = builder.build()
            self._declarative_definition = definition
            compile_pipeline_definition(definition, graph, pipeline=self)
        finally:
            self._defining_graph = None

    def define(self, pipeline) -> None:
        """Declare a low-nesting pipeline topology.

        New pipelines override this method. Existing pipelines that override
        :meth:`define_topology` continue to use the lower-level RenderGraph API.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement define(pipeline) or "
            "define_topology(graph)"
        )
