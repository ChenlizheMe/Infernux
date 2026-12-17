"""
DefaultForwardPipeline — Standard 3-pass Forward rendering pipeline.

This is the default pipeline used when no custom pipeline is selected.
It defines a standard Forward rendering topology:

    OpaquePass → after_opaque → SkyboxPass → after_sky → TAA (when enabled)
    → TransparentPass → after_transparent

ScreenUI passes and post-process injection points are auto-generated
when the pipeline explicitly calls ``graph.screen_ui_section()``.

All injection points are exposed for user passes to hook into.

Usage::

    # Automatic — RenderStack stores the explicit default pipeline name
    stack = game_object.add_component(RenderStack)
    # stack.pipeline is DefaultForwardPipeline by default

    # Manual — can also be selected explicitly
    stack.set_pipeline("Default Forward")
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from infernux.renderstack.render_pipeline import RenderPipeline
from infernux.renderstack._platform_quality import (
    effective_msaa_samples,
    effective_shadow_resolution,
)
from infernux.renderstack.forward_parameters import DefaultForwardParameters
from infernux.renderstack._pipeline_common import (
    COLOR_TEXTURE,
    LIGHT_LIST_BUFFER,
    SHADOW_MAP_TEXTURE,
    add_forward_opaque_pass,
    add_shadow_caster_pass,
    add_skybox_pass,
    add_transparent_pass,
    create_main_scene_targets,
    opaque_queue_range,
    result_resources,
)
from infernux.renderstack._temporal_aa import add_temporal_aa

if TYPE_CHECKING:
    from infernux.rendergraph.graph import RenderGraph


class DefaultForwardPipeline(DefaultForwardParameters, RenderPipeline):
    """Standard Forward rendering pipeline.

    Defines 3 injection points:

    =============================  ==================================
    Injection Point                 Timing
    =============================  ==================================
    ``after_opaque``               After opaque objects, before skybox
    ``after_sky``                  After skybox, before transparent
    ``after_transparent``          After transparent objects
    =============================  ==================================

    ``before_post_process`` / ``after_post_process`` injection points and
    ScreenUI Camera / Overlay render passes are inserted explicitly by
    ``graph.screen_ui_section()``.
    """

    name: str = "Default Forward"
    material_pass = "forward"

    # ------------------------------------------------------------------
    # RenderPipeline interface
    # ------------------------------------------------------------------

    def define_topology(self, graph: "RenderGraph", *, preview: bool = False) -> None:
        """Define forward rendering topology skeleton.

        Topology::

            ShadowCasterPass → OpaquePass → after_opaque → SkyboxPass → after_sky → TAA (when enabled)
            → TransparentPass → after_transparent
        """
        # ---- Anti-aliasing configuration (from exposed parameters) ----
        ray_gi = self.global_illumination and not preview
        msaa_samples = effective_msaa_samples(1 if ray_gi else self._effective_msaa_samples)
        msaa_samples = graph.set_msaa_samples(msaa_samples)
        if ray_gi and msaa_samples != 1:
            raise ValueError("Ray-traced GI requires a single-sample Camera target for temporal anti-aliasing")
        temporal_aa = (ray_gi or self._temporal_aa) and msaa_samples == 1 and not preview
        graph._builtin_anti_aliasing = True

        # ---- Shadow map configuration (from exposed parameters) ----
        # The serialized range is enforced by the descriptor. Keep this
        # boundary normalization as a final guard for pipeline values restored
        # from external/custom state before descriptor assignment.
        shadow_res = effective_shadow_resolution(self.shadow_resolution)
        shadows_enabled = self.shadows_enabled and graph._shadow_lights_present

        # ---- Create resources ----
        create_main_scene_targets(
            graph,
            shadow_resolution=shadow_res if shadows_enabled else 1,
            msaa_samples=msaa_samples,
        )

        # Pass 0: Shadow caster pass (depth-only, custom resolution)
        if shadows_enabled:
            add_shadow_caster_pass(graph)

        # Material guides come first: the Sun's screen shadow mask is resolved from
        # them and read by every lit forward pass.
        captured = None
        if not preview and self._ambient_visibility_enabled:
            from infernux.renderstack._forward_indirect import capture_forward_surface

            captured = capture_forward_surface(self, graph, sun_shadows=shadows_enabled)
        lit_reads = (captured.sun_shadow_mask,) if captured and captured.sun_shadow_mask else ()

        # Pass 1: Opaque objects (front-to-back for early-z)
        add_forward_opaque_pass(graph, material_pass=self.material_pass, reads=lit_reads)
        geometry_buffers = {
            "color": graph.get_texture("color"),
            "depth": graph.get_texture("depth"),
            "shadow_map": graph.get_texture(SHADOW_MAP_TEXTURE),
        }
        if captured is not None:
            from infernux.renderstack._forward_indirect import add_forward_indirect

            buffers = add_forward_indirect(self, graph, msaa_samples, captured)
            geometry_buffers.update(buffers)
        if LIGHT_LIST_BUFFER in self._required_geometry_buffers(graph):
            geometry_buffers[LIGHT_LIST_BUFFER] = graph.create_view_light_list()
        current = self.geometry_stage(
            graph,
            "opaque",
            buffers=geometry_buffers,
            queue_range=opaque_queue_range(),
            msaa_samples=msaa_samples,
            clear=True,
        )
        with graph.pass_result(current):
            resources = result_resources(current)
            graph.injection_point("after_opaque", resources=resources)
            graph.effects(
                "after_opaque",
                scope="stage",
                display_name="After Opaque",
                inputs=resources,
                outputs={"color"},
                capabilities={"fullscreen"},
            )
            current = graph.current_pass_result

        # Pass 2: Skybox (renders after opaque, depth-tested)
        add_skybox_pass(graph)
        current = graph.derive_pass_result("sky", current, {"color": graph.get_texture("color")})
        with graph.pass_result(current):
            resources = result_resources(current)
            graph.injection_point("after_sky", resources=resources)
            graph.effects(
                "after_sky", scope="composite", display_name="After Sky",
                inputs=resources, outputs={"color"}, capabilities={"fullscreen"},
            )
            current = graph.current_pass_result

        # Pass 3: Transparent objects (back-to-front for blending)
        if temporal_aa:
            add_temporal_aa(graph, current)
        add_transparent_pass(graph, material_pass=self.material_pass, reads=lit_reads)
        current = graph.derive_pass_result(
            "transparent", current, {"color": graph.get_texture("color")}
        )
        with graph.pass_result(current):
            resources = result_resources(current)
            graph.injection_point("after_transparent", resources=resources)
            graph.effects(
                "after_transparent", scope="composite",
                display_name="After Transparent", inputs=resources,
                outputs={"color"}, capabilities={"fullscreen"},
            )
            current = graph.current_pass_result

        # Camera UI, final post-processing, display encoding and Screen UI use
        # one canonical tail in every built-in pipeline.
        if not preview:
            with graph.pass_result(current):
                graph.screen_ui_section(resources=result_resources(current))

        graph.set_output(COLOR_TEXTURE)
