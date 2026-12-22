"""Apply screen-space and traced indirect lighting to forward-shaded surfaces."""

from dataclasses import dataclass

from infernux.rendergraph.graph import Format
from infernux.renderstack._pipeline_common import (
    COLOR_TEXTURE,
    DEPTH_TEXTURE,
    SHADOW_MAP_TEXTURE,
    SUN_SHADOW_MASK_TEXTURE,
    SURFACE_RECORDS_BUFFER,
    bind_deferred_surface,
    create_deferred_gbuffer,
    deferred_surface_inputs,
    draw_deferred_geometry,
    opaque_queue_range,
    write_deferred_gbuffer,
)
from infernux.renderstack._platform_quality import mobile_profile_active
from infernux.renderstack.default_ray_tracer import DefaultRayTracer


@dataclass(frozen=True)
class ForwardSurface:
    """Single-sample material guides captured before forward shading."""

    depth: object
    buffers: dict
    stage: object
    sun_shadow_mask: object = None


def capture_forward_surface(pipeline, graph, *, sun_shadows):
    """Capture the material guides and, with a shadow atlas, resolve the Sun's screen mask."""
    surface_depth = graph.create_texture("forward_surface_depth", format=Format.D32_SFLOAT, samples=1)
    buffers = create_deferred_gbuffer(graph)
    queues = opaque_queue_range()
    with graph.add_pass("Forward Material Surface") as capture:
        write_deferred_gbuffer(capture, buffers)
        draw_deferred_geometry(capture, surface_depth, queues, "front_to_back", "gbuffer")
    surface = pipeline.geometry_stage(
        graph, "forward_surface",
        buffers={**buffers, "depth": surface_depth, "shadow_map": graph.get_texture(SHADOW_MAP_TEXTURE)},
        queue_range=queues, clear=True, materialize_requirements=False,
    )
    if sun_shadows and pipeline.global_illumination:
        surface.sample("ray_surface_reprojection")
    mask = add_sun_shadow_mask(graph, surface) if sun_shadows else None
    return ForwardSurface(surface_depth, buffers, surface, mask)


def add_sun_shadow_mask(graph, surface, *, quality_name: str = ""):
    """Produce filtered screen-space visibility for the primary directional light."""
    stem = f"_result/{surface.source}/sun_shadow"
    raw = graph.create_texture(f"{stem}/raw", format=Format.RGBA16_SFLOAT, samples=1)
    mobile = mobile_profile_active()
    with graph.add_pass(f"{surface.source}/Sun Shadow") as p:
        p.set_texture("normal_tex", surface.sample("surface_frame"))
        p.set_texture("surface_tex", surface.sample("surface"))
        p.set_texture("depth_tex", surface.sample(DEPTH_TEXTURE))
        p.set_buffer(SURFACE_RECORDS_BUFFER, surface.sample(SURFACE_RECORDS_BUFFER))
        if mobile:
            p.set_param("contact_shadows", False)
            p.set_param("mobile_fast", True)
            if quality_name.strip().upper() == "LIGHTWEIGHT":
                p.set_param("mobile_low", True)
        p.write_color(raw)
        p.fullscreen_quad("infernux/internal/sun_shadow")
    reprojection = surface.has("ray_surface_reprojection")
    motion = surface.sample("ray_surface_reprojection" if reprojection else "motion")
    previous, current = graph.create_temporal_history(f"{stem}/history", format=Format.RGBA16_SFLOAT)
    mask = graph.create_texture(SUN_SHADOW_MASK_TEXTURE, format=Format.RG16_SFLOAT, samples=1)
    with graph.add_pass(f"{surface.source}/Sun Shadow Temporal") as p:
        # The packed input is unsigned even when raster motion is selected.
        p.set_textures({"raw": raw, "history": previous,
                        "reprojection": motion if reprojection else surface.sample("surface"),
                        "motion": raw if reprojection else motion})
        p.set_param("use_reprojection", reprojection)
        if mobile:
            p.set_param("mobile_fast", True)
        p.write_color(mask, slot=0)
        p.write_color(current, slot=1)
        p.fullscreen_quad("infernux/internal/sun_shadow_temporal")
    return mask


def add_forward_indirect(pipeline, graph, samples, captured):
    """Correct indirect light only, from guides captured before forward shading."""
    color = graph.get_texture(COLOR_TEXTURE)
    depth = graph.get_texture(DEPTH_TEXTURE)
    surface = captured.stage
    diffuse = None
    if pipeline.global_illumination:
        context = pipeline._ray_context(graph, surface, surface)
        result = DefaultRayTracer().build(context)
        diffuse = result.denoised.sample("diffuse_irradiance")

    visibility = surface.sample("ambient_visibility")
    delta = graph.create_texture("forward_indirect_delta", format=Format.RGBA16_SFLOAT, samples=1)
    with graph.add_pass("Forward Indirect Delta") as lighting:
        bind_deferred_surface(lighting, deferred_surface_inputs(surface))
        lighting.set_textures({
            "ambient_visibility": visibility,
            "diffuse_irradiance": diffuse or visibility,
        })
        lighting.set_param("gi_intensity", pipeline.gi_intensity)
        lighting.set_param("gi_saturation", pipeline.gi_saturation)
        lighting.set_param("ssao_strength", pipeline.ssao_strength)
        lighting.set_param("ssao_contrast", pipeline.ssao_contrast)
        lighting.set_param("ssao_min_visibility", pipeline.ssao_min_visibility)
        lighting.set_param("ssao_contact_offset", pipeline.ssao_contact_offset)
        lighting.set_param("diffuse_enabled", diffuse is not None)
        lighting.write_color(delta)
        lighting.fullscreen_quad("infernux/internal/forward_indirect_delta")

    snapshot = graph.create_texture("forward_opaque_color", format=Format.RGBA16_SFLOAT, samples=samples)
    suffix = "_msaa" if samples > 1 else ""
    with graph.add_pass("Forward Opaque Snapshot") as copy:
        copy.set_texture("source_tex", color)
        copy.write_color(snapshot)
        copy.fullscreen_quad(f"infernux/internal/fullscreen_copy{suffix}")
    with graph.add_pass("Forward Indirect Lighting") as composite:
        composite.set_textures({"source_tex": snapshot, "opaque_depth": depth,
                                "surface_depth": captured.depth, "delta": delta})
        composite.write_color(color)
        composite.fullscreen_quad(f"infernux/internal/forward_indirect_composite{suffix}")
    result = {"ambient_visibility": visibility, SURFACE_RECORDS_BUFFER: captured.buffers[SURFACE_RECORDS_BUFFER]}
    if samples == 1 and surface.has("ray_surface_seeded_motion"):
        result["ray_surface_seeded_motion"] = surface.sample("ray_surface_seeded_motion")
    return result
