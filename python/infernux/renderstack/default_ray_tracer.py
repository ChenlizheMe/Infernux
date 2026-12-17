"""Built-in software ray transport and per-view reconstruction stages."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

from infernux.rendergraph.graph import Format, TextureHandle
from infernux.renderstack import _diffuse_irradiance
from infernux.renderstack._pipeline_common import DEPTH_TEXTURE, MOTION_TEXTURE, draw_deferred_geometry
from infernux.renderstack._platform_quality import mobile_profile_active
from infernux.renderstack.pass_result import PassResult
from infernux.renderstack.ray_tracer import RayTracer, RayTracingContext


@dataclass(frozen=True)
class RaySurfaceGuides:
    """The material surface and its raster-validated primary identity."""

    surface: PassResult
    primary: TextureHandle


def _hit_distance(graph, packet):
    """Distance in world units along the fresh secondary ray, zero without a finite hit."""
    output = graph.create_texture(f"{packet.name}/hit_distance", format=Format.R32_SFLOAT,
                                  size_divisor=packet.size_divisor, samples=1)
    with graph.add_pass(f"Decode {packet.name} hit distance") as p:
        p.set_texture("signal", packet)
        p.write_color(output)
        p.fullscreen_quad("infernux/internal/ray_hit_distance")
    return output


class DefaultRayTracer(RayTracer):
    """Raster primary surfaces, software world queries and temporal reconstruction."""

    def prepare_guides(self, ctx: RayTracingContext) -> RaySurfaceGuides:
        surface = ctx.surface
        if surface is None:
            raise ValueError("DefaultRayTracer requires a material surface result")
        geometry = ctx.geometry or surface
        if any(surface.sample(key) is not geometry.sample(key) for key in (DEPTH_TEXTURE, "surface")):
            raise ValueError("DefaultRayTracer requires depth and surface identity from the same geometry")
        if ctx.reconstruct:
            # Plan both outputs before materializing the current surface by itself.
            geometry.sample("ray_surface_reprojection")
        return RaySurfaceGuides(surface, geometry.sample("ray_primary_surface"))

    def trace(self, ctx, guides, *, divisor):
        """Generate diffuse samples and hit witnesses on the configured trace grid."""
        return _diffuse_irradiance.trace_diffuse(ctx, guides, divisor)

    def reconstruct_diffuse(self, ctx, raw, guides):
        """Return full-resolution diffuse irradiance."""
        return _diffuse_irradiance.reconstruct_diffuse(ctx, guides, raw)

    def build(self, ctx: RayTracingContext):
        guides = self.prepare_guides(ctx)
        observation = self.trace(ctx, guides, divisor=_diffuse_irradiance.trace_grid(ctx.quality))
        irradiance = self.reconstruct_diffuse(ctx, observation, guides)
        raw = {"diffuse_irradiance": observation}
        if isinstance(observation, _diffuse_irradiance.DiffuseObservation):
            raw["diffuse_hit_distance"] = partial(_hit_distance, ctx.graph, observation.witness)
        return ctx.publish(raw=raw, denoised={"diffuse_irradiance": irradiance})


def draw_surface_replay(context):
    graph = context.graph
    stem = f"_result/{context.source}/ray_surface"
    replay = graph.create_texture(f"{stem}_witness", format=Format.RGBA32_UINT, samples=1)
    seeded_motion = graph.create_texture(f"{stem}_seeded_motion", format=Format.RG16_SFLOAT, samples=1)
    depth = graph.create_texture(f"{stem}_depth", format=Format.D32_SFLOAT, samples=1)
    with graph.add_pass(f"{context.source}/Ray Surface Replay") as render_pass:
        render_pass.write_color(replay, slot=0)
        render_pass.write_color(seeded_motion, slot=1)
        draw_deferred_geometry(render_pass, depth, context.queue_range, context.sort_mode, "ray_surface")
    context.publish("ray_surface_depth", depth)
    context.publish("ray_surface_seeded_motion", seeded_motion)
    return replay


def provide_ray_primary_surface(context, *, previous=None):
    graph = context.graph
    stem = f"_result/{context.source}/ray_primary"
    result = graph.get_texture(f"{stem}/write")
    if result is None:
        result = graph.create_texture(f"{stem}/witness", format=Format.RGBA32_UINT, samples=1)
    fuse_motion = previous is not None and mobile_profile_active() and not context.has(MOTION_TEXTURE)
    if previous is not None:
        mask = graph.create_texture(f"_result/{context.source}/ray_surface_reprojection",
                                    format=Format.RG32_UINT, samples=1)
        context.publish("ray_previous_primary_surface", previous)
        context.publish("ray_surface_reprojection", mask)
        if fuse_motion:
            motion_out = graph.create_texture(f"_result/{context.source}/{MOTION_TEXTURE}",
                                              format=Format.RG16_SFLOAT, samples=1)
            context.publish(MOTION_TEXTURE, motion_out)
    with graph.add_pass(f"{context.source}/Ray Surface Witness") as render_pass:
        render_pass.write_color(result)
        render_pass.set_textures({
            "gbuffer_surface": context.sample("surface"),
            "gbuffer_depth": context.sample(DEPTH_TEXTURE),
            "gbuffer_normal": context.sample("surface_frame"),
            "replay_surface": context.sample("ray_surface_motion"),
            "replay_depth": context.sample("ray_surface_depth"),
        })
        if previous is None:
            render_pass.fullscreen_quad("infernux/internal/ray_primary_surface")
        elif fuse_motion:
            render_pass.set_texture("previous_primary", previous)
            render_pass.write_color(mask, slot=1)
            render_pass.write_color(motion_out, slot=2)
            render_pass.fullscreen_quad("infernux/internal/ray_surface_reproject_motion")
        else:
            render_pass.set_texture("previous_primary", previous)
            render_pass.write_color(mask, slot=1)
            render_pass.fullscreen_quad("infernux/internal/ray_surface_reproject")
    return result
