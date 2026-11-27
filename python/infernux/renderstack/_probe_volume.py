"""Camera-centered world probe volume backing off-screen bounces and new screen history."""

from __future__ import annotations

from dataclasses import dataclass

from infernux.rendergraph.graph import Format, TextureHandle
from infernux.renderstack._pipeline_common import bind_ray_world
from infernux.renderstack._platform_quality import effective_probe_grid
from infernux.renderstack.ray_tracer import RayTracingQuality

# Keep the same world coverage at every quality level.
_PROBE_GRIDS = {
    RayTracingQuality.LIGHTWEIGHT: ((12, 6, 12), 2.0),
    RayTracingQuality.STANDARD: ((16, 8, 16), 1.5),
    RayTracingQuality.HIGH: ((24, 12, 24), 1.0),
}
# Mirrors probe_volume.shaderlib.py: 8 rays per probe, a quarter of the probe rows per
# frame, one meta and shift texel and an 8x8 octahedral irradiance and distance tile per probe.
PROBE_RAYS = 8
PROBE_PHASES = 4
PROBE_TILE = 8


@dataclass(frozen=True)
class ProbeVolume:
    meta: TextureHandle
    shift: TextureHandle
    irradiance: TextureHandle
    depth: TextureHandle
    cell_size: float
    size: tuple[float, float, float, float]

    def textures(self, prefix: str = "probe_") -> dict[str, TextureHandle]:
        return {prefix + "meta": self.meta, prefix + "shift": self.shift, prefix + "irradiance": self.irradiance,
                prefix + "depth": self.depth}

    def bind(self, render_pass, prefix: str = "probe_") -> None:
        render_pass.set_textures(self.textures(prefix))
        render_pass.set_param(prefix + "cell_size", self.cell_size)
        render_pass.set_param(prefix + "size", self.size)


def _history(graph, name, format, size):
    read, write = graph.create_temporal_history(name, format=format, size=size)
    read._depends_on_ray_world = write._depends_on_ray_world = True
    read._responds_to_ray_lighting = write._responds_to_ray_lighting = True
    return read, write


def update_probe_volume(ctx, surface_records) -> ProbeVolume:
    """Trace this frame's probe updates; returns the volume consumers read (last frame's)."""
    graph = ctx.graph
    (count_x, count_y, height), cell_size = effective_probe_grid(
        *_PROBE_GRIDS[ctx.quality], getattr(ctx.quality, "name", "")
    )
    width = count_x * count_y
    tiles = (width * PROBE_TILE, height * PROBE_TILE)
    meta, meta_out = _history(graph, f"{ctx.name}/probes/meta", Format.RGBA16_SFLOAT, (width, height))
    shift, shift_out = _history(graph, f"{ctx.name}/probes/shift", Format.RGBA16_SFLOAT, (width, height))
    irradiance, irradiance_out = _history(graph, f"{ctx.name}/probes/irradiance", Format.RGBA16_SFLOAT, tiles)
    depth, depth_out = _history(graph, f"{ctx.name}/probes/depth", Format.RG16_SFLOAT, tiles)
    lag, lag_out = _history(graph, f"{ctx.name}/probes/lag", Format.RGBA16_SFLOAT, tiles)
    # Every consumer is another bounce, so all of them read the lag-corrected irradiance.
    lit, lit_out = _history(graph, f"{ctx.name}/probes/lit", Format.RGBA16_SFLOAT, tiles)
    size = (float(count_x), float(count_y), float(height), 1.0)
    previous = ProbeVolume(meta, shift, lit, depth, cell_size, size)
    ray_grid = (width, PROBE_RAYS * height // PROBE_PHASES)
    rays = graph.create_texture(f"{ctx.name}/probes/rays", format=Format.RGBA16_SFLOAT, size=ray_grid)
    witness = graph.create_texture(f"{ctx.name}/probes/witness", format=Format.RGBA32_UINT, size=ray_grid)
    distance = graph.create_texture(f"{ctx.name}/probes/distance", format=Format.RG32_UINT, size=ray_grid)
    with graph.add_pass("Ray Probe Trace") as p:
        bind_ray_world(p, ctx.world.materials)
        p.set_textures({"probe_meta": meta, "probe_shift": shift})
        p.set_param("cell_size", cell_size)
        p.set_param("size", size)
        p.write_color(witness)
        p.write_color(distance, slot=1)
        p.fullscreen_quad("infernux/internal/ray_probe_trace")
    with graph.add_pass("Ray Probe Shade") as p:
        bind_ray_world(p, ctx.world.materials)
        p.set_textures({**previous.textures(), "witness": witness, "hit_distance": distance})
        p.set_buffer("surface_records", surface_records)
        p.set_param("cell_size", cell_size)
        p.set_param("size", size)
        p.write_color(rays)
        p.fullscreen_quad("infernux/internal/ray_probe_shade")
    with graph.add_pass("Ray Probe Volume Update") as p:
        p.set_textures({"probe_meta": meta, "probe_shift": shift, "probe_rays": rays})
        p.set_param("cell_size", cell_size)
        p.set_param("size", size)
        p.write_color(meta_out, slot=0)
        p.write_color(shift_out, slot=1)
        p.fullscreen_quad("infernux/internal/ray_probe_update")
    with graph.add_pass("Ray Probe Tiles Update") as p:
        p.set_textures({"probe_meta": meta, "probe_irradiance": irradiance, "probe_depth": depth, "probe_lag": lag,
                        "probe_rays": rays})
        p.set_param("cell_size", cell_size)
        p.set_param("size", size)
        p.write_color(irradiance_out, slot=0)
        p.write_color(depth_out, slot=1)
        p.write_color(lag_out, slot=2)
        p.write_color(lit_out, slot=3)
        p.fullscreen_quad("infernux/internal/ray_probe_tiles")
    return previous
