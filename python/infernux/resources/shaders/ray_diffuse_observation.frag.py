import infernux.shader as shader
from infernux.shader.lib.camera import world_position
from infernux.shader.lib.ray_diffuse_sampling import diffuse_guide, diffuse_shading_normal
from infernux.shader.lib.ray_sh_filter import sh_trace_pixel
from infernux.shader.lib.surface import decode_octahedral_normal
from infernux.shader.lib.probe_volume import probe_grid
from infernux.shader.lib.ray_signal import pack_ray_signal


class RayDiffuseObservation(shader.fullscreen):
    shader_id = "infernux/internal/ray_diffuse_observation"
    hidden = True
    primary = shader.input("primary", shader.UInt2D)
    screen_depth = shader.input("screen_depth", shader._UInt2DGather)
    old_red = shader.input("old_red", shader.Color2D)
    old_green = shader.input("old_green", shader.Color2D)
    old_blue = shader.input("old_blue", shader.Color2D)
    divisor = shader.parameter.int(default=4)
    sh_divisor = shader.parameter.int(default=2)
    temporal = shader.parameter.bool(default=True)
    guided = shader.parameter.bool(default=True)

    candidate_ray = shader.input("candidate_ray", shader.UInt2D)
    candidate_hit = shader.input("candidate_hit", shader.UInt2D)
    surface_records = shader.input("surface_records", shader.Buffer[shader.uvec4])
    probe_meta = shader.input("probe_meta", shader.Color2D)
    probe_shift = shader.input("probe_shift", shader.Color2D)
    probe_irradiance = shader.input("probe_irradiance", shader.Color2D)
    probe_depth = shader.input("probe_depth", shader.Color2D)
    probe_cell_size = shader.parameter.float(default=1.0)
    probe_size = shader.parameter.vec4(default=(24.0, 12.0, 24.0, 1.0))

    def main(self, ctx: shader.fragment_input) -> shader.uvec4:
        cell = shader.ivec2(ctx.position.xy)
        candidate = shader.load(self.candidate_ray, cell, 0)
        hit = shader.load(self.candidate_hit, cell, 0)
        if (candidate.w & shader.uint(0x80000000)) == 0:
            return pack_ray_signal(shader.as_float(candidate), hit.xy)
        full = shader.ivec2(shader.dimensions(self.primary, 0))
        index = shader._view_sample_index() if self.temporal else shader.uint(0)
        site = sh_trace_pixel(cell, self.divisor, full, index)
        receiver = shader.load(self.primary, site, 0)
        geometric_normal = decode_octahedral_normal(shader.unpack_half_2x16(receiver.z))
        camera = shader.camera()
        shading_normal = diffuse_shading_normal(self.screen_depth, site, camera)
        # The exact triangle traversal needs the point on the phase-selected raster surface.
        uv = (shader.vec2(site) + 0.5) / shader.vec2(full)
        position = world_position(uv, shader.as_float(receiver.y), camera)
        guide = shader.vec4(0.0)
        if self.guided:
            guide = diffuse_guide(site, self.sh_divisor, self.old_red, self.old_green, self.old_blue)
        sample = shader.ray._diffuse_sample(
            position, geometric_normal, shading_normal, shader.uvec2(cell), self.temporal, guide,
            candidate, hit, self.surface_records, self.probe_meta, self.probe_shift, self.probe_irradiance,
            self.probe_depth, probe_grid(self.probe_cell_size, self.probe_size), self.probe_size
        )
        return pack_ray_signal(sample.radiance, sample.witness)
