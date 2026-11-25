import infernux.shader as shader
from infernux.shader.lib.camera import world_position
from infernux.shader.lib.ray_diffuse_sampling import diffuse_guide, diffuse_shading_normal
from infernux.shader.lib.ray_sh_filter import sh_trace_pixel
from infernux.shader.lib.surface import decode_octahedral_normal


class RayDiffuseCandidates(shader.fullscreen):
    shader_id = "infernux/internal/ray_diffuse_candidates"
    hidden = True
    primary = shader.input("primary", shader.UInt2D)
    screen_depth = shader.input("screen_depth", shader._UInt2DGather)
    previous_radiance = shader.input("previous_radiance", shader.History2D, domain="scene_linear_hdr")
    reprojection = shader.input("reprojection", shader.UInt2D)
    old_red = shader.input("old_red", shader.Color2D)
    old_green = shader.input("old_green", shader.Color2D)
    old_blue = shader.input("old_blue", shader.Color2D)
    divisor = shader.parameter.int(default=4)
    sh_divisor = shader.parameter.int(default=2)
    temporal = shader.parameter.bool(default=True)
    guided = shader.parameter.bool(default=True)

    def main(self, ctx: shader.fragment_input) -> tuple[shader.uvec4, shader.uvec4]:
        cell = shader.ivec2(ctx.position.xy)
        full = shader.ivec2(shader.dimensions(self.primary, 0))
        index = shader._view_sample_index() if self.temporal else shader.uint(0)
        site = sh_trace_pixel(cell, self.divisor, full, index)
        receiver = shader.load(self.primary, site, 0)
        if receiver.x == 0:
            return shader.uvec4(0), shader.uvec4(0)
        geometric_normal = decode_octahedral_normal(shader.unpack_half_2x16(receiver.z))
        camera = shader.camera()
        shading_normal = diffuse_shading_normal(self.screen_depth, site, camera)
        # The exact triangle traversal needs the point on the phase-selected raster surface.
        uv = (shader.vec2(site) + 0.5) / shader.vec2(full)
        position = world_position(uv, shader.as_float(receiver.y), camera)
        # Each half-resolution texel represents one of the four full-resolution sample centers.
        scale = 0.25 * shader.vec2(full)
        phase = shader.vec2(site & 1)
        sample_grid = shader.vec4(scale, scale + 0.25 - 0.5 * phase)
        guide = shader.vec4(0.0)
        if self.guided:
            guide = diffuse_guide(site, self.sh_divisor, self.old_red, self.old_green, self.old_blue)
        candidate = shader.ray._diffuse_candidates(
            position, geometric_normal, shading_normal, shader.uvec2(cell), self.temporal,
            self.screen_depth, sample_grid, self.previous_radiance, self.reprojection, guide
        )
        return candidate.ray, candidate.hit
