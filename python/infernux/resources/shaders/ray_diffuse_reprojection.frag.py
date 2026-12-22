import infernux.shader as shader
from infernux.shader.lib.ray_surface_history import reproject_ray_surface


class RayDiffuseReprojection(shader.fullscreen):
    shader_id = "infernux/internal/ray_diffuse_reprojection"
    hidden = True
    primary = shader.input("primary", shader.UInt2D)
    previous_primary = shader.input("previous_primary", shader.UInt2D)
    motion = shader.input("motion", shader.UInt2D)

    def main(self, ctx: shader.fragment_input) -> shader.uvec4:
        pixel = shader.ivec2(ctx.position.xy)
        surface = shader.load(self.primary, pixel, 0)
        movement = shader.load(self.motion, pixel, 0)
        extent = shader.ivec2(shader.dimensions(self.primary, 0))
        return reproject_ray_surface(pixel, extent, surface, movement, self.previous_primary)
