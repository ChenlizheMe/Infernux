import infernux.shader as shader
from infernux.shader.lib.ray_surface_history import reproject_ray_surface, validate_ray_primary


class RaySurfaceReproject(shader.fullscreen):
    shader_id = "infernux/internal/ray_surface_reproject"
    hidden = True
    gbuffer_surface = shader.input("gbuffer_surface", shader.UInt2D)
    gbuffer_depth = shader.input("gbuffer_depth", shader.Depth2D)
    gbuffer_normal = shader.input("gbuffer_normal", shader.Color2D)
    replay_surface = shader.input("replay_surface", shader.UInt2D)
    replay_depth = shader.input("replay_depth", shader.Depth2D)
    previous_primary = shader.input("previous_primary", shader.UInt2D)

    def main(self, ctx: shader.fragment_input) -> tuple[shader.uvec4, shader.uvec4]:
        pixel = shader.ivec2(ctx.position.xy)
        replay = shader.load(self.replay_surface, pixel, 0)
        surface = validate_ray_primary(shader.load(self.gbuffer_surface, pixel, 0).x,
                                       shader.load(self.gbuffer_depth, pixel, 0),
                                       shader.load(self.replay_depth, pixel, 0), replay, self.gbuffer_normal, pixel)
        extent = shader.ivec2(shader.dimensions(self.gbuffer_surface, 0))
        return surface, reproject_ray_surface(pixel, extent, surface, replay, self.previous_primary)
