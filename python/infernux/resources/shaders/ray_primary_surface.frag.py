import infernux.shader as shader
from infernux.shader.lib.ray_surface_history import validate_ray_primary


class RayPrimarySurface(shader.fullscreen):
    shader_id = "infernux/internal/ray_primary_surface"
    hidden = True
    gbuffer_surface = shader.input("gbuffer_surface", shader.UInt2D)
    gbuffer_depth = shader.input("gbuffer_depth", shader.Depth2D)
    gbuffer_normal = shader.input("gbuffer_normal", shader.Color2D)
    replay_surface = shader.input("replay_surface", shader.UInt2D)
    replay_depth = shader.input("replay_depth", shader.Depth2D)

    def main(self, ctx: shader.fragment_input) -> shader.uvec4:
        pixel = shader.ivec2(ctx.position.xy)
        surface = shader.load(self.gbuffer_surface, pixel, 0).x
        replay = shader.load(self.replay_surface, pixel, 0)
        depth = shader.load(self.gbuffer_depth, pixel, 0)
        replay_depth = shader.load(self.replay_depth, pixel, 0)
        return validate_ray_primary(surface, depth, replay_depth, replay, self.gbuffer_normal, pixel)
