import infernux.shader as shader
from infernux.shader.lib.ray_surface_depth import ray_previous_eye_depth
from infernux.shader.lib.ray_surface_history import reproject_ray_surface, validate_ray_primary


class RaySurfaceReprojectMotion(shader.fullscreen):
    """Fused primary witness, reprojection mask, and RG16F motion vectors for mobile TAA."""

    shader_id = "infernux/internal/ray_surface_reproject_motion"
    hidden = True
    gbuffer_surface = shader.input("gbuffer_surface", shader.UInt2D)
    gbuffer_depth = shader.input("gbuffer_depth", shader.Depth2D)
    gbuffer_normal = shader.input("gbuffer_normal", shader.Color2D)
    replay_surface = shader.input("replay_surface", shader.UInt2D)
    replay_depth = shader.input("replay_depth", shader.Depth2D)
    previous_primary = shader.input("previous_primary", shader.UInt2D)

    def main(self, ctx: shader.fragment_input) -> tuple[shader.uvec4, shader.uvec4, shader.vec4]:
        pixel = shader.ivec2(ctx.position.xy)
        replay = shader.load(self.replay_surface, pixel, 0)
        surface = validate_ray_primary(shader.load(self.gbuffer_surface, pixel, 0).x,
                                       shader.load(self.gbuffer_depth, pixel, 0),
                                       shader.load(self.replay_depth, pixel, 0), replay, self.gbuffer_normal, pixel)
        extent = shader.ivec2(shader.dimensions(self.gbuffer_surface, 0))
        reprojected = reproject_ray_surface(pixel, extent, surface, replay, self.previous_primary)
        motion = shader.vec2(0.0)
        if replay.x != 0 and (replay.w >> 31) != 0 and ray_previous_eye_depth(replay.w) >= 0.0:
            motion = shader.unpack_half_2x16(replay.z)
        return surface, reprojected, shader.vec4(motion, 0.0, 0.0)
