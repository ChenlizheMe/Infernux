import infernux.shader as shader


class CameraMotion(shader.fullscreen):
    """Seed camera-reprojected RG16F motion vectors from single-sample scene depth."""

    shader_id = "infernux/internal/camera_motion"
    hidden = True
    depth_tex = shader.input("depth_tex", shader.Depth2D)

    def main(self, ctx: shader.fragment_input) -> shader.vec4:
        pixel = shader.ivec2(ctx.position.xy)
        depth = shader.load(self.depth_tex, pixel, 0)
        if depth <= 0.0:
            return shader.vec4(0.0)
        extent = shader.vec2(shader.dimensions(self.depth_tex, 0))
        uv = (shader.vec2(pixel) + 0.5) / extent
        camera = shader.camera()
        clip = shader.vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0)
        world = camera.inverse_view_projection_matrix @ clip
        prev_clip = camera.previous_view_projection_matrix @ world
        if world.w <= 0.0 or prev_clip.w <= 0.0:
            return shader.vec4(0.0)
        prev_ndc = prev_clip.xy / shader.max(shader.abs(prev_clip.w), 1.0e-6)
        prev_uv = shader.vec2(prev_ndc.x, -prev_ndc.y) * 0.5 + 0.5
        motion = (uv - prev_uv) - shader._view_jitter_delta_uv()
        return shader.vec4(motion, 0.0, 0.0)
