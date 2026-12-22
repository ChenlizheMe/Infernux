import infernux.shader as shader


class ResolveMotionMsaa(shader.fullscreen):
    shader_id = "infernux/internal/resolve_motion_msaa"
    hidden = True
    depth_tex = shader.input("depth", shader.Depth2DMS)
    motion_tex = shader.input("motion", shader.Color2DMS)

    def main(self, ctx: shader.fragment_input) -> shader.vec4:
        pixel = shader.ivec2(ctx.position.xy)
        nearest_depth = 0.0
        nearest_sample = 0
        for i in range(int(shader.sample_count(self.depth_tex))):
            depth = shader.load(self.depth_tex, pixel, i)
            if depth > nearest_depth:
                nearest_depth = depth
                nearest_sample = i
        if nearest_depth == 0.0:
            return shader.vec4(0.0)
        return shader.load(self.motion_tex, pixel, nearest_sample)
