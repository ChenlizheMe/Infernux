import infernux.shader as shader


class FullscreenCopyMsaa(shader.fullscreen):
    shader_id = "infernux/internal/fullscreen_copy_msaa"
    hidden = True
    source_tex = shader.input("color", shader.Color2DMS)

    def main(self, ctx: shader.multisample_input) -> shader.vec4:
        return shader.load(self.source_tex, shader.ivec2(ctx.position.xy), int(ctx.sample_index))
