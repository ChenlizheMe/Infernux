import infernux.shader as shader


class ChannelMixer(shader.fullscreen):
    shader_id = "infernux/post/channel_mixer"
    hidden = True
    source_tex = shader.input("color", shader.Color2D, domain="scene_linear_hdr")
    red_output = shader.parameter.vec3(default=(1.0, 0.0, 0.0))
    green_output = shader.parameter.vec3(default=(0.0, 1.0, 0.0))
    blue_output = shader.parameter.vec3(default=(0.0, 0.0, 1.0))

    def main(self, uv: shader.vec2) -> shader.vec4:
        source = shader.sample(self.source_tex, uv)
        mixed = shader.vec3(
            shader.dot(source.rgb, self.red_output),
            shader.dot(source.rgb, self.green_output),
            shader.dot(source.rgb, self.blue_output),
        )
        return shader.vec4(mixed, source.a)
