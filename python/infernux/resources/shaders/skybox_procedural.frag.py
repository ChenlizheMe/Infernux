import infernux.shader as shader


class ProceduralSky(shader.frag):
    shader_id = "infernux/skybox/procedural"
    render_queue = 32767
    depth_write = False
    depth_test = "less_equal"
    pass_tag = "Skybox"
    cast_shadows = False
    # 0 spring/summer, 1 autumn, 2 winter, 3 olden (Tiny Glade's glades), 4 the colors below.
    season = shader.material.int(default=0, range=(0, 4))
    sky_top_color = shader.material.color(default=(0.431, 0.494, 0.612, 1.0))
    sky_horizon_color = shader.material.color(default=(0.651, 0.725, 0.816, 1.0))
    ground_color = shader.material.color(default=(0.345, 0.345, 0.345, 1.0))
    exposure = shader.material.float(default=1.0)

    def main(self, ctx: shader.mesh_input) -> shader.vec4:
        # The sky light already carries the season, the colors and the Sun's hour.
        return shader.vec4(shader.lighting.sky(shader.normalize(ctx.position_ws)) * self.exposure, 1.0)
