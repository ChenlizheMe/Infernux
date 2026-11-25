import infernux.shader as shader


class RayFeedbackRadiance(shader.fullscreen):
    """Record the opaque image that the next frame's screen rays reflect.

    The displayed diffuse light is a long coefficient history, which trails any
    change by its estimated lag. Screen rays that reused it would add that delay
    once per bounce, so the recorded surfaces reflect the history plus its lag.
    The lag estimate averages to zero once the history is steady.
    """

    shader_id = "infernux/internal/ray_feedback_radiance"
    hidden = True
    source_tex = shader.input("source_tex", shader.Color2D)
    base_color = shader.input("base_color", shader.Color2D)
    frame = shader.input("frame", shader.Color2D)
    primary = shader.input("primary", shader.UInt2D)
    lag = shader.input("lag", shader.Color2D)
    red_sh = shader.input("red_sh", shader.Color2D)
    green_sh = shader.input("green_sh", shader.Color2D)
    blue_sh = shader.input("blue_sh", shader.Color2D)
    divisor = shader.parameter.int(default=2)
    dead_zone = shader.parameter.float(default=0.05)

    def main(self, ctx: shader.fragment_input) -> shader.vec4:
        pixel = shader.ivec2(ctx.position.xy)
        color = shader.load(self.source_tex, pixel, 0)
        if shader.load(self.primary, pixel, 0).x == 0:
            return color
        extent = shader.ivec2(shader.dimensions(self.lag, 0))
        cell = shader.min(shader.ivec2(shader.uvec2(pixel) // shader.uint(self.divisor)), extent - 1)
        lag = shader.load(self.lag, cell, 0).rgb
        level = shader.vec3(shader.load(self.red_sh, cell, 0).x, shader.load(self.green_sh, cell, 0).x,
                            shader.load(self.blue_sh, cell, 0).x)
        luminance = shader.vec3(0.2126, 0.7152, 0.0722)
        # Noise also moves the history slowly; extrapolated, it would make whole walls
        # wander. Shrink by a small fraction of the light: symmetric noise stays unbiased.
        trend = shader.abs(shader.dot(lag, luminance))
        scale = shader.saturate(1.0 - self.dead_zone * shader.max(shader.dot(level, luminance), 0.0)
                                / shader.max(trend, 1.0e-12))
        if scale <= 0.0:
            return shader.vec4(shader.max(color.rgb, shader.vec3(0.0)), color.a)
        lag *= scale
        frame = shader.load(self.frame, pixel, 0)
        base = shader.load(self.base_color, pixel, 0)
        # Lambert albedo with metallic in alpha and material occlusion in the frame's w.
        # A DC-only lobe gives 0.886 times its coefficient as irradiance at any normal.
        albedo = base.rgb * ((1.0 - base.a) * frame.w * (0.8862269255 * 0.3183098862))
        return shader.vec4(shader.max(color.rgb + albedo * lag, shader.vec3(0.0)), color.a)
