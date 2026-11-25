import infernux.shader as shader
from infernux.shader.lib.ray_surface_depth import diffuse_previous_uv_delta


class SunShadowTemporal(shader.fullscreen):
    """Accumulate Sun PCSS like Tiny Glade: clamp history to the local tap distribution, blend 1/8."""

    shader_id = "infernux/internal/sun_shadow_temporal"
    hidden = True
    raw = shader.input("raw", shader.Color2D)
    history = shader.input("history", shader.History2D)
    reprojection = shader.input("reprojection", shader.UInt2D)
    motion = shader.input("motion", shader.Color2D)
    use_reprojection = shader.parameter.bool(default=False)

    def main(self, ctx: shader.fragment_input) -> tuple[shader.vec4, shader.vec4]:
        pixel = shader.ivec2(ctx.position.xy)
        center = shader.load(self.raw, pixel, 0)
        if center.w <= 0.0:
            return shader.vec4(center.x, center.z, 0.0, 0.0), shader.vec4(center.x)
        size = shader.ivec2(shader.dimensions(self.raw, 0))
        # Every tap of the neighbouring receivers on this surface describes the visibility distribution.
        total = 0.0
        mean = 0.0
        square = 0.0
        for y in range(-1, 2):
            for x in range(-1, 2):
                tap = shader.load(self.raw, shader.clamp(pixel + shader.ivec2(x, y), shader.ivec2(0), size - 1), 0)
                if tap.w > 0.0 and shader.abs(tap.z - center.z) <= 0.05 * center.z:
                    weight = shader.exp(-0.75 * shader.float(x * x + y * y))
                    total += weight
                    mean += tap.x * weight
                    square += tap.y * weight
        mean /= total
        deviation = shader.sqrt(shader.max(0.0, square / total - mean * mean))
        current = center.x
        if not self.history.valid:
            return shader.vec4(current, center.z, 0.0, 0.0), shader.vec4(current)

        coverage_mask = shader.uint(15)
        if self.use_reprojection:
            reprojection = shader.load(self.reprojection, pixel, 0)
            coverage_mask = reprojection.y & shader.uint(15)
            previous_uv = (shader.vec2(pixel) + 0.5) / shader.vec2(size)
            previous_uv = previous_uv + diffuse_previous_uv_delta(reprojection.x) - shader._view_jitter_delta_uv()
        else:
            previous_uv = ctx.uv - shader.load(self.motion, pixel, 0).xy
        if (coverage_mask == 0 or shader.any(previous_uv < shader.vec2(0.0))
                or shader.any(previous_uv >= shader.vec2(1.0))):
            return shader.vec4(current, center.z, 0.0, 0.0), shader.vec4(current)
        if coverage_mask == 15:
            previous = shader.sample_level(self.history, previous_uv, 0.0).x
        else:
            position = previous_uv * shader.vec2(size) - 0.5
            origin = shader.ivec2(shader.floor(position))
            fraction = shader.frac(position)
            weighted = 0.0
            coverage = 0.0
            for i in range(4):
                if (coverage_mask & (shader.uint(1) << i)) == 0:
                    continue
                offset = shader.ivec2(i & 1, i >> 1)
                weights = 1.0 - shader.abs(fraction - shader.vec2(offset))
                area = weights.x * weights.y
                weighted += shader.load(self.history, origin + offset, 0).x * area
                coverage += area
            previous = weighted / coverage if coverage > 0.0 else current
        bound = 1.5 * deviation + 0.02
        filtered = shader.mix(shader.clamp(previous, mean - bound, mean + bound), current, 0.125)
        return shader.vec4(filtered, center.z, 0.0, 0.0), shader.vec4(filtered)
