import infernux.shader as shader
from infernux.shader.lib.ray_surface_depth import diffuse_previous_uv_delta, ray_previous_eye_depth


class SunShadowTemporal(shader.fullscreen):
    """Accumulate Sun PCSS visibility with receiver-depth validation and adaptive sample age."""

    shader_id = "infernux/internal/sun_shadow_temporal"
    hidden = True
    raw = shader.input("raw", shader.Color2D)
    history = shader.input("history", shader.History2D)
    reprojection = shader.input("reprojection", shader.UInt2D)
    motion = shader.input("motion", shader.Color2D)
    use_reprojection = shader.parameter.bool(default=False)
    mobile_fast = shader.parameter.bool(default=False)

    def main(self, ctx: shader.fragment_input) -> tuple[shader.vec4, shader.vec4]:
        pixel = shader.ivec2(ctx.position.xy)
        center = shader.load(self.raw, pixel, 0)
        if center.w <= 0.0:
            return shader.vec4(center.x, center.z, 0.0, 0.0), shader.vec4(center.x, center.z, 0.0, 0.0)
        size = shader.ivec2(shader.dimensions(self.raw, 0))
        # Every tap of the neighbouring receivers on this surface describes the visibility distribution.
        total = 0.0
        mean = 0.0
        square = 0.0
        for y in range(-1, 2):
            for x in range(-1, 2):
                if self.mobile_fast and x != 0 and y != 0:
                    continue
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
            return shader.vec4(current, center.z, 0.0, 0.0), shader.vec4(current, center.z, 1.0, 1.0)

        coverage_mask = shader.uint(15)
        expected_view_z = center.z
        if self.use_reprojection:
            reproj = shader.load(self.reprojection, pixel, 0)
            coverage_mask = reproj.y & shader.uint(15)
            uv_delta = diffuse_previous_uv_delta(reproj.x)
            previous_uv = (shader.vec2(pixel) + 0.5) / shader.vec2(size) + uv_delta - shader._view_jitter_delta_uv()
            prev_eye = ray_previous_eye_depth(reproj.y)
            if prev_eye > 1.0e-5:
                expected_view_z = prev_eye
        else:
            uv_delta = -shader.load(self.motion, pixel, 0).xy
            previous_uv = ctx.uv + uv_delta
        if (coverage_mask == 0 or shader.any(previous_uv < shader.vec2(0.0))
                or shader.any(previous_uv >= shader.vec2(1.0))):
            return shader.vec4(current, center.z, 0.0, 0.0), shader.vec4(current, center.z, 1.0, 1.0)

        position = previous_uv * shader.vec2(size) - 0.5
        origin = shader.ivec2(shader.floor(position))
        fraction = shader.frac(position)
        depth_limit = 0.05 * expected_view_z + 0.02
        weighted_vis = 0.0
        weighted_age = 0.0
        coverage = 0.0
        for i in range(4):
            if (coverage_mask & (shader.uint(1) << i)) == 0:
                continue
            offset = shader.ivec2(i & 1, i >> 1)
            tap_pos = shader.clamp(origin + offset, shader.ivec2(0), size - 1)
            hist = shader.load(self.history, tap_pos, 0)
            if hist.z <= 0.0 or shader.abs(hist.y - expected_view_z) > depth_limit:
                continue
            weights = 1.0 - shader.abs(fraction - shader.vec2(offset))
            area = weights.x * weights.y
            weighted_vis += hist.x * area
            weighted_age += hist.z * area
            coverage += area
        if coverage <= 1.0e-4:
            return shader.vec4(current, center.z, 0.0, 0.0), shader.vec4(current, center.z, 1.0, 1.0)

        previous = weighted_vis / coverage
        prev_age = weighted_age / coverage
        pixel_speed = shader.length(uv_delta * shader.vec2(size))
        max_age = shader.mix(24.0, 8.0, shader.smoothstep(0.25, 2.0, pixel_speed))
        age = shader.min(prev_age + 1.0, max_age)
        maturity = shader.saturate((age - 2.0) / 16.0) * (1.0 - shader.smoothstep(0.25, 1.5, pixel_speed))
        bound = shader.mix(1.5, 2.75, maturity) * deviation + shader.mix(0.02, 0.06, maturity)
        clamped = shader.clamp(previous, mean - bound, mean + bound)
        if shader.abs(clamped - previous) > 0.05:
            age = shader.min(age, 4.0)
        blend = shader.max(1.0 / age, 1.0 / 24.0)
        filtered = shader.mix(clamped, current, blend)
        return shader.vec4(filtered, center.z, 0.0, 0.0), shader.vec4(filtered, center.z, age, 1.0)
