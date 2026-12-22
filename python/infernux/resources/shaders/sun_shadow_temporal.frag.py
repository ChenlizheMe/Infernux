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
        current = center.x
        # Local depth contacts should follow this frame's geometry and must not enter shadow history.
        contact_visibility = 2.0 - center.w
        if not self.history.valid:
            return shader.vec4(current * contact_visibility, center.z, 0.0, 0.0), shader.vec4(current, center.z, 1.0, 1.0)

        size = shader.ivec2(shader.dimensions(self.raw, 0))
        coverage_mask = shader.uint(15)
        expected_view_z = center.z
        jitter_delta = shader._view_jitter_delta_uv()
        if self.use_reprojection:
            reproj = shader.load(self.reprojection, pixel, 0)
            coverage_mask = reproj.y & shader.uint(15)
            uv_delta = diffuse_previous_uv_delta(reproj.x)
            previous_uv = (shader.vec2(pixel) + 0.5) / shader.vec2(size) + uv_delta - jitter_delta
            prev_eye = ray_previous_eye_depth(reproj.y)
            if prev_eye > 1.0e-5:
                expected_view_z = prev_eye
        else:
            uv_delta = -shader.load(self.motion, pixel, 0).xy
            previous_uv = ctx.uv + uv_delta - jitter_delta
        if (coverage_mask == 0 or shader.any(previous_uv < shader.vec2(0.0))
                or shader.any(previous_uv >= shader.vec2(1.0))):
            return shader.vec4(current * contact_visibility, center.z, 0.0, 0.0), shader.vec4(current, center.z, 1.0, 1.0)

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
            return shader.vec4(current * contact_visibility, center.z, 0.0, 0.0), shader.vec4(current, center.z, 1.0, 1.0)

        inverse_coverage = 1.0 / coverage
        previous = weighted_vis * inverse_coverage
        prev_age = weighted_age * inverse_coverage
        pixel_speed = shader.length(uv_delta * shader.vec2(size))
        max_age = shader.mix(36.0, 8.0, shader.smoothstep(0.25, 2.0, pixel_speed))
        age = shader.min(prev_age + 1.0, max_age)
        total = 1.0
        mean = current
        square = center.y
        for y in range(-1, 2):
            for x in range(-1, 2):
                distance_squared = x * x + y * y
                if distance_squared == 0 or (self.mobile_fast and distance_squared == 2):
                    continue
                tap = shader.load(self.raw, shader.clamp(pixel + shader.ivec2(x, y), shader.ivec2(0), size - 1), 0)
                if tap.w > 0.0 and shader.abs(tap.z - center.z) <= 0.05 * center.z:
                    weight = 0.47236655 if distance_squared == 1 else 0.22313016
                    total += weight
                    mean += tap.x * weight
                    square += tap.y * weight
        inverse_total = 1.0 / total
        mean *= inverse_total
        deviation = shader.sqrt(shader.max(0.0, square * inverse_total - mean * mean))
        maturity = shader.saturate((age - 2.0) / 16.0) * (1.0 - shader.smoothstep(0.25, 1.5, pixel_speed))
        bound = shader.mix(1.5, 2.75, maturity) * deviation + shader.mix(0.02, 0.06, maturity)
        clamped = shader.clamp(previous, mean - bound, mean + bound)
        # A caster can move across a stationary receiver. A coherent neighborhood
        # outside the history interval is evidence of a changed shadow there too.
        if shader.abs(clamped - previous) > 0.05 and (pixel_speed > 0.35 or deviation < 0.10):
            age = shader.min(age, 4.0)
        blend = 1.0 / age
        filtered = shader.mix(clamped, current, blend)
        return shader.vec4(filtered * contact_visibility, center.z, 0.0, 0.0), shader.vec4(filtered, center.z, age, 1.0)
