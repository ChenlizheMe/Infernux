import infernux.shader as shader
from infernux.shader.lib.camera import world_position
from infernux.shader.lib.probe_volume import probe_grid, probe_irradiance
from infernux.shader.lib.ray_sh_filter import (
    sh_clip_history, sh_guide_normal, sh_guide_phase, sh_guide_pixel, sh_history_error_limit, sh_history_mismatch,
    sh_lag_rate,
)
from infernux.shader.lib.ray_surface_depth import diffuse_previous_uv_delta, previous_device_depth
from infernux.shader.lib.surface import decode_octahedral_normal


class RayDiffuseHistory(shader.fullscreen):
    shader_id = "infernux/internal/ray_diffuse_history"
    hidden = True
    fresh_red = shader.input("fresh_red", shader.Color2D)
    fresh_green = shader.input("fresh_green", shader.Color2D)
    fresh_blue = shader.input("fresh_blue", shader.Color2D)
    old_red = shader.input("old_red", shader.Color2D)
    old_green = shader.input("old_green", shader.Color2D)
    old_blue = shader.input("old_blue", shader.Color2D)
    old_state = shader.input("old_state", shader.History2D)
    # Lag estimate of the DC coefficients, and the coefficients the old ones replaced.
    old_lag = shader.input("old_lag", shader.Color2D)
    old_previous = shader.input("old_previous", shader.Color2D)
    primary = shader.input("primary", shader.UInt2D)
    guide = shader.input("guide", shader.UInt2D)
    reprojection = shader.input("reprojection", shader.UInt2D)
    probe_meta = shader.input("probe_meta", shader.Color2D)
    probe_shift = shader.input("probe_shift", shader.Color2D)
    probe_irradiance = shader.input("probe_irradiance", shader.Color2D)
    probe_depth = shader.input("probe_depth", shader.Color2D)
    probe_cell_size = shader.parameter.float(default=1.0)
    probe_size = shader.parameter.vec4(default=(24.0, 12.0, 24.0, 1.0))
    # Frames of history the probe prior stands for.
    probe_weight = shader.parameter.float(default=3.0)
    max_age = shader.parameter.float(default=48.0)
    sh_divisor = shader.parameter.int(default=2)

    def probe_prior(self, source: shader.ivec2, full: shader.ivec2, depth: float) -> shader.vec4:
        camera = shader.camera()
        position = world_position((shader.vec2(source) + 0.5) / shader.vec2(full), depth, camera)
        view_normal = sh_guide_normal(shader.load(self.guide, source >> 1, 0).y)
        normal = (shader.transpose(camera.view_matrix) @ shader.vec4(view_normal, 0.0)).xyz
        return probe_irradiance(self.probe_meta, self.probe_shift, self.probe_irradiance, self.probe_depth,
                                 probe_grid(self.probe_cell_size, self.probe_size), self.probe_size, position, normal)

    def main(self, ctx: shader.fragment_input) -> tuple[shader.vec4, shader.vec4, shader.vec4, shader.vec4,
                                                         shader.vec4, shader.vec4]:
        cell = shader.ivec2(ctx.position.xy)
        extent = shader.ivec2(shader.dimensions(self.old_state, 0))
        guide_extent = shader.ivec2(shader.dimensions(self.guide, 0))
        full = shader.ivec2(shader.dimensions(self.primary, 0))
        phase = sh_guide_phase(shader._view_sample_index())
        source = sh_guide_pixel(cell, full, phase) if self.sh_divisor == 2 else shader.min(cell * self.sh_divisor + phase, full - 1)
        surface = shader.load(self.primary, source, 0)
        if surface.x == 0:
            zero = shader.vec4(0.0)
            return (zero, zero, zero, zero, zero, zero)

        guide_cell = shader.min(cell * shader.max(self.sh_divisor >> 1, 1), guide_extent - 1)
        depth = shader.as_float(shader.load(self.guide, guide_cell, 0).x)
        # The world normal this cell's coefficients belong to. A cell on a crease
        # alternates between both faces with the raster phase.
        encoded = shader.unpack_half_2x16(surface.z)
        normal_here = decode_octahedral_normal(encoded)
        r = shader.load(self.fresh_red, cell, 0)
        has_current = r.x >= 0.0
        r.x = shader.max(0.0, r.x)
        g = shader.load(self.fresh_green, cell, 0)
        b = shader.load(self.fresh_blue, cell, 0)
        reproj = shader.load(self.reprojection, source, 0)
        mask = reproj.y & shader.uint(15)
        can_reproject = self.old_state.valid and mask != 0
        uv_delta = diffuse_previous_uv_delta(reproj.x)
        previous = (shader.vec2(cell) + 0.5) / shader.vec2(extent) + uv_delta
        if can_reproject and mask != 15:
            raster_delta = uv_delta - shader._view_jitter_delta_uv()
            footprint = shader.frac(shader.vec2(source) + raster_delta * shader.vec2(full))
            correction = shader.vec2(0.0)
            total = 0.0
            for i in range(4):
                if (mask & (shader.uint(1) << i)) == 0:
                    continue
                offset = shader.vec2(i & 1, i >> 1) - footprint
                area = 1.0 - shader.abs(offset)
                weight = area.x * area.y
                correction += offset * weight
                total += weight
            if total > 1.0e-5:
                previous += correction / (total * shader.vec2(full))

        expected_depth = previous_device_depth(reproj.y, depth, shader.camera()) if can_reproject else depth
        at = shader.clamp(shader.ivec2(previous * shader.vec2(extent)), shader.ivec2(0), extent - 1)
        reprojected = at
        old = shader.load(self.old_state, at, 0) if can_reproject else shader.vec4(0.0)
        error = sh_history_mismatch(old, expected_depth, normal_here)
        if can_reproject and error > 0.03:
            for i in range(9):
                if i == 4:
                    continue
                neighbor = reprojected + shader.ivec2(i % 3 - 1, int(i / 3) - 1)
                if shader.any(neighbor < shader.ivec2(0)) or shader.any(neighbor >= extent):
                    continue
                nearby = shader.load(self.old_state, neighbor, 0)
                delta = sh_history_mismatch(nearby, expected_depth, normal_here)
                if delta < error:
                    at = neighbor
                    old = nearby
                    error = delta
                    previous = (shader.vec2(at) + 0.5) / shader.vec2(extent)
        limit = sh_history_error_limit()
        use_history = error <= limit
        old_r = shader.vec4(0.0)
        old_g = shader.vec4(0.0)
        old_b = shader.vec4(0.0)
        total = 0.0
        if use_history:
            # Bilinear history, restricted to texels of the same surface: across a crease the
            # neighbors hold the other face's hemisphere.
            texel = shader.clamp(previous, 0.5 / shader.vec2(extent), 1.0 - 0.5 / shader.vec2(extent)) * shader.vec2(extent) - 0.5
            corner = shader.ivec2(shader.floor(texel))
            fraction = texel - shader.vec2(corner)
            for i in range(4):
                tap = shader.min(corner + shader.ivec2(i & 1, i >> 1), extent - 1)
                area = shader.lerp(1.0 - fraction, fraction, shader.vec2(shader.float(i & 1), shader.float(i >> 1)))
                mismatch = sh_history_mismatch(shader.load(self.old_state, tap, 0), expected_depth, normal_here)
                if mismatch > limit:
                    continue
                weight = area.x * area.y * shader.exp2(-40.0 * mismatch)
                old_r += weight * shader.load(self.old_red, tap, 0)
                old_g += weight * shader.load(self.old_green, tap, 0)
                old_b += weight * shader.load(self.old_blue, tap, 0)
                total += weight
        if not use_history or total <= 1.0e-4:
            prior = self.probe_prior(source, full, depth)
            age = 1.0 if has_current else 0.0
            if prior.a > 0.5:
                weight = self.probe_weight
                # A DC-only lobe evaluates to the probe irradiance for every normal.
                dc = prior.rgb * (3.1415926536 / 0.8862269255)
                norm = 1.0 / (weight + age)
                r = (shader.vec4(dc.r, 0.0, 0.0, 0.0) * weight + r * age) * norm
                g = (shader.vec4(dc.g, 0.0, 0.0, 0.0) * weight + g * age) * norm
                b = (shader.vec4(dc.b, 0.0, 0.0, 0.0) * weight + b * age) * norm
                age += weight
            zero = shader.vec4(0.0)
            return (sh_clip_history(r), sh_clip_history(g), sh_clip_history(b), shader.vec4(age, depth, encoded),
                    zero, zero)
        old_r /= total
        old_g /= total
        old_b /= total
        age = shader.max(1.0, shader.min(self.max_age, old.x + (1.0 if has_current else 0.0)))
        blend = 1.0 / age if has_current else 0.0
        # Last frame's change of the stored coefficients, from two stored values at the
        # reprojected texel itself (neither interpolated nor searched): a still surface
        # changes by exactly zero on average.
        stored = shader.vec3(shader.load(self.old_red, reprojected, 0).x, shader.load(self.old_green, reprojected, 0).x,
                             shader.load(self.old_blue, reprojected, 0).x)
        before = shader.load(self.old_previous, reprojected, 0)
        lag = shader.vec3(0.0)
        # Extrapolate only along stationary, coherent correspondence so camera motion
        # cannot amplify reprojection deltas by (age - 1).
        pixel_speed = shader.length(uv_delta * shader.vec2(full))
        coherent = shader.all(at == reprojected) and error <= 0.03 and pixel_speed < 1.0
        if coherent and before.a > 0.0 and age >= 8.0:
            lag = shader.lerp(shader.load(self.old_lag, reprojected, 0).rgb,
                              shader.min(age - 1.0, 6.0) * (stored - before.rgb), sh_lag_rate())
        r = shader.lerp(old_r, r, blend)
        g = shader.lerp(old_g, g, blend)
        b = shader.lerp(old_b, b, blend)
        return (sh_clip_history(r), sh_clip_history(g), sh_clip_history(b), shader.vec4(age, depth, encoded),
                shader.vec4(lag, 0.0), shader.vec4(stored, 1.0 if coherent else 0.0))
