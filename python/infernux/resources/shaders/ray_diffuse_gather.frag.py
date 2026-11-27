import infernux.shader as shader
from infernux.shader.lib.ray_signal import unpack_ray_signal
from infernux.shader.lib.ray_sh_filter import (
    sh_bilateral, sh_blue_noise, sh_facing, sh_guide_normal, sh_guide_phase, sh_guide_pixel,
    sh_history_error_limit, sh_history_mismatch, sh_trace_pixel,
)
from infernux.shader.lib.ray_moments import sample_direction, sh_coefficients
from infernux.shader.lib.ray_surface_depth import diffuse_previous_uv_delta, previous_device_depth
from infernux.shader.lib.surface import decode_octahedral_normal


class RayDiffuseGather(shader.fullscreen):
    shader_id = "infernux/internal/ray_diffuse_gather"
    hidden = True
    observations = shader.input("observations", shader.UInt2D)
    primary = shader.input("primary", shader.UInt2D)
    guide = shader.input("guide", shader.UInt2D)
    ambient_visibility = shader.input("ambient_visibility", shader.Color2D)
    blue_noise = shader.input("blue_noise", shader.Color2D)
    old_state = shader.input("old_state", shader.History2D)
    reprojection = shader.input("reprojection", shader.UInt2D)
    use_visibility = shader.parameter.bool(default=False)
    trace_divisor = shader.parameter.int(default=4)
    sh_divisor = shader.parameter.int(default=2)
    mobile_fast = shader.parameter.bool(default=False)

    def main(self, ctx: shader.fragment_input) -> tuple[shader.vec4, shader.vec4, shader.vec4]:
        cell = shader.ivec2(ctx.position.xy)
        observed = shader.ivec2(shader.dimensions(self.observations, 0))
        full = shader.ivec2(shader.dimensions(self.primary, 0))
        guide_extent = shader.ivec2(shader.dimensions(self.guide, 0))
        extent = shader.ivec2(shader.dimensions(self.old_state, 0))
        index = shader._view_sample_index()
        phase = sh_guide_phase(index)
        source = sh_guide_pixel(cell, full, phase) if self.sh_divisor == 2 else shader.min(cell * self.sh_divisor + phase, full - 1)
        guide_cell = shader.min(cell * shader.max(self.sh_divisor >> 1, 1), guide_extent - 1)
        geometry = shader.load(self.guide, guide_cell, 0)
        depth = shader.as_float(geometry.x)
        if depth <= 0.0:
            return (shader.vec4(0.0), shader.vec4(0.0), shader.vec4(0.0))
        view_normal = sh_guide_normal(geometry.y)
        camera = shader.camera()
        n = (shader.transpose(camera.view_matrix) @ shader.vec4(view_normal, 0.0)).xyz
        trace_scale = shader.vec2(observed) / shader.vec2(full)
        anchor = (shader.vec2(cell) + 0.5) * shader.vec2(observed) / shader.vec2(extent)
        footprint = shader.max(32.0 * trace_scale, shader.vec2(2.5))
        facing = sh_facing(view_normal)
        r = shader.vec4(0.0)
        g = shader.vec4(0.0)
        b = shader.vec4(0.0)
        total = 0.0
        visibility = shader.load(self.ambient_visibility, source, 0).x if self.use_visibility else 0.0
        rotation = sh_blue_noise(self.blue_noise, cell + 13, index + shader.uint(71))
        # Cells without a mature history (disocclusion, screen entry) gather more of the
        # neighboring candidates; each trace cell carries one ray of the same footprint.
        age = 0.0
        reproj = shader.load(self.reprojection, source, 0)
        if self.old_state.valid and (reproj.y & shader.uint(15)) != 0:
            previous = (shader.vec2(cell) + 0.5) / shader.vec2(extent) + diffuse_previous_uv_delta(reproj.x)
            at_previous = shader.clamp(shader.ivec2(previous * shader.vec2(extent)), shader.ivec2(0), extent - 1)
            old = shader.load(self.old_state, at_previous, 0)
            primary = shader.load(self.primary, source, 0)
            normal_here = decode_octahedral_normal(shader.unpack_half_2x16(primary.z))
            expected_depth = previous_device_depth(reproj.y, depth, camera)
            if primary.x != 0 and sh_history_mismatch(old, expected_depth, normal_here) <= sh_history_error_limit():
                age = old.x
        taps = 6.0 if self.mobile_fast else 8.0
        if age < 4.0:
            taps = 16.0 if self.mobile_fast else 32.0
        elif age < 16.0:
            taps = 10.0 if self.mobile_fast else 16.0
        for i in range(32):
            if shader.float(i) >= taps:
                break
            radius = shader.sqrt((shader.float(i) + rotation.y) / taps)
            angle = rotation.x * 6.283185307 + shader.float(i) * 2.39996323
            point = anchor + footprint * radius * shader.vec2(shader.cos(angle), shader.sin(angle))
            if shader.any(point < shader.vec2(0.0)) or shader.any(point >= shader.vec2(observed)):
                continue
            at = shader.ivec2(point)
            site = sh_trace_pixel(at, self.trace_divisor, full, index)
            other = shader.load(self.guide, site >> 1, 0)
            other_depth = shader.as_float(other.x)
            body_packet = shader.load(self.observations, at, 0)
            body = unpack_ray_signal(body_packet)
            if body.a <= 0.0:
                continue
            neighbor_visibility = shader.load(self.ambient_visibility, site, 0).x if self.use_visibility else 0.0
            w = sh_bilateral(depth, other_depth, facing, visibility, neighbor_visibility)
            # A neighbor facing elsewhere sampled another hemisphere; the part kept below
            # would overweight the directions both hemispheres share.
            alignment = shader.max(shader.dot(view_normal, sh_guide_normal(other.y)), 0.0)
            alignment *= alignment
            alignment *= alignment
            w *= alignment * alignment
            axis = sample_direction(body_packet)
            cosine = shader.dot(n, axis)
            if cosine <= 0.0:
                continue
            basis = shader.vec4(1.0, axis) * w
            r += body.r * basis
            g += body.g * basis
            b += body.b * basis
            total += w
        # Below this support the only candidates are strong bilateral rejects.
        # A missing estimate carries a negative DC term. A valid blocked ray
        # still contributes weight and can produce zero irradiance.
        if total < 0.02:
            return (shader.vec4(-1.0, 0.0, 0.0, 0.0), shader.vec4(0.0), shader.vec4(0.0))
        norm = 1.0 / total
        return (sh_coefficients(r * norm), sh_coefficients(g * norm), sh_coefficients(b * norm))
