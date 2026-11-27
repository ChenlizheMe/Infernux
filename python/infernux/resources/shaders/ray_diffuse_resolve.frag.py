import infernux.shader as shader
from infernux.shader.lib.camera import linear_eye_depth, world_position
from infernux.shader.lib.ray_moments import sh_diffuse_irradiance
from infernux.shader.lib.ray_sh_filter import sh_depth_falloff, sh_guide_phase
from infernux.shader.lib.ray_surface_depth import diffuse_previous_uv_delta
from infernux.shader.lib.surface import decode_octahedral_normal


class RayDiffuseResolve(shader.fullscreen):
    shader_id = "infernux/internal/ray_diffuse_resolve"
    hidden = True
    red_sh = shader.input("red_sh", shader.Color2D)
    green_sh = shader.input("green_sh", shader.Color2D)
    blue_sh = shader.input("blue_sh", shader.Color2D)
    state = shader.input("state", shader.Color2D)
    primary = shader.input("primary", shader.UInt2D)
    frame = shader.input("frame", shader.Color2D)
    reprojection = shader.input("reprojection", shader.UInt2D)
    previous_primary = shader.input("previous_primary", shader.UInt2D)
    previous_resolved = shader.input("previous_resolved", shader.History2D)
    divisor = shader.parameter.int(default=2)
    mobile_fast = shader.parameter.bool(default=False)

    def confidence(self, cell: shader.ivec2) -> float:
        # Downweight newly seeded half-resolution cells when reconstructing
        # alongside a settled estimate. The history length is independent.
        return shader.saturate(shader.load(self.state, cell, 0).x / 16.0)

    def stabilize_edge(self, irradiance: shader.vec3, support: float, normal: shader.vec3,
                       pixel: shader.ivec2, extent: shader.ivec2) -> shader.vec4:
        # Thin faces can gain or lose every matching SH donor as the guide
        # cycles through the four raster phases. Keep the last resolved
        # light only where the full-resolution surface is still visible.
        if support >= 2.5 or not self.previous_resolved.valid:
            return shader.vec4(irradiance, 1.0)
        reprojection = shader.load(self.reprojection, pixel, 0)
        mask = reprojection.y & shader.uint(15)
        delta = diffuse_previous_uv_delta(reprojection.x)
        speed = shader.length(delta * shader.vec2(extent))
        sparse = 1.0 - shader.smoothstep(0.0, 0.35, support)
        if mask == 0 or (speed >= 1.25 and sparse <= 0.0):
            return shader.vec4(irradiance, 1.0)
        uv = (shader.vec2(pixel) + 0.5) / shader.vec2(extent)
        previous_uv = uv + delta - shader._view_jitter_delta_uv()
        raster = previous_uv * shader.vec2(extent) - 0.5
        base = shader.ivec2(shader.floor(raster))
        fraction = shader.frac(raster)
        history = shader.vec4(0.0)
        for tap in range(4):
            if (mask & (shader.uint(1) << tap)) == 0:
                continue
            offset = shader.ivec2(tap & 1, tap >> 1)
            at = base + offset
            # The same mesh ID can cover both faces of a corner.
            donor = shader.load(self.previous_primary, at, 0)
            other_normal = decode_octahedral_normal(shader.unpack_half_2x16(donor.z))
            if shader.dot(normal, other_normal) <= 0.8:
                continue
            area = 1.0 - shader.abs(fraction - shader.vec2(offset))
            history += area.x * area.y * shader.load(self.previous_resolved, at, 0)
        if history.a <= 1.0e-5:
            return shader.vec4(irradiance, 1.0)
        stationary = 1.0 - shader.smoothstep(0.15, 1.25, speed)
        trust = 0.94 * (1.0 - shader.smoothstep(0.35, 2.5, support))
        # On a thin surface, an under-supported current estimate can jump as
        # the camera moves. Use history in proportion to matching coverage.
        moving = 0.65 * sparse * shader.saturate(4.0 * history.a)
        return shader.vec4(shader.mix(irradiance, history.rgb / history.a,
                                      trust * shader.max(stationary, moving)), 1.0)

    def main(self, ctx: shader.fragment_input) -> shader.vec4:
        pixel = shader.ivec2(ctx.position.xy)
        full = shader.ivec2(shader.dimensions(self.primary, 0))
        extent = shader.ivec2(shader.dimensions(self.red_sh, 0))
        receiver = shader.load(self.primary, pixel, 0)
        if receiver.x == 0:
            return shader.vec4(0.0)
        depth = shader.as_float(receiver.y)
        shading = decode_octahedral_normal(shader.load(self.frame, pixel, 0).xy)
        cell = shader.min(shader.ivec2(shader.uvec2(pixel) // shader.uint(self.divisor)), extent - 1)
        phase = sh_guide_phase(shader._view_sample_index())
        inverse_depth = 1.0 / shader.max(depth, 1.0e-8)
        camera = shader.camera()
        normal = decode_octahedral_normal(shader.unpack_half_2x16(receiver.z))
        position = world_position(ctx.uv, depth, camera)
        plane = shader.transpose(camera.inverse_view_projection_matrix) @ shader.vec4(normal, -shader.dot(normal, position))
        tolerance = 0.001 + 0.002 * linear_eye_depth(depth, camera)
        orthographic = shader.abs(camera.projection_matrix[3][3]) > 0.5
        size_to_clip = shader.vec2(2.0, -2.0) / shader.vec2(full)
        subpixel = (shader.vec2(pixel - cell * self.divisor) + 0.5) / shader.float(self.divisor)
        red = shader.vec4(0.0)
        green = shader.vec4(0.0)
        blue = shader.vec4(0.0)
        total = 0.0
        grid_pos = (shader.vec2(pixel) + 0.5) / shader.float(self.divisor)
        bilinear_base = shader.ivec2(shader.floor(grid_pos - 0.5))
        for tap in range(9):
            if self.mobile_fast and tap >= 4:
                break
            at = bilinear_base + shader.ivec2(tap & 1, tap >> 1) if self.mobile_fast else cell + shader.ivec2(tap % 3 - 1, int(tap / 3) - 1)
            if shader.any(at < shader.ivec2(0)) or shader.any(at >= extent):
                continue
            # The 2× and 4× coefficient grids map to the even raster positions
            # before adding the phase, including at odd viewport sizes.
            site = shader.min(at * self.divisor + phase, full - 1)
            donor = shader.load(self.primary, site, 0)
            if donor.x == 0:
                continue
            other_depth = shader.as_float(donor.y)
            delta = shader.vec2(site - pixel) * size_to_clip
            plane_error = shader.abs(shader.dot(plane.xy, delta) + plane.z * (other_depth - depth))
            # The projected plane residual is the world-space distance divided by clip W.
            inverse_w = 1.0 if orthographic else camera.depth_params.z * other_depth + camera.depth_params.w
            plane_weight = shader.saturate(1.3333333 - plane_error / (3.0 * tolerance * inverse_w))
            if plane_weight <= 0.0:
                continue
            # Filter around the coefficient cell centers. The raster phase can
            # validate a donor, but does not move the reconstruction footprint.
            radius = shader.vec2(at) + 0.5 - grid_pos if self.mobile_fast else shader.vec2(at - cell) + 0.5 - subpixel
            relative_depth = shader.abs(1.0 - other_depth * inverse_depth)
            # Near a crease the other face also lies close to this plane. Its estimate only
            # holds the hemisphere of that face and reads dark when turned to this normal.
            alignment = shader.saturate(shader.dot(normal, decode_octahedral_normal(shader.unpack_half_2x16(donor.z))))
            alignment *= alignment
            alignment *= alignment
            weight = plane_weight * alignment * alignment * shader.exp2(
                -sh_depth_falloff(relative_depth, 1.0) - shader.dot(radius, radius))
            weight *= self.confidence(at)
            if weight <= 0.0:
                continue
            red += weight * shader.load(self.red_sh, at, 0)
            green += weight * shader.load(self.green_sh, at, 0)
            blue += weight * shader.load(self.blue_sh, at, 0)
            total += weight
        if total >= 1.0e-3:
            norm = 1.0 / total
            irradiance = sh_diffuse_irradiance(red * norm, green * norm, blue * norm, shading)
            if self.mobile_fast:
                return shader.vec4(irradiance, 1.0)
            return self.stabilize_edge(irradiance, total, normal, pixel, full)
        # Thin strips and bevels have no coplanar estimate. Borrow the nearest depth in a
        # wider ring, each evaluated halfway toward the normal it was gathered for.
        irradiance = shader.vec3(0.0)
        total = 0.0
        for tap in range(25):
            if self.mobile_fast and tap >= 5:
                break
            offset = (shader.ivec2(0, 0) if tap == 0 else
                      shader.ivec2(-1, 0) if tap == 1 else
                      shader.ivec2(1, 0) if tap == 2 else
                      shader.ivec2(0, -1) if tap == 3 else
                      shader.ivec2(0, 1)) if self.mobile_fast else shader.ivec2(tap % 5 - 2, int(tap / 5) - 2)
            at = cell + offset
            if shader.any(at < shader.ivec2(0)) or shader.any(at >= extent):
                continue
            donor = shader.load(self.primary, shader.min(at * self.divisor + phase, full - 1), 0)
            if donor.x == 0:
                continue
            relative_depth = shader.abs(1.0 - shader.as_float(donor.y) * inverse_depth)
            weight = (shader.exp2(-sh_depth_falloff(relative_depth, 1.0)) + 1.0e-6) * self.confidence(at)
            toward = shading + decode_octahedral_normal(shader.unpack_half_2x16(donor.z))
            toward = shading if shader.dot(toward, toward) < 1.0e-4 else shader.normalize(toward)
            irradiance += weight * sh_diffuse_irradiance(shader.load(self.red_sh, at, 0), shader.load(self.green_sh, at, 0),
                                                         shader.load(self.blue_sh, at, 0), toward)
            total += weight
        if total <= 0.0:
            # Never fall back to unoccluded ambient light: keep the cell's own estimate.
            irradiance = sh_diffuse_irradiance(shader.load(self.red_sh, cell, 0), shader.load(self.green_sh, cell, 0),
                                                shader.load(self.blue_sh, cell, 0), shading)
        else:
            irradiance /= total
        if self.mobile_fast:
            return shader.vec4(irradiance, 1.0)
        return self.stabilize_edge(irradiance, 0.0, normal, pixel, full)
