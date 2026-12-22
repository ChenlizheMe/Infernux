import infernux.shader as shader
from infernux.shader.lib.ambient_visibility import adjust_diffuse_lighting, ambient_occlusion_factor
from infernux.shader.lib.deferred_surface import decode_deferred_surface, deferred_shading_context
from infernux.shader.lib.ray_moments import sh_diffuse_irradiance
from infernux.shader.lib.ray_sh_filter import sh_history_mismatch


class DeferredLinearLightingMobile(shader.fullscreen):
    """Fused quarter-resolution SH irradiance reconstruction and deferred PBR shading for mobile."""

    shader_id = "infernux/internal/deferred_linear_lighting_mobile"
    hidden = True
    albedo_tex = shader.input("gbuffer_albedo", shader.Color2D)
    normal_tex = shader.input("gbuffer_normal", shader.Color2D)
    emission_tex = shader.input("gbuffer_emission", shader.Color2D)
    surface_tex = shader.input("gbuffer_surface", shader.UInt2D)
    depth_tex = shader.input("depth", shader.Depth2D)
    surface_records = shader.input("surface_records", shader.Buffer[shader.uvec4])
    red_sh = shader.input("red_sh", shader.Color2D)
    green_sh = shader.input("green_sh", shader.Color2D)
    blue_sh = shader.input("blue_sh", shader.Color2D)
    sh_state = shader.input("sh_state", shader.Color2D)
    ambient_visibility = shader.input("ambient_visibility", shader.Color2D)
    diffuse_intensity = shader.parameter.float(default=1.0)
    diffuse_saturation = shader.parameter.float(default=1.0)
    ssao_strength = shader.parameter.float(default=0.0)
    ssao_contrast = shader.parameter.float(default=1.0)
    ssao_min_visibility = shader.parameter.float(default=0.4)
    ssao_contact_offset = shader.parameter.float(default=0.1)

    def main(self, ctx: shader.fragment_input) -> shader.vec4:
        pixel = shader.ivec2(ctx.position.xy)
        depth = shader.load(self.depth_tex, pixel, 0)
        packed = shader.load(self.surface_tex, pixel, 0)
        metadata = self.surface_records[packed.x * 3]
        if depth <= 0.0 or packed.x == 0 or metadata.y == 0:
            return shader.vec4(0.0)
        frame = shader.load(self.normal_tex, pixel, 0)
        surface = decode_deferred_surface(shader.load(self.albedo_tex, pixel, 0), frame,
                                          shader.load(self.emission_tex, pixel, 0), packed.y)
        shading = deferred_shading_context(ctx.uv, ctx.position.xy, depth, surface.normal_ws, metadata)
        extent = shader.ivec2(shader.dimensions(self.sh_state, 0))
        last = extent - shader.ivec2(1)
        inv_extent = 1.0 / shader.vec2(extent)
        clamped_uv = shader.clamp(ctx.uv, 0.5 * inv_extent, 1.0 - 0.5 * inv_extent)
        texel = clamped_uv * shader.vec2(extent) - 0.5
        base = shader.ivec2(shader.floor(texel))
        fraction = texel - shader.vec2(base)
        p0 = shader.clamp(base, shader.ivec2(0), last)
        p1 = shader.clamp(base + shader.ivec2(1, 0), shader.ivec2(0), last)
        p2 = shader.clamp(base + shader.ivec2(0, 1), shader.ivec2(0), last)
        p3 = shader.clamp(base + shader.ivec2(1, 1), shader.ivec2(0), last)
        s0 = shader.load(self.sh_state, p0, 0)
        s1 = shader.load(self.sh_state, p1, 0)
        s2 = shader.load(self.sh_state, p2, 0)
        s3 = shader.load(self.sh_state, p3, 0)
        m0 = sh_history_mismatch(s0, depth, surface.normal_ws)
        m1 = sh_history_mismatch(s1, depth, surface.normal_ws)
        m2 = sh_history_mismatch(s2, depth, surface.normal_ws)
        m3 = sh_history_mismatch(s3, depth, surface.normal_ws)
        max_err = shader.max(shader.max(m0, m1), shader.max(m2, m3))
        min_age = shader.min(shader.min(s0.x, s1.x), shader.min(s2.x, s3.x))
        irradiance = shader.vec3(0.0)
        if max_err <= 0.08 and min_age >= 6.0:
            irradiance = sh_diffuse_irradiance(
                shader.sample_level(self.red_sh, clamped_uv, 0.0),
                shader.sample_level(self.green_sh, clamped_uv, 0.0),
                shader.sample_level(self.blue_sh, clamped_uv, 0.0),
                surface.normal_ws,
            )
        else:
            w0 = ((1.0 - fraction.x) * (1.0 - fraction.y) * shader.exp2(-24.0 * m0) * shader.saturate(s0.x * 0.0625)
                  if m0 <= 0.16 else 0.0)
            w1 = (fraction.x * (1.0 - fraction.y) * shader.exp2(-24.0 * m1) * shader.saturate(s1.x * 0.0625)
                  if m1 <= 0.16 else 0.0)
            w2 = ((1.0 - fraction.x) * fraction.y * shader.exp2(-24.0 * m2) * shader.saturate(s2.x * 0.0625)
                  if m2 <= 0.16 else 0.0)
            w3 = (fraction.x * fraction.y * shader.exp2(-24.0 * m3) * shader.saturate(s3.x * 0.0625)
                  if m3 <= 0.16 else 0.0)
            total = w0 + w1 + w2 + w3
            if total > 1.0e-4:
                red = shader.vec4(0.0)
                green = shader.vec4(0.0)
                blue = shader.vec4(0.0)
                if w0 > 0.0:
                    red += w0 * shader.load(self.red_sh, p0, 0)
                    green += w0 * shader.load(self.green_sh, p0, 0)
                    blue += w0 * shader.load(self.blue_sh, p0, 0)
                if w1 > 0.0:
                    red += w1 * shader.load(self.red_sh, p1, 0)
                    green += w1 * shader.load(self.green_sh, p1, 0)
                    blue += w1 * shader.load(self.blue_sh, p1, 0)
                if w2 > 0.0:
                    red += w2 * shader.load(self.red_sh, p2, 0)
                    green += w2 * shader.load(self.green_sh, p2, 0)
                    blue += w2 * shader.load(self.blue_sh, p2, 0)
                if w3 > 0.0:
                    red += w3 * shader.load(self.red_sh, p3, 0)
                    green += w3 * shader.load(self.green_sh, p3, 0)
                    blue += w3 * shader.load(self.blue_sh, p3, 0)
                inv_total = 1.0 / total
                irradiance = sh_diffuse_irradiance(red * inv_total, green * inv_total, blue * inv_total, surface.normal_ws)
            else:
                nearest = shader.clamp(shader.ivec2(clamped_uv * shader.vec2(extent)), shader.ivec2(0), last)
                if shader.load(self.sh_state, nearest, 0).x > 0.0:
                    irradiance = sh_diffuse_irradiance(
                        shader.load(self.red_sh, nearest, 0),
                        shader.load(self.green_sh, nearest, 0),
                        shader.load(self.blue_sh, nearest, 0),
                        surface.normal_ws,
                    )
        diffuse = adjust_diffuse_lighting(shader.vec4(irradiance, 1.0),
                                          self.diffuse_intensity, self.diffuse_saturation)
        surface.occlusion *= ambient_occlusion_factor(
            self.ambient_visibility, pixel, self.ssao_strength, self.ssao_contrast,
            self.ssao_min_visibility, self.ssao_contact_offset)
        return shader.vec4(shader.lighting._shade_ray_mobile(surface, shading, metadata.y, diffuse), 1.0)
