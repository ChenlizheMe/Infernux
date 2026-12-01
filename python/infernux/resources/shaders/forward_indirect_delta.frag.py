import infernux.shader as shader
from infernux.shader.lib.ambient_visibility import adjust_diffuse_lighting, ambient_occlusion_factor
from infernux.shader.lib.deferred_surface import deferred_shading_context, load_deferred_surface


class ForwardIndirectDelta(shader.fullscreen):
    shader_id = "infernux/internal/forward_indirect_delta"
    hidden = True
    albedo_tex = shader.input("gbuffer_albedo", shader.Color2D)
    normal_tex = shader.input("gbuffer_normal", shader.Color2D)
    emission_tex = shader.input("gbuffer_emission", shader.Color2D)
    surface_tex = shader.input("gbuffer_surface", shader.UInt2D)
    depth_tex = shader.input("depth", shader.Depth2D)
    surface_records = shader.input("surface_records", shader.Buffer[shader.uvec4])
    ambient_visibility = shader.input("ambient_visibility", shader.Color2D)
    diffuse_irradiance = shader.input("diffuse_irradiance", shader.Color2D)
    gi_intensity = shader.parameter.float(default=1.0)
    gi_saturation = shader.parameter.float(default=1.0)
    ssao_strength = shader.parameter.float(default=0.0)
    ssao_contrast = shader.parameter.float(default=1.0)
    ssao_min_visibility = shader.parameter.float(default=0.4)
    ssao_contact_offset = shader.parameter.float(default=0.1)
    diffuse_enabled = shader.parameter.bool(default=False)

    def main(self, ctx: shader.fragment_input) -> shader.vec4:
        pixel = shader.ivec2(ctx.position.xy)
        depth = shader.load(self.depth_tex, pixel, 0)
        surface_id = shader.load(self.surface_tex, pixel, 0).x
        if depth <= 0.0 or surface_id == 0:
            return shader.vec4(0.0)
        metadata = self.surface_records[surface_id * 3]
        surface = load_deferred_surface(self.albedo_tex, self.normal_tex, self.emission_tex, self.surface_tex, pixel)
        shading = deferred_shading_context(ctx.uv, ctx.position.xy, depth, surface.normal_ws, metadata)
        diffuse = shader.vec4(0.0)
        if self.diffuse_enabled:
            diffuse = adjust_diffuse_lighting(
                shader.load(self.diffuse_irradiance, pixel, 0), self.gi_intensity, self.gi_saturation)
        visibility = ambient_occlusion_factor(
            self.ambient_visibility, pixel, self.ssao_strength, self.ssao_contrast,
            self.ssao_min_visibility, self.ssao_contact_offset)
        delta = shader.lighting._indirect_delta(surface, shading, metadata.y, visibility, diffuse)
        return shader.vec4(delta, 1.0)
