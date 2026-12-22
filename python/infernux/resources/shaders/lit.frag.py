import infernux.shader as shader
from infernux.shader.lib.surface import _cotangent_to_world, _decode_normal_rg, tangent_to_world, texture_uv


class Lit(shader.surface):
    shader_id = "infernux/lit"

    albedo_map = shader.material.texture_2d(
        label="Base Map",
        inline="base_color",
        section="Surface Inputs",
    )
    base_color = shader.material.color(label="Base Color")

    metallic_map = shader.material.texture_2d(
        label="Metallic Map",
        inline="metallic",
    )
    metallic = shader.material.float(default=0.0, range=(0.0, 1.0), label="Metallic")

    smoothness = shader.material.float(default=0.5, range=(0.0, 1.0), label="Smoothness")
    smoothness_source = shader.material.int(
        default=0,
        label="Source",
        choices=("Metallic Alpha", "Albedo Alpha", "Smoothness Map", "Roughness Map"),
        indent=1,
    )
    smoothness_map = shader.material.texture_2d(
        label="Smoothness Map",
        indent=1,
        visible_if=("smoothness_source", (2, 3)),
    )

    normal_map = shader.material.texture_2d(
        default="normal",
        label="Normal Map",
        inline="normal_scale",
    )
    normal_scale = shader.material.float(default=1.0, range=(0.0, 2.0), label="Normal Scale", slider=False, visible_if="normal_map")

    occlusion_map = shader.material.texture_2d(
        label="Occlusion Map",
        inline="occlusion_strength",
    )
    occlusion_strength = shader.material.float(default=1.0, range=(0.0, 1.0), label="Occlusion Strength", visible_if="occlusion_map")

    emission_enabled = shader.material.bool(default=False, label="Emission")
    emission_map = shader.material.texture_2d(
        label="Emission Map",
        inline="emission_color",
        indent=1,
        enabled_if="emission_enabled",
    )
    emission_color = shader.material.color(default=(0.0, 0.0, 0.0, 1.0), hdr=True, label="Emission Color")

    albedo_map_st = shader.material.vec4(default=(1.0, 1.0, 0.0, 0.0), st=True)

    specular_highlights = shader.material.float(default=1.0, range=(0.0, 1.0), label="Specular Highlights", section="Advanced")
    metallic_channels = shader.material.vec4(default=(1.0, 0.0, 0.0, 0.0), hidden=True)
    smoothness_channels = shader.material.vec4(default=(1.0, 0.0, 0.0, 0.0), hidden=True)
    base_color_uv_set = shader.material.int(hidden=True, range=(0, 1))
    normal_uv_set = shader.material.int(hidden=True, range=(0, 1))
    metallic_uv_set = shader.material.int(hidden=True, range=(0, 1))
    smoothness_uv_set = shader.material.int(hidden=True, range=(0, 1))
    occlusion_uv_set = shader.material.int(hidden=True, range=(0, 1))
    emission_uv_set = shader.material.int(hidden=True, range=(0, 1))

    def surface(self, ctx: shader.SurfaceContext) -> shader.SurfaceData:
        base = shader._surface_sample(self.albedo_map, texture_uv(ctx, self.base_color_uv_set, self.albedo_map_st))
        metallic_sample = shader._surface_sample(self.metallic_map, texture_uv(ctx, self.metallic_uv_set, self.albedo_map_st))
        metallic = shader.dot(metallic_sample, self.metallic_channels) * self.metallic
        smoothness_sample = shader._surface_sample(self.smoothness_map, texture_uv(ctx, self.smoothness_uv_set, self.albedo_map_st))
        smoothness = self.smoothness
        if self.smoothness_source == 0:
            smoothness = metallic_sample.a * self.smoothness
        elif self.smoothness_source == 1:
            smoothness = base.a * self.smoothness
        elif self.smoothness_source == 2:
            smoothness = shader.dot(smoothness_sample, self.smoothness_channels) * self.smoothness
        else:
            smoothness = 1.0 - shader.dot(smoothness_sample, self.smoothness_channels) * (1.0 - self.smoothness)
        occlusion = shader._surface_sample(self.occlusion_map, texture_uv(ctx, self.occlusion_uv_set, self.albedo_map_st)).r
        normal_uv = texture_uv(ctx, self.normal_uv_set, self.albedo_map_st)
        normal_ts = _decode_normal_rg(shader._surface_sample(self.normal_map, normal_uv).rg, self.normal_scale)
        normal_ws = tangent_to_world(normal_ts, ctx)
        if self.normal_uv_set == 1:
            derivatives = shader._surface_differentials(ctx, normal_uv, self.albedo_map_st.xy)
            normal_ws = _cotangent_to_world(normal_ts, ctx, derivatives.position_dx, derivatives.position_dy,
                                            derivatives.uv_dx, derivatives.uv_dy)
        emission_tex = shader._surface_sample(self.emission_map, texture_uv(ctx, self.emission_uv_set, self.albedo_map_st)).rgb
        emission = emission_tex * self.emission_color.rgb * self.emission_color.a if self.emission_enabled else shader.vec3(0.0)
        return shader.SurfaceData(
            albedo=base.rgb * ctx.color * self.base_color.rgb,
            metallic=metallic,
            smoothness=smoothness,
            occlusion=shader.mix(1.0, occlusion, self.occlusion_strength),
            normal_ws=normal_ws,
            emission=emission,
            alpha=base.a * self.base_color.a,
            specular_highlights=self.specular_highlights,
        )
