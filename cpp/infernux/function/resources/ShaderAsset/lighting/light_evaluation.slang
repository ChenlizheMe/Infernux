InxLight get_main_light(float3 world_pos, float3 normal, float frag_view_depth_val) {
    InxLight l;
if (tiled_lighting) {
    if (light_counts().x > 0u) {
        InxCanonicalLight dl = load_light(0);
        l.direction = normalize(-dl.direction_outer_cos.xyz);
        bool affects_surface = (dl.metadata.w & light_domain) != 0u && (dl.metadata.y & layer_mask) != 0u;
        l.color = affects_surface ? dl.color_intensity.rgb * dl.color_intensity.w : float3(0.0);
        l.attenuation = affects_surface ? 1.0 : 0.0;
        l.shadow = affects_surface
                       ? sample_directional_shadow(
                             0u, dl.identity_and_shadow.z, dl.identity_and_shadow.w,
                             float4(dl.shadow_and_inner_cos.xyz, float(dl.metadata.z)), world_pos, normal,
                             frag_view_depth_val)
                       : 1.0;
    } else {
        l.direction = float3(0.0, 1.0, 0.0);
        l.color = float3(0.0);
        l.attenuation = 0.0;
        l.shadow = 1.0;
    }
} else {
    if (lighting.light_counts.x > 0) {
        InxDirectionalLight dl = lighting.directional_lights[0];
        l.direction = normalize(-dl.direction.xyz);
        bool affects_surface = (dl.metadata.y & light_domain) != 0u && (dl.metadata.x & layer_mask) != 0u;
        l.color = affects_surface ? dl.color.rgb * dl.color.w : float3(0.0);
        l.attenuation = affects_surface ? 1.0 : 0.0;
        l.shadow = affects_surface
                       ? sample_directional_shadow(0u, dl.metadata.z, dl.metadata.w, dl.shadow_params,
                                                    world_pos, normal, frag_view_depth_val)
                       : 1.0;
    } else {
        l.direction = float3(0.0, 1.0, 0.0);
        l.color = float3(0.0);
        l.attenuation = 0.0;
        l.shadow = 1.0;
    }
}
    return l;
}
float3 evaluate_rectangle_area_light<T : IInxLightResponse>(float3 light_position, float3 ray_direction, float4 right_width, float4 up_height,
                                float3 light_color, float intensity, float range, bool two_sided,
                                uint first_shadow_view, uint shadow_view_count, float4 shadow_params,
                                float3 world_pos, float3 N, T response) {
    float3 from_light = world_pos - light_position;
    float emitter_facing = rectangle_facing(ray_direction, from_light, two_sided);
    if (emitter_facing <= 0.0001) return float3(0.0);
    float3 right = rectangle_extent(right_width);
    float3 up = rectangle_extent(up_height);
    float3 samples[4] = {light_position - right - up, light_position + right - up,
                              light_position + right + up, light_position - right + up};
    float3 result = float3(0.0);
    float shadow = sample_local_shadow(first_shadow_view, shadow_view_count, 3u, shadow_params,
                                     light_position, world_pos, N);
    for (int sample_index = 0; sample_index < 4; ++sample_index) {
        float3 light_vector = samples[sample_index] - world_pos;
        float distance_to_light = length(light_vector);
        if (distance_to_light <= 0.00001 || distance_to_light >= range) continue;
        float3 L = light_vector / distance_to_light;
        float attenuation = calculate_attenuation(float3(range, 0.0, 0.0), distance_to_light);
        float3 radiance = light_color * intensity * 0.25;
        result += response.evaluate(inx_light_sample(L, radiance, attenuation * emitter_facing, shadow));
    }
    return result;
}
float3 calculate_all_lighting<let reject_backfaces : bool, T : IInxLightResponse>(
    float3 world_pos, float3 N, float view_depth, T response, float3 shading_normal) {
    float3 lo = float3(0.0);
if (tiled_lighting) {
    uint directional_count = light_counts().x;
    for (uint i = 0u; i < directional_count; ++i) {
        InxCanonicalLight light = load_light(i);
        if ((light.metadata.w & light_domain) == 0u) continue;
        if ((light.metadata.y & layer_mask) == 0u) continue;
        float3 L = normalize(-light.direction_outer_cos.xyz);
        if (reject_backfaces && dot(shading_normal, L) <= 0.0) continue;
        float3 radiance = light.color_intensity.rgb * light.color_intensity.w;
        float4 shadow_params = float4(light.shadow_and_inner_cos.xyz, float(light.metadata.z));
        float light_shadow = sample_directional_shadow(i, light.identity_and_shadow.z, light.identity_and_shadow.w,
                                                       shadow_params, world_pos, N, view_depth);
        lo += response.evaluate(inx_light_sample(L, radiance, 1.0, light_shadow));
    }
    uint4 tile_header = inx_forward_plus_tile_header();
    for (uint word_entry = 0u; word_entry < tile_header.y; ++word_entry) {
        uint light_mask = forward_plus_tile_masks[tile_header.x + word_entry];
        while (light_mask != 0u) {
            uint bit = uint(firstbitlow(light_mask));
            uint local_index = word_entry * 32u + bit;
            light_mask &= light_mask - 1u;
            if (local_index >= tile_header.z) continue;
            InxCanonicalLight light = load_light(directional_count + local_index);
            if ((light.metadata.w & light_domain) == 0u) continue;
            if ((light.metadata.y & layer_mask) == 0u) continue;
            if (light.metadata.x == 3u) {
                lo += evaluate_rectangle_area_light(
                    light.position_range.xyz, light.direction_outer_cos.xyz, light.area_right_width,
                    light.area_up_height, light.color_intensity.rgb, light.color_intensity.w,
                    light.position_range.w, light.direction_outer_cos.w > 0.5, light.identity_and_shadow.z,
                    light.identity_and_shadow.w, float4(light.shadow_and_inner_cos.xyz, float(light.metadata.z)),
                    world_pos, N, response);
                continue;
            }
            float3 light_vec = light.position_range.xyz - world_pos;
            float distance_to_light = length(light_vec);
            float range = max(light.position_range.w, 0.0001);
            if (distance_to_light <= 0.00001 || distance_to_light >= range) continue;
            float3 L = light_vec / distance_to_light;
            if (reject_backfaces && dot(shading_normal, L) <= 0.0) continue;
            float attenuation = calculate_attenuation(float3(range, 0.0, 0.0), distance_to_light);
            if (light.metadata.x == 2u) {
                float cone = dot(L, -normalize(light.direction_outer_cos.xyz));
                attenuation *= smoothstep(light.direction_outer_cos.w, light.shadow_and_inner_cos.w, cone);
            }
            if (attenuation <= 0.0001) continue;
            float local_shadow = sample_local_shadow(
                light.identity_and_shadow.z, light.identity_and_shadow.w, light.metadata.x,
                float4(light.shadow_and_inner_cos.xyz, float(light.metadata.z)), light.position_range.xyz,
                world_pos, N);
            float3 radiance = light.color_intensity.rgb * light.color_intensity.w;
            lo += response.evaluate(inx_light_sample(L, radiance, attenuation, local_shadow));
        }
    }
} else {
    for (int i = 0; i < lighting.light_counts.x && i < MAX_DIRECTIONAL_LIGHTS; ++i) {
        InxDirectionalLight light = lighting.directional_lights[i];
        if ((light.metadata.y & light_domain) == 0u) continue;
        if ((light.metadata.x & layer_mask) == 0u) continue;
        float3 L        = normalize(-light.direction.xyz);
        if (reject_backfaces && dot(shading_normal, L) <= 0.0) continue;
        float3 radiance = light.color.rgb * light.color.w;
        float light_shadow = sample_directional_shadow(uint(i), light.metadata.z, light.metadata.w,
                                                       light.shadow_params, world_pos, N, view_depth);
        lo += response.evaluate(inx_light_sample(L, radiance, 1.0, light_shadow));
    }
    for (int i = 0; i < lighting.light_counts.y && i < MAX_POINT_LIGHTS; ++i) {
        InxPointLight light = lighting.point_lights[i];
        if ((light.metadata.y & light_domain) == 0u) continue;
        if ((light.metadata.x & layer_mask) == 0u) continue;
        float3  light_vec = light.position.xyz - world_pos;
        float distance = length(light_vec);
        if (distance > 1e-5) {
            float3  L = light_vec / distance;
            if (reject_backfaces && dot(shading_normal, L) <= 0.0) continue;
            float attenuation = calculate_attenuation(light.attenuation.xyz, distance);
            if (attenuation > 0.001) {
                float local_shadow = sample_local_shadow(light.metadata.z, light.metadata.w, 1u, light.shadow_params,
                                                      light.position.xyz, world_pos, N);
                float3 radiance = light.color.rgb * light.color.w;
                lo += response.evaluate(inx_light_sample(L, radiance, attenuation, local_shadow));
            }
        }
    }
    for (int i = 0; i < lighting.light_counts.z && i < MAX_SPOT_LIGHTS; ++i) {
        InxSpotLight light = lighting.spot_lights[i];
        if ((light.metadata.y & light_domain) == 0u) continue;
        if ((light.metadata.x & layer_mask) == 0u) continue;
        float3  light_vec = light.position.xyz - world_pos;
        float distance = length(light_vec);
        if (distance > 1e-5) {
            float3 L = light_vec / distance;
            if (reject_backfaces && dot(shading_normal, L) <= 0.0) continue;
            float spot_falloff = calculate_spot_falloff(L, light.direction.xyz,
                                                      light.spot_params.x, light.spot_params.y);
            if (spot_falloff > 0.0) {
                float attenuation = calculate_attenuation(light.attenuation.xyz, distance);
                if (attenuation > 0.001) {
                    float local_shadow = sample_local_shadow(light.metadata.z, light.metadata.w, 2u, light.shadow_params,
                                                          light.position.xyz, world_pos, N);
                    float3 radiance = light.color.rgb * light.color.w;
                    lo += response.evaluate(inx_light_sample(L, radiance, attenuation * spot_falloff, local_shadow));
                }
            }
        }
    }
    for (int i = 0; i < lighting.light_counts.w && i < MAX_AREA_LIGHTS; ++i) {
        InxAreaLight light = lighting.area_lights[i];
        if ((light.metadata.y & light_domain) == 0u) continue;
        if ((light.metadata.x & layer_mask) == 0u) continue;
        lo += evaluate_rectangle_area_light(
            light.position_range.xyz, light.direction.xyz, light.right_width, light.up_height,
            light.color.rgb, light.color.w, light.position_range.w, light.direction.w > 0.5,
            light.metadata.z, light.metadata.w, light.shadow_params, world_pos, N, response);
    }
}
    return lo;
}
float3 shade<let indirect_only : bool>(InxSurfaceData s, InxShadingContext ctx,
                                       float4 ray_diffuse = float4(0.0)) {
    let scattering = inx_prepare_lit_scattering(s.albedo, s.metallic, s.smoothness, ctx.normal_variance);
    float3 albedo = scattering.albedo;
    float metallic = scattering.metallic;
    float perceptual_roughness = scattering.perceptual_roughness;
    float ao = clamp(s.occlusion, 0.0, 1.0);
    float3 N = normalize(s.normal_ws);
    float3 V = normalize(lighting.camera_pos.xyz - ctx.position_ws);
    float3  F0    = scattering.f0;
    float f90   = scattering.f90;
    float ndot_v = max(dot(N, V), 0.0);
    float2  env_brdf      = env_brdf_approx(perceptual_roughness, ndot_v);
    float3 energy_compensation = inx_pbr_energy_compensation(F0, env_brdf);
    float3 lo = float3(0.0);
    if (!indirect_only) {
        InxPbrLightResponse response = inx_pbr_light_response(scattering, N, V, energy_compensation,
                                                             s.specular_highlights);
        lo = calculate_all_lighting<true>(
            ctx.position_ws, ctx.shadow_plane_ws, ctx.view_depth, response, N);
    }
    float3 k_s_env = f_schlick_roughness(F0, f90, ndot_v, perceptual_roughness);
    float3 k_d_env = (1.0 - k_s_env) * (1.0 - metallic);
    // Diffuse alpha is the contribution of traced irradiance in the material blend.
    float3 diffuse_irradiance = ray_diffuse.rgb * INV_PI;
    if (ray_diffuse.a < 1.0)
        diffuse_irradiance = lerp(sample_ambient_irradiance(N), diffuse_irradiance, ray_diffuse.a);
    float3 diffuse_env = k_d_env * albedo * diffuse_irradiance * ao;
    float3 refl_dir = get_specular_ambient_direction(N, V, perceptual_roughness);
    float prefilter = saturate(perceptual_roughness * (1.7 - 0.7 * perceptual_roughness));
    float3 specular_irradiance = lerp(sample_ambient_probe(refl_dir),
                                    sample_ambient_irradiance(refl_dir), prefilter);
    float spec_occlusion = compute_specular_occlusion(ndot_v, ao, perceptual_roughness);
    float3 geom_n = normalize(ctx.geometric_normal_ws);
    geom_n = (dot(geom_n, N) < 0.0) ? -geom_n : geom_n;
    float horizon_fade = horizon_occlusion(refl_dir, geom_n);
    // The ambient probe sees the open sky. Traced irradiance below the open sky's
    // means occluded surroundings (a room, an overhang), which hide its reflection too.
    float sky_visibility = 1.0;
    if (ray_diffuse.a > 0.0)
    {
        const float3 luma = float3(0.2126, 0.7152, 0.0722);
        float open_sky = dot(sample_ambient_irradiance(N), luma);
        float traced = dot(ray_diffuse.rgb * INV_PI, luma);
        sky_visibility = lerp(1.0, saturate(traced / max(open_sky, 1.0e-6)), saturate(ray_diffuse.a));
    }
    float3 spec_env = specular_irradiance * (F0 * env_brdf.x + env_brdf.y) * energy_compensation
             * (spec_occlusion * horizon_fade * sky_visibility) * s.specular_highlights;
    float3 ambient = diffuse_env + spec_env;
    return indirect_only ? ambient : ambient + lo + s.emission;
}
InxLight get_main_light_mobile() {
    InxLight l;
    if (tiled_lighting) {
        if (light_counts().x > 0u) {
            InxCanonicalLight dl = load_light(0);
            l.direction = normalize(-dl.direction_outer_cos.xyz);
            bool affects_surface = (dl.metadata.w & light_domain) != 0u && (dl.metadata.y & layer_mask) != 0u;
            l.color = affects_surface ? dl.color_intensity.rgb * dl.color_intensity.w : float3(0.0);
            l.attenuation = affects_surface ? 1.0 : 0.0;
            l.shadow = (affects_surface && receives_shadows) ? screen_sun_visibility_fast() : 1.0;
        } else {
            l.direction = float3(0.0, 1.0, 0.0);
            l.color = float3(0.0);
            l.attenuation = 0.0;
            l.shadow = 1.0;
        }
    } else {
        l.direction = float3(0.0, 1.0, 0.0);
        l.color = float3(0.0);
        l.attenuation = 0.0;
        l.shadow = 1.0;
    }
    return l;
}
float3 calculate_all_lighting_mobile<T : IInxLightResponse>(float3 world_pos, float3 N, float view_depth, float shadow, T response) {
    float3 lo = float3(0.0);
    if (tiled_lighting) {
        uint directional_count = light_counts().x;
        for (uint i = 0u; i < directional_count; ++i) {
            InxCanonicalLight light = load_light(i);
            if ((light.metadata.w & light_domain) == 0u) continue;
            if ((light.metadata.y & layer_mask) == 0u) continue;
            float3 L = normalize(-light.direction_outer_cos.xyz);
            float3 radiance = light.color_intensity.rgb * light.color_intensity.w;
            float light_shadow = shadow;
            if (i > 0u && receives_shadows && light.metadata.z > 0u && light.shadow_and_inner_cos.x > 0.0 &&
                light.identity_and_shadow.w > 0u && light.identity_and_shadow.z < lighting.shadow_view_header.x) {
                uint avail = min(light.identity_and_shadow.w, lighting.shadow_view_header.x - light.identity_and_shadow.z);
                uint sel = select_directional_view(light.identity_and_shadow.z, avail, view_depth);
                float vis = sample_shadow_view_visibility(
                    light.identity_and_shadow.z + sel, world_pos, N,
                    float4(light.shadow_and_inner_cos.xyz, 1.0), false, 1);
                light_shadow = lerp(1.0, vis, light.shadow_and_inner_cos.x);
            }
            lo += response.evaluate(inx_light_sample(L, radiance, 1.0, light_shadow));
        }
        uint4 tile_header = inx_forward_plus_tile_header();
        for (uint word_entry = 0u; word_entry < tile_header.y; ++word_entry) {
            uint light_mask = forward_plus_tile_masks[tile_header.x + word_entry];
            while (light_mask != 0u) {
                uint bit = uint(firstbitlow(light_mask));
                uint local_index = word_entry * 32u + bit;
                light_mask &= light_mask - 1u;
                if (local_index >= tile_header.z) continue;
                InxCanonicalLight light = load_light(directional_count + local_index);
                if ((light.metadata.w & light_domain) == 0u) continue;
                if ((light.metadata.y & layer_mask) == 0u) continue;
                float3 light_vec = light.position_range.xyz - world_pos;
                float distance_to_light = length(light_vec);
                float range = max(light.position_range.w, 0.0001);
                if (distance_to_light <= 0.00001 || distance_to_light >= range) continue;
                float3 L = light_vec / distance_to_light;
                float attenuation = calculate_attenuation(float3(range, 0.0, 0.0), distance_to_light);
                if (light.metadata.x == 2u) {
                    float cone = dot(L, -normalize(light.direction_outer_cos.xyz));
                    attenuation *= smoothstep(light.direction_outer_cos.w, light.shadow_and_inner_cos.w, cone);
                }
                if (attenuation <= 0.0001) continue;
                float local_shadow = 1.0;
                if (receives_shadows && light.metadata.z > 0u && light.shadow_and_inner_cos.x > 0.0 &&
                    light.identity_and_shadow.w > 0u && light.identity_and_shadow.z < lighting.shadow_view_header.x) {
                    uint offset = light.metadata.x == 2u
                        ? 0u
                        : min(point_shadow_face(world_pos - light.position_range.xyz), light.identity_and_shadow.w - 1u);
                    float vis = sample_shadow_view_visibility(
                        light.identity_and_shadow.z + offset, world_pos, N,
                        float4(light.shadow_and_inner_cos.xyz, 1.0), false, 1);
                    local_shadow = lerp(1.0, vis, light.shadow_and_inner_cos.x);
                }
                float3 radiance = light.color_intensity.rgb * light.color_intensity.w;
                lo += response.evaluate(inx_light_sample(L, radiance, attenuation, local_shadow));
            }
        }
    }
    return lo;
}
float3 shade_mobile(InxSurfaceData s, InxShadingContext ctx, float4 ray_diffuse) {
    let scattering = inx_prepare_lit_scattering(s.albedo, s.metallic, s.smoothness, ctx.normal_variance);
    float3 albedo = scattering.albedo;
    float metallic = scattering.metallic;
    float perceptual_roughness = scattering.perceptual_roughness;
    float ao = clamp(s.occlusion, 0.0, 1.0);
    float3 N = normalize(s.normal_ws);
    float3 V = normalize(lighting.camera_pos.xyz - ctx.position_ws);
    float3 F0 = scattering.f0;
    float f90 = scattering.f90;
    float ndot_v = max(dot(N, V), 0.0);
    float2 env_brdf = env_brdf_approx(perceptual_roughness, ndot_v);
    float3 energy_compensation = inx_pbr_energy_compensation(F0, env_brdf);
    InxLight main_light = get_main_light_mobile();
    InxPbrLightResponse response = inx_pbr_light_response(scattering, N, V, energy_compensation, s.specular_highlights);
    float3 lo = calculate_all_lighting_mobile(ctx.position_ws, N, ctx.view_depth, main_light.shadow, response);
    float3 k_s_env = f_schlick_roughness(F0, f90, ndot_v, perceptual_roughness);
    float3 k_d_env = (1.0 - k_s_env) * (1.0 - metallic);
    float3 diffuse_irradiance = ray_diffuse.rgb * INV_PI;
    if (ray_diffuse.a < 1.0)
        diffuse_irradiance = lerp(sample_ambient_irradiance(N), diffuse_irradiance, ray_diffuse.a);
    float3 diffuse_env = k_d_env * albedo * diffuse_irradiance * ao;
    float3 refl_dir = get_specular_ambient_direction(N, V, perceptual_roughness);
    float prefilter = saturate(perceptual_roughness * (1.7 - 0.7 * perceptual_roughness));
    float3 specular_irradiance = lerp(sample_ambient_probe(refl_dir),
                                      sample_ambient_irradiance(refl_dir), prefilter);
    float spec_occlusion = compute_specular_occlusion(ndot_v, ao, perceptual_roughness);
    float3 geom_n = normalize(ctx.geometric_normal_ws);
    geom_n = (dot(geom_n, N) < 0.0) ? -geom_n : geom_n;
    float horizon_fade = horizon_occlusion(refl_dir, geom_n);
    float sky_visibility = 1.0;
    if (ray_diffuse.a > 0.0) {
        const float3 luma = float3(0.2126, 0.7152, 0.0722);
        float open_sky = dot(sample_ambient_irradiance(N), luma);
        float traced = dot(ray_diffuse.rgb * INV_PI, luma);
        sky_visibility = lerp(1.0, saturate(traced / max(open_sky, 1.0e-6)), saturate(ray_diffuse.a));
    }
    float3 spec_env = specular_irradiance * (F0 * env_brdf.x + env_brdf.y) * energy_compensation
                    * (spec_occlusion * horizon_fade * sky_visibility) * s.specular_highlights;
    return diffuse_env + spec_env + lo + s.emission;
}
};
// Return raw light visibility and how much of it is covered by this camera's atlas.
// Missing cascade coverage is distinct from an unoccluded receiver.
public float2 inx_secondary_directional_shadow(uint index, float3 world_pos, float3 geometric_normal, float depth)
{
    InxCanonicalLight light = load_light(index);
    uint first_view = light.identity_and_shadow.z;
    uint view_count = light.identity_and_shadow.w;
    uint available_views = lighting.shadow_view_header.x;
    if (view_count == 0u || first_view >= available_views)
        return float2(0.0);
    view_count = min(view_count, available_views - first_view);

    InxLighting<false> context = (InxLighting<false>)0;
    uint selected = context.select_directional_view(first_view, view_count, depth);
    float2 split = lighting.shadow_views[first_view + selected].split_data.xy;
    if (depth < lighting.shadow_views[first_view].split_data.x || depth >= split.y)
        return float2(0.0);

    // Use one bilinear sample for ray-hit occlusion.
    float4 parameters = float4(light.shadow_and_inner_cos.xyz, float(light.metadata.z));
    float visibility = context.try_sample_shadow_view_visibility(
        first_view + selected, world_pos, geometric_normal, parameters, false, 1);
    if (visibility < 0.0)
        return float2(0.0);
    float overlap = max((split.y - split.x) * 0.1, 0.0001);
    float blend = smoothstep(0.0, overlap, split.y - depth);
    if (blend >= 1.0)
        return float2(visibility, 1.0);
    if (selected + 1u < view_count) {
        float next = context.try_sample_shadow_view_visibility(
            first_view + selected + 1u, world_pos, geometric_normal, parameters, false, 1);
        if (next >= 0.0)
            return float2(lerp(next, visibility, blend), 1.0);
    }
    return float2(visibility, blend);
}
float4 inx_sun_shadow_moments_tier(float3 position, float3 normal, float view_depth, float2 pixel, int tier)
{
    uint index = tier == 0 ? screen_shadow_directional_index() : 0u;
    if (index >= light_counts().x)
        return float4(1.0, 1.0, 0.0, 0.0);
    InxCanonicalLight light = load_light(index);
    float4 parameters = float4(light.shadow_and_inner_cos.xyz, float(light.metadata.z));
    uint first_view = light.identity_and_shadow.z;
    uint view_count = light.identity_and_shadow.w;
    bool temporal = parameters.w > 1.5 && parameters.x > 0.0 && view_count > 0u &&
                    first_view < lighting.shadow_view_header.x;
    InxLighting<false> context = (InxLighting<false>)0;
    context.pixel_position = pixel;
    if (temporal) {
        float2 moments = context.directional_view_moments<true>(first_view, view_count, parameters,
                                                               position, normal, view_depth, tier);
        return float4(moments, 1.0, index == 0u ? 1.0 : 0.0);
    }
    float2 moments = context.directional_view_moments(first_view, view_count, parameters, position, normal, view_depth);
    return float4(moments, 0.0, 0.0);
}
// The third channel requests temporal accumulation. The fourth allows the
// primary Sun to add its contact shadow.
public float4 inx_sun_shadow_moments(float3 position, float3 normal, float view_depth, float2 pixel)
{
    return inx_sun_shadow_moments_tier(position, normal, view_depth, pixel, 0);
}
public float4 inx_sun_shadow_moments_fast(float3 position, float3 normal, float view_depth, float2 pixel)
{
    return inx_sun_shadow_moments_tier(position, normal, view_depth, pixel, 1);
}
public float4 inx_sun_shadow_moments_low(float3 position, float3 normal, float view_depth, float2 pixel)
{
    return inx_sun_shadow_moments_tier(position, normal, view_depth, pixel, 2);
}
// xyz toward the Sun, w its angular radius in radians; w < 0 without a Sun.
public float4 inx_sun() { return lighting.sun_direction_size; }
public float3 inx_sun_radiance() { return lighting.sun_radiance.rgb; }
// Sky light at the Sun's time of day: linear radiance before the sky material's exposure.
public float inx_time_of_day() { return lighting.sky_horizon.w; }
public float3 inx_sky_horizon() { return lighting.sky_horizon.rgb; }
public float3 inx_sky_zenith() { return lighting.sky_zenith.rgb; }
public float3 inx_sky_ground() { return lighting.sky_ground.rgb; }
// An authored day color at this time: its brightness by day, then the sky's hue toward dusk and night.
public float3 inx_sky_tint(float3 color)
{
    const float3 luma = float3(0.2126, 0.7152, 0.0722);
    return lerp(color * dot(lighting.sky_tint.rgb, luma), lighting.sky_tint.rgb * dot(color, luma), lighting.sky_tint.w);
}
// Tiny Glade sun: a 1.5 degree disc with two halo lobes, fading with the Sun's color; 0 without a Sun.
public float3 inx_sun_disc(float3 direction)
{
    if (lighting.sun_direction_size.w < 0.0)
        return float3(0.0);
    float angle = acos(clamp(dot(direction, lighting.sun_direction_size.xyz), -1.0, 1.0));
    float a = max(0.0, angle - 0.0261799);
    float inner = 0.5 + 25.0 * a, outer = 1.0 + 5.0 * a;
    float3 sun = smoothstep(0.0261799, 0.0244346, angle) * 30.0 * float3(1.0, 0.7, 0.2) +
                 5.0 / (inner * inner) * float3(1.0, 0.65, 0.2) + 0.8 / (outer * outer) * float3(1.0, 0.75, 0.6);
    return sun * lighting.sun_radiance.w * smoothstep(-0.05, 0.0, direction.y);
}
// Tiny Glade sky dome gradient over the ground, dimmed at night. Its horizon band sits on the
// geometric horizon, which open worlds show.
public float3 inx_sky_gradient(float3 direction)
{
    float y = direction.y;
    float t = pow(saturate(1.0 - pow(1.0 - saturate(y), 14.0)), 0.65);
    float3 sky = lerp(lighting.sky_horizon.rgb, lighting.sky_zenith.rgb, t);
    return lerp(sky, lighting.sky_ground.rgb, smoothstep(0.0, -0.1, y)) * lighting.sky_zenith.w;
}
// Complete Tiny Glade sky toward a view direction, with its 1.25 saturation lift.
public float3 inx_sky(float3 direction)
{
    float3 sky = inx_sky_gradient(direction) + inx_sun_disc(direction);
    float luma = dot(sky, float3(0.2126, 0.7152, 0.0722));
    return max(lerp(float3(luma), sky, 1.25), 0.0);
}

InxLighting<tiled_lighting> inx_lighting_context<let tiled_lighting : bool>(InxShadingContext input)
{
    InxLighting<tiled_lighting> context;
    context.layer_mask = input.layer_mask;
    context.light_domain = input.light_domain;
    context.receives_shadows = input.receives_shadows;
    context.pixel_position = input.pixel_position;
    return context;
}
public float3 inx_shade_pbr<let tiled_lighting : bool>(InxSurfaceData surface, InxShadingContext input)
{
    return inx_lighting_context<tiled_lighting>(input).shade<false>(surface, input);
}
public float3 inx_shade_pbr_ray<let tiled_lighting : bool>(InxSurfaceData surface, InxShadingContext input,
                                                        float4 diffuse)
{
    return inx_lighting_context<tiled_lighting>(input).shade<false>(surface, input, diffuse);
}
public float3 inx_shade_pbr_ray_mobile<let tiled_lighting : bool>(InxSurfaceData surface, InxShadingContext input,
                                                                float4 diffuse)
{
    return inx_lighting_context<tiled_lighting>(input).shade_mobile(surface, input, diffuse);
}
public float3 inx_environment_radiance(float3 direction, uint coarse_levels = 0u)
{
    float4 panorama = lighting.environment_panorama;
    if (panorama.w >= 0.0)
    {
        float2 uv = float2(frac(atan2(direction.z, direction.x) * (0.5 * INV_PI) + 0.5 + panorama.w),
                           acos(clamp(direction.y, -1.0, 1.0)) * INV_PI);
        uint width, height, levels;
        environment_panorama_image.GetDimensions(0u, width, height, levels);
        // Diffuse queries read a coarse level so a small sun disc cannot dominate single samples.
        uint level = coarse_levels == 0u ? 0u : uint(max(0, int(levels) - int(coarse_levels)));
        width = max(1u, width >> level);
        height = max(1u, height >> level);
        int2 size = int2(width, height);
        // Normalize the panorama's seam and pole addressing across texture formats.
        // Texel loads are also valid on WebGPU devices without float32-filterable.
        float2 position = uv * float2(size) - 0.5;
        int2 base = int2(floor(position));
        float2 blend = frac(position);
        int2 x = (int2(base.x, base.x + 1) + size.x) % size.x;
        int2 y = clamp(int2(base.y, base.y + 1), 0, size.y - 1);
        int mip = int(level);
        float3 north = lerp(environment_panorama_image.Load(int3(x.x, y.x, mip)).rgb,
                            environment_panorama_image.Load(int3(x.y, y.x, mip)).rgb, blend.x);
        float3 south = lerp(environment_panorama_image.Load(int3(x.x, y.y, mip)).rgb,
                            environment_panorama_image.Load(int3(x.y, y.y, mip)).rgb, blend.x);
        return inx_sky_tint(lerp(north, south, blend.y) * panorama.rgb);
    }
    return InxLighting<false>().sample_ambient_probe(direction);
}
public float3 inx_pbr_indirect(InxSurfaceData surface, InxShadingContext input)
{
    return inx_lighting_context<false>(input).shade<true>(surface, input);
}
public InxLight inx_main_light<let tiled_lighting : bool>(InxShadingContext input, float3 normal_ws)
{
    return inx_lighting_context<tiled_lighting>(input).get_main_light(input.position_ws, normal_ws, input.view_depth);
}
public float3 inx_view_direction(InxShadingContext input)
{
    return normalize(lighting.camera_pos.xyz - input.position_ws);
}

public float3 inx_direct_lighting<let tiled_lighting : bool, T : IInxLightResponse>(
    InxShadingContext input, float3 normal_ws, T response)
{
    InxLighting<tiled_lighting> context = inx_lighting_context<tiled_lighting>(input);
    return context.calculate_all_lighting<false>(
        input.position_ws, normal_ws, input.view_depth, response, normal_ws);
}
public float3 inx_ambient_irradiance(InxShadingContext input, float3 normal_ws)
{
    return inx_lighting_context<false>(input).sample_ambient_irradiance(normal_ws);
}
