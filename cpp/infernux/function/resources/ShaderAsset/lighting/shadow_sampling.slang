// NDC depth is affine over a receiver plane, including perspective shadow views.
// Express its gradient per atlas texel so every gathered depth uses its own receiver.
float2 shadow_receiver_gradient(float4x4 projection, float3 ndc, float3 normal, float2 ndc_per_texel) {
    float3 dx = projection[0].xyz - ndc.x * projection[3].xyz;
    float3 dy = projection[1].xyz - ndc.y * projection[3].xyz;
    float3 dz = projection[2].xyz - ndc.z * projection[3].xyz;
    float3 tangent = cross(dy, normal);
    float determinant = dot(dx, tangent);
    if (abs(determinant) <= 0.0001 * length(cross(dx, dy))) return float2(0.0);
    return ndc_per_texel * float2(dot(dz, tangent), dot(dz, cross(normal, dx))) / determinant;
}
float2 shadow_gather_texel(float2 atlas_texel, float2 tile_min, float2 tile_max, float atlas_size) {
    return clamp(floor(atlas_texel - 0.5) + 1.0, tile_min * atlas_size + 0.5, tile_max * atlas_size - 0.5);
}
float4 shadow_receiver_quad_depths(float2 gather_texel, float2 receiver_texel, float receiver_depth, float2 gradient) {
    float center = receiver_depth + dot(gather_texel - receiver_texel, gradient);
    float4 depth_offsets = 0.5 * float4(-gradient.x + gradient.y, gradient.x + gradient.y,
                                        gradient.x - gradient.y, -gradient.x - gradient.y);
    return center + depth_offsets;
}
float shadow_bilinear_pcf(float2 atlas_uv, float2 receiver_texel, float receiver_depth, float2 gradient,
                        float2 tile_min, float2 tile_max, float atlas_size) {
    float2 atlas_texel = atlas_uv * atlas_size;
    float2 gather_texel = shadow_gather_texel(atlas_texel, tile_min, tile_max, atlas_size);
    // Clamp the interpolation to the same quad as the fetch. The unclamped
    // fractional coordinate would wrap on each texel outside the tile.
    float2 fraction = saturate(atlas_texel + 0.5 - gather_texel);
    float4 depths = shadow_image.Gather(shadow_sampler, gather_texel / atlas_size);
    float4 comparison = step(depths, shadow_receiver_quad_depths(gather_texel, receiver_texel, receiver_depth, gradient));
    float lower = lerp(comparison.w, comparison.z, fraction.x);
    float upper = lerp(comparison.x, comparison.y, fraction.x);
    return lerp(lower, upper, fraction.y);
}
// Interleaved gradient noise, advanced per view sample. Used only by the Sun's screen mask,
// whose temporal pass integrates the rotated filter footprints into a smooth edge.
float shadow_noise(float salt) {
    float2 p = pixel_position + float2(5.588238 * float(inx_view_sample_index() & 63u) + salt * 17.0);
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}
// Vogel disk: golden-angle spiral with uniform area density.
float2 shadow_vogel(int index, int count, float2 rotation) {
    float radius = sqrt((float(index) + 0.5) / float(count));
    float angle = float(index) * 2.39996323;
    float2 direction = float2(cos(angle), sin(angle));
    return radius * float2(direction.x * rotation.x - direction.y * rotation.y,
                           direction.x * rotation.y + direction.y * rotation.x);
}
float2 shadow_rotation(float salt) {
    float angle = 6.28318530718 * shadow_noise(salt);
    return float2(cos(angle), sin(angle));
}
// Spatial shadow filter: a Poisson-like Vogel disc rotated per pixel by a fixed 32x32
// void-and-cluster blue-noise tile. One frame already covers the penumbra evenly; the
// residual error is high-frequency and does not change between frames, so it reads as fine
// grain instead of the stepped layers of a fixed grid, and needs no temporal accumulation.
float shadow_blue_noise(float salt) {
    uint2 cell = (uint2(pixel_position) + uint2(uint(salt) * 7u, uint(salt) * 13u)) & 31u;
    uint index = cell.y * 32u + cell.x;
    uint word = SHADOW_BLUE_NOISE[index >> 2u];
    return (float((word >> ((index & 3u) * 8u)) & 255u) + 0.5) / 256.0;
}
float2 shadow_blue_rotation(float salt) {
    float angle = 6.28318530718 * shadow_blue_noise(salt);
    return float2(cos(angle), sin(angle));
}
// A rotated disc of bilinear taps, each tap clipped to the receiver plane.
float shadow_disc_pcf(float2 atlas_uv, float2 receiver_texel, float receiver_depth, float2 gradient,
                      float2 tile_min, float2 tile_max, float atlas_size, float2 radius, int taps, float2 rotation) {
    float2 texel = float2(1.0 / atlas_size);
    float visibility = 0.0;
    for (int tap = 0; tap < taps; ++tap) {
        float2 offset = shadow_vogel(tap, taps, rotation) * radius * texel;
        visibility += shadow_bilinear_pcf(atlas_uv + offset, receiver_texel, receiver_depth, gradient,
                                          tile_min, tile_max, atlas_size);
    }
    return visibility / float(taps);
}
// Mean and second moment of the filter taps; x < 0 outside the view.
// temporal: the caller accumulates frames (the Sun's screen mask), so the footprint may be a
// per-pixel rotated disc. Every other caller gets a deterministic spatial filter.
float2 shadow_view_moments(uint view_index, float3 world_pos, float3 normal,
                           float4 shadow_params, bool soft_filter, int hard_taps = 4, bool temporal = false,
                           int mobile_tier = 0) {
    if (view_index >= lighting.shadow_view_header.x) return float2(-1.0);
    InxShadowView shadow_view = lighting.shadow_views[view_index];
    float4 clip = mul(shadow_view.view_projection, float4(world_pos, 1.0));
    if (abs(clip.w) < 0.000001) return float2(-1.0);
    float3 ndc = clip.xyz / clip.w;
    float2 local_uv = ndc.xy * 0.5 + 0.5;
    if (any((local_uv < float2(0.0))) || any((local_uv > float2(1.0))) ||
        ndc.z <= 0.0 || ndc.z >= 1.0) return float2(-1.0);
    float2 atlas_scale = shadow_view.atlas_scale_offset.xy;
    float2 atlas_offset = shadow_view.atlas_scale_offset.zw;
    float2 atlas_uv = atlas_offset + local_uv * atlas_scale;
    float atlas_size = max(float(lighting.shadow_view_header.y), 1.0);
    float2 texel = float2(1.0 / atlas_size);
    float2 tile_min = atlas_offset + texel * 0.5;
    float2 tile_max = atlas_offset + atlas_scale - texel * 0.5;
    float2 receiver_texel = atlas_uv * atlas_size;
    float2 gradient = shadow_params.z * shadow_receiver_gradient(
        shadow_view.view_projection, ndc, normalize(normal), 2.0 * texel / atlas_scale);
    float receiver_depth = ndc.z + shadow_params.y * mad(ndc.z, shadow_view.split_data.z, shadow_view.split_data.w);
    int taps = hard_taps;
    float2 radius = float2(1.0);
    float2 rotation = float2(1.0, 0.0);
    bool orthographic = abs(shadow_view.view_projection[3][3] - 1.0) < 1.0e-4 &&
                        all(abs(shadow_view.view_projection[3].xyz) < float3(1.0e-6));
    if (soft_filter) {
        // Temporal: rotate the disc per pixel and frame; the Sun mask's history integrates it.
        // Spatial: a fixed blue-noise rotation per pixel, identical in every frame.
        rotation = temporal ? shadow_rotation(float(view_index)) : shadow_blue_rotation(float(view_index));
        taps = (temporal && mobile_tier > 0) ? (mobile_tier >= 2 ? 2 : 4) : 8;
        radius = float2(shadow_view.depth_texel.w);
        if (orthographic) {
            // Percentage-closer soft shadows of a distant disc: the penumbra radius is the
            // blocker distance times the angular radius, independent of the atlas resolution.
            float angle = SHADOW_SUN_RADIUS * shadow_view.depth_texel.w;
            float depth_range = shadow_view.depth_texel.y - shadow_view.depth_texel.x;
            // A round footprint in world space projects to an ellipse in the atlas.
            float2 texels_per_world = (0.5 * atlas_size) * atlas_scale *
                                      float2(length(shadow_view.view_projection[0].xyz),
                                             length(shadow_view.view_projection[1].xyz));
            float2 search = clamp((angle * SHADOW_BLOCKER_REACH) * texels_per_world, 1.5, 24.0);
            // The spatial search uses 16 blue-noise rotated points (64 gathered texels);
            // temporal search uses 12 points (6 on mobile high, 4 on mobile lightweight with 24x temporal integration).
            int search_taps = temporal ? (mobile_tier >= 2 ? 4 : (mobile_tier == 1 ? 6 : 12)) : 16;
            float separation_sum = 0.0;
            float blockers = 0.0;
            for (int tap = 0; tap < search_taps; ++tap) {
                float2 offset = shadow_vogel(tap, search_taps, rotation.yx * float2(-1.0, 1.0)) * search;
                float2 gather_texel = shadow_gather_texel(receiver_texel + offset, tile_min, tile_max, atlas_size);
                float4 depths = shadow_image.Gather(shadow_sampler, gather_texel / atlas_size);
                // Compare and measure separation at each sampled texel.
                // A single centre depth creates false blockers on a sloped plane.
                float4 plane = shadow_receiver_quad_depths(gather_texel, receiver_texel, receiver_depth, gradient);
                float4 separation = depths - plane;
                float4 blocking = step(float4(1.0e-6), separation);
                blockers += dot(blocking, float4(1.0));
                separation_sum += dot(blocking, separation);
            }
            if (blockers < 0.5) return float2(1.0);
            if (blockers > float(search_taps * 4) - 0.5) return float2(0.0);
            float distance = (separation_sum / blockers) * depth_range;
            radius = clamp((distance * angle) * texels_per_world, float2(1.0), search);
        }
    }
    if (!temporal || !soft_filter) {
        // Hard (Sun or not): exactly one bilinear PCF tap. Its edge is one shadow texel wide;
        // any wider or rotated footprint would soften it, which "hard" must not do.
        if (!soft_filter) {
            float single = shadow_bilinear_pcf(atlas_uv, receiver_texel, receiver_depth, gradient,
                                               tile_min, tile_max, atlas_size);
            return float2(single, single * single);
        }
        // Soft: a blue-noise rotated Vogel disc. Tap count grows with the footprint so
        // neighbouring taps stay about one texel apart; the PCSS blocker estimate above is
        // rotated by the same tile so it does not form rings either.
        float max_radius = max(radius.x, radius.y);
        int disc_taps = max_radius <= 2.0 ? 12 : (max_radius <= 5.0 ? 20 : 32);
        float visibility = shadow_disc_pcf(atlas_uv, receiver_texel, receiver_depth, gradient, tile_min, tile_max,
                                           atlas_size, radius, disc_taps, rotation);
        return float2(visibility, visibility * visibility);
    }
    float sum = 0.0;
    float square = 0.0;
    for (int tap = 0; tap < taps; ++tap) {
        float2 offset = shadow_vogel(tap, taps, rotation) * radius * texel;
        float visibility = shadow_bilinear_pcf(atlas_uv + offset, receiver_texel, receiver_depth, gradient,
                                               tile_min, tile_max, atlas_size);
        sum += visibility;
        square += visibility * visibility;
    }
    return float2(sum, square) / float(taps);
}
float try_sample_shadow_view_visibility(uint view_index, float3 world_pos, float3 normal,
                                      float4 shadow_params, bool soft_filter, int hard_taps = 4) {
    return shadow_view_moments(view_index, world_pos, normal, shadow_params, soft_filter, hard_taps).x;
}
float sample_shadow_view_visibility(uint view_index, float3 world_pos, float3 normal,
                                    float4 shadow_params, bool soft_filter, int hard_taps = 4) {
    float visibility = try_sample_shadow_view_visibility(view_index, world_pos, normal, shadow_params, soft_filter,
                                                         hard_taps);
    return visibility < 0.0 ? 1.0 : visibility;
}
float sample_shadow_view(uint view_index, float3 world_pos, float3 normal, float4 shadow_params, int hard_taps = 4) {
    if (view_index >= lighting.shadow_view_header.x || shadow_params.w < 0.5 || shadow_params.x <= 0.0) return 1.0;
    float visibility = sample_shadow_view_visibility(
        view_index, world_pos, normal, shadow_params, shadow_params.w > 1.5, hard_taps);
    return lerp(1.0, visibility, shadow_params.x);
}
uint select_directional_view(uint first_view, uint view_count, float view_depth) {
    for (uint index = 0u; index < view_count; ++index) {
        if (view_depth < lighting.shadow_views[first_view + index].split_data.y)
            return index;
    }
    return view_count - 1u;
}
// Mean and second moment of the visibility, after strength and the far fade.
// Temporal sampling feeds the primary directional light's screen mask.
float2 directional_view_moments(uint first_view, uint view_count, float4 shadow_params,
                                float3 world_pos, float3 normal, float view_depth, bool temporal = false,
                                int mobile_tier = 0) {
    uint available_views = lighting.shadow_view_header.x;
    if (view_count == 0u || first_view >= available_views || shadow_params.w < 0.5 || shadow_params.x <= 0.0)
        return float2(1.0);
    view_count = min(view_count, available_views - first_view);
    uint selected = select_directional_view(first_view, view_count, view_depth);
    bool soft = shadow_params.w > 1.5;
    float2 moments;
    if (temporal) {
        uint sample_view = selected;
        if (selected + 1u < view_count) {
            // Dither the cascade transition instead of sampling both cascades.
            InxShadowView current = lighting.shadow_views[first_view + selected];
            // The CPU includes this interval in DirectionalCascadeCoverageNear.
            float overlap = max((current.split_data.y - current.split_data.x) * 0.1, 0.0001);
            float remaining = current.split_data.y - view_depth;
            if (remaining < overlap && shadow_noise(31.0) > smoothstep(0.0, overlap, remaining))
                sample_view += 1u;
        }
        moments = shadow_view_moments(first_view + sample_view, world_pos, normal, shadow_params, soft, 4, true,
                                      mobile_tier);
        if (moments.x < 0.0 && sample_view != selected)
            moments = shadow_view_moments(first_view + selected, world_pos, normal, shadow_params, soft, 4, true,
                                          mobile_tier);
        if (moments.x < 0.0) moments = float2(1.0);
    } else {
        moments = shadow_view_moments(first_view + selected, world_pos, normal, shadow_params, soft);
        if (moments.x < 0.0) moments = float2(1.0);
        if (selected + 1u < view_count) {
            // Blend both cascades across the overlap band: stable without temporal history.
            InxShadowView current = lighting.shadow_views[first_view + selected];
            float overlap = max((current.split_data.y - current.split_data.x) * 0.1, 0.0001);
            float blend = smoothstep(0.0, overlap, current.split_data.y - view_depth);
            if (blend < 1.0) {
                float2 next = shadow_view_moments(first_view + selected + 1u, world_pos, normal, shadow_params, soft);
                if (next.x >= 0.0)
                    moments = lerp(next, moments, blend);
            }
        }
    }
    float keep = shadow_params.x;
    if (selected + 1u >= view_count) {
        InxShadowView last = lighting.shadow_views[first_view + selected];
        float fade_width = max((last.split_data.y - last.split_data.x) * 0.1, 0.0001);
        keep *= 1.0 - smoothstep(last.split_data.y - fade_width, last.split_data.y, view_depth);
    }
    float mean = 1.0 - keep * (1.0 - moments.x);
    return float2(mean, mean * mean + keep * keep * max(moments.y - moments.x * moments.x, 0.0));
}
[noinline] float sample_directional_views(uint first_view, uint view_count, float4 shadow_params,
                             float3 world_pos, float3 normal, float view_depth) {
    if (!receives_shadows) return 1.0;
    return directional_view_moments(first_view, view_count, shadow_params, world_pos, normal, view_depth).x;
}
// Filtered primary directional visibility, or -1 if the surface does not match.
float screen_sun_visibility(float view_depth) {
    uint width, height;
    sun_shadow_mask.GetDimensions(width, height);
    int2 texel = int2(pixel_position);
    if (width < 2u || any(texel < int2(0)) || texel.x >= int(width) || texel.y >= int(height)) return -1.0;
    float2 mask = sun_shadow_mask.Load(int3(texel, 0));
    return abs(mask.y - view_depth) <= 0.015 * view_depth + 0.002 ? saturate(mask.x) : -1.0;
}
float screen_sun_visibility_fast() {
    uint width, height;
    sun_shadow_mask.GetDimensions(width, height);
    int2 texel = int2(pixel_position);
    if (width < 2u || any(texel < int2(0)) || texel.x >= int(width) || texel.y >= int(height)) return 1.0;
    return saturate(sun_shadow_mask.Load(int3(texel, 0)).x);
}
uint point_shadow_face(float3 direction_from_light) {
    float3 a = abs(direction_from_light);
    if (a.x >= a.y && a.x >= a.z) return direction_from_light.x >= 0.0 ? 0u : 1u;
    if (a.y >= a.z) return direction_from_light.y >= 0.0 ? 2u : 3u;
    return direction_from_light.z >= 0.0 ? 4u : 5u;
}
[noinline] float sample_local_shadow(uint first_view, uint view_count, uint light_type, float4 shadow_params,
                        float3 light_position, float3 world_pos, float3 normal) {
    if (!receives_shadows) return 1.0;
    uint available_views = lighting.shadow_view_header.x;
    if (view_count == 0u || first_view >= available_views) return 1.0;
    view_count = min(view_count, available_views - first_view);
    if (light_type == 2u || shadow_params.w < 1.5) {
        uint offset = light_type == 2u ? 0u : min(point_shadow_face(world_pos - light_position), view_count - 1u);
        return sample_shadow_view(first_view + offset, world_pos, normal, shadow_params, 2);
    }
    float3 radial = world_pos - light_position;
    float radial_length = max(length(radial), 0.0001);
    float3 radial_direction = radial / radial_length;
    float3 helper = abs(radial_direction.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 tangent = normalize(cross(helper, radial_direction));
    float3 bitangent = cross(radial_direction, tangent);
    uint center_face = min(point_shadow_face(radial), view_count - 1u);
    InxShadowView center_view = lighting.shadow_views[first_view + center_face];
    float inner_resolution = max(center_view.atlas_scale_offset.x * float(lighting.shadow_view_header.y), 1.0);
    float radius_world = center_view.depth_texel.w * (2.0 * radial_length / inner_resolution);
    // A world-space disc across the cube faces, rotated per pixel by the blue-noise tile; the
    // disc itself is the spatial filter, so each point takes one bilinear tap.
    const int disk_sample_count = 16;
    float2 disc_rotation = shadow_blue_rotation(float(first_view));
    float visibility = 0.0;
    for (int sample_index = 0; sample_index < disk_sample_count; ++sample_index) {
        float2 disk = shadow_vogel(sample_index, disk_sample_count, disc_rotation);
        float3 sample_position = world_pos + (tangent * disk.x + bitangent * disk.y) * radius_world;
        uint face = min(point_shadow_face(sample_position - light_position), view_count - 1u);
        visibility += sample_shadow_view_visibility(first_view + face, sample_position, normal,
                                                  shadow_params, false, 1);
    }
    return lerp(1.0, visibility / float(disk_sample_count), shadow_params.x);
}
float calculate_shadow(float3 world_pos, float3 normal, float frag_view_depth_val) {
    if (lighting.shadow_view_header.x == 0u) return 1.0;
    // Built-in views publish a resolved mask for the primary directional light.
    // Other surfaces and graphs use the spatial filter below.
    if (receives_shadows) {
        float screen = screen_sun_visibility(frag_view_depth_val);
        if (screen >= 0.0) return screen;
    }
if (tiled_lighting) {
    if (light_counts().x == 0u) return 1.0;
    InxCanonicalLight light = load_light(0);
    return sample_directional_views(light.identity_and_shadow.z, light.identity_and_shadow.w,
                                  float4(light.shadow_and_inner_cos.xyz, float(light.metadata.z)), world_pos, normal,
                                  frag_view_depth_val);
} else {
    if (lighting.light_counts.x <= 0) return 1.0;
    InxDirectionalLight light = lighting.directional_lights[0];
    return sample_directional_views(light.metadata.z, light.metadata.w, light.shadow_params, world_pos, normal,
                                  frag_view_depth_val);
}
}
