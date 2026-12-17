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
float2 shadow_gather_texel(float2 atlas_texel, float2 gather_min, float2 gather_max) {
    return clamp(floor(atlas_texel - 0.5) + 1.0, gather_min, gather_max);
}
float4 shadow_receiver_quad_depths(float2 gather_texel, float2 receiver_texel, float receiver_depth,
                                  float2 gradient, float4 quad_offsets) {
    float center = receiver_depth + dot(gather_texel - receiver_texel, gradient);
    return center + quad_offsets;
}
float shadow_compare_gather(float4 depths, float2 atlas_texel, float2 gather_texel,
                            float2 receiver_texel, float receiver_depth, float2 gradient, float4 quad_offsets) {
    // Clamp the interpolation to the same quad as the fetch. The unclamped
    // fractional coordinate would wrap on each texel outside the tile.
    float2 fraction = saturate(atlas_texel + 0.5 - gather_texel);
    float4 comparison = step(
        depths, shadow_receiver_quad_depths(gather_texel, receiver_texel, receiver_depth, gradient, quad_offsets));
    float lower = lerp(comparison.w, comparison.z, fraction.x);
    float upper = lerp(comparison.x, comparison.y, fraction.x);
    return lerp(lower, upper, fraction.y);
}
float shadow_bilinear_pcf(
    float2 atlas_texel, float2 receiver_texel, float receiver_depth, float2 gradient, float4 quad_offsets,
    float2 gather_min, float2 gather_max, float atlas_size) {
    float2 gather_texel = shadow_gather_texel(atlas_texel, gather_min, gather_max);
    float4 depths = shadow_image.Gather(shadow_sampler, gather_texel / atlas_size);
    return shadow_compare_gather(depths, atlas_texel, gather_texel, receiver_texel, receiver_depth,
                                 gradient, quad_offsets);
}

// Interleaved gradient noise, advanced per view sample. Used only by the Sun's screen mask,
// whose temporal pass integrates the rotated filter footprints into a smooth edge.
float shadow_noise(float salt) {
    float2 p = pixel_position + float2(5.588238 * float(inx_view_sample_index() & 63u) + salt * 17.0);
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}
// Unit directions for index * 2.39996323 in the Vogel disk. The radius
// still depends on the active tap count and the rotation on the pixel.
static const float2 SHADOW_VOGEL_DIRECTIONS[32] = {
    float2(1.00000000, 0.00000000), float2(-0.737368822, 0.675490379),
    float2(0.0874255449, -0.996171057), float2(0.608439267, 0.793600440),
    float2(-0.984713554, -0.174181595), float2(0.843755186, -0.536728203),
    float2(-0.259603322, 0.965715349), float2(-0.460907787, -0.887448013),
    float2(0.939321518, 0.343037963), float2(-0.924345315, 0.381556928),
    float2(0.423845619, -0.905734420), float2(0.299284130, 0.954164028),
    float2(-0.865212202, -0.501405835), float2(0.976675391, -0.214721262),
    float2(-0.575128019, 0.818063438), float2(-0.128512248, -0.991707921),
    float2(0.764649928, 0.644445896), float2(-0.999145985, 0.0413191020),
    float2(0.708828628, -0.705380738), float2(-0.0461904667, 0.998932660),
    float2(-0.640709758, -0.767783165), float2(0.991069496, 0.133346319),
    float2(-0.820858061, 0.571132302), float2(0.219480991, -0.975616753),
    float2(0.497184396, 0.867644906), float2(-0.952693939, -0.303931266),
    float2(0.907789588, -0.419425935), float2(-0.386057764, 0.922474623),
    float2(-0.338455528, -0.940982401), float2(0.885190964, 0.465227842),
    float2(-0.966969192, 0.254893243), float2(0.540835202, -0.841128588),
};

float2 shadow_rotate_offset(float2 direction, float2 rotation) {
    return float2(direction.x * rotation.x - direction.y * rotation.y,
                  direction.x * rotation.y + direction.y * rotation.x);
}
float2 shadow_vogel_const(int index, int count, float2 rotation, float2 direction) {
    float radius = sqrt((float(index) + 0.5) / float(count));
    return radius * shadow_rotate_offset(direction, rotation);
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
float shadow_disc_pcf<let taps : int>(float2 atlas_uv, float2 receiver_texel, float receiver_depth, float2 gradient,
                                      float4 quad_offsets, float2 gather_min, float2 gather_max, float atlas_size,
                                      float2 radius, float2 rotation) {
    float2 texel = float2(1.0 / atlas_size);
    float visibility = 0.0;
    [unroll] for (int first = 0; first + 3 < taps; first += 4) {
        float2 p0 = (atlas_uv + shadow_vogel_const(first, taps, rotation, SHADOW_VOGEL_DIRECTIONS[first]) * radius * texel) * atlas_size;
        float2 g0 = shadow_gather_texel(p0, gather_min, gather_max);
        float2 p1 = (atlas_uv + shadow_vogel_const(first + 1, taps, rotation, SHADOW_VOGEL_DIRECTIONS[first + 1]) * radius * texel) * atlas_size;
        float2 g1 = shadow_gather_texel(p1, gather_min, gather_max);
        float2 p2 = (atlas_uv + shadow_vogel_const(first + 2, taps, rotation, SHADOW_VOGEL_DIRECTIONS[first + 2]) * radius * texel) * atlas_size;
        float2 g2 = shadow_gather_texel(p2, gather_min, gather_max);
        float2 p3 = (atlas_uv + shadow_vogel_const(first + 3, taps, rotation, SHADOW_VOGEL_DIRECTIONS[first + 3]) * radius * texel) * atlas_size;
        float2 g3 = shadow_gather_texel(p3, gather_min, gather_max);
        float4 d0 = shadow_image.Gather(shadow_sampler, g0 / atlas_size);
        float4 d1 = shadow_image.Gather(shadow_sampler, g1 / atlas_size);
        float4 d2 = shadow_image.Gather(shadow_sampler, g2 / atlas_size);
        float4 d3 = shadow_image.Gather(shadow_sampler, g3 / atlas_size);
        visibility += shadow_compare_gather(d0, p0, g0, receiver_texel, receiver_depth, gradient, quad_offsets);
        visibility += shadow_compare_gather(d1, p1, g1, receiver_texel, receiver_depth, gradient, quad_offsets);
        visibility += shadow_compare_gather(d2, p2, g2, receiver_texel, receiver_depth, gradient, quad_offsets);
        visibility += shadow_compare_gather(d3, p3, g3, receiver_texel, receiver_depth, gradient, quad_offsets);
    }
    [unroll] for (int tap = (taps & ~3); tap < taps; ++tap) {
        float2 offset = shadow_vogel_const(tap, taps, rotation, SHADOW_VOGEL_DIRECTIONS[tap]) * radius * texel;
        visibility += shadow_bilinear_pcf((atlas_uv + offset) * atlas_size, receiver_texel, receiver_depth, gradient,
                                          quad_offsets, gather_min, gather_max, atlas_size);
    }
    return visibility / float(taps);
}

// Correctly rounded sqrt((tap + 0.5) / 32.0), kept separate from the
// direction so the offset rotation retains its original operation order.
static const float SHADOW_WIDE_RADII[32] = {
    0.125000000, 0.216506347, 0.279508501, 0.330718905,
    0.375000000, 0.414578110, 0.450693905, 0.484122932,
    0.515388191, 0.544862390, 0.572821975, 0.599478960,
    0.625000000, 0.649519026, 0.673145592, 0.695970535,
    0.718070328, 0.739510000, 0.760345340, 0.780624747,
    0.800390542, 0.819679797, 0.838525474, 0.856956840,
    0.875000000, 0.892678559, 0.910013735, 0.927024782,
    0.943729281, 0.960143209, 0.976281226, 0.992156744,
};

float2 shadow_wide_texel(float2 center, float2 radius, float radial, float2 direction, float2 rotation) {
    float2 offset = (radial * shadow_rotate_offset(direction, rotation)) * radius;
    return center + offset;
}
float shadow_wide_disc_pcf(float2 receiver_texel, float receiver_depth, float2 gradient, float4 quad_offsets,
                           float2 gather_min, float2 gather_max, float atlas_size, float2 radius, float2 rotation) {
    float inv_atlas_size = 1.0 / atlas_size;
    float visibility = 0.0;
    // Issue independent fetches together. Compare and add in tap order.
    [unroll] for (int first = 0; first < 32; first += 4) {
        float2 p0 = shadow_wide_texel(receiver_texel, radius, SHADOW_WIDE_RADII[first],
                                      SHADOW_VOGEL_DIRECTIONS[first], rotation);
        float2 g0 = shadow_gather_texel(p0, gather_min, gather_max);
        float2 p1 = shadow_wide_texel(receiver_texel, radius, SHADOW_WIDE_RADII[first + 1],
                                      SHADOW_VOGEL_DIRECTIONS[first + 1], rotation);
        float2 g1 = shadow_gather_texel(p1, gather_min, gather_max);
        float2 p2 = shadow_wide_texel(receiver_texel, radius, SHADOW_WIDE_RADII[first + 2],
                                      SHADOW_VOGEL_DIRECTIONS[first + 2], rotation);
        float2 g2 = shadow_gather_texel(p2, gather_min, gather_max);
        float2 p3 = shadow_wide_texel(receiver_texel, radius, SHADOW_WIDE_RADII[first + 3],
                                      SHADOW_VOGEL_DIRECTIONS[first + 3], rotation);
        float2 g3 = shadow_gather_texel(p3, gather_min, gather_max);
        float4 d0 = shadow_image.Gather(shadow_sampler, g0 * inv_atlas_size);
        float4 d1 = shadow_image.Gather(shadow_sampler, g1 * inv_atlas_size);
        float4 d2 = shadow_image.Gather(shadow_sampler, g2 * inv_atlas_size);
        float4 d3 = shadow_image.Gather(shadow_sampler, g3 * inv_atlas_size);
        visibility += shadow_compare_gather(d0, p0, g0, receiver_texel, receiver_depth,
                                             gradient, quad_offsets);
        visibility += shadow_compare_gather(d1, p1, g1, receiver_texel, receiver_depth,
                                             gradient, quad_offsets);
        visibility += shadow_compare_gather(d2, p2, g2, receiver_texel, receiver_depth,
                                             gradient, quad_offsets);
        visibility += shadow_compare_gather(d3, p3, g3, receiver_texel, receiver_depth,
                                             gradient, quad_offsets);
    }
    return visibility * (1.0 / 32.0);
}

// Mean and second moment of the filter taps; x < 0 outside the view.
// temporal: the caller accumulates frames (the Sun's screen mask), so the footprint may be a
// per-pixel rotated disc. Every other caller gets a deterministic spatial filter.
float2 shadow_view_moments<let directional : bool, let temporal : bool = false>(
    uint view_index, float3 world_pos, float3 normal, float4 shadow_params, bool soft_filter, int hard_taps = 4,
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
    // The clamps and receiver-plane corner offsets are shared by all gathers.
    float2 gather_min = (atlas_offset + texel * 0.5) * atlas_size + 0.5;
    float2 gather_max = (atlas_offset + atlas_scale - texel * 0.5) * atlas_size - 0.5;
    float2 receiver_texel = atlas_uv * atlas_size;
    float2 gradient = shadow_params.z * shadow_receiver_gradient(
        shadow_view.view_projection, ndc, normalize(normal), 2.0 * texel / atlas_scale);
    float4 quad_offsets = 0.5 * float4(-gradient.x + gradient.y, gradient.x + gradient.y,
                                      gradient.x - gradient.y, -gradient.x - gradient.y);
    float receiver_depth = ndc.z + shadow_params.y * mad(ndc.z, shadow_view.split_data.z, shadow_view.split_data.w);
    // Hard shadows use exactly one bilinear tap, covering one shadow texel.
    if (!soft_filter) {
        float single = shadow_bilinear_pcf(receiver_texel, receiver_texel, receiver_depth, gradient,
                                           quad_offsets, gather_min, gather_max, atlas_size);
        return float2(single, single * single);
    }
    float2 radius = float2(shadow_view.depth_texel.w);
    // Local lights publish perspective spot or cube views.
    bool orthographic = directional && abs(shadow_view.view_projection[3][3] - 1.0) < 1.0e-4 &&
                        all(abs(shadow_view.view_projection[3].xyz) < float3(1.0e-6));
    float2 texels_per_world = float2(0.0);
    float2 search = float2(0.0);
    float angle = SHADOW_SUN_RADIUS * shadow_view.depth_texel.w;
    if (orthographic) {
        // Percentage-closer soft shadows of a distant disc: the penumbra radius is the
        // blocker distance times the angular radius, independent of the atlas resolution.
        // A round footprint in world space projects to an ellipse in the atlas.
        texels_per_world = (0.5 * atlas_size) * atlas_scale * float2(length(shadow_view.view_projection[0].xyz),
                                                                   length(shadow_view.view_projection[1].xyz));
        search = clamp((angle * SHADOW_BLOCKER_REACH) * texels_per_world, 1.5, 24.0);
    }
    // The temporal footprint rotates each frame; the spatial footprint uses fixed blue noise.
    float2 rotation = temporal ? shadow_rotation(float(view_index)) : shadow_blue_rotation(float(view_index));
    int taps = (temporal && mobile_tier > 0) ? (mobile_tier >= 2 ? 2 : 4) : 8;
    if (orthographic) {
        // The spatial search uses 16 points. The temporal search uses 12, 6 or 4 by tier.
        int search_taps = temporal ? (mobile_tier >= 2 ? 4 : (mobile_tier == 1 ? 6 : 12)) : 16;
        float2 search_rotation = rotation.yx * float2(-1.0, 1.0);
        float separation_sum = 0.0;
        float blockers = 0.0;
        if (temporal) {
            [unroll] for (int first = 0; first < 12; first += 4) {
                if (first < search_taps) {
                    float2 g0 = shadow_gather_texel(receiver_texel + shadow_vogel_const(first, search_taps, search_rotation, SHADOW_VOGEL_DIRECTIONS[first]) * search, gather_min, gather_max);
                    float2 g1 = shadow_gather_texel(receiver_texel + shadow_vogel_const(first + 1, search_taps, search_rotation, SHADOW_VOGEL_DIRECTIONS[first + 1]) * search, gather_min, gather_max);
                    float4 d0 = shadow_image.Gather(shadow_sampler, g0 / atlas_size);
                    float4 d1 = shadow_image.Gather(shadow_sampler, g1 / atlas_size);
                    float4 s0 = d0 - shadow_receiver_quad_depths(g0, receiver_texel, receiver_depth, gradient, quad_offsets);
                    float4 b0 = step(float4(1.0e-6), s0);
                    blockers += dot(b0, float4(1.0));
                    separation_sum += dot(b0, s0);
                    float4 s1 = d1 - shadow_receiver_quad_depths(g1, receiver_texel, receiver_depth, gradient, quad_offsets);
                    float4 b1 = step(float4(1.0e-6), s1);
                    blockers += dot(b1, float4(1.0));
                    separation_sum += dot(b1, s1);
                    if (first + 2 < search_taps) {
                        float2 g2 = shadow_gather_texel(receiver_texel + shadow_vogel_const(first + 2, search_taps, search_rotation, SHADOW_VOGEL_DIRECTIONS[first + 2]) * search, gather_min, gather_max);
                        float2 g3 = shadow_gather_texel(receiver_texel + shadow_vogel_const(first + 3, search_taps, search_rotation, SHADOW_VOGEL_DIRECTIONS[first + 3]) * search, gather_min, gather_max);
                        float4 d2 = shadow_image.Gather(shadow_sampler, g2 / atlas_size);
                        float4 d3 = shadow_image.Gather(shadow_sampler, g3 / atlas_size);
                        float4 s2 = d2 - shadow_receiver_quad_depths(g2, receiver_texel, receiver_depth, gradient, quad_offsets);
                        float4 b2 = step(float4(1.0e-6), s2);
                        blockers += dot(b2, float4(1.0));
                        separation_sum += dot(b2, s2);
                        float4 s3 = d3 - shadow_receiver_quad_depths(g3, receiver_texel, receiver_depth, gradient, quad_offsets);
                        float4 b3 = step(float4(1.0e-6), s3);
                        blockers += dot(b3, float4(1.0));
                        separation_sum += dot(b3, s3);
                    }
                }
            }
        } else {
            [unroll] for (int first = 0; first < 16; first += 4) {
                float2 g0 = shadow_gather_texel(receiver_texel + shadow_vogel_const(first, 16, search_rotation, SHADOW_VOGEL_DIRECTIONS[first]) * search, gather_min, gather_max);
                float2 g1 = shadow_gather_texel(receiver_texel + shadow_vogel_const(first + 1, 16, search_rotation, SHADOW_VOGEL_DIRECTIONS[first + 1]) * search, gather_min, gather_max);
                float2 g2 = shadow_gather_texel(receiver_texel + shadow_vogel_const(first + 2, 16, search_rotation, SHADOW_VOGEL_DIRECTIONS[first + 2]) * search, gather_min, gather_max);
                float2 g3 = shadow_gather_texel(receiver_texel + shadow_vogel_const(first + 3, 16, search_rotation, SHADOW_VOGEL_DIRECTIONS[first + 3]) * search, gather_min, gather_max);
                float4 d0 = shadow_image.Gather(shadow_sampler, g0 / atlas_size);
                float4 d1 = shadow_image.Gather(shadow_sampler, g1 / atlas_size);
                float4 d2 = shadow_image.Gather(shadow_sampler, g2 / atlas_size);
                float4 d3 = shadow_image.Gather(shadow_sampler, g3 / atlas_size);
                float4 s0 = d0 - shadow_receiver_quad_depths(g0, receiver_texel, receiver_depth, gradient, quad_offsets);
                float4 b0 = step(float4(1.0e-6), s0);
                blockers += dot(b0, float4(1.0));
                separation_sum += dot(b0, s0);
                float4 s1 = d1 - shadow_receiver_quad_depths(g1, receiver_texel, receiver_depth, gradient, quad_offsets);
                float4 b1 = step(float4(1.0e-6), s1);
                blockers += dot(b1, float4(1.0));
                separation_sum += dot(b1, s1);
                float4 s2 = d2 - shadow_receiver_quad_depths(g2, receiver_texel, receiver_depth, gradient, quad_offsets);
                float4 b2 = step(float4(1.0e-6), s2);
                blockers += dot(b2, float4(1.0));
                separation_sum += dot(b2, s2);
                float4 s3 = d3 - shadow_receiver_quad_depths(g3, receiver_texel, receiver_depth, gradient, quad_offsets);
                float4 b3 = step(float4(1.0e-6), s3);
                blockers += dot(b3, float4(1.0));
                separation_sum += dot(b3, s3);
            }
        }
        if (blockers < 0.5) return float2(1.0);
        if (blockers > float(search_taps * 4) - 0.5) return float2(0.0);
        float distance = (separation_sum / blockers) * (shadow_view.depth_texel.y - shadow_view.depth_texel.x);
        radius = clamp((distance * angle) * texels_per_world, float2(1.0), search);
    }
    if (!temporal) {
        // Soft: a blue-noise rotated Vogel disc. Tap count grows with the footprint so
        // neighbouring taps stay about one texel apart; the PCSS blocker estimate above is
        // rotated by the same tile so it does not form rings either.
        float max_radius = max(radius.x, radius.y);
        uint atlas_width = uint(atlas_size);
        // Scaling by a power of two commutes with rounding the UV sum. Keep
        // the original normalized arithmetic for other atlas dimensions.
        if (max_radius > 5.0 && (atlas_width & (atlas_width - 1u)) == 0u) {
            float visibility = shadow_wide_disc_pcf(receiver_texel, receiver_depth, gradient, quad_offsets,
                                                    gather_min, gather_max, atlas_size, radius, rotation);
            return float2(visibility, visibility * visibility);
        }
        float visibility = max_radius <= 2.0
                               ? shadow_disc_pcf<12>(atlas_uv, receiver_texel, receiver_depth, gradient,
                                                     quad_offsets, gather_min, gather_max, atlas_size,
                                                     radius, rotation)
                               : (max_radius <= 5.0
                                      ? shadow_disc_pcf<20>(atlas_uv, receiver_texel, receiver_depth, gradient,
                                                            quad_offsets, gather_min, gather_max, atlas_size,
                                                            radius, rotation)
                                      : shadow_disc_pcf<32>(atlas_uv, receiver_texel, receiver_depth, gradient,
                                                            quad_offsets, gather_min, gather_max, atlas_size,
                                                            radius, rotation));
        return float2(visibility, visibility * visibility);
    }
    float sum = 0.0;
    float square = 0.0;
    [unroll] for (int first = 0; first < 8; first += 4) {
        if (first + 3 < taps) {
            float2 p0 = (atlas_uv + shadow_vogel_const(first, taps, rotation, SHADOW_VOGEL_DIRECTIONS[first]) * radius * texel) * atlas_size;
            float2 g0 = shadow_gather_texel(p0, gather_min, gather_max);
            float2 p1 = (atlas_uv + shadow_vogel_const(first + 1, taps, rotation, SHADOW_VOGEL_DIRECTIONS[first + 1]) * radius * texel) * atlas_size;
            float2 g1 = shadow_gather_texel(p1, gather_min, gather_max);
            float2 p2 = (atlas_uv + shadow_vogel_const(first + 2, taps, rotation, SHADOW_VOGEL_DIRECTIONS[first + 2]) * radius * texel) * atlas_size;
            float2 g2 = shadow_gather_texel(p2, gather_min, gather_max);
            float2 p3 = (atlas_uv + shadow_vogel_const(first + 3, taps, rotation, SHADOW_VOGEL_DIRECTIONS[first + 3]) * radius * texel) * atlas_size;
            float2 g3 = shadow_gather_texel(p3, gather_min, gather_max);
            float4 d0 = shadow_image.Gather(shadow_sampler, g0 / atlas_size);
            float4 d1 = shadow_image.Gather(shadow_sampler, g1 / atlas_size);
            float4 d2 = shadow_image.Gather(shadow_sampler, g2 / atlas_size);
            float4 d3 = shadow_image.Gather(shadow_sampler, g3 / atlas_size);
            float v0 = shadow_compare_gather(d0, p0, g0, receiver_texel, receiver_depth, gradient, quad_offsets);
            float v1 = shadow_compare_gather(d1, p1, g1, receiver_texel, receiver_depth, gradient, quad_offsets);
            float v2 = shadow_compare_gather(d2, p2, g2, receiver_texel, receiver_depth, gradient, quad_offsets);
            float v3 = shadow_compare_gather(d3, p3, g3, receiver_texel, receiver_depth, gradient, quad_offsets);
            sum += v0;
            square += v0 * v0;
            sum += v1;
            square += v1 * v1;
            sum += v2;
            square += v2 * v2;
            sum += v3;
            square += v3 * v3;
        }
    }
    if (taps == 2) {
        [unroll] for (int tap = 0; tap < 2; ++tap) {
            float2 offset = shadow_vogel_const(tap, 2, rotation, SHADOW_VOGEL_DIRECTIONS[tap]) * radius * texel;
            float visibility = shadow_bilinear_pcf((atlas_uv + offset) * atlas_size, receiver_texel, receiver_depth, gradient,
                                                   quad_offsets, gather_min, gather_max, atlas_size);
            sum += visibility;
            square += visibility * visibility;
        }
    }
    return float2(sum, square) / float(taps);
}
float try_sample_shadow_view_visibility(uint view_index, float3 world_pos, float3 normal,
                                      float4 shadow_params, bool soft_filter, int hard_taps = 4) {
    return shadow_view_moments<false>(view_index, world_pos, normal, shadow_params, soft_filter, hard_taps).x;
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
float2 directional_view_moments<let temporal : bool = false>(
    uint first_view, uint view_count, float4 shadow_params, float3 world_pos, float3 normal, float view_depth,
    int mobile_tier = 0) {
    uint available_views = lighting.shadow_view_header.x;
    if (view_count == 0u || first_view >= available_views || shadow_params.w < 0.5 || shadow_params.x <= 0.0)
        return float2(1.0);
    view_count = min(view_count, available_views - first_view);
    uint selected = select_directional_view(first_view, view_count, view_depth);
    float keep = shadow_params.x;
    if (selected + 1u >= view_count) {
        InxShadowView last = lighting.shadow_views[first_view + selected];
        // At and beyond this edge the existing far fade makes visibility one.
        if (view_depth >= last.split_data.y) return float2(1.0);
        float fade_width = max((last.split_data.y - last.split_data.x) * 0.1, 0.0001);
        keep *= 1.0 - smoothstep(last.split_data.y - fade_width, last.split_data.y, view_depth);
    }
    bool soft = shadow_params.w > 1.5;
    float2 moments = shadow_view_moments<true, temporal>(first_view + selected, world_pos, normal,
                                                        shadow_params, soft, 4, mobile_tier);
    if (selected + 1u < view_count) {
        // A moving caster can enter the two cascade maps on different texels.
        // Blend their visibility moments on the receiver instead of temporally
        // accumulating a binary choice between disagreeing shadow maps.
        InxShadowView current = lighting.shadow_views[first_view + selected];
        float overlap = max((current.split_data.y - current.split_data.x) * 0.1, 0.0001);
        float blend = smoothstep(0.0, overlap, current.split_data.y - view_depth);
        if (blend < 1.0) {
            float2 next = shadow_view_moments<true, temporal>(first_view + selected + 1u, world_pos, normal,
                                                            shadow_params, soft, 4, mobile_tier);
            if (next.x >= 0.0)
                moments = moments.x >= 0.0 ? lerp(next, moments, blend) : next;
        }
    }
    if (moments.x < 0.0) moments = float2(1.0);
    float mean = 1.0 - keep * (1.0 - moments.x);
    return float2(mean, mean * mean + keep * keep * max(moments.y - moments.x * moments.x, 0.0));
}
float sample_directional_views(uint first_view, uint view_count, float4 shadow_params, float3 world_pos,
                               float3 normal, float view_depth) {
    if (!receives_shadows) return 1.0;
    return directional_view_moments<false>(first_view, view_count, shadow_params, world_pos, normal, view_depth).x;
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
float sample_local_shadow_atlas(uint first_view, uint view_count, uint light_type, float4 shadow_params,
                                float3 light_position, float3 world_pos, float3 normal) {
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
    [unroll] for (int sample_index = 0; sample_index < disk_sample_count; ++sample_index) {
        float2 disk = shadow_vogel_const(sample_index, disk_sample_count, disc_rotation,
                                         SHADOW_VOGEL_DIRECTIONS[sample_index]);
        float3 sample_position = world_pos + (tangent * disk.x + bitangent * disk.y) * radius_world;
        uint face = min(point_shadow_face(sample_position - light_position), view_count - 1u);
        visibility += sample_shadow_view_visibility(first_view + face, sample_position, normal,
                                                  shadow_params, false, 1);
    }
    return lerp(1.0, visibility / float(disk_sample_count), shadow_params.x);
}
float sample_local_shadow(uint first_view, uint view_count, uint light_type, float4 shadow_params,
                          float3 light_position, float3 world_pos, float3 normal) {
    uint available_views = lighting.shadow_view_header.x;
    if (!receives_shadows || view_count == 0u || first_view >= available_views) return 1.0;
    return sample_local_shadow_atlas(first_view, min(view_count, available_views - first_view), light_type,
                                     shadow_params, light_position, world_pos, normal);
}
float sample_directional_shadow(uint index, uint first_view, uint view_count, float4 shadow_params,
                                float3 world_pos, float3 normal, float view_depth) {
    if (!receives_shadows || lighting.shadow_view_header.x == 0u) return 1.0;
    if (index == screen_shadow_directional_index()) {
        float screen = screen_sun_visibility(view_depth);
        if (screen >= 0.0) return screen;
    }
    return sample_directional_views(first_view, view_count, shadow_params, world_pos, normal, view_depth);
}
