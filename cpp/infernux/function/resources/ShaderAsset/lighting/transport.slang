float3 sky_gradient(float y, float3 sky, float3 equator, float3 ground) {
    const float SKY_EDGE    = 0.45;
    const float GROUND_EDGE = 0.10;
    const float EQUATOR_STRENGTH = 0.35;
    float t = smoothstep(-GROUND_EDGE, SKY_EDGE, y);
    float3 base = lerp(ground, sky, t);
    float horizon_mask;
    if (y < 0.0) {
        float s = 1.0 - smoothstep(0.0, GROUND_EDGE, -y);
        horizon_mask = s * s;
    } else {
        horizon_mask = 1.0 - smoothstep(0.0, SKY_EDGE, y);
    }
    return lerp(base, equator, horizon_mask * EQUATOR_STRENGTH);
}
float f_schlick(float f0, float f90, float u) {
    float x  = 1.0 - u;
    float x2 = x * x;
    float x5 = x * x2 * x2;
    return (f90 - f0) * x5 + f0;
}
float3 f_schlick(float3 f0, float f90, float u) {
    float x  = 1.0 - u;
    float x2 = x * x;
    float x5 = x * x2 * x2;
    return f0 * (1.0 - x5) + (f90 * x5);
}
float3 f_schlick_roughness(float3 f0, float f90, float u, float perceptual_roughness) {
    float x  = 1.0 - u;
    float x2 = x * x;
    float x5 = x * x2 * x2;
    return f0 + (max(float3(1.0 - perceptual_roughness), f0) - f0) * x5;
}
float dv_smith_joint_ggx(float ndot_h, float ndot_l, float ndot_v, float roughness) {
    float a2 = roughness * roughness;
    float s = inx_ggx_ndf_denominator(ndot_h, a2);
    float lambda_v = ndot_l * inx_ggx_projected_roughness(ndot_v, a2);
    float lambda_l = ndot_v * inx_ggx_projected_roughness(ndot_l, a2);
    return INV_PI * 0.5 * a2 / max(s * s * (lambda_v + lambda_l), FLT_MIN);
}
float disney_diffuse(float ndot_v, float ndot_l, float ldot_v, float perceptual_roughness) {
    float fd90 = 0.5 + (perceptual_roughness + perceptual_roughness * ldot_v);
    float light_scatter = f_schlick(1.0, fd90, ndot_l);
    float view_scatter  = f_schlick(1.0, fd90, ndot_v);
    return INV_PI * (1.0 / 1.03571) * light_scatter * view_scatter;
}
float2 env_brdf_approx(float perceptual_roughness, float ndot_v) {
    float4 c0 = float4(-1.0, -0.0275, -0.572,  0.022);
    float4 c1 = float4( 1.0,  0.0425,  1.04,  -0.04);
    float4 r  = perceptual_roughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * ndot_v)) * r.x + r.y;
    return float2(-1.04, 1.04) * a004 + r.zw;
}
float compute_specular_occlusion(float ndot_v, float ao, float perceptual_roughness) {
    return saturate(pow(ndot_v + ao, exp2(-16.0 * perceptual_roughness - 1.0)) - 1.0 + ao);
}
float horizon_occlusion(float3 R, float3 geom_normal) {
    float horizon = saturate(1.0 + dot(R, geom_normal));
    return horizon * horizon;
}
float calculate_attenuation(float3 atten_params, float distance) {
    float range = max(atten_params.x, 1e-4);
    float d2 = distance * distance;
    float r2 = range * range;
    float ratio2 = d2 / r2;
    float factor = saturate(1.0 - ratio2 * ratio2);
    return (factor * factor) / (d2 + 1.0);
}
float calculate_spot_falloff(float3 light_dir, float3 spot_dir, float inner_angle_cos, float outer_angle_cos) {
    float spot_len2 = max(dot(spot_dir, spot_dir), 1e-8);
    float theta   = dot(light_dir, -spot_dir * rsqrt(spot_len2));
    float epsilon = max(inner_angle_cos - outer_angle_cos, 1e-4);
    return clamp((theta - outer_angle_cos) / epsilon, 0.0, 1.0);
}
float3 evaluate_pbr_light(float3 N, float3 V, float3 L, float3 light_radiance,
                      float3 albedo, float metallic,
                      float roughness, float perceptual_roughness,
                      float3 F0, float f90, float3 energy_compensation,
                      float specular_highlights) {
    float3  half_vec = V + L;
    float half_len2 = dot(half_vec, half_vec);
    float3  H     = (half_len2 > 1e-8) ? half_vec * rsqrt(half_len2) : N;
    float ndot_l = saturate(dot(N, L));
    float ndot_v = saturate(dot(N, V));
    float ndot_h = saturate(dot(N, H));
    float ldot_h = max(dot(L, H), 0.0);
    float ldot_v = max(dot(L, V), 0.0);
    if (ndot_l <= 0.0) return float3(0.0);
    float3  F  = f_schlick(F0, f90, ldot_h);
    float DV = dv_smith_joint_ggx(ndot_h, ndot_l, ndot_v, roughness);
    float3  specular = F * DV;
    specular *= energy_compensation * clamp(specular_highlights, 0.0, 1.0);
    float diffuse_term = disney_diffuse(ndot_v, ndot_l, ldot_v, perceptual_roughness);
    float3  diffuse = albedo * (1.0 - metallic) * diffuse_term;
    return (diffuse + specular) * light_radiance * (ndot_l * PI);
}
public interface IInxLightResponse
{
    float3 evaluate(InxLight light);
};
InxLight inx_light_sample(float3 direction, float3 color, float attenuation, float shadow)
{
    InxLight light;
    light.direction = direction;
    light.color = color;
    light.attenuation = attenuation;
    light.shadow = shadow;
    return light;
}
public struct InxPbrLightResponse : IInxLightResponse
{
    float3 normal;
    float3 view;
    float3 albedo;
    float metallic;
    float roughness;
    float perceptual_roughness;
    float3 f0;
    float f90;
    float3 energy_compensation;
    float specular_highlights;
    public float3 evaluate(InxLight light)
    {
        return evaluate_pbr_light(normal, view, light.direction,
                                  light.color * light.attenuation * light.shadow,
                                  albedo, metallic, roughness, perceptual_roughness,
                                  f0, f90, energy_compensation, specular_highlights);
    }
};
float3 inx_pbr_energy_compensation(float3 f0, float2 environment_brdf)
{
    return 1.0 + f0 * (1.0 / max(environment_brdf.x + environment_brdf.y, 0.001) - 1.0);
}
InxPbrLightResponse inx_pbr_light_response(InxLitScattering scattering, float3 N, float3 V,
                                          float3 energy_compensation, float specular_highlights)
{
    InxPbrLightResponse response;
    response.normal = N;
    response.view = V;
    response.albedo = scattering.albedo;
    response.metallic = scattering.metallic;
    response.roughness = scattering.ggx_alpha;
    response.perceptual_roughness = scattering.perceptual_roughness;
    response.f0 = scattering.f0;
    response.f90 = scattering.f90;
    response.energy_compensation = energy_compensation;
    response.specular_highlights = specular_highlights;
    return response;
}
public InxPbrLightResponse inx_secondary_light_response(InxSurfaceData surface, float3 N, float3 outgoing)
{
    // The ray has a geometric/UV footprint rather than raster normal derivatives.
    let scattering = inx_prepare_lit_scattering(surface.albedo, surface.metallic, surface.smoothness, 0.0);
    float2 brdf = env_brdf_approx(scattering.perceptual_roughness, max(dot(N, outgoing), 0.0));
    return inx_pbr_light_response(scattering, N, outgoing, inx_pbr_energy_compensation(scattering.f0, brdf),
                                  surface.specular_highlights);
}
// Path transport uses f * cos, independently of the analytic lights' pi-scaled convention.
public float3 inx_secondary_projected_bsdf(InxSurfaceData surface, float3 N, float3 outgoing, float3 incoming)
{
    InxPbrLightResponse response = inx_secondary_light_response(surface, N, outgoing);
    return response.evaluate(inx_light_sample(incoming, float3(1.0), 1.0, 1.0)) * INV_PI;
}
float3 rectangle_extent(float4 axis_width) { return normalize(axis_width.xyz) * axis_width.w * 0.5; }
float rectangle_facing(float3 direction, float3 from_light, bool two_sided)
{
    float facing = dot(normalize(direction), normalize(from_light));
    return two_sided ? abs(facing) : max(facing, 0.0);
}
public struct InxTransportLight
{
    public InxLight sample;
    public float3 endpoint;
    public uint layer_mask;
    public float shadow_strength;
    public bool directional;
};
public uint2 inx_transport_light_counts() { return light_counts().xy; }
public InxTransportLight inx_transport_light(uint index, float3 position, uint rectangle_corner)
{
    InxCanonicalLight light = load_light(index);
    InxTransportLight result = (InxTransportLight)0;
    result.layer_mask = (light.metadata.w & 1u) != 0u ? light.metadata.y : 0u;
    result.shadow_strength = light.metadata.z != 0u ? saturate(light.shadow_and_inner_cos.x) : 0.0;
    result.directional = light.metadata.x == 0u;
    float3 radiance = light.color_intensity.rgb * light.color_intensity.w;
    if (result.directional)
    {
        result.sample = inx_light_sample(normalize(-light.direction_outer_cos.xyz), radiance, 1.0, 1.0);
        return result;
    }

    result.endpoint = light.position_range.xyz;
    float emitter_facing = 1.0;
    if (light.metadata.x == 3u)
    {
        emitter_facing = rectangle_facing(light.direction_outer_cos.xyz, position - result.endpoint,
                                          light.direction_outer_cos.w > 0.5);
        // One uniform sample of the same four rectangle locations used by raster lighting.
        float side = (rectangle_corner & 1u) != 0u ? 1.0 : -1.0;
        float height = (rectangle_corner & 2u) != 0u ? 1.0 : -1.0;
        result.endpoint += rectangle_extent(light.area_right_width) * side +
                           rectangle_extent(light.area_up_height) * height;
    }
    float3 to_light = result.endpoint - position;
    float distance = length(to_light);
    if (distance <= 0.00001 || distance >= light.position_range.w || emitter_facing <= 0.0001)
        return result;
    float3 direction = to_light / distance;
    float attenuation = calculate_attenuation(float3(light.position_range.w, 0.0, 0.0), distance) * emitter_facing;
    if (light.metadata.x == 2u)
    {
        float cone = dot(direction, -normalize(light.direction_outer_cos.xyz));
        attenuation *= smoothstep(light.direction_outer_cos.w, light.shadow_and_inner_cos.w, cone);
    }
    result.sample = inx_light_sample(direction, radiance, attenuation, 1.0);
    return result;
}
// The immutable World publication appends four-stratum metadata and normalized CDFs
// after the canonical records. Actual stored differences define every sampled PDF.
public static const uint inx_transport_light_stratum_limit = 4u;
public struct InxTransportLightSelection
{
    public uint index;
    public float inverse_pdf;
};
float transport_light_cdf(uint offset, uint index)
{
    return canonical_lights.Load<float>(offset + index * 4u);
}
public InxTransportLightSelection inx_sample_transport_light(uint count, uint stratum, float u,
    float3 position, float3 geometric_normal, float3 shading_normal, uint layer_mask)
{
    // With one light per stratum the host omits the proposal table altogether.
    if (count <= inx_transport_light_stratum_limit)
        return {stratum, 1.0};
    uint begin = stratum * count / inx_transport_light_stratum_limit;
    uint end = (stratum + 1u) * count / inx_transport_light_stratum_limit;
    uint width = end - begin;
    if (width == 1u)
        return {begin, 1.0};
    uint proposal = 16u + count * 128u;
    uint4 upper = canonical_lights.Load<uint4>(proposal + stratum * 32u + 16u);
    float alpha = 0.0;
    if ((upper.w & 2u) == 0u)
    {
        uint4 lower = canonical_lights.Load<uint4>(proposal + stratum * 32u);
        InxTransportLight dominant = inx_transport_light(lower.w, position, 0u);
        if ((dominant.layer_mask & layer_mask) != 0u &&
            dot(geometric_normal, dominant.sample.direction) > 0.0 &&
            dot(shading_normal, dominant.sample.direction) > 0.0)
        {
            float3 distance = max(max(asfloat(lower.xyz) - position, position - asfloat(upper.xyz)), float3(0.0));
            float attenuation_bound = (upper.w & 1u) != 0u ? 1.0 : 1.0 / (1.0 + dot(distance, distance));
            alpha = 0.5 * saturate(dominant.sample.attenuation / attenuation_bound);
        }
    }
    if (alpha == 0.0)
        return {begin + min(uint(u * float(width)), width - 1u), float(width)};
    uint index;
    uint cdf_offset = proposal + inx_transport_light_stratum_limit * 32u;
    if (u < alpha)
    {
        float v = u / alpha;
        uint low = begin, high = end - 1u;
        while (low < high)
        {
            uint middle = low + (high - low) / 2u;
            if (transport_light_cdf(cdf_offset, middle) > v) high = middle;
            else low = middle + 1u;
        }
        index = low;
    }
    else
        index = begin + min(uint((u - alpha) / (1.0 - alpha) * float(width)), width - 1u);
    float cumulative = transport_light_cdf(cdf_offset, index);
    float previous = index == begin ? 0.0 : transport_light_cdf(cdf_offset, index - 1u);
    float density = (1.0 - alpha) / float(width) + alpha * (cumulative - previous);
    return {index, 1.0 / density};
}
