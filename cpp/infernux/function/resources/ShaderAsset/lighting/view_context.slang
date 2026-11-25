struct InxLighting<let tiled_lighting : bool>
{
    uint layer_mask;
    uint light_domain;
    bool receives_shadows;
    float2 pixel_position;
    uint4 inx_forward_plus_tile_header()
    {
        uint4 grid = forward_plus_tile_headers[0];
        uint2 tile = min(uint2(pixel_position) / grid.z, grid.xy - 1u);
        return forward_plus_tile_headers[1u + tile.y * grid.x + tile.x];
    }

float3 sample_ambient_probe(float3 direction) {
    float mode = lighting.ambient_equator_color.a;
    if (mode < 0.5) {
        return lighting.ambient_color.rgb * lighting.ambient_color.a;
    }
    float3 sky     = lighting.ambient_sky_color.rgb * lighting.ambient_sky_color.a;
    float3 equator = lighting.ambient_equator_color.rgb;
    float3 ground  = lighting.ambient_ground_color.rgb * lighting.ambient_ground_color.a;
    return max(sky_gradient(direction.y, sky, equator, ground), float3(0.0));
}
float3 sample_ambient_probe_average() {
    float mode = lighting.ambient_equator_color.a;
    if (mode < 0.5) {
        return lighting.ambient_color.rgb * lighting.ambient_color.a;
    }
    float3 sky     = lighting.ambient_sky_color.rgb * lighting.ambient_sky_color.a;
    float3 equator = lighting.ambient_equator_color.rgb;
    float3 ground  = lighting.ambient_ground_color.rgb * lighting.ambient_ground_color.a;
    return max((sky + equator + ground) * 0.33333333, float3(0.0));
}
float3 sample_ambient_irradiance(float3 direction) {
    float mode = lighting.ambient_equator_color.a;
    if (mode < 0.5) {
        return lighting.ambient_color.rgb * lighting.ambient_color.a;
    }
    float3 sky     = lighting.ambient_sky_color.rgb * lighting.ambient_sky_color.a;
    float3 equator = lighting.ambient_equator_color.rgb;
    float3 ground  = lighting.ambient_ground_color.rgb * lighting.ambient_ground_color.a;
    float y = clamp(direction.y, -1.0, 1.0);
    float3 irradiance = (y >= 0.0) ? lerp(equator, sky, y) : lerp(equator, ground, -y);
    return max(irradiance, float3(0.0));
}
float3 get_specular_ambient_direction(float3 N, float3 V, float perceptual_roughness) {
    float3 R = reflect(-V, N);
    float roughness = perceptual_roughness * perceptual_roughness;
    float lerp_factor = (1.0 - roughness) * (sqrt(1.0 - roughness) + roughness);
    return normalize(lerp(N, R, saturate(lerp_factor)));
}
