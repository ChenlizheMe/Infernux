import inx_camera;
import inx_frame;
import inx_resource_types;
import inx_ray_traversal;

// The authored secondary-surface dispatch is declared by the including material module.
// Matches RayMaterialParticipation in the material table producer.
static const uint inx_ray_material_lit = 1u;
static const uint inx_ray_material_excluded = 2u;
static const uint inx_ray_material_unlit = 3u;

bool inx_ray_has_surface(uint kind)
{
    return kind == inx_ray_material_lit || kind == inx_ray_material_unlit;
}

float3 inx_ray_unlit_radiance(RaySurfaceHit hit, InxSurfaceData surface)
{
    float3 geometric = hit.front_face ? hit.geometric_normal_ws : -hit.geometric_normal_ws;
    let context = inx_shading_context(hit.position_ws, geometric, 0.0, float2(0.0), 0xffffffffu, false, 0.0);
    return inx_ray_unlit_response::shade<false>(surface, context);
}

bool inx_evaluate_ray_lit_hit(RaySurfaceHit attributes, uint surface_id, uint4 header, float lod,
                             out InxSurfaceData surface)
{
    InxMeshInput input = (InxMeshInput)0;
    input.surface_id = surface_id;
    input.position_ws = attributes.position_ws;
    input.normal_ws = attributes.normal_ws;
    input.tangent_ws = attributes.tangent_ws;
    input.color = attributes.color.rgb;
    input.uv0 = attributes.uv0;
    input.uv1 = attributes.uv1;
    input.line_color = float4(1.0);
    InxSecondarySurfaceSampling footprint = {lod, attributes.edge_u_ws, attributes.edge_v_ws,
                                             attributes.edge_u_uv1, attributes.edge_v_uv1};
    InxRayLitSampling sampling = {footprint};
    surface = inx_ray_author_surface(input, header, sampling);
    surface = inx_prepare_surface(surface, input, attributes.front_face);
    return inx_surface_covered(surface, asfloat(header.w));
}

bool inx_evaluate_ray_lit_hit(RaySurfaceHit attributes, uint surface_id, float lod, out InxSurfaceData surface)
{
    return inx_evaluate_ray_lit_hit(attributes, surface_id, inx_ray_material_header(surface_id), lod, surface);
}

[noinline]
bool inx_accept_alpha_clipped_hit(RayPage page, TraceRay ray, RayHit candidate, uint4 header, float lod)
{
    float threshold = asfloat(header.w);
    float alpha = inx_ray_author_alpha(page, ray, candidate, header, lod);
    return !(threshold > 0.0 && alpha < threshold);
}

struct InxRayLitHitPolicy : RayHitPolicy
{
    float lod;

    RayInstanceFilter filter_instance(uint surface_id, uint instance_index)
    {
        uint4 header = inx_ray_material_header(surface_id);
        return {header.x != inx_ray_material_excluded,
                inx_ray_has_surface(header.x) && asfloat(header.w) > 0.0};
    }

    bool accepts(RayPage page, TraceRay ray, RayHit candidate)
    {
        uint4 header = inx_ray_material_header(candidate.surface_id);
        if (!inx_ray_has_surface(header.x) || !(asfloat(header.w) > 0.0))
            return true;
        return inx_accept_alpha_clipped_hit(page, ray, candidate, header, lod);
    }
};

RayHit inx_trace_lit_closest(RayPage page, TraceRay ray, uint layer_mask, float lod)
{
    InxRayLitHitPolicy policy = {lod};
    return trace_closest(page, ray, layer_mask, policy);
}

bool inx_trace_lit_visibility(RayPage page, TraceRay ray, uint layer_mask, float lod)
{
    InxRayLitHitPolicy policy = {lod};
    return trace_visibility(page, ray, layer_mask, policy);
}

public InxRaySurfaceHit inx_world_ray_closest(float3 origin_ws, float3 direction_ws, float min_distance,
                                            float max_distance, uint layer_mask, float lod)
{
    TraceRay ray = {origin_ws, min_distance, direction_ws, max_distance};
    RayPage page = ray_page();
    InxRaySurfaceHit result = (InxRaySurfaceHit)0;
    result.distance = max_distance;
    result.available = page.status == ray_page_ready;
    if (!result.available)
        return result;
    RayHit hit = inx_trace_lit_closest(page, ray, layer_mask, lod);
    if (hit.triangle_index != ray_invalid_index)
    {
        uint4 header = inx_ray_material_header(hit.surface_id);
        if (!inx_ray_has_surface(header.x))
        {
            result.available = false;
            return result;
        }
        result.found = true;
        result.distance = hit.distance;
        RaySurfaceHit attributes = ray_surface_at_hit_fast(page, ray, hit);
        result.position_ws = attributes.position_ws;
        result.surface_id = hit.surface_id;
        inx_evaluate_ray_lit_hit(attributes, hit.surface_id, header, lod, result.surface);
    }
    return result;
}

public bool inx_world_ray_visibility(float3 origin_ws, float3 direction_ws, float min_distance,
                                     float max_distance, uint layer_mask, float lod)
{
    TraceRay ray = {origin_ws, min_distance, direction_ws, max_distance};
    return inx_trace_lit_visibility(ray_page(), ray, layer_mask, lod);
}

uint2 inx_ray_sobol_bits(uint index)
{
    uint x = reversebits(index);
    uint y = x;
    y ^= (y & 0x55555555u) << 1u;
    y ^= (y & 0x33333333u) << 2u;
    y ^= (y & 0x0f0f0f0fu) << 4u;
    y ^= (y & 0x00ff00ffu) << 8u;
    y ^= y << 16u;
    return uint2(x, y);
}

float2 inx_ray_primary_uniform(uint index, uint pixel_seed)
{
    // Sobol dimension 3 (x^2 + x + 1, initial numerators 1, 3) stratifies
    // camera phase. These masks invert its leading three bits for this block.
    // Only the order changes. A surface visible at a single jitter phase
    // still receives directions from the entire hemisphere over time.
    uint phase = (countbits(index & 0x79e79e78u) & 1u)
               | ((countbits(index & 0xa28a28a0u) & 1u) << 1u)
               | ((countbits(index & 0x14514510u) & 1u) << 2u);
    index ^= phase;
    // Two base-2 Sobol dimensions. The second direction matrix is Pascal's triangle mod 2.
    uint2 shift = uint2(inx_ray_sample_hash(pixel_seed), inx_ray_sample_hash(pixel_seed + 1u));
    return float2((inx_ray_sobol_bits(index) ^ shift) >> 8u) * (1.0 / 16777216.0);
}

float inx_ray_offset(float position, float normal)
{
    if (abs(position) < 1.0 / 32.0)
        return position + normal * (1.0 / 65536.0);
    int offset = int(256.0 * normal);
    return asfloat(asint(position) + (position < 0.0 ? -offset : offset));
}

float3 inx_ray_origin(float3 position, float3 normal)
{
    return float3(inx_ray_offset(position.x, normal.x), inx_ray_offset(position.y, normal.y),
                  inx_ray_offset(position.z, normal.z));
}

float inx_ray_round_outside(float position, float displacement)
{
    if (displacement == 0.0)
        return position;
    if (position == 0.0)
        return asfloat(displacement > 0.0 ? 1u : 0x80000001u);
    uint bits = asuint(position);
    return asfloat((position > 0.0) == (displacement > 0.0) ? bits + 1u : bits - 1u);
}

float3 inx_ray_origin(float3 position, float3 normal, float3 error)
{
    float3 displacement = normal * dot(abs(normal), error);
    float3 outside = position + displacement;
    return float3(inx_ray_round_outside(outside.x, displacement.x),
                  inx_ray_round_outside(outside.y, displacement.y),
                  inx_ray_round_outside(outside.z, displacement.z));
}

struct InxRayShadowHitPolicy : RayHitPolicy
{
    InxBuffer_uint4 records;
    InxRayLitHitPolicy material;

    RayInstanceFilter filter_instance(uint surface_id, uint instance_index)
    {
        if (inx_buffer_load(records, surface_id * 3u).w == 0u)
            return {false, false};
        return material.filter_instance(surface_id, instance_index);
    }

    bool accepts(RayPage page, TraceRay ray, RayHit candidate)
    {
        return material.accepts(page, ray, candidate);
    }
};

TraceRay inx_ray_open_segment(float3 origin, float3 delta)
{
    // The endpoint is at t = 1 for every length, including after an instance transform.
    return {origin, 0.0, delta, asfloat(0x3f7fffffu)};
}

TraceRay inx_ray_light_visibility(float3 origin, InxTransportLight light)
{
    if (light.directional)
        return {origin, 0.0, light.sample.direction, 3.402823e38};
    float3 to_light = light.endpoint - origin;
    if (dot(to_light, light.sample.direction) <= 0.0)
        return {origin, 0.0, light.sample.direction, 0.0};
    return inx_ray_open_segment(origin, to_light);
}

float3 inx_ray_direct_radiance<let UseDirectionalAtlas : bool>(
    RayPage page, RaySurfaceHit attributes, InxSurfaceData surface,
    uint4 metadata, InxBuffer_uint4 records, float3 outgoing, uint seed)
{
    uint2 counts = inx_transport_light_counts();
    uint count = counts.x + counts.y;
    if (count == 0u)
        return float3(0.0);
    float3 geometric = attributes.front_face ? attributes.geometric_normal_ws : -attributes.geometric_normal_ws;
    InxPbrLightResponse response = inx_secondary_light_response(surface, surface.normal_ws, outgoing);
    uint strata = min(count, inx_transport_light_stratum_limit);
    float3 radiance = float3(0.0);
    float total_weight = 0.0;
    uint selected = ray_invalid_index;
    float3 selected_shadowed = float3(0.0);
    float selected_weight = 0.0;
    for (uint i = 0u; i < strata; ++i)
    {
        // Each stratum estimates its own sum. Only the shadow-dependent part needs a visibility query.
        uint stream = inx_ray_sample_hash(seed + i);
        float sample_u = float(inx_ray_sample_hash(stream ^ 0x91e10da5u) >> 8u) * (1.0 / 16777216.0);
        InxTransportLightSelection candidate = inx_sample_transport_light(
            count, i, sample_u, attributes.position_ws, geometric, surface.normal_ws, metadata.x);
        uint index = candidate.index;
        uint corner = inx_ray_sample_hash(stream ^ 0x68bc21ebu) & 3u;
        InxTransportLight light = inx_transport_light(index, attributes.position_ws, corner);
        if ((light.layer_mask & metadata.x) == 0u || light.sample.attenuation <= 0.0 ||
            dot(geometric, light.sample.direction) <= 0.0 || dot(surface.normal_ws, light.sample.direction) <= 0.0)
            continue;
        float3 contribution = candidate.inverse_pdf * response.evaluate(light.sample);
        float strength = metadata.z != 0u ? light.shadow_strength : 0.0;
        radiance += (1.0 - strength) * contribution;
        float3 shadowed = strength * contribution;
        float3 abs_shadowed = abs(shadowed);
        float weight = dot(abs_shadowed, float3(0.2126, 0.7152, 0.0722));
        if (weight <= 0.0)
            weight = max(abs_shadowed.x, max(abs_shadowed.y, abs_shadowed.z));
        if (weight <= 0.0)
            continue;
        total_weight += weight;
        // One scalar luminance-weighted reservoir traces at most one shadow ray while keeping all RGB channels unbiased.
        float replace_u = float(inx_ray_sample_hash(stream ^ 0xc2b2ae35u) >> 8u) * (1.0 / 16777216.0);
        if (weight > replace_u * total_weight)
        {
            selected = (index << 2u) | corner;
            selected_shadowed = shadowed;
            selected_weight = weight;
        }
    }
    if (selected == ray_invalid_index || selected_weight <= 0.0)
        return radiance;
    float3 origin = inx_ray_origin(attributes.position_ws, geometric, attributes.position_error_ws);
    InxRayLitHitPolicy material = {0.0};
    InxRayShadowHitPolicy caster = {records, material};
    uint index = selected >> 2u;
    InxTransportLight light = inx_transport_light(index, attributes.position_ws, selected & 3u);
    float2 atlas = float2(0.0);
    if (UseDirectionalAtlas && light.directional) {
        float4 view_clip = mul(inx_view.view_projection, float4(attributes.position_ws, 1.0));
        if (view_clip.w > 0.0 && all(abs(view_clip.xy) <= view_clip.ww)) {
            float depth = mul(inx_view.view, float4(attributes.position_ws, 1.0)).z;
            atlas = inx_secondary_directional_shadow(index, attributes.position_ws, geometric, depth);
        }
    }
    float visibility = atlas.x;
    if (atlas.y < 1.0) {
        TraceRay shadow_ray = inx_ray_light_visibility(origin, light);
        bool visible = shadow_ray.maximum <= 0.0 || trace_visibility(page, shadow_ray, light.layer_mask, caster);
        visibility = lerp(visible ? 1.0 : 0.0, atlas.x, atlas.y);
    }
    radiance += selected_shadowed * (visibility * (total_weight / selected_weight));
    return radiance;
}

struct InxRayEmitterSample
{
    RaySurfaceHit attributes;
    uint2 endpoint;
    float3 direction;
    float3 emission;
    float pdf;
    bool active;
};

InxRayEmitterSample inx_ray_emitter_sample(RayPage page, float3 position, float3 uniform, float maximum)
{
    InxRayEmitterSample sample = (InxRayEmitterSample)0;
    let selection = ray_sample_emissive(page, uniform);
    if (!selection.active)
        return sample;
    sample.endpoint = uint2(selection.hit.instance_index, selection.hit.triangle_index);
    TraceRay ray = {position, 0.0, float3(0.0), maximum};
    sample.attributes = ray_surface_at_hit_fast(page, ray, selection.hit);
    float3 delta = sample.attributes.position_ws - position;
    float distance = length(delta);
    if (!(distance > 0.0 && distance <= maximum))
        return sample;
    sample.direction = delta / distance;
    sample.attributes.front_face = dot(sample.direction, sample.attributes.geometric_normal_ws) < 0.0;
    sample.pdf = ray_emissive_solid_angle_pdf(selection.pmf, sample.attributes, position);
    if (!(sample.pdf > 0.0))
        return sample;
    InxSurfaceData surface;
    if (!inx_evaluate_ray_lit_hit(sample.attributes, selection.hit.surface_id, 0.0, surface))
        return sample;
    sample.emission = inx_ray_participation(selection.hit.surface_id) == inx_ray_material_unlit
        ? inx_ray_unlit_radiance(sample.attributes, surface) : surface.emission;
    sample.active = true;
    return sample;
}

struct InxRayEndpointHitPolicy : RayHitPolicy
{
    uint2 endpoint;

    RayInstanceFilter filter_instance(uint surface_id, uint instance_index)
    {
        InxRayLitHitPolicy material = {0.0};
        RayInstanceFilter filter = material.filter_instance(surface_id, instance_index);
        filter.test_triangles = filter.test_triangles || instance_index == endpoint.x;
        return filter;
    }

    bool accepts(RayPage page, TraceRay ray, RayHit candidate)
    {
        // Rounding can put the sampled triangle just inside the open segment.
        // A straight segment ending on that triangle cannot cross it earlier.
        if (all(uint2(candidate.instance_index, candidate.triangle_index) == endpoint))
            return false;
        InxRayLitHitPolicy material = {0.0};
        return material.accepts(page, ray, candidate);
    }
};

bool inx_ray_emitter_visible(RayPage page, float3 origin, InxRayEmitterSample sample)
{
    float3 segment = sample.attributes.position_ws - origin;
    if (all(segment == float3(0.0)))
        return false;
    InxRayEndpointHitPolicy material = {sample.endpoint};
    return trace_visibility(page, inx_ray_open_segment(origin, segment), 0xffffffffu, material);
}

float3 inx_ray_emissive_direct_impl<let UseRussianRoulette : bool>(
    RayPage page, RaySurfaceHit attributes, InxSurfaceData surface,
    float3 outgoing, float3 geometric, uint seed, float maximum)
{
    let sample = inx_ray_emitter_sample(page, attributes.position_ws, inx_ray_uniform3(seed ^ 0x39aa145du), maximum);
    if (!sample.active || dot(geometric, sample.direction) <= 0.0)
        return float3(0.0);
    float3 normal = normalize(surface.normal_ws);
    float3 response = inx_secondary_projected_bsdf(surface, normal, outgoing, sample.direction);
    if (all(sample.emission * response <= 0.0))
        return float3(0.0);
    float3 unshadowed = sample.emission * response * (1.0 / sample.pdf);
    if (UseRussianRoulette)
    {
        float peak = max(unshadowed.r, max(unshadowed.g, unshadowed.b));
        if (!(peak > 0.0))
            return float3(0.0);
        float survival = min(1.0, peak * 20.0);
        if (survival < 1.0)
        {
            float rr_u = float(inx_ray_sample_hash(seed ^ 0x517cc1b7u) >> 8u) * (1.0 / 16777216.0);
            if (rr_u >= survival)
                return float3(0.0);
            unshadowed *= 1.0 / survival;
        }
    }
    if (!inx_ray_emitter_visible(page, inx_ray_origin(attributes.position_ws, geometric,
                                                     attributes.position_error_ws), sample))
        return float3(0.0);
    return unshadowed;
}

float3 inx_ray_emissive_direct(RayPage page, RaySurfaceHit attributes, InxSurfaceData surface,
    float3 outgoing, float3 geometric, uint seed, float maximum)
{
    return inx_ray_emissive_direct_impl<false>(page, attributes, surface, outgoing, geometric, seed, maximum);
}

InxRaySignal inx_ray_signal_output(float3 signal, uint2 witness)
{
    return {float4(signal, 1.0), witness};
}

public struct InxProbeHit
{
    public uint4 witness;
    public uint distance_bits;
};

public InxProbeHit inx_trace_probe(float3 origin, float3 direction)
{
    RayPage page = ray_page();
    if (page.status != ray_page_ready)
        return {uint4(0u, 0u, ray_invalid_index, 0u), 0u};
    TraceRay ray = {origin, 0.0, direction, 100000.0};
    RayHit hit = inx_trace_lit_closest(page, ray, 0xffffffffu, 0.0);
    if (hit.triangle_index == ray_invalid_index)
        return {uint4(0u, 0u, 0u, ray_invalid_index), 0u};
    return {uint4(asuint(hit.barycentrics), hit.instance_index, hit.triangle_index), asuint(hit.distance)};
}

// The record retains the first hit's binary32 distance and barycentrics. Shading
// uses the original direction and the hit triangle, so it needs no ray origin.
public float4 inx_ray_probe_radiance(float3 direction, uint4 witness, uint distance_bits,
                                    InxBuffer_uint4 records, uint seed)
{
    if (witness.z == ray_invalid_index)
        return float4(0.0);
    if (witness.w == ray_invalid_index)
        return float4(inx_environment_radiance(direction, 6u), 1.0e30);
    RayPage page = ray_page();
    uint surface_id = ray_instance(ray_instance_offset(page, witness.z)).surface_id;
    RayHit hit = {asfloat(distance_bits), asfloat(witness.xy), witness.z, witness.w, 0u, surface_id};
    TraceRay ray = {float3(0.0), 0.0, direction, 100000.0};
    uint4 header = inx_ray_material_header(hit.surface_id);
    if (!inx_ray_has_surface(header.x))
        return float4(0.0, 0.0, 0.0, hit.distance);
    RaySurfaceHit attributes = ray_surface_at_hit(page, ray, hit);
    // The authored normal decides the visible side; triangle winding is not consistent across meshes.
    if (dot(direction, attributes.normal_ws) > 0.0)
        return float4(0.0, 0.0, 0.0, -hit.distance);
    InxSurfaceData surface;
    inx_evaluate_ray_lit_hit(attributes, hit.surface_id, header, 0.0, surface);
    float3 radiance;
    if (header.x == inx_ray_material_unlit)
    {
        radiance = inx_ray_unlit_radiance(attributes, surface);
    }
    else
    {
        surface.smoothness = min(surface.smoothness, 0.2);
        radiance = surface.emission + inx_ray_direct_radiance<true>(page, attributes, surface,
            inx_buffer_load(records, hit.surface_id * 3u), records, -direction, seed);
    }
    float peak = max(radiance.r, max(radiance.g, radiance.b));
    return float4(radiance * min(1.0, 10.0 / max(peak, 1.0e-20)), hit.distance);
}

// Brute-force diffuse path radiance along one ray, for validating the real-time
// estimate: next-event estimation of lights and emitters at every hit, emission
// seen directly only on the first segment, cosine-sampled continuation.
public float4 inx_ray_reference_radiance(float3 origin, float3 direction, InxBuffer_uint4 records, uint seed,
                                         uint bounces)
{
    RayPage page = ray_page();
    if (page.status != ray_page_ready)
        return float4(0.0);
    float3 throughput = float3(1.0);
    float3 total = float3(0.0);
    TraceRay ray = {origin, 0.0, direction, 100000.0};
    uint state = seed;
    for (uint bounce = 0u; bounce < bounces; ++bounce)
    {
        RayHit hit = inx_trace_lit_closest(page, ray, 0xffffffffu, 0.0);
        if (hit.triangle_index == ray_invalid_index)
        {
            total += throughput * inx_environment_radiance(ray.direction, 0u);
            break;
        }
        uint4 header = inx_ray_material_header(hit.surface_id);
        if (!inx_ray_has_surface(header.x))
            break;
        RaySurfaceHit attributes = ray_surface_at_hit(page, ray, hit);
        InxSurfaceData surface;
        inx_evaluate_ray_lit_hit(attributes, hit.surface_id, header, 0.0, surface);
        if (header.x == inx_ray_material_unlit)
        {
            total += throughput * inx_ray_unlit_radiance(attributes, surface);
            break;
        }
        surface.smoothness = min(surface.smoothness, 0.2);
        float3 geometric = attributes.front_face ? attributes.geometric_normal_ws : -attributes.geometric_normal_ws;
        state = inx_ray_sample_hash(state + 0x9e3779b9u);
        float3 light = inx_ray_direct_radiance<true>(page, attributes, surface,
            inx_buffer_load(records, hit.surface_id * 3u), records, -ray.direction, state);
        light += inx_ray_emissive_direct(page, attributes, surface, -ray.direction, geometric, state, ray.maximum);
        if (bounce == 0u)
            light += surface.emission;
        total += throughput * light;
        throughput *= surface.albedo;
        if (max(throughput.r, max(throughput.g, throughput.b)) < 1.0e-3)
            break;

        float3 normal = normalize(attributes.normal_ws);
        if (dot(normal, geometric) < 0.0)
            normal = -normal;
        state = inx_ray_sample_hash(state + 0x7f4a7c15u);
        float u1 = float(state >> 8u) * (1.0 / 16777216.0);
        state = inx_ray_sample_hash(state + 0x2545f491u);
        float u2 = float(state >> 8u) * (1.0 / 16777216.0);
        float radius = sqrt(u1);
        float angle = 6.28318530718 * u2;
        float sign = normal.z >= 0.0 ? 1.0 : -1.0;
        float a = -1.0 / (sign + normal.z);
        float b = normal.x * normal.y * a;
        float3 tangent = float3(1.0 + sign * normal.x * normal.x * a, sign * b, -sign * normal.x);
        float3 bitangent = float3(b, sign + normal.y * normal.y * a, -normal.y);
        float3 next = normal * sqrt(max(0.0, 1.0 - u1)) + (tangent * cos(angle) + bitangent * sin(angle)) * radius;
        if (dot(next, geometric) <= 0.0)
            break;
        ray = {inx_ray_origin(attributes.position_ws, geometric), 0.0, next, 100000.0};
    }
    return float4(total, 1.0);
}

// Incident light along a diffuse ray, split for multiple importance sampling: the
// emission of the surface it reaches, the emitter-sampling PDF of that point, and
// everything else that surface reflects.
struct InxDiffuseIncident
{
    float3 reflected;
    float3 emitted;
    float emitter_pdf;
    uint2 witness;
    bool valid;
};

InxDiffuseIncident inx_diffuse_incident_light(float3 reflected, uint2 witness)
{
    return {reflected, float3(0.0), 0.0, witness, true};
}

InxDiffuseIncident inx_shade_diffuse_candidate(RayPage page, TraceRay ray, RayHit hit,
                                                InxBuffer_uint4 records, uint seed, bool emitters)
{
    uint4 header = inx_ray_material_header(hit.surface_id);
    if (!inx_ray_has_surface(header.x))
        return (InxDiffuseIncident)0;

    RaySurfaceHit attributes = ray_surface_at_hit(page, ray, hit);
    InxSurfaceData surface;
    inx_evaluate_ray_lit_hit(attributes, hit.surface_id, header, 0.0, surface);
    uint2 witness = uint2(hit.surface_id, asuint(hit.distance));
    float emitter_pdf = emitters ? ray_emissive_pdf(hit, attributes, ray.origin) : 0.0;
    if (header.x == inx_ray_material_unlit)
        return {float3(0.0), inx_ray_unlit_radiance(attributes, surface), emitter_pdf, witness, true};

    // The diffuse candidate resolves emission and direct lighting at this hit.
    surface.smoothness = min(surface.smoothness, 0.2);
    float3 geometric = attributes.front_face ? attributes.geometric_normal_ws : -attributes.geometric_normal_ws;
    float3 radiance = inx_ray_direct_radiance<true>(page, attributes, surface,
        inx_buffer_load(records, hit.surface_id * 3u), records, -ray.direction, seed);
    if (emitters)
        radiance += inx_ray_emissive_direct_impl<true>(page, attributes, surface, -ray.direction, geometric, seed, ray.maximum);
    return {radiance, surface.emission, emitter_pdf, witness, true};
}

// The per-view sequence advances over the Hilbert order of each 64x64 ray tile.
uint inx_diffuse_hilbert(uint2 pixel)
{
    uint2 point = pixel & 63u;
    uint index = 0u;
    for (uint step = 32u; step > 0u; step >>= 1u)
    {
        uint2 bits = uint2((point & step) != uint2(0u));
        index += step * step * ((3u * bits.x) ^ bits.y);
        if (bits.y == 0u)
        {
            if (bits.x != 0u)
                point ^= 63u;
            point = point.yx;
        }
    }
    return index;
}

uint inx_pack_ray_axis(float3 direction)
{
    uint3 packed = uint3(clamp(direction, -1.0, 1.0) * 511.0 + 511.5);
    return packed.x | (packed.y << 10u) | (packed.z << 20u);
}

// Local (x, y, z) around a unit axis, z along it.
float3 inx_basis_direction(float3 axis, float3 local)
{
    float flip = axis.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (flip + axis.z);
    float b = axis.x * axis.y * a;
    float3 tangent = float3(1.0 + flip * axis.x * axis.x * a, flip * b, -flip * axis.x);
    float3 bitangent = float3(b, flip + axis.y * axis.y * a, -axis.y);
    return tangent * local.x + bitangent * local.y + axis * local.z;
}

// PDF (k + 1) / (2 pi) * cos(theta)^k around the axis.
float3 inx_power_cosine_direction(float3 axis, float exponent, float2 u)
{
    float cosine = pow(max(u.x, 1.0e-12), 1.0 / (exponent + 1.0));
    float sine = sqrt(max(0.0, 1.0 - cosine * cosine));
    float angle = 6.28318530718 * u.y;
    return inx_basis_direction(axis, float3(sine * cos(angle), sine * sin(angle), cosine));
}

struct InxDiffuseStrategies
{
    float3 normal;
    float3 axis;
    float exponent;
    float hemisphere;
    float lobe;
    float emitter;

    // Mixture density of the two direction strategies. Emission also uses the emitter PDF.
    float directional_pdf(float3 direction)
    {
        float density = dot(direction, normal) > 0.0 ? hemisphere * 0.15915494309 : 0.0;
        if (lobe > 0.0)
            density += lobe * (exponent + 1.0) * 0.15915494309 * pow(max(dot(direction, axis), 0.0), exponent);
        return density;
    }
};

InxRaySignal inx_weight_diffuse_incident(InxDiffuseIncident hit, uint axis, float directional_pdf,
                                        const bool emitters, float emitter_share)
{
    if (!hit.valid)
        return (InxRaySignal)0;

    float3 reflected = max(hit.reflected, 0.0);
    float peak = max(reflected.r, max(reflected.g, reflected.b));
    reflected *= min(1.0, 10.0 / max(peak, 1.0e-20));
    float3 color = reflected / directional_pdf;
    float3 emitted = max(hit.emitted, 0.0);
    if (!emitters)
    {
        // Without emitter sampling, bound rare hits of small bright surfaces as before.
        float glow = max(emitted.r, max(emitted.g, emitted.b));
        emitted *= min(1.0, 10.0 / max(glow, 1.0e-20));
    }
    color += emitted / (directional_pdf + emitter_share * hit.emitter_pdf);
    return {float4(color, 1.0), uint2(axis, hit.witness.y)};
}

InxDiffuseStrategies inx_diffuse_strategies(float3 shading_normal, float4 guide, float emitter_share)
{
    InxDiffuseStrategies strategies;
    strategies.normal = shading_normal;
    strategies.emitter = emitter_share;
    float lobe_exponent = length(guide.xyz);
    float lobe_share = lobe_exponent > 0.0 ? saturate(guide.w) : 0.0;
    strategies.lobe = (1.0 - strategies.emitter) * lobe_share;
    strategies.hemisphere = 1.0 - strategies.emitter - strategies.lobe;
    strategies.axis = lobe_exponent > 0.0 ? guide.xyz / lobe_exponent : shading_normal;
    strategies.exponent = lobe_exponent;
    return strategies;
}

// The sign bit marks a world ray and its first-hit distance after traversal.
// Bit 30 on an untraversed candidate marks an emitter visibility segment deferred
// into the world trace pass so Ray Diffuse Candidates carries zero BVH codegen.
// Completed radiance has a nonnegative count.
public static const uint inx_diffuse_world_hit = 0x80000000u;
static const uint inx_diffuse_emitter_hit = 0x40000000u;

public struct InxDiffuseCandidate
{
    public uint4 ray;
    public uint4 hit;
};

InxDiffuseCandidate inx_finished_diffuse_candidate(InxRaySignal sample)
{
    return {asuint(sample.radiance), uint4(sample.witness, 0u, 0u)};
}

public InxDiffuseCandidate inx_ray_diffuse_sample(float3 position, float3 geometric_normal, float3 shading_normal,
                                                uint2 cell, bool temporal, float4 guide)
{
    RayPage page = ray_page();
    if (page.status != ray_page_ready)
        return (InxDiffuseCandidate)0;
    uint frame = temporal ? inx_view_sample_index() : 0u;
    uint rank = inx_diffuse_hilbert(cell);
    uint index = rank + 288u * (frame & 63u);
    // Fixed-point R2 keeps subpixel precision as the view sample index grows.
    // Offset each trace tile so distant surfaces do not follow the same wave.
    uint2 tile = cell >> 5u;
    uint scramble = inx_ray_sample_hash(tile.x ^ inx_ray_sample_hash(tile.y));
    uint2 point = uint2(0x80000000u) + (rank + 288u * frame) * uint2(3242174889u, 2447445414u);
    point += uint2(scramble, inx_ray_sample_hash(scramble));
    float2 u = (float2(point >> 9u) + 0.5) * (1.0 / 8388608.0);

    float3 origin = inx_ray_origin(position, geometric_normal);

    // One-sample MIS (balance heuristic) of three strategies: uniform hemisphere,
    // a power-cosine lobe toward the dominant light of last frame's estimate here,
    // and emitter sampling. Emission is the only part the emitter strategy covers.
    bool emitters = ray_has_emissive();
    float emitter_share = emitters ? ray_emitter_mis_share(origin) : 0.0;
    let strategies = inx_diffuse_strategies(shading_normal, guide, emitter_share);
    // A failed candidate is a zero sample; the shading normal keeps it in every gather.
    InxRaySignal blocked = inx_ray_signal_output(float3(0.0), uint2(inx_pack_ray_axis(shading_normal), 0u));

    uint branch = inx_ray_sample_hash(index ^ inx_ray_sample_hash(cell.x * 1973u + cell.y * 9277u + 0x68bc21ebu));
    float choice = float(branch >> 8u) * (1.0 / 16777216.0);
    if (choice < strategies.emitter)
    {
        uint emitter_seed = inx_ray_sample_hash(branch);
        let emitter = inx_ray_emitter_sample(page, origin, inx_ray_uniform3(emitter_seed), 100000.0);
        if (!emitter.active || dot(emitter.direction, geometric_normal) <= 0.0
            || dot(emitter.direction, shading_normal) <= 0.0)
            return inx_finished_diffuse_candidate(blocked);
        float weight = 1.0 / (strategies.directional_pdf(emitter.direction) + strategies.emitter * emitter.pdf);
        float3 weighted_emission = max(emitter.emission, 0.0) * weight;
        return {uint4(asuint(origin), inx_diffuse_world_hit | inx_diffuse_emitter_hit |
                                      (inx_pack_ray_axis(shading_normal) & 0x3fffffffu)),
                uint4(asuint(weighted_emission), emitter_seed)};
    }

    float3 direction = choice < strategies.emitter + strategies.lobe
        ? inx_power_cosine_direction(strategies.axis, strategies.exponent, u)
        : inx_basis_direction(shading_normal, float3(sqrt(max(0.0, 1.0 - u.x * u.x)) * float2(cos(6.28318530718 * u.y),
                                                                                                sin(6.28318530718 * u.y)), u.x));
    if (dot(direction, geometric_normal) <= 0.0 || dot(direction, shading_normal) <= 0.0)
        return inx_finished_diffuse_candidate(blocked);
    float directional_pdf = strategies.directional_pdf(direction);
    return {uint4(asuint(direction), inx_diffuse_world_hit),
            uint4(asuint(origin), asuint(directional_pdf))};
}

public InxDiffuseCandidate inx_trace_diffuse_world(uint4 candidate, uint4 payload)
{
    if ((candidate.w & inx_diffuse_world_hit) == 0u)
        return {candidate, payload};

    RayPage page = ray_page();
    if ((candidate.w & inx_diffuse_emitter_hit) != 0u)
    {
        float3 origin = asfloat(candidate.xyz);
        uint blocked_axis = candidate.w & 0x3fffffffu;
        let selection = ray_sample_emissive(page, inx_ray_uniform3(payload.w));
        float3 segment = ray_triangle_position_ws_at_hit(page, selection.hit) - origin;
        InxRayEndpointHitPolicy endpoint_policy = {uint2(selection.hit.instance_index, selection.hit.triangle_index)};
        if (all(segment == float3(0.0)) ||
            !trace_visibility(page, inx_ray_open_segment(origin, segment), 0xffffffffu, endpoint_policy))
            return inx_finished_diffuse_candidate(inx_ray_signal_output(float3(0.0), uint2(blocked_axis, 0u)));
        float distance = length(segment);
        float3 emitter_dir = distance > 0.0 ? (segment / distance) : float3(0.0, 0.0, 1.0);
        return inx_finished_diffuse_candidate(inx_ray_signal_output(asfloat(payload.xyz),
                                              uint2(inx_pack_ray_axis(emitter_dir), asuint(distance))));
    }

    float3 direction = asfloat(candidate.xyz);
    TraceRay ray = {asfloat(payload.xyz), 0.0, direction, 100000.0};
    RayHit hit = inx_trace_lit_closest(page, ray, 0xffffffffu, 0.0);
    if (hit.triangle_index == ray_invalid_index)
    {
        let sky = inx_diffuse_incident_light(inx_environment_radiance(direction, 6u), uint2(0u));
        bool emitters = ray_has_emissive();
        float emitter_share = emitters ? ray_emitter_mis_share(ray.origin) : 0.0;
        return inx_finished_diffuse_candidate(inx_weight_diffuse_incident(sky, inx_pack_ray_axis(direction),
                                                                          asfloat(payload.w), emitters,
                                                                          emitter_share));
    }
    return {uint4(candidate.xyz, asuint(hit.distance) | inx_diffuse_world_hit),
            uint4(asuint(hit.barycentrics), hit.instance_index, hit.triangle_index)};
}

public InxRaySignal inx_ray_diffuse_sample(uint2 cell, bool temporal, uint4 candidate, uint4 hit_record, uint4 proposal,
                                         InxBuffer_uint4 records)
{
    RayPage page = ray_page();
    bool emitters = ray_has_emissive();
    float3 direction = asfloat(candidate.xyz);
    // Use the origin and mixture PDF that generated this ray.
    float3 origin = emitters ? asfloat(proposal.xyz) : float3(0.0);
    TraceRay ray = {origin, 0.0, direction, 100000.0};
    uint instance_index = hit_record.z;
    uint surface_id = ray_instance(ray_instance_offset(page, instance_index)).surface_id;
    RayHit hit = {asfloat(candidate.w & ~inx_diffuse_world_hit), asfloat(hit_record.xy), instance_index, hit_record.w,
                  0u, surface_id};
    uint frame = temporal ? inx_view_sample_index() : 0u;
    uint index = inx_diffuse_hilbert(cell) + 288u * (frame & 63u);
    let incident = inx_shade_diffuse_candidate(page, ray, hit, records, inx_ray_sample_hash(index), emitters);
    float emitter_share = emitters ? ray_emitter_mis_share(origin) : 0.0;
    return inx_weight_diffuse_incident(incident, inx_pack_ray_axis(direction), asfloat(proposal.w),
                                      emitters, emitter_share);
}
