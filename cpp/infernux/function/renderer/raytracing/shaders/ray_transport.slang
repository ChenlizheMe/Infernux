import inx_ray_screen_trace;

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

[noinline] bool inx_accept_alpha_clipped_hit(RayPage page, TraceRay ray, RayHit candidate, uint4 header, float lod)
{
    InxSurfaceData surface;
    return inx_evaluate_ray_lit_hit(ray_surface_at_hit_fast(page, ray, candidate), candidate.surface_id, header, lod, surface);
}

struct InxRayLitHitPolicy : RayHitPolicy
{
    float lod;

    bool accepts(RayPage page, TraceRay ray, RayHit candidate)
    {
        uint4 header = inx_ray_material_header(candidate.surface_id);
        if (!inx_ray_has_surface(header.x))
            return header.x != inx_ray_material_excluded;
        if (!(asfloat(header.w) > 0.0))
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
        RaySurfaceHit attributes = ray_surface_at_hit(page, ray, hit);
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

    bool accepts(RayPage page, TraceRay ray, RayHit candidate)
    {
        return inx_buffer_load(records, candidate.surface_id * 3u).w != 0u &&
               material.accepts(page, ray, candidate);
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

[noinline] float3 inx_ray_direct_radiance<let UseDirectionalAtlas : bool>(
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
    float3 total = float3(0.0);
    float3 orientation = float3(0.0);
    uint3 selected = uint3(ray_invalid_index);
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
        float3 weight = abs(shadowed);
        total += weight;
        // A shared random number correlates RGB without changing each channel's selection PDF.
        float replace_u = float(inx_ray_sample_hash(stream ^ 0xc2b2ae35u) >> 8u) * (1.0 / 16777216.0);
        uint key = (index << 2u) | corner;
        bool3 replace = weight > replace_u * total;
        selected = select(replace, uint3(key), selected);
        orientation = select(replace, float3(sign(shadowed)), orientation);
    }
    if (all(selected == uint3(ray_invalid_index)))
        return radiance;
    float3 origin = inx_ray_origin(attributes.position_ws, geometric, attributes.position_error_ws);
    InxRayLitHitPolicy material = {0.0};
    InxRayShadowHitPolicy caster = {records, material};
    // Channels that selected the same light endpoint share one visibility query.
    do
    {
        uint key = selected.x != ray_invalid_index ? selected.x :
                   selected.y != ray_invalid_index ? selected.y : selected.z;
        uint index = key >> 2u;
        InxTransportLight light = inx_transport_light(index, attributes.position_ws, key & 3u);
        float2 atlas = float2(0.0);
        if (UseDirectionalAtlas && light.directional) {
            float depth = mul(inx_view.view, float4(attributes.position_ws, 1.0)).z;
            atlas = inx_secondary_directional_shadow(index, attributes.position_ws, geometric, depth);
        }
        float visibility = atlas.x;
        if (atlas.y < 1.0) {
            TraceRay shadow_ray = inx_ray_light_visibility(origin, light);
            bool visible = shadow_ray.maximum <= 0.0 || trace_visibility(page, shadow_ray, light.layer_mask, caster);
            visibility = lerp(visible ? 1.0 : 0.0, atlas.x, atlas.y);
        }
        bool3 match = selected == uint3(key);
        radiance = select(match, radiance + visibility * total * orientation, radiance);
        selected = select(match, uint3(ray_invalid_index), selected);
    } while (any(selected != uint3(ray_invalid_index)));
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
    sample.attributes = ray_surface_at_hit(page, ray, selection.hit);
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

[noinline] float3 inx_ray_emissive_direct(RayPage page, RaySurfaceHit attributes, InxSurfaceData surface,
    float3 outgoing, float3 geometric, uint seed, float maximum)
{
    let sample = inx_ray_emitter_sample(page, attributes.position_ws, inx_ray_uniform3(seed ^ 0x39aa145du), maximum);
    if (!sample.active || dot(geometric, sample.direction) <= 0.0)
        return float3(0.0);
    float3 normal = normalize(surface.normal_ws);
    float3 response = inx_secondary_projected_bsdf(surface, normal, outgoing, sample.direction);
    if (!inx_ray_emitter_visible(page, inx_ray_origin(attributes.position_ws, geometric,
                                                     attributes.position_error_ws), sample))
        return float3(0.0);
    return sample.emission * response * (1.0 / sample.pdf);
}

InxRaySignal inx_ray_signal_output(float3 signal, uint2 witness)
{
    return {float4(signal, 1.0), witness};
}

// Camera-centered world probe volume. The probe of world cell c lives at texel
// (c.x + c.y * size.x, c.z) modulo the grid in meta, which holds the window
// generation floor(c / size) it was traced for and its age (negative: inside
// geometry), and offset its position inside the cell, in cells (xyz). Irradiance and depth hold an 8x8 tile per probe texel: a 6x6
// octahedral map inside a one-texel border that mirrors the map edges, so bilinear
// sampling never leaves the tile. Irradiance texels hold irradiance / pi around
// their direction; depth texels the mean and mean square hit distance.
struct InxProbeVolume
{
    InxColor2D meta;
    InxColor2D offset;
    InxColor2D irradiance;
    InxColor2D depth;
    float4 grid; // minimum cell of the current window (xyz), cell size (w)
    float4 size; // probe counts (xyz), w > 0 when the volume holds data
};

float2 inx_probe_octahedral(float3 direction)
{
    float3 d = direction / (abs(direction.x) + abs(direction.y) + abs(direction.z));
    float2 p = d.xy;
    if (d.z < 0.0)
        p = (1.0 - abs(d.yx)) * select(p >= 0.0, float2(1.0), float2(-1.0));
    return p * 0.5 + 0.5;
}

// Chebyshev bound on the probe seeing a point at this distance in this direction.
float inx_probe_visibility(InxProbeVolume probes, float2 atlas_uv, float distance)
{
    float2 moments = probes.depth.texture.SampleLevel(probes.depth.sampler, atlas_uv, 0.0).xy;
    if (distance <= moments.x)
        return 1.0;
    float variance = abs(moments.y - moments.x * moments.x) + 1.0e-4;
    float excess = distance - moments.x;
    float bound = variance / (variance + excess * excess);
    return bound * bound * bound;
}

// Exact for cell coordinates far beyond any window; integer % is not floored.
int3 inx_probe_generation(int3 cell, int3 size)
{
    return int3(floor((float3(cell) + 0.5) / float3(size)));
}

// Irradiance / pi at a surface, or -1 when no valid probe surrounds it.
[noinline] float3 inx_probe_irradiance(InxProbeVolume probes, float3 position, float3 normal)
{
    if (!(probes.size.w > 0.0))
        return float3(-1.0);
    int3 size = int3(probes.size.xyz);
    float cell_size = probes.grid.w;
    float3 g = (position + normal * (0.05 * cell_size)) / cell_size - 0.5;
    float3 base = floor(g);
    float3 f = g - base;
    int3 base_cell = int3(base);
    int3 base_local = base_cell - int3(probes.grid.xyz);
    if (any(base_local >= size) || any(base_local < int3(-1)))
        return float3(-1.0);
    // Each axis of the eight corners has only two possible generations.
    int3 generation_lo = inx_probe_generation(base_cell, size);
    int3 generation_hi = inx_probe_generation(base_cell + 1, size);
    float2 atlas_extent = float2(probes.size.x * probes.size.y, probes.size.z) * 8.0;
    float2 irradiance_offset = inx_probe_octahedral(normal) * 6.0;
    float3 sum = float3(0.0);
    float total = 0.0;
    [unroll] for (uint i = 0u; i < 8u; ++i)
    {
        int3 offset = int3(int(i & 1u), int((i >> 1u) & 1u), int((i >> 2u) & 1u));
        int3 cell = base_cell + offset;
        int3 local = base_local + offset;
        if (any(local < int3(0)) || any(local >= size))
            continue;
        int3 generation = select(offset != 0, generation_hi, generation_lo);
        int3 wrapped = cell - generation * size;
        int2 texel = int2(wrapped.x + wrapped.y * size.x, wrapped.z);
        float4 meta = probes.meta.texture.Load(int3(texel, 0));
        if (any(meta.xyz != float3(generation)) || !(meta.w > 0.0))
            continue;
        float3 trilinear = lerp(1.0 - f, f, float3(offset));
        float3 probe = (float3(cell) + 0.5 + probes.offset.texture.Load(int3(texel, 0)).xyz) * cell_size;
        float3 toward = normalize(probe - position);
        // A probe behind the tangent plane cannot stand for light reaching the front:
        // outdoor probes beside a thin wall are far brighter than the room behind it.
        float facing = saturate(dot(toward, normal));
        if (facing <= 0.0)
            continue;
        float3 from_probe = position + normal * (0.05 * cell_size) - probe;
        float distance = length(from_probe);
        float2 tile_start = float2(texel) * 8.0 + 1.0;
        float2 depth_uv = (tile_start + inx_probe_octahedral(from_probe / max(distance, 1.0e-6)) * 6.0) / atlas_extent;
        float visible = inx_probe_visibility(probes, depth_uv, distance);
        float weight = facing * visible;
        // Crush tiny weights so nearly invisible probes cannot tint the result.
        if (weight < 0.2)
            weight *= weight * weight * 25.0;
        weight *= trilinear.x * trilinear.y * trilinear.z;
        sum += weight * probes.irradiance.texture.SampleLevel(probes.irradiance.sampler,
                                                              (tile_start + irradiance_offset) / atlas_extent, 0.0).rgb;
        total += weight;
    }
    return total > 1.0e-3 ? sum / total : float3(-1.0);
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
                                    InxColor2D meta, InxColor2D offset, InxColor2D irradiance, InxColor2D depth,
                                    float4 grid, float4 size, InxBuffer_uint4 records, uint seed)
{
    if (witness.z == ray_invalid_index)
        return float4(0.0);
    if (witness.w == ray_invalid_index)
        return float4(inx_environment_radiance(direction, 6u), 1.0e30);
    RayPage page = ray_page();
    uint surface_id = ray_instance(ray_instance_offset(page, witness.z)).surface_id;
    RayHit hit = {asfloat(distance_bits), asfloat(witness.xy), witness.z, witness.w, 0u, surface_id};
    TraceRay ray = {float3(0.0), 0.0, direction, 100000.0};
    InxProbeVolume probes = {meta, offset, irradiance, depth, grid, size};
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
        float3 bounce = inx_probe_irradiance(probes, attributes.position_ws, normalize(attributes.normal_ws));
        if (bounce.x >= 0.0)
            radiance += surface.albedo * bounce;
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

InxDiffuseIncident inx_screen_diffuse_candidate(TraceRay ray, InxUInt2DGather depths,
                                                float4 sample_grid, InxHistory2D history, InxUInt2D reprojection,
                                                uint index, uint2 pixel, bool temporal, bool emitters,
                                                out float world_minimum)
{
    world_minimum = ray.minimum;
    if (temporal && history.valid)
    {
        float4x4 vp = mul(inx_view.projection, inx_view.view);
        let screen = inx_march_diffuse_screen(ray, vp, depths, sample_grid, pixel, index);
        if (screen.hit && !(emitters && screen.emitter))
        {
            let light = inx_reproject_diffuse_radiance(screen, reprojection, history);
            if (light.radiance.a > 0.0)
                return inx_diffuse_incident_light(light.radiance.rgb, light.witness);
        }
    }
    return (InxDiffuseIncident)0;
}

InxDiffuseIncident inx_shade_diffuse_candidate(RayPage page, TraceRay ray, RayHit hit,
                                                 InxBuffer_uint4 records, uint seed, InxProbeVolume probes,
                                                 bool emitters)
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
        radiance += inx_ray_emissive_direct(page, attributes, surface, -ray.direction, geometric, seed, ray.maximum);
    // Off-screen hits gather further bounces from the world probe volume.
    float3 bounce = inx_probe_irradiance(probes, attributes.position_ws, geometric);
    if (bounce.x >= 0.0)
        radiance += surface.albedo * bounce;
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

InxDiffuseStrategies inx_diffuse_strategies(float3 shading_normal, float4 guide, bool emitters)
{
    InxDiffuseStrategies strategies;
    strategies.normal = shading_normal;
    strategies.emitter = emitters ? 0.25 : 0.0;
    float lobe_exponent = length(guide.xyz);
    float lobe_share = lobe_exponent > 0.0 ? saturate(guide.w) : 0.0;
    strategies.lobe = (1.0 - strategies.emitter) * lobe_share;
    strategies.hemisphere = 1.0 - strategies.emitter - strategies.lobe;
    strategies.axis = lobe_exponent > 0.0 ? guide.xyz / lobe_exponent : shading_normal;
    strategies.exponent = lobe_exponent;
    return strategies;
}

// The sign bit marks a world ray's nonnegative minimum before traversal and
// its first-hit distance afterward. Completed radiance has a nonnegative count.
public static const uint inx_diffuse_world_hit = 0x80000000u;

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
                                                uint2 cell, bool temporal, InxUInt2DGather screen_depth,
                                                float4 sample_grid, InxHistory2D history, InxUInt2D reprojection,
                                                float4 guide)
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
    let strategies = inx_diffuse_strategies(shading_normal, guide, emitters);
    // A failed candidate is a zero sample; the shading normal keeps it in every gather.
    InxRaySignal blocked = inx_ray_signal_output(float3(0.0), uint2(inx_pack_ray_axis(shading_normal), 0u));

    uint branch = inx_ray_sample_hash(index ^ inx_ray_sample_hash(cell.x * 1973u + cell.y * 9277u + 0x68bc21ebu));
    float choice = float(branch >> 8u) * (1.0 / 16777216.0);
    if (choice < strategies.emitter)
    {
        let emitter = inx_ray_emitter_sample(page, origin, inx_ray_uniform3(inx_ray_sample_hash(branch)), 100000.0);
        if (!emitter.active || dot(emitter.direction, geometric_normal) <= 0.0
            || dot(emitter.direction, shading_normal) <= 0.0 || !inx_ray_emitter_visible(page, origin, emitter))
            return inx_finished_diffuse_candidate(blocked);
        float weight = 1.0 / (strategies.directional_pdf(emitter.direction) + strategies.emitter * emitter.pdf);
        float distance = length(emitter.attributes.position_ws - origin);
        return inx_finished_diffuse_candidate(inx_ray_signal_output(max(emitter.emission, 0.0) * weight,
                                              uint2(inx_pack_ray_axis(emitter.direction), asuint(distance))));
    }

    float3 direction = choice < strategies.emitter + strategies.lobe
        ? inx_power_cosine_direction(strategies.axis, strategies.exponent, u)
        : inx_basis_direction(shading_normal, float3(sqrt(max(0.0, 1.0 - u.x * u.x)) * float2(cos(6.28318530718 * u.y),
                                                                                                sin(6.28318530718 * u.y)), u.x));
    if (dot(direction, geometric_normal) <= 0.0 || dot(direction, shading_normal) <= 0.0)
        return inx_finished_diffuse_candidate(blocked);
    uint axis = inx_pack_ray_axis(direction);

    // The camera far plane only limits the screen trace. Allow the world query
    // to see lighting and occluders outside the raster frustum.
    TraceRay ray = {origin, 0.0, direction, 100000.0};
    float world_minimum;
    let screen = inx_screen_diffuse_candidate(ray, screen_depth, sample_grid, history, reprojection,
                                              frame, cell * 2u, temporal, emitters, world_minimum);
    float directional_pdf = strategies.directional_pdf(direction);
    if (screen.valid)
        return inx_finished_diffuse_candidate(inx_weight_diffuse_incident(screen, axis, directional_pdf, emitters,
                                                                          strategies.emitter));
    return {uint4(asuint(direction), asuint(world_minimum) | inx_diffuse_world_hit),
            uint4(asuint(origin), asuint(directional_pdf))};
}

public InxDiffuseCandidate inx_trace_diffuse_world(uint4 candidate, uint4 payload)
{
    if ((candidate.w & inx_diffuse_world_hit) == 0u)
        return {candidate, payload};

    float3 direction = asfloat(candidate.xyz);
    TraceRay ray = {asfloat(payload.xyz), asfloat(candidate.w & ~inx_diffuse_world_hit), direction, 100000.0};
    RayHit hit = inx_trace_lit_closest(ray_page(), ray, 0xffffffffu, 0.0);
    if (hit.triangle_index == ray_invalid_index)
    {
        let sky = inx_diffuse_incident_light(inx_environment_radiance(direction, 6u), uint2(0u));
        bool emitters = ray_has_emissive();
        return inx_finished_diffuse_candidate(inx_weight_diffuse_incident(sky, inx_pack_ray_axis(direction),
                                                                          asfloat(payload.w), emitters,
                                                                          emitters ? 0.25 : 0.0));
    }
    return {uint4(candidate.xyz, asuint(hit.distance) | inx_diffuse_world_hit),
            uint4(asuint(hit.barycentrics), hit.instance_index, hit.triangle_index)};
}

public InxRaySignal inx_ray_diffuse_sample(float3 position, float3 geometric_normal, float3 shading_normal,
                                         uint2 cell, bool temporal, float4 guide, uint4 candidate, uint4 hit_record,
                                         InxBuffer_uint4 records, InxColor2D probe_meta, InxColor2D probe_offset,
                                         InxColor2D probe_irradiance, InxColor2D probe_depth, float4 probe_grid,
                                         float4 probe_size)
{
    RayPage page = ray_page();
    bool emitters = ray_has_emissive();
    let strategies = inx_diffuse_strategies(shading_normal, guide, emitters);
    float3 direction = asfloat(candidate.xyz);
    // The selected direction and hit retain their original binary32 bits.
    // The origin is needed here only for the area-emitter sampling PDF.
    float3 origin = emitters ? inx_ray_origin(position, geometric_normal) : float3(0.0);
    TraceRay ray = {origin, 0.0, direction, 100000.0};
    uint instance_index = hit_record.z;
    uint surface_id = ray_instance(ray_instance_offset(page, instance_index)).surface_id;
    RayHit hit = {asfloat(candidate.w & ~inx_diffuse_world_hit), asfloat(hit_record.xy), instance_index, hit_record.w,
                  0u, surface_id};
    uint frame = temporal ? inx_view_sample_index() : 0u;
    uint index = inx_diffuse_hilbert(cell) + 288u * (frame & 63u);
    InxProbeVolume probes = {probe_meta, probe_offset, probe_irradiance, probe_depth, probe_grid, probe_size};
    let incident = inx_shade_diffuse_candidate(page, ray, hit, records, inx_ray_sample_hash(index), probes, emitters);
    return inx_weight_diffuse_incident(incident, inx_pack_ray_axis(direction), strategies.directional_pdf(direction),
                                      emitters, strategies.emitter);
}
