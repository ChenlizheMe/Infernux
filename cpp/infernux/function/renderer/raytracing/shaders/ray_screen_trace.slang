import inx_camera;
import inx_frame;
import inx_resource_types;
import inx_ray_traversal;

internal bool inx_inside_screen_ray(float3 ndc)
{
    return all(abs(ndc.xy) < 1.0) && ndc.z > 0.0 && ndc.z <= 1.0;
}

public struct InxScreenDiffuseTrace
{
    public float distance;
    public float2 uv;
    public bool hit;
    // World distance to the last march sample found in front of the depth buffer.
    public float clear;
    // The hit pixel emits: its screen radiance cannot separate emission from reflection.
    public bool emitter;
};

public InxRaySignal inx_reproject_diffuse_radiance(InxScreenDiffuseTrace hit, InxUInt2D reprojection, InxHistory2D history)
{
    uint2 full = inx_image_dimensions(reprojection, 0u);
    uint2 pixel = min(uint2(hit.uv * float2(full)), full - 1u);
    uint2 reproj = reprojection.texture.Load(int3(pixel, 0)).xy;
    if (reproj.y == 0u)
        return (InxRaySignal)0;

    // Check the radiance lookup against the same raster footprint that produced the coverage mask.
    int2 encoded = int2(asint(reproj.x << 16u) >> 16, asint(reproj.x) >> 16);
    float2 delta = float2(encoded) / 32767.0;
    float2 uv = (float2(pixel) + 0.5) / float2(full);
    float2 raster_uv = uv + delta - inx_view_jitter_delta_uv();
    int2 origin = int2(floor(raster_uv * float2(full) - 0.5));
    float2 sample_position = (hit.uv + delta) * float2(full) - float2(origin) - 0.5;
    uint2 nearest = uint2(sample_position >= 0.5);
    uint tap = nearest.x + 2u * nearest.y;
    if ((reproj.y & (1u << tap)) == 0u)
    {
        // Search the other footprint taps by distance to the continuous lookup.
        uint axis = abs(sample_position.x - 0.5) <= abs(sample_position.y - 0.5) ? 1u : 2u;
        uint other = axis ^ 3u;
        uint bits = reproj.y >> (tap ^ axis);
        tap ^= (bits & 1u) != 0u ? axis : (((reproj.y >> (tap ^ other)) & 1u) != 0u ? other : 3u);
    }
    int2 at = origin + int2(tap & 1u, tap >> 1u);
    return {float4(history.texture.Load(int3(at, 0)).rgb, 1.0), uint2(0u, asuint(hit.distance))};
}

internal float inx_load_screen_depth(InxUInt2DGather depths, int2 pixel, int2 extent)
{
    return asfloat(depths.texture.Load(int3(clamp(pixel, int2(0), extent - 1), 0)).x);
}

internal struct InxDiffuseDepthTest
{
    float clearance;
    float penetration;
};

internal InxDiffuseDepthTest inx_diffuse_screen_depth(InxUInt2DGather depths, int2 extent, float4 sample_grid, float3 ndc,
                                             bool orthographic, float eye_offset, bool linear_test)
{
    float2 pixel = ndc.xy * sample_grid.xy + sample_grid.zw;
    float nearest;
    float linear;
    // Gather raw depth bits, then interpolate in shader without a filtering sampler.
    if (linear_test)
    {
        float2 center = pixel - 0.5;
        float2 base = floor(center);
        float2 f = frac(center);
        // Address the middle of the quad so hardware sample precision cannot shift the footprint.
        float2 uv = (base + 1.0) / float2(extent);
        float4 quad = asfloat(depths.texture.GatherRed(depths.sampler, uv));
        float a = quad.w, b = quad.z, c = quad.x, d = quad.y;
        nearest = f.y < 0.5 ? (f.x < 0.5 ? a : b) : (f.x < 0.5 ? c : d);
        linear = lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
    }
    else
    {
        nearest = inx_load_screen_depth(depths, int2(floor(pixel)), extent);
        linear = nearest;
    }
    // The smaller reverse depth maps to the farther eye depth.
    float3 raw_depth = float3(min(nearest, linear), max(nearest, linear), ndc.z);
    float3 depth = orthographic ? 1.0 - raw_depth : rcp(max(raw_depth + eye_offset, 1.0e-12));
    return {depth.x * 1.000002 - depth.z, depth.z - depth.y};
}

internal float3 inx_clip_diffuse_segment(float3 start, float3 delta, float limit)
{
    float3 lower = float3(-1.0, -1.0, 0.0);
    float3 advance = select(delta < 0.0, start - lower, 1.0 - start);
    float3 boundary = select(abs(delta) > 1.0e-10, advance / max(abs(delta), 1.0e-10), float3(1.0e20));
    return start + delta * max(0.0, min(limit, min(boundary.x, min(boundary.y, boundary.z))));
}

internal bool inx_march_diffuse_segment(float3 start, float3 end, InxUInt2DGather depths, int2 extent, float4 sample_grid, float jitter,
                               float thickness, bool orthographic, float eye_offset, bool near_segment,
                               out float3 crossing, out float3 clear)
{
    float2 pixels = (end.xy - start.xy) * sample_grid.xy;
    int count = int(clamp(length(pixels), 2.0, 8.0));
    float stride = rcp(float(count - int(end.z <= 9.5367432e-7)));
    float before = 0.0;
    float clearance = 0.0;
    [loop] for (int i = 0; i < count; ++i)
    {
        float after = (float(i) + jitter) * stride;
        if (!near_segment)
            after *= after;
        after = min(after, 0.99998474);
        let behind = inx_diffuse_screen_depth(depths, extent, sample_grid, lerp(start, end, after),
                                             orthographic, eye_offset, near_segment);
        if (behind.clearance >= 0.0)
        {
            before = after;
            clearance = behind.clearance;
            continue;
        }
        float penetration = behind.penetration;
        float back_clearance = behind.clearance;
        [unroll] for (int j = 0; j < 2; ++j)
        {
            float middle = 0.5 * (before + after);
            let sample = inx_diffuse_screen_depth(depths, extent, sample_grid, lerp(start, end, middle),
                                                 orthographic, eye_offset, near_segment);
            if (sample.clearance < 0.0)
            {
                after = middle;
                back_clearance = sample.clearance;
                penetration = sample.penetration;
            }
            else
            {
                before = middle;
                clearance = sample.clearance;
            }
        }
        float fraction = clearance / (clearance - back_clearance);
        float candidate = lerp(before, after, fraction);
        let sample = inx_diffuse_screen_depth(depths, extent, sample_grid, lerp(start, end, candidate),
                                             orthographic, eye_offset, near_segment);
        if (abs(sample.clearance) < 0.9 * clearance)
        {
            after = candidate;
            back_clearance = sample.clearance;
            penetration = sample.penetration;
        }
        clear = lerp(start, end, before);
        if (penetration < thickness && -back_clearance < thickness)
        {
            crossing = lerp(start, end, after);
            return true;
        }
        crossing = clear;
        return false;
    }
    crossing = clear = lerp(start, end, before);
    return false;
}

public InxScreenDiffuseTrace inx_march_diffuse_screen(TraceRay ray, float4x4 vp, InxUInt2DGather depths,
                                              float4 sample_grid, uint2 pixel, uint frame)
{
    float4 clip = mul(vp, float4(ray.origin, 1.0));
    if (clip.w <= 0.0)
        return (InxScreenDiffuseTrace)0;
    float3 start = clip.xyz / clip.w;
    if (!inx_inside_screen_ray(start))
        return (InxScreenDiffuseTrace)0;
    float4 travel = mul(vp, float4(ray.direction, 0.0));
    float4 probe = clip + 0.5 * travel;
    float w = probe.w >= 0.0 ? max(probe.w, 1.0e-10) : min(probe.w, -1.0e-10);
    float3 near_end = probe.xyz / w;
    // Crossing the eye reverses the projected direction. Crossing a finite far plane only changes depth.
    near_end = start + (near_end - start) * (w < 0.0 ? -1.0 : 1.0);
    near_end = inx_clip_diffuse_segment(start, near_end - start, 1.0);
    float jitter = frac(frac(52.982918 * frac(dot(float2(pixel), float2(0.06711056, 0.00583715)))) +
                        float(frame & 3u) * 0.25);
    // Orthographic device depth is linear over the clip range.
    float range = inx_view.projection_params.y - inx_view.projection_params.x;
    bool orthographic = abs(inx_view.projection[3][3]) > 0.5;
    float depth_units_per_meter = orthographic ? rcp(range) : abs(inx_view.depth_params.z);
    // The finite perspective far plane offsets the reciprocal-depth mapping.
    float eye_offset = inx_view.depth_params.w / inx_view.depth_params.z;
    float thickness = 0.5 * depth_units_per_meter;
    int2 extent = int2(inx_image_dimensions(depths, 0u));
    float3 crossing, clear;
    bool hit = inx_march_diffuse_segment(start, near_end, depths, extent, sample_grid, jitter, thickness,
                                        orthographic, eye_offset, true, crossing, clear);
    if (!hit)
    {
        start = crossing;
        float4 projected = float4(start, 1.0) + travel;
        float denominator = projected.w >= 0.0 ? max(projected.w, 1.0e-10) : min(projected.w, -1.0e-10);
        // Points past the eye project onto the reverse half of the same line.
        float3 far_delta = (projected.xyz / denominator - start) * (denominator < 0.0 ? -1.0 : 1.0);
        float3 far_end = inx_clip_diffuse_segment(start, far_delta, 1.0e20);
        hit = inx_march_diffuse_segment(start, far_end, depths, extent, sample_grid, jitter, thickness,
                                        orthographic, eye_offset, false, crossing, clear);
    }
    float4 cleared = mul(inx_view.inverse_view_projection, float4(clear, 1.0));
    float clear_distance = length(cleared.xyz / cleared.w - ray.origin);
    if (!hit)
        return {0.0, float2(0.0), false, clear_distance, false};

    float4 world = mul(inx_view.inverse_view_projection, float4(crossing, 1.0));
    float distance = length(world.xyz / world.w - ray.origin);
    int2 texel = clamp(int2(floor(crossing.xy * sample_grid.xy + sample_grid.zw)), int2(0), extent - 1);
    uint word = depths.texture.Load(int3(texel, 0)).y;
    bool emitter = (word & (1u << 24u)) != 0u;
    // A ray that passes behind a visible face reaches a hidden surface, such as the
    // underside of a ledge. The visible face's radiance would light that corner.
    int3 bits = int3(uint3(word, word >> 8u, word >> 16u) & 255u);
    float3 facing = float3(bits - (bits >> 7) * 256);
    float3 travel_view = mul(inx_view.view, float4(ray.direction, 0.0)).xyz;
    bool front = dot(facing, travel_view) < 0.02 * 127.0;
    return {min(distance, ray.maximum), saturate(crossing.xy * 0.5 + 0.5),
            front && distance > ray.minimum && distance < ray.maximum, clear_distance, emitter};
}
