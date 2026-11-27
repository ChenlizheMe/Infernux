import inx_ray_layout;

// Both buffers use uint4 word offsets. The world page holds the TLAS and any
// deformed BVH2 nodes. Static traversal reads the wide hierarchy in the mesh page.
static const uint ray_leaf_bit = 0x80000000u;
static const uint ray_invalid_index = 0xffffffffu;
// Near-first BVH2 traversal stack capacity; 16 entries bound depth while avoiding VGPR/scratch spill on mobile GPUs.
static const uint ray_stack_capacity = 16u;
static const uint ray_page_ready = 1u;

StructuredBuffer<uint4> world_ray_geometry;
StructuredBuffer<uint4> world_ray_meshes;

struct RayPage
{
    uint root;
    uint top_nodes;
    uint instances;
    uint status;
    uint deformed_nodes;
    uint positions;
    uint triangles;
    uint attributes;
    uint vertex_base;
    uint wide_nodes;
    uint wide_triangles;
};

RayPage ray_page()
{
    uint4 geometry = world_ray_geometry[0];
    uint4 meshes = world_ray_meshes[0];
    uint4 wide = world_ray_meshes[1];
    return {geometry.x, geometry.y, geometry.z, geometry.w, 0u, meshes.y, meshes.z, meshes.w, 0u,
            wide.x, wide.y};
}

struct RayNode
{
    float3 minimum;
    uint first;
    float3 maximum;
    uint second;
};

struct RayInstance
{
    uint root;
    uint surface_id;
    uint layer_mask;
    uint wide_root_and_orientation;
};

struct RayInstanceTransform
{
    float4 x;
    float4 y;
    float4 z;
};

RayNode ray_node(uint nodes, uint index)
{
    uint offset = nodes + 2u * index;
    uint4 low = world_ray_geometry[offset];
    uint4 high = world_ray_geometry[offset + 1u];
    return {asfloat(low.xyz), low.w, asfloat(high.xyz), high.w};
}

uint ray_instance_offset(RayPage page, uint index)
{
    return page.instances + ray_instance_words * index;
}

RayInstance ray_instance(uint offset)
{
    uint4 record = world_ray_geometry[offset + 3u];
    return {record.x, record.y, record.z, record.w};
}

RayInstanceTransform ray_instance_transform(uint offset)
{
    return {asfloat(world_ray_geometry[offset]), asfloat(world_ray_geometry[offset + 1u]),
            asfloat(world_ray_geometry[offset + 2u])};
}

struct TraceRay
{
    float3 origin;
    float minimum;
    float3 direction;
    float maximum;
};

struct RayHit
{
    float distance;
    float2 barycentrics; // Weights of b and c. The weight of a is 1 - b - c.
    uint instance_index; // TLAS instance order. A BLAS can have many different world transforms.
    uint triangle_index;
    uint primitive;
    uint surface_id;
};

interface RayHitPolicy
{
    bool accepts(RayPage page, TraceRay ray, RayHit candidate);
}

struct RayCursor
{
    uint2 pending[ray_stack_capacity]; // Node index and its conservative entry distance.
    uint count;
    uint2 current;
};

// Precompute each axis once in the instance's coordinate system. Keep exactly
// parallel axes explicit so rays in a slab face work the same on WGSL and SPIR-V.
struct RayBoundsQuery
{
    float3 origin;
    float minimum;
    float3 inverse_direction;
    bool3 parallel;
};

RayBoundsQuery ray_bounds_query(TraceRay ray)
{
    // Components below the binary32 normal range cannot reliably be inverted
    // on all targets. Open those slabs conservatively and test the actual triangle.
    bool3 invertible = abs(ray.direction) >= asfloat(0x00800000u);
    float3 inverse = 1.0f / select(invertible, ray.direction, float3(1.0f));
    return {ray.origin, ray.minimum, select(invertible, inverse, float3(0.0f)), ray.direction == float3(0.0f)};
}

bool ray_box_entry(RayBoundsQuery ray, RayNode node, float maximum, out float entry)
{
    const float rounding = 3.57628e-7f;
    float3 a = (node.minimum - ray.origin) * ray.inverse_direction;
    float3 b = (node.maximum - ray.origin) * ray.inverse_direction;
    bool3 open_slab = ray.inverse_direction == float3(0.0f);
    float3 low = select(open_slab, float3(ray.minimum), min(a, b));
    float3 high = select(open_slab, float3(maximum), max(a, b));
    float near_distance = max(ray.minimum, max(low.x, max(low.y, low.z)));
    float far_distance = min(maximum, min(high.x, min(high.y, high.z)));
    entry = max(ray.minimum, near_distance * (near_distance < 0.0f ? 1.0f + rounding : 1.0f - rounding));
    bool3 outside = (ray.origin < node.minimum) | (ray.origin > node.maximum);
    float exit = far_distance * (far_distance < 0.0f ? 1.0f - rounding : 1.0f + rounding);
    return !any(ray.parallel & outside) && entry <= min(maximum, exit);
}

void ray_begin(uint nodes, out RayCursor cursor, RayBoundsQuery ray, uint root, float maximum)
{
    cursor.count = 0u;
    float entry = ray.minimum;
    cursor.current = uint2(ray_invalid_index, asuint(entry));
    if (root != ray_invalid_index && ray_box_entry(ray, ray_node(nodes, root), maximum, entry))
        cursor.current = uint2(root, asuint(entry));
}

uint2 ray_continue(inout RayCursor cursor)
{
    if (cursor.count == 0u)
        return uint2(ray_invalid_index, 0u);
    cursor.count -= 1u;
    return cursor.pending[cursor.count];
}

uint2 ray_next_leaf(uint nodes, inout RayCursor cursor, RayBoundsQuery ray, float maximum)
{
    while (cursor.current.x != ray_invalid_index)
    {
        if (asfloat(cursor.current.y) <= maximum)
        {
            RayNode node = ray_node(nodes, cursor.current.x);
            if ((node.second & ray_leaf_bit) != 0u)
            {
                cursor.current = ray_continue(cursor);
                return uint2(node.first, node.second & ~ray_leaf_bit);
            }

            float left_entry, right_entry;
            bool left = ray_box_entry(ray, ray_node(nodes, node.first), maximum, left_entry);
            bool right = ray_box_entry(ray, ray_node(nodes, node.second), maximum, right_entry);
            uint2 left_record = uint2(node.first, asuint(left_entry));
            uint2 right_record = uint2(node.second, asuint(right_entry));
            if (left && right)
            {
                bool left_first = left_entry <= right_entry;
                if (cursor.count < ray_stack_capacity)
                    cursor.pending[cursor.count++] = left_first ? right_record : left_record;
                cursor.current = left_first ? left_record : right_record;
                continue;
            }
            if (left || right)
            {
                cursor.current = left ? left_record : right_record;
                continue;
            }
        }
        cursor.current = ray_continue(cursor);
    }
    return uint2(0u);
}

struct RayProjection
{
    uint depth_axis;
    float2 shear;
};

// Cyclic permutations preserve edge winding for all three depth axes.
float3 ray_projection_axes(float3 value, uint depth_axis)
{
    switch (depth_axis)
    {
    case 0u:
        return value.yzx;
    case 1u:
        return value.zxy;
    default:
        return value;
    }
}

RayProjection ray_projection(float3 direction)
{
    float3 magnitude = abs(direction);
    float lateral = max(magnitude.x, magnitude.y);
    uint z = lateral > magnitude.z ? (magnitude.x > magnitude.y ? 0u : 1u) : 2u;
    float3 ordered = ray_projection_axes(direction, z);
    return {z, ordered.xy / ordered.z};
}

float2 ray_project_point(float3 point, RayProjection projection)
{
    float3 ordered = ray_projection_axes(point, projection.depth_axis);
    return ordered.xy - projection.shear * ordered.z;
}

// Canonical evaluation makes opposite orders of a shared edge return opposite
// signs even on targets that contract floating point operations.
float ray_edge(float2 a, float2 b)
{
    bool ascending = a.x < b.x || (a.x == b.x && a.y < b.y);
    float2 start = ascending ? a : b;
    float2 end = ascending ? b : a;
    float edge = start.x * end.y - start.y * end.x;
    return all(a == b) ? 0.0f : ascending ? edge : -edge;
}

// Forward-error factor for binary32 arithmetic. Bounds also cover a contracted multiply/add.
float ray_gamma(float operations)
{
    float accumulated = operations * 5.9604644775390625e-8f;
    return accumulated / (1.0f - accumulated);
}

uint4 ray_mesh_word<let Dynamic : bool>(uint offset)
{
    if (Dynamic)
        return world_ray_geometry[offset];
    else
        return world_ray_meshes[offset];
}

bool ray_intersect_deformed_triangle(RayPage page, TraceRay ray, RayProjection projection, uint3 corners,
                                     float maximum, out float distance, out float2 weights)
{
    float3 vertex_a = asfloat(world_ray_geometry[page.positions + corners.x - page.vertex_base].xyz);
    float3 vertex_b = asfloat(world_ray_geometry[page.positions + corners.y - page.vertex_base].xyz);
    float3 vertex_c = asfloat(world_ray_geometry[page.positions + corners.z - page.vertex_base].xyz);
    return ray_intersect_corners(ray, projection, vertex_a, vertex_b, vertex_c, maximum, distance, weights);
}

bool ray_intersect_corners(TraceRay ray, RayProjection projection, float3 vertex_a, float3 vertex_b, float3 vertex_c,
                           float maximum, out float distance, out float2 weights)
{
    float3 local_a = vertex_a - ray.origin;
    float2 a = ray_project_point(local_a, projection);
    float2 b = ray_project_point(vertex_b - ray.origin, projection);
    float2 c = ray_project_point(vertex_c - ray.origin, projection);
    float3 edge = float3(ray_edge(b, c), ray_edge(c, a), ray_edge(a, b));
    float det = edge.x + edge.y + edge.z;
    distance = maximum;
    weights = float2(0.0f);
    if ((any(edge < 0.0f) && any(edge > 0.0f)) || det == 0.0f)
        return false;
    weights = edge.yz / det;

    // The coverage test remains watertight. Compute t from the original plane,
    // avoiding cancellation of large sheared vertex depths on long triangles.
    float3 e1 = vertex_b - vertex_a;
    float3 e2 = vertex_c - vertex_a;
    float3 plane = cross(e1, e2);
    float3 plane_error = ray_gamma(5.0f) * (abs(e1.yzx * e2.zxy) + abs(e1.zxy * e2.yzx));
    float numerator = dot(plane, local_a);
    float denominator = dot(plane, ray.direction);
    float numerator_error = ray_gamma(5.0f) * dot(abs(plane), abs(local_a)) +
                              (1.0f + ray_gamma(3.0f)) * dot(plane_error, abs(local_a));
    float denominator_error = ray_gamma(4.0f) * dot(abs(plane), abs(ray.direction)) +
                                (1.0f + ray_gamma(3.0f)) * dot(plane_error, abs(ray.direction));
    distance = numerator / denominator;
    // A rounded quotient can put an endpoint on the preceding float. Test the
    // original ray interval in the plane equation as well, before accepting it.
    return distance > 0.0f && distance >= ray.minimum && distance <= maximum &&
           abs(numerator) <= abs(denominator) * ray.maximum &&
           abs(numerator) > numerator_error && abs(denominator) > denominator_error;
}

TraceRay ray_to_object(TraceRay ray, RayInstanceTransform inverse)
{
    float4 point = float4(ray.origin, 1.0f);
    float3 direction = ray.direction;
    ray.origin = float3(dot(point, inverse.x), dot(point, inverse.y), dot(point, inverse.z));
    ray.direction = float3(dot(direction, inverse.x.xyz), dot(direction, inverse.y.xyz), dot(direction, inverse.z.xyz));
    return ray;
}

RayPage ray_deformed_page(RayPage page, uint tagged_root)
{
    uint4 layout = world_ray_geometry[tagged_root & 0x7fffffffu];
    page.deformed_nodes = layout.x;
    page.positions = layout.y;
    page.attributes = layout.z;
    page.vertex_base = layout.w;
    return page;
}

[noinline] void trace_deformed_instance<Policy : RayHitPolicy>(
    RayPage page, TraceRay world_ray, TraceRay local_ray, uint instance_index, RayInstance instance,
    bool stop_on_first_hit, Policy policy, inout RayHit hit)
{
    page = ray_deformed_page(page, instance.root);
    RayProjection projection = ray_projection(local_ray.direction);
    RayCursor local;
    RayBoundsQuery local_bounds = ray_bounds_query(local_ray);
    ray_begin(page.deformed_nodes, local, local_bounds, 0u, hit.distance);
    for (;;)
    {
        uint2 span = ray_next_leaf(page.deformed_nodes, local, local_bounds, hit.distance);
        if (span.y == 0u)
            return;
        for (uint primitive = span.x; primitive < span.x + span.y; ++primitive)
        {
            uint4 face = world_ray_meshes[page.triangles + primitive];
            float distance;
            float2 weights;
            if (!ray_intersect_deformed_triangle(page, local_ray, projection, face.xyz, hit.distance, distance, weights))
                continue;
            bool earlier = instance.surface_id < hit.surface_id ||
                           (instance.surface_id == hit.surface_id && face.w < hit.primitive);
            if (distance < hit.distance || earlier)
            {
                RayHit candidate = {distance, weights, instance_index, primitive, face.w, instance.surface_id};
                if (!policy.accepts(page, world_ray, candidate))
                    continue;
                hit = candidate;
                if (stop_on_first_hit)
                    return;
            }
        }
    }
}

// Wide 8-ary BVH pushes at most one sibling-mask word per tree level (8^12 > 6.8e10 leaves).
static const uint ray_wide_stack_capacity = 12u;

// Hit bits of one compressed node: inner children in bits 24-31, permuted by the
// ray octant so the highest bit is the nearest child; leaf triangles in 0-23.
uint ray_wide_hits<let DecodeBounds : bool>(uint4 w0, uint4 w1, uint4 w2, uint4 w3, uint4 w4,
                                           RayBoundsQuery ray, uint octant_inverse, float maximum)
{
    float3 base = asfloat(w0.xyz);
    float3 scale = asfloat(((w0.www >> uint3(0u, 8u, 16u)) & 255u) << 23u);
    // For regular directions, convert the quantization step directly to ray t.
    float3 step = scale * ray.inverse_direction;
    float3 offset = (base - ray.origin) * ray.inverse_direction;
    bool3 negative = ray.inverse_direction < 0.0f;
    uint hits = 0u;
    [unroll] for (uint part = 0u; part < 2u; ++part)
    {
        bool first = part == 0u;
        uint meta = first ? w1.z : w1.w;
        uint inner = (((meta & (meta << 1u)) & 0x10101010u) >> 4u) * 0xffu;
        uint bit_index = (meta ^ (octant_inverse & inner)) & 0x1f1f1f1fu;
        uint child_bits = (meta >> 5u) & 0x07070707u;
        uint3 lower = first ? uint3(w2.x, w2.z, w3.x) : uint3(w2.y, w2.w, w3.y);
        uint3 upper = first ? uint3(w3.z, w4.x, w4.z) : uint3(w3.w, w4.y, w4.w);
        uint3 near_bytes = select(negative, upper, lower);
        uint3 far_bytes = select(negative, lower, upper);
        [unroll] for (uint j = 0u; j < 4u; ++j)
        {
            uint shift = 8u * j;
            bool intersects;
            if (DecodeBounds)
            {
                // Decode the same outward-quantized bounds as the CPU encoder.
                float3 minimum = base + float3((lower >> shift) & 255u) * scale;
                float3 far_corner = base + float3((upper >> shift) & 255u) * scale;
                RayNode child = {minimum, 0u, far_corner, 0u};
                float entry;
                intersects = ray_box_entry(ray, child, maximum, entry);
            }
            else
            {
                float3 near_t = float3((near_bytes >> shift) & 255u) * step + offset;
                float3 far_t = float3((far_bytes >> shift) & 255u) * step + offset;
                float entry = max(max(near_t.x, near_t.y), max(near_t.z, ray.minimum)) * 0.9999996f;
                float exit = min(min(far_t.x, far_t.y), min(far_t.z, maximum)) * 1.0000004f;
                intersects = entry <= exit;
            }
            if (intersects)
                hits |= ((child_bits >> shift) & 7u) << ((bit_index >> shift) & 31u);
        }
    }
    return hits;
}

void trace_instance_wide<Policy : RayHitPolicy>(RayPage page, TraceRay world_ray, TraceRay local_ray, uint instance_index,
                                                RayInstance instance, bool stop_on_first_hit,
                                                Policy policy, inout RayHit hit)
{
    RayProjection projection = ray_projection(local_ray.direction);
    float3 direction = local_ray.direction;
    RayBoundsQuery bounds = ray_bounds_query(local_ray);
    // A surrogate direction can turn a parallel ray on a slab face into a ray that exits at t = 0.
    bool decode_bounds = any(abs(direction) < 1.0e-20f);
    uint octant = (direction.x < 0.0f ? 4u : 0u) | (direction.y < 0.0f ? 2u : 0u) | (direction.z < 0.0f ? 1u : 0u);
    uint octant_inverse = (7u - octant) * 0x01010101u;
    uint2 stack[ray_wide_stack_capacity];
    uint count = 0u;
    uint2 group = uint2(instance.wide_root_and_orientation & ~ray_leaf_bit, ray_leaf_bit);
    for (;;)
    {
        uint2 triangles = uint2(0u);
        if ((group.y & 0xff000000u) != 0u)
        {
            uint bit = firstbithigh(group.y);
            group.y &= ~(1u << bit);
            uint slot = (bit - 24u) ^ (7u - octant);
            uint child = group.x + countbits(group.y & ((1u << slot) - 1u));
            if ((group.y & 0xff000000u) != 0u && count < ray_wide_stack_capacity)
                stack[count++] = group;
            uint node = page.wide_nodes + 5u * child;
            uint4 w0 = world_ray_meshes[node];
            uint4 w1 = world_ray_meshes[node + 1u];
            uint4 w2 = world_ray_meshes[node + 2u];
            uint4 w3 = world_ray_meshes[node + 3u];
            uint4 w4 = world_ray_meshes[node + 4u];
            uint hits;
            [branch] if (decode_bounds)
                hits = ray_wide_hits<true>(w0, w1, w2, w3, w4, bounds, octant_inverse, hit.distance);
            else
                hits = ray_wide_hits<false>(w0, w1, w2, w3, w4, bounds, octant_inverse, hit.distance);
            group = uint2(w1.x, (hits & 0xff000000u) | (w0.w >> 24u));
            triangles = uint2(w1.y, hits & 0x00ffffffu);
        }
        while (triangles.y != 0u)
        {
            uint bit = firstbitlow(triangles.y);
            triangles.y &= triangles.y - 1u;
            uint offset = page.wide_triangles + 3u * (triangles.x + bit);
            uint4 a = world_ray_meshes[offset];
            uint4 b = world_ray_meshes[offset + 1u];
            uint4 c = world_ray_meshes[offset + 2u];
            float distance;
            float2 weights;
            if (!ray_intersect_corners(local_ray, projection, asfloat(a.xyz), asfloat(b.xyz), asfloat(c.xyz),
                                       hit.distance, distance, weights))
                continue;
            bool earlier = instance.surface_id < hit.surface_id ||
                           (instance.surface_id == hit.surface_id && b.w < hit.primitive);
            if (distance < hit.distance || earlier)
            {
                RayHit candidate = {distance, weights, instance_index, a.w, b.w, instance.surface_id};
                if (!policy.accepts(page, world_ray, candidate))
                    continue;
                hit = candidate;
                if (stop_on_first_hit)
                    return;
            }
        }
        if ((group.y & 0xff000000u) == 0u)
        {
            if (count == 0u)
                return;
            group = stack[--count];
        }
    }
}

RayHit trace_ray<Policy : RayHitPolicy>(RayPage page, TraceRay world_ray, uint layer_mask, bool stop_on_first_hit,
                                       Policy policy)
{
    RayHit hit;
    hit.distance = world_ray.maximum;
    hit.barycentrics = float2(0.0f);
    hit.instance_index = ray_invalid_index;
    hit.triangle_index = ray_invalid_index;
    hit.primitive = ray_invalid_index;
    hit.surface_id = ray_invalid_index;

    RayCursor world;
    RayBoundsQuery world_bounds = ray_bounds_query(world_ray);
    ray_begin(page.top_nodes, world, world_bounds, page.root, hit.distance);
    for (;;)
    {
        uint2 leaf = ray_next_leaf(page.top_nodes, world, world_bounds, hit.distance);
        if (leaf.y == 0u)
            return hit;
        for (uint index = leaf.x; index < leaf.x + leaf.y; ++index)
        {
            uint offset = ray_instance_offset(page, index);
            RayInstance instance = ray_instance(offset);
            if ((instance.layer_mask & layer_mask) == 0u)
                continue;

            TraceRay local_ray = ray_to_object(world_ray, ray_instance_transform(offset));
            if ((instance.root & ray_leaf_bit) != 0u)
                trace_deformed_instance(page, world_ray, local_ray, index, instance, stop_on_first_hit, policy, hit);
            else
                trace_instance_wide(page, world_ray, local_ray, index, instance, stop_on_first_hit, policy, hit);
            if (stop_on_first_hit && hit.triangle_index != ray_invalid_index)
                return hit;
        }
    }
}

RayHit trace_closest<Policy : RayHitPolicy>(RayPage page, TraceRay ray, uint layer_mask, Policy policy)
{
    return trace_ray(page, ray, layer_mask, false, policy);
}

bool trace_visibility<Policy : RayHitPolicy>(RayPage page, TraceRay ray, uint layer_mask, Policy policy)
{
    return page.status == ray_page_ready &&
           trace_ray(page, ray, layer_mask, true, policy).triangle_index == ray_invalid_index;
}

struct OpaqueRayHitPolicy : RayHitPolicy
{
    bool accepts(RayPage page, TraceRay ray, RayHit candidate)
    {
        return true;
    }
};

RayHit trace_closest(RayPage page, TraceRay ray, uint layer_mask)
{
    return trace_closest(page, ray, layer_mask, OpaqueRayHitPolicy());
}

bool trace_visibility(RayPage page, TraceRay ray, uint layer_mask)
{
    return trace_visibility(page, ray, layer_mask, OpaqueRayHitPolicy());
}

struct RaySurfaceHit
{
    float3 position_ws;
    float3 position_error_ws;
    float3 geometric_normal_ws; // Triangle winding before any face-forward rule.
    float3 normal_ws;
    float4 tangent_ws;
    float4 color;
    float2 uv0;
    float2 uv1;
    float3 edge_u_ws;
    float3 edge_v_ws;
    float2 edge_u_uv1;
    float2 edge_v_uv1;
    bool front_face;
};

float4 ray_interpolate_attribute<let Dynamic : bool>(RayPage page, uint3 vertices, uint field, float3 weights)
{
    uint3 offset = page.attributes + 4u * (vertices - page.vertex_base) + field;
    return asfloat(ray_mesh_word<Dynamic>(offset.x)) * weights.x +
           asfloat(ray_mesh_word<Dynamic>(offset.y)) * weights.y +
           asfloat(ray_mesh_word<Dynamic>(offset.z)) * weights.z;
}

float3 ray_world_normal(float3 local_normal, RayInstanceTransform inverse)
{
    return local_normal.x * inverse.x.xyz + local_normal.y * inverse.y.xyz + local_normal.z * inverse.z.xyz;
}

float3 ray_surface_normalize(float3 v, float3 fallback)
{
    float length_squared = dot(v, v);
    return length_squared > 0.0f ? v * rsqrt(length_squared) : fallback;
}

float3 ray_transform_columns(float3 v, float3 column0, float3 column1, float3 column2)
{
    return v.x * column0 + v.y * column1 + v.z * column2;
}

float3 ray_corner_direction<let Dynamic : bool>(uint offset, float3 r0, float3 r1, float3 r2, float3 fallback)
{
    float3 v = asfloat(ray_mesh_word<Dynamic>(offset).xyz);
    return ray_surface_normalize(ray_transform_columns(v, r0, r1, r2), fallback);
}

float3 ray_interpolate_direction<let Dynamic : bool>(uint3 offsets, float3 weights, float3 r0, float3 r1, float3 r2, float3 fallback)
{
    float3 a = ray_corner_direction<Dynamic>(offsets.x, r0, r1, r2, fallback);
    float3 b = ray_corner_direction<Dynamic>(offsets.y, r0, r1, r2, fallback);
    float3 c = ray_corner_direction<Dynamic>(offsets.z, r0, r1, r2, fallback);
    return ray_surface_normalize(a * weights.x + b * weights.y + c * weights.z, fallback);
}

// Only called on a valid hit. ComputeErrorBounds can be disabled for alpha-cutout acceptance tests.
RaySurfaceHit ray_surface_at_hit_impl<let Dynamic : bool, let ComputeErrorBounds : bool>(
    RayPage page, TraceRay ray, RayHit hit, uint offset, RayInstance instance)
{
    if (Dynamic)
        page = ray_deformed_page(page, instance.root);
    RayInstanceTransform inverse = ray_instance_transform(offset);
    uint3 vertices = world_ray_meshes[page.triangles + hit.triangle_index].xyz;
    float3 weights = float3(1.0f - hit.barycentrics.x - hit.barycentrics.y, hit.barycentrics);
    float3 a = asfloat(ray_mesh_word<Dynamic>(page.positions + vertices.x - page.vertex_base).xyz);
    float3 b = asfloat(ray_mesh_word<Dynamic>(page.positions + vertices.y - page.vertex_base).xyz);
    float3 c = asfloat(ray_mesh_word<Dynamic>(page.positions + vertices.z - page.vertex_base).xyz);
    float3 local_geometric = cross(b - a, c - a);
    float3 world_geometric = ray_world_normal(local_geometric, inverse);
    float inverse_normal_length = rsqrt(dot(world_geometric, world_geometric));
    float orientation = (instance.wide_root_and_orientation & ray_leaf_bit) != 0u ? -1.0f : 1.0f;
    float3 geometric = world_geometric * (inverse_normal_length * orientation);
    float3 r0 = inverse.x.xyz;
    float3 r1 = inverse.y.xyz;
    float3 r2 = inverse.z.xyz;
    uint3 attributes = page.attributes + 4u * (vertices - page.vertex_base);
    // Raster transforms and normalizes each corner before interpolation.
    float3 normal = ray_interpolate_direction<Dynamic>(attributes + 1u, weights, r0, r1, r2, geometric);

    // Use the original affine rows, rather than numerically inverting the inverse again.
    RayInstanceTransform model = ray_instance_transform(offset + 4u);
    float4 forward_x = model.x;
    float4 forward_y = model.y;
    float4 forward_z = model.z;
    float3 c0 = float3(forward_x.x, forward_y.x, forward_z.x);
    float3 c1 = float3(forward_x.y, forward_y.y, forward_z.y);
    float3 c2 = float3(forward_x.z, forward_y.z, forward_z.z);
    float3 axis = abs(normal.x) < 0.9f ? float3(1.0f, 0.0f, 0.0f) : float3(0.0f, 1.0f, 0.0f);
    float3 fallback = normalize(cross(normal, axis));
    float3 tangent_ws = ray_interpolate_direction<Dynamic>(attributes + 2u, weights,
        c0, c1, c2, fallback);
    uint3 tangent_offsets = attributes + 2u;
    float3 signs = float3(asfloat(ray_mesh_word<Dynamic>(tangent_offsets.x).w),
                          asfloat(ray_mesh_word<Dynamic>(tangent_offsets.y).w),
                          asfloat(ray_mesh_word<Dynamic>(tangent_offsets.z).w));
    float sign = dot(weights, signs) * orientation;
    float4 uv_a = asfloat(ray_mesh_word<Dynamic>(attributes.x));
    float4 uv_b = asfloat(ray_mesh_word<Dynamic>(attributes.y));
    float4 uv_c = asfloat(ray_mesh_word<Dynamic>(attributes.z));
    float4 uv = uv_a * weights.x + uv_b * weights.y + uv_c * weights.z;
    RaySurfaceHit surface;
    float3 edge_u = b - a;
    float3 edge_v = c - a;
    float3 local_position = a + hit.barycentrics.x * edge_u + hit.barycentrics.y * edge_v;
    float4 homogeneous = float4(local_position, 1.0f);
    surface.position_ws = float3(dot(forward_x, homogeneous), dot(forward_y, homogeneous), dot(forward_z, homogeneous));
    if (ComputeErrorBounds)
    {
        float3 local_error = ray_gamma(5.0f) * (abs(a) + abs(hit.barycentrics.x * edge_u) +
                                                abs(hit.barycentrics.y * edge_v)) +
                             ray_gamma(2.0f) * (abs(hit.barycentrics.x) * (abs(a) + abs(b)) +
                                                abs(hit.barycentrics.y) * (abs(a) + abs(c)));
        float3 propagated = abs(c0) * local_error.x + abs(c1) * local_error.y + abs(c2) * local_error.z;
        float3 forward_magnitude = abs(c0) * abs(local_position.x) + abs(c1) * abs(local_position.y) +
                                    abs(c2) * abs(local_position.z) + abs(float3(forward_x.w, forward_y.w, forward_z.w));
        float3 world_error = (1.0f + ray_gamma(5.0f)) * propagated + ray_gamma(5.0f) * forward_magnitude;
        float4 world_position = float4(surface.position_ws, 1.0f);
        float3 round_trip = float3(dot(inverse.x, world_position), dot(inverse.y, world_position),
                                    dot(inverse.z, world_position));
        float3 inverse_magnitude = float3(dot(abs(inverse.x), abs(world_position)),
                                           dot(abs(inverse.y), abs(world_position)),
                                           dot(abs(inverse.z), abs(world_position)));
        float3 inverse_error = (1.0f + ray_gamma(1.0f)) * abs(round_trip - local_position) +
                                ray_gamma(5.0f) * inverse_magnitude;
        float inverse_plane_error = dot(abs(local_geometric), inverse_error) * inverse_normal_length;
        surface.position_error_ws = world_error + abs(geometric) * inverse_plane_error;
    }
    else
    {
        surface.position_error_ws = float3(0.0f);
    }
    surface.geometric_normal_ws = geometric;
    surface.normal_ws = normal;
    surface.tangent_ws = float4(tangent_ws, sign);
    surface.color = ray_interpolate_attribute<Dynamic>(page, vertices, 3u, weights);
    surface.uv0 = uv.xy;
    surface.uv1 = uv.zw;
    surface.edge_u_ws = ray_transform_columns(edge_u, c0, c1, c2);
    surface.edge_v_ws = ray_transform_columns(edge_v, c0, c1, c2);
    surface.edge_u_uv1 = uv_b.zw - uv_a.zw;
    surface.edge_v_uv1 = uv_c.zw - uv_a.zw;
    surface.front_face = dot(ray.direction, geometric) < 0.0f;
    return surface;
}

RaySurfaceHit ray_surface_at_hit(RayPage page, TraceRay ray, RayHit hit)
{
    uint offset = ray_instance_offset(page, hit.instance_index);
    RayInstance instance = ray_instance(offset);
    if ((instance.root & ray_leaf_bit) != 0u)
        return ray_surface_at_hit_impl<true, true>(page, ray, hit, offset, instance);
    return ray_surface_at_hit_impl<false, true>(page, ray, hit, offset, instance);
}

RaySurfaceHit ray_surface_at_hit_fast(RayPage page, TraceRay ray, RayHit hit)
{
    uint offset = ray_instance_offset(page, hit.instance_index);
    RayInstance instance = ray_instance(offset);
    if ((instance.root & ray_leaf_bit) != 0u)
        return ray_surface_at_hit_impl<true, false>(page, ray, hit, offset, instance);
    return ray_surface_at_hit_impl<false, false>(page, ray, hit, offset, instance);
}

struct RayEmissiveSelection
{
    RayHit hit;
    float pmf;
    bool active;
};

float ray_emissive_pmf(uint4 header, uint index)
{
    float previous = index == 0u ? 0.0 : asfloat(world_ray_geometry[header.y + index - 1u].w);
    float current = asfloat(world_ray_geometry[header.y + index].w);
    return 0.5 / float(header.z) + 0.5 * (current - previous);
}

bool ray_has_emissive()
{
    return world_ray_geometry[2u].z != 0u;
}

// The discrete distribution uses a frozen radiance/area proxy. Its uniform
// component keeps support when a GPU-deformed triangle changes its area.
RayEmissiveSelection ray_sample_emissive(RayPage page, float3 uniform)
{
    uint4 header = world_ray_geometry[2u];
    if (header.z == 0u)
        return (RayEmissiveSelection)0;
    uint index;
    if (uniform.x < 0.5)
        index = min(uint(uniform.x * 2.0 * float(header.z)), header.z - 1u);
    else
    {
        float target = uniform.x * 2.0 - 1.0;
        uint first = 0u, count = header.z;
        while (count > 0u)
        {
            uint half = count >> 1u;
            uint middle = first + half;
            if (asfloat(world_ray_geometry[header.y + middle].w) <= target)
            {
                first = middle + 1u;
                count -= half + 1u;
            }
            else
                count = half;
        }
        index = min(first, header.z - 1u);
    }
    uint4 selected = world_ray_geometry[header.y + index];
    float root = sqrt(uniform.y);
    RayHit hit = (RayHit)0;
    hit.barycentrics = float2(1.0 - root, uniform.z * root);
    hit.instance_index = selected.x;
    hit.triangle_index = selected.y;
    hit.primitive = world_ray_meshes[page.triangles + selected.y].w;
    hit.surface_id = selected.z;
    return {hit, ray_emissive_pmf(header, index), ray_instance(ray_instance_offset(page, selected.x)).layer_mask != 0u};
}

float ray_emissive_solid_angle_pdf(float pmf, RaySurfaceHit surface, float3 origin)
{
    float3 delta = surface.position_ws - origin;
    float distance_squared = dot(delta, delta);
    float area = 0.5 * length(cross(surface.edge_u_ws, surface.edge_v_ws));
    float cosine = distance_squared > 0.0 ? abs(dot(surface.geometric_normal_ws, -delta * rsqrt(distance_squared))) : 0.0;
    return area > 0.0 && cosine > 0.0 ? pmf * distance_squared / (area * cosine) : 0.0;
}

// Surface IDs and the packed triangle slice identify the area-sampling path.
// Re-evaluate actual current-pose area below; no stale world-area PDF is stored.
float ray_emissive_pdf(RayHit hit, RaySurfaceHit surface, float3 origin)
{
    uint4 header = world_ray_geometry[2u];
    if (header.z == 0u || hit.surface_id >= header.w)
        return 0.0;
    uint4 range = world_ray_geometry[header.x + hit.surface_id];
    if (range.y == 0u)
        return 0.0;
    uint index = range.x + hit.triangle_index - range.z;
    return ray_emissive_solid_angle_pdf(ray_emissive_pmf(header, index), surface, origin);
}
