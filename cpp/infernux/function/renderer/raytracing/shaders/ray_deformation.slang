import inx_ray_layout;

// The bound stream is the raster World's canonical vertices or frozen model
// matrices. The topology plan maps that stream into a private ray page.
StructuredBuffer<uint> vertex_source;
StructuredBuffer<uint> deformation_plan;
StructuredBuffer<uint4> mesh_page;
RWStructuredBuffer<uint4> geometry_page;
StructuredBuffer<float4> skin_palette;

struct RefitParameters
{
    uint4 work; // mode, count, compact-to-source offset, node-list/palette/model-pair offset
    uint4 destination; // nodes (mode 6: first bound model), positions, attributes, mesh vertex base
    uint4 mesh; // static BLAS root, TLAS node offset or bone count, TLAS instance offset, first invocation
};

INX_ROOT_CONSTANTS ConstantBuffer<RefitParameters> pc;

float3 position_at(uint vertex)
{
    return asfloat(geometry_page[pc.destination.y + vertex - pc.destination.w].xyz);
}

void write_bounds(uint offset, float3 minimum, float3 maximum)
{
    uint4 low = geometry_page[offset];
    uint4 high = geometry_page[offset + 1u];
    geometry_page[offset] = uint4(asuint(minimum), low.w);
    geometry_page[offset + 1u] = uint4(asuint(maximum), high.w);
}

void merge_children(uint nodes, uint index, bool instance_tree)
{
    uint offset = nodes + 2u * index;
    uint a, b;
    if (instance_tree)
    {
        a = geometry_page[offset].w;
        b = geometry_page[offset + 1u].w;
    }
    else
    {
        uint source = mesh_page[0].x + 2u * (pc.mesh.x + index);
        a = mesh_page[source].w - pc.mesh.x;
        b = mesh_page[source + 1u].w - pc.mesh.x;
        geometry_page[offset].w = a;
        geometry_page[offset + 1u].w = b;
    }
    float3 low = min(asfloat(geometry_page[nodes + 2u * a].xyz),
                     asfloat(geometry_page[nodes + 2u * b].xyz));
    float3 high = max(asfloat(geometry_page[nodes + 2u * a + 1u].xyz),
                      asfloat(geometry_page[nodes + 2u * b + 1u].xyz));
    write_bounds(offset, low, high);
}

float3 skin_column(uint4 offsets, float4 weights, uint column)
{
    return weights.x * skin_palette[offsets.x + column].xyz +
           weights.y * skin_palette[offsets.y + column].xyz +
           weights.z * skin_palette[offsets.z + column].xyz +
           weights.w * skin_palette[offsets.w + column].xyz;
}

float4 model_column(uint offset)
{
    return asfloat(uint4(vertex_source[offset], vertex_source[offset + 1u],
                         vertex_source[offset + 2u], vertex_source[offset + 3u]));
}

float column_scale(float3 column)
{
    // An exact power of two keeps cofactors in range for very different axis scales.
    float3 magnitude = abs(column);
    uint exponent = asuint(max(magnitude.x, max(magnitude.y, magnitude.z))) & 0x7f800000u;
    return asfloat(max(exponent, 0x00800000u));
}

void refit_model_instance(uint row)
{
    uint pair = pc.work.w + 2u * row;
    uint model = 16u * (deformation_plan[pair] + pc.destination.y - pc.destination.x);
    uint instance = pc.mesh.z + ray_instance_words * deformation_plan[pair + 1u];
    float4 col0 = model_column(model);
    float4 col1 = model_column(model + 4u);
    float4 col2 = model_column(model + 8u);
    float4 translation = model_column(model + 12u);
    bool affine = all(float4(col0.w, col1.w, col2.w, translation.w) == float4(0, 0, 0, 1));
    float3 scales = float3(column_scale(col0.xyz), column_scale(col1.xyz), column_scale(col2.xyz));
    float3 a = col0.xyz / scales.x;
    float3 b = col1.xyz / scales.y;
    float3 c = col2.xyz / scales.z;
    float3 cof0 = cross(b, c);
    float det = dot(a, cof0);
    // Bound cancellation in the scalar triple product before trusting its sign.
    float volume_sum = dot(abs(a), abs(b.yzx * c.zxy) + abs(b.zxy * c.yzx));
    if (!affine || !isfinite(det) || abs(det) <= 4.0e-7f * volume_sum)
    {
        geometry_page[instance + 3u].z = 0u;
        return;
    }
    float3 inv0 = (cof0 / det) / scales.x;
    float3 inv1 = (cross(c, a) / det) / scales.y;
    float3 inv2 = (cross(a, b) / det) / scales.z;
    float4 r0 = float4(inv0, -dot(inv0, translation.xyz));
    float4 r1 = float4(inv1, -dot(inv1, translation.xyz));
    float4 r2 = float4(inv2, -dot(inv2, translation.xyz));
    if (!(all(isfinite(r0)) && all(isfinite(r1)) && all(isfinite(r2))))
    {
        // Traversal checks this private page's layer mask before reading its transforms.
        geometry_page[instance + 3u].z = 0u;
        return;
    }
    geometry_page[instance] = asuint(r0);
    geometry_page[instance + 1u] = asuint(r1);
    geometry_page[instance + 2u] = asuint(r2);
    uint wide_root = geometry_page[instance + 3u].w & 0x7fffffffu;
    geometry_page[instance + 3u].w = wide_root | (det < 0.0f ? 0x80000000u : 0u);
    geometry_page[instance + 4u] = asuint(float4(col0.x, col1.x, col2.x, translation.x));
    geometry_page[instance + 5u] = asuint(float4(col0.y, col1.y, col2.y, translation.y));
    geometry_page[instance + 6u] = asuint(float4(col0.z, col1.z, col2.z, translation.z));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void refit_geometry(uint3 thread : SV_DispatchThreadID)
{
    uint row = thread.x + pc.mesh.w;
    if (row >= pc.work.y)
        return;
    uint mode = pc.work.x;
    if (mode == 6u)
    {
        refit_model_instance(row);
        return;
    }
    if (mode == 0u || mode == 5u)
    {
        uint source = 25u * deformation_plan[pc.work.z + row];
        float3 position = asfloat(uint3(vertex_source[source], vertex_source[source + 1u], vertex_source[source + 2u]));
        float3 normal = asfloat(uint3(vertex_source[source + 3u], vertex_source[source + 4u], vertex_source[source + 5u]));
        float4 tangent = asfloat(uint4(vertex_source[source + 6u], vertex_source[source + 7u],
                                       vertex_source[source + 8u], vertex_source[source + 9u]));
        if (mode == 5u && vertex_source[source + 20u] != 0x4C494E45u)
        {
            uint4 bones = uint4(vertex_source[source + 17u], vertex_source[source + 18u],
                               vertex_source[source + 19u], vertex_source[source + 20u]);
            uint4 offsets = 4u * (pc.work.w + min(bones, pc.mesh.y - 1u));
            float4 weights = asfloat(uint4(vertex_source[source + 21u], vertex_source[source + 22u],
                                           vertex_source[source + 23u], vertex_source[source + 24u]));
            float3 a = skin_column(offsets, weights, 0u);
            float3 b = skin_column(offsets, weights, 1u);
            float3 c = skin_column(offsets, weights, 2u);
            float3 n0 = cross(b, c), n1 = cross(c, a), n2 = cross(a, b);
            float orientation = sign(dot(a, n0));
            position = a * position.x + b * position.y + c * position.z + skin_column(offsets, weights, 3u);
            normal = normalize((n0 * normal.x + n1 * normal.y + n2 * normal.z) * orientation);
            tangent.xyz = normalize(a * tangent.x + b * tangent.y + c * tangent.z);
            tangent.w *= orientation;
        }
        geometry_page[pc.destination.y + row] = uint4(asuint(position), 0u);
        uint attributes = pc.destination.z + 4u * row;
        geometry_page[attributes] = uint4(vertex_source[source + 13u], vertex_source[source + 14u],
                                         vertex_source[source + 15u], vertex_source[source + 16u]);
        geometry_page[attributes + 1u] = uint4(asuint(normal), 0u);
        geometry_page[attributes + 2u] = asuint(tangent);
        geometry_page[attributes + 3u] = uint4(vertex_source[source + 10u], vertex_source[source + 11u],
                                              vertex_source[source + 12u], asuint(1.0f));
        return;
    }

    uint node = deformation_plan[pc.work.w + row];
    if (mode == 1u)
    {
        uint static_nodes = mesh_page[0].x;
        uint4 low = mesh_page[static_nodes + 2u * (pc.mesh.x + node)];
        uint4 high = mesh_page[static_nodes + 2u * (pc.mesh.x + node) + 1u];
        geometry_page[pc.destination.x + 2u * node] = low;
        geometry_page[pc.destination.x + 2u * node + 1u] = high;
        uint triangles = mesh_page[0].z;
        float3 minimum = float3(3.402823e38f);
        float3 maximum = -minimum;
        for (uint index = 0u; index < (high.w & 0x7fffffffu); ++index)
        {
            uint3 corners = mesh_page[triangles + low.w + index].xyz;
            float3 a = position_at(corners.x);
            float3 b = position_at(corners.y);
            float3 c = position_at(corners.z);
            minimum = min(minimum, min(a, min(b, c)));
            maximum = max(maximum, max(a, max(b, c)));
        }
        write_bounds(pc.destination.x + 2u * node, minimum, maximum);
        return;
    }
    if (mode == 2u)
    {
        merge_children(pc.destination.x, node, false);
        return;
    }
    if (mode == 4u)
    {
        merge_children(pc.mesh.y, node, true);
        return;
    }

    // Rebuild TLAS leaf bounds from the computed BLAS roots. Authored CPU
    // envelope bounds do not constrain the GPU positions used by ray queries.
    uint offset = pc.mesh.y + 2u * node;
    uint first = geometry_page[offset].w;
    uint count = geometry_page[offset + 1u].w & 0x7fffffffu;
    uint instance_bounds = geometry_page[1u].z;
    float3 minimum = float3(3.402823e38f);
    float3 maximum = -minimum;
    for (uint index = first; index < first + count; ++index)
    {
        uint instance = pc.mesh.z + ray_instance_words * index;
        if (geometry_page[instance + 3u].z == 0u)
            continue;
        float4 r0 = asfloat(geometry_page[instance + 4u]);
        float4 r1 = asfloat(geometry_page[instance + 5u]);
        float4 r2 = asfloat(geometry_page[instance + 6u]);
        float3 c0 = float3(r0.x, r1.x, r2.x);
        float3 c1 = float3(r0.y, r1.y, r2.y);
        float3 c2 = float3(r0.z, r1.z, r2.z);
        float3 translation = float3(r0.w, r1.w, r2.w);
        uint root = geometry_page[instance + 3u].x;
        uint wide_root = geometry_page[instance + 3u].w & 0x7fffffffu;
        uint wide_nodes_begin = mesh_page[1u].x;
        uint wide_nodes_end = mesh_page[1u].y;
        float3 world_low = float3(3.402823e38f);
        float3 world_high = -world_low;
        if ((root & 0x80000000u) == 0u && wide_root != 0x7fffffffu &&
            wide_nodes_begin + 5u * wide_root + 4u < wide_nodes_end)
        {
            uint wide_node = wide_nodes_begin + 5u * wide_root;
            uint4 w0 = mesh_page[wide_node];
            uint4 w1 = mesh_page[wide_node + 1u];
            uint4 w2 = mesh_page[wide_node + 2u];
            uint4 w3 = mesh_page[wide_node + 3u];
            uint4 w4 = mesh_page[wide_node + 4u];
            float3 base = asfloat(w0.xyz);
            float3 scale = asfloat(((w0.www >> uint3(0u, 8u, 16u)) & 255u) << 23u);
            [unroll] for (uint part = 0u; part < 2u; ++part)
            {
                bool first_part = part == 0u;
                uint meta = first_part ? w1.z : w1.w;
                uint3 lower = first_part ? uint3(w2.x, w2.z, w3.x) : uint3(w2.y, w2.w, w3.y);
                uint3 upper = first_part ? uint3(w3.z, w4.x, w4.z) : uint3(w3.w, w4.y, w4.w);
                [unroll] for (uint j = 0u; j < 4u; ++j)
                {
                    uint shift = 8u * j;
                    if (((meta >> shift) & 0xe0u) != 0u)
                    {
                        float3 low = base + float3((lower >> shift) & 255u) * scale;
                        float3 high = base + float3((upper >> shift) & 255u) * scale;
                        float3 a0 = c0 * low.x, b0 = c0 * high.x;
                        float3 a1 = c1 * low.y, b1 = c1 * high.y;
                        float3 a2 = c2 * low.z, b2 = c2 * high.z;
                        float3 child_low = translation + min(a0, b0) + min(a1, b1) + min(a2, b2);
                        float3 child_high = translation + max(a0, b0) + max(a1, b1) + max(a2, b2);
                        float3 rounding = 1.0e-5f + 1.0e-6f * (abs(translation) + max(abs(a0), abs(b0)) +
                                                                  max(abs(a1), abs(b1)) + max(abs(a2), abs(b2)));
                        world_low = min(world_low, child_low - rounding);
                        world_high = max(world_high, child_high + rounding);
                    }
                }
            }
        }
        if (world_low.x > world_high.x)
        {
            float3 low, high;
            if ((root & 0x80000000u) != 0u)
            {
                uint nodes = geometry_page[root & 0x7fffffffu].x;
                low = asfloat(geometry_page[nodes].xyz);
                high = asfloat(geometry_page[nodes + 1u].xyz);
            }
            else
            {
                uint nodes = mesh_page[0].x + 2u * root;
                low = asfloat(mesh_page[nodes].xyz);
                high = asfloat(mesh_page[nodes + 1u].xyz);
            }
            float3 a0 = c0 * low.x, b0 = c0 * high.x;
            float3 a1 = c1 * low.y, b1 = c1 * high.y;
            float3 a2 = c2 * low.z, b2 = c2 * high.z;
            world_low = translation + min(a0, b0) + min(a1, b1) + min(a2, b2);
            world_high = translation + max(a0, b0) + max(a1, b1) + max(a2, b2);
            float3 rounding = 1.0e-5f + 1.0e-6f * (abs(translation) + max(abs(a0), abs(b0)) +
                                                      max(abs(a1), abs(b1)) + max(abs(a2), abs(b2)));
            world_low -= rounding;
            world_high += rounding;
        }
        if (instance_bounds != 0u)
        {
            uint bounds = instance_bounds + 2u * index;
            geometry_page[bounds] = uint4(asuint(world_low), 0u);
            geometry_page[bounds + 1u] = uint4(asuint(world_high), 0u);
        }
        minimum = min(minimum, world_low);
        maximum = max(maximum, world_high);
    }
    write_bounds(offset, minimum, maximum);
}
