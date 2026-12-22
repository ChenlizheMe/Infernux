static const uint kHiZMaxLevels = 13u;
static const uint kHiZHeaderWords = 72u;

struct HiZParameters
{
    float4 vp0;
    float4 vp1;
    float4 vp2;
    float4 vp3;
    uint4 dims; // x = full_width, y = full_height, z = level_count, w = mode (0 = base mips 0..4, 1 = tail mips 5+)
};

INX_ROOT_CONSTANTS ConstantBuffer<HiZParameters> pc;
DepthTexture2D source_depth;
RWStructuredBuffer<uint> hiz_buffer;

groupshared float shared_depth[16][16];

uint2 next_hiz_mip(uint2 sz)
{
    return max((sz + uint2(1u, 1u)) >> 1u, uint2(1u, 1u));
}

[shader("compute")]
[numthreads(16, 16, 1)]
void build_hiz_pyramid(uint3 group_id : SV_GroupID, uint3 local_id : SV_GroupThreadID, uint group_index : SV_GroupIndex)
{
    uint2 full_size = pc.dims.xy;
    uint level_count = min(pc.dims.z, kHiZMaxLevels);
    if (level_count == 0u || full_size.x == 0u || full_size.y == 0u)
        return;

    if (pc.dims.w == 0u)
    {
        if (group_id.x == 0u && group_id.y == 0u && group_index == 0u)
        {
            hiz_buffer[0] = level_count;
            hiz_buffer[1] = full_size.x;
            hiz_buffer[2] = full_size.y;
            hiz_buffer[3] = 0u;
            uint running_offset = kHiZHeaderWords;
            uint2 running_sz = full_size;
            for (uint m = 0u; m < kHiZMaxLevels; ++m)
            {
                uint base = 4u + 4u * m;
                if (m < level_count)
                {
                    running_sz = next_hiz_mip(running_sz);
                    hiz_buffer[base + 0u] = running_offset;
                    hiz_buffer[base + 1u] = running_sz.x;
                    hiz_buffer[base + 2u] = running_sz.y;
                    hiz_buffer[base + 3u] = 0u;
                    running_offset += running_sz.x * running_sz.y;
                }
                else
                {
                    hiz_buffer[base + 0u] = 0u;
                    hiz_buffer[base + 1u] = 0u;
                    hiz_buffer[base + 2u] = 0u;
                    hiz_buffer[base + 3u] = 0u;
                }
            }
            uint4 c0 = asuint(pc.vp0);
            uint4 c1 = asuint(pc.vp1);
            uint4 c2 = asuint(pc.vp2);
            uint4 c3 = asuint(pc.vp3);
            hiz_buffer[56] = c0.x; hiz_buffer[57] = c0.y; hiz_buffer[58] = c0.z; hiz_buffer[59] = c0.w;
            hiz_buffer[60] = c1.x; hiz_buffer[61] = c1.y; hiz_buffer[62] = c1.z; hiz_buffer[63] = c1.w;
            hiz_buffer[64] = c2.x; hiz_buffer[65] = c2.y; hiz_buffer[66] = c2.z; hiz_buffer[67] = c2.w;
            hiz_buffer[68] = c3.x; hiz_buffer[69] = c3.y; hiz_buffer[70] = c3.z; hiz_buffer[71] = c3.w;
        }

        uint2 sz0 = next_hiz_mip(full_size);
        uint2 sz1 = next_hiz_mip(sz0);
        uint2 sz2 = next_hiz_mip(sz1);
        uint2 sz3 = next_hiz_mip(sz2);
        uint2 sz4 = next_hiz_mip(sz3);
        uint off0 = kHiZHeaderWords;
        uint off1 = off0 + sz0.x * sz0.y;
        uint off2 = off1 + sz1.x * sz1.y;
        uint off3 = off2 + sz2.x * sz2.y;
        uint off4 = off3 + sz3.x * sz3.y;

        uint2 g0 = group_id.xy * 16u + local_id.xy;
        uint2 max_src = full_size - uint2(1u, 1u);
        uint2 p00 = min(g0 * 2u, max_src);
        uint2 p11 = min(g0 * 2u + uint2(1u, 1u), max_src);
        float d00 = source_depth.Load(int3(int(p00.x), int(p00.y), 0));
        float d10 = source_depth.Load(int3(int(p11.x), int(p00.y), 0));
        float d01 = source_depth.Load(int3(int(p00.x), int(p11.y), 0));
        float d11 = source_depth.Load(int3(int(p11.x), int(p11.y), 0));
        float d0 = min(min(d00, d10), min(d01, d11));
        if (g0.x < sz0.x && g0.y < sz0.y)
            hiz_buffer[off0 + g0.y * sz0.x + g0.x] = asuint(d0);
        shared_depth[local_id.y][local_id.x] = d0;
        GroupMemoryBarrierWithGroupSync();

        if (level_count > 1u)
        {
            float d1 = 1.0f;
            if (local_id.x < 8u && local_id.y < 8u)
            {
                uint2 g1 = group_id.xy * 8u + local_id.xy;
                uint lx0 = local_id.x * 2u;
                uint ly0 = local_id.y * 2u;
                uint lx1 = (g1.x * 2u + 1u < sz0.x) ? (lx0 + 1u) : lx0;
                uint ly1 = (g1.y * 2u + 1u < sz0.y) ? (ly0 + 1u) : ly0;
                d1 = min(min(shared_depth[ly0][lx0], shared_depth[ly0][lx1]),
                         min(shared_depth[ly1][lx0], shared_depth[ly1][lx1]));
                if (g1.x < sz1.x && g1.y < sz1.y)
                    hiz_buffer[off1 + g1.y * sz1.x + g1.x] = asuint(d1);
            }
            GroupMemoryBarrierWithGroupSync();
            if (local_id.x < 8u && local_id.y < 8u)
                shared_depth[local_id.y][local_id.x] = d1;
            GroupMemoryBarrierWithGroupSync();
        }

        if (level_count > 2u)
        {
            float d2 = 1.0f;
            if (local_id.x < 4u && local_id.y < 4u)
            {
                uint2 g2 = group_id.xy * 4u + local_id.xy;
                uint lx0 = local_id.x * 2u;
                uint ly0 = local_id.y * 2u;
                uint lx1 = (g2.x * 2u + 1u < sz1.x) ? (lx0 + 1u) : lx0;
                uint ly1 = (g2.y * 2u + 1u < sz1.y) ? (ly0 + 1u) : ly0;
                d2 = min(min(shared_depth[ly0][lx0], shared_depth[ly0][lx1]),
                         min(shared_depth[ly1][lx0], shared_depth[ly1][lx1]));
                if (g2.x < sz2.x && g2.y < sz2.y)
                    hiz_buffer[off2 + g2.y * sz2.x + g2.x] = asuint(d2);
            }
            GroupMemoryBarrierWithGroupSync();
            if (local_id.x < 4u && local_id.y < 4u)
                shared_depth[local_id.y][local_id.x] = d2;
            GroupMemoryBarrierWithGroupSync();
        }

        if (level_count > 3u)
        {
            float d3 = 1.0f;
            if (local_id.x < 2u && local_id.y < 2u)
            {
                uint2 g3 = group_id.xy * 2u + local_id.xy;
                uint lx0 = local_id.x * 2u;
                uint ly0 = local_id.y * 2u;
                uint lx1 = (g3.x * 2u + 1u < sz2.x) ? (lx0 + 1u) : lx0;
                uint ly1 = (g3.y * 2u + 1u < sz2.y) ? (ly0 + 1u) : ly0;
                d3 = min(min(shared_depth[ly0][lx0], shared_depth[ly0][lx1]),
                         min(shared_depth[ly1][lx0], shared_depth[ly1][lx1]));
                if (g3.x < sz3.x && g3.y < sz3.y)
                    hiz_buffer[off3 + g3.y * sz3.x + g3.x] = asuint(d3);
            }
            GroupMemoryBarrierWithGroupSync();
            if (local_id.x < 2u && local_id.y < 2u)
                shared_depth[local_id.y][local_id.x] = d3;
            GroupMemoryBarrierWithGroupSync();
        }

        if (level_count > 4u && local_id.x == 0u && local_id.y == 0u)
        {
            uint2 g4 = group_id.xy;
            uint lx1 = (g4.x * 2u + 1u < sz3.x) ? 1u : 0u;
            uint ly1 = (g4.y * 2u + 1u < sz3.y) ? 1u : 0u;
            float d4 = min(min(shared_depth[0][0], shared_depth[0][lx1]),
                           min(shared_depth[ly1][0], shared_depth[ly1][lx1]));
            if (g4.x < sz4.x && g4.y < sz4.y)
                hiz_buffer[off4 + g4.y * sz4.x + g4.x] = asuint(d4);
        }
        return;
    }

    if (level_count <= 5u)
        return;

    uint prev_off = kHiZHeaderWords;
    uint2 prev_sz = full_size;
    for (uint m = 0u; m <= 4u; ++m)
    {
        prev_sz = next_hiz_mip(prev_sz);
        if (m < 4u)
            prev_off += prev_sz.x * prev_sz.y;
    }

    for (uint mip = 5u; mip < level_count; ++mip)
    {
        uint2 cur_sz = next_hiz_mip(prev_sz);
        uint cur_off = prev_off + prev_sz.x * prev_sz.y;
        uint total = cur_sz.x * cur_sz.y;
        uint2 max_prev = prev_sz - uint2(1u, 1u);
        for (uint idx = group_index; idx < total; idx += 256u)
        {
            uint x = idx % cur_sz.x;
            uint y = idx / cur_sz.x;
            uint sx0 = min(x * 2u, max_prev.x);
            uint sx1 = min(x * 2u + 1u, max_prev.x);
            uint sy0 = min(y * 2u, max_prev.y);
            uint sy1 = min(y * 2u + 1u, max_prev.y);
            float a = asfloat(hiz_buffer[prev_off + sy0 * prev_sz.x + sx0]);
            float b = asfloat(hiz_buffer[prev_off + sy0 * prev_sz.x + sx1]);
            float c = asfloat(hiz_buffer[prev_off + sy1 * prev_sz.x + sx0]);
            float d = asfloat(hiz_buffer[prev_off + sy1 * prev_sz.x + sx1]);
            hiz_buffer[cur_off + idx] = asuint(min(min(a, b), min(c, d)));
        }
        AllMemoryBarrierWithGroupSync();
        prev_sz = cur_sz;
        prev_off = cur_off;
    }
}
