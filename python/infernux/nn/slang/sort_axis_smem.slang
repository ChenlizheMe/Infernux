
[[vk::binding(0, 0)]] StructuredBuffer<float> X;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> out_val;
[[vk::binding(2, 0)]] RWStructuredBuffer<int> out_idx;

groupshared float sVal[1024]; // 4,096 B
groupshared int sIdx[1024];   // 4,096 B (total 8,192 B < 16 KiB)

bool sort_should_swap(float va, int ia, float vb, int ib, int desc, bool dir_up)
{
    if (ia == 2147483647 && ib == 2147483647) return false;
    if (ia == 2147483647) return dir_up;
    if (ib == 2147483647) return !dir_up;
    bool a_after_b;
    if (desc != 0) {
        bool a_nan = isnan(va);
        bool b_nan = isnan(vb);
        if (a_nan != b_nan) a_after_b = b_nan;
        else a_after_b = (va < vb) || (va == vb && ia > ib);
    } else {
        bool a_nan = isnan(va);
        bool b_nan = isnan(vb);
        if (a_nan != b_nan) a_after_b = a_nan;
        else a_after_b = (va > vb) || (va == vb && ia > ib);
    }
    return dir_up ? a_after_b : !a_after_b;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint lane = gtid.x;
    uint fibers = meta_u(0u);
    uint width = meta_u(1u);
    uint inner = meta_u(2u);
    int desc = meta_i(3u);
    uint pad_n = meta_u(4u);
    uint gx = meta_u(5u);

    uint fiber = gid.y * gx + gid.x;
    if (fiber >= fibers) return;
    uint base = (fiber / inner) * width * inner + (fiber % inner);

    for (uint i = lane; i < pad_n; i += 256u) {
        if (i < width) {
            sVal[i] = X[base + i * inner];
            sIdx[i] = int(i);
        } else {
            sVal[i] = 0.0f;
            sIdx[i] = 2147483647;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint k = 2u; k <= pad_n; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint t = lane; t < (pad_n >> 1u); t += 256u) {
                uint lo = (t / j) * (2u * j) + (t & (j - 1u));
                uint hi = lo ^ j;
                bool dir_up = ((lo & k) == 0u);
                float va = sVal[lo];
                int ia = sIdx[lo];
                float vb = sVal[hi];
                int ib = sIdx[hi];
                if (sort_should_swap(va, ia, vb, ib, desc, dir_up)) {
                    sVal[lo] = vb;
                    sIdx[lo] = ib;
                    sVal[hi] = va;
                    sIdx[hi] = ia;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    for (uint i = lane; i < width; i += 256u) {
        uint pos = base + i * inner;
        out_val[pos] = sVal[i];
        out_idx[pos] = sIdx[i];
    }
}
