
[[vk::binding(0, 0)]] RWStructuredBuffer<float> w_val;
[[vk::binding(1, 0)]] RWStructuredBuffer<int> w_idx;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint pair_id = tid.x + tid.y * meta_u(5u) * 256u;
    uint total_pairs = meta_u(0u);
    if (pair_id >= total_pairs) return;

    uint half_n = meta_u(1u);
    uint k = meta_u(2u);
    uint j = meta_u(3u);
    int desc = meta_i(4u);

    uint fiber = pair_id / half_n;
    uint t = pair_id % half_n;
    uint lo_local = (t / j) * (2u * j) + (t & (j - 1u));
    uint hi_local = lo_local ^ j;
    uint base = fiber * (half_n * 2u);
    uint lo = base + lo_local;
    uint hi = base + hi_local;
    bool dir_up = ((lo_local & k) == 0u);

    float va = w_val[lo];
    int ia = w_idx[lo];
    float vb = w_val[hi];
    int ib = w_idx[hi];

    bool do_swap = false;
    if (ia == 2147483647 && ib == 2147483647) {
        do_swap = false;
    } else if (ia == 2147483647) {
        do_swap = dir_up;
    } else if (ib == 2147483647) {
        do_swap = !dir_up;
    } else {
        bool a_after_b;
        bool a_nan = isnan(va);
        bool b_nan = isnan(vb);
        if (a_nan != b_nan) a_after_b = (desc != 0) ? b_nan : a_nan;
        else if (desc != 0) a_after_b = (va < vb) || (va == vb && ia > ib);
        else a_after_b = (va > vb) || (va == vb && ia > ib);
        do_swap = dir_up ? a_after_b : !a_after_b;
    }

    if (do_swap) {
        w_val[lo] = vb;
        w_idx[lo] = ib;
        w_val[hi] = va;
        w_idx[hi] = ia;
    }
}
