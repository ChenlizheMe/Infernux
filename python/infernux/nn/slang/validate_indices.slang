
[[vk::binding(0, 0)]] StructuredBuffer<uint> raw_idx;
[[vk::binding(1, 0)]] RWStructuredBuffer<int> norm_idx;
[[vk::binding(2, 0)]] RWStructuredBuffer<int> err_flag;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * meta_u(4u) * 256u;
    uint numel = meta_u(0u);
    if (idx >= numel) return;

    int axis_sz = meta_i(1u);
    int is_signed = meta_i(2u);
    int allow_neg = meta_i(3u);
    int width_words = meta_i(5u); // 1 for 32-bit, 2 for 64-bit

    bool bad = (axis_sz <= 0);
    int val = 0;

    if (width_words == 2) {
        uint lo = raw_idx[idx * 2u];
        uint hi = raw_idx[idx * 2u + 1u];
        if (is_signed != 0) {
            if (hi == 0u && (lo & 0x80000000u) == 0u) {
                val = int(lo);
            } else if (hi == 0xFFFFFFFFu && (lo & 0x80000000u) != 0u) {
                val = asint(lo);
            } else {
                bad = true;
            }
        } else {
            if (hi == 0u && (lo & 0x80000000u) == 0u) {
                val = int(lo);
            } else {
                bad = true;
            }
        }
    } else {
        uint w = raw_idx[idx];
        if (is_signed != 0) {
            val = asint(w);
        } else {
            if ((w & 0x80000000u) != 0u) bad = true;
            val = int(w);
        }
    }

    if (!bad) {
        if (val < 0) {
            if (is_signed == 0 || allow_neg == 0 || val < -axis_sz) {
                bad = true;
            } else {
                val += axis_sz;
            }
        } else if (val >= axis_sz) {
            bad = true;
        }
    }

    if (bad) {
        err_flag[0] = 1;
        norm_idx[idx] = 0;
    } else {
        norm_idx[idx] = val;
    }
}
