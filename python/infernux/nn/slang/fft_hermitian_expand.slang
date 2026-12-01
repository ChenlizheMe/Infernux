
[[vk::binding(0, 0)]] StructuredBuffer<float2> half_spec;
[[vk::binding(1, 0)]] RWStructuredBuffer<float2> full_spec;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * meta_u(4u) * 256u;
    uint total = meta_u(0u);
    if (idx >= total) return;

    uint k_bins = meta_u(1u);
    uint out_len = meta_u(2u);
    uint inner = meta_u(3u);

    uint inner_i = idx % inner;
    uint tmp = idx / inner;
    uint k = tmp % out_len;
    uint outer_i = tmp / out_len;
    uint in_base = outer_i * k_bins * inner + inner_i;

    float2 val = float2(0.0f, 0.0f);
    if (k < k_bins) {
        val = half_spec[in_base + k * inner];
    } else {
        uint mir = out_len - k;
        if (mir < k_bins) {
            float2 v = half_spec[in_base + mir * inner];
            val = float2(v.x, -v.y);
        }
    }
    full_spec[idx] = val;
}
