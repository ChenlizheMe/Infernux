
[[vk::binding(0, 0)]] StructuredBuffer<float> w_val;
[[vk::binding(1, 0)]] StructuredBuffer<int> w_idx;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> out_val;
[[vk::binding(3, 0)]] RWStructuredBuffer<int> out_idx;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * meta_u(4u) * 256u;
    uint numel = meta_u(0u);
    if (idx >= numel) return;
    uint width = meta_u(1u);
    uint inner = meta_u(2u);
    uint pad_n = meta_u(3u);

    uint inner_i = idx % inner;
    uint tmp = idx / inner;
    uint k = tmp % width;
    uint outer_i = tmp / width;
    uint fiber = outer_i * inner + inner_i;
    uint src = fiber * pad_n + k;
    out_val[idx] = w_val[src];
    out_idx[idx] = w_idx[src];
}
