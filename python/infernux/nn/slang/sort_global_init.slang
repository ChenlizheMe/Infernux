
[[vk::binding(0, 0)]] StructuredBuffer<float> X;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> w_val;
[[vk::binding(2, 0)]] RWStructuredBuffer<int> w_idx;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * meta_u(4u) * 256u;
    uint total = meta_u(0u);
    if (idx >= total) return;
    uint width = meta_u(1u);
    uint inner = meta_u(2u);
    uint pad_n = meta_u(3u);

    uint i = idx % pad_n;
    uint fiber = idx / pad_n;
    if (i < width) {
        uint base = (fiber / inner) * width * inner + (fiber % inner);
        w_val[idx] = X[base + i * inner];
        w_idx[idx] = int(i);
    } else {
        w_val[idx] = 0.0f;
        w_idx[idx] = 2147483647;
    }
}
