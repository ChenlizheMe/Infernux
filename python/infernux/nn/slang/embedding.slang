[[vk::binding(0, 0)]] ByteAddressBuffer indices;

#if INX_EMBEDDING_GRADIENT
[[vk::binding(1, 0)]] StructuredBuffer<float> grad_out;
[[vk::binding(2, 0)]] RWStructuredBuffer<Atomic<uint>> grad_w;
// INX_EMBEDDING_ATOMIC
#else
[[vk::binding(1, 0)]] StructuredBuffer<float> weight;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> out_buf;
#endif

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    const uint idx = tid.x + tid.y * meta_u(4u) * 256u;
    if (idx >= meta_u(0u))
        return;
    const uint dimension = meta_u(2u);
    const uint words = meta_u(5u);
    const uint index = (idx / dimension) * words * 4u;
    const uint row = indices.Load(index);
    uint upper = 0u;
    if (words == 2u)
        upper = indices.Load(index + 4u);
    const bool valid = upper == 0u && row < meta_u(1u) && row != meta_u(3u);
#if INX_EMBEDDING_GRADIENT
    if (valid)
        atomic_add_grad_w(row * dimension + idx % dimension, grad_out[idx]);
#else
    out_buf[idx] = valid ? weight[row * dimension + idx % dimension] : 0.0f;
#endif
}
