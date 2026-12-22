
[[vk::binding(0, 0)]] StructuredBuffer<float> X;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> Y;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * meta_u(3u) * 256u;
    uint total = meta_u(0u);
    if (idx >= total) return;
    uint out_ndim = meta_u(1u);
    uint diag_stride = meta_u(2u);

    uint rem = idx;
    uint diag_coord = 0u;
    uint in_off = 0u;
    for (int d = int(out_ndim) - 1; d >= 0; --d) {
        uint sz = meta_u(4u + uint(d));
        uint c = (sz > 0u) ? (rem % sz) : 0u;
        rem = (sz > 0u) ? (rem / sz) : 0u;
        if (uint(d) == out_ndim - 1u) {
            diag_coord = c;
        } else {
            in_off += c * meta_u(4u + out_ndim + uint(d));
        }
    }
    in_off += diag_coord * diag_stride;
    Y[idx] = X[in_off];
}
