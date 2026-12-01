
[[vk::binding(0, 0)]] StructuredBuffer<float> X;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> Y;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * meta_u(5u) * 256u;
    uint total = meta_u(0u);
    if (idx >= total) return;
    uint R = meta_u(1u);
    uint C = meta_u(2u);
    int diag = meta_i(3u);
    int half_diag = meta_i(4u);

    uint mat = idx % (R * C);
    int r = int(mat / C);
    int c = int(mat % C);
    float v = X[idx];
    if (c > r + diag) {
        v = 0.0f;
    } else if (half_diag != 0 && c == r + diag) {
        v *= 0.5f;
    }
    Y[idx] = v;
}
