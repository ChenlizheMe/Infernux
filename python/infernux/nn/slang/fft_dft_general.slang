
[[vk::binding(0, 0)]] StructuredBuffer<float2> src;
[[vk::binding(1, 0)]] RWStructuredBuffer<float2> dst;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * meta_u(5u) * 256u;
    uint total = meta_u(0u);
    if (idx >= total) return;

    uint N = meta_u(1u);
    uint inner = meta_u(2u);
    float sign_v = meta_f(3u);
    float scale = meta_f(4u);

    uint inner_i = idx % inner;
    uint tmp = idx / inner;
    uint k = tmp % N;
    uint outer_i = tmp / N;
    uint base = outer_i * N * inner + inner_i;

    float2 acc = float2(0.0f, 0.0f);
    float base_ang = sign_v * (6.28318530717958647692f / float(max(N, 1u)));
    for (uint n = 0u; n < N; ++n) {
        float2 x = src[base + n * inner];
        uint prod_nk = (n * k) % max(N, 1u);
        float ang = base_ang * float(prod_nk);
        float cs = cos(ang);
        float sn = sin(ang);
        acc.x = fma(x.x, cs, acc.x - x.y * sn);
        acc.y = fma(x.x, sn, fma(x.y, cs, acc.y));
    }
    dst[idx] = acc * scale;
}
