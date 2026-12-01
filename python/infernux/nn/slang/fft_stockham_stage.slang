
[[vk::binding(0, 0)]] StructuredBuffer<float2> src;
[[vk::binding(1, 0)]] RWStructuredBuffer<float2> dst;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * meta_u(6u) * 256u;
    uint half_total = meta_u(0u);
    if (idx >= half_total) return;

    uint N = meta_u(1u);
    uint inner = meta_u(2u);
    uint m = meta_u(3u);        // 2^(stage + 1)
    float sign_v = meta_f(4u);  // -1.0 for fft, +1.0 for ifft
    float scale = meta_f(5u);   // 1.0 on interior stages, final norm on last stage

    uint half_N = N >> 1u;
    uint half_m = m >> 1u;
    uint inner_i = idx % inner;
    uint tmp = idx / inner;
    uint p = tmp % half_N;
    uint outer_i = tmp / half_N;

    uint j = p % half_m;
    uint k = p / half_m;
    uint base = outer_i * N * inner + inner_i;

    float2 a = src[base + (k * half_m + j) * inner];
    float2 b = src[base + ((k + (N / m)) * half_m + j) * inner];

    float angle = sign_v * (6.28318530717958647692f * float(j) / float(m));
    float cs = cos(angle);
    float sn = sin(angle);
    float2 bw = float2(b.x * cs - b.y * sn, b.x * sn + b.y * cs);

    uint d0 = base + (k * m + j) * inner;
    uint d1 = base + (k * m + j + half_m) * inner;
    dst[d0] = (a + bw) * scale;
    dst[d1] = (a - bw) * scale;
}
