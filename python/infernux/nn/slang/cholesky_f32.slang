
[[vk::binding(0, 0)]] StructuredBuffer<float> A;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> L_out;
[[vk::binding(2, 0)]] RWStructuredBuffer<int> err_flag;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint b = tid.x + tid.y * meta_u(3u) * 64u;
    uint batch = meta_u(0u);
    if (b >= batch) return;
    uint N = meta_u(1u);
    int upper = meta_i(2u);
    uint base = b * N * N;

    for (uint idx = 0u; idx < N * N; ++idx) {
        L_out[base + idx] = 0.0f;
    }

    for (uint i = 0u; i < N; ++i) {
        for (uint j = 0u; j <= i; ++j) {
            float sum_v = A[base + i * N + j];
            for (uint k = 0u; k < j; ++k) {
                float lik = (upper != 0) ? L_out[base + k * N + i] : L_out[base + i * N + k];
                float ljk = (upper != 0) ? L_out[base + k * N + j] : L_out[base + j * N + k];
                sum_v -= lik * ljk;
            }
            if (i == j) {
                if (!(sum_v > 0.0f)) {
                    err_flag[0] = 1;
                    sum_v = 0.0f;
                } else {
                    sum_v = sqrt(sum_v);
                }
            } else {
                float ljj = L_out[base + j * N + j];
                sum_v = (ljj > 0.0f) ? (sum_v / ljj) : 0.0f;
            }
            if (upper != 0) {
                L_out[base + j * N + i] = sum_v;
            } else {
                L_out[base + i * N + j] = sum_v;
            }
        }
    }
}
