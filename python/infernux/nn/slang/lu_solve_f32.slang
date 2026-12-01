
[[vk::binding(0, 0)]] StructuredBuffer<float> A_in;
[[vk::binding(1, 0)]] StructuredBuffer<float> B_in;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> LU_work;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> X_out;
[[vk::binding(4, 0)]] RWStructuredBuffer<int> err_flag;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint b = tid.x + tid.y * meta_u(5u) * 64u;
    uint batch = meta_u(0u);
    if (b >= batch) return;
    uint N = meta_u(1u);
    uint nrhs = meta_u(2u);
    uint a_batches = meta_u(3u);
    uint b_batches = meta_u(4u);

    uint a_off = ((a_batches == 1u) ? 0u : (b % a_batches)) * N * N;
    uint b_off = ((b_batches == 1u) ? 0u : (b % b_batches)) * N * nrhs;
    uint w_off = b * N * N;
    uint x_off = b * N * nrhs;

    for (uint i = 0u; i < N * N; ++i) {
        LU_work[w_off + i] = A_in[a_off + i];
    }
    for (uint i = 0u; i < N * nrhs; ++i) {
        X_out[x_off + i] = B_in[b_off + i];
    }

    // Gaussian elimination with partial pivoting
    for (uint k = 0u; k < N; ++k) {
        uint piv = k;
        float max_abs = abs(LU_work[w_off + k * N + k]);
        for (uint r = k + 1u; r < N; ++r) {
            float v = abs(LU_work[w_off + r * N + k]);
            if (v > max_abs) {
                max_abs = v;
                piv = r;
            }
        }
        if (!(max_abs > 1.0e-30f)) {
            err_flag[0] = 1;
            continue;
        }
        if (piv != k) {
            for (uint c = k; c < N; ++c) {
                float t = LU_work[w_off + k * N + c];
                LU_work[w_off + k * N + c] = LU_work[w_off + piv * N + c];
                LU_work[w_off + piv * N + c] = t;
            }
            for (uint rhs = 0u; rhs < nrhs; ++rhs) {
                float tb = X_out[x_off + k * nrhs + rhs];
                X_out[x_off + k * nrhs + rhs] = X_out[x_off + piv * nrhs + rhs];
                X_out[x_off + piv * nrhs + rhs] = tb;
            }
        }
        float inv_diag = 1.0f / LU_work[w_off + k * N + k];
        for (uint r = k + 1u; r < N; ++r) {
            float factor = LU_work[w_off + r * N + k] * inv_diag;
            LU_work[w_off + r * N + k] = factor;
            for (uint c = k + 1u; c < N; ++c) {
                LU_work[w_off + r * N + c] -= factor * LU_work[w_off + k * N + c];
            }
            for (uint rhs = 0u; rhs < nrhs; ++rhs) {
                X_out[x_off + r * nrhs + rhs] -= factor * X_out[x_off + k * nrhs + rhs];
            }
        }
    }

    // Back-substitution
    for (int r = int(N) - 1; r >= 0; --r) {
        uint ru = uint(r);
        float diag = LU_work[w_off + ru * N + ru];
        float inv_d = (abs(diag) > 1.0e-30f) ? (1.0f / diag) : 0.0f;
        for (uint rhs = 0u; rhs < nrhs; ++rhs) {
            float s = X_out[x_off + ru * nrhs + rhs];
            for (uint c = ru + 1u; c < N; ++c) {
                s -= LU_work[w_off + ru * N + c] * X_out[x_off + c * nrhs + rhs];
            }
            X_out[x_off + ru * nrhs + rhs] = s * inv_d;
        }
    }
}
