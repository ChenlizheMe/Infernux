
[[vk::binding(0, 0)]] StructuredBuffer<float> A_in;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> W_work;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> V_work;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> U_out;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> S_out;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> Vh_out;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint b = tid.x + tid.y * meta_u(5u) * 64u;
    uint batch = meta_u(0u);
    if (b >= batch) return;
    // Assumes M >= N (caller transposes M < N before/after)
    uint M = meta_u(1u);
    uint N = meta_u(2u);
    int full_mat = meta_i(3u);
    uint u_cols = (full_mat != 0) ? M : N;

    uint a_base = b * M * N;
    uint w_base = b * M * M;
    uint v_base = b * N * N;
    uint u_base = b * M * u_cols;
    uint s_base = b * N;
    uint vh_base = b * N * N;

    // Copy A into leading N columns of W_work (M x u_cols), initialize V_work = I_N
    for (uint r = 0u; r < M; ++r) {
        for (uint c = 0u; c < u_cols; ++c) {
            W_work[w_base + r * u_cols + c] = (c < N) ? A_in[a_base + r * N + c] : ((r == c) ? 1.0f : 0.0f);
        }
    }
    for (uint r = 0u; r < N; ++r) {
        for (uint c = 0u; c < N; ++c) {
            V_work[v_base + r * N + c] = (r == c) ? 1.0f : 0.0f;
        }
    }

    // One-sided Jacobi sweeps over column pairs (p, q) of W[:, :N]
    for (uint sweep = 0u; sweep < 28u; ++sweep) {
        float max_off = 0.0f;
        for (uint p = 0u; p + 1u < N; ++p) {
            for (uint q = p + 1u; q < N; ++q) {
                float app = 0.0f;
                float aqq = 0.0f;
                float apq = 0.0f;
                for (uint r = 0u; r < M; ++r) {
                    float wp = W_work[w_base + r * u_cols + p];
                    float wq = W_work[w_base + r * u_cols + q];
                    app = fma(wp, wp, app);
                    aqq = fma(wq, wq, aqq);
                    apq = fma(wp, wq, apq);
                }
                float denom_chk = sqrt(max(app * aqq, 1.0e-36f));
                float rel = abs(apq) / denom_chk;
                max_off = max(max_off, rel);
                if (abs(apq) > 1.0e-12f * denom_chk) {
                    float tau = (aqq - app) / (2.0f * apq);
                    float t = (tau >= 0.0f)
                        ? (1.0f / (tau + sqrt(1.0f + tau * tau)))
                        : (-1.0f / (-tau + sqrt(1.0f + tau * tau)));
                    float cs = rsqrt(1.0f + t * t);
                    float sn = t * cs;
                    for (uint r = 0u; r < M; ++r) {
                        float wp = W_work[w_base + r * u_cols + p];
                        float wq = W_work[w_base + r * u_cols + q];
                        W_work[w_base + r * u_cols + p] = cs * wp - sn * wq;
                        W_work[w_base + r * u_cols + q] = sn * wp + cs * wq;
                    }
                    for (uint r = 0u; r < N; ++r) {
                        float vp = V_work[v_base + r * N + p];
                        float vq = V_work[v_base + r * N + q];
                        V_work[v_base + r * N + p] = cs * vp - sn * vq;
                        V_work[v_base + r * N + q] = sn * vp + cs * vq;
                    }
                }
            }
        }
        if (max_off < 1.0e-7f) break;
    }

    // Compute singular values and normalize leading N columns of U
    for (uint j = 0u; j < N; ++j) {
        float sq = 0.0f;
        for (uint r = 0u; r < M; ++r) {
            float wv = W_work[w_base + r * u_cols + j];
            sq = fma(wv, wv, sq);
        }
        float sigma = sqrt(sq);
        S_out[s_base + j] = sigma;
        if (sigma > 1.0e-12f) {
            float inv_s = 1.0f / sigma;
            for (uint r = 0u; r < M; ++r) {
                W_work[w_base + r * u_cols + j] *= inv_s;
            }
        } else {
            for (uint r = 0u; r < M; ++r) {
                W_work[w_base + r * u_cols + j] = (r == j) ? 1.0f : 0.0f;
            }
        }
    }

    // Sort singular values + U/V columns in descending order
    for (uint i = 0u; i + 1u < N; ++i) {
        uint best = i;
        float best_s = S_out[s_base + i];
        for (uint j = i + 1u; j < N; ++j) {
            float sj = S_out[s_base + j];
            if (sj > best_s) {
                best_s = sj;
                best = j;
            }
        }
        if (best != i) {
            S_out[s_base + best] = S_out[s_base + i];
            S_out[s_base + i] = best_s;
            for (uint r = 0u; r < M; ++r) {
                float tu = W_work[w_base + r * u_cols + i];
                W_work[w_base + r * u_cols + i] = W_work[w_base + r * u_cols + best];
                W_work[w_base + r * u_cols + best] = tu;
            }
            for (uint r = 0u; r < N; ++r) {
                float tv = V_work[v_base + r * N + i];
                V_work[v_base + r * N + i] = V_work[v_base + r * N + best];
                V_work[v_base + r * N + best] = tv;
            }
        }
    }

    // Complete orthonormal basis for full_matrices when M > N via Modified Gram-Schmidt
    if (full_mat != 0 && u_cols > N) {
        uint filled = N;
        for (uint cand = 0u; cand < M && filled < M; ++cand) {
            for (uint r = 0u; r < M; ++r) {
                W_work[w_base + r * u_cols + filled] = (r == cand) ? 1.0f : 0.0f;
            }
            for (uint pass = 0u; pass < 2u; ++pass) {
                for (uint prev = 0u; prev < filled; ++prev) {
                    float dot_p = 0.0f;
                    for (uint r = 0u; r < M; ++r) {
                        dot_p = fma(W_work[w_base + r * u_cols + prev], W_work[w_base + r * u_cols + filled], dot_p);
                    }
                    for (uint r = 0u; r < M; ++r) {
                        W_work[w_base + r * u_cols + filled] -= dot_p * W_work[w_base + r * u_cols + prev];
                    }
                }
            }
            float nsq = 0.0f;
            for (uint r = 0u; r < M; ++r) {
                float v = W_work[w_base + r * u_cols + filled];
                nsq = fma(v, v, nsq);
            }
            if (nsq > 1.0e-8f) {
                float inv_n = rsqrt(nsq);
                for (uint r = 0u; r < M; ++r) {
                    W_work[w_base + r * u_cols + filled] *= inv_n;
                }
                filled += 1u;
            }
        }
    }

    for (uint r = 0u; r < M; ++r) {
        for (uint c = 0u; c < u_cols; ++c) {
            U_out[u_base + r * u_cols + c] = W_work[w_base + r * u_cols + c];
        }
    }
    // Vh = V^T
    for (uint r = 0u; r < N; ++r) {
        for (uint c = 0u; c < N; ++c) {
            Vh_out[vh_base + r * N + c] = V_work[v_base + c * N + r];
        }
    }
}
