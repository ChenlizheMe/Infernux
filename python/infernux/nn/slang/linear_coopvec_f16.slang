
[[vk::binding(0, 0)]] StructuredBuffer<uint> X_u32;
[[vk::binding(1, 0)]] StructuredBuffer<uint> W_u32;
[[vk::binding(2, 0)]] StructuredBuffer<uint> bias_buf;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> Y_u32;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint row = tid.x + tid.y * meta_u(3u) * 64u;
    uint M = meta_u(0u);
    if (row >= M) return;
    int has_bias = meta_i(1u);
    int act_code = meta_i(2u);
    int dt_x = meta_i(4u);
    int dt_y = meta_i(5u);
    int dt_bias = meta_i(6u);

    CoopVec<half, K_DIM> in_vec;
    uint x_base = row * uint(K_DIM);
    [ForceUnroll]
    for (int k = 0; k < K_DIM; ++k) {
        in_vec[k] = half(load_gemm_elem(X_u32, x_base + uint(k), dt_x));
    }

    CoopVec<half, N_OUT> out_vec = coopVecMatMul<half, N_OUT, K_DIM, half>(
        in_vec,
        CoopVecComponentType.Float16,
        W_u32,
        0,
        CoopVecComponentType.Float16,
        CoopVecMatrixLayout.RowMajor,
        false,
        uint(K_DIM * 2));

    uint y_base = row * uint(N_OUT);
    if (dt_y == 1) {
        [ForceUnroll]
        for (int j = 0; j < N_OUT; ++j) {
            float bv = (has_bias != 0) ? load_gemm_elem(bias_buf, uint(j), dt_bias) : 0.0f;
            float val = apply_epilogue(float(out_vec[j]) + bv, act_code);
            Y_u32[y_base + uint(j)] = asuint(val);
        }
    } else {
        [ForceUnroll]
        for (int p = 0; p < (N_OUT / 2); ++p) {
            int j0 = p * 2;
            int j1 = j0 + 1;
            float bv0 = (has_bias != 0) ? load_gemm_elem(bias_buf, uint(j0), dt_bias) : 0.0f;
            float bv1 = (has_bias != 0) ? load_gemm_elem(bias_buf, uint(j1), dt_bias) : 0.0f;
            float v0 = apply_epilogue(float(out_vec[j0]) + bv0, act_code);
            float v1 = apply_epilogue(float(out_vec[j1]) + bv1, act_code);
            Y_u32[(y_base + uint(j0)) >> 1u] = pack_gemm_pair(v0, v1, dt_y);
        }
    }
}
