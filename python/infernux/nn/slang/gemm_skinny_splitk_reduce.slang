
[[vk::binding(0, 0)]] StructuredBuffer<float> partials_in;
[[vk::binding(1, 0)]] StructuredBuffer<uint> bias_buf;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> C;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * meta_u(7u) * 256u;
    uint total_out = meta_u(0u);
    uint N = meta_u(1u);
    uint split_k = meta_u(2u);
    int has_bias = meta_i(3u);
    int act_code = meta_i(4u);
    int dt_c = meta_i(5u);
    int dt_bias = meta_i(6u);

    if (dt_c == 1) {
        if (idx >= total_out) return;
        float sum_v = 0.0f;
        for (uint s = 0u; s < split_k; ++s) {
            sum_v += partials_in[s * total_out + idx];
        }
        uint gn = idx % N;
        float bv = (has_bias != 0) ? load_gemm_elem(bias_buf, gn, dt_bias) : 0.0f;
        C[idx] = asuint(apply_epilogue(sum_v + bv, act_code));
    } else {
        uint elem0 = idx * 2u;
        if (elem0 + 1u >= total_out) return;
        float s0 = 0.0f;
        float s1 = 0.0f;
        for (uint s = 0u; s < split_k; ++s) {
            uint base_s = s * total_out + elem0;
            s0 += partials_in[base_s];
            s1 += partials_in[base_s + 1u];
        }
        uint gn0 = elem0 % N;
        uint gn1 = (elem0 + 1u) % N;
        float bv0 = (has_bias != 0) ? load_gemm_elem(bias_buf, gn0, dt_bias) : 0.0f;
        float bv1 = (has_bias != 0) ? load_gemm_elem(bias_buf, gn1, dt_bias) : 0.0f;
        C[idx] = pack_gemm_pair(apply_epilogue(s0 + bv0, act_code), apply_epilogue(s1 + bv1, act_code), dt_c);
    }
}
