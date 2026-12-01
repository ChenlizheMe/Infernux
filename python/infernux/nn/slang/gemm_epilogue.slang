
float load_gemm_elem(StructuredBuffer<uint> buf, uint idx, int dt)
{
    if (dt == 1) return asfloat(buf[idx]);
    uint word = buf[idx >> 1u];
    uint bits16 = (word >> ((idx & 1u) * 16u)) & 0xFFFFu;
    return (dt == 3) ? f16tof32(bits16) : asfloat(bits16 << 16u);
}

uint pack_gemm_pair(float v0, float v1, int dt)
{
    if (dt == 3) {
        uint lo = f32tof16(v0) & 0xFFFFu;
        uint hi = f32tof16(v1) & 0xFFFFu;
        return lo | (hi << 16u);
    }
    uint u0 = asuint(v0);
    uint u1 = asuint(v1);
    uint lo_b = isnan(v0) ? 0x7FC0u : (((u0 + 0x7FFFu + ((u0 >> 16u) & 1u)) >> 16u) & 0xFFFFu);
    uint hi_b = isnan(v1) ? 0x7FC0u : (((u1 + 0x7FFFu + ((u1 >> 16u) & 1u)) >> 16u) & 0xFFFFu);
    return lo_b | (hi_b << 16u);
}

float apply_epilogue(float v, int act)
{
    if (act == 1) return max(0.0f, v);
    if (act == 2) return (v >= 0.0f) ? (v / (1.0f + exp(-clamp(v, -80.0f, 80.0f)))) : ((v * exp(clamp(v, -80.0f, 80.0f))) / (1.0f + exp(clamp(v, -80.0f, 80.0f))));
    if (act == 3) {
        float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
        return 0.5f * v * (1.0f + tanh(clamp(inner, -15.0f, 15.0f)));
    }
    return v;
}
