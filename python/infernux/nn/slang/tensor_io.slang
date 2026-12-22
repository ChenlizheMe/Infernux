uint tio_bf16_bits(float val)
{
    if (isnan(val)) return 0x7FC0u;
    uint u = asuint(val);
    uint lsb = (u >> 16u) & 1u;
    return ((u + 0x7FFFu + lsb) >> 16u) & 0xFFFFu;
}

uint tio_encode16(float val, int dt)
{
    return (dt == 1) ? (packHalf2x16(float2(val, 0.0f)) & 0xFFFFu) : tio_bf16_bits(val);
}

float tio_decode16(uint bits16, int dt)
{
    return (dt == 1) ? unpackHalf2x16ToFloat(bits16 & 0xFFFFu).x : asfloat((bits16 & 0xFFFFu) << 16u);
}

float tio_load(StructuredBuffer<uint> buf, uint idx, int dt)
{
    if (dt == 0) return asfloat(buf[idx]);
    uint w = buf[idx >> 1u];
    uint bits16 = (w >> ((idx & 1u) * 16u)) & 0xFFFFu;
    return tio_decode16(bits16, dt);
}

float tio_load_rw(RWStructuredBuffer<uint> buf, uint idx, int dt)
{
    if (dt == 0) return asfloat(buf[idx]);
    uint w = buf[idx >> 1u];
    uint bits16 = (w >> ((idx & 1u) * 16u)) & 0xFFFFu;
    return tio_decode16(bits16, dt);
}

uint tio_pack_pair(float v0, float v1, int dt)
{
    return tio_encode16(v0, dt) | (tio_encode16(v1, dt) << 16u);
}

void tio_store_unaligned16(RWStructuredBuffer<uint> buf, uint idx, float val, int dt)
{
    if (dt == 0) {
        buf[idx] = asuint(val);
        return;
    }
    uint word_idx = idx >> 1u;
    uint shift = (idx & 1u) * 16u;
    uint mask = ~(0xFFFFu << shift);
    uint bits = tio_encode16(val, dt) << shift;
    uint expected = buf[word_idx];
    [allow_uav_condition]
    while (true) {
        uint desired = (expected & mask) | bits;
        if (desired == expected) break;
        uint original = 0u;
        InterlockedCompareExchange(buf[word_idx], expected, desired, original);
        if (original == expected) break;
        expected = original;
    }
}
