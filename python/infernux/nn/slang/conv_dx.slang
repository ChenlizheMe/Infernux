
import inx_specialization;

[[vk::binding(0, 0)]] StructuredBuffer<float> dy;
[[vk::binding(1, 0)]] StructuredBuffer<float> w;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> dx;

groupshared float As[16][65];
groupshared float Bs[16][65];

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint linear_tid = gtid.x;
    uint in_sp = uint(ID) * uint(IH) * uint(IW);
    uint out_sp = uint(OD) * uint(OH) * uint(OW);
    uint k_sp = uint(KD) * uint(KH) * uint(KW);
    uint M = uint(B_SZ) * in_sp;
    uint N = uint(CIG);
    uint K = uint(COG) * k_sp;
    uint tiles_m = uint(TILES_M);
    uint tiles_n = uint(TILES_N);

    uint wg = gid.y * uint(GROUPS_X) + gid.x;
    uint tiles_mn = tiles_m * tiles_n;
    uint grp = wg / tiles_mn;
    if (grp >= uint(GROUPS_C)) return;
    uint rem_t = wg % tiles_mn;
    uint tile_m = rem_t / tiles_n;
    uint tile_n = rem_t % tiles_n;

    uint ty = linear_tid >> 4u;
    uint tx = linear_tid & 15u;
    float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
    float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
    float acc20 = 0.0f, acc21 = 0.0f, acc22 = 0.0f, acc23 = 0.0f;
    float acc30 = 0.0f, acc31 = 0.0f, acc32 = 0.0f, acc33 = 0.0f;

    uint num_k_tiles = (K + 15u) >> 4u;
    for (uint kt = 0u; kt < num_k_tiles; ++kt) {
        uint k_base = kt * 16u;
        [ForceUnroll]
        for (uint ld = 0u; ld < 4u; ++ld) {
            uint idx = linear_tid * 4u + ld;
            uint am = idx >> 4u;
            uint ak = idx & 15u;
            uint gm = tile_m * 64u + am;
            uint gk = k_base + ak;
            float va = 0.0f;
            if (gm < M && gk < K) {
                uint b = gm / in_sp;
                uint sp = gm % in_sp;
                uint iw = sp % uint(IW);
                uint ih = (sp / uint(IW)) % uint(IH);
                uint id_i = sp / (uint(IH) * uint(IW));
                uint cog = gk / k_sp;
                uint kr = gk % k_sp;
                uint kw = kr % uint(KW);
                uint kh = (kr / uint(KW)) % uint(KH);
                uint kd = kr / (uint(KH) * uint(KW));
                int num_d = int(id_i) + PD - int(kd * uint(DD));
                int num_h = int(ih) + PH - int(kh * uint(DH));
                int num_w = int(iw) + PW - int(kw * uint(DW));
                if (num_d >= 0 && num_h >= 0 && num_w >= 0
                    && (uint(num_d) % uint(SD)) == 0u
                    && (uint(num_h) % uint(SH)) == 0u
                    && (uint(num_w) % uint(SW)) == 0u) {
                    uint od = uint(num_d) / uint(SD);
                    uint oh = uint(num_h) / uint(SH);
                    uint ow = uint(num_w) / uint(SW);
                    if (od < uint(OD) && oh < uint(OH) && ow < uint(OW)) {
                        uint co = grp * uint(COG) + cog;
                        va = dy[((b * uint(CO) + co) * out_sp) + (od * uint(OH) + oh) * uint(OW) + ow];
                    }
                }
            }
            As[ak][am] = va;

            uint bk = idx >> 6u;
            uint bn = idx & 63u;
            uint gk_b = k_base + bk;
            uint gn = tile_n * 64u + bn;
            float vb = 0.0f;
            if (gk_b < K && gn < N) {
                uint cog = gk_b / k_sp;
                uint kr = gk_b % k_sp;
                uint co = grp * uint(COG) + cog;
                vb = w[(co * N + gn) * k_sp + kr];
            }
            Bs[bk][bn] = vb;
        }
        GroupMemoryBarrierWithGroupSync();

        [ForceUnroll]
        for (uint kk = 0u; kk < 16u; ++kk) {
            float a0 = As[kk][ty * 4u + 0u];
            float a1 = As[kk][ty * 4u + 1u];
            float a2 = As[kk][ty * 4u + 2u];
            float a3 = As[kk][ty * 4u + 3u];
            float b0 = Bs[kk][tx * 4u + 0u];
            float b1 = Bs[kk][tx * 4u + 1u];
            float b2 = Bs[kk][tx * 4u + 2u];
            float b3 = Bs[kk][tx * 4u + 3u];
            acc00 = fma(a0, b0, acc00); acc01 = fma(a0, b1, acc01); acc02 = fma(a0, b2, acc02); acc03 = fma(a0, b3, acc03);
            acc10 = fma(a1, b0, acc10); acc11 = fma(a1, b1, acc11); acc12 = fma(a1, b2, acc12); acc13 = fma(a1, b3, acc13);
            acc20 = fma(a2, b0, acc20); acc21 = fma(a2, b1, acc21); acc22 = fma(a2, b2, acc22); acc23 = fma(a2, b3, acc23);
            acc30 = fma(a3, b0, acc30); acc31 = fma(a3, b1, acc31); acc32 = fma(a3, b2, acc32); acc33 = fma(a3, b3, acc33);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    float r0[4] = { acc00, acc01, acc02, acc03 };
    float r1[4] = { acc10, acc11, acc12, acc13 };
    float r2[4] = { acc20, acc21, acc22, acc23 };
    float r3[4] = { acc30, acc31, acc32, acc33 };
    uint base_m = tile_m * 64u + ty * 4u;
    uint base_n = tile_n * 64u + tx * 4u;

    [ForceUnroll]
    for (uint j = 0u; j < 4u; ++j) {
        uint gn = base_n + j;
        if (gn < N) {
            uint cin = grp * N + gn;
            if (base_m + 0u < M) { uint m0 = base_m + 0u; dx[((m0 / in_sp) * uint(CI) + cin) * in_sp + (m0 % in_sp)] = r0[j]; }
            if (base_m + 1u < M) { uint m1 = base_m + 1u; dx[((m1 / in_sp) * uint(CI) + cin) * in_sp + (m1 % in_sp)] = r1[j]; }
            if (base_m + 2u < M) { uint m2 = base_m + 2u; dx[((m2 / in_sp) * uint(CI) + cin) * in_sp + (m2 % in_sp)] = r2[j]; }
            if (base_m + 3u < M) { uint m3 = base_m + 3u; dx[((m3 / in_sp) * uint(CI) + cin) * in_sp + (m3 % in_sp)] = r3[j]; }
        }
    }
}
