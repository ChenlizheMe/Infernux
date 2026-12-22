// Each workgroup owns key/value rows, accumulating all query heads in its GQA group.
[[vk::binding(0, 0)]] StructuredBuffer<INPUT_WORD> Q;
[[vk::binding(1, 0)]] StructuredBuffer<INPUT_WORD> K_buf;
[[vk::binding(2, 0)]] StructuredBuffer<INPUT_WORD> V_buf;
#if FA_STATIC
[[vk::binding(3, 0)]] StructuredBuffer<float> O_buf;
[[vk::binding(4, 0)]] StructuredBuffer<float> dO_buf;
[[vk::binding(5, 0)]] StructuredBuffer<float> LSE_buf;
#else
[[vk::binding(3, 0)]] StructuredBuffer<uint> dO_buf;
[[vk::binding(4, 0)]] StructuredBuffer<float> stats_buf;
[[vk::binding(5, 0)]] StructuredBuffer<uint> mask_buf;
#endif
[[vk::binding(6, 0)]] RWStructuredBuffer<INPUT_WORD> dK_buf;
[[vk::binding(7, 0)]] RWStructuredBuffer<INPUT_WORD> dV_buf;

groupshared float sQ[BC_COLS * D_STRIDE];
groupshared float sdO[BC_COLS * D_STRIDE];
groupshared float sLSE[BC_COLS];
groupshared float sD[BC_COLS];

void store_key_pair(uint base, uint col, uint width, float2 values)
{
#if FA_STATIC
    store_float_pair(dK_buf, base, col, width, values);
#elif FA_KEY_TYPE == 0
    store_word_pair(dK_buf, base, col, width, values);
#elif FA_KEY_ALIGNED
    store_aligned_pair(dK_buf, base, col, width, values, FA_KEY_TYPE);
#else
    store_unaligned_pair(dK_buf, base, col, width, values, FA_KEY_TYPE);
#endif
}

void store_value_pair(uint base, uint col, uint width, float2 values)
{
#if FA_STATIC
    store_float_pair(dV_buf, base, col, width, values);
#elif FA_VALUE_TYPE == 0
    store_word_pair(dV_buf, base, col, width, values);
#elif FA_VALUE_ALIGNED
    store_aligned_pair(dV_buf, base, col, width, values, FA_VALUE_TYPE);
#else
    store_unaligned_pair(dV_buf, base, col, width, values, FA_VALUE_TYPE);
#endif
}

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint tid = gtid.x;
    uint rowLane = tid / T_D_LANES;
    uint lane = tid % T_D_LANES;
    AttentionShape shape = attention_shape();
    uint workgroup = gid.y * shape.groupsX + gid.x;
    uint head = workgroup / shape.tiles;
    if (head >= shape.keyHeads)
        return;

    uint tile = workgroup % shape.tiles;
    uint key = tile * BR_ROWS + rowLane;
    bool valid = key < shape.keyLength;
    uint row = head * shape.keyLength + min(key, shape.keyLength - 1u);
    uint D = shape.qkWidth;
    uint Dv = shape.valueWidth;
    float k[K_PT];
    float v[K_PT];
    float dk[K_PT];
    float dv[K_PT];
    [ForceUnroll]
    for (uint p = 0u; p < K_PAIRS; ++p) {
        uint col = (p * T_D_LANES + lane) * 2u;
        k[p * 2u] = (valid && col < D) ? READ_WORD(K_buf, row * D + col, FA_KEY_TYPE) : 0.0f;
        k[p * 2u + 1u] = (valid && col + 1u < D) ? READ_WORD(K_buf, row * D + col + 1u, FA_KEY_TYPE) : 0.0f;
        v[p * 2u] = (valid && col < Dv) ? READ_WORD(V_buf, row * Dv + col, FA_VALUE_TYPE) : 0.0f;
        v[p * 2u + 1u] = (valid && col + 1u < Dv) ? READ_WORD(V_buf, row * Dv + col + 1u, FA_VALUE_TYPE) : 0.0f;
        dk[p * 2u] = 0.0f;
        dk[p * 2u + 1u] = 0.0f;
        dv[p * 2u] = 0.0f;
        dv[p * 2u + 1u] = 0.0f;
    }

    uint firstQuery = shape.causal ? uint(max(0, int(tile * BR_ROWS) - shape.causalShift)) : 0u;
    uint headGroupSize = max(1u, shape.queryHeads / max(1u, shape.keyHeads));
    for (uint groupHead = 0u; groupHead < headGroupSize; ++groupHead) {
        uint queryHead = head * headGroupSize + groupHead;
        for (uint start = firstQuery; start < shape.queryLength; start += BC_COLS) {
            for (uint index = tid; index < BC_COLS * D; index += 128u) {
                uint r = index / D;
                uint col = index % D;
                uint query = start + r;
                sQ[r * D_STRIDE + col] = query < shape.queryLength ? READ_WORD(Q, (queryHead * shape.queryLength + query) * D + col, FA_QUERY_TYPE) : 0.0f;
            }
            for (uint index = tid; index < BC_COLS * Dv; index += 128u) {
                uint r = index / Dv;
                uint col = index % Dv;
                uint query = start + r;
                sdO[r * D_STRIDE + col] = query < shape.queryLength ? READ_WORD(dO_buf, (queryHead * shape.queryLength + query) * Dv + col, FA_GRAD_TYPE) : 0.0f;
            }
            for (uint r = tid; r < BC_COLS; r += 128u) {
                uint query = start + r;
                uint qRow = queryHead * shape.queryLength + query;
#if FA_STATIC
                sLSE[r] = query < shape.queryLength ? LSE_buf[qRow] : NEGATIVE_INFINITY;
#else
                sLSE[r] = query < shape.queryLength ? stats_buf[qRow] : NEGATIVE_INFINITY;
                sD[r] = query < shape.queryLength ? stats_buf[shape.queryHeads * shape.queryLength + qRow] : 0.0f;
#endif
            }
            GroupMemoryBarrierWithGroupSync();

#if FA_STATIC
            // The static Plan owns saved LSE. Recompute the row delta from
            // its existing output without allocating or dispatching a stats pass.
            for (uint block = 0u; block < BC_COLS; block += BR_ROWS) {
                uint r = block + rowLane;
                uint query = start + r;
                float partialDelta = 0.0f;
                if (r < BC_COLS && query < shape.queryLength) {
                    uint outputBase = (queryHead * shape.queryLength + query) * Dv;
                    [ForceUnroll]
                    for (uint p = 0u; p < K_PAIRS; ++p) {
                        uint col = (p * T_D_LANES + lane) * 2u;
                        uint tilePos = r * D_STRIDE + col;
                        if (col < Dv) partialDelta = fma(O_buf[outputBase + col], sdO[tilePos], partialDelta);
                        if (col + 1u < Dv) partialDelta = fma(O_buf[outputBase + col + 1u], sdO[tilePos + 1u], partialDelta);
                    }
                }
                float delta = flash_row_sum(partialDelta, tid, lane);
                if (r < BC_COLS && lane == 0u)
                    sD[r] = delta;
            }
            GroupMemoryBarrierWithGroupSync();
#endif

            uint count = min(BC_COLS, shape.queryLength - start);
            for (uint r = 0u; r < count; ++r) {
                float lse = sLSE[r];
                bool active = valid && !isinf(lse) && !isnan(lse);
                float partialScore = 0.0f;
                float partialGrad = 0.0f;
                if (active) {
                    [ForceUnroll]
                    for (uint p = 0u; p < K_PAIRS; ++p) {
                        uint col = (p * T_D_LANES + lane) * 2u;
                        uint tilePos = r * D_STRIDE + col;
                        if (col < D) partialScore = fma(sQ[tilePos], k[p * 2u], partialScore);
                        if (col + 1u < D) partialScore = fma(sQ[tilePos + 1u], k[p * 2u + 1u], partialScore);
                        if (col < Dv) partialGrad = fma(sdO[tilePos], v[p * 2u], partialGrad);
                        if (col + 1u < Dv) partialGrad = fma(sdO[tilePos + 1u], v[p * 2u + 1u], partialGrad);
                    }
                }
                float2 reduced = flash_row_sum2(float2(partialScore, partialGrad), tid, lane);
                float score = reduced.x;
                if (!active)
                    continue;
                if (!ACCEPT_SCORE(shape, queryHead, start + r, key, score))
                    continue;
                float probability = exp(score - lse);
                float scoreGrad = probability * (reduced.y - sD[r]) * shape.scale;
                [ForceUnroll]
                for (uint p = 0u; p < K_PAIRS; ++p) {
                    uint col = (p * T_D_LANES + lane) * 2u;
                    uint tilePos = r * D_STRIDE + col;
                    if (col < Dv) dv[p * 2u] = fma(probability, sdO[tilePos], dv[p * 2u]);
                    if (col + 1u < Dv) dv[p * 2u + 1u] = fma(probability, sdO[tilePos + 1u], dv[p * 2u + 1u]);
                    if (col < D) dk[p * 2u] = fma(scoreGrad, sQ[tilePos], dk[p * 2u]);
                    if (col + 1u < D) dk[p * 2u + 1u] = fma(scoreGrad, sQ[tilePos + 1u], dk[p * 2u + 1u]);
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    if (!valid)
        return;
    [ForceUnroll]
    for (uint p = 0u; p < K_PAIRS; ++p) {
        uint col = (p * T_D_LANES + lane) * 2u;
        store_key_pair(row * D, col, D, float2(dk[p * 2u], dk[p * 2u + 1u]));
        store_value_pair(row * Dv, col, Dv, float2(dv[p * 2u], dv[p * 2u + 1u]));
    }
}
