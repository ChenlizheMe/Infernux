// Each workgroup owns query rows. Forward integrates their softmax online;
// the adjoint reconstructs each probability from the saved log-sum-exp.
[[vk::binding(0, 0)]] StructuredBuffer<INPUT_WORD> Q;
[[vk::binding(1, 0)]] StructuredBuffer<INPUT_WORD> K_buf;
[[vk::binding(2, 0)]] StructuredBuffer<INPUT_WORD> V_buf;
#if FA_BACKWARD
#if FA_STATIC
[[vk::binding(3, 0)]] StructuredBuffer<float> O_buf;
[[vk::binding(4, 0)]] StructuredBuffer<float> dO_buf;
[[vk::binding(5, 0)]] StructuredBuffer<float> LSE_buf;
#else
[[vk::binding(3, 0)]] StructuredBuffer<uint> dO_buf;
[[vk::binding(4, 0)]] StructuredBuffer<float> stats_buf;
[[vk::binding(5, 0)]] StructuredBuffer<uint> mask_buf;
#endif
[[vk::binding(6, 0)]] RWStructuredBuffer<INPUT_WORD> dQ_buf;
#define ROW_OUTPUT dQ_buf
#else
#if FA_STATIC
[[vk::binding(3, 0)]] RWStructuredBuffer<float> O_buf;
#if FA_WRITE_LSE
[[vk::binding(4, 0)]] RWStructuredBuffer<float> LSE_buf;
#endif
#else
[[vk::binding(3, 0)]] StructuredBuffer<uint> mask_buf;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> O_buf;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> LSE_buf;
#endif
#define ROW_OUTPUT O_buf
#endif

groupshared float sK[BC_COLS * D_STRIDE];
groupshared float sV[BC_COLS * D_STRIDE];

void store_query_pair(uint base, uint col, uint width, float2 values)
{
#if FA_STATIC
    store_float_pair(ROW_OUTPUT, base, col, width, values);
#elif FA_OUTPUT_TYPE == 0
    store_word_pair(ROW_OUTPUT, base, col, width, values);
#elif FA_OUTPUT_ALIGNED
    store_aligned_pair(ROW_OUTPUT, base, col, width, values, FA_OUTPUT_TYPE);
#else
    store_unaligned_pair(ROW_OUTPUT, base, col, width, values, FA_OUTPUT_TYPE);
#endif
}

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint tid = gtid.x;
    uint lane = tid % T_D_LANES;
    AttentionShape shape = attention_shape();
    uint workgroup = gid.y * shape.groupsX + gid.x;
    uint head = workgroup / shape.tiles;
    if (head >= shape.queryHeads)
        return;

    uint tile = workgroup % shape.tiles;
    uint query = tile * BR_ROWS + tid / T_D_LANES;
    bool valid = query < shape.queryLength;
    uint headGroupSize = shape.queryHeads / max(1u, shape.keyHeads);
    uint kvHead = head / max(1u, headGroupSize);
    uint qRow = head * shape.queryLength + min(query, shape.queryLength - 1u);
    uint D = shape.qkWidth;
    uint Dv = shape.valueWidth;
    float q[K_PT];
    float acc[K_PT];
#if FA_BACKWARD
    float gradOutput[K_PT];
#if FA_STATIC
    float deltaPart = 0.0f;
#endif
#endif

    [ForceUnroll]
    for (uint p = 0u; p < K_PAIRS; ++p) {
        uint col = (p * T_D_LANES + lane) * 2u;
        q[p * 2u] = (valid && col < D) ? READ_WORD(Q, qRow * D + col, FA_QUERY_TYPE) : 0.0f;
        q[p * 2u + 1u] = (valid && col + 1u < D) ? READ_WORD(Q, qRow * D + col + 1u, FA_QUERY_TYPE) : 0.0f;
#if FA_BACKWARD
        gradOutput[p * 2u] = (valid && col < Dv) ? READ_WORD(dO_buf, qRow * Dv + col, FA_GRAD_TYPE) : 0.0f;
        gradOutput[p * 2u + 1u] = (valid && col + 1u < Dv) ? READ_WORD(dO_buf, qRow * Dv + col + 1u, FA_GRAD_TYPE) : 0.0f;
#if FA_STATIC
        if (valid && col < Dv) deltaPart = fma(O_buf[qRow * Dv + col], gradOutput[p * 2u], deltaPart);
        if (valid && col + 1u < Dv) deltaPart = fma(O_buf[qRow * Dv + col + 1u], gradOutput[p * 2u + 1u], deltaPart);
#endif
#endif
        acc[p * 2u] = 0.0f;
        acc[p * 2u + 1u] = 0.0f;
    }

#if FA_BACKWARD
#if FA_STATIC
    float delta = flash_row_sum(deltaPart, tid, lane);
    float lse = valid ? LSE_buf[qRow] : NEGATIVE_INFINITY;
#else
    float delta = valid ? stats_buf[shape.queryHeads * shape.queryLength + qRow] : 0.0f;
    float lse = valid ? stats_buf[qRow] : NEGATIVE_INFINITY;
#endif
    bool active = valid && !isinf(lse) && !isnan(lse);
#else
    bool active = valid;
    float rowMax = NEGATIVE_INFINITY;
    float rowSum = 0.0f;
#endif

    uint maxKey = shape.keyLength;
    if (shape.causal)
        maxKey = uint(clamp(int((tile + 1u) * BR_ROWS) + shape.causalShift, 0, int(maxKey)));
    for (uint start = 0u; start < maxKey; start += BC_COLS) {
        for (uint index = tid; index < BC_COLS * D; index += 128u) {
            uint r = index / D;
            uint col = index % D;
            uint key = start + r;
            sK[r * D_STRIDE + col] = key < maxKey ? READ_WORD(K_buf, (kvHead * shape.keyLength + key) * D + col, FA_KEY_TYPE) : 0.0f;
        }
        for (uint index = tid; index < BC_COLS * Dv; index += 128u) {
            uint r = index / Dv;
            uint col = index % Dv;
            uint key = start + r;
            sV[r * D_STRIDE + col] = key < maxKey ? READ_WORD(V_buf, (kvHead * shape.keyLength + key) * Dv + col, FA_VALUE_TYPE) : 0.0f;
        }
        GroupMemoryBarrierWithGroupSync();

        uint count = min(BC_COLS, maxKey - start);
        for (uint r = 0u; r < count; ++r) {
            float partialScore = 0.0f;
#if FA_BACKWARD
            float partialGrad = 0.0f;
#endif
            if (active) {
                [ForceUnroll]
                for (uint p = 0u; p < K_PAIRS; ++p) {
                    uint col = (p * T_D_LANES + lane) * 2u;
                    uint tilePos = r * D_STRIDE + col;
                    if (col < D) partialScore = fma(q[p * 2u], sK[tilePos], partialScore);
                    if (col + 1u < D) partialScore = fma(q[p * 2u + 1u], sK[tilePos + 1u], partialScore);
#if FA_BACKWARD
                    if (col < Dv) partialGrad = fma(gradOutput[p * 2u], sV[tilePos], partialGrad);
                    if (col + 1u < Dv) partialGrad = fma(gradOutput[p * 2u + 1u], sV[tilePos + 1u], partialGrad);
#endif
                }
            }
#if FA_BACKWARD
            float2 reduced = flash_row_sum2(float2(partialScore, partialGrad), tid, lane);
            float score = reduced.x;
#else
            float score = flash_row_sum(partialScore, tid, lane);
#endif
            if (!active)
                continue;
            if (!ACCEPT_SCORE(shape, head, query, start + r, score))
                continue;

#if FA_BACKWARD
            float probability = exp(score - lse);
            float scoreGrad = probability * (reduced.y - delta) * shape.scale;
#else
            float newMax = max(rowMax, score);
            float oldWeight = rowSum > 0.0f ? exp(rowMax - newMax) : 0.0f;
            float probability = exp(score - newMax);
            rowSum = rowSum * oldWeight + probability;
            rowMax = newMax;
#endif
            [ForceUnroll]
            for (uint p = 0u; p < K_PAIRS; ++p) {
                uint col = (p * T_D_LANES + lane) * 2u;
                uint tilePos = r * D_STRIDE + col;
#if FA_BACKWARD
                if (col < D) acc[p * 2u] = fma(scoreGrad, sK[tilePos], acc[p * 2u]);
                if (col + 1u < D) acc[p * 2u + 1u] = fma(scoreGrad, sK[tilePos + 1u], acc[p * 2u + 1u]);
#else
                if (col < Dv) acc[p * 2u] = fma(probability, sV[tilePos], acc[p * 2u] * oldWeight);
                if (col + 1u < Dv) acc[p * 2u + 1u] = fma(probability, sV[tilePos + 1u], acc[p * 2u + 1u] * oldWeight);
#endif
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (!valid)
        return;
#if FA_BACKWARD
    uint width = D;
    float normalization = 1.0f;
#else
    uint width = Dv;
    float normalization = rowSum > 0.0f ? 1.0f / rowSum : 0.0f;
#endif
    [ForceUnroll]
    for (uint p = 0u; p < K_PAIRS; ++p) {
        uint col = (p * T_D_LANES + lane) * 2u;
        store_query_pair(qRow * width, col, width, float2(acc[p * 2u], acc[p * 2u + 1u]) * normalization);
    }
#if !FA_BACKWARD && (FA_WRITE_LSE || !FA_STATIC)
    if (lane == 0u)
        LSE_buf[qRow] = rowSum > 0.0f ? rowMax + log(max(rowSum, 1.0e-38f)) : NEGATIVE_INFINITY;
#endif
}
