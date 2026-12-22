// All attention passes use contiguous subgroup lanes within one logical row.
static const uint T_D_LANES = uint(FA_LANES);

#if !FA_SHUFFLE
#if FA_DELTA
groupshared float sDeltaRed[256];
#else
groupshared float2 sFlashRed[128];
#endif
#endif

float flash_row_sum(float value, uint tid, uint lane)
{
#if !FA_SHUFFLE
#if FA_DELTA
    sDeltaRed[tid] = value;
#else
    sFlashRed[tid].x = value;
#endif
    GroupMemoryBarrierWithGroupSync();
#endif
    [ForceUnroll]
    for (uint offset = T_D_LANES >> 1u; offset > 0u; offset >>= 1u) {
#if FA_SHUFFLE
        value += WaveReadLaneAt(value, WaveGetLaneIndex() ^ offset);
#else
        if (lane < offset) {
#if FA_DELTA
            sDeltaRed[tid] += sDeltaRed[tid + offset];
#else
            sFlashRed[tid].x += sFlashRed[tid + offset].x;
#endif
        }
        GroupMemoryBarrierWithGroupSync();
#endif
    }
#if !FA_SHUFFLE
#if FA_DELTA
    value = sDeltaRed[tid - lane];
#else
    value = sFlashRed[tid - lane].x;
    // Protect the final read when the next score starts a fresh reduction.
    GroupMemoryBarrierWithGroupSync();
#endif
#endif
    return value;
}

#if !FA_DELTA
float2 flash_row_sum2(float2 value, uint tid, uint lane)
{
#if !FA_SHUFFLE
    sFlashRed[tid] = value;
    GroupMemoryBarrierWithGroupSync();
#endif
    [ForceUnroll]
    for (uint offset = T_D_LANES >> 1u; offset > 0u; offset >>= 1u) {
#if FA_SHUFFLE
        value += WaveReadLaneAt(value, WaveGetLaneIndex() ^ offset);
#else
        if (lane < offset)
            sFlashRed[tid] += sFlashRed[tid + offset];
        GroupMemoryBarrierWithGroupSync();
#endif
    }
#if !FA_SHUFFLE
    value = sFlashRed[tid - lane];
    GroupMemoryBarrierWithGroupSync();
#endif
    return value;
}

#if FA_STATIC
static const uint BC_COLS = uint(BC);
static const uint D_CAPACITY = uint(D_CAP);
#define INPUT_WORD float
#define READ_WORD(buffer, index, dtype) buffer[index]
#else
static const uint BC_COLS = uint(FA_TILE);
static const uint D_CAPACITY = uint(FA_CAPACITY);
#define INPUT_WORD uint
#define READ_WORD(buffer, index, dtype) tio_load(buffer, index, dtype)
#endif

static const uint BR_ROWS = 128u / T_D_LANES;
static const uint K_PT = D_CAPACITY / T_D_LANES;
static const uint K_PAIRS = K_PT / 2u;
static const uint D_STRIDE = D_CAPACITY + 2u;
static const float NEGATIVE_INFINITY = asfloat(0xFF800000u);

struct AttentionShape
{
    uint queryHeads;
    uint keyHeads;
    uint queryLength;
    uint keyLength;
    uint qkWidth;
    uint valueWidth;
    uint tiles;
    uint groupsX;
    int causalShift;
    bool causal;
    float scale;
#if !FA_STATIC
    uint batchQueryHeads;
    int maskMode;
    uint4 maskStrides;
#endif
};

AttentionShape attention_shape()
{
    AttentionShape shape;
#if FA_STATIC
    shape.queryHeads = uint(BH_COUNT);
    shape.keyHeads = uint(HKV_COUNT);
    shape.queryLength = uint(LQ_LEN);
    shape.keyLength = uint(LK_LEN);
    shape.qkWidth = uint(D_DIM);
    shape.valueWidth = uint(DV_DIM);
#if FA_KEY_VALUE
    shape.tiles = uint(KV_TILES);
#else
    shape.tiles = uint(Q_TILES);
#endif
    shape.groupsX = uint(GROUPS_X);
    shape.causal = IS_CAUSAL != 0;
    shape.scale = asfloat(uint(SM_SCALE_BITS));
#else
    uint batches = meta_u(0u);
    shape.batchQueryHeads = meta_u(1u);
    shape.queryHeads = batches * shape.batchQueryHeads;
    shape.keyHeads = batches * meta_u(2u);
    shape.queryLength = meta_u(3u);
    shape.keyLength = meta_u(4u);
    shape.qkWidth = meta_u(5u);
    shape.valueWidth = meta_u(6u);
    shape.causal = meta_i(7u) != 0;
    shape.maskMode = meta_i(8u);
    shape.scale = meta_f(9u);
    shape.tiles = meta_u(10u);
    shape.groupsX = meta_u(11u);
    shape.maskStrides = uint4(meta_u(12u), meta_u(13u), meta_u(14u), meta_u(15u));
#endif
    shape.causalShift = max(0, int(shape.keyLength) - int(shape.queryLength));
    return shape;
}

bool attention_score(AttentionShape shape, uint head, uint query, uint key,
#if !FA_STATIC
                     StructuredBuffer<uint> mask,
#endif
                     inout float score)
{
    if (shape.causal && int(key) > int(query) + shape.causalShift)
        return false;
    score *= shape.scale;
#if !FA_STATIC
    if (shape.maskMode != 0) {
        uint batch = head / shape.batchQueryHeads;
        uint batchHead = head % shape.batchQueryHeads;
        uint index = batch * shape.maskStrides.x + batchHead * shape.maskStrides.y
                   + query * shape.maskStrides.z + key * shape.maskStrides.w;
        if (shape.maskMode == 1)
            return ((mask[index >> 2u] >> ((index & 3u) * 8u)) & 0xFFu) != 0u;
        float additive = tio_load(mask, index, FA_MASK_TYPE);
        if (additive <= -1.0e30f)
            return false;
        score += additive;
    }
#endif
    return true;
}

#if FA_STATIC
#define ACCEPT_SCORE(shape, head, row, col, score) attention_score(shape, head, row, col, score)
#else
#define ACCEPT_SCORE(shape, head, row, col, score) attention_score(shape, head, row, col, mask_buf, score)
#endif

#if FA_STATIC
void store_float_pair(RWStructuredBuffer<float> output, uint base, uint col, uint width, float2 values)
{
    if (col < width) output[base + col] = values.x;
    if (col + 1u < width) output[base + col + 1u] = values.y;
}
#else
void store_word_pair(RWStructuredBuffer<uint> output, uint base, uint col, uint width, float2 values)
{
    if (col < width) output[base + col] = asuint(values.x);
    if (col + 1u < width) output[base + col + 1u] = asuint(values.y);
}

void store_aligned_pair(RWStructuredBuffer<uint> output, uint base, uint col, uint width, float2 values, int dtype)
{
    if (col + 1u < width)
        output[(base + col) >> 1u] = tio_pack_pair(values.x, values.y, dtype);
}

void store_unaligned_pair(RWStructuredBuffer<uint> output, uint base, uint col, uint width, float2 values, int dtype)
{
    if (col < width) tio_store_unaligned16(output, base + col, values.x, dtype);
    if (col + 1u < width) tio_store_unaligned16(output, base + col + 1u, values.y, dtype);
}
#endif
#endif
