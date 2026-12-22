// One row reduction for X -> Y and (Y, dY) -> dX. The host selects the
// metadata source, scalar carrier types and subgroup implementation.

#if INX_SM_BACKWARD
#if INX_SM_INPUT == 0
[[vk::binding(0, 0)]] StructuredBuffer<float> Y;
#else
[[vk::binding(0, 0)]] StructuredBuffer<uint> Y;
#endif
#if INX_SM_GRAD == 0
[[vk::binding(1, 0)]] StructuredBuffer<float> dY;
#else
[[vk::binding(1, 0)]] StructuredBuffer<uint> dY;
#endif
#if INX_SM_OUTPUT == 0
[[vk::binding(2, 0)]] RWStructuredBuffer<float> dX;
#else
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> dX;
#endif
#define SM_OUTPUT dX
#define SM_INPUT Y
#else
#if INX_SM_INPUT == 0
[[vk::binding(0, 0)]] StructuredBuffer<float> X;
#else
[[vk::binding(0, 0)]] StructuredBuffer<uint> X;
#endif
#if INX_SM_OUTPUT == 0
[[vk::binding(1, 0)]] RWStructuredBuffer<float> Y;
#else
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> Y;
#endif
#define SM_OUTPUT Y
#define SM_INPUT X
#endif

float load_input(uint pos)
{
#if INX_SM_INPUT == 0
    return SM_INPUT[pos];
#else
    return tio_load(SM_INPUT, pos, INX_SM_INPUT);
#endif
}

#if INX_SM_BACKWARD
float load_grad(uint pos)
{
#if INX_SM_GRAD == 0
    return dY[pos];
#else
    return tio_load(dY, pos, INX_SM_GRAD);
#endif
}
#endif

struct RowStats
{
    float maximum;
    float sum;
    float logSum;
};

RowStats reduce_row(uint base, uint width, uint inner, uint lane, bool logMode)
{
    RowStats stats;
    stats.maximum = 0.0f;
    stats.logSum = 0.0f;
#if INX_SM_BACKWARD
    float dot = 0.0f;
    for (uint k = lane; k < width; k += 256u) {
        uint pos = base + k * inner;
        float grad = load_grad(pos);
        dot += logMode ? grad : grad * load_input(pos);
    }
    stats.sum = wg_reduce_sum_a(dot, lane);
#else
    float laneMax = asfloat(0xFF800000u);
    for (uint k = lane; k < width; k += 256u)
        laneMax = max(laneMax, load_input(base + k * inner));
    stats.maximum = wg_reduce_max_a(laneMax, lane);

    float laneSum = 0.0f;
    for (uint k = lane; k < width; k += 256u)
        laneSum += exp(load_input(base + k * inner) - stats.maximum);
    stats.sum = max(wg_reduce_sum_b(laneSum, lane), 1.0e-38f);
    stats.logSum = log(stats.sum);
#endif
    return stats;
}

float evaluate(uint pos, RowStats stats, bool logMode)
{
    float value = load_input(pos);
#if INX_SM_BACKWARD
    float grad = load_grad(pos);
    return logMode ? grad - exp(value) * stats.sum : value * (grad - stats.sum);
#else
    float shifted = value - stats.maximum;
    return logMode ? shifted - stats.logSum : exp(shifted) / stats.sum;
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint lane = gtid.x;
#if INX_SM_STATIC
    uint fibers = uint(ROWS);
    uint width = uint(COLS);
    uint inner = uint(max(INNER_STRIDE, 1));
    bool logMode = LOG_MODE != 0;
    uint stride = uint(GROUPS_X);
#else
    uint fibers = meta_u(0u);
    uint width = meta_u(1u);
    uint inner = meta_u(2u);
    bool logMode = meta_i(3u) != 0;
    uint stride = meta_u(4u);
#endif
    uint fiber = gid.y * stride + gid.x;
    if (fiber >= fibers)
        return;
    uint base = (fiber / inner) * width * inner + (fiber % inner);
    RowStats stats = reduce_row(base, width, inner, lane, logMode);

#if INX_SM_OUTPUT != 0 && INX_SM_PAIR_OUTPUT
    // The dispatch only enables paired writes for aligned, contiguous rows.
    for (uint pair = lane; pair < (width >> 1u); pair += 256u) {
        uint pos = base + pair * 2u;
        float first = evaluate(pos, stats, logMode);
        float second = evaluate(pos + 1u, stats, logMode);
        SM_OUTPUT[pos >> 1u] = tio_pack_pair(first, second, INX_SM_OUTPUT);
    }
#else
    for (uint k = lane; k < width; k += 256u) {
        uint pos = base + k * inner;
        float value = evaluate(pos, stats, logMode);
#if INX_SM_OUTPUT == 0
        SM_OUTPUT[pos] = value;
#else
        tio_store_unaligned16(SM_OUTPUT, pos, value, INX_SM_OUTPUT);
#endif
    }
#endif
}
