// LayerNorm and RMSNorm share row statistics, affine evaluation and adjoints.
// Static plans specialize the shape; eager calls supply metadata and packed I/O.
#if INX_NORM_STATIC
#define INPUT_WORD float
#define LOAD_INPUT(buffer, pos, dtype) buffer[pos]
#else
#define INPUT_WORD uint
#define LOAD_INPUT(buffer, pos, dtype) tio_load(buffer, pos, dtype)
#endif

[[vk::binding(0, 0)]] StructuredBuffer<INPUT_WORD> X;

#if INX_NORM_PARAM_GRAD
[[vk::binding(1, 0)]] StructuredBuffer<INPUT_WORD> dY;
#if !INX_NORM_STATIC || INX_NORM_CENTERED
[[vk::binding(2, 0)]] StructuredBuffer<float> mean_buf;
[[vk::binding(3, 0)]] StructuredBuffer<float> rstd_buf;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> dW;
#else
[[vk::binding(2, 0)]] StructuredBuffer<float> rstd_buf;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> dW;
#endif
#if !INX_NORM_STATIC
[[vk::binding(5, 0)]] RWStructuredBuffer<float> dB;
#endif

void parameter_gradient(uint col, uint lane, uint rows, uint width)
{
    if (col >= width)
        return;
#if INX_NORM_STATIC
    const bool needWeight = true;
#if INX_NORM_CENTERED
    const bool hasMean = true;
#endif
#else
    bool hasMean = meta_i(2u) != 0;
    bool needWeight = meta_i(3u) != 0;
    bool needBias = meta_i(4u) != 0;
#endif
    float weightGrad = 0.0f;
#if !INX_NORM_STATIC
    float biasGrad = 0.0f;
#endif
    for (uint row = lane; row < rows; row += 256u) {
        uint pos = row * width + col;
        float grad = LOAD_INPUT(dY, pos, INX_NORM_GRAD);
        if (needWeight) {
            float value = LOAD_INPUT(X, pos, INX_NORM_INPUT);
#if INX_NORM_STATIC && !INX_NORM_CENTERED
            weightGrad = fma(grad * value, rstd_buf[row], weightGrad);
#else
            float mean = hasMean ? mean_buf[row] : 0.0f;
            weightGrad = fma(grad, (value - mean) * rstd_buf[row], weightGrad);
#endif
        }
#if !INX_NORM_STATIC
        if (needBias)
            biasGrad += grad;
#endif
    }
#if INX_NORM_STATIC
    float total = wg_reduce_sum_a(weightGrad, lane);
    if (lane == 0u)
        dW[col] = total;
#else
    float2 total = wg_reduce_sum2_a(float2(weightGrad, biasGrad), lane);
    if (lane == 0u) {
        if (needWeight || col == 0u)
            dW[col] = total.x;
        if (needBias || col == 0u)
            dB[col] = total.y;
    }
#endif
}
#else
[[vk::binding(1, 0)]] StructuredBuffer<INPUT_WORD> W;

#if INX_NORM_OUTPUT == 0
#define OUTPUT_WORD float
#else
#define OUTPUT_WORD uint
#endif

#if INX_NORM_BACKWARD
[[vk::binding(2, 0)]] StructuredBuffer<INPUT_WORD> dY;
#if INX_NORM_STATIC
[[vk::binding(3, 0)]] RWStructuredBuffer<OUTPUT_WORD> dX;
#if INX_NORM_WRITE_MEAN
[[vk::binding(4, 0)]] RWStructuredBuffer<float> mu_out;
#endif
#if INX_NORM_WRITE_RSTD
[[vk::binding(4 + INX_NORM_WRITE_MEAN, 0)]] RWStructuredBuffer<float> rstd_out;
#endif
#elif INX_NORM_CENTERED
[[vk::binding(3, 0)]] StructuredBuffer<float> mean_buf;
[[vk::binding(4, 0)]] StructuredBuffer<float> rstd_buf;
[[vk::binding(5, 0)]] RWStructuredBuffer<OUTPUT_WORD> dX;
#else
[[vk::binding(3, 0)]] StructuredBuffer<float> rstd_buf;
[[vk::binding(4, 0)]] RWStructuredBuffer<OUTPUT_WORD> dX;
#endif
#define NORM_OUTPUT dX
#else
#if INX_NORM_CENTERED && (!INX_NORM_STATIC || INX_NORM_BIAS)
[[vk::binding(2, 0)]] StructuredBuffer<INPUT_WORD> B_bias;
[[vk::binding(3, 0)]] RWStructuredBuffer<OUTPUT_WORD> Y;
#else
[[vk::binding(2, 0)]] RWStructuredBuffer<OUTPUT_WORD> Y;
#endif
#if !INX_NORM_STATIC
#if INX_NORM_CENTERED
[[vk::binding(4, 0)]] RWStructuredBuffer<float> mean_buf;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> rstd_buf;
#else
[[vk::binding(3, 0)]] RWStructuredBuffer<float> rstd_buf;
#endif
#endif
#define NORM_OUTPUT Y
#endif

float load_weight(uint col, bool hasWeight)
{
    return hasWeight ? LOAD_INPUT(W, col, INX_NORM_WEIGHT) : 1.0f;
}

struct RowStats
{
    float mean;
    float rstd;
    float gradMean;
    float gradProjection;
};

RowStats reduce_row(uint row, uint base, uint width, uint lane, float eps, bool hasWeight)
{
    RowStats stats = {0.0f, 0.0f, 0.0f, 0.0f};
    float invWidth = 1.0f / float(max(width, 1u));
#if !INX_NORM_STATIC && INX_NORM_BACKWARD
    stats.rstd = rstd_buf[row];
#if INX_NORM_CENTERED
    stats.mean = mean_buf[row];
#endif
#else
    float sum = 0.0f;
    float squareSum = 0.0f;
    for (uint col = lane; col < width; col += 256u) {
        uint pos = base + col;
        float value = LOAD_INPUT(X, pos, INX_NORM_INPUT);
        squareSum = fma(value, value, squareSum);
#if INX_NORM_CENTERED
        sum += value;
#elif INX_NORM_BACKWARD
        float grad = LOAD_INPUT(dY, pos, INX_NORM_GRAD) * load_weight(col, hasWeight);
        sum = fma(grad, value, sum);
#endif
    }
#if INX_NORM_CENTERED
    float2 total = wg_reduce_sum2_a(float2(sum, squareSum), lane);
    stats.mean = total.x * invWidth;
    stats.rstd = rsqrt(max(0.0f, total.y * invWidth - stats.mean * stats.mean) + eps);
#elif INX_NORM_BACKWARD
    float2 total = wg_reduce_sum2_a(float2(squareSum, sum), lane);
    stats.rstd = rsqrt(total.x * invWidth + eps);
    stats.gradProjection = total.y * stats.rstd * stats.rstd * stats.rstd * invWidth;
#else
    stats.rstd = rsqrt(wg_reduce_sum_a(squareSum, lane) / float(max(width, 1u)) + eps);
#endif
#endif

#if INX_NORM_BACKWARD && (INX_NORM_CENTERED || !INX_NORM_STATIC)
    float gradSum = 0.0f;
    float projected = 0.0f;
    for (uint col = lane; col < width; col += 256u) {
        uint pos = base + col;
        float value = LOAD_INPUT(X, pos, INX_NORM_INPUT);
        float grad = LOAD_INPUT(dY, pos, INX_NORM_GRAD) * load_weight(col, hasWeight);
#if INX_NORM_CENTERED
        gradSum += grad;
        projected = fma(grad, (value - stats.mean) * stats.rstd, projected);
#else
        projected = fma(grad, value, projected);
#endif
    }
#if INX_NORM_CENTERED
    // Static backward has already used reduction bank A for row statistics.
#if INX_NORM_STATIC
    float2 totalGrad = wg_reduce_sum2_b(float2(gradSum, projected), lane);
#else
    float2 totalGrad = wg_reduce_sum2_a(float2(gradSum, projected), lane);
#endif
    stats.gradMean = totalGrad.x * invWidth;
    stats.gradProjection = totalGrad.y * invWidth;
#else
    float dotGrad = wg_reduce_sum_a(projected, lane);
    stats.gradProjection = (dotGrad * stats.rstd * stats.rstd * stats.rstd) / float(max(width, 1u));
#endif
#endif
    return stats;
}

float evaluate(uint base, uint col, RowStats stats, bool hasWeight, bool hasBias)
{
    uint pos = base + col;
    float value = LOAD_INPUT(X, pos, INX_NORM_INPUT);
    float weight = load_weight(col, hasWeight);
#if INX_NORM_BACKWARD
    float grad = LOAD_INPUT(dY, pos, INX_NORM_GRAD) * weight;
#if INX_NORM_CENTERED
    float normalized = (value - stats.mean) * stats.rstd;
    return stats.rstd * (grad - stats.gradMean - normalized * stats.gradProjection);
#else
    return grad * stats.rstd - value * stats.gradProjection;
#endif
#else
#if INX_NORM_CENTERED
    float bias = 0.0f;
#if !INX_NORM_STATIC || INX_NORM_BIAS
    if (hasBias)
        bias = LOAD_INPUT(B_bias, col, INX_NORM_BIAS_TYPE);
#endif
    return fma((value - stats.mean) * stats.rstd, weight, bias);
#else
    return (value * stats.rstd) * weight;
#endif
#endif
}
#endif

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint lane = gtid.x;
#if INX_NORM_STATIC
    uint rows = uint(ROWS);
    uint width = uint(NORM_SIZE);
    uint stride = uint(GROUPS_X);
#else
    uint rows = meta_u(0u);
    uint width = meta_u(1u);
#if INX_NORM_PARAM_GRAD || (INX_NORM_CENTERED && !INX_NORM_BACKWARD)
    uint stride = meta_u(5u);
#elif INX_NORM_BACKWARD
    uint stride = meta_u(3u);
#else
    uint stride = meta_u(4u);
#endif
#endif
    uint index = gid.y * stride + gid.x;
#if INX_NORM_PARAM_GRAD
    parameter_gradient(index, lane, rows, width);
#else
    if (index >= rows)
        return;
#if INX_NORM_STATIC
    bool hasWeight = true;
    bool hasBias = INX_NORM_BIAS != 0;
    float eps = asfloat(uint(EPS_BITS));
#else
    bool hasWeight = meta_i(2u) != 0;
#if INX_NORM_BACKWARD
    bool hasBias = false;
    float eps = 0.0f;
#elif INX_NORM_CENTERED
    bool hasBias = meta_i(3u) != 0;
    float eps = meta_f(4u);
#else
    bool hasBias = false;
    float eps = meta_f(3u);
#endif
#endif
    uint base = index * width;
    RowStats stats = reduce_row(index, base, width, lane, eps, hasWeight);
#if (INX_NORM_STATIC && (INX_NORM_WRITE_MEAN || INX_NORM_WRITE_RSTD)) || (!INX_NORM_STATIC && !INX_NORM_BACKWARD)
    if (lane == 0u) {
#if INX_NORM_STATIC
#if INX_NORM_WRITE_MEAN
        mu_out[index] = stats.mean;
#endif
#if INX_NORM_WRITE_RSTD
        rstd_out[index] = stats.rstd;
#endif
#else
#if INX_NORM_CENTERED
        mean_buf[index] = stats.mean;
#endif
        rstd_buf[index] = stats.rstd;
#endif
    }
#endif

#if INX_NORM_OUTPUT != 0 && INX_NORM_PAIR_OUTPUT
    for (uint pair = lane; pair < (width >> 1u); pair += 256u) {
        uint col = pair * 2u;
        float first = evaluate(base, col, stats, hasWeight, hasBias);
        float second = evaluate(base, col + 1u, stats, hasWeight, hasBias);
        NORM_OUTPUT[(base + col) >> 1u] = tio_pack_pair(first, second, INX_NORM_OUTPUT);
    }
#else
    for (uint col = lane; col < width; col += 256u) {
        float value = evaluate(base, col, stats, hasWeight, hasBias);
#if INX_NORM_OUTPUT == 0
        NORM_OUTPUT[base + col] = value;
#else
        tio_store_unaligned16(NORM_OUTPUT, base + col, value, INX_NORM_OUTPUT);
#endif
    }
#endif
#endif
}
