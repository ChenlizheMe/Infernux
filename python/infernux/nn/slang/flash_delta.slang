[[vk::binding(0, 0)]] StructuredBuffer<uint> O_buf;
[[vk::binding(1, 0)]] StructuredBuffer<uint> dO_buf;
[[vk::binding(2, 0)]] StructuredBuffer<float> LSE_in;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> stats_out;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint tid = gtid.x;
    uint lane = tid % T_D_LANES;
    uint rows = meta_u(0u);
    uint width = meta_u(1u);
    uint groupsX = meta_u(2u);
    uint row = (gid.y * groupsX + gid.x) * (256u / T_D_LANES) + tid / T_D_LANES;
    bool valid = row < rows;

    float partial = 0.0f;
    if (valid) {
        for (uint col = lane; col < width; col += T_D_LANES) {
            uint index = row * width + col;
            partial = fma(tio_load(O_buf, index, FA_OUTPUT_TYPE), tio_load(dO_buf, index, FA_GRAD_TYPE), partial);
        }
    }
    float delta = flash_row_sum(partial, tid, lane);
    if (valid && lane == 0u) {
        stats_out[row] = LSE_in[row];
        stats_out[rows + row] = delta;
    }
}
