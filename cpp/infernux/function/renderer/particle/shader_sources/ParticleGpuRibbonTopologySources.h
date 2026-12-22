#pragma once

#include "../ParticleGpuSortModule.h"

#include <string>
#include <string_view>

namespace infernux::particle
{

namespace shader_sources::ribbon
{

inline constexpr std::string_view CommonBindings = R"slang(
struct ParticleRenderInstance {
    float4 position_size;
    float4 color;
    float4 rotation_custom;
    float4 scale_custom;
    uint4 ribbon_data;
    float4 custom_data;
    float4 custom_data1;
    float4 previous_position_history;
};
[[vk::binding(0, 0)]] StructuredBuffer<ParticleRenderInstance> instances;
[[vk::binding(1, 0)]] StructuredBuffer<uint> source_indices;
struct SourceIndirectArgumentsData {
    uint source_vertex_count;
    uint source_instance_count;
    uint source_first_vertex;
    uint source_first_instance;
};
[[vk::binding(2, 0)]] StructuredBuffer<SourceIndirectArgumentsData> source_indirect_arguments;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> input_indices;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> output_indices;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> histograms;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> block_offsets;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> global_offsets;
struct DispatchArgumentsData {
    uint dispatch_group_count_x;
    uint dispatch_group_count_y;
    uint dispatch_group_count_z;
};
[[vk::binding(8, 0)]] RWStructuredBuffer<DispatchArgumentsData> dispatch_arguments;
struct RibbonIndirectArgumentsData {
    uint ribbon_vertex_count;
    uint ribbon_instance_count;
    uint ribbon_first_vertex;
    uint ribbon_first_instance;
};
[[vk::binding(9, 0)]] RWStructuredBuffer<RibbonIndirectArgumentsData> ribbon_indirect_arguments;
struct SimulationControlData {
    uint any_view_visible;
    uint simulation_allowed;
    uint offscreen_policy;
    uint simulation_control_reserved;
};
[[vk::binding(10, 0)]] StructuredBuffer<SimulationControlData> simulation_control;
struct RibbonConstants {
    uint capacity;
    uint block_count;
    uint key_field;
    uint digit_shift;
};
INX_ROOT_CONSTANTS ConstantBuffer<RibbonConstants> pc;
uint inx_live_count() { return min(source_indirect_arguments[0].source_instance_count, pc.capacity); }
uint inx_key(uint particle_index) {
    uint4 data = instances[particle_index].ribbon_data;
    return pc.key_field == 0u ? data.x : (pc.key_field == 1u ? data.y : data.w);
}
)slang";

inline std::string BuildShader(std::string_view body)
{
    std::string result(CommonBindings);
    result += body;
    return result;
}

} // namespace shader_sources::ribbon

struct GpuParticleRibbonShaderSources
{
    [[nodiscard]] static std::string_view Reset() noexcept;
    [[nodiscard]] static std::string_view Initialize() noexcept;
    [[nodiscard]] static std::string_view Histogram() noexcept;
    [[nodiscard]] static std::string_view Scan() noexcept;
    [[nodiscard]] static std::string_view Scatter() noexcept;
};

inline std::string_view GpuParticleRibbonShaderSources::Reset() noexcept
{
    static const std::string Source =
        shader_sources::ribbon::BuildShader(R"slang([shader("compute")] [numthreads(1, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_id : SV_GroupID, uint3 group_thread_id : SV_GroupThreadID, uint group_index : SV_GroupIndex) {
    // Reset is also the draw-safety GroupMemoryBarrierWithGroupSync. A newly created or paused
    // emitter must publish zero indirect arguments instead of leaving the
    // buffers with stale or uninitialized GPU contents.
    uint live_count = simulation_control[0].simulation_allowed != 0u ? inx_live_count() : 0u;
    dispatch_arguments[0].dispatch_group_count_x = (live_count + 255u) / 256u;
    dispatch_arguments[0].dispatch_group_count_y = 1u;
    dispatch_arguments[0].dispatch_group_count_z = 1u;
    ribbon_indirect_arguments[0].ribbon_vertex_count = live_count > 1u ? (live_count - 1u) * 6u : 0u;
    ribbon_indirect_arguments[0].ribbon_instance_count = live_count > 1u ? 1u : 0u;
    ribbon_indirect_arguments[0].ribbon_first_vertex = 0u;
    ribbon_indirect_arguments[0].ribbon_first_instance = 0u;
}
)slang");
    return Source;
}

inline std::string_view GpuParticleRibbonShaderSources::Initialize() noexcept
{
    static const std::string Source =
        shader_sources::ribbon::BuildShader(R"slang([shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_id : SV_GroupID, uint3 group_thread_id : SV_GroupThreadID, uint group_index : SV_GroupIndex) {
    if (simulation_control[0].simulation_allowed == 0u) return;
    uint index = dispatch_id.x;
    if (index < inx_live_count()) input_indices[index] = source_indices[index];
}
)slang");
    return Source;
}

inline std::string_view GpuParticleRibbonShaderSources::Histogram() noexcept
{
    static const std::string Source = shader_sources::ribbon::BuildShader(R"slang(
groupshared Atomic<uint> local_histogram[16];
[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_id : SV_GroupID, uint3 group_thread_id : SV_GroupThreadID, uint group_index : SV_GroupIndex) {
    uint local_index = group_thread_id.x;
    if (local_index < 16u) local_histogram[local_index].store(0u);
    GroupMemoryBarrierWithGroupSync();
    uint index = dispatch_id.x;
    uint live_count = simulation_control[0].simulation_allowed != 0u ? inx_live_count() : 0u;
    if (index < live_count) {
        uint digit = (inx_key(input_indices[index]) >> pc.digit_shift) & 15u;
        local_histogram[digit].add(1u);
    }
    GroupMemoryBarrierWithGroupSync();
    if (local_index < 16u)
        histograms[group_id.x * 16u + local_index] = local_histogram[local_index].load();
}
)slang");
    return Source;
}

inline std::string_view GpuParticleRibbonShaderSources::Scan() noexcept
{
    static const std::string Source = shader_sources::ribbon::BuildShader(R"slang(
groupshared uint totals[16];
[shader("compute")] [numthreads(16, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_id : SV_GroupID, uint3 group_thread_id : SV_GroupThreadID, uint group_index : SV_GroupIndex) {
    uint bin = group_thread_id.x;
    uint running = 0u;
    uint active_block_count = simulation_control[0].simulation_allowed != 0u
                                 ? min(dispatch_arguments[0].dispatch_group_count_x, pc.block_count)
                                 : 0u;
    for (uint block = 0u; block < active_block_count; ++block) {
        uint offset = block * 16u + bin;
        uint count = histograms[offset];
        block_offsets[offset] = running;
        running += count;
    }
    totals[bin] = running;
    GroupMemoryBarrierWithGroupSync();
    uint base = 0u;
    for (uint prior = 0u; prior < bin; ++prior) base += totals[prior];
    global_offsets[bin] = base;
}
)slang");
    return Source;
}

inline std::string_view GpuParticleRibbonShaderSources::Scatter() noexcept
{
    static const std::string Source = shader_sources::ribbon::BuildShader(
        std::string(SlangParticleRadixRank) + R"slang([shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_id : SV_GroupID, uint3 group_thread_id : SV_GroupThreadID, uint group_index : SV_GroupIndex) {
    uint source_index = dispatch_id.x;
    bool active = simulation_control[0].simulation_allowed != 0u && source_index < inx_live_count();
    uint particle_index = active ? input_indices[source_index] : 0u;
    uint digit = active ? ((inx_key(particle_index) >> pc.digit_shift) & 15u) : 0u;
    uint local_rank = inx_radix_rank(group_index, digit, active);
    if (!active) return;
    uint block_offset = group_id.x * 16u + digit;
    uint destination = global_offsets[digit] + block_offsets[block_offset] + local_rank;
    output_indices[destination] = particle_index;
}
)slang");
    return Source;
}

} // namespace infernux::particle
