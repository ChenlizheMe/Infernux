#pragma once

#include "../ParticleGpuSortModule.h"

#include <string>
#include <string_view>

namespace infernux::particle
{

namespace shader_sources::sort
{

inline constexpr std::string_view CommonBindings = R"slang(
struct ParticleVisibilityInstance {
    float4 position_radius;
};
[[vk::binding(0, 0)]] StructuredBuffer<ParticleVisibilityInstance> visibility;
struct IndirectArgumentsData {
    uint vertex_count;
    uint instance_count;
    uint first_vertex;
    uint first_instance;
};
[[vk::binding(1, 0)]] StructuredBuffer<IndirectArgumentsData> indirect_args;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> input_keys;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> input_indices;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> output_keys;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> output_indices;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> histograms;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> block_offsets;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint> global_offsets;
[[vk::binding(9, 0)]] StructuredBuffer<uint> source_indices;
struct DispatchArgumentsData {
    uint dispatch_group_count_x;
    uint dispatch_group_count_y;
    uint dispatch_group_count_z;
};
[[vk::binding(10, 0)]] StructuredBuffer<DispatchArgumentsData> dispatch_arguments;
struct SortConstants {
    column_major float4x4 view;
    uint capacity;
    uint block_count;
    uint digit_shift;
    uint descending;
};
INX_ROOT_CONSTANTS ConstantBuffer<SortConstants> pc;
)slang";

inline std::string BuildShader(std::string_view body)
{
    std::string result(CommonBindings);
    result += body;
    return result;
}

} // namespace shader_sources::sort

struct GpuParticleSortShaderSources
{
    [[nodiscard]] static std::string_view Small() noexcept;
    [[nodiscard]] static std::string_view Generate() noexcept;
    [[nodiscard]] static std::string_view Histogram() noexcept;
    [[nodiscard]] static std::string_view Scan() noexcept;
    [[nodiscard]] static std::string_view Scatter() noexcept;
};

inline std::string_view GpuParticleSortShaderSources::Small() noexcept
{
    static const std::string Source = shader_sources::sort::BuildShader(R"slang(
static const uint INX_SMALL_SORT_CAPACITY = 1024u;
static const uint INX_SMALL_SORT_LANES = 256u;
groupshared uint2 shared_keys[INX_SMALL_SORT_CAPACITY];
groupshared uint visible_count;

uint inx_visible_count(uint lane) {
    // The loop bounds have to be uniform at every group barrier.
    __target_switch {
    case wgsl:
        if (lane == 0u)
            visible_count = min(indirect_args[0].instance_count, pc.capacity);
        return workgroupUniformLoad(visible_count);
    default:
        return min(indirect_args[0].instance_count, pc.capacity);
    }
}

uint inx_ordered_float(float value) {
    uint bits = asuint(value);
    return (bits & 0x80000000u) != 0u ? ~bits : (bits ^ 0x80000000u);
}

uint2 inx_particle_sort_key(float view_depth, uint particle_id) {
    uint depth_key = inx_ordered_float(view_depth);
    depth_key = pc.descending != 0u ? ~depth_key : depth_key;
    return uint2(depth_key, particle_id);
}

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_id : SV_GroupID, uint3 group_thread_id : SV_GroupThreadID, uint group_index : SV_GroupIndex) {
    uint lane = group_thread_id.x;
    uint live_count = inx_visible_count(lane);
    if (live_count <= 1u) {
        if (lane < live_count)
            input_indices[0] = source_indices[0];
        return;
    }
    // Pad only the visible prefix. The depth key already carries the source
    // index in its second word, including for equal depths in descending order.
    uint width = 1u << (firstbithigh(live_count - 1u) + 1u);
    for (uint index = lane; index < width; index += INX_SMALL_SORT_LANES) {
        uint2 key = uint2(0xffffffffu, 0xffffffffu);
        if (index < live_count) {
            uint particle_index = source_indices[index];
            float4 view_position = mul(pc.view, float4(visibility[particle_index].position_radius.xyz, 1.0));
            key = inx_particle_sort_key(view_position.z, particle_index);
        }
        shared_keys[index] = key;
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint k = 2u; k <= width; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint pair = lane; pair < width / 2u; pair += INX_SMALL_SORT_LANES) {
                // Insert a zero at the stride bit so each pair has one writer.
                uint index = pair + (pair & ~(j - 1u));
                uint partner = index + j;
                uint2 a = shared_keys[index];
                uint2 b = shared_keys[partner];
                bool greater = a.x > b.x || (a.x == b.x && a.y > b.y);
                bool ascending = (index & k) == 0u;
                if (greater == ascending) {
                    shared_keys[index] = b;
                    shared_keys[partner] = a;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
    for (uint index = lane; index < live_count; index += INX_SMALL_SORT_LANES)
        input_indices[index] = shared_keys[index].y;
}
)slang");
    return Source;
}

inline std::string_view GpuParticleSortShaderSources::Generate() noexcept
{
    static const std::string Source = shader_sources::sort::BuildShader(R"slang(
uint inx_ordered_float(float value) {
    uint bits = asuint(value);
    return (bits & 0x80000000u) != 0u ? ~bits : (bits ^ 0x80000000u);
}
uint inx_particle_sort_key(float view_depth, uint particle_id) {
    uint depth_key = inx_ordered_float(view_depth);
    depth_key = pc.descending != 0u ? ~depth_key : depth_key;
    return (depth_key & 0xffffff00u) | (particle_id & 0xffu);
}
[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_id : SV_GroupID, uint3 group_thread_id : SV_GroupThreadID, uint group_index : SV_GroupIndex) {
    uint index = dispatch_id.x;
    uint live_count = min(indirect_args[0].instance_count, pc.capacity);
    if (index >= live_count) return;
    uint particle_index = source_indices[index];
    float4 view_position = mul(pc.view, float4(visibility[particle_index].position_radius.xyz, 1.0));
    input_keys[index] = inx_particle_sort_key(view_position.z, particle_index);
    input_indices[index] = particle_index;
}
)slang");
    return Source;
}

inline std::string_view GpuParticleSortShaderSources::Histogram() noexcept
{
    static const std::string Source = shader_sources::sort::BuildShader(R"slang(
groupshared Atomic<uint> local_histogram[16];
uint inx_key_digit(uint key) {
    return (key >> pc.digit_shift) & 15u;
}
[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_id : SV_GroupID, uint3 group_thread_id : SV_GroupThreadID, uint group_index : SV_GroupIndex) {
    uint local_index = group_thread_id.x;
    if (local_index < 16u) local_histogram[local_index].store(0u);
    GroupMemoryBarrierWithGroupSync();
    uint index = dispatch_id.x;
    uint live_count = min(indirect_args[0].instance_count, pc.capacity);
    if (index < live_count) {
        uint digit = inx_key_digit(input_keys[index]);
        local_histogram[digit].add(1u);
    }
    GroupMemoryBarrierWithGroupSync();
    if (local_index < 16u)
        histograms[group_id.x * 16u + local_index] = local_histogram[local_index].load();
}
)slang");
    return Source;
}

inline std::string_view GpuParticleSortShaderSources::Scan() noexcept
{
    static const std::string Source = shader_sources::sort::BuildShader(R"slang(
groupshared uint totals[16];
[shader("compute")] [numthreads(16, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_id : SV_GroupID, uint3 group_thread_id : SV_GroupThreadID, uint group_index : SV_GroupIndex) {
    uint bin = group_thread_id.x;
    uint running = 0u;
    uint active_block_count = min(dispatch_arguments[0].dispatch_group_count_x, pc.block_count);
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

inline std::string_view GpuParticleSortShaderSources::Scatter() noexcept
{
    static const std::string Source = shader_sources::sort::BuildShader(
        std::string(SlangParticleRadixRank) + R"slang([shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_id : SV_GroupID, uint3 group_thread_id : SV_GroupThreadID, uint group_index : SV_GroupIndex) {
    uint source_index = dispatch_id.x;
    uint live_count = min(indirect_args[0].instance_count, pc.capacity);
    bool active = source_index < live_count;
    uint key = active ? input_keys[source_index] : 0u;
    uint digit = (key >> pc.digit_shift) & 15u;
    uint local_rank = inx_radix_rank(group_index, digit, active);
    if (!active) return;
    uint block_offset = group_id.x * 16u + digit;
    uint destination = global_offsets[digit] + block_offsets[block_offset] + local_rank;
    output_keys[destination] = key;
    output_indices[destination] = input_indices[source_index];
}
)slang");
    return Source;
}

} // namespace infernux::particle
