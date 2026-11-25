#pragma once

#include <string_view>

namespace infernux::particle
{

namespace shader_sources::migration
{

inline constexpr std::string_view ResetShader = R"slang([[vk::binding(0, 0)]] StructuredBuffer<uint> source_states;
struct SourceCountersData {
    uint source_free_count;
    uint source_visible_count;
    uint source_dropped_count;
    uint source_reserved_count;
    uint source_collision_hit_count;
    uint source_collision_response_count;
    uint source_collision_trigger_count;
    uint source_collision_enter_count;
    uint source_collision_stay_count;
    uint source_collision_exit_count;
    uint source_collision_max_outward_speed_bits;
    uint source_collision_max_tangent_speed_bits;
    uint source_collision_candidate_overflow_count;
};
[[vk::binding(1, 0)]] StructuredBuffer<SourceCountersData> source_counters;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> destination_states;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> destination_free_slots;
struct DestinationCountersData {
    Atomic<uint> destination_free_count;
    uint destination_visible_count;
    Atomic<uint> destination_dropped_count;
    uint destination_reserved_count;
    uint destination_collision_hit_count;
    uint destination_collision_response_count;
    uint destination_collision_trigger_count;
    uint destination_collision_enter_count;
    uint destination_collision_stay_count;
    uint destination_collision_exit_count;
    uint destination_collision_max_outward_speed_bits;
    uint destination_collision_max_tangent_speed_bits;
    uint destination_collision_candidate_overflow_count;
};
[[vk::binding(4, 0)]] RWStructuredBuffer<DestinationCountersData> destination_counters;
[[vk::binding(5, 0)]] StructuredBuffer<uint4> copy_ranges;
[[vk::binding(6, 0)]] StructuredBuffer<uint> default_state;
[[vk::binding(8, 0)]] RWStructuredBuffer<Atomic<uint>> destination_alive_counts;
struct MigrationConstants {
    uint source_capacity;
    uint destination_capacity;
    uint source_stride_words;
    uint destination_stride_words;
    uint copy_range_count;
    uint invocation_count;
    uint reserved0;
    uint reserved1;
};
INX_ROOT_CONSTANTS ConstantBuffer<MigrationConstants> pc;

[shader("compute")] [numthreads(1, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_id : SV_GroupID, uint3 group_thread_id : SV_GroupThreadID, uint group_index : SV_GroupIndex) {
    destination_alive_counts[0].store(0u);
    destination_alive_counts[1].store(0u);
    destination_counters[0].destination_free_count.store(0u);
    destination_counters[0].destination_visible_count = 0u;
    destination_counters[0].destination_dropped_count.store(source_counters[0].source_dropped_count);
    destination_counters[0].destination_reserved_count = source_counters[0].source_reserved_count;
    destination_counters[0].destination_collision_hit_count = source_counters[0].source_collision_hit_count;
    destination_counters[0].destination_collision_response_count = source_counters[0].source_collision_response_count;
    destination_counters[0].destination_collision_trigger_count = source_counters[0].source_collision_trigger_count;
    destination_counters[0].destination_collision_enter_count = source_counters[0].source_collision_enter_count;
    destination_counters[0].destination_collision_stay_count = source_counters[0].source_collision_stay_count;
    destination_counters[0].destination_collision_exit_count = source_counters[0].source_collision_exit_count;
    destination_counters[0].destination_collision_max_outward_speed_bits = source_counters[0].source_collision_max_outward_speed_bits;
    destination_counters[0].destination_collision_max_tangent_speed_bits = source_counters[0].source_collision_max_tangent_speed_bits;
    destination_counters[0].destination_collision_candidate_overflow_count = source_counters[0].source_collision_candidate_overflow_count;
}
)slang";

inline constexpr std::string_view MigrateShader = R"slang([[vk::binding(0, 0)]] StructuredBuffer<uint> source_states;
struct SourceCountersData {
    uint source_free_count;
    uint source_visible_count;
    uint source_dropped_count;
    uint source_reserved_count;
    uint source_collision_hit_count;
    uint source_collision_response_count;
    uint source_collision_trigger_count;
    uint source_collision_enter_count;
    uint source_collision_stay_count;
    uint source_collision_exit_count;
    uint source_collision_max_outward_speed_bits;
    uint source_collision_max_tangent_speed_bits;
    uint source_collision_candidate_overflow_count;
};
[[vk::binding(1, 0)]] StructuredBuffer<SourceCountersData> source_counters;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> destination_states;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> destination_free_slots;
struct DestinationCountersData {
    Atomic<uint> destination_free_count;
    uint destination_visible_count;
    Atomic<uint> destination_dropped_count;
    uint destination_reserved_count;
    uint destination_collision_hit_count;
    uint destination_collision_response_count;
    uint destination_collision_trigger_count;
    uint destination_collision_enter_count;
    uint destination_collision_stay_count;
    uint destination_collision_exit_count;
    uint destination_collision_max_outward_speed_bits;
    uint destination_collision_max_tangent_speed_bits;
    uint destination_collision_candidate_overflow_count;
};
[[vk::binding(4, 0)]] RWStructuredBuffer<DestinationCountersData> destination_counters;
[[vk::binding(5, 0)]] StructuredBuffer<uint4> copy_ranges;
[[vk::binding(6, 0)]] StructuredBuffer<uint> default_state;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> destination_alive_slots;
[[vk::binding(8, 0)]] RWStructuredBuffer<Atomic<uint>> destination_alive_counts;
struct MigrationConstants {
    uint source_capacity;
    uint destination_capacity;
    uint source_stride_words;
    uint destination_stride_words;
    uint copy_range_count;
    uint invocation_count;
    uint reserved0;
    uint reserved1;
};
INX_ROOT_CONSTANTS ConstantBuffer<MigrationConstants> pc;

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_id : SV_GroupID, uint3 group_thread_id : SV_GroupThreadID, uint group_index : SV_GroupIndex) {
    uint index = dispatch_id.x;
    if (index >= pc.invocation_count) return;

    bool source_alive = false;
    uint source_base = index * pc.source_stride_words;
    if (index < pc.source_capacity) source_alive = (source_states[source_base] & 1u) != 0u;
    if (index >= pc.destination_capacity) {
        if (source_alive) destination_counters[0].destination_dropped_count.add(1u);
        return;
    }

    uint destination_base = index * pc.destination_stride_words;
    for (uint word = 0u; word < pc.destination_stride_words; ++word)
        destination_states[destination_base + word] = default_state[word];

    if (source_alive) {
        // Migrated particles have already completed Init.
        destination_states[destination_base] = source_states[source_base] | 2u;
        destination_states[destination_base + 1u] = source_states[source_base + 1u];
        uint alive_index = destination_alive_counts[0].add(1u);
        destination_alive_slots[alive_index] = index;
        for (uint range_index = 0u; range_index < pc.copy_range_count; ++range_index) {
            uint4 range = copy_ranges[range_index];
            for (uint word = 0u; word < range.z; ++word)
                destination_states[destination_base + range.y + word] =
                    source_states[source_base + range.x + word];
        }
    } else {
        uint free_index = destination_counters[0].destination_free_count.add(1u);
        destination_free_slots[free_index] = index;
    }
}
)slang";

} // namespace shader_sources::migration

struct GpuParticleMigrationShaderSources
{
    [[nodiscard]] static std::string_view Reset() noexcept;
    [[nodiscard]] static std::string_view Migrate() noexcept;
};

inline std::string_view GpuParticleMigrationShaderSources::Reset() noexcept
{
    return shader_sources::migration::ResetShader;
}

inline std::string_view GpuParticleMigrationShaderSources::Migrate() noexcept
{
    return shader_sources::migration::MigrateShader;
}

} // namespace infernux::particle
