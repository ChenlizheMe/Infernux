#pragma once

#include <string_view>

namespace infernux::particle
{

inline std::string_view GpuParticleStateGatherShaderSource() noexcept
{
    return R"slang([[vk::binding(0, 0)]] StructuredBuffer<uint> state;
[[vk::binding(1, 0)]] StructuredBuffer<uint> live_slots;
[[vk::binding(2, 0)]] StructuredBuffer<uint> live_counts;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> samples;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> identities;
struct Gather {
    uint stride_words;
    uint field_word;
    uint field_words;
    uint alive_slot;
    uint first_row;
    uint row_count;
    uint output_word;
    uint identity_word;
};
INX_ROOT_CONSTANTS ConstantBuffer<Gather> pc;

[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_id : SV_GroupID, uint3 group_thread_id : SV_GroupThreadID, uint group_index : SV_GroupIndex) {
    uint row = dispatch_id.x;
    if (row >= pc.row_count)
        return;

    uint source_row = pc.first_row + row;
    uint slot = 0xffffffffu;
    uint flags = 0u;
    uint source = 0u;
    if (source_row < live_counts[pc.alive_slot]) {
        slot = live_slots[source_row];
        source = slot * pc.stride_words;
        flags = state[source];
    }
    bool live = (flags & 1u) != 0u;
    if (pc.identity_word != 0xffffffffu) {
        uint identity = pc.identity_word + row * 3u;
        identities[identity] = live ? slot : 0xffffffffu;
        identities[identity + 1u] = live ? state[source + 1u] : 0u;
        identities[identity + 2u] = live ? flags : 0u;
    }
    uint dest = pc.output_word + row * pc.field_words;
    for (uint field = 0u; field < pc.field_words; ++field)
        samples[dest + field] = live ? state[source + pc.field_word + field] : 0u;
}
)slang";
}

} // namespace infernux::particle
