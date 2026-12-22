#pragma once

#include <string_view>

namespace infernux::particle
{

struct GpuParticleSpawnShaderSources
{
    [[nodiscard]] static std::string_view Advance() noexcept;
    [[nodiscard]] static std::string_view Prepare() noexcept;
};

inline std::string_view GpuParticleSpawnShaderSources::Advance() noexcept
{
    return R"slang([[vk::binding(0, 0)]] RWStructuredBuffer<Atomic<uint>> burstRequestCounts;
[[vk::binding(1, 0)]] RWStructuredBuffer<Atomic<uint>> consumingCounts;
[[vk::binding(2, 0)]] StructuredBuffer<uint> acceptingRequests;
[[vk::binding(3, 0)]] RWStructuredBuffer<Atomic<uint>> playingRequests;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> playingStates;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> metadata;
struct SpawnDomainConstants {
    uint slotCount;
    uint targetSlot;
    uint capacity;
    uint cpuSpawnCount;
    uint spawnBaseId;
    uint spawnGeneration;
    uint reset;
    uint metadataStrideWords;
};
INX_ROOT_CONSTANTS ConstantBuffer<SpawnDomainConstants> pc;

void saturatingAtomicAdd(uint slot, uint amount) {
    uint observed = consumingCounts[slot].add(0u);
    for (;;) {
        uint desired = observed > 0xffffffffu - amount ? 0xffffffffu : observed + amount;
        uint prior = consumingCounts[slot].compareExchange(observed, desired);
        if (prior == observed) return;
        observed = prior;
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_id : SV_GroupID, uint3 group_thread_id : SV_GroupThreadID, uint group_index : SV_GroupIndex) {
    uint slot = dispatch_id.x;
    if (slot >= pc.slotCount) return;
    if (pc.reset != 0u) {
        burstRequestCounts[slot].store(0u);
        consumingCounts[slot].store(0u);
        uint base = slot * pc.metadataStrideWords;
        for (uint word = 0u; word < 8u; ++word) metadata[base + word] = 0u;
        metadata[base + 5u] = 1u;
        metadata[base + 6u] = 1u;
    }
    uint playingRequest = playingRequests[slot].exchange(0u);
    if (playingRequest == 1u) playingStates[slot] = 0u;
    else if (playingRequest == 2u) playingStates[slot] = 1u;
    bool accepting = acceptingRequests[slot] != 0u && playingStates[slot] != 0u;
    // The sentinel keeps writes made later in this frame discarded. On the
    // first accepting frame it is exchanged for zero, so requests never catch up.
    uint requested = burstRequestCounts[slot].exchange(accepting ? 0u : 0xffffffffu);
    if (!accepting) {
        consumingCounts[slot].exchange(0u);
    } else if (requested != 0u && requested != 0xffffffffu) {
        saturatingAtomicAdd(slot, requested);
    }
}
)slang";
}

inline std::string_view GpuParticleSpawnShaderSources::Prepare() noexcept
{
    return R"slang([[vk::binding(0, 0)]] RWStructuredBuffer<Atomic<uint>> consumingCounts;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> metadata;
[[vk::binding(4, 0)]] StructuredBuffer<uint> playingStates;
struct ParticleCapacityCountersData { uint freeCount; };
[[vk::binding(5, 0)]] StructuredBuffer<ParticleCapacityCountersData> capacityCounters;
struct SpawnDomainConstants {
    uint slotCount;
    uint targetSlot;
    uint capacity;
    uint cpuSpawnCount;
    uint spawnBaseId;
    uint spawnGeneration;
    uint reset;
    uint metadataStrideWords;
};
INX_ROOT_CONSTANTS ConstantBuffer<SpawnDomainConstants> pc;

[shader("compute")] [numthreads(1, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID, uint3 group_id : SV_GroupID, uint3 group_thread_id : SV_GroupThreadID, uint group_index : SV_GroupIndex) {
    uint base = pc.targetSlot * pc.metadataStrideWords;
    if (pc.reset != 0u) {
        consumingCounts[pc.targetSlot].exchange(0u);
        bool playing = playingStates[pc.targetSlot] != 0u;
        uint requested = playing ? pc.cpuSpawnCount : 0u;
        uint accepted = min(requested, min(pc.capacity, capacityCounters[0].freeCount));
        metadata[base + 0u] = accepted;
        metadata[base + 1u] = pc.spawnBaseId;
        metadata[base + 2u] = pc.spawnGeneration;
        metadata[base + 3u] = requested - accepted;
        metadata[base + 4u] = (accepted + 255u) / 256u;
        metadata[base + 5u] = 1u;
        metadata[base + 6u] = 1u;
        metadata[base + 7u] = accepted;
        return;
    }
    uint gpuCount = consumingCounts[pc.targetSlot].exchange(0u);
    bool playing = playingStates[pc.targetSlot] != 0u;
    uint requested = !playing
        ? 0u
        : pc.cpuSpawnCount > 0xffffffffu - gpuCount
            ? 0xffffffffu
            : pc.cpuSpawnCount + gpuCount;
    uint accepted = min(requested, min(pc.capacity, capacityCounters[0].freeCount));
    metadata[base + 0u] = accepted;
    metadata[base + 1u] = pc.spawnBaseId;
    metadata[base + 2u] = pc.spawnGeneration;
    metadata[base + 3u] = requested - accepted;
    metadata[base + 4u] = (accepted + 255u) / 256u;
    metadata[base + 5u] = 1u;
    metadata[base + 6u] = 1u;
    metadata[base + 7u] += accepted;
}
)slang";
}

} // namespace infernux::particle
