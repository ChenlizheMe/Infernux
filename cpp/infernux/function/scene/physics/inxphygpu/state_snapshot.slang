// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "model.slang"
#include "linear_dispatch.slang"

[[vk::binding(0, 0)]] StructuredBuffer<ModelDimensions> model;
[[vk::binding(1, 0)]] StructuredBuffer<float> qpos;
[[vk::binding(2, 0)]] StructuredBuffer<float> qvel;
[[vk::binding(3, 0)]] StructuredBuffer<float> time;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> snapshot;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> scratchWords;
[[vk::binding(6, 0)]] StructuredBuffer<uint> stepStatus;
[[vk::binding(7, 0)]] StructuredBuffer<uint4> restoreMeta;
[[vk::binding(8, 0)]] StructuredBuffer<uint> maskWords;
[[vk::binding(9, 0)]] StructuredBuffer<uint> templateWords;
[[vk::binding(10, 0)]] RWStructuredBuffer<uint> dstWords;

struct GeneralizedStateCopy
{
    uint fromPosition, toPosition, positionCount;
    uint fromVelocity, toVelocity, velocityCount;
};

[[vk::binding(11, 0)]] StructuredBuffer<GeneralizedStateCopy> generalizedCopies;
[[vk::binding(12, 0)]] StructuredBuffer<uint> oldPositions;
[[vk::binding(13, 0)]] StructuredBuffer<uint> oldVelocities;
[[vk::binding(14, 0)]] StructuredBuffer<uint> oldAppliedForces;
[[vk::binding(15, 0)]] RWStructuredBuffer<uint> newPositions;
[[vk::binding(16, 0)]] RWStructuredBuffer<uint> newVelocities;
[[vk::binding(17, 0)]] RWStructuredBuffer<uint> newAppliedForces;

[shader("compute")]
[numthreads(64, 1, 1)]
void import_generalized_state(uint3 id : SV_DispatchThreadID)
{
    uint count, stride;
    generalizedCopies.GetDimensions(count, stride);
    const uint index = linearWorkIndex<64>(id);
    if (index >= count)
        return;
    const GeneralizedStateCopy copy = generalizedCopies[index];
    for (uint i = 0; i < copy.positionCount; ++i)
        newPositions[copy.toPosition + i] = oldPositions[copy.fromPosition + i];
    for (uint i = 0; i < copy.velocityCount; ++i)
    {
        const uint source = copy.fromVelocity + i;
        const uint destination = copy.toVelocity + i;
        if (copy.positionCount != 0)
            newVelocities[destination] = oldVelocities[source];
        newAppliedForces[destination] = oldAppliedForces[source];
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void restore_masked_world_slice(uint3 id : SV_DispatchThreadID)
{
    const uint4 header = restoreMeta[0]; // x: wordsPerWorld, y: entryCount, z: maskByteOffset, w: maskMode (0=u8, 1=u32)
    id.x += id.z * (LinearDispatchGroupsPerRow * 64u);
    if (id.x >= header.x || id.y >= header.y)
        return;
    const uint4 entry = restoreMeta[1u + id.y]; // x: maskIndex, y: srcWordOffset, z: dstWordOffset
    uint active = 0u;
    if (header.w == 0u)
    {
        const uint bytePos = header.z + entry.x;
        const uint packed = maskWords[bytePos >> 2u];
        active = (packed >> ((bytePos & 3u) * 8u)) & 0xFFu;
    }
    else
    {
        const uint wordPos = (header.z >> 2u) + entry.x;
        active = maskWords[wordPos];
    }
    if (active != 0u)
        dstWords[entry.z + id.x] = templateWords[entry.y + id.x];
}

[shader("compute")]
[numthreads(64, 1, 1)]
void initialize_step_scratch(uint3 id : SV_DispatchThreadID)
{
    uint count, stride;
    scratchWords.GetDimensions(count, stride);
    const uint index = linearWorkIndex<64>(id);
    if (index < count)
        scratchWords[index] = 0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void initialize_prefixed_scratch(uint3 id : SV_DispatchThreadID)
{
    uint words, prefix, stride;
    scratchWords.GetDimensions(words, stride);
    templateWords.GetDimensions(prefix, stride);
    const uint index = linearWorkIndex<64>(id);
    if (index < words)
        scratchWords[index] = index < prefix ? templateWords[index] : 0u;
}

void writeSnapshot<let IncludeStatus : bool>(uint3 id)
{
    const uint2 state = model[0].state.xy;
    uint worlds, stride;
    time.GetDimensions(worlds, stride);
    const uint positionSize = worlds * state.x;
    const uint velocitySize = worlds * state.y;

    if (id.x < state.x)
    {
        const uint index = id.y * state.x + id.x;
        snapshot[index] = asuint(qpos[index]);
    }
    if (id.x < state.y)
    {
        const uint index = id.y * state.y + id.x;
        snapshot[positionSize + index] = asuint(qvel[index]);
    }
    if (id.x == 0)
    {
        snapshot[positionSize + velocitySize + id.y] = asuint(time[id.y]);
        if (IncludeStatus)
            snapshot[positionSize + velocitySize + worlds + id.y] = stepStatus[id.y];
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void snapshot_generalized_state(uint3 id : SV_DispatchThreadID)
{
    writeSnapshot<false>(id);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void snapshot_contact_state(uint3 id : SV_DispatchThreadID)
{
    writeSnapshot<true>(id);
}
