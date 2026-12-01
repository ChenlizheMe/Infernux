// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "model.slang"
#include "fixed_world_selection.slang"
#include "solver_worlds.slang"
#include "scene_motion.slang"
#include "world_prefix.slang"

[[vk::binding(0, 0)]] StructuredBuffer<ModelDimensions> model;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> qpos;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> qvel;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> warmstart;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> previous;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> fixedSteps; // Accepted ordinals, then the current substep.
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> status;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> admittedWorldRows;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint> admittedCandidateCounts;
[[vk::binding(9, 0)]] RWStructuredBuffer<SceneBodyActivity> activity;
[[vk::binding(10, 0)]] RWStructuredBuffer<SceneBodyActivity> previousActivity;
[[vk::binding(11, 0)]] RWStructuredBuffer<uint> fixedSummary;
[[vk::binding(12, 0)]] RWStructuredBuffer<uint> fixedWindowStarts;
[[vk::binding(13, 0)]] RWStructuredBuffer<float4> sleepAnchors;
[[vk::binding(14, 0)]] RWStructuredBuffer<float4> previousSleepAnchors;

void planFixedWorlds<let Collision : bool>(uint lane)
{
    uint worlds, stride;
    fixedWorldSelection.GetDimensions(worlds, stride);
    const uint block = (worlds - 1) / WorldPrefixWidth + 1;
    const uint first = lane * block;
    const uint end = min(first + block, worlds);
    uint size = 0;
    for (uint world = first; world < end; ++world)
    {
        if (Collision)
            admittedCandidateCounts[world] = 0u;
        size += uint(fixedWorldEnabled(world));
    }
    uint selected;
    uint row = prefixWorldRuns(lane, size, selected);
    for (uint world = first; world < end; ++world)
        if (fixedWorldEnabled(world))
            admittedWorldRows[row++] = world;
    for (uint tail = selected + lane; tail < worlds; tail += WorldPrefixWidth)
        admittedWorldRows[tail] = NoIndex;
}

[shader("compute")]
[numthreads(WorldPrefixWidth, 1, 1)]
void plan_fixed_worlds(uint lane : SV_GroupIndex)
{
    planFixedWorlds<false>(lane);
}

[shader("compute")]
[numthreads(WorldPrefixWidth, 1, 1)]
void plan_fixed_collision_worlds(uint lane : SV_GroupIndex)
{
    planFixedWorlds<true>(lane);
}

uint cursor()
{
    uint size, stride;
    fixedSteps.GetDimensions(size, stride);
    return size - 1u;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void begin_substeps()
{
    fixedSteps[cursor()] = 0u;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void advance_substep()
{
    const uint row = cursor();
    fixedSteps[row] += 1u;
}

void checkpointMotion(uint3 id, uint2 width)
{
    const uint stride = width.x + 2u * width.y;
    const uint base = id.y * stride;
    if (id.x < width.x)
        previous[base + id.x] = qpos[id.y * width.x + id.x];
    else if (id.x < stride)
    {
        const uint row = id.x - width.x;
        const uint dof = id.y * width.y;
        previous[base + id.x] = row < width.y ? qvel[dof + row] : warmstart[dof + row - width.y];
    }
}

void restoreMotion(uint3 id, uint2 width)
{
    const uint stride = width.x + 2u * width.y;
    const uint base = id.y * stride;
    if (id.x < width.x)
        qpos[id.y * width.x + id.x] = previous[base + id.x];
    else if (id.x < stride)
    {
        const uint row = id.x - width.x;
        const uint dof = id.y * width.y;
        if (row < width.y)
            qvel[dof + row] = previous[base + id.x];
        else
            warmstart[dof + row - width.y] = previous[base + id.x];
    }
}

void checkpointSceneFixed<let Motion : bool, let FirstTick : bool>(uint3 id)
{
    if (FirstTick)
    {
        // Start the summary and record the base ordinal for every layout row.
        if (id.x == 0u)
        {
            status[id.y] = 0u;
            fixedWindowStarts[id.y] = fixedSteps[id.y];
            if (id.y == 0u)
            {
                fixedSummary[0] = 0u;
                fixedSummary[1] = 0u;
            }
        }
    }
    else
    {
        id = solverDispatchId(id);
        if (id.y == NoIndex)
            return;
    }
    const uint3 width = model[0].state.xyz;
    if (id.x < width.z)
    {
        const uint row = id.y * width.z + id.x;
        previousActivity[row] = activity[row];
        // Quiet anchors are updated by every numerical substep. Keep the
        // accepted Fixed boundary so rejecting a later substep rolls them back.
        previousSleepAnchors[2u * row] = sleepAnchors[2u * row];
        previousSleepAnchors[2u * row + 1u] = sleepAnchors[2u * row + 1u];
    }
    if (Motion && (!FirstTick || fixedWorldEnabled(id.y)))
        checkpointMotion(id, width.xy);
}

void restoreSceneFixed<let Motion : bool>(uint3 id)
{
    id = solverDispatchId(id);
    if (id.y == NoIndex || status[id.y] == 0u)
        return;
    const uint3 width = model[0].state.xyz;
    if (id.x < width.z)
    {
        const uint row = id.y * width.z + id.x;
        activity[row] = previousActivity[row];
        sleepAnchors[2u * row] = previousSleepAnchors[2u * row];
        sleepAnchors[2u * row + 1u] = previousSleepAnchors[2u * row + 1u];
    }
    if (Motion)
        restoreMotion(id, width.xy);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void checkpoint_scene_fixed_activity(uint3 id : SV_DispatchThreadID)
{
    checkpointSceneFixed<false, true>(id);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void checkpoint_scene_fixed_motion(uint3 id : SV_DispatchThreadID)
{
    checkpointSceneFixed<true, true>(id);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void checkpoint_next_scene_fixed_activity(uint3 id : SV_DispatchThreadID)
{
    checkpointSceneFixed<false, false>(id);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void checkpoint_next_scene_fixed_motion(uint3 id : SV_DispatchThreadID)
{
    checkpointSceneFixed<true, false>(id);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void restore_scene_fixed_activity(uint3 id : SV_DispatchThreadID)
{
    restoreSceneFixed<false>(id);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void restore_scene_fixed_motion(uint3 id : SV_DispatchThreadID)
{
    restoreSceneFixed<true>(id);
}
