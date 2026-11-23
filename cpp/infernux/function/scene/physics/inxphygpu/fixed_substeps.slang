// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "model.slang"
#include "fixed_world_selection.slang"
#include "solver_worlds.slang"
#include "scene_motion.slang"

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

void planFixedWorlds<let Collision : bool>()
{
    uint worlds, stride;
    fixedWorldSelection.GetDimensions(worlds, stride);
    uint selected = 0u;
    for (uint world = 0u; world < worlds; ++world)
    {
        if (Collision)
            admittedCandidateCounts[world] = 0u;
        if (fixedWorldEnabled(world))
            admittedWorldRows[selected++] = world;
    }
    for (uint row = selected; row < worlds; ++row)
        admittedWorldRows[row] = NoIndex;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void plan_fixed_worlds()
{
    planFixedWorlds<false>();
}

[shader("compute")]
[numthreads(1, 1, 1)]
void plan_fixed_collision_worlds()
{
    planFixedWorlds<true>();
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
                fixedSummary[0] = 0u;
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
