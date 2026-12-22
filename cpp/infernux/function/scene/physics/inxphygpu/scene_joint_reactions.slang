#include "model.slang"
#include "constraint_data.slang"
#include "scene_joint_state.slang"
#include "solver_worlds.slang"

[[vk::binding(0, 0)]] StructuredBuffer<uint4> jointModel;
[[vk::binding(1, 0)]] StructuredBuffer<ConstraintSolveState> jointForces;
[[vk::binding(2, 0)]] StructuredBuffer<uint> jointStepStatus;
[[vk::binding(3, 0)]] StructuredBuffer<uint> jointFixedSteps;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint4> savedJointState;
[[vk::binding(5, 0)]] RWStructuredBuffer<float4> savedJointReaction;
[[vk::binding(6, 0)]] ConstantBuffer<uint4> jointReactionLayout; // joints, row capacity, worlds, substeps
[[vk::binding(7, 0)]] StructuredBuffer<uint2> jointStateCopies;
[[vk::binding(8, 0)]] StructuredBuffer<uint4> sourceJointState;
[[vk::binding(9, 0)]] StructuredBuffer<float4> sourceJointReaction;

float reactionScale(float3 value)
{
    const float3 parts = abs(value);
    return max(parts.x, max(parts.y, parts.z));
}

bool reactionMagnitudeGreater(float3 first, float3 second)
{
    const float scale = max(reactionScale(first), reactionScale(second));
    if (scale == 0.0)
        return false;
    const float3 a = first / scale, b = second / scale;
    return dot(a, a) > dot(b, b);
}

bool reactionExceeds(float3 value, float threshold)
{
    if (threshold <= 0.0)
        return false;
    // Compare the largest component first; the remaining ratio is bounded by
    // one and its square cannot overflow for any finite positive threshold.
    if (reactionScale(value) > threshold)
        return true;
    const float3 ratio = value / threshold;
    return dot(ratio, ratio) > 1.0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void checkpoint_scene_joint_reactions(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    if (id.y == NoIndex || id.x >= jointReactionLayout.x)
        return;
    const uint index = id.y * jointReactionLayout.x + id.x;
    const uint4 state = sceneJointState[index];
    savedJointState[index] = state;
    savedJointReaction[2u * index] = sceneJointReaction[2u * index];
    savedJointReaction[2u * index + 1u] = sceneJointReaction[2u * index + 1u];
    if (state.x == 0u)
    {
        sceneJointReaction[2u * index] = float4(0.0);
        sceneJointReaction[2u * index + 1u] = float4(0.0);
        sceneJointState[index].w = 0u;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void restore_scene_joint_reactions(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    if (id.y == NoIndex || id.x >= jointReactionLayout.x || jointStepStatus[id.y] == 0u)
        return;
    const uint index = id.y * jointReactionLayout.x + id.x;
    sceneJointState[index] = savedJointState[index];
    sceneJointReaction[2u * index] = savedJointReaction[2u * index];
    sceneJointReaction[2u * index + 1u] = savedJointReaction[2u * index + 1u];
}

[shader("compute")]
[numthreads(64, 1, 1)]
void capture_scene_joint_reactions(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    if (id.y == NoIndex || id.x >= jointReactionLayout.x || jointStepStatus[id.y] != 0u)
        return;
    const uint index = id.y * jointReactionLayout.x + id.x;
    uint4 state = sceneJointState[index];
    if (state.x != 0u || !watchedSceneJoint(index))
        return;
    const uint4 span = readSceneJointSpan(index);
    float3 force = float3(0.0), couple = float3(0.0);
    for (uint row = 0u; row < span.y; ++row)
    {
        const float value = jointForces[id.y * jointReactionLayout.y + span.x + row].force;
        const uint basis = index * SceneJointCaptureWords + 1u + 2u * row;
        force += value * sceneJointRows[basis].xyz;
        couple += value * sceneJointRows[basis + 1u].xyz;
    }
    const uint substep = jointReactionLayout.w > 1u ? jointFixedSteps[jointReactionLayout.z] : 0u;
    float4 peakForce = sceneJointReaction[2u * index];
    float4 peakCouple = sceneJointReaction[2u * index + 1u];
    if (state.w == 0u || reactionMagnitudeGreater(force, peakForce.xyz))
        peakForce = float4(force, asfloat(substep));
    if (state.w == 0u || reactionMagnitudeGreater(couple, peakCouple.xyz))
        peakCouple = float4(couple, asfloat(substep));
    sceneJointReaction[2u * index] = peakForce;
    sceneJointReaction[2u * index + 1u] = peakCouple;
    state.w = 1u;
    const float2 limits = asfloat(sceneJointWatch[index].xy);
    if (reactionExceeds(force, limits.x) || reactionExceeds(couple, limits.y))
        state.xyz = uint3(1u, jointFixedSteps[id.y] + 1u, substep);
    sceneJointState[index] = state;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void import_scene_joint_reactions(uint3 id : SV_DispatchThreadID)
{
    uint count, stride;
    jointStateCopies.GetDimensions(count, stride);
    if (id.x >= count)
        return;
    const uint2 row = jointStateCopies[id.x];
    sceneJointState[row.y] = sourceJointState[row.x];
    sceneJointReaction[2u * row.y] = sourceJointReaction[2u * row.x];
    sceneJointReaction[2u * row.y + 1u] = sourceJointReaction[2u * row.x + 1u];
}
