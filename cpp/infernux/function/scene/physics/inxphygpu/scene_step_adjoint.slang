// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "model.slang"
#include "scene_motion.slang"
#include "linear_dispatch.slang"

[[vk::binding(0, 0)]] StructuredBuffer<float> position;
[[vk::binding(1, 0)]] StructuredBuffer<float> velocity;
[[vk::binding(2, 0)]] StructuredBuffer<float> acceleration;
[[vk::binding(3, 0)]] StructuredBuffer<float> bodyParameters; // COM xyz, linear limit, spin limit, timestep
[[vk::binding(4, 0)]] StructuredBuffer<uint> frozenAxes;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> nextPosition;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> nextVelocity;
[[vk::binding(7, 0)]] StructuredBuffer<float> nextPositionSeed;
[[vk::binding(8, 0)]] StructuredBuffer<float> nextVelocitySeed;
[[vk::binding(9, 0)]] RWStructuredBuffer<float> positionGrad;
[[vk::binding(10, 0)]] RWStructuredBuffer<float> velocityGrad;
[[vk::binding(11, 0)]] RWStructuredBuffer<float> accelerationGrad;

float3 loadStepVector(StructuredBuffer<float> buffer, uint start)
{
    return float3(buffer[start], buffer[start + 1], buffer[start + 2]);
}

SceneRigidState loadStepState(uint pos, uint vel, StructuredBuffer<float> qpos, StructuredBuffer<float> qvel)
{
    return {loadStepVector(qpos, pos),
            float4(qpos[pos + 3], qpos[pos + 4], qpos[pos + 5], qpos[pos + 6]),
            loadStepVector(qvel, vel), loadStepVector(qvel, vel + 3)};
}

[shader("compute")]
[numthreads(64, 1, 1)]
void rigid_step_forward(uint3 id : SV_DispatchThreadID)
{
    uint count, stride;
    frozenAxes.GetDimensions(count, stride);
    const uint body = linearWorkIndex<64>(id);
    if (body >= count)
        return;
    const uint pos = 7 * body;
    const uint vel = 6 * body;
    const SceneRigidState next = integrateSceneRigidBody(loadStepState(pos, vel, position, velocity),
        loadStepVector(acceleration, vel), loadStepVector(acceleration, vel + 3),
        loadStepVector(bodyParameters, vel), float2(bodyParameters[vel + 3], bodyParameters[vel + 4]),
        frozenAxes[body], bodyParameters[vel + 5]);
    storeSceneRigidState(next, pos, vel, nextPosition, nextVelocity);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void rigid_step_backward(uint3 id : SV_DispatchThreadID)
{
    uint count, stride;
    frozenAxes.GetDimensions(count, stride);
    const uint body = linearWorkIndex<64>(id);
    if (body >= count)
        return;
    const uint pos = 7 * body;
    const uint vel = 6 * body;
    var initial = diffPair(loadStepState(pos, vel, position, velocity));
    var linear = diffPair(loadStepVector(acceleration, vel));
    var angular = diffPair(loadStepVector(acceleration, vel + 3));
    const SceneRigidState outSeed = loadStepState(pos, vel, nextPositionSeed, nextVelocitySeed);
    const SceneRigidState.Differential seed = {outSeed.position, outSeed.orientation,
                                               outSeed.originVelocity, outSeed.localSpin};
    bwd_diff(integrateSceneRigidBody)(initial, linear, angular, loadStepVector(bodyParameters, vel),
        float2(bodyParameters[vel + 3], bodyParameters[vel + 4]), frozenAxes[body], bodyParameters[vel + 5], seed);
    const SceneRigidState inputGrad = {initial.d.position, initial.d.orientation,
                                       initial.d.originVelocity, initial.d.localSpin};
    storeSceneRigidState(inputGrad, pos, vel, positionGrad, velocityGrad);
    [unroll]
    for (uint axis = 0; axis < 3; ++axis)
    {
        accelerationGrad[vel + axis] = linear.d[axis];
        accelerationGrad[vel + 3 + axis] = angular.d[axis];
    }
}
