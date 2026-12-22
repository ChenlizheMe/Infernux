// SPDX-FileCopyrightText: 2025 The Newton Developers
// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
// Slang adaptation of MuJoCo Warp _src/smooth.py com_vel and rne bias forces.

#include "model.slang"
#include "solver_worlds.slang"

[[vk::binding(0, 0)]] StructuredBuffer<ModelDimensions> model;
[[vk::binding(1, 0)]] StructuredBuffer<BodyModel> bodies;
[[vk::binding(2, 0)]] StructuredBuffer<JointModel> joints;
[[vk::binding(3, 0)]] StructuredBuffer<uint> branches;
[[vk::binding(4, 0)]] StructuredBuffer<float> qvel;
[[vk::binding(5, 0)]] StructuredBuffer<SpatialMotion> centeredDof;
[[vk::binding(6, 0)]] RWStructuredBuffer<SpatialMotion> centeredDofDot;
[[vk::binding(7, 0)]] RWStructuredBuffer<SpatialMotion> bodyVelocity;
[[vk::binding(8, 0)]] StructuredBuffer<float4> gravity;
[[vk::binding(9, 0)]] RWStructuredBuffer<SpatialMotion> biasAcceleration;
[[vk::binding(10, 0)]] StructuredBuffer<SpatialInertia> centeredInertia;
[[vk::binding(11, 0)]] RWStructuredBuffer<SpatialMotion> bodyForce;
[[vk::binding(12, 0)]] StructuredBuffer<float> passiveForce;
[[vk::binding(13, 0)]] StructuredBuffer<float> commandedForce;
[[vk::binding(14, 0)]] StructuredBuffer<float> appliedForce;
[[vk::binding(15, 0)]] RWStructuredBuffer<float> smoothForce;

SpatialMotion spatialBiasForce(SpatialInertia inertia, SpatialMotion velocity, SpatialMotion acceleration)
{
    SpatialMotion force = inertiaTimesMotion(inertia, acceleration);
    addMotion(force, motionCrossForce(velocity, inertiaTimesMotion(inertia, velocity)), 1.0);
    return force;
}

[shader("compute")]
INX_WORLD_ELEMENT_THREADS
void prepare_independent_smooth_force(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    const ModelDimensions size = model[0];
    if (id.x >= size.state.z || id.y == NoIndex)
        return;
    const uint row = id.y * size.state.z + id.x;
    const BodyModel body = worldBody(bodies, id.y, id.x);
    const SpatialMotion zero = spatial(float3(0.0), float3(0.0));
    if (body.dofs.y == 0u)
    {
        bodyVelocity[row] = zero;
        return;
    }

    // A controlled free body owns all six of its coordinates and has no descendants.
    const uint first = id.y * size.state.y + body.dofs.x;
    SpatialMotion velocity = zero;
    SpatialMotion acceleration = spatial(float3(0.0), -gravity[id.y].xyz);
    for (uint axis = 0u; axis < 3u; ++axis)
    {
        const uint dof = first + axis;
        const float speed = qvel[dof];
        addMotion(velocity, centeredDof[dof], speed);
        centeredDofDot[dof] = zero;
        addMotion(acceleration, zero, speed);
    }
    const SpatialMotion translation = velocity;
    for (uint axis = 3u; axis < 6u; ++axis)
    {
        const uint dof = first + axis;
        const SpatialMotion coordinate = centeredDof[dof];
        const SpatialMotion derivative = motionCross(translation, coordinate);
        const float speed = qvel[dof];
        centeredDofDot[dof] = derivative;
        addMotion(velocity, coordinate, speed);
        addMotion(acceleration, derivative, speed);
    }
    bodyVelocity[row] = velocity;
    const SpatialMotion force = spatialBiasForce(centeredInertia[row], velocity, acceleration);
    for (uint axis = 0u; axis < 6u; ++axis)
    {
        const uint dof = first + axis;
        const float bias = spatialDot(centeredDof[dof], force);
        smoothForce[dof] = passiveForce[dof] - bias + commandedForce[dof] + appliedForce[dof];
    }
}

[shader("compute")]
INX_WORLD_ELEMENT_THREADS
void comvel_branch(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    const ModelDimensions size = model[0];
    const uint branchCount = size.layout.z;
    if (id.x >= branchCount || id.y == NoIndex)
        return;
    const uint bodyBase = id.y * size.state.z;
    const uint dofBase = id.y * size.state.y;
    const SpatialMotion zero = spatial(float3(0.0), float3(0.0));
    SpatialMotion velocity = zero;
    if (id.x == 0)
        bodyVelocity[bodyBase] = zero;

    for (uint index = branches[id.x]; index < branches[id.x + 1]; ++index)
    {
        const uint bodyIndex = branches[branchCount + 1 + index];
        const BodyModel body = worldBody(bodies, id.y, bodyIndex);
        const bool publish = body.subtree.z == id.x;
        for (uint local = 0; local < body.hierarchy.z; ++local)
        {
            const JointModel joint = joints[body.hierarchy.y + local];
            uint first = dofBase + joint.indices.z;
            const uint type = joint.indices.x;
            if (type == JointFree)
            {
                for (uint axis = 0; axis < 3; ++axis)
                {
                    const uint dof = first + axis;
                    addMotion(velocity, centeredDof[dof], qvel[dof]);
                    if (publish)
                        centeredDofDot[dof] = zero;
                }
                first += 3;
            }
            const uint count = type == JointFree || type == JointBall ? 3 : 1;
            const SpatialMotion jointVelocity = velocity;
            for (uint axis = 0; axis < count; ++axis)
            {
                const uint dof = first + axis;
                const SpatialMotion coordinate = centeredDof[dof];
                if (publish)
                    centeredDofDot[dof] = motionCross(jointVelocity, coordinate);
                addMotion(velocity, coordinate, qvel[dof]);
            }
        }
        if (publish)
            bodyVelocity[bodyBase + bodyIndex] = velocity;
    }
}

[shader("compute")]
INX_WORLD_ELEMENT_THREADS
void bias_acceleration_branch(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    const ModelDimensions size = model[0];
    const uint branchCount = size.layout.z;
    if (id.x >= branchCount || id.y == NoIndex)
        return;
    const uint bodyBase = id.y * size.state.z;
    const uint dofBase = id.y * size.state.y;
    SpatialMotion acceleration = spatial(float3(0.0), -gravity[id.y].xyz);
    if (id.x == 0)
        biasAcceleration[bodyBase] = acceleration;
    for (uint index = branches[id.x]; index < branches[id.x + 1]; ++index)
    {
        const uint bodyIndex = branches[branchCount + 1 + index];
        const BodyModel body = worldBody(bodies, id.y, bodyIndex);
        for (uint offset = 0; offset < body.dofs.y; ++offset)
        {
            const uint dof = dofBase + body.dofs.x + offset;
            addMotion(acceleration, centeredDofDot[dof], qvel[dof]);
        }
        if (body.subtree.z == id.x)
            biasAcceleration[bodyBase + bodyIndex] = acceleration;
    }
}

[shader("compute")]
INX_WORLD_ELEMENT_THREADS
void bias_force_body(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    const uint count = model[0].state.z;
    if (id.x >= count || id.y == NoIndex)
        return;
    const uint index = id.y * count + id.x;
    if (id.x == 0)
    {
        bodyForce[index] = spatial(float3(0.0), float3(0.0));
        return;
    }
    bodyForce[index] = spatialBiasForce(centeredInertia[index], bodyVelocity[index], biasAcceleration[index]);
}
