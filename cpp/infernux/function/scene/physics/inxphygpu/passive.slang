// SPDX-FileCopyrightText: 2025 The Newton Developers
// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "model.slang"

[[vk::binding(0, 0)]] StructuredBuffer<ModelDimensions> model;
[[vk::binding(1, 0)]] StructuredBuffer<JointModel> joints;
[[vk::binding(2, 0)]] StructuredBuffer<float4> jointSpring; // linear, quadratic, cubic
[[vk::binding(3, 0)]] StructuredBuffer<float4> dofDamping; // linear, quadratic, cubic
[[vk::binding(4, 0)]] StructuredBuffer<float> springReference;
[[vk::binding(5, 0)]] StructuredBuffer<float> qpos;
[[vk::binding(6, 0)]] StructuredBuffer<float> qvel;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> qfrcPassive;
[[vk::binding(15, 0)]] StructuredBuffer<float4> sceneJointParameters;

struct ArticulationDriveLayout
{
    uint first;
    uint worldStride;
    uint2 padding;
};

[[vk::binding(16, 0)]] ConstantBuffer<ArticulationDriveLayout> sceneDrive;

float polynomialCoefficient(float3 coefficients, float displacement)
{
    return coefficients.x + coefficients.y * displacement + coefficients.z * displacement * displacement;
}

float3 springRotationFrom(uint position, float4 conjugateReference)
{
    const float4 current = normalize(float4(qpos[position], qpos[position + 1], qpos[position + 2],
                                            qpos[position + 3]));
    const float4 relative = mulQuat(conjugateReference, current);
    const float sinHalf = length(relative.yzw);
    if (sinHalf == 0.0)
        return float3(0.0);
    const float pi = 3.14159265358979323846;
    float angle = 2.0 * atan2(sinHalf, relative.x);
    if (angle > pi)
        angle -= 2.0 * pi;
    return relative.yzw * (angle / sinHalf);
}

float3 springRotation(uint position, uint reference)
{
    return springRotationFrom(position, float4(springReference[reference], -springReference[reference + 1],
                                               -springReference[reference + 2], -springReference[reference + 3]));
}

void evaluateJointPassive<let Additive : bool, let SceneDrive : bool>(uint3 id)
{
    const ModelDimensions size = model[0];
    if (id.x >= size.state.w)
        return;

    const JointModel joint = joints[id.x];
    const uint type = joint.indices.x;
    float4 drive = float4(0.0);
    if (SceneDrive)
        drive = sceneJointParameters[id.y * sceneDrive.worldStride + sceneDrive.first + id.x];
    const float3 stiffness = SceneDrive ? float3(drive.x, 0.0, 0.0) : jointSpring[id.x].xyz;
    uint reference = joint.indices.y;
    uint position = id.y * size.state.x + reference;
    uint firstDof = joint.indices.z;
    const uint dofBase = id.y * size.state.y;
    const uint count = type == JointFree ? 6 : (type == JointBall ? 3 : 1);
    for (uint i = 0; i < count; ++i)
    {
        const float velocity = qvel[dofBase + firstDof + i];
        const float3 damping = SceneDrive ? float3(drive.y, 0.0, 0.0) : dofDamping[firstDof + i].xyz;
        const float term = -velocity * polynomialCoefficient(damping, abs(velocity));
        if (Additive)
            qfrcPassive[dofBase + firstDof + i] += term;
        else
            qfrcPassive[dofBase + firstDof + i] = term;
    }

    if (!any(stiffness != float3(0.0)))
        return;
    if (!SceneDrive && type == JointFree)
    {
        const float3 translation = float3(qpos[position] - springReference[reference],
                                         qpos[position + 1] - springReference[reference + 1],
                                         qpos[position + 2] - springReference[reference + 2]);
        const float3 force = -translation * polynomialCoefficient(stiffness, length(translation));
        for (uint axis = 0; axis < 3; ++axis)
            qfrcPassive[dofBase + firstDof + axis] += force[axis];
        reference += 3;
        position += 3;
        firstDof += 3;
    }
    if (type == JointFree || type == JointBall)
    {
        // Scene ball coordinates are relative to their authored joint frame.
        const float3 angular = SceneDrive ? springRotationFrom(position, float4(1.0, 0.0, 0.0, 0.0))
                                          : springRotation(position, reference);
        const float3 torque = -angular * polynomialCoefficient(stiffness, length(angular));
        for (uint axis = 0; axis < 3; ++axis)
            qfrcPassive[dofBase + firstDof + axis] += torque[axis];
    }
    else
    {
        const float displacement = qpos[position] - (SceneDrive ? drive.z : springReference[reference]);
        qfrcPassive[dofBase + firstDof] -= displacement * polynomialCoefficient(stiffness, displacement);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void joint_passive_force(uint3 id : SV_DispatchThreadID)
{
    evaluateJointPassive<false, false>(id);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void joint_passive_force_additive(uint3 id : SV_DispatchThreadID)
{
    evaluateJointPassive<true, false>(id);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void articulation_passive_force(uint3 id : SV_DispatchThreadID)
{
    evaluateJointPassive<false, true>(id);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void articulation_passive_force_additive(uint3 id : SV_DispatchThreadID)
{
    evaluateJointPassive<true, true>(id);
}
