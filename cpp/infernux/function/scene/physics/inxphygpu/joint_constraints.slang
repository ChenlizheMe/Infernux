// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "model.slang"
#include "constraint_data.slang"
#include "contact_avbd_data.slang"
#include "constraint_stream.slang"

struct JointConstraintModel
{
    uint4 source; // row kind, joint index, unused, source id
    float4 data;  // limit lower, upper, margin, unused
    float4 extra; // unused, inverse weight, friction loss, unused
};

[[vk::binding(1, 0)]] StructuredBuffer<uint4> jointConstraintDimensions; // candidates, nq, unused, unused
[[vk::binding(2, 0)]] StructuredBuffer<JointConstraintModel> jointConstraints;
[[vk::binding(3, 0)]] StructuredBuffer<JointModel> joints;
[[vk::binding(9, 0)]] StructuredBuffer<float> qpos;
[[vk::binding(10, 0)]] StructuredBuffer<float> qvel;

[shader("compute")]
[numthreads(64, 1, 1)]
void emit_joint_constraint_rows(uint3 id : SV_DispatchThreadID)
{
    const uint4 counts = jointConstraintDimensions[0];
    if (id.x >= counts.x)
        return;
    uint tableRows, elementBytes;
    jointConstraints.GetDimensions(tableRows, elementBytes);
    const uint tableBase = tableRows == counts.x ? 0u : id.y * counts.x;
    const JointConstraintModel constraint = jointConstraints[tableBase + id.x];
    const uint4 source = constraint.source;
    if (source.x != LimitRow)
        return;

    const uint positionBase = id.y * counts.y;
    const uint4 joint = joints[source.y].indices;
    const uint q = positionBase + joint.y;
    uint3 dof = uint3(joint.z, 0u, 0u);
    uint width = 1u;
    float3 jacobian = float3(1.0, 0.0, 0.0);
    const float margin = constraint.data.z;
    float distance = 0.0;
    const bool angular = joint.x != JointSlide;
    if (joint.x == JointBall)
    {
        const float4 orientation = normalize(float4(qpos[q], qpos[q + 1u], qpos[q + 2u], qpos[q + 3u]));
        const float3 rotation = rotationVector(orientation);
        const float angle = length(rotation);
        distance = max(constraint.data.x, constraint.data.y) - angle - margin;
        if (distance >= 0.0)
            return;
        jacobian = -rotation / max(angle, ContactSolverMinValue);
        dof = joint.z + uint3(0u, 1u, 2u);
        width = 3u;
    }
    else
    {
        const float lower = qpos[q] - constraint.data.x;
        const float upper = constraint.data.y - qpos[q];
        distance = min(lower, upper) - margin;
        if (distance >= 0.0)
            return;
        jacobian.x = lower < upper ? 1.0 : -1.0;
    }

    const uint2 block = reserveConstraintBlock(id.y, 1u, width);
    if (block.x == NoIndex)
        return;
    const uint4 limits = settings[0];
    const uint4 config = settings[1];
    const uint columnBase = id.y * limits.w + block.y;
    const uint dofBase = id.y * config.y;
    float velocity = 0.0;
    for (uint i = 0u; i < width; ++i)
    {
        columns[columnBase + i] = {dof[i], jacobian[i]};
        velocity += jacobian[i] * qvel[dofBase + dof[i]];
    }
    const float h = asfloat(settings[2u + id.y].x);
    const float inverseWeight = max(constraint.extra.y, ContactSolverMinValue);
    const float kPair = 1.0 / max(inverseWeight * h * h, ContactSolverMinValue);
    const float kCap = clamp(1.0e5 * kPair, AvbdPenaltyMin, AvbdPenaltyMax);
    const float reference = -((1.0 - AvbdAlpha) * distance / h + velocity) / h;
    const uint role = AvbdHardRole | AvbdArticulationRole | (angular ? AvbdAngularRole : 0u);
    ConstraintRow row = {uint4(block.y, width, source.w, 0u), float4(distance + margin, margin, velocity, reference),
                         1.0 / inverseWeight, kCap, LimitRow, role};
    rows[id.y * limits.z + block.x] = row;
}
