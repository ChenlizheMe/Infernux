// SPDX-FileCopyrightText: 2025 The Newton Developers
// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
// Slang adaptation of MuJoCo Warp _src/support.py apply_ft and _src/passive.py gravity forces.

#include "model.slang"
#include "solver_worlds.slang"

[[vk::binding(0, 0)]] StructuredBuffer<ModelDimensions> model;
[[vk::binding(1, 0)]] StructuredBuffer<BodyModel> bodies;
[[vk::binding(2, 0)]] StructuredBuffer<CartesianFrame> inertialFrame;
[[vk::binding(3, 0)]] StructuredBuffer<float4> subtreeCom;
[[vk::binding(4, 0)]] StructuredBuffer<float4> gravity;
[[vk::binding(7, 0)]] StructuredBuffer<DofModel> dofs;
[[vk::binding(8, 0)]] StructuredBuffer<SpatialMotion> centeredDof;
[[vk::binding(12, 0)]] RWStructuredBuffer<float> qfrcGravityCompensation;

SpatialMotion gravityWrench(BodyModel body, float3 offset, float3 acceleration)
{
    const float3 force = -acceleration * (body.inertiaMass.w * body.subtreeMass.y);
    return spatial(cross(offset, force), force);
}

[shader("compute")]
INX_WORLD_ELEMENT_THREADS
void project_passive_gravity_compensation(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    const ModelDimensions size = model[0];
    if (id.x >= size.state.y || id.y == NoIndex)
        return;
    const uint dofIndex = id.y * size.state.y + id.x;
    const DofModel dof = dofs[id.x];
    float compensation = 0.0;
    const uint first = dof.indices.x;
    const uint end = first + bodies[first].subtree.y;
    const uint base = id.y * size.state.z;
    const SpatialMotion coordinate = centeredDof[dofIndex];
    const float3 center = subtreeCom[base + bodies[first].subtree.x].xyz;
    const float3 acceleration = gravity[id.y].xyz;
    for (uint index = first; index < end; ++index)
    {
        const float3 offset = inertialFrame[base + index].position.xyz - center;
        compensation += spatialDot(coordinate, gravityWrench(worldBody(bodies, id.y, index), offset, acceleration));
    }
    qfrcGravityCompensation[dofIndex] = compensation;
}
