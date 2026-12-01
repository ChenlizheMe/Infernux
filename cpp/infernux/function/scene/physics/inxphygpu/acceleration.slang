// SPDX-FileCopyrightText: 2025 The Newton Developers
// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
// Slang adaptation of MuJoCo Warp _src/forward.py smooth force assembly.

#include "model.slang"
#include "solver_worlds.slang"
#include "scene_motion.slang"

[[vk::binding(0, 0)]] StructuredBuffer<ModelDimensions> model;
[[vk::binding(1, 0)]] StructuredBuffer<float> qfrcPassive;
[[vk::binding(2, 0)]] StructuredBuffer<SpatialMotion> bodyForce;
[[vk::binding(3, 0)]] StructuredBuffer<float> qfrcActuator;
[[vk::binding(4, 0)]] StructuredBuffer<float> qfrcApplied;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> qfrcSmooth;
[[vk::binding(6, 0)]] StructuredBuffer<BodyModel> bodies;
[[vk::binding(7, 0)]] StructuredBuffer<Pose> scenePoses;
[[vk::binding(8, 0)]] StructuredBuffer<float> sceneVelocity;
[[vk::binding(9, 0)]] RWStructuredBuffer<float> sceneAcceleration;
[[vk::binding(10, 0)]] StructuredBuffer<float> sceneTimestep;
[[vk::binding(11, 0)]] StructuredBuffer<SceneRigidMotion> sceneMotion;
[[vk::binding(12, 0)]] StructuredBuffer<SpatialMotion> centeredDof;

[shader("compute")]
INX_WORLD_ELEMENT_THREADS
void assemble_smooth_force(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    const ModelDimensions size = model[0];
    if (id.x >= size.state.z || id.y == NoIndex)
        return;
    const BodyModel body = worldBody(bodies, id.y, id.x);
    if (body.dofs.y == 0)
        return;
    // The model owns one disjoint DOF span per body. Welded descendants
    // contribute their forces through the owning body's contiguous subtree.
    const uint firstBody = id.y * size.state.z + id.x;
    SpatialMotion subtree = bodyForce[firstBody];
    for (uint child = 1; child < body.subtree.y; ++child)
        addMotion(subtree, bodyForce[firstBody + child], 1.0);
    const uint firstDof = id.y * size.state.y + body.dofs.x;
    for (uint offset = 0; offset < body.dofs.y; ++offset)
    {
        const uint dof = firstDof + offset;
        const float bias = spatialDot(centeredDof[dof], subtree);
        qfrcSmooth[dof] = qfrcPassive[dof] - bias + qfrcActuator[dof] + qfrcApplied[dof];
    }
}

[shader("compute")]
INX_WORLD_ELEMENT_THREADS
void damp_scene_free_motion(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    const ModelDimensions size = model[0];
    if (id.x >= size.state.z || id.y == NoIndex)
        return;
    const BodyModel body = worldBody(bodies, id.y, id.x);
    if (body.dofs.y != 6 || body.hierarchy.x != 0)
        return;

    const uint dof = id.y * size.state.y + body.dofs.x;
    SceneDampingDelta delta;
    if (!sceneDampingDelta(body, sceneMotion[id.x], scenePoses[id.y * size.state.z + id.x].rotation, sceneTimestep[id.y],
            float3(sceneVelocity[dof], sceneVelocity[dof + 1], sceneVelocity[dof + 2]),
            float3(sceneVelocity[dof + 3], sceneVelocity[dof + 4], sceneVelocity[dof + 5]),
            float3(sceneAcceleration[dof], sceneAcceleration[dof + 1], sceneAcceleration[dof + 2]),
            float3(sceneAcceleration[dof + 3], sceneAcceleration[dof + 4], sceneAcceleration[dof + 5]), delta))
        return;

    for (uint axis = 0; axis < 3; ++axis)
    {
        sceneAcceleration[dof + axis] += delta.originAcceleration[axis];
        sceneAcceleration[dof + 3 + axis] += delta.spinAcceleration[axis];
        // Keep M * qacc_smooth and qfrc_smooth consistent for the contact solve.
        qfrcSmooth[dof + axis] += delta.force[axis];
        qfrcSmooth[dof + 3 + axis] += delta.torque[axis];
    }
}
