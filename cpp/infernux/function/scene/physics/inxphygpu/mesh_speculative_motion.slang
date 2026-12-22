// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "collision_bounds.slang"
#include "collision_geometry.slang"
#include "prescribed_motion.slang"
#include "solver_worlds.slang"

[[vk::binding(0, 0)]] StructuredBuffer<ModelDimensions> motionDimensions;
[[vk::binding(1, 0)]] StructuredBuffer<GeomModel> motionGeometries;
[[vk::binding(2, 0)]] StructuredBuffer<LocalBound> motionBounds;
[[vk::binding(3, 0)]] StructuredBuffer<BodyModel> motionBodies;
[[vk::binding(4, 0)]] StructuredBuffer<Pose> motionBodyPoses;
[[vk::binding(5, 0)]] StructuredBuffer<float> motionVelocities;
[[vk::binding(6, 0)]] StructuredBuffer<float> motionTimesteps;
[[vk::binding(7, 0)]] StructuredBuffer<uint4> motionCcdModes;
[[vk::binding(8, 0)]] RWStructuredBuffer<MeshSpeculativeMotion> meshMotionOutput;
[[vk::binding(9, 0)]] StructuredBuffer<PrescribedMotion> meshSupportMotion;
[[vk::binding(10, 0)]] StructuredBuffer<uint> meshFixedSteps;

[shader("compute")]
[numthreads(64, 1, 1)]
void prepare_mesh_speculative_motion(uint3 thread : SV_DispatchThreadID)
{
    const uint3 id = solverDispatchId(thread);
    const ModelDimensions dims = motionDimensions[0];
    if (id.x >= dims.layout.x)
        return;

    const GeomModel geometry = motionGeometries[id.x];
    const BodyModel body = worldBody(motionBodies, id.y, geometry.indices.x);
    MeshSpeculativeMotion motion = {};
    if (geometry.indices.y == GeomTriangleMesh && body.dofs.y == 0u && body.hierarchy.w == NoIndex)
    {
        bool stationary = true;
        const uint supportRow = prescribedRow(body, dims.layout.y);
        if (supportRow != NoIndex)
        {
            const PrescribedMotion support = meshSupportMotion[id.y * prescribedStride(dims, motionBodies[0]) + supportRow];
            stationary = support.step != meshFixedSteps[id.y] + 1u ||
                         (all(support.linear.xyz == 0.0) && all(support.angular.xyz == 0.0));
        }
        motion.centerStatic.w = float(stationary);
    }

    uint rows, stride;
    motionCcdModes.GetDimensions(rows, stride);
    const uint ccdMode = motionCcdModes[rows == 1u ? 0u : geometry.indices.x].z;
    if (geometry.indices.y == GeomBox && body.dofs.y != 0u && ccdMode == 0u)
    {
        const Pose pose = motionBodyPoses[id.y * dims.state.z + geometry.indices.x];
        const uint v = id.y * dims.state.y + body.dofs.x;
        const float h = motionTimesteps[id.y];
        const float3 spin = h * rotateVector(float3(motionVelocities[v + 3u], motionVelocities[v + 4u],
                                                    motionVelocities[v + 5u]), pose.rotation);
        const float3 offset = rotateVector(body.inertialPosition.xyz, pose.rotation);
        // Free qvel stores the origin twist. Express the predictive bound about the COM.
        const float3 originAdvance = h * float3(motionVelocities[v], motionVelocities[v + 1u], motionVelocities[v + 2u]);
        const float3 advance = originAdvance + cross(spin, offset);
        const float spinBound = length(spin) * body.subtreeMass.z;
        // Below the existing contact band, every point stays within the usual query reach.
        if (length(advance) + spinBound > motionBounds[id.x].radii.y)
        {
            motion.advanceRadius = float4(advance, spinBound);
            motion.spinActive = float4(spin, 1.0);
            motion.centerStatic.xyz = pose.position.xyz + offset;
        }
    }
    meshMotionOutput[id.y * dims.layout.x + id.x] = motion;
}
