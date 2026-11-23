// SPDX-FileCopyrightText: 2025 The Newton Developers
// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
// Slang adaptation of MuJoCo Warp _src/smooth.py com_pos and crb.

#include "model.slang"
#include "solver_worlds.slang"

[[vk::binding(0, 0)]] StructuredBuffer<ModelDimensions> model;
[[vk::binding(1, 0)]] StructuredBuffer<BodyModel> bodies;
[[vk::binding(2, 0)]] StructuredBuffer<CartesianFrame> inertialFrame;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> subtreeCom;
[[vk::binding(4, 0)]] RWStructuredBuffer<SpatialInertia> centeredInertia;
[[vk::binding(5, 0)]] StructuredBuffer<JointModel> joints;
[[vk::binding(6, 0)]] StructuredBuffer<Pose> bodyPose;
[[vk::binding(7, 0)]] StructuredBuffer<JointPose> jointPose;
[[vk::binding(8, 0)]] RWStructuredBuffer<SpatialMotion> centeredDof;
[[vk::binding(9, 0)]] RWStructuredBuffer<SpatialInertia> compositeInertia;
[[vk::binding(10, 0)]] StructuredBuffer<DofModel> dofs;
[[vk::binding(11, 0)]] RWStructuredBuffer<float> massMatrix;
[[vk::binding(12, 0)]] RWStructuredBuffer<CartesianFrame> sceneInertialFrame;

[shader("compute")]
[numthreads(64, 1, 1)]
void subtree_com(uint3 id : SV_DispatchThreadID)
{
    const uint count = model[0].state.z;
    if (id.x == 0 || id.x >= count)
        return;
    const uint base = id.y * count;
    const BodyModel body = bodies[id.x];
    float3 weighted = float3(0.0);
    for (uint child = id.x; child < id.x + body.subtree.y; ++child)
        weighted += inertialFrame[base + child].position.xyz * bodies[child].inertiaMass.w;
    const float mass = body.subtreeMass.x;
    const float3 result = mass < 1.0e-15 ? inertialFrame[base + id.x].position.xyz : weighted / mass;
    subtreeCom[base + id.x] = float4(result, 0.0);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void subtree_com_world(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    const uint count = model[0].state.z;
    const uint base = id.y * count;
    float3 weighted = inertialFrame[base].position.xyz * bodies[0].inertiaMass.w;
    for (uint root = 1; root < count; root += bodies[root].subtree.y)
        weighted += subtreeCom[base + root].xyz * bodies[root].subtreeMass.x;
    const float mass = bodies[0].subtreeMass.x;
    const float3 result = mass < 1.0e-15 ? inertialFrame[base].position.xyz : weighted / mass;
    subtreeCom[base] = float4(result, 0.0);
}

SpatialInertia centerInertia(BodyModel body, CartesianFrame frame, float3 center)
{
    const float3 inertia = body.inertiaMass.xyz;
    const float mass = body.inertiaMass.w;
    const float3 offset = frame.position.xyz - center;
    const float3 row0 = frame.row0.xyz * inertia;
    const float3 row1 = frame.row1.xyz * inertia;
    const float3 row2 = frame.row2.xyz * inertia;
    SpatialInertia value;
    value.rotation = float4(dot(row0, frame.row0.xyz), dot(row1, frame.row1.xyz), dot(row2, frame.row2.xyz),
                            dot(row0, frame.row1.xyz));
    value.rotation.xyz += mass * (offset.yzx * offset.yzx + offset.zxy * offset.zxy);
    value.rotation.w -= mass * offset.x * offset.y;
    value.products = float4(dot(row0, frame.row2.xyz) - mass * offset.x * offset.z,
                            dot(row1, frame.row2.xyz) - mass * offset.y * offset.z, 0.0, 0.0);
    value.firstMomentMass = float4(mass * offset, mass);
    return value;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cinert(uint3 id : SV_DispatchThreadID)
{
    const uint count = model[0].state.z;
    if (id.x >= count)
        return;
    const uint base = id.y * count;
    const BodyModel body = bodies[id.x];
    centeredInertia[base + id.x] =
        centerInertia(body, inertialFrame[base + id.x], subtreeCom[base + body.subtree.x].xyz);
}

void writeFreeTranslations(uint first)
{
    centeredDof[first] = spatial(float3(0.0), float3(1.0, 0.0, 0.0));
    centeredDof[first + 1] = spatial(float3(0.0), float3(0.0, 1.0, 0.0));
    centeredDof[first + 2] = spatial(float3(0.0), float3(0.0, 0.0, 1.0));
}

void writeRotatingDofs(uint first, float4 rotation, float3 offset)
{
    const float3 x = rotateVector(float3(1.0, 0.0, 0.0), rotation);
    const float3 y = rotateVector(float3(0.0, 1.0, 0.0), rotation);
    const float3 z = rotateVector(float3(0.0, 0.0, 1.0), rotation);
    centeredDof[first] = spatial(x, cross(x, offset));
    centeredDof[first + 1] = spatial(y, cross(y, offset));
    centeredDof[first + 2] = spatial(z, cross(z, offset));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void prepare_independent_body_mass(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    const ModelDimensions size = model[0];
    if (id.x >= size.state.z)
        return;
    const uint row = id.y * size.state.z + id.x;
    const BodyModel body = bodies[id.x];
    const Pose pose = bodyPose[row];
    const CartesianFrame frame = bodyInertialFrame(body, pose);
    const float mass = body.subtreeMass.x;
    const float3 weighted = float3(0.0) + frame.position.xyz * body.inertiaMass.w;
    const float3 center = id.x == 0 || mass < 1.0e-15 ? frame.position.xyz : weighted / mass;
    const SpatialInertia inertia = centerInertia(body, frame, center);
    sceneInertialFrame[row] = frame;
    subtreeCom[row] = float4(center, 0.0);
    centeredInertia[row] = inertia;
    if (body.dofs.y == 0)
        return;

    const float3 x = float3(1.0, 0.0, 0.0);
    const float3 y = float3(0.0, 1.0, 0.0);
    const float3 z = float3(0.0, 0.0, 1.0);
    const float3 rx = rotateVector(x, pose.rotation);
    const float3 ry = rotateVector(y, pose.rotation);
    const float3 rz = rotateVector(z, pose.rotation);
    const float3 offset = center - pose.position.xyz;
    const float3 zero = float3(0.0);
    const SpatialMotion coordinates[6] = {
        spatial(zero, x), spatial(zero, y), spatial(zero, z),
        spatial(rx, cross(rx, offset)), spatial(ry, cross(ry, offset)), spatial(rz, cross(rz, offset))};

    const uint first = id.y * size.state.y + body.dofs.x;
    const uint massBase = id.y * size.layout.w;
    for (uint axis = 0; axis < 6u; ++axis)
    {
        const SpatialMotion coordinate = coordinates[axis];
        centeredDof[first + axis] = coordinate;
        const DofModel dof = dofs[body.dofs.x + axis];
        const uint rowStart = massBase + dof.indices.z;
        const SpatialMotion response = inertiaTimesMotion(inertia, coordinate);
        uint column = dof.indices.w - 1u;
        massMatrix[rowStart + column] = dof.armature + spatialDot(coordinate, response);
        uint parent = dof.indices.y;
        while (column != 0u && parent != NoIndex)
        {
            --column;
            massMatrix[rowStart + column] = spatialDot(coordinates[parent - body.dofs.x], response);
            parent = dofs[parent].indices.y;
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cdof(uint3 id : SV_DispatchThreadID)
{
    const ModelDimensions size = model[0];
    if (id.x >= size.state.w)
        return;
    const JointModel joint = joints[id.x];
    const uint body = joint.indices.w;
    const uint bodyBase = id.y * size.state.z;
    const uint type = joint.indices.x;
    uint first = id.y * size.state.y + joint.indices.z;
    const JointPose pose = jointPose[id.y * size.state.w + id.x];
    const float3 offset = subtreeCom[bodyBase + bodies[body].subtree.x].xyz - pose.anchor.xyz;
    if (type == JointFree)
    {
        writeFreeTranslations(first);
        first += 3;
    }
    if (type == JointFree || type == JointBall)
    {
        writeRotatingDofs(first, bodyPose[bodyBase + body].rotation, offset);
    }
    else if (type == JointSlide)
        centeredDof[first] = spatial(float3(0.0), pose.axis.xyz);
    else
        centeredDof[first] = spatial(pose.axis.xyz, cross(pose.axis.xyz, offset));
}

void assembleMass<let StoreComposite : bool>(uint3 id)
{
    const ModelDimensions size = model[0];
    if (id.x >= size.state.z)
        return;
    const BodyModel body = bodies[id.x];
    if (!StoreComposite && body.dofs.y == 0)
        return;

    const uint firstBody = id.y * size.state.z + id.x;
    SpatialInertia value = centeredInertia[firstBody];
    // World row zero keeps its own inertia. Moving bodies include every
    // descendant, including welded bodies without a DOF span of their own.
    const uint subtreeSize = id.x == 0 ? 1 : body.subtree.y;
    for (uint child = 1; child < subtreeSize; ++child)
    {
        const SpatialInertia next = centeredInertia[firstBody + child];
        value.rotation += next.rotation;
        value.products += next.products;
        value.firstMomentMass += next.firstMomentMass;
    }
    if (StoreComposite)
        compositeInertia[firstBody] = value;

    const uint dofBase = id.y * size.state.y;
    const uint massBase = id.y * size.layout.w;
    for (uint i = 0; i < body.dofs.y; ++i)
    {
        const uint index = body.dofs.x + i;
        const DofModel dof = dofs[index];
        const uint row = massBase + dof.indices.z;
        const SpatialMotion coordinate = centeredDof[dofBase + index];
        const SpatialMotion response = inertiaTimesMotion(value, coordinate);
        uint offset = dof.indices.w - 1;
        massMatrix[row + offset] = dof.armature + spatialDot(coordinate, response);
        uint parent = dof.indices.y;
        while (offset != 0 && parent != NoIndex)
        {
            --offset;
            massMatrix[row + offset] = spatialDot(centeredDof[dofBase + parent], response);
            parent = dofs[parent].indices.y;
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void assemble_mass(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    assembleMass<false>(id);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void assemble_mass_and_composite(uint3 id : SV_DispatchThreadID)
{
    assembleMass<true>(id);
}
