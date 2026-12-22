// SPDX-FileCopyrightText: 2025 The Newton Developers
// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
// Slang adaptation of MuJoCo Warp _src/forward.py semi-implicit advancement.

#include "model.slang"
#include "constraint_data.slang"
#include "contact_avbd_data.slang"
#include "fixed_world_selection.slang"
#include "integrate_position.slang"
#include "linear_dispatch.slang"
#include "scene_motion.slang"
#include "solver_worlds.slang"

[[vk::binding(0, 0)]] StructuredBuffer<ModelDimensions> model;
[[vk::binding(1, 0)]] StructuredBuffer<JointModel> joints;
[[vk::binding(2, 0)]] StructuredBuffer<float> timestep;
[[vk::binding(3, 0)]] StructuredBuffer<float> qacc;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> qvel;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> qpos;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> previousAcceleration;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> time;
[[vk::binding(8, 0)]] StructuredBuffer<float> solvedAcceleration;
[[vk::binding(9, 0)]] StructuredBuffer<DofModel> dofs;
[[vk::binding(15, 0)]] StructuredBuffer<uint> contactStepStatus;
[[vk::binding(16, 0)]] RWStructuredBuffer<uint> fixedSteps;
[[vk::binding(17, 0)]] StructuredBuffer<BodyModel> sceneBodies;
[[vk::binding(18, 0)]] StructuredBuffer<SceneRigidMotion> sceneMotion;
[[vk::binding(19, 0)]] StructuredBuffer<SceneBodyActivity> bodyActivity;
[[vk::binding(21, 0)]] StructuredBuffer<uint4> constraintSettings;
[[vk::binding(26, 0)]] RWStructuredBuffer<float2> avbdDisplacement;
[[vk::binding(27, 0)]] StructuredBuffer<uint4> avbdGraph;
[[vk::binding(28, 0)]] StructuredBuffer<float> avbdPreviousAcceleration;

void advanceVelocity(uint dof, uint world)
{
    const uint count = model[0].state.y;
    const uint index = world * count + dof;
    qvel[index] += qacc[index] * timestep[world];
    previousAcceleration[index] = solvedAcceleration[index];
}

void advancePosition(uint jointIndex, uint world)
{
    const ModelDimensions size = model[0];
    const JointModel joint = joints[jointIndex];
    const float dt = timestep[world];
    const uint type = joint.indices.x;
    const uint pos = world * size.state.x + joint.indices.y;
    const uint velocity = world * size.state.y + joint.indices.z;
    float3 linear = float3(0.0);
    float3 angular = float3(0.0);
    if (type == JointFree)
    {
        linear = float3(qvel[velocity], qvel[velocity + 1], qvel[velocity + 2]);
        angular = float3(qvel[velocity + 3], qvel[velocity + 4], qvel[velocity + 5]);
    }
    else if (type == JointBall)
        angular = float3(qvel[velocity], qvel[velocity + 1], qvel[velocity + 2]);
    else
        linear.x = qvel[velocity];
    integrateJointPosition(type, pos, linear, angular, dt, qpos, qpos);
}

void seedAvbdDisplacement<let SceneBody : bool>(uint3 id)
{
    const uint4 scene = constraintSettings[1];
    const uint bodyCount = scene.y / 6u;
    if (id.x >= bodyCount || id.y >= scene.z || !fixedWorldEnabled(id.y))
        return;
    const uint vel = id.y * scene.y + (SceneBody ? joints[id.x].indices.z : id.x * 6u);
    const float h = asfloat(constraintSettings[2u + id.y].x);
    const float3 applied = float3(qacc[vel], qacc[vel + 1u], qacc[vel + 2u]);
    const float3 initialSpin = float3(qvel[vel + 3u], qvel[vel + 4u], qvel[vel + 5u]);
    float3 translation = h * float3(qvel[vel], qvel[vel + 1u], qvel[vel + 2u]) + h * h * applied;
    const float3 rotationStep = h * initialSpin + h * h * float3(qacc[vel + 3u], qacc[vel + 4u], qacc[vel + 5u]);
    if (SceneBody)
    {
        const JointModel joint = joints[id.x];
        const float3 center = worldBody(sceneBodies, id.y, joint.indices.w).inertialPosition.xyz;
        if (any(center != 0.0))
        {
            const uint p = id.y * (7u * bodyCount) + joint.indices.y + 3u;
            const float4 pose = float4(qpos[p], qpos[p+1u], qpos[p+2u], qpos[p+3u]);
            translation = sceneInertialOriginDisplacement(pose, initialSpin, translation, rotationStep, center, h);
        }
    }

    float3 supportedTravel = float3(0.0);
    const uint graphBase = id.y * (AvbdGraphHeaderWords + bodyCount + 2u * constraintSettings[0].z);
    const float magnitudeSquared = dot(applied, applied);
    if (avbdGraph[graphBase].x == 0u && avbdGraph[graphBase + AvbdGraphHeaderWords + id.x].y != 0u &&
        magnitudeSquared > 0.0)
    {
        const float3 previous = float3(avbdPreviousAcceleration[vel], avbdPreviousAcceleration[vel + 1u],
                                      avbdPreviousAcceleration[vel + 2u]);
        // Estimate how much of the applied load contacts support. Keep the inertial target intact.
        const float freeFraction = saturate(dot(previous, applied) / magnitudeSquared);
        supportedTravel = (1.0 - freeFraction) * h * h * applied;
    }
    [ForceUnroll]
    for (uint axis = 0u; axis < 3u; ++axis)
    {
        avbdDisplacement[vel + axis] = float2(translation[axis] - supportedTravel[axis], translation[axis]);
        avbdDisplacement[vel + 3u + axis] = float2(rotationStep[axis]);
    }
}

// Independent free joints are the only generalized blocks entering these passes.
[shader("compute")]
[numthreads(64, 1, 1)]
void seed_avbd_scene_displacement(uint3 id : SV_DispatchThreadID)
{
    seedAvbdDisplacement<true>(id);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void seed_avbd_model_displacement(uint3 id : SV_DispatchThreadID)
{
    seedAvbdDisplacement<false>(id);
}

void advanceSceneBody<let SolvedPose : bool>(uint jointIndex, uint world)
{
    const ModelDimensions size = model[0];
    const JointModel joint = joints[jointIndex];
    const uint body = joint.indices.w;
    const uint pos = world * size.state.x + joint.indices.y;
    const uint vel = world * size.state.y + joint.indices.z;
    const float dt = timestep[world];
    const SceneRigidState initial = loadSceneRigidState(pos, vel, qpos, qvel);
    const BodyModel properties = worldBody(sceneBodies, world, body);
    SceneRigidState next;
    if (SolvedPose)
    {
        // .x is the accepted velocity-solve displacement; .y is the optional positional post-stabilization delta.
        const float3 vx = float3(avbdDisplacement[vel].x, avbdDisplacement[vel+1u].x, avbdDisplacement[vel+2u].x);
        const float3 vr = float3(avbdDisplacement[vel+3u].x, avbdDisplacement[vel+4u].x, avbdDisplacement[vel+5u].x);
        const float3 px = float3(avbdDisplacement[vel].y, avbdDisplacement[vel+1u].y, avbdDisplacement[vel+2u].y);
        const float3 pr = float3(avbdDisplacement[vel+3u].y, avbdDisplacement[vel+4u].y, avbdDisplacement[vel+5u].y);
        // Remove only inward velocity components opposed by positional stabilization so
        // wedged contacts do not recycle blocked penetration travel into the next step.
        float3 vVel = vx;
        float3 rVel = vr;
        const float pxSq = dot(px, px);
        if (pxSq > 0.0)
            vVel += saturate(-dot(vVel, px) / pxSq) * px;
        const float prSq = dot(pr, pr);
        if (prSq > 0.0)
            rVel += saturate(-dot(rVel, pr) / prSq) * pr;
        next = commitSceneDisplacement(initial, vVel, rVel, properties.inertialPosition.xyz,
                                       sceneMotion[body].velocityLimit, properties.subtree.w, dt);
        if (any(px != 0.0) || any(pr != 0.0))
        {
            const SceneRigidState pose = commitSceneDisplacement(initial, vx + px, vr + pr,
                                                                 properties.inertialPosition.xyz,
                                                                 sceneMotion[body].velocityLimit,
                                                                 properties.subtree.w, dt);
            if (any(pose.orientation != next.orientation))
                rebaseSceneMotion(next, pose.orientation, properties.inertialPosition.xyz);
            next.position = pose.position;
        }
    }
    else
    {
        const float3 linearAccel = float3(qacc[vel], qacc[vel + 1], qacc[vel + 2]);
        const float3 spinAccel = float3(qacc[vel + 3], qacc[vel + 4], qacc[vel + 5]);
        next = integrateSceneRigidBody(initial, linearAccel, spinAccel, properties.inertialPosition.xyz,
                                       sceneMotion[body].velocityLimit, properties.subtree.w, dt);
    }
    storeSceneRigidState(next, pos, vel, qpos, qvel);
    for (uint axis = 0; axis < 3; ++axis)
    {
        previousAcceleration[vel + axis] = (next.originVelocity[axis] - initial.originVelocity[axis]) / dt;
        previousAcceleration[vel + 3 + axis] = (next.localSpin[axis] - initial.localSpin[axis]) / dt;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void advance_scene_position(uint3 id : SV_DispatchThreadID)
{
    if (id.x < model[0].state.w)
        advanceSceneBody<false>(id.x, id.y);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void advance_scene_contact_position(uint3 id : SV_DispatchThreadID)
{
    if (id.x < model[0].state.w && contactStepStatus[id.y] == 0)
        advanceSceneBody<false>(id.x, id.y);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void advance_avbd_scene_contact_position(uint3 id : SV_DispatchThreadID)
{
    if (id.x < model[0].state.w && contactStepStatus[id.y] == 0u)
        advanceSceneBody<true>(id.x, id.y);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void advance_velocity(uint3 id : SV_DispatchThreadID)
{
    if (id.x < model[0].state.y)
        advanceVelocity(id.x, id.y);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void advance_position(uint3 id : SV_DispatchThreadID)
{
    if (id.x < model[0].state.w)
        advancePosition(id.x, id.y);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void advance_time(uint3 id : SV_DispatchThreadID)
{
    time[id.y] += timestep[id.y];
}

[shader("compute")]
[numthreads(64, 1, 1)]
void advance_contact_velocity(uint3 id : SV_DispatchThreadID)
{
    if (id.x < model[0].state.y && contactStepStatus[id.y] == 0)
        advanceVelocity(id.x, id.y);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void advance_contact_position(uint3 id : SV_DispatchThreadID)
{
    if (id.x < model[0].state.w && contactStepStatus[id.y] == 0)
        advancePosition(id.x, id.y);
}

bool sceneBodySleeps(uint world, uint body)
{
    return bodyActivity[world * model[0].state.z + body].group != NoIndex;
}

void advanceControlledVelocity<let Contact : bool>(uint3 id)
{
    id = solverDispatchId(id);
    if (id.x >= model[0].state.y || !fixedDispatchWorldEnabled(id.y) || (Contact && contactStepStatus[id.y] != 0))
        return;
    if (sceneBodySleeps(id.y, dofs[id.x].indices.x))
        previousAcceleration[id.y * model[0].state.y + id.x] = 0.0;
    else
        advanceVelocity(id.x, id.y);
}

void advanceActivePosition<let Scene : bool, let SolvedPose : bool>(uint jointIndex, uint world, ModelDimensions size)
{
    const JointModel joint = joints[jointIndex];
    if (sceneBodySleeps(world, joint.indices.w))
    {
        if (Scene)
            for (uint dof = 0; dof < 6; ++dof)
                previousAcceleration[world * size.state.y + joint.indices.z + dof] = 0.0;
        return;
    }
    if (Scene)
        advanceSceneBody<SolvedPose>(jointIndex, world);
    else
        advancePosition(jointIndex, world);
}

void advanceControlledPosition<let Scene : bool, let Contact : bool, let SolvedPose : bool>(uint3 id)
{
    id = solverDispatchId(id);
    const ModelDimensions size = model[0];
    if (id.x < size.state.w && fixedDispatchWorldEnabled(id.y) && (!Contact || contactStepStatus[id.y] == 0u))
        advanceActivePosition<Scene, SolvedPose>(id.x, id.y, size);
}

[shader("compute")]
INX_WORLD_ELEMENT_THREADS
void advance_controlled_velocity(uint3 id : SV_DispatchThreadID)
{
    advanceControlledVelocity<false>(id);
}

[shader("compute")]
INX_WORLD_ELEMENT_THREADS
void advance_controlled_contact_velocity(uint3 id : SV_DispatchThreadID)
{
    advanceControlledVelocity<true>(id);
}

[shader("compute")]
INX_WORLD_ELEMENT_THREADS
void advance_controlled_position(uint3 id : SV_DispatchThreadID)
{
    advanceControlledPosition<false, false, false>(id);
}

[shader("compute")]
INX_WORLD_ELEMENT_THREADS
void advance_controlled_contact_position(uint3 id : SV_DispatchThreadID)
{
    advanceControlledPosition<false, true, false>(id);
}

[shader("compute")]
INX_WORLD_ELEMENT_THREADS
void advance_controlled_scene_position(uint3 id : SV_DispatchThreadID)
{
    advanceControlledPosition<true, false, false>(id);
}

[shader("compute")]
INX_WORLD_ELEMENT_THREADS
void advance_controlled_scene_contact_position(uint3 id : SV_DispatchThreadID)
{
    advanceControlledPosition<true, true, false>(id);
}

[shader("compute")]
INX_WORLD_ELEMENT_THREADS
void advance_controlled_avbd_scene_contact_position(uint3 id : SV_DispatchThreadID)
{
    advanceControlledPosition<true, true, true>(id);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void advance_contact_time(uint3 id : SV_DispatchThreadID)
{
    if (contactStepStatus[id.y] == 0)
        time[id.y] += timestep[id.y];
}

void advanceControlledClock(uint world)
{
    time[world] += timestep[world];
    fixedSteps[world] += 1u;
}

[shader("compute")]
INX_WORLD_SCALAR_THREADS
void advance_controlled_time(uint3 id : SV_DispatchThreadID)
{
    const uint world = solverDispatchId(id).y;
    if (fixedDispatchWorldEnabled(world))
        advanceControlledClock(world);
}

[shader("compute")]
INX_WORLD_SCALAR_THREADS
void advance_contact_controlled_time(uint3 id : SV_DispatchThreadID)
{
    const uint world = solverDispatchId(id).y;
    if (fixedDispatchWorldEnabled(world) && contactStepStatus[world] == 0)
        advanceControlledClock(world);
}
