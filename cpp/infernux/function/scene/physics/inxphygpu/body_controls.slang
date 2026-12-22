// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "model.slang"
#include "joint_kinematics.slang"
#include "fixed_world_selection.slang"
#include "prescribed_motion.slang"
#include "linear_dispatch.slang"
#include "scene_motion.slang"
#include "solver_worlds.slang"

static const uint SetPosition = 0;
static const uint SetRotation = 1;
static const uint SetLinearVelocity = 2;
static const uint SetAngularVelocity = 3;
static const uint AddForce = 4;
static const uint AddTorque = 5;
static const uint AddForceAtPosition = 6;
static const uint MovePosition = 7;
static const uint MoveRotation = 8;
static const uint ResetMotion = 9;
static const uint Sleep = 10;
static const uint Wake = 11;
static const uint ApplyPendingWrench = 12;
static const uint SetGravityFactor = 13;
static const uint SkippedPendingWrench = 1;
static const uint PreserveDrive = 1;
// Shares the snapshot lane used by dynamic sleep time. Negative zero is a
// finite marker distinct from the dynamic timer's nonnegative bit patterns.
static const uint PersistentKinematicVelocity = 0x80000000u;
static const uint HandoffShapeEdited = 1u;
static const uint HandoffMotionTypeChanged = 2u;

struct BodyCommand
{
    uint4 fields; // world, body, operation, force mode or pose flags
    float4 value;
    float4 point;
};

struct SavedMotion
{
    Pose pose;
    float4 linear;
    float4 angular;
    float3 center;
    uint step;
    Pose start;
    float4 centerTravel;
    float4 angularTravel;
    float4 worldForce;
    float4 worldTorque;
};

struct KinematicState
{
    Pose pose;
    PrescribedMotion motion;
};

[[vk::binding(0, 0)]] ConstantBuffer<ModelDimensions> model;
[[vk::binding(1, 0)]] StructuredBuffer<BodyModel> bodies;
[[vk::binding(2, 0)]] StructuredBuffer<JointModel> joints;
[[vk::binding(3, 0)]] StructuredBuffer<uint4> spans; // count/unused/substeps, then world/body/start/count
[[vk::binding(4, 0)]] StructuredBuffer<BodyCommand> commands;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> qpos;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> qvel;
[[vk::binding(7, 0)]] RWStructuredBuffer<Pose> mocap;
[[vk::binding(8, 0)]] RWStructuredBuffer<float> commandedForce;
[[vk::binding(9, 0)]] StructuredBuffer<float> clocks;
[[vk::binding(10, 0)]] StructuredBuffer<uint> status;
[[vk::binding(11, 0)]] RWStructuredBuffer<SavedMotion> saved;
[[vk::binding(12, 0)]] RWStructuredBuffer<PrescribedMotion> prescribed;
[[vk::binding(13, 0)]] StructuredBuffer<uint> branches;
[[vk::binding(14, 0)]] RWStructuredBuffer<uint4> bodyStates;
[[vk::binding(15, 0)]] StructuredBuffer<uint> fixedSteps;
[[vk::binding(16, 0)]] RWStructuredBuffer<Pose> staticPoses;
[[vk::binding(17, 0)]] StructuredBuffer<uint4> previousStates;
[[vk::binding(18, 0)]] RWStructuredBuffer<float> importedClocks;
[[vk::binding(19, 0)]] RWStructuredBuffer<uint> importedSteps;
[[vk::binding(20, 0)]] StructuredBuffer<uint2> previousAddresses;
[[vk::binding(21, 0)]] StructuredBuffer<SceneRigidMotion> sceneMotion;
[[vk::binding(22, 0)]] StructuredBuffer<float> fixedTimeSteps;
[[vk::binding(23, 0)]] RWStructuredBuffer<SceneBodyActivity> bodyActivity;
[[vk::binding(24, 0)]] RWStructuredBuffer<float> pendingWrenches;
[[vk::binding(25, 0)]] StructuredBuffer<float> previousWrenches;
[[vk::binding(26, 0)]] RWStructuredBuffer<Atomic<uint>> fixedSummary;
[[vk::binding(27, 0)]] StructuredBuffer<uint> fixedWindowStarts;
[[vk::binding(28, 0)]] RWStructuredBuffer<float> previousAcceleration;
[[vk::binding(29, 0)]] StructuredBuffer<uint4> impulseRows;
[[vk::binding(30, 0)]] StructuredBuffer<float> deviceImpulses;
[[vk::binding(31, 0)]] RWStructuredBuffer<float> deviceMotion;
[[vk::binding(32, 0)]] StructuredBuffer<uint> kinematicRows; // Substep count, then model body rows.
[[vk::binding(33, 0)]] RWStructuredBuffer<KinematicState> kinematicStart;
[[vk::binding(34, 0)]] RWStructuredBuffer<BodyModel> editableBodies;

uint editableBodyIndex(uint world, uint row)
{
    uint rows, elementBytes;
    editableBodies.GetDimensions(rows, elementBytes);
    const uint count = editableBodies[0].subtree.y;
    return (rows == count ? 0u : world * count) + row;
}

float4 conjugate(float4 rotation)
{
    return float4(rotation.x, -rotation.yzw);
}

float3 load3(RWStructuredBuffer<float> source, uint offset)
{
    return float3(source[offset], source[offset + 1], source[offset + 2]);
}

void store3(RWStructuredBuffer<float> destination, uint offset, float3 value)
{
    destination[offset] = value.x;
    destination[offset + 1] = value.y;
    destination[offset + 2] = value.z;
}

Pose loadOrigin(uint index)
{
    return {float4(load3(qpos, index), 0.0), float4(qpos[index + 3], load3(qpos, index + 4))};
}

void storeOrigin(uint index, Pose pose)
{
    store3(qpos, index, pose.position.xyz);
    qpos[index + 3] = pose.rotation.x;
    store3(qpos, index + 4, pose.rotation.yzw);
}

bool isIndependentFreeBody(BodyModel body)
{
    return body.hierarchy.x == 0u && body.hierarchy.z == 1u &&
           joints[body.hierarchy.y].indices.x == JointFree;
}

uint2 freeAddresses(ModelDimensions size, BodyModel body, uint world)
{
    return world * size.state.xy + joints[body.hierarchy.y].indices.yz;
}

float3 centerOffset(BodyModel body, Pose pose)
{
    return rotateVector(body.inertialPosition.xyz, pose.rotation);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void import_body_states(uint3 id : SV_DispatchThreadID)
{
    const ModelDimensions size = model;
    if (id.x >= size.state.z)
        return;
    const uint route = id.y * (size.state.z + 1u);
    const uint2 destination = previousAddresses[route];
    const uint world = destination.x;
    const uint2 mapping = previousAddresses[route + 1u + id.x];
    const uint address = mapping.x;
    if (id.x == 0)
    {
        if (address == NoIndex)
            return;
        const uint4 header = previousStates[address];
        importedClocks[world] = asfloat(header.x);
        importedSteps[world] = header.z;
        return;
    }
    const BodyModel body = worldBody(bodies, world, id.x);
    const uint activityRow = world * size.state.z + id.x;
    const bool edited = (mapping.y & HandoffShapeEdited) != 0u;
    const bool changedDrive = (mapping.y & HandoffMotionTypeChanged) != 0u;
    uint accepted = destination.y;
    if (body.dofs.y == 0u)
    {
        const uint header = previousAddresses[route + 1u].x;
        if (header != NoIndex)
            accepted = previousStates[header].z;
        // Newly added or edited supports wake only bodies touching them on the next step.
        if (edited)
            bodyActivity[activityRow].marker = accepted + 1u;
        else if (address != NoIndex)
            bodyActivity[activityRow].marker = previousStates[address + 4].w;
    }
    if (address == NoIndex)
        return;
    const Pose pose = {asfloat(previousStates[address]), asfloat(previousStates[address + 1])};
    const float3 linear = projectSceneAxes(asfloat(previousStates[address + 3].xyz), body.subtree.w);
    const float3 spin = projectSceneAxes(asfloat(previousStates[address + 4].xyz), body.subtree.w >> 3u);
    const float3 shift = centerOffset(body, pose);
    if (isIndependentFreeBody(body))
    {
        const uint2 offset = freeAddresses(size, body, world);
        storeOrigin(offset.x, pose);
        store3(qvel, offset.y, linear - cross(spin, shift));
        store3(qvel, offset.y + 3, rotateVector(spin, conjugate(pose.rotation)));
        if (!edited)
        {
            // A topology handoff carries pose and sleep status. Quiet spheres
            // belong to the old body layout, so restart their observation interval.
            bodyActivity[activityRow] = {0u, asfloat(previousStates[address + 2].w) != 0.0 ? id.x : NoIndex,
                                         previousStates[address + 4].w, 0u};
        }
    }
    else if (body.hierarchy.w != NoIndex)
    {
        const uint row = world * size.layout.y + body.hierarchy.w;
        mocap[row] = pose;
        const uint motionRow = world * prescribedStride(size, bodies[0]) + body.hierarchy.w;
        const float mode = changedDrive ? float(any(linear != 0.0) || any(spin != 0.0)) :
                                          float(previousStates[address + 3].w == PersistentKinematicVelocity);
        prescribed[motionRow] = {float4(linear, mode), float4(spin, 0.0),
                                 pose.position.xyz + shift, accepted};
    }
    else if (body.dofs.z != 0)
    {
        staticPoses[world * bodies[0].dofs.w + body.dofs.z - 1] = pose;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void import_pending_wrenches(uint3 id : SV_DispatchThreadID)
{
    const uint width = model.state.z;
    if (id.x == 0 || id.x >= width || bodies[id.x].dofs.y == 0)
        return;
    const uint route = id.y * (width + 1u);
    const uint row = previousAddresses[route].x * width + id.x;
    const uint2 mapping = previousAddresses[route + 1u + id.x];
    const uint address = mapping.x;
    if (address == NoIndex || (mapping.y & HandoffMotionTypeChanged) != 0u)
        return;
    const uint source = (address / 5) * 6;
    store3(pendingWrenches, row * 6, float3(previousWrenches[source], previousWrenches[source + 1],
                                             previousWrenches[source + 2]));
    store3(pendingWrenches, row * 6 + 3, float3(previousWrenches[source + 3], previousWrenches[source + 4],
                                                 previousWrenches[source + 5]));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gather_device_body_motion(uint3 id : SV_DispatchThreadID)
{
    const uint index = linearWorkIndex<64>(id);
    uint count, stride;
    impulseRows.GetDimensions(count, stride);
    if (index >= count)
        return;

    const uint4 row = impulseRows[index];
    const ModelDimensions size = model;
    const BodyModel body = worldBody(bodies, row.x, row.y);
    const uint activityRow = row.x * size.state.z + row.y;
    SceneBodyActivity activity = bodyActivity[activityRow];
    if (activity.group != NoIndex)
    {
        activity.group = NoIndex;
        activity.marker = 0;
        bodyActivity[activityRow] = activity;
    }
    const uint2 offset = freeAddresses(size, body, row.x);
    const Pose pose = loadOrigin(offset.x);
    const float3 center = centerOffset(body, pose);
    const float3 angular = rotateVector(load3(qvel, offset.y + 3), pose.rotation);
    const float3 linear = load3(qvel, offset.y) + cross(angular, center);
    const uint first = row.w;
    store3(deviceMotion, first, pose.position.xyz + center);
    deviceMotion[first + 3] = 0.0;
    store3(deviceMotion, first + 4, pose.rotation.yzw);
    deviceMotion[first + 7] = pose.rotation.x;
    store3(deviceMotion, first + 8, linear);
    deviceMotion[first + 11] = 0.0;
    store3(deviceMotion, first + 12, angular);
    deviceMotion[first + 15] = 0.0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void apply_device_body_impulses(uint3 id : SV_DispatchThreadID)
{
    const uint index = linearWorkIndex<64>(id);
    uint count, stride;
    impulseRows.GetDimensions(count, stride);
    if (index >= count)
        return;

    const uint4 row = impulseRows[index];
    const ModelDimensions size = model;
    const BodyModel body = worldBody(bodies, row.x, row.y);
    const uint2 offset = freeAddresses(size, body, row.x);
    const Pose pose = loadOrigin(offset.x);
    const float4 axes = mulQuat(pose.rotation, body.inertialRotation);
    const float3 impulse = float3(deviceImpulses[row.z], deviceImpulses[row.z + 1], deviceImpulses[row.z + 2]);
    const float3 spinImpulse = float3(deviceImpulses[row.z + 3], deviceImpulses[row.z + 4], deviceImpulses[row.z + 5]);
    const float3 linear = projectSceneAxes(impulse, body.subtree.w) / body.inertiaMass.w;
    const float3 angular =
        projectSceneAxes(rotateVector(rotateVector(spinImpulse, conjugate(axes)) / body.inertiaMass.xyz, axes),
                         body.subtree.w >> 3u);
    if (all(linear == 0.0) && all(angular == 0.0))
        return;

    store3(qvel, offset.y, load3(qvel, offset.y) + linear - cross(angular, centerOffset(body, pose)));
    store3(qvel, offset.y + 3, load3(qvel, offset.y + 3) + rotateVector(angular, conjugate(pose.rotation)));
    const uint activityRow = row.x * size.state.z + row.y;
    SceneBodyActivity activity = bodyActivity[activityRow];
    activity.group = NoIndex;
    activity.marker = 0;
    bodyActivity[activityRow] = activity;
}

void applyDynamic<let Integrate : bool, let SceneLimits : bool>(uint index, uint4 span, ModelDimensions size,
                                                               uint bodyIdx, BodyModel body)
{
    const uint activityRow = span.x * size.state.z + span.y;
    const uint wrenchRow = activityRow * 6;
    float3 force = load3(pendingWrenches, wrenchRow);
    float3 torque = load3(pendingWrenches, wrenchRow + 3);
    if (Integrate && span.w == 1 && commands[span.z].fields.z == ApplyPendingWrench &&
        all(force == 0.0) && all(torque == 0.0))
    {
        // Dynamic commands use this saved lane only to mark a skipped candidate.
        saved[index].step = SkippedPendingWrench;
        return;
    }
    const uint2 offset = freeAddresses(size, body, span.x);
    Pose pose = loadOrigin(offset.x);
    const float3 originSpeed = load3(qvel, offset.y);
    const float3 localSpin = load3(qvel, offset.y + 3);
    const Pose undo = pose;
    const float undoGravityComp = body.subtreeMass.y;
    float gravityComp = undoGravityComp;
    float3 shift = centerOffset(body, pose);
    float3 spin = rotateVector(localSpin, pose.rotation);
    float3 speed = originSpeed + cross(spin, shift);
    SceneBodyActivity activity = bodyActivity[activityRow];
    uint sleep = activity.group;
    for (uint i = span.z; i < span.z + span.w; ++i)
    {
        const BodyCommand command = commands[i];
        const uint operation = command.fields.z;
        if (operation == Sleep)
        {
            speed = spin = force = torque = float3(0.0);
            sleep = span.y;
        }
        else if (operation == Wake)
        {
            sleep = NoIndex;
            activity.marker = 0;
        }
        else if (operation == SetGravityFactor)
        {
            const float targetComp = 1.0 - command.value.x;
            if (targetComp != gravityComp)
            {
                gravityComp = targetComp;
                if (command.value.x != 0.0)
                {
                    sleep = NoIndex;
                    activity.marker = 0;
                }
            }
        }
        else if (operation == SetPosition)
        {
            if (any(pose.position.xyz != command.value.xyz))
            {
                sleep = NoIndex;
                activity.marker = 0;
            }
            pose.position.xyz = command.value.xyz;
        }
        else if (operation == SetRotation)
        {
            const float4 target = normalize(command.value);
            if (!all(pose.rotation == target) && !all(pose.rotation == -target))
            {
                sleep = NoIndex;
                activity.marker = 0;
            }
            pose.rotation = target;
            shift = centerOffset(body, pose);
        }
        else if (operation == SetLinearVelocity)
        {
            speed = command.value.xyz;
        }
        else if (operation == SetAngularVelocity)
        {
            spin = command.value.xyz;
        }
        else if (operation == ResetMotion)
        {
            spin = speed = force = torque = float3(0.0);
            sleep = NoIndex;
            activity.marker = 0;
        }
        else if (operation != ApplyPendingWrench)
        {
            const uint mode = command.fields.w;
            const bool massIndependent = (mode & 1u) != 0;
            const bool continuous = mode < 2u;
            const float4 axes = mulQuat(pose.rotation, body.inertialRotation);
            const float4 inverseAxes = conjugate(axes);
            float3 linear = float3(0.0);
            float3 angular = float3(0.0);
            if (operation == AddTorque)
            {
                angular = command.value.xyz;
                if (massIndependent)
                    angular = rotateVector(body.inertiaMass.xyz * rotateVector(angular, inverseAxes), axes);
            }
            else
            {
                linear = command.value.xyz * (massIndependent ? body.inertiaMass.w : 1.0);
                if (operation == AddForceAtPosition)
                    angular = cross(command.point.xyz - pose.position.xyz - shift, linear);
            }
            linear = projectSceneAxes(linear, body.subtree.w);
            angular = projectSceneAxes(angular, body.subtree.w >> 3u);
            if (continuous)
            {
                force += linear;
                torque += angular;
            }
            else
            {
                speed += linear / body.inertiaMass.w;
                spin += rotateVector(rotateVector(angular, inverseAxes) / body.inertiaMass.xyz, axes);
            }
        }
        speed = projectSceneAxes(speed, body.subtree.w);
        spin = projectSceneAxes(spin, body.subtree.w >> 3u);
        if (SceneLimits)
        {
            const float2 limits = sceneMotion[span.y].velocityLimit;
            speed = clampSceneSpeed(speed, limits.x);
            spin = clampSceneSpeed(spin, limits.y);
        }
        if (any(speed != 0.0) || any(spin != 0.0) || any(force != 0.0) || any(torque != 0.0))
            sleep = NoIndex;
    }
    if (gravityComp != undoGravityComp)
        editableBodies[bodyIdx].subtreeMass.y = gravityComp;
    if (activity.group != sleep || any(speed != 0.0) || any(spin != 0.0) ||
        any(force != 0.0) || any(torque != 0.0))
        activity.marker = 0;
    activity.group = sleep;
    bodyActivity[activityRow] = activity;
    const float4 inverse = conjugate(pose.rotation);
    storeOrigin(offset.x, pose);
    store3(qvel, offset.y, speed - cross(spin, shift));
    store3(qvel, offset.y + 3, rotateVector(spin, inverse));
    if (!Integrate)
    {
        store3(pendingWrenches, wrenchRow, force);
        store3(pendingWrenches, wrenchRow + 3, torque);
        return;
    }
    saved[index] = {undo, float4(originSpeed, 0.0), float4(localSpin, 0.0), float3(0.0), 0u,
                    undo, float4(0.0), float4(0.0),
                    float4(force, undoGravityComp), float4(torque, 0.0)};
    if (spans[0].z == 1u)
    {
        store3(commandedForce, offset.y, force);
        store3(commandedForce, offset.y + 3, rotateVector(torque + cross(shift, force), inverse));
    }
}

Pose loadPrescribedPose(uint world, BodyModel body, BodyModel worldRoot, ModelDimensions size)
{
    if (body.dofs.z != 0)
        return staticPoses[world * worldRoot.dofs.w + body.dofs.z - 1];
    return mocap[world * size.layout.y + body.hierarchy.w];
}

void storePrescribedPose(uint world, BodyModel body, BodyModel worldRoot, ModelDimensions size, Pose pose)
{
    if (body.dofs.z != 0)
        staticPoses[world * worldRoot.dofs.w + body.dofs.z - 1] = pose;
    else
        mocap[world * size.layout.y + body.hierarchy.w] = pose;
}

uint prescribedAddress(uint world, BodyModel body, BodyModel worldRoot, ModelDimensions size)
{
    return world * prescribedStride(size, worldRoot) + prescribedRow(body, size.layout.y);
}

KinematicState prescribedStep(BodyModel body, Pose start, float3 travel, float3 path,
                              float fraction, float timestep, float velocityMode, uint step)
{
    const float3 center = start.position.xyz + centerOffset(body, start) + travel * fraction;
    const float4 rotation = integrateQuat(start.rotation, path, fraction);
    Pose pose = {float4(0.0), rotation};
    pose.position.xyz = center - centerOffset(body, pose);
    const float3 spin = rotateVector(path, start.rotation) / timestep;
    const PrescribedMotion motion = {float4(travel / timestep, velocityMode), float4(spin, 0.0), center, step};
    return {pose, motion};
}

void writeCommandedPose(uint world, BodyModel body, BodyModel worldRoot, ModelDimensions size, Pose start,
                        float3 travel, float3 path, float fraction, float timestep, float velocityMode)
{
    KinematicState value = prescribedStep(body, start, travel, path, fraction, timestep, velocityMode,
                                         fixedSteps[world] + 1u);
    value.motion.angular.w = 1.0;
    storePrescribedPose(world, body, worldRoot, size, value.pose);
    prescribed[prescribedAddress(world, body, worldRoot, size)] = value.motion;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void checkpoint_kinematic_state(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    const ModelDimensions size = model;
    if (id.y == NoIndex || id.x >= size.layout.y)
        return;
    const uint row = id.y * size.layout.y + id.x;
    const uint address = id.y * prescribedStride(size, bodies[0]) + id.x;
    PrescribedMotion motion = prescribed[address];
    kinematicStart[row] = {mocap[row], motion};
    if (motion.angular.w != 0.0 && fixedWorldEnabled(id.y))
    {
        motion.angular.w = 0.0;
        prescribed[address] = motion;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void advance_kinematic_velocity(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    const ModelDimensions size = model;
    if (id.y == NoIndex || id.x >= size.layout.y || !fixedWorldEnabled(id.y))
        return;
    const uint row = id.y * size.layout.y + id.x;
    const uint address = id.y * prescribedStride(size, bodies[0]) + id.x;
    const KinematicState start = kinematicStart[row];
    if (start.motion.linear.w == 0.0 || prescribed[address].angular.w != 0.0)
        return;

    const uint substeps = kinematicRows[0];
    uint substep = 1u;
    if (substeps > 1u)
    {
        uint count, stride;
        fixedSteps.GetDimensions(count, stride);
        substep += fixedSteps[count - 1u];
    }
    const float dt = fixedTimeSteps[id.y];
    const float3 travel = start.motion.linear.xyz * dt;
    const float3 path = rotateVector(start.motion.angular.xyz, conjugate(start.pose.rotation)) * dt;
    const KinematicState value = prescribedStep(bodies[kinematicRows[id.x + 1u]], start.pose, travel, path,
                                               float(substep) / float(substeps), dt, start.motion.linear.w,
                                               fixedSteps[id.y] + 1u);
    mocap[row] = value.pose;
    prescribed[address] = value.motion;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void restore_rejected_kinematic_state(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    const ModelDimensions size = model;
    if (id.y == NoIndex || id.x >= size.layout.y || status[id.y] == 0u)
        return;
    const uint row = id.y * size.layout.y + id.x;
    mocap[row] = kinematicStart[row].pose;
    prescribed[id.y * prescribedStride(size, bodies[0]) + id.x] = kinematicStart[row].motion;
}

void applyPrescribed<let Integrate : bool, let SceneLimits : bool>(uint index, uint4 span, ModelDimensions size,
                                                                   BodyModel body, BodyModel worldRoot)
{
    const uint row = prescribedAddress(span.x, body, worldRoot, size);
    Pose origin = loadPrescribedPose(span.x, body, worldRoot, size);
    Pose target = origin;
    const Pose undo = origin;
    bool moving = false;
    float2 timing = float2(0.0);
    const PrescribedMotion previous = prescribed[row];
    bool velocityMode = previous.linear.w != 0.0;
    const bool hasMotion = velocityMode || previous.step == fixedSteps[span.x];
    float3 linear = hasMotion ? previous.linear.xyz : float3(0.0);
    float3 angular = hasMotion ? previous.angular.xyz : float3(0.0);
    for (uint i = span.z; i < span.z + span.w; ++i)
    {
        const BodyCommand command = commands[i];
        switch (command.fields.z)
        {
        case MovePosition:
            if (!moving)
                target = origin;
            target.position.xyz = command.value.xyz;
            timing = command.point.xy;
            moving = true;
            break;
        case MoveRotation:
            if (!moving)
                target = origin;
            target.rotation = normalize(command.value);
            timing = command.point.xy;
            moving = true;
            break;
        case SetPosition:
            origin.position.xyz = command.value.xyz;
            if ((command.fields.w & PreserveDrive) == 0)
            {
                moving = false;
                if (!velocityMode)
                    linear = angular = float3(0.0);
            }
            break;
        case SetRotation:
            origin.rotation = normalize(command.value);
            if ((command.fields.w & PreserveDrive) == 0)
            {
                moving = false;
                if (!velocityMode)
                    linear = angular = float3(0.0);
            }
            break;
        case SetLinearVelocity:
            linear = projectSceneAxes(command.value.xyz, body.subtree.w);
            if (SceneLimits)
                linear = clampSceneSpeed(linear, sceneMotion[span.y].velocityLimit.x);
            velocityMode = true;
            moving = false;
            break;
        case SetAngularVelocity:
            angular = projectSceneAxes(command.value.xyz, body.subtree.w >> 3u);
            if (SceneLimits)
                angular = clampSceneSpeed(angular, sceneMotion[span.y].velocityLimit.y);
            velocityMode = true;
            moving = false;
            break;
        case Sleep:
        case ResetMotion:
            linear = angular = float3(0.0);
            velocityMode = false;
            moving = false;
            break;
        }
    }
    if (any(origin.position.xyz != undo.position.xyz) ||
        (!all(origin.rotation == undo.rotation) && !all(origin.rotation == -undo.rotation)))
        bodyActivity[span.x * size.state.z + span.y].marker = fixedSteps[span.x] + 1u;
    if (!Integrate)
    {
        storePrescribedPose(span.x, body, worldRoot, size, origin);
        prescribed[row] = {float4(linear, float(velocityMode)), float4(angular, 0.0),
                           origin.position.xyz + centerOffset(body, origin), fixedSteps[span.x]};
        return;
    }
    const float timestep = fixedTimeSteps[span.x];
    float3 travel = float3(0.0);
    float3 path = float3(0.0);
    if (moving)
    {
        velocityMode = false;
        const float3 delta = target.position.xyz - origin.position.xyz;
        const float distance = length(delta);
        const float limit = timing.x * timing.y;
        if (timing.y > 0.0 && distance > limit)
        {
            origin.position.xyz = target.position.xyz - delta * (limit / distance);
            origin.rotation = target.rotation;
        }
        const float3 startCenter = origin.position.xyz + centerOffset(body, origin);
        const float3 endCenter = target.position.xyz + centerOffset(body, target);
        const float fraction = timestep / timing.x;
        travel = projectSceneAxes(endCenter - startCenter, body.subtree.w) * fraction;
        path = projectSceneSpin(rotationVector(mulQuat(conjugate(origin.rotation), target.rotation)), origin.rotation,
                                body.subtree.w >> 3u) * fraction;
    }
    else if (velocityMode)
    {
        travel = linear * timestep;
        path = rotateVector(angular, conjugate(origin.rotation)) * timestep;
    }
    saved[index] = {undo, previous.linear, previous.angular, previous.center, previous.step, origin,
                    float4(travel, float(velocityMode)), float4(path, 0.0),
                    float4(0.0), float4(0.0)};
    if (spans[0].z > 1u)
    {
        storePrescribedPose(span.x, body, worldRoot, size, origin);
        return;
    }
    writeCommandedPose(span.x, body, worldRoot, size, origin, travel, path, 1.0, timestep, float(velocityMode));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void advance_commanded_substep(uint3 id : SV_DispatchThreadID)
{
    const uint index = linearWorkIndex<64>(id);
    if (index >= spans[0].x)
        return;
    const uint4 span = spans[index + 1];
    const BodyModel body = worldBody(bodies, span.x, span.y);
    const SavedMotion motion = saved[index];
    if (isIndependentFreeBody(body))
    {
        if (motion.step == SkippedPendingWrench)
            return;
        const uint2 address = freeAddresses(model, body, span.x);
        const Pose pose = loadOrigin(address.x);
        const float3 force = motion.worldForce.xyz;
        const float3 torque = motion.worldTorque.xyz + cross(centerOffset(body, pose), force);
        store3(commandedForce, address.y, force);
        store3(commandedForce, address.y + 3, rotateVector(torque, conjugate(pose.rotation)));
        return;
    }

    if (prescribedRow(body, model.layout.y) == NoIndex)
        return;
    uint count, stride;
    fixedSteps.GetDimensions(count, stride);
    const uint next = fixedSteps[count - 1u] + 1u;
    const uint4 control = spans[0];
    const float alpha = float(next) / float(control.z);
    const float dt = fixedTimeSteps[span.x];
    writeCommandedPose(span.x, body, bodies[0], model, motion.start, motion.centerTravel.xyz, motion.angularTravel.xyz,
                       alpha, dt, motion.centerTravel.w);
}

void applyBodyCommands<let Integrate : bool, let SceneLimits : bool>(uint index)
{
    if (index >= spans[0].x)
        return;
    const uint4 span = spans[index + 1];
    const uint bodyIdx = editableBodyIndex(span.x, span.y);
    const BodyModel body = editableBodies[bodyIdx];
    const BodyModel worldRoot = editableBodies[0];
    if (isIndependentFreeBody(body))
        applyDynamic<Integrate, SceneLimits>(index, span, model, bodyIdx, body);
    else if (prescribedRow(body, model.layout.y) != NoIndex)
        applyPrescribed<Integrate, SceneLimits>(index, span, model, body, worldRoot);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void apply_body_commands(uint3 id : SV_DispatchThreadID)
{
    applyBodyCommands<true, false>(linearWorkIndex<64>(id));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void edit_body_state(uint3 id : SV_DispatchThreadID)
{
    applyBodyCommands<false, false>(linearWorkIndex<64>(id));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void apply_scene_body_commands(uint3 id : SV_DispatchThreadID)
{
    applyBodyCommands<true, true>(linearWorkIndex<64>(id));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void edit_scene_body_state(uint3 id : SV_DispatchThreadID)
{
    applyBodyCommands<false, true>(linearWorkIndex<64>(id));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void clear_reset_warmstart(uint3 id : SV_DispatchThreadID)
{
    const uint index = linearWorkIndex<64>(id);
    if (index >= spans[0].x)
        return;
    const uint4 span = spans[index + 1];
    const uint2 dofs = bodies[span.y].dofs.xy;
    for (uint i = span.z; i < span.z + span.w; ++i)
    {
        if (commands[i].fields.z == ResetMotion)
        {
            const uint first = span.x * model.state.y + dofs.x;
            for (uint dof = 0; dof < dofs.y; ++dof)
                previousAcceleration[first + dof] = 0.0;
            return;
        }
    }
}

void finishCommands<let HasStatus : bool>(uint index)
{
    if (index >= spans[0].x)
        return;
    const uint4 span = spans[index + 1];
    const ModelDimensions size = model;
    const uint bodyIdx = editableBodyIndex(span.x, span.y);
    const BodyModel body = editableBodies[bodyIdx];
    const BodyModel worldRoot = editableBodies[0];
    const bool rejected = HasStatus && status[span.x] != 0;
    if (isIndependentFreeBody(body))
    {
        if (saved[index].step == SkippedPendingWrench)
            return;
        const uint2 address = freeAddresses(size, body, span.x);
        store3(commandedForce, address.y, float3(0.0));
        store3(commandedForce, address.y + 3, float3(0.0));
        if (rejected)
        {
            const SavedMotion undo = saved[index];
            storeOrigin(address.x, undo.pose);
            store3(qvel, address.y, undo.linear.xyz);
            store3(qvel, address.y + 3, undo.angular.xyz);
            editableBodies[bodyIdx].subtreeMass.y = undo.worldForce.w;
        }
        else
        {
            const uint wrenchRow = (span.x * size.state.z + span.y) * 6;
            store3(pendingWrenches, wrenchRow, float3(0.0));
            store3(pendingWrenches, wrenchRow + 3, float3(0.0));
        }
    }
    else if (rejected && body.dofs.z != 0)
    {
        const SavedMotion undo = saved[index];
        const uint address = prescribedAddress(span.x, body, worldRoot, size);
        staticPoses[span.x * worldRoot.dofs.w + body.dofs.z - 1u] = undo.pose;
        prescribed[address] = {undo.linear, undo.angular, undo.center, undo.step};
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void finish_body_commands(uint3 id : SV_DispatchThreadID)
{
    finishCommands<false>(linearWorkIndex<64>(id));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void finish_contact_body_commands(uint3 id : SV_DispatchThreadID)
{
    finishCommands<true>(linearWorkIndex<64>(id));
}

float advancePublishedBody(ModelDimensions size, uint world, BodyModel body, inout Pose pose,
                           inout float3 originVelocity, inout float3 spin)
{
    if (isIndependentFreeBody(body))
    {
        const uint2 address = freeAddresses(size, body, world);
        pose = loadOrigin(address.x);
        pose.rotation = normalize(pose.rotation);
        originVelocity = load3(qvel, address.y);
        spin = rotateVector(load3(qvel, address.y + 3u), pose.rotation);
        return 0.0;
    }

    const bool prescribedBody = body.dofs.z != 0u || body.hierarchy.w != NoIndex;
    Pose local = {body.position, body.rotation};
    if (prescribedBody)
        local = loadPrescribedPose(world, body, bodies[0], size);
    if (body.hierarchy.x == 0u)
        pose = local;
    else
    {
        const float3 displacement = rotateVector(local.position.xyz, pose.rotation);
        pose.position.xyz += displacement;
        originVelocity += cross(spin, displacement);
        pose.rotation = mulQuat(pose.rotation, local.rotation);
    }

    float velocityMode = 0.0;
    if (prescribedBody)
    {
        const PrescribedMotion motion = prescribed[prescribedAddress(world, body, bodies[0], size)];
        if (motion.step == fixedSteps[world])
        {
            spin = motion.angular.xyz;
            originVelocity = motion.linear.xyz - cross(spin, centerOffset(body, pose));
        }
        velocityMode = motion.linear.w;
    }
    for (uint localJoint = 0u; localJoint < body.hierarchy.z; ++localJoint)
    {
        const JointModel joint = joints[body.hierarchy.y + localJoint];
        const uint q = world * size.state.x + joint.indices.y;
        const uint v = world * size.state.y + joint.indices.z;
        const uint type = joint.indices.x;
        const float4 coords = type == JointBall ? float4(qpos[q], load3(qpos, q + 1u))
                                                : float4(qpos[q], 0.0, 0.0, 0.0);
        const JointPose frame = worldJointFrame(pose, joint);
        const float3 oldArm = rotateVector(joint.anchor.xyz, pose.rotation);
        applyJointCoordinates(pose, joint, frame, coords);
        if (type == JointSlide)
        {
            const float3 offset = frame.axis.xyz * (coords.x - joint.axis.w);
            originVelocity += cross(spin, offset) + frame.axis.xyz * qvel[v];
        }
        else
        {
            const float3 anchorVelocity = originVelocity + cross(spin, oldArm);
            spin += type == JointBall ? rotateVector(load3(qvel, v), pose.rotation) : frame.axis.xyz * qvel[v];
            originVelocity = anchorVelocity - cross(spin, rotateVector(joint.anchor.xyz, pose.rotation));
        }
    }
    pose.rotation = normalize(pose.rotation);
    return velocityMode;
}

void writePublishedBody<let HasStatus : bool>(ModelDimensions size, uint world, uint bodyIndex, BodyModel body,
                                              Pose pose, float3 originVelocity, float3 spin, float velocityMode)
{
    const uint row = world * size.state.z + bodyIndex;
    const float3 offset = centerOffset(body, pose);
    const float3 speed = originVelocity + cross(spin, offset);
    const uint base = 5 * row;
    bodyStates[base] = asuint(pose.position);
    bodyStates[base + 1] = asuint(pose.rotation);
    const SceneBodyActivity activity = bodyActivity[row];
    const bool dynamic = body.dofs.y != 0;
    const bool sleeping = dynamic && activity.group != NoIndex;
    if (HasStatus && ((dynamic && !sleeping) || velocityMode != 0.0 || any(speed != 0.0) || any(spin != 0.0)))
        fixedSummary[1].or(1u);
    bodyStates[base + 2] = asuint(float4(pose.position.xyz + offset, sleeping ? 1.0 : 0.0));
    const uint motionState = dynamic ? (activity.marker & ~SceneSleepObservationSeed)
                                     : (velocityMode != 0.0 ? PersistentKinematicVelocity : 0u);
    bodyStates[base + 3] = uint4(asuint(speed), motionState);
    bodyStates[base + 4] = uint4(asuint(spin), dynamic ? activity.supports : activity.marker);
}

void publishBodies<let HasStatus : bool>(uint3 id)
{
    const ModelDimensions size = model;
    if (id.x >= size.state.z)
        return;
    const BodyModel body = worldBody(bodies, id.y, id.x);
    Pose pose = {float4(0.0), float4(1.0, 0.0, 0.0, 0.0)};
    float3 originVelocity = float3(0.0);
    float3 spin = float3(0.0);
    if (id.x == 0)
    {
        writePublishedBody<HasStatus>(size, id.y, 0u, body, pose, originVelocity, spin, 0.0);
        uint count, stride;
        clocks.GetDimensions(count, stride);
        const uint value = HasStatus ? status[id.y] : 0u;
        const uint accepted = fixedSteps[id.y];
        const uint completed = HasStatus ? accepted - fixedWindowStarts[id.y] : 0u;
        bodyStates[5 * count * size.state.z + id.y] = uint4(asuint(clocks[id.y]), value, accepted, completed);
        if (HasStatus && value != 0)
        {
            fixedSummary[0].or(value);
            // A single world can report its accepted prefix in the same receipt.
            if (count == 1u)
                fixedSummary[2].exchange(completed);
        }
        return;
    }
    if (body.subtree.y != 1u)
        return;
    if (body.hierarchy.x == 0u)
    {
        const float mode = advancePublishedBody(size, id.y, body, pose, originVelocity, spin);
        writePublishedBody<HasStatus>(size, id.y, id.x, body, pose, originVelocity, spin, mode);
        return;
    }

    // Re-evaluate the cooked branch with the accepted coordinates after integration or rollback.
    // A shared ancestor has one output owner, while each leaf carries its own parent motion.
    const uint branch = body.subtree.z;
    for (uint index = branches[branch]; index < branches[branch + 1u]; ++index)
    {
        const uint row = branches[size.layout.z + 1u + index];
        const BodyModel link = worldBody(bodies, id.y, row);
        const float mode = advancePublishedBody(size, id.y, link, pose, originVelocity, spin);
        if (link.subtree.z == branch)
            writePublishedBody<HasStatus>(size, id.y, row, link, pose, originVelocity, spin, mode);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void publish_body_states(uint3 id : SV_DispatchThreadID)
{
    publishBodies<false>(id);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void publish_contact_body_states(uint3 id : SV_DispatchThreadID)
{
    publishBodies<true>(id);
}
