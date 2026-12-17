// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

struct SceneRigidMotion
{
    float2 damping;       // Linear and angular rates, in inverse seconds.
    float2 velocityLimit; // COM metres/s and radians/s.
};

struct SceneBodyActivity
{
    uint marker; // Quiet seconds for dynamic bodies, next fixed index for edited supports.
    uint group;  // Sleeping island root, or NoIndex when awake.
    uint supports; // Number of touching geometry pairs.
    uint jointEdited;
};

// A single pose seeds an observation but has no elapsed time. Zero invalidates it.
static const uint SceneSleepObservationSeed = 0x80000000u;

struct SceneSleepSpheres
{
    float4 centerOfMass;
    float4 surfaceA;
    float4 surfaceB;
};

[Differentiable]
float3 clampSceneSpeed(float3 velocity, float limit)
{
    const float squared = dot(velocity, velocity);
    return squared > limit * limit ? velocity * (limit * rsqrt(squared)) : velocity;
}

[Differentiable]
float3 projectSceneAxes(float3 value, uint frozenAxes)
{
    return float3((frozenAxes & 1u) != 0u ? 0.0 : value.x,
                  (frozenAxes & 2u) != 0u ? 0.0 : value.y,
                  (frozenAxes & 4u) != 0u ? 0.0 : value.z);
}

[Differentiable]
float3 projectSceneSpin(float3 localSpin, float4 rotation, uint frozenAxes)
{
    if (frozenAxes == 0u)
        return localSpin;
    const float3 worldSpin = projectSceneAxes(rotateVector(localSpin, rotation), frozenAxes);
    return rotateVector(worldSpin, float4(rotation.x, -rotation.yzw));
}

[Differentiable]
float3 centerTransport(float3 spin, float3 offset)
{
    return cross(spin, cross(spin, offset));
}

struct SceneRigidState : IDifferentiable
{
    float3 position;
    float4 orientation; // wxyz
    float3 originVelocity;
    float3 localSpin;
};

// The independent solver moves the body origin and a local rotation vector.
// Express the existing free COM trajectory in those same finite coordinates.
float3 sceneInertialOriginDisplacement(float4 rotation, float3 initialSpin, float3 targetLinear,
                                       float3 targetSpin, float3 center, float dt)
{
    if (all(center == 0.0))
        return targetLinear;
    const float3 offset = rotateVector(center, rotation);
    const float4 next = integrateQuat(rotation, targetSpin, 1.0);
    const float3 angularTravel = cross(rotateVector(targetSpin, rotation), offset) +
        dt * dt * centerTransport(rotateVector(initialSpin, rotation), offset);
    return targetLinear + angularTravel - (rotateVector(center, next) - offset);
}

// Commit the solved origin displacement. World velocity limits and frozen
// axes apply to the COM. qvel stores its equivalent instantaneous origin twist.
SceneRigidState commitSceneDisplacement(SceneRigidState initial, float3 translation, float3 rotationStep,
                                        float3 center, float2 velocityLimit, uint frozenAxes, float dt)
{
    const float4 rotation = initial.orientation;
    const float3 trialSpin = rotationStep / dt;
    const float3 spin = clampSceneSpeed(projectSceneSpin(trialSpin, rotation, frozenAxes >> 3u), velocityLimit.y);
    const float4 next = integrateQuat(rotation, spin, dt);
    const float3 offset = rotateVector(center, rotation);
    const float3 nextOffset = rotateVector(center, next);
    const float3 trialOffset = all(spin == trialSpin) || all(center == 0.0) ? nextOffset :
        rotateVector(center, integrateQuat(rotation, rotationStep, 1.0));
    const float3 trialVelocity = (translation + (trialOffset - offset)) / dt;
    const float3 centerVelocity = clampSceneSpeed(projectSceneAxes(trialVelocity, frozenAxes), velocityLimit.x);
    const float3 originStep = translation + dt * (centerVelocity - trialVelocity) + (trialOffset - nextOffset);
    return {initial.position + originStep, next,
            centerVelocity - cross(rotateVector(spin, next), nextOffset), spin};
}

// Position stabilization preserves the COM velocity and world spin of the solved motion.
void rebaseSceneMotion(inout SceneRigidState state, float4 orientation, float3 center)
{
    const float3 worldSpin = rotateVector(state.localSpin, state.orientation);
    const float3 offsetChange = rotateVector(center, state.orientation) - rotateVector(center, orientation);
    state.originVelocity += cross(worldSpin, offsetChange);
    state.localSpin = rotateVector(worldSpin, float4(orientation.x, -orientation.yzw));
    state.orientation = orientation;
}

// Shared by the standalone and fused Euler advances. Accelerations include
// whatever damping and contact impulses the caller's production solve chose.
[Differentiable]
SceneRigidState integrateSceneRigidBody(SceneRigidState initial, float3 linearAcceleration,
                                        float3 angularAcceleration, no_diff float3 center,
                                        no_diff float2 velocityLimit, uint frozenAxes, no_diff float dt)
{
    const float4 rotation = initial.orientation;
    const float3 offset = rotateVector(center, rotation);
    const float3 originVelocity = initial.originVelocity + dt * linearAcceleration;
    const float3 integratedSpin = initial.localSpin + dt * angularAcceleration;
    const float3 integratedCenter = originVelocity + cross(rotateVector(integratedSpin, rotation), offset) +
        dt * centerTransport(rotateVector(initial.localSpin, rotation), offset);
    const float3 centerVelocity = clampSceneSpeed(projectSceneAxes(integratedCenter, frozenAxes), velocityLimit.x);
    const float3 spin = clampSceneSpeed(projectSceneSpin(integratedSpin, rotation, frozenAxes >> 3u), velocityLimit.y);
    const float4 next = integrateQuat(rotation, spin, dt);
    const float3 nextOffset = rotateVector(center, next);
    const float3 translation = dt * centerVelocity + offset - nextOffset;
    return {initial.position + translation, next,
            centerVelocity - cross(rotateVector(spin, next), nextOffset), spin};
}

SceneRigidState loadSceneRigidState(uint pos, uint vel, RWStructuredBuffer<float> qpos,
                                    RWStructuredBuffer<float> qvel)
{
    return {float3(qpos[pos], qpos[pos + 1], qpos[pos + 2]),
            float4(qpos[pos + 3], qpos[pos + 4], qpos[pos + 5], qpos[pos + 6]),
            float3(qvel[vel], qvel[vel + 1], qvel[vel + 2]),
            float3(qvel[vel + 3], qvel[vel + 4], qvel[vel + 5])};
}

void storeSceneRigidState(SceneRigidState state, uint pos, uint vel, RWStructuredBuffer<float> qpos,
                         RWStructuredBuffer<float> qvel)
{
    [unroll]
    for (uint axis = 0; axis < 3; ++axis)
    {
        qpos[pos + axis] = state.position[axis];
        qvel[vel + axis] = state.originVelocity[axis];
        qvel[vel + 3 + axis] = state.localSpin[axis];
    }
    [unroll]
    for (uint lane = 0; lane < 4; ++lane)
        qpos[pos + 3 + lane] = state.orientation[lane];
}

struct SceneDampingDelta
{
    float3 originAcceleration;
    float3 spinAcceleration;
    float3 force;
    float3 torque;
};

bool sceneDampingDelta(BodyModel body, SceneRigidMotion motion, float4 orientation, float dt,
                       float3 previousOriginVelocity, float3 previousLocalSpin, float3 originAcceleration,
                       float3 spinAcceleration, out SceneDampingDelta delta)
{
    const float3 offset = rotateVector(body.inertialPosition.xyz, orientation);
    const float3 originVelocity = previousOriginVelocity + dt * originAcceleration;
    const float3 spin = previousLocalSpin + dt * spinAcceleration;
    const float3 previousSpin = rotateVector(previousLocalSpin, orientation);
    const float3 linear =
        originVelocity + cross(rotateVector(spin, orientation), offset) + dt * centerTransport(previousSpin, offset);
    const float2 damping = max(float2(0.0), 1.0 - dt * motion.damping);
    const float3 linearDelta = clampSceneSpeed(projectSceneAxes(linear * damping.x, body.subtree.w),
                                               motion.velocityLimit.x) - linear;
    const float3 spinDelta = clampSceneSpeed(projectSceneSpin(spin * damping.y, orientation, body.subtree.w >> 3u),
                                             motion.velocityLimit.y) - spin;
    if (all(linearDelta == 0.0) && all(spinDelta == 0.0))
    {
        delta = {};
        return false;
    }

    delta.originAcceleration = (linearDelta - cross(rotateVector(spinDelta, orientation), offset)) / dt;
    delta.spinAcceleration = spinDelta / dt;
    delta.force = (body.inertiaMass.w / dt) * linearDelta;
    const float4 inertia = body.inertialRotation;
    const float3 principalAccel = rotateVector(delta.spinAcceleration, float4(inertia.x, -inertia.yzw));
    delta.torque = rotateVector(principalAccel * body.inertiaMass.xyz, inertia) +
        rotateVector(cross(offset, delta.force), float4(orientation.x, -orientation.yzw));
    return true;
}
