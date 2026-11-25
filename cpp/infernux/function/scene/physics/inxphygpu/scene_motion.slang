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
    uint supports;
    uint jointEdited;
};

float3 clampSceneSpeed(float3 velocity, float limit)
{
    const float squared = dot(velocity, velocity);
    return squared > limit * limit ? velocity * (limit * rsqrt(squared)) : velocity;
}

float3 projectSceneAxes(float3 value, uint frozenAxes)
{
    return float3((frozenAxes & 1u) != 0u ? 0.0 : value.x,
                  (frozenAxes & 2u) != 0u ? 0.0 : value.y,
                  (frozenAxes & 4u) != 0u ? 0.0 : value.z);
}

float3 projectSceneSpin(float3 localSpin, float4 rotation, uint frozenAxes)
{
    if (frozenAxes == 0u)
        return localSpin;
    const float3 worldSpin = projectSceneAxes(rotateVector(localSpin, rotation), frozenAxes);
    return rotateVector(worldSpin, float4(rotation.x, -rotation.yzw));
}

float3 centerTransport(float3 spin, float3 offset)
{
    return cross(spin, cross(spin, offset));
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
