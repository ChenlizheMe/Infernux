// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

JointPose worldJointFrame(Pose body, JointModel joint)
{
    return {float4(body.position.xyz + rotateVector(joint.anchor.xyz, body.rotation), 0.0),
            float4(rotateVector(joint.axis.xyz, body.rotation), 0.0)};
}

void applyJointCoordinates(inout Pose body, JointModel joint, JointPose frame, float4 coordinates)
{
    const uint type = joint.indices.x;
    if (type == JointSlide)
    {
        body.position.xyz += frame.axis.xyz * (coordinates.x - joint.axis.w);
        return;
    }
    const float4 rotation = type == JointBall ? normalize(coordinates)
                                              : axisAngleQuat(joint.axis.xyz, coordinates.x - joint.axis.w);
    body.rotation = mulQuat(body.rotation, rotation);
    body.position.xyz = frame.anchor.xyz - rotateVector(joint.anchor.xyz, body.rotation);
}
