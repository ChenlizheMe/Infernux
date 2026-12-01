// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Include after convex_sweep.slang. A trajectory rotates around its local
// pivot while its world pivot moves linearly. For a free body the pivot is
// its COM. For a pinned hinge the pivot is its anchor and linear is zero.
struct CcdAngularTrajectory
{
    float3 center;
    float4 rotation;
    float3 linear;
    float3 angular;
    float3 localPivot;
    float angularRadius;
};

CartesianFrame ccdAngularFrame(CcdAngularTrajectory trajectory, GeomModel geometry, float time)
{
    const float4 inverse = float4(trajectory.rotation.x, -trajectory.rotation.yzw);
    const float3 localSpin = rotateVector(trajectory.angular, inverse);
    const float4 rotation = integrateQuat(trajectory.rotation, localSpin, time);
    const float3 position = trajectory.center + trajectory.linear * time +
                            rotateVector(geometry.position.xyz - trajectory.localPivot, rotation);
    return cartesianFrame(position, mulQuat(rotation, geometry.rotation));
}

float3 ccdAngularPointVelocity(CcdAngularTrajectory trajectory, float3 pivot, float3 point)
{
    return trajectory.linear + cross(trajectory.angular, point - pivot);
}

// The minimum signed support separation from linearized point trajectories,
// less a bound on acceleration, is concave in the sample time. Its endpoints
// certify the whole interval in the chosen co-rotating frame.
float ccdAngularGapBound(ConvexGeometry first, ConvexGeometry second,
                         CcdAngularTrajectory motionA, CcdAngularTrajectory motionB,
                         float3 pivotA, float3 pivotB, float3 linearDifference, float3 frameSpin,
                         float3 outward, float time, StructuredBuffer<uint4> geometryWords)
{
    const float3 angularA = motionA.angularRadius > 0.0 ? motionA.angular - frameSpin : float3(0.0);
    const float3 angularB = motionB.angularRadius > 0.0 ? motionB.angular - frameSpin : float3(0.0);
    const float3 axisA = outward + time * cross(outward, angularA);
    const float3 axisB = outward + time * cross(outward, angularB);
    const float3 a = convexSupport(first, -normalize(axisA), geometryWords).point;
    const float3 b = convexSupport(second, normalize(axisB), geometryWords).point;
    const float3 difference = pivotA - pivotB;
    const float frameSpeed = length(frameSpin), translationSpeed = length(linearDifference);
    const float speedA = length(motionA.angular) + frameSpeed;
    const float speedB = length(motionB.angular) + frameSpeed;
    // In world space the support plane only sees acceleration along its normal.
    const float projectedSpeedA = frameSpeed == 0.0 ? length(cross(outward, angularA)) : speedA;
    const float projectedSpeedB = frameSpeed == 0.0 ? length(cross(outward, angularB)) : speedB;
    const float accelA = any(angularA != 0.0) ? projectedSpeedA * speedA * motionA.angularRadius : 0.0;
    const float accelB = any(angularB != 0.0) ? projectedSpeedB * speedB * motionB.angularRadius : 0.0;
    const float accelPivots = 2.0 * frameSpeed * translationSpeed +
                              frameSpeed * frameSpeed * (length(difference) + translationSpeed * time);
    const float3 drift = linearDifference - cross(frameSpin, difference);
    return dot(outward, difference + drift * time) + dot(axisA, a - pivotA) - dot(axisB, b - pivotB) -
           0.5 * (accelA + accelB + accelPivots) * time * time;
}

// The world witness and outward normal follow castSweptShape's convention.
// normalDistance.w measures seconds. A nonzero point.w reports an unresolved
// sweep and preserves the caller's step rejection/rollback behavior.
void castCcdAngularPair(CcdAngularTrajectory first, GeomModel firstGeometry, CollisionShape firstShape,
                        CcdAngularTrajectory second, GeomModel secondGeometry, CollisionShape secondShape,
                        float duration, bool initialInterval, uint4 identity, StructuredBuffer<uint4> geometryWords,
                        inout ShapeCastHit best)
{
    if (best.point.w != 0.0)
        return;

    const float limit = min(duration, best.normalDistance.w);
    const float3 linearDifference = first.linear - second.linear;
    const float speedA = length(first.angular), speedB = length(second.angular);
    const float angularBound = speedA * first.angularRadius + speedB * second.angularRadius;
    const bool commonRotation = all(first.angular == second.angular) &&
                                all(cross(first.angular, first.center - second.center) == 0.0);
    if (limit < 0.0 || ((angularBound == 0.0 || commonRotation) && all(linearDifference == 0.0)))
        return;

    float time = 0.0;
    float3 previousOutward = float3(0.0);
    bool separatedBeforeContact = false;
    const float distanceTolerance = CastContactTolerance * 0.1;
    for (uint step = 0u; step < 64u; ++step)
    {
        CartesianFrame frameA = ccdAngularFrame(first, firstGeometry, time);
        CartesianFrame frameB = ccdAngularFrame(second, secondGeometry, time);
        const float3 origin = frameA.position.xyz;
        frameA.position.xyz = float3(0.0);
        frameB.position.xyz -= origin;
        ConvexGeometry a = queryConvexGeometry(frameA, firstShape);
        ConvexGeometry b = queryConvexGeometry(frameB, secondShape);
        bool needsPenetration;
        const ConvexDistance distance = convexDistancePhase(a, b, distanceTolerance, ConvexFarDistance,
                                                           64u, geometryWords, needsPenetration, true);
        // Discrete contacts already own overlaps at the start of the substep.
        if (initialInterval && step == 0u &&
            (distance.distance < -CastContactTolerance || (needsPenetration && distance.count == 4u)))
            return;
        float3 outward = any(distance.outward != 0.0) ? distance.outward : previousOutward;
        if (!any(outward != 0.0))
        {
            // Coincident witnesses need a direction; the supports below certify the gap.
            const float3 separation = frameA.position.xyz - frameB.position.xyz;
            if (!any(separation != 0.0))
                break;
            outward = normalize(separation);
        }

        const float3 supportA = convexSupport(a, -outward, geometryWords).point;
        const float3 supportB = convexSupport(b, outward, geometryWords).point;
        const float gap = dot(outward, supportA - supportB);
        if (distance.distance <= CastContactTolerance)
        {
            const float3 pivotA = first.center + first.linear * time - origin;
            const float3 pivotB = second.center + second.linear * time - origin;
            const float3 point = distance.second;
            const float3 relative = ccdAngularPointVelocity(first, pivotA, point) -
                                    ccdAngularPointVelocity(second, pivotB, point);
            const float closing = -dot(outward, relative);
            const float remaining = limit - time;
            if (gap >= -CastContactTolerance && closing > 0.0 &&
                (separatedBeforeContact || (time == 0.0 && (duration == 0.0 ||
                    closing * duration > CastContactTolerance))))
            {
                const ShapeCastHit hit = {float4(outward, time), identity, float4(origin + point, 0.0)};
                if (castPrecedes(hit, best))
                    best = hit;
                return;
            }
            if (gap < -CastContactTolerance)
                break;
            if (remaining <= 0.0 || angularBound == 0.0)
                return;

            // A separating touch can meet again later. A plane fixed in one
            // body frame can certify clearance when the world plane turns
            // across the far side of a flat support feature.
            bool advanced = false;
            float skip = remaining;
            for (uint attempt = 0u; attempt < 16u; ++attempt)
            {
                float endGap = -ConvexFarDistance;
                for (uint frame = 0u; frame < 3u; ++frame)
                {
                    const float3 frameSpin = frame == 0u ? float3(0.0) : (frame == 1u ? first.angular : second.angular);
                    if (frame == 0u || any(frameSpin != 0.0))
                        endGap = max(endGap, ccdAngularGapBound(a, b, first, second, pivotA, pivotB, linearDifference,
                                                               frameSpin, outward, skip, geometryWords));
                }
                if (endGap >= -CastContactTolerance && time + skip > time)
                {
                    if (attempt == 0u)
                        return;
                    time += skip;
                    advanced = true;
                    break;
                }
                skip *= 0.5;
            }
            if (!advanced)
                break;
            previousOutward = outward;
            continue;
        }

        if (time >= limit)
            return;
        if (!(gap > distanceTolerance))
            break;
        separatedBeforeContact |= gap > CastContactTolerance;
        const float closingBound = angularBound - dot(outward, linearDifference);
        if (closingBound <= 0.0)
            return;
        // Use a support-plane lower bound rather than the approximate closest
        // witness distance. The margin retains a sample on the approach side.
        const float next = time + (gap - distanceTolerance) / closingBound;
        if (next > limit)
            return;
        if (!(next > time))
            break;
        previousOutward = outward;
        time = next;
    }
    best.point.w = 1.0;
}
