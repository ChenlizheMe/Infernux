// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "box_contacts.slang"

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
float ccdAngularGapBoundPrecomputed(inout ConvexGeometry first, inout ConvexGeometry second,
                                    CcdAngularTrajectory motionA, CcdAngularTrajectory motionB,
                                    float3 pivotA, float3 pivotB, float3 difference, float diffLength,
                                    float3 linearDifference, float translationSpeed,
                                    float rawSpeedA, float rawSpeedB,
                                    float3 frameSpin, float3 outward, float time,
                                    StructuredBuffer<uint4> geometryWords)
{
    const float3 angularA = motionA.angularRadius > 0.0 ? motionA.angular - frameSpin : float3(0.0);
    const float3 angularB = motionB.angularRadius > 0.0 ? motionB.angular - frameSpin : float3(0.0);
    const float3 axisA = outward + time * cross(outward, angularA);
    const float3 axisB = outward + time * cross(outward, angularB);
    const ConvexSupportPoint supA = convexSupport(first, -normalize(axisA), geometryWords);
    const ConvexSupportPoint supB = convexSupport(second, normalize(axisB), geometryWords);
    first.cachedVertex = supA.cachedVertex;
    second.cachedVertex = supB.cachedVertex;
    const float3 a = supA.point;
    const float3 b = supB.point;
    const float frameSpeed = length(frameSpin);
    const float speedA = rawSpeedA + frameSpeed;
    const float speedB = rawSpeedB + frameSpeed;
    // In world space the support plane only sees acceleration along its normal.
    const float projectedSpeedA = frameSpeed == 0.0 ? length(cross(outward, angularA)) : speedA;
    const float projectedSpeedB = frameSpeed == 0.0 ? length(cross(outward, angularB)) : speedB;
    const float accelA = any(angularA != 0.0) ? projectedSpeedA * speedA * motionA.angularRadius : 0.0;
    const float accelB = any(angularB != 0.0) ? projectedSpeedB * speedB * motionB.angularRadius : 0.0;
    const float accelPivots = 2.0 * frameSpeed * translationSpeed +
                              frameSpeed * frameSpeed * (diffLength + translationSpeed * time);
    const float3 drift = linearDifference - cross(frameSpin, difference);
    return dot(outward, difference + drift * time) + dot(axisA, a - pivotA) - dot(axisB, b - pivotB) -
           0.5 * (accelA + accelB + accelPivots) * time * time;
}

float ccdAngularGapBound(ConvexGeometry first, ConvexGeometry second,
                         CcdAngularTrajectory motionA, CcdAngularTrajectory motionB,
                         float3 pivotA, float3 pivotB, float3 linearDifference, float3 frameSpin,
                         float3 outward, float time, StructuredBuffer<uint4> geometryWords)
{
    const float3 difference = pivotA - pivotB;
    ConvexGeometry localA = first;
    ConvexGeometry localB = second;
    return ccdAngularGapBoundPrecomputed(localA, localB, motionA, motionB, pivotA, pivotB, difference,
                                         length(difference), linearDifference, length(linearDifference),
                                         length(motionA.angular), length(motionB.angular), frameSpin, outward,
                                         time, geometryWords);
}

float3 ccdBoxEdge(CartesianFrame frame, float3 normal)
{
    const float3 projection = abs(inverseRotatePoint(frame, normal));
    const uint axis = projection.x <= min(projection.y, projection.z) ? 0u :
                      (projection.y <= projection.z ? 1u : 2u);
    return frameAxis(frame, axis);
}

// When a hull slides on an edge, its active support feature is in the
// distance simplex. A vertex-only witness supplies no candidate axis.
float3 ccdHullEdge(ConvexDistance metric, bool first)
{
    float3 edge = float3(0.0);
    if (metric.count > 1u)
    {
        const float3 start = first ? metric.simplex[0].first : metric.simplex[0].second;
        for (uint i = 1u; i < metric.count; ++i)
        {
            const float3 arm = (first ? metric.simplex[i].first : metric.simplex[i].second) - start;
            if (dot(arm, arm) > dot(edge, edge))
                edge = arm;
        }
    }
    const float length2 = dot(edge, edge);
    return length2 > 1.0e-12 ? edge * rsqrt(length2) : float3(0.0);
}

// A pair of sliding edges has a common normal that rotates with neither
// body. Estimate its spin from n = edgeA x edgeB. This only proposes a
// support plane. ccdAngularGapBound still certifies the entire advance.
float3 ccdEdgePlaneSpin(float3 a, float3 b, float3 angularA, float3 angularB)
{
    const float3 axis = cross(a, b);
    const float length2 = dot(axis, axis);
    if (length2 <= 1.0e-8)
        return float3(0.0);
    const float3 derivative = cross(cross(angularA, a), b) + cross(a, cross(angularB, b));
    return cross(axis, derivative) / length2;
}

void ccdClosingBoxVertex(BoxManifold patch, float3 outward, CcdAngularTrajectory first, float3 pivotA,
                         CcdAngularTrajectory second, float3 pivotB, inout float closing, inout float3 point)
{
    for (uint i = 0u; i < patch.count; ++i)
    {
        const float3 vertex = patch.points[i].xyz;
        const float3 velocity = ccdAngularPointVelocity(first, pivotA, vertex) -
                                ccdAngularPointVelocity(second, pivotB, vertex);
        const float approach = -dot(outward, velocity);
        if (approach > closing)
        {
            closing = approach;
            point = vertex;
        }
    }
}

// The world witness and outward normal follow castSweptShape's convention.
// normalDistance.w measures seconds. A nonzero point.w reports an unresolved
// sweep and preserves the caller's step rejection/rollback behavior.
void castCcdAngularPair(CcdAngularTrajectory first, GeomModel firstGeometry, CollisionShape firstShape,
                        CcdAngularTrajectory second, GeomModel secondGeometry, CollisionShape secondShape,
                        float duration, uint4 identity, StructuredBuffer<uint4> geometryWords,
                        inout ShapeCastHit best)
{
    const float limit = min(duration, best.normalDistance.w);
    const float3 linearDifference = first.linear - second.linear;
    const float speedA = length(first.angular), speedB = length(second.angular);
    const float angularBound = speedA * first.angularRadius + speedB * second.angularRadius;
    const bool commonRotation = all(first.angular == second.angular) &&
                                all(cross(first.angular, first.center - second.center) == 0.0);
    if (limit < 0.0 || ((angularBound == 0.0 || commonRotation) && all(linearDifference == 0.0)))
        return;

    // Rebase before integrating. Adding a tiny advance to both world
    // positions first can quantize away the motion near a grazing contact.
    const float3 worldOrigin = first.center;
    second.center -= worldOrigin;
    first.center = float3(0.0);
    float time = 0.0;
    float3 previousOutward = float3(0.0);
    // A previously solved contact may already be just inside the skin.
    // Bound further closure from that pose, not from an ideal zero gap.
    float contactFloor = -CastContactTolerance;
    // When a spinning face is already touching, a vanishingly short sample
    // can approach without consuming the permitted spatial tolerance. Keep
    // advancing on certified planes until closure is significant. A separate
    // flight and recontact still use the ordinary first-impact rule.
    bool sustaining = false;
    bool separatedBeforeContact = false;
    const float distanceTolerance = CastContactTolerance * 0.1;
    // Two rotating edges can stay within micrometres for most of a step.
    // Each advance still requires a supporting-plane certificate below.
    for (uint step = 0u; step < 256u; ++step)
    {
        CartesianFrame frameA = ccdAngularFrame(first, firstGeometry, time);
        CartesianFrame frameB = ccdAngularFrame(second, secondGeometry, time);
        const float3 origin = frameA.position.xyz;
        frameA.position.xyz = float3(0.0);
        frameB.position.xyz -= origin;
        ConvexGeometry a = queryConvexGeometry(frameA, firstShape);
        ConvexGeometry b = queryConvexGeometry(frameB, secondShape);
        bool needsPenetration, analytic;
        ConvexDistance distance = castDistance(a, b, distanceTolerance, geometryWords,
                                               needsPenetration, analytic, step == 0u ? CastContactTolerance : 0.0);
        // A prior impact can leave a spinning brick slightly inside a support.
        // Defer overlap recovery to the discrete solver unless the brick would
        // cross the support's centre plane before the next known impact. At
        // that point the discrete normal could already point out the far side.
        const bool embedded = step == 0u && (distance.distance < -CastContactTolerance ||
                                              (needsPenetration && distance.count == 4u));
        const bool boxes = firstShape.type.x == GeomBox && secondShape.type.x == GeomBox;
        if (embedded && (!boxes || a.margin != 0.0 || b.margin != 0.0 ||
                         any(second.angular != 0.0) || any(second.linear != 0.0)))
            return;
        float3 outward = any(distance.outward != 0.0) ? distance.outward : previousOutward;
        if (!embedded && !any(outward != 0.0))
        {
            // Coincident witnesses need a direction; the supports below certify the gap.
            const float3 separation = frameA.position.xyz - frameB.position.xyz;
            if (!any(separation != 0.0))
                break;
            outward = normalize(separation);
        }

        float gap = distance.distance;
        if (!embedded && !analytic)
        {
            const float3 supportA = convexSupport(a, -outward, geometryWords).point;
            const float3 supportB = convexSupport(b, outward, geometryWords).point;
            gap = dot(outward, supportA - supportB);
            // A tiny angle error in the witness normal can keep underestimating
            // a sliding face gap for the entire sweep, even outside the skin.
            if ((step >= 3u || gap < min(distance.distance, CastContactTolerance) - distanceTolerance) &&
                boxCastPair(firstShape.type.x, secondShape.type.x))
            {
                refineBoxCastPlane(a, b, outward, gap, distance.distance, distance.second);
                if (step == 0u && distance.distance < -CastContactTolerance)
                    return;
            }
            else if (gap <= distanceTolerance && gap < distance.distance - distanceTolerance)
                refineCcdCastPlane(a, b, distance, geometryWords, outward, gap);
        }
        const float3 pivotA = first.center + first.linear * time - origin;
        const float3 pivotB = second.center + second.linear * time - origin;
        const float remaining = limit - time;
        const bool touching = embedded || distance.distance <= CastContactTolerance;
        float advance = 0.0;
        if (touching)
        {
            if (step == 0u)
            {
                contactFloor += min(0.0, distance.distance);
                sustaining = true;
            }
            float3 point = distance.second;
            const float3 relative = ccdAngularPointVelocity(first, pivotA, point) -
                                    ccdAngularPointVelocity(second, pivotB, point);
            float closing = -dot(outward, relative);
            // A flush face may pivot onto one edge while the simplex witness
            // moves away. Check the contact polygon of both rounded supports.
            if (boxes && (embedded || closing * duration <= CastContactTolerance))
            {
                // The initial overlap test and the rounded contact test use
                // the same clipper. An embedded box has no usable simplex
                // witness and needs the unshifted manifold for its axis.
                CartesianFrame fa = frameA, fb = frameB;
                if (!embedded)
                {
                    fa.position.xyz -= outward * (0.5 * a.margin);
                    fb.position.xyz += outward * (0.5 * b.margin);
                }
                const BoxManifold patch = boxBoxContact(fa, a.shape.size.xyz, fb, b.shape.size.xyz,
                                                        CastContactTolerance);
                if (embedded)
                {
                    if (patch.count == 0u)
                        return;
                    const float separation = dot(patch.normal, frameB.position.xyz);
                    if (separation <= 0.0 || dot(patch.normal, linearDifference) * limit <= separation)
                        return;
                    outward = -patch.normal;
                    closing = 0.0;
                    point = float3(0.0);
                }
                ccdClosingBoxVertex(patch, outward, first, pivotA, second, pivotB, closing, point);
                if (embedded)
                {
                    if (closing * duration > CastContactTolerance)
                    {
                        const ShapeCastHit hit = {float4(outward, 0.0), identity,
                                                  float4(worldOrigin + (origin + point), 0.0)};
                        if (castPrecedes(hit, best))
                            best = hit;
                    }
                    return;
                }
            }
            // A capsule resting along a face has a line of witnesses. The
            // analytic distance can choose the rising end while the other
            // end is already striking. Clip the support segment to the box
            // core so an overhanging tip cannot invent an impact.
            else if (closing * duration <= CastContactTolerance &&
                     ((firstShape.type.x == GeomCapsule && secondShape.type.x == GeomBox) ||
                      (firstShape.type.x == GeomBox && secondShape.type.x == GeomCapsule)))
            {
                const bool capFirst = firstShape.type.x == GeomCapsule;
                const ConvexGeometry cap = capFirst ? a : b, box = capFirst ? b : a;
                const float3 normal = capFirst ? outward : -outward;
                const float3 axis = frameAxis(cap.frame, 2u);
                const float halfLength = cap.shape.size.y;
                const float3 base = cap.frame.position.xyz - normal * cap.shape.size.x;
                const float3 local = inverseRotatePoint(box.frame, base - box.frame.position.xyz -
                                                       normal * (0.5 * box.margin + distance.distance));
                const float3 tangent = inverseRotatePoint(box.frame, axis);
                const float3 bounds = box.shape.size.xyz + distanceTolerance;
                float lo = -halfLength, hi = halfLength;
                for (uint k = 0u; k < 3u; ++k)
                {
                    if (abs(tangent[k]) > 1.0e-8)
                    {
                        const float s = (-bounds[k] - local[k]) / tangent[k];
                        const float t = (bounds[k] - local[k]) / tangent[k];
                        lo = max(lo, min(s, t));
                        hi = min(hi, max(s, t));
                    }
                    else if (abs(local[k]) > bounds[k])
                        lo = hi + 1.0;
                }
                if (hi > lo)
                {
                    const float slope = -dot(outward, cross(first.angular - second.angular, axis));
                    const float3 vertex = base + axis * (slope > 0.0 ? hi : lo) -
                                          (capFirst ? normal * distance.distance : float3(0.0));
                    const float3 velocity = ccdAngularPointVelocity(first, pivotA, vertex) -
                                            ccdAngularPointVelocity(second, pivotB, vertex);
                    const float approach = -dot(outward, velocity);
                    if (approach > closing)
                    {
                        closing = approach;
                        point = vertex;
                    }
                }
            }
            // Rotation can change a separating touch into an approaching
            // one without first opening a gap wider than the tolerance.
            if ((!sustaining || step == 0u || separatedBeforeContact ||
                 gap <= contactFloor + 2.0 * distanceTolerance || closing * time >= distanceTolerance)
                && gap >= contactFloor - distanceTolerance && closing > 0.0 &&
                (separatedBeforeContact || duration == 0.0 || closing * duration > CastContactTolerance))
            {
                const ShapeCastHit hit = {float4(outward, time), identity, float4(worldOrigin + (origin + point), 0.0)};
                if (castPrecedes(hit, best))
                    best = hit;
                return;
            }
            if (gap < contactFloor - distanceTolerance)
                break;
            if (remaining <= 0.0 || angularBound == 0.0)
                return;
        }
        else
        {
            if (remaining <= 0.0)
                return;
            if (!(gap > distanceTolerance))
                break;
            separatedBeforeContact |= gap > CastContactTolerance;
            const float closingBound = angularBound - dot(outward, linearDifference);
            if (closingBound <= 0.0)
                return;
            advance = (gap - distanceTolerance) / closingBound;
        }

        // The radius bound stalls near grazing contacts and cannot advance
        // a separating touch. Certify a longer step on a moving support
        // plane, including angular acceleration.
        if (touching || (step >= 3u && advance < 0.125 * remaining))
        {
            const float clearance = touching ? contactFloor : distanceTolerance;
            float3 edgeSpin = float3(0.0);
            const uint firstKind = firstShape.type.x, secondKind = secondShape.type.x;
            const bool hull = firstKind == GeomMesh || secondKind == GeomMesh;
            const uint other = firstKind == GeomMesh ? secondKind : firstKind;
            if (boxCastPair(firstKind, secondKind) ||
                (hull && (other == GeomBox || other == GeomMesh || other == GeomCapsule)))
            {
                const float3 edgeA = firstKind == GeomCapsule ? frameAxis(frameA, 2u) :
                                     firstKind == GeomBox ? ccdBoxEdge(frameA, outward) : ccdHullEdge(distance, true);
                const float3 edgeB = secondKind == GeomCapsule ? frameAxis(frameB, 2u) :
                                     secondKind == GeomBox ? ccdBoxEdge(frameB, outward) : ccdHullEdge(distance, false);
                edgeSpin = ccdEdgePlaneSpin(edgeA, edgeB, first.angular, second.angular);
            }
            const float3 difference = pivotA - pivotB;
            const float diffLength = length(difference);
            const float translationSpeed = length(linearDifference);
            float3 frameSpins[4];
            uint frameCount = 1u;
            frameSpins[0] = float3(0.0);
            if (any(first.angular != 0.0))
                frameSpins[frameCount++] = first.angular;
            if (any(second.angular != 0.0) && any(second.angular != first.angular))
                frameSpins[frameCount++] = second.angular;
            if (any(edgeSpin != 0.0) && any(edgeSpin != first.angular) && any(edgeSpin != second.angular))
                frameSpins[frameCount++] = edgeSpin;
            float skip = remaining;
            for (uint attempt = 0u; attempt < 28u && skip > advance && (time + skip > time); ++attempt)
            {
                bool certified = false;
                for (uint frame = 0u; frame < frameCount; ++frame)
                {
                    if (ccdAngularGapBoundPrecomputed(a, b, first, second, pivotA, pivotB, difference, diffLength,
                                                      linearDifference, translationSpeed, speedA, speedB,
                                                      frameSpins[frame], outward, skip, geometryWords) >= clearance)
                    {
                        certified = true;
                        break;
                    }
                }
                if (certified)
                {
                    if (attempt == 0u)
                        return;
                    advance = skip;
                    break;
                }
                skip *= 0.5;
            }
        }
        const float next = time + advance;
        if (next > limit)
            return;
        if (!(next > time))
            break;
        previousOutward = outward;
        time = next;
    }
    // An earlier collision changes the trajectories and invalidates the
    // unresolved suffix. Preserve the safe horizon for the min reduction.
    limitUnresolvedCast(time, identity, best);
}
