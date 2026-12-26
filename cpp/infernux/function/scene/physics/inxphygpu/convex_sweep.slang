// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "convex_penetration.slang"
#include "ray_bvh_layout.slang"
#include "triangle_mesh_geometry.slang"

static const uint CastVertices = 101, CastFaces = 1158, CastHorizon = 512;
static const uint CastWorkerRecords = 2 * CastVertices + CastFaces;
static const float CastContactTolerance = 1.0e-5;

struct ShapeCastHit
{
    float4 normalDistance;
    uint4 identity;
    float4 point;
};

ConvexPolytope castWorkspace(uint worker)
{
    const uint base = worker * CastWorkerRecords;
    return {base, base + 2 * CastVertices, worker * CastHorizon, CastVertices, CastFaces, CastHorizon, 0, 0,
            float3(0.0)};
}

bool castPrecedes(ShapeCastHit a, ShapeCastHit b)
{
    if (a.normalDistance.w != b.normalDistance.w)
        return a.normalDistance.w < b.normalDistance.w;
    if (a.identity.x != b.identity.x)
        return a.identity.x < b.identity.x;
    if (a.identity.y != b.identity.y)
        return a.identity.y < b.identity.y;
    if (a.identity.z != b.identity.z)
        return a.identity.z < b.identity.z;
    return a.identity.w < b.identity.w;
}

// Retain the end of the certified interval. A real impact at or before
// that point changes the trajectory, invalidating the uncertain suffix.
void limitUnresolvedCast(float distance, uint4 identity, inout ShapeCastHit best)
{
    const ShapeCastHit limit = {float4(0.0, 0.0, 0.0, distance), uint4(NoIndex, NoIndex, identity.xy),
                                float4(0.0, 0.0, 0.0, 1.0)};
    if (castPrecedes(limit, best))
        best = limit;
}

void acceptCast(float3 normal, float distance, float3 witness, uint4 identity, inout ShapeCastHit best)
{
    const ShapeCastHit hit = {float4(normal, distance), identity, float4(witness, 0.0)};
    if (castPrecedes(hit, best))
        best = hit;
}

void castSpheres(float radius, float3 target, float targetRadius, float3 direction, float closingLimit,
                 uint4 identity, inout ShapeCastHit best)
{
    const float combined = radius + targetRadius;
    float distance = 0.0;
    if (dot(target, target) > combined * combined)
    {
        const float along = dot(target, direction);
        const float3 closest = target - along * direction;
        const float discriminant = combined * combined - dot(closest, closest);
        if (along <= 0.0 || discriminant < 0.0)
            return;
        distance = along - sqrt(discriminant);
        if (distance > best.normalDistance.w)
            return;
    }
    const float3 radial = distance * direction - target;
    const float3 normal = dot(radial, radial) > 0.0 ? normalize(radial) : -direction;
    const float closing = -dot(normal, direction);
    if (closingLimit > 0.0 ? closing > closingLimit : closing >= 0.0)
        acceptCast(normal, distance, target + targetRadius * normal, identity, best);
}

// A long hull resting on a broad box can have a tiny gap compared
// with the spacing of the box vertices. A support that projects inside
// the finite face gives both distance bounds without a simplex fit.
bool castHullBoxFace(ConvexGeometry hull, ConvexGeometry box, bool hullFirst,
                     StructuredBuffer<uint4> geometryWords, out ConvexDistance result)
{
    result = {};
    const float3 extent = box.shape.size.xyz;
    const float3 offset = inverseRotatePoint(box.frame, hull.frame.position.xyz - box.frame.position.xyz);
    const float3 separation = abs(offset) - extent;
    const uint axis = separation.y > separation.x ? (separation.y > separation.z ? 1u : 2u) :
                                                    (separation.x > separation.z ? 0u : 2u);
    const float side = convexSign(offset[axis]);
    const float3 normal = side * frameAxis(box.frame, axis);
    const float3 tip = convexSupport(hull, -normal, geometryWords).point;
    float3 local = inverseRotatePoint(box.frame, tip - box.frame.position.xyz);
    const float projected = side * local[axis];
    const float coreGap = projected - extent[axis];
    local[axis] = 0.0;
    // Inside the core the tip must be at least as deep along both
    // tangent axes. Otherwise a shorter escape through an edge is possible.
    if (projected < 0.0 || any(abs(local) > extent + min(0.0, coreGap)))
        return false;
    const float gap = coreGap - 0.5 * box.margin;
    const float3 surface = tip - normal * gap;
    result.distance = gap;
    result.outward = hullFirst ? normal : -normal;
    result.first = hullFirst ? tip : surface;
    result.second = hullFirst ? surface : tip;
    result.separated = gap > 0.0;
    return true;
}

// Exact for a sphere or the supporting end of a capsule. The squared
// distance from a segment to the box core is convex. An endpoint is
// minimal if moving along the segment cannot reduce that distance.
bool castRoundBox(ConvexGeometry roundShape, ConvexGeometry box, bool roundFirst, out ConvexDistance result)
{
    result = {};
    const float3 extent = box.shape.size.xyz;
    float3 sphere = roundShape.frame.position.xyz;
    float3 center = inverseRotatePoint(box.frame, sphere - box.frame.position.xyz);
    const bool capsule = roundShape.shape.type.x == GeomCapsule;
    if (capsule)
    {
        const float3 arm = frameAxis(roundShape.frame, 2u) * roundShape.shape.size.y;
        const float3 halfAxis = inverseRotatePoint(box.frame, arm);
        const float3 low = center - halfAxis, high = center + halfAxis;
        if (dot(low - clamp(low, -extent, extent), halfAxis) >= 0.0)
        {
            sphere -= arm;
            center = low;
        }
        else if (dot(high - clamp(high, -extent, extent), halfAxis) <= 0.0)
        {
            sphere += arm;
            center = high;
        }
        else
            return false;
    }
    const float3 offset = center - clamp(center, -extent, extent);
    float separation = length(offset);
    float3 local;
    if (separation > MinValue)
        local = offset / separation;
    else
    {
        if (capsule)
            return false;
        const float3 depth = extent - abs(center);
        uint axis = depth.y < depth.x ? 1u : 0u;
        if (depth.z < depth[axis])
            axis = 2u;
        local = float3(0.0);
        local[axis] = center[axis] > 0.0 ? 1.0 : -1.0;
        separation = -depth[axis];
    }
    const float3 normal = rotatePoint(box.frame, local);
    const float radius = roundShape.shape.size.x + 0.5 * roundShape.margin;
    result.distance = separation - (radius + 0.5 * box.margin);
    result.outward = roundFirst ? normal : -normal;
    result.first = sphere - normal * (roundFirst ? radius : radius + result.distance);
    result.second = result.first - result.outward * result.distance;
    result.separated = result.distance > 0.0;
    return true;
}

ConvexDistance castDistance(inout ConvexGeometry a, inout ConvexGeometry b, float tolerance,
                            StructuredBuffer<uint4> geometryWords, out bool expand, out bool analytic, float overlapLimit = 0.0)
{
    analytic = false;
    if (a.shape.type.x == GeomBox || b.shape.type.x == GeomBox)
    {
        const bool boxLast = b.shape.type.x == GeomBox;
        const ConvexGeometry shape = boxLast ? a : b, box = boxLast ? b : a;
        ConvexDistance result;
        if (shape.shape.type.x == GeomMesh)
            analytic = castHullBoxFace(shape, box, boxLast, geometryWords, result);
        else if (shape.shape.type.x == GeomSphere || shape.shape.type.x == GeomCapsule)
            analytic = castRoundBox(shape, box, boxLast, result);
        if (analytic)
        {
            expand = false;
            return result;
        }
    }
    return convexDistancePhase(a, b, tolerance, ConvexFarDistance, 64u, geometryWords, expand, true, overlapLimit);
}

bool boxCastPair(uint a, uint b)
{
    return (a == GeomBox && (b == GeomBox || b == GeomCapsule)) ||
           (a == GeomCapsule && b == GeomBox);
}

// A capsule is a rounded line segment along its local Z axis. Treat the
// two shapes as cores here, adding their radii only to the final distance.
float3 castCoreExtent(ConvexGeometry shape)
{
    return shape.shape.type.x == GeomCapsule ? float3(0, 0, shape.shape.size.y) : shape.shape.size.xyz;
}

float3 castCoreCorner(CartesianFrame frame, float3 extent, float3 direction)
{
    const float3 n = inverseRotatePoint(frame, direction);
    return frame.position.xyz + rotatePoint(frame, sign(n) * extent);
}

// Recover a witness only if the supporting features actually meet when
// projected onto the plane. A separating-axis gap alone is a lower bound
// and would cause false impacts just outside rounded corners.
bool castCoreWitness(CartesianFrame a, float3 ea, CartesianFrame b, float3 eb,
                     uint feature, float3 normal, float separation, out float3 pointB)
{
    if (feature < 6u)
    {
        const bool faceA = feature < 3u;
        const CartesianFrame face = faceA ? a : b;
        const float3 corner = faceA ? castCoreCorner(b, eb, normal) : castCoreCorner(a, ea, -normal);
        float3 local = inverseRotatePoint(face, corner - face.position.xyz);
        local[feature % 3u] = 0.0;
        pointB = faceA ? corner : corner - normal * separation;
        return all(abs(local) <= (faceA ? ea : eb));
    }

    // The cross axis is valid only if the closest points of the two
    // supporting lines also lie on the finite edges.
    const uint i = (feature - 6u) / 3u, j = feature % 3u;
    const float3 u = frameAxis(a, i), v = frameAxis(b, j);
    const float halfA = ea[i], halfB = eb[j];
    ea[i] = 0.0;
    eb[j] = 0.0;
    const float3 edgeA = castCoreCorner(a, ea, -normal), edgeB = castCoreCorner(b, eb, normal);
    const float3 delta = edgeB - edgeA;
    const float denominator = dot(cross(u, v), normal);
    const float s = dot(cross(delta, v), normal) / denominator;
    const float t = dot(cross(delta, u), normal) / denominator;
    pointB = edgeB + t * v;
    return abs(s) <= halfA && abs(t) <= halfB;
}

// A short GJK witness can lose enough direction bits to tilt its plane
// across a flat face. Recover both bounds when they disagree near contact.
void refineBoxCastPlane(ConvexGeometry a, ConvexGeometry b, inout float3 outward, inout float gap,
                        inout float distance, inout float3 witness)
{
    const float3 offset = a.frame.position.xyz - b.frame.position.xyz;
    const float3 ea = castCoreExtent(a), eb = castCoreExtent(b);
    const bool capA = a.shape.type.x == GeomCapsule, capB = b.shape.type.x == GeomCapsule;
    const float radiusA = 0.5 * a.margin + (capA ? a.shape.size.x : 0.0);
    const float radiusB = 0.5 * b.margin + (capB ? b.shape.size.x : 0.0);
    float best = -ConvexFarDistance;
    float3 normal = float3(0.0);
    uint feature = NoIndex;
    for (uint i = 0u; i < 15u; ++i)
    {
        float3 axis;
        if (i < 6u)
        {
            if (i < 3u ? capA : capB)
                continue;
            axis = frameAxis(i < 3u ? a.frame : b.frame, i % 3u);
        }
        else
        {
            // The nine cross axes are ordered by edge A, then edge B.
            if ((capA && i < 12u) || (capB && i % 3u != 2u))
                continue;
            axis = cross(frameAxis(a.frame, (i - 6u) / 3u), frameAxis(b.frame, i % 3u));
        }
        const float length2 = dot(axis, axis);
        if (length2 <= 1.0e-12)
            continue;
        axis *= rsqrt(length2);
        const float projection = dot(axis, offset);
        const float candidate = abs(projection) - dot(abs(inverseRotatePoint(a.frame, axis)), ea) -
                                dot(abs(inverseRotatePoint(b.frame, axis)), eb);
        if (candidate > best)
        {
            best = candidate;
            feature = i;
            normal = projection < 0.0 ? -axis : axis;
        }
    }
    const float refined = best - (radiusA + radiusB);
    if (refined < gap)
        return;
    gap = refined;
    outward = normal;
    if (best < 0.0 || gap > CastContactTolerance)
        return;
    float3 point;
    if (castCoreWitness(a.frame, ea, b.frame, eb, feature, normal, best, point))
    {
        distance = refined;
        witness = point + normal * radiusB;
    }
}

// At a sliding edge the witnesses can be accurate while the normal tilts
// through the neighbouring face. Estimate its plane from the unrounded
// simplex, then certify it with both complete (rounded) support functions.
void refineCcdCastPlane(ConvexGeometry a, ConvexGeometry b, ConvexDistance metric,
                        StructuredBuffer<uint4> geometryWords, inout float3 outward, inout float gap)
{
    if (metric.count != 2u && metric.count != 3u)
        return;
    const float3 origin = metric.simplex[0].first - metric.simplex[0].second;
    const float3 next = metric.simplex[1].first - metric.simplex[1].second;
    float3 third;
    if (metric.count == 3u)
        third = metric.simplex[2].first - metric.simplex[2].second;
    else
    {
        ConvexGeometry coreA = a, coreB = b;
        shrinkConvexGeometry(coreA, true);
        shrinkConvexGeometry(coreB, true);
        third = convexSupport(coreA, -outward, geometryWords).point -
                convexSupport(coreB, outward, geometryWords).point;
    }
    float3 anchor;
    float3 axis = convexPlaneNormal(origin, next, third, anchor);
    if (dot(axis, outward) < 0.0)
        axis = -axis;
    if (dot(axis, axis) <= MinValue * MinValue)
        return;
    axis = normalize(axis);
    const float3 pointA = convexSupport(a, -axis, geometryWords).point;
    const float3 pointB = convexSupport(b, axis, geometryWords).point;
    const float candidate = dot(axis, pointA - pointB);
    if (candidate > gap)
    {
        outward = axis;
        gap = candidate;
    }
}

void castConvexPair(ConvexGeometry moving, ConvexGeometry target, float3 direction, float closingLimit,
                    float3 faceNormal, uint edges, uint4 identity, ConvexPolytope workspace,
                    StructuredBuffer<uint4> geometryWords, RWStructuredBuffer<uint4> scratch,
                    RWStructuredBuffer<uint> horizon, inout ShapeCastHit best)
{
    if (moving.shape.type.x == GeomSphere && target.shape.type.x == GeomSphere)
    {
        castSpheres(moving.shape.size.x, target.frame.position.xyz, target.shape.size.x, direction, closingLimit,
                    identity, best);
        return;
    }
    // Cast against the open face first. Large terrain triangles can lose
    // their normal in GJK as the support simplex approaches the origin.
    // The plane bounds the whole convex body. Only an interior witness
    // certifies the impact, edges and existing overlaps still need GJK.
    if (target.shape.type.x == GeomTriangle)
    {
        const float3 a = target.frame.row0.xyz;
        const float3 b = target.frame.row1.xyz;
        const float3 c = target.frame.row2.xyz;
        moving.frame.position.xyz = float3(0.0);
        const float3 tip = convexSupport(moving, -faceNormal, geometryWords).point;
        const float gap = dot(tip - a, faceNormal);
        const float speed = -dot(direction, faceNormal);
        if (gap > CastContactTolerance && speed > 0.0)
        {
            const float arrival = gap / speed;
            if (arrival > best.normalDistance.w)
                return;
            const float3 p = tip + arrival * direction;
            if (dot(cross(b - a, p - a), faceNormal) > 0.0 &&
                dot(cross(c - b, p - b), faceNormal) > 0.0 &&
                dot(cross(a - c, p - c), faceNormal) > 0.0)
            {
                if (speed > closingLimit)
                    acceptCast(faceNormal, arrival, p, identity, best);
                return;
            }
        }
    }
    const float supportTolerance = 1.0e-6;
    float travel = 0.0;
    float3 outward = -direction;
    float3 witness = float3(0.0);
    bool reached = false;
    for (uint step = 0; step < 64; ++step)
    {
        moving.frame.position.xyz = direction * travel;
        bool expand, analytic;
        const ConvexDistance seed = castDistance(moving, target, supportTolerance, geometryWords, expand, analytic);
        ConvexPenetration metric = {seed.first, seed.second, seed.distance, NoIndex, 0};
        float3 candidateOutward = outward;
        if (expand && step == 0)
        {
            metric = expandConvexPenetration(seed, moving, target, supportTolerance, CastVertices - 5,
                                              workspace, geometryWords, scratch, horizon);
            if (metric.status == EpaCapacity || metric.status == EpaDegenerate)
            {
                limitUnresolvedCast(0.0, identity, best);
                return;
            }
            const float3 delta = metric.second - metric.first;
            const float squared = dot(delta, delta);
            if (squared > supportTolerance * supportTolerance)
                candidateOutward = delta * rsqrt(squared);
        }
        else if (any(seed.outward != 0.0))
            candidateOutward = seed.outward;
        float gap = metric.distance;
        if (!analytic && metric.distance > CastContactTolerance)
        {
            const ConvexSupportPoint a = convexSupport(moving, -candidateOutward, geometryWords);
            const ConvexSupportPoint b = convexSupport(target, candidateOutward, geometryWords);
            gap = dot(candidateOutward, a.point - b.point);
            if (gap <= supportTolerance && boxCastPair(moving.shape.type.x, target.shape.type.x))
                refineBoxCastPlane(moving, target, candidateOutward, gap, metric.distance, metric.second);
            else if (gap <= supportTolerance)
                refineCcdCastPlane(moving, target, seed, geometryWords, candidateOutward, gap);
        }
        if (metric.distance <= CastContactTolerance)
        {
            // A nearly coincident simplex can lose its separating direction.
            // The preceding support plane supplied the advance to this hit.
            if (step == 0 || analytic)
                outward = candidateOutward;
            witness = metric.second;
            reached = true;
            break;
        }
        outward = candidateOutward;
        // The projected support gap bounds travel even for an approximate simplex.
        const float closing = -dot(outward, direction);
        if (closing <= 0.0)
            return;
        const float next = travel + max(0.0, gap) / closing;
        if (next > best.normalDistance.w)
            return;
        if (next <= travel)
        {
            limitUnresolvedCast(travel, identity, best);
            return;
        }
        travel = next;
    }
    if (!reached)
    {
        limitUnresolvedCast(travel, identity, best);
        return;
    }
    if (target.shape.type.x == GeomTriangle)
        outward = dot(outward, faceNormal) < 0.0 ? faceNormal :
            meshContactNormal(target.frame.row0.xyz, target.frame.row1.xyz, target.frame.row2.xyz, witness, outward,
                              faceNormal, edges);
    const float closing = -dot(outward, direction);
    if (closingLimit > 0.0 ? closing > closingLimit : closing >= 0.0)
        acceptCast(outward, travel, witness, identity, best);
}

void castBounds(inout ConvexGeometry shape, StructuredBuffer<uint4> geometryWords, out float3 low, out float3 high)
{
    for (uint axis = 0; axis < 3; ++axis)
    {
        float3 direction = float3(0.0);
        direction[axis] = 1.0;
        low[axis] = convexSupport(shape, -direction, geometryWords).point[axis];
        high[axis] = convexSupport(shape, direction, geometryWords).point[axis];
    }
}

struct SweepMeshCursor
{
    TriangleMeshTree tree;
    RaySlabs ray;
    float3 extent;
    uint node, face, faceEnd;
};

bool nextSweepTriangle(inout SweepMeshCursor cursor, CartesianFrame frame, float3 direction, float distance,
                       StructuredBuffer<uint4> geometryWords, out ConvexGeometry target,
                       out float3 normal, out uint edges, inout uint4 identity)
{
    const TriangleMeshTree tree = cursor.tree;
    while (true)
    {
        while (cursor.face == cursor.faceEnd)
        {
            if (cursor.node >= tree.nodeCount)
                return false;
            const uint4 lo = geometryWords[tree.nodeBase + 2 * cursor.node];
            const uint4 hi = geometryWords[tree.nodeBase + 2 * cursor.node + 1];
            const bool crosses = rayBoundsOverlap(cursor.ray, asfloat(lo.xyz) - cursor.extent,
                                                  asfloat(hi.xyz) + cursor.extent, distance);
            if ((hi.w & BvhLeaf) == 0)
                cursor.node = crosses ? lo.w : hi.w;
            else
            {
                ++cursor.node;
                if (crosses)
                {
                    cursor.face = lo.w;
                    cursor.faceEnd = lo.w + (hi.w & ~BvhLeaf);
                }
            }
        }
        const uint4 indices = geometryWords[tree.faceBase + cursor.face++];
        const float3 a = frame.position.xyz + rotatePoint(frame, convexVertex(geometryWords, indices.x));
        const float3 b = frame.position.xyz + rotatePoint(frame, convexVertex(geometryWords, indices.y));
        const float3 c = frame.position.xyz + rotatePoint(frame, convexVertex(geometryWords, indices.z));
        normal = normalize(cross(b - a, c - a));
        if (dot(direction, normal) > 0.0)
            continue;
        const CartesianFrame triangle = {float4((a + b + c) / 3.0, 0.0), float4(a, 0.0),
                                         float4(b, 0.0), float4(c, 0.0)};
        const CollisionShape shape = {float4(0.0), uint4(GeomTriangle, 0, 0, 0)};
        target = queryConvexGeometry(triangle, shape);
        identity.z = triangleMeshSubShape(geometryWords, tree, indices.w);
        identity.w = triangleMeshFeature(geometryWords, tree, indices.w, 2);
        edges = triangleMeshFeature(geometryWords, tree, indices.w, 1);
        return true;
    }
}

void castSweptShape(ConvexGeometry moving, CartesianFrame frame, CollisionShape shape, float3 extent,
                    RaySlabs ray, float3 direction, float closingLimit, uint4 identity, ConvexPolytope workspace,
                    StructuredBuffer<uint4> geometryWords, RWStructuredBuffer<uint4> scratch,
                    RWStructuredBuffer<uint> horizon, inout ShapeCastHit best)
{
    const bool mesh = shape.type.x == GeomTriangleMesh;
    ConvexGeometry target;
    SweepMeshCursor cursor = {};
    if (mesh)
    {
        cursor.tree = triangleMeshTree(geometryWords, shape);
        cursor.extent = abs(inverseRotatePoint(frame, float3(extent.x, 0.0, 0.0))) +
                        abs(inverseRotatePoint(frame, float3(0.0, extent.y, 0.0))) +
                        abs(inverseRotatePoint(frame, float3(0.0, 0.0, extent.z)));
        cursor.ray = raySlabs(inverseRotatePoint(frame, -frame.position.xyz), inverseRotatePoint(frame, direction));
    }
    else
    {
        target = queryConvexGeometry(frame, shape);
        float3 low, high;
        castBounds(target, geometryWords, low, high);
        if (!rayBoundsOverlap(ray, low - extent, high + extent, best.normalDistance.w))
            return;
    }
    // A convex shape and a mesh leaf use the same sweep. Keep one call site
    // so the driver sees one copy of conservative advancement and its solver.
    do
    {
        float3 normal = float3(0.0);
        uint edges = 0u;
        if (mesh && !nextSweepTriangle(cursor, frame, direction, best.normalDistance.w,
                                       geometryWords, target, normal, edges, identity))
            break;
        castConvexPair(moving, target, direction, closingLimit, normal, edges, identity, workspace,
                       geometryWords, scratch, horizon, best);
    } while (mesh);
}
