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
    return a.normalDistance.w < b.normalDistance.w ||
           (a.normalDistance.w == b.normalDistance.w &&
            (a.identity.y < b.identity.y || (a.identity.y == b.identity.y && a.identity.z < b.identity.z)));
}

void acceptCast(float3 normal, float distance, float3 witness, uint4 identity, inout ShapeCastHit best)
{
    const ShapeCastHit hit = {float4(normal, distance), identity, float4(witness, best.point.w)};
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

// The distance to the box core is exact even at a rounded edge. A simplex
// fit to the rounded surface can have a positive witness distance but an
// overlapping support plane at the very same point in the sweep.
ConvexDistance castDistance(inout ConvexGeometry a, inout ConvexGeometry b, float tolerance,
                            StructuredBuffer<uint4> geometryWords, out bool expand, out bool analytic, float overlapLimit = 0.0)
{
    const bool sphereFirst = a.shape.type.x == GeomSphere && b.shape.type.x == GeomBox;
    analytic = sphereFirst || (b.shape.type.x == GeomSphere && a.shape.type.x == GeomBox);
    if (!analytic)
        return convexDistancePhase(a, b, tolerance, ConvexFarDistance, 64u, geometryWords, expand, true, overlapLimit);

    expand = false;
    const CartesianFrame box = sphereFirst ? b.frame : a.frame;
    const float3 extent = sphereFirst ? b.shape.size.xyz : a.shape.size.xyz;
    const float3 sphere = sphereFirst ? a.frame.position.xyz : b.frame.position.xyz;
    const float radius = sphereFirst ? a.shape.size.x + 0.5 * a.margin : b.shape.size.x + 0.5 * b.margin;
    const float rounding = 0.5 * (sphereFirst ? b.margin : a.margin);
    const float3 center = inverseRotatePoint(box, sphere - box.position.xyz);
    const float3 offset = center - clamp(center, -extent, extent);
    float separation = length(offset);
    float3 local;
    if (separation > MinValue)
        local = offset / separation;
    else
    {
        const float3 depth = extent - abs(center);
        uint axis = depth.y < depth.x ? 1u : 0u;
        if (depth.z < depth[axis])
            axis = 2u;
        local = float3(0.0);
        local[axis] = center[axis] > 0.0 ? 1.0 : -1.0;
        separation = -depth[axis];
    }
    const float3 normal = rotatePoint(box, local);
    ConvexDistance result = {};
    result.distance = separation - (radius + rounding);
    result.outward = sphereFirst ? normal : -normal;
    result.first = sphere - normal * (sphereFirst ? radius : radius + result.distance);
    result.second = result.first - result.outward * result.distance;
    return result;
}

// A short GJK witness can lose enough direction bits to tilt its plane
// across a flat face. The box axes give independent separating planes even
// at zero distance. Project the core and apply the rounding radius once.
void refineBoxCastPlane(ConvexGeometry a, ConvexGeometry b, inout float3 outward, inout float gap)
{
    const float3 offset = a.frame.position.xyz - b.frame.position.xyz;
    for (uint i = 0u; i < 15u; ++i)
    {
        float3 axis;
        if (i < 6u)
            axis = frameAxis(i < 3u ? a.frame : b.frame, i % 3u);
        else
            axis = cross(frameAxis(a.frame, (i - 6u) / 3u), frameAxis(b.frame, i % 3u));
        const float length2 = dot(axis, axis);
        if (length2 <= 1.0e-12)
            continue;
        axis *= rsqrt(length2);
        const float projection = dot(axis, offset);
        const float candidate = abs(projection) - dot(abs(inverseRotatePoint(a.frame, axis)), a.shape.size.xyz) -
                                dot(abs(inverseRotatePoint(b.frame, axis)), b.shape.size.xyz) -
                                0.5 * (a.margin + b.margin);
        if (candidate > gap)
        {
            gap = candidate;
            outward = projection < 0.0 ? -axis : axis;
        }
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
                best.point.w = 1.0;
                return;
            }
            const float3 delta = metric.second - metric.first;
            const float squared = dot(delta, delta);
            if (squared > supportTolerance * supportTolerance)
                candidateOutward = delta * rsqrt(squared);
        }
        else if (any(seed.outward != 0.0))
            candidateOutward = seed.outward;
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

        // This support plane bounds distance from below. Its projected travel
        // keeps the cast on the approach side even with an approximate simplex.
        float gap = metric.distance;
        if (!analytic)
        {
            const ConvexSupportPoint a = convexSupport(moving, -outward, geometryWords);
            const ConvexSupportPoint b = convexSupport(target, outward, geometryWords);
            gap = dot(outward, a.point - b.point);
            if (gap <= supportTolerance && moving.shape.type.x == GeomBox && target.shape.type.x == GeomBox)
                refineBoxCastPlane(moving, target, outward, gap);
        }
        const float closing = -dot(outward, direction);
        if (closing <= 0.0)
            return;
        const float next = travel + max(0.0, gap) / closing;
        if (next > best.normalDistance.w)
            return;
        if (next <= travel)
        {
            best.point.w = 1.0;
            return;
        }
        travel = next;
    }
    if (!reached)
    {
        best.point.w = 1.0;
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
