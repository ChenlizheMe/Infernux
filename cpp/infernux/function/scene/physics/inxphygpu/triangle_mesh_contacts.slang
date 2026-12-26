// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "contact_publish.slang"
#include "collision_bounds.slang"
#include "convex_manifold.slang"
#include "linear_dispatch.slang"
#include "triangle_mesh_geometry.slang"

static const uint MeshBvhLeaf = 1u << 31;

[[vk::binding(8, 0)]] StructuredBuffer<uint4> convexModel;
[[vk::binding(9, 0)]] RWStructuredBuffer<uint4> convexScratch;
[[vk::binding(10, 0)]] RWStructuredBuffer<uint> convexHorizon;
[[vk::binding(11, 0)]] RWStructuredBuffer<Atomic<uint>> convexStatus;
[[vk::binding(12, 0)]] StructuredBuffer<uint> advancedPairCount;
[[vk::binding(13, 0)]] StructuredBuffer<uint> advancedPairs;
[[vk::binding(19, 0)]] StructuredBuffer<MeshSpeculativeMotion> meshSweepMotion;

struct MeshContact
{
    float3 point;
    float distance;
    float3 normal;
    uint subshape;
};

struct MeshManifold
{
    MeshContact p0;
    MeshContact p1;
    MeshContact p2;
    MeshContact p3;
    uint count;
    float separatedLimit;
};

float meshSeparatedLimit(uint4 pair, float2 marginGap, bool predicts)
{
    // Trigger witnesses are ranked by coverage. Solid pairs keep intersecting
    // witnesses and the swept crossings emitted beyond the discrete band.
    return asint(pair.z) < -1 ? 0.0 : (predicts ? marginGap.x + marginGap.y : 1.0e30);
}

MeshContact meshFaceContact(float3 pointOnTriangle, float distance, float3 normal, uint subshape)
{
    // The solver reconstructs both witnesses along the stored mesh normal.
    return {pointOnTriangle + 0.5 * distance * normal, distance, normal, subshape};
}

float meshContactSpacing(MeshContact a, MeshContact b)
{
    const float3 offset = a.point - b.point;
    const float3 normal = a.normal - b.normal;
    return dot(offset, offset) + dot(normal, normal);
}

bool meshContactPrefer(MeshContact next, MeshContact cur)
{
    return next.distance < cur.distance || (next.distance == cur.distance && next.subshape < cur.subshape);
}

void considerMeshContactDrop(uint slot, float coverage, float distance, float separatedLimit,
                             inout uint drop, inout float bestCoverage, inout float dropDistance)
{
    const bool separated = distance > 0.0 && distance < separatedLimit;
    const bool droppingSeparated = dropDistance > 0.0 && dropDistance < separatedLimit;
    if (separated != droppingSeparated ? separated :
        (coverage > bestCoverage || (coverage == bestCoverage && distance > dropDistance)))
    {
        drop = slot;
        bestCoverage = coverage;
        dropDistance = distance;
    }
}

void includeMeshContact(inout MeshManifold manifold, MeshContact next)
{
    if (manifold.count >= 1u && meshContactSpacing(manifold.p0, next) <= 1.0e-8)
    {
        if (meshContactPrefer(next, manifold.p0))
            manifold.p0 = next;
        return;
    }
    if (manifold.count >= 2u && meshContactSpacing(manifold.p1, next) <= 1.0e-8)
    {
        if (meshContactPrefer(next, manifold.p1))
            manifold.p1 = next;
        return;
    }
    if (manifold.count >= 3u && meshContactSpacing(manifold.p2, next) <= 1.0e-8)
    {
        if (meshContactPrefer(next, manifold.p2))
            manifold.p2 = next;
        return;
    }
    if (manifold.count >= 4u && meshContactSpacing(manifold.p3, next) <= 1.0e-8)
    {
        if (meshContactPrefer(next, manifold.p3))
            manifold.p3 = next;
        return;
    }
    if (manifold.count == 0u)
    {
        manifold.p0 = next;
        manifold.count = 1u;
        return;
    }
    if (manifold.count == 1u)
    {
        manifold.p1 = next;
        manifold.count = 2u;
        return;
    }
    if (manifold.count == 2u)
    {
        manifold.p2 = next;
        manifold.count = 3u;
        return;
    }
    if (manifold.count == 3u)
    {
        manifold.p3 = next;
        manifold.count = 4u;
        return;
    }

    uint deepest = 0u;
    float deepDist = manifold.p0.distance;
    if (manifold.p1.distance < deepDist) { deepest = 1u; deepDist = manifold.p1.distance; }
    if (manifold.p2.distance < deepDist) { deepest = 2u; deepDist = manifold.p2.distance; }
    if (manifold.p3.distance < deepDist) { deepest = 3u; deepDist = manifold.p3.distance; }
    if (next.distance < deepDist) { deepest = 4u; }

    const float s01 = meshContactSpacing(manifold.p0, manifold.p1);
    const float s02 = meshContactSpacing(manifold.p0, manifold.p2);
    const float s03 = meshContactSpacing(manifold.p0, manifold.p3);
    const float s04 = meshContactSpacing(manifold.p0, next);
    const float s12 = meshContactSpacing(manifold.p1, manifold.p2);
    const float s13 = meshContactSpacing(manifold.p1, manifold.p3);
    const float s14 = meshContactSpacing(manifold.p1, next);
    const float s23 = meshContactSpacing(manifold.p2, manifold.p3);
    const float s24 = meshContactSpacing(manifold.p2, next);
    const float s34 = meshContactSpacing(manifold.p3, next);

    uint drop = deepest == 4u ? 0u : 4u;
    float dropDist = deepest == 4u ? manifold.p0.distance : next.distance;
    float bestCoverage = -1.0;
    const float separatedLimit = manifold.separatedLimit;

    // Keep supporting witnesses before spreading the remaining points across
    // positions and normals. The deepest witness is always retained.
    if (deepest != 0u)
    {
        const float cov0 = min(min(s12, s13), min(min(s14, s23), min(s24, s34)));
        considerMeshContactDrop(0u, cov0, manifold.p0.distance, separatedLimit, drop, bestCoverage, dropDist);
    }
    if (deepest != 1u)
    {
        const float cov1 = min(min(s02, s03), min(min(s04, s23), min(s24, s34)));
        considerMeshContactDrop(1u, cov1, manifold.p1.distance, separatedLimit, drop, bestCoverage, dropDist);
    }
    if (deepest != 2u)
    {
        const float cov2 = min(min(s01, s03), min(min(s04, s13), min(s14, s34)));
        considerMeshContactDrop(2u, cov2, manifold.p2.distance, separatedLimit, drop, bestCoverage, dropDist);
    }
    if (deepest != 3u)
    {
        const float cov3 = min(min(s01, s02), min(min(s04, s12), min(s14, s24)));
        considerMeshContactDrop(3u, cov3, manifold.p3.distance, separatedLimit, drop, bestCoverage, dropDist);
    }
    if (deepest != 4u)
    {
        const float cov4 = min(min(s01, s02), min(min(s03, s12), min(s13, s23)));
        considerMeshContactDrop(4u, cov4, next.distance, separatedLimit, drop, bestCoverage, dropDist);
    }
    if (drop == 0u)
        manifold.p0 = next;
    else if (drop == 1u)
        manifold.p1 = next;
    else if (drop == 2u)
        manifold.p2 = next;
    else if (drop == 3u)
        manifold.p3 = next;
}

bool clipBoxTriangleEdge(float3 v0, float3 v1, float3 q0, float3 q1, float2 uv0, float2 uv1, float hu, float hv,
                         float3 face, float allowedDistance, uint identity,
                         inout MeshManifold contacts)
{
    const float2 d = uv1 - uv0;
    float sMin = 0.0;
    float sMax = 1.0;
    if (abs(d.x) <= 1.0e-8)
    {
        if (abs(uv0.x) > hu + 1.0e-5)
            return false;
    }
    else
    {
        const float invDx = 1.0 / d.x;
        const float sx0 = (-hu - uv0.x) * invDx;
        const float sx1 = (hu - uv0.x) * invDx;
        sMin = max(sMin, min(sx0, sx1));
        sMax = min(sMax, max(sx0, sx1));
        if (sMin > sMax + 1.0e-6)
            return false;
    }
    if (abs(d.y) <= 1.0e-8)
    {
        if (abs(uv0.y) > hv + 1.0e-5)
            return false;
    }
    else
    {
        const float invDy = 1.0 / d.y;
        const float sy0 = (-hv - uv0.y) * invDy;
        const float sy1 = (hv - uv0.y) * invDy;
        sMin = max(sMin, min(sy0, sy1));
        sMax = min(sMax, max(sy0, sy1));
        if (sMin > sMax + 1.0e-6)
            return false;
    }
    const float s0 = clamp(sMin, 0.0, 1.0);
    {
        const float3 pTri = v0 + s0 * (v1 - v0);
        const float3 pBox = q0 + s0 * (q1 - q0);
        const float distance = dot(pBox - pTri, face);
        if (distance < allowedDistance)
            includeMeshContact(contacts, meshFaceContact(pTri, distance, face, identity));
    }
    const float s1 = clamp(sMax, 0.0, 1.0);
    if (s1 > s0 + 1.0e-5)
    {
        const float3 pTri = v0 + s1 * (v1 - v0);
        const float3 pBox = q0 + s1 * (q1 - q0);
        const float distance = dot(pBox - pTri, face);
        if (distance < allowedDistance)
            includeMeshContact(contacts, meshFaceContact(pTri, distance, face, identity));
    }
    return true;
}

// Keep the diagnostic candidate independent of fast-path register allocation.
struct BoxTriangleEdgeClip
{
    MeshContact points[2];
    uint count;
    bool overlaps;
};

BoxTriangleEdgeClip collectBoxTriangleEdge(float3 v0, float3 v1, float3 q0, float3 q1, float2 uv0, float2 uv1, float hu, float hv,
                         float3 face, float allowedDistance, uint identity)
{
    BoxTriangleEdgeClip result = {};
    const float2 d = uv1 - uv0;
    float sMin = 0.0;
    float sMax = 1.0;
    if (abs(d.x) <= 1.0e-8)
    {
        if (abs(uv0.x) > hu + 1.0e-5)
            return result;
    }
    else
    {
        const float invDx = 1.0 / d.x;
        const float sx0 = (-hu - uv0.x) * invDx;
        const float sx1 = (hu - uv0.x) * invDx;
        sMin = max(sMin, min(sx0, sx1));
        sMax = min(sMax, max(sx0, sx1));
        if (sMin > sMax + 1.0e-6)
            return result;
    }
    if (abs(d.y) <= 1.0e-8)
    {
        if (abs(uv0.y) > hv + 1.0e-5)
            return result;
    }
    else
    {
        const float invDy = 1.0 / d.y;
        const float sy0 = (-hv - uv0.y) * invDy;
        const float sy1 = (hv - uv0.y) * invDy;
        sMin = max(sMin, min(sy0, sy1));
        sMax = min(sMax, max(sy0, sy1));
        if (sMin > sMax + 1.0e-6)
            return result;
    }
    const float s0 = clamp(sMin, 0.0, 1.0);
    {
        const float3 pTri = v0 + s0 * (v1 - v0);
        const float3 pBox = q0 + s0 * (q1 - q0);
        const float distance = dot(pBox - pTri, face);
        if (distance < allowedDistance)
            result.points[result.count++] = meshFaceContact(pTri, distance, face, identity);
    }
    const float s1 = clamp(sMax, 0.0, 1.0);
    if (s1 > s0 + 1.0e-5)
    {
        const float3 pTri = v0 + s1 * (v1 - v0);
        const float3 pBox = q0 + s1 * (q1 - q0);
        const float distance = dot(pBox - pTri, face);
        if (distance < allowedDistance)
            result.points[result.count++] = meshFaceContact(pTri, distance, face, identity);
    }
    result.overlaps = true;
    return result;
}

void emitFinalMeshContact(uint world, uint4 pair, uint index, MeshContact contact, CartesianFrame frame,
                          ContactMaterial material, uint maxContacts, bool predicts, inout bool emittedSupport)
{
    const float3 point = frame.position.xyz + rotatePoint(frame, contact.point);
    const ContactBasis basis = makeBasis(-rotatePoint(frame, contact.normal));
    const float padding = predicts ? max(0.0, contact.distance - (material.parameters.x + material.parameters.y) + 1.0e-6)
                                   : 0.0;
    writeContact(world, pair, index, contact.distance, point, basis, material, maxContacts, emittedSupport,
                 contact.subshape, padding);
}

MeshSpeculativeMotion resolveMeshMotion(uint base, uint4 pair, CartesianFrame target)
{
    uint rows, stride;
    meshSweepMotion.GetDimensions(rows, stride);
    if (rows == 1u || asint(pair.z) < -1 || asint(pair.w) >= 0 ||
        meshSweepMotion[base + pair.y].centerStatic.w == 0.0)
        return {};

    MeshSpeculativeMotion motion = meshSweepMotion[base + pair.x];
    if (motion.spinActive.w != 0.0)
    {
        motion.advanceRadius.xyz = inverseRotatePoint(target, motion.advanceRadius.xyz);
        motion.spinActive.xyz = inverseRotatePoint(target, motion.spinActive.xyz);
        motion.centerStatic.xyz = inverseRotatePoint(target, motion.centerStatic.xyz - target.position.xyz);
    }
    return motion;
}

// Select witnesses whose first-order motion (the same Jacobian used by AVBD)
// crosses the finite triangle. Publish the current gap so the normal row can
// limit only the crossing displacement and leave friction inactive.
void addMeshCrossingWitnesses(ConvexGeometry box, MeshSpeculativeMotion motion, float2 marginGap,
                              float3 a, float3 b, float3 c, uint identity, inout MeshManifold manifold)
{
    const float3 normal = normalize(cross(b - a, c - a));
    const float centerDistance = dot(box.frame.position.xyz - a, normal);
    const float extent = dot(abs(inverseRotatePoint(box.frame, normal)), box.shape.size.xyz);
    const float maximumClosing = -dot(normal, motion.advanceRadius.xyz) + motion.advanceRadius.w;
    if (centerDistance < 0.0 || centerDistance - extent - maximumClosing >= marginGap.x)
        return;

    const float band = marginGap.x + marginGap.y;
    for (uint corner = 0u; corner < 8u; ++corner)
    {
        const float3 signs = float3((corner & 1u) == 0u ? -1.0 : 1.0,
                                    (corner & 2u) == 0u ? -1.0 : 1.0,
                                    (corner & 4u) == 0u ? -1.0 : 1.0);
        const float3 point = box.frame.position.xyz + rotatePoint(box.frame, signs * box.shape.size.xyz);
        const float distance = dot(point - a, normal);
        if (distance < band || distance <= marginGap.x)
            continue;
        const float3 advance = motion.advanceRadius.xyz + cross(motion.spinActive.xyz, point - motion.centerStatic.xyz);
        const float closing = -dot(advance, normal);
        if (closing <= distance - marginGap.x)
            continue;

        const float3 hit = point + ((distance - marginGap.x) / closing) * advance - marginGap.x * normal;
        float3 weights;
        convexTriangleCoordinates(a, b, c, hit, weights);
        if (all(weights >= float3(-1.0e-5)))
            includeMeshContact(manifold, {point - 0.5 * distance * normal, distance, normal, identity});
    }
}

float boxTriEdgeCrossSep(float3 axis, float3 pA, float3 pB, float3 heExt)
{
    const float lenSq = dot(axis, axis);
    if (lenSq <= 1.0e-10)
        return -1.0e30;
    const float invLen = rsqrt(lenSq);
    const float projA = dot(pA, axis);
    const float projB = dot(pB, axis);
    const float r = dot(abs(axis), heExt);
    return max(min(projA, projB) - r, -r - max(projA, projB)) * invLen;
}

void includeNonFaceCrossSep(float3 axis, float sep, float3 localFace, inout float bestNonFaceSep)
{
    const float lenSq = dot(axis, axis);
    if (lenSq > 1.0e-10)
    {
        const float cosF = abs(dot(axis, localFace)) * rsqrt(lenSq);
        if (cosF < 0.999 && sep > bestNonFaceSep)
            bestNonFaceSep = sep;
    }
}

void segmentBoxClosestPoint(float3 p0, float3 p1, float3 he,
                            inout float3 bestTri, inout float3 bestBox, inout float bestDistSq)
{
    const float3 d = p1 - p0;
    float lo = 0.0;
    float hi = 1.0;
    const float3 c0 = clamp(p0, -he, he);
    const float3 diff0 = p0 - c0;
    const float d2_0 = dot(diff0, diff0);
    if (d2_0 < bestDistSq)
    {
        bestDistSq = d2_0;
        bestTri = p0;
        bestBox = c0;
    }
    const float3 c1 = clamp(p1, -he, he);
    const float3 diff1 = p1 - c1;
    const float d2_1 = dot(diff1, diff1);
    if (d2_1 < bestDistSq)
    {
        bestDistSq = d2_1;
        bestTri = p1;
        bestBox = c1;
    }
    const float g0 = dot(diff0, d);
    const float g1 = dot(diff1, d);
    if (g0 < 0.0 && g1 > 0.0)
    {
        float t = saturate(-g0 / max(g1 - g0, 1.0e-12));
        // Preserve the early exit as a loop. Unrolling this path produced invalid SPIR-V dominance.
        [loop]
        for (uint it = 0u; it < 8u; ++it)
        {
            const float3 p = p0 + t * d;
            const float3 c = clamp(p, -he, he);
            const float3 diff = p - c;
            const float d2 = dot(diff, diff);
            if (d2 < bestDistSq)
            {
                bestDistSq = d2;
                bestTri = p;
                bestBox = c;
            }
            const float g = dot(diff, d);
            if (abs(g) <= 1.0e-10)
                break;
            if (g < 0.0)
                lo = t;
            else
                hi = t;
            const float3 mask = float3(abs(p.x) > he.x ? 1.0 : 0.0,
                                       abs(p.y) > he.y ? 1.0 : 0.0,
                                       abs(p.z) > he.z ? 1.0 : 0.0);
            const float slope = dot(d * d, mask);
            const float newton = slope > 1.0e-12 ? (t - g / slope) : 0.5 * (lo + hi);
            t = (newton > lo && newton < hi) ? newton : 0.5 * (lo + hi);
        }
    }
}

static const uint MeshTeamWidth = 8u;
static const uint MeshTeamsPerGroup = ConvexCollisionThreads / MeshTeamWidth;
static const uint MeshTriangleContacts = 10u;
groupshared uint4 meshTeamPoints[ConvexCollisionThreads * MeshTriangleContacts];
groupshared uint4 meshTeamNormals[ConvexCollisionThreads * MeshTriangleContacts];

void appendMeshTeamContact(uint lane, inout uint count, MeshContact contact)
{
    const uint index = count++ * ConvexCollisionThreads + lane;
    meshTeamPoints[index] = asuint(float4(contact.point, contact.distance));
    meshTeamNormals[index] = uint4(asuint(contact.normal), contact.subshape);
}

bool clipBoxTriangleEdgeToTeam(float3 v0, float3 v1, float3 q0, float3 q1, float2 uv0, float2 uv1, float hu, float hv,
                         float3 face, float allowedDistance, uint identity,
                         uint lane, inout uint rawCount)
{
    const BoxTriangleEdgeClip result =
        collectBoxTriangleEdge(v0, v1, q0, q1, uv0, uv1, hu, hv, face, allowedDistance, identity);
    for (uint i = 0; i < result.count; ++i)
        appendMeshTeamContact(lane, rawCount, result.points[i]);
    return result.overlaps;
}

void collideMeshTriangle(uint world, ConvexGeometry shape, uint2 hullTopology, float3 a, float3 b, float3 c,
                          uint edges, uint identity, ContactMaterial material, uint4 options,
                          ConvexPolytope workspace, uint lane, inout uint rawCount)
{
    const float3 face = normalize(cross(b - a, c - a));
    const float centerDist = dot(face, shape.frame.position.xyz - a);
    bool centerEmbedded = false;
    if (centerDist < 0.0)
    {
        float3 centerWeights;
        convexTriangleCoordinates(a, b, c, shape.frame.position.xyz, centerWeights);
        if (any(centerWeights < float3(-1.0e-3)))
            return;
        ConvexGeometry worldShape = shape;
        worldShape.margin = material.parameters.x;
        const float frontHeight = dot(convexSupport(worldShape, face, convexModel).point - a, face);
        if (frontHeight <= max(0.005, -0.25 * centerDist))
            return;
        centerEmbedded = true;
    }
    const float allowedDistance = material.parameters.x + material.parameters.y;
    if (shape.shape.type.x == GeomSphere)
    {
        const float3 center = shape.frame.position.xyz;
        float3 vertices[3] = {a - center, b - center, c - center};
        const float3 weights = projectConvexTriangle(vertices);
        const float3 witness = weights.x * a + weights.y * b + weights.z * c;
        const float3 delta = center - witness;
        const float length2 = dot(delta, delta);
        const float radius = shape.shape.size.x;
        const float distance = (centerEmbedded ? -sqrt(length2) : sqrt(length2)) - radius;
        if (distance >= allowedDistance)
            return;
        const float3 normal = centerEmbedded
                                  ? face
                                  : meshContactNormal(a, b, c, witness, length2 > 0.0 ? normalize(delta) : face,
                                                      face, edges);
        const float3 point = 0.5 * (witness + center - radius * normal);
        appendMeshTeamContact(lane, rawCount, {point, dot(delta, normal) - radius, normal, identity});
        return;
    }

    const float margin = material.parameters.x;
    if (!centerEmbedded)
    {
        if (shape.shape.type.x == GeomBox)
        {
            const float3 he = shape.shape.size.xyz;
            const float boxBevel = 0.5 * shape.margin;
            const float3 localFace = inverseRotatePoint(shape.frame, face);
            const float3 absLF = abs(localFace);
            const float minUninflatedPlane = centerDist - dot(absLF, he) - boxBevel;
            if (minUninflatedPlane - margin >= material.parameters.y + 1.0e-5)
                return;
            if (2.0 * centerDist - minUninflatedPlane + margin <= -material.parameters.y - 1.0e-5)
                return;

            const float sepLimit = margin + material.parameters.y + 1.0e-4;
            const float3 heExt = he + float3(boxBevel);
            const float3 v0 = inverseRotatePoint(shape.frame, a - shape.frame.position.xyz);
            const float3 v1 = inverseRotatePoint(shape.frame, b - shape.frame.position.xyz);
            const float3 v2 = inverseRotatePoint(shape.frame, c - shape.frame.position.xyz);
            const float3 triMin = min(v0, min(v1, v2));
            const float3 triMax = max(v0, max(v1, v2));
            const float3 sepBox = max(triMin - heExt, -heExt - triMax);
            if (max(sepBox.x, max(sepBox.y, sepBox.z)) >= sepLimit)
                return;

            // Exact plane-slice sub-box B_cap: any box point outside [capMin, capMax] has height >= sepLimit.
            const float deltaCap = max(sepLimit - minUninflatedPlane, 0.0);
            const float3 capSpan = min(2.0 * heExt, deltaCap / max(absLF, float3(1.0e-6)));
            const float3 capMin = float3(localFace.x >= 0.0 ? -heExt.x : (heExt.x - capSpan.x),
                                         localFace.y >= 0.0 ? -heExt.y : (heExt.y - capSpan.y),
                                         localFace.z >= 0.0 ? -heExt.z : (heExt.z - capSpan.z));
            const float3 capMax = float3(localFace.x >= 0.0 ? (-heExt.x + capSpan.x) : heExt.x,
                                         localFace.y >= 0.0 ? (-heExt.y + capSpan.y) : heExt.y,
                                         localFace.z >= 0.0 ? (-heExt.z + capSpan.z) : heExt.z);
            if (any(triMin - capMax >= float3(sepLimit)) || any(capMin - triMax >= float3(sepLimit)))
                return;

            const float3 le0 = v1 - v0;
            const float3 le1 = v2 - v1;
            const float3 le2 = v0 - v2;
            const float lenSq0 = dot(le0, le0);
            const float lenSq1 = dot(le1, le1);
            const float lenSq2 = dot(le2, le2);
            if (lenSq0 > 1.0e-12 && lenSq1 > 1.0e-12 && lenSq2 > 1.0e-12)
            {
                const float3 lin0 = cross(localFace, le0) * rsqrt(lenSq0);
                const float3 lin1 = cross(localFace, le1) * rsqrt(lenSq1);
                const float3 lin2 = cross(localFace, le2) * rsqrt(lenSq2);
                const float3 capCenter = 0.5 * (capMin + capMax);
                const float3 capHalf = 0.5 * (capMax - capMin);
                if (dot(capCenter - v0, lin0) + dot(abs(lin0), capHalf) <= -sepLimit ||
                    dot(capCenter - v1, lin1) + dot(abs(lin1), capHalf) <= -sepLimit ||
                    dot(capCenter - v2, lin2) + dot(abs(lin2), capHalf) <= -sepLimit)
                    return;

                // Exact 9 box-edge x triangle-edge SAT axes (completing all 13 polyhedral SAT axes).
                const float3 ax00 = float3(0.0, -le0.z, le0.y);
                const float3 ax10 = float3(le0.z, 0.0, -le0.x);
                const float3 ax20 = float3(-le0.y, le0.x, 0.0);
                const float s00 = boxTriEdgeCrossSep(ax00, v0, v2, heExt);
                const float s10 = boxTriEdgeCrossSep(ax10, v0, v2, heExt);
                const float s20 = boxTriEdgeCrossSep(ax20, v0, v2, heExt);
                if (max(s00, max(s10, s20)) >= sepLimit)
                    return;

                const float3 ax01 = float3(0.0, -le1.z, le1.y);
                const float3 ax11 = float3(le1.z, 0.0, -le1.x);
                const float3 ax21 = float3(-le1.y, le1.x, 0.0);
                const float s01 = boxTriEdgeCrossSep(ax01, v1, v0, heExt);
                const float s11 = boxTriEdgeCrossSep(ax11, v1, v0, heExt);
                const float s21 = boxTriEdgeCrossSep(ax21, v1, v0, heExt);
                if (max(s01, max(s11, s21)) >= sepLimit)
                    return;

                const float3 ax02 = float3(0.0, -le2.z, le2.y);
                const float3 ax12 = float3(le2.z, 0.0, -le2.x);
                const float3 ax22 = float3(-le2.y, le2.x, 0.0);
                const float s02 = boxTriEdgeCrossSep(ax02, v2, v1, heExt);
                const float s12 = boxTriEdgeCrossSep(ax12, v2, v1, heExt);
                const float s22 = boxTriEdgeCrossSep(ax22, v2, v1, heExt);
                if (max(s02, max(s12, s22)) >= sepLimit)
                    return;

                if (centerDist >= 0.0 && boxBevel == 0.0)
                {
                    float bestNonFaceSep = -1.0e30;
                    if (edges != 0u)
                    {
                        if (absLF.x < 0.999)
                            bestNonFaceSep = max(bestNonFaceSep, sepBox.x);
                        if (absLF.y < 0.999)
                            bestNonFaceSep = max(bestNonFaceSep, sepBox.y);
                        if (absLF.z < 0.999)
                            bestNonFaceSep = max(bestNonFaceSep, sepBox.z);
                        if ((edges & 1u) != 0u)
                        {
                            bestNonFaceSep = max(bestNonFaceSep, -(dot(-v0, lin0) + dot(abs(lin0), heExt)));
                            includeNonFaceCrossSep(ax00, s00, localFace, bestNonFaceSep);
                            includeNonFaceCrossSep(ax10, s10, localFace, bestNonFaceSep);
                            includeNonFaceCrossSep(ax20, s20, localFace, bestNonFaceSep);
                        }
                        if ((edges & 2u) != 0u)
                        {
                            bestNonFaceSep = max(bestNonFaceSep, -(dot(-v1, lin1) + dot(abs(lin1), heExt)));
                            includeNonFaceCrossSep(ax01, s01, localFace, bestNonFaceSep);
                            includeNonFaceCrossSep(ax11, s11, localFace, bestNonFaceSep);
                            includeNonFaceCrossSep(ax21, s21, localFace, bestNonFaceSep);
                        }
                        if ((edges & 4u) != 0u)
                        {
                            bestNonFaceSep = max(bestNonFaceSep, -(dot(-v2, lin2) + dot(abs(lin2), heExt)));
                            includeNonFaceCrossSep(ax02, s02, localFace, bestNonFaceSep);
                            includeNonFaceCrossSep(ax12, s12, localFace, bestNonFaceSep);
                            includeNonFaceCrossSep(ax22, s22, localFace, bestNonFaceSep);
                        }
                    }

                    const uint domAxis = (absLF.x >= absLF.y && absLF.x >= absLF.z)
                                             ? 0u
                                             : ((absLF.y >= absLF.z) ? 1u : 2u);
                    const float cosAlign = domAxis == 0u ? absLF.x : (domAxis == 1u ? absLF.y : absLF.z);
                    const float3 deepLocal = float3(localFace.x >= 0.0 ? -he.x : he.x,
                                                    localFace.y >= 0.0 ? -he.y : he.y,
                                                    localFace.z >= 0.0 ? -he.z : he.z);
                    const float deepH = minUninflatedPlane;
                    const float3 deepProj = deepLocal - deepH * localFace;
                    const float in0 = dot(deepProj - v0, lin0);
                    const float in1 = dot(deepProj - v1, lin1);
                    const float in2 = dot(deepProj - v2, lin2);
                    const bool deepInsideActive = ((edges & 1u) == 0u || in0 >= 0.0) &&
                                                  ((edges & 2u) == 0u || in1 >= 0.0) &&
                                                  ((edges & 4u) == 0u || in2 >= 0.0);
                    const bool faceMtvPenetrating = deepH < 0.0 && deepH >= bestNonFaceSep + 1.0e-4;

                    if (cosAlign > ConvexFaceTolerance &&
                        (faceMtvPenetrating || (deepH >= 0.0 && (cosAlign > 0.9999 || deepInsideActive))))
                    {
                        const float hd = domAxis == 0u ? he.x : (domAxis == 1u ? he.y : he.z);
                        const float domLF = domAxis == 0u ? localFace.x : (domAxis == 1u ? localFace.y : localFace.z);
                        const float domSign = domLF >= 0.0 ? -1.0 : 1.0;
                        const float3 nB = frameAxis(shape.frame, domAxis) * domSign;
                        const uint uAxis = domAxis == 0u ? 1u : (domAxis == 1u ? 2u : 0u);
                        const uint vAxis = domAxis == 0u ? 2u : (domAxis == 1u ? 0u : 1u);
                        const float hu = domAxis == 0u ? he.y : (domAxis == 1u ? he.z : he.x);
                        const float hv = domAxis == 0u ? he.z : (domAxis == 1u ? he.x : he.y);
                        const float3 uVec = frameAxis(shape.frame, uAxis);
                        const float3 vVec = frameAxis(shape.frame, vAxis);
                        const float3 faceCenter = shape.frame.position.xyz + hd * nB;
                        bool anyOverlap = false;
                        [ForceUnroll]
                        for (uint cIdx = 0u; cIdx < 4u; ++cIdx)
                        {
                            const float su = (cIdx == 1u || cIdx == 2u) ? 1.0 : -1.0;
                            const float sv = (cIdx >= 2u) ? 1.0 : -1.0;
                            const float3 localCorner =
                                domAxis == 0u
                                    ? float3(domSign * he.x, su * he.y, sv * he.z)
                                    : (domAxis == 1u ? float3(sv * he.x, domSign * he.y, su * he.z)
                                                     : float3(su * he.x, sv * he.y, domSign * he.z));
                            const float h = centerDist + dot(localCorner, localFace);
                            const float3 localProj = localCorner - h * localFace;
                            if (dot(localProj - v0, lin0) >= -1.0e-5 &&
                                dot(localProj - v1, lin1) >= -1.0e-5 &&
                                dot(localProj - v2, lin2) >= -1.0e-5)
                            {
                                anyOverlap = true;
                                if (h < allowedDistance)
                                {
                                    const float3 cornerWorld = faceCenter + (su * hu) * uVec + (sv * hv) * vVec;
                                    const float3 projected = cornerWorld - h * face;
                                    appendMeshTeamContact(lane, rawCount, meshFaceContact(projected, h, face, identity));
                                }
                            }
                        }
                        const float invCos = 1.0 / cosAlign;
                        const float3 qa = a + (dot(a - faceCenter, nB) * invCos) * face;
                        const float3 qb = b + (dot(b - faceCenter, nB) * invCos) * face;
                        const float3 qc = c + (dot(c - faceCenter, nB) * invCos) * face;
                        const float2 uva = float2(dot(qa - faceCenter, uVec), dot(qa - faceCenter, vVec));
                        const float2 uvb = float2(dot(qb - faceCenter, uVec), dot(qb - faceCenter, vVec));
                        const float2 uvc = float2(dot(qc - faceCenter, uVec), dot(qc - faceCenter, vVec));
                        anyOverlap = clipBoxTriangleEdgeToTeam(a, b, qa, qb, uva, uvb, hu, hv, face,
                                                               allowedDistance, identity, lane, rawCount) || anyOverlap;
                        anyOverlap = clipBoxTriangleEdgeToTeam(b, c, qb, qc, uvb, uvc, hu, hv, face,
                                                               allowedDistance, identity, lane, rawCount) || anyOverlap;
                        anyOverlap = clipBoxTriangleEdgeToTeam(c, a, qc, qa, uvc, uva, hu, hv, face,
                                                               allowedDistance, identity, lane, rawCount) || anyOverlap;
                        if (anyOverlap)
                            return;
                    }
                    else if (cosAlign <= ConvexFaceTolerance)
                    {
                        const float3 hDelta = he * absLF;
                        uint minAxis = 0u;
                        uint midAxis = 1u;
                        if (hDelta.y < hDelta.x)
                        {
                            minAxis = 1u;
                            midAxis = 0u;
                        }
                        const float curMin = minAxis == 0u ? hDelta.x : hDelta.y;
                        const float curMid = midAxis == 0u ? hDelta.x : hDelta.y;
                        if (hDelta.z < curMin)
                        {
                            midAxis = minAxis;
                            minAxis = 2u;
                        }
                        else if (hDelta.z < curMid)
                        {
                            midAxis = 2u;
                        }
                        const float secondH = deepH + 2.0 * (minAxis == 0u ? hDelta.x : (minAxis == 1u ? hDelta.y : hDelta.z));
                        const float minAbsLF = min(absLF.x, min(absLF.y, absLF.z));
                        const bool deepStrictlyInside = in0 >= 1.0e-4 && in1 >= 1.0e-4 && in2 >= 1.0e-4;

                        if (minAbsLF >= ConvexEdgeTolerance &&
                            (faceMtvPenetrating || deepH >= 0.0) &&
                            deepStrictlyInside)
                        {
                            if (deepH < allowedDistance)
                            {
                                const float3 deepWorld = shape.frame.position.xyz + rotatePoint(shape.frame, deepLocal);
                                appendMeshTeamContact(lane, rawCount, {deepWorld - 0.5 * deepH * face, deepH, face, identity});
                            }
                            return;
                        }
                        if (minAbsLF < ConvexEdgeTolerance &&
                            (faceMtvPenetrating || (deepH >= 0.0 && (edges == 0u || deepStrictlyInside))))
                        {
                            const float3 secondLocal =
                                minAxis == 0u ? float3(-deepLocal.x, deepLocal.y, deepLocal.z)
                                              : (minAxis == 1u ? float3(deepLocal.x, -deepLocal.y, deepLocal.z)
                                                               : float3(deepLocal.x, deepLocal.y, -deepLocal.z));
                            const float3 secondProj = secondLocal - secondH * localFace;
                            const float3 segD = secondProj - deepProj;
                            float tLo = 0.0;
                            float tHi = 1.0;
                            const float b0 = dot(segD, lin0);
                            if (abs(b0) <= 1.0e-8) { if (in0 < 1.0e-4) tLo = 2.0; }
                            else if (b0 > 0.0) tLo = max(tLo, (1.0e-4 - in0) / b0);
                            else tHi = min(tHi, (1.0e-4 - in0) / b0);

                            const float b1 = dot(segD, lin1);
                            if (abs(b1) <= 1.0e-8) { if (in1 < 1.0e-4) tLo = 2.0; }
                            else if (b1 > 0.0) tLo = max(tLo, (1.0e-4 - in1) / b1);
                            else tHi = min(tHi, (1.0e-4 - in1) / b1);

                            const float b2 = dot(segD, lin2);
                            if (abs(b2) <= 1.0e-8) { if (in2 < 1.0e-4) tLo = 2.0; }
                            else if (b2 > 0.0) tLo = max(tLo, (1.0e-4 - in2) / b2);
                            else tHi = min(tHi, (1.0e-4 - in2) / b2);

                            if (tLo <= tHi)
                            {
                                const float h0 = lerp(deepH, secondH, tLo);
                                if (h0 < allowedDistance)
                                {
                                    const float3 p0Local = lerp(deepLocal, secondLocal, tLo);
                                    const float3 p0World = shape.frame.position.xyz + rotatePoint(shape.frame, p0Local);
                                    appendMeshTeamContact(lane, rawCount, {p0World - 0.5 * h0 * face, h0, face, identity});
                                }
                                if (tHi > tLo + 1.0e-4)
                                {
                                    const float h1 = lerp(deepH, secondH, tHi);
                                    if (h1 < allowedDistance)
                                    {
                                        const float3 p1Local = lerp(deepLocal, secondLocal, tHi);
                                        const float3 p1World = shape.frame.position.xyz + rotatePoint(shape.frame, p1Local);
                                        appendMeshTeamContact(lane, rawCount, {p1World - 0.5 * h1 * face, h1, face, identity});
                                    }
                                }
                                return;
                            }
                        }
                    }

                    const float maxEdgeSep = max(max(s00, max(s10, s20)),
                                                 max(max(s01, max(s11, s21)), max(s02, max(s12, s22))));
                    const float sepInAll = max(-(dot(-v0, lin0) + dot(abs(lin0), he)),
                                               max(-(dot(-v1, lin1) + dot(abs(lin1), he)),
                                                   -(dot(-v2, lin2) + dot(abs(lin2), he))));
                    const float maxSatSep = max(max(minUninflatedPlane, max(sepBox.x, max(sepBox.y, sepBox.z))),
                                                max(sepInAll, maxEdgeSep));
                    const float distTol = max(asfloat(options.x), 1.0e-5);
                    if (maxSatSep > distTol)
                    {
                        float bestDistSq = 1.0e30;
                        float3 bestTri = v0;
                        float3 bestBox = float3(0.0);
                        if (deepH > 0.0 && in0 >= 0.0 && in1 >= 0.0 && in2 >= 0.0)
                        {
                            bestDistSq = deepH * deepH;
                            bestTri = deepProj;
                            bestBox = deepLocal;
                        }
                        segmentBoxClosestPoint(v0, v1, he, bestTri, bestBox, bestDistSq);
                        segmentBoxClosestPoint(v1, v2, he, bestTri, bestBox, bestDistSq);
                        segmentBoxClosestPoint(v2, v0, he, bestTri, bestBox, bestDistSq);
                        const float dist = sqrt(bestDistSq);
                        if (dist > distTol)
                        {
                            if (dist < allowedDistance)
                            {
                                const float3 wTri = shape.frame.position.xyz + rotatePoint(shape.frame, bestTri);
                                const float3 wBox = shape.frame.position.xyz + rotatePoint(shape.frame, bestBox);
                                const float3 axis = (wBox - wTri) / dist;
                                const float3 normal =
                                    meshContactNormal(a, b, c, wTri + (0.5 * margin) * axis, axis, face, edges);
                                if (dot(normal, face) >= -asfloat(options.x))
                                {
                                    const float signedDistance =
                                        (dist - margin) * max(dot(axis, normal), 0.0) + margin;
                                    if (signedDistance < allowedDistance)
                                        appendMeshTeamContact(
                                            lane, rawCount, {0.5 * (wTri + wBox), signedDistance, normal, identity});
                                }
                            }
                            return;
                        }
                    }
                }
            }
        }
        else
        {
            const float minUninflatedPlane = dot(convexSupport(shape, -face, convexModel).point - a, face);
            if (minUninflatedPlane - margin >= material.parameters.y + 1.0e-5)
                return;
        }
    }

    const float3 origin = a;
    const CartesianFrame triangleFrame = {float4((b + c - 2.0 * a) / 3.0, 0.0), float4(0.0),
                                          float4(b - a, 0.0), float4(c - a, 0.0)};
    const CollisionShape triangleShape = {float4(0.0), uint4(GeomTriangle, 0, 0, 0)};
    ConvexGeometry triangle = {triangleFrame, triangleShape, margin, -1};
    shape.frame.position.xyz -= origin;
    shape.margin = margin;
    const float tolerance = asfloat(options.x);
    bool overlap;
    const ConvexDistance seed = convexDistancePhase<true>(triangle, shape, tolerance, material.parameters.y, options.y,
                                                    convexModel, overlap);
    ConvexPenetration result = {seed.first, seed.second, seed.distance, NoIndex, 0};
    if (overlap)
        result = expandConvexPenetration<true>(seed, triangle, shape, tolerance, options.z, workspace, convexModel,
                                         convexScratch, convexHorizon);
    if (result.status >= EpaCapacity)
        convexStatus[world].or(1u << result.status);
    if (!centerEmbedded && result.distance >= material.parameters.y)
        return;

    const float direction = result.distance <= 0.0 ? 1.0 : -1.0;
    const float3 delta = direction * (result.first - result.second);
    float3 axis = dot(delta, delta) > 0.0 ? normalize(delta) : face;
    const float3 normal = centerEmbedded ? face : meshContactNormal(a, b, c, result.first + origin, axis, face, edges);
    if (dot(normal, face) < -tolerance)
        return;

    const bool recoverFace = centerEmbedded || (overlap && dot(axis, normal) <= 0.99985);
    const bool clipFaces = (recoverFace || result.face != NoIndex) &&
                           (convexFaceGeometry(shape.shape.type.x) || shape.shape.type.x == GeomCapsule);
    ConvexManifold clipped;
    ConvexSimplexVertex support[3];
    float3 witnessA = result.first;
    float3 witnessB = result.second;
    if (recoverFace)
    {
        // Center dipped below a front-facing triangle or EPA selected an inactive internal edge;
        // recover the manifold along the outward triangle face.
        axis = normal;
        const ConvexSupportPoint deepest = convexSupport(shape, -normal, convexModel);
        float3 deepWeights;
        convexTriangleCoordinates(float3(0.0), triangle.frame.row1.xyz, triangle.frame.row2.xyz, deepest.point,
                                  deepWeights);
        const bool deepInside = all(deepWeights >= float3(-1.0e-4));
        const float deepSep = dot(deepest.point, normal) - 0.5 * margin;
        const float witnessSep = centerEmbedded ? min(0.0, deepSep) : min(0.0, dot(result.second - result.first, normal));
        const float fallbackSep = deepInside ? min(0.0, deepSep) : witnessSep;
        const float3 fallbackPoint = deepInside
                                         ? (deepest.point - 0.5 * fallbackSep * normal)
                                         : (centerEmbedded
                                                ? (shape.frame.position.xyz - (centerDist + 0.5 * fallbackSep) * normal)
                                                : 0.5 * (result.first + result.second));
        clipped.points[0] = float4(fallbackPoint, fallbackSep);
        clipped.direction = -min(fallbackSep, -1.0e-4) * normal;
        clipped.count = 1;
        clipped.status = 0;
        if (clipFaces)
        {
            for (uint j = 0; j < 3; ++j)
            {
                const float3 triV = triangleVertex(triangle.frame, j) + 0.5 * margin * normal;
                support[j] = {triV, deepest.point, int2(int(j), deepest.vertex)};
            }
            witnessA = deepest.point - min(deepSep, -1.0e-4) * normal;
            witnessB = deepest.point;
        }
    }
    else
    {
        clipped.points[0] = float4(0.5 * (result.first + result.second), result.distance);
        clipped.direction = result.first - result.second;
        clipped.count = 1;
        clipped.status = 0;
        if (clipFaces)
        {
            const uint3 vertices = unpackEpaFace(convexScratch[workspace.faceBase + result.face].w);
            for (uint j = 0; j < 3; ++j)
                support[j] = loadEpaVertex(workspace, vertices[j], convexScratch);
        }
    }
    if (clipFaces)
        buildConvexManifold(clipped, support, triangle, shape, witnessA, witnessB, uint2(NoIndex),
                            hullTopology, workspace.faceBase + workspace.faceCapacity, options.w,
                            convexModel, convexScratch);
    if (clipped.status != 0)
        convexStatus[world].or(1u << clipped.status);
    for (uint j = 0; j < clipped.count; ++j)
    {
        const float4 point = clipped.points[j];
        const float signedDistance = point.w * max(dot(axis, normal), 0.0) + margin;
        if (signedDistance < allowedDistance)
            appendMeshTeamContact(lane, rawCount, {point.xyz + origin, signedDistance, normal, identity});
    }
}

struct MeshTeamPair
{
    CartesianFrame frame;
    ConvexGeometry shape;
    ContactMaterial material;
    MeshSpeculativeMotion motion;
    TriangleMeshTree tree;
    uint2 hullTopology;
    float3 lower;
    float3 upper;
};

MeshTeamPair prepareMeshTeamPair(CollisionCandidate candidate, CollisionShape other, CollisionShape mesh,
                                uint4 settings)
{
    const uint4 pair = candidate.pair();
    const uint world = candidate.world;
    const uint base = world * settings.x;
    const CartesianFrame frame = geometryFrames[base + pair.y];
    const ConvexGeometry shape = {relativeCollisionFrame(frame, geometryFrames[base + pair.x]), other, 0.0, -1};
    const ContactMaterial material = resolveMaterial(world, pair, settings.x, contactSettings[1].w);
    const float inflate = material.parameters.x + material.parameters.y;
    float3 upper;
    float3 lower;
    const uint kind = other.type.x;
    if (kind == GeomSphere || kind == GeomBox || kind == GeomCapsule || kind == GeomCylinder)
    {
        float3 halfExt;
        if (kind == GeomSphere)
            halfExt = float3(other.size.x);
        else if (kind == GeomBox)
            halfExt = float3(dot(abs(shape.frame.row0.xyz), other.size.xyz),
                             dot(abs(shape.frame.row1.xyz), other.size.xyz),
                             dot(abs(shape.frame.row2.xyz), other.size.xyz));
        else if (kind == GeomCapsule)
            halfExt = abs(frameAxis(shape.frame, 2)) * other.size.y + other.size.x;
        else
            halfExt = abs(frameAxis(shape.frame, 2)) * other.size.y +
                      float3(length(shape.frame.row0.xy), length(shape.frame.row1.xy), length(shape.frame.row2.xy)) *
                          other.size.x;
        upper = shape.frame.position.xyz + halfExt + inflate;
        lower = shape.frame.position.xyz - halfExt - inflate;
    }
    else
    {
        const float3 x = float3(1, 0, 0), y = float3(0, 1, 0), z = float3(0, 0, 1);
        upper = float3(convexSupport(shape, x, convexModel).point.x,
                       convexSupport(shape, y, convexModel).point.y,
                       convexSupport(shape, z, convexModel).point.z) + inflate;
        lower = float3(convexSupport(shape, -x, convexModel).point.x,
                       convexSupport(shape, -y, convexModel).point.y,
                       convexSupport(shape, -z, convexModel).point.z) - inflate;
    }
    const uint2 hullTopology = other.type.x == GeomMesh ? convexTopology(convexModel, uint(other.size.x)).xy : uint2(NoIndex);
    const TriangleMeshTree tree = triangleMeshTree(convexModel, mesh);
    const MeshSpeculativeMotion motion = resolveMeshMotion(base, pair, frame);
    lower += min(motion.advanceRadius.xyz, float3(0.0)) - motion.advanceRadius.w;
    upper += max(motion.advanceRadius.xyz, float3(0.0)) + motion.advanceRadius.w;
    return {frame, shape, material, motion, tree, hullTopology, lower, upper};
}

struct MeshTeamCursor
{
    uint node;
    uint face;
    uint end;
};

groupshared uint meshTeamFaces[ConvexCollisionThreads];
groupshared uint meshTeamFaceCounts[MeshTeamsPerGroup];
groupshared uint meshTeamContactCounts[ConvexCollisionThreads];
groupshared MeshManifold meshTeamManifolds[MeshTeamsPerGroup];
groupshared uint meshTeamUniform;

uint meshTeamBroadcast(uint value, uint lane)
{
    if (lane == 0u)
        meshTeamUniform = value;
    GroupMemoryBarrierWithGroupSync();
    const uint result = workgroupUniformLoad(meshTeamUniform);
    GroupMemoryBarrierWithGroupSync();
    return result;
}

uint fillMeshTeamFaces(MeshTeamPair work, uint firstLane, uint capacity, inout MeshTeamCursor cursor)
{
    const TriangleMeshTree tree = work.tree;
    uint count = 0u;
    while (count < capacity)
    {
        if (cursor.face < cursor.end)
        {
            const uint i = cursor.face++;
            const uint4 triangle = convexModel[tree.faceBase + i];
            const float3 a = convexVertex(convexModel, triangle.x);
            const float3 b = convexVertex(convexModel, triangle.y);
            const float3 c = convexVertex(convexModel, triangle.z);
            if (any(work.upper < min(a, min(b, c))) || any(work.lower > max(a, max(b, c))))
                continue;
            meshTeamFaces[firstLane + count++] = i;
        }
        else
        {
            if (cursor.node == tree.nodeCount)
                break;
            const uint address = tree.nodeBase + 2u * cursor.node;
            const uint4 lo = convexModel[address];
            const uint4 hi = convexModel[address + 1u];
            const bool overlaps = all(work.upper >= asfloat(lo.xyz)) && all(work.lower <= asfloat(hi.xyz));
            if ((hi.w & MeshBvhLeaf) == 0u)
                cursor.node = overlaps ? lo.w : hi.w;
            else
            {
                if (overlaps)
                {
                    cursor.face = lo.w;
                    cursor.end = lo.w + (hi.w & ~MeshBvhLeaf);
                }
                ++cursor.node;
            }
        }
    }
    return count;
}

// Pair count followed by the three indirect dispatch dimensions.
[[vk::binding(14, 0)]] RWStructuredBuffer<Atomic<uint>> meshFallbackWork;
[[vk::binding(15, 0)]] RWStructuredBuffer<uint> meshFallbackPairs;
[[vk::binding(17, 0)]] StructuredBuffer<uint> meshFallbackCountRead;
[[vk::binding(18, 0)]] StructuredBuffer<uint> meshFallbackPairsRead;

void updateBoxFaceMtv(uint axisIdx, float3 v0, float3 v1, float3 v2, float3 he,
                      inout float bestSep, inout float3 bestLocalAxis,
                      inout float3 bestTri, inout float3 bestBox)
{
    const float p0 = axisIdx == 0u ? v0.x : (axisIdx == 1u ? v0.y : v0.z);
    const float p1 = axisIdx == 0u ? v1.x : (axisIdx == 1u ? v1.y : v1.z);
    const float p2 = axisIdx == 0u ? v2.x : (axisIdx == 1u ? v2.y : v2.z);
    const float h = axisIdx == 0u ? he.x : (axisIdx == 1u ? he.y : he.z);
    const float sepNeg = min(p0, min(p1, p2)) - h;
    const float sepPos = -h - max(p0, max(p1, p2));
    const bool useNeg = sepNeg >= sepPos;
    const float sep = useNeg ? sepNeg : sepPos;
    if (sep > bestSep)
    {
        bestSep = sep;
        const float s = useNeg ? -1.0 : 1.0;
        bestLocalAxis = axisIdx == 0u ? float3(s, 0.0, 0.0)
                                      : (axisIdx == 1u ? float3(0.0, s, 0.0) : float3(0.0, 0.0, s));
        float3 vBest = v0;
        float bestProj = s * p0;
        if (s * p1 > bestProj)
        {
            bestProj = s * p1;
            vBest = v1;
        }
        if (s * p2 > bestProj)
            vBest = v2;
        bestTri = vBest;
        bestBox = clamp(vBest, -he, he);
        if (axisIdx == 0u)
            bestBox.x = -s * he.x;
        else if (axisIdx == 1u)
            bestBox.y = -s * he.y;
        else
            bestBox.z = -s * he.z;
    }
}

void updateEdgeCrossMtv(uint boxAxis, float3 rawAxis, float3 e0, float3 e1, float3 vOpp, float3 he,
                        inout float bestSep, inout float3 bestLocalAxis,
                        inout float3 bestTri, inout float3 bestBox)
{
    const float lenSq = dot(rawAxis, rawAxis);
    if (lenSq <= 1.0e-10)
        return;
    const float invLen = rsqrt(lenSq);
    const float projA = dot(e0, rawAxis);
    const float projB = dot(vOpp, rawAxis);
    const float r = dot(abs(rawAxis), he);
    const float sepNeg = (min(projA, projB) - r) * invLen;
    const float sepPos = (-r - max(projA, projB)) * invLen;
    const bool useNeg = sepNeg >= sepPos;
    const float sep = useNeg ? sepNeg : sepPos;
    if (sep > bestSep)
    {
        bestSep = sep;
        const float3 u = (useNeg ? -invLen : invLen) * rawAxis;
        bestLocalAxis = u;
        const float3 eVec = boxAxis == 0u ? float3(1.0, 0.0, 0.0)
                                          : (boxAxis == 1u ? float3(0.0, 1.0, 0.0) : float3(0.0, 0.0, 1.0));
        float3 q0 = float3(u.x >= 0.0 ? -he.x : he.x,
                           u.y >= 0.0 ? -he.y : he.y,
                           u.z >= 0.0 ? -he.z : he.z);
        if (boxAxis == 0u)
            q0.x = 0.0;
        else if (boxAxis == 1u)
            q0.y = 0.0;
        else
            q0.z = 0.0;
        const float3 dT = e1 - e0;
        const float e0c = boxAxis == 0u ? e0.x : (boxAxis == 1u ? e0.y : e0.z);
        const float dc = boxAxis == 0u ? dT.x : (boxAxis == 1u ? dT.y : dT.z);
        const float hc = boxAxis == 0u ? he.x : (boxAxis == 1u ? he.y : he.z);
        float tLo = 0.0;
        float tHi = 1.0;
        if (abs(dc) > 1.0e-8)
        {
            const float tx0 = (-hc - e0c) / dc;
            const float tx1 = (hc - e0c) / dc;
            tLo = max(0.0, min(tx0, tx1));
            tHi = min(1.0, max(tx0, tx1));
        }
        const float3 nCross = cross(u, eVec);
        const float denom = dot(dT, nCross);
        const float tRaw = abs(denom) > 1.0e-10 ? (-dot(e0 - q0, nCross) / denom) : 0.5;
        const float t = tLo <= tHi ? clamp(tRaw, tLo, tHi) : saturate(tRaw);
        const float3 pTri = e0 + t * dT;
        bestTri = pTri;
        float3 pBox = q0;
        if (boxAxis == 0u)
            pBox.x = clamp(pTri.x, -he.x, he.x);
        else if (boxAxis == 1u)
            pBox.y = clamp(pTri.y, -he.y, he.y);
        else
            pBox.z = clamp(pTri.z, -he.z, he.z);
        bestBox = pBox;
    }
}

bool clipTriangleToBoxFace(uint axisIdx, float axisSign, float3 v0, float3 v1, float3 v2,
                           float3 he, ConvexGeometry shape, float3 axis, float allowedDistance, uint identity,
                           inout MeshManifold contacts)
{
    const uint u = (axisIdx + 1u) % 3u;
    const uint v = (axisIdx + 2u) % 3u;
    const float extent = he[axisIdx];
    float3 tri[3] = {v0, v1, v2};
    float3 points[3], projected[3];
    float2 uv[3];
    [ForceUnroll]
    for (uint i = 0u; i < 3u; ++i)
    {
        const float3 p = tri[i];
        points[i] = shape.frame.position.xyz + rotatePoint(shape.frame, p);
        projected[i] = points[i] - (axisSign * p[axisIdx] + extent) * axis;
        uv[i] = float2(p[u], p[v]);
    }
    bool overlaps = false;
    [loop]
    for (uint i = 0u; i < 3u; ++i)
    {
        const uint j = (i + 1u) % 3u;
        overlaps = clipBoxTriangleEdge(points[i], points[j], projected[i], projected[j], uv[i], uv[j],
                                       he[u], he[v], axis, allowedDistance, identity, contacts) || overlaps;
    }
    return overlaps;
}

float boxEdgeCrossSep0(float3 le, float3 pA, float3 pB, float3 he)
{
    const float lenSq = le.y * le.y + le.z * le.z;
    if (lenSq <= 1.0e-10)
        return -1.0e30;
    const float projA = le.y * pA.z - le.z * pA.y;
    const float projB = le.y * pB.z - le.z * pB.y;
    const float r = abs(le.z) * he.y + abs(le.y) * he.z;
    return max(min(projA, projB) - r, -r - max(projA, projB)) * rsqrt(lenSq);
}

float boxEdgeCrossSep1(float3 le, float3 pA, float3 pB, float3 he)
{
    const float lenSq = le.z * le.z + le.x * le.x;
    if (lenSq <= 1.0e-10)
        return -1.0e30;
    const float projA = le.z * pA.x - le.x * pA.z;
    const float projB = le.z * pB.x - le.x * pB.z;
    const float r = abs(le.z) * he.x + abs(le.x) * he.z;
    return max(min(projA, projB) - r, -r - max(projA, projB)) * rsqrt(lenSq);
}

float boxEdgeCrossSep2(float3 le, float3 pA, float3 pB, float3 he)
{
    const float lenSq = le.x * le.x + le.y * le.y;
    if (lenSq <= 1.0e-10)
        return -1.0e30;
    const float projA = le.x * pA.y - le.y * pA.x;
    const float projB = le.x * pB.y - le.y * pB.x;
    const float r = abs(le.y) * he.x + abs(le.x) * he.y;
    return max(min(projA, projB) - r, -r - max(projA, projB)) * rsqrt(lenSq);
}

bool clipBoxFaceTriangleFast(ConvexGeometry shape, float3 a, float3 b, float3 c, float3 face, float3 localFace,
                             float3 he, float centerDist, float3 v0, float3 v1, float3 v2, float3 lin0, float3 lin1,
                             float3 lin2, uint domAxis, float cosAlign, float allowedDistance, uint identity,
                             inout MeshManifold contacts)
{
    const float hd = domAxis == 0u ? he.x : (domAxis == 1u ? he.y : he.z);
    const float domLF = domAxis == 0u ? localFace.x : (domAxis == 1u ? localFace.y : localFace.z);
    const float domSign = domLF >= 0.0 ? -1.0 : 1.0;
    const float3 nB = frameAxis(shape.frame, domAxis) * domSign;
    const uint uAxis = domAxis == 0u ? 1u : (domAxis == 1u ? 2u : 0u);
    const uint vAxis = domAxis == 0u ? 2u : (domAxis == 1u ? 0u : 1u);
    const float hu = domAxis == 0u ? he.y : (domAxis == 1u ? he.z : he.x);
    const float hv = domAxis == 0u ? he.z : (domAxis == 1u ? he.x : he.y);
    const float3 uVec = frameAxis(shape.frame, uAxis);
    const float3 vVec = frameAxis(shape.frame, vAxis);
    const float3 faceCenter = shape.frame.position.xyz + hd * nB;
    bool anyOverlap = false;
    [ForceUnroll]
    for (uint cIdx = 0u; cIdx < 4u; ++cIdx)
    {
        const float su = (cIdx == 1u || cIdx == 2u) ? 1.0 : -1.0;
        const float sv = (cIdx >= 2u) ? 1.0 : -1.0;
        const float3 localCorner =
            domAxis == 0u ? float3(domSign * he.x, su * he.y, sv * he.z)
                          : (domAxis == 1u ? float3(sv * he.x, domSign * he.y, su * he.z)
                                           : float3(su * he.x, sv * he.y, domSign * he.z));
        const float h = centerDist + dot(localCorner, localFace);
        const float3 localProj = localCorner - h * localFace;
        if (dot(localProj - v0, lin0) >= -1.0e-5 && dot(localProj - v1, lin1) >= -1.0e-5 &&
            dot(localProj - v2, lin2) >= -1.0e-5)
        {
            anyOverlap = true;
            if (h < allowedDistance)
            {
                const float3 cornerWorld = faceCenter + (su * hu) * uVec + (sv * hv) * vVec;
                const float3 projected = cornerWorld - h * face;
                includeMeshContact(contacts, meshFaceContact(projected, h, face, identity));
            }
        }
    }
    const float invCos = 1.0 / cosAlign;
    const float3 qa = a + (dot(a - faceCenter, nB) * invCos) * face;
    const float3 qb = b + (dot(b - faceCenter, nB) * invCos) * face;
    const float3 qc = c + (dot(c - faceCenter, nB) * invCos) * face;
    const float2 uva = float2(dot(qa - faceCenter, uVec), dot(qa - faceCenter, vVec));
    const float2 uvb = float2(dot(qb - faceCenter, uVec), dot(qb - faceCenter, vVec));
    const float2 uvc = float2(dot(qc - faceCenter, uVec), dot(qc - faceCenter, vVec));
    anyOverlap = clipBoxTriangleEdge(a, b, qa, qb, uva, uvb, hu, hv, face, allowedDistance,
                                     identity, contacts) ||
                 anyOverlap;
    anyOverlap = clipBoxTriangleEdge(b, c, qb, qc, uvb, uvc, hu, hv, face, allowedDistance,
                                     identity, contacts) ||
                 anyOverlap;
    anyOverlap = clipBoxTriangleEdge(c, a, qc, qa, uvc, uva, hu, hv, face, allowedDistance,
                                     identity, contacts) ||
                 anyOverlap;
    return anyOverlap;
}

bool collideMeshTriangleFast(ConvexGeometry shape, TriangleMeshTree tree, uint triW, float3 a, float3 b, float3 c,
                             float2 marginGap, float tol, inout MeshManifold contacts)
{
    const float3 face = normalize(cross(b - a, c - a));
    const float centerDist = dot(face, shape.frame.position.xyz - a);
    if (centerDist < 0.0)
    {
        float3 centerWeights;
        convexTriangleCoordinates(a, b, c, shape.frame.position.xyz, centerWeights);
        if (any(centerWeights < float3(-1.0e-3)))
            return true;
        const float frontHeight =
            shape.shape.type.x == GeomSphere
                ? (centerDist + shape.shape.size.x + 0.5 * marginGap.x)
                : (centerDist + dot(abs(inverseRotatePoint(shape.frame, face)), shape.shape.size.xyz) +
                   0.5 * (shape.margin + marginGap.x));
        if (frontHeight <= max(0.005, -0.25 * centerDist))
            return true;
        return false;
    }
    const float allowedDistance = marginGap.x + marginGap.y;
    if (shape.shape.type.x == GeomSphere)
    {
        const float3 center = shape.frame.position.xyz;
        float3 vertices[3] = {a - center, b - center, c - center};
        const float3 weights = projectConvexTriangle(vertices);
        const float3 witness = weights.x * a + weights.y * b + weights.z * c;
        const float3 delta = center - witness;
        const float length2 = dot(delta, delta);
        const float radius = shape.shape.size.x;
        const float distance = sqrt(length2) - radius;
        if (distance >= allowedDistance)
            return true;
        const uint identity = triangleMeshSubShape(convexModel, tree, triW);
        const uint edges = triangleMeshFeature(convexModel, tree, triW, 1);
        const float3 normal =
            meshContactNormal(a, b, c, witness, length2 > 0.0 ? normalize(delta) : face, face, edges);
        const float3 point = 0.5 * (witness + center - radius * normal);
        includeMeshContact(contacts, {point, dot(delta, normal) - radius, normal, identity});
        return true;
    }
    if (shape.shape.type.x != GeomBox || shape.margin != 0.0)
        return false;

    const float margin = marginGap.x;
    const float3 he = shape.shape.size.xyz;
    const float3 localFace = inverseRotatePoint(shape.frame, face);
    const float3 absLF = abs(localFace);
    const float minUninflatedPlane = centerDist - dot(absLF, he);
    if (minUninflatedPlane - margin >= marginGap.y + 1.0e-5)
        return true;
    if (2.0 * centerDist - minUninflatedPlane + margin <= -marginGap.y - 1.0e-5)
        return true;

    const float sepLimit = margin + marginGap.y + 1.0e-4;
    const float3 v0 = inverseRotatePoint(shape.frame, a - shape.frame.position.xyz);
    const float3 v1 = inverseRotatePoint(shape.frame, b - shape.frame.position.xyz);
    const float3 v2 = inverseRotatePoint(shape.frame, c - shape.frame.position.xyz);
    const float3 triMin = min(v0, min(v1, v2));
    const float3 triMax = max(v0, max(v1, v2));
    const float3 sepBox = max(triMin - he, -he - triMax);
    if (max(sepBox.x, max(sepBox.y, sepBox.z)) >= sepLimit)
        return true;

    const float deltaCap = max(sepLimit - minUninflatedPlane, 0.0);
    const float3 capSpan = min(2.0 * he, deltaCap / max(absLF, float3(1.0e-6)));
    const float3 capMin = float3(localFace.x >= 0.0 ? -he.x : (he.x - capSpan.x),
                                 localFace.y >= 0.0 ? -he.y : (he.y - capSpan.y),
                                 localFace.z >= 0.0 ? -he.z : (he.z - capSpan.z));
    const float3 capMax = float3(localFace.x >= 0.0 ? (-he.x + capSpan.x) : he.x,
                                 localFace.y >= 0.0 ? (-he.y + capSpan.y) : he.y,
                                 localFace.z >= 0.0 ? (-he.z + capSpan.z) : he.z);
    if (any(triMin - capMax >= float3(sepLimit)) || any(capMin - triMax >= float3(sepLimit)))
        return true;

    const float3 le0 = v1 - v0;
    const float3 le1 = v2 - v1;
    const float3 le2 = v0 - v2;
    const float lenSq0 = dot(le0, le0);
    const float lenSq1 = dot(le1, le1);
    const float lenSq2 = dot(le2, le2);
    if (lenSq0 <= 1.0e-12 || lenSq1 <= 1.0e-12 || lenSq2 <= 1.0e-12)
        return true;

    const float3 lin0 = cross(localFace, le0) * rsqrt(lenSq0);
    const float3 lin1 = cross(localFace, le1) * rsqrt(lenSq1);
    const float3 lin2 = cross(localFace, le2) * rsqrt(lenSq2);
    const float3 capCenter = 0.5 * (capMin + capMax);
    const float3 capHalf = 0.5 * (capMax - capMin);
    if (dot(capCenter - v0, lin0) + dot(abs(lin0), capHalf) <= -sepLimit ||
        dot(capCenter - v1, lin1) + dot(abs(lin1), capHalf) <= -sepLimit ||
        dot(capCenter - v2, lin2) + dot(abs(lin2), capHalf) <= -sepLimit)
        return true;

    const float s00 = boxEdgeCrossSep0(le0, v0, v2, he);
    const float s10 = boxEdgeCrossSep1(le0, v0, v2, he);
    const float s20 = boxEdgeCrossSep2(le0, v0, v2, he);
    if (max(s00, max(s10, s20)) >= sepLimit)
        return true;

    const float s01 = boxEdgeCrossSep0(le1, v1, v0, he);
    const float s11 = boxEdgeCrossSep1(le1, v1, v0, he);
    const float s21 = boxEdgeCrossSep2(le1, v1, v0, he);
    if (max(s01, max(s11, s21)) >= sepLimit)
        return true;

    const float s02 = boxEdgeCrossSep0(le2, v2, v1, he);
    const float s12 = boxEdgeCrossSep1(le2, v2, v1, he);
    const float s22 = boxEdgeCrossSep2(le2, v2, v1, he);
    if (max(s02, max(s12, s22)) >= sepLimit)
        return true;

    const uint identity = triangleMeshSubShape(convexModel, tree, triW);
    const uint edges = triangleMeshFeature(convexModel, tree, triW, 1);
    float bestNonFaceSep = -1.0e30;
    if (edges != 0u)
    {
        if (absLF.x < 0.999)
            bestNonFaceSep = max(bestNonFaceSep, sepBox.x);
        if (absLF.y < 0.999)
            bestNonFaceSep = max(bestNonFaceSep, sepBox.y);
        if (absLF.z < 0.999)
            bestNonFaceSep = max(bestNonFaceSep, sepBox.z);
        if ((edges & 1u) != 0u)
        {
            bestNonFaceSep = max(bestNonFaceSep, -(dot(-v0, lin0) + dot(abs(lin0), he)));
            includeNonFaceCrossSep(float3(0.0, -le0.z, le0.y), s00, localFace, bestNonFaceSep);
            includeNonFaceCrossSep(float3(le0.z, 0.0, -le0.x), s10, localFace, bestNonFaceSep);
            includeNonFaceCrossSep(float3(-le0.y, le0.x, 0.0), s20, localFace, bestNonFaceSep);
        }
        if ((edges & 2u) != 0u)
        {
            bestNonFaceSep = max(bestNonFaceSep, -(dot(-v1, lin1) + dot(abs(lin1), he)));
            includeNonFaceCrossSep(float3(0.0, -le1.z, le1.y), s01, localFace, bestNonFaceSep);
            includeNonFaceCrossSep(float3(le1.z, 0.0, -le1.x), s11, localFace, bestNonFaceSep);
            includeNonFaceCrossSep(float3(-le1.y, le1.x, 0.0), s21, localFace, bestNonFaceSep);
        }
        if ((edges & 4u) != 0u)
        {
            bestNonFaceSep = max(bestNonFaceSep, -(dot(-v2, lin2) + dot(abs(lin2), he)));
            includeNonFaceCrossSep(float3(0.0, -le2.z, le2.y), s02, localFace, bestNonFaceSep);
            includeNonFaceCrossSep(float3(le2.z, 0.0, -le2.x), s12, localFace, bestNonFaceSep);
            includeNonFaceCrossSep(float3(-le2.y, le2.x, 0.0), s22, localFace, bestNonFaceSep);
        }
    }

    const uint domAxis = (absLF.x >= absLF.y && absLF.x >= absLF.z) ? 0u : ((absLF.y >= absLF.z) ? 1u : 2u);
    const float cosAlign = domAxis == 0u ? absLF.x : (domAxis == 1u ? absLF.y : absLF.z);
    const float3 deepLocal =
        float3(localFace.x >= 0.0 ? -he.x : he.x, localFace.y >= 0.0 ? -he.y : he.y, localFace.z >= 0.0 ? -he.z : he.z);
    const float deepH = minUninflatedPlane;
    const float3 deepProj = deepLocal - deepH * localFace;
    const float in0 = dot(deepProj - v0, lin0);
    const float in1 = dot(deepProj - v1, lin1);
    const float in2 = dot(deepProj - v2, lin2);
    const bool deepInsideActive =
        ((edges & 1u) == 0u || in0 >= 0.0) && ((edges & 2u) == 0u || in1 >= 0.0) && ((edges & 4u) == 0u || in2 >= 0.0);
    const bool faceMtvPenetrating = deepH < 0.0 && deepH >= bestNonFaceSep - 1.0e-5;

    if (cosAlign > ConvexFaceTolerance &&
        (faceMtvPenetrating || (deepH >= 0.0 && (cosAlign > 0.9999 || deepInsideActive))))
    {
        if (clipBoxFaceTriangleFast(shape, a, b, c, face, localFace, he, centerDist, v0, v1, v2, lin0, lin1, lin2,
                                    domAxis, cosAlign, allowedDistance, identity, contacts))
            return true;
    }
    else if (cosAlign <= ConvexFaceTolerance)
    {
        const float3 hDelta = he * absLF;
        uint minAxis = 0u;
        if (hDelta.y < hDelta.x)
            minAxis = 1u;
        const float curMin = minAxis == 0u ? hDelta.x : hDelta.y;
        if (hDelta.z < curMin)
            minAxis = 2u;
        const float secondH = deepH + 2.0 * (minAxis == 0u ? hDelta.x : (minAxis == 1u ? hDelta.y : hDelta.z));
        const float minAbsLF = min(absLF.x, min(absLF.y, absLF.z));
        const bool deepStrictlyInside = in0 >= 1.0e-4 && in1 >= 1.0e-4 && in2 >= 1.0e-4;

        if (minAbsLF >= ConvexEdgeTolerance && (faceMtvPenetrating || deepH >= 0.0) && deepStrictlyInside)
        {
            if (deepH < allowedDistance)
            {
                const float3 deepWorld = shape.frame.position.xyz + rotatePoint(shape.frame, deepLocal);
                includeMeshContact(contacts, {deepWorld - 0.5 * deepH * face, deepH, face, identity});
            }
            return true;
        }
        if (minAbsLF < ConvexEdgeTolerance && (faceMtvPenetrating || (deepH >= 0.0 && (edges == 0u || deepStrictlyInside))))
        {
            const float3 secondLocal =
                minAxis == 0u ? float3(-deepLocal.x, deepLocal.y, deepLocal.z)
                              : (minAxis == 1u ? float3(deepLocal.x, -deepLocal.y, deepLocal.z)
                                               : float3(deepLocal.x, deepLocal.y, -deepLocal.z));
            const float3 secondProj = secondLocal - secondH * localFace;
            const float3 segD = secondProj - deepProj;
            float tLo = 0.0;
            float tHi = 1.0;
            const float b0 = dot(segD, lin0);
            if (abs(b0) <= 1.0e-8) { if (in0 < 1.0e-4) tLo = 2.0; }
            else if (b0 > 0.0) tLo = max(tLo, (1.0e-4 - in0) / b0);
            else tHi = min(tHi, (1.0e-4 - in0) / b0);

            const float b1 = dot(segD, lin1);
            if (abs(b1) <= 1.0e-8) { if (in1 < 1.0e-4) tLo = 2.0; }
            else if (b1 > 0.0) tLo = max(tLo, (1.0e-4 - in1) / b1);
            else tHi = min(tHi, (1.0e-4 - in1) / b1);

            const float b2 = dot(segD, lin2);
            if (abs(b2) <= 1.0e-8) { if (in2 < 1.0e-4) tLo = 2.0; }
            else if (b2 > 0.0) tLo = max(tLo, (1.0e-4 - in2) / b2);
            else tHi = min(tHi, (1.0e-4 - in2) / b2);

            if (tLo <= tHi)
            {
                const float h0 = lerp(deepH, secondH, tLo);
                if (h0 < allowedDistance)
                {
                    const float3 p0Local = lerp(deepLocal, secondLocal, tLo);
                    const float3 p0World = shape.frame.position.xyz + rotatePoint(shape.frame, p0Local);
                    includeMeshContact(contacts, {p0World - 0.5 * h0 * face, h0, face, identity});
                }
                if (tHi > tLo + 1.0e-4)
                {
                    const float h1 = lerp(deepH, secondH, tHi);
                    if (h1 < allowedDistance)
                    {
                        const float3 p1Local = lerp(deepLocal, secondLocal, tHi);
                        const float3 p1World = shape.frame.position.xyz + rotatePoint(shape.frame, p1Local);
                        includeMeshContact(contacts, {p1World - 0.5 * h1 * face, h1, face, identity});
                    }
                }
                return true;
            }
        }
    }

    const float maxEdgeSep = max(max(s00, max(s10, s20)), max(max(s01, max(s11, s21)), max(s02, max(s12, s22))));
    const float sepInAll = max(-(dot(-v0, lin0) + dot(abs(lin0), he)),
                               max(-(dot(-v1, lin1) + dot(abs(lin1), he)), -(dot(-v2, lin2) + dot(abs(lin2), he))));
    const float maxSatSep = max(max(minUninflatedPlane, max(sepBox.x, max(sepBox.y, sepBox.z))), max(sepInAll, maxEdgeSep));
    if (maxSatSep > 1.0e-6)
    {
        float bestDistSq = 1.0e30;
        float3 bestTri = v0;
        float3 bestBox = float3(0.0);
        if (deepH > 0.0 && in0 >= 0.0 && in1 >= 0.0 && in2 >= 0.0)
        {
            bestDistSq = deepH * deepH;
            bestTri = deepProj;
            bestBox = deepLocal;
        }
        segmentBoxClosestPoint(v0, v1, he, bestTri, bestBox, bestDistSq);
        segmentBoxClosestPoint(v1, v2, he, bestTri, bestBox, bestDistSq);
        segmentBoxClosestPoint(v2, v0, he, bestTri, bestBox, bestDistSq);
        const float dist = sqrt(bestDistSq);
        if (dist > 1.0e-6)
        {
            if (dist < allowedDistance)
            {
                const float3 wTri = shape.frame.position.xyz + rotatePoint(shape.frame, bestTri);
                const float3 wBox = shape.frame.position.xyz + rotatePoint(shape.frame, bestBox);
                const float3 axis = (wBox - wTri) / dist;
                const float3 normal = meshContactNormal(a, b, c, wTri + (0.5 * margin) * axis, axis, face, edges);
                if (dot(normal, face) >= -tol)
                {
                    const float signedDistance = (dist - margin) * max(dot(axis, normal), 0.0) + margin;
                    if (signedDistance < allowedDistance)
                        includeMeshContact(contacts, {0.5 * (wTri + wBox), signedDistance, normal, identity});
                }
            }
            return true;
        }
    }

    float bestSep = deepH;
    float3 bestLocalAxis = localFace;
    float3 bestTri = deepProj;
    if (in0 < 0.0 || in1 < 0.0 || in2 < 0.0)
    {
        float3 triRel[3] = {v0 - deepLocal, v1 - deepLocal, v2 - deepLocal};
        const float3 w = projectConvexTriangle(triRel);
        bestTri = w.x * v0 + w.y * v1 + w.z * v2;
    }
    float3 bestBox = deepLocal;
    updateBoxFaceMtv(0u, v0, v1, v2, he, bestSep, bestLocalAxis, bestTri, bestBox);
    updateBoxFaceMtv(1u, v0, v1, v2, he, bestSep, bestLocalAxis, bestTri, bestBox);
    updateBoxFaceMtv(2u, v0, v1, v2, he, bestSep, bestLocalAxis, bestTri, bestBox);
    updateEdgeCrossMtv(0u, float3(0.0, -le0.z, le0.y), v0, v1, v2, he, bestSep, bestLocalAxis, bestTri, bestBox);
    updateEdgeCrossMtv(1u, float3(le0.z, 0.0, -le0.x), v0, v1, v2, he, bestSep, bestLocalAxis, bestTri, bestBox);
    updateEdgeCrossMtv(2u, float3(-le0.y, le0.x, 0.0), v0, v1, v2, he, bestSep, bestLocalAxis, bestTri, bestBox);
    updateEdgeCrossMtv(0u, float3(0.0, -le1.z, le1.y), v1, v2, v0, he, bestSep, bestLocalAxis, bestTri, bestBox);
    updateEdgeCrossMtv(1u, float3(le1.z, 0.0, -le1.x), v1, v2, v0, he, bestSep, bestLocalAxis, bestTri, bestBox);
    updateEdgeCrossMtv(2u, float3(-le1.y, le1.x, 0.0), v1, v2, v0, he, bestSep, bestLocalAxis, bestTri, bestBox);
    updateEdgeCrossMtv(0u, float3(0.0, -le2.z, le2.y), v2, v0, v1, he, bestSep, bestLocalAxis, bestTri, bestBox);
    updateEdgeCrossMtv(1u, float3(le2.z, 0.0, -le2.x), v2, v0, v1, he, bestSep, bestLocalAxis, bestTri, bestBox);
    updateEdgeCrossMtv(2u, float3(-le2.y, le2.x, 0.0), v2, v0, v1, he, bestSep, bestLocalAxis, bestTri, bestBox);

    if (bestSep >= allowedDistance)
        return true;
    const float3 wTri = shape.frame.position.xyz + rotatePoint(shape.frame, bestTri);
    const float3 wBox = shape.frame.position.xyz + rotatePoint(shape.frame, bestBox);
    const float3 axis = rotatePoint(shape.frame, bestLocalAxis);
    const float3 normal = meshContactNormal(a, b, c, wTri + (0.5 * margin) * axis, axis, face, edges);
    if (dot(normal, face) < -tol)
        return true;
    if (dot(axis, normal) <= 0.99985)
    {
        if (dot(normal, face) > 0.9999 && cosAlign > ConvexFaceTolerance)
        {
            if (clipBoxFaceTriangleFast(shape, a, b, c, face, localFace, he, centerDist, v0, v1, v2, lin0, lin1, lin2,
                                        domAxis, cosAlign, allowedDistance, identity, contacts))
                return true;
        }
        const bool deepInside = in0 >= -1.0e-4 && in1 >= -1.0e-4 && in2 >= -1.0e-4;
        if (deepInside)
        {
            const float fallbackDist = min(0.0, deepH - margin) + margin;
            if (fallbackDist < allowedDistance)
            {
                const float3 deepWorld = shape.frame.position.xyz + rotatePoint(shape.frame, deepLocal);
                includeMeshContact(contacts, {deepWorld - 0.5 * fallbackDist * normal, fallbackDist, normal, identity});
            }
            return true;
        }
        if (dot(normal, face) > 0.9999)
        {
            const float witnessDist = min(0.0, dot(wBox - wTri, normal) - margin) + margin;
            if (witnessDist < allowedDistance)
                includeMeshContact(contacts, {0.5 * (wTri + wBox), witnessDist, normal, identity});
            return true;
        }
        return false;
    }
    // A cross axis near a box face can represent support along a triangle edge.
    // Clip against the face to keep both ends of that support.
    const float3 faceAlign = abs(bestLocalAxis);
    const uint axisIdx = faceAlign.x >= faceAlign.y && faceAlign.x >= faceAlign.z ? 0u :
                        (faceAlign.y >= faceAlign.z ? 1u : 2u);
    if (faceAlign[axisIdx] > 0.99985)
    {
        float3 boxNormal = 0.0;
        boxNormal[axisIdx] = bestLocalAxis[axisIdx] >= 0.0 ? 1.0 : -1.0;
        if (clipTriangleToBoxFace(axisIdx, boxNormal[axisIdx], v0, v1, v2, he, shape, rotatePoint(shape.frame, boxNormal),
                                  allowedDistance, identity, contacts))
            return true;
    }
    const float signedDistance = (bestSep - margin) * max(dot(axis, normal), 0.0) + margin;
    if (signedDistance < allowedDistance)
        includeMeshContact(contacts, {0.5 * (wTri + wBox), signedDistance, normal, identity});
    return true;
}

bool collideMeshPairFast(CollisionCandidate candidate, CollisionShape other, CollisionShape mesh, uint4 settings,
                         uint4 options)
{
    const uint kind = other.type.x;
    if (kind != GeomSphere && kind != GeomBox)
        return false;
    const uint4 pair = candidate.pair();
    const uint world = candidate.world;
    const uint base = world * settings.x;
    const CartesianFrame frame = geometryFrames[base + pair.y];
    const CartesianFrame relFrame = relativeCollisionFrame(frame, geometryFrames[base + pair.x]);
    const ConvexGeometry shape = {relFrame, other, 0.0, -1};
    const uint materialStride = contactSettings[1].w;
    const float2 marginGap = resolveMaterialMarginGap(world, pair, settings.x, materialStride);
    const float inflate = marginGap.x + marginGap.y;
    const float tol = asfloat(options.x);
    const float3 halfExt = kind == GeomSphere ? float3(other.size.x)
                                              : float3(dot(abs(shape.frame.row0.xyz), other.size.xyz),
                                                       dot(abs(shape.frame.row1.xyz), other.size.xyz),
                                                       dot(abs(shape.frame.row2.xyz), other.size.xyz));
    const MeshSpeculativeMotion motion = resolveMeshMotion(base, pair, frame);
    const bool predicts = motion.spinActive.w != 0.0;
    const float3 upper = shape.frame.position.xyz + halfExt + (inflate + motion.advanceRadius.w) +
                         max(motion.advanceRadius.xyz, float3(0.0));
    const float3 lower = shape.frame.position.xyz - halfExt - (inflate + motion.advanceRadius.w) +
                         min(motion.advanceRadius.xyz, float3(0.0));
    const TriangleMeshTree tree = triangleMeshTree(convexModel, mesh);

    MeshManifold contacts;
    contacts.count = 0;
    contacts.separatedLimit = meshSeparatedLimit(pair, marginGap, predicts);
    uint node = 0;
    uint leafCur = 0;
    uint leafEnd = 0;
    while (node < tree.nodeCount || leafCur < leafEnd)
    {
        bool haveTri = false;
        uint triMeta = 0u;
        float3 va = 0.0;
        float3 vb = 0.0;
        float3 vc = 0.0;
        while (node < tree.nodeCount || leafCur < leafEnd)
        {
            if (leafCur < leafEnd)
            {
                const uint fIdx = leafCur++;
                const uint4 tri = convexModel[tree.faceBase + fIdx];
                va = convexVertex(convexModel, tri.x);
                vb = convexVertex(convexModel, tri.y);
                vc = convexVertex(convexModel, tri.z);
                if (all(upper >= min(va, min(vb, vc))) && all(lower <= max(va, max(vb, vc))))
                {
                    triMeta = tri.w;
                    haveTri = true;
                    break;
                }
                continue;
            }
            if (node >= tree.nodeCount)
                break;
            const uint address = tree.nodeBase + 2u * node;
            const uint4 lo = convexModel[address];
            const uint4 hi = convexModel[address + 1u];
            const bool overlaps = all(upper >= asfloat(lo.xyz)) && all(lower <= asfloat(hi.xyz));
            if ((hi.w & MeshBvhLeaf) == 0u)
            {
                node = overlaps ? lo.w : hi.w;
            }
            else
            {
                ++node;
                if (overlaps)
                {
                    const uint leafCount = hi.w & ~MeshBvhLeaf;
                    if (leafCount == 1u)
                    {
                        const uint4 tri = convexModel[tree.faceBase + lo.w];
                        va = convexVertex(convexModel, tri.x);
                        vb = convexVertex(convexModel, tri.y);
                        vc = convexVertex(convexModel, tri.z);
                        triMeta = tri.w;
                        haveTri = true;
                        break;
                    }
                    leafCur = lo.w;
                    leafEnd = lo.w + leafCount;
                }
            }
        }
        if (!haveTri)
            break;
        if (!collideMeshTriangleFast(shape, tree, triMeta, va, vb, vc, marginGap, tol, contacts))
            return false;
        if (predicts)
            addMeshCrossingWitnesses(shape, motion, marginGap, va, vb, vc,
                                     triangleMeshSubShape(convexModel, tree, triMeta), contacts);
    }
    if (contacts.count > 0u)
    {
        const ContactMaterial material = resolveMaterial(world, pair, settings.x, materialStride);
        bool emittedSupport = false;
        emitFinalMeshContact(world, pair, 0u, contacts.p0, frame, material, settings.z, predicts, emittedSupport);
        if (contacts.count >= 2u)
            emitFinalMeshContact(world, pair, 1u, contacts.p1, frame, material, settings.z, predicts, emittedSupport);
        if (contacts.count >= 3u)
            emitFinalMeshContact(world, pair, 2u, contacts.p2, frame, material, settings.z, predicts, emittedSupport);
        if (contacts.count >= 4u)
            emitFinalMeshContact(world, pair, 3u, contacts.p3, frame, material, settings.z, predicts, emittedSupport);
    }
    return true;
}

groupshared Atomic<uint> sharedMeshFbCount;
groupshared uint sharedMeshFbBase;

[shader("compute")]
[numthreads(ConvexCollisionThreads, 1, 1)]
void collide_triangle_mesh_fast(uint3 id : SV_DispatchThreadID, uint lane : SV_GroupIndex)
{
    if (lane == 0u)
        sharedMeshFbCount.store(0u);
    GroupMemoryBarrierWithGroupSync();

    const uint4 settings = contactSettings[0];
    const uint pairCount = advancedPairCount[0];
    const uint idx = linearWorkIndex<ConvexCollisionThreads>(id);
    bool needFallback = false;
    uint localSlot = 0u;
    uint item = 0u;
    if (idx < pairCount)
    {
        item = advancedPairs[idx];
        const CollisionCandidate candidate = collisionCandidate(item, settings.y);
        const CollisionShape other = shapes[candidate.firstGeometry];
        const CollisionShape mesh = shapes[candidate.secondGeometry];
        if (mesh.type.x == GeomTriangleMesh && other.type.x >= GeomSphere && other.type.x <= GeomMesh)
        {
            const uint4 options = convexModel[1];
            if (!collideMeshPairFast(candidate, other, mesh, settings, options))
            {
                needFallback = true;
                localSlot = sharedMeshFbCount.add(1u);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u)
    {
        const uint count = sharedMeshFbCount.load();
        if (count != 0u)
        {
            const uint first = meshFallbackWork[0].add(count);
            const uint capacity = (settings.w + MeshTeamWidth - 1u) / MeshTeamWidth;
            const uint4 grid = linearDispatch<ConvexCollisionThreads>(min(first + count, capacity) * MeshTeamWidth);
            // Reservations are ordered by the atomic counter. Both grid dimensions
            // are monotone in the end of each reservation.
            meshFallbackWork[1].max(grid.x);
            meshFallbackWork[2].max(grid.y);
            sharedMeshFbBase = first;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (needFallback)
        meshFallbackPairs[sharedMeshFbBase + localSlot] = item;
}

[shader("compute")]
[numthreads(ConvexCollisionThreads, 1, 1)]
void collide_triangle_mesh(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint4 settings = contactSettings[0];
    const uint pairCount = meshTeamBroadcast(meshFallbackCountRead[0], lane);
    const uint workerCapacity = meshTeamBroadcast(settings.w, lane);
    const uint teamCapacity = (workerCapacity + MeshTeamWidth - 1u) / MeshTeamWidth;
    const uint groupIndex = group.y * LinearDispatchGroupsPerRow + group.x;
    const uint groupFirstTeam = groupIndex * MeshTeamsPerGroup;
    const uint team = lane / MeshTeamWidth;
    const uint laneInTeam = lane % MeshTeamWidth;
    const uint firstLane = team * MeshTeamWidth;
    const uint firstWorker = (groupFirstTeam + team) * MeshTeamWidth;
    const uint worker = firstWorker + laneInTeam;
    const uint lanes = firstWorker < workerCapacity ? min(MeshTeamWidth, workerCapacity - firstWorker) : 0u;
    const uint4 layout = convexModel[0];
    const uint4 options = convexModel[1];
    const uint base = worker * (2u * layout.y + layout.z + 5u * options.w);
    const ConvexPolytope workspace = {base, base + 2u * layout.y, worker * layout.w, layout.y, layout.z, layout.w,
                                     0, 0, float3(0.0)};

    for (uint groupPair = groupFirstTeam; groupPair < pairCount; groupPair += teamCapacity)
    {
        const uint pairIndex = groupPair + team;
        const bool activeTeam = lanes != 0u && pairIndex < pairCount;
        CollisionCandidate candidate = {};
        MeshTeamPair work = {};
        if (activeTeam)
        {
            candidate = collisionCandidate(meshFallbackPairsRead[pairIndex], settings.y);
            work = prepareMeshTeamPair(candidate, shapes[candidate.firstGeometry], shapes[candidate.secondGeometry], settings);
        }
        MeshTeamCursor cursor = {};
        if (laneInTeam == 0u)
        {
            meshTeamManifolds[team] = {};
            meshTeamManifolds[team].separatedLimit = meshSeparatedLimit(
                candidate.pair(), work.material.parameters.xy, work.motion.spinActive.w != 0.0);
        }

        while (true)
        {
            if (laneInTeam == 0u)
                meshTeamFaceCounts[team] = activeTeam ? fillMeshTeamFaces(work, firstLane, lanes, cursor) : 0u;
            GroupMemoryBarrierWithGroupSync();

            const uint populated = meshTeamFaceCounts[0] | meshTeamFaceCounts[1] |
                                   meshTeamFaceCounts[2] | meshTeamFaceCounts[3];
            if (meshTeamBroadcast(populated, lane) == 0u)
                break;

            if (laneInTeam < meshTeamFaceCounts[team])
            {
                const uint4 tri = convexModel[work.tree.faceBase + meshTeamFaces[lane]];
                const float3 a = convexVertex(convexModel, tri.x);
                const float3 b = convexVertex(convexModel, tri.y);
                const float3 c = convexVertex(convexModel, tri.z);
                const uint identity = triangleMeshSubShape(convexModel, work.tree, tri.w);
                const uint edges = triangleMeshFeature(convexModel, work.tree, tri.w, 1);
                uint count = 0u;
                collideMeshTriangle(candidate.world, work.shape, work.hullTopology, a, b, c, edges, identity,
                                    work.material, options, workspace, lane, count);
                if (work.motion.spinActive.w != 0.0)
                {
                    MeshManifold predicted = {};
                    predicted.separatedLimit = work.material.parameters.x + work.material.parameters.y;
                    addMeshCrossingWitnesses(work.shape, work.motion, work.material.parameters.xy, a, b, c, identity,
                                             predicted);
                    if (predicted.count != 0u)
                    {
                        for (uint point = 0u; point < count; ++point)
                        {
                            const uint index = point * ConvexCollisionThreads + lane;
                            const float4 p = asfloat(meshTeamPoints[index]);
                            const uint4 n = meshTeamNormals[index];
                            includeMeshContact(predicted, {p.xyz, p.w, asfloat(n.xyz), n.w});
                        }
                        count = 0u;
                        appendMeshTeamContact(lane, count, predicted.p0);
                        if (predicted.count >= 2u)
                            appendMeshTeamContact(lane, count, predicted.p1);
                        if (predicted.count >= 3u)
                            appendMeshTeamContact(lane, count, predicted.p2);
                        if (predicted.count >= 4u)
                            appendMeshTeamContact(lane, count, predicted.p3);
                    }
                }
                meshTeamContactCounts[lane] = count;
            }
            GroupMemoryBarrierWithGroupSync();

            if (laneInTeam == 0u)
            {
                MeshManifold manifold = meshTeamManifolds[team];
                for (uint face = 0u; face < meshTeamFaceCounts[team]; ++face)
                {
                    const uint sourceLane = firstLane + face;
                    for (uint point = 0u; point < meshTeamContactCounts[sourceLane]; ++point)
                    {
                        const uint index = point * ConvexCollisionThreads + sourceLane;
                        const float4 p = asfloat(meshTeamPoints[index]);
                        const uint4 n = meshTeamNormals[index];
                        includeMeshContact(manifold, {p.xyz, p.w, asfloat(n.xyz), n.w});
                    }
                }
                meshTeamManifolds[team] = manifold;
            }
            GroupMemoryBarrierWithGroupSync();
        }

        if (laneInTeam == 0u && activeTeam)
        {
            const MeshManifold manifold = meshTeamManifolds[team];
            const uint4 pair = candidate.pair();
            const bool predicts = work.motion.spinActive.w != 0.0;
            bool emittedSupport = false;
            if (manifold.count >= 1u)
                emitFinalMeshContact(candidate.world, pair, 0u, manifold.p0, work.frame, work.material, settings.z,
                                     predicts, emittedSupport);
            if (manifold.count >= 2u)
                emitFinalMeshContact(candidate.world, pair, 1u, manifold.p1, work.frame, work.material, settings.z,
                                     predicts, emittedSupport);
            if (manifold.count >= 3u)
                emitFinalMeshContact(candidate.world, pair, 2u, manifold.p2, work.frame, work.material, settings.z,
                                     predicts, emittedSupport);
            if (manifold.count >= 4u)
                emitFinalMeshContact(candidate.world, pair, 3u, manifold.p3, work.frame, work.material, settings.z,
                                     predicts, emittedSupport);
        }
    }
}
