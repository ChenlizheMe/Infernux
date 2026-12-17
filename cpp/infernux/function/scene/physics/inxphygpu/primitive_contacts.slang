// SPDX-FileCopyrightText: 2025 The Newton Developers
// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
// Slang adaptation of MuJoCo Warp _src/collision_{core,primitive,primitive_core}.py.

#include "collision_geometry.slang"
#include "contact_publish.slang"
#include "linear_dispatch.slang"
#include "contact_row_dispatch.slang"
#include "world_prefix.slang"

ContactBasis planeCapsuleContactBasis(ContactBasis basis, float3 capsuleAxis)
{
    const float3 projected = capsuleAxis - basis.normal * dot(basis.normal, capsuleAxis);
    const float projectedLength = length(projected);
    const float3 tangent = projectedLength < 0.5 ? basis.tangent : projected / projectedLength;
    return {basis.normal, tangent, cross(basis.normal, tangent)};
}

struct PrimitivePoint
{
    float3 point;
    float3 normal;
    float distance;
};

#include "box_contacts.slang"

PrimitivePoint sphereContact(float3 centerA, float radiusA, float3 centerB, float radiusB)
{
    const float3 difference = centerB - centerA;
    const float separation = length(difference);
    const float3 normal = separation == 0.0 ? float3(1, 0, 0) : difference / separation;
    const float distance = separation - (radiusA + radiusB);
    return {centerA + normal * (radiusA + 0.5 * distance), normal, distance};
}

PrimitivePoint sphereCylinderContact(float3 sphere, float radius, CartesianFrame cylinder, float2 size)
{
    const float3 center = cylinder.position.xyz;
    const float3 axis = frameAxis(cylinder, 2);
    const float3 offset = sphere - center;
    const float axial = dot(offset, axis);
    const float3 axialOffset = axis * axial;
    const float3 radialOffset = offset - axialOffset;
    const float radial2 = dot(radialOffset, radialOffset);
    const bool withinCaps = abs(axial) < size.y;
    const bool withinWall = radial2 < size.x * size.x;
    if (withinCaps && (!withinWall || size.x - sqrt(radial2) <= size.y - abs(axial)))
        return sphereContact(sphere, radius, center + axialOffset, size.x);

    if (withinWall)
    {
        const float3 normal = axial > 0.0 ? axis : -axis;
        const float distance = dot(offset, normal) - size.y - radius;
        return {sphere - normal * (radius + 0.5 * distance), -normal, distance};
    }

    const float3 rim = center + axis * (sign(axial) * size.y) + radialOffset * (size.x / sqrt(radial2));
    return sphereContact(sphere, radius, rim, 0.0);
}

PrimitivePoint sphereBoxContact(float3 sphere, float radius, CartesianFrame box, float3 extent)
{
    const float3 center = inverseRotatePoint(box, sphere - box.position.xyz);
    const float3 clamped = clamp(center, -extent, extent);
    const float3 delta = clamped - center;
    const float distance = length(delta);
    if (distance > MinValue)
    {
        const float3 normal = delta / distance;
        const float3 point = 0.5 * (clamped + center + normal * radius);
        return {box.position.xyz + rotatePoint(box, point), rotatePoint(box, normal), distance - radius};
    }

    // Center inside the box: choose the nearest face in Warp's fixed traversal order.
    float closest = 2.0 * (extent.x + extent.y + extent.z);
    uint face = 0;
    for (uint i = 0; i < 6; ++i)
    {
        const uint axis = i / 2;
        const float side = (i & 1u) != 0 ? 1.0 : -1.0;
        const float faceDistance = abs(side * extent[axis] - center[axis]);
        if (faceDistance < closest)
        {
            closest = faceDistance;
            face = i;
        }
    }
    float3 normal = float3(0.0);
    normal[face / 2] = (face & 1u) != 0 ? -1.0 : 1.0;
    const float3 point = center + 0.5 * (radius - closest) * normal;
    return {box.position.xyz + rotatePoint(box, point), rotatePoint(box, normal), -closest - radius};
}

#include "capsule_box.slang"

float2 clampSegmentWeights(float s, float t, float s0, float s1)
{
    if (t < 0.0)
        return float2(saturate(s0), 0.0);
    if (t > 1.0)
        return float2(saturate(s1), 1.0);
    return float2(s, t);
}

uint segmentWeights(float3 a, float3 ab, float3 c, float3 cd, out float2 first, out float2 second)
{
    const float3 ca = a - c;
    const float abSquared = dot(ab, ab);
    const float cdSquared = dot(cd, cd);
    const float cdCa = dot(cd, ca);
    const float abCa = dot(ab, ca);
    const float abCd = dot(ab, cd);
    second = float2(0.0);
    if (abSquared <= MinValue)
    {
        first = float2(0.0, cdSquared <= MinValue ? 0.0 : saturate(cdCa / cdSquared));
        return 1;
    }
    if (cdSquared <= MinValue)
    {
        first = float2(saturate(-abCa / abSquared), 0.0);
        return 1;
    }
    const float s0 = -abCa / abSquared;
    const float s1 = (abCd - abCa) / abSquared;
    const float3 area = cross(ab, cd);
    const float determinant = dot(area, area);
    if (determinant > 1.0e-8 * abSquared * cdSquared)
    {
        const float s = saturate(dot(area, cross(cd, ca)) / determinant);
        first = clampSegmentWeights(s, (abCd * s + cdCa) / cdSquared, s0, s1);
        return 1;
    }
    first = clampSegmentWeights(0.0, cdCa / cdSquared, s0, s1);
    second = clampSegmentWeights(1.0, (abCd + cdCa) / cdSquared, s0, s1);
    return 2;
}

void writePlaneCylinderContacts(uint world, uint4 pair, float3 plane, ContactBasis basis,
                                CartesianFrame cylinder, float2 size, ContactMaterial material, uint capacity)
{
    const float3 normal = basis.normal;
    float3 axis = frameAxis(cylinder, 2);
    const float projection = dot(normal, axis);
    axis = projection > 0.0 ? -axis : axis;
    const float towardPlane = -abs(projection);
    const float3 endOffset = axis * size.y;
    const float centerDistance = dot(cylinder.position.xyz - plane, normal);
    const float capOffset = towardPlane * size.y;
    float3 radial = axis * towardPlane - normal;
    if (dot(radial, radial) < 1.0e-12)
    {
        // A flat end cap admits any in-plane direction. Keep the ring on rotated caps as well.
        const float3 preferred = float3(1.0, 0.0, 0.0) - axis * axis.x;
        radial = dot(preferred, preferred) >= 1.0e-12 ? preferred : basis.tangent;
    }
    radial = normalize(radial) * size.x;
    const float radialDistance = dot(radial, normal);
    const float3 lateral = normalize(cross(radial, axis)) * (size.x * sqrt(3.0) * 0.5);
    const float3 nearCap = cylinder.position.xyz + endOffset;
    const float nearDistance = centerDistance + capOffset + radialDistance;
    const float farDistance = centerDistance - capOffset + radialDistance;
    const float sideDistance = centerDistance + capOffset - 0.5 * radialDistance;
    const float3 sidePoint = nearCap - 0.5 * radial - normal * (0.5 * sideDistance);
    bool emittedSupport = false;
    writeContact(world, pair, 0, nearDistance, nearCap + radial - normal * (0.5 * nearDistance), basis, material,
                 capacity, emittedSupport);
    writeContact(world, pair, 1, farDistance,
                 cylinder.position.xyz - endOffset + radial - normal * (0.5 * farDistance), basis, material, capacity,
                 emittedSupport);
    writeContact(world, pair, 2, sideDistance, sidePoint + lateral, basis, material, capacity, emittedSupport);
    writeContact(world, pair, 3, sideDistance, sidePoint - lateral, basis, material, capacity, emittedSupport);
}

[[vk::binding(8, 0)]] RWStructuredBuffer<uint4> narrowphaseDispatches;
[[vk::binding(9, 0)]] StructuredBuffer<uint> candidateCounts;
[[vk::binding(10, 0)]] RWStructuredBuffer<Atomic<uint>> narrowphaseStatus;
[[vk::binding(12, 0)]] RWStructuredBuffer<Atomic<uint>> advancedPairCount;
[[vk::binding(13, 0)]] RWStructuredBuffer<uint> advancedPairs;
[[vk::binding(14, 0)]] RWStructuredBuffer<Atomic<uint>> meshFallbackWork;

uint resetNarrowphaseWorld(uint world, uint capacity)
{
    contactCount[world].store(0);
    narrowphaseStatus[world].store(0);
    return min(candidateCounts[world], capacity);
}

void publishNarrowphaseGrids(uint pairs)
{
    candidateOffsets[0] = 0;
    advancedPairCount[0].store(0);
    contactRowTileCount[0].store(0);
    contactRowGrid[0].store(0);
    contactRowGrid[1].store(1);
    contactRowGrid[2].store(1);
    contactRowGrid[3].store(0);
    narrowphaseDispatches[0] = linearDispatch<PrimitiveCollisionThreads>(pairs);
    narrowphaseDispatches[1] = linearDispatch<ConvexCollisionThreads>(0);
    narrowphaseDispatches[2] = linearDispatch<ConvexCollisionThreads>(0);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void prepare_advanced_narrowphase()
{
    const uint advCount = advancedPairCount[0].load();
    const uint activeWorkers = min(advCount, contactSettings[0].w);
    const uint stride = activeWorkers > 0u ? clamp(8192u / activeWorkers, 1u, 8u) : 1u;
    narrowphaseDispatches[1] = linearDispatch<ConvexCollisionThreads>(activeWorkers * stride);
    narrowphaseDispatches[2] = linearDispatch<ConvexCollisionThreads>(advCount);
    meshFallbackWork[0].store(0u);
    meshFallbackWork[1].store(0u);
    meshFallbackWork[2].store(1u);
    meshFallbackWork[3].store(1u);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void prepare_single_world_narrowphase()
{
    const uint pairs = resetNarrowphaseWorld(0, contactSettings[0].y);
    candidateOffsets[1] = pairs;
    publishNarrowphaseGrids(pairs);
}

[shader("compute")]
[numthreads(WorldPrefixWidth, 1, 1)]
void prepare_narrowphase(uint lane : SV_GroupIndex)
{
    const uint worlds = contactSettings[1].z;
    const uint capacity = contactSettings[0].y;
    const uint block = (worlds - 1) / WorldPrefixWidth + 1;
    const uint first = lane * block;
    const uint end = min(first + block, worlds);
    uint size = 0;
    for (uint world = first; world < end; ++world)
        size += resetNarrowphaseWorld(world, capacity);
    uint total;
    uint start = prefixWorldRuns(lane, size, total);
    for (uint world = first; world < end; ++world)
    {
        start += min(candidateCounts[world], capacity);
        candidateOffsets[world + 1] = start;
    }
    if (lane == 0)
        publishNarrowphaseGrids(total);
}

bool collidePrimitivePair(uint4 pair, uint world, uint4 settings)
{
    const uint geometryBase = world * settings.x;
    const CollisionShape a = shapes[pair.x];
    const CollisionShape b = shapes[pair.y];
    const uint typeA = a.type.x;
    const uint typeB = b.type.x;
    const bool planePair = typeA == GeomPlane && (typeB >= GeomSphere && typeB <= GeomBox);
    const bool spherePair = typeA == GeomSphere &&
                            (typeB == GeomSphere || typeB == GeomCapsule || typeB == GeomCylinder || typeB == GeomBox);
    const bool capsulePair = typeA == GeomCapsule && (typeB == GeomCapsule || typeB == GeomBox);
    const bool boxPair = typeA == GeomBox && typeB == GeomBox &&
                         (contactSettings[1].x & UseConvexBoxes) == 0;
    if (!planePair && !spherePair && !capsulePair && !boxPair)
        return false;

    const CartesianFrame frameA = geometryFrames[geometryBase + pair.x];
    const CartesianFrame frameB = geometryFrames[geometryBase + pair.y];
    const float3 centerA = frameA.position.xyz;
    const float3 centerB = frameB.position.xyz;
    const ContactMaterial material = resolveMaterial(world, pair, settings.x, contactSettings[1].w);
    bool emittedSupport = false;
    if (boxPair)
    {
        const float margin = material.parameters.x + material.parameters.y;
        const BoxManifold manifold = boxBoxContact(frameA, a.size.xyz, frameB, b.size.xyz, margin);
        if (manifold.count != 0)
        {
            const ContactBasis basis = makeBasis(manifold.normal);
            for (uint i = 0; i < manifold.count; ++i)
            {
                const float4 point = manifold.points[i];
                writeContact(world, pair, i, point.w, point.xyz, basis, material, settings.z, emittedSupport);
            }
        }
        return true;
    }
    if (spherePair)
    {
        PrimitivePoint result;
        if (typeB == GeomBox)
            result = sphereBoxContact(centerA, a.size.x, frameB, b.size.xyz);
        else if (typeB == GeomCylinder)
            result = sphereCylinderContact(centerA, a.size.x, frameB, b.size.xy);
        else
        {
            float3 closest = centerB;
            if (typeB == GeomCapsule)
            {
                const float3 axis = frameAxis(frameB, 2);
                const float along = clamp(dot(centerA - centerB, axis), -b.size.y, b.size.y);
                closest += axis * along;
            }
            result = sphereContact(centerA, a.size.x, closest, b.size.x);
        }
        writeContact(world, pair, 0, result.distance, result.point, makeBasis(result.normal), material, settings.z,
                     emittedSupport);
        return true;
    }
    if (capsulePair)
    {
        if (typeB == GeomBox)
        {
            PrimitivePoint first, second;
            const uint points = capsuleBoxContacts(frameA, a.size.xy, frameB, b.size.xyz, first, second);
            for (uint i = 0; i < points; ++i)
            {
                const PrimitivePoint result = i == 0 ? first : second;
                writeContact(world, pair, i, result.distance, result.point, makeBasis(result.normal), material,
                             settings.z, emittedSupport);
            }
            return true;
        }
        const float3 halfA = frameAxis(frameA, 2) * a.size.y;
        const float3 halfB = frameAxis(frameB, 2) * b.size.y;
        const float3 startA = centerA - halfA;
        const float3 startB = centerB - halfB;
        const float3 spanA = (centerA + halfA) - startA;
        const float3 spanB = (centerB + halfB) - startB;
        float2 first, second;
        const uint points = segmentWeights(startA, spanA, startB, spanB, first, second);
        for (uint i = 0; i < points; ++i)
        {
            const float2 weights = i == 0 ? first : second;
            const PrimitivePoint result = sphereContact(startA + spanA * weights.x, a.size.x,
                                                        startB + spanB * weights.y, b.size.x);
            writeContact(world, pair, i, result.distance, result.point, makeBasis(result.normal), material, settings.z,
                         emittedSupport);
        }
        return true;
    }

    const float3 normal = frameAxis(frameA, 2);
    ContactBasis basis = makeBasis(normal);
    if (typeB == GeomCylinder)
    {
        writePlaneCylinderContacts(world, pair, centerA, basis, frameB, b.size.xy, material, settings.z);
        return true;
    }
    const float3 capsuleAxis = frameAxis(frameB, 2);
    uint pointCount = 1;
    if (typeB == GeomCapsule)
    {
        basis = planeCapsuleContactBasis(basis, capsuleAxis);
        pointCount = 2;
    }
    else if (typeB == GeomBox)
        pointCount = 8;

    for (uint pointId = 0; pointId < pointCount; ++pointId)
    {
        float3 closest = centerB;
        if (typeB == GeomSphere || typeB == GeomCapsule)
        {
            if (typeB == GeomCapsule)
                closest += capsuleAxis * (pointId == 0 ? b.size.y : -b.size.y);
            closest -= normal * b.size.x;
        }
        else if (typeB == GeomEllipsoid)
        {
            const float3 localNormal = inverseRotatePoint(frameB, normal);
            closest += rotatePoint(frameB, -normalize(localNormal * b.size.xyz) * b.size.xyz);
        }
        else
        {
            const float3 corner = float3((pointId & 1u) != 0 ? b.size.x : -b.size.x,
                                         (pointId & 2u) != 0 ? b.size.y : -b.size.y,
                                         (pointId & 4u) != 0 ? b.size.z : -b.size.z);
            closest += rotatePoint(frameB, corner);
        }
        const float distance = dot(closest - centerA, normal);
        const float3 point = closest - 0.5 * distance * normal;
        writeContact(world, pair, pointId, distance, point, basis, material, settings.z, emittedSupport);
    }
    return true;
}

[shader("compute")]
[numthreads(PrimitiveCollisionThreads, 1, 1)]
void collide_primitives(uint3 id : SV_DispatchThreadID)
{
    const uint index = linearWorkIndex<PrimitiveCollisionThreads>(id);
    const uint4 settings = contactSettings[0];
    if (index >= collisionWorkCount())
        return;

    const CollisionCandidate candidate = collisionCandidate(index, settings.y);
    (void)collidePrimitivePair(candidate.pair(), candidate.world, settings);
}

groupshared Atomic<uint> sharedAdvCount;
groupshared uint sharedAdvBase;

[shader("compute")]
[numthreads(PrimitiveCollisionThreads, 1, 1)]
void collide_primitives_with_advanced(uint3 id : SV_DispatchThreadID, uint lane : SV_GroupIndex)
{
    if (lane == 0u)
        sharedAdvCount.store(0u);
    GroupMemoryBarrierWithGroupSync();

    const uint index = linearWorkIndex<PrimitiveCollisionThreads>(id);
    const uint4 settings = contactSettings[0];
    bool isAdvanced = false;
    uint localSlot = 0u;
    if (index < collisionWorkCount())
    {
        const CollisionCandidate candidate = collisionCandidate(index, settings.y);
        if (!collidePrimitivePair(candidate.pair(), candidate.world, settings))
        {
            isAdvanced = true;
            localSlot = sharedAdvCount.add(1u);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u)
    {
        const uint count = sharedAdvCount.load();
        sharedAdvBase = count > 0u ? advancedPairCount[0].add(count) : 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    if (isAdvanced)
        advancedPairs[sharedAdvBase + localSlot] = index;
}
