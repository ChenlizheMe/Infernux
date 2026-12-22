// SPDX-FileCopyrightText: 2025 The Newton Developers
// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
// Slang adaptation of MuJoCo Warp _src/collision_driver.py and _src/collision_core.py sweep and prune.

#include "model.slang"
#include "collision_bounds.slang"
#include "collision_pair_rules.slang"
#include "solver_worlds.slang"

static const float UnboundedRadius = 1.0e10;
static const uint FilterPlane = 1;
static const uint FilterSphere = 2;
static const uint FilterAabb = 4;
static const uint FilterObb = 8;
static const uint FilterParent = 16;
static const uint SweepTileSize = 64;
// Use a golden-angle sweep axis with a vertical tilt to separate bodies
// that overlap on a horizontal projection.
static const float3 SweepAxis = normalize(float3(0.86162916, 0.06850035, 0.50289226));

struct SortKey
{
    float lower;
    uint geometry;
};

[[vk::binding(0, 0)]] StructuredBuffer<ModelDimensions> model;
// Merge/scan settings: key stride, tile stride. Emission settings: unused, per-world capacity, filter, workers.
[[vk::binding(1, 0)]] StructuredBuffer<uint4> sweepSettings;
[[vk::binding(2, 0)]] StructuredBuffer<LocalBound> localBounds;
[[vk::binding(3, 0)]] RWStructuredBuffer<CartesianFrame> geomFrame;
[[vk::binding(4, 0)]] RWStructuredBuffer<ProjectedBound> worldBounds;
[[vk::binding(5, 0)]] StructuredBuffer<SortKey> sortInput;
[[vk::binding(6, 0)]] RWStructuredBuffer<SortKey> sortOutput;
[[vk::binding(7, 0)]] StructuredBuffer<uint> scanInput;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint> scanOutput;
// Geometry rows: welded body, welded parent, dynamic, first exception.
// Exception rows: second geometry, explicit pair or policy, sensor, margin bits.
[[vk::binding(9, 0)]] StructuredBuffer<uint4> pairRules;
[[vk::binding(10, 0)]] RWStructuredBuffer<Atomic<uint>> collisionCount;
[[vk::binding(11, 0)]] RWStructuredBuffer<uint4> collisionPair;
[[vk::binding(12, 0)]] StructuredBuffer<uint> tilePrefix;
[[vk::binding(13, 0)]] RWStructuredBuffer<uint> tileTotals;
[[vk::binding(14, 0)]] StructuredBuffer<GeomModel> geoms;
[[vk::binding(15, 0)]] StructuredBuffer<Pose> bodyPose;
[[vk::binding(16, 0)]] StructuredBuffer<uint4> sceneJointState;
[[vk::binding(17, 0)]] StructuredBuffer<MeshSpeculativeMotion> meshSweepMotion;
[[vk::binding(18, 0)]] StructuredBuffer<uint2> scanInput64;
[[vk::binding(19, 0)]] RWStructuredBuffer<uint2> scanOutput64;
[[vk::binding(20, 0)]] StructuredBuffer<uint2> tilePrefix64;

groupshared float projectedLowers[SweepTileSize];
groupshared uint rangeSums[2][SweepTileSize];
groupshared ProjectedBound tileBounds[SweepTileSize];
groupshared Atomic<uint> tileCandidateCount;

bool precedes(SortKey a, SortKey b)
{
    return a.lower < b.lower || (a.lower == b.lower && a.geometry < b.geometry);
}

ProjectedBound projectBound<let PredictMesh : bool>(uint world, uint geometry, ModelDimensions size, out float lower)
{
    const GeomModel geom = geoms[geometry];
    const Pose pose = bodyPose[world * size.state.z + geom.indices.x];
    const CartesianFrame frame = geometryFrame(geom, pose.position.xyz, pose.rotation);
    geomFrame[world * size.layout.x + geometry] = frame;
    const LocalBound shape = localBounds[geometry];
    const float3 x = float3(frame.row0.x, frame.row1.x, frame.row2.x);
    const float3 y = float3(frame.row0.y, frame.row1.y, frame.row2.y);
    const float3 z = float3(frame.row0.z, frame.row1.z, frame.row2.z);
    const float3 h = shape.halfExtent.xyz;
    const float3 center = frame.position.xyz + x * shape.center.x + y * shape.center.y + z * shape.center.z;
    const float3 halfExtent = abs(x) * h.x + abs(y) * h.y + abs(z) * h.z;
    const float radius = shape.radii.x == 0.0 ? UnboundedRadius : shape.radii.x;
    const float margin = shape.radii.y;
    const float inflation = max(margin, shape.radii.z);
    const float projectedRadius = radius + inflation;
    const float projection = dot(SweepAxis, frame.position.xyz);
    lower = isnan(projection) ? UnboundedRadius : projection - projectedRadius;
    float upper = isnan(projection) ? UnboundedRadius : projection + projectedRadius;
    // Tighten the sphere interval with the support of the oriented bounds.
    // Distance sensors use the original interval even for separated shapes.
    if (shape.radii.x != 0.0 && shape.radii.w == 0.0)
    {
        const float midpoint = dot(SweepAxis, center);
        const float support = dot(abs(float3(dot(SweepAxis, x), dot(SweepAxis, y), dot(SweepAxis, z))), h);
        // Keep the projection conservative at touching endpoints in FP32.
        const float padding = 0.000001 * dot(abs(SweepAxis), abs(frame.position.xyz) + abs(center) + halfExtent);
        const float extent = support + inflation + padding;
        lower = max(lower, midpoint - extent);
        upper = min(upper, midpoint + extent);
    }
    ProjectedBound bound;
    bound.originRadius = float4(frame.position.xyz, shape.radii.x);
    bound.centerUpper = float4(center, upper);
    bound.axisX = float4(x, h.x);
    bound.axisY = float4(y, h.y);
    bound.axisZ = float4(z, h.z);
    bound.aabbHalfMargin = float4(halfExtent, margin);
    bound.geometry = shape.geometry;
    if (PredictMesh)
    {
        const float4 advance = meshSweepMotion[world * size.layout.x + geometry].advanceRadius;
        const float3 halfAdvance = 0.5 * advance.xyz;
        const float alongSweep = dot(SweepAxis, advance.xyz);
        lower += min(alongSweep, 0.0) - advance.w;
        bound.centerUpper.w += max(alongSweep, 0.0) + advance.w;
        bound.centerUpper.xyz += halfAdvance;
        bound.originRadius.xyz += halfAdvance;
        bound.originRadius.w += length(halfAdvance) + advance.w;
        bound.aabbHalfMargin.xyz += abs(halfAdvance) + advance.w;
        bound.axisX.w += abs(dot(halfAdvance, x)) + advance.w;
        bound.axisY.w += abs(dot(halfAdvance, y)) + advance.w;
        bound.axisZ.w += abs(dot(halfAdvance, z)) + advance.w;
    }
    return bound;
}

uint tileSortRank(uint lane, uint size)
{
    const float lower = projectedLowers[lane];
    // Input lanes already follow geometry order, including the last partial tile.
    uint rank = 0;
    for (uint i = 0; i < size; ++i)
    {
        const float other = projectedLowers[i];
        rank += uint(other < lower || (other == lower && i < lane));
    }
    return rank;
}

void projectSweepTiles<let PredictMesh : bool>(uint3 group, uint lane)
{
    const ModelDimensions size = model[0];
    const uint count = size.layout.x;
    const uint tile = group.x * SweepTileSize;
    const uint geometry = tile + lane;
    const uint world = solverDispatchId(group).y;
    const uint base = world * count;
    if (geometry < count)
    {
        float lower;
        const ProjectedBound bound = projectBound<PredictMesh>(world, geometry, size, lower);
        worldBounds[base + geometry] = bound;
        projectedLowers[lane] = lower;
    }
    GroupMemoryBarrierWithGroupSync();

    if (geometry < count)
    {
        const SortKey key = {projectedLowers[lane], geometry};
        sortOutput[base + tile + tileSortRank(lane, min(count - tile, SweepTileSize))] = key;
    }
}

[shader("compute")]
[numthreads(SweepTileSize, 1, 1)]
void sap_project_tiles(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    projectSweepTiles<false>(group, lane);
}

[shader("compute")]
[numthreads(SweepTileSize, 1, 1)]
void sap_project_tiles_with_mesh_motion(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    projectSweepTiles<true>(group, lane);
}

static const uint MergeBlockThreads = 256;
static const uint MergeBlockElements = 1024;
groupshared SortKey sharedMergeKeys[MergeBlockElements];

uint localMergeDest(uint localIdx, SortKey key, uint blockCount, uint width)
{
    const uint left = (localIdx / (2u * width)) * (2u * width);
    const uint mid = min(left + width, blockCount);
    const uint right = min(mid + width, blockCount);
    const bool inLeft = localIdx < mid;
    const uint other = inLeft ? mid : left;
    uint lo = other;
    uint hi = inLeft ? right : mid;
    while (lo < hi)
    {
        const uint split = (lo + hi) / 2u;
        if (precedes(sharedMergeKeys[split], key))
            lo = split + 1u;
        else
            hi = split;
    }
    const uint ownRank = localIdx - (inLeft ? left : mid);
    return left + ownRank + lo - other;
}

[shader("compute")]
[numthreads(MergeBlockThreads, 1, 1)]
void sap_merge_blocks_1024(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint count = model[0].layout.x;
    const uint world = solverDispatchId(group).y;
    const uint base = world * count;
    const uint blockStart = group.x * MergeBlockElements;
    const uint blockCount = blockStart < count ? min(MergeBlockElements, count - blockStart) : 0u;

    const uint idx0 = lane;
    const uint idx1 = lane + MergeBlockThreads;
    const uint idx2 = lane + 2u * MergeBlockThreads;
    const uint idx3 = lane + 3u * MergeBlockThreads;

    if (idx0 < blockCount)
        sharedMergeKeys[idx0] = sortInput[base + blockStart + idx0];
    if (idx1 < blockCount)
        sharedMergeKeys[idx1] = sortInput[base + blockStart + idx1];
    if (idx2 < blockCount)
        sharedMergeKeys[idx2] = sortInput[base + blockStart + idx2];
    if (idx3 < blockCount)
        sharedMergeKeys[idx3] = sortInput[base + blockStart + idx3];
    GroupMemoryBarrierWithGroupSync();

    [ForceUnroll]
    for (uint passIdx = 0u; passIdx < 4u; ++passIdx)
    {
        const uint width = SweepTileSize << passIdx;
        SortKey k0 = {0.0, 0u};
        SortKey k1 = {0.0, 0u};
        SortKey k2 = {0.0, 0u};
        SortKey k3 = {0.0, 0u};
        uint d0 = 0u;
        uint d1 = 0u;
        uint d2 = 0u;
        uint d3 = 0u;
        if (width < blockCount)
        {
            if (idx0 < blockCount)
            {
                k0 = sharedMergeKeys[idx0];
                d0 = localMergeDest(idx0, k0, blockCount, width);
            }
            if (idx1 < blockCount)
            {
                k1 = sharedMergeKeys[idx1];
                d1 = localMergeDest(idx1, k1, blockCount, width);
            }
            if (idx2 < blockCount)
            {
                k2 = sharedMergeKeys[idx2];
                d2 = localMergeDest(idx2, k2, blockCount, width);
            }
            if (idx3 < blockCount)
            {
                k3 = sharedMergeKeys[idx3];
                d3 = localMergeDest(idx3, k3, blockCount, width);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (width < blockCount)
        {
            if (idx0 < blockCount)
                sharedMergeKeys[d0] = k0;
            if (idx1 < blockCount)
                sharedMergeKeys[d1] = k1;
            if (idx2 < blockCount)
                sharedMergeKeys[d2] = k2;
            if (idx3 < blockCount)
                sharedMergeKeys[d3] = k3;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (idx0 < blockCount)
        sortOutput[base + blockStart + idx0] = sharedMergeKeys[idx0];
    if (idx1 < blockCount)
        sortOutput[base + blockStart + idx1] = sharedMergeKeys[idx1];
    if (idx2 < blockCount)
        sortOutput[base + blockStart + idx2] = sharedMergeKeys[idx2];
    if (idx3 < blockCount)
        sortOutput[base + blockStart + idx3] = sharedMergeKeys[idx3];
}

[shader("compute")]
[numthreads(64, 1, 1)]
void sap_merge(uint3 id : SV_DispatchThreadID)
{
    const uint count = model[0].layout.x;
    if (id.x >= count)
        return;
    const uint base = solverDispatchId(id).y * count;
    const uint width = sweepSettings[0].x;
    const uint left = id.x / (2 * width) * (2 * width);
    const uint mid = min(left + width, count);
    const uint right = min(mid + width, count);
    const bool inLeft = id.x < mid;
    const SortKey key = sortInput[base + id.x];
    const uint other = inLeft ? mid : left;
    uint lo = other;
    uint hi = inLeft ? right : mid;
    while (lo < hi)
    {
        const uint split = (lo + hi) / 2;
        if (precedes(sortInput[base + split], key))
            lo = split + 1;
        else
            hi = split;
    }
    const uint ownRank = id.x - (inLeft ? left : mid);
    sortOutput[base + left + ownRank + lo - other] = key;
}

uint scanTileRanges(uint lane, uint range)
{
    uint bank = 0u;
    rangeSums[bank][lane] = range;
    GroupMemoryBarrierWithGroupSync();
    // Separate the read and write banks so each stride needs one barrier.
    [ForceUnroll]
    for (uint stride = 1; stride < SweepTileSize; stride *= 2)
    {
        const uint prefix = lane < stride ? 0 : rangeSums[bank][lane - stride];
        range += prefix;
        bank ^= 1u;
        rangeSums[bank][lane] = range;
        GroupMemoryBarrierWithGroupSync();
    }
    return bank;
}

[shader("compute")]
[numthreads(SweepTileSize, 1, 1)]
void sap_find_ranges(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint count = model[0].layout.x;
    const uint tiles = (count - 1) / SweepTileSize + 1;
    const uint index = group.x * SweepTileSize + lane;
    const uint world = solverDispatchId(group).y;
    const uint base = world * count;
    uint range = 0;
    if (index < count)
    {
        const float upper = worldBounds[base + sortInput[base + index].geometry].centerUpper.w;
        uint lo = index + 1;
        uint hi = count;
        while (lo < hi)
        {
            const uint split = (lo + hi) / 2;
            if (sortInput[base + split].lower > upper)
                hi = split;
            else
                lo = split + 1;
        }
        range = min(count - 1, lo) - index;
    }
    const uint bank = scanTileRanges(lane, range);
    range = rangeSums[bank][lane];
    if (index < count)
        scanOutput[base + index] = range;
    if (lane == SweepTileSize - 1)
        tileTotals[world * tiles + group.x] = range;
    if (index == 0)
        collisionCount[world].store(0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void sap_scan_tiles(uint3 id : SV_DispatchThreadID)
{
    const uint tiles = (model[0].layout.x - 1) / SweepTileSize + 1;
    if (id.x >= tiles)
        return;
    const uint index = solverDispatchId(id).y * tiles + id.x;
    const uint stride = sweepSettings[0].y;
    const uint prefix = id.x < stride ? 0 : scanInput[index - stride];
    scanOutput[index] = scanInput[index] + prefix;
}

[shader("compute")]
[numthreads(SweepTileSize, 1, 1)]
void sap_scan_world_tiles(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint tiles = (model[0].layout.x - 1) / SweepTileSize + 1;
    const uint base = solverDispatchId(group).y * tiles;
    const uint tilesPerLane = (tiles - 1) / SweepTileSize + 1;
    const uint first = lane * tilesPerLane;
    const uint end = min(first + tilesPerLane, tiles);
    uint total = 0;
    uint localPrefix[4];
    for (uint tile = first; tile < end; ++tile)
    {
        total += scanInput[base + tile];
        localPrefix[tile - first] = total;
    }
    const uint bank = scanTileRanges(lane, total);
    const uint preceding = rangeSums[bank][lane] - total;
    for (uint tile = first; tile < end; ++tile)
        scanOutput[base + tile] = preceding + localPrefix[tile - first];
}

float obbRadius(ProjectedBound shape, float3 axis)
{
    return abs(dot(shape.axisX.xyz, axis)) * shape.axisX.w + abs(dot(shape.axisY.xyz, axis)) * shape.axisY.w +
           abs(dot(shape.axisZ.xyz, axis)) * shape.axisZ.w;
}

bool separated(ProjectedBound a, ProjectedBound b, float3 offset, float3 axis, float margin)
{
    return obbRadius(a, axis) + obbRadius(b, axis) + margin < abs(dot(offset, axis));
}

bool boundsOverlap(ProjectedBound a, ProjectedBound b, CollisionPairRule rule, uint filters)
{
    const float margin = rule.pair >= 0 ? rule.margin : a.aabbHalfMargin.w + b.aabbHalfMargin.w;
    const float radiusA = a.originRadius.w;
    const float radiusB = b.originRadius.w;
    const float3 offset = b.originRadius.xyz - a.originRadius.xyz;
    if (radiusA == 0.0 || radiusB == 0.0)
    {
        if ((filters & FilterPlane) == 0)
            return true;
        return radiusA == 0.0 ? dot(offset, a.axisZ.xyz) <= radiusB + margin :
                                dot(-offset, b.axisZ.xyz) <= radiusA + margin;
    }
    const float radius = radiusA + radiusB + margin;
    if ((filters & FilterSphere) != 0 && dot(offset, offset) > radius * radius)
        return false;
    const float3 centerOffset = b.centerUpper.xyz - a.centerUpper.xyz;
    if ((filters & FilterAabb) != 0 &&
        any(abs(centerOffset) > a.aabbHalfMargin.xyz + b.aabbHalfMargin.xyz + margin))
        return false;
    if ((filters & FilterObb) != 0)
    {
        const bool alignedA = abs(a.axisX.x) + abs(a.axisY.y) + abs(a.axisZ.z) > 2.99999;
        if (!alignedA && (separated(a, b, centerOffset, a.axisX.xyz, margin) ||
                          separated(a, b, centerOffset, a.axisY.xyz, margin) ||
                          separated(a, b, centerOffset, a.axisZ.xyz, margin)))
            return false;
        const bool alignedB = abs(b.axisX.x) + abs(b.axisY.y) + abs(b.axisZ.z) > 2.99999;
        if (!alignedB && (separated(a, b, centerOffset, b.axisX.xyz, margin) ||
                          separated(a, b, centerOffset, b.axisY.xyz, margin) ||
                          separated(a, b, centerOffset, b.axisZ.xyz, margin)))
            return false;
    }
    return true;
}

bool makeCandidate<let TrackJoints : bool>(uint world, uint first, uint second, ProjectedBound one,
                                          ProjectedBound two, uint filters, out uint4 candidate)
{
    CollisionPairRule rule;
    if (TrackJoints)
        rule = collisionRuleWithJointState(world, model[0].layout.x, first, second, one.geometry, two.geometry,
                                           (filters & FilterParent) != 0, pairRules, sceneJointState);
    else
        rule = collisionRule(first, second, one.geometry, two.geometry, (filters & FilterParent) != 0, pairRules);
    candidate = uint4(0);
    if ((rule.pair < -1 && rule.sensor < 0) ||
        (!rule.distanceSensor && !boundsOverlap(one, two, rule, filters)))
        return false;
    const uint2 pair = one.geometry.x <= two.geometry.x ? uint2(first, second) : uint2(second, first);
    candidate = uint4(pair, asuint(rule.pair), asuint(rule.sensor));
    return true;
}

bool makeCandidateFromWorldBounds<let TrackJoints : bool>(uint world, uint base, uint count, uint first, uint second,
                                                          ProjectedBound one, uint4 bodyA, uint filters, bool noExceptions,
                                                          out uint4 candidate)
{
    candidate = uint4(0);
    const uint a = min(first, second);
    const bool hasException = !noExceptions && pairRules[a].w != pairRules[a + 1u].w;
    if (!hasException)
    {
        const uint4 bodyB = pairRules[second];
        const uint flags = bodyA.z | bodyB.z;
        const bool connected = (filters & FilterParent) != 0u && bodyA.x != 0u && bodyB.x != 0u &&
                               (bodyA.x == bodyB.y || bodyB.x == bodyA.y);
        if (bodyA.x == bodyB.x || (flags & 1u) == 0u || connected)
            return false;

        const float4 twoOriginRadius = worldBounds[base + second].originRadius;
        const float4 twoAabbHalfMargin = worldBounds[base + second].aabbHalfMargin;
        const float margin = one.aabbHalfMargin.w + twoAabbHalfMargin.w;
        const float radiusA = one.originRadius.w;
        const float radiusB = twoOriginRadius.w;
        const float3 offset = twoOriginRadius.xyz - one.originRadius.xyz;
        float4 twoCenterUpper = float4(0.0);
        float3 centerOffset = float3(0.0);
        if (radiusA == 0.0 || radiusB == 0.0)
        {
            if ((filters & FilterPlane) != 0)
            {
                const bool inHalfSpace = radiusA == 0.0
                                             ? dot(offset, one.axisZ.xyz) <= radiusB + margin
                                             : dot(-offset, worldBounds[base + second].axisZ.xyz) <= radiusA + margin;
                if (!inHalfSpace)
                    return false;
            }
        }
        else
        {
            const float radius = radiusA + radiusB + margin;
            if ((filters & FilterSphere) != 0 && dot(offset, offset) > radius * radius)
                return false;
            twoCenterUpper = worldBounds[base + second].centerUpper;
            centerOffset = twoCenterUpper.xyz - one.centerUpper.xyz;
            if ((filters & FilterAabb) != 0 &&
                any(abs(centerOffset) > one.aabbHalfMargin.xyz + twoAabbHalfMargin.xyz + margin))
                return false;
        }
        const uint4 twoGeom = worldBounds[base + second].geometry;
        const bool mask = ((one.geometry.z & twoGeom.w) | (twoGeom.z & one.geometry.w)) != 0u;
        if (!mask)
            return false;
        if ((filters & FilterObb) != 0 && radiusA != 0.0 && radiusB != 0.0)
        {
            ProjectedBound two;
            two.originRadius = twoOriginRadius;
            two.centerUpper = twoCenterUpper;
            two.aabbHalfMargin = twoAabbHalfMargin;
            two.geometry = twoGeom;
            two.axisX = worldBounds[base + second].axisX;
            two.axisY = worldBounds[base + second].axisY;
            two.axisZ = worldBounds[base + second].axisZ;
            const bool alignedA = abs(one.axisX.x) + abs(one.axisY.y) + abs(one.axisZ.z) > 2.99999;
            if (!alignedA && (separated(one, two, centerOffset, one.axisX.xyz, margin) ||
                              separated(one, two, centerOffset, one.axisY.xyz, margin) ||
                              separated(one, two, centerOffset, one.axisZ.xyz, margin)))
                return false;
            const bool alignedB = abs(two.axisX.x) + abs(two.axisY.y) + abs(two.axisZ.z) > 2.99999;
            if (!alignedB && (separated(one, two, centerOffset, two.axisX.xyz, margin) ||
                              separated(one, two, centerOffset, two.axisY.xyz, margin) ||
                              separated(one, two, centerOffset, two.axisZ.xyz, margin)))
                return false;
        }
        const bool trigger = (flags & 2u) != 0u;
        const uint triggerGeometry = (bodyA.z & 2u) == 0u ? second : ((bodyB.z & 2u) == 0u ? first : a);
        const uint2 pair = one.geometry.x <= twoGeom.x ? uint2(first, second) : uint2(second, first);
        candidate = uint4(pair, asuint(trigger ? OverlapTrigger : -1), asuint(trigger ? int(triggerGeometry) : -1));
        return true;
    }

    const uint4 twoGeom = worldBounds[base + second].geometry;
    CollisionPairRule rule;
    if (TrackJoints)
        rule = collisionRuleWithJointState(world, count, first, second, one.geometry, twoGeom,
                                           (filters & FilterParent) != 0, pairRules, sceneJointState);
    else
        rule = collisionRule(first, second, one.geometry, twoGeom, (filters & FilterParent) != 0, pairRules);
    if (rule.pair < -1 && rule.sensor < 0)
        return false;
    if (!rule.distanceSensor)
    {
        const float4 twoOriginRadius = worldBounds[base + second].originRadius;
        const float4 twoAabbHalfMargin = worldBounds[base + second].aabbHalfMargin;
        const float margin = rule.pair >= 0 ? rule.margin : one.aabbHalfMargin.w + twoAabbHalfMargin.w;
        const float radiusA = one.originRadius.w;
        const float radiusB = twoOriginRadius.w;
        const float3 offset = twoOriginRadius.xyz - one.originRadius.xyz;
        if (radiusA == 0.0 || radiusB == 0.0)
        {
            if ((filters & FilterPlane) != 0)
            {
                const bool inHalfSpace = radiusA == 0.0
                                             ? dot(offset, one.axisZ.xyz) <= radiusB + margin
                                             : dot(-offset, worldBounds[base + second].axisZ.xyz) <= radiusA + margin;
                if (!inHalfSpace)
                    return false;
            }
        }
        else
        {
            const float radius = radiusA + radiusB + margin;
            if ((filters & FilterSphere) != 0 && dot(offset, offset) > radius * radius)
                return false;
            const float4 twoCenterUpper = worldBounds[base + second].centerUpper;
            const float3 centerOffset = twoCenterUpper.xyz - one.centerUpper.xyz;
            if ((filters & FilterAabb) != 0 &&
                any(abs(centerOffset) > one.aabbHalfMargin.xyz + twoAabbHalfMargin.xyz + margin))
                return false;
            if ((filters & FilterObb) != 0)
            {
                ProjectedBound two;
                two.originRadius = twoOriginRadius;
                two.centerUpper = twoCenterUpper;
                two.axisX = worldBounds[base + second].axisX;
                two.axisY = worldBounds[base + second].axisY;
                two.axisZ = worldBounds[base + second].axisZ;
                two.aabbHalfMargin = twoAabbHalfMargin;
                two.geometry = twoGeom;
                const bool alignedA = abs(one.axisX.x) + abs(one.axisY.y) + abs(one.axisZ.z) > 2.99999;
                if (!alignedA && (separated(one, two, centerOffset, one.axisX.xyz, margin) ||
                                  separated(one, two, centerOffset, one.axisY.xyz, margin) ||
                                  separated(one, two, centerOffset, one.axisZ.xyz, margin)))
                    return false;
                const bool alignedB = abs(two.axisX.x) + abs(two.axisY.y) + abs(two.axisZ.z) > 2.99999;
                if (!alignedB && (separated(one, two, centerOffset, two.axisX.xyz, margin) ||
                                  separated(one, two, centerOffset, two.axisY.xyz, margin) ||
                                  separated(one, two, centerOffset, two.axisZ.xyz, margin)))
                    return false;
            }
        }
    }
    const uint2 pair = one.geometry.x <= twoGeom.x ? uint2(first, second) : uint2(second, first);
    candidate = uint4(pair, asuint(rule.pair), asuint(rule.sensor));
    return true;
}

void collideCandidateTile<let TrackJoints : bool, let PredictMesh : bool>(uint3 group, uint lane)
{
    const ModelDimensions size = model[0];
    const uint count = size.layout.x;
    const uint world = solverDispatchId(group).y;
    const uint4 settings = sweepSettings[0];
    if (lane == 0)
        tileCandidateCount.store(0);
    if (lane < count)
    {
        float lower;
        tileBounds[lane] = projectBound<PredictMesh>(world, lane, size, lower);
        projectedLowers[lane] = lower;
    }
    GroupMemoryBarrierWithGroupSync();

    if (lane < count)
    {
        const float lower = projectedLowers[lane];
        const float upper = tileBounds[lane].centerUpper.w;
        // Visit each pair once by walking half the tile cyclically. When
        // the tile is even, only one endpoint owns a diametrically opposite pair.
        const uint opposite = count / 2;
        for (uint offset = 1; offset <= opposite; ++offset)
        {
            const uint next = lane + offset;
            const uint other = next < count ? next : next - count;
            if (offset * 2 == count && lane > other)
                continue;
            const float otherLower = projectedLowers[other];
            const bool ordered = lower < otherLower || (lower == otherLower && lane < other);
            if (ordered ? otherLower > upper : lower > tileBounds[other].centerUpper.w)
                continue;
            const uint first = ordered ? lane : other;
            const uint second = ordered ? other : lane;
            uint4 candidate;
            if (!makeCandidate<TrackJoints>(world, first, second, tileBounds[first], tileBounds[second],
                                            settings.z, candidate))
                continue;
            const uint destination = tileCandidateCount.add(1);
            if (destination < settings.y)
                collisionPair[world * settings.y + destination] = candidate;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0)
        collisionCount[world].store(tileCandidateCount.load());
}

uint reserveSweepCandidates<let Bounded : bool>(uint world, uint amount, uint capacity)
{
    if (!Bounded)
        return collisionCount[world].add(amount);
    // One reservation per active lane can be outstanding. With room for the
    // rounded-up geometry dispatch, a fetch-add cannot wrap even while peers
    // are returning excess reservations. Keep the first overflow as a marker.
    const uint count = model[0].layout.x;
    if (capacity <= 0x7fffffffu && count <= 0xffffffffu - capacity - SweepTileSize)
    {
        const uint first = collisionCount[world].add(amount);
        const uint keep = min(amount, capacity + 1u - min(first, capacity + 1u));
        if (keep < amount)
            collisionCount[world].sub(amount - keep);
        return min(first, capacity);
    }
    uint observed = collisionCount[world].load();
    while (observed <= capacity)
    {
        const uint next = observed + min(amount, capacity + 1u - observed);
        const uint prior = collisionCount[world].compareExchange(observed, next);
        if (prior == observed)
            return observed;
        observed = prior;
    }
    return capacity;
}

void storeSweepCandidate<let Bounded : bool>(uint world, uint capacity, bool valid, uint4 candidate)
{
#ifndef INX_SHADER_TARGET_WGSL
    const uint warpTotal = WaveActiveCountBits(valid);
    if (warpTotal != 0u)
    {
        const uint warpRank = WavePrefixCountBits(valid);
        uint warpBase = 0u;
        if (WaveIsFirstLane())
            warpBase = reserveSweepCandidates<Bounded>(world, warpTotal, capacity);
        warpBase = WaveReadLaneFirst(warpBase);
        if (valid && warpBase + warpRank < capacity)
            collisionPair[world * capacity + warpBase + warpRank] = candidate;
    }
#else
    if (valid)
    {
        const uint destination = reserveSweepCandidates<Bounded>(world, 1u, capacity);
        if (destination < capacity)
            collisionPair[world * capacity + destination] = candidate;
    }
#endif
}

void emitSweepPairs<let TrackJoints : bool>(uint3 id)
{
    const uint4 settings = sweepSettings[0];
    const uint count = model[0].layout.x;
    const uint world = solverDispatchId(id).y;
    const uint base = world * count;
    const uint tiles = (count - 1) / SweepTileSize + 1;
    const uint tileBase = world * tiles;
    const uint workCount = tilePrefix[tileBase + tiles - 1];
    const uint workers = max(1u, settings.w);
    const uint quotient = workCount / workers;
    const uint remainder = workCount % workers;
    const uint worker = min(id.x, workers);
    const uint workBegin = worker * quotient + min(worker, remainder);
    const uint steps = worker < workers ? quotient + uint(worker < remainder) : 0u;
    const uint span = quotient + uint(remainder != 0u);
    const bool noExceptions = count > 0u && pairRules[0].w == pairRules[count].w;

    uint cachedTile = NoIndex;
    uint cachedTileStart = 0;
    uint cachedTileEnd = 0;
    uint cachedLo = NoIndex;
    uint cachedPrevious = 0;
    uint cachedUpper = 0;
    uint cachedFirst = 0;
    ProjectedBound cachedFirstBound;
    uint4 cachedFirstRule = uint4(0);
    for (uint step = 0u; step < span; ++step)
    {
        bool valid = false;
        uint4 candidate = uint4(0);
        if (step < steps)
        {
            const uint work = workBegin + step;
            if (cachedTile == NoIndex || work >= cachedTileEnd)
            {
                uint firstTile = cachedTile == NoIndex ? 0 : cachedTile + 1;
                uint lastTile = tiles;
                bool resolvedTile = false;
                if (cachedTile != NoIndex && firstTile < lastTile)
                {
                    const uint nextEnd = tilePrefix[tileBase + firstTile];
                    if (nextEnd > work)
                    {
                        cachedTile = firstTile;
                        cachedTileStart = cachedTileEnd;
                        cachedTileEnd = nextEnd;
                        cachedLo = NoIndex;
                        resolvedTile = true;
                    }
                    else
                    {
                        ++firstTile;
                    }
                }
                if (!resolvedTile)
                {
                    while (firstTile < lastTile)
                    {
                        const uint split = (firstTile + lastTile) / 2;
                        if (tilePrefix[tileBase + split] > work)
                            lastTile = split;
                        else
                            firstTile = split + 1;
                    }
                    cachedTile = firstTile;
                    cachedTileStart = firstTile == 0 ? 0 : tilePrefix[tileBase + firstTile - 1];
                    cachedTileEnd = tilePrefix[tileBase + firstTile];
                    cachedLo = NoIndex;
                }
            }
            const uint tileWork = work - cachedTileStart;
            if (cachedLo == NoIndex || tileWork >= cachedUpper)
            {
                const uint tileIndexBase = cachedTile * SweepTileSize;
                uint lo = cachedLo == NoIndex ? tileIndexBase : cachedLo + 1;
                uint hi = min(tileIndexBase + SweepTileSize, count);
                bool resolvedNext = false;
                if (cachedLo != NoIndex && lo < hi)
                {
                    const uint nextUpper = scanInput[base + lo];
                    if (nextUpper > tileWork)
                    {
                        cachedLo = lo;
                        cachedPrevious = cachedUpper;
                        cachedUpper = nextUpper;
                        resolvedNext = true;
                    }
                    else
                    {
                        ++lo;
                    }
                }
                if (!resolvedNext)
                {
                    while (lo < hi)
                    {
                        const uint split = (lo + hi) / 2;
                        if (scanInput[base + split] > tileWork)
                            hi = split;
                        else
                            lo = split + 1;
                    }
                    cachedLo = lo;
                    cachedPrevious = lo == tileIndexBase ? 0 : scanInput[base + lo - 1];
                    cachedUpper = scanInput[base + lo];
                }
                cachedFirst = sortInput[base + cachedLo].geometry;
                cachedFirstBound = worldBounds[base + cachedFirst];
                cachedFirstRule = pairRules[cachedFirst];
            }
            const uint second = sortInput[base + cachedLo + tileWork - cachedPrevious + 1].geometry;
            valid = makeCandidateFromWorldBounds<TrackJoints>(world, base, count, cachedFirst, second,
                                                              cachedFirstBound, cachedFirstRule, settings.z,
                                                              noExceptions, candidate);
        }
        storeSweepCandidate<false>(world, settings.y, valid, candidate);
    }
}

void emitGeometryPairs<let TrackJoints : bool>(uint3 id, uint lane)
{
    const uint count = model[0].layout.x;
    const uint4 settings = sweepSettings[0];
    const uint world = solverDispatchId(id).y;
    const uint base = world * count;
    const bool noExceptions = pairRules[0].w == pairRules[count].w;
    const uint tile = id.x - lane;
    // Eight lanes share each geometry's bound and visit consecutive neighbors.
    // Adjacent inclusive tile-prefix differences recover the exact uint length
    // even when the tile total wraps. No world-wide pair index is needed.
    const uint teamSize = 8u;
    for (uint row = tile + lane / teamSize; row < min(tile + SweepTileSize, count); row += SweepTileSize / teamSize)
    {
        const uint previous = row == tile ? 0u : scanInput[base + row - 1u];
        const uint length = scanInput[base + row] - previous;
        const uint first = sortInput[base + row].geometry;
        const ProjectedBound one = worldBounds[base + first];
        const uint4 oneRule = pairRules[first];
        for (uint offset = lane % teamSize; offset < length; offset += teamSize)
        {
            const uint second = sortInput[base + row + 1u + offset].geometry;
            uint4 candidate;
            const bool valid = makeCandidateFromWorldBounds<TrackJoints>(
                world, base, count, first, second, one, oneRule, settings.z, noExceptions, candidate);
            storeSweepCandidate<true>(world, settings.y, valid, candidate);
        }
    }
}

[shader("compute")]
[numthreads(SweepTileSize, 1, 1)]
void collide_candidate_tile(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    collideCandidateTile<false, false>(group, lane);
}

[shader("compute")]
[numthreads(SweepTileSize, 1, 1)]
void collide_candidate_tile_with_joint_state(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    collideCandidateTile<true, false>(group, lane);
}

[shader("compute")]
[numthreads(SweepTileSize, 1, 1)]
void collide_candidate_tile_with_mesh_motion(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    collideCandidateTile<false, true>(group, lane);
}

[shader("compute")]
[numthreads(SweepTileSize, 1, 1)]
void collide_candidate_tile_with_mesh_motion_and_joint_state(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    collideCandidateTile<true, true>(group, lane);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void sap_emit_pairs(uint3 id : SV_DispatchThreadID)
{
    emitSweepPairs<false>(id);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void sap_emit_pairs_with_joint_state(uint3 id : SV_DispatchThreadID)
{
    emitSweepPairs<true>(id);
}

[shader("compute")]
[numthreads(SweepTileSize, 1, 1)]
void sap_emit_geometry_pairs(uint3 id : SV_DispatchThreadID, uint lane : SV_GroupIndex)
{
    emitGeometryPairs<false>(id, lane);
}

[shader("compute")]
[numthreads(SweepTileSize, 1, 1)]
void sap_emit_geometry_pairs_with_joint_state(uint3 id : SV_DispatchThreadID, uint lane : SV_GroupIndex)
{
    emitGeometryPairs<true>(id, lane);
}

uint2 sapAdd64(uint2 a, uint2 b)
{
    const uint lo = a.x + b.x;
    return uint2(lo, a.y + b.y + uint(lo < a.x));
}

bool sapGreater64(uint2 a, uint2 b)
{
    return a.y > b.y || (a.y == b.y && a.x > b.x);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void sap_widen_tiles_64(uint3 id : SV_DispatchThreadID)
{
    const uint tiles = (model[0].layout.x - 1u) / SweepTileSize + 1u;
    if (id.x >= tiles)
        return;
    const uint index = solverDispatchId(id).y * tiles + id.x;
    scanOutput64[index] = uint2(scanInput[index], 0u);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void sap_scan_tiles_64(uint3 id : SV_DispatchThreadID)
{
    const uint tiles = (model[0].layout.x - 1u) / SweepTileSize + 1u;
    if (id.x >= tiles)
        return;
    const uint index = solverDispatchId(id).y * tiles + id.x;
    const uint stride = sweepSettings[0].y;
    const uint2 prefix = id.x < stride ? uint2(0u) : scanInput64[index - stride];
    scanOutput64[index] = sapAdd64(scanInput64[index], prefix);
}

void emitSweepPairs64<let TrackJoints : bool>(uint3 id)
{
    const uint4 settings = sweepSettings[0];
    const uint count = model[0].layout.x;
    const uint world = solverDispatchId(id).y;
    const uint base = world * count;
    const uint tiles = (count - 1u) / SweepTileSize + 1u;
    const uint tileBase = world * tiles;
    const uint2 workCount = tilePrefix64[tileBase + tiles - 1u];
    const uint workers = max(1u, settings.w);

    // SweepEmitWorkers supplies a power of two for wide prefixes. A 16-bit
    // division digit cannot hold the remainder when there are >65536 lanes.
    const uint shift = countbits(workers - 1u);
    const uint quotient = (workCount.x >> shift) | (workCount.y << (32u - shift));
    const uint remainder = workCount.x & (workers - 1u);
    const uint worker = min(id.x, workers);
    // Exact 32x32 -> 64 product without requiring shaderInt64.
    const uint a = quotient & 0xffffu, b = quotient >> 16u;
    const uint c = worker & 0xffffu, d = worker >> 16u;
    const uint bc = b * c + ((a * c) >> 16u);
    const uint ad = a * d + (bc & 0xffffu);
    const uint2 prod = uint2(quotient * worker, b * d + (bc >> 16u) + (ad >> 16u));
    const uint2 workBegin = sapAdd64(prod, uint2(min(worker, remainder), 0u));
    const uint steps = worker < workers ? quotient + uint(worker < remainder) : 0u;
    const uint span = quotient + uint(remainder != 0u);
    const bool noExceptions = count > 0u && pairRules[0].w == pairRules[count].w;

    uint cachedTile = NoIndex;
    uint2 cachedTileStart = uint2(0u);
    uint2 cachedTileEnd = uint2(0u);
    uint cachedLo = NoIndex;
    uint cachedPrevious = 0u;
    uint cachedUpper = 0u;
    uint cachedFirst = 0u;
    ProjectedBound cachedFirstBound;
    uint4 cachedFirstRule = uint4(0u);
    for (uint step = 0u; step < span; ++step)
    {
        bool valid = false;
        uint4 candidate = uint4(0u);
        if (step < steps)
        {
            const uint2 work = sapAdd64(workBegin, uint2(step, 0u));
            if (cachedTile == NoIndex || !sapGreater64(cachedTileEnd, work))
            {
                uint firstTile = cachedTile == NoIndex ? 0u : cachedTile + 1u;
                uint lastTile = tiles;
                bool resolvedTile = false;
                if (cachedTile != NoIndex && firstTile < lastTile)
                {
                    const uint2 nextEnd = tilePrefix64[tileBase + firstTile];
                    if (sapGreater64(nextEnd, work))
                    {
                        cachedTile = firstTile;
                        cachedTileStart = cachedTileEnd;
                        cachedTileEnd = nextEnd;
                        cachedLo = NoIndex;
                        resolvedTile = true;
                    }
                    else
                    {
                        ++firstTile;
                    }
                }
                if (!resolvedTile)
                {
                    while (firstTile < lastTile)
                    {
                        const uint split = (firstTile + lastTile) / 2u;
                        if (sapGreater64(tilePrefix64[tileBase + split], work))
                            lastTile = split;
                        else
                            firstTile = split + 1u;
                    }
                    cachedTile = firstTile;
                    cachedTileStart = firstTile == 0u ? uint2(0u) : tilePrefix64[tileBase + firstTile - 1u];
                    cachedTileEnd = tilePrefix64[tileBase + firstTile];
                    cachedLo = NoIndex;
                }
            }
            const uint tileWork = work.x - cachedTileStart.x;
            if (cachedLo == NoIndex || tileWork >= cachedUpper)
            {
                const uint tileIndexBase = cachedTile * SweepTileSize;
                uint lo = cachedLo == NoIndex ? tileIndexBase : cachedLo + 1u;
                uint hi = min(tileIndexBase + SweepTileSize, count);
                bool resolvedNext = false;
                if (cachedLo != NoIndex && lo < hi)
                {
                    const uint nextUpper = scanInput[base + lo];
                    if (nextUpper > tileWork)
                    {
                        cachedLo = lo;
                        cachedPrevious = cachedUpper;
                        cachedUpper = nextUpper;
                        resolvedNext = true;
                    }
                    else
                    {
                        ++lo;
                    }
                }
                if (!resolvedNext)
                {
                    while (lo < hi)
                    {
                        const uint split = (lo + hi) / 2u;
                        if (scanInput[base + split] > tileWork)
                            hi = split;
                        else
                            lo = split + 1u;
                    }
                    cachedLo = lo;
                    cachedPrevious = lo == tileIndexBase ? 0u : scanInput[base + lo - 1u];
                    cachedUpper = scanInput[base + lo];
                }
                cachedFirst = sortInput[base + cachedLo].geometry;
                cachedFirstBound = worldBounds[base + cachedFirst];
                cachedFirstRule = pairRules[cachedFirst];
            }
            const uint second = sortInput[base + cachedLo + tileWork - cachedPrevious + 1u].geometry;
            valid = makeCandidateFromWorldBounds<TrackJoints>(world, base, count, cachedFirst, second,
                                                              cachedFirstBound, cachedFirstRule, settings.z,
                                                              noExceptions, candidate);
        }
        storeSweepCandidate<true>(world, settings.y, valid, candidate);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void sap_emit_pairs_64(uint3 id : SV_DispatchThreadID)
{
    emitSweepPairs64<false>(id);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void sap_emit_pairs_64_with_joint_state(uint3 id : SV_DispatchThreadID)
{
    emitSweepPairs64<true>(id);
}
