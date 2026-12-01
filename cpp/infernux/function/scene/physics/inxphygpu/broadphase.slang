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

groupshared float projectedLowers[SweepTileSize];
groupshared uint rangeSums[2][SweepTileSize];
groupshared ProjectedBound tileBounds[SweepTileSize];
groupshared Atomic<uint> tileCandidateCount;

bool precedes(SortKey a, SortKey b)
{
    return a.lower < b.lower || (a.lower == b.lower && a.geometry < b.geometry);
}

ProjectedBound projectBound(uint world, uint geometry, ModelDimensions size, out float lower)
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

[shader("compute")]
[numthreads(SweepTileSize, 1, 1)]
void sap_project_tiles(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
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
        const ProjectedBound bound = projectBound(world, geometry, size, lower);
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

void collideCandidateTile<let TrackJoints : bool>(uint3 group, uint lane)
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
        tileBounds[lane] = projectBound(world, lane, size, lower);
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
    const uint span = (workCount + workers - 1u) / workers;
    const uint workBegin = id.x * span;
    const uint workEnd = id.x < workers ? min(workBegin + span, workCount) : workBegin;

    uint cachedTile = NoIndex;
    uint cachedTileStart = 0;
    uint cachedTileEnd = 0;
    uint cachedLo = NoIndex;
    uint cachedPrevious = 0;
    uint cachedUpper = 0;
    uint cachedFirst = 0;
    ProjectedBound cachedFirstBound;
    for (uint step = 0u; step < span; ++step)
    {
        const uint work = workBegin + step;
        bool valid = false;
        uint4 candidate = uint4(0);
        if (work < workEnd)
        {
            if (cachedTile == NoIndex || work >= cachedTileEnd)
            {
                uint firstTile = cachedTile == NoIndex ? 0 : cachedTile + 1;
                uint lastTile = tiles;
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
            const uint tileWork = work - cachedTileStart;
            if (cachedLo == NoIndex || tileWork >= cachedUpper)
            {
                const uint tileIndexBase = cachedTile * SweepTileSize;
                uint lo = cachedLo == NoIndex ? tileIndexBase : cachedLo + 1;
                uint hi = min(tileIndexBase + SweepTileSize, count);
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
                cachedFirst = sortInput[base + lo].geometry;
                cachedFirstBound = worldBounds[base + cachedFirst];
            }
            const uint second = sortInput[base + cachedLo + tileWork - cachedPrevious + 1].geometry;
            valid = makeCandidate<TrackJoints>(world, cachedFirst, second, cachedFirstBound,
                                               worldBounds[base + second], settings.z, candidate);
        }
#ifndef INX_SHADER_TARGET_WGSL
        const uint warpTotal = WaveActiveCountBits(valid);
        if (warpTotal != 0u)
        {
            const uint warpRank = WavePrefixCountBits(valid);
            uint warpBase = 0u;
            if (WaveIsFirstLane())
                warpBase = collisionCount[world].add(warpTotal);
            warpBase = WaveReadLaneFirst(warpBase);
            if (valid && (warpBase + warpRank) < settings.y)
                collisionPair[world * settings.y + warpBase + warpRank] = candidate;
        }
#else
        if (valid)
        {
            const uint destination = collisionCount[world].add(1);
            if (destination < settings.y)
                collisionPair[world * settings.y + destination] = candidate;
        }
#endif
    }
}

[shader("compute")]
[numthreads(SweepTileSize, 1, 1)]
void collide_candidate_tile(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    collideCandidateTile<false>(group, lane);
}

[shader("compute")]
[numthreads(SweepTileSize, 1, 1)]
void collide_candidate_tile_with_joint_state(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    collideCandidateTile<true>(group, lane);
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
