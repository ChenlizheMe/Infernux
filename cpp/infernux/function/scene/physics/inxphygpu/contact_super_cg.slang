// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
// Multi-workgroup parallel primal CG solver for large connected rigid-body islands (> LocalCgDofLimit DOFs).

#pragma once

static const uint SuperBlockGroup = 32;
static const uint SuperDofGroup = SuperBlockGroup * SceneBlockDofs; // 192 threads = 32 6-DOF bodies
static const uint SuperRowGroup = 256;
static const uint SuperReduceGroup = 256;
static const uint SuperStateWords = 11; // 11 uint4 records per super-island

// Header words: [0]=superCount, [1]=runningCount, [2]=dofTileAlloc, [3]=rowTileAlloc,
// [4]=runningSearchCount, [5]=warmResetCount, [6]=largestWarmResetGrid
[[vk::binding(46, 0)]] RWStructuredBuffer<Atomic<uint>> superHeader;
[[vk::binding(47, 0)]] RWStructuredBuffer<uint4> superState;
[[vk::binding(48, 0)]] RWStructuredBuffer<float4> superPartials;
// Indirect grids (7 uint4s):
//   [0] reserved
//   [1] dofBlockGrid     (ceil(maxBlocks / 32),        K_super, 1)  -- scan tiles
//   [2] islandCtrlGrid   (1,                           K_super, 1)  -- prefix finalize
//   [3] activeDofGrid    (ceil(maxBlocks / 32),        K_super, 1)  -- zeroed when all islands converge
//   [4] activeRowGrid    (ceil(maxRows / 256),         K_super, 1)  -- scatter, write_ray, eval_origin
//   [5] activeApplyGrid  (ceil(max(dofs, rows) / 256), K_super, 1)  -- apply_step
//   [6] searchRowGrid    (ceil(maxRows / 256),         K_super, 1)  -- zeroed when line search converges
[[vk::binding(49, 0)]] RWStructuredBuffer<Atomic<uint>> superDispatches;
[[vk::binding(42, 0)]] RWStructuredBuffer<uint4> superDotDispatch;
[[vk::binding(44, 0)]] RWStructuredBuffer<uint4> superResetDispatch;
[[vk::binding(45, 0)]] RWStructuredBuffer<uint4> superSearchDispatch;

groupshared float superSharedGrad[SuperDofGroup];
groupshared float superSharedPrecond[SuperDofGroup];
groupshared uint superScanBuf[2][SuperDofGroup];
groupshared float4 superWaveScratch[SuperRowGroup];

float4 reduceSuperGroup(float4 val, uint lane, uint width)
{
    __target_switch
    {
    case spirv:
        const float4 wsum = WaveActiveSum(val);
        const uint wsize = WaveGetLaneCount();
        if (wsize >= width)
            return wsum;
        if (WaveIsFirstLane())
            superWaveScratch[lane / wsize] = wsum;
        GroupMemoryBarrierWithGroupSync();
        const uint waves = (width + wsize - 1u) / wsize;
        const float4 partial = lane < waves ? superWaveScratch[lane] : float4(0.0);
        const float4 total = WaveActiveSum(partial);
        if (lane == 0u)
            superWaveScratch[0] = total;
        GroupMemoryBarrierWithGroupSync();
        const float4 result = superWaveScratch[0];
        // The first wave writes slot 0 again in the next reduction; every wave must read this total first.
        GroupMemoryBarrierWithGroupSync();
        return result;
    default:
        superWaveScratch[lane] = val;
        GroupMemoryBarrierWithGroupSync();
        for (uint s = width / 2u; s > 0u; s >>= 1u)
        {
            if (lane < s && lane + s < width)
                superWaveScratch[lane] += superWaveScratch[lane + s];
            GroupMemoryBarrierWithGroupSync();
        }
        const float4 outVal = superWaveScratch[0];
        GroupMemoryBarrierWithGroupSync();
        return outVal;
    }
}

struct SuperIslandDesc
{
    uint world;
    uint rowCount;
    uint memberCount;
    uint firstRow;
    uint firstBlock;
    uint blockMap;
    uint transposeBase;
    uint packedDofBase;
    uint dofTileOffset;
    uint dofTileCount;
    uint rowTileOffset;
    uint rowTileCount;
};

SuperIslandDesc loadSuperDesc(uint s)
{
    const uint b = SuperStateWords * s;
    const uint4 r0 = superState[b + 0u];
    const uint4 r1 = superState[b + 1u];
    const uint4 r2 = superState[b + 2u];
    return {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w, r2.x, r2.y, r2.z, r2.w};
}

CgRegion superCgRegion(SuperIslandDesc d)
{
    return {d.memberCount * SceneBlockDofs, d.firstBlock, d.blockMap, d.firstRow, d.transposeBase, SuperRowGroup};
}

uint superRowPartialBase()
{
    // Placed right after the worst-case DOF tile partials for the batch:
    // each world has at most (blocks / SuperBlockGroup) + (blocks / (SuperIslandMaxLocalBlocks + 1) + 1) DOF tiles.
    const uint worlds = settings[1].z;
    const uint blocks = cgOptions[3].x;
    const uint maxSuperPerWorld = blocks / (SuperIslandMaxLocalBlocks + 1u) + 1u;
    const uint maxDofTilesPerWorld = (blocks + SuperBlockGroup - 1u) / SuperBlockGroup + maxSuperPerWorld;
    return worlds * maxDofTilesPerWorld;
}

void registerSuperIsland(uint world, uint rowsInIsland, uint memberCount, uint firstRow, uint firstBlock,
                         uint blockMap, uint transposeOffset, uint packedBlockOffset)
{
    const uint s = superHeader[0].add(1u);
    superHeader[1].add(1u);
    const uint dofs = memberCount * SceneBlockDofs;
    const uint dofTiles = (memberCount + SuperBlockGroup - 1u) / SuperBlockGroup;
    const uint rowTiles = (rowsInIsland + SuperRowGroup - 1u) / SuperRowGroup;
    const uint initTiles = (max(dofs, rowsInIsland) + SuperRowGroup - 1u) / SuperRowGroup;
    const uint dofTileOffset = superHeader[2].add(dofTiles);
    const uint rowTileOffset = superHeader[3].add(rowTiles);

    const uint b = SuperStateWords * s;
    const uint packedDofBase = (world * cgOptions[3].x + packedBlockOffset) * SceneBlockDofs;
    superState[b + 0u] = uint4(world, rowsInIsland, memberCount, firstRow);
    superState[b + 1u] = uint4(firstBlock, blockMap, transposeOffset, packedDofBase);
    superState[b + 2u] = uint4(dofTileOffset, dofTiles, rowTileOffset, rowTiles);
    superState[b + 3u] = uint4(0u, Running, rowsInIsland, 0u);
    superState[b + 4u] = uint4(0u);
    superState[b + 5u] = uint4(0u);
    superState[b + 6u] = uint4(0u);
    superState[b + 7u] = uint4(0u);
    superState[b + 8u] = uint4(0u);
    superState[b + 9u] = uint4(0u);
    superState[b + 10u] = uint4(0u);

    const uint countY = s + 1u;
    superHeader[6].max(initTiles);
    superDispatches[1 * 4 + 0].max(dofTiles);
    superDispatches[1 * 4 + 1].max(countY);
    superDispatches[2 * 4 + 0].max(1u);
    superDispatches[2 * 4 + 1].max(countY);
    superDispatches[3 * 4 + 0].max(dofTiles);
    superDispatches[3 * 4 + 1].max(countY);
    superDispatches[4 * 4 + 0].max(rowTiles);
    superDispatches[4 * 4 + 1].max(countY);
    superDispatches[5 * 4 + 0].max(initTiles);
    superDispatches[5 * 4 + 1].max(countY);
    superDispatches[6 * 4 + 0].max(rowTiles);
    superDispatches[6 * 4 + 1].max(countY);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void reset_super_island_work(uint lane : SV_GroupIndex)
{
    if (lane < 8u)
        superHeader[lane].store(0u);
    if (lane < 7u)
    {
        superDispatches[lane * 4u + 0u].store(0u);
        superDispatches[lane * 4u + 1u].store(0u);
        superDispatches[lane * 4u + 2u].store(1u);
        superDispatches[lane * 4u + 3u].store(0u);
    }
    if (lane == 0u)
    {
        superDotDispatch[0] = uint4(0u, 0u, 1u, 0u);
        superResetDispatch[0] = uint4(0u, 0u, 1u, 0u);
        superSearchDispatch[0] = uint4(0u, 0u, 1u, 0u);
    }
}

// Pass 0a: Zero per-DOF transpose cursors and compute M*a + Gauss warmstart cost terms.
[shader("compute")]
[numthreads(SuperDofGroup, 1, 1)]
void super_zero_cursors(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint s = group.y;
    if (s >= superHeader[0].load())
        return;
    const SuperIslandDesc d = loadSuperDesc(s);
    if (group.x >= d.dofTileCount)
        return;
    const uint localDof = group.x * SuperDofGroup + lane;
    const uint dofs = d.memberCount * SceneBlockDofs;
    const uint cursorBase = islandCursorBase(d.packedDofBase);
    float trace = 0.0;
    float gaussWarm = 0.0;
    if (localDof < dofs)
    {
        remainingIslands[cursorBase + localDof].store(0u);
        const uint origBlock = islandWork[d.firstBlock + localDof / SceneBlockDofs];
        const uint axis = localDof % SceneBlockDofs;
        const uint globalDof = SceneBlockDofs * origBlock + axis;
        const uint idx = d.world * settings[1].y + globalDof;
        const float aWarm = acceleration[idx];
        const float aSmooth = islandSmoothAcceleration[idx];
        const float ma = multiplySceneMass<false>(d.world, globalDof);
        massProducts[idx] = float2(ma, 0.0);
        directionHistory[idx] = float4(0.0, 0.0, aSmooth - aWarm, 0.0);
        gaussWarm = 0.5 * (aWarm - aSmooth) * (ma - smoothForce[idx]);
        const uint massBase = d.world * cgOptions[0].z;
        trace = massMatrix[massBase + origBlock * sceneMassRow(SceneBlockDofs) + sceneMassRow(axis) + axis];
    }
    const float4 tileSums = reduceSuperGroup(float4(trace, 0.0, gaussWarm, 0.0), lane, SuperDofGroup);
    if (lane == 0u)
        superPartials[d.dofTileOffset + group.x] = tileSums;
}

// Pass 0b: Count transpose entries per DOF, initialize row residuals/forces, and evaluate warmstart delta cost.
[shader("compute")]
[numthreads(SuperRowGroup, 1, 1)]
void super_count_and_init_rows(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint s = group.y;
    if (s >= superHeader[0].load())
        return;
    const SuperIslandDesc d = loadSuperDesc(s);
    if (group.x >= d.rowTileCount)
        return;
    const uint r = group.x * SuperRowGroup + lane;
    float rowDeltaCost = 0.0;
    if (r < d.rowCount)
    {
        const CgRegion region = superCgRegion(d);
        const uint row = islandWork[d.firstRow + r];
        const uint cursorBase = islandCursorBase(d.packedDofBase);
        const uint4 limits = settings[0];
        const uint rowBase = d.world * limits.z;
        const uint entryBase = d.world * limits.w;
        const uint rowIdx = rowBase + row;
        const ConstraintRow rowVal = rows[rowIdx];
        const uint colBase = entryBase + rowVal.layout.x;
        for (uint i = 0u; i < rowVal.layout.y; ++i)
        {
            const ConstraintColumn col = columns[colBase + i];
            if (col.value != 0.0)
            {
                const uint localDof = islandDofIndex(region, col.dof);
                remainingIslands[cursorBase + localDof].add(1u);
            }
        }
        const bool elliptic = (settings[1].w & EllipticCone) != 0u;
        const float ratio = asfloat(settings[2u + d.world].y);
        const uint contactBase = d.world * limits.y;
        if (ownsContactBlock(rowVal))
        {
            // One owner thread initializes, writes the rays of and prices the whole contact, so no
            // row is read while another thread is still writing it.
            if (rowVal.layout.w == 0u)
            {
                updateConstraintRows<true>(d.world, rowIdx, 0.0);
                const uint count = contacts[contactBase + rowVal.layout.z].geometry.z;
                writeConstraintRay(d.world, rowIdx, rowVal);
                for (uint j = 1u; j < count; ++j)
                    writeConstraintRay(d.world, rowIdx + j, rows[rowIdx + j]);
                rowDeltaCost = cgRowRay(rowIdx, contactBase, elliptic, ratio, 1.0).x;
            }
        }
        else if (rowVal.kind != ContactFrictionRow)
        {
            updateConstraintRows<true>(d.world, rowIdx, 0.0);
            writeConstraintRay(d.world, rowIdx, rowVal);
            if (rowVal.kind == EqualityRow)
            {
                const ConstraintSolveState cs = constraintState[rowIdx];
                rowDeltaCost = rowVal.diagonal * cs.ray * (cs.residual + 0.5 * cs.ray);
            }
            else
            {
                rowDeltaCost = cgRowRay(rowIdx, contactBase, elliptic, ratio, 1.0).x;
            }
        }
    }
    const float tileDeltaCost = reduceSuperGroup(float4(rowDeltaCost, 0.0, 0.0, 0.0), lane, SuperRowGroup).x;
    if (lane == 0u)
        superPartials[superRowPartialBase() + 4u * (d.rowTileOffset + group.x) + 0u] =
            float4(tileDeltaCost, 0.0, 0.0, 0.0);
}

// Pass 0c: Scan transpose counts within each 192-DOF tile and reset per-DOF cursors to 0 for scatter.
[shader("compute")]
[numthreads(SuperDofGroup, 1, 1)]
void super_scan_transpose_tiles(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint s = group.y;
    if (s >= superHeader[0].load())
        return;
    const SuperIslandDesc d = loadSuperDesc(s);
    if (group.x >= d.dofTileCount)
        return;
    const uint localDof = group.x * SuperDofGroup + lane;
    const uint dofs = d.memberCount * SceneBlockDofs;
    const uint cursorBase = islandCursorBase(d.packedDofBase);
    uint count = 0u;
    if (localDof < dofs)
        count = remainingIslands[cursorBase + localDof].exchange(0u);

    uint bank = 0u;
    uint inclusive = count;
    superScanBuf[0][lane] = inclusive;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 1u; stride < SuperDofGroup; stride <<= 1u)
    {
        if (lane >= stride)
            inclusive += superScanBuf[bank][lane - stride];
        bank ^= 1u;
        superScanBuf[bank][lane] = inclusive;
        GroupMemoryBarrierWithGroupSync();
    }
    if (localDof < dofs)
    {
        const uint scratch = islandDofScratch(d.packedDofBase + localDof);
        islandWork[scratch + 0u] = inclusive - count; // Tile-local exclusive offset
        islandWork[scratch + 1u] = count;             // Column count for this DOF
    }
    if (lane == SuperDofGroup - 1u)
    {
        float4 slot = superPartials[d.dofTileOffset + group.x];
        slot.y = asfloat(inclusive);
        superPartials[d.dofTileOffset + group.x] = slot;
    }
}

// Pass 0d: Prefix-sum DOF tile totals per super-island, check warmstart cost guard, and arm indirect grids.
[shader("compute")]
[numthreads(SuperReduceGroup, 1, 1)]
void super_finalize_transpose_prefix(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint K = superHeader[0].load();
    const uint s = group.y;
    if (s >= K)
        return;
    const SuperIslandDesc d = loadSuperDesc(s);
    float2 dofPart = float2(0.0);
    for (uint t = lane; t < d.dofTileCount; t += SuperReduceGroup)
        dofPart += superPartials[d.dofTileOffset + t].xz;
    const float2 dofTotals = reduceSuperGroup(float4(dofPart, 0.0, 0.0), lane, SuperReduceGroup).xy;
    const float trace = dofTotals.x;
    const float gaussWarm = dofTotals.y;

    const uint rowBase = superRowPartialBase();
    float rowDeltaPart = 0.0;
    for (uint t = lane; t < d.rowTileCount; t += SuperReduceGroup)
        rowDeltaPart += superPartials[rowBase + 4u * (d.rowTileOffset + t) + 0u].x;
    const float rowDeltaCost = reduceSuperGroup(float4(rowDeltaPart, 0.0, 0.0, 0.0), lane, SuperReduceGroup).x;

    // Sequential prefix across tile totals in chunks of 256 tiles (256 * 192 = 49,152 DOFs per chunk!).
    uint runningOffset = 0u;
    for (uint base = 0u; base < d.dofTileCount; base += SuperReduceGroup)
    {
        const uint t = base + lane;
        const uint tileTotal = t < d.dofTileCount ? asuint(superPartials[d.dofTileOffset + t].y) : 0u;
        superWaveScratch[lane].x = asfloat(tileTotal);
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0u)
        {
            uint acc = runningOffset;
            const uint limit = min(SuperReduceGroup, d.dofTileCount - base);
            for (uint i = 0u; i < limit; ++i)
            {
                const uint c = asuint(superWaveScratch[i].x);
                superWaveScratch[i].y = asfloat(acc);
                acc += c;
            }
            superWaveScratch[0].z = asfloat(acc);
        }
        GroupMemoryBarrierWithGroupSync();
        runningOffset = asuint(superWaveScratch[0].z);
        if (t < d.dofTileCount)
        {
            float4 slot = superPartials[d.dofTileOffset + t];
            slot.w = superWaveScratch[lane].y; // Tile exclusive base offset in transposeEntries
            superPartials[d.dofTileOffset + t] = slot;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (lane == 0u)
    {
        const bool resetWarm = (settings[1].w & DisableWarmstart) == 0u &&
                               (rowDeltaCost - max(0.0, gaussWarm) < 0.0);
        const uint b = SuperStateWords * s;
        superState[b + 3u] = uint4(0u, Running, d.rowCount, 0u);
        superState[b + 4u] = asuint(float4(0.0, 0.0, 0.0, 1.0 / max(CgMinValue, trace)));
        superState[b + 10u] = uint4(0u, 0u, 0u, resetWarm ? 1u : 0u);
        if (resetWarm && superHeader[5].add(1u) == 0u)
            superResetDispatch[0] = uint4(superHeader[6].load(), K, 1u, 0u);
        if (s == 0u)
        {
            superDotDispatch[0] = uint4(1u, K, 1u, 0u);
            superSearchDispatch[0] = uint4(1u, K, 1u, 0u);
        }
    }
}

float multiplySmoothSceneMass(uint world, uint dof)
{
    const uint block = dof / SceneBlockDofs;
    const uint axis = dof % SceneBlockDofs;
    const uint first = world * settings[1].y + block * SceneBlockDofs;
    const uint base = world * cgOptions[0].z + block * sceneMassRow(SceneBlockDofs);
    const uint row = base + sceneMassRow(axis);
    float sum = massMatrix[row + axis] * islandSmoothAcceleration[first + axis];
    for (uint col = axis; col != 0u;)
    {
        --col;
        sum += massMatrix[row + col] * islandSmoothAcceleration[first + col];
    }
    for (uint col = axis + 1u; col < SceneBlockDofs; ++col)
        sum += massMatrix[base + sceneMassRow(col) + axis] * islandSmoothAcceleration[first + col];
    return sum;
}

// Pass 0f (Conditional): Reset rejected warmstart super-islands to smoothAcceleration in one hazard-free pass.
[shader("compute")]
[numthreads(SuperRowGroup, 1, 1)]
void super_reset_warmstart(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint s = group.y;
    if (s >= superHeader[0].load())
        return;
    const uint b = SuperStateWords * s;
    if (superState[b + 10u].w == 0u)
        return;
    const SuperIslandDesc d = loadSuperDesc(s);
    const uint idx = group.x * SuperRowGroup + lane;
    const uint dofs = d.memberCount * SceneBlockDofs;
    if (idx < dofs)
    {
        const uint origBlock = islandWork[d.firstBlock + idx / SceneBlockDofs];
        const uint globalDof = SceneBlockDofs * origBlock + idx % SceneBlockDofs;
        const uint dofIdx = d.world * settings[1].y + globalDof;
        acceleration[dofIdx] = islandSmoothAcceleration[dofIdx];
        massProducts[dofIdx] = float2(multiplySmoothSceneMass(d.world, globalDof), 0.0);
    }
    if (idx < d.rowCount)
    {
        const uint row = islandWork[d.firstRow + idx];
        evaluateConstraintBlock<ResidualFromSmooth>(d.world, d.world * settings[0].z + row, 0.0);
    }
}

// Pass 0e: Scatter transposed Jacobian entries across all row workgroups.
[shader("compute")]
[numthreads(SuperRowGroup, 1, 1)]
void super_scatter_transpose(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint s = group.y;
    if (s >= superHeader[0].load())
        return;
    const SuperIslandDesc d = loadSuperDesc(s);
    const uint r = group.x * SuperRowGroup + lane;
    if (r >= d.rowCount)
        return;
    const CgRegion region = superCgRegion(d);
    const uint row = islandWork[d.firstRow + r];
    const uint cursorBase = islandCursorBase(d.packedDofBase);
    const uint4 limits = settings[0];
    const uint entryBase = d.world * limits.w;
    const ConstraintRow rowVal = rows[d.world * limits.z + row];
    const uint colBase = entryBase + rowVal.layout.x;
    for (uint i = 0u; i < rowVal.layout.y; ++i)
    {
        const ConstraintColumn col = columns[colBase + i];
        if (col.value != 0.0)
        {
            const uint localDof = islandDofIndex(region, col.dof);
            const uint tileBase = asuint(superPartials[d.dofTileOffset + localDof / SuperDofGroup].w);
            const uint localBase = islandWork[islandDofScratch(d.packedDofBase + localDof) + 0u];
            const uint pos = remainingIslands[cursorBase + localDof].add(1u);
            transposeEntries[entryBase + d.transposeBase + tileBase + localBase + pos] = {row, col.value};
        }
    }
}

// CG Step 1 (Fused): Project gradient + 6x6 Cholesky precondition + Polak-Ribiere dot products!
void superFusedGradPrecondDot<let First : bool, let Refactor : bool>(uint3 group, uint lane)
{
    const uint s = group.y;
    if (s >= superHeader[0].load())
        return;
    const uint b = SuperStateWords * s;
    if (superState[b + 3u].y != Running)
        return;
    const SuperIslandDesc d = loadSuperDesc(s);
    if (group.x >= d.dofTileCount)
        return;

    const uint localBlockInTile = lane / SceneBlockDofs;
    const uint axis = lane % SceneBlockDofs;
    const uint memberIdx = group.x * SuperBlockGroup + localBlockInTile;
    const uint localDof = group.x * SuperDofGroup + lane;
    const uint4 limits = settings[0];
    const uint nv = settings[1].y;
    const uint worldDofBase = d.world * nv;

    float g = 0.0;
    uint globalDof = 0u;
    uint origBlock = 0u;
    if (memberIdx < d.memberCount)
    {
        origBlock = islandWork[d.firstBlock + memberIdx];
        globalDof = SceneBlockDofs * origBlock + axis;
        const uint scratch = islandDofScratch(d.packedDofBase + localDof);
        // The tile partials are reused for reductions below, so the first pass
        // folds the tile's transpose base into this DOF's own offset.
        uint offset = islandWork[scratch + 0u];
        if (First)
        {
            offset += asuint(superPartials[d.dofTileOffset + group.x].w);
            islandWork[scratch + 0u] = offset;
        }
        const uint start = d.world * limits.w + d.transposeBase + offset;
        const uint count = islandWork[scratch + 1u];
        const uint end = start + count;
        const uint rowBase = d.world * limits.z;
        precise float force = 0.0;
        if (First && count <= 32u)
        {
            // Sort typical rigid-body DOF columns (<= 32 entries) in registers instead of global VRAM.
            TransposedConstraint localEntries[32];
            for (uint i = 0u; i < count; ++i)
            {
                const TransposedConstraint val = transposeEntries[start + i];
                uint pos = i;
                while (pos > 0u && precedesTransposeEntry(val, localEntries[pos - 1u]))
                {
                    localEntries[pos] = localEntries[pos - 1u];
                    --pos;
                }
                localEntries[pos] = val;
            }
            for (uint i = 0u; i < count; ++i)
            {
                transposeEntries[start + i] = localEntries[i];
                force += localEntries[i].value * constraintState[rowBase + localEntries[i].row].force;
            }
        }
        else
        {
            if (First)
                sortTransposeEntries(start, end);
            for (uint i = start; i < end; ++i)
            {
                const TransposedConstraint entry = transposeEntries[i];
                force += entry.value * constraintState[rowBase + entry.row].force;
            }
        }
        const uint idx = worldDofBase + globalDof;
        g = massProducts[idx].x - smoothForce[idx] - force;
    }
    superSharedGrad[lane] = g;
    // The first pass sorted every DOF's transposed rows in device memory; the block owners
    // below read all six lists of their block to assemble its Hessian.
    if (First)
        AllMemoryBarrierWithGroupSync();
    else
        GroupMemoryBarrierWithGroupSync();

    // First 32 lanes (1 full warp!) solve the 32 independent 6x6 Cholesky blocks in registers.
    if (lane < SuperBlockGroup)
    {
        const uint blkMember = group.x * SuperBlockGroup + lane;
        if (blkMember < d.memberCount)
        {
            const uint blkOrig = islandWork[d.firstBlock + blkMember];
            if (Refactor)
            {
                float hessian[BlockHessianWords];
                for (uint i = 0u; i < BlockHessianWords; ++i)
                    hessian[i] = 0.0;
                uint starts[SceneBlockDofs];
                uint ends[SceneBlockDofs];
                [ForceUnroll]
                for (uint axis = 0u; axis < SceneBlockDofs; ++axis)
                {
                    const uint scratch = islandDofScratch(d.packedDofBase + SceneBlockDofs * blkMember + axis);
                    starts[axis] = d.world * limits.w + d.transposeBase + islandWork[scratch + 0u];
                    ends[axis] = starts[axis] + islandWork[scratch + 1u];
                }
                assembleBlockHessianFromTranspose(d.world, starts, ends, hessian);
                storeBlockHessianFactor(d.world, blkOrig, hessian);
            }
            float vals[SmallMassWidth];
            [ForceUnroll]
            for (uint k = 0u; k < SceneBlockDofs; ++k)
                vals[k] = superSharedGrad[lane * SceneBlockDofs + k];
            solveSmallDenseMass(SceneBlockDofs, blockHessianFactorOffset(d.world, blkOrig), hessianFactors, vals);
            [ForceUnroll]
            for (uint k = 0u; k < SceneBlockDofs; ++k)
                superSharedPrecond[lane * SceneBlockDofs + k] = vals[k];
        }
    }
    GroupMemoryBarrierWithGroupSync();

    float4 partial = float4(0.0);
    if (memberIdx < d.memberCount)
    {
        const float pg = superSharedPrecond[lane];
        const uint scratch = islandDofScratch(d.packedDofBase + localDof);
        islandWork[scratch + 2u] = asuint(g);
        islandWork[scratch + 3u] = asuint(pg);
        const float2 prev = directionHistory[worldDofBase + globalDof].xy;
        partial = float4(g * (pg - prev.y), prev.x * prev.y, g * g, g * pg);
    }
    const float4 tileSum = reduceSuperGroup(partial, lane, SuperDofGroup);
    if (lane == 0u)
        superPartials[d.dofTileOffset + group.x] = tileSum;
}

[shader("compute")]
[numthreads(SuperDofGroup, 1, 1)]
void super_fused_first_grad_precond_dot(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    superFusedGradPrecondDot<true, true>(group, lane);
}

[shader("compute")]
[numthreads(SuperDofGroup, 1, 1)]
void super_refactor_grad_precond_dot(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    superFusedGradPrecondDot<false, true>(group, lane);
}

[shader("compute")]
[numthreads(SuperDofGroup, 1, 1)]
void super_fused_grad_precond_dot(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    superFusedGradPrecondDot<false, false>(group, lane);
}

// CG Step 2: Reduce tile dot products, check stopping criterion, and compute Polak-Ribiere beta.
[shader("compute")]
[numthreads(SuperReduceGroup, 1, 1)]
void super_finalize_dot(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint K = superHeader[0].load();
    const uint s = group.y;
    if (s >= K)
        return;
    const uint b = SuperStateWords * s;
    const uint4 progress = superState[b + 3u];
    if (progress.y != Running)
        return;

    const SuperIslandDesc d = loadSuperDesc(s);
    float4 part = float4(0.0);
    for (uint t = lane; t < d.dofTileCount; t += SuperReduceGroup)
        part += superPartials[d.dofTileOffset + t];
    const float4 sums = reduceSuperGroup(part, lane, SuperReduceGroup);

    if (lane == 0u)
    {
        CgWorld state = {progress, asfloat(superState[b + 4u]), asfloat(superState[b + 5u].xy)};
        const uint status = cgStopStatus(d.world, state, sums);
        if (status != Running)
        {
            superState[b + 3u] = uint4(progress.x, status, progress.z, progress.w);
            remainingIslands[d.world].add(0xffffffffu);
            if (superHeader[1].add(0xffffffffu) == 1u)
            {
                // Disable remaining iterative CG indirect grids once all super-islands converge.
                superDispatches[3 * 4 + 1].store(0u);
                superDispatches[4 * 4 + 1].store(0u);
                superDispatches[5 * 4 + 1].store(0u);
                superDispatches[6 * 4 + 1].store(0u);
                superSearchDispatch[0].y = 0u;
            }
        }
        else
        {
            const float beta = cgDirectionBeta(state, sums);
            float4 aux = asfloat(superState[b + 5u]);
            aux.z = beta;
            superState[b + 5u] = asuint(aux);
            if (superHeader[4].add(1u) == 0u)
                superDispatches[6 * 4 + 1].store(K);
        }
    }
}

// CG Step 3 (Fused): Update search direction + compute 6x6 M*d in shared memory + reduce ||d||^2 and Gauss terms!
[shader("compute")]
[numthreads(SuperDofGroup, 1, 1)]
void super_update_dir_and_mass_ray(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint s = group.y;
    if (s >= superHeader[0].load())
        return;
    const uint b = SuperStateWords * s;
    const uint4 progress = superState[b + 3u];
    if (progress.y != Running)
        return;
    const SuperIslandDesc d = loadSuperDesc(s);
    if (group.x >= d.dofTileCount)
        return;

    const uint localBlockInTile = lane / SceneBlockDofs;
    const uint axis = lane % SceneBlockDofs;
    const uint memberIdx = group.x * SuperBlockGroup + localBlockInTile;
    const uint localDof = group.x * SuperDofGroup + lane;
    const uint worldDofBase = d.world * settings[1].y;
    const bool initial = progress.x == 0u;
    const float beta = asfloat(superState[b + 5u].z);

    float dir = 0.0;
    uint origBlock = 0u;
    uint globalDof = 0u;
    if (memberIdx < d.memberCount)
    {
        origBlock = islandWork[d.firstBlock + memberIdx];
        globalDof = SceneBlockDofs * origBlock + axis;
        const uint scratch = islandDofScratch(d.packedDofBase + localDof);
        const float2 gp = asfloat(uint2(islandWork[scratch + 2u], islandWork[scratch + 3u]));
        const uint idx = worldDofBase + globalDof;
        dir = initial ? -gp.y : -gp.y + beta * directionHistory[idx].z;
        directionHistory[idx] = float4(gp, dir, 0.0);
    }
    superSharedGrad[lane] = dir;
    GroupMemoryBarrierWithGroupSync();

    float3 terms = float3(0.0); // (dir*dir, dir*(ma - smoothForce), dir*mv)
    if (memberIdx < d.memberCount)
    {
        const uint blockShared = localBlockInTile * SceneBlockDofs;
        const uint massBase = d.world * cgOptions[0].z + origBlock * sceneMassRow(SceneBlockDofs);
        const uint row = massBase + sceneMassRow(axis);
        float mv = massMatrix[row + axis] * superSharedGrad[blockShared + axis];
        for (uint col = axis; col != 0u;)
        {
            --col;
            mv += massMatrix[row + col] * superSharedGrad[blockShared + col];
        }
        for (uint col = axis + 1u; col < SceneBlockDofs; ++col)
            mv += massMatrix[massBase + sceneMassRow(col) + axis] * superSharedGrad[blockShared + col];

        const uint idx = worldDofBase + globalDof;
        const float ma = massProducts[idx].x;
        massProducts[idx] = float2(ma, mv);
        terms = float3(dir * dir, dir * (ma - smoothForce[idx]), dir * mv);
    }
    const float4 tileTerms = reduceSuperGroup(float4(terms, 0.0), lane, SuperDofGroup);
    if (lane == 0u)
        superPartials[d.dofTileOffset + group.x] = tileTerms;
}

// CG Step 4a (Fused): Compute J * d, accumulate equality ray terms, and evaluate alpha = 0 ray origin in one pass!
[shader("compute")]
[numthreads(SuperRowGroup, 1, 1)]
void super_write_ray_and_eval_origin(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint s = group.y;
    if (s >= superHeader[0].load())
        return;
    const uint b = SuperStateWords * s;
    if (superState[b + 3u].y != Running)
        return;
    const SuperIslandDesc d = loadSuperDesc(s);
    if (group.x >= d.rowTileCount)
        return;

    const uint r = group.x * SuperRowGroup + lane;
    float2 eq = float2(0.0);
    float4 val0 = float4(0.0);
    if (r < d.rowCount)
    {
        const uint4 limit = settings[0];
        const bool elliptic = (settings[1].w & EllipticCone) != 0u;
        const float ratio = asfloat(settings[2u + d.world].y);
        const uint row = islandWork[d.firstRow + r];
        const uint rowIdx = d.world * limit.z + row;
        const ConstraintRow rowVal = rows[rowIdx];
        if (ownsContactBlock(rowVal))
        {
            // One owner thread writes the rays of every row of its contact before evaluating
            // alpha = 0, avoiding cross-workgroup ray dependencies and halving contact/row traffic.
            if (rowVal.layout.w == 0u)
            {
                const Contact contact = contacts[d.world * limit.y + rowVal.layout.z];
                writeConstraintRay(d.world, rowIdx, rowVal);
                for (uint j = 1u; j < contact.geometry.z; ++j)
                    writeConstraintRay(d.world, rowIdx + j, rows[rowIdx + j]);
                val0 = cgRowRay(rowIdx, d.world * limit.y, elliptic, ratio, 0.0);
            }
        }
        else if (rowVal.kind != ContactFrictionRow)
        {
            writeConstraintRay(d.world, rowIdx, rowVal);
            if (rowVal.kind == EqualityRow)
            {
                const float rayDir = constraintState[rowIdx].ray;
                eq = (rowVal.diagonal * rayDir) * float2(constraintState[rowIdx].residual, rayDir);
            }
            else
            {
                val0 = cgRowRay(rowIdx, d.world * limit.y, elliptic, ratio, 0.0);
            }
        }
    }
    const float4 sum0 = reduceSuperGroup(val0, lane, SuperRowGroup);
    const float4 eqSum = reduceSuperGroup(float4(eq, 0.0, 0.0), lane, SuperRowGroup);
    if (lane == 0u)
    {
        const uint rowSlot = superRowPartialBase() + 4u * (d.rowTileOffset + group.x);
        superPartials[rowSlot + 0u] = sum0;
        superPartials[rowSlot + 3u] = eqSum;
    }
}

// CG Step 4c: Finalize alpha=0 ray point, compute exact first Newton step alpha1, and arm 4-point bracket!
[shader("compute")]
[numthreads(SuperReduceGroup, 1, 1)]
void super_begin_line_search(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint s = group.y;
    if (s >= superHeader[0].load())
        return;
    const uint b = SuperStateWords * s;
    const uint4 progress = superState[b + 3u];
    if (progress.y != Running)
        return;
    const SuperIslandDesc d = loadSuperDesc(s);

    float3 dofPart = float3(0.0);
    for (uint t = lane; t < d.dofTileCount; t += SuperReduceGroup)
        dofPart += superPartials[d.dofTileOffset + t].xyz;
    const float3 dofSums = reduceSuperGroup(float4(dofPart, 0.0), lane, SuperReduceGroup).xyz;

    const uint rowBase = superRowPartialBase();
    float4 origPart = float4(0.0);
    float2 eqPart = float2(0.0);
    for (uint t = lane; t < d.rowTileCount; t += SuperReduceGroup)
    {
        const uint slot = rowBase + 4u * (d.rowTileOffset + t);
        origPart += superPartials[slot + 0u];
        eqPart += superPartials[slot + 3u].xy;
    }
    const float4 rowOrig = reduceSuperGroup(origPart, lane, SuperReduceGroup);
    const float2 eqSums = reduceSuperGroup(float4(eqPart, 0.0, 0.0), lane, SuperReduceGroup).xy;

    if (lane == 0u)
    {
        float4 search = asfloat(superState[b + 4u]);
        search.z = dofSums.x; // ||d||^2
        const float2 totalGauss = dofSums.yz + eqSums;
        const float4 initial = float4(rowOrig.x, rowOrig.y + totalGauss.x, rowOrig.z + totalGauss.y, rowOrig.w);

        const float noise = AlphaNoise * (sqrt(2.0 * max(0.0, initial.w) * max(0.0, initial.z - totalGauss.y)) +
                                         abs(totalGauss.x));
        const float2 tolerances = asfloat(settings[2u + d.world].zw);
        const float tolerance = max(noise, tolerances.x * tolerances.y * sqrt(search.z) / search.w);

        superState[b + 4u] = asuint(search);
        superState[b + 5u] = asuint(float4(totalGauss.x, totalGauss.y, asfloat(superState[b + 5u].z), tolerance));
        superState[b + 9u] = asuint(float4(0.0)); // best = {0.0, (0,0,0)}
        superState[b + 7u] = asuint(float4(0.0, initial.xyz)); // origin stored in lo initially
        superState[b + 8u] = asuint(float4(0.0, initial.xyz));

        if (abs(initial.y) <= noise)
        {
            superState[b + 10u] = uint4(1u, 0u, 0u, 0u); // searchDone = 1, round = 0
            if (superHeader[4].add(0xffffffffu) == 1u)
                superDispatches[6 * 4 + 1].store(0u);
        }
        else
        {
            const RayPoint origin = {0.0, initial.xyz};
            const float alpha1 = newtonAlpha(origin);
            // Span five octaves around the exact Newton step alpha1 in a single 4-point pass.
            superState[b + 6u] = asuint(float4(0.0625 * alpha1, 0.25 * alpha1, alpha1, 2.0 * alpha1));
            superState[b + 10u] = uint4(0u, 0u, 0u, 0u); // searchDone = 0, round = 0
        }
    }
}

// CG Step 4d: Evaluate 4 candidate alphas simultaneously in one VRAM pass over island rows!
[shader("compute")]
[numthreads(SuperRowGroup, 1, 1)]
void super_eval_ray_quad(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint s = group.y;
    if (s >= superHeader[0].load())
        return;
    const uint b = SuperStateWords * s;
    if (superState[b + 3u].y != Running || superState[b + 10u].x != 0u)
        return;
    const SuperIslandDesc d = loadSuperDesc(s);
    if (group.x >= d.rowTileCount)
        return;

    const float4 alphas = asfloat(superState[b + 6u]);
    const uint r = group.x * SuperRowGroup + lane;
    float3 eval0 = float3(0.0);
    float3 eval1 = float3(0.0);
    float3 eval2 = float3(0.0);
    float3 eval3 = float3(0.0);
    if (r < d.rowCount)
    {
        const uint4 limit = settings[0];
        const bool elliptic = (settings[1].w & EllipticCone) != 0u;
        const float ratio = asfloat(settings[2u + d.world].y);
        const uint rowIdx = d.world * limit.z + islandWork[d.firstRow + r];
        const PreloadedRowRay p = preloadRowRay(rowIdx, d.world * limit.y, elliptic, ratio);
        if (p.mode != PreloadRowSkipped)
        {
            eval0 = evalPreloadedRowRay(p, alphas.x).xyz;
            eval1 = evalPreloadedRowRay(p, alphas.y).xyz;
            eval2 = evalPreloadedRowRay(p, alphas.z).xyz;
            eval3 = evalPreloadedRowRay(p, alphas.w).xyz;
        }
    }
    const float4 s0 = reduceSuperGroup(float4(eval0, eval1.x), lane, SuperRowGroup);
    const float4 s1 = reduceSuperGroup(float4(eval1.yz, eval2.xy), lane, SuperRowGroup);
    const float4 s2 = reduceSuperGroup(float4(eval2.z, eval3), lane, SuperRowGroup);
    if (lane == 0u)
    {
        const uint slot = superRowPartialBase() + 4u * (d.rowTileOffset + group.x);
        superPartials[slot + 0u] = s0;
        superPartials[slot + 1u] = s1;
        superPartials[slot + 2u] = s2;
    }
}

RayPoint finalizeSuperRayPoint(float alpha, float3 rowSum, float2 gauss)
{
    return {alpha, rowSum + float3(alpha * (gauss.x + 0.5 * alpha * gauss.y),
                                   gauss.x + alpha * gauss.y, gauss.y)};
}

// CG Step 4e: Reduce the 4 candidate evaluations, update [lo, hi] & best, and short-circuit on acceptance!
[shader("compute")]
[numthreads(SuperReduceGroup, 1, 1)]
void super_step_ray_quad(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint s = group.y;
    if (s >= superHeader[0].load())
        return;
    const uint b = SuperStateWords * s;
    const uint4 searchCtrl = superState[b + 10u];
    if (superState[b + 3u].y != Running || searchCtrl.x != 0u)
        return;
    const SuperIslandDesc d = loadSuperDesc(s);

    const uint rowBase = superRowPartialBase();
    float4 p0 = float4(0.0), p1 = float4(0.0), p2 = float4(0.0);
    for (uint t = lane; t < d.rowTileCount; t += SuperReduceGroup)
    {
        const uint slot = rowBase + 4u * (d.rowTileOffset + t);
        p0 += superPartials[slot + 0u];
        p1 += superPartials[slot + 1u];
        p2 += superPartials[slot + 2u];
    }
    const float4 r0 = reduceSuperGroup(p0, lane, SuperReduceGroup);
    const float4 r1 = reduceSuperGroup(p1, lane, SuperReduceGroup);
    const float4 r2 = reduceSuperGroup(p2, lane, SuperReduceGroup);
    const float3 sum0 = r0.xyz;
    const float3 sum1 = float3(r0.w, r1.xy);
    const float3 sum2 = float3(r1.zw, r2.x);
    const float3 sum3 = r2.yzw;

    if (lane == 0u)
    {
        const float4 alphas = asfloat(superState[b + 6u]);
        const float4 aux = asfloat(superState[b + 5u]);
        const float2 gauss = aux.xy;
        const float tolerance = aux.w;

        RayPoint pts[4];
        pts[0] = finalizeSuperRayPoint(alphas.x, sum0, gauss);
        pts[1] = finalizeSuperRayPoint(alphas.y, sum1, gauss);
        pts[2] = finalizeSuperRayPoint(alphas.z, sum2, gauss);
        pts[3] = finalizeSuperRayPoint(alphas.w, sum3, gauss);

        const float4 bestRaw = asfloat(superState[b + 9u]);
        RayPoint best = {bestRaw.x, bestRaw.yzw};
        const float4 loRaw = asfloat(superState[b + 7u]);
        const float4 hiRaw = asfloat(superState[b + 8u]);
        RayPoint lo = {loRaw.x, loRaw.yzw};
        RayPoint hi = {hiRaw.x, hiRaw.yzw};

        bool finished = false;
        if (searchCtrl.y == 0u)
        {
            // Round 0: pts[2] is the exact first Newton step alpha1 from origin (stored in lo).
            const RayPoint origin = lo;
            const RayPoint trial = pts[2];
            finished = acceptRay(best, trial, tolerance);
            if (trial.value.x < best.value.x)
                best = trial;
            lo = trial.value.y < origin.value.y ? trial : origin;
            hi = trial.value.y < origin.value.y ? origin : trial;
            if (!finished)
            {
                const uint extraIdx[3] = {0u, 1u, 3u};
                for (uint k = 0u; k < 3u; ++k)
                {
                    const RayPoint cand = pts[extraIdx[k]];
                    RayPoint accepted = {0.0, float3(0.0)};
                    if (acceptRay(accepted, cand, tolerance))
                    {
                        finished = true;
                        best = accepted;
                    }
                    const bool tl = tightenRay(lo, cand);
                    const bool overshoot = hi.value.y < 0.0 && cand.value.y > 0.0;
                    const bool th = tightenRay(hi, cand);
                    if (overshoot)
                        hi = cand;
                    if (!finished && (tl || th || overshoot) && cand.value.x < best.value.x)
                        best = cand;
                }
                if (!finished)
                {
                    if (lo.value.x < best.value.x)
                        best = lo;
                    if (hi.value.x < best.value.x)
                        best = hi;
                }
            }
        }
        else
        {
            RayPoint accepted = {0.0, float3(0.0)};
            bool tightened = false;
            for (uint k = 0u; k < 4u; ++k)
            {
                finished = acceptRay(accepted, pts[k], tolerance) || finished;
                tightened = tightenRay(lo, pts[k]) || tightened;
                const bool overshoot = hi.value.y < 0.0 && pts[k].value.y > 0.0;
                tightened = tightenRay(hi, pts[k]) || tightened || overshoot;
                if (overshoot)
                    hi = pts[k];
            }
            if (finished)
                best = accepted;
            else if (!tightened)
            {
                finished = true;
                for (uint k = 0u; k < 4u; ++k)
                    if (pts[k].value.x < best.value.x)
                        best = pts[k];
            }
            else
            {
                if (lo.value.x < best.value.x)
                    best = lo;
                if (hi.value.x < best.value.x)
                    best = hi;
            }
        }

        superState[b + 7u] = asuint(float4(lo.alpha, lo.value));
        superState[b + 8u] = asuint(float4(hi.alpha, hi.value));
        superState[b + 9u] = asuint(float4(best.alpha, best.value));

        const uint nextRound = searchCtrl.y + 1u;
        const uint maxRounds = min(4u, cgOptions[0].y);
        if (finished || nextRound >= maxRounds)
        {
            superState[b + 10u] = uint4(1u, nextRound, 0u, 0u);
            if (superHeader[4].add(0xffffffffu) == 1u)
                superDispatches[6 * 4 + 1].store(0u);
        }
        else
        {
            const bool bracketed = lo.value.y < 0.0 && hi.value.y > 0.0 && hi.alpha > lo.alpha;
            float left = newtonAlpha(lo);
            float right = newtonAlpha(hi);
            const float mid = 0.5 * (lo.alpha + hi.alpha);
            if (bracketed)
            {
                const float span = hi.alpha - lo.alpha;
                if (left <= lo.alpha || left >= hi.alpha)
                    left = lo.alpha + 0.25 * span;
                if (right <= lo.alpha || right >= hi.alpha)
                    right = lo.alpha + 0.75 * span;
            }
            const float denom = hi.value.y - lo.value.y;
            const float secant = (bracketed && abs(denom) > CgMinValue) ?
                                 (lo.alpha * hi.value.y - hi.alpha * lo.value.y) / denom :
                                 (hi.value.y < 0.0 ? 2.0 * max(left, right) : 0.5 * (left + mid));
            superState[b + 6u] = asuint(float4(left, right, mid, secant));
            superState[b + 10u] = uint4(0u, nextRound, 0u, 0u);
        }
    }
}

// CG Step 5: Advance accelerations, M*a products, and constraint residuals/forces across all workgroups.
[shader("compute")]
[numthreads(SuperRowGroup, 1, 1)]
void super_apply_step(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint s = group.y;
    if (s >= superHeader[0].load())
        return;
    const uint b = SuperStateWords * s;
    const uint4 progress = superState[b + 3u];
    if (progress.y != Running)
        return;
    const SuperIslandDesc d = loadSuperDesc(s);
    const float4 bestRaw = asfloat(superState[b + 9u]);
    const float alpha = bestRaw.x;
    const uint idx = group.x * SuperRowGroup + lane;
    const uint dofs = d.memberCount * SceneBlockDofs;

    if (idx < dofs)
    {
        const uint origBlock = islandWork[d.firstBlock + idx / SceneBlockDofs];
        const uint globalDof = SceneBlockDofs * origBlock + idx % SceneBlockDofs;
        applyDofStep(d.world * settings[1].y + globalDof, alpha);
    }
    if (idx < d.rowCount)
    {
        const uint row = islandWork[d.firstRow + idx];
        updateConstraintRows<false>(d.world, d.world * settings[0].z + row, alpha);
    }
    if (group.x == 0u && lane == 0u)
    {
        float4 search = asfloat(superState[b + 4u]);
        search.xy = float2(alpha, -bestRaw.y);
        superState[b + 4u] = asuint(search);
        superState[b + 3u] = uint4(progress.x + 1u, progress.y, progress.z, progress.w);
    }
}
