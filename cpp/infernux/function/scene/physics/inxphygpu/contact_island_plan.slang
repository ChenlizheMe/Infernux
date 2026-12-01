// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
// Scene contact/joint island planning and cooperative index sorting for primal CG.

#pragma once

uint sceneIslandRoot(uint world, uint block)
{
    const uint layout = cgOptions[3].y;
    const uint base = world * settings[1].x;
    uint body = massTopology[layout + 4u * block + 3u];
    uint parent = islandLinks[base + body].islandParent.load();
    while (parent != body)
    {
        body = parent;
        parent = islandLinks[base + body].islandParent.load();
    }
    return islandBodies[body].dofs.x / SceneBlockDofs;
}

uint localSceneRowRoot(uint world, ConstraintRow row, uint roots)
{
    const uint firstDof = columns[world * settings[0].w + row.layout.x].dof;
    return localIslandPlan[roots + firstDof / SceneBlockDofs];
}

void sortIslandIndices(uint first, uint end)
{
    uint gap = 1u;
    while (gap < (end - first) / 3u)
        gap = 3u * gap + 1u;
    for (; gap != 0u; gap /= 3u)
    {
        for (uint i = first + gap; i < end; ++i)
        {
            const uint row = islandWork[i];
            uint at = i;
            while (at - first >= gap && islandWork[at - gap] > row)
            {
                islandWork[at] = islandWork[at - gap];
                at -= gap;
            }
            islandWork[at] = row;
        }
    }
}

struct IslandPrefix
{
    uint3 spans; // Constraint rows, free body blocks, transpose entries.
    uint3 jobs;  // Packed 1-body islands, small BodySram islands, and large 256-lane cooperative islands.
};

uint sceneIslandKind(uint members, uint rowsInIsland, uint colsInIsland)
{
    if (packIsland(members, rowsInIsland))
        return 0u;
    const bool coulomb = (settings[1].w & CoulombFriction) != 0u;
    if (coulomb && members <= BodySramMaxBlocks && rowsInIsland <= BodySramMaxRows &&
        colsInIsland <= BodySramMaxRefs * SceneBlockDofs && (colsInIsland % SceneBlockDofs) == 0u)
        return 1u;
    return 2u;
}

uint3 islandJobVector(uint kind)
{
    return uint3(uint(kind == 0u), uint(kind == 1u), uint(kind == 2u));
}

groupshared IslandPrefix islandPrefixScan[2][CgWidth];

IslandPrefix addIslandPrefix(IslandPrefix a, IslandPrefix b)
{
    return {a.spans + b.spans, a.jobs + b.jobs};
}

IslandPrefix subtractIslandPrefix(IslandPrefix a, IslandPrefix b)
{
    return {a.spans - b.spans, a.jobs - b.jobs};
}

IslandPrefix scanIslandPrefix(uint lane, IslandPrefix value, out IslandPrefix total)
{
    islandPrefixScan[0][lane] = value;
    GroupMemoryBarrierWithGroupSync();
    uint bank = 0u;
    for (uint distance = 1u; distance < CgWidth; distance *= 2u)
    {
        if (lane >= distance)
            value = addIslandPrefix(value, islandPrefixScan[bank][lane - distance]);
        bank = 1u - bank;
        islandPrefixScan[bank][lane] = value;
        GroupMemoryBarrierWithGroupSync();
    }
    total = islandPrefixScan[bank][CgWidth - 1u];
    // A following scan may overwrite either bank.
    GroupMemoryBarrierWithGroupSync();
    return value;
}

[shader("compute")]
[numthreads(CgWidth, 1, 1)]
void plan_scene_contact_islands(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint world = solverDispatchId(group).y;
    if (world == NoIndex)
        return;
    const uint blocks = cgOptions[3].x;
    const uint nv = settings[1].y;
    const uint4 limits = settings[0];
    const uint base = islandWorldBase(world, blocks);
    const uint blockMap = base + IslandWords * blocks;
    const uint blockList = blockMap + blocks;
    const uint rowList = blockList + blocks;
    const uint worldCount = settings[1].z;
    const uint roots = IslandWords * blocks;
    const uint blockSlots = roots + blocks;
    const uint rowBase = world * limits.z;
    const uint count = rowCounts[2u * world].load();
    const uint columnCount = rowCounts[2u * world + 1u].load();
    const bool enabled = fixedDispatchWorldEnabled(world);
    const bool overflow = enabled && (count > limits.z || columnCount > limits.w);
    if (broadcastCg(enabled && !overflow && count != 0u ? 1u : 0u, lane) == 0u)
    {
        for (uint i = lane; enabled && !overflow && i < nv; i += CgWidth)
            acceleration[world * nv + i] = islandSmoothAcceleration[world * nv + i];
        if (lane == 0u)
            remainingIslands[world].store(overflow ? IslandConstraintOverflow : 0u);
        return;
    }

    for (uint block = lane; block < blocks; block += CgWidth)
    {
        localIslandPlan[roots + block] = sceneIslandRoot(world, block);
        localIslandCounters[block].store(0u);
        localIslandCounters[blocks + block].store(0u);
        localIslandCounters[2u * blocks + block].store(0u);
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint block = lane; block < blocks; block += CgWidth)
    {
        const uint root = localIslandPlan[roots + block];
        localIslandPlan[blockSlots + block] = localIslandCounters[2u * blocks + root].add(1u);
    }
    for (uint i = lane; i < count; i += CgWidth)
    {
        const ConstraintRow row = rows[rowBase + i];
        const uint root = localSceneRowRoot(world, row, roots);
        localIslandCounters[root].add(1u);
        localIslandCounters[blocks + root].add(row.layout.y);
    }
    GroupMemoryBarrierWithGroupSync();

    IslandPrefix runningPrefix = {uint3(rowList, blockList, 0u), uint3(0u)};
    for (uint baseRoot = 0u; baseRoot < blocks; baseRoot += CgWidth)
    {
        const uint root = baseRoot + lane;
        IslandPrefix item = {uint3(0u), uint3(0u)};
        uint rowsInIsland = 0u;
        uint memberCount = 0u;
        uint kind = 0u;
        if (root < blocks)
        {
            rowsInIsland = localIslandCounters[root].exchange(0u);
            memberCount = localIslandCounters[2u * blocks + root].load();
            const uint colsInIsland = localIslandCounters[blocks + root].load();
            kind = sceneIslandKind(memberCount, rowsInIsland, colsInIsland);
            item = {uint3(rowsInIsland, memberCount, colsInIsland),
                    rowsInIsland != 0u ? islandJobVector(kind) : uint3(0u)};
        }
        IslandPrefix chunkTotal;
        const IslandPrefix inclusive = scanIslandPrefix(lane, item, chunkTotal);
        if (root < blocks)
        {
            const IslandPrefix excl = addIslandPrefix(runningPrefix, subtractIslandPrefix(inclusive, item));
            const uint record = IslandWords * root;
            localIslandPlan[record + 0u] = excl.spans.x;
            localIslandPlan[record + 1u] = rowsInIsland;
            localIslandPlan[record + 2u] = excl.spans.y;
            localIslandPlan[record + 3u] = memberCount;
            localIslandPlan[record + 4u] = (kind << 30u) | excl.jobs[kind];
            if (rowsInIsland != 0u)
            {
                const uint output = base + record;
                islandWork[output + 0u] = excl.spans.x;
                islandWork[output + 1u] = rowsInIsland;
                islandWork[output + 2u] = excl.spans.y;
                islandWork[output + 3u] = memberCount;
                islandWork[output + 4u] = excl.spans.z;
            }
        }
        runningPrefix = addIslandPrefix(runningPrefix, chunkTotal);
    }

    if (lane == 0u)
    {
        const uint3 jobs = runningPrefix.jobs;
        remainingIslands[world].store(jobs.x + jobs.y + jobs.z);
        for (uint kind = 0u; kind < 3u; ++kind)
        {
            const uint firstJob = jobs[kind] != 0u ? remainingIslands[worldCount + kind].add(jobs[kind]) : 0u;
            localIslandCounters[2u * blocks + kind].store(firstJob);
            if (jobs[kind] != 0u)
            {
                const uint end = firstJob + jobs[kind];
                const uint4 grid = linearGroupDispatch(kind == 0u ? packedIslandGroups(end) : end);
                islandDispatch[4u * kind].max(grid.x);
                islandDispatch[4u * kind + 1u].max(grid.y);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    const uint queueBase = islandWorldBase(worldCount, blocks);
    const uint queueCapacity = worldCount * blocks;
    const uint3 firstJob = uint3(localIslandCounters[2u * blocks].load(),
                                 localIslandCounters[2u * blocks + 1u].load(),
                                 localIslandCounters[2u * blocks + 2u].load());
    for (uint root = lane; root < blocks; root += CgWidth)
    {
        const uint record = IslandWords * root;
        const uint rowsInIsland = localIslandPlan[record + 1u];
        if (rowsInIsland != 0u)
        {
            const uint job = world * blocks + root;
            const uint packedJob = localIslandPlan[record + 4u];
            const uint kind = packedJob >> 30u;
            const uint qIdx = firstJob[kind] + (packedJob & 0x3fffffffu);
            const uint slot = kind == 0u ? qIdx : (kind == 1u ? queueCapacity - 1u - qIdx : queueCapacity + qIdx);
            islandWork[queueBase + slot] = job;
        }
    }

    for (uint i = lane; i < count; i += CgWidth)
    {
        const uint root = localSceneRowRoot(world, rows[rowBase + i], roots);
        const uint first = localIslandPlan[IslandWords * root];
        const uint destination = first + localIslandCounters[root].add(1u);
        islandWork[destination] = i;
    }
    for (uint block = lane; block < blocks; block += CgWidth)
    {
        const uint record = IslandWords * localIslandPlan[roots + block];
        const bool constrained = localIslandPlan[record + 1u] != 0u;
        if (constrained)
        {
            const uint slot = localIslandPlan[record + 2u] + localIslandPlan[blockSlots + block];
            islandWork[slot] = block;
            islandWork[blockMap + block] = slot;
        }
        const bool warm = (settings[1].w & DisableWarmstart) == 0u && constrained;
        const uint dofBase = world * nv + SceneBlockDofs * block;
        for (uint i = 0; i < SceneBlockDofs; ++i)
            acceleration[dofBase + i] = warm ? islandWarmstart[dofBase + i] : islandSmoothAcceleration[dofBase + i];
    }
    syncConstraintRayStorage();
    for (uint root = lane; root < blocks; root += CgWidth)
    {
        const uint record = IslandWords * root;
        const uint rowsInIsland = localIslandPlan[record + 1u];
        if (rowsInIsland != 0u)
        {
            const uint firstRow = localIslandPlan[record];
            sortIslandIndices(firstRow, firstRow + rowsInIsland);
            const uint firstBlk = localIslandPlan[record + 2u];
            const uint members = localIslandPlan[record + 3u];
            sortIslandIndices(firstBlk, firstBlk + members);
            for (uint m = 0u; m < members; ++m)
                islandWork[blockMap + islandWork[firstBlk + m]] = firstBlk + m;
        }
    }
}

struct LargeIslandLayout
{
    uint blocks;
    uint base;   // Solver records, inverse block map, block list and row list.
    uint plan;   // Exclusive offsets inside each tile, indexed by root.
    uint roots;  // Island root for each original block.
    uint tiles;  // Tile prefixes followed by the two reserved queue bases.
    uint counts; // Atomic row, column and member counts for each root.
};

LargeIslandLayout largeIslandLayout(uint world)
{
    const uint blocks = cgOptions[3].x;
    const uint plan = islandPlanBase(blocks) + cgOptions[3].w * world;
    return {blocks, islandWorldBase(world, blocks), plan, plan + IslandPrefixWords * blocks,
            plan + (IslandPrefixWords + 1u) * blocks, settings[1].z + 3u + 3u * world * blocks};
}

uint largeIslandConstraintCount(uint world)
{
    const uint4 limits = settings[0];
    const uint count = rowCounts[2u * world].load();
    return count > limits.z || rowCounts[2u * world + 1u].load() > limits.w ?
        IslandConstraintOverflow : count;
}

uint largeIslandRowRoot(uint rootBase, uint rowBase, uint columnBase, uint index)
{
    const uint dof = columns[columnBase + rows[rowBase + index].layout.x].dof;
    return islandWork[rootBase + dof / SceneBlockDofs];
}

void storeIslandPrefix(uint target, IslandPrefix value)
{
    islandWork[target] = value.spans.x;
    islandWork[target + 1u] = value.spans.y;
    islandWork[target + 2u] = value.spans.z;
    islandWork[target + 3u] = value.jobs.x;
    islandWork[target + 4u] = value.jobs.y;
    islandWork[target + 5u] = value.jobs.z;
}

IslandPrefix loadIslandPrefix(uint target)
{
    return {uint3(islandWork[target], islandWork[target + 1u], islandWork[target + 2u]),
            uint3(islandWork[target + 3u], islandWork[target + 4u], islandWork[target + 5u])};
}

[shader("compute")]
[numthreads(CgWidth, 1, 1)]
void reset_large_scene_island_counts(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    const uint world = id.y;
    if (world == NoIndex)
        return;
    const uint count = fixedDispatchWorldEnabled(world) ? largeIslandConstraintCount(world) : 0u;
    if (id.x == 0u)
        remainingIslands[world].store(count == IslandConstraintOverflow ? count : 0u);
    if (count == 0u || count == IslandConstraintOverflow)
        return;
    const LargeIslandLayout layout = largeIslandLayout(world);
    const uint block = id.x;
    if (block >= layout.blocks)
        return;
    islandWork[layout.roots + block] = sceneIslandRoot(world, block);
    remainingIslands[layout.counts + block].store(0u);
    remainingIslands[layout.counts + layout.blocks + block].store(0u);
    remainingIslands[layout.counts + 2u * layout.blocks + block].store(0u);
}

[shader("compute")]
[numthreads(CgWidth, 1, 1)]
void count_large_scene_island_members(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    const uint world = id.y;
    if (world == NoIndex || !fixedDispatchWorldEnabled(world))
        return;
    const uint count = largeIslandConstraintCount(world);
    if (count == 0u || count == IslandConstraintOverflow)
        return;
    const LargeIslandLayout layout = largeIslandLayout(world);
    if (id.x < layout.blocks)
    {
        const uint root = islandWork[layout.roots + id.x];
#ifndef INX_SHADER_TARGET_WGSL
        if (WaveActiveAllEqual(root))
        {
            const uint blockAdd = WaveActiveCountBits(true);
            if (WaveIsFirstLane())
                remainingIslands[layout.counts + 2u * layout.blocks + root].add(blockAdd);
        }
        else
#endif
        {
            remainingIslands[layout.counts + 2u * layout.blocks + root].add(1u);
        }
    }
    const uint4 limits = settings[0];
    for (uint row = id.x; row < count; row += islandTileCount(layout.blocks) * CgWidth)
    {
        const uint4 entry = rows[world * limits.z + row].layout;
        const uint dof = columns[world * limits.w + entry.x].dof;
        const uint root = islandWork[layout.roots + dof / SceneBlockDofs];
#ifndef INX_SHADER_TARGET_WGSL
        if (WaveActiveAllEqual(root))
        {
            const uint rowAdd = WaveActiveCountBits(true);
            const uint colAdd = WaveActiveSum(entry.y);
            if (WaveIsFirstLane())
            {
                remainingIslands[layout.counts + root].add(rowAdd);
                remainingIslands[layout.counts + layout.blocks + root].add(colAdd);
            }
        }
        else
#endif
        {
            remainingIslands[layout.counts + root].add(1u);
            remainingIslands[layout.counts + layout.blocks + root].add(entry.y);
        }
    }
}

[shader("compute")]
[numthreads(CgWidth, 1, 1)]
void scan_large_scene_island_tiles(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    group = solverDispatchId(group);
    const uint world = group.y;
    if (world == NoIndex)
        return;
    const uint count = broadcastCg(fixedDispatchWorldEnabled(world) ? largeIslandConstraintCount(world) : 0u, lane);
    if (count == 0u || count == IslandConstraintOverflow)
        return;
    const LargeIslandLayout layout = largeIslandLayout(world);
    const uint root = group.x * CgWidth + lane;
    IslandPrefix value = {uint3(0u), uint3(0u)};
    if (root < layout.blocks)
    {
        const uint rowsInIsland = remainingIslands[layout.counts + root].exchange(0u);
        const uint columnsInIsland = remainingIslands[layout.counts + layout.blocks + root].load();
        const uint members = remainingIslands[layout.counts + 2u * layout.blocks + root].exchange(0u);
        const uint kind = sceneIslandKind(members, rowsInIsland, columnsInIsland);
        const bool superIsl = members > SuperIslandMaxLocalBlocks;
        value = {uint3(rowsInIsland, members, columnsInIsland),
                 (rowsInIsland != 0u && !superIsl) ? islandJobVector(kind) : uint3(0u)};
        const uint output = layout.base + IslandWords * root;
        islandWork[output + 1u] = rowsInIsland;
        islandWork[output + 3u] = members;
    }
    IslandPrefix total;
    const IslandPrefix end = scanIslandPrefix(lane, value, total);
    if (root < layout.blocks)
        storeIslandPrefix(layout.plan + IslandPrefixWords * root, subtractIslandPrefix(end, value));
    if (lane == 0u)
        storeIslandPrefix(layout.tiles + IslandPrefixWords * group.x, total);
}

[shader("compute")]
[numthreads(CgWidth, 1, 1)]
void allocate_large_scene_island_ranges(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint world = solverDispatchId(group).y;
    if (world == NoIndex)
        return;
    const uint count = broadcastCg(fixedDispatchWorldEnabled(world) ? largeIslandConstraintCount(world) : 0u, lane);
    if (count == 0u || count == IslandConstraintOverflow)
        return;
    const LargeIslandLayout layout = largeIslandLayout(world);
    const uint tiles = islandTileCount(layout.blocks);
    IslandPrefix prefix = {uint3(0u), uint3(0u)};
    for (uint first = 0u; first < tiles; first += CgWidth)
    {
        const uint tile = first + lane;
        const uint address = layout.tiles + IslandPrefixWords * tile;
        IslandPrefix value = {uint3(0u), uint3(0u)};
        if (tile < tiles)
            value = loadIslandPrefix(address);
        IslandPrefix total;
        const IslandPrefix end = scanIslandPrefix(lane, value, total);
        if (tile < tiles)
            storeIslandPrefix(address, addIslandPrefix(prefix, subtractIslandPrefix(end, value)));
        prefix = addIslandPrefix(prefix, total);
    }
    if (lane == 0u)
    {
        remainingIslands[world].store(prefix.jobs.x + prefix.jobs.y + prefix.jobs.z);
        for (uint kind = 0u; kind < 3u; ++kind)
        {
            const uint jobs = prefix.jobs[kind];
            if (jobs == 0u)
                continue;
            const uint begin = remainingIslands[settings[1].z + kind].add(jobs);
            islandWork[layout.tiles + IslandPrefixWords * tiles + kind] = begin;
            const uint4 grid = linearGroupDispatch(kind == 0u ? packedIslandGroups(begin + jobs) : begin + jobs);
            islandDispatch[4u * kind].max(grid.x);
            islandDispatch[4u * kind + 1u].max(grid.y);
        }
    }
}

IslandPrefix largeIslandOffset(LargeIslandLayout layout, uint root)
{
    return addIslandPrefix(loadIslandPrefix(layout.plan + IslandPrefixWords * root),
                           loadIslandPrefix(layout.tiles + IslandPrefixWords * (root / CgWidth)));
}

void registerSuperIsland(uint world, uint rowsInIsland, uint memberCount, uint firstRow, uint firstBlock,
                         uint blockMap, uint transposeOffset, uint packedBlockOffset);

void scatterLargeSceneIslands<let HasSuper : bool>(uint3 id)
{
    id = solverDispatchId(id);
    const uint world = id.y;
    if (world == NoIndex || !fixedDispatchWorldEnabled(world))
        return;
    const uint count = largeIslandConstraintCount(world);
    if (count == IslandConstraintOverflow)
        return;
    const LargeIslandLayout layout = largeIslandLayout(world);
    const uint blockMap = layout.base + IslandWords * layout.blocks;
    const uint blocks = blockMap + layout.blocks;
    const uint rowList = blocks + layout.blocks;
    if (id.x < layout.blocks)
    {
        bool constrained = false;
        if (count != 0u)
        {
            const uint output = layout.base + IslandWords * id.x;
            const uint rowsInIsland = islandWork[output + 1u];
            if (rowsInIsland != 0u)
            {
                const uint memberCount = islandWork[output + 3u];
                const IslandPrefix offset = largeIslandOffset(layout, id.x);
                const uint firstRow = rowList + offset.spans.x;
                const uint firstBlock = blocks + offset.spans.y;
                islandWork[output] = firstRow;
                islandWork[output + 2u] = firstBlock;
                islandWork[output + 4u] = offset.spans.z;
                if (HasSuper && memberCount > SuperIslandMaxLocalBlocks)
                {
                    remainingIslands[world].add(1u);
                    registerSuperIsland(world, rowsInIsland, memberCount, firstRow, firstBlock,
                                        blockMap, offset.spans.z, offset.spans.y);
                }
                else
                {
                    const uint worlds = settings[1].z;
                    const uint queue = islandWorldBase(worlds, layout.blocks);
                    const uint queueCapacity = worlds * layout.blocks;
                    const uint columnsInIsland = remainingIslands[layout.counts + layout.blocks + id.x].load();
                    const uint kind = sceneIslandKind(memberCount, rowsInIsland, columnsInIsland);
                    const uint first = islandWork[layout.tiles + IslandPrefixWords * islandTileCount(layout.blocks) + kind];
                    const uint job = first + offset.jobs[kind];
                    const uint slot = kind == 0u ? job : (kind == 1u ? queueCapacity - 1u - job : queueCapacity + job);
                    islandWork[queue + slot] = world * layout.blocks + id.x;
                }
            }
            const uint root = islandWork[layout.roots + id.x];
            constrained = islandWork[layout.base + IslandWords * root + 1u] != 0u;
            if (constrained)
            {
                const uint slot = remainingIslands[layout.counts + 2u * layout.blocks + root].add(1u);
                const uint blockEntry = blocks + largeIslandOffset(layout, root).spans.y + slot;
                islandWork[blockEntry] = id.x;
                islandWork[blockMap + id.x] = blockEntry;
            }
        }
        const bool warm = (settings[1].w & DisableWarmstart) == 0u && constrained;
        const uint dof = world * settings[1].y + SceneBlockDofs * id.x;
        for (uint i = 0u; i < SceneBlockDofs; ++i)
            acceleration[dof + i] = warm ? islandWarmstart[dof + i] : islandSmoothAcceleration[dof + i];
    }
    const uint4 limits = settings[0];
    for (uint row = id.x; row < count; row += islandTileCount(layout.blocks) * CgWidth)
    {
        const uint root = largeIslandRowRoot(layout.roots, world * limits.z, world * limits.w, row);
        uint slot;
#ifndef INX_SHADER_TARGET_WGSL
        if (WaveActiveAllEqual(root))
        {
            const uint rank = WavePrefixCountBits(true);
            const uint total = WaveActiveCountBits(true);
            uint baseSlot = 0u;
            if (WaveIsFirstLane())
                baseSlot = remainingIslands[layout.counts + root].add(total);
            slot = WaveReadLaneFirst(baseSlot) + rank;
        }
        else
#endif
        {
            slot = remainingIslands[layout.counts + root].add(1u);
        }
        islandWork[rowList + largeIslandOffset(layout, root).spans.x + slot] = row;
    }
}

[shader("compute")]
[numthreads(CgWidth, 1, 1)]
void scatter_large_scene_islands(uint3 id : SV_DispatchThreadID)
{
    scatterLargeSceneIslands<false>(id);
}

[shader("compute")]
[numthreads(CgWidth, 1, 1)]
void scatter_super_scene_islands(uint3 id : SV_DispatchThreadID)
{
    scatterLargeSceneIslands<true>(id);
}

void sortIslandCooperatively(uint first, uint count, uint scratch, uint lane, uint width)
{
    if (count < 2u)
        return;
    const uint tileWidth = 1u << uint(firstbithigh(min(count, IslandSortTile) - 1u) + 1);
    for (uint start = 0u; start < count; start += tileWidth)
    {
        for (uint i = lane; i < tileWidth; i += width)
            islandSortTile[i] = start + i < count ? islandWork[first + start + i] : NoIndex;
        GroupMemoryBarrierWithGroupSync();
        for (uint run = 2u; run <= tileWidth; run *= 2u)
            for (uint stride = run / 2u; stride != 0u; stride /= 2u)
            {
                for (uint i = lane; i < tileWidth / 2u; i += width)
                {
                    const uint left = 2u * i - (i & (stride - 1u));
                    const uint right = left + stride;
                    const uint a = islandSortTile[left];
                    const uint b = islandSortTile[right];
                    const bool ascending = (left & run) == 0u;
                    islandSortTile[left] = ascending ? min(a, b) : max(a, b);
                    islandSortTile[right] = ascending ? max(a, b) : min(a, b);
                }
                GroupMemoryBarrierWithGroupSync();
            }
        for (uint i = lane; i < min(tileWidth, count - start); i += width)
            islandWork[first + start + i] = islandSortTile[i];
        if (count > tileWidth)
            syncConstraintRayStorage();
    }

    // Each row and body index appears once. Its rank in the paired run
    // gives it a unique destination without an atomic or a tie-break pass.
    uint input = first;
    uint output = scratch;
    for (uint run = tileWidth; run < count; run *= 2u)
    {
        for (uint i = lane; i < count; i += width)
        {
            const uint value = islandWork[input + i];
            const uint pair = i / (2u * run) * (2u * run);
            const uint mid = min(pair + run, count);
            const bool left = i < mid;
            const uint other = left ? mid : pair;
            uint lo = other;
            uint hi = left ? min(mid + run, count) : mid;
            while (lo < hi)
            {
                const uint probe = lo + (hi - lo) / 2u;
                if (islandWork[input + probe] < value)
                    lo = probe + 1u;
                else
                    hi = probe;
            }
            const uint rank = i - (left ? pair : mid) + lo - other;
            islandWork[output + pair + rank] = value;
        }
        syncConstraintRayStorage();
        const uint previous = input;
        input = output;
        output = previous;
    }
    if (input != first)
    {
        for (uint i = lane; i < count; i += width)
            islandWork[first + i] = islandWork[input + i];
        syncConstraintRayStorage();
    }
}
