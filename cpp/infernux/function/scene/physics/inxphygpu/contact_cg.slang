// SPDX-FileCopyrightText: 2025 The Newton Developers
// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
// Slang adaptation of MuJoCo Warp _src/solver.py preconditioned CG.

#include "contact_solve_common.slang"
#include "constraint_transpose.slang"
#include "contact_step_status.slang"
#include "small_mass.slang"
#include "model.slang"
#include "tree_activity.slang"
#include "linear_dispatch.slang"
#include "fixed_world_selection.slang"

[[vk::binding(18, 0)]] RWStructuredBuffer<float> smallMassFactors;
[[vk::binding(25, 0)]] StructuredBuffer<uint> candidateCount;
[[vk::binding(26, 0)]] StructuredBuffer<uint> contactCounts;
[[vk::binding(27, 0)]] RWStructuredBuffer<uint> contactStepStatus;
struct ContactDispatchGrid
{
    uint groupsX;
    uint groupsY;
    uint groupsZ;
    Atomic<uint> remainingWorlds; // The first grid uses its padding as the batch counter.
};

static const uint ContactGridCount = 7;
[[vk::binding(28, 0)]] RWStructuredBuffer<ContactDispatchGrid> contactSolveDispatches;
[[vk::binding(29, 0)]] RWStructuredBuffer<uint4> contactDirectionDispatch;
[[vk::binding(30, 0)]] StructuredBuffer<uint> narrowphaseStatus;
[[vk::binding(32, 0)]] RWStructuredBuffer<uint> contactSolveWorlds;
[[vk::binding(33, 0)]] RWStructuredBuffer<uint> islandWork;
[[vk::binding(34, 0)]] RWStructuredBuffer<Atomic<uint>> remainingIslands;
[[vk::binding(35, 0)]] StructuredBuffer<BodyModel> islandBodies;
[[vk::binding(36, 0)]] RWStructuredBuffer<TreeActivity> islandLinks;
[[vk::binding(38, 0)]] StructuredBuffer<float> islandWarmstart;
[[vk::binding(39, 0)]] StructuredBuffer<float> islandSmoothAcceleration;
[[vk::binding(41, 0)]] RWStructuredBuffer<Atomic<uint>> islandDispatch;

groupshared uint2 activeWorldStats[2][CgWidth]; // Prefix maximum rows and number of worlds still solving.
groupshared uint transposePrefix[2][LargeCgWidth];
// Workgroup scratch fits a whole small world or a single contact island.
static const uint LocalCgDofLimit = 512;
groupshared float localGradient[LocalCgDofLimit];
groupshared float localPreconditioned[LocalCgDofLimit];
groupshared Atomic<uint> localTransposeCursor[LocalCgDofLimit];
groupshared uint localTransposeOffsets[LocalCgDofLimit + 1];
groupshared uint localActiveDofs[CgWidth]; // One bit per DOF originally assigned to this lane.

// Scene mass blocks are free bodies. Each region owns complete blocks and rows.
static const uint SceneBlockDofs = 6;
static const uint IslandWords = 5;
static const uint IslandPlanWords = IslandWords + 2;
static const uint IslandPrefixWords = 5;
static const uint LocalIslandBlocks = 128; // Planner shared storage is separate from the CG DOF limit.
static const uint PackedIslandWidth = 32;
static const uint PackedIslandParallelGroups = 256;
static const uint PackedIslandDofs = 2 * SceneBlockDofs;
static const uint PackedIslandRows = 16;
static const uint IslandSortTile = 128;

groupshared uint localIslandPlan[IslandPlanWords * LocalIslandBlocks];
groupshared Atomic<uint> localIslandCounters[2 * LocalIslandBlocks];
groupshared uint islandSortTile[IslandSortTile];

uint islandWorldBase(uint world, uint blocks)
{
    return world * ((IslandWords + 2u) * blocks + settings[0].z);
}

struct CgRegion
{
    uint dofs;
    uint blocks;    // First packed block.
    uint blockMap;  // Original block to packed block.
    uint rows;      // First packed constraint row.
    uint transpose; // Offset into this world's transpose storage.
    uint width;     // Lanes cooperating on this region.
};

uint islandPlanBase(uint blocks)
{
    const uint worlds = settings[1].z;
    return islandWorldBase(worlds, blocks) + worlds * blocks;
}

uint islandTileCount(uint blocks)
{
    return (blocks + CgWidth - 1u) / CgWidth;
}

uint islandPackedDofBase(uint world, CgRegion region)
{
    const uint blocks = cgOptions[3].x;
    const uint blockList = region.blockMap + blocks;
    return world * settings[1].y + (region.blocks - blockList) * SceneBlockDofs;
}

uint islandCursorBase(uint packedDofBase)
{
    const uint worlds = settings[1].z;
    const uint countsPerWorld = cgOptions[3].w != 0u ? 3u * cgOptions[3].x : 0u;
    return worlds + 2u + worlds * countsPerWorld + packedDofBase;
}

uint islandDofScratch(uint packedDof)
{
    const uint blocks = cgOptions[3].x;
    return islandPlanBase(blocks) + cgOptions[3].w * settings[1].z + 4u * packedDof;
}

CgRegion worldRegion()
{
    return {settings[1].y, 0u, 0u, 0u, 0u, CgWidth};
}

bool packIsland(uint blocks, uint rowsInIsland)
{
    return blocks * SceneBlockDofs <= PackedIslandDofs && rowsInIsland <= PackedIslandRows;
}

uint packedIslandGroups(uint islands)
{
    const uint filled = islands / PackedIslandWidth + uint(islands % PackedIslandWidth != 0u);
    return min(islands, max(filled, PackedIslandParallelGroups));
}

uint mappedDof<let Island : bool>(CgRegion region, uint index)
{
    if (Island)
        return SceneBlockDofs * islandWork[region.blocks + index / SceneBlockDofs] + index % SceneBlockDofs;
    return index;
}

uint mappedRow<let Island : bool>(CgRegion region, uint index)
{
    return Island ? islandWork[region.rows + index] : index;
}

uint islandDofIndex(CgRegion region, uint dof)
{
    const uint block = islandWork[region.blockMap + dof / SceneBlockDofs] - region.blocks;
    return SceneBlockDofs * block + dof % SceneBlockDofs;
}

struct CgDofCursor
{
    uint index;
    uint remaining;
};

uint firstActiveDof(uint lane, uint mask)
{
    return lane + uint(firstbitlow(mask)) * CgWidth;
}

CgDofCursor firstCgDof(uint lane)
{
    return {lane, 0u};
}

CgDofCursor firstCompactCgDof(uint lane, uint mask)
{
    // The bit after the last possible DOF terminates traversal beyond the model.
    mask |= 1u << (LocalCgDofLimit / CgWidth);
    return {firstActiveDof(lane, mask), mask};
}

void advanceCgDof<let Compact : bool>(uint lane, uint width, inout CgDofCursor cursor)
{
    if (Compact)
    {
        cursor.remaining &= cursor.remaining - 1u;
        cursor.index = firstActiveDof(lane, cursor.remaining);
    }
    else
        cursor.index += width;
}

bool localDofIsActive(uint index)
{
    return (localActiveDofs[index % CgWidth] & (1u << (index / CgWidth))) != 0u;
}

void setContactGrid(uint index, uint x, uint worlds, uint remaining)
{
    contactSolveDispatches[index].groupsX = x;
    contactSolveDispatches[index].groupsY = worlds;
    contactSolveDispatches[index].groupsZ = 1u;
    contactSolveDispatches[index].remainingWorlds.store(remaining);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void prepare_contact_solve_dispatches(uint lane : SV_GroupIndex)
{
    uint worldCount, stride;
    worlds.GetDimensions(worldCount, stride);
    // Contiguous spans keep the resulting work list in original world order.
    const uint span = (worldCount + CgWidth - 1) / CgWidth;
    const uint first = lane * span;
    const uint end = min(first + span, worldCount);
    uint2 active = uint2(0u);
    for (uint world = first; world < end; ++world)
    {
        if (!fixedWorldEnabled(world))
            continue;
        const uint4 progress = worlds[world].progress;
        if (progress.y == Running)
            active = uint2(max(active.x, progress.z), active.y + 1u);
    }
    activeWorldStats[0][lane] = active;
    GroupMemoryBarrierWithGroupSync();
    uint read = 0u;
    for (uint offset = 1u; offset < CgWidth; offset <<= 1)
    {
        const uint2 current = activeWorldStats[read][lane];
        const uint2 earlier = lane < offset ? uint2(0u) : activeWorldStats[read][lane - offset];
        activeWorldStats[1u - read][lane] = uint2(max(current.x, earlier.x), current.y + earlier.y);
        GroupMemoryBarrierWithGroupSync();
        read = 1u - read;
    }
    uint index = activeWorldStats[read][lane].y - active.y;
    for (uint world = first; world < end; ++world)
        if (fixedWorldEnabled(world) && worlds[world].progress.y == Running)
            contactSolveWorlds[index++] = world;
    if (lane == 0)
    {
        const uint2 totals = activeWorldStats[read][CgWidth - 1];
        const uint rows = (totals.x + CgWidth - 1) / CgWidth;
        const uint dofs = (settings[1].y + CgWidth - 1) / CgWidth;
        const uint batch = totals.y;
        const uint3 massGroups = cgOptions[2].xyz;
        setContactGrid(0, 1, batch, totals.y);
        setContactGrid(1, dofs, batch, 0);
        setContactGrid(2, rows, batch, 0);
        setContactGrid(3, max(rows, dofs), batch, 0);
        setContactGrid(4, massGroups.x, batch, 0);
        setContactGrid(5, massGroups.y, batch, 0);
        setContactGrid(6, massGroups.z, batch, 0);
        contactDirectionDispatch[0] = uint4(1, batch, 1, 0);
    }
}

void finishContactStep<let RetainFailure : bool>(uint world)
{
    if (RetainFailure && contactStepStatus[world] != 0u)
        return;
    const uint progress = worlds[world].progress.y;
    const uint2 limits = contactStepLimits(settings);
    // A bounded solve may integrate its best accepted iterate. Capacity failure cannot.
    contactStepStatus[world] = contactStepFailure(candidateCount[world] > limits.x,
        contactCounts[world] > limits.y, progress == CapacityExceeded,
        progress == InvalidFactor || progress == Running, narrowphaseStatus[world]);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void finish_contact_step(uint3 id : SV_DispatchThreadID)
{
    finishContactStep<false>(id.y);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void finish_scene_contact_step(uint3 id : SV_DispatchThreadID)
{
    const uint world = solverDispatchId(id).y;
    if (fixedDispatchWorldEnabled(world))
        finishContactStep<true>(world);
}

CgWorld beginContactCg<let TraceInactive : bool>(uint world, uint lane)
{
    const uint nv = settings[1].y;
    const uint4 limit = settings[0];
    uint rowCount = rowCounts[2 * world].load();
    const uint nonzeros = rowCounts[2 * world + 1].load();
    uint status = rowCount > limit.z || nonzeros > limit.w ? CapacityExceeded : Running;
    if (!TraceInactive && !fixedDispatchWorldEnabled(world))
    {
        rowCount = 0u;
        status = Converged;
    }
    else if (status == Running && (rowCount == 0 || nv == 0))
        status = Converged;
    if (!TraceInactive && broadcastCg(status, lane) != Running)
        return {uint4(0, status, rowCount, 0), float4(0.0), float2(0.0)};
    const uint massBase = world * cgOptions[0].z;
    float trace = 0.0;
    for (uint i = lane; i < nv; i += CgWidth)
        trace += massMatrix[massBase + massTopology[nv + 2 + 2 * massTopology[i]]];
    trace = reduceCg(float4(trace, 0, 0, 0), lane).x;
    return {uint4(0, status, rowCount, 0), float4(0, 0, 0, 1.0 / max(CgMinValue, trace)), float2(0.0)};
}

[shader("compute")]
[numthreads(64, 1, 1)]
void begin_contact_cg(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint world = solverDispatchId(group).y;
    const CgWorld value = beginContactCg<false>(world, lane);
    if (lane == 0)
        worlds[world] = value;
}

float multiplyMass<let Ray : bool>(uint world, uint dof)
{
    const uint nv = settings[1].y;
    const uint dofBase = world * nv;
    const uint massBase = world * cgOptions[0].z;
    float sum = 0.0;
    for (uint i = massTopology[dof]; i < massTopology[dof + 1]; ++i)
    {
        const uint index = nv + 1 + 2 * i;
        const uint column = dofBase + massTopology[index];
        const float value = Ray ? directionHistory[column].z : acceleration[column];
        sum += massMatrix[massBase + massTopology[index + 1]] * value;
    }
    return sum;
}

uint sceneMassRow(uint axis)
{
    return axis * (axis + 1u) / 2u;
}

float sceneMassInput<let Ray : bool>(uint dof)
{
    return Ray ? directionHistory[dof].z : acceleration[dof];
}

float multiplySceneMass<let Ray : bool>(uint world, uint dof)
{
    const uint block = dof / SceneBlockDofs;
    const uint axis = dof % SceneBlockDofs;
    const uint first = world * settings[1].y + block * SceneBlockDofs;
    const uint base = world * cgOptions[0].z + block * sceneMassRow(SceneBlockDofs);
    const uint row = base + sceneMassRow(axis);
    // Scene bodies are independent six-DOF blocks. Match the adjacency order exactly.
    float sum = 0.0;
    sum += massMatrix[row + axis] * sceneMassInput<Ray>(first + axis);
    for (uint column = axis; column != 0u;)
    {
        --column;
        sum += massMatrix[row + column] * sceneMassInput<Ray>(first + column);
    }
    for (uint column = axis + 1u; column < SceneBlockDofs; ++column)
        sum += massMatrix[base + sceneMassRow(column) + axis] * sceneMassInput<Ray>(first + column);
    return sum;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cg_initial_mass_product(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    const uint nv = settings[1].y;
    if (id.x < nv && worlds[id.y].progress.y == Running)
    {
        const uint i = id.y * nv + id.x;
        massProducts[i] = float2(multiplyMass<false>(id.y, id.x), 0.0);
    }
}

uint reserveTransposeEntry<let Local : bool, let Island : bool>(uint cursorBase, uint dof)
{
    if (Local)
        return localTransposeCursor[dof].add(1u);
    if (Island)
        return remainingIslands[cursorBase + dof].add(1u);
    return transposeAddress[cursorBase + dof].add(1u);
}

void distributeTransposeEntries<let Scatter : bool, let Local : bool, let Island : bool>(
    uint world, uint rowIndex, CgRegion region)
{
    const uint4 limits = settings[0];
    const uint cursorBase = Island ? islandCursorBase(islandPackedDofBase(world, region)) :
                                     transposeCursorBase(world, settings[1].y);
    const uint entryBase = world * limits.w;
    const ConstraintRow row = rows[world * limits.z + rowIndex];
    const uint columnBase = entryBase + row.layout.x;
    for (uint i = 0; i < row.layout.y; ++i)
    {
        const ConstraintColumn column = columns[columnBase + i];
        if (column.value != 0.0)
        {
            const uint dof = Island ? islandDofIndex(region, column.dof) : column.dof;
            const uint index = reserveTransposeEntry<Local, Island>(cursorBase, dof);
            if (Scatter)
                transposeEntries[entryBase + region.transpose + index] = {rowIndex, column.value};
        }
    }
}

void distributeCgTranspose<let Scatter : bool>(uint3 id)
{
    id = solverDispatchId(id);
    const uint4 progress = worlds[id.y].progress;
    if (progress.y == Running && id.x < progress.z)
        distributeTransposeEntries<Scatter, false, false>(id.y, id.x, worldRegion());
}

[shader("compute")]
[numthreads(64, 1, 1)]
void count_cg_transpose(uint3 id : SV_DispatchThreadID)
{
    distributeCgTranspose<false>(id);
}

uint transposeCount<let Local : bool, let Island : bool>(uint cursorBase, uint dof)
{
    if (Local)
        return localTransposeCursor[dof].load();
    if (Island)
        return remainingIslands[cursorBase + dof].load();
    return transposeAddress[cursorBase + dof].load();
}

void prefixTranspose<let Local : bool, let Island : bool>(uint world, CgRegion region, uint lane)
{
    const uint nv = region.dofs;
    const uint offsetBase = transposeOffsetBase(world, nv);
    const uint packedDofBase = Island ? islandPackedDofBase(world, region) : 0u;
    const uint cursorBase = Island ? islandCursorBase(packedDofBase) : transposeCursorBase(world, nv);
    const uint width = region.width;
    uint total = 0;
    for (uint first = 0; first < nv; first += width)
    {
        const uint dof = first + lane;
        const uint count = dof < nv ? transposeCount<Local, Island>(cursorBase, dof) : 0u;
        transposePrefix[0][lane] = count;
        GroupMemoryBarrierWithGroupSync();
        uint read = 0;
        for (uint stride = 1; stride < width; stride *= 2)
        {
            const uint earlier = lane < stride ? 0u : transposePrefix[read][lane - stride];
            transposePrefix[1 - read][lane] = transposePrefix[read][lane] + earlier;
            GroupMemoryBarrierWithGroupSync();
            read = 1 - read;
        }
        const uint start = total + transposePrefix[read][lane] - count;
        total += transposePrefix[read][width - 1];
        GroupMemoryBarrierWithGroupSync();
        if (dof < nv)
        {
            if (Local)
            {
                localTransposeOffsets[dof] = start;
                localTransposeCursor[dof].store(start);
            }
            else if (Island)
            {
                const uint scratch = islandDofScratch(packedDofBase + dof);
                islandWork[scratch] = start;
                islandWork[scratch + 1u] = start + count;
                remainingIslands[cursorBase + dof].store(start);
            }
            else
            {
                transposeAddress[offsetBase + dof].store(start);
                transposeAddress[cursorBase + dof].store(start);
            }
        }
    }
    if (lane == 0)
    {
        if (Local)
            localTransposeOffsets[nv] = total;
        else if (!Island)
            transposeAddress[offsetBase + nv].store(total);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void prefix_cg_transpose(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint world = solverDispatchId(group).y;
    if (broadcastCg(worlds[world].progress.y, lane) == Running)
        prefixTranspose<false, false>(world, worldRegion(), lane);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void scatter_cg_transpose(uint3 id : SV_DispatchThreadID)
{
    distributeCgTranspose<true>(id);
}

bool precedesTransposeEntry(TransposedConstraint a, TransposedConstraint b)
{
    return a.row < b.row || (a.row == b.row && asuint(a.value) < asuint(b.value));
}

void sortTransposeEntries(uint start, uint end)
{
    const uint count = end - start;
    uint gap = 1;
    while (gap < count / 3)
        gap = 3 * gap + 1;
    for (; gap != 0; gap /= 3)
    {
        for (uint i = start + gap; i < end; ++i)
        {
            const TransposedConstraint value = transposeEntries[i];
            uint at = i;
            while (at - start >= gap)
            {
                const TransposedConstraint earlier = transposeEntries[at - gap];
                if (!precedesTransposeEntry(value, earlier))
                    break;
                transposeEntries[at] = earlier;
                at -= gap;
            }
            transposeEntries[at] = value;
        }
    }
}

uint transposeStart<let Local : bool>(uint world, uint dof, uint nv)
{
    if (Local)
        return localTransposeOffsets[dof];
    return transposeAddress[transposeOffsetBase(world, nv) + dof].load();
}

float projectGradient<let Local : bool, let Island : bool>(
    uint world, uint dof, CgRegion region, bool first)
{
    const uint4 limits = settings[0];
    const uint entryBase = world * limits.w + region.transpose;
    const uint scratch = Island && !Local ? islandDofScratch(islandPackedDofBase(world, region) + dof) : 0u;
    const uint start = entryBase + (Island && !Local ? islandWork[scratch] :
                                                     transposeStart<Local>(world, dof, region.dofs));
    const uint end = entryBase + (Island && !Local ? islandWork[scratch + 1u] :
                                                   transposeStart<Local>(world, dof + 1u, region.dofs));
    // Canonicalize the integer scatter once per substep. Each lane owns its entire column.
    if (first)
        sortTransposeEntries(start, end);

    const uint rowBase = world * limits.z;
    precise float force = 0.0;
    for (uint i = start; i < end; ++i)
    {
        const TransposedConstraint entry = transposeEntries[i];
        force += entry.value * constraintState[rowBase + entry.row].force;
    }
    const uint index = world * settings[1].y + mappedDof<Island>(region, dof);
    return massProducts[index].x - smoothForce[index] - force;
}

void projectCgGradient<let First : bool>(uint3 id)
{
    id = solverDispatchId(id);
    const uint nv = settings[1].y;
    if (id.x >= nv)
        return;
    const uint index = id.y * nv + id.x;
    float result = 0.0;
    if (worlds[id.y].progress.y == Running)
        result = projectGradient<false, false>(id.y, id.x, worldRegion(), First);
    gradient[index] = result;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cg_project_first_gradient(uint3 id : SV_DispatchThreadID)
{
    projectCgGradient<true>(id);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cg_project_gradient(uint3 id : SV_DispatchThreadID)
{
    projectCgGradient<false>(id);
}

float2 getCgGradient<let Local : bool, let Island : bool>(uint base, uint dof)
{
    if (Local)
        return float2(localGradient[dof], localPreconditioned[dof]);
    if (Island)
    {
        const uint scratch = islandDofScratch(base + dof);
        return asfloat(uint2(islandWork[scratch + 2u], islandWork[scratch + 3u]));
    }
    return float2(gradient[base + dof], preconditionedGradient[base + dof]);
}

uint cgStopStatus(uint world, CgWorld state, float4 sums)
{
    const float scale = state.search.w;
    const float tolerance = asfloat(settings[2 + world].z);
    const bool done = state.progress.x == 0u ? max(0.0, 0.5 * scale * sums.w) < tolerance :
                      state.search.x == 0.0 || scale * sqrt(sums.z) < tolerance ||
                      (state.search.y > 0.0 && scale * state.search.y < tolerance);
    return done ? Converged : state.progress.x >= cgOptions[0].x ? IterationLimit : Running;
}

float cgDirectionBeta(CgWorld state, float4 sums)
{
    return state.progress.x == 0u ? 0.0 : max(0.0, sums.x / max(CgMinValue, sums.y));
}

bool selectCgDirection<let Local : bool, let Compact : bool, let Island : bool>(
    uint world, uint lane, CgDofCursor first, CgRegion region, inout CgWorld state)
{
    const uint base = world * settings[1].y;
    const uint gradientBase = Island && !Local ? islandPackedDofBase(world, region) : base;
    float4 partial = float4(0.0);
    for (CgDofCursor dof = first; dof.index < region.dofs; advanceCgDof<Compact>(lane, region.width, dof))
    {
        const uint i = dof.index;
        const float2 value = getCgGradient<Local, Island>(gradientBase, i);
        const float grad = value.x;
        const float scaled = value.y;
        const float2 prev = directionHistory[base + mappedDof<Island>(region, i)].xy;
        partial += float4(grad * (scaled - prev.y), prev.x * prev.y, grad * grad, grad * scaled);
    }
    const float4 sums = reduceCg(partial, lane, region.width);
    const bool initial = state.progress.x == 0;
    const uint status = broadcastCg(cgStopStatus(world, state, sums), lane);
    if (status != Running)
    {
        state.progress.y = status;
        return false;
    }

    const float beta = cgDirectionBeta(state, sums);
    float directionNorm = 0.0;
    for (CgDofCursor dof = first; dof.index < region.dofs; advanceCgDof<Compact>(lane, region.width, dof))
    {
        const uint i = dof.index;
        const uint index = base + mappedDof<Island>(region, i);
        const float2 value = getCgGradient<Local, Island>(gradientBase, i);
        const float direction = initial ? -value.y : -value.y + beta * directionHistory[index].z;
        directionHistory[index] = float4(value, direction, 0.0);
        directionNorm += direction * direction;
    }
    state.search.z = reduceCg(float4(directionNorm, 0, 0, 0), lane, region.width).x;
    return true;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cg_search_direction(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint world = solverDispatchId(group).y;
    CgWorld state = worlds[world];
    if (broadcastCg(state.progress.y, lane) != Running)
        return;
    const bool keepSolving =
        selectCgDirection<false, false, false>(world, lane, firstCgDof(lane), worldRegion(), state);
    if (lane == 0)
    {
        worlds[world] = state;
        // The final Running world disables the remaining grids for this substep.
        if (!keepSolving && contactSolveDispatches[0].remainingWorlds.add(0xffffffffu) == 1u)
            for (uint grid = 0; grid < ContactGridCount; ++grid)
                contactSolveDispatches[grid].groupsY = 0u;
    }
}

void writeConstraintRay(uint world, uint index, ConstraintRow row)
{
    const uint base = world * settings[0].w + row.layout.x;
    const uint dofBase = world * settings[1].y;
    float value = 0.0;
    for (uint i = 0; i < row.layout.y; ++i)
    {
        const ConstraintColumn column = columns[base + i];
        value += column.value * directionHistory[dofBase + column.dof].z;
    }
    constraintState[index].ray = value;
}

float2 computeMassRay<let Compact : bool, let Island : bool>(uint world, uint lane, CgDofCursor first, CgRegion region)
{
    const uint nv = settings[1].y;
    float2 gauss = float2(0.0);
    for (CgDofCursor dof = first; dof.index < region.dofs; advanceCgDof<Compact>(lane, region.width, dof))
    {
        const uint i = mappedDof<Island>(region, dof.index);
        const uint index = world * nv + i;
        const float ma = massProducts[index].x;
        const float mv = Island ? multiplySceneMass<true>(world, i) : multiplyMass<true>(world, i);
        massProducts[index] = float2(ma, mv);
        gauss += directionHistory[index].z * float2(ma - smoothForce[index], mv);
    }
    return reduceCg(float4(gauss, 0, 0), lane, region.width).xy;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cg_ray_mass_and_gauss(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    group = solverDispatchId(group);
    const uint world = group.y;
    CgWorld state = worlds[world];
    if (broadcastCg(state.progress.y, lane) != Running)
        return;
    const float2 gauss = computeMassRay<false, false>(world, lane, firstCgDof(lane), worldRegion());
    if (lane == 0)
    {
        state.gauss = gauss;
        worlds[world] = state;
    }
}

static const uint ConeSatisfied = 0;
static const uint ConeQuadratic = 1;
static const uint ConeMiddle = 2;

uint coneRegion(float normal, float tangent, float mu)
{
    if (normal >= mu * tangent)
        return ConeSatisfied;
    return mu * normal + tangent <= 0.0 || tangent == 0.0 ? ConeQuadratic : ConeMiddle;
}

float frictionRayCostChange(float start, float delta, float friction, float radius, float diagonal)
{
    const float end = start + delta;
    const bool previousQuadratic = -radius < start && start < radius;
    const bool nextQuadratic = -radius < end && end < radius;
    if (previousQuadratic && nextQuadratic)
        return 0.5 * diagonal * delta * (start + end);
    if (start <= -radius && end <= -radius)
        return -friction * delta;
    if (start >= radius && end >= radius)
        return friction * delta;
    if (previousQuadratic)
    {
        const float side = end >= radius ? 1.0 : -1.0;
        const float gap = radius - side * start;
        return side * friction * delta - 0.5 * diagonal * gap * gap;
    }
    if (nextQuadratic)
    {
        const float magnitude = abs(end);
        const float gap = radius - magnitude;
        if (start * end >= 0.0)
            return (start >= radius ? friction : -friction) * delta + 0.5 * diagonal * gap * gap;
        return -(friction * (abs(start) - radius) + 0.5 * diagonal * gap * (radius + magnitude));
    }
    return (end >= radius ? friction : -friction) * (end + start);
}

float4 cgRowRay(uint index, uint contactBase, bool elliptic, float inverseFrictionRatio, float alpha)
{
    const ConstraintRow row = rows[index];
    const uint kind = row.kind;
    const bool cone = elliptic && kind == ContactRow;
    // A cone's first row evaluates all components. Skip the others before
    // loading their solve state and contact records.
    if (kind == EqualityRow || (cone && row.layout.w != 0u))
        return float4(0.0);
    const float start = constraintState[index].residual;
    const float direction = constraintState[index].ray;
    const float diagonal = row.diagonal;
    const float delta = alpha * direction;
    const float end = start + delta;
    if (isFrictionConstraint(kind))
    {
        const float friction = row.frictionLoss;
        const float radius = friction / diagonal;
        const ConstraintEvaluation before = evaluateFriction(start, diagonal, friction);
        const ConstraintEvaluation after = evaluateFriction(end, diagonal, friction);
        return float4(frictionRayCostChange(start, delta, friction, radius, diagonal), -after.force * direction,
                      after.state == QuadraticConstraint ? diagonal * direction * direction : 0.0, before.cost);
    }
    if (cone)
    {
        const Contact contact = contacts[contactBase + row.layout.z];
        if (contact.geometry.z > 1)
        {
            const float mu = contact.friction.x * inverseFrictionRatio;
            float3 quadratic = diagonal * float3(0.5 * start * start, start * direction, direction * direction);
            float3 tangent = float3(0.0);
            float2 tangentStart = float2(0.0);
            for (uint j = 1; j < contact.geometry.z; ++j)
            {
                const float u = constraintState[index + j].residual;
                const float v = constraintState[index + j].ray;
                const float t = u + alpha * v;
                const float d = rows[index + j].diagonal;
                const float muj = contactFriction(contact, j - 1);
                quadratic += d * float3(0.5 * u * u, u * v, v * v);
                const float tv = muj * t;
                const float vv = muj * v;
                const float uu = muj * u;
                tangent += float3(tv * tv, tv * vv, vv * vv);
                tangentStart += float2(uu * uu, uu * vv);
            }
            const float dm = diagonal / max(CgMinValue, mu * mu * (1.0 + mu * mu));
            const float n0 = mu * start;
            const float n = mu * end;
            const float t0 = sqrt(tangentStart.x);
            const float t = sqrt(tangent.x);
            const uint previous = coneRegion(n0, t0, mu);
            const uint next = coneRegion(n, t, mu);
            const float previousGap = n0 - mu * t0;
            const float oldCost = previous == ConeQuadratic ? quadratic.x :
                                  previous == ConeMiddle ? 0.5 * dm * previousGap * previousGap : 0.0;
            const float quadraticDelta = alpha * (quadratic.y + 0.5 * alpha * quadratic.z);
            if (next == ConeSatisfied)
                return float4(-oldCost, 0.0, 0.0, oldCost);
            if (next == ConeQuadratic)
            {
                float change = quadraticDelta;
                if (previous == ConeMiddle)
                {
                    const float boundary = mu * n0 + t0;
                    change += 0.5 * dm * boundary * boundary;
                }
                else if (previous == ConeSatisfied)
                    change = 0.5 * dm * (1.0 + mu * mu) * (n * n + tangent.x);
                return float4(change, quadratic.y + alpha * quadratic.z, quadratic.z, oldCost);
            }

            const float tSlope = tangent.y / t;
            const float tCurvature = max(0.0, tangent.z - tSlope * tSlope) / t;
            const float gap = n - mu * t;
            const float gapSlope = mu * (direction - tSlope);
            float change = 0.5 * dm * gap * gap;
            if (previous == ConeMiddle)
            {
                const float tDelta = alpha * (2.0 * tangentStart.y + alpha * tangent.z) / (t + t0);
                const float gapDelta = mu * (delta - tDelta);
                change = 0.5 * dm * gapDelta * (2.0 * previousGap + gapDelta);
            }
            else if (previous == ConeQuadratic)
            {
                const float boundary = mu * n + t;
                change = quadraticDelta - 0.5 * dm * boundary * boundary;
            }
            return float4(change, dm * gap * gapSlope,
                          dm * (gapSlope * gapSlope - gap * mu * tCurvature), oldCost);
        }
    }

    const float before = min(start, 0.0);
    const float after = min(end, 0.0);
    const float displacement = start < 0.0 && end < 0.0 ? delta : after - before;
    return diagonal * float4(0.5 * displacement * (after + before), after * direction,
                             end < 0.0 ? direction * direction : 0.0, 0.5 * before * before);
}

float2 equalityRayTerms<let Island : bool, let Serial : bool>(uint world, uint rowCount, uint lane, CgRegion region)
{
    const uint base = world * settings[0].z;
    const uint stride = Serial ? 1u : region.width;
    float2 sum = float2(0.0);
    for (uint i = lane; i < rowCount; i += stride)
    {
        const uint index = base + mappedRow<Island>(region, i);
        const ConstraintRow row = rows[index];
        if (row.kind == EqualityRow)
        {
            const float direction = constraintState[index].ray;
            sum += (row.diagonal * direction) * float2(constraintState[index].residual, direction);
        }
    }
    return Serial ? sum : reduceCg(float4(sum, 0.0, 0.0), lane, region.width).xy;
}

float4 evaluateCgRay<let Island : bool, let Serial : bool>(CgWorld state, uint world, uint lane, float alpha, CgRegion region)
{
    const uint4 limit = settings[0];
    const bool elliptic = (settings[1].w & EllipticCone) != 0;
    const float ratio = asfloat(settings[2 + world].y);
    const uint stride = Serial ? 1u : region.width;
    float4 sum = float4(0.0);
    for (uint row = lane; row < state.progress.z; row += stride)
        sum += cgRowRay(world * limit.z + mappedRow<Island>(region, row), world * limit.y, elliptic, ratio, alpha);
    if (!Serial)
        sum = reduceCg(sum, lane, region.width);
    sum.xyz += float3(alpha * (state.gauss.x + 0.5 * alpha * state.gauss.y),
                      state.gauss.x + alpha * state.gauss.y, state.gauss.y);
    return sum;
}

struct RayPoint
{
    float alpha;
    float3 value; // change in cost, derivative, curvature
};

bool tightenRay(inout RayPoint bound, RayPoint candidate)
{
    const float here = bound.value.y;
    const float next = candidate.value.y;
    const bool closer = (here < next && next < 0.0) || (here > next && next > 0.0);
    if (closer)
        bound = candidate;
    return closer;
}

bool acceptRay(inout RayPoint best, RayPoint candidate, float tolerance)
{
    const bool acceptable = abs(candidate.value.y) < tolerance && candidate.value.x < 0.0;
    if (acceptable && candidate.value.x < best.value.x)
        best = candidate;
    return acceptable;
}

float newtonAlpha(RayPoint point)
{
    return point.alpha - point.value.y / max(CgMinValue, point.value.z);
}

void syncConstraintRayStorage()
{
    __target_switch
    {
    case wgsl: __intrinsic_asm "storageBarrier()";
    default: DeviceMemoryBarrierWithGroupSync();
    }
}

void syncCgScratch<let Local : bool>()
{
    if (Local)
        GroupMemoryBarrierWithGroupSync();
    else
        syncConstraintRayStorage();
}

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

    IslandPrefix runningPrefix = {uint3(rowList, blockList, 0u), uint2(0u)};
    for (uint baseRoot = 0u; baseRoot < blocks; baseRoot += CgWidth)
    {
        const uint root = baseRoot + lane;
        IslandPrefix item = {uint3(0u), uint2(0u)};
        uint rowsInIsland = 0u;
        uint memberCount = 0u;
        if (root < blocks)
        {
            rowsInIsland = localIslandCounters[root].exchange(0u);
            memberCount = localIslandCounters[2u * blocks + root].load();
            const uint colsInIsland = localIslandCounters[blocks + root].load();
            const bool packed = packIsland(memberCount, rowsInIsland);
            item = {uint3(rowsInIsland, memberCount, colsInIsland),
                    uint2(uint(rowsInIsland != 0u && packed), uint(rowsInIsland != 0u && !packed))};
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
            localIslandPlan[record + 4u] = packIsland(memberCount, rowsInIsland) ? excl.jobs.x : excl.jobs.y;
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
        const uint2 jobs = runningPrefix.jobs;
        remainingIslands[world].store(jobs.x + jobs.y);
        for (uint kind = 0u; kind < 2u; ++kind)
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
    const uint2 firstJob = uint2(localIslandCounters[2u * blocks].load(), localIslandCounters[2u * blocks + 1u].load());
    for (uint root = lane; root < blocks; root += CgWidth)
    {
        const uint record = IslandWords * root;
        const uint rowsInIsland = localIslandPlan[record + 1u];
        if (rowsInIsland != 0u)
        {
            const uint job = world * blocks + root;
            const uint localOrd = localIslandPlan[record + 4u];
            if (packIsland(localIslandPlan[record + 3u], rowsInIsland))
                islandWork[queueBase + firstJob.x + localOrd] = job;
            else
                islandWork[queueBase + queueCapacity - 1u - (firstJob.y + localOrd)] = job;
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

struct IslandPrefix
{
    uint3 spans; // Constraint rows, free body blocks, transpose entries.
    uint2 jobs;  // Tiny islands and cooperative islands.
};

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
    return {blocks, islandWorldBase(world, blocks), plan, plan + IslandWords * blocks,
            plan + (IslandWords + 1u) * blocks, settings[1].z + 2u + 3u * world * blocks};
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
}

IslandPrefix loadIslandPrefix(uint target)
{
    return {uint3(islandWork[target], islandWork[target + 1u], islandWork[target + 2u]),
            uint2(islandWork[target + 3u], islandWork[target + 4u])};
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
        remainingIslands[layout.counts + 2u * layout.blocks + root].add(1u);
    }
    const uint4 limits = settings[0];
    for (uint row = id.x; row < count; row += islandTileCount(layout.blocks) * CgWidth)
    {
        const uint4 entry = rows[world * limits.z + row].layout;
        const uint dof = columns[world * limits.w + entry.x].dof;
        const uint root = islandWork[layout.roots + dof / SceneBlockDofs];
        remainingIslands[layout.counts + root].add(1u);
        remainingIslands[layout.counts + layout.blocks + root].add(entry.y);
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
    IslandPrefix value = {uint3(0u), uint2(0u)};
    if (root < layout.blocks)
    {
        const uint rowsInIsland = remainingIslands[layout.counts + root].exchange(0u);
        const uint columnsInIsland = remainingIslands[layout.counts + layout.blocks + root].load();
        const uint members = remainingIslands[layout.counts + 2u * layout.blocks + root].exchange(0u);
        const bool packed = packIsland(members, rowsInIsland);
        const bool superIsl = members * SceneBlockDofs > LocalCgDofLimit;
        value = {uint3(rowsInIsland, members, columnsInIsland),
                 uint2(uint(rowsInIsland != 0u && packed), uint(rowsInIsland != 0u && !packed && !superIsl))};
        const uint output = layout.base + IslandWords * root;
        islandWork[output + 1u] = rowsInIsland;
        islandWork[output + 3u] = members;
    }
    IslandPrefix total;
    const IslandPrefix end = scanIslandPrefix(lane, value, total);
    if (root < layout.blocks)
        storeIslandPrefix(layout.plan + IslandWords * root, subtractIslandPrefix(end, value));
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
    IslandPrefix prefix = {uint3(0u), uint2(0u)};
    for (uint first = 0u; first < tiles; first += CgWidth)
    {
        const uint tile = first + lane;
        const uint address = layout.tiles + IslandPrefixWords * tile;
        IslandPrefix value = {uint3(0u), uint2(0u)};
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
        remainingIslands[world].store(prefix.jobs.x + prefix.jobs.y);
        for (uint kind = 0u; kind < 2u; ++kind)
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
    return addIslandPrefix(loadIslandPrefix(layout.plan + IslandWords * root),
                           loadIslandPrefix(layout.tiles + IslandPrefixWords * (root / CgWidth)));
}

void registerSuperIsland(uint world, uint rowsInIsland, uint memberCount, uint firstRow, uint firstBlock,
                         uint blockMap, uint transposeOffset, uint packedBlockOffset);

[shader("compute")]
[numthreads(CgWidth, 1, 1)]
void scatter_large_scene_islands(uint3 id : SV_DispatchThreadID)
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
                if (memberCount * SceneBlockDofs > LocalCgDofLimit)
                {
                    remainingIslands[world].add(1u);
                    registerSuperIsland(world, rowsInIsland, memberCount, firstRow, firstBlock,
                                        blockMap, offset.spans.z, offset.spans.y);
                }
                else
                {
                    const uint worlds = settings[1].z;
                    const uint queue = islandWorldBase(worlds, layout.blocks);
                    const uint kind = packIsland(memberCount, rowsInIsland) ? 0u : 1u;
                    const uint first = islandWork[layout.tiles + IslandPrefixWords * islandTileCount(layout.blocks) + kind];
                    const uint job = first + offset.jobs[kind];
                    const uint slot = kind == 0u ? job : worlds * layout.blocks - 1u - job;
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
        const uint slot = remainingIslands[layout.counts + root].add(1u);
        islandWork[rowList + largeIslandOffset(layout, root).spans.x + slot] = row;
    }
}

[shader("compute")]
[numthreads(CgWidth, 1, 1)]
void order_packed_scene_islands(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    const uint world = id.y;
    if (world == NoIndex || !fixedDispatchWorldEnabled(world))
        return;
    const uint count = largeIslandConstraintCount(world);
    const uint blocks = cgOptions[3].x;
    if (count == 0u || count == IslandConstraintOverflow || id.x >= blocks)
        return;
    const uint base = islandWorldBase(world, blocks);
    const uint record = base + IslandWords * id.x;
    const uint rowCount = islandWork[record + 1u];
    const uint memberCount = islandWork[record + 3u];
    if (rowCount == 0u || memberCount * SceneBlockDofs > LocalCgDofLimit)
        return;
    const uint row = islandWork[record];
    const uint first = islandWork[record + 2u];
    const uint end = first + memberCount;
    // Restore authored index order after the parallel scatters so CG reductions are reproducible.
    sortIslandIndices(row, row + rowCount);
    sortIslandIndices(first, end);
    for (uint pos = first; pos < end; ++pos)
        islandWork[base + IslandWords * blocks + islandWork[pos]] = pos;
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

uint lineSearchValue<let Serial : bool>(uint value, uint lane)
{
    return Serial ? value : broadcastCg(value, lane);
}

void searchProjectedRay<let Island : bool, let Serial : bool>(
    uint world, uint lane, CgRegion region, inout CgWorld state)
{
    // Equality is quadratic at every alpha, so its ray coefficients can be evaluated once.
    CgWorld ray = state;
    ray.gauss += equalityRayTerms<Island, Serial>(world, state.progress.z, lane, region);
    const float4 initial = evaluateCgRay<Island, Serial>(ray, world, lane, 0.0, region);
    const float noise = AlphaNoise * (sqrt(2.0 * max(0.0, initial.w) * max(0.0, initial.z - ray.gauss.y)) +
                                     abs(ray.gauss.x));
    const float2 tolerances = asfloat(settings[2 + world].zw);
    const float tolerance = max(noise, tolerances.x * tolerances.y * sqrt(state.search.z) / state.search.w);
    RayPoint best = {0.0, float3(0.0)};
    bool finished = abs(initial.y) <= noise;
    if (lineSearchValue<Serial>(finished ? 1u : 0u, lane) == 0u)
    {
        const RayPoint origin = {0.0, initial.xyz};
        const float alpha = newtonAlpha(origin);
        const RayPoint trial = {alpha, evaluateCgRay<Island, Serial>(ray, world, lane, alpha, region).xyz};
        finished = acceptRay(best, trial, tolerance);
        if (trial.value.x < best.value.x)
            best = trial;
        RayPoint lo = trial.value.y < origin.value.y ? trial : origin;
        RayPoint hi = trial.value.y < origin.value.y ? origin : trial;
        const uint iterationLimit = lineSearchValue<Serial>(cgOptions[0].y, lane);
        for (uint i = 0; i < iterationLimit; ++i)
        {
            if (lineSearchValue<Serial>(finished ? 1u : 0u, lane) != 0u)
                break;
            const float left = newtonAlpha(lo);
            const float right = newtonAlpha(hi);
            const float mid = 0.5 * (lo.alpha + hi.alpha);
            const RayPoint leftPoint = {left, evaluateCgRay<Island, Serial>(ray, world, lane, left, region).xyz};
            const RayPoint rightPoint = {right, evaluateCgRay<Island, Serial>(ray, world, lane, right, region).xyz};
            const RayPoint midPoint = {mid, evaluateCgRay<Island, Serial>(ray, world, lane, mid, region).xyz};
            RayPoint accepted = {0.0, float3(0.0)};
            const bool acceptLeft = acceptRay(accepted, leftPoint, tolerance);
            const bool acceptRight = acceptRay(accepted, rightPoint, tolerance);
            const bool acceptMid = acceptRay(accepted, midPoint, tolerance);
            if (acceptLeft || acceptRight || acceptMid)
            {
                best = accepted;
                finished = true;
            }
            else
            {
                const bool loLeft = tightenRay(lo, leftPoint);
                const bool loMid = tightenRay(lo, midPoint);
                const bool loRight = tightenRay(lo, rightPoint);
                const bool overshoot = hi.value.y < 0.0 && rightPoint.value.y > 0.0;
                const bool hiRight = tightenRay(hi, rightPoint);
                if (overshoot)
                    hi = rightPoint;
                const bool hiMid = tightenRay(hi, midPoint);
                const bool hiLeft = tightenRay(hi, leftPoint);
                finished = !(loLeft || loMid || loRight || overshoot || hiRight || hiMid || hiLeft);
                if (lo.value.x < best.value.x)
                    best = lo;
                if (hi.value.x < best.value.x)
                    best = hi;
            }
        }
    }
    state.progress.x += 1;
    if (!finished)
        state.progress.w |= LineSearchLimit;
    state.search.xy = float2(best.alpha, -best.value.x);
}

void searchContactRay<let Island : bool>(uint world, uint lane, CgRegion region, inout CgWorld state)
{
    const uint base = world * settings[0].z;
    for (uint i = lane; i < state.progress.z; i += region.width)
    {
        const uint index = base + mappedRow<Island>(region, i);
        writeConstraintRay(world, index, rows[index]);
    }
    syncConstraintRayStorage();
    searchProjectedRay<Island, false>(world, lane, region, state);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cg_line_search(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    group = solverDispatchId(group);
    CgWorld state = worlds[group.y];
    if (broadcastCg(state.progress.y, lane) != Running)
        return;
    searchContactRay<false>(group.y, lane, worldRegion(), state);
    if (lane == 0)
        worlds[group.y] = state;
}

static const ConstraintEvaluation SatisfiedRow = {0.0, 0.0, SatisfiedConstraint};

ConstraintEvaluation evaluateScalarRow(ConstraintRow row, float residual)
{
    if (row.kind == EqualityRow)
        return evaluateQuadratic(residual, row.diagonal);
    if (isFrictionConstraint(row.kind))
        return evaluateFriction(residual, row.diagonal, row.frictionLoss);
    return residual >= 0.0 ? SatisfiedRow : evaluateQuadratic(residual, row.diagonal);
}

float rowResidual<let Initial : bool>(uint world, uint index, ConstraintRow row, float alpha)
{
    if (!Initial)
    {
        const ConstraintSolveState old = constraintState[index];
        return old.residual + alpha * old.ray;
    }
    const uint base = world * settings[0].w + row.layout.x;
    const uint dofBase = world * settings[1].y;
    float residual = -row.state.w;
    for (uint col = 0; col < row.layout.y; ++col)
    {
        const ConstraintColumn entry = columns[base + col];
        residual += entry.value * acceleration[dofBase + entry.dof];
    }
    return residual;
}

void writeEvaluatedRow<let Initial : bool>(uint index, float residual, ConstraintEvaluation value)
{
    const float ray = Initial ? 0.0 : constraintState[index].ray;
    constraintState[index] = {residual, ray, value.force, value.state};
}

void updateConstraintRows<let Initial : bool>(uint world, uint index, float alpha)
{
    const ConstraintRow row = rows[index];
    if (row.kind != ContactRow || (settings[1].w & EllipticCone) == 0)
    {
        const float residual = rowResidual<Initial>(world, index, row, alpha);
        writeEvaluatedRow<Initial>(index, residual, evaluateScalarRow(row, residual));
        return;
    }
    // One invocation owns all components of an elliptic cone. This avoids
    // reading a neighbour's residual while it is advancing the same search ray.
    if (row.layout.w != 0u)
        return;
    const Contact contact = contacts[world * settings[0].y + row.layout.z];
    const uint count = contact.geometry.z;
    const float first = rowResidual<Initial>(world, index, row, alpha);
    if (count == 1u)
    {
        writeEvaluatedRow<Initial>(index, first, evaluateScalarRow(row, first));
        return;
    }

    float residuals[6];
    residuals[0] = first;
    float tangentSquared = 0.0;
    for (uint ordinal = 1; ordinal < count; ++ordinal)
    {
        const uint component = index + ordinal;
        const float residual = rowResidual<Initial>(world, component, rows[component], alpha);
        residuals[ordinal] = residual;
        const float value = residual * contactFriction(contact, ordinal - 1u);
        tangentSquared += value * value;
    }
    const float mu = contact.friction.x * asfloat(settings[2 + world].y);
    const float normal = first * mu;
    const float tangent = sqrt(tangentSquared);
    if (normal >= mu * tangent)
    {
        for (uint ordinal = 0; ordinal < count; ++ordinal)
            writeEvaluatedRow<Initial>(index + ordinal, residuals[ordinal], SatisfiedRow);
    }
    else if (mu * normal + tangent <= 0.0 || tangent == 0.0)
    {
        for (uint ordinal = 0; ordinal < count; ++ordinal)
            writeEvaluatedRow<Initial>(index + ordinal, residuals[ordinal],
                                       evaluateQuadratic(residuals[ordinal], rows[index + ordinal].diagonal));
    }
    else
    {
        const float dm = row.diagonal / max(CgMinValue, mu * mu * (1.0 + mu * mu));
        const float gap = normal - mu * tangent;
        const float force = -dm * gap * mu;
        writeEvaluatedRow<Initial>(index, first, {force, 0.5 * dm * gap * gap, EllipticMiddleState});
        for (uint ordinal = 1; ordinal < count; ++ordinal)
        {
            const float friction = contactFriction(contact, ordinal - 1u);
            const float componentForce =
                -force * residuals[ordinal] * friction * friction / max(CgMinValue, tangent);
            writeEvaluatedRow<Initial>(index + ordinal, residuals[ordinal],
                                       {componentForce, 0.0, EllipticMiddleState});
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cg_initialize_constraint_residuals(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    const uint4 progress = worlds[id.y].progress;
    if (progress.y == Running && id.x < progress.z)
        updateConstraintRows<true>(id.y, id.y * settings[0].z + id.x, 0.0);
}

void applyDofStep(uint dof, float alpha)
{
    const float2 m = massProducts[dof];
    acceleration[dof] += alpha * directionHistory[dof].z;
    massProducts[dof] = float2(m.x + alpha * m.y, m.y);
}

void applyContactStep(uint world, uint index, uint nv, uint rowCount, float alpha)
{
    if (index < nv)
        applyDofStep(world * nv + index, alpha);
    if (index < rowCount)
        updateConstraintRows<false>(world, world * settings[0].z + index, alpha);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cg_apply_step(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    const CgWorld state = worlds[id.y];
    if (state.progress.y == Running)
        applyContactStep(id.y, id.x, settings[1].y, state.progress.z, state.search.x);
}

void searchAndApply<let Compact : bool, let Island : bool>(
    uint world, uint lane, CgDofCursor first, CgRegion region, inout CgWorld state)
{
    searchContactRay<Island>(world, lane, region, state);
    // End the search's shared constraint reads before advancing the same rows.
    syncConstraintRayStorage();
    const uint nv = settings[1].y;
    const uint rowCount = state.progress.z;
    if (Compact || Island)
    {
        for (CgDofCursor dof = first; dof.index < region.dofs; advanceCgDof<Compact>(lane, region.width, dof))
            applyDofStep(world * nv + mappedDof<Island>(region, dof.index), state.search.x);
        for (uint row = lane; row < rowCount; row += region.width)
            updateConstraintRows<false>(world, world * settings[0].z + mappedRow<Island>(region, row), state.search.x);
    }
    else
    {
        for (uint index = lane; index < max(nv, rowCount); index += CgWidth)
            applyContactStep(world, index, nv, rowCount, state.search.x);
    }
}

void searchApplyContactStep<let IncludeMass : bool>(uint world, uint lane)
{
    CgWorld state = worlds[world];
    if (broadcastCg(state.progress.y, lane) != Running)
        return;
    if (IncludeMass)
        state.gauss = computeMassRay<false, false>(world, lane, firstCgDof(lane), worldRegion());
    searchAndApply<false, false>(world, lane, firstCgDof(lane), worldRegion(), state);
    if (lane == 0)
        worlds[world] = state;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cg_line_search_apply_step(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    searchApplyContactStep<false>(solverDispatchId(group).y, lane);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cg_search_apply_step(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    searchApplyContactStep<true>(solverDispatchId(group).y, lane);
}

void preconditionLocalGradient<let Compact : bool>(uint world, uint nv, uint lane)
{
    const uint4 layout = cgOptions[3]; // Small block count, topology word offset, factor stride.
    const uint massBase = world * cgOptions[0].z;
    for (uint block = lane; block < layout.x; block += CgWidth)
    {
        const uint offset = layout.y + 4 * block;
        const uint first = massTopology[offset];
        const uint count = massTopology[offset + 1];
        const uint factor = massTopology[offset + 2];
        if (factor == CompactMassBlock)
        {
            for (uint i = first; i < first + count; ++i)
            {
                if (!Compact || localDofIsActive(i))
                {
                    const uint diagonal = massTopology[nv + 2 + 2 * massTopology[i]];
                    localPreconditioned[i] = localGradient[i] * (1.0 / massMatrix[massBase + diagonal]);
                }
            }
        }
        else if (!Compact || localDofIsActive(first))
        {
            float values[SmallMassWidth];
            for (uint i = 0; i < count; ++i)
                values[i] = localGradient[first + i];
            solveSmallDenseMass(count, world * layout.z + factor, smallMassFactors, values);
            for (uint i = 0; i < count; ++i)
                localPreconditioned[first + i] = values[i];
        }
    }
}

void preconditionIslandGradient<let Local : bool>(uint world, uint lane, CgRegion region)
{
    const uint4 layout = cgOptions[3];
    const uint factorBase = world * layout.z;
    const uint blockCount = region.dofs / SceneBlockDofs;
    const uint packedDofBase = Local ? 0u : islandPackedDofBase(world, region);
    for (uint block = lane; block < blockCount; block += region.width)
    {
        const uint original = islandWork[region.blocks + block];
        const uint factor = massTopology[layout.y + 4u * original + 2u];
        const uint first = SceneBlockDofs * block;
        float values[SmallMassWidth];
        for (uint i = 0; i < SceneBlockDofs; ++i)
            values[i] = Local ? localGradient[first + i] :
                               asfloat(islandWork[islandDofScratch(packedDofBase + first + i) + 2u]);
        solveSmallDenseMass(SceneBlockDofs, factorBase + factor, smallMassFactors, values);
        for (uint i = 0; i < SceneBlockDofs; ++i)
        {
            if (Local)
                localPreconditioned[first + i] = values[i];
            else
                islandWork[islandDofScratch(packedDofBase + first + i) + 3u] = asuint(values[i]);
        }
    }
}

void solveCooperativeWork<let Compact : bool, let Island : bool, let Local : bool>(
    uint world, uint lane, CgRegion region, inout CgWorld state)
{
    const uint nv = settings[1].y;
    const uint base = world * nv;
    const uint rowBase = world * settings[0].z;
    const uint packedDofBase = Local ? 0u : islandPackedDofBase(world, region);
    const uint cursorBase = Local ? 0u : islandCursorBase(packedDofBase);
    uint active = 0u;
    for (uint i = lane; i < region.dofs; i += region.width)
    {
        if (Compact && directionHistory[base + i].w != 0.0)
            active |= 1u << (i / CgWidth);
        if (Local)
            localTransposeCursor[i].store(0u);
        else
            remainingIslands[cursorBase + i].store(0u);
    }
    if (Compact)
        localActiveDofs[lane] = active;
    const CgDofCursor first = Compact ? firstCompactCgDof(lane, active) : firstCgDof(lane);
    syncCgScratch<Local>();
    for (uint i = lane; i < state.progress.z; i += region.width)
        distributeTransposeEntries<false, Local, Island>(world, mappedRow<Island>(region, i), region);
    syncCgScratch<Local>();
    prefixTranspose<Local, Island>(world, region, lane);
    syncCgScratch<Local>();
    for (uint i = lane; i < state.progress.z; i += region.width)
    {
        const uint row = mappedRow<Island>(region, i);
        distributeTransposeEntries<true, Local, Island>(world, row, region);
        updateConstraintRows<true>(world, rowBase + row, 0.0);
    }
    for (CgDofCursor dof = first; dof.index < region.dofs; advanceCgDof<Compact>(lane, region.width, dof))
    {
        const uint i = mappedDof<Island>(region, dof.index);
        const float ma = Island ? multiplySceneMass<false>(world, i) : multiplyMass<false>(world, i);
        massProducts[base + i] = float2(ma, 0.0);
    }
    syncConstraintRayStorage();

    const uint iterationLimit = broadcastCg(cgOptions[0].x, lane);
    for (uint iteration = 0; iteration <= iterationLimit; ++iteration)
    {
        for (CgDofCursor dof = first; dof.index < region.dofs; advanceCgDof<Compact>(lane, region.width, dof))
        {
            const float value = projectGradient<Local, Island>(world, dof.index, region, iteration == 0);
            if (Local)
                localGradient[dof.index] = value;
            else
                islandWork[islandDofScratch(packedDofBase + dof.index) + 2u] = asuint(value);
        }
        syncCgScratch<Local>();
        if (Island)
            preconditionIslandGradient<Local>(world, lane, region);
        else
            preconditionLocalGradient<Compact>(world, nv, lane);
        syncCgScratch<Local>();

        const bool keepSolving = selectCgDirection<Local, Compact, Island>(world, lane, first, region, state);
        if (broadcastCg(keepSolving ? 1u : 0u, lane) == 0u)
            break;
        syncConstraintRayStorage();
        state.gauss = computeMassRay<Compact, Island>(world, lane, first, region);
        searchAndApply<Compact, Island>(world, lane, first, region, state);
        syncConstraintRayStorage();
    }
}

void solveLocalBlocks<let Compact : bool>(uint3 group, uint lane)
{
    const uint world = solverDispatchId(group).y;
    CgWorld state = beginContactCg<true>(world, lane);
    if (broadcastCg(state.progress.y, lane) == Running)
        solveCooperativeWork<Compact, false, true>(world, lane, worldRegion(), state);
    if (lane == 0)
        worlds[world] = state;
}

CgRegion sceneIslandRegion(uint scheduled, uint blocks, uint width, out uint world, out uint rowCount)
{
    world = scheduled / blocks;
    const uint base = islandWorldBase(world, blocks);
    const uint job = base + IslandWords * (scheduled % blocks);
    rowCount = islandWork[job + 1u];
    return {SceneBlockDofs * islandWork[job + 3u], islandWork[job + 2u],
            base + IslandWords * blocks, islandWork[job], islandWork[job + 4u], width};
}

CgWorld sceneIslandState(uint rowCount, float trace)
{
    return {uint4(0u, Running, rowCount, 0u), float4(0.0, 0.0, 0.0, 1.0 / max(CgMinValue, trace)), float2(0.0)};
}

void solveSceneIsland<let LargeScene : bool>(uint3 group, uint lane)
{
    const uint blocks = cgOptions[3].x;
    const uint worldCount = settings[1].z;
    const uint workIndex = linearWorkIndex<1>(group);
    const uint queueIndex = worldCount * blocks - 1u - workIndex;
    const uint work = lane == 0u && workIndex < remainingIslands[worldCount + 1u].load() ?
        islandWork[islandWorldBase(worldCount, blocks) + queueIndex] : 0xffffffffu;
    const uint scheduled = broadcastCg(work, lane);
    if (scheduled == 0xffffffffu)
        return;
    uint world, rowCount;
    const uint width = LargeScene ? LargeCgWidth : CgWidth;
    const CgRegion region = sceneIslandRegion(scheduled, blocks, width, world, rowCount);
    const uint massBase = world * cgOptions[0].z;
    const uint nv = settings[1].y;
    if (LargeScene && broadcastCg(cgOptions[3].w, lane) != 0u)
    {
        const uint blockList = region.blockMap + blocks;
        const uint rowList = blockList + blocks;
        const uint scratch = islandDofScratch(worldCount * nv) + world * (blocks + settings[0].z);
        const uint memberCount = region.dofs / SceneBlockDofs;
        sortIslandCooperatively(region.blocks, memberCount, scratch + region.blocks - blockList, lane, width);
        sortIslandCooperatively(region.rows, rowCount, scratch + blocks + region.rows - rowList, lane, width);
        for (uint i = lane; i < memberCount; i += width)
            islandWork[region.blockMap + islandWork[region.blocks + i]] = region.blocks + i;
        syncConstraintRayStorage();
    }
    float trace = 0.0;
    for (uint i = lane; i < region.dofs; i += region.width)
    {
        const uint dof = mappedDof<true>(region, i);
        const uint axis = dof % SceneBlockDofs;
        const uint block = dof / SceneBlockDofs;
        trace += massMatrix[massBase + block * sceneMassRow(SceneBlockDofs) + sceneMassRow(axis) + axis];
    }
    trace = reduceCg(float4(trace, 0.0, 0.0, 0.0), lane, region.width).x;
    CgWorld state = sceneIslandState(rowCount, trace);
    if (LargeScene && broadcastCg(region.dofs > LocalCgDofLimit ? 1u : 0u, lane) != 0u)
        solveCooperativeWork<false, true, false>(world, lane, region, state);
    else
        solveCooperativeWork<false, true, true>(world, lane, region, state);
    if (lane == 0u)
        remainingIslands[world].add(0xffffffffu);
}

[shader("compute")]
[numthreads(CgWidth, 1, 1)]
void cg_solve_scene_islands(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    solveSceneIsland<false>(group, lane);
}

[shader("compute")]
[numthreads(LargeCgWidth, 1, 1)]
void cg_solve_large_scene_islands(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    solveSceneIsland<true>(group, lane);
}

float multiplyPackedIslandMass<let Dofs : uint>(uint world, uint dof, uint localBlock, float values[Dofs])
{
    const uint nv = settings[1].y;
    const uint massBase = world * cgOptions[0].z;
    float result = 0.0;
    for (uint i = massTopology[dof]; i < massTopology[dof + 1u]; ++i)
    {
        const uint index = nv + 1u + 2u * i;
        const uint column = localBlock + massTopology[index] % SceneBlockDofs;
        result += massMatrix[massBase + massTopology[index + 1u]] * values[column];
    }
    return result;
}

uint packedIslandDof<let Blocks : uint>(uint dof, uint firstDofs[Blocks])
{
    const uint first = dof - firstDofs[0];
    if (Blocks == 1u)
        return first;
    return first < SceneBlockDofs ? first : SceneBlockDofs + dof - firstDofs[1];
}

void solvePackedSceneIsland<let Blocks : uint>(uint world, uint rowCount, CgRegion region)
{
    static const uint Dofs = Blocks * SceneBlockDofs;
    const uint nv = settings[1].y;
    const uint dofBase = world * nv;
    const uint massBase = world * cgOptions[0].z;
    const uint4 limits = settings[0];
    const uint rowBase = world * limits.z;
    const uint columnBase = world * limits.w;
    const uint4 layout = cgOptions[3];
    const uint factorBase = world * layout.z;

    // Each packed block is a contiguous free body. Resolve its storage once
    // so constraint columns can use local offsets throughout the CG solve.
    uint firstDofs[Blocks];
    uint factors[Blocks];
    [ForceUnroll]
    for (uint block = 0u; block < Blocks; ++block)
    {
        const uint original = islandWork[region.blocks + block];
        firstDofs[block] = SceneBlockDofs * original;
        factors[block] = factorBase + massTopology[layout.y + 4u * original + 2u];
    }

    // All rows and DOFs belong to this invocation for the entire solve.
    float current[Dofs];
    float smooth[Dofs];
    float inertiaProduct[Dofs];
    float direction[Dofs];
    float2 gradientHistory[Dofs];
    [ForceUnroll]
    for (uint i = 0; i < Dofs; ++i)
    {
        const uint dof = firstDofs[i / SceneBlockDofs] + i % SceneBlockDofs;
        current[i] = acceleration[dofBase + dof];
        smooth[i] = smoothForce[dofBase + dof];
        direction[i] = 0.0;
        gradientHistory[i] = float2(0.0);
    }
    float trace = 0.0;
    for (uint i = 0; i < Dofs; ++i)
    {
        const uint segment = i - i % SceneBlockDofs;
        const uint dof = firstDofs[i / SceneBlockDofs] + i % SceneBlockDofs;
        inertiaProduct[i] = multiplyPackedIslandMass<Dofs>(world, dof, segment, current);
        trace += massMatrix[massBase + massTopology[nv + 2u + 2u * massTopology[dof]]];
    }
    for (uint r = 0; r < rowCount; ++r)
        updateConstraintRows<true>(world, rowBase + mappedRow<true>(region, r), 0.0);
    CgWorld state = sceneIslandState(rowCount, trace);

    const uint iterationLimit = cgOptions[0].x;
    for (uint iteration = 0; iteration <= iterationLimit; ++iteration)
    {
        precise float force[Dofs];
        [ForceUnroll]
        for (uint i = 0; i < Dofs; ++i)
            force[i] = 0.0;
        for (uint r = 0; r < rowCount; ++r)
        {
            const uint rowIndex = rowBase + mappedRow<true>(region, r);
            const uint2 range = rows[rowIndex].layout.xy;
            const float rowForce = constraintState[rowIndex].force;
            for (uint k = 0; k < range.y; ++k)
            {
                const ConstraintColumn column = columns[columnBase + range.x + k];
                const uint local = packedIslandDof<Blocks>(column.dof, firstDofs);
                force[local] += column.value * rowForce;
            }
        }

        float4 sums = float4(0.0);
        [ForceUnroll]
        for (uint block = 0; block < Blocks; ++block)
        {
            const uint first = SceneBlockDofs * block;
            float values[SmallMassWidth];
            [ForceUnroll]
            for (uint i = 0; i < SceneBlockDofs; ++i)
            {
                const uint index = first + i;
                const float g = inertiaProduct[index] - smooth[index] - force[index];
                force[index] = g;
                values[i] = g;
            }
            solveSmallDenseMass(SceneBlockDofs, factors[block], smallMassFactors, values);
            [ForceUnroll]
            for (uint i = 0; i < SceneBlockDofs; ++i)
            {
                const uint index = first + i;
                const float g = force[index];
                const float z = values[i];
                const float2 previous = gradientHistory[index];
                sums += float4(g * (z - previous.y), previous.x * previous.y, g * g, g * z);
                gradientHistory[index] = float2(g, z);
            }
        }
        if (cgStopStatus(world, state, sums) != Running)
            break;
        const float beta = cgDirectionBeta(state, sums);
        float norm = 0.0;
        [ForceUnroll]
        for (uint i = 0; i < Dofs; ++i)
        {
            const float d = -gradientHistory[i].y + beta * direction[i];
            direction[i] = d;
            norm += d * d;
        }
        state.search.z = norm;
        float rayMass[Dofs];
        state.gauss = float2(0.0);
        for (uint i = 0; i < Dofs; ++i)
        {
            const uint dof = firstDofs[i / SceneBlockDofs] + i % SceneBlockDofs;
            const float mv = multiplyPackedIslandMass<Dofs>(world, dof, i - i % SceneBlockDofs, direction);
            rayMass[i] = mv;
            state.gauss += direction[i] * float2(inertiaProduct[i] - smooth[i], mv);
        }
        for (uint r = 0; r < rowCount; ++r)
        {
            const uint rowIndex = rowBase + mappedRow<true>(region, r);
            const uint2 range = rows[rowIndex].layout.xy;
            float ray = 0.0;
            for (uint k = 0; k < range.y; ++k)
            {
                const ConstraintColumn column = columns[columnBase + range.x + k];
                ray += column.value * direction[packedIslandDof<Blocks>(column.dof, firstDofs)];
            }
            constraintState[rowIndex].ray = ray;
        }
        searchProjectedRay<true, true>(world, 0u, region, state);
        const float alpha = state.search.x;
        [ForceUnroll]
        for (uint i = 0; i < Dofs; ++i)
        {
            current[i] += alpha * direction[i];
            inertiaProduct[i] += alpha * rayMass[i];
        }
        for (uint r = 0; r < rowCount; ++r)
            updateConstraintRows<false>(world, rowBase + mappedRow<true>(region, r), alpha);
    }
    [ForceUnroll]
    for (uint i = 0; i < Dofs; ++i)
        acceleration[dofBase + firstDofs[i / SceneBlockDofs] + i % SceneBlockDofs] = current[i];
}

[shader("compute")]
[numthreads(PackedIslandWidth, 1, 1)]
void cg_solve_packed_scene_islands(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint blocks = cgOptions[3].x;
    const uint worldCount = settings[1].z;
    const uint jobs = remainingIslands[worldCount].load();
    const uint groups = packedIslandGroups(jobs);
    const uint index = linearWorkIndex<1>(group);
    if (index >= groups)
        return;
    // Spread modest batches across more compute units before filling every lane.
    const uint perGroup = jobs / groups;
    const uint extra = jobs % groups;
    if (lane >= perGroup + uint(index < extra))
        return;
    const uint workIndex = index * perGroup + min(index, extra) + lane;
    const uint scheduled = islandWork[islandWorldBase(worldCount, blocks) + workIndex];
    uint world, rowCount;
    const CgRegion region = sceneIslandRegion(scheduled, blocks, 1u, world, rowCount);
    if (region.dofs == SceneBlockDofs)
        solvePackedSceneIsland<1>(world, rowCount, region);
    else
        solvePackedSceneIsland<2>(world, rowCount, region);
    remainingIslands[world].add(0xffffffffu);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cg_solve_local_blocks(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    solveLocalBlocks<false>(group, lane);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cg_solve_local_scene_blocks(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    solveLocalBlocks<true>(group, lane);
}

#include "contact_super_cg.slang"
#include "scene_motion.slang"
#include "integrate_position.slang"

[[vk::binding(50, 0)]] StructuredBuffer<ModelDimensions> fuseDimensions;
[[vk::binding(51, 0)]] StructuredBuffer<DofModel> fuseDofs;
[[vk::binding(52, 0)]] StructuredBuffer<SceneBodyActivity> fuseBodyActivity;
[[vk::binding(53, 0)]] StructuredBuffer<float> fuseTimestep;
[[vk::binding(54, 0)]] RWStructuredBuffer<float> fuseQvel;
[[vk::binding(55, 0)]] RWStructuredBuffer<float> fuseQpos;
[[vk::binding(56, 0)]] StructuredBuffer<JointModel> fuseJoints;
[[vk::binding(57, 0)]] RWStructuredBuffer<float> fuseWarmstart;
[[vk::binding(58, 0)]] StructuredBuffer<SceneRigidMotion> fuseSceneMotion;

void runSeedSolveAndAdvanceLocalScene<let SceneDynamics : bool>(uint3 group, uint lane)
{
    const uint world = solverDispatchId(group).y;
    if (broadcastCg(fixedDispatchWorldEnabled(world) ? 1u : 0u, lane) == 0u)
        return;

    const uint4 limits = settings[0];
    const uint4 cfg = settings[1];
    const uint rCount = rowCounts[2u * world].load();
    const uint cCount = rowCounts[2u * world + 1u].load();
    if (rCount <= limits.z && cCount <= limits.w)
    {
        const bool warm = (cfg.w & DisableWarmstart) == 0u && rCount != 0u;
        for (uint i = lane; i < cfg.y; i += 64u)
        {
            const uint idx = world * cfg.y + i;
            acceleration[idx] = warm ? fuseWarmstart[idx] : islandSmoothAcceleration[idx];
            if (rCount != 0u)
            {
                const uint body = world * cfg.x + fuseDofs[i].indices.x;
                directionHistory[idx].w = fuseBodyActivity[body].group == NoIndex ? 1.0 : 0.0;
            }
        }
    }
    syncConstraintRayStorage();

    CgWorld state = beginContactCg<true>(world, lane);
    if (broadcastCg(state.progress.y, lane) == Running)
        solveCooperativeWork<true, false, true>(world, lane, worldRegion(), state);
    syncConstraintRayStorage();

    if (lane == 0u && contactStepStatus[world] == 0u)
    {
        const uint2 lim = contactStepLimits(settings);
        contactStepStatus[world] = contactStepFailure(
            candidateCount[world] > lim.x, contactCounts[world] > lim.y,
            state.progress.y == CapacityExceeded,
            state.progress.y == InvalidFactor || state.progress.y == Running,
            narrowphaseStatus[world]);
    }
    syncConstraintRayStorage();
    if (broadcastCg(contactStepStatus[world], lane) != 0u)
        return;

    const ModelDimensions dim = fuseDimensions[0];
    const float dt = fuseTimestep[world];
    if (SceneDynamics)
    {
        for (uint j = lane; j < dim.state.w; j += 64u)
        {
            const JointModel joint = fuseJoints[j];
            const uint body = joint.indices.w;
            const uint vel = world * dim.state.y + joint.indices.z;
            if (fuseBodyActivity[world * dim.state.z + body].group != NoIndex)
            {
                for (uint d = 0u; d < 6u; ++d)
                    fuseWarmstart[vel + d] = 0.0;
                continue;
            }
            const uint pos = world * dim.state.x + joint.indices.y;
            const SceneRigidMotion motion = fuseSceneMotion[body];
            const float3 center = islandBodies[body].inertialPosition.xyz;
            const float4 rotation = float4(fuseQpos[pos + 3u], fuseQpos[pos + 4u], fuseQpos[pos + 5u], fuseQpos[pos + 6u]);
            const float3 offset = rotateVector(center, rotation);
            const float3 before = float3(fuseQvel[vel + 3u], fuseQvel[vel + 4u], fuseQvel[vel + 5u]);
            const float3 linearAccel = float3(acceleration[vel], acceleration[vel + 1u], acceleration[vel + 2u]);
            const float3 spinAccel = float3(acceleration[vel + 3u], acceleration[vel + 4u], acceleration[vel + 5u]);
            const float3 originVelocity = float3(fuseQvel[vel], fuseQvel[vel + 1u], fuseQvel[vel + 2u]) + dt * linearAccel;
            const float3 integratedSpin = before + dt * spinAccel;
            const float3 integratedCenter = originVelocity + cross(rotateVector(integratedSpin, rotation), offset) +
                dt * centerTransport(rotateVector(before, rotation), offset);
            const uint frozenAxes = islandBodies[body].subtree.w;
            const float3 centerVelocity = clampSceneSpeed(projectSceneAxes(integratedCenter, frozenAxes), motion.velocityLimit.x);
            const float3 spin = clampSceneSpeed(projectSceneSpin(integratedSpin, rotation, frozenAxes >> 3u),
                                                motion.velocityLimit.y);
            const float4 next = integrateQuat(rotation, spin, dt);
            const float3 nextOffset = rotateVector(center, next);
            const float3 nextVelocity = centerVelocity - cross(rotateVector(spin, next), nextOffset);
            for (uint axis = 0u; axis < 3u; ++axis)
            {
                fuseQpos[pos + axis] += dt * centerVelocity[axis] + offset[axis] - nextOffset[axis];
                fuseQvel[vel + axis] = nextVelocity[axis];
                fuseQvel[vel + 3u + axis] = spin[axis];
                fuseWarmstart[vel + axis] = linearAccel[axis];
                fuseWarmstart[vel + 3u + axis] = spinAccel[axis];
            }
            for (uint q = 0u; q < 4u; ++q)
                fuseQpos[pos + 3u + q] = next[q];
        }
    }
    else
    {
        for (uint dof = lane; dof < dim.state.y; dof += 64u)
        {
            const uint idx = world * dim.state.y + dof;
            if (fuseBodyActivity[world * dim.state.z + fuseDofs[dof].indices.x].group != NoIndex)
            {
                fuseWarmstart[idx] = 0.0;
            }
            else
            {
                fuseQvel[idx] += acceleration[idx] * dt;
                fuseWarmstart[idx] = acceleration[idx];
            }
        }
        syncConstraintRayStorage();

        for (uint j = lane; j < dim.state.w; j += 64u)
        {
            const JointModel joint = fuseJoints[j];
            if (fuseBodyActivity[world * dim.state.z + joint.indices.w].group == NoIndex)
            {
                const uint pos = world * dim.state.x + joint.indices.y;
                const uint vel = world * dim.state.y + joint.indices.z;
                const uint type = joint.indices.x;
                float3 linear = float3(0.0);
                float3 angular = float3(0.0);
                if (type == JointFree)
                {
                    linear = float3(fuseQvel[vel], fuseQvel[vel + 1u], fuseQvel[vel + 2u]);
                    angular = float3(fuseQvel[vel + 3u], fuseQvel[vel + 4u], fuseQvel[vel + 5u]);
                }
                else if (type == JointBall)
                {
                    angular = float3(fuseQvel[vel], fuseQvel[vel + 1u], fuseQvel[vel + 2u]);
                }
                else
                {
                    linear.x = fuseQvel[vel];
                }
                integrateJointPosition(type, pos, linear, angular, dt, fuseQpos, fuseQpos);
            }
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cg_seed_solve_and_advance_local_scene(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    runSeedSolveAndAdvanceLocalScene<false>(group, lane);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cg_seed_solve_and_advance_damped_local_scene(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    runSeedSolveAndAdvanceLocalScene<true>(group, lane);
}



