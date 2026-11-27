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
// Per-solve Cholesky factors of each scene body's 6x6 Hessian block (same layout as the mass factors).
[[vk::binding(19, 0)]] RWStructuredBuffer<float> hessianFactors;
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
// Workgroup scratch fits a whole small world or a 170-body cooperative contact island in SRAM.
static const uint LocalCgDofLimit = 1024;
// Multi-workgroup super-CG is reserved for giant single-island worlds (> 16,384 free bodies).
static const uint SuperIslandMaxLocalBlocks = 16384;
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
static const uint LocalIslandBlocks = 85; // Planner shared storage fits worlds with <= 85 blocks.
static const uint PackedIslandWidth = 32;
static const uint PackedIslandParallelGroups = 32;
static const uint PackedIslandDofs = SceneBlockDofs;
static const uint PackedIslandRows = 16;
static const uint IslandSortTile = 256;
static const uint MaxLocalOwnerRows = 512;

groupshared uint localIslandPlan[IslandPlanWords * LocalIslandBlocks];
groupshared Atomic<uint> localIslandCounters[3 * LocalIslandBlocks];
groupshared uint islandSortTile[IslandSortTile];
groupshared uint localOwnerRows[MaxLocalOwnerRows];
groupshared Atomic<uint> localOwnerCount;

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

groupshared CgRegion sharedCgRegion;

CgRegion uniformCgRegion(CgRegion region, uint lane)
{
    __target_switch
    {
    case wgsl:
        if (lane == 0u)
            sharedCgRegion = region;
        return workgroupUniformLoad(sharedCgRegion);
    default: return region;
    }
}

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
    return blocks == 1u && rowsInIsland <= PackedIslandRows;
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

uint activeRowCount(CgWorld state, uint ownerCount)
{
    return ownerCount <= MaxLocalOwnerRows ? ownerCount : state.progress.z;
}

uint activeRowIndex<let Island : bool>(CgRegion region, uint ownerCount, uint slot)
{
    return ownerCount <= MaxLocalOwnerRows ? localOwnerRows[slot] : mappedRow<Island>(region, slot);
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

// Number of leading iterations that refresh each body's 6x6 Hessian block as active contacts and
// Coulomb friction bounds settle; subsequent iterations keep the preconditioner fixed for CG.
static const uint HessianRefreshIterations = 3u;

uint cgStopStatus(uint world, CgWorld state, float4 sums)
{
    const float scale = state.search.w;
    const float tolerance = asfloat(settings[2 + world].z);
    // Coulomb friction bounds follow normal forces across the leading Hessian refresh iterations.
    // Once those refresh iterations complete, an exact zero step leaves accelerations, normal
    // forces and friction bounds invariant, and sub-tenth-tolerance steps have already converged.
    const bool coulomb = (settings[1].w & CoulombFriction) != 0u;
    const bool stalled = !coulomb ? (state.search.x == 0.0 || (state.search.y > 0.0 && scale * state.search.y < tolerance))
                                  : (state.progress.x >= HessianRefreshIterations &&
                                     (state.search.x == 0.0 ||
                                      (state.search.y > 0.0 && scale * state.search.y < 0.1 * tolerance)));
    const bool done = (state.progress.x > 0u && stalled) || scale * sqrt(sums.z) < tolerance;
    return done ? Converged : state.progress.x >= cgOptions[0].x ? IterationLimit : Running;
}

float cgDirectionBeta(CgWorld state, float4 sums)
{
    return state.progress.x < HessianRefreshIterations ? 0.0 : max(0.0, sums.x / max(CgMinValue, sums.y));
}

uint cgCollectiveStatus<let Serial : bool>(uint status, uint lane)
{
    __target_switch
    {
    case wgsl:
        // WGSL must see a uniform decision before entering a reduction with workgroup barriers.
        return Serial ? status : broadcastCg(status, lane);
    default: return status;
    }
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
    const uint status = cgCollectiveStatus<false>(cgStopStatus(world, state, sums), lane);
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

static const uint PreloadRowSkipped = 0u;
static const uint PreloadRowScalar = 1u;
static const uint PreloadRowFriction = 2u;
static const uint PreloadRowCone = 3u;
static const uint PreloadRowCoulomb = 4u;

struct PreloadedRowRay
{
    uint mode;
    uint tangentCount;
    float start;
    float direction;
    float diagonal;
    float frictionLoss;
    float mu;
    float dm;
    float n0;
    float t0;
    uint previous;
    float previousGap;
    float oldCost;
    float3 quadratic;
    float2 tangentStart;
    float tangentZz;
    float uu[5];
    float vv[5];
    // Coulomb contacts: per friction row diagonal and force bound, fixed for the line search.
    float dd[5];
    float bb[5];
};

// Isotropic Huber cost of a sliding-friction pair: quadratic while the friction force
// D * |r| stays inside the bound, linear (constant force magnitude) beyond it.
float coulombPairCost(float2 residual, float diagonal, float bound)
{
    if (bound <= 0.0)
        return 0.0;
    const float magnitude = length(residual);
    if (diagonal * magnitude <= bound)
        return 0.5 * diagonal * magnitude * magnitude;
    return bound * magnitude - 0.5 * bound * bound / diagonal;
}

// Cost, slope and curvature of a Coulomb friction pair at residual r moving along v.
float3 coulombPairRay(float2 r, float2 v, float diagonal, float bound)
{
    if (bound <= 0.0)
        return float3(0.0);
    const float magnitude = length(r);
    if (diagonal * magnitude <= bound)
        return float3(0.5 * diagonal * magnitude * magnitude, diagonal * dot(r, v), diagonal * dot(v, v));
    const float along = dot(r, v) / magnitude;
    return float3(bound * magnitude - 0.5 * bound * bound / diagonal, bound * along,
                  bound * max(0.0, dot(v, v) - along * along) / magnitude);
}

PreloadedRowRay preloadRowRay(uint index, uint contactBase, bool elliptic, float inverseFrictionRatio)
{
    PreloadedRowRay p = {};
    const ConstraintRow row = rows[index];
    const uint kind = row.kind;
    const bool contactBlock = elliptic && kind == ContactRow;
    const bool coulomb = (settings[1].w & CoulombFriction) != 0u;
    // A contact's normal row evaluates all of its rows. Skip the others before
    // loading their solve state and contact records.
    if (kind == EqualityRow || kind == ContactFrictionRow || (contactBlock && row.layout.w != 0u))
        return p;
    const ConstraintSolveState state0 = constraintState[index];
    p.start = state0.residual;
    p.direction = state0.ray;
    p.diagonal = row.diagonal;
    if (isFrictionConstraint(kind))
    {
        p.mode = PreloadRowFriction;
        p.frictionLoss = row.frictionLoss;
        p.oldCost = evaluateFriction(p.start, p.diagonal, p.frictionLoss).cost;
        return p;
    }
    const uint count = contactBlock ? contacts[contactBase + row.layout.z].geometry.z : 1u;
    if (contactBlock && coulomb && count > 1u)
    {
        p.mode = PreloadRowCoulomb;
        p.tangentCount = count - 1u;
        const float before = min(p.start, 0.0);
        p.oldCost = 0.5 * p.diagonal * before * before;
        for (uint j = 1u; j < count; ++j)
        {
            const ConstraintSolveState stateJ = constraintState[index + j];
            p.uu[j - 1u] = stateJ.residual;
            p.vv[j - 1u] = stateJ.ray;
            p.dd[j - 1u] = rows[index + j].diagonal;
            p.bb[j - 1u] = stateJ.bound;
        }
        p.oldCost += coulombPairCost(float2(p.uu[0], p.tangentCount > 1u ? p.uu[1] : 0.0), p.dd[0], p.bb[0]);
        for (uint j = 2u; j < p.tangentCount; ++j)
            p.oldCost += evaluateFriction(p.uu[j], p.dd[j], p.bb[j]).cost;
        return p;
    }
    if (contactBlock && count > 1u)
    {
        const Contact contact = contacts[contactBase + row.layout.z];
        {
            p.mode = PreloadRowCone;
            p.tangentCount = contact.geometry.z - 1u;
            p.mu = contact.friction.x * inverseFrictionRatio;
            p.quadratic = p.diagonal * float3(0.5 * p.start * p.start, p.start * p.direction, p.direction * p.direction);
            p.tangentStart = float2(0.0);
            p.tangentZz = 0.0;
            for (uint j = 1u; j < contact.geometry.z; ++j)
            {
                const ConstraintSolveState stateJ = constraintState[index + j];
                const float u = stateJ.residual;
                const float v = stateJ.ray;
                const float d = rows[index + j].diagonal;
                const float muj = contactFriction(contact, j - 1u);
                p.quadratic += d * float3(0.5 * u * u, u * v, v * v);
                const float uu = muj * u;
                const float vv = muj * v;
                p.uu[j - 1u] = uu;
                p.vv[j - 1u] = vv;
                p.tangentStart += float2(uu * uu, uu * vv);
                p.tangentZz += vv * vv;
            }
            p.dm = p.diagonal / max(CgMinValue, p.mu * p.mu * (1.0 + p.mu * p.mu));
            p.n0 = p.mu * p.start;
            p.t0 = sqrt(p.tangentStart.x);
            p.previous = coneRegion(p.n0, p.t0, p.mu);
            p.previousGap = p.n0 - p.mu * p.t0;
            p.oldCost = p.previous == ConeQuadratic ? p.quadratic.x :
                        p.previous == ConeMiddle ? 0.5 * p.dm * p.previousGap * p.previousGap : 0.0;
            return p;
        }
    }
    p.mode = PreloadRowScalar;
    const float before = min(p.start, 0.0);
    p.oldCost = 0.5 * p.diagonal * before * before;
    return p;
}

float4 evalPreloadedRowRay(PreloadedRowRay p, float alpha)
{
    if (p.mode == PreloadRowSkipped)
        return float4(0.0);
    const float delta = alpha * p.direction;
    const float end = p.start + delta;
    if (p.mode == PreloadRowFriction)
    {
        const float radius = p.frictionLoss / p.diagonal;
        const ConstraintEvaluation after = evaluateFriction(end, p.diagonal, p.frictionLoss);
        return float4(frictionRayCostChange(p.start, delta, p.frictionLoss, radius, p.diagonal),
                      -after.force * p.direction,
                      after.state == QuadraticConstraint ? p.diagonal * p.direction * p.direction : 0.0, p.oldCost);
    }
    if (p.mode == PreloadRowCoulomb)
    {
        // Unilateral normal row plus bounded friction rows with fixed bounds.
        const float before = min(p.start, 0.0);
        const float after = min(end, 0.0);
        const float displacement = p.start < 0.0 && end < 0.0 ? delta : after - before;
        float3 value = float3(0.5 * p.diagonal * displacement * (after + before), p.diagonal * after * p.direction,
                              end < 0.0 ? p.diagonal * p.direction * p.direction : 0.0);
        const float2 pairStart = float2(p.uu[0], p.tangentCount > 1u ? p.uu[1] : 0.0);
        const float2 pairRay = float2(p.vv[0], p.tangentCount > 1u ? p.vv[1] : 0.0);
        const float3 pair = coulombPairRay(pairStart + alpha * pairRay, pairRay, p.dd[0], p.bb[0]);
        value += float3(pair.x - coulombPairCost(pairStart, p.dd[0], p.bb[0]), pair.yz);
        for (uint j = 2u; j < p.tangentCount; ++j)
        {
            const float rayDelta = alpha * p.vv[j];
            const ConstraintEvaluation spin = evaluateFriction(p.uu[j] + rayDelta, p.dd[j], p.bb[j]);
            value += float3(frictionRayCostChange(p.uu[j], rayDelta, p.bb[j], p.bb[j] / p.dd[j], p.dd[j]),
                            -spin.force * p.vv[j],
                            spin.state == QuadraticConstraint ? p.dd[j] * p.vv[j] * p.vv[j] : 0.0);
        }
        return float4(value, p.oldCost);
    }
    if (p.mode == PreloadRowCone)
    {
        float2 tangentXY = float2(0.0);
        for (uint j = 0u; j < p.tangentCount; ++j)
        {
            const float tv = p.uu[j] + alpha * p.vv[j];
            tangentXY += float2(tv * tv, tv * p.vv[j]);
        }
        const float3 tangent = float3(tangentXY, p.tangentZz);
        const float n = p.mu * end;
        const float t = sqrt(tangent.x);
        const uint next = coneRegion(n, t, p.mu);
        const float quadraticDelta = alpha * (p.quadratic.y + 0.5 * alpha * p.quadratic.z);
        if (next == ConeSatisfied)
            return float4(-p.oldCost, 0.0, 0.0, p.oldCost);
        if (next == ConeQuadratic)
        {
            float change = quadraticDelta;
            if (p.previous == ConeMiddle)
            {
                const float boundary = p.mu * p.n0 + p.t0;
                change += 0.5 * p.dm * boundary * boundary;
            }
            else if (p.previous == ConeSatisfied)
                change = 0.5 * p.dm * (1.0 + p.mu * p.mu) * (n * n + tangent.x);
            return float4(change, p.quadratic.y + alpha * p.quadratic.z, p.quadratic.z, p.oldCost);
        }

        const float tSlope = tangent.y / t;
        const float tCurvature = max(0.0, tangent.z - tSlope * tSlope) / t;
        const float gap = n - p.mu * t;
        const float gapSlope = p.mu * (p.direction - tSlope);
        float change = 0.5 * p.dm * gap * gap;
        if (p.previous == ConeMiddle)
        {
            const float tDelta = alpha * (2.0 * p.tangentStart.y + alpha * tangent.z) / (t + p.t0);
            const float gapDelta = p.mu * (delta - tDelta);
            change = 0.5 * p.dm * gapDelta * (2.0 * p.previousGap + gapDelta);
        }
        else if (p.previous == ConeQuadratic)
        {
            const float boundary = p.mu * n + t;
            change = quadraticDelta - 0.5 * p.dm * boundary * boundary;
        }
        return float4(change, p.dm * gap * gapSlope,
                      p.dm * (gapSlope * gapSlope - gap * p.mu * tCurvature), p.oldCost);
    }

    const float before = min(p.start, 0.0);
    const float after = min(end, 0.0);
    const float displacement = p.start < 0.0 && end < 0.0 ? delta : after - before;
    return float4(0.5 * p.diagonal * displacement * (after + before), p.diagonal * after * p.direction,
                  end < 0.0 ? p.diagonal * p.direction * p.direction : 0.0, p.oldCost);
}

float4 cgRowRay(uint index, uint contactBase, bool elliptic, float inverseFrictionRatio, float alpha)
{
    return evalPreloadedRowRay(preloadRowRay(index, contactBase, elliptic, inverseFrictionRatio), alpha);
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

INX_WGSL_NOINLINE
float4 evaluateCgRay<let Island : bool, let Serial : bool>(
    CgWorld state, uint world, uint lane, float alpha, CgRegion region, uint ownerCount = NoIndex)
{
    const uint4 limit = settings[0];
    const bool elliptic = (settings[1].w & EllipticCone) != 0;
    const float ratio = asfloat(settings[2 + world].y);
    const uint stride = Serial ? 1u : region.width;
    const uint count = activeRowCount(state, ownerCount);
    float4 sum = float4(0.0);
    for (uint row = lane; row < count; row += stride)
        sum += cgRowRay(world * limit.z + activeRowIndex<Island>(region, ownerCount, row), world * limit.y, elliptic, ratio, alpha);
    if (!Serial)
        sum = reduceCg(sum, lane, region.width);
    sum.xyz += float3(alpha * (state.gauss.x + 0.5 * alpha * state.gauss.y),
                      state.gauss.x + alpha * state.gauss.y, state.gauss.y);
    return sum;
}

#ifndef INX_SHADER_TARGET_WGSL
void evaluateCgRayTriple<let Island : bool, let Serial : bool>(
    CgWorld state, uint world, uint lane, float3 alphas, CgRegion region, uint ownerCount,
    out float3 val0, out float3 val1, out float3 val2)
{
    const uint4 limit = settings[0];
    const bool elliptic = (settings[1].w & EllipticCone) != 0;
    const float ratio = asfloat(settings[2 + world].y);
    const uint stride = Serial ? 1u : region.width;
    const uint rowBase = world * limit.z;
    const uint contactBase = world * limit.y;
    const uint count = activeRowCount(state, ownerCount);
    float3 sum0 = float3(0.0);
    float3 sum1 = float3(0.0);
    float3 sum2 = float3(0.0);
    for (uint row = lane; row < count; row += stride)
    {
        const PreloadedRowRay p = preloadRowRay(rowBase + activeRowIndex<Island>(region, ownerCount, row), contactBase, elliptic, ratio);
        if (p.mode != PreloadRowSkipped)
        {
            sum0 += evalPreloadedRowRay(p, alphas.x).xyz;
            sum1 += evalPreloadedRowRay(p, alphas.y).xyz;
            sum2 += evalPreloadedRowRay(p, alphas.z).xyz;
        }
    }
    if (!Serial)
        reduceCgTriple(sum0, sum1, sum2, lane, region.width, sum0, sum1, sum2);
    val0 = sum0 + float3(alphas.x * (state.gauss.x + 0.5 * alphas.x * state.gauss.y),
                         state.gauss.x + alphas.x * state.gauss.y, state.gauss.y);
    val1 = sum1 + float3(alphas.y * (state.gauss.x + 0.5 * alphas.y * state.gauss.y),
                         state.gauss.x + alphas.y * state.gauss.y, state.gauss.y);
    val2 = sum2 + float3(alphas.z * (state.gauss.x + 0.5 * alphas.z * state.gauss.y),
                         state.gauss.x + alphas.z * state.gauss.y, state.gauss.y);
}
#endif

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

void syncCgRows<let Local : bool>()
{
    if (Local)
    {
        __target_switch
        {
        case wgsl:
            GroupMemoryBarrierWithGroupSync();
            syncConstraintRayStorage();
            break;
        default: AllMemoryBarrierWithGroupSync(); break;
        }
    }
    else
        syncConstraintRayStorage();
}

#include "contact_island_plan.slang"

#ifndef INX_SHADER_TARGET_WGSL
// Register-resident cooperative line search when each lane holds at most one preloaded owner row.
void searchProjectedRayPreloaded(
    uint world, uint lane, uint width, CgWorld ray, float4 initial, PreloadedRowRay myRay, inout CgWorld state)
{
    const float noise = AlphaNoise * (sqrt(2.0 * max(0.0, initial.w) * max(0.0, initial.z - ray.gauss.y)) +
                                     abs(ray.gauss.x));
    const float2 tolerances = asfloat(settings[2 + world].zw);
    const float tolerance = max(noise, tolerances.x * tolerances.y * sqrt(state.search.z) / state.search.w);
    RayPoint best = {0.0, float3(0.0)};
    bool finished = abs(initial.y) <= noise;
    if (!finished)
    {
        const RayPoint origin = {0.0, initial.xyz};
        const float alpha = newtonAlpha(origin);
        const float3 tPart = myRay.mode != PreloadRowSkipped ? evalPreloadedRowRay(myRay, alpha).xyz : float3(0.0);
        const float3 tSum = reduceCg(float4(tPart, 0.0), lane, width).xyz +
                            float3(alpha * (ray.gauss.x + 0.5 * alpha * ray.gauss.y),
                                   ray.gauss.x + alpha * ray.gauss.y, ray.gauss.y);
        const RayPoint trial = {alpha, tSum};
        finished = acceptRay(best, trial, tolerance);
        if (trial.value.x < best.value.x)
            best = trial;
        RayPoint lo = trial.value.y < origin.value.y ? trial : origin;
        RayPoint hi = trial.value.y < origin.value.y ? origin : trial;
        const uint iterationLimit = cgOptions[0].y;
        for (uint i = 0u; i < iterationLimit && !finished; ++i)
        {
            const float left = newtonAlpha(lo);
            const float right = newtonAlpha(hi);
            const float mid = 0.5 * (lo.alpha + hi.alpha);
            float3 p0 = float3(0.0), p1 = float3(0.0), p2 = float3(0.0);
            if (myRay.mode != PreloadRowSkipped)
            {
                p0 = evalPreloadedRowRay(myRay, left).xyz;
                p1 = evalPreloadedRowRay(myRay, right).xyz;
                p2 = evalPreloadedRowRay(myRay, mid).xyz;
            }
            float3 s0, s1, s2;
            reduceCgTriple(p0, p1, p2, lane, width, s0, s1, s2);
            const RayPoint leftPoint = {left, s0 + float3(left * (ray.gauss.x + 0.5 * left * ray.gauss.y),
                                                          ray.gauss.x + left * ray.gauss.y, ray.gauss.y)};
            const RayPoint rightPoint = {right, s1 + float3(right * (ray.gauss.x + 0.5 * right * ray.gauss.y),
                                                            ray.gauss.x + right * ray.gauss.y, ray.gauss.y)};
            const RayPoint midPoint = {mid, s2 + float3(mid * (ray.gauss.x + 0.5 * mid * ray.gauss.y),
                                                        ray.gauss.x + mid * ray.gauss.y, ray.gauss.y)};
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
                const bool bracketDone = lo.value.y < 0.0 && hi.value.y > 0.0 && hi.alpha > lo.alpha &&
                                         (hi.alpha - lo.alpha) <= 1.0e-5 * max(1.0, hi.alpha);
                finished = bracketDone || !(loLeft || loMid || loRight || overshoot || hiRight || hiMid || hiLeft);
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
#endif

INX_WGSL_NOINLINE
void searchProjectedRayFromOrigin<let Island : bool, let Serial : bool>(
    uint world, uint lane, CgRegion region, uint ownerCount, CgWorld ray, float4 initial, inout CgWorld state)
{
    const float noise = AlphaNoise * (sqrt(2.0 * max(0.0, initial.w) * max(0.0, initial.z - ray.gauss.y)) +
                                     abs(ray.gauss.x));
    const float2 tolerances = asfloat(settings[2 + world].zw);
    const float tolerance = max(noise, tolerances.x * tolerances.y * sqrt(state.search.z) / state.search.w);
    RayPoint best = {0.0, float3(0.0)};
    bool finished = abs(initial.y) <= noise;
    if (cgCollectiveStatus<Serial>(uint(finished), lane) == 0u)
    {
        const RayPoint origin = {0.0, initial.xyz};
        const float alpha = newtonAlpha(origin);
        const RayPoint trial = {alpha, evaluateCgRay<Island, Serial>(ray, world, lane, alpha, region, ownerCount).xyz};
        finished = acceptRay(best, trial, tolerance);
        if (trial.value.x < best.value.x)
            best = trial;
        RayPoint lo = trial.value.y < origin.value.y ? trial : origin;
        RayPoint hi = trial.value.y < origin.value.y ? origin : trial;
        const uint iterationLimit = cgOptions[0].y;
        for (uint i = 0; i < iterationLimit; ++i)
        {
            if (cgCollectiveStatus<Serial>(uint(finished), lane) != 0u)
                break;
            const float left = newtonAlpha(lo);
            const float right = newtonAlpha(hi);
            const float mid = 0.5 * (lo.alpha + hi.alpha);
#ifdef INX_SHADER_TARGET_WGSL
            const RayPoint leftPoint = {left, evaluateCgRay<Island, Serial>(ray, world, lane, left, region, ownerCount).xyz};
            const RayPoint rightPoint = {right, evaluateCgRay<Island, Serial>(ray, world, lane, right, region, ownerCount).xyz};
            const RayPoint midPoint = {mid, evaluateCgRay<Island, Serial>(ray, world, lane, mid, region, ownerCount).xyz};
#else
            float3 evalLeft, evalRight, evalMid;
            evaluateCgRayTriple<Island, Serial>(ray, world, lane, float3(left, right, mid), region, ownerCount,
                                                evalLeft, evalRight, evalMid);
            const RayPoint leftPoint = {left, evalLeft};
            const RayPoint rightPoint = {right, evalRight};
            const RayPoint midPoint = {mid, evalMid};
#endif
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
                const bool bracketDone = lo.value.y < 0.0 && hi.value.y > 0.0 && hi.alpha > lo.alpha &&
                                         (hi.alpha - lo.alpha) <= 1.0e-5 * max(1.0, hi.alpha);
                finished = bracketDone || !(loLeft || loMid || loRight || overshoot || hiRight || hiMid || hiLeft);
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

void searchProjectedRay<let Island : bool, let Serial : bool>(
    uint world, uint lane, CgRegion region, inout CgWorld state)
{
    CgWorld ray = state;
    ray.gauss += equalityRayTerms<Island, Serial>(world, state.progress.z, lane, region);
    const float4 initial = evaluateCgRay<Island, Serial>(ray, world, lane, 0.0, region);
    searchProjectedRayFromOrigin<Island, Serial>(world, lane, region, NoIndex, ray, initial, state);
}

void searchContactRay<let Island : bool>(uint world, uint lane, CgRegion region, uint ownerCount, inout CgWorld state)
{
    const uint4 limit = settings[0];
    const uint base = world * limit.z;
    const uint contactBase = world * limit.y;
    const bool elliptic = (settings[1].w & EllipticCone) != 0u;
    const float ratio = asfloat(settings[2u + world].y);
    const uint count = activeRowCount(state, ownerCount);

#ifndef INX_SHADER_TARGET_WGSL
    // Fast path: when all owner rows fit in one wave-wide pass per lane, preload each lane's
    // ray struct once in registers so trial and all bisection rounds perform zero VRAM loads.
    if (ownerCount <= region.width)
    {
        PreloadedRowRay myRay = {};
        float2 eq = float2(0.0);
        float4 val0 = float4(0.0);
        if (lane < ownerCount)
        {
            const uint index = base + localOwnerRows[lane];
            const ConstraintRow row = rows[index];
            if (ownsContactBlock(row))
            {
                const Contact contact = contacts[contactBase + row.layout.z];
                writeConstraintRay(world, index, row);
                for (uint j = 1u; j < contact.geometry.z; ++j)
                    writeConstraintRay(world, index + j, rows[index + j]);
                myRay = preloadRowRay(index, contactBase, elliptic, ratio);
                val0 = evalPreloadedRowRay(myRay, 0.0);
            }
            else if (row.kind != ContactFrictionRow)
            {
                writeConstraintRay(world, index, row);
                if (row.kind == EqualityRow)
                {
                    const float dir = constraintState[index].ray;
                    eq = (row.diagonal * dir) * float2(constraintState[index].residual, dir);
                }
                else
                {
                    myRay = preloadRowRay(index, contactBase, elliptic, ratio);
                    val0 = evalPreloadedRowRay(myRay, 0.0);
                }
            }
        }
        float3 rowOrigXyz, eqXyz, unusedZ;
        reduceCgTriple(val0.xyz, float3(val0.w, eq), float3(0.0), lane, region.width, rowOrigXyz, eqXyz, unusedZ);
        CgWorld ray = state;
        ray.gauss += eqXyz.yz;
        const float4 initial = float4(rowOrigXyz.x, rowOrigXyz.y + ray.gauss.x, rowOrigXyz.z + ray.gauss.y, eqXyz.x);
        searchProjectedRayPreloaded(world, lane, region.width, ray, initial, myRay, state);
        return;
    }
#endif

    float2 eq = float2(0.0);
    float4 val0 = float4(0.0);
    for (uint i = lane; i < count; i += region.width)
    {
        const uint index = base + activeRowIndex<Island>(region, ownerCount, i);
        const ConstraintRow row = rows[index];
        if (ownsContactBlock(row))
        {
            if (row.layout.w == 0u)
            {
                const Contact contact = contacts[contactBase + row.layout.z];
                writeConstraintRay(world, index, row);
                for (uint j = 1u; j < contact.geometry.z; ++j)
                    writeConstraintRay(world, index + j, rows[index + j]);
                val0 += cgRowRay(index, contactBase, elliptic, ratio, 0.0);
            }
        }
        else if (row.kind != ContactFrictionRow)
        {
            writeConstraintRay(world, index, row);
            if (row.kind == EqualityRow)
            {
                const float dir = constraintState[index].ray;
                eq += (row.diagonal * dir) * float2(constraintState[index].residual, dir);
            }
            else
            {
                val0 += cgRowRay(index, contactBase, elliptic, ratio, 0.0);
            }
        }
    }
    const float4 rowTerms = reduceCg(val0, lane, region.width);
    CgWorld ray = state;
    ray.gauss += reduceCg(float4(eq, 0.0, 0.0), lane, region.width).xy;
    const float4 initial = float4(rowTerms.x, rowTerms.y + ray.gauss.x, rowTerms.z + ray.gauss.y, rowTerms.w);
    searchProjectedRayFromOrigin<Island, false>(world, lane, region, ownerCount, ray, initial, state);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cg_line_search(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    group = solverDispatchId(group);
    CgWorld state = worlds[group.y];
    if (broadcastCg(state.progress.y, lane) != Running)
        return;
    searchContactRay<false>(group.y, lane, worldRegion(), NoIndex, state);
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

bool usesCoulombFriction()
{
    return (settings[1].w & CoulombFriction) != 0u;
}

// One invocation evaluates every row of a contact: the normal row owns its friction rows.
bool ownsContactBlock(ConstraintRow row)
{
    return (settings[1].w & EllipticCone) != 0u && row.kind == ContactRow;
}

// Where a constraint residual J * a - aref is read from.
static const uint ResidualFromAcceleration = 0; // Current acceleration (solve start).
static const uint ResidualAlongRay = 1;         // Previous residual advanced along the search ray.
static const uint ResidualFromSmooth = 2;       // Unconstrained acceleration (rejected warmstart).
static const uint ResidualFromColdSmooth = 3;   // Unconstrained acceleration with no prior warmstart.

float rowResidual<let Source : uint>(uint world, uint index, ConstraintRow row, float alpha)
{
    if (Source == ResidualAlongRay)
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
        // Branch rather than select so kernels without the smooth binding never reference it.
        float a;
        if (Source == ResidualFromSmooth || Source == ResidualFromColdSmooth)
            a = islandSmoothAcceleration[dofBase + entry.dof];
        else
            a = acceleration[dofBase + entry.dof];
        residual += entry.value * a;
    }
    return residual;
}

void writeEvaluatedRow<let Source : uint>(uint index, float residual, ConstraintEvaluation value,
                                          float bound = 0.0, float weight = 0.0)
{
    const float ray = Source == ResidualAlongRay ? constraintState[index].ray : 0.0;
    constraintState[index] = {residual, ray, value.force, value.state, bound, weight};
}

// Decoupled Coulomb contact: a unilateral normal row plus friction rows bounded by their
// coefficients times the normal force at this point of the solve. The two sliding rows share
// one isotropic (circular) bound; spin and rolling rows are bounded independently.
void evaluateCoulombContact<let Source : uint>(uint world, uint index, ConstraintRow row, uint count, float alpha)
{
    const float normalResidual = rowResidual<Source>(world, index, row, alpha);
    const ConstraintEvaluation normal = evaluateScalarRow(row, normalResidual);
    writeEvaluatedRow<Source>(index, normalResidual, normal, 0.0,
                              normal.state == QuadraticConstraint ? row.diagonal : 0.0);
    // On a cold unconstrained start (a_warm == a_smooth), resolve normal impact forces on
    // iteration 0 before coupling them into tangential Coulomb bounds.
    const float normalForce = Source == ResidualFromColdSmooth ? 0.0 : max(0.0, normal.force);

    const ConstraintRow first = rows[index + 1u];
    const bool pair = count > 2u;
    const ConstraintRow second = rows[index + (pair ? 2u : 1u)];
    const float2 slip = float2(rowResidual<Source>(world, index + 1u, first, alpha),
                               pair ? rowResidual<Source>(world, index + 2u, second, alpha) : 0.0);
    const float bound = first.frictionLoss * normalForce;
    if (bound <= 0.0)
    {
        writeEvaluatedRow<Source>(index + 1u, slip.x, SatisfiedRow, 0.0, 0.0);
        if (pair)
            writeEvaluatedRow<Source>(index + 2u, slip.y, SatisfiedRow, 0.0, 0.0);
    }
    else
    {
        const float magnitude = length(slip);
        const bool sticking = first.diagonal * magnitude <= bound;
        // Sticking contacts resist with the full spring force; sliding contacts with the bound,
        // directed against the slip, and use their isotropic Huber/IRLS secant weight.
        const float2 force = sticking ? -first.diagonal * slip : -bound * slip / magnitude;
        const uint slipState = sticking ? QuadraticConstraint : PositiveFrictionLimit;
        const float slipWeight = sticking ? first.diagonal :
                                            min(first.diagonal, bound / max(magnitude, CgMinValue));
        writeEvaluatedRow<Source>(index + 1u, slip.x, {force.x, 0.0, slipState}, bound, slipWeight);
        if (pair)
            writeEvaluatedRow<Source>(index + 2u, slip.y, {force.y, 0.0, slipState}, bound, slipWeight);
    }
    for (uint ordinal = 3u; ordinal < count; ++ordinal)
    {
        const uint component = index + ordinal;
        const ConstraintRow spin = rows[component];
        const float residual = rowResidual<Source>(world, component, spin, alpha);
        const float spinBound = spin.frictionLoss * normalForce;
        const ConstraintEvaluation spinEval = evaluateFriction(residual, spin.diagonal, spinBound);
        const float spinWeight = spinBound <= 0.0 ? 0.0 :
                                 (spinEval.state == QuadraticConstraint ? spin.diagonal :
                                  min(spin.diagonal, spinBound / max(abs(residual), CgMinValue)));
        writeEvaluatedRow<Source>(component, residual, spinEval, spinBound, spinWeight);
    }
}

// MuJoCo soft elliptic cone shared by the normal and friction rows of one contact.
void evaluateEllipticContact<let Source : uint>(uint world, uint index, ConstraintRow row, Contact contact,
                                                 uint count, float alpha)
{
    float residuals[6];
    residuals[0] = rowResidual<Source>(world, index, row, alpha);
    float tangentSquared = 0.0;
    for (uint ordinal = 1; ordinal < count; ++ordinal)
    {
        const uint component = index + ordinal;
        const float residual = rowResidual<Source>(world, component, rows[component], alpha);
        residuals[ordinal] = residual;
        const float value = residual * contactFriction(contact, ordinal - 1u);
        tangentSquared += value * value;
    }
    const float mu = contact.friction.x * asfloat(settings[2 + world].y);
    const float normal = residuals[0] * mu;
    const float tangent = sqrt(tangentSquared);
    if (normal >= mu * tangent)
    {
        for (uint ordinal = 0; ordinal < count; ++ordinal)
            writeEvaluatedRow<Source>(index + ordinal, residuals[ordinal], SatisfiedRow);
    }
    else if (mu * normal + tangent <= 0.0 || tangent == 0.0)
    {
        for (uint ordinal = 0; ordinal < count; ++ordinal)
        {
            const float diag = rows[index + ordinal].diagonal;
            writeEvaluatedRow<Source>(index + ordinal, residuals[ordinal],
                                      evaluateQuadratic(residuals[ordinal], diag), 0.0, diag);
        }
    }
    else
    {
        const float dm = row.diagonal / max(CgMinValue, mu * mu * (1.0 + mu * mu));
        const float gap = normal - mu * tangent;
        const float force = -dm * gap * mu;
        writeEvaluatedRow<Source>(index, residuals[0], {force, 0.5 * dm * gap * gap, EllipticMiddleState});
        for (uint ordinal = 1; ordinal < count; ++ordinal)
        {
            const float friction = contactFriction(contact, ordinal - 1u);
            const float componentForce = -force * residuals[ordinal] * friction * friction / max(CgMinValue, tangent);
            writeEvaluatedRow<Source>(index + ordinal, residuals[ordinal], {componentForce, 0.0, EllipticMiddleState});
        }
    }
}

INX_WGSL_NOINLINE
void evaluateConstraintBlock<let Source : uint>(uint world, uint index, float alpha)
{
    const ConstraintRow row = rows[index];
    if (!ownsContactBlock(row))
    {
        // Friction rows of a contact are evaluated by the normal row that owns them.
        if (row.kind == ContactFrictionRow)
            return;
        const float residual = rowResidual<Source>(world, index, row, alpha);
        const ConstraintEvaluation eval = evaluateScalarRow(row, residual);
        writeEvaluatedRow<Source>(index, residual, eval, 0.0,
                                  eval.state == QuadraticConstraint ? row.diagonal : 0.0);
        return;
    }
    // One invocation owns all rows of a contact. This avoids reading a neighbour's
    // residual while it is advancing the same search ray.
    if (row.layout.w != 0u)
        return;
    const Contact contact = contacts[world * settings[0].y + row.layout.z];
    const uint count = contact.geometry.z;
    if (usesCoulombFriction())
        evaluateCoulombContact<Source>(world, index, row, count, alpha);
    else if (count == 1u)
    {
        const float residual = rowResidual<Source>(world, index, row, alpha);
        const ConstraintEvaluation eval = evaluateScalarRow(row, residual);
        writeEvaluatedRow<Source>(index, residual, eval, 0.0,
                                  eval.state == QuadraticConstraint ? row.diagonal : 0.0);
    }
    else
        evaluateEllipticContact<Source>(world, index, row, contact, count, alpha);
}

void updateConstraintRows<let Initial : bool>(uint world, uint index, float alpha)
{
    if (Initial)
        evaluateConstraintBlock<ResidualFromAcceleration>(world, index, alpha);
    else
        evaluateConstraintBlock<ResidualAlongRay>(world, index, alpha);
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
    uint world, uint lane, CgDofCursor first, CgRegion region, uint ownerCount, inout CgWorld state)
{
    searchContactRay<Island>(world, lane, region, ownerCount, state);
    const uint nv = settings[1].y;
    const uint rowCount = state.progress.z;
    if (Compact || Island)
    {
        for (CgDofCursor dof = first; dof.index < region.dofs; advanceCgDof<Compact>(lane, region.width, dof))
            applyDofStep(world * nv + mappedDof<Island>(region, dof.index), state.search.x);
        const uint count = activeRowCount(state, ownerCount);
        for (uint row = lane; row < count; row += region.width)
            updateConstraintRows<false>(world, world * settings[0].z + activeRowIndex<Island>(region, ownerCount, row), state.search.x);
    }
    else
    {
        syncConstraintRayStorage();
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
    searchAndApply<false, false>(world, lane, firstCgDof(lane), worldRegion(), NoIndex, state);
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

#include "contact_preconditioner.slang"

uint2 islandTransposeRange<let Local : bool>(uint world, uint dof, CgRegion region)
{
    const uint entryBase = world * settings[0].w + region.transpose;
    if (Local)
        return entryBase + uint2(localTransposeOffsets[dof], localTransposeOffsets[dof + 1u]);
    const uint scratch = islandDofScratch(islandPackedDofBase(world, region) + dof);
    return entryBase + uint2(islandWork[scratch], islandWork[scratch + 1u]);
}

void factorAndPreconditionLocalSceneGradient(uint world, uint lane, bool persistFactor)
{
    const uint blockCount = cgOptions[3].x;
    const uint entryBase = world * settings[0].w;
    for (uint block = lane; block < blockCount; block += CgWidth)
    {
        const uint first = SceneBlockDofs * block;
        if (!localDofIsActive(first))
            continue;
        float hessian[BlockHessianWords];
        for (uint i = 0u; i < BlockHessianWords; ++i)
            hessian[i] = 0.0;
        uint starts[SceneBlockDofs];
        uint ends[SceneBlockDofs];
        [ForceUnroll]
        for (uint axis = 0u; axis < SceneBlockDofs; ++axis)
        {
            starts[axis] = entryBase + localTransposeOffsets[first + axis];
            ends[axis] = entryBase + localTransposeOffsets[first + axis + 1u];
        }
        assembleBlockHessianFromTranspose(world, starts, ends, hessian);
        factorBlockHessianInRegisters(world, block, hessian);
        if (persistFactor)
            writeBlockHessianUpper(world, block, hessian);
        float values[SmallMassWidth];
        for (uint i = 0u; i < SceneBlockDofs; ++i)
            values[i] = localGradient[first + i];
        solveRegisterBlockHessian(hessian, values);
        for (uint i = 0u; i < SceneBlockDofs; ++i)
            localPreconditioned[first + i] = values[i];
    }
}

void preconditionLocalSceneGradient(uint world, uint lane)
{
    const uint blockCount = cgOptions[3].x;
    for (uint block = lane; block < blockCount; block += CgWidth)
    {
        const uint first = SceneBlockDofs * block;
        if (!localDofIsActive(first))
            continue;
        float values[SmallMassWidth];
        for (uint i = 0u; i < SceneBlockDofs; ++i)
            values[i] = localGradient[first + i];
        solveSmallDenseMass(SceneBlockDofs, blockHessianFactorOffset(world, block), hessianFactors, values);
        for (uint i = 0u; i < SceneBlockDofs; ++i)
            localPreconditioned[first + i] = values[i];
    }
}

// Each lane factors the Hessian blocks of the bodies it preconditions in registers, persisting U only
// on the final refresh iteration so subsequent fixed-preconditioner CG steps can reuse it.
void factorAndPreconditionIslandGradient<let Local : bool>(uint world, uint lane, CgRegion region, bool persistFactor)
{
    const uint blockCount = region.dofs / SceneBlockDofs;
    const uint packedDofBase = Local ? 0u : islandPackedDofBase(world, region);
    for (uint block = lane; block < blockCount; block += region.width)
    {
        const uint original = islandWork[region.blocks + block];
        float hessian[BlockHessianWords];
        for (uint i = 0u; i < BlockHessianWords; ++i)
            hessian[i] = 0.0;
        uint starts[SceneBlockDofs];
        uint ends[SceneBlockDofs];
        [ForceUnroll]
        for (uint axis = 0u; axis < SceneBlockDofs; ++axis)
        {
            const uint2 range = islandTransposeRange<Local>(world, SceneBlockDofs * block + axis, region);
            starts[axis] = range.x;
            ends[axis] = range.y;
        }
        assembleBlockHessianFromTranspose(world, starts, ends, hessian);
        factorBlockHessianInRegisters(world, original, hessian);
        if (persistFactor)
            writeBlockHessianUpper(world, original, hessian);
        const uint first = SceneBlockDofs * block;
        float values[SmallMassWidth];
        for (uint i = 0u; i < SceneBlockDofs; ++i)
            values[i] = Local ? localGradient[first + i] :
                               asfloat(islandWork[islandDofScratch(packedDofBase + first + i) + 2u]);
        solveRegisterBlockHessian(hessian, values);
        for (uint i = 0u; i < SceneBlockDofs; ++i)
        {
            if (Local)
                localPreconditioned[first + i] = values[i];
            else
                islandWork[islandDofScratch(packedDofBase + first + i) + 3u] = asuint(values[i]);
        }
    }
}

void preconditionIslandGradient<let Local : bool>(uint world, uint lane, CgRegion region)
{
    const uint blockCount = region.dofs / SceneBlockDofs;
    const uint packedDofBase = Local ? 0u : islandPackedDofBase(world, region);
    for (uint block = lane; block < blockCount; block += region.width)
    {
        const uint original = islandWork[region.blocks + block];
        const uint first = SceneBlockDofs * block;
        float values[SmallMassWidth];
        for (uint i = 0; i < SceneBlockDofs; ++i)
            values[i] = Local ? localGradient[first + i] :
                               asfloat(islandWork[islandDofScratch(packedDofBase + first + i) + 2u]);
        solveSmallDenseMass(SceneBlockDofs, blockHessianFactorOffset(world, original), hessianFactors, values);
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
    if (Local && lane == 0u)
        localOwnerCount.store(0u);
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
        if (Local)
        {
            const ConstraintRow rv = rows[rowBase + row];
            const bool isOwner = ownsContactBlock(rv) ? rv.layout.w == 0u : rv.kind != ContactFrictionRow;
            if (isOwner)
            {
                const uint slot = localOwnerCount.add(1u);
                if (slot < MaxLocalOwnerRows)
                    localOwnerRows[slot] = row;
            }
        }
    }
    for (CgDofCursor dof = first; dof.index < region.dofs; advanceCgDof<Compact>(lane, region.width, dof))
    {
        const uint i = mappedDof<Island>(region, dof.index);
        const float ma = Island ? multiplySceneMass<false>(world, i) : multiplyMass<false>(world, i);
        massProducts[base + i] = float2(ma, 0.0);
    }
    syncCgRows<Local>();
    const uint ownerCount = Local ? cgCollectiveStatus<false>(localOwnerCount.load(), lane) : NoIndex;
    const uint ownerLoopCount = activeRowCount(state, ownerCount);

    // MuJoCo primal warmstart guard: keep warmstart only when C(a_warm) <= C(a_smooth).
    if ((settings[1].w & DisableWarmstart) == 0u)
    {
        float gaussPart = 0.0;
        for (CgDofCursor dof = first; dof.index < region.dofs; advanceCgDof<Compact>(lane, region.width, dof))
        {
            const uint i = mappedDof<Island>(region, dof.index);
            const uint idx = base + i;
            const float aWarm = acceleration[idx];
            const float aSmooth = islandSmoothAcceleration[idx];
            directionHistory[idx].z = aSmooth - aWarm;
            gaussPart += 0.5 * (aWarm - aSmooth) * (massProducts[idx].x - smoothForce[idx]);
        }
        const float gaussWarm = max(0.0, reduceCg(float4(gaussPart, 0.0, 0.0, 0.0), lane, region.width).x);
        syncConstraintRayStorage();
        const uint contactBase = world * settings[0].y;
        const bool elliptic = (settings[1].w & EllipticCone) != 0u;
        const float ratio = asfloat(settings[2u + world].y);
        float rowCostPart = 0.0;
        for (uint r = lane; r < ownerLoopCount; r += region.width)
        {
            const uint rowIdx = rowBase + activeRowIndex<Island>(region, ownerCount, r);
            const ConstraintRow rv = rows[rowIdx];
            if (ownsContactBlock(rv))
            {
                if (rv.layout.w == 0u)
                {
                    const Contact contact = contacts[contactBase + rv.layout.z];
                    writeConstraintRay(world, rowIdx, rv);
                    for (uint j = 1u; j < contact.geometry.z; ++j)
                        writeConstraintRay(world, rowIdx + j, rows[rowIdx + j]);
                    rowCostPart += cgRowRay(rowIdx, contactBase, elliptic, ratio, 1.0).x;
                }
            }
            else if (rv.kind != ContactFrictionRow)
            {
                writeConstraintRay(world, rowIdx, rv);
                if (rv.kind == EqualityRow)
                {
                    const ConstraintSolveState cs = constraintState[rowIdx];
                    rowCostPart += rv.diagonal * cs.ray * (cs.residual + 0.5 * cs.ray);
                }
                else
                {
                    rowCostPart += cgRowRay(rowIdx, contactBase, elliptic, ratio, 1.0).x;
                }
            }
        }
        const float deltaCost = reduceCg(float4(rowCostPart, 0.0, 0.0, 0.0), lane, region.width).x - gaussWarm;
        const uint warmstartDecision = cgCollectiveStatus<false>(gaussWarm == 0.0 ? 1u : deltaCost < 0.0 ? 2u : 0u, lane);
        if (warmstartDecision == 1u)
        {
            for (uint r = lane; r < ownerLoopCount; r += region.width)
                evaluateConstraintBlock<ResidualFromColdSmooth>(world, rowBase + activeRowIndex<Island>(region, ownerCount, r), 0.0);
            syncConstraintRayStorage();
        }
        else if (warmstartDecision == 2u)
        {
            for (CgDofCursor dof = first; dof.index < region.dofs; advanceCgDof<Compact>(lane, region.width, dof))
            {
                const uint i = mappedDof<Island>(region, dof.index);
                acceleration[base + i] = islandSmoothAcceleration[base + i];
            }
            syncConstraintRayStorage();
            for (CgDofCursor dof = first; dof.index < region.dofs; advanceCgDof<Compact>(lane, region.width, dof))
            {
                const uint i = mappedDof<Island>(region, dof.index);
                const float ma = Island ? multiplySceneMass<false>(world, i) : multiplyMass<false>(world, i);
                massProducts[base + i] = float2(ma, 0.0);
            }
            for (uint r = lane; r < ownerLoopCount; r += region.width)
                updateConstraintRows<true>(world, rowBase + activeRowIndex<Island>(region, ownerCount, r), 0.0);
            syncConstraintRayStorage();
        }
    }

    const uint iterationLimit = cgOptions[0].x;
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
        {
            if (shouldRefactorHessian(iteration))
                factorAndPreconditionIslandGradient<Local>(world, lane, region,
                                                           iteration + 1u == HessianRefreshIterations);
            else
                preconditionIslandGradient<Local>(world, lane, region);
        }
        else if (Compact)
        {
            if (shouldRefactorHessian(iteration))
                factorAndPreconditionLocalSceneGradient(world, lane, iteration + 1u == HessianRefreshIterations);
            else
                preconditionLocalSceneGradient(world, lane);
        }
        else
            preconditionLocalGradient<false>(world, nv, lane);
        syncCgScratch<Local>();

        const bool keepSolving = selectCgDirection<Local, Compact, Island>(world, lane, first, region, state);
        if (cgCollectiveStatus<false>(uint(keepSolving), lane) == 0u)
            break;
        syncConstraintRayStorage();
        state.gauss = computeMassRay<Compact, Island>(world, lane, first, region);
        searchAndApply<Compact, Island>(world, lane, first, region, ownerCount, state);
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
    const uint width = LargeCgWidth;
    const CgRegion region = uniformCgRegion(sceneIslandRegion(scheduled, blocks, width, world, rowCount), lane);
    rowCount = cgCollectiveStatus<false>(rowCount, lane);
    const uint massBase = world * cgOptions[0].z;
    const uint nv = settings[1].y;
    if (broadcastCg(cgOptions[3].w, lane) != 0u)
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
[numthreads(LargeCgWidth, 1, 1)]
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

#include "contact_packed_cg.slang"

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



