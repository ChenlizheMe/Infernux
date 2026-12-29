// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "constraint_data.slang"
#include "constraint_rigid_columns.slang"
#include "contact_avbd_data.slang"
#include "fixed_world_selection.slang"
#include "linear_dispatch.slang"

static const uint AvbdGraphWidth = 64u;
static const uint AvbdSkipColor = AvbdGraphColors;
static const uint AvbdDualDispatch = AvbdGraphColors;
static const uint AvbdCountDispatch = AvbdDualDispatch + 1u;
static const uint AvbdGraphHeader = AvbdGraphHeaderWords;
static const uint AvbdUncolored = 0xffffffffu;
static const uint AvbdGraphInvalid = 1u;
static const uint AvbdNeighborIndexMask = 0x3fffffffu;
static const uint AvbdNeighborPrecedesBit = 0x80000000u;
static const uint AvbdNeighborLighterBit = 0x40000000u;

#ifdef INX_SHADER_TARGET_WGSL
static const uint AvbdColorGroupWidth = 256u;
static const uint AvbdColorWordsPerThread = 8u; // 8 * 256 * 4 = 8192 bodies per world in shared memory.
#else
static const uint AvbdColorGroupWidth = 512u;
static const uint AvbdColorWordsPerThread = 4u; // 4 * 512 * 4 = 8192 bodies per world in shared memory.
#endif
static const uint AvbdSharedColorWords = AvbdColorGroupWidth * AvbdColorWordsPerThread;
static const uint AvbdMaxSharedColorBlocks = AvbdSharedColorWords * 4u;
static const uint AvbdByteUncolored = 0xffu;
static const uint AvbdByteSkip = AvbdGraphColors;
#if defined(INX_SHADER_TARGET_WGSL) || defined(INX_OUTLINE_SOLVER_HELPERS)
static const uint AvbdSortGroupWidth = 16u;
#else
static const uint AvbdSortGroupWidth = 32u;
#endif
static const uint AvbdLocalSortLimit = 120u;

// The 4 words have the same layout as the read-only uint4 used by the primal.
// Per world: one header, one range per color, one record per 6-DOF body, and
// at most two body incidences per scalar row (compressed to 1 per 3-DOF contact triplet).
// A tail after all worlds' records holds (next body, atomic parent) for overflow scheduling.
struct AvbdGraphRecord
{
    uint x;
    Atomic<uint> y;
    uint z;
    uint w;
};

struct AvbdGraphDispatch
{
    Atomic<uint> groupsX;
    uint groupsY;
    Atomic<uint> groupsZ;
    uint reserved;
};

[[vk::binding(0, 0)]] StructuredBuffer<uint4> graphSettings;
[[vk::binding(2, 0)]] RWStructuredBuffer<Atomic<uint>> graphRowCounts;
[[vk::binding(3, 0)]] StructuredBuffer<ConstraintRow> graphRows;
[[vk::binding(4, 0)]] StructuredBuffer<ConstraintColumn> graphColumns;
[[vk::binding(5, 0)]] StructuredBuffer<float> graphMass;
[[vk::binding(7, 0)]] RWStructuredBuffer<AvbdGraphRecord> graphRecords;
[[vk::binding(8, 0)]] RWStructuredBuffer<AvbdGraphDispatch> graphDispatches;
[[vk::binding(9, 0)]] RWStructuredBuffer<uint> graphPrimalReject;

groupshared Atomic<uint> graphColorCursor[AvbdGraphColors];
groupshared uint graphOverflowBodies[AvbdGraphWidth];
groupshared Atomic<uint> graphHubCursor[AvbdParallelColors];
groupshared Atomic<uint> graphMedHubCursor[AvbdParallelColors];
groupshared uint graphRangeFirst[AvbdGraphColors];
groupshared uint graphRangeLargeHub[AvbdParallelColors];
groupshared uint graphRangeMedHub[AvbdParallelColors];
groupshared uint graphOverflowCount;
groupshared uint graphScan[2][AvbdColorGroupWidth];
groupshared uint graphUniform;
groupshared Atomic<uint> graphPackedColors[AvbdSharedColorWords];
groupshared Atomic<uint> graphColorRemaining[3];
groupshared uint graphColorUniform;
groupshared uint2 graphLocalSort[AvbdLocalSortLimit][AvbdSortGroupWidth];

uint avbdGraphBroadcast(uint value, uint lane)
{
    if (lane == 0u)
        graphUniform = value;
#ifdef INX_SHADER_TARGET_WGSL
    return workgroupUniformLoad(graphUniform);
#else
    GroupMemoryBarrierWithGroupSync();
    const uint result = graphUniform;
    GroupMemoryBarrierWithGroupSync();
    return result;
#endif
}

uint avbdColorBroadcast(uint value, uint lane)
{
    if (lane == 0u)
        graphColorUniform = value;
#ifdef INX_SHADER_TARGET_WGSL
    return workgroupUniformLoad(graphColorUniform);
#else
    GroupMemoryBarrierWithGroupSync();
    const uint result = graphColorUniform;
    GroupMemoryBarrierWithGroupSync();
    return result;
#endif
}

struct AvbdRowBodies
{
    uint3 first;  // Body, first column, contiguous span (0 means use the full row).
    uint3 second;
    bool valid;
};

void appendAvbdColumn(inout uint3 body, uint block, uint column)
{
    if (body.x == AvbdUncolored)
        body = uint3(block, column, 1u);
    else if (body.z != 0u)
        body.z = body.y + body.z == column ? body.z + 1u : 0u;
}

AvbdRowBodies graphRowBodies(ConstraintRow row, uint world, uint columnCount, uint dofs)
{
    AvbdRowBodies result = {uint3(AvbdUncolored, 0u, 0u), uint3(AvbdUncolored, 0u, 0u), true};
    if (row.layout.x > columnCount || row.layout.y > columnCount - row.layout.x)
    {
        result.valid = false;
        return result;
    }
    const bool rigid = (graphSettings[1].w & RigidContactColumns) != 0u;
    const ConstraintColumnSpan span = constraintColumnSpan(graphColumns, graphSettings, rigid, world, row);
    for (uint i = 0u; i < row.layout.y; ++i)
    {
        const uint dof = readConstraintColumn(graphColumns, span, rigid, i).dof;
        if (dof >= dofs)
        {
            result.valid = false;
            break;
        }
        const uint block = dof / 6u;
        const uint column = row.layout.x + i;
        if (result.first.x == AvbdUncolored || result.first.x == block)
            appendAvbdColumn(result.first, block, column);
        else if (result.second.x == AvbdUncolored || result.second.x == block)
            appendAvbdColumn(result.second, block, column);
        else
        {
            result.valid = false;
            break;
        }
    }
    return result;
}

bool graphSameBodyPair(AvbdRowBodies a, AvbdRowBodies b)
{
    return (a.first.x == b.first.x && a.second.x == b.second.x) ||
           (a.first.x == b.second.x && a.second.x == b.first.x);
}

bool graphValidTripletRows(uint rowBase, uint normalIndex, uint rowCount, ConstraintRow normal)
{
    const uint width = normal.layout.y;
    if (normal.kind != ContactRow || normal.contactDim != 3u || normal.layout.w != 0u ||
        (width != 6u && width != 12u) || normalIndex + 2u >= rowCount)
        return false;
    const ConstraintRow t0 = graphRows[rowBase + normalIndex + 1u];
    const ConstraintRow t1 = graphRows[rowBase + normalIndex + 2u];
    return t0.kind == ContactFrictionRow && t1.kind == ContactFrictionRow &&
           t0.contactDim == 3u && t1.contactDim == 3u &&
           all(t0.layout == uint4(normal.layout.x + width, width, normal.layout.z, 1u)) &&
           all(t1.layout == uint4(normal.layout.x + 2u * width, width, normal.layout.z, 2u));
}

// Returns 3 for a 3-DOF contact triplet leader, 0 for its two tangent followers
// (omitted from the CSR), and 1 for standalone scalar or sparse rows.
uint graphTripletSpan(uint world, uint row, uint rowCount, uint columnCount, uint2 limits, uint dofs,
                      ConstraintRow constraint, AvbdRowBodies bodies)
{
    const uint rowBase = world * limits.x;
    if (constraint.kind == ContactRow && constraint.contactDim == 3u && constraint.layout.w == 0u)
    {
        if (!graphValidTripletRows(rowBase, row, rowCount, constraint))
            return 1u;
        const AvbdRowBodies b0 = graphRowBodies(graphRows[rowBase + row + 1u], world, columnCount, dofs);
        const AvbdRowBodies b1 = graphRowBodies(graphRows[rowBase + row + 2u], world, columnCount, dofs);
        if (b0.valid && b1.valid && graphSameBodyPair(bodies, b0) && graphSameBodyPair(bodies, b1))
            return 3u;
        return 1u;
    }
    if (constraint.kind == ContactFrictionRow && (constraint.layout.w == 1u || constraint.layout.w == 2u) &&
        row >= constraint.layout.w)
    {
        const uint normalIndex = row - constraint.layout.w;
        const ConstraintRow normal = graphRows[rowBase + normalIndex];
        if (!graphValidTripletRows(rowBase, normalIndex, rowCount, normal))
            return 1u;
        const AvbdRowBodies bn = graphRowBodies(normal, world, columnCount, dofs);
        const uint otherIndex = normalIndex + (constraint.layout.w == 1u ? 2u : 1u);
        const AvbdRowBodies bo = graphRowBodies(graphRows[rowBase + otherIndex], world, columnCount, dofs);
        if (bn.valid && bo.valid && graphSameBodyPair(bn, bodies) && graphSameBodyPair(bn, bo))
            return 0u;
    }
    return 1u;
}

void writeAvbdIncidence(uint address, uint4 value)
{
    graphRecords[address].x = value.x;
    graphRecords[address].y.store(value.y);
    graphRecords[address].z = value.z;
    graphRecords[address].w = value.w;
}

uint4 readAvbdIncidence(uint address)
{
    return uint4(graphRecords[address].x, graphRecords[address].y.load(),
                 graphRecords[address].z, graphRecords[address].w);
}

void scatterAvbdIncidence(uint bodyBase, uint referenceBase, uint row, uint span, uint body, uint neighbor)
{
    if (body == AvbdUncolored)
        return;
    const uint record = bodyBase + body;
    const uint offset = graphRecords[record].y.add(1u);
    const uint slot = referenceBase + graphRecords[record].x + offset;
    // The z fields retain the count pass's row endpoints until this dispatch completes.
    graphRecords[slot].x = row;
    graphRecords[slot].y.store(span);
    graphRecords[slot].w = neighbor;
}

void siftAvbdIncidences(uint first, uint node, uint count)
{
    const uint4 item = readAvbdIncidence(first + node);
    while (node < count / 2u)
    {
        uint child = 2u * node + 1u;
        uint4 childValue = readAvbdIncidence(first + child);
        if (child + 1u < count)
        {
            const uint4 right = readAvbdIncidence(first + child + 1u);
            if (right.x > childValue.x)
            {
                ++child;
                childValue = right;
            }
        }
        if (item.x >= childValue.x)
            break;
        writeAvbdIncidence(first + node, childValue);
        node = child;
    }
    writeAvbdIncidence(first + node, item);
}

// Lighter bodies receive larger mass keys so free/light blocks always solve
// before heavy impactors in every Gauss-Seidel primal sweep.
uint avbdMassKey(uint world, uint blocks, uint body)
{
    const float m = graphMass[(world * blocks + body) * 21u];
    const uint bits = isfinite(m) && m > 0.0 ? asuint(m) : 0x7f7fffffu;
    return 0xffffu - min(bits >> 16u, 0xffffu);
}

uint avbdTieKey(uint body)
{
    return (body ^ (body >> 16u)) * 0x9e3779b1u;
}

uint packAvbdNeighbor(uint world, uint blocks, uint body, uint bodyMassKey, uint bodyTieKey, uint neighbor)
{
    const uint neighborMassKey = avbdMassKey(world, blocks, neighbor);
    bool precedes = neighbor > body;
    if (neighborMassKey != bodyMassKey)
        precedes = neighborMassKey > bodyMassKey;
    else
    {
        const uint neighborTieKey = avbdTieKey(neighbor);
        if (neighborTieKey != bodyTieKey)
            precedes = neighborTieKey > bodyTieKey;
    }
    return (neighbor & AvbdNeighborIndexMask) |
           (precedes ? AvbdNeighborPrecedesBit : 0u) |
           (neighborMassKey > bodyMassKey + 256u ? AvbdNeighborLighterBit : 0u);
}

void siftAvbdNeighborRows(uint first, uint node, uint count)
{
    const uint2 item = uint2(graphRecords[first + node].z, graphRecords[first + node].w);
    while (node < count / 2u)
    {
        uint child = 2u * node + 1u;
        uint2 childValue = uint2(graphRecords[first + child].z, graphRecords[first + child].w);
        if (child + 1u < count)
        {
            const uint2 right = uint2(graphRecords[first + child + 1u].z, graphRecords[first + child + 1u].w);
            if (right.y > childValue.y || (right.y == childValue.y && right.x > childValue.x))
            {
                ++child;
                childValue = right;
            }
        }
        if (item.y > childValue.y || (item.y == childValue.y && item.x >= childValue.x))
            break;
        graphRecords[first + node].z = childValue.x;
        graphRecords[first + node].w = childValue.y;
        node = child;
    }
    graphRecords[first + node].z = item.x;
    graphRecords[first + node].w = item.y;
}

void sortAvbdIncidencesGlobal(uint world, uint blocks, uint body, uint first, uint count)
{
    for (uint i = 0u; i < count; ++i)
        graphRecords[first + i].z = (graphRecords[first + i].x << 2u) | (graphRecords[first + i].y.load() & 3u);
    for (uint node = count / 2u; node > 0u; --node)
        siftAvbdNeighborRows(first, node - 1u, count);
    for (uint end = count; end > 1u; --end)
    {
        const uint2 largest = uint2(graphRecords[first].z, graphRecords[first].w);
        graphRecords[first].z = graphRecords[first + end - 1u].z;
        graphRecords[first].w = graphRecords[first + end - 1u].w;
        graphRecords[first + end - 1u].z = largest.x;
        graphRecords[first + end - 1u].w = largest.y;
        siftAvbdNeighborRows(first, 0u, end - 1u);
    }
    const uint bodyMassKey = avbdMassKey(world, blocks, body);
    const uint bodyTieKey = avbdTieKey(body);
    uint packed = 0u;
    uint previous = AvbdUncolored;
    for (uint i = 0u; i < count; ++i)
    {
        const uint packedRow = graphRecords[first + i].z;
        const uint neighbor = graphRecords[first + i].w;
        graphRecords[first + i].x = packedRow >> 2u;
        graphRecords[first + i].y.store(packedRow & 3u);
        graphRecords[first + i].z = 0u;
        if (neighbor != AvbdUncolored && neighbor != previous)
        {
            const uint edge = packAvbdNeighbor(world, blocks, body, bodyMassKey, bodyTieKey, neighbor);
            if ((edge & AvbdNeighborPrecedesBit) != 0u)
                graphRecords[first + packed++].w = edge;
            previous = neighbor;
        }
    }
    if (packed < count)
        graphRecords[first + packed].w = AvbdUncolored;
    graphRecords[first].z = packed;
}

void compareSwapAvbdIncidence(inout uint2 a, inout uint2 b)
{
    if (b.y < a.y || (b.y == a.y && b.x < a.x))
    {
        const uint2 t = a;
        a = b;
        b = t;
    }
}

uint2 loadAvbdIncidenceEntry(uint first, uint index, uint count)
{
    if (index >= count)
        return uint2(0xffffffffu, AvbdUncolored);
    const uint slot = first + index;
    return uint2((graphRecords[slot].x << 2u) | (graphRecords[slot].y.load() & 3u), graphRecords[slot].w);
}

void writeSortedAvbdIncidence(uint world, uint blocks, uint body, uint bodyMassKey, uint bodyTieKey,
                              uint first, uint index, uint2 entry, inout uint packed, inout uint previous)
{
    const uint slot = first + index;
    graphRecords[slot].x = entry.x >> 2u;
    graphRecords[slot].y.store(entry.x & 3u);
    graphRecords[slot].z = 0u;
    const uint neighbor = entry.y;
    if (neighbor != AvbdUncolored && neighbor != previous)
    {
        const uint edge = packAvbdNeighbor(world, blocks, body, bodyMassKey, bodyTieKey, neighbor);
        if ((edge & AvbdNeighborPrecedesBit) != 0u)
            graphRecords[first + packed++].w = edge;
        previous = neighbor;
    }
}

void sortAvbdIncidencesRegister4(uint world, uint blocks, uint body, uint first, uint count)
{
    uint2 e0 = loadAvbdIncidenceEntry(first, 0u, count);
    if (count == 1u)
    {
        const bool hasNeighbor = e0.y != AvbdUncolored;
        const uint bodyMassKey = hasNeighbor ? avbdMassKey(world, blocks, body) : 0u;
        const uint bodyTieKey = hasNeighbor ? avbdTieKey(body) : 0u;
        uint packed = 0u;
        uint previous = AvbdUncolored;
        writeSortedAvbdIncidence(world, blocks, body, bodyMassKey, bodyTieKey, first, 0u, e0, packed, previous);
        if (packed == 0u)
            graphRecords[first].w = AvbdUncolored;
        graphRecords[first].z = packed;
        return;
    }

    uint2 e1 = loadAvbdIncidenceEntry(first, 1u, count);
    compareSwapAvbdIncidence(e0, e1);
    uint2 e2 = uint2(0xffffffffu, AvbdUncolored);
    uint2 e3 = uint2(0xffffffffu, AvbdUncolored);
    if (count > 2u)
    {
        e2 = loadAvbdIncidenceEntry(first, 2u, count);
        if (count > 3u)
        {
            e3 = loadAvbdIncidenceEntry(first, 3u, count);
            compareSwapAvbdIncidence(e2, e3);
        }
        compareSwapAvbdIncidence(e0, e2);
        if (count > 3u)
            compareSwapAvbdIncidence(e1, e3);
        compareSwapAvbdIncidence(e1, e2);
    }

    const bool hasNeighbors = e0.y != AvbdUncolored;
    const uint bodyMassKey = hasNeighbors ? avbdMassKey(world, blocks, body) : 0u;
    const uint bodyTieKey = hasNeighbors ? avbdTieKey(body) : 0u;
    uint packed = 0u;
    uint previous = AvbdUncolored;
    writeSortedAvbdIncidence(world, blocks, body, bodyMassKey, bodyTieKey, first, 0u, e0, packed, previous);
    writeSortedAvbdIncidence(world, blocks, body, bodyMassKey, bodyTieKey, first, 1u, e1, packed, previous);
    if (count > 2u)
        writeSortedAvbdIncidence(world, blocks, body, bodyMassKey, bodyTieKey, first, 2u, e2, packed, previous);
    if (count > 3u)
        writeSortedAvbdIncidence(world, blocks, body, bodyMassKey, bodyTieKey, first, 3u, e3, packed, previous);
    if (packed < count)
        graphRecords[first + packed].w = AvbdUncolored;
    graphRecords[first].z = packed;
}

void sortAvbdIncidencesLocal(uint world, uint blocks, uint body, uint first, uint count, uint lane)
{
    if (count <= 4u)
    {
        sortAvbdIncidencesRegister4(world, blocks, body, first, count);
        return;
    }
    // Use the same row and span packing as the global sort, keeping the scratch
    // sort buffer in bank-conflict-free shared memory instead of spilling.
    if (count <= 16u)
    {
        for (uint i = 0u; i < count; ++i)
        {
            const uint slot = first + i;
            const uint2 entry = uint2((graphRecords[slot].x << 2u) | (graphRecords[slot].y.load() & 3u),
                                      graphRecords[slot].w);
            uint insertAt = i;
            while (insertAt > 0u)
            {
                const uint2 before = graphLocalSort[insertAt - 1u][lane];
                if (before.y < entry.y || (before.y == entry.y && before.x <= entry.x))
                    break;
                graphLocalSort[insertAt][lane] = before;
                --insertAt;
            }
            graphLocalSort[insertAt][lane] = entry;
        }
    }
    else
    {
        for (uint i = 0u; i < count; ++i)
        {
            const uint slot = first + i;
            graphLocalSort[i][lane] = uint2((graphRecords[slot].x << 2u) | (graphRecords[slot].y.load() & 3u),
                                            graphRecords[slot].w);
        }
        static const uint kShellGaps[5] = {57u, 23u, 10u, 4u, 1u};
        for (uint g = 0u; g < 5u; ++g)
        {
            const uint gap = kShellGaps[g];
            for (uint i = gap; i < count; ++i)
            {
                const uint2 entry = graphLocalSort[i][lane];
                uint j = i;
                while (j >= gap)
                {
                    const uint2 before = graphLocalSort[j - gap][lane];
                    if (before.y < entry.y || (before.y == entry.y && before.x <= entry.x))
                        break;
                    graphLocalSort[j][lane] = before;
                    j -= gap;
                }
                graphLocalSort[j][lane] = entry;
            }
        }
    }
    const bool hasNeighbors = graphLocalSort[0u][lane].y != AvbdUncolored;
    const uint bodyMassKey = hasNeighbors ? avbdMassKey(world, blocks, body) : 0u;
    const uint bodyTieKey = hasNeighbors ? avbdTieKey(body) : 0u;
    uint packed = 0u;
    uint previous = AvbdUncolored;
    for (uint i = 0u; i < count; ++i)
    {
        const uint2 entry = graphLocalSort[i][lane];
        const uint slot = first + i;
        graphRecords[slot].x = entry.x >> 2u;
        graphRecords[slot].y.store(entry.x & 3u);
        graphRecords[slot].z = 0u;
        const uint neighbor = entry.y;
        if (neighbor != AvbdUncolored && neighbor != previous)
        {
            const uint edge = packAvbdNeighbor(world, blocks, body, bodyMassKey, bodyTieKey, neighbor);
            if ((edge & AvbdNeighborPrecedesBit) != 0u)
                graphRecords[first + packed++].w = edge;
            previous = neighbor;
        }
    }
    if (packed < count)
        graphRecords[first + packed].w = AvbdUncolored;
    graphRecords[first].z = packed;
}

uint readAvbdColor<let ReadZ : bool>(uint address)
{
    if (ReadZ)
        return graphRecords[address].z;
    return graphRecords[address].w;
}

uint chooseAvbdColor<let ReadZ : bool>(uint body, uint bodyBase, uint referenceBase)
{
    const uint bodyAddress = bodyBase + body;
    const uint count = graphRecords[bodyAddress].y.load();
    if (count == 0u)
        return AvbdSkipColor;
    const uint first = referenceBase + graphRecords[bodyAddress].x;
    uint claimedColors = 0u;
    uint strictLowerColors = 0u;
    for (uint offset = 0u; offset < count; ++offset)
    {
        const uint packedNeighbor = graphRecords[first + offset].w;
        if (packedNeighbor == AvbdUncolored)
            break;
        const uint neighbor = packedNeighbor & AvbdNeighborIndexMask;
        const uint color = readAvbdColor<ReadZ>(bodyBase + neighbor);
        if (color == AvbdUncolored)
            return AvbdUncolored;
        if (color < AvbdParallelColors)
        {
            claimedColors |= 1u << color;
            if ((packedNeighbor & AvbdNeighborLighterBit) != 0u)
                strictLowerColors |= (2u << color) - 1u;
        }
    }
    const uint mask = (1u << AvbdParallelColors) - 1u;
    const uint strictChoices = (~(claimedColors | strictLowerColors)) & mask;
    const uint choices = strictChoices != 0u ? strictChoices : ((~claimedColors) & mask);
    return choices != 0u ? uint(firstbitlow(choices)) : AvbdParallelColors;
}

uint advanceSharedAvbdColor(uint bodyAddress, uint first, inout uint state)
{
    const uint mask = (1u << AvbdParallelColors) - 1u;
    uint claimedColors = state & 0xfffu;
    uint strictFloor = (state >> 12u) & 0xfu;
    const bool largeLimit = (state & 0x80000000u) != 0u;
    uint cursor = largeLimit ? ((state >> 16u) & 0x7fffu) : ((state >> 16u) & 0x7fu);
    uint limit = (state >> 24u) & 0x7fu;
    if (largeLimit)
    {
        const uint storedPacked = graphRecords[first].z;
        limit = min(storedPacked != 0u ? storedPacked : graphRecords[bodyAddress].y.load(), 0x7fffu);
    }
    for (; cursor < limit; ++cursor)
    {
        const uint packedNeighbor = graphRecords[first + cursor].w;
        if (packedNeighbor == AvbdUncolored)
            break;
        const uint neighbor = packedNeighbor & AvbdNeighborIndexMask;
        const uint color = (graphPackedColors[neighbor >> 2u].load() >> (8u * (neighbor & 3u))) & 0xffu;
        if (color == AvbdByteUncolored)
        {
            state = claimedColors | (strictFloor << 12u) | (cursor << 16u) |
                    (largeLimit ? 0x80000000u : (limit << 24u));
            return AvbdByteUncolored;
        }
        if (color < AvbdParallelColors)
        {
            claimedColors |= 1u << color;
            if ((packedNeighbor & AvbdNeighborLighterBit) != 0u)
                strictFloor = max(strictFloor, color + 1u);
        }
    }
    const uint strictLowerColors = ((1u << strictFloor) - 1u) & mask;
    const uint strictChoices = (~(claimedColors | strictLowerColors)) & mask;
    const uint choices = strictChoices != 0u ? strictChoices : ((~claimedColors) & mask);
    return choices != 0u ? uint(firstbitlow(choices)) : AvbdParallelColors;
}

void writeAvbdColorRange(uint address, uint first, uint normalCount, uint largeHubCount, uint medHubCount = 0u)
{
    graphRecords[address].x = first;
    graphRecords[address].y.store(normalCount);
    graphRecords[address].z = largeHubCount;
    graphRecords[address].w = medHubCount;
}

void includeAvbdDispatch(uint grid, uint groups)
{
    const uint4 dimensions = linearGroupDispatch(groups);
    // Y already indexes the world, so spill additional linear work into Z.
    graphDispatches[grid].groupsX.max(dimensions.x);
    graphDispatches[grid].groupsZ.max(dimensions.y);
}

void initializeAvbdDispatch(uint slot, uint groupsX, uint worlds, uint groupsZ)
{
    graphDispatches[slot].groupsX.store(groupsX);
    graphDispatches[slot].groupsY = worlds;
    graphDispatches[slot].groupsZ.store(groupsZ);
    graphDispatches[slot].reserved = 0u;
}

uint2 readAvbdRowCounts(uint world)
{
    return uint2(graphRowCounts[2u * world].load(), graphRowCounts[2u * world + 1u].load());
}

void prepareAvbdCountDispatch(uint lane, uint worlds, uint2 limits, bool validBodyLayout)
{
    uint rows = 0u;
    for (uint world = lane; validBodyLayout && world < worlds; world += AvbdGraphWidth)
    {
        if (fixedWorldEnabled(world))
        {
            const uint2 counts = readAvbdRowCounts(world);
            if (all(counts <= limits))
                rows = max(rows, counts.x);
        }
    }
    graphScan[0][lane] = rows;
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll]
    for (uint stride = AvbdGraphWidth / 2u; stride != 0u; stride /= 2u)
    {
        if (lane < stride)
            graphScan[0][lane] = max(graphScan[0][lane], graphScan[0][lane + stride]);
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        // Y indexes physical worlds. Spill additional row tiles into Z.
        const uint4 grid = linearDispatch<AvbdGraphWidth>(graphScan[0][0]);
        initializeAvbdDispatch(AvbdCountDispatch, grid.x, worlds, grid.y);
    }
}

uint avbdGraphItem(uint3 id)
{
    return id.z * (LinearDispatchGroupsPerRow * AvbdGraphWidth) + id.x;
}

uint2 avbdGraphWorld(uint world)
{
    const uint blocks = graphSettings[1].y / 6u;
    return uint2(world * (AvbdGraphHeader + blocks + 2u * graphSettings[0].z), blocks);
}

[shader("compute")]
[numthreads(AvbdGraphWidth, 1, 1)]
void clear_avbd_graph(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint world = id.y;
    const uint index = avbdGraphItem(id);
    const uint2 address = avbdGraphWorld(world);
    const uint base = address.x;
    const bool enabled = fixedWorldEnabled(world);
    const uint4 options = graphSettings[1];
    const uint2 limits = graphSettings[0].zw;
    const bool validBodyLayout = options.y % 6u == 0u;
    if (all(group == uint3(0u)))
        prepareAvbdCountDispatch(lane, options.z, limits, validBodyLayout);
    if (world == 0u && index <= AvbdDualDispatch)
        initializeAvbdDispatch(index, 0u, options.z, 1u);
    if (index == 0u)
    {
        const bool invalid = !validBodyLayout || any(readAvbdRowCounts(world) > limits);
        graphPrimalReject[world] = 0u;
        graphRecords[base].x = !enabled ? AvbdUncolored : (invalid ? AvbdGraphInvalid : 0u);
        graphRecords[base].y.store(0u);
        graphRecords[base].z = 0u;
        graphRecords[base].w = 0u;
    }
    if (index < AvbdGraphColors)
        writeAvbdColorRange(base + 1u + index, 0u, 0u, 0u);
    if (enabled && index < address.y)
    {
        const uint bodyRecord = base + AvbdGraphHeader + index;
        graphRecords[bodyRecord].y.store(0u);
        graphRecords[bodyRecord].z = AvbdUncolored;
        graphRecords[bodyRecord].w = AvbdUncolored;
    }
}

[shader("compute")]
[numthreads(AvbdGraphWidth, 1, 1)]
void count_avbd_incidence(uint3 id : SV_DispatchThreadID)
{
    const uint world = id.y;
    const uint row = avbdGraphItem(id);
    const uint base = avbdGraphWorld(world).x;
    const uint rowCount = graphRowCounts[2u * world].load();
    if (graphRecords[base].x != 0u || row >= rowCount)
        return;
    const uint2 limits = graphSettings[0].zw;
    const uint4 options = graphSettings[1];
    const ConstraintRow constraint = graphRows[world * limits.x + row];
    bool valid = constraint.kind <= ContactFrictionRow;
    if ((options.w & AvbdSceneConstraints) != 0u && (constraint.contactDim & AvbdHardRole) != 0u)
        valid = valid && avbdValidJointHistoryRole(constraint, graphSettings[options.z + 3u].yz, options.x);
    if (!valid)
    {
        graphRecords[base].y.or(AvbdGraphInvalid);
        return;
    }
    const uint columnCount = graphRowCounts[2u * world + 1u].load();
    const uint bodyBase = base + AvbdGraphHeader;
    const uint scratch = bodyBase + options.y / 6u + 2u * row;
    uint2 edge;
    uint span;
    if ((options.w & RigidContactColumns) != 0u && isRigidContactColumnRow(constraint))
    {
        // A three-axis contact owns one graph incidence at its normal row.
        // All three rows refer to the same endpoints written by narrowphase row emission.
        const bool triplet = constraint.contactDim == 3u;
        if (constraint.layout.y == 0u || (triplet && constraint.kind == ContactFrictionRow))
        {
            graphRecords[scratch].z = AvbdUncolored;
            return;
        }
        edge = rigidContactEndpoints(graphColumns, graphSettings[0], world,
                                     rigidHardColumnCapacity(graphSettings), constraint.layout.z);
        span = triplet ? 3u : 1u;
    }
    else
    {
        const AvbdRowBodies bodies = graphRowBodies(constraint, world, columnCount, options.y);
        if (!bodies.valid)
        {
            graphRecords[base].y.or(AvbdGraphInvalid);
            return;
        }
        edge = uint2(bodies.first.x, bodies.second.x);
        span = graphTripletSpan(world, row, rowCount, columnCount, limits, options.y, constraint, bodies);
    }
    if (span == 0u || edge.x == AvbdUncolored)
    {
        graphRecords[scratch].z = AvbdUncolored;
        return;
    }
    // A six-DOF block index leaves its high bit available for the three-row span.
    graphRecords[scratch].z = edge.x | (span == 3u ? 0x80000000u : 0u);
    graphRecords[scratch + 1u].z = edge.y;
    graphRecords[bodyBase + edge.x].y.add(1u);
    if (edge.y != AvbdUncolored)
        graphRecords[bodyBase + edge.y].y.add(1u);
}

[shader("compute")]
[numthreads(AvbdColorGroupWidth, 1, 1)]
void scan_avbd_incidence(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint world = group.x;
    const uint2 address = avbdGraphWorld(world);
    const uint worldBase = address.x;
    const uint blocks = avbdGraphBroadcast(address.y, lane);
    const uint bodyBase = worldBase + AvbdGraphHeader;
    const uint rows = graphRowCounts[2u * world].load();
    const bool emptyOrInvalid = lane == 0u && (graphRecords[worldBase].x != 0u || rows == 0u);
    if (avbdGraphBroadcast(uint(emptyOrInvalid), lane) != 0u)
        return;
    if (avbdGraphBroadcast(lane == 0u ? graphRecords[worldBase].y.load() : 0u, lane) != 0u)
    {
        if (lane == 0u)
            graphRecords[worldBase].x = AvbdGraphInvalid;
        return;
    }
    uint running = 0u;
    for (uint tile = 0u; tile < blocks; tile += AvbdColorGroupWidth)
    {
        const uint body = tile + lane;
        const uint count = body < blocks ? graphRecords[bodyBase + body].y.load() : 0u;
        uint prefix = count;
        uint bank = 0u;
        graphScan[0][lane] = prefix;
        GroupMemoryBarrierWithGroupSync();
        for (uint distance = 1u; distance < AvbdColorGroupWidth; distance *= 2u)
        {
            if (lane >= distance)
                prefix += graphScan[bank][lane - distance];
            bank = 1u - bank;
            graphScan[bank][lane] = prefix;
            GroupMemoryBarrierWithGroupSync();
        }
        if (body < blocks)
        {
            graphRecords[bodyBase + body].x = running + prefix - count;
            graphRecords[bodyBase + body].y.store(0u);
        }
        running += graphScan[bank][AvbdColorGroupWidth - 1u];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        graphRecords[worldBase].y.store(running);
        const uint groups = rows / AvbdGraphWidth + uint(rows % AvbdGraphWidth != 0u);
        includeAvbdDispatch(AvbdDualDispatch, groups);
    }
}

[shader("compute")]
[numthreads(AvbdGraphWidth, 1, 1)]
void scatter_avbd_incidence(uint3 id : SV_DispatchThreadID)
{
    const uint world = id.y;
    const uint row = avbdGraphItem(id);
    const uint2 address = avbdGraphWorld(world);
    const uint rowCount = graphRowCounts[2u * world].load();
    if (graphRecords[address.x].x != 0u || row >= rowCount)
        return;
    const uint bodyBase = address.x + AvbdGraphHeader;
    const uint referenceBase = bodyBase + address.y;
    const uint scratch = referenceBase + 2u * row;
    const uint packed = graphRecords[scratch].z;
    if (packed == AvbdUncolored)
        return;
    const uint span = 1u + 2u * (packed >> 31u);
    const uint first = packed & 0x7fffffffu;
    const uint second = graphRecords[scratch + 1u].z;
    scatterAvbdIncidence(bodyBase, referenceBase, row, span, first, second);
    scatterAvbdIncidence(bodyBase, referenceBase, row, span, second, first);
}

[shader("compute")]
[numthreads(AvbdSortGroupWidth, 1, 1)]
void sort_avbd_incidence(uint3 id : SV_DispatchThreadID, uint lane : SV_GroupIndex)
{
    const uint world = id.y;
    const uint2 address = avbdGraphWorld(world);
    const uint blocks = address.y;
    const uint body = id.z * (LinearDispatchGroupsPerRow * AvbdSortGroupWidth) + id.x;
    if (world >= graphSettings[1].z || body >= blocks || graphRecords[address.x].x != 0u)
        return;
    const uint bodyRecord = address.x + AvbdGraphHeader + body;
    const uint count = graphRecords[bodyRecord].y.load();
    if (count == 0u)
        return;
    const uint first = address.x + AvbdGraphHeader + blocks + graphRecords[bodyRecord].x;
    if (count <= AvbdLocalSortLimit)
        sortAvbdIncidencesLocal(world, blocks, body, first, count, lane);
    else
        sortAvbdIncidencesGlobal(world, blocks, body, first, count);
}

void avbdPackOverflowComponents(uint worldBase, uint bodyBase, uint schedule, uint count);

void colorAvbdSingleWorldCore<let Pack : bool, let WordsPerThread : uint>(uint world, uint lane)
{
    const uint2 address = avbdGraphWorld(world);
    const uint worldBase = address.x;
    const uint blocks = address.y;
    const bool emptyOrInvalid = lane == 0u &&
        (graphRecords[worldBase].x != 0u || graphRecords[worldBase].y.load() == 0u);
    if (blocks == 0u || avbdColorBroadcast(uint(emptyOrInvalid), lane) != 0u)
        return;

    const uint bodyBase = worldBase + AvbdGraphHeader;
    const uint referenceBase = bodyBase + blocks;
    const uint wordCount = (blocks + 3u) / 4u;
    const uint tiles = (wordCount + AvbdColorGroupWidth - 1u) / AvbdColorGroupWidth;
    uint localPacked[WordsPerThread];
    uint localTiers[WordsPerThread];
    uint localFirst[WordsPerThread][4];
    uint localState[WordsPerThread][4];
    bool anyUncolored = false;
    if (lane < 3u)
        graphColorRemaining[lane].store(0u);
    if (Pack)
    {
        if (lane < AvbdGraphColors)
            graphColorCursor[lane].store(0u);
        if (lane < AvbdParallelColors)
        {
            graphHubCursor[lane].store(0u);
            graphMedHubCursor[lane].store(0u);
        }
    }
    [ForceUnroll]
    for (uint t = 0u; t < WordsPerThread; ++t)
    {
        const uint wordIdx = t * AvbdColorGroupWidth + lane;
        uint initWord = 0u;
        uint tierWord = 0u;
        [ForceUnroll]
        for (uint sub = 0u; sub < 4u; ++sub)
        {
            localFirst[t][sub] = 0u;
            localState[t][sub] = 0u;
        }
        if (t < tiles && wordIdx < wordCount)
        {
            [ForceUnroll]
            for (uint sub = 0u; sub < 4u; ++sub)
            {
                const uint body = 4u * wordIdx + sub;
                uint initByte = 0u;
                if (body < blocks)
                {
                    const uint bodyRecord = bodyBase + body;
                    const uint deg = graphRecords[bodyRecord].y.load();
                    if (deg == 0u)
                    {
                        initByte = AvbdByteSkip;
                    }
                    else
                    {
                        const uint tier = deg > AvbdLargeHubDegreeThreshold
                                              ? 2u
                                              : (deg > AvbdHubDegreeThreshold ? 1u : 0u);
                        tierWord |= tier << (2u * sub);
                        const uint first = referenceBase + graphRecords[bodyRecord].x;
                        localFirst[t][sub] = first;
                        const uint firstEdge = graphRecords[first].w;
                        if (firstEdge == AvbdUncolored)
                        {
                            initByte = 0u;
                        }
                        else
                        {
                            initByte = AvbdByteUncolored;
                            anyUncolored = true;
                            const uint storedPacked = graphRecords[first].z;
                            const uint limit = storedPacked != 0u ? storedPacked : deg;
                            localState[t][sub] = limit < 128u ? (limit << 24u) : 0x80000000u;
                        }
                    }
                }
                initWord |= initByte << (8u * sub);
            }
            graphPackedColors[wordIdx].store(initWord);
        }
        localPacked[t] = initWord;
        localTiers[t] = tierWord;
    }
    GroupMemoryBarrierWithGroupSync();
    if (anyUncolored)
        graphColorRemaining[0].store(1u);
    GroupMemoryBarrierWithGroupSync();
#ifdef INX_SHADER_TARGET_WGSL
    if (avbdColorBroadcast(lane == 0u ? graphColorRemaining[0].load() : 0u, lane) != 0u)
#else
    if (graphColorRemaining[0].load() != 0u)
#endif
    {
        for (uint round = 1u; round < 32u; ++round)
        {
            const uint curBank = round % 3u;
            const uint nextBank = (round + 1u) % 3u;
            bool stillUncolored = false;
            [ForceUnroll]
            for (uint t = 0u; t < WordsPerThread; ++t)
            {
                const uint wordIdx = t * AvbdColorGroupWidth + lane;
                if (t < tiles && wordIdx < wordCount)
                {
                    const uint word = localPacked[t];
                    uint updatedWord = 0u;
                    [ForceUnroll]
                    for (uint sub = 0u; sub < 4u; ++sub)
                    {
                        uint c = (word >> (8u * sub)) & 0xffu;
                        if (c == AvbdByteUncolored)
                        {
                            uint st = localState[t][sub];
                            c = advanceSharedAvbdColor(bodyBase + 4u * wordIdx + sub, localFirst[t][sub], st);
                            localState[t][sub] = st;
                            if (c == AvbdByteUncolored)
                                stillUncolored = true;
                        }
                        updatedWord |= c << (8u * sub);
                    }
                    if (updatedWord != word)
                    {
                        localPacked[t] = updatedWord;
                        graphPackedColors[wordIdx].store(updatedWord);
                    }
                }
            }
            if (stillUncolored)
                graphColorRemaining[curBank].store(1u);
            if (lane == 0u)
                graphColorRemaining[nextBank].store(0u);
            GroupMemoryBarrierWithGroupSync();
#ifdef INX_SHADER_TARGET_WGSL
            if (avbdColorBroadcast(lane == 0u ? graphColorRemaining[curBank].load() : 0u, lane) == 0u)
                break;
#else
            if (graphColorRemaining[curBank].load() == 0u)
                break;
#endif
        }
    }

    if (!Pack)
    {
        [ForceUnroll]
        for (uint t = 0u; t < WordsPerThread; ++t)
        {
            const uint wordIdx = t * AvbdColorGroupWidth + lane;
            if (t < tiles && wordIdx < wordCount)
            {
                const uint word = localPacked[t];
                [ForceUnroll]
                for (uint sub = 0u; sub < 4u; ++sub)
                {
                    const uint body = 4u * wordIdx + sub;
                    if (body < blocks)
                    {
                        const uint c = (word >> (8u * sub)) & 0xffu;
                        graphRecords[bodyBase + body].z = c == AvbdByteUncolored ? AvbdUncolored : c;
                    }
                }
            }
        }
        return;
    }

    [ForceUnroll]
    for (uint t = 0u; t < WordsPerThread; ++t)
    {
        const uint wordIdx = t * AvbdColorGroupWidth + lane;
        if (t < tiles && wordIdx < wordCount)
        {
            const uint word = localPacked[t];
            const uint tierWord = localTiers[t];
            uint finalWord = 0u;
            [ForceUnroll]
            for (uint sub = 0u; sub < 4u; ++sub)
            {
                const uint body = 4u * wordIdx + sub;
                uint finalColor = AvbdSkipColor;
                uint slot = 0u;
                if (body < blocks)
                {
                    const uint rawByte = (word >> (8u * sub)) & 0xffu;
                    finalColor = rawByte == AvbdByteSkip ? AvbdSkipColor : min(rawByte, AvbdParallelColors);
                    graphRecords[bodyBase + body].z = finalColor;
                    if (finalColor < AvbdParallelColors)
                    {
                        const uint tier = (tierWord >> (2u * sub)) & 3u;
                        if (tier == 2u)
                            slot = graphHubCursor[finalColor].add(1u);
                        else if (tier == 1u)
                            slot = graphMedHubCursor[finalColor].add(1u);
                        else
                            slot = graphColorCursor[finalColor].add(1u);
                    }
                    else if (finalColor == AvbdParallelColors)
                    {
                        slot = graphColorCursor[AvbdParallelColors].add(1u);
                        if (slot < AvbdGraphWidth)
                            graphOverflowBodies[slot] = body;
                    }
                }
                localState[t][sub] = slot;
                finalWord |= finalColor << (8u * sub);
            }
            localPacked[t] = finalWord;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (lane == 0u)
    {
        uint first = 0u;
        uint usedColors = 0u;
        uint overflowCount = 0u;
        for (uint color = 0u; color < AvbdGraphColors; ++color)
        {
            const uint normalCount = graphColorCursor[color].exchange(0u);
            const uint largeHubCount = color < AvbdParallelColors ? graphHubCursor[color].exchange(0u) : 0u;
            const uint medHubCount = color < AvbdParallelColors ? graphMedHubCursor[color].exchange(0u) : 0u;
            const uint totalCount = normalCount + largeHubCount + medHubCount;
            graphRangeFirst[color] = first;
            if (color < AvbdParallelColors)
            {
                graphRangeLargeHub[color] = largeHubCount;
                graphRangeMedHub[color] = medHubCount;
            }
            else
            {
                overflowCount = normalCount;
            }
            writeAvbdColorRange(worldBase + 1u + color, first, normalCount, largeHubCount, medHubCount);
            if (color < AvbdParallelColors)
            {
                const uint medGroups = (medHubCount + AvbdHubsPerContactGroup - 1u) / AvbdHubsPerContactGroup;
                const uint ordGroups = (normalCount + AvbdBodiesPerContactGroup - 1u) / AvbdBodiesPerContactGroup;
                includeAvbdDispatch(color, largeHubCount + medGroups + ordGroups);
                if (totalCount != 0u)
                    usedColors = color + 1u;
            }
            first += totalCount;
        }
        graphRecords[worldBase].z = usedColors;
        graphRecords[worldBase].w = overflowCount;
        graphOverflowCount = overflowCount;
    }
#ifdef INX_SHADER_TARGET_WGSL
    const uint overflow = workgroupUniformLoad(graphOverflowCount);
#else
    GroupMemoryBarrierWithGroupSync();
    const uint overflow = graphOverflowCount;
#endif

    [ForceUnroll]
    for (uint t = 0u; t < WordsPerThread; ++t)
    {
        const uint wordIdx = t * AvbdColorGroupWidth + lane;
        if (t < tiles && wordIdx < wordCount)
        {
            const uint finalWord = localPacked[t];
            const uint tierWord = localTiers[t];
            [ForceUnroll]
            for (uint sub = 0u; sub < 4u; ++sub)
            {
                const uint body = 4u * wordIdx + sub;
                if (body < blocks)
                {
                    const uint finalColor = (finalWord >> (8u * sub)) & 0xffu;
                    if (finalColor < AvbdParallelColors)
                    {
                        const uint tier = (tierWord >> (2u * sub)) & 3u;
                        const uint largeCount = graphRangeLargeHub[finalColor];
                        const uint tierOffset =
                            tier == 2u ? 0u : (tier == 1u ? largeCount : (largeCount + graphRangeMedHub[finalColor]));
                        const uint dst = graphRangeFirst[finalColor] + tierOffset + localState[t][sub];
                        graphRecords[bodyBase + dst].w = body;
                    }
                }
            }
        }
    }
    if (overflow == 0u)
        return;

    const uint4 options = graphSettings[1];
    const uint schedule = avbdOverflowScheduleBase(blocks, graphSettings[0].z, options.z, world);
    [ForceUnroll]
    for (uint t = 0u; t < WordsPerThread; ++t)
    {
        const uint wordIdx = t * AvbdColorGroupWidth + lane;
        if (t < tiles && wordIdx < wordCount)
        {
            const uint finalWord = localPacked[t];
            [ForceUnroll]
            for (uint sub = 0u; sub < 4u; ++sub)
            {
                const uint body = 4u * wordIdx + sub;
                if (body < blocks)
                {
                    const bool isOv = ((finalWord >> (8u * sub)) & 0xffu) == AvbdParallelColors;
                    graphRecords[schedule + body].y.store(isOv ? body : AvbdUncolored);
                    if (isOv)
                        graphRecords[schedule + body].x = AvbdUncolored;
                }
            }
        }
    }
    syncAvbdGroupStorage();

    if (overflow > AvbdGraphWidth)
    {
        if (lane == 0u)
        {
            uint slot = graphRangeFirst[AvbdParallelColors];
            for (uint body = 0u; body < blocks; ++body)
                if (graphRecords[bodyBase + body].z == AvbdParallelColors)
                    graphRecords[bodyBase + slot++].w = body;
        }
    }
    else if (lane < overflow)
    {
        const uint body = graphOverflowBodies[lane];
        uint rank = 0u;
        for (uint i = 0u; i < overflow; ++i)
            rank += uint(graphOverflowBodies[i] < body);
        graphRecords[bodyBase + graphRangeFirst[AvbdParallelColors] + rank].w = body;
    }

    [ForceUnroll]
    for (uint t = 0u; t < WordsPerThread; ++t)
    {
        const uint wordIdx = t * AvbdColorGroupWidth + lane;
        if (t < tiles && wordIdx < wordCount)
        {
            const uint finalWord = localPacked[t];
            [ForceUnroll]
            for (uint sub = 0u; sub < 4u; ++sub)
            {
                const uint body = 4u * wordIdx + sub;
                if (body < blocks && ((finalWord >> (8u * sub)) & 0xffu) == AvbdParallelColors)
                {
                    const uint first = localFirst[t][sub];
                    const uint count = graphRecords[bodyBase + body].y.load();
                    for (uint i = 0u; i < count; ++i)
                    {
                        const uint edge = graphRecords[first + i].w;
                        if (edge == AvbdUncolored)
                            break;
                        const uint other = edge & AvbdNeighborIndexMask;
                        if (graphRecords[schedule + other].y.load() != AvbdUncolored)
                            avbdLinkOverflow(schedule, body, other);
                    }
                }
            }
        }
    }
    syncAvbdGroupStorage();
    if (lane == 0u)
        avbdPackOverflowComponents(worldBase, bodyBase, schedule, overflow);
}

// Single-workgroup shared-memory Jones-Plassmann coloring for worlds up to 8,192 bodies.
[shader("compute")]
[numthreads(AvbdColorGroupWidth, 1, 1)]
void color_avbd_single_world(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    colorAvbdSingleWorldCore<false, AvbdColorWordsPerThread>(group.x, lane);
}

[shader("compute")]
[numthreads(AvbdColorGroupWidth, 1, 1)]
void color_and_pack_avbd_single_world(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    colorAvbdSingleWorldCore<true, AvbdColorWordsPerThread>(group.x, lane);
}

[shader("compute")]
[numthreads(AvbdColorGroupWidth, 1, 1)]
void color_and_pack_avbd_single_tile(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    colorAvbdSingleWorldCore<true, 1u>(group.x, lane);
}

// Multi-workgroup fallback for worlds exceeding 8,192 independent bodies.
void avbdColorRound<let ReadZ : bool>(uint3 id)
{
    const uint world = id.y;
    const uint2 address = avbdGraphWorld(world);
    const uint body = avbdGraphItem(id);
    if (body >= address.y || graphRecords[address.x].x != 0u)
        return;
    const uint bodyBase = address.x + AvbdGraphHeader;
    const uint record = bodyBase + body;
    uint color = readAvbdColor<ReadZ>(record);
    if (color == AvbdUncolored)
    {
        color = chooseAvbdColor<ReadZ>(body, bodyBase, bodyBase + address.y);
        if (color == AvbdUncolored)
            return;
    }
    else if (readAvbdColor<!ReadZ>(record) != AvbdUncolored)
        return;

    if (ReadZ)
        graphRecords[record].w = color;
    else
        graphRecords[record].z = color;
}

[shader("compute")]
[numthreads(AvbdGraphWidth, 1, 1)]
void color_avbd_to_w(uint3 id : SV_DispatchThreadID)
{
    avbdColorRound<true>(id);
}

[shader("compute")]
[numthreads(AvbdGraphWidth, 1, 1)]
void color_avbd_to_z(uint3 id : SV_DispatchThreadID)
{
    avbdColorRound<false>(id);
}

uint avbdFindOverflowRoot(uint schedule, uint body)
{
    uint parent = graphRecords[schedule + body].y.load();
    while (parent != body)
    {
        const uint ancestor = graphRecords[schedule + parent].y.load();
        if (ancestor < parent)
            graphRecords[schedule + body].y.min(ancestor);
        body = parent;
        parent = ancestor;
    }
    return body;
}

void avbdLinkOverflow(uint schedule, uint body, uint other)
{
    while (true)
    {
        const uint a = avbdFindOverflowRoot(schedule, body);
        const uint b = avbdFindOverflowRoot(schedule, other);
        if (a == b)
            return;
        const uint high = max(a, b);
        if (graphRecords[schedule + high].y.compareExchange(high, min(a, b)) == high)
            return;
    }
}

void avbdPackOverflowComponents(uint worldBase, uint bodyBase, uint schedule, uint count)
{
    const uint range = worldBase + 1u + AvbdParallelColors;
    const uint first = bodyBase + graphRecords[range].x;
    // Parents always point to smaller indices. The packed overflow bodies
    // are ascending, so each parent has already been compressed on this scan.
    for (uint i = 0u; i < count; ++i)
    {
        const uint body = graphRecords[first + i].w;
        const uint parent = graphRecords[schedule + body].y.load();
        if (parent != body)
            graphRecords[schedule + body].y.store(graphRecords[schedule + parent].y.load());
    }
    // Prepending from the back retains the former Gauss–Seidel order within
    // each component. Compact the root list in the consumed portion of the range.
    for (uint i = count; i != 0u; --i)
    {
        const uint body = graphRecords[first + i - 1u].w;
        const uint root = graphRecords[schedule + body].y.load();
        if (root != body)
        {
            graphRecords[schedule + body].x = graphRecords[schedule + root].x;
            graphRecords[schedule + root].x = body;
        }
    }
    uint components = 0u;
    for (uint i = 0u; i < count; ++i)
    {
        const uint body = graphRecords[first + i].w;
        if (graphRecords[schedule + body].y.load() == body)
            graphRecords[first + components++].w = body;
    }
    graphRecords[range].y.store(components);
    includeAvbdDispatch(AvbdParallelColors, components);
}

void packAvbdWorldGraph(uint world, uint blocks, uint worldBase, uint bodyBase, uint lane)
{
    const uint4 options = graphSettings[1];
    const uint schedule = avbdOverflowScheduleBase(blocks, graphSettings[0].z, options.z, world);
    if (lane < AvbdGraphColors)
        graphColorCursor[lane].store(0u);
    if (lane < AvbdParallelColors)
    {
        graphHubCursor[lane].store(0u);
        graphMedHubCursor[lane].store(0u);
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint body = lane; body < blocks; body += AvbdColorGroupWidth)
    {
        const uint record = bodyBase + body;
        const uint rawColor = graphRecords[record].z;
        const uint degree = graphRecords[record].y.load();
        const bool overflow = degree != 0u && rawColor >= AvbdParallelColors && rawColor != AvbdSkipColor;
        graphRecords[schedule + body].y.store(overflow ? body : AvbdUncolored);
        if (rawColor == AvbdSkipColor || degree == 0u)
        {
            graphRecords[record].z = AvbdSkipColor;
            continue;
        }
        const uint color = min(rawColor, AvbdParallelColors);
        const bool isLargeHub = color < AvbdParallelColors && degree > AvbdLargeHubDegreeThreshold;
        const bool isMedHub = color < AvbdParallelColors && !isLargeHub && degree > AvbdHubDegreeThreshold;
        graphRecords[record].z = color | (isLargeHub ? 0x80000000u : (isMedHub ? 0x40000000u : 0u));
        if (isLargeHub)
            graphHubCursor[color].add(1u);
        else if (isMedHub)
            graphMedHubCursor[color].add(1u);
        else
        {
            const uint slot = graphColorCursor[color].add(1u);
            if (overflow)
            {
                graphRecords[schedule + body].x = AvbdUncolored;
                if (slot < AvbdGraphWidth)
                    graphOverflowBodies[slot] = body;
            }
        }
    }
    syncAvbdGroupStorage();
    if (lane == 0u)
    {
        uint first = 0u;
        uint usedColors = 0u;
        for (uint color = 0u; color < AvbdGraphColors; ++color)
        {
            const uint normalCount = graphColorCursor[color].exchange(0u);
            const uint largeHubCount = color < AvbdParallelColors ? graphHubCursor[color].exchange(0u) : 0u;
            const uint medHubCount = color < AvbdParallelColors ? graphMedHubCursor[color].exchange(0u) : 0u;
            const uint totalCount = normalCount + largeHubCount + medHubCount;
            graphRangeFirst[color] = first;
            if (color < AvbdParallelColors)
            {
                graphRangeLargeHub[color] = largeHubCount;
                graphRangeMedHub[color] = medHubCount;
            }
            writeAvbdColorRange(worldBase + 1u + color, first, normalCount, largeHubCount, medHubCount);
            const uint medGroups = (medHubCount + AvbdHubsPerContactGroup - 1u) / AvbdHubsPerContactGroup;
            const uint parallelGroups =
                largeHubCount + medGroups + (normalCount + AvbdBodiesPerContactGroup - 1u) / AvbdBodiesPerContactGroup;
            if (color < AvbdParallelColors)
                includeAvbdDispatch(color, parallelGroups);
            if (color < AvbdParallelColors && totalCount != 0u)
                usedColors = color + 1u;
            first += totalCount;
        }
        graphRecords[worldBase].z = usedColors;
        graphRecords[worldBase].w = graphRecords[worldBase + 1u + AvbdParallelColors].y.load();
        // Compact large overflow sets before the parallel scatter removes the hub tags.
        if (graphRecords[worldBase].w > AvbdGraphWidth)
        {
            uint slot = graphRangeFirst[AvbdParallelColors];
            for (uint body = 0u; body < blocks; ++body)
                if (graphRecords[bodyBase + body].z == AvbdParallelColors)
                    graphRecords[bodyBase + slot++].w = body;
        }
    }
    syncAvbdGroupStorage();
    for (uint body = lane; body < blocks; body += AvbdColorGroupWidth)
    {
        const uint taggedColor = graphRecords[bodyBase + body].z;
        const bool isLargeHub = (taggedColor & 0x80000000u) != 0u;
        const bool isMedHub = (taggedColor & 0x40000000u) != 0u;
        const uint color = taggedColor & 0x3fffffffu;
        graphRecords[bodyBase + body].z = color;
        if (color < AvbdParallelColors)
        {
            const uint baseFirst = graphRangeFirst[color];
            const uint largeCount = graphRangeLargeHub[color];
            const uint slot = isLargeHub
                ? (baseFirst + graphHubCursor[color].add(1u))
                : (isMedHub
                    ? (baseFirst + largeCount + graphMedHubCursor[color].add(1u))
                    : (baseFirst + largeCount + graphRangeMedHub[color] + graphColorCursor[color].add(1u)));
            graphRecords[bodyBase + slot].w = body;
        }
        else if (color == AvbdParallelColors)
        {
            const uint record = bodyBase + body;
            const uint first = bodyBase + blocks + graphRecords[record].x;
            const uint count = graphRecords[record].y.load();
            // The coloring adjacency contains one directed copy of each edge.
            for (uint i = 0u; i < count; ++i)
            {
                const uint edge = graphRecords[first + i].w;
                if (edge == AvbdUncolored)
                    break;
                const uint other = edge & AvbdNeighborIndexMask;
                if (graphRecords[schedule + other].y.load() != AvbdUncolored)
                    avbdLinkOverflow(schedule, body, other);
            }
        }
    }
    const uint overflow = graphRecords[worldBase].w;
    if (overflow <= AvbdGraphWidth && lane < overflow)
    {
        // Establish ascending body order regardless of atomic arrival order.
        const uint body = graphOverflowBodies[lane];
        uint rank = 0u;
        for (uint i = 0u; i < overflow; ++i)
            rank += uint(graphOverflowBodies[i] < body);
        graphRecords[bodyBase + graphRangeFirst[AvbdParallelColors] + rank].w = body;
    }
    if (overflow != 0u)
    {
        syncAvbdGroupStorage();
        if (lane == 0u)
            avbdPackOverflowComponents(worldBase, bodyBase, schedule, overflow);
    }
}

[shader("compute")]
[numthreads(AvbdColorGroupWidth, 1, 1)]
void pack_avbd_graph(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint2 address = avbdGraphWorld(group.x);
    const uint worldBase = address.x;
    const uint blocks = address.y;
    const bool emptyOrInvalid = lane == 0u &&
        (graphRecords[worldBase].x != 0u || graphRecords[worldBase].y.load() == 0u);
    if (blocks == 0u || avbdColorBroadcast(uint(emptyOrInvalid), lane) != 0u)
        return;
    packAvbdWorldGraph(group.x, blocks, worldBase, worldBase + AvbdGraphHeader, lane);
}
