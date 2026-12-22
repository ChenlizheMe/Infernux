// SPDX-FileCopyrightText: 2025 The Newton Developers
// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "constraint_data.slang"
#include "constraint_rigid_columns.slang"
#include "linear_dispatch.slang"

[[vk::binding(0, 0)]] StructuredBuffer<uint4> settings;
[[vk::binding(2, 0)]] StructuredBuffer<uint> rowCounts;
[[vk::binding(3, 0)]] StructuredBuffer<ConstraintRow> rows;
[[vk::binding(4, 0)]] StructuredBuffer<ConstraintColumn> columns;
// Per-world offsets, including the end, followed by one counting/scatter cursor per DOF.
[[vk::binding(23, 0)]] RWStructuredBuffer<Atomic<uint>> transposeAddress;
[[vk::binding(24, 0)]] RWStructuredBuffer<TransposedConstraint> transposeEntries;
[[vk::binding(25, 0)]] RWStructuredBuffer<ConstraintColumn> tapeColumns;

uint transposeOffsetBase(uint world, uint dofs)
{
    return world * (2 * dofs + 1);
}

uint transposeCursorBase(uint world, uint dofs)
{
    return transposeOffsetBase(world, dofs) + dofs + 1;
}

static const uint TapeWidth = 64u;
groupshared uint tapePrefix[2][TapeWidth];

[shader("compute")]
[numthreads(TapeWidth, 1, 1)]
void capture_rigid_contact_columns(uint3 id : SV_DispatchThreadID)
{
    const uint index = linearWorkIndex<TapeWidth>(id);
    const uint4 limits = settings[0];
    const uint world = index / limits.z;
    if (world >= settings[1].z)
        return;
    const uint row = index % limits.z;
    const uint count = rowCounts[2u * world];
    if (row >= count || count > limits.z || rowCounts[2u * world + 1u] > limits.w)
        return;
    const ConstraintRow record = rows[index];
    const ConstraintColumnSpan span = constraintColumnSpan(columns, settings, true, world, record);
    const uint base = world * limits.w + record.layout.x;
    for (uint i = 0u; i < record.layout.y; ++i)
        tapeColumns[base + i] = readConstraintColumn(columns, span, true, i);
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

[shader("compute")]
[numthreads(TapeWidth, 1, 1)]
void clear_tape_transpose(uint3 id : SV_DispatchThreadID)
{
    const uint index = linearWorkIndex<TapeWidth>(id);
    if (index < (2u * settings[1].y + 1u) * settings[1].z)
        transposeAddress[index].store(0u);
    if (index < settings[0].w * settings[1].z)
        transposeEntries[index] = {0u, 0.0};
}

void distributeTapeTranspose<let Scatter : bool>(uint3 id)
{
    const uint index = linearWorkIndex<TapeWidth>(id);
    const uint limit = settings[0].z;
    const uint world = index / limit;
    if (world >= settings[1].z)
        return;
    const uint rowsInWorld = rowCounts[2u * world];
    const uint columnsInWorld = rowCounts[2u * world + 1u];
    const uint row = index % limit;
    if (rowsInWorld > limit || columnsInWorld > settings[0].w || row >= rowsInWorld)
        return;

    const uint cursorBase = transposeCursorBase(world, settings[1].y);
    const uint entryBase = world * settings[0].w;
    const uint4 span = rows[world * limit + row].layout;
    for (uint i = 0u; i < span.y; ++i)
    {
        const ConstraintColumn column = columns[entryBase + span.x + i];
        if (column.value != 0.0)
        {
            const uint index = transposeAddress[cursorBase + column.dof].add(1u);
            if (Scatter)
                transposeEntries[entryBase + index] = {row, column.value};
        }
    }
}

[shader("compute")]
[numthreads(TapeWidth, 1, 1)]
void count_tape_transpose(uint3 id : SV_DispatchThreadID)
{
    distributeTapeTranspose<false>(id);
}

[shader("compute")]
[numthreads(TapeWidth, 1, 1)]
void prefix_tape_transpose(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint world = linearWorkIndex<1>(group);
    // The last rectangular dispatch tile can extend beyond the recorded worlds.
    uint dofs = world < settings[1].z ? settings[1].y : 0u;
#ifdef INX_SHADER_TARGET_WGSL
    if (lane == 0u)
        tapePrefix[0][0] = dofs;
    dofs = workgroupUniformLoad(tapePrefix[0][0]);
#endif
    if (dofs == 0u)
        return;
    const uint offsets = transposeOffsetBase(world, dofs);
    const uint cursors = transposeCursorBase(world, dofs);
    uint total = 0u;
    for (uint first = 0u; first < dofs; first += TapeWidth)
    {
        const uint dof = first + lane;
        const uint count = dof < dofs ? transposeAddress[cursors + dof].load() : 0u;
        uint bank = 0u;
        tapePrefix[bank][lane] = count;
        GroupMemoryBarrierWithGroupSync();
        for (uint stride = 1u; stride < TapeWidth; stride *= 2u)
        {
            const uint earlier = lane < stride ? 0u : tapePrefix[bank][lane - stride];
            tapePrefix[1u - bank][lane] = tapePrefix[bank][lane] + earlier;
            GroupMemoryBarrierWithGroupSync();
            bank = 1u - bank;
        }
        const uint start = total + tapePrefix[bank][lane] - count;
        total += tapePrefix[bank][TapeWidth - 1u];
        GroupMemoryBarrierWithGroupSync();
        if (dof < dofs)
        {
            transposeAddress[offsets + dof].store(start);
            transposeAddress[cursors + dof].store(start);
        }
    }
    if (lane == 0u)
        transposeAddress[offsets + dofs].store(total);
}

[shader("compute")]
[numthreads(TapeWidth, 1, 1)]
void scatter_tape_transpose(uint3 id : SV_DispatchThreadID)
{
    distributeTapeTranspose<true>(id);
}

[shader("compute")]
[numthreads(TapeWidth, 1, 1)]
void sort_tape_transpose(uint3 id : SV_DispatchThreadID)
{
    const uint index = linearWorkIndex<TapeWidth>(id);
    const uint dofs = settings[1].y;
    if (index >= dofs * settings[1].z)
        return;
    const uint world = index / dofs;
    const uint offset = transposeOffsetBase(world, dofs) + index % dofs;
    const uint base = world * settings[0].w;
    sortTransposeEntries(base + transposeAddress[offset].load(), base + transposeAddress[offset + 1u].load());
}
