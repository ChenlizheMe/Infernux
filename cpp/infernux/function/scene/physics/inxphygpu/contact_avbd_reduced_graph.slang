// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "contact_avbd_reduced_data.slang"
#include "contact_step_status.slang"

[shader("compute")]
[numthreads(1, 1, 1)]
void avbd_reduced_check_step(uint3 group : SV_GroupID)
{
    const uint world = group.y;
    if (world >= reducedSettings[1].z ||
        reducedTopology[reducedStatusAddress(world)].load() == NoIndex)
        return;
    const uint4 limits = reducedSettings[0];
    const bool overflow = reducedCounts[2u * world] > limits.z ||
                          reducedCounts[2u * world + 1u] > limits.w;
    const uint failure = contactStepFailure(
        reducedCandidateCounts[world] > contactStepLimits(reducedSettings).x,
        reducedContactCounts[world] > limits.y, overflow, false, reducedNarrowphaseStatus[world]);
    reducedStepStatus[world] |= failure;
    if (reducedStepStatus[world] != 0u)
    {
        reducedTopology[reducedStatusAddress(world)].or(ReducedAvbdPriorRejected);
        return;
    }
    const uint rows = reducedCounts[2u * world];
    const uint groups = rows / 64u + uint(rows % 64u != 0u);
    reducedRowDispatch[0].max(min(groups, 65535u));
    reducedRowDispatch[2].max(groups / 65535u + uint(groups % 65535u != 0u));
}

uint reducedFindIsland(uint base, uint joint)
{
    uint parent = reducedTopology[reducedIslandParentAddress(base, joint)].load();
    while (parent != joint)
    {
        const uint ancestor = reducedTopology[reducedIslandParentAddress(base, parent)].load();
        if (ancestor < parent)
            reducedTopology[reducedIslandParentAddress(base, joint)].min(ancestor);
        joint = parent;
        parent = ancestor;
    }
    return joint;
}

void reducedJoinIslands(uint base, uint first, uint second)
{
    while (true)
    {
        const uint a = reducedFindIsland(base, first);
        const uint b = reducedFindIsland(base, second);
        if (a == b)
            return;
        const uint high = max(a, b);
        if (reducedTopology[reducedIslandParentAddress(base, high)].compareExchange(high, min(a, b)) == high)
            return;
    }
}

// Coulomb projection reads the normal and both tangent axes, even if a
// coordinate has a zero coefficient on one of them.
void reducedJoinContactAxes(uint base, uint world, uint normalIndex, uint columns, uint dofs)
{
    const uint rowBase = world * reducedSettings[0].z + normalIndex;
    const uint columnBase = world * reducedSettings[0].w;
    uint first = NoIndex;
    for (uint axis = 0u; axis < 3u; ++axis)
    {
        const ConstraintRow row = reducedRows[rowBase + axis];
        if (row.layout.y == 0u || row.layout.x >= columns)
            continue;
        const uint dof = reducedColumns[columnBase + row.layout.x].dof;
        if (dof >= dofs)
            continue;
        const uint joint = reducedDofOwner(dof);
        if (first == NoIndex)
            first = joint;
        else if (first != joint)
            reducedJoinIslands(base, first, joint);
    }
}

void distributeReducedIncidence<let Scatter : bool>(uint3 id)
{
    const uint world = id.y;
    const uint rowIndex = reducedWorkIndex(id);
    if (world >= reducedSettings[1].z || rowIndex >= reducedCounts[2u * world] ||
        reducedTopology[reducedStatusAddress(world)].load() != 0u)
        return;

    const uint4 config = reducedSettings[1];
    const ConstraintRow row = reducedRows[world * reducedSettings[0].z + rowIndex];
    if (!Scatter)
    {
        const uint columns = reducedCounts[2u * world + 1u];
        const uint2 historyCounts = (config.w & AvbdSceneConstraints) != 0u ?
            reducedSettings[config.z + 3u].yz : uint2(0u);
        if (row.layout.x > columns || row.layout.y > columns - row.layout.x ||
            row.kind > ContactFrictionRow || !avbdValidJointHistoryRole(row, historyCounts, config.x))
        {
            reducedReject(world);
            return;
        }
    }

    const uint first = world * reducedSettings[0].w + row.layout.x;
    const uint base = reducedCsrBase(world);
    uint previousJoint = NoIndex;
    uint firstJoint = NoIndex;
    for (uint i = 0u; i < row.layout.y; ++i)
    {
        const uint dof = reducedColumns[first + i].dof;
        if (!Scatter && dof >= config.y)
        {
            reducedReject(world);
            return;
        }
        const uint joint = reducedDofOwner(dof);
        if (joint == previousJoint)
            continue;
        previousJoint = joint;
        const uint header = base + 4u * joint;
        if (Scatter)
        {
            const uint cursor = reducedTopology[header + 2u].add(1u);
            reducedTopology[base + reducedTopology[header].load() + cursor].store(rowIndex);
        }
        else
        {
            reducedTopology[header + 1u].add(1u);
            if (firstJoint == NoIndex)
                firstJoint = joint;
            else if (firstJoint != joint)
                reducedJoinIslands(base, firstJoint, joint);
        }
    }
    if (!Scatter && row.kind == ContactRow && row.layout.w == 0u && row.contactDim >= 3u &&
        rowIndex + 2u < reducedCounts[2u * world])
        reducedJoinContactAxes(base, world, rowIndex, reducedCounts[2u * world + 1u], config.y);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void avbd_reduced_count_incidence(uint3 id : SV_DispatchThreadID)
{
    distributeReducedIncidence<false>(id);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void avbd_reduced_prefix_incidence(uint3 group : SV_GroupID)
{
    const uint world = group.y;
    if (world >= reducedSettings[1].z)
        return;
    const uint status = reducedTopology[reducedStatusAddress(world)].load();
    reducedAcceptedRows[world].store(NoIndex);
    if (status != 0u)
        return;
    if (reducedStepStatus[world] != 0u)
    {
        reducedTopology[reducedStatusAddress(world)].or(ReducedAvbdPriorRejected);
        return;
    }
    const uint joints = reducedTopology[0].load();
    const uint base = reducedCsrBase(world);
    const uint capacity = reducedSettings[0].w;
    const uint links = base + 4u * joints;
    uint offset = 5u * joints;
    uint used = 0u;
    for (uint joint = 0u; joint < joints; ++joint)
    {
        const uint at = base + 4u * joint;
        const uint count = reducedTopology[at + 1u].load();
        if (count > capacity - used)
        {
            reducedTopology[reducedStatusAddress(world)].or(ReducedAvbdCapacityError);
            return;
        }
        reducedTopology[at].store(offset);
        reducedTopology[at + 2u].store(NoIndex);
        const uint parent = reducedTopology[at + 3u].load();
        if (parent != joint)
            reducedTopology[at + 3u].store(reducedTopology[reducedIslandParentAddress(base, parent)].load());
        used += count;
        offset += count;
    }
    // Every parent is lower than its child. The forward scan has already
    // compressed the roots; prepending backwards preserves joint order.
    for (uint n = joints; n > 0u; --n)
    {
        const uint joint = n - 1u;
        const uint root = reducedTopology[reducedIslandParentAddress(base, joint)].load();
        const uint cursor = base + 4u * root + 2u;
        reducedTopology[links + joint].store(reducedTopology[cursor].load());
        reducedTopology[cursor].store(root == joint ? 0u : joint);
        if (root != joint)
            reducedTopology[base + 4u * joint + 2u].store(0u);
    }
    const uint rows = reducedCounts[2u * world];
    reducedAcceptedRows[world].store(rows);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void avbd_reduced_scatter_incidence(uint3 id : SV_DispatchThreadID)
{
    distributeReducedIncidence<true>(id);
}

// Atomic scatter order is device-dependent. Recover the same ascending row
// sequence for every joint, including rows with interleaved DOF owners.
[shader("compute")]
[numthreads(64, 1, 1)]
void avbd_reduced_sort_incidence(uint3 id : SV_DispatchThreadID)
{
    const uint world = id.y;
    const uint jointIndex = reducedWorkIndex(id);
    if (world >= reducedSettings[1].z || jointIndex >= reducedTopology[0].load() ||
        reducedTopology[reducedStatusAddress(world)].load() != 0u)
        return;
    const uint base = reducedCsrBase(world);
    const uint header = base + 4u * jointIndex;
    const uint count = reducedTopology[header + 1u].load();
    if (count <= 1u)
        return;
    const uint first = base + reducedTopology[header].load();
    uint gap = 1u;
    while (gap < count / 3u)
        gap = 3u * gap + 1u;
    for (; gap != 0u; gap /= 3u)
    {
        for (uint i = gap; i < count; ++i)
        {
            const uint row = reducedTopology[first + i].load();
            uint at = i;
            while (at >= gap)
            {
                const uint earlier = reducedTopology[first + at - gap].load();
                if (earlier <= row)
                    break;
                reducedTopology[first + at].store(earlier);
                at -= gap;
            }
            reducedTopology[first + at].store(row);
        }
    }
    uint used = 1u;
    uint last = reducedTopology[first].load();
    for (uint i = 1u; i < count; ++i)
    {
        const uint row = reducedTopology[first + i].load();
        if (row != last)
            reducedTopology[first + used++].store(row);
        last = row;
    }
    reducedTopology[header + 1u].store(used);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void avbd_reduced_publish_status(uint3 group : SV_GroupID)
{
    const uint world = group.y;
    if (world >= reducedSettings[1].z)
        return;
    const uint status = reducedTopology[reducedStatusAddress(world)].load();
    if (status == NoIndex)
        return;
    const uint failure = ((status & ReducedAvbdCapacityError) != 0u ? 4u : 0u) |
                         ((status & ReducedAvbdInvalid) != 0u ? 8u : 0u);
    reducedStepStatus[world] |= failure;
    if (reducedStepStatus[world] != 0u)
        reducedAcceptedRows[world].store(NoIndex);
}
