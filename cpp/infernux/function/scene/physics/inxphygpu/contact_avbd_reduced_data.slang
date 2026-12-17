// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "model.slang"
#include "constraint_data.slang"
#include "contact_avbd_data.slang"
#include "fixed_world_selection.slang"

[[vk::binding(0, 0)]] StructuredBuffer<uint4> reducedSettings;
[[vk::binding(1, 0)]] StructuredBuffer<ConstraintRow> reducedRows;
[[vk::binding(2, 0)]] StructuredBuffer<ConstraintColumn> reducedColumns;
[[vk::binding(3, 0)]] StructuredBuffer<float> reducedMass;
[[vk::binding(4, 0)]] RWStructuredBuffer<float2> reducedMotion;
[[vk::binding(5, 0)]] StructuredBuffer<AvbdRowState> reducedRowState;
// Header: jointCount, native massAdjacency offset, joint metadata offset,
// per-world status offset, CSR world stride, CSR start, nv, native mass words.
// The joint mass roots and the nv DOF owners precede the world status.
// Each world CSR starts with (offset,count,scatter cursor,island root) per
// joint, then one next-joint index per joint, then the sorted local row IDs.
[[vk::binding(6, 0)]] RWStructuredBuffer<Atomic<uint>> reducedTopology;
[[vk::binding(7, 0)]] StructuredBuffer<uint> reducedCounts;
[[vk::binding(8, 0)]] StructuredBuffer<float> reducedVelocity;
[[vk::binding(9, 0)]] StructuredBuffer<float> reducedSmoothAcceleration;
// Reserved, native mass words per world, reserved, reserved.
[[vk::binding(10, 0)]] ConstantBuffer<uint4> reducedDispatch;
[[vk::binding(11, 0)]] RWStructuredBuffer<float> reducedAcceleration;
[[vk::binding(12, 0)]] RWStructuredBuffer<uint> reducedStepStatus;
[[vk::binding(13, 0)]] RWStructuredBuffer<Atomic<uint>> reducedAcceptedRows;
[[vk::binding(14, 0)]] RWStructuredBuffer<Atomic<uint>> reducedRowDispatch;
[[vk::binding(15, 0)]] StructuredBuffer<uint> reducedCandidateCounts;
[[vk::binding(16, 0)]] StructuredBuffer<uint> reducedContactCounts;
[[vk::binding(17, 0)]] StructuredBuffer<uint> reducedNarrowphaseStatus;

static const uint ReducedAvbdMaxWidth = 6u;
static const uint ReducedAvbdPackedWords = 21u;
static const uint ReducedAvbdCapacityError = 1u;
static const uint ReducedAvbdPriorRejected = 2u;
static const uint ReducedAvbdInvalid = 0x10000u;

uint reducedPackedIndex(uint i, uint j)
{
    const uint hi = max(i, j);
    return hi * (hi + 1u) / 2u + min(i, j);
}

uint reducedJointWidth(uint kind)
{
    return kind == JointFree ? 6u : (kind == JointBall ? 3u : 1u);
}

uint4 reducedJoint(uint joint)
{
    const uint at = reducedTopology[2].load() + 4u * joint;
    return uint4(reducedTopology[at].load(), reducedTopology[at + 1u].load(),
                 reducedTopology[at + 2u].load(), reducedTopology[at + 3u].load());
}

uint reducedStatusAddress(uint world)
{
    return reducedTopology[3].load() + world;
}

uint reducedCsrBase(uint world)
{
    return reducedTopology[5].load() + world * reducedTopology[4].load();
}

uint reducedDofOwner(uint dof)
{
    return reducedTopology[reducedTopology[3].load() - reducedSettings[1].y + dof].load();
}

uint reducedMassRoot(uint joint, uint jointCount)
{
    return reducedTopology[reducedTopology[3].load() - reducedSettings[1].y - jointCount + joint].load();
}

uint reducedIslandParentAddress(uint base, uint joint)
{
    return base + 4u * joint + 3u;
}

uint reducedWorkIndex(uint3 id)
{
    return id.x + id.z * (65535u * 64u);
}

void reducedReject(uint world)
{
    reducedTopology[reducedStatusAddress(world)].or(ReducedAvbdInvalid);
}
