// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

static const uint RigidContactColumns = 512u;
static const uint NoRigidContactBlock = 0xffffffffu;

// A rigid contact stores two coefficients per column record and a single
// endpoint record shared by its normal, tangent and angular rows. Logical
// offsets remain in coefficients so both layouts use the same row capacities.
uint rigidContactPairCount(uint columnCapacity)
{
    return columnCapacity / 2u + columnCapacity % 2u;
}

uint rigidContactColumnBase(uint4 limits, uint world, uint hardCapacity)
{
    return world * (rigidContactPairCount(limits.w) + limits.y + hardCapacity);
}

uint rigidContactBlockIndex(uint dof)
{
    return dof == NoRigidContactBlock ? NoRigidContactBlock : dof / 6u;
}

uint rigidContactHeader(uint4 limits, uint world, uint hardCapacity, uint source)
{
    return rigidContactColumnBase(limits, world, hardCapacity) + rigidContactPairCount(limits.w) + source;
}

uint2 rigidContactEndpoints(StructuredBuffer<ConstraintColumn> columns, uint4 limits, uint world,
                            uint hardCapacity, uint source)
{
    const ConstraintColumn header = columns[rigidContactHeader(limits, world, hardCapacity, source)];
    return uint2(header.dof, header.value < 0.0 ? NoRigidContactBlock : uint(header.value));
}

struct ConstraintColumnSpan
{
    uint first;
    uint2 endpoints;
    uint hardCapacity;
    uint logicalOffset;
};

uint rigidHardColumnBase(uint4 limits, uint world, uint hardCapacity)
{
    // Joint and axis-lock rows reserve a contiguous suffix of the logical columns. Its
    // maximum size is the modulus, so logical offsets cannot alias each other.
    return rigidContactHeader(limits, world, hardCapacity, limits.y);
}

uint rigidHardColumnCapacity(StructuredBuffer<uint4> settings)
{
    return settings[settings[1].z + 4u].x;
}

bool isRigidContactColumnRow(ConstraintRow row)
{
    return row.kind == ContactRow || row.kind == ContactFrictionRow;
}

ConstraintColumnSpan constraintColumnSpan(StructuredBuffer<ConstraintColumn> columns,
                                          StructuredBuffer<uint4> settings, bool rigid, uint world, ConstraintRow row)
{
    const uint4 limits = settings[0];
    if (!rigid)
        return {world * limits.w + row.layout.x, uint2(NoRigidContactBlock), 0u, 0u};
    const uint hardCapacity = rigidHardColumnCapacity(settings);
    if (!isRigidContactColumnRow(row))
        return {rigidHardColumnBase(limits, world, hardCapacity), uint2(NoRigidContactBlock),
                hardCapacity, row.layout.x};
    return {rigidContactColumnBase(limits, world, hardCapacity) + row.layout.x / 2u,
            rigidContactEndpoints(columns, limits, world, hardCapacity, row.layout.z), 0u, 0u};
}

float2 rigidContactCoefficients(ConstraintColumn pair)
{
    return float2(asfloat(pair.dof), pair.value);
}

ConstraintColumn readConstraintColumn(StructuredBuffer<ConstraintColumn> columns, ConstraintColumnSpan span,
                                      bool rigid, uint index)
{
    if (!rigid)
        return columns[span.first + index];
    if (span.hardCapacity != 0u)
        return columns[span.first + (span.logicalOffset + index) % span.hardCapacity];
    // Emission follows the original descending DOF order. Accumulation in
    // the dual update and tape export follows that same order.
    const uint block = index < 6u ? span.endpoints.x : span.endpoints.y;
    const float2 pair = rigidContactCoefficients(columns[span.first + index / 2u]);
    return {6u * block + 5u - index % 6u, pair[index % 2u]};
}

void addRigidContactCoefficient(RWStructuredBuffer<ConstraintColumn> columns, uint first, uint index, float delta)
{
    const uint pair = first + index / 2u;
    if ((index & 1u) == 0u)
        columns[pair].dof = asuint(asfloat(columns[pair].dof) + delta);
    else
        columns[pair].value += delta;
}
