// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "contact.slang"
#include "contact_force.slang"
#include "linear_dispatch.slang"

[[vk::binding(0, 0)]] StructuredBuffer<uint4> settings;
[[vk::binding(1, 0)]] StructuredBuffer<uint> rowCounts;
[[vk::binding(2, 0)]] StructuredBuffer<ConstraintRow> rows;
[[vk::binding(3, 0)]] StructuredBuffer<ConstraintColumn> columns;
[[vk::binding(4, 0)]] StructuredBuffer<float> direction;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> rowDirection;
[[vk::binding(6, 0)]] StructuredBuffer<float> projectedDirection;
[[vk::binding(7, 0)]] StructuredBuffer<ConstraintSolveState> rowStates;
[[vk::binding(8, 0)]] StructuredBuffer<Contact> contacts;
[[vk::binding(9, 0)]] RWStructuredBuffer<float> rowCurvature;
[[vk::binding(10, 0)]] StructuredBuffer<float> curvatureDirection;
[[vk::binding(11, 0)]] StructuredBuffer<uint> transposeAddress;
[[vk::binding(12, 0)]] StructuredBuffer<TransposedConstraint> transposeEntries;
[[vk::binding(13, 0)]] StructuredBuffer<uint> massTopology;
[[vk::binding(14, 0)]] StructuredBuffer<float> massMatrix;
[[vk::binding(15, 0)]] RWStructuredBuffer<float> stationarityDirection;

[[vk::binding(16, 0)]] StructuredBuffer<uint> primalWords;
[[vk::binding(17, 0)]] RWStructuredBuffer<uint> tapeWords;

[shader("compute")]
[numthreads(64, 1, 1)]
void capture_constraint_buffer(uint3 thread : SV_DispatchThreadID)
{
    uint count, stride;
    tapeWords.GetDimensions(count, stride);
    const uint word = linearWorkIndex<64>(thread);
    if (word < count)
        tapeWords[word] = primalWords[word];
}

bool activeConstraintRow(uint item, uint world)
{
    const uint capacity = settings[0].z;
    const uint count = rowCounts[2u * world];
    return count <= capacity && rowCounts[2u * world + 1u] <= settings[0].w && item % capacity < count;
}

// Apply J, using the forward solver's world-major compact row and column stores.
[shader("compute")]
[numthreads(64, 1, 1)]
void project_constraint_direction(uint3 thread : SV_DispatchThreadID)
{
    const uint index = linearWorkIndex<64>(thread);
    const uint world = index / settings[0].z;
    if (world >= settings[1].z)
        return;
    if (!activeConstraintRow(index, world))
    {
        rowDirection[index] = 0.0;
        return;
    }
    const ConstraintRow row = rows[index];
    const uint first = world * settings[0].w + row.layout.x;
    const uint dofBase = world * settings[1].y;
    float projected = 0.0;
    for (uint j = 0; j < row.layout.y; ++j)
    {
        const ConstraintColumn column = columns[first + j];
        projected += column.value * direction[dofBase + column.dof];
    }
    rowDirection[index] = projected;
}

// Apply -dF/dr transposed. Each contact owner writes its complete block.
// Coulomb bounds fix the objective of the final accepted line search.
[shader("compute")]
[numthreads(64, 1, 1)]
void apply_constraint_curvature(uint3 thread : SV_DispatchThreadID)
{
    const uint index = linearWorkIndex<64>(thread);
    const uint world = index / settings[0].z;
    if (world >= settings[1].z)
        return;
    if (!activeConstraintRow(index, world))
    {
        rowCurvature[index] = 0.0;
        return;
    }
    const ConstraintRow row = rows[index];
    const bool ellipticLayout = (settings[1].w & EllipticCone) != 0u;
    if (row.kind == ContactFrictionRow || (ellipticLayout && row.kind == ContactRow && row.layout.w != 0u))
        return;
    if (row.kind != ContactRow || !ellipticLayout)
    {
        const ConstraintEvaluation value = evaluateScalarRow(row, rowStates[index].residual);
        rowCurvature[index] = value.state == QuadraticConstraint ? row.diagonal * projectedDirection[index] : 0.0;
        return;
    }

    const Contact contact = contacts[world * settings[0].y + row.layout.z];
    const bool coulomb = (settings[1].w & CoulombFriction) != 0u;
    ContactSignal residual = {};
    ContactSignal diagonal = {};
    ContactSignal coefficient = {};
    ContactSignal.Differential seed = {};
    for (uint axis = 0; axis < contact.geometry.z; ++axis)
    {
        const ConstraintSolveState state = rowStates[index + axis];
        residual.values[axis] = state.residual;
        diagonal.values[axis] = rows[index + axis].diagonal;
        if (coulomb)
            coefficient.values[axis] = state.bound;
        else
            coefficient.values[axis] = axis == 0 ? contact.friction.x * asfloat(settings[2u + world].y)
                                                  : contactFriction(contact, axis - 1u);
        seed.values[axis] = -projectedDirection[index + axis];
    }
    var input = diffPair(residual);
    var d = diffPair(diagonal);
    var c = diffPair(coefficient);
    if (coulomb)
        bwd_diff(contactForce<true>)(input, d, c, seed);
    else
        bwd_diff(contactForce<false>)(input, d, c, seed);
    for (uint axis = 0; axis < contact.geometry.z; ++axis)
        rowCurvature[index + axis] = input.d.values[axis];
}

// Apply M and J^T to obtain (M - J^T dF/dr J)^T v without forming a dense Hessian.
[shader("compute")]
[numthreads(64, 1, 1)]
void gather_stationarity_direction(uint3 thread : SV_DispatchThreadID)
{
    const uint index = linearWorkIndex<64>(thread);
    const uint dofs = settings[1].y;
    if (index >= dofs * settings[1].z)
        return;
    const uint world = index / dofs;
    const uint dof = index % dofs;
    uint massWords, stride;
    massMatrix.GetDimensions(massWords, stride);
    const uint massBase = world * (massWords / settings[1].z);
    const uint dofBase = world * dofs;
    float value = 0.0;
    for (uint i = massTopology[dof]; i < massTopology[dof + 1u]; ++i)
    {
        const uint offset = dofs + 1u + 2u * i;
        value += massMatrix[massBase + massTopology[offset + 1u]] * direction[dofBase + massTopology[offset]];
    }

    const uint offsets = world * (2u * dofs + 1u);
    const uint firstColumn = world * settings[0].w;
    const uint firstRow = world * settings[0].z;
    for (uint entry = transposeAddress[offsets + dof]; entry < transposeAddress[offsets + dof + 1u]; ++entry)
    {
        const TransposedConstraint column = transposeEntries[firstColumn + entry];
        value += column.value * curvatureDirection[firstRow + column.row];
    }
    stationarityDirection[index] = value;
}
