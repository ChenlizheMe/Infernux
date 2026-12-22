// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

// Reduced-coordinate block AVBD. Inertia uses the complete native
// massAdjacency product, including entries outside the currently minimized joint.
// Per-joint coordinates retain the native free/ball/slide/hinge widths and charts.
#include "contact_avbd_reduced_data.slang"

float reducedConstraintJacobian(uint world, uint rowIndex, uint first, uint width,
                                out float jacobian[ReducedAvbdMaxWidth])
{
    [ForceUnroll]
    for (uint i = 0u; i < ReducedAvbdMaxWidth; ++i)
        jacobian[i] = 0.0;
    const uint index = world * reducedSettings[0].z + rowIndex;
    const ConstraintRow row = reducedRows[index];
    const uint colBase = world * reducedSettings[0].w + row.layout.x;
    const uint dofBase = world * reducedSettings[1].y;
    float value = reducedRowState[index].reference;
    for (uint i = 0u; i < row.layout.y; ++i)
    {
        const ConstraintColumn column = reducedColumns[colBase + i];
        value += column.value * reducedMotion[dofBase + column.dof].x;
        if (column.dof >= first && column.dof - first < width)
            jacobian[column.dof - first] += column.value;
    }
    return value;
}

bool reducedRowTouchesJoint(uint world, uint rowIndex, uint first, uint width)
{
    const ConstraintRow row = reducedRows[world * reducedSettings[0].z + rowIndex];
    const uint start = world * reducedSettings[0].w + row.layout.x;
    for (uint i = 0u; i < row.layout.y; ++i)
    {
        const uint dof = reducedColumns[start + i].dof;
        if (dof >= first && dof - first < width)
            return true;
    }
    return false;
}

bool reducedAddScalar(uint world, uint rowIndex, uint kind, uint first, uint width,
                       inout float gradient[ReducedAvbdMaxWidth], inout float hessian[ReducedAvbdPackedWords])
{
    const uint index = world * reducedSettings[0].z + rowIndex;
    const AvbdRowState state = reducedRowState[index];
    float jacobian[ReducedAvbdMaxWidth];
    const float c = reducedConstraintJacobian(world, rowIndex, first, width, jacobian);
    const float force = avbdScalarForce(state, kind, c);
    const float weight = avbdScalarCurvature(state, kind, c);
    if (force == 0.0 && weight == 0.0)
        return avbdUnilateralRow(kind) && state.penalty > 0.0;
    for (uint i = 0u; i < width; ++i)
    {
        gradient[i] -= jacobian[i] * force;
        for (uint j = 0u; j <= i; ++j)
            hessian[reducedPackedIndex(i, j)] += weight * jacobian[i] * jacobian[j];
    }
    return false;
}

bool reducedAddPair(uint world, uint rowIndex, uint firstDof, uint width,
                     inout float gradient[ReducedAvbdMaxWidth], inout float hessian[ReducedAvbdPackedWords])
{
    const uint index = world * reducedSettings[0].z + rowIndex;
    const AvbdRowState normal = reducedRowState[index - 1u];
    float unused[ReducedAvbdMaxWidth];
    const float cN = reducedConstraintJacobian(world, rowIndex - 1u, firstDof, 0u, unused);
    const AvbdRowState first = reducedRowState[index];
    const float cap = avbdVelocityFrictionCap(normal, cN, first, reducedRows[index].frictionLoss);
    if (cap <= 0.0)
        return false;
    const AvbdRowState second = reducedRowState[index + 1u];
    float j0[ReducedAvbdMaxWidth];
    float j1[ReducedAvbdMaxWidth];
    const float c0 = reducedConstraintJacobian(world, rowIndex, firstDof, width, j0);
    const float c1 = reducedConstraintJacobian(world, rowIndex + 1u, firstDof, width, j1);
    const float2 trial = float2(avbdTrial(first, c0), avbdTrial(second, c1));
    const float mag = length(trial);
    if (mag > cap)
    {
        const float invMag = 1.0 / mag;
        const float2 u = trial * invMag;
        const float2 force = cap * u;
        const float weight = (cap * invMag) * first.penalty;
        float jp[ReducedAvbdMaxWidth];
        for (uint i = 0u; i < width; ++i)
            jp[i] = -u.y * j0[i] + u.x * j1[i];
        for (uint i = 0u; i < width; ++i)
        {
            gradient[i] -= j0[i] * force.x + j1[i] * force.y;
            for (uint j = 0u; j <= i; ++j)
                hessian[reducedPackedIndex(i, j)] += weight * jp[i] * jp[j];
        }
        return first.penalty > 0.0;
    }
    for (uint i = 0u; i < width; ++i)
    {
        gradient[i] -= j0[i] * trial.x + j1[i] * trial.y;
        for (uint j = 0u; j <= i; ++j)
            hessian[reducedPackedIndex(i, j)] += first.penalty * (j0[i] * j0[j] + j1[i] * j1[j]);
    }
    return false;
}

bool reducedFactorDirection(uint world, uint width, inout float hessian[ReducedAvbdPackedWords],
                            float gradient[ReducedAvbdMaxWidth], out float delta[ReducedAvbdMaxWidth])
{
    for (uint i = 0u; i < width; ++i)
    {
        float diagonal = hessian[reducedPackedIndex(i, i)];
        for (uint k = 0u; k < i; ++k)
        {
            const float value = hessian[reducedPackedIndex(i, k)];
            diagonal -= value * value;
        }
        if (!(diagonal > 0.0) || !isfinite(diagonal))
        {
            reducedReject(world);
            return false;
        }
        const float root = sqrt(diagonal);
        hessian[reducedPackedIndex(i, i)] = root;
        for (uint j = i + 1u; j < width; ++j)
        {
            float value = hessian[reducedPackedIndex(j, i)];
            for (uint k = 0u; k < i; ++k)
                value -= hessian[reducedPackedIndex(i, k)] * hessian[reducedPackedIndex(j, k)];
            hessian[reducedPackedIndex(j, i)] = value / root;
        }
    }
    for (uint i = 0u; i < width; ++i)
    {
        float value = -gradient[i];
        for (uint k = 0u; k < i; ++k)
            value -= hessian[reducedPackedIndex(i, k)] * delta[k];
        delta[i] = value / hessian[reducedPackedIndex(i, i)];
    }
    for (uint i = width; i != 0u; --i)
    {
        const uint axis = i - 1u;
        float value = delta[axis];
        for (uint k = i; k < width; ++k)
            value -= hessian[reducedPackedIndex(k, axis)] * delta[k];
        delta[axis] = value / hessian[reducedPackedIndex(axis, axis)];
        if (!isfinite(delta[axis]))
        {
            reducedReject(world);
            return false;
        }
    }
    return true;
}

float reducedHingeFraction(uint world, uint first, uint width, uint firstIncidence, uint rowCount,
                           float gradient[ReducedAvbdMaxWidth], float delta[ReducedAvbdMaxWidth])
{
    float twiceBound = 0.0;
    float onset = 1.0;
    const uint rowBase = world * reducedSettings[0].z;
    for (uint i = 0u; i < rowCount; ++i)
    {
        const uint rowIndex = reducedTopology[firstIncidence + i].load();
        const ConstraintRow row = reducedRows[rowBase + rowIndex];
        if (row.kind == ContactFrictionRow && (row.layout.w == 1u || row.layout.w == 2u))
        {
            const uint tangent = rowIndex - row.layout.w + 1u;
            const ConstraintRow normalRow = reducedRows[rowBase + tangent - 1u];
            if (normalRow.contactDim >= 3u)
            {
                if (row.layout.w == 1u || !reducedRowTouchesJoint(world, tangent, first, width))
                {
                    const AvbdRowState normalState = reducedRowState[rowBase + tangent - 1u];
                    float unused[ReducedAvbdMaxWidth];
                    const float cN = reducedConstraintJacobian(world, tangent - 1u, first, 0u, unused);
                    const AvbdRowState s0 = reducedRowState[rowBase + tangent];
                    const float cap = avbdVelocityFrictionCap(normalState, cN, s0, reducedRows[rowBase + tangent].frictionLoss);
                    if (cap > 0.0 && s0.penalty > 0.0)
                    {
                        const AvbdRowState s1 = reducedRowState[rowBase + tangent + 1u];
                        float j0[ReducedAvbdMaxWidth];
                        float j1[ReducedAvbdMaxWidth];
                        const float c0 = reducedConstraintJacobian(world, tangent, first, width, j0);
                        const float c1 = reducedConstraintJacobian(world, tangent + 1u, first, width, j1);
                        const float2 trial = float2(avbdTrial(s0, c0), avbdTrial(s1, c1));
                        const float mag = length(trial);
                        if (mag > cap)
                        {
                            const float2 u = trial / mag;
                            float travelU = 0.0;
                            for (uint axis = 0u; axis < width; ++axis)
                                travelU += (u.x * j0[axis] + u.y * j1[axis]) * delta[axis];
                            avbdIncludeHinge(cap - mag, cap - (mag - s0.penalty * travelU), s0.penalty,
                                             twiceBound, onset);
                        }
                    }
                }
                continue;
            }
        }
        if (!avbdUnilateralRow(row.kind))
            continue;
        const AvbdRowState state = reducedRowState[rowBase + rowIndex];
        if (state.penalty <= 0.0)
            continue;
        float jacobian[ReducedAvbdMaxWidth];
        const float c = reducedConstraintJacobian(world, rowIndex, first, width, jacobian);
        const float trial = avbdTrial(state, c);
        if (trial > 0.0 || c < 0.0)
            continue;
        float change = 0.0;
        for (uint axis = 0u; axis < width; ++axis)
            change += jacobian[axis] * delta[axis];
        avbdIncludeHinge(trial, trial - state.penalty * change, state.penalty, twiceBound, onset);
    }
    float descent = 0.0;
    for (uint i = 0u; i < width; ++i)
        descent -= gradient[i] * delta[i];
    return avbdHingeFraction(descent, twiceBound, onset);
}

bool reducedSolveJoint(uint world, uint jointIndex)
{
    if (reducedTopology[reducedStatusAddress(world)].load() != 0u)
        return false;
    const uint4 joint = reducedJoint(jointIndex);
    const uint first = joint.z;
    const uint width = reducedJointWidth(joint.x);
    const uint nv = reducedSettings[1].y;
    const uint dofBase = world * nv;
    const uint massBase = world * reducedDispatch.y;
    const uint adjacency = reducedTopology[1].load();
    const float h = asfloat(reducedSettings[2u + world].x);
    const float inverseH2 = 1.0 / (h * h);
    float gradient[ReducedAvbdMaxWidth];
    float hessian[ReducedAvbdPackedWords];
    [ForceUnroll]
    for (uint i = 0u; i < ReducedAvbdMaxWidth; ++i)
        gradient[i] = 0.0;
    [ForceUnroll]
    for (uint i = 0u; i < ReducedAvbdPackedWords; ++i)
        hessian[i] = 0.0;
    for (uint i = 0u; i < width; ++i)
    {
        const uint row = first + i;
        const uint start = reducedTopology[adjacency + row].load();
        const uint end = reducedTopology[adjacency + row + 1u].load();
        for (uint entry = start; entry < end; ++entry)
        {
            const uint at = adjacency + nv + 1u + 2u * entry;
            const uint col = reducedTopology[at].load();
            const uint address = reducedTopology[at + 1u].load();
            const float value = inverseH2 * reducedMass[massBase + address];
            const float2 motion = reducedMotion[dofBase + col];
            // Every coupled coordinate contributes, not just this joint's span.
            gradient[i] += value * (motion.x - motion.y);
            if (col >= first && col - first <= i)
                hessian[reducedPackedIndex(i, col - first)] += value;
        }
    }
    const uint base = reducedCsrBase(world);
    const uint firstIncidence = base + reducedTopology[base + 4u * jointIndex].load();
    const uint rowCount = reducedTopology[base + 4u * jointIndex + 1u].load();
    bool mayCrossUnilateral = false;
    for (uint i = 0u; i < rowCount; ++i)
    {
        const uint rowIndex = reducedTopology[firstIncidence + i].load();
        const ConstraintRow row = reducedRows[world * reducedSettings[0].z + rowIndex];
        if (row.kind == ContactFrictionRow && (row.layout.w == 1u || row.layout.w == 2u))
        {
            const uint tangent = rowIndex - row.layout.w + 1u;
            const ConstraintRow normal = reducedRows[world * reducedSettings[0].z + tangent - 1u];
            if (normal.contactDim >= 3u)
            {
                if (row.layout.w == 1u || !reducedRowTouchesJoint(world, tangent, first, width))
                {
                    const bool unmodeledPair = reducedAddPair(world, tangent, first, width, gradient, hessian);
                    mayCrossUnilateral = unmodeledPair || mayCrossUnilateral;
                }
                continue;
            }
        }
        const bool unmodeled = reducedAddScalar(world, rowIndex, row.kind, first, width, gradient, hessian);
        mayCrossUnilateral = unmodeled || mayCrossUnilateral;
    }
    float delta[ReducedAvbdMaxWidth];
    if (!reducedFactorDirection(world, width, hessian, gradient, delta))
        return false;
    const float fraction = mayCrossUnilateral
        ? reducedHingeFraction(world, first, width, firstIncidence, rowCount, gradient, delta)
        : 1.0;
    for (uint i = 0u; i < width; ++i)
        reducedMotion[dofBase + first + i].x += fraction * delta[i];
    return true;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void avbd_reduced_seed(uint3 id : SV_DispatchThreadID)
{
    const uint world = id.y;
    if (world >= reducedSettings[1].z) return;
    const uint nv = reducedSettings[1].y;
    const uint dof = reducedWorkIndex(id);
    const bool enabled = fixedWorldEnabled(world);
    if (dof == 0u)
    {
        reducedTopology[reducedStatusAddress(world)].store(enabled ? 0u : NoIndex);
        reducedAcceptedRows[world].store(NoIndex);
        if (world == 0u)
        {
            reducedRowDispatch[0].store(0u);
            reducedRowDispatch[1].store(reducedSettings[1].z);
            reducedRowDispatch[2].store(1u);
            reducedRowDispatch[3].store(0u);
        }
    }
    if (dof >= nv || !enabled)
        return;
    const uint joints = reducedTopology[0].load();
    if (dof < joints)
    {
        const uint base = reducedCsrBase(world);
        reducedTopology[base + 4u * dof + 1u].store(0u);
        reducedTopology[reducedIslandParentAddress(base, dof)].store(reducedMassRoot(dof, joints));
    }
    const uint index = world * nv + dof;
    const float h = asfloat(reducedSettings[2u + world].x);
    const float target = h * reducedVelocity[index] + h * h * reducedSmoothAcceleration[index];
    reducedMotion[index] = float2(target, target);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void avbd_reduced_solve_islands(uint3 id : SV_DispatchThreadID)
{
    const uint world = id.y;
    const uint root = reducedWorkIndex(id);
    const uint joints = reducedTopology[0].load();
    if (world >= reducedSettings[1].z || root >= joints ||
        reducedTopology[reducedStatusAddress(world)].load() != 0u)
        return;
    const uint base = reducedCsrBase(world);
    if (reducedTopology[reducedIslandParentAddress(base, root)].load() != root)
        return;
    const uint links = base + 4u * joints;
    for (uint joint = root; joint != NoIndex; joint = reducedTopology[links + joint].load())
        if (!reducedSolveJoint(world, joint))
        {
            reducedAcceptedRows[world].store(NoIndex);
            return;
        }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void avbd_reduced_finalize(uint3 id : SV_DispatchThreadID)
{
    const uint world = id.y;
    if (world >= reducedSettings[1].z) return;
    const uint nv = reducedSettings[1].y;
    const uint dof = reducedWorkIndex(id);
    if (dof >= nv || reducedTopology[reducedStatusAddress(world)].load() != 0u)
        return;
    const uint index = world * nv + dof;
    const float h = asfloat(reducedSettings[2u + world].x);
    reducedAcceleration[index] = (reducedMotion[index].x - h * reducedVelocity[index]) / (h * h);
}
