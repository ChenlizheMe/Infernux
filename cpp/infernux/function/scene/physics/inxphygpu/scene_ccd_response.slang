// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

// All twists in a tree are expressed about the same world-space origin.
// Prescribed motion contributes velocity but has no impulse response.
struct CcdReducedPoint
{
    uint lastDof;
    float3 motionOrigin;
    float3 prescribedVelocity;
};

struct CcdReducedLayout
{
    uint dofRows; // Offset of the immutable DofModel.indices rows.
    uint twists; // Eight scalar words per DOF: angular.xyz, pad, linear.xyz, pad.
    uint qvel;
    uint response;
    uint factorBase;
    uint inverseBase;
};

static const uint CcdReducedDiagonal = 1;
static const uint CcdReducedDense = 2;
static const uint CcdReducedSparse = 3;

struct CcdReducedMassBlock
{
    uint firstDof;
    uint dofCount;
    uint factorOffset; // Dense block offset or start of the world's sparse factors.
    uint factorKind;
};

struct CcdReducedJacobianTerm
{
    uint dof;
    float3 linear;
};

CcdReducedJacobianTerm ccdReducedNextJacobianTerm(
    inout uint2 chains, float3 firstArm, float3 secondArm, CcdReducedLayout layout,
    StructuredBuffer<uint4> rows, RWStructuredBuffer<float> work)
{
    const bool takeFirst = chains.y == NoIndex || (chains.x != NoIndex && chains.x > chains.y);
    const uint dof = takeFirst ? chains.x : chains.y;
    const uint parent = rows[layout.dofRows + dof].y;
    if (takeFirst)
        chains.x = parent;
    else
        chains.y = parent;
    const uint twist = layout.twists + 8u * dof;
    const float3 angular = float3(work[twist], work[twist + 1u], work[twist + 2u]);
    const float3 linear = float3(work[twist + 4u], work[twist + 5u], work[twist + 6u]);
    const float3 pointMotion = linear + cross(angular, takeFirst ? firstArm : secondArm);
    return {dof, takeFirst ? pointMotion : -pointMotion};
}

float3 ccdReducedRelativeVelocity(CcdReducedPoint first, CcdReducedPoint second, float3 point,
                                  CcdReducedLayout layout, StructuredBuffer<uint4> rows,
                                  RWStructuredBuffer<float> work)
{
    const float3 firstArm = point - first.motionOrigin, secondArm = point - second.motionOrigin;
    float3 velocity = first.prescribedVelocity - second.prescribedVelocity;
    uint2 chains = uint2(first.lastDof, second.lastDof);
    // At a single world point, both contributions of a shared ancestor cancel.
    while (chains.x != chains.y)
    {
        const CcdReducedJacobianTerm term = ccdReducedNextJacobianTerm(chains, firstArm, secondArm, layout, rows, work);
        velocity += term.linear * work[layout.qvel + term.dof];
    }
    return velocity;
}

void ccdClearReducedResponse(CcdReducedMassBlock block, uint response, RWStructuredBuffer<float> work)
{
    for (uint i = block.firstDof; i < block.firstDof + block.dofCount; ++i)
        work[response + i] = 0.0;
}

void ccdSolveReducedDenseMass(CcdReducedMassBlock block, CcdReducedLayout layout,
                              RWStructuredBuffer<float> work, StructuredBuffer<float> factors)
{
    const uint n = block.dofCount;
    const uint row = layout.response + block.firstDof;
    const uint factor = layout.factorBase + block.factorOffset;
    // Small and tiled forward solves both store the Cholesky factor as U = L^T.
    for (uint i = 0; i < n; ++i)
    {
        float value = work[row + i];
        for (uint k = 0; k < i; ++k)
            value -= factors[factor + k * n + i] * work[row + k];
        work[row + i] = value / factors[factor + i * n + i];
    }
    for (uint i = n; i != 0u; --i)
    {
        const uint column = i - 1u;
        float value = work[row + column];
        for (uint k = i; k < n; ++k)
            value -= factors[factor + column * n + k] * work[row + k];
        work[row + column] = value / factors[factor + column * n + column];
    }
}

void ccdSolveReducedSparseMass(CcdReducedMassBlock block, CcdReducedLayout layout, StructuredBuffer<uint4> rows,
                               RWStructuredBuffer<float> work, StructuredBuffer<float> factors,
                               StructuredBuffer<float> inverseDiagonal)
{
    const uint factor = layout.factorBase + block.factorOffset;
    const uint first = block.firstDof, end = first + block.dofCount;
    const uint rhs = layout.response;
    // The sparse factor is M = L^T D L. Rows contain their ancestors in
    // ascending order, ending at their own diagonal.
    for (uint i = end; i != first; --i)
    {
        const uint dof = i - 1u;
        const uint4 row = rows[layout.dofRows + dof];
        const float value = work[rhs + dof];
        uint parent = row.y;
        for (uint entry = row.w - 1u; entry != 0u; --entry)
        {
            work[rhs + parent] -= factors[factor + row.z + entry - 1u] * value;
            parent = rows[layout.dofRows + parent].y;
        }
    }
    for (uint dof = first; dof < end; ++dof)
    {
        const uint4 row = rows[layout.dofRows + dof];
        float value = work[rhs + dof] * inverseDiagonal[layout.inverseBase + dof];
        uint parent = row.y;
        for (uint entry = row.w - 1u; entry != 0u; --entry)
        {
            value -= factors[factor + row.z + entry - 1u] * work[rhs + parent];
            parent = rows[layout.dofRows + parent].y;
        }
        work[rhs + dof] = value;
    }
}

void ccdSolveReducedMass(CcdReducedMassBlock block, CcdReducedLayout layout, StructuredBuffer<uint4> rows,
                         RWStructuredBuffer<float> work, StructuredBuffer<float> factors,
                         StructuredBuffer<float> inverseDiagonal)
{
    switch (block.factorKind)
    {
    case CcdReducedDiagonal:
        for (uint i = block.firstDof; i < block.firstDof + block.dofCount; ++i)
            work[layout.response + i] *= inverseDiagonal[layout.inverseBase + i];
        break;
    case CcdReducedDense:
        ccdSolveReducedDenseMass(block, layout, work, factors);
        break;
    case CcdReducedSparse:
        ccdSolveReducedSparseMass(block, layout, rows, work, factors, inverseDiagonal);
        break;
    }
}

void ccdUpdateReducedVelocity(CcdReducedMassBlock block, float impulse, CcdReducedLayout layout,
                              RWStructuredBuffer<float> work)
{
    for (uint i = block.firstDof; i < block.firstDof + block.dofCount; ++i)
        work[layout.qvel + i] += impulse * work[layout.response + i];
}

// A single invocation owns both factor blocks' response and velocity ranges.
// Distinct diagonal DOFs can use individual ranges within a compact block.
// Independent bodies contribute point velocity and inverse mass here. The
// caller applies the returned impulse to those bodies' Cartesian state.
float ccdApplyReducedAxisImpulse(CcdReducedPoint first, CcdReducedPoint second,
                                 CcdReducedMassBlock firstBlock, CcdReducedMassBlock secondBlock,
                                 float3 point, float3 axis, float independentEffective, float targetSpeed, float limit,
                                 CcdReducedLayout layout, StructuredBuffer<uint4> rows,
                                 RWStructuredBuffer<float> work, StructuredBuffer<float> factors,
                                 StructuredBuffer<float> inverseDiagonal)
{
    if (first.lastDof == second.lastDof && independentEffective == 0.0)
        return 0.0;
    const bool secondIndependent = secondBlock.dofCount != 0u &&
        (firstBlock.dofCount == 0u || secondBlock.firstDof != firstBlock.firstDof);
    ccdClearReducedResponse(firstBlock, layout.response, work);
    if (secondIndependent)
        ccdClearReducedResponse(secondBlock, layout.response, work);

    const float3 firstArm = point - first.motionOrigin, secondArm = point - second.motionOrigin;
    float speed = dot(first.prescribedVelocity - second.prescribedVelocity, axis);
    uint2 chains = uint2(first.lastDof, second.lastDof);
    while (chains.x != chains.y)
    {
        const CcdReducedJacobianTerm term = ccdReducedNextJacobianTerm(chains, firstArm, secondArm, layout, rows, work);
        const float value = dot(term.linear, axis);
        work[layout.response + term.dof] = value;
        speed += value * work[layout.qvel + term.dof];
    }
    if (speed >= targetSpeed)
        return 0.0;

    ccdSolveReducedMass(firstBlock, layout, rows, work, factors, inverseDiagonal);
    if (secondIndependent)
        ccdSolveReducedMass(secondBlock, layout, rows, work, factors, inverseDiagonal);

    float effective = independentEffective;
    chains = uint2(first.lastDof, second.lastDof);
    while (chains.x != chains.y)
    {
        const CcdReducedJacobianTerm term = ccdReducedNextJacobianTerm(chains, firstArm, secondArm, layout, rows, work);
        effective += dot(term.linear, axis) * work[layout.response + term.dof];
    }
    if (!(effective > 0.0))
        return 0.0;
    const float impulse = min((targetSpeed - speed) / effective, limit);
    ccdUpdateReducedVelocity(firstBlock, impulse, layout, work);
    if (secondIndependent)
        ccdUpdateReducedVelocity(secondBlock, impulse, layout, work);
    return impulse;
}
