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
