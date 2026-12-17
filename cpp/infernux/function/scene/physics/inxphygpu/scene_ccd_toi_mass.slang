// SPDX-FileCopyrightText: 2025 The Newton Developers
// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
// The CRB mass row uses the same spatial algebra and ancestor layout as inertia.slang.

#pragma once

uint ccdToiMassBase(ModelDimensions size, uint world)
{
    const uint motionWords = size.state.x + 10u * size.state.y;
    return ccdTable[4].z * motionWords + world * ccdTable[4].y;
}

SpatialInertia ccdReadToiInertia(uint at)
{
    return {ccdReadQuat(at), float4(ccdWork[at + 4u], ccdWork[at + 5u], 0.0, 0.0), ccdReadQuat(at + 6u)};
}

void ccdWriteToiInertia(uint at, SpatialInertia value)
{
    for (uint i = 0; i < 4; ++i)
    {
        ccdWork[at + i] = value.rotation[i];
        ccdWork[at + 6u + i] = value.firstMomentMass[i];
    }
    ccdWork[at + 4u] = value.products.x;
    ccdWork[at + 5u] = value.products.y;
}

SpatialMotion ccdToiTwist(uint dof, CcdReducedLayout layout)
{
    const uint at = layout.twists + 8u * dof;
    return spatial(ccdReadVector(at), ccdReadVector(at + 4u));
}

// One invocation owns an event. Its distinct trees are assembled and factored
// once after advancing q to the TOI, before applying any contact impulse.
INX_CCD_WGSL_NOINLINE
bool ccdBuildToiTreeMass(ModelDimensions size, uint world, uint root, uint factorOffset, out uint2 dofs)
{
    dofs = uint2(NoIndex, 0u);
    if (root == NoIndex)
        return true;
    const CcdReducedLayout layout = ccdReducedLayout(size, world);
    const uint base = ccdToiMassBase(size, world);
    const uint mass = base + factorOffset;
    const uint composite = base + ccdTable[4].x;
    const uint motionBase = world * size.state.z;
    const float3 origin = ccdMotion[motionBase + root].center.xyz;
    const uint end = root + ccdBodies[root].subtree.y;
    for (uint row = root; row < end; ++row)
    {
        const BodyModel body = worldBody(ccdBodies, world, row);
        dofs.x = min(dofs.x, body.dofs.x);
        dofs.y += body.dofs.y;
        const SweepMotion motion = ccdMotion[motionBase + row];
        const CartesianFrame frame = cartesianFrame(motion.center.xyz, mulQuat(motion.rotation, body.inertialRotation));
        ccdWriteToiInertia(composite + 10u * (row - root), centerInertia(body, frame, origin));
    }
    const uint firstMass = ccdTable[layout.dofRows + dofs.x].z;
    const uint armatureBase = layout.dofRows + size.state.y;
    for (uint cursor = end; cursor != root; --cursor)
    {
        const uint row = cursor - 1u;
        const BodyModel body = ccdBodies[row];
        const SpatialInertia inertia = ccdReadToiInertia(composite + 10u * (row - root));
        if (row != root)
        {
            const uint at = composite + 10u * (body.hierarchy.x - root);
            SpatialInertia parent = ccdReadToiInertia(at);
            parent.rotation += inertia.rotation;
            parent.products += inertia.products;
            parent.firstMomentMass += inertia.firstMomentMass;
            ccdWriteToiInertia(at, parent);
        }
        for (uint k = 0; k < body.dofs.y; ++k)
        {
            const uint dof = body.dofs.x + k;
            const uint4 info = ccdTable[layout.dofRows + dof];
            const SpatialMotion twist = ccdToiTwist(dof, layout);
            const SpatialMotion force = inertiaTimesMotion(inertia, twist);
            uint entry = info.w - 1u;
            const float armature = asfloat(ccdTable[armatureBase + dof / 4u][dof % 4u]);
            ccdWork[mass + (info.z - firstMass) + entry] = armature + spatialDot(twist, force);
            for (uint ancestor = info.y; ancestor != NoIndex; ancestor = ccdTable[layout.dofRows + ancestor].y)
                ccdWork[mass + (info.z - firstMass) + --entry] = spatialDot(ccdToiTwist(ancestor, layout), force);
        }
    }

    // Eliminating descendants first preserves the original row sparsity.
    // Every ancestor row matches a prefix of the descendant's ancestor list.
    for (uint i = dofs.y; i != 0u; --i)
    {
        const uint4 row = ccdTable[layout.dofRows + dofs.x + i - 1u];
        const uint at = mass + (row.z - firstMass);
        uint entry = row.w - 1u;
        const float inverse = 1.0 / ccdWork[at + entry];
        if (!(inverse > 0.0) || !isfinite(inverse))
            return false;
        ccdWork[at + entry] = inverse;
        for (uint ancestor = row.y; ancestor != NoIndex;)
        {
            --entry;
            const uint4 above = ccdTable[layout.dofRows + ancestor];
            const float factor = ccdWork[at + entry] * inverse;
            for (uint j = 0; j <= entry; ++j)
                ccdWork[mass + (above.z - firstMass) + j] -= factor * ccdWork[at + j];
            ccdWork[at + entry] = factor;
            ancestor = above.y;
        }
    }
    return true;
}

void ccdClearToiResponse(uint2 dofs, CcdReducedLayout layout)
{
    for (uint i = 0; i < dofs.y; ++i)
        ccdWork[layout.response + dofs.x + i] = 0.0;
}

void ccdApplyToiResponse(uint2 dofs, float impulse, CcdReducedLayout layout)
{
    for (uint i = 0; i < dofs.y; ++i)
        ccdWork[layout.qvel + dofs.x + i] += impulse * ccdWork[layout.response + dofs.x + i];
}

INX_CCD_WGSL_NOINLINE
void ccdSolveToiTreeMass(ModelDimensions size, uint world, uint factorOffset, uint2 dofs, CcdReducedLayout layout)
{
    if (dofs.y == 0u)
        return;
    const uint mass = ccdToiMassBase(size, world) + factorOffset;
    const uint firstMass = ccdTable[layout.dofRows + dofs.x].z;
    const uint rhs = layout.response;
    for (uint i = dofs.y; i != 0u; --i)
    {
        const uint dof = dofs.x + i - 1u;
        const uint4 row = ccdTable[layout.dofRows + dof];
        const float value = ccdWork[rhs + dof];
        uint entry = row.w - 1u;
        for (uint ancestor = row.y; ancestor != NoIndex; ancestor = ccdTable[layout.dofRows + ancestor].y)
            ccdWork[rhs + ancestor] -= ccdWork[mass + (row.z - firstMass) + --entry] * value;
    }
    for (uint i = 0; i < dofs.y; ++i)
    {
        const uint dof = dofs.x + i;
        const uint4 row = ccdTable[layout.dofRows + dof];
        uint entry = row.w - 1u;
        float value = ccdWork[rhs + dof] * ccdWork[mass + (row.z - firstMass) + entry];
        for (uint ancestor = row.y; ancestor != NoIndex; ancestor = ccdTable[layout.dofRows + ancestor].y)
            value -= ccdWork[mass + (row.z - firstMass) + --entry] * ccdWork[rhs + ancestor];
        ccdWork[rhs + dof] = value;
    }
}

uint ccdImpactTree(uint row)
{
    return isCcdReduced(ccdBodyRow(row)) ? ccdBodies[row].subtree.x : NoIndex;
}

uint ccdToiTreeMassWords(uint2 dofs, uint rows)
{
    if (dofs.y == 0u)
        return 0u;
    const uint4 last = ccdTable[rows + dofs.x + dofs.y - 1u];
    return (last.z - ccdTable[rows + dofs.x].z) + last.w;
}

bool ccdPrepareImpactMass(ModelDimensions size, uint world, uint2 rows, out uint4 dofs)
{
    const uint first = ccdImpactTree(rows.x);
    const uint second = ccdImpactTree(rows.y);
    uint2 a, b;
    const bool validA = ccdBuildToiTreeMass(size, world, first, 0u, a);
    const bool validB = ccdBuildToiTreeMass(size, world, second != first ? second : NoIndex,
        ccdToiTreeMassWords(a, ccdTable[3].w), b);
    dofs = uint4(a, b);
    return validA && validB;
}

float ccdApplyReducedAxisImpulse(ModelDimensions size, uint world, uint4 dofs,
                                 CcdReducedPoint first, CcdReducedPoint second, float3 point, float3 axis,
                                 float independentEffective, float targetSpeed, float limit)
{
    const CcdReducedLayout layout = ccdReducedLayout(size, world);
    ccdClearToiResponse(dofs.xy, layout);
    ccdClearToiResponse(dofs.zw, layout);
    const float3 firstArm = point - first.motionOrigin, secondArm = point - second.motionOrigin;
    float speed = dot(first.prescribedVelocity - second.prescribedVelocity, axis);
    uint2 chains = uint2(first.lastDof, second.lastDof);
    while (chains.x != chains.y)
    {
        const CcdReducedJacobianTerm term = ccdReducedNextJacobianTerm(chains, firstArm, secondArm, layout, ccdTable, ccdWork);
        const float value = dot(term.linear, axis);
        ccdWork[layout.response + term.dof] = value;
        speed += value * ccdWork[layout.qvel + term.dof];
    }
    if (speed >= targetSpeed)
        return 0.0;

    ccdSolveToiTreeMass(size, world, 0u, dofs.xy, layout);
    ccdSolveToiTreeMass(size, world, ccdToiTreeMassWords(dofs.xy, layout.dofRows), dofs.zw, layout);

    float effective = independentEffective;
    chains = uint2(first.lastDof, second.lastDof);
    while (chains.x != chains.y)
    {
        const CcdReducedJacobianTerm term = ccdReducedNextJacobianTerm(chains, firstArm, secondArm, layout, ccdTable, ccdWork);
        effective += dot(term.linear, axis) * ccdWork[layout.response + term.dof];
    }
    if (!(effective > 0.0))
        return 0.0;
    const float impulse = min((targetSpeed - speed) / effective, limit);
    ccdApplyToiResponse(dofs.xy, impulse, layout);
    ccdApplyToiResponse(dofs.zw, impulse, layout);
    return impulse;
}
