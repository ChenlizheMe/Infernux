// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
// Single-warp (32-lane) full-SRAM fused primal CG solver + integrator for compact worlds (nv <= 192).

#pragma once

static const uint CompactWidth = 32u;
static const uint CompactMaxBlocks = 32u;
static const uint CompactMaxDofs = 192u; // 6 DOFs per lane across 32 lanes (<= 32 free 6-DOF bodies)
static const uint CompactDofsPerLane = 6u;
static const uint CompactSramMaxRows = 256u;
static const uint CompactSramMaxCols = 1024u;
static const uint CompactMaxOwnerRows = 192u;

groupshared float cshDofA[CompactMaxDofs];
groupshared float cshDofB[CompactMaxDofs];
groupshared float cshChol[CompactMaxBlocks * PackedBlockFactorWords];
groupshared float cshMass[CompactMaxBlocks * PackedBlockFactorWords];
groupshared Atomic<uint> cshTransCursor[CompactMaxDofs];
groupshared uint cshTransOffsets[CompactMaxDofs + 1u];
groupshared uint cshActiveDofs[CompactWidth];
groupshared uint cshOwnerRows[CompactMaxOwnerRows];
groupshared Atomic<uint> cshOwnerCount;
groupshared float cshRes[CompactSramMaxRows];
groupshared float cshRay[CompactSramMaxRows];
groupshared float cshForce[CompactSramMaxRows];
groupshared float cshWeight[CompactSramMaxRows];
groupshared float cshBound[CompactSramMaxRows];
groupshared float cshDiag[CompactSramMaxRows];
groupshared float cshLoss[CompactSramMaxRows];
groupshared float cshRowRef[CompactSramMaxRows];
groupshared uint cshRowLayout[CompactSramMaxRows]; // [0..15]=colStart, [16..31]=colCount
groupshared uint cshRowMeta[CompactSramMaxRows];   // [0..7]=kind, [8..15]=contactCount, [16]=nonOwnerFlag
groupshared uint cshColDof[CompactSramMaxCols];
groupshared float cshColVal[CompactSramMaxCols];
groupshared uint cshTransEntry[CompactSramMaxCols]; // (localRow << 16) | colIdx
groupshared float4 cshReduceBuf[3][CompactWidth];
groupshared uint cshUniform;

[[vk::binding(50, 0)]] StructuredBuffer<ModelDimensions> fuseDimensions;
[[vk::binding(51, 0)]] StructuredBuffer<DofModel> fuseDofs;
[[vk::binding(52, 0)]] StructuredBuffer<SceneBodyActivity> fuseBodyActivity;
[[vk::binding(53, 0)]] StructuredBuffer<float> fuseTimestep;
[[vk::binding(54, 0)]] RWStructuredBuffer<float> fuseQvel;
[[vk::binding(55, 0)]] RWStructuredBuffer<float> fuseQpos;
[[vk::binding(56, 0)]] StructuredBuffer<JointModel> fuseJoints;
[[vk::binding(57, 0)]] RWStructuredBuffer<float> fuseWarmstart;
[[vk::binding(58, 0)]] StructuredBuffer<SceneRigidMotion> fuseSceneMotion;

bool compactFullWave()
{
#ifndef INX_SHADER_TARGET_WGSL
    return WaveGetLaneCount() == CompactWidth;
#else
    return false;
#endif
}

uint compactBroadcast(uint value, uint lane)
{
#ifndef INX_SHADER_TARGET_WGSL
    if (WaveGetLaneCount() == CompactWidth)
        return WaveReadLaneFirst(value);
#endif
    if (lane == 0u)
        cshUniform = value;
    GroupMemoryBarrierWithGroupSync();
    const uint result = workgroupUniformLoad(cshUniform);
    GroupMemoryBarrierWithGroupSync();
    return result;
}

float4 compactReduce1(float4 partial, uint lane)
{
#ifndef INX_SHADER_TARGET_WGSL
    if (WaveGetLaneCount() == CompactWidth)
        return WaveActiveSum(partial);
#endif
    cshReduceBuf[0][lane] = partial;
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll]
    for (uint stride = CompactWidth / 2u; stride > 0u; stride >>= 1u)
    {
        if (lane < stride)
            cshReduceBuf[0][lane] += cshReduceBuf[0][lane + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    const float4 sum = cshReduceBuf[0][0];
    GroupMemoryBarrierWithGroupSync();
    return sum;
}

void compactReduce2(float4 a, float4 b, uint lane, out float4 outA, out float4 outB)
{
#ifndef INX_SHADER_TARGET_WGSL
    if (WaveGetLaneCount() == CompactWidth)
    {
        outA = WaveActiveSum(a);
        outB = WaveActiveSum(b);
        return;
    }
#endif
    cshReduceBuf[0][lane] = a;
    cshReduceBuf[1][lane] = b;
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll]
    for (uint stride = CompactWidth / 2u; stride > 0u; stride >>= 1u)
    {
        if (lane < stride)
        {
            cshReduceBuf[0][lane] += cshReduceBuf[0][lane + stride];
            cshReduceBuf[1][lane] += cshReduceBuf[1][lane + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    outA = cshReduceBuf[0][0];
    outB = cshReduceBuf[1][0];
    GroupMemoryBarrierWithGroupSync();
}

void compactReduceTriple3(float3 a, float3 b, float3 c, uint lane,
                          out float3 outA, out float3 outB, out float3 outC)
{
#ifndef INX_SHADER_TARGET_WGSL
    if (WaveGetLaneCount() == CompactWidth)
    {
        outA = WaveActiveSum(a);
        outB = WaveActiveSum(b);
        outC = WaveActiveSum(c);
        return;
    }
#endif
    cshReduceBuf[0][lane] = float4(a, b.x);
    cshReduceBuf[1][lane] = float4(b.yz, c.xy);
    cshReduceBuf[2][lane] = float4(c.z, 0.0, 0.0, 0.0);
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll]
    for (uint stride = CompactWidth / 2u; stride > 0u; stride >>= 1u)
    {
        if (lane < stride)
        {
            cshReduceBuf[0][lane] += cshReduceBuf[0][lane + stride];
            cshReduceBuf[1][lane] += cshReduceBuf[1][lane + stride];
            cshReduceBuf[2][lane] += cshReduceBuf[2][lane + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    const float4 r0 = cshReduceBuf[0][0];
    const float4 r1 = cshReduceBuf[1][0];
    const float4 r2 = cshReduceBuf[2][0];
    GroupMemoryBarrierWithGroupSync();
    outA = r0.xyz;
    outB = float3(r0.w, r1.xy);
    outC = float3(r1.zw, r2.x);
}

bool compactDofIsActive(uint dof)
{
    return (cshActiveDofs[dof % CompactWidth] & (1u << (dof / CompactWidth))) != 0u;
}

float multiplyCompactSramBlockA(uint dof)
{
    const uint block = dof / SceneBlockDofs;
    const uint axis = dof % SceneBlockDofs;
    const uint first = block * SceneBlockDofs;
    const uint base = block * PackedBlockFactorWords;
    const uint row = base + sceneMassRow(axis);
    float sum = cshMass[row + axis] * cshDofA[first + axis];
    for (uint col = axis; col != 0u;)
    {
        --col;
        sum += cshMass[row + col] * cshDofA[first + col];
    }
    for (uint col = axis + 1u; col < SceneBlockDofs; ++col)
        sum += cshMass[base + sceneMassRow(col) + axis] * cshDofA[first + col];
    return sum;
}

float multiplyCompactSramBlockB(uint dof)
{
    const uint block = dof / SceneBlockDofs;
    const uint axis = dof % SceneBlockDofs;
    const uint first = block * SceneBlockDofs;
    const uint base = block * PackedBlockFactorWords;
    const uint row = base + sceneMassRow(axis);
    float sum = cshMass[row + axis] * cshDofB[first + axis];
    for (uint col = axis; col != 0u;)
    {
        --col;
        sum += cshMass[row + col] * cshDofB[first + col];
    }
    for (uint col = axis + 1u; col < SceneBlockDofs; ++col)
        sum += cshMass[base + sceneMassRow(col) + axis] * cshDofB[first + col];
    return sum;
}

float multiplyCompactMassA(uint world, uint dof, uint nv, bool sramMass)
{
    if (sramMass)
        return multiplyCompactSramBlockA(dof);
    const uint massBase = world * cgOptions[0].z;
    float sum = 0.0;
    for (uint i = massTopology[dof]; i < massTopology[dof + 1u]; ++i)
    {
        const uint index = nv + 1u + 2u * i;
        sum += massMatrix[massBase + massTopology[index + 1u]] * cshDofA[massTopology[index]];
    }
    return sum;
}

float multiplyCompactMassB(uint world, uint dof, uint nv, bool sramMass)
{
    if (sramMass)
        return multiplyCompactSramBlockB(dof);
    const uint massBase = world * cgOptions[0].z;
    float sum = 0.0;
    for (uint i = massTopology[dof]; i < massTopology[dof + 1u]; ++i)
    {
        const uint index = nv + 1u + 2u * i;
        sum += massMatrix[massBase + massTopology[index + 1u]] * cshDofB[massTopology[index]];
    }
    return sum;
}

void syncCompactRows(bool sram)
{
    if (sram)
        GroupMemoryBarrierWithGroupSync();
    else
        syncConstraintRayStorage();
}

void sortSramTransposeEntries(uint start, uint end)
{
    const uint count = end - start;
    uint gap = 1u;
    while (gap < count / 3u)
        gap = 3u * gap + 1u;
    for (; gap != 0u; gap /= 3u)
    {
        for (uint i = start + gap; i < end; ++i)
        {
            const uint value = cshTransEntry[i];
            uint at = i;
            while (at - start >= gap)
            {
                const uint earlier = cshTransEntry[at - gap];
                if (value >= earlier)
                    break;
                cshTransEntry[at] = earlier;
                at -= gap;
            }
            cshTransEntry[at] = value;
        }
    }
}

float compactRowResidual<let Source : uint>(uint world, uint localRow, float alpha, bool sram)
{
    if (sram)
    {
        if (Source == ResidualAlongRay)
            return cshRes[localRow] + alpha * cshRay[localRow];
        const uint layout = cshRowLayout[localRow];
        const uint colStart = layout & 0xffffu;
        const uint colCount = layout >> 16u;
        const uint dofBase = world * settings[1].y;
        float residual = cshRowRef[localRow];
        for (uint col = 0u; col < colCount; ++col)
        {
            const uint dof = cshColDof[colStart + col];
            const float a = (Source == ResidualFromSmooth || Source == ResidualFromColdSmooth)
                                ? islandSmoothAcceleration[dofBase + dof]
                                : cshDofA[dof];
            residual += cshColVal[colStart + col] * a;
        }
        return residual;
    }
    const uint rowIdx = world * settings[0].z + localRow;
    if (Source == ResidualAlongRay)
    {
        const ConstraintSolveState old = constraintState[rowIdx];
        return old.residual + alpha * old.ray;
    }
    const ConstraintRow row = rows[rowIdx];
    const uint colBase = world * settings[0].w + row.layout.x;
    const uint dofBase = world * settings[1].y;
    float residual = -row.state.w;
    for (uint col = 0u; col < row.layout.y; ++col)
    {
        const ConstraintColumn entry = columns[colBase + col];
        const float a = (Source == ResidualFromSmooth || Source == ResidualFromColdSmooth)
                            ? islandSmoothAcceleration[dofBase + entry.dof]
                            : cshDofA[entry.dof];
        residual += entry.value * a;
    }
    return residual;
}

void writeCompactRow<let Source : uint>(uint world, uint localRow, float residual,
                                        ConstraintEvaluation value, bool sram, float bound = 0.0,
                                        float weight = 0.0)
{
    if (sram)
    {
        cshRes[localRow] = residual;
        if (Source != ResidualAlongRay)
            cshRay[localRow] = 0.0;
        cshForce[localRow] = value.force;
        cshBound[localRow] = bound;
        cshWeight[localRow] = weight;
    }
    else
    {
        const uint index = world * settings[0].z + localRow;
        const float ray = Source == ResidualAlongRay ? constraintState[index].ray : 0.0;
        constraintState[index] = {residual, ray, value.force, value.state, bound, weight};
    }
}

void evaluateCompactSramBlock<let Source : uint>(uint world, uint localRow, float alpha, bool freezeBound)
{
    const uint meta = cshRowMeta[localRow];
    const uint kind = meta & 0xffu;
    const uint count = (meta >> 8u) & 0xffu;
    const bool nonOwner = ((meta >> 16u) & 1u) != 0u;
    if (kind == ContactFrictionRow || nonOwner)
        return;

    const float diag0 = cshDiag[localRow];
    const float loss0 = cshLoss[localRow];
    const float res0 = compactRowResidual<Source>(world, localRow, alpha, true);

    if (count == 0u) // Scalar non-contact or 1D contact row
    {
        ConstraintEvaluation ev;
        if (kind == EqualityRow)
            ev = evaluateQuadratic(res0, diag0);
        else if (isFrictionConstraint(kind))
            ev = evaluateFriction(res0, diag0, loss0);
        else
            ev = evaluateUnilateral(res0, diag0);
        cshRes[localRow] = res0;
        if (Source != ResidualAlongRay)
            cshRay[localRow] = 0.0;
        cshForce[localRow] = ev.force;
        cshBound[localRow] = 0.0;
        cshWeight[localRow] = ev.state == QuadraticConstraint ? diag0 : 0.0;
        return;
    }

    // Coulomb contact block owned at localRow (count >= 1)
    const ConstraintEvaluation normal = evaluateUnilateral(res0, diag0);
    cshRes[localRow] = res0;
    if (Source != ResidualAlongRay)
        cshRay[localRow] = 0.0;
    cshForce[localRow] = normal.force;
    cshBound[localRow] = 0.0;
    cshWeight[localRow] = normal.state == QuadraticConstraint ? diag0 : 0.0;
    if (count <= 1u)
        return;

    const float normalForce = Source == ResidualFromColdSmooth ? 0.0 : max(0.0, normal.force);
    const bool pair = count > 2u;
    const float diag1 = cshDiag[localRow + 1u];
    const float loss1 = cshLoss[localRow + 1u];
    const float slipX = compactRowResidual<Source>(world, localRow + 1u, alpha, true);
    const float slipY = pair ? compactRowResidual<Source>(world, localRow + 2u, alpha, true) : 0.0;
    const float bound = freezeBound ? cshBound[localRow + 1u] : (loss1 * normalForce);
    const CoulombPairEvaluation friction = evaluateCoulombPair(float2(slipX, slipY), diag1, bound);
    const float effectiveBound = max(0.0, bound);
    cshRes[localRow + 1u] = slipX;
    if (Source != ResidualAlongRay)
        cshRay[localRow + 1u] = 0.0;
    cshForce[localRow + 1u] = friction.force.x;
    cshBound[localRow + 1u] = effectiveBound;
    cshWeight[localRow + 1u] = friction.weight;
    if (pair)
    {
        cshRes[localRow + 2u] = slipY;
        if (Source != ResidualAlongRay)
            cshRay[localRow + 2u] = 0.0;
        cshForce[localRow + 2u] = friction.force.y;
        cshBound[localRow + 2u] = effectiveBound;
        cshWeight[localRow + 2u] = friction.weight;
    }
    for (uint ordinal = 3u; ordinal < count; ++ordinal)
    {
        const uint comp = localRow + ordinal;
        const float sDiag = cshDiag[comp];
        const float sRes = compactRowResidual<Source>(world, comp, alpha, true);
        const float sBound = freezeBound ? cshBound[comp] : (cshLoss[comp] * normalForce);
        const ConstraintEvaluation sEval = evaluateFriction(sRes, sDiag, sBound);
        const float sWeight = sBound <= 0.0 ? 0.0 :
                              (sEval.state == QuadraticConstraint ? sDiag :
                               min(sDiag, sBound / max(abs(sRes), CgMinValue)));
        cshRes[comp] = sRes;
        if (Source != ResidualAlongRay)
            cshRay[comp] = 0.0;
        cshForce[comp] = sEval.force;
        cshBound[comp] = sBound;
        cshWeight[comp] = sWeight;
    }
}

void evaluateCompactBlock<let Source : uint>(uint world, uint localRow, float alpha, bool sram,
                                             bool freezeBound = false)
{
    if (sram && usesCoulombFriction())
    {
        evaluateCompactSramBlock<Source>(world, localRow, alpha, freezeBound);
        return;
    }
    const uint rowBase = world * settings[0].z;
    const uint index = rowBase + localRow;
    const ConstraintRow row = rows[index];
    if (!ownsContactBlock(row))
    {
        if (row.kind == ContactFrictionRow)
            return;
        const float residual = compactRowResidual<Source>(world, localRow, alpha, sram);
        const ConstraintEvaluation eval = evaluateScalarRow(row, residual);
        writeCompactRow<Source>(world, localRow, residual, eval, sram, 0.0,
                                eval.state == QuadraticConstraint ? row.diagonal : 0.0);
        return;
    }
    if (row.layout.w != 0u)
        return;
    const Contact contact = contacts[world * settings[0].y + row.layout.z];
    const uint count = contact.geometry.z;
    if (usesCoulombFriction())
    {
        const float normalResidual = compactRowResidual<Source>(world, localRow, alpha, sram);
        const ConstraintEvaluation normal = evaluateScalarRow(row, normalResidual);
        writeCompactRow<Source>(world, localRow, normalResidual, normal, sram, 0.0,
                                normal.state == QuadraticConstraint ? row.diagonal : 0.0);
        const float normalForce = Source == ResidualFromColdSmooth ? 0.0 : max(0.0, normal.force);
        const ConstraintRow first = rows[index + 1u];
        const bool pair = count > 2u;
        const float2 slip = float2(compactRowResidual<Source>(world, localRow + 1u, alpha, sram),
                                   pair ? compactRowResidual<Source>(world, localRow + 2u, alpha, sram) : 0.0);
        const float prevBound = sram ? cshBound[localRow + 1u] : constraintState[index + 1u].bound;
        const float bound = freezeBound ? prevBound : (first.frictionLoss * normalForce);
        const CoulombPairEvaluation friction = evaluateCoulombPair(slip, first.diagonal, bound);
        const float effectiveBound = max(0.0, bound);
        writeCompactRow<Source>(world, localRow + 1u, slip.x, {friction.force.x, 0.0, friction.state}, sram,
            effectiveBound, friction.weight);
        if (pair)
            writeCompactRow<Source>(world, localRow + 2u, slip.y, {friction.force.y, 0.0, friction.state}, sram,
                effectiveBound, friction.weight);
        for (uint ordinal = 3u; ordinal < count; ++ordinal)
        {
            const uint compLocal = localRow + ordinal;
            const ConstraintRow spin = rows[rowBase + compLocal];
            const float residual = compactRowResidual<Source>(world, compLocal, alpha, sram);
            const float prevSpinBound = sram ? cshBound[compLocal] : constraintState[rowBase + compLocal].bound;
            const float spinBound = freezeBound ? prevSpinBound : (spin.frictionLoss * normalForce);
            const ConstraintEvaluation spinEval = evaluateFriction(residual, spin.diagonal, spinBound);
            const float spinWeight = spinBound <= 0.0 ? 0.0 :
                                     (spinEval.state == QuadraticConstraint ? spin.diagonal :
                                      min(spin.diagonal, spinBound / max(abs(residual), CgMinValue)));
            writeCompactRow<Source>(world, compLocal, residual, spinEval, sram, spinBound, spinWeight);
        }
        return;
    }
    if (count == 1u)
    {
        const float residual = compactRowResidual<Source>(world, localRow, alpha, sram);
        const ConstraintEvaluation eval = evaluateScalarRow(row, residual);
        writeCompactRow<Source>(world, localRow, residual, eval, sram, 0.0,
                                eval.state == QuadraticConstraint ? row.diagonal : 0.0);
        return;
    }
    float residuals[6];
    residuals[0] = compactRowResidual<Source>(world, localRow, alpha, sram);
    float tangentSquared = 0.0;
    for (uint ordinal = 1u; ordinal < count; ++ordinal)
    {
        const float r = compactRowResidual<Source>(world, localRow + ordinal, alpha, sram);
        residuals[ordinal] = r;
        const float val = r * contactFriction(contact, ordinal - 1u);
        tangentSquared += val * val;
    }
    const float mu = contact.friction.x * asfloat(settings[2u + world].y);
    const EllipticConeEvaluation cone = evaluateEllipticCone(residuals[0], tangentSquared, row.diagonal, mu);
    if (cone.state == SatisfiedConstraint)
    {
        for (uint ordinal = 0u; ordinal < count; ++ordinal)
            writeCompactRow<Source>(world, localRow + ordinal, residuals[ordinal], SatisfiedRow, sram, 0.0, 0.0);
    }
    else if (cone.state == QuadraticConstraint)
    {
        for (uint ordinal = 0u; ordinal < count; ++ordinal)
        {
            const float diag = rows[index + ordinal].diagonal;
            const ConstraintEvaluation ev = evaluateQuadratic(residuals[ordinal], diag);
            writeCompactRow<Source>(world, localRow + ordinal, residuals[ordinal], ev, sram, 0.0, diag);
        }
    }
    else
    {
        writeCompactRow<Source>(world, localRow, residuals[0], {cone.force, cone.cost, cone.state}, sram, 0.0, 0.0);
        for (uint ordinal = 1u; ordinal < count; ++ordinal)
        {
            const float fr = contactFriction(contact, ordinal - 1u);
            const float compForce = ellipticTangentForce(cone, residuals[ordinal], fr);
            writeCompactRow<Source>(world, localRow + ordinal, residuals[ordinal],
                                    {compForce, 0.0, EllipticMiddleState}, sram, 0.0, 0.0);
        }
    }
}

void writeCompactRay(uint world, uint localRow, bool sram)
{
    if (sram)
    {
        const uint layout = cshRowLayout[localRow];
        const uint start = layout & 0xffffu;
        const uint len = layout >> 16u;
        float ray = 0.0;
        for (uint c = 0u; c < len; ++c)
            ray += cshColVal[start + c] * cshDofB[cshColDof[start + c]];
        cshRay[localRow] = ray;
        return;
    }
    const ConstraintRow row = rows[world * settings[0].z + localRow];
    const uint colBase = world * settings[0].w + row.layout.x;
    float ray = 0.0;
    for (uint col = 0u; col < row.layout.y; ++col)
    {
        const ConstraintColumn entry = columns[colBase + col];
        ray += entry.value * cshDofB[entry.dof];
    }
    constraintState[world * settings[0].z + localRow].ray = ray;
}

float4 compactRowRay(uint world, uint localRow, bool elliptic, float inverseFrictionRatio, float alpha, bool sram)
{
    const uint rowBase = world * settings[0].z;
    const uint contactBase = world * settings[0].y;
    const uint index = rowBase + localRow;
    if (!sram)
        return cgRowRay(index, contactBase, elliptic, inverseFrictionRatio, alpha);

    const uint meta = cshRowMeta[localRow];
    const uint kind = meta & 0xffu;
    const uint count = (meta >> 8u) & 0xffu;
    const bool nonOwner = ((meta >> 16u) & 1u) != 0u;
    if (kind == EqualityRow || kind == ContactFrictionRow || nonOwner)
        return float4(0.0);

    const float diag0 = cshDiag[localRow];
    const float res0 = cshRes[localRow];
    const float ray0 = cshRay[localRow];
    if (isFrictionConstraint(kind))
        return boundedFrictionRay(res0, ray0, diag0, cshLoss[localRow], alpha);
    float4 result = unilateralRay(res0, ray0, diag0, alpha);
    if (count <= 1u)
        return result;
    if ((settings[1].w & CoulombFriction) != 0u)
    {
        const float diag = cshDiag[localRow + 1u];
        const float2 start = float2(cshRes[localRow + 1u], count > 2u ? cshRes[localRow + 2u] : 0.0);
        const float2 dir = float2(cshRay[localRow + 1u], count > 2u ? cshRay[localRow + 2u] : 0.0);
        const float bnd = cshBound[localRow + 1u];
        const float3 pair = coulombPairRay(start + alpha * dir, dir, diag, bnd);
        const float oldCost = coulombPairCost(start, diag, bnd);
        result += float4(pair.x - oldCost, pair.yz, oldCost);
        for (uint j = 3u; j < count; ++j)
            result += boundedFrictionRay(cshRes[localRow + j], cshRay[localRow + j],
                                         cshDiag[localRow + j], cshBound[localRow + j], alpha);
        return result;
    }
    return cgRowRay(index, contactBase, elliptic, inverseFrictionRatio, alpha);
}

// Register-only 3-point ray evaluation from SRAM without allocating PreloadedRowRay local arrays.
void evalCompactSramCoulombRay3(uint localRow, float a0, float a1, float a2,
                                inout float3 sum0, inout float3 sum1, inout float3 sum2)
{
    const uint meta = cshRowMeta[localRow];
    const uint kind = meta & 0xffu;
    const uint count = (meta >> 8u) & 0xffu;
    const bool nonOwner = ((meta >> 16u) & 1u) != 0u;
    if (kind == EqualityRow || kind == ContactFrictionRow || nonOwner)
        return;

    const float diag0 = cshDiag[localRow];
    const float res0 = cshRes[localRow];
    const float ray0 = cshRay[localRow];
    if (isFrictionConstraint(kind))
    {
        const float loss = cshLoss[localRow];
        sum0 += boundedFrictionRay(res0, ray0, diag0, loss, a0).xyz;
        sum1 += boundedFrictionRay(res0, ray0, diag0, loss, a1).xyz;
        sum2 += boundedFrictionRay(res0, ray0, diag0, loss, a2).xyz;
        return;
    }

    sum0 += unilateralRay(res0, ray0, diag0, a0).xyz;
    sum1 += unilateralRay(res0, ray0, diag0, a1).xyz;
    sum2 += unilateralRay(res0, ray0, diag0, a2).xyz;
    if (count <= 1u)
        return;

    const float diag1 = cshDiag[localRow + 1u];
    const float bnd1 = cshBound[localRow + 1u];
    if (bnd1 > 0.0)
    {
        const float2 start = float2(cshRes[localRow + 1u], count > 2u ? cshRes[localRow + 2u] : 0.0);
        const float2 dir = float2(cshRay[localRow + 1u], count > 2u ? cshRay[localRow + 2u] : 0.0);
        const float oldCost = coulombPairCost(start, diag1, bnd1);
        const float3 p0 = coulombPairRay(start + a0 * dir, dir, diag1, bnd1);
        const float3 p1 = coulombPairRay(start + a1 * dir, dir, diag1, bnd1);
        const float3 p2 = coulombPairRay(start + a2 * dir, dir, diag1, bnd1);
        sum0 += float3(p0.x - oldCost, p0.yz);
        sum1 += float3(p1.x - oldCost, p1.yz);
        sum2 += float3(p2.x - oldCost, p2.yz);
    }
    for (uint j = 3u; j < count; ++j)
    {
        const float rj = cshRes[localRow + j];
        const float dj = cshRay[localRow + j];
        const float diagj = cshDiag[localRow + j];
        const float bndj = cshBound[localRow + j];
        if (bndj > 0.0)
        {
            sum0 += boundedFrictionRay(rj, dj, diagj, bndj, a0).xyz;
            sum1 += boundedFrictionRay(rj, dj, diagj, bndj, a1).xyz;
            sum2 += boundedFrictionRay(rj, dj, diagj, bndj, a2).xyz;
        }
    }
}

uint cholUpperIdx(uint r, uint c)
{
    return r * SceneBlockDofs - (r * (r - 1u)) / 2u + (c - r);
}

void assembleAndFactorCompactChol(uint world, uint block, uint starts[SceneBlockDofs],
                                  uint ends[SceneBlockDofs], bool sram, bool sramMass)
{
    float h[PackedBlockFactorWords];
    if (sramMass)
    {
        const uint mBase = block * PackedBlockFactorWords;
        [ForceUnroll]
        for (uint i = 0u; i < SceneBlockDofs; ++i)
            [ForceUnroll]
            for (uint k = i; k < SceneBlockDofs; ++k)
                h[cholUpperIdx(i, k)] = cshMass[mBase + sceneMassRow(k) + i];
    }
    else
    {
        const uint massBase = world * cgOptions[0].z + block * sceneMassRow(SceneBlockDofs);
        [ForceUnroll]
        for (uint i = 0u; i < SceneBlockDofs; ++i)
            [ForceUnroll]
            for (uint k = i; k < SceneBlockDofs; ++k)
                h[cholUpperIdx(i, k)] = massMatrix[massBase + sceneMassRow(k) + i];
    }

    const uint rowBase = world * settings[0].z;
    const uint entryBase = sram ? 0u : world * settings[0].w;
    uint cur[SceneBlockDofs];
    uint headRow[SceneBlockDofs];
    float headVal[SceneBlockDofs];
    [ForceUnroll]
    for (uint a = 0u; a < SceneBlockDofs; ++a)
    {
        cur[a] = starts[a];
        if (starts[a] < ends[a])
        {
            if (sram)
            {
                const uint packed = cshTransEntry[starts[a]];
                headRow[a] = packed >> 16u;
                headVal[a] = cshColVal[packed & 0xffffu];
            }
            else
            {
                const TransposedConstraint entry = transposeEntries[entryBase + starts[a]];
                headRow[a] = entry.row;
                headVal[a] = entry.value;
            }
        }
        else
        {
            headRow[a] = NoIndex;
            headVal[a] = 0.0;
        }
    }
    while (true)
    {
        uint minRow = headRow[0];
        [ForceUnroll]
        for (uint a = 1u; a < SceneBlockDofs; ++a)
            minRow = min(minRow, headRow[a]);
        if (minRow == NoIndex)
            break;

        float jacobian[SceneBlockDofs];
        [ForceUnroll]
        for (uint a = 0u; a < SceneBlockDofs; ++a)
        {
            float sum = 0.0;
            while (headRow[a] == minRow)
            {
                sum += headVal[a];
                const uint next = cur[a] + 1u;
                cur[a] = next;
                if (next < ends[a])
                {
                    if (sram)
                    {
                        const uint packed = cshTransEntry[next];
                        headRow[a] = packed >> 16u;
                        headVal[a] = cshColVal[packed & 0xffffu];
                    }
                    else
                    {
                        const TransposedConstraint entry = transposeEntries[entryBase + next];
                        headRow[a] = entry.row;
                        headVal[a] = entry.value;
                    }
                }
                else
                {
                    headRow[a] = NoIndex;
                }
            }
            jacobian[a] = sum;
        }
        const float weight = sram ? cshWeight[minRow] : constraintState[rowBase + minRow].weight;
        if (weight > 0.0)
        {
            [ForceUnroll]
            for (uint i = 0u; i < SceneBlockDofs; ++i)
                [ForceUnroll]
                for (uint k = i; k < SceneBlockDofs; ++k)
                    h[cholUpperIdx(i, k)] += weight * jacobian[i] * jacobian[k];
        }
    }

    [ForceUnroll]
    for (uint i = 0u; i < SceneBlockDofs; ++i)
    {
        float pivot = h[cholUpperIdx(i, i)];
        [ForceUnroll]
        for (uint k = 0u; k < i; ++k)
        {
            const float uki = h[cholUpperIdx(k, i)];
            pivot -= uki * uki;
        }
        const float diag = sqrt(max(pivot, CgMinValue));
        h[cholUpperIdx(i, i)] = diag;
        [ForceUnroll]
        for (uint j = i + 1u; j < SceneBlockDofs; ++j)
        {
            float val = h[cholUpperIdx(i, j)];
            [ForceUnroll]
            for (uint k = 0u; k < i; ++k)
                val -= h[cholUpperIdx(k, i)] * h[cholUpperIdx(k, j)];
            h[cholUpperIdx(i, j)] = val / diag;
        }
    }

    const uint cholBase = block * PackedBlockFactorWords;
    [ForceUnroll]
    for (uint w = 0u; w < PackedBlockFactorWords; ++w)
        cshChol[cholBase + w] = h[w];
}

void solveSramBlockChol(uint block, inout float values[SmallMassWidth])
{
    const uint cholBase = block * PackedBlockFactorWords;
    [ForceUnroll]
    for (uint i = 0u; i < SceneBlockDofs; ++i)
    {
        float val = values[i];
        [ForceUnroll]
        for (uint k = 0u; k < i; ++k)
            val -= cshChol[cholBase + cholUpperIdx(k, i)] * values[k];
        values[i] = val / cshChol[cholBase + cholUpperIdx(i, i)];
    }
    [ForceUnroll]
    for (uint rev = 0u; rev < SceneBlockDofs; ++rev)
    {
        const uint col = SceneBlockDofs - 1u - rev;
        float val = values[col];
        [ForceUnroll]
        for (uint k = col + 1u; k < SceneBlockDofs; ++k)
            val -= cshChol[cholBase + cholUpperIdx(col, k)] * values[k];
        values[col] = val / cshChol[cholBase + cholUpperIdx(col, col)];
    }
}

uint compactOwnerRowIndex(uint ownerCount, uint slot)
{
    return ownerCount <= CompactMaxOwnerRows ? cshOwnerRows[slot] : slot;
}

void solveCompactWorld(uint world, uint lane, uint nv, uint rCount, uint cCount, bool sram, bool sramMass,
                       inout CgWorld state)
{
    const uint dofBase = world * nv;
    const uint rowBase = world * settings[0].z;
    const uint entryBase = world * settings[0].w;
    const uint contactBase = world * settings[0].y;
    const bool elliptic = (settings[1].w & EllipticCone) != 0u;
    const bool coulomb = (settings[1].w & CoulombFriction) != 0u;
    const bool warm = (settings[1].w & DisableWarmstart) == 0u && rCount != 0u;

    float regAccel[CompactDofsPerLane];
    float regSmooth[CompactDofsPerLane];
    float regSmoothForce[CompactDofsPerLane];
    float regMa[CompactDofsPerLane];
    float regMv[CompactDofsPerLane];
    float regPrevG[CompactDofsPerLane];
    float regPrevP[CompactDofsPerLane];
    float regDir[CompactDofsPerLane];
    bool regActive[CompactDofsPerLane];

    uint activeMask = 0u;
    [ForceUnroll]
    for (uint k = 0u; k < CompactDofsPerLane; ++k)
    {
        const uint dof = lane + k * CompactWidth;
        if (dof < nv)
        {
            const uint body = world * settings[1].x + fuseDofs[dof].indices.x;
            const bool act = fuseBodyActivity[body].group == NoIndex;
            regActive[k] = act;
            if (act)
                activeMask |= 1u << k;
            const float sm = islandSmoothAcceleration[dofBase + dof];
            const float a0 = warm ? fuseWarmstart[dofBase + dof] : sm;
            regSmooth[k] = sm;
            regAccel[k] = a0;
            regSmoothForce[k] = smoothForce[dofBase + dof];
            cshDofA[dof] = a0;
            cshTransCursor[dof].store(0u);
        }
        else
        {
            regActive[k] = false;
            regSmooth[k] = 0.0;
            regAccel[k] = 0.0;
            regSmoothForce[k] = 0.0;
        }
        regMa[k] = 0.0;
        regMv[k] = 0.0;
        regPrevG[k] = 0.0;
        regPrevP[k] = 0.0;
        regDir[k] = 0.0;
    }
    cshActiveDofs[lane] = activeMask;
    if (lane == 0u)
        cshOwnerCount.store(0u);

    // Coalesced linear preload of active ConstraintColumn and ConstraintRow slices into SRAM
    if (sram)
    {
        for (uint idx = lane; idx < cCount; idx += CompactWidth)
        {
            const ConstraintColumn col = columns[entryBase + idx];
            cshColDof[idx] = col.dof;
            cshColVal[idx] = col.value;
        }
        for (uint r = lane; r < rCount; r += CompactWidth)
        {
            const ConstraintRow row = rows[rowBase + r];
            cshRowLayout[r] = (row.layout.x & 0xffffu) | (row.layout.y << 16u);
            cshRowRef[r] = -row.state.w;
            cshDiag[r] = row.diagonal;
            cshLoss[r] = row.frictionLoss;
            const bool contactBlock = elliptic && row.kind == ContactRow;
            const uint blockCnt = (contactBlock && row.layout.w == 0u) ? contacts[contactBase + row.layout.z].geometry.z : 0u;
            const uint nonOwner = (contactBlock && row.layout.w != 0u) ? 1u : 0u;
            cshRowMeta[r] = (row.kind & 0xffu) | ((blockCnt & 0xffu) << 8u) | (nonOwner << 16u);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Count transpose entries per DOF (from SRAM when sram==true)
    for (uint r = lane; r < rCount; r += CompactWidth)
    {
        if (sram)
        {
            const uint layout = cshRowLayout[r];
            const uint start = layout & 0xffffu;
            const uint len = layout >> 16u;
            for (uint c = 0u; c < len; ++c)
            {
                if (cshColVal[start + c] != 0.0)
                    cshTransCursor[cshColDof[start + c]].add(1u);
            }
        }
        else
        {
            const ConstraintRow row = rows[rowBase + r];
            const uint colBase = entryBase + row.layout.x;
            for (uint c = 0u; c < row.layout.y; ++c)
            {
                const ConstraintColumn col = columns[colBase + c];
                if (col.value != 0.0)
                    cshTransCursor[col.dof].add(1u);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Prefix-sum transpose offsets across <= 192 DOFs in 6 chunks of 32
    uint runningTotal = 0u;
    [ForceUnroll]
    for (uint chunk = 0u; chunk < CompactDofsPerLane; ++chunk)
    {
        const uint dof = chunk * CompactWidth + lane;
        const uint cnt = dof < nv ? cshTransCursor[dof].load() : 0u;
        uint start = 0u;
        uint chunkSum = 0u;
#ifndef INX_SHADER_TARGET_WGSL
        if (WaveGetLaneCount() == CompactWidth)
        {
            start = runningTotal + WavePrefixSum(cnt);
            chunkSum = WaveActiveSum(cnt);
        }
        else
#endif
        {
            cshReduceBuf[0][lane].x = asfloat(cnt);
            GroupMemoryBarrierWithGroupSync();
            [ForceUnroll]
            for (uint stride = 1u; stride < CompactWidth; stride <<= 1u)
            {
                const uint prev = lane >= stride ? asuint(cshReduceBuf[0][lane - stride].x) : 0u;
                GroupMemoryBarrierWithGroupSync();
                cshReduceBuf[0][lane].x = asfloat(asuint(cshReduceBuf[0][lane].x) + prev);
                GroupMemoryBarrierWithGroupSync();
            }
            const uint incl = asuint(cshReduceBuf[0][lane].x);
            chunkSum = asuint(cshReduceBuf[0][CompactWidth - 1u].x);
            GroupMemoryBarrierWithGroupSync();
            start = runningTotal + incl - cnt;
        }
        if (dof < nv)
        {
            cshTransOffsets[dof] = start;
            cshTransCursor[dof].store(start);
        }
        runningTotal += chunkSum;
    }
    if (lane == 0u)
        cshTransOffsets[nv] = runningTotal;
    if (sram && runningTotal > CompactSramMaxCols)
        sram = false;
    GroupMemoryBarrierWithGroupSync();

    // Scatter transpose entries once & evaluate initial rows
    const bool fullWave = compactFullWave();
    uint ownerRunning = 0u;
    for (uint base = 0u; base < rCount; base += CompactWidth)
    {
        const uint r = base + lane;
        bool isOwner = false;
        if (r < rCount)
        {
            if (sram)
            {
                const uint layout = cshRowLayout[r];
                const uint start = layout & 0xffffu;
                const uint len = layout >> 16u;
                for (uint c = 0u; c < len; ++c)
                {
                    const uint colIdx = start + c;
                    if (cshColVal[colIdx] != 0.0)
                    {
                        const uint pos = cshTransCursor[cshColDof[colIdx]].add(1u);
                        cshTransEntry[pos] = (r << 16u) | colIdx;
                    }
                }
                const uint meta = cshRowMeta[r];
                const uint kind = meta & 0xffu;
                const bool nonOwner = ((meta >> 16u) & 1u) != 0u;
                isOwner = (kind != ContactFrictionRow) && !nonOwner;
            }
            else
            {
                const ConstraintRow rv = rows[rowBase + r];
                const uint colBase = entryBase + rv.layout.x;
                for (uint c = 0u; c < rv.layout.y; ++c)
                {
                    const ConstraintColumn col = columns[colBase + c];
                    if (col.value != 0.0)
                    {
                        const uint pos = cshTransCursor[col.dof].add(1u);
                        transposeEntries[entryBase + pos] = {r, col.value};
                    }
                }
                isOwner = ownsContactBlock(rv) ? rv.layout.w == 0u : rv.kind != ContactFrictionRow;
            }
            evaluateCompactBlock<ResidualFromAcceleration>(world, r, 0.0, sram, false);
        }
#ifndef INX_SHADER_TARGET_WGSL
        if (fullWave)
        {
            const uint rank = WavePrefixCountBits(isOwner);
            const uint chunkOwners = WaveActiveCountBits(isOwner);
            if (isOwner && (ownerRunning + rank) < CompactMaxOwnerRows)
                cshOwnerRows[ownerRunning + rank] = r;
            ownerRunning += chunkOwners;
        }
        else
#endif
        {
            if (isOwner)
            {
                const uint slot = cshOwnerCount.add(1u);
                if (slot < CompactMaxOwnerRows)
                    cshOwnerRows[slot] = r;
            }
        }
    }
    [ForceUnroll]
    for (uint k = 0u; k < CompactDofsPerLane; ++k)
    {
        const uint dof = lane + k * CompactWidth;
        if (dof < nv && regActive[k])
            regMa[k] = multiplyCompactMassA(world, dof, nv, sramMass);
    }
    syncCompactRows(sram);

    uint ownerCount = ownerRunning;
    if (!fullWave)
    {
        ownerCount = compactBroadcast(cshOwnerCount.load(), lane);
        if (ownerCount > 1u && ownerCount <= CompactMaxOwnerRows)
        {
            uint vals[6];
            uint ranks[6];
            [ForceUnroll]
            for (uint s = 0u; s < 6u; ++s)
            {
                const uint idx = lane + s * CompactWidth;
                vals[s] = idx < ownerCount ? cshOwnerRows[idx] : NoIndex;
                ranks[s] = 0u;
            }
            for (uint j = 0u; j < ownerCount; ++j)
            {
                const uint other = cshOwnerRows[j];
                [ForceUnroll]
                for (uint s = 0u; s < 6u; ++s)
                    ranks[s] += uint(other < vals[s]);
            }
            GroupMemoryBarrierWithGroupSync();
            [ForceUnroll]
            for (uint s = 0u; s < 6u; ++s)
                if (vals[s] != NoIndex)
                    cshOwnerRows[ranks[s]] = vals[s];
            GroupMemoryBarrierWithGroupSync();
        }
    }
    const uint ownerLoopCount = ownerCount <= CompactMaxOwnerRows ? ownerCount : rCount;

    // MuJoCo primal warmstart guard
    if ((settings[1].w & DisableWarmstart) == 0u)
    {
        float gaussPart = 0.0;
        [ForceUnroll]
        for (uint k = 0u; k < CompactDofsPerLane; ++k)
        {
            const uint dof = lane + k * CompactWidth;
            if (dof < nv && regActive[k])
            {
                const float diff = regSmooth[k] - regAccel[k];
                cshDofB[dof] = diff;
                gaussPart += 0.5 * (-diff) * (regMa[k] - regSmoothForce[k]);
            }
            else if (dof < nv)
            {
                cshDofB[dof] = 0.0;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint r = lane; r < rCount; r += CompactWidth)
            writeCompactRay(world, r, sram);
        syncCompactRows(sram);

        const float gaussWarm = max(0.0, compactReduce1(float4(gaussPart, 0.0, 0.0, 0.0), lane).x);
        const float ratio = asfloat(settings[2u + world].y);
        float rowCostPart = 0.0;
        for (uint i = lane; i < ownerLoopCount; i += CompactWidth)
        {
            const uint localRow = compactOwnerRowIndex(ownerCount, i);
            const uint kind = sram ? (cshRowMeta[localRow] & 0xffu) : rows[rowBase + localRow].kind;
            if (kind == EqualityRow)
            {
                const float diag = sram ? cshDiag[localRow] : rows[rowBase + localRow].diagonal;
                const float res = sram ? cshRes[localRow] : constraintState[rowBase + localRow].residual;
                const float ray = sram ? cshRay[localRow] : constraintState[rowBase + localRow].ray;
                rowCostPart += diag * ray * (res + 0.5 * ray);
            }
            else if (kind != ContactFrictionRow)
            {
                rowCostPart += compactRowRay(world, localRow, elliptic, ratio, 1.0, sram).x;
            }
        }
        const float deltaCost = compactReduce1(float4(rowCostPart, 0.0, 0.0, 0.0), lane).x - gaussWarm;
        const uint warmDecision = compactBroadcast(gaussWarm == 0.0 ? 1u : (deltaCost < 0.0 ? 2u : 0u), lane);
        if (warmDecision == 1u)
        {
            for (uint i = lane; i < ownerLoopCount; i += CompactWidth)
                evaluateCompactBlock<ResidualFromColdSmooth>(world, compactOwnerRowIndex(ownerCount, i), 0.0, sram);
            syncCompactRows(sram);
        }
        else if (warmDecision == 2u)
        {
            [ForceUnroll]
            for (uint k = 0u; k < CompactDofsPerLane; ++k)
            {
                const uint dof = lane + k * CompactWidth;
                if (dof < nv && regActive[k])
                {
                    regAccel[k] = regSmooth[k];
                    cshDofA[dof] = regSmooth[k];
                }
            }
            GroupMemoryBarrierWithGroupSync();
            [ForceUnroll]
            for (uint k = 0u; k < CompactDofsPerLane; ++k)
            {
                const uint dof = lane + k * CompactWidth;
                if (dof < nv && regActive[k])
                    regMa[k] = multiplyCompactMassA(world, dof, nv, sramMass);
            }
            for (uint i = lane; i < ownerLoopCount; i += CompactWidth)
                evaluateCompactBlock<ResidualFromAcceleration>(world, compactOwnerRowIndex(ownerCount, i), 0.0, sram);
            syncCompactRows(sram);
        }
    }

    const uint blockCount = cgOptions[3].x;
    const uint iterationLimit = cgOptions[0].x;
    const float ratio = asfloat(settings[2u + world].y);
    const float2 tolerances = asfloat(settings[2u + world].zw);
    const uint lsLimit = cgOptions[0].y;

    for (uint iteration = 0u; iteration <= iterationLimit; ++iteration)
    {
        float laneGrad[CompactDofsPerLane];
        [ForceUnroll]
        for (uint k = 0u; k < CompactDofsPerLane; ++k)
        {
            const uint dof = lane + k * CompactWidth;
            if (dof < nv && regActive[k])
            {
                const uint start = cshTransOffsets[dof];
                const uint end = cshTransOffsets[dof + 1u];
                precise float force = 0.0;
                if (sram)
                {
                    if (iteration == 0u)
                        sortSramTransposeEntries(start, end);
                    for (uint e = start; e < end; ++e)
                    {
                        const uint packed = cshTransEntry[e];
                        force += cshColVal[packed & 0xffffu] * cshForce[packed >> 16u];
                    }
                }
                else
                {
                    if (iteration == 0u)
                        sortTransposeEntries(entryBase + start, entryBase + end);
                    for (uint e = entryBase + start; e < entryBase + end; ++e)
                    {
                        const TransposedConstraint entry = transposeEntries[e];
                        force += entry.value * constraintState[rowBase + entry.row].force;
                    }
                }
                const float g = regMa[k] - regSmoothForce[k] - force;
                laneGrad[k] = g;
                cshDofA[dof] = g;
            }
            else
            {
                laneGrad[k] = 0.0;
            }
        }
        if (iteration == 0u && !sram)
            syncConstraintRayStorage();
        else
            GroupMemoryBarrierWithGroupSync();

        if (lane < blockCount)
        {
            const uint first = SceneBlockDofs * lane;
            if (compactDofIsActive(first))
            {
                if (iteration < HessianRefreshIterations)
                {
                    uint starts[SceneBlockDofs];
                    uint ends[SceneBlockDofs];
                    [ForceUnroll]
                    for (uint a = 0u; a < SceneBlockDofs; ++a)
                    {
                        starts[a] = cshTransOffsets[first + a];
                        ends[a] = cshTransOffsets[first + a + 1u];
                    }
                    assembleAndFactorCompactChol(world, lane, starts, ends, sram, sramMass);
                }
                float values[SmallMassWidth];
                [ForceUnroll]
                for (uint a = 0u; a < SceneBlockDofs; ++a)
                    values[a] = cshDofA[first + a];
                solveSramBlockChol(lane, values);
                [ForceUnroll]
                for (uint a = 0u; a < SceneBlockDofs; ++a)
                    cshDofB[first + a] = values[a];
            }
        }
        GroupMemoryBarrierWithGroupSync();

        float4 dotPart = float4(0.0);
        float lanePrecond[CompactDofsPerLane];
        [ForceUnroll]
        for (uint k = 0u; k < CompactDofsPerLane; ++k)
        {
            const uint dof = lane + k * CompactWidth;
            if (dof < nv && regActive[k])
            {
                const float g = laneGrad[k];
                const float pg = cshDofB[dof];
                lanePrecond[k] = pg;
                dotPart += float4(g * (pg - regPrevP[k]), regPrevG[k] * regPrevP[k], g * g, g * pg);
            }
            else
            {
                lanePrecond[k] = 0.0;
            }
        }
        const float4 sums = compactReduce1(dotPart, lane);
        const uint status = cgStopStatus(world, state, sums);
        if (compactBroadcast(status, lane) != Running)
        {
            state.progress.y = status;
            break;
        }
        const float beta = cgDirectionBeta(state, sums);
        float normPart = 0.0;
        [ForceUnroll]
        for (uint k = 0u; k < CompactDofsPerLane; ++k)
        {
            const uint dof = lane + k * CompactWidth;
            if (dof < nv && regActive[k])
            {
                const float d = (state.progress.x == 0u) ? -lanePrecond[k] : (-lanePrecond[k] + beta * regDir[k]);
                regPrevG[k] = laneGrad[k];
                regPrevP[k] = lanePrecond[k];
                regDir[k] = d;
                cshDofB[dof] = d;
                normPart += d * d;
            }
            else if (dof < nv)
            {
                cshDofB[dof] = 0.0;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        float2 massGaussPart = float2(0.0);
        [ForceUnroll]
        for (uint k = 0u; k < CompactDofsPerLane; ++k)
        {
            const uint dof = lane + k * CompactWidth;
            if (dof < nv && regActive[k])
            {
                const float mv = multiplyCompactMassB(world, dof, nv, sramMass);
                regMv[k] = mv;
                massGaussPart += regDir[k] * float2(regMa[k] - regSmoothForce[k], mv);
            }
        }

        // Compute J * d across all active rows purely from SRAM when sram==true
        for (uint r = lane; r < rCount; r += CompactWidth)
            writeCompactRay(world, r, sram);
        syncCompactRows(sram);

        float2 eqPart = float2(0.0);
        float4 val0Part = float4(0.0);
        for (uint i = lane; i < ownerLoopCount; i += CompactWidth)
        {
            const uint localRow = compactOwnerRowIndex(ownerCount, i);
            const uint kind = sram ? (cshRowMeta[localRow] & 0xffu) : rows[rowBase + localRow].kind;
            if (kind == EqualityRow)
            {
                const float diag = sram ? cshDiag[localRow] : rows[rowBase + localRow].diagonal;
                const float res = sram ? cshRes[localRow] : constraintState[rowBase + localRow].residual;
                const float ray = sram ? cshRay[localRow] : constraintState[rowBase + localRow].ray;
                eqPart += (diag * ray) * float2(res, ray);
            }
            else if (kind != ContactFrictionRow)
            {
                val0Part += compactRowRay(world, localRow, elliptic, ratio, 0.0, sram);
            }
        }
        float4 reducedAux, rowTerms;
        compactReduce2(float4(normPart, massGaussPart + eqPart, 0.0), val0Part, lane, reducedAux, rowTerms);
        state.search.z = reducedAux.x;
        state.gauss = reducedAux.yz;

        const float4 initial = float4(rowTerms.x, rowTerms.y + state.gauss.x, rowTerms.z + state.gauss.y, rowTerms.w);
        const float noise = AlphaNoise * (sqrt(2.0 * max(0.0, initial.w) * max(0.0, initial.z - state.gauss.y)) +
                                          abs(state.gauss.x));
        const float lsTol = max(noise, max(tolerances.y * abs(initial.y),
                                           tolerances.x * tolerances.y * sqrt(state.search.z) / state.search.w));
        RayPoint best = {0.0, float3(0.0)};
        bool finished = initial.y >= -noise;
        if (compactBroadcast(uint(finished), lane) == 0u)
        {
            const RayPoint origin = {0.0, initial.xyz};
            const float alpha1 = newtonAlpha(origin);
            float4 sum1 = float4(0.0);
            for (uint i = lane; i < ownerLoopCount; i += CompactWidth)
                sum1 += compactRowRay(world, compactOwnerRowIndex(ownerCount, i), elliptic, ratio, alpha1, sram);
            sum1 = compactReduce1(sum1, lane);
            sum1.xyz += float3(alpha1 * (state.gauss.x + 0.5 * alpha1 * state.gauss.y),
                               state.gauss.x + alpha1 * state.gauss.y, state.gauss.y);
            const RayPoint trial = {alpha1, sum1.xyz};
            const float trialTol = max(lsTol, AlphaNoise * abs(alpha1 * origin.value.z));
            finished = acceptRay(best, trial, trialTol);
            if (trial.value.x < best.value.x)
                best = trial;
            RayPoint lo = trial.value.y < origin.value.y ? trial : origin;
            RayPoint hi = trial.value.y < origin.value.y ? origin : trial;
            for (uint ls = 0u; ls < lsLimit; ++ls)
            {
                if (compactBroadcast(uint(finished), lane) != 0u)
                    break;
                const float left = newtonAlpha(lo);
                const float right = newtonAlpha(hi);
                const float mid = 0.5 * (lo.alpha + hi.alpha);
                float3 sumL = float3(0.0);
                float3 sumR = float3(0.0);
                float3 sumM = float3(0.0);
                if (sram && coulomb)
                {
                    for (uint i = lane; i < ownerLoopCount; i += CompactWidth)
                        evalCompactSramCoulombRay3(compactOwnerRowIndex(ownerCount, i), left, right, mid,
                                                   sumL, sumR, sumM);
                }
                else
                {
                    for (uint i = lane; i < ownerLoopCount; i += CompactWidth)
                    {
                        const uint localRow = compactOwnerRowIndex(ownerCount, i);
                        const PreloadedRowRay p =
                            preloadRowRay(rowBase + localRow, contactBase, elliptic, ratio);
                        if (p.mode != PreloadRowSkipped)
                        {
                            sumL += evalPreloadedRowRay(p, left).xyz;
                            sumR += evalPreloadedRowRay(p, right).xyz;
                            sumM += evalPreloadedRowRay(p, mid).xyz;
                        }
                    }
                }
                compactReduceTriple3(sumL, sumR, sumM, lane, sumL, sumR, sumM);
                const RayPoint leftPt = {left, sumL + float3(left * (state.gauss.x + 0.5 * left * state.gauss.y),
                                                             state.gauss.x + left * state.gauss.y, state.gauss.y)};
                const RayPoint rightPt = {right, sumR + float3(right * (state.gauss.x + 0.5 * right * state.gauss.y),
                                                               state.gauss.x + right * state.gauss.y, state.gauss.y)};
                const RayPoint midPt = {mid, sumM + float3(mid * (state.gauss.x + 0.5 * mid * state.gauss.y),
                                                           state.gauss.x + mid * state.gauss.y, state.gauss.y)};
                RayPoint accepted = {0.0, float3(0.0)};
                const bool accL = acceptRay(accepted, leftPt, trialTol);
                const bool accR = acceptRay(accepted, rightPt, trialTol);
                const bool accM = acceptRay(accepted, midPt, trialTol);
                if (accL || accR || accM)
                {
                    best = accepted;
                    finished = true;
                }
                else
                {
                    const bool loL = tightenRay(lo, leftPt);
                    const bool loM = tightenRay(lo, midPt);
                    const bool loR = tightenRay(lo, rightPt);
                    const bool overshoot = hi.value.y < 0.0 && rightPt.value.y > 0.0;
                    const bool hiR = tightenRay(hi, rightPt);
                    if (overshoot)
                        hi = rightPt;
                    const bool hiM = tightenRay(hi, midPt);
                    const bool hiL = tightenRay(hi, leftPt);
                    const bool bracketDone = lo.value.y < 0.0 && hi.value.y > 0.0 && hi.alpha > lo.alpha &&
                                             (hi.alpha - lo.alpha) <= 1.0e-5 * max(1.0, hi.alpha);
                    finished = bracketDone || !(loL || loM || loR || overshoot || hiR || hiM || hiL);
                    if (lo.value.x < best.value.x)
                        best = lo;
                    if (hi.value.x < best.value.x)
                        best = hi;
                }
            }
        }
        state.progress.x += 1u;
        if (!finished)
            state.progress.w |= LineSearchLimit;
        state.search.xy = float2(best.alpha, -best.value.x);

        const float alpha = best.alpha;
        const bool freezeBound = state.progress.x >= HessianRefreshIterations;
        [ForceUnroll]
        for (uint k = 0u; k < CompactDofsPerLane; ++k)
        {
            if (lane + k * CompactWidth < nv && regActive[k])
            {
                regAccel[k] += alpha * regDir[k];
                regMa[k] += alpha * regMv[k];
            }
        }
        for (uint i = lane; i < ownerLoopCount; i += CompactWidth)
            evaluateCompactBlock<ResidualAlongRay>(world, compactOwnerRowIndex(ownerCount, i), alpha, sram, freezeBound);
        syncCompactRows(sram);
    }

    [ForceUnroll]
    for (uint k = 0u; k < CompactDofsPerLane; ++k)
    {
        const uint dof = lane + k * CompactWidth;
        if (dof < nv)
            cshDofA[dof] = regAccel[k];
    }
    if (sram)
    {
        for (uint r = lane; r < rCount; r += CompactWidth)
        {
            constraintState[rowBase + r].residual = cshRes[r];
            constraintState[rowBase + r].force = cshForce[r];
            constraintState[rowBase + r].bound = cshBound[r];
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

void runSeedSolveAndAdvanceLocalScene<let SceneDynamics : bool>(uint3 group, uint lane)
{
    const uint world = solverDispatchId(group).y;
    if (compactBroadcast(fixedDispatchWorldEnabled(world) ? 1u : 0u, lane) == 0u)
        return;

    const uint4 limits = settings[0];
    const uint4 cfg = settings[1];
    const uint nv = cfg.y;
    const uint rCount = rowCounts[2u * world].load();
    const uint cCount = rowCounts[2u * world + 1u].load();
    uint status = (rCount > limits.z || cCount > limits.w) ? CapacityExceeded
                                                           : ((rCount == 0u || nv == 0u) ? Converged : Running);

    const uint blockCount = cgOptions[3].x;
    const uint packedMass = cgOptions[0].z;
    const bool sramMass = SceneDynamics && (nv == blockCount * SceneBlockDofs) &&
                          (packedMass == blockCount * PackedBlockFactorWords) &&
                          (packedMass <= CompactMaxBlocks * PackedBlockFactorWords);

    float trace = 0.0;
    if (compactBroadcast(status, lane) == Running)
    {
        const uint massBase = world * packedMass;
        if (sramMass)
        {
            for (uint m = lane; m < packedMass; m += CompactWidth)
                cshMass[m] = massMatrix[massBase + m];
            GroupMemoryBarrierWithGroupSync();
            for (uint i = lane; i < nv; i += CompactWidth)
            {
                const uint blk = i / SceneBlockDofs;
                const uint ax = i % SceneBlockDofs;
                trace += cshMass[blk * PackedBlockFactorWords + sceneMassRow(ax) + ax];
            }
        }
        else
        {
            for (uint i = lane; i < nv; i += CompactWidth)
                trace += massMatrix[massBase + massTopology[nv + 2u + 2u * massTopology[i]]];
        }
        trace = compactReduce1(float4(trace, 0.0, 0.0, 0.0), lane).x;
    }
    CgWorld state = {uint4(0u, status, rCount, 0u), float4(0.0, 0.0, 0.0, 1.0 / max(CgMinValue, trace)), float2(0.0)};

    if (compactBroadcast(state.progress.y, lane) == Running)
    {
        const bool useSram = compactBroadcast(uint(rCount <= CompactSramMaxRows && cCount <= CompactSramMaxCols), lane) != 0u;
        solveCompactWorld(world, lane, nv, rCount, cCount, useSram, sramMass, state);
    }
    else if (status == Converged)
    {
        for (uint i = lane; i < nv; i += CompactWidth)
            cshDofA[i] = islandSmoothAcceleration[world * nv + i];
        GroupMemoryBarrierWithGroupSync();
    }

    if (lane == 0u && contactStepStatus[world] == 0u)
    {
        const uint2 lim = contactStepLimits(settings);
        contactStepStatus[world] = contactStepFailure(
            candidateCount[world] > lim.x, contactCounts[world] > lim.y,
            state.progress.y == CapacityExceeded,
            state.progress.y == InvalidFactor || state.progress.y == Running,
            narrowphaseStatus[world]);
    }
    syncConstraintRayStorage();
    if (compactBroadcast(contactStepStatus[world], lane) != 0u)
        return;

    const ModelDimensions dim = fuseDimensions[0];
    const float dt = fuseTimestep[world];
    if (SceneDynamics)
    {
        for (uint j = lane; j < dim.state.w; j += CompactWidth)
        {
            const JointModel joint = fuseJoints[j];
            const uint body = joint.indices.w;
            const uint localVel = joint.indices.z;
            const uint vel = world * dim.state.y + localVel;
            if (fuseBodyActivity[world * dim.state.z + body].group != NoIndex)
            {
                for (uint d = 0u; d < 6u; ++d)
                    fuseWarmstart[vel + d] = 0.0;
                continue;
            }
            const uint pos = world * dim.state.x + joint.indices.y;
            const float3 linearAccel = float3(cshDofA[localVel], cshDofA[localVel + 1u], cshDofA[localVel + 2u]);
            const float3 spinAccel = float3(cshDofA[localVel + 3u], cshDofA[localVel + 4u], cshDofA[localVel + 5u]);
            const SceneRigidState next = integrateSceneRigidBody(loadSceneRigidState(pos, vel, fuseQpos, fuseQvel),
                linearAccel, spinAccel, islandBodies[body].inertialPosition.xyz, fuseSceneMotion[body].velocityLimit,
                islandBodies[body].subtree.w, dt);
            storeSceneRigidState(next, pos, vel, fuseQpos, fuseQvel);
            for (uint axis = 0u; axis < 3u; ++axis)
            {
                fuseWarmstart[vel + axis] = linearAccel[axis];
                fuseWarmstart[vel + 3u + axis] = spinAccel[axis];
            }
        }
    }
    else
    {
        for (uint dof = lane; dof < dim.state.y; dof += CompactWidth)
        {
            const uint idx = world * dim.state.y + dof;
            if (fuseBodyActivity[world * dim.state.z + fuseDofs[dof].indices.x].group != NoIndex)
            {
                fuseWarmstart[idx] = 0.0;
            }
            else
            {
                const float a = cshDofA[dof];
                fuseQvel[idx] += a * dt;
                fuseWarmstart[idx] = a;
            }
        }
        syncConstraintRayStorage();

        for (uint j = lane; j < dim.state.w; j += CompactWidth)
        {
            const JointModel joint = fuseJoints[j];
            if (fuseBodyActivity[world * dim.state.z + joint.indices.w].group == NoIndex)
            {
                const uint pos = world * dim.state.x + joint.indices.y;
                const uint vel = world * dim.state.y + joint.indices.z;
                const uint type = joint.indices.x;
                float3 linear = float3(0.0);
                float3 angular = float3(0.0);
                if (type == JointFree)
                {
                    linear = float3(fuseQvel[vel], fuseQvel[vel + 1u], fuseQvel[vel + 2u]);
                    angular = float3(fuseQvel[vel + 3u], fuseQvel[vel + 4u], fuseQvel[vel + 5u]);
                }
                else if (type == JointBall)
                {
                    angular = float3(fuseQvel[vel], fuseQvel[vel + 1u], fuseQvel[vel + 2u]);
                }
                else
                {
                    linear.x = fuseQvel[vel];
                }
                integrateJointPosition(type, pos, linear, angular, dt, fuseQpos, fuseQpos);
            }
        }
    }
}

[shader("compute")]
[numthreads(CompactWidth, 1, 1)]
void cg_seed_solve_and_advance_local_scene(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    runSeedSolveAndAdvanceLocalScene<false>(group, lane);
}

[shader("compute")]
[numthreads(CompactWidth, 1, 1)]
void cg_seed_solve_and_advance_damped_local_scene(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    runSeedSolveAndAdvanceLocalScene<true>(group, lane);
}
