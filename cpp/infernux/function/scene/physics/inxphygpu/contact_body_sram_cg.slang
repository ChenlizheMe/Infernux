// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
// Two-warp (64-lane) body-blocked full-SRAM primal CG solver for articulated/compact worlds (<= 16 bodies)
// and cooperative scene islands (<= 10 bodies).

#pragma once

groupshared float bshDofA[BodySramMaxDofs];
groupshared float bshDofB[BodySramMaxDofs];
groupshared float bshDofSmooth[BodySramMaxDofs];
groupshared float bshChol[BodySramMaxBlocks * PackedBlockFactorWords];
groupshared float bshMass[BodySramMaxBlocks * PackedBlockFactorWords];
groupshared Atomic<uint> bshBodyCursor[BodySramMaxBlocks];
groupshared uint bshBodyOffsets[BodySramMaxBlocks + 1u];
groupshared Atomic<uint> bshActiveBlocks;
groupshared uint bshOwnerRows[BodySramMaxOwners];
groupshared Atomic<uint> bshOwnerCount;
groupshared float bshRes[BodySramMaxRows];
groupshared float bshRay[BodySramMaxRows];
groupshared float bshForce[BodySramMaxRows];
groupshared float bshWeight[BodySramMaxRows];
groupshared float bshBound[BodySramMaxRows];
groupshared float bshDiag[BodySramMaxRows];
groupshared float bshLoss[BodySramMaxRows];
groupshared float bshRowRef[BodySramMaxRows];
// Packed row metadata:
// [0..8]=refStart, [9..10]=refLen, [11..15]=blk0, [16..20]=blk1, [21..24]=kind, [25..28]=blockCnt, [29]=nonOwner
groupshared uint bshRowInfo[BodySramMaxRows];
groupshared float bshRefVal[BodySramMaxRefs * SceneBlockDofs];
groupshared uint bshBodyTrans[BodySramMaxRefs]; // (localRow << 16) | refSlot
groupshared Atomic<uint> bshFallbackCursor[BodySramMaxDofs];
groupshared uint bshFallbackOffsets[BodySramMaxDofs + 1u];
groupshared uint bshUniform;
groupshared uint bshWarpScan[2];
#ifdef INX_SHADER_TARGET_WGSL
groupshared float4 bshReduceTree[3][BodySramWidth];
#else
groupshared float4 bshWavePartials[6];
#endif

uint bodySramBroadcast<let Width : uint>(uint value, uint lane)
{
#ifndef INX_SHADER_TARGET_WGSL
    if (Width == 32u && WaveGetLaneCount() == 32u)
        return WaveReadLaneFirst(value);
#endif
    if (lane == 0u)
        bshUniform = value;
    GroupMemoryBarrierWithGroupSync();
    const uint result = workgroupUniformLoad(bshUniform);
    GroupMemoryBarrierWithGroupSync();
    return result;
}

float4 bodySramReduce1<let Width : uint>(float4 partial, uint lane)
{
#ifndef INX_SHADER_TARGET_WGSL
    if (WaveGetLaneCount() == 32u)
    {
        if (Width == 32u)
            return WaveActiveSum(partial);
        const float4 wsum = WaveActiveSum(partial);
        if (WaveIsFirstLane())
            bshWavePartials[lane >> 5u] = wsum;
        GroupMemoryBarrierWithGroupSync();
        const float4 res = bshWavePartials[0] + bshWavePartials[1];
        GroupMemoryBarrierWithGroupSync();
        return res;
    }
    return reduceCg(partial, lane, Width);
#else
    bshReduceTree[0][lane] = partial;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = Width / 2u; stride > 0u; stride >>= 1u)
    {
        if (lane < stride)
            bshReduceTree[0][lane] += bshReduceTree[0][lane + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    const float4 res = bshReduceTree[0][0];
    GroupMemoryBarrierWithGroupSync();
    return res;
#endif
}

void bodySramReduce2<let Width : uint>(float4 a, float4 b, uint lane, out float4 outA, out float4 outB)
{
#ifndef INX_SHADER_TARGET_WGSL
    if (WaveGetLaneCount() == 32u)
    {
        if (Width == 32u)
        {
            outA = WaveActiveSum(a);
            outB = WaveActiveSum(b);
            return;
        }
        const float4 wa = WaveActiveSum(a);
        const float4 wb = WaveActiveSum(b);
        const uint wid = lane >> 5u;
        if (WaveIsFirstLane())
        {
            bshWavePartials[2u * wid] = wa;
            bshWavePartials[2u * wid + 1u] = wb;
        }
        GroupMemoryBarrierWithGroupSync();
        outA = bshWavePartials[0] + bshWavePartials[2];
        outB = bshWavePartials[1] + bshWavePartials[3];
        GroupMemoryBarrierWithGroupSync();
        return;
    }
    outA = reduceCg(a, lane, Width);
    outB = reduceCg(b, lane, Width);
#else
    bshReduceTree[0][lane] = a;
    bshReduceTree[1][lane] = b;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = Width / 2u; stride > 0u; stride >>= 1u)
    {
        if (lane < stride)
        {
            bshReduceTree[0][lane] += bshReduceTree[0][lane + stride];
            bshReduceTree[1][lane] += bshReduceTree[1][lane + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    outA = bshReduceTree[0][0];
    outB = bshReduceTree[1][0];
    GroupMemoryBarrierWithGroupSync();
#endif
}

void bodySramReduceTriple3<let Width : uint>(float3 a, float3 b, float3 c, uint lane,
                                             out float3 outA, out float3 outB, out float3 outC)
{
#ifndef INX_SHADER_TARGET_WGSL
    if (WaveGetLaneCount() == 32u)
    {
        if (Width == 32u)
        {
            outA = WaveActiveSum(a);
            outB = WaveActiveSum(b);
            outC = WaveActiveSum(c);
            return;
        }
        const float3 wa = WaveActiveSum(a);
        const float3 wb = WaveActiveSum(b);
        const float3 wc = WaveActiveSum(c);
        const uint wid = lane >> 5u;
        if (WaveIsFirstLane())
        {
            bshWavePartials[3u * wid + 0u] = float4(wa, wb.x);
            bshWavePartials[3u * wid + 1u] = float4(wb.yz, wc.xy);
            bshWavePartials[3u * wid + 2u] = float4(wc.z, 0.0, 0.0, 0.0);
        }
        GroupMemoryBarrierWithGroupSync();
        const float4 r0 = bshWavePartials[0] + bshWavePartials[3];
        const float4 r1 = bshWavePartials[1] + bshWavePartials[4];
        const float4 r2 = bshWavePartials[2] + bshWavePartials[5];
        GroupMemoryBarrierWithGroupSync();
        outA = r0.xyz;
        outB = float3(r0.w, r1.xy);
        outC = float3(r1.zw, r2.x);
        return;
    }
    reduceCgTriple(a, b, c, lane, Width, outA, outB, outC);
#else
    bshReduceTree[0][lane] = float4(a, b.x);
    bshReduceTree[1][lane] = float4(b.yz, c.xy);
    bshReduceTree[2][lane] = float4(c.z, 0.0, 0.0, 0.0);
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = Width / 2u; stride > 0u; stride >>= 1u)
    {
        if (lane < stride)
        {
            bshReduceTree[0][lane] += bshReduceTree[0][lane + stride];
            bshReduceTree[1][lane] += bshReduceTree[1][lane + stride];
            bshReduceTree[2][lane] += bshReduceTree[2][lane + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    const float4 r0 = bshReduceTree[0][0];
    const float4 r1 = bshReduceTree[1][0];
    const float4 r2 = bshReduceTree[2][0];
    GroupMemoryBarrierWithGroupSync();
    outA = r0.xyz;
    outB = float3(r0.w, r1.xy);
    outC = float3(r1.zw, r2.x);
#endif
}

float multiplyBodySramMassA(uint dof)
{
    const uint block = dof / SceneBlockDofs;
    const uint axis = dof % SceneBlockDofs;
    const uint first = block * SceneBlockDofs;
    const uint base = block * PackedBlockFactorWords;
    const uint row = base + sceneMassRow(axis);
    float sum = bshMass[row + axis] * bshDofA[first + axis];
    for (uint col = axis; col != 0u;)
    {
        --col;
        sum += bshMass[row + col] * bshDofA[first + col];
    }
    for (uint col = axis + 1u; col < SceneBlockDofs; ++col)
        sum += bshMass[base + sceneMassRow(col) + axis] * bshDofA[first + col];
    return sum;
}

float multiplyBodySramMassB(uint dof)
{
    const uint block = dof / SceneBlockDofs;
    const uint axis = dof % SceneBlockDofs;
    const uint first = block * SceneBlockDofs;
    const uint base = block * PackedBlockFactorWords;
    const uint row = base + sceneMassRow(axis);
    float sum = bshMass[row + axis] * bshDofB[first + axis];
    for (uint col = axis; col != 0u;)
    {
        --col;
        sum += bshMass[row + col] * bshDofB[first + col];
    }
    for (uint col = axis + 1u; col < SceneBlockDofs; ++col)
        sum += bshMass[base + sceneMassRow(col) + axis] * bshDofB[first + col];
    return sum;
}

void sortBodySramTrans(uint start, uint end)
{
    const uint count = end - start;
    uint gap = 1u;
    while (gap < count / 3u)
        gap = 3u * gap + 1u;
    for (; gap != 0u; gap /= 3u)
    {
        for (uint i = start + gap; i < end; ++i)
        {
            const uint value = bshBodyTrans[i];
            uint at = i;
            while (at - start >= gap)
            {
                const uint earlier = bshBodyTrans[at - gap];
                if (value >= earlier)
                    break;
                bshBodyTrans[at] = earlier;
                at -= gap;
            }
            bshBodyTrans[at] = value;
        }
    }
}

float bodySramRowResidual<let Source : uint>(uint localRow, float alpha)
{
    if (Source == ResidualAlongRay)
        return bshRes[localRow] + alpha * bshRay[localRow];
    const uint info = bshRowInfo[localRow];
    const uint refStart = info & 0x1ffu;
    const uint refLen = (info >> 9u) & 0x3u;
    float residual = bshRowRef[localRow];
    if (refLen >= 1u)
    {
        const uint d0 = ((info >> 11u) & 0x1fu) * SceneBlockDofs;
        const uint j0 = refStart * SceneBlockDofs;
        [ForceUnroll]
        for (uint a = 0u; a < SceneBlockDofs; ++a)
        {
            const float acc = (Source == ResidualFromSmooth || Source == ResidualFromColdSmooth)
                                  ? bshDofSmooth[d0 + a]
                                  : bshDofA[d0 + a];
            residual += bshRefVal[j0 + a] * acc;
        }
        if (refLen >= 2u)
        {
            const uint d1 = ((info >> 16u) & 0x1fu) * SceneBlockDofs;
            const uint j1 = (refStart + 1u) * SceneBlockDofs;
            [ForceUnroll]
            for (uint a = 0u; a < SceneBlockDofs; ++a)
            {
                const float acc = (Source == ResidualFromSmooth || Source == ResidualFromColdSmooth)
                                      ? bshDofSmooth[d1 + a]
                                      : bshDofA[d1 + a];
                residual += bshRefVal[j1 + a] * acc;
            }
        }
    }
    return residual;
}

float2 writeBodySramRayAndEq(uint localRow)
{
    const uint info = bshRowInfo[localRow];
    const uint refStart = info & 0x1ffu;
    const uint refLen = (info >> 9u) & 0x3u;
    float ray = 0.0;
    if (refLen >= 1u)
    {
        const uint d0 = ((info >> 11u) & 0x1fu) * SceneBlockDofs;
        const uint j0 = refStart * SceneBlockDofs;
        [ForceUnroll]
        for (uint a = 0u; a < SceneBlockDofs; ++a)
            ray += bshRefVal[j0 + a] * bshDofB[d0 + a];
        if (refLen >= 2u)
        {
            const uint d1 = ((info >> 16u) & 0x1fu) * SceneBlockDofs;
            const uint j1 = (refStart + 1u) * SceneBlockDofs;
            [ForceUnroll]
            for (uint a = 0u; a < SceneBlockDofs; ++a)
                ray += bshRefVal[j1 + a] * bshDofB[d1 + a];
        }
    }
    bshRay[localRow] = ray;
    const uint kind = (info >> 21u) & 0xfu;
    if (kind == EqualityRow)
        return (bshDiag[localRow] * ray) * float2(bshRes[localRow], ray);
    return float2(0.0);
}

void evaluateBodySramBlock<let Source : uint>(uint localRow, float alpha, bool freezeBound)
{
    const uint info = bshRowInfo[localRow];
    const uint kind = (info >> 21u) & 0xfu;
    const uint count = (info >> 25u) & 0xfu;
    const bool nonOwner = ((info >> 29u) & 1u) != 0u;
    if (kind == ContactFrictionRow || nonOwner)
        return;

    const float diag0 = bshDiag[localRow];
    const float loss0 = bshLoss[localRow];
    const float res0 = bodySramRowResidual<Source>(localRow, alpha);

    if (count == 0u)
    {
        ConstraintEvaluation ev;
        if (kind == EqualityRow)
            ev = evaluateQuadratic(res0, diag0);
        else if (isFrictionConstraint(kind))
            ev = evaluateFriction(res0, diag0, loss0);
        else
            ev = evaluateUnilateral(res0, diag0);
        bshRes[localRow] = res0;
        if (Source != ResidualAlongRay)
            bshRay[localRow] = 0.0;
        bshForce[localRow] = ev.force;
        bshBound[localRow] = 0.0;
        bshWeight[localRow] = ev.state == QuadraticConstraint ? diag0 : 0.0;
        return;
    }

    const ConstraintEvaluation normal = evaluateUnilateral(res0, diag0);
    bshRes[localRow] = res0;
    if (Source != ResidualAlongRay)
        bshRay[localRow] = 0.0;
    bshForce[localRow] = normal.force;
    bshBound[localRow] = 0.0;
    bshWeight[localRow] = normal.state == QuadraticConstraint ? diag0 : 0.0;
    if (count <= 1u)
        return;

    const float normalForce = Source == ResidualFromColdSmooth ? 0.0 : max(0.0, normal.force);
    const bool pair = count > 2u;
    const float diag1 = bshDiag[localRow + 1u];
    const float loss1 = bshLoss[localRow + 1u];
    const float slipX = bodySramRowResidual<Source>(localRow + 1u, alpha);
    const float slipY = pair ? bodySramRowResidual<Source>(localRow + 2u, alpha) : 0.0;
    const float bound = freezeBound ? bshBound[localRow + 1u] : (loss1 * normalForce);
    const CoulombPairEvaluation friction = evaluateCoulombPair(float2(slipX, slipY), diag1, bound);
    const float effectiveBound = max(0.0, bound);
    bshRes[localRow + 1u] = slipX;
    if (Source != ResidualAlongRay)
        bshRay[localRow + 1u] = 0.0;
    bshForce[localRow + 1u] = friction.force.x;
    bshBound[localRow + 1u] = effectiveBound;
    bshWeight[localRow + 1u] = friction.weight;
    if (pair)
    {
        bshRes[localRow + 2u] = slipY;
        if (Source != ResidualAlongRay)
            bshRay[localRow + 2u] = 0.0;
        bshForce[localRow + 2u] = friction.force.y;
        bshBound[localRow + 2u] = effectiveBound;
        bshWeight[localRow + 2u] = friction.weight;
    }
    for (uint ordinal = 3u; ordinal < count; ++ordinal)
    {
        const uint comp = localRow + ordinal;
        const float sDiag = bshDiag[comp];
        const float sRes = bodySramRowResidual<Source>(comp, alpha);
        const float sBound = freezeBound ? bshBound[comp] : (bshLoss[comp] * normalForce);
        const ConstraintEvaluation sEval = evaluateFriction(sRes, sDiag, sBound);
        const float sWeight = sBound <= 0.0 ? 0.0 :
                              (sEval.state == QuadraticConstraint ? sDiag :
                               min(sDiag, sBound / max(abs(sRes), CgMinValue)));
        bshRes[comp] = sRes;
        if (Source != ResidualAlongRay)
            bshRay[comp] = 0.0;
        bshForce[comp] = sEval.force;
        bshBound[comp] = sBound;
        bshWeight[comp] = sWeight;
    }
}

float4 bodySramRowRay(uint localRow, float alpha)
{
    const uint info = bshRowInfo[localRow];
    const uint kind = (info >> 21u) & 0xfu;
    const uint count = (info >> 25u) & 0xfu;
    const bool nonOwner = ((info >> 29u) & 1u) != 0u;
    if (kind == EqualityRow || kind == ContactFrictionRow || nonOwner)
        return float4(0.0);

    const float diag0 = bshDiag[localRow];
    const float res0 = bshRes[localRow];
    const float ray0 = bshRay[localRow];
    if (isFrictionConstraint(kind))
        return boundedFrictionRay(res0, ray0, diag0, bshLoss[localRow], alpha);
    float4 result = unilateralRay(res0, ray0, diag0, alpha);
    if (count <= 1u)
        return result;

    const float diag1 = bshDiag[localRow + 1u];
    const float bnd1 = bshBound[localRow + 1u];
    if (bnd1 > 0.0)
    {
        const float2 start = float2(bshRes[localRow + 1u], count > 2u ? bshRes[localRow + 2u] : 0.0);
        const float2 dir = float2(bshRay[localRow + 1u], count > 2u ? bshRay[localRow + 2u] : 0.0);
        const float3 pair = coulombPairRay(start + alpha * dir, dir, diag1, bnd1);
        const float oldCost = coulombPairCost(start, diag1, bnd1);
        result += float4(pair.x - oldCost, pair.yz, oldCost);
    }
    for (uint j = 3u; j < count; ++j)
        result += boundedFrictionRay(bshRes[localRow + j], bshRay[localRow + j],
                                     bshDiag[localRow + j], bshBound[localRow + j], alpha);
    return result;
}

void evalBodySramCoulombRay3(uint localRow, float a0, float a1, float a2,
                             inout float3 sum0, inout float3 sum1, inout float3 sum2)
{
    const uint info = bshRowInfo[localRow];
    const uint kind = (info >> 21u) & 0xfu;
    const uint count = (info >> 25u) & 0xfu;
    const bool nonOwner = ((info >> 29u) & 1u) != 0u;
    if (kind == EqualityRow || kind == ContactFrictionRow || nonOwner)
        return;

    const float diag0 = bshDiag[localRow];
    const float res0 = bshRes[localRow];
    const float ray0 = bshRay[localRow];
    if (isFrictionConstraint(kind))
    {
        const float loss = bshLoss[localRow];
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

    const float diag1 = bshDiag[localRow + 1u];
    const float bnd1 = bshBound[localRow + 1u];
    if (bnd1 > 0.0)
    {
        const float2 start = float2(bshRes[localRow + 1u], count > 2u ? bshRes[localRow + 2u] : 0.0);
        const float2 dir = float2(bshRay[localRow + 1u], count > 2u ? bshRay[localRow + 2u] : 0.0);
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
        const float bndj = bshBound[localRow + j];
        if (bndj > 0.0)
        {
            const float rj = bshRes[localRow + j];
            const float dj = bshRay[localRow + j];
            const float diagj = bshDiag[localRow + j];
            sum0 += boundedFrictionRay(rj, dj, diagj, bndj, a0).xyz;
            sum1 += boundedFrictionRay(rj, dj, diagj, bndj, a1).xyz;
            sum2 += boundedFrictionRay(rj, dj, diagj, bndj, a2).xyz;
        }
    }
}

void assembleAndFactorBodySramChol(uint block)
{
    float h[PackedBlockFactorWords];
    const uint mBase = block * PackedBlockFactorWords;
    [ForceUnroll]
    for (uint i = 0u; i < SceneBlockDofs; ++i)
        [ForceUnroll]
        for (uint k = i; k < SceneBlockDofs; ++k)
            h[cholUpperIdx(i, k)] = bshMass[mBase + sceneMassRow(k) + i];

    const uint bStart = bshBodyOffsets[block];
    const uint bEnd = bshBodyOffsets[block + 1u];
    for (uint e = bStart; e < bEnd; ++e)
    {
        const uint packed = bshBodyTrans[e];
        const uint localRow = packed >> 16u;
        const float weight = bshWeight[localRow];
        if (weight > 0.0)
        {
            const uint jBase = (packed & 0xffffu) * SceneBlockDofs;
            float j[SceneBlockDofs];
            [ForceUnroll]
            for (uint a = 0u; a < SceneBlockDofs; ++a)
                j[a] = bshRefVal[jBase + a];
            [ForceUnroll]
            for (uint i = 0u; i < SceneBlockDofs; ++i)
                [ForceUnroll]
                for (uint k = i; k < SceneBlockDofs; ++k)
                    h[cholUpperIdx(i, k)] += weight * j[i] * j[k];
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
            bshChol[cholBase + w] = h[w];
}

void solveBodySramChol(uint block, inout float values[SmallMassWidth])
{
    const uint cholBase = block * PackedBlockFactorWords;
    [ForceUnroll]
    for (uint i = 0u; i < SceneBlockDofs; ++i)
    {
        float val = values[i];
        [ForceUnroll]
        for (uint k = 0u; k < i; ++k)
            val -= bshChol[cholBase + cholUpperIdx(k, i)] * values[k];
        values[i] = val / bshChol[cholBase + cholUpperIdx(i, i)];
    }
    [ForceUnroll]
    for (uint rev = 0u; rev < SceneBlockDofs; ++rev)
    {
        const uint col = SceneBlockDofs - 1u - rev;
        float val = values[col];
        [ForceUnroll]
        for (uint k = col + 1u; k < SceneBlockDofs; ++k)
            val -= bshChol[cholBase + cholUpperIdx(col, k)] * values[k];
        values[col] = val / bshChol[cholBase + cholUpperIdx(col, col)];
    }
}

uint bodySramOwnerRowIndex(uint ownerCount, uint slot)
{
    return ownerCount <= BodySramMaxOwners ? bshOwnerRows[slot] : slot;
}

// Shared full-SRAM primal CG solve core once bshMass, bshRefVal, bshRowInfo..bshRowRef,
// bshDofA, bshDofSmooth, bshBodyCursor counts, and per-lane reg* registers are initialized.
void runBodySramCgCore<let Width : uint, let DofsPerLane : uint>(
    uint world, uint lane, uint nv, uint blockCount, uint rCount,
    inout float regAccel[DofsPerLane],
    float regSmooth[DofsPerLane],
    float regSmoothForce[DofsPerLane],
    bool regActive[DofsPerLane],
    uint activeBlocksMask,
    inout CgWorld state)
{
    if (lane == 0u)
    {
        uint total = 0u;
        for (uint b = 0u; b < blockCount; ++b)
        {
            const uint cnt = bshBodyCursor[b].load();
            bshBodyOffsets[b] = total;
            bshBodyCursor[b].store(total);
            total += cnt;
        }
        bshBodyOffsets[blockCount] = total;
        bshOwnerCount.store(0u);
    }
    GroupMemoryBarrierWithGroupSync();

    // Scatter body-row incidence entries, evaluate initial constraint blocks, and record owner rows.
    for (uint r = lane; r < rCount; r += Width)
    {
        const uint info = bshRowInfo[r];
        const uint refStart = info & 0x1ffu;
        const uint refLen = (info >> 9u) & 0x3u;
        if (refLen >= 1u)
        {
            const uint blk0 = (info >> 11u) & 0x1fu;
            const uint pos0 = bshBodyCursor[blk0].add(1u);
            bshBodyTrans[pos0] = (r << 16u) | refStart;
            if (refLen >= 2u)
            {
                const uint blk1 = (info >> 16u) & 0x1fu;
                const uint pos1 = bshBodyCursor[blk1].add(1u);
                bshBodyTrans[pos1] = (r << 16u) | (refStart + 1u);
            }
        }
        evaluateBodySramBlock<ResidualFromAcceleration>(r, 0.0, false);

        const uint kind = (info >> 21u) & 0xfu;
        const bool nonOwner = ((info >> 29u) & 1u) != 0u;
        if (kind != EqualityRow && kind != ContactFrictionRow && !nonOwner)
        {
            const uint slot = bshOwnerCount.add(1u);
            if (slot < BodySramMaxOwners)
                bshOwnerRows[slot] = r;
        }
    }

    float regMa[DofsPerLane];
    float regMv[DofsPerLane];
    float regPrevG[DofsPerLane];
    float regPrevP[DofsPerLane];
    float regDir[DofsPerLane];
    [ForceUnroll]
    for (uint k = 0u; k < DofsPerLane; ++k)
    {
        const uint dof = lane + k * Width;
        regMa[k] = (dof < nv && regActive[k]) ? multiplyBodySramMassA(dof) : 0.0;
        regMv[k] = 0.0;
        regPrevG[k] = 0.0;
        regPrevP[k] = 0.0;
        regDir[k] = 0.0;
    }
    GroupMemoryBarrierWithGroupSync();

    // Canonicalize body incidence lists and owner row order once before iterations.
    if (lane < blockCount)
        sortBodySramTrans(bshBodyOffsets[lane], bshBodyOffsets[lane + 1u]);

    const uint ownerCount = bodySramBroadcast<Width>(bshOwnerCount.load(), lane);
    if (ownerCount > 1u && ownerCount <= BodySramMaxOwners)
    {
        static const uint OwnerSlots = (BodySramMaxOwners + Width - 1u) / Width;
        uint vals[OwnerSlots];
        uint ranks[OwnerSlots];
        [ForceUnroll]
        for (uint s = 0u; s < OwnerSlots; ++s)
        {
            const uint idx = lane + s * Width;
            vals[s] = idx < ownerCount ? bshOwnerRows[idx] : NoIndex;
            ranks[s] = 0u;
        }
        for (uint j = 0u; j < ownerCount; ++j)
        {
            const uint other = bshOwnerRows[j];
            [ForceUnroll]
            for (uint s = 0u; s < OwnerSlots; ++s)
                ranks[s] += uint(other < vals[s]);
        }
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll]
        for (uint s = 0u; s < OwnerSlots; ++s)
            if (vals[s] != NoIndex)
                bshOwnerRows[ranks[s]] = vals[s];
    }
    GroupMemoryBarrierWithGroupSync();
    const uint ownerLoopCount = ownerCount <= BodySramMaxOwners ? ownerCount : rCount;

    // MuJoCo primal warmstart guard
    if ((settings[1].w & DisableWarmstart) == 0u)
    {
        float gaussPart = 0.0;
        [ForceUnroll]
        for (uint k = 0u; k < DofsPerLane; ++k)
        {
            const uint dof = lane + k * Width;
            if (dof < nv && regActive[k])
            {
                const float diff = regSmooth[k] - regAccel[k];
                bshDofB[dof] = diff;
                gaussPart += 0.5 * (-diff) * (regMa[k] - regSmoothForce[k]);
            }
            else if (dof < nv)
            {
                bshDofB[dof] = 0.0;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        float eqWarmCost = 0.0;
        for (uint r = lane; r < rCount; r += Width)
        {
            const float2 eqRay = writeBodySramRayAndEq(r);
            eqWarmCost += eqRay.x + 0.5 * eqRay.y;
        }
        GroupMemoryBarrierWithGroupSync();

        const float gaussWarm = max(0.0, bodySramReduce1<Width>(float4(gaussPart, 0.0, 0.0, 0.0), lane).x);
        float rowCostPart = eqWarmCost;
        for (uint i = lane; i < ownerLoopCount; i += Width)
        {
            const uint localRow = bodySramOwnerRowIndex(ownerCount, i);
            rowCostPart += bodySramRowRay(localRow, 1.0).x;
        }
        const float deltaCost = bodySramReduce1<Width>(float4(rowCostPart, 0.0, 0.0, 0.0), lane).x - gaussWarm;
        const uint warmDecision = bodySramBroadcast<Width>(gaussWarm == 0.0 ? 1u : (deltaCost < 0.0 ? 2u : 0u), lane);
        if (warmDecision == 1u)
        {
            for (uint i = lane; i < ownerLoopCount; i += Width)
                evaluateBodySramBlock<ResidualFromColdSmooth>(bodySramOwnerRowIndex(ownerCount, i), 0.0, false);
            GroupMemoryBarrierWithGroupSync();
        }
        else if (warmDecision == 2u)
        {
            [ForceUnroll]
            for (uint k = 0u; k < DofsPerLane; ++k)
            {
                const uint dof = lane + k * Width;
                if (dof < nv && regActive[k])
                {
                    regAccel[k] = regSmooth[k];
                    bshDofA[dof] = regSmooth[k];
                }
            }
            GroupMemoryBarrierWithGroupSync();
            [ForceUnroll]
            for (uint k = 0u; k < DofsPerLane; ++k)
            {
                const uint dof = lane + k * Width;
                if (dof < nv && regActive[k])
                    regMa[k] = multiplyBodySramMassA(dof);
            }
            for (uint r = lane; r < rCount; r += Width)
                evaluateBodySramBlock<ResidualFromAcceleration>(r, 0.0, false);
            GroupMemoryBarrierWithGroupSync();
        }
    }

    const uint iterationLimit = cgOptions[0].x;
    const uint freezeStart = iterationLimit > 4u ? iterationLimit - 4u : iterationLimit;
    const float2 tolerances = asfloat(settings[2u + world].zw);
    const uint lsLimit = cgOptions[0].y;

    for (uint iteration = 0u; iteration <= iterationLimit; ++iteration)
    {
        float laneGrad[DofsPerLane];
        [ForceUnroll]
        for (uint k = 0u; k < DofsPerLane; ++k)
        {
            const uint dof = lane + k * Width;
            if (dof < nv && regActive[k])
            {
                const uint blk = dof / SceneBlockDofs;
                const uint axis = dof % SceneBlockDofs;
                const uint bStart = bshBodyOffsets[blk];
                const uint bEnd = bshBodyOffsets[blk + 1u];
                precise float force = 0.0;
                for (uint e = bStart; e < bEnd; ++e)
                {
                    const uint packed = bshBodyTrans[e];
                    force += bshRefVal[(packed & 0xffffu) * SceneBlockDofs + axis] * bshForce[packed >> 16u];
                }
                const float g = regMa[k] - regSmoothForce[k] - force;
                laneGrad[k] = g;
                bshDofA[dof] = g;
            }
            else
            {
                laneGrad[k] = 0.0;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (lane < blockCount && ((activeBlocksMask & (1u << lane)) != 0u))
        {
            if (iteration < HessianRefreshIterations)
                assembleAndFactorBodySramChol(lane);
            const uint first = SceneBlockDofs * lane;
            float values[SmallMassWidth];
            [ForceUnroll]
            for (uint a = 0u; a < SceneBlockDofs; ++a)
                values[a] = bshDofA[first + a];
            solveBodySramChol(lane, values);
            [ForceUnroll]
            for (uint a = 0u; a < SceneBlockDofs; ++a)
                bshDofB[first + a] = values[a];
        }
        GroupMemoryBarrierWithGroupSync();

        float4 dotPart = float4(0.0);
        float lanePrecond[DofsPerLane];
        [ForceUnroll]
        for (uint k = 0u; k < DofsPerLane; ++k)
        {
            const uint dof = lane + k * Width;
            if (dof < nv && regActive[k])
            {
                const float g = laneGrad[k];
                const float pg = bshDofB[dof];
                lanePrecond[k] = pg;
                dotPart += float4(g * (pg - regPrevP[k]), regPrevG[k] * regPrevP[k], g * g, g * pg);
            }
            else
            {
                lanePrecond[k] = 0.0;
            }
        }
        const float4 sums = bodySramReduce1<Width>(dotPart, lane);
        const uint status = cgStopStatus(world, state, sums);
        if (bodySramBroadcast<Width>(status, lane) != Running)
        {
            state.progress.y = status;
            break;
        }
        const float beta = cgDirectionBeta(state, sums);
        float normPart = 0.0;
        [ForceUnroll]
        for (uint k = 0u; k < DofsPerLane; ++k)
        {
            const uint dof = lane + k * Width;
            if (dof < nv && regActive[k])
            {
                const float d = (state.progress.x == 0u) ? -lanePrecond[k] : (-lanePrecond[k] + beta * regDir[k]);
                regPrevG[k] = laneGrad[k];
                regPrevP[k] = lanePrecond[k];
                regDir[k] = d;
                bshDofB[dof] = d;
                normPart += d * d;
            }
            else if (dof < nv)
            {
                bshDofB[dof] = 0.0;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        float2 massGaussPart = float2(0.0);
        [ForceUnroll]
        for (uint k = 0u; k < DofsPerLane; ++k)
        {
            const uint dof = lane + k * Width;
            if (dof < nv && regActive[k])
            {
                const float mv = multiplyBodySramMassB(dof);
                regMv[k] = mv;
                massGaussPart += regDir[k] * float2(regMa[k] - regSmoothForce[k], mv);
            }
        }

        float2 eqPart = float2(0.0);
        for (uint r = lane; r < rCount; r += Width)
            eqPart += writeBodySramRayAndEq(r);
        GroupMemoryBarrierWithGroupSync();

        float4 val0Part = float4(0.0);
        for (uint i = lane; i < ownerLoopCount; i += Width)
            val0Part += bodySramRowRay(bodySramOwnerRowIndex(ownerCount, i), 0.0);
        float4 reducedAux, rowTerms;
        bodySramReduce2<Width>(float4(normPart, massGaussPart + eqPart, 0.0), val0Part, lane, reducedAux, rowTerms);
        state.search.z = reducedAux.x;
        state.gauss = reducedAux.yz;

        const float4 initial = float4(rowTerms.x, rowTerms.y + state.gauss.x, rowTerms.z + state.gauss.y, rowTerms.w);
        const float noise = AlphaNoise * (sqrt(2.0 * max(0.0, initial.w) * max(0.0, initial.z - state.gauss.y)) +
                                          abs(state.gauss.x));
        const float lsTol = max(noise, max(tolerances.y * abs(initial.y),
                                           tolerances.x * tolerances.y * sqrt(state.search.z) / state.search.w));
        RayPoint best = {0.0, float3(0.0)};
        bool finished = initial.y >= -noise;
        if (bodySramBroadcast<Width>(uint(finished), lane) == 0u)
        {
            const RayPoint origin = {0.0, initial.xyz};
            const float alpha1 = newtonAlpha(origin);
            float4 sum1 = float4(0.0);
            for (uint i = lane; i < ownerLoopCount; i += Width)
                sum1 += bodySramRowRay(bodySramOwnerRowIndex(ownerCount, i), alpha1);
            sum1 = bodySramReduce1<Width>(sum1, lane);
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
                if (bodySramBroadcast<Width>(uint(finished), lane) != 0u)
                    break;
                const float left = newtonAlpha(lo);
                const float right = newtonAlpha(hi);
                const float mid = 0.5 * (lo.alpha + hi.alpha);
                float3 sumL = float3(0.0);
                float3 sumR = float3(0.0);
                float3 sumM = float3(0.0);
                for (uint i = lane; i < ownerLoopCount; i += Width)
                    evalBodySramCoulombRay3(bodySramOwnerRowIndex(ownerCount, i), left, right, mid,
                                            sumL, sumR, sumM);
                bodySramReduceTriple3<Width>(sumL, sumR, sumM, lane, sumL, sumR, sumM);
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
        const bool freezeBound = state.progress.x >= freezeStart;
        [ForceUnroll]
        for (uint k = 0u; k < DofsPerLane; ++k)
        {
            if (lane + k * Width < nv && regActive[k])
            {
                regAccel[k] += alpha * regDir[k];
                regMa[k] += alpha * regMv[k];
            }
        }
        for (uint r = lane; r < rCount; r += Width)
        {
            const uint info = bshRowInfo[r];
            const uint kind = (info >> 21u) & 0xfu;
            if (kind == EqualityRow)
            {
                const float res = bshRes[r] + alpha * bshRay[r];
                bshRes[r] = res;
                bshForce[r] = -bshDiag[r] * res;
            }
        }
        for (uint i = lane; i < ownerLoopCount; i += Width)
            evaluateBodySramBlock<ResidualAlongRay>(bodySramOwnerRowIndex(ownerCount, i), alpha, freezeBound);
        GroupMemoryBarrierWithGroupSync();
    }

    [ForceUnroll]
    for (uint k = 0u; k < DofsPerLane; ++k)
    {
        const uint dof = lane + k * Width;
        if (dof < nv)
            bshDofA[dof] = regAccel[k];
    }
    GroupMemoryBarrierWithGroupSync();
}

float bodyFallbackRowResidual<let Source : uint>(uint world, uint localRow, float alpha)
{
    const uint rowIdx = world * settings[0].z + localRow;
    if (Source == ResidualAlongRay)
    {
        const ConstraintSolveState old = constraintState[rowIdx];
        return old.residual + alpha * old.ray;
    }
    const ConstraintRow row = rows[rowIdx];
    const uint colBase = world * settings[0].w + row.layout.x;
    float residual = -row.state.w;
    for (uint col = 0u; col < row.layout.y; ++col)
    {
        const ConstraintColumn entry = columns[colBase + col];
        const float a = (Source == ResidualFromSmooth || Source == ResidualFromColdSmooth)
                            ? bshDofSmooth[entry.dof]
                            : bshDofA[entry.dof];
        residual += entry.value * a;
    }
    return residual;
}

void writeBodyFallbackRow<let Source : uint>(uint world, uint localRow, float residual,
                                             ConstraintEvaluation value, float bound = 0.0,
                                             float weight = 0.0)
{
    const uint index = world * settings[0].z + localRow;
    const float ray = Source == ResidualAlongRay ? constraintState[index].ray : 0.0;
    constraintState[index] = {residual, ray, value.force, value.state, bound, weight};
}

void evaluateBodyFallbackBlock<let Source : uint>(uint world, uint localRow, float alpha, bool freezeBound)
{
    const uint rowBase = world * settings[0].z;
    const uint index = rowBase + localRow;
    const ConstraintRow row = rows[index];
    if (!ownsContactBlock(row))
    {
        if (row.kind == ContactFrictionRow)
            return;
        const float residual = bodyFallbackRowResidual<Source>(world, localRow, alpha);
        const ConstraintEvaluation eval = evaluateScalarRow(row, residual);
        writeBodyFallbackRow<Source>(world, localRow, residual, eval, 0.0,
                                     eval.state == QuadraticConstraint ? row.diagonal : 0.0);
        return;
    }
    if (row.layout.w != 0u)
        return;
    const Contact contact = contacts[world * settings[0].y + row.layout.z];
    const uint count = contact.geometry.z;
    if (usesCoulombFriction())
    {
        const float normalResidual = bodyFallbackRowResidual<Source>(world, localRow, alpha);
        const ConstraintEvaluation normal = evaluateScalarRow(row, normalResidual);
        writeBodyFallbackRow<Source>(world, localRow, normalResidual, normal, 0.0,
                                     normal.state == QuadraticConstraint ? row.diagonal : 0.0);
        const float normalForce = Source == ResidualFromColdSmooth ? 0.0 : max(0.0, normal.force);
        const ConstraintRow first = rows[index + 1u];
        const bool pair = count > 2u;
        const float2 slip = float2(bodyFallbackRowResidual<Source>(world, localRow + 1u, alpha),
                                   pair ? bodyFallbackRowResidual<Source>(world, localRow + 2u, alpha) : 0.0);
        const float bound = freezeBound ? constraintState[index + 1u].bound : (first.frictionLoss * normalForce);
        const CoulombPairEvaluation friction = evaluateCoulombPair(slip, first.diagonal, bound);
        const float effectiveBound = max(0.0, bound);
        writeBodyFallbackRow<Source>(world, localRow + 1u, slip.x, {friction.force.x, 0.0, friction.state},
            effectiveBound, friction.weight);
        if (pair)
            writeBodyFallbackRow<Source>(world, localRow + 2u, slip.y, {friction.force.y, 0.0, friction.state},
                effectiveBound, friction.weight);
        for (uint ordinal = 3u; ordinal < count; ++ordinal)
        {
            const uint compLocal = localRow + ordinal;
            const ConstraintRow spin = rows[rowBase + compLocal];
            const float residual = bodyFallbackRowResidual<Source>(world, compLocal, alpha);
            const float spinBound = freezeBound ? constraintState[rowBase + compLocal].bound
                                                : (spin.frictionLoss * normalForce);
            const ConstraintEvaluation spinEval = evaluateFriction(residual, spin.diagonal, spinBound);
            const float spinWeight = spinBound <= 0.0 ? 0.0
                                     : (spinEval.state == QuadraticConstraint ? spin.diagonal
                                        : min(spin.diagonal, spinBound / max(abs(residual), CgMinValue)));
            writeBodyFallbackRow<Source>(world, compLocal, residual, spinEval, spinBound, spinWeight);
        }
        return;
    }
    if (count == 1u)
    {
        const float residual = bodyFallbackRowResidual<Source>(world, localRow, alpha);
        const ConstraintEvaluation eval = evaluateScalarRow(row, residual);
        writeBodyFallbackRow<Source>(world, localRow, residual, eval, 0.0,
                                     eval.state == QuadraticConstraint ? row.diagonal : 0.0);
        return;
    }
    float residuals[6];
    residuals[0] = bodyFallbackRowResidual<Source>(world, localRow, alpha);
    float tangentSquared = 0.0;
    for (uint ordinal = 1u; ordinal < count; ++ordinal)
    {
        const float r = bodyFallbackRowResidual<Source>(world, localRow + ordinal, alpha);
        residuals[ordinal] = r;
        const float val = r * contactFriction(contact, ordinal - 1u);
        tangentSquared += val * val;
    }
    const float mu = contact.friction.x * asfloat(settings[2u + world].y);
    const EllipticConeEvaluation cone = evaluateEllipticCone(residuals[0], tangentSquared, row.diagonal, mu);
    if (cone.state == SatisfiedConstraint)
    {
        for (uint ordinal = 0u; ordinal < count; ++ordinal)
            writeBodyFallbackRow<Source>(world, localRow + ordinal, residuals[ordinal], SatisfiedRow, 0.0, 0.0);
    }
    else if (cone.state == QuadraticConstraint)
    {
        for (uint ordinal = 0u; ordinal < count; ++ordinal)
        {
            const float diag = rows[index + ordinal].diagonal;
            const ConstraintEvaluation ev = evaluateQuadratic(residuals[ordinal], diag);
            writeBodyFallbackRow<Source>(world, localRow + ordinal, residuals[ordinal], ev, 0.0, diag);
        }
    }
    else
    {
        writeBodyFallbackRow<Source>(world, localRow, residuals[0], {cone.force, cone.cost, cone.state}, 0.0, 0.0);
        for (uint ordinal = 1u; ordinal < count; ++ordinal)
        {
            const float fr = contactFriction(contact, ordinal - 1u);
            const float compForce = ellipticTangentForce(cone, residuals[ordinal], fr);
            writeBodyFallbackRow<Source>(world, localRow + ordinal, residuals[ordinal],
                                         {compForce, 0.0, EllipticMiddleState}, 0.0, 0.0);
        }
    }
}

// Global-row fallback for <= 16-body compact worlds when rows > 160 or columns > 1920.
void solveArticulatedWorldFallback(uint world, uint lane, uint nv, uint blockCount, uint rCount,
                                   inout float regAccel[BodySramDofsPerLane],
                                   float regSmooth[BodySramDofsPerLane],
                                   float regSmoothForce[BodySramDofsPerLane],
                                   bool regActive[BodySramDofsPerLane],
                                   uint activeBlocksMask,
                                   inout CgWorld state)
{
    const uint rowBase = world * settings[0].z;
    const uint entryBase = world * settings[0].w;
    const uint contactBase = world * settings[0].y;
    const bool elliptic = (settings[1].w & EllipticCone) != 0u;

    [ForceUnroll]
    for (uint k = 0u; k < BodySramDofsPerLane; ++k)
    {
        const uint dof = lane + k * BodySramWidth;
        if (dof < nv)
            bshFallbackCursor[dof].store(0u);
    }
    if (lane == 0u)
        bshOwnerCount.store(0u);
    GroupMemoryBarrierWithGroupSync();

    for (uint r = lane; r < rCount; r += BodySramWidth)
    {
        const ConstraintRow rv = rows[rowBase + r];
        const uint colBase = entryBase + rv.layout.x;
        for (uint c = 0u; c < rv.layout.y; ++c)
        {
            const ConstraintColumn col = columns[colBase + c];
            if (col.value != 0.0)
                bshFallbackCursor[col.dof].add(1u);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (lane == 0u)
    {
        uint total = 0u;
        for (uint d = 0u; d < nv; ++d)
        {
            const uint cnt = bshFallbackCursor[d].load();
            bshFallbackOffsets[d] = total;
            bshFallbackCursor[d].store(total);
            total += cnt;
        }
        bshFallbackOffsets[nv] = total;
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint r = lane; r < rCount; r += BodySramWidth)
    {
        const ConstraintRow rv = rows[rowBase + r];
        const uint colBase = entryBase + rv.layout.x;
        for (uint c = 0u; c < rv.layout.y; ++c)
        {
            const ConstraintColumn col = columns[colBase + c];
            if (col.value != 0.0)
            {
                const uint pos = bshFallbackCursor[col.dof].add(1u);
                transposeEntries[entryBase + pos] = {r, col.value};
            }
        }
        evaluateBodyFallbackBlock<ResidualFromAcceleration>(world, r, 0.0, false);
        const bool isOwner = ownsContactBlock(rv) ? rv.layout.w == 0u : rv.kind != ContactFrictionRow;
        if (isOwner)
        {
            const uint slot = bshOwnerCount.add(1u);
            if (slot < BodySramMaxOwners)
                bshOwnerRows[slot] = r;
        }
    }

    float regMa[BodySramDofsPerLane];
    float regMv[BodySramDofsPerLane];
    float regPrevG[BodySramDofsPerLane];
    float regPrevP[BodySramDofsPerLane];
    float regDir[BodySramDofsPerLane];
    [ForceUnroll]
    for (uint k = 0u; k < BodySramDofsPerLane; ++k)
    {
        const uint dof = lane + k * BodySramWidth;
        regMa[k] = (dof < nv && regActive[k]) ? multiplyBodySramMassA(dof) : 0.0;
        regMv[k] = 0.0;
        regPrevG[k] = 0.0;
        regPrevP[k] = 0.0;
        regDir[k] = 0.0;
    }
    syncConstraintRayStorage();

    const uint ownerCount = bodySramBroadcast<BodySramWidth>(bshOwnerCount.load(), lane);
    const uint ownerLoopCount = ownerCount <= BodySramMaxOwners ? ownerCount : rCount;
    const uint iterationLimit = cgOptions[0].x;
    const uint freezeStart = iterationLimit > 4u ? iterationLimit - 4u : iterationLimit;
    const float ratio = asfloat(settings[2u + world].y);
    const float2 tolerances = asfloat(settings[2u + world].zw);
    const uint lsLimit = cgOptions[0].y;

    for (uint iteration = 0u; iteration <= iterationLimit; ++iteration)
    {
        float laneGrad[BodySramDofsPerLane];
        [ForceUnroll]
        for (uint k = 0u; k < BodySramDofsPerLane; ++k)
        {
            const uint dof = lane + k * BodySramWidth;
            if (dof < nv && regActive[k])
            {
                const uint start = entryBase + bshFallbackOffsets[dof];
                const uint end = entryBase + bshFallbackOffsets[dof + 1u];
                if (iteration == 0u)
                    sortTransposeEntries(start, end);
                precise float force = 0.0;
                for (uint e = start; e < end; ++e)
                {
                    const TransposedConstraint entry = transposeEntries[e];
                    force += entry.value * constraintState[rowBase + entry.row].force;
                }
                const float g = regMa[k] - regSmoothForce[k] - force;
                laneGrad[k] = g;
                bshDofA[dof] = g;
            }
            else
            {
                laneGrad[k] = 0.0;
            }
        }
        if (iteration == 0u)
            syncConstraintRayStorage();
        else
            GroupMemoryBarrierWithGroupSync();

        if (lane < blockCount && ((activeBlocksMask & (1u << lane)) != 0u))
        {
            const uint first = SceneBlockDofs * lane;
            if (iteration < HessianRefreshIterations)
            {
                uint starts[SceneBlockDofs];
                uint ends[SceneBlockDofs];
                [ForceUnroll]
                for (uint a = 0u; a < SceneBlockDofs; ++a)
                {
                    starts[a] = entryBase + bshFallbackOffsets[first + a];
                    ends[a] = entryBase + bshFallbackOffsets[first + a + 1u];
                }
                float hessian[BlockHessianWords];
                [ForceUnroll]
                for (uint idx = 0u; idx < BlockHessianWords; ++idx)
                    hessian[idx] = 0.0;
                const uint mBase = lane * PackedBlockFactorWords;
                [ForceUnroll]
                for (uint i = 0u; i < SceneBlockDofs; ++i)
                    [ForceUnroll]
                    for (uint kc = i; kc < SceneBlockDofs; ++kc)
                        hessian[i * SceneBlockDofs + kc] = bshMass[mBase + sceneMassRow(kc) + i];
                assembleBlockHessianFromTranspose(world, starts, ends, hessian);
                [ForceUnroll]
                for (uint i = 0u; i < SceneBlockDofs; ++i)
                {
                    float pivot = hessian[i * SceneBlockDofs + i];
                    [ForceUnroll]
                    for (uint kc = 0u; kc < i; ++kc)
                        pivot -= hessian[kc * SceneBlockDofs + i] * hessian[kc * SceneBlockDofs + i];
                    const float diag = sqrt(max(pivot, CgMinValue));
                    hessian[i * SceneBlockDofs + i] = diag;
                    [ForceUnroll]
                    for (uint j = i + 1u; j < SceneBlockDofs; ++j)
                    {
                        float val = hessian[i * SceneBlockDofs + j];
                        [ForceUnroll]
                        for (uint kc = 0u; kc < i; ++kc)
                            val -= hessian[kc * SceneBlockDofs + i] * hessian[kc * SceneBlockDofs + j];
                        hessian[i * SceneBlockDofs + j] = val / diag;
                    }
                }
                [ForceUnroll]
                for (uint i = 0u; i < SceneBlockDofs; ++i)
                    [ForceUnroll]
                    for (uint j = i; j < SceneBlockDofs; ++j)
                        bshChol[lane * PackedBlockFactorWords + cholUpperIdx(i, j)] = hessian[i * SceneBlockDofs + j];
            }
            float values[SmallMassWidth];
            [ForceUnroll]
            for (uint a = 0u; a < SceneBlockDofs; ++a)
                values[a] = bshDofA[first + a];
            solveBodySramChol(lane, values);
            [ForceUnroll]
            for (uint a = 0u; a < SceneBlockDofs; ++a)
                bshDofB[first + a] = values[a];
        }
        GroupMemoryBarrierWithGroupSync();

        float4 dotPart = float4(0.0);
        float lanePrecond[BodySramDofsPerLane];
        [ForceUnroll]
        for (uint k = 0u; k < BodySramDofsPerLane; ++k)
        {
            const uint dof = lane + k * BodySramWidth;
            if (dof < nv && regActive[k])
            {
                const float g = laneGrad[k];
                const float pg = bshDofB[dof];
                lanePrecond[k] = pg;
                dotPart += float4(g * (pg - regPrevP[k]), regPrevG[k] * regPrevP[k], g * g, g * pg);
            }
            else
            {
                lanePrecond[k] = 0.0;
            }
        }
        const float4 sums = bodySramReduce1<BodySramWidth>(dotPart, lane);
        const uint status = cgStopStatus(world, state, sums);
        if (bodySramBroadcast<BodySramWidth>(status, lane) != Running)
        {
            state.progress.y = status;
            break;
        }
        const float beta = cgDirectionBeta(state, sums);
        float normPart = 0.0;
        [ForceUnroll]
        for (uint k = 0u; k < BodySramDofsPerLane; ++k)
        {
            const uint dof = lane + k * BodySramWidth;
            if (dof < nv && regActive[k])
            {
                const float d = (state.progress.x == 0u) ? -lanePrecond[k] : (-lanePrecond[k] + beta * regDir[k]);
                regPrevG[k] = laneGrad[k];
                regPrevP[k] = lanePrecond[k];
                regDir[k] = d;
                bshDofB[dof] = d;
                normPart += d * d;
            }
            else if (dof < nv)
            {
                bshDofB[dof] = 0.0;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        float2 massGaussPart = float2(0.0);
        [ForceUnroll]
        for (uint k = 0u; k < BodySramDofsPerLane; ++k)
        {
            const uint dof = lane + k * BodySramWidth;
            if (dof < nv && regActive[k])
            {
                const float mv = multiplyBodySramMassB(dof);
                regMv[k] = mv;
                massGaussPart += regDir[k] * float2(regMa[k] - regSmoothForce[k], mv);
            }
        }
        for (uint r = lane; r < rCount; r += BodySramWidth)
        {
            const ConstraintRow rv = rows[rowBase + r];
            const uint colBase = entryBase + rv.layout.x;
            float ray = 0.0;
            for (uint c = 0u; c < rv.layout.y; ++c)
            {
                const ConstraintColumn col = columns[colBase + c];
                ray += col.value * bshDofB[col.dof];
            }
            constraintState[rowBase + r].ray = ray;
        }
        syncConstraintRayStorage();

        float2 eqPart = float2(0.0);
        float4 val0Part = float4(0.0);
        for (uint i = lane; i < ownerLoopCount; i += BodySramWidth)
        {
            const uint localRow = bodySramOwnerRowIndex(ownerCount, i);
            const ConstraintRow rv = rows[rowBase + localRow];
            if (rv.kind == EqualityRow)
            {
                const ConstraintSolveState cs = constraintState[rowBase + localRow];
                eqPart += (rv.diagonal * cs.ray) * float2(cs.residual, cs.ray);
            }
            else if (rv.kind != ContactFrictionRow)
            {
                val0Part += cgRowRay(rowBase + localRow, contactBase, elliptic, ratio, 0.0);
            }
        }
        float4 reducedAux, rowTerms;
        bodySramReduce2<BodySramWidth>(float4(normPart, massGaussPart + eqPart, 0.0), val0Part, lane, reducedAux,
                                       rowTerms);
        state.search.z = reducedAux.x;
        state.gauss = reducedAux.yz;

        const float4 initial = float4(rowTerms.x, rowTerms.y + state.gauss.x, rowTerms.z + state.gauss.y, rowTerms.w);
        const float noise = AlphaNoise * (sqrt(2.0 * max(0.0, initial.w) * max(0.0, initial.z - state.gauss.y)) +
                                          abs(state.gauss.x));
        const float lsTol = max(noise, max(tolerances.y * abs(initial.y),
                                           tolerances.x * tolerances.y * sqrt(state.search.z) / state.search.w));
        RayPoint best = {0.0, float3(0.0)};
        bool finished = initial.y >= -noise;
        if (bodySramBroadcast<BodySramWidth>(uint(finished), lane) == 0u)
        {
            const RayPoint origin = {0.0, initial.xyz};
            const float alpha1 = newtonAlpha(origin);
            float4 sum1 = float4(0.0);
            for (uint i = lane; i < ownerLoopCount; i += BodySramWidth)
                sum1 += cgRowRay(rowBase + bodySramOwnerRowIndex(ownerCount, i), contactBase, elliptic, ratio, alpha1);
            sum1 = bodySramReduce1<BodySramWidth>(sum1, lane);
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
                if (bodySramBroadcast<BodySramWidth>(uint(finished), lane) != 0u)
                    break;
                const float left = newtonAlpha(lo);
                const float right = newtonAlpha(hi);
                const float mid = 0.5 * (lo.alpha + hi.alpha);
                float3 sumL = float3(0.0), sumR = float3(0.0), sumM = float3(0.0);
                for (uint i = lane; i < ownerLoopCount; i += BodySramWidth)
                {
                    const uint localRow = bodySramOwnerRowIndex(ownerCount, i);
                    const PreloadedRowRay p = preloadRowRay(rowBase + localRow, contactBase, elliptic, ratio);
                    if (p.mode != PreloadRowSkipped)
                    {
                        sumL += evalPreloadedRowRay(p, left).xyz;
                        sumR += evalPreloadedRowRay(p, right).xyz;
                        sumM += evalPreloadedRowRay(p, mid).xyz;
                    }
                }
                bodySramReduceTriple3<BodySramWidth>(sumL, sumR, sumM, lane, sumL, sumR, sumM);
                const RayPoint leftPt = {left, sumL + float3(left * (state.gauss.x + 0.5 * left * state.gauss.y),
                                                             state.gauss.x + left * state.gauss.y, state.gauss.y)};
                const RayPoint rightPt = {right, sumR + float3(right * (state.gauss.x + 0.5 * right * state.gauss.y),
                                                               state.gauss.x + right * state.gauss.y, state.gauss.y)};
                const RayPoint midPt = {mid, sumM + float3(mid * (state.gauss.x + 0.5 * mid * state.gauss.y),
                                                           state.gauss.x + mid * state.gauss.y, state.gauss.y)};
                RayPoint accepted = {0.0, float3(0.0)};
                if (acceptRay(accepted, leftPt, trialTol) || acceptRay(accepted, rightPt, trialTol) ||
                    acceptRay(accepted, midPt, trialTol))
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
                    finished = !(loL || loM || loR || overshoot || hiR || hiM || hiL);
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
        const bool freezeBound = state.progress.x >= freezeStart;
        [ForceUnroll]
        for (uint k = 0u; k < BodySramDofsPerLane; ++k)
        {
            const uint dof = lane + k * BodySramWidth;
            if (dof < nv && regActive[k])
            {
                regAccel[k] += alpha * regDir[k];
                regMa[k] += alpha * regMv[k];
                bshDofA[dof] = regAccel[k];
            }
        }
        for (uint i = lane; i < ownerLoopCount; i += BodySramWidth)
            evaluateBodyFallbackBlock<ResidualAlongRay>(world, bodySramOwnerRowIndex(ownerCount, i), alpha, freezeBound);
        syncConstraintRayStorage();
    }

    [ForceUnroll]
    for (uint k = 0u; k < BodySramDofsPerLane; ++k)
    {
        const uint dof = lane + k * BodySramWidth;
        if (dof < nv)
            bshDofA[dof] = regAccel[k];
    }
    GroupMemoryBarrierWithGroupSync();
}

// Fast SRAM cooperative scene-island solver for <= 10-body islands (CgWidth == 64).
bool trySolveSceneIslandBodySram(uint world, uint lane, CgRegion region, uint rowCount, inout CgWorld state)
{
#ifdef INX_SHADER_TARGET_WGSL
    return false;
#else
    const uint memberCount = region.dofs / SceneBlockDofs;
    const bool coulomb = (settings[1].w & CoulombFriction) != 0u;
    const bool candidate = coulomb && memberCount > 0u && memberCount <= BodySramMaxBlocks &&
                           region.dofs == memberCount * SceneBlockDofs && rowCount <= BodySramMaxRows &&
                           WaveGetLaneCount() == 32u;
    if (bodySramBroadcast<BodySramWidth>(uint(candidate), lane) == 0u)
        return false;

    const uint rowBase = world * settings[0].z;
    const uint entryBase = world * settings[0].w;
    const uint contactBase = world * settings[0].y;
    const bool elliptic = (settings[1].w & EllipticCone) != 0u;

    if (lane < memberCount)
        bshBodyCursor[lane].store(0u);
    if (lane == 0u)
        bshUniform = 0u;
    GroupMemoryBarrierWithGroupSync();

    // Validate body-aligned 6/12-column row structure and assign contiguous SRAM refSlot ranges.
    uint runningRefs = 0u;
    uint anyInvalid = 0u;
    for (uint base = 0u; base < rowCount; base += BodySramWidth)
    {
        const uint r = base + lane;
        uint nRefs = 0u;
        ConstraintRow rv = {};
        uint localBlk0 = 0u;
        uint localBlk1 = 0u;
        if (r < rowCount)
        {
            const uint wRow = islandWork[region.rows + r];
            rv = rows[rowBase + wRow];
            const bool lenOk = (rv.layout.y == 0u || rv.layout.y == 6u || rv.layout.y == 12u);
            if (!lenOk)
            {
                anyInvalid = 1u;
            }
            else
            {
                nRefs = rv.layout.y / SceneBlockDofs;
                if (nRefs >= 1u)
                {
                    const uint orig0 = columns[entryBase + rv.layout.x].dof / SceneBlockDofs;
                    localBlk0 = islandWork[region.blockMap + orig0] - region.blocks;
                    if (localBlk0 >= memberCount)
                        anyInvalid = 1u;
                }
                if (nRefs >= 2u)
                {
                    const uint orig1 = columns[entryBase + rv.layout.x + SceneBlockDofs].dof / SceneBlockDofs;
                    localBlk1 = islandWork[region.blockMap + orig1] - region.blocks;
                    if (localBlk1 >= memberCount || localBlk1 == localBlk0)
                        anyInvalid = 1u;
                }
            }
        }
        const uint wid = lane >> 5u;
        const uint wPrefix = WavePrefixSum(nRefs);
        const uint wSum = WaveActiveSum(nRefs);
        if (WaveIsFirstLane())
            bshWarpScan[wid] = wSum;
        GroupMemoryBarrierWithGroupSync();
        const uint refStart = runningRefs + (wid == 1u ? bshWarpScan[0] : 0u) + wPrefix;
        const uint chunkTotal = bshWarpScan[0] + bshWarpScan[1];
        runningRefs += chunkTotal;
        GroupMemoryBarrierWithGroupSync();

        if (r < rowCount && anyInvalid == 0u && (refStart + nRefs) <= BodySramMaxRefs)
        {
            const uint wRow = islandWork[region.rows + r];
            const bool contactBlock = elliptic && rv.kind == ContactRow;
            const uint blockCnt = (contactBlock && rv.layout.w == 0u)
                                      ? contacts[contactBase + rv.layout.z].geometry.z
                                      : 0u;
            const uint nonOwner = (contactBlock && rv.layout.w != 0u) ? 1u : 0u;
            bshRowInfo[r] = (refStart & 0x1ffu) | ((nRefs & 0x3u) << 9u) | ((localBlk0 & 0x1fu) << 11u) |
                            ((localBlk1 & 0x1fu) << 16u) | ((rv.kind & 0xfu) << 21u) |
                            ((blockCnt & 0xfu) << 25u) | (nonOwner << 29u);
            bshRowRef[r] = -rv.state.w;
            bshDiag[r] = rv.diagonal;
            bshLoss[r] = rv.frictionLoss;

            const uint colBase = entryBase + rv.layout.x;
            if (nRefs >= 1u)
            {
                bshBodyCursor[localBlk0].add(1u);
                [ForceUnroll]
                for (uint c = 0u; c < SceneBlockDofs; ++c)
                {
                    const ConstraintColumn col = columns[colBase + c];
                    bshRefVal[refStart * SceneBlockDofs + (col.dof % SceneBlockDofs)] = col.value;
                }
                if (nRefs >= 2u)
                {
                    bshBodyCursor[localBlk1].add(1u);
                    [ForceUnroll]
                    for (uint c = 0u; c < SceneBlockDofs; ++c)
                    {
                        const ConstraintColumn col = columns[colBase + SceneBlockDofs + c];
                        bshRefVal[(refStart + 1u) * SceneBlockDofs + (col.dof % SceneBlockDofs)] = col.value;
                    }
                }
            }
        }
    }

    const uint badWave = WaveActiveBitOr(anyInvalid | uint(runningRefs > BodySramMaxRefs));
    if (WaveIsFirstLane())
        bshWarpScan[lane >> 5u] = badWave;
    GroupMemoryBarrierWithGroupSync();
    const bool ok = (bshWarpScan[0] | bshWarpScan[1]) == 0u;
    GroupMemoryBarrierWithGroupSync();
    if (!ok)
        return false;

    const uint massBase = world * cgOptions[0].z;
    const uint totalMassWords = memberCount * PackedBlockFactorWords;
    for (uint m = lane; m < totalMassWords; m += BodySramWidth)
    {
        const uint localBlk = m / PackedBlockFactorWords;
        const uint word = m % PackedBlockFactorWords;
        const uint origBlk = islandWork[region.blocks + localBlk];
        bshMass[m] = massMatrix[massBase + origBlk * PackedBlockFactorWords + word];
    }

    const uint dofBase = world * settings[1].y;
    float regAccel[BodySramDofsPerLane];
    float regSmooth[BodySramDofsPerLane];
    float regSmoothForce[BodySramDofsPerLane];
    bool regActive[BodySramDofsPerLane];
    [ForceUnroll]
    for (uint k = 0u; k < BodySramDofsPerLane; ++k)
    {
        const uint dof = lane + k * BodySramWidth;
        if (dof < region.dofs)
        {
            const uint origBlk = islandWork[region.blocks + dof / SceneBlockDofs];
            const uint wDof = SceneBlockDofs * origBlk + (dof % SceneBlockDofs);
            const float a0 = acceleration[dofBase + wDof];
            const float sm = islandSmoothAcceleration[dofBase + wDof];
            regAccel[k] = a0;
            regSmooth[k] = sm;
            regSmoothForce[k] = smoothForce[dofBase + wDof];
            regActive[k] = true;
            bshDofA[dof] = a0;
            bshDofSmooth[dof] = sm;
        }
        else
        {
            regAccel[k] = 0.0;
            regSmooth[k] = 0.0;
            regSmoothForce[k] = 0.0;
            regActive[k] = false;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    const uint activeBlocksMask = (1u << memberCount) - 1u;
    runBodySramCgCore<BodySramWidth, BodySramDofsPerLane>(world, lane, region.dofs, memberCount, rowCount, regAccel,
                                                          regSmooth, regSmoothForce, regActive, activeBlocksMask, state);

    [ForceUnroll]
    for (uint k = 0u; k < BodySramDofsPerLane; ++k)
    {
        const uint dof = lane + k * BodySramWidth;
        if (dof < region.dofs)
        {
            const uint origBlk = islandWork[region.blocks + dof / SceneBlockDofs];
            const uint wDof = SceneBlockDofs * origBlk + (dof % SceneBlockDofs);
            acceleration[dofBase + wDof] = bshDofA[dof];
        }
    }
    for (uint r = lane; r < rowCount; r += BodySramWidth)
    {
        const uint wRow = islandWork[region.rows + r];
        constraintState[rowBase + wRow].residual = bshRes[r];
        constraintState[rowBase + wRow].force = bshForce[r];
        constraintState[rowBase + wRow].bound = bshBound[r];
    }
    return true;
#endif
}

void runSeedSolveAndAdvanceDampedArticulatedScene<let PublishJointForces : bool>(uint3 group, uint lane)
{
    const uint world = solverDispatchId(group).y;
    if (bodySramBroadcast<BodySramWidth>(fixedDispatchWorldEnabled(world) ? 1u : 0u, lane) == 0u)
        return;

    const uint4 limits = settings[0];
    const uint4 cfg = settings[1];
    const uint nv = cfg.y;
    const uint blockCount = cgOptions[3].x;
    const uint packedMass = cgOptions[0].z;
    const uint rCount = rowCounts[2u * world].load();
    const uint cCount = rowCounts[2u * world + 1u].load();
    uint status = (rCount > limits.z || cCount > limits.w) ? CapacityExceeded
                                                           : ((rCount == 0u || nv == 0u) ? Converged : Running);

    float trace = 0.0;
    if (bodySramBroadcast<BodySramWidth>(status, lane) == Running)
    {
        const uint massBase = world * packedMass;
        for (uint m = lane; m < packedMass; m += BodySramWidth)
            bshMass[m] = massMatrix[massBase + m];
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll]
        for (uint k = 0u; k < BodySramDofsPerLane; ++k)
        {
            const uint dof = lane + k * BodySramWidth;
            if (dof < nv)
            {
                const uint blk = dof / SceneBlockDofs;
                const uint ax = dof % SceneBlockDofs;
                trace += bshMass[blk * PackedBlockFactorWords + sceneMassRow(ax) + ax];
            }
        }
        trace = bodySramReduce1<BodySramWidth>(float4(trace, 0.0, 0.0, 0.0), lane).x;
    }
    CgWorld state = {uint4(0u, status, rCount, 0u), float4(0.0, 0.0, 0.0, 1.0 / max(CgMinValue, trace)), float2(0.0)};

    const uint dofBase = world * nv;
    if (bodySramBroadcast<BodySramWidth>(state.progress.y, lane) == Running)
    {
        const bool warm = (cfg.w & DisableWarmstart) == 0u && rCount != 0u;
        const bool coulomb = (cfg.w & CoulombFriction) != 0u;
        const bool elliptic = (cfg.w & EllipticCone) != 0u;
        const uint rowBase = world * limits.z;
        const uint entryBase = world * limits.w;
        const uint contactBase = world * limits.y;

        if (lane < BodySramMaxBlocks)
            bshBodyCursor[lane].store(0u);
        if (lane == 0u)
        {
            bshActiveBlocks.store(0u);
            bshUniform = 0u;
        }
        GroupMemoryBarrierWithGroupSync();

        if (lane < blockCount)
        {
            const uint body = world * cfg.x + fuseDofs[SceneBlockDofs * lane].indices.x;
            if (fuseBodyActivity[body].group == NoIndex)
                bshActiveBlocks.or(1u << lane);
        }

        float regAccel[BodySramDofsPerLane];
        float regSmooth[BodySramDofsPerLane];
        float regSmoothForce[BodySramDofsPerLane];
        bool regActive[BodySramDofsPerLane];
        [ForceUnroll]
        for (uint k = 0u; k < BodySramDofsPerLane; ++k)
        {
            const uint dof = lane + k * BodySramWidth;
            if (dof < nv)
            {
                const uint body = world * cfg.x + fuseDofs[dof].indices.x;
                const bool act = fuseBodyActivity[body].group == NoIndex;
                const float sm = islandSmoothAcceleration[dofBase + dof];
                const float a0 = warm ? fuseWarmstart[dofBase + dof] : sm;
                regActive[k] = act;
                regSmooth[k] = sm;
                regAccel[k] = a0;
                regSmoothForce[k] = smoothForce[dofBase + dof];
                bshDofA[dof] = a0;
                bshDofSmooth[dof] = sm;
            }
            else
            {
                regActive[k] = false;
                regSmooth[k] = 0.0;
                regAccel[k] = 0.0;
                regSmoothForce[k] = 0.0;
            }
        }

        const bool sizeFits = coulomb && rCount <= BodySramMaxRows && cCount <= (BodySramMaxRefs * SceneBlockDofs) &&
                              (cCount % SceneBlockDofs) == 0u;
        uint badRow = sizeFits ? 0u : 1u;
        if (sizeFits)
        {
            for (uint r = lane; r < rCount; r += BodySramWidth)
            {
                const ConstraintRow rv = rows[rowBase + r];
                if ((rv.layout.x % SceneBlockDofs) != 0u ||
                    (rv.layout.y != 0u && rv.layout.y != 6u && rv.layout.y != 12u))
                {
                    badRow = 1u;
                }
                else
                {
                    const uint refStart = rv.layout.x / SceneBlockDofs;
                    const uint refLen = rv.layout.y / SceneBlockDofs;
                    const uint blk0 = refLen >= 1u ? (columns[entryBase + rv.layout.x].dof / SceneBlockDofs) : 0u;
                    const uint blk1 =
                        refLen >= 2u ? (columns[entryBase + rv.layout.x + SceneBlockDofs].dof / SceneBlockDofs) : 0u;
                    if ((refLen >= 1u && blk0 >= blockCount) ||
                        (refLen >= 2u && (blk1 >= blockCount || blk1 == blk0)))
                    {
                        badRow = 1u;
                    }
                    else
                    {
                        if (refLen >= 1u)
                            bshBodyCursor[blk0].add(1u);
                        if (refLen >= 2u)
                            bshBodyCursor[blk1].add(1u);
                        const bool contactBlock = elliptic && rv.kind == ContactRow;
                        const uint blockCnt = (contactBlock && rv.layout.w == 0u)
                                                  ? contacts[contactBase + rv.layout.z].geometry.z
                                                  : 0u;
                        const uint nonOwner = (contactBlock && rv.layout.w != 0u) ? 1u : 0u;
                        bshRowInfo[r] = (refStart & 0x1ffu) | ((refLen & 0x3u) << 9u) | ((blk0 & 0x1fu) << 11u) |
                                        ((blk1 & 0x1fu) << 16u) | ((rv.kind & 0xfu) << 21u) |
                                        ((blockCnt & 0xfu) << 25u) | (nonOwner << 29u);
                        bshRowRef[r] = -rv.state.w;
                        bshDiag[r] = rv.diagonal;
                        bshLoss[r] = rv.frictionLoss;
                    }
                }
            }
            for (uint idx = lane; idx < cCount; idx += BodySramWidth)
            {
                const ConstraintColumn col = columns[entryBase + idx];
                const uint refSlot = idx / SceneBlockDofs;
                bshRefVal[refSlot * SceneBlockDofs + (col.dof % SceneBlockDofs)] = col.value;
            }
        }
        if (badRow != 0u)
            bshActiveBlocks.or(0x80000000u);
        GroupMemoryBarrierWithGroupSync();

        const uint flagsAndActive = bodySramBroadcast<BodySramWidth>(bshActiveBlocks.load(), lane);
        const uint activeBlocksMask = flagsAndActive & 0xffffu;
        const bool useSram = (flagsAndActive & 0x80000000u) == 0u;
        if (useSram)
        {
            runBodySramCgCore<BodySramWidth, BodySramDofsPerLane>(
                world, lane, nv, blockCount, rCount, regAccel, regSmooth, regSmoothForce, regActive, activeBlocksMask,
                state);
            for (uint r = lane; r < rCount; r += BodySramWidth)
            {
                const uint kind = (bshRowInfo[r] >> 21u) & 0xfu;
                constraintState[rowBase + r].residual = bshRes[r];
                if (PublishJointForces || kind == ContactRow || kind == ContactFrictionRow)
                    constraintState[rowBase + r].force = bshForce[r];
                if (kind == ContactFrictionRow)
                    constraintState[rowBase + r].bound = bshBound[r];
            }
        }
        else
        {
            solveArticulatedWorldFallback(world, lane, nv, blockCount, rCount, regAccel, regSmooth, regSmoothForce,
                                          regActive, activeBlocksMask, state);
        }
    }
    else if (status == Converged)
    {
        [ForceUnroll]
        for (uint k = 0u; k < BodySramDofsPerLane; ++k)
        {
            const uint dof = lane + k * BodySramWidth;
            if (dof < nv)
                bshDofA[dof] = islandSmoothAcceleration[dofBase + dof];
        }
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
    if (bodySramBroadcast<BodySramWidth>(contactStepStatus[world], lane) != 0u)
        return;

    const ModelDimensions dim = fuseDimensions[0];
    const float dt = fuseTimestep[world];
    for (uint j = lane; j < dim.state.w; j += BodySramWidth)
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
        const float3 linearAccel = float3(bshDofA[localVel], bshDofA[localVel + 1u], bshDofA[localVel + 2u]);
        const float3 spinAccel = float3(bshDofA[localVel + 3u], bshDofA[localVel + 4u], bshDofA[localVel + 5u]);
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

[shader("compute")]
[numthreads(BodySramWidth, 1, 1)]
void cg_seed_solve_and_advance_damped_articulated_scene(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    runSeedSolveAndAdvanceDampedArticulatedScene<false>(group, lane);
}

[shader("compute")]
[numthreads(BodySramWidth, 1, 1)]
void cg_seed_solve_and_advance_watched_articulated_scene(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    runSeedSolveAndAdvanceDampedArticulatedScene<true>(group, lane);
}
