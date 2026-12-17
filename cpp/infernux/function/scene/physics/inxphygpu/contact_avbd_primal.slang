// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

// Giles, Diaz and Yuksel, Augmented Vertex Block Descent (SIGGRAPH 2025), Sec. 3-4.
// AVBD block primal for a step's frozen, first-order contact Jacobians.
// The unknown is physical displacement: world translation and solve-local
// rotation vector. Only independent six-DOF mass blocks are accepted by the host.
#include "model.slang"
#include "constraint_data.slang"
#include "constraint_rigid_columns.slang"
#include "contact_avbd_data.slang"
#include "fixed_world_selection.slang"
#include "linear_dispatch.slang"

[[vk::binding(0, 0)]] StructuredBuffer<uint4> avbdSettings;
[[vk::binding(1, 0)]] StructuredBuffer<ConstraintRow> avbdRows;
[[vk::binding(2, 0)]] StructuredBuffer<ConstraintColumn> avbdColumns;
[[vk::binding(3, 0)]] StructuredBuffer<float> avbdMass;
// Each DOF owns (current displacement, inertial target h*v + h*h*a_smooth).
[[vk::binding(4, 0)]] RWStructuredBuffer<float2> avbdMotion;
[[vk::binding(5, 0)]] StructuredBuffer<AvbdRowState> avbdRowState;
[[vk::binding(6, 0)]] StructuredBuffer<uint4> avbdGraph;
[[vk::binding(7, 0)]] StructuredBuffer<float> avbdVelocity;
[[vk::binding(9, 0)]] RWStructuredBuffer<float> avbdAcceleration;
// Color and packed mass words per world.
[[vk::binding(10, 0)]] ConstantBuffer<uint4> avbdPrimalDispatch;
[[vk::binding(12, 0)]] StructuredBuffer<uint> avbdAcceptedRows;
[[vk::binding(13, 0)]] RWStructuredBuffer<uint4> avbdDenseBlocksOut;
[[vk::binding(14, 0)]] RWStructuredBuffer<float4> avbdDenseJacobiansOut;
[[vk::binding(15, 0)]] StructuredBuffer<uint4> avbdDenseBlocks;
[[vk::binding(16, 0)]] StructuredBuffer<float4> avbdDenseJacobians;
[[vk::binding(17, 0)]] RWStructuredBuffer<Atomic<uint>> avbdPrimalReject;
[[vk::binding(18, 0)]] RWStructuredBuffer<float> avbdVelocityMotionOut;
[[vk::binding(19, 0)]] StructuredBuffer<float> avbdVelocityMotion;
[[vk::binding(20, 0)]] RWStructuredBuffer<uint4> avbdDualLeadersOut;
[[vk::binding(21, 0)]] RWStructuredBuffer<Atomic<uint>> avbdDualLeaderCounts;
[[vk::binding(22, 0)]] RWStructuredBuffer<uint> avbdDualLeaderGrid;

static const uint AvbdBlockDofs = 6u;
static const uint AvbdMassWords = 21u;
static const uint AvbdBodySystemTerms = AvbdBlockDofs + AvbdMassWords;
static const uint AvbdOverflowColor = AvbdParallelColors;

uint avbdPackedIndex(uint row, uint col)
{
    const uint hi = max(row, col);
    return hi * (hi + 1u) / 2u + min(row, col);
}

uint avbdBlockCount()
{
    return avbdSettings[1].y / AvbdBlockDofs;
}

uint avbdGraphBase(uint world)
{
    return world * (AvbdGraphHeaderWords + avbdBlockCount() + 2u * avbdSettings[0].z);
}

void avbdRejectPrimal(uint world, uint reason)
{
    avbdPrimalReject[world].or(reason);
}

uint4 avbdGraphRecord(uint index)
{
    return avbdGraph[index];
}

// Bits 0 to 30 record open rows by lane-local incidence. Bit 31 covers the tail.
static const uint AvbdOpenTail = 31u;

struct AvbdDirection
{
    float delta[AvbdBlockDofs];
    float descent;
};

float avbdDotCachedMotion(float dx[AvbdBlockDofs], float4 a, float2 b)
{
    return a.x * dx[0] + a.y * dx[1] + a.z * dx[2] + a.w * dx[3] + b.x * dx[4] + b.y * dx[5];
}

void avbdRefreshCachedMotion(uint motionBase, uint otherBlock, inout uint cachedOther,
                             inout float dxOther[AvbdBlockDofs])
{
    if (otherBlock != NoIndex && otherBlock != cachedOther)
    {
        const uint base = motionBase + AvbdBlockDofs * otherBlock;
        [ForceUnroll]
        for (uint k = 0u; k < AvbdBlockDofs; ++k)
            dxOther[k] = avbdMotion[base + k].x;
        cachedOther = otherBlock;
    }
}

float avbdEvalDenseCachedRow(uint stateIndex, float reference, uint4 blocks, uint block,
                             float dxSelf[AvbdBlockDofs], float dxOther[AvbdBlockDofs],
                             out float jSelf[AvbdBlockDofs])
{
    const uint jacBase = 3u * stateIndex;
    float c = reference;
    if (blocks.x == block)
    {
        const float4 p0 = avbdDenseJacobians[jacBase];
        const float4 p1 = avbdDenseJacobians[jacBase + 1u];
        jSelf[0] = p0.x; jSelf[1] = p0.y; jSelf[2] = p0.z;
        jSelf[3] = p0.w; jSelf[4] = p1.x; jSelf[5] = p1.y;
        c += avbdDotCachedMotion(dxSelf, p0, p1.xy);
        if (blocks.y != NoIndex)
        {
            const float4 p2 = avbdDenseJacobians[jacBase + 2u];
            c += avbdDotCachedMotion(dxOther, float4(p1.zw, p2.xy), p2.zw);
        }
    }
    else if (blocks.y == block)
    {
        const float4 p1 = avbdDenseJacobians[jacBase + 1u];
        const float4 p2 = avbdDenseJacobians[jacBase + 2u];
        jSelf[0] = p1.z; jSelf[1] = p1.w; jSelf[2] = p2.x;
        jSelf[3] = p2.y; jSelf[4] = p2.z; jSelf[5] = p2.w;
        if (blocks.x != NoIndex)
        {
            const float4 p0 = avbdDenseJacobians[jacBase];
            c += avbdDotCachedMotion(dxOther, p0, p1.xy);
        }
        c += avbdDotCachedMotion(dxSelf, float4(p1.zw, p2.xy), p2.zw);
    }
    else
    {
        [ForceUnroll]
        for (uint k = 0u; k < AvbdBlockDofs; ++k)
            jSelf[k] = 0.0;
    }
    return c;
}

void avbdAddGatheredScalar(uint kind, AvbdRowState state, float constraint, uint openBit,
                           inout uint open, float jacobian[AvbdBlockDofs],
                           inout float gradient[AvbdBlockDofs], inout float hessian[AvbdMassWords])
{
    const float force = avbdScalarForce(state, kind, constraint);
    const float weight = avbdScalarCurvature(state, kind, constraint);
    if (force == 0.0 && weight == 0.0)
    {
        if (avbdUnilateralRow(kind) && state.penalty > 0.0)
            open |= openBit;
        return;
    }
    [ForceUnroll]
    for (uint i = 0u; i < AvbdBlockDofs; ++i)
    {
        gradient[i] -= jacobian[i] * force;
        [ForceUnroll]
        for (uint j = 0u; j <= i; ++j)
            hessian[avbdPackedIndex(i, j)] += weight * jacobian[i] * jacobian[j];
    }
}

void avbdAddGatheredTangentPair(float penalty, float cap, float trial0, float trial1,
                                uint openBit, inout uint open,
                                float j0[AvbdBlockDofs], float j1[AvbdBlockDofs],
                                inout float gradient[AvbdBlockDofs], inout float hessian[AvbdMassWords])
{
    const float2 trial = float2(trial0, trial1);
    // Semi-smooth Huber disk cone: full isotropic penalty inside the sticking
    // disk, and perpendicular-only curvature on the sliding boundary with
    // exact sticking-entry step bounding via avbdLaneBound.
    const float mag = length(trial);
    if (mag > cap)
    {
        if (penalty > 0.0)
            open |= openBit;
        const float invMag = 1.0 / mag;
        const float2 u = trial * invMag;
        const float2 force = cap * u;
        const float weight = (cap * invMag) * penalty;
        float jp[AvbdBlockDofs];
        [ForceUnroll]
        for (uint i = 0u; i < AvbdBlockDofs; ++i)
            jp[i] = -u.y * j0[i] + u.x * j1[i];
        [ForceUnroll]
        for (uint i = 0u; i < AvbdBlockDofs; ++i)
        {
            gradient[i] -= j0[i] * force.x + j1[i] * force.y;
            [ForceUnroll]
            for (uint j = 0u; j <= i; ++j)
                hessian[avbdPackedIndex(i, j)] += weight * jp[i] * jp[j];
        }
    }
    else
    {
        [ForceUnroll]
        for (uint i = 0u; i < AvbdBlockDofs; ++i)
        {
            gradient[i] -= j0[i] * trial.x + j1[i] * trial.y;
            [ForceUnroll]
            for (uint j = 0u; j <= i; ++j)
                hessian[avbdPackedIndex(i, j)] += penalty * (j0[i] * j0[j] + j1[i] * j1[j]);
        }
    }
}

float avbdEvalDenseTripletEndpointRow(uint stateIndex, float reference, bool selfFirst, bool hasOther,
                                      float dxSelf[AvbdBlockDofs], float dxOther[AvbdBlockDofs],
                                      out float jSelf[AvbdBlockDofs])
{
    const uint jacBase = 3u * stateIndex;
    float c = reference;
    if (selfFirst)
    {
        const float4 p0 = avbdDenseJacobians[jacBase];
        const float4 p1 = avbdDenseJacobians[jacBase + 1u];
        jSelf[0] = p0.x; jSelf[1] = p0.y; jSelf[2] = p0.z;
        jSelf[3] = p0.w; jSelf[4] = p1.x; jSelf[5] = p1.y;
        c += avbdDotCachedMotion(dxSelf, p0, p1.xy);
        if (hasOther)
        {
            const float4 p2 = avbdDenseJacobians[jacBase + 2u];
            c += avbdDotCachedMotion(dxOther, float4(p1.zw, p2.xy), p2.zw);
        }
    }
    else
    {
        const float4 p1 = avbdDenseJacobians[jacBase + 1u];
        const float4 p2 = avbdDenseJacobians[jacBase + 2u];
        jSelf[0] = p1.z; jSelf[1] = p1.w; jSelf[2] = p2.x;
        jSelf[3] = p2.y; jSelf[4] = p2.z; jSelf[5] = p2.w;
        if (hasOther)
        {
            const float4 p0 = avbdDenseJacobians[jacBase];
            c += avbdDotCachedMotion(dxOther, p0, p1.xy);
        }
        c += avbdDotCachedMotion(dxSelf, float4(p1.zw, p2.xy), p2.zw);
    }
    return c;
}

void avbdAddDenseTriplet<let Position : bool>(uint motionBase, uint stateIndex, uint4 blocks, uint block,
                         float dxSelf[AvbdBlockDofs], inout uint cachedOther,
                         inout float dxOther[AvbdBlockDofs],
                         uint openBit, inout uint open,
                         inout float gradient[AvbdBlockDofs], inout float hessian[AvbdMassWords])
{
    const bool selfFirst = blocks.x == block;
    if (!selfFirst && blocks.y != block)
        return;
    const uint otherBlock = selfFirst ? blocks.y : blocks.x;
    const bool hasOther = otherBlock != NoIndex;
    const AvbdRowState stateN = avbdRowState[stateIndex];
    if (Position)
    {
        const AvbdRowState state0 = avbdRowState[stateIndex + 1u];
        const float cap = state0.cap;
        if (stateN.penalty <= 0.0 && cap <= 0.0)
            return;
        avbdRefreshCachedMotion(motionBase, otherBlock, cachedOther, dxOther);
        if (stateN.penalty > 0.0)
        {
            float jN[AvbdBlockDofs];
            const float cN = avbdEvalDenseTripletEndpointRow(stateIndex, stateN.reference, selfFirst, hasOther,
                                                             dxSelf, dxOther, jN);
            avbdAddGatheredScalar(blocks.z, stateN, cN, openBit, open, jN, gradient, hessian);
        }
        if (cap <= 0.0)
            return;
        const AvbdRowState state1 = avbdRowState[stateIndex + 2u];
        float j0[AvbdBlockDofs];
        const float c0 = avbdEvalDenseTripletEndpointRow(stateIndex + 1u, state0.reference, selfFirst, hasOther,
                                                         dxSelf, dxOther, j0);
        const float trial0 = avbdTrial(state0, c0);
        float j1[AvbdBlockDofs];
        const float c1 = avbdEvalDenseTripletEndpointRow(stateIndex + 2u, state1.reference, selfFirst, hasOther,
                                                         dxSelf, dxOther, j1);
        avbdAddGatheredTangentPair(state0.penalty, cap, trial0, avbdTrial(state1, c1),
                                   openBit, open, j0, j1, gradient, hessian);
        return;
    }

    if (stateN.penalty <= 0.0 && stateN.multiplier <= 0.0)
        return;
    avbdRefreshCachedMotion(motionBase, otherBlock, cachedOther, dxOther);

    float cN;
    {
        float jN[AvbdBlockDofs];
        cN = avbdEvalDenseTripletEndpointRow(stateIndex, stateN.reference, selfFirst, hasOther, dxSelf, dxOther, jN);
        if (stateN.penalty > 0.0)
            avbdAddGatheredScalar(blocks.z, stateN, cN, openBit, open, jN, gradient, hessian);
    }

    const float mu = asfloat(blocks.w);
    if (mu <= 0.0)
        return;
    const AvbdRowState state0 = avbdRowState[stateIndex + 1u];
    const float cap = avbdVelocityFrictionCap(stateN, cN, state0, mu);
    if (cap <= 0.0)
        return;
    float j0[AvbdBlockDofs];
    const float c0 = avbdEvalDenseTripletEndpointRow(stateIndex + 1u, state0.reference, selfFirst, hasOther,
                                                     dxSelf, dxOther, j0);
    const float penalty0 = state0.penalty;
    const float trial0 = avbdTrial(state0, c0);
    const AvbdRowState state1 = avbdRowState[stateIndex + 2u];
    float j1[AvbdBlockDofs];
    const float c1 = avbdEvalDenseTripletEndpointRow(stateIndex + 2u, state1.reference, selfFirst, hasOther,
                                                     dxSelf, dxOther, j1);
    avbdAddGatheredTangentPair(penalty0, cap, trial0, avbdTrial(state1, c1),
                               openBit, open, j0, j1, gradient, hessian);
}

void avbdInitializeBodySystem(uint world, uint block,
                              out float gradient[AvbdBlockDofs], out float hessian[AvbdMassWords])
{
    const float h = asfloat(avbdSettings[2u + world].x);
    const float inverseH2 = 1.0 / (h * h);
    const uint firstDof = world * avbdSettings[1].y + AvbdBlockDofs * block;
    const uint massBase = world * avbdPrimalDispatch.y + AvbdMassWords * block;
    float diffSelf[AvbdBlockDofs];
    [ForceUnroll]
    for (uint j = 0u; j < AvbdBlockDofs; ++j)
    {
        const float2 motion = avbdMotion[firstDof + j];
        diffSelf[j] = motion.x - motion.y;
    }
    [ForceUnroll]
    for (uint i = 0u; i < AvbdMassWords; ++i)
        hessian[i] = inverseH2 * avbdMass[massBase + i];
    [ForceUnroll]
    for (uint i = 0u; i < AvbdBlockDofs; ++i)
    {
        float g = 0.0;
        [ForceUnroll]
        for (uint j = 0u; j < AvbdBlockDofs; ++j)
            g += hessian[avbdPackedIndex(i, j)] * diffSelf[j];
        gradient[i] = g;
    }
}

AvbdDirection avbdNewtonDirection(uint world, float gradient[AvbdBlockDofs], inout float hessian[AvbdMassWords])
{
    // Cholesky of the full coupled block. Do not replace rotational inertia by
    // a scalar or silently repair an invalid physical mass/penalty matrix.
    float delta[AvbdBlockDofs];
    [ForceUnroll]
    for (uint i = 0u; i < AvbdBlockDofs; ++i)
    {
        float diagonal = hessian[avbdPackedIndex(i, i)];
        [ForceUnroll]
        for (uint k = 0u; k < i; ++k)
        {
            const float value = hessian[avbdPackedIndex(i, k)];
            diagonal -= value * value;
        }
        if (!(diagonal > 0.0) || !isfinite(diagonal))
        {
            avbdRejectPrimal(world, isfinite(diagonal) ? 0x10000u : 0x20000u);
            return {};
        }
        // Only the triangular solves read diagonal entries after factorization.
        const float inverseRoot = 1.0 / sqrt(diagonal);
        hessian[avbdPackedIndex(i, i)] = inverseRoot;
        [ForceUnroll]
        for (uint j = i + 1u; j < AvbdBlockDofs; ++j)
        {
            float value = hessian[avbdPackedIndex(j, i)];
            [ForceUnroll]
            for (uint k = 0u; k < i; ++k)
                value -= hessian[avbdPackedIndex(i, k)] * hessian[avbdPackedIndex(j, k)];
            hessian[avbdPackedIndex(j, i)] = value * inverseRoot;
        }
        float value = -gradient[i];
        [ForceUnroll]
        for (uint k = 0u; k < i; ++k)
            value -= hessian[avbdPackedIndex(i, k)] * delta[k];
        delta[i] = value * inverseRoot;
    }
    [ForceUnroll]
    for (uint i = AvbdBlockDofs; i != 0u; --i)
    {
        const uint axis = i - 1u;
        float value = delta[axis];
        [ForceUnroll]
        for (uint k = i; k < AvbdBlockDofs; ++k)
            value -= hessian[avbdPackedIndex(k, axis)] * delta[k];
        delta[axis] = value * hessian[avbdPackedIndex(axis, axis)];
        if (!isfinite(delta[axis]))
        {
            avbdRejectPrimal(world, 0x40000u);
            return {};
        }
    }
    AvbdDirection step = {};
    [ForceUnroll]
    for (uint i = 0u; i < AvbdBlockDofs; ++i)
    {
        step.delta[i] = delta[i];
        step.descent -= gradient[i] * delta[i];
    }
    return step;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void avbd_save_velocity_motion(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= avbdSettings[1].y || id.y >= avbdSettings[1].z || !fixedWorldEnabled(id.y) ||
        avbdGraph[avbdGraphBase(id.y)].x != 0u)
        return;
    const uint index = id.y * avbdSettings[1].y + id.x;
    avbdVelocityMotionOut[index] = avbdMotion[index].x;
    avbdMotion[index] = float2(0.0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void avbd_finalize_acceleration(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= avbdSettings[1].y || id.y >= avbdSettings[1].z || !fixedWorldEnabled(id.y) ||
        avbdAcceptedRows[id.y] == NoIndex)
        return;
    const uint index = id.y * avbdSettings[1].y + id.x;
    const float h = asfloat(avbdSettings[2u + id.y].x);
    const float velDisplacement = avbdVelocityMotion[index];
    const float posDelta = avbdMotion[index].x;
    avbdAcceleration[index] = (velDisplacement - h * avbdVelocity[index]) / (h * h);
    avbdMotion[index] = float2(velDisplacement, posDelta);
}

groupshared uint avbdLeaderMaxScan[64];

[shader("compute")]
[numthreads(64, 1, 1)]
void avbd_finalize_dual_leaders(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint worlds = avbdSettings[1].z;
    uint maxLeaders = 0u;
    for (uint w = lane; w < worlds; w += 64u)
    {
        const uint count = avbdDualLeaderCounts[w].load();
        if (count != NoIndex)
            maxLeaders = max(maxLeaders, count);
    }
    avbdLeaderMaxScan[lane] = maxLeaders;
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll]
    for (uint stride = 32u; stride != 0u; stride >>= 1u)
    {
        if (lane < stride)
            avbdLeaderMaxScan[lane] = max(avbdLeaderMaxScan[lane], avbdLeaderMaxScan[lane + stride]);
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        const uint4 grid = linearDispatch<64u>(avbdLeaderMaxScan[0]);
        avbdDualLeaderGrid[0] = grid.x;
        avbdDualLeaderGrid[1] = worlds;
        avbdDualLeaderGrid[2] = grid.y;
        avbdDualLeaderGrid[3] = 0u;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void avbd_pack_dense_rows(uint3 id : SV_DispatchThreadID)
{
    id.x += id.z * (65535u * 64u);
    const uint world = id.y;
    const uint count = avbdAcceptedRows[world];
    if (count == NoIndex || id.x >= count)
        return;

    const uint index = world * avbdSettings[0].z + id.x;
    const ConstraintRow row = avbdRows[index];
    const bool rigid = (avbdSettings[1].w & RigidContactColumns) != 0u;
    const ConstraintColumnSpan span = constraintColumnSpan(avbdColumns, avbdSettings, rigid, world, row);
    uint firstBlock = NoIndex;
    uint secondBlock = NoIndex;
    float jFirst[AvbdBlockDofs] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    float jSecond[AvbdBlockDofs] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (rigid && span.hardCapacity == 0u)
    {
        firstBlock = span.endpoints.x;
        secondBlock = span.endpoints.y;
        if (firstBlock != NoIndex)
        {
            [ForceUnroll]
            for (uint pair = 0u; pair < 3u; ++pair)
            {
                const float2 values = rigidContactCoefficients(avbdColumns[span.first + pair]);
                jFirst[5u - 2u * pair] = values.x;
                jFirst[4u - 2u * pair] = values.y;
            }
        }
        if (secondBlock != NoIndex)
        {
            [ForceUnroll]
            for (uint pair = 0u; pair < 3u; ++pair)
            {
                const float2 values = rigidContactCoefficients(avbdColumns[span.first + 3u + pair]);
                jSecond[5u - 2u * pair] = values.x;
                jSecond[4u - 2u * pair] = values.y;
            }
        }
    }
    else
    {
        for (uint i = 0u; i < row.layout.y; ++i)
        {
            const ConstraintColumn col = readConstraintColumn(avbdColumns, span, rigid, i);
            const uint block = col.dof / AvbdBlockDofs;
            const uint axis = col.dof % AvbdBlockDofs;
            if (firstBlock == NoIndex || block == firstBlock)
            {
                firstBlock = block;
                jFirst[axis] += col.value;
            }
            else
            {
                secondBlock = block;
                jSecond[axis] += col.value;
            }
        }
    }

    uint blockA = firstBlock;
    uint blockB = secondBlock;
    float jA[AvbdBlockDofs];
    float jB[AvbdBlockDofs];
    if (secondBlock < firstBlock)
    {
        blockA = secondBlock;
        blockB = firstBlock;
        [ForceUnroll]
        for (uint k = 0u; k < AvbdBlockDofs; ++k)
        {
            jA[k] = jSecond[k];
            jB[k] = jFirst[k];
        }
    }
    else
    {
        [ForceUnroll]
        for (uint k = 0u; k < AvbdBlockDofs; ++k)
        {
            jA[k] = jFirst[k];
            jB[k] = jSecond[k];
        }
    }

    uint pairRole = 0u;
    if (row.kind == ContactFrictionRow && (row.layout.w == 1u || row.layout.w == 2u) && id.x >= row.layout.w)
    {
        const ConstraintRow normal = avbdRows[index - row.layout.w];
        if ((normal.contactDim & AvbdHardRole) == 0u && normal.contactDim >= 3u)
            pairRole = row.layout.w;
    }

    const bool isHardLeader = (row.contactDim & AvbdHardRole) != 0u;
    const bool isContactLeader = !isHardLeader && row.kind == ContactRow && row.layout.w == 0u;
    const float mu = isContactLeader && row.contactDim >= 3u && id.x + 1u < count
                         ? avbdRows[index + 1u].frictionLoss : 0.0;
    // Normal blocks carry the material coefficient. Tangent blocks carry
    // their row index within the pair.
    const uint contactMeta = isContactLeader ? asuint(mu) : pairRole;
    avbdDenseBlocksOut[index] = uint4(blockA, blockB, row.kind, contactMeta);
    const uint jacBase = 3u * index;
    avbdDenseJacobiansOut[jacBase] = float4(jA[0], jA[1], jA[2], jA[3]);
    avbdDenseJacobiansOut[jacBase + 1u] = float4(jA[4], jA[5], jB[0], jB[1]);
    avbdDenseJacobiansOut[jacBase + 2u] = float4(jB[2], jB[3], jB[4], jB[5]);

    const bool isLeader = isHardLeader || isContactLeader;
    uint4 packedLeader = uint4(0u);
    if (isLeader)
    {
        const float limit = row.kind == ContactRow ? abs(row.frictionLoss) : row.frictionLoss;
        const float kCap = limit > 0.0 ? clamp(limit, AvbdPenaltyMin, AvbdPenaltyMax)
                                       : AvbdPenaltyMax;
        const uint packedMeta = (row.contactDim & 0xf000001fu) | ((row.kind & 0xffu) << 8u);
        packedLeader = uint4(index, packedMeta, asuint(kCap), asuint(mu));
    }
#ifndef INX_SHADER_TARGET_WGSL
    const uint warpLeaders = WaveActiveCountBits(isLeader);
    if (warpLeaders != 0u)
    {
        const uint warpRank = WavePrefixCountBits(isLeader);
        uint warpBase = 0u;
        if (WaveIsFirstLane())
            warpBase = avbdDualLeaderCounts[world].add(warpLeaders);
        warpBase = WaveReadLaneFirst(warpBase);
        if (isLeader)
            avbdDualLeadersOut[world * avbdSettings[0].z + warpBase + warpRank] = packedLeader;
    }
#else
    if (isLeader)
    {
        const uint slot = avbdDualLeaderCounts[world].add(1u);
        avbdDualLeadersOut[world * avbdSettings[0].z + slot] = packedLeader;
    }
#endif
}

groupshared uint avbdSharedOverflow;
groupshared uint avbdHubNeedBound;
groupshared uint avbdLaneOpen[AvbdPrimalGroupThreads];
groupshared uint avbdTeamOpen[AvbdBodiesPerContactGroup];
// The hub stores lane values followed by one subtotal per eight lanes.
// Ordinary 4-lane teams reuse the same storage for their single register-reduced pass.
static const uint AvbdHubPartialBase = AvbdBodySystemTerms * AvbdPrimalGroupThreads;
groupshared float avbdBodyScratch[AvbdHubPartialBase + AvbdBodySystemTerms * AvbdTeamsPerGroup];

uint avbdBroadcastOverflow(uint value, uint lane)
{
    if (lane == 0u)
        avbdSharedOverflow = value;
#ifdef INX_SHADER_TARGET_WGSL
    return workgroupUniformLoad(avbdSharedOverflow);
#else
    GroupMemoryBarrierWithGroupSync();
    const uint result = avbdSharedOverflow;
    GroupMemoryBarrierWithGroupSync();
    return result;
#endif
}

void avbdGatherDenseStrided<let Position : bool>(
    uint world, uint block, uint laneOffset, uint laneStride, uint first, uint count,
    out uint open,
    out float gradient[AvbdBlockDofs], out float hessian[AvbdMassWords])
{
    open = 0u;
    [ForceUnroll]
    for (uint axis = 0u; axis < AvbdBlockDofs; ++axis)
        gradient[axis] = 0.0;
    [ForceUnroll]
    for (uint term = 0u; term < AvbdMassWords; ++term)
        hessian[term] = 0.0;

    const uint rowBase = world * avbdSettings[0].z;
    const uint motionBase = world * avbdSettings[1].y;
    if (laneOffset >= count)
        return;

    float dxSelf[AvbdBlockDofs];
    const uint selfBase = motionBase + AvbdBlockDofs * block;
    [ForceUnroll]
    for (uint axis = 0u; axis < AvbdBlockDofs; ++axis)
        dxSelf[axis] = avbdMotion[selfBase + axis].x;

    uint cachedOther = NoIndex;
    float dxOther[AvbdBlockDofs];
    [ForceUnroll]
    for (uint axis = 0u; axis < AvbdBlockDofs; ++axis)
        dxOther[axis] = 0.0;

    for (uint ordinal = 0u, offset = laneOffset; offset < count; ++ordinal, offset += laneStride)
    {
        const uint4 inc = avbdGraph[first + offset];
        const uint rowIndex = inc.x;
        const uint rowSpan = inc.y;
        const uint stateIndex = rowBase + rowIndex;
        const uint4 blocks = avbdDenseBlocks[stateIndex];
        const uint openBit = 1u << min(ordinal, AvbdOpenTail);
        if (rowSpan == 3u)
        {
            avbdAddDenseTriplet<Position>(motionBase, stateIndex, blocks, block, dxSelf, cachedOther, dxOther,
                                          openBit, open, gradient, hessian);
            continue;
        }
        if (blocks.z == ContactFrictionRow && (blocks.w == 1u || blocks.w == 2u))
        {
            const uint firstTangent = stateIndex + 1u - blocks.w;
            const uint4 b0 = avbdDenseBlocks[firstTangent];
            if (blocks.w == 1u || (b0.x != block && b0.y != block))
            {
                const AvbdRowState s0 = avbdRowState[firstTangent];
                float cap = s0.cap;
                if (!Position)
                {
                    const uint normalIndex = firstTangent - 1u;
                    const uint4 normal = avbdDenseBlocks[normalIndex];
                    const AvbdRowState normalState = avbdRowState[normalIndex];
                    const uint other = normal.x == block ? normal.y : normal.x;
                    avbdRefreshCachedMotion(motionBase, other, cachedOther, dxOther);
                    float jacobian[AvbdBlockDofs];
                    const float cN = avbdEvalDenseCachedRow(normalIndex, normalState.reference, normal, block,
                                                            dxSelf, dxOther, jacobian);
                    cap = avbdVelocityFrictionCap(normalState, cN, s0, asfloat(normal.w));
                }
                if (cap > 0.0)
                {
                    const AvbdRowState s1 = avbdRowState[firstTangent + 1u];
                    const uint4 b1 = avbdDenseBlocks[firstTangent + 1u];
                    const uint other0 = b0.x == block ? b0.y : (b0.y == block ? b0.x : NoIndex);
                    avbdRefreshCachedMotion(motionBase, other0, cachedOther, dxOther);
                    float j0[AvbdBlockDofs];
                    const float c0 = avbdEvalDenseCachedRow(firstTangent, s0.reference, b0, block, dxSelf, dxOther, j0);
                    const uint other1 = b1.x == block ? b1.y : (b1.y == block ? b1.x : NoIndex);
                    avbdRefreshCachedMotion(motionBase, other1, cachedOther, dxOther);
                    float j1[AvbdBlockDofs];
                    const float c1 = avbdEvalDenseCachedRow(firstTangent + 1u, s1.reference, b1, block, dxSelf, dxOther, j1);
                    avbdAddGatheredTangentPair(s0.penalty, cap, avbdTrial(s0, c0), avbdTrial(s1, c1),
                                               openBit, open, j0, j1, gradient, hessian);
                }
            }
            continue;
        }
        const AvbdRowState state = avbdRowState[stateIndex];
        if (state.penalty <= 0.0)
            continue;
        const uint otherBlock = blocks.x == block ? blocks.y : (blocks.y == block ? blocks.x : NoIndex);
        avbdRefreshCachedMotion(motionBase, otherBlock, cachedOther, dxOther);
        float jacobian[AvbdBlockDofs];
        const float constraint = avbdEvalDenseCachedRow(stateIndex, state.reference, blocks, block, dxSelf, dxOther, jacobian);
        avbdAddGatheredScalar(blocks.z, state, constraint, openBit, open, jacobian, gradient, hessian);
    }
}

AvbdDirection avbdBodyDirection(uint world, uint block, float sumGrad[AvbdBlockDofs], float sumHess[AvbdMassWords])
{
    float gradient[AvbdBlockDofs];
    float hessian[AvbdMassWords];
    avbdInitializeBodySystem(world, block, gradient, hessian);
    [ForceUnroll]
    for (uint axis = 0u; axis < AvbdBlockDofs; ++axis)
        gradient[axis] += sumGrad[axis];
    [ForceUnroll]
    for (uint term = 0u; term < AvbdMassWords; ++term)
        hessian[term] += sumHess[term];
    return avbdNewtonDirection(world, gradient, hessian);
}

void avbdCommitDirection(uint world, uint block, AvbdDirection step, float2 bound)
{
    const uint first = world * avbdSettings[1].y + AvbdBlockDofs * block;
    const float fraction = avbdHingeFraction(step.descent, bound.x, bound.y);
    [ForceUnroll]
    for (uint i = 0u; i < AvbdBlockDofs; ++i)
        avbdMotion[first + i].x += fraction * step.delta[i];
}

float2 avbdLaneBound<let Position : bool>(uint world, uint block, uint lane, uint stride, uint open,
                                          float delta[AvbdBlockDofs])
{
    float2 bound = float2(0.0, 1.0);
    if (open == 0u)
        return bound;

    const uint nv = avbdSettings[1].y, motionBase = world * nv;
    const uint bodyBase = avbdGraphBase(world) + AvbdGraphHeaderWords;
    const uint4 span = avbdGraph[bodyBase + block];
    const uint first = bodyBase + avbdBlockCount() + span.x;
    float dxSelf[AvbdBlockDofs], dxOther[AvbdBlockDofs];
    [ForceUnroll]
    for (uint i = 0u; i < AvbdBlockDofs; ++i)
    {
        dxSelf[i] = avbdMotion[motionBase + AvbdBlockDofs * block + i].x;
        dxOther[i] = 0.0;
    }
    uint cachedOther = NoIndex;
    uint pending = open & ((1u << AvbdOpenTail) - 1u);
    uint tail = (open >> AvbdOpenTail) != 0u ? lane + AvbdOpenTail * stride : span.y;
    while (pending != 0u || tail < span.y)
    {
        uint i;
        if (pending != 0u)
        {
            i = lane + uint(firstbitlow(pending)) * stride;
            pending &= pending - 1u;
        }
        else
        {
            i = tail;
            tail += stride;
        }
        const uint2 inc = avbdGraph[first + i].xy;
        const uint index = world * avbdSettings[0].z + inc.x;
        const uint4 pairs = avbdDenseBlocks[index];
        if (inc.y == 3u)
        {
            const bool selfFirst = pairs.x == block;
            if (!selfFirst && pairs.y != block)
                continue;
            const uint otherBlock = selfFirst ? pairs.y : pairs.x;
            const bool hasOther = otherBlock != NoIndex;
            const AvbdRowState stateN = avbdRowState[index];
            avbdRefreshCachedMotion(motionBase, otherBlock, cachedOther, dxOther);
            float cN = 0.0;
            bool haveCN = false;
            if (stateN.penalty > 0.0)
            {
                float jN[AvbdBlockDofs];
                cN = avbdEvalDenseTripletEndpointRow(index, stateN.reference, selfFirst, hasOther,
                                                     dxSelf, dxOther, jN);
                haveCN = true;
                const float oldTrial = avbdTrial(stateN, cN);
                if (oldTrial <= 0.0 && cN >= 0.0)
                {
                    float travel = 0.0;
                    [ForceUnroll]
                    for (uint k = 0u; k < AvbdBlockDofs; ++k)
                        travel += jN[k] * delta[k];
                    avbdIncludeHinge(oldTrial, oldTrial - stateN.penalty * travel, stateN.penalty,
                                     bound.x, bound.y);
                }
            }
            const AvbdRowState s0 = avbdRowState[index + 1u];
            float cap = s0.cap;
            if (!Position)
            {
                const float mu = asfloat(pairs.w);
                if (mu <= 0.0)
                    continue;
                if (!haveCN)
                {
                    float jN[AvbdBlockDofs];
                    cN = avbdEvalDenseTripletEndpointRow(index, stateN.reference, selfFirst, hasOther,
                                                         dxSelf, dxOther, jN);
                }
                cap = avbdVelocityFrictionCap(stateN, cN, s0, mu);
            }
            if (cap > 0.0 && s0.penalty > 0.0)
            {
                const AvbdRowState s1 = avbdRowState[index + 2u];
                float j0[AvbdBlockDofs];
                const float c0 = avbdEvalDenseTripletEndpointRow(index + 1u, s0.reference, selfFirst, hasOther,
                                                                 dxSelf, dxOther, j0);
                const float trial0 = avbdTrial(s0, c0);
                float j1[AvbdBlockDofs];
                const float c1 = avbdEvalDenseTripletEndpointRow(index + 2u, s1.reference, selfFirst, hasOther,
                                                                 dxSelf, dxOther, j1);
                const float2 trial = float2(trial0, avbdTrial(s1, c1));
                const float mag = length(trial);
                if (mag > cap)
                {
                    const float2 u = trial / mag;
                    float travelU = 0.0;
                    [ForceUnroll]
                    for (uint k = 0u; k < AvbdBlockDofs; ++k)
                        travelU += (u.x * j0[k] + u.y * j1[k]) * delta[k];
                    avbdIncludeHinge(cap - mag, cap - (mag - s0.penalty * travelU), s0.penalty,
                                     bound.x, bound.y);
                }
            }
            continue;
        }
        if (pairs.z == ContactFrictionRow && (pairs.w == 1u || pairs.w == 2u))
        {
            const uint firstTangent = index + 1u - pairs.w;
            const uint4 b0 = avbdDenseBlocks[firstTangent];
            if (pairs.w == 1u || (b0.x != block && b0.y != block))
            {
                const AvbdRowState s0 = avbdRowState[firstTangent];
                float cap = s0.cap;
                if (!Position)
                {
                    const uint normalIndex = firstTangent - 1u;
                    const uint4 normal = avbdDenseBlocks[normalIndex];
                    const AvbdRowState normalState = avbdRowState[normalIndex];
                    const uint other = normal.x == block ? normal.y : normal.x;
                    avbdRefreshCachedMotion(motionBase, other, cachedOther, dxOther);
                    float jacobian[AvbdBlockDofs];
                    const float cN = avbdEvalDenseCachedRow(normalIndex, normalState.reference, normal, block,
                                                            dxSelf, dxOther, jacobian);
                    cap = avbdVelocityFrictionCap(normalState, cN, s0, asfloat(normal.w));
                }
                if (cap > 0.0 && s0.penalty > 0.0)
                {
                    const AvbdRowState s1 = avbdRowState[firstTangent + 1u];
                    const uint4 b1 = avbdDenseBlocks[firstTangent + 1u];
                    const uint other0 = b0.x == block ? b0.y : (b0.y == block ? b0.x : NoIndex);
                    avbdRefreshCachedMotion(motionBase, other0, cachedOther, dxOther);
                    float j0[AvbdBlockDofs];
                    const float c0 = avbdEvalDenseCachedRow(firstTangent, s0.reference, b0, block,
                                                            dxSelf, dxOther, j0);
                    const uint other1 = b1.x == block ? b1.y : (b1.y == block ? b1.x : NoIndex);
                    avbdRefreshCachedMotion(motionBase, other1, cachedOther, dxOther);
                    float j1[AvbdBlockDofs];
                    const float c1 = avbdEvalDenseCachedRow(firstTangent + 1u, s1.reference, b1, block,
                                                            dxSelf, dxOther, j1);
                    const float2 trial = float2(avbdTrial(s0, c0), avbdTrial(s1, c1));
                    const float mag = length(trial);
                    if (mag > cap)
                    {
                        const float2 u = trial / mag;
                        float travelU = 0.0;
                        [ForceUnroll]
                        for (uint k = 0u; k < AvbdBlockDofs; ++k)
                            travelU += (u.x * j0[k] + u.y * j1[k]) * delta[k];
                        avbdIncludeHinge(cap - mag, cap - (mag - s0.penalty * travelU), s0.penalty,
                                         bound.x, bound.y);
                    }
                }
            }
            continue;
        }
        if (!avbdUnilateralRow(pairs.z)) continue;
        const AvbdRowState state = avbdRowState[index];
        if (state.penalty <= 0.0) continue;
        avbdRefreshCachedMotion(motionBase, pairs.x == block ? pairs.y : pairs.x, cachedOther, dxOther);
        float jacobian[AvbdBlockDofs];
        const float c = avbdEvalDenseCachedRow(index, state.reference, pairs, block, dxSelf, dxOther, jacobian);
        const float oldTrial = avbdTrial(state, c);
        if (oldTrial > 0.0 || c < 0.0) continue;
        float travel = 0.0;
        [ForceUnroll]
        for (uint k = 0u; k < AvbdBlockDofs; ++k)
            travel += jacobian[k] * delta[k];
        const float newTrial = oldTrial - state.penalty * travel;
        avbdIncludeHinge(oldTrial, newTrial, state.penalty, bound.x, bound.y);
    }
    return bound;
}

// Keep the previous eight-lane reduction tree, indexed by workgroup
// invocation rather than by the implementation-defined subgroup layout.
float avbdSumHubLanes(uint first)
{
    const float a = avbdBodyScratch[first] + avbdBodyScratch[first + 1u];
    const float b = avbdBodyScratch[first + 2u] + avbdBodyScratch[first + 3u];
    const float c = avbdBodyScratch[first + 4u] + avbdBodyScratch[first + 5u];
    const float d = avbdBodyScratch[first + 6u] + avbdBodyScratch[first + 7u];
    return (a + b) + (c + d);
}

void avbdSolveHub<let Position : bool>(uint world, uint bodyBase, uint block, uint lane)
{
    static const uint AvbdHubTermStride = AvbdPrimalGroupThreads + 1u;
    static const uint AvbdHubSumBase = 1760u;
    const uint4 span = avbdGraphRecord(bodyBase + block);
    uint open;
    float gradient[AvbdBlockDofs];
    float hessian[AvbdMassWords];
    avbdGatherDenseStrided<Position>(world, block, lane, AvbdPrimalGroupThreads, bodyBase + avbdBlockCount() + span.x,
                                     span.y, open, gradient, hessian);
    [ForceUnroll]
    for (uint axis = 0u; axis < AvbdBlockDofs; ++axis)
        avbdBodyScratch[axis * AvbdHubTermStride + lane] = gradient[axis];
    [ForceUnroll]
    for (uint term = 0u; term < AvbdMassWords; ++term)
        avbdBodyScratch[(AvbdBlockDofs + term) * AvbdHubTermStride + lane] = hessian[term];
    avbdLaneOpen[lane] = open;
    GroupMemoryBarrierWithGroupSync();

    if (lane < AvbdBodySystemTerms)
    {
        const uint termBase = lane * AvbdHubTermStride;
        precise float sum = 0.0;
        [ForceUnroll]
        for (uint team = 0u; team < AvbdTeamsPerGroup; ++team)
            sum += avbdSumHubLanes(termBase + team * AvbdLanesPerBody);
        avbdBodyScratch[AvbdHubSumBase + lane] = sum;
    }
    else if (lane == AvbdBodySystemTerms)
    {
        uint anyOpen = 0u;
        for (uint i = 0u; i < AvbdPrimalGroupThreads; ++i)
            anyOpen |= avbdLaneOpen[i];
        avbdTeamOpen[0] = anyOpen;
    }
    GroupMemoryBarrierWithGroupSync();

    if (lane == 0u)
    {
        [ForceUnroll]
        for (uint axis = 0u; axis < AvbdBlockDofs; ++axis)
            gradient[axis] = avbdBodyScratch[AvbdHubSumBase + axis];
        [ForceUnroll]
        for (uint term = 0u; term < AvbdMassWords; ++term)
            hessian[term] = avbdBodyScratch[AvbdHubSumBase + AvbdBlockDofs + term];
        const AvbdDirection step = avbdBodyDirection(world, block, gradient, hessian);
        const bool hasNonzeroStep = step.descent > 0.0 ||
                                    step.delta[0] != 0.0 || step.delta[1] != 0.0 || step.delta[2] != 0.0 ||
                                    step.delta[3] != 0.0 || step.delta[4] != 0.0 || step.delta[5] != 0.0;
        uint needBound = 0u;
        if (hasNonzeroStep)
        {
            if (avbdTeamOpen[0] == 0u)
            {
                avbdCommitDirection(world, block, step, float2(0.0, 1.0));
            }
            else
            {
                needBound = 1u;
                [ForceUnroll]
                for (uint i = 0u; i < AvbdBlockDofs; ++i)
                    avbdBodyScratch[i] = step.delta[i];
                avbdBodyScratch[AvbdBlockDofs] = step.descent;
            }
        }
        avbdHubNeedBound = needBound;
    }
#ifdef INX_SHADER_TARGET_WGSL
    if (workgroupUniformLoad(avbdHubNeedBound) == 0u)
        return;
#else
    GroupMemoryBarrierWithGroupSync();
    if (avbdHubNeedBound == 0u)
        return;
#endif

    AvbdDirection step;
    [ForceUnroll]
    for (uint i = 0u; i < AvbdBlockDofs; ++i)
        step.delta[i] = avbdBodyScratch[i];
    step.descent = avbdBodyScratch[AvbdBlockDofs];
    const float2 bound = avbdLaneBound<Position>(world, block, lane, AvbdPrimalGroupThreads, open, step.delta);
    avbdBodyScratch[AvbdPrimalGroupThreads + lane] = bound.x;
    avbdBodyScratch[2u * AvbdPrimalGroupThreads + lane] = bound.y;
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u)
    {
        float2 total = float2(0.0, 1.0);
        for (uint first = 0u; first < AvbdPrimalGroupThreads; first += AvbdLanesPerBody)
            total.x += avbdSumHubLanes(AvbdPrimalGroupThreads + first);
        for (uint i = 0u; i < AvbdPrimalGroupThreads; ++i)
            total.y = min(total.y, avbdBodyScratch[2u * AvbdPrimalGroupThreads + i]);
        avbdCommitDirection(world, block, step, total);
    }
}

void avbdSolveHubTeam<let Position : bool>(uint world, uint bodyBase, uint block, uint lane)
{
    static const uint AvbdHubTermStride = AvbdPrimalGroupThreads + 1u;
    static const uint AvbdHubSumBase = 1760u;
    static const uint AvbdHubDeltaBase = 1880u;
    const uint hubSlot = lane / AvbdHubLanesPerBody;
    const uint subLane = lane % AvbdHubLanesPerBody;
    uint open = 0u;
    float gradient[AvbdBlockDofs];
    float hessian[AvbdMassWords];
    if (block != NoIndex)
    {
        const uint4 span = avbdGraphRecord(bodyBase + block);
        avbdGatherDenseStrided<Position>(world, block, subLane, AvbdHubLanesPerBody,
                                         bodyBase + avbdBlockCount() + span.x, span.y,
                                         open, gradient, hessian);
    }
    else
    {
        [ForceUnroll]
        for (uint axis = 0u; axis < AvbdBlockDofs; ++axis)
            gradient[axis] = 0.0;
        [ForceUnroll]
        for (uint term = 0u; term < AvbdMassWords; ++term)
            hessian[term] = 0.0;
    }

    [ForceUnroll]
    for (uint axis = 0u; axis < AvbdBlockDofs; ++axis)
        avbdBodyScratch[axis * AvbdHubTermStride + lane] = gradient[axis];
    [ForceUnroll]
    for (uint term = 0u; term < AvbdMassWords; ++term)
        avbdBodyScratch[(AvbdBlockDofs + term) * AvbdHubTermStride + lane] = hessian[term];
    avbdLaneOpen[lane] = open;
    GroupMemoryBarrierWithGroupSync();

    for (uint task = lane; task < AvbdHubsPerContactGroup * AvbdBodySystemTerms; task += AvbdPrimalGroupThreads)
    {
        const uint slot = task / AvbdBodySystemTerms;
        const uint term = task % AvbdBodySystemTerms;
        const uint base = term * AvbdHubTermStride + slot * AvbdHubLanesPerBody;
        const float sum = avbdSumHubLanes(base) + avbdSumHubLanes(base + 8u);
        avbdBodyScratch[AvbdHubSumBase + slot * AvbdBodySystemTerms + term] = sum;
    }
    GroupMemoryBarrierWithGroupSync();

    AvbdDirection step = {};
    bool hasNonzeroStep = false;
    if (subLane == 0u)
    {
        const uint baseLane = hubSlot * AvbdHubLanesPerBody;
        uint teamOpenMask = 0u;
        [ForceUnroll]
        for (uint k = 0u; k < AvbdHubLanesPerBody; ++k)
            teamOpenMask |= avbdLaneOpen[baseLane + k];
        uint bodyOpen = 0u;
        if (block != NoIndex)
        {
            const uint sumBase = AvbdHubSumBase + hubSlot * AvbdBodySystemTerms;
            [ForceUnroll]
            for (uint axis = 0u; axis < AvbdBlockDofs; ++axis)
                gradient[axis] = avbdBodyScratch[sumBase + axis];
            [ForceUnroll]
            for (uint term = 0u; term < AvbdMassWords; ++term)
                hessian[term] = avbdBodyScratch[sumBase + AvbdBlockDofs + term];
            step = avbdBodyDirection(world, block, gradient, hessian);
            hasNonzeroStep = step.descent > 0.0 ||
                             step.delta[0] != 0.0 || step.delta[1] != 0.0 || step.delta[2] != 0.0 ||
                             step.delta[3] != 0.0 || step.delta[4] != 0.0 || step.delta[5] != 0.0;
            if (hasNonzeroStep && teamOpenMask != 0u)
            {
                bodyOpen = 1u;
                [ForceUnroll]
                for (uint i = 0u; i < AvbdBlockDofs; ++i)
                    avbdBodyScratch[AvbdHubDeltaBase + i * AvbdHubsPerContactGroup + hubSlot] = step.delta[i];
            }
        }
        avbdTeamOpen[hubSlot] = bodyOpen;
    }
    GroupMemoryBarrierWithGroupSync();

#ifdef INX_SHADER_TARGET_WGSL
    if (lane == 0u)
    {
        uint anyOpen = 0u;
        [ForceUnroll]
        for (uint s = 0u; s < AvbdHubsPerContactGroup; ++s)
            anyOpen |= avbdTeamOpen[s];
        avbdSharedOverflow = anyOpen;
    }
    const uint groupOpen = workgroupUniformLoad(avbdSharedOverflow);
#else
    uint groupOpen = 0u;
    [ForceUnroll]
    for (uint s = 0u; s < AvbdHubsPerContactGroup; ++s)
        groupOpen |= avbdTeamOpen[s];
#endif
    if (groupOpen == 0u)
    {
        if (subLane == 0u && block != NoIndex && hasNonzeroStep)
            avbdCommitDirection(world, block, step, float2(0.0, 1.0));
        return;
    }

    float2 bound = float2(0.0, 1.0);
    if (block != NoIndex && open != 0u && avbdTeamOpen[hubSlot] != 0u)
    {
        float delta[AvbdBlockDofs];
        [ForceUnroll]
        for (uint i = 0u; i < AvbdBlockDofs; ++i)
            delta[i] = avbdBodyScratch[AvbdHubDeltaBase + i * AvbdHubsPerContactGroup + hubSlot];
        bound = avbdLaneBound<Position>(world, block, subLane, AvbdHubLanesPerBody, open, delta);
    }
    avbdBodyScratch[lane] = bound.x;
    avbdBodyScratch[AvbdPrimalGroupThreads + lane] = bound.y;
    GroupMemoryBarrierWithGroupSync();

    if (subLane == 0u && block != NoIndex && hasNonzeroStep)
    {
        const uint base = hubSlot * AvbdHubLanesPerBody;
        float2 total = float2(avbdSumHubLanes(base) + avbdSumHubLanes(base + 8u), 1.0);
        [ForceUnroll]
        for (uint c = 0u; c < AvbdHubLanesPerBody; ++c)
            total.y = min(total.y, avbdBodyScratch[AvbdPrimalGroupThreads + base + c]);
        avbdCommitDirection(world, block, step, total);
    }
}

uint avbdOrdinaryPartialSlot(uint term, uint bodySlot, uint subLane)
{
    // Swizzle subLane >= 2 across the 16-body half-banks so both 64-lane writes
    // and 16-team leader reads hit distinct shared-memory banks.
    const uint swizzledSlot = bodySlot ^ ((subLane & 2u) << 2u);
    return term * AvbdPrimalGroupThreads + subLane * AvbdBodiesPerContactGroup + swizzledSlot;
}

float avbdSumOrdinaryPartials(uint term, uint bodySlot)
{
    const float a = avbdBodyScratch[avbdOrdinaryPartialSlot(term, bodySlot, 0u)] +
                    avbdBodyScratch[avbdOrdinaryPartialSlot(term, bodySlot, 1u)];
    const float b = avbdBodyScratch[avbdOrdinaryPartialSlot(term, bodySlot, 2u)] +
                    avbdBodyScratch[avbdOrdinaryPartialSlot(term, bodySlot, 3u)];
    return a + b;
}

#ifndef INX_SHADER_TARGET_WGSL
float avbdSumTeam4Wave(float value, uint waveLane)
{
    const float pairSum = value + WaveReadLaneAt(value, waveLane ^ 1u);
    return pairSum + WaveReadLaneAt(pairSum, waveLane ^ 2u);
}
#endif

void avbdSolveOrdinaryTeam<let Position : bool>(uint world, uint bodyBase, uint block, uint lane)
{
    const uint bodySlot = lane / AvbdContactLanesPerBody;
    const uint subLane = lane % AvbdContactLanesPerBody;
    uint open = 0u;
    float gradient[AvbdBlockDofs];
    float hessian[AvbdMassWords];
    if (block != NoIndex)
    {
        const uint4 span = avbdGraphRecord(bodyBase + block);
        avbdGatherDenseStrided<Position>(world, block, subLane, AvbdContactLanesPerBody,
                                         bodyBase + avbdBlockCount() + span.x, span.y,
                                         open, gradient, hessian);
    }
    else
    {
        [ForceUnroll]
        for (uint axis = 0u; axis < AvbdBlockDofs; ++axis)
            gradient[axis] = 0.0;
        [ForceUnroll]
        for (uint term = 0u; term < AvbdMassWords; ++term)
            hessian[term] = 0.0;
    }

#ifndef INX_SHADER_TARGET_WGSL
    const uint waveLane = WaveGetLaneIndex();
    const uint waveBase = waveLane & ~3u;
    if (WaveGetLaneCount() >= 4u && WaveActiveAllTrue(WaveReadLaneAt(lane, waveBase) + subLane == lane))
    {
        const uint openPair = open | WaveReadLaneAt(open, waveLane ^ 1u);
        const uint teamOpenMask = openPair | WaveReadLaneAt(openPair, waveLane ^ 2u);
        [ForceUnroll]
        for (uint axis = 0u; axis < AvbdBlockDofs; ++axis)
            gradient[axis] = avbdSumTeam4Wave(gradient[axis], waveLane);
        [ForceUnroll]
        for (uint term = 0u; term < AvbdMassWords; ++term)
            hessian[term] = avbdSumTeam4Wave(hessian[term], waveLane);

        AvbdDirection step = {};
        bool hasNonzeroStep = false;
        uint bodyOpen = 0u;
        if (subLane == 0u && block != NoIndex)
        {
            step = avbdBodyDirection(world, block, gradient, hessian);
            hasNonzeroStep = step.descent > 0.0 ||
                             step.delta[0] != 0.0 || step.delta[1] != 0.0 || step.delta[2] != 0.0 ||
                             step.delta[3] != 0.0 || step.delta[4] != 0.0 || step.delta[5] != 0.0;
            if (hasNonzeroStep && teamOpenMask != 0u)
                bodyOpen = 1u;
        }
        const uint teamNeedBound = WaveReadLaneAt(bodyOpen, waveBase);
        if (teamNeedBound == 0u)
        {
            if (subLane == 0u && block != NoIndex && hasNonzeroStep)
                avbdCommitDirection(world, block, step, float2(0.0, 1.0));
            return;
        }

        float delta[AvbdBlockDofs];
        [ForceUnroll]
        for (uint i = 0u; i < AvbdBlockDofs; ++i)
            delta[i] = WaveReadLaneAt(step.delta[i], waveBase);
        const float2 bound = (block != NoIndex && open != 0u)
            ? avbdLaneBound<Position>(world, block, subLane, AvbdContactLanesPerBody, open, delta)
            : float2(0.0, 1.0);
        const float totalX = avbdSumTeam4Wave(bound.x, waveLane);
        const float minPair = min(bound.y, WaveReadLaneAt(bound.y, waveLane ^ 1u));
        const float totalY = min(minPair, WaveReadLaneAt(minPair, waveLane ^ 2u));
        if (subLane == 0u && block != NoIndex && hasNonzeroStep)
            avbdCommitDirection(world, block, step, float2(totalX, totalY));
        return;
    }
#endif

    [ForceUnroll]
    for (uint axis = 0u; axis < AvbdBlockDofs; ++axis)
        avbdBodyScratch[avbdOrdinaryPartialSlot(axis, bodySlot, subLane)] = gradient[axis];
    [ForceUnroll]
    for (uint term = 0u; term < AvbdMassWords; ++term)
        avbdBodyScratch[avbdOrdinaryPartialSlot(AvbdBlockDofs + term, bodySlot, subLane)] = hessian[term];
    avbdLaneOpen[lane] = open;
    GroupMemoryBarrierWithGroupSync();

    AvbdDirection step = {};
    bool hasNonzeroStep = false;
    if (subLane == 0u)
    {
        const uint baseLane = bodySlot * AvbdContactLanesPerBody;
        const uint teamOpenMask = avbdLaneOpen[baseLane] | avbdLaneOpen[baseLane + 1u] |
                                  avbdLaneOpen[baseLane + 2u] | avbdLaneOpen[baseLane + 3u];
        uint bodyOpen = 0u;
        if (block != NoIndex)
        {
            [ForceUnroll]
            for (uint axis = 0u; axis < AvbdBlockDofs; ++axis)
                gradient[axis] = avbdSumOrdinaryPartials(axis, bodySlot);
            [ForceUnroll]
            for (uint term = 0u; term < AvbdMassWords; ++term)
                hessian[term] = avbdSumOrdinaryPartials(AvbdBlockDofs + term, bodySlot);
            step = avbdBodyDirection(world, block, gradient, hessian);
            hasNonzeroStep = step.descent > 0.0 ||
                             step.delta[0] != 0.0 || step.delta[1] != 0.0 || step.delta[2] != 0.0 ||
                             step.delta[3] != 0.0 || step.delta[4] != 0.0 || step.delta[5] != 0.0;
            if (hasNonzeroStep && teamOpenMask != 0u)
            {
                bodyOpen = 1u;
                [ForceUnroll]
                for (uint i = 0u; i < AvbdBlockDofs; ++i)
                    avbdBodyScratch[AvbdHubPartialBase + i * AvbdBodiesPerContactGroup + bodySlot] = step.delta[i];
            }
        }
        avbdTeamOpen[bodySlot] = bodyOpen;
    }
    GroupMemoryBarrierWithGroupSync();

#ifdef INX_SHADER_TARGET_WGSL
    if (lane == 0u)
    {
        uint anyOpen = 0u;
        [ForceUnroll]
        for (uint s = 0u; s < AvbdBodiesPerContactGroup; ++s)
            anyOpen |= avbdTeamOpen[s];
        avbdSharedOverflow = anyOpen;
    }
    const uint groupOpen = workgroupUniformLoad(avbdSharedOverflow);
#else
    uint groupOpen = 0u;
    [ForceUnroll]
    for (uint s = 0u; s < AvbdBodiesPerContactGroup; ++s)
        groupOpen |= avbdTeamOpen[s];
#endif
    if (groupOpen == 0u)
    {
        if (subLane == 0u && block != NoIndex && hasNonzeroStep)
            avbdCommitDirection(world, block, step, float2(0.0, 1.0));
        return;
    }

    float2 bound = float2(0.0, 1.0);
    if (block != NoIndex && open != 0u && avbdTeamOpen[bodySlot] != 0u)
    {
        float delta[AvbdBlockDofs];
        [ForceUnroll]
        for (uint i = 0u; i < AvbdBlockDofs; ++i)
            delta[i] = avbdBodyScratch[AvbdHubPartialBase + i * AvbdBodiesPerContactGroup + bodySlot];
        bound = avbdLaneBound<Position>(world, block, subLane, AvbdContactLanesPerBody, open, delta);
    }
    avbdBodyScratch[avbdOrdinaryPartialSlot(0u, bodySlot, subLane)] = bound.x;
    avbdBodyScratch[avbdOrdinaryPartialSlot(1u, bodySlot, subLane)] = bound.y;
    GroupMemoryBarrierWithGroupSync();

    if (subLane == 0u && block != NoIndex && hasNonzeroStep)
    {
        float2 total = float2(avbdSumOrdinaryPartials(0u, bodySlot), 1.0);
        [ForceUnroll]
        for (uint c = 0u; c < AvbdContactLanesPerBody; ++c)
            total.y = min(total.y, avbdBodyScratch[avbdOrdinaryPartialSlot(1u, bodySlot, c)]);
        avbdCommitDirection(world, block, step, total);
    }
}

void avbdPrimalColor<let Position : bool>(uint3 group, uint lane)
{
    const uint world = group.y;
    const uint linearGroup = group.x + group.z * LinearDispatchGroupsPerRow;
    const uint base = avbdGraphBase(world);
    uint4 range = 0u;
    if (world < avbdSettings[1].z && avbdGraph[base].x == 0u)
        range = avbdGraphRecord(base + 1u + avbdPrimalDispatch.x);
    const uint bodyBase = base + AvbdGraphHeaderWords;
    const uint largeHubGroups = range.z;
    const uint medHubGroups = (range.w + AvbdHubsPerContactGroup - 1u) / AvbdHubsPerContactGroup;
    const uint totalHubGroups = largeHubGroups + medHubGroups;
    const bool largeHub = linearGroup < largeHubGroups;
    const bool medHub = !largeHub && linearGroup < totalHubGroups;
    const uint first = (linearGroup - totalHubGroups) * AvbdBodiesPerContactGroup;
    // The indirect grid takes the maximum over all worlds for this color.
    // Skip its padding before entering the workgroup pose solver.
#ifdef INX_SHADER_TARGET_WGSL
    static const uint LargeHubGroupTag = NoIndex - 3u;
    static const uint MedHubGroupTag = NoIndex - 2u;
    static const uint OrdinaryGroupTag = NoIndex - 1u;
    uint assignment = NoIndex;
    if (lane == 0u)
    {
        if (largeHub)
            assignment = LargeHubGroupTag;
        else if (medHub)
            assignment = MedHubGroupTag;
        else if (first < range.y)
            assignment = OrdinaryGroupTag;
    }
    assignment = avbdBroadcastOverflow(assignment, lane);
    if (assignment == NoIndex)
        return;
    if (assignment == LargeHubGroupTag)
    {
        avbdSolveHub<Position>(world, bodyBase, avbdGraph[bodyBase + range.x + linearGroup].w, lane);
        return;
    }
    if (assignment == MedHubGroupTag)
    {
        const uint medIndex = (linearGroup - largeHubGroups) * AvbdHubsPerContactGroup + lane / AvbdHubLanesPerBody;
        const uint hubBlock = medIndex < range.w ? avbdGraph[bodyBase + range.x + range.z + medIndex].w : NoIndex;
        avbdSolveHubTeam<Position>(world, bodyBase, hubBlock, lane);
        return;
    }
#else
    if (largeHub)
    {
        avbdSolveHub<Position>(world, bodyBase, avbdGraph[bodyBase + range.x + linearGroup].w, lane);
        return;
    }
    if (medHub)
    {
        const uint medIndex = (linearGroup - largeHubGroups) * AvbdHubsPerContactGroup + lane / AvbdHubLanesPerBody;
        const uint hubBlock = medIndex < range.w ? avbdGraph[bodyBase + range.x + range.z + medIndex].w : NoIndex;
        avbdSolveHubTeam<Position>(world, bodyBase, hubBlock, lane);
        return;
    }
    if (first >= range.y)
        return;
#endif
    const uint packedIndex = first + lane / AvbdContactLanesPerBody;
    const uint block =
        packedIndex < range.y ? avbdGraph[bodyBase + range.x + range.z + range.w + packedIndex].w : NoIndex;
    avbdSolveOrdinaryTeam<Position>(world, bodyBase, block, lane);
}

void avbdPrimalOverflowComponents<let Position : bool>(uint3 group, uint lane)
{
    const uint world = group.y;
    const uint component = group.x + group.z * LinearDispatchGroupsPerRow;
    const uint base = avbdGraphBase(world);
    const uint bodyBase = base + AvbdGraphHeaderWords;
    const uint schedule = avbdOverflowScheduleBase(avbdBlockCount(), avbdSettings[0].z, avbdSettings[1].z, world);
    uint next = NoIndex;
    if (lane == 0u && world < avbdSettings[1].z && avbdGraph[base].x == 0u)
    {
        const uint4 range = avbdGraphRecord(base + 1u + AvbdOverflowColor);
        if (component < range.y)
            next = avbdGraph[bodyBase + range.x + component].w;
    }
    while (true)
    {
        const uint block = avbdBroadcastOverflow(next, lane);
        if (block == NoIndex)
            return;
        avbdSolveHub<Position>(world, bodyBase, block, lane);
        // Only bodies in the same component can observe this displacement.
        syncAvbdGroupStorage();
        if (lane == 0u)
            next = avbdGraph[schedule + block].x;
    }
}

[shader("compute")]
[numthreads(AvbdPrimalGroupThreads, 1, 1)]
void avbd_primal_color(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    avbdPrimalColor<false>(group, lane);
}

[shader("compute")]
[numthreads(AvbdPrimalGroupThreads, 1, 1)]
void avbd_primal_overflow_components(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    avbdPrimalOverflowComponents<false>(group, lane);
}

[shader("compute")]
[numthreads(AvbdPrimalGroupThreads, 1, 1)]
void avbd_project_color(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    avbdPrimalColor<true>(group, lane);
}

[shader("compute")]
[numthreads(AvbdPrimalGroupThreads, 1, 1)]
void avbd_project_overflow_components(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    avbdPrimalOverflowComponents<true>(group, lane);
}
