// SPDX-FileCopyrightText: 2025 The Newton Developers
// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
// Slang adaptation of MuJoCo Warp _src/solver.py rigid contact solver data and workgroup reductions.

#include "contact.slang"
#include "constraint_data.slang"
#include "solver_worlds.slang"

static const uint CgWidth = 64;
static const uint LargeCgWidth = 256;
static const float CgMinValue = 1.0e-15;
static const float AlphaNoise = 9.5367431640625e-7;
static const uint Running = 0;
static const uint Converged = 1;
static const uint IterationLimit = 2;
static const uint CapacityExceeded = 3;
static const uint InvalidFactor = 4;
static const uint LineSearchLimit = 1;

struct CgWorld
{
    uint4 progress; // accepted/attempted iterations, status, active rows, warning bits
    float4 search; // alpha, improvement, squared direction norm, inverse inertia trace
    float2 gauss; // smooth cost slope, curvature
};

[[vk::binding(0, 0)]] StructuredBuffer<uint4> settings;
[[vk::binding(1, 0)]] StructuredBuffer<uint4> cgOptions; // iteration limit, line limit, packed mass length, Hessian tile budget
[[vk::binding(2, 0)]] RWStructuredBuffer<Atomic<uint>> rowCounts;
[[vk::binding(3, 0)]] StructuredBuffer<ConstraintRow> rows;
[[vk::binding(4, 0)]] StructuredBuffer<ConstraintColumn> columns;
[[vk::binding(5, 0)]] StructuredBuffer<Contact> contacts;
[[vk::binding(6, 0)]] RWStructuredBuffer<ConstraintSolveState> constraintState;
[[vk::binding(8, 0)]] RWStructuredBuffer<float> acceleration;
[[vk::binding(9, 0)]] StructuredBuffer<float> smoothForce;
[[vk::binding(10, 0)]] StructuredBuffer<float> massMatrix;
// DOF row offsets followed by pairs of (DOF, packed matrix offset), diagonal first.
[[vk::binding(11, 0)]] StructuredBuffer<uint> massTopology;
[[vk::binding(12, 0)]] RWStructuredBuffer<float> gradient;
[[vk::binding(13, 0)]] StructuredBuffer<float> preconditionedGradient;
[[vk::binding(15, 0)]] RWStructuredBuffer<float4> directionHistory; // previous gradient, preconditioned, direction
[[vk::binding(16, 0)]] RWStructuredBuffer<CgWorld> worlds;
[[vk::binding(17, 0)]] RWStructuredBuffer<float2> massProducts; // M * acceleration, M * direction

groupshared float4 cgReduction[LargeCgWidth];
groupshared uint uniformStatus;

float4 reduceCg(float4 partial, uint lane, uint width = CgWidth)
{
    __target_switch
    {
    case spirv:
        const float4 waveSum = WaveActiveSum(partial);
        const uint waveSize = WaveGetLaneCount();
        if (waveSize >= width)
            return waveSum;
        if (WaveIsFirstLane())
            cgReduction[lane / waveSize] = waveSum;
        GroupMemoryBarrierWithGroupSync();
        const uint waves = (width + waveSize - 1u) / waveSize;
        const float4 total = lane < waves ? cgReduction[lane] : float4(0.0);
        const float4 reduced = WaveActiveSum(total);
        if (lane == 0u)
            cgReduction[0] = reduced;
        GroupMemoryBarrierWithGroupSync();
        const float4 result = cgReduction[0];
        // The first wave writes slot 0 again in the next reduction; every wave must read this total first.
        GroupMemoryBarrierWithGroupSync();
        return result;
    default:
        cgReduction[lane] = partial;
        GroupMemoryBarrierWithGroupSync();
        for (uint stride = width / 2; stride > 0; stride >>= 1)
        {
            if (lane < stride)
                cgReduction[lane] += cgReduction[lane + stride];
            GroupMemoryBarrierWithGroupSync();
        }
        const float4 sum = cgReduction[0];
        GroupMemoryBarrierWithGroupSync();
        return sum;
    }
}

void reduceCgTriple(float3 a, float3 b, float3 c, uint lane, uint width,
                    out float3 outA, out float3 outB, out float3 outC)
{
    const float4 v0 = float4(a, b.x);
    const float4 v1 = float4(b.yz, c.xy);
    const float4 v2 = float4(c.z, 0.0, 0.0, 0.0);
    __target_switch
    {
    case spirv:
        const float4 w0 = WaveActiveSum(v0);
        const float4 w1 = WaveActiveSum(v1);
        const float4 w2 = WaveActiveSum(v2);
        const uint waveSize = WaveGetLaneCount();
        if (waveSize >= width)
        {
            outA = w0.xyz;
            outB = float3(w0.w, w1.xy);
            outC = float3(w1.zw, w2.x);
            return;
        }
        const uint waveId = lane / waveSize;
        if (WaveIsFirstLane())
        {
            cgReduction[3u * waveId + 0u] = w0;
            cgReduction[3u * waveId + 1u] = w1;
            cgReduction[3u * waveId + 2u] = w2;
        }
        GroupMemoryBarrierWithGroupSync();
        const uint waves = (width + waveSize - 1u) / waveSize;
        const float4 p0 = lane < waves ? cgReduction[3u * lane + 0u] : float4(0.0);
        const float4 p1 = lane < waves ? cgReduction[3u * lane + 1u] : float4(0.0);
        const float4 p2 = lane < waves ? cgReduction[3u * lane + 2u] : float4(0.0);
        const float4 r0 = WaveActiveSum(p0);
        const float4 r1 = WaveActiveSum(p1);
        const float4 r2 = WaveActiveSum(p2);
        if (lane == 0u)
        {
            cgReduction[0] = r0;
            cgReduction[1] = r1;
            cgReduction[2] = r2;
        }
        GroupMemoryBarrierWithGroupSync();
        const float4 t0 = cgReduction[0];
        const float4 t1 = cgReduction[1];
        const float4 t2 = cgReduction[2];
        GroupMemoryBarrierWithGroupSync();
        outA = t0.xyz;
        outB = float3(t0.w, t1.xy);
        outC = float3(t1.zw, t2.x);
    default:
        const float4 rA = reduceCg(v0, lane, width);
        const float4 rB = reduceCg(v1, lane, width);
        const float4 rC = reduceCg(v2, lane, width);
        outA = rA.xyz;
        outB = float3(rA.w, rB.xy);
        outC = float3(rB.zw, rC.x);
    }
}

uint broadcastCg(uint value, uint lane)
{
    if (lane == 0)
        uniformStatus = value;
    GroupMemoryBarrierWithGroupSync();
    const uint result = workgroupUniformLoad(uniformStatus);
    GroupMemoryBarrierWithGroupSync();
    return result;
}
