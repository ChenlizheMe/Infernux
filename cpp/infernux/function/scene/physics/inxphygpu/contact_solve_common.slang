// SPDX-FileCopyrightText: 2025 The Newton Developers
// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
// Slang adaptation of MuJoCo Warp _src/solver.py rigid contact solver data and workgroup reductions.

#include "contact.slang"
#include "constraint_data.slang"
#include "solver_worlds.slang"

static const uint CgWidth = 64;
static const uint LargeCgWidth = 256;
static const float CgMinValue = ContactSolverMinValue;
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

// Outline large solver helpers on WGSL and mobile SPIR-V targets where deep
// inlining triggers register spills or mobile driver miscompilation, while
// keeping full inlining on desktop SPIR-V for fast pipeline builds and peak occupancy.
#if defined(INX_SHADER_TARGET_WGSL) || defined(INX_OUTLINE_SOLVER_HELPERS)
#define INX_WGSL_NOINLINE [noinline]
#else
#define INX_WGSL_NOINLINE
#endif

groupshared float4 cgReduction[LargeCgWidth];
groupshared uint uniformStatus;

float4 reduceCg(float4 partial, uint lane, uint width = CgWidth)
{
#ifndef INX_SHADER_TARGET_WGSL
    if (WaveGetLaneCount() == 32u && (width & 31u) == 0u)
    {
        const float4 waveSum = WaveActiveSum(partial);
        const uint numWaves = width >> 5u;
        if (numWaves == 1u)
            return waveSum;
        if (WaveIsFirstLane())
            cgReduction[lane >> 5u] = waveSum;
        GroupMemoryBarrierWithGroupSync();
        float4 total = cgReduction[0];
        for (uint w = 1u; w < numWaves; ++w)
            total += cgReduction[w];
        GroupMemoryBarrierWithGroupSync();
        return total;
    }
#endif
    // Local invocation indices define the shared-memory layout. Vulkan's
    // subgroup membership and lane order need not follow these indices.
    cgReduction[lane] = partial;
    GroupMemoryBarrierWithGroupSync();
    const uint treeWidth = 1u << uint(firstbithigh(width));
    if (treeWidth != width)
    {
        // Super-island DOF tiles use 192 lanes.
        if (lane < width - treeWidth)
            cgReduction[lane] += cgReduction[lane + treeWidth];
        GroupMemoryBarrierWithGroupSync();
    }
    for (uint stride = treeWidth / 2u; stride > 0u; stride >>= 1u)
    {
        if (lane < stride)
            cgReduction[lane] += cgReduction[lane + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    const float4 sum = cgReduction[0];
    GroupMemoryBarrierWithGroupSync();
    return sum;
}

#ifndef INX_SHADER_TARGET_WGSL
void reduceCgTriple(float3 a, float3 b, float3 c, uint lane, uint width,
                    out float3 outA, out float3 outB, out float3 outC)
{
    if (WaveGetLaneCount() == 32u && (width & 31u) == 0u)
    {
        const float3 wa = WaveActiveSum(a);
        const float3 wb = WaveActiveSum(b);
        const float3 wc = WaveActiveSum(c);
        const uint numWaves = width >> 5u;
        if (numWaves == 1u)
        {
            outA = wa;
            outB = wb;
            outC = wc;
            return;
        }
        const uint waveIdx = lane >> 5u;
        if (WaveIsFirstLane())
        {
            cgReduction[3u * waveIdx] = float4(wa, wb.x);
            cgReduction[3u * waveIdx + 1u] = float4(wb.yz, wc.xy);
            cgReduction[3u * waveIdx + 2u] = float4(wc.z, 0.0, 0.0, 0.0);
        }
        GroupMemoryBarrierWithGroupSync();
        float4 r0 = cgReduction[0];
        float4 r1 = cgReduction[1];
        float4 r2 = cgReduction[2];
        for (uint w = 1u; w < numWaves; ++w)
        {
            r0 += cgReduction[3u * w];
            r1 += cgReduction[3u * w + 1u];
            r2 += cgReduction[3u * w + 2u];
        }
        GroupMemoryBarrierWithGroupSync();
        outA = r0.xyz;
        outB = float3(r0.w, r1.xy);
        outC = float3(r1.zw, r2.x);
        return;
    }
    // Reuse cgReduction so cooperative island kernels fit within 32 KB shared memory on mobile GPUs.
    const float4 r0 = reduceCg(float4(a, b.x), lane, width);
    const float4 r1 = reduceCg(float4(b.yz, c.xy), lane, width);
    const float4 r2 = reduceCg(float4(c.z, 0.0, 0.0, 0.0), lane, width);
    outA = r0.xyz;
    outB = float3(r0.w, r1.xy);
    outC = float3(r1.zw, r2.x);
}
#endif

uint broadcastCg(uint value, uint lane)
{
    if (lane == 0)
        uniformStatus = value;
    GroupMemoryBarrierWithGroupSync();
    const uint result = workgroupUniformLoad(uniformStatus);
    GroupMemoryBarrierWithGroupSync();
    return result;
}
