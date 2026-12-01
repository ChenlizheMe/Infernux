// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "linear_dispatch.slang"

static const uint Running = 0u;
static const uint Converged = 1u;
static const uint ToleranceNotMet = 2u;
static const uint Breakdown = 3u;
static const uint Width = 64u;

[[vk::binding(0, 0)]] StructuredBuffer<uint4> settings;
[[vk::binding(1, 0)]] StructuredBuffer<uint4> parameters; // world row, relative tolerance squared
[[vk::binding(2, 0)]] StructuredBuffer<float> seed;
[[vk::binding(3, 0)]] StructuredBuffer<uint> massTopology;
[[vk::binding(4, 0)]] StructuredBuffer<float> massMatrix;
[[vk::binding(5, 0)]] RWStructuredBuffer<float4> vectors; // residual, inverse diagonal, solution, unused
[[vk::binding(6, 0)]] RWStructuredBuffer<float> direction;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint4> control; // status, iterations, residual dot preconditioned residual, seed norm squared
[[vk::binding(8, 0)]] StructuredBuffer<float> product;
[[vk::binding(9, 0)]] RWStructuredBuffer<float> solution;
[[vk::binding(10, 0)]] RWStructuredBuffer<uint4> diagnostics; // status, iterations, true residual squared, seed norm squared
[[vk::binding(11, 0)]] StructuredBuffer<float> curvature;
[[vk::binding(12, 0)]] RWStructuredBuffer<float> referenceGradient;

groupshared float4 partials[Width];

float4 reduce(float4 value, uint lane)
{
    partials[lane] = value;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = Width / 2u; stride > 0u; stride /= 2u)
    {
        if (lane < stride)
            partials[lane] += partials[lane + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    const float4 sum = partials[0];
    GroupMemoryBarrierWithGroupSync();
    return sum;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void initialize_vectors(uint3 id : SV_DispatchThreadID)
{
    const uint index = linearWorkIndex<64>(id);
    const uint dofs = settings[1].y;
    const uint worlds = settings[1].z;
    if (index >= dofs * worlds)
        return;
    const uint world = index / dofs;
    if (world != parameters[0].x)
    {
        direction[index] = 0.0;
        return;
    }
    const uint dof = index % dofs;
    uint massWords, stride;
    massMatrix.GetDimensions(massWords, stride);
    // Each mass-topology row lists its diagonal first.
    const uint diagonal = massTopology[dofs + 2u + 2u * massTopology[dof]];
    const float mass = massMatrix[world * (massWords / worlds) + diagonal];
    const float inverse = mass > 0.0 && isfinite(mass) ? 1.0 / mass : 0.0;
    const float residual = seed[dof];
    vectors[dof] = float4(residual, inverse, 0.0, 0.0);
    direction[index] = residual * inverse;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void initialize_control(uint lane : SV_GroupIndex)
{
    float4 metrics = 0.0;
    for (uint dof = lane; dof < settings[1].y; dof += Width)
    {
        const float2 state = vectors[dof].xy;
        const float squared = state.x * state.x;
        metrics.xyz += float3(squared * state.y, squared, state.y <= 0.0 ? 1.0 : 0.0);
    }
    metrics = reduce(metrics, lane);
    if (lane == 0u)
    {
        const bool valid = metrics.z == 0.0 && isfinite(metrics.x) && isfinite(metrics.y);
        const uint status = !valid ? Breakdown :
                            metrics.y == 0.0 ? Converged : metrics.x > 0.0 ? Running : Breakdown;
        control[0] = uint4(status, 0u, asuint(metrics.x), asuint(metrics.y));
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void advance_iteration(uint lane : SV_GroupIndex)
{
    const uint4 step = control[0];
    const uint dofs = settings[1].y;
    const uint base = parameters[0].x * dofs;
    const bool running = step.x == Running;
    float denominator = 0.0;
    if (running)
        for (uint dof = lane; dof < dofs; dof += Width)
            denominator += direction[base + dof] * product[base + dof];
    denominator = reduce(float4(denominator, 0.0, 0.0, 0.0), lane).x;
    const float rho = asfloat(step.z);
    const float alpha = running && denominator > 0.0 ? rho / denominator : 0.0;
    const bool advance = running && denominator > 0.0 && isfinite(denominator) && isfinite(alpha);

    float2 metrics = 0.0;
    if (advance)
        for (uint dof = lane; dof < dofs; dof += Width)
        {
            float4 state = vectors[dof];
            state.z += alpha * direction[base + dof];
            state.x -= alpha * product[base + dof];
            vectors[dof] = state;
            const float squared = state.x * state.x;
            metrics += float2(squared * state.y, squared);
        }
    metrics = reduce(float4(metrics, 0.0, 0.0), lane).xy;
    const bool converged = advance && metrics.y <= asfloat(parameters[0].y) * asfloat(step.w);
    const float beta = advance && !converged ? metrics.x / rho : 0.0;
    const bool continueSolve = advance && !converged && metrics.x > 0.0 && isfinite(beta) && isfinite(metrics.y);
    if (continueSolve)
        for (uint dof = lane; dof < dofs; dof += Width)
        {
            const float2 state = vectors[dof].xy;
            direction[base + dof] = state.x * state.y + beta * direction[base + dof];
        }
    if (lane == 0u && running)
        control[0] = uint4(converged ? Converged : continueSolve ? Running : Breakdown,
                            step.y + uint(advance), asuint(metrics.x), step.w);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void verify_direction(uint3 id : SV_DispatchThreadID)
{
    const uint dof = linearWorkIndex<64>(id);
    const uint dofs = settings[1].y;
    if (dof < dofs)
    {
        const float value = vectors[dof].z;
        direction[parameters[0].x * dofs + dof] = value;
        solution[dof] = value;
    }
}

// The reference enters the residual as J*a - reference. Its adjoint is
// -dF/dr transposed applied to J*lambda, already computed by the final matvec.
[shader("compute")]
[numthreads(64, 1, 1)]
void write_reference_gradient(uint3 id : SV_DispatchThreadID)
{
    const uint row = linearWorkIndex<64>(id);
    const uint capacity = settings[0].z;
    if (row < capacity)
        referenceGradient[row] = curvature[parameters[0].x * capacity + row];
}

[shader("compute")]
[numthreads(64, 1, 1)]
void report_residual(uint lane : SV_GroupIndex)
{
    const uint dofs = settings[1].y;
    const uint base = parameters[0].x * dofs;
    float squared = 0.0;
    for (uint dof = lane; dof < dofs; dof += Width)
    {
        const float residual = seed[dof] - product[base + dof];
        squared += residual * residual;
    }
    squared = reduce(float4(squared, 0.0, 0.0, 0.0), lane).x;
    if (lane == 0u)
    {
        const uint4 step = control[0];
        const bool valid = step.x != Breakdown && isfinite(squared);
        const uint status = !valid ? Breakdown :
            squared <= asfloat(parameters[0].y) * asfloat(step.w) ? Converged : ToleranceNotMet;
        diagnostics[0] = uint4(status, step.y, asuint(squared), step.w);
    }
}
