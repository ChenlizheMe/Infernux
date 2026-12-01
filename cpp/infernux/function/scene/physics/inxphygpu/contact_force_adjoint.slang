// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "contact_force.slang"
#include "linear_dispatch.slang"

[[vk::binding(0, 0)]] StructuredBuffer<float> residuals;
[[vk::binding(1, 0)]] StructuredBuffer<float> diagonals;
[[vk::binding(2, 0)]] StructuredBuffer<float> coefficients;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> forces;
[[vk::binding(4, 0)]] StructuredBuffer<float> forceSeed;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> residualGradient;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> diagonalGradient;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> coefficientGradient;

ContactSignal loadSignal(StructuredBuffer<float> buffer, uint base)
{
    ContactSignal result;
    [ForceUnroll]
    for (uint axis = 0; axis < ContactAxes; ++axis)
        result.values[axis] = buffer[base + axis];
    return result;
}

void storeSignal(RWStructuredBuffer<float> buffer, uint base, ContactSignal values)
{
    [ForceUnroll]
    for (uint axis = 0; axis < ContactAxes; ++axis)
        buffer[base + axis] = values.values[axis];
}

void applyContactForce<let Coulomb : bool, let Reverse : bool>(uint3 id)
{
    uint words, stride;
    residuals.GetDimensions(words, stride);
    const uint contact = linearWorkIndex<64>(id);
    if (contact >= words / ContactAxes)
        return;
    const uint base = contact * ContactAxes;
    const ContactSignal residual = loadSignal(residuals, base);
    const ContactSignal diagonal = loadSignal(diagonals, base);
    const ContactSignal coefficient = loadSignal(coefficients, base);
    if (Reverse)
    {
        var residualPair = diffPair(residual);
        var diagonalPair = diffPair(diagonal);
        var coefficientPair = diffPair(coefficient);
        const ContactSignal seed = loadSignal(forceSeed, base);
        ContactSignal.Differential differential;
        differential.values = seed.values;
        bwd_diff(contactForce<Coulomb>)(residualPair, diagonalPair, coefficientPair, differential);
        ContactSignal gradient;
        gradient.values = residualPair.d.values;
        storeSignal(residualGradient, base, gradient);
        gradient.values = diagonalPair.d.values;
        storeSignal(diagonalGradient, base, gradient);
        gradient.values = coefficientPair.d.values;
        storeSignal(coefficientGradient, base, gradient);
    }
    else
        storeSignal(forces, base, contactForce<Coulomb>(residual, diagonal, coefficient));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void coulomb_force(uint3 id : SV_DispatchThreadID)
{
    applyContactForce<true, false>(id);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void coulomb_force_backward(uint3 id : SV_DispatchThreadID)
{
    applyContactForce<true, true>(id);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void elliptic_force(uint3 id : SV_DispatchThreadID)
{
    applyContactForce<false, false>(id);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void elliptic_force_backward(uint3 id : SV_DispatchThreadID)
{
    applyContactForce<false, true>(id);
}
