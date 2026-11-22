// SPDX-FileCopyrightText: 2025 The Newton Developers
// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
// Slang adaptation of MuJoCo Warp _src/smooth.py solve_m.

static const uint CompactMassBlock = 0xfffffffeu;
static const uint SmallMassWidth = 8;

struct DenseMassBlock
{
    uint firstDof;
    uint dofCount;
    uint factorOffset;
    uint gatherOffset;
};

void solveSmallDenseMass(uint n, uint factor, RWStructuredBuffer<float> factors, inout float values[SmallMassWidth])
{
    for (uint i = 0; i < n; ++i)
    {
        float value = values[i];
        for (uint k = 0; k < i; ++k)
            value -= factors[factor + k * n + i] * values[k];
        values[i] = value / factors[factor + i * n + i];
    }
    for (uint i = n; i != 0; --i)
    {
        const uint column = i - 1;
        float value = values[column];
        for (uint k = i; k < n; ++k)
            value -= factors[factor + column * n + k] * values[k];
        values[column] = value / factors[factor + column * n + column];
    }
}
