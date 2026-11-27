// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
// Block-Jacobi Hessian preconditioner for the scene contact CG.
//
// The plain mass preconditioner ignores constraint stiffness, so stiff contact and Coulomb
// friction rows converge slowly and an iteration-capped solve leaves energy in the system.
// Each free body instead factors its own 6x6 Hessian block, M_b + sum_r D_r j_r j_r^T, over
// the rows that are active at the start of the solve. The factor keeps the upper-triangular
// layout read by solveSmallDenseMass, so the CG loops only switch the buffer they read.

#pragma once

static const uint BlockHessianWords = SceneBlockDofs * SceneBlockDofs;
static const uint PackedBlockFactorWords = SceneBlockDofs * (SceneBlockDofs + 1u) / 2u;

bool shouldRefactorHessian(uint iteration)
{
    return iteration < HessianRefreshIterations;
}

void addRowToBlockHessian(float weight, float jacobian[SceneBlockDofs], inout float hessian[BlockHessianWords])
{
    [ForceUnroll]
    for (uint i = 0u; i < SceneBlockDofs; ++i)
        [ForceUnroll]
        for (uint k = i; k < SceneBlockDofs; ++k)
            hessian[i * SceneBlockDofs + k] += weight * jacobian[i] * jacobian[k];
}

// Merges the six sorted transpose lists of a free body in registers so each active row touching
// the body is accumulated once without re-reading rows[] or columns[] from global memory.
INX_WGSL_NOINLINE
void assembleBlockHessianFromTranspose(uint world, uint starts[SceneBlockDofs], uint ends[SceneBlockDofs],
                                       inout float hessian[BlockHessianWords])
{
    const uint rowBase = world * settings[0].z;
    uint cur[SceneBlockDofs];
    uint headRow[SceneBlockDofs];
    float headVal[SceneBlockDofs];
    [ForceUnroll]
    for (uint a = 0u; a < SceneBlockDofs; ++a)
    {
        cur[a] = starts[a];
        if (starts[a] < ends[a])
        {
            const TransposedConstraint entry = transposeEntries[starts[a]];
            headRow[a] = entry.row;
            headVal[a] = entry.value;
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
                    const TransposedConstraint entry = transposeEntries[next];
                    headRow[a] = entry.row;
                    headVal[a] = entry.value;
                }
                else
                {
                    headRow[a] = NoIndex;
                }
            }
            jacobian[a] = sum;
        }
        const float weight = constraintState[rowBase + minRow].weight;
        if (weight > 0.0)
            addRowToBlockHessian(weight, jacobian, hessian);
    }
}

uint blockHessianFactorOffset(uint world, uint block)
{
    // The scene Hessian is a separate dense block array, indexed by the free-body block ID.
    return (world * cgOptions[3].x + block) * BlockHessianWords;
}

// Adds the body's mass block and factors H = U^T U in registers (upper triangle).
void factorBlockHessianInRegisters(uint world, uint block, inout float hessian[BlockHessianWords])
{
    const uint massBase = world * cgOptions[0].z + block * sceneMassRow(SceneBlockDofs);
    [ForceUnroll]
    for (uint i = 0u; i < SceneBlockDofs; ++i)
        [ForceUnroll]
        for (uint k = i; k < SceneBlockDofs; ++k)
            hessian[i * SceneBlockDofs + k] += massMatrix[massBase + sceneMassRow(k) + i];
    [ForceUnroll]
    for (uint i = 0u; i < SceneBlockDofs; ++i)
    {
        float pivot = hessian[i * SceneBlockDofs + i];
        [ForceUnroll]
        for (uint k = 0u; k < i; ++k)
            pivot -= hessian[k * SceneBlockDofs + i] * hessian[k * SceneBlockDofs + i];
        const float diagonal = sqrt(max(pivot, CgMinValue));
        hessian[i * SceneBlockDofs + i] = diagonal;
        [ForceUnroll]
        for (uint j = i + 1u; j < SceneBlockDofs; ++j)
        {
            float value = hessian[i * SceneBlockDofs + j];
            [ForceUnroll]
            for (uint k = 0u; k < i; ++k)
                value -= hessian[k * SceneBlockDofs + i] * hessian[k * SceneBlockDofs + j];
            hessian[i * SceneBlockDofs + j] = value / diagonal;
        }
    }
}

void solveRegisterBlockHessian(float hessian[BlockHessianWords], inout float values[SmallMassWidth])
{
    [ForceUnroll]
    for (uint i = 0u; i < SceneBlockDofs; ++i)
    {
        float value = values[i];
        [ForceUnroll]
        for (uint k = 0u; k < i; ++k)
            value -= hessian[k * SceneBlockDofs + i] * values[k];
        values[i] = value / hessian[i * SceneBlockDofs + i];
    }
    [ForceUnroll]
    for (uint i = SceneBlockDofs; i != 0u; --i)
    {
        const uint column = i - 1u;
        float value = values[column];
        [ForceUnroll]
        for (uint k = i; k < SceneBlockDofs; ++k)
            value -= hessian[column * SceneBlockDofs + k] * values[k];
        values[column] = value / hessian[column * SceneBlockDofs + column];
    }
}

void writeBlockHessianUpper(uint world, uint block, float hessian[BlockHessianWords])
{
    const uint factor = blockHessianFactorOffset(world, block);
    [ForceUnroll]
    for (uint i = 0u; i < SceneBlockDofs; ++i)
        [ForceUnroll]
        for (uint j = i; j < SceneBlockDofs; ++j)
            hessianFactors[factor + i * SceneBlockDofs + j] = hessian[i * SceneBlockDofs + j];
}

// Adds the body's mass block, factors H = U^T U and stores U for solveSmallDenseMass.
void storeBlockHessianFactor(uint world, uint block, inout float hessian[BlockHessianWords])
{
    factorBlockHessianInRegisters(world, block, hessian);
    writeBlockHessianUpper(world, block, hessian);
}

// Register-resident 6x6 Cholesky factor and solve for tiny 1- and 2-body packed islands.
void factorPackedBodyHessian(uint world, uint block, uint firstDof, uint rowCount,
                             uint localRows[PackedIslandRows], out float upper[PackedBlockFactorWords])
{
    const uint massBase = world * cgOptions[0].z + block * sceneMassRow(SceneBlockDofs);
    [ForceUnroll]
    for (uint col = 0u; col < SceneBlockDofs; ++col)
        [ForceUnroll]
        for (uint row = 0u; row <= col; ++row)
            upper[sceneMassRow(col) + row] = massMatrix[massBase + sceneMassRow(col) + row];

    const uint rowBase = world * settings[0].z;
    const uint columnBase = world * settings[0].w;
    for (uint r = 0u; r < rowCount; ++r)
    {
        const uint rowIndex = rowBase + localRows[r];
        const float weight = constraintState[rowIndex].weight;
        if (weight <= 0.0)
            continue;
        const uint2 range = rows[rowIndex].layout.xy;
        float jacobian[SceneBlockDofs];
        [ForceUnroll]
        for (uint a = 0u; a < SceneBlockDofs; ++a)
            jacobian[a] = 0.0;
        bool touches = false;
        for (uint k = 0u; k < range.y; ++k)
        {
            const ConstraintColumn column = columns[columnBase + range.x + k];
            if (column.dof >= firstDof && column.dof < firstDof + SceneBlockDofs && column.value != 0.0)
            {
                jacobian[column.dof - firstDof] = column.value;
                touches = true;
            }
        }
        if (touches)
        {
            [ForceUnroll]
            for (uint col = 0u; col < SceneBlockDofs; ++col)
                [ForceUnroll]
                for (uint row = 0u; row <= col; ++row)
                    upper[sceneMassRow(col) + row] += weight * jacobian[row] * jacobian[col];
        }
    }

    [ForceUnroll]
    for (uint i = 0u; i < SceneBlockDofs; ++i)
    {
        float pivot = upper[sceneMassRow(i) + i];
        for (uint k = 0u; k < i; ++k)
        {
            const float v = upper[sceneMassRow(i) + k];
            pivot -= v * v;
        }
        const float diag = sqrt(max(pivot, CgMinValue));
        upper[sceneMassRow(i) + i] = diag;
        const float invDiag = 1.0 / diag;
        for (uint j = i + 1u; j < SceneBlockDofs; ++j)
        {
            float value = upper[sceneMassRow(j) + i];
            for (uint k = 0u; k < i; ++k)
                value -= upper[sceneMassRow(i) + k] * upper[sceneMassRow(j) + k];
            upper[sceneMassRow(j) + i] = value * invDiag;
        }
    }
}

void solvePackedBodyHessian(float upper[PackedBlockFactorWords], inout float values[SceneBlockDofs])
{
    [ForceUnroll]
    for (uint i = 0u; i < SceneBlockDofs; ++i)
    {
        float value = values[i];
        for (uint k = 0u; k < i; ++k)
            value -= upper[sceneMassRow(i) + k] * values[k];
        values[i] = value / upper[sceneMassRow(i) + i];
    }
    [ForceUnroll]
    for (uint i = SceneBlockDofs; i != 0u; --i)
    {
        const uint col = i - 1u;
        float value = values[col];
        for (uint k = i; k < SceneBlockDofs; ++k)
            value -= upper[sceneMassRow(k) + col] * values[k];
        values[col] = value / upper[sceneMassRow(col) + col];
    }
}
