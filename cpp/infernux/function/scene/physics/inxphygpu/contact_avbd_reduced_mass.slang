// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "model.slang"
#include "constraint_data.slang"
#include "contact_avbd_data.slang"

[[vk::binding(0,0)]] StructuredBuffer<uint4> settings;
[[vk::binding(1,0)]] StructuredBuffer<uint> acceptedRows;
[[vk::binding(2,0)]] StructuredBuffer<ConstraintRow> rows;
[[vk::binding(3,0)]] StructuredBuffer<ConstraintColumn> columns;
// Header: factor world stride, dense factor words, nv, DOF metadata offset,
// sparse topology offset, and DOF-to-factor map offset.
// Then small/tiled DenseMassBlocks followed by original ModelDof.indices and
// the original sparse topology. Each DOF maps to its record address, or to
// its own address in the map for a compact diagonal factor.
[[vk::binding(4,0)]] StructuredBuffer<uint> topology;
[[vk::binding(5,0)]] StructuredBuffer<float> factors;
[[vk::binding(6,0)]] StructuredBuffer<float> inverseDiagonal;
// The penalty output is followed by a reusable nv-word solution per worker.
[[vk::binding(7,0)]] RWStructuredBuffer<float> scratch;

uint4 massRecord(uint at)
{
    return uint4(topology[at],topology[at+1u],topology[at+2u],topology[at+3u]);
}

void reducedSolveDense(uint world, uint4 block, uint base)
{
    const uint first = block.x, n = block.y;
    const uint factor = world*topology[0]+block.z;
    for (uint i=0u;i<n;++i)
    {
        float v=scratch[base+first+i];
        for (uint k=0u;k<i;++k) v-=factors[factor+k*n+i]*scratch[base+first+k];
        scratch[base+first+i]=v/factors[factor+i*n+i];
    }
    for (uint count=n;count!=0u;--count)
    {
        const uint i=count-1u;
        float v=scratch[base+first+i];
        for (uint k=i+1u;k<n;++k) v-=factors[factor+i*n+k]*scratch[base+first+k];
        scratch[base+first+i]=v/factors[factor+i*n+i];
    }
}

void reducedSolveSparse(uint world, uint4 block, uint base)
{
    const uint sparse = topology[4];
    const uint factor = world*topology[0]+topology[1];
    // Same descending L^T then ascending D/L substitutions as solve_sparse_mass.
    for (uint count=block.y;count!=0u;--count)
    {
        const uint level=sparse+topology[sparse]+2u*(block.x+count-1u);
        for (uint j=0u;j<topology[level+1u];++j)
        {
            const uint row=sparse+topology[sparse+1u]+3u*(topology[level]+j);
            float v=scratch[base+topology[row]];
            for (uint c=0u;c<topology[row+2u];++c)
            {
                const uint at=sparse+topology[sparse+2u]+2u*(topology[row+1u]+c);
                v-=factors[factor+topology[at+1u]]*scratch[base+topology[at]];
            }
            scratch[base+topology[row]]=v;
        }
    }
    for (uint l=0u;l<block.y;++l)
    {
        const uint level=sparse+topology[sparse]+2u*(block.x+l);
        for (uint j=0u;j<topology[level+1u];++j)
        {
            const uint row=topology[sparse+topology[sparse+1u]+3u*(topology[level]+j)];
            const uint4 dof=massRecord(topology[3]+4u*row);
            uint parent=dof.y;
            float v=scratch[base+row]*inverseDiagonal[world*topology[2]+row];
            for (uint e=dof.w-1u;e!=0u;--e)
            {
                v-=factors[factor+dof.z+e-1u]*scratch[base+parent];
                parent=topology[topology[3]+4u*parent+1u];
            }
            scratch[base+row]=v;
        }
    }
}

void reducedSolveRowFactors(uint world, uint colBase, uint count, uint workBase)
{
    const uint owners = topology[5];
    uint firstColumn = 0u;
    while (firstColumn < count)
    {
        const uint dof = columns[colBase + firstColumn].dof;
        const uint key = topology[owners + dof];
        uint end = firstColumn + 1u;
        while (end < count && topology[owners + columns[colBase + end].dof] == key)
            ++end;

        // Imported rows may interleave columns of the same factor. Assemble
        // each RHS once and keep its coefficients in source order.
        bool visited = false;
        for (uint c = 0u; c < firstColumn && !visited; ++c)
            visited = topology[owners + columns[colBase + c].dof] == key;
        if (!visited)
        {
            const bool diagonal = key >= owners;
            const bool sparse = !diagonal && key >= topology[4];
            uint4 block = uint4(dof, 1u, 0u, 0u);
            if (!diagonal)
                block = massRecord(key);
            const uint first = sparse ? block.z : block.x;
            const uint width = sparse ? block.w : block.y;
            for (uint d = 0u; d < width; ++d)
                scratch[workBase + first + d] = 0.0;
            for (uint c = firstColumn; c < count; ++c)
            {
                const ConstraintColumn col = columns[colBase + c];
                if (topology[owners + col.dof] == key)
                    scratch[workBase + col.dof] += col.value;
            }
            if (diagonal)
                scratch[workBase + first] *= inverseDiagonal[world * topology[2] + first];
            else if (sparse)
                reducedSolveSparse(world, block, workBase);
            else
                reducedSolveDense(world, block, workBase);
        }
        firstColumn = end;
    }
}

static const uint AvbdReducedPenaltyWorkers = 32u;

[shader("compute")]
[numthreads(AvbdReducedPenaltyWorkers, 1, 1)]
void avbd_reduced_prepare_penalties(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint world = group.y;
    const uint worlds = settings[1].z;
    if (world >= worlds || acceptedRows[world] == NoIndex) return;
    const uint nv = settings[1].y;
    const uint rowCap = settings[0].z;
    const uint penaltyBase = world * (nv + rowCap) + nv;
    const uint workBase = worlds * (nv + rowCap) + (world * AvbdReducedPenaltyWorkers + lane) * nv;
    const float h = asfloat(settings[2u + world].x);
    for (uint r = lane; r < acceptedRows[world]; r += AvbdReducedPenaltyWorkers)
    {
        const ConstraintRow row = rows[world * rowCap + r];
        // Finite authored material rows do not consume a directional mass scale.
        if (row.kind != ContactRow && row.kind != ContactFrictionRow &&
            (row.contactDim & AvbdHardRole) == 0u) continue;
        const uint colBase = world * settings[0].w + row.layout.x;
        reducedSolveRowFactors(world, colBase, row.layout.y, workBase);
        float mobility = 0.0;
        for (uint c = 0u; c < row.layout.y; ++c)
        {
            const ConstraintColumn col = columns[colBase + c];
            mobility += col.value * scratch[workBase + col.dof];
        }
        scratch[penaltyBase + r] = mobility > 0.0 ? clamp(1.0 / (h * h * mobility), AvbdPenaltyMin, AvbdPenaltyMax)
                                                  : AvbdPenaltyMin;
    }
}
