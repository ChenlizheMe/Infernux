// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "linear_dispatch.slang"
#include "constraint_data.slang"
#include "contact_avbd_data.slang"

struct RowLaw
{
    // One row of the symmetric projector onto constrained force directions.
    // A sliding disk retains only its in-plane direction perpendicular to slip.
    float self;
    float other;
    uint partner;
    float compliance;
};

struct LanczosVector
{
    float previous;
    float current;
    float previousUpdate;
    float update;
    float solution;
};

struct MinresControl
{
    uint status;
    uint steps;
    float previousBeta;
    float cosine;
    float sine;
    float diagonal;
    float epsilon;
    float residual;
    float seedSquared;
    float stop;
};

[[vk::binding(0, 0)]] StructuredBuffer<uint4> options; // world, DOFs, row capacity, column capacity; worlds, relative tolerance squared
[[vk::binding(1, 0)]] StructuredBuffer<uint> counts;
[[vk::binding(2, 0)]] StructuredBuffer<ConstraintRow> rows;
[[vk::binding(3, 0)]] StructuredBuffer<ConstraintColumn> columns;
[[vk::binding(4, 0)]] StructuredBuffer<ConstraintSolveState> reactions;
[[vk::binding(5, 0)]] StructuredBuffer<uint> massTopology;
[[vk::binding(6, 0)]] StructuredBuffer<float> mass;
[[vk::binding(7, 0)]] StructuredBuffer<uint> transposeOffsets;
[[vk::binding(8, 0)]] StructuredBuffer<TransposedConstraint> transposeEntries;
[[vk::binding(9, 0)]] RWStructuredBuffer<RowLaw> laws;
[[vk::binding(10, 0)]] RWStructuredBuffer<float> scaling;
[[vk::binding(11, 0)]] StructuredBuffer<float> seed;
[[vk::binding(12, 0)]] RWStructuredBuffer<LanczosVector> vectors;
[[vk::binding(13, 0)]] RWStructuredBuffer<MinresControl> control;
[[vk::binding(14, 0)]] RWStructuredBuffer<float> physical;
[[vk::binding(15, 0)]] RWStructuredBuffer<float2> rowWork; // J*x, P*y
[[vk::binding(16, 0)]] RWStructuredBuffer<float> product;
[[vk::binding(17, 0)]] RWStructuredBuffer<float> forceGradient;
[[vk::binding(18, 0)]] RWStructuredBuffer<float> referenceGradient;
[[vk::binding(19, 0)]] RWStructuredBuffer<uint4> diagnostics;

uint acceptedRows()
{
    const uint4 o = options[0];
    const uint n = counts[2u*o.x];
    return n <= o.z && counts[2u*o.x+1u] <= o.w ? n : 0u;
}

[shader("compute")]
[numthreads(64,1,1)]
void freeze_row_law(uint3 thread : SV_DispatchThreadID)
{
    const uint item = linearWorkIndex<64>(thread);
    const uint4 o = options[0];
    if (item >= o.z) return;
    RowLaw law = {0.0, 0.0, item, 0.0};
    if (item < acceptedRows())
    {
        const uint index = o.x*o.z+item;
        const ConstraintRow row = rows[index];
        const ConstraintSolveState state = reactions[index];
        if (state.state == QuadraticConstraint)
        {
            const bool hard = (row.contactDim & AvbdHardRole) != 0u ||
                              row.kind == ContactRow || row.kind == ContactFrictionRow;
            if (hard || row.diagonal > 0.0)
            {
                law.self = 1.0;
                law.compliance = hard ? 0.0 : 1.0/row.diagonal;
            }
        }
        else if (row.kind == ContactFrictionRow && row.layout.w <= 2u && state.bound > 0.0)
        {
            const uint first = index+1u-row.layout.w;
            const float2 slip = float2(reactions[first].slipAcceleration, reactions[first+1u].slipAcceleration);
            // The fixed-bound sliding law is -bound * normalize(slip).
            // At incipient slip its limiting direction is the accepted reaction.
            const float2 force = float2(reactions[first].force, reactions[first+1u].force);
            const float magnitude = length(slip);
            const float2 axis = magnitude > 0.0 ? slip/magnitude : normalize(force);
            const float2 tangent = float2(-axis.y,axis.x);
            law.self = row.layout.w == 1u ? tangent.x*tangent.x : tangent.y*tangent.y;
            law.other = tangent.x*tangent.y;
            law.partner = row.layout.w == 1u ? item+1u : item-1u;
            law.compliance = magnitude/state.bound;
        }
    }
    laws[item] = law;
}

uint massBase()
{
    uint words, stride;
    mass.GetDimensions(words,stride);
    return options[0].x*(words/options[1].x);
}

float massDiagonal(uint dof)
{
    const uint address = options[0].y+2u+2u*massTopology[dof];
    return mass[massBase()+massTopology[address]];
}

[shader("compute")]
[numthreads(64,1,1)]
void scale_equations(uint3 thread : SV_DispatchThreadID)
{
    const uint i = linearWorkIndex<64>(thread);
    const uint4 o = options[0];
    if (i >= o.y+o.z) return;
    float diagonal;
    if (i < o.y)
        diagonal = massDiagonal(i);
    else
    {
        const uint item = i-o.y;
        const RowLaw law = laws[item];
        diagonal = (1.0-law.self) + law.self*law.compliance;
        if (law.self > 0.0)
        {
            const ConstraintRow row = rows[o.x*o.z+item];
            for (uint j=0u; j<row.layout.y; ++j)
            {
                const ConstraintColumn column = columns[o.x*o.w+row.layout.x+j];
                diagonal += law.self*column.value*column.value/massDiagonal(column.dof);
            }
        }
        // A redundant zero constraint may have no nonzero columns.
        if (diagonal == 0.0) diagonal = 1.0;
    }
    scaling[i] = diagonal > 0.0 && isfinite(diagonal) ? rsqrt(diagonal) : 0.0;
}

// Apply [M, J^T P; P J, -(compliance*P + I-P)] without a dense Schur complement.
// P leaves bilateral, active normal and sticking directions intact.
[shader("compute")]
[numthreads(64,1,1)]
void project_rows(uint3 thread : SV_DispatchThreadID)
{
    const uint item = linearWorkIndex<64>(thread);
    const uint4 o = options[0];
    if (item >= acceptedRows()) return;
    const ConstraintRow row = rows[o.x*o.z+item];
    float jx = 0.0;
    for (uint j=0u; j<row.layout.y; ++j)
    {
        const ConstraintColumn column = columns[o.x*o.w+row.layout.x+j];
        jx += column.value*physical[column.dof];
    }
    const RowLaw law = laws[item];
    rowWork[item] = float2(jx, law.self*physical[o.y+item]+law.other*physical[o.y+law.partner]);
}

[shader("compute")]
[numthreads(64,1,1)]
void apply_momentum(uint3 thread : SV_DispatchThreadID)
{
    const uint i = linearWorkIndex<64>(thread);
    const uint4 o = options[0];
    if (i >= o.y) return;
    float sum = 0.0;
    const uint base = massBase();
    for (uint j=massTopology[i]; j<massTopology[i+1u]; ++j)
    {
        const uint p = o.y+1u+2u*j;
        sum += mass[base+massTopology[p+1u]]*physical[massTopology[p]];
    }
    const uint offsets = o.x*(2u*o.y+1u);
    for (uint j=transposeOffsets[offsets+i]; j<transposeOffsets[offsets+i+1u]; ++j)
    {
        const TransposedConstraint col = transposeEntries[o.x*o.w+j];
        sum += col.value*rowWork[col.row].y;
    }
    product[i] = sum;
}

[shader("compute")]
[numthreads(64,1,1)]
void apply_constitutive_law(uint3 thread : SV_DispatchThreadID)
{
    const uint item = linearWorkIndex<64>(thread);
    if (item >= acceptedRows()) return;
    const uint i = options[0].y+item;
    const RowLaw law = laws[item];
    const float2 work = rowWork[item];
    const float pjx = law.self*work.x + law.other*rowWork[law.partner].x;
    product[i] = pjx - (physical[i]-work.y) - law.compliance*work.y;
}

groupshared float4 partials[64];
float4 reduceSum(float4 value, uint lane)
{
    partials[lane] = value;
    GroupMemoryBarrierWithGroupSync();
    for (uint step=32u; step>0u; step/=2u)
    {
        if (lane < step) partials[lane] += partials[lane+step];
        GroupMemoryBarrierWithGroupSync();
    }
    const float4 result = partials[0];
    GroupMemoryBarrierWithGroupSync();
    return result;
}

[shader("compute")]
[numthreads(64,1,1)]
void initialize_minres(uint lane : SV_GroupIndex)
{
    const uint dofs = options[0].y;
    const uint n = dofs+acceptedRows();
    float2 norms = 0.0;
    float minScale = 3.402823e38;
    for (uint i=lane; i<n; i+=64u)
    {
        const float b = i < dofs ? seed[i] : 0.0;
        const float scale = scaling[i];
        norms += float2(b*b,b*scale*b*scale);
        minScale = min(minScale,scale);
    }
    norms = reduceSum(float4(norms,0.0,0.0),lane).xy;
    partials[lane].x = minScale;
    GroupMemoryBarrierWithGroupSync();
    for (uint step=32u; step>0u; step/=2u)
    {
        if (lane < step) partials[lane].x = min(partials[lane].x,partials[lane+step].x);
        GroupMemoryBarrierWithGroupSync();
    }
    minScale = partials[0].x;
    const float beta = sqrt(norms.y);
    const bool valid = minScale > 0.0 && isfinite(beta) && isfinite(norms.x);
    for (uint i=lane; i<n; i+=64u)
    {
        const float v = i < dofs && beta > 0.0 ? scaling[i]*seed[i]/beta : 0.0;
        const LanczosVector s = {0.0,v,0.0,0.0,0.0};
        vectors[i] = s;
        physical[i] = scaling[i]*v;
    }
    if (lane == 0u)
    {
        const float stop = 0.5*sqrt(asfloat(options[1].y)*norms.x)*minScale;
        const MinresControl c = {!valid ? 3u : beta == 0.0 ? 1u : 0u,0u,0.0,-1.0,0.0,0.0,0.0,beta,norms.x,stop};
        control[0] = c;
    }
}

// Symmetrically scaled MINRES also admits dependent active constraints. Only
// the projected multiplier and generalized-force adjoint enter the outputs.
[shader("compute")]
[numthreads(64,1,1)]
void advance_minres(uint lane : SV_GroupIndex)
{
    MinresControl c = control[0];
    const uint n = options[0].y+acceptedRows();
    float alpha = 0.0;
    if (c.status == 0u)
        for (uint i=lane; i<n; i+=64u)
        {
            const LanczosVector v = vectors[i];
            alpha += v.current*(scaling[i]*product[i]-c.previousBeta*v.previous);
        }
    alpha = reduceSum(float4(alpha,0.0,0.0,0.0),lane).x;
    float betaSquared = 0.0;
    if (c.status == 0u)
        for (uint i=lane; i<n; i+=64u)
        {
            const LanczosVector v = vectors[i];
            const float next = scaling[i]*product[i] - c.previousBeta*v.previous - alpha*v.current;
            betaSquared += next*next;
        }
    const float beta = sqrt(reduceSum(float4(betaSquared,0.0,0.0,0.0),lane).x);
    if (c.status != 0u) return;
    const float delta = c.cosine*c.diagonal+c.sine*alpha;
    const float pivot = c.sine*c.diagonal-c.cosine*alpha;
    const float gamma = length(float2(pivot,beta));
    if (gamma > 0.0 && isfinite(gamma))
    {
        const float cosine = pivot/gamma, sine = beta/gamma;
        const float step = cosine*c.residual;
        for (uint i=lane; i<n; i+=64u)
        {
            LanczosVector v = vectors[i];
            const float next = scaling[i]*product[i] - c.previousBeta*v.previous - alpha*v.current;
            v.previous = v.current;
            v.current = beta > 0.0 ? next/beta : 0.0;
            const float update = (v.previous-c.epsilon*v.previousUpdate-delta*v.update)/gamma;
            v.previousUpdate = v.update;
            v.update = update;
            v.solution += step*update;
            vectors[i] = v;
            physical[i] = scaling[i]*v.current;
        }
        c.epsilon = c.sine*beta;
        c.diagonal = -c.cosine*beta;
        c.cosine = cosine;
        c.sine = sine;
        c.previousBeta = beta;
        c.residual *= sine;
        c.steps++;
        if (abs(c.residual) <= c.stop) c.status = 1u;
    }
    else c.status = 3u;
    if (lane == 0u) control[0] = c;
}

[shader("compute")]
[numthreads(64,1,1)]
void unpack_solution(uint3 thread : SV_DispatchThreadID)
{
    const uint i = linearWorkIndex<64>(thread);
    if (i >= options[0].y+acceptedRows()) return;
    physical[i] = scaling[i]*vectors[i].solution;
    if (i < options[0].y) forceGradient[i] = physical[i];
}

[shader("compute")]
[numthreads(64,1,1)]
void write_reference_gradient(uint3 thread : SV_DispatchThreadID)
{
    const uint item = linearWorkIndex<64>(thread);
    if (item < options[0].z)
        referenceGradient[item] = item < acceptedRows() ? rowWork[item].y : 0.0;
}

[shader("compute")]
[numthreads(64,1,1)]
void verify_residual(uint lane : SV_GroupIndex)
{
    const uint dofs = options[0].y;
    const uint n = dofs+acceptedRows();
    float norm = 0.0;
    for (uint i=lane; i<n; i+=64u)
    {
        const float error = (i<dofs ? seed[i] : 0.0)-product[i];
        norm += error*error;
    }
    norm = reduceSum(float4(norm,0.0,0.0,0.0),lane).x;
    if (lane == 0u)
    {
        const MinresControl c = control[0];
        const uint status = !isfinite(norm) ? 3u :
            norm <= asfloat(options[1].y)*c.seedSquared ? 1u : c.status == 3u ? 3u : 2u;
        diagnostics[0] = uint4(status,c.steps,asuint(norm),asuint(c.seedSquared));
    }
}
