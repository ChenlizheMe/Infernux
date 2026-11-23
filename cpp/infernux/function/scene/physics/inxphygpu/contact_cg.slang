// SPDX-FileCopyrightText: 2025 The Newton Developers
// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
// Slang adaptation of MuJoCo Warp _src/solver.py preconditioned CG.

#include "contact_solve_common.slang"
#include "constraint_transpose.slang"
#include "convex_status.slang"
#include "small_mass.slang"

[[vk::binding(18, 0)]] RWStructuredBuffer<float> smallMassFactors;
[[vk::binding(25, 0)]] StructuredBuffer<uint> candidateCount;
[[vk::binding(26, 0)]] StructuredBuffer<uint> contactCounts;
[[vk::binding(27, 0)]] RWStructuredBuffer<uint> contactStepStatus;
struct ContactDispatchGrid
{
    uint groupsX;
    uint groupsY;
    uint groupsZ;
    Atomic<uint> remainingWorlds; // The first grid uses its padding as the batch counter.
};

static const uint ContactGridCount = 7;
[[vk::binding(28, 0)]] RWStructuredBuffer<ContactDispatchGrid> contactSolveDispatches;
[[vk::binding(29, 0)]] RWStructuredBuffer<uint4> contactDirectionDispatch;
[[vk::binding(30, 0)]] StructuredBuffer<uint> narrowphaseStatus;
[[vk::binding(32, 0)]] RWStructuredBuffer<uint> contactSolveWorlds;

groupshared uint2 activeWorldStats[2][CgWidth]; // Prefix maximum rows and number of worlds still solving.
groupshared uint transposePrefix[2][CgWidth];
// The scene planner uses the same bound when it selects workgroup-local iteration.
static const uint LocalCgDofLimit = 512;
groupshared float localGradient[LocalCgDofLimit];
groupshared float localPreconditioned[LocalCgDofLimit];
groupshared Atomic<uint> localTransposeCursor[LocalCgDofLimit];
groupshared uint localTransposeOffsets[LocalCgDofLimit + 1];
groupshared uint localActiveDofs[CgWidth]; // One bit per DOF originally assigned to this lane.

struct CgDofCursor
{
    uint index;
    uint remaining;
};

uint firstActiveDof(uint lane, uint mask)
{
    return lane + uint(firstbitlow(mask)) * CgWidth;
}

CgDofCursor firstCgDof(uint lane)
{
    return {lane, 0u};
}

CgDofCursor firstCompactCgDof(uint lane, uint mask)
{
    // The bit after the last possible DOF terminates traversal beyond the model.
    mask |= 1u << (LocalCgDofLimit / CgWidth);
    return {firstActiveDof(lane, mask), mask};
}

void advanceCgDof<let Compact : bool>(uint lane, inout CgDofCursor cursor)
{
    if (Compact)
    {
        cursor.remaining &= cursor.remaining - 1u;
        cursor.index = firstActiveDof(lane, cursor.remaining);
    }
    else
        cursor.index += CgWidth;
}

bool localDofIsActive(uint index)
{
    return (localActiveDofs[index % CgWidth] & (1u << (index / CgWidth))) != 0u;
}

void setContactGrid(uint index, uint x, uint worlds, uint remaining)
{
    contactSolveDispatches[index].groupsX = x;
    contactSolveDispatches[index].groupsY = worlds;
    contactSolveDispatches[index].groupsZ = 1u;
    contactSolveDispatches[index].remainingWorlds.store(remaining);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void prepare_contact_solve_dispatches(uint lane : SV_GroupIndex)
{
    uint worldCount, stride;
    worlds.GetDimensions(worldCount, stride);
    // Contiguous spans keep the resulting work list in original world order.
    const uint span = (worldCount + CgWidth - 1) / CgWidth;
    const uint first = lane * span;
    const uint end = min(first + span, worldCount);
    uint2 active = uint2(0u);
    for (uint world = first; world < end; ++world)
    {
        const uint4 progress = worlds[world].progress;
        if (progress.y == Running)
            active = uint2(max(active.x, progress.z), active.y + 1u);
    }
    activeWorldStats[0][lane] = active;
    GroupMemoryBarrierWithGroupSync();
    uint read = 0u;
    for (uint offset = 1u; offset < CgWidth; offset <<= 1)
    {
        const uint2 current = activeWorldStats[read][lane];
        const uint2 earlier = lane < offset ? uint2(0u) : activeWorldStats[read][lane - offset];
        activeWorldStats[1u - read][lane] = uint2(max(current.x, earlier.x), current.y + earlier.y);
        GroupMemoryBarrierWithGroupSync();
        read = 1u - read;
    }
    uint index = activeWorldStats[read][lane].y - active.y;
    for (uint world = first; world < end; ++world)
        if (worlds[world].progress.y == Running)
            contactSolveWorlds[index++] = world;
    if (lane == 0)
    {
        const uint2 totals = activeWorldStats[read][CgWidth - 1];
        const uint rows = (totals.x + CgWidth - 1) / CgWidth;
        const uint dofs = (settings[1].y + CgWidth - 1) / CgWidth;
        const uint batch = totals.y;
        const uint3 massGroups = cgOptions[2].xyz;
        setContactGrid(0, 1, batch, totals.y);
        setContactGrid(1, dofs, batch, 0);
        setContactGrid(2, rows, batch, 0);
        setContactGrid(3, max(rows, dofs), batch, 0);
        setContactGrid(4, massGroups.x, batch, 0);
        setContactGrid(5, massGroups.y, batch, 0);
        setContactGrid(6, massGroups.z, batch, 0);
        contactDirectionDispatch[0] = uint4(1, batch, 1, 0);
    }
}

void finishContactStep<let RetainFailure : bool>(uint world)
{
    if (RetainFailure && contactStepStatus[world] != 0u)
        return;
    const uint progress = worlds[world].progress.y;
    const uint candidates = candidateCount[world] > cgOptions[1].x ? 1u : 0u;
    const uint contactsOverflow = contactCounts[world] > settings[0].y ? 2u : 0u;
    const uint constraintsOverflow = progress == CapacityExceeded ? 4u : 0u;
    const uint invalid = progress == InvalidFactor || progress == Running ? 8u : 0u;
    const uint workspaceOverflow = (narrowphaseStatus[world] & ConvexCapacityFlags) != 0 ? 16u : 0u;
    // A bounded solve may integrate its best accepted iterate. Capacity failure cannot.
    contactStepStatus[world] = candidates | contactsOverflow | constraintsOverflow | invalid | workspaceOverflow;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void finish_contact_step(uint3 id : SV_DispatchThreadID)
{
    finishContactStep<false>(id.y);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void finish_scene_contact_step(uint3 id : SV_DispatchThreadID)
{
    finishContactStep<true>(id.y);
}

CgWorld beginContactCg<let TraceInactive : bool>(uint world, uint lane)
{
    const uint nv = settings[1].y;
    const uint4 limit = settings[0];
    const uint rowCount = rowCounts[2 * world].load();
    const uint nonzeros = rowCounts[2 * world + 1].load();
    uint status = rowCount > limit.z || nonzeros > limit.w ? CapacityExceeded : Running;
    if (status == Running && (rowCount == 0 || nv == 0))
        status = Converged;
    if (!TraceInactive && broadcastCg(status, lane) != Running)
        return {uint4(0, status, rowCount, 0), float4(0.0), float2(0.0)};
    const uint massBase = world * cgOptions[0].z;
    float trace = 0.0;
    for (uint i = lane; i < nv; i += CgWidth)
        trace += massMatrix[massBase + massTopology[nv + 2 + 2 * massTopology[i]]];
    trace = reduceCg(float4(trace, 0, 0, 0), lane).x;
    return {uint4(0, status, rowCount, 0), float4(0, 0, 0, 1.0 / max(CgMinValue, trace)), float2(0.0)};
}

[shader("compute")]
[numthreads(64, 1, 1)]
void begin_contact_cg(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint world = solverDispatchId(group).y;
    const CgWorld value = beginContactCg<false>(world, lane);
    if (lane == 0)
        worlds[world] = value;
}

float multiplyMass<let Ray : bool>(uint world, uint dof)
{
    const uint nv = settings[1].y;
    const uint dofBase = world * nv;
    const uint massBase = world * cgOptions[0].z;
    float sum = 0.0;
    for (uint i = massTopology[dof]; i < massTopology[dof + 1]; ++i)
    {
        const uint index = nv + 1 + 2 * i;
        const uint column = dofBase + massTopology[index];
        const float value = Ray ? directionHistory[column].z : acceleration[column];
        sum += massMatrix[massBase + massTopology[index + 1]] * value;
    }
    return sum;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cg_initial_mass_product(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    const uint nv = settings[1].y;
    if (id.x < nv && worlds[id.y].progress.y == Running)
    {
        const uint i = id.y * nv + id.x;
        massProducts[i] = float2(multiplyMass<false>(id.y, id.x), 0.0);
    }
}

uint reserveTransposeEntry<let Local : bool>(uint cursorBase, uint dof)
{
    if (Local)
        return localTransposeCursor[dof].add(1u);
    return transposeAddress[cursorBase + dof].add(1u);
}

void distributeTransposeEntries<let Scatter : bool, let Local : bool>(uint world, uint rowIndex, uint nv)
{
    const uint4 limits = settings[0];
    const uint cursorBase = transposeCursorBase(world, nv);
    const uint entryBase = world * limits.w;
    const ConstraintRow row = rows[world * limits.z + rowIndex];
    const uint columnBase = entryBase + row.layout.x;
    for (uint i = 0; i < row.layout.y; ++i)
    {
        const ConstraintColumn column = columns[columnBase + i];
        if (column.value != 0.0)
        {
            const uint index = reserveTransposeEntry<Local>(cursorBase, column.dof);
            if (Scatter)
                transposeEntries[entryBase + index] = {rowIndex, column.value};
        }
    }
}

void distributeCgTranspose<let Scatter : bool>(uint3 id)
{
    id = solverDispatchId(id);
    const uint4 progress = worlds[id.y].progress;
    if (progress.y == Running && id.x < progress.z)
        distributeTransposeEntries<Scatter, false>(id.y, id.x, settings[1].y);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void count_cg_transpose(uint3 id : SV_DispatchThreadID)
{
    distributeCgTranspose<false>(id);
}

uint transposeCount<let Local : bool>(uint cursorBase, uint dof)
{
    if (Local)
        return localTransposeCursor[dof].load();
    return transposeAddress[cursorBase + dof].load();
}

void prefixTranspose<let Local : bool>(uint world, uint nv, uint lane)
{
    const uint offsetBase = transposeOffsetBase(world, nv);
    const uint cursorBase = transposeCursorBase(world, nv);
    uint total = 0;
    for (uint first = 0; first < nv; first += CgWidth)
    {
        const uint dof = first + lane;
        const uint count = dof < nv ? transposeCount<Local>(cursorBase, dof) : 0u;
        transposePrefix[0][lane] = count;
        GroupMemoryBarrierWithGroupSync();
        uint read = 0;
        for (uint stride = 1; stride < CgWidth; stride *= 2)
        {
            const uint earlier = lane < stride ? 0u : transposePrefix[read][lane - stride];
            transposePrefix[1 - read][lane] = transposePrefix[read][lane] + earlier;
            GroupMemoryBarrierWithGroupSync();
            read = 1 - read;
        }
        const uint start = total + transposePrefix[read][lane] - count;
        total += transposePrefix[read][CgWidth - 1];
        GroupMemoryBarrierWithGroupSync();
        if (dof < nv)
        {
            if (Local)
            {
                localTransposeOffsets[dof] = start;
                localTransposeCursor[dof].store(start);
            }
            else
            {
                transposeAddress[offsetBase + dof].store(start);
                transposeAddress[cursorBase + dof].store(start);
            }
        }
    }
    if (lane == 0)
    {
        if (Local)
            localTransposeOffsets[nv] = total;
        else
            transposeAddress[offsetBase + nv].store(total);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void prefix_cg_transpose(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint world = solverDispatchId(group).y;
    if (broadcastCg(worlds[world].progress.y, lane) == Running)
        prefixTranspose<false>(world, settings[1].y, lane);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void scatter_cg_transpose(uint3 id : SV_DispatchThreadID)
{
    distributeCgTranspose<true>(id);
}

bool precedesTransposeEntry(TransposedConstraint a, TransposedConstraint b)
{
    return a.row < b.row || (a.row == b.row && asuint(a.value) < asuint(b.value));
}

void sortTransposeEntries(uint start, uint end)
{
    const uint count = end - start;
    uint gap = 1;
    while (gap < count / 3)
        gap = 3 * gap + 1;
    for (; gap != 0; gap /= 3)
    {
        for (uint i = start + gap; i < end; ++i)
        {
            const TransposedConstraint value = transposeEntries[i];
            uint at = i;
            while (at - start >= gap)
            {
                const TransposedConstraint earlier = transposeEntries[at - gap];
                if (!precedesTransposeEntry(value, earlier))
                    break;
                transposeEntries[at] = earlier;
                at -= gap;
            }
            transposeEntries[at] = value;
        }
    }
}

uint transposeStart<let Local : bool>(uint world, uint dof, uint nv)
{
    if (Local)
        return localTransposeOffsets[dof];
    return transposeAddress[transposeOffsetBase(world, nv) + dof].load();
}

float projectGradient<let Local : bool>(uint world, uint dof, uint nv, bool first)
{
    const uint4 limits = settings[0];
    const uint entryBase = world * limits.w;
    const uint start = entryBase + transposeStart<Local>(world, dof, nv);
    const uint end = entryBase + transposeStart<Local>(world, dof + 1, nv);
    // Canonicalize the integer scatter once per substep. Each lane owns its entire column.
    if (first)
        sortTransposeEntries(start, end);

    const uint rowBase = world * limits.z;
    precise float force = 0.0;
    for (uint i = start; i < end; ++i)
    {
        const TransposedConstraint entry = transposeEntries[i];
        force += entry.value * constraintState[rowBase + entry.row].force;
    }
    const uint index = world * nv + dof;
    return massProducts[index].x - smoothForce[index] - force;
}

void projectCgGradient<let First : bool>(uint3 id)
{
    id = solverDispatchId(id);
    const uint nv = settings[1].y;
    if (id.x >= nv)
        return;
    const uint index = id.y * nv + id.x;
    float result = 0.0;
    if (worlds[id.y].progress.y == Running)
        result = projectGradient<false>(id.y, id.x, nv, First);
    gradient[index] = result;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cg_project_first_gradient(uint3 id : SV_DispatchThreadID)
{
    projectCgGradient<true>(id);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cg_project_gradient(uint3 id : SV_DispatchThreadID)
{
    projectCgGradient<false>(id);
}

float2 getCgGradient<let Local : bool>(uint base, uint dof)
{
    if (Local)
        return float2(localGradient[dof], localPreconditioned[dof]);
    return float2(gradient[base + dof], preconditionedGradient[base + dof]);
}

bool selectCgDirection<let Local : bool, let Compact : bool>(uint world, uint lane, CgDofCursor first,
                                                            inout CgWorld state)
{
    const uint nv = settings[1].y;
    const uint base = world * nv;
    float4 partial = float4(0.0);
    for (CgDofCursor dof = first; dof.index < nv; advanceCgDof<Compact>(lane, dof))
    {
        const uint i = dof.index;
        const float2 value = getCgGradient<Local>(base, i);
        const float grad = value.x;
        const float scaled = value.y;
        const float2 prev = directionHistory[base + i].xy;
        partial += float4(grad * (scaled - prev.y), prev.x * prev.y, grad * grad, grad * scaled);
    }
    const float4 sums = reduceCg(partial, lane);
    const float scale = state.search.w;
    const float tolerance = asfloat(settings[2 + world].z);
    const bool initial = state.progress.x == 0;
    const bool done = initial ? max(0.0, 0.5 * scale * sums.w) < tolerance :
                      state.search.x == 0.0 || scale * sqrt(sums.z) < tolerance ||
                      (state.search.y > 0.0 && scale * state.search.y < tolerance);
    const bool exhausted = state.progress.x >= cgOptions[0].x;
    if (broadcastCg(done || exhausted ? 1u : 0u, lane) != 0u)
    {
        state.progress.y = done ? Converged : IterationLimit;
        return false;
    }

    const float beta = initial ? 0.0 : max(0.0, sums.x / max(CgMinValue, sums.y));
    float directionNorm = 0.0;
    for (CgDofCursor dof = first; dof.index < nv; advanceCgDof<Compact>(lane, dof))
    {
        const uint i = dof.index;
        const uint index = base + i;
        const float2 value = getCgGradient<Local>(base, i);
        const float direction = initial ? -value.y : -value.y + beta * directionHistory[index].z;
        directionHistory[index] = float4(value, direction, 0.0);
        directionNorm += direction * direction;
    }
    state.search.z = reduceCg(float4(directionNorm, 0, 0, 0), lane).x;
    return true;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cg_search_direction(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint world = solverDispatchId(group).y;
    CgWorld state = worlds[world];
    if (broadcastCg(state.progress.y, lane) != Running)
        return;
    const bool keepSolving = selectCgDirection<false, false>(world, lane, firstCgDof(lane), state);
    if (lane == 0)
    {
        worlds[world] = state;
        // The final Running world disables the remaining grids for this substep.
        if (!keepSolving && contactSolveDispatches[0].remainingWorlds.add(0xffffffffu) == 1u)
            for (uint grid = 0; grid < ContactGridCount; ++grid)
                contactSolveDispatches[grid].groupsY = 0u;
    }
}

void writeConstraintRay(uint world, uint index, ConstraintRow row)
{
    const uint base = world * settings[0].w + row.layout.x;
    const uint dofBase = world * settings[1].y;
    float value = 0.0;
    for (uint i = 0; i < row.layout.y; ++i)
    {
        const ConstraintColumn column = columns[base + i];
        value += column.value * directionHistory[dofBase + column.dof].z;
    }
    constraintState[index].ray = value;
}

float2 computeMassRay<let Compact : bool>(uint world, uint lane, CgDofCursor first)
{
    const uint nv = settings[1].y;
    float2 gauss = float2(0.0);
    for (CgDofCursor dof = first; dof.index < nv; advanceCgDof<Compact>(lane, dof))
    {
        const uint i = dof.index;
        const uint index = world * nv + i;
        const float ma = massProducts[index].x;
        const float mv = multiplyMass<true>(world, i);
        massProducts[index] = float2(ma, mv);
        gauss += directionHistory[index].z * float2(ma - smoothForce[index], mv);
    }
    return reduceCg(float4(gauss, 0, 0), lane).xy;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cg_ray_mass_and_gauss(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    group = solverDispatchId(group);
    const uint world = group.y;
    CgWorld state = worlds[world];
    if (broadcastCg(state.progress.y, lane) != Running)
        return;
    const float2 gauss = computeMassRay<false>(world, lane, firstCgDof(lane));
    if (lane == 0)
    {
        state.gauss = gauss;
        worlds[world] = state;
    }
}

static const uint ConeSatisfied = 0;
static const uint ConeQuadratic = 1;
static const uint ConeMiddle = 2;

uint coneRegion(float normal, float tangent, float mu)
{
    if (normal >= mu * tangent)
        return ConeSatisfied;
    return mu * normal + tangent <= 0.0 || tangent == 0.0 ? ConeQuadratic : ConeMiddle;
}

float frictionRayCostChange(float start, float delta, float friction, float radius, float diagonal)
{
    const float end = start + delta;
    const bool previousQuadratic = -radius < start && start < radius;
    const bool nextQuadratic = -radius < end && end < radius;
    if (previousQuadratic && nextQuadratic)
        return 0.5 * diagonal * delta * (start + end);
    if (start <= -radius && end <= -radius)
        return -friction * delta;
    if (start >= radius && end >= radius)
        return friction * delta;
    if (previousQuadratic)
    {
        const float side = end >= radius ? 1.0 : -1.0;
        const float gap = radius - side * start;
        return side * friction * delta - 0.5 * diagonal * gap * gap;
    }
    if (nextQuadratic)
    {
        const float magnitude = abs(end);
        const float gap = radius - magnitude;
        if (start * end >= 0.0)
            return (start >= radius ? friction : -friction) * delta + 0.5 * diagonal * gap * gap;
        return -(friction * (abs(start) - radius) + 0.5 * diagonal * gap * (radius + magnitude));
    }
    return (end >= radius ? friction : -friction) * (end + start);
}

float4 cgRowRay(uint index, uint contactBase, bool elliptic, float inverseFrictionRatio, float alpha)
{
    const ConstraintRow row = rows[index];
    const uint kind = row.kind;
    if (kind == EqualityRow)
        return float4(0.0);
    const float start = constraintState[index].residual;
    const float direction = constraintState[index].ray;
    const float diagonal = row.diagonal;
    const float delta = alpha * direction;
    const float end = start + delta;
    if (isFrictionConstraint(kind))
    {
        const float friction = row.frictionLoss;
        const float radius = friction / diagonal;
        const ConstraintEvaluation before = evaluateFriction(start, diagonal, friction);
        const ConstraintEvaluation after = evaluateFriction(end, diagonal, friction);
        return float4(frictionRayCostChange(start, delta, friction, radius, diagonal), -after.force * direction,
                      after.state == QuadraticConstraint ? diagonal * direction * direction : 0.0, before.cost);
    }
    if (elliptic && kind == ContactRow)
    {
        const Contact contact = contacts[contactBase + row.layout.z];
        if (contact.geometry.z > 1)
        {
            if (row.layout.w != 0)
                return float4(0.0);
            const float mu = contact.friction.x * inverseFrictionRatio;
            float3 quadratic = diagonal * float3(0.5 * start * start, start * direction, direction * direction);
            float3 tangent = float3(0.0);
            float2 tangentStart = float2(0.0);
            for (uint j = 1; j < contact.geometry.z; ++j)
            {
                const float u = constraintState[index + j].residual;
                const float v = constraintState[index + j].ray;
                const float t = u + alpha * v;
                const float d = rows[index + j].diagonal;
                const float muj = contactFriction(contact, j - 1);
                quadratic += d * float3(0.5 * u * u, u * v, v * v);
                const float tv = muj * t;
                const float vv = muj * v;
                const float uu = muj * u;
                tangent += float3(tv * tv, tv * vv, vv * vv);
                tangentStart += float2(uu * uu, uu * vv);
            }
            const float dm = diagonal / max(CgMinValue, mu * mu * (1.0 + mu * mu));
            const float n0 = mu * start;
            const float n = mu * end;
            const float t0 = sqrt(tangentStart.x);
            const float t = sqrt(tangent.x);
            const uint previous = coneRegion(n0, t0, mu);
            const uint next = coneRegion(n, t, mu);
            const float previousGap = n0 - mu * t0;
            const float oldCost = previous == ConeQuadratic ? quadratic.x :
                                  previous == ConeMiddle ? 0.5 * dm * previousGap * previousGap : 0.0;
            const float quadraticDelta = alpha * (quadratic.y + 0.5 * alpha * quadratic.z);
            if (next == ConeSatisfied)
                return float4(-oldCost, 0.0, 0.0, oldCost);
            if (next == ConeQuadratic)
            {
                float change = quadraticDelta;
                if (previous == ConeMiddle)
                {
                    const float boundary = mu * n0 + t0;
                    change += 0.5 * dm * boundary * boundary;
                }
                else if (previous == ConeSatisfied)
                    change = 0.5 * dm * (1.0 + mu * mu) * (n * n + tangent.x);
                return float4(change, quadratic.y + alpha * quadratic.z, quadratic.z, oldCost);
            }

            const float tSlope = tangent.y / t;
            const float tCurvature = max(0.0, tangent.z - tSlope * tSlope) / t;
            const float gap = n - mu * t;
            const float gapSlope = mu * (direction - tSlope);
            float change = 0.5 * dm * gap * gap;
            if (previous == ConeMiddle)
            {
                const float tDelta = alpha * (2.0 * tangentStart.y + alpha * tangent.z) / (t + t0);
                const float gapDelta = mu * (delta - tDelta);
                change = 0.5 * dm * gapDelta * (2.0 * previousGap + gapDelta);
            }
            else if (previous == ConeQuadratic)
            {
                const float boundary = mu * n + t;
                change = quadraticDelta - 0.5 * dm * boundary * boundary;
            }
            return float4(change, dm * gap * gapSlope,
                          dm * (gapSlope * gapSlope - gap * mu * tCurvature), oldCost);
        }
    }

    const float before = min(start, 0.0);
    const float after = min(end, 0.0);
    const float displacement = start < 0.0 && end < 0.0 ? delta : after - before;
    return diagonal * float4(0.5 * displacement * (after + before), after * direction,
                             end < 0.0 ? direction * direction : 0.0, 0.5 * before * before);
}

float2 equalityRayTerms(uint world, uint rowCount, uint lane)
{
    const uint base = world * settings[0].z;
    float2 sum = float2(0.0);
    for (uint i = lane; i < rowCount; i += CgWidth)
    {
        const uint index = base + i;
        const ConstraintRow row = rows[index];
        if (row.kind == EqualityRow)
        {
            const float direction = constraintState[index].ray;
            sum += (row.diagonal * direction) * float2(constraintState[index].residual, direction);
        }
    }
    return reduceCg(float4(sum, 0.0, 0.0), lane).xy;
}

float4 evaluateCgRay(CgWorld state, uint world, uint lane, float alpha)
{
    const uint4 limit = settings[0];
    const bool elliptic = (settings[1].w & EllipticCone) != 0;
    const float ratio = asfloat(settings[2 + world].y);
    float4 sum = float4(0.0);
    for (uint row = lane; row < state.progress.z; row += CgWidth)
        sum += cgRowRay(world * limit.z + row, world * limit.y, elliptic, ratio, alpha);
    sum = reduceCg(sum, lane);
    sum.xyz += float3(alpha * (state.gauss.x + 0.5 * alpha * state.gauss.y),
                      state.gauss.x + alpha * state.gauss.y, state.gauss.y);
    return sum;
}

struct RayPoint
{
    float alpha;
    float3 value; // change in cost, derivative, curvature
};

bool tightenRay(inout RayPoint bound, RayPoint candidate)
{
    const float here = bound.value.y;
    const float next = candidate.value.y;
    const bool closer = (here < next && next < 0.0) || (here > next && next > 0.0);
    if (closer)
        bound = candidate;
    return closer;
}

bool acceptRay(inout RayPoint best, RayPoint candidate, float tolerance)
{
    const bool acceptable = abs(candidate.value.y) < tolerance && candidate.value.x < 0.0;
    if (acceptable && candidate.value.x < best.value.x)
        best = candidate;
    return acceptable;
}

float newtonAlpha(RayPoint point)
{
    return point.alpha - point.value.y / max(CgMinValue, point.value.z);
}

void syncConstraintRayStorage()
{
    __target_switch
    {
    case wgsl: __intrinsic_asm "storageBarrier()";
    default: DeviceMemoryBarrierWithGroupSync();
    }
}

void searchContactRay(uint world, uint lane, inout CgWorld state)
{
    // A workgroup owns the world's line search. Its lanes share the projected
    // rows, including the tangent rows read together for an elliptic cone.
    const uint base = world * settings[0].z;
    for (uint i = lane; i < state.progress.z; i += CgWidth)
        writeConstraintRay(world, base + i, rows[base + i]);
    syncConstraintRayStorage();
    // Equality is quadratic at every alpha, so its ray coefficients can be evaluated once.
    CgWorld ray = state;
    ray.gauss += equalityRayTerms(world, state.progress.z, lane);
    const float4 initial = evaluateCgRay(ray, world, lane, 0.0);
    const float noise = AlphaNoise * (sqrt(2.0 * max(0.0, initial.w) * max(0.0, initial.z - ray.gauss.y)) +
                                     abs(ray.gauss.x));
    const float2 tolerances = asfloat(settings[2 + world].zw);
    const float tolerance = max(noise, tolerances.x * tolerances.y * sqrt(state.search.z) / state.search.w);
    RayPoint best = {0.0, float3(0.0)};
    bool finished = abs(initial.y) <= noise;
    if (broadcastCg(finished ? 1u : 0u, lane) == 0u)
    {
        const RayPoint origin = {0.0, initial.xyz};
        const float alpha = newtonAlpha(origin);
        const RayPoint trial = {alpha, evaluateCgRay(ray, world, lane, alpha).xyz};
        finished = acceptRay(best, trial, tolerance);
        if (trial.value.x < best.value.x)
            best = trial;
        RayPoint lo = trial.value.y < origin.value.y ? trial : origin;
        RayPoint hi = trial.value.y < origin.value.y ? origin : trial;
        const uint iterationLimit = broadcastCg(cgOptions[0].y, lane);
        for (uint i = 0; i < iterationLimit; ++i)
        {
            if (broadcastCg(finished ? 1u : 0u, lane) != 0u)
                break;
            const float left = newtonAlpha(lo);
            const float right = newtonAlpha(hi);
            const float mid = 0.5 * (lo.alpha + hi.alpha);
            const RayPoint leftPoint = {left, evaluateCgRay(ray, world, lane, left).xyz};
            const RayPoint rightPoint = {right, evaluateCgRay(ray, world, lane, right).xyz};
            const RayPoint midPoint = {mid, evaluateCgRay(ray, world, lane, mid).xyz};
            RayPoint accepted = {0.0, float3(0.0)};
            const bool acceptLeft = acceptRay(accepted, leftPoint, tolerance);
            const bool acceptRight = acceptRay(accepted, rightPoint, tolerance);
            const bool acceptMid = acceptRay(accepted, midPoint, tolerance);
            if (acceptLeft || acceptRight || acceptMid)
            {
                best = accepted;
                finished = true;
            }
            else
            {
                const bool loLeft = tightenRay(lo, leftPoint);
                const bool loMid = tightenRay(lo, midPoint);
                const bool loRight = tightenRay(lo, rightPoint);
                const bool overshoot = hi.value.y < 0.0 && rightPoint.value.y > 0.0;
                const bool hiRight = tightenRay(hi, rightPoint);
                if (overshoot)
                    hi = rightPoint;
                const bool hiMid = tightenRay(hi, midPoint);
                const bool hiLeft = tightenRay(hi, leftPoint);
                finished = !(loLeft || loMid || loRight || overshoot || hiRight || hiMid || hiLeft);
                if (lo.value.x < best.value.x)
                    best = lo;
                if (hi.value.x < best.value.x)
                    best = hi;
            }
        }
    }
    state.progress.x += 1;
    if (!finished)
        state.progress.w |= LineSearchLimit;
    state.search.xy = float2(best.alpha, -best.value.x);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cg_line_search(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    group = solverDispatchId(group);
    CgWorld state = worlds[group.y];
    if (broadcastCg(state.progress.y, lane) != Running)
        return;
    searchContactRay(group.y, lane, state);
    if (lane == 0)
        worlds[group.y] = state;
}

static const ConstraintEvaluation SatisfiedRow = {0.0, 0.0, SatisfiedConstraint};

ConstraintEvaluation evaluateScalarRow(ConstraintRow row, float residual)
{
    if (row.kind == EqualityRow)
        return evaluateQuadratic(residual, row.diagonal);
    if (isFrictionConstraint(row.kind))
        return evaluateFriction(residual, row.diagonal, row.frictionLoss);
    return residual >= 0.0 ? SatisfiedRow : evaluateQuadratic(residual, row.diagonal);
}

float rowResidual<let Initial : bool>(uint world, uint index, ConstraintRow row, float alpha)
{
    if (!Initial)
    {
        const ConstraintSolveState old = constraintState[index];
        return old.residual + alpha * old.ray;
    }
    const uint base = world * settings[0].w + row.layout.x;
    const uint dofBase = world * settings[1].y;
    float residual = -row.state.w;
    for (uint col = 0; col < row.layout.y; ++col)
    {
        const ConstraintColumn entry = columns[base + col];
        residual += entry.value * acceleration[dofBase + entry.dof];
    }
    return residual;
}

void writeEvaluatedRow<let Initial : bool>(uint index, float residual, ConstraintEvaluation value)
{
    const float ray = Initial ? 0.0 : constraintState[index].ray;
    constraintState[index] = {residual, ray, value.force, value.state};
}

void updateConstraintRows<let Initial : bool>(uint world, uint index, float alpha)
{
    const ConstraintRow row = rows[index];
    if (row.kind != ContactRow || (settings[1].w & EllipticCone) == 0)
    {
        const float residual = rowResidual<Initial>(world, index, row, alpha);
        writeEvaluatedRow<Initial>(index, residual, evaluateScalarRow(row, residual));
        return;
    }
    // One invocation owns all components of an elliptic cone. This avoids
    // reading a neighbour's residual while it is advancing the same search ray.
    if (row.layout.w != 0u)
        return;
    const Contact contact = contacts[world * settings[0].y + row.layout.z];
    const uint count = contact.geometry.z;
    const float first = rowResidual<Initial>(world, index, row, alpha);
    if (count == 1u)
    {
        writeEvaluatedRow<Initial>(index, first, evaluateScalarRow(row, first));
        return;
    }

    float residuals[6];
    residuals[0] = first;
    float tangentSquared = 0.0;
    for (uint ordinal = 1; ordinal < count; ++ordinal)
    {
        const uint component = index + ordinal;
        const float residual = rowResidual<Initial>(world, component, rows[component], alpha);
        residuals[ordinal] = residual;
        const float value = residual * contactFriction(contact, ordinal - 1u);
        tangentSquared += value * value;
    }
    const float mu = contact.friction.x * asfloat(settings[2 + world].y);
    const float normal = first * mu;
    const float tangent = sqrt(tangentSquared);
    if (normal >= mu * tangent)
    {
        for (uint ordinal = 0; ordinal < count; ++ordinal)
            writeEvaluatedRow<Initial>(index + ordinal, residuals[ordinal], SatisfiedRow);
    }
    else if (mu * normal + tangent <= 0.0 || tangent == 0.0)
    {
        for (uint ordinal = 0; ordinal < count; ++ordinal)
            writeEvaluatedRow<Initial>(index + ordinal, residuals[ordinal],
                                       evaluateQuadratic(residuals[ordinal], rows[index + ordinal].diagonal));
    }
    else
    {
        const float dm = row.diagonal / max(CgMinValue, mu * mu * (1.0 + mu * mu));
        const float gap = normal - mu * tangent;
        const float force = -dm * gap * mu;
        writeEvaluatedRow<Initial>(index, first, {force, 0.5 * dm * gap * gap, EllipticMiddleState});
        for (uint ordinal = 1; ordinal < count; ++ordinal)
        {
            const float friction = contactFriction(contact, ordinal - 1u);
            const float componentForce =
                -force * residuals[ordinal] * friction * friction / max(CgMinValue, tangent);
            writeEvaluatedRow<Initial>(index + ordinal, residuals[ordinal],
                                       {componentForce, 0.0, EllipticMiddleState});
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cg_initialize_constraint_residuals(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    const uint4 progress = worlds[id.y].progress;
    if (progress.y == Running && id.x < progress.z)
        updateConstraintRows<true>(id.y, id.y * settings[0].z + id.x, 0.0);
}

void applyDofStep(uint dof, float alpha)
{
    const float2 m = massProducts[dof];
    acceleration[dof] += alpha * directionHistory[dof].z;
    massProducts[dof] = float2(m.x + alpha * m.y, m.y);
}

void applyContactStep(uint world, uint index, uint nv, uint rowCount, float alpha)
{
    if (index < nv)
        applyDofStep(world * nv + index, alpha);
    if (index < rowCount)
        updateConstraintRows<false>(world, world * settings[0].z + index, alpha);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cg_apply_step(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    const CgWorld state = worlds[id.y];
    if (state.progress.y == Running)
        applyContactStep(id.y, id.x, settings[1].y, state.progress.z, state.search.x);
}

void searchAndApply<let Compact : bool>(uint world, uint lane, CgDofCursor first, inout CgWorld state)
{
    searchContactRay(world, lane, state);
    // End the search's shared constraint reads before advancing the same rows.
    syncConstraintRayStorage();
    const uint nv = settings[1].y;
    const uint rowCount = state.progress.z;
    if (Compact)
    {
        for (CgDofCursor dof = first; dof.index < nv; advanceCgDof<true>(lane, dof))
            applyDofStep(world * nv + dof.index, state.search.x);
        for (uint row = lane; row < rowCount; row += CgWidth)
            updateConstraintRows<false>(world, world * settings[0].z + row, state.search.x);
    }
    else
    {
        for (uint index = lane; index < max(nv, rowCount); index += CgWidth)
            applyContactStep(world, index, nv, rowCount, state.search.x);
    }
}

void searchApplyContactStep<let IncludeMass : bool>(uint world, uint lane)
{
    CgWorld state = worlds[world];
    if (broadcastCg(state.progress.y, lane) != Running)
        return;
    if (IncludeMass)
        state.gauss = computeMassRay<false>(world, lane, firstCgDof(lane));
    searchAndApply<false>(world, lane, firstCgDof(lane), state);
    if (lane == 0)
        worlds[world] = state;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cg_line_search_apply_step(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    searchApplyContactStep<false>(solverDispatchId(group).y, lane);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cg_search_apply_step(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    searchApplyContactStep<true>(solverDispatchId(group).y, lane);
}

void preconditionLocalGradient<let Compact : bool>(uint world, uint nv, uint lane)
{
    const uint4 layout = cgOptions[3]; // Small block count, topology word offset, factor stride.
    const uint massBase = world * cgOptions[0].z;
    for (uint block = lane; block < layout.x; block += CgWidth)
    {
        const uint offset = layout.y + 4 * block;
        const uint first = massTopology[offset];
        const uint count = massTopology[offset + 1];
        const uint factor = massTopology[offset + 2];
        if (factor == CompactMassBlock)
        {
            for (uint i = first; i < first + count; ++i)
            {
                if (!Compact || localDofIsActive(i))
                {
                    const uint diagonal = massTopology[nv + 2 + 2 * massTopology[i]];
                    localPreconditioned[i] = localGradient[i] * (1.0 / massMatrix[massBase + diagonal]);
                }
            }
        }
        else if (!Compact || localDofIsActive(first))
        {
            float values[SmallMassWidth];
            for (uint i = 0; i < count; ++i)
                values[i] = localGradient[first + i];
            solveSmallDenseMass(count, world * layout.z + factor, smallMassFactors, values);
            for (uint i = 0; i < count; ++i)
                localPreconditioned[first + i] = values[i];
        }
    }
}

void solveLocalBlocks<let Compact : bool>(uint3 group, uint lane)
{
    const uint world = solverDispatchId(group).y;
    CgWorld state = beginContactCg<true>(world, lane);
    if (broadcastCg(state.progress.y, lane) != Running)
    {
        if (lane == 0)
            worlds[world] = state;
        return;
    }
    const uint nv = settings[1].y;
    const uint base = world * nv;
    const uint rowBase = world * settings[0].z;
    uint active = 0u;
    for (uint i = lane; i < nv; i += CgWidth)
    {
        if (Compact && directionHistory[base + i].w != 0.0)
            active |= 1u << (i / CgWidth);
        localTransposeCursor[i].store(0u);
    }
    if (Compact)
        localActiveDofs[lane] = active;
    const CgDofCursor first = Compact ? firstCompactCgDof(lane, active) : firstCgDof(lane);
    GroupMemoryBarrierWithGroupSync();
    for (uint i = lane; i < state.progress.z; i += CgWidth)
        distributeTransposeEntries<false, true>(world, i, nv);
    GroupMemoryBarrierWithGroupSync();
    prefixTranspose<true>(world, nv, lane);
    GroupMemoryBarrierWithGroupSync();
    for (uint i = lane; i < state.progress.z; i += CgWidth)
    {
        distributeTransposeEntries<true, true>(world, i, nv);
        updateConstraintRows<true>(world, rowBase + i, 0.0);
    }
    for (CgDofCursor dof = first; dof.index < nv; advanceCgDof<Compact>(lane, dof))
    {
        const uint i = dof.index;
        massProducts[base + i] = float2(multiplyMass<false>(world, i), 0.0);
    }
    syncConstraintRayStorage();

    const uint iterationLimit = broadcastCg(cgOptions[0].x, lane);
    for (uint iteration = 0; iteration <= iterationLimit; ++iteration)
    {
        for (CgDofCursor dof = first; dof.index < nv; advanceCgDof<Compact>(lane, dof))
            localGradient[dof.index] = projectGradient<true>(world, dof.index, nv, iteration == 0);
        GroupMemoryBarrierWithGroupSync();
        preconditionLocalGradient<Compact>(world, nv, lane);
        GroupMemoryBarrierWithGroupSync();

        const bool keepSolving = selectCgDirection<true, Compact>(world, lane, first, state);
        if (broadcastCg(keepSolving ? 1u : 0u, lane) == 0u)
            break;
        syncConstraintRayStorage();
        state.gauss = computeMassRay<Compact>(world, lane, first);
        searchAndApply<Compact>(world, lane, first, state);
        syncConstraintRayStorage();
    }
    if (lane == 0)
        worlds[world] = state;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cg_solve_local_blocks(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    solveLocalBlocks<false>(group, lane);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cg_solve_local_scene_blocks(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    solveLocalBlocks<true>(group, lane);
}
