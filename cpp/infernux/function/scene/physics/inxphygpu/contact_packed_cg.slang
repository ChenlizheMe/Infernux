// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
// Register-resident primal CG solver for tiny 1- and 2-body islands (<= PackedIslandRows rows).

#pragma once

float multiplyPackedIslandMass<let Dofs : uint>(uint world, uint dof, uint localBlock, float values[Dofs])
{
    const uint nv = settings[1].y;
    const uint massBase = world * cgOptions[0].z;
    float result = 0.0;
    for (uint i = massTopology[dof]; i < massTopology[dof + 1u]; ++i)
    {
        const uint index = nv + 1u + 2u * i;
        const uint column = localBlock + massTopology[index] % SceneBlockDofs;
        result += massMatrix[massBase + massTopology[index + 1u]] * values[column];
    }
    return result;
}

uint packedIslandDof<let Blocks : uint>(uint dof, uint firstDofs[Blocks])
{
    const uint first = dof - firstDofs[0];
    if (Blocks == 1u)
        return first;
    return first < SceneBlockDofs ? first : SceneBlockDofs + dof - firstDofs[1];
}

void searchPackedProjectedRay(uint world, uint ownerMask, uint localRows[PackedIslandRows], inout CgWorld state)
{
    const uint4 limit = settings[0];
    const uint rowBase = world * limit.z;
    const uint contactBase = world * limit.y;
    const bool elliptic = (settings[1].w & EllipticCone) != 0u;
    const float ratio = asfloat(settings[2u + world].y);

    CgWorld ray = state;
    float2 eqSum = float2(0.0);
    float4 initial = float4(0.0);
    for (uint m = ownerMask; m != 0u; m &= m - 1u)
    {
        const uint index = rowBase + localRows[uint(firstbitlow(m))];
        const ConstraintRow row = rows[index];
        if (row.kind == EqualityRow)
        {
            const float dir = constraintState[index].ray;
            eqSum += (row.diagonal * dir) * float2(constraintState[index].residual, dir);
        }
        else
        {
            initial += cgRowRay(index, contactBase, elliptic, ratio, 0.0);
        }
    }
    ray.gauss += eqSum;
    initial.xyz += float3(0.0, ray.gauss.x, ray.gauss.y);

    const float noise = AlphaNoise * (sqrt(2.0 * max(0.0, initial.w) * max(0.0, initial.z - ray.gauss.y)) +
                                     abs(ray.gauss.x));
    const float2 tolerances = asfloat(settings[2u + world].zw);
    const float tolerance = max(noise, max(tolerances.y * abs(initial.y),
                                           tolerances.x * tolerances.y * sqrt(state.search.z) / state.search.w));
    RayPoint best = {0.0, float3(0.0)};
    bool finished = abs(initial.y) <= noise;
    if (!finished)
    {
        const RayPoint origin = {0.0, initial.xyz};
        const float alpha = newtonAlpha(origin);
        float3 trialVal = float3(alpha * (ray.gauss.x + 0.5 * alpha * ray.gauss.y),
                                 ray.gauss.x + alpha * ray.gauss.y, ray.gauss.y);
        for (uint m = ownerMask; m != 0u; m &= m - 1u)
            trialVal += cgRowRay(rowBase + localRows[uint(firstbitlow(m))], contactBase, elliptic, ratio, alpha).xyz;
        const RayPoint trial = {alpha, trialVal};
        finished = acceptRay(best, trial, tolerance);
        if (trial.value.x < best.value.x)
            best = trial;
        RayPoint lo = trial.value.y < origin.value.y ? trial : origin;
        RayPoint hi = trial.value.y < origin.value.y ? origin : trial;
        const uint iterationLimit = cgOptions[0].y;
        for (uint i = 0u; i < iterationLimit && !finished; ++i)
        {
            const float left = newtonAlpha(lo);
            const float right = newtonAlpha(hi);
            const float mid = 0.5 * (lo.alpha + hi.alpha);
            float3 evalLeft = float3(left * (ray.gauss.x + 0.5 * left * ray.gauss.y),
                                     ray.gauss.x + left * ray.gauss.y, ray.gauss.y);
            float3 evalRight = float3(right * (ray.gauss.x + 0.5 * right * ray.gauss.y),
                                      ray.gauss.x + right * ray.gauss.y, ray.gauss.y);
            float3 evalMid = float3(mid * (ray.gauss.x + 0.5 * mid * ray.gauss.y),
                                    ray.gauss.x + mid * ray.gauss.y, ray.gauss.y);
            for (uint m = ownerMask; m != 0u; m &= m - 1u)
            {
                const PreloadedRowRay p = preloadRowRay(rowBase + localRows[uint(firstbitlow(m))], contactBase, elliptic, ratio);
                if (p.mode != PreloadRowSkipped)
                {
                    evalLeft += evalPreloadedRowRay(p, left).xyz;
                    evalRight += evalPreloadedRowRay(p, right).xyz;
                    evalMid += evalPreloadedRowRay(p, mid).xyz;
                }
            }
            const RayPoint leftPoint = {left, evalLeft};
            const RayPoint rightPoint = {right, evalRight};
            const RayPoint midPoint = {mid, evalMid};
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
                const bool bracketDone = lo.value.y < 0.0 && hi.value.y > 0.0 && hi.alpha > lo.alpha &&
                                         (hi.alpha - lo.alpha) <= 1.0e-5 * max(1.0, hi.alpha);
                finished = bracketDone || !(loLeft || loMid || loRight || overshoot || hiRight || hiMid || hiLeft);
                if (lo.value.x < best.value.x)
                    best = lo;
                if (hi.value.x < best.value.x)
                    best = hi;
            }
        }
    }
    state.progress.x += 1u;
    if (!finished)
        state.progress.w |= LineSearchLimit;
    state.search.xy = float2(best.alpha, -best.value.x);
}

void solvePackedSceneIsland<let Blocks : uint>(uint world, uint rowCount, CgRegion region)
{
    static const uint Dofs = Blocks * SceneBlockDofs;
    const uint nv = settings[1].y;
    const uint dofBase = world * nv;
    const uint massBase = world * cgOptions[0].z;
    const uint4 limits = settings[0];
    const uint rowBase = world * limits.z;
    const uint columnBase = world * limits.w;

    // Load and canonicalize block and row indices once in registers so packed
    // islands need no separate global ordering pass or repeated islandWork reads.
    uint origBlocks[Blocks];
    [ForceUnroll]
    for (uint block = 0u; block < Blocks; ++block)
        origBlocks[block] = islandWork[region.blocks + block];
    if (Blocks == 2u && origBlocks[0] > origBlocks[1])
    {
        const uint tmp = origBlocks[0];
        origBlocks[0] = origBlocks[1];
        origBlocks[1] = tmp;
    }

    uint firstDofs[Blocks];
    [ForceUnroll]
    for (uint block = 0u; block < Blocks; ++block)
        firstDofs[block] = SceneBlockDofs * origBlocks[block];

    uint localRows[PackedIslandRows];
    for (uint r = 0u; r < rowCount; ++r)
    {
        const uint val = islandWork[region.rows + r];
        uint pos = r;
        while (pos > 0u && localRows[pos - 1u] > val)
        {
            localRows[pos] = localRows[pos - 1u];
            --pos;
        }
        localRows[pos] = val;
    }

    // Record which local rows own a contact block or scalar constraint (skipping subordinate friction rows).
    uint ownerMask = 0u;
    for (uint r = 0u; r < rowCount; ++r)
    {
        const ConstraintRow row = rows[rowBase + localRows[r]];
        const bool isOwner = ownsContactBlock(row) ? row.layout.w == 0u : row.kind != ContactFrictionRow;
        if (isOwner)
            ownerMask |= 1u << r;
    }

    // All rows and DOFs belong to this invocation for the entire solve.
    float current[Dofs];
    float smooth[Dofs];
    float smoothAccel[Dofs];
    float inertiaProduct[Dofs];
    float direction[Dofs];
    float2 gradientHistory[Dofs];
    [ForceUnroll]
    for (uint i = 0; i < Dofs; ++i)
    {
        const uint dof = firstDofs[i / SceneBlockDofs] + i % SceneBlockDofs;
        current[i] = acceleration[dofBase + dof];
        smooth[i] = smoothForce[dofBase + dof];
        smoothAccel[i] = islandSmoothAcceleration[dofBase + dof];
        direction[i] = 0.0;
        gradientHistory[i] = float2(0.0);
    }
    float trace = 0.0;
    float gaussWarm = 0.0;
    for (uint i = 0; i < Dofs; ++i)
    {
        const uint segment = i - i % SceneBlockDofs;
        const uint dof = firstDofs[i / SceneBlockDofs] + i % SceneBlockDofs;
        const float ma = multiplyPackedIslandMass<Dofs>(world, dof, segment, current);
        inertiaProduct[i] = ma;
        trace += massMatrix[massBase + massTopology[nv + 2u + 2u * massTopology[dof]]];
        gaussWarm += 0.5 * (current[i] - smoothAccel[i]) * (ma - smooth[i]);
    }

    if ((settings[1].w & DisableWarmstart) == 0u && gaussWarm == 0.0)
    {
        for (uint m = ownerMask; m != 0u; m &= m - 1u)
            evaluateConstraintBlock<ResidualFromColdSmooth>(world, rowBase + localRows[uint(firstbitlow(m))], 0.0);
    }
    else
    {
        for (uint m = ownerMask; m != 0u; m &= m - 1u)
            updateConstraintRows<true>(world, rowBase + localRows[uint(firstbitlow(m))], 0.0);

        // MuJoCo primal warmstart guard: reject stale warmstarts whose total primal
        // cost exceeds the unconstrained smooth acceleration baseline C(a_smooth).
        if ((settings[1].w & DisableWarmstart) == 0u)
        {
            const uint contactBase = world * limits.y;
            const bool elliptic = (settings[1].w & EllipticCone) != 0u;
            const float ratio = asfloat(settings[2u + world].y);
            for (uint r = 0u; r < rowCount; ++r)
            {
                const uint rowIndex = rowBase + localRows[r];
                const uint2 range = rows[rowIndex].layout.xy;
                float ray = 0.0;
                for (uint k = 0u; k < range.y; ++k)
                {
                    const ConstraintColumn column = columns[columnBase + range.x + k];
                    const uint local = packedIslandDof<Blocks>(column.dof, firstDofs);
                    ray += column.value * (smoothAccel[local] - current[local]);
                }
                constraintState[rowIndex].ray = ray;
            }
            float deltaCost = -max(0.0, gaussWarm);
            for (uint m = ownerMask; m != 0u; m &= m - 1u)
            {
                const uint rowIndex = rowBase + localRows[uint(firstbitlow(m))];
                const ConstraintRow row = rows[rowIndex];
                if (row.kind == EqualityRow)
                {
                    const ConstraintSolveState cs = constraintState[rowIndex];
                    deltaCost += row.diagonal * cs.ray * (cs.residual + 0.5 * cs.ray);
                }
                else
                {
                    deltaCost += cgRowRay(rowIndex, contactBase, elliptic, ratio, 1.0).x;
                }
            }
            if (deltaCost < 0.0)
            {
                [ForceUnroll]
                for (uint i = 0u; i < Dofs; ++i)
                {
                    const uint dof = firstDofs[i / SceneBlockDofs] + i % SceneBlockDofs;
                    current[i] = smoothAccel[i];
                    acceleration[dofBase + dof] = smoothAccel[i];
                }
                for (uint i = 0u; i < Dofs; ++i)
                {
                    const uint segment = i - i % SceneBlockDofs;
                    const uint dof = firstDofs[i / SceneBlockDofs] + i % SceneBlockDofs;
                    inertiaProduct[i] = multiplyPackedIslandMass<Dofs>(world, dof, segment, current);
                }
                for (uint m = ownerMask; m != 0u; m &= m - 1u)
                    updateConstraintRows<true>(world, rowBase + localRows[uint(firstbitlow(m))], 0.0);
            }
        }
    }

    CgWorld state = sceneIslandState(rowCount, trace);
    float chol[Blocks][PackedBlockFactorWords];
    const uint iterationLimit = cgOptions[0].x;
    for (uint iteration = 0; iteration <= iterationLimit; ++iteration)
    {
        if (shouldRefactorHessian(iteration))
        {
            [ForceUnroll]
            for (uint block = 0u; block < Blocks; ++block)
                factorPackedBodyHessian(world, origBlocks[block], firstDofs[block], rowCount, localRows, chol[block]);
        }

        precise float force[Dofs];
        [ForceUnroll]
        for (uint i = 0; i < Dofs; ++i)
            force[i] = 0.0;
        for (uint r = 0; r < rowCount; ++r)
        {
            const uint rowIndex = rowBase + localRows[r];
            const uint2 range = rows[rowIndex].layout.xy;
            const float rowForce = constraintState[rowIndex].force;
            for (uint k = 0; k < range.y; ++k)
            {
                const ConstraintColumn column = columns[columnBase + range.x + k];
                const uint local = packedIslandDof<Blocks>(column.dof, firstDofs);
                force[local] += column.value * rowForce;
            }
        }

        float4 sums = float4(0.0);
        [ForceUnroll]
        for (uint block = 0; block < Blocks; ++block)
        {
            const uint first = SceneBlockDofs * block;
            float values[SceneBlockDofs];
            [ForceUnroll]
            for (uint i = 0; i < SceneBlockDofs; ++i)
            {
                const uint index = first + i;
                const float g = inertiaProduct[index] - smooth[index] - force[index];
                force[index] = g;
                values[i] = g;
            }
            solvePackedBodyHessian(chol[block], values);
            [ForceUnroll]
            for (uint i = 0; i < SceneBlockDofs; ++i)
            {
                const uint index = first + i;
                const float g = force[index];
                const float z = values[i];
                const float2 previous = gradientHistory[index];
                sums += float4(g * (z - previous.y), previous.x * previous.y, g * g, g * z);
                gradientHistory[index] = float2(g, z);
            }
        }
        if (cgStopStatus(world, state, sums) != Running)
            break;
        const float beta = cgDirectionBeta(state, sums);
        float norm = 0.0;
        [ForceUnroll]
        for (uint i = 0; i < Dofs; ++i)
        {
            const float d = -gradientHistory[i].y + beta * direction[i];
            direction[i] = d;
            norm += d * d;
        }
        state.search.z = norm;
        float rayMass[Dofs];
        state.gauss = float2(0.0);
        for (uint i = 0; i < Dofs; ++i)
        {
            const uint dof = firstDofs[i / SceneBlockDofs] + i % SceneBlockDofs;
            const float mv = multiplyPackedIslandMass<Dofs>(world, dof, i - i % SceneBlockDofs, direction);
            rayMass[i] = mv;
            state.gauss += direction[i] * float2(inertiaProduct[i] - smooth[i], mv);
        }
        for (uint r = 0; r < rowCount; ++r)
        {
            const uint rowIndex = rowBase + localRows[r];
            const uint2 range = rows[rowIndex].layout.xy;
            float ray = 0.0;
            for (uint k = 0; k < range.y; ++k)
            {
                const ConstraintColumn column = columns[columnBase + range.x + k];
                ray += column.value * direction[packedIslandDof<Blocks>(column.dof, firstDofs)];
            }
            constraintState[rowIndex].ray = ray;
        }
        searchPackedProjectedRay(world, ownerMask, localRows, state);
        const float alpha = state.search.x;
        [ForceUnroll]
        for (uint i = 0; i < Dofs; ++i)
        {
            current[i] += alpha * direction[i];
            inertiaProduct[i] += alpha * rayMass[i];
        }
        const uint freezeStart = cgOptions[0].x > 4u ? cgOptions[0].x - 4u : cgOptions[0].x;
        const bool freezeBound = state.progress.x >= freezeStart;
        for (uint m = ownerMask; m != 0u; m &= m - 1u)
            updateConstraintRows<false>(world, rowBase + localRows[uint(firstbitlow(m))], alpha, freezeBound);
    }
    [ForceUnroll]
    for (uint i = 0; i < Dofs; ++i)
        acceleration[dofBase + firstDofs[i / SceneBlockDofs] + i % SceneBlockDofs] = current[i];
}

[shader("compute")]
[numthreads(PackedIslandWidth, 1, 1)]
void cg_solve_packed_scene_islands(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint blocks = cgOptions[3].x;
    const uint worldCount = settings[1].z;
    const uint jobs = remainingIslands[worldCount].load();
    const uint groups = packedIslandGroups(jobs);
    const uint index = linearWorkIndex<1>(group);
    if (index >= groups)
        return;
    // Spread modest batches across more compute units before filling every lane.
    const uint perGroup = jobs / groups;
    const uint extra = jobs % groups;
    if (lane >= perGroup + uint(index < extra))
        return;
    const uint workIndex = index * perGroup + min(index, extra) + lane;
    const uint scheduled = islandWork[islandWorldBase(worldCount, blocks) + workIndex];
    uint world, rowCount;
    const CgRegion region = sceneIslandRegion(scheduled, blocks, 1u, world, rowCount);
    solvePackedSceneIsland<1>(world, rowCount, region);
    remainingIslands[world].add(0xffffffffu);
}
