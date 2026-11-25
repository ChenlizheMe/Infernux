// SPDX-FileCopyrightText: 2025 The Newton Developers
// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
// Slang adaptation of MuJoCo Warp _src/smooth.py factor_m and solve_m.

#include "model.slang"
#include "small_mass.slang"
#include "solver_worlds.slang"
#include "scene_motion.slang"

static const uint TileWidth = 64;

struct SparseMassBlock
{
    uint firstLevel;
    uint levelCount;
    uint firstDof;
    uint dofCount;
};

struct SparseMassRow
{
    uint dof;
    uint firstContribution;
    uint contributionCount;
};

[[vk::binding(0, 0)]] StructuredBuffer<ModelDimensions> model;
[[vk::binding(1, 0)]] StructuredBuffer<uint4> factorLayout; // factor row size, dense region size, small block count
[[vk::binding(2, 0)]] StructuredBuffer<DenseMassBlock> smallBlocks;
[[vk::binding(3, 0)]] StructuredBuffer<DenseMassBlock> tileBlocks;
[[vk::binding(4, 0)]] StructuredBuffer<uint> tileElements;
[[vk::binding(5, 0)]] StructuredBuffer<uint> sparseTopology;
[[vk::binding(9, 0)]] StructuredBuffer<DofModel> dofs;
[[vk::binding(10, 0)]] StructuredBuffer<float> massMatrix;
[[vk::binding(11, 0)]] RWStructuredBuffer<float> factors;
[[vk::binding(12, 0)]] RWStructuredBuffer<float> inverseDiagonal;
[[vk::binding(13, 0)]] StructuredBuffer<float> rhs;
[[vk::binding(14, 0)]] RWStructuredBuffer<float> solution;
[[vk::binding(15, 0)]] StructuredBuffer<uint> symmetricAdjacency;
[[vk::binding(16, 0)]] StructuredBuffer<float> massVectorInput;
[[vk::binding(17, 0)]] RWStructuredBuffer<float> massVectorOutput;
[[vk::binding(18, 0)]] RWStructuredBuffer<float> selectedInverse;
[[vk::binding(19, 0)]] RWStructuredBuffer<uint4> referenceContactTopology;
[[vk::binding(20, 0)]] StructuredBuffer<SpatialMotion> referenceDofs;
[[vk::binding(21, 0)]] StructuredBuffer<CartesianFrame> referenceInertiaFrames;
[[vk::binding(22, 0)]] StructuredBuffer<float4> referenceSubtreeCom;
[[vk::binding(23, 0)]] StructuredBuffer<BodyModel> sceneBodies;
[[vk::binding(24, 0)]] StructuredBuffer<Pose> scenePoses;
[[vk::binding(25, 0)]] StructuredBuffer<float> sceneVelocity;
[[vk::binding(26, 0)]] StructuredBuffer<float> sceneTimestep;
[[vk::binding(27, 0)]] StructuredBuffer<SceneRigidMotion> sceneMotion;
[[vk::binding(28, 0)]] RWStructuredBuffer<float> sceneForce;

[shader("compute")]
[numthreads(64, 1, 1)]
void multiply_packed_mass(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    const ModelDimensions dimensions = model[0];
    const uint dofCount = dimensions.state.y;
    if (id.x >= dofCount)
        return;
    const uint vectorBase = id.y * dofCount;
    const uint matrixBase = id.y * dimensions.layout.w;
    float product = 0.0;
    for (uint i = symmetricAdjacency[id.x]; i < symmetricAdjacency[id.x + 1]; ++i)
    {
        const uint offset = dofCount + 1 + 2 * i;
        const uint column = symmetricAdjacency[offset];
        const uint massIndex = symmetricAdjacency[offset + 1];
        product += massMatrix[matrixBase + massIndex] * massVectorInput[vectorBase + column];
    }
    massVectorOutput[vectorBase + id.x] = product;
}

groupshared float massTile[TileWidth * (TileWidth + 1) / 2];
groupshared float massVector[TileWidth];
groupshared uint massLoopCount;

uint massUniformCount(uint lane, uint count)
{
    __target_switch
    {
    case wgsl:
        if (lane == 0)
            massLoopCount = count;
        return workgroupUniformLoad(massLoopCount);
    default:
        return count;
    }
}

void syncMassStorage()
{
    __target_switch
    {
    case wgsl: __intrinsic_asm "storageBarrier()";
    default: DeviceMemoryBarrierWithGroupSync();
    }
}

uint tileEntry(uint row, uint column)
{
    return column * (column + 1) / 2 + row;
}

// The header holds the word offsets of the level, row, and contribution sections.
// Blocks begin immediately after the header.
SparseMassBlock sparseBlock(uint index)
{
    const uint word = 4 + index * 4;
    return {sparseTopology[word], sparseTopology[word + 1], sparseTopology[word + 2], sparseTopology[word + 3]};
}

uint2 sparseLevel(uint index)
{
    const uint word = sparseTopology[0] + index * 2;
    return uint2(sparseTopology[word], sparseTopology[word + 1]);
}

SparseMassRow sparseRow(uint index)
{
    const uint word = sparseTopology[1] + index * 3;
    return {sparseTopology[word], sparseTopology[word + 1], sparseTopology[word + 2]};
}

uint2 sparseContribution(uint index)
{
    const uint word = sparseTopology[2] + index * 2;
    return uint2(sparseTopology[word], sparseTopology[word + 1]);
}

void factorSmallDenseMass(uint n, uint matrix, uint factor)
{
    for (uint i = 0; i < n; ++i)
    {
        float diagonal = massMatrix[matrix + i * (i + 1) / 2 + i];
        for (uint k = 0; k < i; ++k)
        {
            const float value = factors[factor + k * n + i];
            diagonal -= value * value;
        }
        const float root = sqrt(diagonal);
        factors[factor + i * n + i] = root;
        const float reciprocal = 1.0 / root;
        for (uint j = i + 1; j < n; ++j)
        {
            float value = massMatrix[matrix + j * (j + 1) / 2 + i];
            for (uint k = 0; k < i; ++k)
                value -= factors[factor + k * n + i] * factors[factor + k * n + j];
            factors[factor + i * n + j] = value * reciprocal;
        }
    }
}

void factorMassTile(DenseMassBlock block, uint n, uint matrix, uint lane)
{
    for (uint row = 0; row <= lane && lane < n; ++row)
    {
        const uint address = tileElements[block.gatherOffset + row * n + lane];
        massTile[tileEntry(row, lane)] = address == NoIndex ? 0.0 : massMatrix[matrix + address];
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0; i < n; ++i)
    {
        const uint diagonal = tileEntry(i, i);
        if (lane == i)
            massTile[diagonal] = sqrt(massTile[diagonal]);
        GroupMemoryBarrierWithGroupSync();
        if (lane > i && lane < n)
            massTile[tileEntry(i, lane)] /= massTile[diagonal];
        GroupMemoryBarrierWithGroupSync();
        for (uint row = i + 1; row <= lane && lane < n; ++row)
            massTile[tileEntry(row, lane)] -= massTile[tileEntry(i, row)] * massTile[tileEntry(i, lane)];
        GroupMemoryBarrierWithGroupSync();
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void factor_sparse_mass(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    group = solverDispatchId(group);
    const SparseMassBlock block = sparseBlock(group.x);
    const uint4 layout = factorLayout[0];
    const uint matrix = group.y * model[0].layout.w;
    const uint factor = group.y * layout.x + layout.y;
    const uint dofBase = group.y * model[0].state.y;
    const uint levelCount = massUniformCount(lane, block.levelCount);
    for (uint i = lane; i < block.dofCount; i += TileWidth)
    {
        const uint4 row = dofs[block.firstDof + i].indices;
        for (uint j = 0; j < row.w; ++j)
            factors[factor + row.z + j] = massMatrix[matrix + row.z + j];
    }
    syncMassStorage();

    // Each destination row owns its reduction. A descendant contributes at most once at a given level.
    for (uint level = levelCount; level != 0; --level)
    {
        const uint2 range = sparseLevel(block.firstLevel + level - 1);
        for (uint i = lane; i < range.y; i += TileWidth)
        {
            const SparseMassRow rowInfo = sparseRow(range.x + i);
            const uint4 row = dofs[rowInfo.dof].indices;
            for (uint j = 0; j < rowInfo.contributionCount; ++j)
            {
                const uint2 update = sparseContribution(rowInfo.firstContribution + j);
                const uint4 source = dofs[update.x].indices;
                const float ratio = factors[factor + update.y] / factors[factor + source.z + source.w - 1];
                for (uint entry = 0; entry < row.w; ++entry)
                    factors[factor + row.z + entry] -= factors[factor + source.z + entry] * ratio;
                factors[factor + update.y] = ratio;
            }
            inverseDiagonal[dofBase + rowInfo.dof] = 1.0 / factors[factor + row.z + row.w - 1];
        }
        syncMassStorage();
    }
}

void solveDenseMass(DenseMassBlock block, uint world)
{
    const uint n = block.dofCount;
    const uint row = world * model[0].state.y + block.firstDof;
    if (block.factorOffset == CompactMassBlock)
    {
        for (uint i = 0; i < n; ++i)
            solution[row + i] = rhs[row + i] * inverseDiagonal[row + i];
        return;
    }
    const uint factor = world * factorLayout[0].x + block.factorOffset;
    float values[SmallMassWidth];
    for (uint i = 0; i < n; ++i)
        values[i] = rhs[row + i];
    solveSmallDenseMass(n, factor, factors, values);
    for (uint i = 0; i < n; ++i)
        solution[row + i] = values[i];
}

[shader("compute")]
[numthreads(64, 1, 1)]
void factor_and_solve_small_mass(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    const uint4 layout = factorLayout[0];
    if (id.x >= layout.z)
        return;
    const DenseMassBlock block = smallBlocks[id.x];
    const ModelDimensions dimensions = model[0];
    const uint matrix = id.y * dimensions.layout.w + dofs[block.firstDof].indices.z;
    if (block.factorOffset == CompactMassBlock)
    {
        const uint row = id.y * dimensions.state.y + block.firstDof;
        for (uint i = 0; i < block.dofCount; ++i)
        {
            const float inverse = 1.0 / massMatrix[matrix + i];
            inverseDiagonal[row + i] = inverse;
            solution[row + i] = rhs[row + i] * inverse;
        }
        return;
    }
    factorSmallDenseMass(block.dofCount, matrix, id.y * layout.x + block.factorOffset);
    solveDenseMass(block, id.y);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void factor_solve_and_damp_scene_mass(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    const uint4 layout = factorLayout[0];
    if (id.x >= layout.z)
        return;
    // A scene block is one independent free body. Keep the factors and each
    // substitution in the lane that consumes them, then publish for contacts.
    const DenseMassBlock block = smallBlocks[id.x];
    const ModelDimensions size = model[0];
    const DofModel firstDof = dofs[block.firstDof];
    const uint matrix = id.y * size.layout.w + firstDof.indices.z;
    const uint factor = id.y * layout.x + block.factorOffset;
    const uint row = id.y * size.state.y + block.firstDof;
    float upper[21];
    float solved[6];
    [ForceUnroll]
    for (uint i = 0; i < 6; ++i)
    {
        const uint diagonalIndex = tileEntry(i, i);
        float diagonal = massMatrix[matrix + diagonalIndex];
        for (uint k = 0; k < i; ++k)
        {
            const float value = upper[tileEntry(k, i)];
            diagonal -= value * value;
        }
        const float root = sqrt(diagonal);
        upper[diagonalIndex] = root;
        factors[factor + i * 6 + i] = root;
        const float reciprocal = 1.0 / root;
        for (uint j = i + 1; j < 6; ++j)
        {
            const uint entry = tileEntry(i, j);
            float value = massMatrix[matrix + entry];
            for (uint k = 0; k < i; ++k)
                value -= upper[tileEntry(k, i)] * upper[tileEntry(k, j)];
            const float scaled = value * reciprocal;
            upper[entry] = scaled;
            factors[factor + i * 6 + j] = scaled;
        }
        float rhs = sceneForce[row + i];
        for (uint k = 0; k < i; ++k)
            rhs -= upper[tileEntry(k, i)] * solved[k];
        solved[i] = rhs / root;
    }
    [ForceUnroll]
    for (uint i = 6; i != 0; --i)
    {
        const uint column = i - 1;
        float value = solved[column];
        for (uint k = i; k < 6; ++k)
            value -= upper[tileEntry(column, k)] * solved[k];
        solved[column] = value / upper[tileEntry(column, column)];
    }

    const uint body = firstDof.indices.x;
    SceneDampingDelta delta;
    if (sceneDampingDelta(sceneBodies[body], sceneMotion[body], scenePoses[id.y * size.state.z + body].rotation,
            sceneTimestep[id.y],
            float3(sceneVelocity[row], sceneVelocity[row + 1], sceneVelocity[row + 2]),
            float3(sceneVelocity[row + 3], sceneVelocity[row + 4], sceneVelocity[row + 5]),
            float3(solved[0], solved[1], solved[2]), float3(solved[3], solved[4], solved[5]), delta))
    {
        for (uint axis = 0; axis < 3; ++axis)
        {
            solved[axis] += delta.originAcceleration[axis];
            solved[3 + axis] += delta.spinAcceleration[axis];
            sceneForce[row + axis] += delta.force[axis];
            sceneForce[row + 3 + axis] += delta.torque[axis];
        }
    }
    for (uint axis = 0; axis < 6; ++axis)
        solution[row + axis] = solved[axis];
}

[shader("compute")]
[numthreads(64, 1, 1)]
void solve_small_mass(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    if (id.x < factorLayout[0].z)
        solveDenseMass(smallBlocks[id.x], id.y);
}

float massTileFactor<let Local : bool>(uint factor, uint n, uint row, uint column)
{
    return Local ? massTile[tileEntry(row, column)] : factors[factor + row * n + column];
}

void solveMassTile<let Local : bool>(uint n, uint row, uint factor, uint lane)
{
    if (lane < n)
        massVector[lane] = rhs[row + lane];
    GroupMemoryBarrierWithGroupSync();
    for (uint i = 0; i < n; ++i)
    {
        if (lane == i)
            massVector[i] /= massTileFactor<Local>(factor, n, i, i);
        GroupMemoryBarrierWithGroupSync();
        if (lane > i && lane < n)
            massVector[lane] -= massTileFactor<Local>(factor, n, i, lane) * massVector[i];
        GroupMemoryBarrierWithGroupSync();
    }
    for (uint i = n; i != 0; --i)
    {
        const uint column = i - 1;
        if (lane == column)
            massVector[column] /= massTileFactor<Local>(factor, n, column, column);
        GroupMemoryBarrierWithGroupSync();
        if (lane < column)
            massVector[lane] -= massTileFactor<Local>(factor, n, lane, column) * massVector[column];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane < n)
        solution[row + lane] = massVector[lane];
}

[shader("compute")]
[numthreads(64, 1, 1)]
void factor_and_solve_tiled_mass(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    group = solverDispatchId(group);
    const DenseMassBlock block = tileBlocks[group.x];
    const uint n = massUniformCount(lane, block.dofCount);
    const uint matrix = group.y * model[0].layout.w;
    const uint factor = group.y * factorLayout[0].x + block.factorOffset;
    const uint row = group.y * model[0].state.y + block.firstDof;
    factorMassTile(block, n, matrix, lane);
    for (uint column = 0; column <= lane && lane < n; ++column)
        factors[factor + column * n + lane] = massTile[tileEntry(column, lane)];
    solveMassTile<true>(n, row, factor, lane);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void solve_tiled_mass(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    group = solverDispatchId(group);
    const DenseMassBlock block = tileBlocks[group.x];
    const uint n = massUniformCount(lane, block.dofCount);
    const uint row = group.y * model[0].state.y + block.firstDof;
    const uint factor = group.y * factorLayout[0].x + block.factorOffset;
    solveMassTile<false>(n, row, factor, lane);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void solve_sparse_mass(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    group = solverDispatchId(group);
    const SparseMassBlock block = sparseBlock(group.x);
    const uint4 layout = factorLayout[0];
    const uint factor = group.y * layout.x + layout.y;
    const uint base = group.y * model[0].state.y;
    const uint levelCount = massUniformCount(lane, block.levelCount);
    for (uint level = levelCount; level != 0; --level)
    {
        const uint2 range = sparseLevel(block.firstLevel + level - 1);
        for (uint i = lane; i < range.y; i += TileWidth)
        {
            const SparseMassRow row = sparseRow(range.x + i);
            float value = rhs[base + row.dof];
            for (uint j = 0; j < row.contributionCount; ++j)
            {
                const uint2 update = sparseContribution(row.firstContribution + j);
                value -= factors[factor + update.y] * solution[base + update.x];
            }
            solution[base + row.dof] = value;
        }
        syncMassStorage();
    }
    for (uint level = 0; level < levelCount; ++level)
    {
        const uint2 range = sparseLevel(block.firstLevel + level);
        for (uint i = lane; i < range.y; i += TileWidth)
        {
            const uint row = sparseRow(range.x + i).dof;
            const uint4 dof = dofs[row].indices;
            uint parent = dof.y;
            float value = solution[base + row] * inverseDiagonal[base + row];
            for (uint entry = dof.w - 1; entry != 0; --entry)
            {
                value -= factors[factor + dof.z + entry - 1] * solution[base + parent];
                parent = dofs[parent].indices.y;
            }
            solution[base + row] = value;
        }
        syncMassStorage();
    }
}

uint ancestorEntry(uint a, uint b)
{
    return dofs[max(a, b)].indices.z + dofs[min(a, b)].indices.w - 1;
}

// M = L^T D L for the reverse sparse factorization. Conditioned on the
// ancestors, a coordinate has variance 1/D; the off-diagonal covariance
// depends only on these same ancestors. Fill no entries between siblings.
[shader("compute")]
[numthreads(64, 1, 1)]
void reference_mass_inverse(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const SparseMassBlock block = sparseBlock(group.x);
    const uint levels = massUniformCount(lane, block.levelCount);
    for (uint level = 0; level < levels; ++level)
    {
        const uint2 range = sparseLevel(block.firstLevel + level);
        for (uint i = lane; i < range.y; i += TileWidth)
        {
            const uint rowIndex = sparseRow(range.x + i).dof;
            const uint4 row = dofs[rowIndex].indices;
            float diagonal = inverseDiagonal[rowIndex];
            for (uint j = row.y; j != NoIndex; j = dofs[j].indices.y)
            {
                float value = 0.0;
                for (uint k = row.y; k != NoIndex; k = dofs[k].indices.y)
                    value -= factors[ancestorEntry(rowIndex, k)] * selectedInverse[ancestorEntry(k, j)];
                selectedInverse[ancestorEntry(rowIndex, j)] = value;
                diagonal -= factors[ancestorEntry(rowIndex, j)] * value;
            }
            selectedInverse[row.z + row.w - 1] = diagonal;
        }
        syncMassStorage();
    }
}

float3 referenceTranslation(uint dof, float3 offset)
{
    const SpatialMotion motion = referenceDofs[dof];
    return motion.linear.xyz + cross(motion.angular.xyz, offset);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void reference_contact_weights(uint3 id : SV_DispatchThreadID)
{
    const ModelDimensions size = model[0];
    if (id.x >= size.state.z)
        return;
    const uint slot = size.layout.x + id.x;
    uint4 body = referenceContactTopology[slot];
    const float3 offset = referenceInertiaFrames[id.x].position.xyz - referenceSubtreeCom[body.y].xyz;
    float trace = 0.0;
    for (uint a = body.x; a != NoIndex; a = dofs[a].indices.y)
    {
        const float3 jacobian = referenceTranslation(a, offset);
        trace += selectedInverse[ancestorEntry(a, a)] * dot(jacobian, jacobian);
        for (uint b = dofs[a].indices.y; b != NoIndex; b = dofs[b].indices.y)
            trace += 2.0 * selectedInverse[ancestorEntry(a, b)] * dot(jacobian, referenceTranslation(b, offset));
    }
    body.z = asuint(max(trace, 0.0) / 3.0);
    referenceContactTopology[slot] = body;
}
