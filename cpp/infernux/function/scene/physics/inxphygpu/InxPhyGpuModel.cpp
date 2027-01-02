// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "InxPhyGpuModel.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace infernux::physics::inxphygpu
{
ModelWords InxPhyGpuJointLimits::Pack() const noexcept
{
    ModelWords words{static_cast<uint32_t>(enabled), 0u, 0u, 0u};
    std::memcpy(&words[1], &minimum, sizeof(minimum));
    std::memcpy(&words[2], &maximum, sizeof(maximum));
    return words;
}

namespace
{
static_assert(sizeof(ModelDimensions) == 32);
static_assert(sizeof(ModelBody) == 160);
static_assert(sizeof(ModelJoint) == 48);
static_assert(sizeof(ModelGeometry) == 48);
static_assert(sizeof(ModelDof) == 32);
static_assert(sizeof(ModelPose) == 32);

constexpr uint32_t CompactMassBlock = 0xfffffffeu;
constexpr uint32_t SmallMassWidth = 8;
constexpr uint32_t TiledMassWidth = 64;

using MassEntry = std::array<uint32_t, 2>; // Other DOF and packed mass address.

template <class T> uint32_t Count(const std::vector<T> &values)
{
    return static_cast<uint32_t>(values.size());
}

ModelVector WithW(const std::array<float, 3> &xyz, float w)
{
    return {xyz[0], xyz[1], xyz[2], w};
}

void AppendJoint(InxPhyGpuModel &model, const ModelJointDefinition &joint, uint32_t body, uint32_t &parentDof,
                 uint32_t &massSize)
{
    const uint32_t position = Count(model.initial.positions);
    uint32_t width = 1;
    switch (joint.type) {
    case ModelJointType::Free: {
        const auto &pose = model.bodies[body].pose;
        model.initial.positions.insert(model.initial.positions.end(), pose.position.begin(), pose.position.begin() + 3);
        model.initial.positions.insert(model.initial.positions.end(), pose.rotation.begin(), pose.rotation.end());
        width = 6;
        break;
    }
    case ModelJointType::Ball:
        model.initial.positions.insert(model.initial.positions.end(), {1.0f, 0.0f, 0.0f, 0.0f});
        width = 3;
        break;
    case ModelJointType::Slide:
    case ModelJointType::Hinge:
        model.initial.positions.push_back(joint.reference);
        break;
    }

    model.joints.push_back({{static_cast<uint32_t>(joint.type), position, Count(model.dofs), body},
                            WithW(joint.anchor, 0.0f),
                            WithW(joint.axis, joint.reference)});
    for (uint32_t axis = 0; axis < width; ++axis) {
        const uint32_t depth = parentDof == NoModelIndex ? 1 : model.dofs[parentDof].indices[3] + 1;
        const uint32_t current = Count(model.dofs);
        model.dofs.push_back({{body, parentDof, massSize, depth}, joint.armature[axis], 0u});
        massSize += depth;
        parentDof = current;
    }
}

void BuildBranches(InxPhyGpuModel &model, const std::vector<uint32_t> &leaves)
{
    model.branches.resize(leaves.size() + 1);
    const uint32_t payload = Count(model.branches);
    for (uint32_t branch = 0; branch < Count(leaves); ++branch) {
        const uint32_t start = Count(model.branches);
        model.branches[branch] = start - payload;
        for (uint32_t node = leaves[branch]; node != 0; node = model.bodies[node].hierarchy[0]) {
            model.branches.push_back(node);
            auto &owner = model.bodies[node].subtree[2];
            if (owner == NoModelIndex)
                owner = branch;
        }
        std::reverse(model.branches.begin() + start, model.branches.end());
    }
    model.branches[leaves.size()] = Count(model.branches) - payload;
}

void BuildMassAdjacency(InxPhyGpuModel &model)
{
    const uint32_t dofs = Count(model.dofs);
    auto &adjacency = model.massAdjacency;
    adjacency.resize(dofs + 1);
    for (uint32_t row = 0; row < dofs; ++row) {
        adjacency[row + 1] += model.dofs[row].indices[3];
        for (uint32_t col = model.dofs[row].indices[1]; col != NoModelIndex; col = model.dofs[col].indices[1])
            ++adjacency[col + 1];
    }
    for (uint32_t row = 0; row < dofs; ++row)
        adjacency[row + 1] += adjacency[row];
    adjacency.resize(dofs + 1 + 2ull * adjacency[dofs]);
    std::vector<uint32_t> cursors(adjacency.begin(), adjacency.begin() + dofs);
    const auto write = [&](uint32_t row, uint32_t col, uint32_t mass) {
        const uint32_t index = dofs + 1 + 2 * cursors[row]++;
        adjacency[index] = col;
        adjacency[index + 1] = mass;
    };
    for (uint32_t row = 0; row < dofs; ++row) {
        const auto &dof = model.dofs[row].indices;
        uint32_t packed = dof[2] + dof[3] - 1;
        write(row, row, packed);
        for (uint32_t col = dof[1]; col != NoModelIndex; col = model.dofs[col].indices[1]) {
            --packed;
            write(row, col, packed);
            write(col, row, packed);
        }
    }
}

ModelMassFactors BuildMassFactors(const InxPhyGpuModel &model, uint32_t massSize)
{
    ModelMassFactors factors;
    const auto &adjacency = model.massAdjacency;
    const uint32_t entries = Count(model.dofs) + 1;
    const auto entry = [&](uint32_t index) {
        const uint32_t address = entries + 2 * index;
        return MassEntry{adjacency[address], adjacency[address + 1]};
    };
    uint32_t dense = 0;
    std::vector<ModelWords> sparseBlocks;
    std::vector<std::array<uint32_t, 2>> levels, contributions;
    std::vector<std::array<uint32_t, 3>> sparseRows;
    for (uint32_t first = 0; first < Count(model.dofs);) {
        uint32_t end = first + 1;
        while (end < Count(model.dofs) && model.dofs[end].indices[1] != NoModelIndex)
            ++end;
        const uint32_t width = end - first;
        if (width == 1) {
            auto &blocks = factors.smallBlocks;
            if (!blocks.empty() && blocks.back()[2] == CompactMassBlock && blocks.back()[0] + blocks.back()[1] == first)
                ++blocks.back()[1];
            else
                blocks.push_back({first, 1, CompactMassBlock, 0});
        } else if (width <= SmallMassWidth && model.dofs[end - 1].indices[3] == width) {
            factors.smallBlocks.push_back({first, width, dense, 0});
            dense += width * width;
        } else if (width <= TiledMassWidth) {
            const uint32_t gather = Count(factors.tileElements);
            factors.tiledBlocks.push_back({first, width, dense, gather});
            factors.tileElements.resize(gather + width * width, NoModelIndex);
            for (uint32_t row = first; row < end; ++row)
                for (uint32_t i = adjacency[row]; i < adjacency[row + 1]; ++i) {
                    const auto [column, mass] = entry(i);
                    factors.tileElements[gather + (row - first) * width + column - first] = mass;
                }
            dense += width * width;
        } else {
            std::vector<std::vector<uint32_t>> depth;
            for (uint32_t row = first; row < end; ++row) {
                const uint32_t level = model.dofs[row].indices[3];
                if (depth.size() < level)
                    depth.resize(level);
                depth[level - 1].push_back(row);
            }
            sparseBlocks.push_back({Count(levels), Count(depth), first, width});
            for (const auto &level : depth) {
                levels.push_back({Count(sparseRows), Count(level)});
                for (const uint32_t row : level) {
                    const uint32_t start = Count(contributions);
                    for (uint32_t i = adjacency[row]; i < adjacency[row + 1]; ++i) {
                        const auto [column, mass] = entry(i);
                        if (column > row)
                            contributions.push_back({column, mass});
                    }
                    sparseRows.push_back({row, start, Count(contributions) - start});
                }
            }
        }
        first = end;
    }
    factors.sparseBlockCount = Count(sparseBlocks);
    factors.layout = {dense + (sparseBlocks.empty() ? 0 : massSize), dense, Count(factors.smallBlocks), 0};
    if (sparseBlocks.empty())
        return factors;
    const uint32_t levelOffset = 4 + 4 * Count(sparseBlocks);
    const uint32_t rowOffset = levelOffset + 2 * Count(levels);
    const uint32_t contributionOffset = rowOffset + 3 * Count(sparseRows);
    auto &topology = factors.sparseTopology;
    topology.reserve(contributionOffset + 2 * contributions.size());
    topology.insert(topology.end(), {levelOffset, rowOffset, contributionOffset, 0});
    const auto append = [&](const auto &records) {
        for (const auto &record : records)
            topology.insert(topology.end(), record.begin(), record.end());
    };
    append(sparseBlocks);
    append(levels);
    append(sparseRows);
    append(contributions);
    return factors;
}

void BeginModel(InxPhyGpuModel &model, std::size_t count)
{
    model.bodies.reserve(count + 1);
    model.bodies.emplace_back();
    model.bodies[0].hierarchy = {NoModelIndex, NoModelIndex, 0, NoModelIndex};
    model.bodies[0].subtree = {0, 1, NoModelIndex, 0};
    model.bodies[0].dofs[0] = NoModelIndex;
}

uint32_t AppendBody(InxPhyGpuModel &model, const ModelBodyDefinition &authored, uint32_t parent, uint32_t lastDof,
                    uint32_t &massSize, const ModelJointDefinition *joints, uint32_t jointCount)
{
    const uint32_t row = Count(model.bodies);
    if (authored.kinematic && (parent != 0 || jointCount != 0))
        throw std::invalid_argument("inxphygpu model kinematic body must be a jointless root");
    if (authored.editableStatic && (parent != 0 || authored.kinematic || jointCount != 0 || authored.mass != 0.0f))
        throw std::invalid_argument("inxphygpu model editable static body must be a massless, jointless root");
    ModelBody &body = model.bodies.emplace_back();
    body.hierarchy = {parent, jointCount == 0 ? NoModelIndex : Count(model.joints), jointCount,
                      authored.kinematic ? Count(model.initial.kinematicPoses) : NoModelIndex};
    body.subtree = {parent == 0 ? row : model.bodies[parent].subtree[0], 1, NoModelIndex, 0};
    body.pose = authored.pose;
    body.inertiaPose = authored.inertiaPose;
    body.inertiaMass = WithW(authored.principalInertia, authored.mass);
    body.subtreeMass = {authored.mass, authored.gravityCompensation, 0.0f, 0.0f};
    const uint32_t firstDof = Count(model.dofs);
    for (uint32_t i = 0; i < jointCount; ++i) {
        const auto &joint = joints[i];
        if (joint.type == ModelJointType::Free && (parent != 0 || jointCount != 1))
            throw std::invalid_argument("inxphygpu model free joint must be the root body's only joint");
        AppendJoint(model, joint, row, lastDof, massSize);
    }
    const uint32_t dofCount = Count(model.dofs) - firstDof;
    body.dofs = {dofCount == 0 ? NoModelIndex : firstDof, dofCount, 0, 0};
    if (authored.editableStatic) {
        model.initial.staticPoses.push_back(authored.pose);
        body.dofs[2] = Count(model.initial.staticPoses); // Zero denotes no editable static pose.
    }
    if (authored.kinematic)
        model.initial.kinematicPoses.push_back(authored.pose);
    return lastDof;
}

void AppendGeometry(InxPhyGpuModel &model, const ModelGeometryDefinition &geometry)
{
    const uint32_t body = geometry.body == NoModelIndex ? 0 : model.bodyRows.at(geometry.body);
    model.geometries.push_back(
        {{body, geometry.type, geometry.collisionType, geometry.collisionAffinity}, geometry.pose});
}

void CompleteModel(InxPhyGpuModel &model, uint32_t branches, uint32_t massSize)
{
    model.bodies[0].dofs[3] = Count(model.initial.staticPoses);
    for (uint32_t row = Count(model.bodies) - 1; row != 0; --row) {
        const auto &body = model.bodies[row];
        auto &parent = model.bodies[body.hierarchy[0]];
        parent.subtree[1] += body.subtree[1];
        parent.subtreeMass[0] += body.subtreeMass[0];
    }
    model.dimensions.state = {Count(model.initial.positions), Count(model.dofs), Count(model.bodies),
                              Count(model.joints)};
    model.dimensions.layout = {Count(model.geometries), Count(model.initial.kinematicPoses), branches, massSize};
}

// A free joint forms a six-row block with a packed lower triangle. Emit the
// generic walk's exact order: diagonal, ancestors, then descendants by row.
void BuildFreeMass(InxPhyGpuModel &model)
{
    const uint32_t dofs = Count(model.dofs);
    const uint32_t blocks = Count(model.joints);
    auto &adjacency = model.massAdjacency;
    // One offset per row plus a sentinel, then six (column, mass) entries per row.
    adjacency.resize(1ull + dofs + 12ull * dofs);
    auto &factors = model.massFactors;
    factors.smallBlocks.reserve(blocks);
    for (uint32_t block = 0; block < blocks; ++block) {
        const uint32_t first = 6 * block;
        factors.smallBlocks.push_back({first, 6, 36 * block, 0});
        for (uint32_t axis = 0; axis < 6; ++axis) {
            const auto row = first + axis;
            adjacency[row] = 6 * row;
            auto *out = adjacency.data() + dofs + 1 + 12ull * row;
            for (uint32_t slot = 0; slot < 6; ++slot) {
                const auto column = first + (slot <= axis ? axis - slot : slot);
                *out++ = column;
                *out++ = model.dofs[std::max(row, column)].indices[2] + std::min(row, column) - first;
            }
        }
    }
    adjacency[dofs] = 6 * dofs;
    factors.layout = {36 * blocks, 36 * blocks, blocks, 0};
}
} // namespace

InxPhyGpuRigidModelBuilder::InxPhyGpuRigidModelBuilder(std::size_t count, std::size_t freeBodies,
                                                       std::size_t kinematicBodies, std::size_t geometries)
{
    BeginModel(m_model, count);
    m_model.bodyRows.reserve(count);
    m_model.geometries.reserve(geometries);
    m_model.initial.staticPoses.reserve(count - freeBodies - kinematicBodies);
    m_model.initial.kinematicPoses.reserve(kinematicBodies);
    m_model.initial.positions.reserve(7 * freeBodies);
    m_model.dofs.reserve(6 * freeBodies);
    m_model.joints.reserve(freeBodies);
}

void InxPhyGpuRigidModelBuilder::AddBody(const ModelBodyDefinition &body, bool freeJoint)
{
    if (body.parent != NoModelIndex || !body.joints.empty())
        throw std::invalid_argument("inxphygpu rigid model requires independent body rows");
    constexpr ModelJointDefinition root{ModelJointType::Free};
    const auto row = Count(m_model.bodies);
    AppendBody(m_model, body, 0, NoModelIndex, m_massSize, &root, freeJoint ? 1u : 0u);
    m_model.bodies.back().subtree[2] = Count(m_model.bodyRows);
    m_model.bodyRows.push_back(row);
}

void InxPhyGpuRigidModelBuilder::AddGeometry(const ModelGeometryDefinition &geometry)
{
    AppendGeometry(m_model, geometry);
}

InxPhyGpuModel InxPhyGpuRigidModelBuilder::Finish()
{
    const auto count = Count(m_model.bodyRows);
    auto &branches = m_model.branches;
    branches.resize(2ull * count + 1);
    for (uint32_t i = 0; i < count; ++i) {
        branches[i] = i;
        branches[count + 1 + i] = i + 1;
    }
    branches[count] = count;
    BuildFreeMass(m_model);
    CompleteModel(m_model, count, m_massSize);
    return std::move(m_model);
}

InxPhyGpuModel BuildInxPhyGpuModel(const std::vector<ModelBodyDefinition> &bodies,
                                   const std::vector<ModelGeometryDefinition> &geometries)
{
    const uint32_t world = Count(bodies);
    std::vector<std::vector<uint32_t>> children(bodies.size() + 1);
    for (uint32_t body = 0; body < world; ++body) {
        const uint32_t parent = bodies[body].parent;
        if (parent != NoModelIndex && parent >= world)
            throw std::invalid_argument("inxphygpu model body parent is outside the model");
        children[parent == NoModelIndex ? world : parent].push_back(body);
    }

    InxPhyGpuModel model;
    BeginModel(model, bodies.size());
    model.bodyRows.resize(bodies.size());
    std::vector<uint32_t> pending(children[world].rbegin(), children[world].rend());
    std::vector<uint32_t> leaves;
    std::vector<uint32_t> ancestorDof{NoModelIndex};
    ancestorDof.reserve(bodies.size() + 1);
    uint32_t massSize = 0;
    while (!pending.empty()) {
        const uint32_t source = pending.back();
        pending.pop_back();
        const auto &authored = bodies[source];
        const uint32_t row = Count(model.bodies);
        model.bodyRows[source] = row;
        const uint32_t parent = authored.parent == NoModelIndex ? 0 : model.bodyRows[authored.parent];
        const auto lastDof = AppendBody(model, authored, parent, ancestorDof[parent], massSize, authored.joints.data(),
                                        Count(authored.joints));
        ancestorDof.push_back(lastDof);
        if (children[source].empty())
            leaves.push_back(row);
        pending.insert(pending.end(), children[source].rbegin(), children[source].rend());
    }
    if (model.bodies.size() != bodies.size() + 1)
        throw std::invalid_argument("inxphygpu model body hierarchy contains a cycle");
    model.geometries.reserve(geometries.size());
    for (const auto &geometry : geometries)
        AppendGeometry(model, geometry);
    BuildBranches(model, leaves);
    BuildMassAdjacency(model);
    model.massFactors = BuildMassFactors(model, massSize);
    CompleteModel(model, Count(leaves), massSize);
    return model;
}
} // namespace infernux::physics::inxphygpu
