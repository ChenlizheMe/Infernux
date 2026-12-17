// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "InxPhyGpuModel.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace infernux::physics::inxphygpu::detail
{
class StepBuilder;

struct AvbdReducedTopology
{
    std::vector<uint32_t> prefix;
    uint32_t words = 0;
    uint32_t jointCount = 0;
    uint32_t statusOffset = 0;
    uint32_t csrOffset = 0;
    uint32_t csrWorldStride = 0;
};

// Independent of the RHI so the actual model/layout contract can be tested on CPU.
// This consumes the original model.massAdjacency, never a compact mass-factor sentinel.
inline AvbdReducedTopology BuildAvbdReducedTopology(const InxPhyGpuModel &model, uint32_t worlds,
                                                    uint32_t columnCapacity)
{
    const uint32_t nv = model.dimensions.state[1];
    if (worlds == 0 || nv == 0 || model.dofs.size() != nv || model.joints.empty())
        throw std::invalid_argument("AVBD reduced layout requires worlds and nonempty generalized coordinates");
    const auto checked = [](uint64_t value) {
        if (value > UINT32_MAX)
            throw std::length_error("AVBD reduced topology exceeds the shader address range");
        return static_cast<uint32_t>(value);
    };
    const auto &adjacency = model.massAdjacency;
    if (adjacency.size() < uint64_t{nv} + 1 || adjacency[0] != 0 ||
        adjacency.size() != uint64_t{nv} + 1 + 2ull * adjacency[nv])
        throw std::invalid_argument("AVBD reduced layout requires the complete native mass adjacency");
    for (uint32_t row = 0; row < nv; ++row) {
        if (adjacency[row] > adjacency[row + 1] || adjacency[row + 1] > adjacency[nv])
            throw std::invalid_argument("AVBD reduced mass row offsets are not ordered");
        for (uint32_t i = adjacency[row]; i < adjacency[row + 1]; ++i) {
            const uint64_t at = uint64_t{nv} + 1 + 2ull * i;
            if (adjacency[at] >= nv || adjacency[at + 1] >= model.dimensions.layout[3])
                throw std::invalid_argument("AVBD reduced mass adjacency refers outside the model");
        }
    }
    uint32_t covered = 0;
    for (const auto &joint : model.joints) {
        const uint32_t kind = joint.indices[0];
        if (kind > static_cast<uint32_t>(ModelJointType::Hinge))
            throw std::invalid_argument("AVBD reduced layout has an unsupported joint coordinate chart");
        const uint32_t width = kind == static_cast<uint32_t>(ModelJointType::Free)   ? 6u
                               : kind == static_cast<uint32_t>(ModelJointType::Ball) ? 3u
                                                                                     : 1u;
        if (joint.indices[2] != covered || width > nv - covered)
            throw std::invalid_argument("AVBD reduced joint spans do not partition generalized coordinates");
        covered += width;
    }
    if (covered != nv)
        throw std::invalid_argument("AVBD reduced joint spans leave uncovered generalized coordinates");

    AvbdReducedTopology result;
    result.jointCount = checked(model.joints.size());
    constexpr uint32_t jointOffset = 8;
    const uint32_t massOffset = checked(uint64_t{jointOffset} + 4ull * result.jointCount);
    const uint32_t rootsOffset = checked(uint64_t{massOffset} + adjacency.size());
    const uint32_t ownersOffset = checked(uint64_t{rootsOffset} + result.jointCount);
    result.statusOffset = checked(uint64_t{ownersOffset} + nv);
    result.csrOffset = checked((uint64_t{result.statusOffset} + worlds + 3u) & ~uint64_t{3});
    result.csrWorldStride = checked(5ull * result.jointCount + columnCapacity);
    result.words = checked(uint64_t{result.csrOffset} + uint64_t{worlds} * result.csrWorldStride);
    result.prefix.resize(result.csrOffset);
    const std::array<uint32_t, 8> header{
        result.jointCount,     massOffset,       jointOffset, result.statusOffset,
        result.csrWorldStride, result.csrOffset, nv,          model.dimensions.layout[3]};
    std::copy(header.begin(), header.end(), result.prefix.begin());
    for (uint32_t joint = 0; joint < result.jointCount; ++joint) {
        std::copy(model.joints[joint].indices.begin(), model.joints[joint].indices.end(),
                  result.prefix.begin() + jointOffset + 4ull * joint);
        const uint32_t first = model.joints[joint].indices[2];
        const uint32_t end = joint + 1 < result.jointCount ? model.joints[joint + 1].indices[2] : nv;
        std::fill(result.prefix.begin() + ownersOffset + first, result.prefix.begin() + ownersOffset + end, joint);
    }
    std::copy(adjacency.begin(), adjacency.end(), result.prefix.begin() + massOffset);
    // The mass sparsity stays fixed when contacts change. Seed each GPU world
    // with these components and merge any additional constraint edges there.
    auto roots = result.prefix.begin() + rootsOffset;
    std::iota(roots, roots + result.jointCount, 0u);
    const auto rootOf = [roots](uint32_t joint) {
        while (roots[joint] != joint) {
            roots[joint] = roots[roots[joint]];
            joint = roots[joint];
        }
        return joint;
    };
    for (uint32_t dof = 0; dof < nv; ++dof) {
        const uint32_t owner = result.prefix[ownersOffset + dof];
        for (uint32_t i = adjacency[dof]; i < adjacency[dof + 1]; ++i) {
            const auto column = adjacency[uint64_t{nv} + 1 + 2ull * i];
            const auto other = result.prefix[ownersOffset + column];
            if (other == owner)
                continue;
            const auto a = rootOf(owner);
            const auto b = rootOf(other);
            roots[std::max(a, b)] = std::min(a, b);
        }
    }
    for (uint32_t joint = 0; joint < result.jointCount; ++joint)
        roots[joint] = rootOf(joint);
    return result;
}

inline std::vector<uint32_t> BuildAvbdReducedFactorTopology(const InxPhyGpuModel &model)
{
    const auto &factor = model.massFactors;
    constexpr uint32_t denseOffset = 6;
    constexpr uint32_t compactDiagonal = 0xfffffffeu;
    const uint32_t nv = model.dimensions.state[1];
    const uint64_t dofOffset = denseOffset + 4ull * (factor.smallBlocks.size() + factor.tiledBlocks.size());
    const uint64_t sparseOffset = dofOffset + 4ull * model.dimensions.state[1];
    const uint64_t ownersOffset = sparseOffset + factor.sparseTopology.size();
    if (ownersOffset + nv > UINT32_MAX)
        throw std::length_error("AVBD reduced factor topology exceeds the shader address range");
    std::vector<uint32_t> factorTopology{factor.layout[0],
                                         factor.layout[1],
                                         nv,
                                         static_cast<uint32_t>(dofOffset),
                                         static_cast<uint32_t>(sparseOffset),
                                         static_cast<uint32_t>(ownersOffset)};
    for (const auto &blocks : {&factor.smallBlocks, &factor.tiledBlocks})
        for (const auto &block : *blocks)
            factorTopology.insert(factorTopology.end(), block.begin(), block.end());
    for (const auto &dof : model.dofs)
        factorTopology.insert(factorTopology.end(), dof.indices.begin(), dof.indices.end());
    factorTopology.insert(factorTopology.end(), factor.sparseTopology.begin(), factor.sparseTopology.end());
    factorTopology.resize(ownersOffset + nv);
    const auto owners = factorTopology.begin() + ownersOffset;
    for (uint32_t record = denseOffset; record < dofOffset; record += 4) {
        const uint32_t first = factorTopology[record];
        const uint32_t width = factorTopology[record + 1];
        if (factorTopology[record + 2] == compactDiagonal) {
            // A compact record groups diagonal solves for dispatch only.
            std::iota(owners + first, owners + first + width, static_cast<uint32_t>(ownersOffset) + first);
        } else {
            std::fill_n(owners + first, width, record);
        }
    }
    for (uint32_t block = 0; block < factor.sparseBlockCount; ++block) {
        const uint32_t record = static_cast<uint32_t>(sparseOffset) + 4 + 4 * block;
        std::fill_n(owners + factorTopology[record + 2], factorTopology[record + 3], record);
    }
    return factorTopology;
}

struct AvbdReducedInputs
{
    uint32_t settings = NoModelIndex;
    uint32_t rows = NoModelIndex;
    uint32_t columns = NoModelIndex;
    uint32_t counts = NoModelIndex;
    uint32_t candidateCounts = NoModelIndex;
    uint32_t contactCounts = NoModelIndex;
    uint32_t narrowphaseStatus = NoModelIndex;
    uint32_t mass = NoModelIndex;
    uint32_t factors = NoModelIndex;
    uint32_t inverseDiagonal = NoModelIndex;
    uint32_t motion = NoModelIndex; // Two floats per generalized velocity coordinate.
    uint32_t rowState = NoModelIndex;
    uint32_t velocity = NoModelIndex;
    uint32_t smoothAcceleration = NoModelIndex;
    uint32_t acceleration = NoModelIndex;
    uint32_t stepStatus = NoModelIndex;     // Existing per-world rejection flags; initialized by the owner.
    uint32_t worldSelection = NoModelIndex; // NoModelIndex explicitly means all configured worlds.
    uint32_t columnCapacity = 0;
    uint32_t rowCapacity = 0;
};

struct AvbdReducedWork
{
    AvbdReducedInputs input;
    uint32_t topology = NoModelIndex;
    uint32_t options = NoModelIndex;
    uint32_t acceptedRows = NoModelIndex;
    uint32_t rowDispatch = NoModelIndex; // One uint4 indirect grid, maximum accepted rows across worlds.
    uint32_t factorTopology = NoModelIndex;
    uint32_t penalties = NoModelIndex;
    uint32_t selection = NoModelIndex;
    uint32_t joints = 0;
    uint32_t dofs = 0;
};

// Caller assembles current rows, then Begin, common AVBD row setup, and repeated
// (PrimalSweep, common dual update). Finish runs before the existing integration.
// acceptedRows is the common dual's worldRows input, including rejection markers.
AvbdReducedWork PrepareAvbdReducedWork(StepBuilder &builder, const InxPhyGpuModel &model,
                                       const AvbdReducedInputs &input);
void AppendAvbdReducedBegin(StepBuilder &builder, const AvbdReducedWork &work);
void AppendAvbdReducedPreparePenalties(StepBuilder &builder, const AvbdReducedWork &work);
void AppendAvbdReducedPrimalSweep(StepBuilder &builder, const AvbdReducedWork &work);
void AppendAvbdReducedFinish(StepBuilder &builder, const AvbdReducedWork &work);
} // namespace infernux::physics::inxphygpu::detail
