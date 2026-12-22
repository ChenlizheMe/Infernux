// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "InxPhyGpuAvbdReduced.h"
#include "InxPhyGpuStepBuilder.h"

namespace infernux::physics::inxphygpu::detail
{
namespace
{
void SplitReducedGrid(ComputeWorkDispatch &dispatch)
{
    constexpr uint32_t limit = 65535;
    dispatch.groupCountZ = dispatch.groupCountX / limit + (dispatch.groupCountX % limit != 0);
    dispatch.groupCountX = std::min(dispatch.groupCountX, limit);
}
} // namespace

AvbdReducedWork PrepareAvbdReducedWork(StepBuilder &builder, const InxPhyGpuModel &model,
                                       const AvbdReducedInputs &input)
{
    for (const auto slot :
         {input.settings, input.rows, input.columns, input.counts, input.candidateCounts, input.contactCounts,
          input.narrowphaseStatus, input.mass, input.motion, input.rowState, input.velocity, input.smoothAcceleration,
          input.acceleration, input.stepStatus, input.factors, input.inverseDiagonal})
        if (slot == NoModelIndex)
            throw std::invalid_argument("AVBD reduced work is missing a required step buffer");
    const auto image = BuildAvbdReducedTopology(model, builder.worlds, input.columnCapacity);
    AvbdReducedWork result;
    result.input = input;
    result.joints = image.jointCount;
    result.dofs = model.dimensions.state[1];
    result.topology = builder.Slot(image.words);
    builder.ports.push_back({"avbdReducedTopology", builder.Range(result.topology), true});
    const auto prefix = builder.Shared("avbdReducedTopologyPrefix", image.prefix);
    auto initialize = builder.Dispatch("state_snapshot", "initialize_prefixed_scratch", image.words,
                                       {{5, result.topology, W, true}, {9, prefix, R}});
    LinearGrid(initialize);
    builder.initialize.push_back(std::move(initialize));
    const ModelWords options{0u, model.dimensions.layout[3], 0u, 0u};
    result.options = builder.Seed("avbdReducedDispatch", 4, options.data(), 1, BufferUsageFlags::Uniform);
    result.acceptedRows = builder.Slot(builder.worlds);
    result.rowDispatch = builder.Zero("avbdReducedRowDispatch", 4, BufferUsageFlags::Indirect);
    const auto factorTopology = BuildAvbdReducedFactorTopology(model);
    result.factorTopology = builder.Shared("avbdReducedFactorTopology", factorTopology);
    constexpr uint64_t penaltyWorkers = 32;
    result.penalties =
        builder.Zero("avbdReducedPenalties",
                     uint64_t{builder.worlds} * ((1 + penaltyWorkers) * uint64_t{result.dofs} + input.rowCapacity));
    result.selection = input.worldSelection;
    if (result.selection == NoModelIndex) {
        constexpr uint32_t enabled = 1;
        result.selection = builder.Seed("avbdReducedAllWorlds", 1, &enabled, builder.worlds);
    }
    return result;
}

void AppendAvbdReducedBegin(StepBuilder &b, const AvbdReducedWork &w)
{
    const auto &i = w.input;
    auto seed =
        b.Bind("contact_avbd_reduced_primal", "avbd_reduced_seed", w.dofs,
               std::array{Use{0, i.settings, R}, Use{4, i.motion, W}, Use{6, w.topology, RW}, Use{8, i.velocity, R},
                          Use{9, i.smoothAcceleration, R}, Use{13, w.acceptedRows, W, true}, Use{14, w.rowDispatch, W},
                          Use{FixedWorldBinding, w.selection, R}});
    SplitReducedGrid(seed);
    b.dispatches.push_back(std::move(seed));
    b.dispatches.push_back(
        b.Bind("contact_avbd_reduced_graph", "avbd_reduced_check_step", 1,
               std::array{Use{0, i.settings, R}, Use{6, w.topology, RW}, Use{7, i.counts, R}, Use{12, i.stepStatus, RW},
                          Use{14, w.rowDispatch, RW}, Use{15, i.candidateCounts, R}, Use{16, i.contactCounts, R},
                          Use{17, i.narrowphaseStatus, R}}));
    const std::array gather{Use{0, i.settings, R}, Use{1, i.rows, R}, Use{2, i.columns, R}, Use{6, w.topology, RW},
                            Use{7, i.counts, R}};
    const ComputeWorkRange rowGrid{w.rowDispatch, 0, ComputeIndirectArguments::ByteSize};
    auto count = b.Bind("contact_avbd_reduced_graph", "avbd_reduced_count_incidence", 1, gather);
    count.indirectArguments = rowGrid;
    b.dispatches.push_back(std::move(count));
    b.dispatches.push_back(b.Bind("contact_avbd_reduced_graph", "avbd_reduced_prefix_incidence", 1,
                                  std::array{Use{0, i.settings, R}, Use{6, w.topology, RW}, Use{7, i.counts, R},
                                             Use{12, i.stepStatus, R}, Use{13, w.acceptedRows, W}}));
    auto scatter = b.Bind("contact_avbd_reduced_graph", "avbd_reduced_scatter_incidence", 1, gather);
    scatter.indirectArguments = rowGrid;
    b.dispatches.push_back(std::move(scatter));
    auto sort = b.Bind("contact_avbd_reduced_graph", "avbd_reduced_sort_incidence", w.joints,
                       std::array{Use{0, i.settings, R}, Use{6, w.topology, RW}});
    SplitReducedGrid(sort);
    b.dispatches.push_back(std::move(sort));
}

void AppendAvbdReducedPreparePenalties(StepBuilder &b, const AvbdReducedWork &w)
{
    const auto &i = w.input;
    b.dispatches.push_back(b.Bind("contact_avbd_reduced_mass", "avbd_reduced_prepare_penalties", 1,
                                  std::array{Use{0, i.settings, R}, Use{1, w.acceptedRows, R}, Use{2, i.rows, R},
                                             Use{3, i.columns, R}, Use{4, w.factorTopology, R}, Use{5, i.factors, R},
                                             Use{6, i.inverseDiagonal, R}, Use{7, w.penalties, RW}}));
}

void AppendAvbdReducedPrimalSweep(StepBuilder &b, const AvbdReducedWork &w)
{
    const auto &i = w.input;
    auto solve = b.Bind("contact_avbd_reduced_primal", "avbd_reduced_solve_islands", w.joints,
                        std::array{Use{0, i.settings, R}, Use{1, i.rows, R}, Use{2, i.columns, R}, Use{3, i.mass, R},
                                   Use{4, i.motion, RW}, Use{5, i.rowState, R}, Use{6, w.topology, RW},
                                   Use{10, w.options, R}, Use{13, w.acceptedRows, W}});
    SplitReducedGrid(solve);
    b.dispatches.push_back(std::move(solve));
}

void AppendAvbdReducedFinish(StepBuilder &b, const AvbdReducedWork &w)
{
    const auto &i = w.input;
    b.dispatches.push_back(b.Bind("contact_avbd_reduced_graph", "avbd_reduced_publish_status", 1,
                                  std::array{Use{0, i.settings, R}, Use{6, w.topology, R}, Use{12, i.stepStatus, RW},
                                             Use{13, w.acceptedRows, RW}}));
    auto finish = b.Bind("contact_avbd_reduced_primal", "avbd_reduced_finalize", w.dofs,
                         std::array{Use{0, i.settings, R}, Use{4, i.motion, R}, Use{6, w.topology, R},
                                    Use{8, i.velocity, R}, Use{11, i.acceleration, W}});
    SplitReducedGrid(finish);
    b.dispatches.push_back(std::move(finish));
}
} // namespace infernux::physics::inxphygpu::detail
