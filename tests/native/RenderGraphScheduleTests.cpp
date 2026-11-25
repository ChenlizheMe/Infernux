#include <function/renderer/RenderGraphSchedule.h>

#include <cassert>
#include <iostream>

int main()
{
    using namespace infernux;
    RenderGraphIdentitySource identity;
    const GraphResourceHandle oldValue{identity.Current(), 0, 1};
    const GraphResourceHandle newValue{identity.Current(), 0, 2};
    const GraphResourceHandle output{identity.Current(), 1, 1};
    std::vector<GraphSchedulePass> passes(4);
    passes[0].writes = {oldValue};
    passes[1].reads = {{oldValue, false}};
    passes[1].writes = {newValue};
    passes[1].externalWrite = true;
    passes[2].reads = {{oldValue}};
    passes[2].writes = {output};
    passes[3].writes = {{identity.Current(), 2, 1}};
    const auto branch = CompileRenderGraphSchedule(passes, output);
    // A later-declared reader must see the old version before the same storage
    // is cleared, while an unreachable branch must never execute.
    assert((branch.order == std::vector<uint32_t>{0, 2, 1}));
    assert(branch.retention[3] == GraphPassRetention::Unreachable);

    passes[2].reads.clear();
    const auto clear = CompileRenderGraphSchedule(passes, newValue);
    assert((clear.order == std::vector<uint32_t>{1}));
    assert(clear.retention[0] == GraphPassRetention::Unreachable);
    passes[3].sideEffect = true;
    const auto sideEffect = CompileRenderGraphSchedule(passes, newValue);
    assert((sideEffect.order == std::vector<uint32_t>{1, 3}));

    const GraphResourceHandle latestValue{identity.Current(), 0, 3};
    std::vector<GraphSchedulePass> withDeadVersion(4);
    withDeadVersion[0].writes = {oldValue};
    withDeadVersion[1].writes = {newValue};
    withDeadVersion[2].writes = {latestValue};
    withDeadVersion[2].externalWrite = true;
    withDeadVersion[3].reads = {{oldValue}};
    withDeadVersion[3].writes = {output};
    const auto gap = CompileRenderGraphSchedule(withDeadVersion, output);
    assert((gap.order == std::vector<uint32_t>{0, 3, 2}));

    passes[2].reads = {{oldValue}};
    passes[0].reads = {{output}};
    const auto cycle = CompileRenderGraphSchedule(passes, output);
    assert(cycle.order.empty());
    assert((cycle.unresolved == std::vector<uint32_t>{0, 1, 2}));

    const GraphResourceHandle firstScratch{identity.Current(), 0, 1};
    const GraphResourceHandle secondScratch{identity.Current(), 1, 1};
    const GraphResourceHandle firstResult{identity.Current(), 2, 1};
    const GraphResourceHandle secondResult{identity.Current(), 3, 1};
    const GraphResourceHandle joined{identity.Current(), 4, 1};
    std::vector<GraphSchedulePass> independent(5);
    independent[0].writes = {firstScratch};
    independent[1].writes = {secondScratch};
    independent[2].reads = {{firstScratch}};
    independent[2].writes = {firstResult};
    independent[3].reads = {{secondScratch}};
    independent[3].writes = {secondResult};
    independent[4].reads = {{firstResult}, {secondResult}};
    independent[4].writes = {joined};
    const auto local = CompileRenderGraphSchedule(independent, joined);
    assert((local.order == std::vector<uint32_t>{0, 2, 1, 3, 4}));
    const auto lifetimes = FindRenderGraphLifetimes(independent, local.order, 5);
    assert(lifetimes[0].first == 0 && lifetimes[0].last == 1 && !lifetimes[0].firstUseReadsContents);
    assert(lifetimes[1].first == 2 && lifetimes[1].last == 3 && !lifetimes[1].firstUseReadsContents);
    const std::array<uint64_t, 5> rgba{1, 640, 360, 1, 3};
    const std::array<uint64_t, 5> depth{2, 640, 360, 1, 3};
    const auto owners = PlanRenderGraphTransientAllocations(
        {{1, lifetimes[1].first, lifetimes[1].last, rgba}, {0, lifetimes[0].first, lifetimes[0].last, rgba},
         {2, 3, 4, rgba}, {3, 4, 5, depth}}, 5);
    assert((owners == std::vector<uint32_t>{0, 0, 2, 3, 4}));
    const auto orderedOwners = PlanRenderGraphTransientAllocations(
        {{0, 0, 1, rgba}, {1, 1, 2, rgba}, {2, 3, 4, rgba}}, 3,
        [](uint32_t before, uint32_t after) { return before == 2 && after == 3; });
    assert((orderedOwners == std::vector<uint32_t>{0, 1, 1}));
    independent[2].queue = 1;
    const auto crossQueue = CompileRenderGraphSchedule(independent, joined);
    assert((crossQueue.order == std::vector<uint32_t>{0, 1, 2, 3, 4}));
    std::cout << "PASS shared graph schedule: version branches, clears, dead passes, side effects and cycles\n";
}
