#include "RenderGraphSchedule.h"

#include <algorithm>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <unordered_map>

namespace infernux
{

RenderGraphSchedule CompileRenderGraphSchedule(const std::vector<GraphSchedulePass> &passes, GraphResourceHandle output,
                                               const std::vector<std::pair<uint32_t, uint32_t>> &explicitDependencies)
{
    RenderGraphSchedule result;
    const auto count = static_cast<uint32_t>(passes.size());
    result.dependencies.resize(count);
    result.retention.resize(count, GraphPassRetention::Unreachable);
    result.references.resize(count);
    std::unordered_map<GraphResourceHandle, uint32_t, GraphResourceHandleHash> producers;
    for (uint32_t id = 0; id < count; ++id)
        for (const auto write : passes[id].writes)
            producers.emplace(write, id);

    std::queue<uint32_t> retained;
    const auto retain = [&](uint32_t id, GraphPassRetention reason) {
        if (result.retention[id] == GraphPassRetention::Unreachable) {
            result.retention[id] = reason;
            retained.push(id);
        } else if (reason == GraphPassRetention::GraphOutput)
            result.retention[id] = reason;
        ++result.references[id];
    };
    const auto root = producers.find(output);
    if (root != producers.end())
        retain(root->second, GraphPassRetention::GraphOutput);
    for (uint32_t id = 0; id < count; ++id) {
        if (passes[id].sideEffect)
            retain(id, GraphPassRetention::SideEffect);
        else if (passes[id].externalWrite)
            retain(id, GraphPassRetention::ExternalWrite);
    }
    while (!retained.empty()) {
        const auto id = retained.front();
        retained.pop();
        for (const auto &read : passes[id].reads) {
            const auto producer = producers.find(read.resource);
            if (read.retainProducer && producer != producers.end() && producer->second != id)
                retain(producer->second, GraphPassRetention::Dependency);
        }
    }

    const auto active = [&](uint32_t id) { return result.retention[id] != GraphPassRetention::Unreachable; };
    using VersionWriter = std::pair<uint32_t, uint32_t>;
    std::unordered_map<GraphResourceHandle, std::vector<VersionWriter>, GraphResourceHandleHash> liveVersions;
    std::unordered_map<GraphResourceHandle, std::vector<uint32_t>, GraphResourceHandleHash> readers;
    const auto storage = [](GraphResourceHandle handle) {
        handle.version = 0;
        return handle;
    };
    uint32_t activeCount = 0;
    for (uint32_t id = 0; id < count; ++id) {
        if (!active(id))
            continue;
        ++activeCount;
        for (const auto write : passes[id].writes)
            liveVersions[storage(write)].emplace_back(write.version, id);
        for (const auto &read : passes[id].reads) {
            readers[read.resource].push_back(id);
            const auto producer = producers.find(read.resource);
            if (producer != producers.end() && producer->second != id && active(producer->second))
                result.dependencies[id].push_back(producer->second);
        }
    }
    for (auto &[resource, writes] : liveVersions) {
        std::sort(writes.begin(), writes.end());
        for (size_t index = 1; index < writes.size(); ++index)
            if (writes[index - 1].second != writes[index].second)
                result.dependencies[writes[index].second].push_back(writes[index - 1].second);
    }
    for (const auto &[version, users] : readers) {
        const auto found = liveVersions.find(storage(version));
        if (found == liveVersions.end())
            continue;
        const auto &writes = found->second;
        const auto writer = std::upper_bound(writes.begin(), writes.end(), VersionWriter{version.version, UINT32_MAX});
        if (writer == writes.end())
            continue;
        for (const auto user : users)
            if (user != writer->second)
                result.dependencies[writer->second].push_back(user);
    }
    for (const auto &[later, earlier] : explicitDependencies)
        if (active(later) && active(earlier))
            result.dependencies[later].push_back(earlier);

    std::vector<std::vector<uint32_t>> successors(count);
    std::vector<uint32_t> remaining(count);
    std::vector<uint32_t> localityRegion(count);
    uint32_t region = 0;
    std::set<uint32_t> ready;
    for (uint32_t id = 0; id < count; ++id) {
        auto &dependencies = result.dependencies[id];
        std::sort(dependencies.begin(), dependencies.end());
        dependencies.erase(std::unique(dependencies.begin(), dependencies.end()), dependencies.end());
        remaining[id] = static_cast<uint32_t>(dependencies.size());
        for (const auto dependency : dependencies)
            successors[dependency].push_back(id);
        if (!active(id))
            continue;
        const bool ordered = passes[id].sideEffect || passes[id].externalWrite;
        if (ordered)
            ++region;
        localityRegion[id] = region;
        if (ordered)
            ++region;
        if (remaining[id] == 0)
            ready.insert(id);
    }
    while (!ready.empty()) {
        auto id = *ready.begin();
        if (!result.order.empty()) {
            const auto previous = result.order.back();
            // Finish a ready producer/consumer chain while its data is hot.
            // Keep declaration priority across queues and observable writes.
            for (const auto next : successors[previous]) {
                if (localityRegion[next] != localityRegion[id] ||
                    localityRegion[next] != localityRegion[previous] || passes[next].queue != passes[id].queue ||
                    passes[next].queue != passes[previous].queue || ready.find(next) == ready.end())
                    continue;
                const auto &reads = passes[next].reads;
                const auto &writes = passes[previous].writes;
                if (std::any_of(reads.begin(), reads.end(), [&](const auto &read) {
                        return read.retainProducer && std::find(writes.begin(), writes.end(), read.resource) != writes.end();
                    })) {
                    id = next;
                    break;
                }
            }
        }
        ready.erase(id);
        result.order.push_back(id);
        for (const auto next : successors[id])
            if (--remaining[next] == 0)
                ready.insert(next);
    }
    if (result.order.size() != activeCount) {
        result.order.clear();
        for (uint32_t id = 0; id < count; ++id)
            if (active(id) && remaining[id] != 0)
                result.unresolved.push_back(id);
    }
    return result;
}

std::vector<GraphResourceLifetime> FindRenderGraphLifetimes(const std::vector<GraphSchedulePass> &passes,
                                                         const std::vector<uint32_t> &order, size_t resourceCount)
{
    std::vector<GraphResourceLifetime> lifetimes(resourceCount);
    for (uint32_t position = 0; position < order.size(); ++position) {
        const auto &pass = passes[order[position]];
        const auto touch = [&](GraphResourceHandle resource, bool reads) {
            auto &lifetime = lifetimes[resource.id];
            if (lifetime.first == UINT32_MAX)
                lifetime.first = position;
            lifetime.last = position;
            lifetime.firstUseReadsContents |= reads && lifetime.first == position;
        };
        for (const auto &read : pass.reads)
            if (read.retainProducer)
                touch(read.resource, true);
        for (const auto write : pass.writes)
            touch(write, false);
    }
    return lifetimes;
}

std::vector<uint32_t> PlanRenderGraphTransientAllocations(std::vector<GraphTransientAllocation> candidates,
                                                          size_t resourceCount,
                                                          const std::function<bool(uint32_t, uint32_t)> &ordered)
{
    std::vector<uint32_t> owners(resourceCount);
    std::iota(owners.begin(), owners.end(), 0u);
    std::sort(candidates.begin(), candidates.end(), [](const auto &a, const auto &b) {
        return std::pair{a.first, a.resource} < std::pair{b.first, b.resource};
    });
    using Slot = std::pair<uint32_t, uint32_t>; // last pass, allocation owner
    std::map<std::array<uint64_t, 5>, std::priority_queue<Slot, std::vector<Slot>, std::greater<Slot>>> slots;
    std::vector<Slot> unordered;
    for (const auto &candidate : candidates) {
        auto &compatible = slots[candidate.allocationClass];
        while (!compatible.empty() && compatible.top().first < candidate.first) {
            const auto slot = compatible.top();
            compatible.pop();
            if (!ordered || ordered(slot.first, candidate.first)) {
                owners[candidate.resource] = slot.second;
                break;
            }
            unordered.push_back(slot);
        }
        for (const auto &slot : unordered)
            compatible.push(slot);
        unordered.clear();
        compatible.emplace(candidate.last, owners[candidate.resource]);
    }
    return owners;
}

} // namespace infernux
