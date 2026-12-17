#include "RenderGraphSchedule.h"
#include "RenderGraphQueueOwnership.h"
#include "rhi/RhiTexture.h"

#include <algorithm>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <unordered_map>

namespace infernux
{
bool CompileRenderGraphSubmissions(const RenderGraphSchedule &schedule, size_t resourceCount,
                                   const std::vector<GraphSubmissionPass> &passes,
                                   const std::vector<GraphSchedulePass> *accesses, GraphRecordingRanges &ranges,
                                   rhi::SubmissionPlan &output, std::string &error)
{
    struct ResourceScope
    {
        uint32_t read = UINT32_MAX;
        uint32_t write = UINT32_MAX;
        uint32_t layoutPass = UINT32_MAX;
        rhi::TextureLayout layout = rhi::TextureLayout::Undefined;
    };
    std::vector<ResourceScope> resources(accesses ? resourceCount : 0);
    std::vector<uint32_t> firstPassForDeclaration(passes.size(), UINT32_MAX);
    std::vector<rhi::SubmissionWorkItem> work;
    work.reserve(schedule.order.size());
    ranges.byPass.assign(passes.size(), {});
    ranges.passAtPosition.resize(schedule.order.size());

    for (size_t begin = 0, end = 0; begin < schedule.order.size(); begin = end) {
        const auto id = schedule.order[begin];
        const auto &first = passes[id];
        auto &item = work.emplace_back();
        item.id = id;
        item.device = first.device;
        item.queue = first.queue;
        item.domain = first.domain;
        item.view = first.view;
        item.waitStages = first.waitStages;
        item.forceBatchBoundary = first.forceBatchBoundary;
        item.diagnosticName = first.name;

        for (end = begin; end < schedule.order.size(); ++end) {
            const auto node = schedule.order[end];
            const auto &next = passes[node];
            if (end > begin &&
                (!accesses || first.computeScope == UINT32_MAX || first.computeScope != next.computeScope ||
                 first.device != next.device || first.queue != next.queue || first.domain != next.domain ||
                 first.view != next.view || next.forceBatchBoundary))
                break;
            if (accesses && first.computeScope != UINT32_MAX) {
                const auto &use = (*accesses)[node];
                const bool needsBoundary =
                    std::any_of(use.reads.begin(), use.reads.end(),
                                [&](const auto &read) {
                                    const auto &state = resources[read.resource.id];
                                    return state.write == id || (read.layout != rhi::TextureLayout::Undefined &&
                                                                 state.layoutPass == id && state.layout != read.layout);
                                }) ||
                    std::any_of(use.writes.begin(), use.writes.end(), [&](const auto &write) {
                        const auto &state = resources[write.resource.id];
                        return state.read == id || state.write == id;
                    });
                if (needsBoundary)
                    break;
                for (const auto &read : use.reads) {
                    auto &state = resources[read.resource.id];
                    state.read = id;
                    if (read.layout != rhi::TextureLayout::Undefined) {
                        state.layoutPass = id;
                        state.layout = read.layout;
                    }
                }
                for (const auto &write : use.writes)
                    resources[write.resource.id].write = id;
            }
            firstPassForDeclaration[node] = id;
            ranges.passAtPosition[end] = id;
            item.waitStages = item.waitStages | next.waitStages;
            for (const auto dependency : schedule.dependencies[node]) {
                const auto predecessor = firstPassForDeclaration[dependency];
                if (predecessor != id)
                    item.dependencies.push_back(predecessor);
            }
        }
        auto &dependencies = item.dependencies;
        std::sort(dependencies.begin(), dependencies.end());
        dependencies.erase(std::unique(dependencies.begin(), dependencies.end()), dependencies.end());
        ranges.byPass[id] = {begin, end};
    }
    return rhi::BuildSubmissionPlan(work, output, error);
}

void SummarizeRenderGraphAccesses(const std::vector<GraphSchedulePass> &passes, const RenderGraphSchedule &schedule,
                                  const rhi::SubmissionPlan &plan, const GraphRecordingRanges &ranges,
                                  size_t resourceCount, std::vector<GraphResourceAccessSummary> &summary)
{
    using Usage = GraphResourceUsage;
    using Texture = rhi::TextureUsageFlags;
    summary.assign(resourceCount, {});
    for (const auto &batch : plan.batches) {
        const auto queue = static_cast<size_t>(batch.queue);
        for (const auto pass : batch.workItems) {
            const auto range = ranges.byPass[pass];
            for (auto position = range.begin; position < range.end; ++position) {
                passes[schedule.order[position]].VisitAccesses([&](const auto &use, bool writes) {
                    auto &resource = summary[use.resource.id];
                    resource.written |= writes;
                    if (use.access != rhi::Access::None) {
                        resource.stages = resource.stages | use.stages;
                        resource.queueStages[queue] = resource.queueStages[queue] | use.stages;
                    }
                    auto &usage = resource.textureUsage;
                    if ((use.usage & Usage::Storage) != Usage::None)
                        usage = usage | Texture::Storage;
                    if ((use.usage & Usage::Transfer) != Usage::None)
                        usage = usage | (writes ? Texture::TransferDestination : Texture::TransferSource);
                    if (!writes && (use.usage & Usage::ShaderRead) != Usage::None)
                        usage = usage | Texture::Sampled;
                });
            }
        }
    }
}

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
        for (const auto &write : passes[id].writes)
            producers.emplace(write.resource, id);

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
        else if (passes[id].HasExternalWrite())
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
        for (const auto &write : passes[id].writes)
            liveVersions[storage(write.resource)].emplace_back(write.resource.version, id);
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
        const bool ordered = passes[id].sideEffect || passes[id].HasExternalWrite();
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
                if (localityRegion[next] != localityRegion[id] || localityRegion[next] != localityRegion[previous] ||
                    passes[next].queue != passes[id].queue || passes[next].queue != passes[previous].queue ||
                    ready.find(next) == ready.end())
                    continue;
                const auto &reads = passes[next].reads;
                const auto &writes = passes[previous].writes;
                if (std::any_of(reads.begin(), reads.end(), [&](const auto &read) {
                        return read.retainProducer && std::any_of(writes.begin(), writes.end(), [&](const auto &write) {
                                   return write.resource == read.resource;
                               });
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

namespace
{
std::vector<GraphResourceLifetime> FindLifetimes(const std::vector<GraphSchedulePass> &passes,
                                                 const std::vector<uint32_t> &order, size_t resourceCount,
                                                 std::vector<std::pair<uint32_t, uint32_t>> *uses)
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
            if (uses)
                uses->emplace_back(position, resource.id);
        };
        for (const auto &read : pass.reads)
            if (read.retainProducer)
                touch(read.resource, true);
        for (const auto &write : pass.writes)
            touch(write.resource, false);
    }
    return lifetimes;
}
} // namespace

std::vector<GraphResourceLifetime> FindRenderGraphLifetimes(const std::vector<GraphSchedulePass> &passes,
                                                            const std::vector<uint32_t> &order, size_t resourceCount)
{
    return FindLifetimes(passes, order, resourceCount, nullptr);
}

const RenderGraphStructure &
RenderGraphStructureCompiler::Compile(const std::vector<GraphSchedulePass> &passes, GraphResourceHandle output,
                                      size_t resourceCount,
                                      const std::vector<std::pair<uint32_t, uint32_t>> &explicitDependencies)
{
    std::vector<uint64_t> signature{resourceCount, passes.size()};
    signature.reserve(4 + passes.size() * 12 + explicitDependencies.size());
    std::vector<RenderGraphScopeId> scopes;
    const auto appendResource = [&](GraphResourceHandle resource) {
        // Scope equality determines version dependencies. The numeric scope
        // changes when a view rebuilds even if every dependency stays the same.
        const auto scope = std::find(scopes.begin(), scopes.end(), resource.scope);
        signature.push_back(static_cast<size_t>(scope - scopes.begin()));
        if (scope == scopes.end())
            scopes.push_back(resource.scope);
        signature.push_back(static_cast<uint64_t>(resource.id) << 32 | resource.version);
    };
    appendResource(output);
    for (const auto &pass : passes) {
        signature.push_back(static_cast<uint64_t>(pass.queue) << 2 | (pass.HasExternalWrite() ? 2u : 0u) |
                            (pass.sideEffect ? 1u : 0u));
        signature.push_back(pass.reads.size());
        for (const auto &read : pass.reads) {
            appendResource(read.resource);
            signature.push_back(read.retainProducer);
        }
        signature.push_back(pass.writes.size());
        for (const auto &write : pass.writes)
            appendResource(write.resource);
    }
    for (const auto &[later, earlier] : explicitDependencies)
        signature.push_back(static_cast<uint64_t>(later) << 32 | earlier);

    const auto cached =
        std::find_if(m_cache.begin(), m_cache.end(), [&](const auto &entry) { return entry.signature == signature; });
    if (cached != m_cache.end()) {
        ++m_hits;
        m_result = cached->result;
        return *m_result;
    }

    ++m_misses;
    auto result = std::make_shared<RenderGraphStructure>();
    result->schedule = CompileRenderGraphSchedule(passes, output, explicitDependencies);
    if (result->schedule.unresolved.empty()) {
        result->lifetimes = FindLifetimes(passes, result->schedule.order, resourceCount, &result->resourceUses);
        result->queues.reserve(passes.size());
        for (const auto &pass : passes)
            result->queues.push_back(static_cast<rhi::QueueRole>(pass.queue));
        constexpr size_t cacheCapacity = 8;
        if (m_cache.size() == cacheCapacity)
            m_cache.erase(m_cache.begin());
        m_cache.push_back({std::move(signature), result});
    }
    m_result = std::move(result);
    return *m_result;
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

std::vector<uint32_t> PlanRenderGraphTransientStorage(const RenderGraphStructure &structure,
                                                      const GraphQueueTopology &topology,
                                                      const GraphRecordingRanges &ranges,
                                                      const std::vector<GraphTransientStorage> &storage)
{
    const auto resourceCount = structure.lifetimes.size();
    if (storage.empty())
        return PlanRenderGraphTransientAllocations({}, resourceCount);

    GraphQueueLifetimeOrder queues(structure.schedule, structure.queues, topology, resourceCount);
    for (const auto &[position, resource] : structure.resourceUses)
        queues.RecordUse(position, resource);

    std::vector<GraphTransientAllocation> candidates;
    candidates.reserve(storage.size());
    for (const auto &entry : storage) {
        if (!entry.allowAliasing)
            continue;
        const auto resource = entry.resource;
        const auto &description = entry.description;
        const auto &lifetime = structure.lifetimes[resource];
        if (lifetime.first == UINT32_MAX || lifetime.firstUseReadsContents || !queues.EndsAt(resource, lifetime.last))
            continue;
        std::array<uint64_t, 5> allocationClass;
        if (const auto *image = std::get_if<rhi::TextureDesc>(&description)) {
            if (image->dimension != rhi::TextureDimension::Texture2D || image->mipLevels != 1 ||
                image->depthOrLayers != 1 || image->cubeCompatible || image->mutableFormat)
                continue;
            allocationClass = rhi::Texture2DAliasClass(*image);
        } else {
            const auto &buffer = std::get<rhi::BufferDesc>(description);
            if (buffer.memory != rhi::BufferMemory::DeviceLocal || buffer.initialDataBytes)
                continue;
            allocationClass = {UINT64_MAX, buffer.byteSize, uint64_t(buffer.usage), uint64_t(buffer.queueAccess), 0};
        }
        candidates.push_back({resource, lifetime.first, lifetime.last, allocationClass});
    }
    const auto &group = ranges.passAtPosition;
    return PlanRenderGraphTransientAllocations(
        std::move(candidates), resourceCount, [&](uint32_t before, uint32_t after) {
            return group[before] != group[after] && queues.Precedes(before, after);
        });
}

GraphTransientPlan CompileRenderGraphTransientStorage(const RenderGraphStructure &structure,
                                                      const GraphQueueTopology &topology,
                                                      const GraphRecordingRanges &ranges,
                                                      const std::vector<GraphTransientStorage> &storage)
{
    GraphTransientPlan plan{PlanRenderGraphTransientStorage(structure, topology, ranges, storage), {}};
    for (const auto &entry : storage)
        if (entry.resident)
            plan.owners[entry.resource] = entry.resource;
    for (const auto &entry : storage) {
        const auto id = entry.resource;
        if (!entry.resident && plan.owners[id] == id &&
            (entry.keepWithoutPass || structure.lifetimes[id].first != UINT32_MAX))
            plan.allocations.push_back(entry);
    }
    return plan;
}

} // namespace infernux
