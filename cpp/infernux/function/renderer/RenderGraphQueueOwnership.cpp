#include "RenderGraphQueueOwnership.h"
#include "RenderGraphSchedule.h"
#include "rhi/RhiTexture.h"

#include <algorithm>
#include <stdexcept>

namespace infernux
{

GraphQueueLifetimeOrder::GraphQueueLifetimeOrder(const RenderGraphSchedule &schedule,
                                                 const std::vector<rhi::QueueRole> &queues,
                                                 const GraphQueueTopology &topology, size_t resourceCount)
    : m_passClocks(schedule.order.size()), m_resourceClocks(resourceCount), m_passLanes(schedule.order.size())
{
    Clock lanes{};
    for (uint32_t role = 0; role < QueueCount; ++role) {
        lanes[role] = role;
        if (!topology[role].IsValid())
            continue;
        for (uint32_t previous = 0; previous < role; ++previous) {
            if (topology[role] == topology[previous]) {
                lanes[role] = lanes[previous];
                break;
            }
        }
    }

    // A coordinate is the latest pass known to have completed on that lane.
    Clock lastOnLane{};
    std::vector<uint32_t> positions(queues.size());
    for (uint32_t position = 0; position < schedule.order.size(); ++position) {
        const auto pass = schedule.order[position];
        const auto lane = lanes[static_cast<size_t>(queues[pass])];
        auto &clock = m_passClocks[position];
        if (lastOnLane[lane])
            clock = m_passClocks[lastOnLane[lane] - 1];
        for (const auto dependency : schedule.dependencies[pass]) {
            const auto &earlier = m_passClocks[positions[dependency]];
            for (size_t index = 0; index < QueueCount; ++index)
                clock[index] = std::max(clock[index], earlier[index]);
        }
        clock[lane] = lastOnLane[lane] = position + 1;
        m_passLanes[position] = lane;
        positions[pass] = position;
    }
}

void GraphQueueLifetimeOrder::RecordUse(uint32_t position, uint32_t resource) noexcept
{
    m_resourceClocks[resource][m_passLanes[position]] = position + 1;
}

bool GraphQueueLifetimeOrder::EndsAt(uint32_t resource, uint32_t position) const noexcept
{
    const auto &uses = m_resourceClocks[resource];
    const auto &clock = m_passClocks[position];
    return std::equal(uses.begin(), uses.end(), clock.begin(), std::less_equal<uint32_t>{});
}

bool GraphQueueLifetimeOrder::Precedes(uint32_t before, uint32_t after) const noexcept
{
    return before < after && m_passClocks[after][m_passLanes[before]] > before;
}

namespace
{

bool ChangesLane(const GraphResourceState &state, GraphQueueBinding target) noexcept
{
    return state.queueFamily != UINT32_MAX && state.nativeQueueLane != UINT32_MAX &&
           target.IsValid() && state.nativeQueueLane != target.lane;
}

bool HasReadVisibility(const GraphResourceState &state, rhi::Access access, rhi::PipelineStage stages) noexcept
{
    if ((state.visibleReadStages & stages) != stages)
        return false;
    if (stages == rhi::PipelineStage::None)
        return access == rhi::Access::None;
    uint32_t remaining = static_cast<uint32_t>(stages);
    for (size_t stage = 0; remaining; ++stage, remaining >>= 1u)
        if ((remaining & 1u) && (state.visibleReadAccessByStage[stage] & access) != access)
            return false;
    return true;
}

void AddReadVisibility(GraphResourceState &state, rhi::Access access, rhi::PipelineStage stages) noexcept
{
    state.visibleReadStages = state.visibleReadStages | stages;
    uint32_t remaining = static_cast<uint32_t>(stages);
    for (size_t stage = 0; remaining; ++stage, remaining >>= 1u)
        if (remaining & 1u)
            state.visibleReadAccessByStage[stage] = state.visibleReadAccessByStage[stage] | access;
}

void AddBatchWait(rhi::SubmissionBatch &batch, uint32_t source, rhi::PipelineStage stages)
{
    const auto existing = std::find_if(batch.waitsFor.begin(), batch.waitsFor.end(), [&](const auto &wait) {
        return wait.sourceBatch == source;
    });
    if (existing == batch.waitsFor.end())
        batch.waitsFor.push_back({source, stages});
    else
        existing->waitStages = existing->waitStages | stages;
}

struct FirstAccess
{
    uint32_t pass = UINT32_MAX;
    rhi::QueueRole queue = rhi::QueueRole::Count;
    rhi::TextureLayout layout = rhi::TextureLayout::Undefined;
    bool writesImage = false;
    bool usesMultipleLanes = false;
};

struct GraphQueueAccessScope
{
    rhi::Access sourceAccess;
    rhi::Access destinationAccess;
    rhi::PipelineStage sourceStages;
    rhi::PipelineStage destinationStages;
    rhi::QueueFamilyOwnership ownership;
    bool changesLane;
};

GraphQueueAccessScope ResolveGraphQueueAccessScope(const GraphResourceState &previous,
                                                   const GraphQueueResourceAccess &access, GraphQueueBinding target,
                                                   bool transferOwnership) noexcept
{
    using rhi::Access;
    using rhi::PipelineStage;
    const bool laneChange = ChangesLane(previous, target);
    const bool ownership = transferOwnership && laneChange && previous.queueFamily != target.family;
    GraphQueueAccessScope result{previous.accessMask, access.access, previous.stages, access.stages, {}, laneChange};
    if (ownership)
        result.ownership = {previous.queueFamily, target.family};
    if (access.present) {
        // Presentation is ordered by the producer's render-finished signal.
        result.destinationAccess = Access::None;
        result.destinationStages = PipelineStage::Bottom;
    } else if (laneChange) {
        // The consumer's acquire must follow its semaphore wait, including a
        // memory dependency between distinct queues of the same family.
        result.sourceAccess = Access::None;
        result.sourceStages = ownership ? PipelineStage::Top : result.destinationStages;
    }
    if (result.sourceStages == PipelineStage::None)
        result.sourceStages = PipelineStage::Top;
    if (result.destinationStages == PipelineStage::None)
        result.destinationStages = PipelineStage::AllCommands;
    return result;
}

void FlushBarriers(const rhi::CommandEncoder &commands, GraphQueueBarrierStorage &scratch,
                   rhi::PipelineStage waitForLocalWork = rhi::PipelineStage::None)
{
    commands.TransitionResources({scratch.images.data(), static_cast<uint32_t>(scratch.images.size()),
                                  scratch.buffers.data(), static_cast<uint32_t>(scratch.buffers.size()),
                                  waitForLocalWork});
    scratch.images.clear();
    scratch.buffers.clear();
}

void RequireGraphUpload(const rhi::CommandEncoder &commands, const GraphQueueResourceBinding &binding,
                      rhi::PipelineStage stages)
{
    if (binding.buffer.IsValid())
        commands.RequireBufferUpload(binding.buffer, stages);
    else if (binding.texture.IsValid())
        commands.RequireTextureUpload(binding.texture);
}

} // namespace

GraphQueueResourceAccess DescribeGraphTextureAccess(uint32_t id, rhi::TextureLayout layout, bool storageWrite)
{
    using rhi::Access;
    using rhi::PipelineStage;
    using rhi::TextureLayout;
    constexpr auto shader = PipelineStage::VertexShader | PipelineStage::FragmentShader | PipelineStage::ComputeShader;
    constexpr auto depth = PipelineStage::EarlyDepth | PipelineStage::LateDepth;
    switch (layout) {
    case TextureLayout::General:
        return {id, layout, storageWrite ? Access::ShaderRead | Access::ShaderWrite : Access::ShaderRead, shader,
                storageWrite};
    case TextureLayout::ColorAttachment:
        return {id, layout, Access::ColorRead | Access::ColorWrite, PipelineStage::ColorOutput, true};
    case TextureLayout::DepthStencilAttachment:
        return {id, layout, Access::DepthRead | Access::DepthWrite, depth, true};
    case TextureLayout::DepthStencilReadOnly:
        return {id, layout, Access::DepthRead | Access::ShaderRead, depth | shader};
    case TextureLayout::ShaderReadOnly:
        return {id, layout, Access::ShaderRead, shader};
    case TextureLayout::TransferSource:
        return {id, layout, Access::TransferRead, PipelineStage::Transfer};
    case TextureLayout::TransferDestination:
        return {id, layout, Access::TransferWrite, PipelineStage::Transfer, true};
    case TextureLayout::Present:
        return {id, layout, Access::None, PipelineStage::Bottom, false, true};
    case TextureLayout::Undefined:
    case TextureLayout::Automatic:
        return {id, layout};
    }
    std::terminate();
}

uint32_t GraphFrameTransitions::AddResource(GraphQueueResourceBinding binding)
{
    const auto id = static_cast<uint32_t>(m_bindings.size());
    m_bindings.push_back(binding);
    m_states.emplace_back();
    m_pendingIndices.push_back(UINT32_MAX);
    return id;
}

uint32_t GraphFrameTransitions::FindTexture(rhi::TextureHandle texture)
{
    const auto found = m_textures.find(texture);
    if (found != m_textures.end())
        return found->second;
    GraphQueueResourceBinding binding;
    binding.texture = texture;
    if (m_explicit) {
        rhi::TextureDesc desc;
        if (!m_device.GetTextureDesc(texture, desc))
            throw std::logic_error("Render graph cannot describe its bound texture");
        binding.mipLevels = desc.mipLevels;
        binding.arrayLayers = desc.dimension == rhi::TextureDimension::Texture3D ? 1u : desc.depthOrLayers;
        if (rhi::IsDepthFormat(desc.format))
            binding.aspect = rhi::IsStencilFormat(desc.format) ? rhi::TextureAspect::DepthStencil
                                                               : rhi::TextureAspect::Depth;
    }
    return m_textures.emplace(texture, AddResource(binding)).first->second;
}

void GraphFrameTransitions::Seed(rhi::TextureHandle texture, rhi::TextureLayout initial)
{
    if (!m_explicit || !texture.IsValid())
        return;
    const auto size = m_states.size();
    const auto id = FindTexture(texture);
    if (id == size) {
        const auto scope = DescribeGraphTextureAccess(id, initial, true);
        m_states[id] = {initial, scope.access, scope.stages};
    }
}

void GraphFrameTransitions::RequireAccess(GraphQueueResourceAccess access)
{
    auto &index = m_pendingIndices[access.resource];
    if (index == UINT32_MAX) {
        index = static_cast<uint32_t>(m_pending.size());
        m_pending.push_back(access);
    } else if (auto &previous = m_pending[index]; previous.layout == access.layout) {
        previous.access = previous.access | access.access;
        previous.stages = previous.stages | access.stages;
        previous.write |= access.write;
    } else {
        m_pending[index] = access;
    }
}

uint32_t GraphFrameTransitions::Bind(rhi::TextureHandle texture)
{
    return texture.IsValid() ? FindTexture(texture) : UINT32_MAX;
}

uint32_t GraphFrameTransitions::Bind(rhi::BufferHandle buffer)
{
    if (!buffer.IsValid())
        return UINT32_MAX;
    auto [entry, inserted] = m_buffers.try_emplace(buffer, 0);
    if (inserted)
        entry->second = AddResource({buffer, ~uint64_t{0}});
    return entry->second;
}

uint32_t GraphFrameTransitions::BindBufferGroup(std::vector<uint32_t> members)
{
    if (members.empty())
        return UINT32_MAX;
    if (members.size() == 1)
        return members.front();
    const auto id = AddResource({});
    m_bufferGroups.emplace(id, std::move(members));
    return id;
}

void GraphFrameTransitions::Require(const GraphQueuePass &pass, const std::vector<uint32_t> &bindings)
{
    if (!TracksResources())
        return;
    for (auto access : pass.accesses) {
        access.resource = bindings[access.resource];
        access.binding = UINT32_MAX;
        if (access.resource == UINT32_MAX)
            continue;
        if (!m_bufferGroups.empty()) {
            const auto group = m_bufferGroups.find(access.resource);
            if (group != m_bufferGroups.end()) {
                for (const auto resource : group->second) {
                    access.resource = resource;
                    RequireAccess(access);
                }
                continue;
            }
        }
        RequireAccess(access);
    }
}

void GraphFrameTransitions::Seed(const std::shared_ptr<const rhi::TextureResource> &texture,
                                 rhi::TextureLayout initial)
{
    if (m_explicit && texture && texture->IsValid())
        Seed(texture->GetTexture(), initial);
}

void GraphFrameTransitions::Require(const std::shared_ptr<const rhi::TextureResource> &texture,
                                    rhi::TextureLayout layout, bool storageWrite)
{
    if ((m_explicit || m_uploads) && texture && texture->IsValid() && layout != rhi::TextureLayout::Undefined &&
        layout != rhi::TextureLayout::Automatic)
        RequireAccess(DescribeGraphTextureAccess(FindTexture(texture->GetTexture()), layout, storageWrite));
}

void GraphFrameTransitions::Require(const std::shared_ptr<const rhi::TextureResource> &texture,
                                    rhi::TextureLayout layout, rhi::Access access, rhi::PipelineStage stages,
                                    bool write)
{
    if ((m_explicit || m_uploads) && texture && texture->IsValid())
        RequireAccess({FindTexture(texture->GetTexture()), layout, access, stages, write});
}

void GraphFrameTransitions::Require(rhi::BufferHandle buffer, rhi::Access access, rhi::PipelineStage stages, bool write)
{
    if ((!m_explicit && !m_uploads) || !buffer.IsValid() || stages == rhi::PipelineStage::None)
        return;
    RequireAccess({Bind(buffer), rhi::TextureLayout::Undefined, access, stages, write});
}

void GraphFrameTransitions::Flush(const rhi::CommandEncoder &encoder)
{
    if (m_pending.empty())
        return;
    m_pass.accesses.clear();
    for (const auto &access : m_pending) {
        m_pendingIndices[access.resource] = UINT32_MAX;
        if (m_uploads)
            RequireGraphUpload(encoder, m_bindings[access.resource], access.stages);
        if (m_explicit && !access.write)
            m_pass.accesses.push_back(access);
    }
    if (m_explicit) {
        m_pass.readCount = m_pass.accesses.size();
        m_pass.barrierReads = m_pass.accesses;
        for (const auto &access : m_pending)
            if (access.write)
                m_pass.accesses.push_back(access);
        // This entire recording borrows one encoder. A Present transition
        // changes the layout but has no independently scheduled queue here.
        RecordGraphQueuePassBarriers(encoder, m_pass, {}, rhi::QueueRole::Graphics, false,
                                     [&](uint32_t id) { return m_bindings[id]; }, m_states, m_barriers);
    }
    m_pending.clear();
}

void LowerGraphQueuePass(GraphQueuePass &pass, const GraphSchedulePass &declaration,
                         const std::function<uint32_t(uint32_t)> &resolveStorage, GraphResourceHandle readOnlyDepth,
                         const std::vector<GraphResourceLifetime> &lifetimes)
{
    using Usage = GraphResourceUsage;
    pass.queue = static_cast<rhi::QueueRole>(declaration.queue);
    pass.accesses.clear();
    pass.accesses.reserve(declaration.reads.size() + declaration.writes.size());
    pass.readCount = 0;
    declaration.VisitAccesses([&](const auto &use, bool writes) {
        if ((use.usage & Usage::VersionDependency) != Usage::None)
            return;
        if ((use.usage & Usage::HandoffIfUsed) != Usage::None &&
            !lifetimes.empty() && lifetimes[use.resource.id].first == UINT32_MAX)
            return;
        const bool present = (use.usage & Usage::Present) != Usage::None;
        if (use.access == rhi::Access::None && use.layout == rhi::TextureLayout::Undefined && !present)
            return;
        const auto binding = use.binding == UINT32_MAX ? use.resource.id : use.binding;
        const auto storage = resolveStorage(binding);
        if (storage == UINT32_MAX)
            return;
        pass.accesses.push_back({storage, use.layout, use.access, use.stages, writes,
                                 present, (use.usage & Usage::Discard) != Usage::None, binding});
        pass.readCount += !writes;
    });
    pass.readOnlyDepth = readOnlyDepth.IsValid() ? resolveStorage(readOnlyDepth.id) : UINT32_MAX;
    const auto firstWrite = pass.accesses.begin() + pass.readCount;
    pass.splitReadWriteBarriers = std::any_of(firstWrite, pass.accesses.end(), [&](const auto &write) {
        return std::any_of(pass.accesses.begin(), firstWrite,
                           [&](const auto &read) { return read.resource == write.resource; });
    });
}

void PrepareGraphQueuePass(GraphQueuePass &pass)
{
    pass.barrierReads.clear();
    pass.barrierReads.reserve(pass.readCount);
    for (size_t i = 0; i < pass.readCount; ++i) {
        const auto &read = pass.accesses[i];
        const auto existing = std::find_if(pass.barrierReads.begin(), pass.barrierReads.end(), [&](const auto &access) {
            return access.resource == read.resource && access.binding == read.binding && access.layout == read.layout;
        });
        if (existing == pass.barrierReads.end()) {
            pass.barrierReads.push_back(read);
        } else {
            existing->access = existing->access | read.access;
            existing->stages = existing->stages | read.stages;
            existing->present |= read.present;
        }
    }

}

template <typename Flush>
static void PrepareGraphQueueBarriers(const GraphQueuePass &pass, const GraphQueueTopology &topology,
                                      rhi::QueueRole recordingQueue, bool recordOwnership,
                                      const ResolveGraphQueueBinding &resolve, std::vector<GraphResourceState> &states,
                                      GraphQueueBarrierStorage &scratch, Flush flush)
{
    using rhi::Access;
    using rhi::PipelineStage;
    constexpr auto bufferWrites = Access::ShaderWrite | Access::TransferWrite | Access::MemoryWrite | Access::HostWrite;
    constexpr auto textureWrites = bufferWrites | Access::ColorWrite | Access::DepthWrite;
    PipelineStage waitForLocalWork = PipelineStage::None;
    const auto queueFor = [&](const GraphQueueResourceAccess &access) {
        return access.present ? rhi::QueueRole::Present : recordingQueue;
    };
    const auto addBarrier = [&](const GraphQueueResourceAccess &use) {
        const auto &previous = states[use.resource];
        const auto target = topology[static_cast<size_t>(queueFor(use))];
        const bool sameLaneRead = !use.write && !ChangesLane(previous, target);
        const bool visible = HasReadVisibility(previous, use.access, use.stages);
        const auto writes = use.layout == rhi::TextureLayout::Undefined ? bufferWrites : textureWrites;
        if (sameLaneRead && previous.layout == use.layout && (visible || !rhi::HasAny(previous.accessMask, writes)))
            return;

        const auto binding = resolve(use.binding == UINT32_MAX ? use.resource : use.binding);
        const auto scope = ResolveGraphQueueAccessScope(previous, use, target, recordOwnership && !binding.concurrent);
        if (binding.buffer.IsValid()) {
            // A recycled buffer can still have local readers when the
            // semaphore orders the remote use of its aliased allocation.
            if (scope.changesLane && !binding.external && use.discard)
                waitForLocalWork = waitForLocalWork | scope.destinationStages;
            scratch.buffers.push_back({binding.buffer, 0, binding.bufferBytes, scope.sourceAccess,
                                       scope.destinationAccess, scope.sourceStages, scope.destinationStages,
                                       scope.ownership});
        } else if (binding.texture.IsValid()) {
            scratch.images.push_back({binding.texture, binding.aspect, binding.mipLevels, binding.arrayLayers,
                                      previous.layout, use.layout, scope.sourceAccess, scope.destinationAccess,
                                      scope.sourceStages, scope.destinationStages, scope.ownership});
        }
    };
    const auto updateState = [&](const GraphQueueResourceAccess &use) {
        const auto queue = queueFor(use);
        const auto target = topology[static_cast<size_t>(queue)];
        auto &state = states[use.resource];
        const bool replace = use.write || state.nativeQueueLane != target.lane;
        if (replace || ChangesLane(state, target) || state.layout != use.layout) {
            state.visibleReadAccessByStage.fill(Access::None);
            state.visibleReadStages = PipelineStage::None;
        }
        state.layout = use.layout;
        // Preserve write visibility for readers at other stages on this lane.
        state.accessMask = replace ? use.access : state.accessMask | use.access;
        state.stages = replace ? use.stages : state.stages | use.stages;
        if (!use.write)
            AddReadVisibility(state, use.access, use.stages);
        state.writerPassId = pass.id;
        state.queue = queue;
        state.queueFamily = target.family;
        state.nativeQueueLane = target.lane;
    };

    for (const auto &read : pass.barrierReads)
        addBarrier(read);
    if (pass.splitReadWriteBarriers)
        flush(PipelineStage::None);
    for (size_t i = 0; i < pass.readCount; ++i)
        updateState(pass.accesses[i]);
    for (size_t i = pass.readCount; i < pass.accesses.size(); ++i)
        addBarrier(pass.accesses[i]);
    flush(waitForLocalWork);
    for (size_t i = pass.readCount; i < pass.accesses.size(); ++i)
        updateState(pass.accesses[i]);

    if (pass.readOnlyDepth != UINT32_MAX) {
        auto &depth = states[pass.readOnlyDepth];
        if (depth.layout != rhi::TextureLayout::DepthStencilReadOnly) {
            depth.visibleReadAccessByStage.fill(Access::None);
            depth.visibleReadStages = PipelineStage::None;
        }
        depth.layout = rhi::TextureLayout::DepthStencilReadOnly;
        depth.accessMask = depth.accessMask | Access::DepthRead;
        depth.stages = depth.stages | PipelineStage::EarlyDepth | PipelineStage::LateDepth;
    }
}

void RecordGraphQueuePassBarriers(const rhi::CommandEncoder &commands, const GraphQueuePass &pass,
                                  const GraphQueueTopology &topology, rhi::QueueRole recordingQueue,
                                  bool recordOwnership, const ResolveGraphQueueBinding &resolve,
                                  std::vector<GraphResourceState> &states, GraphQueueBarrierStorage &scratch)
{
    PrepareGraphQueueBarriers(pass, topology, recordingQueue, recordOwnership, resolve, states, scratch,
                              [&](auto stages) { FlushBarriers(commands, scratch, stages); });
}

void RecordGraphQueueUploads(const rhi::CommandEncoder &commands, const std::vector<GraphQueueUploadUse> &uploads,
                             const ResolveGraphQueueBinding &resolve)
{
    if (commands.UsesExplicitUploadWaits())
        for (const auto &upload : uploads)
            RequireGraphUpload(commands, resolve(upload.binding), upload.stages);
}

void CompileBorrowedComputeBarriers(GraphQueuePass &pass, const ResolveGraphQueueBinding &resolve,
                                    std::vector<GraphResourceState> &states, std::vector<rhi::BufferBarrier> &buffers)
{
    // A dispatch can read old and write new versions of the same allocation.
    // Its barrier precedes the dispatch, so both accesses share one destination scope.
    auto end = pass.accesses.begin();
    for (const auto access : pass.accesses) {
        const auto existing = std::find_if(pass.accesses.begin(), end, [&](const auto &other) {
            return other.resource == access.resource;
        });
        if (existing == end) {
            *end++ = access;
        } else {
            existing->access = existing->access | access.access;
            existing->stages = existing->stages | access.stages;
            existing->write |= access.write;
            existing->discard &= access.discard;
        }
    }
    pass.accesses.erase(end, pass.accesses.end());
    const auto firstWrite = std::stable_partition(pass.accesses.begin(), pass.accesses.end(),
                                                  [](const auto &access) { return !access.write; });
    pass.readCount = firstWrite - pass.accesses.begin();
    pass.barrierReads.assign(pass.accesses.begin(), firstWrite);
    pass.splitReadWriteBarriers = false;
    GraphQueueBarrierStorage scratch;
    scratch.buffers.swap(buffers);
    scratch.buffers.clear();
    PrepareGraphQueueBarriers(pass, {}, rhi::QueueRole::Compute, false, resolve, states, scratch, [](auto) {});
    // A borrowed compute graph's initial states have no preceding use. Its
    // submitter handles dependencies on uploads and work outside this graph.
    const auto firstUnused = std::remove_if(scratch.buffers.begin(), scratch.buffers.end(), [](const auto &barrier) {
        return barrier.srcAccess == rhi::Access::None && barrier.srcStage == rhi::PipelineStage::Top;
    });
    scratch.buffers.erase(firstUnused, scratch.buffers.end());
    scratch.buffers.swap(buffers);
}

rhi::PipelineStage ResolveGraphPreviousFrameWait(const GraphResourceState &previous, GraphQueueBinding target,
                                                  rhi::PipelineStage consumer, bool concurrent) noexcept
{
    using rhi::PipelineStage;
    if (!target.IsValid() || previous.nativeQueueLane == UINT32_MAX || previous.nativeQueueLane == target.lane)
        return PipelineStage::None;
    const bool ownership = !concurrent && previous.queueFamily != UINT32_MAX && previous.queueFamily != target.family;
    if (!ownership && (previous.accessMask == rhi::Access::None || previous.stages == PipelineStage::Host))
        return PipelineStage::None;
    // Imported read states can still have a device writer in the preceding
    // frame. A family acquire has to wait before its own barrier can execute.
    return ownership || consumer == PipelineStage::None ? PipelineStage::AllCommands : consumer;
}

bool GraphQueueOwnershipPlan::NeedsRelease(uint32_t index, const std::vector<GraphResourceState> &states) const noexcept
{
    const auto &release = releases[index];
    if (!release.fromPreviousExecution)
        return true;
    const auto &info = transfers[index];
    const auto &previous = states[info.resourceId];
    return previous.writerPassId == info.sourcePass && previous.nativeQueueLane == release.sourceState.nativeQueueLane;
}

bool GraphQueueOwnershipPlan::HasExternalReleases(rhi::QueueRole queue,
                                                 const std::vector<GraphResourceState> &states) const noexcept
{
    if (queue == rhi::QueueRole::Count)
        return false;
    const auto &outgoing = externalReleases[static_cast<size_t>(queue)];
    return std::any_of(outgoing.begin(), outgoing.end(), [&](uint32_t index) { return NeedsRelease(index, states); });
}

void GraphQueueOwnershipPlan::RecordReleases(const rhi::CommandEncoder &commands,
                                             const std::vector<uint32_t> &indices,
                                             const std::vector<GraphResourceState> &states,
                                             const ResolveGraphQueueBinding &resolve,
                                             GraphQueueBarrierStorage &scratch) const
{
    using rhi::PipelineStage;
    for (const auto index : indices) {
        const auto &info = transfers[index];
        if (info.sourceFamily == info.targetFamily || !NeedsRelease(index, states))
            continue;
        const auto binding = resolve(info.resourceId);
        if (binding.concurrent)
            continue;
        const auto &release = releases[index];
        const auto &source = release.sourceState;
        const auto sourceStage = source.stages == PipelineStage::None ? PipelineStage::Top : source.stages;
        const rhi::QueueFamilyOwnership ownership{info.sourceFamily, info.targetFamily};
        if (binding.buffer.IsValid()) {
            scratch.buffers.push_back({binding.buffer, 0, binding.bufferBytes, source.accessMask, rhi::Access::None,
                                       sourceStage, PipelineStage::Bottom, ownership});
        } else if (binding.texture.IsValid()) {
            scratch.images.push_back({binding.texture, binding.aspect, binding.mipLevels, binding.arrayLayers,
                                      source.layout, release.destinationLayout, source.accessMask, rhi::Access::None,
                                      sourceStage, PipelineStage::Bottom, ownership});
        }
    }
    FlushBarriers(commands, scratch);
}

bool CompileGraphQueueOwnership(const std::vector<GraphQueuePass> &passes,
                               const std::vector<GraphQueueResource> &resources, const GraphQueueTopology &topology,
                               rhi::SubmissionPlan &submission, GraphQueueOwnershipPlan &out, std::string &error,
                               const GraphQueueStageSupport &supportsStages)
{
    out = {};
    error.clear();
    out.batchReleases.resize(submission.batches.size());
    out.externalImageReplayWaits.resize(submission.batches.size(), rhi::PipelineStage::None);

    size_t passCount = 0;
    for (const auto &pass : passes)
        passCount = std::max(passCount, static_cast<size_t>(pass.id) + 1);
    std::vector<uint32_t> passToBatch(passCount, rhi::InvalidSubmissionBatchIndex);
    for (const auto &batch : submission.batches)
        for (const auto id : batch.workItems)
            passToBatch.at(id) = batch.index;

    std::vector<GraphResourceState> states;
    states.reserve(resources.size());
    for (const auto &resource : resources)
        states.push_back(resource.initialState);
    std::vector<FirstAccess> firstAccesses(resources.size());

    const auto addRelease = [&](uint32_t resource, uint32_t pass, uint32_t targetBatch, GraphQueueBinding target,
                                uint32_t sourceBatch, const GraphResourceState &state, rhi::TextureLayout layout,
                                bool replay) {
        const auto index = static_cast<uint32_t>(out.transfers.size());
        out.transfers.push_back({resource, state.writerPassId, pass, sourceBatch, targetBatch, state.queueFamily,
                                 target.family});
        out.releases.push_back({state, layout, replay});
        if (sourceBatch != rhi::InvalidSubmissionBatchIndex)
            out.batchReleases[sourceBatch].push_back(index);
        else if (state.queue != rhi::QueueRole::Count)
            out.externalReleases[static_cast<size_t>(state.queue)].push_back(index);
    };

    for (const auto &pass : passes) {
        const uint32_t targetBatch = passToBatch[pass.id];
        if (targetBatch == rhi::InvalidSubmissionBatchIndex) {
            error = "Missing submission batch for pass '" + std::string(pass.name) + "'";
            return false;
        }
        for (const auto &access : pass.accesses) {
            const auto id = access.resource;
            const auto &resource = resources.at(id);
            auto &state = states[id];
            auto &first = firstAccesses[id];
            if (first.pass == UINT32_MAX && !access.present)
                first = {pass.id, pass.queue, access.layout};

            const auto targetQueue = access.present ? rhi::QueueRole::Present : pass.queue;
            const auto target = targetQueue == rhi::QueueRole::Count ? GraphQueueBinding{}
                                                                    : topology[static_cast<size_t>(targetQueue)];
            if (!target.IsValid()) {
                error = "Pass '" + std::string(pass.name) + "' targets an unavailable queue";
                return false;
            }
            if (state.queueFamily != UINT32_MAX && state.nativeQueueLane != UINT32_MAX && state.writerPassId == UINT32_MAX &&
                supportsStages && !supportsStages(state.queueFamily, state.stages)) {
                error = "Resource '" + std::string(resource.name) + "' has stages unsupported by its initial owner";
                return false;
            }

            const bool laneChange = ChangesLane(state, target);
            const bool transfersOwnership = laneChange && state.queueFamily != target.family && !resource.concurrent;
            const uint32_t sourceBatch = state.writerPassId < passToBatch.size() ? passToBatch[state.writerPassId]
                                                                               : rhi::InvalidSubmissionBatchIndex;
            if (resource.external && resource.concurrent && !access.present &&
                access.layout != rhi::TextureLayout::Undefined) {
                first.writesImage |= access.write || state.layout != access.layout;
                first.usesMultipleLanes |= laneChange && sourceBatch != rhi::InvalidSubmissionBatchIndex;
            }
            if (!access.present && laneChange) {
                if (sourceBatch != rhi::InvalidSubmissionBatchIndex && sourceBatch < targetBatch) {
                    // An exclusive family acquire itself must follow the wait.
                    const auto wait = transfersOwnership ? rhi::PipelineStage::AllCommands : access.stages;
                    AddBatchWait(submission.batches[targetBatch], sourceBatch, wait);
                }
                if (transfersOwnership) {
                    if (sourceBatch != rhi::InvalidSubmissionBatchIndex && sourceBatch >= targetBatch) {
                        error = "Invalid ownership order for resource '" + std::string(resource.name) + "'";
                        return false;
                    }
                    addRelease(id, pass.id, targetBatch, target, sourceBatch, state, access.layout, false);
                }
            }

            state.layout = access.layout;
            state.accessMask = access.write || laneChange ? access.access : state.accessMask | access.access;
            state.stages = access.write || laneChange ? access.stages : state.stages | access.stages;
            state.writerPassId = pass.id;
            state.queue = targetQueue;
            state.queueFamily = target.family;
            state.nativeQueueLane = target.lane;
        }
        if (pass.readOnlyDepth != UINT32_MAX) {
            auto &depth = states.at(pass.readOnlyDepth);
            depth.layout = rhi::TextureLayout::DepthStencilReadOnly;
            depth.accessMask = rhi::Access::DepthRead;
            depth.stages = rhi::PipelineStage::EarlyDepth | rhi::PipelineStage::LateDepth;
        }
    }

    // The preceding frame's last lane is the source for the next frame's
    // first access to a graph-owned allocation. Same-family lanes still need
    // frame ordering. Only differing families emit native release barriers.
    for (uint32_t id = 0; id < resources.size(); ++id) {
        const auto &resource = resources[id];
        const auto &first = firstAccesses[id];
        if (first.pass == UINT32_MAX)
            continue;
        // An import's initial layout describes the handoff, which can refer to
        // a different image on replay (for example, a ping-pong history). Wait
        // before its first barrier if the preceding frame could also use the
        // allocation on another lane, even when the handoff lane is unchanged.
        if (first.writesImage && first.usesMultipleLanes)
            out.externalImageReplayWaits[passToBatch[first.pass]] = rhi::PipelineStage::AllCommands;
        if (resource.external || resource.concurrent)
            continue;
        const auto &last = states[id];
        const auto target = topology[static_cast<size_t>(first.queue)];
        if (last.nativeQueueLane != UINT32_MAX && last.nativeQueueLane != target.lane)
            addRelease(id, first.pass, passToBatch[first.pass], target, rhi::InvalidSubmissionBatchIndex, last,
                       first.layout, true);
    }
    return true;
}

} // namespace infernux
