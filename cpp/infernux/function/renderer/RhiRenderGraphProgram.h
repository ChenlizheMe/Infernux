#pragma once

#include "RenderGraphDescription.h"
#include "RenderGraphImports.h"
#include "RenderGraphPersistentTextures.h"
#include "RenderGraphQueueOwnership.h"
#include "RenderGraphRaster.h"
#include "RenderGraphSchedule.h"
#include "RenderGraphTransientImages.h"
#include "rhi/RhiBuffer.h"

#include <algorithm>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

namespace infernux
{

struct GraphRecordingScope
{
    rhi::QueueRole queue;
    bool recordOwnership;
};

enum class GraphResourceType : uint8_t
{
    Buffer,
    Texture2D,
    Texture3D,
    DepthStencil,
    RendererList,
};

struct GraphResourceDeclaration
{
    std::string name;
    GraphResourceType type = GraphResourceType::Texture2D;
    rhi::DeviceId device = rhi::InvalidDeviceId;
    rhi::TextureDesc texture;
    rhi::BufferDesc buffer;
    rhi::TextureAspect aspect = rhi::TextureAspect::Color;
    bool imported = false;
    bool transientAttachment = false;
    bool graphLocalBuffer = false;
    bool concurrentQueueSharing = false;
    bool observableWrites = false;
};

struct GraphPassDeclaration
{
    std::string name;
    GraphPassType type = GraphPassType::Raster;
    rhi::DeviceId device = rhi::InvalidDeviceId;
    rhi::RenderViewId view = rhi::InvalidRenderViewId;
    rhi::SubmissionDomain domain = rhi::SubmissionDomain::Frame;
    std::optional<rhi::PipelineStage> waitStages;
    // An authored Work pass can contain several compatible dispatches.
    uint32_t computeScope = UINT32_MAX;
    bool sceneDepthResolve = false;
};

[[nodiscard]] inline GraphScheduleAccess DescribeGraphRasterAccess(GraphResourceHandle resource,
                                                                   GraphRasterAccess attachment) noexcept
{
    using Access = rhi::Access;
    using Stage = rhi::PipelineStage;
    using Layout = rhi::TextureLayout;
    using Usage = GraphResourceUsage;
    constexpr auto depthStages = Stage::EarlyDepth | Stage::LateDepth;
    switch (attachment) {
    case GraphRasterAccess::Color:
        // Blending and attachment loads read the same image written by the pass.
        return {resource, Usage::Write | Usage::ColorOutput, Stage::ColorOutput, Access::ColorRead | Access::ColorWrite,
                Layout::ColorAttachment};
    case GraphRasterAccess::Resolve:
        return {resource, Usage::Write | Usage::ColorOutput, Stage::ColorOutput, Access::ColorWrite,
                Layout::ColorAttachment};
    case GraphRasterAccess::Depth:
        return {resource, Usage::Write | Usage::DepthOutput, depthStages, Access::DepthRead | Access::DepthWrite,
                Layout::DepthStencilAttachment};
    case GraphRasterAccess::ReadOnlyDepth:
        return {resource, Usage::Read | Usage::DepthRead, depthStages, Access::DepthRead, Layout::DepthStencilReadOnly};
    }
    std::terminate();
}

/// Resources and native attachment bindings supplied when the RHI compiles a graph.
struct GraphPreparedBindings
{
    enum class RecordingMode : uint8_t
    {
        CompiledQueues,
        BorrowedEncoder,
    };

    using ResolveRasterImage = std::function<GraphRasterImage(const GraphRasterTarget &)>;

    std::function<bool()> allocate;
    ResolveRasterImage rasterImage;
    std::function<bool(uint32_t, const GraphCompiledRasterPass &)> bindRaster;
    std::function<uint32_t(uint32_t)> storage;
    GraphQueueStageSupport supportsStages;
    // Borrowed compute graphs can precompile barriers when their buffers
    // keep the same physical bindings for the lifetime of the graph.
    ResolveGraphQueueBinding fixedBorrowedBuffers;
    size_t rasterAttachmentBindings = 0;
    RecordingMode recording = RecordingMode::CompiledQueues;
};

/// Compiled command stream for both authored view graphs and engine work.
/// A work id identifies a prepared pass or an adjacent group of dispatches.
class RhiRenderGraphProgram
{
  public:
    [[nodiscard]] GraphResourceVersions &ResourceVersions() noexcept
    {
        return m_versions;
    }
    [[nodiscard]] const GraphResourceVersions &ResourceVersions() const noexcept
    {
        return m_versions;
    }
    [[nodiscard]] GraphResourceImports &BufferImports() noexcept
    {
        return m_bufferImports;
    }
    [[nodiscard]] const GraphResourceImports &BufferImports() const noexcept
    {
        return m_bufferImports;
    }
    [[nodiscard]] GraphResourceImports &TextureImports() noexcept
    {
        return m_textureImports;
    }
    [[nodiscard]] const GraphResourceImports &TextureImports() const noexcept
    {
        return m_textureImports;
    }
    [[nodiscard]] GraphPersistentTextureImports &PersistentTextures() noexcept
    {
        return m_persistentTextures;
    }
    [[nodiscard]] const GraphPersistentTextureImports &PersistentTextures() const noexcept
    {
        return m_persistentTextures;
    }

    void CollectPersistentTextureInitializations(rhi::RenderTextureInitializations &initializations) const
    {
        m_persistentTextures.CollectInitializations(m_structure.Result().lifetimes, initializations);
    }

    void BindPersistentTexture(uint32_t resource, GraphPersistentTextureImport binding)
    {
        const auto *previous = m_persistentTextures.Find(resource);
        if (previous && previous->Image()->GetTexture() != binding.Image()->GetTexture() && resource < m_states.size())
            m_states[resource] = m_initialStates[resource];
        m_persistentTextures.Bind(resource, std::move(binding));
    }

    [[nodiscard]] GraphResourceHandle ImportBuffer(uint64_t key)
    {
        return Import(m_bufferImports, key);
    }
    [[nodiscard]] GraphResourceHandle ImportTexture(uint64_t key)
    {
        return Import(m_textureImports, key);
    }
    [[nodiscard]] GraphResourceHandle AddPreparedResource(GraphResourceDeclaration declaration = {})
    {
        const auto resource = m_versions.Add();
        DeclareResource(resource.id) = std::move(declaration);
        m_initialStates.resize(m_versions.Size());
        m_states.resize(m_versions.Size());
        return resource;
    }

    [[nodiscard]] GraphResourceDeclaration &DeclareResource(uint32_t id)
    {
        if (m_resources.size() <= id)
            m_resources.resize(static_cast<size_t>(id) + 1);
        return m_resources[id];
    }
    [[nodiscard]] GraphResourceDeclaration &Resource(uint32_t id) noexcept
    {
        return m_resources[id];
    }
    [[nodiscard]] const GraphResourceDeclaration &Resource(uint32_t id) const noexcept
    {
        return m_resources[id];
    }

    [[nodiscard]] RenderGraphStructureCompiler &StructureCompiler() noexcept
    {
        return m_structure;
    }
    [[nodiscard]] const RenderGraphStructureCompiler &StructureCompiler() const noexcept
    {
        return m_structure;
    }

    // Pass ids index the versioned declarations. A recompile keeps them;
    // resetting the graph scope invalidates them and their resource handles.
    [[nodiscard]] std::vector<GraphSchedulePass> &Declarations() noexcept
    {
        return m_declarations;
    }
    [[nodiscard]] const std::vector<GraphSchedulePass> &Declarations() const noexcept
    {
        return m_declarations;
    }
    [[nodiscard]] GraphPassHandle AddPass(GraphPassDeclaration pass, std::optional<rhi::QueueRole> queue = {})
    {
        const GraphPassHandle handle{m_versions.Scope(), static_cast<uint32_t>(m_declarations.size())};
        auto &declaration = m_declarations.emplace_back();
        declaration.queue = static_cast<uint8_t>(queue.value_or(DefaultQueue(pass.type)));
        m_passDeclarations.emplace_back(std::move(pass));
        return handle;
    }
    [[nodiscard]] GraphPassDeclaration &Pass(uint32_t pass) noexcept
    {
        return m_passDeclarations[pass];
    }
    [[nodiscard]] const GraphPassDeclaration &Pass(uint32_t pass) const noexcept
    {
        return m_passDeclarations[pass];
    }
    [[nodiscard]] uint32_t FindPass(std::string_view name) const noexcept
    {
        const auto found = std::find_if(m_passDeclarations.begin(), m_passDeclarations.end(),
                                        [&](const auto &pass) { return pass.name == name; });
        return found == m_passDeclarations.end() ? GraphPassHandle::InvalidId
                                                 : static_cast<uint32_t>(found - m_passDeclarations.begin());
    }
    [[nodiscard]] rhi::QueueRole PassQueue(uint32_t pass) const noexcept
    {
        return static_cast<rhi::QueueRole>(m_declarations[pass].queue);
    }

    [[nodiscard]] GraphPassRetention PassRetention(uint32_t pass) const noexcept
    {
        const auto &retention = m_structure.Result().schedule.retention;
        return pass < retention.size() ? retention[pass] : GraphPassRetention::Unreachable;
    }

    [[nodiscard]] bool IsPassCulled(uint32_t pass) const noexcept
    {
        const auto &retention = m_structure.Result().schedule.retention;
        return pass < retention.size() && retention[pass] == GraphPassRetention::Unreachable;
    }

    [[nodiscard]] bool NeedsSceneDepthResolve() const noexcept
    {
        const auto &order = m_structure.Result().schedule.order;
        return std::any_of(order.begin(), order.end(),
                           [&](uint32_t pass) { return m_passDeclarations[pass].sceneDepthResolve; });
    }

    [[nodiscard]] GraphPassWork &DeclarePassWork(uint32_t pass)
    {
        if (m_work.size() <= pass)
            m_work.resize(static_cast<size_t>(pass) + 1);
        return m_work[pass];
    }
    [[nodiscard]] GraphPassWork &PassWork(uint32_t pass) noexcept
    {
        return m_work[pass];
    }
    [[nodiscard]] const GraphPassWork &PassWork(uint32_t pass) const noexcept
    {
        return m_work[pass];
    }
    [[nodiscard]] const GraphPassWork *FindPassWork(uint32_t pass) const noexcept
    {
        return pass < m_work.size() ? &m_work[pass] : nullptr;
    }

    [[nodiscard]] bool CompileSubmissions(std::string &error);

    [[nodiscard]] const rhi::SubmissionPlan &Plan() const noexcept
    {
        return m_plan;
    }
    [[nodiscard]] const GraphRecordingRanges &RecordingRanges() const noexcept
    {
        return m_ranges;
    }

    template <typename Visitor> void VisitRecordingPasses(uint32_t head, const Visitor &visit) const
    {
        const auto range = m_ranges.byPass[head];
        const auto &order = m_structure.Result().schedule.order;
        for (size_t position = range.begin; position < range.end; ++position)
            visit(order[position]);
    }

    void RecordPassWork(uint32_t head, const rhi::CommandEncoder &encoder, const char *name, void *adapter,
                        rhi::TransferCommandEncoder transfer, const rhi::ComputePassContext::DispatchObserver &observe,
                        const rhi::GraphicsCommandEncoder &graphics = {}) const
    {
        if (m_passDeclarations[head].computeScope == UINT32_MAX) {
            PassWork(head).Record(encoder, name, adapter, transfer, observe, graphics);
            return;
        }
        rhi::RecordComputePass(
            encoder, name,
            [&](rhi::ComputePassContext &context) {
                VisitRecordingPasses(head, [&](uint32_t pass) {
                    std::get<rhi::ComputePassExecuteCallback>(PassWork(pass).commands)(context);
                });
            },
            transfer, observe);
    }

    [[nodiscard]] const GraphResourceAccessSummary &ResourceAccesses(uint32_t resource) const noexcept
    {
        static constexpr GraphResourceAccessSummary unused;
        return resource < m_resourceAccesses.size() ? m_resourceAccesses[resource] : unused;
    }
    [[nodiscard]] rhi::TextureDesc TextureStorage(uint32_t resource) const noexcept
    {
        auto description = Resource(resource).texture;
        description.usage = description.usage | ResourceAccesses(resource).textureUsage;
        return description;
    }
    [[nodiscard]] GraphTransientStorage DescribeTransientStorage(uint32_t id, bool preserveStorage,
                                                                 bool keepWithoutPass = false) const
    {
        const auto &resource = Resource(id);
        const bool buffer = resource.type == GraphResourceType::Buffer;
        const auto &structure = m_structure.Result();
        const auto firstPosition = structure.lifetimes[id].first;
        bool canAlias = false;
        if (!preserveStorage && (buffer || resource.transientAttachment) && firstPosition != UINT32_MAX) {
            const auto pass = structure.schedule.order[firstPosition];
            const auto *work = FindPassWork(pass);
            if (!work || !work->executionGate) {
                const auto &writes = m_declarations[pass].writes;
                canAlias = std::any_of(writes.begin(), writes.end(), [id](const auto &write) {
                    return write.resource.id == id &&
                           (write.usage & GraphResourceUsage::Discard) != GraphResourceUsage::None;
                });
                if (!buffer && !canAlias)
                    if (const auto *raster = FindRasterDeclaration(pass))
                        canAlias = raster->OverwritesContents([id](auto output) { return output.id == id; }, false);
            }
        }
        if (buffer)
            return {id, resource.buffer, canAlias, keepWithoutPass, FindTransientBuffer(id) != nullptr};
        return {id, TextureStorage(id), canAlias, keepWithoutPass, m_transientImages.Find(id) != nullptr};
    }

    [[nodiscard]] GraphTransientPlan PlanTransientStorage(
        const std::vector<GraphTransientStorage> &storage,
        GraphPreparedBindings::RecordingMode recording = GraphPreparedBindings::RecordingMode::CompiledQueues) const
    {
        auto topology = m_topology;
        if (recording == GraphPreparedBindings::RecordingMode::BorrowedEncoder) {
            // The compiled queue roles describe logical work. Serial replay records every batch in order on one lane.
            topology.fill({0, 0});
        }
        return CompileRenderGraphTransientStorage(m_structure.Result(), topology, m_ranges, storage);
    }
    void BindTransientOwners(std::vector<uint32_t> owners)
    {
        m_transientOwners = std::move(owners);
    }
    [[nodiscard]] uint32_t TransientOwner(uint32_t resource) const noexcept
    {
        return resource < m_transientOwners.size() ? m_transientOwners[resource] : resource;
    }
    [[nodiscard]] GraphTransientImages &TransientImages() noexcept
    {
        return m_transientImages;
    }
    [[nodiscard]] const GraphTransientImages &TransientImages() const noexcept
    {
        return m_transientImages;
    }

    [[nodiscard]] const rhi::BufferResource *AllocateTransientBuffer(uint32_t owner, rhi::Device &device,
                                                                     const rhi::BufferDesc &description,
                                                                     std::function<void(rhi::BufferHandle)> retire = {})
    {
        if (m_transientBuffers.size() <= owner)
            m_transientBuffers.resize(static_cast<size_t>(owner) + 1);
        auto &buffer = m_transientBuffers[owner];
        buffer = rhi::BufferResource::Allocate(device, description, std::move(retire));
        return buffer.get();
    }

    [[nodiscard]] const rhi::BufferResource *FindTransientBuffer(uint32_t owner) const noexcept
    {
        return owner < m_transientBuffers.size() ? m_transientBuffers[owner].get() : nullptr;
    }
    [[nodiscard]] const auto &TransientBuffers() const noexcept
    {
        return m_transientBuffers;
    }
    void ReleaseTransientBuffers() noexcept
    {
        m_transientBuffers.clear();
    }

    void RetainReusableImages()
    {
        const auto graphics = m_topology[static_cast<size_t>(rhi::QueueRole::Graphics)];
        m_transientImages.RetainGraphics(m_states, graphics.lane);
    }

    template <typename AllocateImage>
    [[nodiscard]] const GraphTransientStorage *
    AllocateTransientStorage(const std::vector<GraphTransientStorage> &allocations, rhi::Device &device,
                             const AllocateImage &allocateImage,
                             const std::function<void(rhi::BufferHandle)> &retireBuffer = {})
    {
        std::vector<bool> usedOutsideGraphics;
        if (m_transientImages.HasReusable()) {
            usedOutsideGraphics.resize(m_versions.Size());
            for (const auto pass : m_structure.Result().schedule.order) {
                if (PassQueue(pass) != rhi::QueueRole::Graphics)
                    m_declarations[pass].VisitAccesses(
                        [&](const auto &use, bool) { usedOutsideGraphics[TransientOwner(use.resource.id)] = true; });
            }
        }
        for (const auto &entry : allocations) {
            const auto id = entry.resource;
            if (const auto *image = std::get_if<rhi::TextureDesc>(&entry.description)) {
                if (!usedOutsideGraphics.empty() && !usedOutsideGraphics[id] && ClaimReusableImage(id, *image))
                    continue;
                auto texture = allocateImage(id, *image);
                if (!texture)
                    return &entry;
                m_transientImages.Bind(id, {*image, std::move(texture), {}});
            } else if (!AllocateTransientBuffer(id, device, std::get<rhi::BufferDesc>(entry.description),
                                                retireBuffer)) {
                return &entry;
            }
        }
        return nullptr;
    }

    [[nodiscard]] bool ClaimReusableImage(uint32_t owner, const rhi::TextureDesc &description)
    {
        const auto graphics = m_topology[static_cast<size_t>(rhi::QueueRole::Graphics)];
        if (!m_transientImages.Claim(owner, description, graphics.lane))
            return false;

        // Discard contents while ordering the new generation after prior uses.
        GraphResourceState state;
        state.accessMask = rhi::Access::MemoryWrite;
        state.stages = rhi::PipelineStage::AllCommands;
        state.queue = rhi::QueueRole::Graphics;
        state.queueFamily = graphics.family;
        state.nativeQueueLane = graphics.lane;
        m_initialStates[owner] = m_states[owner] = state;
        return true;
    }

    void ResetRasterPasses(size_t declarations, size_t attachmentBindings = 0)
    {
        m_rasterPasses.clear();
        m_rasterByPass.assign(declarations, UINT32_MAX);
        m_rasterUses.resize(attachmentBindings);
        for (auto &uses : m_rasterUses)
            uses.clear();
    }

    [[nodiscard]] GraphRasterDeclaration &DeclareRasterPass(uint32_t pass)
    {
        return m_rasterDeclarations[pass];
    }

    [[nodiscard]] GraphRasterTarget RasterTarget(GraphResourceHandle resource) const noexcept
    {
        const auto &texture = Resource(resource.id).texture;
        return {resource, UINT32_MAX, {texture.width, texture.height}};
    }

    void DeclareRasterAttachmentWrite(uint32_t pass, GraphResourceHandle previous, GraphResourceHandle output,
                                      GraphRasterAccess attachment, bool retainContents = false)
    {
        using Usage = GraphResourceUsage;
        auto &declaration = m_declarations[pass];
        if (retainContents) {
            declaration.reads.emplace_back(previous, true);
        } else {
            // The scheduler decides whether a full overwrite can drop the attachment producer.
            declaration.reads.emplace_back(previous,
                                           Usage::Read | Usage::VersionDependency | Usage::AttachmentDependency);
        }
        declaration.writes.push_back(DescribeGraphRasterAccess(output, attachment));
    }

    [[nodiscard]] const GraphRasterDeclaration *FindRasterDeclaration(uint32_t pass) const noexcept
    {
        const auto found = m_rasterDeclarations.find(pass);
        return found != m_rasterDeclarations.end() ? &found->second : nullptr;
    }

    void UpdateRasterClearColor(uint32_t pass, const std::array<float, 4> &clear)
    {
        for (auto &color : DeclareRasterPass(pass).description.colors)
            color.clear = clear;
        if (auto *compiled = FindRasterPass(pass))
            for (uint32_t slot = 0; slot < compiled->description.colorCount; ++slot)
                compiled->description.colors[slot].clear = clear;
    }

    void UpdateRasterClearDepth(uint32_t pass, float depth, uint32_t stencil)
    {
        auto &attachment = DeclareRasterPass(pass).description.depth;
        attachment.clear = depth;
        attachment.clearStencil = stencil;
        if (auto *compiled = FindRasterPass(pass)) {
            compiled->description.depth.clear = depth;
            compiled->description.depth.clearStencil = stencil;
        }
    }

    void CompileDeclaredRasterPass(uint32_t pass, uint32_t position,
                                   const GraphPreparedBindings::ResolveRasterImage &resolve);

  private:
    void CompileRasterPass(uint32_t pass, uint32_t position, rhi::RasterPassDescription description,
                           const std::array<GraphRasterImage, rhi::RasterPassDescription::MaxColorTargets> &colors,
                           const GraphRasterImage *depth, const GraphRasterImage *resolve);

  public:
    template <typename Update>
    void RebindRasterAttachment(uint32_t binding, rhi::TextureViewHandle view, const Update &update)
    {
        if (binding >= m_rasterUses.size())
            return; // A binding can change while its graph is still being declared.
        for (const auto &use : m_rasterUses[binding]) {
            use.SetView(FindRasterPass(use.pass)->description, view);
            update(use);
        }
    }

    void RebindRasterAttachment(uint32_t binding, rhi::TextureViewHandle view)
    {
        RebindRasterAttachment(binding, view, [](const auto &) {});
    }

    [[nodiscard]] GraphCompiledRasterPass *FindRasterPass(uint32_t pass) noexcept
    {
        return pass < m_rasterByPass.size() && m_rasterByPass[pass] != UINT32_MAX
                   ? &m_rasterPasses[m_rasterByPass[pass]]
                   : nullptr;
    }

    [[nodiscard]] const GraphCompiledRasterPass *FindRasterPass(uint32_t pass) const noexcept
    {
        return const_cast<RhiRenderGraphProgram *>(this)->FindRasterPass(pass);
    }

    void Clear() noexcept
    {
        m_compiled = false;
        m_plan.Clear();
        m_ranges = {};
        m_structure.Reset();
        ResetRasterPasses(0);
        m_queue = rhi::QueueRole::Graphics;
        m_passes.clear();
        m_ownership = {};
        m_states.clear();
        m_initialStates.clear();
        m_external.clear();
        m_concurrent.clear();
        m_synchronizationByPass.clear();
        m_batchUploads.clear();
        m_fixedBufferBarriers.clear();
        m_transientOwners.clear();
        m_resourceAccesses.clear();
    }

    void ResetDeclarations() noexcept
    {
        Clear();
        m_versions.Reset();
        m_bufferImports.Clear();
        m_textureImports.Clear();
        m_persistentTextures.Clear();
        m_resources.clear();
        m_dependencies.clear();
        m_work.clear();
        m_transientImages.ClearLive();
        ReleaseTransientBuffers();
        m_rasterDeclarations.clear();
        m_passDeclarations.clear();
        m_declarations.clear();
    }

    void AddDependency(uint32_t later, uint32_t earlier)
    {
        const auto dependency = std::make_pair(later, earlier);
        if (std::find(m_dependencies.begin(), m_dependencies.end(), dependency) == m_dependencies.end())
            m_dependencies.push_back(dependency);
    }

    [[nodiscard]] const RenderGraphStructure &CompileDeclaredStructure(GraphResourceHandle output);

    [[nodiscard]] bool CompilePlan(GraphResourceHandle output, std::string &error);

    void CompileRasterPasses(size_t attachmentBindings, const GraphPreparedBindings::ResolveRasterImage &resolve);

    [[nodiscard]] bool IsCompiled() const noexcept
    {
        return m_compiled;
    }

  private:
    friend class RhiRenderGraph;

    [[nodiscard]] bool CompilePrepared(rhi::DeviceId device, GraphResourceHandle output,
                                       const GraphPreparedBindings &bindings, std::string &error);

  public:
    // Count selects the compiler's queue for each submission. A borrowed
    // recording overrides the queue for one batch without changing the plan.
    void Begin(rhi::QueueRole queue) noexcept
    {
        m_queue = queue;
    }

    void BeginFrame(rhi::QueueRole queue)
    {
        Begin(queue);
        if (m_external.empty())
            return;
        // The owner supplies the state of an import on each frame. An owned
        // allocation retains the last state until its storage is replaced.
        if (m_states.size() != m_initialStates.size()) {
            m_states = m_initialStates;
            return;
        }
        for (size_t i = 0; i < m_states.size(); ++i)
            if (m_external[i] || m_states[i].writerPassId == UINT32_MAX)
                m_states[i] = m_initialStates[i];
    }

    [[nodiscard]] std::vector<GraphQueuePass> &SynchronizationPasses() noexcept
    {
        return m_passes;
    }
    [[nodiscard]] std::vector<GraphResourceState> &States() noexcept
    {
        return m_states;
    }
    [[nodiscard]] const std::vector<GraphResourceState> &States() const noexcept
    {
        return m_states;
    }
    [[nodiscard]] std::vector<GraphResourceState> &InitialStates() noexcept
    {
        return m_initialStates;
    }
    [[nodiscard]] const std::vector<GraphResourceState> &InitialStates() const noexcept
    {
        return m_initialStates;
    }
    [[nodiscard]] const GraphQueueOwnershipPlan &Ownership() const noexcept
    {
        return m_ownership;
    }
    [[nodiscard]] const GraphQueueTopology &Topology() const noexcept
    {
        return m_topology;
    }
    void SetTopology(const GraphQueueTopology &topology) noexcept
    {
        if (m_topology != topology) {
            m_topology = topology;
            m_compiled = false;
        }
    }

    void PrepareDeclaredSynchronization(const std::function<uint32_t(uint32_t)> &resolveStorage);

    // A borrowed encoder resolves slots to its current physical allocations
    // before planning barriers on that encoder's lane.
    void IndexSynchronizationPasses();

    [[nodiscard]] const GraphQueuePass *FindSynchronization(uint32_t pass) const noexcept
    {
        if (pass >= m_synchronizationByPass.size() || m_synchronizationByPass[pass] == UINT32_MAX)
            return nullptr;
        return &m_passes[m_synchronizationByPass[pass]];
    }

    [[nodiscard]] bool CompileSynchronization(const std::vector<GraphQueueResource> &resources, std::string &error,
                                              const GraphQueueStageSupport &supportsStages);

    template <typename IsExternal> void CompileBatchUploads(const IsExternal &isExternal);

    void RecordBatchUploads(uint32_t batch, const rhi::CommandEncoder &encoder,
                            const ResolveGraphQueueBinding &resolve) const
    {
        if (batch < m_batchUploads.size() && resolve)
            RecordGraphQueueUploads(encoder, m_batchUploads[batch], resolve);
    }

    [[nodiscard]] GraphPreviousFrameWaits PreviousFrameWaits(uint32_t batch) const noexcept
    {
        GraphPreviousFrameWaits waits;
        if (batch >= m_ownership.externalImageReplayWaits.size() || m_synchronizationByPass.empty())
            return waits;
        const auto &submission = m_plan.batches[batch];
        const auto target = m_topology[static_cast<size_t>(submission.queue)];
        waits.sharedResources = m_ownership.externalImageReplayWaits[batch];
        if (waits.sharedResources == rhi::PipelineStage::AllCommands)
            return waits;
        for (const auto pass : submission.workItems) {
            const auto *synchronization = FindSynchronization(pass);
            if (!synchronization)
                continue;
            for (const auto &access : synchronization->accesses) {
                if (access.present)
                    continue;
                const auto id = access.resource;
                const auto &retained = m_states[id];
                const auto &previous =
                    m_external[id] || retained.writerPassId == UINT32_MAX ? m_initialStates[id] : retained;
                const auto stages = ResolveGraphPreviousFrameWait(previous, target, access.stages, m_concurrent[id]);
                if (stages == rhi::PipelineStage::None)
                    continue;
                // Presentation ownership doesn't identify the queue that recorded the transition.
                auto &producer = previous.queue == rhi::QueueRole::Count || previous.queue == rhi::QueueRole::Present
                                     ? waits.sharedResources
                                     : waits.producers[static_cast<size_t>(previous.queue)];
                producer = producer | stages;
            }
        }
        return waits;
    }

    void RecordBarriers(const rhi::CommandEncoder &encoder, uint32_t pass, GraphRecordingScope scope,
                        const ResolveGraphQueueBinding &resolve)
    {
        if (!m_fixedBufferBarriers.empty()) {
            const auto &barriers = m_fixedBufferBarriers[pass];
            encoder.TransitionBuffers(barriers.data(), static_cast<uint32_t>(barriers.size()));
        } else if (const auto *synchronization = FindSynchronization(pass)) {
            RecordGraphQueuePassBarriers(encoder, *synchronization, m_topology, scope.queue, scope.recordOwnership,
                                         resolve, m_states, m_barriers);
        }
    }

    [[nodiscard]] bool HasExternalReleases(rhi::QueueRole queue) const noexcept
    {
        return m_ownership.HasExternalReleases(queue, m_states);
    }

    void RecordReleases(const rhi::CommandEncoder &encoder, uint32_t batch, rhi::QueueRole externalQueue,
                        const ResolveGraphQueueBinding &resolve)
    {
        if (batch < m_ownership.batchReleases.size())
            m_ownership.RecordReleases(encoder, m_ownership.batchReleases[batch], m_states, resolve, m_barriers);
        else if (batch == rhi::InvalidSubmissionBatchIndex && externalQueue != rhi::QueueRole::Count)
            m_ownership.RecordReleases(encoder, m_ownership.externalReleases[static_cast<size_t>(externalQueue)],
                                       m_states, resolve, m_barriers);
    }

    [[nodiscard]] GraphRecordingScope ScopeFor(rhi::QueueRole planned,
                                               rhi::QueueRole borrowed = rhi::QueueRole::Count) const noexcept
    {
        if (borrowed != rhi::QueueRole::Count)
            return {borrowed, false};
        if (m_queue != rhi::QueueRole::Count)
            return {m_queue, false};
        return {planned, true};
    }

    template <typename Record, typename Release>
    bool RecordBatch(uint32_t batch, rhi::QueueRole borrowed, Record &&record, Release &&release) const
    {
        if (batch >= m_plan.batches.size())
            return false;
        const auto &compiled = m_plan.batches[batch];
        const auto scope = ScopeFor(compiled.queue, borrowed);
        for (const auto pass : compiled.workItems)
            record(pass, scope);
        if (scope.recordOwnership)
            release(batch);
        return true;
    }

  private:
    [[nodiscard]] bool ValidatePreparedDevice(rhi::DeviceId device, std::string &error) const;

    [[nodiscard]] static rhi::QueueRole DefaultQueue(GraphPassType type) noexcept
    {
        if (type == GraphPassType::Compute)
            return rhi::QueueRole::Compute;
        if (type == GraphPassType::Copy)
            return rhi::QueueRole::Transfer;
        // The present pass records a transition. The presentation queue is managed by the backend.
        return rhi::QueueRole::Graphics;
    }

    [[nodiscard]] static rhi::PipelineStage DefaultWaitStages(GraphPassType type) noexcept
    {
        switch (type) {
        case GraphPassType::Compute:
            return rhi::PipelineStage::ComputeShader;
        case GraphPassType::Copy:
            return rhi::PipelineStage::Transfer;
        case GraphPassType::Present:
            return rhi::PipelineStage::Bottom;
        case GraphPassType::Raster:
            return rhi::PipelineStage::AllGraphics;
        }
        return rhi::PipelineStage::AllCommands;
    }

    [[nodiscard]] GraphResourceHandle Import(GraphResourceImports &imports, uint64_t key)
    {
        const auto id = imports.Find(key);
        if (id != GraphResourceHandle::InvalidId) {
            imports.Bind(key, id);
            return m_versions.Latest(id);
        }
        const auto resource = m_versions.Add();
        imports.Bind(key, resource.id);
        return resource;
    }

    GraphResourceVersions m_versions;
    std::vector<GraphResourceDeclaration> m_resources;
    GraphResourceImports m_bufferImports;
    GraphResourceImports m_textureImports;
    GraphPersistentTextureImports m_persistentTextures;
    std::vector<std::pair<uint32_t, uint32_t>> m_dependencies;
    std::vector<GraphSchedulePass> m_declarations;
    std::vector<GraphPassDeclaration> m_passDeclarations;
    std::vector<GraphPassWork> m_work;
    std::unordered_map<uint32_t, GraphRasterDeclaration> m_rasterDeclarations;
    std::vector<GraphCompiledRasterPass> m_rasterPasses;
    std::vector<uint32_t> m_rasterByPass;
    std::vector<std::vector<GraphRasterAttachmentUse>> m_rasterUses;
    RenderGraphStructureCompiler m_structure;
    rhi::SubmissionPlan m_plan;
    bool m_compiled = false;
    GraphRecordingRanges m_ranges;
    std::vector<GraphResourceAccessSummary> m_resourceAccesses;
    std::vector<uint32_t> m_transientOwners;
    GraphTransientImages m_transientImages;
    std::vector<std::shared_ptr<const rhi::BufferResource>> m_transientBuffers;
    rhi::QueueRole m_queue = rhi::QueueRole::Graphics;
    GraphQueueTopology m_topology{};
    std::vector<GraphQueuePass> m_passes;
    GraphQueueOwnershipPlan m_ownership;
    std::vector<GraphResourceState> m_states;
    std::vector<GraphResourceState> m_initialStates;
    std::vector<bool> m_external;
    std::vector<bool> m_concurrent;
    std::vector<uint32_t> m_synchronizationByPass;
    std::vector<std::vector<GraphQueueUploadUse>> m_batchUploads;
    std::vector<std::vector<rhi::BufferBarrier>> m_fixedBufferBarriers;
    GraphQueueBarrierStorage m_barriers;
};

} // namespace infernux
