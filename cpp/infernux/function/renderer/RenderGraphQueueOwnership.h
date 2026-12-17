#pragma once

#include "RenderGraphSchedule.h"
#include "rhi/RenderSubmissionPlan.h"
#include "rhi/RhiCommand.h"

#include <array>
#include <functional>
#include <memory>
#include <string_view>
#include <unordered_map>

namespace infernux::rhi
{
class Device;
class TextureResource;
} // namespace infernux::rhi

namespace infernux
{

struct GraphPassWork;
struct GraphQueuePass;

struct GraphPassRecording
{
    uint32_t pass;
    rhi::QueueRole queue;
    double barrierMs = 0.0;
    const GraphPassWork *work = nullptr;
    const rhi::RasterPassDescription *raster = nullptr;
    const GraphQueuePass *accesses = nullptr;
    bool publication = false;
};

using GraphPassRecorder = std::function<void(const GraphPassRecording &)>;

enum class GraphBatchPhase : uint8_t
{
    Uploads,
    Barrier,
    Releases,
};

using GraphBatchPhaseObserver = std::function<void(GraphBatchPhase, uint32_t, bool entering)>;

struct GraphQueueBinding
{
    uint32_t family = UINT32_MAX;
    uint32_t lane = UINT32_MAX;

    [[nodiscard]] bool IsValid() const noexcept
    {
        return family != UINT32_MAX && lane != UINT32_MAX;
    }

    friend bool operator==(GraphQueueBinding left, GraphQueueBinding right) noexcept
    {
        return left.family == right.family && left.lane == right.lane;
    }
};

using GraphQueueTopology = std::array<GraphQueueBinding, static_cast<size_t>(rhi::QueueRole::Count)>;

struct GraphPreviousFrameWaits
{
    std::array<rhi::PipelineStage, static_cast<size_t>(rhi::QueueRole::Count)> producers{};
    // A rebound shared image can refer to several prior producer lanes.
    rhi::PipelineStage sharedResources = rhi::PipelineStage::None;

    [[nodiscard]] rhi::PipelineStage For(rhi::QueueRole queue) const noexcept
    {
        return producers[static_cast<size_t>(queue)] | sharedResources;
    }
};

struct RenderGraphSchedule;
struct RenderGraphStructure;
struct GraphSchedulePass;
struct GraphRecordingRanges;
struct GraphTransientStorage;
struct GraphTransientPlan;

/// Returns the physical owner by logical resource id, using the compiled frame's lifetimes and queues.
[[nodiscard]] INFERNUX_RENDER_CORE_API std::vector<uint32_t>
PlanRenderGraphTransientStorage(const RenderGraphStructure &structure, const GraphQueueTopology &topology,
                                const GraphRecordingRanges &ranges, const std::vector<GraphTransientStorage> &storage);

[[nodiscard]] INFERNUX_RENDER_CORE_API GraphTransientPlan CompileRenderGraphTransientStorage(
    const RenderGraphStructure &structure, const GraphQueueTopology &topology, const GraphRecordingRanges &ranges,
    const std::vector<GraphTransientStorage> &storage);

/// Proves storage reuse against dependencies and ordering on the same native queue.
class GraphQueueLifetimeOrder
{
  public:
    INFERNUX_RENDER_CORE_API GraphQueueLifetimeOrder(const RenderGraphSchedule &schedule,
                                                     const std::vector<rhi::QueueRole> &queues,
                                                     const GraphQueueTopology &topology, size_t resourceCount);
    INFERNUX_RENDER_CORE_API void RecordUse(uint32_t position, uint32_t resource) noexcept;
    [[nodiscard]] INFERNUX_RENDER_CORE_API bool EndsAt(uint32_t resource, uint32_t position) const noexcept;
    [[nodiscard]] INFERNUX_RENDER_CORE_API bool Precedes(uint32_t before, uint32_t after) const noexcept;

  private:
    static constexpr size_t QueueCount = static_cast<size_t>(rhi::QueueRole::Count);
    using Clock = std::array<uint32_t, QueueCount>;
    std::vector<Clock> m_passClocks;
    std::vector<Clock> m_resourceClocks;
    std::vector<uint32_t> m_passLanes;
};

struct GraphResourceState
{
    rhi::TextureLayout layout = rhi::TextureLayout::Undefined;
    rhi::Access accessMask = rhi::Access::None;
    rhi::PipelineStage stages = rhi::PipelineStage::None;
    uint32_t writerPassId = UINT32_MAX;
    rhi::QueueRole queue = rhi::QueueRole::Count;
    uint32_t queueFamily = UINT32_MAX;
    uint32_t nativeQueueLane = UINT32_MAX;
    // Visibility survives intervening reads on the same native lane and layout.
    // Keep each stage's accesses separate: OR-ing two access/stage masks would
    // also claim visibility for pairs that neither dependency established.
    std::array<rhi::Access, 32> visibleReadAccessByStage{};
    rhi::PipelineStage visibleReadStages = rhi::PipelineStage::None;
};

struct GraphQueueResourceAccess
{
    uint32_t resource = UINT32_MAX;
    rhi::TextureLayout layout = rhi::TextureLayout::Undefined;
    rhi::Access access = rhi::Access::None;
    rhi::PipelineStage stages = rhi::PipelineStage::None;
    bool write = false;
    bool present = false;
    bool discard = false;
    // Logical view of the allocation used by this pass. Rebinding an import
    // may change the handle without changing its compiled allocation index.
    uint32_t binding = UINT32_MAX;
};

[[nodiscard]] INFERNUX_RENDER_CORE_API GraphQueueResourceAccess DescribeGraphTextureAccess(uint32_t resource,
                                                                                           rhi::TextureLayout layout,
                                                                                           bool storageWrite = false);

struct GraphQueueResource
{
    std::string_view name;
    GraphResourceState initialState;
    bool external = false;
    bool concurrent = false;
};

struct GraphQueueUploadUse
{
    uint32_t binding;
    rhi::PipelineStage stages;
};

struct GraphQueuePass
{
    uint32_t id = UINT32_MAX;
    std::string_view name;
    rhi::QueueRole queue = rhi::QueueRole::Count;
    std::vector<GraphQueueResourceAccess> accesses;
    uint32_t readOnlyDepth = UINT32_MAX;
    size_t readCount = 0;
    std::vector<GraphQueueResourceAccess> barrierReads;
    bool splitReadWriteBarriers = false;
};

/// Lower logical pass uses once the backend has selected physical storage.
/// The resolver maps GPU bindings to storage ids and omits CPU-only inputs.
INFERNUX_RENDER_CORE_API void LowerGraphQueuePass(GraphQueuePass &pass, const GraphSchedulePass &declaration,
                                                  const std::function<uint32_t(uint32_t)> &resolveStorage,
                                                  GraphResourceHandle readOnlyDepth = {},
                                                  const std::vector<GraphResourceLifetime> &lifetimes = {});

struct GraphQueueOwnershipTransferInfo
{
    uint32_t resourceId = UINT32_MAX;
    uint32_t sourcePass = UINT32_MAX;
    uint32_t targetPass = UINT32_MAX;
    uint32_t sourceBatch = rhi::InvalidSubmissionBatchIndex;
    uint32_t targetBatch = rhi::InvalidSubmissionBatchIndex;
    uint32_t sourceFamily = UINT32_MAX;
    uint32_t targetFamily = UINT32_MAX;
};

struct GraphQueueOwnershipTransfer
{
    GraphResourceState sourceState;
    rhi::TextureLayout destinationLayout = rhi::TextureLayout::Undefined;
    bool fromPreviousExecution = false;
};

struct GraphQueueResourceBinding
{
    rhi::BufferHandle buffer;
    uint64_t bufferBytes = 0;
    rhi::TextureHandle texture;
    rhi::TextureAspect aspect = rhi::TextureAspect::Color;
    uint32_t mipLevels = 1;
    uint32_t arrayLayers = 1;
    bool concurrent = false;
    bool external = false;
};

using ResolveGraphQueueBinding = std::function<GraphQueueResourceBinding(uint32_t)>;

struct GraphQueueBarrierStorage
{
    std::vector<rhi::TextureAccessBarrier> images;
    std::vector<rhi::BufferBarrier> buffers;
};

/// Records resource dependencies for a graph whose bindings are supplied when
/// the frame is recorded, such as temporal history and external camera targets.
/// This path borrows one queue, while the same barrier encoder also supports
/// graphs with compiled queue ownership transfers.
class GraphFrameTransitions
{
  public:
    GraphFrameTransitions(rhi::Device &device, const rhi::CommandEncoder &encoder)
        : m_device(device), m_explicit(encoder.UsesExplicitResourceBarriers()),
          m_uploads(encoder.UsesExplicitUploadWaits())
    {
    }

    INFERNUX_RENDER_CORE_API void Seed(rhi::TextureHandle texture, rhi::TextureLayout initial);
    INFERNUX_RENDER_CORE_API void Seed(const std::shared_ptr<const rhi::TextureResource> &texture,
                                       rhi::TextureLayout initial);
    [[nodiscard]] bool TracksResources() const noexcept
    {
        return m_explicit || m_uploads;
    }
    [[nodiscard]] INFERNUX_RENDER_CORE_API uint32_t Bind(rhi::TextureHandle texture);
    [[nodiscard]] INFERNUX_RENDER_CORE_API uint32_t Bind(rhi::BufferHandle buffer);
    /// Bind one logical read slot to the current frame's physical buffers.
    [[nodiscard]] INFERNUX_RENDER_CORE_API uint32_t BindBufferGroup(std::vector<uint32_t> members);
    INFERNUX_RENDER_CORE_API void Require(const GraphQueuePass &pass, const std::vector<uint32_t> &bindings);
    INFERNUX_RENDER_CORE_API void Require(const std::shared_ptr<const rhi::TextureResource> &texture,
                                          rhi::TextureLayout layout, bool storageWrite = false);
    INFERNUX_RENDER_CORE_API void Require(const std::shared_ptr<const rhi::TextureResource> &texture,
                                          rhi::TextureLayout layout, rhi::Access access, rhi::PipelineStage stages,
                                          bool write);
    INFERNUX_RENDER_CORE_API void Require(rhi::BufferHandle buffer, rhi::Access access, rhi::PipelineStage stages,
                                          bool write);
    INFERNUX_RENDER_CORE_API void Flush(const rhi::CommandEncoder &encoder);

  private:
    uint32_t AddResource(GraphQueueResourceBinding binding);
    uint32_t FindTexture(rhi::TextureHandle texture);
    void RequireAccess(GraphQueueResourceAccess access);

    rhi::Device &m_device;
    bool m_explicit;
    bool m_uploads;
    std::unordered_map<rhi::TextureHandle, uint32_t, rhi::HandleHash<rhi::TextureTag>> m_textures;
    std::unordered_map<rhi::BufferHandle, uint32_t, rhi::HandleHash<rhi::BufferTag>> m_buffers;
    std::unordered_map<uint32_t, std::vector<uint32_t>> m_bufferGroups;
    std::vector<GraphQueueResourceBinding> m_bindings;
    std::vector<GraphResourceState> m_states;
    std::vector<uint32_t> m_pendingIndices;
    std::vector<GraphQueueResourceAccess> m_pending;
    GraphQueuePass m_pass;
    GraphQueueBarrierStorage m_barriers;
};

struct GraphQueueOwnershipPlan
{
    // Descriptors and release data use the same index. Descriptors also
    // provide the lightweight diagnostic view of the compiled transfers.
    std::vector<GraphQueueOwnershipTransferInfo> transfers;
    std::vector<GraphQueueOwnershipTransfer> releases;
    std::vector<std::vector<uint32_t>> batchReleases;
    std::vector<rhi::PipelineStage> externalImageReplayWaits;
    std::array<std::vector<uint32_t>, static_cast<size_t>(rhi::QueueRole::Count)> externalReleases;

    [[nodiscard]] INFERNUX_RENDER_CORE_API bool
    HasExternalReleases(rhi::QueueRole queue, const std::vector<GraphResourceState> &states) const noexcept;

    INFERNUX_RENDER_CORE_API void RecordReleases(const rhi::CommandEncoder &commands,
                                                 const std::vector<uint32_t> &indices,
                                                 const std::vector<GraphResourceState> &states,
                                                 const ResolveGraphQueueBinding &resolve,
                                                 GraphQueueBarrierStorage &scratch) const;

  private:
    [[nodiscard]] bool NeedsRelease(uint32_t index, const std::vector<GraphResourceState> &states) const noexcept;
};

using GraphQueueStageSupport = std::function<bool(uint32_t, rhi::PipelineStage)>;

/// Adds waits and release operations for the physical queue lanes used by the
/// compiled passes. Resource indices refer to the underlying allocations.
[[nodiscard]] INFERNUX_RENDER_CORE_API bool
CompileGraphQueueOwnership(const std::vector<GraphQueuePass> &passes, const std::vector<GraphQueueResource> &resources,
                           const GraphQueueTopology &topology, rhi::SubmissionPlan &submission,
                           GraphQueueOwnershipPlan &out, std::string &error,
                           const GraphQueueStageSupport &supportsStages = {});

INFERNUX_RENDER_CORE_API void PrepareGraphQueuePass(GraphQueuePass &pass);

INFERNUX_RENDER_CORE_API void RecordGraphQueueUploads(const rhi::CommandEncoder &commands,
                                                      const std::vector<GraphQueueUploadUse> &uploads,
                                                      const ResolveGraphQueueBinding &resolve);

INFERNUX_RENDER_CORE_API void
RecordGraphQueuePassBarriers(const rhi::CommandEncoder &commands, const GraphQueuePass &pass,
                             const GraphQueueTopology &topology, rhi::QueueRole recordingQueue, bool recordOwnership,
                             const ResolveGraphQueueBinding &resolve, std::vector<GraphResourceState> &states,
                             GraphQueueBarrierStorage &scratch);

INFERNUX_RENDER_CORE_API void CompileBorrowedComputeBarriers(GraphQueuePass &pass,
                                                             const ResolveGraphQueueBinding &resolve,
                                                             std::vector<GraphResourceState> &states,
                                                             std::vector<rhi::BufferBarrier> &buffers);

[[nodiscard]] INFERNUX_RENDER_CORE_API rhi::PipelineStage
ResolveGraphPreviousFrameWait(const GraphResourceState &previous, GraphQueueBinding target, rhi::PipelineStage consumer,
                              bool concurrent) noexcept;

} // namespace infernux
