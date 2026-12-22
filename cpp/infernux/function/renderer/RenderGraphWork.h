#pragma once

#include "RenderGraphDescription.h"
#include "rhi/ComputePassContext.h"
#include "rhi/RenderSubmissionPlan.h"
#include "rhi/RhiComputeBuffer.h"
#include "rhi/RhiComputeKernel.h"

#include <functional>

namespace infernux
{
struct RenderViewAccess;
struct GraphTemporalHistory;
class RhiRenderGraphProgram;
namespace rhi
{
class ComputeBufferAllocation;
class BufferResource;
class ComputeHost;
class ComputeWorkInstance;
class Device;
struct ComputeGraphReads;
} // namespace rhi
namespace raytracing
{
struct RayWorldMaterialPublication;
}

/// Reflected resource access shared by dependency analysis and recording.
struct GraphWorkAccess
{
    std::string resource;
    rhi::TextureLayout layout = rhi::TextureLayout::Undefined;
    rhi::Access readAccess = rhi::Access::None;
    rhi::PipelineStage readStages = rhi::PipelineStage::None;
    bool writes = false;

    [[nodiscard]] bool IsTexture() const noexcept
    {
        return layout != rhi::TextureLayout::Undefined;
    }
    [[nodiscard]] bool Reads() const noexcept
    {
        return readAccess != rhi::Access::None;
    }
};

using GraphWorkDispatchUse = std::vector<GraphWorkAccess>;

struct GraphWorkNodeAccess
{
    const GraphWorkAccess &use;
    bool retainsPreviousContents;
};

struct GraphWorkNode
{
    std::vector<GraphWorkNodeAccess> accesses;
};

/// Compiled authored Work nodes. Accesses borrow the immutable reflected
/// dispatch descriptions retained by RenderGraphWorkStorage.
struct GraphWorkPassPlan
{
    rhi::QueueRole queue;
    bool sideEffect;
    std::vector<GraphWorkNode> nodes;
};

[[nodiscard]] GraphWorkPassPlan PrepareGraphWorkPass(const RenderGraphDescription &graph, const GraphPassDesc &pass,
                                                     const rhi::RenderViewContext &view,
                                                     const std::vector<GraphWorkDispatchUse> &dispatches);

using ResolveGraphWorkResource = std::function<GraphResourceHandle(const GraphWorkAccess &)>;

/// Declare one reflected dispatch against the current resource versions.
/// Aliases contribute one read/write per allocation and advance it once.
void DeclareGraphWorkNode(RhiRenderGraphProgram &program, uint32_t passId, const GraphWorkPassPlan &work,
                          uint32_t dispatch, const ResolveGraphWorkResource &resolve);

/// The compiled graph stores the live operation indices for each authored pass.
using GraphWorkSchedule = std::vector<std::vector<uint32_t>>;
[[nodiscard]] bool PrepareGraphWorkPipelines(const RenderGraphDescription &graph, const GraphWorkSchedule &live);

struct GraphWorkTextureOverwrite
{
    uint32_t dispatch;
    std::string_view texture;
};

[[nodiscard]] std::vector<GraphWorkTextureOverwrite>
ResolveGraphWorkTextureOverwrites(const RenderGraphDescription &graph, const GraphPassDesc &pass,
                                  const rhi::RenderViewContext &view);
void CaptureGraphWorkTextureAccesses(RenderGraphDescription &graph);
[[nodiscard]] std::unordered_set<std::string_view> CollectGraphWorkStorageTextures(const RenderGraphDescription &graph);
void PublishGraphWorkTexture(rhi::ComputeGraphReads &publications, const std::string &name, const rhi::Device &device,
                             const rhi::TextureViewDesc &description, rhi::TextureViewHandle view,
                             rhi::SamplerHandle sampler, std::shared_ptr<const void> owner);
void PublishGraphWorkHistoryTexture(rhi::ComputeGraphReads &publications, const GraphTextureDesc &texture,
                                    const GraphTemporalHistory &history);

/// Allocations and immutable dispatch bindings prepared for one graph.
/// The submitter retains them through the last GPU use.
struct RenderGraphWorkStorage
{
    std::unordered_map<std::string, std::shared_ptr<rhi::ComputeWorkInstance>> instances;
    struct PassBindings
    {
        std::shared_ptr<rhi::ComputeWorkInstance> current;
        // Keep the other side of a temporal ping-pong pair prepared.
        std::shared_ptr<rhi::ComputeWorkInstance> previous;
    };
    using BoundPasses = std::unordered_map<std::string, PassBindings>;
    std::shared_ptr<const BoundPasses> passInstances;
    std::unordered_map<std::string, std::shared_ptr<const std::vector<GraphWorkDispatchUse>>> passUses;
    std::unordered_map<std::string, std::shared_ptr<rhi::ComputeBuffer>> buffers;
    bool usesTemporalTextures = false;

    /// Both backends record the dispatch from the same frozen pass publication.
    void RecordDispatch(const std::string &pass, uint32_t index, rhi::ComputePassContext &context) const;

    void Publish() const;
};

struct GraphWorkPassBindings
{
    std::function<uint32_t(const std::string &name, uint32_t dispatch)> append;
    ResolveGraphWorkResource resolve;
    std::function<const RenderGraphWorkStorage &()> storage;
    std::function<void(uint32_t)> declareFrameSlotReads{};
};

/// Expand an authored Work pass into scheduled dispatches and their replay commands.
/// The view supplies resource bindings and tracks each appended dispatch for publication.
void DeclareAuthoredGraphWork(RhiRenderGraphProgram &program, const RenderGraphDescription &graph,
                              const GraphPassDesc &pass, const rhi::RenderViewContext &view, uint32_t scope,
                              const GraphWorkPassBindings &bindings);

[[nodiscard]] std::optional<RenderGraphWorkStorage> PrepareRenderGraphWork(rhi::ComputeHost &host,
                                                                           const RenderGraphDescription &graph,
                                                                           const RenderGraphWorkStorage &previous);

/// Resolve active reflected inputs once during resource preparation. An
/// unavailable World publication defers this execution without allocating
/// another set of Work outputs.
[[nodiscard]] bool BindRenderGraphWorkReads(const RenderGraphDescription &graph, RenderGraphWorkStorage &storage,
                                            const rhi::ComputeGraphReads &publications, const GraphWorkSchedule &live);
[[nodiscard]] std::unordered_set<std::string_view> CollectGraphWorkResources(const RenderGraphDescription &graph,
                                                                             const RenderGraphWorkStorage &storage,
                                                                             const GraphWorkSchedule &live);

struct GraphWorkViewBuffers
{
    std::shared_ptr<const rhi::BufferResource> lights;
    std::shared_ptr<const rhi::BufferResource> surfaces;
    uint64_t lightBytes = 0;

    bool operator==(const GraphWorkViewBuffers &other) const noexcept
    {
        return lights == other.lights && surfaces == other.surfaces && lightBytes == other.lightBytes;
    }
};

[[nodiscard]] rhi::ComputeGraphReads
GraphWorkReadPublications(const RenderGraphDescription &graph, const GraphWorkViewBuffers &view,
                          const std::array<std::shared_ptr<const rhi::BufferResource>, 2> &geometry,
                          const std::shared_ptr<const raytracing::RayWorldMaterialPublication> &materials);

/// Captured input requirements decide admission. Report a cycle to the
/// authored input so the producing program can retire the request.
[[nodiscard]] bool AppendPendingGraphBufferResults(RenderViewAccess &access,
                                                   const std::vector<const GraphBufferDesc *> &inputs);

struct GraphBufferWrite
{
    std::shared_ptr<rhi::ComputeBufferAllocation> allocation;
    intervals::Set initialized;
    intervals::Set written;

    void Publish(rhi::SubmissionTicket ticket) noexcept;
};

/// Only proven, exported values enter the external compute timeline.
[[nodiscard]] std::vector<GraphBufferWrite> CaptureGraphBufferWrites(const RenderGraphDescription &graph,
                                                                     const RenderGraphWorkStorage &storage,
                                                                     const GraphBufferContents &contents,
                                                                     const std::unordered_set<std::string> &writes);

class GraphFramePublication
{
  public:
    struct Capture
    {
        std::shared_ptr<GraphBufferCapture> request;
        std::shared_ptr<rhi::ComputeBuffer> value;
    };
    std::vector<GraphBufferWrite> writes;
    std::vector<Capture> captures;
    GraphEventQueue events;
    ~GraphFramePublication();
    void Accept(rhi::SubmissionTicket completion, GraphEventQueue &acceptedEvents) noexcept;
};

std::shared_ptr<GraphEventInterest> FindActiveGraphEventInterest(const GraphEventInterests &interests,
                                                                 const std::string &label);

/// Pending captures and occurrence numbering belong to the view. A host
/// publishes the prepared packet after accepting its corresponding commands.
class RenderGraphResults
{
  public:
    [[nodiscard]] bool HasPendingCaptures() const;
    void Cancel(const std::string &reason);
    void Reset(const std::string &reason);
    [[nodiscard]] std::shared_ptr<GraphBufferCapture> CaptureBuffer(const RenderGraphDescription &graph,
                                                                    rhi::RenderViewId view, const std::string &name);
    [[nodiscard]] std::shared_ptr<GraphFramePublication>
    Prepare(const RenderGraphDescription &graph, const RenderGraphWorkStorage &storage,
            const GraphBufferContents &contents, const std::unordered_set<std::string> &writes,
            const std::vector<uint32_t> &eventPasses, const GraphEventInterests &interests, rhi::RenderViewId view,
            uint64_t historyEpoch, const std::function<std::shared_ptr<GraphEventViewSample>()> &sample,
            const std::shared_ptr<const GameScreenAdmission> &screenAdmission = {},
            const rhi::ComputeBufferBindings *recordedReads = nullptr);

  private:
    [[nodiscard]] std::shared_ptr<GraphBufferCapture> MakeCapture(const GraphBufferDesc &buffer,
                                                                  rhi::RenderViewId view) const;
    std::vector<std::weak_ptr<GraphBufferCapture>> m_captures;
    uint64_t m_generation = 0;
    uint64_t m_occurrence = 0;
};

} // namespace infernux
