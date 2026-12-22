#pragma once

#include "FullscreenRenderer.h"
#include "MaterialPassPipeline.h"
#include "RenderGraphDescription.h"
#include "RenderGraphHandoff.h"
#include "RenderGraphIdentity.h"
#include "RenderGraphQueueOwnership.h"
#include "RenderGraphRaster.h"
#include "RenderGraphSchedule.h"
#include "RenderViewSchedule.h"
#include "rhi/ComputePassContext.h"
#include "rhi/RenderSubmissionPlan.h"
#include "rhi/RenderViewContext.h"
#include "rhi/RhiCommand.h"
#include "rhi/RhiDevice.h"
#include "rhi/RhiRasterPass.h"
#include "rhi/RhiRenderTexture.h"

#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace infernux::rhi
{
class BufferResource;
class ComputeHost;
} // namespace infernux::rhi

namespace infernux
{

class GraphFramePublication;
class RenderWorldFrame;
class RhiRenderGraphProgram;
struct GraphPreparedBindings;
class GraphTemporalHistories;
class SceneMeshVisibilityFrame;
struct CanonicalLightData;
struct GraphWorkViewBuffers;

struct GraphPassCompileInfo
{
    std::string name;
    GraphPassType type = GraphPassType::Raster;
    bool culled = true;
    GraphPassRetention reason = GraphPassRetention::Unreachable;
    rhi::DeviceId device = rhi::InvalidDeviceId;
    rhi::QueueRole queue = rhi::QueueRole::Graphics;
    rhi::SubmissionDomain submissionDomain = rhi::SubmissionDomain::Frame;
    rhi::RenderViewId view = rhi::InvalidRenderViewId;
};

struct GraphPassRenderingContract
{
    bool found = false;
    bool culled = true;
    bool depthReadOnly = false;
    GraphResourceHandle depthAttachment;
    rhi::GraphicsRenderingSignature attachments;
};

namespace raytracing
{
struct RayWorldGeometryBinding;
struct RayWorldMaterialPublication;
} // namespace raytracing

namespace lighting
{
struct ForwardPlusGraphWork;
}

namespace particle
{
struct ParticleViewGraphEmitter;
using ParticleViewGraphEmitters = std::vector<ParticleViewGraphEmitter>;
struct ParticleViewFrame;
} // namespace particle

/// Backend-neutral RHI RenderGraph compiler and executor. Shares identical
/// schedule compilation, transient aliasing, temporal history, raytracing read
/// bindings, and parameter updates across Vulkan and WebGPU RHI devices.
class SceneDepthResolveCache;

class RhiRenderGraph final
{
  public:
    using Texture = std::shared_ptr<const rhi::TextureResource>;

    struct ViewAttachments
    {
        Texture depth;
        Texture shadowAtlas;
        uint32_t shadowResolution = 0;
    };

    using ImportTexture = std::function<Texture(const GraphTextureDesc &)>;
    using RecordRaster = std::function<void(const rhi::GraphicsCommandEncoder &, const GraphCommandDesc &,
                                            const rhi::RasterPassDescription &, const MaterialPassPipelineDescriptor &,
                                            const rhi::TextureResource *, const rhi::TextureResource *)>;

    /// Engine renderers can lower a view into the same program used by
    /// authored render graphs. The caller supplies backend bindings and draw commands.
    RhiRenderGraph();
    [[nodiscard]] static GraphRasterPassPlan PrepareRasterPass(const RenderGraphDescription &graph,
                                                               const GraphPassDesc &pass, uint32_t width,
                                                               uint32_t height, const GraphTextureDesc *viewShadow,
                                                               std::string sunShadowMask);
    [[nodiscard]] RhiRenderGraphProgram &PreparedProgram() noexcept
    {
        return *m_program;
    }
    [[nodiscard]] bool CompilePrepared(rhi::DeviceId device, GraphResourceHandle output,
                                       const GraphPreparedBindings &bindings, std::string &error);
    [[nodiscard]] GraphTemporalHistories &TemporalHistories() noexcept
    {
        return *m_histories;
    }
    [[nodiscard]] const GraphTemporalHistories &TemporalHistories() const noexcept
    {
        return *m_histories;
    }
    void ConfigureScreenDirectionalShadow(const RenderGraphDescription &graph);
    /// Returns the shader's one-based directional light override, or zero for the first light.
    [[nodiscard]] uint32_t UpdateScreenDirectionalShadow(const std::vector<CanonicalLightData> &directional);
    void PrepareResourceHandoffs(const RenderGraphDescription &graph);
    [[nodiscard]] const GraphResourceHandoffs &ResourceHandoffs() const noexcept
    {
        return m_handoffs;
    }
    [[nodiscard]] const rhi::SubmissionPlan &SubmissionPlan() const noexcept;
    [[nodiscard]] const std::vector<uint32_t> &CompiledPassOrder() const noexcept;
    [[nodiscard]] std::vector<std::string> CompiledPassNames() const;
    [[nodiscard]] std::vector<GraphPassCompileInfo> PassCompileInfos() const;
    [[nodiscard]] GraphPassRenderingContract PassRenderingContract(std::string_view name) const noexcept;
    [[nodiscard]] const std::vector<GraphQueueOwnershipTransferInfo> &QueueOwnershipTransfers() const noexcept;
    [[nodiscard]] std::string DescribeCompiledGraph() const;
    [[nodiscard]] GraphPreviousFrameWaits PreviousFrameWaits(uint32_t batch) const noexcept;
    [[nodiscard]] bool HasExternalReleases(rhi::QueueRole queue) const noexcept;
    bool RecordExternalReleases(const rhi::CommandEncoder &encoder, rhi::QueueRole queue,
                                const ResolveGraphQueueBinding &resolve);
    /// Visit scheduled passes in order. Prepared bindings supply their concrete
    /// resources so the graph records transitions before invoking each pass.
    bool RecordCompiledBatch(uint32_t batch, const rhi::CommandEncoder &encoder, const GraphPassRecorder &record,
                             const ResolveGraphQueueBinding &resolve = {},
                             rhi::QueueRole borrowed = rhi::QueueRole::Count,
                             const GraphBatchPhaseObserver &observePhase = {}) const;

    /// Record the compiled plan serially on an encoder owned by the caller.
    void RecordOnQueue(const rhi::CommandEncoder &encoder, rhi::QueueRole queue, const GraphPassRecorder &record,
                       const ResolveGraphQueueBinding &resolve = {}) const;

    /// Replay a prepared graph on a borrowed backend encoder. The binding scope
    /// supplies attachments and observation hooks. The graph opens the pass,
    /// chooses the work to record, and advances through the compiled batch.
    template <typename Recording>
    bool RecordPreparedBatch(uint32_t batch, Recording &recording, rhi::QueueRole borrowed = rhi::QueueRole::Count,
                             const GraphBatchPhaseObserver &observePhase = {}) const
    {
        const auto &encoder = recording.Encoder();
        return RecordCompiledBatch(
            batch, encoder,
            [&](const GraphPassRecording &prepared) {
                auto pass = recording.BindPass(prepared);
                RecordPreparedPass(encoder, prepared, pass);
            },
            recording.ResourceResolver(), borrowed, observePhase);
    }

    /// Replay the compiled batches in a single borrowed encoder when the host
    /// presents one queue to the graph, as in WebGPU.
    template <typename Recording> void RecordPreparedOnQueue(Recording &recording, rhi::QueueRole queue) const
    {
        if (queue == rhi::QueueRole::Count)
            throw std::invalid_argument("Serial graph recording needs the encoder queue");
        for (const auto &batch : SubmissionPlan().batches)
            RecordPreparedBatch(batch.index, recording, queue);
    }

    class ComputePassBuilder
    {
      public:
        [[nodiscard]] GraphResourceHandle ImportBuffer(std::string_view name, rhi::BufferHandle buffer, uint64_t bytes);
        void ReadStorageBuffer(GraphResourceHandle buffer);
        void ReadUniformBuffer(GraphResourceHandle buffer);
        void ReadIndirectBuffer(GraphResourceHandle buffer);
        [[nodiscard]] GraphResourceHandle WriteStorageBuffer(GraphResourceHandle buffer);
        [[nodiscard]] GraphResourceHandle ReadWrite(GraphResourceHandle buffer, rhi::PipelineStage stages);

      private:
        friend class RhiRenderGraph;
        ComputePassBuilder(RhiRenderGraph &graph, uint32_t pass) : m_graph(graph), m_pass(pass)
        {
        }
        void Read(GraphResourceHandle buffer, rhi::Access access, rhi::PipelineStage stages);
        [[nodiscard]] GraphResourceHandle Write(GraphResourceHandle buffer, rhi::PipelineStage stages);

        RhiRenderGraph &m_graph;
        uint32_t m_pass;
    };

    using ComputeWorkSetup = std::function<rhi::ComputePassExecuteCallback(ComputePassBuilder &)>;

    /// Engine-authored compute stages use scoped graph handles and borrowed RHI resources.
    explicit RhiRenderGraph(rhi::Device &device);
    GraphPassHandle AddComputeWorkPass(const std::string &name, const ComputeWorkSetup &setup);
    void SetSubmissionBoundaryBefore(GraphPassHandle pass);
    [[nodiscard]] bool CompileComputePasses();
    [[nodiscard]] const rhi::SubmissionPlan &ComputeSubmissionPlan() const noexcept;
    void RecordComputeBatch(const rhi::CommandEncoder &encoder, uint32_t batch) const;

    explicit RhiRenderGraph(rhi::Device &device, std::shared_ptr<FullscreenRendererHost> fullscreenHost,
                            SceneDepthResolveCache &depthPrograms, rhi::ComputeHost *computeHost = nullptr,
                            std::shared_ptr<FullscreenPipelineCache> pipelines = {});
    ~RhiRenderGraph();

    RhiRenderGraph(const RhiRenderGraph &) = delete;
    RhiRenderGraph &operator=(const RhiRenderGraph &) = delete;

    /// External texture generations and material reads belong to the compiled view.
    bool Apply(std::shared_ptr<const RenderGraphDescription> graph, const rhi::RenderViewContext &view,
               const ImportTexture &imports = {}, const std::optional<GraphPassDesc> &cameraClear = {},
               std::shared_ptr<const rhi::RenderTextureGeneration> output = {}, const glm::vec4 &rect = {0, 0, 1, 1},
               bool sampleParticleDepth = false, std::vector<MaterialTextureRead> materialReads = {},
               std::shared_ptr<const particle::ParticleViewGraphEmitters> particleEmitters = {});

    void UpdateParameters(const std::vector<GraphParameterBlockUpdate> &updates);

    void PrepareWorkReads(const GraphWorkViewBuffers &view, const raytracing::RayWorldGeometryBinding &rays,
                          const std::shared_ptr<const raytracing::RayWorldMaterialPublication> &materials);

    void CollectRenderTextureInitializations(rhi::RenderTextureInitializations &pending) const;

    /// Record a described view serially, borrowing the caller's graphics queue.
    /// SubmissionPlan retains the logical queue preferences of the passes.
    void Record(const rhi::CommandEncoder &encoder, const FullscreenViewResources &view,
                const raytracing::RayWorldGeometryBinding &rays,
                const raytracing::RayWorldMaterialPublication *worldRayMaterials, const RecordRaster &raster,
                const lighting::ForwardPlusGraphWork *forwardPlus = nullptr,
                const SceneMeshVisibilityFrame *visibility = nullptr,
                const particle::ParticleViewFrame *particles = nullptr);

    [[nodiscard]] std::shared_ptr<void> RetainWorkStorage() const;
    [[nodiscard]] std::shared_ptr<GraphBufferCapture> CaptureBuffer(const std::string &name);
    [[nodiscard]] std::shared_ptr<GraphFramePublication>
    PreparePublication(const GraphEventInterests &interests,
                       const std::function<std::shared_ptr<GraphEventViewSample>()> &sample);

    void AcceptHistory();
    void InvalidateHistory() noexcept;
    void UpdateRayHistory(const RenderWorldFrame &world, const raytracing::RayWorldGeometryBinding &rays,
                          const std::shared_ptr<const raytracing::RayWorldMaterialPublication> &materials);

    [[nodiscard]] uint32_t AcceptedSampleIndex() const noexcept;
    [[nodiscard]] uint32_t AcceptedRayGeometry() const noexcept;
    [[nodiscard]] uint32_t RayViewFlags() const noexcept;
    [[nodiscard]] const RenderGraphDescription &Description() const noexcept;
    [[nodiscard]] const rhi::RenderViewContext &GetRenderViewContext() const noexcept;
    [[nodiscard]] Texture GetTexture(const std::string &name) const;
    [[nodiscard]] const ViewAttachments &GetViewAttachments() const noexcept;
    [[nodiscard]] Texture Output() const;
    [[nodiscard]] const std::vector<uint32_t> &ExecutionOrder() const noexcept;
    [[nodiscard]] const MaterialPassPipelineDescriptor &GetMaterialPass(uint32_t pass) const;
    [[nodiscard]] const rhi::TextureResource *GetParticleDepth(uint32_t pass) const;
    [[nodiscard]] RenderViewAccess GetResourceAccess() const;

  private:
    template <typename Binding>
    void RecordPreparedPass(const rhi::CommandEncoder &encoder, const GraphPassRecording &prepared,
                            Binding &binding) const
    {
        auto *adapter = binding.Adapter();
        const auto &work = *prepared.work;
        const auto replay = work.Prepare(PassName(prepared.pass), prepared.raster, work.Enabled(adapter),
                                         [&] { return binding.HasDraws(); });
        binding.BeginReplay(replay);
        ReplayGraphPass(encoder, replay, [&](const rhi::GraphicsCommandEncoder &graphics, bool hasCommands) {
            binding.BeginBody(hasCommands);
            if (hasCommands)
                RecordPassWork(prepared.pass, encoder, replay.name, adapter, binding.Transfer(),
                               binding.DispatchObserver(), graphics);
            binding.EndBody(hasCommands);
        });
    }

    [[nodiscard]] const char *PassName(uint32_t pass) const noexcept;
    void RecordPassWork(uint32_t head, const rhi::CommandEncoder &encoder, const char *name, void *adapter,
                        rhi::TransferCommandEncoder transfer, const rhi::ComputePassContext::DispatchObserver &observe,
                        const rhi::GraphicsCommandEncoder &graphics) const;

    struct ComputeGraph;
    struct Impl;
    std::unique_ptr<RhiRenderGraphProgram> m_program;
    std::unique_ptr<GraphTemporalHistories> m_histories;
    std::string m_screenShadowHistory;
    uint64_t m_screenShadowLight = 0;
    uint32_t m_screenShadowMode = 0;
    bool m_screenShadowCanOverride = false;
    GraphResourceHandoffs m_handoffs;
    std::unique_ptr<Impl> m_impl;
    std::unique_ptr<ComputeGraph> m_computeGraph;
};

} // namespace infernux
