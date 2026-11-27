#pragma once

#include "FullscreenRenderer.h"
#include "MaterialPassPipeline.h"
#include "RenderGraphDescription.h"
#include "RenderViewSchedule.h"
#include "rhi/RenderViewContext.h"
#include "rhi/RhiCommand.h"
#include "rhi/RhiDevice.h"
#include "rhi/RhiRasterPass.h"

#include <functional>
#include <memory>
#include <optional>
#include <string>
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

namespace raytracing
{
struct RayWorldGeometryBinding;
struct RayWorldMaterialPublication;
} // namespace raytracing

/// Backend-neutral RHI RenderGraph compiler and executor. Shares identical
/// schedule compilation, transient aliasing, temporal history, raytracing read
/// bindings, and parameter updates across Vulkan and WebGPU RHI devices.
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
    using RecordRaster =
        std::function<void(const rhi::GraphicsCommandEncoder &, const GraphCommandDesc &,
                           const rhi::RasterPassDescription &, const MaterialPassPipelineDescriptor &,
                           const rhi::TextureResource *, const rhi::TextureResource *)>;

    explicit RhiRenderGraph(rhi::Device &device, std::shared_ptr<FullscreenRendererHost> fullscreenHost,
                            rhi::ComputeHost *computeHost = nullptr,
                            std::shared_ptr<FullscreenPipelineCache> pipelines = {});
    ~RhiRenderGraph();

    RhiRenderGraph(const RhiRenderGraph &) = delete;
    RhiRenderGraph &operator=(const RhiRenderGraph &) = delete;

    /// External texture generations and material reads belong to the compiled view.
    bool Apply(std::shared_ptr<const RenderGraphDescription> graph, const rhi::RenderViewContext &view,
               const ImportTexture &imports = {}, const std::optional<GraphPassDesc> &cameraClear = {},
               std::shared_ptr<const rhi::RenderTextureGeneration> output = {}, const glm::vec4 &rect = {0, 0, 1, 1},
               bool sampleParticleDepth = false, std::vector<MaterialTextureRead> materialReads = {});

    void UpdateParameters(const std::vector<GraphParameterBlockUpdate> &updates);

    void PrepareWorkReads(const raytracing::RayWorldGeometryBinding &rays,
                          const std::shared_ptr<const raytracing::RayWorldMaterialPublication> &materials);

    void Record(const rhi::CommandEncoder &encoder, const FullscreenViewResources &view,
                const raytracing::RayWorldGeometryBinding &rays,
                const raytracing::RayWorldMaterialPublication *worldRayMaterials, const RecordRaster &raster);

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
    [[nodiscard]] RenderViewAccess GetResourceAccess() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace infernux
