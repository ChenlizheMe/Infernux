#pragma once

#include "RayLitMaterials.h"
#include "RayTexturePageRenderer.h"

#include <core/threading/FrameWorkOwner.h>
#include <function/renderer/rhi/RhiUpload.h>

#include <array>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace infernux
{
class RenderWorldFrame;
struct ShaderTargetCode;
namespace rhi
{
class BufferResource;
}
} // namespace infernux

namespace infernux::raytracing
{

class RayWorldMaterialRequest;
class RayWorldMaterialBuild;
class RayWorldMaterialAtlas;

struct RayWorldMaterialPublication
{
    std::shared_ptr<const rhi::BufferResource> materials;
    std::array<std::shared_ptr<const rhi::TextureGpuView>, 2> pages;
    std::shared_ptr<const RayWorldMaterialAtlas> atlas;
};

struct RayWorldMaterialBinding
{
    std::shared_ptr<const RayWorldMaterialPublication> value;
    bool pending = false;
    std::string error;
};

using ResolveRayPlaceholderTexture = std::function<std::shared_ptr<const rhi::TextureGpuView>(RayTexturePageClass)>;
using CollectRayPageTiming = std::function<std::optional<uint64_t>(const rhi::WorkCompletionReceipt &)>;

struct RaySourceTextureLease
{
    std::shared_ptr<const rhi::TextureGpuViewSlot> slot;
};

using ResolveRayWorldTexture =
    std::function<std::optional<RayLitTexture>(const InxMaterial &, const RendererParameterBlock *, std::string_view,
                                               const std::shared_ptr<RaySourceTextureLease> &)>;

/// A reusable one-texel array for a class used only by constant descriptors.
[[nodiscard]] rhi::TextureUploadRequest RayPlaceholderTextureUpload(RayTexturePageClass pageClass) noexcept;

/// Owns material preparation and budgeted page normalization on the frame-work owner.
/// The backend records the prepared raster stripes and observes their actual submission receipts.
class RayWorldMaterials final
{
  public:
    RayWorldMaterials(FrameWorkOwner &owner, rhi::Device &device, ResolveRayWorldTexture resolver,
                      ResolveRayPlaceholderTexture placeholders, uint64_t atlasByteBudget);
    ~RayWorldMaterials();

    RayWorldMaterials(const RayWorldMaterials &) = delete;
    RayWorldMaterials &operator=(const RayWorldMaterials &) = delete;

    [[nodiscard]] RayWorldMaterialBinding Acquire(const std::shared_ptr<const RenderWorldFrame> &world,
                                                  const std::shared_ptr<const ShaderTargetCode> &program,
                                                  uint64_t textureContentGeneration,
                                                  std::shared_ptr<const RayWorldMaterialRequest> &request);
    [[nodiscard]] std::string DescribePreparation(const std::shared_ptr<const RayWorldMaterialRequest> &request) const;
    [[nodiscard]] std::shared_ptr<RayTexturePageBatch> PreparePageBatch();
    /// Submitters retain the batch through its accepted GPU work and give its receipt the real queue ticket.
    [[nodiscard]] bool AcceptPageBatch(const RayTexturePageBatch &batch, CollectRayPageTiming timing = {}) noexcept;
    /// Report a synchronous recording or submission failure for the batch just prepared by this owner.
    void FailPageBatch() noexcept;

    [[nodiscard]] FrameWorkOwner::SourceId PreparationSource() const noexcept
    {
        return m_source;
    }

  private:
    void Observe();
    [[nodiscard]] FrameWorkFacts Describe();
    bool Advance();
    bool AdvanceCpu(const std::shared_ptr<RayWorldMaterialRequest> &request);
    [[nodiscard]] bool TryPublishInline(const std::shared_ptr<RayWorldMaterialRequest> &request);
    [[nodiscard]] uint64_t AvailableAtlasBytes();

    FrameWorkOwner &m_owner;
    rhi::Device &m_device;
    RayTexturePageRenderer m_pageRenderer;
    ResolveRayWorldTexture m_resolve;
    ResolveRayPlaceholderTexture m_placeholder;
    uint64_t m_atlasByteBudget;
    double m_pageNanosecondsPerPixel = 4.0;
    bool m_hasPageTiming = false;
    FrameWorkOwner::SourceId m_source = 0;
    uint64_t m_revision = 0;
    struct ProgramLayout
    {
        std::weak_ptr<const ShaderTargetCode> program;
        std::weak_ptr<const RayLitMaterialLayout> layout;
    };
    std::vector<ProgramLayout> m_layouts;
    std::vector<std::weak_ptr<RayWorldMaterialRequest>> m_requests;
    std::deque<std::weak_ptr<RayWorldMaterialRequest>> m_waiting;
    std::shared_ptr<const RayWorldMaterialRequest> m_lastCompletedRequest;
    std::vector<std::weak_ptr<const RayWorldMaterialAtlas>> m_atlases;
    std::deque<std::shared_ptr<const RayWorldMaterialAtlas>> m_residentAtlases;
    std::array<std::shared_ptr<const rhi::TextureGpuView>, 2> m_emptyPages;
    std::unique_ptr<RayWorldMaterialBuild> m_active;
};

} // namespace infernux::raytracing
