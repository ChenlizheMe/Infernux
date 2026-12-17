#pragma once

#include "RenderGraphDescription.h"
#include "RenderGraphTransfer.h"
#include "TextureRegionRenderer.h"
#include "rhi/CameraViewportTarget.h"
#include "rhi/RhiCommand.h"
#include "rhi/RhiDevice.h"
#include "rhi/RhiTexture.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <unordered_map>

namespace infernux
{

enum class GraphViewportCopyDirection
{
    Restore,
    Publish
};

struct GraphViewportCopyPlan
{
    bool color = false;
    bool multisampleColor = false;
    bool depth = false;
};

[[nodiscard]] inline GraphViewportCopyPlan PlanGraphViewportCopies(const rhi::CameraViewportTarget &viewport,
                                                                   GraphViewportCopyDirection direction,
                                                                   bool clearColor = false, bool clearDepth = false)
{
    const auto &output = viewport.Output();
    if (!output)
        return {};
    const bool partial = viewport.IsPartial();
    if (direction == GraphViewportCopyDirection::Restore)
        return {partial && !clearColor, false, partial && output->depth && !clearDepth};
    return {true, partial && output->multisampleColor, partial && output->depth};
}

[[nodiscard]] inline rhi::TextureCopyRegion GraphViewportCopyRegion(const rhi::CameraViewportTarget &viewport,
                                                                    rhi::TextureAspect aspect,
                                                                    GraphViewportCopyDirection direction)
{
    if (aspect == rhi::TextureAspect::Depth && rhi::IsStencilFormat(viewport.Output()->description.depthFormat))
        aspect = rhi::TextureAspect::DepthStencil;
    rhi::TextureCopyRegion region{aspect, 0, 0, 0, 0, viewport.Width(), viewport.Height(), 1};
    if (direction == GraphViewportCopyDirection::Restore) {
        region.sourceX = viewport.X();
        region.sourceY = viewport.Y();
    } else {
        region.destinationX = viewport.X();
        region.destinationY = viewport.Y();
    }
    return region;
}

/// Backend-neutral region transfer and partial camera-viewport composition over
/// `rhi::CommandEncoder`. Single-sample format-identical color regions use native
/// texture transfer. Depth and multisample regions route through `TextureRegionRenderer`.
class RenderGraphRegionCopier final
{
  public:
    using Texture = std::shared_ptr<const rhi::TextureResource>;

    explicit RenderGraphRegionCopier(rhi::Device &device) noexcept : m_device(&device)
    {
    }

    void ClearBindings();

    [[nodiscard]] static bool CanTransferRegion(rhi::PixelFormat source, rhi::PixelFormat destination,
                                                rhi::SampleCount samples) noexcept;

    void PrepareRegionCopy(const Texture &source, const Texture &destination, rhi::SampleCount samples);

    void CopyRegion(const rhi::CommandEncoder &encoder, const Texture &source, const Texture &destination,
                    const rhi::TextureCopyRegion &region, rhi::SampleCount samples);

  private:
    [[nodiscard]] static uint32_t RegionPipelineKey(rhi::PixelFormat format, rhi::SampleCount samples) noexcept
    {
        return (static_cast<uint32_t>(format) << 8u) | static_cast<uint32_t>(samples);
    }

    rhi::Device *m_device = nullptr;
    std::unordered_map<uint32_t, std::unique_ptr<TextureRegionRenderer>> m_regionRenderers;
};

[[nodiscard]] inline GraphTransferPlan PrepareGraphViewportTransfer(const rhi::CameraViewportTarget &viewport,
                                                                    rhi::TextureAspect aspect,
                                                                    GraphViewportCopyDirection direction,
                                                                    const rhi::TextureDesc &destination)
{
    const auto region = GraphViewportCopyRegion(viewport, aspect, direction);
    const bool complete = region.destinationX == 0 && region.destinationY == 0 && region.width == destination.width &&
                          region.height == destination.height && !rhi::IsStencilFormat(destination.format);
    return {GraphCommandType::CopyTexture,
            "CameraViewport",
            "CameraViewportDestination",
            region,
            complete,
            destination.samples};
}

} // namespace infernux
