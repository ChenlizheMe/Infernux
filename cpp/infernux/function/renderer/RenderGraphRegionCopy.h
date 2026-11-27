#pragma once

#include "RenderGraphDescription.h"
#include "TextureRegionRenderer.h"
#include "rhi/CameraViewportTarget.h"
#include "rhi/RhiCommand.h"
#include "rhi/RhiDevice.h"
#include "rhi/RhiTexture.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_map>

namespace infernux
{

/// Backend-neutral region transfer and partial camera-viewport composition over
/// `rhi::CommandEncoder`. Single-sample format-identical color regions use native
/// texture transfer; depth and multisample regions route through `TextureRegionRenderer`.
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

    void PrepareViewportCopies(const rhi::CameraViewportTarget &viewport,
                               const std::shared_ptr<const rhi::RenderTextureGeneration> &cameraTarget,
                               const Texture &finalColor);

    void CopyRegion(const rhi::CommandEncoder &encoder, const Texture &source, const Texture &destination,
                    const rhi::TextureCopyRegion &region, rhi::SampleCount samples);

    void CopyRegion(const rhi::CommandEncoder &encoder, const Texture &source, const Texture &destination,
                    uint32_t sourceX, uint32_t sourceY, uint32_t destinationX, uint32_t destinationY,
                    uint32_t copyWidth, uint32_t copyHeight, rhi::SampleCount samples);

    void RestoreViewport(const rhi::CommandEncoder &encoder, const rhi::CameraViewportTarget &viewport,
                         const std::shared_ptr<const rhi::RenderTextureGeneration> &cameraTarget,
                         const std::optional<GraphPassDesc> &cameraClear, uint32_t width, uint32_t height);

    void PublishOutput(const rhi::CommandEncoder &encoder, const rhi::CameraViewportTarget &viewport,
                       const std::shared_ptr<const rhi::RenderTextureGeneration> &cameraTarget,
                       const Texture &finalColor, uint32_t width, uint32_t height);

  private:
    [[nodiscard]] static uint32_t RegionPipelineKey(rhi::PixelFormat format, rhi::SampleCount samples) noexcept
    {
        return (static_cast<uint32_t>(format) << 8u) | static_cast<uint32_t>(samples);
    }

    rhi::Device *m_device = nullptr;
    std::unordered_map<uint32_t, std::unique_ptr<TextureRegionRenderer>> m_regionRenderers;
};

} // namespace infernux
