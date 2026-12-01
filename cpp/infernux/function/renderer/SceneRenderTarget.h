#pragma once

#include "rhi/RhiDescriptors.h"
#include "rhi/RhiSubmission.h"
#include "rhi/RhiTypes.h"

#include <cstdint>
#include <memory>

namespace infernux
{

class GpuRetirementQueue;
namespace rhi
{
class RendererBackendHost;
struct RenderTextureGeneration;
} // namespace rhi

/**
 * @brief Manages an offscreen render target for scene rendering.
 *
 * Owns RHI color, optional MSAA color, depth, and editor outline-mask
 * generations and publishes a displayable ImGui texture identifier.
 */
class SceneRenderTarget
{
  public:
    explicit SceneRenderTarget(rhi::RendererBackendHost *backend);
    ~SceneRenderTarget();

    SceneRenderTarget(const SceneRenderTarget &) = delete;
    SceneRenderTarget &operator=(const SceneRenderTarget &) = delete;

    bool Initialize(uint32_t width, uint32_t height, rhi::FilterMode filter = rhi::FilterMode::Linear);

    [[nodiscard]] rhi::FilterMode GetFilterMode() const;

    /// Adopt an existing allocation for an offscreen camera. No copy, second
    /// allocation, ImGui descriptor or editor outline target is created.
    void BindAttachments(std::shared_ptr<const rhi::RenderTextureGeneration> attachments);

    [[nodiscard]] const std::shared_ptr<const rhi::RenderTextureGeneration> &GetAttachments() const noexcept
    {
        return m_attachments;
    }

    [[nodiscard]] const std::shared_ptr<const rhi::RenderTextureGeneration> &GetOutlineAttachments() const noexcept
    {
        return m_outlineAttachments;
    }

    [[nodiscard]] uint64_t GetImGuiTextureId() const noexcept
    {
        return m_imguiTextureId;
    }
    void SetDisplayEncoded(bool encoded);
    /// Transient GUI recording state; accepted pixels remain the fallback.
    void SetRecordingDisplayEncoded(bool encoded);
    void RestoreDisplayEncoding();

    [[nodiscard]] uint32_t GetWidth() const noexcept
    {
        return m_width;
    }
    [[nodiscard]] uint32_t GetHeight() const noexcept
    {
        return m_height;
    }

    [[nodiscard]] bool IsReady() const noexcept
    {
        return m_isInitialized;
    }

    [[nodiscard]] rhi::SampleCount GetMsaaSamples() const noexcept
    {
        return m_msaaSamples;
    }

    void SetMsaaSamples(rhi::SampleCount samples) noexcept
    {
        m_msaaSamples = samples;
    }

    [[nodiscard]] bool IsMsaaEnabled() const noexcept
    {
        return m_msaaSamples != rhi::SampleCount::One;
    }

    [[nodiscard]] rhi::PixelFormat GetColorFormat() const;
    [[nodiscard]] rhi::PixelFormat GetDepthFormat() const;

    /// Attachment texel payload; driver allocation padding is excluded.
    [[nodiscard]] uint64_t GetResidentBytes() const;
    [[nodiscard]] uint64_t GetMsaaColorResidentBytes() const;

    void Cleanup();

    void RetireResourcesAfter(GpuRetirementQueue &retirementQueue, rhi::SubmissionSerial retirementSerial);

  private:
    void CleanupResources();
    void ClearBorrowedState();
    [[nodiscard]] bool HasOwnedResources() const noexcept;

    rhi::RendererBackendHost *m_backend = nullptr;
    bool m_displayEncoded = false;
    std::shared_ptr<const rhi::RenderTextureGeneration> m_attachments;
    std::shared_ptr<const rhi::RenderTextureGeneration> m_outlineAttachments;

    uint32_t m_width = 0;
    uint32_t m_height = 0;
    bool m_isInitialized = false;
    rhi::SampleCount m_msaaSamples = rhi::SampleCount::Four;
    uint64_t m_imguiTextureId = 0;
};

} // namespace infernux
