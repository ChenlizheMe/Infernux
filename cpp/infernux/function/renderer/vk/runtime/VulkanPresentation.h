#pragma once

#include <function/renderer/rhi/RhiPresentation.h>

#include "VkTypes.h"

namespace infernux::vk
{

class VulkanBackendContext;

/// Vulkan presentation surface/swapchain owned by the backend.
///
/// The first step exposes the surface extent and format so the neutral host can
/// allocate a correctly sized screen target. Present will publish that target
/// to the swapchain once the host's screen composition path is ported.
class VulkanPresentation final : public rhi::Presentation
{
  public:
    explicit VulkanPresentation(VulkanBackendContext &context);
    ~VulkanPresentation() override;

    [[nodiscard]] rhi::PresentationInfo GetInfo() const override;
    [[nodiscard]] bool Resize(uint32_t width, uint32_t height) override;
    [[nodiscard]] bool Present(const std::shared_ptr<rhi::RenderTexture> &source) override;
    void Suspend() override;

  private:
    [[nodiscard]] bool EnsureSwapchain();
    [[nodiscard]] bool CreateCommandResources();
    void DestroyCommandResources() noexcept;

    VulkanBackendContext &m_context;
    VkCommandPool m_commandPool = VK_NULL_HANDLE;
    VkCommandBuffer m_commands = VK_NULL_HANDLE;
    VkFence m_fence = VK_NULL_HANDLE;
};

} // namespace infernux::vk
