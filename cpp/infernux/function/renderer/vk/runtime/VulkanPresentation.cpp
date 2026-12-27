#include "VulkanPresentation.h"

#include "RhiVulkanTypes.h"
#include "VkDeviceContext.h"
#include "VkSwapchainManager.h"
#include "VulkanBackendContext.h"
#include "VulkanRhiDevice.h"

#include <function/renderer/rhi/RhiRenderTexture.h>

#include <core/log/InxLog.h>

#include <algorithm>

namespace infernux::vk
{

VulkanPresentation::VulkanPresentation(VulkanBackendContext &context) : m_context(context)
{
    (void)EnsureSwapchain();
}

VulkanPresentation::~VulkanPresentation()
{
    if (m_context.Device().IsValid())
        m_recording.Destroy(m_context.Device().GetDevice());
}

bool VulkanPresentation::CreateCommandResources()
{
    if (m_recording.Ready())
        return true;
    if (!m_context.Device().IsValid())
        return false;
    const auto &indices = m_context.Device().GetQueueIndices();
    return indices.graphicsFamily && m_recording.Initialize(m_context.Device().GetDevice(), *indices.graphicsFamily);
}

bool VulkanPresentation::EnsureSwapchain()
{
    if (m_context.Presentation().IsValid())
        return true;
    if (!m_context.Device().IsValid() || m_context.Device().GetSurface() == VK_NULL_HANDLE)
        return false;

    const auto support = m_context.Device().QuerySwapchainSupport();
    uint32_t width = support.capabilities.currentExtent.width;
    uint32_t height = support.capabilities.currentExtent.height;
    if (width == 0 || width == UINT32_MAX)
        width = support.capabilities.minImageExtent.width;
    if (height == 0 || height == UINT32_MAX)
        height = support.capabilities.minImageExtent.height;
    width = std::clamp(width, support.capabilities.minImageExtent.width, support.capabilities.maxImageExtent.width);
    height = std::clamp(height, support.capabilities.minImageExtent.height, support.capabilities.maxImageExtent.height);
    if (!m_context.Presentation().Create(m_context.Device(), width, height)) {
        INXLOG_ERROR("Vulkan backend could not create the presentation swapchain");
        return false;
    }
    return true;
}

rhi::PresentationInfo VulkanPresentation::GetInfo() const
{
    auto &presentation = const_cast<VulkanBackendContext &>(m_context).Presentation();
    if (!presentation.IsValid())
        return {};
    const auto extent = presentation.GetExtent();
    return {extent.width, extent.height, rhi::FromVkFormat(presentation.GetImageFormat()),
            extent.width > 0 && extent.height > 0};
}

bool VulkanPresentation::Resize(uint32_t width, uint32_t height)
{
    if (width == 0 || height == 0)
        return false;
    if (!EnsureSwapchain())
        return false;
    return m_context.Presentation().Recreate(m_context.Device(), m_context.Queues(), width, height, {});
}

bool VulkanPresentation::Present(const std::shared_ptr<rhi::RenderTexture> &source)
{
    if (!source || !EnsureSwapchain() || !CreateCommandResources())
        return false;

    const auto generation = source->Acquire();
    if (!generation || !generation->color)
        return false;
    const auto info = GetInfo();
    if (!info.valid || generation->width != info.width || generation->height != info.height) {
        INXLOG_ERROR("Vulkan presentation source does not match the swapchain extent");
        return false;
    }

    uint32_t imageIndex = 0;
    const auto acquired = m_context.Presentation().AcquireNextImage(0, imageIndex);
    if (acquired != SwapchainResult::Success) {
        if (acquired != SwapchainResult::SkipFrame)
            INXLOG_WARN("Vulkan presentation could not acquire a swapchain image");
        return false;
    }

    VkDevice device = m_context.Device().GetDevice();
    const auto commands = m_recording.Begin();
    if (!commands)
        return false;

    const VkImage sourceImage = m_context.Device().GetRhiDevice().Resolve(generation->color->GetTexture());
    const VkImage destinationImage = m_context.Presentation().GetImage(imageIndex);
    if (sourceImage == VK_NULL_HANDLE || destinationImage == VK_NULL_HANDLE)
        return false;

    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageMemoryBarrier prepare[2]{};
    // A recorded graph publishes its output in a sampleable shader-read layout;
    // that is the contract the screen-composition path hands to Present.
    prepare[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    prepare[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    prepare[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    prepare[0].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    prepare[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    prepare[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    prepare[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    prepare[0].image = sourceImage;
    prepare[0].subresourceRange = range;

    prepare[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    prepare[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    prepare[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    prepare[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    prepare[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    prepare[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    prepare[1].image = destinationImage;
    prepare[1].subresourceRange = range;
    vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                         nullptr, 2, prepare);

    VkImageCopy copy{};
    copy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.extent = {info.width, info.height, 1};
    vkCmdCopyImage(commands, sourceImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, destinationImage,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

    VkImageMemoryBarrier presentBarrier{};
    presentBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    presentBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    presentBarrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    presentBarrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    presentBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    presentBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    presentBarrier.image = destinationImage;
    presentBarrier.subresourceRange = range;
    vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr,
                         0, nullptr, 1, &presentBarrier);

    if (!m_recording.End(device))
        return false;

    const VkSemaphore imageAvailable = m_context.Presentation().GetImageAvailableSemaphore(0);
    const VkSemaphore renderFinished = m_context.Presentation().GetRenderFinishedSemaphore(imageIndex);
    const VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.waitSemaphoreCount = 1;
    submit.pWaitSemaphores = &imageAvailable;
    submit.pWaitDstStageMask = &waitStage;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &commands;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &renderFinished;
    if (vkQueueSubmit(m_context.Device().GetGraphicsQueue(), 1, &submit, m_recording.Fence()) != VK_SUCCESS)
        return false;

    if (!m_recording.Wait(device))
        return false;
    const auto presented = m_context.Presentation().Present(m_context.Queues(), imageIndex, false);
    return presented == SwapchainResult::Success;
}

void VulkanPresentation::Suspend()
{
    // Swapchain destruction stays with VulkanBackendContext so presentation and
    // device lifetime remain ordered by the backend.
}

} // namespace infernux::vk
