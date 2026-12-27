#pragma once

#include <function/renderer/rhi/RhiBackend.h>

#include "VkTypes.h"

#include <memory>
#include <vector>

namespace infernux::vk
{

class VulkanBackendContext;

/// Backend-owned graphics recording lane.
///
/// One command pool and fence per frame slot allow recording the next frame
/// while the previous one is still executing. Tickets are reserved through
/// VulkanQueueManager, so completion is observed through the same queue
/// timelines as every other engine submission.
class VulkanGraphicsQueue final
{
  public:
    VulkanGraphicsQueue(VulkanBackendContext &context, uint32_t frameSlots);
    ~VulkanGraphicsQueue();

    VulkanGraphicsQueue(const VulkanGraphicsQueue &) = delete;
    VulkanGraphicsQueue &operator=(const VulkanGraphicsQueue &) = delete;

    [[nodiscard]] bool Initialize();
    void Destroy() noexcept;

    [[nodiscard]] rhi::SubmissionTicket Submit(const rhi::Backend::GraphicsRecorder &record,
                                               std::shared_ptr<void> retained = {},
                                               std::shared_ptr<rhi::WorkCompletionReceipt> receipt = {});
    [[nodiscard]] bool Wait(rhi::SubmissionTicket ticket, uint64_t timeoutNanoseconds);

  private:
    struct Slot
    {
        VkCommandPool commandPool = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkCommandBuffer commands = VK_NULL_HANDLE;
        rhi::SubmissionTicket ticket;
        std::shared_ptr<void> retained;
        std::shared_ptr<rhi::WorkCompletionReceipt> receipt;

        void ReleaseCompleted() noexcept;
    };

    [[nodiscard]] bool WaitSlot(Slot &slot);

    VulkanBackendContext &m_context;
    std::vector<Slot> m_slots;
    uint32_t m_nextSlot = 0;
};

} // namespace infernux::vk
