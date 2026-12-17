#include "VulkanGraphicsQueue.h"

#include "VkDeviceContext.h"
#include "VulkanBackendContext.h"
#include "VulkanRhiDevice.h"

#include <core/log/InxLog.h>

#include <algorithm>
#include <limits>

namespace infernux::vk
{

VulkanGraphicsQueue::VulkanGraphicsQueue(VulkanBackendContext &context, uint32_t frameSlots)
    : m_context(context), m_slots(std::max(1u, frameSlots))
{
}

VulkanGraphicsQueue::~VulkanGraphicsQueue()
{
    Destroy();
}

bool VulkanGraphicsQueue::Initialize()
{
    if (!m_context.Device().IsValid())
        return false;
    if (std::all_of(m_slots.begin(), m_slots.end(), [](const Slot &slot) {
            return slot.commandPool != VK_NULL_HANDLE && slot.fence != VK_NULL_HANDLE;
        }))
        return true;

    const auto &indices = m_context.Device().GetQueueIndices();
    if (!indices.graphicsFamily.has_value())
        return false;

    VkDevice device = m_context.Device().GetDevice();
    for (auto &slot : m_slots) {
        if (slot.commandPool == VK_NULL_HANDLE) {
            VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            poolInfo.queueFamilyIndex = *indices.graphicsFamily;
            if (vkCreateCommandPool(device, &poolInfo, nullptr, &slot.commandPool) != VK_SUCCESS) {
                INXLOG_ERROR("Vulkan backend could not create a graphics recording command pool");
                Destroy();
                return false;
            }
        }
        if (slot.fence == VK_NULL_HANDLE) {
            VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
            if (vkCreateFence(device, &fenceInfo, nullptr, &slot.fence) != VK_SUCCESS) {
                INXLOG_ERROR("Vulkan backend could not create a graphics recording fence");
                Destroy();
                return false;
            }
        }
        slot.inFlight = false;
    }
    return true;
}

void VulkanGraphicsQueue::Destroy() noexcept
{
    if (!m_context.Device().IsValid())
        return;
    VkDevice device = m_context.Device().GetDevice();
    m_context.Device().WaitIdle();
    for (auto &slot : m_slots) {
        if (slot.fence != VK_NULL_HANDLE) {
            vkDestroyFence(device, slot.fence, nullptr);
            slot.fence = VK_NULL_HANDLE;
        }
        if (slot.commandPool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device, slot.commandPool, nullptr);
            slot.commandPool = VK_NULL_HANDLE;
        }
        slot.inFlight = false;
    }
}

bool VulkanGraphicsQueue::WaitSlot(Slot &slot)
{
    if (!slot.inFlight)
        return true;

    VkDevice device = m_context.Device().GetDevice();
    const VkResult waited = vkWaitForFences(device, 1, &slot.fence, VK_TRUE, std::numeric_limits<uint64_t>::max());
    if (waited != VK_SUCCESS) {
        INXLOG_ERROR("Vulkan backend graphics frame slot did not complete");
        return false;
    }
    slot.inFlight = false;
    vkResetCommandPool(device, slot.commandPool, 0);
    return vkResetFences(device, 1, &slot.fence) == VK_SUCCESS;
}

rhi::SubmissionTicket VulkanGraphicsQueue::Submit(const rhi::Backend::GraphicsRecorder &record,
                                                  std::shared_ptr<void> retained,
                                                  std::shared_ptr<rhi::WorkCompletionReceipt> receipt)
{
    (void)retained;
    (void)receipt;
    if (!record || !Initialize())
        return {};

    Slot &slot = m_slots[m_nextSlot];
    m_nextSlot = (m_nextSlot + 1) % static_cast<uint32_t>(m_slots.size());
    if (!WaitSlot(slot))
        return {};

    VkDeviceContext &deviceContext = m_context.Device();
    VkDevice device = deviceContext.GetDevice();
    if (vkResetFences(device, 1, &slot.fence) != VK_SUCCESS)
        return {};

    VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocate.commandPool = slot.commandPool;
    allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate.commandBufferCount = 1;
    VkCommandBuffer commands = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(device, &allocate, &commands) != VK_SUCCESS) {
        INXLOG_ERROR("Vulkan backend could not allocate a graphics recording command buffer");
        return {};
    }

    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(commands, &begin) != VK_SUCCESS) {
        INXLOG_ERROR("Vulkan backend could not begin a graphics recording command buffer");
        return {};
    }

    VulkanRhiDevice &rhiDevice = deviceContext.GetRhiDevice();
    VulkanRhiDevice::CommandEncoderContext encoderContext;
    encoderContext.device = &rhiDevice;
    encoderContext.commandBuffer = commands;
    record(rhiDevice.MakeCommandEncoder(encoderContext, commands));

    if (vkEndCommandBuffer(commands) != VK_SUCCESS) {
        INXLOG_ERROR("Vulkan backend could not end a graphics recording command buffer");
        return {};
    }

    const rhi::SubmissionTicket ticket = m_context.Queues().Reserve(rhi::QueueRole::Graphics);
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &commands;
    if (m_context.Queues().SubmitReserved(ticket, submit, slot.fence) != VK_SUCCESS) {
        m_context.Queues().CancelReservation(ticket);
        INXLOG_ERROR("Vulkan backend could not submit the graphics recording");
        return {};
    }
    slot.inFlight = true;
    return ticket;
}

bool VulkanGraphicsQueue::Wait(rhi::SubmissionTicket ticket, uint64_t timeoutNanoseconds)
{
    if (!ticket.IsValid())
        return false;
    const bool complete = m_context.Queues().WaitWorkCompletion(ticket, timeoutNanoseconds);
    if (complete)
        m_context.Queues().MarkCompleted(ticket);
    return complete;
}

} // namespace infernux::vk
