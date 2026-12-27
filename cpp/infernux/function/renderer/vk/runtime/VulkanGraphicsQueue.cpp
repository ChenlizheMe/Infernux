#include "VulkanGraphicsQueue.h"

#include "VkDeviceContext.h"
#include "VulkanBackendContext.h"
#include "VulkanRhiDevice.h"

#include <core/log/InxLog.h>

#include <algorithm>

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

void VulkanGraphicsQueue::Slot::ReleaseCompleted() noexcept
{
    if (receipt)
        receipt->Resolve(true);
    receipt.reset();
    retained.reset();
}

bool VulkanGraphicsQueue::Initialize()
{
    if (!m_context.Device().IsValid())
        return false;
    if (std::all_of(m_slots.begin(), m_slots.end(), [](const Slot &slot) { return slot.recording.Ready(); }))
        return true;

    const auto &indices = m_context.Device().GetQueueIndices();
    if (!indices.graphicsFamily.has_value())
        return false;

    VkDevice device = m_context.Device().GetDevice();
    for (auto &slot : m_slots) {
        if (!slot.recording.Initialize(device, *indices.graphicsFamily)) {
            INXLOG_ERROR("Vulkan backend could not initialize a graphics recording slot");
            Destroy();
            return false;
        }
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
        slot.recording.Destroy(device);
        slot.ReleaseCompleted();
        slot.ticket = {};
    }
}

bool VulkanGraphicsQueue::WaitSlot(Slot &slot)
{
    if (!slot.ticket.IsValid())
        return true;

    VkDevice device = m_context.Device().GetDevice();
    if (!slot.recording.Wait(device)) {
        INXLOG_ERROR("Vulkan backend graphics frame slot did not complete");
        return false;
    }
    m_context.Queues().MarkCompleted(slot.ticket);
    slot.ReleaseCompleted();
    slot.ticket = {};
    return true;
}

rhi::SubmissionTicket VulkanGraphicsQueue::Submit(const rhi::Backend::GraphicsRecorder &record,
                                                  std::shared_ptr<void> retained,
                                                  std::shared_ptr<rhi::WorkCompletionReceipt> receipt)
{
    if (!record || !Initialize())
        return {};

    Slot &slot = m_slots[m_nextSlot];
    m_nextSlot = (m_nextSlot + 1) % static_cast<uint32_t>(m_slots.size());
    if (!WaitSlot(slot))
        return {};

    VkDeviceContext &deviceContext = m_context.Device();
    VkDevice device = deviceContext.GetDevice();
    const auto commands = slot.recording.Begin();
    if (!commands) {
        INXLOG_ERROR("Vulkan backend could not begin a graphics recording command buffer");
        return {};
    }

    VulkanRhiDevice &rhiDevice = deviceContext.GetRhiDevice();
    VulkanRhiDevice::CommandEncoderContext encoderContext;
    encoderContext.device = &rhiDevice;
    encoderContext.commandBuffer = commands;
    record(rhiDevice.MakeCommandEncoder(encoderContext, commands));

    if (!slot.recording.End(device)) {
        INXLOG_ERROR("Vulkan backend could not end a graphics recording command buffer");
        return {};
    }

    const rhi::SubmissionTicket ticket = m_context.Queues().Reserve(rhi::QueueRole::Graphics);
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &commands;
    if (m_context.Queues().SubmitReserved(ticket, submit, slot.recording.Fence()) != VK_SUCCESS) {
        m_context.Queues().CancelReservation(ticket);
        INXLOG_ERROR("Vulkan backend could not submit the graphics recording");
        return {};
    }
    slot.ticket = ticket;
    slot.retained = std::move(retained);
    if (receipt)
        receipt->submission = ticket;
    slot.receipt = std::move(receipt);
    return ticket;
}

bool VulkanGraphicsQueue::Wait(rhi::SubmissionTicket ticket, uint64_t timeoutNanoseconds)
{
    if (!ticket.IsValid())
        return false;
    const bool complete = m_context.Queues().WaitWorkCompletion(ticket, timeoutNanoseconds);
    if (complete) {
        m_context.Queues().MarkCompleted(ticket);
        // Timeline completion releases the submission's dependencies. Slot
        // reuse still has to observe the fence before resetting it.
        for (auto &slot : m_slots)
            if (slot.ticket.IsValid() && slot.ticket.queue == ticket.queue && slot.ticket.serial <= ticket.serial)
                slot.ReleaseCompleted();
    }
    return complete;
}

} // namespace infernux::vk
