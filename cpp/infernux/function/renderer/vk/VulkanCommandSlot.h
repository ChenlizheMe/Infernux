#pragma once

#include "VkTypes.h"

namespace infernux::vk
{

/// Single-submit recording resources. The queue owner waits for the
/// accepted submission before recording again or destroying the slot.
class VulkanCommandSlot final
{
  public:
    VulkanCommandSlot() = default;
    VulkanCommandSlot(const VulkanCommandSlot &) = delete;
    VulkanCommandSlot &operator=(const VulkanCommandSlot &) = delete;

    [[nodiscard]] bool Ready() const noexcept
    {
        return m_fence != VK_NULL_HANDLE;
    }

    [[nodiscard]] bool Initialize(VkDevice device, uint32_t family)
    {
        if (Ready())
            return true;
        VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pool.queueFamilyIndex = family;
        if (vkCreateCommandPool(device, &pool, nullptr, &m_pool) != VK_SUCCESS)
            return false;

        VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocate.commandPool = m_pool;
        allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate.commandBufferCount = 1;
        VkFenceCreateInfo fence{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if (vkAllocateCommandBuffers(device, &allocate, &m_commands) != VK_SUCCESS ||
            vkCreateFence(device, &fence, nullptr, &m_fence) != VK_SUCCESS) {
            vkDestroyCommandPool(device, m_pool, nullptr);
            m_pool = VK_NULL_HANDLE;
            m_commands = VK_NULL_HANDLE;
            m_fence = VK_NULL_HANDLE;
            return false;
        }
        return true;
    }

    void Destroy(VkDevice device) noexcept
    {
        if (!Ready())
            return;
        vkDestroyFence(device, m_fence, nullptr);
        vkDestroyCommandPool(device, m_pool, nullptr);
        m_pool = VK_NULL_HANDLE;
        m_commands = VK_NULL_HANDLE;
        m_fence = VK_NULL_HANDLE;
    }

    [[nodiscard]] VkCommandBuffer Begin() const
    {
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkResetCommandBuffer(m_commands, 0) != VK_SUCCESS || vkBeginCommandBuffer(m_commands, &begin) != VK_SUCCESS)
            return VK_NULL_HANDLE;
        return m_commands;
    }

    [[nodiscard]] bool End(VkDevice device) const
    {
        return vkEndCommandBuffer(m_commands) == VK_SUCCESS && vkResetFences(device, 1, &m_fence) == VK_SUCCESS;
    }

    [[nodiscard]] VkFence Fence() const noexcept
    {
        return m_fence;
    }

    [[nodiscard]] bool Wait(VkDevice device) const
    {
        return vkWaitForFences(device, 1, &m_fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
    }

  private:
    VkCommandPool m_pool = VK_NULL_HANDLE;
    VkCommandBuffer m_commands = VK_NULL_HANDLE;
    VkFence m_fence = VK_NULL_HANDLE;
};

} // namespace infernux::vk
