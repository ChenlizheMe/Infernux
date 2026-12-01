/**
 * @file VmaContext.h
 * @brief Initialize and expose the Vulkan Memory Allocator.
 *
 * VMA suballocates device memory and chooses heaps according to the requested
 * memory usage and the device's available memory types.
 */

#pragma once

#include "VulkanBackendApi.h"

#include <cstddef>
#include <cstdint>
#include <vk_mem_alloc.h>

namespace infernux
{
namespace vk
{

struct VmaRuntimeStatistics
{
    uint64_t allocationBytes = 0;
    uint64_t blockBytes = 0;
    uint64_t deviceLocalAllocationBytes = 0;
    uint64_t deviceLocalUsageBytes = 0;
    uint64_t deviceLocalBudgetBytes = 0;
    size_t allocationCount = 0;
};

/**
 * @brief Create a VmaAllocator for the given Vulkan instance/device.
 *
 * Call once after VkDevice creation. The returned allocator must be
 * destroyed with DestroyVmaAllocator() before destroying the VkDevice.
 *
 * @param instance  Vulkan instance handle
 * @param physicalDevice Physical device handle
 * @param device    Logical device handle
 * @return Valid VmaAllocator, or VK_NULL_HANDLE on failure
 */
[[nodiscard]] VmaAllocator CreateVmaAllocator(VkInstance instance, VkPhysicalDevice physicalDevice, VkDevice device);

/**
 * @brief Destroy a VmaAllocator.
 *
 * All VMA allocations must be freed before calling this.
 *
 * @param allocator The allocator to destroy (may be VK_NULL_HANDLE)
 */
void DestroyVmaAllocator(VmaAllocator allocator);

[[nodiscard]] INFERNUX_VULKAN_BACKEND_API VmaRuntimeStatistics
QueryVmaRuntimeStatistics(VmaAllocator allocator, VkPhysicalDevice physicalDevice);

} // namespace vk
} // namespace infernux
