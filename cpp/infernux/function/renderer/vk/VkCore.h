/**
 * @file VkCore.h
 * @brief Shared include for the Vulkan backend.
 */

#pragma once

// Core types and utilities
#include "VkHandle.h"
#include "VkTypes.h"

// Device and infrastructure
#include "VkDeviceContext.h"
#include "VkSwapchainManager.h"
#include "VulkanBackendContext.h"

// Resource management
#include "AsyncTransferContext.h"
#include "VkPipelineManager.h"
#include "VkResourceManager.h"

// Advanced rendering
#include "VulkanGraphBindings.h"

namespace infernux
{
namespace vk
{

/**
 * @brief Version information for the Vulkan backend
 */
constexpr int VK_BACKEND_VERSION_MAJOR = 1;
constexpr int VK_BACKEND_VERSION_MINOR = 0;
constexpr int VK_BACKEND_VERSION_PATCH = 0;

/**
 * @brief Get version string
 */
inline const char *GetVkBackendVersionString()
{
    return "1.0.0";
}

} // namespace vk
} // namespace infernux
