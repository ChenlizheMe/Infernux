/**
 * @file VkDeviceContext.cpp
 * @brief Implementation of Vulkan device context management
 */

#include "VkDeviceContext.h"
#include "DescriptorBindTrace.h"
#include "RhiVulkanTypes.h"
#include "VmaContext.h"
#include "VulkanBindlessTextureTable.h"
#include "VulkanRhiDevice.h"
#include <core/error/InxError.h>
#include <platform/filesystem/InxPath.h>

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

namespace infernux
{
namespace vk
{

namespace
{
std::vector<VkQueueFamilyProperties> ReadQueueFamilyProperties(VkPhysicalDevice device)
{
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(device, &count, families.data());
    families.resize(count);
    return families;
}

std::string PipelineCachePath(const DeviceConfig &config, const VkPhysicalDeviceProperties &properties)
{
    if (config.pipelineCacheDirectory.empty())
        return {};
    std::string name =
        "VulkanPipelineCache-" + std::to_string(properties.vendorID) + "-" + std::to_string(properties.deviceID) + "-";
    constexpr char hex[] = "0123456789abcdef";
    for (const auto byte : properties.pipelineCacheUUID) {
        name += hex[byte >> 4];
        name += hex[byte & 15];
    }
    return FromFsPath(ToFsPath(config.pipelineCacheDirectory) / (name + ".bin"));
}

bool ForceBoundedDescriptors() noexcept
{
    const char *value = std::getenv("INFERNUX_FORCE_BOUNDED_DESCRIPTORS");
    if (value == nullptr)
        return false;
    return std::strcmp(value, "1") == 0 || std::strcmp(value, "true") == 0 || std::strcmp(value, "TRUE") == 0 ||
           std::strcmp(value, "on") == 0 || std::strcmp(value, "ON") == 0;
}

infernux::rhi::AdapterType ToRhiAdapterType(VkPhysicalDeviceType type)
{
    using infernux::rhi::AdapterType;
    switch (type) {
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
        return AdapterType::Integrated;
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
        return AdapterType::Discrete;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
        return AdapterType::Virtual;
    case VK_PHYSICAL_DEVICE_TYPE_CPU:
        return AdapterType::Cpu;
    default:
        return AdapterType::Unknown;
    }
}

infernux::rhi::SampleCountMask ToRhiSampleCountMask(VkSampleCountFlags samples)
{
    using namespace infernux::rhi;
    SampleCountMask result = 0;
    if ((samples & VK_SAMPLE_COUNT_1_BIT) != 0)
        result |= SampleCountBit(SampleCount::One);
    if ((samples & VK_SAMPLE_COUNT_2_BIT) != 0)
        result |= SampleCountBit(SampleCount::Two);
    if ((samples & VK_SAMPLE_COUNT_4_BIT) != 0)
        result |= SampleCountBit(SampleCount::Four);
    if ((samples & VK_SAMPLE_COUNT_8_BIT) != 0)
        result |= SampleCountBit(SampleCount::Eight);
    return result;
}

infernux::rhi::FormatFeature ToRhiFormatFeatures(VkFormatFeatureFlags features)
{
    using infernux::rhi::FormatFeature;
    FormatFeature result = FormatFeature::None;
    if ((features & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0)
        result |= FormatFeature::Sampled;
    if ((features & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0)
        result |= FormatFeature::FilterLinear;
    if ((features & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0)
        result |= FormatFeature::Storage;
    if ((features & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) != 0)
        result |= FormatFeature::ColorAttachment;
    if ((features & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0)
        result |= FormatFeature::DepthStencilAttachment;
    if ((features & VK_FORMAT_FEATURE_TRANSFER_SRC_BIT) != 0)
        result |= FormatFeature::TransferSource;
    if ((features & VK_FORMAT_FEATURE_TRANSFER_DST_BIT) != 0)
        result |= FormatFeature::TransferDestination;
    if ((features & VK_FORMAT_FEATURE_BLIT_SRC_BIT) != 0)
        result |= FormatFeature::BlitSource;
    if ((features & VK_FORMAT_FEATURE_BLIT_DST_BIT) != 0)
        result |= FormatFeature::BlitDestination;
    return result;
}

bool ExtractDescriptorRawFromValidationMessage(const char *message, uint64_t &outRaw)
{
    outRaw = 0ull;
    if (!message)
        return false;

    const char *p = std::strstr(message, "Object 0x");
    if (!p)
        p = std::strstr(message, "(VkDescriptorSet 0x");
    if (!p)
        return false;

    const char *hex = std::strstr(p, "0x");
    if (!hex)
        return false;

    char *end = nullptr;
    const unsigned long long parsed = std::strtoull(hex + 2, &end, 16);
    if (end == hex + 2)
        return false;

    outRaw = static_cast<uint64_t>(parsed);
    return true;
}

bool IsIntentionalSupersetVertexInterfaceWarning(const VkDebugUtilsMessengerCallbackDataEXT *callbackData)
{
    if (callbackData == nullptr || callbackData->pMessage == nullptr)
        return false;
    const char *message = callbackData->pMessage;
    return std::strstr(message, "VK_SHADER_STAGE_VERTEX_BIT declared to output location") != nullptr &&
           std::strstr(message, "but is not an Input declared by VK_SHADER_STAGE_FRAGMENT_BIT") != nullptr;
}
} // namespace

// ============================================================================
// Debug Callback
// ============================================================================

static VKAPI_ATTR VkBool32 VKAPI_CALL DebugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT messageSeverity,
                                                    VkDebugUtilsMessageTypeFlagsEXT messageType,
                                                    const VkDebugUtilsMessengerCallbackDataEXT *pCallbackData,
                                                    void *pUserData)
{
    // Filter by severity
    if (messageSeverity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        INXLOG_ERROR("Vulkan Validation Error: ", pCallbackData->pMessage);

        const bool descriptorBindFailure = pCallbackData && pCallbackData->pMessage &&
                                           std::strstr(pCallbackData->pMessage, "vkCmdBindDescriptorSets()") != nullptr;
        const bool descriptorDrawFailure =
            pCallbackData && pCallbackData->pMessage &&
            (std::strstr(pCallbackData->pMessage, "uses set ") != nullptr ||
             std::strstr(pCallbackData->pMessage, "descriptor set must have been bound") != nullptr ||
             std::strstr(pCallbackData->pMessage, "has never been updated") != nullptr);
        if (descriptorBindFailure || descriptorDrawFailure) {
            const auto lastBind = infernux::vkdebug::GetLastDescriptorBindSnapshot();
            if (lastBind.sequence > 0) {
                INXLOG_ERROR("[VkBindTrace] lastTrackedBind seq=", lastBind.sequence,
                             " site=", (lastBind.site ? lastBind.site : "<null>"), " firstSet=", lastBind.firstSet,
                             " count=", lastBind.descriptorSetCount, " cmd=0x", lastBind.commandBufferRaw, " layout=0x",
                             lastBind.pipelineLayoutRaw, " set[0]=0x", lastBind.descriptorSetRaws[0], " set[1]=0x",
                             lastBind.descriptorSetRaws[1], " set[2]=0x", lastBind.descriptorSetRaws[2], " set[3]=0x",
                             lastBind.descriptorSetRaws[3]);
            } else {
                INXLOG_ERROR("[VkBindTrace] no tracked bind call has been recorded yet");
            }

            uint64_t badRaw = 0ull;
            if (ExtractDescriptorRawFromValidationMessage(pCallbackData->pMessage, badRaw)) {
                std::ostringstream badRawHex;
                badRawHex << std::hex << badRaw;
                infernux::vkdebug::DescriptorBindTraceSnapshot matched{};
                uint32_t localIndex = 0;
                if (infernux::vkdebug::FindRecentDescriptorBindByRaw(badRaw, matched, localIndex)) {
                    INXLOG_ERROR("[VkBindTrace] matchedRaw=0x", badRawHex.str(),
                                 " at site=", (matched.site ? matched.site : "<null>"), " seq=", matched.sequence,
                                 " firstSet=", matched.firstSet, " localIndex=", localIndex,
                                 " absoluteSet=", (matched.firstSet + localIndex), " cmd=0x", matched.commandBufferRaw,
                                 " layout=0x", matched.pipelineLayoutRaw);
                } else {
                    INXLOG_ERROR("[VkBindTrace] no recorded bind matched invalid descriptor raw=0x", badRawHex.str());
                }
            }

            if (pCallbackData->cmdBufLabelCount > 0 && pCallbackData->pCmdBufLabels) {
                for (uint32_t i = 0; i < pCallbackData->cmdBufLabelCount; ++i) {
                    const char *name = pCallbackData->pCmdBufLabels[i].pLabelName;
                    if (name && name[0] != '\0') {
                        INXLOG_ERROR("[VkBindTrace] cmdBufLabel[", i, "]='", name, "'");
                    }
                }
            }
        }
    } else if (messageSeverity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        // Geometry programs intentionally share a stable superset vertex ABI.
        // Unlit/specialized fragments need not consume every varying; Vulkan
        // permits that interface and the driver discards unused outputs.
        if (IsIntentionalSupersetVertexInterfaceWarning(pCallbackData))
            return VK_FALSE;
        INXLOG_WARN("Vulkan Validation Warning: ", pCallbackData->pMessage);
    } else if (messageSeverity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT) {
        INXLOG_INFO("Vulkan Validation Info: ", pCallbackData->pMessage);
    }

    return VK_FALSE; // Don't abort the call
}

// Helper to load extension function
static VkResult CreateDebugUtilsMessengerEXT(VkInstance instance, const VkDebugUtilsMessengerCreateInfoEXT *pCreateInfo,
                                             const VkAllocationCallbacks *pAllocator,
                                             VkDebugUtilsMessengerEXT *pDebugMessenger)
{
    auto func = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
        vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"));
    if (func != nullptr) {
        return func(instance, pCreateInfo, pAllocator, pDebugMessenger);
    }
    return VK_ERROR_EXTENSION_NOT_PRESENT;
}

static void DestroyDebugUtilsMessengerEXT(VkInstance instance, VkDebugUtilsMessengerEXT debugMessenger,
                                          const VkAllocationCallbacks *pAllocator)
{
    auto func = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
        vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
    if (func != nullptr) {
        func(instance, debugMessenger, pAllocator);
    }
}

// ============================================================================
// Constructor / Destructor / Move
// ============================================================================

VkDeviceContext::VkDeviceContext() = default;

VkDeviceContext::~VkDeviceContext()
{
    Destroy();
}

VkDeviceContext::VkDeviceContext(VkDeviceContext &&other) noexcept
    : m_instance(other.m_instance), m_debugMessenger(other.m_debugMessenger), m_surface(other.m_surface),
      m_physicalDevice(other.m_physicalDevice), m_device(other.m_device), m_vmaAllocator(other.m_vmaAllocator),
      m_graphicsQueue(other.m_graphicsQueue), m_computeQueue(other.m_computeQueue),
      m_presentQueue(other.m_presentQueue), m_transferQueue(other.m_transferQueue),
      m_hasDedicatedTransferQueue(other.m_hasDedicatedTransferQueue),
      m_hasIndependentComputeQueue(other.m_hasIndependentComputeQueue), m_queueIndices(other.m_queueIndices),
      m_queueFamilies(std::move(other.m_queueFamilies)), m_deviceProperties(other.m_deviceProperties),
      m_deviceFeatures(other.m_deviceFeatures), m_instanceApiVersion(other.m_instanceApiVersion),
      m_capabilities(other.m_capabilities), m_vulkanFeatures(other.m_vulkanFeatures),
      m_rhiDevice(std::move(other.m_rhiDevice)), m_descriptorIndexingEnabled(other.m_descriptorIndexingEnabled),
      m_timelineSemaphoreEnabled(other.m_timelineSemaphoreEnabled), m_validationEnabled(other.m_validationEnabled),
      m_shuttingDown(other.m_shuttingDown), m_waitIdleCount(other.m_waitIdleCount)
{
    other.m_instance = VK_NULL_HANDLE;
    other.m_debugMessenger = VK_NULL_HANDLE;
    other.m_surface = VK_NULL_HANDLE;
    other.m_physicalDevice = VK_NULL_HANDLE;
    other.m_device = VK_NULL_HANDLE;
    other.m_vmaAllocator = VK_NULL_HANDLE;
    other.m_graphicsQueue = VK_NULL_HANDLE;
    other.m_computeQueue = VK_NULL_HANDLE;
    other.m_presentQueue = VK_NULL_HANDLE;
    other.m_transferQueue = VK_NULL_HANDLE;
    other.m_hasDedicatedTransferQueue = false;
    other.m_hasIndependentComputeQueue = false;
    other.m_instanceApiVersion = VK_API_VERSION_1_2;
    other.m_capabilities = {};
    other.m_vulkanFeatures = {};
    other.m_descriptorIndexingEnabled = false;
    other.m_timelineSemaphoreEnabled = false;
    other.m_shuttingDown = false;
    other.m_waitIdleCount = 0;
}

VkDeviceContext &VkDeviceContext::operator=(VkDeviceContext &&other) noexcept
{
    if (this != &other) {
        Destroy();

        m_instance = other.m_instance;
        m_debugMessenger = other.m_debugMessenger;
        m_surface = other.m_surface;
        m_physicalDevice = other.m_physicalDevice;
        m_device = other.m_device;
        m_vmaAllocator = other.m_vmaAllocator;
        m_graphicsQueue = other.m_graphicsQueue;
        m_computeQueue = other.m_computeQueue;
        m_presentQueue = other.m_presentQueue;
        m_transferQueue = other.m_transferQueue;
        m_hasDedicatedTransferQueue = other.m_hasDedicatedTransferQueue;
        m_hasIndependentComputeQueue = other.m_hasIndependentComputeQueue;
        m_queueIndices = other.m_queueIndices;
        m_queueFamilies = std::move(other.m_queueFamilies);
        m_deviceProperties = other.m_deviceProperties;
        m_deviceFeatures = other.m_deviceFeatures;
        m_instanceApiVersion = other.m_instanceApiVersion;
        m_capabilities = other.m_capabilities;
        m_vulkanFeatures = other.m_vulkanFeatures;
        m_rhiDevice = std::move(other.m_rhiDevice);
        m_descriptorIndexingEnabled = other.m_descriptorIndexingEnabled;
        m_timelineSemaphoreEnabled = other.m_timelineSemaphoreEnabled;
        m_validationEnabled = other.m_validationEnabled;
        m_shuttingDown = other.m_shuttingDown;
        m_waitIdleCount = other.m_waitIdleCount;

        other.m_instance = VK_NULL_HANDLE;
        other.m_debugMessenger = VK_NULL_HANDLE;
        other.m_surface = VK_NULL_HANDLE;
        other.m_physicalDevice = VK_NULL_HANDLE;
        other.m_device = VK_NULL_HANDLE;
        other.m_vmaAllocator = VK_NULL_HANDLE;
        other.m_graphicsQueue = VK_NULL_HANDLE;
        other.m_computeQueue = VK_NULL_HANDLE;
        other.m_presentQueue = VK_NULL_HANDLE;
        other.m_transferQueue = VK_NULL_HANDLE;
        other.m_hasDedicatedTransferQueue = false;
        other.m_hasIndependentComputeQueue = false;
        other.m_instanceApiVersion = VK_API_VERSION_1_2;
        other.m_capabilities = {};
        other.m_vulkanFeatures = {};
        other.m_descriptorIndexingEnabled = false;
        other.m_timelineSemaphoreEnabled = false;
        other.m_shuttingDown = false;
        other.m_waitIdleCount = 0;
    }
    return *this;
}

// ============================================================================
// Public Methods
// ============================================================================

bool VkDeviceContext::Initialize(SDL_Window *window, const DeviceConfig &config)
{
    INXLOG_INFO("Initializing Vulkan device context...");

    if (window == nullptr) {
        INXLOG_ERROR("Vulkan device initialization requires an SDL window");
        return false;
    }

    uint32_t extensionCount = 0;
    const char *const *windowExtensions = SDL_Vulkan_GetInstanceExtensions(&extensionCount);
    if (windowExtensions == nullptr || extensionCount == 0) {
        INXLOG_ERROR("SDL did not provide Vulkan window extensions: ", SDL_GetError());
        return false;
    }
    DeviceConfig instanceConfig = config;
    instanceConfig.windowInstanceExtensions.clear();
    instanceConfig.windowInstanceExtensions.reserve(extensionCount);
    for (uint32_t index = 0; index < extensionCount; ++index)
        instanceConfig.windowInstanceExtensions.emplace_back(windowExtensions[index]);

    // Step 1: Create instance
    if (!CreateInstance(instanceConfig)) {
        INXLOG_ERROR("Failed to create Vulkan instance");
        return false;
    }

    // Step 2: Setup debug messenger (if validation enabled)
    if (m_validationEnabled && !SetupDebugMessenger()) {
        INXLOG_WARN("Failed to setup debug messenger");
        // Not fatal, continue
    }

    // Step 3: Create surface
    if (!CreateSurface(window)) {
        INXLOG_ERROR("Failed to create window surface");
        return false;
    }

    // Step 4: Pick physical device
    if (!PickPhysicalDevice(config)) {
        INXLOG_ERROR("Failed to find suitable GPU");
        return false;
    }

    // Step 5: Create logical device
    if (!CreateLogicalDevice(config)) {
        INXLOG_ERROR("Failed to create logical device");
        return false;
    }
    BuildCapabilities();

    // Step 6: Create VMA allocator
    m_vmaAllocator = CreateVmaAllocator(m_instance, m_physicalDevice, m_device);
    if (m_vmaAllocator == VK_NULL_HANDLE) {
        INXLOG_ERROR("Failed to create VMA allocator");
        return false;
    }
    m_rhiDevice = std::make_unique<VulkanRhiDevice>(
        m_device, m_vmaAllocator, m_capabilities, m_queueIndices.graphicsFamily.value(),
        m_queueIndices.computeFamily.value(), m_queueIndices.transferFamily.value(), m_vulkanFeatures,
        PipelineCachePath(config, m_deviceProperties));

    INXLOG_INFO("Vulkan device context initialized successfully");
    INXLOG_INFO("  GPU: ", m_deviceProperties.deviceName);
    INXLOG_INFO("  API Version: ", VK_VERSION_MAJOR(m_deviceProperties.apiVersion), ".",
                VK_VERSION_MINOR(m_deviceProperties.apiVersion), ".", VK_VERSION_PATCH(m_deviceProperties.apiVersion));

    return true;
}

bool VkDeviceContext::InitializeInstance(const DeviceConfig &config)
{
    INXLOG_INFO("Initializing Vulkan instance (split mode)...");

    // Step 1: Create instance
    if (!CreateInstance(config)) {
        INXLOG_ERROR("Failed to create Vulkan instance");
        return false;
    }

    // Step 2: Setup debug messenger (if validation enabled)
    if (m_validationEnabled && !SetupDebugMessenger()) {
        INXLOG_WARN("Failed to setup debug messenger");
        // Not fatal, continue
    }

    INXLOG_INFO("Vulkan instance created successfully");
    return true;
}

bool VkDeviceContext::InitializeDevice(VkSurfaceKHR surface, const DeviceConfig &config)
{
    if (m_instance == VK_NULL_HANDLE) {
        INXLOG_ERROR("Instance not initialized. Call InitializeInstance first.");
        return false;
    }

    if (config.presentation != (surface != VK_NULL_HANDLE)) {
        INXLOG_ERROR("Vulkan surface does not match the declared presentation requirement");
        return false;
    }

    INXLOG_INFO("Initializing Vulkan device; presentation=", config.presentation);

    // Adopt the externally created surface; release it before its window closes.
    m_surface = surface;

    // Step 1: Pick physical device
    if (!PickPhysicalDevice(config)) {
        INXLOG_ERROR("Failed to find suitable GPU");
        return false;
    }

    // Step 2: Create logical device
    if (!CreateLogicalDevice(config)) {
        INXLOG_ERROR("Failed to create logical device");
        return false;
    }
    BuildCapabilities();

    // Step 3: Create VMA allocator
    m_vmaAllocator = CreateVmaAllocator(m_instance, m_physicalDevice, m_device);
    if (m_vmaAllocator == VK_NULL_HANDLE) {
        INXLOG_ERROR("Failed to create VMA allocator");
        return false;
    }
    m_rhiDevice = std::make_unique<VulkanRhiDevice>(
        m_device, m_vmaAllocator, m_capabilities, m_queueIndices.graphicsFamily.value(),
        m_queueIndices.computeFamily.value(), m_queueIndices.transferFamily.value(), m_vulkanFeatures,
        PipelineCachePath(config, m_deviceProperties));

    INXLOG_INFO("Vulkan device initialized successfully");
    INXLOG_INFO("  GPU: ", m_deviceProperties.deviceName);
    INXLOG_INFO("  API Version: ", VK_VERSION_MAJOR(m_deviceProperties.apiVersion), ".",
                VK_VERSION_MINOR(m_deviceProperties.apiVersion), ".", VK_VERSION_PATCH(m_deviceProperties.apiVersion));

    return true;
}

VkResult VkDeviceContext::WaitIdleResult() const noexcept
{
    if (m_device != VK_NULL_HANDLE && !m_shuttingDown) {
        ++m_waitIdleCount;
        return vkDeviceWaitIdle(m_device);
    }
    return VK_SUCCESS;
}

void VkDeviceContext::WaitIdle() const
{
    const VkResult result = WaitIdleResult();
    if (result != VK_SUCCESS)
        throw std::runtime_error("Vulkan device idle wait failed with VkResult " + std::to_string(result));
}

void VkDeviceContext::WaitIdleForShutdown() const noexcept
{
    const VkResult result = WaitIdleResult();
    if (result == VK_SUCCESS)
        return;
    INXLOG_ERROR("Vulkan shutdown idle wait failed with VkResult ", result);
    if (result != VK_ERROR_DEVICE_LOST)
        std::terminate(); // Pending GPU references cannot be safely dismantled.
}

rhi::DeviceId VkDeviceContext::GetDeviceId() const noexcept
{
    return m_rhiDevice ? m_rhiDevice->GetDeviceId() : rhi::InvalidDeviceId;
}

void VkDeviceContext::Destroy() noexcept
{
    // Wait for device to be idle before cleanup (skip if already drained)
    if (!m_shuttingDown) {
        WaitIdleForShutdown();
    }
    m_rhiDevice.reset();

    // Destroy in reverse order of creation
    // VMA must be destroyed before VkDevice
    if (m_vmaAllocator != VK_NULL_HANDLE) {
        DestroyVmaAllocator(m_vmaAllocator);
        m_vmaAllocator = VK_NULL_HANDLE;
    }

    if (m_device != VK_NULL_HANDLE) {
        vkDestroyDevice(m_device, nullptr);
        m_device = VK_NULL_HANDLE;
        m_graphicsQueue = VK_NULL_HANDLE;
        m_computeQueue = VK_NULL_HANDLE;
        m_presentQueue = VK_NULL_HANDLE;
        m_transferQueue = VK_NULL_HANDLE;
        m_hasIndependentComputeQueue = false;
        m_hasDedicatedTransferQueue = false;
    }

    m_physicalDevice = VK_NULL_HANDLE;
    m_queueFamilies.clear();
    m_capabilities = {};
    m_vulkanFeatures = {};
    m_descriptorIndexingEnabled = false;
    m_timelineSemaphoreEnabled = false;

    DestroySurface();

    if (m_debugMessenger != VK_NULL_HANDLE && m_instance != VK_NULL_HANDLE) {
        DestroyDebugUtilsMessengerEXT(m_instance, m_debugMessenger, nullptr);
        m_debugMessenger = VK_NULL_HANDLE;
    }

    if (m_instance != VK_NULL_HANDLE) {
        vkDestroyInstance(m_instance, nullptr);
        m_instance = VK_NULL_HANDLE;
    }
    m_instanceApiVersion = VK_API_VERSION_1_2;
}

void VkDeviceContext::DestroySurface() noexcept
{
    if (m_surface != VK_NULL_HANDLE && m_instance != VK_NULL_HANDLE)
        vkDestroySurfaceKHR(m_instance, m_surface, nullptr);
    m_surface = VK_NULL_HANDLE;
}

// ============================================================================
// Utility Methods
// ============================================================================

SwapchainSupportDetails VkDeviceContext::QuerySwapchainSupport() const
{
    SwapchainSupportDetails details;

    if (m_physicalDevice == VK_NULL_HANDLE || m_surface == VK_NULL_HANDLE) {
        return details;
    }

    // Capabilities
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(m_physicalDevice, m_surface, &details.capabilities);

    // Formats
    uint32_t formatCount = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(m_physicalDevice, m_surface, &formatCount, nullptr);
    if (formatCount > 0) {
        details.formats.resize(formatCount);
        vkGetPhysicalDeviceSurfaceFormatsKHR(m_physicalDevice, m_surface, &formatCount, details.formats.data());
    }

    // Present modes
    uint32_t presentModeCount = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(m_physicalDevice, m_surface, &presentModeCount, nullptr);
    if (presentModeCount > 0) {
        details.presentModes.resize(presentModeCount);
        vkGetPhysicalDeviceSurfacePresentModesKHR(m_physicalDevice, m_surface, &presentModeCount,
                                                  details.presentModes.data());
    }

    return details;
}

VkFormat VkDeviceContext::FindSupportedFormat(const std::vector<VkFormat> &candidates, VkImageTiling tiling,
                                              VkFormatFeatureFlags features) const
{
    for (VkFormat format : candidates) {
        VkFormatProperties props;
        vkGetPhysicalDeviceFormatProperties(m_physicalDevice, format, &props);

        if (tiling == VK_IMAGE_TILING_LINEAR && (props.linearTilingFeatures & features) == features) {
            return format;
        }
        if (tiling == VK_IMAGE_TILING_OPTIMAL && (props.optimalTilingFeatures & features) == features) {
            return format;
        }
    }

    return VK_FORMAT_UNDEFINED;
}

VkFormat VkDeviceContext::FindDepthFormat() const
{
    return FindSupportedFormat({VK_FORMAT_D32_SFLOAT, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_FORMAT_D24_UNORM_S8_UINT},
                               VK_IMAGE_TILING_OPTIMAL, VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT);
}

VkFormat VkDeviceContext::FindSampledDepthFormat() const
{
    return FindSupportedFormat({VK_FORMAT_D32_SFLOAT, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_FORMAT_D24_UNORM_S8_UINT},
                               VK_IMAGE_TILING_OPTIMAL,
                               VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT);
}

VkFormat VkDeviceContext::FindShadowMapDepthFormat() const
{
    return FindSampledDepthFormat();
}

bool VkDeviceContext::HasStencilComponent(VkFormat format)
{
    return format == VK_FORMAT_D32_SFLOAT_S8_UINT || format == VK_FORMAT_D24_UNORM_S8_UINT;
}

// ============================================================================
// Internal Initialization Methods
// ============================================================================

bool VkDeviceContext::CreateInstance(const DeviceConfig &config)
{
#if defined(INFERNUX_USE_VOLK)
    const VkResult loaderResult = volkInitialize();
    if (loaderResult != VK_SUCCESS) {
        INXLOG_ERROR("Failed to initialize the Vulkan loader, VkResult=", static_cast<int>(loaderResult));
        return false;
    }
#endif

    m_validationEnabled = config.enableValidationLayers;

    // Check validation layer support
    if (m_validationEnabled && !CheckValidationLayerSupport()) {
        INXLOG_WARN("Validation layers requested but not available");
        m_validationEnabled = false;
    }

    // Application info
    VkApplicationInfo appInfo{};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = config.appName;
    appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.pEngineName = config.engineName;
    appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    uint32_t loaderApiVersion = VK_API_VERSION_1_0;
    const auto enumerateInstanceVersion = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
        vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));
    if (enumerateInstanceVersion != nullptr && enumerateInstanceVersion(&loaderApiVersion) != VK_SUCCESS)
        loaderApiVersion = VK_API_VERSION_1_0;
    if (loaderApiVersion < VK_API_VERSION_1_2) {
        INXLOG_ERROR("Infernux requires a Vulkan 1.2 loader; available API version is ",
                     VK_VERSION_MAJOR(loaderApiVersion), ".", VK_VERSION_MINOR(loaderApiVersion));
        return false;
    }
    m_instanceApiVersion = std::min(loaderApiVersion, VK_API_VERSION_1_3);
    appInfo.apiVersion = m_instanceApiVersion;

    // Get required extensions
    auto extensions = GetRequiredExtensions(config, m_validationEnabled);

    // Instance create info
    VkInstanceCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    createInfo.pApplicationInfo = &appInfo;
    createInfo.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    createInfo.ppEnabledExtensionNames = extensions.data();

#ifdef __APPLE__
    // MoltenVK portability subset: required for macOS Vulkan drivers
    createInfo.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
#endif

    // Debug messenger create info (for instance creation/destruction debugging)
    VkDebugUtilsMessengerCreateInfoEXT debugCreateInfo{};

    if (m_validationEnabled) {
        createInfo.enabledLayerCount = static_cast<uint32_t>(VALIDATION_LAYERS.size());
        createInfo.ppEnabledLayerNames = VALIDATION_LAYERS.data();

        debugCreateInfo.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
        debugCreateInfo.messageSeverity =
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        debugCreateInfo.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                                      VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                                      VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        debugCreateInfo.pfnUserCallback = DebugCallback;

        createInfo.pNext = &debugCreateInfo;
    } else {
        createInfo.enabledLayerCount = 0;
        createInfo.pNext = nullptr;
    }

    VkResult result = vkCreateInstance(&createInfo, nullptr, &m_instance);
    if (result != VK_SUCCESS) {
        INXLOG_ERROR("vkCreateInstance failed: ", VkResultToString(result));
        return false;
    }
#if defined(INFERNUX_USE_VOLK)
    volkLoadInstanceOnly(m_instance);
#endif

    return true;
}

bool VkDeviceContext::SetupDebugMessenger()
{
    if (!m_validationEnabled) {
        return true;
    }

    VkDebugUtilsMessengerCreateInfoEXT createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    createInfo.messageSeverity =
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    createInfo.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                             VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                             VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    createInfo.pfnUserCallback = DebugCallback;
    createInfo.pUserData = nullptr;

    VkResult result = CreateDebugUtilsMessengerEXT(m_instance, &createInfo, nullptr, &m_debugMessenger);
    return result == VK_SUCCESS;
}

bool VkDeviceContext::CreateSurface(SDL_Window *window)
{
    if (!SDL_Vulkan_CreateSurface(window, m_instance, nullptr, &m_surface)) {
        INXLOG_ERROR("SDL_Vulkan_CreateSurface failed: ", SDL_GetError());
        return false;
    }
    return true;
}

bool VkDeviceContext::CreateWindowSurface(SDL_Window *window)
{
    return CreateSurface(window);
}

bool VkDeviceContext::RecreateWindowSurface(SDL_Window *window)
{
    DestroySurface();
    return CreateSurface(window);
}

bool VkDeviceContext::PickPhysicalDevice(const DeviceConfig &config)
{
    uint32_t deviceCount = 0;
    vkEnumeratePhysicalDevices(m_instance, &deviceCount, nullptr);

    if (deviceCount == 0) {
        INXLOG_ERROR("No GPUs with Vulkan support found");
        return false;
    }

    std::vector<VkPhysicalDevice> devices(deviceCount);
    vkEnumeratePhysicalDevices(m_instance, &deviceCount, devices.data());

    std::vector<VulkanPhysicalDeviceCandidate> candidates;
    candidates.reserve(devices.size());
    for (const auto &device : devices) {
        if (IsDeviceSuitable(device, config)) {
            candidates.push_back({device, RateDeviceSuitability(device),
                                  VulkanCapabilitySnapshot::QueryProbe(device, m_instanceApiVersion, m_instance)});
        }
    }

    // Rank only devices that can satisfy the same feature contract used below
    // by CreateLogicalDevice. A faster but incompatible adapter must not mask
    // a compatible adapter, and device-creation failures are not retried.
    const auto *best = SelectVulkanPhysicalDevice(candidates, config.presentation);
    if (best == nullptr) {
        INXLOG_ERROR("No suitable Vulkan GPU for the declared device requirements; presentation=", config.presentation);
        return false;
    }

    m_physicalDevice = best->device;
    m_queueFamilies = ReadQueueFamilyProperties(m_physicalDevice);
    m_queueIndices = FindQueueFamilies(m_physicalDevice, m_queueFamilies);

    // Cache device properties
    m_deviceProperties = best->probe.properties;
    INXLOG_DIAGNOSTIC("INFERNUX_VULKAN_ADAPTER name=", m_deviceProperties.deviceName,
                      " vendor=", m_deviceProperties.vendorID, " device=", m_deviceProperties.deviceID,
                      " driver=", m_deviceProperties.driverVersion, " score=", best->score,
                      " graphics_family=", m_queueIndices.graphicsFamily.value_or(UINT32_MAX),
                      " present_family=", m_queueIndices.presentFamily.value_or(UINT32_MAX));

    return true;
}

bool VkDeviceContext::CreateLogicalDevice(const DeviceConfig &config)
{
    // Get unique queue families
    auto uniqueQueueFamilies = m_queueIndices.GetUniqueIndices();

    // Create queue create infos
    std::vector<VkDeviceQueueCreateInfo> queueCreateInfos;
    std::vector<std::array<float, 3>> queuePriorities(uniqueQueueFamilies.size(), {1.0f, 1.0f, 1.0f});

    for (size_t familyIndex = 0; familyIndex < uniqueQueueFamilies.size(); ++familyIndex) {
        const uint32_t queueFamily = uniqueQueueFamilies[familyIndex];
        VkDeviceQueueCreateInfo queueCreateInfo{};
        queueCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queueCreateInfo.queueFamilyIndex = queueFamily;
        queueCreateInfo.queueCount =
            queueFamily == m_queueIndices.computeFamily.value() ? m_queueIndices.computeQueueIndex + 1u : 1u;
        if (queueFamily == m_queueIndices.presentFamily)
            queueCreateInfo.queueCount = (std::max)(queueCreateInfo.queueCount, m_queueIndices.presentQueueIndex + 1u);
        queueCreateInfo.pQueuePriorities = queuePriorities[familyIndex].data();
        queueCreateInfos.push_back(queueCreateInfo);
    }

    // Build the production VkDevice from the same capability contract exposed
    // through the RHI. This keeps feature discovery, device pNext state, and
    // renderer-visible enabled flags in lockstep.
    const auto capabilityProbe =
        VulkanCapabilitySnapshot::QueryProbe(m_physicalDevice, m_instanceApiVersion, m_instance);
    const auto capabilitySnapshot = VulkanCapabilitySnapshot::FromProbe(capabilityProbe);
    VulkanDeviceFeatureChain featureChain(capabilitySnapshot);
    vk::DeviceCapabilityRequest capabilityRequest{};
    if (!MeetsVulkanDeviceRequirements(capabilityProbe, config.presentation)) {
        INXLOG_ERROR("The selected Vulkan device does not meet the required device feature contract");
        return false;
    }
    const bool forceBoundedDescriptors = ForceBoundedDescriptors();
    capabilityRequest.descriptorIndexing =
        capabilitySnapshot.supported.bindless.IsSupported() && !forceBoundedDescriptors;
    capabilityRequest.timelineSemaphore = capabilitySnapshot.supported.timelineSemaphore.supported;
    const bool graphicsFeatures = config.presentation || config.compileGraphicsPipelines;
    capabilityRequest.dynamicRendering = graphicsFeatures;
    capabilityRequest.synchronization2 = true;
    capabilityRequest.submit2 = capabilitySnapshot.supported.submit2.supported;
    // Enable optional arithmetic once on the engine-owned device. Compute
    // providers consume the published enabled state, not a second device probe.
    // HLSL-style vertex/instance IDs can consume BaseVertex/BaseInstance.
    // Core promotion does not enable shaderDrawParameters on a logical device.
    capabilityRequest.shaderDrawParameters = capabilitySnapshot.supported.shaderDrawParameters.supported;
    capabilityRequest.shaderInt16 = capabilitySnapshot.supported.shaderInt16.supported;
    capabilityRequest.shaderInt64 = capabilitySnapshot.supported.shaderInt64.supported;
    capabilityRequest.shaderFloat64 = capabilitySnapshot.supported.shaderFloat64.supported;
    capabilityRequest.hostQueryReset = capabilitySnapshot.supported.hostQueryReset.supported;
    capabilityRequest.enableOptionalComputeAccelerators = true;
    if (forceBoundedDescriptors)
        INXLOG_INFO("Descriptor indexing disabled by INFERNUX_FORCE_BOUNDED_DESCRIPTORS; validating bounded "
                    "descriptor fallback");
    if (!featureChain.Enable(capabilityRequest)) {
        INXLOG_ERROR("Failed to build Vulkan device feature chain: ", featureChain.GetFailureMessage());
        return false;
    }

    const VkPhysicalDeviceFeatures &supportedFeatures = capabilityProbe.coreFeatures;

    VkPhysicalDeviceFeatures deviceFeatures = featureChain.GetFeatures2().features;
    deviceFeatures.samplerAnisotropy = graphicsFeatures ? VK_TRUE : VK_FALSE;
    deviceFeatures.fillModeNonSolid = supportedFeatures.fillModeNonSolid; // Optional wireframe support
    deviceFeatures.depthBiasClamp = supportedFeatures.depthBiasClamp;     // Optional shadow bias clamping
    deviceFeatures.wideLines = supportedFeatures.wideLines;               // For debug lines (when available)
    deviceFeatures.sampleRateShading = supportedFeatures.sampleRateShading;
    deviceFeatures.independentBlend = supportedFeatures.independentBlend;

    const vk::VulkanFeatureState enabledCapabilityState = featureChain.GetEnabledState();
    m_vulkanFeatures = {};
    m_descriptorIndexingEnabled = false;
    m_timelineSemaphoreEnabled = false;

    VkPhysicalDeviceFeatures2 enabledFeatures2 = featureChain.GetFeatures2();
    enabledFeatures2.features = deviceFeatures;

    // Build device extension list
    std::vector<const char *> deviceExtensions;
    if (config.presentation)
        deviceExtensions.assign(DEVICE_EXTENSIONS.begin(), DEVICE_EXTENSIONS.end());
    const auto appendExtension = [&deviceExtensions](const char *extension) {
        if (std::find(deviceExtensions.begin(), deviceExtensions.end(), extension) == deviceExtensions.end())
            deviceExtensions.push_back(extension);
    };
#ifdef _WIN32
    if (config.presentation &&
        CheckDeviceExtensionSupport(m_physicalDevice, {VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME})) {
        const auto queryDomains = reinterpret_cast<PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsEXT>(
            vkGetInstanceProcAddr(GetInstance(), "vkGetPhysicalDeviceCalibrateableTimeDomainsEXT"));
        uint32_t domainCount = 0;
        if (queryDomains && queryDomains(m_physicalDevice, &domainCount, nullptr) == VK_SUCCESS && domainCount) {
            std::vector<VkTimeDomainEXT> domains(domainCount);
            if (queryDomains(m_physicalDevice, &domainCount, domains.data()) == VK_SUCCESS &&
                std::find(domains.begin(), domains.end(), VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_EXT) !=
                    domains.end())
                appendExtension(VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
        }
    }
#endif
    if (capabilityProbe.apiVersion < VK_API_VERSION_1_3) {
        if (capabilityRequest.dynamicRendering)
            appendExtension(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
        if (capabilityRequest.synchronization2 || capabilityRequest.submit2)
            appendExtension(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME);
    }
    if (enabledCapabilityState.shaderBufferFloat32Atomics.enabled ||
        enabledCapabilityState.shaderBufferFloat32AtomicAdd.enabled ||
        enabledCapabilityState.shaderSharedFloat32AtomicAdd.enabled) {
        appendExtension("VK_EXT_shader_atomic_float");
    }
    if (enabledCapabilityState.cooperativeMatrix.enabled) {
        appendExtension("VK_KHR_cooperative_matrix");
    }
    if (enabledCapabilityState.cooperativeVector.enabled) {
        appendExtension("VK_NV_cooperative_vector");
    }
#ifdef __APPLE__
    deviceExtensions.push_back("VK_KHR_portability_subset");
#endif

    VkPhysicalDevicePresentWaitFeaturesKHR presentWait{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR};
    VkPhysicalDevicePresentIdFeaturesKHR presentId{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR};
    if (config.presentation && CheckDeviceExtensionSupport(m_physicalDevice, {VK_KHR_PRESENT_ID_EXTENSION_NAME,
                                                                              VK_KHR_PRESENT_WAIT_EXTENSION_NAME})) {
        VkPhysicalDeviceFeatures2 presentationFeatures{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        presentationFeatures.pNext = &presentWait;
        presentWait.pNext = &presentId;
        vkGetPhysicalDeviceFeatures2(m_physicalDevice, &presentationFeatures);
        if (presentId.presentId && presentWait.presentWait) {
            appendExtension(VK_KHR_PRESENT_ID_EXTENSION_NAME);
            appendExtension(VK_KHR_PRESENT_WAIT_EXTENSION_NAME);
            presentId.pNext = enabledFeatures2.pNext;
            enabledFeatures2.pNext = &presentWait;
        }
    }

    // Device create info — enabledFeatures lives inside pNext (features2),
    // so pEnabledFeatures must be NULL per the Vulkan spec.
    VkDeviceCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    createInfo.pNext = &enabledFeatures2;
    createInfo.queueCreateInfoCount = static_cast<uint32_t>(queueCreateInfos.size());
    createInfo.pQueueCreateInfos = queueCreateInfos.data();
    createInfo.pEnabledFeatures = nullptr;
    createInfo.enabledExtensionCount = static_cast<uint32_t>(deviceExtensions.size());
    createInfo.ppEnabledExtensionNames = deviceExtensions.data();

    VkResult result = vkCreateDevice(m_physicalDevice, &createInfo, nullptr, &m_device);
    if (result != VK_SUCCESS) {
        INXLOG_ERROR("vkCreateDevice failed: ", VkResultToString(result));
        return false;
    }
#if defined(INFERNUX_USE_VOLK)
    volkLoadDevice(m_device);
#endif
    m_deviceFeatures = enabledFeatures2.features;
    m_vulkanFeatures = enabledCapabilityState;
    m_descriptorIndexingEnabled = m_vulkanFeatures.bindless.IsEnabled();
    m_timelineSemaphoreEnabled = m_vulkanFeatures.timelineSemaphore.enabled;

    // Get queue handles
    vkGetDeviceQueue(m_device, m_queueIndices.graphicsFamily.value(), 0, &m_graphicsQueue);
    vkGetDeviceQueue(m_device, m_queueIndices.computeFamily.value(), m_queueIndices.computeQueueIndex, &m_computeQueue);
    if (m_queueIndices.presentFamily)
        vkGetDeviceQueue(m_device, *m_queueIndices.presentFamily, m_queueIndices.presentQueueIndex, &m_presentQueue);
    m_hasIndependentComputeQueue = m_computeQueue != VK_NULL_HANDLE && m_computeQueue != m_graphicsQueue;
    if (m_hasIndependentComputeQueue) {
        INXLOG_INFO("Async compute queue enabled (family ", m_queueIndices.computeFamily.value(), ", queue ",
                    m_queueIndices.computeQueueIndex, ")");
    }

    // Transfer queue: if the GPU advertised a dedicated transfer-only family
    // (FindQueueFamilies's second pass), grab that queue handle so async
    // upload work runs in parallel with the 3D queue. Otherwise alias to
    // the graphics queue so call sites can always dispatch uploads through
    // GetTransferQueue() without branching.
    const uint32_t transferFamily = m_queueIndices.transferFamily.value_or(m_queueIndices.graphicsFamily.value());
    m_hasDedicatedTransferQueue = (transferFamily != m_queueIndices.graphicsFamily.value());
    if (m_hasDedicatedTransferQueue) {
        vkGetDeviceQueue(m_device, transferFamily, 0, &m_transferQueue);
        INXLOG_INFO("Async transfer queue enabled (family ", transferFamily, ", dedicated DMA path)");
    } else {
        m_transferQueue = m_graphicsQueue;
    }

    return true;
}

void VkDeviceContext::BuildCapabilities()
{
    using namespace rhi;

    m_capabilities = {};
    if (m_physicalDevice == VK_NULL_HANDLE) {
        return;
    }

    auto &capabilities = m_capabilities;
    capabilities.SetBackendId("vulkan");
    capabilities.adapterType = ToRhiAdapterType(m_deviceProperties.deviceType);
    capabilities.SetAdapterName(m_deviceProperties.deviceName);
    capabilities.vendorId = m_deviceProperties.vendorID;
    capabilities.deviceId = m_deviceProperties.deviceID;
    capabilities.driverVersion = m_deviceProperties.driverVersion;
    capabilities.apiVersionMajor = VK_VERSION_MAJOR(m_deviceProperties.apiVersion);
    capabilities.apiVersionMinor = VK_VERSION_MINOR(m_deviceProperties.apiVersion);
    capabilities.apiVersionPatch = VK_VERSION_PATCH(m_deviceProperties.apiVersion);

    const auto &limits = m_deviceProperties.limits;
    capabilities.limits.maxTextureDimension1D = limits.maxImageDimension1D;
    capabilities.limits.maxTextureDimension2D = limits.maxImageDimension2D;
    capabilities.limits.maxTextureDimension3D = limits.maxImageDimension3D;
    capabilities.limits.maxTextureArrayLayers = limits.maxImageArrayLayers;
    capabilities.limits.maxColorAttachments = limits.maxColorAttachments;
    // Vulkan constrains attachment count and format support, without WebGPU's separate byte-sum limit.
    capabilities.limits.maxColorAttachmentBytesPerSample = std::numeric_limits<uint32_t>::max();
    capabilities.limits.maxPushConstantBytes = limits.maxPushConstantsSize;
    capabilities.limits.maxBindingLayouts = limits.maxBoundDescriptorSets;
    capabilities.limits.maxSampledTexturesPerStage = limits.maxPerStageDescriptorSampledImages;
    VkPhysicalDeviceVulkan12Properties vulkan12Properties{};
    vulkan12Properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;
    VkPhysicalDeviceProperties2 properties2{};
    properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties2.pNext = &vulkan12Properties;
    vkGetPhysicalDeviceProperties2(m_physicalDevice, &properties2);
    m_vulkanFeatures.descriptorLimits.maxUpdateAfterBindDescriptors =
        vulkan12Properties.maxUpdateAfterBindDescriptorsInAllPools;
    m_vulkanFeatures.descriptorLimits.maxUpdateAfterBindResourcesPerStage =
        vulkan12Properties.maxPerStageUpdateAfterBindResources;
    m_vulkanFeatures.descriptorLimits.maxUpdateAfterBindSamplersPerStage =
        vulkan12Properties.maxPerStageDescriptorUpdateAfterBindSamplers;
    m_vulkanFeatures.descriptorLimits.maxUpdateAfterBindSampledTexturesPerStage =
        vulkan12Properties.maxPerStageDescriptorUpdateAfterBindSampledImages;
    m_vulkanFeatures.descriptorLimits.maxUpdateAfterBindSamplersPerSet =
        vulkan12Properties.maxDescriptorSetUpdateAfterBindSamplers;
    m_vulkanFeatures.descriptorLimits.maxUpdateAfterBindSampledTexturesPerSet =
        vulkan12Properties.maxDescriptorSetUpdateAfterBindSampledImages;
    capabilities.limits.maxStorageBuffersPerStage = limits.maxPerStageDescriptorStorageBuffers;
    capabilities.limits.minStorageBufferOffsetAlignment = limits.minStorageBufferOffsetAlignment;
    capabilities.limits.maxSamplerAnisotropy = limits.maxSamplerAnisotropy;
    std::copy_n(limits.maxComputeWorkGroupCount, 3, capabilities.limits.maxComputeWorkgroupCount);
    std::copy_n(limits.maxComputeWorkGroupSize, 3, capabilities.limits.maxComputeWorkgroupSize);
    capabilities.limits.maxComputeWorkgroupInvocations = limits.maxComputeWorkGroupInvocations;
    capabilities.limits.maxComputeWorkgroupStorageSize = limits.maxComputeSharedMemorySize;

    capabilities.features.samplerAnisotropy = m_deviceFeatures.samplerAnisotropy == VK_TRUE;
    capabilities.features.fillModeNonSolid = m_deviceFeatures.fillModeNonSolid == VK_TRUE;
    capabilities.features.wideLines = m_deviceFeatures.wideLines == VK_TRUE;
    capabilities.features.independentComputeQueue = m_hasIndependentComputeQueue;
    capabilities.features.dedicatedTransferQueue = m_hasDedicatedTransferQueue;
    capabilities.features.multisampleTextureCopies = true;
    capabilities.features.partialDepthTextureCopies = true;
    capabilities.features.sampleRateShading = m_deviceFeatures.sampleRateShading == VK_TRUE;
    m_vulkanFeatures.PublishShaderCapabilities(capabilities.portable);
    capabilities.portable.shaderFloat32Preserve = vulkan12Properties.shaderSignedZeroInfNanPreserveFloat32 == VK_TRUE;
    capabilities.portable.maxBindlessSampledTextures =
        m_descriptorIndexingEnabled ? VulkanBindlessTextureTable::SelectCapacity(m_vulkanFeatures.descriptorLimits) : 0;
    capabilities.portable.asyncCompute = m_hasIndependentComputeQueue;
    capabilities.portable.timelineCompletion = m_timelineSemaphoreEnabled;
    capabilities.portable.storageTextures = true;
    std::copy_n(limits.maxComputeWorkGroupSize, 3, capabilities.portable.maxWorkgroupSize);
    capabilities.portable.maxWorkgroupInvocations = limits.maxComputeWorkGroupInvocations;
    capabilities.portable.maxStorageBufferBinding = limits.maxStorageBufferRange;
    capabilities.portable.maxBufferSize =
        vulkan12Properties.maxUpdateAfterBindDescriptorsInAllPools != 0 || limits.maxStorageBufferRange != 0
            ? static_cast<uint64_t>(limits.maxStorageBufferRange)
            : 0;
    capabilities.portable.pushConstantBytes = limits.maxPushConstantsSize;
    capabilities.portable.mappableReadback = true;

    if (m_queueIndices.graphicsFamily) {
        const auto validBits = QueryTimestampSupport(*m_queueIndices.graphicsFamily).validBits;
        capabilities.timestampQueries.supported = validBits > 0;
        capabilities.timestampQueries.graphicsAndCompute = limits.timestampComputeAndGraphics == VK_TRUE;
        capabilities.timestampQueries.validBits = validBits;
        capabilities.timestampQueries.nanosecondsPerTick = limits.timestampPeriod;
    }

    for (size_t i = 1; i < kPixelFormatCount; ++i) {
        const auto format = static_cast<PixelFormat>(i);
        auto &formatCapabilities = capabilities.formats[i];
        formatCapabilities.format = format;

        VkFormatProperties properties{};
        const VkFormat vkFormat = ToVkFormat(format);
        vkGetPhysicalDeviceFormatProperties(m_physicalDevice, vkFormat, &properties);
        formatCapabilities.optimalTiling = ToRhiFormatFeatures(properties.optimalTilingFeatures);

        VkImageUsageFlags attachmentUsage = 0;
        if (HasAllFormatFeatures(formatCapabilities.optimalTiling, FormatFeature::ColorAttachment)) {
            attachmentUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        } else if (HasAllFormatFeatures(formatCapabilities.optimalTiling, FormatFeature::DepthStencilAttachment)) {
            attachmentUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        }

        if (attachmentUsage != 0) {
            VkImageFormatProperties imageProperties{};
            if (vkGetPhysicalDeviceImageFormatProperties(m_physicalDevice, vkFormat, VK_IMAGE_TYPE_2D,
                                                         VK_IMAGE_TILING_OPTIMAL, attachmentUsage, 0,
                                                         &imageProperties) == VK_SUCCESS) {
                formatCapabilities.sampleCounts = ToRhiSampleCountMask(imageProperties.sampleCounts);
            }
        } else {
            formatCapabilities.sampleCounts = SampleCountBit(SampleCount::One);
        }
    }
}

VkDeviceContext::QueueTimestampSupport VkDeviceContext::QueryTimestampSupport(uint32_t queueFamily) const
{
    if (queueFamily >= m_queueFamilies.size())
        return {};
    const auto &family = m_queueFamilies[queueFamily];
    // A transfer-only pool can write timestamps but cannot reset query
    // pools in a command buffer.
    const bool resetOnHost = (family.queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == 0;
    if (resetOnHost && !m_vulkanFeatures.hostQueryReset.enabled)
        return {};
    return {family.timestampValidBits, resetOnHost};
}

bool VkDeviceContext::SupportsQueueStages(uint32_t queueFamily, rhi::PipelineStage stages) const noexcept
{
    if (queueFamily >= m_queueFamilies.size())
        return true;

    const auto flags = m_queueFamilies[queueFamily].queueFlags;
    const auto mask = rhi::ToVkPipelineStages(stages);
    constexpr VkPipelineStageFlags graphicsOnly =
        VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
        VK_PIPELINE_STAGE_TESSELLATION_CONTROL_SHADER_BIT | VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT |
        VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT;
    if ((mask & graphicsOnly) && !(flags & VK_QUEUE_GRAPHICS_BIT))
        return false;
    if ((mask & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) && !(flags & VK_QUEUE_COMPUTE_BIT))
        return false;
    const bool drawOrCompute = (flags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) != 0;
    if ((mask & VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT) && !drawOrCompute)
        return false;
    return !(mask & VK_PIPELINE_STAGE_TRANSFER_BIT) || drawOrCompute || (flags & VK_QUEUE_TRANSFER_BIT) != 0;
}

rhi::SampleCountMask VkDeviceContext::GetImageSampleCountMask(VkFormat format, VkImageUsageFlags usage) const noexcept
{
    if (m_physicalDevice == VK_NULL_HANDLE || format == VK_FORMAT_UNDEFINED || usage == 0)
        return 0;

    VkImageFormatProperties properties{};
    if (vkGetPhysicalDeviceImageFormatProperties(m_physicalDevice, format, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
                                                 usage, 0, &properties) != VK_SUCCESS) {
        return 0;
    }
    return ToRhiSampleCountMask(properties.sampleCounts);
}

QueueFamilyIndices VkDeviceContext::FindQueueFamilies(VkPhysicalDevice device,
                                                      const std::vector<VkQueueFamilyProperties> &queueFamilies) const
{
    QueueFamilyIndices indices;
    const auto queueFamilyCount = static_cast<uint32_t>(queueFamilies.size());

    // First pass: pick the canonical graphics+present queue family. Most
    // discrete GPUs put graphics, present, transfer and compute on family 0.
    for (uint32_t i = 0; i < queueFamilyCount; i++) {
        const auto flags = queueFamilies[i].queueFlags;

        if ((flags & VK_QUEUE_GRAPHICS_BIT) && !indices.graphicsFamily.has_value()) {
            indices.graphicsFamily = i;
            // The graphics queue is always implicitly transfer capable per the
            // Vulkan spec — seed it as the conservative fallback so
            // FindQueueFamilies always returns a complete set even on devices
            // that expose only a single queue family.
            indices.transferFamily = i;
            if ((flags & VK_QUEUE_COMPUTE_BIT) != 0)
                indices.computeFamily = i;
        }

        VkBool32 presentSupport = VK_FALSE;
        if (m_surface != VK_NULL_HANDLE)
            vkGetPhysicalDeviceSurfaceSupportKHR(device, i, m_surface, &presentSupport);
        if (presentSupport && !indices.presentFamily.has_value()) {
            indices.presentFamily = i;
        }
    }

    // Prefer a compute-only family. If none exists, reserve a second queue
    // from the graphics family when the adapter exposes one.
    for (uint32_t i = 0; i < queueFamilyCount; ++i) {
        const auto flags = queueFamilies[i].queueFlags;
        if ((flags & VK_QUEUE_COMPUTE_BIT) != 0 && (flags & VK_QUEUE_GRAPHICS_BIT) == 0) {
            indices.computeFamily = i;
            indices.computeQueueIndex = 0;
            break;
        }
    }
    if (indices.computeFamily == indices.graphicsFamily && indices.graphicsFamily.has_value() &&
        queueFamilies[indices.graphicsFamily.value()].queueCount > 1) {
        indices.computeQueueIndex = 1;
    }

    // Second pass: prefer a DEDICATED transfer-only family if one exists.
    // Discrete NVIDIA GPUs typically expose family index 1 (or 2) as a
    // pure DMA / copy engine — using it for asset uploads runs in true
    // parallel with the main 3D queue. Falls back to the graphics family
    // (already seeded above) when no dedicated family is advertised.
    for (uint32_t i = 0; i < queueFamilyCount; i++) {
        const auto flags = queueFamilies[i].queueFlags;
        const bool hasTransfer = (flags & VK_QUEUE_TRANSFER_BIT) != 0;
        const bool hasGraphics = (flags & VK_QUEUE_GRAPHICS_BIT) != 0;
        const bool hasCompute = (flags & VK_QUEUE_COMPUTE_BIT) != 0;
        if (hasTransfer && !hasGraphics && !hasCompute) {
            indices.transferFamily = i;
            break;
        }
    }

    if (indices.presentFamily && indices.presentFamily == indices.graphicsFamily) {
        const uint32_t firstAvailable =
            indices.computeFamily == indices.presentFamily ? indices.computeQueueIndex + 1 : 1;
        if (queueFamilies[*indices.presentFamily].queueCount > firstAvailable)
            indices.presentQueueIndex = firstAvailable;
    }

    return indices;
}

bool VkDeviceContext::IsDeviceSuitable(VkPhysicalDevice device, const DeviceConfig &config) const
{
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(device, &properties);
    if (properties.apiVersion < VK_API_VERSION_1_2)
        return false;

    // Check queue families
    QueueFamilyIndices indices = FindQueueFamilies(device, ReadQueueFamilyProperties(device));
    if (!indices.IsComplete(config.presentation)) {
        return false;
    }

    // Check extension support
    std::vector<const char *> requiredExtensions;
    if (config.presentation)
        requiredExtensions.assign(DEVICE_EXTENSIONS.begin(), DEVICE_EXTENSIONS.end());
#ifdef __APPLE__
    requiredExtensions.push_back("VK_KHR_portability_subset");
#endif

    if (!CheckDeviceExtensionSupport(device, requiredExtensions)) {
        return false;
    }

    if (config.presentation) {
        uint32_t formatCount = 0;
        vkGetPhysicalDeviceSurfaceFormatsKHR(device, m_surface, &formatCount, nullptr);
        uint32_t presentModeCount = 0;
        vkGetPhysicalDeviceSurfacePresentModesKHR(device, m_surface, &presentModeCount, nullptr);
        if (formatCount == 0 || presentModeCount == 0)
            return false;
    }

    // Required rendering features are checked together by SelectVulkanPhysicalDevice.
    return true;
}

int VkDeviceContext::RateDeviceSuitability(VkPhysicalDevice device) const
{
    VkPhysicalDeviceProperties deviceProperties;
    vkGetPhysicalDeviceProperties(device, &deviceProperties);

    int score = 0;

    // Discrete GPUs have significant performance advantage
    if (deviceProperties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
        score += 1000;
    } else if (deviceProperties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
        score += 100;
    }

    // Maximum possible size of textures affects graphics quality
    score += deviceProperties.limits.maxImageDimension2D;

    // More VRAM is better
    VkPhysicalDeviceMemoryProperties memProps;
    vkGetPhysicalDeviceMemoryProperties(device, &memProps);
    for (uint32_t i = 0; i < memProps.memoryHeapCount; i++) {
        if (memProps.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            score += static_cast<int>(memProps.memoryHeaps[i].size / (1024 * 1024)); // MB
        }
    }

    return score;
}

bool VkDeviceContext::CheckDeviceExtensionSupport(VkPhysicalDevice device,
                                                  const std::vector<const char *> &extensions) const
{
    uint32_t extensionCount = 0;
    vkEnumerateDeviceExtensionProperties(device, nullptr, &extensionCount, nullptr);

    std::vector<VkExtensionProperties> availableExtensions(extensionCount);
    vkEnumerateDeviceExtensionProperties(device, nullptr, &extensionCount, availableExtensions.data());

    std::set<std::string> requiredExtensions(extensions.begin(), extensions.end());

    for (const auto &extension : availableExtensions) {
        requiredExtensions.erase(extension.extensionName);
    }

    return requiredExtensions.empty();
}

std::vector<const char *> VkDeviceContext::GetRequiredExtensions(const DeviceConfig &config,
                                                                 bool enableValidation) const
{
    std::vector<const char *> extensions;
    extensions.reserve(config.windowInstanceExtensions.size() + (enableValidation ? 1u : 0u) + 1u);
    for (const std::string &extension : config.windowInstanceExtensions)
        extensions.push_back(extension.c_str());

    // Add debug utils if validation enabled
    if (enableValidation) {
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }

#ifdef __APPLE__
    // MoltenVK requires portability enumeration to expose Vulkan drivers
    extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
#endif

    return extensions;
}

bool VkDeviceContext::CheckValidationLayerSupport() const
{
    uint32_t layerCount = 0;
    vkEnumerateInstanceLayerProperties(&layerCount, nullptr);

    std::vector<VkLayerProperties> availableLayers(layerCount);
    vkEnumerateInstanceLayerProperties(&layerCount, availableLayers.data());

    for (const char *layerName : VALIDATION_LAYERS) {
        bool layerFound = false;
        for (const auto &layerProperties : availableLayers) {
            if (strcmp(layerName, layerProperties.layerName) == 0) {
                layerFound = true;
                break;
            }
        }
        if (!layerFound) {
            return false;
        }
    }

    return true;
}

} // namespace vk
} // namespace infernux
