/**
 * @file VkHandle.cpp
 * @brief Implementation of RAII wrappers for Vulkan handles
 */

#include "VkHandle.h"
#include "AsyncTransferContext.h"
#include "VkDescriptorManager.h"
#include <algorithm>
#include <cstring>
#include <shared_mutex>
#include <stdexcept>
#include <utility>

namespace infernux
{
namespace vk
{
namespace
{
template <typename Handle, typename Allocate, typename Bind>
VkResult AllocateManaged(VmaAllocator allocator, Handle handle, VkMemoryRequirements requirements,
                         VmaAllocationCreateInfo memory, const AllocationAdmission &admit, Allocate allocate, Bind bind,
                         VmaAllocation &allocation, VmaAllocationInfo *info = nullptr, bool preferHostCached = false)
{
    const auto properties = memory.requiredFlags;
    const VkPhysicalDeviceMemoryProperties *deviceMemory = nullptr;
    if (properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        vmaGetMemoryProperties(allocator, &deviceMemory);
        uint32_t hostTypes = 0;
        for (uint32_t index = 0; index < deviceMemory->memoryTypeCount; ++index) {
            const auto &type = deviceMemory->memoryTypes[index];
            if ((type.propertyFlags & properties) == properties &&
                !(deviceMemory->memoryHeaps[type.heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT))
                hostTypes |= uint32_t{1} << index;
        }
        if (requirements.memoryTypeBits & hostTypes)
            requirements.memoryTypeBits &= hostTypes;
    }
    uint32_t memoryType = 0;
    const auto selection = vmaFindMemoryTypeIndex(allocator, requirements.memoryTypeBits, &memory, &memoryType);
    if (selection != VK_SUCCESS)
        return selection;
    if (preferHostCached && deviceMemory) {
        // Readback favors cached memory within the same admitted heap. The
        // access preference does not move an allocation to a different budget.
        const auto heap = deviceMemory->memoryTypes[memoryType].heapIndex;
        uint32_t heapTypes = 0;
        for (uint32_t index = 0; index < deviceMemory->memoryTypeCount; ++index)
            if (deviceMemory->memoryTypes[index].heapIndex == heap)
                heapTypes |= uint32_t{1} << index;
        auto cached = memory;
        cached.requiredFlags |= VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        uint32_t cachedType = 0;
        if (vmaFindMemoryTypeIndex(allocator, requirements.memoryTypeBits & heapTypes, &cached, &cachedType) ==
            VK_SUCCESS)
            memoryType = cachedType;
    }
    if (!admit(memoryType, requirements.size))
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;

    memory.memoryTypeBits = uint32_t{1} << memoryType;
    memory.flags |= VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
    const auto result = allocate(allocator, handle, &memory, &allocation, info);
    if (result != VK_SUCCESS)
        return result;
    const auto bound = bind(allocator, allocation, handle);
    if (bound != VK_SUCCESS)
        vmaFreeMemory(allocator, allocation);
    return bound;
}
} // namespace

VkResult CreateManagedImage(VmaAllocator allocator, VkDevice device, const VkImageCreateInfo &description,
                            const AllocationAdmission &admit, VkImage &image, VmaAllocation &allocation)
{
    VkImage raw = VK_NULL_HANDLE;
    const auto created = vkCreateImage(device, &description, nullptr, &raw);
    if (created != VK_SUCCESS)
        return created;
    VkHandle<VkImage> pending(device, raw, vkDestroyImage);
    VkMemoryRequirements requirements{};
    vkGetImageMemoryRequirements(device, raw, &requirements);
    VmaAllocationCreateInfo memory{};
    memory.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const auto result = AllocateManaged(allocator, raw, requirements, memory, admit, vmaAllocateMemoryForImage,
                                        vmaBindImageMemory, allocation);
    if (result == VK_SUCCESS)
        image = pending.Release();
    return result;
}

VkResult CreateManagedBuffer(VmaAllocator allocator, VkDevice device, const VkBufferCreateInfo &description,
                             VmaAllocationCreateInfo memory, const AllocationAdmission &admit, VkBuffer &buffer,
                             VmaAllocation &allocation, VmaAllocationInfo *info, bool preferHostCached)
{
    VkBuffer raw = VK_NULL_HANDLE;
    const auto created = vkCreateBuffer(device, &description, nullptr, &raw);
    if (created != VK_SUCCESS)
        return created;
    VkHandle<VkBuffer> pending(device, raw, vkDestroyBuffer);
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(device, raw, &requirements);
    const auto result = AllocateManaged(allocator, raw, requirements, memory, admit, vmaAllocateMemoryForBuffer,
                                        vmaBindBufferMemory, allocation, info, preferHostCached);
    if (result == VK_SUCCESS)
        buffer = pending.Release();
    return result;
}

// ============================================================================
// VkBufferHandle Implementation
// ============================================================================

VkBufferHandle::VkBufferHandle(VkBufferHandle &&other) noexcept
    : m_allocator(other.m_allocator), m_device(other.m_device), m_buffer(other.m_buffer),
      m_allocation(other.m_allocation), m_size(other.m_size), m_mappedPtr(other.m_mappedPtr),
      m_lifetime(std::move(other.m_lifetime)), m_uploadSubmission(std::exchange(other.m_uploadSubmission, {}))
{
    other.m_allocator = VK_NULL_HANDLE;
    other.m_device = VK_NULL_HANDLE;
    other.m_buffer = VK_NULL_HANDLE;
    other.m_allocation = VK_NULL_HANDLE;
    other.m_mappedPtr = nullptr;
    other.m_size = 0;
}

VkBufferHandle &VkBufferHandle::operator=(VkBufferHandle &&other) noexcept
{
    if (this != &other) {
        Destroy();
        m_allocator = other.m_allocator;
        m_device = other.m_device;
        m_buffer = other.m_buffer;
        m_allocation = other.m_allocation;
        m_size = other.m_size;
        m_mappedPtr = other.m_mappedPtr;
        m_lifetime = std::move(other.m_lifetime);
        m_uploadSubmission = std::exchange(other.m_uploadSubmission, {});

        other.m_allocator = VK_NULL_HANDLE;
        other.m_device = VK_NULL_HANDLE;
        other.m_buffer = VK_NULL_HANDLE;
        other.m_allocation = VK_NULL_HANDLE;
        other.m_mappedPtr = nullptr;
        other.m_size = 0;
    }
    return *this;
}

bool VkBufferHandle::Create(VmaAllocator allocator, VkDevice device, VkDeviceSize size, VkBufferUsageFlags usage,
                            VkMemoryPropertyFlags properties, const std::vector<uint32_t> &queueFamilies,
                            std::shared_ptr<rhi::DeviceLifetime> lifetime)
{
    Destroy();

    m_allocator = allocator;
    m_device = device;
    m_size = size;
    m_lifetime = std::move(lifetime);

    // Create buffer via VMA
    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage = usage;
    if (queueFamilies.size() > 1) {
        bufferInfo.sharingMode = VK_SHARING_MODE_CONCURRENT;
        bufferInfo.queueFamilyIndexCount = static_cast<uint32_t>(queueFamilies.size());
        bufferInfo.pQueueFamilyIndices = queueFamilies.data();
    } else {
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    }

    VmaAllocationCreateInfo allocCreateInfo{};

    // Choose VMA usage and flags based on memory property requirements.
    // In AUTO modes, express device-local preference through the usage field.
    // Only set requiredFlags for host properties (HOST_VISIBLE, HOST_COHERENT, etc.).
    if (properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
        if (properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
            // Resizable-BAR / device-local + host-visible
            allocCreateInfo.usage = VMA_MEMORY_USAGE_AUTO;
            allocCreateInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
            allocCreateInfo.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        } else {
            // Pure GPU-local (vertex/index buffers after staging copy)
            allocCreateInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        }
    } else if (properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        allocCreateInfo.usage = VMA_MEMORY_USAGE_AUTO;
        allocCreateInfo.requiredFlags = properties; // HOST_VISIBLE + HOST_COHERENT etc.
        // Staging buffers: sequential write; UBOs: random access
        if (usage & VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) {
            allocCreateInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
        } else {
            allocCreateInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
        }
    } else {
        allocCreateInfo.usage = VMA_MEMORY_USAGE_AUTO;
    }

    VkResult result = vmaCreateBuffer(allocator, &bufferInfo, &allocCreateInfo, &m_buffer, &m_allocation, nullptr);
    if (result != VK_SUCCESS) {
        INXLOG_ERROR("Failed to create buffer with VMA (VkResult: {})", static_cast<int>(result));
        m_buffer = VK_NULL_HANDLE;
        m_allocation = VK_NULL_HANDLE;
        return false;
    }

    return true;
}

bool VkBufferHandle::TryCreateManaged(VmaAllocator allocator, VkDevice device, VkDeviceSize size,
                                      VkBufferUsageFlags usage, VkMemoryPropertyFlags properties,
                                      const std::vector<uint32_t> &queueFamilies,
                                      std::shared_ptr<rhi::DeviceLifetime> lifetime, const AllocationAdmission &admit,
                                      bool preferHostCached)
{
    Destroy();
    VkBufferCreateInfo description{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    description.size = size;
    description.usage = usage;
    if (queueFamilies.size() > 1) {
        description.sharingMode = VK_SHARING_MODE_CONCURRENT;
        description.queueFamilyIndexCount = static_cast<uint32_t>(queueFamilies.size());
        description.pQueueFamilyIndices = queueFamilies.data();
    }
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VmaAllocationCreateInfo memory{};
    memory.requiredFlags = properties;
    const auto result = CreateManagedBuffer(allocator, device, description, memory, admit, buffer, allocation, nullptr,
                                            preferHostCached);
    if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY)
        return false;
    if (result != VK_SUCCESS)
        throw std::runtime_error("Failed to allocate managed Vulkan buffer memory");
    m_buffer = buffer;
    m_allocation = allocation;
    m_allocator = allocator;
    m_device = device;
    m_size = size;
    m_lifetime = std::move(lifetime);
    return true;
}

void VkBufferHandle::Destroy() noexcept
{
    std::shared_lock<std::shared_mutex> lifetimeLock;
    if (m_lifetime)
        lifetimeLock = std::shared_lock(m_lifetime->gate);
    const bool deviceAlive = !m_lifetime || m_lifetime->alive.load(std::memory_order_acquire);
    if (deviceAlive && m_mappedPtr != nullptr && m_allocation != VK_NULL_HANDLE) {
        vmaUnmapMemory(m_allocator, m_allocation);
    }
    if (deviceAlive && m_buffer != VK_NULL_HANDLE && m_allocator != VK_NULL_HANDLE) {
        vmaDestroyBuffer(m_allocator, m_buffer, m_allocation);
    }
    m_mappedPtr = nullptr;
    m_buffer = VK_NULL_HANDLE;
    m_allocation = VK_NULL_HANDLE;
    m_allocator = VK_NULL_HANDLE;
    m_device = VK_NULL_HANDLE;
    m_size = 0;
    m_lifetime.reset();
    m_uploadSubmission = {};
}

void *VkBufferHandle::Map()
{
    std::shared_lock<std::shared_mutex> lifetimeLock;
    if (m_lifetime)
        lifetimeLock = std::shared_lock(m_lifetime->gate);
    if (m_lifetime && !m_lifetime->alive.load(std::memory_order_acquire))
        return nullptr;
    if (m_mappedPtr != nullptr) {
        return m_mappedPtr;
    }
    if (m_allocation == VK_NULL_HANDLE) {
        return nullptr;
    }

    if (vmaMapMemory(m_allocator, m_allocation, &m_mappedPtr) != VK_SUCCESS) {
        INXLOG_ERROR("Failed to map buffer memory via VMA");
        return nullptr;
    }
    return m_mappedPtr;
}

void VkBufferHandle::Unmap() noexcept
{
    std::shared_lock<std::shared_mutex> lifetimeLock;
    if (m_lifetime)
        lifetimeLock = std::shared_lock(m_lifetime->gate);
    if (m_lifetime && !m_lifetime->alive.load(std::memory_order_acquire)) {
        m_mappedPtr = nullptr;
        return;
    }
    if (m_mappedPtr != nullptr && m_allocation != VK_NULL_HANDLE) {
        vmaUnmapMemory(m_allocator, m_allocation);
        m_mappedPtr = nullptr;
    }
}

void VkBufferHandle::CopyFrom(const void *data, VkDeviceSize size, VkDeviceSize offset)
{
    if (!data || size == 0)
        throw std::invalid_argument("buffer copy requires non-empty source data");
    if (offset > m_size || size > m_size - offset)
        throw std::out_of_range("buffer copy exceeds the destination allocation");
    void *mapped = Map();
    if (!mapped)
        throw std::runtime_error("failed to map destination buffer for CPU copy");
    std::memcpy(static_cast<char *>(mapped) + offset, data, static_cast<size_t>(size));
    Unmap();
}

// ============================================================================
// VkImageHandle Implementation
// ============================================================================

VkImageHandle::VkImageHandle(VkImageHandle &&other) noexcept
    : m_allocator(other.m_allocator), m_device(other.m_device), m_image(other.m_image), m_view(other.m_view),
      m_allocation(other.m_allocation), m_width(other.m_width), m_height(other.m_height),
      m_mipLevels(other.m_mipLevels), m_format(other.m_format), m_lifetime(std::move(other.m_lifetime))
{
    other.m_allocator = VK_NULL_HANDLE;
    other.m_device = VK_NULL_HANDLE;
    other.m_image = VK_NULL_HANDLE;
    other.m_view = VK_NULL_HANDLE;
    other.m_allocation = VK_NULL_HANDLE;
    other.m_width = 0;
    other.m_height = 0;
    other.m_mipLevels = 1;
    other.m_format = VK_FORMAT_UNDEFINED;
}

VkImageHandle &VkImageHandle::operator=(VkImageHandle &&other) noexcept
{
    if (this != &other) {
        Destroy();
        m_allocator = other.m_allocator;
        m_device = other.m_device;
        m_image = other.m_image;
        m_view = other.m_view;
        m_allocation = other.m_allocation;
        m_width = other.m_width;
        m_height = other.m_height;
        m_mipLevels = other.m_mipLevels;
        m_format = other.m_format;
        m_lifetime = std::move(other.m_lifetime);

        other.m_allocator = VK_NULL_HANDLE;
        other.m_device = VK_NULL_HANDLE;
        other.m_image = VK_NULL_HANDLE;
        other.m_view = VK_NULL_HANDLE;
        other.m_allocation = VK_NULL_HANDLE;
        other.m_width = 0;
        other.m_height = 0;
        other.m_mipLevels = 1;
        other.m_format = VK_FORMAT_UNDEFINED;
    }
    return *this;
}

bool VkImageHandle::Create(VmaAllocator allocator, VkDevice device, uint32_t width, uint32_t height, VkFormat format,
                           VkImageTiling tiling, VkImageUsageFlags usage, VkMemoryPropertyFlags properties,
                           VkSampleCountFlagBits samples, uint32_t mipLevels,
                           std::shared_ptr<rhi::DeviceLifetime> lifetime)
{
    Destroy();

    m_allocator = allocator;
    m_device = device;
    m_width = width;
    m_height = height;
    m_format = format;
    m_mipLevels = mipLevels;
    m_lifetime = std::move(lifetime);

    // Create image via VMA
    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = format;
    imageInfo.extent.width = width;
    imageInfo.extent.height = height;
    imageInfo.extent.depth = 1;
    imageInfo.mipLevels = mipLevels;
    imageInfo.arrayLayers = 1;
    imageInfo.tiling = tiling;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    imageInfo.usage = usage;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    imageInfo.samples = samples;

    VmaAllocationCreateInfo allocCreateInfo{};

    if (properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
        // AUTO_PREFER_DEVICE handles device-local preference; no requiredFlags needed.
        allocCreateInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    } else {
        allocCreateInfo.usage = VMA_MEMORY_USAGE_AUTO;
    }

    VkResult result = vmaCreateImage(allocator, &imageInfo, &allocCreateInfo, &m_image, &m_allocation, nullptr);
    if (result != VK_SUCCESS) {
        INXLOG_ERROR("Failed to create image with VMA (VkResult: {})", static_cast<int>(result));
        m_image = VK_NULL_HANDLE;
        m_allocation = VK_NULL_HANDLE;
        return false;
    }

    return true;
}

bool VkImageHandle::CreateView(VkFormat format, VkImageAspectFlags aspectFlags, uint32_t mipLevels)
{
    std::shared_lock<std::shared_mutex> lifetimeLock;
    if (m_lifetime)
        lifetimeLock = std::shared_lock(m_lifetime->gate);
    if (m_image == VK_NULL_HANDLE || (m_lifetime && !m_lifetime->alive.load(std::memory_order_acquire))) {
        INXLOG_ERROR("Cannot create view for null image or inactive Vulkan device");
        return false;
    }

    // Destroy existing view
    if (m_view != VK_NULL_HANDLE) {
        vkDestroyImageView(m_device, m_view, nullptr);
        m_view = VK_NULL_HANDLE;
    }

    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = m_image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = format;
    viewInfo.subresourceRange.aspectMask = aspectFlags;
    viewInfo.subresourceRange.baseMipLevel = 0;
    viewInfo.subresourceRange.levelCount = mipLevels;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = 1;

    if (vkCreateImageView(m_device, &viewInfo, nullptr, &m_view) != VK_SUCCESS) {
        INXLOG_ERROR("Failed to create image view");
        return false;
    }

    return true;
}

void VkImageHandle::Destroy() noexcept
{
    std::shared_lock<std::shared_mutex> lifetimeLock;
    if (m_lifetime)
        lifetimeLock = std::shared_lock(m_lifetime->gate);
    const bool deviceAlive = !m_lifetime || m_lifetime->alive.load(std::memory_order_acquire);
    if (deviceAlive && m_view != VK_NULL_HANDLE && m_device != VK_NULL_HANDLE) {
        vkDestroyImageView(m_device, m_view, nullptr);
    }
    if (deviceAlive && m_image != VK_NULL_HANDLE && m_allocator != VK_NULL_HANDLE) {
        vmaDestroyImage(m_allocator, m_image, m_allocation);
    }
    m_view = VK_NULL_HANDLE;
    m_image = VK_NULL_HANDLE;
    m_allocation = VK_NULL_HANDLE;
    m_allocator = VK_NULL_HANDLE;
    m_device = VK_NULL_HANDLE;
    m_width = 0;
    m_height = 0;
    m_mipLevels = 1;
    m_format = VK_FORMAT_UNDEFINED;
    m_lifetime.reset();
}

// ============================================================================
// VkSamplerHandle Implementation
// ============================================================================

VkSamplerHandle::VkSamplerHandle(VkSamplerHandle &&other) noexcept
    : m_device(other.m_device), m_sampler(other.m_sampler)
{
    other.m_sampler = VK_NULL_HANDLE;
    other.m_device = VK_NULL_HANDLE;
}

VkSamplerHandle &VkSamplerHandle::operator=(VkSamplerHandle &&other) noexcept
{
    if (this != &other) {
        Destroy();
        m_device = other.m_device;
        m_sampler = other.m_sampler;
        other.m_sampler = VK_NULL_HANDLE;
        other.m_device = VK_NULL_HANDLE;
    }
    return *this;
}

bool VkSamplerHandle::Create(VkDevice device, VkPhysicalDevice physicalDevice, VkFilter filter,
                             VkSamplerAddressMode addressMode, uint32_t mipLevels, int aniso)
{
    return Create(device, physicalDevice, filter, filter,
                  filter == VK_FILTER_NEAREST ? VK_SAMPLER_MIPMAP_MODE_NEAREST : VK_SAMPLER_MIPMAP_MODE_LINEAR,
                  addressMode, mipLevels, aniso);
}

bool VkSamplerHandle::Create(VkDevice device, VkPhysicalDevice physicalDevice, VkFilter minFilter, VkFilter magFilter,
                             VkSamplerMipmapMode mipFilter, VkSamplerAddressMode addressMode, uint32_t mipLevels,
                             int aniso)
{
    Destroy();

    m_device = device;

    // Get device limits for anisotropy clamping
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(physicalDevice, &properties);

    // -1 selects the device maximum; 0/1 disable anisotropy because a factor
    // of one is equivalent to ordinary filtering.
    bool anisoEnabled = aniso < 0 || aniso > 1;
    float maxAniso = 1.0f;
    if (anisoEnabled) {
        float requested = (aniso < 0) ? properties.limits.maxSamplerAnisotropy : static_cast<float>(aniso);
        maxAniso = (std::min)(requested, properties.limits.maxSamplerAnisotropy);
    }

    VkSamplerCreateInfo samplerInfo{};
    samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samplerInfo.magFilter = magFilter;
    samplerInfo.minFilter = minFilter;
    samplerInfo.addressModeU = addressMode;
    samplerInfo.addressModeV = addressMode;
    samplerInfo.addressModeW = addressMode;
    samplerInfo.anisotropyEnable = anisoEnabled ? VK_TRUE : VK_FALSE;
    samplerInfo.maxAnisotropy = maxAniso;
    samplerInfo.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
    samplerInfo.unnormalizedCoordinates = VK_FALSE;
    samplerInfo.compareEnable = VK_FALSE;
    samplerInfo.compareOp = VK_COMPARE_OP_ALWAYS;
    samplerInfo.mipmapMode = mipFilter;
    samplerInfo.minLod = 0.0f;
    samplerInfo.maxLod = static_cast<float>(mipLevels > 0 ? mipLevels - 1U : 0U);

    if (vkCreateSampler(device, &samplerInfo, nullptr, &m_sampler) != VK_SUCCESS) {
        INXLOG_ERROR("Failed to create sampler");
        return false;
    }

    return true;
}

void VkSamplerHandle::Destroy() noexcept
{
    if (m_sampler != VK_NULL_HANDLE && m_device != VK_NULL_HANDLE) {
        vkDestroySampler(m_device, m_sampler, nullptr);
        m_sampler = VK_NULL_HANDLE;
    }
}

} // namespace vk

MaterialUboBufferPool::MaterialUboBufferPool(VmaAllocator vma) noexcept : allocator(vma)
{
}

MaterialUboBufferPool::~MaterialUboBufferPool()
{
    Shutdown();
}

bool MaterialUboBufferPool::TryAcquire(uint32_t size, PooledMaterialUboAllocation &out) noexcept
{
    std::lock_guard<std::mutex> lock(mutex);
    if (!active)
        return false;
    const auto found = freeBySize.find(size);
    if (found == freeBySize.end() || found->second.empty())
        return false;
    out = found->second.back();
    found->second.pop_back();
    totalPooledBytes -= out.size;
    return true;
}

void MaterialUboBufferPool::Release(PooledMaterialUboAllocation alloc) noexcept
{
    if (alloc.buffer == VK_NULL_HANDLE || allocator == VK_NULL_HANDLE)
        return;
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (active && totalPooledBytes + alloc.size <= kMaxTotalPooledBytes) {
            auto &bucket = freeBySize[alloc.size];
            if (bucket.size() < kMaxBuffersPerSizeBucket) {
                totalPooledBytes += alloc.size;
                bucket.push_back(alloc);
                return;
            }
        }
    }
    vmaDestroyBuffer(allocator, alloc.buffer, alloc.allocation);
}

void MaterialUboBufferPool::Flush() noexcept
{
    std::unordered_map<uint32_t, std::vector<PooledMaterialUboAllocation>> drained;
    VmaAllocator vma = VK_NULL_HANDLE;
    {
        std::lock_guard<std::mutex> lock(mutex);
        vma = allocator;
        drained.swap(freeBySize);
        totalPooledBytes = 0;
    }
    if (vma == VK_NULL_HANDLE)
        return;
    for (auto &[size, bucket] : drained) {
        (void)size;
        for (const auto &alloc : bucket) {
            if (alloc.buffer != VK_NULL_HANDLE)
                vmaDestroyBuffer(vma, alloc.buffer, alloc.allocation);
        }
    }
}

void MaterialUboBufferPool::Shutdown() noexcept
{
    {
        std::lock_guard<std::mutex> lock(mutex);
        active = false;
    }
    Flush();
}

bool MaterialUboBufferPool::AcquireOrCreate(const std::shared_ptr<MaterialUboBufferPool> &pool,
                                            VmaAllocator fallbackAllocator, uint32_t size, VkBuffer &outBuffer,
                                            VmaAllocation &outAllocation, void *&outMappedData)
{
    PooledMaterialUboAllocation recycled{};
    if (pool && pool->TryAcquire(size, recycled)) {
        outBuffer = recycled.buffer;
        outAllocation = recycled.allocation;
        outMappedData = recycled.mappedData;
        std::memset(outMappedData, 0, size);
        return true;
    }

    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo allocCreateInfo{};
    allocCreateInfo.usage = VMA_MEMORY_USAGE_AUTO;
    allocCreateInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    allocCreateInfo.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    VmaAllocationInfo allocInfo{};
    const VkResult result =
        vmaCreateBuffer(fallbackAllocator, &bufferInfo, &allocCreateInfo, &outBuffer, &outAllocation, &allocInfo);
    if (result != VK_SUCCESS) {
        INXLOG_ERROR("Failed to create material UBO buffer via VMA");
        return false;
    }
    outMappedData = allocInfo.pMappedData;
    std::memset(outMappedData, 0, size);
    return true;
}

void MaterialUboBufferPool::ReleaseOrDestroy(const std::shared_ptr<MaterialUboBufferPool> &pool,
                                             VmaAllocator fallbackAllocator, VkBuffer &buffer,
                                             VmaAllocation &allocation, void *&mappedData, uint32_t size) noexcept
{
    if (buffer != VK_NULL_HANDLE && fallbackAllocator != VK_NULL_HANDLE) {
        if (pool)
            pool->Release({buffer, allocation, mappedData, size});
        else
            vmaDestroyBuffer(fallbackAllocator, buffer, allocation);
    }
    mappedData = nullptr;
    buffer = VK_NULL_HANDLE;
    allocation = VK_NULL_HANDLE;
}

} // namespace infernux
