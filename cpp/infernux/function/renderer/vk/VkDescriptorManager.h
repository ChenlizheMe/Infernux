#pragma once

#include "VulkanBackendApi.h"

#include "VulkanSubmissionWaits.h"

#include <function/renderer/rhi/RhiSubmission.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <vk_mem_alloc.h>
#include <vulkan/vulkan.h>

namespace infernux::vk
{

enum class DescriptorArena : uint8_t
{
    Persistent,
    UpdateAfterBind,
    FrameTransient,
    ViewPersistent,
    ImGuiExternal,
    /// Device-global update-after-bind tables with a variable descriptor count.
    /// The arena owns the pool page and its lease; callers never allocate a
    /// bindless descriptor set directly from Vulkan.
    BindlessGlobal,
    Count,
};

/// Stable ownership record for a descriptor set. Allocation IDs are never
/// reused across managers or Reset; Vulkan handles are not ownership identity.
struct DescriptorLease
{
    uint64_t id = 0;
    rhi::DeviceId device = rhi::InvalidDeviceId;
    DescriptorArena arena = DescriptorArena::Persistent;
    uint32_t poolGeneration = 0;
    uint32_t setGeneration = 0;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;

    [[nodiscard]] bool IsValid() const noexcept
    {
        return id != 0 && device != rhi::InvalidDeviceId && set != VK_NULL_HANDLE && pool != VK_NULL_HANDLE &&
               layout != VK_NULL_HANDLE;
    }
};

class VkDescriptorManager
{
  public:
    struct Stats
    {
        size_t poolCount = 0;
        size_t liveSets = 0;
        size_t retiredSets = 0;
        size_t peakLiveSets = 0;
        uint64_t allocationFailures = 0;
    };

    VkDescriptorManager() = default;
    INFERNUX_VULKAN_BACKEND_API VkDescriptorManager(VkDevice device, rhi::DeviceId deviceId) noexcept;
    INFERNUX_VULKAN_BACKEND_API ~VkDescriptorManager();

    VkDescriptorManager(const VkDescriptorManager &) = delete;
    VkDescriptorManager &operator=(const VkDescriptorManager &) = delete;

    INFERNUX_VULKAN_BACKEND_API void Reset(VkDevice device = VK_NULL_HANDLE,
                                           rhi::DeviceId deviceId = rhi::InvalidDeviceId) noexcept;
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API DescriptorLease
    Allocate(VkDescriptorSetLayout layout, DescriptorArena arena = DescriptorArena::Persistent);
    /// Allocate one variable-count descriptor set from the manager-owned
    /// bindless arena. The layout must expose a variable-count binding.
    [[nodiscard]] DescriptorLease AllocateBindlessTextureSet(VkDescriptorSetLayout layout, uint32_t descriptorCount);
    /// Returns a manager-owned pool for a third-party allocator such as ImGui.
    /// Sets allocated from this pool remain externally owned and are not leases.
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API VkDescriptorPool AcquireExternalPool(DescriptorArena arena);
    INFERNUX_VULKAN_BACKEND_API void MarkUsed(const DescriptorLease &lease, rhi::SubmissionSerial serial) noexcept;
    INFERNUX_VULKAN_BACKEND_API void MarkUsed(VkDescriptorSet set, rhi::SubmissionSerial serial) noexcept;
    INFERNUX_VULKAN_BACKEND_API void MarkUsed(const VkDescriptorSet *sets, uint32_t count, rhi::SubmissionSerial serial,
                                              VkCommandBuffer commands = VK_NULL_HANDLE,
                                              VkPipelineStageFlags stages = 0) noexcept;
    /// Publish the upload sources with a newly allocated descriptor set.
    INFERNUX_VULKAN_BACKEND_API void SetUploadSources(const DescriptorLease &lease, const SubmissionReads &sources);
    INFERNUX_VULKAN_BACKEND_API void SetExternalUploadSource(VkDescriptorSet set, rhi::SubmissionTicket source);
    INFERNUX_VULKAN_BACKEND_API void
    UseSubmissionSerials(std::function<rhi::SubmissionSerial()> retirementSerialSource);
    INFERNUX_VULKAN_BACKEND_API void Retire(const DescriptorLease &lease,
                                            rhi::SubmissionSerial retireAfter = 0) noexcept;
    INFERNUX_VULKAN_BACKEND_API size_t Collect(rhi::SubmissionSerial completedSerial) noexcept;
    INFERNUX_VULKAN_BACKEND_API void Destroy() noexcept;

    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API bool Owns(const DescriptorLease &lease) const noexcept;
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API Stats GetStats() const noexcept;

  private:
    struct PoolPage
    {
        VkDescriptorPool pool = VK_NULL_HANDLE;
        uint32_t generation = 0;
        size_t liveSets = 0;
    };

    struct LeaseState
    {
        DescriptorLease lease;
        rhi::SubmissionSerial lastUse = 0;
        rhi::SubmissionSerial retireAfter = 0;
        bool retired = false;
        uint64_t nextRetiredLease = 0;
        SubmissionReads uploadSources{};
    };

    [[nodiscard]] VkDescriptorPool CreatePool(DescriptorArena arena, uint32_t bindlessDescriptorCount = 0) const;
    void FreeLease(LeaseState &state) noexcept;
    [[nodiscard]] static constexpr size_t ArenaIndex(DescriptorArena arena) noexcept
    {
        return static_cast<size_t>(arena);
    }

    mutable std::mutex m_mutex;
    VkDevice m_device = VK_NULL_HANDLE;
    rhi::DeviceId m_deviceId = rhi::InvalidDeviceId;
    uint32_t m_nextPoolGeneration = 1;
    uint32_t m_nextSetGeneration = 1;
    std::array<std::vector<PoolPage>, static_cast<size_t>(DescriptorArena::Count)> m_pools;
    std::unordered_map<uint64_t, LeaseState> m_leases;
    uint64_t m_retiredLease = 0;
    // Rehashing m_leases preserves node addresses. Remove the native index
    // before erasing each owning node, always under m_mutex.
    std::unordered_map<VkDescriptorSet, LeaseState *> m_nativeLeases;
    std::unordered_map<VkDescriptorSet, rhi::SubmissionTicket> m_externalUploadSources;
    size_t m_peakLiveSets = 0;
    uint64_t m_allocationFailures = 0;
    std::function<rhi::SubmissionSerial()> m_retirementSerialSource;
};

} // namespace infernux::vk

namespace infernux
{

struct PooledMaterialUboAllocation
{
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    void *mappedData = nullptr;
    uint32_t size = 0;
};

struct INFERNUX_VULKAN_BACKEND_API MaterialUboBufferPool
{
    static constexpr size_t kMaxBuffersPerSizeBucket = 128;
    static constexpr size_t kMaxTotalPooledBytes = 4 * 1024 * 1024;

    std::mutex mutex;
    VmaAllocator allocator = VK_NULL_HANDLE;
    bool active = true;
    size_t totalPooledBytes = 0;
    std::unordered_map<uint32_t, std::vector<PooledMaterialUboAllocation>> freeBySize;

    explicit MaterialUboBufferPool(VmaAllocator vma) noexcept;
    ~MaterialUboBufferPool();

    [[nodiscard]] bool TryAcquire(uint32_t size, PooledMaterialUboAllocation &out) noexcept;
    void Release(PooledMaterialUboAllocation alloc) noexcept;
    void Flush() noexcept;
    void Shutdown() noexcept;

    [[nodiscard]] static bool AcquireOrCreate(const std::shared_ptr<MaterialUboBufferPool> &pool,
                                              VmaAllocator fallbackAllocator, uint32_t size, VkBuffer &outBuffer,
                                              VmaAllocation &outAllocation, void *&outMappedData);
    static void ReleaseOrDestroy(const std::shared_ptr<MaterialUboBufferPool> &pool, VmaAllocator fallbackAllocator,
                                 VkBuffer &buffer, VmaAllocation &allocation, void *&mappedData,
                                 uint32_t size) noexcept;
};

} // namespace infernux
