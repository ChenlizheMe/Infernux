#include "VulkanBackendContext.h"
#include "VmaContext.h"
#include "VulkanRhiDevice.h"
#include <core/log/InxLog.h>
#include <limits>

namespace infernux::vk
{
namespace
{
class ComputeLease final : public rhi::ComputeHost
{
  public:
    ComputeLease(rhi::Device &device, rhi::ComputeQueue &queue, std::shared_ptr<rhi::ComputeHostServices> services)
        : ComputeHost(device, queue, services), m_services(std::move(services))
    {
        ++m_services->leases;
    }
    ~ComputeLease() override
    {
        ReleaseLease();
    }
    void ReleaseLease() noexcept override
    {
        if (m_counted) {
            --m_services->leases;
            m_counted = false;
        }
    }

  private:
    std::shared_ptr<rhi::ComputeHostServices> m_services;
    bool m_counted = true;
};
} // namespace

VulkanBackendContext::~VulkanBackendContext()
{
    Destroy();
}

bool VulkanBackendContext::InitializeInstance(const DeviceConfig &config)
{
    m_config = config;
    return m_devices.InitializePrimaryInstance(m_config);
}

bool VulkanBackendContext::InitializeDevice(VkSurfaceKHR surface, uint32_t graphicsFrameSlots)
{
    if (!m_devices.InitializePrimaryDevice(surface, m_config))
        return false;
    auto &device = Device().GetRhiDevice();
    const auto contract = rhi::CheckDeviceContract(device.GetApiVersion(), device.GetCapabilities());
    if (!contract.IsValid()) {
        INXLOG_ERROR("RHI device contract rejected: ", contract.Message());
        return false;
    }
    if (!m_queues.Initialize(Device(), graphicsFrameSlots) || !m_compute.Initialize(Device(), m_queues))
        return false;
    device.UseSubmissionSerials([this] { return m_queues.GetLastReservedCompletionEpoch(); });
    m_services->collect = [this] { CollectComputeResources(); };
    m_services->framePressure = [this] { return m_queues.GetFramePressure(); };
    m_services->alive = true;
    return true;
}

bool VulkanBackendContext::IsInitialized() const noexcept
{
    return m_services->alive;
}

GpuResidencySnapshot VulkanBackendContext::GetGpuResidencySnapshot() const
{
    GpuResidencySnapshot snapshot;
    if (!IsInitialized())
        return snapshot;

    const auto &device = Device();
    const auto statistics = QueryVmaRuntimeStatistics(device.GetVmaAllocator(), device.GetPhysicalDevice());
    snapshot.allocatorAllocationBytes = statistics.allocationBytes;
    snapshot.allocatorBlockBytes = statistics.blockBytes;
    snapshot.allocatorAllocationCount = statistics.allocationCount;
    snapshot.deviceLocalAllocationBytes = statistics.deviceLocalAllocationBytes;
    snapshot.deviceLocalUsageBytes = statistics.deviceLocalUsageBytes;
    snapshot.deviceLocalBudgetBytes = statistics.deviceLocalBudgetBytes;
    // Match the default device-local allocation admission limit. Rendering may
    // partition this budget or apply its explicit runtime override.
    snapshot.runtimeBudgetBytes = (statistics.deviceLocalBudgetBytes / 10ULL) * 7ULL;
    snapshot.budgetBytes = snapshot.runtimeBudgetBytes;
    snapshot.stagingPoolBytes = device.GetRhiDevice().GetStagingPoolStatistics().bytes;
    snapshot.deviceWaitIdleCount = device.GetWaitIdleCount();
    snapshot.trackedBytes = snapshot.stagingPoolBytes;
    snapshot.unclassifiedBytes = snapshot.allocatorAllocationBytes > snapshot.trackedBytes
                                     ? snapshot.allocatorAllocationBytes - snapshot.trackedBytes
                                     : 0;
    // Compute-owned allocations have no renderer eviction projection. Keep
    // them visible without assigning them to mesh/texture/graphics counters.
    snapshot.effectiveAllocationBytes = snapshot.deviceLocalAllocationBytes;
    snapshot.runtimeEffectiveAllocationBytes = snapshot.effectiveAllocationBytes;
    snapshot.runtimeOverBudgetBytes = snapshot.runtimeEffectiveAllocationBytes > snapshot.runtimeBudgetBytes
                                          ? snapshot.runtimeEffectiveAllocationBytes - snapshot.runtimeBudgetBytes
                                          : 0;
    snapshot.overBudgetBytes = snapshot.runtimeOverBudgetBytes;
    return snapshot;
}

std::unique_ptr<rhi::ComputeHost> VulkanBackendContext::AcquireComputeHost()
{
    if (!IsInitialized())
        throw std::runtime_error("GPU compute requires initialized engine device services");
    return std::make_unique<ComputeLease>(Device().GetRhiDevice(), m_compute, m_services);
}

void VulkanBackendContext::CollectComputeResources()
{
    m_compute.Collect();
    const auto completed = m_queues.GetCompletedCompletionEpoch();
    auto &device = Device().GetRhiDevice();
    (void)device.CollectDescriptorRetirements(completed);
    (void)device.CollectResourceRetirements(completed);
}

void VulkanBackendContext::BeginShutdown() noexcept
{
    m_services->alive = false;
    m_services->collect = {};
    m_services->framePressure = {};
    m_services->readbackPool.clear();
    Device().WaitIdleForShutdown();
    Device().SetShuttingDown(true);
    m_presentation.SetSkipWaitIdle(true);
}

void VulkanBackendContext::ReleasePresentation() noexcept
{
    // The caller has drained graphics and compute before destroying presentation
    // resources. Device timelines survive. Accepted packet owners stay in their queue
    // slots until normal collection or final compute-queue teardown.
    m_presentation.Destroy();
    Device().DestroySurface();
}

bool VulkanBackendContext::CreateWindowSurface(SDL_Window *window)
{
    return m_devices.Primary().CreateWindowSurface(window);
}

bool VulkanBackendContext::RecreateWindowSurface(SDL_Window *window)
{
    return m_devices.Primary().RecreateWindowSurface(window);
}

void VulkanBackendContext::ReleaseWindowSurface() noexcept
{
    m_devices.Primary().DestroySurface();
}

void VulkanBackendContext::Destroy() noexcept
{
    BeginShutdown();
    ReleasePresentation();
    m_compute.Destroy();
    if (Device().HasRhiDevice()) {
        auto &device = Device().GetRhiDevice();
        const auto completed = (std::numeric_limits<rhi::SubmissionSerial>::max)();
        (void)device.CollectDescriptorRetirements(completed);
        (void)device.CollectResourceRetirements(completed);
    }
    m_queues.Destroy();
    m_devices.Destroy();
}
} // namespace infernux::vk
