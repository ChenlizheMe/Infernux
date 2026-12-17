#pragma once

#include "VulkanBackendApi.h"

#include <function/renderer/rhi/RhiQuery.h>

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>
#include <vulkan/vulkan.h>

namespace infernux::vk::gpu_pass_timing
{

struct Entry
{
    std::string name;
    double totalMs = 0.0;
    uint64_t samples = 0;
};

enum class Detail : uint8_t
{
    Disabled,
    Coarse,
    Detailed,
};

/// Coarse timing covers the frame, presentation and view batches.
INFERNUX_VULKAN_BACKEND_API void SetDetail(Detail detail) noexcept;
[[nodiscard]] INFERNUX_VULKAN_BACKEND_API Detail GetDetail() noexcept;
/// Enable detailed GPU timestamps in every build configuration.
INFERNUX_VULKAN_BACKEND_API void SetEnabled(bool enabled) noexcept;
[[nodiscard]] INFERNUX_VULKAN_BACKEND_API bool Enabled() noexcept;
INFERNUX_VULKAN_BACKEND_API void Accumulate(const rhi::GpuTimestampFrame &frame);
/// Totals per region name since the last reset, sorted by name.
[[nodiscard]] INFERNUX_VULKAN_BACKEND_API std::vector<Entry> Snapshot(bool reset);

struct FrameTraceRegion
{
    std::string name;
    uint64_t beginNs = 0, endNs = 0;
};

struct FrameTrace
{
    uint64_t completionEpoch = 0;
    uint64_t fenceObservedNs = 0;
    uint64_t calibrationDeviationNs = 0;
    uint64_t computeSerial = 0;
    std::vector<FrameTraceRegion> regions;
};

/// Calibrated host-clock times for frame and view batches on supported devices.
INFERNUX_VULKAN_BACKEND_API void SetFrameTraceEnabled(bool enabled) noexcept;
INFERNUX_VULKAN_BACKEND_API void AccumulateFrameTrace(const rhi::GpuTimestampFrame &frame,
                                                      const rhi::TimestampQueryCapabilities &capabilities,
                                                      VkDevice device, uint64_t completionEpoch,
                                                      uint64_t computeSerial = 0);
[[nodiscard]] INFERNUX_VULKAN_BACKEND_API std::vector<FrameTrace> TakeFrameTrace();

/// Runtime switch for a timestamp after every background compute dispatch.
/// Enabled submissions record without cached replay so each dispatch is timed.
INFERNUX_VULKAN_BACKEND_API void SetComputeKernelsEnabled(bool enabled) noexcept;
[[nodiscard]] INFERNUX_VULKAN_BACKEND_API bool ComputeKernelsEnabled() noexcept;
INFERNUX_VULKAN_BACKEND_API void AccumulateComputeKernel(std::string_view name, double milliseconds);
/// Totals per compute entry point since the last reset, sorted by name.
[[nodiscard]] INFERNUX_VULKAN_BACKEND_API std::vector<Entry> ComputeKernelSnapshot(bool reset);

} // namespace infernux::vk::gpu_pass_timing
