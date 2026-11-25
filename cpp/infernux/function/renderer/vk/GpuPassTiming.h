#pragma once

#include "VulkanBackendApi.h"

#include <function/renderer/rhi/RhiQuery.h>

#include <cstdint>
#include <string>
#include <vector>

namespace infernux::vk::gpu_pass_timing
{

struct Entry
{
    std::string name;
    double totalMs = 0.0;
    uint64_t samples = 0;
};

/// Runtime switch for per-pass GPU timestamps in every build configuration.
INFERNUX_VULKAN_BACKEND_API void SetEnabled(bool enabled) noexcept;
[[nodiscard]] INFERNUX_VULKAN_BACKEND_API bool Enabled() noexcept;
INFERNUX_VULKAN_BACKEND_API void Accumulate(const rhi::GpuTimestampFrame &frame);
/// Totals per region name since the last reset, sorted by name.
[[nodiscard]] INFERNUX_VULKAN_BACKEND_API std::vector<Entry> Snapshot(bool reset);

} // namespace infernux::vk::gpu_pass_timing
