#include "GpuPassTiming.h"

#include <atomic>
#include <map>
#include <mutex>

namespace infernux::vk::gpu_pass_timing
{
namespace
{
struct Timings
{
    std::mutex mutex;
    std::map<std::string, Entry, std::less<>> entries;

    void Add(std::string_view name, double milliseconds)
    {
        auto it = entries.find(name);
        if (it == entries.end())
            it = entries.emplace(std::string(name), Entry{std::string(name)}).first;
        it->second.totalMs += milliseconds;
        ++it->second.samples;
    }

    std::vector<Entry> Snapshot(bool reset)
    {
        std::lock_guard lock(mutex);
        std::vector<Entry> result;
        result.reserve(entries.size());
        for (const auto &[name, entry] : entries)
            result.push_back(entry);
        if (reset)
            entries.clear();
        return result;
    }
};

std::atomic<Detail> s_detail{Detail::Disabled};
std::atomic<bool> s_computeKernelsEnabled{false};
Timings s_passes;
Timings s_kernels;
} // namespace

void SetDetail(Detail detail) noexcept
{
    s_detail.store(detail, std::memory_order_relaxed);
}

Detail GetDetail() noexcept
{
    return s_detail.load(std::memory_order_relaxed);
}

void SetEnabled(bool enabled) noexcept
{
    SetDetail(enabled ? Detail::Detailed : Detail::Disabled);
}

bool Enabled() noexcept
{
    return GetDetail() != Detail::Disabled;
}

void Accumulate(const rhi::GpuTimestampFrame &frame)
{
    std::lock_guard lock(s_passes.mutex);
    for (uint32_t i = 0; i < frame.sampleCount; ++i)
        s_passes.Add(frame.samples[i].Name(), frame.samples[i].milliseconds);
}

std::vector<Entry> Snapshot(bool reset)
{
    return s_passes.Snapshot(reset);
}

void SetComputeKernelsEnabled(bool enabled) noexcept
{
    s_computeKernelsEnabled.store(enabled, std::memory_order_relaxed);
}

bool ComputeKernelsEnabled() noexcept
{
    return s_computeKernelsEnabled.load(std::memory_order_relaxed);
}

void AccumulateComputeKernel(std::string_view name, double milliseconds)
{
    std::lock_guard lock(s_kernels.mutex);
    s_kernels.Add(name, milliseconds);
}

std::vector<Entry> ComputeKernelSnapshot(bool reset)
{
    return s_kernels.Snapshot(reset);
}

} // namespace infernux::vk::gpu_pass_timing
