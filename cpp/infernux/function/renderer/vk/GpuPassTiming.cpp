#include "GpuPassTiming.h"

#include <atomic>
#include <chrono>
#include <map>
#include <mutex>
#include <utility>
#ifdef _WIN32
#include <Windows.h>
#endif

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
std::atomic<bool> s_frameTraceEnabled{false};
Timings s_passes;
Timings s_kernels;
std::mutex s_frameTraceMutex;
std::vector<FrameTrace> s_frameTrace;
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

void SetFrameTraceEnabled(bool enabled) noexcept
{
    s_frameTraceEnabled.store(enabled, std::memory_order_relaxed);
}

void AccumulateFrameTrace(const rhi::GpuTimestampFrame &frame,
                          const rhi::TimestampQueryCapabilities &capabilities,
                          VkDevice device, uint64_t completionEpoch, uint64_t computeSerial)
{
#ifdef _WIN32
    if (!s_frameTraceEnabled.load(std::memory_order_relaxed))
        return;
    using namespace std::chrono;
    const auto observed = duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
    const auto calibrate = reinterpret_cast<PFN_vkGetCalibratedTimestampsEXT>(
        vkGetDeviceProcAddr(device, "vkGetCalibratedTimestampsEXT"));
    if (!calibrate)
        return;
    const std::array<VkCalibratedTimestampInfoEXT, 2> domains{{
        {VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_EXT, nullptr, VK_TIME_DOMAIN_DEVICE_EXT},
        {VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_EXT, nullptr, VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_EXT},
    }};
    std::array<uint64_t, 2> clocks{};
    uint64_t deviation = 0;
    LARGE_INTEGER frequency;
    if (!QueryPerformanceFrequency(&frequency) ||
        calibrate(device, static_cast<uint32_t>(domains.size()), domains.data(), clocks.data(), &deviation) != VK_SUCCESS)
        return;
    const uint64_t hostNs = static_cast<uint64_t>(static_cast<double>(clocks[1]) * 1.0e9 / frequency.QuadPart);
    FrameTrace trace{completionEpoch, static_cast<uint64_t>(observed), deviation, computeSerial};
    for (uint32_t i = 0; i < frame.sampleCount; ++i) {
        const auto &sample = frame.samples[i];
        const auto name = sample.Name();
        if (name != "Frame" && name != "Frame/Present" && name != "compute_submission" && name.find("GraphBatch/") != 0)
            continue;
        const double elapsed = static_cast<double>(rhi::TimestampTickDelta(
                                   sample.beginTick, clocks[0], capabilities.validBits)) * capabilities.nanosecondsPerTick;
        if (elapsed > static_cast<double>(hostNs))
            continue;
        const uint64_t beginNs = hostNs - static_cast<uint64_t>(elapsed);
        trace.regions.push_back({std::string(name), beginNs,
                                 beginNs + static_cast<uint64_t>(sample.milliseconds * 1.0e6)});
    }
    std::lock_guard lock(s_frameTraceMutex);
    if (!trace.regions.empty() && s_frameTrace.size() < 4096)
        s_frameTrace.push_back(std::move(trace));
#endif
}

std::vector<FrameTrace> TakeFrameTrace()
{
    std::lock_guard lock(s_frameTraceMutex);
    return std::exchange(s_frameTrace, {});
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
