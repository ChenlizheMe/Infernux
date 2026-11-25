#include "GpuPassTiming.h"

#include <atomic>
#include <map>
#include <mutex>

namespace infernux::vk::gpu_pass_timing
{
namespace
{
std::atomic<bool> s_enabled{false};
std::mutex s_mutex;
std::map<std::string, Entry, std::less<>> s_entries;
} // namespace

void SetEnabled(bool enabled) noexcept
{
    s_enabled.store(enabled, std::memory_order_relaxed);
}

bool Enabled() noexcept
{
    return s_enabled.load(std::memory_order_relaxed);
}

void Accumulate(const rhi::GpuTimestampFrame &frame)
{
    std::lock_guard lock(s_mutex);
    for (uint32_t i = 0; i < frame.sampleCount; ++i) {
        const auto &sample = frame.samples[i];
        auto it = s_entries.find(sample.Name());
        if (it == s_entries.end())
            it = s_entries.emplace(std::string(sample.Name()), Entry{std::string(sample.Name())}).first;
        it->second.totalMs += sample.milliseconds;
        ++it->second.samples;
    }
}

std::vector<Entry> Snapshot(bool reset)
{
    std::lock_guard lock(s_mutex);
    std::vector<Entry> result;
    result.reserve(s_entries.size());
    for (const auto &[name, entry] : s_entries)
        result.push_back(entry);
    if (reset)
        s_entries.clear();
    return result;
}

} // namespace infernux::vk::gpu_pass_timing
