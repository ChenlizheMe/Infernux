#pragma once

#include "RhiDescriptors.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace infernux::rhi
{

inline constexpr uint64_t InlineBufferUpdateBytes = 64 * 1024;
inline constexpr uint64_t MinUploadStagingClass = 4 * 1024;
inline constexpr uint64_t MaxPooledUploadStagingClass = 16 * 1024 * 1024;
inline constexpr uint64_t UploadStagingPoolBytes = 128ULL * 1024 * 1024;

/// Completed copies calibrate later tickets on the same device queue. Size
/// classes retain the fixed dispatch cost without treating a short copy as
/// the bandwidth estimate for an unrelated large upload.
class UploadCostProfile
{
  public:
    void Observe(uint64_t bytes, uint64_t nanoseconds) noexcept
    {
        if (!bytes || !nanoseconds)
            return;
        auto &sample = m_samples[Class(bytes)];
        if (bytes >= sample.bytes)
            sample = {bytes, nanoseconds};
    }

    [[nodiscard]] uint64_t Predict(uint64_t bytes) const noexcept
    {
        if (!bytes)
            return 0;
        const auto &sample = m_samples[Class(bytes)];
        if (!sample.nanoseconds || bytes <= sample.bytes)
            return sample.nanoseconds;
        const auto scaled = std::ceil(static_cast<long double>(sample.nanoseconds) * bytes / sample.bytes);
        const auto limit = (std::numeric_limits<uint64_t>::max)();
        return scaled >= static_cast<long double>(limit) ? limit : static_cast<uint64_t>(scaled);
    }

    void Reset() noexcept
    {
        m_samples = {};
    }

  private:
    static size_t Class(uint64_t bytes) noexcept
    {
        size_t index = 0;
        while (bytes >>= 1)
            ++index;
        return index;
    }
    struct Sample
    {
        uint64_t bytes = 0, nanoseconds = 0;
    };
    std::array<Sample, 64> m_samples{};
};

[[nodiscard]] constexpr uint64_t UploadStagingClass(uint64_t bytes) noexcept
{
    if (!bytes || bytes > MaxPooledUploadStagingClass)
        return bytes;
    uint64_t size = MinUploadStagingClass;
    while (size < bytes)
        size *= 2;
    return size;
}

struct BufferUploadRequest
{
    const void *data = nullptr;
    size_t byteSize = 0;
    BufferUsageFlags usage = BufferUsageFlags::Storage;
    /// Queues that consume the uploaded buffer; the uploader adds its own queue.
    QueueAccessFlags queueAccess = QueueAccessFlags::Graphics;
};

struct TextureSubresourceUpload
{
    const void *data = nullptr;
    size_t byteSize = 0;
    uint32_t mipLevel = 0;
    uint32_t baseLayer = 0;
    uint32_t layerCount = 1;
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t depth = 1;
    size_t rowPitch = 0;
    size_t slicePitch = 0;
};

struct TextureUploadRequest
{
    TextureDesc texture;
    TextureViewDesc view;
    SamplerDesc sampler;
    const TextureSubresourceUpload *subresources = nullptr;
    uint32_t subresourceCount = 0;
};

} // namespace infernux::rhi
