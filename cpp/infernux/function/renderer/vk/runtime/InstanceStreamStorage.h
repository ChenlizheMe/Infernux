#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

namespace infernux::vk
{

// All four bindings share a descriptor revision and are visible to draws as a unit.
template <class Buffer> class InstanceStreamStorage
{
  public:
    enum Binding : size_t
    {
        Models,
        SkinInstances,
        SkinPalette,
        Auxiliary,
        BindingCount
    };
    using Counts = std::array<size_t, BindingCount>;
    struct Stream
    {
        std::shared_ptr<Buffer> buffer;
        size_t capacity = 0;
        void *mapped = nullptr;
    };
    using Streams = std::array<Stream, BindingCount>;

    const Stream &operator[](Binding index) const noexcept
    {
        return m_streams[index];
    }

    template <class Allocate, class Publish>
    void Require(const Counts &required, const Counts &strides, const Counts &live, Allocate allocate, Publish publish)
    {
        size_t first = 0;
        while (first < BindingCount && required[first] <= m_streams[first].capacity)
            ++first;
        if (first == BindingCount)
            return;

        Streams next = m_streams;
        for (size_t i = first; i < BindingCount; ++i) {
            const auto &current = m_streams[i];
            if (required[i] <= current.capacity)
                continue;
            const size_t limit = (std::min)(size_t{UINT32_MAX}, (std::numeric_limits<size_t>::max)() / strides[i]);
            if (required[i] > limit)
                throw std::length_error("Vulkan instance stream exceeds its index or byte range");
            size_t capacity = (std::max)(size_t{1}, current.capacity);
            while (capacity < required[i])
                capacity += (std::min)(capacity, limit - capacity);
            std::shared_ptr<Buffer> buffer = allocate(capacity * strides[i]);
            if (!buffer)
                throw std::runtime_error("Failed to allocate Vulkan instance stream");
            void *mapped = buffer->Map();
            if (!mapped)
                throw std::runtime_error("Failed to map Vulkan instance stream");
            // Only earlier draws in this frame can have live ranges in the new
            // bindings. Reading stale capacity from write-combined memory can
            // stall a frame even when the replacement itself is already mapped.
            const size_t preserve = (std::min)(live[i], current.capacity);
            if (preserve)
                std::memcpy(mapped, current.mapped, preserve * strides[i]);
            next[i] = {std::move(buffer), capacity, mapped};
        }
        // The publisher keeps the previous backing stores alive through submission
        // retirement. A failed allocation or publication leaves every old binding usable.
        publish(m_streams, next);
        m_streams = std::move(next);
    }

  private:
    Streams m_streams{};
};

} // namespace infernux::vk
