#pragma once

#include <function/renderer/RenderIdentity.h>
#include <function/renderer/RenderPoseBuffer.h>

#include <glm/glm.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>

namespace infernux
{

static constexpr uint32_t kGPUInstanceAuxFlagValidHistory = 1u;
static constexpr uint32_t kGPUInstanceAuxFlagNoReceiveShadows = 2u;
static constexpr uint32_t kGPUInstanceAuxFlagDevicePose = 4u;

/// Per-instance identity, transform history and geometry lighting controls.
/// All geometry passes use the same identity and optional device-pose indices.
struct alignas(16) GPUInstanceAuxData
{
    glm::mat4 previousModel{1.0f};
    glm::uvec2 objectId{0u};
    uint32_t flags = 0;
    uint32_t layerMask = 1u;
    // Current model, previous accepted-view model, world bounds, surface slot.
    glm::uvec4 poseIndices{0u};
};

static_assert(alignof(GPUInstanceAuxData) == 16, "GPU instance auxiliary data must remain std430-compatible");
static_assert(sizeof(GPUInstanceAuxData) == 96, "GPU instance auxiliary data layout changed");
static_assert(offsetof(GPUInstanceAuxData, objectId) == 64, "GPU object identity must follow the previous model");
static_assert(offsetof(GPUInstanceAuxData, poseIndices) == 80, "Device pose indices must follow instance identity");

inline void ApplyDevicePose(GPUInstanceAuxData &auxiliary, const RenderPoseBinding &current,
                            const RenderPoseBinding *previous = nullptr)
{
    if (!current.value)
        return;
    const auto &history = previous && previous->value ? *previous : current;
    auxiliary.flags |= kGPUInstanceAuxFlagDevicePose;
    auxiliary.poseIndices.x = current.value->firstModel + current.element;
    auxiliary.poseIndices.y = history.value->firstModel + history.element;
    auxiliary.poseIndices.z = current.value->firstBounds + current.element;
}

[[nodiscard]] constexpr glm::uvec2 PackGPUObjectId(uint64_t objectId) noexcept
{
    return {static_cast<uint32_t>(objectId), static_cast<uint32_t>(objectId >> 32u)};
}

[[nodiscard]] constexpr uint64_t UnpackGPUObjectId(const glm::uvec2 &objectId) noexcept
{
    return static_cast<uint64_t>(objectId.x) | (static_cast<uint64_t>(objectId.y) << 32u);
}

/// Rigid and skinned motion refer to the same accepted execution of one view.
/// Recording can touch a primitive in several passes or be abandoned entirely.
class RenderInstanceHistory
{
  public:
    struct Pose
    {
        glm::mat4 model{1.0f};
        std::shared_ptr<const std::vector<glm::mat4>> skin;
        uint64_t skinContinuity = 0;
        RenderPoseBinding devicePose;
    };

    void BeginFrame() noexcept
    {
        ++m_recordingFrame;
        m_recordedCount = 0;
        m_recordingChanged = false;
    }

    /// Changes only when Previous() would expose different accepted values or
    /// membership. Unsubmitted recordings leave this revision unchanged.
    [[nodiscard]] uint64_t AcceptedRevision() const noexcept
    {
        return m_acceptedRevision;
    }

    [[nodiscard]] uint64_t RecordingFrame() const noexcept
    {
        return m_recordingFrame;
    }

    [[nodiscard]] size_t AcceptedCount() const noexcept
    {
        return m_acceptedCount;
    }

    [[nodiscard]] uint64_t RehashGeneration() const noexcept
    {
        return m_rehashGeneration;
    }

    [[nodiscard]] const Pose *Previous(const RenderDrawIdentity &identity, uint64_t skinContinuity,
                                       const RenderPoseBinding &devicePose = {}) const
    {
        if (m_acceptedFrame == 0 || m_table.empty() || !identity.IsValid())
            return nullptr;
        const size_t mask = m_table.size() - 1;
        size_t slot = RenderDrawIdentityHash{}(identity)&mask;
        for (;;) {
            const Slot &item = m_table[slot];
            if (item.state == SlotEmpty)
                return nullptr;
            if (item.state == SlotOccupied && item.key == identity) {
                const auto &previous = item.entry.frames[m_recordingSlot ^ 1u];
                return previous.serial == m_acceptedFrame && previous.pose.skinContinuity == skinContinuity &&
                               previous.pose.devicePose.SharesHistoryWith(devicePose)
                           ? &previous.pose
                           : nullptr;
            }
            slot = (slot + 1) & mask;
        }
    }

    size_t RecordReturningSlot(const RenderDrawIdentity &identity, const glm::mat4 &model,
                               const std::shared_ptr<const std::vector<glm::mat4>> &skin, uint64_t skinContinuity,
                               const RenderPoseBinding &devicePose = {})
    {
        if (!identity.IsValid())
            return SIZE_MAX;
        if ((m_size + m_tombstones + 1) * 4 >= m_table.size() * 3)
            Rehash(std::max<size_t>(256, m_size * 2 < m_table.size() ? m_table.size() : m_table.size() * 2));
        const size_t slot = FindOrInsertSlot(identity);
        RecordEntry(m_table[slot].entry, model, skin, skinContinuity, devicePose);
        return slot;
    }

    void RecordKnownSlot(size_t slot, const glm::mat4 &model,
                         const std::shared_ptr<const std::vector<glm::mat4>> &skin, uint64_t skinContinuity,
                         const RenderPoseBinding &devicePose = {})
    {
        if (slot < m_table.size())
            RecordEntry(m_table[slot].entry, model, skin, skinContinuity, devicePose);
    }

    void Record(const RenderDrawIdentity &identity, const glm::mat4 &model,
                const std::shared_ptr<const std::vector<glm::mat4>> &skin, uint64_t skinContinuity,
                const RenderPoseBinding &devicePose = {})
    {
        (void)RecordReturningSlot(identity, model, skin, skinContinuity, devicePose);
    }

    void CommitFrame()
    {
        if (m_recordingChanged || m_recordedCount != m_acceptedCount)
            ++m_acceptedRevision;
        m_acceptedCount = m_recordedCount;
        m_acceptedFrame = m_recordingFrame;
        m_recordingSlot ^= 1u;
        if (m_acceptedFrame - m_lastPruneFrame < kPruneInterval)
            return;
        for (Slot &item : m_table) {
            if (item.state != SlotOccupied)
                continue;
            const auto &frames = item.entry.frames;
            if (m_acceptedFrame - std::max(frames[0].serial, frames[1].serial) > kRetentionFrames) {
                item.entry = {};
                item.state = SlotDeleted;
                --m_size;
                ++m_tombstones;
            }
        }
        if (m_tombstones > m_size && !m_table.empty())
            Rehash(std::max<size_t>(256, m_table.size()));
        m_lastPruneFrame = m_acceptedFrame;
    }

    void Clear() noexcept
    {
        m_table.clear();
        m_size = 0;
        m_tombstones = 0;
        m_acceptedFrame = 0;
        m_recordedCount = 0;
        m_acceptedCount = 0;
        m_recordingChanged = false;
        ++m_acceptedRevision;
        ++m_rehashGeneration;
    }

  private:
    struct FramePose
    {
        Pose pose;
        uint64_t serial = 0;
    };

    struct Entry
    {
        FramePose frames[2];
    };

    enum SlotState : uint8_t
    {
        SlotEmpty = 0,
        SlotOccupied = 1,
        SlotDeleted = 2,
    };

    struct Slot
    {
        RenderDrawIdentity key{};
        Entry entry{};
        uint8_t state = SlotEmpty;
    };

    void RecordEntry(Entry &entry, const glm::mat4 &model, const std::shared_ptr<const std::vector<glm::mat4>> &skin,
                     uint64_t skinContinuity, const RenderPoseBinding &devicePose)
    {
        auto &current = entry.frames[m_recordingSlot];
        if (current.serial != m_recordingFrame) {
            const auto &previous = entry.frames[m_recordingSlot ^ 1u];
            const auto &pose = previous.pose;
            m_recordingChanged = m_recordingChanged || previous.serial != m_acceptedFrame || m_acceptedFrame == 0 ||
                                 std::memcmp(&pose.model, &model, sizeof(model)) != 0 || pose.skin != skin ||
                                 pose.skinContinuity != skinContinuity || pose.devicePose.value != devicePose.value ||
                                 pose.devicePose.element != devicePose.element ||
                                 pose.devicePose.continuity != devicePose.continuity;
            ++m_recordedCount;
            current.pose.model = model;
            if (current.pose.skin.get() != skin.get())
                current.pose.skin = skin;
            current.pose.skinContinuity = skinContinuity;
            if (current.pose.devicePose.value.get() != devicePose.value.get())
                current.pose.devicePose.value = devicePose.value;
            current.pose.devicePose.element = devicePose.element;
            current.pose.devicePose.continuity = devicePose.continuity;
            current.serial = m_recordingFrame;
        }
    }

    size_t FindOrInsertSlot(const RenderDrawIdentity &key)
    {
        const size_t mask = m_table.size() - 1;
        size_t slot = RenderDrawIdentityHash{}(key)&mask;
        size_t firstDeleted = SIZE_MAX;
        for (;;) {
            Slot &item = m_table[slot];
            if (item.state == SlotEmpty) {
                if (firstDeleted != SIZE_MAX) {
                    Slot &reused = m_table[firstDeleted];
                    reused.key = key;
                    reused.state = SlotOccupied;
                    --m_tombstones;
                    ++m_size;
                    return firstDeleted;
                }
                item.key = key;
                item.state = SlotOccupied;
                ++m_size;
                return slot;
            }
            if (item.state == SlotDeleted) {
                if (firstDeleted == SIZE_MAX)
                    firstDeleted = slot;
            } else if (item.key == key) {
                return slot;
            }
            slot = (slot + 1) & mask;
        }
    }

    void Rehash(size_t newCapacity)
    {
        size_t cap = 256;
        while (cap < newCapacity)
            cap <<= 1;
        std::vector<Slot> old = std::move(m_table);
        m_table.assign(cap, Slot{});
        m_size = 0;
        m_tombstones = 0;
        const size_t mask = cap - 1;
        for (auto &item : old) {
            if (item.state != SlotOccupied)
                continue;
            size_t slot = RenderDrawIdentityHash{}(item.key) & mask;
            while (m_table[slot].state == SlotOccupied)
                slot = (slot + 1) & mask;
            m_table[slot].key = item.key;
            m_table[slot].entry = std::move(item.entry);
            m_table[slot].state = SlotOccupied;
            ++m_size;
        }
        ++m_rehashGeneration;
    }

    static constexpr uint64_t kRetentionFrames = 120;
    static constexpr uint64_t kPruneInterval = 60;

    std::vector<Slot> m_table;
    size_t m_size = 0;
    size_t m_tombstones = 0;
    uint64_t m_recordingFrame = 0;
    uint64_t m_acceptedFrame = 0;
    uint64_t m_lastPruneFrame = 0;
    unsigned m_recordingSlot = 0;
    uint64_t m_acceptedRevision = 1;
    uint64_t m_rehashGeneration = 1;
    size_t m_recordedCount = 0;
    size_t m_acceptedCount = 0;
    bool m_recordingChanged = false;
};

} // namespace infernux
