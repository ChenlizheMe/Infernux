// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "contact_report_layout.slang"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace infernux::physics::inxphygpu
{

enum class InxPhyGpuReadbackPurpose : uint8_t
{
    FixedSummary = 0,
    FixedStatusDetails,
    JointStateReactions,
    ObservedMotion,
    ObservedJoints,
    ParticleInline,
    ContactReportsInline,
    ContactReportsOverflow,
    ConsumerContinuation,
    StagingPreserve,
    HostBodiesInline,
    ExplicitQueries,
    Count
};

struct InxPhyGpuReadbackStatsEntry
{
    const char *purpose = "";
    uint64_t packets = 0;
    uint64_t standalonePackets = 0;
    uint64_t transferBytes = 0;
    uint64_t payloadBytes = 0;
    uint64_t hostWaitNs = 0;
    uint64_t packetWallNs = 0;
    uint64_t hostReadNs = 0;
    uint64_t hostDecodeNs = 0;
};

[[nodiscard]] std::vector<InxPhyGpuReadbackStatsEntry> SnapshotInxPhyGpuReadbackStats(bool reset = false);
void ResetInxPhyGpuReadbackStats() noexcept;

/// A layout may seed its first transfer with the sum of its predecessor worlds' reports.
class ContactReportReadbackPrefix
{
  public:
    [[nodiscard]] uint64_t ByteSize(uint64_t availableBytes, uint64_t recordBytes) const noexcept
    {
        return std::min<uint64_t>(std::max(m_records, m_firstTransfer), availableBytes / recordBytes) * recordBytes;
    }

    void Seed(uint64_t previousRecords, uint32_t capacity, uint64_t addedBodies = 0) noexcept
    {
        Observe(previousRecords, capacity);
        // Reserve one four-point manifold per new body for the first transfer
        // only. Cap the speculative copy at 24 KiB even for large layout changes.
        // Actual counts still drive persistent growth and any tail read.
        const uint64_t count = std::min<uint64_t>(previousRecords, capacity);
        const auto reserve = std::max(std::min<uint64_t>(count, 64), 4 * std::min<uint64_t>(addedBodies, 64));
        m_firstTransfer = static_cast<uint32_t>(std::min<uint64_t>(capacity, count + reserve));
    }

    [[nodiscard]] static bool Fits(uint32_t count, uint64_t readbackBytes, uint64_t recordBytes) noexcept
    {
        return uint64_t{count} * recordBytes <= readbackBytes;
    }

    void Observe(uint64_t observed, uint32_t capacity) noexcept
    {
        m_firstTransfer = 0;
        const auto count = static_cast<uint32_t>(std::min<uint64_t>(observed, capacity));
        if (m_records < count) {
            while (m_records < count)
                m_records = static_cast<uint32_t>(std::min<uint64_t>(2ull * m_records, capacity));
            m_quietStreak = 0;
            m_windowPeak = count;
            return;
        }
        m_windowPeak = std::max(m_windowPeak, count);
        if (m_records > 64u && uint64_t{count} * 4ull <= m_records) {
            if (++m_quietStreak >= 32u) {
                uint32_t target = 64u;
                const uint64_t desired = std::min<uint64_t>(uint64_t{m_windowPeak} * 2ull, capacity);
                while (target < desired)
                    target = static_cast<uint32_t>(std::min<uint64_t>(2ull * target, capacity));
                m_records = std::min(m_records, target);
                m_quietStreak = 0;
                m_windowPeak = 0;
            }
        } else {
            m_quietStreak = 0;
            m_windowPeak = count;
        }
    }

    [[nodiscard]] uint32_t AcceptSingleSlice(uint32_t count, uint32_t capacity, uint64_t receiptBytes,
                                             uint64_t recordBytes)
    {
        if (count > capacity)
            throw std::logic_error("Accepted inxphygpu contact report count exceeds its world capacity");
        const auto received = static_cast<uint32_t>(std::min<uint64_t>(count, receiptBytes / recordBytes));
        Observe(count, capacity);
        return received;
    }

  private:
    uint32_t m_records = 64;
    uint32_t m_firstTransfer = 0;
    uint32_t m_quietStreak = 0;
    uint32_t m_windowPeak = 0;
};

} // namespace infernux::physics::inxphygpu
