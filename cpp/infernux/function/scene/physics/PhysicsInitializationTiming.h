// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace infernux
{

/// Host timestamps for the first and last accepted Fixed packets of one admission.
/// Explicit waits overlap the acceptance-to-observation interval.
struct PhysicsSubmissionTiming
{
    uint64_t acceptedNs = 0;
    uint64_t observedNs = 0;
    uint64_t waitNs = 0;

    void Append(const PhysicsSubmissionTiming &packet) noexcept
    {
        if (!acceptedNs)
            acceptedNs = packet.acceptedNs;
        if (packet.observedNs)
            observedNs = packet.observedNs;
        waitNs += packet.waitNs;
    }
};

/// Initialize packets belonging to a single Fixed admission, including layout retries.
/// The host span can include intervening solves. Device time only covers Initialize.
struct PhysicsInitializationTiming
{
    uint64_t submitNs = 0;
    uint64_t completeNs = 0;
    uint64_t deviceNs = 0;
    uint32_t count = 0;
    bool deviceAvailable = false;

    void Append(const PhysicsInitializationTiming &packet) noexcept
    {
        if (count == 0)
            submitNs = packet.submitNs;
        completeNs = packet.completeNs;
        deviceAvailable = (count == 0 || deviceAvailable) && packet.deviceAvailable;
        deviceNs = deviceAvailable ? deviceNs + packet.deviceNs : 0;
        count += packet.count;
    }
};

} // namespace infernux
