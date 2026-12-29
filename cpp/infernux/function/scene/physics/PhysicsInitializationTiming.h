// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace infernux
{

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
