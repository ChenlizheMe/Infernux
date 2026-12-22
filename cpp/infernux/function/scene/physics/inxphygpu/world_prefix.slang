// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

static const uint WorldPrefixWidth = 64;
groupshared uint worldPrefix[2][WorldPrefixWidth];

// Each lane summarizes a contiguous run of world rows. Return the prefix
// preceding that run as well as the total needed by the indirect grids.
uint prefixWorldRuns(uint lane, uint size, out uint total)
{
    uint bank = 0;
    uint inclusive = size;
    worldPrefix[bank][lane] = inclusive;
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll]
    for (uint stride = 1; stride < WorldPrefixWidth; stride *= 2)
    {
        inclusive += lane < stride ? 0 : worldPrefix[bank][lane - stride];
        bank ^= 1u;
        worldPrefix[bank][lane] = inclusive;
        GroupMemoryBarrierWithGroupSync();
    }
    total = worldPrefix[bank][WorldPrefixWidth - 1];
    return inclusive - size;
}
