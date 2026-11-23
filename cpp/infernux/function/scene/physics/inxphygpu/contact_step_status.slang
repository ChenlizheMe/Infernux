// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "convex_status.slang"

// The island queue has at most one entry per mass block. A rejected world has no entries.
static const uint IslandConstraintOverflow = 0xffffffffu;

uint2 contactStepLimits(StructuredBuffer<uint4> settings)
{
    return uint2(settings[2u + settings[1].z].y, settings[0].y);
}

uint contactStepFailure(bool candidates, bool contacts, bool rows, bool incomplete, uint narrowphase)
{
    return (candidates ? 1u : 0u) | (contacts ? 2u : 0u) | (rows ? 4u : 0u) |
           (incomplete ? 8u : 0u) | ((narrowphase & ConvexCapacityFlags) != 0u ? 16u : 0u);
}
