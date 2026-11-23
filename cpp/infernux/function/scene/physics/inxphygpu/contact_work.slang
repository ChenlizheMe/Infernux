// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "linear_dispatch.slang"

static const uint ContactSortTileSize = 256;
static const uint ContactWorkGroupSize = 64;
static const uint ContactSortWork = 0;
static const uint ContactWakeWork = 1;
static const uint ContactMergeWork = 2;

[[vk::binding(44, 0)]] RWStructuredBuffer<uint> contactWorkOffsets;

uint2 resolveContactTile(uint3 group, uint phase, uint worlds, uint width)
{
    const uint tile = linearWorkIndex<1>(group);
    const uint base = phase * (worlds + 1);
    if (tile >= contactWorkOffsets[base + worlds])
        return uint2(0xffffffffu, 0);
    uint lo = 0;
    uint hi = worlds - 1;
    while (lo < hi)
    {
        const uint middle = lo + (hi - lo) / 2;
        if (tile < contactWorkOffsets[base + middle + 1])
            hi = middle;
        else
            lo = middle + 1;
    }
    return uint2(lo, (tile - contactWorkOffsets[base + lo]) * width);
}
