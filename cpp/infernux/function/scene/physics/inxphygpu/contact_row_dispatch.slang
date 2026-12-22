// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

// The dispatch arguments are separate from the tiles and their count so the
// row kernel never binds an indirect argument as writable shader storage.
static const uint ContactRowGroupSize = 64;
[[vk::binding(26, 0)]] RWStructuredBuffer<Atomic<uint>> contactRowGrid;
[[vk::binding(27, 0)]] RWStructuredBuffer<Atomic<uint>> contactRowTileCount;
[[vk::binding(28, 0)]] RWStructuredBuffer<uint> contactRowTiles;
