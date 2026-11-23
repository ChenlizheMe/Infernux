// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

[[vk::binding(60, 0)]] StructuredBuffer<uint> fixedWorldSelection;

bool fixedWorldEnabled(uint world)
{
    return fixedWorldSelection[world] != 0u;
}
