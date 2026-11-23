// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

[[vk::binding(60, 0)]] StructuredBuffer<uint> fixedWorldSelection;

bool fixedWorldEnabled(uint world)
{
    return fixedWorldSelection[world] != 0u;
}

// Packed fixed dispatches already select their worlds through solverDispatchId.
bool fixedDispatchWorldEnabled(uint world)
{
#ifdef INX_AWAKE_SOLVER_WORLDS
    return world != 0xffffffffu;
#else
    return fixedWorldEnabled(world);
#endif
}
