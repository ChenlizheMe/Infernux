// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#ifdef INX_AWAKE_SOLVER_WORLDS
[[vk::binding(61, 0)]] StructuredBuffer<uint> solverWorldRows;
#define INX_WORLD_ELEMENT_THREADS [numthreads(16, 4, 1)]
#define INX_WORLD_SCALAR_THREADS [numthreads(1, 64, 1)]
#else
#define INX_WORLD_ELEMENT_THREADS [numthreads(64, 1, 1)]
#define INX_WORLD_SCALAR_THREADS [numthreads(1, 1, 1)]
#endif

uint3 solverDispatchId(uint3 id)
{
#ifdef INX_AWAKE_SOLVER_WORLDS
    uint count, stride;
    solverWorldRows.GetDimensions(count, stride);
    id.y = id.y < count ? solverWorldRows[id.y] : 0xffffffffu;
#endif
    return id;
}
