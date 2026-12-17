// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "constraint_data.slang"
#include "contact_avbd_data.slang"
#include "contact_step_status.slang"

[[vk::binding(0,0)]] StructuredBuffer<uint4> settings;
[[vk::binding(1,0)]] StructuredBuffer<uint> counts;
[[vk::binding(2,0)]] StructuredBuffer<uint4> graph;
[[vk::binding(3,0)]] StructuredBuffer<uint> narrowphase;
[[vk::binding(4,0)]] StructuredBuffer<uint> candidates;
[[vk::binding(5,0)]] StructuredBuffer<uint> contacts;
[[vk::binding(6,0)]] RWStructuredBuffer<uint> status;
[[vk::binding(7,0)]] RWStructuredBuffer<uint> acceptedRows;
[[vk::binding(8,0)]] StructuredBuffer<uint> primalReject;
[[vk::binding(9,0)]] RWStructuredBuffer<uint> dualLeaderCounts;

uint checkAvbdStep(uint world)
{
    const uint4 cap = settings[0];
    const uint stride = AvbdGraphHeaderWords + settings[1].y / 6u + 2u * cap.z;
    const uint rawGraph = graph[world * stride].x;
    if (rawGraph == 0xffffffffu)
        return 0xffffffffu;
    const uint result = rawGraph | primalReject[world];
    const uint rows = counts[2u * world];
    const bool overflow = rows > cap.z || counts[2u * world + 1u] > cap.w;
    const uint failure = contactStepFailure(candidates[world] > contactStepLimits(settings).x,
        contacts[world] > cap.y, overflow, !overflow && result != 0u, narrowphase[world]);
    status[world] |= failure | (result & 0xffff0000u);
    return status[world] == 0u ? rows : 0xffffffffu;
}

[shader("compute")]
[numthreads(1,1,1)]
void avbd_begin_step(uint3 id : SV_DispatchThreadID)
{
    const uint rows = checkAvbdStep(id.y);
    acceptedRows[id.y] = rows;
    dualLeaderCounts[id.y] = rows == 0xffffffffu ? 0xffffffffu : 0u;
}

[shader("compute")]
[numthreads(1,1,1)]
void avbd_check_step(uint3 id : SV_DispatchThreadID)
{
    acceptedRows[id.y] = checkAvbdStep(id.y);
}
