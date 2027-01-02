// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Every accepted impact can remain a support until the end of the step.
// Size the history by the actual dispatch budget. Store two uint4 rows per
// impact and two off-diagonal entries per spill row beyond the shared cache.
#define INX_CCD_FILTER_CONNECTED 1u
#define INX_CCD_CONSERVATIVE 2u
#define INX_CCD_HAS_ANGULAR 4u
#define INX_CCD_MAX_ROUNDS 256
#define INX_CCD_LINEAR_GROUPS 4u
#define INX_CCD_ANGULAR_GROUPS 32u
#define INX_CCD_MAX_BOUNCED_BODIES (2u * INX_CCD_MAX_ROUNDS)
#define INX_CCD_BOUNCED_ROWS (INX_CCD_MAX_BOUNCED_BODIES / 4u)
#define INX_CCD_GROUP_HIT_ROWS (3u * (INX_CCD_LINEAR_GROUPS + INX_CCD_ANGULAR_GROUPS))
#define INX_CCD_HEADER_ROWS (11u + INX_CCD_BOUNCED_ROWS + INX_CCD_GROUP_HIT_ROWS)
#define INX_CCD_LOCAL_EDGES 256
#define INX_CCD_TRIANGLE(n) ((n) * ((n) - 1u) / 2u)
#define INX_CCD_STATE_ROWS(n) (INX_CCD_HEADER_ROWS + 2u * (n) + \
    (INX_CCD_TRIANGLE(n) > INX_CCD_LOCAL_EDGES ? (INX_CCD_TRIANGLE(n) - INX_CCD_LOCAL_EDGES + 1u) / 2u : 0u))

#ifdef __cplusplus
#include <cstdint>
namespace infernux::physics::inxphygpu
{
inline constexpr uint32_t ContactReportUnknownSeparation = 1;
static_assert(INX_CCD_MAX_ROUNDS < (1u << 15u)); // identity.w bits 1..15 hold the one-based sweep order.
inline constexpr uint32_t InlineContactReportCapacity = 4096;
inline constexpr uint32_t SceneCcdImpactCapacityExceeded = 32;
inline constexpr uint32_t SceneCcdUnresolvedSweep = 64;
inline constexpr uint32_t ContactReportFilterWitnessOnly = 1u;
inline constexpr uint32_t ContactReportFilterSkipStationary = 2u;
inline constexpr uint32_t ContactReportFilterEventWitness = 4u;
}
#else
static const uint ContactReportUnknownSeparation = 1;
static const uint InlineContactReportCapacity = 4096;
static const uint SceneCcdImpactCapacityExceeded = 32;
static const uint SceneCcdUnresolvedSweep = 64;
static const uint ContactReportFilterWitnessOnly = 1u;
static const uint ContactReportFilterSkipStationary = 2u;
static const uint ContactReportFilterEventWitness = 4u;

struct ContactReport
{
    float4 pointSeparation;
    float4 normal;
    float4 relativeVelocity;
    float4 impulse;
    uint4 endpoints; // Geometry A/B and their respective subshapes.
    uint4 identity; // Feature, trigger, solved impulse, flags.
};
#endif
