// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "model.slang"
#include "contact.slang"
#include "contact_report_layout.slang"
#include "constraint_data.slang"
#include "prescribed_motion.slang"
#include "scene_motion.slang"

struct ContactReportDispatch
{
    uint worldCount;
    uint substep;
    uint fixedStepOffset;
    uint substepAndStationaryWords; // Low 16 bits: substepCount, high 16 bits: stationaryWordsPerWorld.
};

[[vk::binding(0, 0)]] StructuredBuffer<uint4> settings;
[[vk::binding(1, 0)]] StructuredBuffer<Contact> contacts;
[[vk::binding(2, 0)]] StructuredBuffer<uint> counts;
[[vk::binding(3, 0)]] StructuredBuffer<uint4> topology;
[[vk::binding(4, 0)]] StructuredBuffer<uint4> reservations;
[[vk::binding(5, 0)]] StructuredBuffer<ConstraintSolveState> constraintState;
[[vk::binding(6, 0)]] StructuredBuffer<SpatialMotion> bodyVelocity;
[[vk::binding(7, 0)]] StructuredBuffer<float4> treeCom;
[[vk::binding(8, 0)]] RWStructuredBuffer<Atomic<uint>> stepStatus;
[[vk::binding(9, 0)]] RWStructuredBuffer<ContactReport> reports;
[[vk::binding(10, 0)]] ConstantBuffer<ContactReportDispatch> reportDispatch;
[[vk::binding(11, 0)]] StructuredBuffer<PrescribedMotion> prescribed;
[[vk::binding(12, 0)]] StructuredBuffer<uint> fixedSteps;
[[vk::binding(13, 0)]] StructuredBuffer<ContactReport> sweptReports;
[[vk::binding(14, 0)]] StructuredBuffer<uint> reportFilter;
[[vk::binding(15, 0)]] RWStructuredBuffer<ContactReport> inlineReports;
[[vk::binding(16, 0)]] StructuredBuffer<SceneBodyActivity> reportBodyActivity;

uint reportSubstepCount()
{
    return reportDispatch.substepAndStationaryWords & 0xFFFFu;
}

uint reportStationaryWordsPerWorld()
{
    return reportDispatch.substepAndStationaryWords >> 16u;
}

uint reportStationaryBase(uint worlds)
{
    return worlds + worlds * reportSubstepCount() + 1u;
}

uint reportFilterStride(uint geomCount)
{
    return 1u + max(1u, (geomCount + 15u) >> 4u);
}

uint reportFilterFlags(uint world, uint geomCount)
{
    return reportFilter[world * reportFilterStride(geomCount)];
}

bool observesGeometryPair(uint world, uint geomCount, uint geomA, uint geomB, bool trigger)
{
    const uint base = world * reportFilterStride(geomCount) + 1u;
    const uint bitsA = (reportFilter[base + (geomA >> 4u)] >> ((geomA & 15u) * 2u)) & 3u;
    const uint bitsB = (reportFilter[base + (geomB >> 4u)] >> ((geomB & 15u) * 2u)) & 3u;
    return ((bitsA | bitsB) & (trigger ? 2u : 1u)) != 0u;
}

bool isBodyStationaryBit(uint world, uint worlds, uint stationaryWords, uint body)
{
    const uint word = stepStatus[reportStationaryBase(worlds) + world * stationaryWords + (body >> 5u)].load();
    return (word & (1u << (body & 31u))) != 0u;
}

float3 pointSpeed<let HasPrescribed : bool>(uint geometry, uint world, float3 point)
{
    const uint4 limits = settings[0];
    const uint4 layout = settings[1];
    const uint2 address = topology[geometry].xy;
    if (HasPrescribed && address.y != NoIndex)
    {
        uint rows, stride;
        prescribed.GetDimensions(rows, stride);
        const PrescribedMotion motion = prescribed[world * (rows / reportDispatch.worldCount) + address.y];
        if (motion.step == fixedSteps[world] + reportDispatch.fixedStepOffset)
            return motion.linear.xyz + cross(motion.angular.xyz, point - motion.center);
    }
    const uint root = topology[limits.x + address.x].y;
    const uint base = world * layout.x;
    const SpatialMotion velocity = bodyVelocity[base + address.x];
    return velocity.linear.xyz + cross(velocity.angular.xyz, point - treeCom[base + root].xyz);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void clear_contact_report_counts(uint3 id : SV_DispatchThreadID)
{
    const uint worlds = reportDispatch.worldCount;
    const uint substeps = reportSubstepCount();
    if (id.x < worlds)
        stepStatus[worlds + reportDispatch.substep * worlds + id.x].store(0u);
    if (reportDispatch.substep == 0u && id.x == 0u)
        stepStatus[worlds + worlds * substeps].store(0u);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void clear_contact_report_counts_stationary(uint3 id : SV_DispatchThreadID)
{
    const uint worlds = reportDispatch.worldCount;
    const uint substeps = reportSubstepCount();
    if (id.x < worlds)
        stepStatus[worlds + reportDispatch.substep * worlds + id.x].store(0u);
    if (reportDispatch.substep == 0u && id.x == 0u)
        stepStatus[worlds + worlds * substeps].store(0u);

    const uint stationaryWords = reportStationaryWordsPerWorld();
    const uint totalStationaryWords = worlds * stationaryWords;
    if (reportDispatch.substep == 0u && id.x < totalStationaryWords)
    {
        const uint world = id.x / stationaryWords;
        const uint wordIndex = id.x - world * stationaryWords;
        const uint ng = settings[0].x;
        const uint nb = settings[1].x;
        const uint currentStep = fixedSteps[world] + reportDispatch.fixedStepOffset;
        const uint firstBody = wordIndex << 5u;
        const uint bitCount = firstBody < nb ? min(32u, nb - firstBody) : 0u;
        uint mask = 0u;
        for (uint k = 0u; k < bitCount; ++k)
        {
            const uint body = firstBody + k;
            const uint lastDof = topology[ng + body].x;
            const SceneBodyActivity act = reportBodyActivity[world * nb + body];
            const bool stationary = lastDof == NoIndex
                                        ? (act.marker != currentStep)
                                        : (act.group != NoIndex && act.supports != NoIndex);
            if (stationary)
                mask |= (1u << k);
        }
        stepStatus[reportStationaryBase(worlds) + id.x].store(mask);
    }
}

void reportContacts<let HasPrescribed : bool>(uint3 id)
{
    const uint4 limits = settings[0];
    const bool accepted = stepStatus[id.y].load() == 0u;
    const uint count = accepted ? min(counts[id.y], limits.y) : 0u;
    if (id.x >= count)
        return;

    const uint index = id.y * limits.y + id.x;
    const Contact source = contacts[index];
    const bool trigger = (source.geometry.w & (ContactConstraint | ContactProximity)) == 0u;
    if (!observesGeometryPair(id.y, limits.x, source.geometry.x, source.geometry.y, trigger))
        return;

    const uint filterFlags = reportFilterFlags(id.y, limits.x);
    // The host publishes only the lowest feature per manifold for events.
    // Solids emit features in increasing order. Keep all proximity candidates
    // (their final force is checked below), triggers and mesh subshapes.
    if ((filterFlags & ContactReportFilterEventWitness) != 0u && !trigger &&
        (source.geometry.w & (ContactManifoldSupport | ContactProximity)) == 0u &&
        (topology[source.geometry.x].z | topology[source.geometry.y].z) == 0u)
        return;
    if ((filterFlags & ContactReportFilterWitnessOnly) != 0u)
    {
        if (trigger)
        {
            if (source.identity.x != 0u)
                return;
        }
        else if ((source.geometry.w & (ContactManifoldSupport | ContactProximity)) == 0u)
        {
            return;
        }
    }

    const uint worlds = reportDispatch.worldCount;
    const uint stationaryWords = reportStationaryWordsPerWorld();
    if ((filterFlags & ContactReportFilterSkipStationary) != 0u && stationaryWords != 0u)
    {
        const uint bodyA = topology[source.geometry.x].x;
        const uint bodyB = topology[source.geometry.y].x;
        if (isBodyStationaryBit(id.y, worlds, stationaryWords, bodyA) &&
            isBodyStationaryBit(id.y, worlds, stationaryWords, bodyB))
            return;
    }

    const uint substeps = reportSubstepCount();
    const uint output = id.y + reportDispatch.substep * worlds;
    const uint stride = limits.y + settings[2 + worlds].x;
    const uint2 span = reservations[index].xy;
    if ((source.geometry.w & ContactManifoldSupport) == 0u &&
        (source.geometry.w & ContactProximity) != 0u &&
        (span.y == 0u || constraintState[id.y * limits.z + span.x].force <= 0.0))
        return;
    float3 force = float3(0.0);
    if (span.y != 0u)
    {
        const uint base = id.y * limits.z + span.x;
        force = constraintState[base].force * source.normalMargin.xyz;
        // The native scene solver uses an elliptic cone. Components 3..5
        // are angular torques; the public linear contact impulse excludes them.
        if (span.y >= 3u)
            force += constraintState[base + 1u].force * source.tangentAdhesion.xyz +
                     constraintState[base + 2u].force * source.bitangent.xyz;
    }
    const float3 point = source.positionDistance.xyz;
    const float3 relative = pointSpeed<HasPrescribed>(source.geometry.y, id.y, point) -
                            pointSpeed<HasPrescribed>(source.geometry.x, id.y, point);
    const float dt = asfloat(settings[2 + id.y].x);
    ContactReport rec = {source.positionDistance, float4(source.normalMargin.xyz, 0.0), float4(relative, 0.0),
                         float4(dt * force, 0.0), uint4(source.geometry.xy, source.identity.zw),
                         uint4(source.identity.x, uint(trigger), uint(span.y != 0u), 0u)};
    const uint slot = stepStatus[worlds + output].add(1u);
    reports[output * stride + slot] = rec;
    if (worlds == 1u && substeps == 1u)
        return;
    const uint inlineSlot = stepStatus[worlds + worlds * substeps].add(1u);
    if (inlineSlot < InlineContactReportCapacity)
    {
        rec.identity.w |= (output << 16u);
        inlineReports[inlineSlot] = rec;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void capture_contact_reports(uint3 id : SV_DispatchThreadID)
{
    reportContacts<false>(id);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void capture_controlled_contact_reports(uint3 id : SV_DispatchThreadID)
{
    reportContacts<true>(id);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void append_swept_contact_reports(uint3 id : SV_DispatchThreadID)
{
    if (stepStatus[id.y].load() != 0u)
        return;
    const uint4 limits = settings[0];
    const uint worlds = reportDispatch.worldCount;
    const uint substeps = reportSubstepCount();
    const uint output = id.y + reportDispatch.substep * worlds;
    const uint sweptCapacity = settings[2 + worlds].x;
    const uint sweptBase = id.y * (sweptCapacity + 1u);
    const uint sweptCount = min(sweptReports[sweptBase].identity.x, sweptCapacity);
    if (id.x >= sweptCount)
        return;
    ContactReport rec = sweptReports[sweptBase + 1u + id.x];
    // Match discrete features before swept hits, and preserve impact order
    // even when lanes allocate report slots out of order. Bits 16+ are the slice.
    rec.identity.w |= (id.x + 1u) << 1u;
    const bool trigger = rec.identity.y != 0u;
    if (!observesGeometryPair(id.y, limits.x, rec.endpoints.x, rec.endpoints.y, trigger))
        return;
    const uint slot = stepStatus[worlds + output].add(1u);
    reports[output * (limits.y + sweptCapacity) + slot] = rec;
    if (worlds == 1u && substeps == 1u)
        return;
    const uint inlineSlot = stepStatus[worlds + worlds * substeps].add(1u);
    if (inlineSlot < InlineContactReportCapacity)
    {
        rec.identity.w |= (output << 16u);
        inlineReports[inlineSlot] = rec;
    }
}
