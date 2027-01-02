// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "InxPhyGpuContactPublication.h"
#include "contact_report_layout.slang"

#include <limits>
#include <stdexcept>

namespace infernux::physics::inxphygpu
{

PhysicsContactPublication::Frame
DecodeInxPhyGpuContactFrameFast(const std::vector<InxPhyGpuContactReport> &reports, size_t geometryCount,
                                const void *context,
                                PhysicsContactPublication::Surface (*resolveSurface)(const void *, uint32_t),
                                PhysicsContactPublication::Endpoint (*resolveGeometry)(const void *, uint32_t),
                                const PhysicsContactPublication::Policy &policy)
{
    PhysicsContactPublication::Frame result;
    result.policyVerified = true;
    if (reports.empty() || !policy.Requested())
        return result;
    policy.EnsureSorted();
    const bool checkSurface = !(policy.events && policy.triggers && policy.impulses);
    const bool useSurfaceCache = checkSurface && geometryCount <= 65536u && reports.size() >= 16u;
    static thread_local std::vector<uint8_t> geometryInterest;
    if (useSurfaceCache)
        geometryInterest.assign(geometryCount, 0xFFu);

    const auto lookupInterest = [&](uint32_t geom) -> uint8_t {
        uint8_t cached = geometryInterest[geom];
        if (cached == 0xFFu) {
            cached = policy.Interest(resolveSurface(context, geom));
            geometryInterest[geom] = cached;
        }
        return cached;
    };

    struct SortEntry
    {
        uint64_t pairKey;
        uint64_t subshapeKey;
        uint32_t identity1;
        uint32_t identity0;
        uint32_t index;
        uint32_t sweepOrder;
    };
    std::vector<SortEntry> order;
    order.reserve(reports.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(reports.size()); ++i) {
        const auto &rec = reports[i];
        const uint32_t gA = rec.endpoints[0];
        const uint32_t gB = rec.endpoints[1];
        if (gA >= geometryCount || gB >= geometryCount)
            throw std::out_of_range("inxphygpu contact report geometry index out of range");
        if (checkSurface) {
            const bool trigger = rec.identity[1] != 0;
            if (useSurfaceCache) {
                const bool always = trigger ? (policy.events && policy.triggers) : (policy.events || policy.impulses);
                if (!always) {
                    constexpr uint8_t collisionMask =
                        CollisionEnterInterest | CollisionStayInterest | CollisionExitInterest;
                    constexpr uint8_t triggerMask = TriggerEnterInterest | TriggerStayInterest | TriggerExitInterest;
                    const uint8_t mask = trigger ? triggerMask : collisionMask;
                    if ((policy.totalReceiverMask & mask) == 0 ||
                        ((lookupInterest(gA) | lookupInterest(gB)) & mask) == 0)
                        continue;
                }
            } else if (!policy.Observes(resolveSurface(context, gA), resolveSurface(context, gB), trigger)) {
                continue;
            }
        }
        order.push_back({(uint64_t{gA} << 32u) | uint64_t{gB},
                         (uint64_t{rec.endpoints[2]} << 32u) | uint64_t{rec.endpoints[3]}, rec.identity[1],
                         rec.identity[0], i, rec.identity[3] >> 1u});
    }
    if (order.empty())
        return result;

    // Each device group reserves its slots independently. Recover manifold
    // and feature order before choosing the lifecycle event's witness.
    std::sort(order.begin(), order.end(), [](const SortEntry &lhs, const SortEntry &rhs) {
        if (lhs.pairKey != rhs.pairKey)
            return lhs.pairKey < rhs.pairKey;
        if (lhs.subshapeKey != rhs.subshapeKey)
            return lhs.subshapeKey < rhs.subshapeKey;
        if (lhs.identity1 != rhs.identity1)
            return lhs.identity1 < rhs.identity1;
        if (lhs.identity0 != rhs.identity0)
            return lhs.identity0 < rhs.identity0;
        // Identical features must not depend on the number of other contacts
        // sorted, or on the order in which GPU lanes reserve report slots.
        return lhs.sweepOrder < rhs.sweepOrder;
    });

    result.manifolds.reserve(order.size());
    result.points.reserve(order.size());
    uint64_t cachedPairKey = UINT64_MAX;
    PhysicsContactPublication::Endpoint cachedA{}, cachedB{};
    const auto xyz = [](const ModelVector &value) { return glm::vec3(value[0], value[1], value[2]); };
    for (size_t pos = 0; pos < order.size();) {
        const auto &firstOrder = order[pos];
        const auto &first = reports[firstOrder.index];
        const auto &endpoints = first.endpoints;
        const bool trigger = firstOrder.identity1 != 0;
        size_t endPos = pos + 1;
        while (endPos < order.size()) {
            const auto &candOrder = order[endPos];
            if (candOrder.pairKey != firstOrder.pairKey || candOrder.subshapeKey != firstOrder.subshapeKey ||
                (candOrder.identity1 != 0) != trigger)
                break;
            ++endPos;
        }

        if (firstOrder.pairKey != cachedPairKey) {
            cachedPairKey = firstOrder.pairKey;
            cachedA = resolveGeometry(context, endpoints[0]);
            cachedB = resolveGeometry(context, endpoints[1]);
        }
        // The sorted range owns the final use of both endpoint references.
        // Only another subshape of this pair needs a copy of the base targets.
        const bool moreOfPair = endPos < order.size() && order[endPos].pairKey == firstOrder.pairKey;
        auto a = moreOfPair ? cachedA : std::move(cachedA);
        auto b = moreOfPair ? cachedB : std::move(cachedB);
        if (endpoints[2] != NoModelIndex)
            a.subshape = endpoints[2];
        if (endpoints[3] != NoModelIndex)
            b.subshape = endpoints[3];
        const size_t pointCount = policy.impulses && !trigger ? endPos - pos : 1u;
        result.manifolds.push_back(
            {std::move(a), std::move(b), trigger, result.points.size(), static_cast<uint32_t>(pointCount)});
        for (size_t k = pos; k < pos + pointCount; ++k) {
            const auto &point = reports[order[k].index];
            const float separation = (point.identity[3] & ContactReportUnknownSeparation) != 0
                                         ? std::numeric_limits<float>::quiet_NaN()
                                         : point.pointSeparation[3];
            result.points.push_back({xyz(point.pointSeparation), xyz(point.normal), xyz(point.relativeVelocity),
                                     xyz(point.impulse), point.identity[0], point.identity[2] != 0, separation});
        }
        pos = endPos;
    }
    return result;
}

PhysicsContactPublication::Frame
DecodeInxPhyGpuContactFrame(const std::vector<InxPhyGpuContactReport> &reports, size_t geometryCount,
                            const std::function<PhysicsContactPublication::Endpoint(uint32_t)> &resolveGeometry,
                            const PhysicsContactPublication::Policy &policy)
{
    const auto surfaceFn = [](const void *ctx, uint32_t geometry) -> PhysicsContactPublication::Surface {
        const auto &fn = *static_cast<const std::function<PhysicsContactPublication::Endpoint(uint32_t)> *>(ctx);
        return fn(geometry).SurfaceKey();
    };
    const auto endpointFn = [](const void *ctx, uint32_t geometry) -> PhysicsContactPublication::Endpoint {
        const auto &fn = *static_cast<const std::function<PhysicsContactPublication::Endpoint(uint32_t)> *>(ctx);
        return fn(geometry);
    };
    return DecodeInxPhyGpuContactFrameFast(reports, geometryCount, &resolveGeometry, surfaceFn, endpointFn, policy);
}

} // namespace infernux::physics::inxphygpu
