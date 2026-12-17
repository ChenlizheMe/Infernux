#pragma once

#include "RayGeometry.h"

#include <function/renderer/RenderLightingSource.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

namespace infernux::raytracing
{

struct RayShadowInstance
{
    uint32_t surfaceId;
    uint32_t layerMask;
    bool castsShadows;
    bool receivesShadows;
    glm::mat4 objectToWorld;
    spatial::Bounds bounds;
};

struct RayShadowState
{
    uint32_t serial = 1;
    uint64_t lightingGeneration = 0;
    std::vector<RayShadowInstance> instances;
    std::vector<std::array<uint32_t, 4>> stamps;
};

/// Tracks the latest potentially invalidating light path change for each
/// secondary surface. Visits and stamp copies consume the geometry CPU budget.
class RayShadowChanges
{
  public:
    RayShadowChanges(const RayShadowState *previous, std::vector<RayShadowInstance> instances,
                     const RayInstancePage &page, const RenderLightingSource &lighting, size_t surfaceCount,
                     bool deformed)
        : m_previous(previous), m_page(page), m_lighting(lighting),
          m_stampCount(std::max(size_t{1}, (surfaceCount + 3) / 4)), m_resetSlots(deformed)
    {
        m_state.instances = std::move(instances);
        m_state.lightingGeneration = lighting.generation;
        m_state.stamps.reserve(m_stampCount);
        if (m_previous) {
            m_state.serial = m_previous->serial;
            m_resetSlots |= m_previous->lightingGeneration != m_state.lightingGeneration ||
                            m_previous->instances.size() != m_state.instances.size() ||
                            m_previous->stamps.size() != m_stampCount;
            if (m_resetSlots)
                MarkVisibilityChange();
            else
                m_changedCasters.reserve(m_state.instances.size());
        }
    }

    [[nodiscard]] bool Advance(uint32_t &budget)
    {
        while (budget && m_phase != Phase::Done) {
            switch (m_phase) {
            case Phase::CopyStamps: {
                if (m_state.stamps.size() == m_stampCount) {
                    m_phase = Phase::Compare;
                    break;
                }
                const size_t remaining = m_stampCount - m_state.stamps.size();
                const size_t chunk = std::min<size_t>(budget, remaining);
                if (m_previous && !m_resetSlots) {
                    const auto startIt = m_previous->stamps.begin() + static_cast<ptrdiff_t>(m_state.stamps.size());
                    m_state.stamps.insert(m_state.stamps.end(), startIt, startIt + static_cast<ptrdiff_t>(chunk));
                } else {
                    m_state.stamps.resize(m_state.stamps.size() + chunk, std::array<uint32_t, 4>{});
                }
                budget -= static_cast<uint32_t>(chunk);
                break;
            }
            case Phase::Compare:
                if (m_cursor == m_state.instances.size()) {
                    m_cursor = 0;
                    m_phase = m_resetSlots ? Phase::ResetSlots : m_changedCasters.empty() ? Phase::Done : Phase::Lights;
                    break;
                }
                Compare(m_cursor++);
                --budget;
                break;
            case Phase::ResetSlots: {
                if (m_cursor == m_stampCount) {
                    m_phase = Phase::Done;
                    break;
                }
                const size_t chunk = std::min<size_t>(budget, m_stampCount - m_cursor);
                const std::array<uint32_t, 4> stamp{m_state.serial, m_state.serial, m_state.serial, m_state.serial};
                std::fill_n(m_state.stamps.begin() + static_cast<ptrdiff_t>(m_cursor), chunk, stamp);
                m_cursor += chunk;
                budget -= static_cast<uint32_t>(chunk);
                break;
            }
            case Phase::Lights:
                if (m_cursor == m_lighting.lights.size()) {
                    m_cursor = m_page.nodes.size();
                    if (m_lights.empty() || m_cursor == 0) {
                        m_phase = Phase::Done;
                    } else {
                        m_receivers.resize(m_cursor);
                        m_phase = Phase::IndexReceivers;
                    }
                    break;
                }
                PrepareLight(m_lighting.lights[m_cursor++]);
                --budget;
                break;
            case Phase::IndexReceivers:
                if (m_cursor == 0) {
                    m_phase = m_receivers.front().layers == 0 ? Phase::Done : Phase::Query;
                    break;
                }
                IndexReceivers(static_cast<uint32_t>(--m_cursor));
                --budget;
                break;
            case Phase::Query:
                if (m_changedCasters.size() >= kBatchCasterThreshold) {
                    if (m_receivers.front().layers == 0 ||
                        (m_batchStack.empty() && m_nextLight == m_lights.size())) {
                        m_phase = Phase::Done;
                        break;
                    }
                    if (!m_batchStack.empty()) {
                        const auto frame = m_batchStack.back();
                        m_batchStack.pop_back();
                        VisitBatch(frame);
                    } else {
                        PrepareBatchLight(m_lights[m_nextLight++]);
                    }
                    --budget;
                    break;
                }
                if (m_receivers.front().layers == 0 ||
                    (m_stackSize == 0 && m_nextCaster == m_changedCasters.size())) {
                    m_phase = Phase::Done;
                    break;
                }
                if (m_stackSize != 0) {
                    Visit(m_stack[--m_stackSize]);
                } else {
                    PrepareQuery(m_changedCasters[m_nextCaster], m_lights[m_nextLight]);
                    if (++m_nextLight == m_lights.size()) {
                        m_nextLight = 0;
                        ++m_nextCaster;
                    }
                }
                --budget;
                break;
            case Phase::Done:
                break;
            }
        }
        return m_phase == Phase::Done;
    }

    [[nodiscard]] RayShadowState Take()
    {
        return std::move(m_state);
    }

  private:
    using Vec = glm::dvec3;

    struct Box
    {
        Vec lower;
        Vec upper;
    };

    struct ShadowLight
    {
        uint32_t layers = 0;
        std::array<Vec, 3> axes{};
        std::array<Box, 4> endpoints{};
        uint32_t endpointCount = 0;
        double range = 0;

        [[nodiscard]] bool IsDirectional() const noexcept
        {
            return endpointCount == 0;
        }
    };

    enum class Phase : uint8_t
    {
        CopyStamps,
        Compare,
        ResetSlots,
        Lights,
        IndexReceivers,
        Query,
        Done
    };

    struct ReceiverNode
    {
        uint32_t layers = 0;
        uint32_t parent = kInvalidRayIndex;
    };

    static Vec NumericPadding(const Vec &magnitude)
    {
        // Include the ray origin's 256-ULP normal offset, plus error in hit
        // reconstruction and light direction. Pad before projection.
        constexpr double scale = 512.0 * std::numeric_limits<float>::epsilon();
        return glm::max(Vec(2.0 / 65536.0), scale * magnitude);
    }

    static Box PaddedBox(const Vec &lower, const Vec &upper)
    {
        const Vec padding = NumericPadding(glm::max(glm::abs(lower), glm::abs(upper)));
        return {lower - padding, upper + padding};
    }

    static Box PaddedBox(const spatial::Bounds &bounds)
    {
        return PaddedBox(Vec(bounds.minimum), Vec(bounds.maximum));
    }

    static Box PaddedBox(const spatial::BvhNode &node)
    {
        return PaddedBox({node.minimum[0], node.minimum[1], node.minimum[2]},
                         {node.maximum[0], node.maximum[1], node.maximum[2]});
    }

    static Box Project(const Box &box, const std::array<Vec, 3> &axes)
    {
        const Vec center = 0.5 * (box.lower + box.upper);
        const Vec extent = 0.5 * (box.upper - box.lower);
        Box projection;
        for (int axis = 0; axis < 3; ++axis) {
            const double t = glm::dot(axes[axis], center);
            const double r = glm::dot(glm::abs(axes[axis]), extent);
            projection.lower[axis] = t - r;
            projection.upper[axis] = t + r;
        }
        return projection;
    }

    static bool ClipPathTime(double start, double end, double limit, double &first, double &last) noexcept
    {
        if (start <= limit && end <= limit)
            return true;
        if (start > limit && end > limit)
            return false;
        const double crossing = (limit - start) / (end - start);
        constexpr double kPad = 2.0 * std::numeric_limits<double>::epsilon();
        constexpr double kMinStep = std::numeric_limits<double>::min();
        if (start > limit) {
            const double low = crossing > 0.0 ? std::max(0.0, crossing * (1.0 - kPad) - kMinStep) : 0.0;
            first = std::max(first, low);
        } else {
            const double high = crossing < 1.0 ? std::min(1.0, crossing + (1.0 - crossing) * kPad + kMinStep) : 1.0;
            last = std::min(last, high);
        }
        return first <= last;
    }

    static bool PathOverlaps(const Box &emitter, const Box &receiver, const Box &caster)
    {
        // At each t the set of possible segment points is the interpolated
        // axis-aligned box. All three axes must overlap at the same t.
        double first = 0.0;
        double last = 1.0;
        for (int axis = 0; axis < 3; ++axis) {
            if (!ClipPathTime(emitter.lower[axis], receiver.lower[axis], caster.upper[axis], first, last) ||
                !ClipPathTime(-emitter.upper[axis], -receiver.upper[axis], -caster.lower[axis], first, last))
                return false;
        }
        return true;
    }

    [[nodiscard]] bool MayReach(const Box &receiver) const
    {
        const auto &light = *m_queryLight;
        if (light.IsDirectional()) {
            const Box projection = Project(receiver, light.axes);
            for (uint32_t side = 0; side < m_queryCasterCount; ++side) {
                const auto &caster = m_queryCasters[side];
                if (projection.lower.x <= caster.upper.x && caster.lower.x <= projection.upper.x &&
                    projection.lower.y <= caster.upper.y && caster.lower.y <= projection.upper.y &&
                    projection.lower.z <= caster.upper.z)
                    return true;
            }
            return false;
        }

        for (uint32_t sample = 0; sample < light.endpointCount; ++sample) {
            const auto &endpoint = light.endpoints[sample];
            const Vec gap =
                glm::max(Vec(0.0), glm::max(receiver.lower - endpoint.upper, endpoint.lower - receiver.upper));
            if (glm::dot(gap, gap) > light.range * light.range)
                continue;
            for (uint32_t side = 0; side < m_queryCasterCount; ++side)
                if (PathOverlaps(endpoint, receiver, m_queryCasters[side]))
                    return true;
        }
        return false;
    }

    [[nodiscard]] uint32_t &Stamp(uint32_t surfaceId)
    {
        return m_state.stamps[surfaceId >> 2u][surfaceId & 3u];
    }

    // Re-publishing an identical TLAS preserves every view's accumulated light.
    // All changes in one publication share one serial, including a counter wrap.
    void MarkVisibilityChange()
    {
        m_state.serial = m_previous->serial + 1u;
        if (m_state.serial == 0u) {
            m_state.serial = 1u;
            m_resetSlots = true;
        }
    }

    void Compare(size_t index)
    {
        auto &current = m_state.instances[index];
        current.bounds = m_page.sourceBounds[index];
        if (!m_previous || m_resetSlots)
            return;
        const auto &prior = m_previous->instances[index];
        if (current.surfaceId != prior.surfaceId) {
            MarkVisibilityChange();
            m_resetSlots = true;
            return;
        }
        const bool moved = current.objectToWorld != prior.objectToWorld;
        const bool changedLayer = current.layerMask != prior.layerMask;
        const bool receiverChanged = moved || changedLayer || current.receivesShadows != prior.receivesShadows;
        const bool casterChanged = current.castsShadows != prior.castsShadows;
        if (!receiverChanged && !casterChanged)
            return;
        MarkVisibilityChange();
        if (receiverChanged)
            Stamp(current.surfaceId) = m_state.serial;
        if ((current.castsShadows || prior.castsShadows) && (moved || changedLayer || casterChanged))
            m_changedCasters.push_back(index);
    }

    void PrepareLight(const RenderLightSource &source)
    {
        // Matches the geometry domain and shadow selection of inx_transport_light.
        constexpr uint32_t geometryDomain = 1u;
        constexpr uint32_t directional = 0u;
        constexpr uint32_t rectangle = 3u;
        if (!source.shadows || source.shadowStrength <= 0.0f || source.intensity <= 0.0f ||
            !(source.influenceDomains & geometryDomain) || !source.cullingMask ||
            (source.type != directional && source.range <= 0.0f))
            return;

        auto &light = m_lights.emplace_back();
        light.layers = source.cullingMask;
        if (source.type == directional) {
            const Vec towardLight = glm::dot(source.direction, source.direction) > 0.0f
                                        ? -glm::normalize(Vec(source.direction))
                                        : Vec(0.0, 1.0, 0.0);
            const Vec axis = std::abs(towardLight.y) < 0.9 ? Vec(0.0, 1.0, 0.0) : Vec(1.0, 0.0, 0.0);
            const Vec tangent = glm::normalize(glm::cross(towardLight, axis));
            light.axes = {tangent, glm::cross(towardLight, tangent), towardLight};
            return;
        }

        light.range = double(source.range) * (1.0 + 8.0 * std::numeric_limits<float>::epsilon());
        light.endpointCount = 1;
        const Vec position(source.position);
        light.endpoints[0] = PaddedBox(position, position);
        if (source.type == rectangle) {
            const Vec right = glm::normalize(Vec(source.right)) * (0.5 * source.areaSize.x);
            const Vec up = glm::normalize(Vec(source.up)) * (0.5 * source.areaSize.y);
            // Endpoint cancellation can be large even when its final world coordinate is near zero.
            const Vec padding = NumericPadding(glm::abs(position) + glm::abs(right) + glm::abs(up));
            light.endpointCount = 4;
            for (uint32_t i = 0; i < light.endpointCount; ++i) {
                const Vec endpoint = position + ((i & 1u) ? right : -right) + ((i & 2u) ? up : -up);
                light.endpoints[i] = {endpoint - padding, endpoint + padding};
            }
        }
    }

    void PrepareQuery(size_t instanceIndex, const ShadowLight &light)
    {
        if ((m_receivers.front().layers & light.layers) == 0)
            return;
        m_queryLight = &light;
        m_queryCasterCount = 0;
        const auto add = [&](const RayShadowInstance &caster) {
            if (caster.castsShadows && (caster.layerMask & light.layers) != 0u) {
                const auto bounds = PaddedBox(caster.bounds);
                m_queryCasters[m_queryCasterCount++] = light.IsDirectional() ? Project(bounds, light.axes) : bounds;
            }
        };
        add(m_previous->instances[instanceIndex]);
        add(m_state.instances[instanceIndex]);
        if (m_queryCasterCount)
            m_stack[m_stackSize++] = 0;
    }

    const RayShadowInstance &Receiver(uint32_t index) const
    {
        return m_state.instances[m_page.topology->primitiveOrder[index]];
    }

    uint32_t ReceiverLayers(const RayShadowInstance &receiver)
    {
        return receiver.receivesShadows && Stamp(receiver.surfaceId) != m_state.serial ? receiver.layerMask : 0;
    }

    void IndexReceivers(uint32_t index)
    {
        const auto &node = m_page.nodes[index];
        auto &layers = m_receivers[index].layers;
        if ((node.second & spatial::kBvhLeafBit) == 0) {
            m_receivers[node.first].parent = index;
            m_receivers[node.second].parent = index;
            layers = m_receivers[node.first].layers | m_receivers[node.second].layers;
        } else {
            const auto count = node.second & ~spatial::kBvhLeafBit;
            for (uint32_t i = node.first; i < node.first + count; ++i)
                layers |= ReceiverLayers(Receiver(i));
        }
    }

    void Visit(uint32_t index)
    {
        const auto &node = m_page.nodes[index];
        if ((m_receivers[index].layers & m_queryLight->layers) == 0 || !MayReach(PaddedBox(node)))
            return;
        if ((node.second & spatial::kBvhLeafBit) == 0) {
            m_stack[m_stackSize++] = node.second;
            m_stack[m_stackSize++] = node.first;
            return;
        }
        const auto count = node.second & ~spatial::kBvhLeafBit;
        uint32_t remaining = 0;
        for (uint32_t i = node.first; i < node.first + count; ++i) {
            const auto &receiver = Receiver(i);
            const auto layers = ReceiverLayers(receiver);
            if ((layers & m_queryLight->layers) != 0u && MayReach(PaddedBox(receiver.bounds)))
                Stamp(receiver.surfaceId) = m_state.serial;
            else
                remaining |= layers;
        }
        // Receiver stamps only advance during this traversal. Retire empty
        // branches so later casters need not test the same bounds.
        while (m_receivers[index].layers != remaining) {
            m_receivers[index].layers = remaining;
            index = m_receivers[index].parent;
            if (index == kInvalidRayIndex)
                break;
            const auto &parent = m_page.nodes[index];
            remaining = m_receivers[parent.first].layers | m_receivers[parent.second].layers;
        }
    }

    static constexpr size_t kBatchCasterThreshold = 8;
    static constexpr uint32_t kCasterGroupArity = 8;
    static constexpr uint32_t kCasterMaxLevels = 8;
    static constexpr uint32_t kCasterLevelShift = 28;
    static constexpr uint32_t kCasterIndexMask = (1u << kCasterLevelShift) - 1u;

    struct BatchQueryFrame
    {
        uint32_t nodeIndex = 0;
        uint32_t casterBegin = 0;
        uint32_t casterCount = 0;
        uint32_t poolRewind = 0;
    };

    struct CasterLevelRange
    {
        uint32_t offset = 0;
        uint32_t count = 0;
    };

    static uint32_t PackCasterRef(uint32_t level, uint32_t index) noexcept
    {
        return (level << kCasterLevelShift) | index;
    }

    static double BoxExtentSquared(const Box &box) noexcept
    {
        const Vec d = box.upper - box.lower;
        return glm::dot(d, d);
    }

    static Box UnionBox(const Box &a, const Box &b) noexcept
    {
        return {glm::min(a.lower, b.lower), glm::max(a.upper, b.upper)};
    }

    [[nodiscard]] const Box &CasterBox(uint32_t ref) const noexcept
    {
        const uint32_t level = ref >> kCasterLevelShift;
        const uint32_t index = ref & kCasterIndexMask;
        return m_lightCasters[m_casterLevels[level].offset + index];
    }

    static bool DirectionalOverlap(const Box &projection, const Box &caster) noexcept
    {
        return projection.lower.x <= caster.upper.x && caster.lower.x <= projection.upper.x &&
               projection.lower.y <= caster.upper.y && caster.lower.y <= projection.upper.y &&
               projection.lower.z <= caster.upper.z;
    }

    static uint32_t ActiveEndpoints(const ShadowLight &light, const Box &receiver,
                                    std::array<uint32_t, 4> &indices) noexcept
    {
        uint32_t count = 0;
        const double maxDistSq = light.range * light.range;
        for (uint32_t sample = 0; sample < light.endpointCount; ++sample) {
            const auto &endpoint = light.endpoints[sample];
            const Vec gap =
                glm::max(Vec(0.0), glm::max(receiver.lower - endpoint.upper, endpoint.lower - receiver.upper));
            if (glm::dot(gap, gap) <= maxDistSq)
                indices[count++] = sample;
        }
        return count;
    }

    static bool LocalCasterReaches(const ShadowLight &light, const std::array<uint32_t, 4> &endpoints,
                                   uint32_t endpointCount, const Box &receiver, const Box &caster) noexcept
    {
        for (uint32_t i = 0; i < endpointCount; ++i)
            if (PathOverlaps(light.endpoints[endpoints[i]], receiver, caster))
                return true;
        return false;
    }

    void PrepareBatchLight(const ShadowLight &light)
    {
        m_batchStack.clear();
        m_lightCasters.clear();
        m_casterSubsetPool.clear();
        m_casterLevelCount = 0;
        if ((m_receivers.front().layers & light.layers) == 0)
            return;

        m_queryLight = &light;
        m_lightCasters.reserve(m_changedCasters.size() * 2u + (m_changedCasters.size() / 2u) + 8u);
        const auto emitInstance = [&](size_t instanceIndex) {
            const auto &prior = m_previous->instances[instanceIndex];
            const auto &curr = m_state.instances[instanceIndex];
            bool hasPrev = false;
            Box prevBox{};
            if (prior.castsShadows && (prior.layerMask & light.layers) != 0u) {
                const auto bounds = PaddedBox(prior.bounds);
                prevBox = light.IsDirectional() ? Project(bounds, light.axes) : bounds;
                m_lightCasters.push_back(prevBox);
                hasPrev = true;
            }
            if (curr.castsShadows && (curr.layerMask & light.layers) != 0u) {
                const auto bounds = PaddedBox(curr.bounds);
                const Box currBox = light.IsDirectional() ? Project(bounds, light.axes) : bounds;
                if (!hasPrev || currBox.lower != prevBox.lower || currBox.upper != prevBox.upper)
                    m_lightCasters.push_back(currBox);
            }
        };

        if (m_page.topology && m_page.topology->primitiveOrder.size() == m_state.instances.size()) {
            if (m_changedMask.empty()) {
                m_changedMask.assign(m_state.instances.size(), 0u);
                for (const size_t instanceIndex : m_changedCasters)
                    m_changedMask[instanceIndex] = 1u;
            }
            for (const uint32_t instanceIndex : m_page.topology->primitiveOrder) {
                if (m_changedMask[instanceIndex])
                    emitInstance(instanceIndex);
            }
        } else {
            for (const size_t instanceIndex : m_changedCasters)
                emitInstance(instanceIndex);
        }
        if (m_lightCasters.empty())
            return;

        const auto leafCount = static_cast<uint32_t>(m_lightCasters.size());
        m_casterLevels[0] = {0u, leafCount};
        m_casterLevelCount = 1u;
        while (m_casterLevelCount < kCasterMaxLevels && m_casterLevels[m_casterLevelCount - 1u].count > 1u) {
            const auto prev = m_casterLevels[m_casterLevelCount - 1u];
            const uint32_t nextOffset = static_cast<uint32_t>(m_lightCasters.size());
            const uint32_t nextCount = (prev.count + kCasterGroupArity - 1u) / kCasterGroupArity;
            for (uint32_t g = 0; g < nextCount; ++g) {
                const uint32_t first = g * kCasterGroupArity;
                const uint32_t end = std::min(prev.count, first + kCasterGroupArity);
                Box merged = m_lightCasters[prev.offset + first];
                for (uint32_t k = first + 1u; k < end; ++k)
                    merged = UnionBox(merged, m_lightCasters[prev.offset + k]);
                m_lightCasters.push_back(merged);
            }
            m_casterLevels[m_casterLevelCount++] = {nextOffset, nextCount};
        }

        const uint32_t topLevel = m_casterLevelCount - 1u;
        const uint32_t topCount = m_casterLevels[topLevel].count;
        m_casterSubsetPool.resize(topCount);
        for (uint32_t i = 0; i < topCount; ++i)
            m_casterSubsetPool[i] = PackCasterRef(topLevel, i);
        m_batchStack.reserve(spatial::kBvhMaximumDepth + 1u);
        m_batchStack.push_back({0u, 0u, topCount, 0u});
    }

    template <typename ReachFn>
    void FilterCasterRefsForNode(const BatchQueryFrame &frame, double nodeExtentSq, ReachFn &&reaches)
    {
        std::array<uint32_t, kCasterMaxLevels * kCasterGroupArity> expandStack{};
        for (uint32_t i = 0; i < frame.casterCount; ++i) {
            uint32_t sp = 0;
            expandStack[sp++] = m_casterSubsetPool[frame.casterBegin + i];
            while (sp != 0u) {
                const uint32_t ref = expandStack[--sp];
                const Box &cBox = CasterBox(ref);
                if (!reaches(cBox))
                    continue;
                const uint32_t level = ref >> kCasterLevelShift;
                if (level > 0u && BoxExtentSquared(cBox) > nodeExtentSq) {
                    const uint32_t idx = ref & kCasterIndexMask;
                    const uint32_t childLevel = level - 1u;
                    const uint32_t childTotal = m_casterLevels[childLevel].count;
                    const uint32_t firstChild = idx * kCasterGroupArity;
                    const uint32_t endChild = std::min(childTotal, firstChild + kCasterGroupArity);
                    for (uint32_t c = endChild; c > firstChild; --c)
                        expandStack[sp++] = PackCasterRef(childLevel, c - 1u);
                } else {
                    m_casterSubsetPool.push_back(ref);
                }
            }
        }
    }

    template <typename ReachFn>
    bool AnyLeafCasterReaches(uint32_t filteredBegin, uint32_t filteredCount, ReachFn &&reaches) const noexcept
    {
        std::array<uint32_t, kCasterMaxLevels * kCasterGroupArity> expandStack{};
        for (uint32_t c = 0; c < filteredCount; ++c) {
            uint32_t sp = 0;
            expandStack[sp++] = m_casterSubsetPool[filteredBegin + c];
            while (sp != 0u) {
                const uint32_t ref = expandStack[--sp];
                if (!reaches(CasterBox(ref)))
                    continue;
                const uint32_t level = ref >> kCasterLevelShift;
                if (level == 0u)
                    return true;
                const uint32_t idx = ref & kCasterIndexMask;
                const uint32_t childLevel = level - 1u;
                const uint32_t childTotal = m_casterLevels[childLevel].count;
                const uint32_t firstChild = idx * kCasterGroupArity;
                const uint32_t endChild = std::min(childTotal, firstChild + kCasterGroupArity);
                for (uint32_t k = endChild; k > firstChild; --k)
                    expandStack[sp++] = PackCasterRef(childLevel, k - 1u);
            }
        }
        return false;
    }

    void VisitBatch(const BatchQueryFrame &frame)
    {
        uint32_t index = frame.nodeIndex;
        const auto &light = *m_queryLight;
        if ((m_receivers[index].layers & light.layers) == 0) {
            m_casterSubsetPool.resize(frame.poolRewind);
            return;
        }

        const auto &node = m_page.nodes[index];
        const Box nodeBox = PaddedBox(node);
        const uint32_t filteredBegin = static_cast<uint32_t>(m_casterSubsetPool.size());
        if (light.IsDirectional()) {
            const Box projection = Project(nodeBox, light.axes);
            FilterCasterRefsForNode(frame, BoxExtentSquared(projection),
                                    [&](const Box &caster) noexcept { return DirectionalOverlap(projection, caster); });
        } else {
            std::array<uint32_t, 4> endpoints{};
            const uint32_t endpointCount = ActiveEndpoints(light, nodeBox, endpoints);
            if (endpointCount != 0) {
                FilterCasterRefsForNode(frame, BoxExtentSquared(nodeBox), [&](const Box &caster) noexcept {
                    return LocalCasterReaches(light, endpoints, endpointCount, nodeBox, caster);
                });
            }
        }

        const uint32_t filteredCount = static_cast<uint32_t>(m_casterSubsetPool.size()) - filteredBegin;
        if (filteredCount == 0) {
            m_casterSubsetPool.resize(frame.poolRewind);
            return;
        }

        if ((node.second & spatial::kBvhLeafBit) == 0) {
            m_batchStack.push_back({node.second, filteredBegin, filteredCount, frame.poolRewind});
            m_batchStack.push_back({node.first, filteredBegin, filteredCount, filteredBegin + filteredCount});
            return;
        }

        const auto count = node.second & ~spatial::kBvhLeafBit;
        uint32_t remaining = 0;
        for (uint32_t i = node.first; i < node.first + count; ++i) {
            const auto &receiver = Receiver(i);
            const auto layers = ReceiverLayers(receiver);
            bool hit = false;
            if ((layers & light.layers) != 0u) {
                const Box rBox = PaddedBox(receiver.bounds);
                if (light.IsDirectional()) {
                    const Box projection = Project(rBox, light.axes);
                    hit = AnyLeafCasterReaches(filteredBegin, filteredCount, [&](const Box &caster) noexcept {
                        return DirectionalOverlap(projection, caster);
                    });
                } else {
                    std::array<uint32_t, 4> endpoints{};
                    const uint32_t endpointCount = ActiveEndpoints(light, rBox, endpoints);
                    if (endpointCount != 0) {
                        hit = AnyLeafCasterReaches(filteredBegin, filteredCount, [&](const Box &caster) noexcept {
                            return LocalCasterReaches(light, endpoints, endpointCount, rBox, caster);
                        });
                    }
                }
            }
            if (hit)
                Stamp(receiver.surfaceId) = m_state.serial;
            else
                remaining |= layers;
        }
        m_casterSubsetPool.resize(frame.poolRewind);

        while (m_receivers[index].layers != remaining) {
            m_receivers[index].layers = remaining;
            index = m_receivers[index].parent;
            if (index == kInvalidRayIndex)
                break;
            const auto &parent = m_page.nodes[index];
            remaining = m_receivers[parent.first].layers | m_receivers[parent.second].layers;
        }
    }

    const RayShadowState *m_previous;
    const RayInstancePage &m_page;
    const RenderLightingSource &m_lighting;
    const size_t m_stampCount;
    RayShadowState m_state;
    bool m_resetSlots = false;
    Phase m_phase = Phase::CopyStamps;
    size_t m_cursor = 0;
    std::vector<size_t> m_changedCasters;
    std::vector<ShadowLight> m_lights;
    std::vector<ReceiverNode> m_receivers;
    size_t m_nextCaster = 0;
    size_t m_nextLight = 0;
    const ShadowLight *m_queryLight = nullptr;
    std::array<Box, 2> m_queryCasters{};
    uint32_t m_queryCasterCount = 0;
    std::array<uint32_t, spatial::kBvhMaximumDepth + 1> m_stack{};
    size_t m_stackSize = 0;
    std::vector<Box> m_lightCasters;
    std::vector<uint32_t> m_casterSubsetPool;
    std::vector<BatchQueryFrame> m_batchStack;
    std::vector<uint8_t> m_changedMask;
    std::array<CasterLevelRange, kCasterMaxLevels> m_casterLevels{};
    uint32_t m_casterLevelCount = 0;
};

} // namespace infernux::raytracing
