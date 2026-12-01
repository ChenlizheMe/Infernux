#pragma once

#include "Frustum.h"
#include "InxRenderStruct.h"
#include "lighting/ShadowFrame.h"

#include <algorithm>
#include <vector>

namespace infernux
{

struct SceneShadowCaster
{
    const AABB &bounds;
    uint32_t layers;
    bool bounded;
};

inline SceneShadowCaster ShadowCasterForDraw(const DrawCall &draw, const AABB &bounds) noexcept
{
    return {bounds, draw.castsShadows ? draw.layerMask : 0u, !draw.devicePose.value && bounds.IsValid()};
}

// Classify consecutive casters without changing draw order. Directional views
// leave the near plane open for the shadow shader's depth pancaking.
class SceneShadowCasterGroups
{
  public:
    void Clear() noexcept { m_groups.clear(); }

    template <typename ReadCaster> void Prepare(uint32_t count, ReadCaster read)
    {
        constexpr uint32_t GroupSize = 64;
        m_groups.clear();
        m_groups.reserve((static_cast<size_t>(count) + GroupSize - 1) / GroupSize);
        for (uint32_t first = 0; first < count;) {
            auto &group = m_groups.emplace_back();
            group.first = first;
            group.count = std::min(GroupSize, count - first);
            bool hasBounds = false;
            for (uint32_t index = first; index < first + group.count; ++index) {
                const auto caster = read(index);
                group.intersection &= caster.layers;
                group.layers |= caster.layers;
                if (!caster.layers)
                    continue;
                if (!caster.bounded) {
                    group.bounded = false;
                    continue;
                }
                if (!hasBounds) {
                    group.bounds = caster.bounds;
                    hasBounds = true;
                } else {
                    group.bounds.min = glm::min(group.bounds.min, caster.bounds.min);
                    group.bounds.max = glm::max(group.bounds.max, caster.bounds.max);
                }
            }
            first += group.count;
        }
    }

    template <typename ReadCaster, typename Visit>
    void ForEachVisible(const Frustum &frustum, uint32_t layers, bool ignoreNear, ReadCaster read, Visit visit) const
    {
        using Relation = Frustum::AABBRelation;
        for (const auto &group : m_groups) {
            if (!(group.layers & layers))
                continue;
            const auto relation = group.bounded ? frustum.ClassifyAABB(group.bounds, ignoreNear) : Relation::Intersecting;
            if (relation == Relation::Outside)
                continue;
            const auto end = group.first + group.count;
            if (relation == Relation::Inside && (group.intersection & layers)) {
                for (auto index = group.first; index < end; ++index)
                    visit(index);
                continue;
            }
            for (auto index = group.first; index < end; ++index) {
                const auto caster = read(index);
                if ((caster.layers & layers) && (relation == Relation::Inside || !caster.bounded ||
                                                 frustum.IntersectsAABB(caster.bounds, ignoreNear)))
                    visit(index);
            }
        }
    }

    [[nodiscard]] bool AcceptsEveryCasterLayer(uint32_t layers) const
    {
        return std::all_of(m_groups.begin(), m_groups.end(),
                           [layers](const auto &group) { return (group.intersection & layers) != 0; });
    }

  private:
    struct Group
    {
        AABB bounds;
        uint32_t first = 0;
        uint32_t count = 0;
        uint32_t layers = 0;
        uint32_t intersection = UINT32_MAX;
        bool bounded = true;
    };
    std::vector<Group> m_groups;
};

class SceneShadowMeshDemand
{
  public:
    SceneShadowMeshDemand() = default;

    explicit SceneShadowMeshDemand(const lighting::ShadowFrame &frame)
    {
        Prepare(frame);
    }

    bool Prepare(const lighting::ShadowFrame &frame)
    {
        if (frame.views.size() == m_views.size() &&
            std::equal(frame.views.begin(), frame.views.end(), m_views.begin(), [](const auto &shadow, const auto &view) {
                return shadow.cullingMask == view.layers && shadow.viewProjection == view.projection &&
                       (shadow.type == lighting::ShadowViewType::DirectionalCascade) == view.ignoreNearPlane;
            }))
            return false;

        m_views.clear();
        m_views.reserve(frame.views.size());
        for (const auto &shadow : frame.views) {
            Frustum frustum;
            frustum.ExtractFromMatrix(shadow.viewProjection);
            m_views.push_back(
                {frustum, shadow.viewProjection, shadow.cullingMask,
                 shadow.type == lighting::ShadowViewType::DirectionalCascade});
        }
        return true;
    }

    [[nodiscard]] bool Includes(const DrawCall &draw) const
    {
        if (!draw.castsShadows)
            return false;
        const bool deviceBounds = draw.devicePose.value || !draw.worldBounds.IsValid();
        for (const auto &view : m_views)
            if ((view.layers & draw.layerMask) &&
                (deviceBounds || view.frustum.IntersectsAABB(draw.worldBounds, view.ignoreNearPlane)))
                return true;
        return false;
    }

    [[nodiscard]] uint64_t ViewMask(const DrawCall &draw) const
    {
        static_assert(lighting::MaxShadowViews <= 64);
        if (!draw.castsShadows)
            return 0;
        const bool deviceBounds = draw.devicePose.value || !draw.worldBounds.IsValid();
        uint64_t mask = 0;
        for (size_t index = 0; index < m_views.size(); ++index) {
            const auto &view = m_views[index];
            if ((view.layers & draw.layerMask) &&
                (deviceBounds || view.frustum.IntersectsAABB(draw.worldBounds, view.ignoreNearPlane)))
                mask |= uint64_t{1} << index;
        }
        return mask;
    }

    static void PrepareGroups(const std::vector<DrawCall> &draws, SceneShadowCasterGroups &groups)
    {
        groups.Prepare(static_cast<uint32_t>(draws.size()), [&](uint32_t index) {
            const auto &draw = draws[index];
            return ShadowCasterForDraw(draw, draw.worldBounds);
        });
    }

    void BuildViewMasks(const std::vector<DrawCall> &draws, const SceneShadowCasterGroups &groups,
                        std::vector<uint64_t> &masks) const
    {
        static_assert(lighting::MaxShadowViews <= 64);
        masks.assign(draws.size(), 0);
        if (m_views.empty())
            return;
        const auto read = [&](uint32_t index) {
            const auto &draw = draws[index];
            return ShadowCasterForDraw(draw, draw.worldBounds);
        };
        for (size_t index = 0; index < m_views.size(); ++index) {
            const auto &view = m_views[index];
            const uint64_t bit = uint64_t{1} << index;
            groups.ForEachVisible(view.frustum, view.layers, view.ignoreNearPlane, read,
                                  [&](uint32_t draw) { masks[draw] |= bit; });
        }
    }

  private:
    struct View
    {
        Frustum frustum;
        glm::mat4 projection;
        uint32_t layers;
        bool ignoreNearPlane;
    };
    std::vector<View> m_views;
};

} // namespace infernux
