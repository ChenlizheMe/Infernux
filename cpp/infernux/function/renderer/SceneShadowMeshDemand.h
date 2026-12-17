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
    static constexpr uint32_t GroupSize = 64;

    void Clear() noexcept
    {
        m_groups.clear();
    }

    [[nodiscard]] size_t GroupCount() const noexcept
    {
        return m_groups.size();
    }

    template <typename ReadCaster> void RefreshGroup(size_t groupIndex, ReadCaster read)
    {
        if (groupIndex >= m_groups.size())
            return;
        auto &group = m_groups[groupIndex];
        group.layers = 0;
        group.intersection = UINT32_MAX;
        group.bounded = true;
        bool hasBounds = false;
        for (uint32_t index = group.first; index < group.first + group.count; ++index) {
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
    }

    template <typename ReadCaster> void Prepare(uint32_t count, ReadCaster read)
    {
        m_groups.clear();
        m_groups.reserve((static_cast<size_t>(count) + GroupSize - 1) / GroupSize);
        for (uint32_t first = 0; first < count;) {
            auto &group = m_groups.emplace_back();
            group.first = first;
            group.count = std::min(GroupSize, count - first);
            RefreshGroup(m_groups.size() - 1, read);
            first += group.count;
        }
    }

    template <typename ReadCaster, typename Visit>
    void ForEachVisible(const Frustum &frustum, uint32_t layers, bool ignoreNear, ReadCaster read, Visit visit,
                        const glm::vec4 *boundingSphere = nullptr, const glm::vec4 *extraPlanes = nullptr,
                        uint32_t extraPlaneCount = 0) const
    {
        const auto outsideSphere = [boundingSphere](const AABB &aabb) noexcept -> bool {
            if (!boundingSphere)
                return false;
            const glm::vec3 center(boundingSphere->x, boundingSphere->y, boundingSphere->z);
            const glm::vec3 clamped = glm::clamp(center, aabb.min, aabb.max);
            const glm::vec3 delta = center - clamped;
            return glm::dot(delta, delta) > boundingSphere->w;
        };
        using Relation = Frustum::AABBRelation;
        const auto classifyExtraPlanes = [extraPlanes, extraPlaneCount](const AABB &aabb) noexcept -> Relation {
            if (!extraPlanes || extraPlaneCount == 0)
                return Relation::Inside;
            Relation rel = Relation::Inside;
            for (uint32_t p = 0; p < extraPlaneCount; ++p) {
                const glm::vec4 &plane = extraPlanes[p];
                const glm::vec3 pVert(plane.x >= 0.0f ? aabb.max.x : aabb.min.x,
                                      plane.y >= 0.0f ? aabb.max.y : aabb.min.y,
                                      plane.z >= 0.0f ? aabb.max.z : aabb.min.z);
                if (pVert.x * plane.x + pVert.y * plane.y + pVert.z * plane.z + plane.w < 0.0f)
                    return Relation::Outside;
                if (rel == Relation::Inside) {
                    const glm::vec3 nVert(plane.x >= 0.0f ? aabb.min.x : aabb.max.x,
                                          plane.y >= 0.0f ? aabb.min.y : aabb.max.y,
                                          plane.z >= 0.0f ? aabb.min.z : aabb.max.z);
                    if (nVert.x * plane.x + nVert.y * plane.y + nVert.z * plane.z + plane.w < 0.0f)
                        rel = Relation::Intersecting;
                }
            }
            return rel;
        };
        const auto intersectsExtraPlanes = [extraPlanes, extraPlaneCount](const AABB &aabb) noexcept -> bool {
            for (uint32_t p = 0; p < extraPlaneCount; ++p) {
                const glm::vec4 &plane = extraPlanes[p];
                const float px = plane.x >= 0.0f ? aabb.max.x : aabb.min.x;
                const float py = plane.y >= 0.0f ? aabb.max.y : aabb.min.y;
                const float pz = plane.z >= 0.0f ? aabb.max.z : aabb.min.z;
                if (px * plane.x + py * plane.y + pz * plane.z + plane.w < 0.0f)
                    return false;
            }
            return true;
        };
        for (const auto &group : m_groups) {
            if (!(group.layers & layers))
                continue;
            if (group.bounded && outsideSphere(group.bounds))
                continue;
            auto relation = group.bounded ? frustum.ClassifyAABB(group.bounds, ignoreNear) : Relation::Intersecting;
            if (relation == Relation::Outside)
                continue;
            if (group.bounded && extraPlanes && extraPlaneCount > 0) {
                const auto extraRel = classifyExtraPlanes(group.bounds);
                if (extraRel == Relation::Outside)
                    continue;
                if (extraRel == Relation::Intersecting)
                    relation = Relation::Intersecting;
            }
            const auto end = group.first + group.count;
            if (relation == Relation::Inside && (group.intersection & layers) && !boundingSphere) {
                for (auto index = group.first; index < end; ++index)
                    visit(index);
                continue;
            }
            for (auto index = group.first; index < end; ++index) {
                const auto caster = read(index);
                if (!(caster.layers & layers))
                    continue;
                if (caster.bounded && outsideSphere(caster.bounds))
                    continue;
                if (relation == Relation::Inside || !caster.bounded ||
                    (frustum.IntersectsAABB(caster.bounds, ignoreNear) &&
                     (!extraPlanes || extraPlaneCount == 0 || intersectsExtraPlanes(caster.bounds))))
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
            std::equal(frame.views.begin(), frame.views.end(), m_views.begin(),
                       [](const auto &shadow, const auto &view) {
                           return shadow.cullingMask == view.layers && shadow.viewProjection == view.projection &&
                                  shadow.cullingSphere == view.cullingSphere &&
                                  shadow.cullingPlaneCount == view.cullingPlaneCount &&
                                  std::equal(shadow.cullingPlanes.begin(),
                                             shadow.cullingPlanes.begin() + shadow.cullingPlaneCount,
                                             view.cullingPlanes.begin()) &&
                                  (shadow.type == lighting::ShadowViewType::DirectionalCascade) == view.ignoreNearPlane;
                       }))
            return false;

        m_views.clear();
        m_views.reserve(frame.views.size());
        for (const auto &shadow : frame.views) {
            Frustum frustum;
            frustum.ExtractFromMatrix(shadow.viewProjection);
            m_views.push_back({frustum, shadow.viewProjection, shadow.cullingSphere, shadow.cullingPlanes,
                               shadow.cullingPlaneCount, shadow.cullingMask,
                               shadow.type == lighting::ShadowViewType::DirectionalCascade});
        }
        return true;
    }

    [[nodiscard]] bool Includes(const DrawCall &draw) const
    {
        if (!draw.castsShadows)
            return false;
        const bool deviceBounds = draw.devicePose.value || !draw.worldBounds.IsValid();
        for (const auto &view : m_views) {
            if (!(view.layers & draw.layerMask))
                continue;
            if (!deviceBounds && OutsideSphere(draw.worldBounds, view.cullingSphere))
                continue;
            if (deviceBounds || (view.frustum.IntersectsAABB(draw.worldBounds, view.ignoreNearPlane) &&
                                 IntersectsPlanes(draw.worldBounds, view.cullingPlanes.data(), view.cullingPlaneCount)))
                return true;
        }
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
            if (!(view.layers & draw.layerMask))
                continue;
            if (!deviceBounds && OutsideSphere(draw.worldBounds, view.cullingSphere))
                continue;
            if (deviceBounds || (view.frustum.IntersectsAABB(draw.worldBounds, view.ignoreNearPlane) &&
                                 IntersectsPlanes(draw.worldBounds, view.cullingPlanes.data(), view.cullingPlaneCount)))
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
            const glm::vec4 *sphere = view.cullingSphere.w > 0.0f ? &view.cullingSphere : nullptr;
            const glm::vec4 *planes = view.cullingPlaneCount > 0 ? view.cullingPlanes.data() : nullptr;
            groups.ForEachVisible(
                view.frustum, view.layers, view.ignoreNearPlane, read, [&](uint32_t draw) { masks[draw] |= bit; },
                sphere, planes, view.cullingPlaneCount);
        }
    }

  private:
    [[nodiscard]] static bool IntersectsPlanes(const AABB &aabb, const glm::vec4 *planes, uint32_t count) noexcept
    {
        for (uint32_t p = 0; p < count; ++p) {
            const glm::vec4 &plane = planes[p];
            const float px = plane.x >= 0.0f ? aabb.max.x : aabb.min.x;
            const float py = plane.y >= 0.0f ? aabb.max.y : aabb.min.y;
            const float pz = plane.z >= 0.0f ? aabb.max.z : aabb.min.z;
            if (px * plane.x + py * plane.y + pz * plane.z + plane.w < 0.0f)
                return false;
        }
        return true;
    }

    [[nodiscard]] static bool OutsideSphere(const AABB &aabb, const glm::vec4 &sphere) noexcept
    {
        if (sphere.w <= 0.0f)
            return false;
        const glm::vec3 center(sphere.x, sphere.y, sphere.z);
        const glm::vec3 clamped = glm::clamp(center, aabb.min, aabb.max);
        const glm::vec3 delta = center - clamped;
        return glm::dot(delta, delta) > sphere.w;
    }

    struct View
    {
        Frustum frustum;
        glm::mat4 projection;
        glm::vec4 cullingSphere;
        std::array<glm::vec4, lighting::MaxShadowCullingPlanes> cullingPlanes{};
        uint32_t cullingPlaneCount = 0;
        uint32_t layers;
        bool ignoreNearPlane;
    };
    std::vector<View> m_views;
};

} // namespace infernux
