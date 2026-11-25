#pragma once

#include "Frustum.h"
#include "InxRenderStruct.h"
#include "lighting/ShadowFrame.h"

#include <vector>

namespace infernux
{

class SceneShadowMeshDemand
{
  public:
    explicit SceneShadowMeshDemand(const lighting::ShadowFrame &frame)
    {
        m_views.reserve(frame.views.size());
        for (const auto &shadow : frame.views) {
            Frustum frustum;
            frustum.ExtractFromMatrix(shadow.viewProjection);
            m_views.push_back({frustum, shadow.cullingMask, shadow.type == lighting::ShadowViewType::DirectionalCascade});
        }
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

  private:
    struct View
    {
        Frustum frustum;
        uint32_t layers;
        bool ignoreNearPlane;
    };
    std::vector<View> m_views;
};

} // namespace infernux
