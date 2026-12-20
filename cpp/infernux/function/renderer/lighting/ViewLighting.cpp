#include "ViewLighting.h"

#include <cmath>
#include <cstring>
#include <function/renderer/RenderWorld.h>
#include <limits>

namespace infernux::lighting
{
namespace
{
ShadowDepthRange VisibleShadowDepthRange(const RenderViewData &camera,
                                         std::initializer_list<ViewLighting::ReceiverList> receivers)
{
    ShadowDepthRange result{};
    if (!camera.valid)
        return result;

    // Cascade selection in the shader uses view-space z, including any
    // affine view override. A normalized world forward changes those units.
    const auto &view = camera.view;
    const glm::vec3 depthAxis(view[0][2], view[1][2], view[2][2]);
    const auto absoluteDepthAxis = glm::abs(depthAxis);
    float nearest = std::numeric_limits<float>::max();
    float farthest = 0.0f;
    for (const auto &list : receivers) {
        const auto &draws = list.get();
        // Dynamic device-posed receivers typically sit at the tail of the scene
        // draw list; checking in reverse exits immediately on GPU physics worlds.
        for (auto it = draws.rbegin(); it != draws.rend(); ++it) {
            if (it->frustumVisible && it->receivesShadows && it->devicePose.value)
                return {};
        }
        for (const DrawCall &drawCall : draws) {
            if (!drawCall.frustumVisible || !drawCall.receivesShadows)
                continue;
            if (!drawCall.worldBounds.IsValid())
                continue;
            const glm::vec3 center = (drawCall.worldBounds.min + drawCall.worldBounds.max) * 0.5f;
            const glm::vec3 extent = (drawCall.worldBounds.max - drawCall.worldBounds.min) * 0.5f;
            const float centerDepth = glm::dot(center, depthAxis) + view[3][2];
            const float depthRadius = glm::dot(absoluteDepthAxis, extent);
            const float objectFar = centerDepth + depthRadius;
            if (objectFar <= 0.0f)
                continue;

            // Clamp a receiver that crosses the camera to keep the logarithmic
            // distribution from collapsing onto the near clip plane.
            const float boundedRadius = std::min(depthRadius, std::max(centerDepth * 0.5f, 0.0f));
            nearest = std::min(nearest, std::max(centerDepth - boundedRadius, 0.001f));
            farthest = std::max(farthest, objectFar);
        }
    }
    if (farthest <= 0.0f || nearest == std::numeric_limits<float>::max())
        return result;

    // Quantize bounds to logarithmic steps so minor camera or receiver motion
    // does not rescale cascade projections on every frame.
    const float span = std::max(farthest - nearest, 0.001f);
    const float quantizedNear = std::max(0.001f, std::exp2(std::floor(std::log2(nearest) * 4.0f) * 0.25f));
    const float paddedFar = std::max(farthest + span * 0.05f, quantizedNear + 0.001f);
    result.nearDepth = quantizedNear;
    result.farDepth = std::exp2(std::ceil(std::log2(paddedFar) * 8.0f) * 0.125f);
    return result;
}
} // namespace

bool ViewLighting::Prepare(const std::shared_ptr<const RenderLightingSource> &source, const RenderViewData &camera,
                           uint32_t shadowResolution, std::initializer_list<ReceiverList> receivers,
                           uint64_t receiverSignature)
{
    const bool reuseVisibleDepth = receiverSignature != 0 && receiverSignature == m_receiverSignature &&
                                   m_valid == camera.valid && m_shadowResolution == shadowResolution &&
                                   std::memcmp(&m_view, &camera.view, sizeof(glm::mat4)) == 0;
    const auto depth = reuseVisibleDepth  ? m_visibleDepth
                       : shadowResolution ? VisibleShadowDepthRange(camera, receivers)
                                          : ShadowDepthRange{};
    m_receiverSignature = receiverSignature;
    if (m_source == source && m_view == camera.view && m_projection == camera.projection &&
        m_position == camera.position && m_valid == camera.valid && m_shadowResolution == shadowResolution &&
        m_visibleDepth.nearDepth == depth.nearDepth && m_visibleDepth.farDepth == depth.farDepth)
        return false;

    m_lights.CollectLights(*source, camera.position);
    m_lights.ComputeShadowVP(*source, camera, static_cast<float>(shadowResolution), depth);
    m_lights.BuildShaderLightingUBO();
    m_source = source;
    m_view = camera.view;
    m_projection = camera.projection;
    m_position = camera.position;
    m_valid = camera.valid;
    m_shadowResolution = shadowResolution;
    m_visibleDepth = depth;
    ++m_revision;
    return true;
}

} // namespace infernux::lighting
