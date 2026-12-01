#pragma once

#include "EngineGlobals.h"
#include "InxRenderStruct.h"
#include "rhi/RenderViewContext.h"

namespace infernux
{

[[nodiscard]] inline UniformBufferObject BuildViewCameraUniform(const glm::mat4 &view, const glm::mat4 &projection,
                                                                const glm::mat4 &previousViewProjection, float nearClip,
                                                                float farClip)
{
    UniformBufferObject camera{};
    camera.view = view;
    camera.proj = projection;
    camera.viewProj = projection * view;
    camera.previousViewProj = previousViewProjection;
    camera.inverseViewProj = glm::inverse(camera.viewProj);
    camera.projectionParams = {nearClip, farClip, 1.0f / farClip, nearClip / farClip};
    camera.zBufferParams = depth::LinearizationParams(nearClip, farClip);
    return camera;
}

struct RenderViewShaderOptions
{
    float previousTime = 0.0f;
    glm::vec2 jitterNdc{0.0f};
    glm::vec2 jitterNdcDelta{0.0f};
    uint32_t previousRayGeometry = 0;
    uint32_t acceptedSamples = 0;
    uint32_t rayFlags = 0;
    bool dithering = false;
    bool stopNaNs = false;
    bool outputDisplayEncoded = false;
};

[[nodiscard]] inline bool ViewWritesDisplayRgb(const rhi::RenderViewContext &target, bool outputDisplayEncoded) noexcept
{
    return outputDisplayEncoded && !rhi::IsSrgbFormat(target.colorFormat);
}

[[nodiscard]] inline EngineGlobalsUBO BuildRenderViewGlobals(EngineGlobalsUBO globals,
                                                             const UniformBufferObject &camera,
                                                             const rhi::RenderViewContext &target,
                                                             const RenderViewShaderOptions &options)
{
    const glm::vec2 extent(target.width, target.height);
    globals.screenParams = {extent, 1.0f / extent};
    globals.worldSpaceCameraPos = glm::vec4(glm::vec3(glm::inverse(camera.view)[3]), 1.0f);
    globals.projectionParams = camera.projectionParams;
    globals.zBufferParams = camera.zBufferParams;
    globals.frameParams.w = options.previousTime;
    globals.rasterJitterPixels = options.jitterNdc * extent * 0.5f;
    globals.viewOptions = MakeViewOptions(
        options.dithering, options.stopNaNs, target.kind == rhi::RenderViewKind::Scene, options.previousRayGeometry,
        options.acceptedSamples, options.jitterNdcDelta, ViewWritesDisplayRgb(target, options.outputDisplayEncoded));
    globals.viewOptions.x |= options.rayFlags;
    return globals;
}

} // namespace infernux
