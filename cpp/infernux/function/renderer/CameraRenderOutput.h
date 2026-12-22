#pragma once

#include "rhi/RhiRenderTexture.h"
#include <function/resources/AssetDatabase/AssetDatabase.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/scene/Camera.h>

namespace infernux
{

template <typename LoadTexture>
std::shared_ptr<rhi::RenderTexture> PrepareCameraRenderOutput(Camera &camera, rhi::Device &device,
                                                              const LoadTexture &loadTexture)
{
    if (!camera.GetRenderToTexture())
        return {};
    if (camera.WantsMemoryOutput()) {
        camera.PrepareMemoryOutput(device);
    } else if (!camera.GetTargetTexture()) {
        const auto &guid = camera.GetTargetTextureGuid();
        const auto *assets = AssetRegistry::Instance().GetAssetDatabase();
        if (assets && assets->GetMetaByGuid(guid) && assets->GetImportError(guid).empty())
            camera.SetTargetTexture(loadTexture(guid));
    }
    return camera.GetOutputTexture();
}

inline void ConfigureCameraRenderExtent(Camera &camera, const rhi::RenderTextureGeneration *target, uint32_t width,
                                        uint32_t height)
{
    if (target) {
        width = target->width;
        height = target->height;
    }
    camera.SetScreenDimensions(width, height);
    if (height)
        camera.UpdateAutomaticAspectRatio(static_cast<float>(width) / height);
}

} // namespace infernux
