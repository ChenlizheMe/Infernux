#pragma once

#include "InxRenderStruct.h"
#include "RenderInstanceHistory.h"
#include "RenderPoseBuffer.h"

#include <glm/mat4x4.hpp>
#include <vector>

namespace infernux
{

/// Pack one draw's auxiliary instance metadata (previous world matrix, picking
/// identity, shadow/history flags, layer mask, surface ID, and device-pose slots)
/// identically across Vulkan and RHI scene renderers.
[[nodiscard]] inline GPUInstanceAuxData BuildSceneInstanceAuxData(const DrawCall &draw,
                                                                  const RenderInstanceHistory::Pose *previous) noexcept
{
    const uint64_t pickingId = draw.pickingObjectId != 0 ? draw.pickingObjectId : draw.objectId;
    GPUInstanceAuxData auxiliary{previous ? previous->model : draw.worldMatrix, PackGPUObjectId(pickingId),
                                 (previous ? kGPUInstanceAuxFlagValidHistory : 0u) |
                                     (draw.receivesShadows ? 0u : kGPUInstanceAuxFlagNoReceiveShadows),
                                 draw.layerMask};
    auxiliary.poseIndices.w = draw.surfaceId;
    ApplyDevicePose(auxiliary, draw.devicePose, previous ? &previous->devicePose : nullptr);
    return auxiliary;
}

/// Pack one draw's skinning instance metadata, appending current and (when
/// motion history is active and distinct) previous bone palettes via `appendPalette`.
template <typename AppendPalette>
[[nodiscard]] inline GPUSkinInstanceData BuildSceneSkinInstanceData(const DrawCall &draw,
                                                                    const RenderInstanceHistory::Pose *previous,
                                                                    AppendPalette &&appendPalette)
{
    GPUSkinInstanceData skin{};
    const auto *palette = draw.skinBoneMatrices.get();
    if (!palette || palette->empty())
        return skin;
    skin.boneOffset = appendPalette(*palette);
    skin.previousBoneOffset = previous && previous->skin && previous->skin.get() != palette
                                  ? appendPalette(*previous->skin)
                                  : skin.boneOffset;
    skin.boneCount = static_cast<uint32_t>(palette->size());
    skin.flags = kGPUSkinFlagEnabled;
    return skin;
}

} // namespace infernux
