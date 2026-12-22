#pragma once

#include "InxRenderStruct.h"

#include <function/scene/PrimitiveMeshes.h>

namespace infernux
{

inline DrawCall MakeSceneSkyboxDraw(const std::shared_ptr<InxMaterial> &material)
{
    constexpr uint64_t skyboxObjectId = 0xFFFFFFFFFFFFFF00ULL;
    static const std::string skyboxMeshGuid = std::string(BuiltinMeshGuidPrefix) + "SkyboxCube";
    DrawCall draw;
    draw.meshVertices = &PrimitiveMeshes::GetSkyboxCubeVertices();
    draw.meshIndices = &PrimitiveMeshes::GetSkyboxCubeIndices();
    draw.meshAssetGuid = skyboxMeshGuid;
    draw.indexCount = static_cast<uint32_t>(draw.meshIndices->size());
    draw.worldMatrix = glm::mat4(1.0f);
    draw.material = material;
    draw.objectId = skyboxObjectId;
    draw.identity = RenderProxyHandle::Synthetic(RenderDomain::Skybox, skyboxObjectId).MakeDrawIdentity();
    draw.isStatic = true;
    return draw;
}

} // namespace infernux
