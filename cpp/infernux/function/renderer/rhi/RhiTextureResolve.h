#pragma once

#include "RhiTexture.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace infernux
{
struct MaterialTextureSampler;
}

namespace infernux::rhi
{

enum class MaterialTextureStatus : uint8_t
{
    Ready,
    Pending,
    Failed,
};

struct MaterialTextureResolution
{
    MaterialTextureStatus status = MaterialTextureStatus::Failed;
    std::shared_ptr<TextureGpuViewSlot> gpuSlot;
    std::shared_ptr<const TextureGpuView> gpuView;
    uint64_t contentGeneration = 0;
};

using MaterialTextureResolver = std::function<MaterialTextureResolution(
    const std::string &textureGuid, const std::string &bindingName, const MaterialTextureSampler *sampler)>;

} // namespace infernux::rhi
