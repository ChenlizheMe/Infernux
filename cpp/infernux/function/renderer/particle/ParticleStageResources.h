#pragma once

#include <array>
#include <cstddef>
#include <function/renderer/rhi/RhiDevice.h>

namespace infernux::particle
{

// Borrowed only during program preparation. Slots follow the Slang set indices.
struct ParticleStageResources
{
    const rhi::BufferBinding *buffers = nullptr;
    size_t bufferCount = 0;
    const rhi::TextureBinding *textures = nullptr;
    size_t textureCount = 0;
};

using ParticleStageInputs = std::array<ParticleStageResources, 5>;
using ParticleStageGroups = std::array<rhi::BindGroupHandle, rhi::ComputePipelineDesc::MaxBindingLayouts>;

} // namespace infernux::particle
