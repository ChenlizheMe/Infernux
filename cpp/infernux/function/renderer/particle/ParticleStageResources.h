#pragma once

#include <function/renderer/rhi/RhiDevice.h>
#include <array>
#include <cstddef>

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

using ParticleStageInputs = std::array<ParticleStageResources, 4>;
using ParticleStageGroups = std::array<rhi::BindGroupHandle, rhi::ComputePipelineDesc::MaxBindingLayouts>;

} // namespace infernux::particle
