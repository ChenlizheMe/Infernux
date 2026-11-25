#pragma once

#include "ShaderTargetArchive.h"
#include <function/renderer/rhi/RhiTypes.h>

extern "C" const void *InfernuxSceneShaderArchive(unsigned program, size_t *size);

namespace infernux
{

enum class BuiltinSceneProgram : unsigned
{
    DepthResolve,
    ForwardPlusGrid,
    MeshVisibility,
    TextureRegionColor,
    TextureRegionColorMS,
    TextureRegionDepth,
    TextureRegionDepthMS,
    RayTexturePageNormalize,
    RayDeformation,
    Count
};

inline ShaderTargetCode LoadBuiltinSceneProgram(BuiltinSceneProgram program)
{
    size_t size;
    const auto *bytes = static_cast<const char *>(InfernuxSceneShaderArchive(static_cast<unsigned>(program), &size));
    return DecodeShaderTarget({bytes, size});
}

inline ShaderTargetCode LoadBuiltinTextureRegionProgram(rhi::PixelFormat format, rhi::SampleCount samples)
{
    const bool multisample = samples != rhi::SampleCount::One;
    const auto program = rhi::IsDepthFormat(format)
                             ? (multisample ? BuiltinSceneProgram::TextureRegionDepthMS
                                            : BuiltinSceneProgram::TextureRegionDepth)
                             : (multisample ? BuiltinSceneProgram::TextureRegionColorMS
                                            : BuiltinSceneProgram::TextureRegionColor);
    return LoadBuiltinSceneProgram(program);
}

} // namespace infernux
