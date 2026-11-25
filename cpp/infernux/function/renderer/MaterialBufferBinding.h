#pragma once

#include "RendererParameterBlock.h"
#include "rhi/RhiComputeBuffer.h"
#include "shader/ShaderProgramCode.h"

#include <function/resources/InxMaterial/InxMaterial.h>
#include <stdexcept>

namespace infernux
{

[[nodiscard]] inline std::shared_ptr<rhi::ComputeBuffer> ResolveMaterialBuffer(
    const InxMaterial &material, const RendererParameterBlock *parameters, const std::string &name)
{
    if (parameters) {
        const auto found = parameters->buffers.find(name);
        if (found != parameters->buffers.end())
            return found->second;
    }
    return material.GetBuffer(name);
}

inline void ValidateMaterialBufferBinding(const ShaderResourceLayout &resource, const rhi::ComputeBuffer &buffer)
{
    if (resource.binding.count != 1 || !resource.binding.readOnlyStorage)
        throw std::invalid_argument("Material buffer '" + resource.name + "' requires one read-only storage binding");
    const auto &layout = buffer.GetDesc();
    const auto scalar = resource.value.scalar;
    const bool mismatch = (scalar == ShaderScalarKind::Float32 && layout.scalarType != rhi::ComputeScalarType::Float32) ||
                          (scalar == ShaderScalarKind::Int32 && layout.scalarType != rhi::ComputeScalarType::Int32) ||
                          (scalar == ShaderScalarKind::UInt32 && layout.scalarType != rhi::ComputeScalarType::UInt32);
    if (mismatch || (resource.elementStride && resource.elementStride != layout.GetElementStride()))
        throw std::invalid_argument("Material buffer '" + resource.name + "' does not match its shader element type");
}

inline void ValidateMaterialBufferBinding(const InxMaterial &material, const std::string &name,
                                          const rhi::ComputeBuffer &buffer)
{
    const auto &artifact = material.GetSelectedShaderArtifact();
    const auto *forward = artifact ? artifact->FindVariant(ShaderCompileTarget::Forward) : nullptr;
    if (!forward)
        return; // The material can receive bindings before its program is prepared.
    bool declared = false;
    for (const auto &pass : forward->outputs)
        for (const auto &resource : pass.module->resources)
            if (resource.set == 0 && resource.name == name && resource.binding.type == rhi::BindingType::StorageBuffer) {
                ValidateMaterialBufferBinding(resource, buffer);
                declared = true;
            }
    if (!declared)
        throw std::invalid_argument("Material shader has no storage buffer named '" + name + "'");
}

} // namespace infernux
