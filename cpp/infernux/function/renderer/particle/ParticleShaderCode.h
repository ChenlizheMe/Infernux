#pragma once

#include <function/renderer/shader/ShaderProgramCode.h>
#include <memory>

namespace infernux::particle
{

class ParticleComputeProgramCache;

using CompiledParticleShader = std::shared_ptr<const ShaderTargetCode>;

inline bool IsCompiledParticleShaderValid(const CompiledParticleShader &shader) noexcept
{
    return shader && shader->entries.size() == 1 && shader->entries.front().stage == rhi::ShaderStage::Compute &&
           !shader->entries.front().code.empty();
}

} // namespace infernux::particle
