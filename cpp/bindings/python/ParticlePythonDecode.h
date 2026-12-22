#pragma once

#include <function/renderer/particle/ParticleGpuProgramTypes.h>
#include <pybind11/pybind11.h>

#include <cstdint>
#include <vector>

namespace infernux::infernux_binding
{

[[nodiscard]] const char *ParticleSortModeName(particle::ParticleSortMode value) noexcept;

[[nodiscard]] particle::GpuParticleEmitterProgram DecodeGpuParticleEmitterProgram(const pybind11::dict &value,
                                                                                  ShaderCodeTarget shaderTarget);

[[nodiscard]] std::vector<particle::GpuParticleEmitterProgram>
DecodeGpuParticleEmitterPrograms(const pybind11::sequence &encodedPrograms, ShaderCodeTarget shaderTarget);

[[nodiscard]] std::vector<particle::GpuParticleGraphProgram>
DecodeGpuParticleGraphBatch(const pybind11::sequence &encodedGraphs, ShaderCodeTarget shaderTarget);

[[nodiscard]] std::vector<particle::GpuParticleParameterUpdate>
DecodeGpuParticleParameterUpdates(const pybind11::sequence &encodedUpdates);

[[nodiscard]] std::vector<particle::GpuParticleBatchFrameItem>
DecodeGpuParticleBatchFrameItems(const pybind11::sequence &encodedItems, uint64_t frameIndex);

} // namespace infernux::infernux_binding
