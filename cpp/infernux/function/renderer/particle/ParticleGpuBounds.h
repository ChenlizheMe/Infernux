#pragma once

#include "ParticleRuntimeApi.h"

#include "ParticleGpuRuntime.h"

#include <array>
#include <cstdint>
#include <string_view>
#include <vector>

namespace infernux::particle
{

struct GpuParticleBoundsProgram
{
    CompiledParticleShader prepare;
    CompiledParticleShader reset;
    CompiledParticleShader reduce;

    [[nodiscard]] INFERNUX_PARTICLE_RUNTIME_API bool IsValid() const noexcept;
};

struct GpuParticleBoundsProgramStorage
{
    std::array<CompiledParticleShader, 3> shaders;

    [[nodiscard]] INFERNUX_PARTICLE_RUNTIME_API bool Assign(const GpuParticleBoundsProgram &program);
    [[nodiscard]] INFERNUX_PARTICLE_RUNTIME_API bool IsValid() const noexcept;
    [[nodiscard]] INFERNUX_PARTICLE_RUNTIME_API GpuParticleBoundsProgram View() const noexcept;
};

struct GpuParticleBoundsShaderSources
{
    [[nodiscard]] INFERNUX_PARTICLE_RUNTIME_API static std::string_view Prepare() noexcept;
    [[nodiscard]] INFERNUX_PARTICLE_RUNTIME_API static std::string_view Reset() noexcept;
    [[nodiscard]] INFERNUX_PARTICLE_RUNTIME_API static std::string_view Reduce() noexcept;
};

struct GpuParticleBoundsDesc
{
    uint32_t capacity = 0;
    rhi::BufferHandle visibility;
    rhi::BufferHandle sourceIndices;
    rhi::BufferHandle sourceIndirectArguments;
    rhi::BufferHandle simulationControl;
    GpuParticleBoundsProgram program;
    ParticleComputeProgramCache *programCache = nullptr;
};

enum class GpuParticleBoundsMode : uint32_t
{
    Automatic = 0,
    Manual = 1,
};

struct alignas(16) GpuParticleBoundsConstants
{
    std::array<float, 4> manualLower{};
    std::array<float, 4> manualUpper{};
    uint32_t capacity = 0;
    GpuParticleBoundsMode boundsMode = GpuParticleBoundsMode::Automatic;
    GpuParticleOffscreenPolicy offscreenPolicy = GpuParticleOffscreenPolicy::AlwaysSimulate;
    uint32_t forceSimulation = 0;
};

/// Once-per-simulation-frame conservative bounds reduction over exported
/// render instances. View graphs consume the result without mutating it.
class ParticleGpuBounds
{
  public:
    static constexpr uint32_t WorkgroupSize = 256;
    static constexpr uint32_t BoundsBufferBytes = 32;
    static constexpr uint32_t DispatchBufferBytes = 12;

    INFERNUX_PARTICLE_RUNTIME_API ParticleGpuBounds();
    INFERNUX_PARTICLE_RUNTIME_API ~ParticleGpuBounds();

    ParticleGpuBounds(const ParticleGpuBounds &) = delete;
    ParticleGpuBounds &operator=(const ParticleGpuBounds &) = delete;
    ParticleGpuBounds(ParticleGpuBounds &&) = delete;
    ParticleGpuBounds &operator=(ParticleGpuBounds &&) = delete;

    [[nodiscard]] INFERNUX_PARTICLE_RUNTIME_API bool Create(rhi::Device &device, const GpuParticleBoundsDesc &desc);
    INFERNUX_PARTICLE_RUNTIME_API void Destroy() noexcept;

    [[nodiscard]] INFERNUX_PARTICLE_RUNTIME_API bool IsValid() const noexcept;
    [[nodiscard]] uint32_t Capacity() const noexcept
    {
        return m_capacity;
    }
    [[nodiscard]] rhi::BufferHandle VisibilityBuffer() const noexcept
    {
        return m_visibility;
    }
    [[nodiscard]] rhi::BufferHandle SourceIndirectBuffer() const noexcept
    {
        return m_sourceIndirectArguments;
    }
    [[nodiscard]] rhi::BufferHandle SourceIndexBuffer() const noexcept
    {
        return m_sourceIndices;
    }
    [[nodiscard]] rhi::BufferHandle BoundsBuffer() const noexcept
    {
        return m_bounds;
    }
    [[nodiscard]] rhi::BufferHandle DispatchBuffer() const noexcept
    {
        return m_dispatchArguments;
    }

    [[nodiscard]] rhi::BufferHandle SimulationControlBuffer() const noexcept
    {
        return m_simulationControl;
    }

    INFERNUX_PARTICLE_RUNTIME_API void RecordPrepare(const rhi::ComputeCommandEncoder &encoder,
                                                     GpuParticleOffscreenPolicy policy, bool forceSimulation) const;
    INFERNUX_PARTICLE_RUNTIME_API void RecordReset(const rhi::ComputeCommandEncoder &encoder,
                                                   GpuParticleBoundsMode mode, const std::array<float, 3> &manualLower,
                                                   const std::array<float, 3> &manualUpper) const;
    INFERNUX_PARTICLE_RUNTIME_API void RecordReduce(const rhi::ComputeCommandEncoder &encoder) const;

  private:
    void Bind(const rhi::ComputeCommandEncoder &encoder, const ParticleComputePipeline &pipeline,
              const GpuParticleBoundsConstants &constants) const;

    rhi::Device *m_device = nullptr;
    uint32_t m_capacity = 0;
    rhi::BufferHandle m_visibility;
    rhi::BufferHandle m_sourceIndices;
    rhi::BufferHandle m_sourceIndirectArguments;
    rhi::BufferHandle m_simulationControl;
    rhi::BufferHandle m_bounds;
    rhi::BufferHandle m_dispatchArguments;
    std::unique_ptr<ParticleComputePipeline> m_preparePipeline;
    std::unique_ptr<ParticleComputePipeline> m_resetPipeline;
    std::unique_ptr<ParticleComputePipeline> m_reducePipeline;
    // AlwaysSimulate does not consume the visibility feedback word, so its
    // control state can stay resident until a control input changes.
    mutable bool m_controlPrepared = false;
    mutable GpuParticleOffscreenPolicy m_preparedPolicy = GpuParticleOffscreenPolicy::AlwaysSimulate;
    mutable bool m_preparedForceSimulation = false;
};

static_assert(sizeof(GpuParticleBoundsConstants) == 48);

} // namespace infernux::particle
