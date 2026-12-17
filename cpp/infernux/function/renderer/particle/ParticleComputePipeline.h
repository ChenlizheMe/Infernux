#pragma once

#include "ParticleRuntimeApi.h"
#include "ParticleShaderCode.h"

#include <function/renderer/rhi/RhiCommand.h>
#include <function/renderer/rhi/RhiComputePipelinePublication.h>
#include <function/renderer/rhi/RhiDevice.h>
#include <function/renderer/shader/DeviceShaderProgram.h>

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace infernux::particle
{

inline std::vector<rhi::BufferBinding> ParticleBufferBindings(std::initializer_list<rhi::BufferHandle> buffers)
{
    std::vector<rhi::BufferBinding> result;
    result.reserve(buffers.size());
    for (auto buffer : buffers)
        result.push_back({static_cast<uint32_t>(result.size()), rhi::BindingType::StorageBuffer, buffer});
    return result;
}

/// A device publication of one Slang entry. It owns no frame,
/// emitter or view resources.
struct ParticleComputeProgram
{
    INFERNUX_PARTICLE_RUNTIME_API
    ParticleComputeProgram(rhi::Device &owner, const ShaderTargetCode &code,
                           const std::vector<rhi::BindingLayoutHandle> &publishedLayouts = {}, bool prepare = false);
    INFERNUX_PARTICLE_RUNTIME_API ~ParticleComputeProgram();

    [[nodiscard]] bool TryPublish(bool wait = false);

    rhi::Device &device;
    DeviceShaderProgram shader;
    rhi::ComputePipelineHandle pipeline;
    uint32_t rootConstantBytes = 0;

  private:
    std::optional<rhi::ComputePipelinePublication> m_preparation;
};

/// The particle manager retains programs and shared buffer layouts across
/// Play sessions. Acquisitions run on the device owner thread.
class ParticleComputeProgramCache
{
  public:
    explicit ParticleComputeProgramCache(rhi::Device &device) : m_device(device)
    {
    }

    INFERNUX_PARTICLE_RUNTIME_API ~ParticleComputeProgramCache();

    ParticleComputeProgramCache(const ParticleComputeProgramCache &) = delete;
    ParticleComputeProgramCache &operator=(const ParticleComputeProgramCache &) = delete;

    // Reflected stages can be decoded again from the same archive. Compare
    // executable code and reflection instead of their transient addresses.
    [[nodiscard]] INFERNUX_PARTICLE_RUNTIME_API std::shared_ptr<const ParticleComputeProgram>
    Acquire(const ShaderTargetCode &code, const std::vector<rhi::BindingLayoutHandle> &publishedLayouts);

    [[nodiscard]] INFERNUX_PARTICLE_RUNTIME_API rhi::BindingLayoutHandle AcquireStorageLayout(uint32_t bindingCount);

    [[nodiscard]] INFERNUX_PARTICLE_RUNTIME_API std::shared_ptr<const ParticleComputeProgram>
    Acquire(const CompiledParticleShader &code);

    [[nodiscard]] INFERNUX_PARTICLE_RUNTIME_API bool Prepare(const CompiledParticleShader &code, bool wait);
    [[nodiscard]] bool Prepare(const ShaderTargetCode &code,
                               const std::vector<rhi::BindingLayoutHandle> &publishedLayouts, bool wait);
    INFERNUX_PARTICLE_RUNTIME_API void Prune();

  private:
    const std::shared_ptr<ParticleComputeProgram> &GetProgram(const CompiledParticleShader &code, bool prepare);
    std::shared_ptr<ParticleComputeProgram> GetProgram(const ShaderTargetCode &code,
                                                       const std::vector<rhi::BindingLayoutHandle> &publishedLayouts,
                                                       bool prepare);

    struct ReflectedProgram
    {
        ShaderTargetCode code;
        std::vector<rhi::BindingLayoutHandle> layouts;
        std::shared_ptr<ParticleComputeProgram> program;
        uint64_t lastUse;
    };

    rhi::Device &m_device;
    std::array<rhi::BindingLayoutHandle, rhi::BindingLayoutDesc::MaxEntries + 1> m_storageLayouts{};
    std::unordered_map<CompiledParticleShader, std::shared_ptr<ParticleComputeProgram>> m_programs;
    std::unordered_multimap<size_t, ReflectedProgram> m_reflected;
    uint64_t m_sequence = 0;
};

inline constexpr uint32_t ParticleSpawnBindingCount = 6;
inline constexpr uint32_t ParticleCollisionSceneBindingCount = 7;
inline constexpr uint32_t ParticleContactBindingCount = 9;
inline constexpr uint32_t ParticleContinuationBindingCount = 10;

inline std::vector<rhi::BindingLayoutHandle> ParticleSimulationLayouts(rhi::BindingLayoutHandle spawn,
                                                                       rhi::BindingLayoutHandle continuation,
                                                                       rhi::BindingLayoutHandle collisionScene,
                                                                       rhi::BindingLayoutHandle contacts)
{
    return {{}, {}, {}, spawn, {}, continuation, collisionScene, contacts};
}

/// Bindings for one workspace, using the ports retained by the prepared entry.
class ParticleComputePipeline
{
  public:
    ParticleComputePipeline(rhi::Device &device, const CompiledParticleShader &code,
                            ParticleComputeProgramCache *cache = nullptr)
        : m_program(cache ? cache->Acquire(code) : std::make_shared<const ParticleComputeProgram>(device, *code))
    {
    }
    ParticleComputePipeline(const ParticleComputePipeline &) = delete;
    ParticleComputePipeline &operator=(const ParticleComputePipeline &) = delete;

    ~ParticleComputePipeline()
    {
        for (auto group : m_groups)
            m_program->device.Release(group);
    }

    [[nodiscard]] rhi::BindGroupHandle CreateBindings(const std::vector<rhi::BufferBinding> &buffers) const
    {
        rhi::BindGroupDesc description;
        description.layout = m_program->shader.GetBindingLayouts().at(0);
        for (const auto &resource : m_program->shader.GetResources()) {
            const auto binding = resource.binding.binding;
            const auto buffer = std::find_if(buffers.begin(), buffers.end(),
                                             [binding](const auto &value) { return value.binding == binding; });
            if (buffer == buffers.end())
                throw std::runtime_error("Particle compute input is missing: " + resource.name);
            description.buffers[description.bufferCount++] = *buffer;
        }
        const auto group = m_program->device.CreateBindGroup(description);
        if (!group.IsValid())
            throw std::runtime_error("Particle compute bindings creation failed");
        return group;
    }

    void AddBindings(const std::vector<rhi::BufferBinding> &buffers)
    {
        m_groups.push_back(CreateBindings(buffers));
    }

    template <typename Constants>
    void Bind(const rhi::ComputeCommandEncoder &encoder, const Constants &constants, uint32_t variant = 0) const
    {
        BindGroup(encoder, m_groups[variant], constants);
    }

    template <typename Constants>
    void BindGroup(const rhi::ComputeCommandEncoder &encoder, rhi::BindGroupHandle group,
                   const Constants &constants) const
    {
        encoder.BindPipeline(m_program->pipeline);
        encoder.BindGroup(m_program->pipeline, 0, group);
        // A compiled entry with no per-dispatch inputs has no root range.
        if (m_program->rootConstantBytes != 0)
            encoder.PushConstants(m_program->pipeline, m_program->rootConstantBytes, &constants);
    }

  private:
    std::shared_ptr<const ParticleComputeProgram> m_program;
    std::vector<rhi::BindGroupHandle> m_groups;
};

} // namespace infernux::particle
