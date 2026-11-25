#pragma once

#include "ParticleRuntimeApi.h"
#include "ParticleShaderCode.h"

#include <function/renderer/rhi/RhiCommand.h>
#include <function/renderer/rhi/RhiDevice.h>
#include <function/renderer/shader/DeviceShaderProgram.h>

#include <algorithm>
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
    ParticleComputeProgram(rhi::Device &owner, const ShaderTargetCode &code,
                           const std::vector<rhi::BindingLayoutHandle> &publishedLayouts = {})
        : device(owner), shader(owner, code, {0}, publishedLayouts)
    {
        const auto &name = code.entries.front().name;
        const auto storageLimit = device.GetCapabilities().limits.maxStorageBuffersPerStage;
        const auto &resources = shader.GetResources();
        const auto storageCount = std::count_if(resources.begin(), resources.end(), [](const auto &resource) {
            return resource.binding.type == rhi::BindingType::StorageBuffer;
        });
        if (storageLimit && storageCount > storageLimit)
            throw std::runtime_error("Particle stage " + name + " requires " + std::to_string(storageCount) +
                                     " storage buffers, device supports " + std::to_string(storageLimit));
        rhi::ComputePipelineDesc description;
        shader.Apply(description);
        rootConstantBytes = description.pushConstantBytes;
        pipeline = device.CreateComputePipeline(description);
        if (!pipeline.IsValid())
            throw std::runtime_error("Particle compute pipeline creation failed for " + name);
    }

    ~ParticleComputeProgram()
    {
        device.Release(pipeline);
    }

    rhi::Device &device;
    DeviceShaderProgram shader;
    rhi::ComputePipelineHandle pipeline;
    uint32_t rootConstantBytes = 0;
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

    [[nodiscard]] std::shared_ptr<const ParticleComputeProgram> Acquire(const CompiledParticleShader &code)
    {
        const auto existing = m_programs.find(code);
        if (existing != m_programs.end())
            return existing->second;
        auto program = std::make_shared<const ParticleComputeProgram>(m_device, *code);
        m_programs.emplace(code, program);
        return program;
    }

  private:
    struct ReflectedProgram
    {
        ShaderTargetCode code;
        std::vector<rhi::BindingLayoutHandle> layouts;
        std::shared_ptr<const ParticleComputeProgram> program;
        uint64_t lastUse;
    };

    rhi::Device &m_device;
    std::array<rhi::BindingLayoutHandle, rhi::BindingLayoutDesc::MaxEntries + 1> m_storageLayouts{};
    std::unordered_map<CompiledParticleShader, std::shared_ptr<const ParticleComputeProgram>> m_programs;
    std::unordered_multimap<size_t, ReflectedProgram> m_reflected;
    uint64_t m_sequence = 0;
};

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
