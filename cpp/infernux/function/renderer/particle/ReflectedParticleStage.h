#pragma once

#include "ParticleStageResources.h"
#include <function/renderer/shader/DeviceShaderProgram.h>

#include <algorithm>
#include <stdexcept>

namespace infernux::particle
{

class ReflectedParticleStage
{
  public:
    ReflectedParticleStage(rhi::Device &device, const ShaderTargetCode &code, const ParticleStageInputs &inputs,
                           const std::vector<rhi::BindingLayoutHandle> &publishedLayouts, uint32_t constantCapacity)
        : m_device(device), m_shader(device, code, {0}, publishedLayouts)
    {
        const auto &name = code.entries.front().name;
        const auto &layouts = m_shader.GetBindingLayouts();
        std::vector<rhi::BindGroupDesc> groups(layouts.size());
        const auto isPublished = [&](size_t set) {
            return set < publishedLayouts.size() && publishedLayouts[set].IsValid();
        };
        uint32_t storageCount = 0;
        for (const auto &resource : m_shader.GetResources()) {
            if (resource.binding.type == rhi::BindingType::StorageBuffer)
                ++storageCount;
            if (isPublished(resource.set))
                continue;
            if (resource.set >= inputs.size() || !AppendBinding(groups[resource.set], inputs[resource.set], resource))
                throw std::runtime_error("Missing reflected particle resource for " + name + ": " + resource.name);
        }
        const auto storageLimit = device.GetCapabilities().limits.maxStorageBuffersPerStage;
        if (storageLimit && storageCount > storageLimit)
            throw std::runtime_error("Particle stage " + name + " requires " + std::to_string(storageCount) +
                                     " storage buffers, device supports " + std::to_string(storageLimit));
        rhi::ComputePipelineDesc pipeline;
        m_shader.Apply(pipeline);
        if (pipeline.pushConstantBytes > constantCapacity)
            throw std::runtime_error("Unexpected reflected particle constants for " + name);
        m_constantBytes = pipeline.pushConstantBytes;
        m_groupCount = pipeline.bindingLayoutCount;

        try {
            for (size_t set = 0; set < groups.size(); ++set) {
                if (isPublished(set))
                    continue;
                groups[set].layout = layouts[set];
                m_groups[set] = device.CreateBindGroup(groups[set]);
                if (!m_groups[set].IsValid())
                    throw std::runtime_error("Reflected particle bindings creation failed for " + name);
            }
            m_pipeline = device.CreateComputePipeline(pipeline);
            if (!m_pipeline.IsValid())
                throw std::runtime_error("Reflected particle pipeline creation failed for " + name);
        } catch (...) {
            Release();
            throw;
        }
    }

    ~ReflectedParticleStage()
    {
        Release();
    }

    ReflectedParticleStage(const ReflectedParticleStage &) = delete;
    ReflectedParticleStage &operator=(const ReflectedParticleStage &) = delete;

    void Bind(const rhi::ComputeCommandEncoder &encoder, const void *constants,
              const ParticleStageGroups &published = {}) const
    {
        encoder.BindPipeline(m_pipeline);
        for (uint32_t set = 0; set < m_groupCount; ++set)
            encoder.BindGroup(m_pipeline, set, m_groups[set].IsValid() ? m_groups[set] : published[set]);
        if (m_constantBytes)
            encoder.PushConstants(m_pipeline, m_constantBytes, constants);
    }

  private:
    static bool AppendBinding(rhi::BindGroupDesc &group, const ParticleStageResources &inputs,
                              const ShaderResourceLayout &resource)
    {
        const auto &binding = resource.binding;
        if (binding.count != 1)
            return false;
        const auto matches = [&](const auto &candidate) {
            return candidate.binding == binding.binding && candidate.type == binding.type;
        };
        if (inputs.bufferCount &&
            (binding.type == rhi::BindingType::UniformBuffer || binding.type == rhi::BindingType::StorageBuffer)) {
            const auto end = inputs.buffers + inputs.bufferCount;
            const auto buffer = std::find_if(inputs.buffers, end, matches);
            if (buffer != end && buffer->buffer.IsValid()) {
                group.buffers.at(group.bufferCount++) = *buffer;
                return true;
            }
        }
        if (inputs.textureCount) {
            const auto end = inputs.textures + inputs.textureCount;
            const auto texture = std::find_if(inputs.textures, end, matches);
            if (texture != end) {
                group.textures.at(group.textureCount++) = *texture;
                return true;
            }
        }
        return false;
    }

    void Release() noexcept
    {
        m_device.Release(m_pipeline);
        for (uint32_t set = 0; set < m_groupCount; ++set)
            m_device.Release(m_groups[set]);
    }

    rhi::Device &m_device;
    DeviceShaderProgram m_shader;
    ParticleStageGroups m_groups{};
    rhi::ComputePipelineHandle m_pipeline;
    uint32_t m_groupCount = 0;
    uint32_t m_constantBytes = 0;
};

} // namespace infernux::particle
