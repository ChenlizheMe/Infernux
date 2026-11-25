#pragma once

#include "ParticleComputePipeline.h"
#include "ParticleStageResources.h"

#include <algorithm>
#include <stdexcept>

namespace infernux::particle
{

class ReflectedParticleStage
{
  public:
    ReflectedParticleStage(ParticleComputeProgramCache &programs, const ShaderTargetCode &code,
                           const ParticleStageInputs &inputs,
                           const std::vector<rhi::BindingLayoutHandle> &publishedLayouts, uint32_t constantCapacity)
    {
        const auto &entry = code.entries.front();
        const auto &name = entry.name;
        if (entry.rootConstants && entry.rootConstants->byteSize > constantCapacity)
            throw std::runtime_error("Unexpected reflected particle constants for " + name);
        m_program = programs.Acquire(code, publishedLayouts);
        const auto &layouts = m_program->shader.GetBindingLayouts();
        std::vector<rhi::BindGroupDesc> groups(layouts.size());
        const auto isPublished = [&](size_t set) {
            return set < publishedLayouts.size() && publishedLayouts[set].IsValid();
        };
        for (const auto &resource : m_program->shader.GetResources()) {
            if (isPublished(resource.set))
                continue;
            if (resource.set >= inputs.size() || !AppendBinding(groups[resource.set], inputs[resource.set], resource))
                throw std::runtime_error("Missing reflected particle resource for " + name + ": " + resource.name);
        }
        auto &device = m_program->device;

        try {
            for (size_t set = 0; set < groups.size(); ++set) {
                if (isPublished(set))
                    continue;
                groups[set].layout = layouts[set];
                m_groups[set] = device.CreateBindGroup(groups[set]);
                if (!m_groups[set].IsValid())
                    throw std::runtime_error("Reflected particle bindings creation failed for " + name);
            }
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
        const auto pipeline = m_program->pipeline;
        encoder.BindPipeline(pipeline);
        const auto groupCount = m_program->shader.GetBindingLayouts().size();
        for (uint32_t set = 0; set < groupCount; ++set)
            encoder.BindGroup(pipeline, set, m_groups[set].IsValid() ? m_groups[set] : published[set]);
        if (m_program->rootConstantBytes)
            encoder.PushConstants(pipeline, m_program->rootConstantBytes, constants);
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
        for (const auto group : m_groups)
            m_program->device.Release(group);
    }

    std::shared_ptr<const ParticleComputeProgram> m_program;
    ParticleStageGroups m_groups{};
};

} // namespace infernux::particle
