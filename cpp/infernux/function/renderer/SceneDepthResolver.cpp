#include "SceneDepthResolver.h"

#include "rhi/GpuRetirementQueue.h"
#include "rhi/RhiComputePipelinePublication.h"
#include "shader/DeviceShaderProgram.h"
#include "shader/ShaderValueCopy.h"

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>
#include <utility>

namespace infernux
{

// One immutable program per device. Views own their binding publications.
struct SceneDepthResolveProgram
{
    SceneDepthResolveProgram(rhi::Device &owner, const ShaderTargetCode &code) : device(owner), shader(owner, code, {0})
    {
        for (const auto &resource : shader.GetResources()) {
            if (resource.name == "parameters") {
                constantsBinding = resource.binding.binding;
                constantBytes = resource.value.byteSize;
                constantsCopy = std::make_unique<ShaderValueCopy>(resource.value);
            } else if (resource.name == "source_depth")
                sourceBinding = resource.binding.binding;
            else if (resource.name == "resolved_depth")
                destinationBinding = resource.binding.binding;
        }
        rhi::ComputePipelineDesc description;
        shader.Apply(description);
        publication.emplace(device, description);
    }
    rhi::Device &device;
    DeviceShaderProgram shader;
    std::optional<rhi::ComputePipelinePublication> publication;
    uint32_t sourceBinding = 0;
    uint32_t destinationBinding = 0;
    uint32_t constantsBinding = 0;
    uint64_t constantBytes = 0;
    std::unique_ptr<ShaderValueCopy> constantsCopy;
};

SceneDepthResolver::~SceneDepthResolver()
{
    Destroy();
}

std::shared_ptr<SceneDepthResolveProgram> SceneDepthResolver::CreateProgram(rhi::Device &device,
                                                                                  const ShaderTargetCode &code)
{
    return std::make_shared<SceneDepthResolveProgram>(device, code);
}

bool SceneDepthResolver::TryPublishProgram(SceneDepthResolveProgram &program)
{
    return program.publication->TryPublish();
}

std::shared_ptr<const SceneDepthResolveProgram> SceneDepthResolveCache::TryAcquire(rhi::Device &device,
                                                                                 ShaderTargetCode (*load)())
{
    if (!m_program)
        m_program = SceneDepthResolver::CreateProgram(device, load());
    if (!SceneDepthResolver::TryPublishProgram(*m_program))
        return {};
    return m_program;
}

void SceneDepthResolver::Initialize(std::shared_ptr<const SceneDepthResolveProgram> program)
{
    Destroy();
    m_program = std::move(program);
    m_device = &m_program->device;
}

void SceneDepthResolver::Destroy() noexcept
{
    if (m_device) {
        for (const auto &binding : m_bindings) {
            m_device->Release(binding.group);
            m_device->Release(binding.constants);
        }
    }
    m_bindings.clear();
    m_program.reset();
    m_device = nullptr;
}

bool SceneDepthResolver::IsValid() const noexcept
{
    return static_cast<bool>(m_program);
}

void SceneDepthResolver::Record(const rhi::ComputeCommandEncoder &encoder, rhi::TextureViewHandle sourceDepth,
                                rhi::TextureViewHandle resolvedDepth, uint32_t width, uint32_t height,
                                uint32_t sampleCount)
{
    const auto group = ResolveBindGroup(sourceDepth, resolvedDepth, width, height, sampleCount);
    const auto pipeline = m_program->publication->Handle();
    encoder.BindPipeline(pipeline);
    encoder.BindGroup(pipeline, 0, group);
    encoder.Dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1);
}

void SceneDepthResolver::RetireBindings(GpuRetirementQueue &queue)
{
    if (m_bindings.empty())
        return;
    queue.Retire([device = m_device, bindings = std::exchange(m_bindings, {})] {
        for (const auto &binding : bindings) {
            device->Release(binding.group);
            device->Release(binding.constants);
        }
    });
}

rhi::BindGroupHandle SceneDepthResolver::ResolveBindGroup(rhi::TextureViewHandle sourceDepth,
                                                          rhi::TextureViewHandle resolvedDepth, uint32_t width,
                                                          uint32_t height, uint32_t sampleCount)
{
    const auto existing = std::find_if(m_bindings.begin(), m_bindings.end(), [&](const auto &entry) {
        return entry.sourceDepth == sourceDepth && entry.resolvedDepth == resolvedDepth && entry.width == width &&
               entry.height == height && entry.sampleCount == sampleCount;
    });
    if (existing != m_bindings.end())
        return existing->group;

    const std::array<uint32_t, 4> values{width, height, sampleCount, 0};
    std::vector<char> bytes(m_program->constantBytes);
    m_program->constantsCopy->Write(bytes.data(), values.data());
    rhi::BufferDesc constants;
    constants.byteSize = bytes.size();
    constants.usage = rhi::BufferUsageFlags::Uniform;
    constants.memory = rhi::BufferMemory::Upload;
    constants.initialData = bytes.data();
    constants.initialDataBytes = bytes.size();
    const auto buffer = m_device->CreateBuffer(constants);
    if (!buffer.IsValid())
        throw std::runtime_error("Scene-depth resolve constants allocation failed");

    rhi::BindGroupDesc group;
    group.layout = m_program->shader.GetBindingLayouts()[0];
    group.textures[0] = {m_program->sourceBinding, rhi::BindingType::SampledTexture, sourceDepth, {}, true};
    group.textures[1] = {m_program->destinationBinding, rhi::BindingType::StorageTexture, resolvedDepth};
    group.textureCount = 2;
    group.buffers[0] = {m_program->constantsBinding, rhi::BindingType::UniformBuffer, buffer, 0, bytes.size()};
    group.bufferCount = 1;
    const auto binding = m_device->CreateBindGroup(group);
    if (!binding.IsValid()) {
        m_device->Release(buffer);
        throw std::runtime_error("Scene-depth resolve binding creation failed");
    }
    m_bindings.push_back({sourceDepth, resolvedDepth, width, height, sampleCount, binding, buffer});
    return binding;
}

} // namespace infernux
