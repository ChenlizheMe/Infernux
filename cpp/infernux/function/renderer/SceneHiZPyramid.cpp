#include "SceneHiZPyramid.h"

#include "rhi/GpuRetirementQueue.h"
#include "rhi/RhiComputePipelinePublication.h"
#include "shader/DeviceShaderProgram.h"

#include <algorithm>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <utility>

namespace infernux
{

namespace
{
struct alignas(16) HiZPushConstants
{
    std::array<float, 16> viewProjection{};
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t levelCount = 0;
    uint32_t mode = 0;
};
static_assert(sizeof(HiZPushConstants) == 80);
} // namespace

struct SceneHiZProgram
{
    SceneHiZProgram(rhi::Device &owner, const ShaderTargetCode &code) : device(owner), shader(owner, code, {0})
    {
        for (const auto &resource : shader.GetResources()) {
            if (resource.name == "source_depth")
                sourceBinding = resource.binding.binding;
            else if (resource.name == "hiz_buffer")
                bufferBinding = resource.binding.binding;
        }
        rhi::ComputePipelineDesc description;
        shader.Apply(description);
        publication.emplace(device, description);
    }

    rhi::Device &device;
    DeviceShaderProgram shader;
    std::optional<rhi::ComputePipelinePublication> publication;
    uint32_t sourceBinding = 0;
    uint32_t bufferBinding = 1;
};

SceneHiZPyramid::~SceneHiZPyramid()
{
    Destroy();
}

uint32_t SceneHiZPyramid::ComputeLevelCount(uint32_t width, uint32_t height) noexcept
{
    if (width == 0 || height == 0)
        return 0;
    uint32_t levels = 0;
    uint32_t w = width;
    uint32_t h = height;
    while (levels < MaxLevels) {
        w = std::max(1u, (w + 1u) >> 1u);
        h = std::max(1u, (h + 1u) >> 1u);
        ++levels;
        if (w == 1u && h == 1u)
            break;
    }
    return levels;
}

uint64_t SceneHiZPyramid::ComputeBufferByteSize(uint32_t width, uint32_t height) noexcept
{
    const uint32_t levels = ComputeLevelCount(width, height);
    if (levels == 0)
        return HeaderWords * sizeof(uint32_t);
    uint64_t words = HeaderWords;
    uint32_t w = width;
    uint32_t h = height;
    for (uint32_t m = 0; m < levels; ++m) {
        w = std::max(1u, (w + 1u) >> 1u);
        h = std::max(1u, (h + 1u) >> 1u);
        words += uint64_t(w) * h;
    }
    return words * sizeof(uint32_t);
}

std::shared_ptr<SceneHiZProgram> SceneHiZPyramid::CreateProgram(rhi::Device &device, const ShaderTargetCode &code)
{
    return std::make_shared<SceneHiZProgram>(device, code);
}

bool SceneHiZPyramid::TryPublishProgram(SceneHiZProgram &program)
{
    return program.publication->TryPublish();
}

std::shared_ptr<const SceneHiZProgram> SceneHiZPyramidCache::TryAcquire(rhi::Device &device, ShaderTargetCode (*load)())
{
    if (!m_program)
        m_program = SceneHiZPyramid::CreateProgram(device, load());
    if (!SceneHiZPyramid::TryPublishProgram(*m_program))
        return {};
    return m_program;
}

void SceneHiZPyramid::Initialize(std::shared_ptr<const SceneHiZProgram> program)
{
    if (m_device) {
        for (const auto &binding : m_bindings)
            m_device->Release(binding.group);
    }
    m_bindings.clear();
    m_program = std::move(program);
    m_device = m_program ? &m_program->device : nullptr;
}

void SceneHiZPyramid::Destroy() noexcept
{
    if (m_device) {
        for (const auto &binding : m_bindings)
            m_device->Release(binding.group);
    }
    m_bindings.clear();
    if (m_bufferDevice && m_buffer.IsValid())
        m_bufferDevice->Release(m_buffer);
    m_buffer = {};
    m_bufferByteSize = 0;
    m_width = 0;
    m_height = 0;
    m_levelCount = 0;
    m_program.reset();
    m_device = nullptr;
    m_bufferDevice = nullptr;
}

bool SceneHiZPyramid::IsValid() const noexcept
{
    return static_cast<bool>(m_program);
}

bool SceneHiZPyramid::EnsureBuffer(rhi::Device &device, GpuRetirementQueue &retirement, uint32_t width, uint32_t height)
{
    const uint32_t levels = ComputeLevelCount(width, height);
    const uint64_t bytes = ComputeBufferByteSize(width, height);
    if (levels == 0 || !device.GetCapabilities().IsStorageBufferRangeValid(0, bytes))
        return false;
    if (m_buffer.IsValid() && m_bufferDevice == &device && m_width == width && m_height == height &&
        m_bufferByteSize == bytes)
        return true;

    RetireBindings(retirement);
    if (m_buffer.IsValid() && m_bufferDevice) {
        const auto oldBuffer = m_buffer;
        auto *oldDevice = m_bufferDevice;
        retirement.Retire([oldDevice, oldBuffer] { oldDevice->Release(oldBuffer); });
    }
    m_buffer = {};
    m_bufferByteSize = 0;
    m_width = 0;
    m_height = 0;
    m_levelCount = 0;

    rhi::BufferDesc desc;
    desc.byteSize = bytes;
    desc.usage = rhi::BufferUsageFlags::Storage;
    desc.memory = rhi::BufferMemory::DeviceLocal;
    desc.queueAccess = rhi::QueueAccessFlags::Graphics | rhi::QueueAccessFlags::Compute;
    const auto allocated = device.CreateBuffer(desc);
    if (!allocated.IsValid())
        return false;

    m_bufferDevice = &device;
    m_buffer = allocated;
    m_bufferByteSize = bytes;
    m_width = width;
    m_height = height;
    m_levelCount = levels;
    return true;
}

void SceneHiZPyramid::RecordBase(const rhi::ComputeCommandEncoder &encoder, rhi::TextureViewHandle sourceDepth,
                                 uint32_t width, uint32_t height, const std::array<float, 16> &viewProjection)
{
    if (!IsValid() || !m_buffer.IsValid() || !sourceDepth.IsValid() || width == 0 || height == 0)
        return;
    const uint32_t levels = ComputeLevelCount(width, height);
    const uint32_t mip0W = std::max(1u, (width + 1u) >> 1u);
    const uint32_t mip0H = std::max(1u, (height + 1u) >> 1u);
    const auto group = ResolveBindGroup(sourceDepth);
    const auto pipeline = m_program->publication->Handle();
    HiZPushConstants constants;
    constants.viewProjection = viewProjection;
    constants.width = width;
    constants.height = height;
    constants.levelCount = levels;
    constants.mode = 0u;
    encoder.BindPipeline(pipeline);
    encoder.BindGroup(pipeline, 0, group);
    encoder.PushConstants(pipeline, sizeof(constants), &constants);
    encoder.Dispatch((mip0W + 15u) / 16u, (mip0H + 15u) / 16u, 1u);
}

void SceneHiZPyramid::RecordTail(const rhi::ComputeCommandEncoder &encoder, rhi::TextureViewHandle sourceDepth,
                                 uint32_t width, uint32_t height, const std::array<float, 16> &viewProjection)
{
    const uint32_t levels = ComputeLevelCount(width, height);
    if (!IsValid() || !m_buffer.IsValid() || !sourceDepth.IsValid() || levels <= 5u)
        return;
    const auto group = ResolveBindGroup(sourceDepth);
    const auto pipeline = m_program->publication->Handle();
    HiZPushConstants constants;
    constants.viewProjection = viewProjection;
    constants.width = width;
    constants.height = height;
    constants.levelCount = levels;
    constants.mode = 1u;
    encoder.BindPipeline(pipeline);
    encoder.BindGroup(pipeline, 0, group);
    encoder.PushConstants(pipeline, sizeof(constants), &constants);
    encoder.Dispatch(1u, 1u, 1u);
}

void SceneHiZPyramid::RetireBindings(GpuRetirementQueue &queue)
{
    if (m_bindings.empty() || !m_device)
        return;
    queue.Retire([device = m_device, bindings = std::exchange(m_bindings, {})] {
        for (const auto &binding : bindings)
            device->Release(binding.group);
    });
}

rhi::BindGroupHandle SceneHiZPyramid::ResolveBindGroup(rhi::TextureViewHandle sourceDepth)
{
    const auto existing = std::find_if(m_bindings.begin(), m_bindings.end(), [&](const auto &entry) {
        return entry.sourceDepth == sourceDepth && entry.buffer == m_buffer;
    });
    if (existing != m_bindings.end())
        return existing->group;

    rhi::BindGroupDesc group;
    group.layout = m_program->shader.GetBindingLayouts()[0];
    group.textures[0] = {m_program->sourceBinding, rhi::BindingType::SampledTexture, sourceDepth, {}, true};
    group.textureCount = 1;
    group.buffers[0] = {m_program->bufferBinding, rhi::BindingType::StorageBuffer, m_buffer, 0, m_bufferByteSize};
    group.bufferCount = 1;
    const auto binding = m_device->CreateBindGroup(group);
    if (!binding.IsValid())
        throw std::runtime_error("Scene Hi-Z pyramid binding creation failed");
    m_bindings.push_back({sourceDepth, m_buffer, binding});
    return binding;
}

} // namespace infernux
