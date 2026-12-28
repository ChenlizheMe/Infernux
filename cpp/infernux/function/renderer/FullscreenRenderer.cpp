#include "FullscreenRenderer.h"

#include "rhi/RhiBindingComparison.h"
#include "rhi/RhiDevice.h"
#include "shader/DeviceShaderProgram.h"
#include "shader/ShaderValueCopy.h"
#include <function/resources/ShaderAsset/ShaderAuthorInputs.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace infernux
{
namespace
{
// A compiled graph can retain an entry after its cache slot is evicted.
// Alias the existing program pointer so that entry copies own both objects.
struct FullscreenPipelineOwner
{
    rhi::Device &device;
    std::shared_ptr<rhi::DeviceLifetime> lifetime;
    std::shared_ptr<DeviceShaderProgram> program;
    rhi::GraphicsPipelineHandle pipeline;

    FullscreenPipelineOwner(rhi::Device &device, std::shared_ptr<DeviceShaderProgram> program,
                            rhi::GraphicsPipelineHandle pipeline)
        : device(device), lifetime(device.GetLifetime()), program(std::move(program)), pipeline(pipeline)
    {
    }

    ~FullscreenPipelineOwner()
    {
        if (lifetime) {
            std::shared_lock lock(lifetime->gate);
            if (lifetime->alive.load(std::memory_order_acquire))
                device.Release(pipeline);
        } else {
            device.Release(pipeline);
        }
    }
};

void StoreParameter(char *destination, ShaderScalarKind scalar, double value)
{
    switch (scalar) {
    case ShaderScalarKind::Float32: {
        const auto converted = static_cast<float>(value);
        std::memcpy(destination, &converted, sizeof(converted));
        break;
    }
    case ShaderScalarKind::Int32: {
        const auto converted = static_cast<int32_t>(value);
        std::memcpy(destination, &converted, sizeof(converted));
        break;
    }
    case ShaderScalarKind::UInt32: {
        const auto converted = static_cast<uint32_t>(value);
        std::memcpy(destination, &converted, sizeof(converted));
        break;
    }
    default:
        throw std::logic_error("Fullscreen parameter has no scalar upload contract");
    }
}

void ReadParameterComponents(const nlohmann::json &value, std::vector<double> &components)
{
    if (value.is_array()) {
        for (const auto &element : value)
            ReadParameterComponents(element, components);
    } else
        components.push_back(value.is_boolean() ? (value.get<bool>() ? 1.0 : 0.0) : value.get<double>());
}

void PrepareInputs(FullscreenPipelineEntry &entry, const FullscreenProgramSchema &schema)
{
    entry.inputNames = schema.inputNames;
    const auto &resources = entry.program->GetResources();
    for (uint32_t index = 0; index < resources.size(); ++index) {
        const auto &resource = resources[index];
        if (resource.set == 1) {
            const auto &binding = resource.binding;
            if (binding.type == rhi::BindingType::UniformBuffer || binding.type == rhi::BindingType::StorageBuffer)
                entry.viewBufferBindings.push_back(binding.binding);
            else
                entry.viewTextureBindings.push_back(binding.binding);
            continue;
        }
        entry.resourceIndices.push_back(index);
        if (resource.binding.type == rhi::BindingType::SampledTexture ||
            resource.binding.type == rhi::BindingType::Sampler ||
            resource.binding.type == rhi::BindingType::StorageBuffer) {
            auto input = std::find(entry.inputNames.begin(), entry.inputNames.end(), resource.name);
            if (input == entry.inputNames.end() && resource.binding.type == rhi::BindingType::Sampler) {
                if (resource.name == "ray_color_sampler")
                    input = std::find(entry.inputNames.begin(), entry.inputNames.end(), "ray_color_pages");
                else if (resource.name == "ray_data_sampler")
                    input = std::find(entry.inputNames.begin(), entry.inputNames.end(), "ray_data_pages");
            }
            if (input == entry.inputNames.end())
                throw std::logic_error("Compiled fullscreen resource has no logical input: " + resource.name);
            entry.resourceInputs.push_back(static_cast<int32_t>(input - entry.inputNames.begin()));
        } else {
            static const std::unordered_map<std::string, int32_t> uniformSources = {
                {"inx_parameters", FullscreenPipelineEntry::Parameters},
                {"inx_globals", FullscreenPipelineEntry::Globals},
            };
            const auto source = uniformSources.find(resource.name);
            if (resource.binding.type != rhi::BindingType::UniformBuffer || source == uniformSources.end())
                throw std::logic_error("Fullscreen author resource has no graph binding contract: " + resource.name);
            entry.resourceInputs.push_back(source->second);
        }
    }
}
} // namespace

void FullscreenProgram::SetSchema(const std::string &text)
{
    const auto schema = nlohmann::json::parse(text);
    if (schema.at("domain") != "fullscreen")
        throw std::invalid_argument("Fullscreen pass requires a shader.fullscreen author program");
    auto result = std::make_shared<FullscreenProgramSchema>();
    for (const auto &input : schema.at("inputs")) {
        result->inputNames.push_back(input.at("name").get<std::string>());
        auto &field = result->inputs.emplace_back();
        field.kind = input.at("kind").get<std::string>();
        if (field.kind == "Buffer")
            field.element = input.at("element").get<std::string>();
    }
    using Kind = ShaderParameterKind;
    static const std::unordered_map<std::string, Kind> kinds = {
        {"float", Kind::Float},  {"int", Kind::Int},      {"uint", Kind::UInt},    {"bool", Kind::Bool},
        {"vec2", Kind::Vector2}, {"vec3", Kind::Vector3}, {"vec4", Kind::Vector4}, {"color", Kind::Vector4},
        {"mat3", Kind::Matrix3}, {"mat4", Kind::Matrix4},
    };
    for (const auto &parameter : schema.at("parameters")) {
        auto &field = result->parameters.emplace_back();
        field.name = parameter.at("name").get<std::string>();
        field.kind = kinds.at(parameter.at("kind").get<std::string>());
        ReadParameterComponents(parameter.at("default"), field.components);
    }
    m_schema = std::move(result);
}

const FullscreenProgramSchema &FullscreenProgram::Schema() const
{
    if (!m_schema)
        throw std::invalid_argument("Fullscreen program has no author schema");
    return *m_schema;
}

void ValidateFullscreenColorOutputs(const FullscreenProgram &program, const rhi::PixelFormat *formats, uint32_t count)
{
    const auto fragment = std::find_if(program.code->entries.begin(), program.code->entries.end(),
                                       [](const auto &entry) { return entry.stage == rhi::ShaderStage::Fragment; });
    if (fragment == program.code->entries.end() || fragment->outputs.size() != count)
        throw std::invalid_argument("Fullscreen shader '" + program.shaderId + "' color output count does not match " +
                                    std::to_string(count) + " declared attachments");
    for (const auto &output : fragment->outputs) {
        if (output.location >= count || output.components != 4 ||
            (rhi::IsIntegerFormat(formats[output.location]) ? output.scalar != ShaderScalarKind::UInt32
                                                            : output.scalar != ShaderScalarKind::Float32))
            throw std::invalid_argument("Fullscreen shader '" + program.shaderId + "' output at slot " +
                                        std::to_string(output.location) +
                                        " does not match the attachment numeric type");
    }
}

uint32_t FullscreenColorBytes(const rhi::PixelFormat *formats, uint32_t count)
{
    uint32_t total = 0;
    for (uint32_t index = 0; index < count; ++index) {
        const auto format = formats[index];
        const auto layout = rhi::GetPixelFormatLayout(format);
        uint32_t alignment = 1, cost = layout.bytesPerBlock;
        switch (format) {
        case rhi::PixelFormat::RGBA8UNorm:
        case rhi::PixelFormat::RGBA8Srgb:
        case rhi::PixelFormat::BGRA8UNorm:
        case rhi::PixelFormat::BGRA8Srgb:
            cost = 8;
            break;
        case rhi::PixelFormat::R16SFloat:
        case rhi::PixelFormat::RG16SFloat:
        case rhi::PixelFormat::RGBA16SFloat:
        case rhi::PixelFormat::RGBA16UNorm:
        case rhi::PixelFormat::RGBA4UNormPack16:
            alignment = 2;
            break;
        case rhi::PixelFormat::RGB10A2UNorm:
            cost = 8;
            [[fallthrough]];
        case rhi::PixelFormat::R32SFloat:
        case rhi::PixelFormat::RG32UInt:
        case rhi::PixelFormat::RGBA32SFloat:
        case rhi::PixelFormat::RGBA32UInt:
            alignment = 4;
            break;
        default:
            break;
        }
        total = ((total + alignment - 1) / alignment) * alignment + cost;
    }
    return total;
}

bool FullscreenPipelineKey::operator==(const FullscreenPipelineKey &other) const noexcept
{
    return shaderName == other.shaderName && renderTargetLayout == other.renderTargetLayout &&
           samples == other.samples && colorCount == other.colorCount && colorFormats == other.colorFormats &&
           depthFormat == other.depthFormat && depth.testEnabled == other.depth.testEnabled &&
           depth.writeEnabled == other.depth.writeEnabled && depth.compare == other.depth.compare &&
           alphaBlend == other.alphaBlend && colorWriteMask == other.colorWriteMask &&
           useDynamicRendering == other.useDynamicRendering &&
           (program ? program->code.get() : nullptr) == (other.program ? other.program->code.get() : nullptr);
}

size_t FullscreenPipelineKeyHash::operator()(const FullscreenPipelineKey &key) const noexcept
{
    size_t hash = std::hash<std::string>{}(key.shaderName);
    const auto combine = [&hash](size_t value) { hash ^= value + 0x9e3779b9U + (hash << 6) + (hash >> 2); };
    combine(rhi::HandleHash<rhi::RenderTargetLayoutTag>{}(key.renderTargetLayout));
    combine(static_cast<size_t>(key.samples));
    combine(key.colorCount);
    for (const auto format : key.colorFormats)
        combine(static_cast<size_t>(format));
    combine(static_cast<size_t>(key.depthFormat));
    combine(key.depth.testEnabled);
    combine(key.depth.writeEnabled);
    combine(static_cast<size_t>(key.depth.compare));
    combine(key.alphaBlend);
    combine(key.colorWriteMask);
    combine(key.useDynamicRendering ? 1U : 0U);
    combine(std::hash<const ShaderTargetCode *>{}(key.program ? key.program->code.get() : nullptr));
    return hash;
}

rhi::GraphicsPipelineDesc DescribeFullscreenPipeline(const FullscreenPipelineKey &key)
{
    if (key.colorCount == 0 || key.colorCount > key.colorFormats.size())
        throw std::invalid_argument("Fullscreen pass exceeds the color attachment limit: " + key.shaderName);
    if (!key.program)
        throw std::invalid_argument("Fullscreen pipeline requires a compiled author program: " + key.shaderName);
    ValidateFullscreenColorOutputs(*key.program, key.colorFormats.data(), key.colorCount);

    rhi::GraphicsPipelineDesc desc;
    desc.useDynamicRendering = key.useDynamicRendering;
    desc.renderTargetLayout = key.renderTargetLayout;
    desc.topology = rhi::PrimitiveTopology::TriangleList;
    desc.raster.cullMode = rhi::CullMode::None;
    desc.raster.frontFace = rhi::FrontFace::Clockwise;
    desc.samples = key.samples;
    desc.colorTargetCount = key.colorCount;
    for (uint32_t index = 0; index < key.colorCount; ++index) {
        const auto format = key.colorFormats[index];
        if (key.alphaBlend && rhi::IsIntegerFormat(format))
            throw std::invalid_argument("Fullscreen integer color attachments cannot enable blending: " +
                                        key.shaderName);
        desc.colorTargets[index].format = format;
        desc.colorTargets[index].blendEnabled = key.alphaBlend;
        desc.colorTargets[index].writeMask = key.colorWriteMask;
    }
    desc.depth = key.depth;
    if (key.useDynamicRendering) {
        desc.renderingSignature.colorFormatCount = key.colorCount;
        desc.renderingSignature.colorFormats = key.colorFormats;
        desc.renderingSignature.samples = key.samples;
        desc.renderingSignature.depthFormat = key.depthFormat;
        if (rhi::IsStencilFormat(key.depthFormat))
            desc.renderingSignature.stencilFormat = key.depthFormat;
    }
    return desc;
}

struct FullscreenPipelineCache::Impl
{
    struct PipelineEntry
    {
        std::shared_ptr<FullscreenPipeline> pipeline;
        uint64_t lastUse = 0;
    };

    std::shared_ptr<FullscreenRendererHost> host;
    rhi::Device *device = nullptr;
    std::unordered_map<FullscreenPipelineKey, PipelineEntry, FullscreenPipelineKeyHash> pipelines;
    std::unordered_map<std::string, std::shared_ptr<const FullscreenProgram>> programs;
    size_t capacity = 0;
    uint64_t useSequence = 0;

    std::shared_ptr<FullscreenPipeline> CreatePipeline(const FullscreenPipelineKey &key, bool prepare)
    {
        auto pipeline = std::make_shared<FullscreenPipeline>(*device, key.shaderName);
        auto &entry = pipeline->m_entry;
        if (!key.useDynamicRendering && !key.renderTargetLayout.IsValid())
            return pipeline;
        if (key.colorCount > device->GetCapabilities().limits.maxColorAttachments)
            throw std::invalid_argument("Fullscreen pass exceeds the device color attachment limit: " + key.shaderName);
        auto desc = DescribeFullscreenPipeline(key);
        const uint32_t colorBytes = FullscreenColorBytes(key.colorFormats.data(), key.colorCount);
        if (colorBytes > device->GetCapabilities().limits.maxColorAttachmentBytesPerSample)
            throw std::invalid_argument("Fullscreen pass exceeds the device color bytes-per-sample limit: " +
                                        key.shaderName);

        // Geometry's shared view layout includes Forward+ buffers even when a
        // fullscreen entry only reads canonical lights. Reflect its actual set-1
        // subset so unused storage bindings do not consume the device's limit.
        entry.program = std::make_shared<DeviceShaderProgram>(*device, SelectGraphicsShaderEntries(*key.program->code));
        entry.program->Apply(desc);
        PrepareInputs(entry, key.program->Schema());
        if (prepare) {
            pipeline->m_preparation = device->PrepareGraphicsPipeline(desc);
            if (!pipeline->m_preparation.publish)
                throw std::runtime_error("Fullscreen pipeline preparation failed: " + key.shaderName);
        } else {
            pipeline->Publish(device->CreateGraphicsPipeline(desc));
        }
        return pipeline;
    }

    std::shared_ptr<FullscreenPipeline> AcquirePipeline(const FullscreenPipelineKey &key, bool prepare)
    {
        const auto found = pipelines.find(key);
        if (found != pipelines.end()) {
            found->second.lastUse = ++useSequence;
            return found->second.pipeline;
        }
        auto pipeline = CreatePipeline(key, prepare);
        if (pipelines.size() == capacity) {
            const auto oldest =
                std::min_element(pipelines.begin(), pipelines.end(), [](const auto &left, const auto &right) {
                    return left.second.lastUse < right.second.lastUse;
                });
            pipelines.erase(oldest);
        }
        pipelines.emplace(key, PipelineEntry{pipeline, ++useSequence});
        return pipeline;
    }
};

FullscreenPipeline::FullscreenPipeline(rhi::Device &device, std::string shaderName)
    : m_device(device), m_shaderName(std::move(shaderName))
{
}

FullscreenPipeline::~FullscreenPipeline()
{
    auto &completion = m_preparation.completion;
    if (completion.IsValid() && !completion.IsComplete()) {
        // Keep the shader modules and layouts alive until Vulkan finishes.
        completion.Cancel();
        JobSystem::Get().WaitPassiveCompletion(completion);
    }
}

void FullscreenPipeline::Publish(rhi::GraphicsPipelineHandle pipeline)
{
    if (!pipeline.IsValid())
        throw std::runtime_error("Fullscreen pipeline creation failed: " + m_shaderName);
    auto owner = std::make_shared<FullscreenPipelineOwner>(m_device, m_entry.program, pipeline);
    m_entry.pipeline = pipeline;
    m_entry.program = std::shared_ptr<DeviceShaderProgram>(owner, owner->program.get());
}

void FullscreenPipeline::WaitUntilReady() const
{
    if (m_preparation.completion.IsValid() && !m_preparation.completion.IsComplete())
        JobSystem::Get().WaitPassiveCompletion(m_preparation.completion);
    if (m_preparation.wait && m_preparation.ready && !m_preparation.ready())
        m_preparation.wait();
}

bool FullscreenPipeline::TryPublish()
{
    if ((m_preparation.completion.IsValid() && !m_preparation.completion.IsComplete()) ||
        (m_preparation.ready && !m_preparation.ready()))
        return false;
    if (m_preparation.publish) {
        auto preparation = std::exchange(m_preparation, {});
        Publish(preparation.publish());
    }
    if (m_entry.program && !m_entry.pipeline.IsValid())
        throw std::runtime_error("Fullscreen pipeline creation failed: " + m_shaderName);
    return true;
}

FullscreenPipelineCache::FullscreenPipelineCache(std::shared_ptr<FullscreenRendererHost> host, size_t capacity)
{
    if (!host || capacity == 0)
        throw std::invalid_argument("Fullscreen pipeline cache requires a host and positive capacity");
    m_impl = std::make_unique<Impl>();
    m_impl->host = std::move(host);
    m_impl->device = &m_impl->host->GetRhiDevice();
    m_impl->capacity = capacity;
}

FullscreenPipelineCache::~FullscreenPipelineCache() = default;

rhi::Device &FullscreenPipelineCache::GetDevice() const noexcept
{
    return *m_impl->device;
}

bool FullscreenPipelineCache::HasShader(const std::string &name, rhi::ShaderStage stage) const
{
    return std::any_of(m_impl->pipelines.begin(), m_impl->pipelines.end(), [&](const auto &item) {
        const auto &[key, pipeline] = item;
        if (!key.program || (key.shaderName != name && key.program->shaderId != name && key.program->assetGuid != name))
            return false;
        return pipeline.pipeline->Entry().pipeline.IsValid() &&
               std::any_of(key.program->code->entries.begin(), key.program->code->entries.end(),
                           [&](const auto &entry) { return entry.stage == stage; });
    });
}

struct FullscreenRenderer::Impl
{
    struct ParameterBuffer
    {
        rhi::BufferHandle buffer;
        uint64_t capacity = 0;
        std::vector<char> uploadedBytes;
    };
    struct FrameParameters
    {
        std::vector<ParameterBuffer> buffers;
        size_t next = 0;
        std::vector<char> scratch;
    };
    struct BindingSlot
    {
        rhi::BindGroupDesc description;
        rhi::BindGroupHandle handle;
    };
    struct BindingVersions
    {
        BindingSlot first;
        std::unique_ptr<BindingSlot> second;
        bool firstUsedLast = true;
    };
    struct FrameBindings
    {
        std::vector<BindingVersions> slots;
        size_t next = 0;
    };
    std::shared_ptr<FullscreenRendererHost> host;
    std::shared_ptr<FullscreenPipelineCache> pipelines;
    rhi::Device *device = nullptr;
    rhi::SamplerHandle linearSampler;
    rhi::SamplerHandle nearestSampler;
    std::vector<FrameBindings> frameBindGroups;
    std::vector<FrameParameters> frameParameters;

    [[nodiscard]] uint32_t CurrentFrame() const noexcept
    {
        if (!host || frameBindGroups.empty())
            return 0;
        return host->GetCurrentFrame() % static_cast<uint32_t>(frameBindGroups.size());
    }

    void StartBindingFrame(uint32_t frame)
    {
        auto &bindings = frameBindGroups[frame];
        // The slot's prior recording has retired. Trim bindings that were
        // unused in that recording while preserving its stable draw slots.
        for (size_t index = bindings.next; index < bindings.slots.size(); ++index)
            ReleaseBindings(bindings.slots[index]);
        bindings.slots.resize(bindings.next);
        bindings.next = 0;
    }

    void ReleaseBindings(const BindingVersions &slot)
    {
        device->Release(slot.first.handle);
        if (slot.second)
            device->Release(slot.second->handle);
    }

    rhi::BindGroupHandle Bindings(uint32_t frame, const rhi::BindGroupDesc &description)
    {
        auto &bindings = frameBindGroups[frame];
        if (bindings.next == bindings.slots.size())
            bindings.slots.emplace_back();
        auto &slot = bindings.slots[bindings.next++];
        if (slot.first.handle.IsValid() && rhi::SameBindGroupResources(slot.first.description, description)) {
            slot.firstUsedLast = true;
            return slot.first.handle;
        }
        if (slot.second && slot.second->handle.IsValid() &&
            rhi::SameBindGroupResources(slot.second->description, description)) {
            slot.firstUsedLast = false;
            return slot.second->handle;
        }

        // Two physical bindings can alternate for a history read in this
        // frame slot. Keep both until a third version replaces the older one.
        const bool replaceFirst = !slot.first.handle.IsValid() || !slot.firstUsedLast;
        if (!replaceFirst && !slot.second)
            slot.second = std::make_unique<BindingSlot>();
        const auto replacement = device->CreateBindGroup(description);
        if (!replacement.IsValid())
            throw std::runtime_error("Fullscreen bind group creation failed");
        auto &entry = replaceFirst ? slot.first : *slot.second;
        device->Release(entry.handle);
        entry = {description, replacement};
        slot.firstUsedLast = replaceFirst;
        return replacement;
    }

    rhi::BufferHandle UploadParameters(uint32_t frame, const std::vector<char> &bytes)
    {
        auto &parameters = frameParameters[frame];
        if (parameters.next == parameters.buffers.size())
            parameters.buffers.emplace_back();
        auto &slot = parameters.buffers[parameters.next++];
        // A slot retains both the allocation and its last published payload.
        // Compare after binding live parameters, histories and buffer spans.
        if (slot.uploadedBytes == bytes)
            return slot.buffer;
        slot.uploadedBytes.clear();
        slot.uploadedBytes.reserve(bytes.size());
        if (slot.capacity < bytes.size()) {
            rhi::BufferDesc description;
            description.byteSize = bytes.size();
            description.usage = rhi::BufferUsageFlags::Uniform;
            description.memory = rhi::BufferMemory::Upload;
            const auto replacement = device->CreateBuffer(description);
            if (!replacement.IsValid())
                throw std::runtime_error("Fullscreen parameter buffer allocation failed");
            device->Release(slot.buffer);
            slot.buffer = replacement;
            slot.capacity = description.byteSize;
        }
        if (!device->WriteBuffer(slot.buffer, 0, bytes.data(), bytes.size()))
            throw std::runtime_error("Fullscreen parameter upload failed");
        slot.uploadedBytes.assign(bytes.begin(), bytes.end());
        return slot.buffer;
    }
};

FullscreenRenderer::FullscreenRenderer() = default;
FullscreenRenderer::~FullscreenRenderer()
{
    Destroy();
}

void FullscreenRenderer::Initialize(std::shared_ptr<FullscreenRendererHost> host,
                                    std::shared_ptr<FullscreenPipelineCache> pipelines)
{
    Destroy();
    if (!host)
        return;

    m_impl = std::make_unique<Impl>();
    m_impl->host = std::move(host);
    m_impl->device = &m_impl->host->GetRhiDevice();
    if (pipelines && &pipelines->GetDevice() != m_impl->device)
        throw std::invalid_argument("Fullscreen pipeline cache belongs to another device");
    m_impl->pipelines = pipelines ? std::move(pipelines) : std::make_shared<FullscreenPipelineCache>(m_impl->host);

    rhi::SamplerDesc linear;
    linear.addressU = rhi::AddressMode::ClampToEdge;
    linear.addressV = rhi::AddressMode::ClampToEdge;
    linear.addressW = rhi::AddressMode::ClampToEdge;
    rhi::SamplerDesc nearest = linear;
    nearest.minFilter = rhi::FilterMode::Nearest;
    nearest.magFilter = rhi::FilterMode::Nearest;
    nearest.mipFilter = rhi::FilterMode::Nearest;
    m_impl->linearSampler = m_impl->device->CreateSampler(linear);
    m_impl->nearestSampler = m_impl->device->CreateSampler(nearest);
    if (!m_impl->linearSampler.IsValid() || !m_impl->nearestSampler.IsValid()) {
        Destroy();
        throw std::runtime_error("FullscreenRenderer: failed to create RHI samplers");
    }

    const uint32_t frames = std::max(1u, m_impl->host->GetFrameCount());
    m_impl->frameBindGroups.resize(frames);
    m_impl->frameParameters.resize(frames);
}

void FullscreenRenderer::Destroy()
{
    if (!m_impl)
        return;
    for (const auto &frame : m_impl->frameBindGroups)
        for (const auto &slot : frame.slots)
            m_impl->ReleaseBindings(slot);
    for (auto &frame : m_impl->frameParameters)
        for (const auto &slot : frame.buffers)
            m_impl->device->Release(slot.buffer);
    if (m_impl->device) {
        m_impl->device->Release(m_impl->linearSampler);
        m_impl->device->Release(m_impl->nearestSampler);
    }
    m_impl.reset();
}

std::shared_ptr<FullscreenPipeline> FullscreenRenderer::PreparePipeline(const FullscreenPipelineKey &key)
{
    return m_impl->pipelines->PreparePipeline(key);
}

const FullscreenPipelineEntry &FullscreenRenderer::EnsurePipeline(const FullscreenPipelineKey &key)
{
    static const FullscreenPipelineEntry invalid;
    if (!m_impl)
        return invalid;
    return m_impl->pipelines->EnsurePipeline(key);
}

const FullscreenPipelineEntry &FullscreenPipelineCache::EnsurePipeline(const FullscreenPipelineKey &key)
{
    const auto pipeline = m_impl->AcquirePipeline(key, false);
    if (!pipeline->TryPublish()) {
        if (!pipeline->m_preparation.completion.IsValid())
            throw std::logic_error("Fullscreen pipeline must be published before recording: " + key.shaderName);
        JobSystem::Get().WaitPassiveCompletion(pipeline->m_preparation.completion);
        (void)pipeline->TryPublish();
    }
    return pipeline->Entry();
}

std::shared_ptr<FullscreenPipeline> FullscreenPipelineCache::PreparePipeline(const FullscreenPipelineKey &key)
{
    return m_impl->AcquirePipeline(key, true);
}

void FullscreenRenderer::InvalidateShader(const std::string &shaderName)
{
    if (m_impl) {
        m_impl->pipelines->InvalidateShader(shaderName);
    }
}

void FullscreenPipelineCache::InvalidateShader(const std::string &shaderName)
{
    if (shaderName.empty())
        return;

    m_impl->programs.clear();

    size_t retired = 0;
    for (auto entry = m_impl->pipelines.begin(); entry != m_impl->pipelines.end();) {
        const bool authorAsset = entry->first.program && entry->first.program->assetGuid == shaderName;
        if (!authorAsset && entry->first.shaderName != shaderName && entry->first.program->shaderId != shaderName) {
            ++entry;
            continue;
        }
        entry = m_impl->pipelines.erase(entry);
        ++retired;
    }
    if (retired > 0) {
        m_impl->host->ReportInfo("FullscreenRenderer: retired " + std::to_string(retired) +
                                 " pipeline revision(s) for shader '" + shaderName + "'");
    }
}

void FullscreenRenderer::ResetPool()
{
    if (!m_impl || m_impl->frameBindGroups.empty())
        return;
    const auto frame = m_impl->CurrentFrame();
    m_impl->StartBindingFrame(frame);
    m_impl->frameParameters[frame].next = 0;
}

std::shared_ptr<const FullscreenProgram> FullscreenRenderer::AcquireProgram(const std::string &name) const
{
    return m_impl->pipelines->AcquireProgram(name);
}

std::shared_ptr<const FullscreenProgram> FullscreenPipelineCache::AcquireProgram(const std::string &name) const
{
    const auto found = m_impl->programs.find(name);
    if (found != m_impl->programs.end())
        return found->second;
    auto program = m_impl->host->AcquireProgram(name);
    if (program)
        m_impl->programs.emplace(name, program);
    return program;
}

FullscreenParameters
FullscreenRenderer::PrepareParameters(const FullscreenProgram &program,
                                      const std::vector<std::pair<std::string, ShaderParameterValue>> &parameters)
{
    const auto &schema = program.Schema();
    FullscreenParameters result;
    const auto &resources = program.code->resources;
    const auto uniform = std::find_if(resources.begin(), resources.end(),
                                      [](const auto &item) { return item.name == "inx_parameters"; });
    if (uniform == resources.end()) {
        if (!parameters.empty())
            throw std::invalid_argument("Fullscreen program declares no parameters");
        return result;
    }
    result.defaults.resize(uniform->value.byteSize);
    const auto &fields = uniform->value.fields;
    const auto fieldByName = [&](const std::string &name) -> const ShaderValueLayout & {
        const auto field =
            std::find_if(fields.begin(), fields.end(), [&](const auto &item) { return item.name == name; });
        if (field == fields.end())
            throw std::invalid_argument("Fullscreen parameter is not declared: " + name);
        return *field;
    };
    const auto &declarations = schema.parameters;
    const auto &inputs = schema.inputs;
    for (uint32_t index = 0; index < inputs.size(); ++index) {
        const auto &input = inputs[index];
        const auto &name = schema.inputNames[index];
        if (input.kind == "History2D")
            result.histories.push_back(
                {index, static_cast<uint32_t>(fieldByName("_inx_history_valid_" + name).offset)});
        if (input.kind == "Buffer") {
            result.buffers.push_back({
                index,
                static_cast<uint32_t>(fieldByName("_inx_buffer_offset_" + name).offset),
                static_cast<uint32_t>(fieldByName("_inx_buffer_count_" + name).offset),
                ShaderBufferElementLayout(input.element),
            });
        }
    }
    for (const auto &parameter : declarations) {
        const auto &field = fieldByName(parameter.name);
        const ShaderValueCopy copy(field);
        const auto &components = parameter.components;
        if (components.size() * sizeof(uint32_t) != copy.GetSourceBytes())
            throw std::logic_error("Shader parameter schema does not match its compiled layout: " + field.name);
        std::vector<char> source(copy.GetSourceBytes());
        for (size_t index = 0; index < components.size(); ++index)
            StoreParameter(source.data() + index * sizeof(uint32_t), field.scalar, components[index]);
        copy.Write(result.defaults.data(), source.data());
    }
    result.values.reserve(parameters.size());
    result.copies.reserve(parameters.size());
    for (const auto &parameter : parameters) {
        const auto &name = parameter.first;
        const auto declaration = std::find_if(declarations.begin(), declarations.end(),
                                              [&](const auto &item) { return item.name == name; });
        if (declaration == declarations.end())
            throw std::invalid_argument("Fullscreen parameter is not declared: " + name);
        result.values.push_back(parameter.second.ConvertTo(declaration->kind));
        result.copies.emplace_back(fieldByName(name));
        result.copies.back().Write(result.defaults.data(), result.values.back().Data());
    }
    return result;
}

void FullscreenRenderer::DrawProgram(rhi::GraphicsCommandEncoder &encoder, const FullscreenPipelineEntry &entry,
                                     const FullscreenResourceInput *inputs, const FullscreenParameters &parameters,
                                     const ShaderParameterValue *values, const FullscreenViewResources &view)
{
    const auto frame = m_impl->CurrentFrame();
    auto &bytes = m_impl->frameParameters[frame].scratch;
    bytes.assign(parameters.defaults.begin(), parameters.defaults.end());
    if (values)
        for (size_t index = 0; index < parameters.copies.size(); ++index)
            parameters.copies[index].Write(bytes.data(), values[index].Data());
    for (const auto &history : parameters.histories) {
        const uint32_t valid = inputs[history.input].historyValid ? 1u : 0u;
        std::memcpy(bytes.data() + history.offset, &valid, sizeof(valid));
    }
    for (const auto &span : parameters.buffers) {
        const auto &input = inputs[span.input];
        const auto count =
            static_cast<uint32_t>((input.byteSize - input.dataByteOffset) / span.element.GetElementStride());
        std::memcpy(bytes.data() + span.offset, &input.dataByteOffset, sizeof(input.dataByteOffset));
        std::memcpy(bytes.data() + span.count, &count, sizeof(count));
    }
    const auto uniform = bytes.empty() ? rhi::BufferHandle{} : m_impl->UploadParameters(frame, bytes);
    const std::array<rhi::BufferBinding, 2> uniforms = {{
        {0, rhi::BindingType::UniformBuffer, uniform, 0, bytes.size()},
        view.globals,
    }};
    const auto &layouts = entry.program->GetBindingLayouts();
    std::array<rhi::BindGroupDesc, rhi::GraphicsPipelineDesc::MaxBindingLayouts> groups;
    for (size_t index = 0; index < layouts.size(); ++index) {
        groups[index].layout = layouts[index];
        groups[index].lifetime = rhi::BindGroupLifetime::ViewPersistent;
    }
    const auto &resources = entry.program->GetResources();
    auto &viewGroup = groups[1];
    for (const auto binding : entry.viewBufferBindings)
        viewGroup.buffers[viewGroup.bufferCount++] = view.perView->buffers[binding];
    for (const auto binding : entry.viewTextureBindings)
        viewGroup.textures[viewGroup.textureCount++] = view.perView->textures[binding];
    for (size_t index = 0; index < entry.resourceIndices.size(); ++index) {
        const auto &resource = resources[entry.resourceIndices[index]];
        auto &group = groups[resource.set];
        const auto &binding = resource.binding;
        if (binding.type == rhi::BindingType::UniformBuffer) {
            auto source = uniforms[static_cast<size_t>(-1 - entry.resourceInputs[index])];
            source.binding = binding.binding;
            group.buffers[group.bufferCount++] = source;
        } else if (binding.type == rhi::BindingType::StorageBuffer) {
            const auto &input = inputs[entry.resourceInputs[index]];
            group.buffers[group.bufferCount++] = {binding.binding, binding.type, input.buffer, input.byteOffset,
                                                  input.byteSize};
        } else {
            const auto &input = inputs[entry.resourceInputs[index]];
            const auto sampler = binding.samplerType == rhi::SamplerBindingType::NonFiltering ? m_impl->nearestSampler
                                 : input.sampler.IsValid()                                    ? input.sampler
                                                                                              : m_impl->linearSampler;
            group.textures[group.textureCount++] = {binding.binding, binding.type, input.view, sampler,
                                                    input.depthRead};
        }
    }
    encoder.BindPipeline(entry.pipeline);
    for (uint32_t index = 0; index < layouts.size(); ++index)
        encoder.BindGroup(entry.pipeline, index, m_impl->Bindings(frame, groups[index]));
    encoder.Draw(3);
}

} // namespace infernux
