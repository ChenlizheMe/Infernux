#include "RhiUIMaterialCache.h"

#include "BuiltinUIProgram.h"
#include "UIMaterialValues.h"
#include <function/renderer/InxRenderStruct.h>
#include <function/renderer/RenderWorld.h>
#include <function/renderer/rhi/RhiBuffer.h>
#include <function/renderer/shader/DeviceShaderProgram.h>
#include <function/renderer/shader/MaterialUniformLayout.h>
#include <function/resources/AssetDatabase/AssetDatabase.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/resources/ShaderAsset/ShaderAsset.h>
#include <function/scene/SceneManager.h>
#include <glm/gtc/matrix_inverse.hpp>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infernux
{
namespace
{

constexpr auto kGraphicsStages = rhi::ShaderStage::Vertex | rhi::ShaderStage::Fragment;

ShaderCodeTarget CodeTargetForDevice(const rhi::Device &device) noexcept
{
    return device.GetShaderSourceLanguage() == rhi::ShaderSourceLanguage::Wgsl ? ShaderCodeTarget::Wgsl
                                                                               : ShaderCodeTarget::SpirV;
}

std::shared_ptr<rhi::BufferResource> CreateUniformBuffer(rhi::Device &device, uint64_t size, const void *data = nullptr)
{
    rhi::BufferDesc desc;
    desc.byteSize = size;
    desc.usage = rhi::BufferUsageFlags::Uniform | rhi::BufferUsageFlags::TransferDestination;
    desc.memory = rhi::BufferMemory::Upload;
    desc.initialData = data;
    desc.initialDataBytes = data ? size : 0;
    const auto handle = device.CreateBuffer(desc);
    if (!handle.IsValid())
        throw UIShaderMaterialError("UI uniform buffer creation failed");
    return std::make_shared<rhi::BufferResource>(device, handle, size);
}

rhi::BindingLayoutEntry UniformBinding(uint32_t binding, uint64_t size)
{
    rhi::BindingLayoutEntry entry{binding, rhi::BindingType::UniformBuffer, kGraphicsStages};
    entry.minBufferBindingSize = size;
    return entry;
}

RhiUIMaterialCache::Group CreateUniformGroup(rhi::Device &device, rhi::BindingLayoutHandle &layout, uint32_t binding,
                                             const rhi::BufferResource &buffer)
{
    rhi::BindingLayoutDesc desc;
    desc.entries[desc.entryCount++] = UniformBinding(binding, buffer.GetByteSize());
    layout = device.CreateBindingLayout(desc);
    rhi::BindGroupDesc group;
    group.layout = layout;
    group.buffers[group.bufferCount++] = {binding, rhi::BindingType::UniformBuffer, buffer.GetBuffer(), 0,
                                          buffer.GetByteSize()};
    return std::make_shared<RhiUIMaterialCache::BindingGroup>(device, group);
}

} // namespace

RhiUIMaterialCache::BindingGroup::BindingGroup(rhi::Device &owner, const rhi::BindGroupDesc &desc)
    : device(owner), handle(device.CreateBindGroup(desc))
{
    if (!handle.IsValid())
        throw UIShaderMaterialError("UI resource binding failed");
}

RhiUIMaterialCache::BindingGroup::~BindingGroup()
{
    device.Release(handle);
}

struct RhiUIMaterialCache::Program
{
    struct Pipeline
    {
        rhi::GraphicsPipelineHandle handle;
        rhi::GraphicsPipelinePreparation preparation;
    };

    Program(rhi::Device &owner, bool worldSpace) : device(owner), world(worldSpace)
    {
    }
    ~Program()
    {
        for (auto &[_, variants] : pipelines) {
            for (auto &pipeline : variants) {
                auto &job = pipeline.preparation.completion;
                if (job.IsValid() && !job.IsComplete()) {
                    job.Cancel();
                    JobSystem::Get().WaitPassiveCompletion(job);
                }
                device.Release(pipeline.handle);
            }
        }
        shaders.reset();
        device.Release(rootLayout);
    }

    rhi::Device &device;
    bool world;
    rhi::BindingLayoutHandle rootLayout;
    std::unique_ptr<DeviceShaderProgram> shaders;
    std::vector<ShaderResourceLayout> resources;
    std::vector<std::string> textureNames;
    std::vector<uint32_t> resourceTextures;
    uint64_t uniformBytes = 0;
    uint64_t rootBytes = 0;
    std::unordered_map<MaterialPassPipelineDescriptor, std::array<Pipeline, 2>, MaterialPassPipelineDescriptorHash>
        pipelines;
};

struct RhiUIMaterialCache::Prepared
{
    struct TextureField
    {
        std::string guid;
        std::shared_ptr<const rhi::TextureResource> texture;
    };
    struct Root
    {
        rhi::BufferHandle buffer;
        Group group;
    };

    uint64_t generation = 0;
    uint64_t shaderVersion = 0;
    std::string shaderGuid;
    std::shared_ptr<Program> program;
    std::shared_ptr<const InxMaterial> values;
    std::vector<TextureField> textures;
    std::shared_ptr<rhi::BufferResource> uniform;
    std::array<Root, 3> roots;
};

RhiUIMaterialCache::RhiUIMaterialCache() = default;

RhiUIMaterialCache::~RhiUIMaterialCache()
{
    if (m_device) {
        m_prepared.clear();
        m_defaults = {};
        m_cameraGroup.reset();
        m_globalsGroup.reset();
        for (auto layout : m_sharedLayouts)
            m_device->Release(layout);
    }
}

void RhiUIMaterialCache::Initialize(rhi::Device &device, TextureResolver textures)
{
    m_device = &device;
    m_textures = std::move(textures);
    m_cameraBuffer = CreateUniformBuffer(device, sizeof(UniformBufferObject));
    m_globalsBuffer = CreateUniformBuffer(device, sizeof(EngineGlobalsUBO));
    m_cameraGroup = CreateUniformGroup(device, m_sharedLayouts[0], 5, *m_cameraBuffer);
    m_globalsGroup = CreateUniformGroup(device, m_sharedLayouts[1], 0, *m_globalsBuffer);
    rhi::BindingLayoutDesc images;
    images.entries[images.entryCount++] = {0, rhi::BindingType::SampledTexture, rhi::ShaderStage::Fragment};
    images.entries[images.entryCount++] = {1, rhi::BindingType::Sampler, rhi::ShaderStage::Fragment};
    m_sharedLayouts[2] = device.CreateBindingLayout(images);
    for (size_t index = 0; index < m_defaults.size(); ++index) {
        const auto code = LoadBuiltinUIProgram(index == 0 ? BuiltinUIProgram::Screen : BuiltinUIProgram::World);
        auto prepared = std::make_shared<Prepared>();
        prepared->program = PrepareProgram(SelectGraphicsShaderEntries(code), index != 0);
        m_defaults[index] = std::move(prepared);
    }
}

void RhiUIMaterialCache::Prune(const std::unordered_set<std::string> &activeMaterials)
{
    for (auto entry = m_prepared.begin(); entry != m_prepared.end();) {
        if (activeMaterials.count(entry->first))
            ++entry;
        else
            entry = m_prepared.erase(entry);
    }
    for (auto entry = m_programs.begin(); entry != m_programs.end();) {
        if (entry->second.expired())
            entry = m_programs.erase(entry);
        else
            ++entry;
    }
}

RhiUIMaterialCache::Group RhiUIMaterialCache::CreateSampledGroup(const rhi::TextureGpuView &texture) const
{
    rhi::BindGroupDesc group;
    group.layout = m_sharedLayouts[2];
    group.textures[group.textureCount++] = {0, rhi::BindingType::SampledTexture, texture.GetView(), {}};
    group.textures[group.textureCount++] = {1, rhi::BindingType::Sampler, {}, texture.GetSampler()};
    return std::make_shared<BindingGroup>(*m_device, group);
}

void RhiUIMaterialCache::StageFrame(const EngineGlobalsUBO &frame, uint32_t width, uint32_t height)
{
    m_frameGlobals = frame;
    m_frameGlobals.screenParams = glm::vec4(static_cast<float>(width), static_cast<float>(height),
                                            1.0f / static_cast<float>(width), 1.0f / static_cast<float>(height));
    m_device->WriteBuffer(m_globalsBuffer->GetBuffer(), 0, &m_frameGlobals, sizeof(m_frameGlobals));
    UniformBufferObject viewport{};
    viewport.viewProj = viewport.view = viewport.proj = viewport.previousViewProj = viewport.inverseViewProj =
        glm::mat4(1);
    m_device->WriteBuffer(m_cameraBuffer->GetBuffer(), 0, &viewport, sizeof(viewport));
}

void RhiUIMaterialCache::StageCamera(const RenderViewData &camera)
{
    UniformBufferObject view{};
    view.view = camera.view;
    view.proj = camera.projection;
    view.viewProj = view.previousViewProj = camera.viewProjection;
    view.inverseViewProj = glm::inverse(view.viewProj);
    const float nearClip = camera.nearClip;
    const float farClip = camera.farClip;
    view.projectionParams = glm::vec4(nearClip, farClip, 1.0f / farClip, nearClip / farClip);
    view.zBufferParams = depth::LinearizationParams(nearClip, farClip);
    auto globals = m_frameGlobals;
    globals.worldSpaceCameraPos = glm::vec4(camera.position, 1);
    globals.projectionParams = view.projectionParams;
    globals.zBufferParams = view.zBufferParams;
    globals.viewOptions = MakeViewOptions(camera.dithering, camera.stopNaNs, false);
    m_device->WriteBuffer(m_cameraBuffer->GetBuffer(), 0, &view, sizeof(view));
    m_device->WriteBuffer(m_globalsBuffer->GetBuffer(), 0, &globals, sizeof(globals));
}

std::shared_ptr<RhiUIMaterialCache::Program>
RhiUIMaterialCache::PrepareProgram(const std::vector<ShaderStageSelection> &stages, bool world)
{
    const auto linked = LinkShaderStages(stages);
    auto program = std::make_shared<Program>(*m_device, world);
    program->rootBytes = linked.rootConstants->byteSize;
    rhi::BindingLayoutDesc layout;
    std::unordered_map<std::string, uint32_t> textureIndices;
    for (const auto &resource : linked.resources) {
        if (resource.set != 0 || resource.binding.binding == rhi::RootConstantBinding)
            continue;
        auto entry = resource.binding;
        switch (entry.type) {
        case rhi::BindingType::UniformBuffer:
            entry.minBufferBindingSize = resource.value.byteSize;
            program->uniformBytes = (resource.value.byteSize + 15u) & ~uint64_t{15u};
            program->resourceTextures.push_back(0);
            break;
        case rhi::BindingType::SampledTexture:
        case rhi::BindingType::Sampler: {
            const auto [texture, inserted] =
                textureIndices.emplace(resource.name, static_cast<uint32_t>(program->textureNames.size()));
            if (inserted)
                program->textureNames.push_back(resource.name);
            program->resourceTextures.push_back(texture->second);
            break;
        }
        default:
            throw UIShaderMaterialError("Unsupported compiled UI material resource: " + resource.name);
        }
        program->resources.push_back(resource);
        if (layout.entryCount + 1 >= layout.entries.size())
            throw UIShaderMaterialError("UI material exceeds the root layout binding capacity");
        layout.entries[layout.entryCount++] = entry;
    }
    layout.entries[layout.entryCount++] = UniformBinding(rhi::RootConstantBinding, program->rootBytes);
    program->rootLayout = m_device->CreateBindingLayout(layout, rhi::RootConstantBinding);
    if (!program->rootLayout.IsValid())
        throw UIShaderMaterialError("UI root binding layout creation failed");
    program->shaders = std::make_unique<DeviceShaderProgram>(
        *m_device, stages,
        std::vector<rhi::BindingLayoutHandle>{program->rootLayout, m_sharedLayouts[0], m_sharedLayouts[1],
                                              m_sharedLayouts[2]});
    return program;
}

RhiUIMaterialCache::Material RhiUIMaterialCache::Resolve(const UIShaderMaterialBinding &binding, bool world)
{
    if (binding.materialGuid.empty())
        return m_defaults[world ? 1 : 0];
    auto &registry = AssetRegistry::Instance();
    auto material = registry.GetAsset<InxMaterial>(binding.materialGuid);
    if (!material && binding.materialGuid.rfind("runtime-material:", 0) == 0)
        material = InxMaterial::FindRuntimeMaterial(binding.materialGuid);
    if (!material || material->IsDeleted() || material->GetVersion() != binding.generation)
        throw UIShaderMaterialError("UI material generation changed: " + binding.materialGuid);
    const auto found = m_prepared.find(binding.materialGuid);
    if (found != m_prepared.end() && found->second->generation == binding.generation &&
        registry.GetAssetVersion(found->second->shaderGuid) == found->second->shaderVersion) {
        const auto &cached = found->second;
        if (cached->program->world != world) {
            throw ShaderProgramDomainMismatch(world ? ShaderProgramDomain::WorldUI : ShaderProgramDomain::ScreenUI,
                                              cached->program->world ? ShaderProgramDomain::WorldUI
                                                                     : ShaderProgramDomain::ScreenUI);
        }
        return cached;
    }
    const auto &reference = material->GetFragShaderReference();
    if (reference.guid.empty() && reference.shaderId.empty())
        return m_defaults[world ? 1 : 0];
    auto *database = registry.GetAssetDatabase();
    if (!database)
        return m_defaults[world ? 1 : 0];
    const auto path = reference.guid.empty() ? database->FindShaderPathById(reference.shaderId, "fragment")
                                             : database->GetPathFromGuid(reference.guid);
    const auto shaderGuid = reference.guid.empty() ? database->GetGuidFromPath(path) : reference.guid;
    if (shaderGuid.empty())
        return m_defaults[world ? 1 : 0];
    const auto shader = registry.LoadAsset<ShaderAsset>(shaderGuid, ResourceType::Shader);
    if (!shader)
        throw UIShaderMaterialError("UI fragment asset is unavailable: " + path);
    if (shader->programDomain != ShaderProgramDomain::ScreenUI && shader->programDomain != ShaderProgramDomain::WorldUI)
        return m_defaults[world ? 1 : 0];
    const auto expected = world ? ShaderProgramDomain::WorldUI : ShaderProgramDomain::ScreenUI;
    if (shader->programDomain != expected)
        throw ShaderProgramDomainMismatch(expected, *shader->programDomain);
    if (!material->GetVertShaderReference().guid.empty() || !material->GetVertShaderReference().shaderId.empty())
        throw UIShaderMaterialError("UI geometry belongs to its producer; remove the material vertex selection");
    const auto &artifact = *shader->materialProgram;
    auto &sharedProgram = m_programs[artifact.key];
    auto program = sharedProgram.lock();
    if (!program) {
        program = PrepareProgram(
            SelectMaterialShaderEntries(artifact, ShaderCompileTarget::Forward, CodeTargetForDevice(*m_device)), world);
        sharedProgram = program;
    }
    auto next = std::make_shared<Prepared>();
    next->program = std::move(program);
    next->generation = binding.generation;
    next->shaderGuid = shaderGuid;
    next->shaderVersion = registry.GetAssetVersion(shaderGuid);
    auto values = std::make_shared<InxMaterial>(*material);
    PrepareUIMaterialValues(*values, artifact);
    next->values = values;
    if (next->program->uniformBytes) {
        std::vector<std::byte> bytes(next->program->uniformBytes);
        for (const auto &resource : next->program->resources) {
            if (resource.binding.type != rhi::BindingType::UniformBuffer)
                continue;
            MaterialUniformLayout(resource.value.fields).Write(bytes.data(), *values);
        }
        next->uniform = CreateUniformBuffer(*m_device, bytes.size(), bytes.data());
    }
    next->textures.reserve(next->program->textureNames.size());
    for (const auto &name : next->program->textureNames)
        next->textures.push_back({ResolveUIMaterialTextureGuid(*values, name), {}});
    const auto accepted = m_prepared.insert_or_assign(binding.materialGuid, std::move(next));
    return accepted.first->second;
}

bool RhiUIMaterialCache::PreparePipeline(Prepared &prepared, bool alwaysOnTop,
                                         const MaterialPassPipelineDescriptor &target)
{
    auto &program = *prepared.program;
    auto &pipeline = program.pipelines[target][alwaysOnTop ? 1 : 0];
    if (pipeline.handle.IsValid())
        return true;
    if (!pipeline.preparation.publish) {
        auto desc = DescribeUIRasterPipeline(target.RenderingSignature(), program.world, alwaysOnTop);
        program.shaders->Apply(desc);
        desc.pushConstantBytes = 0;
        desc.pushConstantStages = rhi::ShaderStage::None;
        pipeline.preparation = m_device->PrepareGraphicsPipeline(desc);
    }
    if (!pipeline.preparation.IsReady())
        return false;
    if (auto finished = std::exchange(pipeline.preparation, {}); finished.publish)
        pipeline.handle = finished.publish();
    if (!pipeline.handle.IsValid())
        throw UIShaderMaterialError("Failed to prepare reflected UI graphics pipeline");
    return true;
}

RhiUIMaterialCache::Material RhiUIMaterialCache::Capture(const UIShaderMaterialBinding &binding, bool world)
{
    auto prepared = Resolve(binding, world);
    Material updated;
    auto &scene = SceneManager::Instance();
    scene.ObservePresentationAsset(binding.materialGuid);
    scene.ObservePresentationAsset(prepared->shaderGuid);
    for (size_t index = 0; index < prepared->textures.size(); ++index) {
        const auto &field = prepared->textures[index];
        scene.ObservePresentationAsset(field.guid);
        auto texture =
            m_textures(field.guid, prepared->values->GetTextureSampler(prepared->program->textureNames[index]));
        if (!texture)
            return {};
        if (field.texture != texture) {
            if (!updated) {
                updated = std::make_shared<Prepared>(*prepared);
                updated->roots = {};
            }
            updated->textures[index].texture = std::move(texture);
        }
    }
    if (!updated)
        return prepared;
    m_prepared.insert_or_assign(binding.materialGuid, updated);
    return updated;
}

rhi::BindGroupHandle RhiUIMaterialCache::RootGroup(Prepared &prepared, rhi::BufferHandle constants, uint32_t rootOwner)
{
    auto &root = prepared.roots[rootOwner];
    if (root.buffer == constants && root.group)
        return root.group->handle;
    rhi::BindGroupDesc group;
    const auto &program = *prepared.program;
    group.layout = program.rootLayout;
    for (size_t index = 0; index < program.resources.size(); ++index) {
        const auto &resource = program.resources[index];
        const auto &binding = resource.binding;
        if (binding.type == rhi::BindingType::UniformBuffer) {
            group.buffers[group.bufferCount++] = {binding.binding, binding.type, prepared.uniform->GetBuffer(), 0,
                                                  prepared.uniform->GetByteSize()};
        } else {
            const auto &texture = prepared.textures[program.resourceTextures[index]].texture;
            group.textures[group.textureCount++] = {binding.binding, binding.type, texture->GetView(),
                                                    texture->GetSampler(), binding.depthRead};
        }
    }
    group.buffers[group.bufferCount++] = {rhi::RootConstantBinding, rhi::BindingType::UniformBuffer, constants, 0,
                                          program.rootBytes};
    root = {constants, std::make_shared<BindingGroup>(*m_device, group)};
    return root.group->handle;
}

void RhiUIMaterialCache::Bind(const rhi::GraphicsCommandEncoder &commands, Prepared &prepared, bool alwaysOnTop,
                              rhi::BufferHandle constants, uint32_t rootOwner, uint32_t dynamicOffset,
                              const MaterialPassPipelineDescriptor &target, rhi::BindGroupHandle texture)
{
    const auto pipeline = prepared.program->pipelines.at(target)[alwaysOnTop ? 1 : 0].handle;
    if (!pipeline.IsValid())
        throw std::logic_error("UI draw reached recording before its pipeline was ready");
    commands.BindPipeline(pipeline);
    commands.BindGroup(pipeline, 0, RootGroup(prepared, constants, rootOwner), dynamicOffset);
    commands.BindGroup(pipeline, 1, m_cameraGroup->handle);
    commands.BindGroup(pipeline, 2, m_globalsGroup->handle);
    commands.BindGroup(pipeline, 3, texture);
}

} // namespace infernux
