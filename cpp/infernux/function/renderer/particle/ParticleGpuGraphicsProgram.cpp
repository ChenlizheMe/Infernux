#include "ParticleGpuGraphicsProgram.h"

#include <function/renderer/rhi/RhiDevice.h>

#include <algorithm>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace infernux::particle
{
namespace
{

const ShaderTargetCode &DeviceTarget(const ShaderCompilation &compilation, ShaderCodeTarget target)
{
    const auto found = std::find_if(compilation.targets.begin(), compilation.targets.end(),
                                    [target](const auto &code) { return code.target == target; });
    if (found == compilation.targets.end())
        throw std::invalid_argument("Particle graphics program has no code for the selected device");
    return *found;
}

uint32_t EntryIndex(const ShaderTargetCode &program, std::string_view name)
{
    const auto found = std::find_if(program.entries.begin(), program.entries.end(),
                                    [name](const auto &entry) { return entry.name == name; });
    if (found == program.entries.end())
        throw std::invalid_argument("Particle graphics program has no compiled entry: " + std::string(name));
    return static_cast<uint32_t>(found - program.entries.begin());
}

uint8_t StateSignature(const GpuBillboardMaterialState &state)
{
    return static_cast<uint8_t>((state.blendEnabled ? 1u : 0u) | (state.depthTestEnabled ? 2u : 0u) |
                                (state.depthWriteEnabled ? 4u : 0u) | (state.premultipliedAlpha ? 8u : 0u));
}

GpuBillboardMaterialState PassState(ShaderCompileTarget target, const GpuBillboardMaterialState &surface)
{
    switch (target) {
    case ShaderCompileTarget::Forward:
    case ShaderCompileTarget::ForwardPlus:
        return surface;
    case ShaderCompileTarget::Depth:
    case ShaderCompileTarget::Shadow:
    case ShaderCompileTarget::Picking:
        return {3000, false, true, true, false};
    case ShaderCompileTarget::Motion:
        return {3000, false, true, false, false};
    default:
        throw std::invalid_argument("Particle output does not define the requested material pass");
    }
}

} // namespace

ParticleGpuGraphicsProgram::ParticleGpuGraphicsProgram(rhi::Device &device,
                                                       std::shared_ptr<const ShaderCompilation> geometry,
                                                       std::shared_ptr<const ShaderProgramArtifact> surface,
                                                       bool softParticles, rhi::CullMode cullMode)
    : m_device(device), m_geometry(std::move(geometry)), m_surface(std::move(surface)),
      m_softParticles(softParticles), m_cullMode(cullMode)
{
    const auto target = device.GetShaderSourceLanguage() == rhi::ShaderSourceLanguage::SpirV ? ShaderCodeTarget::SpirV
                                                                                             : ShaderCodeTarget::Wgsl;
    m_geometryTarget = &DeviceTarget(*m_geometry, target);
    m_surfaceTarget = &DeviceTarget(*m_surface->compilation, target);
}

std::shared_ptr<ParticleGpuGraphicsProgram>
ParticleGpuGraphicsProgram::Create(rhi::Device &device, std::shared_ptr<const ShaderCompilation> geometry,
                                   std::shared_ptr<const ShaderProgramArtifact> surface, bool softParticles,
                                   rhi::CullMode cullMode)
{
    if (!geometry || !surface || !surface->IsValid() || !surface->compilation ||
        surface->domain != ShaderProgramDomain::ParticleSprite)
        return {};
    auto program = std::shared_ptr<ParticleGpuGraphicsProgram>(
        new ParticleGpuGraphicsProgram(device, std::move(geometry), std::move(surface), softParticles, cullMode));
    return program->PrepareLayouts() ? program : nullptr;
}

bool ParticleGpuGraphicsProgram::PrepareLayouts()
{
    rhi::BindingLayoutDesc materialLayout;
    for (const auto &resource : m_surfaceTarget->resources) {
        if (resource.set == 0)
            materialLayout.entries.at(materialLayout.entryCount++) = resource.binding;
    }
    m_materialLayout = m_device.CreateBindingLayout(materialLayout);
    if (!m_materialLayout.IsValid())
        return false;

    const std::unordered_map<std::string, uint8_t> sources = {
        {"instances", 0},        {"render_indices", 1}, {"sorted_indices", 1},   {"mesh_vertices", 2},
        {"visible_segments", 2}, {"mesh_indices", 3},   {"source_arguments", 3},
    };
    rhi::BindingLayoutDesc geometryLayout;
    geometryLayout.entries[geometryLayout.entryCount++] = {0, rhi::BindingType::UniformBuffer,
                                                           rhi::ShaderStage::Vertex | rhi::ShaderStage::Fragment};
    for (const auto &resource : m_geometryTarget->resources) {
        if (resource.set != 2 || resource.binding.binding == 0)
            continue;
        const std::array<uint32_t, 2> key{resource.set, resource.binding.binding};
        const bool used = std::any_of(m_geometryTarget->entries.begin(), m_geometryTarget->entries.end(),
                                      [&](const auto &entry) {
                                          return entry.stage == rhi::ShaderStage::Vertex &&
                                                 std::find(entry.bindings.begin(), entry.bindings.end(), key) !=
                                                     entry.bindings.end();
                                      });
        if (used) {
            m_bufferSlots.push_back({resource.binding.binding, sources.at(resource.name)});
            geometryLayout.entries.at(geometryLayout.entryCount++) = resource.binding;
        }
    }
    m_geometryLayouts[0] = m_device.CreateBindingLayout(geometryLayout);
    if (!m_geometryLayouts[0].IsValid() || !m_softParticles)
        return m_geometryLayouts[0].IsValid();

    const std::array<std::array<std::string_view, 2>, 2> softEntries{{
        {"fragment_soft_depth", "fragment_forward_plus_soft_depth"},
        {"fragment_soft_color", "fragment_forward_plus_soft_color"},
    }};
    for (size_t index = 0; index < softEntries.size(); ++index) {
        const size_t kind = index + 1;
        auto softLayout = geometryLayout;
        for (const auto name : softEntries[index]) {
            const auto entry = std::find_if(m_surfaceTarget->entries.begin(), m_surfaceTarget->entries.end(),
                                            [name](const auto &value) { return value.name == name; });
            if (entry == m_surfaceTarget->entries.end())
                return false;
            for (const auto &key : entry->bindings) {
                if (key[0] != 2)
                    continue;
                const auto end = softLayout.entries.begin() + softLayout.entryCount;
                if (std::find_if(softLayout.entries.begin(), end,
                                 [&](const auto &value) { return value.binding == key[1]; }) != end)
                    continue;
                const auto resource =
                    std::find_if(m_surfaceTarget->resources.begin(), m_surfaceTarget->resources.end(),
                                  [&](const auto &value) {
                                      return value.set == key[0] && value.binding.binding == key[1];
                                  });
                if (resource == m_surfaceTarget->resources.end() ||
                    resource->binding.type != rhi::BindingType::SampledTexture || m_depthBindings[kind])
                    return false;
                auto &binding = softLayout.entries.at(softLayout.entryCount++);
                binding = resource->binding;
                if (kind == 2)
                    binding.sampleType = rhi::TextureSampleType::UnfilterableFloat;
                m_depthBindings[kind] = binding.binding;
            }
        }
        m_geometryLayouts[kind] = m_device.CreateBindingLayout(softLayout);
        if (!m_geometryLayouts[kind].IsValid())
            return false;
    }
    return true;
}

ParticleGpuGraphicsProgram::~ParticleGpuGraphicsProgram()
{
    // RHI release retains backend objects consumed by accepted submissions.
    // Keep stage entry names and modules alive through pipeline retirement.
    for (auto &pipeline : m_pipelines) {
        auto &job = pipeline.preparation.completion;
        if (job.IsValid() && !job.IsComplete()) {
            job.Cancel();
            JobSystem::Get().WaitPassiveCompletion(job);
        }
        m_device.Release(pipeline.handle);
    }
    m_pipelines.clear();
    for (const auto layout : m_geometryLayouts)
        m_device.Release(layout);
    m_device.Release(m_materialLayout);
}

bool ParticleGpuGraphicsProgram::CanCastShadows() const noexcept
{
    return m_surface->FindVariant(ShaderCompileTarget::Shadow) != nullptr;
}

rhi::GraphicsPipelineHandle ParticleGpuGraphicsProgram::Get(const MaterialPassPipelineDescriptor &pass,
                                                            const GpuBillboardMaterialState &materialState,
                                                            rhi::BindingLayoutHandle perViewLayout,
                                                            uint8_t softDepthKind)
{
    auto *pipeline = Acquire(pass, materialState, perViewLayout, softDepthKind, nullptr);
    return pipeline && Publish(*pipeline) ? pipeline->handle : rhi::GraphicsPipelineHandle{};
}

bool ParticleGpuGraphicsProgram::Prepare(const MaterialPassPipelineDescriptor &pass,
                                         const GpuBillboardMaterialState &materialState,
                                         rhi::BindingLayoutHandle perViewLayout, uint8_t softDepthKind,
                                         const rhi::GraphicsPipelinePreparer &prepare)
{
    auto *pipeline = Acquire(pass, materialState, perViewLayout, softDepthKind, &prepare);
    return !pipeline || Publish(*pipeline);
}

bool ParticleGpuGraphicsProgram::Publish(Pipeline &pipeline)
{
    auto &preparation = pipeline.preparation;
    if (preparation.completion.IsValid() && !preparation.completion.IsComplete())
        return false;
    if (preparation.publish) {
        auto publish = std::exchange(preparation.publish, {});
        preparation.completion = {};
        pipeline.handle = publish();
    }
    if (!pipeline.handle.IsValid())
        throw std::runtime_error("Particle graphics pipeline creation failed");
    return true;
}

ParticleGpuGraphicsProgram::Pipeline *
ParticleGpuGraphicsProgram::Acquire(const MaterialPassPipelineDescriptor &pass,
                                    const GpuBillboardMaterialState &materialState,
                                    rhi::BindingLayoutHandle perViewLayout, uint8_t softDepthKind,
                                    const rhi::GraphicsPipelinePreparer *prepare)
{
    const auto state = PassState(pass.target, materialState);
    const auto signature = StateSignature(state);
    const auto existing = std::find_if(m_pipelines.begin(), m_pipelines.end(), [&](const auto &pipeline) {
        return pipeline.pass == pass && pipeline.perViewLayout == perViewLayout &&
               pipeline.state == signature && pipeline.softDepthKind == softDepthKind;
    });
    if (existing != m_pipelines.end())
        return &*existing;

    const auto *variant = m_surface->FindPassCode(pass.target, m_surfaceTarget->target);
    if (!variant)
        return nullptr; // This material has not declared this optional pass.
    const char *vertex = pass.target == ShaderCompileTarget::Motion   ? "vertex_motion"
                         : pass.target == ShaderCompileTarget::Shadow ? "vertex_shadow"
                                                                      : "vertex_main";
    std::string fragment = variant->fragment->name;
    if (softDepthKind != 0) {
        if (pass.target == ShaderCompileTarget::Forward)
            fragment = "fragment";
        fragment += softDepthKind == 1 ? "_soft_depth" : "_soft_color";
    }
    const std::vector<ShaderStageSelection> entries = {
        {*m_geometryTarget, EntryIndex(*m_geometryTarget, vertex)},
        {*m_surfaceTarget, EntryIndex(*m_surfaceTarget, fragment)},
    };
    auto program = std::make_unique<DeviceShaderProgram>(
        m_device, entries,
        std::vector<rhi::BindingLayoutHandle>{m_materialLayout, perViewLayout, GeometryLayout(softDepthKind)});
    rhi::GraphicsPipelineDesc descriptor;
    program->Apply(descriptor);
    pass.ApplyRenderingContract(descriptor);
    descriptor.raster.cullMode = m_cullMode;
    descriptor.raster.frontFace = rhi::FrontFace::Clockwise;
    pass.ApplyRasterContract(descriptor);
    descriptor.depth.testEnabled = state.depthTestEnabled && pass.depthFormat != rhi::PixelFormat::Undefined;
    descriptor.depth.writeEnabled =
        state.depthWriteEnabled && !pass.depthReadOnly && pass.depthFormat != rhi::PixelFormat::Undefined;
    descriptor.samples = pass.samples;
    descriptor.colorTargetCount = static_cast<uint32_t>(pass.colorFormats.size());
    for (uint32_t index = 0; index < descriptor.colorTargetCount; ++index) {
        descriptor.colorTargets[index].format = pass.colorFormats[index];
        descriptor.colorTargets[index].blendEnabled = state.blendEnabled;
        descriptor.colorTargets[index].colorBlend.source =
            state.premultipliedAlpha ? rhi::BlendFactor::One : rhi::BlendFactor::SourceAlpha;
    }
    auto &pipeline = m_pipelines.emplace_back(
        Pipeline{pass, perViewLayout, signature, softDepthKind, std::move(program), {}, {}});
    if (prepare)
        pipeline.preparation = (*prepare)(descriptor);
    else
        pipeline.handle = m_device.CreateGraphicsPipeline(descriptor);
    return &pipeline;
}

std::shared_ptr<ParticleGpuGraphicsProgram>
ParticleGpuGraphicsProgramCache::Acquire(const std::shared_ptr<const ShaderCompilation> &geometry,
                                         const std::shared_ptr<const ShaderProgramArtifact> &surface,
                                         bool softParticles, rhi::CullMode cullMode)
{
    const auto existing = std::find_if(m_recent.begin(), m_recent.end(), [&](const auto &program) {
        return program->m_geometry == geometry && program->m_surface == surface &&
               program->m_softParticles == softParticles && program->m_cullMode == cullMode;
    });
    if (existing != m_recent.end()) {
        m_recent.splice(m_recent.begin(), m_recent, existing);
        return m_recent.front();
    }

    auto program = ParticleGpuGraphicsProgram::Create(m_device, geometry, surface, softParticles, cullMode);
    if (program) {
        constexpr size_t retainedPrograms = 64;
        m_recent.push_front(program);
        if (m_recent.size() > retainedPrograms)
            m_recent.pop_back();
    }
    return program;
}

} // namespace infernux::particle
