#include "ParticleComputePipeline.h"
#include "ParticleComputePreflight.h"
#include "ParticleGpuCuller.h"
#include "ParticleGpuRibbonTopology.h"
#include "ParticleGpuSorter.h"

#include <function/renderer/shader/ShaderTargetArchive.h>

#include <string_view>
#include <tuple>

namespace infernux::particle
{
namespace
{

auto BindingKey(const rhi::BindingLayoutEntry &entry)
{
    return std::tie(entry.binding, entry.type, entry.visibility, entry.count, entry.depthRead, entry.readOnlyStorage,
                    entry.viewDimension, entry.sampleType, entry.multisampled, entry.storageFormat, entry.storageAccess,
                    entry.samplerType, entry.minBufferBindingSize);
}

bool SameComputeCode(const ShaderTargetCode &left, const ShaderTargetCode &right)
{
    const auto &a = left.entries.front();
    const auto &b = right.entries.front();
    return left.target == right.target && a.name == b.name && a.stage == b.stage &&
           a.sampleRateShading == b.sampleRateShading && a.rootConstants == b.rootConstants &&
           a.bindings == b.bindings && a.code == b.code &&
           std::equal(left.resources.begin(), left.resources.end(), right.resources.begin(), right.resources.end(),
                      [](const auto &x, const auto &y) {
                          return x.name == y.name && x.set == y.set && BindingKey(x.binding) == BindingKey(y.binding) &&
                                 x.elementStride == y.elementStride && x.value == y.value;
                      });
}

} // namespace

ParticleComputeProgram::ParticleComputeProgram(rhi::Device &owner, const ShaderTargetCode &code,
                                               const std::vector<rhi::BindingLayoutHandle> &publishedLayouts,
                                               bool prepare)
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
    if (prepare) {
        m_preparation.emplace(device, description);
    } else {
        pipeline = device.CreateComputePipeline(description);
        if (!pipeline.IsValid())
            throw std::runtime_error("Particle compute pipeline creation failed for " + name);
    }
}

ParticleComputeProgram::~ParticleComputeProgram()
{
    if (!m_preparation)
        device.Release(pipeline);
}

bool ParticleComputeProgram::TryPublish(bool wait)
{
    if (pipeline.IsValid())
        return true;
    if (wait)
        m_preparation->WaitUntilReady();
    if (!m_preparation->TryPublish())
        return false;
    pipeline = m_preparation->Handle();
    return true;
}

ShaderTargetCode DecodeParticleComputeStage(std::string_view archive, ShaderCodeTarget expectedTarget,
                                            const char *stage)
{
    auto target = DecodeShaderTarget(archive);
    if (target.target != expectedTarget || target.entries.size() != 1 ||
        target.entries.front().stage != rhi::ShaderStage::Compute || target.entries.front().code.empty())
        throw std::invalid_argument(std::string("Invalid particle compute stage archive: ") + stage);
    return target;
}

std::shared_ptr<const ParticleComputeProgram>
ParticleComputeProgramCache::Acquire(const ShaderTargetCode &code,
                                     const std::vector<rhi::BindingLayoutHandle> &publishedLayouts)
{
    auto program = GetProgram(code, publishedLayouts, false);
    if (!program->TryPublish())
        throw std::logic_error("Particle compute stage acquired before preparation completed");
    return program;
}

std::shared_ptr<const ParticleComputeProgram> ParticleComputeProgramCache::Acquire(const CompiledParticleShader &code)
{
    const auto &program = GetProgram(code, false);
    if (!program->TryPublish())
        throw std::logic_error("Particle compute stage acquired before preparation completed");
    return program;
}

bool ParticleComputeProgramCache::Prepare(const CompiledParticleShader &code, bool wait)
{
    return GetProgram(code, true)->TryPublish(wait);
}

bool ParticleComputeProgramCache::Prepare(const ShaderTargetCode &code,
                                          const std::vector<rhi::BindingLayoutHandle> &publishedLayouts, bool wait)
{
    return GetProgram(code, publishedLayouts, true)->TryPublish(wait);
}

const std::shared_ptr<ParticleComputeProgram> &ParticleComputeProgramCache::GetProgram(
    const CompiledParticleShader &code, bool prepare)
{
    const auto existing = m_programs.find(code);
    if (existing != m_programs.end())
        return existing->second;
    auto program = std::make_shared<ParticleComputeProgram>(m_device, *code,
                                                            std::vector<rhi::BindingLayoutHandle>{}, prepare);
    return m_programs.emplace(code, std::move(program)).first->second;
}

std::shared_ptr<ParticleComputeProgram> ParticleComputeProgramCache::GetProgram(
    const ShaderTargetCode &code, const std::vector<rhi::BindingLayoutHandle> &publishedLayouts, bool prepare)
{
    const auto &binary = code.entries.front().code;
    const auto hash = std::hash<std::string_view>{}({binary.data(), binary.size()});
    const auto [first, last] = m_reflected.equal_range(hash);
    for (auto it = first; it != last; ++it) {
        auto &entry = it->second;
        if (entry.layouts == publishedLayouts && SameComputeCode(entry.code, code)) {
            entry.lastUse = ++m_sequence;
            return entry.program;
        }
    }

    auto program = std::make_shared<ParticleComputeProgram>(m_device, code, publishedLayouts, prepare);
    m_reflected.emplace(hash, ReflectedProgram{code, publishedLayouts, program, ++m_sequence});
    return program;
}

void ParticleComputeProgramCache::Prune()
{
    // A single graph transaction can prepare more than the retention target.
    // Trim only after its emitters have acquired the programs they need.
    constexpr size_t retainedProgramCount = 256;
    if (m_reflected.size() <= retainedProgramCount)
        return;
    std::vector<decltype(m_reflected)::iterator> unused;
    for (auto it = m_reflected.begin(); it != m_reflected.end(); ++it) {
        if (it->second.program.use_count() == 1 && it->second.program->pipeline.IsValid())
            unused.push_back(it);
    }
    std::sort(unused.begin(), unused.end(), [](const auto &a, const auto &b) {
        return a->second.lastUse < b->second.lastUse;
    });
    const auto removeCount = std::min(unused.size(), m_reflected.size() - retainedProgramCount);
    for (size_t index = 0; index < removeCount; ++index)
        m_reflected.erase(unused[index]);
}

rhi::BindingLayoutHandle ParticleComputeProgramCache::AcquireStorageLayout(uint32_t bindingCount)
{
    auto &layout = m_storageLayouts.at(bindingCount);
    if (!layout.IsValid()) {
        rhi::BindingLayoutDesc description;
        description.entryCount = bindingCount;
        for (uint32_t binding = 0; binding < bindingCount; ++binding)
            description.entries[binding] = {binding, rhi::BindingType::StorageBuffer, rhi::ShaderStage::Compute, 1};
        layout = m_device.CreateBindingLayout(description);
    }
    return layout;
}

ParticleComputeProgramCache::~ParticleComputeProgramCache()
{
    m_reflected.clear();
    for (const auto layout : m_storageLayouts)
        m_device.Release(layout);
}

bool PrepareParticleEmitterCompute(ParticleComputeProgramCache &cache, const GpuParticleEmitterProgram &program,
                                   const ParticleBuiltinComputePrograms &builtins, bool usesGraphSpawnLayout,
                                   bool supportsFusedUpdate, bool wait)
{
    bool ready = true;
    const auto prepareBuiltins = [&](const auto &shaders) {
        for (const auto &shader : shaders)
            ready &= cache.Prepare(shader, wait);
    };
    prepareBuiltins(builtins.spawn.shaders);
    prepareBuiltins(builtins.bounds.shaders);
    if (program.preserveState && program.migration)
        prepareBuiltins(std::array{builtins.migration.reset, builtins.migration.migrate});
    if (!program.outputs.empty() && builtins.cull)
        prepareBuiltins(builtins.cull->shaders);
    const bool hasRibbon = std::any_of(program.outputs.begin(), program.outputs.end(), [](const auto &output) {
        return output.type == GpuParticleOutputType::Ribbon;
    });
    if (hasRibbon && builtins.ribbon)
        prepareBuiltins(builtins.ribbon->shaders);
    const bool usesSorting = std::any_of(program.outputs.begin(), program.outputs.end(), [](const auto &output) {
        return output.type != GpuParticleOutputType::Ribbon && output.semantics.sortMode != ParticleSortMode::None;
    });
    if (usesSorting && builtins.sort)
        prepareBuiltins(builtins.sort->shaders);

    const bool continuation = program.continuationCapacity > 0;
    const bool collision = program.collisionEnabled;
    const auto layout = [&](bool enabled, uint32_t bindings) {
        return enabled ? cache.AcquireStorageLayout(bindings) : rhi::BindingLayoutHandle{};
    };
    const auto layouts = ParticleSimulationLayouts(layout(usesGraphSpawnLayout, ParticleSpawnBindingCount),
                                                   layout(continuation, ParticleContinuationBindingCount),
                                                   layout(collision, ParticleCollisionSceneBindingCount),
                                                   layout(collision, ParticleContactBindingCount));
    const auto &targets = *program.shaderTargets;
    for (size_t index = 0; index < targets.size(); ++index) {
        if (static_cast<GpuKernelStage>(index) != GpuKernelStage::UpdateRenderingFused || supportsFusedUpdate)
            ready &= cache.Prepare(targets[index], layouts, wait);
    }
    if (continuation) {
        const auto &stages = program.continuationProgram;
        ready &= cache.Prepare(*stages.prepare, {}, wait);
        ready &= cache.Prepare(*stages.classify, {}, wait);
        ready &= cache.Prepare(*stages.dispatch, layouts, wait);
    }
    return ready;
}

} // namespace infernux::particle
