#include "ParticleGpuCuller.h"
#include "ParticleComputePipeline.h"

#include <array>
#include <string>

namespace infernux::particle
{

bool GpuParticleCullProgram::IsValid() const noexcept
{
    return IsCompiledParticleShaderValid(reset) && IsCompiledParticleShaderValid(cull) &&
           IsCompiledParticleShaderValid(finalize);
}

bool GpuParticleCullProgramStorage::Assign(const GpuParticleCullProgram &program)
{
    if (!program.IsValid())
        return false;
    const std::array<CompiledParticleShader, 3> sources = {program.reset, program.cull, program.finalize};
    std::array<CompiledParticleShader, 3> candidate;
    for (size_t index = 0; index < sources.size(); ++index)
        candidate[index] = sources[index];
    shaders = std::move(candidate);
    return true;
}

bool GpuParticleCullProgramStorage::IsValid() const noexcept
{
    return View().IsValid();
}

GpuParticleCullProgram GpuParticleCullProgramStorage::View() const noexcept
{
    return {
        shaders[0],
        shaders[1],
        shaders[2],
    };
}

ParticleGpuCuller::ParticleGpuCuller() = default;

ParticleGpuCuller::~ParticleGpuCuller()
{
    Destroy();
}

bool ParticleGpuCuller::Create(rhi::Device &device, const GpuParticleCullerDesc &desc)
{
    Destroy();
    if (desc.capacity == 0 || desc.vertexCount == 0 || !desc.visibility.IsValid() || !desc.ribbonInstances.IsValid() ||
        !desc.sourceIndirectArguments.IsValid() || !desc.sourceIndices.IsValid() || !desc.bounds.IsValid() ||
        !desc.simulationControl.IsValid() || !desc.program.IsValid()) {
        return false;
    }

    m_device = &device;
    m_capacity = desc.capacity;
    m_vertexCount = desc.vertexCount;
    m_visibility = desc.visibility;
    m_ribbonInstances = desc.ribbonInstances;
    m_sourceIndirectArguments = desc.sourceIndirectArguments;
    m_sourceIndices = desc.sourceIndices;
    m_bounds = desc.bounds;
    m_simulationControl = desc.simulationControl;
    m_mode = desc.mode;
    const auto storage = rhi::BufferUsageFlags::Storage;
    const auto createSharedStorage = [&](uint64_t bytes, rhi::BufferUsageFlags usage) {
        rhi::BufferDesc bufferDesc;
        bufferDesc.byteSize = bytes;
        bufferDesc.usage = usage;
        bufferDesc.queueAccess = rhi::QueueAccessFlags::Graphics | rhi::QueueAccessFlags::Compute;
        return device.CreateBuffer(bufferDesc);
    };
    m_visibleIndices = createSharedStorage(static_cast<uint64_t>(desc.capacity) * sizeof(uint32_t), storage);
    m_drawIndirectArguments =
        createSharedStorage(16, storage | rhi::BufferUsageFlags::Indirect | rhi::BufferUsageFlags::TransferSource);
    m_sortDispatchArguments =
        createSharedStorage(sizeof(GpuParticleCullDispatchState),
                            storage | rhi::BufferUsageFlags::Indirect | rhi::BufferUsageFlags::TransferSource);
    if (!m_visibleIndices.IsValid() || !m_drawIndirectArguments.IsValid() || !m_sortDispatchArguments.IsValid()) {
        Destroy();
        return false;
    }

    const std::array<CompiledParticleShader, 3> shaders = {desc.program.reset, desc.program.cull,
                                                           desc.program.finalize};
    std::array<std::unique_ptr<ParticleComputePipeline> *, 3> pipelines = {&m_resetPipeline, &m_cullPipeline,
                                                                           &m_finalizePipeline};
    for (size_t index = 0; index < shaders.size(); ++index) {
        auto program = std::make_unique<ParticleComputePipeline>(device, shaders[index], desc.programCache);
        program->AddBindings(ParticleBufferBindings({m_visibility, m_sourceIndirectArguments, m_visibleIndices,
                                                     m_drawIndirectArguments, m_sortDispatchArguments, m_bounds,
                                                     m_simulationControl, m_sourceIndices, m_ribbonInstances}));
        *pipelines[index] = std::move(program);
    }
    return true;
}

void ParticleGpuCuller::Destroy() noexcept
{
    m_resetPipeline.reset();
    m_cullPipeline.reset();
    m_finalizePipeline.reset();

    if (m_device) {
        m_device->Release(m_sortDispatchArguments);
        m_device->Release(m_drawIndirectArguments);
        m_device->Release(m_visibleIndices);
    }
    m_device = nullptr;
    m_capacity = 0;
    m_vertexCount = 0;
    m_visibility = {};
    m_ribbonInstances = {};
    m_sourceIndirectArguments = {};
    m_sourceIndices = {};
    m_bounds = {};
    m_simulationControl = {};
    m_mode = GpuParticleCullMode::Instances;
    m_visibleIndices = {};
    m_drawIndirectArguments = {};
    m_sortDispatchArguments = {};
    m_resetPipeline = {};
    m_cullPipeline = {};
    m_finalizePipeline = {};
}

bool ParticleGpuCuller::IsValid() const noexcept
{
    return m_device && m_resetPipeline && m_cullPipeline && m_finalizePipeline;
}

void ParticleGpuCuller::RecordReset(const rhi::ComputeCommandEncoder &encoder,
                                    const std::array<float, PlaneCount * 4> &frustumPlanes, bool viewEnabled) const
{
    if (!IsValid() || !encoder.IsValid())
        return;
    GpuParticleCullConstants constants;
    constants.frustumPlanes = frustumPlanes;
    constants.capacity = m_capacity;
    constants.vertexCount = m_vertexCount;
    constants.mode = m_mode;
    constants.viewEnabled = viewEnabled ? 1u : 0u;
    Record(encoder, *m_resetPipeline, constants, 1);
}

void ParticleGpuCuller::RecordCull(const rhi::ComputeCommandEncoder &encoder,
                                   const std::array<float, PlaneCount * 4> &frustumPlanes) const
{
    if (!IsValid() || !encoder.IsValid())
        return;
    GpuParticleCullConstants constants;
    constants.frustumPlanes = frustumPlanes;
    constants.capacity = m_capacity;
    constants.vertexCount = m_vertexCount;
    constants.mode = m_mode;
    m_cullPipeline->Bind(encoder, constants);
    encoder.DispatchIndirect(m_sortDispatchArguments);
}

void ParticleGpuCuller::RecordFinalize(const rhi::ComputeCommandEncoder &encoder) const
{
    if (!IsValid() || !encoder.IsValid())
        return;
    GpuParticleCullConstants constants;
    constants.capacity = m_capacity;
    constants.vertexCount = m_vertexCount;
    constants.mode = m_mode;
    Record(encoder, *m_finalizePipeline, constants, 1);
}

void ParticleGpuCuller::Record(const rhi::ComputeCommandEncoder &encoder, const ParticleComputePipeline &pipeline,
                               const GpuParticleCullConstants &constants, uint32_t groups) const
{
    pipeline.Bind(encoder, constants);
    encoder.Dispatch(groups, 1, 1);
}

} // namespace infernux::particle
