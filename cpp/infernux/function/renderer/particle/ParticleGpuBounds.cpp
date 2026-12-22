#include "ParticleGpuBounds.h"
#include "ParticleComputePipeline.h"

#include <algorithm>
#include <array>
#include <string>
#include <utility>

namespace infernux::particle
{

bool GpuParticleBoundsProgram::IsValid() const noexcept
{
    return IsCompiledParticleShaderValid(prepare) && IsCompiledParticleShaderValid(reset) &&
           IsCompiledParticleShaderValid(reduce);
}

bool GpuParticleBoundsProgramStorage::Assign(const GpuParticleBoundsProgram &program)
{
    if (!program.IsValid())
        return false;
    const std::array<CompiledParticleShader, 3> sources = {program.prepare, program.reset, program.reduce};
    std::array<CompiledParticleShader, 3> candidate;
    for (size_t index = 0; index < sources.size(); ++index)
        candidate[index] = sources[index];
    shaders = std::move(candidate);
    return true;
}

bool GpuParticleBoundsProgramStorage::IsValid() const noexcept
{
    return View().IsValid();
}

GpuParticleBoundsProgram GpuParticleBoundsProgramStorage::View() const noexcept
{
    return {
        shaders[0],
        shaders[1],
        shaders[2],
    };
}

ParticleGpuBounds::ParticleGpuBounds() = default;

ParticleGpuBounds::~ParticleGpuBounds()
{
    Destroy();
}

bool ParticleGpuBounds::Create(rhi::Device &device, const GpuParticleBoundsDesc &desc)
{
    Destroy();
    if (desc.capacity == 0 || !desc.visibility.IsValid() || !desc.sourceIndices.IsValid() ||
        !desc.sourceIndirectArguments.IsValid() || !desc.simulationControl.IsValid() || !desc.program.IsValid()) {
        return false;
    }

    m_device = &device;
    m_capacity = desc.capacity;
    m_visibility = desc.visibility;
    m_sourceIndices = desc.sourceIndices;
    m_sourceIndirectArguments = desc.sourceIndirectArguments;
    m_simulationControl = desc.simulationControl;
    const auto storage = rhi::BufferUsageFlags::Storage;
    const auto createSharedStorage = [&](uint64_t bytes, rhi::BufferUsageFlags usage) {
        rhi::BufferDesc bufferDesc;
        bufferDesc.byteSize = bytes;
        bufferDesc.usage = usage;
        // Prepare/Reset run inside GpuParticle/Simulation on the independent
        // compute family. A Graphics-only exclusive dispatch buffer hangs that
        // queue the first time Game-only preview creates a new emitter.
        bufferDesc.queueAccess = rhi::QueueAccessFlags::Graphics | rhi::QueueAccessFlags::Compute;
        return device.CreateBuffer(bufferDesc);
    };
    m_bounds = createSharedStorage(BoundsBufferBytes, storage | rhi::BufferUsageFlags::TransferSource);
    m_dispatchArguments = createSharedStorage(DispatchBufferBytes, storage | rhi::BufferUsageFlags::Indirect);
    if (!m_bounds.IsValid() || !m_dispatchArguments.IsValid()) {
        Destroy();
        return false;
    }

    const std::array<CompiledParticleShader, 3> shaders = {desc.program.prepare, desc.program.reset,
                                                           desc.program.reduce};
    std::array<std::unique_ptr<ParticleComputePipeline> *, 3> pipelines = {&m_preparePipeline, &m_resetPipeline,
                                                                           &m_reducePipeline};
    for (size_t index = 0; index < shaders.size(); ++index) {
        auto program = std::make_unique<ParticleComputePipeline>(device, shaders[index], desc.programCache);
        program->AddBindings(ParticleBufferBindings({m_visibility, m_sourceIndirectArguments, m_bounds,
                                                     m_dispatchArguments, m_simulationControl, m_sourceIndices}));
        *pipelines[index] = std::move(program);
    }
    return true;
}

void ParticleGpuBounds::Destroy() noexcept
{
    m_preparePipeline.reset();
    m_resetPipeline.reset();
    m_reducePipeline.reset();

    if (m_device) {
        m_device->Release(m_dispatchArguments);
        m_device->Release(m_bounds);
    }
    m_device = nullptr;
    m_capacity = 0;
    m_visibility = {};
    m_sourceIndices = {};
    m_sourceIndirectArguments = {};
    m_simulationControl = {};
    m_bounds = {};
    m_dispatchArguments = {};
    m_preparePipeline = {};
    m_resetPipeline = {};
    m_reducePipeline = {};
    m_controlPrepared = false;
    m_preparedPolicy = GpuParticleOffscreenPolicy::AlwaysSimulate;
    m_preparedForceSimulation = false;
}

bool ParticleGpuBounds::IsValid() const noexcept
{
    return m_device && m_preparePipeline && m_resetPipeline && m_reducePipeline;
}

void ParticleGpuBounds::RecordPrepare(const rhi::ComputeCommandEncoder &encoder, GpuParticleOffscreenPolicy policy,
                                      bool forceSimulation) const
{
    if (!IsValid() || !encoder.IsValid())
        return;
    if (m_controlPrepared && policy == GpuParticleOffscreenPolicy::AlwaysSimulate &&
        m_preparedPolicy == GpuParticleOffscreenPolicy::AlwaysSimulate && m_preparedForceSimulation == forceSimulation)
        return;
    GpuParticleBoundsConstants constants;
    constants.capacity = m_capacity;
    constants.offscreenPolicy = policy;
    constants.forceSimulation = forceSimulation ? 1u : 0u;
    Bind(encoder, *m_preparePipeline, constants);
    encoder.Dispatch(1, 1, 1);
    m_controlPrepared = true;
    m_preparedPolicy = policy;
    m_preparedForceSimulation = forceSimulation;
}

void ParticleGpuBounds::RecordReset(const rhi::ComputeCommandEncoder &encoder, GpuParticleBoundsMode mode,
                                    const std::array<float, 3> &manualLower,
                                    const std::array<float, 3> &manualUpper) const
{
    if (!IsValid() || !encoder.IsValid())
        return;
    GpuParticleBoundsConstants constants;
    constants.capacity = m_capacity;
    constants.boundsMode = mode;
    std::copy(manualLower.begin(), manualLower.end(), constants.manualLower.begin());
    std::copy(manualUpper.begin(), manualUpper.end(), constants.manualUpper.begin());
    Bind(encoder, *m_resetPipeline, constants);
    encoder.Dispatch(1, 1, 1);
}

void ParticleGpuBounds::RecordReduce(const rhi::ComputeCommandEncoder &encoder) const
{
    if (!IsValid() || !encoder.IsValid())
        return;
    GpuParticleBoundsConstants constants;
    constants.capacity = m_capacity;
    Bind(encoder, *m_reducePipeline, constants);
    encoder.DispatchIndirect(m_dispatchArguments);
}

void ParticleGpuBounds::Bind(const rhi::ComputeCommandEncoder &encoder, const ParticleComputePipeline &pipeline,
                             const GpuParticleBoundsConstants &constants) const
{
    pipeline.Bind(encoder, constants);
}

} // namespace infernux::particle
