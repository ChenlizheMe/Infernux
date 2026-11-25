#include "ParticleGpuMigrator.h"
#include "ParticleComputePipeline.h"

#include <algorithm>
#include <limits>

namespace infernux::particle
{

namespace
{

uint32_t GroupCount(uint32_t count) noexcept
{
    return count == 0 ? 0 : 1 + (count - 1) / ParticleGpuMigrator::WorkgroupSize;
}

} // namespace

bool GpuParticleMigrationProgram::IsValid() const noexcept
{
    return IsCompiledParticleShaderValid(reset) && IsCompiledParticleShaderValid(migrate);
}

bool GpuParticleMigrationProgramStorage::Assign(const GpuParticleMigrationProgram &program)
{
    if (!program.IsValid())
        return false;
    reset = program.reset;
    migrate = program.migrate;
    return true;
}

bool GpuParticleMigrationProgramStorage::IsValid() const noexcept
{
    return View().IsValid();
}

GpuParticleMigrationProgram GpuParticleMigrationProgramStorage::View() const noexcept
{
    return {reset, migrate};
}

ParticleGpuMigrator::ParticleGpuMigrator() = default;

ParticleGpuMigrator::~ParticleGpuMigrator()
{
    Destroy();
}

bool ParticleGpuMigrator::Create(rhi::Device &device, const GpuParticleMigrationDesc &desc)
{
    Destroy();
    if (desc.sourceCapacity == 0 || desc.destinationCapacity == 0 || desc.sourceStride == 0 ||
        desc.destinationStride == 0 || desc.sourceStride % sizeof(uint32_t) != 0 ||
        desc.destinationStride % sizeof(uint32_t) != 0 ||
        desc.sourceCounterByteSize < ParticleGpuRuntime::BaseCounterWordCount * sizeof(uint32_t) ||
        !desc.sourceStates.IsValid() || !desc.sourceCounters.IsValid() || !desc.destinationStates.IsValid() ||
        !desc.destinationFreeList.IsValid() || !desc.destinationCounters.IsValid() ||
        !desc.destinationAliveIndices.IsValid() || !desc.destinationAliveControl.IsValid() ||
        desc.defaultStateWords.empty() || desc.defaultStateWords.size() != desc.destinationStride / sizeof(uint32_t) ||
        !desc.program.IsValid() || desc.copyRanges.size() > std::numeric_limits<uint32_t>::max())
        return false;

    const uint32_t sourceStrideWords = desc.sourceStride / sizeof(uint32_t);
    const uint32_t destinationStrideWords = desc.destinationStride / sizeof(uint32_t);
    for (const auto &range : desc.copyRanges) {
        if (range.wordCount == 0 || range.sourceOffsetWords < 2 || range.destinationOffsetWords < 2 ||
            range.sourceOffsetWords >= sourceStrideWords || range.destinationOffsetWords >= destinationStrideWords ||
            range.wordCount > sourceStrideWords - range.sourceOffsetWords ||
            range.wordCount > destinationStrideWords - range.destinationOffsetWords)
            return false;
    }

    m_device = &device;
    m_sourceStates = desc.sourceStates;
    m_sourceCounters = desc.sourceCounters;
    m_sourceCounterByteSize = desc.sourceCounterByteSize;
    m_destinationStates = desc.destinationStates;
    m_destinationFreeList = desc.destinationFreeList;
    m_destinationCounters = desc.destinationCounters;
    m_destinationAliveIndices = desc.destinationAliveIndices;
    m_destinationAliveControl = desc.destinationAliveControl;
    m_constants.sourceCapacity = desc.sourceCapacity;
    m_constants.destinationCapacity = desc.destinationCapacity;
    m_constants.sourceStrideWords = sourceStrideWords;
    m_constants.destinationStrideWords = destinationStrideWords;
    m_constants.copyRangeCount = static_cast<uint32_t>(desc.copyRanges.size());
    m_constants.invocationCount = std::max(desc.sourceCapacity, desc.destinationCapacity);

    rhi::BufferDesc upload;
    upload.usage = rhi::BufferUsageFlags::Storage;
    upload.memory = rhi::BufferMemory::Upload;
    upload.queueAccess = rhi::QueueAccessFlags::Graphics | rhi::QueueAccessFlags::Compute;
    upload.byteSize = std::max<size_t>(desc.copyRanges.size(), 1) * sizeof(GpuParticleMigrationRange);
    m_copyRanges = device.CreateBuffer(upload);
    upload.byteSize = desc.defaultStateWords.size() * sizeof(uint32_t);
    m_defaultState = device.CreateBuffer(upload);
    const GpuParticleMigrationRange emptyRange{};
    const void *copyRangeData = desc.copyRanges.empty() ? static_cast<const void *>(&emptyRange)
                                                        : static_cast<const void *>(desc.copyRanges.data());
    const size_t copyRangeBytes = std::max<size_t>(desc.copyRanges.size(), 1) * sizeof(GpuParticleMigrationRange);
    if (!m_copyRanges.IsValid() || !m_defaultState.IsValid() ||
        !device.WriteBuffer(m_copyRanges, 0, copyRangeData, copyRangeBytes) ||
        !device.WriteBuffer(m_defaultState, 0, desc.defaultStateWords.data(),
                            desc.defaultStateWords.size() * sizeof(uint32_t))) {
        Destroy();
        return false;
    }

    const std::array<CompiledParticleShader, 2> shaders = {desc.program.reset, desc.program.migrate};
    std::array<std::unique_ptr<ParticleComputePipeline> *, 2> pipelines = {&m_resetPipeline, &m_migratePipeline};
    for (size_t index = 0; index < shaders.size(); ++index) {
        auto program = std::make_unique<ParticleComputePipeline>(device, shaders[index], desc.programCache);
        auto bindings = ParticleBufferBindings({m_sourceStates, m_sourceCounters, m_destinationStates,
                                                m_destinationFreeList, m_destinationCounters, m_copyRanges,
                                                m_defaultState, m_destinationAliveIndices, m_destinationAliveControl});
        bindings[1].byteSize = m_sourceCounterByteSize;
        program->AddBindings(bindings);
        *pipelines[index] = std::move(program);
    }
    return true;
}

void ParticleGpuMigrator::Destroy() noexcept
{
    m_resetPipeline.reset();
    m_migratePipeline.reset();

    if (m_device) {
        m_device->Release(m_defaultState);
        m_device->Release(m_copyRanges);
    }
    m_device = nullptr;
    m_sourceStates = {};
    m_sourceCounters = {};
    m_sourceCounterByteSize = 0;
    m_destinationStates = {};
    m_destinationFreeList = {};
    m_destinationCounters = {};
    m_destinationAliveIndices = {};
    m_destinationAliveControl = {};
    m_copyRanges = {};
    m_defaultState = {};
    m_resetPipeline = {};
    m_migratePipeline = {};
    m_constants = {};
    m_resetRecorded = false;
    m_recorded = false;
}

bool ParticleGpuMigrator::IsValid() const noexcept
{
    return m_device && m_resetPipeline && m_migratePipeline;
}

void ParticleGpuMigrator::RecordReset(const rhi::ComputeCommandEncoder &encoder)
{
    if (!IsValid() || !encoder.IsValid() || m_recorded)
        return;
    m_resetPipeline->Bind(encoder, m_constants);
    encoder.Dispatch(1, 1, 1);
    m_resetRecorded = true;
}

void ParticleGpuMigrator::RecordMigrate(const rhi::ComputeCommandEncoder &encoder)
{
    if (!IsValid() || !encoder.IsValid() || !m_resetRecorded || m_recorded)
        return;
    m_migratePipeline->Bind(encoder, m_constants);
    encoder.Dispatch(GroupCount(m_constants.invocationCount), 1, 1);
    m_recorded = true;
}

} // namespace infernux::particle
