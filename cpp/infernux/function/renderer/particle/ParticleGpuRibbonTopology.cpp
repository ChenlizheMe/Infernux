#include "ParticleGpuRibbonTopology.h"
#include "ParticleComputePipeline.h"

#include <algorithm>
#include <array>
#include <limits>
#include <string>

namespace infernux::particle
{

namespace
{

uint32_t DivideRoundUp(uint32_t value, uint32_t divisor) noexcept
{
    return value == 0 ? 0 : 1u + (value - 1u) / divisor;
}

} // namespace

bool GpuParticleRibbonProgram::IsValid() const noexcept
{
    return IsCompiledParticleShaderValid(reset) && IsCompiledParticleShaderValid(initialize) &&
           IsCompiledParticleShaderValid(histogram) && IsCompiledParticleShaderValid(scan) &&
           IsCompiledParticleShaderValid(scatter);
}

bool GpuParticleRibbonProgramStorage::Assign(const GpuParticleRibbonProgram &program)
{
    if (!program.IsValid())
        return false;
    const std::array<CompiledParticleShader, 5> sources = {program.reset, program.initialize, program.histogram,
                                                           program.scan, program.scatter};
    std::array<CompiledParticleShader, 5> candidate;
    for (size_t index = 0; index < sources.size(); ++index)
        candidate[index] = sources[index];
    shaders = std::move(candidate);
    return true;
}

bool GpuParticleRibbonProgramStorage::IsValid() const noexcept
{
    return View().IsValid();
}

GpuParticleRibbonProgram GpuParticleRibbonProgramStorage::View() const noexcept
{
    return {
        shaders[0], shaders[1], shaders[2], shaders[3], shaders[4],
    };
}

ParticleGpuRibbonTopology::ParticleGpuRibbonTopology() = default;

ParticleGpuRibbonTopology::~ParticleGpuRibbonTopology()
{
    Destroy();
}

bool ParticleGpuRibbonTopology::Create(rhi::Device &device, const GpuParticleRibbonDesc &desc)
{
    Destroy();
    if (desc.capacity == 0 || desc.capacity > std::numeric_limits<uint32_t>::max() / 6u || !desc.instances.IsValid() ||
        !desc.sourceIndices.IsValid() || !desc.sourceIndirectArguments.IsValid() || !desc.simulationControl.IsValid() ||
        !desc.program.IsValid())
        return false;

    m_device = &device;
    m_capacity = desc.capacity;
    m_blockCount = DivideRoundUp(desc.capacity, WorkgroupSize);
    m_instances = desc.instances;
    m_sourceIndices = desc.sourceIndices;
    m_sourceIndirectArguments = desc.sourceIndirectArguments;
    m_simulationControl = desc.simulationControl;

    const uint64_t elementBytes = static_cast<uint64_t>(m_capacity) * sizeof(uint32_t);
    const uint64_t blockBytes = static_cast<uint64_t>(m_blockCount) * Radix * sizeof(uint32_t);
    const auto storage = rhi::BufferUsageFlags::Storage;
    const auto storageIndirect = storage | rhi::BufferUsageFlags::Indirect;
    const auto createRenderExport = [&](uint64_t bytes, rhi::BufferUsageFlags usage) {
        rhi::BufferDesc bufferDesc;
        bufferDesc.byteSize = bytes;
        bufferDesc.usage = usage;
        bufferDesc.queueAccess = rhi::QueueAccessFlags::Graphics | rhi::QueueAccessFlags::Compute;
        return device.CreateBuffer(bufferDesc);
    };
    for (auto &buffer : m_indices)
        buffer = createRenderExport(elementBytes, storage);
    m_drawIndirectArguments = createRenderExport(16, storageIndirect);
    m_dispatchArguments = createRenderExport(12, storageIndirect);
    m_histograms = createRenderExport(blockBytes, storage);
    m_blockOffsets = createRenderExport(blockBytes, storage);
    m_globalOffsets = createRenderExport(Radix * sizeof(uint32_t), storage);
    if (!std::all_of(m_indices.begin(), m_indices.end(), [](auto value) { return value.IsValid(); }) ||
        !m_drawIndirectArguments.IsValid() || !m_dispatchArguments.IsValid() || !m_histograms.IsValid() ||
        !m_blockOffsets.IsValid() || !m_globalOffsets.IsValid()) {
        Destroy();
        return false;
    }

    const std::array<CompiledParticleShader, 5> shaders = {
        desc.program.reset, desc.program.initialize, desc.program.histogram, desc.program.scan, desc.program.scatter};
    std::array<std::unique_ptr<ParticleComputePipeline> *, 5> pipelines = {
        &m_resetPipeline, &m_initializePipeline, &m_histogramPipeline, &m_scanPipeline, &m_scatterPipeline};
    for (size_t index = 0; index < shaders.size(); ++index) {
        auto program = std::make_unique<ParticleComputePipeline>(device, shaders[index], desc.programCache);
        for (uint32_t pingPong = 0; pingPong < 2; ++pingPong) {
            const uint32_t output = 1u - pingPong;
            program->AddBindings(
                ParticleBufferBindings({m_instances, m_sourceIndices, m_sourceIndirectArguments, m_indices[pingPong],
                                        m_indices[output], m_histograms, m_blockOffsets, m_globalOffsets,
                                        m_dispatchArguments, m_drawIndirectArguments, m_simulationControl}));
        }
        *pipelines[index] = std::move(program);
    }
    return true;
}

void ParticleGpuRibbonTopology::Destroy() noexcept
{
    m_resetPipeline.reset();
    m_initializePipeline.reset();
    m_histogramPipeline.reset();
    m_scanPipeline.reset();
    m_scatterPipeline.reset();

    if (m_device) {
        m_device->Release(m_globalOffsets);
        m_device->Release(m_blockOffsets);
        m_device->Release(m_histograms);
        m_device->Release(m_dispatchArguments);
        m_device->Release(m_drawIndirectArguments);
        for (auto buffer : m_indices)
            m_device->Release(buffer);
    }
    m_device = nullptr;
    m_capacity = 0;
    m_blockCount = 0;
    m_instances = {};
    m_sourceIndices = {};
    m_sourceIndirectArguments = {};
    m_simulationControl = {};
    m_indices.fill({});
    m_drawIndirectArguments = {};
    m_dispatchArguments = {};
    m_histograms = {};
    m_blockOffsets = {};
    m_globalOffsets = {};
    m_resetPipeline = {};
    m_initializePipeline = {};
    m_histogramPipeline = {};
    m_scanPipeline = {};
    m_scatterPipeline = {};
}

bool ParticleGpuRibbonTopology::IsValid() const noexcept
{
    return m_device && m_resetPipeline && m_initializePipeline && m_histogramPipeline && m_scanPipeline &&
           m_scatterPipeline;
}

GpuParticleRibbonConstants ParticleGpuRibbonTopology::Constants(uint32_t passIndex) const noexcept
{
    GpuParticleRibbonConstants constants;
    constants.capacity = m_capacity;
    constants.blockCount = m_blockCount;
    const uint32_t keyPass = std::min(passIndex / PassesPerKey, KeyCount - 1u);
    constants.keyField = (KeyCount - 1u) - keyPass;
    constants.digitShift = (passIndex % PassesPerKey) * 4u;
    return constants;
}

void ParticleGpuRibbonTopology::RecordReset(const rhi::ComputeCommandEncoder &encoder) const
{
    if (!IsValid() || !encoder.IsValid())
        return;
    RecordDirect(encoder, *m_resetPipeline, 0u, Constants(), 1);
}

void ParticleGpuRibbonTopology::RecordInitialize(const rhi::ComputeCommandEncoder &encoder) const
{
    if (!IsValid() || !encoder.IsValid())
        return;
    RecordIndirect(encoder, *m_initializePipeline, 0u, Constants());
}

void ParticleGpuRibbonTopology::RecordHistogram(const rhi::ComputeCommandEncoder &encoder, uint32_t passIndex) const
{
    if (!IsValid() || !encoder.IsValid())
        return;
    RecordIndirect(encoder, *m_histogramPipeline, passIndex % 2u, Constants(passIndex));
}

void ParticleGpuRibbonTopology::RecordScan(const rhi::ComputeCommandEncoder &encoder, uint32_t passIndex) const
{
    if (!IsValid() || !encoder.IsValid())
        return;
    RecordDirect(encoder, *m_scanPipeline, passIndex % 2u, Constants(passIndex), 1);
}

void ParticleGpuRibbonTopology::RecordScatter(const rhi::ComputeCommandEncoder &encoder, uint32_t passIndex) const
{
    if (!IsValid() || !encoder.IsValid())
        return;
    RecordIndirect(encoder, *m_scatterPipeline, passIndex % 2u, Constants(passIndex));
}

void ParticleGpuRibbonTopology::RecordDirect(const rhi::ComputeCommandEncoder &encoder,
                                             const ParticleComputePipeline &pipeline, uint32_t variant,
                                             const GpuParticleRibbonConstants &constants, uint32_t groups) const
{
    pipeline.Bind(encoder, constants, variant);
    encoder.Dispatch(groups, 1, 1);
}

void ParticleGpuRibbonTopology::RecordIndirect(const rhi::ComputeCommandEncoder &encoder,
                                               const ParticleComputePipeline &pipeline, uint32_t variant,
                                               const GpuParticleRibbonConstants &constants) const
{
    pipeline.Bind(encoder, constants, variant);
    encoder.DispatchIndirect(m_dispatchArguments);
}

} // namespace infernux::particle
