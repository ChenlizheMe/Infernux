#include "ParticleGpuSorter.h"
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

bool GpuParticleSortProgram::IsValid() const noexcept
{
    return IsCompiledParticleShaderValid(small) && IsCompiledParticleShaderValid(generate) &&
           IsCompiledParticleShaderValid(histogram) && IsCompiledParticleShaderValid(scan) &&
           IsCompiledParticleShaderValid(scatter);
}

bool GpuParticleSortProgramStorage::Assign(const GpuParticleSortProgram &program)
{
    if (!program.IsValid())
        return false;
    const std::array<CompiledParticleShader, 5> sources = {program.small, program.generate, program.histogram,
                                                           program.scan, program.scatter};
    std::array<CompiledParticleShader, 5> candidate;
    for (size_t index = 0; index < sources.size(); ++index)
        candidate[index] = sources[index];
    shaders = std::move(candidate);
    return true;
}

bool GpuParticleSortProgramStorage::IsValid() const noexcept
{
    return View().IsValid();
}

GpuParticleSortProgram GpuParticleSortProgramStorage::View() const noexcept
{
    return {
        shaders[0], shaders[1], shaders[2], shaders[3], shaders[4],
    };
}

ParticleGpuSorter::ParticleGpuSorter() = default;

ParticleGpuSorter::~ParticleGpuSorter()
{
    Destroy();
}

bool ParticleGpuSorter::Create(rhi::Device &device, const GpuParticleSorterDesc &desc)
{
    Destroy();
    if (desc.capacity == 0 || !desc.visibility.IsValid() || !desc.indirectArguments.IsValid() ||
        !desc.sourceIndices.IsValid() || !desc.dispatchArguments.IsValid() || !desc.program.IsValid())
        return false;

    const uint64_t elementBytes = static_cast<uint64_t>(desc.capacity) * sizeof(uint32_t);
    const uint64_t keyBytes = static_cast<uint64_t>(desc.capacity) * PackedKeyStride;
    const uint32_t blockCount = DivideRoundUp(desc.capacity, WorkgroupSize);
    if (blockCount == 0 || blockCount > std::numeric_limits<uint32_t>::max() / Radix)
        return false;
    const uint64_t blockBytes = static_cast<uint64_t>(blockCount) * Radix * sizeof(uint32_t);
    const auto storage = rhi::BufferUsageFlags::Storage;
    const auto createSharedStorage = [&](uint64_t bytes) {
        rhi::BufferDesc bufferDesc;
        bufferDesc.byteSize = bytes;
        bufferDesc.usage = storage;
        bufferDesc.queueAccess = rhi::QueueAccessFlags::Graphics | rhi::QueueAccessFlags::Compute;
        return device.CreateBuffer(bufferDesc);
    };

    m_device = &device;
    m_capacity = desc.capacity;
    m_blockCount = blockCount;
    m_visibility = desc.visibility;
    m_indirectArguments = desc.indirectArguments;
    m_sourceIndices = desc.sourceIndices;
    m_dispatchArguments = desc.dispatchArguments;
    for (auto &buffer : m_keys)
        buffer = createSharedStorage(keyBytes);
    for (auto &buffer : m_indices)
        buffer = createSharedStorage(elementBytes);
    m_histograms = createSharedStorage(blockBytes);
    m_blockOffsets = createSharedStorage(blockBytes);
    m_globalOffsets = createSharedStorage(Radix * sizeof(uint32_t));
    if (!std::all_of(m_keys.begin(), m_keys.end(), [](auto value) { return value.IsValid(); }) ||
        !std::all_of(m_indices.begin(), m_indices.end(), [](auto value) { return value.IsValid(); }) ||
        !m_histograms.IsValid() || !m_blockOffsets.IsValid() || !m_globalOffsets.IsValid()) {
        Destroy();
        return false;
    }

    const std::array<CompiledParticleShader, 5> shaders = {
        desc.program.small, desc.program.generate, desc.program.histogram, desc.program.scan, desc.program.scatter};
    std::array<std::unique_ptr<ParticleComputePipeline> *, 5> pipelines = {
        &m_smallPipeline, &m_generatePipeline, &m_histogramPipeline, &m_scanPipeline, &m_scatterPipeline};
    for (size_t index = 0; index < shaders.size(); ++index) {
        auto program = std::make_unique<ParticleComputePipeline>(device, shaders[index], desc.programCache);
        for (uint32_t pingPong = 0; pingPong < 2; ++pingPong) {
            const uint32_t output = 1u - pingPong;
            program->AddBindings(
                ParticleBufferBindings({m_visibility, m_indirectArguments, m_keys[pingPong], m_indices[pingPong],
                                        m_keys[output], m_indices[output], m_histograms, m_blockOffsets,
                                        m_globalOffsets, m_sourceIndices, m_dispatchArguments}));
        }
        *pipelines[index] = std::move(program);
    }
    return true;
}

void ParticleGpuSorter::Destroy() noexcept
{
    m_smallPipeline.reset();
    m_generatePipeline.reset();
    m_histogramPipeline.reset();
    m_scanPipeline.reset();
    m_scatterPipeline.reset();

    if (m_device) {
        m_device->Release(m_globalOffsets);
        m_device->Release(m_blockOffsets);
        m_device->Release(m_histograms);
        for (auto buffer : m_indices)
            m_device->Release(buffer);
        for (auto buffer : m_keys)
            m_device->Release(buffer);
    }
    m_device = nullptr;
    m_capacity = 0;
    m_blockCount = 0;
    m_visibility = {};
    m_indirectArguments = {};
    m_sourceIndices = {};
    m_dispatchArguments = {};
    m_keys.fill({});
    m_indices.fill({});
    m_histograms = {};
    m_blockOffsets = {};
    m_globalOffsets = {};
    m_smallPipeline = {};
    m_generatePipeline = {};
    m_histogramPipeline = {};
    m_scanPipeline = {};
    m_scatterPipeline = {};
}

bool ParticleGpuSorter::IsValid() const noexcept
{
    return m_device && m_smallPipeline && m_generatePipeline && m_histogramPipeline && m_scanPipeline &&
           m_scatterPipeline;
}

GpuParticleSortConstants ParticleGpuSorter::Constants(uint32_t passIndex) const noexcept
{
    GpuParticleSortConstants constants;
    constants.capacity = m_capacity;
    constants.blockCount = m_blockCount;
    constants.digitShift = (passIndex % PassCount) * 4u;
    return constants;
}

void ParticleGpuSorter::RecordSmall(const rhi::ComputeCommandEncoder &encoder, const std::array<float, 16> &view,
                                    ParticleSortMode mode) const
{
    if (!IsValid() || !encoder.IsValid())
        return;
    auto constants = Constants();
    constants.view = view;
    constants.descending = mode == ParticleSortMode::BackToFront ? 1u : 0u;
    RecordDirect(encoder, *m_smallPipeline, 0u, constants, 1);
}

void ParticleGpuSorter::RecordGenerate(const rhi::ComputeCommandEncoder &encoder, const std::array<float, 16> &view,
                                       ParticleSortMode mode) const
{
    if (!IsValid() || !encoder.IsValid())
        return;
    auto constants = Constants();
    constants.view = view;
    constants.descending = mode == ParticleSortMode::BackToFront ? 1u : 0u;
    RecordIndirect(encoder, *m_generatePipeline, 0u, constants);
}

void ParticleGpuSorter::RecordHistogram(const rhi::ComputeCommandEncoder &encoder, uint32_t passIndex) const
{
    if (!IsValid() || !encoder.IsValid())
        return;
    const auto constants = Constants(passIndex);
    RecordIndirect(encoder, *m_histogramPipeline, passIndex % 2u, constants);
}

void ParticleGpuSorter::RecordScan(const rhi::ComputeCommandEncoder &encoder, uint32_t passIndex) const
{
    if (!IsValid() || !encoder.IsValid())
        return;
    const auto constants = Constants(passIndex);
    RecordDirect(encoder, *m_scanPipeline, passIndex % 2u, constants, 1);
}

void ParticleGpuSorter::RecordScatter(const rhi::ComputeCommandEncoder &encoder, uint32_t passIndex) const
{
    if (!IsValid() || !encoder.IsValid())
        return;
    const auto constants = Constants(passIndex);
    RecordIndirect(encoder, *m_scatterPipeline, passIndex % 2u, constants);
}

void ParticleGpuSorter::RecordDirect(const rhi::ComputeCommandEncoder &encoder, const ParticleComputePipeline &pipeline,
                                     uint32_t variant, const GpuParticleSortConstants &constants, uint32_t groups) const
{
    pipeline.Bind(encoder, constants, variant);
    encoder.Dispatch(groups, 1, 1);
}

void ParticleGpuSorter::RecordIndirect(const rhi::ComputeCommandEncoder &encoder,
                                       const ParticleComputePipeline &pipeline, uint32_t variant,
                                       const GpuParticleSortConstants &constants) const
{
    pipeline.Bind(encoder, constants, variant);
    encoder.DispatchIndirect(m_dispatchArguments);
}

} // namespace infernux::particle
