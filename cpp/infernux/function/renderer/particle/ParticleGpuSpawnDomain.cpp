#include "ParticleGpuSpawnDomain.h"
#include "ParticleComputePipeline.h"

#include <algorithm>
#include <limits>

namespace infernux::particle
{

ParticleGpuGraphSpawnDomain::ParticleGpuGraphSpawnDomain() = default;

ParticleGpuGraphSpawnDomain::~ParticleGpuGraphSpawnDomain()
{
    Destroy();
}

bool ParticleGpuGraphSpawnDomain::Create(rhi::Device &device, uint64_t graphInstanceId, uint32_t slotCount,
                                         const GpuParticleSpawnProgram &program,
                                         const std::vector<uint32_t> &parameterWords,
                                         ParticleComputeProgramCache *programCache)
{
    Destroy();
    const auto &capabilities = device.GetCapabilities();
    const auto alignment = capabilities.limits.minStorageBufferOffsetAlignment;
    if (graphInstanceId == 0 || slotCount == 0 || !program.IsValid() || alignment == 0 ||
        parameterWords.size() % 4 != 0 || parameterWords.size() > std::numeric_limits<uint32_t>::max())
        return false;

    const uint64_t metadataStride = std::max<uint64_t>(sizeof(GpuParticleSpawnMetadata), alignment);
    const uint64_t maxMetadataBytes = std::min(capabilities.portable.maxStorageBufferBinding,
                                               uint64_t(std::numeric_limits<uint32_t>::max()) * sizeof(uint32_t));
    if (slotCount > maxMetadataBytes / metadataStride)
        return false;

    m_device = &device;
    m_graphInstanceId = graphInstanceId;
    m_slotCount = slotCount;
    m_metadataStrideWords = static_cast<uint32_t>(metadataStride / sizeof(uint32_t));
    const std::vector<uint32_t> zeroCounts(slotCount, 0u);
    const std::vector<uint32_t> playingStates(slotCount, 1u);
    const auto storage = rhi::BufferUsageFlags::Storage;
    const auto readableStorage = storage | rhi::BufferUsageFlags::TransferSource;
    const auto createDeviceLocal = [&](uint64_t bytes, rhi::BufferUsageFlags usage) {
        rhi::BufferDesc desc;
        desc.byteSize = bytes;
        desc.usage = usage;
        desc.queueAccess =
            rhi::QueueAccessFlags::Graphics | rhi::QueueAccessFlags::Compute | rhi::QueueAccessFlags::Transfer;
        return device.CreateBuffer(desc);
    };
    m_burstRequestCounts = createDeviceLocal(uint64_t(slotCount) * sizeof(uint32_t), readableStorage);
    m_consumingCounts = createDeviceLocal(uint64_t(slotCount) * sizeof(uint32_t), readableStorage);
    m_emitterPlayingRequests = createDeviceLocal(uint64_t(slotCount) * sizeof(uint32_t),
                                                 readableStorage | rhi::BufferUsageFlags::TransferDestination);
    rhi::BufferDesc activeDesc;
    activeDesc.byteSize = uint64_t(slotCount) * sizeof(uint32_t);
    activeDesc.usage = readableStorage | rhi::BufferUsageFlags::TransferDestination;
    activeDesc.memory = rhi::BufferMemory::DeviceLocal;
    activeDesc.queueAccess =
        rhi::QueueAccessFlags::Graphics | rhi::QueueAccessFlags::Compute | rhi::QueueAccessFlags::Transfer;
    m_acceptingRequestSlots = device.CreateBuffer(activeDesc);
    m_emitterPlayingStates = device.CreateBuffer(activeDesc);
    m_spawnMetadata = createDeviceLocal(MetadataOffset(slotCount), storage | rhi::BufferUsageFlags::Indirect |
                                                                       rhi::BufferUsageFlags::TransferSource);
    const std::array<uint32_t, 4> emptyParameterBlock{};
    const uint32_t *parameterData = parameterWords.empty() ? emptyParameterBlock.data() : parameterWords.data();
    const size_t parameterWordCount = parameterWords.empty() ? emptyParameterBlock.size() : parameterWords.size();
    rhi::BufferDesc parameterDesc;
    parameterDesc.byteSize = parameterWordCount * sizeof(uint32_t);
    parameterDesc.usage = storage | rhi::BufferUsageFlags::TransferDestination;
    parameterDesc.memory = rhi::BufferMemory::DeviceLocal;
    parameterDesc.queueAccess = rhi::QueueAccessFlags::Graphics | rhi::QueueAccessFlags::Compute;
    m_parameterBuffer = device.CreateBuffer(parameterDesc);
    m_parameterWordCount = static_cast<uint32_t>(parameterWordCount);
    if (!m_burstRequestCounts.IsValid() || !m_consumingCounts.IsValid() || !m_acceptingRequestSlots.IsValid() ||
        !m_emitterPlayingRequests.IsValid() || !m_emitterPlayingStates.IsValid() || !m_spawnMetadata.IsValid() ||
        !m_parameterBuffer.IsValid()) {
        Destroy();
        return false;
    }
    m_acceptanceInputs.Initialize(m_acceptingRequestSlots, zeroCounts.data(), zeroCounts.size(), 1);
    m_playingRequestInputs.Initialize(m_emitterPlayingRequests, zeroCounts.data(), zeroCounts.size(), 1);
    m_playingStateInputs.Initialize(m_emitterPlayingStates, playingStates.data(), playingStates.size(), 1);
    m_parameterInputs.Initialize(m_parameterBuffer, parameterData, parameterWordCount, 4);

    m_advancePipeline = std::make_unique<ParticleComputePipeline>(device, program.advance, programCache);
    m_advancePipeline->AddBindings(
        ParticleBufferBindings({m_burstRequestCounts, m_consumingCounts, m_acceptingRequestSlots,
                                m_emitterPlayingRequests, m_emitterPlayingStates, m_spawnMetadata}));
    m_preparePipeline = std::make_unique<ParticleComputePipeline>(device, program.prepare, programCache);
    m_runtimeGroups.resize(slotCount);
    m_prepareRuntimeGroups.resize(slotCount);
    m_resetPending = true;
    return true;
}

void ParticleGpuGraphSpawnDomain::Destroy() noexcept
{
    if (m_device) {
        for (const auto group : m_runtimeGroups)
            m_device->Release(group);
        for (const auto group : m_prepareRuntimeGroups)
            m_device->Release(group);
        m_preparePipeline.reset();
        m_advancePipeline.reset();
        m_device->Release(m_spawnMetadata);
        m_device->Release(m_parameterBuffer);
        m_device->Release(m_emitterPlayingStates);
        m_device->Release(m_emitterPlayingRequests);
        m_device->Release(m_acceptingRequestSlots);
        m_device->Release(m_consumingCounts);
        m_device->Release(m_burstRequestCounts);
    }
    m_device = nullptr;
    m_graphInstanceId = 0;
    m_slotCount = 0;
    m_metadataStrideWords = 0;
    m_burstRequestCounts = {};
    m_consumingCounts = {};
    m_spawnMetadata = {};
    m_parameterBuffer = {};
    m_parameterWordCount = 0;
    m_acceptanceInputs = {};
    m_playingRequestInputs = {};
    m_playingStateInputs = {};
    m_parameterInputs = {};
    m_emitterPlayingRequests = {};
    m_emitterPlayingStates = {};
    m_acceptingRequestSlots = {};
    m_advancePipeline = {};
    m_preparePipeline = {};
    m_resetPending = true;
    m_framePending = false;
    m_runtimeGroups.clear();
    m_prepareRuntimeGroups.clear();
}

std::vector<rhi::BufferBinding> ParticleGpuGraphSpawnDomain::ReflectedEmitterBindings(uint32_t targetSlot) const
{
    if (!IsValid() || targetSlot >= m_slotCount)
        return {};
    return {
        {0, rhi::BindingType::StorageBuffer, m_burstRequestCounts, 0, uint64_t(m_slotCount) * sizeof(uint32_t)},
        {1, rhi::BindingType::StorageBuffer, m_spawnMetadata, MetadataOffset(targetSlot),
         sizeof(GpuParticleSpawnMetadata)},
        {2, rhi::BindingType::StorageBuffer, m_parameterBuffer, 0, uint64_t(m_parameterWordCount) * sizeof(uint32_t)},
        {3, rhi::BindingType::StorageBuffer, m_emitterPlayingRequests, 0, uint64_t(m_slotCount) * sizeof(uint32_t)},
        {4, rhi::BindingType::StorageBuffer, m_emitterPlayingStates, 0, uint64_t(m_slotCount) * sizeof(uint32_t)},
    };
}

bool ParticleGpuGraphSpawnDomain::RegisterEmitter(uint32_t targetSlot, const ParticleGpuRuntime &runtime)
{
    if (!IsValid() || targetSlot >= m_slotCount || !runtime.IsValid() || m_runtimeGroups[targetSlot].IsValid() ||
        m_prepareRuntimeGroups[targetSlot].IsValid())
        return false;

    const bool usesPublishedLayout = runtime.GraphSpawnLayout().IsValid();
    if (usesPublishedLayout) {
        rhi::BindGroupDesc desc;
        desc.layout = runtime.GraphSpawnLayout();
        desc.buffers[0] = {0, rhi::BindingType::StorageBuffer, m_burstRequestCounts, 0,
                           uint64_t(m_slotCount) * sizeof(uint32_t)};
        desc.buffers[1] = {1, rhi::BindingType::StorageBuffer, m_spawnMetadata, MetadataOffset(targetSlot),
                           sizeof(GpuParticleSpawnMetadata)};
        desc.buffers[2] = {2, rhi::BindingType::StorageBuffer, m_parameterBuffer, 0,
                           uint64_t(m_parameterWordCount) * sizeof(uint32_t)};
        desc.buffers[3] = {3, rhi::BindingType::StorageBuffer, m_emitterPlayingRequests, 0,
                           uint64_t(m_slotCount) * sizeof(uint32_t)};
        desc.buffers[4] = {4, rhi::BindingType::StorageBuffer, m_emitterPlayingStates, 0,
                           uint64_t(m_slotCount) * sizeof(uint32_t)};
        desc.buffers[5] = {5, rhi::BindingType::StorageBuffer, runtime.CounterBuffer(), 0,
                           runtime.CounterBufferByteSize()};
        desc.bufferCount = 6;
        m_runtimeGroups[targetSlot] = m_device->CreateBindGroup(desc);
        if (!m_runtimeGroups[targetSlot].IsValid())
            return false;
    }

    rhi::BindGroupDesc prepareDesc;
    prepareDesc.buffers[0] = {0, rhi::BindingType::StorageBuffer, m_consumingCounts};
    prepareDesc.buffers[1] = {1, rhi::BindingType::StorageBuffer, m_spawnMetadata};
    prepareDesc.buffers[2] = {2, rhi::BindingType::StorageBuffer, m_acceptingRequestSlots};
    prepareDesc.buffers[3] = {3, rhi::BindingType::StorageBuffer, m_emitterPlayingRequests};
    prepareDesc.buffers[4] = {4, rhi::BindingType::StorageBuffer, m_emitterPlayingStates};
    prepareDesc.buffers[5] = {5, rhi::BindingType::StorageBuffer, runtime.CounterBuffer(), 0,
                              runtime.CounterBufferByteSize()};
    prepareDesc.bufferCount = 6;
    m_prepareRuntimeGroups[targetSlot] = m_preparePipeline->CreateBindings(
        {prepareDesc.buffers.begin(), prepareDesc.buffers.begin() + prepareDesc.bufferCount});
    if (!m_prepareRuntimeGroups[targetSlot].IsValid()) {
        m_device->Release(m_runtimeGroups[targetSlot]);
        m_runtimeGroups[targetSlot] = {};
        return false;
    }
    return true;
}

void ParticleGpuGraphSpawnDomain::PendingInputs::Initialize(rhi::BufferHandle destination, const uint32_t *data,
                                                            size_t count, uint32_t stride)
{
    buffer = destination;
    wordsPerSlot = stride;
    words.assign(data, data + count);
    slots.assign(count / stride, Slot{});
    pendingCount = slots.size();
}

void ParticleGpuGraphSpawnDomain::PendingInputs::Set(uint32_t offset, const uint32_t *data, size_t count)
{
    std::copy_n(data, count, words.begin() + offset);
    for (size_t index = offset / wordsPerSlot; index < (offset + count) / wordsPerSlot; ++index) {
        auto &slot = slots[index];
        if (slot.revision == slot.submitted)
            ++pendingCount;
        ++slot.revision;
    }
}

bool ParticleGpuGraphSpawnDomain::PendingInputs::Record(const rhi::TransferCommandEncoder &encoder)
{
    if (pendingCount == 0)
        return true;
    const auto needsUpload = [](const Slot &slot) {
        return slot.revision != slot.submitted && slot.revision != slot.recorded;
    };
    for (size_t begin = 0; begin < slots.size();) {
        if (!needsUpload(slots[begin])) {
            ++begin;
            continue;
        }
        size_t end = begin + 1;
        while (end < slots.size() && needsUpload(slots[end]))
            ++end;
        if (!encoder.UpdateBuffer(buffer, begin * wordsPerSlot * sizeof(uint32_t), words.data() + begin * wordsPerSlot,
                                  (end - begin) * wordsPerSlot * sizeof(uint32_t)))
            return false;
        begin = end;
    }
    for (auto &slot : slots)
        if (needsUpload(slot))
            slot.recorded = slot.revision;
    return true;
}

void ParticleGpuGraphSpawnDomain::PendingInputs::NotifySubmission(bool submitted) noexcept
{
    if (pendingCount == 0)
        return;
    for (auto &slot : slots) {
        if (submitted && slot.recorded != 0) {
            slot.submitted = slot.recorded;
            if (slot.revision == slot.submitted)
                --pendingCount;
        }
        slot.recorded = 0;
    }
}

bool ParticleGpuGraphSpawnDomain::HasPendingUploads() const noexcept
{
    return m_acceptanceInputs.pendingCount || m_playingRequestInputs.pendingCount ||
           m_playingStateInputs.pendingCount || m_parameterInputs.pendingCount;
}

bool ParticleGpuGraphSpawnDomain::RecordPendingUploads(const rhi::TransferCommandEncoder &encoder)
{
    return IsValid() && encoder.IsValid() && m_acceptanceInputs.Record(encoder) &&
           m_playingRequestInputs.Record(encoder) && m_playingStateInputs.Record(encoder) &&
           m_parameterInputs.Record(encoder);
}

void ParticleGpuGraphSpawnDomain::NotifySubmission(bool submitted) noexcept
{
    m_acceptanceInputs.NotifySubmission(submitted);
    m_playingRequestInputs.NotifySubmission(submitted);
    m_playingStateInputs.NotifySubmission(submitted);
    m_parameterInputs.NotifySubmission(submitted);
}

bool ParticleGpuGraphSpawnDomain::UpdateParameters(const std::vector<GpuParticleParameterUpdate> &updates)
{
    if (!IsValid() || updates.empty())
        return false;
    uint64_t previousEnd = 0;
    for (const auto &update : updates) {
        const uint64_t end = uint64_t(update.wordOffset) + update.words.size();
        if (update.words.empty() || update.wordOffset % 4 || update.words.size() % 4 ||
            update.wordOffset < previousEnd || end > m_parameterWordCount)
            return false;
        previousEnd = end;
    }
    for (const auto &update : updates)
        m_parameterInputs.Set(update.wordOffset, update.words.data(), update.words.size());
    return true;
}

bool ParticleGpuGraphSpawnDomain::SetEmitterAcceptingBurstRequests(uint32_t targetSlot, bool accepting)
{
    if (!IsValid() || targetSlot >= m_slotCount)
        return false;
    const uint32_t value = accepting ? 1u : 0u;
    if (m_acceptanceInputs.words[targetSlot] != value)
        m_acceptanceInputs.Set(targetSlot, &value, 1);
    return true;
}

bool ParticleGpuGraphSpawnDomain::SetEmitterPlaying(uint32_t targetSlot, bool playing)
{
    if (!IsValid() || targetSlot >= m_slotCount)
        return false;
    const uint32_t request = playing ? 2u : 1u;
    m_playingRequestInputs.Set(targetSlot, &request, 1);
    return true;
}

bool ParticleGpuGraphSpawnDomain::RecordAdvance(const rhi::ComputeCommandEncoder &encoder)
{
    if (!IsValid() || !encoder.IsValid() || !m_framePending)
        return false;
    GpuParticleSpawnDomainConstants constants;
    constants.slotCount = m_slotCount;
    constants.reset = m_resetPending ? 1u : 0u;
    constants.metadataStrideWords = m_metadataStrideWords;
    m_advancePipeline->Bind(encoder, constants);
    const uint32_t groups = 1u + (m_slotCount - 1u) / WorkgroupSize;
    encoder.Dispatch(groups, 1, 1);
    (void)ConsumeFramePending();
    m_resetPending = false;
    return true;
}

void ParticleGpuGraphSpawnDomain::RecordPrepare(const rhi::ComputeCommandEncoder &encoder, uint32_t targetSlot,
                                                uint32_t capacity, const GpuParticleFrameRequest &request,
                                                bool discardCpuSpawn, bool resetPreviousState) const
{
    if (!IsValid() || !encoder.IsValid() || targetSlot >= m_slotCount || !m_prepareRuntimeGroups[targetSlot].IsValid())
        return;
    GpuParticleSpawnDomainConstants constants;
    constants.slotCount = m_slotCount;
    constants.targetSlot = targetSlot;
    constants.capacity = capacity;
    constants.cpuSpawnCount = discardCpuSpawn ? 0u : request.spawnCount;
    constants.spawnBaseId = request.spawnBaseId;
    constants.spawnGeneration = request.spawnGeneration;
    constants.reset = resetPreviousState ? 1u : 0u;
    constants.metadataStrideWords = m_metadataStrideWords;
    m_preparePipeline->BindGroup(encoder, m_prepareRuntimeGroups[targetSlot], constants);
    encoder.Dispatch(1, 1, 1);
}

bool ParticleGpuGraphSpawnDomain::IsValid() const noexcept
{
    return m_device && m_graphInstanceId != 0 && m_slotCount != 0 && m_burstRequestCounts.IsValid() &&
           m_consumingCounts.IsValid() && m_acceptingRequestSlots.IsValid() && m_spawnMetadata.IsValid() &&
           m_emitterPlayingRequests.IsValid() && m_emitterPlayingStates.IsValid() && m_parameterBuffer.IsValid() &&
           m_parameterWordCount != 0 && m_advancePipeline && m_preparePipeline;
}

rhi::BindGroupHandle ParticleGpuGraphSpawnDomain::RuntimeGroup(uint32_t targetSlot) const noexcept
{
    return targetSlot < m_runtimeGroups.size() ? m_runtimeGroups[targetSlot] : rhi::BindGroupHandle{};
}

} // namespace infernux::particle
