#pragma once

#include "ParticleGpuMigrator.h"
#include "ParticleGpuProgramTypes.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace infernux::vk
{
class RenderGraph;
}

namespace infernux::particle
{

/// One GPU spawn request domain per live ParticleGraph instance. A Burst node
/// only appends a count to the addressed emitter's request queue; it never
/// transfers source particles or source state. The next graph execution moves
/// each enabled and running emitter's queued count into consumingCounts, then
/// that emitter consumes its own dense graphEmitterIndex slot and runs Init.
class ParticleGpuGraphSpawnDomain
{
  public:
    struct GraphResources;
    static constexpr uint32_t WorkgroupSize = 256;
    static constexpr uint64_t IndirectOffset = offsetof(GpuParticleSpawnMetadata, dispatchGroupCountX);

    ParticleGpuGraphSpawnDomain();
    ~ParticleGpuGraphSpawnDomain();

    ParticleGpuGraphSpawnDomain(const ParticleGpuGraphSpawnDomain &) = delete;
    ParticleGpuGraphSpawnDomain &operator=(const ParticleGpuGraphSpawnDomain &) = delete;
    ParticleGpuGraphSpawnDomain(ParticleGpuGraphSpawnDomain &&) = delete;
    ParticleGpuGraphSpawnDomain &operator=(ParticleGpuGraphSpawnDomain &&) = delete;

    [[nodiscard]] bool Create(rhi::Device &device, uint64_t graphInstanceId, uint32_t slotCount,
                              const GpuParticleSpawnProgram &program, const std::vector<uint32_t> &parameterWords,
                              ParticleComputeProgramCache *programCache = nullptr);
    void Destroy() noexcept;
    [[nodiscard]] bool RegisterEmitter(uint32_t targetSlot, const ParticleGpuRuntime &runtime);
    [[nodiscard]] std::vector<rhi::BufferBinding> ReflectedEmitterBindings(uint32_t targetSlot) const;
    [[nodiscard]] bool SetEmitterAcceptingBurstRequests(uint32_t targetSlot, bool accepting);
    [[nodiscard]] bool SetEmitterPlaying(uint32_t targetSlot, bool playing);
    [[nodiscard]] bool UpdateParameters(const std::vector<GpuParticleParameterUpdate> &updates);
    [[nodiscard]] bool HasPendingUploads() const noexcept;
    [[nodiscard]] bool RecordPendingUploads(const rhi::TransferCommandEncoder &encoder);
    void NotifySubmission(bool submitted) noexcept;
    [[nodiscard]] bool Attach(vk::RenderGraph &graph, const std::string &namePrefix, GraphResources &resources);

    void MarkFramePending() noexcept
    {
        m_framePending = true;
    }
    [[nodiscard]] bool ConsumeFramePending() noexcept
    {
        if (!m_framePending)
            return false;
        m_framePending = false;
        return true;
    }
    [[nodiscard]] bool HasFramePending() const noexcept
    {
        return m_framePending;
    }

    [[nodiscard]] bool RecordAdvance(const rhi::ComputeCommandEncoder &encoder);
    void RecordPrepare(const rhi::ComputeCommandEncoder &encoder, uint32_t targetSlot, uint32_t capacity,
                       const GpuParticleFrameRequest &request, bool discardCpuSpawn, bool resetPreviousState) const;

    [[nodiscard]] bool IsValid() const noexcept;
    [[nodiscard]] uint64_t GraphInstanceId() const noexcept
    {
        return m_graphInstanceId;
    }
    [[nodiscard]] uint32_t SlotCount() const noexcept
    {
        return m_slotCount;
    }
    [[nodiscard]] uint32_t ParameterWordCount() const noexcept
    {
        return m_parameterWordCount;
    }
    [[nodiscard]] rhi::BindGroupHandle RuntimeGroup(uint32_t targetSlot) const noexcept;
    [[nodiscard]] rhi::BufferHandle BurstRequestBuffer() const noexcept
    {
        return m_burstRequestCounts;
    }
    [[nodiscard]] rhi::BufferHandle ConsumingBuffer() const noexcept
    {
        return m_consumingCounts;
    }
    [[nodiscard]] rhi::BufferHandle BurstRequestAcceptanceBuffer() const noexcept
    {
        return m_acceptingRequestSlots;
    }
    [[nodiscard]] rhi::BufferHandle EmitterPlayingRequestBuffer() const noexcept
    {
        return m_emitterPlayingRequests;
    }
    [[nodiscard]] rhi::BufferHandle EmitterPlayingStateBuffer() const noexcept
    {
        return m_emitterPlayingStates;
    }
    [[nodiscard]] rhi::BufferHandle ParameterBuffer() const noexcept
    {
        return m_parameterBuffer;
    }
    [[nodiscard]] rhi::BufferHandle MetadataBuffer() const noexcept
    {
        return m_spawnMetadata;
    }
    [[nodiscard]] uint64_t MetadataOffset(uint32_t targetSlot) const noexcept
    {
        return uint64_t(targetSlot) * m_metadataStrideWords * sizeof(uint32_t);
    }
    [[nodiscard]] uint64_t InitIndirectOffset(uint32_t targetSlot) const noexcept
    {
        return MetadataOffset(targetSlot) + IndirectOffset;
    }

  private:
    struct PendingInputs
    {
        struct Slot
        {
            uint64_t revision = 1;
            uint64_t recorded = 0;
            uint64_t submitted = 0;
        };
        rhi::BufferHandle buffer;
        uint32_t wordsPerSlot = 1;
        std::vector<uint32_t> words;
        std::vector<Slot> slots;
        size_t pendingCount = 0;
        void Initialize(rhi::BufferHandle destination, const uint32_t *data, size_t count, uint32_t stride);
        void Set(uint32_t offset, const uint32_t *data, size_t count);
        [[nodiscard]] bool Record(const rhi::TransferCommandEncoder &encoder);
        void NotifySubmission(bool submitted) noexcept;
    };
    PendingInputs m_acceptanceInputs;
    PendingInputs m_playingRequestInputs;
    PendingInputs m_playingStateInputs;
    PendingInputs m_parameterInputs;
    rhi::Device *m_device = nullptr;
    uint64_t m_graphInstanceId = 0;
    uint32_t m_slotCount = 0;
    uint32_t m_metadataStrideWords = 0;
    rhi::BufferHandle m_burstRequestCounts;
    rhi::BufferHandle m_consumingCounts;
    rhi::BufferHandle m_acceptingRequestSlots;
    rhi::BufferHandle m_emitterPlayingRequests;
    rhi::BufferHandle m_emitterPlayingStates;
    rhi::BufferHandle m_spawnMetadata;
    rhi::BufferHandle m_parameterBuffer;
    uint32_t m_parameterWordCount = 0;
    std::unique_ptr<ParticleComputePipeline> m_advancePipeline;
    std::unique_ptr<ParticleComputePipeline> m_preparePipeline;
    bool m_resetPending = true;
    bool m_framePending = false;
    std::vector<rhi::BindGroupHandle> m_runtimeGroups;
    std::vector<rhi::BindGroupHandle> m_prepareRuntimeGroups;
};

} // namespace infernux::particle
