#include "ParticleRenderGraph.h"
#include <function/renderer/RhiRenderGraph.h>
#include <function/renderer/vk/VulkanGraphBindings.h>
#include "ParticleComputePipeline.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace infernux::particle
{

namespace
{

constexpr uint64_t IndirectBufferBytes = 16;

std::string StageName(const std::string &prefix, const char *stage)
{
    return prefix + "/" + stage;
}

} // namespace

bool ParticleSpawnGraphResources::IsValid() const noexcept
{
    return burstRequests.IsValid() && consuming.IsValid() && metadata.IsValid() && parameters.IsValid() &&
           playingRequests.IsValid() && playingStates.IsValid();
}

template <typename Graph>
bool AttachParticleSpawnDomain(ParticleGpuGraphSpawnDomain &domain, Graph &graph,
                               const std::string &namePrefix, ParticleSpawnGraphResources &resources)
{
    if (!domain.IsValid() || namePrefix.empty() || resources.burstRequests.IsValid())
        return false;
    const uint32_t slotCount = domain.SlotCount();
    graph.AddComputeWorkPass(StageName(namePrefix, "SpawnDomainAdvance"), [&](auto &builder) {
        const uint64_t countBytes = uint64_t(slotCount) * sizeof(uint32_t);
        resources.burstRequests =
            builder.ImportBuffer(StageName(namePrefix, "BurstRequestQueue"), domain.BurstRequestBuffer(), countBytes);
        resources.consuming =
            builder.ImportBuffer(StageName(namePrefix, "SpawnConsuming"), domain.ConsumingBuffer(), countBytes);
        const auto acceptanceResource = builder.ImportBuffer(StageName(namePrefix, "BurstRequestAcceptance"),
                                                             domain.BurstRequestAcceptanceBuffer(), countBytes);
        resources.metadata = builder.ImportBuffer(StageName(namePrefix, "SpawnMetadata"), domain.MetadataBuffer(),
                                                  domain.MetadataOffset(slotCount));
        resources.parameters =
            builder.ImportBuffer(StageName(namePrefix, "GraphParameters"), domain.ParameterBuffer(),
                                 uint64_t(domain.ParameterWordCount()) * sizeof(uint32_t));
        resources.playingRequests = builder.ImportBuffer(StageName(namePrefix, "EmitterPlayingRequests"),
                                                         domain.EmitterPlayingRequestBuffer(), countBytes);
        resources.playingStates = builder.ImportBuffer(StageName(namePrefix, "EmitterPlayingStates"),
                                                       domain.EmitterPlayingStateBuffer(), countBytes);
        if (!resources.IsValid() || !acceptanceResource.IsValid())
            return rhi::ComputePassExecuteCallback{};
        builder.ReadStorageBuffer(acceptanceResource);
        resources.burstRequests = builder.ReadWrite(resources.burstRequests, rhi::PipelineStage::ComputeShader);
        resources.consuming = builder.ReadWrite(resources.consuming, rhi::PipelineStage::ComputeShader);
        resources.metadata = builder.ReadWrite(resources.metadata, rhi::PipelineStage::ComputeShader);
        resources.playingRequests = builder.ReadWrite(resources.playingRequests, rhi::PipelineStage::ComputeShader);
        resources.playingStates = builder.ReadWrite(resources.playingStates, rhi::PipelineStage::ComputeShader);
        return rhi::ComputePassExecuteCallback{[&domain, slotCount](rhi::ComputePassContext &context) {
            if (!domain.RecordAdvance(context.GetComputeCommandEncoder()))
                return;
            const uint32_t groups = 1u + (slotCount - 1u) / ParticleGpuGraphSpawnDomain::WorkgroupSize;
            context.RecordComputeDispatch(groups, 1, 1, slotCount, false);
        }};
    });
    return resources.IsValid();
}

template <typename Builder>
void ParticleSpawnGraphResources::DeclarePrepare(Builder &builder)
{
    consuming = builder.ReadWrite(consuming, rhi::PipelineStage::ComputeShader);
    metadata = builder.ReadWrite(metadata, rhi::PipelineStage::ComputeShader);
    builder.ReadStorageBuffer(playingStates);
}

template <typename Builder>
void ParticleSpawnGraphResources::DeclareKernelWrite(Builder &builder)
{
    burstRequests = builder.ReadWrite(burstRequests, rhi::PipelineStage::ComputeShader);
    parameters = builder.ReadWrite(parameters, rhi::PipelineStage::ComputeShader);
    playingRequests = builder.ReadWrite(playingRequests, rhi::PipelineStage::ComputeShader);
    builder.ReadStorageBuffer(playingStates);
}

template <typename Builder>
void ParticleSpawnGraphResources::DeclareExportRead(Builder &builder)
{
    builder.ReadStorageBuffer(parameters);
    builder.ReadStorageBuffer(playingStates);
}

template <typename Builder>
void ParticleSpawnGraphResources::DeclareInitRead(Builder &builder)
{
    builder.ReadStorageBuffer(metadata);
    builder.ReadIndirectBuffer(metadata);
}

struct ParticleRenderGraph::PendingAttachment
{
    GraphResourceHandle states;
    GraphResourceHandle freeList;
    GraphResourceHandle counters;
    GraphResourceHandle instances;
    GraphResourceHandle visibility;
    GraphResourceHandle renderIndices;
    GraphResourceHandle indirect;
    GraphResourceHandle transforms;
    GraphResourceHandle simulationControl;
    std::array<GraphResourceHandle, 2> aliveIndices{};
    GraphResourceHandle aliveDispatch;
    GraphResourceHandle aliveControl;
    GraphResourceHandle continuationRecords;
    GraphResourceHandle continuationFreeList;
    GraphResourceHandle continuationActiveQueueA;
    GraphResourceHandle continuationActiveQueueB;
    GraphResourceHandle continuationCounters;
    GraphResourceHandle continuationLaneSlots;
    GraphResourceHandle continuationJoinStates;
    GraphResourceHandle boundsBuffer;
    GraphResourceHandle boundsDispatch;
    std::vector<GraphResourceHandle> meshBuffers;
};

ParticleRenderGraph::ParticleRenderGraph() = default;
ParticleRenderGraph::~ParticleRenderGraph() = default;

template <typename Graph>
bool ParticleRenderGraph::AttachSimulation(Graph &graph, ParticleGpuRuntime &runtime, ParticleGpuBounds &bounds,
                                           ParticleGpuGraphSpawnDomain &spawnDomain,
                                           ParticleSpawnGraphResources &spawnResources, uint32_t graphEmitterIndex,
                                           const std::string &namePrefix, ParticleGpuMigrator *migration,
                                           ParticleGpuRibbonTopology *ribbonTopology)
{
    if (IsAttached() || m_pendingAttachment || !runtime.IsValid() || !bounds.IsValid() || !spawnDomain.IsValid() ||
        !spawnResources.IsValid() || graphEmitterIndex >= spawnDomain.SlotCount() ||
        !spawnDomain.RuntimeGroup(graphEmitterIndex).IsValid() ||
        bounds.VisibilityBuffer() != runtime.VisibilityBuffer() ||
        bounds.SourceIndirectBuffer() != runtime.IndirectBuffer() || namePrefix.empty() || runtime.StateStride() == 0 ||
        (migration && (!migration->IsValid() || migration->DestinationStateBuffer() != runtime.StateBuffer() ||
                       migration->DestinationFreeListBuffer() != runtime.FreeListBuffer() ||
                       migration->DestinationCounterBuffer() != runtime.CounterBuffer())) ||
        (ribbonTopology &&
         (!ribbonTopology->IsValid() || ribbonTopology->InstanceBuffer() != runtime.InstanceBuffer() ||
          ribbonTopology->SourceIndexBuffer() != runtime.RenderIndexBuffer() ||
          ribbonTopology->SourceIndirectBuffer() != runtime.IndirectBuffer())))
        return false;

    m_runtime = &runtime;
    m_bounds = &bounds;
    m_migrator = migration;
    m_ribbonTopology = ribbonTopology;
    m_spawnDomain = &spawnDomain;
    m_graphEmitterIndex = graphEmitterIndex;
    m_migrationPending = migration != nullptr;
    m_migrationCompleted = false;
    m_bootstrapPending = !migration && runtime.NeedsBootstrap();
    m_contactResetPending = runtime.HasContactRuntime() && (runtime.NeedsBootstrap() || migration != nullptr);
    GraphResourceHandle states;
    GraphResourceHandle freeList;
    GraphResourceHandle counters;
    GraphResourceHandle instances;
    GraphResourceHandle visibility;
    GraphResourceHandle renderIndices;
    GraphResourceHandle indirect;
    GraphResourceHandle transforms;
    GraphResourceHandle simulationControl;
    std::array<GraphResourceHandle, 2> aliveIndices{};
    GraphResourceHandle aliveDispatch;
    GraphResourceHandle aliveControl;
    GraphResourceHandle continuationRecords;
    GraphResourceHandle continuationFreeList;
    GraphResourceHandle continuationReadyQueue;
    GraphResourceHandle continuationActiveQueueA;
    GraphResourceHandle continuationActiveQueueB;
    GraphResourceHandle continuationCounters;
    GraphResourceHandle continuationClassifyIndirect;
    GraphResourceHandle continuationDispatchIndirect;
    GraphResourceHandle continuationLaneSlots;
    GraphResourceHandle continuationJoinStates;
    GraphResourceHandle contactRecords;
    GraphResourceHandle contactHashSlots;
    GraphResourceHandle contactParticleRecordIndices;
    GraphResourceHandle contactParticleStates;
    GraphResourceHandle contactWorkItems;
    GraphResourceHandle contactDispatchIndirect;
    GraphResourceHandle contactCounters;
    GraphResourceHandle contactContinuationSnapshots;
    GraphResourceHandle contactContinuationJoinStates;
    GraphResourceHandle boundsBuffer;
    GraphResourceHandle boundsDispatch;
    GraphResourceHandle migrationSourceStates;
    GraphResourceHandle migrationSourceCounters;
    GraphResourceHandle migrationRanges;
    GraphResourceHandle migrationDefaults;
    std::array<GraphResourceHandle, 2> ribbonIndices{};
    GraphResourceHandle ribbonIndirect;
    GraphResourceHandle ribbonDispatch;
    GraphResourceHandle ribbonHistograms;
    GraphResourceHandle ribbonBlockOffsets;
    GraphResourceHandle ribbonGlobalOffsets;
    std::vector<GraphResourceHandle> meshBuffers;
    meshBuffers.reserve(runtime.MeshBufferBindings().size());
    const auto readMeshBuffers = [&](auto &builder) {
        for (const auto buffer : meshBuffers)
            builder.ReadStorageBuffer(buffer);
    };

    m_firstPass = graph.AddComputeWorkPass(StageName(namePrefix, "Bootstrap"), [&](auto &builder) {
        for (const auto &binding : runtime.MeshBufferBindings()) {
            const auto buffer = builder.ImportBuffer(StageName(namePrefix, "Mesh/") + std::to_string(binding.binding),
                                                     binding.buffer, binding.byteSize);
            if (!buffer.IsValid())
                return rhi::ComputePassExecuteCallback{};
            if (std::none_of(meshBuffers.begin(), meshBuffers.end(),
                             [buffer](auto existing) { return existing.id == buffer.id; }))
                meshBuffers.push_back(buffer);
        }
        for (const auto &binding : runtime.ExternalTensorBindings()) {
            const auto buffer = builder.ImportBuffer(
                StageName(namePrefix, "ExternalTensor/") + std::to_string(binding.binding), binding.buffer,
                binding.offset + binding.byteSize);
            if (!buffer.IsValid())
                return rhi::ComputePassExecuteCallback{};
            if (std::none_of(meshBuffers.begin(), meshBuffers.end(),
                             [buffer](auto existing) { return existing.id == buffer.id; }))
                meshBuffers.push_back(buffer);
        }
        readMeshBuffers(builder);
        const uint64_t capacity = runtime.Capacity();
        states = builder.ImportBuffer(StageName(namePrefix, "States"), runtime.StateBuffer(),
                                      capacity * runtime.StateStride());
        freeList = builder.ImportBuffer(StageName(namePrefix, "FreeList"), runtime.FreeListBuffer(),
                                        capacity * sizeof(uint32_t));
        counters = builder.ImportBuffer(StageName(namePrefix, "Counters"), runtime.CounterBuffer(),
                                        runtime.CounterBufferByteSize());
        instances = builder.ImportBuffer(StageName(namePrefix, "Instances"), runtime.InstanceBuffer(),
                                         capacity * ParticleGpuRuntime::RenderInstanceStride);
        visibility = builder.ImportBuffer(StageName(namePrefix, "Visibility"), runtime.VisibilityBuffer(),
                                          capacity * ParticleGpuRuntime::VisibilityInstanceStride);
        renderIndices = builder.ImportBuffer(StageName(namePrefix, "RenderIndices"), runtime.RenderIndexBuffer(),
                                             capacity * sizeof(uint32_t));
        indirect =
            builder.ImportBuffer(StageName(namePrefix, "Indirect"), runtime.IndirectBuffer(), IndirectBufferBytes);
        transforms = builder.ImportBuffer(StageName(namePrefix, "Transforms"), runtime.TransformBuffer(),
                                          sizeof(GpuParticleTransforms));
        simulationControl =
            builder.ImportBuffer(StageName(namePrefix, "SimulationControl"), runtime.SimulationControlBuffer(),
                                 sizeof(GpuParticleSimulationControl));
        for (uint32_t slot = 0; slot < aliveIndices.size(); ++slot) {
            aliveIndices[slot] =
                builder.ImportBuffer(StageName(namePrefix, slot == 0 ? "AliveIndicesA" : "AliveIndicesB"),
                                     runtime.AliveIndexBuffer(slot), capacity * sizeof(uint32_t));
        }
        aliveDispatch = builder.ImportBuffer(StageName(namePrefix, "AliveDispatch"), runtime.AliveDispatchBuffer(),
                                             2u * 4u * sizeof(uint32_t));
        aliveControl = builder.ImportBuffer(StageName(namePrefix, "AliveControl"), runtime.AliveControlBuffer(),
                                            4u * sizeof(uint32_t));
        if (runtime.HasContinuations()) {
            const auto &continuation = runtime.ContinuationResources();
            const auto telemetry = runtime.ContinuationTelemetry();
            continuationRecords = builder.ImportBuffer(StageName(namePrefix, "ContinuationRecords"),
                                                       continuation.records, telemetry.recordBytes);
            continuationFreeList = builder.ImportBuffer(StageName(namePrefix, "ContinuationFreeList"),
                                                        continuation.freeList, telemetry.queueBytes);
            continuationReadyQueue = builder.ImportBuffer(StageName(namePrefix, "ContinuationReadyQueue"),
                                                          continuation.readyQueue, telemetry.queueBytes);
            continuationActiveQueueA = builder.ImportBuffer(StageName(namePrefix, "ContinuationActiveQueueA"),
                                                            continuation.activeQueueA, telemetry.queueBytes);
            continuationActiveQueueB = builder.ImportBuffer(StageName(namePrefix, "ContinuationActiveQueueB"),
                                                            continuation.activeQueueB, telemetry.queueBytes);
            continuationCounters = builder.ImportBuffer(StageName(namePrefix, "ContinuationCounters"),
                                                        continuation.counters, sizeof(GpuParticleContinuationCounters));
            continuationClassifyIndirect = builder.ImportBuffer(StageName(namePrefix, "ContinuationClassifyIndirect"),
                                                                continuation.classifyIndirectArguments,
                                                                ParticleGpuContinuationRuntime::IndirectBufferBytes);
            continuationDispatchIndirect = builder.ImportBuffer(StageName(namePrefix, "ContinuationDispatchIndirect"),
                                                                continuation.dispatchIndirectArguments,
                                                                ParticleGpuContinuationRuntime::IndirectBufferBytes);
            continuationLaneSlots = builder.ImportBuffer(StageName(namePrefix, "ContinuationLaneSlots"),
                                                         continuation.laneSlots, telemetry.laneSlotBytes);
            continuationJoinStates = builder.ImportBuffer(StageName(namePrefix, "ContinuationJoinStates"),
                                                          continuation.joinStates, telemetry.joinStateBytes);
        }
        if (runtime.HasContactRuntime()) {
            const auto &contacts = runtime.ContactResources();
            const auto telemetry = runtime.ContactTelemetry();
            contactRecords = builder.ImportBuffer(StageName(namePrefix, "ContactRecords"), contacts.contactRecords,
                                                  telemetry.contactBytes);
            contactHashSlots = builder.ImportBuffer(StageName(namePrefix, "ContactHashSlots"), contacts.hashSlots,
                                                    telemetry.hashBytes);
            contactParticleRecordIndices =
                builder.ImportBuffer(StageName(namePrefix, "ContactParticleRecordIndices"),
                                     contacts.particleRecordIndices, telemetry.particleIndexBytes);
            contactParticleStates = builder.ImportBuffer(StageName(namePrefix, "ContactParticleStates"),
                                                         contacts.particleStates, telemetry.particleStateBytes);
            contactWorkItems = builder.ImportBuffer(StageName(namePrefix, "ContactWorkItems"), contacts.workItems,
                                                    telemetry.workItemBytes);
            contactDispatchIndirect = builder.ImportBuffer(StageName(namePrefix, "ContactDispatchIndirect"),
                                                           contacts.dispatchIndirect, sizeof(std::array<uint32_t, 4>));
            contactCounters = builder.ImportBuffer(StageName(namePrefix, "ContactCounters"), contacts.counters,
                                                   sizeof(GpuParticleContactCounters));
            contactContinuationSnapshots =
                builder.ImportBuffer(StageName(namePrefix, "ContactContinuationSnapshots"),
                                     contacts.continuationSnapshots, telemetry.continuationSnapshotBytes);
            contactContinuationJoinStates =
                builder.ImportBuffer(StageName(namePrefix, "ContactContinuationJoinStates"),
                                     contacts.continuationJoinStates, telemetry.continuationJoinBytes);
        }
        boundsBuffer = builder.ImportBuffer(StageName(namePrefix, "Bounds"), bounds.BoundsBuffer(),
                                            ParticleGpuBounds::BoundsBufferBytes);
        boundsDispatch = builder.ImportBuffer(StageName(namePrefix, "BoundsDispatch"), bounds.DispatchBuffer(),
                                              ParticleGpuBounds::DispatchBufferBytes);
        if (!states.IsValid() || !freeList.IsValid() || !counters.IsValid() || !instances.IsValid() ||
            !visibility.IsValid() || !renderIndices.IsValid() || !indirect.IsValid() || !transforms.IsValid() ||
            !simulationControl.IsValid() || !aliveIndices[0].IsValid() || !aliveIndices[1].IsValid() ||
            !aliveDispatch.IsValid() || !aliveControl.IsValid() || !boundsBuffer.IsValid() || !boundsDispatch.IsValid())
            return rhi::ComputePassExecuteCallback{};
        if (runtime.HasContinuations() &&
            (!continuationRecords.IsValid() || !continuationFreeList.IsValid() || !continuationReadyQueue.IsValid() ||
             !continuationActiveQueueA.IsValid() || !continuationActiveQueueB.IsValid() ||
             !continuationCounters.IsValid() || !continuationClassifyIndirect.IsValid() ||
             !continuationDispatchIndirect.IsValid() || !continuationLaneSlots.IsValid() ||
             !continuationJoinStates.IsValid()))
            return rhi::ComputePassExecuteCallback{};
        if (runtime.HasContactRuntime() &&
            (!contactRecords.IsValid() || !contactHashSlots.IsValid() || !contactParticleRecordIndices.IsValid() ||
             !contactParticleStates.IsValid() || !contactWorkItems.IsValid() || !contactDispatchIndirect.IsValid() ||
             !contactCounters.IsValid() || !contactContinuationSnapshots.IsValid() ||
             !contactContinuationJoinStates.IsValid()))
            return rhi::ComputePassExecuteCallback{};

        states = builder.ReadWrite(states, rhi::PipelineStage::ComputeShader);
        freeList = builder.ReadWrite(freeList, rhi::PipelineStage::ComputeShader);
        counters = builder.ReadWrite(counters, rhi::PipelineStage::ComputeShader);
        indirect = builder.ReadWrite(indirect, rhi::PipelineStage::ComputeShader);
        aliveIndices[0] = builder.WriteStorageBuffer(aliveIndices[0]);
        aliveIndices[1] = builder.WriteStorageBuffer(aliveIndices[1]);
        aliveDispatch = builder.WriteStorageBuffer(aliveDispatch);
        aliveControl = builder.WriteStorageBuffer(aliveControl);
        return rhi::ComputePassExecuteCallback{[this](rhi::ComputePassContext &context) {
            if (!m_framePending || !m_bootstrapPending || !m_runtime)
                return;
            if (!m_runtime->RecordBootstrap(context.GetComputeCommandEncoder(), m_request.systemSeed,
                                            m_spawnDomain->RuntimeGroup(m_graphEmitterIndex)))
                return;
            context.RecordComputeDispatch(1u + (m_runtime->Capacity() - 1u) / ParticleGpuRuntime::WorkgroupSize, 1, 1,
                                          m_runtime->Capacity(), false);
            m_bootstrapPending = false;
        }};
    });

    if (!states.IsValid() || !freeList.IsValid() || !counters.IsValid() || !instances.IsValid() ||
        !visibility.IsValid() || !renderIndices.IsValid() || !indirect.IsValid() || !transforms.IsValid() ||
        !simulationControl.IsValid() || !aliveIndices[0].IsValid() || !aliveIndices[1].IsValid() ||
        !aliveDispatch.IsValid() || !aliveControl.IsValid() || !boundsBuffer.IsValid() || !boundsDispatch.IsValid() ||
        (runtime.HasContinuations() &&
         (!continuationRecords.IsValid() || !continuationFreeList.IsValid() || !continuationReadyQueue.IsValid() ||
          !continuationActiveQueueA.IsValid() || !continuationActiveQueueB.IsValid() ||
          !continuationCounters.IsValid() || !continuationClassifyIndirect.IsValid() ||
          !continuationDispatchIndirect.IsValid() || !continuationLaneSlots.IsValid() ||
          !continuationJoinStates.IsValid()))) {
        m_runtime = nullptr;
        m_bounds = nullptr;
        m_spawnDomain = nullptr;
        return false;
    }
    if (runtime.HasContactRuntime() &&
        (!contactRecords.IsValid() || !contactHashSlots.IsValid() || !contactParticleRecordIndices.IsValid() ||
         !contactParticleStates.IsValid() || !contactWorkItems.IsValid() || !contactDispatchIndirect.IsValid() ||
         !contactCounters.IsValid() || !contactContinuationSnapshots.IsValid() ||
         !contactContinuationJoinStates.IsValid())) {
        m_runtime = nullptr;
        m_bounds = nullptr;
        m_spawnDomain = nullptr;
        return false;
    }

    if (migration) {
        graph.AddComputeWorkPass(StageName(namePrefix, "MigrationReset"), [&](auto &builder) {
            const auto &constants = migration->Constants();
            migrationSourceStates = builder.ImportBuffer(
                StageName(namePrefix, "MigrationSourceStates"), migration->SourceStateBuffer(),
                static_cast<uint64_t>(constants.sourceCapacity) * constants.sourceStrideWords * sizeof(uint32_t));
            migrationSourceCounters =
                builder.ImportBuffer(StageName(namePrefix, "MigrationSourceCounters"), migration->SourceCounterBuffer(),
                                     migration->SourceCounterBufferByteSize());
            migrationRanges = builder.ImportBuffer(
                StageName(namePrefix, "MigrationRanges"), migration->CopyRangeBuffer(),
                std::max<uint64_t>(static_cast<uint64_t>(constants.copyRangeCount) * sizeof(GpuParticleMigrationRange),
                                   sizeof(GpuParticleMigrationRange)));
            migrationDefaults =
                builder.ImportBuffer(StageName(namePrefix, "MigrationDefaults"), migration->DefaultStateBuffer(),
                                     static_cast<uint64_t>(constants.destinationStrideWords) * sizeof(uint32_t));
            if (!migrationSourceStates.IsValid() || !migrationSourceCounters.IsValid() || !migrationRanges.IsValid() ||
                !migrationDefaults.IsValid())
                return rhi::ComputePassExecuteCallback{};
            builder.ReadStorageBuffer(migrationSourceCounters);
            counters = builder.WriteStorageBuffer(counters);
            aliveControl = builder.WriteStorageBuffer(aliveControl);
            return rhi::ComputePassExecuteCallback{[this](rhi::ComputePassContext &context) {
                if (m_framePending && m_migrationPending && m_migrator)
                    m_migrator->RecordReset(context.GetComputeCommandEncoder());
            }};
        });

        if (!migrationSourceStates.IsValid() || !migrationSourceCounters.IsValid() || !migrationRanges.IsValid() ||
            !migrationDefaults.IsValid()) {
            m_runtime = nullptr;
            m_bounds = nullptr;
            m_migrator = nullptr;
            return false;
        }

        graph.AddComputeWorkPass(StageName(namePrefix, "Migration"), [&](auto &builder) {
            builder.ReadStorageBuffer(migrationSourceStates);
            builder.ReadStorageBuffer(migrationRanges);
            builder.ReadStorageBuffer(migrationDefaults);
            states = builder.WriteStorageBuffer(states);
            freeList = builder.WriteStorageBuffer(freeList);
            counters = builder.ReadWrite(counters, rhi::PipelineStage::ComputeShader);
            aliveIndices[0] = builder.WriteStorageBuffer(aliveIndices[0]);
            aliveControl = builder.ReadWrite(aliveControl, rhi::PipelineStage::ComputeShader);
            return [this](rhi::ComputePassContext &context) {
                if (!m_framePending || !m_migrationPending || !m_migrator || !m_runtime)
                    return;
                m_migrator->RecordMigrate(context.GetComputeCommandEncoder());
                if (!m_migrator->WasRecorded())
                    return;
                m_runtime->MarkStateInitialized();
                m_migrationPending = false;
                m_migrationCompleted = true;
            };
        });
    }

    graph.AddComputeWorkPass(StageName(namePrefix, "VisibilityPrepare"), [&](auto &builder) {
        simulationControl = builder.ReadWrite(simulationControl, rhi::PipelineStage::ComputeShader);
        return [this](rhi::ComputePassContext &context) {
            if (!m_framePending || !m_bounds || (!m_request.simulate && !m_request.render && !m_resetPending))
                return;
            m_bounds->RecordPrepare(context.GetComputeCommandEncoder(), m_request.offscreenPolicy,
                                    m_request.forceSimulation);
        };
    });

    graph.AddComputeWorkPass(StageName(namePrefix, "SpawnPrepare"), [&](auto &builder) {
        spawnResources.DeclarePrepare(builder);
        builder.ReadStorageBuffer(counters);
        return [this](rhi::ComputePassContext &context) {
            if (!m_framePending || !m_runtime || !m_spawnDomain)
                return;
            const bool discardCpuSpawn = !m_request.simulate;
            m_spawnDomain->RecordPrepare(context.GetComputeCommandEncoder(), m_graphEmitterIndex, m_runtime->Capacity(),
                                         m_request, discardCpuSpawn, m_resetPending);
            context.RecordComputeDispatch(1, 1, 1, m_runtime->Capacity(), false);
        };
    });

    if (runtime.HasContactRuntime()) {
        graph.AddComputeWorkPass(StageName(namePrefix, "ContactPrepare"), [&](auto &builder) {
            readMeshBuffers(builder);
            builder.ReadStorageBuffer(spawnResources.playingStates);
            builder.ReadStorageBuffer(states);
            contactHashSlots = builder.WriteStorageBuffer(contactHashSlots);
            contactParticleRecordIndices = builder.WriteStorageBuffer(contactParticleRecordIndices);
            contactParticleStates = builder.ReadWrite(contactParticleStates, rhi::PipelineStage::ComputeShader);
            contactWorkItems = builder.WriteStorageBuffer(contactWorkItems);
            contactDispatchIndirect = builder.WriteStorageBuffer(contactDispatchIndirect);
            contactCounters = builder.WriteStorageBuffer(contactCounters);
            contactContinuationJoinStates =
                builder.ReadWrite(contactContinuationJoinStates, rhi::PipelineStage::ComputeShader);
            return [this](rhi::ComputePassContext &context) {
                if (!m_framePending || (!m_request.simulate && !m_contactResetPending) || !m_runtime)
                    return;
                m_runtime->RecordContactPrepare(context.GetComputeCommandEncoder(), m_request.simulationStep,
                                                m_spawnDomain->RuntimeGroup(m_graphEmitterIndex),
                                                m_contactResetPending);
                m_contactResetPending = false;
            };
        });
    }

    if (runtime.HasContinuations()) {
        graph.AddComputeWorkPass(StageName(namePrefix, "ContinuationPrepare"), [&](auto &builder) {
            continuationRecords = builder.ReadWrite(continuationRecords, rhi::PipelineStage::ComputeShader);
            continuationFreeList = builder.ReadWrite(continuationFreeList, rhi::PipelineStage::ComputeShader);
            continuationReadyQueue = builder.ReadWrite(continuationReadyQueue, rhi::PipelineStage::ComputeShader);
            continuationActiveQueueA = builder.ReadWrite(continuationActiveQueueA, rhi::PipelineStage::ComputeShader);
            continuationActiveQueueB = builder.ReadWrite(continuationActiveQueueB, rhi::PipelineStage::ComputeShader);
            continuationCounters = builder.ReadWrite(continuationCounters, rhi::PipelineStage::ComputeShader);
            continuationClassifyIndirect = builder.WriteStorageBuffer(continuationClassifyIndirect);
            continuationDispatchIndirect = builder.WriteStorageBuffer(continuationDispatchIndirect);
            continuationLaneSlots = builder.ReadWrite(continuationLaneSlots, rhi::PipelineStage::ComputeShader);
            continuationJoinStates = builder.ReadWrite(continuationJoinStates, rhi::PipelineStage::ComputeShader);
            return [this](rhi::ComputePassContext &context) {
                if (!m_framePending || !m_runtime || (!m_request.simulate && !m_resetPending))
                    return;
                (void)m_runtime->RecordContinuationPrepare(context.GetComputeCommandEncoder(), m_request.simulationStep,
                                                           m_request.continuationTimeTicks);
            };
        });
    }

    graph.AddComputeWorkPass(StageName(namePrefix, "Init"), [&](auto &builder) {
        readMeshBuffers(builder);
        spawnResources.DeclareInitRead(builder);
        spawnResources.DeclareKernelWrite(builder);
        states = builder.ReadWrite(states, rhi::PipelineStage::ComputeShader);
        freeList = builder.ReadWrite(freeList, rhi::PipelineStage::ComputeShader);
        counters = builder.ReadWrite(counters, rhi::PipelineStage::ComputeShader);
        aliveIndices[0] = builder.ReadWrite(aliveIndices[0], rhi::PipelineStage::ComputeShader);
        aliveIndices[1] = builder.ReadWrite(aliveIndices[1], rhi::PipelineStage::ComputeShader);
        aliveControl = builder.ReadWrite(aliveControl, rhi::PipelineStage::ComputeShader);
        builder.ReadUniformBuffer(transforms);
        builder.ReadStorageBuffer(simulationControl);
        if (runtime.HasContinuations()) {
            continuationRecords = builder.ReadWrite(continuationRecords, rhi::PipelineStage::ComputeShader);
            continuationFreeList = builder.ReadWrite(continuationFreeList, rhi::PipelineStage::ComputeShader);
            continuationActiveQueueA = builder.ReadWrite(continuationActiveQueueA, rhi::PipelineStage::ComputeShader);
            continuationActiveQueueB = builder.ReadWrite(continuationActiveQueueB, rhi::PipelineStage::ComputeShader);
            continuationCounters = builder.ReadWrite(continuationCounters, rhi::PipelineStage::ComputeShader);
            continuationLaneSlots = builder.ReadWrite(continuationLaneSlots, rhi::PipelineStage::ComputeShader);
            continuationJoinStates = builder.ReadWrite(continuationJoinStates, rhi::PipelineStage::ComputeShader);
        }
        return [this](rhi::ComputePassContext &context) {
            if (!m_framePending || !m_request.simulate || !m_runtime || !m_spawnDomain)
                return;
            m_runtime->RecordInitIndirect(
                context.GetComputeCommandEncoder(), m_request.spawnCount, m_request.spawnBaseId,
                m_request.spawnGeneration, m_request.systemSeed, m_request.simulationStep, m_request.deltaTime,
                m_spawnDomain->RuntimeGroup(m_graphEmitterIndex), m_spawnDomain->MetadataBuffer(),
                m_spawnDomain->InitIndirectOffset(m_graphEmitterIndex));
            context.RecordComputeDispatch(0, 0, 0, m_request.spawnCount, true);
        };
    });

    if (runtime.HasContinuations()) {
        graph.AddComputeWorkPass(StageName(namePrefix, "ContinuationClassify"), [&](auto &builder) {
            builder.ReadStorageBuffer(continuationRecords);
            continuationFreeList = builder.ReadWrite(continuationFreeList, rhi::PipelineStage::ComputeShader);
            continuationReadyQueue = builder.ReadWrite(continuationReadyQueue, rhi::PipelineStage::ComputeShader);
            continuationActiveQueueA = builder.ReadWrite(continuationActiveQueueA, rhi::PipelineStage::ComputeShader);
            continuationActiveQueueB = builder.ReadWrite(continuationActiveQueueB, rhi::PipelineStage::ComputeShader);
            continuationCounters = builder.ReadWrite(continuationCounters, rhi::PipelineStage::ComputeShader);
            builder.ReadIndirectBuffer(continuationClassifyIndirect);
            continuationDispatchIndirect = builder.WriteStorageBuffer(continuationDispatchIndirect);
            continuationLaneSlots = builder.ReadWrite(continuationLaneSlots, rhi::PipelineStage::ComputeShader);
            continuationJoinStates = builder.ReadWrite(continuationJoinStates, rhi::PipelineStage::ComputeShader);
            return [this](rhi::ComputePassContext &context) {
                if (!m_framePending || !m_request.simulate || !m_runtime)
                    return;
                (void)m_runtime->RecordContinuationClassify(context.GetComputeCommandEncoder(),
                                                            m_request.simulationStep, m_request.continuationTimeTicks);
            };
        });

        graph.AddComputeWorkPass(StageName(namePrefix, "ContinuationDispatch"), [&](auto &builder) {
            readMeshBuffers(builder);
            spawnResources.DeclareKernelWrite(builder);
            states = builder.ReadWrite(states, rhi::PipelineStage::ComputeShader);
            freeList = builder.ReadWrite(freeList, rhi::PipelineStage::ComputeShader);
            counters = builder.ReadWrite(counters, rhi::PipelineStage::ComputeShader);
            builder.ReadUniformBuffer(transforms);
            builder.ReadStorageBuffer(simulationControl);
            continuationRecords = builder.ReadWrite(continuationRecords, rhi::PipelineStage::ComputeShader);
            continuationFreeList = builder.ReadWrite(continuationFreeList, rhi::PipelineStage::ComputeShader);
            continuationReadyQueue = builder.ReadWrite(continuationReadyQueue, rhi::PipelineStage::ComputeShader);
            continuationActiveQueueA = builder.ReadWrite(continuationActiveQueueA, rhi::PipelineStage::ComputeShader);
            continuationActiveQueueB = builder.ReadWrite(continuationActiveQueueB, rhi::PipelineStage::ComputeShader);
            continuationCounters = builder.ReadWrite(continuationCounters, rhi::PipelineStage::ComputeShader);
            builder.ReadIndirectBuffer(continuationDispatchIndirect);
            continuationLaneSlots = builder.ReadWrite(continuationLaneSlots, rhi::PipelineStage::ComputeShader);
            continuationJoinStates = builder.ReadWrite(continuationJoinStates, rhi::PipelineStage::ComputeShader);
            if (runtime.HasContactRuntime())
                contactContinuationSnapshots =
                    builder.ReadWrite(contactContinuationSnapshots, rhi::PipelineStage::ComputeShader);
            if (runtime.HasContactRuntime())
                contactContinuationJoinStates =
                    builder.ReadWrite(contactContinuationJoinStates, rhi::PipelineStage::ComputeShader);
            return [this](rhi::ComputePassContext &context) {
                if (!m_framePending || !m_request.simulate || !m_runtime)
                    return;
                (void)m_runtime->RecordContinuationDispatch(
                    context.GetComputeCommandEncoder(), m_request.simulationStep, m_request.continuationTimeTicks,
                    m_request.systemSeed, m_request.deltaTime, m_spawnDomain->RuntimeGroup(m_graphEmitterIndex));
            };
        });
    }

    graph.AddComputeWorkPass(StageName(namePrefix, "AlivePrepareUpdate"), [&](auto &builder) {
        readMeshBuffers(builder);
        counters = builder.ReadWrite(counters, rhi::PipelineStage::ComputeShader);
        aliveDispatch = builder.WriteStorageBuffer(aliveDispatch);
        aliveControl = builder.ReadWrite(aliveControl, rhi::PipelineStage::ComputeShader);
        builder.ReadStorageBuffer(simulationControl);
        return [this](rhi::ComputePassContext &context) {
            if (!m_framePending || !m_request.simulate || !m_runtime ||
                ShouldUseFusedUpdateRendering(m_request, *m_runtime))
                return;
            if (!m_runtime->RecordRenderReset(context.GetComputeCommandEncoder(),
                                              m_spawnDomain->RuntimeGroup(m_graphEmitterIndex), false, true, false))
                return;
            context.RecordComputeDispatch(1, 1, 1, 1, false);
        };
    });

    GraphPassHandle simulationTail =
        graph.AddComputeWorkPass(StageName(namePrefix, "Update"), [&](auto &builder) {
            readMeshBuffers(builder);
            spawnResources.DeclareKernelWrite(builder);
            states = builder.ReadWrite(states, rhi::PipelineStage::ComputeShader);
            freeList = builder.ReadWrite(freeList, rhi::PipelineStage::ComputeShader);
            counters = builder.ReadWrite(counters, rhi::PipelineStage::ComputeShader);
            aliveIndices[0] = builder.ReadWrite(aliveIndices[0], rhi::PipelineStage::ComputeShader);
            aliveIndices[1] = builder.ReadWrite(aliveIndices[1], rhi::PipelineStage::ComputeShader);
            builder.ReadIndirectBuffer(aliveDispatch);
            aliveControl = builder.ReadWrite(aliveControl, rhi::PipelineStage::ComputeShader);
            builder.ReadUniformBuffer(transforms);
            builder.ReadStorageBuffer(simulationControl);
            if (runtime.HasContinuations()) {
                continuationRecords = builder.ReadWrite(continuationRecords, rhi::PipelineStage::ComputeShader);
                continuationFreeList = builder.ReadWrite(continuationFreeList, rhi::PipelineStage::ComputeShader);
                continuationActiveQueueA =
                    builder.ReadWrite(continuationActiveQueueA, rhi::PipelineStage::ComputeShader);
                continuationActiveQueueB =
                    builder.ReadWrite(continuationActiveQueueB, rhi::PipelineStage::ComputeShader);
                continuationCounters = builder.ReadWrite(continuationCounters, rhi::PipelineStage::ComputeShader);
                continuationLaneSlots = builder.ReadWrite(continuationLaneSlots, rhi::PipelineStage::ComputeShader);
                continuationJoinStates = builder.ReadWrite(continuationJoinStates, rhi::PipelineStage::ComputeShader);
            }
            if (runtime.HasContactRuntime()) {
                contactRecords = builder.ReadWrite(contactRecords, rhi::PipelineStage::ComputeShader);
                contactParticleRecordIndices =
                    builder.ReadWrite(contactParticleRecordIndices, rhi::PipelineStage::ComputeShader);
                contactParticleStates = builder.ReadWrite(contactParticleStates, rhi::PipelineStage::ComputeShader);
                contactCounters = builder.ReadWrite(contactCounters, rhi::PipelineStage::ComputeShader);
            }
            return [this](rhi::ComputePassContext &context) {
                if (!m_framePending || !m_request.simulate || !m_runtime ||
                    ShouldUseFusedUpdateRendering(m_request, *m_runtime))
                    return;
                const bool indirectDispatch = m_runtime->IsAliveListReady();
                const bool recorded = m_runtime->RecordUpdate(context.GetComputeCommandEncoder(), m_request.systemSeed,
                                                              m_request.simulationStep, m_request.deltaTime,
                                                              m_spawnDomain->RuntimeGroup(m_graphEmitterIndex),
                                                              m_request.collectCollisionDiagnostics);
                if (!recorded)
                    return;
                context.RecordComputeDispatch(
                    indirectDispatch ? 0u : 1u + (m_runtime->Capacity() - 1u) / ParticleGpuRuntime::WorkgroupSize,
                    indirectDispatch ? 0u : 1u, indirectDispatch ? 0u : 1u, m_runtime->Capacity(), indirectDispatch);
                m_runtime->PublishAliveWrite();
            };
        });

    if (runtime.HasContactRuntime()) {
        graph.AddComputeWorkPass(StageName(namePrefix, "ContactSolve"), [&](auto &builder) {
            readMeshBuffers(builder);
            builder.ReadStorageBuffer(spawnResources.playingStates);
            builder.ReadStorageBuffer(states);
            contactRecords = builder.ReadWrite(contactRecords, rhi::PipelineStage::ComputeShader);
            contactHashSlots = builder.ReadWrite(contactHashSlots, rhi::PipelineStage::ComputeShader);
            builder.ReadStorageBuffer(contactParticleRecordIndices);
            contactParticleStates = builder.ReadWrite(contactParticleStates, rhi::PipelineStage::ComputeShader);
            contactWorkItems = builder.ReadWrite(contactWorkItems, rhi::PipelineStage::ComputeShader);
            contactCounters = builder.ReadWrite(contactCounters, rhi::PipelineStage::ComputeShader);
            return [this](rhi::ComputePassContext &context) {
                if (!m_framePending || !m_request.simulate || !m_runtime)
                    return;
                m_runtime->RecordContactSolve(context.GetComputeCommandEncoder(), m_request.simulationStep,
                                              m_spawnDomain->RuntimeGroup(m_graphEmitterIndex));
                context.RecordComputeDispatch(1u + (m_runtime->Capacity() - 1u) / ParticleGpuRuntime::WorkgroupSize, 1,
                                              1, m_runtime->Capacity(), false);
            };
        });

        simulationTail = graph.AddComputeWorkPass(StageName(namePrefix, "ContactDispatch"), [&](auto &builder) {
            readMeshBuffers(builder);
            spawnResources.DeclareKernelWrite(builder);
            builder.ReadUniformBuffer(transforms);
            states = builder.ReadWrite(states, rhi::PipelineStage::ComputeShader);
            freeList = builder.ReadWrite(freeList, rhi::PipelineStage::ComputeShader);
            counters = builder.ReadWrite(counters, rhi::PipelineStage::ComputeShader);
            builder.ReadStorageBuffer(contactRecords);
            builder.ReadStorageBuffer(contactParticleStates);
            builder.ReadStorageBuffer(contactWorkItems);
            builder.ReadIndirectBuffer(contactDispatchIndirect);
            contactCounters = builder.ReadWrite(contactCounters, rhi::PipelineStage::ComputeShader);
            if (runtime.HasContinuations()) {
                continuationRecords = builder.ReadWrite(continuationRecords, rhi::PipelineStage::ComputeShader);
                continuationFreeList = builder.ReadWrite(continuationFreeList, rhi::PipelineStage::ComputeShader);
                continuationActiveQueueA =
                    builder.ReadWrite(continuationActiveQueueA, rhi::PipelineStage::ComputeShader);
                continuationActiveQueueB =
                    builder.ReadWrite(continuationActiveQueueB, rhi::PipelineStage::ComputeShader);
                continuationCounters = builder.ReadWrite(continuationCounters, rhi::PipelineStage::ComputeShader);
                continuationLaneSlots = builder.ReadWrite(continuationLaneSlots, rhi::PipelineStage::ComputeShader);
                continuationJoinStates = builder.ReadWrite(continuationJoinStates, rhi::PipelineStage::ComputeShader);
                contactContinuationSnapshots =
                    builder.ReadWrite(contactContinuationSnapshots, rhi::PipelineStage::ComputeShader);
                contactContinuationJoinStates =
                    builder.ReadWrite(contactContinuationJoinStates, rhi::PipelineStage::ComputeShader);
            }
            return [this](rhi::ComputePassContext &context) {
                if (!m_framePending || !m_request.simulate || !m_runtime)
                    return;
                m_runtime->RecordContactDispatch(context.GetComputeCommandEncoder(), m_request.systemSeed,
                                                 m_request.simulationStep, m_request.deltaTime,
                                                 m_spawnDomain->RuntimeGroup(m_graphEmitterIndex),
                                                 m_request.collectCollisionDiagnostics);
                context.RecordComputeDispatch(0, 0, 0, m_runtime->Capacity(), true);
            };
        });
    }

    m_simulationTailPass = simulationTail;
    auto pending = std::make_unique<PendingAttachment>();
    pending->states = states;
    pending->freeList = freeList;
    pending->counters = counters;
    pending->instances = instances;
    pending->visibility = visibility;
    pending->renderIndices = renderIndices;
    pending->indirect = indirect;
    pending->transforms = transforms;
    pending->simulationControl = simulationControl;
    pending->aliveIndices = aliveIndices;
    pending->aliveDispatch = aliveDispatch;
    pending->aliveControl = aliveControl;
    pending->continuationRecords = continuationRecords;
    pending->continuationFreeList = continuationFreeList;
    pending->continuationActiveQueueA = continuationActiveQueueA;
    pending->continuationActiveQueueB = continuationActiveQueueB;
    pending->continuationCounters = continuationCounters;
    pending->continuationLaneSlots = continuationLaneSlots;
    pending->continuationJoinStates = continuationJoinStates;
    pending->boundsBuffer = boundsBuffer;
    pending->boundsDispatch = boundsDispatch;
    pending->meshBuffers = std::move(meshBuffers);
    m_pendingAttachment = std::move(pending);
    return true;
}

template <typename Graph>
bool ParticleRenderGraph::AttachRenderExport(Graph &graph, ParticleSpawnGraphResources &spawnResources,
                                             const std::string &namePrefix, bool setSubmissionBoundary)
{
    if (IsAttached() || !m_pendingAttachment || !m_runtime || !m_bounds || !m_spawnDomain ||
        !spawnResources.IsValid() || namePrefix.empty())
        return false;

    auto pending = std::move(m_pendingAttachment);
    auto &runtime = *m_runtime;
    auto *ribbonTopology = m_ribbonTopology;
    auto states = pending->states;
    auto freeList = pending->freeList;
    auto counters = pending->counters;
    auto instances = pending->instances;
    auto visibility = pending->visibility;
    auto renderIndices = pending->renderIndices;
    auto indirect = pending->indirect;
    auto transforms = pending->transforms;
    auto simulationControl = pending->simulationControl;
    auto aliveIndices = pending->aliveIndices;
    auto aliveDispatch = pending->aliveDispatch;
    auto aliveControl = pending->aliveControl;
    auto continuationRecords = pending->continuationRecords;
    auto continuationFreeList = pending->continuationFreeList;
    auto continuationActiveQueueA = pending->continuationActiveQueueA;
    auto continuationActiveQueueB = pending->continuationActiveQueueB;
    auto continuationCounters = pending->continuationCounters;
    auto continuationLaneSlots = pending->continuationLaneSlots;
    auto continuationJoinStates = pending->continuationJoinStates;
    auto boundsBuffer = pending->boundsBuffer;
    auto boundsDispatch = pending->boundsDispatch;
    const auto &meshBuffers = pending->meshBuffers;
    std::array<GraphResourceHandle, 2> ribbonIndices{};
    GraphResourceHandle ribbonIndirect;
    GraphResourceHandle ribbonDispatch;
    GraphResourceHandle ribbonHistograms;
    GraphResourceHandle ribbonBlockOffsets;
    GraphResourceHandle ribbonGlobalOffsets;
    const auto readMeshBuffers = [&](auto &builder) {
        for (const auto buffer : meshBuffers)
            builder.ReadStorageBuffer(buffer);
    };
    const auto declareExportSpawn = [&](auto &builder) {
        if (runtime.ExportReadsOnlySpawnDomain())
            spawnResources.DeclareExportRead(builder);
        else
            spawnResources.DeclareKernelWrite(builder);
    };

    const auto renderExportBoundary =
        graph.AddComputeWorkPass(StageName(namePrefix, "RenderReset"), [&](auto &builder) {
            readMeshBuffers(builder);
            counters = builder.ReadWrite(counters, rhi::PipelineStage::ComputeShader);
            indirect = builder.ReadWrite(indirect, rhi::PipelineStage::ComputeShader);
            aliveDispatch = builder.WriteStorageBuffer(aliveDispatch);
            aliveControl = builder.ReadWrite(aliveControl, rhi::PipelineStage::ComputeShader);
            builder.ReadStorageBuffer(simulationControl);
            return [this](rhi::ComputePassContext &context) {
                if (!m_framePending || !m_runtime || (!m_request.render && !m_renderResetPending && !m_resetPending))
                    return;
                if (!m_runtime->RecordRenderReset(
                        context.GetComputeCommandEncoder(), m_spawnDomain->RuntimeGroup(m_graphEmitterIndex),
                        m_request.resetCollisionDiagnostics, ShouldUseFusedUpdateRendering(m_request, *m_runtime)))
                    return;
                context.RecordComputeDispatch(1, 1, 1, 1, false);
                (void)ConsumeRenderResetPending();
            };
        });
    m_renderExportPass = renderExportBoundary;
    if (setSubmissionBoundary)
        graph.SetSubmissionBoundaryBefore(renderExportBoundary);

    if (runtime.SupportsFusedUpdateRendering()) {
        graph.AddComputeWorkPass(StageName(namePrefix, "UpdateRenderingFused"), [&](auto &builder) {
            readMeshBuffers(builder);
            declareExportSpawn(builder);
            states = builder.ReadWrite(states, rhi::PipelineStage::ComputeShader);
            freeList = builder.ReadWrite(freeList, rhi::PipelineStage::ComputeShader);
            counters = builder.ReadWrite(counters, rhi::PipelineStage::ComputeShader);
            instances = builder.ReadWrite(instances, rhi::PipelineStage::ComputeShader);
            visibility = builder.ReadWrite(visibility, rhi::PipelineStage::ComputeShader);
            renderIndices = builder.ReadWrite(renderIndices, rhi::PipelineStage::ComputeShader);
            indirect = builder.ReadWrite(indirect, rhi::PipelineStage::ComputeShader);
            aliveIndices[0] = builder.ReadWrite(aliveIndices[0], rhi::PipelineStage::ComputeShader);
            aliveIndices[1] = builder.ReadWrite(aliveIndices[1], rhi::PipelineStage::ComputeShader);
            builder.ReadIndirectBuffer(aliveDispatch);
            aliveControl = builder.ReadWrite(aliveControl, rhi::PipelineStage::ComputeShader);
            builder.ReadUniformBuffer(transforms);
            builder.ReadStorageBuffer(simulationControl);
            if (runtime.HasContinuations()) {
                continuationRecords = builder.ReadWrite(continuationRecords, rhi::PipelineStage::ComputeShader);
                continuationFreeList = builder.ReadWrite(continuationFreeList, rhi::PipelineStage::ComputeShader);
                continuationActiveQueueA =
                    builder.ReadWrite(continuationActiveQueueA, rhi::PipelineStage::ComputeShader);
                continuationActiveQueueB =
                    builder.ReadWrite(continuationActiveQueueB, rhi::PipelineStage::ComputeShader);
                continuationCounters = builder.ReadWrite(continuationCounters, rhi::PipelineStage::ComputeShader);
                continuationLaneSlots = builder.ReadWrite(continuationLaneSlots, rhi::PipelineStage::ComputeShader);
                continuationJoinStates = builder.ReadWrite(continuationJoinStates, rhi::PipelineStage::ComputeShader);
            }
            return [this](rhi::ComputePassContext &context) {
                if (!m_framePending || !m_runtime || !ShouldUseFusedUpdateRendering(m_request, *m_runtime))
                    return;
                const bool indirectDispatch = m_runtime->IsAliveListReady();
                const bool recorded = m_runtime->RecordUpdateRenderingFused(
                    context.GetComputeCommandEncoder(), m_request.systemSeed, m_request.simulationStep,
                    m_request.deltaTime, m_spawnDomain->RuntimeGroup(m_graphEmitterIndex));
                if (!recorded)
                    return;
                context.RecordComputeDispatch(
                    indirectDispatch ? 0u : 1u + (m_runtime->Capacity() - 1u) / ParticleGpuRuntime::WorkgroupSize,
                    indirectDispatch ? 0u : 1u, indirectDispatch ? 0u : 1u, m_runtime->Capacity(), indirectDispatch);
                m_runtime->PublishAliveWrite();
            };
        });
    }

    graph.AddComputeWorkPass(StageName(namePrefix, "Rendering"), [&](auto &builder) {
        readMeshBuffers(builder);
        declareExportSpawn(builder);
        states = builder.ReadWrite(states, rhi::PipelineStage::ComputeShader);
        freeList = builder.ReadWrite(freeList, rhi::PipelineStage::ComputeShader);
        counters = builder.ReadWrite(counters, rhi::PipelineStage::ComputeShader);
        instances = builder.ReadWrite(instances, rhi::PipelineStage::ComputeShader);
        visibility = builder.ReadWrite(visibility, rhi::PipelineStage::ComputeShader);
        renderIndices = builder.ReadWrite(renderIndices, rhi::PipelineStage::ComputeShader);
        indirect = builder.ReadWrite(indirect, rhi::PipelineStage::ComputeShader);
        builder.ReadStorageBuffer(aliveIndices[0]);
        builder.ReadStorageBuffer(aliveIndices[1]);
        builder.ReadIndirectBuffer(aliveDispatch);
        builder.ReadStorageBuffer(aliveControl);
        builder.ReadUniformBuffer(transforms);
        builder.ReadStorageBuffer(simulationControl);
        if (runtime.HasContinuations()) {
            continuationRecords = builder.ReadWrite(continuationRecords, rhi::PipelineStage::ComputeShader);
            continuationFreeList = builder.ReadWrite(continuationFreeList, rhi::PipelineStage::ComputeShader);
            continuationActiveQueueA = builder.ReadWrite(continuationActiveQueueA, rhi::PipelineStage::ComputeShader);
            continuationActiveQueueB = builder.ReadWrite(continuationActiveQueueB, rhi::PipelineStage::ComputeShader);
            continuationCounters = builder.ReadWrite(continuationCounters, rhi::PipelineStage::ComputeShader);
            continuationLaneSlots = builder.ReadWrite(continuationLaneSlots, rhi::PipelineStage::ComputeShader);
            continuationJoinStates = builder.ReadWrite(continuationJoinStates, rhi::PipelineStage::ComputeShader);
        }
        return [this](rhi::ComputePassContext &context) {
            if (!m_framePending)
                return;
            if (m_request.render && m_runtime) {
                if (ShouldUseFusedUpdateRendering(m_request, *m_runtime))
                    return;
                const bool indirectDispatch = m_runtime->IsAliveListReady();
                if (!m_runtime->RecordRendering(context.GetComputeCommandEncoder(), m_request.systemSeed,
                                                m_request.simulationStep,
                                                m_spawnDomain->RuntimeGroup(m_graphEmitterIndex)))
                    return;
                context.RecordComputeDispatch(
                    indirectDispatch ? 0u : 1u + (m_runtime->Capacity() - 1u) / ParticleGpuRuntime::WorkgroupSize,
                    indirectDispatch ? 0u : 1u, indirectDispatch ? 0u : 1u, m_runtime->Capacity(), indirectDispatch);
            }
        };
    });

    if (ribbonTopology) {
        const uint64_t indexBytes = static_cast<uint64_t>(runtime.Capacity()) * sizeof(uint32_t);
        const uint64_t histogramBytes =
            static_cast<uint64_t>(ribbonTopology->BlockCount()) * ParticleGpuRibbonTopology::Radix * sizeof(uint32_t);
        graph.AddComputeWorkPass(StageName(namePrefix, "RibbonReset"), [&](auto &builder) {
            ribbonIndices = {
                builder.ImportBuffer(StageName(namePrefix, "RibbonIndices0"), ribbonTopology->IndexBuffer(0),
                                     indexBytes),
                builder.ImportBuffer(StageName(namePrefix, "RibbonIndices1"), ribbonTopology->IndexBuffer(1),
                                     indexBytes),
            };
            ribbonIndirect = builder.ImportBuffer(StageName(namePrefix, "RibbonIndirect"),
                                                  ribbonTopology->DrawIndirectBuffer(), IndirectBufferBytes);
            ribbonDispatch = builder.ImportBuffer(StageName(namePrefix, "RibbonDispatch"),
                                                  ribbonTopology->DispatchBuffer(), 3u * sizeof(uint32_t));
            ribbonHistograms = builder.ImportBuffer(StageName(namePrefix, "RibbonHistograms"),
                                                    ribbonTopology->HistogramBuffer(), histogramBytes);
            ribbonBlockOffsets = builder.ImportBuffer(StageName(namePrefix, "RibbonBlockOffsets"),
                                                      ribbonTopology->BlockOffsetBuffer(), histogramBytes);
            ribbonGlobalOffsets =
                builder.ImportBuffer(StageName(namePrefix, "RibbonGlobalOffsets"), ribbonTopology->GlobalOffsetBuffer(),
                                     ParticleGpuRibbonTopology::Radix * sizeof(uint32_t));
            if (!ribbonIndices[0].IsValid() || !ribbonIndices[1].IsValid() || !ribbonIndirect.IsValid() ||
                !ribbonDispatch.IsValid() || !ribbonHistograms.IsValid() || !ribbonBlockOffsets.IsValid() ||
                !ribbonGlobalOffsets.IsValid()) {
                return rhi::ComputePassExecuteCallback{};
            }
            builder.ReadStorageBuffer(indirect);
            builder.ReadStorageBuffer(simulationControl);
            ribbonIndirect = builder.WriteStorageBuffer(ribbonIndirect);
            ribbonDispatch = builder.WriteStorageBuffer(ribbonDispatch);
            return rhi::ComputePassExecuteCallback{[this](rhi::ComputePassContext &context) {
                if (m_framePending && m_request.render && m_ribbonTopology)
                    m_ribbonTopology->RecordReset(context.GetComputeCommandEncoder());
            }};
        });

        graph.AddComputeWorkPass(StageName(namePrefix, "RibbonInitialize"), [&](auto &builder) {
            builder.ReadStorageBuffer(renderIndices);
            builder.ReadStorageBuffer(indirect);
            builder.ReadStorageBuffer(simulationControl);
            builder.ReadIndirectBuffer(ribbonDispatch);
            ribbonIndices[0] = builder.WriteStorageBuffer(ribbonIndices[0]);
            return rhi::ComputePassExecuteCallback{[this](rhi::ComputePassContext &context) {
                if (m_framePending && m_request.render && m_ribbonTopology)
                    m_ribbonTopology->RecordInitialize(context.GetComputeCommandEncoder());
            }};
        });

        for (uint32_t passIndex = 0; passIndex < ParticleGpuRibbonTopology::PassCount; ++passIndex) {
            const uint32_t input = passIndex % 2u;
            const uint32_t output = 1u - input;
            const std::string passPrefix = StageName(namePrefix, "RibbonRadix") + "/" + std::to_string(passIndex);
            graph.AddComputeWorkPass(passPrefix + "/Histogram", [&, passIndex, input](auto &builder) {
                builder.ReadStorageBuffer(instances);
                builder.ReadStorageBuffer(indirect);
                builder.ReadStorageBuffer(simulationControl);
                builder.ReadStorageBuffer(ribbonIndices[input]);
                builder.ReadIndirectBuffer(ribbonDispatch);
                ribbonHistograms = builder.WriteStorageBuffer(ribbonHistograms);
                return rhi::ComputePassExecuteCallback{[this, passIndex](rhi::ComputePassContext &context) {
                    if (m_framePending && m_request.render && m_ribbonTopology)
                        m_ribbonTopology->RecordHistogram(context.GetComputeCommandEncoder(), passIndex);
                }};
            });
            graph.AddComputeWorkPass(passPrefix + "/Scan", [&, passIndex](auto &builder) {
                builder.ReadStorageBuffer(ribbonHistograms);
                builder.ReadStorageBuffer(simulationControl);
                ribbonBlockOffsets = builder.WriteStorageBuffer(ribbonBlockOffsets);
                ribbonGlobalOffsets = builder.WriteStorageBuffer(ribbonGlobalOffsets);
                return rhi::ComputePassExecuteCallback{[this, passIndex](rhi::ComputePassContext &context) {
                    if (m_framePending && m_request.render && m_ribbonTopology)
                        m_ribbonTopology->RecordScan(context.GetComputeCommandEncoder(), passIndex);
                }};
            });
            graph.AddComputeWorkPass(passPrefix + "/Scatter", [&, passIndex, input, output](auto &builder) {
                builder.ReadStorageBuffer(instances);
                builder.ReadStorageBuffer(indirect);
                builder.ReadStorageBuffer(simulationControl);
                builder.ReadStorageBuffer(ribbonIndices[input]);
                builder.ReadStorageBuffer(ribbonHistograms);
                builder.ReadStorageBuffer(ribbonBlockOffsets);
                builder.ReadStorageBuffer(ribbonGlobalOffsets);
                builder.ReadIndirectBuffer(ribbonDispatch);
                ribbonIndices[output] = builder.WriteStorageBuffer(ribbonIndices[output]);
                return rhi::ComputePassExecuteCallback{[this, passIndex](rhi::ComputePassContext &context) {
                    if (m_framePending && m_request.render && m_ribbonTopology)
                        m_ribbonTopology->RecordScatter(context.GetComputeCommandEncoder(), passIndex);
                }};
            });
        }
    }

    graph.AddComputeWorkPass(StageName(namePrefix, "BoundsReset"), [&](auto &builder) {
        builder.ReadStorageBuffer(visibility);
        builder.ReadStorageBuffer(renderIndices);
        builder.ReadStorageBuffer(indirect);
        builder.ReadStorageBuffer(simulationControl);
        boundsBuffer = builder.WriteStorageBuffer(boundsBuffer);
        boundsDispatch = builder.WriteStorageBuffer(boundsDispatch);
        return [this](rhi::ComputePassContext &context) {
            if (!m_framePending || !m_bounds || (!m_request.simulate && !m_request.render && !m_resetPending))
                return;
            m_bounds->RecordReset(context.GetComputeCommandEncoder(), m_request.boundsMode, m_request.manualBoundsLower,
                                  m_request.manualBoundsUpper);
        };
    });

    graph.AddComputeWorkPass(StageName(namePrefix, "BoundsReduce"), [&](auto &builder) {
        builder.ReadStorageBuffer(visibility);
        builder.ReadStorageBuffer(renderIndices);
        builder.ReadStorageBuffer(indirect);
        builder.ReadStorageBuffer(simulationControl);
        boundsBuffer = builder.ReadWrite(boundsBuffer, rhi::PipelineStage::ComputeShader);
        builder.ReadIndirectBuffer(boundsDispatch);
        return [this](rhi::ComputePassContext &context) {
            if (!m_framePending)
                return;
            if (m_bounds && (m_request.simulate || m_request.render || m_resetPending) &&
                (m_request.boundsMode != GpuParticleBoundsMode::Manual || m_resetPending))
                m_bounds->RecordReduce(context.GetComputeCommandEncoder());
            m_lastConsumedFrame = m_request.frameIndex;
            m_lastConsumedSubstep = m_request.substepIndex;
            m_hasConsumedFrame = true;
            m_framePending = false;
            m_resetPending = false;
        };
    });

    m_outputs = {instances, visibility, renderIndices, indirect, boundsBuffer};
    return m_outputs.IsValid();
}

template <typename Graph>
bool ParticleRenderGraph::Attach(Graph &graph, ParticleGpuRuntime &runtime, ParticleGpuBounds &bounds,
                                 ParticleGpuGraphSpawnDomain &spawnDomain,
                                 ParticleSpawnGraphResources &spawnResources, uint32_t graphEmitterIndex,
                                 const std::string &namePrefix, ParticleGpuMigrator *migration,
                                 ParticleGpuRibbonTopology *ribbonTopology)
{
    return AttachSimulation(graph, runtime, bounds, spawnDomain, spawnResources, graphEmitterIndex, namePrefix,
                            migration, ribbonTopology) &&
           AttachRenderExport(graph, spawnResources, namePrefix, true);
}

template bool AttachParticleSpawnDomain(ParticleGpuGraphSpawnDomain &, RhiRenderGraph &, const std::string &,
                                        ParticleSpawnGraphResources &);
template bool ParticleRenderGraph::AttachSimulation(RhiRenderGraph &, ParticleGpuRuntime &, ParticleGpuBounds &,
                                                    ParticleGpuGraphSpawnDomain &, ParticleSpawnGraphResources &,
                                                    uint32_t, const std::string &, ParticleGpuMigrator *,
                                                    ParticleGpuRibbonTopology *);
template bool ParticleRenderGraph::AttachRenderExport(RhiRenderGraph &, ParticleSpawnGraphResources &,
                                                      const std::string &, bool);
template bool ParticleRenderGraph::Attach(RhiRenderGraph &, ParticleGpuRuntime &, ParticleGpuBounds &,
                                          ParticleGpuGraphSpawnDomain &, ParticleSpawnGraphResources &, uint32_t,
                                          const std::string &, ParticleGpuMigrator *, ParticleGpuRibbonTopology *);

// Native integration fixtures append graphics and readback to these declarations.
using VulkanFixtureGraph = vk::VulkanGraphBindings;
template bool AttachParticleSpawnDomain(ParticleGpuGraphSpawnDomain &, VulkanFixtureGraph &, const std::string &,
                                        ParticleSpawnGraphResources &);
template bool ParticleRenderGraph::AttachSimulation(VulkanFixtureGraph &, ParticleGpuRuntime &,
                                                    ParticleGpuBounds &, ParticleGpuGraphSpawnDomain &,
                                                    ParticleSpawnGraphResources &, uint32_t, const std::string &,
                                                    ParticleGpuMigrator *, ParticleGpuRibbonTopology *);
template bool ParticleRenderGraph::AttachRenderExport(VulkanFixtureGraph &, ParticleSpawnGraphResources &,
                                                      const std::string &, bool);
template bool ParticleRenderGraph::Attach(VulkanFixtureGraph &, ParticleGpuRuntime &, ParticleGpuBounds &,
                                          ParticleGpuGraphSpawnDomain &, ParticleSpawnGraphResources &, uint32_t,
                                          const std::string &, ParticleGpuMigrator *, ParticleGpuRibbonTopology *);

bool ParticleRenderGraph::PreserveSchedulingFrom(const ParticleRenderGraph &previous) noexcept
{
    if (!IsAttached() || !previous.IsAttached() || m_runtime != previous.m_runtime || m_bounds != previous.m_bounds ||
        m_spawnDomain != previous.m_spawnDomain || m_graphEmitterIndex != previous.m_graphEmitterIndex ||
        m_ribbonTopology != previous.m_ribbonTopology ||
        (m_migrator != previous.m_migrator && (m_migrator != nullptr || !previous.m_migrationCompleted)))
        return false;
    m_request = previous.m_request;
    m_bootstrapPending = previous.m_bootstrapPending;
    m_contactResetPending = previous.m_contactResetPending;
    if (m_migrator == previous.m_migrator) {
        m_migrationPending = previous.m_migrationPending;
        m_migrationCompleted = previous.m_migrationCompleted;
    }
    m_framePending = previous.m_framePending;
    m_resetPending = previous.m_resetPending;
    m_hasConsumedFrame = previous.m_hasConsumedFrame;
    m_lastConsumedFrame = previous.m_lastConsumedFrame;
    m_lastConsumedSubstep = previous.m_lastConsumedSubstep;
    m_lastRenderStateActive = previous.m_lastRenderStateActive;
    m_renderResetPending = previous.m_renderResetPending;
    return true;
}

bool ParticleRenderGraph::IsFrameRequestValid(const GpuParticleFrameRequest &request) noexcept
{
    if (!std::isfinite(request.deltaTime) || request.deltaTime < 0.0f)
        return false;
    if (request.boundsMode != GpuParticleBoundsMode::Automatic && request.boundsMode != GpuParticleBoundsMode::Manual)
        return false;
    if (request.offscreenPolicy != GpuParticleOffscreenPolicy::AlwaysSimulate &&
        request.offscreenPolicy != GpuParticleOffscreenPolicy::PauseWhenOffscreen)
        return false;
    if (request.boundsMode == GpuParticleBoundsMode::Manual) {
        for (size_t axis = 0; axis < request.manualBoundsLower.size(); ++axis) {
            if (!std::isfinite(request.manualBoundsLower[axis]) || !std::isfinite(request.manualBoundsUpper[axis]) ||
                request.manualBoundsLower[axis] > request.manualBoundsUpper[axis])
                return false;
        }
    }
    return true;
}

bool ParticleRenderGraph::ShouldUseFusedUpdateRendering(const GpuParticleFrameRequest &request,
                                                        const ParticleGpuRuntime &runtime) noexcept
{
    return request.simulate && request.render && runtime.SupportsFusedUpdateRendering();
}

bool ParticleRenderGraph::CanBeginFrame(const GpuParticleFrameRequest &request) const noexcept
{
    if (!IsAttached() || !m_runtime->IsValid() || !IsFrameRequestValid(request) ||
        (m_framePending && !m_resetPending && request.frameIndex == m_request.frameIndex &&
         request.substepIndex <= m_request.substepIndex) ||
        (m_hasConsumedFrame && request.frameIndex == m_lastConsumedFrame &&
         request.substepIndex <= m_lastConsumedSubstep))
        return false;
    return true;
}

bool ParticleRenderGraph::BeginFrame(const GpuParticleFrameRequest &request) noexcept
{
    if (!CanBeginFrame(request))
        return false;
    m_request = request;
    m_renderResetPending = request.render || (m_lastRenderStateActive && !request.render);
    m_lastRenderStateActive = request.render;
    m_framePending = true;
    // A pending reset remains armed while this request replaces the reset-only
    // control state. The next graph execution performs bootstrap and this real
    // frame as one ordered pass chain.
    return true;
}

void ParticleRenderGraph::Reset() noexcept
{
    if (m_migrationPending) {
        m_migrationPending = false;
        m_migrationCompleted = true;
    }
    if (m_runtime)
        m_runtime->RequestBootstrap();
    if (m_runtime)
        m_runtime->RequestContinuationReset();
    m_bootstrapPending = true;
    m_contactResetPending = true;
    // Reset is also the Stop contract. Arm a render-graph execution so the
    // bootstrap pass clears resident counters and indirect draws even when
    // the caller will no longer submit simulation frames after stopping.
    m_request.spawnCount = 0;
    m_request.deltaTime = 0.0f;
    m_request.simulate = false;
    m_request.render = false;
    m_lastRenderStateActive = false;
    m_renderResetPending = true;
    m_framePending = m_runtime != nullptr;
    m_resetPending = m_framePending;
    m_hasConsumedFrame = false;
    m_lastConsumedFrame = 0;
    m_lastConsumedSubstep = 0;
}

bool ParticleRenderGraph::ConsumeMigrationCompletion() noexcept
{
    if (!m_migrationCompleted)
        return false;
    m_migrationCompleted = false;
    m_migrator = nullptr;
    return true;
}

} // namespace infernux::particle
