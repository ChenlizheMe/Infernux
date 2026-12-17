#pragma once

#include <function/renderer/particle/ParticleGpuSystemManager.h>
#include <function/renderer/RhiRenderGraph.h>
#include "ParticleRenderGraph.h"
#include <function/renderer/particle/ParticleComputePipeline.h>
#include <function/renderer/particle/ParticleGpuCollisionScene.h>
#include <function/renderer/particle/ParticleGpuDrawRegistry.h>
#include <function/renderer/particle/ParticleGpuGraphicsProgram.h>
#include <function/renderer/particle/ParticleGpuRenderer.h>

#include "../VulkanFrameSubmission.h"
#include <core/log/InxLog.h>
#include <core/threading/FrameWorkOwner.h>
#include <core/threading/JobSystem.h>
#include <function/renderer/rhi/GpuRetirementQueue.h>
#include <function/renderer/rhi/RhiBuffer.h>
#include <function/renderer/rhi/RhiComputeBuffer.h>
#include <function/renderer/shader/ShaderProgramCode.h>
#include <function/renderer/vk/VkDeviceContext.h>
#include <function/renderer/vk/VkPipelineManager.h>
#include <function/renderer/vk/VkResourceManager.h>
#include <function/renderer/vk/VulkanRhiDevice.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/resources/InxMesh/InxMesh.h>
#include <function/resources/InxSkinnedMesh/InxSkinnedMesh.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace infernux::particle
{

namespace
{

void SetError(std::string *error, std::string message)
{
    if (error)
        *error = std::move(message);
}

struct StateGatherConstants
{
    uint32_t strideWords;
    uint32_t fieldWord;
    uint32_t fieldWords;
    uint32_t aliveSlot;
    uint32_t firstRow;
    uint32_t rowCount;
    uint32_t outputWord;
    uint32_t identityWord;
};

class StateGatherProgram
{
  public:
    static constexpr uint32_t WorkgroupSize = 64;
    static constexpr uint32_t IdentityWords = 3;
    static constexpr uint32_t SkipIdentities = UINT32_MAX;

    StateGatherProgram(rhi::Device &device, const CompiledParticleShader &code, ParticleComputeProgramCache &cache)
        : m_program(device, code, &cache)
    {
    }

    [[nodiscard]] rhi::BindGroupHandle Bind(const ParticleGpuRuntime &runtime, rhi::BufferHandle output,
                                            rhi::BufferHandle identities) const
    {
        return m_program.CreateBindings(
            ParticleBufferBindings({runtime.StateBuffer(), runtime.AliveIndexBuffer(runtime.AliveReadSlot()),
                                    runtime.AliveControlBuffer(), output, identities}));
    }

    void Record(const rhi::ComputeCommandEncoder &encoder, rhi::BindGroupHandle group,
                const StateGatherConstants &constants) const
    {
        m_program.BindGroup(encoder, group, constants);
        encoder.Dispatch((constants.rowCount + WorkgroupSize - 1) / WorkgroupSize);
    }

  private:
    ParticleComputePipeline m_program;
};

struct StateGatherBindings
{
    explicit StateGatherBindings(rhi::Device &device) : device(device)
    {
    }
    ~StateGatherBindings()
    {
        for (const auto group : groups)
            device.Release(group);
    }

    rhi::Device &device;
    std::vector<rhi::BindGroupHandle> groups;
};

bool IsFinite(const GpuParticleTransforms &transforms) noexcept
{
    const auto finite = [](const auto &matrix) {
        return std::all_of(matrix.begin(), matrix.end(), [](float value) { return std::isfinite(value); });
    };
    return finite(transforms.emitterToWorld) && finite(transforms.worldToEmitter) &&
           finite(transforms.simulationToWorld) && finite(transforms.worldToSimulation);
}

struct alignas(16) PackedParticleMeshVertex
{
    std::array<float, 4> position{};
    std::array<float, 4> normal{};
    std::array<float, 4> tangent{};
    std::array<float, 4> color{};
    std::array<float, 4> uv{};
};

struct alignas(16) PackedParticleMeshPrimitive
{
    uint32_t first = 0;
    uint32_t second = 0;
    uint32_t thirdOrCdf = 0;
    uint32_t cdfOrPadding = 0;
};

struct alignas(16) PackedParticleSkinInfluence
{
    std::array<uint32_t, 4> bones{};
    std::array<float, 4> weights{};
};

uint32_t FloatBits(float value) noexcept
{
    uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

} // namespace

struct ParticleGpuSystemManager::Impl
{
    // Prewarm and seek may enqueue thousands of fixed simulation steps. Recording
    // several compiled graph executions into one command buffer erases the
    // sim/export ownership boundary and makes the following frame-slot fence
    // indistinguishable from a GPU hang after Play -> Stop -> Play. Record one
    // compiled execution per submission and drain the remaining exact steps
    // over subsequent frames.
    static constexpr uint32_t MaxQueuedSimulationStepsPerSubmission = 1;

    struct DiagnosticState
    {
        mutable std::mutex mutex;
        std::unordered_map<uint64_t, GpuParticleDiagnosticSnapshot> snapshots;
    };

    struct PendingDiagnostic
    {
        uint64_t requestId = 0;
        uint64_t graphInstanceId = 0;
        uint32_t remainingSampleFrames = 0;
        uint32_t stateSampleCount = 0;
        bool resetPending = true;
    };

    struct MeshResources
    {
        std::shared_ptr<rhi::BufferResource> vertices;
        std::shared_ptr<rhi::BufferResource> indices;
        std::shared_ptr<rhi::BufferResource> samplingTriangles;
        std::shared_ptr<rhi::BufferResource> skinInfluences;
        uint32_t vertexCount = 0;
        uint32_t indexCount = 0;
        uint32_t samplingTriangleCount = 0;
        uint32_t samplingEdgeCount = 0;
    };

    struct MeshUpload
    {
        enum Part : size_t
        {
            Vertices,
            Indices,
            Sampling,
            Skin,
            PartCount
        };

        struct Source
        {
            std::shared_ptr<const MeshGeometry> geometry;
            std::shared_ptr<const InxSkinnedMesh> skinned;
            std::vector<PackedParticleMeshVertex> vertices;
            std::vector<PackedParticleMeshPrimitive> samplingPrimitives;
            std::vector<PackedParticleSkinInfluence> skinInfluences;
            std::shared_ptr<FrameCpuStorageClaim> storage;
            std::string failure;
            uint64_t executionNanoseconds = 0;
            uint32_t samplingTriangleCount = 0;
            uint32_t samplingEdgeCount = 0;

            [[nodiscard]] uint64_t WorkspaceBytes() const
            {
                const uint64_t indices = geometry->indices.size();
                return uint64_t{geometry->vertices.size()} * sizeof(PackedParticleMeshVertex) +
                       (indices + indices / 3) * sizeof(PackedParticleMeshPrimitive) +
                       indices * sizeof(std::pair<uint32_t, uint32_t>) +
                       (skinned ? uint64_t{skinned->influences.size()} * sizeof(PackedParticleSkinInfluence) : 0);
            }
        };

        std::weak_ptr<InxMesh> owner;
        uint64_t generation = 0;
        uint64_t token = 0;
        uint32_t vertexCount = 0;
        uint32_t indexCount = 0;
        uint32_t samplingTriangleCount = 0;
        uint32_t samplingEdgeCount = 0;
        std::shared_ptr<Source> source;
        JobHandle packJob;
        uint64_t packFrame = 0;
        uint64_t packGrant = 0;
        std::array<std::shared_ptr<vk::BufferUploadTicket>, PartCount> tickets;
        std::shared_ptr<MeshResources> resources;
        std::string failure;

        [[nodiscard]] size_t NextPart() const
        {
            for (size_t part = 0; part < tickets.size(); ++part) {
                const auto &ticket = tickets[part];
                if (ticket && ticket->GetSubmittedBytes() < ticket->GetSize())
                    return part;
            }
            return PartCount;
        }

        [[nodiscard]] bool IsCurrent() const
        {
            const auto mesh = owner.lock();
            return mesh && mesh->GetGeneration() == generation;
        }

        void Fail(std::string error)
        {
            source.reset();
            tickets = {};
            failure = std::move(error);
        }
    };

    struct Emitter
    {
        struct Output
        {
            uint64_t id = 0;
            std::string stableId;
            GpuParticleOutputType type = GpuParticleOutputType::Sprite;
            std::shared_ptr<InxMesh> mesh;
            std::shared_ptr<InxMaterial> material;
            std::shared_ptr<const ShaderProgramArtifact> shaderProgram;
            GpuBillboardMaterialState fallbackMaterial;
            ParticleOutputSemantics semantics;
            ParticleRibbonUvMode ribbonUvMode = ParticleRibbonUvMode::Stretch;
            float ribbonUvScale = 1.0f;
            uint32_t flipbookColumns = 1;
            uint32_t flipbookRows = 1;
            std::shared_ptr<ParticleGpuOutputRenderer> renderer;
        };

        uint64_t id = 0;
        uint64_t graphInstanceId = 0;
        uint64_t artifactRevision = 0;
        std::string stableId;
        bool statePreservedOnPublish = false;
        std::unique_ptr<ParticleGpuRuntime> runtime;
        std::unique_ptr<ParticleGpuBounds> bounds;
        std::shared_ptr<ParticleGpuRibbonTopology> ribbonTopology;
        std::shared_ptr<ParticleGpuMigrator> migration;
        std::shared_ptr<Emitter> migrationSource;
        GpuParticleEmitterProgram sourceProgram;
        std::vector<std::shared_ptr<InxTexture>> vectorFields;
        std::vector<uint64_t> vectorFieldGenerations;
        std::vector<uint64_t> observedVectorFieldGenerations;
        std::vector<std::shared_ptr<InxMesh>> meshes;
        std::vector<uint64_t> observedMeshGenerations;
        std::vector<Output> outputs;
        bool hasFrameRequest = false;
        uint64_t lastFrameIndex = 0;
        uint32_t lastSpawnCount = 0;
        bool lastSimulate = false;
        bool lastRender = false;
        bool hasRenderPublication = false;
        std::vector<GpuParticleFrameRequest> queuedFrameRequests;
        GpuParticleOffscreenPolicy lastOffscreenPolicy = GpuParticleOffscreenPolicy::AlwaysSimulate;
        GpuParticleBoundsMode lastBoundsMode = GpuParticleBoundsMode::Automatic;
    };

    struct GraphState
    {
        std::unique_ptr<RhiRenderGraph> graph;
        std::unordered_map<uint64_t, std::shared_ptr<ParticleGpuGraphSpawnDomain>> spawnDomains;
        std::vector<std::unique_ptr<ParticleRenderGraph>> schedulers;
        std::unordered_map<uint64_t, ParticleRenderGraph *> schedulerById;
        uint64_t generation = 0;
        uint32_t renderExportBatch = rhi::InvalidSubmissionBatchIndex;
        bool asyncRecordingActive = false;
        bool asyncPhasePartitioned = false;
    };

    struct StateCaptureRequest
    {
        std::weak_ptr<GpuParticleStateCapture> capture;
        uint32_t firstRow;
        uint32_t rowCount;
        std::vector<GpuParticleStateField> fields;
    };

    struct StateCaptureOutput
    {
        std::shared_ptr<rhi::ComputeBuffer> buffer;
        intervals::Set initialized;
        intervals::Set written;

        bool Prepare(rhi::ComputeHost &host, rhi::ComputeBufferDesc desc)
        {
            auto storage = rhi::ComputeBuffer::TryCreatePrivate(host, desc);
            if (!storage)
                return false;
            buffer = storage->Freeze();
            initialized.emplace_back(0, buffer->GetByteSize());
            written = initialized;
            return true;
        }

        void Publish(rhi::SubmissionTicket completion, rhi::QueueRole writer)
        {
            buffer->GetAllocation()->PublishGraphValue(completion, writer, std::move(initialized), std::move(written));
            buffer->PublishStorage();
        }
    };

    struct StateCaptureDispatch
    {
        StateGatherConstants constants;
        StateCaptureOutput output;
    };

    struct StateCaptureWork
    {
        explicit StateCaptureWork(rhi::Device &device) : bindings(device)
        {
        }

        StateGatherBindings bindings;
        std::shared_ptr<GpuParticleStateCapture> capture;
        std::shared_ptr<Emitter> emitter;
        std::vector<StateCaptureDispatch> fields;
        StateCaptureOutput identities;
        rhi::QueueRole writer = rhi::QueueRole::Count;

        void Publish(rhi::SubmissionTicket completion, FrameWorkOwner &owner, uint64_t estimatedNanoseconds)
        {
            if (writer == rhi::QueueRole::Count || capture->Done())
                return;
            for (size_t i = 0; i < fields.size(); ++i) {
                auto &output = fields[i].output;
                output.Publish(completion, writer);
                if (auto port = capture->ports[i].lock())
                    port->buffer = output.buffer;
            }
            identities.Publish(completion, writer);
            if (auto port = capture->ports.back().lock())
                port->buffer = identities.buffer;
            capture->ports.clear();
            capture->submission = completion;
            (void)owner.RecordAcceptedResource(FrameWorkResource::Gpu, estimatedNanoseconds);
        }
    };

    using EmitterMap = std::map<uint64_t, std::shared_ptr<Emitter>>;
    vk::VkDeviceContext *context = nullptr;
    vk::VkPipelineManager *pipelines = nullptr;
    vk::VkResourceManager *resources = nullptr;
    GpuRetirementQueue *deletionQueue = nullptr;
    ParticleGpuDrawRegistry *drawRegistry = nullptr;
    GpuBillboardTextureResolver textureResolver;
    GpuParticleVectorFieldTextureResolver vectorFieldTextureResolver;
    GpuParticleSkinnedMeshResolver skinnedMeshResolver;
    std::shared_ptr<const GpuParticleCullProgramStorage> cullProgram;
    std::shared_ptr<const GpuParticleSortProgramStorage> sortProgram;
    std::shared_ptr<const GpuParticleBoundsProgramStorage> boundsProgram;
    std::shared_ptr<const GpuParticleMigrationProgramStorage> migrationProgram;
    std::shared_ptr<const GpuParticleSpawnProgramStorage> spawnProgram;
    std::shared_ptr<const GpuParticleRibbonProgramStorage> ribbonTopologyProgram;
    std::shared_ptr<ParticleComputeProgramCache> computePrograms;
    std::unique_ptr<ParticleGpuGraphicsProgramCache> graphicsProgramCache;
    GpuParticleGraphicsPrograms graphicsPrograms;
    CompiledParticleShader stateGatherShader;
    std::unique_ptr<StateGatherProgram> stateGatherProgram;
    std::string stateGatherError;
    std::unique_ptr<ParticleGpuCollisionScene> collisionScene;
    EmitterMap emitters;
    bool requiresCollisionScene = false;
    std::shared_ptr<GraphState> graphState;
    mutable uint64_t nextGraphGeneration = 1;
    mutable std::unordered_map<const InxMesh *, MeshUpload> meshUploads;
    FrameWorkOwner *meshUploadOwner = nullptr;
    FrameWorkOwner::SourceId meshUploadSource = 0;
    mutable uint64_t nextMeshUploadToken = 1;
    uint64_t lastMeshUploadToken = 0;
    uint64_t lastMeshPackToken = 0;
    uint64_t lastMeshPackNanoseconds = 0;
    std::shared_ptr<DiagnosticState> diagnosticState = std::make_shared<DiagnosticState>();
    std::vector<PendingDiagnostic> pendingDiagnostics;
    struct RecordedDiagnostic
    {
        uint64_t requestId;
        std::function<void()> complete;
    };
    std::vector<RecordedDiagnostic> recordedDiagnostics;
    std::vector<StateCaptureRequest> stateCaptures;
    std::vector<std::shared_ptr<StateCaptureWork>> preparedStateCaptures;
    uint64_t nextDiagnosticRequestId = 1;
    uint64_t nextCaptureRequestId = 1;

    [[nodiscard]] bool TryPrepareStateGather()
    {
        if (stateGatherProgram)
            return true;
        if (!stateGatherError.empty())
            return false;
        try {
            if (computePrograms->Prepare(stateGatherShader, false)) {
                stateGatherProgram = std::make_unique<StateGatherProgram>(context->GetRhiDevice(), stateGatherShader,
                                                                          *computePrograms);
                return true;
            }
        } catch (const std::exception &error) {
            stateGatherError = error.what();
        }
        return false;
    }

    void FailDiagnostics(uint64_t graphInstanceId, const char *reason) noexcept
    {
        for (const auto &request : stateCaptures)
            if (const auto capture = request.capture.lock();
                capture && (graphInstanceId == 0 || capture->graphInstanceId == graphInstanceId))
                capture->Cancel("GPU particle source changed before state capture was accepted");
        pendingDiagnostics.erase(std::remove_if(pendingDiagnostics.begin(), pendingDiagnostics.end(),
                                                [graphInstanceId](const auto &request) {
                                                    return graphInstanceId == 0 ||
                                                           request.graphInstanceId == graphInstanceId;
                                                }),
                                 pendingDiagnostics.end());

        std::scoped_lock lock(diagnosticState->mutex);
        for (auto &[requestId, snapshot] : diagnosticState->snapshots) {
            (void)requestId;
            if (snapshot.status != GpuParticleDiagnosticStatus::Pending ||
                (graphInstanceId != 0 && snapshot.graphInstanceId != graphInstanceId))
                continue;
            snapshot.status = GpuParticleDiagnosticStatus::Failed;
            snapshot.error = reason;
        }
    }

    void RecordStateCaptures(VkCommandBuffer commandBuffer, rhi::QueueRole queue)
    {
        if (preparedStateCaptures.empty())
            return;

        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &barrier, 0, nullptr, 0, nullptr);
        auto &device = context->GetRhiDevice();
        vk::VulkanComputeCommandContext computeContext;
        const auto encoder = device.MakeComputeCommandEncoder(computeContext, commandBuffer);
        for (const auto &work : preparedStateCaptures) {
            auto &capture = *work->capture;
            const auto &runtime = *work->emitter->runtime;
            if (capture.Done() || runtime.NeedsBootstrap())
                continue;
            for (const auto &field : work->fields) {
                const auto output = field.output.buffer->GetBuffer();
                // Later dispatches only write their own field. Keep the shared
                // identity buffer out of their descriptor access ranges.
                const auto identities = field.constants.identityWord == StateGatherProgram::SkipIdentities
                                            ? output
                                            : work->identities.buffer->GetBuffer();
                const auto group = stateGatherProgram->Bind(runtime, output, identities);
                if (!group.IsValid()) {
                    capture.Cancel("GPU particle capture binding allocation failed");
                    break;
                }
                work->bindings.groups.push_back(group);
            }
            if (capture.Done())
                continue;
            for (size_t index = 0; index < work->fields.size(); ++index) {
                auto constants = work->fields[index].constants;
                constants.aliveSlot = runtime.AliveReadSlot();
                stateGatherProgram->Record(encoder, work->bindings.groups[index], constants);
            }
            const auto &scheduler = *graphState->schedulerById.at(capture.emitterId);
            capture.sourceFrame = scheduler.LastConsumedFrame();
            capture.sourceSubstep = scheduler.LastConsumedSubstep();
            work->writer = queue;
        }
    }

    [[nodiscard]] bool HasQueuedFrameRequests() const noexcept
    {
        return std::any_of(emitters.begin(), emitters.end(),
                           [](const auto &entry) { return !entry.second->queuedFrameRequests.empty(); });
    }

    [[nodiscard]] bool ArmNextQueuedFrameRequests()
    {
        struct Pending
        {
            std::shared_ptr<Emitter> emitter;
            ParticleRenderGraph *scheduler = nullptr;
            ParticleGpuGraphSpawnDomain *spawnDomain = nullptr;
        };
        std::vector<Pending> pending;
        for (const auto &[id, emitter] : emitters) {
            if (!emitter || emitter->queuedFrameRequests.empty())
                continue;
            const auto scheduler = graphState->schedulerById.find(id);
            const auto domain = graphState->spawnDomains.find(emitter->graphInstanceId);
            if (scheduler == graphState->schedulerById.end() || domain == graphState->spawnDomains.end() ||
                !scheduler->second->CanBeginFrame(emitter->queuedFrameRequests.front()))
                return false;
            pending.push_back({emitter, scheduler->second, domain->second.get()});
        }
        if (pending.empty())
            return false;
        std::vector<bool> previousAcceptance;
        previousAcceptance.reserve(pending.size());
        // Preflight every scheduler before mutating the spawn domain. BeginFrame
        // has no fallible work after CanBeginFrame, so this keeps the graph
        // mark out of a partially accepted batch even if the defensive check
        // below is ever reached.
        for (const auto &entry : pending) {
            const auto emitter = entry.emitter;
            previousAcceptance.push_back(emitter->lastSimulate);
            const auto &request = entry.emitter->queuedFrameRequests.front();
            if (!entry.spawnDomain->SetEmitterAcceptingBurstRequests(entry.emitter->sourceProgram.graphEmitterIndex,
                                                                     request.simulate)) {
                for (size_t rollback = 0; rollback + 1 < previousAcceptance.size(); ++rollback) {
                    (void)pending[rollback].spawnDomain->SetEmitterAcceptingBurstRequests(
                        pending[rollback].emitter->sourceProgram.graphEmitterIndex, previousAcceptance[rollback]);
                }
                return false;
            }
        }
        for (const auto &entry : pending) {
            if (!entry.scheduler->BeginFrame(entry.emitter->queuedFrameRequests.front())) {
                for (size_t rollback = 0; rollback < previousAcceptance.size(); ++rollback) {
                    (void)pending[rollback].spawnDomain->SetEmitterAcceptingBurstRequests(
                        pending[rollback].emitter->sourceProgram.graphEmitterIndex, previousAcceptance[rollback]);
                }
                return false;
            }
        }
        for (const auto &entry : pending)
            entry.spawnDomain->MarkFramePending();
        for (const auto &entry : pending)
            entry.emitter->queuedFrameRequests.erase(entry.emitter->queuedFrameRequests.begin());
        return true;
    }

    void ClearQueuedFrameRequests() noexcept
    {
        for (const auto &[id, emitter] : emitters) {
            (void)id;
            if (emitter)
                emitter->queuedFrameRequests.clear();
        }
    }

    void AbortAsyncRecording() noexcept
    {
        if (graphState)
            graphState->asyncRecordingActive = false;
    }

    void RecordComputeBatches(const GraphState &state, VkCommandBuffer commandBuffer, uint32_t first, uint32_t end)
    {
        auto &device = context->GetRhiDevice();
        vk::VulkanCommandEncoderContext recording;
        const auto encoder = device.MakeCommandEncoder(recording, commandBuffer);
        recording.graphResourceTransitions = true;
        for (uint32_t batch = first; batch < end; ++batch)
            state.graph->RecordComputeBatch(encoder, batch);
    }

    [[nodiscard]] bool RecordPendingGraphExecution(VkCommandBuffer commandBuffer)
    {
        if (!graphState || !graphState->graph || commandBuffer == VK_NULL_HANDLE)
            return false;
        AbortAsyncRecording();
        auto &state = *graphState;
        const auto &plan = state.graph->ComputeSubmissionPlan();
        RecordComputeBatches(state, commandBuffer, 0, static_cast<uint32_t>(plan.batches.size()));
        return true;
    }

    [[nodiscard]] bool RecordPendingUploads(VkCommandBuffer commandBuffer)
    {
        if (requiresCollisionScene && collisionScene) {
            const auto colliders = collisionScene->ColliderBuffer();
            const auto gridReferences = collisionScene->GridColliderIndexBuffer();
            const auto geometry = collisionScene->MeshVertexBuffer();
            for (const auto &[id, emitter] : emitters) {
                (void)id;
                rhi::BindGroupHandle retired;
                if (!emitter->runtime->RefreshCollisionBuffers(colliders, gridReferences, geometry, retired))
                    return false;
                if (retired.IsValid())
                    deletionQueue->Retire([device = &context->GetRhiDevice(), retired] { device->Release(retired); });
            }
            // Also retain raw cold readers in a submission without a new table copy.
            collisionScene->CaptureDeviceConsumer();
        }
        const bool collisionPending = requiresCollisionScene && collisionScene && collisionScene->HasPendingUpload();
        const bool runtimePending = std::any_of(emitters.begin(), emitters.end(), [](const auto &entry) {
            return entry.second->runtime->HasPendingUploads();
        });
        const bool domainPending =
            graphState && std::any_of(graphState->spawnDomains.begin(), graphState->spawnDomains.end(),
                                      [](const auto &entry) { return entry.second->HasPendingUploads(); });
        if (!collisionPending && !runtimePending && !domainPending)
            return true;
        vk::VulkanTransferCommandContext transferContext;
        const auto transfer = context->GetRhiDevice().MakeTransferCommandEncoder(transferContext, commandBuffer);
        // Parameters and playback requests also have GPU writers. Include
        // diagnostic transfers and earlier substeps before targeted overwrites.
        VkMemoryBarrier before{};
        before.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        before.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT |
                               VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        before.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &before, 0, nullptr, 0, nullptr);
        if (collisionPending && !collisionScene->RecordPendingUpload(transfer))
            return false;
        for (const auto &[id, emitter] : emitters) {
            (void)id;
            if (emitter->runtime->HasPendingUploads() && !emitter->runtime->RecordPendingUploads(transfer))
                return false;
        }
        if (graphState) {
            for (const auto &[id, domain] : graphState->spawnDomains) {
                (void)id;
                if (domain->HasPendingUploads() && !domain->RecordPendingUploads(transfer))
                    return false;
            }
        }
        VkMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT;
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                             &barrier, 0, nullptr, 0, nullptr);
        return true;
    }

    void RecordDiagnostics(VkCommandBuffer commandBuffer)
    {
        if (pendingDiagnostics.empty() || !context || !deletionQueue || commandBuffer == VK_NULL_HANDLE)
            return;

        std::vector<PendingDiagnostic> requests;
        for (auto it = pendingDiagnostics.begin(); it != pendingDiagnostics.end();) {
            if (it->remainingSampleFrames != 0) {
                ++it;
                continue;
            }
            requests.push_back(*it);
            it = pendingDiagnostics.erase(it);
        }
        if (requests.empty())
            return;
        auto &device = context->GetRhiDevice();
        vk::VulkanTransferCommandContext transferContext;
        const auto transfer = device.MakeTransferCommandEncoder(transferContext, commandBuffer);

        VkMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0,
                             nullptr, 0, nullptr);

        for (const auto &request : requests) {
            struct EmitterCapture
            {
                GpuParticleEmitterDiagnostic diagnostic;
                uint64_t counterOffset = 0;
                uint64_t counterBytes = 0;
                uint64_t boundsOffset = 0;
                uint64_t spawnMetadataOffset = 0;
                uint64_t spawnDomainStateOffset = 0;
                uint64_t contactCounterOffset = 0;
                uint64_t contactCounterBytes = 0;
                uint32_t contactRecordCapacity = 0;
                uint32_t contactWorkItemCapacity = 0;
                uint64_t stateOffset = 0;
                uint64_t gatherOffset = 0;
                uint64_t stateBytes = 0;
                uint32_t stateStride = 0;
                uint32_t stateSampleCount = 0;
            };
            std::vector<EmitterCapture> emitterCaptures;
            uint64_t stateReadbackBytes = 0;
            for (const auto &[id, emitter] : emitters) {
                if (!emitter || emitter->graphInstanceId != request.graphInstanceId || !emitter->runtime)
                    continue;
                EmitterCapture capture;
                capture.diagnostic.emitterId = id;
                capture.diagnostic.emitterIndex = emitter->sourceProgram.graphEmitterIndex;
                capture.diagnostic.capacity = emitter->runtime->Capacity();
                capture.diagnostic.boundsMode = emitter->lastBoundsMode;
                capture.diagnostic.eventOverflowCounts.resize(emitter->runtime->EventTypeCount());
                capture.diagnostic.eventEnqueueCounts.resize(emitter->runtime->EventTypeCount());
                capture.diagnostic.eventCompleteCounts.resize(emitter->runtime->EventTypeCount());
                capture.counterBytes = emitter->runtime->CounterBufferByteSize();
                if (emitter->runtime->HasContactRuntime()) {
                    capture.contactCounterBytes = sizeof(GpuParticleContactCounters);
                    capture.contactRecordCapacity = emitter->runtime->ContactTelemetry().contactRecordCapacity;
                    capture.contactWorkItemCapacity = emitter->runtime->ContactTelemetry().workItemCapacity;
                }
                if (request.stateSampleCount > 0 && !emitter->runtime->NeedsBootstrap()) {
                    capture.stateStride = emitter->runtime->StateStride();
                    capture.stateSampleCount = std::min(request.stateSampleCount, capture.diagnostic.capacity);
                    capture.stateBytes =
                        capture.stateSampleCount *
                        (uint64_t(capture.stateStride) + StateGatherProgram::IdentityWords * sizeof(uint32_t));
                    capture.gatherOffset = stateReadbackBytes;
                    stateReadbackBytes += capture.stateBytes;
                }
                emitterCaptures.push_back(capture);
            }
            std::sort(emitterCaptures.begin(), emitterCaptures.end(), [](const auto &lhs, const auto &rhs) {
                return lhs.diagnostic.emitterIndex < rhs.diagnostic.emitterIndex;
            });

            uint64_t totalBytes = 0;
            for (const auto &capture : emitterCaptures)
                totalBytes += capture.counterBytes + ParticleGpuBounds::BoundsBufferBytes +
                              sizeof(GpuParticleSpawnMetadata) + sizeof(uint32_t) * 4u + capture.contactCounterBytes +
                              capture.stateBytes;
            constexpr uint64_t MaxDiagnosticStateReadbackBytes = 16ull * 1024ull * 1024ull;
            if (stateReadbackBytes > MaxDiagnosticStateReadbackBytes) {
                std::scoped_lock lock(diagnosticState->mutex);
                auto &snapshot = diagnosticState->snapshots[request.requestId];
                snapshot.status = GpuParticleDiagnosticStatus::Failed;
                snapshot.error = "GPU particle state diagnostic exceeds the 16 MiB bounded readback budget";
                continue;
            }
            if (emitterCaptures.empty() || totalBytes == 0) {
                std::scoped_lock lock(diagnosticState->mutex);
                auto &snapshot = diagnosticState->snapshots[request.requestId];
                snapshot.status = GpuParticleDiagnosticStatus::Inactive;
                snapshot.error = "GPU particle graph is not resident";
                continue;
            }

            constexpr auto queues = rhi::QueueAccessFlags::Graphics | rhi::QueueAccessFlags::Compute;
            rhi::BufferDesc readbackDesc{totalBytes, rhi::BufferUsageFlags::TransferDestination,
                                         rhi::BufferMemory::Readback};
            readbackDesc.queueAccess = queues;
            const auto readbackHandle = device.CreateBuffer(readbackDesc);
            if (!readbackHandle.IsValid()) {
                std::scoped_lock lock(diagnosticState->mutex);
                auto &snapshot = diagnosticState->snapshots[request.requestId];
                snapshot.status = GpuParticleDiagnosticStatus::Failed;
                snapshot.error = "Failed to allocate GPU particle diagnostic readback buffer";
                continue;
            }
            auto readback = std::make_shared<rhi::BufferResource>(device, readbackHandle, totalBytes);

            std::shared_ptr<rhi::BufferResource> gathered;
            std::shared_ptr<StateGatherBindings> gatherBindings;
            if (stateReadbackBytes != 0) {
                rhi::BufferDesc gatherDesc{stateReadbackBytes,
                                           rhi::BufferUsageFlags::Storage | rhi::BufferUsageFlags::TransferSource,
                                           rhi::BufferMemory::DeviceLocal};
                gatherDesc.queueAccess = queues;
                const auto handle = device.CreateBuffer(gatherDesc);
                gathered = std::make_shared<rhi::BufferResource>(device, handle, stateReadbackBytes);
                gatherBindings = std::make_shared<StateGatherBindings>(device);
                if (handle.IsValid() && stateGatherProgram) {
                    for (const auto &capture : emitterCaptures) {
                        if (capture.stateSampleCount != 0) {
                            const auto &runtime = *emitters.at(capture.diagnostic.emitterId)->runtime;
                            gatherBindings->groups.push_back(stateGatherProgram->Bind(runtime, handle, handle));
                        }
                    }
                }
                if (gatherBindings->groups.empty() ||
                    std::any_of(gatherBindings->groups.begin(), gatherBindings->groups.end(),
                                [](auto group) { return !group.IsValid(); })) {
                    std::scoped_lock lock(diagnosticState->mutex);
                    auto &snapshot = diagnosticState->snapshots[request.requestId];
                    snapshot.status = GpuParticleDiagnosticStatus::Failed;
                    snapshot.error = "Failed to prepare GPU particle state gathering";
                    continue;
                }

                vk::VulkanComputeCommandContext computeContext;
                const auto compute = device.MakeComputeCommandEncoder(computeContext, commandBuffer);
                size_t groupIndex = 0;
                for (const auto &capture : emitterCaptures) {
                    if (capture.stateSampleCount == 0)
                        continue;
                    const auto &runtime = *emitters.at(capture.diagnostic.emitterId)->runtime;
                    const auto strideWords = static_cast<uint32_t>(capture.stateStride / sizeof(uint32_t));
                    const auto identityWord = static_cast<uint32_t>(capture.gatherOffset / sizeof(uint32_t));
                    stateGatherProgram->Record(
                        compute, gatherBindings->groups[groupIndex++],
                        {strideWords, 0, strideWords, runtime.AliveReadSlot(), 0, capture.stateSampleCount,
                         identityWord + capture.stateSampleCount * StateGatherProgram::IdentityWords, identityWord});
                }
                barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
            }

            uint64_t offset = 0;
            const auto spawnDomain = graphState ? graphState->spawnDomains.find(request.graphInstanceId)
                                                : decltype(graphState->spawnDomains)::const_iterator{};
            for (auto &capture : emitterCaptures) {
                capture.counterOffset = offset;
                const auto emitter = emitters.find(capture.diagnostic.emitterId);
                transfer.CopyBuffer(emitter->second->runtime->CounterBuffer(), readbackHandle,
                                    {0, offset, capture.counterBytes});
                offset += capture.counterBytes;
                capture.boundsOffset = offset;
                transfer.CopyBuffer(emitter->second->bounds->BoundsBuffer(), readbackHandle,
                                    {0, offset, ParticleGpuBounds::BoundsBufferBytes});
                offset += ParticleGpuBounds::BoundsBufferBytes;
                capture.spawnMetadataOffset = offset;
                if (graphState && spawnDomain != graphState->spawnDomains.end()) {
                    transfer.CopyBuffer(spawnDomain->second->MetadataBuffer(), readbackHandle,
                                        {spawnDomain->second->MetadataOffset(capture.diagnostic.emitterIndex), offset,
                                         sizeof(GpuParticleSpawnMetadata)});
                }
                offset += sizeof(GpuParticleSpawnMetadata);
                capture.spawnDomainStateOffset = offset;
                if (graphState && spawnDomain != graphState->spawnDomains.end()) {
                    const uint64_t slotOffset = uint64_t(capture.diagnostic.emitterIndex) * sizeof(uint32_t);
                    transfer.CopyBuffer(spawnDomain->second->BurstRequestBuffer(), readbackHandle,
                                        {slotOffset, offset, sizeof(uint32_t)});
                    transfer.CopyBuffer(spawnDomain->second->ConsumingBuffer(), readbackHandle,
                                        {slotOffset, offset + sizeof(uint32_t), sizeof(uint32_t)});
                    transfer.CopyBuffer(spawnDomain->second->BurstRequestAcceptanceBuffer(), readbackHandle,
                                        {slotOffset, offset + sizeof(uint32_t) * 2u, sizeof(uint32_t)});
                    transfer.CopyBuffer(spawnDomain->second->EmitterPlayingStateBuffer(), readbackHandle,
                                        {slotOffset, offset + sizeof(uint32_t) * 3u, sizeof(uint32_t)});
                }
                offset += sizeof(uint32_t) * 4u;
                if (capture.contactCounterBytes > 0) {
                    capture.contactCounterOffset = offset;
                    transfer.CopyBuffer(emitter->second->runtime->ContactResources().counters, readbackHandle,
                                        {0, offset, capture.contactCounterBytes});
                    offset += capture.contactCounterBytes;
                }
                if (capture.stateBytes > 0) {
                    capture.stateOffset = offset;
                    transfer.CopyBuffer(gathered->GetBuffer(), readbackHandle,
                                        {capture.gatherOffset, offset, capture.stateBytes});
                    offset += capture.stateBytes;
                }
            }
            const auto state = diagnosticState;
            auto *readbackDevice = static_cast<rhi::Device *>(&device);
            recordedDiagnostics.push_back(
                {request.requestId, [state, readback, gathered, gatherBindings,
                                     emitterCaptures = std::move(emitterCaptures), request, readbackDevice]() mutable {
                     std::vector<uint8_t> bytes(static_cast<size_t>(readback->GetByteSize()));
                     GpuParticleDiagnosticSnapshot result;
                     result.requestId = request.requestId;
                     result.graphInstanceId = request.graphInstanceId;
                     if (!readbackDevice->ReadBuffer(readback->GetBuffer(), 0, bytes.data(), bytes.size())) {
                         result.status = GpuParticleDiagnosticStatus::Failed;
                         result.error = "Failed to read completed GPU particle diagnostic buffer";
                     } else {
                         result.status = GpuParticleDiagnosticStatus::Completed;
                         for (auto &capture : emitterCaptures) {
                             std::array<uint32_t, ParticleGpuRuntime::BaseCounterWordCount> counters{};
                             std::memcpy(counters.data(), bytes.data() + capture.counterOffset, sizeof(counters));
                             capture.diagnostic.freeCount = std::min(counters[0], capture.diagnostic.capacity);
                             capture.diagnostic.aliveCount = capture.diagnostic.capacity - capture.diagnostic.freeCount;
                             capture.diagnostic.visibleCount = counters[1];
                             capture.diagnostic.droppedCount = counters[2];
                             capture.diagnostic.initializedSpawnCount = counters[3];
                             capture.diagnostic.collisionHitCount = counters[4];
                             capture.diagnostic.collisionResponseCount = counters[5];
                             capture.diagnostic.collisionTriggerCount = counters[6];
                             capture.diagnostic.collisionEnterCount = counters[7];
                             capture.diagnostic.collisionStayCount = counters[8];
                             capture.diagnostic.collisionExitCount = counters[9];
                             std::memcpy(&capture.diagnostic.collisionMaxOutwardSpeed, &counters[10], sizeof(float));
                             std::memcpy(&capture.diagnostic.collisionMaxTangentSpeed, &counters[11], sizeof(float));
                             capture.diagnostic.collisionCandidateOverflowCount = counters[12];
                             if (!capture.diagnostic.eventOverflowCounts.empty()) {
                                 const size_t eventCount = capture.diagnostic.eventOverflowCounts.size();
                                 const size_t eventBytes = eventCount * sizeof(uint32_t);
                                 const auto *eventCounters =
                                     bytes.data() + capture.counterOffset +
                                     ParticleGpuRuntime::EventCounterWordOffset * sizeof(uint32_t);
                                 std::memcpy(capture.diagnostic.eventOverflowCounts.data(), eventCounters, eventBytes);
                                 std::memcpy(capture.diagnostic.eventEnqueueCounts.data(), eventCounters + eventBytes,
                                             eventBytes);
                                 std::memcpy(capture.diagnostic.eventCompleteCounts.data(),
                                             eventCounters + eventBytes * 2u, eventBytes);
                             }
                             std::array<uint32_t, 8> encodedBounds{};
                             std::memcpy(encodedBounds.data(), bytes.data() + capture.boundsOffset,
                                         sizeof(encodedBounds));
                             capture.diagnostic.boundsValid = encodedBounds[6] != 0u;
                             if (capture.diagnostic.boundsValid) {
                                 const auto decodeOrderedFloat = [](uint32_t ordered) {
                                     const uint32_t bits =
                                         (ordered & 0x80000000u) != 0u ? (ordered ^ 0x80000000u) : ~ordered;
                                     float value = 0.0f;
                                     std::memcpy(&value, &bits, sizeof(value));
                                     return value;
                                 };
                                 for (size_t axis = 0; axis < 3; ++axis) {
                                     capture.diagnostic.boundsLower[axis] = decodeOrderedFloat(encodedBounds[axis]);
                                     capture.diagnostic.boundsUpper[axis] = decodeOrderedFloat(encodedBounds[axis + 3]);
                                 }
                             }
                             GpuParticleSpawnMetadata spawnMetadata{};
                             std::memcpy(&spawnMetadata, bytes.data() + capture.spawnMetadataOffset,
                                         sizeof(spawnMetadata));
                             capture.diagnostic.preparedSpawnCount = spawnMetadata.count;
                             capture.diagnostic.preparedSpawnBaseId = spawnMetadata.baseId;
                             capture.diagnostic.preparedSpawnGeneration = spawnMetadata.generation;
                             capture.diagnostic.spawnOverflowCount = spawnMetadata.overflowCount;
                             capture.diagnostic.acceptedSpawnTotal = spawnMetadata.acceptedSpawnTotal;
                             std::array<uint32_t, 4> spawnDomainState{};
                             std::memcpy(spawnDomainState.data(), bytes.data() + capture.spawnDomainStateOffset,
                                         sizeof(spawnDomainState));
                             capture.diagnostic.queuedBurstCount = spawnDomainState[0];
                             capture.diagnostic.consumingBurstCount = spawnDomainState[1];
                             capture.diagnostic.acceptingBurstRequests = spawnDomainState[2] != 0u;
                             capture.diagnostic.gpuEmitterPlaying = spawnDomainState[3] != 0u;
                             if (capture.contactCounterBytes > 0) {
                                 GpuParticleContactCounters contactCounters{};
                                 std::memcpy(&contactCounters, bytes.data() + capture.contactCounterOffset,
                                             sizeof(contactCounters));
                                 capture.diagnostic.contactOverflowCount = contactCounters.contactOverflow;
                                 capture.diagnostic.contactWorkItemOverflowCount = contactCounters.workItemOverflow;
                                 capture.diagnostic.contactCurrentSimulationStep =
                                     contactCounters.currentSimulationStep;
                                 capture.diagnostic.contactResetSerial = contactCounters.resetSerial;
                                 capture.diagnostic.contactCurrentRecordCount =
                                     std::min(contactCounters.currentRecordCount, capture.contactRecordCapacity);
                                 capture.diagnostic.contactWorkItemCount =
                                     std::min(contactCounters.workItemCount, capture.contactWorkItemCapacity);
                                 capture.diagnostic.contactMaxPerParticle = contactCounters.maxContactsPerParticle;
                                 capture.diagnostic.multiContactParticleCount =
                                     contactCounters.multiContactParticleCount;
                                 capture.diagnostic.contactRetainedOrderHash = contactCounters.retainedOrderHash;
                                 capture.diagnostic.contactDroppedOrderHash = contactCounters.droppedOrderHash;
                                 capture.diagnostic.contactMinParticleIndex = contactCounters.minParticleIndex;
                                 capture.diagnostic.contactMaxParticleIndex = contactCounters.maxParticleIndex;
                             }
                             if (capture.stateBytes > 0 && capture.stateSampleCount > 0) {
                                 const size_t wordsPerState = capture.stateStride / sizeof(uint32_t);
                                 const auto *first = bytes.data() + capture.stateOffset;
                                 const auto *states = first + capture.stateSampleCount *
                                                                  StateGatherProgram::IdentityWords * sizeof(uint32_t);
                                 for (uint32_t row = 0; row < capture.stateSampleCount; ++row) {
                                     std::array<uint32_t, StateGatherProgram::IdentityWords> identity;
                                     std::memcpy(identity.data(), first + row * sizeof(identity), sizeof(identity));
                                     if ((identity[2] & 1u) == 0u)
                                         continue;
                                     GpuParticleEmitterDiagnostic::StateSample sample;
                                     sample.slotIndex = identity[0];
                                     sample.spawnGeneration = identity[1];
                                     sample.lifecycleFlags = identity[2];
                                     sample.words.resize(wordsPerState);
                                     std::memcpy(sample.words.data(), states + row * capture.stateStride,
                                                 capture.stateStride);
                                     capture.diagnostic.stateSamples.push_back(std::move(sample));
                                 }
                             }
                             result.emitters.push_back(capture.diagnostic);
                         }
                     }
                     std::scoped_lock lock(state->mutex);
                     const auto found = state->snapshots.find(request.requestId);
                     if (found != state->snapshots.end() &&
                         found->second.status == GpuParticleDiagnosticStatus::Pending)
                         found->second = std::move(result);
                 }});
        }
    }

    static void PackMeshUpload(MeshUpload::Source &payload)
    {
        const auto &sourceVertices = payload.geometry->vertices;
        const auto &sourceIndices = payload.geometry->indices;
        if (sourceVertices.empty() || sourceIndices.empty() || sourceIndices.size() % 3 != 0 ||
            sourceIndices.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
            std::any_of(sourceIndices.begin(), sourceIndices.end(),
                        [&](uint32_t index) { return index >= sourceVertices.size(); })) {
            payload.failure = "GPU particle Mesh output requires valid indexed geometry";
            return;
        }

        auto &vertices = payload.vertices;
        vertices.reserve(sourceVertices.size());
        for (const auto &source : sourceVertices) {
            PackedParticleMeshVertex vertex;
            vertex.position = {source.pos.x, source.pos.y, source.pos.z, 1.0f};
            vertex.normal = {source.normal.x, source.normal.y, source.normal.z, 0.0f};
            vertex.tangent = {source.tangent.x, source.tangent.y, source.tangent.z, source.tangent.w};
            vertex.color = {source.color.x, source.color.y, source.color.z, 1.0f};
            vertex.uv = {source.texCoord.x, source.texCoord.y, 0.0f, 0.0f};
            vertices.push_back(vertex);
        }
        auto &skinInfluences = payload.skinInfluences;
        if (const auto &skinned = payload.skinned; skinned) {
            if (skinned->influences.size() != sourceVertices.size()) {
                payload.failure = "GPU particle Skinned Mesh influence count does not match its vertices";
                return;
            }
            skinInfluences.reserve(skinned->influences.size());
            for (const auto &source : skinned->influences) {
                PackedParticleSkinInfluence influence;
                influence.bones = source.boneIndex;
                influence.weights = source.weight;
                skinInfluences.push_back(influence);
            }
        }
        auto &samplingPrimitives = payload.samplingPrimitives;
        samplingPrimitives.reserve(sourceIndices.size() + sourceIndices.size() / 3);
        double cumulativeArea = 0.0;
        for (size_t index = 0; index < sourceIndices.size(); index += 3) {
            const uint32_t first = sourceIndices[index];
            const uint32_t second = sourceIndices[index + 1];
            const uint32_t third = sourceIndices[index + 2];
            const glm::vec3 edgeA = sourceVertices[second].pos - sourceVertices[first].pos;
            const glm::vec3 edgeB = sourceVertices[third].pos - sourceVertices[first].pos;
            const double area = static_cast<double>(glm::length(glm::cross(edgeA, edgeB))) * 0.5;
            if (!std::isfinite(area) || area <= 1.0e-12)
                continue;
            cumulativeArea += area;
            samplingPrimitives.push_back({first, second, third, FloatBits(static_cast<float>(cumulativeArea))});
        }
        const size_t samplingTriangleCount = samplingPrimitives.size();
        if (samplingTriangleCount == 0 || !std::isfinite(cumulativeArea) || cumulativeArea <= 0.0) {
            payload.failure = "GPU particle Mesh sampling requires non-degenerate triangles";
            return;
        }
        const float inverseArea = static_cast<float>(1.0 / cumulativeArea);
        for (size_t index = 0; index < samplingTriangleCount; ++index) {
            float cumulative = 0.0f;
            std::memcpy(&cumulative, &samplingPrimitives[index].cdfOrPadding, sizeof(cumulative));
            samplingPrimitives[index].cdfOrPadding = FloatBits(cumulative * inverseArea);
        }
        samplingPrimitives[samplingTriangleCount - 1].cdfOrPadding = FloatBits(1.0f);

        std::vector<std::pair<uint32_t, uint32_t>> uniqueEdges;
        uniqueEdges.reserve(sourceIndices.size());
        for (size_t index = 0; index < sourceIndices.size(); index += 3) {
            const std::array<uint32_t, 3> triangle = {sourceIndices[index], sourceIndices[index + 1],
                                                      sourceIndices[index + 2]};
            for (size_t edge = 0; edge < triangle.size(); ++edge) {
                const uint32_t first = triangle[edge];
                const uint32_t second = triangle[(edge + 1) % triangle.size()];
                if (first != second)
                    uniqueEdges.emplace_back(std::min(first, second), std::max(first, second));
            }
        }
        std::sort(uniqueEdges.begin(), uniqueEdges.end());
        uniqueEdges.erase(std::unique(uniqueEdges.begin(), uniqueEdges.end()), uniqueEdges.end());
        double cumulativeLength = 0.0;
        for (const auto &[first, second] : uniqueEdges) {
            const double length =
                static_cast<double>(glm::length(sourceVertices[second].pos - sourceVertices[first].pos));
            if (!std::isfinite(length) || length <= 1.0e-12)
                continue;
            cumulativeLength += length;
            samplingPrimitives.push_back({first, second, FloatBits(static_cast<float>(cumulativeLength)), 0u});
        }
        const size_t samplingEdgeCount = samplingPrimitives.size() - samplingTriangleCount;
        if (samplingEdgeCount == 0 || !std::isfinite(cumulativeLength) || cumulativeLength <= 0.0) {
            payload.failure = "GPU particle Mesh edge sampling requires non-degenerate edges";
            return;
        }
        const float inverseLength = static_cast<float>(1.0 / cumulativeLength);
        for (size_t index = samplingTriangleCount; index < samplingPrimitives.size(); ++index) {
            float cumulative = 0.0f;
            std::memcpy(&cumulative, &samplingPrimitives[index].thirdOrCdf, sizeof(cumulative));
            samplingPrimitives[index].thirdOrCdf = FloatBits(cumulative * inverseLength);
        }
        samplingPrimitives.back().thirdOrCdf = FloatBits(1.0f);
        payload.samplingTriangleCount = static_cast<uint32_t>(samplingTriangleCount);
        payload.samplingEdgeCount = static_cast<uint32_t>(samplingEdgeCount);
    }

    static void RunMeshPack(MeshUpload::Source &payload)
    {
        const auto start = std::chrono::steady_clock::now();
        try {
            PackMeshUpload(payload);
        } catch (const std::exception &exception) {
            payload.failure = std::string("GPU particle Mesh packing failed: ") + exception.what();
        }
        payload.skinned.reset();
        if (payload.storage) {
            payload.storage->ReduceTo(payload.vertices.capacity() * sizeof(PackedParticleMeshVertex) +
                                      payload.samplingPrimitives.capacity() * sizeof(PackedParticleMeshPrimitive) +
                                      payload.skinInfluences.capacity() * sizeof(PackedParticleSkinInfluence));
        }
        payload.executionNanoseconds =
            (std::max)(uint64_t{1}, static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                              std::chrono::steady_clock::now() - start)
                                                              .count()));
    }

    void PrepareMeshUploadTickets(MeshUpload &upload) const
    {
        const auto &payload = *upload.source;
        if (!payload.failure.empty()) {
            upload.Fail(payload.failure);
            return;
        }
        upload.vertexCount = static_cast<uint32_t>(payload.vertices.size());
        upload.indexCount = static_cast<uint32_t>(payload.geometry->indices.size());
        upload.samplingTriangleCount = payload.samplingTriangleCount;
        upload.samplingEdgeCount = payload.samplingEdgeCount;
        // Inline simulation runs on Graphics while large systems may use Compute.
        constexpr auto queueAccess = rhi::QueueAccessFlags::Graphics | rhi::QueueAccessFlags::Compute;
        const auto makeTicket = [this, queueAccess](size_t bytes) {
            return resources->CreateBufferUpload(bytes, rhi::BufferUsageFlags::Storage, queueAccess);
        };
        upload.tickets[MeshUpload::Vertices] = makeTicket(payload.vertices.size() * sizeof(PackedParticleMeshVertex));
        upload.tickets[MeshUpload::Indices] = makeTicket(payload.geometry->indices.size() * sizeof(uint32_t));
        upload.tickets[MeshUpload::Sampling] =
            makeTicket(payload.samplingPrimitives.size() * sizeof(PackedParticleMeshPrimitive));
        if (!payload.skinInfluences.empty())
            upload.tickets[MeshUpload::Skin] =
                makeTicket(payload.skinInfluences.size() * sizeof(PackedParticleSkinInfluence));
    }

    bool AppendMeshUpload(MeshUpload &upload, size_t part, VkDeviceSize bytes) const
    {
        const auto &payload = *upload.source;
        const std::array<const void *, MeshUpload::PartCount> sources{
            payload.vertices.data(), payload.geometry->indices.data(), payload.samplingPrimitives.data(),
            payload.skinInfluences.data()};
        const auto &ticket = upload.tickets[part];
        const auto offset = ticket->GetSubmittedBytes();
        const auto *data = static_cast<const std::byte *>(sources[part]) + offset;
        constexpr auto unit = sizeof(uint32_t);
        const std::initializer_list<vk::BufferUploadTicket *> destinations{upload.tickets[MeshUpload::Indices].get(),
                                                                           upload.tickets[MeshUpload::Sampling].get(),
                                                                           upload.tickets[MeshUpload::Skin].get()};
        if (!resources->TryAppendBufferUpload(ticket, data, bytes, meshUploadOwner, bytes == unit,
                                              meshUploadOwner ? unit : 0,
                                              part == MeshUpload::Vertices && offset == 0 && meshUploadOwner
                                                  ? destinations
                                                  : std::initializer_list<vk::BufferUploadTicket *>{}))
            return false;
        if (upload.NextPart() == MeshUpload::PartCount)
            upload.source.reset();
        return true;
    }

    void PollMeshUploads()
    {
        resources->PollGpuUploads();
        for (auto it = meshUploads.begin(); it != meshUploads.end();) {
            auto &upload = it->second;
            const bool current = upload.IsCurrent();
            if (upload.packJob.IsValid()) {
                if (!upload.packJob.IsComplete()) {
                    if (!current && !upload.packJob.IsCancellationRequested())
                        upload.packJob.Cancel();
                    ++it;
                    continue;
                }
                upload.packJob = {};
                FinishMeshPack(upload, current);
            }
            if (current)
                ++it;
            else
                it = meshUploads.erase(it);
        }
    }

    void FinishMeshPack(MeshUpload &upload, bool current)
    {
        const auto elapsed = upload.source->executionNanoseconds;
        if (elapsed) {
            lastMeshPackNanoseconds = elapsed;
            meshUploadOwner->ObserveResource(FrameWorkResource::Cpu, elapsed, upload.packFrame, upload.packGrant);
        }
        if (!current)
            return;
        try {
            if (elapsed)
                PrepareMeshUploadTickets(upload);
            else
                upload.Fail("GPU particle Mesh packing was canceled");
        } catch (const std::exception &exception) {
            upload.Fail(std::string("GPU particle Mesh upload failed: ") + exception.what());
        }
    }

    bool StartMeshPack(MeshUpload &upload)
    {
        auto &owner = *meshUploadOwner;
        if (!owner.CanAdmitResource(FrameWorkResource::Cpu, lastMeshPackNanoseconds, true))
            return false;
        auto &payload = upload.source;
        payload->storage = owner.TryReserveCpuStorage(payload->WorkspaceBytes());
        if (!payload->storage)
            return false;
        // The worker owns only immutable input snapshots and its private output.
        if (JobSystem::IsAvailable() && !JobSystem::Get().IsInline()) {
            upload.packJob = JobSystem::Get().Schedule([payload] { RunMeshPack(*payload); }, JobDomain::Render,
                                                       JobPriority::Low, JobAffinity::WorkerOnly);
        } else {
            RunMeshPack(*payload);
        }
        upload.packFrame = owner.Opportunity();
        upload.packGrant = owner.RecordAcceptedResource(FrameWorkResource::Cpu, lastMeshPackNanoseconds);
        if (!upload.packJob.IsValid())
            FinishMeshPack(upload, true);
        return true;
    }

    [[nodiscard]] std::shared_ptr<MeshResources> ResolveMeshResources(const std::shared_ptr<InxMesh> &mesh,
                                                                      bool &uploadPending, std::string *error) const
    {
        if (!mesh) {
            SetError(error, "GPU particle Mesh resource binding requires a loaded Mesh asset");
            return {};
        }
        if (!resources) {
            SetError(error, "GPU particle Mesh resource service is unavailable");
            return {};
        }
        if (!meshUploadOwner) {
            for (auto it = meshUploads.begin(); it != meshUploads.end();) {
                if (it->second.IsCurrent())
                    ++it;
                else
                    it = meshUploads.erase(it);
            }
        }
        auto &upload = meshUploads[mesh.get()];
        if (!upload.IsCurrent() && !upload.packJob.IsValid()) {
            upload = {};
            upload.owner = mesh;
            upload.generation = mesh->GetGeneration();
            upload.token = nextMeshUploadToken++;
            try {
                upload.source = std::make_shared<MeshUpload::Source>();
                upload.source->geometry = mesh->GetGeometrySnapshot();
                upload.source->skinned = mesh->GetSkinnedData();
                if (meshUploadOwner) {
                    const auto bytes = upload.source->WorkspaceBytes();
                    const auto limit = meshUploadOwner->CpuStorageLimit();
                    if (bytes > limit) {
                        upload.Fail("GPU particle Mesh packing requires " + std::to_string(bytes) +
                                    " bytes, exceeding the CPU storage limit of " + std::to_string(limit) + " bytes");
                    } else {
                        meshUploadOwner->Wake(meshUploadSource);
                    }
                } else {
                    RunMeshPack(*upload.source);
                    PrepareMeshUploadTickets(upload);
                    for (size_t part = 0; part < upload.tickets.size(); ++part) {
                        if (const auto &ticket = upload.tickets[part]; ticket)
                            (void)AppendMeshUpload(upload, part, ticket->GetSize());
                    }
                }
            } catch (const std::exception &exception) {
                upload.Fail(std::string("GPU particle Mesh upload failed: ") + exception.what());
            }
        }
        if (!upload.failure.empty()) {
            SetError(error, upload.failure);
            return {};
        }
        if (upload.resources)
            return upload.resources;
        try {
            if (upload.source || !std::all_of(upload.tickets.begin(), upload.tickets.end(), [this](const auto &ticket) {
                    return !ticket || resources->TryPublishBufferUpload(ticket);
                })) {
                uploadPending = true;
                SetError(error, "GPU particle Mesh upload is pending");
                return {};
            }
            auto result = std::make_shared<MeshResources>();
            result->vertices = resources->GetPublishedRhiBuffer(upload.tickets[MeshUpload::Vertices]);
            result->indices = resources->GetPublishedRhiBuffer(upload.tickets[MeshUpload::Indices]);
            result->samplingTriangles = resources->GetPublishedRhiBuffer(upload.tickets[MeshUpload::Sampling]);
            if (upload.tickets[MeshUpload::Skin])
                result->skinInfluences = resources->GetPublishedRhiBuffer(upload.tickets[MeshUpload::Skin]);
            result->vertexCount = upload.vertexCount;
            result->indexCount = upload.indexCount;
            result->samplingTriangleCount = upload.samplingTriangleCount;
            result->samplingEdgeCount = upload.samplingEdgeCount;
            if (!result->vertices || !result->vertices->IsValid() || !result->indices || !result->indices->IsValid() ||
                !result->samplingTriangles || !result->samplingTriangles->IsValid() ||
                (upload.tickets[MeshUpload::Skin] && (!result->skinInfluences || !result->skinInfluences->IsValid())))
                throw std::runtime_error("upload produced invalid RHI buffers");
            upload.resources = result;
            return result;
        } catch (const std::exception &exception) {
            upload.Fail(std::string("GPU particle Mesh publication failed: ") + exception.what());
            SetError(error, upload.failure);
            return {};
        }
    }

    [[nodiscard]] bool PrepareMeshUploads(const GpuParticleEmitterProgram &program, bool &waiting,
                                          std::string *error) const
    {
        const auto prepare = [&](const std::shared_ptr<InxMesh> &mesh) {
            bool pending = false;
            if (ResolveMeshResources(mesh, pending, error))
                return true;
            waiting = pending;
            return pending;
        };
        for (const auto &interface : program.meshInterfaces) {
            if (!prepare(interface.mesh))
                return false;
        }
        for (const auto &output : program.outputs) {
            if (output.type == GpuParticleOutputType::Mesh && !prepare(output.mesh))
                return false;
        }
        return true;
    }

    static void CaptureMeshRevisions(const GpuParticleEmitterProgram &program,
                                     std::vector<std::shared_ptr<InxMesh>> &meshes, std::vector<uint64_t> &generations)
    {
        meshes.clear();
        generations.clear();
        std::unordered_set<const InxMesh *> seen;
        const auto append = [&](const std::shared_ptr<InxMesh> &mesh) {
            if (!mesh || !seen.insert(mesh.get()).second)
                return;
            meshes.push_back(mesh);
            generations.push_back(mesh->GetGeneration());
        };
        for (const auto &interface : program.meshInterfaces)
            append(interface.mesh);
        for (const auto &output : program.outputs)
            append(output.mesh);
    }

    [[nodiscard]] bool BuildRuntimeDesc(const GpuParticleEmitterProgram &program, GpuEmitterDesc &runtimeDesc,
                                        std::vector<std::shared_ptr<InxTexture>> &vectorFields,
                                        std::vector<uint64_t> &vectorFieldGenerations, bool &uploadPending,
                                        std::string *error, GpuParticleTextureRequest request) const
    {
        runtimeDesc.capacity = program.capacity;
        runtimeDesc.stateStride = program.stateStride;
        runtimeDesc.eventTypeCount = program.eventTypeCount;
        runtimeDesc.collisionEnabled = program.collisionEnabled;
        runtimeDesc.supportsFusedUpdateRendering = program.supportsFusedUpdateRendering;
        runtimeDesc.exportReadsOnlySpawnDomain = program.exportReadsOnlySpawnDomain;
        runtimeDesc.shaderTargets = program.shaderTargets.get();
        runtimeDesc.programCache = computePrograms;
        runtimeDesc.continuation.capacity = program.continuationCapacity;
        if (program.continuationCapacity > 0) {
            runtimeDesc.continuation.recordStride = program.continuationRecordStride;
            runtimeDesc.continuation.laneCount = program.continuationLaneCount;
            runtimeDesc.continuation.joinCount = program.continuationJoinCount;
            runtimeDesc.continuation.program = program.continuationProgram;
        }
        if (program.collisionEnabled) {
            if (!collisionScene || !collisionScene->IsValid()) {
                SetError(error, "GPU particle collision scene is not initialized");
                return false;
            }
            runtimeDesc.collisionSceneHeader = collisionScene->HeaderBuffer();
            runtimeDesc.collisionSceneColliders = collisionScene->ColliderBuffer();
            runtimeDesc.collisionSceneGridOffsets = collisionScene->GridOffsetBuffer();
            runtimeDesc.collisionSceneGridColliderIndices = collisionScene->GridColliderIndexBuffer();
            runtimeDesc.collisionSceneMeshVertices = collisionScene->MeshVertexBuffer();
            runtimeDesc.collisionSceneMeshIndices = collisionScene->MeshIndexBuffer();
            runtimeDesc.collisionSceneMeshBvhNodes = collisionScene->MeshBvhBuffer();
        }
        runtimeDesc.meshInterfaces.reserve(program.meshInterfaces.size());
        for (const auto &mesh : program.meshInterfaces) {
            const auto meshResources = ResolveMeshResources(mesh.mesh, uploadPending, error);
            if (!meshResources)
                return false;
            GpuMeshInterfaceDesc runtimeMesh;
            runtimeMesh.stableId = mesh.stableId;
            runtimeMesh.interfaceIndex = mesh.interfaceIndex;
            runtimeMesh.metadataOffsetWords = mesh.metadataOffsetWords;
            runtimeMesh.vertexBinding = mesh.vertexBinding;
            runtimeMesh.triangleBinding = mesh.triangleBinding;
            runtimeMesh.influenceBinding = mesh.influenceBinding;
            runtimeMesh.paletteBinding = mesh.paletteBinding;
            runtimeMesh.worldSpace = mesh.worldSpace;
            runtimeMesh.meshToSpace = mesh.meshToSpace;
            runtimeMesh.vertexCount = meshResources->vertexCount;
            runtimeMesh.triangleCount = meshResources->samplingTriangleCount;
            runtimeMesh.edgeCount = meshResources->samplingEdgeCount;
            runtimeMesh.vertices = meshResources->vertices->GetBuffer();
            runtimeMesh.triangles = meshResources->samplingTriangles->GetBuffer();
            runtimeMesh.vertexBufferBytes = meshResources->vertices->GetByteSize();
            runtimeMesh.triangleBufferBytes = meshResources->samplingTriangles->GetByteSize();
            if (mesh.skinnedRendererHandle) {
                if (!skinnedMeshResolver) {
                    SetError(error, "GPU particle SkinnedMeshRenderer resolver is unavailable");
                    return false;
                }
                const auto snapshot = skinnedMeshResolver(mesh.skinnedRendererHandle());
                if (!snapshot || !snapshot->mesh || snapshot->mesh.get() != mesh.mesh.get() || !snapshot->model ||
                    !snapshot->currentPalette || snapshot->currentPalette->empty() ||
                    snapshot->currentPalette->size() != snapshot->model->skeleton.bones.size() ||
                    !meshResources->skinInfluences || !meshResources->skinInfluences->IsValid()) {
                    SetError(error, "GPU particle SkinnedMeshRenderer source has no valid live skin pose");
                    return false;
                }
                runtimeMesh.worldSpace = true;
                runtimeMesh.meshToSpace = snapshot->sourceToWorld;
                runtimeMesh.boneCount = static_cast<uint32_t>(snapshot->currentPalette->size());
                runtimeMesh.poseRevision = snapshot->revision;
                runtimeMesh.influences = meshResources->skinInfluences->GetBuffer();
                runtimeMesh.influenceBufferBytes = meshResources->skinInfluences->GetByteSize();
                runtimeMesh.initialPalette.assign(snapshot->currentPalette->begin(), snapshot->currentPalette->end());
            }
            runtimeMesh.keepAlive = meshResources;
            runtimeDesc.meshInterfaces.push_back(std::move(runtimeMesh));
        }

        runtimeDesc.vectorFields.metadataBinding = program.vectorFields.metadataBinding;
        runtimeDesc.vectorFields.interfaceStrideWords = program.vectorFields.interfaceStrideWords;
        runtimeDesc.vectorFields.vectorFields.reserve(program.vectorFields.vectorFields.size());
        runtimeDesc.vectorFields.textureParameters.reserve(program.vectorFields.textureParameters.size());
        const size_t sampledTextureCount =
            program.vectorFields.vectorFields.size() + program.vectorFields.textureParameters.size();
        vectorFields.reserve(sampledTextureCount);
        vectorFieldGenerations.reserve(sampledTextureCount);
        std::unordered_set<std::string> stableIds;
        for (const auto &field : program.vectorFields.vectorFields) {
            const TextureSemantic expectedSemantic = field.kind == GpuVectorFieldDesc::Kind::SignedDistanceField
                                                         ? TextureSemantic::SignedDistanceField
                                                         : TextureSemantic::VectorField;
            if (field.stableId.empty() || !stableIds.insert(field.stableId).second || !field.texture ||
                field.texture->GetDimension() != TextureDimension::Texture3D ||
                field.texture->GetSemantic() != expectedSemantic || field.texture->GetGuid().empty() ||
                !vectorFieldTextureResolver) {
                SetError(error, "GPU particle volume bindings require unique identities and matching Texture3D assets");
                return false;
            }
            auto lease =
                vectorFieldTextureResolver(field.texture->GetGuid(), field.linearFiltering, field.repeat, request);
            if (lease.status != GpuBillboardTextureStatus::Ready || !lease.texture.IsValid() ||
                !lease.sampler.IsValid() || !lease.gpuView || !lease.gpuView->IsValid()) {
                uploadPending = lease.status == GpuBillboardTextureStatus::Pending;
                SetError(error, uploadPending ? "GPU particle volume texture upload is pending"
                                              : "GPU particle volume texture upload failed");
                return false;
            }
            GpuVectorFieldDesc runtimeField;
            runtimeField.kind = field.kind;
            runtimeField.interfaceIndex = field.interfaceIndex;
            runtimeField.textureBinding = field.textureBinding;
            runtimeField.worldSpace = field.worldSpace;
            runtimeField.fieldToSpace = field.fieldToSpace;
            runtimeField.vectorScale = field.vectorScale;
            runtimeField.texture = lease.texture;
            runtimeField.sampler = lease.sampler;
            runtimeField.keepAlive = std::move(lease.gpuView);
            runtimeDesc.vectorFields.vectorFields.push_back(std::move(runtimeField));
            vectorFields.push_back(field.texture);
            vectorFieldGenerations.push_back(field.texture->GetGeneration());
        }
        std::unordered_set<std::string> parameterIds;
        for (size_t index = 0; index < program.vectorFields.textureParameters.size(); ++index) {
            const auto &parameter = program.vectorFields.textureParameters[index];
            if (parameter.stableId.empty() || !parameterIds.insert(parameter.stableId).second ||
                parameter.resourceIndex != index || parameter.textureGuid.empty() || !textureResolver) {
                SetError(error, "GPU particle Texture2D parameter bindings require unique identities");
                return false;
            }
            auto lease = textureResolver(parameter.textureGuid, parameter.stableId, request);
            if (lease.status != GpuBillboardTextureStatus::Ready || !lease.texture.IsValid() ||
                !lease.sampler.IsValid() || !lease.gpuView || !lease.gpuView->IsValid()) {
                uploadPending = lease.status == GpuBillboardTextureStatus::Pending;
                SetError(error, uploadPending ? "GPU particle sampled texture upload is pending"
                                              : "GPU particle Texture2D parameter upload failed");
                return false;
            }
            GpuTexture2DParameterDesc runtimeParameter;
            runtimeParameter.resourceIndex = parameter.resourceIndex;
            runtimeParameter.parameterSlot = parameter.parameterSlot;
            runtimeParameter.textureBinding = parameter.textureBinding;
            runtimeParameter.texture = lease.texture;
            runtimeParameter.sampler = lease.sampler;
            runtimeParameter.keepAlive = std::move(lease.gpuView);
            runtimeDesc.vectorFields.textureParameters.push_back(std::move(runtimeParameter));
            vectorFields.push_back(parameter.texture);
            vectorFieldGenerations.push_back(parameter.texture ? parameter.texture->GetGeneration() : 0);
        }
        runtimeDesc.externalTensors.reserve(program.externalTensors.size());
        for (const auto &ext : program.externalTensors) {
            if (!ext.buffer) {
                SetError(error, "GPU particle ExternalTensorInterface buffer is missing");
                return false;
            }
            const auto allocation = ext.buffer->GetAllocation();
            if (!allocation || !allocation->GetBuffer().IsValid() || ext.byteOffset > allocation->GetByteSize()) {
                SetError(error, "GPU particle ExternalTensorInterface buffer allocation is invalid");
                return false;
            }
            const uint64_t avail = allocation->GetByteSize() - ext.byteOffset;
            const uint64_t bytes = ext.byteSize != 0 ? ext.byteSize : avail;
            if (bytes == 0 || bytes > avail) {
                SetError(error, "GPU particle ExternalTensorInterface byte range exceeds buffer allocation");
                return false;
            }
            GpuExternalTensorDesc runtimeExt;
            runtimeExt.stableId = ext.stableId;
            runtimeExt.bindingSlot = ext.bindingSlot;
            runtimeExt.buffer = allocation->GetBuffer();
            runtimeExt.byteOffset = ext.byteOffset;
            runtimeExt.byteSize = bytes;
            runtimeExt.keepAlive = allocation;
            runtimeDesc.externalTensors.push_back(std::move(runtimeExt));
        }
        return true;
    }

    [[nodiscard]] std::shared_ptr<ParticleGpuOutputRenderer>
    CreateOutputRenderer(const Emitter &emitter, const GpuParticleOutputProgram &output, bool &uploadPending,
                         std::string *error) const
    {
        GpuParticleRendererDesc desc;
        desc.type = output.type;
        desc.geometry = graphicsPrograms.at(static_cast<size_t>(output.type));
        desc.surface = output.shaderProgram;
        desc.material = output.material;
        desc.materialState = output.fallbackMaterial;
        desc.semantics = output.semantics;
        desc.instances = emitter.runtime->InstanceBuffer();
        desc.renderIndices = emitter.runtime->RenderIndexBuffer();
        desc.flipbookColumns = output.flipbookColumns;
        desc.flipbookRows = output.flipbookRows;
        desc.ribbon = emitter.ribbonTopology;
        desc.ribbonUvMode = output.ribbonUvMode;
        desc.ribbonUvScale = output.ribbonUvScale;
        desc.textureResolver = textureResolver;
        desc.retirement = deletionQueue;
        desc.programCache = graphicsProgramCache.get();
        if (output.type == GpuParticleOutputType::Mesh) {
            const auto mesh = ResolveMeshResources(output.mesh, uploadPending, error);
            if (!mesh)
                return {};
            desc.meshOwner = mesh;
            desc.meshVertices = {mesh->vertices->GetBuffer(), mesh->vertices->GetByteSize()};
            desc.meshIndices = {mesh->indices->GetBuffer(), mesh->indices->GetByteSize()};
            desc.indexCount = mesh->indexCount;
            if (output.mesh) {
                const glm::vec3 maxCorner =
                    glm::max(glm::abs(output.mesh->GetBoundsMin()), glm::abs(output.mesh->GetBoundsMax()));
                const float originRadius = glm::length(maxCorner);
                if (std::isfinite(originRadius) && originRadius > 0.0f)
                    desc.visibilityRadiusScale = std::max(1.0f, originRadius / 1.41421356f);
            }
        }
        auto renderer = std::make_shared<ParticleGpuRenderer>();
        return renderer->Create(context->GetRhiDevice(), desc) ? renderer : nullptr;
    }

    [[nodiscard]] bool PreflightEmitterProgram(const GpuParticleEmitterProgram &program,
                                               const std::shared_ptr<Emitter> &previous, std::string *error) const
    {
        if (program.id == 0 || program.graphInstanceId == 0 || program.stableId.empty() ||
            program.artifactRevision == 0 || program.capacity == 0 || program.stateStride == 0) {
            SetError(error,
                     "GPU particle program graph identity, emitter identity, revision, capacity, and state stride "
                     "must be valid");
            return false;
        }
        if (!HasParticleSimulationTargets(program.shaderTargets.get(), program.supportsFusedUpdateRendering)) {
            SetError(error, "GPU particle program is missing a compiled Slang compute stage");
            return false;
        }
        const auto &continuation = program.continuationProgram;
        const bool hasContinuationKernels = continuation.prepare || continuation.classify || continuation.dispatch;
        if ((program.continuationCapacity == 0) != !hasContinuationKernels ||
            program.continuationCapacity > ParticleGpuContinuationRuntime::MaximumCapacity ||
            (program.continuationCapacity > 0 &&
             (program.continuationRecordStride < sizeof(GpuParticleContinuationRecord) ||
              program.continuationRecordStride > ParticleGpuContinuationRuntime::MaximumRecordStride ||
              program.continuationRecordStride % 16 != 0)) ||
            (program.continuationCapacity > 0 &&
             (program.continuationLaneCount == 0 ||
              program.continuationLaneCount > ParticleGpuContinuationRuntime::MaximumLaneCount ||
              program.continuationJoinCount > ParticleGpuContinuationRuntime::MaximumJoinCount)) ||
            (program.continuationCapacity > 0 && !continuation.IsValid())) {
            SetError(
                error,
                "GPU particle continuation capacity, record stride, static lane/join counts and "
                "Prepare/Classify/Dispatch Slang artifacts must be supplied together and satisfy the bounded runtime "
                "contract");
            return false;
        }
        if (program.outputs.empty()) {
            SetError(error, "GPU particle program requires at least one rendering output");
            return false;
        }

        const bool needsRibbon = std::any_of(program.outputs.begin(), program.outputs.end(), [](const auto &output) {
            return output.type == GpuParticleOutputType::Ribbon;
        });
        if (needsRibbon && (!ribbonTopologyProgram || !ribbonTopologyProgram->IsValid())) {
            SetError(error, "GPU particle Ribbon topology is unavailable");
            return false;
        }

        std::unordered_set<uint64_t> outputIds;
        std::unordered_set<std::string> outputStableIds;
        outputIds.reserve(program.outputs.size());
        outputStableIds.reserve(program.outputs.size());
        for (const auto &output : program.outputs) {
            if (output.id == 0 || output.stableId.empty() || !outputIds.insert(output.id).second ||
                !outputStableIds.insert(output.stableId).second) {
                SetError(error, "GPU particle output identity must be valid and unique per emitter");
                return false;
            }
            if (static_cast<size_t>(output.type) >= graphicsPrograms.size() ||
                !graphicsPrograms[static_cast<size_t>(output.type)] || !output.shaderProgram ||
                !output.shaderProgram->IsValid() || !output.shaderProgram->compilation ||
                output.shaderProgram->domain != ShaderProgramDomain::ParticleSprite) {
                SetError(error, "GPU particle outputs require prepared geometry and a compiled particle material");
                return false;
            }
            if (!output.semantics.IsValid()) {
                SetError(error, "GPU particle output '" + output.stableId + "' has invalid rendering semantics");
                return false;
            }
            if (output.semantics.receiveSceneLighting &&
                !output.shaderProgram->FindVariant(ShaderCompileTarget::ForwardPlus)) {
                SetError(error, "GPU particle output '" + output.stableId +
                                    "' requires a linked Particle Forward+ shader variant when Receive Scene "
                                    "Lighting is enabled");
                return false;
            }
            if (output.type == GpuParticleOutputType::Mesh && !output.mesh) {
                SetError(error, "GPU particle mesh output '" + output.stableId + "' requires a loaded mesh");
                return false;
            }
            if (output.type == GpuParticleOutputType::Ribbon &&
                (!std::isfinite(output.ribbonUvScale) || output.ribbonUvScale <= 0.0f)) {
                SetError(error,
                         "GPU particle Ribbon output '" + output.stableId + "' requires a positive finite UV scale");
                return false;
            }
            if (output.type != GpuParticleOutputType::Ribbon && output.semantics.sortMode != ParticleSortMode::None &&
                (!sortProgram || !sortProgram->IsValid())) {
                SetError(error, "GPU particle sorting kernels are unavailable");
                return false;
            }
        }
        if (!cullProgram || !cullProgram->IsValid()) {
            SetError(error, "GPU particle view-culling kernels are unavailable");
            return false;
        }
        if (program.preserveState &&
            (!previous || previous->id != program.id || previous->graphInstanceId != program.graphInstanceId ||
             previous->stableId != program.stableId)) {
            SetError(error, "GPU particle state preservation requires the same live emitter identity");
            return false;
        }
        return true;
    }

    [[nodiscard]] std::shared_ptr<Emitter> CreateEmitter(const GpuParticleEmitterProgram &program,
                                                         const std::shared_ptr<Emitter> &previous, bool &uploadPending,
                                                         std::string *error) const
    {
        // ApplyGraphs preflights every candidate before any private runtime is
        // built. Keep validation in that single pass, including preserveState.
        const bool needsRibbon = std::any_of(program.outputs.begin(), program.outputs.end(), [](const auto &output) {
            return output.type == GpuParticleOutputType::Ribbon;
        });

        auto emitter = std::make_shared<Emitter>();
        emitter->id = program.id;
        emitter->graphInstanceId = program.graphInstanceId;
        emitter->artifactRevision = program.artifactRevision;
        emitter->stableId = program.stableId;
        emitter->statePreservedOnPublish = program.preserveState;
        if (program.preserveState) {
            emitter->hasFrameRequest = previous->hasFrameRequest;
            emitter->lastRender = previous->lastRender;
            emitter->hasRenderPublication = previous->hasRenderPublication;
            emitter->lastFrameIndex = previous->lastFrameIndex;
            emitter->lastSimulate = previous->lastSimulate;
            emitter->lastSpawnCount = previous->lastSpawnCount;
        }
        emitter->runtime = std::make_unique<ParticleGpuRuntime>();

        GpuEmitterDesc runtimeDesc;
        if (!BuildRuntimeDesc(program, runtimeDesc, emitter->vectorFields, emitter->vectorFieldGenerations,
                              uploadPending, error, GpuParticleTextureRequest::Prepare))
            return {};
        emitter->observedVectorFieldGenerations = emitter->vectorFieldGenerations;
        CaptureMeshRevisions(program, emitter->meshes, emitter->observedMeshGenerations);
        emitter->sourceProgram = program;
        auto &device = context->GetRhiDevice();
        const bool requiresMigration = program.preserveState && program.migration.has_value();
        const bool runtimeCreated = requiresMigration ? emitter->runtime->Create(device, runtimeDesc)
                                    : program.preserveState
                                        ? emitter->runtime->CreateCompatible(device, runtimeDesc, *previous->runtime)
                                        : emitter->runtime->Create(device, runtimeDesc);
        if (!runtimeCreated) {
            SetError(error, program.preserveState
                                ? "GPU particle state ABI is incompatible with the requested hot reload"
                                : "failed to create GPU particle simulation runtime");
            return {};
        }
        if (requiresMigration) {
            const auto &migration = *program.migration;
            if (!migrationProgram || !migrationProgram->IsValid() ||
                migration.sourceStride != previous->runtime->StateStride() ||
                migration.destinationStride != emitter->runtime->StateStride()) {
                SetError(error, "GPU particle migration descriptor does not match the live state ABI");
                return {};
            }
            GpuParticleMigrationDesc migrationDesc;
            migrationDesc.sourceCapacity = previous->runtime->Capacity();
            migrationDesc.destinationCapacity = emitter->runtime->Capacity();
            migrationDesc.sourceStride = migration.sourceStride;
            migrationDesc.destinationStride = migration.destinationStride;
            migrationDesc.sourceStates = previous->runtime->StateBuffer();
            migrationDesc.sourceCounters = previous->runtime->CounterBuffer();
            migrationDesc.sourceCounterByteSize = previous->runtime->CounterBufferByteSize();
            migrationDesc.destinationStates = emitter->runtime->StateBuffer();
            migrationDesc.destinationFreeList = emitter->runtime->FreeListBuffer();
            migrationDesc.destinationCounters = emitter->runtime->CounterBuffer();
            migrationDesc.destinationAliveIndices = emitter->runtime->AliveIndexBuffer(0);
            migrationDesc.destinationAliveControl = emitter->runtime->AliveControlBuffer();
            migrationDesc.copyRanges = migration.copyRanges;
            migrationDesc.defaultStateWords = migration.defaultStateWords;
            migrationDesc.program = migrationProgram->View();
            migrationDesc.programCache = computePrograms.get();
            emitter->migration = std::make_shared<ParticleGpuMigrator>();
            if (!emitter->migration->Create(device, migrationDesc)) {
                SetError(error, "failed to create GPU particle state migrator");
                return {};
            }
            emitter->migrationSource = previous;
        } else if (program.preserveState && previous && previous->migration &&
                   emitter->runtime->SharesStateWith(*previous->runtime)) {
            // A compatible publication can arrive before a previously recorded
            // layout migration reaches the next frame boundary (Save followed
            // immediately by Play is the common case). The resident buffers are
            // shared, so the pending migration transaction must follow them;
            // dropping it would bootstrap the uninitialized destination state.
            emitter->migration = previous->migration;
            emitter->migrationSource = previous->migrationSource;
        }
        if (!boundsProgram || !boundsProgram->IsValid()) {
            SetError(error, "GPU particle bounds kernels are unavailable");
            return {};
        }
        emitter->bounds = std::make_unique<ParticleGpuBounds>();
        GpuParticleBoundsDesc boundsDesc;
        boundsDesc.capacity = emitter->runtime->Capacity();
        boundsDesc.visibility = emitter->runtime->VisibilityBuffer();
        boundsDesc.sourceIndices = emitter->runtime->RenderIndexBuffer();
        boundsDesc.sourceIndirectArguments = emitter->runtime->IndirectBuffer();
        boundsDesc.simulationControl = emitter->runtime->SimulationControlBuffer();
        boundsDesc.program = boundsProgram->View();
        boundsDesc.programCache = computePrograms.get();
        if (!emitter->bounds->Create(device, boundsDesc)) {
            SetError(error, "failed to create GPU particle bounds reducer");
            return {};
        }
        if (needsRibbon) {
            GpuParticleRibbonDesc ribbonDesc;
            ribbonDesc.capacity = emitter->runtime->Capacity();
            ribbonDesc.instances = emitter->runtime->InstanceBuffer();
            ribbonDesc.sourceIndices = emitter->runtime->RenderIndexBuffer();
            ribbonDesc.sourceIndirectArguments = emitter->runtime->IndirectBuffer();
            ribbonDesc.simulationControl = emitter->runtime->SimulationControlBuffer();
            ribbonDesc.program = ribbonTopologyProgram->View();
            ribbonDesc.programCache = computePrograms.get();
            emitter->ribbonTopology = std::make_shared<ParticleGpuRibbonTopology>();
            if (!emitter->ribbonTopology->Create(device, ribbonDesc)) {
                SetError(error, "failed to create GPU-resident Ribbon topology");
                return {};
            }
        }

        emitter->outputs.reserve(program.outputs.size());
        for (const auto &output : program.outputs) {
            auto renderer = CreateOutputRenderer(*emitter, output, uploadPending, error);
            if (!renderer) {
                if (!error || error->empty())
                    SetError(error,
                             "failed to create GPU particle output renderer for output '" + output.stableId + "'");
                return {};
            }
            Emitter::Output emitterOutput;
            emitterOutput.id = output.id;
            emitterOutput.stableId = output.stableId;
            emitterOutput.type = output.type;
            emitterOutput.mesh = output.mesh;
            emitterOutput.material = output.material;
            emitterOutput.shaderProgram = output.shaderProgram;
            emitterOutput.fallbackMaterial = output.fallbackMaterial;
            emitterOutput.semantics = output.semantics;
            if (output.type == GpuParticleOutputType::Ribbon)
                emitterOutput.semantics.sortMode = ParticleSortMode::None;
            emitterOutput.ribbonUvMode = output.ribbonUvMode;
            emitterOutput.ribbonUvScale = output.ribbonUvScale;
            emitterOutput.flipbookColumns = output.flipbookColumns;
            emitterOutput.flipbookRows = output.flipbookRows;
            emitterOutput.renderer = std::move(renderer);
            emitter->outputs.push_back(std::move(emitterOutput));
        }
        return emitter;
    }

    [[nodiscard]] bool RefreshResources(Emitter &emitter)
    {
        if (emitter.vectorFields.empty() && emitter.meshes.empty())
            return true;
        std::vector<uint64_t> currentVectorFieldGenerations;
        currentVectorFieldGenerations.reserve(emitter.vectorFields.size());
        bool textureChanged = emitter.vectorFields.size() != emitter.observedVectorFieldGenerations.size();
        for (size_t index = 0; index < emitter.vectorFields.size(); ++index) {
            const uint64_t generation = emitter.vectorFields[index] ? emitter.vectorFields[index]->GetGeneration() : 0;
            currentVectorFieldGenerations.push_back(generation);
            textureChanged = textureChanged || index >= emitter.observedVectorFieldGenerations.size() ||
                             generation != emitter.observedVectorFieldGenerations[index];
        }
        std::vector<uint64_t> currentMeshGenerations;
        currentMeshGenerations.reserve(emitter.meshes.size());
        bool meshChanged = emitter.meshes.size() != emitter.observedMeshGenerations.size();
        for (size_t index = 0; index < emitter.meshes.size(); ++index) {
            const uint64_t generation = emitter.meshes[index] ? emitter.meshes[index]->GetGeneration() : 0;
            currentMeshGenerations.push_back(generation);
            meshChanged = meshChanged || index >= emitter.observedMeshGenerations.size() ||
                          generation != emitter.observedMeshGenerations[index];
        }
        if (!textureChanged && !meshChanged)
            return true;

        std::string error;
        GpuEmitterDesc runtimeDesc;
        std::vector<std::shared_ptr<InxTexture>> vectorFields;
        std::vector<uint64_t> vectorFieldGenerations;
        auto replacement = std::make_unique<ParticleGpuRuntime>();
        bool uploadPending = false;
        const bool meshesReady =
            !meshChanged || (PrepareMeshUploads(emitter.sourceProgram, uploadPending, &error) && !uploadPending);
        const bool descriptorValid =
            meshesReady && BuildRuntimeDesc(emitter.sourceProgram, runtimeDesc, vectorFields, vectorFieldGenerations,
                                            uploadPending, &error, GpuParticleTextureRequest::Poll);
        const bool replacementCreated =
            descriptorValid && replacement->CreateCompatible(context->GetRhiDevice(), runtimeDesc, *emitter.runtime);
        const auto rememberHardFailure = [&]() {
            emitter.observedVectorFieldGenerations = currentVectorFieldGenerations;
            emitter.observedMeshGenerations = currentMeshGenerations;
        };
        if (!replacementCreated || !deletionQueue) {
            if (!uploadPending) {
                rememberHardFailure();
                INXLOG_WARN("GPU particle resource refresh kept last-known-good emitter '", emitter.stableId,
                            "': ", error.empty() ? "failed to create a compatible RHI revision" : error);
            }
            return false;
        }

        struct RendererReplacement
        {
            size_t outputIndex = 0;
            std::shared_ptr<ParticleGpuOutputRenderer> previous;
            std::shared_ptr<ParticleGpuOutputRenderer> next;
        };
        std::vector<RendererReplacement> renderers;
        if (meshChanged) {
            for (size_t index = 0; index < emitter.outputs.size(); ++index) {
                const auto &output = emitter.outputs[index];
                if (output.type != GpuParticleOutputType::Mesh)
                    continue;
                GpuParticleOutputProgram candidate;
                candidate.id = output.id;
                candidate.stableId = output.stableId;
                candidate.type = output.type;
                candidate.mesh = output.mesh;
                candidate.material = output.material;
                candidate.shaderProgram = output.shaderProgram;
                candidate.fallbackMaterial = output.fallbackMaterial;
                candidate.semantics = output.semantics;
                candidate.ribbonUvMode = output.ribbonUvMode;
                candidate.ribbonUvScale = output.ribbonUvScale;
                candidate.flipbookColumns = output.flipbookColumns;
                candidate.flipbookRows = output.flipbookRows;
                auto next = CreateOutputRenderer(emitter, candidate, uploadPending, &error);
                if (!next) {
                    if (!uploadPending) {
                        rememberHardFailure();
                        INXLOG_WARN("GPU particle Mesh output refresh kept last-known-good emitter '", emitter.stableId,
                                    "': ", error.empty() ? "renderer creation failed" : error);
                    }
                    return false;
                }
                renderers.push_back({index, output.renderer, std::move(next)});
            }
        }

        if (!emitter.runtime->AdoptCompatibleRevision(*replacement)) {
            rememberHardFailure();
            INXLOG_WARN("GPU particle resource refresh kept last-known-good emitter '", emitter.stableId,
                        "': compatible runtime adoption failed");
            return false;
        }
        for (auto &renderer : renderers)
            emitter.outputs[renderer.outputIndex].renderer = renderer.next;

        if (!renderers.empty() && (!drawRegistry || !drawRegistry->Replace(BuildDrawEntries(emitters)))) {
            for (auto &renderer : renderers)
                emitter.outputs[renderer.outputIndex].renderer = renderer.previous;
            const bool restored = emitter.runtime->AdoptCompatibleRevision(*replacement);
            rememberHardFailure();
            INXLOG_WARN("GPU particle resource refresh kept last-known-good emitter '", emitter.stableId,
                        "': draw registry publication failed", restored ? "" : " and runtime rollback failed");
            return false;
        }

        emitter.vectorFields = std::move(vectorFields);
        emitter.vectorFieldGenerations = vectorFieldGenerations;
        emitter.observedVectorFieldGenerations = std::move(vectorFieldGenerations);
        CaptureMeshRevisions(emitter.sourceProgram, emitter.meshes, emitter.observedMeshGenerations);

        std::vector<std::shared_ptr<ParticleGpuOutputRenderer>> retiredRenderers;
        retiredRenderers.reserve(renderers.size());
        for (auto &renderer : renderers)
            retiredRenderers.push_back(std::move(renderer.previous));
        auto retiredRuntime = std::shared_ptr<ParticleGpuRuntime>(std::move(replacement));
        deletionQueue->Retire(
            [retiredRuntime = std::move(retiredRuntime), retiredRenderers = std::move(retiredRenderers)]() mutable {
                retiredRenderers.clear();
                retiredRuntime.reset();
            });
        return true;
    }

    [[nodiscard]] std::shared_ptr<GraphState> BuildGraph(const EmitterMap &candidateEmitters, std::string *error) const
    {
        auto state = std::make_shared<GraphState>();
        state->generation = nextGraphGeneration++;
        state->graph = std::make_unique<RhiRenderGraph>(context->GetRhiDevice());
        auto *graph = state->graph.get();
        std::map<uint64_t, std::vector<std::shared_ptr<Emitter>>> emittersByGraph;
        std::unordered_map<uint64_t, ParticleSpawnGraphResources> spawnResources;
        std::unordered_set<uint64_t> retainedDomains;
        for (const auto &[id, emitter] : candidateEmitters) {
            (void)id;
            if (!emitter || emitter->graphInstanceId == 0) {
                SetError(error, "GPU particle graph contains an emitter without graph ownership");
                return {};
            }
            emittersByGraph[emitter->graphInstanceId].push_back(emitter);
        }
        for (auto &[graphInstanceId, graphEmitters] : emittersByGraph) {
            std::sort(graphEmitters.begin(), graphEmitters.end(), [](const auto &lhs, const auto &rhs) {
                return lhs->sourceProgram.graphEmitterIndex < rhs->sourceProgram.graphEmitterIndex;
            });
            for (uint32_t slot = 0; slot < graphEmitters.size(); ++slot) {
                if (graphEmitters[slot]->sourceProgram.graphEmitterIndex != slot) {
                    SetError(error, "GPU particle graph emitter indices must be dense and start at zero");
                    return {};
                }
            }
            std::shared_ptr<ParticleGpuGraphSpawnDomain> domain;
            const auto &parameterWords = graphEmitters.front()->sourceProgram.parameterWords;
            if (std::any_of(graphEmitters.begin(), graphEmitters.end(), [&](const auto &emitter) {
                    return emitter->sourceProgram.parameterWords != parameterWords;
                })) {
                SetError(error, "GPU particle graph emitters disagree on the shared parameter block");
                return {};
            }
            if (graphState) {
                const auto resident = graphState->spawnDomains.find(graphInstanceId);
                if (resident != graphState->spawnDomains.end() &&
                    resident->second->SlotCount() == graphEmitters.size() &&
                    std::all_of(graphEmitters.begin(), graphEmitters.end(), [&](const auto &emitter) {
                        const auto previous = emitters.find(emitter->id);
                        return previous != emitters.end() && previous->second == emitter;
                    })) {
                    domain = resident->second;
                    retainedDomains.insert(graphInstanceId);
                }
            }
            if (!domain) {
                domain = std::make_shared<ParticleGpuGraphSpawnDomain>();
                if (!spawnProgram || !spawnProgram->IsValid() ||
                    !domain->Create(context->GetRhiDevice(), graphInstanceId,
                                    static_cast<uint32_t>(graphEmitters.size()), spawnProgram->View(), parameterWords,
                                    computePrograms.get())) {
                    SetError(error, "failed to create the GPU particle graph spawn domain");
                    return {};
                }
                for (const auto &emitter : graphEmitters) {
                    if (!domain->RegisterEmitter(emitter->sourceProgram.graphEmitterIndex, *emitter->runtime)) {
                        SetError(error, "failed to bind an emitter to the GPU particle graph spawn domain");
                        return {};
                    }
                }
            }
            const std::string prefix = "GpuParticleGraph/" + std::to_string(graphInstanceId);
            if (!AttachParticleSpawnDomain(*domain, *graph, prefix, spawnResources[graphInstanceId])) {
                SetError(error, "failed to attach the GPU particle graph spawn prepass");
                return {};
            }
            state->spawnDomains.emplace(graphInstanceId, std::move(domain));
        }
        state->schedulers.reserve(candidateEmitters.size());
        state->schedulerById.reserve(candidateEmitters.size());
        std::vector<std::pair<uint64_t, std::shared_ptr<Emitter>>> orderedEmitters(candidateEmitters.begin(),
                                                                                   candidateEmitters.end());
        std::sort(orderedEmitters.begin(), orderedEmitters.end(), [](const auto &lhs, const auto &rhs) {
            const auto &lhsEmitter = lhs.second;
            const auto &rhsEmitter = rhs.second;
            if (lhsEmitter->graphInstanceId != rhsEmitter->graphInstanceId)
                return lhsEmitter->graphInstanceId < rhsEmitter->graphInstanceId;
            if (lhsEmitter->sourceProgram.graphEmitterIndex != rhsEmitter->sourceProgram.graphEmitterIndex)
                return lhsEmitter->sourceProgram.graphEmitterIndex < rhsEmitter->sourceProgram.graphEmitterIndex;
            return lhs.first < rhs.first;
        });
        const bool partitionSimulationAndExport =
            orderedEmitters.size() > 1u &&
            std::all_of(orderedEmitters.begin(), orderedEmitters.end(), [](const auto &entry) {
                return entry.second->runtime && entry.second->runtime->ExportReadsOnlySpawnDomain();
            });
        if (partitionSimulationAndExport) {
            state->schedulers.reserve(orderedEmitters.size());
            for (const auto &[id, emitter] : orderedEmitters) {
                auto scheduler = std::make_unique<ParticleRenderGraph>();
                const std::string prefix = "GpuParticle/" + std::to_string(id);
                const auto domain = state->spawnDomains.find(emitter->graphInstanceId);
                if (domain == state->spawnDomains.end() ||
                    !scheduler->AttachSimulation(*state->graph, *emitter->runtime, *emitter->bounds, *domain->second,
                                                 spawnResources.at(emitter->graphInstanceId),
                                                 emitter->sourceProgram.graphEmitterIndex, prefix,
                                                 emitter->migration.get(), emitter->ribbonTopology.get())) {
                    SetError(error, "failed to attach GPU particle emitter simulation to the simulation graph");
                    return {};
                }
                state->schedulerById.emplace(id, scheduler.get());
                state->schedulers.push_back(std::move(scheduler));
            }
            for (size_t index = 0; index < orderedEmitters.size(); ++index) {
                const auto &[id, emitter] = orderedEmitters[index];
                auto &scheduler = *state->schedulers[index];
                const std::string prefix = "GpuParticle/" + std::to_string(id);
                if (!scheduler.AttachRenderExport(*state->graph, spawnResources.at(emitter->graphInstanceId), prefix,
                                                  index == 0u)) {
                    SetError(error, "failed to attach GPU particle emitter export to the simulation graph");
                    return {};
                }
                if (retainedDomains.count(emitter->graphInstanceId) != 0) {
                    const auto previous = graphState->schedulerById.find(id);
                    if (previous == graphState->schedulerById.end() ||
                        !scheduler.PreserveSchedulingFrom(*previous->second)) {
                        SetError(error, "failed to preserve scheduling for an unchanged GPU particle emitter");
                        return {};
                    }
                }
            }
        } else {
            for (const auto &[id, emitter] : orderedEmitters) {
                auto scheduler = std::make_unique<ParticleRenderGraph>();
                const std::string prefix = "GpuParticle/" + std::to_string(id);
                const auto domain = state->spawnDomains.find(emitter->graphInstanceId);
                if (domain == state->spawnDomains.end() ||
                    !scheduler->Attach(*state->graph, *emitter->runtime, *emitter->bounds, *domain->second,
                                       spawnResources.at(emitter->graphInstanceId),
                                       emitter->sourceProgram.graphEmitterIndex, prefix, emitter->migration.get(),
                                       emitter->ribbonTopology.get())) {
                    SetError(error, "failed to attach GPU particle emitter to the simulation graph");
                    return {};
                }
                if (retainedDomains.count(emitter->graphInstanceId) != 0) {
                    const auto previous = graphState->schedulerById.find(id);
                    if (previous == graphState->schedulerById.end() ||
                        !scheduler->PreserveSchedulingFrom(*previous->second)) {
                        SetError(error, "failed to preserve scheduling for an unchanged GPU particle emitter");
                        return {};
                    }
                }
                state->schedulerById.emplace(id, scheduler.get());
                state->schedulers.push_back(std::move(scheduler));
            }
        }
        // Do not add complete-bipartite RenderExport→SimulationTail edges
        // across graph instances. Spawn-domain versioning already requires an
        // earlier emitter's Rendering (after export) to finish before a later
        // sibling's Init. Linking every other instance's Update to every
        // RenderReset closes a cycle as soon as two multi-emitter graphs share
        // one compile. Mixed sim/export batches are reported as unsplit.
        if (!candidateEmitters.empty() && !state->graph->CompileComputePasses()) {
            SetError(error, "failed to compile the GPU particle simulation graph");
            return {};
        }
        if (!state->schedulers.empty()) {
            uint32_t firstExportPass = UINT32_MAX;
            for (const auto &scheduler : state->schedulers)
                firstExportPass = (std::min)(firstExportPass, scheduler->RenderExportPassId());
            const auto &plan = state->graph->ComputeSubmissionPlan();
            for (const auto &batch : plan.batches) {
                if (std::find(batch.workItems.begin(), batch.workItems.end(), firstExportPass) !=
                    batch.workItems.end()) {
                    state->renderExportBatch = batch.index;
                    break;
                }
            }
            state->asyncPhasePartitioned = state->renderExportBatch != rhi::InvalidSubmissionBatchIndex;
            for (uint32_t batchIndex = state->renderExportBatch;
                 state->asyncPhasePartitioned && batchIndex < plan.batches.size(); ++batchIndex) {
                for (const uint32_t passId : plan.batches[batchIndex].workItems) {
                    if (std::any_of(state->schedulers.begin(), state->schedulers.end(),
                                    [&](const auto &scheduler) { return scheduler->IsSimulationPass(passId); })) {
                        state->asyncPhasePartitioned = false;
                        break;
                    }
                }
            }
        }
        return state;
    }

    [[nodiscard]] std::vector<GpuParticleDrawEntry> BuildDrawEntries(const EmitterMap &candidateEmitters) const
    {
        std::vector<GpuParticleDrawEntry> entries;
        size_t outputCount = 0;
        for (const auto &[id, emitter] : candidateEmitters) {
            (void)id;
            outputCount += emitter->outputs.size();
        }
        entries.reserve(outputCount);
        for (const auto &[id, emitter] : candidateEmitters) {
            (void)id;
            // Registration reserves resources; a frame request declares the
            // published draw state. Paused particles retain their last output;
            // never-started and explicitly cleared pools need no view passes.
            if (!emitter->hasRenderPublication)
                continue;
            for (const auto &output : emitter->outputs) {
                GpuParticleDrawEntry entry;
                entry.id = output.id;
                entry.emitterId = emitter->id;
                entry.graphInstanceId = emitter->graphInstanceId;
                entry.emitterIndex = emitter->sourceProgram.graphEmitterIndex;
                entry.outputStableId = output.stableId;
                entry.ownerObjectId = emitter->sourceProgram.ownerObjectId;
                entry.ownerLayerMask = emitter->sourceProgram.ownerLayerMask;
                entry.capacity = emitter->runtime->Capacity();
                entry.instances = emitter->runtime->InstanceBuffer();
                entry.visibility = emitter->runtime->VisibilityBuffer();
                entry.renderIndices = output.renderer->RenderIndexBuffer();
                entry.indirectArguments = output.type == GpuParticleOutputType::Ribbon
                                              ? emitter->ribbonTopology->DrawIndirectBuffer()
                                              : emitter->runtime->IndirectBuffer();
                entry.bounds = emitter->bounds->BoundsBuffer();
                entry.simulationControl = emitter->runtime->SimulationControlBuffer();
                entry.renderer = output.renderer;
                entry.cullProgram = cullProgram;
                entry.computePrograms = computePrograms;
                entry.cullMode = output.type == GpuParticleOutputType::Ribbon ? GpuParticleCullMode::RibbonSegments
                                                                              : GpuParticleCullMode::Instances;
                entry.sortProgram =
                    output.type == GpuParticleOutputType::Ribbon || output.semantics.sortMode == ParticleSortMode::None
                        ? nullptr
                        : sortProgram;
                entry.semantics = output.semantics;
                if (output.type == GpuParticleOutputType::Ribbon) {
                    entry.semantics.sortMode = ParticleSortMode::None;
                    entry.semantics.castShadows = false;
                }
                entries.push_back(std::move(entry));
            }
        }
        return entries;
    }

    void Retire(std::shared_ptr<GraphState> oldGraph, EmitterMap oldEmitters)
    {
        if (oldEmitters.empty())
            return;
        if (deletionQueue) {
            deletionQueue->Retire([oldGraph = std::move(oldGraph), oldEmitters = std::move(oldEmitters)]() mutable {
                oldGraph.reset();
                oldEmitters.clear();
            });
        }
    }

    void RetireCompletedMigrations()
    {
        if (!graphState)
            return;
        std::vector<uint64_t> completedIds;
        for (const auto &[id, emitter] : emitters) {
            (void)emitter;
            const auto scheduler = graphState->schedulerById.find(id);
            if (scheduler != graphState->schedulerById.end() && scheduler->second->HasCompletedMigration())
                completedIds.push_back(id);
        }
        if (completedIds.empty())
            return;

        struct RetiredMigration
        {
            std::shared_ptr<ParticleGpuMigrator> migrator;
            std::shared_ptr<Emitter> source;
        };
        std::vector<RetiredMigration> retired;
        retired.reserve(completedIds.size());
        for (const uint64_t id : completedIds) {
            auto &emitter = emitters.at(id);
            retired.push_back({std::move(emitter->migration), std::move(emitter->migrationSource)});
        }

        auto replacementGraph = BuildGraph(emitters, nullptr);
        if (!replacementGraph) {
            for (size_t index = 0; index < completedIds.size(); ++index) {
                auto &emitter = emitters.at(completedIds[index]);
                emitter->migration = std::move(retired[index].migrator);
                emitter->migrationSource = std::move(retired[index].source);
            }
            return;
        }

        for (const uint64_t id : completedIds) {
            const auto scheduler = graphState->schedulerById.find(id);
            if (scheduler != graphState->schedulerById.end())
                (void)scheduler->second->ConsumeMigrationCompletion();
        }
        auto retiredGraph = std::move(graphState);
        graphState = std::move(replacementGraph);
        EmitterMap graphLifetime = emitters;
        if (deletionQueue) {
            deletionQueue->Retire([graph = std::move(retiredGraph), emitters = std::move(graphLifetime),
                                   migrations = std::move(retired)]() mutable {
                graph.reset();
                emitters.clear();
                migrations.clear();
            });
        }
    }
};

} // namespace infernux::particle
