#pragma once

#include "ParticleGpuBounds.h"
#include "ParticleGpuMigrator.h"
#include "ParticleGpuOutputRenderer.h"
#include "ParticleGpuPublicationStatus.h"
#include "ParticleGpuRuntime.h"
#include "ParticleGpuSurfaceBinding.h"
#include "ParticleOutputSemantics.h"

#include <core/types/ShaderProgramArtifact.h>
#include <function/renderer/rhi/RhiComputeBuffer.h>
#include <function/renderer/rhi/RhiSubmission.h>
#include <function/resources/InxTexture/InxTexture.h>
#include <function/scene/ObjectHandle.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <glm/glm.hpp>

namespace infernux
{

class InxSkinnedMesh;
class InxMesh;

namespace rhi
{
class ComputeBuffer;
} // namespace rhi

namespace particle
{

struct GpuParticleFrameRequest
{
    uint64_t frameIndex = 0;
    uint32_t substepIndex = 0;
    uint32_t spawnCount = 0;
    uint32_t spawnBaseId = 0;
    uint32_t spawnGeneration = 0;
    uint32_t systemSeed = 0;
    uint32_t simulationStep = 0;
    /// Monotonic engine-owned continuation clock ticks. The runtime treats the
    /// value as opaque; generated Wait-for-seconds code defines the tick rate.
    uint64_t continuationTimeTicks = 0;
    float deltaTime = 0.0f;
    bool simulate = true;
    bool render = true;
    /// Internal, one-frame diagnostics gate. Normal simulation leaves this
    /// false so collision telemetry adds no atomics to gameplay frames.
    bool collectCollisionDiagnostics = false;
    /// Internal, one-frame diagnostics baseline reset. The RenderReset kernel
    /// clears collision telemetry before a new sampling window begins.
    bool resetCollisionDiagnostics = false;
    GpuParticleOffscreenPolicy offscreenPolicy = GpuParticleOffscreenPolicy::AlwaysSimulate;
    bool forceSimulation = false;
    GpuParticleBoundsMode boundsMode = GpuParticleBoundsMode::Automatic;
    std::array<float, 3> manualBoundsLower{};
    std::array<float, 3> manualBoundsUpper{};
};

/// Fixed set=3 ABI shared by every generated particle compute kernel.
/// binding 0: graph-wide uint burstRequestCounts[] (read/write)
/// binding 1: this emitter's 32-byte GpuParticleSpawnMetadata record
struct alignas(16) GpuParticleSpawnMetadata
{
    uint32_t count = 0;
    uint32_t baseId = 0;
    uint32_t generation = 0;
    uint32_t overflowCount = 0;
    uint32_t dispatchGroupCountX = 0;
    uint32_t dispatchGroupCountY = 1;
    uint32_t dispatchGroupCountZ = 1;
    uint32_t acceptedSpawnTotal = 0;
};
static_assert(sizeof(GpuParticleSpawnMetadata) == 32);
static_assert(offsetof(GpuParticleSpawnMetadata, dispatchGroupCountX) == 16);

struct alignas(16) GpuParticleSpawnDomainConstants
{
    uint32_t slotCount = 0;
    uint32_t targetSlot = 0;
    uint32_t capacity = 0;
    uint32_t cpuSpawnCount = 0;
    uint32_t spawnBaseId = 0;
    uint32_t spawnGeneration = 0;
    uint32_t reset = 0;
    uint32_t metadataStrideWords = 0;
};

struct GpuParticleSpawnProgram
{
    CompiledParticleShader advance;
    CompiledParticleShader prepare;

    [[nodiscard]] bool IsValid() const noexcept
    {
        return IsCompiledParticleShaderValid(advance) && IsCompiledParticleShaderValid(prepare);
    }
};

struct GpuParticleSpawnProgramStorage
{
    std::array<CompiledParticleShader, 2> shaders;

    [[nodiscard]] bool Assign(const GpuParticleSpawnProgram &program)
    {
        if (!program.IsValid())
            return false;
        shaders[0] = program.advance;
        shaders[1] = program.prepare;
        return true;
    }

    [[nodiscard]] bool IsValid() const noexcept
    {
        return View().IsValid();
    }

    [[nodiscard]] GpuParticleSpawnProgram View() const noexcept
    {
        return {shaders[0], shaders[1]};
    }
};

struct GpuParticleParameterUpdate
{
    uint32_t wordOffset = 0;
    std::vector<uint32_t> words;
};

struct GpuParticleOutputProgram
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
};

struct GpuParticleMeshInterfaceProgram
{
    std::string stableId;
    uint32_t interfaceIndex = 0;
    uint32_t metadataOffsetWords = 0;
    uint32_t vertexBinding = 1;
    uint32_t triangleBinding = 2;
    uint32_t influenceBinding = 3;
    uint32_t paletteBinding = 4;
    bool worldSpace = false;
    std::array<float, 16> meshToSpace{};
    std::shared_ptr<InxMesh> mesh;
    // Non-owning, lifetime-aware source identity. A live component may change
    // its Scene world without changing its instance or rebuilding this graph.
    std::function<ObjectHandle()> skinnedRendererHandle;
};

struct GpuParticleSkinnedMeshSnapshot
{
    std::shared_ptr<InxMesh> mesh;
    std::shared_ptr<const InxSkinnedMesh> model;
    std::shared_ptr<const std::vector<glm::mat4>> currentPalette;
    std::shared_ptr<const std::vector<glm::mat4>> previousPalette;
    std::array<float, 16> sourceToWorld{};
    uint64_t revision = 0;
};

using GpuParticleSkinnedMeshResolver =
    std::function<std::optional<GpuParticleSkinnedMeshSnapshot>(const ObjectHandle &renderer)>;

struct GpuParticleVectorFieldProgram
{
    GpuVectorFieldDesc::Kind kind = GpuVectorFieldDesc::Kind::VectorField;
    std::string stableId;
    uint32_t interfaceIndex = 0;
    uint32_t textureBinding = 0;
    bool worldSpace = true;
    bool linearFiltering = true;
    bool repeat = false;
    std::array<float, 16> fieldToSpace{};
    float vectorScale = 1.0f;
    std::shared_ptr<InxTexture> texture;
};

struct GpuParticleTexture2DParameterProgram
{
    std::string stableId;
    uint32_t resourceIndex = 0;
    uint32_t parameterSlot = 0;
    uint32_t textureBinding = 0;
    std::string textureGuid;
    std::shared_ptr<InxTexture> texture;
};

struct GpuParticleVectorFieldLayoutProgram
{
    uint32_t metadataBinding = 0;
    uint32_t interfaceStrideWords = 32;
    std::vector<GpuParticleVectorFieldProgram> vectorFields;
    std::vector<GpuParticleTexture2DParameterProgram> textureParameters;
};

struct GpuParticleExternalTensorProgram
{
    std::string stableId;
    uint32_t bindingSlot = 0;
    std::shared_ptr<rhi::ComputeBuffer> buffer;
    uint64_t byteOffset = 0;
    uint64_t byteSize = 0;
};

using GpuParticleVectorFieldTextureResolver = std::function<GpuBillboardTextureLease(
    const std::string &textureGuid, bool linearFiltering, bool repeat, GpuParticleTextureRequest request)>;

struct GpuParticleEmitterProgram
{
    uint64_t id = 0;
    uint64_t graphInstanceId = 0;
    uint32_t graphEmitterIndex = 0;
    uint64_t ownerObjectId = 0;
    uint32_t ownerLayerMask = 1u;
    uint64_t artifactRevision = 0;
    std::string stableId;
    uint32_t capacity = 0;
    uint32_t stateStride = 0;
    uint32_t eventTypeCount = 0;
    bool collisionEnabled = false;
    bool supportsFusedUpdateRendering = false;
    bool exportReadsOnlySpawnDomain = false;
    std::vector<uint32_t> parameterWords;
    bool preserveState = false;
    struct StateMigration
    {
        uint32_t sourceStride = 0;
        uint32_t destinationStride = 0;
        std::vector<GpuParticleMigrationRange> copyRanges;
        std::vector<uint32_t> defaultStateWords;
    };
    std::optional<StateMigration> migration;
    std::shared_ptr<const ParticleSimulationTargets> shaderTargets;
    uint32_t continuationCapacity = 0;
    uint32_t continuationRecordStride = 0;
    uint32_t continuationLaneCount = 0;
    uint32_t continuationJoinCount = 0;
    GpuParticleContinuationProgram continuationProgram;
    std::vector<GpuParticleMeshInterfaceProgram> meshInterfaces;
    GpuParticleVectorFieldLayoutProgram vectorFields;
    std::vector<GpuParticleExternalTensorProgram> externalTensors;
    std::vector<GpuParticleOutputProgram> outputs;
};

struct GpuParticleBatchFrameItem
{
    uint64_t emitterId = 0;
    /// Ordered fixed-step simulation requests that must complete before the
    /// visible frame request. Used by both Prewarm and deterministic Seek.
    std::vector<GpuParticleFrameRequest> prerollRequests;
    GpuParticleFrameRequest request;
    GpuParticleTransforms transforms;
    uint32_t ownerLayerMask = 1u;
};

/// One authoritative publication transaction for a live ParticleGraph.
struct GpuParticleGraphProgram
{
    uint64_t graphInstanceId = 0;
    std::vector<GpuParticleEmitterProgram> emitters;
    std::vector<uint64_t> removeEmitterIds;
};

/// CPU-side scheduling telemetry for the resident GPU particle world.
/// This deliberately avoids reading particle counters back from the GPU.
struct GpuParticleTelemetrySnapshot
{
    size_t systemCount = 0;
    size_t outputCount = 0;
    uint64_t totalCapacity = 0;
    uint64_t lastScheduledFrame = 0;
    size_t scheduledSystemCount = 0;
    size_t simulatingSystemCount = 0;
    size_t renderingSystemCount = 0;
    uint64_t requestedSpawnCount = 0;
    size_t continuationSystemCount = 0;
    uint64_t totalContinuationCapacity = 0;
    uint32_t maximumContinuationProgramGeneration = 0;
    uint64_t continuationPrepareRecordCalls = 0;
    uint64_t continuationClassifyRecordCalls = 0;
    uint64_t continuationDispatchRecordCalls = 0;
    size_t continuationResetPendingCount = 0;
    size_t contactRuntimeSystemCount = 0;
    uint64_t totalContactRecordCapacity = 0;
    uint64_t totalContactWorkItemCapacity = 0;
    uint64_t totalContactResidentBytes = 0;
    uint64_t contactPrepareRecordCalls = 0;
    uint64_t contactSolveRecordCalls = 0;
    uint64_t collisionSceneRevision = 0;
    uint32_t collisionSceneColliderCount = 0;
    uint64_t collisionSceneTopologyRevision = 0;
    uint32_t collisionSceneMeshVertexCount = 0;
    uint32_t collisionSceneMeshIndexCount = 0;
    uint32_t collisionSceneMeshBvhNodeCount = 0;
};

enum class GpuParticleDiagnosticStatus : uint8_t
{
    Pending,
    Completed,
    Inactive,
    Failed,
    Unknown,
};

struct GpuParticleEmitterDiagnostic
{
    struct StateSample
    {
        uint32_t slotIndex = 0;
        uint32_t lifecycleFlags = 0;
        uint32_t spawnGeneration = 0;
        std::vector<uint32_t> words;
    };

    uint64_t emitterId = 0;
    uint32_t emitterIndex = 0;
    uint32_t capacity = 0;
    uint32_t freeCount = 0;
    uint32_t aliveCount = 0;
    uint32_t visibleCount = 0;
    uint32_t droppedCount = 0;
    uint32_t initializedSpawnCount = 0;
    uint32_t collisionHitCount = 0;
    uint32_t collisionResponseCount = 0;
    uint32_t collisionTriggerCount = 0;
    uint32_t collisionEnterCount = 0;
    uint32_t collisionStayCount = 0;
    uint32_t collisionExitCount = 0;
    float collisionMaxOutwardSpeed = 0.0f;
    float collisionMaxTangentSpeed = 0.0f;
    uint32_t collisionCandidateOverflowCount = 0;
    uint32_t contactOverflowCount = 0;
    uint32_t contactWorkItemOverflowCount = 0;
    uint32_t contactCurrentSimulationStep = 0;
    uint32_t contactResetSerial = 0;
    uint32_t contactCurrentRecordCount = 0;
    uint32_t contactWorkItemCount = 0;
    uint32_t contactMaxPerParticle = 0;
    uint32_t multiContactParticleCount = 0;
    uint32_t contactRetainedOrderHash = 0;
    uint32_t contactDroppedOrderHash = 0;
    uint32_t contactMinParticleIndex = std::numeric_limits<uint32_t>::max();
    uint32_t contactMaxParticleIndex = 0;
    uint32_t preparedSpawnCount = 0;
    uint32_t preparedSpawnBaseId = 0;
    uint32_t preparedSpawnGeneration = 0;
    uint32_t spawnOverflowCount = 0;
    uint32_t acceptedSpawnTotal = 0;
    uint32_t queuedBurstCount = 0;
    uint32_t consumingBurstCount = 0;
    bool acceptingBurstRequests = false;
    bool gpuEmitterPlaying = false;
    std::vector<uint32_t> eventOverflowCounts;
    std::vector<uint32_t> eventEnqueueCounts;
    std::vector<uint32_t> eventCompleteCounts;
    GpuParticleBoundsMode boundsMode = GpuParticleBoundsMode::Automatic;
    bool boundsValid = false;
    std::array<float, 3> boundsLower{};
    std::array<float, 3> boundsUpper{};
    std::vector<StateSample> stateSamples;
};

struct GpuParticleDiagnosticSnapshot
{
    uint64_t requestId = 0;
    uint64_t graphInstanceId = 0;
    GpuParticleDiagnosticStatus status = GpuParticleDiagnosticStatus::Unknown;
    std::vector<GpuParticleEmitterDiagnostic> emitters;
    std::string error;
};

struct GpuParticleStateField
{
    uint32_t wordOffset;
    uint32_t wordCount;
    rhi::ComputeScalarType scalarType;
};

struct GpuParticleStatePort;

struct GpuParticleStateCapture
{
    uint64_t graphInstanceId = 0;
    uint64_t emitterId = 0;
    uint64_t artifactRevision = 0;
    uint64_t requestId = 0;
    uint64_t sourceFrame = 0;
    uint32_t sourceSubstep = 0;
    rhi::SubmissionTicket submission;
    std::string error;
    std::vector<std::weak_ptr<GpuParticleStatePort>> ports;

    [[nodiscard]] bool Ready() const noexcept
    {
        return submission.IsValid();
    }
    [[nodiscard]] bool Done() const noexcept
    {
        return Ready() || !error.empty();
    }
    void Cancel(const char *reason)
    {
        if (!Done())
            error = reason;
    }
};

struct GpuParticleStatePort
{
    std::shared_ptr<GpuParticleStateCapture> capture;
    std::shared_ptr<rhi::ComputeBuffer> buffer;
};

} // namespace particle
} // namespace infernux
