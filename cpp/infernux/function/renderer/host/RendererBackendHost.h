#pragma once

#include "../EngineGlobals.h"
#include "../GpuResidency.h"
#include "../InxRenderStruct.h"
#include "../particle/ParticleGpuBounds.h"
#include "../particle/ParticleGpuCuller.h"
#include "../particle/ParticleGpuGraphicsProgram.h"
#include "../particle/ParticleGpuMigrator.h"
#include "../particle/ParticleGpuOutputRenderer.h"
#include "../particle/ParticleGpuProgramTypes.h"
#include "../particle/ParticleGpuRibbonTopology.h"
#include "../particle/ParticleGpuSorter.h"
#include "../particle/ParticleGpuSurfaceBinding.h"
#include "../rhi/GpuRetirementQueue.h"
#include "../rhi/RenderStatistics.h"
#include "../rhi/RenderSubmissionPlan.h"
#include "../rhi/RenderViewContext.h"
#include "../rhi/RhiBackendContext.h"
#include "../rhi/RhiComputeBuffer.h"
#include "../rhi/RhiComputeHost.h"
#include "../rhi/RhiDevice.h"
#include "../rhi/RhiReadback.h"
#include "../rhi/RhiRenderHost.h"
#include "../rhi/RhiRenderTexture.h"
#include "../rhi/RhiSubmission.h"
#include "../rhi/RhiTextureResolve.h"
#include <core/types/InxApplication.h>
#include <core/types/ShaderProgramArtifact.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <glm/glm.hpp>
#include <iosfwd>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace infernux
{
class EditorGizmos;
struct FrameWorkSource;
class FrameWorkOwner;
enum class FrameGpuAvailability : uint8_t;
class FullscreenPipelineCache;
class InxGUI;
class InxMaterial;
class InxMesh;
class InxScreenUIRenderer;
class InxView;
struct MaterialTextureSampler;
struct PreviewGeometryUpload;
struct PreviewImage;
class SceneLightCollector;
class SceneRenderGraph;
class SceneRenderTarget;
class SceneShadowMeshDemand;

namespace particle
{
class ParticleGpuDrawRegistry;
class ParticleGpuSystemManager;
} // namespace particle

struct FrameSubmissionTelemetry
{
    uint64_t generation = 0;
    bool computeQueueIndependent = false;
    bool transferQueueIndependent = false;
    bool asyncComputeActive = false;
    bool parallelComputeGraphics = false;
    uint32_t batchCount = 0;
    uint32_t graphicsBatchCount = 0;
    uint32_t computeBatchCount = 0;
    uint32_t transferBatchCount = 0;
    uint32_t crossQueueDependencyCount = 0;
    uint32_t unorderedComputeGraphicsPairCount = 0;
    uint64_t residentComputeWriteSerial = 0;
    uint64_t latestBackgroundComputeSerial = 0;
    bool residentComputeWaitPending = false;
};

namespace rhi
{

/// Opaque backend command-recording context passed across the RHI host boundary.
struct CommandRecordingHandle
{
    void *native = nullptr;

    [[nodiscard]] explicit constexpr operator bool() const noexcept
    {
        return native != nullptr;
    }
};

enum class PresentationWindowOutput : uint8_t
{
    Disabled,
    Display,
    DisplayAndCapture,
};

enum class PresentationSchedule : uint8_t
{
    Inline,
    Queued,
    DisplayPaced,
};

struct PresentationTimingReceipt
{
    uint64_t acceptedNs = 0;
};

struct PresentationCallTiming
{
    uint64_t queueLockNs = 0;
    uint64_t driverNs = 0;
    uint64_t completedGraphicsBefore = UINT64_MAX;
    uint64_t completedGraphicsAfter = UINT64_MAX;
};

struct BackendTransferResidencyStats
{
    uint64_t pendingReadbackBytes = 0;
    size_t pendingReadbackCount = 0;
    size_t pendingGpuTransferCount = 0;
    bool uploadTimelineEnabled = false;
    uint64_t timelineUploadPublicationCount = 0;
    size_t pendingAsyncGraphicsSubmissionCount = 0;
    uint64_t asyncGraphicsSubmissionCount = 0;
};

/// Backend-neutral frame submission composer exposed to high-level view scheduling.
class FrameSubmissionHost
{
  public:
    using WorkRecorder = std::function<bool(CommandRecordingHandle)>;
    using GraphBatchHook = std::function<bool(uint32_t, CommandRecordingHandle)>;
    using GraphCompletionHook = std::function<bool(CommandRecordingHandle)>;

    virtual ~FrameSubmissionHost() = default;

    virtual void Retain(std::shared_ptr<void> owner) = 0;
    virtual void OnAccepted(std::function<void(SubmissionTicket)> publish) = 0;
    virtual void OnWorkAccepted(uint32_t workItem, std::function<void(SubmissionTicket)> publish) = 0;
    [[nodiscard]] virtual uint32_t AddWork(DeviceId device, QueueRole queue, SubmissionDomain domain, RenderViewId view,
                                           PipelineStage waitStages, std::vector<uint32_t> dependencies,
                                           WorkRecorder recorder, std::string diagnosticName = {}) = 0;
    [[nodiscard]] virtual ComposedSubmissionRange
    AppendSceneGraph(SceneRenderGraph &graph, const std::vector<uint32_t> &externalDependencies = {},
                     GraphBatchHook beforeBatch = {}, GraphCompletionHook afterGraph = {},
                     std::shared_ptr<RenderStatistics> statistics = {}) = 0;
};

class BackendShaderPrograms
{
  public:
    virtual ~BackendShaderPrograms() = default;

    [[nodiscard]] virtual std::shared_ptr<FullscreenPipelineCache> GetFullscreenPipelineCache() = 0;
    virtual void LoadShader(const char *name, const std::vector<char> &spirvCode, const char *type) = 0;
    virtual void SetShaderAssetResolver(std::function<bool(const std::string &, const std::string &)> resolver) = 0;
    virtual bool PublishShaderProgramArtifact(const ShaderProgramArtifact &artifact) = 0;
    [[nodiscard]] virtual std::shared_ptr<void> PrepareShaderProgramOnWorker(const ShaderProgramArtifact &) const
    {
        return nullptr;
    }
    virtual bool PublishPreparedShaderProgramArtifact(const ShaderProgramArtifact &artifact,
                                                      const std::shared_ptr<void> &)
    {
        return PublishShaderProgramArtifact(artifact);
    }
    virtual bool PublishShaderProgramArtifacts(const std::vector<ShaderProgramArtifact> &artifacts) = 0;
    [[nodiscard]] virtual bool HasShaderProgramArtifact(const ShaderProgramKey &programKey) const = 0;
    [[nodiscard]] virtual std::shared_ptr<const ShaderProgramArtifact>
    ShareShaderProgramArtifact(const ShaderStagePair &stages) const = 0;
    virtual bool ReleaseUIShaderProgramArtifact(const ShaderProgramKey &)
    {
        return false;
    }
    virtual void RetireShaderProgramArtifact(const ShaderProgramKey &key) = 0;
    virtual void AcquireUIShaderProgramOwner(const ShaderProgramKey &)
    {
    }
    virtual void ReleaseUIShaderProgramOwner(const ShaderProgramKey &)
    {
    }
    virtual void SweepReleasedUIShaderProgramArtifacts()
    {
    }
    virtual void SetShaderProgramArtifactResolver(
        std::function<void(const std::shared_ptr<InxMaterial> &, std::optional<ShaderProgramDomain>)> resolver) = 0;
    [[nodiscard]] virtual bool HasShader(const std::string &name, const std::string &type) const = 0;
    virtual void StoreShaderRenderMeta(const std::string &shaderId, const std::string &cullMode,
                                       const std::string &depthWrite, const std::string &depthTest,
                                       const std::string &blend, int queue, const std::string &passTag = "",
                                       const std::string &stencil = "", const std::string &alphaClip = "") = 0;
    virtual void InvalidateShaderCache(const std::string &shaderId, const std::string &shaderType = "") = 0;
};

class BackendResidency
{
  public:
    virtual ~BackendResidency() = default;

    [[nodiscard]] virtual size_t GetPendingMeshUploadCount() const noexcept = 0;
    [[nodiscard]] virtual uint64_t GetSubmittedMeshUploadCount() const noexcept = 0;
    [[nodiscard]] virtual size_t GetResidentMeshVertexBufferCount() const noexcept = 0;
    [[nodiscard]] virtual uint64_t GetCompletedMeshUploadCount() const noexcept = 0;
    [[nodiscard]] virtual uint64_t GetAsyncMeshUploadCount() const noexcept = 0;
    [[nodiscard]] virtual size_t GetPendingTextureCpuLoadCount() const noexcept = 0;
    [[nodiscard]] virtual size_t GetPendingTextureUploadCount() const noexcept = 0;
    [[nodiscard]] virtual uint64_t GetSubmittedTextureUploadCount() const noexcept = 0;
    [[nodiscard]] virtual uint64_t GetCompletedTextureUploadCount() const noexcept = 0;
    [[nodiscard]] virtual uint64_t GetAsyncTextureUploadCount() const noexcept = 0;
    [[nodiscard]] virtual FrameWorkSource GetTextureWorkSource(FrameWorkOwner &owner) = 0;
    virtual void PrefetchMeshes(const std::vector<std::string> &guids) = 0;
    virtual void RegisterMeshUploadWork(FrameWorkOwner &owner) = 0;
    virtual bool AdvanceRequiredViewResources(const std::function<FrameGpuAvailability()> &gpuAvailability) = 0;
    [[nodiscard]] virtual uint64_t GetStagingPoolBytes() const noexcept = 0;
    [[nodiscard]] virtual size_t GetStagingPoolBufferCount() const noexcept = 0;
    [[nodiscard]] virtual uint64_t GetStagingAllocationCount() const noexcept = 0;
    [[nodiscard]] virtual uint64_t GetStagingReuseCount() const noexcept = 0;
    [[nodiscard]] virtual uint64_t GetStagingDiscardCount() const noexcept = 0;
    [[nodiscard]] virtual BackendTransferResidencyStats GetTransferResidencyStats() const noexcept = 0;
    [[nodiscard]] virtual uint64_t GetTextureGpuResidentBytes() const = 0;
    [[nodiscard]] virtual uint64_t GetTextureGpuBudgetBytes() const = 0;
    [[nodiscard]] virtual size_t GetTextureGpuCacheEntryCount() const = 0;
    [[nodiscard]] virtual size_t GetRetiredTextureGpuLeaseCount() const = 0;
    [[nodiscard]] virtual uint64_t GetTextureGpuEvictionCount() const = 0;
    virtual void SetTextureGpuBudgetBytes(uint64_t bytes) = 0;
    [[nodiscard]] virtual size_t TrimTextureGpuBudget() = 0;
    [[nodiscard]] virtual uint64_t GetMeshGpuResidentBytes() const = 0;
    [[nodiscard]] virtual uint64_t GetMeshGpuBudgetBytes() const noexcept = 0;
    [[nodiscard]] virtual size_t GetMeshGpuCacheEntryCount() const noexcept = 0;
    [[nodiscard]] virtual size_t GetRetiredMeshGpuLeaseCount() const = 0;
    [[nodiscard]] virtual uint64_t GetMeshGpuEvictionCount() const noexcept = 0;
    virtual void SetMeshGpuBudgetBytes(uint64_t bytes) = 0;
    [[nodiscard]] virtual size_t TrimMeshGpuBudget() = 0;
    [[nodiscard]] virtual uint64_t GetRetiredMeshGpuLeaseBytes() const = 0;
    [[nodiscard]] virtual uint64_t GetRetiredTextureGpuLeaseBytes() const = 0;
    [[nodiscard]] virtual GpuEvictionCandidate PeekOldestMeshGpuEvictable() const = 0;
    [[nodiscard]] virtual GpuEvictionCandidate PeekOldestTextureGpuEvictable() const = 0;
    [[nodiscard]] virtual uint64_t EvictOldestMeshGpu() = 0;
    [[nodiscard]] virtual uint64_t EvictOldestTextureGpu() = 0;
    [[nodiscard]] virtual std::vector<GpuAssetResidencyRecord> GetAssetGpuResidency() const = 0;
    [[nodiscard]] virtual MaterialGpuResidencySnapshot GetMaterialGpuResidency() const = 0;
    [[nodiscard]] virtual size_t GetRetiredMaterialDescriptorSetCount() const
    {
        return GetMaterialGpuResidency().retiredDescriptorSetCount;
    }
    [[nodiscard]] virtual size_t GetRuntimeMeshGpuEntryCount() const = 0;
    [[nodiscard]] virtual uint64_t GetRuntimeMeshGpuResidentBytes() const = 0;
    [[nodiscard]] virtual uint64_t GetShaderHotReloadRetirementCount() const noexcept = 0;
};

class BackendEditorPreviews
{
  public:
    virtual ~BackendEditorPreviews() = default;

    [[nodiscard]] virtual std::shared_ptr<const TextureGpuView>
    ResolveTextureForEditorPreview(const std::string &, bool &progressed, bool &pending,
                                   bool waitForPreparation = false)
    {
        (void)waitForPreparation;
        progressed = false;
        pending = false;
        return nullptr;
    }

    [[nodiscard]] virtual std::shared_ptr<PreviewImage>
    BeginMaterialPreviewGPU(const std::shared_ptr<InxMaterial> &, int, bool &progressed, bool *texturePending = nullptr)
    {
        progressed = false;
        if (texturePending)
            *texturePending = false;
        return nullptr;
    }
    virtual bool PrepareMeshPreviewMaterials(const std::vector<std::shared_ptr<InxMaterial>> &,
                                             std::vector<std::shared_ptr<InxMaterial>> &prepared, bool &progressed)
    {
        prepared.clear();
        progressed = false;
        return false;
    }
    [[nodiscard]] virtual std::shared_ptr<PreviewImage>
    BeginMeshPreviewGPU(const InxMesh &, const std::vector<std::shared_ptr<InxMaterial>> &, int,
                        std::shared_ptr<PreviewGeometryUpload> &, bool &progressed, bool &materialsChanged)
    {
        progressed = false;
        materialsChanged = false;
        return nullptr;
    }
    virtual uint64_t RenderMeshPreviewGPUImGuiCamera(const InxMesh &, const std::vector<std::shared_ptr<InxMaterial>> &,
                                                     int, const glm::mat4 &, const glm::mat4 &, const glm::vec3 &,
                                                     std::shared_ptr<PreviewGeometryUpload> &, bool &progressed,
                                                     bool = false)
    {
        progressed = false;
        return 0;
    }
    [[nodiscard]] virtual uint64_t GetMeshPreviewDisplayTextureId() const
    {
        return 0;
    }
    virtual uint64_t RenderModelAnimationPreview(const std::shared_ptr<InxMesh> &, const std::string &, float, int,
                                                 uint64_t)
    {
        return 0;
    }
    virtual void ReleaseGpuPreviews()
    {
    }
};

class BackendWindowPresentation
{
  public:
    virtual ~BackendWindowPresentation() = default;

    [[nodiscard]] virtual bool InitializeWindowPresentation(const std::function<bool()> &pumpStartup) = 0;
    [[nodiscard]] virtual bool RecreateWindowPresentationSurface(InxView &view) = 0;
    virtual void SuspendPresentationSurface() = 0;
    virtual void PreparePipeline() = 0;
    virtual void SetWindowSize(uint32_t width, uint32_t height) = 0;
    [[nodiscard]] virtual bool RefreshPresentationSize() = 0;
    [[nodiscard]] virtual bool HasDisplayCompletionFeedback() const noexcept = 0;
    virtual void SetPresentMode(int mode) = 0;
    [[nodiscard]] virtual int GetPresentMode() const = 0;

    virtual PresentationTimingReceipt DrawFrame(PresentationWindowOutput output = PresentationWindowOutput::Display,
                                                std::array<double, 6> *phaseTimings = nullptr,
                                                PresentationSchedule schedule = PresentationSchedule::Inline) = 0;
    virtual PresentationTimingReceipt PollQueuedPresentation() = 0;
    virtual void WaitForPresentation() = 0;
    virtual void WaitForPresentationDisplay(uint64_t timeoutNanoseconds)
    {
        (void)timeoutNanoseconds;
        WaitForPresentation();
    }
    virtual void SetNextPresentDeadline(std::chrono::steady_clock::time_point deadline) noexcept
    {
        (void)deadline;
    }
    [[nodiscard]] virtual bool HasQueuedPresentation() const noexcept = 0;
    [[nodiscard]] virtual bool ConsumePresentationSurfaceLost() noexcept = 0;
    virtual void ObserveNextPresentationAsFirstVisible() noexcept = 0;
    [[nodiscard]] virtual bool ConsumeFirstVisiblePresentation() noexcept = 0;
    [[nodiscard]] virtual const RenderViewContext &GetPresentationViewContext() const noexcept = 0;
    [[nodiscard]] virtual std::shared_ptr<TextureReadbackTicket> ConsumePresentationReadback() = 0;
    [[nodiscard]] virtual std::string ConsumePresentationReadbackError() = 0;
};

class BackendMaterialAssets
{
  public:
    virtual ~BackendMaterialAssets() = default;

    virtual void InvalidateTextureCache(const std::string &textureIdentifier) = 0;
    virtual void InvalidateMeshCache(const std::string &meshGuid) = 0;
    virtual void RemoveMaterialPipeline(const std::string &materialName) = 0;
    virtual bool RefreshMaterialPipeline(std::shared_ptr<InxMaterial> material) = 0;
    virtual void
    SetRenderTextureAssetLoader(std::function<std::shared_ptr<RenderTexture>(const std::string &)> loader) = 0;
    virtual void PrepareMaterialTextureAssets(const std::shared_ptr<InxMaterial> &material) = 0;
    virtual void PrepareMaterialAuthoring(const std::shared_ptr<InxMaterial> &material) = 0;
    virtual bool InvalidateMaterialTextureAssets(const std::string &owner, const std::string &guid, bool deleted) = 0;
    [[nodiscard]] virtual SampleCount GetMaterialSampleCount() const noexcept = 0;
    [[nodiscard]] virtual bool CommitMaterialPipelineGeneration(SampleCount newSampleCount) = 0;

    [[nodiscard]] virtual MaterialTextureResolution
    ResolveMaterialTexture(const std::string &textureGuid, const std::string &bindingName,
                           const MaterialTextureSampler *sampler = nullptr, bool waitForPreparation = false) = 0;
    [[nodiscard]] virtual MaterialTextureResolution ResolveBuiltinUITexture(const std::string &,
                                                                            const MaterialTextureSampler * = nullptr)
    {
        return {};
    }
    [[nodiscard]] virtual MaterialTextureResolution ResolveVectorFieldTexture(const std::string &, bool, bool,
                                                                              bool = false)
    {
        return {};
    }
};

class BackendSceneExecution
{
  public:
    using FrameSubmissionBuildCallback =
        std::function<bool(FrameSubmissionHost &submission, const std::vector<uint32_t> &frameDependencies,
                           uint32_t particleComputeWorkItem, std::vector<uint32_t> &presentationDependencies)>;
    using FramePreSetupCallback = std::function<bool(
        FrameSubmissionHost &submission, std::vector<uint32_t> &extraSetupDependencies, bool particleComputeScheduled)>;

    virtual ~BackendSceneExecution() = default;

    [[nodiscard]] virtual bool PrepareObjectBuffers(const DrawCall &draw) = 0;
    [[nodiscard]] virtual bool PrepareObjectBuffersBatch(const std::vector<DrawCall> &draws)
    {
        bool ready = true;
        bool hasLastEnsured = false;
        uint64_t lastEnsuredId = 0;
        for (const auto &draw : draws) {
            if ((hasLastEnsured && draw.objectId == lastEnsuredId) || !draw.meshVertices || !draw.meshIndices)
                continue;
            hasLastEnsured = true;
            lastEnsuredId = draw.objectId;
            ready &= PrepareObjectBuffers(draw);
        }
        return ready;
    }
    virtual void PrepareSceneAssets(const std::vector<const DrawCall *> &draws, bool waitForMeshUploads) = 0;
    virtual void AdvanceEnsureFrame() = 0;
    virtual void SetDrawCalls(const std::vector<DrawCall> *drawCalls, bool forceRefresh = false,
                              uint64_t bufferIdentity = 0) = 0;
    virtual void SetShadowDrawCalls(const std::vector<DrawCall> *drawCalls, bool forceRefresh = false,
                                    uint64_t bufferIdentity = 0) = 0;
    virtual void SetDrawBufferBindings(const ComputeBufferBindings *bindings) noexcept = 0;
    [[nodiscard]] virtual bool UsesDrawCalls(const std::vector<DrawCall> *drawCalls) const noexcept = 0;
    [[nodiscard]] virtual bool UsesShadowDrawCalls(const std::vector<DrawCall> *drawCalls) const noexcept = 0;
    virtual void ReleaseActiveDrawLists() noexcept = 0;
    virtual void KeepObjectBuffers(const std::vector<DrawCall> &drawCalls,
                                   const SceneShadowMeshDemand *shadows = nullptr) = 0;
    [[nodiscard]] virtual size_t CleanupUnusedBuffersByFrameStamp() = 0;
    [[nodiscard]] virtual uint64_t GetObjectBufferRevision() const noexcept = 0;
    [[nodiscard]] virtual MeshIndexFormat GetObjectIndexFormat(uint64_t objectId) const = 0;
    [[nodiscard]] virtual uint64_t GetObjectIndexBufferBytes(uint64_t objectId) const = 0;
    virtual void StageGlobals(const EngineGlobalsUBO &globals) = 0;
    virtual void PreallocateInstances(size_t requiredInstances) = 0;
    virtual void CaptureResidentGeometryReads(const std::vector<DrawCall> &draws,
                                              const std::vector<DrawCall> &shadowDraws) = 0;
    virtual void CaptureResidentPoseValues(const std::vector<std::shared_ptr<const RenderPoseValue>> &poseValues,
                                           const std::vector<DrawCall> &draws, const std::vector<DrawCall> &shadowDraws)
    {
        (void)poseValues;
        CaptureResidentGeometryReads(draws, shadowDraws);
    }
    virtual void RegisterFrameBufferReadDependency(SubmissionTicket ticket, PipelineStage stages,
                                                   QueueRole consumer = QueueRole::Graphics) = 0;
    [[nodiscard]] virtual SceneLightCollector &GetLightCollector() noexcept = 0;
    virtual void SetEditorGizmos(EditorGizmos *)
    {
    }

    virtual void SetFrameSubmissionBuilder(FrameSubmissionBuildCallback builder) = 0;
    virtual void SetFramePreSetupBuilder(FramePreSetupCallback builder) = 0;
    [[nodiscard]] virtual const FrameSubmissionTelemetry &GetFrameSubmissionTelemetry() const noexcept = 0;
    virtual void SetFrameComputeExecutor(std::function<void(CommandRecordingHandle)> executor) = 0;
    virtual void SetFrameComputeSubmissionCallback(std::function<void(bool)> callback) = 0;
    virtual void SetFrameComputeWorkPredicate(std::function<bool()> predicate) = 0;
    virtual void SetFrameAsyncComputeExecutors(std::function<bool(CommandRecordingHandle)>,
                                               std::function<bool(CommandRecordingHandle)>, std::function<bool()>,
                                               std::function<uint64_t()>, std::function<bool()> = {})
    {
    }
    virtual void SetGuiCommandRecorder(std::function<void(CommandRecordingHandle)>)
    {
    }

    [[nodiscard]] virtual uint32_t
    AppendPersistentTextureInitializations(FrameSubmissionHost &submission, InxGUI &gui,
                                           const std::vector<SceneRenderGraph *> &graphs) = 0;
    [[nodiscard]] virtual uint32_t
    AppendScreenPreserveCopy(FrameSubmissionHost &submission, RenderViewId outputId,
                             const std::shared_ptr<const RenderTextureGeneration> &source,
                             const std::shared_ptr<const RenderTextureGeneration> &destination,
                             const std::vector<uint32_t> &dependencies, bool preserveColor, bool preserveDepth) = 0;

    virtual void InitializeSceneRenderTargetAttachments(const RenderTextureGeneration &attachments,
                                                        const RenderTextureGeneration &outlineAttachments) = 0;
    [[nodiscard]] virtual uint64_t RegisterImGuiSceneTargetTexture(const TextureGpuView &)
    {
        return 0;
    }
    virtual void SetImGuiSceneTargetLinearColor(uint64_t, bool)
    {
    }
    virtual void UnregisterImGuiSceneTargetTexture(uint64_t)
    {
    }
    [[nodiscard]] virtual std::shared_ptr<TextureReadbackTicket>
    BeginSceneTargetReadback(const SceneRenderTarget &target, TextureReadbackOutput output) = 0;

    [[nodiscard]] virtual bool InitializeScreenUIRenderer(InxScreenUIRenderer &, PixelFormat, PixelFormat, SampleCount)
    {
        return false;
    }
    [[nodiscard]] virtual bool InitializeParticleGpuSystemManager(
        particle::ParticleGpuSystemManager &, particle::ParticleGpuDrawRegistry &,
        particle::GpuBillboardTextureResolver, particle::GpuParticleVectorFieldTextureResolver,
        particle::GpuParticleSkinnedMeshResolver, const particle::GpuParticleSortProgram &,
        const particle::GpuParticleCullProgram &, const particle::GpuParticleBoundsProgram &,
        const particle::GpuParticleMigrationProgram &, const particle::GpuParticleSpawnProgram &,
        const particle::GpuParticleRibbonProgram &, particle::CompiledParticleShader,
        const particle::GpuParticleGraphicsPrograms &)
    {
        return false;
    }

    virtual void RecordScenePickingDraws(CommandRecordingHandle, uint32_t, uint32_t, TextureHandle, TextureViewHandle,
                                         bool &, TextureHandle, TextureViewHandle, PixelFormat, bool &, BufferHandle,
                                         uint32_t, uint32_t, SceneRenderGraph &, const glm::mat4 &,
                                         particle::ParticleGpuDrawRegistry *)
    {
    }

    virtual void AppendBackendFrameProfileSummary(std::ostream &)
    {
    }
    virtual void ResetBackendFrameProfileSummary()
    {
    }
};

/// Backend-neutral renderer execution host owned by InxRenderer.
/// Domain operations live on cohesive sub-interfaces (ShaderPrograms, Residency,
/// EditorPreviews, WindowPresentation, MaterialAssets, SceneExecution); optional
/// editor/UI/particle/picking capabilities carry safe defaults so new backends
/// implement only core RHI + scene execution.
class RendererBackendHost : public RenderHost
{
  public:
    using FrameSubmissionBuildCallback = BackendSceneExecution::FrameSubmissionBuildCallback;
    using FramePreSetupCallback = BackendSceneExecution::FramePreSetupCallback;

    virtual ~RendererBackendHost() = default;

    [[nodiscard]] virtual BackendShaderPrograms &ShaderPrograms() noexcept = 0;
    [[nodiscard]] virtual BackendResidency &Residency() noexcept = 0;
    [[nodiscard]] virtual BackendEditorPreviews &EditorPreviews() noexcept
    {
        static BackendEditorPreviews s_noopPreviews;
        return s_noopPreviews;
    }
    [[nodiscard]] virtual BackendWindowPresentation &WindowPresentation() noexcept = 0;
    [[nodiscard]] virtual const BackendWindowPresentation &WindowPresentation() const noexcept = 0;
    [[nodiscard]] virtual BackendMaterialAssets &MaterialAssets() noexcept = 0;
    [[nodiscard]] virtual const BackendMaterialAssets &MaterialAssets() const noexcept = 0;
    [[nodiscard]] virtual BackendSceneExecution &SceneExecution() noexcept = 0;
    [[nodiscard]] virtual const BackendSceneExecution &SceneExecution() const noexcept = 0;

    [[nodiscard]] virtual BackendContext &GetBackendContext() noexcept = 0;
    [[nodiscard]] virtual const BackendContext &GetBackendContext() const noexcept = 0;
    [[nodiscard]] virtual bool HasValidDevice() const noexcept = 0;
    [[nodiscard]] virtual DeviceId GetDeviceId() const noexcept = 0;
    [[nodiscard]] virtual Device &GetRhiDevice() noexcept = 0;
    [[nodiscard]] virtual const Device &GetRhiDevice() const noexcept = 0;
    [[nodiscard]] virtual ComputeQueue &PrepareComputeQueue() = 0;
    [[nodiscard]] virtual GpuRetirementQueue &GetRetirementQueue() noexcept = 0;
    [[nodiscard]] virtual FrameWorkOwner *GetFrameWorkOwner() const noexcept = 0;
    [[nodiscard]] virtual PixelFormat FindDepthFormat() const = 0;
    [[nodiscard]] virtual PixelFormat FindSampledDepthFormat() const = 0;
    [[nodiscard]] virtual uint32_t GetSupportedSceneTargetSampleCountMask(PixelFormat colorFormat,
                                                                          PixelFormat depthFormat) const = 0;

    virtual void SetShuttingDown(bool shuttingDown) = 0;
    [[nodiscard]] virtual bool IsShuttingDown() const noexcept = 0;

    virtual void WaitDeviceIdle() = 0;
    virtual void WaitDeviceIdleForShutdown() = 0;
    [[nodiscard]] virtual uint64_t GetDeviceWaitIdleCount() const noexcept = 0;
    [[nodiscard]] virtual bool TryPrepareCurrentFrame(uint64_t timeoutNanoseconds = 0) = 0;
    virtual void CollectRetiredGpuResources() = 0;
    virtual void DrainRetiredGpuResources(uint64_t timeoutNanoseconds)
    {
        (void)timeoutNanoseconds;
        CollectRetiredGpuResources();
    }
    virtual void FlushRetiredGpuResources() = 0;
    [[nodiscard]] virtual uint32_t GetMaxFramesInFlight() const noexcept = 0;
    [[nodiscard]] virtual SubmissionSerial GetLastSubmittedCompletionEpoch() const noexcept = 0;
    [[nodiscard]] virtual SubmissionSerial GetLastReservedCompletionEpoch() const noexcept = 0;
    virtual void WatchWorkCompletion(SubmissionTicket ticket, std::shared_ptr<WorkCompletionReceipt> receipt) = 0;
    virtual void ObserveWorkCompletions(uint64_t opportunity) = 0;
    virtual bool WaitWorkCompletion(SubmissionTicket ticket, uint64_t timeoutNanoseconds) = 0;

    // ---- Neutral RenderHost contract ----

    [[nodiscard]] bool IsInitialized() const noexcept override
    {
        return HasValidDevice();
    }
    void WaitIdle() override
    {
        WaitDeviceIdle();
    }
    void SuspendPresentation() override
    {
        WindowPresentation().SuspendPresentationSurface();
    }

    // ---- Non-virtual domain forwarders ----

    [[nodiscard]] bool InitializeWindowPresentation(const std::function<bool()> &pumpStartup)
    {
        return WindowPresentation().InitializeWindowPresentation(pumpStartup);
    }
    [[nodiscard]] bool RecreateWindowPresentationSurface(InxView &view)
    {
        return WindowPresentation().RecreateWindowPresentationSurface(view);
    }
    void SuspendPresentationSurface()
    {
        WindowPresentation().SuspendPresentationSurface();
    }
    void PreparePipeline()
    {
        WindowPresentation().PreparePipeline();
    }
    void SetWindowSize(uint32_t width, uint32_t height) override
    {
        WindowPresentation().SetWindowSize(width, height);
    }
    [[nodiscard]] bool RefreshPresentationSize() override
    {
        return WindowPresentation().RefreshPresentationSize();
    }
    [[nodiscard]] bool HasDisplayCompletionFeedback() const noexcept
    {
        return WindowPresentation().HasDisplayCompletionFeedback();
    }
    void SetPresentMode(int mode)
    {
        WindowPresentation().SetPresentMode(mode);
    }
    [[nodiscard]] int GetPresentMode() const
    {
        return WindowPresentation().GetPresentMode();
    }
    PresentationTimingReceipt DrawFrame(PresentationWindowOutput output = PresentationWindowOutput::Display,
                                        std::array<double, 6> *phaseTimings = nullptr,
                                        PresentationSchedule schedule = PresentationSchedule::Inline)
    {
        return WindowPresentation().DrawFrame(output, phaseTimings, schedule);
    }
    PresentationTimingReceipt PollQueuedPresentation()
    {
        return WindowPresentation().PollQueuedPresentation();
    }
    void WaitForPresentation()
    {
        WindowPresentation().WaitForPresentation();
    }
    void WaitForPresentationDisplay(uint64_t timeoutNanoseconds)
    {
        WindowPresentation().WaitForPresentationDisplay(timeoutNanoseconds);
    }
    void SetNextPresentDeadline(std::chrono::steady_clock::time_point deadline) noexcept
    {
        WindowPresentation().SetNextPresentDeadline(deadline);
    }
    [[nodiscard]] bool HasQueuedPresentation() const noexcept
    {
        return WindowPresentation().HasQueuedPresentation();
    }
    [[nodiscard]] bool ConsumePresentationSurfaceLost() noexcept
    {
        return WindowPresentation().ConsumePresentationSurfaceLost();
    }
    void ObserveNextPresentationAsFirstVisible() noexcept
    {
        WindowPresentation().ObserveNextPresentationAsFirstVisible();
    }
    [[nodiscard]] bool ConsumeFirstVisiblePresentation() noexcept
    {
        return WindowPresentation().ConsumeFirstVisiblePresentation();
    }
    [[nodiscard]] const RenderViewContext &GetPresentationViewContext() const noexcept
    {
        return WindowPresentation().GetPresentationViewContext();
    }
    [[nodiscard]] std::shared_ptr<TextureReadbackTicket> ConsumePresentationReadback()
    {
        return WindowPresentation().ConsumePresentationReadback();
    }
    [[nodiscard]] std::string ConsumePresentationReadbackError()
    {
        return WindowPresentation().ConsumePresentationReadbackError();
    }

    void InvalidateTextureCache(const std::string &textureIdentifier)
    {
        MaterialAssets().InvalidateTextureCache(textureIdentifier);
    }
    void InvalidateMeshCache(const std::string &meshGuid)
    {
        MaterialAssets().InvalidateMeshCache(meshGuid);
    }
    void RemoveMaterialPipeline(const std::string &materialName)
    {
        MaterialAssets().RemoveMaterialPipeline(materialName);
    }
    bool RefreshMaterialPipeline(std::shared_ptr<InxMaterial> material)
    {
        return MaterialAssets().RefreshMaterialPipeline(std::move(material));
    }
    void SetRenderTextureAssetLoader(std::function<std::shared_ptr<RenderTexture>(const std::string &)> loader)
    {
        MaterialAssets().SetRenderTextureAssetLoader(std::move(loader));
    }
    void PrepareMaterialTextureAssets(const std::shared_ptr<InxMaterial> &material)
    {
        MaterialAssets().PrepareMaterialTextureAssets(material);
    }
    void PrepareMaterialAuthoring(const std::shared_ptr<InxMaterial> &material)
    {
        MaterialAssets().PrepareMaterialAuthoring(material);
    }
    bool InvalidateMaterialTextureAssets(const std::string &owner, const std::string &guid, bool deleted)
    {
        return MaterialAssets().InvalidateMaterialTextureAssets(owner, guid, deleted);
    }
    [[nodiscard]] SampleCount GetMaterialSampleCount() const noexcept
    {
        return MaterialAssets().GetMaterialSampleCount();
    }
    [[nodiscard]] bool CommitMaterialPipelineGeneration(SampleCount newSampleCount)
    {
        return MaterialAssets().CommitMaterialPipelineGeneration(newSampleCount);
    }
    [[nodiscard]] MaterialTextureResolution ResolveMaterialTexture(const std::string &textureGuid,
                                                                   const std::string &bindingName,
                                                                   const MaterialTextureSampler *sampler = nullptr,
                                                                   bool waitForPreparation = false)
    {
        return MaterialAssets().ResolveMaterialTexture(textureGuid, bindingName, sampler, waitForPreparation);
    }
    [[nodiscard]] MaterialTextureResolution ResolveBuiltinUITexture(const std::string &builtinKey,
                                                                    const MaterialTextureSampler *sampler = nullptr)
    {
        return MaterialAssets().ResolveBuiltinUITexture(builtinKey, sampler);
    }
    [[nodiscard]] MaterialTextureResolution ResolveVectorFieldTexture(const std::string &textureGuid,
                                                                      bool linearFiltering, bool repeat,
                                                                      bool waitForPreparation = false)
    {
        return MaterialAssets().ResolveVectorFieldTexture(textureGuid, linearFiltering, repeat, waitForPreparation);
    }

    [[nodiscard]] bool PrepareObjectBuffers(const DrawCall &draw)
    {
        return SceneExecution().PrepareObjectBuffers(draw);
    }
    [[nodiscard]] bool PrepareObjectBuffersBatch(const std::vector<DrawCall> &draws)
    {
        return SceneExecution().PrepareObjectBuffersBatch(draws);
    }
    void PrepareSceneAssets(const std::vector<const DrawCall *> &draws, bool waitForMeshUploads)
    {
        SceneExecution().PrepareSceneAssets(draws, waitForMeshUploads);
    }
    void AdvanceEnsureFrame()
    {
        SceneExecution().AdvanceEnsureFrame();
    }
    void SetDrawCalls(const std::vector<DrawCall> *drawCalls, bool forceRefresh = false, uint64_t bufferIdentity = 0)
    {
        SceneExecution().SetDrawCalls(drawCalls, forceRefresh, bufferIdentity);
    }
    void SetShadowDrawCalls(const std::vector<DrawCall> *drawCalls, bool forceRefresh = false,
                            uint64_t bufferIdentity = 0)
    {
        SceneExecution().SetShadowDrawCalls(drawCalls, forceRefresh, bufferIdentity);
    }
    void SetDrawBufferBindings(const ComputeBufferBindings *bindings) noexcept
    {
        SceneExecution().SetDrawBufferBindings(bindings);
    }
    [[nodiscard]] bool UsesDrawCalls(const std::vector<DrawCall> *drawCalls) const noexcept
    {
        return SceneExecution().UsesDrawCalls(drawCalls);
    }
    [[nodiscard]] bool UsesShadowDrawCalls(const std::vector<DrawCall> *drawCalls) const noexcept
    {
        return SceneExecution().UsesShadowDrawCalls(drawCalls);
    }
    void ReleaseActiveDrawLists() noexcept
    {
        SceneExecution().ReleaseActiveDrawLists();
    }
    void KeepObjectBuffers(const std::vector<DrawCall> &drawCalls, const SceneShadowMeshDemand *shadows = nullptr)
    {
        SceneExecution().KeepObjectBuffers(drawCalls, shadows);
    }
    [[nodiscard]] size_t CleanupUnusedBuffersByFrameStamp()
    {
        return SceneExecution().CleanupUnusedBuffersByFrameStamp();
    }
    [[nodiscard]] uint64_t GetObjectBufferRevision() const noexcept
    {
        return SceneExecution().GetObjectBufferRevision();
    }
    [[nodiscard]] MeshIndexFormat GetObjectIndexFormat(uint64_t objectId) const
    {
        return SceneExecution().GetObjectIndexFormat(objectId);
    }
    [[nodiscard]] uint64_t GetObjectIndexBufferBytes(uint64_t objectId) const
    {
        return SceneExecution().GetObjectIndexBufferBytes(objectId);
    }
    void StageGlobals(const EngineGlobalsUBO &globals)
    {
        SceneExecution().StageGlobals(globals);
    }
    void PreallocateInstances(size_t requiredInstances)
    {
        SceneExecution().PreallocateInstances(requiredInstances);
    }
    void CaptureResidentGeometryReads(const std::vector<DrawCall> &draws, const std::vector<DrawCall> &shadowDraws)
    {
        SceneExecution().CaptureResidentGeometryReads(draws, shadowDraws);
    }
    void CaptureResidentPoseValues(const std::vector<std::shared_ptr<const RenderPoseValue>> &poseValues,
                                   const std::vector<DrawCall> &draws, const std::vector<DrawCall> &shadowDraws)
    {
        SceneExecution().CaptureResidentPoseValues(poseValues, draws, shadowDraws);
    }
    void RegisterFrameBufferReadDependency(SubmissionTicket ticket, PipelineStage stages,
                                           QueueRole consumer = QueueRole::Graphics)
    {
        SceneExecution().RegisterFrameBufferReadDependency(ticket, stages, consumer);
    }
    [[nodiscard]] SceneLightCollector &GetLightCollector() noexcept
    {
        return SceneExecution().GetLightCollector();
    }
    void SetEditorGizmos(EditorGizmos *gizmos)
    {
        SceneExecution().SetEditorGizmos(gizmos);
    }
    void SetFrameSubmissionBuilder(FrameSubmissionBuildCallback builder)
    {
        SceneExecution().SetFrameSubmissionBuilder(std::move(builder));
    }
    void SetFramePreSetupBuilder(FramePreSetupCallback builder)
    {
        SceneExecution().SetFramePreSetupBuilder(std::move(builder));
    }
    [[nodiscard]] const FrameSubmissionTelemetry &GetFrameSubmissionTelemetry() const noexcept
    {
        return SceneExecution().GetFrameSubmissionTelemetry();
    }
    void SetFrameComputeExecutor(std::function<void(CommandRecordingHandle)> executor)
    {
        SceneExecution().SetFrameComputeExecutor(std::move(executor));
    }
    void SetFrameComputeSubmissionCallback(std::function<void(bool)> callback)
    {
        SceneExecution().SetFrameComputeSubmissionCallback(std::move(callback));
    }
    void SetFrameComputeWorkPredicate(std::function<bool()> predicate)
    {
        SceneExecution().SetFrameComputeWorkPredicate(std::move(predicate));
    }
    void SetFrameAsyncComputeExecutors(std::function<bool(CommandRecordingHandle)> simulation,
                                       std::function<bool(CommandRecordingHandle)> exportPhase,
                                       std::function<bool()> ready, std::function<uint64_t()> generation,
                                       std::function<bool()> partitionedReady = {})
    {
        SceneExecution().SetFrameAsyncComputeExecutors(std::move(simulation), std::move(exportPhase), std::move(ready),
                                                       std::move(generation), std::move(partitionedReady));
    }
    void SetGuiCommandRecorder(std::function<void(CommandRecordingHandle)> callback)
    {
        SceneExecution().SetGuiCommandRecorder(std::move(callback));
    }
    [[nodiscard]] uint32_t AppendPersistentTextureInitializations(FrameSubmissionHost &submission, InxGUI &gui,
                                                                  const std::vector<SceneRenderGraph *> &graphs)
    {
        return SceneExecution().AppendPersistentTextureInitializations(submission, gui, graphs);
    }
    [[nodiscard]] uint32_t AppendScreenPreserveCopy(FrameSubmissionHost &submission, RenderViewId outputId,
                                                    const std::shared_ptr<const RenderTextureGeneration> &source,
                                                    const std::shared_ptr<const RenderTextureGeneration> &destination,
                                                    const std::vector<uint32_t> &dependencies, bool preserveColor,
                                                    bool preserveDepth)
    {
        return SceneExecution().AppendScreenPreserveCopy(submission, outputId, source, destination, dependencies,
                                                         preserveColor, preserveDepth);
    }
    void InitializeSceneRenderTargetAttachments(const RenderTextureGeneration &attachments,
                                                const RenderTextureGeneration &outlineAttachments)
    {
        SceneExecution().InitializeSceneRenderTargetAttachments(attachments, outlineAttachments);
    }
    [[nodiscard]] uint64_t RegisterImGuiSceneTargetTexture(const TextureGpuView &color)
    {
        return SceneExecution().RegisterImGuiSceneTargetTexture(color);
    }
    void SetImGuiSceneTargetLinearColor(uint64_t textureId, bool linear)
    {
        SceneExecution().SetImGuiSceneTargetLinearColor(textureId, linear);
    }
    void UnregisterImGuiSceneTargetTexture(uint64_t textureId)
    {
        SceneExecution().UnregisterImGuiSceneTargetTexture(textureId);
    }
    [[nodiscard]] std::shared_ptr<TextureReadbackTicket> BeginSceneTargetReadback(const SceneRenderTarget &target,
                                                                                  TextureReadbackOutput output)
    {
        return SceneExecution().BeginSceneTargetReadback(target, output);
    }
    [[nodiscard]] bool InitializeScreenUIRenderer(InxScreenUIRenderer &renderer, PixelFormat colorFormat,
                                                  PixelFormat depthFormat, SampleCount samples)
    {
        return SceneExecution().InitializeScreenUIRenderer(renderer, colorFormat, depthFormat, samples);
    }
    [[nodiscard]] bool InitializeParticleGpuSystemManager(
        particle::ParticleGpuSystemManager &manager, particle::ParticleGpuDrawRegistry &drawRegistry,
        particle::GpuBillboardTextureResolver textureResolver,
        particle::GpuParticleVectorFieldTextureResolver vectorFieldTextureResolver,
        particle::GpuParticleSkinnedMeshResolver skinnedMeshResolver,
        const particle::GpuParticleSortProgram &sortProgram, const particle::GpuParticleCullProgram &cullProgram,
        const particle::GpuParticleBoundsProgram &boundsProgram,
        const particle::GpuParticleMigrationProgram &migrationProgram,
        const particle::GpuParticleSpawnProgram &spawnProgram,
        const particle::GpuParticleRibbonProgram &ribbonTopologyProgram,
        particle::CompiledParticleShader stateGatherShader,
        const particle::GpuParticleGraphicsPrograms &graphicsPrograms)
    {
        return SceneExecution().InitializeParticleGpuSystemManager(
            manager, drawRegistry, std::move(textureResolver), std::move(vectorFieldTextureResolver),
            std::move(skinnedMeshResolver), sortProgram, cullProgram, boundsProgram, migrationProgram, spawnProgram,
            ribbonTopologyProgram, std::move(stateGatherShader), graphicsPrograms);
    }
    void RecordScenePickingDraws(CommandRecordingHandle command, uint32_t width, uint32_t height,
                                 TextureHandle colorTexture, TextureViewHandle colorView, bool &colorInitialized,
                                 TextureHandle depthTexture, TextureViewHandle depthView, PixelFormat depthFormat,
                                 bool &depthInitialized, BufferHandle readbackBuffer, uint32_t pixelX, uint32_t pixelY,
                                 SceneRenderGraph &sceneGraph, const glm::mat4 &viewMatrix,
                                 particle::ParticleGpuDrawRegistry *particleRegistry)
    {
        SceneExecution().RecordScenePickingDraws(command, width, height, colorTexture, colorView, colorInitialized,
                                                 depthTexture, depthView, depthFormat, depthInitialized, readbackBuffer,
                                                 pixelX, pixelY, sceneGraph, viewMatrix, particleRegistry);
    }
    void AppendBackendFrameProfileSummary(std::ostream &oss)
    {
        SceneExecution().AppendBackendFrameProfileSummary(oss);
    }
    void ResetBackendFrameProfileSummary()
    {
        SceneExecution().ResetBackendFrameProfileSummary();
    }
};

} // namespace rhi
} // namespace infernux
