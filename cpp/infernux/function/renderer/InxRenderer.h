#pragma once

#include <function/renderer/lighting/ShadowFrame.h>

// Minimal includes required for public API value types and POD members
#include "CaptureService.h"
#include "GameScreenOutput.h"
#include "GpuResidency.h"
#include "GraphEvents.h"
#include "InxRenderStruct.h"
#include "ProfileConfig.h"
#include "RenderViewSchedule.h"
#include "ScenePickingTypes.h"
#include "particle/ParticleGpuViewDiagnostics.h"
#include "rhi/RenderTextureRegistry.h"
#include "rhi/RhiDescriptors.h"
#include <array>
#include <chrono>
#include <core/log/InxLog.h> // LogLevel enum (used in SetLogLevel)
#include <core/threading/FrameWorkProfile.h>
#include <core/types/GameFrameTiming.h>
#include <core/types/InxApplication.h> // InxAppMetadata value type (public methods)
#include <core/types/ShaderBuildStatistics.h>
#include <cstdint>
#include <functional>
#include <glm/glm.hpp>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace infernux
{
namespace rhi
{
class ComputeBuffer;
}
struct RenderViewData;
struct RenderViewPlan;
struct EditorGizmosContext;
class RenderWorldFrame;
struct RenderWorldPublication;
class RuntimeWorld;
class AssetLoadTicket;
struct TextureCpuData;
class FrameWorkOwner;
enum class FrameGpuAvailability : uint8_t;
class FrameCpuStorageClaim;
struct PreviewImage;
struct PreviewGeometryUpload;
struct RenderGraphDescription;
enum class ShaderProgramDomain : uint8_t;
// ============================================================================
// Forward declarations for private subsystem types.
// Full definitions are in InxRenderer.cpp. Keeping them out of this header
// eliminates the transitive include fan-out that made every InxRenderer.h
// consumer recompile when any subsystem changed.
// ============================================================================
class EditorGizmos;
class EditorTools;
class GizmosDrawCallBuffer;
namespace particle
{
class ParticleGpuDrawRegistry;
class ParticleGpuSystemManager;
struct GpuParticleOutputProgram;
struct GpuParticleCollisionDevicePayload;
} // namespace particle
class InxGUI;
class InxGUIRenderable;
class InxMaterial;
class InxMesh;
namespace rhi
{
class Backend;
class ComputeHost;
class RendererBackendHost;
struct CommandRecordingHandle;
class RenderTexture;
struct RenderTextureDesc;
class TextureReadbackTicket;
} // namespace rhi
class InxView;
class OutlineRenderer;
class RenderPipelineCallback;
class ResourcePreviewManager;
class Scene;
class ScenePickingService;
class SceneRenderGraph;
class SceneRenderTarget;
class InxGUIContext;
class InxScreenUIRenderer;
struct UIShaderMaterialBinding;
class GameScreenOutputs;
class FullscreenPipeline;
struct ShaderProgramArtifact;
struct ShaderStagePair;
struct ShaderProgramKey;

struct RendererFrameTelemetrySnapshot
{
    uint64_t frame = 0;
    ShaderBuildStatistics shaderBuild;
    bool sceneViewVisible = false;
    bool sceneTargetReady = false;
    bool gameCameraEnabled = false;
    bool gameCameraAvailable = false;
    size_t gameCameraCount = 0;
    std::vector<uint64_t> gameCameraIds;
    std::vector<uint64_t> gameRenderViewIds;
    bool gameTargetReady = false;
    uint32_t sceneTargetWidth = 0;
    uint32_t sceneTargetHeight = 0;
    uint32_t gameTargetWidth = 0;
    uint32_t gameTargetHeight = 0;
    size_t sceneDrawCallCount = 0;
    size_t sceneShadowDrawCallCount = 0;
    size_t gameDrawCallCount = 0;
    size_t gameShadowDrawCallCount = 0;
    uint32_t sceneShadowViewCount = 0;
    uint32_t gameShadowViewCount = 0;
    uint32_t sceneShadowAssignmentCount = 0;
    uint32_t gameShadowAssignmentCount = 0;
    uint64_t sceneShadowResourceIdentity = 0;
    uint64_t gameShadowResourceIdentity = 0;
    size_t lightCount = 0;
    uint64_t sceneTemporalDiscontinuityRevision = 0;
    uint64_t temporalHistoryInvalidationCount = 0;
    uint64_t sceneRenderViewId = 0;
    uint64_t gameRenderViewId = 0;
    size_t sceneTemporalHistoryCount = 0;
    size_t gameTemporalHistoryCount = 0;
    size_t sceneValidTemporalHistoryCount = 0;
    size_t gameValidTemporalHistoryCount = 0;
    uint32_t sceneTemporalSampleIndex = 0;
    uint32_t gameTemporalSampleIndex = 0;
    size_t gpuParticleSystemCount = 0;
    size_t gpuParticleOutputCount = 0;
    uint64_t gpuParticleCapacity = 0;
    uint64_t gpuParticleLastScheduledFrame = 0;
    size_t gpuParticleScheduledSystemCount = 0;
    size_t gpuParticleSimulatingSystemCount = 0;
    size_t gpuParticleRenderingSystemCount = 0;
    uint64_t gpuParticleRequestedSpawnCount = 0;
    size_t gpuParticleContinuationSystemCount = 0;
    uint64_t gpuParticleContinuationCapacity = 0;
    uint32_t gpuParticleContinuationProgramGeneration = 0;
    uint64_t gpuParticleContinuationPrepareRecordCalls = 0;
    uint64_t gpuParticleContinuationClassifyRecordCalls = 0;
    uint64_t gpuParticleContinuationDispatchRecordCalls = 0;
    size_t gpuParticleContinuationResetPendingCount = 0;
    size_t gpuParticleContactRuntimeSystemCount = 0;
    uint64_t gpuParticleContactRecordCapacity = 0;
    uint64_t gpuParticleContactWorkItemCapacity = 0;
    uint64_t gpuParticleContactResidentBytes = 0;
    uint64_t gpuParticleContactPrepareRecordCalls = 0;
    uint64_t gpuParticleContactSolveRecordCalls = 0;
    uint64_t gpuParticleCollisionSceneRevision = 0;
    uint32_t gpuParticleCollisionSceneColliderCount = 0;
    uint64_t gpuParticleCollisionSceneTopologyRevision = 0;
    uint32_t gpuParticleCollisionSceneMeshVertexCount = 0;
    uint32_t gpuParticleCollisionSceneMeshIndexCount = 0;
    uint32_t gpuParticleCollisionSceneMeshBvhNodeCount = 0;
    std::string sceneRenderGraphName;
    std::string gameRenderGraphName;
    uint64_t sceneRenderGraphExecutionCount = 0;
    uint64_t gameRenderGraphExecutionCount = 0;
    uint64_t viewScheduleBuildCount = 0;
    bool sceneRenderGraphCurrentExecuted = false;
    bool gameRenderGraphCurrentExecuted = false;
    std::vector<std::string> sceneRenderGraphPassNames;
    std::vector<std::string> gameRenderGraphPassNames;
    std::string sceneRenderGraphDebug;
    std::string gameRenderGraphDebug;
    uint64_t submissionGeneration = 0;
    bool submissionComputeQueueIndependent = false;
    bool submissionTransferQueueIndependent = false;
    bool submissionAsyncComputeActive = false;
    bool submissionParallelComputeGraphics = false;
    uint32_t submissionBatchCount = 0;
    uint32_t submissionGraphicsBatchCount = 0;
    uint32_t submissionComputeBatchCount = 0;
    uint32_t submissionTransferBatchCount = 0;
    uint32_t submissionCrossQueueDependencyCount = 0;
    uint32_t submissionUnorderedComputeGraphicsPairCount = 0;
    uint64_t submissionResidentComputeWriteSerial = 0;
    uint64_t submissionLatestBackgroundComputeSerial = 0;
    bool submissionResidentComputeWaitPending = false;
    double gameRenderMs = 0.0;
    double gameOnlyFrameMs = 0.0;
    double sceneUpdateMs = 0.0;
    double guiBuildMs = 0.0;
    double prepareFrameMs = 0.0;
    uint64_t guiFrame = 0;
    bool guiFrameRequested = false;
    double guiFrameIntervalMs = 0.0;
    double guiFrameUntilDueMs = 0.0;
    uint64_t guiFrameConsumeCount = 0;
    uint64_t guiFrameApprovedCount = 0;
    uint64_t guiFrameForcedCount = 0;
    uint64_t guiFrameRequestCount = 0;
    std::unordered_map<std::string, double> guiPanelTimesMs;
    std::unordered_map<std::string, std::unordered_map<std::string, double>> guiPanelSubTimesMs;
};

struct MsaaStateSnapshot
{
    int activeSamples = 1;
    int sceneRequestedSamples = 0;
    int gameRequestedSamples = 0;
    uint32_t supportedSampleMask = 0;
    bool requestConflict = false;
    bool sceneTargetAligned = true;
    bool gameTargetAligned = true;
    bool materialPipelinesAligned = true;
    uint64_t sceneMsaaColorBytes = 0;
    uint64_t gameMsaaColorBytes = 0;
    uint64_t reconfigurationCount = 0;
    uint64_t rejectedRequestCount = 0;
};

struct UIPerformanceMetricStats
{
    size_t sampleCount = 0;
    double meanMs = 0.0;
    double medianMs = 0.0;
    double p95Ms = 0.0;
    double p99Ms = 0.0;
    double maxMs = 0.0;
};

struct RendererUIPerformanceSnapshot
{
    uint64_t firstFrame = 0;
    uint64_t lastFrame = 0;
    size_t sampleCount = 0;
    UIPerformanceMetricStats guiBuild;
    std::unordered_map<std::string, UIPerformanceMetricStats> panelTimes;
    std::unordered_map<std::string, std::unordered_map<std::string, UIPerformanceMetricStats>> panelSubTimes;
};

struct RendererFramePerformanceSample
{
    static constexpr size_t InputPhaseCount = 8;
    uint64_t frame = 0;
    uint64_t opportunity = 0;
    uint64_t startNs = 0;
    double frameMs = 0.0;
    double hostMs = 0.0;
    double lateWorkMs = 0.0;
    double runtimeContinuationMs = 0.0;
    bool submitted = false;
    bool presented = false;
    bool gpuSlotUnavailable = false;
    double gameOnlyMs = 0.0;
    double renderMs = 0.0;
    double sceneMs = 0.0;
    double guiMs = 0.0;
    double prepareMs = 0.0;
    double inputMs = 0.0;
    std::array<double, InputPhaseCount> inputPhases{};
    uint32_t inputEventCount = 0;
    uint32_t rawMouseMotionCount = 0;
    uint32_t dispatchedMouseMotionCount = 0;
    bool inputIdle = false;
    double callbacksMs = 0.0;
    double preDrawSetupMs = 0.0;
    double viewScheduleMs = 0.0;
    double postSubmitMs = 0.0;
    double postDrawCallbackMs = 0.0;
    double gpuWaitMs = 0.0;
    double drawMs = 0.0;
    std::array<double, 6> drawPhases{};
};

struct RendererFramePerformanceSnapshot
{
    uint64_t firstFrame = 0;
    uint64_t lastFrame = 0;
    size_t sampleCount = 0;
    size_t droppedSampleCount = 0;
    size_t targetSampleCount = 0;
    bool active = false;
    UIPerformanceMetricStats frame;
    UIPerformanceMetricStats host;
    UIPerformanceMetricStats lateWork;
    UIPerformanceMetricStats gameOnly;
    UIPerformanceMetricStats render;
    UIPerformanceMetricStats scene;
    UIPerformanceMetricStats gui;
    UIPerformanceMetricStats prepare;
    UIPerformanceMetricStats input, callbacks, preDrawSetup, viewSchedule, postSubmit, postDrawCallback, gpuWait, draw;
    std::array<UIPerformanceMetricStats, RendererFramePerformanceSample::InputPhaseCount> inputPhases;
    std::array<UIPerformanceMetricStats, 6> drawPhases;
    uint64_t queuedInputEvents = 0;
    uint64_t rawMouseMotions = 0;
    uint64_t dispatchedMouseMotions = 0;
    uint64_t idleFrames = 0;
    size_t submittedFrames = 0;
    size_t presentedFrames = 0;
    size_t unavailableGpuFrames = 0;
    std::vector<RendererFramePerformanceSample> slowestFrames;
    std::vector<RendererFramePerformanceSample> slowestInputFrames;
    std::vector<FrameWorkSourceProfile> workSources;
};

/// A foreground fact for the Engine's shared execution owner, not a neural
/// scheduling policy. Offscreen compute does not need a Renderer to advance.
struct RenderFrameResult
{
    bool foregroundReady = false;
    bool submitted = false;
    uint64_t presentationAcceptedNs = 0;
    bool pendingStepView = false;
    bool waitingForDisplayWork = false;
    uint64_t queuedDisplayWorld = 0;
    bool gameAwaitingDesktop = false;
};

class InxRenderer
{
  public:
    explicit InxRenderer(rhi::Backend &backend);
    ~InxRenderer();
    [[nodiscard]] std::shared_ptr<rhi::RenderTexture> CreateRenderTexture(const rhi::RenderTextureDesc &description,
                                                                          const std::string &assetGuid = {});
    [[nodiscard]] std::shared_ptr<rhi::RenderTexture> LoadRenderTexture(const std::string &guid);
    [[nodiscard]] std::shared_ptr<rhi::RenderTexture> GetCameraOutputTexture(class Camera &camera);
    void RequestCameraRender(Camera &camera);
    void ReconfigureImportedRenderTexture(const std::string &guid, const rhi::RenderTextureDesc &description);
    void PrepareMaterialTextureAssets(const std::shared_ptr<InxMaterial> &material);
    bool InvalidateMaterialTextureAssets(const std::string &owner, const std::string &guid, bool deleted);
    uint64_t GetRenderTextureUITextureId(const std::shared_ptr<rhi::RenderTexture> &texture);
    std::array<uint64_t, 3> GetImportedRenderTexturePreview(const std::string &guid);
    std::array<uint64_t, 3> RequestSceneCameraPreview(uint64_t cameraId, const RenderGraphDescription *description);

    InxRenderer(const InxRenderer &) = delete;
    InxRenderer &operator=(const InxRenderer &) = delete;
    InxRenderer &operator=(InxRenderer &&) = delete;
    InxRenderer(InxRenderer &&) = delete;

    void SetAppMetadata(InxAppMetadata appMetaData);

    void Init(int width, int height, InxAppMetadata appMetaData, const std::string &pipelineCacheDirectory = {},
              const std::function<void(const char *, double)> &startupPhase = {});
    void PreparePipeline();
    RenderFrameResult DrawFrame(bool pace);
    [[nodiscard]] bool IsDrawingFrame() const noexcept
    {
        return m_drawingFrame;
    }

    /// @brief Force the next DrawFrame() to simulate with an exact delta time
    /// instead of the wall clock. Used by Infernux::Tick so graphical frames
    /// can be stepped deterministically with the same contract as headless.
    void OverrideNextFrameDeltaTime(float seconds, bool explicitSimulation = true)
    {
        m_nextFrameDeltaTimeOverride = seconds;
        m_nextFrameDeltaIsExplicit = explicitSimulation;
    }

    /// @brief Drain GPU work before destructive scene/resource replacement.
    void WaitForGpuIdle();
    void RetireActiveSceneViews();
    void WaitForPresentation();
    void PrefetchMeshes(const std::vector<std::string> &guids);
    void PrefetchMeshMaterials(const std::vector<std::shared_ptr<InxMaterial>> &materials);
    void PrepareSceneAssets(bool waitForMeshUploads);
    void QueueSceneMaterialAssets(const std::vector<std::string> &materialGuids);
    void SetAuthoringParticlePrograms(std::vector<particle::GpuParticleOutputProgram> outputs);
    void SetAuthoringScreenMaterials(std::vector<UIShaderMaterialBinding> materials);
    void WarmUIMaterials(const std::vector<UIShaderMaterialBinding> &screenMaterials,
                         const std::vector<UIShaderMaterialBinding> &worldMaterials);
    [[nodiscard]] bool PrepareSceneMaterialTextures(const std::vector<std::string> &guids, bool wait);
    [[nodiscard]] size_t GetPendingMeshUploadCount() const;
    [[nodiscard]] uint64_t GetSubmittedMeshUploadCount() const;
    [[nodiscard]] size_t GetResidentMeshVertexBufferCount() const;
    [[nodiscard]] uint64_t GetCompletedMeshUploadCount() const;
    [[nodiscard]] uint64_t GetAsyncMeshUploadCount() const;
    [[nodiscard]] size_t GetPendingTextureCpuLoadCount() const;
    [[nodiscard]] size_t GetPendingTextureUploadCount() const;
    [[nodiscard]] uint64_t GetSubmittedTextureUploadCount() const;
    [[nodiscard]] uint64_t GetCompletedTextureUploadCount() const;
    [[nodiscard]] uint64_t GetAsyncTextureUploadCount() const;
    [[nodiscard]] uint64_t GetStagingPoolBytes() const;
    [[nodiscard]] size_t GetStagingPoolBufferCount() const;
    [[nodiscard]] uint64_t GetStagingAllocationCount() const;
    [[nodiscard]] uint64_t GetStagingReuseCount() const;
    [[nodiscard]] uint64_t GetStagingDiscardCount() const;
    [[nodiscard]] uint64_t GetTextureGpuResidentBytes() const;
    [[nodiscard]] uint64_t GetTextureGpuBudgetBytes() const;
    [[nodiscard]] size_t GetTextureGpuCacheEntryCount() const;
    [[nodiscard]] size_t GetRetiredTextureGpuLeaseCount() const;
    [[nodiscard]] uint64_t GetTextureGpuEvictionCount() const;
    void SetTextureGpuBudgetBytes(uint64_t bytes);
    [[nodiscard]] size_t TrimTextureGpuBudget();
    [[nodiscard]] uint64_t GetMeshGpuResidentBytes() const;
    [[nodiscard]] uint64_t GetMeshGpuBudgetBytes() const;
    [[nodiscard]] size_t GetMeshGpuCacheEntryCount() const;
    [[nodiscard]] size_t GetRetiredMeshGpuLeaseCount() const;
    [[nodiscard]] uint64_t GetMeshGpuEvictionCount() const;
    [[nodiscard]] MeshIndexFormat GetObjectMeshIndexFormat(uint64_t objectId) const;
    [[nodiscard]] uint64_t GetObjectMeshIndexBufferBytes(uint64_t objectId) const;
    void SetMeshGpuBudgetBytes(uint64_t bytes);
    [[nodiscard]] size_t TrimMeshGpuBudget();
    [[nodiscard]] GpuResidencySnapshot GetGpuResidencySnapshot() const;
    /// Non-blocking completion poll for headless/tool loops that are not
    /// currently advancing DrawFrame(). Never waits for a queue or device.
    void PollGpuCompletions();
    [[nodiscard]] bool HasPendingGameScreenCompletion() const;
    void PollGameScreenCompletions();
    bool AdvanceRequiredRenderResources(const std::function<FrameGpuAvailability()> &gpuAvailability);
    [[nodiscard]] uint64_t RegisterFrameWork(FrameWorkOwner &owner);
    [[nodiscard]] bool HasPendingBackgroundGpuWork(bool includeScreenOutputs = true) const;
    [[nodiscard]] RendererFrameTelemetrySnapshot GetFrameTelemetrySnapshot();
    [[nodiscard]] uint64_t BeginFramePerformanceWindow(size_t sampleCount = 240);
    [[nodiscard]] RendererFramePerformanceSnapshot GetFramePerformanceWindow() const;
    [[nodiscard]] const auto &GetFramePerformanceHistory() const noexcept
    {
        return m_framePerformanceHistory;
    }
    [[nodiscard]] bool HasFramePerformanceSample() const
    {
        return m_framePerformanceStart != FrameClock::time_point{};
    }
    void RecordFramePerformanceSample(const RenderFrameResult &result, std::chrono::steady_clock::time_point drawEnd,
                                      double lateWorkMs, double runtimeContinuationMs);
    [[nodiscard]] uint64_t RequestGpuParticleViewDiagnostics(bool gameView, uint64_t graphInstanceId,
                                                             uint64_t cameraComponentId = 0);
    [[nodiscard]] particle::GpuParticleViewDiagnosticSnapshot
    QueryGpuParticleViewDiagnostics(bool gameView, uint64_t requestId, uint64_t cameraComponentId = 0) const;
    [[nodiscard]] RendererUIPerformanceSnapshot GetUIPerformanceSnapshot(size_t maxSamples = 240) const;
    [[nodiscard]] uint64_t GetGpuResidencyBudgetBytes() const;
    void SetGpuResidencyBudgetBytes(uint64_t bytes);
    [[nodiscard]] size_t TrimGpuResidencyBudget();
    [[nodiscard]] std::vector<GpuAssetResidencyRecord> GetAssetGpuResidency() const;

    void LoadShader(const char *name, const std::vector<char> &code, const char *type);
    void SetShaderAssetResolver(std::function<bool(const std::string &, const std::string &)> resolver);
    bool PublishShaderProgramArtifact(const ShaderProgramArtifact &artifact);
    [[nodiscard]] std::shared_ptr<void> PrepareShaderProgramOnWorker(const ShaderProgramArtifact &artifact) const;
    bool PublishPreparedShaderProgramArtifact(const ShaderProgramArtifact &artifact,
                                              const std::shared_ptr<void> &prepared);
    bool PublishShaderProgramArtifacts(const std::vector<ShaderProgramArtifact> &artifacts);
    void InvalidateUIMaterialProgram(const ShaderStagePair &stages);
    void RetireShaderProgramArtifact(const ShaderProgramKey &key);
    [[nodiscard]] bool HasShaderProgramArtifact(const ShaderProgramKey &programKey) const;
    [[nodiscard]] std::shared_ptr<const ShaderProgramArtifact>
    ResolveShaderProgramArtifact(const std::shared_ptr<InxMaterial> &material,
                                 std::optional<ShaderProgramDomain> expectedDomain);
    void SetShaderProgramArtifactResolver(
        std::function<void(const std::shared_ptr<InxMaterial> &, std::optional<ShaderProgramDomain>)> resolver);
    void SetMaterialShaderDomainInspector(
        std::function<std::optional<ShaderProgramDomain>(const std::shared_ptr<InxMaterial> &)> inspector);
    [[nodiscard]] bool CanPreviewMaterialOnMesh(const std::shared_ptr<InxMaterial> &material) const;
    void SetUIMaterialShaderValidator(
        std::function<bool(const std::shared_ptr<InxMaterial> &, ShaderProgramDomain)> validator);
    bool HasShader(const std::string &name, const std::string &type) const;

    /// @brief Store shader render-state annotations (forwarded to InxVkCoreModular)
    void StoreShaderRenderMeta(const std::string &shaderId, const std::string &cullMode, const std::string &depthWrite,
                               const std::string &depthTest, const std::string &blend, int queue,
                               const std::string &passTag = "", const std::string &stencil = "",
                               const std::string &alphaClip = "");
    bool GetUserEvent();
    uint64_t QueueSyntheticKeyInput(int scancode, bool pressed, bool repeat = false);
    uint64_t QueueSyntheticMouseButtonInput(int button, bool pressed, float x, float y);
    uint64_t QueueSyntheticMouseMotionInput(float x, float y, float deltaX, float deltaY);
    uint64_t QueueSyntheticMouseWheelInput(float horizontal, float vertical);
    uint64_t QueueSyntheticTextInput(const std::string &text);
    uint64_t QueueSyntheticCloseRequest();
    [[nodiscard]] uint64_t GetLastProcessedSyntheticInputSequence() const;
    [[nodiscard]] size_t GetPendingSyntheticInputCount() const;
    void ShowWindow();
    void HideWindow();
    /// Player-only: apply chrome from the environment and show the window as
    /// soon as the SDL window exists, before Vulkan device and pipeline work.
    /// Drain startup events without revealing the hidden native window.
    /// Returns false if the user requested close/quit.
    [[nodiscard]] bool PumpStartupEvents();
    [[nodiscard]] bool IsWindowMinimized() const;
    void SetWindowIcon(const std::string &iconPath);
    void SetWindowFullscreen(bool fullscreen);
    void SetWindowTitle(const std::string &title);
    void SetWindowMaximized(bool maximized);
    void SetWindowResizable(bool resizable);

    // Close-request interception (delegates to InxView)
    bool IsCloseRequested() const;
    void ConfirmClose();
    void CancelClose();

    void SetGUIFonts(const std::string &uiFontPath, const std::string &uiCjkFontPath, const std::string &monoFontPath,
                     float fontSize);
    void InvalidateGUIFontAsset(const std::string &path);
    float GetDisplayScale() const;
    void RegisterGUIRenderable(const char *name, std::shared_ptr<InxGUIRenderable> renderable, int priority = 0);
    void UnregisterGUIRenderable(const char *name);
    void QueueDockTabSelection(const char *windowId, bool allowDuringModal = false);
    void SetGUIPlayerMode(bool enabled);

    // ImGui texture management
    uint64_t SubmitTextureForImGui(const std::string &name, const unsigned char *pixels, size_t byteCount, int width,
                                   int height, rhi::FilterMode filter = rhi::FilterMode::Linear, bool pinned = false,
                                   std::function<bool()> canPublish = {});
    uint64_t SubmitTextureForImGui(const std::string &name, std::shared_ptr<const TextureCpuData> pixels,
                                   rhi::FilterMode filter, bool pinned, std::function<bool()> canPublish,
                                   std::shared_ptr<FrameCpuStorageClaim> storage = {});
    uint64_t PublishImmediateRgba8TextureForImGui(const std::string &name, const unsigned char *pixels,
                                                  size_t byteCount, int width, int height,
                                                  rhi::FilterMode filter = rhi::FilterMode::Linear,
                                                  bool pinned = false);
    uint64_t PublishComputeBufferTextureForImGui(const std::string &name,
                                                 const std::shared_ptr<rhi::ComputeBuffer> &buffer, uint64_t byteOffset,
                                                 int width, int height,
                                                 rhi::FilterMode filter = rhi::FilterMode::Linear, bool pinned = false);
    uint64_t QueryImportedTextureForImGui(const std::string &name, const std::string &textureGuid, bool &progressed,
                                          bool &pending, bool waitForPreparation = false);
    uint64_t SubmitDocumentTextureForImGui(const std::string &name, std::shared_ptr<const TextureCpuData> pixels,
                                           std::function<bool()> canPublish,
                                           std::shared_ptr<FrameCpuStorageClaim> storage = {});
    void SupersedePendingImGuiTextureUploads(const std::string &name);
    void RemoveImGuiTexture(const std::string &name);
    bool HasImGuiTexture(const std::string &name) const;
    uint64_t GetImGuiTextureId(const std::string &name) const;
    void SetEditorIconsDirectory(const std::string &path);
    uint64_t GetEditorIconId(const std::string &name) const;
    [[nodiscard]] ImGuiTexturePublication GetImGuiTexturePublication(const std::string &name) const;
    uint64_t GetImGuiTextureVersion(const std::string &name) const;
    uint64_t GetFailedImGuiTextureVersion(const std::string &name) const;
    void SetImGuiTextureBudgetBytes(uint64_t bytes);
    [[nodiscard]] size_t TrimImGuiTextureBudget();
    [[nodiscard]] uint64_t GetImGuiTextureBudgetBytes() const;
    [[nodiscard]] uint64_t GetImGuiTextureResidentBytes() const;
    [[nodiscard]] size_t GetImGuiTextureEntryCount() const;
    [[nodiscard]] size_t GetPendingImGuiTextureUploadCount() const;
    [[nodiscard]] uint64_t GetPendingImGuiTextureUploadBytes() const;
    [[nodiscard]] uint64_t GetSubmittedImGuiTextureUploadCount() const;
    [[nodiscard]] uint64_t GetCompletedImGuiTextureUploadCount() const;
    [[nodiscard]] uint64_t GetAsyncImGuiTextureUploadCount() const;
    [[nodiscard]] uint64_t GetImGuiTextureEvictionCount() const;

    // Resource preview manager
    ResourcePreviewManager *GetResourcePreviewManager();

    void SetLogLevel(LogLevel level);

    // Scene system integration
    void InitializeDefaultScene();
    void InitializeRuntimeScene();
    void UpdateSceneLighting();

    // Scene render target for offscreen rendering. Replacements publish all
    // resources at one device completion epoch shared with their framebuffers.
    uint64_t GetSceneTextureId() const;
    [[nodiscard]] std::string GetSceneViewError() const;
    void BeginEditorPlayPresentation();
    void EndEditorPlayPresentation();
    /// Texture, pixel World, input enabled, and the newly rendered World (or zero).
    std::array<uint64_t, 4> GetEditorScenePresentation();
    void ResizeSceneRenderTarget(uint32_t width, uint32_t height);
    [[nodiscard]] std::shared_ptr<rhi::TextureReadbackTicket> RequestRenderTargetReadback(bool gameView);
    [[nodiscard]] std::shared_ptr<rhi::TextureReadbackTicket> RequestImGuiTextureReadback(const std::string &name);
    [[nodiscard]] uint64_t RequestCapture(CaptureSource source, const std::string &outputPath,
                                          uint64_t cameraComponentId = 0);
    [[nodiscard]] CaptureSnapshot QueryCapture(uint64_t captureId) const;
    void SetCaptureCompletionCallback(std::function<void(uint64_t)> callback);
    [[nodiscard]] bool CancelCapture(uint64_t captureId);
    [[nodiscard]] uint64_t RequestScenePick(float x, float y, float viewportWidth, float viewportHeight);
    [[nodiscard]] ScenePickSnapshot QueryScenePick(uint64_t requestId) const;

    // Editor gizmos
    void SetShowGrid(bool show);
    bool IsShowGrid() const;
    EditorGizmos &GetEditorGizmos();

    /// @brief Access editor tools (translate/rotate/scale gizmo)
    EditorTools *GetEditorTools();

    /// @brief Access the component gizmos draw call buffer used by the scripting layer
    GizmosDrawCallBuffer *GetGizmosDrawCallBuffer();

    particle::ParticleGpuDrawRegistry *GetParticleGpuDrawRegistry();
    particle::ParticleGpuSystemManager *GetParticleGpuSystemManager();
    [[nodiscard]] uint32_t GetMaxFramesInFlight() const noexcept;
    [[nodiscard]] uint64_t GetNextFrameIndex() const noexcept
    {
        return m_frameCount + 1;
    }

    /// @brief Set one selected object as both the gizmo target and outline target.
    void SetSelectedObjectId(uint64_t objectId);
    /// @brief Publish the primary gizmo target separately from the objects outlined for selection.
    void SetSelectionState(uint64_t primaryObjectId, const std::vector<uint64_t> &outlineObjectIds);
    [[nodiscard]] uint64_t GetSelectedObjectId() const
    {
        return m_selectedObjectId;
    }

    // Material pipeline refresh - call this after modifying material shader paths
    bool RefreshMaterialPipeline(std::shared_ptr<InxMaterial> material);

    [[nodiscard]] std::shared_ptr<PreviewImage> BeginMaterialPreviewGPU(const std::shared_ptr<InxMaterial> &material,
                                                                        int size, bool &progressed,
                                                                        bool *texturePending = nullptr);

    bool PrepareMeshPreviewMaterials(const std::vector<std::shared_ptr<InxMaterial>> &sources,
                                     std::vector<std::shared_ptr<InxMaterial>> &prepared, bool &progressed);
    [[nodiscard]] std::shared_ptr<PreviewImage>
    BeginMeshPreviewGPU(const InxMesh &mesh, const std::vector<std::shared_ptr<InxMaterial>> &materials, int size,
                        std::shared_ptr<PreviewGeometryUpload> &geometry, bool &progressed, bool &materialsChanged);
    uint64_t PublishPreviewImageForImGui(const std::string &name, const std::shared_ptr<PreviewImage> &image);

    uint64_t RenderMeshPreviewGPUImGuiCamera(const InxMesh &mesh,
                                             const std::vector<std::shared_ptr<InxMaterial>> &materials, int size,
                                             const glm::mat4 &view, const glm::mat4 &proj, const glm::vec3 &cameraPos,
                                             std::shared_ptr<PreviewGeometryUpload> &geometry, bool &progressed,
                                             bool cloneMaterials = false);

    /// Currently-published live mesh preview descriptor id (0 when absent).
    [[nodiscard]] uint64_t GetMeshPreviewDisplayTextureId() const;
    uint64_t RenderModelAnimationPreview(const std::shared_ptr<InxMesh> &mesh, const std::string &take, float seconds,
                                         int size, uint64_t dependencyRevision);

    // Invalidate shader cache for hot-reload (must call before loading new shader code)
    void InvalidateShaderCache(const std::string &shaderId, const std::string &shaderType = "");

    // Invalidate cached GPU texture and force materials to re-resolve it
    void InvalidateTextureCache(const std::string &texturePath);

    // Retire all GPU generations for a deleted Mesh asset identity.
    void InvalidateMeshCache(const std::string &meshGuid);

    // Remove pipeline render data for a specific material (releases shared_ptr)
    void RemoveMaterialPipeline(const std::string &materialName);

    // ========================================================================
    // Render Graph Access (for Python/ML integration)
    // ========================================================================

    /// @brief Get the scene render graph for pass configuration and output access
    /// @return Pointer to SceneRenderGraph, or nullptr if not initialized
    SceneRenderGraph *GetSceneRenderGraph();
    SceneRenderGraph *GetCameraRenderGraph(uint64_t cameraComponentId = 0);
    std::shared_ptr<GraphEventInterest> WatchGraphEvents(const std::string &label);
    GraphEventQueue TakeGraphEvents();

    /// @brief Set a custom render pipeline provided through ScriptableRenderContext.
    /// Pass nullptr to revert to the default C++ rendering path.
    void SetRenderPipeline(std::shared_ptr<RenderPipelineCallback> pipeline);

    // ========================================================================
    // Game Camera Render Target (for Game View panel)
    // ========================================================================

    /// @brief Get Game View texture ID for ImGui display
    uint64_t GetGameTextureId();
    /// @brief Get zero-lag same-submission live Game View texture ID for ImGui display
    uint64_t GetGameLiveTextureId();
    /// Same native output registry used by the primary convenience accessor.
    /// Consumers keep this lease through GUI/capture/sensor use.
    void RequestGameScreenOutput(const std::string &consumerId, uint64_t worldId, const GameScreenOutputConfig &config,
                                 GameScreenConsumerKind kind = GameScreenConsumerKind::Presentation);
    void ReleaseGameScreenOutput(const std::string &consumerId);
    [[nodiscard]] std::shared_ptr<const GameScreenSample> AcquireGameScreenOutput(uint64_t worldId);
    [[nodiscard]] GameScreenOutputStatus GetGameScreenOutputStatus(uint64_t worldId) const;
    void SetGameStatisticsWorld(uint64_t worldId) noexcept;
    [[nodiscard]] GameScreenStatisticsSample GetGameScreenStatistics(uint64_t worldId) const noexcept;
    [[nodiscard]] uint64_t GetGameScreenTextureId(const std::shared_ptr<const GameScreenSample> &sample);
    uint64_t GetGameScreenLiveTextureId(uint64_t worldId);

    /// Screen-camera graphs have executed and initial uploads have drained.
    [[nodiscard]] bool IsGamePresentationReady() const;
    void PrepareStartupGraphics(const std::string &document);
    [[nodiscard]] std::vector<uint32_t> PollStartupGraphics();

    /// @brief Monotonic generation of the native Game render target.
    ///
    /// The ImGui descriptor changes whenever resize or MSAA reconfiguration
    /// replaces the target, even if the active Scene and Camera are unchanged.
    [[nodiscard]] uint64_t GetGameRenderTargetGeneration() const
    {
        return m_gameRenderTargetGeneration;
    }

    /// @brief Resize the game render target to match Game View panel size
    void ResizeGameRenderTarget(uint32_t width, uint32_t height, rhi::FilterMode filter = rhi::FilterMode::Linear);

    /// @brief Invalidate accumulated temporal effects for selected render views.
    void InvalidateTemporalHistory(bool sceneView = true, bool gameView = true);

    /// @brief Enable/disable game camera rendering
    void SetGameCameraEnabled(bool enabled);

    /// @brief Enable/disable scene view rendering (called by Python panel visibility)
    void SetSceneViewVisible(bool visible);
    [[nodiscard]] bool IsSceneViewVisible() const
    {
        return m_sceneViewVisible;
    }

    /// @brief Check if game camera rendering is enabled
    [[nodiscard]] bool IsGameCameraEnabled() const
    {
        return m_gameCameraEnabled;
    }

    /// @brief Get the previous Game camera CPU command-recording time in milliseconds.
    [[nodiscard]] double GetLastGameRenderMs() const
    {
        return m_lastGameRenderMs;
    }

    /// @brief Get game-only frame cost in ms (SceneUpdate + PrepareFrame + GameRender).
    /// Excludes editor panel rendering (Inspector, Hierarchy, Console, etc.).
    [[nodiscard]] double GetGameOnlyFrameMs() const
    {
        return m_gameOnlyFrameMs;
    }

    /// @brief Get SceneManager::Update + LateUpdate time in ms.
    [[nodiscard]] double GetSceneUpdateMs() const
    {
        return m_sceneUpdateMs;
    }

    /// @brief Get GUI::BuildFrame time in ms (all ImGui panels).
    [[nodiscard]] double GetGuiBuildMs() const
    {
        return m_guiBuildMs;
    }

    /// @brief Get PrepareFrame (collect/cull renderables) time in ms.
    [[nodiscard]] double GetPrepareFrameMs() const
    {
        return m_prepareFrameMs;
    }

    /// @brief Get the exact time uploaded to EngineGlobalsUBO._Time.x.
    /// CPU simulations that mirror vertex displacement use this to stay in
    /// phase with the rendered surface across editor and play transitions.
    [[nodiscard]] float GetShaderTimeSeconds() const
    {
        return m_totalTime;
    }

    /// @brief Get the screen UI renderer for GPU-based 2D screen-space UI
    /// @return Pointer to InxScreenUIRenderer, or nullptr if not initialized
    InxScreenUIRenderer *GetScreenUIRenderer();

    // ========================================================================
    // MSAA Configuration
    // ========================================================================

    /// @brief Set MSAA sample count for both scene and game render targets.
    /// Valid values: 1 (off), 2, 4, 8.  Triggers Vulkan resource recreation.
    void SetMsaaSamples(int samples);

    /// @brief Get current MSAA sample count (1 = off).
    int GetMsaaSamples() const;

    /// @brief Read validated requests, device support and resource alignment.
    [[nodiscard]] MsaaStateSnapshot GetMsaaStateSnapshot() const;

    // ========================================================================
    // Present Mode
    // ========================================================================

    /// @brief Set present mode: 0=IMMEDIATE, 1=MAILBOX, 2=FIFO, 3=FIFO_RELAXED
    void SetPresentMode(int mode);

    /// @brief Set a callback invoked immediately before scene Update.
    /// Gameplay timing is advanced here so scripts observe the current frame.
    void SetFrameBeginCallback(std::function<void(float)> callback)
    {
        m_frameBeginCallback = std::move(callback);
    }

    /// @brief Set a callback invoked each frame before GUI::BuildFrame().
    /// Scene-mutating deferred tasks run here to prevent stale-reference hangs.
    void SetPreGuiCallback(std::function<void()> callback)
    {
        m_preGuiCallback = std::move(callback);
    }

    void SetEditorViewWorldProvider(std::function<uint64_t(bool)> provider)
    {
        m_editorViewWorldProvider = std::move(provider);
    }

    /// @brief Set the callback that runs after frame submission.
    /// Heavy scene-loading work runs here so that it occurs between frames.
    /// The Python callback calls engine.pump_events() internally when needed.
    void SetPostDrawCallback(std::function<void()> callback)
    {
        m_postDrawCallback = std::move(callback);
    }

    /// @brief Get current present mode (0=IMMEDIATE, 1=MAILBOX, 2=FIFO, 3=FIFO_RELAXED)
    int GetPresentMode() const;
    void SetVSyncCount(int count);
    [[nodiscard]] int GetVSyncCount() const noexcept
    {
        return m_vSyncCount;
    }

    // ========================================================================
    // Editor Power-Save / Idle Mode
    // ========================================================================

    /// @brief Enable/disable editor idle mode (reduced FPS when no input).
    void SetEditorIdleEnabled(bool enabled);

    /// @brief Check if editor idle mode is enabled.
    bool IsEditorIdleEnabled() const;

    /// @brief Set the idle-mode target FPS (e.g. 10).  0 disables idling.
    void SetEditorIdleFps(float fps);

    /// @brief Get the current idle-mode target FPS.
    float GetEditorIdleFps() const;

    /// @brief Check if the editor is currently in idle (reduced-FPS) state.
    bool IsEditorIdling() const;

    /// @brief Set the editor-mode FPS cap (e.g. 60). 0 = uncapped.
    /// Only applies outside play mode.
    void SetEditorFpsCap(float fps);

    /// @brief Get the editor-mode FPS cap.
    float GetEditorFpsCap() const;

    /// @brief Set the play/player-mode FPS cap. 0 = uncapped.
    void SetPlayFpsCap(float fps);

    /// @brief Get the play/player-mode FPS cap.
    float GetPlayFpsCap() const;

    /// @brief Tell the renderer whether the engine is in play mode.
    /// In play mode, editor idling is disabled; an explicit play cap may remain.
    /// A Play/Stop edge also drains GPU work and drops Game/Scene view caches
    /// so particle graphs cannot keep retired buffer bindings.
    void SetPlayModeRendering(bool play);

    /// @brief Check if the renderer is in play-mode (uncapped FPS).
    bool IsPlayModeRendering() const;

    /// @brief Force full-speed rendering for the next few frames (e.g. after
    /// a programmatic scene change that doesn't generate SDL events).
    void RequestFullSpeedFrame();

    /// @brief Wake the editor event loop from a background service.
    void RequestExternalWake();

  private:
    [[nodiscard]] GameFramePacing GetGameFramePacing() const noexcept;
    [[nodiscard]] int GetDisplaySyncInterval() const noexcept;
    [[nodiscard]] bool HasAcceptedGameFrame(const RuntimeWorld &world) const;
    [[nodiscard]] bool ShouldDrawSelectionOutline() const;
    void UpdateParticleCollisionScene();
    void ConsumeSceneTemporalDiscontinuity();
    void InvalidateGpuViewStateForSceneBoundary();
    void EnsureScreenUIRenderer();
    void ConfigureFrameSubmission();
    void RecordGuiWindows(rhi::CommandRecordingHandle command);
    static const RenderViewData *MainScreenCamera(const RenderWorldFrame &frame);
    void ConfigureScreenUIMaterialResolver(InxScreenUIRenderer &renderer);

    InxAppMetadata m_appMetadata;
    InxAppMetadata m_rendererMetadata;

    // Delta time tracking
    std::chrono::steady_clock::time_point m_lastFrameTime;
    std::chrono::steady_clock::time_point m_nextPlayerScreenFrame;
    std::chrono::steady_clock::time_point m_nextPacedPresentDeadline;
    float m_playFpsCap = 0.0f;
    int m_vSyncCount = 0;
    uint64_t m_pendingDesktopPresentationRevision = 0;
    struct DesktopGameImage
    {
        uint64_t worldId;
        rhi::RenderViewId outputId;
        uint64_t sequence;
    };
    std::vector<DesktopGameImage> m_recordedDesktopGameImages;
    uint64_t m_desktopSurfaceRevision = 0;
    float m_deltaTime = 0.016f;
    /// Negative = no override. Consumed by the next DrawFrame().
    float m_nextFrameDeltaTimeOverride = -1.0f;
    bool m_nextFrameDeltaIsExplicit = false;
    float m_totalTime = 0.0f;
    float m_smoothDeltaTime = 0.016f;
    uint64_t m_frameCount = 0;

    std::unique_ptr<rhi::RendererBackendHost> m_vkCore;
    rhi::Backend *m_backend = nullptr;
    std::function<void(const std::shared_ptr<InxMaterial> &, std::optional<ShaderProgramDomain>)>
        m_shaderProgramArtifactResolver;
    std::function<std::optional<ShaderProgramDomain>(const std::shared_ptr<InxMaterial> &)>
        m_materialShaderDomainInspector;
    std::function<bool(const std::shared_ptr<InxMaterial> &, ShaderProgramDomain)> m_uiMaterialShaderValidator;
    std::unique_ptr<InxGUI> m_gui;
    std::unique_ptr<InxView> m_view;
    bool m_guiPlayerMode = false;
    uint64_t m_lastSemanticSyntheticInputSequence = 0;
    std::unique_ptr<SceneRenderTarget> m_sceneRenderTarget;
    std::unique_ptr<SceneRenderTarget> m_editorPlayPresentationTarget;
    uint64_t m_editorPlayPresentationWorld = 0;
    bool m_editorPlayPresentationPending = false;
    std::unique_ptr<SceneRenderTarget> ReplaceSceneRenderTarget(uint32_t width, uint32_t height);
    std::unique_ptr<SceneRenderGraph> m_sceneRenderGraph;
    std::unique_ptr<SceneRenderGraph> m_sceneCameraPreviewGraph;
    std::unique_ptr<RenderGraphDescription> m_sceneCameraPreviewDescription;
    std::shared_ptr<rhi::RenderTexture> m_sceneCameraPreviewTarget;
    uint64_t m_sceneCameraPreviewId = 0;
    uint64_t m_sceneCameraPreviewRenderedId = 0;
    std::chrono::steady_clock::time_point m_sceneCameraPreviewDue{};
    void PrepareSceneCameraPreview();
    std::array<uint64_t, 3> GetRenderTexturePreview(const std::shared_ptr<rhi::RenderTexture> &texture);
    GraphEventInterests m_graphEventInterests;
    GraphEventQueue m_graphEvents;
    uint64_t m_temporalHistoryWorldId = 0;
    uint64_t m_observedSceneTemporalDiscontinuityRevision = 0;
    uint64_t m_temporalHistoryInvalidationCount = 0;
    std::unique_ptr<CaptureService> m_captureService;
    FrameWorkOwner *m_frameWorkOwner = nullptr;
    std::unique_ptr<ScenePickingService> m_scenePickingService;
    struct PendingCapture
    {
        uint64_t id = 0;
        CaptureSource source = CaptureSource::Game;
        uint64_t sourceGeneration = 0;
        uint64_t cameraComponentId = 0;
        uint64_t gameWorldId = 0;
        std::shared_ptr<const GameScreenSample> gameSample;
    };
    [[nodiscard]] bool HasPendingCapture(CaptureSource source, uint64_t cameraId = 0) const;
    void SubmitPendingCaptureReadbacks(bool frameSubmitted);
    std::vector<PendingCapture> m_pendingCaptures;
    uint64_t m_sceneRenderTargetGeneration = 0;
    std::vector<std::pair<SceneRenderTarget *, bool>> m_guiTargetEncodings;
    uint64_t m_sceneRenderedWorldId = 0;
    uint64_t m_sceneRenderedTargetGeneration = 0;
    struct SceneFrameStamp
    {
        uint64_t world = 0, epoch = 0, frame = 0;
        bool submitted = false;
        glm::mat4 viewProjection{1.0f};
        bool Matches(uint64_t worldId, uint64_t simulationEpoch, uint64_t worldFrame) const noexcept
        {
            return world == worldId && epoch == simulationEpoch && frame == worldFrame;
        }
    };
    SceneFrameStamp m_consumedSceneFrame;
    uint64_t m_gameRenderTargetGeneration = 0;
    std::unique_ptr<EditorGizmos> m_editorGizmos;
    std::unique_ptr<EditorTools> m_editorTools;
    std::unique_ptr<GizmosDrawCallBuffer> m_componentGizmos;
    std::unique_ptr<particle::ParticleGpuDrawRegistry> m_particleGpuDrawRegistry;
    std::unique_ptr<particle::ParticleGpuSystemManager> m_particleGpuSystemManager;
    std::vector<particle::GpuParticleOutputProgram> m_authoringParticlePrograms;
    uint64_t m_authoringParticleRevision = 0;
    bool m_particleGpuSystemManagerInitializationAttempted = false;
    const Scene *m_particleCollisionSourceScene = nullptr;
    bool m_particleCollisionEmpty = false;
    uint64_t m_particleCollisionPublishedRevision = 1;
    std::shared_ptr<const particle::GpuParticleCollisionDevicePayload> m_particleCollisionAcceptedDevice;
    std::shared_ptr<const particle::GpuParticleCollisionDevicePayload> m_particleCollisionPendingDevice;
    std::unique_ptr<OutlineRenderer> m_outlineRenderer;
    uint64_t m_gpuResidencyBudgetBytes = 0;
    uint32_t m_gpuResidencyCheckFrames = 0;
    double m_gpuResidencyCheckAccumulatorMs = 0.0;
    bool m_pendingEmptyWorldDrain = false;

    // One registry owns all real World screen outputs. These primary aliases
    // are convenience metadata only; no second target or rendering path exists.
    std::unique_ptr<GameScreenOutputs> m_gameScreenOutputs;
    SceneRenderTarget *m_gameRenderTarget = nullptr;
    rhi::RenderViewId m_gameScreenViewId = rhi::InvalidRenderViewId;
    GameScreenOutputConfig m_defaultGameOutput;
    GameScreenOutputs &GameScreens();
    [[nodiscard]] uint64_t PrimaryScreenWorldId() const;
    void SyncPrimaryScreenRequest();
    void RetireGameCameraGraph(uint64_t cameraId);
    void RetireDetachedGameGraph(std::unique_ptr<SceneRenderGraph> graph);
    void DetachScheduledView(SceneRenderGraph *graph);
    void RetireUnrequestedScreenGraphs(uint64_t worldId);
    void RefreshPrimaryScreenAliases();
    rhi::RenderTextureRegistry m_renderTextures;
    void ResizeRelativeRenderTextures(uint64_t worldId, uint32_t width, uint32_t height);
    std::unordered_map<uint64_t, std::unique_ptr<SceneRenderGraph>> m_gameRenderGraphs;
    struct GameLightingTransition
    {
        uint64_t sourceRevision = 0;
        std::unique_ptr<SceneRenderGraph> graph;
    };
    std::unordered_map<uint64_t, GameLightingTransition> m_gameLightingTransitions;
    uint64_t m_gameStatisticsWorld = 0;
    SceneRenderGraph *m_gameRenderGraph = nullptr; ///< Representative graph for legacy single-view queries.
    struct ScheduledView
    {
        SceneRenderGraph *graph;
        uint64_t viewId;
        uint64_t accessRevision;
        bool scene;
        bool admitted = true;
        bool waitingForResult = false;
        bool operator==(const ScheduledView &other) const
        {
            return graph == other.graph && viewId == other.viewId && accessRevision == other.accessRevision &&
                   scene == other.scene && admitted == other.admitted && waitingForResult == other.waitingForResult;
        }
    };
    std::vector<ScheduledView> m_scheduledViews, m_nextScheduledViews;
    std::vector<std::pair<uint64_t, uint64_t>> m_objectBindingViews;
    uint64_t m_sweptObjectBufferRevision = 0;
    RenderViewSchedule m_viewSchedule;
    bool m_viewScheduleDirty = false;
    uint64_t m_viewScheduleBuildCount = 0;
    uint64_t m_viewRequestSerial = 0;
    uint64_t m_cameraRequestSerial = 1;
    [[nodiscard]] std::vector<SceneRenderGraph *>
    CollectRequestedViews(bool sceneActive, bool gameActive, const std::vector<uint64_t> &skippedAuthorGameCameras);
    void UpdateViewSchedule();
    std::unique_ptr<InxScreenUIRenderer> m_screenUIRenderer;
    std::vector<UIShaderMaterialBinding> m_authoringScreenMaterials;
    bool m_gameCameraEnabled = false;
    bool m_sceneViewVisible = false; ///< Default false; Python editor sets true via SetSceneViewVisible()
    double m_lastGameRenderMs = 0.0; ///< Per-frame game render time (CPU command recording)
    double m_sceneUpdateMs = 0.0;    ///< SceneManager::Update + LateUpdate (ms)
    double m_guiBuildMs = 0.0;       ///< GUI::BuildFrame (all ImGui panels) (ms)
    double m_prepareFrameMs = 0.0;   ///< PrepareFrame (collect/cull) (ms)
    double m_gameOnlyFrameMs = 0.0;  ///< Sum of game-only phases (ms)

    std::vector<RendererFramePerformanceSample> m_framePerformanceHistory;
    using FrameClock = std::chrono::steady_clock;
    FrameClock::time_point m_framePerformanceStart;
    RendererFramePerformanceSample m_framePerformanceSample;
    bool m_framePerformanceWindowActive = false;
    size_t m_framePerformanceSampleLimit = 0;

    static constexpr size_t UI_PERFORMANCE_HISTORY_SIZE = 240;
    struct UIMetricHistory
    {
        std::array<double, UI_PERFORMANCE_HISTORY_SIZE> values{};
        std::array<uint64_t, UI_PERFORMANCE_HISTORY_SIZE> frames{};
    };
    UIMetricHistory m_uiBuildHistory;
    std::unordered_map<std::string, UIMetricHistory> m_uiPanelHistory;
    std::unordered_map<std::string, std::unordered_map<std::string, UIMetricHistory>> m_uiPanelSubHistory;
    size_t m_uiPerformanceWriteIndex = 0;
    size_t m_uiPerformanceSampleCount = 0;
    void RecordUIPerformanceFrame();

    /// Per-frame cached game camera pointer, lazily resolved once per frame
    /// by FindGameCameraCached() and cleared at the start of each DrawFrame.
    const RenderViewData *m_cachedGameCamera = nullptr;
    std::vector<const RenderViewData *> m_cachedGameCameras;
    std::shared_ptr<const RenderWorldFrame> m_cachedGameFrame;
    std::vector<std::shared_ptr<const RenderWorldFrame>> m_cachedGameFrames;
    std::unordered_map<uint64_t, std::shared_ptr<const RenderWorldFrame>> m_gameSources;
    std::unordered_map<uint64_t, std::shared_ptr<const RenderWorldPublication>> m_gamePublications;
    using FullscreenShaderLoads = std::unordered_map<std::string, std::shared_ptr<AssetLoadTicket>>;
    std::unordered_map<uint64_t, std::unordered_map<uint64_t, FullscreenShaderLoads>> m_initialFullscreenShaderLoads;
    std::vector<std::pair<uint32_t, std::shared_ptr<FullscreenPipeline>>> m_startupGraphicsPipelines;
    void SyncRequiredScreenWork();
    std::unordered_map<uint64_t, uint64_t> m_gameGraphWorlds;
    std::unordered_map<uint64_t, std::vector<std::weak_ptr<InxMaterial>>> m_pendingWorldMeshMaterialHints;
    std::vector<std::shared_ptr<SceneRenderGraph>> m_retiringGameGraphs;
    std::shared_ptr<const RenderWorldFrame> m_cameraPreviewFrame;
    std::unordered_map<uint64_t, std::array<uint64_t, 2>> m_cameraRenderRequests;
    bool m_gameCameraCacheValid = false;

    // Scriptable render pipeline (nullptr = default C++ path)
    std::shared_ptr<RenderPipelineCallback> m_renderPipeline;

    // Selection tracking for auto-update of outline transforms
    uint64_t m_selectedObjectId = 0;
    std::vector<uint64_t> m_selectedOutlineObjectIds;

#if INFERNUX_FRAME_PROFILE
    struct FrameDetailTiming
    {
        double frameCacheBeginMs = 0.0;
        double sceneUpdateCallMs = 0.0;
        double lateUpdateCallMs = 0.0;
        double frameCacheEndMs = 0.0;
        double cleanupCollectIdsMs = 0.0;
        double cleanupReleaseMs = 0.0;
        double cleanupActiveIds = 0.0;
        double lightingCollectMs = 0.0;
        double lightingShadowEditorMs = 0.0;
        double lightingShadowGameMs = 0.0;
        double lightingUploadMs = 0.0;
    };
    FrameDetailTiming m_frameDetailTiming{};
#endif

    /// @brief Find effective game camera via Scene::FindGameCamera().
    /// Returns the highest-priority active Camera (by depth), excluding the editor camera.
    class Camera *FindGameCamera();

    /// @brief Find every active game camera in stable Camera.depth order.
    std::vector<class Camera *> FindGameCameras();

    /// @brief Per-frame cached version of FindGameCamera().
    /// First call per frame does the actual discovery; subsequent calls return cached result.
    const RenderViewData *FindGameCameraCached();

    /// @brief Per-frame camera stack and per-camera RenderGraph ownership.
    const std::vector<const RenderViewData *> &FindGameCamerasCached();
    SceneRenderGraph *EnsureGameRenderGraph(const RenderViewData *camera);
    void SubmitGameViewPlan(SceneRenderGraph &active, const RenderViewData &view, const EditorGizmosContext &content,
                            const std::shared_ptr<const RenderViewPlan> &plan);
    [[nodiscard]] bool HasPendingGameLightingTransition(uint64_t cameraId) const;
    void PrepareWorldRenderInputs();
    bool PublishRuntimeRenderFrame(RuntimeWorld &world, bool pausedAuthor = false);
    bool IsStepScreenComplete(RuntimeWorld &world);
    std::unordered_map<uint64_t, std::shared_ptr<const GameScreenSample>> m_stepScreenSamples;
    void RetireRuntimeRenderFrame(uint64_t worldId, bool keepScreenConsumers = false);
    bool ShouldRenderGameCamera(const RenderViewData *camera, bool allowScreen = true) const;

    /// Callback invoked once per frame before GUI::BuildFrame().
    /// Used by Python to tick DeferredTaskRunner so that scene-mutating
    /// operations (deserialize, scene load) complete before any ImGui
    /// panel renders — preventing stale-reference hangs.
    std::function<void()> m_preGuiCallback;
    std::function<uint64_t(bool)> m_editorViewWorldProvider;

    /// Callback invoked before SceneManager::Update with the raw frame delta.
    std::function<void(float)> m_frameBeginCallback;
    bool m_drawingFrame = false;
    // A render input can wait across host services without replaying gameplay.

    /// Callback invoked once per frame after frame submission.
    /// Used by Python to run heavy scene loads between frames, avoiding
    /// Windows "Not Responding" by running between SDL_PumpEvents() calls.
    std::function<void()> m_postDrawCallback;

    // ---- DrawFrame sub-methods (extracted for readability) ----

    /// @brief Check scene & game render graph MSAA requests; apply if changed.
    /// @return true if MSAA change was triggered and DrawFrame should return early.
    bool CheckAndApplyMsaaRequest();

    [[nodiscard]] uint32_t GetSupportedMsaaSampleMask() const;
    [[nodiscard]] bool ApplyMsaaSamples(int samples, const char *source);
    void SetEffectiveGraphMsaaSamples(int samples);
    bool PrepareInitialFullscreenShaders(uint64_t worldId, uint64_t cameraId,
                                         const RenderGraphDescription &description);
    bool CaptureRuntimeViewPlans(RenderWorldPublication &publication, const RenderWorldPublication *previous);
    void RefreshRuntimeViewPlans();
    bool m_runtimeViewPlansDirty = false;
    uint64_t m_renderPolicyRevision = 1;

    int m_sceneRequestedMsaaSamples = 0;
    int m_gameRequestedMsaaSamples = 0;
    bool m_msaaRequestConflict = false;
    uint64_t m_msaaReconfigurationCount = 0;
    uint64_t m_msaaRejectedRequestCount = 0;
    uint64_t m_lastMsaaRejectionSignature = 0;

    /// @brief Build EngineGlobalsUBO and stage it for the current frame.
    void StageEngineGlobalsUBO();

    /// @brief Collect and merge draw calls from all active render graphs,
    /// then pass them to VkCore for unused buffer cleanup.
    void CleanupDrawCallBuffers(const std::vector<SceneRenderGraph *> &retainedScreenViews);

    void RetireReplacedViewTargets();
    std::vector<std::unique_ptr<SceneRenderTarget>> m_replacedViewTargets;
    // The provider owns this lease only while a collision graph consumes the world.
    std::shared_ptr<const void> m_particleCollisionConsumer;
};
} // namespace infernux
