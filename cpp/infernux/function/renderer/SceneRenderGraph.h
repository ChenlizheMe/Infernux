/**
 * @file SceneRenderGraph.h
 * @brief RenderGraph-based scene rendering system
 */

#pragma once

#include "FullscreenRenderer.h"
#include "InxRenderStruct.h"
#include "MaterialPassPipeline.h"
#include "RenderGraphDescription.h"
#include "RenderGraphTemporalHistory.h"
#include "RenderGraphWork.h"
#include "RenderInstanceHistory.h"
#include "RenderViewHistory.h"
#include "RenderViewSchedule.h"
#include "RenderWorld.h"
#include "RendererList.h"
#include "SceneDepthResolver.h"
#include "SceneHiZPyramid.h"
#include "gui/InxScreenUIRenderer.h"
#include "host/RendererBackendHost.h"
#include "lighting/CanonicalLightGpuBuffer.h"
#include "lighting/ForwardPlusLightGrid.h"
#include "lighting/ViewLighting.h"
#include "particle/ParticleGpuViewDiagnostics.h"
#include "raytracing/RayHistoryWorldState.h"
#include "rhi/CameraViewportTarget.h"
#include "rhi/RhiComputeBuffer.h"
#include "rhi/RhiRenderTexture.h"
#include <core/config/EngineConfig.h>
#include <function/renderer/shader/ShaderViewBindings.h>
#include <function/scene/NativeLifetime.h>

#include <algorithm>
#include <array>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace infernux
{
struct GraphPreviousFrameWaits;
namespace raytracing
{
class RayWorldGeometryPublication;
class RayWorldMaterialRequest;
struct RayWorldMaterialPublication;
} // namespace raytracing
namespace rhi
{
class BufferResource;
class TextureGpuView;
class ComputeWorkInstance;
} // namespace rhi
struct RenderViewPlan;
struct GameScreenAdmission;
struct GameScreenStatisticsCapture;
class InxMaterial;
class AssetLoadTicket;
class InxScreenUIRenderer;
class OutlineRenderer;
class SceneRenderTarget;
class Camera;
class Scene;
namespace particle
{
class ParticleGpuDrawRegistry;
class ParticleGpuCuller;
class ParticleGpuSorter;
class ParticleGpuOutputRenderer;
class ParticleGpuSystemManager;
struct GpuParticleOutputProgram;
} // namespace particle

enum class CameraClearFlags;

/**
 * @brief RenderGraph-based scene rendering system
 *
 * Provides a declarative rendering pipeline with automatic resource lifetime,
 * multi-queue scheduling, and cross-pass synchronization through the RHI host.
 */
class SceneRenderGraph : public NativeLifetimeOwner
{
  public:
    struct BackendState;

    SceneRenderGraph();
    ~SceneRenderGraph();

    SceneRenderGraph(const SceneRenderGraph &) = delete;
    SceneRenderGraph &operator=(const SceneRenderGraph &) = delete;

    bool Initialize(rhi::RendererBackendHost *backend, SceneRenderTarget *sceneTarget,
                    rhi::RenderViewKind viewKind = rhi::RenderViewKind::Scene,
                    std::shared_ptr<rhi::RenderTexture> output = {},
                    std::shared_ptr<const rhi::RenderTextureGeneration> generation = {},
                    rhi::RenderViewId viewId = rhi::InvalidRenderViewId);

    void TakeReusableImagesFrom(SceneRenderGraph &previous);

    [[nodiscard]] uint64_t GetResourceAccessRevision() const
    {
        return m_resourceAccessRevision;
    }
    [[nodiscard]] RenderViewAccess GetResourceAccess() const;
    // A hint never owns a pooled effect or makes its first use a prerequisite
    // for displaying this frame. Use the next view's actual pass formats.
    void QueueMeshMaterials(const std::vector<std::shared_ptr<InxMaterial>> &materials)
    {
        m_meshMaterialHints.insert(m_meshMaterialHints.end(), materials.begin(), materials.end());
    }
    [[nodiscard]] bool HasPendingPipelines() const;
    [[nodiscard]] bool HasPendingBufferInputs(bool forStep = false) const;
    [[nodiscard]] bool HasPendingRayInputs() const noexcept
    {
        return m_worldRayPending;
    }

    void Destroy();

    [[nodiscard]] uint64_t GetResidentBytes() const;

    void InvalidateBeforeTargetReplacement();
    void BindScreenOutput(SceneRenderTarget *target, std::shared_ptr<const void> storageOwner,
                          std::shared_ptr<const GameScreenAdmission> admission);
    [[nodiscard]] const RenderViewData &GetCachedCameraView() const noexcept
    {
        return m_cachedCameraView;
    }

    [[nodiscard]] const rhi::RenderViewContext &GetRenderViewContext() const noexcept
    {
        return m_renderView;
    }

    [[nodiscard]] size_t GetTemporalHistoryCount() const noexcept;
    [[nodiscard]] size_t GetValidTemporalHistoryCount() const noexcept;

    [[nodiscard]] uint32_t GetTemporalSampleIndex() const noexcept
    {
        return m_temporalSampleIndex;
    }

    bool ApplyPythonGraph(const RenderGraphDescription &desc);
    void UpdateParameterBlocks(const std::vector<GraphParameterBlockUpdate> &updates);
    void CaptureParameterBlocksForSubmission();
    [[nodiscard]] bool IsPythonGraphCurrent(uint64_t sourceRevision) const;

    void SetScreenUIRenderer(InxScreenUIRenderer *renderer, bool screenOutput = true)
    {
        if (m_screenUIOutput != screenOutput && m_viewportGeneration)
            m_needsRebuild = true;
        m_screenUIRenderer = renderer;
        m_screenUIOutput = screenOutput;
    }

    void SetScreenUISnapshot(InxScreenUIRenderer::Snapshot snapshot, InxScreenUIRenderer::Snapshot world = {})
    {
        m_screenUISnapshot = std::move(snapshot);
        m_worldUISnapshot = std::move(world);
    }

    void SetOutlineRenderer(OutlineRenderer *renderer);

    void SetParticleGpuDrawRegistry(particle::ParticleGpuDrawRegistry *registry)
    {
        if (m_particleDrawRegistry == registry)
            return;
        m_particleDrawRegistry = registry;
        m_particleDrawRegistryRevision = 0;
        m_deferredFallbackInputs = {};
        m_needsRebuild = true;
    }

    [[nodiscard]] uint64_t RequestParticleViewDiagnostics(uint64_t graphInstanceId);
    [[nodiscard]] particle::GpuParticleViewDiagnosticSnapshot QueryParticleViewDiagnostics(uint64_t requestId) const;

    [[nodiscard]] bool HasPythonGraph() const
    {
        return m_hasPythonGraph;
    }

    [[nodiscard]] int GetRequestedMsaaSamples() const
    {
        return m_pythonGraphValid ? m_pythonGraphDesc.msaaSamples : 0;
    }

    [[nodiscard]] uint32_t GetShadowMapResolution() const;

    void SetEffectiveMsaaSamples(int samples)
    {
        m_effectiveMsaaSamples = HasOutputTexture() ? static_cast<int>(m_renderView.samples) : samples;
    }

    void SetOutputTexture(std::shared_ptr<rhi::RenderTexture> output);
    void SetOutputTextureGeneration(std::shared_ptr<rhi::RenderTexture> output,
                                    std::shared_ptr<const rhi::RenderTextureGeneration> generation);
    bool SetCameraViewport(const RenderViewData &view);
    [[nodiscard]] bool HasOutputTexture() const noexcept
    {
        return m_outputTexture != nullptr;
    }
    [[nodiscard]] bool OutputDisplayEncoded() const noexcept
    {
        return m_pythonGraphDesc.outputDisplayEncoded;
    }

    [[nodiscard]] SceneRenderTarget *GetOutputTarget() const noexcept
    {
        return m_outputTarget && m_outputTexture ? m_outputTarget.get() : m_screenTarget;
    }

    void ReplaceSceneTarget(SceneRenderTarget *sceneTarget);

    [[nodiscard]] bool PrepareSubmissionExecution();
    void RecordMeshStatistics(rhi::CommandRecordingHandle command, GameScreenStatisticsCapture &capture);
    [[nodiscard]] bool CompleteSubmissionExecution(rhi::CommandRecordingHandle command);
    void CommitSubmissionExecution();

    [[nodiscard]] bool HasCompiledGraph() const noexcept;
    [[nodiscard]] const rhi::SubmissionPlan *GetCompiledSubmissionPlan() const noexcept;
    [[nodiscard]] GraphPreviousFrameWaits GetPreviousFrameWaits(uint32_t batch) const;
    [[nodiscard]] bool RecordSubmissionBatch(uint32_t batch, rhi::CommandRecordingHandle command);
    void CollectRenderTextureInitializations(rhi::RenderTextureInitializations &images) const;
    [[nodiscard]] bool HasSingleGraphicsBatch() const noexcept;
    [[nodiscard]] bool HasExternalQueueOwnershipReleases(rhi::QueueRole queue) const;
    [[nodiscard]] bool HasAnyExternalQueueOwnershipReleases() const;
    [[nodiscard]] bool RecordExternalQueueOwnershipReleases(rhi::QueueRole queue, rhi::CommandRecordingHandle command);

    void EnsureGraphBuilt();
    [[nodiscard]] bool PrepareUIPipelines(bool authoring);
    void PrepareAuthoringParticlePipelines(particle::ParticleGpuSystemManager &manager,
                                           const std::vector<particle::GpuParticleOutputProgram> &outputs,
                                           uint64_t revision);

    [[nodiscard]] bool IsGraphBuilt() const
    {
        return m_graphBuilt && !m_graphStorageDeferred && !m_graphWorkReadsPending;
    }

    [[nodiscard]] bool IsGraphStorageDeferred() const noexcept
    {
        return m_graphStorageDeferred;
    }
    [[nodiscard]] bool AdmitGraphEvents(const GraphEventInterests &interests);

    [[nodiscard]] bool NeedsRebuild() const
    {
        return m_needsRebuild;
    }

    void MarkDirty()
    {
        m_needsRebuild = true;
    }

    void InvalidateFullscreenShader(const std::string &shaderName)
    {
        m_fullscreenRenderer.InvalidateShader(shaderName);
        if (m_graphShaderIdentifiers.count(shaderName)) {
            m_rejectedGraphSourceRevision.reset();
            m_fullscreenPassPipelines.clear();
            InvalidateTemporalHistory();
            m_needsRebuild = true;
            return;
        }
        for (const auto &pass : m_pythonGraphDesc.passes) {
            for (const auto &command : pass.commands) {
                if (command.type == GraphCommandType::FullscreenQuad && command.shaderName == shaderName) {
                    m_rejectedGraphSourceRevision.reset();
                    m_fullscreenPassPipelines.clear();
                    InvalidateTemporalHistory();
                    m_needsRebuild = true;
                    return;
                }
            }
        }
    }

    void UpdateMainPassClearSettings(CameraClearFlags clearFlags, const glm::vec4 &bgColor, bool dithering,
                                     bool stopNaNs);

    [[nodiscard]] std::string GetDebugString() const;

    [[nodiscard]] size_t GetPassCount() const
    {
        return m_hasPythonGraph ? m_pythonGraphDesc.passes.size() : 0;
    }

    [[nodiscard]] const std::string &GetGraphName() const
    {
        return m_pythonGraphDesc.name;
    }

    [[nodiscard]] uint64_t GetExecutionCount() const
    {
        return m_executionCount;
    }

    [[nodiscard]] bool HasExecutedCurrentGraph() const
    {
        return m_graphBuilt && m_executionCount > 0 && m_lastExecutedBuildRevision == m_graphBuildRevision;
    }

    [[nodiscard]] std::vector<std::string> GetExecutedPassNames() const;

    void SetCachedRendererList(RendererList rendererList)
    {
        m_cachedRenderers = std::move(rendererList);
        m_hasCachedDrawCalls = true;
    }

    [[nodiscard]] std::vector<DrawCall> TakeReusableOwnedDrawCalls() noexcept
    {
        m_hasCachedDrawCalls = false;
        return m_cachedRenderers.TakeOwned();
    }

    struct MaterialBufferRead
    {
        std::string passName;
        std::shared_ptr<rhi::ComputeBuffer> buffer;
        bool operator==(const MaterialBufferRead &other) const
        {
            return passName == other.passName && buffer == other.buffer;
        }
    };

    [[nodiscard]] std::vector<rhi::SubmissionDependency> GetBufferReadDependencies(uint32_t batch) const;
    [[nodiscard]] const rhi::ComputeBufferBindings &GetComputeBufferBindings() const noexcept
    {
        return m_computeBufferReads;
    }
    [[nodiscard]] std::shared_ptr<void> AcquireComputeReadValues() const;
    [[nodiscard]] std::shared_ptr<GraphBufferCapture> CaptureBuffer(const std::string &name);
    [[nodiscard]] bool HasPendingBufferCaptures() const
    {
        return m_graphResults.HasPendingCaptures();
    }
    [[nodiscard]] std::shared_ptr<GraphFramePublication> PreparePublication(const GraphEventInterests &interests);

    [[nodiscard]] bool CanReuseCachedSubmission(uint64_t signature, uint64_t objectBufferRevision) const noexcept
    {
        return m_hasCachedDrawCalls && signature != 0 && HasReadyObjectBindings(objectBufferRevision) &&
               m_cachedSubmissionSignature == signature &&
               m_cachedParticleDrawRegistryRevision == CurrentParticleDrawRegistryRevision();
    }

    [[nodiscard]] bool HasReadyObjectBindings(uint64_t revision) const noexcept
    {
        return revision != 0 && m_cachedObjectBufferRevision == revision;
    }

    void SetCachedSubmissionSignature(uint64_t signature, std::shared_ptr<const void> owner,
                                      uint64_t readyObjectBufferRevision)
    {
        m_cachedSubmissionSignature = signature;
        m_cachedRenderWorldOwner = std::move(owner);
        m_cachedObjectBufferRevision = readyObjectBufferRevision;
        m_cachedParticleDrawRegistryRevision = CurrentParticleDrawRegistryRevision();
    }

    void SetCachedShadowRendererList(RendererList rendererList, uint64_t meshIdentity = 0, uint64_t sourceRevision = 0,
                                     bool preparedByVisible = false)
    {
        m_hasCachedShadowDrawCalls = !rendererList.Empty();
        m_cachedShadowRenderers = std::move(rendererList);
        m_cachedShadowMeshIdentity = meshIdentity;
        m_cachedShadowSourceRevision = sourceRevision;
        m_shadowSourcePreparedByVisible = preparedByVisible;
    }

    void ClearCachedShadowDrawCalls()
    {
        m_cachedShadowRenderers.Clear();
        m_hasCachedShadowDrawCalls = false;
        m_cachedShadowMeshIdentity = 0;
        m_cachedShadowSourceRevision = 0;
        m_shadowSourcePreparedByVisible = false;
        m_preparedShadowAllViews = false;
        m_cachedSubmissionSignature = 0;
        m_cachedObjectBufferRevision = 0;
        m_cachedParticleDrawRegistryRevision = 0;
        m_cachedRenderWorldOwner.reset();
        m_cachedMaterialResourceScan = {};
    }

    [[nodiscard]] const std::vector<DrawCall> &GetCachedDrawCalls() const
    {
        return m_cachedRenderers.DrawCalls();
    }

    [[nodiscard]] const RendererList &GetCachedRendererList() const
    {
        return m_cachedRenderers;
    }

    [[nodiscard]] bool HasCachedDrawCalls() const
    {
        return m_hasCachedDrawCalls;
    }

    [[nodiscard]] const std::vector<DrawCall> &GetCachedShadowDrawCalls() const
    {
        return m_cachedShadowRenderers.DrawCalls();
    }

    [[nodiscard]] const RendererList &GetCachedShadowRendererList() const
    {
        return m_cachedShadowRenderers;
    }

    [[nodiscard]] bool HasCachedShadowDrawCalls() const
    {
        return m_hasCachedShadowDrawCalls;
    }

    [[nodiscard]] uint64_t GetCachedShadowMeshIdentity() const noexcept
    {
        return m_cachedShadowMeshIdentity;
    }
    void KeepGeometryResident() const;

    [[nodiscard]] bool HasShadowCasterPass() const
    {
        return m_viewShadowAtlas != nullptr;
    }

    [[nodiscard]] const std::shared_ptr<const RenderViewPlan> &GetAppliedPlan() const noexcept
    {
        return m_appliedPlan;
    }
    void SetAppliedPlan(std::shared_ptr<const RenderViewPlan> plan)
    {
        m_appliedPlan = std::move(plan);
    }
    void SetCachedCameraView(const RenderViewData &view);
    void SetBillboardViewMatrix(const glm::mat4 &view)
    {
        m_billboardView = view;
        m_hasBillboardView = true;
    }
    void SetCameraInvertCulling(bool invert);

    [[nodiscard]] static glm::vec2 ComputeTemporalJitterNdc(uint32_t sampleIndex, uint32_t width, uint32_t height);
    [[nodiscard]] static glm::mat4 ApplyTemporalJitter(const glm::mat4 &projection, const glm::vec2 &jitterNdc);
    [[nodiscard]] static glm::mat4 ProjectionForPass(const glm::mat4 &projection, const glm::vec2 &jitterNdc,
                                                     bool editorOverlay);

    [[nodiscard]] static bool ShadowCasterRequiresContinuousUpdate(const DrawCall &drawCall) noexcept
    {
        return !drawCall.isStatic || drawCall.skinBoneMatrices != nullptr;
    }

    bool StageCameraMatrices(const glm::mat4 &view, const glm::mat4 &proj, const glm::mat4 *previousViewProj = nullptr);

    [[nodiscard]] bool HasCachedCameraVP() const
    {
        return m_hasCachedCameraVP;
    }

    void ClearCachedViewSubmission()
    {
        m_deferredFallbackInputs = {};
        m_cachedRenderers.Clear();
        m_hasCachedDrawCalls = false;
        m_cachedShadowRenderers.Clear();
        m_hasCachedShadowDrawCalls = false;
        m_cachedShadowMeshIdentity = 0;
        m_cachedShadowSourceRevision = 0;
        m_shadowSourcePreparedByVisible = false;
        m_preparedShadowAllViews = false;
        m_cachedSubmissionSignature = 0;
        m_cachedObjectBufferRevision = 0;
        m_cachedParticleDrawRegistryRevision = 0;
        m_cachedRenderWorldOwner.reset();
        ReleaseMeshVisibilitySource();
        m_cachedView = glm::mat4(1.0f);
        m_cachedProj = glm::mat4(1.0f);
        m_cachedUnjitteredProj = glm::mat4(1.0f);
        m_hasCachedCameraVP = false;
        m_cachedCameraView = {};
        m_appliedPlan.reset();
        m_requestedDraw = 0;
        InvalidateTemporalHistory();
    }

    void RequestView(uint64_t draw, uint64_t objectBindingIdentity, bool reusesObjectBindings) noexcept
    {
        m_requestedDraw = draw;
        m_objectBindingIdentity = objectBindingIdentity;
        m_reusesObjectBindings = reusesObjectBindings;
    }
    [[nodiscard]] bool IsViewRequested(uint64_t draw) const noexcept
    {
        return m_requestedDraw == draw;
    }
    [[nodiscard]] uint64_t GetObjectBindingIdentity() const noexcept
    {
        return m_objectBindingIdentity;
    }
    [[nodiscard]] uint64_t GetGeometryResidencyIdentity() const noexcept;
    [[nodiscard]] bool ReusesObjectBindings() const noexcept
    {
        return m_reusesObjectBindings;
    }

    void InvalidateParticleViews();
    void SetSurfaceRecords(std::shared_ptr<const RenderSurfaceRecords> records);
    [[nodiscard]] bool RequiresWorldRayGeometry() const noexcept
    {
        return m_worldRayRequested;
    }
    void SetWorldRayGeometry(const std::shared_ptr<const RenderWorldFrame> &world);
    void RetainPreparedRayGeometry(const SceneRenderGraph &previous);
    bool PrepareFullscreenShaders(const RenderGraphDescription &description);
    [[nodiscard]] const auto &GetWorldRayMaterialPublication() const noexcept
    {
        return m_worldRayMaterial;
    }
    [[nodiscard]] const std::string *GetWorldRayMaterialError() const noexcept
    {
        return m_worldRayMaterialRequest && !m_worldRayMaterialError.empty() ? &m_worldRayMaterialError : nullptr;
    }

    [[nodiscard]] bool HasRejectedWorldRayMaterials() const noexcept
    {
        return GetWorldRayMaterialError() != nullptr;
    }

    [[nodiscard]] bool HasRejectedOutput() const noexcept
    {
        return m_rejectedGraphSourceRevision || m_rejectedWorldUIDepth || HasRejectedWorldRayMaterials();
    }

    void ClearCachedFrameState();
    void InvalidateForSceneBoundary();

    [[nodiscard]] const glm::mat4 &GetCachedView() const
    {
        return m_cachedView;
    }

    void SetDrawViewMatrix(const glm::mat4 &view)
    {
        m_drawView = view;
    }

    [[nodiscard]] const glm::mat4 &GetCachedProj() const
    {
        return m_cachedProj;
    }

    [[nodiscard]] const glm::mat4 &GetEditorOverlayProjection() const
    {
        return m_cachedUnjitteredProj;
    }

    [[nodiscard]] glm::mat4 GetPreviousViewProj() const
    {
        return m_cameraHistoryValid ? m_previousViewProj : m_cachedProj * m_cachedView;
    }

    void CommitCameraHistory()
    {
        if (!m_hasCachedCameraVP)
            return;
        m_previousViewProj = m_cachedProj * m_cachedView;
        m_previousJitterNdc = m_temporalJitterNdc;
        m_previousShaderTime = m_stagedShaderTime;
        m_cameraHistoryValid = true;
        if (m_pythonGraphValid && m_pythonGraphDesc.temporalJitter)
            m_temporalSampleIndex = (m_temporalSampleIndex + 1u) % kTemporalJitterSampleCount;
    }

    void InvalidateTemporalHistory(bool preserveWorldProbes = false);

    [[nodiscard]] rhi::BindGroupHandle GetPerViewBindGroup() const;
    [[nodiscard]] ShaderViewBindings GetPerViewBindings() const;
    [[nodiscard]] rhi::BufferHandle GetViewGlobalsBuffer() const;
    [[nodiscard]] rhi::BindGroupHandle GetEditorOverlayBindGroup() const;

    void StageCameraLighting(const std::shared_ptr<const RenderLightingSource> &source, const RenderViewData &view);
    [[nodiscard]] bool HasCameraShadows() const noexcept
    {
        return !m_viewLighting.Lights().GetShadowFrame().views.empty();
    }
    [[nodiscard]] uint32_t GetCameraLightCount() const noexcept
    {
        return m_viewLighting.Lights().GetTotalLightCount();
    }
    [[nodiscard]] uint32_t GetCameraShadowViewCount() const noexcept
    {
        return static_cast<uint32_t>(m_viewLighting.Lights().GetShadowFrame().views.size());
    }
    [[nodiscard]] uint32_t GetCameraShadowAssignmentCount() const noexcept
    {
        return static_cast<uint32_t>(m_viewLighting.Lights().GetShadowFrame().assignments.size());
    }
    [[nodiscard]] uint64_t GetShadowResourceIdentity() const noexcept
    {
        return m_shadowCameraResourceId;
    }

  private:
    friend class InxRenderer;
    friend struct SceneRenderGraphBackendAccess;

    [[nodiscard]] bool HasPendingResultInputs(bool forStep = false) const;
    void RejectWorldUIDepth(const GraphPassDesc &pass, const DrawCall *draw = nullptr);
    [[nodiscard]] bool WorldUIDepthStillRejected() const;

    struct PendingParticleViewDiagnostic
    {
        uint64_t requestId = 0;
        uint64_t graphInstanceId = 0;
    };

    struct ParticleViewDiagnosticState
    {
        mutable std::mutex mutex;
        std::unordered_map<uint64_t, particle::GpuParticleViewDiagnosticSnapshot> snapshots;
    };

    struct GraphAssetTexture
    {
        const GraphTextureDesc *descriptor;
        std::shared_ptr<const rhi::TextureGpuView> publication;
        uint64_t contentGeneration;
    };
    void BuildRenderGraph(bool buffersPrepared, const std::vector<GraphAssetTexture> &assetTextures);
    void CacheLiveAuthorPasses();
    [[nodiscard]] bool EnsureViewGpuResources();
    void ReleaseViewGpuResources() noexcept;
    [[nodiscard]] bool UploadCameraLighting();
    void RefreshMaterialTextureReads();
    void RefreshDeferredFallbackPasses();

    void RetireImportedTextureAssets();
    void SetRayLitProgram(std::shared_ptr<const ShaderTargetCode> program);
    void RetireWorkInstances();
    bool ProveGraphBufferContents();
    bool PrepareGraphBuffers();
    [[nodiscard]] GraphWorkViewBuffers CaptureGraphWorkViewBuffers(const GraphWorkReadLayout &layout) const;
    bool BindGraphWorkReads(RenderGraphWorkStorage &storage, const GraphWorkReadLayout &layout,
                            const GraphWorkViewBuffers &buffers);
    bool PrepareLiveGraphWorkReads();
    void RetireWorkReadSnapshots(bool resetLayout = true);
    [[nodiscard]] bool CanRetainEventBuffers(const GraphEventInterests &interests) const;
    void PublishGraphBuffers();
    [[nodiscard]] rhi::ComputeBufferBindings CaptureComputeBufferReads() const;
    bool RefreshComputeBufferBindings(bool &prepared);
    void RetireComputeBufferBindings();
    static rhi::QueueRole GraphBufferWriter(const rhi::ComputeBufferAllocation &allocation);
    static void ValidateFullscreenHistories(const FullscreenProgram &program, const FullscreenParameters &parameters,
                                            const GraphCommandDesc &command, const GraphPassDesc &pass,
                                            const RenderGraphDescription &graph);
    bool ValidateOutputTextureAliases(const RenderGraphDescription &description) const;
    std::optional<GraphPassDesc> ResolveCameraClearOverride() const;
    std::shared_ptr<rhi::ComputeBuffer> ResolveGraphBufferOwner(const GraphBufferDesc &buffer) const;

    [[nodiscard]] MaterialPassPipelineDescriptor GetEditorOverlayMaterialPass() const;

    void ImportSceneTargetResources();
    void ImportViewportDestination();
    void BindTemporalHistoryResources();
    void CommitTemporalHistory();
    void UpdateTemporalProjection();

    void RefreshPerViewShadowDescriptor();
    rhi::BindGroupHandle GetSunMaskViewGroup(rhi::TextureViewHandle mask, bool particles);
    void InvalidatePerViewShadowBindings() noexcept;
    [[nodiscard]] bool UsesForwardPlus() const;
    void RefreshForwardPlusParticleRequirement();
    [[nodiscard]] bool PrepareForwardPlusProgram();
    [[nodiscard]] bool PrepareForwardPlusFrame();
    void RetireForwardPlusResources();
    [[nodiscard]] uint64_t ComputeShadowContentSignature(bool &hasDynamicCaster) const;
    void RefreshShadowAtlasUpdateState();
    void RecordShadowAtlasUpdate();
    void RecordParticleViewDiagnostics(rhi::CommandRecordingHandle command);
    [[nodiscard]] uint64_t CurrentParticleDrawRegistryRevision() const noexcept;

    std::unique_ptr<BackendState> m_backend;
    rhi::RendererBackendHost *m_backendHost = nullptr;
    SceneRenderTarget *m_sceneTarget = nullptr;
    SceneRenderTarget *m_screenTarget = nullptr;
    std::shared_ptr<const void> m_screenStorageOwner;
    std::shared_ptr<const GameScreenAdmission> m_screenAdmission;
    std::shared_ptr<rhi::RenderTexture> m_outputTexture;
    std::shared_ptr<const rhi::RenderTextureGeneration> m_outputGeneration;
    std::unique_ptr<SceneRenderTarget> m_outputTarget;
    rhi::CameraViewportTarget m_viewport;
    std::shared_ptr<const rhi::RenderTextureGeneration> m_viewportGeneration;
    std::unique_ptr<SceneRenderTarget> m_viewportWorkTarget;
    bool m_viewportColorPublished = false;
    rhi::RenderViewContext m_renderView;
    InxScreenUIRenderer *m_screenUIRenderer = nullptr;
    InxScreenUIRenderer::Snapshot m_screenUISnapshot;
    InxScreenUIRenderer::Snapshot m_worldUISnapshot;
    bool m_screenUIOutput = true;
    OutlineRenderer *m_outlineRenderer = nullptr;
    bool m_outlinePassesEnabled = false;
    bool m_outlinePipelineFailureReported = false;

    bool m_needsRebuild = true;
    uint64_t m_worldUIDepthRunSignature = 0;
    struct RejectedWorldUIDepth
    {
        uint32_t layerMask;
        bool preservesDepth;
        std::optional<size_t> drawIndex;
        std::weak_ptr<InxMaterial> material;
        uint64_t materialRevision = 0;
        uint64_t pipelineGeneration = 0;
    };
    std::optional<RejectedWorldUIDepth> m_rejectedWorldUIDepth;
    bool m_needsCompile = true;
    bool m_graphWorkReadsPending = false;
    bool m_graphBuilt = false;
    bool m_graphStorageDeferred = false;
    bool m_graphBuffersPublished = false;
    bool m_viewGpuResourcesReady = false;
    int m_effectiveMsaaSamples = 0;
    bool m_hasPythonGraph = false;
    bool m_pythonGraphValid = false;
    uint64_t m_pythonGraphSourceRevision = 0;
    std::optional<uint64_t> m_rejectedGraphSourceRevision;
    rhi::GraphicsRenderingSignature m_pythonCallbackTarget;
    bool m_cameraInvertCulling = false;
    bool m_pythonCallbackInvertCulling = false;
    uint64_t m_graphBuildRevision = 0;
    uint64_t m_lastExecutedBuildRevision = 0;
    uint64_t m_executionCount = 0;

    RenderGraphDescription m_pythonGraphDesc;
    std::unordered_set<std::string> m_graphShaderIdentifiers;
    RenderGraphWorkStorage m_graphWork;
    GraphWorkSchedule m_liveGraphWork;
    GraphBufferContents m_graphBufferContents;
    std::unordered_set<std::string> m_graphBufferWrites;
    RenderGraphResults m_graphResults;
    struct AuthorPass
    {
        size_t index;
        std::optional<size_t> dispatch;
    };
    std::unordered_map<uint32_t, AuthorPass> m_authorPassIndices;
    std::vector<uint32_t> m_executedEventPasses;
    std::vector<const GraphBufferDesc *> m_liveBufferInputs;
    uint64_t m_historyEpoch = 0;
    bool m_historyResetPending = false;
    uint64_t m_requestedDraw = 0;
    uint64_t m_objectBindingIdentity = 0;
    bool m_reusesObjectBindings = false;
    CameraClearFlags m_bufferProofClearFlags = {};
    uint64_t m_resourceAccessRevision = 1;

    struct RuntimeParameterBlock
    {
        uint64_t revision = 0;
        std::vector<std::string> names;
        std::shared_ptr<const std::vector<ShaderParameterValue>> values;
    };

    std::unordered_map<std::string, RuntimeParameterBlock> m_parameterBlocks;
    std::unordered_map<std::string, RuntimeParameterBlock> m_submittedParameterBlocks;
    uint64_t m_parameterBlockGeneration = 0;
    uint64_t m_submittedParameterBlockGeneration = 0;

    std::unordered_map<std::string, MaterialPassPipelineDescriptor> m_pythonMaterialPasses;
    std::array<uint64_t, 8> m_deferredFallbackInputs{};
    std::vector<size_t> m_emptyDeferredFallbackPasses;
    std::vector<size_t> m_depthPrepassDeferredFallbackPasses;

    particle::ParticleGpuDrawRegistry *m_particleDrawRegistry = nullptr;
    uint64_t m_particleDrawRegistryRevision = 0;
    std::unordered_map<uint64_t, std::shared_ptr<particle::ParticleGpuCuller>> m_particleCullers;
    std::unordered_map<uint64_t, std::shared_ptr<particle::ParticleGpuSorter>> m_particleSorters;
    struct ParticleViewBinding
    {
        std::shared_ptr<particle::ParticleGpuOutputRenderer> renderer;
        rhi::BufferHandle indices;
    };
    std::unordered_map<uint64_t, ParticleViewBinding> m_particleViewBindings;
    void ReleaseParticleView(const std::shared_ptr<particle::ParticleGpuOutputRenderer> &renderer) noexcept;
    void ReleaseParticleViewBindings() noexcept;
    std::shared_ptr<ParticleViewDiagnosticState> m_particleViewDiagnosticState;
    std::vector<PendingParticleViewDiagnostic> m_pendingParticleViewDiagnostics;
    uint64_t m_nextParticleViewDiagnosticRequestId = 1;

    raytracing::RayHistoryWorldState m_rayHistoryWorld;
    struct ImportedTextureBinding
    {
        rhi::TextureHandle texture;
        rhi::SamplerHandle sampler;
        rhi::PixelFormat format;
        uint64_t revision;
        uint64_t contentGeneration = 0;
        const rhi::TextureResource *persistentAttachment = nullptr;
        rhi::TextureViewHandle view;
        rhi::TextureViewDesc viewDescription;
        std::shared_ptr<const void> owner;
        bool operator!=(const ImportedTextureBinding &other) const noexcept
        {
            return texture != other.texture || view != other.view || sampler != other.sampler ||
                   format != other.format || revision != other.revision || contentGeneration != other.contentGeneration;
        }
    };
    std::unordered_map<std::string, ImportedTextureBinding> m_importedTextureBindings;
    std::vector<std::shared_ptr<const rhi::TextureGpuView>> m_graphTexturePublications;
    std::vector<MaterialTextureRead> m_materialTextureReads;
    std::vector<MaterialBufferRead> m_materialBufferReads;
    struct CachedMaterialResourceScan
    {
        uint64_t worldId = 0;
        uint64_t structuralRevision = 0;
        uint64_t meshMaterialRevision = 0;
        uint64_t objectBindingIdentity = 0;
        uint64_t shadowMeshIdentity = 0;
        uint32_t cameraMask = 0;
        const InxMaterial *skyboxMaterial = nullptr;
        bool valid = false;
        bool hasParameterBuffers = false;
        bool hasShadowMaterialResources = false;
        std::vector<std::shared_ptr<InxMaterial>> uniqueMaterials;
        std::vector<uint64_t> uniqueMaterialVersions;
        std::vector<size_t> viewResourceDrawIndices;
    } m_cachedMaterialResourceScan;
    rhi::ComputeBufferBindings m_computeBufferReads;
    std::unordered_map<std::string, std::vector<std::shared_ptr<const rhi::RenderTextureGeneration>>>
        m_drawTextureInputs;

    bool m_hasCameraClearOverride = false;
    CameraClearFlags m_cameraClearFlags = {};
    glm::vec4 m_cameraBgColor{0.1f, 0.1f, 0.1f, 1.0f};
    bool m_cameraDithering = false;
    bool m_cameraStopNaNs = false;

    bool m_prevClearStateValid = false;
    CameraClearFlags m_prevCameraClearFlags = {};

    std::string m_mainClearPassName;

    uint32_t m_width = 0;
    uint32_t m_height = 0;

    RendererList m_cachedRenderers;
    bool m_hasCachedDrawCalls = false;
    RendererList m_cachedShadowRenderers;
    bool m_hasCachedShadowDrawCalls = false;
    uint64_t m_cachedShadowMeshIdentity = 0;
    uint64_t m_cachedShadowSourceRevision = 0;
    bool m_shadowSourcePreparedByVisible = false;
    struct PreparedShadowView
    {
        glm::mat4 viewProjection;
        uint32_t cullingMask;
        bool directional;
    };
    std::vector<PreparedShadowView> m_preparedShadowViews;
    uint64_t m_preparedShadowMeshIdentity = 0;
    uint64_t m_preparedShadowSourceRevision = 0;
    uint64_t m_preparedShadowBufferRevision = 0;
    bool m_preparedShadowAllViews = false;
    uint64_t m_cachedSubmissionSignature = 0;
    uint64_t m_cachedObjectBufferRevision = 0;
    uint64_t m_cachedParticleDrawRegistryRevision = 0;
    std::shared_ptr<const void> m_cachedRenderWorldOwner;
    std::shared_ptr<const RenderSurfaceRecords> m_worldSurfaceRecords;
    std::shared_ptr<const rhi::BufferResource> m_worldSurfaceBuffer;
    std::shared_ptr<const raytracing::RayWorldGeometryPublication> m_worldRayPublication;
    std::array<std::shared_ptr<const rhi::BufferResource>, 2> m_worldRayBuffers;
    std::shared_ptr<const ShaderTargetCode> m_worldRayLitProgram;
    std::shared_ptr<const raytracing::RayWorldMaterialRequest> m_worldRayMaterialRequest;
    std::shared_ptr<const raytracing::RayWorldMaterialPublication> m_worldRayMaterial;
    std::string m_worldRayMaterialError;
    bool m_worldRayRequested = false;
    bool m_worldRayPending = false;
    const GraphTextureDesc *m_viewShadowAtlas = nullptr;
    uint64_t m_committedShadowContentSignature = 0;
    uint64_t m_pendingShadowContentSignature = 0;
    bool m_shadowAtlasValid = false;
    bool m_shadowAtlasUpdateRequired = true;
    bool m_shadowAtlasWriteRecorded = false;

    glm::mat4 m_cachedView{1.0f};
    glm::mat4 m_cachedProj{1.0f};
    glm::mat4 m_cachedUnjitteredProj{1.0f};
    std::array<float, 24> m_particleFrustumPlanes{};
    bool m_hasCachedCameraVP = false;
    bool m_cameraMatricesStaged = false;
    glm::mat4 m_drawView{1.0f};
    glm::mat4 m_billboardView{1.0f};
    bool m_hasBillboardView = false;
    glm::mat4 m_previousViewProj{1.0f};
    float m_previousShaderTime = 0.0f;
    float m_stagedShaderTime = 0.0f;
    RenderInstanceHistory m_motionHistory;
    bool m_cameraHistoryValid = false;
    RenderViewData m_cachedCameraView;
    std::shared_ptr<const RenderViewPlan> m_appliedPlan;
    std::unordered_map<std::string, std::shared_ptr<AssetLoadTicket>> m_fullscreenShaderLoads;
    [[nodiscard]] bool PrepareMeshVisibility();
    void ReleaseMeshVisibilitySource() noexcept;
    void DeclareMeshVisibility();
    uint32_t m_temporalSampleIndex = 0;
    glm::vec2 m_temporalJitterNdc{0.0f};
    glm::vec2 m_previousJitterNdc{0.0f};

    rhi::BindingLayoutHandle m_perViewLayout;
    lighting::CanonicalLightGpuBuffer m_cameraCanonicalLights;
    lighting::ViewLighting m_viewLighting;
    std::optional<RenderEnvironmentImage> m_environmentPanoramaImage;
    std::shared_ptr<const rhi::TextureGpuView> m_environmentPanoramaView;
    bool m_environmentPanoramaPending = false;
    rhi::TextureViewHandle m_defaultEnvironmentView;
    uint64_t m_shadowCameraResourceId = 0;

    FullscreenRenderer m_fullscreenRenderer;
    void PrepareFullscreenPasses();
    rhi::RenderViewContext m_fullscreenPipelineView;
    std::vector<std::shared_ptr<FullscreenPipeline>> m_fullscreenPassPipelines;
    std::vector<std::shared_ptr<FullscreenPipeline>> m_pendingFullscreenPipelines;
    struct ParticlePipelinePass
    {
        MaterialPassPipelineDescriptor descriptor;
        std::vector<std::pair<uint32_t, std::shared_ptr<particle::ParticleGpuOutputRenderer>>> outputs;
        bool sceneDepthIsDepth;
        bool shadow;
    };
    [[nodiscard]] bool PrepareMeshPipelines();
    std::array<uint64_t, 7> m_preparedMeshPipelineInputs{};
    std::vector<std::weak_ptr<InxMaterial>> m_meshMaterialHints;
    bool m_meshPipelinesPending = false;
    bool m_builtinComputePipelinesPending = false;
    [[nodiscard]] bool PrepareParticlePipelines();
    std::unordered_map<uint32_t, ParticlePipelinePass> m_particlePipelinePasses;
    struct WorldUIPipelinePass
    {
        rhi::GraphicsRenderingSignature target;
        uint32_t layerMask;
        uint32_t firstOrdinal;
        uint32_t endOrdinal;
    };
    struct WorldUIDepthPipelinePass
    {
        MaterialPassPipelineDescriptor target;
        GraphCommandDesc draw;
        uint64_t excludedObjectId;
    };
    std::unordered_map<uint32_t, WorldUIPipelinePass> m_worldUIPipelinePasses;
    std::unordered_map<uint32_t, WorldUIDepthPipelinePass> m_worldUIDepthPipelinePasses;
    bool m_particlePipelinesPending = false;
    uint64_t m_preparedAuthoringParticleRevision = 0;
    uint64_t m_preparedAuthoringGraphRevision = 0;
    bool m_sceneDepthResolveSupported = false;
    bool m_sceneDepthResolveRequired = false;
    SceneDepthResolver m_sceneDepthResolver;
    bool m_sceneHiZRequired = false;
    SceneHiZPyramid m_sceneHiZPyramid;
    lighting::ForwardPlusLightGrid m_forwardPlusGeometryGrid;
    lighting::ForwardPlusLightGrid m_forwardPlusParticleGrid;
    bool m_forwardPlusParticlesRequired = false;
    bool m_backbufferDirtySinceResolve = true;
};

} // namespace infernux
