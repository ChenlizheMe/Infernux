#pragma once

#include "CommandBuffer.h"
#include "InxRenderStruct.h"
#include "ProfileConfig.h"
#include "RenderGraphDescription.h"
#include "RenderWorld.h"
#include "RendererList.h"
#include "gui/CompletedUISnapshot.h"
#include "rhi/RhiBackendHost.h"
#include <function/scene/Camera.h>
#include <function/scene/PrimitiveMeshes.h>
#include <function/scene/RuntimeWorld.h>
#include <function/scene/SceneRenderer.h>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace infernux
{

// Forward declarations
class InxScreenUIRenderer;
class SceneRenderGraph;
class EditorGizmos;
class EditorTools;
class GizmosDrawCallBuffer;
class InxMaterial;
class GameObject;
// First list reads world poses, second list reads local poses, as UITransformDependencies does.
using PresentationPoseObjects = std::pair<std::vector<GameObject *>, std::vector<GameObject *>>;

// ============================================================================
// CullingResults
// ============================================================================

/**
 * @brief Result of scene culling — visible draw calls ready for filtering.
 *
 * Returned by ScriptableRenderContext::Cull(). Contains all visible
 * draw calls that can then be filtered/sorted by DrawRenderers().
 */
struct CullingResults
{
    RendererList visibleRenderers;
    RendererList shadowCasters;
    uint64_t visibleListRevision = 0;
    uint64_t shadowListRevision = 0;
    std::shared_ptr<const void> renderWorldOwner;
    uint32_t lightCount = 0; ///< Number of visible lights (populated by Cull)

    [[nodiscard]] size_t visibleObjectCount() const
    {
        return visibleRenderers.Size();
    }
    [[nodiscard]] size_t visibleLightCount() const
    {
        return lightCount;
    }
};

/// CPU-authored work for one completed World view. GPU recording, private
/// Work state, temporal history and shader time stay on actual Host executions.
enum class RenderViewPlanState : uint8_t
{
    Pending,
    Skipped,
    Submitted,
};

struct RenderViewPlan
{
    // Keep the captured camera and its World alive independently of capture
    // order. Hosts can schedule several views before recording any of them.
    std::shared_ptr<const RenderWorldFrame> world;
    std::shared_ptr<const RenderViewData> view;
    std::shared_ptr<const RenderGraphDescription> graph;
    std::vector<GraphParameterBlockUpdate> parameters;
    CullingResults culling;
    std::vector<DrawCall> draws;
    std::vector<RenderCommand> commands;
    RenderViewPlanState state = RenderViewPlanState::Pending;
    CompletedUIFrame ui;
    CompletedUIFrame worldUI;
    // The native on-demand camera can cull its retained World when admitted.
    std::optional<bool> deferredShadowCasters;
    // A standalone graph with no Screen UI carries no snapshot to retain on refresh.
    bool screenUIOmitted = false;

    [[nodiscard]] bool HasCompletedScreenUI() const noexcept
    {
        return ui || screenUIOmitted;
    }
};

// ============================================================================
// Editor Gizmos Context (internal — not exposed to Python)
// ============================================================================

/**
 * @brief Internal context for auto-appending editor gizmos after Submit().
 *
 * The SRC auto-appends gizmo draw calls so Python RenderPipeline
 * doesn't need to worry about editor-only rendering.
 */
struct EditorGizmosContext
{
    EditorGizmos *gizmos = nullptr;
    EditorTools *editorTools = nullptr;
    GizmosDrawCallBuffer *componentGizmos = nullptr; ///< Component gizmos supplied by the scripting layer
    std::shared_ptr<InxMaterial> gizmoMaterial;
    std::shared_ptr<InxMaterial> gridMaterial;
    std::shared_ptr<InxMaterial> editorToolsMaterial;
    std::shared_ptr<InxMaterial> componentGizmosMaterial;    ///< Material for component gizmos (queue 30000)
    std::shared_ptr<InxMaterial> componentGizmoIconMaterial; ///< Fallback material for icon billboards
    std::shared_ptr<InxMaterial> cameraGizmoIconMaterial;    ///< Textured camera icon material
    std::shared_ptr<InxMaterial> lightGizmoIconMaterial;     ///< Textured light icon material
    std::shared_ptr<InxMaterial> particleGizmoIconMaterial;  ///< Textured particle-system icon material
    uint64_t selectedObjectId = 0;
    Scene *activeScene = nullptr;
    float iconDpiScale = 1.0f;
};

/// Services used only while authoring a completed view. No backend types cross this boundary.
struct RenderViewCaptureServices
{
    SceneRenderer *culler = nullptr;
    std::function<void(const std::shared_ptr<InxMaterial> &)> prepareMaterial;
    std::function<std::shared_ptr<const FullscreenProgram>(const std::string &)> acquireProgram;
    std::function<bool(const RenderGraphDescription &)> prepareFullscreenShaders;
    std::function<std::shared_ptr<const RenderViewPlan>(uint64_t cameraId)> retainedPlan;
    bool includeShadowCasters = true;
};

// ============================================================================
// ScriptableRenderContext
// ============================================================================

/**
 * @brief Unity SRP-style render context.
 *
 * Provides the interface Python RenderPipeline uses to define rendering:
 *   1. SetupCameraProperties() — bind camera VP matrices
 *   2. Cull() — get visible objects
 *   3. ApplyGraph() — apply a Python-defined RenderGraph topology
 *   4. SubmitCulling() — upload all draw calls and execute graph passes
 *
 * Python calls happen once per frame; all heavy work (sorting, GPU uploads)
 * is in C++.
 */
class ScriptableRenderContext
{
  public:
#if INFERNUX_FRAME_PROFILE
    struct ProfileSnapshot
    {
        double cullMs = 0.0;
        double cullEditorMs = 0.0;
        double cullGameMs = 0.0;
        double applyGraphMs = 0.0;
        double submitMs = 0.0;
        double submitBaseMs = 0.0;
        double submitEditorAppendMs = 0.0;
        double ensureBuffersMs = 0.0;
        double cacheGraphMs = 0.0;
        double cullCalls = 0.0;
        double cullEditorCalls = 0.0;
        double cullGameCalls = 0.0;
        double submitCalls = 0.0;
        double baseDrawCalls = 0.0;
        double finalDrawCalls = 0.0;
        double borrowedRendererListSubmits = 0.0;
        double ownedRendererListSubmits = 0.0;
        double materializedDrawCalls = 0.0;
        double cachedSubmissionReuses = 0.0;
        double submissionRejectEditorAppenders = 0.0;
        double submissionRejectOwnedVisibleList = 0.0;
        double submissionRejectOwnedShadowList = 0.0;
        double submissionRejectMissingGraph = 0.0;
        double submissionRejectSignature = 0.0;
    };

    [[nodiscard]] static ProfileSnapshot GetProfileSnapshot();
    static void ResetProfileSnapshot();
#endif

    /// Capture the same pipeline callback on any RHI backend.
    ScriptableRenderContext(std::shared_ptr<const RenderWorldFrame> world, const RenderViewData &view,
                            RenderViewCaptureServices services, bool completedWorld = false);

    /// UI capture on the actual immutable World, with no view/camera/projection.
    explicit ScriptableRenderContext(std::shared_ptr<const RenderWorldFrame> world);
    [[nodiscard]] bool IsWorldUICapture() const noexcept
    {
        return !m_cachedCameraView;
    }
    [[nodiscard]] const RenderWorldFrame &UIWorld() const noexcept
    {
        return *m_renderWorldOwner;
    }
    void SetWorldUISnapshot(CompletedUIFrame snapshot);

    ScriptableRenderContext(rhi::RendererBackendHost *vkCore, SceneRenderGraph *graph, uint64_t draw,
                            const EditorGizmosContext &gizmoCtx, std::shared_ptr<const RenderWorldFrame> world,
                            const RenderViewData &view, bool completedWorld = false);
    ScriptableRenderContext(rhi::RendererBackendHost *vkCore, SceneRenderGraph *graph, uint64_t draw,
                            const EditorGizmosContext &gizmoCtx, const RenderViewPlan &plan);

    [[nodiscard]] const RenderViewData &GetView() const noexcept
    {
        return *m_cachedCameraView;
    }
    [[nodiscard]] const std::shared_ptr<const RenderViewData> &GetViewPublication() const noexcept
    {
        return m_cachedCameraView;
    }
    CullingResults &Cull();
    [[nodiscard]] const std::string &GetGraphRejection() const noexcept
    {
        return m_graphRejection;
    }
    /// Select a legal omission before any view/UI work is captured.
    void SkipView()
    {
        if (m_recordedPlan)
            m_recordedPlan->state = RenderViewPlanState::Skipped;
    }
    // ====================================================================
    // RenderGraph-driven API (replaces DrawRenderers + Submit combo)
    // ====================================================================

    /// @brief Apply a Python-defined RenderGraph topology.
    /// This sets the pass topology on the underlying SceneRenderGraph.
    /// Returns false when native validation rejects the graph.
    /// Must succeed before SubmitCulling().
    bool ApplyGraph(const RenderGraphDescription &desc);

    /// Upload only changed graph parameter blocks; does not rebuild topology.
    void UpdateParameterBlocks(const std::vector<GraphParameterBlockUpdate> &updates);

    /// Stable identity used by Python upload caches for this native graph.
    [[nodiscard]] uintptr_t GetGraphInstanceId() const noexcept
    {
        return m_recordedPlan ? static_cast<uintptr_t>(m_cachedCameraView->cameraId)
                              : reinterpret_cast<uintptr_t>(m_graph);
    }

    /// Fixed Camera target samples, or zero when the pipeline owns screen MSAA.
    [[nodiscard]] int GetOutputSamples() const noexcept;

    /// @brief Submit all culling results as full draw calls + execute graph.
    /// Replaces the DrawRenderers() + DrawSkybox() + Submit() combo.
    /// DrawCall filtering is done by RenderGraph pass callbacks.
    /// Consumes the result's owned draw-call arrays. A CullingResults object is
    /// single-submit, matching the context's single-submit lifetime.
    void SubmitCulling(CullingResults &culling);

    /// @brief Prepare this view, apply a changed graph, publish values, cull and submit.
    /// Unchanged revisions reuse topology. Value publication follows graph
    /// application, including the first frame of a new camera or Play view.
    /// Returns false without submitting culling when native validation rejects the graph.
    bool RenderWithGraph(const RenderGraphDescription &desc,
                         const std::vector<GraphParameterBlockUpdate> &updates = {});

    /// Submit a selected graph after its screen UI has been prepared.
    void SubmitPreparedGraph();

    /// Check whether the active SceneRenderGraph already owns an artifact.
    [[nodiscard]] bool IsGraphRevisionCurrent(uint64_t sourceRevision) const;

    // ====================================================================
    // CommandBuffer integration
    // ====================================================================

    /// @brief Execute a deferred CommandBuffer.
    /// Commands are buffered and actually executed during Submit().
    void ExecuteCommandBuffer(CommandBuffer &cmd);

    /// @brief Static predicate: does the render backend currently honour @p type?
    ///
    /// CommandBuffer rejects unsupported target setters and clears before
    /// recording. This native predicate describes the accepted command set;
    /// attachment selection and clear values belong to RenderGraph passes.
    [[nodiscard]] static bool IsCommandImplemented(RenderCommandType type) noexcept;

    // ====================================================================
    // Render target operations
    // ====================================================================

    /// @brief Get a handle representing the final camera render target.
    RenderTargetHandle GetCameraTarget() const;

    // ====================================================================
    // Scene access (RenderStack integration)
    // ====================================================================

    [[nodiscard]] std::shared_ptr<const RenderViewPlan> CapturePlan() const
    {
        return m_recordedPlan;
    }
    bool ExecutePlan(const std::shared_ptr<const RenderViewPlan> &plan);
    void SetInitialFullscreenPreparation(std::function<bool(const RenderGraphDescription &)> prepare)
    {
        m_captureServices.prepareFullscreenShaders = std::move(prepare);
        m_prepareInitialFullscreen = true;
    }
    [[nodiscard]] bool IsCapturingCompletedWorld() const noexcept
    {
        return m_captureCompletedWorld;
    }
    void SetScreenUISnapshot(CompletedUIFrame snapshot);
    bool TryOmitScreenUI();
    bool CaptureScreenUI(InxScreenUIRenderer &renderer);
    [[nodiscard]] bool UsesSharedSceneUI() const noexcept
    {
        return m_renderWorldOwner->IsSharedSceneView();
    }
    /// Runtime views require their sealed owner; authoring/preview use live UI.
    [[nodiscard]] bool UsesPublishedWorldUI() const;

    /// Scene captured with the view's owning World.
    [[nodiscard]] Scene *GetScene() const noexcept;

  private:
    void MarkSubmitted(uint64_t objectBindingIdentity, bool reusesObjectBindings);
    void RecordViewSubmission(const CullingResults *culling);
    void SetupCameraProperties();

    struct Execution
    {
        void (*setup)(ScriptableRenderContext &);
        bool (*apply)(ScriptableRenderContext &, const RenderGraphDescription &);
        void (*update)(ScriptableRenderContext &, const std::vector<GraphParameterBlockUpdate> &);
        void (*submit)(ScriptableRenderContext &, CullingResults &);
        bool (*isCurrent)(const ScriptableRenderContext &, uint64_t);
    };
    static const Execution s_nativeExecution;
    const Execution *m_execution = nullptr;
    RenderViewCaptureServices m_captureServices;
    void BeginViewCapture(std::shared_ptr<const RenderWorldFrame> world, const RenderViewData &view,
                          bool completedWorld);
    void SetupNativeCameraProperties();
    bool ApplyNativeGraph(const RenderGraphDescription &desc);
    void UpdateNativeParameterBlocks(const std::vector<GraphParameterBlockUpdate> &updates);
    void SubmitNativeCulling(CullingResults &culling);
    bool IsNativeGraphCurrent(uint64_t revision) const;

    rhi::RendererBackendHost *m_vkCore = nullptr;
    SceneRenderGraph *m_graph = nullptr;
    uint64_t m_draw = 0;
    EditorGizmosContext m_gizmoCtx;

    // Draw calls accumulated by DrawRenderers() (in submission order)
    std::vector<DrawCall> m_orderedDrawCalls;

    Scene *m_scene = nullptr;
    std::shared_ptr<const RenderViewData> m_cachedCameraView;
    std::shared_ptr<const RenderWorldFrame> m_renderWorldOwner;
    glm::mat4 m_cachedView{1.0f};
    glm::mat4 m_cachedProj{1.0f};
    bool m_hasCullData = false;
    CullingResults m_cachedCullingResults; ///< Cached for repeated Cull() calls
    bool m_submitted = false;
    std::string m_graphRejection;
    std::shared_ptr<const RenderViewPlan> m_retainedPlan;
    std::shared_ptr<RenderViewPlan> m_recordedPlan;
    bool m_captureCompletedWorld = false;
    bool m_retainUnappliedParameters = false;
    bool m_waitingForFullscreenShaders = false;
    bool m_prepareInitialFullscreen = false;
    std::optional<WorldExecutionScope> m_captureWorldScope;

    // Deferred CommandBuffer execution state
    // ExecuteCommandBuffer captures commands immediately; the Python/local
    // CommandBuffer may be cleared or destroyed before this context submits.
    std::vector<RenderCommand> m_pendingCommands;

    /// @brief Process all pending CommandBuffers' commands (RT management, globals).
    RenderDomainMask ProcessPendingCommandBuffers();
};

// ============================================================================
// RenderPipelineCallback — C++ interface for Python render pipelines
// ============================================================================

/**
 * @brief Abstract base for render pipelines.
 *
 * Python classes override Render() via pybind11 trampoline.
 * The engine calls Render() once for one camera with a dedicated
 * ScriptableRenderContext. Multi-camera rendering is owned by the renderer:
 * every camera receives a separate context and RenderView state. Shader data
 * has four explicit domains:
 * Material/Renderer set 0; this RenderView's set 1,
 * which receives the selected World's environment snapshot; engine
 * frame and
 * instance state in set 2; and pass-local push payloads. There is no global
 * name dictionary or
 * cross-domain fallback order.
 */
class RenderPipelineCallback
{
  public:
    virtual ~RenderPipelineCallback() = default;

    virtual bool PrepareWorldUI(ScriptableRenderContext &)
    {
        return true;
    }
    virtual bool PrepareViewUI(ScriptableRenderContext &, const RenderViewData &)
    {
        return true;
    }

    /// Pure collection for built-in presentation readers; never renders or runs layout.
    virtual PresentationPoseObjects CollectPresentationPoseObjects()
    {
        return {};
    }

    /// Participation is selected once when the World frame is sealed.
    virtual bool ShouldRenderView(const RenderViewData &)
    {
        return true;
    }
    void RenderSelectedView(ScriptableRenderContext &context, const RenderViewData &view)
    {
        if (ShouldRenderView(view))
            Render(context, view);
        else
            context.SkipView();
    }

    /// @brief Render one camera through its dedicated context and RenderView.
    virtual void Render(ScriptableRenderContext &context, const RenderViewData &view) = 0;

    /// @brief Called when the pipeline is being replaced or engine is shutting down.
    virtual void Dispose()
    {
    }
};

} // namespace infernux
