#pragma once

#include "InstanceStreamStorage.h"
#include "MaterialPipelineManager.h"
#include "VkShaderCache.h"
#include "VkTextureCache.h"
#include "VulkanFrameSubmission.h"
#include <core/threading/JobSystem.h>
#include <core/types/InxApplication.h>
#include <function/renderer/EngineGlobals.h>
#include <function/renderer/GpuResidency.h>
#include <function/renderer/InxRenderStruct.h>
#include <function/renderer/ProfileConfig.h>
#include <function/renderer/RenderGraphDescription.h>
#include <function/renderer/RenderInstanceHistory.h>
#include <function/renderer/SceneDepthResolver.h>
#include <function/renderer/SceneHiZPyramid.h>
#include <function/renderer/SceneShadowMeshDemand.h>
#include <function/renderer/host/RendererBackendHost.h>
#include <function/renderer/rhi/GpuRetirementQueue.h>
#include <function/renderer/rhi/RhiComputeBuffer.h>
#include <function/renderer/shader/ShaderViewBindings.h>
#include <function/renderer/vk/GpuTimestampQueries.h>
#include <function/renderer/vk/ViewGlobalsBinding.h>
#include <function/renderer/vk/VkCore.h>
#include <function/renderer/vk/VulkanBindlessTextureTable.h>
#include <function/renderer/vk/VulkanComputeQueue.h>
#include <function/renderer/vk/VulkanSubmissionExecutor.h>
#include <function/scene/LightingData.h>

#include <array>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct SDL_Window;

namespace infernux
{

class FullscreenPipelineCache;
class RhiRenderGraph;
class RenderWorldFrame;
struct RenderViewData;
struct VkSceneMeshVisibility;
class SceneMeshVisibilityProgram;
class SceneMeshVisibilityFrame;
struct FullscreenProgram;
struct SceneDepthResolveProgram;
struct SceneHiZProgram;
namespace raytracing
{
class RayWorldGeometry;
class RayWorldMaterials;
struct RaySourceTextureLease;
} // namespace raytracing
namespace lighting
{
struct ForwardPlusGridPipeline;
}

class AssetLoadTicket;
class TextureReadTask;
struct FrameWorkSource;
class FrameWorkOwner;
enum class FrameGpuAvailability : uint8_t;
class EditorGizmos;
class GPUMaterialPreview;
class GPUMeshPreview;
struct PreviewImage;
struct PreviewGeometryUpload;
class InxMaterial;
class InxMesh;
class SceneRenderTarget;
enum class TextureDimension : uint32_t;
struct RenderState;

/**
 * @brief Modern modular Vulkan core with RAII resource management
 *
 * This class provides the same interface as InxVkCore but uses
 * the new modular Vulkan architecture internally.
 */
class InxVkCoreModular final : public rhi::RendererBackendHost,
                               private rhi::BackendShaderPrograms,
                               private rhi::BackendResidency,
                               private rhi::BackendEditorPreviews,
                               private rhi::BackendWindowPresentation,
                               private rhi::BackendMaterialAssets,
                               private rhi::BackendSceneExecution
{
  public:
    friend class InxGUI;
    friend class InxRenderer;
    friend struct VkSceneMeshVisibility;
    friend class SceneRenderGraph;
    friend struct SceneRenderGraphBackendAccess;

    /**
     * @brief Construct with specified max frames in flight
     * @param maxFrameInFlight Maximum concurrent frames (default: 2)
     */
    explicit InxVkCoreModular(vk::VulkanBackendContext &backend, int maxFrameInFlight = 2);
    ~InxVkCoreModular();
    [[nodiscard]] std::shared_ptr<FullscreenPipelineCache> GetFullscreenPipelineCache();
    [[nodiscard]] std::shared_ptr<const FullscreenProgram> AcquireFullscreenProgram(const std::string &name);
    [[nodiscard]] std::shared_ptr<const SceneDepthResolveProgram> TryGetSceneDepthResolveProgram();
    [[nodiscard]] std::shared_ptr<const SceneHiZProgram> TryGetSceneHiZProgram();
    [[nodiscard]] std::shared_ptr<const lighting::ForwardPlusGridPipeline> TryGetForwardPlusGridProgram();

    // Non-copyable, non-movable (like original InxVkCore)
    InxVkCoreModular(const InxVkCoreModular &) = delete;
    InxVkCoreModular &operator=(const InxVkCoreModular &) = delete;
    InxVkCoreModular(InxVkCoreModular &&) = delete;
    InxVkCoreModular &operator=(InxVkCoreModular &&) = delete;

    /// @brief When true, subsystem destructors should skip their individual
    ///        vkDeviceWaitIdle calls — the caller already did a single drain.
    void SetShuttingDown(bool v)
    {
        if (v && !m_shuttingDown) {
            ReleaseMaterialPassResolutionCache();
        }
        m_shuttingDown = v;
        m_backend.Presentation().SetSkipWaitIdle(v);
    }
    bool IsShuttingDown() const noexcept override
    {
        return m_shuttingDown;
    }

    // ========================================================================
    // Initialization (API compatible with InxVkCore)
    // ========================================================================

    /**
     * @brief Prepare renderer resources on the backend-owned device and surface
     */
    [[nodiscard]] bool PrepareSurface();

    /// Rebuild the swapchain and presentation targets on the current backend
    /// surface. Used after the backend replaced the platform surface.
    [[nodiscard]] bool CreatePresentationResources();

    /// Close the current platform presentation generation after a hard GPU
    /// drain. Android calls this from its SDL-thread pause boundary before the
    /// UI thread is allowed to release the backing ANativeWindow.
    void SuspendPresentationSurface();
    /// Release host presentation targets without touching the backend surface.
    void SuspendPresentationResources();

    /**
     * @brief Prepare graphics pipeline
     */
    void PreparePipeline();

    /// @brief Publish the window pixel size and request swapchain recreation when it changes.
    void SetWindowSize(uint32_t width, uint32_t height)
    {
        if (m_windowWidth == width && m_windowHeight == height)
            return;

        m_windowWidth = width;
        m_windowHeight = height;
        m_framebufferResized = true;
    }

    /// Apply a pending resize before building GUI/render graphs or acquiring an
    /// image. Returns false while the surface is not ready (e.g. minimized).
    [[nodiscard]] bool RefreshPresentationSize();

    [[nodiscard]] bool HasDisplayCompletionFeedback() const noexcept
    {
        return m_backend.Presentation().HasDisplayCompletionFeedback();
    }

    /// @brief Change the swapchain present mode and recreate the swapchain.
    /// 0 = IMMEDIATE, 1 = MAILBOX, 2 = FIFO, 3 = FIFO_RELAXED
    void SetPresentMode(int mode);

    /// @brief Get current present mode preference (0=IMMEDIATE,1=MAILBOX,2=FIFO,3=FIFO_RELAXED)
    [[nodiscard]] int GetPresentMode() const
    {
        switch (m_backend.Presentation().GetPreferredPresentMode()) {
        case VK_PRESENT_MODE_IMMEDIATE_KHR:
            return 0;
        case VK_PRESENT_MODE_MAILBOX_KHR:
            return 1;
        case VK_PRESENT_MODE_FIFO_KHR:
            return 2;
        case VK_PRESENT_MODE_FIFO_RELAXED_KHR:
            return 3;
        default:
            return 1;
        }
    }

    // ========================================================================
    // Texture Management
    // ========================================================================

    void CreateDefaultWhiteTexture(std::string name);

    // ========================================================================
    // Shader and Pipeline Management
    // ========================================================================

    void LoadShader(const char *name, const std::vector<char> &spirvCode, const char *type);
    void SetShaderAssetResolver(std::function<bool(const std::string &, const std::string &)> resolver)
    {
        m_shaderAssetResolver = std::move(resolver);
    }
    [[nodiscard]] bool EnsureShaderAvailable(const std::string &name, const std::string &type);
    [[nodiscard]] uint64_t GetShaderCodeFingerprint(const std::string &name, const std::string &type) const;
    bool PublishShaderProgramArtifact(const ShaderProgramArtifact &artifact) override;
    [[nodiscard]] std::shared_ptr<void>
    PrepareShaderProgramOnWorker(const ShaderProgramArtifact &artifact) const override;
    bool PublishPreparedShaderProgramArtifact(const ShaderProgramArtifact &artifact,
                                              const std::shared_ptr<void> &prepared) override;
    bool PublishShaderProgramArtifacts(const std::vector<ShaderProgramArtifact> &artifacts) override;
    [[nodiscard]] bool HasShaderProgramArtifact(const ShaderProgramKey &programKey) const;
    [[nodiscard]] std::shared_ptr<const ShaderProgramArtifact>
    ShareShaderProgramArtifact(const ShaderStagePair &stages) const;
    /// Retire the exact UI-only publication when its final UI command owner releases it.
    bool ReleaseUIShaderProgramArtifact(const ShaderProgramKey &key);
    void RetireShaderProgramArtifact(const ShaderProgramKey &key);
    void AcquireUIShaderProgramOwner(const ShaderProgramKey &key);
    void ReleaseUIShaderProgramOwner(const ShaderProgramKey &key);
    void SweepReleasedUIShaderProgramArtifacts();
    [[nodiscard]] const ShaderProgramArtifact *
    ResolveShaderProgramArtifact(const std::shared_ptr<InxMaterial> &material, const ShaderStagePair &stages,
                                 ShaderProgramDomain expectedDomain);
    void SetShaderProgramArtifactResolver(
        std::function<void(const std::shared_ptr<InxMaterial> &, std::optional<ShaderProgramDomain>)> resolver)
    {
        m_shaderProgramArtifactResolver = std::move(resolver);
    }
    void UnloadShader(const char *name);
    bool HasShader(const std::string &name, const std::string &type) const;

    /// @brief Store shader render-state annotations for a shader_id.
    /// Called after parsing shader @annotations.
    void StoreShaderRenderMeta(const std::string &shaderId, const std::string &cullMode, const std::string &depthWrite,
                               const std::string &depthTest, const std::string &blend, int queue,
                               const std::string &passTag = "", const std::string &stencil = "",
                               const std::string &alphaClip = "");

    /**
     * @brief Invalidate shader program cache for hot-reload
     *
     * Must be called before loading updated shader code to force pipeline recreation.
     * @param shaderId The shader identifier to invalidate
     */
    void InvalidateShaderCache(const std::string &shaderId, const std::string &shaderType = "");

    /**
     * @brief Invalidate cached GPU textures matching a GUID or file path
     *
     * Evicts all cached variants (both SRGB and UNORM) for the given identifier
     * and invalidates any materials that reference it, forcing re-resolve on next draw.
     * @param textureIdentifier A texture GUID (preferred) or file path
     */
    void InvalidateTextureCache(const std::string &textureIdentifier);

    /// Retire every resident generation of one Mesh asset identity.
    void InvalidateMeshCache(const std::string &meshGuid);

    /**
     * @brief Remove pipeline render data for a specific material
     *
     * Frees the MaterialPipelineManager entry and its shared_ptr to the material.
     * @param materialName The material key (GetMaterialKey())
     */
    void RemoveMaterialPipeline(const std::string &materialName);

    // ========================================================================
    // Rendering
    // ========================================================================

    /// Submit the scheduled views and particle work. Window presentation is an
    /// optional consumer of this submission.
    enum class WindowOutput
    {
        Disabled,
        Display,
        DisplayAndCapture
    };
    using PresentationTiming = rhi::PresentationTimingReceipt;
    PresentationTiming DrawFrame(WindowOutput output = WindowOutput::Display,
                                 std::array<double, 6> *phaseTimings = nullptr,
                                 rhi::PresentationSchedule schedule = rhi::PresentationSchedule::Inline);
    rhi::PresentationTimingReceipt DrawFrame(rhi::PresentationWindowOutput output, std::array<double, 6> *phaseTimings,
                                             rhi::PresentationSchedule schedule) override;
    PresentationTiming PollQueuedPresentation() override;
    void WaitForPresentation() override;
    void WaitForPresentationDisplay(uint64_t timeoutNanoseconds) override;
    void SetNextPresentDeadline(std::chrono::steady_clock::time_point deadline) noexcept override
    {
        m_nextPresentDeadline = deadline;
    }
    [[nodiscard]] bool HasQueuedPresentation() const noexcept
    {
        return m_presentJob.IsValid();
    }

    /// Consume a platform-surface loss reported by acquire or present. A
    /// surface loss is stronger than an out-of-date swapchain: Android may
    /// have replaced the ANativeWindow, so the caller must rebind VkSurfaceKHR
    /// before creating another swapchain generation.
    [[nodiscard]] bool ConsumePresentationSurfaceLost() noexcept
    {
        const bool lost = m_presentationSurfaceLost;
        m_presentationSurfaceLost = false;
        return lost;
    }

    /**
     * @brief Draw scene objects filtered by render queue range
     *
     * Renders draw calls whose material render queue falls within
     * [queueMin, queueMax]. Used by RenderGraph passes defined from Python
     * to split rendering into multiple passes.
     *
     * @param cmdBuf Vulkan command buffer
     * @param width  Render target width
     * @param height Render target height
     * @param queueMin Minimum render queue (inclusive)
     * @param queueMax Maximum render queue (inclusive)
     * @param sortMode "front_to_back", "back_to_front", or empty/none
     * @param overrideMaterial If non-empty, all objects use this material name
     */
    void DrawSceneFiltered(VkCommandBuffer cmdBuf, uint32_t width, uint32_t height, rhi::BindGroupHandle perViewGroup,
                           vk::ViewGlobalsBinding &viewGlobals, const glm::mat4 &viewMatrix, RenderDrawSet drawSet,
                           int queueMin, int queueMax, const std::string &sortMode = "",
                           const std::string &overrideMaterial = "", const std::string &passTag = "",
                           const MaterialPassPipelineDescriptor *pipelineDescriptor = nullptr,
                           GraphMaterialFilter materialFilter = GraphMaterialFilter::All,
                           const RendererSelection *selection = nullptr, uint64_t excludedObjectId = 0,
                           bool requireSourceDepthWrite = false, RenderInstanceHistory *motionHistory = nullptr,
                           const std::shared_ptr<InxMaterial> &overridePublication = {},
                           VkSceneMeshVisibility *meshVisibility = nullptr);

    /**
     * @brief Draw shadow casters into a depth-only shadow map.
     *
     * Uses per-material shadow pipelines (auto-generated shadow variants) with
     * the material's culling mode. Receiver bias is applied by the lighting
     * shader in resolution-independent
     * shadow texels. The light VP is obtained from
     * SceneLightCollector. Shadow infrastructure is created lazily
     * on first use.
     *
     * @param cmdBuf Vulkan command buffer (inside a render pass)
     * @param width  Shadow map width
     * @param height Shadow map height
     * @param queueMin Minimum render queue (inclusive)
     * @param queueMax Maximum render queue (inclusive)
     * @param lightIndex Index of the shadow-casting light (only 0 supported currently)
     * Hard/soft selection lives on the Light component (shadowParams.w in the
     * lighting UBO), not on this pass — the shadow map itself is filter-agnostic.
     */
    using ShadowViewDrawCallback =
        std::function<void(uint32_t viewIndex, const lighting::ShadowView &view, const ShaderViewBindings &bindings)>;
    using ShadowCameraResourceId = uint64_t;

    [[nodiscard]] ShadowCameraResourceId CreateShadowCameraResources();
    void DestroyShadowCameraResources(ShadowCameraResourceId resourceId) noexcept;

    void DrawShadowCasters(VkCommandBuffer cmdBuf, uint32_t width, uint32_t height, int queueMin, int queueMax,
                           ShadowCameraResourceId resourceId, rhi::BufferHandle viewGlobals,
                           const lighting::ShadowFrame &shadowFrame, int lightIndex = 0,
                           VkFormat depthFormat = VK_FORMAT_D32_SFLOAT,
                           const ShadowViewDrawCallback &additionalDraws = {});

    /// @brief Set draw calls for multi-material rendering (stores pointer, no copy)
    void SetDrawCalls(const std::vector<DrawCall> *drawCalls, bool forceRefresh = false, uint64_t bufferIdentity = 0);
    [[nodiscard]] const std::shared_ptr<InxMaterial> &GetDrawMaterial(const DrawCall &draw);
    void SetDrawBufferBindings(const rhi::ComputeBufferBindings *bindings) noexcept
    {
        m_drawBufferBindings = bindings;
    }

    [[nodiscard]] bool UsesDrawCalls(const std::vector<DrawCall> *drawCalls) const noexcept
    {
        return m_drawCallsPtr == drawCalls;
    }

    [[nodiscard]] bool UsesShadowDrawCalls(const std::vector<DrawCall> *drawCalls) const noexcept
    {
        return m_shadowDrawCallsPtr == drawCalls;
    }

    /// @brief Set shadow-caster draw calls (stores pointer, no copy)
    void SetShadowDrawCalls(const std::vector<DrawCall> *drawCalls, bool forceRefresh = false,
                            uint64_t bufferIdentity = 0);

    /// @brief Drop active draw-list pointers and their GPU buffer leases.
    ///
    /// Must run before the owning RenderGraphs or Vulkan device are destroyed.
    void ReleaseActiveDrawLists() noexcept;

    /// @brief Stage per-frame engine globals (called by InxRenderer each frame).
    void StageGlobals(const EngineGlobalsUBO &globals);

    [[nodiscard]] const EngineGlobalsUBO &GetStagedGlobals() const noexcept
    {
        return m_stagedGlobals;
    }

    [[nodiscard]] rhi::BindGroupHandle ResolveViewGlobalsBinding(vk::ViewGlobalsBinding &view);

    /// @brief Get the engine-globals descriptor set layout (set 2) for pipeline creation.
    [[nodiscard]] VkDescriptorSetLayout GetGlobalsDescSetLayout() const
    {
        return m_globalsDescSetLayout;
    }

    /// @brief Get max frames in flight.
    [[nodiscard]] uint32_t GetMaxFramesInFlight() const noexcept override
    {
        return m_maxFramesInFlight;
    }

    /// Renderer-owned frame slot. Presentation consumes this value but does
    /// not own or advance it, so offscreen views do not depend on swapchain state.
    [[nodiscard]] uint32_t GetCurrentFrameSlot() const noexcept
    {
        return m_currentFrame % m_maxFramesInFlight;
    }

    /// Exact device-wide completion epoch assigned to the most recently
    /// submitted frame. Resource pools use this value after DrawFrame()
    /// instead of guessing from a frame count.
    [[nodiscard]] rhi::SubmissionSerial GetLastSubmittedCompletionEpoch() const noexcept
    {
        return m_lastSubmittedCompletionEpoch;
    }

    /// Arm the next successful hidden-window presentation as the complete
    /// startup frame. The native Windows Player is revealed only after this
    /// boundary, so the compositor never exposes an unpainted client area.
    void ObserveNextPresentationAsFirstVisible() noexcept
    {
        m_firstVisiblePresentationPending = true;
        m_firstVisiblePresentationCompleted = false;
    }

    [[nodiscard]] bool ConsumeFirstVisiblePresentation() noexcept
    {
        const bool completed = m_firstVisiblePresentationCompleted;
        m_firstVisiblePresentationCompleted = false;
        return completed;
    }

    /// Publish current material properties with submission-safe GPU ownership.
    void UpdateMaterialUBO(InxMaterial &material);

    void SetRenderTextureAssetLoader(std::function<std::shared_ptr<rhi::RenderTexture>(const std::string &)> loader)
    {
        m_renderTextureAssetLoader = std::move(loader);
    }
    void PrepareMaterialTextureAssets(const std::shared_ptr<InxMaterial> &material);
    // Resolve one coherent author contract before completed-World extraction.
    // Uses existing resource preparation, but creates no material PSO or draw.
    void PrepareMaterialAuthoring(const std::shared_ptr<InxMaterial> &material);
    bool InvalidateMaterialTextureAssets(const std::string &owner, const std::string &guid, bool deleted);

    /// Prepare the requested geometry and optional resident vertex stream as one binding.
    /// A pending upload leaves the previous complete binding available for drawing.
    [[nodiscard]] bool PrepareObjectBuffers(const DrawCall &draw) override;
    [[nodiscard]] bool PrepareObjectBuffersBatch(const std::vector<DrawCall> &draws) override;
    [[nodiscard]] bool PrepareObjectBuffersPointersBatch(const std::vector<const DrawCall *> &draws);
    void PrepareSceneAssets(const std::vector<const DrawCall *> &draws, bool waitForMeshUploads) override;

    /// @brief Advance the frame counter for mesh preparation and retention.
    /// Call once per frame before any Render calls.
    void AdvanceEnsureFrame()
    {
        PumpPendingTextureLoads();
        ++m_ensureFrameCounter;
        m_textureCache.AdvanceFrame(m_ensureFrameCounter);
    }

    /// @brief Return the count of per-object buffer entries.
    size_t GetPerObjectBufferCount() const
    {
        return m_perObjectBuffers.size();
    }
    [[nodiscard]] size_t GetPendingMeshUploadCount() const noexcept
    {
        return m_pendingSharedMeshBuffers.size();
    }
    [[nodiscard]] uint64_t GetSubmittedMeshUploadCount() const noexcept
    {
        return m_submittedMeshUploadCount;
    }
    [[nodiscard]] size_t GetResidentMeshVertexBufferCount() const noexcept
    {
        return m_residentVertexObjects.size();
    }
    [[nodiscard]] uint64_t GetCompletedMeshUploadCount() const noexcept
    {
        return m_completedMeshUploadCount;
    }
    [[nodiscard]] uint64_t GetAsyncMeshUploadCount() const noexcept
    {
        return m_asyncMeshUploadCount;
    }
    [[nodiscard]] size_t GetPendingTextureCpuLoadCount() const noexcept;
    [[nodiscard]] size_t GetPendingTextureUploadCount() const noexcept;
    [[nodiscard]] uint64_t GetSubmittedTextureUploadCount() const noexcept
    {
        return m_submittedTextureUploadCount;
    }
    [[nodiscard]] uint64_t GetCompletedTextureUploadCount() const noexcept
    {
        return m_completedTextureUploadCount;
    }
    [[nodiscard]] uint64_t GetAsyncTextureUploadCount() const noexcept
    {
        return m_asyncTextureUploadCount;
    }
    [[nodiscard]] FrameWorkSource GetTextureWorkSource(FrameWorkOwner &owner);
    void PrefetchMeshes(const std::vector<std::string> &guids) override;
    void RegisterMeshUploadWork(FrameWorkOwner &owner);
    bool AdvanceRequiredViewResources(const std::function<FrameGpuAvailability()> &gpuAvailability) override;
    [[nodiscard]] FrameWorkOwner *GetFrameWorkOwner() const noexcept
    {
        return m_frameWorkOwner;
    }
    [[nodiscard]] raytracing::RayWorldGeometry &GetWorldRayGeometry();
    [[nodiscard]] raytracing::RayWorldMaterials &GetWorldRayMaterials();
    void PrepareWorldRayMaterialPages(vk::VulkanFrameSubmission &submission);
    [[nodiscard]] uint64_t GetStagingPoolBytes() const noexcept
    {
        return m_resourceManager.GetStagingPoolBytes();
    }
    [[nodiscard]] size_t GetStagingPoolBufferCount() const noexcept
    {
        return m_resourceManager.GetStagingPoolBufferCount();
    }
    [[nodiscard]] uint64_t GetStagingAllocationCount() const noexcept
    {
        return m_resourceManager.GetStagingAllocationCount();
    }
    [[nodiscard]] uint64_t GetStagingReuseCount() const noexcept
    {
        return m_resourceManager.GetStagingReuseCount();
    }
    [[nodiscard]] uint64_t GetStagingDiscardCount() const noexcept
    {
        return m_resourceManager.GetStagingDiscardCount();
    }
    [[nodiscard]] uint64_t GetTextureGpuResidentBytes() const
    {
        return m_textureCache.GetResidentBytes();
    }
    [[nodiscard]] uint64_t GetTextureGpuBudgetBytes() const
    {
        return m_textureCache.GetBudgetBytes();
    }
    [[nodiscard]] size_t GetTextureGpuCacheEntryCount() const
    {
        return m_textureCache.GetEntryCount();
    }
    [[nodiscard]] size_t GetRetiredTextureGpuLeaseCount() const
    {
        return m_textureCache.GetRetiredLeaseCount();
    }
    [[nodiscard]] uint64_t GetTextureGpuEvictionCount() const
    {
        return m_textureCache.GetEvictionCount();
    }
    void SetTextureGpuBudgetBytes(uint64_t bytes)
    {
        m_textureCache.SetBudgetBytes(bytes);
    }
    [[nodiscard]] size_t TrimTextureGpuBudget()
    {
        return m_textureCache.TrimToBudget();
    }
    [[nodiscard]] uint64_t GetMeshGpuResidentBytes() const;
    [[nodiscard]] uint64_t GetMeshGpuBudgetBytes() const noexcept
    {
        return m_meshGpuBudgetBytes;
    }
    [[nodiscard]] size_t GetMeshGpuCacheEntryCount() const noexcept
    {
        return m_sharedMeshBuffers.size();
    }
    [[nodiscard]] size_t GetRetiredMeshGpuLeaseCount() const;
    [[nodiscard]] uint64_t GetMeshGpuEvictionCount() const noexcept
    {
        return m_meshGpuEvictionCount;
    }
    void SetMeshGpuBudgetBytes(uint64_t bytes);
    [[nodiscard]] size_t TrimMeshGpuBudget();
    [[nodiscard]] uint64_t GetRetiredMeshGpuLeaseBytes() const;
    [[nodiscard]] uint64_t GetRetiredTextureGpuLeaseBytes() const
    {
        return m_textureCache.GetRetiredLeaseBytes();
    }
    [[nodiscard]] GpuEvictionCandidate PeekOldestMeshGpuEvictable() const;
    [[nodiscard]] GpuEvictionCandidate PeekOldestTextureGpuEvictable() const
    {
        return m_textureCache.PeekOldestEvictable();
    }
    [[nodiscard]] uint64_t EvictOldestMeshGpu();
    [[nodiscard]] uint64_t EvictOldestTextureGpu()
    {
        return m_textureCache.EvictOldest();
    }
    [[nodiscard]] std::vector<GpuAssetResidencyRecord> GetAssetGpuResidency() const;
    [[nodiscard]] MaterialGpuResidencySnapshot GetMaterialGpuResidency() const
    {
        return m_materialPipelineManagerInitialized ? m_materialPipelineManager.GetResidencySnapshot()
                                                    : MaterialGpuResidencySnapshot{};
    }
    [[nodiscard]] size_t GetRetiredMaterialDescriptorSetCount() const noexcept override
    {
        return m_materialPipelineManagerInitialized
                   ? m_materialPipelineManager.GetDescriptorManager().GetRetiredDescriptorSetCount()
                   : 0u;
    }
    [[nodiscard]] size_t GetRuntimeMeshGpuEntryCount() const;
    [[nodiscard]] uint64_t GetRuntimeMeshGpuResidentBytes() const;

    /// Mark the bindings of a requested view whose draw lists were reused.
    void KeepObjectBuffers(const std::vector<DrawCall> &drawCalls, const SceneShadowMeshDemand *shadows = nullptr);
    /// Remove bindings that were neither prepared nor retained by a requested view.
    /// Returns the number of surviving object buffer entries after cleanup.
    [[nodiscard]] size_t CleanupUnusedBuffersByFrameStamp();
    [[nodiscard]] uint64_t GetObjectBufferRevision() const noexcept
    {
        return m_objectBufferRevision;
    }

    // ========================================================================
    // Command Buffer Utilities
    // ========================================================================

    VkCommandBuffer BeginSingleTimeCommands();
    void EndSingleTimeCommands(VkCommandBuffer commandBuffer);
    [[nodiscard]] std::shared_ptr<vk::GraphicsSubmissionTicket>
    EndSingleTimeCommandsAsync(VkCommandBuffer commandBuffer, std::function<void()> releaseResources = {})
    {
        return m_resourceManager.EndSingleTimeCommandsAsync(commandBuffer, std::move(releaseResources));
    }

    // ========================================================================
    // Render Callbacks (RenderGraph-based)
    // ========================================================================

    /// Add Scene/Game/Preview batches and append their terminal work to presentationDependencies.
    /// Pass frame prerequisites to graph roots. Scene graphs also depend on the
    /// particle simulation or export that produced their instance buffers.
    using FrameSubmissionBuildCallback = rhi::RendererBackendHost::FrameSubmissionBuildCallback;
    void SetFrameSubmissionBuilder(FrameSubmissionBuildCallback builder) override
    {
        m_frameSubmissionBuilder = std::move(builder);
    }

    using FramePreSetupCallback = rhi::RendererBackendHost::FramePreSetupCallback;
    void SetFramePreSetupBuilder(FramePreSetupCallback builder) override
    {
        m_framePreSetupBuilder = std::move(builder);
    }

    [[nodiscard]] const FrameSubmissionTelemetry &GetFrameSubmissionTelemetry() const noexcept
    {
        return m_frameSubmissionTelemetry;
    }

    /// Preserve each producer identity across Scene/Game views. The backend
    /// merges actual waits only after resolving their native semaphore.
    [[nodiscard]] rhi::SubmissionTicket GetLastFrameSubmission() const noexcept
    {
        return m_previousFrameCompletion;
    }

    void RegisterFrameBufferReadDependency(rhi::SubmissionTicket ticket, rhi::PipelineStage stages,
                                           rhi::QueueRole consumer = rhi::QueueRole::Graphics)
    {
        if (!ticket.IsValid())
            return;
        if (ticket.device != m_backend.Device().GetDeviceId())
            throw std::invalid_argument("Frame storage-buffer dependency belongs to another device");
        const auto found =
            std::find_if(m_frameBufferReadDependencies.begin(), m_frameBufferReadDependencies.end(),
                         [&](const auto &read) { return read.producer == ticket && read.consumer == consumer; });
        if (found == m_frameBufferReadDependencies.end())
            m_frameBufferReadDependencies.push_back({ticket, stages, consumer});
        else
            found->stages = found->stages | stages;
    }

    void CaptureResidentGeometryReads(const std::vector<DrawCall> &draws,
                                      const std::vector<DrawCall> &shadowDraws) override;
    void CaptureResidentPoseValues(const std::vector<std::shared_ptr<const RenderPoseValue>> &poseValues,
                                   const std::vector<DrawCall> &draws,
                                   const std::vector<DrawCall> &shadowDraws) override;
    /// Alias a published pose's storage into the same geometry ABI used by all passes.
    [[nodiscard]] VkDescriptorSet ResolvePoseGlobalsBinding(VkDescriptorSet base, const RenderPoseBinding &current,
                                                            const RenderPoseBinding &previous = {},
                                                            const SceneMeshVisibilityFrame *instances = nullptr,
                                                            VkDeviceSize modelsByteOffset = 0);

    /// Optional GPU work that precedes scene rendering. It is submitted as a
    /// typed Compute batch when Compute aliases the Graphics native lane; the
    /// callback falls back to the Graphics command buffer otherwise until
    /// cross-graph queue-family ownership is fully published.
    void SetFrameComputeExecutor(std::function<void(VkCommandBuffer cmdBuf)> executor);
    void SetFrameComputeExecutor(std::function<void(rhi::CommandRecordingHandle)> executor) override;
    void SetFrameComputeSubmissionCallback(std::function<void(bool)> callback) override;
    void SetFrameComputeWorkPredicate(std::function<bool()> predicate) override;
    void SetFrameAsyncComputeExecutors(std::function<bool(VkCommandBuffer)> simulation,
                                       std::function<bool(VkCommandBuffer)> exportPhase, std::function<bool()> ready,
                                       std::function<uint64_t()> generation,
                                       std::function<bool()> partitionedReady = {});
    void SetFrameAsyncComputeExecutors(std::function<bool(rhi::CommandRecordingHandle)> simulation,
                                       std::function<bool(rhi::CommandRecordingHandle)> exportPhase,
                                       std::function<bool()> ready, std::function<uint64_t()> generation,
                                       std::function<bool()> partitionedReady = {}) override;
    void SetGuiCommandRecorder(std::function<void(rhi::CommandRecordingHandle)> callback) override;

    // ========================================================================
    // New Modular API Access
    // ========================================================================

    /**
     * @brief Get the device context for advanced operations
     */
    [[nodiscard]] vk::VkDeviceContext &GetDeviceContext()
    {
        return m_backend.Device();
    }
    [[nodiscard]] const vk::VkDeviceContext &GetDeviceContext() const
    {
        return m_backend.Device();
    }

    [[nodiscard]] const rhi::DeviceCaps &GetRhiCapabilities() const noexcept
    {
        return m_backend.Device().GetCapabilities();
    }

    /// Explicit preparation by runtime services (for example plugin preload).
    /// CPU-only projects do not allocate background compute command pools.
    [[nodiscard]] rhi::ComputeQueue &PrepareComputeQueue();

    [[nodiscard]] vk::VulkanBackendContext &GetBackendContext() noexcept
    {
        return m_backend;
    }
    [[nodiscard]] const vk::VulkanBackendContext &GetBackendContext() const noexcept
    {
        return m_backend;
    }

    /**
     * @brief Get the swapchain manager
     */
    [[nodiscard]] vk::VkSwapchainManager &GetSwapchain()
    {
        return m_backend.Presentation();
    }
    [[nodiscard]] const vk::VkSwapchainManager &GetSwapchain() const
    {
        return m_backend.Presentation();
    }

    /**
     * @brief Get the pipeline manager
     */
    [[nodiscard]] vk::VkPipelineManager &GetPipelineManager()
    {
        return m_pipelineManager;
    }
    [[nodiscard]] const vk::VkPipelineManager &GetPipelineManager() const
    {
        return m_pipelineManager;
    }

    /**
     * @brief Get the resource manager
     */
    [[nodiscard]] vk::VkResourceManager &GetResourceManager()
    {
        return m_resourceManager;
    }
    [[nodiscard]] const vk::VkResourceManager &GetResourceManager() const
    {
        return m_resourceManager;
    }

    /// @brief Get the shader cache (modules, SPIR-V code, annotations)
    [[nodiscard]] VkShaderCache &GetShaderCache()
    {
        return m_shaderCache;
    }
    [[nodiscard]] const VkShaderCache &GetShaderCache() const
    {
        return m_shaderCache;
    }

    /// @brief Get the texture cache
    [[nodiscard]] VkTextureCache &GetTextureCache()
    {
        return m_textureCache;
    }

    [[nodiscard]] uint64_t GetShaderHotReloadRetirementCount() const noexcept
    {
        return m_shaderHotReloadRetirementCount;
    }
    [[nodiscard]] const VkTextureCache &GetTextureCache() const
    {
        return m_textureCache;
    }

    /// Resolve the same final imported GPU texture used by materials for an
    /// editor preview. The pending output distinguishes an asynchronous wait
    /// from terminal failure (which the texture resolver diagnoses and memoizes).
    [[nodiscard]] std::shared_ptr<const rhi::TextureGpuView>
    ResolveTextureForEditorPreview(const std::string &textureGuid, bool &progressed, bool &pending,
                                   bool waitForPreparation = false) override;

    /// Resolve a GUID-backed texture for an explicit render-graph sample binding.
    /// The returned immutable publication owns the texture, view, and authored sampler.
    [[nodiscard]] TextureResolveResult ResolveTextureForGraph(const std::string &textureGuid, bool volume,
                                                              bool waitForPreparation = false);

    // ========================================================================
    // Direct Vulkan Access (for compatibility)
    // ========================================================================

    [[nodiscard]] VkDevice GetDevice() const
    {
        return m_backend.Device().GetDevice();
    }
    [[nodiscard]] VkPhysicalDevice GetPhysicalDevice() const
    {
        return m_backend.Device().GetPhysicalDevice();
    }
    [[nodiscard]] VkInstance GetInstance() const
    {
        return m_backend.Device().GetInstance();
    }
    [[nodiscard]] VkQueue GetGraphicsQueue() const
    {
        return m_backend.Device().GetGraphicsQueue();
    }
    [[nodiscard]] VkQueue GetPresentQueue() const
    {
        return m_backend.Device().GetPresentQueue();
    }
    [[nodiscard]] uint32_t GetSwapchainImageCount() const
    {
        return m_backend.Presentation().GetImageCount();
    }
    [[nodiscard]] VkCommandPool GetCommandPool() const
    {
        return m_resourceManager.GetCommandPool();
    }
    [[nodiscard]] VkFormat GetSwapchainFormat() const
    {
        return m_backend.Presentation().GetImageFormat();
    }
    [[nodiscard]] VkExtent2D GetSwapchainExtent() const
    {
        return m_backend.Presentation().GetExtent();
    }
    [[nodiscard]] const rhi::RenderViewContext &GetPresentationViewContext() const noexcept
    {
        return m_presentationView;
    }
    [[nodiscard]] std::shared_ptr<rhi::TextureReadbackTicket> ConsumePresentationReadback() override;
    [[nodiscard]] std::string ConsumePresentationReadbackError();

    // ========================================================================
    // Scene Render Target / Editor Integration
    // ========================================================================

    /// @brief Set editor gizmos for rendering
    void SetEditorGizmos(EditorGizmos *gizmos)
    {
        m_editorGizmos = gizmos;
    }

    /// Refresh the material's declared stage pair and retain its asset identity.
    bool RefreshMaterialPipeline(std::shared_ptr<InxMaterial> material);
    /// Resolve one committed Mesh generation for filtering and draw recording.
    [[nodiscard]] bool PrepareMeshPassPipeline(const std::shared_ptr<InxMaterial> &material,
                                               const MaterialPassPipelineDescriptor &pass, bool visibleInstances,
                                               GraphMaterialFilter filter);
    [[nodiscard]] bool PrepareMeshPassPipeline(const InxMaterial &material, MaterialRenderData &forward,
                                               std::optional<size_t> &materialHash,
                                               const MaterialPassPipelineDescriptor &pass, bool visibleInstances,
                                               GraphMaterialFilter filter);
    [[nodiscard]] ShaderProgramPublication ResolveMeshPassProgram(MaterialRenderData &forward,
                                                                  ShaderCompileTarget target, bool visibleInstances,
                                                                  bool alphaClipEnabled = true);
    MaterialRenderData *ResolveMeshMaterial(const std::shared_ptr<InxMaterial> &material);
    bool RefreshPreviewMaterialPipeline(std::shared_ptr<InxMaterial> material, bool reportDomainMismatch = true);

    /// Resolve the immutable material pass used by an offscreen preview. The
    /// preview owns its attachment contract, so this must not borrow the
    /// scene's legacy Forward pipeline when Dynamic Rendering is active.
    MaterialPassRenderData *GetOrCreatePreviewMaterialPass(std::shared_ptr<InxMaterial> material);

    [[nodiscard]] std::shared_ptr<PreviewImage> BeginMaterialPreviewGPU(const std::shared_ptr<InxMaterial> &material,
                                                                        int size, bool &progressed,
                                                                        bool *texturePending = nullptr);

    bool PrepareMeshPreviewMaterials(const std::vector<std::shared_ptr<InxMaterial>> &sources,
                                     std::vector<std::shared_ptr<InxMaterial>> &prepared, bool &progressed);
    [[nodiscard]] std::shared_ptr<PreviewImage>
    BeginMeshPreviewGPU(const InxMesh &mesh, const std::vector<std::shared_ptr<InxMaterial>> &materials, int size,
                        std::shared_ptr<PreviewGeometryUpload> &geometry, bool &progressed, bool &materialsChanged);

    /// @brief Live mesh preview — GPU render target displayed directly in ImGui (no CPU readback).
    uint64_t RenderMeshPreviewGPUImGuiCamera(const InxMesh &mesh,
                                             const std::vector<std::shared_ptr<InxMaterial>> &materials, int size,
                                             const glm::mat4 &view, const glm::mat4 &proj, const glm::vec3 &cameraPos,
                                             std::shared_ptr<PreviewGeometryUpload> &geometry, bool &progressed,
                                             bool cloneMaterials = false);

    /// @brief Currently-published live mesh preview descriptor id (0 when absent).
    ///
    /// Ids returned by RenderMeshPreviewGPUImGuiCamera become invalid whenever
    /// the preview target is recreated; callers caching an id must validate it
    /// against this before reuse.
    [[nodiscard]] uint64_t GetMeshPreviewDisplayTextureId() const;
    uint64_t RenderModelAnimationPreview(const std::shared_ptr<InxMesh> &mesh, const std::string &take, float seconds,
                                         int size, uint64_t dependencyRevision);

    /// @brief Release GPU preview resources while the ImGui Vulkan backend is still alive.
    void ReleaseGpuPreviews();

    [[nodiscard]] bool PrepareShadowCasterPipelines(const std::vector<DrawCall> &draws, int queueMin, int queueMax,
                                                    VkFormat depthFormat);
    void WaitPreparedScenePipelines();

    /// @brief Resolve the shadow pipeline and the published Material set 0.
    /// @return The shared material descriptor, or VK_NULL_HANDLE while unavailable.
    VkDescriptorSet EnsureMaterialShadowPipeline(const std::shared_ptr<InxMaterial> &material, VkFormat depthFormat,
                                                 const ShaderProgram *&outProgram, VkPipeline &outPipeline,
                                                 bool rigidGeometry = false);

    /// @brief Initialize material system (default material, pipelines)
    void InitializeMaterialSystem();

    /// Resolve shader defaults before publishing queue/tag-dependent draw lists.
    void PrepareMaterialRenderState(const std::shared_ptr<InxMaterial> &material);

    /// @brief Transactionally publish a new material-pipeline MSAA generation.
    /// Shader programs and descriptors remain resident; replaced GPU objects
    /// retire after the last reserved cross-queue completion epoch.
    [[nodiscard]] bool CommitMaterialPipelineGeneration(VkSampleCountFlagBits newSampleCount);

    // ========================================================================
    // Buffer Accessors (for OutlineRenderer)
    // ========================================================================

    [[nodiscard]] bool BindObjectGeometry(VkCommandBuffer commands, uint64_t objectId) const;
    [[nodiscard]] MeshIndexFormat GetObjectIndexFormat(uint64_t objectId) const;
    [[nodiscard]] uint64_t GetObjectIndexBufferBytes(uint64_t objectId) const;

    /// @brief Get shader module by name and type ("vertex" or "fragment")
    [[nodiscard]] VkShaderModule GetShaderModule(const std::string &name, const std::string &type);

    /// @brief Get the shadow depth sampler (used by per-view shadow descriptors)
    [[nodiscard]] VkSampler GetShadowDepthSampler() const
    {
        return m_shadowDepthSampler;
    }

    // ========================================================================
    // Per-View Descriptor Set (set 1) — multi-camera shadow isolation
    // ========================================================================

    /// @brief Get the canonical per-view descriptor layout used by geometry and particles.
    /// Used by SceneRenderGraph to allocate per-graph descriptor sets.
    [[nodiscard]] VkDescriptorSetLayout GetPerViewDescSetLayout() const
    {
        return m_perViewDescSetLayout;
    }
    [[nodiscard]] rhi::BindingLayoutHandle GetPerViewBindingLayout() const noexcept
    {
        return m_perViewBindingLayout;
    }

    /// Allocate a per-view descriptor lease. The owning RenderView retires the
    /// lease when its generation is replaced or destroyed.
    [[nodiscard]] vk::DescriptorLease AllocatePerViewDescriptorLease();

    /// @brief Update a per-view descriptor set with shadow map resources.
    void UpdatePerViewShadowMap(VkDescriptorSet perViewDescSet, VkImageView shadowView, VkSampler shadowSampler,
                                VkImageLayout imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);

    /// @brief Clear a per-view descriptor set (bind default white texture).
    void ClearPerViewShadowMap(VkDescriptorSet perViewDescSet);

    /// Bind the camera's screen-space sun visibility, or the default texture when unavailable.
    void UpdatePerViewSunShadowMask(VkDescriptorSet perViewDescSet, VkImageView maskView);

    /// Bind the frame-local canonical lights and tiled Forward+ outputs.
    void UpdatePerViewForwardPlusBuffers(VkDescriptorSet perViewDescSet, rhi::BufferHandle canonicalLights,
                                         uint64_t canonicalBytes, rhi::BufferHandle tileHeaders,
                                         uint64_t tileHeaderBytes, rhi::BufferHandle tileLightMasks,
                                         uint64_t tileLightMaskBytes, rhi::BufferHandle lightingUbo = {},
                                         uint64_t lightingUboBytes = 0);

    /// Bind the camera-local LightingUBO even when the pipeline does not use Forward+.
    void UpdatePerViewLightingBuffer(VkDescriptorSet perViewDescSet, VkBuffer lightingUbo, uint64_t lightingUboBytes);

    /// Bind the frame-local camera matrices owned by this RenderView.
    void UpdatePerViewCameraBuffer(VkDescriptorSet perViewDescSet, VkBuffer cameraUbo, uint64_t cameraUboBytes);

    // ========================================================================
    // Lighting System
    // ========================================================================

    /// @brief Get the scene light collector for ambient/fog settings
    [[nodiscard]] SceneLightCollector &GetLightCollector() noexcept override
    {
        return m_lightCollector;
    }

    /// @brief Get material pipeline manager
    [[nodiscard]] MaterialPipelineManager &GetMaterialPipelineManager()
    {
        return m_materialPipelineManager;
    }

    /// Device-global bindless table for shaders that explicitly opt into the
    /// BindlessTextures capability. Bounded and special paths remain valid
    /// when the device cannot provide the complete contract.
    [[nodiscard]] vk::VulkanBindlessTextureTable &GetBindlessTextureTable() noexcept
    {
        return m_bindlessTextureTable;
    }
    [[nodiscard]] const vk::VulkanBindlessTextureTable &GetBindlessTextureTable() const noexcept
    {
        return m_bindlessTextureTable;
    }

    // ========================================================================
    // Frame Synchronization & Deferred Deletion
    // ========================================================================

    /// Reclaim the current slot only after its terminal submission has retired.
    /// A nonzero timeout waits once for that slot, without opening another frame.
    [[nodiscard]] bool TryPrepareCurrentFrame(uint64_t timeoutNanoseconds = 0);

    /// Observe completed work and collect resources whose GPU references have retired.
    void CollectRetiredGpuResources() override;
    void DrainRetiredGpuResources(uint64_t timeoutNanoseconds) override;
    void PollFrameSlot(uint32_t slot, uint64_t timeoutNanoseconds = 0);

    /// @brief Immediately flush all deferred deletions and RHI retirements.
    ///
    /// Caller must ensure the device is idle before invoking this. Graph
    /// destructors enqueue buffers and descriptor sets onto serial-gated
    /// queues; those must be collected here so the next Play generation
    /// cannot reuse slots that still own the previous objects.
    void FlushRetiredGpuResources();

    /// @brief Enqueue a GPU resource for deferred deletion.
    ///
    /// The deleter lambda will be invoked after maxFramesInFlight frames,
    /// when all in-flight command buffers that might reference the resource
    /// have completed.
    void RetireGpuResource(std::function<void()> deleter);

    [[nodiscard]] GpuRetirementQueue &GetRetirementQueue() noexcept override
    {
        return m_deletionQueue;
    }

    [[nodiscard]] rhi::TimestampRegionHandle BeginGpuProfileRegion(VkCommandBuffer commandBuffer, std::string_view name)
    {
        return m_gpuTimestampQueries.BeginRegion(commandBuffer, name, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
    }

    void EndGpuProfileRegion(VkCommandBuffer commandBuffer, rhi::TimestampRegionHandle region)
    {
        m_gpuTimestampQueries.EndRegion(commandBuffer, region, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    }

#if INFERNUX_FRAME_PROFILE
    [[nodiscard]] const rhi::GpuTimestampFrame &GetLatestGpuTimestampFrame() const noexcept
    {
        return m_gpuTimestampQueries.LatestFrame();
    }

    [[nodiscard]] const rhi::TimestampQueryCapabilities &GetTimestampQueryCapabilities() const noexcept
    {
        return m_gpuTimestampQueries.Capabilities();
    }
#endif

    /// @brief Get the async upload context. Always valid after Initialize();
    /// will alias to the graphics queue if the GPU has no dedicated transfer
    /// family, so callers don't need to branch.
    [[nodiscard]] vk::AsyncTransferContext &GetAsyncTransferContext()
    {
        return m_asyncTransferContext;
    }

  private:
    // ========================================================================
    // Internal Methods
    // ========================================================================

    void RecreateSwapchain();
    void ReleaseMaterialPassResolutionCache() noexcept;
    // One view preparation owns the sources. A pipeline replacement can
    // invalidate borrowed Forward data even before that preparation finishes.
    struct PreparedMeshMaterial
    {
        // Each pass has a distinct one-based index. Its two variants are
        // direct/visible for scene draws or skinned/rigid for shadows.
        std::array<size_t, 2> visited{};
        MaterialRenderData *forward = nullptr;
        uint64_t generation = 0;
        std::optional<size_t> hash;

        MaterialRenderData *Resolve(InxVkCoreModular &core, const std::shared_ptr<InxMaterial> &material);
    };
    using PreparedMeshMaterials = std::unordered_map<std::shared_ptr<InxMaterial>, PreparedMeshMaterial>;
    [[nodiscard]] bool PrepareShadowCasterPipelines(const std::vector<DrawCall> &draws, int queueMin, int queueMax,
                                                    VkFormat depthFormat, PreparedMeshMaterials &prepared,
                                                    size_t visit);
    void CreateUniformBuffers();
    void RecordGuiPresentation(VkCommandBuffer commandBuffer, uint32_t imageIndex);
    void ReleasePresentationGraphs();
    [[nodiscard]] bool RecordPresentationReadback(VkCommandBuffer commandBuffer, uint32_t imageIndex);

    /// @brief Create a raw Vulkan buffer via VMA
    void CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags properties, VkBuffer &buffer,
                      VmaAllocation &allocation);

    // ========================================================================
    // New Modular Components
    // ========================================================================

    vk::VulkanBackendContext &m_backend;
    vk::VkPipelineManager m_pipelineManager;
    vk::VkResourceManager m_resourceManager;
    vk::AsyncTransferContext m_asyncTransferContext;
    vk::VulkanFrameSubmission m_frameSubmission;
    vk::VulkanSubmissionExecutor m_submissionExecutor;
    FrameSubmissionTelemetry m_frameSubmissionTelemetry;
    std::vector<rhi::SubmissionDependency> m_frameBufferReadDependencies;
    std::vector<std::unique_ptr<RhiRenderGraph>> m_presentationGraphs;
    vk::GpuTimestampQueries m_gpuTimestampQueries;
    // Setup and presentation delimit the frame's GPU timestamp region.
    rhi::TimestampRegionHandle m_frameTimestampRegion{};

    // ========================================================================
    // Configuration
    // ========================================================================

    uint32_t m_maxFramesInFlight;
    uint32_t m_currentFrame = 0;
    rhi::SubmissionSerial m_lastSubmittedCompletionEpoch = rhi::InvalidSubmissionSerial;
    bool m_framebufferResized = false;
    bool m_firstVisiblePresentationPending = false;
    bool m_firstVisiblePresentationCompleted = false;
    struct QueuedPresentation
    {
        vk::SwapchainResult result = vk::SwapchainResult::Error;
        uint64_t acceptedNs = 0;
    };
    JobHandle m_presentJob;
    QueuedPresentation m_queuedPresentation;
    void ApplyPresentationResult(const QueuedPresentation &presentation);
    std::shared_ptr<vk::ImageReadbackTicket> m_presentationReadback;
    std::string m_presentationReadbackError;

    // DrawFrame sub-timing accumulators
    // [0] Acquire  [1] RecordAndSubmit  [2] Publish  [3] Present  [4] GPU frame-slot wait
    // Scene draw: [5] Total  [6] Filter  [7] Sort  [8] Draw
    // Shadow draw: [9] Total  [10] Filter  [11] Draw
    // Shadow detail: [12] Sort  [13] Cull  [14] Upload  [15] Batch
    static constexpr int kDrawSubSlots = 16;
#if INFERNUX_FRAME_PROFILE
    double m_drawSubMs[kDrawSubSlots] = {};
    int m_drawSubCount = 0;
    uint64_t m_drawSceneFilteredCalls = 0;
    uint64_t m_drawSceneFilteredEligible = 0;
    uint64_t m_drawSceneFilteredIssued = 0;
    uint64_t m_drawFilteredActualDraws = 0;
    uint64_t m_drawShadowCalls = 0;
    uint64_t m_drawShadowEligible = 0;
    uint64_t m_drawShadowIssued = 0;
    uint64_t m_drawShadowActualDraws = 0;
#endif

  public:
#if INFERNUX_FRAME_PROFILE
    /// Retrieve and reset DrawFrame sub-timing (returns frame count).
    int GetDrawSubTimings(double outMs[kDrawSubSlots]) const
    {
        for (int i = 0; i < kDrawSubSlots; ++i)
            outMs[i] = m_drawSubMs[i];
        return m_drawSubCount;
    }
    void GetDrawSubCounters(uint64_t &filteredCalls, uint64_t &filteredEligible, uint64_t &filteredIssued,
                            uint64_t &filteredActualDraws, uint64_t &shadowCalls, uint64_t &shadowEligible,
                            uint64_t &shadowIssued, uint64_t &shadowActualDraws) const
    {
        filteredCalls = m_drawSceneFilteredCalls;
        filteredEligible = m_drawSceneFilteredEligible;
        filteredIssued = m_drawSceneFilteredIssued;
        filteredActualDraws = m_drawFilteredActualDraws;
        shadowCalls = m_drawShadowCalls;
        shadowEligible = m_drawShadowEligible;
        shadowIssued = m_drawShadowIssued;
        shadowActualDraws = m_drawShadowActualDraws;
    }
    void ResetDrawSubTimings()
    {
        for (int i = 0; i < kDrawSubSlots; ++i)
            m_drawSubMs[i] = 0.0;
        m_drawSubCount = 0;
        m_drawSceneFilteredCalls = 0;
        m_drawSceneFilteredEligible = 0;
        m_drawSceneFilteredIssued = 0;
        m_drawFilteredActualDraws = 0;
        m_drawShadowCalls = 0;
        m_drawShadowEligible = 0;
        m_drawShadowIssued = 0;
        m_drawShadowActualDraws = 0;
    }
#endif

  private:
    // Window size fallback (used when surface extent is undefined)
    uint32_t m_windowWidth = 0;
    uint32_t m_windowHeight = 0;

    // ========================================================================
    // Vulkan handles (accessed by InxRenderer for surface creation)
    // ========================================================================

  public:
    // These are exposed for InxRenderer compatibility (friend class can access)
    // Device, surface and queue lifetimes are owned by the RHI backend. The
    // renderer host only binds them for its own resources.
    bool m_presentationSurfaceLost = false;

  private:
    // Scene render target dimensions for aspect ratio calculation

    // Material system state
    bool m_materialSystemInitialized = false;
    bool m_materialPipelineManagerInitialized = false;
    VkSampleCountFlagBits m_msaaSampleCount = VK_SAMPLE_COUNT_4_BIT;

    // Shutdown coordination — set by InxRenderer before destroying subsystems
    bool m_shuttingDown = false;

    // Editor gizmos
    EditorGizmos *m_editorGizmos = nullptr;

    // Default material UBO (binding 2) — single buffer, persistently mapped.
    std::unique_ptr<vk::VkBufferHandle> m_materialUbo;
    void *m_materialUboMapped = nullptr;

    // Scene light collector
    SceneLightCollector m_lightCollector;

    // Shader cache (modules, SPIR-V code, render-state annotations, program cache)
    VkShaderCache m_shaderCache;
    std::shared_ptr<FullscreenPipelineCache> m_fullscreenPipelines;
    SceneDepthResolveCache m_sceneDepthPrograms;
    SceneHiZPyramidCache m_sceneHiZPrograms;
    std::shared_ptr<lighting::ForwardPlusGridPipeline> m_forwardPlusProgram;
    std::unordered_set<ShaderProgramKey, ShaderProgramKeyHash> m_pendingUIProgramRelease;
    std::unordered_map<ShaderProgramKey, size_t, ShaderProgramKeyHash> m_uiProgramOwners;
    std::function<void(const std::shared_ptr<InxMaterial> &, std::optional<ShaderProgramDomain>)>
        m_shaderProgramArtifactResolver;
    std::function<bool(const std::string &, const std::string &)> m_shaderAssetResolver;

    // Reflection-based material pipeline manager
    MaterialPipelineManager m_materialPipelineManager;

    // Geometry-domain rejections are terminal for one material/stage pair.
    // The draw path keeps the previous complete pipeline generation instead
    // of attempting to combine its Forward pass with incompatible new passes.
    std::unordered_set<std::string> m_rejectedGeometryMaterialPrograms;

    // Resolved semantic pass handles are stable across frames. Keep this
    // cache outside DrawSceneFiltered so a stable material does not repeatedly
    // rebuild MaterialPassRenderDataKey, walk descriptor ABI bindings, or
    // materialize shader variants. The manager publication generation and the
    // material pipeline-dirty flag invalidate it on relevant hot updates;
    // descriptor liveness is still checked immediately before a cached result
    // is used.
    struct MaterialPassResolutionCacheKey
    {
        const InxMaterial *material = nullptr;
        size_t pipelineHash = 0;
        bool visibleInstances = false;

        friend bool operator==(const MaterialPassResolutionCacheKey &lhs,
                               const MaterialPassResolutionCacheKey &rhs) noexcept
        {
            return lhs.material == rhs.material && lhs.pipelineHash == rhs.pipelineHash &&
                   lhs.visibleInstances == rhs.visibleInstances;
        }
    };

    struct MaterialPassResolutionCacheKeyHash
    {
        [[nodiscard]] size_t operator()(const MaterialPassResolutionCacheKey &key) const noexcept
        {
            size_t hash = std::hash<const InxMaterial *>{}(key.material);
            hash ^= key.pipelineHash + static_cast<size_t>(0x9e3779b97f4a7c15ull) + (hash << 6u) + (hash >> 2u);
            return hash ^ static_cast<size_t>(key.visibleInstances);
        }
    };

    struct ResolvedMaterialPass
    {
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
        ShaderProgramPublication program;
        bool requiresMaterialBuffer = false;
        bool descriptorVerifiedLive = false;

        [[nodiscard]] bool IsValid() const noexcept
        {
            return pipeline != VK_NULL_HANDLE && layout != VK_NULL_HANDLE && descriptorSet != VK_NULL_HANDLE &&
                   program != nullptr;
        }
    };

    struct MaterialPassResolutionCacheEntry
    {
        std::weak_ptr<InxMaterial> owner;
        MaterialPassPipelineDescriptor pipeline;
        ResolvedMaterialPass resolved;
        uint64_t verifiedRecording = 0;
        uint64_t descriptorLeaseId = 0;
    };

    std::unordered_map<MaterialPassResolutionCacheKey, MaterialPassResolutionCacheEntry,
                       MaterialPassResolutionCacheKeyHash>
        m_materialPassResolutionCache;
    uint64_t m_materialPassResolutionCacheGeneration = 0;
    uint64_t m_materialPassRecording = 0;

    // Texture cache (GPU textures keyed by name/GUID, thread-safe)
    vk::VulkanBindlessTextureTable m_bindlessTextureTable;
    VkTextureCache m_textureCache;
    struct PendingTextureUpload
    {
        std::string guid;
        uint64_t runtimeVersion = 0;
        uint64_t contentGeneration = 0;
        uint64_t token = 0;
        rhi::SamplerDesc sampler;
        std::shared_ptr<TextureReadTask> read;
        std::shared_ptr<vk::TextureUploadTicket> ticket;
        std::weak_ptr<raytracing::RaySourceTextureLease> raySourceLease;
        size_t outputOffset = 0;
    };
    struct FailedTextureUpload
    {
        std::string guid;
        uint64_t runtimeVersion;
        uint64_t contentGeneration;
    };
    std::unordered_map<std::string, std::shared_ptr<AssetLoadTicket>> m_pendingTextureAssetLoads;
    std::unordered_map<std::string, PendingTextureUpload> m_pendingTextureUploads;
    uint64_t m_nextTextureWorkToken = 1, m_nextTextureHost = 0, m_nextTextureGpu = 0;
    FrameWorkOwner *m_frameWorkOwner = nullptr;
    std::unique_ptr<raytracing::RayWorldGeometry> m_worldRayGeometry;
    std::unique_ptr<raytracing::RayWorldMaterials> m_worldRayMaterials;
    std::array<std::shared_ptr<vk::TextureUploadTicket>, 2> m_rayPlaceholderUploads;
    std::unordered_map<std::string, FailedTextureUpload> m_failedTextureUploads;
    std::function<std::shared_ptr<rhi::RenderTexture>(const std::string &)> m_renderTextureAssetLoader;
    std::unordered_map<std::string, std::weak_ptr<InxMaterial>> m_materialTextureOwners;
    void CollectUnusedMaterialTextureOwners();
    uint64_t m_submittedTextureUploadCount = 0;
    uint64_t m_completedTextureUploadCount = 0;
    uint64_t m_asyncTextureUploadCount = 0;

    // GPU material preview (lazy-initialized)
    std::unique_ptr<GPUMaterialPreview> m_gpuMaterialPreview;
    // GPU mesh preview (lazy-initialized)
    std::unique_ptr<GPUMeshPreview> m_gpuMeshPreview;
    std::unique_ptr<GPUMeshPreview> m_gpuAnimationPreview;

    /// @brief Shared texture resolution logic (used by TextureResolver lambda).
    /// Resolves an asset GUID to a GPU image using GUID-based cache keys.
    TextureResolveResult
    ResolveTextureForMaterial(const std::string &textureRef, const std::string &bindingName,
                              const MaterialTextureSampler *sampler = nullptr, bool waitForPreparation = false,
                              const std::shared_ptr<raytracing::RaySourceTextureLease> &raySourceLease = {});
    TextureResolveResult ResolveTextureForVectorField(const std::string &textureGuid, bool linearFiltering, bool repeat,
                                                      bool waitForPreparation = false);
    TextureResolveResult
    ResolveTextureAsset(const std::string &textureGuid, const std::string &bindingName,
                        TextureDimension expectedDimension, const char *filterOverride, const char *wrapOverride,
                        const MaterialTextureSampler *sampler, bool &progressed, bool waitForPreparation = false,
                        const std::shared_ptr<raytracing::RaySourceTextureLease> &raySourceLease = {});

    // ========================================================================
    // Per-object GPU buffers
    // ========================================================================

    struct SharedMeshKey
    {
        std::string assetGuid;
        uint64_t dynamicObjectId = 0;
        uint64_t runtimeVersion = 0;
        size_t vertexCount = 0;
        size_t indexCount = 0;
        MeshIndexFormat indexFormat = MeshIndexFormat::UInt32;
        MeshGeometryView geometryView = MeshGeometryView::MergedModelSpace;

        [[nodiscard]] bool IsRegistryAsset() const noexcept
        {
            return !assetGuid.empty() && !IsBuiltinMeshGuid(assetGuid) && assetGuid.rfind(CachedMeshGuidPrefix, 0) != 0;
        }
        [[nodiscard]] size_t IndexBytes() const noexcept
        {
            return indexFormat == MeshIndexFormat::UInt16 ? sizeof(uint16_t) : sizeof(uint32_t);
        }

        bool operator==(const SharedMeshKey &other) const noexcept
        {
            return assetGuid == other.assetGuid && dynamicObjectId == other.dynamicObjectId &&
                   runtimeVersion == other.runtimeVersion && vertexCount == other.vertexCount &&
                   indexCount == other.indexCount && indexFormat == other.indexFormat &&
                   geometryView == other.geometryView;
        }
    };

    struct SharedMeshKeyHash
    {
        size_t operator()(const SharedMeshKey &key) const noexcept
        {
            size_t h = std::hash<std::string>{}(key.assetGuid);
            h ^= std::hash<uint64_t>{}(key.dynamicObjectId) + 0x9e3779b9 + (h << 6) + (h >> 2);
            h ^= std::hash<uint64_t>{}(key.runtimeVersion) + 0x9e3779b9 + (h << 6) + (h >> 2);
            h ^= std::hash<size_t>{}(key.vertexCount) + 0x9e3779b9 + (h << 6) + (h >> 2);
            h ^= std::hash<size_t>{}(key.indexCount) + 0x9e3779b9 + (h << 6) + (h >> 2);
            h ^= std::hash<uint32_t>{}(static_cast<uint32_t>(key.indexFormat)) + 0x9e3779b9 + (h << 6) + (h >> 2);
            h ^= std::hash<uint8_t>{}(static_cast<uint8_t>(key.geometryView)) + 0x9e3779b9 + (h << 6) + (h >> 2);
            return h;
        }
    };

    struct AssetMeshViewIdentity
    {
        std::string assetGuid;
        uint64_t runtimeVersion = 0;
        MeshGeometryView geometryView = MeshGeometryView::MergedModelSpace;

        bool operator==(const AssetMeshViewIdentity &other) const noexcept
        {
            return assetGuid == other.assetGuid && runtimeVersion == other.runtimeVersion &&
                   geometryView == other.geometryView;
        }
    };

    struct AssetMeshViewIdentityHash
    {
        size_t operator()(const AssetMeshViewIdentity &identity) const noexcept
        {
            size_t h = std::hash<std::string>{}(identity.assetGuid);
            h ^= std::hash<uint64_t>{}(identity.runtimeVersion) + 0x9e3779b9 + (h << 6) + (h >> 2);
            h ^= std::hash<uint8_t>{}(static_cast<uint8_t>(identity.geometryView)) + 0x9e3779b9 + (h << 6) + (h >> 2);
            return h;
        }
    };

    void PumpPendingMeshUploads();
    bool QueueSharedMeshUpload(const SharedMeshKey &key, const std::vector<Vertex> &vertices,
                               const std::vector<uint32_t> &indices, std::shared_ptr<const void> source);
    void QueueAssetMeshView(const std::string &assetGuid, uint64_t runtimeVersion, MeshGeometryView view);
    void QueueHierarchyCompanionView(const std::string &assetGuid, uint64_t runtimeVersion,
                                     MeshGeometryView currentView);
    void RetireUnusedRuntimeMeshBuffers();
    void PumpPendingTextureLoads();
    bool AdvanceTextureUpload(PendingTextureUpload &pending, bool gpu, FrameWorkOwner *owner = nullptr);
    bool PublishTextureUpload(const std::string &cacheKey, const PendingTextureUpload &pending);
    [[nodiscard]] std::vector<GpuAssetResidencyRecord> GetAssetTextureGpuResidency() const
    {
        return m_textureCache.GetAssetResidency();
    }

    /// @brief Shared vertex/index buffer pair keyed by mesh storage identity.
    struct SharedMeshBuffers
    {
        std::shared_ptr<vk::VkBufferHandle> vertexBuffer;
        std::shared_ptr<vk::VkBufferHandle> indexBuffer;
        size_t vertexCount = 0;
        size_t indexCount = 0;
        uint64_t residentBytes = 0;
        uint64_t lastUsedFrame = 0;
        MeshIndexFormat indexFormat = MeshIndexFormat::UInt32;
    };

    struct RetiredMeshLease
    {
        std::weak_ptr<vk::VkBufferHandle> vertexBuffer;
        std::weak_ptr<vk::VkBufferHandle> indexBuffer;
        uint64_t residentBytes = 0;
    };

    struct PendingSharedMeshBuffers
    {
        std::shared_ptr<FrameCpuStorageClaim> sourceStorage;
        std::shared_ptr<const void> source;
        const std::vector<Vertex> *vertices = nullptr;
        const std::vector<uint32_t> *indices = nullptr;
        std::shared_ptr<vk::BufferUploadTicket> vertexUpload;
        std::shared_ptr<vk::BufferUploadTicket> indexUpload;
        uint64_t token = 0;
        uint64_t requestedFrame = 0;
        uint64_t requiredFrame = 0;
    };

    bool AppendMeshUploadBlock(const SharedMeshKey &key, PendingSharedMeshBuffers &upload, bool vertex,
                               VkDeviceSize bytes, FrameWorkOwner *owner);

    struct RuntimeMeshUpload
    {
        SharedMeshKey key;
        uint64_t requestedFrame;
    };

    /// @brief Per-object reference into the shared mesh-buffer cache.
    struct PerObjectBuffers
    {
        std::shared_ptr<vk::VkBufferHandle> vertexBuffer;
        std::shared_ptr<vk::VkBufferHandle> indexBuffer;
        std::shared_ptr<rhi::ComputeBuffer> residentVertexBuffer;
        VkBuffer residentVertexHandle = VK_NULL_HANDLE;
        size_t vertexCount = 0;
        size_t indexCount = 0;
        SharedMeshKey sharedKey;
        const void *lastVertexPtr = nullptr; // fast-path: skip hash if pointer unchanged
        const void *lastIndexPtr = nullptr;
        uint64_t ensuredOnFrame = 0; // Also retains a previous binding while an upload is pending.
        MeshIndexFormat indexFormat = MeshIndexFormat::UInt32;
        bool requestedGeometryReady = true;

        [[nodiscard]] bool HasVertexBuffer() const noexcept
        {
            return residentVertexHandle != VK_NULL_HANDLE || static_cast<bool>(vertexBuffer);
        }
        [[nodiscard]] VkBuffer GetVertexHandle() const noexcept
        {
            return residentVertexHandle != VK_NULL_HANDLE ? residentVertexHandle
                                                          : (vertexBuffer ? vertexBuffer->GetBuffer() : VK_NULL_HANDLE);
        }
    };

    [[nodiscard]] PerObjectBuffers *PrepareObjectGeometry(const DrawCall &draw);

    /// @brief Map from objectId → persistent GPU buffers.
    /// Objects with identical mesh storage share the same GPU buffers.
    std::unordered_map<uint64_t, PerObjectBuffers> m_perObjectBuffers;
    std::unordered_set<uint64_t> m_residentVertexObjects;
    std::unordered_set<const rhi::ComputeBufferAllocation *> m_frameResidentVertexReads;
    // Invalidates metadata snapshots whenever an object binding is inserted,
    // replaced, or erased. Revision mismatch takes the safe lookup path.
    uint64_t m_objectBufferRevision = 1;
    uint64_t m_ensureFrameCounter = 0; // incremented once per frame

    /// @brief Shared mesh GPU buffer cache keyed by vertex/index storage pointers.
    std::unordered_map<SharedMeshKey, SharedMeshBuffers, SharedMeshKeyHash> m_sharedMeshBuffers;
    size_t m_dynamicObjectSharedMeshCount = 0;
    std::unordered_map<SharedMeshKey, PendingSharedMeshBuffers, SharedMeshKeyHash> m_pendingSharedMeshBuffers;
    std::unordered_map<uint64_t, RuntimeMeshUpload> m_runtimeMeshUploads;
    std::unordered_map<AssetMeshViewIdentity, SharedMeshKey, AssetMeshViewIdentityHash> m_assetMeshViewKeys;
    mutable std::vector<RetiredMeshLease> m_retiredMeshLeases;
    uint64_t m_meshGpuBudgetBytes = 512ULL * 1024ULL * 1024ULL;
    mutable uint64_t m_meshGpuResidentBytes = 0;
    uint64_t m_meshGpuEvictionCount = 0;
    uint64_t m_submittedMeshUploadCount = 0;
    uint64_t m_completedMeshUploadCount = 0;
    uint64_t m_asyncMeshUploadCount = 0;
    uint64_t m_meshWorkSource = 0, m_meshWorkToken = 0, m_lastMeshGpuToken = 0;
    bool m_requiredMeshOnly = false;
    bool m_deferViewMeshAdvance = false;
    bool m_deferredViewMeshAdvanceNeeded = false;

    void PublishSharedMeshBuffers(const SharedMeshKey &key, SharedMeshBuffers buffers);
    void RetireSharedMeshBuffers(SharedMeshBuffers buffers, bool eviction);
    void SweepRetiredMeshLeases() const;
    [[nodiscard]] std::vector<GpuAssetResidencyRecord> GetAssetMeshGpuResidency() const;

    // Render callbacks (RenderGraph-based)
    // An acquired image and recorded simulation cannot be replayed after an
    // uncertain submission. Only a new renderer instance starts a new session.
    std::exception_ptr m_frameFailure;
    FrameSubmissionBuildCallback m_frameSubmissionBuilder;
    FramePreSetupCallback m_framePreSetupBuilder;
    std::function<void(VkCommandBuffer cmdBuf)> m_frameComputeExecutor;
    std::function<void(bool)> m_frameComputeSubmissionCallback;
    std::function<bool()> m_frameComputeWorkPredicate;
    std::function<bool(VkCommandBuffer cmdBuf)> m_frameAsyncSimulationExecutor;
    std::function<bool(VkCommandBuffer cmdBuf)> m_frameAsyncExportExecutor;
    std::function<bool()> m_frameAsyncComputeReady;
    std::function<bool()> m_framePartitionedComputeReady;
    std::function<uint64_t()> m_frameAsyncComputeGeneration;
    bool m_frameAsyncComputePrimed = false;
    uint64_t m_frameAsyncComputePrimedGeneration = 0;
    // Completion point for the last submitted frame, regardless of whether
    // that frame used async particle simulation. An async-generation prime
    // may reuse render-export resources that the previous Graphics frame is
    // still consuming, so the dependency must survive mode/readiness changes.
    rhi::SubmissionTicket m_previousFrameCompletion;
    vk::VulkanFrameSubmission::QueueCompletions m_previousFrameQueueCompletions{};
    std::function<void(rhi::CommandRecordingHandle)> m_guiRecorder;
    rhi::RenderViewContext m_presentationView;

    // Unity-style draw calls for multi-material rendering (pointer to external storage, no copy)
    const std::vector<DrawCall> *m_drawCallsPtr = nullptr;
    const rhi::ComputeBufferBindings *m_drawBufferBindings = nullptr;
    const std::vector<DrawCall> *m_shadowDrawCallsPtr = nullptr;

    // Per-list metadata is built once when a graph activates its draw list.
    // DrawSceneFiltered and DrawShadowCasters can run several passes over the
    // same list; keeping the material queue and stable GPU-buffer leases here
    // avoids repeating material accessors and unordered_map lookups in every
    // pass. The leases deliberately do not point into m_perObjectBuffers:
    // cleanup, replacement, and unordered_map rehash must not invalidate a
    // draw list that is already being recorded.
    struct DrawListMetadata
    {
        uint64_t objectId = 0;
        InxMaterial *material = nullptr;
        int renderQueue = 2000;
        std::shared_ptr<vk::VkBufferHandle> vertexBuffer;
        std::shared_ptr<vk::VkBufferHandle> indexBuffer;
        size_t indexCapacity = 0;
        VkBuffer residentVertexHandle = VK_NULL_HANDLE;
        MeshIndexFormat indexFormat = MeshIndexFormat::UInt32;
        bool requestedGeometryReady = false;

        [[nodiscard]] bool HasVertexBuffer() const noexcept
        {
            return residentVertexHandle != VK_NULL_HANDLE || static_cast<bool>(vertexBuffer);
        }
        [[nodiscard]] VkBuffer GetVertexHandle() const noexcept
        {
            return residentVertexHandle != VK_NULL_HANDLE ? residentVertexHandle
                                                          : (vertexBuffer ? vertexBuffer->GetBuffer() : VK_NULL_HANDLE);
        }
        [[nodiscard]] rhi::SubmissionTicket GetVertexUpload() const noexcept
        {
            return !residentVertexHandle && vertexBuffer ? vertexBuffer->GetUploadSubmission()
                                                         : rhi::SubmissionTicket{};
        }
    };
    const std::vector<DrawCall> *m_drawListMetadataSource = nullptr;
    const std::vector<DrawCall> *m_shadowListMetadataSource = nullptr;
    uint64_t m_drawListBufferRevision = 0;
    uint64_t m_shadowListBufferRevision = 0;
    uint64_t m_drawListRenderMetaRevision = 0;
    uint64_t m_shadowListRenderMetaRevision = 0;
    uint64_t m_drawListMaterialRoutingRevision = 0;
    uint64_t m_shadowListMaterialRoutingRevision = 0;
    uint64_t m_drawListBufferIdentity = 0;
    uint64_t m_shadowListBufferIdentity = 0;
    std::vector<DrawListMetadata> m_drawListMetadata;
    std::vector<DrawListMetadata> m_shadowListMetadata;
    void InvalidateDrawBufferCaches() noexcept;
    [[nodiscard]] static VkIndexType ToVkMeshIndexType(MeshIndexFormat format);
    // SkyboxPass has an explicit RenderDomain contract. Keep its indices so
    // the pass does not rescan the full camera list on every callback.
    const std::vector<DrawCall> *m_skyboxDrawListSource = nullptr;
    std::vector<size_t> m_skyboxDrawCallIndices;
    std::vector<int> m_drawQueueValues;
    bool m_drawQueueValuesOverflow = false;
    static inline const std::vector<DrawCall> s_emptyDrawCalls{};
    const std::vector<DrawCall> &drawCalls() const
    {
        return m_drawCallsPtr ? *m_drawCallsPtr : s_emptyDrawCalls;
    }
    const std::vector<DrawCall> &shadowDrawCalls() const
    {
        return m_shadowDrawCallsPtr ? *m_shadowDrawCallsPtr : drawCalls();
    }

    // Pre-allocated scratch buffers for DrawSceneFiltered / DrawShadowCasters
    struct SortableDrawCall
    {
        const DrawCall *dc;
        float sortKey;
        size_t materialHash;
        // Raw handles are used only during the current recording. Their
        // VkBufferHandle owners live in the active/fallback metadata leases.
        VkBuffer vertexBuf;
        VkBuffer indexBuf;
        const std::shared_ptr<InxMaterial> *materialOwner;
        InxMaterial *material; // Resolved once in the filter loop; materialOwner keeps it alive.
        // Non-zero when the leased buffer still holds the previous published
        // geometry of an every-frame dynamic mesh (fresh upload not ready):
        // draw the complete previous range instead of dropping the object for
        // a frame, which flickers moving LineRenderer trails.
        uint32_t indexCountClamp = 0;
        const std::shared_ptr<const RendererParameterBlock> *parameters = nullptr;
        MeshIndexFormat indexFormat = MeshIndexFormat::UInt32;
        rhi::SubmissionTicket vertexUpload{};
        rhi::SubmissionTicket indexUpload{};
        uint32_t visibilityBatch = UINT32_MAX;
        uint32_t sortOrdinal = 0;
        size_t visibilityFirst = 0;

        const RendererParameterBlock *ParameterIdentity() const noexcept
        {
            return parameters ? parameters->get() : nullptr;
        }
    };
    std::vector<SortableDrawCall> m_eligibleScratch;
    // Only order survives a recording. The current DrawCall owners, buffer
    // leases, pose rows and upload tickets always come from this frame.
    struct OpaqueOrderEntry
    {
        size_t materialHash;
        VkBuffer vertex;
        VkBuffer index;
        int renderQueue;
        MeshIndexFormat format;
        bool alphaClip;
        uint32_t ordinal;
    };
    std::vector<OpaqueOrderEntry> m_opaqueOrder;
    std::vector<SortableDrawCall> m_opaqueOrderScratch;
    void SortOpaqueDraws(bool reuseOrder);
    std::vector<const RenderInstanceHistory::Pose *> m_previousMotionScratch;
    uint32_t PrepareMeshInstanceStream(const std::vector<SortableDrawCall> &eligibleDraws, bool needsInstanceAuxiliary,
                                       RenderInstanceHistory *motionHistory, uint64_t staticFilteredSequenceKey,
                                       uint64_t *uploadedBytes = nullptr);
    [[nodiscard]] bool PrepareMeshVisibility(VkSceneMeshVisibility &output, const std::vector<DrawCall> &draws,
                                             const RenderViewData &camera, const RenderInstanceHistory &history,
                                             bool frustumCulling, const RenderWorldFrame *worldOwner = nullptr,
                                             bool usesMotionHistory = true);
    std::shared_ptr<SceneMeshVisibilityProgram> m_meshVisibilityProgram;

    // Static renderer lists are immutable until SetDrawCalls activates a new
    // publication. Keep the expensive queue/material/buffer filter result so
    // stable cameras do not rebuild the same tens-of-thousands-entry list on
    // every frame. Small lists are intentionally left on the ordinary path.
    struct StaticFilteredListCache
    {
        uint64_t drawListActivation = 0;
        uint64_t materialPublicationGeneration = 0;
        int queueMin = 0;
        int queueMax = 0;
        ShaderCompileTarget target = ShaderCompileTarget::Forward;
        GraphMaterialFilter materialFilter = GraphMaterialFilter::All;
        RenderDrawSet drawSet = RenderDrawSet::Scene;
        std::string sortMode;
        std::string passTag;
        std::vector<SortableDrawCall> draws;
        uint64_t sequenceKey = 0;
        bool uniformBatch = false;
    };
    std::vector<StaticFilteredListCache> m_staticFilteredListCaches;
    uint64_t m_nextStaticFilteredSequenceKey = 1;

    // A render graph commonly submits the same static instance sequence to
    // several geometry passes in one frame. The first pass owns the SSBO
    // range; later passes may address that exact range directly. DrawCall
    // pointers are compared exactly and are valid only for one list activation.
    struct StaticInstanceRange
    {
        uint64_t drawListActivation = 0;
        uint64_t sequenceKey = 0;
        uint32_t frameIndex = 0;
        uint32_t firstInstance = 0;
        uint32_t instanceCount = 0;
        VkBuffer instanceBuffer = VK_NULL_HANDLE;
        VkBuffer skinInstanceBuffer = VK_NULL_HANDLE;
        VkBuffer instanceAuxBuffer = VK_NULL_HANDLE;
        uint64_t lastUsedFrame = 0;
    };
    uint64_t m_drawListActivation = 0;
    uint64_t m_staticInstanceRangeFrame = UINT64_MAX;
    std::vector<StaticInstanceRange> m_staticInstanceRanges;

    // Created on the first draw with an implicit material.
    std::shared_ptr<InxMaterial> m_cachedDefaultLit;

    struct ShadowDraw
    {
        const DrawCall *dc;
        // Backed by draw-list metadata leases for this recording.
        VkBuffer vertexBuf = VK_NULL_HANDLE;
        VkBuffer indexBuf = VK_NULL_HANDLE;
        VkPipeline shadowPipeline;
        const ShaderProgram *program = nullptr;
        VkDescriptorSet shadowMaterialDescSet = VK_NULL_HANDLE;
        AABB worldBounds; // Cached for per-cascade frustum culling
        MeshIndexFormat indexFormat = MeshIndexFormat::UInt32;
        rhi::SubmissionTicket vertexUpload{};
        rhi::SubmissionTicket indexUpload{};
        uint32_t sourceDrawIndex = 0;
        const RendererParameterBlock *parameterBlock = nullptr;
        bool alphaClip = false;
        bool rigidGeometry = false;
    };
    std::vector<ShadowDraw> m_shadowDrawScratch;
    std::vector<rhi::ResourceIndex> m_shadowBindlessIndicesScratch;
    std::vector<uint32_t> m_shadowViewVisible; ///< Per-view visible indices into m_shadowDrawScratch
    std::vector<uint32_t> m_shadowAllVisible;  ///< Stable full sequence for dense static shadow views
    std::vector<uint32_t> m_shadowRunEnd;      ///< Exclusive end of the batch run starting at each scratch caster
    SceneShadowCasterGroups m_shadowCullGroups;
    uint64_t m_shadowScratchDrawListActivation = 0;
    uint64_t m_shadowScratchBufferIdentity = 0;
    uint64_t m_shadowScratchMaterialPublicationGeneration = 0;
    uint64_t m_shadowScratchPipelinePublicationGeneration = 0;
    VkFormat m_shadowScratchDepthFormat = VK_FORMAT_UNDEFINED;
    int m_shadowScratchQueueMin = 0;
    int m_shadowScratchQueueMax = 0;
    bool m_shadowScratchValid = false;
    bool m_shadowScratchStatic = false;
    bool m_shadowScratchImmutableOrDevicePose = false;
    bool m_shadowScratchUniformBatch = false;
    bool m_shadowScratchHasSkins = false;
    uint32_t m_shadowStaticCount = 0;

    struct ResolvedShadowMaterial
    {
        const ShaderProgram *program = nullptr;
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
    };
    std::unordered_map<uintptr_t, ResolvedShadowMaterial> m_resolvedShadowMaterialsScratch;

    // ========================================================================
    // Shadow Pipeline (lazy-initialized by DrawShadowCasters)
    // ========================================================================
    VkDeviceSize m_shadowUniformParametersOffset = 0;
    struct ShadowCameraResources
    {
        struct StaticShadowDrawState
        {
            uint64_t objectId = 0;
            uint32_t layerMask = 0;
            bool receivesShadows = true;
            bool hasDevicePose = false;
            uint32_t devicePoseElement = 0;
            uint32_t devicePoseFirstModel = 0;
            uint32_t devicePoseFirstBounds = 0;
            RenderPoseAllocations poseAllocations{};
            glm::mat4 worldMatrix{1.0f};
            AABB worldBounds;
            VkBuffer vertexBuffer = VK_NULL_HANDLE;
            VkBuffer indexBuffer = VK_NULL_HANDLE;
            MeshIndexFormat indexFormat = MeshIndexFormat::UInt32;
            VkPipeline pipeline = VK_NULL_HANDLE;
            VkDescriptorSet materialDescriptor = VK_NULL_HANDLE;
            uint32_t indexStart = 0;
            uint32_t indexCount = 0;
            int32_t vertexStart = 0;
        };

        struct StaticShadowViewCache
        {
            glm::mat4 viewProjection{1.0f};
            std::array<glm::vec4, lighting::MaxShadowCullingPlanes> cullingPlanes{};
            uint32_t cullingPlaneCount = 0;
            uint32_t cullingMask = 0;
            lighting::ShadowViewType type = lighting::ShadowViewType::DirectionalCascade;
            uint64_t generation = 0;
            std::vector<uint32_t> visibleIndices;
            bool fullSequence = false;
            bool valid = false;
        };

        struct StaticShadowSubmissionCache
        {
            std::vector<StaticShadowDrawState> draws;
            std::array<StaticShadowViewCache, lighting::MaxShadowViews> views;
            uint64_t drawListActivation = 0;
            uint64_t nextGeneration = 1;
            bool usesDescriptorPoseOffset = false;
            bool valid = false;
        };

        struct StreamFrame
        {
            struct StaticViewUpload
            {
                uint64_t visibilityGeneration = 0;
                uint32_t firstInstance = 0;
                uint32_t instanceCount = 0;
                VkBuffer instanceBuffer = VK_NULL_HANDLE;
                VkBuffer skinInstanceBuffer = VK_NULL_HANDLE;
                bool usesDescriptorPoseOffset = false;
                bool valid = false;
            };

            VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
            VkBuffer globalsBuffer = VK_NULL_HANDLE;
            std::unique_ptr<vk::VkBufferHandle> instanceBuffer;
            std::unique_ptr<vk::VkBufferHandle> skinInstanceBuffer;
            std::unique_ptr<vk::VkBufferHandle> skinPaletteBuffer;
            std::unique_ptr<vk::VkBufferHandle> auxiliaryBuffer;
            void *instanceMapped = nullptr;
            void *skinInstanceMapped = nullptr;
            void *skinPaletteMapped = nullptr;
            void *auxiliaryMapped = nullptr;
            size_t instanceCapacity = 0;
            size_t skinPaletteCapacity = 0;
            uint32_t instanceWriteOffset = 0;
            uint32_t skinPaletteWriteOffset = 0;
            uint64_t frameSerial = 0;
            std::unordered_map<const void *, GPUSkinInstanceData> skinPaletteCache;
            std::array<StaticViewUpload, lighting::MaxShadowViews> staticViewUploads;
        };

        std::vector<rhi::BindGroupHandle> bindGroups;
        std::vector<vk::DescriptorLease> descriptorLeases;
        std::vector<VkDescriptorSet> descriptorSets;
        std::vector<VkBuffer> uniformBuffers;
        std::vector<VmaAllocation> allocations;
        std::vector<void *> mappedPointers;
        std::vector<vk::DescriptorLease> streamDescriptorLeases;
        std::vector<StreamFrame> streamFrames;
        StaticShadowSubmissionCache staticSubmissionCache;
    };
    std::unordered_map<ShadowCameraResourceId, ShadowCameraResources> m_shadowCameraResources;
    ShadowCameraResourceId m_nextShadowCameraResourceId = 1;
    VkSampler m_shadowDepthSampler = VK_NULL_HANDLE;
    bool m_shadowPipelineReady = false;

    struct ShadowPipelineKey
    {
        ShaderProgramPublication program;
        VkCullModeFlags cullMode;
        VkFormat depthFormat;
        bool alphaClipEnabled = true;

        bool operator==(const ShadowPipelineKey &other) const noexcept
        {
            return program == other.program && cullMode == other.cullMode && depthFormat == other.depthFormat &&
                   alphaClipEnabled == other.alphaClipEnabled;
        }
    };
    struct ShadowPipelineKeyHash
    {
        size_t operator()(const ShadowPipelineKey &key) const noexcept
        {
            return std::hash<const ShaderProgram *>{}(key.program.get()) ^
                   std::hash<uint64_t>{}((static_cast<uint64_t>(key.depthFormat) << 32u) |
                                         (static_cast<uint64_t>(key.cullMode) << 1u) |
                                         (key.alphaClipEnabled ? 1ull : 0ull));
        }
    };
    struct ShadowPipelineEntry
    {
        VkPipeline pipeline = VK_NULL_HANDLE;
        vk::NativeGraphicsPipelinePreparation preparation;
    };
    std::unordered_map<ShadowPipelineKey, ShadowPipelineEntry, ShadowPipelineKeyHash> m_shadowPipelineCache;
    [[nodiscard]] ShaderProgramPublication
    ResolveMaterialShadowProgram(MaterialRenderData &forward, bool alphaClipEnabled, bool rigidGeometry = false);
    [[nodiscard]] bool PrepareMaterialShadowPipeline(const ShaderProgramPublication &program, MaterialCullMode cullMode,
                                                     VkFormat depthFormat, bool alphaClipEnabled);
    static void DiscardShadowPipelinePreparation(ShadowPipelineEntry &entry);

    uint64_t m_shaderHotReloadRetirementCount = 0;
    std::chrono::steady_clock::time_point m_nextPresentDeadline{};

    /// @brief Lazily create/recreate shadow pipeline resources.
    bool EnsureShadowPipeline(VkFormat depthFormat);
    bool EnsureShadowCameraResources(ShadowCameraResourceId resourceId);
    bool EnsureShadowCameraStreamCapacity(ShadowCameraResources &resources, uint32_t frameIndex, size_t instanceCount,
                                          size_t skinPaletteCount);
    void UpdateShadowCameraStreamDescriptor(ShadowCameraResources::StreamFrame &frame);
    void DestroyShadowCameraResources(ShadowCameraResources &resources) noexcept;
    /// @brief Create shadow depth sampler for shadow map sampling.
    bool CreateShadowDepthSampler();
    /// @brief Cleanup shadow pipeline resources.
    void CleanupShadowPipeline();

    // ========================================================================
    // Per-View Descriptor Set (set 1) — multi-camera shadow isolation
    // ========================================================================
    VkDescriptorSetLayout m_perViewDescSetLayout = VK_NULL_HANDLE;
    rhi::BindingLayoutHandle m_perViewBindingLayout;

    /// @brief Create per-view descriptor set layout and pool.
    bool CreatePerViewDescriptorResources();
    /// @brief Destroy per-view descriptor set layout and pool.
    void DestroyPerViewDescriptorResources();

    // ========================================================================
    // Frame-safe deferred deletion queue
    // ========================================================================
    GpuRetirementQueue m_deletionQueue;

    // Shared instance descriptors; camera globals live in each RenderView.
    VkDescriptorSetLayout m_globalsDescSetLayout = VK_NULL_HANDLE;
    rhi::BindingLayoutHandle m_globalsBindingLayout;
    std::vector<vk::DescriptorLease> m_globalsDescriptorLeases;

    EngineGlobalsUBO m_stagedGlobals{};

    /// @brief Create globals descriptor set layout, pool, and sets.
    bool CreateGlobalsDescriptorResources();
    /// @brief Destroy globals descriptor resources.
    void DestroyGlobalsDescriptorResources();

    // ========================================================================
    // Instance Buffer (set 2, binding 1) — per-frame instanced transforms
    // ========================================================================
    using InstanceStreams = vk::InstanceStreamStorage<vk::VkBufferHandle>;
    std::vector<InstanceStreams> m_instanceStreams;
    struct PoseGlobalsBinding
    {
        VkDescriptorSet base = VK_NULL_HANDLE;
        RenderPoseAllocations pose;
        const SceneMeshVisibilityFrame *instances = nullptr;
        VkDeviceSize modelsByteOffset = 0;
        vk::DescriptorLease lease;
    };
    std::vector<PoseGlobalsBinding> m_poseGlobalsBindings;
    std::unordered_set<const RenderPoseValue *> m_framePoseReads;
    std::unordered_set<std::string> m_reportedPosePrograms;
    std::unordered_set<std::string> m_reportedPoseTransparency;
    void CapturePoseRead(const std::shared_ptr<const RenderPoseValue> &value);
    void RetirePoseBindings();
    static constexpr size_t INSTANCE_BUFFER_INITIAL_CAPACITY = 256;

    static constexpr size_t SKIN_INSTANCE_BUFFER_INITIAL_CAPACITY = 256;
    static constexpr size_t SKIN_PALETTE_BUFFER_INITIAL_CAPACITY = 1024;
    static constexpr size_t INSTANCE_AUX_BUFFER_INITIAL_CAPACITY = 1;

    /// @brief Running write offset into the instance SSBO (reset per frame).
    uint32_t m_instanceWriteOffset = 0;
    uint32_t m_skinPaletteWriteOffset = 0;
    std::unordered_map<const void *, GPUSkinInstanceData> m_skinPaletteFrameCache;
    /// @brief Frame counter for detecting new frames and resetting offset.
    uint64_t m_lastInstanceFrame = UINT64_MAX;

    void RequireInstanceStreams(uint32_t frameIndex, const InstanceStreams::Counts &counts);
    void PublishGlobalsDescriptorRevision(uint32_t frameIndex, const InstanceStreams::Streams &previous,
                                          const InstanceStreams::Streams &streams);
    void ResetPerFrameGpuStreamOffsets();

  public:
    /// @brief Pre-allocate the exact upper bound of instance stream entries for the current frame and
    /// update their descriptor bindings. Must be called before command-buffer
    /// recording begins.
    void PreallocateInstances(size_t requiredInstances);

    // ========================================================================
    // rhi::RendererBackendHost overrides
    [[nodiscard]] rhi::BackendShaderPrograms &ShaderPrograms() noexcept override
    {
        return *this;
    }
    [[nodiscard]] rhi::BackendResidency &Residency() noexcept override
    {
        return *this;
    }
    [[nodiscard]] rhi::BackendEditorPreviews &EditorPreviews() noexcept override
    {
        return *this;
    }
    [[nodiscard]] rhi::BackendWindowPresentation &WindowPresentation() noexcept override
    {
        return *this;
    }
    [[nodiscard]] const rhi::BackendWindowPresentation &WindowPresentation() const noexcept override
    {
        return *this;
    }
    [[nodiscard]] rhi::BackendMaterialAssets &MaterialAssets() noexcept override
    {
        return *this;
    }
    [[nodiscard]] const rhi::BackendMaterialAssets &MaterialAssets() const noexcept override
    {
        return *this;
    }
    [[nodiscard]] rhi::BackendSceneExecution &SceneExecution() noexcept override
    {
        return *this;
    }
    [[nodiscard]] const rhi::BackendSceneExecution &SceneExecution() const noexcept override
    {
        return *this;
    }
    // ========================================================================
    [[nodiscard]] bool HasValidDevice() const noexcept override
    {
        return m_backend.Device().IsValid();
    }
    [[nodiscard]] rhi::DeviceId GetDeviceId() const noexcept override
    {
        return m_backend.Device().GetDeviceId();
    }
    [[nodiscard]] rhi::Device &GetRhiDevice() noexcept override
    {
        return m_backend.Device().GetRhiDevice();
    }
    [[nodiscard]] const rhi::Device &GetRhiDevice() const noexcept override
    {
        return m_backend.Device().GetRhiDevice();
    }
    [[nodiscard]] rhi::PixelFormat FindDepthFormat() const override;
    [[nodiscard]] rhi::PixelFormat FindSampledDepthFormat() const override;
    [[nodiscard]] uint32_t GetSupportedSceneTargetSampleCountMask(rhi::PixelFormat colorFormat,
                                                                  rhi::PixelFormat depthFormat) const override;
    [[nodiscard]] bool InitializeWindowPresentation(const std::function<bool()> &pumpStartup) override;
    [[nodiscard]] bool RecreateWindowPresentationSurface(InxView &view) override;
    void WaitDeviceIdle() override
    {
        m_backend.Device().WaitIdle();
    }
    void WaitDeviceIdleForShutdown() override
    {
        m_backend.Device().WaitIdleForShutdown();
    }
    [[nodiscard]] uint64_t GetDeviceWaitIdleCount() const noexcept override
    {
        return m_backend.Device().GetWaitIdleCount();
    }
    [[nodiscard]] rhi::SubmissionSerial GetLastReservedCompletionEpoch() const noexcept override
    {
        return m_backend.Queues().GetLastReservedCompletionEpoch();
    }
    void WatchWorkCompletion(rhi::SubmissionTicket ticket, std::shared_ptr<rhi::WorkCompletionReceipt> receipt) override
    {
        m_backend.Queues().WatchWorkCompletion(ticket, std::move(receipt));
    }
    void ObserveWorkCompletions(uint64_t opportunity) override
    {
        m_backend.Queues().ObserveWorkCompletions(opportunity);
    }
    bool WaitWorkCompletion(rhi::SubmissionTicket ticket, uint64_t timeoutNanoseconds) override
    {
        return m_backend.Queues().WaitWorkCompletion(ticket, timeoutNanoseconds);
    }
    [[nodiscard]] rhi::SampleCount GetMaterialSampleCount() const noexcept override;
    [[nodiscard]] bool CommitMaterialPipelineGeneration(rhi::SampleCount newSampleCount) override;
    [[nodiscard]] rhi::MaterialTextureResolution ResolveMaterialTexture(const std::string &textureGuid,
                                                                        const std::string &bindingName,
                                                                        const MaterialTextureSampler *sampler = nullptr,
                                                                        bool waitForPreparation = false) override;
    [[nodiscard]] rhi::MaterialTextureResolution
    ResolveBuiltinUITexture(const std::string &builtinKey, const MaterialTextureSampler *sampler = nullptr) override;
    [[nodiscard]] rhi::MaterialTextureResolution ResolveVectorFieldTexture(const std::string &textureGuid,
                                                                           bool linearFiltering, bool repeat,
                                                                           bool waitForPreparation = false) override;
    [[nodiscard]] rhi::BackendTransferResidencyStats GetTransferResidencyStats() const noexcept override;
    [[nodiscard]] uint32_t
    AppendPersistentTextureInitializations(rhi::FrameSubmissionHost &submission, InxGUI &gui,
                                           const std::vector<SceneRenderGraph *> &graphs) override;
    [[nodiscard]] uint32_t
    AppendScreenPreserveCopy(rhi::FrameSubmissionHost &submission, rhi::RenderViewId outputId,
                             const std::shared_ptr<const rhi::RenderTextureGeneration> &source,
                             const std::shared_ptr<const rhi::RenderTextureGeneration> &destination,
                             const std::vector<uint32_t> &dependencies, bool preserveColor,
                             bool preserveDepth) override;
    void InitializeSceneRenderTargetAttachments(const rhi::RenderTextureGeneration &attachments,
                                                const rhi::RenderTextureGeneration &outlineAttachments) override;
    [[nodiscard]] uint64_t RegisterImGuiSceneTargetTexture(const rhi::TextureGpuView &color) override;
    void SetImGuiSceneTargetLinearColor(uint64_t textureId, bool linear) override;
    void UnregisterImGuiSceneTargetTexture(uint64_t textureId) override;
    [[nodiscard]] std::shared_ptr<rhi::TextureReadbackTicket>
    BeginSceneTargetReadback(const SceneRenderTarget &target, rhi::TextureReadbackOutput output) override;
    [[nodiscard]] bool InitializeScreenUIRenderer(InxScreenUIRenderer &renderer, rhi::PixelFormat colorFormat,
                                                  rhi::PixelFormat depthFormat, rhi::SampleCount samples) override;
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
        const particle::GpuParticleGraphicsPrograms &graphicsPrograms) override;
    void RecordScenePickingDraws(rhi::CommandRecordingHandle command, uint32_t width, uint32_t height,
                                 rhi::TextureHandle colorTexture, rhi::TextureViewHandle colorView,
                                 bool &colorInitialized, rhi::TextureHandle depthTexture,
                                 rhi::TextureViewHandle depthView, rhi::PixelFormat depthFormat, bool &depthInitialized,
                                 rhi::BufferHandle readbackBuffer, uint32_t pixelX, uint32_t pixelY,
                                 SceneRenderGraph &sceneGraph, const glm::mat4 &viewMatrix,
                                 particle::ParticleGpuDrawRegistry *particleRegistry) override;
    void AppendBackendFrameProfileSummary(std::ostream &oss) override;
    void ResetBackendFrameProfileSummary() override;
};

} // namespace infernux
