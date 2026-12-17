/**
 * @file InxVkCoreModular.cpp
 * @brief Implementation of the modular Vulkan core — init, lifecycle, texture/shader, internal
 *
 * Drawing methods → VkCoreDraw.cpp
 * Material/lighting/accessors → VkCoreMaterial.cpp
 */

#include "InxVkCoreModular.h"
#include "FullscreenRenderer.h"
#include "InxError.h"
#include "ProfileConfig.h"
#include "SceneDepthResolver.h"
#include "SceneRenderGraphBackend.h"
#include "SceneRenderTarget.h"
#include "gui/GPUMaterialPreview.h"
#include "gui/GPUMeshPreview.h"
#include "gui/backend/ImGuiTextureOwnership.h"
#include "lighting/ForwardPlusLightGrid.h"
#include "particle/ParticleRenderGraph.h"
#include "raytracing/RayWorldGeometry.h"
#include "raytracing/RayWorldMaterials.h"
#include "vk/GpuPassTiming.h"
#include "vk/RhiVulkanTypes.h"
#include "vk/VulkanGraphBindings.h"
#include <backends/imgui_impl_vulkan.h>
#include <function/renderer/MsaaPolicy.h>
#include <function/renderer/RhiRenderGraph.h>
#include <function/renderer/gui/InxGUI.h>
#include <function/renderer/gui/InxScreenUIRenderer.h>
#include <function/renderer/gui/UIMaterialTextureResolver.h>
#include <function/renderer/particle/ParticleGpuDrawRegistry.h>
#include <function/renderer/particle/ParticleGpuSystemManager.h>
#include <function/renderer/shader/BuiltinSceneProgram.h>
#include <function/renderer/vk/VkRenderUtils.h>
#include <ostream>
#include <platform/window/InxView.h>

#include <function/renderer/vk/runtime/shader/ShaderProgram.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxMaterial/InxMaterial.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <SDL3/SDL_vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace infernux
{

// ============================================================================
// Constructor / Destructor
// ============================================================================

InxVkCoreModular::InxVkCoreModular(vk::VulkanBackendContext &backend, int maxFrameInFlight)
    : m_backend(backend), m_maxFramesInFlight(static_cast<uint32_t>(maxFrameInFlight))
{
    m_deletionQueue.BindSerialSource([this] { return m_backend.Queues().GetLastReservedCompletionEpoch(); });
}

std::shared_ptr<const SceneDepthResolveProgram> InxVkCoreModular::TryGetSceneDepthResolveProgram()
{
    return m_sceneDepthPrograms.TryAcquire(GetDeviceContext().GetRhiDevice(),
                                           [] { return LoadBuiltinSceneProgram(BuiltinSceneProgram::DepthResolve); });
}

std::shared_ptr<const SceneHiZProgram> InxVkCoreModular::TryGetSceneHiZProgram()
{
    return m_sceneHiZPrograms.TryAcquire(GetDeviceContext().GetRhiDevice(),
                                         [] { return LoadBuiltinSceneProgram(BuiltinSceneProgram::HiZPyramid); });
}

std::shared_ptr<const lighting::ForwardPlusGridPipeline> InxVkCoreModular::TryGetForwardPlusGridProgram()
{
    if (!m_forwardPlusProgram) {
        m_forwardPlusProgram = lighting::ForwardPlusLightGrid::CreateProgram(
            GetDeviceContext().GetRhiDevice(), LoadBuiltinSceneProgram(BuiltinSceneProgram::ForwardPlusGrid));
    }
    if (!lighting::ForwardPlusLightGrid::TryPublishProgram(*m_forwardPlusProgram))
        return {};
    return m_forwardPlusProgram;
}

raytracing::RayWorldGeometry &InxVkCoreModular::GetWorldRayGeometry()
{
    if (!m_worldRayGeometry) {
        if (!m_frameWorkOwner)
            throw std::logic_error("World ray geometry requires a frame work owner");
        m_worldRayGeometry = std::make_unique<raytracing::RayWorldGeometry>(
            *m_frameWorkOwner, GetDeviceContext().GetRhiDevice(), PrepareComputeQueue());
    }
    return *m_worldRayGeometry;
}

InxVkCoreModular::~InxVkCoreModular()
{
    WaitForPresentation();
    m_worldRayMaterials.reset();
    m_rayPlaceholderUploads = {};
    m_worldRayGeometry.reset();
    // Renderer construction precedes SDL/Vulkan startup.  If window creation
    // fails, this object is still destroyed even though no Vulkan instance or
    // device ever existed.  The normal teardown below assumes initialized
    // renderer subsystems, so leave the default-constructed RAII members to
    // perform their null-handle cleanup in that partial-startup state.
    if (m_backend.Device().GetInstance() == VK_NULL_HANDLE && !m_backend.Device().IsValid()) {
        return;
    }

    if (m_backend.Device().IsValid() && !m_shuttingDown) {
        m_backend.Device().WaitIdleForShutdown();
    }
    // Async preview submissions retain transient buffers and cloned materials.
    // Release those leases while every renderer subsystem and the device are
    // still alive, then destroy both previewers in the controlled order below.
    m_resourceManager.DrainAsyncGraphicsSubmissions();

    // Draw-list metadata owns stable mesh-buffer leases. Release those leases
    // before clearing the residency maps and before the Vulkan allocator dies.
    ReleaseActiveDrawLists();

    // Pass-resolution entries retain immutable ShaderProgram publications.
    // Drop those external owners before MaterialPipelineManager shuts down its
    // program cache; otherwise their Vulkan layouts/modules can outlive the
    // device and be destroyed by member teardown with an invalid VkDevice.
    ReleaseMaterialPassResolutionCache();

    // Immutable view programs outlive scenes, but never their Vulkan device
    // or the canonical per-view/global descriptor layouts owned by this core.
    m_fullscreenPipelines.reset();
    m_sceneDepthPrograms.Reset();
    m_sceneHiZPrograms.Reset();
    m_forwardPlusProgram.reset();

    // Flush all deferred deletions before tearing down subsystems
    m_deletionQueue.FlushAll();

    if (m_materialPipelineManagerInitialized) {
        m_materialPipelineManager.Shutdown(m_shuttingDown);
        m_materialPipelineManagerInitialized = false;
    }

    // Cleanup shaders via VkShaderCache → VkPipelineManager.DestroyShaderModule
    // which also removes handles from tracking, preventing double-free.
    m_shaderCache.DestroyModules(m_pipelineManager);

    // During shutdown the device is already idle (drained once by ~InxRenderer).
    // Tell RAII members to skip their own vkDeviceWaitIdle calls.
    if (m_shuttingDown) {
        m_resourceManager.SetSkipWaitIdle(true);
        m_pipelineManager.SetSkipWaitIdle(true);
        m_backend.Presentation().SetSkipWaitIdle(true);
    }

    // Cleanup shadow pipeline resources before general cleanup
    CleanupShadowPipeline();

    // Cleanup per-view descriptor resources (multi-camera shadow)
    DestroyPerViewDescriptorResources();

    // Cleanup engine globals descriptor resources
    DestroyGlobalsDescriptorResources();

    // The shadow/view cleanup above may enqueue resources after the initial
    // shutdown drain. The device is idle here, so release them before their
    // resource manager and allocator disappear.
    m_deletionQueue.FlushAll();

    // Explicit destruction in controlled order (avoids double-free from
    // RAII reverse-declaration order when handles are shared across systems).
    m_perObjectBuffers.clear();
    m_residentVertexObjects.clear();
    m_sharedMeshBuffers.clear();
    m_pendingSharedMeshBuffers.clear();
    m_runtimeMeshUploads.clear();
    m_assetMeshViewKeys.clear();
    m_pendingTextureAssetLoads.clear();
    m_failedTextureUploads.clear();
    m_pendingTextureUploads.clear();

    // Preview renderers are texture/material publication consumers. Destroy
    // them before the residency cache so no TextureGpuView can outlive the RHI
    // device through a preview-owned descriptor or asynchronous readback.
    m_gpuMeshPreview.reset();
    m_gpuAnimationPreview.reset();
    m_gpuMaterialPreview.reset();
    // ShaderProgram keeps the table layout as a device-global ABI object. Drop
    // that reference before destroying the table's VkDescriptorSetLayout.
    ShaderProgram::SetBindlessTextureEnabled(false);
    ShaderProgram::SetBindlessTextureDescSetLayout(VK_NULL_HANDLE);
    // Instance/surface creation and logical-device creation can fail before
    // the RHI exists. All earlier stages still need their normal RAII cleanup.
    if (m_backend.Device().HasRhiDevice())
        m_backend.Device().GetRhiDevice().ClearBindlessTextureTable();
    m_bindlessTextureTable.DestroyAfterDeviceIdle();
    m_textureCache.Clear();
    m_shaderCache.Clear();

    m_meshVisibilityProgram.reset();
    m_materialUbo.reset();
    m_materialUboMapped = nullptr;

    m_gpuTimestampQueries.Destroy();
    ReleasePresentationGraphs();
    m_backend.ReleasePresentation();
    m_submissionExecutor.Destroy();
    m_resourceManager.Destroy();
    m_asyncTransferContext.Destroy();

    // RenderGraph::Destroy() and MaterialPipelineManager::Shutdown()
    // already destroyed render passes, layouts, and descriptor set
    // layouts that VkPipelineManager may have tracked. Keep pipeline
    // tracking alive so any leftovers still get reclaimed here.
    m_pipelineManager.ClearTrackedNonPipelineResources();
    m_pipelineManager.Destroy();

    // Some shutdown paths defer frees into the submission retirement queue. Flush one
    // final time after all subsystems have torn down but before destroying the
    // allocator/device.
    m_deletionQueue.FlushAll();

    // The Engine-owned backend outlives all rendering consumers and performs
    // the final compute/descriptor/resource retirement before device teardown.
}

// ============================================================================
// Initialization
// ============================================================================

rhi::ComputeQueue &InxVkCoreModular::PrepareComputeQueue()
{
    return m_backend.Compute();
}

bool InxVkCoreModular::PrepareSurface()
{
    // The RHI backend owns instance, surface and device creation. The renderer
    // host only verifies the device it was handed and prepares renderer state.
    if (!m_backend.Device().IsValid() || m_backend.Device().GetSurface() == VK_NULL_HANDLE) {
        INXLOG_ERROR("Renderer host requires an initialized backend device and surface");
        return false;
    }
    auto &rhiDevice = m_backend.Device().GetRhiDevice();
    if (!m_submissionExecutor.Initialize(m_backend.Device(), m_backend.Queues(), m_maxFramesInFlight)) {
        INXLOG_ERROR("Failed to initialize Vulkan submission executor");
        return false;
    }
    // Now that device is ready, initialize resource manager
    if (!m_resourceManager.Initialize(m_backend.Device(), &m_backend.Queues())) {
        INXLOG_ERROR("Failed to initialize resource manager");
        return false;
    }

    // Shader assets are imported as soon as InxRenderer::Init returns, before
    // PreparePipeline runs. Finalize the material texture ABI here, using the
    // actual table allocation result rather than physical-device capability.
    // This makes the first shader compilation bounded when table creation or
    // descriptor allocation fails, even on an otherwise capable device.
    m_textureCache.CreateDefaultWhiteTexture("white", m_resourceManager);
    if (auto fallbackSlot = m_textureCache.Find("white")) {
        const auto fallback = fallbackSlot->Acquire();
        if (fallback &&
            m_bindlessTextureTable.Initialize(
                GetDevice(), rhiDevice.GetDescriptorManager(), rhiDevice.GetVulkanFeatures(),
                rhiDevice.GetVulkanFeatures().descriptorLimits, rhiDevice.Resolve(fallback->GetView()),
                rhiDevice.Resolve(fallback->GetSampler()), std::static_pointer_cast<const void>(fallback))) {
            const auto stats = m_bindlessTextureTable.GetStats();
            INXLOG_INFO("Bindless texture table initialized: capacity=", stats.capacity);
        } else {
            INXLOG_WARN("Bindless texture table unavailable; using bounded material descriptors");
        }
    } else {
        INXLOG_WARN("Bindless texture table unavailable: default white texture publication is missing");
    }

    const bool bindlessTextureABI = vk::VulkanBindlessTextureTable::CanUseShaderABI(rhiDevice.GetVulkanFeatures(),
                                                                                    m_bindlessTextureTable.IsReady());
    if (bindlessTextureABI &&
        !rhiDevice.ConfigureBindlessTextureTable(
            m_bindlessTextureTable.GetLayout(), m_bindlessTextureTable.GetSet(),
            [this, &rhiDevice](const std::shared_ptr<const rhi::TextureGpuView> &view) {
                if (!view)
                    return rhi::ResourceIndex{};
                return m_bindlessTextureTable.PublishTextureView(view, rhiDevice.Resolve(view->GetView()),
                                                                 rhiDevice.Resolve(view->GetSampler()));
            },
            [this](const rhi::ResourceIndex *resources, size_t count, rhi::SubmissionSerial serial) {
                m_bindlessTextureTable.MarkUsed(resources, count, serial);
            })) {
        INXLOG_ERROR("Bindless texture table could not publish its RHI binding; using bounded material descriptors");
    }
    const bool bindlessRhiReady = rhiDevice.GetBindlessTextureTableBinding().IsValid();
    ShaderProgram::SetBindlessTextureDescSetLayout(
        bindlessRhiReady ? rhiDevice.Resolve(rhiDevice.GetBindlessTextureTableBinding().layout) : VK_NULL_HANDLE);
    ShaderProgram::SetBindlessTextureEnabled(bindlessTextureABI && bindlessRhiReady);

    // Initialize the async-transfer context. On GPUs without a dedicated
    // transfer queue this aliases to the graphics queue and behaves like
    // a pooled-fence fast path; on GPUs with one (most discrete cards) it
    // unlocks truly parallel asset uploads. Both cases use this one upload
    // service; failing to create it is a renderer initialization failure.
    const bool dedicatedUpload =
        m_backend.Device().IsTimelineSemaphoreEnabled() && m_backend.Device().HasDedicatedTransferQueue();
    if (m_asyncTransferContext.Initialize(m_backend.Device().GetDevice(), m_backend.Queues(),
                                          dedicatedUpload ? rhi::QueueRole::Transfer : rhi::QueueRole::Graphics)) {
        // Plug the async context into the resource manager so non-mipmap
        // texture uploads route through the dedicated DMA queue. Mipmap
        // generation still uses the graphics queue because
        // vkCmdBlitImage is not legal on transfer-only queues.
        m_resourceManager.SetAsyncTransferContext(&m_asyncTransferContext);
    } else {
        INXLOG_ERROR("Required GPU upload context initialization failed");
        return false;
    }

    // Initialize pipeline manager
    m_pipelineManager.Initialize(m_backend.Device());

    // Initialize render graph
    if (!m_gpuTimestampQueries.Initialize(m_backend.Device(), m_maxFramesInFlight)) {
        INXLOG_WARN("GPU timestamp queries are unavailable on this device");
    }

    // Get extent from surface capabilities
    auto swapchainSupport = m_backend.Device().QuerySwapchainSupport();
    uint32_t width = swapchainSupport.capabilities.currentExtent.width;
    uint32_t height = swapchainSupport.capabilities.currentExtent.height;

    if (width == std::numeric_limits<uint32_t>::max() || height == std::numeric_limits<uint32_t>::max() || width == 0 ||
        height == 0) {
        width = (m_windowWidth > 0) ? m_windowWidth : swapchainSupport.capabilities.minImageExtent.width;
        height = (m_windowHeight > 0) ? m_windowHeight : swapchainSupport.capabilities.minImageExtent.height;

        width = std::clamp(width, swapchainSupport.capabilities.minImageExtent.width,
                           swapchainSupport.capabilities.maxImageExtent.width);
        height = std::clamp(height, swapchainSupport.capabilities.minImageExtent.height,
                            swapchainSupport.capabilities.maxImageExtent.height);
    }

    // Create swapchain
    if (!m_backend.Presentation().Create(m_backend.Device(), width, height)) {
        INXLOG_ERROR("Failed to create swapchain");
        return false;
    }
    if (m_presentationView.id == rhi::InvalidRenderViewId)
        m_presentationView.id = rhi::AllocateRenderViewId();
    m_presentationView.device = m_backend.Device().GetDeviceId();
    m_presentationView.kind = rhi::RenderViewKind::Presentation;
    m_presentationView.output = rhi::RenderOutputKind::PresentationImage;
    // Create queries the surface again. Startup maximize/DPI changes can make
    // the earlier capabilities stale; publish the generation actually created.
    const VkExtent2D createdExtent = m_backend.Presentation().GetExtent();
    INXLOG_DIAGNOSTIC("INFERNUX_PRESENTATION_GEOMETRY requested=", width, "x", height,
                      " swapchain=", createdExtent.width, "x", createdExtent.height);
    m_presentationView.width = createdExtent.width;
    m_presentationView.height = createdExtent.height;
    m_presentationView.colorFormat = rhi::FromVkFormat(m_backend.Presentation().GetImageFormat());
    m_presentationView.samples = rhi::SampleCount::One;
    ++m_presentationView.revision;

    // Create uniform buffers
    CreateUniformBuffers();

    m_framebufferResized = false;
    return true;
}

bool InxVkCoreModular::CreatePresentationResources()
{
    if (!m_backend.Device().IsValid() || m_backend.Device().GetSurface() == VK_NULL_HANDLE)
        return false;

    const auto support = m_backend.Device().QuerySwapchainSupport();
    uint32_t width = support.capabilities.currentExtent.width;
    uint32_t height = support.capabilities.currentExtent.height;
    if (width == std::numeric_limits<uint32_t>::max() || height == std::numeric_limits<uint32_t>::max() || width == 0 ||
        height == 0) {
        width = m_windowWidth;
        height = m_windowHeight;
    }
    if (width == 0 || height == 0 || !m_backend.Presentation().Create(m_backend.Device(), width, height)) {
        INXLOG_WARN("Presentation surface has no usable swapchain yet; recreation will be retried");
        return false;
    }

    const VkExtent2D extent = m_backend.Presentation().GetExtent();
    m_presentationView.width = extent.width;
    m_presentationView.height = extent.height;
    m_presentationView.colorFormat = rhi::FromVkFormat(m_backend.Presentation().GetImageFormat());
    ++m_presentationView.revision;
    m_framebufferResized = false;
    INXLOG_INFO("Presentation surface ready: ", extent.width, "x", extent.height);
    return true;
}

void InxVkCoreModular::SuspendPresentationResources()
{
    if (!m_backend.Device().IsValid() || m_backend.Device().GetSurface() == VK_NULL_HANDLE)
        return;
    WaitForPresentation();
    m_presentJob = {};
    // SurfaceView destruction is a hard ownership boundary. Finish every
    // command that can reference a presentation image before releasing any
    // swapchain, framebuffer, or VkSurfaceKHR object. The resume path creates
    // one entirely new generation; no old image or semaphore is retried.
    auto &presentation = m_backend.Presentation();
    if (presentation.GetSwapchain() != VK_NULL_HANDLE)
        m_backend.Device().WaitIdle();
    ReleaseMaterialPassResolutionCache();
    ReleasePresentationGraphs();
    presentation.SetSkipWaitIdle(true);
    presentation.Destroy();
    presentation.SetSkipWaitIdle(false);
    m_backend.Device().SetExternalSurface(VK_NULL_HANDLE);
}

void InxVkCoreModular::SuspendPresentationSurface()
{
    if (!m_backend.Device().IsValid() || m_backend.Device().GetSurface() == VK_NULL_HANDLE)
        return;
    SuspendPresentationResources();
    m_backend.ReleaseWindowSurface();
}

void InxVkCoreModular::PreparePipeline()
{
    // Create default flat normal texture (0.5, 0.5, 1.0 = tangent-space (0,0,1))
    m_textureCache.CreateSolidColorTexture("_default_normal", 128, 128, 255, 255, m_resourceManager);
    m_textureCache.CreateSolidColorTexture("_default_black", 0, 0, 0, 255, m_resourceManager);

    // Register the canonical per-view ABI before any ShaderProgram creates a
    // pipeline layout. Descriptor sets are allocated later, after the default
    // textures needed to initialize their shadow binding already exist.
    if (!CreatePerViewDescriptorResources())
        throw std::runtime_error("Failed to create per-view descriptor resources");

    // Initialize material system (default material + pipelines).
    InitializeMaterialSystem();

    // Create shadow depth sampler eagerly so that it is available when
    // RefreshPerViewShadowDescriptor runs (before the first DrawShadowCasters).
    if (m_shadowDepthSampler == VK_NULL_HANDLE) {
        CreateShadowDepthSampler();
    }
}

// ============================================================================
// Texture Management (delegates to VkTextureCache)
// ============================================================================

void InxVkCoreModular::CreateDefaultWhiteTexture(std::string name)
{
    m_textureCache.CreateDefaultWhiteTexture(name, m_resourceManager);
}

// ============================================================================
// Shader and Pipeline Management (delegates to VkShaderCache)
// ============================================================================

void InxVkCoreModular::LoadShader(const char *name, const std::vector<char> &spirvCode, const char *type)
{
    m_shaderCache.LoadShader(name, spirvCode, type, m_pipelineManager);
}

bool InxVkCoreModular::EnsureShaderAvailable(const std::string &name, const std::string &type)
{
    if (HasShader(name, type))
        return true;
    if (!m_shaderAssetResolver || !m_shaderAssetResolver(name, type))
        return false;
    return HasShader(name, type);
}

uint64_t InxVkCoreModular::GetShaderCodeFingerprint(const std::string &name, const std::string &type) const
{
    return m_shaderCache.GetCodeFingerprint(name, type);
}

bool InxVkCoreModular::PublishShaderProgramArtifact(const ShaderProgramArtifact &artifact)
{
    return PublishPreparedShaderProgramArtifact(artifact, nullptr);
}

bool InxVkCoreModular::PublishPreparedShaderProgramArtifact(const ShaderProgramArtifact &artifact,
                                                            const std::shared_ptr<void> &prepared)
{
    const auto publish =
        m_shaderCache.PublishPreparedProgramArtifact(artifact, std::static_pointer_cast<ShaderProgram>(prepared));
    if (!publish.accepted)
        return false;
    if (!publish.changed)
        return true;

    // An accepted source edit can make a previously rejected selection valid
    // without changing its stage IDs.
    m_rejectedGeometryMaterialPrograms.clear();

    if (!publish.replacedProgram && m_materialPipelineManagerInitialized)
        m_materialPipelineManager.InvalidateMaterialsUsingProgramPair(artifact.key.stages);

    if (publish.replacedProgram) {
        m_pendingUIProgramRelease.erase(*publish.replacedProgram);
        RetireShaderProgramArtifact(*publish.replacedProgram);
    }

    return true;
}

std::shared_ptr<void> InxVkCoreModular::PrepareShaderProgramOnWorker(const ShaderProgramArtifact &artifact) const
{
    return m_shaderCache.CreatePreparedForwardProgram(artifact);
}

bool InxVkCoreModular::PublishShaderProgramArtifacts(const std::vector<ShaderProgramArtifact> &artifacts)
{
    std::unordered_set<ShaderStagePair, ShaderStagePairHash> pairs;
    for (const auto &artifact : artifacts)
        if (!artifact.IsValid() || !pairs.insert(artifact.key.stages).second)
            return false;
    for (const auto &artifact : artifacts) {
        if (m_shaderCache.PrepareProgramArtifact(artifact))
            continue;
        for (const auto &candidate : artifacts)
            m_shaderCache.DiscardPreparedProgramArtifact(candidate.key);
        return false;
    }
    // All Forward modules exist before an active program changes. The commit
    // reuses those modules and performs the existing retirement protocol.
    for (const auto &artifact : artifacts)
        if (!PublishShaderProgramArtifact(artifact))
            throw std::logic_error("Prepared shader program rejected during batch commit");
    return true;
}

bool InxVkCoreModular::HasShaderProgramArtifact(const ShaderProgramKey &programKey) const
{
    const auto *artifact = m_shaderCache.FindProgramArtifact(programKey.stages);
    return artifact && artifact->key == programKey;
}

std::shared_ptr<const ShaderProgramArtifact>
InxVkCoreModular::ShareShaderProgramArtifact(const ShaderStagePair &stages) const
{
    return m_shaderCache.ShareProgramArtifact(stages);
}

bool InxVkCoreModular::ReleaseUIShaderProgramArtifact(const ShaderProgramKey &key)
{
    if (m_uiProgramOwners.find(key) != m_uiProgramOwners.end())
        return false;
    const auto current = m_shaderCache.ShareProgramArtifact(key.stages);
    if (!current || current->key != key) {
        m_pendingUIProgramRelease.erase(key);
        return false;
    }
    if (current->domain != ShaderProgramDomain::ScreenUI && current->domain != ShaderProgramDomain::WorldUI)
        return false;
    if (m_materialPipelineManagerInitialized && m_materialPipelineManager.HasMaterialProgramOwner(key)) {
        m_pendingUIProgramRelease.insert(key);
        return false;
    }
    m_pendingUIProgramRelease.erase(key);
    auto artifact = m_shaderCache.TakeUIProgramArtifact(key);
    if (!artifact)
        return false;
    auto programs = m_shaderCache.GetProgramCache().TakePrograms(key);
    for (auto &program : programs) {
        m_deletionQueue.Retire([retired = std::move(program)]() mutable { retired.reset(); });
        ++m_shaderHotReloadRetirementCount;
    }
    // The UI pipeline is retired by its renderer on the same submission serial.
    // Shader modules and the last CPU SPIR-V owner follow that serial too.
    m_deletionQueue.Retire([retired = std::move(artifact)]() mutable { retired.reset(); });
    return true;
}

void InxVkCoreModular::RetireShaderProgramArtifact(const ShaderProgramKey &key)
{
    if (m_materialPipelineManagerInitialized)
        m_materialPipelineManager.InvalidateMaterialsUsingProgramPair(key.stages);
    // Publication drops cache ownership. Submitted draws and UI generations
    // retain their immutable owners until the matching completion serial.
    const VkDevice device = GetDevice();
    for (auto it = m_shadowPipelineCache.begin(); it != m_shadowPipelineCache.end();) {
        if (it->first.program->GetProgramKey() != key) {
            ++it;
            continue;
        }
        DiscardShadowPipelinePreparation(it->second);
        const VkPipeline pipeline = it->second.pipeline;
        if (pipeline != VK_NULL_HANDLE)
            m_deletionQueue.Retire([device, pipeline] { vkDestroyPipeline(device, pipeline, nullptr); });
        ++m_shaderHotReloadRetirementCount;
        it = m_shadowPipelineCache.erase(it);
    }
    auto artifact = m_shaderCache.TakeProgramArtifact(key);
    auto programs = m_shaderCache.GetProgramCache().TakePrograms(key);
    for (auto &program : programs) {
        m_deletionQueue.Retire([retired = std::move(program)]() mutable { retired.reset(); });
        ++m_shaderHotReloadRetirementCount;
    }
    if (artifact)
        m_deletionQueue.Retire([retired = std::move(artifact)]() mutable { retired.reset(); });
}

void InxVkCoreModular::AcquireUIShaderProgramOwner(const ShaderProgramKey &key)
{
    if (!key.IsValid())
        throw std::invalid_argument("UI shader program owner requires a valid program key");
    ++m_uiProgramOwners[key];
    m_pendingUIProgramRelease.erase(key);
}

void InxVkCoreModular::ReleaseUIShaderProgramOwner(const ShaderProgramKey &key)
{
    const auto owner = m_uiProgramOwners.find(key);
    if (owner == m_uiProgramOwners.end())
        throw std::logic_error("UI shader program released without an owner");
    if (--owner->second != 0)
        return;
    m_uiProgramOwners.erase(owner);
    (void)ReleaseUIShaderProgramArtifact(key);
}

void InxVkCoreModular::SweepReleasedUIShaderProgramArtifacts()
{
    if (m_pendingUIProgramRelease.empty())
        return;
    const std::vector<ShaderProgramKey> pending(m_pendingUIProgramRelease.begin(), m_pendingUIProgramRelease.end());
    for (const auto &key : pending)
        (void)ReleaseUIShaderProgramArtifact(key);
}

const ShaderProgramArtifact *
InxVkCoreModular::ResolveShaderProgramArtifact(const std::shared_ptr<InxMaterial> &material,
                                               const ShaderStagePair &stages, ShaderProgramDomain expectedDomain)
{
    const auto *artifact = m_shaderCache.FindProgramArtifact(stages);
    if (!artifact && material && m_shaderProgramArtifactResolver) {
        m_shaderProgramArtifactResolver(material, expectedDomain);
        artifact = m_shaderCache.FindProgramArtifact(stages);
    }
    if (artifact && artifact->domain != expectedDomain)
        throw ShaderProgramDomainMismatch(expectedDomain, artifact->domain);
    return artifact;
}

void InxVkCoreModular::StoreShaderRenderMeta(const std::string &shaderId, const std::string &cullMode,
                                             const std::string &depthWrite, const std::string &depthTest,
                                             const std::string &blend, int queue, const std::string &passTag,
                                             const std::string &stencil, const std::string &alphaClip)
{
    m_shaderCache.StoreRenderMeta(shaderId, cullMode, depthWrite, depthTest, blend, queue, passTag, stencil, alphaClip);
}

void InxVkCoreModular::UnloadShader(const char *name)
{
    m_shaderCache.UnloadShader(name, m_pipelineManager);
}

bool InxVkCoreModular::HasShader(const std::string &name, const std::string &type) const
{
    return m_shaderCache.HasShader(name, type) ||
           (m_fullscreenPipelines && (type == "vertex" || type == "fragment") &&
            m_fullscreenPipelines->HasShader(name,
                                             type == "vertex" ? rhi::ShaderStage::Vertex : rhi::ShaderStage::Fragment));
}

void InxVkCoreModular::InvalidateShaderCache(const std::string &shaderId, const std::string &shaderType)
{
    if (shaderId.empty())
        throw std::invalid_argument("Shader cache invalidation requires a non-empty shader identifier");
    if (m_fullscreenPipelines)
        m_fullscreenPipelines->InvalidateShader(shaderId);
    // A source edit can change its declared domain without changing stage IDs.
    // Reconsider rejected geometry selections after the authoring publication.
    m_rejectedGeometryMaterialPrograms.clear();
    // Clear every CPU-visible raw ShaderProgram/pipeline handle before moving
    // the owning Vulkan objects into the frame-safe retirement queue.
    if (m_materialPipelineManagerInitialized) {
        m_materialPipelineManager.InvalidateMaterialsUsingShader(shaderId);
    }

    auto retiredPrograms = m_shaderCache.GetProgramCache().TakeProgramsContainingShader(shaderId);
    for (auto &program : retiredPrograms) {
        m_deletionQueue.Retire([retired = std::move(program)]() mutable { retired.reset(); });
        ++m_shaderHotReloadRetirementCount;
    }

    const VkDevice device = GetDevice();
    auto matchesShadowStage = [&](const std::string &stage) {
        return stage == shaderId || stage.rfind(shaderId + "/", 0) == 0;
    };
    for (auto it = m_shadowPipelineCache.begin(); it != m_shadowPipelineCache.end();) {
        const auto &stages = it->first.program->GetProgramKey().stages;
        if (!matchesShadowStage(stages.vertexKey) && !matchesShadowStage(stages.fragmentKey)) {
            ++it;
            continue;
        }
        DiscardShadowPipelinePreparation(it->second);
        const VkPipeline pipeline = it->second.pipeline;
        if (pipeline != VK_NULL_HANDLE)
            m_deletionQueue.Retire([device, pipeline] { vkDestroyPipeline(device, pipeline, nullptr); });
        ++m_shaderHotReloadRetirementCount;
        it = m_shadowPipelineCache.erase(it);
    }

    // Shader modules are only consumed during pipeline creation, so their
    // standalone cache entry can be destroyed immediately on the owner thread.
    m_shaderCache.UnloadShader(shaderId.c_str(), m_pipelineManager, shaderType);
}

void InxVkCoreModular::InvalidateTextureCache(const std::string &textureGuid)
{
    // GUID-only contract: cache keys and material texture properties are
    // GUID-based ("GUID::srgb::…"). Path→GUID resolution happens at the
    // engine boundary (Infernux::ReloadTexture / material setters), never here.
    if (textureGuid.empty()) {
        return;
    }

#ifndef NDEBUG
    // Catch contract violations early in debug builds: a path slipping in
    // means some caller skipped boundary normalization.
    if (textureGuid.find('/') != std::string::npos || textureGuid.find('\\') != std::string::npos) {
        INXLOG_WARN("InvalidateTextureCache: received a path-like identifier '", textureGuid,
                    "' — callers must resolve to a GUID first.");
    }
#endif

    m_pendingTextureAssetLoads.erase(textureGuid);
    for (auto failed = m_failedTextureUploads.begin(); failed != m_failedTextureUploads.end();) {
        if (failed->second.guid == textureGuid)
            failed = m_failedTextureUploads.erase(failed);
        else
            ++failed;
    }
    for (auto pending = m_pendingTextureUploads.begin(); pending != m_pendingTextureUploads.end();) {
        if (pending->second.guid == textureGuid)
            pending = m_pendingTextureUploads.erase(pending);
        else
            ++pending;
    }

    const uint64_t runtimeVersion = AssetRegistry::Instance().GetAssetVersion(textureGuid);
    const uint64_t requestedRevision =
        runtimeVersion == 0 || runtimeVersion == std::numeric_limits<uint64_t>::max() ? 0 : runtimeVersion + 1;
    // Preserve every resident variant as last-known-good. The stable slot tells
    // particle consumers to resolve the requested revision, while material
    // descriptors immediately enter their existing pending-refresh path.
    const size_t requestedSlots =
        requestedRevision == 0 ? 0 : m_textureCache.RequestAssetRevision(textureGuid, requestedRevision);
    const uint32_t refreshedMaterials =
        m_materialPipelineManagerInitialized ? m_materialPipelineManager.RefreshMaterialsUsingTexture(textureGuid) : 0;

    // INXLOG_INFO("Texture revision requested for GUID: ", textureGuid,
    //             " revision=", requestedRevision == 0 ? std::string("pending") : std::to_string(requestedRevision),
    //             " slots=", requestedSlots, " materials=", refreshedMaterials);
}

void InxVkCoreModular::RemoveMaterialPipeline(const std::string &materialName)
{
    if (m_materialPipelineManagerInitialized) {
        m_materialPipelineManager.RemoveRenderData(materialName);
    }
}

// ============================================================================
// Command Buffer Utilities
// ============================================================================

VkCommandBuffer InxVkCoreModular::BeginSingleTimeCommands()
{
    return m_resourceManager.BeginSingleTimeCommands();
}

void InxVkCoreModular::EndSingleTimeCommands(VkCommandBuffer commandBuffer)
{
    m_resourceManager.EndSingleTimeCommands(commandBuffer);
}

// ============================================================================
// Render Callbacks (RenderGraph-based)
// ============================================================================

void InxVkCoreModular::SetFrameComputeExecutor(std::function<void(VkCommandBuffer cmdBuf)> executor)
{
    m_frameComputeExecutor = std::move(executor);
}

void InxVkCoreModular::SetFrameComputeWorkPredicate(std::function<bool()> predicate)
{
    m_frameComputeWorkPredicate = std::move(predicate);
}

void InxVkCoreModular::SetFrameComputeSubmissionCallback(std::function<void(bool)> callback)
{
    m_frameComputeSubmissionCallback = std::move(callback);
}

void InxVkCoreModular::SetFrameAsyncComputeExecutors(std::function<bool(VkCommandBuffer)> simulation,
                                                     std::function<bool(VkCommandBuffer)> exportPhase,
                                                     std::function<bool()> ready, std::function<uint64_t()> generation,
                                                     std::function<bool()> partitionedReady)
{
    m_frameAsyncSimulationExecutor = std::move(simulation);
    m_frameAsyncExportExecutor = std::move(exportPhase);
    m_frameAsyncComputeReady = std::move(ready);
    m_framePartitionedComputeReady = partitionedReady ? std::move(partitionedReady) : m_frameAsyncComputeReady;
    m_frameAsyncComputeGeneration = std::move(generation);
    m_frameAsyncComputePrimed = false;
    m_frameAsyncComputePrimedGeneration = 0;
}

// ============================================================================
// Internal Methods
// ============================================================================

bool InxVkCoreModular::RefreshPresentationSize()
{
    if (m_windowWidth == 0 || m_windowHeight == 0 || m_presentationSurfaceLost)
        return false;
    // Probe display readiness before admitting work for the window. This does
    // not acquire an image or reserve its semaphore.
    switch (m_backend.Presentation().WaitForDisplaySlot(0)) {
    case vk::SwapchainResult::Success:
        break;
    case vk::SwapchainResult::SkipFrame:
        return false;
    case vk::SwapchainResult::NeedRecreate:
        m_framebufferResized = true;
        break;
    case vk::SwapchainResult::SurfaceLost:
        m_presentationSurfaceLost = true;
        return false;
    case vk::SwapchainResult::Error:
        throw std::runtime_error("Failed to observe the window presentation slot");
    }
    if (m_framebufferResized) {
        // OUT_OF_DATE is not guaranteed on resize: some presentation paths
        // keep accepting/scaling the old images (SUCCESS or SUBOPTIMAL).
        // Recreate before acquire, so no signalled acquire semaphore is left
        // unconsumed and no GUI frame is built against stale attachments.
        RecreateSwapchain();
    }
    return !m_framebufferResized;
}

void InxVkCoreModular::RecreateSwapchain()
{
    // Keep the request pending on a zero extent or a pre-retirement failure.
    // Only a successfully published generation may acknowledge the resize.
    m_framebufferResized = true;
    // Get new extent from surface capabilities
    auto swapchainSupport = m_backend.Device().QuerySwapchainSupport();
    uint32_t width = swapchainSupport.capabilities.currentExtent.width;
    uint32_t height = swapchainSupport.capabilities.currentExtent.height;

    if (width == std::numeric_limits<uint32_t>::max() || height == std::numeric_limits<uint32_t>::max()) {
        width = (m_windowWidth > 0) ? m_windowWidth : swapchainSupport.capabilities.minImageExtent.width;
        height = (m_windowHeight > 0) ? m_windowHeight : swapchainSupport.capabilities.minImageExtent.height;

        width = std::clamp(width, swapchainSupport.capabilities.minImageExtent.width,
                           swapchainSupport.capabilities.maxImageExtent.width);
        height = std::clamp(height, swapchainSupport.capabilities.minImageExtent.height,
                            swapchainSupport.capabilities.maxImageExtent.height);
    }

    // Handle special case (some window managers report invalid extents)
    if (width == 0 || height == 0) {
        // Cannot recreate, wait for valid extent
        return;
    }

    // Build the new generation before releasing old GUI aliases on success.
    // vkCreateSwapchainKHR itself retires the old chain, including on failure;
    // retaining its image-view storage is not permission to acquire it again.
    const bool recreated =
        m_backend.Presentation().Recreate(m_backend.Device(), m_backend.Queues(), width, height, [this]() {
            // The old render-graph generation is about to retire. Release pass
            // publications at the retirement boundary while their device and
            // material manager are still valid.
            ReleaseMaterialPassResolutionCache();
            ReleasePresentationGraphs();
        });
    if (!recreated) {
        if (!m_backend.Presentation().IsValid())
            throw std::runtime_error("Swapchain recreation failed after retiring the previous generation");
        return;
    }

    const VkExtent2D extent = m_backend.Presentation().GetExtent();
    m_presentationView.width = extent.width;
    m_presentationView.height = extent.height;
    m_presentationView.colorFormat = rhi::FromVkFormat(m_backend.Presentation().GetImageFormat());
    ++m_presentationView.revision;

    // Some surfaces publish their new extent after the SDL resize event.
    // Keep the request pending until the actual swapchain catches up.
    m_framebufferResized = extent.width != m_windowWidth || extent.height != m_windowHeight;
    INXLOG_DIAGNOSTIC("INFERNUX_PRESENTATION_RESIZED window=", m_windowWidth, "x", m_windowHeight,
                      " swapchain=", extent.width, "x", extent.height);
}

void InxVkCoreModular::ReleaseMaterialPassResolutionCache() noexcept
{
    m_materialPassResolutionCache.clear();
    m_materialPassResolutionCacheGeneration = 0;
}

void InxVkCoreModular::SetPresentMode(int mode)
{
    static constexpr VkPresentModeKHR kModes[] = {
        VK_PRESENT_MODE_IMMEDIATE_KHR,
        VK_PRESENT_MODE_MAILBOX_KHR,
        VK_PRESENT_MODE_FIFO_KHR,
        VK_PRESENT_MODE_FIFO_RELAXED_KHR,
    };
    if (mode < 0 || mode > 3)
        return;
    if (!m_backend.Presentation().SetPreferredPresentMode(kModes[mode])) {
        return;
    }
    // Project scripts can request this while a frame still owns acquired
    // images. Reconfigure at the next pre-acquire presentation boundary.
    m_framebufferResized = true;
}

void InxVkCoreModular::RecordGuiPresentation(VkCommandBuffer commandBuffer, uint32_t imageIndex)
{
    auto &device = m_backend.Device().GetRhiDevice();
    if (m_presentationGraphs.size() <= imageIndex)
        m_presentationGraphs.resize(static_cast<size_t>(imageIndex) + 1);
    auto &graph = m_presentationGraphs[imageIndex];
    if (!graph) {
        const auto &presentation = m_backend.Presentation();
        const auto texture =
            device.RegisterTexture(presentation.GetImage(imageIndex), presentation.GetImageDescription());
        const auto textureView = device.RegisterTextureView(presentation.GetImageView(imageIndex), texture);
        auto view = m_presentationView;
        view.color = textureView;
        const auto bytes = rhi::GetPixelFormatLayout(view.colorFormat).RowBytes(view.width) * view.height;
        auto image = std::make_shared<rhi::TextureResource>(device, texture, textureView, rhi::SamplerHandle{}, bytes,
                                                            view.colorFormat);
        auto description = std::make_shared<RenderGraphDescription>();
        description->name = "Presentation";
        description->outputTexture = "Backbuffer";
        auto &target = description->textures.emplace_back();
        target.name = description->outputTexture;
        target.role = GraphTextureRole::Camera;
        target.format = view.colorFormat;
        target.samples = 0;
        auto &gui = description->passes.emplace_back();
        gui.name = "GUI";
        gui.writeColors.emplace_back(0, target.name);
        gui.clearColor = true;
        gui.commands.emplace_back().type = GraphCommandType::DrawScreenUI;
        auto compiled = std::make_unique<RhiRenderGraph>(device, nullptr, m_sceneDepthPrograms);
        compiled->Apply(std::move(description), view, [&image](const GraphTextureDesc &) { return image; });
        graph = std::move(compiled);
    }

    vk::VulkanCommandEncoderContext context;
    const auto commands = device.MakeCommandEncoder(context, commandBuffer);
    graph->Record(commands, {}, {}, nullptr,
                  [&](const rhi::GraphicsCommandEncoder &, const GraphCommandDesc &, const rhi::RasterPassDescription &,
                      const MaterialPassPipelineDescriptor &, const rhi::TextureResource *,
                      const rhi::TextureResource *) {
                      if (m_guiRecorder)
                          m_guiRecorder(rhi::CommandRecordingHandle{commandBuffer});
                  });
}

void InxVkCoreModular::ReleasePresentationGraphs()
{
    m_presentationGraphs.clear();
}

void InxVkCoreModular::CreateUniformBuffers()
{
    // Default material UBO (binding 2) — single buffer, persistently mapped.
    // 256 bytes is a safe default for the fallback material UBO; per-material
    // UBOs use reflection-derived sizes via MaterialDescriptorManager.
    constexpr size_t materialUboSize = 256;
    m_materialUbo = m_resourceManager.CreateUniformBuffer(materialUboSize);
    m_materialUboMapped = nullptr;
    if (m_materialUbo) {
        m_materialUboMapped = m_materialUbo->Map();
        if (m_materialUboMapped) {
            std::memset(m_materialUboMapped, 0, materialUboSize);
        }
    }

    if (!CreateGlobalsDescriptorResources())
        throw std::runtime_error("Failed to create engine instance descriptors");
}

std::shared_ptr<rhi::TextureReadbackTicket> InxVkCoreModular::ConsumePresentationReadback()
{
    return std::exchange(m_presentationReadback, {});
}

std::string InxVkCoreModular::ConsumePresentationReadbackError()
{
    return std::exchange(m_presentationReadbackError, {});
}

bool InxVkCoreModular::RecordPresentationReadback(VkCommandBuffer commandBuffer, uint32_t imageIndex)
{
    m_presentationReadback.reset();
    m_presentationReadbackError.clear();

    if (!m_backend.Presentation().SupportsTransferSource()) {
        m_presentationReadbackError = "The Vulkan presentation surface does not support engine-side capture";
        return true;
    }

    try {
        const VkExtent2D extent = m_backend.Presentation().GetExtent();
        m_presentationReadback = m_resourceManager.RecordFrameImageReadback(
            commandBuffer, m_backend.Presentation().GetImage(imageIndex), VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            extent.width, extent.height, m_backend.Presentation().GetImageFormat(),
            m_backend.Queues().GetFrameCompletionEpoch(m_currentFrame), vk::ImageReadbackOutput::Mapped);
    } catch (const std::exception &exc) {
        m_presentationReadbackError = exc.what();
    }
    return true;
}

// ============================================================================
// Frame Synchronization & Deferred Deletion
// ============================================================================

bool InxVkCoreModular::TryPrepareCurrentFrame(uint64_t timeoutNanoseconds)
{
    if (m_frameFailure)
        std::rethrow_exception(m_frameFailure);
    const uint32_t frameSlot = GetCurrentFrameSlot();
    auto &queues = m_backend.Queues();
#if INFERNUX_FRAME_PROFILE
    const auto checkStarted = std::chrono::high_resolution_clock::now();
#endif
    const auto epoch = queues.GetFrameCompletionEpoch(frameSlot);
    PollFrameSlot(frameSlot, timeoutNanoseconds);
    const bool ready = epoch == rhi::InvalidSubmissionSerial || queues.IsCompletionEpochComplete(epoch);
    if (ready && epoch != rhi::InvalidSubmissionSerial)
        (void)queues.CompleteFrameSlot(frameSlot);
#if INFERNUX_FRAME_PROFILE
    m_drawSubMs[4] +=
        std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - checkStarted).count();
#endif
    return ready;
}

void InxVkCoreModular::PollFrameSlot(uint32_t slot, uint64_t timeoutNanoseconds)
{
    if (!m_backend.Queues().PollFrameCompletion(slot, timeoutNanoseconds))
        return;
    m_submissionExecutor.CompleteFrame(slot);
    if (const auto timings = m_gpuTimestampQueries.CollectCompletedFrame(slot)) {
#if INFERNUX_FRAME_PROFILE
        vk::VulkanGraphBindings::AccumulateGpuTimes(*timings);
#endif
        if (vk::gpu_pass_timing::Enabled()) {
            vk::gpu_pass_timing::Accumulate(*timings);
            vk::gpu_pass_timing::AccumulateFrameTrace(*timings, m_gpuTimestampQueries.Capabilities(),
                                                      m_backend.Device().GetDevice(),
                                                      m_backend.Queues().GetFrameCompletionEpoch(slot));
        }
    }
}

void InxVkCoreModular::CollectRetiredGpuResources()
{
    auto &queues = m_backend.Queues();
    for (uint32_t slot = 0; slot < static_cast<uint32_t>(m_maxFramesInFlight); ++slot)
        PollFrameSlot(slot);
    m_backend.CollectComputeResources();
    m_resourceManager.PollGpuUploads();
    m_resourceManager.PollAsyncGraphicsSubmissions();
    m_resourceManager.PollImageReadbacks();
    const auto completedEpoch = queues.GetCompletedCompletionEpoch();
    (void)m_bindlessTextureTable.Collect(completedEpoch);
    (void)m_deletionQueue.Collect(completedEpoch);
    if ((m_ensureFrameCounter & 63u) == 0u) {
        if (m_materialPipelineManagerInitialized) {
            (void)m_materialPipelineManager.GetDescriptorManager().CollectExpiredRendererDescriptorSets();
            (void)m_materialPipelineManager.CollectUnusedRenderData();
        }
        CollectUnusedMaterialTextureOwners();
    }
    (void)m_textureCache.TrimToBudget();
    (void)TrimMeshGpuBudget();
    auto &rhiDevice = m_backend.Device().GetRhiDevice();
    (void)rhiDevice.CollectDescriptorRetirements(completedEpoch);
    (void)rhiDevice.CollectResourceRetirements(completedEpoch);
}

void InxVkCoreModular::DrainRetiredGpuResources(uint64_t timeoutNanoseconds)
{
    if (m_materialPipelineManagerInitialized) {
        (void)m_materialPipelineManager.GetDescriptorManager().CollectExpiredRendererDescriptorSets();
        (void)m_materialPipelineManager.CollectUnusedRenderData();
    }
    CollectUnusedMaterialTextureOwners();

    auto &queues = m_backend.Queues();
    const rhi::DeviceId deviceId = GetDeviceId();
    for (const rhi::QueueRole role : {rhi::QueueRole::Transfer, rhi::QueueRole::Compute, rhi::QueueRole::Graphics}) {
        const auto snapshot = queues.GetSnapshot(role);
        if (snapshot.lastSubmitted > snapshot.completed) {
            (void)queues.WaitWorkCompletion({deviceId, role, snapshot.lastSubmitted}, timeoutNanoseconds);
        }
    }
    for (uint32_t slot = 0; slot < static_cast<uint32_t>(m_maxFramesInFlight); ++slot)
        PollFrameSlot(slot, timeoutNanoseconds);
    if (timeoutNanoseconds > 0 && m_resourceManager.GetPendingAsyncGraphicsSubmissionCount() > 0)
        m_resourceManager.DrainAsyncGraphicsSubmissions();
    CollectRetiredGpuResources();
}

void InxVkCoreModular::FlushRetiredGpuResources()
{
    m_deletionQueue.FlushAll();
    // Graph/runtime destructors Release() buffers and descriptor sets onto
    // serial-gated RHI queues. After vkDeviceWaitIdle those serials are
    // complete; collect them now so the next Play generation cannot reuse
    // handle slots or descriptor sets that still own the previous objects.
    const auto completed = (std::numeric_limits<rhi::SubmissionSerial>::max)();
    (void)m_bindlessTextureTable.Collect(completed);
    (void)m_backend.Device().GetRhiDevice().CollectDescriptorRetirements(completed);
    (void)m_backend.Device().GetRhiDevice().CollectResourceRetirements(completed);
}

void InxVkCoreModular::RetireGpuResource(std::function<void()> deleter)
{
    m_deletionQueue.Retire(std::move(deleter));
}

rhi::RenderTextureInitializations TakeGuiRenderTextureInitializations(InxGUI &gui);

namespace
{

template <typename HandleT = VkDescriptorSet> HandleT ToImGuiVkDescriptorSet(uint64_t id) noexcept
{
    if constexpr (std::is_pointer_v<HandleT>)
        return reinterpret_cast<HandleT>(static_cast<uintptr_t>(id));
    else
        return static_cast<HandleT>(id);
}

template <typename HandleT = VkDescriptorSet> uint64_t FromImGuiVkDescriptorSet(HandleT set) noexcept
{
    if constexpr (std::is_pointer_v<HandleT>)
        return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(set));
    else
        return static_cast<uint64_t>(set);
}

rhi::MaterialTextureResolution ToRhiMaterialTextureResolution(TextureResolveResult &&res)
{
    rhi::MaterialTextureStatus status = rhi::MaterialTextureStatus::Failed;
    if (res.status == TextureResolveStatus::Ready)
        status = rhi::MaterialTextureStatus::Ready;
    else if (res.status == TextureResolveStatus::Pending)
        status = rhi::MaterialTextureStatus::Pending;
    return {status, std::move(res.binding.gpuSlot), std::move(res.binding.gpuView), res.contentGeneration};
}

} // namespace

void InxVkCoreModular::SetFrameComputeExecutor(std::function<void(rhi::CommandRecordingHandle)> executor)
{
    if (!executor) {
        m_frameComputeExecutor = {};
        return;
    }
    m_frameComputeExecutor = [executor = std::move(executor)](VkCommandBuffer cmdBuf) {
        executor(rhi::CommandRecordingHandle{cmdBuf});
    };
}

void InxVkCoreModular::SetFrameAsyncComputeExecutors(std::function<bool(rhi::CommandRecordingHandle)> simulation,
                                                     std::function<bool(rhi::CommandRecordingHandle)> exportPhase,
                                                     std::function<bool()> ready, std::function<uint64_t()> generation,
                                                     std::function<bool()> partitionedReady)
{
    std::function<bool(VkCommandBuffer)> vkSim;
    if (simulation) {
        vkSim = [simulation = std::move(simulation)](VkCommandBuffer cmd) {
            return simulation(rhi::CommandRecordingHandle{cmd});
        };
    }
    std::function<bool(VkCommandBuffer)> vkExport;
    if (exportPhase) {
        vkExport = [exportPhase = std::move(exportPhase)](VkCommandBuffer cmd) {
            return exportPhase(rhi::CommandRecordingHandle{cmd});
        };
    }
    SetFrameAsyncComputeExecutors(std::move(vkSim), std::move(vkExport), std::move(ready), std::move(generation),
                                  std::move(partitionedReady));
}

void InxVkCoreModular::SetGuiCommandRecorder(std::function<void(rhi::CommandRecordingHandle)> callback)
{
    m_guiRecorder = std::move(callback);
}

rhi::PixelFormat InxVkCoreModular::FindDepthFormat() const
{
    return rhi::FromVkFormat(m_backend.Device().FindDepthFormat());
}

rhi::PixelFormat InxVkCoreModular::FindSampledDepthFormat() const
{
    return rhi::FromVkFormat(m_backend.Device().FindSampledDepthFormat());
}

uint32_t InxVkCoreModular::GetSupportedSceneTargetSampleCountMask(rhi::PixelFormat colorFormat,
                                                                  rhi::PixelFormat depthFormat) const
{
    const VkFormat vkColor = rhi::ToVkFormat(colorFormat);
    const VkFormat vkDepth = rhi::ToVkFormat(depthFormat);
    const auto colorSamples = m_backend.Device().GetImageSampleCountMask(vkColor, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                                                                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    const auto resolveSamples = m_backend.Device().GetImageSampleCountMask(
        vkColor, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    const auto depthSamples =
        m_backend.Device().GetImageSampleCountMask(vkDepth, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
    return GetSceneTargetSampleCountMask(colorSamples, resolveSamples, depthSamples);
}

bool InxVkCoreModular::InitializeWindowPresentation(const std::function<bool()> &pumpStartup)
{
    if (pumpStartup && !pumpStartup())
        throw std::runtime_error("Startup cancelled");

    // Instance, surface and device were created by rhi::Backend::Initialize.
    // This call only builds renderer-side state on top of that device.
    if (!m_backend.Device().IsValid() || m_backend.Device().GetSurface() == VK_NULL_HANDLE)
        throw std::runtime_error("Renderer host requires an initialized backend device and surface");

    if (!PrepareSurface())
        throw std::runtime_error("Failed to initialize renderer presentation and graphics state");
    if (pumpStartup && !pumpStartup())
        throw std::runtime_error("Startup cancelled");
    return true;
}

bool InxVkCoreModular::RecreateWindowPresentationSurface(InxView &view)
{
    // The swapchain must disappear before the old surface is destroyed. The
    // backend owns surface replacement; the host owns presentation resources.
    SuspendPresentationResources();
    if (!m_backend.RecreateWindowSurface(view.GetNativeWindow())) {
        INXLOG_WARN("Backend could not replace the window surface; recreation will be retried");
        return false;
    }
    view.RefreshSurfaceExtent();
    return CreatePresentationResources();
}

rhi::SampleCount InxVkCoreModular::GetMaterialSampleCount() const noexcept
{
    return rhi::FromVkSampleCount(m_msaaSampleCount);
}

bool InxVkCoreModular::CommitMaterialPipelineGeneration(rhi::SampleCount newSampleCount)
{
    return CommitMaterialPipelineGeneration(rhi::ToVkSampleCount(newSampleCount));
}

rhi::MaterialTextureResolution InxVkCoreModular::ResolveMaterialTexture(const std::string &textureGuid,
                                                                        const std::string &bindingName,
                                                                        const MaterialTextureSampler *sampler,
                                                                        bool waitForPreparation)
{
    return ToRhiMaterialTextureResolution(
        ResolveTextureForMaterial(textureGuid, bindingName, sampler, waitForPreparation));
}

rhi::MaterialTextureResolution InxVkCoreModular::ResolveBuiltinUITexture(const std::string &builtinKey,
                                                                         const MaterialTextureSampler *sampler)
{
    return ResolveBuiltinUIMaterialTexture(m_textureCache.Find(builtinKey, m_ensureFrameCounter),
                                           m_backend.Device().GetRhiDevice(), sampler);
}

rhi::MaterialTextureResolution InxVkCoreModular::ResolveVectorFieldTexture(const std::string &textureGuid,
                                                                           bool linearFiltering, bool repeat,
                                                                           bool waitForPreparation)
{
    return ToRhiMaterialTextureResolution(
        ResolveTextureForVectorField(textureGuid, linearFiltering, repeat, waitForPreparation));
}

rhi::BackendTransferResidencyStats InxVkCoreModular::GetTransferResidencyStats() const noexcept
{
    rhi::BackendTransferResidencyStats stats;
    stats.pendingReadbackBytes = m_resourceManager.GetPendingImageReadbackBytes();
    stats.pendingReadbackCount = m_resourceManager.GetPendingImageReadbackCount();
    stats.pendingGpuTransferCount = m_resourceManager.GetPendingGpuTransferCount();
    stats.uploadTimelineEnabled = m_resourceManager.IsUploadTimelineEnabled();
    stats.timelineUploadPublicationCount = m_resourceManager.GetTimelineUploadPublicationCount();
    stats.pendingAsyncGraphicsSubmissionCount = m_resourceManager.GetPendingAsyncGraphicsSubmissionCount();
    stats.asyncGraphicsSubmissionCount = m_resourceManager.GetAsyncGraphicsSubmissionCount();
    return stats;
}

uint32_t InxVkCoreModular::AppendPersistentTextureInitializations(rhi::FrameSubmissionHost &submission, InxGUI &gui,
                                                                  const std::vector<SceneRenderGraph *> &graphs)
{
    auto images = TakeGuiRenderTextureInitializations(gui);
    // GUI recording can queue the live screen after this frame has already
    // scheduled its initialization. Its accepted generation is ready here.
    images.erase(
        std::remove_if(images.begin(), images.end(), [](const auto &image) { return image->graphLayoutsInitialized; }),
        images.end());
    for (SceneRenderGraph *graph : graphs) {
        if (graph)
            graph->CollectRenderTextureInitializations(images);
    }
    if (images.empty())
        return 0;
    auto pending = std::make_shared<rhi::RenderTextureInitializations>(std::move(images));
    auto &device = m_backend.Device();
    const uint32_t work = submission.AddWork(
        device.GetDeviceId(), rhi::QueueRole::Graphics, rhi::SubmissionDomain::Frame, rhi::InvalidRenderViewId,
        rhi::PipelineStage::AllCommands, {},
        [&device, pending](rhi::CommandRecordingHandle command) {
            vk::VulkanCommandEncoderContext context;
            auto commands =
                device.GetRhiDevice().MakeCommandEncoder(context, static_cast<VkCommandBuffer>(command.native));
            rhi::RecordRenderTextureInitializations(commands, *pending);
            return true;
        },
        "Frame/InitializeRenderTextures");
    submission.Retain(pending);
    submission.OnWorkAccepted(work,
                              [pending](rhi::SubmissionTicket) { rhi::AcceptRenderTextureInitializations(*pending); });
    return work;
}

uint32_t
InxVkCoreModular::AppendScreenPreserveCopy(rhi::FrameSubmissionHost &submission, rhi::RenderViewId outputId,
                                           const std::shared_ptr<const rhi::RenderTextureGeneration> &source,
                                           const std::shared_ptr<const rhi::RenderTextureGeneration> &destination,
                                           const std::vector<uint32_t> &dependencies, bool preserveColor,
                                           bool preserveDepth)
{
    if (preserveColor && source->multisampleColor &&
        !m_backend.Device().GetRhiDevice().GetCapabilities().features.multisampleTextureCopies)
        throw std::runtime_error("Preserving a multisampled screen requires multisample texture copies");
    return submission.AddWork(
        m_backend.Device().GetDeviceId(), rhi::QueueRole::Graphics, rhi::SubmissionDomain::Frame, outputId,
        rhi::PipelineStage::AllCommands, dependencies,
        [this, source, destination, preserveColor, preserveDepth](rhi::CommandRecordingHandle command) {
            const auto commands = static_cast<VkCommandBuffer>(command.native);
            const auto copy = [&](const rhi::TextureResource &from, const rhi::TextureResource &to,
                                  VkImageLayout layout, VkAccessFlags access, VkImageAspectFlags aspect) {
                auto &device = m_backend.Device().GetRhiDevice();
                VkImageMemoryBarrier barriers[2]{};
                for (auto &barrier : barriers) {
                    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    barrier.oldLayout = layout;
                    barrier.srcAccessMask = access;
                    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    barrier.subresourceRange.aspectMask = aspect;
                    barrier.subresourceRange.levelCount = barrier.subresourceRange.layerCount = 1;
                }
                barriers[0].image = device.Resolve(from.GetTexture());
                barriers[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                barriers[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                barriers[1].image = device.Resolve(to.GetTexture());
                barriers[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                barriers[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                                     nullptr, 0, nullptr, 2, barriers);
                VkImageCopy regions[2]{};
                uint32_t count = 0;
                for (const auto bit :
                     {VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_ASPECT_STENCIL_BIT})
                    if (aspect & bit) {
                        auto &region = regions[count++];
                        region.srcSubresource.aspectMask = region.dstSubresource.aspectMask = bit;
                        region.srcSubresource.layerCount = region.dstSubresource.layerCount = 1;
                        region.extent = {source->width, source->height, 1};
                    }
                vkCmdCopyImage(commands, barriers[0].image, barriers[0].newLayout, barriers[1].image,
                               barriers[1].newLayout, count, regions);
                for (auto &barrier : barriers) {
                    barrier.oldLayout = barrier.newLayout;
                    barrier.newLayout = layout;
                    barrier.srcAccessMask = barrier.dstAccessMask;
                    barrier.dstAccessMask = access;
                }
                vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0,
                                     nullptr, 0, nullptr, 2, barriers);
            };
            if (preserveColor) {
                copy(*source->color, *destination->color, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_ACCESS_SHADER_READ_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
                if (source->multisampleColor)
                    copy(*source->multisampleColor, *destination->multisampleColor,
                         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                         VK_IMAGE_ASPECT_COLOR_BIT);
            }
            if (preserveDepth && source->depth) {
                const bool sampled =
                    source->description.sampledDepth && source->description.samples == rhi::SampleCount::One;
                copy(*source->depth, *destination->depth,
                     sampled ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                             : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                     sampled
                         ? VK_ACCESS_SHADER_READ_BIT
                         : VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                     rhi::ToVkImageAspectMask(rhi::ToVkFormat(source->description.depthFormat)));
            }
            return true;
        },
        "WorldScreen/Preserve");
}

void InxVkCoreModular::InitializeSceneRenderTargetAttachments(const rhi::RenderTextureGeneration &attachments,
                                                              const rhi::RenderTextureGeneration &outlineAttachments)
{
    auto &device = m_backend.Device().GetRhiDevice();
    const auto command = BeginSingleTimeCommands();
    vk::VulkanCommandEncoderContext context;
    const auto commands = device.MakeCommandEncoder(context, command);
    rhi::RecordRenderTextureInitialization(commands, attachments);
    rhi::RecordRenderTextureInitialization(commands, outlineAttachments);
    // Consumers are submitted on this graphics queue, after the clears. Keep
    // the images alive if the target is replaced again before they execute.
    const std::array images{attachments.color,        attachments.multisampleColor,        attachments.depth,
                            outlineAttachments.color, outlineAttachments.multisampleColor, outlineAttachments.depth};
    (void)EndSingleTimeCommandsAsync(command, [images] {});
    attachments.graphLayoutsInitialized = true;
    outlineAttachments.graphLayoutsInitialized = true;
}

uint64_t InxVkCoreModular::RegisterImGuiSceneTargetTexture(const rhi::TextureGpuView &color)
{
    auto &device = m_backend.Device().GetRhiDevice();
    const VkDescriptorSet set = ImGui_ImplVulkan_AddTexture(
        device.Resolve(color.GetSampler()), device.Resolve(color.GetView()), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    return FromImGuiVkDescriptorSet(set);
}

void InxVkCoreModular::SetImGuiSceneTargetLinearColor(uint64_t textureId, bool linear)
{
    if (textureId != 0)
        ImGui_ImplVulkan_SetTextureLinearColor(ToImGuiVkDescriptorSet(textureId), linear);
}

void InxVkCoreModular::UnregisterImGuiSceneTargetTexture(uint64_t textureId)
{
    if (textureId != 0)
        ImGui_ImplVulkan_RemoveTexture(ToImGuiVkDescriptorSet(textureId));
}

std::shared_ptr<rhi::TextureReadbackTicket>
InxVkCoreModular::BeginSceneTargetReadback(const SceneRenderTarget &target, rhi::TextureReadbackOutput output)
{
    const auto &attachments = target.GetAttachments();
    if (!attachments || !attachments->color)
        throw std::logic_error("SceneRenderTarget readback requires initialized color attachments");
    auto &device = m_backend.Device().GetRhiDevice();
    return m_resourceManager.BeginImageReadback(
        device.Resolve(attachments->color->GetTexture()), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT, target.GetWidth(),
        target.GetHeight(), rhi::ToVkFormat(target.GetColorFormat()), {}, {}, output);
}

bool InxVkCoreModular::InitializeScreenUIRenderer(InxScreenUIRenderer &renderer, rhi::PixelFormat colorFormat,
                                                  rhi::PixelFormat depthFormat, rhi::SampleCount samples)
{
    return renderer.Initialize(GetRhiDevice(), colorFormat, depthFormat, samples, m_maxFramesInFlight,
                               {m_perViewBindingLayout, m_globalsBindingLayout});
}

bool InxVkCoreModular::InitializeParticleGpuSystemManager(
    particle::ParticleGpuSystemManager &manager, particle::ParticleGpuDrawRegistry &drawRegistry,
    particle::GpuBillboardTextureResolver textureResolver,
    particle::GpuParticleVectorFieldTextureResolver vectorFieldTextureResolver,
    particle::GpuParticleSkinnedMeshResolver skinnedMeshResolver, const particle::GpuParticleSortProgram &sortProgram,
    const particle::GpuParticleCullProgram &cullProgram, const particle::GpuParticleBoundsProgram &boundsProgram,
    const particle::GpuParticleMigrationProgram &migrationProgram,
    const particle::GpuParticleSpawnProgram &spawnProgram,
    const particle::GpuParticleRibbonProgram &ribbonTopologyProgram, particle::CompiledParticleShader stateGatherShader,
    const particle::GpuParticleGraphicsPrograms &graphicsPrograms)
{
    return particle::InitializeVulkanParticleGpuSystemManager(
        manager, m_backend.Device(), m_pipelineManager, m_resourceManager, m_deletionQueue, drawRegistry,
        std::move(textureResolver), std::move(vectorFieldTextureResolver), std::move(skinnedMeshResolver), sortProgram,
        cullProgram, boundsProgram, migrationProgram, spawnProgram, ribbonTopologyProgram, std::move(stateGatherShader),
        graphicsPrograms);
}

void InxVkCoreModular::RecordScenePickingDraws(rhi::CommandRecordingHandle command, uint32_t width, uint32_t height,
                                               rhi::TextureHandle colorTexture, rhi::TextureViewHandle colorView,
                                               bool &colorInitialized, rhi::TextureHandle depthTexture,
                                               rhi::TextureViewHandle depthView, rhi::PixelFormat depthFormat,
                                               bool &depthInitialized, rhi::BufferHandle readbackBuffer,
                                               uint32_t pixelX, uint32_t pixelY, SceneRenderGraph &sceneGraph,
                                               const glm::mat4 &viewMatrix,
                                               particle::ParticleGpuDrawRegistry *particleRegistry)
{
    const auto commandBuffer = static_cast<VkCommandBuffer>(command.native);
    if (commandBuffer == VK_NULL_HANDLE)
        return;
    const auto dynamic = rhi::ResolveDynamicRenderingCommands(GetDevice());
    if (!dynamic.IsValid())
        return;

    auto &rhiDevice = m_backend.Device().GetRhiDevice();
    const VkImage colorImage = rhiDevice.Resolve(colorTexture);
    const VkImageView vkColorView = rhiDevice.Resolve(colorView);
    const VkImage depthImage = rhiDevice.Resolve(depthTexture);
    const VkImageView vkDepthView = rhiDevice.Resolve(depthView);
    const VkBuffer stagingBuffer = rhiDevice.Resolve(readbackBuffer);
    const VkFormat vkDepthFormat = rhi::ToVkFormat(depthFormat);

    VkImageMemoryBarrier preBarriers[2]{};
    preBarriers[0] = vkrender::MakeImageBarrier(
        colorImage, colorInitialized ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT,
        colorInitialized ? VK_ACCESS_TRANSFER_READ_BIT : 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
    preBarriers[1] = vkrender::MakeImageBarrier(
        depthImage, depthInitialized ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, rhi::ToVkImageAspectMask(vkDepthFormat),
        depthInitialized ? (VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)
                         : 0,
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
    vkCmdPipelineBarrier(commandBuffer,
                         VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                             VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                             VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                         0, 0, nullptr, 0, nullptr, 2, preBarriers);
    colorInitialized = true;
    depthInitialized = true;

    VkRenderingAttachmentInfo colorAttachment{};
    colorAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    colorAttachment.imageView = vkColorView;
    colorAttachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    colorAttachment.clearValue.color.uint32[0] = 0;
    colorAttachment.clearValue.color.uint32[1] = 0;
    colorAttachment.clearValue.color.uint32[2] = 0;
    colorAttachment.clearValue.color.uint32[3] = 0;

    VkRenderingAttachmentInfo depthAttachment{};
    depthAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    depthAttachment.imageView = vkDepthView;
    depthAttachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    depthAttachment.clearValue.depthStencil = {0.0f, 0};

    VkRenderingInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    rendering.renderArea.extent = {width, height};
    rendering.layerCount = 1;
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachments = &colorAttachment;
    rendering.pDepthAttachment = &depthAttachment;
    rendering.pStencilAttachment = rhi::IsStencilFormat(depthFormat) ? &depthAttachment : nullptr;
    dynamic.begin(commandBuffer, &rendering);

    VkViewport viewport{};
    viewport.width = static_cast<float>(width);
    viewport.height = static_cast<float>(height);
    viewport.minDepth = 0.0f;
    viewport.maxDepth = 1.0f;
    vkCmdSetViewport(commandBuffer, 0, 1, &viewport);

    VkRect2D scissor{};
    scissor.extent = {width, height};
    vkCmdSetScissor(commandBuffer, 0, 1, &scissor);

    const auto perView = sceneGraph.GetPerViewBindings();
    auto &viewGlobals = SceneRenderGraphBackendAccess::ViewGlobals(sceneGraph);
    MaterialPassPipelineDescriptor pickingPass;
    pickingPass.target = ShaderCompileTarget::Picking;
    pickingPass.colorFormats = {rhi::PixelFormat::RG32UInt};
    pickingPass.depthFormat = depthFormat;
    pickingPass.samples = rhi::SampleCount::One;
    DrawSceneFiltered(commandBuffer, width, height, perView.group, viewGlobals, viewMatrix, RenderDrawSet::Scene, 0,
                      5000, "front_to_back", {}, {}, &pickingPass);

    if (particleRegistry) {
        const auto particleEntries =
            particleRegistry->SnapshotShared(std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max());
        if (particleEntries && !particleEntries->empty()) {
            particle::GpuParticleViewConstants view;
            const glm::mat4 inverseView = glm::inverse(viewMatrix);
            std::memcpy(view.cameraRight.data(), &inverseView[0][0], sizeof(glm::vec4));
            std::memcpy(view.cameraUp.data(), &inverseView[1][0], sizeof(glm::vec4));
            std::memcpy(view.alignmentReference.data(), &inverseView[3][0], sizeof(glm::vec4));
            vk::VulkanGraphicsCommandContext graphicsContext;
            auto encoder = rhiDevice.MakeGraphicsCommandEncoder(graphicsContext, commandBuffer);
            for (const auto &entry : *particleEntries) {
                if (!entry.renderer || entry.ownerObjectId == 0)
                    continue;
                view.objectData[2] = entry.ownerLayerMask;
                [[maybe_unused]] const bool recorded =
                    entry.renderer->RecordPickingDraw(encoder, pickingPass, entry.indirectArguments, view,
                                                      entry.ownerObjectId, perView, entry.renderIndices);
            }
        }
    }
    dynamic.end(commandBuffer);

    const auto renderToTransfer = vkrender::MakeImageBarrier(
        colorImage, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &renderToTransfer);

    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageOffset = {static_cast<int32_t>(pixelX), static_cast<int32_t>(pixelY), 0};
    copy.imageExtent = {1, 1, 1};
    vkCmdCopyImageToBuffer(commandBuffer, colorImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stagingBuffer, 1, &copy);

    VkBufferMemoryBarrier hostBarrier{};
    hostBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    hostBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    hostBarrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    hostBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    hostBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    hostBarrier.buffer = stagingBuffer;
    hostBarrier.offset = 0;
    hostBarrier.size = sizeof(uint32_t) * 2u;
    vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1,
                         &hostBarrier, 0, nullptr);
}

void InxVkCoreModular::AppendBackendFrameProfileSummary(std::ostream &oss)
{
#if INFERNUX_FRAME_PROFILE
    double drawSub[kDrawSubSlots];
    const int drawN = GetDrawSubTimings(drawSub);
    if (drawN <= 0)
        return;
    const double n = static_cast<double>(drawN);
    const auto rgProfile = vk::VulkanGraphBindings::GetExecuteProfileSnapshot();
    const auto topPassProfiles = vk::VulkanGraphBindings::GetTopCallbackProfiles(6);
    const auto &gpuTimestamps = GetLatestGpuTimestampFrame();
    uint64_t filteredCalls = 0, filteredEligible = 0, filteredIssued = 0, filteredActualDraws = 0;
    uint64_t shadowCalls = 0, shadowEligible = 0, shadowIssued = 0, shadowActualDraws = 0;
    GetDrawSubCounters(filteredCalls, filteredEligible, filteredIssued, filteredActualDraws, shadowCalls,
                       shadowEligible, shadowIssued, shadowActualDraws);
    oss << "
        DrawFrame : Acquire =
        " << (drawSub[0] / n) << "ms RecordAndSubmit =
            " << (drawSub[1] / n)
            << "ms Publish=" << (drawSub[2] / n) << "ms Present=" << (drawSub[3] / n) << "ms"
            << " GPUFrameWait=" << (drawSub[4] / n) << "ms"
            << "
            Filtered : total =
                " << (drawSub[5] / n) << "ms filter =
                    " << (drawSub[6] / n)
                    << "ms sort=" << (drawSub[7] / n) << "ms draw=" << (drawSub[8] / n) << "ms"
                    << " calls/frame=" << (static_cast<double>(filteredCalls) / n) << " eligible/call="
                    << (filteredCalls ? static_cast<double>(filteredEligible) / static_cast<double>(filteredCalls)
                                      : 0.0)
                    << " issued/call="
                    << (filteredCalls ? static_cast<double>(filteredIssued) / static_cast<double>(filteredCalls) : 0.0)
                    << " vkDraws/frame=" << (static_cast<double>(filteredActualDraws) / n)
                    << "
                    Shadow : total = " << (drawSub[9] / n) << "ms filter =
                        " << (drawSub[10] / n) << "ms
                        "
                        << " sort=" << (drawSub[12] / n) << "ms cull=" << (drawSub[13] / n) << "ms"
                        << " upload=" << (drawSub[14] / n) << "ms batch=" << (drawSub[15] / n) << "ms"
                        << " calls/frame=" << (static_cast<double>(shadowCalls) / n) << " eligible/call="
                        << (shadowCalls ? static_cast<double>(shadowEligible) / static_cast<double>(shadowCalls) : 0.0)
                        << " issued/call="
                        << (shadowCalls ? static_cast<double>(shadowIssued) / static_cast<double>(shadowCalls) : 0.0)
                        << " vkDraws/frame=" << (static_cast<double>(shadowActualDraws) / n)
                        << "
                        RenderGraph
        : barrier = "
                    << (rgProfile.executeCalls ? rgProfile.barrierMs / static_cast<double>(rgProfile.executeCalls)
                                               : 0.0)
                    << "ms begin="
                    << (rgProfile.executeCalls ? rgProfile.beginPassMs / static_cast<double>(rgProfile.executeCalls)
                                               : 0.0)
                    << "ms callback="
                    << (rgProfile.executeCalls ? rgProfile.callbackMs / static_cast<double>(rgProfile.executeCalls)
                                               : 0.0)
                    << "ms end="
                    << (rgProfile.executeCalls ? rgProfile.endPassMs / static_cast<double>(rgProfile.executeCalls)
                                               : 0.0)
                    << "ms passes/exec="
                    << (rgProfile.executeCalls
                            ? static_cast<double>(rgProfile.passCount) / static_cast<double>(rgProfile.executeCalls)
                            : 0.0)
                    << " gfx/exec="
                    << (rgProfile.executeCalls ? static_cast<double>(rgProfile.graphicsPassCount) /
                                                     static_cast<double>(rgProfile.executeCalls)
                                               : 0.0)
                    << " barrierCalls/exec="
                    << (rgProfile.executeCalls ? static_cast<double>(rgProfile.barrierCallCount) /
                                                     static_cast<double>(rgProfile.executeCalls)
                                               : 0.0)
                    << " rhiPipeline/exec="
                    << (rgProfile.executeCalls ? static_cast<double>(rgProfile.rhiPipelineBinds) /
                                                     static_cast<double>(rgProfile.executeCalls)
                                               : 0.0)
                    << " skipped="
                    << (rgProfile.executeCalls ? static_cast<double>(rgProfile.rhiPipelineBindSkips) /
                                                     static_cast<double>(rgProfile.executeCalls)
                                               : 0.0)
                    << " rhiGroups/exec="
                    << (rgProfile.executeCalls
                            ? static_cast<double>(rgProfile.rhiGroupBinds) / static_cast<double>(rgProfile.executeCalls)
                            : 0.0)
                    << " skipped="
                    << (rgProfile.executeCalls ? static_cast<double>(rgProfile.rhiGroupBindSkips) /
                                                     static_cast<double>(rgProfile.executeCalls)
                                               : 0.0);
    if (gpuTimestamps.available) {
        oss << "
            GPU #" << gpuTimestamps.serial << ':';
            for (uint32_t i = 0; i < gpuTimestamps.sampleCount; ++i)
        {
            const auto &sample = gpuTimestamps.samples[i];
            oss << ' ' << sample.Name() << '=' << sample.milliseconds << "ms";
        }
    }
    if (!topPassProfiles.empty()) {
        oss << "
            CallbackTop : ";
                          for (const auto &entry : topPassProfiles)
        {
            oss << ' ' << entry.name << '=' << (drawN ? entry.totalMs / n : 0.0) << "ms(" << entry.calls << ')';
        }
    }
#else
    (void)oss;
#endif
}

void InxVkCoreModular::ResetBackendFrameProfileSummary()
{
#if INFERNUX_FRAME_PROFILE
    ResetDrawSubTimings();
    vk::VulkanGraphBindings::ResetExecuteProfileSnapshot();
#endif
}

} // namespace infernux
