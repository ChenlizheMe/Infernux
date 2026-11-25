#include "InxRenderer.h"
#include "CaptureService.h"
#include "gui/PreviewImage.h"
#include <core/math/DepthConvention.h>
#include <core/types/ShaderBuildStatistics.h>
// Explicit includes for all subsystem types that were forward-declared in
// InxRenderer.h. These are required here so that unique_ptr destructors,
// make_unique calls, and member-function calls all have complete types.
#include "EditorGizmos.h"
#include "EditorTools.h"
#include "GameScreenOutputs.h"
#include "GizmosDrawCallBuffer.h"
#include "InxVkCoreModular.h"
#include "MsaaPolicy.h"
#include "OutlineRenderer.h"
#include "ScenePickingService.h"
#include "SceneRenderGraph.h"
#include "SceneRenderTarget.h"
#include "ScriptableRenderContext.h"
#include "gui/InxGUI.h"
#include "gui/InxGUIContext.h"
#include "gui/InxGUISemantics.h"
#include "gui/InxScreenUIRenderer.h"
#include "gui/UIMaterialTextureResolver.h"
#include "particle/ParticleGpuBounds.h"
#include "particle/ParticleGpuCollisionScene.h"
#include "particle/ParticleGpuCuller.h"
#include "particle/ParticleGpuDrawRegistry.h"
#include "particle/ParticleGpuMigrator.h"
#include "particle/ParticleGpuRibbonTopology.h"
#include "particle/ParticleGpuSorter.h"
#include "particle/ParticleGpuSystemManager.h"
#include "particle/ParticleSceneSources.h"
#include "rhi/RhiComputeBuffer.h"
#include "rhi/RhiComputeHost.h"
#include "rhi/RhiRenderTexture.h"
#include "vk/RenderGraph.h"
#include "vk/RhiVulkanTypes.h"
#include "vk/VkHandle.h"
#include <SDL3/SDL.h>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <core/config/EngineConfig.h>
#include <core/config/MathConstants.h>
#include <core/threading/FrameWorkOwner.h>
#include <core/threading/JobSystem.h>
#include <cstdlib>
#include <cstring>
#include <function/resources/AssetDatabase/AssetDatabase.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/resources/InxMesh/InxMesh.h>
#include <function/resources/ShaderAsset/SlangNativeModule.h>
#include <function/resources/ShaderAsset/SlangParticleModule.h>
#include <function/scene/Camera.h>
#include <function/scene/Collider.h>
#include <function/scene/GameObject.h>
#include <function/scene/Light.h>
#include <function/scene/LightingData.h>
#include <function/scene/MeshRenderer.h>
#include <function/scene/PrimitiveMeshes.h>
#include <function/scene/Scene.h>
#include <function/scene/SceneManager.h>
#include <function/scene/SceneRenderBridge.h>
#include <function/scene/SkinnedMeshRenderer.h>
#include <function/scene/TransformECSStore.h>
#include <function/scene/physics/PhysicsECSStore.h>
#include <function/scene/physics/PhysicsWorld.h>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <platform/filesystem/InxPath.h>
#include <platform/window/InxView.h>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace infernux
{
namespace
{

bool PlayerHasParticleGraphs()
{
    const auto *database = AssetRegistry::Instance().GetAssetDatabase();
    const auto catalog = database ? database->GetCatalogSnapshot() : nullptr;
    if (!catalog)
        return false;
    for (const auto &directory : catalog->GetDirectories()) {
        if (std::any_of(directory.second.begin(), directory.second.end(),
                        [](const auto &entry) { return entry.resourceType == ResourceType::ParticleGraph; }))
            return true;
    }
    return false;
}

template <typename Program, size_t Count> struct CompiledParticleProgram
{
    std::array<particle::CompiledParticleShader, Count> shaders;

    [[nodiscard]] Program View() const noexcept
    {
        return View(std::make_index_sequence<Count>{});
    }

  private:
    template <size_t... Index> Program View(std::index_sequence<Index...>) const noexcept
    {
        return {shaders[Index]...};
    }
};

using CompiledParticleSortProgram = CompiledParticleProgram<particle::GpuParticleSortProgram, 5>;
using CompiledParticleCullProgram = CompiledParticleProgram<particle::GpuParticleCullProgram, 3>;
using CompiledParticleBoundsProgram = CompiledParticleProgram<particle::GpuParticleBoundsProgram, 3>;
using CompiledParticleMigrationProgram = CompiledParticleProgram<particle::GpuParticleMigrationProgram, 2>;
using CompiledParticleSpawnProgram = CompiledParticleProgram<particle::GpuParticleSpawnProgram, 2>;
using CompiledParticleRibbonTopologyProgram = CompiledParticleProgram<particle::GpuParticleRibbonProgram, 5>;
particle::CompiledParticleShader CompileParticleShader(std::string_view source, const char *name,
                                                       ShaderCodeTarget target = ShaderCodeTarget::SpirV)
{
    return std::make_shared<const ShaderTargetCode>(
        CompileSlangNativeModule({name, name, std::string(source)}, target));
}

struct CompiledParticleProgramBundle
{
    CompiledParticleSortProgram sort;
    CompiledParticleCullProgram cull;
    CompiledParticleBoundsProgram bounds;
    CompiledParticleMigrationProgram migration;
    CompiledParticleSpawnProgram spawn;
    CompiledParticleRibbonTopologyProgram ribbonTopology;
    particle::GpuParticleGraphicsPrograms graphics;
    particle::CompiledParticleShader stateGather;

    [[nodiscard]] bool IsValid() const noexcept
    {
        return sort.View().IsValid() && cull.View().IsValid() && bounds.View().IsValid() &&
               migration.View().IsValid() && spawn.View().IsValid() && ribbonTopology.View().IsValid() &&
               std::all_of(graphics.begin(), graphics.end(),
                           [](const auto &code) { return code && !code->targets.empty(); }) &&
               particle::IsCompiledParticleShaderValid(stateGather);
    }
};

CompiledParticleSortProgram CompileParticleSortProgram()
{
    const std::array<std::pair<std::string_view, const char *>, 5> sources = {{
        {particle::GpuParticleSortShaderSources::Small(), "Infernux/ParticleSortSmall.slang"},
        {particle::GpuParticleSortShaderSources::Generate(), "Infernux/ParticleSortGenerate.slang"},
        {particle::GpuParticleSortShaderSources::Histogram(), "Infernux/ParticleSortHistogram.slang"},
        {particle::GpuParticleSortShaderSources::Scan(), "Infernux/ParticleSortScan.slang"},
        {particle::GpuParticleSortShaderSources::Scatter(), "Infernux/ParticleSortScatter.slang"},
    }};
    CompiledParticleSortProgram result;
    for (size_t index = 0; index < sources.size(); ++index) {
        result.shaders[index] = CompileParticleShader(sources[index].first, sources[index].second);
    }
    return result;
}

CompiledParticleCullProgram CompileParticleCullProgram()
{
    const std::array<std::pair<std::string_view, const char *>, 3> sources = {{
        {particle::GpuParticleCullShaderSources::Reset(), "Infernux/ParticleCullReset.slang"},
        {particle::GpuParticleCullShaderSources::Cull(), "Infernux/ParticleCull.slang"},
        {particle::GpuParticleCullShaderSources::Finalize(), "Infernux/ParticleCullFinalize.slang"},
    }};
    CompiledParticleCullProgram result;
    for (size_t index = 0; index < sources.size(); ++index) {
        result.shaders[index] = CompileParticleShader(sources[index].first, sources[index].second);
    }
    return result;
}

CompiledParticleBoundsProgram CompileParticleBoundsProgram()
{
    const std::array<std::pair<std::string_view, const char *>, 3> sources = {{
        {particle::GpuParticleBoundsShaderSources::Prepare(), "Infernux/ParticleVisibilityPrepare.slang"},
        {particle::GpuParticleBoundsShaderSources::Reset(), "Infernux/ParticleBoundsReset.slang"},
        {particle::GpuParticleBoundsShaderSources::Reduce(), "Infernux/ParticleBoundsReduce.slang"},
    }};
    CompiledParticleBoundsProgram result;
    for (size_t index = 0; index < sources.size(); ++index) {
        result.shaders[index] = CompileParticleShader(sources[index].first, sources[index].second);
    }
    return result;
}

CompiledParticleMigrationProgram CompileParticleMigrationProgram()
{
    const std::array<std::pair<std::string_view, const char *>, 2> sources = {{
        {particle::GpuParticleMigrationShaderSources::Reset(), "Infernux/ParticleMigrationReset.slang"},
        {particle::GpuParticleMigrationShaderSources::Migrate(), "Infernux/ParticleMigration.slang"},
    }};
    CompiledParticleMigrationProgram result;
    for (size_t index = 0; index < sources.size(); ++index) {
        result.shaders[index] = CompileParticleShader(sources[index].first, sources[index].second);
    }
    return result;
}

CompiledParticleSpawnProgram CompileParticleSpawnProgram()
{
    const std::array<std::pair<std::string_view, const char *>, 2> sources = {{
        {particle::GpuParticleSpawnShaderSources::Advance(), "Infernux/ParticleSpawnAdvance.slang"},
        {particle::GpuParticleSpawnShaderSources::Prepare(), "Infernux/ParticleSpawnPrepare.slang"},
    }};
    CompiledParticleSpawnProgram result;
    for (size_t index = 0; index < sources.size(); ++index) {
        result.shaders[index] = CompileParticleShader(sources[index].first, sources[index].second);
    }
    return result;
}

CompiledParticleRibbonTopologyProgram CompileParticleRibbonTopologyProgram()
{
    const std::array<std::pair<std::string_view, const char *>, 5> sources = {{
        {particle::GpuParticleRibbonShaderSources::Reset(), "Infernux/ParticleRibbonReset.slang"},
        {particle::GpuParticleRibbonShaderSources::Initialize(), "Infernux/ParticleRibbonInitialize.slang"},
        {particle::GpuParticleRibbonShaderSources::Histogram(), "Infernux/ParticleRibbonHistogram.slang"},
        {particle::GpuParticleRibbonShaderSources::Scan(), "Infernux/ParticleRibbonScan.slang"},
        {particle::GpuParticleRibbonShaderSources::Scatter(), "Infernux/ParticleRibbonScatter.slang"},
    }};
    CompiledParticleRibbonTopologyProgram result;
    for (size_t index = 0; index < sources.size(); ++index) {
        result.shaders[index] = CompileParticleShader(sources[index].first, sources[index].second);
    }
    return result;
}

particle::GpuParticleGraphicsPrograms CompileParticleGraphicsPrograms()
{
    particle::GpuParticleGraphicsPrograms programs;
    const auto &modules = GetSlangParticleGraphicsModules();
    for (size_t index = 0; index < modules.size(); ++index)
        programs[index] = std::make_shared<const ShaderCompilation>(
            SlangCompiler::Get().Compile(modules[index].module, {}, {ShaderCodeTarget::SpirV}));
    return programs;
}

CompiledParticleProgramBundle CompileParticleProgramBundle()
{
    CompiledParticleProgramBundle result;
    result.sort = CompileParticleSortProgram();
    result.cull = CompileParticleCullProgram();
    result.bounds = CompileParticleBoundsProgram();
    result.migration = CompileParticleMigrationProgram();
    result.spawn = CompileParticleSpawnProgram();
    result.ribbonTopology = CompileParticleRibbonTopologyProgram();
    result.graphics = CompileParticleGraphicsPrograms();
    result.stateGather =
        CompileParticleShader(particle::GpuParticleStateGatherShaderSource(), "Infernux/ParticleStateGather.slang");
    return result;
}

uint32_t ResolveMaxFramesInFlight() noexcept
{
    auto &config = EngineConfig::Get();
    uint32_t frames = std::clamp(config.maxFramesInFlight, 1u, EngineConfig::kFrameSlotCapacity);
    if (const char *raw = std::getenv("INFERNUX_MAX_FRAMES_IN_FLIGHT")) {
        const char *end = raw + std::strlen(raw);
        uint32_t requested = 0;
        const auto parsed = std::from_chars(raw, end, requested);
        if (parsed.ec == std::errc{} && parsed.ptr == end && requested >= 1u &&
            requested <= EngineConfig::kFrameSlotCapacity)
            frames = requested;
    }
    config.maxFramesInFlight = frames;
    return frames;
}

} // namespace

struct ParticleProgramBootstrap
{
    CompiledParticleProgramBundle programs;
    JobHandle job;
};

std::shared_ptr<rhi::RenderTexture> InxRenderer::CreateRenderTexture(const rhi::RenderTextureDesc &description,
                                                                     const std::string &assetGuid)
{
    if (!m_vkCore || !m_vkCore->GetDeviceContext().IsValid())
        throw std::runtime_error("RenderTexture requires an initialized graphical engine");
    const auto worldId = SceneManager::Instance().CurrentWorld().id;
    const auto reference = m_gameScreenOutputs ? m_gameScreenOutputs->Config(worldId) : m_defaultGameOutput;
    return m_renderTextures.Create(m_vkCore->GetDeviceContext().GetRhiDevice(), description, worldId, reference.width,
                                   reference.height, assetGuid);
}

std::shared_ptr<rhi::RenderTexture> InxRenderer::LoadRenderTexture(const std::string &guid)
{
    auto description = AssetRegistry::Instance().LoadAsset<rhi::RenderTextureDesc>(guid, ResourceType::RenderTexture);
    if (!description)
        throw std::invalid_argument("RenderTexture requires an imported asset GUID: " + guid);
    const auto worldId = SceneManager::Instance().CurrentWorld().id;
    const auto reference = m_gameScreenOutputs ? m_gameScreenOutputs->Config(worldId) : m_defaultGameOutput;
    return m_renderTextures.Load(m_vkCore->GetDeviceContext().GetRhiDevice(), guid, std::move(description), worldId,
                                 reference.width, reference.height);
}

void InxRenderer::ReconfigureImportedRenderTexture(const std::string &guid, const rhi::RenderTextureDesc &description)
{
    const auto worldId = SceneManager::Instance().CurrentWorld().id;
    const auto reference = m_gameScreenOutputs ? m_gameScreenOutputs->Config(worldId) : m_defaultGameOutput;
    m_renderTextures.Reconfigure(guid, description, worldId, reference.width, reference.height);
}

void InxRenderer::ResizeRelativeRenderTextures(uint64_t worldId, uint32_t width, uint32_t height)
{
    m_renderTextures.Resize(worldId, width, height);
}

InxRenderer::InxRenderer(vk::VulkanBackendContext &backend)
{
    m_vkCore = std::make_unique<InxVkCoreModular>(backend, static_cast<int>(ResolveMaxFramesInFlight()));
    m_vkCore->SetRenderTextureAssetLoader([this](const std::string &guid) { return LoadRenderTexture(guid); });
    m_view = std::make_unique<InxView>();
    m_view->SetPresentationSuspendHandler([this]() {
        if (m_vkCore)
            m_vkCore->SuspendPresentationSurface();
    });
    m_scenePickingService = std::make_unique<ScenePickingService>();
}

void InxRenderer::PrepareMaterialTextureAssets(const std::shared_ptr<InxMaterial> &material)
{
    m_vkCore->PrepareMaterialTextureAssets(material);
}

bool InxRenderer::InvalidateMaterialTextureAssets(const std::string &owner, const std::string &guid, bool deleted)
{
    return m_vkCore->InvalidateMaterialTextureAssets(owner, guid, deleted);
}

InxRenderer::~InxRenderer()
{
    SceneManager::Instance().SetRuntimeFramePresentationCallback({});
    SceneManager::Instance().SetRuntimeFramePublicationCallbacks({}, {});
    SceneRenderExtractor::SetMaterialPreparation({});
    SceneRenderBridge::Instance().RetireRuntimeWorld(SceneManager::Instance().CurrentWorld().id);
    // ========================================================================
    // Shutdown order matters!  Every subsystem holds a raw VkCore/device
    // pointer, so they MUST be destroyed BEFORE m_vkCore.  We do ONE
    // vkDeviceWaitIdle up front, then tear down subsystems without further
    // GPU drains (each subsystem's individual WaitIdle is a no-op when the
    // device is already idle and the flag below is checked).
    // ========================================================================

    // 1. Single GPU drain — after this the device is idle, all subsequent
    //    vkDeviceWaitIdle calls inside subsystem destructors are redundant.
    const bool hasVulkanDevice = m_vkCore && m_vkCore->GetDeviceContext().IsValid();
    if (hasVulkanDevice) {
        m_vkCore->WaitForPresentation();
        m_vkCore->GetDeviceContext().WaitIdleForShutdown();
        m_vkCore->SetShuttingDown(true);
        m_vkCore->ReleaseActiveDrawLists();
    }

    // 2. Destroy all subsystems that hold raw VkCore pointers — order:
    //    render graphs → screen UI → render targets → auxiliary renderers → GUI.
    m_graphEvents.clear();
    m_gameRenderGraph = nullptr;
    m_gameRenderGraphs.clear();
    m_retiringGameGraphs.clear();
    m_sceneCameraPreviewGraph.reset();
    m_sceneCameraPreviewTarget.reset();
    m_sceneRenderGraph.reset();

    m_particleGpuSystemManager.reset();
    m_particleCollisionConsumer.reset();

    m_screenUIRenderer.reset();

    m_captureService.reset();
    m_scenePickingService.reset();

    m_gameRenderTarget = nullptr;
    m_gameScreenOutputs.reset();
    m_sceneRenderTarget.reset();
    m_editorPlayPresentationTarget.reset();
    m_replacedViewTargets.clear();

    m_outlineRenderer.reset();
    m_editorGizmos.reset();
    m_editorTools.reset();
    m_componentGizmos.reset();
    m_particleGpuDrawRegistry.reset();

    if (hasVulkanDevice) {
        m_vkCore->GetDeviceContext().GetRhiDevice().SetManagedHeapLimits({});
        m_vkCore->ReleaseGpuPreviews();
    }
    m_gui.reset();

    // 3. Stop the platform callback before destroying the Vulkan owner. On
    // Android this also releases any SurfaceView teardown waiting at the
    // terminal runtime boundary.
    if (m_view)
        m_view->SetPresentationSuspendHandler({});

    // 4. Release renderer consumers, swapchain and surface. The Engine keeps
    //    the shared device and compute queue alive until their final retirement.
    m_vkCore.reset();

    // 5. Tear down the platform window last.
    if (m_view) {
        m_view->Quit();
    }
    m_view.reset();

    // The Infernux runtime owner retires its worker pool after all graphics
    // consumers. Standalone renderers only borrow the caller's JobSystem.
}

void InxRenderer::SetAppMetadata(InxAppMetadata appMetaData)
{
    m_appMetadata = appMetaData;
    m_view->SetAppMetadata(appMetaData);
}

void InxRenderer::Init(int width, int height, InxAppMetadata appMetaData, const std::string &pipelineCacheDirectory)
{
    SetAppMetadata(appMetaData);
    if (!m_vkCore) {
        INXLOG_ERROR("Failed to create InxVkCoreModular.");
        return;
    }

    if (!JobSystem::IsAvailable())
        throw std::logic_error("Renderer initialization requires the runtime's worker JobSystem");

    INXLOG_DEBUG("Init View.");
    m_view->Init(width, height);
    m_vkCore->SetWindowSize(static_cast<uint32_t>(m_view->m_framebufferWidth),
                            static_cast<uint32_t>(m_view->m_framebufferHeight));

    // Keep the native window hidden until the Player bootstrap has finished.
    // A game may provide its own splash sequence, but the engine must not
    // impose a visible loading window while Vulkan and runtime assets start.
    if (!PumpStartupEvents())
        throw std::runtime_error("Startup cancelled");

    uint32_t extCount = 0;
    auto ext = m_view->GetVkExtensions(&extCount);
    if (!ext) {
        throw std::runtime_error("Failed to get Vulkan extensions");
    }

    INXLOG_DEBUG("Vulkan extensions count: ", extCount);
    for (uint32_t i = 0; i < extCount; ++i) {
        INXLOG_DEBUG("Vulkan extension: ", ext[i]);
    }

    if (!m_vkCore->Init(m_appMetadata, m_rendererMetadata, extCount, const_cast<const char **>(ext),
                        pipelineCacheDirectory)) {
        throw std::runtime_error("Failed to initialize Vulkan instance");
    }
    if (!PumpStartupEvents())
        throw std::runtime_error("Startup cancelled");

    m_view->CreateSurface(&m_vkCore->m_instance, &m_vkCore->m_surface);
    // Publish ownership before pumping cancellation: a close request here
    // must release the surface even though PrepareSurface has not run yet.
    m_vkCore->GetDeviceContext().SetExternalSurface(m_vkCore->m_surface);
    if (!PumpStartupEvents())
        throw std::runtime_error("Startup cancelled");

    INXLOG_DEBUG("Prepare surface.");
    if (!m_vkCore->PrepareSurface()) {
        throw std::runtime_error("Failed to initialize Vulkan device or swapchain");
    }
    if (!PumpStartupEvents())
        throw std::runtime_error("Startup cancelled");
}

void InxRenderer::PreparePipeline()
{
    if (!m_frameWorkOwner)
        throw std::logic_error("Renderer pipeline requires registered frame work");
    auto pumpStartup = [this]() {
        if (!PumpStartupEvents())
            throw std::runtime_error("Startup cancelled");
    };

    if (m_vkCore) {
        m_vkCore->PreparePipeline();
        pumpStartup();
        m_scenePickingService->Initialize(m_vkCore.get());

        INXLOG_DEBUG("Init GUI.");
        m_gui = std::make_unique<InxGUI>(m_vkCore.get());
        m_gui->Init(m_view->m_window);
        m_gui->RegisterTextureUploadWork(*m_frameWorkOwner);
        pumpStartup();

        // Initialize scene render target with default size
        m_sceneRenderTarget = std::make_unique<SceneRenderTarget>(m_vkCore.get());
        m_sceneRenderTarget->SetMsaaSampleCount(m_vkCore->GetMaterialPipelineManager().GetSampleCount());
        m_sceneRenderTarget->Initialize(800, 600);
        ++m_sceneRenderTargetGeneration;
        pumpStartup();

        // Set initial scene render target size for aspect ratio calculation
        m_vkCore->SetSceneRenderTargetSize(800, 600);

        const char *playerModeFlag = std::getenv("_INFERNUX_PLAYER_MODE");
        const bool playerMode = playerModeFlag != nullptr && playerModeFlag[0] == '1' && playerModeFlag[1] == '\0';
        if (playerMode)
            InitializeRuntimeScene();
        else
            InitializeDefaultScene();
        pumpStartup();

        // Only prewarm support programs the cooked Player can use. Runtime-created
        // systems still obtain the same programs when their first renderer is created.
        if (JobSystem::IsAvailable() && !m_particleProgramBootstrap && (!playerMode || PlayerHasParticleGraphs())) {
            m_particleProgramBootstrap = std::make_shared<ParticleProgramBootstrap>();
            auto bootstrap = m_particleProgramBootstrap;
            bootstrap->job =
                JobSystem::Get().Schedule([bootstrap] { bootstrap->programs = CompileParticleProgramBundle(); },
                                          JobDomain::Render, JobPriority::Low);
        }

        // Initialize RenderGraph pipeline (scene rendering in pre-render pass)
        if (!m_sceneRenderGraph) {
            m_sceneRenderGraph = std::make_unique<SceneRenderGraph>();
        }
        if (m_sceneRenderGraph) {
            if (!m_sceneRenderGraph->Initialize(m_vkCore.get(), m_sceneRenderTarget.get(),
                                                rhi::RenderViewKind::Scene)) {
                INXLOG_ERROR("Failed to initialize the Scene View render graph");
                m_sceneRenderGraph.reset();
            } else {
                m_sceneRenderGraph->SetParticleGpuDrawRegistry(m_particleGpuDrawRegistry.get());
            }
        }
        EnsureScreenUIRenderer();
        pumpStartup();

        m_vkCore->SetFrameComputeExecutor([this](VkCommandBuffer cmdBuf) {
            if (!m_particleGpuSystemManager)
                return;
            m_particleGpuSystemManager->Execute(cmdBuf);
        });
        m_vkCore->SetFrameComputeSubmissionCallback([this](bool submitted) {
            if (m_particleGpuSystemManager)
                m_particleGpuSystemManager->NotifySubmission(submitted);
        });
        m_vkCore->SetFrameComputeWorkPredicate(
            [this] { return m_particleGpuSystemManager && m_particleGpuSystemManager->HasPendingGpuWork(); });
        m_vkCore->SetFrameAsyncComputeExecutors(
            [this](VkCommandBuffer cmdBuf) {
                if (!m_particleGpuSystemManager)
                    return false;
                return m_particleGpuSystemManager->RecordAsyncSimulation(cmdBuf);
            },
            [this](VkCommandBuffer cmdBuf) {
                return m_particleGpuSystemManager && m_particleGpuSystemManager->RecordAsyncExport(cmdBuf);
            },
            [this] {
                // Independent-compute submission has a real cross-queue and
                // cross-frame synchronization cost. Small systems are faster
                // and just as safe when their compute graph is recorded on
                // Graphics, where Vulkan queue order provides the dependency
                // without a CPU fence or a terminal timeline join.
                constexpr uint32_t kAsyncParticleCapacityThreshold = 4096;
                return m_particleGpuSystemManager && m_particleGpuSystemManager->CanExecuteAsync() &&
                       m_particleGpuSystemManager->TelemetrySnapshot().totalCapacity >= kAsyncParticleCapacityThreshold;
            },
            [this] { return m_particleGpuSystemManager ? m_particleGpuSystemManager->AsyncExecutionGeneration() : 0; },
            [this] {
                constexpr uint32_t kAsyncParticleCapacityThreshold = 4096;
                return m_particleGpuSystemManager && m_particleGpuSystemManager->CanRecordPartitioned() &&
                       m_particleGpuSystemManager->TelemetrySnapshot().totalCapacity >= kAsyncParticleCapacityThreshold;
            });

        ConfigureFrameSubmission();

        // GUI is rendered via RenderGraph pass (no more imperative BeginRenderPass/EndRenderPass)
        m_vkCore->SetGuiRenderCallback([this](vk::RenderContext &ctx) {
            struct EncodingScope
            {
                const std::vector<std::pair<SceneRenderTarget *, bool>> &targets;
                ~EncodingScope()
                {
                    for (const auto &[target, encoded] : targets)
                        target->RestoreDisplayEncoding();
                }
            } scope{m_guiTargetEncodings};
            // Finalize recording precedes GUI through the submission graph.
            // Its planned pixels are sampled in this very submission, before
            // OnWorkAccepted commits their encoding for later reuse.
            for (const auto &[target, encoded] : m_guiTargetEncodings)
                target->SetRecordingDisplayEncoded(encoded);
            m_gui->RecordCommand(ctx.GetCommandBuffer());
        });

        // The Scene RenderGraph owns the outline passes and target layouts.
        m_outlineRenderer = std::make_unique<OutlineRenderer>();
        SceneRenderExtractor::SetMaterialPreparation(
            [this](const auto &material) { m_vkCore->PrepareMaterialAuthoring(material); });
        SceneManager::Instance().SetRuntimeFramePublicationCallbacks(
            [this](RuntimeWorld &world) { return PublishRuntimeRenderFrame(world); },
            [this](uint64_t world) { RetireRuntimeRenderFrame(world); },
            [this](RuntimeWorld &world) { return PublishRuntimeRenderFrame(world, true); });
        SceneManager::Instance().SetRuntimeFramePresentationCallback(
            [this](RuntimeWorld &world) { return IsStepScreenComplete(world); });
    }
}

bool InxRenderer::CheckAndApplyMsaaRequest()
{
    m_sceneRequestedMsaaSamples = 0;
    m_gameRequestedMsaaSamples = 0;
    for (const auto &view : m_nextScheduledViews) {
        if (view.scene) {
            m_sceneRequestedMsaaSamples = view.graph->GetRequestedMsaaSamples();
        } else if (!view.graph->HasOutputTexture()) {
            const int request = view.graph->GetRequestedMsaaSamples();
            if (m_gameRequestedMsaaSamples == 0)
                m_gameRequestedMsaaSamples = request;
            else if (request != 0 && request != m_gameRequestedMsaaSamples)
                INXLOG_ERROR("Active game cameras requested conflicting MSAA sample counts");
        }
    }

    const MsaaRequestResolution resolution =
        ResolveMsaaRequests(m_sceneRequestedMsaaSamples, m_gameRequestedMsaaSamples);
    const int currentSamples = GetMsaaSamples();

    auto rejectRequest = [this, resolution](MsaaRequestStatus status, uint32_t supportedMask) {
        const uint64_t signature = (static_cast<uint64_t>(status) << 56u) |
                                   (static_cast<uint64_t>(m_sceneRequestedMsaaSamples & 0xff) << 40u) |
                                   (static_cast<uint64_t>(m_gameRequestedMsaaSamples & 0xff) << 32u) | supportedMask;
        if (signature == m_lastMsaaRejectionSignature)
            return;
        m_lastMsaaRejectionSignature = signature;
        ++m_msaaRejectedRequestCount;

        if (status == MsaaRequestStatus::ConflictingRequests) {
            INXLOG_ERROR(
                "Scene and Game render graphs request incompatible global MSAA settings (Scene=",
                m_sceneRequestedMsaaSamples, "x, Game=", m_gameRequestedMsaaSamples,
                "x). Keeping the last-known-good setting; both graphs must agree while material pipelines are shared.");
        } else if (status == MsaaRequestStatus::InvalidSceneRequest ||
                   status == MsaaRequestStatus::InvalidGameRequest) {
            INXLOG_ERROR("Invalid render graph MSAA request (Scene=", m_sceneRequestedMsaaSamples,
                         "x, Game=", m_gameRequestedMsaaSamples, "x). Valid values are 0, 1, 2, 4, and 8.");
        } else {
            INXLOG_ERROR("Requested ", resolution.samples,
                         "x MSAA is unsupported by the HDR color/depth target pair (supported mask=", supportedMask,
                         "). Keeping the last-known-good setting.");
        }
    };

    if (resolution.status == MsaaRequestStatus::NoRequest) {
        m_msaaRequestConflict = false;
        m_lastMsaaRejectionSignature = 0;
        SetEffectiveGraphMsaaSamples(currentSamples);
        return false;
    }

    if (!resolution.IsAccepted()) {
        m_msaaRequestConflict = resolution.status == MsaaRequestStatus::ConflictingRequests;
        rejectRequest(resolution.status, GetSupportedMsaaSampleMask());
        SetEffectiveGraphMsaaSamples(currentSamples);
        return true;
    }

    const uint32_t supportedMask = GetSupportedMsaaSampleMask();
    if (!SupportsMsaaSampleCount(static_cast<rhi::SampleCountMask>(supportedMask), resolution.samples)) {
        m_msaaRequestConflict = false;
        rejectRequest(MsaaRequestStatus::Accepted, supportedMask);
        SetEffectiveGraphMsaaSamples(currentSamples);
        return false;
    }

    m_msaaRequestConflict = false;
    m_lastMsaaRejectionSignature = 0;
    SetEffectiveGraphMsaaSamples(resolution.samples);
    const bool reconfigured = ApplyMsaaSamples(resolution.samples, "render graph");
    if (!reconfigured)
        SetEffectiveGraphMsaaSamples(GetMsaaSamples());
    return reconfigured;
}

void InxRenderer::StageEngineGlobalsUBO()
{
    const auto globals = BuildEngineFrameGlobals(m_totalTime, m_deltaTime, m_smoothDeltaTime, GetNextFrameIndex());
    m_vkCore->StageGlobals(globals);
}

void InxRenderer::CleanupDrawCallBuffers(const std::vector<SceneRenderGraph *> &retainedScreenViews)
{
    if (!m_vkCore)
        return;
#if INFERNUX_FRAME_PROFILE
    using Clock = std::chrono::high_resolution_clock;
    auto t0 = Clock::now();
#endif
    const auto key = [](const SceneRenderGraph *graph) {
        return std::make_pair(graph->GetRenderViewContext().id, graph->GetObjectBindingIdentity());
    };
    const auto scheduledCount = m_nextScheduledViews.size();
    const bool sameBindings =
        m_objectBindingViews.size() == scheduledCount + retainedScreenViews.size() &&
        std::equal(m_nextScheduledViews.begin(), m_nextScheduledViews.end(), m_objectBindingViews.begin(),
                   [&](const ScheduledView &view, const auto &previous) { return key(view.graph) == previous; }) &&
        std::equal(retainedScreenViews.begin(), retainedScreenViews.end(),
                   m_objectBindingViews.begin() + scheduledCount,
                   [&](const SceneRenderGraph *graph, const auto &previous) { return key(graph) == previous; });
    if (sameBindings && m_sweptObjectBufferRevision == m_vkCore->GetObjectBufferRevision())
        return;

    if (m_nextScheduledViews.empty())
        m_vkCore->ReleaseActiveDrawLists();

    const auto keep = [this](const SceneRenderGraph *graph) {
        graph->KeepGeometryResident();
    };
    // The sweep includes both the views drawing now and screens between samples.
    m_objectBindingViews.clear();
    for (const auto &view : m_nextScheduledViews) {
        m_objectBindingViews.push_back(key(view.graph));
        // A requested view owns its geometry even while an upload prevents
        // admission. Readiness and residency have different lifetimes.
        keep(view.graph);
    }
    for (const auto *graph : retainedScreenViews) {
        m_objectBindingViews.push_back(key(graph));
        keep(graph);
    }
#if INFERNUX_FRAME_PROFILE
    m_frameDetailTiming.cleanupCollectIdsMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    t0 = Clock::now();
#endif
    [[maybe_unused]] const size_t activeObjectCount = m_vkCore->CleanupUnusedBuffersByFrameStamp();
    m_sweptObjectBufferRevision = m_vkCore->GetObjectBufferRevision();
#if INFERNUX_FRAME_PROFILE
    m_frameDetailTiming.cleanupActiveIds = static_cast<double>(activeObjectCount);
    m_frameDetailTiming.cleanupReleaseMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
#endif
}

void InxRenderer::LoadShader(const char *name, const std::vector<char> &code, const char *type)
{
    m_vkCore->LoadShader(name, code, type);
}

void InxRenderer::SetShaderAssetResolver(std::function<bool(const std::string &, const std::string &)> resolver)
{
    if (m_vkCore)
        m_vkCore->SetShaderAssetResolver(std::move(resolver));
}

bool InxRenderer::PublishShaderProgramArtifact(const ShaderProgramArtifact &artifact)
{
    if (!m_vkCore)
        return false;
    const bool unchanged = m_vkCore->HasShaderProgramArtifact(artifact.key);
    if (!m_vkCore->PublishShaderProgramArtifact(artifact))
        return false;
    if (!unchanged && m_screenUIRenderer)
        m_screenUIRenderer->InvalidateMaterialProgram(artifact.key.stages);
    return true;
}

bool InxRenderer::PublishShaderProgramArtifacts(const std::vector<ShaderProgramArtifact> &artifacts)
{
    if (!m_vkCore)
        return false;
    std::vector<ShaderStagePair> changed;
    for (const auto &artifact : artifacts)
        if (!m_vkCore->HasShaderProgramArtifact(artifact.key))
            changed.push_back(artifact.key.stages);
    if (!m_vkCore->PublishShaderProgramArtifacts(artifacts))
        return false;
    if (m_screenUIRenderer)
        for (const auto &stages : changed)
            m_screenUIRenderer->InvalidateMaterialProgram(stages);
    return true;
}

void InxRenderer::InvalidateUIMaterialProgram(const ShaderStagePair &stages)
{
    // Reload can touch a UI pair that was never drawn. Such a pair has no UI
    // renderer owner, so invalidating draw caches alone would retain its
    // artifact and Forward modules until engine shutdown.
    const auto oldProgram = m_vkCore ? m_vkCore->ShareShaderProgramArtifact(stages) : nullptr;
    if (m_screenUIRenderer)
        m_screenUIRenderer->InvalidateMaterialProgram(stages);
    if (oldProgram)
        m_vkCore->ReleaseUIShaderProgramArtifact(oldProgram->key);
}

void InxRenderer::RetireShaderProgramArtifact(const ShaderProgramKey &key)
{
    if (m_screenUIRenderer)
        m_screenUIRenderer->InvalidateMaterialProgram(key.stages);
    if (m_vkCore)
        m_vkCore->RetireShaderProgramArtifact(key);
}

bool InxRenderer::HasShaderProgramArtifact(const ShaderProgramKey &programKey) const
{
    return m_vkCore && m_vkCore->HasShaderProgramArtifact(programKey);
}

std::shared_ptr<const ShaderProgramArtifact>
InxRenderer::ResolveShaderProgramArtifact(const std::shared_ptr<InxMaterial> &material,
                                          std::optional<ShaderProgramDomain> expectedDomain)
{
    if (!m_vkCore || !material)
        return nullptr;
    if (m_shaderProgramArtifactResolver)
        m_shaderProgramArtifactResolver(material, expectedDomain);
    auto artifact = m_vkCore->ShareShaderProgramArtifact(material->GetShaderStages());
    if (artifact &&
        (artifact->domain == ShaderProgramDomain::ScreenUI || artifact->domain == ShaderProgramDomain::WorldUI ||
         (expectedDomain && artifact->domain != *expectedDomain))) {
        throw std::runtime_error("Material shader domain mismatch before non-UI resolution");
    }
    return artifact;
}

void InxRenderer::SetShaderProgramArtifactResolver(
    std::function<void(const std::shared_ptr<InxMaterial> &, std::optional<ShaderProgramDomain>)> resolver)
{
    m_shaderProgramArtifactResolver = std::move(resolver);
    if (m_vkCore)
        m_vkCore->SetShaderProgramArtifactResolver(m_shaderProgramArtifactResolver);
}

void InxRenderer::SetMaterialShaderDomainInspector(
    std::function<std::optional<ShaderProgramDomain>(const std::shared_ptr<InxMaterial> &)> inspector)
{
    m_materialShaderDomainInspector = std::move(inspector);
}

bool InxRenderer::CanPreviewMaterialOnMesh(const std::shared_ptr<InxMaterial> &material) const
{
    if (!material)
        return false;
    const auto domain = m_materialShaderDomainInspector ? m_materialShaderDomainInspector(material) : std::nullopt;
    return !domain || *domain == ShaderProgramDomain::Mesh;
}

void InxRenderer::SetUIMaterialShaderValidator(
    std::function<bool(const std::shared_ptr<InxMaterial> &, ShaderProgramDomain)> validator)
{
    m_uiMaterialShaderValidator = std::move(validator);
}

void InxRenderer::StoreShaderRenderMeta(const std::string &shaderId, const std::string &cullMode,
                                        const std::string &depthWrite, const std::string &depthTest,
                                        const std::string &blend, int queue, const std::string &passTag,
                                        const std::string &stencil, const std::string &alphaClip)
{
    m_vkCore->StoreShaderRenderMeta(shaderId, cullMode, depthWrite, depthTest, blend, queue, passTag, stencil,
                                    alphaClip);
}

bool InxRenderer::HasShader(const std::string &name, const std::string &type) const
{
    if (!m_vkCore)
        return false;
    return m_vkCore->HasShader(name, type);
}

bool InxRenderer::GetUserEvent()
{
    return m_view->GetUserEvent();
}

uint64_t InxRenderer::QueueSyntheticKeyInput(int scancode, bool pressed, bool repeat)
{
    return m_view ? m_view->QueueSyntheticKeyInput(scancode, pressed, repeat) : 0;
}

uint64_t InxRenderer::QueueSyntheticMouseButtonInput(int button, bool pressed, float x, float y)
{
    return m_view ? m_view->QueueSyntheticMouseButtonInput(button, pressed, x, y) : 0;
}

uint64_t InxRenderer::QueueSyntheticMouseMotionInput(float x, float y, float deltaX, float deltaY)
{
    return m_view ? m_view->QueueSyntheticMouseMotionInput(x, y, deltaX, deltaY) : 0;
}

uint64_t InxRenderer::QueueSyntheticMouseWheelInput(float horizontal, float vertical)
{
    return m_view ? m_view->QueueSyntheticMouseWheelInput(horizontal, vertical) : 0;
}

uint64_t InxRenderer::QueueSyntheticTextInput(const std::string &text)
{
    return m_view ? m_view->QueueSyntheticTextInput(text) : 0;
}

uint64_t InxRenderer::QueueSyntheticCloseRequest()
{
    return m_view ? m_view->QueueSyntheticCloseRequest() : 0;
}

uint64_t InxRenderer::GetLastProcessedSyntheticInputSequence() const
{
    return m_view ? m_view->GetLastProcessedSyntheticInputSequence() : 0;
}

size_t InxRenderer::GetPendingSyntheticInputCount() const
{
    return m_view ? m_view->GetPendingSyntheticInputCount() : 0;
}

void InxRenderer::ShowWindow()
{
    if (m_view && m_view->ShouldRevealAfterFirstPresentation()) {
        if (!m_vkCore) {
            INXLOG_ERROR("Cannot defer Player window reveal without an initialized presentation backend");
            return;
        }
        m_vkCore->ObserveNextPresentationAsFirstVisible();
        SDL_Log("INFERNUX_WINDOW_REVEAL_ARMED");
        return;
    }
    m_view->Show();
    SDL_Log("INFERNUX_WINDOW_SHOWN");
}

bool InxRenderer::PumpStartupEvents()
{
    return !m_view || m_view->PumpStartupEvents();
}

void InxRenderer::HideWindow()
{
    m_view->Hide();
}

bool InxRenderer::IsWindowMinimized() const
{
    return m_view && m_view->IsMinimized();
}

void InxRenderer::SetWindowIcon(const std::string &iconPath)
{
    if (m_view) {
        m_view->SetWindowIcon(iconPath);
    }
}

void InxRenderer::SetWindowFullscreen(bool fullscreen)
{
    if (m_view) {
        m_view->SetWindowFullscreen(fullscreen);
    }
}

void InxRenderer::SetWindowTitle(const std::string &title)
{
    if (m_view) {
        m_view->SetWindowTitle(title);
    }
}

void InxRenderer::SetWindowMaximized(bool maximized)
{
    if (m_view) {
        m_view->SetWindowMaximized(maximized);
    }
}

void InxRenderer::SetWindowResizable(bool resizable)
{
    if (m_view) {
        m_view->SetWindowResizable(resizable);
    }
}

bool InxRenderer::IsCloseRequested() const
{
    return m_view && m_view->IsCloseRequested();
}

void InxRenderer::ConfirmClose()
{
    if (m_view) {
        m_view->ConfirmClose();
    }
}

void InxRenderer::CancelClose()
{
    if (m_view) {
        m_view->CancelClose();
    }
}

void InxRenderer::SetGUIFonts(const std::string &uiFontPath, const std::string &uiCjkFontPath,
                              const std::string &monoFontPath, float fontSize)
{
    if (!m_gui)
        throw std::logic_error("InxRenderer::SetGUIFonts(): InxGUI is not initialized");
    m_gui->SetGUIFonts(uiFontPath, uiCjkFontPath, monoFontPath, fontSize);
}

void InxRenderer::InvalidateGUIFontAsset(const std::string &path)
{
    if (m_gui)
        m_gui->InvalidateFontAsset(path);
}

float InxRenderer::GetDisplayScale() const
{
    if (!m_gui)
        throw std::logic_error("Cannot query display scale before the GUI is initialized");
    return m_gui->GetDisplayScale();
}

void InxRenderer::RegisterGUIRenderable(const char *name, std::shared_ptr<InxGUIRenderable> renderable, int priority)
{
    if (m_gui) {
        m_gui->Register(name, std::move(renderable), priority);
    } else {
        INXLOG_ERROR("InxGUI is not initialized.");
    }
}

void InxRenderer::UnregisterGUIRenderable(const char *name)
{
    if (m_gui) {
        m_gui->Unregister(name);
    } else {
        INXLOG_ERROR("InxGUI is not initialized.");
    }
}

void InxRenderer::SetGUIPlayerMode(bool enabled)
{
    m_guiPlayerMode = enabled;
    if (m_gui) {
        m_gui->SetPlayerMode(enabled);
    }
}

void InxRenderer::QueueDockTabSelection(const char *windowId, bool allowDuringModal)
{
    if (m_gui) {
        m_gui->QueueDockTabSelection(windowId != nullptr ? windowId : "", allowDuringModal);
    } else {
        INXLOG_ERROR("InxGUI is not initialized.");
    }
}

uint64_t InxRenderer::SubmitTextureForImGui(const std::string &name, const unsigned char *pixels, size_t byteCount,
                                            int width, int height, rhi::FilterMode filter, bool pinned,
                                            std::function<bool()> canPublish)
{
    if (!m_gui)
        throw std::logic_error("ImGui texture submission requires an initialized GUI");
    const VkFilter vkFilter = filter == rhi::FilterMode::Nearest ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
    return m_gui->SubmitTextureForImGui(name, pixels, byteCount, width, height, vkFilter, pinned,
                                        std::move(canPublish));
}

uint64_t InxRenderer::SubmitTextureForImGui(const std::string &name, std::shared_ptr<const TextureCpuData> pixels,
                                            rhi::FilterMode filter, bool pinned, std::function<bool()> canPublish,
                                            std::shared_ptr<FrameCpuStorageClaim> storage)
{
    if (!m_gui)
        throw std::logic_error("ImGui texture submission requires an initialized GUI");
    const VkFilter vkFilter = filter == rhi::FilterMode::Nearest ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
    return m_gui->SubmitTextureForImGui(name, std::move(pixels), vkFilter, pinned, std::move(canPublish),
                                        std::move(storage));
}

uint64_t InxRenderer::QueryImportedTextureForImGui(const std::string &name, const std::string &textureGuid,
                                                   bool &progressed, bool &pending)
{
    pending = false;
    if (!m_gui || !m_vkCore || textureGuid.empty())
        return 0;
    auto texture = m_vkCore->ResolveTextureForEditorPreview(textureGuid, progressed, pending);
    return texture ? m_gui->PublishTextureViewForImGui(name, std::move(texture)) : 0;
}

uint64_t InxRenderer::SubmitDocumentTextureForImGui(const std::string &name,
                                                    std::shared_ptr<const TextureCpuData> pixels,
                                                    std::function<bool()> canPublish,
                                                    std::shared_ptr<FrameCpuStorageClaim> storage)
{
    if (!m_gui)
        throw std::logic_error("Document texture submission requires an initialized GUI");
    return m_gui->SubmitDocumentTextureForImGui(name, std::move(pixels), std::move(canPublish), std::move(storage));
}

uint64_t InxRenderer::GetRenderTextureUITextureId(const std::shared_ptr<rhi::RenderTexture> &texture)
{
    if (!m_gui || !texture)
        throw std::invalid_argument("RenderTexture UI binding requires an initialized GUI and a resource");
    return m_gui->PublishRenderTextureForImGui(texture);
}

std::array<uint64_t, 3> InxRenderer::GetRenderTexturePreview(const std::shared_ptr<rhi::RenderTexture> &texture)
{
    if (!texture)
        return {};
    const auto generation = texture->Acquire();
    return {GetRenderTextureUITextureId(texture), generation->width, generation->height};
}

std::array<uint64_t, 3> InxRenderer::GetImportedRenderTexturePreview(const std::string &guid)
{
    if (const auto texture = m_renderTextures.Find(guid))
        return GetRenderTexturePreview(texture);
    return {};
}

std::array<uint64_t, 3> InxRenderer::RequestSceneCameraPreview(uint64_t cameraId,
                                                               const RenderGraphDescription *description)
{
    if (cameraId != m_sceneCameraPreviewId) {
        m_sceneCameraPreviewId = cameraId;
        m_sceneCameraPreviewRenderedId = 0;
        m_sceneCameraPreviewDue = {};
    }
    if (description && !m_sceneCameraPreviewDescription)
        m_sceneCameraPreviewDescription = std::make_unique<RenderGraphDescription>(*description);
    auto *camera = cameraId ? dynamic_cast<Camera *>(Component::FindByComponentId(cameraId)) : nullptr;
    if (!camera || !camera->GetGameObject() || !m_sceneViewVisible)
        return {};
    if (camera->GetRenderToTexture())
        return GetRenderTexturePreview(camera->GetOutputTexture());
    return m_sceneCameraPreviewRenderedId == cameraId ? GetRenderTexturePreview(m_sceneCameraPreviewTarget)
                                                      : std::array<uint64_t, 3>{};
}

void InxRenderer::PrepareSceneCameraPreview()
{
    if (!m_sceneCameraPreviewDescription)
        return;
    const auto now = std::chrono::steady_clock::now();
    if (now < m_sceneCameraPreviewDue)
        return;
    auto *camera = dynamic_cast<Camera *>(Component::FindByComponentId(m_sceneCameraPreviewId));
    if (!camera || !camera->GetGameObject())
        return;
    if (camera->GetRenderToTexture())
        return;

    const auto &pacing = m_view->GetLastPacingSample();
    if (pacing.frameBudgetMs > 0.0 && pacing.elapsedBeforeSleepMs + 1.0 >= pacing.frameBudgetMs)
        return; // A thumbnail may stay stale while the foreground uses its budget.
    m_sceneCameraPreviewDue = now + std::chrono::milliseconds(83);

    const float aspect = std::max(0.01f, camera->GetAspectRatio());
    rhi::RenderTextureDesc target;
    target.width = std::max(1u, static_cast<uint32_t>(std::round(std::min(240.0f, 135.0f * aspect))));
    target.height = std::max(1u, static_cast<uint32_t>(std::round(std::min(135.0f, 240.0f / aspect))));
    target.depthFormat = rhi::PixelFormat::D32SFloat;
    try {
        if (!m_sceneCameraPreviewGraph) {
            auto texture = CreateRenderTexture(target);
            auto graph = std::make_unique<SceneRenderGraph>();
            if (!graph->Initialize(m_vkCore.get(), nullptr, rhi::RenderViewKind::Preview, texture))
                return;
            m_sceneCameraPreviewTarget = std::move(texture);
            m_sceneCameraPreviewGraph = std::move(graph);
        } else if (m_sceneCameraPreviewTarget->Reconfigure(target)) {
            m_sceneCameraPreviewGraph->SetOutputTexture(m_sceneCameraPreviewTarget);
        }
    } catch (const std::exception &error) {
        INXLOG_WARN("Scene camera preview could not allocate its target: ", error.what());
        m_sceneCameraPreviewDue = now + std::chrono::seconds(1);
        return;
    }
    auto *graph = m_sceneCameraPreviewGraph.get();
    EditorGizmosContext content;
    content.activeScene = camera->GetGameObject()->GetScene();
    try {
        m_cameraPreviewFrame = SceneRenderBridge::Instance().CapturePreview(*camera);
        auto view = *m_cameraPreviewFrame->FindView(camera->GetComponentID());
        view.outputTexture = m_sceneCameraPreviewTarget;
        view.outputGeneration = m_sceneCameraPreviewTarget->Acquire();
        view.renderToTexture = true;
        view.pixelWidth = view.outputGeneration->width;
        view.pixelHeight = view.outputGeneration->height;
        ScriptableRenderContext capture(m_vkCore.get(), graph, m_viewRequestSerial, content, m_cameraPreviewFrame,
                                        view);
        if (!capture.RenderWithGraph(*m_sceneCameraPreviewDescription))
            return;
        const auto plan = capture.CapturePlan();
        ScriptableRenderContext context(m_vkCore.get(), graph, m_viewRequestSerial, content, *plan);
        context.ExecutePlan(plan);
    } catch (const ShaderProgramSelectionError &) {
        // Keep the last complete thumbnail while its source issue is resolved.
    }
}

void InxRenderer::SupersedePendingImGuiTextureUploads(const std::string &name)
{
    if (m_gui)
        m_gui->SupersedePendingImGuiTextureUploads(name);
}

void InxRenderer::RemoveImGuiTexture(const std::string &name)
{
    if (m_gui) {
        m_gui->RemoveImGuiTexture(name);
    } else {
        INXLOG_ERROR("InxGUI is not initialized.");
    }
}

bool InxRenderer::HasImGuiTexture(const std::string &name) const
{
    if (m_gui) {
        return m_gui->HasImGuiTexture(name);
    }
    return false;
}

void InxRenderer::SetEditorIconsDirectory(const std::string &path)
{
    m_gui->SetEditorIconsDirectory(path);
}

uint64_t InxRenderer::GetEditorIconId(const std::string &name) const
{
    return m_gui->GetEditorIconId(name);
}

uint64_t InxRenderer::GetImGuiTextureId(const std::string &name) const
{
    if (m_gui) {
        return m_gui->GetImGuiTextureId(name);
    }
    return 0;
}

ImGuiTexturePublication InxRenderer::GetImGuiTexturePublication(const std::string &name) const
{
    return m_gui ? m_gui->GetImGuiTexturePublication(name) : ImGuiTexturePublication{};
}

uint64_t InxRenderer::GetImGuiTextureVersion(const std::string &name) const
{
    return m_gui ? m_gui->GetImGuiTextureVersion(name) : 0;
}

uint64_t InxRenderer::GetFailedImGuiTextureVersion(const std::string &name) const
{
    return m_gui ? m_gui->GetFailedImGuiTextureVersion(name) : 0;
}

void InxRenderer::SetImGuiTextureBudgetBytes(uint64_t bytes)
{
    if (!m_gui)
        throw std::logic_error("ImGui texture budgeting requires an initialized GUI");
    m_gui->SetImGuiTextureBudgetBytes(bytes);
}

size_t InxRenderer::TrimImGuiTextureBudget()
{
    if (!m_gui)
        throw std::logic_error("ImGui texture budgeting requires an initialized GUI");
    return m_gui->TrimImGuiTextureBudget();
}

uint64_t InxRenderer::GetImGuiTextureBudgetBytes() const
{
    return m_gui ? m_gui->GetImGuiTextureBudgetBytes() : 0;
}

uint64_t InxRenderer::GetImGuiTextureResidentBytes() const
{
    return m_gui ? m_gui->GetImGuiTextureResidentBytes() : 0;
}

size_t InxRenderer::GetImGuiTextureEntryCount() const
{
    return m_gui ? m_gui->GetImGuiTextureEntryCount() : 0;
}

size_t InxRenderer::GetPendingImGuiTextureUploadCount() const
{
    return m_gui ? m_gui->GetPendingImGuiTextureUploadCount() : 0;
}

uint64_t InxRenderer::GetPendingImGuiTextureUploadBytes() const
{
    return m_gui ? m_gui->GetPendingImGuiTextureUploadBytes() : 0;
}

uint64_t InxRenderer::GetSubmittedImGuiTextureUploadCount() const
{
    return m_gui ? m_gui->GetSubmittedImGuiTextureUploadCount() : 0;
}

uint64_t InxRenderer::GetCompletedImGuiTextureUploadCount() const
{
    return m_gui ? m_gui->GetCompletedImGuiTextureUploadCount() : 0;
}

uint64_t InxRenderer::GetAsyncImGuiTextureUploadCount() const
{
    return m_gui ? m_gui->GetAsyncImGuiTextureUploadCount() : 0;
}

uint64_t InxRenderer::GetImGuiTextureEvictionCount() const
{
    return m_gui ? m_gui->GetImGuiTextureEvictionCount() : 0;
}

ResourcePreviewManager *InxRenderer::GetResourcePreviewManager()
{
    if (m_gui) {
        return &m_gui->GetResourcePreviewManager();
    }
    return nullptr;
}

void InxRenderer::SetLogLevel(LogLevel level)
{
    INXLOG_SET_LEVEL(level);
}

void InxRenderer::InitializeDefaultScene()
{
    AssetRegistry::Instance().InitializeEditorMaterials();
    SceneRenderBridge::Instance().SetEditorViewedWorld(SceneManager::Instance().AuthoringWorld().id);

    // Initialize editor gizmos
    m_editorGizmos = std::make_unique<EditorGizmos>();

    // Initialize editor tools (translate/rotate/scale handles)
    m_editorTools = std::make_unique<EditorTools>();

    // Initialize component gizmos buffer used by the scripting layer
    m_componentGizmos = std::make_unique<GizmosDrawCallBuffer>();
    m_particleGpuDrawRegistry = std::make_unique<particle::ParticleGpuDrawRegistry>();
    if (m_scenePickingService)
        m_scenePickingService->SetParticleGpuDrawRegistry(m_particleGpuDrawRegistry.get());

    // Pass gizmos reference to VkCore for rendering
    if (m_vkCore) {
        m_vkCore->SetEditorGizmos(m_editorGizmos.get());
    }

    // Create a default scene
    Scene *scene = SceneManager::Instance().CreateScene("Default Scene");

    // Create a directional light (sun)
    GameObject *lightObj = scene->CreateGameObject("Directional Light");
    lightObj->GetTransform()->SetEulerAngles(glm::vec3(-50.0f, -30.0f, 0.0f)); // Angled downward (degrees)
    Light *light = lightObj->AddComponent<Light>();
    light->SetLightType(LightType::Directional);
    light->SetColor(glm::vec3(1.0f, 0.95f, 0.9f)); // Warm white sunlight
    light->SetIntensity(1.0f);
    light->SetShadows(LightShadows::Hard); // Enable hard shadows by default

    // Create a cube game object with MeshRenderer
    GameObject *cube = scene->CreateGameObject("Cube");
    cube->GetTransform()->SetPosition(glm::vec3(0.0f, 0.5f, 0.0f)); // Raise above ground plane

    // Add MeshRenderer with cube mesh data
    MeshRenderer *renderer = cube->AddComponent<MeshRenderer>();
    renderer->SetMesh(
        std::vector<Vertex>(PrimitiveMeshes::GetCubeVertices().begin(), PrimitiveMeshes::GetCubeVertices().end()),
        std::vector<uint32_t>(PrimitiveMeshes::GetCubeIndices().begin(), PrimitiveMeshes::GetCubeIndices().end()));

    // Create a ground plane to receive shadows
    GameObject *ground = scene->CreateGameObject("Ground");
    ground->GetTransform()->SetPosition(glm::vec3(0.0f, -0.5f, 0.0f));
    ground->GetTransform()->SetScale(glm::vec3(20.0f, 0.01f, 20.0f)); // Thin, wide plane
    MeshRenderer *groundRenderer = ground->AddComponent<MeshRenderer>();
    groundRenderer->SetMesh(
        std::vector<Vertex>(PrimitiveMeshes::GetCubeVertices().begin(), PrimitiveMeshes::GetCubeVertices().end()),
        std::vector<uint32_t>(PrimitiveMeshes::GetCubeIndices().begin(), PrimitiveMeshes::GetCubeIndices().end()));

    // Setup editor camera
    EditorCameraController &editorCam = SceneManager::Instance().GetEditorCameraController();
    editorCam.Reset();

    // Position camera to see the cube - use FocusOn to keep yaw/pitch in sync
    editorCam.FocusOn(glm::vec3(0.0f, 0.0f, 0.0f), 5.0f);

    // Initialize last frame time
    m_lastFrameTime = std::chrono::steady_clock::now();

    INXLOG_INFO("Default scene initialized with cube, directional light, and gizmos");
}

void InxRenderer::InitializeRuntimeScene()
{
    // The Player replaces this scene before its first rendered frame. Keep
    // only the state required by scene publication and GPU particle binding;
    // editor gizmos, tools, preview geometry, and their materials are not
    // runtime dependencies.
    m_particleGpuDrawRegistry = std::make_unique<particle::ParticleGpuDrawRegistry>();
    if (m_scenePickingService)
        m_scenePickingService->SetParticleGpuDrawRegistry(m_particleGpuDrawRegistry.get());

    SceneManager::Instance().CreateScene("Runtime Bootstrap");
    m_lastFrameTime = std::chrono::steady_clock::now();
}

void InxRenderer::UpdateSceneLighting()
{
    auto &bridge = SceneRenderBridge::Instance();
    const auto stage = [this](SceneRenderGraph *graph, const std::shared_ptr<const RenderWorldFrame> &frame,
                              const RenderViewData *view) {
        if (graph && view && frame && frame->Lighting() && graph->IsViewRequested(m_viewRequestSerial))
            graph->StageCameraLighting(frame->Lighting(), *view);
    };
    if (const auto *editor = bridge.GetEditorCamera()) {
        const auto frame = bridge.AcquirePreparedFrameForCamera(editor->GetComponentID());
        stage(m_sceneRenderGraph.get(), frame, frame ? frame->FindView(editor->GetComponentID()) : nullptr);
    }
    if (m_cameraPreviewFrame)
        stage(m_sceneCameraPreviewGraph.get(), m_cameraPreviewFrame,
              m_cameraPreviewFrame->FindView(m_sceneCameraPreviewId));
    for (const auto &scheduled : m_nextScheduledViews) {
        auto *graph = scheduled.graph;
        if (graph->GetRenderViewContext().kind != rhi::RenderViewKind::Game)
            continue;
        const auto &view = graph->GetCachedCameraView();
        stage(graph, m_gameSources.at(view.worldId), &view);
    }
    const auto frame = bridge.AcquirePreparedGameFrame();
    if (frame && frame->Lighting())
        m_vkCore->GetLightCollector().CollectLights(*frame->Lighting(), frame->PrimaryView().position);
}

uint64_t InxRenderer::GetSceneTextureId() const
{
    const auto &bridge = SceneRenderBridge::Instance();
    const auto *world = bridge.GetEditorViewedWorld();
    const auto &frame = bridge.AcquirePreparedEditorFrame();
    if (!world || !frame || frame->WorldId() != world->id || m_sceneRenderedWorldId != world->id ||
        m_sceneRenderedTargetGeneration != m_sceneRenderTargetGeneration)
        return 0;
    if (m_sceneRenderTarget && m_sceneRenderTarget->IsReady()) {
        return m_sceneRenderTarget->GetImGuiTextureId();
    }
    return 0;
}

void InxRenderer::BeginEditorPlayPresentation()
{
    m_editorPlayPresentationPending = true;
    if (m_guiPlayerMode || !m_sceneViewVisible || m_editorPlayPresentationTarget || !GetSceneTextureId())
        return;
    const uint64_t world = m_sceneRenderedWorldId;
    // Detach the displayed allocation before runtime graphs can write to it.
    // The regular target replacement path owns barriers and descriptor retirement.
    auto retained = ReplaceSceneRenderTarget(m_sceneRenderTarget->GetWidth(), m_sceneRenderTarget->GetHeight());
    if (retained) {
        m_editorPlayPresentationTarget = std::move(retained);
        m_editorPlayPresentationWorld = world;
    }
}

void InxRenderer::EndEditorPlayPresentation()
{
    m_editorPlayPresentationPending = false;
    if (m_editorPlayPresentationTarget)
        m_replacedViewTargets.push_back(std::move(m_editorPlayPresentationTarget));
    m_editorPlayPresentationWorld = 0;
    if (m_gui)
        m_gui->RequestFrame();
}

std::array<uint64_t, 4> InxRenderer::GetEditorScenePresentation()
{
    const uint64_t current = GetSceneTextureId();
    const uint64_t readyWorld = current ? m_sceneRenderedWorldId : 0;
    if (m_editorPlayPresentationTarget)
        return {m_editorPlayPresentationTarget->GetImGuiTextureId(), m_editorPlayPresentationWorld, 0, readyWorld};
    if (m_editorPlayPresentationPending)
        return {0, 0, 0, readyWorld};
    return {current, current ? m_sceneRenderedWorldId : 0, current ? 1ULL : 0ULL, readyWorld};
}

static std::shared_ptr<vk::ImageReadbackTicket>
BeginTargetReadback(vk::VkResourceManager &resources, const SceneRenderTarget &target, vk::ImageReadbackOutput output)
{
    return resources.BeginImageReadback(target.GetColorImage(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                        VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                        VK_ACCESS_SHADER_READ_BIT, target.GetWidth(), target.GetHeight(),
                                        target.GetColorFormat(), {}, {}, output);
}

std::shared_ptr<vk::ImageReadbackTicket> InxRenderer::RequestRenderTargetReadback(bool gameView)
{
    if (gameView) {
        const auto sample = AcquireGameScreenOutput(PrimaryScreenWorldId());
        if (!sample)
            throw std::logic_error("Game output has no GPU-completed sample");
        SceneRenderTarget target(m_vkCore.get());
        target.BindAttachments(sample->image);
        auto readback = BeginTargetReadback(m_vkCore->GetResourceManager(), target, vk::ImageReadbackOutput::Pixels);
        // BeginTargetReadback reserves its own completion epoch. Keep the pixel
        // lease until that read finishes, independently from panel/world life.
        m_vkCore->GetRetirementQueue().Retire([sample] {});
        return readback;
    }
    if (!m_vkCore || !m_sceneRenderTarget || !m_sceneRenderTarget->IsReady())
        throw std::logic_error("Scene render target is not initialized");
    return BeginTargetReadback(m_vkCore->GetResourceManager(), *m_sceneRenderTarget, vk::ImageReadbackOutput::Pixels);
}

std::shared_ptr<vk::ImageReadbackTicket> InxRenderer::RequestImGuiTextureReadback(const std::string &name)
{
    if (!m_gui)
        throw std::logic_error("GUI texture readback requires graphical renderer initialization");
    return m_gui->RequestTextureReadback(name);
}

uint64_t InxRenderer::RequestCapture(CaptureSource source, const std::string &outputPath, uint64_t cameraComponentId)
{
    if (!m_captureService)
        throw std::logic_error("Capture service is not initialized");
    if (source == CaptureSource::Camera) {
        const auto &cameras = FindGameCamerasCached();
        const auto found =
            std::find_if(cameras.begin(), cameras.end(), [cameraComponentId](const RenderViewData *camera) {
                return camera->cameraId == cameraComponentId;
            });
        auto *graph = found == cameras.end() ? nullptr : EnsureGameRenderGraph(*found);
        if (!graph || !graph->HasOutputTexture())
            throw std::invalid_argument("Camera capture requires an active offscreen Camera");
        auto captureView = graph->GetRenderViewContext();
        if (const auto *output = graph->GetOutputTarget()) {
            captureView.width = output->GetWidth();
            captureView.height = output->GetHeight();
        }
        const auto generation = captureView.revision;
        captureView.source = captureView.id;
        captureView.id = rhi::AllocateRenderViewId();
        captureView.kind = rhi::RenderViewKind::Capture;
        captureView.output = rhi::RenderOutputKind::Readback;
        captureView.color = captureView.depth = captureView.motion = {};
        const auto id = m_captureService->Request(source, captureView, generation, m_frameCount, outputPath);
        m_pendingCaptures.push_back({id, source, generation, cameraComponentId});
        RequestFullSpeedFrame();
        return id;
    }
    if (cameraComponentId != 0)
        throw std::invalid_argument("camera_component_id is only valid for Camera capture");
    if (source == CaptureSource::Editor) {
        rhi::RenderViewContext captureView = m_vkCore->GetPresentationViewContext();
        if (!captureView.IsValid())
            throw std::logic_error("Editor presentation view is not initialized");
        const uint64_t generation = captureView.revision;
        captureView.source = captureView.id;
        captureView.id = rhi::AllocateRenderViewId();
        captureView.kind = rhi::RenderViewKind::Capture;
        captureView.output = rhi::RenderOutputKind::Readback;
        captureView.color = {};
        captureView.depth = {};
        captureView.motion = {};
        const uint64_t captureId = m_captureService->Request(source, captureView, generation, m_frameCount, outputPath);
        m_pendingCaptures.push_back({captureId, source, generation});
        RequestFullSpeedFrame();
        return captureId;
    }
    if (source == CaptureSource::Game) {
        const auto worldId = PrimaryScreenWorldId();
        if (!worldId)
            throw std::logic_error("The active runtime group has no World screen output");
        const auto output = GameScreens().Touch(worldId);
        const auto sample = AcquireGameScreenOutput(worldId);
        const auto frozen = SceneRenderBridge::Instance().AcquireLatestDisplayPublication(worldId);
        const auto config =
            !sample && frozen && frozen->screenConfig ? frozen->screenConfig->config : GameScreens().Config(worldId);
        const auto generation = sample                           ? sample->generation
                                : frozen && frozen->screenConfig ? frozen->screenConfig->generation
                                                                 : output->generation;
        rhi::RenderViewContext view;
        view.id = rhi::AllocateRenderViewId();
        view.source = output->id;
        view.device = m_vkCore->GetDeviceContext().GetDeviceId();
        view.kind = rhi::RenderViewKind::Capture;
        view.output = rhi::RenderOutputKind::Readback;
        view.width = sample ? sample->image->width : config.width;
        view.height = sample ? sample->image->height : config.height;
        view.colorFormat = rhi::PixelFormat::RGBA16SFloat;
        view.revision = generation;
        const auto id = m_captureService->Request(source, view, generation, m_frameCount, outputPath);
        PendingCapture capture;
        capture.id = id;
        capture.source = source;
        capture.sourceGeneration = generation;
        capture.gameWorldId = worldId;
        capture.gameSample = sample;
        m_pendingCaptures.push_back(std::move(capture));
        if (!sample)
            GameScreens().Request("capture/" + std::to_string(id), worldId, config, GameScreenConsumerKind::Required);
        RequestFullSpeedFrame();
        return id;
    }
    if (!m_sceneRenderTarget || !m_sceneRenderTarget->IsReady() || !m_sceneRenderGraph)
        throw std::logic_error("Scene capture source is not initialized");
    auto captureView = m_sceneRenderGraph->GetRenderViewContext();
    const auto generation = m_sceneRenderTargetGeneration;
    captureView.source = captureView.id;
    captureView.id = rhi::AllocateRenderViewId();
    captureView.kind = rhi::RenderViewKind::Capture;
    captureView.output = rhi::RenderOutputKind::Readback;
    captureView.color = {};
    captureView.depth = {};
    captureView.motion = {};
    const auto captureId = m_captureService->Request(source, captureView, generation, m_frameCount, outputPath);
    m_pendingCaptures.push_back({captureId, source, generation});
    RequestFullSpeedFrame();
    return captureId;
}

bool InxRenderer::HasPendingCapture(CaptureSource source, uint64_t cameraId) const
{
    return std::any_of(m_pendingCaptures.begin(), m_pendingCaptures.end(),
                       [source, cameraId](const PendingCapture &capture) {
                           return capture.source == source && capture.cameraComponentId == cameraId;
                       });
}

void InxRenderer::SubmitPendingCaptureReadbacks(bool frameSubmitted)
{
    // DrawFrame may return before submission while acquiring/resizing the surface.
    // Keep requests pending until a real frame submission produces their source.
    if (!m_captureService || m_pendingCaptures.empty())
        return;

    const auto sourceWasRendered = [this](const SceneRenderGraph *graph) {
        return graph && graph->HasExecutedCurrentGraph() &&
               std::any_of(m_viewSchedule.order.begin(), m_viewSchedule.order.end(), [this, graph](uint32_t index) {
                   const auto &view = m_scheduledViews[index];
                   return view.graph == graph && view.viewId == graph->GetRenderViewContext().id;
               });
    };

    std::vector<PendingCapture> pending;
    pending.swap(m_pendingCaptures);
    const auto presentationReadback = m_vkCore->ConsumePresentationReadback();
    const std::string presentationError = m_vkCore->ConsumePresentationReadbackError();
    const auto attach = [this](uint64_t id, const SceneRenderTarget &target) {
        (void)m_captureService->AttachReadback(
            id, BeginTargetReadback(m_vkCore->GetResourceManager(), target, vk::ImageReadbackOutput::Mapped),
            m_frameCount);
    };
    for (const PendingCapture &capture : pending) {
        try {
            const auto snapshot = m_captureService->Query(capture.id);
            if (snapshot.status != CaptureStatus::PendingGpu) {
                if (capture.source == CaptureSource::Game)
                    ReleaseGameScreenOutput("capture/" + std::to_string(capture.id));
                continue;
            }
            if (!frameSubmitted && capture.source != CaptureSource::Game) {
                m_pendingCaptures.push_back(capture);
                continue;
            }
            if (capture.source == CaptureSource::Camera) {
                const auto found = m_gameRenderGraphs.find(capture.cameraComponentId);
                if (found == m_gameRenderGraphs.end() || !found->second->HasOutputTexture() ||
                    found->second->GetRenderViewContext().id != snapshot.view.source ||
                    found->second->GetRenderViewContext().revision != capture.sourceGeneration) {
                    m_captureService->Fail(capture.id, "Camera output changed before capture submission");
                    continue;
                }
                if (!sourceWasRendered(found->second.get())) {
                    m_captureService->Fail(capture.id, "Camera capture source was not rendered in the submitted frame");
                    continue;
                }
                attach(capture.id, *found->second->GetOutputTarget());
                continue;
            }
            if (capture.source == CaptureSource::Editor) {
                const uint64_t currentGeneration = m_vkCore->GetPresentationViewContext().revision;
                if (capture.sourceGeneration != currentGeneration) {
                    m_captureService->InvalidateSource(capture.source, currentGeneration);
                    continue;
                }
                if (!presentationError.empty()) {
                    m_captureService->Fail(capture.id, presentationError);
                    continue;
                }
                if (!presentationReadback) {
                    m_pendingCaptures.push_back(capture);
                    RequestFullSpeedFrame();
                    continue;
                }
                (void)m_captureService->AttachReadback(capture.id, presentationReadback, m_frameCount);
                continue;
            }
            if (capture.source == CaptureSource::Game) {
                const auto sample =
                    capture.gameSample ? capture.gameSample : AcquireGameScreenOutput(capture.gameWorldId);
                const auto output = GameScreens().Find(capture.gameWorldId);
                if (!sample && !output) {
                    m_captureService->Fail(capture.id,
                                           "Game capture World retired before producing a completed sample");
                    ReleaseGameScreenOutput("capture/" + std::to_string(capture.id));
                } else if (!sample) {
                    if (!output->error.empty()) {
                        m_captureService->Fail(capture.id, output->error);
                        ReleaseGameScreenOutput("capture/" + std::to_string(capture.id));
                    } else {
                        m_pendingCaptures.push_back(capture);
                    }
                } else if (sample->worldId != capture.gameWorldId ||
                           sample->generation != capture.sourceGeneration) {
                    m_captureService->Fail(capture.id,
                                           "Game capture completed sample does not match its requested source");
                    ReleaseGameScreenOutput("capture/" + std::to_string(capture.id));
                } else {
                    SceneRenderTarget target(m_vkCore.get());
                    target.BindAttachments(sample->image);
                    attach(capture.id, target);
                    m_vkCore->GetRetirementQueue().Retire([sample] {});
                    ReleaseGameScreenOutput("capture/" + std::to_string(capture.id));
                }
                continue;
            }
            if (capture.sourceGeneration != m_sceneRenderTargetGeneration) {
                m_captureService->InvalidateSource(capture.source, m_sceneRenderTargetGeneration);
                continue;
            }
            const auto *graph = m_sceneRenderGraph.get();
            if (!graph || !m_sceneRenderTarget || !m_sceneRenderTarget->IsReady() ||
                graph->GetRenderViewContext().id != snapshot.view.source) {
                m_captureService->Fail(capture.id, "Capture source render view changed before submission");
                continue;
            }
            if (!sourceWasRendered(graph)) {
                // The first renderer submission can present the editor UI before the Scene graph runs.
                if (!graph->HasRejectedOutput() &&
                    (!graph->HasExecutedCurrentGraph() || graph->HasPendingBufferInputs())) {
                    m_pendingCaptures.push_back(capture);
                    RequestFullSpeedFrame();
                } else {
                    m_captureService->Fail(capture.id, "Capture source was not rendered in the submitted frame");
                }
                continue;
            }
            attach(capture.id, *m_sceneRenderTarget);
        } catch (const std::exception &exc) {
            const std::string error = std::string("Capture readback submission failed: ") + exc.what();
            INXLOG_ERROR(error);
            m_captureService->Fail(capture.id, error);
        }
    }
}

CaptureSnapshot InxRenderer::QueryCapture(uint64_t captureId) const
{
    if (!m_captureService)
        throw std::logic_error("Capture service is not initialized");
    return m_captureService->Query(captureId);
}

void InxRenderer::SetCaptureCompletionCallback(std::function<void(uint64_t)> callback)
{
    if (!m_captureService)
        throw std::logic_error("Capture service is not initialized");
    m_captureService->SetCompletionCallback(std::move(callback));
}

bool InxRenderer::CancelCapture(uint64_t captureId)
{
    if (!m_captureService || !m_captureService->Cancel(captureId))
        return false;
    m_pendingCaptures.erase(
        std::remove_if(m_pendingCaptures.begin(), m_pendingCaptures.end(),
                       [captureId](const PendingCapture &capture) { return capture.id == captureId; }),
        m_pendingCaptures.end());
    return true;
}

uint64_t InxRenderer::RequestScenePick(float x, float y, float viewportWidth, float viewportHeight)
{
    if (!m_scenePickingService || GetSceneTextureId() == 0)
        return 0;
    const uint64_t requestId = m_scenePickingService->Request(x, y, viewportWidth, viewportHeight);
    if (requestId != 0)
        RequestFullSpeedFrame();
    return requestId;
}

ScenePickSnapshot InxRenderer::QueryScenePick(uint64_t requestId) const
{
    if (!m_scenePickingService)
        return {requestId, ScenePickStatus::Unknown, 0, "Scene picking service is unavailable"};
    return m_scenePickingService->Query(requestId);
}

void InxRenderer::ResizeSceneRenderTarget(uint32_t width, uint32_t height)
{
    if (m_sceneRenderTarget && width > 0 && height > 0 &&
        (width != m_sceneRenderTarget->GetWidth() || height != m_sceneRenderTarget->GetHeight())) {
        if (auto retired = ReplaceSceneRenderTarget(width, height))
            m_replacedViewTargets.push_back(std::move(retired));
    }
}

std::unique_ptr<SceneRenderTarget> InxRenderer::ReplaceSceneRenderTarget(uint32_t width, uint32_t height)
{
    auto replacementTarget = std::make_unique<SceneRenderTarget>(m_vkCore.get());
    replacementTarget->SetMsaaSampleCount(m_sceneRenderTarget->GetMsaaSampleCount());
    if (!replacementTarget->Initialize(width, height)) {
        INXLOG_ERROR("Failed to prepare replacement Scene render target for resize to ", width, "x", height,
                     "; keeping the current generation.");
        return {};
    }

    std::unique_ptr<OutlineRenderer> replacementOutline;
    if (m_outlineRenderer) {
        replacementOutline = std::make_unique<OutlineRenderer>();
        if (m_outlineRenderer->IsReady() && !replacementOutline->Initialize(m_vkCore.get(), replacementTarget.get())) {
            const rhi::SubmissionSerial failedCandidateEpoch =
                m_vkCore->GetBackendContext().Queues().GetLastReservedCompletionEpoch();
            replacementTarget->RetireResourcesAfter(m_vkCore->GetRetirementQueue(), failedCandidateEpoch);
            INXLOG_ERROR("Failed to prepare replacement Outline generation for Scene resize to ", width, "x", height,
                         "; keeping the current generation.");
            return {};
        }
    }

    const rhi::SubmissionSerial cutoverEpoch = m_vkCore->GetBackendContext().Queues().GetLastReservedCompletionEpoch();
    if (m_sceneRenderGraph)
        m_sceneRenderGraph->InvalidateBeforeTargetReplacement();

    std::unique_ptr<SceneRenderTarget> retiredTarget = std::move(m_sceneRenderTarget);
    std::unique_ptr<OutlineRenderer> retiredOutline = std::move(m_outlineRenderer);
    m_sceneRenderTarget = std::move(replacementTarget);
    m_outlineRenderer = std::move(replacementOutline);
    if (m_sceneRenderGraph)
        m_sceneRenderGraph->ReplaceSceneTarget(m_sceneRenderTarget.get());

    auto &retirementQueue = m_vkCore->GetRetirementQueue();
    if (retiredOutline) {
        std::shared_ptr<OutlineRenderer> retired(retiredOutline.release());
        retirementQueue.RetireAfter(cutoverEpoch, [retired = std::move(retired)] { retired->Cleanup(false); });
    }

    ++m_sceneRenderTargetGeneration;
    if (m_captureService)
        m_captureService->InvalidateSource(CaptureSource::Scene, m_sceneRenderTargetGeneration);
    // Update aspect ratio for projection matrix calculation
    if (m_vkCore) {
        m_vkCore->SetSceneRenderTargetSize(width, height);
    }

    // Update scene camera aspect ratio
    SceneRenderBridge::Instance().OnWindowResize(width, height);
    if (m_gui)
        m_gui->RequestFrame();
    return retiredTarget;
}

void InxRenderer::SetShowGrid(bool show)
{
    if (m_editorGizmos) {
        m_editorGizmos->SetShowGrid(show);
        // Grid visibility change takes effect on next frame via SRP Submit()
    }
}

bool InxRenderer::IsShowGrid() const
{
    return m_editorGizmos ? m_editorGizmos->IsShowGrid() : false;
}

EditorGizmos &InxRenderer::GetEditorGizmos()
{
    if (!m_editorGizmos) {
        m_editorGizmos = std::make_unique<EditorGizmos>();
    }
    return *m_editorGizmos;
}

EditorTools *InxRenderer::GetEditorTools()
{
    return m_editorTools.get();
}

GizmosDrawCallBuffer *InxRenderer::GetGizmosDrawCallBuffer()
{
    return m_componentGizmos.get();
}

particle::ParticleGpuDrawRegistry *InxRenderer::GetParticleGpuDrawRegistry()
{
    return m_particleGpuDrawRegistry.get();
}

particle::ParticleGpuSystemManager *InxRenderer::GetParticleGpuSystemManager()
{
    if (m_particleGpuSystemManager)
        return m_particleGpuSystemManager.get();
    if (m_particleGpuSystemManagerInitializationAttempted || !m_vkCore || !m_particleGpuDrawRegistry)
        return nullptr;

    m_particleGpuSystemManagerInitializationAttempted = true;
    auto manager = std::make_unique<particle::ParticleGpuSystemManager>();
    auto particleTextureResolver = [core = m_vkCore.get()](const std::string &textureGuid,
                                                           const std::string &bindingName,
                                                           particle::GpuParticleTextureRequest) {
        particle::GpuBillboardTextureLease lease;
        TextureResolveResult resolved;
        if (textureGuid.empty() || textureGuid == "white" || textureGuid == "black" || textureGuid == "normal") {
            // SurfaceBinding already resolves ShaderInfo defaults. A property's
            // spelling must never change the meaning of its texture value.
            const char *textureKey = textureGuid == "normal"  ? "_default_normal"
                                     : textureGuid == "black" ? "_default_black"
                                                              : "white";
            auto residentSlot = core->GetTextureCache().Find(textureKey);
            auto resident = residentSlot ? residentSlot->Acquire() : nullptr;
            if (!resident || !resident->IsValid()) {
                lease.status = particle::GpuBillboardTextureStatus::Pending;
                return lease;
            }
            resolved.status = TextureResolveStatus::Ready;
            resolved.binding.gpuSlot = std::move(residentSlot);
            resolved.binding.gpuView = std::move(resident);
        } else {
            resolved = core->ResolveTextureForMaterial(textureGuid, bindingName, nullptr, false);
        }

        if (resolved.status == TextureResolveStatus::Pending) {
            lease.status = particle::GpuBillboardTextureStatus::Pending;
            return lease;
        }
        if (resolved.status != TextureResolveStatus::Ready || !resolved.binding.gpuView ||
            !resolved.binding.gpuView->IsValid()) {
            lease.status = particle::GpuBillboardTextureStatus::Failed;
            return lease;
        }
        lease.texture = resolved.binding.gpuView->GetView();
        lease.sampler = resolved.binding.gpuView->GetSampler();
        lease.gpuSlot = std::move(resolved.binding.gpuSlot);
        lease.gpuView = std::move(resolved.binding.gpuView);
        lease.status = particle::GpuBillboardTextureStatus::Ready;
        return lease;
    };
    auto particleVectorFieldTextureResolver = [core = m_vkCore.get()](const std::string &textureGuid,
                                                                      bool linearFiltering, bool repeat,
                                                                      particle::GpuParticleTextureRequest) {
        particle::GpuBillboardTextureLease lease;
        auto resolved = core->ResolveTextureForVectorField(textureGuid, linearFiltering, repeat, false);
        if (resolved.status == TextureResolveStatus::Pending) {
            lease.status = particle::GpuBillboardTextureStatus::Pending;
            return lease;
        }
        if (resolved.status != TextureResolveStatus::Ready || !resolved.binding.gpuView ||
            !resolved.binding.gpuView->IsValid()) {
            lease.status = particle::GpuBillboardTextureStatus::Failed;
            return lease;
        }
        lease.texture = resolved.binding.gpuView->GetView();
        lease.sampler = resolved.binding.gpuView->GetSampler();
        lease.gpuSlot = std::move(resolved.binding.gpuSlot);
        lease.gpuView = std::move(resolved.binding.gpuView);
        lease.status = particle::GpuBillboardTextureStatus::Ready;
        return lease;
    };
    CompiledParticleProgramBundle programs;
    if (m_particleProgramBootstrap) {
        JobSystem::Get().WaitPassive(m_particleProgramBootstrap->job);
        programs = std::move(m_particleProgramBootstrap->programs);
        m_particleProgramBootstrap.reset();
    } else {
        programs = CompileParticleProgramBundle();
    }
    if (!programs.IsValid()) {
        INXLOG_ERROR("Failed to compile one or more GPU particle support programs");
        return nullptr;
    }
    if (!manager->Initialize(m_vkCore->GetDeviceContext(), m_vkCore->GetPipelineManager(),
                             m_vkCore->GetResourceManager(), m_vkCore->GetRetirementQueue(), *m_particleGpuDrawRegistry,
                             std::move(particleTextureResolver), std::move(particleVectorFieldTextureResolver),
                             particle::ResolveSceneSkinnedMeshSource, programs.sort.View(), programs.cull.View(),
                             programs.bounds.View(), programs.migration.View(), programs.spawn.View(),
                             programs.ribbonTopology.View(), programs.stateGather, programs.graphics)) {
        INXLOG_ERROR("Failed to initialize the GPU particle system manager");
        return nullptr;
    }
    if (m_frameWorkOwner)
        manager->RegisterMeshUploadWork(*m_frameWorkOwner);
    m_particleGpuSystemManager = std::move(manager);
    return m_particleGpuSystemManager.get();
}

void InxRenderer::UpdateParticleCollisionScene()
{
    if (!m_particleGpuSystemManager || !m_particleGpuSystemManager->RequiresCollisionScene()) {
        m_particleCollisionConsumer.reset();
        // No immediately preceding collision consumer exists across this gap.
        m_particleCollisionAcceptedDevice.reset();
        m_particleCollisionPendingDevice.reset();
        m_particleCollisionSourceScene = nullptr;
        m_particleCollisionEmpty = false;
        return;
    }

    Scene *scene = SceneManager::Instance().GetActiveScene();
    if (scene && scene->GetRuntimeWorld()->GetPhysicsBackend() != PhysicsBackend::GPU)
        scene = nullptr;
    if (!scene && m_particleCollisionEmpty)
        return;
    if (scene != m_particleCollisionSourceScene) {
        m_particleCollisionConsumer.reset();
        m_particleCollisionAcceptedDevice.reset();
        m_particleCollisionPendingDevice.reset();
    }
    if (m_particleCollisionPendingDevice &&
        m_particleGpuSystemManager->CollisionSceneRevision() == m_particleCollisionPendingDevice->revision) {
        // Only an actually accepted particle submission advances history.
        m_particleCollisionAcceptedDevice = std::move(m_particleCollisionPendingDevice);
    }
    if (m_particleCollisionPendingDevice)
        return; // Rejected/unrecorded publication remains available for retry.

    particle::GpuParticleCollisionSceneSnapshot snapshot;
    if (m_particleCollisionPublishedRevision == std::numeric_limits<uint64_t>::max())
        throw std::overflow_error("GPU particle collision publication revision exhausted");
    snapshot.revision = ++m_particleCollisionPublishedRevision;
    snapshot.topologyRevision = 1;
    if (scene) {
        // One owner-controlled operation selects the immutable publication,
        // gathers its device state and projects the particle table on the GPU.
        // The renderer never downloads poses or consults live Collider material.
        if (!m_particleCollisionConsumer)
            m_particleCollisionConsumer = std::make_shared<uint8_t>(0);
        snapshot.device = PhysicsWorld::Instance().PrepareParticleCollisionScene(
            *scene, m_particleCollisionAcceptedDevice, snapshot.revision, m_particleCollisionConsumer);
        if (!snapshot.device)
            throw std::runtime_error("GPU particle collision export returned no device publication");
        snapshot.topologyRevision = snapshot.device->topologyRevision;
    }
    std::string error;
    if (!m_particleGpuSystemManager->PublishCollisionScene(snapshot, &error))
        throw std::runtime_error("Failed to publish GPU particle collision scene: " + error);
    m_particleCollisionSourceScene = scene;
    m_particleCollisionEmpty = !scene;
    m_particleCollisionPendingDevice = std::move(snapshot.device);
}

uint32_t InxRenderer::GetMaxFramesInFlight() const noexcept
{
    return m_vkCore ? m_vkCore->GetMaxFramesInFlight() : 0;
}

bool InxRenderer::RefreshMaterialPipeline(std::shared_ptr<InxMaterial> material)
{
    INXLOG_DEBUG("RefreshMaterialPipeline called");

    if (!material) {
        INXLOG_ERROR("RefreshMaterialPipeline: material is null");
        return false;
    }

    INXLOG_DEBUG("RefreshMaterialPipeline: material name = ", material->GetName());

    if (!m_vkCore) {
        INXLOG_ERROR("RefreshMaterialPipeline: VkCore is null");
        return false;
    }

    std::shared_ptr<const ShaderProgramArtifact> shaderProgram;
    try {
        shaderProgram = ResolveShaderProgramArtifact(material, std::nullopt);
    } catch (const ShaderProgramSelectionError &) {
        return m_vkCore->RefreshMaterialPipeline(material);
    }

    // Get shader names from material
    const std::string &vertName = material->GetVertShaderName();
    const std::string &fragName = material->GetFragShaderName();

    INXLOG_DEBUG("RefreshMaterialPipeline: vert='", vertName, "' frag='", fragName, "'");

    if (fragName.empty()) {
        INXLOG_ERROR("RefreshMaterialPipeline: fragment shader name is empty");
        return false;
    }

    bool refreshed = true;
    if (!shaderProgram || shaderProgram->domain != ShaderProgramDomain::ParticleSprite)
        refreshed = m_vkCore->RefreshMaterialPipeline(material);

    if (m_particleGpuSystemManager) {
        std::string particleError;
        if (!m_particleGpuSystemManager->RefreshMaterialProgram(material, shaderProgram, &particleError)) {
            INXLOG_ERROR("RefreshMaterialPipeline: ", particleError);
            refreshed = false;
        }
    }
    return refreshed;
}

std::shared_ptr<PreviewImage> InxRenderer::BeginMaterialPreviewGPU(const std::shared_ptr<InxMaterial> &material,
                                                                   int size, bool &progressed, bool *texturePending)
{
    if (texturePending)
        *texturePending = false;
    if (!m_vkCore || !material)
        return nullptr;
    // A material sphere is mesh geometry. UI and particle programs have their
    // own vertex/descriptor contract and are represented by the static CPU
    // thumbnail instead of being published into a mesh preview pipeline.
    if (!CanPreviewMaterialOnMesh(material))
        return nullptr;
    return m_vkCore->BeginMaterialPreviewGPU(material, size, progressed, texturePending);
}

bool InxRenderer::PrepareMeshPreviewMaterials(const std::vector<std::shared_ptr<InxMaterial>> &sources,
                                              std::vector<std::shared_ptr<InxMaterial>> &prepared, bool &progressed)
{
    if (!m_vkCore)
        return false;
    return m_vkCore->PrepareMeshPreviewMaterials(sources, prepared, progressed);
}

std::shared_ptr<PreviewImage>
InxRenderer::BeginMeshPreviewGPU(const InxMesh &mesh, const std::vector<std::shared_ptr<InxMaterial>> &materials,
                                 int size, std::shared_ptr<PreviewGeometryUpload> &geometry, bool &progressed,
                                 bool &materialsChanged)
{
    return m_vkCore ? m_vkCore->BeginMeshPreviewGPU(mesh, materials, size, geometry, progressed, materialsChanged)
                    : nullptr;
}

uint64_t InxRenderer::PublishPreviewImageForImGui(const std::string &name, const std::shared_ptr<PreviewImage> &image)
{
    if (!m_gui || !image || !image->IsComplete())
        return 0;
    return m_gui->PublishTextureViewForImGui(name, image->texture, false, image->texture->GetResidentBytes());
}

uint64_t InxRenderer::RenderMeshPreviewGPUImGuiCamera(const InxMesh &mesh,
                                                      const std::vector<std::shared_ptr<InxMaterial>> &materials,
                                                      int size, const glm::mat4 &view, const glm::mat4 &proj,
                                                      const glm::vec3 &cameraPos,
                                                      std::shared_ptr<PreviewGeometryUpload> &geometry,
                                                      bool &progressed, bool cloneMaterials)
{
    if (!m_vkCore)
        return 0;
    return m_vkCore->RenderMeshPreviewGPUImGuiCamera(mesh, materials, size, view, proj, cameraPos, geometry, progressed,
                                                     cloneMaterials);
}

uint64_t InxRenderer::GetMeshPreviewDisplayTextureId() const
{
    return m_vkCore ? m_vkCore->GetMeshPreviewDisplayTextureId() : 0;
}

uint64_t InxRenderer::RenderModelAnimationPreview(const std::shared_ptr<InxMesh> &mesh, const std::string &take,
                                                  float seconds, int size, uint64_t dependencyRevision)
{
    return m_vkCore ? m_vkCore->RenderModelAnimationPreview(mesh, take, seconds, size, dependencyRevision) : 0;
}

void InxRenderer::InvalidateShaderCache(const std::string &shaderId, const std::string &shaderType)
{
    INXLOG_DEBUG("InvalidateShaderCache called: ", shaderId);

    if (!m_vkCore) {
        INXLOG_ERROR("InvalidateShaderCache: VkCore is null");
        return;
    }

    // Fullscreen RenderEffect pipelines are not part of the material cache.
    // Retire their old shader revision before publishing the replacement raw
    // module so the next graph record cannot silently keep the old effect.
    if (m_sceneRenderGraph)
        m_sceneRenderGraph->InvalidateFullscreenShader(shaderId);
    for (auto &[cameraId, graph] : m_gameRenderGraphs) {
        (void)cameraId;
        graph->InvalidateFullscreenShader(shaderId);
    }

    m_vkCore->InvalidateShaderCache(shaderId, shaderType);
}

void InxRenderer::InvalidateTextureCache(const std::string &texturePath)
{
    INXLOG_DEBUG("InvalidateTextureCache called: ", texturePath);

    if (!m_vkCore) {
        INXLOG_ERROR("InvalidateTextureCache: VkCore is null");
        return;
    }

    m_vkCore->InvalidateTextureCache(texturePath);
    if (m_particleGpuSystemManager)
        m_particleGpuSystemManager->InvalidateTextureAssets(texturePath);
}

void InxRenderer::InvalidateMeshCache(const std::string &meshGuid)
{
    if (m_vkCore)
        m_vkCore->InvalidateMeshCache(meshGuid);
}

void InxRenderer::RemoveMaterialPipeline(const std::string &materialName)
{
    if (!m_vkCore) {
        INXLOG_ERROR("RemoveMaterialPipeline: VkCore is null");
        return;
    }
    m_vkCore->RemoveMaterialPipeline(materialName);
}

SceneRenderGraph *InxRenderer::GetSceneRenderGraph()
{
    return m_sceneRenderGraph.get();
}

std::shared_ptr<GraphEventInterest> InxRenderer::WatchGraphEvents(const std::string &label)
{
    if (const auto existing = m_graphEventInterests.find(label); existing != m_graphEventInterests.end())
        if (auto interest = existing->second.lock())
            return interest;
    for (auto entry = m_graphEventInterests.begin(); entry != m_graphEventInterests.end();) {
        if (entry->second.expired())
            entry = m_graphEventInterests.erase(entry);
        else
            ++entry;
    }
    auto interest = std::make_shared<GraphEventInterest>();
    m_graphEventInterests.emplace(label, interest);
    return interest;
}

GraphEventQueue InxRenderer::TakeGraphEvents()
{
    GraphEventQueue events;
    events.splice(events.end(), m_graphEvents);
    return events;
}

SceneRenderGraph *InxRenderer::GetCameraRenderGraph(uint64_t cameraComponentId)
{
    if (cameraComponentId == 0)
        return m_gameRenderGraph;
    const auto found = m_gameRenderGraphs.find(cameraComponentId);
    return found == m_gameRenderGraphs.end() ? nullptr : found->second.get();
}

uint64_t InxRenderer::RequestGpuParticleViewDiagnostics(bool gameView, uint64_t graphInstanceId,
                                                        uint64_t cameraComponentId)
{
    SceneRenderGraph *graph = m_sceneRenderGraph.get();
    if (gameView) {
        (void)FindGameCamerasCached();
        if (cameraComponentId == 0) {
            graph = m_gameRenderGraph;
        } else if (const auto found = m_gameRenderGraphs.find(cameraComponentId); found != m_gameRenderGraphs.end()) {
            graph = found->second.get();
        } else {
            graph = nullptr;
        }
    } else if (cameraComponentId != 0) {
        return 0;
    }
    return graph ? graph->RequestParticleViewDiagnostics(graphInstanceId) : 0;
}

particle::GpuParticleViewDiagnosticSnapshot
InxRenderer::QueryGpuParticleViewDiagnostics(bool gameView, uint64_t requestId, uint64_t cameraComponentId) const
{
    const SceneRenderGraph *graph = m_sceneRenderGraph.get();
    uint64_t resolvedCameraComponentId = 0;
    if (gameView) {
        if (cameraComponentId == 0) {
            graph = m_gameRenderGraph;
            resolvedCameraComponentId = m_cachedGameCamera ? m_cachedGameCamera->cameraId : 0;
        } else if (const auto found = m_gameRenderGraphs.find(cameraComponentId); found != m_gameRenderGraphs.end()) {
            graph = found->second.get();
            resolvedCameraComponentId = cameraComponentId;
        } else {
            graph = nullptr;
        }
    } else if (cameraComponentId != 0) {
        graph = nullptr;
    }
    if (!graph)
        return {};
    auto snapshot = graph->QueryParticleViewDiagnostics(requestId);
    snapshot.cameraComponentId = resolvedCameraComponentId;
    snapshot.renderViewId = graph->GetRenderViewContext().id;
    return snapshot;
}

void InxRenderer::SetRenderPipeline(std::shared_ptr<RenderPipelineCallback> pipeline)
{
    // Dispose the old pipeline if replacing
    if (m_renderPipeline) {
        m_renderPipeline->Dispose();
    }
    m_renderPipeline = std::move(pipeline);
    ++m_renderPolicyRevision;
    if (m_gameScreenOutputs)
        m_gameScreenOutputs->InvalidatePresentation();
    m_runtimeViewPlansDirty = true;

    if (m_renderPipeline) {
        INXLOG_INFO("Render pipeline set (Python SRP path active)");
    } else {
        INXLOG_INFO("Render pipeline cleared (C++ default path active)");
    }
}

void InxRenderer::InvalidateTemporalHistory(bool sceneView, bool gameView)
{
    bool invalidated = false;
    if (sceneView && m_sceneRenderGraph) {
        m_sceneRenderGraph->InvalidateTemporalHistory();
        invalidated = true;
    }
    if (gameView) {
        for (auto &[cameraId, graph] : m_gameRenderGraphs) {
            (void)cameraId;
            graph->InvalidateTemporalHistory();
            invalidated = true;
        }
    }
    if (invalidated)
        ++m_temporalHistoryInvalidationCount;
}

void InxRenderer::ConsumeSceneTemporalDiscontinuity()
{
    const auto *world = SceneRenderBridge::Instance().GetEditorViewedWorld();
    if (!world)
        return; // The successor owns the reset once its view is selected.
    const auto *scene = world->scenes.active;
    const uint64_t worldId = world->id;
    const uint64_t revision = scene ? scene->GetTemporalDiscontinuityRevision() : 0;
    if (worldId == m_temporalHistoryWorldId && revision == m_observedSceneTemporalDiscontinuityRevision)
        return;
    m_temporalHistoryWorldId = worldId;
    m_observedSceneTemporalDiscontinuityRevision = revision;
    InvalidateGpuViewStateForSceneBoundary();
}

void InxRenderer::InvalidateGpuViewStateForSceneBoundary()
{
    // This is the authoring Scene-view boundary. Runtime views detect their
    // own camera/temporal revisions in SetCachedCameraView, or retire by World.
    // Primary reorder is not a source/temporal boundary.
    if (m_sceneRenderGraph) {
        auto replacement = std::make_unique<SceneRenderGraph>();
        if (!replacement->Initialize(m_vkCore.get(), m_sceneRenderTarget.get(), rhi::RenderViewKind::Scene))
            throw std::runtime_error("Failed to prepare the authoring Scene view successor");
        replacement->SetParticleGpuDrawRegistry(m_particleGpuDrawRegistry.get());
        replacement->SetScreenUIRenderer(m_screenUIRenderer.get());
        replacement->SetEffectiveMsaaSamples(GetMsaaSamples());
        if (m_sceneViewVisible && m_outlineRenderer)
            replacement->SetOutlineRenderer(m_outlineRenderer.get());
        auto *old = m_sceneRenderGraph.get();
        if (m_vkCore->UsesDrawCalls(&old->GetCachedDrawCalls()) ||
            m_vkCore->UsesShadowDrawCalls(&old->GetCachedShadowDrawCalls())) {
            m_vkCore->SetDrawBufferBindings(nullptr);
            m_vkCore->ReleaseActiveDrawLists();
        }
        m_scheduledViews.erase(std::remove_if(m_scheduledViews.begin(), m_scheduledViews.end(),
                                              [old](const auto &view) { return view.graph == old; }),
                               m_scheduledViews.end());
        m_nextScheduledViews.erase(std::remove_if(m_nextScheduledViews.begin(), m_nextScheduledViews.end(),
                                                  [old](const auto &view) { return view.graph == old; }),
                                   m_nextScheduledViews.end());
        m_viewSchedule = {};
        m_viewScheduleDirty = true;
        std::shared_ptr<SceneRenderGraph> retired(m_sceneRenderGraph.release());
        m_sceneRenderGraph = std::move(replacement);
        const auto epoch = m_vkCore->GetBackendContext().Queues().GetLastReservedCompletionEpoch();
        m_vkCore->GetRetirementQueue().RetireAfter(epoch, [retired = std::move(retired)] {});
    }
}

void InxRenderer::SetSceneViewVisible(bool visible)
{
    if (m_sceneViewVisible == visible)
        return;
    m_sceneViewVisible = visible;
    if (!visible)
        m_sceneCameraPreviewId = 0;

    // Hiding a panel only invalidates its camera-dependent submissions.  The
    // compiled graph description remains authoritative for shared pipeline
    // settings such as the shadow atlas resolution.
    if (!visible && m_sceneRenderGraph) {
        m_sceneRenderGraph->ClearCachedViewSubmission();
    }
}

void InxRenderer::ConfigureScreenUIMaterialResolver(InxScreenUIRenderer &renderer)
{
    renderer.SetAuthoringScreenMaterials(m_authoringScreenMaterials);
    renderer.SetFontTexturePublisher([this] { m_gui->PrepareRuntimeFontTextures(); });
    renderer.SetTexturePublicationAcquire(
        [this](uint64_t textureId) { return m_gui->AcquireScreenUITexturePublication(textureId); });
    renderer.SetMaterialAssetResolver([](const std::string &guid, uint64_t generation) {
        auto material = AssetRegistry::Instance().GetAsset<InxMaterial>(guid);
        if (!material || material->IsDeleted() || material->GetVersion() != generation)
            throw std::runtime_error("UI material GUID is missing or its retained generation is stale: " + guid);
        return std::shared_ptr<const InxMaterial>(std::move(material));
    });
    renderer.SetMaterialTextureResolver(
        [this](const std::string &textureGuid, const std::string &bindingName, const MaterialTextureSampler *sampler) {
            if (!m_vkCore)
                throw std::logic_error("UI material texture resolver requires a live Vulkan core");
            if (textureGuid == "white" || textureGuid == "black" || textureGuid == "normal") {
                const char *key = textureGuid == "normal"  ? "_default_normal"
                                  : textureGuid == "black" ? "_default_black"
                                                           : "white";
                auto slot = m_vkCore->GetTextureCache().Find(key);
                auto &device = m_vkCore->GetDeviceContext().GetRhiDevice();
                return ResolveBuiltinUIMaterialTexture(slot, device, sampler);
            }
            return m_vkCore->ResolveTextureForMaterial(textureGuid, bindingName, sampler);
        });
    renderer.SetMaterialTextureGenerationResolver([](const std::string &textureGuid) -> uint64_t {
        if (textureGuid == "white" || textureGuid == "black" || textureGuid == "normal")
            return 1;
        return AssetRegistry::Instance().GetAssetVersion(textureGuid);
    });
    renderer.SetMaterialProgramAcquire([this](const ShaderProgramKey &key) {
        if (m_vkCore)
            m_vkCore->AcquireUIShaderProgramOwner(key);
    });
    renderer.SetMaterialProgramRelease([this](const ShaderProgramKey &key) {
        if (m_vkCore)
            m_vkCore->ReleaseUIShaderProgramOwner(key);
    });
    renderer.SetMaterialProgramReleaseSweep([this] {
        if (m_vkCore)
            m_vkCore->SweepReleasedUIShaderProgramArtifacts();
    });
    renderer.SetMaterialIdentityValidator([](const std::string &guid, uint64_t generation) {
        const auto material = AssetRegistry::Instance().GetAsset<InxMaterial>(guid);
        return material && !material->IsDeleted() && material->GetVersion() == generation;
    });
    renderer.SetMaterialProgramResolver([this](const std::string &guid, uint64_t generation,
                                               ShaderProgramDomain expectedDomain) {
        auto material = AssetRegistry::Instance().GetAsset<InxMaterial>(guid);
        if (!material || material->IsDeleted() || material->GetVersion() != generation)
            throw UIShaderMaterialError("UI material GUID is missing or its retained generation is stale: " + guid);
        if (!m_uiMaterialShaderValidator)
            throw std::runtime_error("UI material shader publication validator is unavailable for GUID " + guid);
        if (!m_uiMaterialShaderValidator(material, expectedDomain))
            return std::shared_ptr<const ShaderProgramArtifact>{}; // Ordinary UI material uses the built-in pipeline.
        return m_vkCore->ShareShaderProgramArtifact(material->GetShaderStages());
    });
}

void InxRenderer::EnsureScreenUIRenderer()
{
    if (m_screenUIRenderer)
        return;
    if (!m_vkCore || !m_sceneRenderTarget || !m_sceneRenderTarget->IsReady())
        throw std::runtime_error("Screen UI renderer requires the initialized Scene render target");

    auto renderer = std::make_unique<InxScreenUIRenderer>();
    if (!renderer->Initialize(m_vkCore->GetDeviceContext(), m_sceneRenderTarget->GetColorFormat(),
                              m_sceneRenderTarget->GetDepthFormat(), m_sceneRenderTarget->GetMsaaSampleCount(),
                              m_vkCore->GetMaxFramesInFlight(),
                              {m_vkCore->GetPerViewDescSetLayout(), m_vkCore->GetGlobalsDescSetLayout()})) {
        throw std::runtime_error("Failed to initialize the shared Screen UI renderer");
    }
    renderer->SetRetirementQueue(&m_vkCore->GetRetirementQueue());
    renderer->SetTextureUsageValidator(
        [this](uint64_t textureId) { return m_gui && m_gui->TouchImGuiTextureId(textureId); });
    renderer->SetRenderTextureResolver(
        [this](uint64_t textureId) { return m_gui->ResolveImGuiRenderTexture(textureId); });
    renderer->SetTextureColorSpaceQuery(
        [this](uint64_t textureId) { return m_gui->ImGuiTextureNeedsDisplayEncoding(textureId); });
    ConfigureScreenUIMaterialResolver(*renderer);
    m_screenUIRenderer = std::move(renderer);
    if (m_sceneRenderGraph)
        m_sceneRenderGraph->SetScreenUIRenderer(m_screenUIRenderer.get());
}

void InxRenderer::SetGameCameraEnabled(bool enabled)
{
    if (m_gameCameraEnabled == enabled)
        return;
    m_gameCameraEnabled = enabled;
    SyncPrimaryScreenRequest();
}

InxScreenUIRenderer *InxRenderer::GetScreenUIRenderer()
{
    return m_screenUIRenderer.get();
}

// ============================================================================
// MSAA Configuration
// ============================================================================

uint32_t InxRenderer::GetSupportedMsaaSampleMask() const
{
    if (!m_vkCore)
        return 0;
    const VkFormat colorFormat =
        m_sceneRenderTarget ? m_sceneRenderTarget->GetColorFormat() : VK_FORMAT_R16G16B16A16_SFLOAT;
    const VkFormat depthFormat =
        m_sceneRenderTarget ? m_sceneRenderTarget->GetDepthFormat() : m_vkCore->GetDeviceContext().FindDepthFormat();
    const auto &deviceContext = m_vkCore->GetDeviceContext();
    const auto colorSamples = deviceContext.GetImageSampleCountMask(colorFormat, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                                                                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    const auto resolveSamples = deviceContext.GetImageSampleCountMask(
        colorFormat, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    const auto depthSamples =
        deviceContext.GetImageSampleCountMask(depthFormat, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
    return GetSceneTargetSampleCountMask(colorSamples, resolveSamples, depthSamples);
}

void InxRenderer::SetMsaaSamples(int samples)
{
    if (!ApplyMsaaSamples(samples, "engine API"))
        SetEffectiveGraphMsaaSamples(GetMsaaSamples());
}

bool InxRenderer::ApplyMsaaSamples(int samples, const char *source)
{
    if (!IsValidMsaaSampleCount(samples)) {
        ++m_msaaRejectedRequestCount;
        INXLOG_ERROR("Rejected invalid ", source, " MSAA request ", samples, "x; valid values are 1, 2, 4, and 8.");
        return false;
    }

    const uint32_t supportedMask = GetSupportedMsaaSampleMask();
    if (!SupportsMsaaSampleCount(static_cast<rhi::SampleCountMask>(supportedMask), samples)) {
        ++m_msaaRejectedRequestCount;
        INXLOG_ERROR("Rejected unsupported ", source, " MSAA request ", samples,
                     "x for the HDR color/depth target pair (supported mask=", supportedMask,
                     "). The active setting remains unchanged.");
        return false;
    }

    const VkSampleCountFlagBits vkSamples = rhi::ToVkSampleCount(ToRhiSampleCount(samples));
    const bool sceneAligned = !m_sceneRenderTarget || m_sceneRenderTarget->GetMsaaSampleCount() == vkSamples;
    const bool gameAligned = !m_gameScreenOutputs || m_gameScreenOutputs->Samples() == ToRhiSampleCount(samples);
    const bool materialsAligned = !m_vkCore || m_vkCore->GetMaterialPipelineManager().GetSampleCount() == vkSamples;

    if (sceneAligned && gameAligned && materialsAligned)
        return false;

    std::unique_ptr<SceneRenderTarget> replacementSceneTarget;
    std::unique_ptr<InxScreenUIRenderer> replacementScreenUI;
    std::unique_ptr<OutlineRenderer> replacementOutline;

    auto createReplacement = [this, vkSamples](const SceneRenderTarget &source) {
        auto replacement = std::make_unique<SceneRenderTarget>(m_vkCore.get());
        replacement->SetMsaaSampleCount(vkSamples);
        if (!replacement->Initialize(source.GetWidth(), source.GetHeight(), source.GetFilterMode()))
            replacement.reset();
        return replacement;
    };

    if (!sceneAligned) {
        replacementSceneTarget = createReplacement(*m_sceneRenderTarget);
        if (!replacementSceneTarget) {
            INXLOG_ERROR("Failed to create the replacement Scene target for ", samples,
                         "x MSAA; keeping all current resources.");
            return false;
        }
    }

    if (m_screenUIRenderer && (!sceneAligned || !gameAligned || !materialsAligned)) {
        replacementScreenUI = std::make_unique<InxScreenUIRenderer>();
        const SceneRenderTarget *screenUITarget =
            replacementSceneTarget ? replacementSceneTarget.get() : m_sceneRenderTarget.get();
        if (!replacementScreenUI->Initialize(
                m_vkCore->GetDeviceContext(), screenUITarget->GetColorFormat(), screenUITarget->GetDepthFormat(),
                vkSamples, m_vkCore->GetMaxFramesInFlight(),
                {m_vkCore->GetPerViewDescSetLayout(), m_vkCore->GetGlobalsDescSetLayout()})) {
            INXLOG_ERROR("Failed to create the replacement Screen UI pipeline for ", samples,
                         "x MSAA; keeping all current resources.");
            return false;
        }
        replacementScreenUI->SetRetirementQueue(&m_vkCore->GetRetirementQueue());
        replacementScreenUI->SetTextureUsageValidator(
            [this](uint64_t textureId) { return m_gui && m_gui->TouchImGuiTextureId(textureId); });
        replacementScreenUI->SetRenderTextureResolver(
            [this](uint64_t textureId) { return m_gui->ResolveImGuiRenderTexture(textureId); });
        replacementScreenUI->SetTextureColorSpaceQuery(
            [this](uint64_t textureId) { return m_gui->ImGuiTextureNeedsDisplayEncoding(textureId); });
        ConfigureScreenUIMaterialResolver(*replacementScreenUI);
    }

    if (replacementSceneTarget && m_outlineRenderer) {
        replacementOutline = std::make_unique<OutlineRenderer>();
        if (m_outlineRenderer->IsReady() &&
            !replacementOutline->Initialize(m_vkCore.get(), replacementSceneTarget.get())) {
            INXLOG_ERROR("Failed to prepare the replacement Outline generation for ", samples,
                         "x MSAA; keeping all current resources.");
            return false;
        }
    }

    // No command buffer is submitted after this snapshot and before the
    // generation commit. Every old object therefore shares one cross-queue
    // retirement boundary, including asynchronous particle compute/export.
    const rhi::SubmissionSerial cutoverEpoch = m_vkCore->GetBackendContext().Queues().GetLastReservedCompletionEpoch();

    // Material pipelines are the only fallible part of the publication step.
    // Prepare and commit their complete generation before replacing any live
    // render target so a pipeline build failure leaves the old frame coherent.
    if (m_vkCore && !m_vkCore->CommitMaterialPipelineGeneration(vkSamples)) {
        ++m_msaaRejectedRequestCount;
        INXLOG_ERROR("Failed to prepare the material pipeline generation for ", samples,
                     "x MSAA; keeping the previous setting.");
        return false;
    }

    std::unique_ptr<SceneRenderTarget> retiredSceneTarget;
    std::unique_ptr<InxScreenUIRenderer> retiredScreenUI;
    std::unique_ptr<OutlineRenderer> retiredOutline;

    // Invalidate graphs before publishing replacement target views.
    if (replacementSceneTarget && m_sceneRenderGraph)
        m_sceneRenderGraph->InvalidateBeforeTargetReplacement();
    if (replacementSceneTarget) {
        retiredSceneTarget = std::move(m_sceneRenderTarget);
        m_sceneRenderTarget = std::move(replacementSceneTarget);
        if (m_sceneRenderGraph)
            m_sceneRenderGraph->ReplaceSceneTarget(m_sceneRenderTarget.get());
        ++m_sceneRenderTargetGeneration;
        if (m_captureService)
            m_captureService->InvalidateSource(CaptureSource::Scene, m_sceneRenderTargetGeneration);

        retiredOutline = std::move(m_outlineRenderer);
        m_outlineRenderer = std::move(replacementOutline);
    }
    if (m_gameScreenOutputs && !gameAligned) {
        m_gameScreenOutputs->SetSamples(ToRhiSampleCount(samples));
        ++m_gameRenderTargetGeneration;
        RefreshPrimaryScreenAliases();
    }
    if (replacementScreenUI) {
        replacementScreenUI->AdoptCompletedSnapshots(*m_screenUIRenderer);
        retiredScreenUI = std::move(m_screenUIRenderer);
        m_screenUIRenderer = std::move(replacementScreenUI);
        if (m_sceneRenderGraph)
            m_sceneRenderGraph->SetScreenUIRenderer(m_screenUIRenderer.get());
        m_gameCameraCacheValid = false;
        (void)FindGameCamerasCached();
    }

    auto &retirementQueue = m_vkCore->GetRetirementQueue();
    if (retiredOutline) {
        std::shared_ptr<OutlineRenderer> retired(retiredOutline.release());
        retirementQueue.RetireAfter(cutoverEpoch, [retired = std::move(retired)] { retired->Cleanup(false); });
    }
    if (retiredScreenUI) {
        std::shared_ptr<InxScreenUIRenderer> retired(retiredScreenUI.release());
        retirementQueue.RetireAfter(cutoverEpoch, [retired = std::move(retired)] {});
    }
    if (retiredSceneTarget)
        m_replacedViewTargets.push_back(std::move(retiredSceneTarget));

    // BuildFrame() ran before the MSAA request was observed. Replacing render
    // targets and preview renderers invalidates texture descriptor sets already
    // baked into that ImDrawData. Make the next editor frame rebuild the GUI
    // before it can submit those stale handles.
    if (m_gui)
        m_gui->RequestFrame();

    SetEffectiveGraphMsaaSamples(samples);
    m_runtimeViewPlansDirty = true;
    ++m_msaaReconfigurationCount;
    INXLOG_INFO("Applied ", samples, "x MSAA from ", source,
                " to Scene, Game, material, preview, and Screen UI paths.");
    return true;
}

int InxRenderer::GetMsaaSamples() const
{
    if (m_sceneRenderTarget)
        return static_cast<int>(m_sceneRenderTarget->GetMsaaSampleCount());
    if (m_gameRenderTarget)
        return static_cast<int>(m_gameRenderTarget->GetMsaaSampleCount());
    if (m_vkCore)
        return static_cast<int>(m_vkCore->GetMaterialPipelineManager().GetSampleCount());
    return 4; // default
}

void InxRenderer::SetEffectiveGraphMsaaSamples(int samples)
{
    if (m_sceneRenderGraph)
        m_sceneRenderGraph->SetEffectiveMsaaSamples(samples);
    for (auto &[cameraId, graph] : m_gameRenderGraphs) {
        const auto worldId = m_gameGraphWorlds.at(cameraId);
        const auto admitted = m_gameScreenOutputs ? m_gameScreenOutputs->Admitted(worldId) : nullptr;
        graph->SetEffectiveMsaaSamples(admitted && !graph->HasOutputTexture()
                                           ? static_cast<int>(rhi::ToVkSampleCount(admitted->samples))
                                           : samples);
    }
}

MsaaStateSnapshot InxRenderer::GetMsaaStateSnapshot() const
{
    MsaaStateSnapshot snapshot;
    snapshot.activeSamples = GetMsaaSamples();
    snapshot.sceneRequestedSamples = m_sceneRequestedMsaaSamples;
    snapshot.gameRequestedSamples = m_gameRequestedMsaaSamples;
    snapshot.supportedSampleMask = GetSupportedMsaaSampleMask();
    snapshot.requestConflict = m_msaaRequestConflict;
    snapshot.sceneTargetAligned =
        !m_sceneRenderTarget || static_cast<int>(m_sceneRenderTarget->GetMsaaSampleCount()) == snapshot.activeSamples;
    snapshot.gameTargetAligned =
        !m_gameRenderTarget || static_cast<int>(m_gameRenderTarget->GetMsaaSampleCount()) == snapshot.activeSamples;
    snapshot.materialPipelinesAligned =
        !m_vkCore ||
        static_cast<int>(m_vkCore->GetMaterialPipelineManager().GetSampleCount()) == snapshot.activeSamples;
    snapshot.sceneMsaaColorBytes = m_sceneRenderTarget ? m_sceneRenderTarget->GetMsaaColorResidentBytes() : 0;
    snapshot.gameMsaaColorBytes = m_gameRenderTarget ? m_gameRenderTarget->GetMsaaColorResidentBytes() : 0;
    snapshot.reconfigurationCount = m_msaaReconfigurationCount;
    snapshot.rejectedRequestCount = m_msaaRejectedRequestCount;
    return snapshot;
}

void InxRenderer::SetPresentMode(int mode)
{
    if (m_vkCore) {
        m_vkCore->SetPresentMode(mode);
        RequestFullSpeedFrame();
    }
}

int InxRenderer::GetPresentMode() const
{
    if (m_vkCore)
        return m_vkCore->GetPresentMode();
    return 1; // MAILBOX default
}

// ========================================================================
// Editor Power-Save / Idle Mode
// ========================================================================

void InxRenderer::SetEditorIdleEnabled(bool enabled)
{
    if (m_view)
        m_view->GetIdling().enableIdling = enabled;
}

bool InxRenderer::IsEditorIdleEnabled() const
{
    return m_view ? m_view->GetIdling().enableIdling : false;
}

void InxRenderer::SetEditorIdleFps(float fps)
{
    if (m_view)
        m_view->GetIdling().fpsIdle = fps;
}

float InxRenderer::GetEditorIdleFps() const
{
    return m_view ? m_view->GetIdling().fpsIdle : 0.0f;
}

bool InxRenderer::IsEditorIdling() const
{
    return m_view ? m_view->GetIdling().isIdling : false;
}

void InxRenderer::SetEditorFpsCap(float fps)
{
    if (m_view)
        m_view->GetIdling().editorFpsCap = fps;
}

float InxRenderer::GetEditorFpsCap() const
{
    return m_view ? m_view->GetIdling().editorFpsCap : 0.0f;
}

void InxRenderer::SetPlayFpsCap(float fps)
{
    if (m_view)
        m_view->GetIdling().playFpsCap = std::max(0.0f, fps);
}

float InxRenderer::GetPlayFpsCap() const
{
    return m_view ? m_view->GetIdling().playFpsCap : 0.0f;
}

std::chrono::steady_clock::time_point InxRenderer::GetPlayFrameDeadline() const noexcept
{
    return m_view ? m_view->GetPlayFrameDeadline() : std::chrono::steady_clock::time_point{};
}

void InxRenderer::SetPlayModeRendering(bool play)
{
    const bool changed = m_view && m_view->IsPlayMode() != play;
    if (m_view)
        m_view->SetPlayMode(play);
    if (changed)
        RequestFullSpeedFrame();
}

bool InxRenderer::IsPlayModeRendering() const
{
    return m_view ? m_view->IsPlayMode() : false;
}

void InxRenderer::SetSelectedObjectId(uint64_t objectId)
{
    SetSelectionState(objectId, objectId == 0 ? std::vector<uint64_t>{} : std::vector<uint64_t>{objectId});
}

bool InxRenderer::ShouldDrawSelectionOutline() const
{
    // Rect already describes the selected object's bounds. Rendering the
    // ordinary mesh-selection outline at the same time produces a second,
    // strongly coloured border and obscures the Rect handles.
    return !m_editorTools || m_editorTools->GetToolMode() != EditorTools::ToolMode::Rect;
}

void InxRenderer::SetSelectionState(uint64_t primaryObjectId, const std::vector<uint64_t> &outlineObjectIds)
{
    if (m_selectedObjectId == primaryObjectId && m_selectedOutlineObjectIds == outlineObjectIds)
        return;

    m_selectedObjectId = primaryObjectId;
    m_selectedOutlineObjectIds = outlineObjectIds;

    // Selection changes are editor state publications, not ordinary scene
    // mutations. Publish them to the outline owner immediately so an idle or
    // throttled Scene view cannot keep a stale graph topology until another
    // operation (such as capture) happens to wake rendering.
    if (m_outlineRenderer) {
        if (ShouldDrawSelectionOutline())
            m_outlineRenderer->SetOutlineObjectIds(m_selectedOutlineObjectIds);
        else
            m_outlineRenderer->SetOutlineObjectIds({});
    }
    if (m_sceneRenderGraph)
        m_sceneRenderGraph->SetOutlineRenderer(m_sceneViewVisible ? m_outlineRenderer.get() : nullptr);

    RequestFullSpeedFrame();
}

void InxRenderer::RequestFullSpeedFrame()
{
    if (m_view)
        m_view->RequestFullSpeedFrame();
}

void InxRenderer::RequestExternalWake()
{
    if (m_view)
        m_view->RequestExternalWake();
}

} // namespace infernux
