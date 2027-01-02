/**
 * @file Infernux.cpp
 * @brief Core engine lifecycle, runtime frame driver, initialization, hot-reload, and ImGui layout.
 *
 * Editor camera control -> InfernuxCamera.cpp
 * Scene picking / raycasting -> ScenePicker.cpp
 * Preview worker & material previews -> InfernuxMaterialPreviews.cpp
 * Texture, mesh & timeline cube previews -> InfernuxTextureAndMeshPreviews.cpp
 */

#include "InfernuxPreviewInternal.h"
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
#include <SDL3/SDL.h>
#endif
#include <function/renderer/rhi/RhiBackend.h>
#include <function/renderer/rhi/RhiComputeHost.h>
#include <function/resources/AssetImporter/PluginPageTextureMetadata.h>
#include <function/resources/InxTexture/TextureDecoder.h>
// Explicit includes for types now only forward-declared in InxRenderer.h
#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <function/audio/AudioClipLoader.h>
#include <function/audio/AudioEngine.h>
#include <function/audio/AudioSource.h>
#include <function/editor/SelectionOutline.h>
#include <function/renderer/EditorGizmos.h>
#include <function/renderer/GizmosDrawCallBuffer.h>
#include <function/renderer/SceneRenderGraph.h>
#include <function/renderer/ScriptableRenderContext.h>
#include <function/renderer/gui/EditorGuiLayoutReset.h>
#include <function/renderer/gui/InxGUIContext.h>
#include <function/renderer/gui/InxResourcePreviewer.h>
#include <function/renderer/gui/InxScreenUIRenderer.h>
#include <function/renderer/gui/MeshPreviewPreparation.h>
#include <function/resources/AssetDependencyGraph.h>
#include <function/resources/AssetFormatRegistry.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/AssetRegistry/AssetSource.h>
#include <function/resources/InxFileLoader/InxDefaultLoader.hpp>
#include <function/resources/InxFileLoader/InxPythonScriptLoader.hpp>
#include <function/resources/InxFileLoader/InxTextureLoader.hpp>
#include <function/resources/InxMaterial/MaterialLoader.h>
#include <function/resources/InxMesh/InxMesh.h>
#include <function/resources/InxMesh/MeshLoader.h>
#include <function/resources/InxTexture/InxTexture.h>
#include <function/resources/InxTexture/TextureLoader.h>
#include <function/resources/PhysicMaterial/PhysicMaterialLoader.h>
#include <function/resources/RenderTexture/RenderTextureLoader.h>
#include <function/resources/ShaderAsset/ShaderAsset.h>
#include <function/resources/ShaderAsset/ShaderLoader.h>
#include <function/resources/ShaderAsset/ShaderProgramDiskCache.h>
#include <function/resources/ShaderAsset/SlangCompiler.h>
#include <function/scene/Collider.h>
#include <function/scene/Component.h>
#include <function/scene/ComponentFactory.h>
#include <function/scene/MeshRenderer.h>
#include <function/scene/PrimitiveMeshes.h>
#include <function/scene/SceneDocumentReadCache.h>
#include <function/scene/SceneRenderBridge.h>
#include <function/scene/physics/PhysicsWorld.h>
#include <function/scene/physics/inxphygpu/InxPhyGpuProgramSources.h>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <imgui.h>
#include <imgui_internal.h>
#include <limits>
#include <nlohmann/json.hpp>
#include <platform/filesystem/DocumentStore.h>
#include <platform/filesystem/IoAffinity.h>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <core/config/InxPlatform.h>
#include <core/threading/JobSystem.h>
#include <core/types/ShaderProgramArtifact.h>
#include <function/scene/SkeletonInstance.h>
#include <function/scene/TransformECSStore.h>

namespace infernux
{

namespace
{

std::mutex g_runtimeOwnerMutex;
Infernux *g_runtimeOwner = nullptr;

class ActiveFrameScope
{
  public:
    explicit ActiveFrameScope(bool &active) : m_active(active), m_previous(active)
    {
        m_active = true;
    }
    ~ActiveFrameScope()
    {
        m_active = m_previous;
    }

  private:
    bool &m_active;
    bool m_previous;
};

class FrameOpportunityScope
{
  public:
    explicit FrameOpportunityScope(FrameWorkOwner &owner) : m_owner(owner)
    {
    }
    ~FrameOpportunityScope()
    {
        if (m_owner.IsActive())
            m_owner.EndOpportunity();
    }

  private:
    FrameWorkOwner &m_owner;
};

using json = nlohmann::json;

struct AcceptanceClock
{
    bool enabled = false;
    float fixedDeltaSeconds = 0.0f;
    uint64_t pauseAfterFrame = 0;
};

AcceptanceClock ReadPlayerAcceptanceClock()
{
    const char *fixedDeltaText = std::getenv("_INFERNUX_PLAYER_FIXED_DELTA");
    const char *pauseFrameText = std::getenv("_INFERNUX_PLAYER_PAUSE_AFTER_FRAME");
    const bool hasFixedDelta = fixedDeltaText != nullptr && fixedDeltaText[0] != '\0';
    const bool hasPauseFrame = pauseFrameText != nullptr && pauseFrameText[0] != '\0';
    if (!hasFixedDelta && !hasPauseFrame)
        return {};
    if (std::getenv("_INFERNUX_PLAYER_DEBUG_BUILD") == nullptr ||
        std::string_view(std::getenv("_INFERNUX_PLAYER_DEBUG_BUILD")) != "1") {
        throw std::logic_error("Player acceptance clock is available only in a PlayerDebug build");
    }
    if (!hasFixedDelta || !hasPauseFrame) {
        throw std::invalid_argument("Player acceptance clock requires both _INFERNUX_PLAYER_FIXED_DELTA and "
                                    "_INFERNUX_PLAYER_PAUSE_AFTER_FRAME");
    }

    errno = 0;
    char *fixedDeltaEnd = nullptr;
    const float fixedDelta = std::strtof(fixedDeltaText, &fixedDeltaEnd);
    if (errno != 0 || fixedDeltaEnd == fixedDeltaText || *fixedDeltaEnd != '\0' || !std::isfinite(fixedDelta) ||
        fixedDelta <= 0.0f || fixedDelta > 0.25f) {
        throw std::invalid_argument("_INFERNUX_PLAYER_FIXED_DELTA must be finite and in (0, 0.25]");
    }

    uint64_t pauseAfterFrame = 0;
    const char *pauseFrameEnd = pauseFrameText + std::strlen(pauseFrameText);
    const auto [parsedEnd, parseError] = std::from_chars(pauseFrameText, pauseFrameEnd, pauseAfterFrame, 10);
    if (parseError != std::errc{} || parsedEnd != pauseFrameEnd || pauseAfterFrame == 0) {
        throw std::invalid_argument("_INFERNUX_PLAYER_PAUSE_AFTER_FRAME must be a positive integer");
    }
    return {true, fixedDelta, pauseAfterFrame};
}

std::optional<uint64_t> ParseComponentId(std::string_view value)
{
    uint64_t id = 0;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), id);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || id == 0)
        return std::nullopt;
    return id;
}

template <typename T> T *ResolveDependentComponent(std::string_view guid)
{
    const auto id = ParseComponentId(guid);
    return id ? dynamic_cast<T *>(Component::FindByComponentId(*id)) : nullptr;
}

void RegisterPhysicMaterialAssetCallback()
{
    AssetDependencyGraph::Instance().RegisterCallback(
        ResourceType::PhysicMaterial,
        [](const std::string &dependentGuid, const std::string & /*materialGuid*/, AssetEvent event) {
            auto *collider = ResolveDependentComponent<Collider>(dependentGuid);
            if (!collider)
                return;
            collider->OnPhysicMaterialAssetEvent(event);
        });
}

} // namespace

// ----------------------------------
// Helper method for validation
// ----------------------------------

bool Infernux::CheckEngineValid(const char *operation) const
{
    if (m_isCleanedUp) {
        INXLOG_ERROR("Cannot ", operation, ": Engine has been cleaned up.");
        return false;
    }
    if (m_isCleaningUp) {
        INXLOG_ERROR("Cannot ", operation, ": Engine is cleaning up.");
        return false;
    }
    return true;
}

// ----------------------------------
// Resources handling
// ----------------------------------

AssetDatabase *Infernux::GetAssetDatabase() const
{
    // An uninitialized instance owns its local database, never another
    // runtime's registry. Initialization transfers this unique owner once.
    if (m_assetDatabase)
        return m_assetDatabase.get();
    return m_ownsRuntimeServices ? AssetRegistry::Instance().GetAssetDatabase() : nullptr;
}

std::vector<AssetRuntimeRecord> Infernux::GetAssetRuntimeRecords() const
{
    const auto &registry = AssetRegistry::Instance();
    std::unordered_map<std::string, AssetRuntimeRecord> records;
    for (const auto &published : registry.GetAllPublishedAssetVersions()) {
        auto &record = records[published.guid];
        record.guid = published.guid;
        record.type = published.type;
        record.runtimeVersion = published.runtimeVersion;
    }
    for (const auto &cpu : registry.GetAllAssetResidency()) {
        auto &record = records[cpu.guid];
        record.guid = cpu.guid;
        record.type = cpu.type;
        record.runtimeTypeName = cpu.runtimeTypeName;
        record.runtimeVersion = cpu.runtimeVersion;
        record.cpuResident = true;
        record.cpuBytes = cpu.cpuBytes;
        record.explicitCpuPinCount = cpu.explicitPinCount;
        record.externalCpuReferenceCount = cpu.externalReferenceCount;
        record.cpuEvictable = cpu.evictable;
    }
    if (const auto *renderer = GetRenderer()) {
        for (const auto &gpu : renderer->GetAssetGpuResidency()) {
            auto &record = records[gpu.guid];
            record.guid = gpu.guid;
            if (record.runtimeVersion == 0) {
                record.runtimeVersion = gpu.runtimeVersion;
                record.type = gpu.domain == GpuAssetDomain::Mesh ? ResourceType::Mesh : ResourceType::Texture;
            }
            if (gpu.runtimeVersion != record.runtimeVersion) {
                record.staleGpuBytes += gpu.residentBytes;
                ++record.staleGpuAllocationCount;
                record.gpuVersionSynchronized = false;
                continue;
            }
            if (gpu.pending)
                record.gpuPendingBytes += gpu.residentBytes;
            else
                record.gpuResidentBytes += gpu.residentBytes;
            ++record.gpuAllocationCount;
            record.gpuPinned = record.gpuPinned || gpu.pinned;
        }
    }

    std::vector<AssetRuntimeRecord> result;
    result.reserve(records.size());
    for (auto &[guid, record] : records) {
        (void)guid;
        result.push_back(std::move(record));
    }
    std::sort(result.begin(), result.end(), [](const auto &left, const auto &right) { return left.guid < right.guid; });
    return result;
}

// ----------------------------------
// Lifecycle
// ----------------------------------

void Infernux::AcquireRuntimeServices()
{
    std::lock_guard lock(g_runtimeOwnerMutex);
    if (g_runtimeOwner != nullptr)
        throw std::logic_error("A runtime already owns the process services; clean it up before initializing another");
    if (AssetRegistry::Instance().IsInitialized())
        throw std::logic_error("The asset registry is already owned outside this runtime");
    g_runtimeOwner = this;
    m_ownsRuntimeServices = true;
    SceneManager::Instance().EnsureAuthoringWorld();
    SceneManager::Instance().StartRuntimeClock();
}

void Infernux::StartRuntimeServices()
{
    INXLOG_SET_LEVEL(m_logLevel);
#ifdef INX_PLATFORM_WINDOWS
    // Keep interactive frame pacing on hybrid CPUs (P+E cores) when external tools
    // or unfocused desktop windows would otherwise apply EcoQoS / timer coalescing.
    PROCESS_POWER_THROTTLING_STATE throttling{};
    throttling.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    throttling.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
#ifdef PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION
    throttling.ControlMask |= PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;
#endif
    throttling.StateMask = 0;
    (void)SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &throttling, sizeof(throttling));
#endif
    // Standalone native hosts can provide the worker pool. Borrowing it does
    // not grant this runtime permission to shut it down.
    if (!JobSystem::IsAvailable()) {
        JobSystem::Initialize();
        m_ownsJobSystem = true;
    }
}

void Infernux::ReleaseRuntimeServices() noexcept
{
    std::lock_guard lock(g_runtimeOwnerMutex);
    g_runtimeOwner = nullptr;
    m_ownsRuntimeServices = false;
}

void Infernux::RegisterAssetCallbacks()
{
    RegisterPhysicMaterialAssetCallback();
    // Register asset event callbacks.
    auto &graph = AssetDependencyGraph::Instance();

    graph.RegisterCallback(ResourceType::RenderTexture, [this](const std::string &dependentGuid,
                                                               const std::string &guid, AssetEvent event) {
        if (m_renderer &&
            m_renderer->InvalidateMaterialTextureAssets(dependentGuid, guid, event == AssetEvent::Deleted))
            return;
        uint64_t id = 0;
        const auto [end, error] =
            std::from_chars(dependentGuid.data(), dependentGuid.data() + dependentGuid.size(), id);
        if (error != std::errc{} || end != dependentGuid.data() + dependentGuid.size())
            return;
        auto *camera = dynamic_cast<Camera *>(Component::FindByComponentId(id));
        if (camera && camera->GetTargetTextureGuid() == guid)
            camera->OnTargetTextureAssetChanged(event == AssetEvent::Deleted);
    });

    // Source notifications invalidate live consumers. A material first loaded
    // after the edit resolves its current sources during normal preparation.
    auto residentMaterial = [](const std::string &matGuid) -> std::shared_ptr<InxMaterial> {
        auto &registry = AssetRegistry::Instance();
        return registry.GetAssetType(matGuid) == ResourceType::Material ? registry.GetAsset<InxMaterial>(matGuid)
                                                                        : nullptr;
    };

    graph.RegisterCallback(
        ResourceType::Texture,
        [this, residentMaterial](const std::string &dependentGuid, const std::string &texGuid, AssetEvent event) {
            if (m_renderer &&
                m_renderer->InvalidateMaterialTextureAssets(dependentGuid, texGuid, event == AssetEvent::Deleted))
                return;
            auto mat = residentMaterial(dependentGuid);
            if (mat) {
                if (event == AssetEvent::Deleted) {
                    for (const auto &[propName, prop] : mat->GetAllProperties()) {
                        if (prop.type != MaterialPropertyType::Texture2D)
                            continue;
                        const auto *val = std::get_if<std::string>(&prop.value);
                        if (!val || *val != texGuid)
                            continue;
                        INXLOG_INFO("AssetGraph: texture '", propName, "' is missing for material '", mat->GetName(),
                                    "'; preserving its GUID");
                    }
                }

                if (event == AssetEvent::Deleted || event == AssetEvent::Modified) {
                    mat->MarkPropertiesDirty();
                    if (auto *database = AssetRegistry::Instance().GetAssetDatabase()) {
                        const std::string materialPath = database->GetPathFromGuid(dependentGuid);
                        if (!materialPath.empty())
                            InvalidateMaterialPreviewTask(std::string("mat|") + materialPath);
                    }
                    INXLOG_INFO("AssetGraph: queued descriptor refresh for material '", mat->GetMaterialKey(),
                                "' (texture changed)");
                }
                return;
            }

            auto *renderer = ResolveDependentComponent<MeshRenderer>(dependentGuid);
            if (renderer)
                renderer->OnParameterTextureAssetEvent(texGuid, event);
        });

    graph.RegisterCallback(
        ResourceType::Material, [](const std::string &dependentGuid, const std::string &matGuid, AssetEvent event) {
            if (event != AssetEvent::Deleted && event != AssetEvent::Modified)
                return;
            auto *mr = ResolveDependentComponent<MeshRenderer>(dependentGuid);
            if (!mr)
                return;
            mr->OnMaterialAssetEvent(matGuid, event);
            INXLOG_INFO("AssetGraph: refreshed MeshRenderer material reference without changing GUID");
        });

    graph.RegisterCallback(ResourceType::Mesh,
                           [this](const std::string &dependentGuid, const std::string &meshGuid, AssetEvent event) {
                               if (auto *skeleton = ResolveDependentComponent<SkeletonInstance>(dependentGuid)) {
                                   skeleton->OnModelAssetEvent(meshGuid, event);
                                   return;
                               }
                               auto *mr = ResolveDependentComponent<MeshRenderer>(dependentGuid);
                               if (!mr)
                                   return;
                               mr->OnMeshAssetEvent(meshGuid, event);
                               if (event == AssetEvent::Deleted && m_renderer)
                                   m_renderer->InvalidateMeshCache(meshGuid);
                               if (event != AssetEvent::RuntimeModified)
                                   INXLOG_INFO("AssetGraph: refreshed MeshRenderer mesh state");
                           });

    graph.RegisterCallback(ResourceType::Audio,
                           [](const std::string &dependentGuid, const std::string &audioGuid, AssetEvent event) {
                               if (event != AssetEvent::Deleted && event != AssetEvent::Modified)
                                   return;
                               auto *source = ResolveDependentComponent<AudioSource>(dependentGuid);
                               if (!source)
                                   return;
                               source->OnAudioClipAssetEvent(audioGuid, event);
                               INXLOG_INFO("AssetGraph: refreshed AudioSource clip reference without changing GUID");
                           });

    graph.RegisterCallback(ResourceType::Shader, [this, residentMaterial](const std::string &dependentGuid,
                                                                          const std::string & /*shaderGuid*/,
                                                                          AssetEvent event) {
        if (event != AssetEvent::Modified && event != AssetEvent::Deleted)
            return;
        auto mat = residentMaterial(dependentGuid);
        if (!mat)
            return;
        if (m_renderer) {
            if (auto *ui = m_renderer->GetScreenUIRenderer())
                ui->InvalidateMaterialRejection(dependentGuid);
            if (event == AssetEvent::Deleted)
                m_renderer->InvalidateUIMaterialProgram(mat->GetShaderStages());
        }
        mat->MarkPipelineDirty();
        INXLOG_INFO("AssetGraph: marked material '", mat->GetName(), "' pipeline dirty (shader changed)");
    });
}

void Infernux::RegisterAssetLoaders()
{
    auto &registry = AssetRegistry::Instance();
    registry.RegisterLoader(ResourceType::Material, std::make_unique<MaterialLoader>());
    registry.RegisterLoader(ResourceType::PhysicMaterial, std::make_unique<PhysicMaterialLoader>());
    registry.RegisterLoader(ResourceType::Texture, std::make_unique<TextureLoader>());
    registry.RegisterLoader(ResourceType::Mesh, std::make_unique<MeshLoader>());
    registry.RegisterLoader(ResourceType::Audio, std::make_unique<AudioClipLoader>());
    registry.RegisterLoader(ResourceType::Shader, std::make_unique<ShaderLoader>());
    registry.RegisterLoader(ResourceType::Script, std::make_unique<InxPythonScriptLoader>());
    for (const auto type : {ResourceType::DefaultText, ResourceType::DefaultBinary, ResourceType::RenderEffect,
                            ResourceType::ParticleGraph, ResourceType::DataAsset})
        registry.RegisterLoader(type, std::make_unique<InxDefaultLoader>(type));
    registry.RegisterLoader(ResourceType::RenderTexture,
                            std::make_unique<RenderTextureLoader>(
                                [this](const std::string &guid, const rhi::RenderTextureDesc &description) {
                                    if (m_renderer)
                                        m_renderer->ReconfigureImportedRenderTexture(guid, description);
                                }));
    registry.PopulateAssetDatabaseLoaders();
    m_assetLoadWorkSource = m_frameWork.AddSource(registry.GetAssetLoadWorkSource(m_frameWork));
    m_assetCatalogWorkSource = m_frameWork.AddSource(registry.GetAssetDatabase()->GetCatalogWorkSource(m_frameWork));
    m_documentWriteWorkSource = m_frameWork.AddSource(DocumentStore::BeginFrameWork(m_frameWork));
    m_previewIoWorkSource = m_frameWork.AddSource(GetPreviewIoWorkSource());
    PumpPreviewTasks();
}

Infernux::Infernux(std::string dllPath, RuntimeMode mode)
    : m_runtimeMode(mode), m_builtinPhysicsArchive(JoinPath({dllPath, physics::inxphygpu::InxPhyGpuArchiveFilename})),
      m_isCleanedUp(false)
{
    ComponentFactory::PublishSemanticTypes();
    INXLOG_DEBUG("Create Infernux.");
    m_assetDatabase = std::make_unique<AssetDatabase>();
}

void Infernux::CreateRenderer()
{
    INXLOG_DEBUG("Create Infernux Renderer.");
    m_gpuServices = rhi::CreateBackend();
    if (!m_gpuServices)
        throw std::runtime_error("No graphics backend was linked into this engine build");
    m_renderer = std::make_unique<InxRenderer>(*m_gpuServices);
    m_renderer->SetMaterialShaderDomainInspector(
        [this](const std::shared_ptr<InxMaterial> &material) { return InspectMaterialShaderDomain(material); });
    m_renderer->SetShaderProgramArtifactResolver(
        [this](const std::shared_ptr<InxMaterial> &material, std::optional<ShaderProgramDomain> expectedDomain) {
            try {
                // Only the shader author is shared. Runtime ownership, texture
                // resolution and parameter defaults still belong to each material.
                if (material && expectedDomain == ShaderProgramDomain::Mesh &&
                    SceneRenderExtractor::HasPreparedMeshProgram(*material) &&
                    m_renderer->HasShaderProgramArtifact(material->GetSelectedShaderArtifact()->key)) {
                    if (material->GetGuid().empty())
                        AssetRegistry::Instance().RegisterRuntimeMaterial(material);
                    material->m_shaderProgramDiagnostic.reset();
                    return;
                }
                const auto declaredDomain = InspectMaterialShaderDomain(material);
                if (declaredDomain && expectedDomain && *declaredDomain != *expectedDomain)
                    throw ShaderProgramDomainMismatch(*expectedDomain, *declaredDomain);
                if (declaredDomain && IsUIShaderDomain(*declaredDomain)) {
                    throw ShaderProgramSelectionError(
                        "Material shader domain mismatch before publication: expected " +
                        std::string(expectedDomain ? ShaderProgramDomainName(*expectedDomain) : "Mesh/ParticleSprite") +
                        ", got " + ShaderProgramDomainName(*declaredDomain));
                }
                const MaterialShaderPreparation prepared = PrepareMaterialShader(material);
                if (!prepared.success)
                    throw ShaderProgramSelectionError(prepared.error);
                material->m_shaderProgramDiagnostic.reset();
            } catch (const ShaderProgramSelectionError &error) {
                material->ReportShaderProgramError(error.what());
                throw;
            }
        });
    m_renderer->SetUIMaterialShaderValidator(
        [this](const std::shared_ptr<InxMaterial> &material, ShaderProgramDomain expectedDomain) {
            // A material GUID does not imply a custom UI program. Existing
            // Standard/Unlit and ordinary mesh materials still use the fixed
            // UI vertex format, texture descriptor and tint pipeline.
            std::optional<ShaderProgramDomain> declaredDomain;
            try {
                declaredDomain = InspectMaterialShaderDomain(material);
            } catch (const std::exception &error) {
                throw UIShaderMaterialError(error.what());
            }
            if (!declaredDomain ||
                (*declaredDomain != ShaderProgramDomain::ScreenUI && *declaredDomain != ShaderProgramDomain::WorldUI))
                return false;
            // Check the requested Screen/World domain *before* compiling or
            // publishing. A cross-domain first draw must not leave an
            // ownerless artifact or Forward program in VkShaderCache.
            if (*declaredDomain != expectedDomain)
                throw UIShaderMaterialError("UI material shader domain mismatch: expected " +
                                            std::string(ShaderProgramDomainName(expectedDomain)) + ", got " +
                                            std::string(ShaderProgramDomainName(*declaredDomain)));
            const MaterialShaderPreparation prepared = PrepareMaterialShader(material);
            if (!prepared.success)
                throw UIShaderMaterialError(
                    "UI material '" + material->GetName() + "' shader publication failed: " +
                    (prepared.error.empty() ? std::string("linked UI program is unavailable") : prepared.error));
            return true;
        });
    m_renderer->SetFrameBeginCallback([this](float deltaTime) { BeginRuntimeFrame(deltaTime); });
}

Infernux::~Infernux()
{
    Cleanup();
}

void Infernux::Run()
{
    RequireOwnerThread();
    RequireFrameInactive();
    if (!CheckEngineValid("run") || !m_isInitialized) {
        throw std::logic_error("Cannot run an uninitialized engine");
    }

    StartFrameDriver();
    m_runLoopActive.store(true, std::memory_order_release);
    struct RunLoopGuard
    {
        std::atomic<bool> &flag;
        ~RunLoopGuard()
        {
            flag.store(false, std::memory_order_release);
        }
    } runLoopGuard{m_runLoopActive};
    INXLOG_DEBUG("Run Infernux.");
    const AcceptanceClock acceptanceClock = ReadPlayerAcceptanceClock();
    if (m_runtimeMode == RuntimeMode::Headless) {
        auto previous = std::chrono::steady_clock::now();
        while (!m_exitRequested.load(std::memory_order_acquire)) {
            const auto now = std::chrono::steady_clock::now();
            const float deltaTime = std::chrono::duration<float>(now - previous).count();
            previous = now;
            TickFrame(deltaTime, /*explicitDelta=*/false);

            std::unique_lock<std::mutex> lock(m_runMutex);
            m_runCv.wait_for(lock, std::chrono::milliseconds(1),
                             [this] { return m_exitRequested.load(std::memory_order_acquire); });
        }
        INXLOG_DEBUG("Headless loop ended.");
        return;
    }

    m_renderer->OverrideNextFrameDeltaTime(0.0f, false);
    bool acceptancePauseApplied = false;
    while (!m_exitRequested.load(std::memory_order_acquire) && m_renderer->GetUserEvent()) {
        if (acceptanceClock.enabled) {
            const auto &sceneManager = SceneManager::Instance();
            m_renderer->OverrideNextFrameDeltaTime(sceneManager.IsPaused() ? 0.0f : acceptanceClock.fixedDeltaSeconds);
        }
        FrameOpportunityScope workFrame(m_frameWork);
        FinishFrame(m_renderer->DrawFrame(/*pace=*/true));
        auto &sceneManager = SceneManager::Instance();
        if (acceptanceClock.enabled && !acceptancePauseApplied && sceneManager.IsPlaying() &&
            !sceneManager.IsPaused() && sceneManager.GetRuntimeFrameCount() >= acceptanceClock.pauseAfterFrame) {
            if (sceneManager.GetRuntimeFrameCount() != acceptanceClock.pauseAfterFrame) {
                throw std::logic_error("Player acceptance clock advanced past its requested capture frame");
            }
            sceneManager.Pause();
            acceptancePauseApplied = true;
            INXLOG_INFO("INFERNUX_PLAYER_ACCEPTANCE_PAUSED frame=", sceneManager.GetRuntimeFrameCount(),
                        " fixed_delta=", acceptanceClock.fixedDeltaSeconds);
        }

        // Periodically save layout when ImGui marks it dirty
        ImGuiIO &io = ImGui::GetIO();
        if (io.WantSaveIniSettings) {
            SaveImGuiLayout();
            io.WantSaveIniSettings = false;
        }
    }
    INXLOG_DEBUG("Main loop ended.");
    SaveImGuiLayout();
    // NOTE: Cleanup is no longer called here — Python controls the
    // shutdown order so it can stop background threads first.
    // ~Infernux() still calls Cleanup() as a safety net.
}

void Infernux::Tick(float deltaTime)
{
    RequireOwnerThread();
    RequireFrameInactive();
    if (!CheckEngineValid("tick") || !m_isInitialized) {
        throw std::logic_error("Cannot tick an uninitialized engine");
    }
    if (!std::isfinite(deltaTime) || deltaTime < 0.0f) {
        throw std::invalid_argument("delta_time must be finite and non-negative");
    }
    StartFrameDriver();
    TickFrame(deltaTime, /*explicitDelta=*/true);
}

void Infernux::TickFrame(float deltaTime, bool explicitDelta)
{
    ActiveFrameScope tickScope(m_tickActive);
    FrameOpportunityScope workFrame(m_frameWork);

    if (m_runtimeMode == RuntimeMode::Graphical) {
        // Headless-style manual stepping must stay usable with a window open:
        // one Tick = one fully simulated AND rendered frame with an exact
        // delta time. The caller owns the cadence of explicit host ticks.
        if (!m_renderer->GetUserEvent()) {
            Exit();
            return;
        }
        m_renderer->OverrideNextFrameDeltaTime(deltaTime);
        FinishFrame(m_renderer->DrawFrame(/*pace=*/false));
        return;
    }

    auto &sceneManager = SceneManager::Instance();
    BeginRuntimeFrame(deltaTime);
    sceneManager.ServiceRuntimeFrames(m_frameWork, deltaTime, explicitDelta);
    sceneManager.FinishStepPresentation(true);
    FinishFrame({true});
}

void Infernux::SetEndFrameCallback(std::function<void(bool)> callback)
{
    m_endFrameCallback = std::move(callback);
}

void Infernux::FinishFrame(const RenderFrameResult &result)
{
    using Clock = std::chrono::steady_clock;
    const bool samplePerformanceFrame = m_renderer && m_renderer->HasFramePerformanceSample();
    const auto drawEnd = samplePerformanceFrame ? Clock::now() : Clock::time_point{};
    // Run() is outside Tick's guard, and Renderer has already returned. Keep
    // this owner callback inside the same no-reentry/no-cleanup frame boundary.
    ActiveFrameScope frameScope(m_tickActive);
    if (result.submitted) {
        ++m_submittedRenderFrames;
        SceneManager::Instance().EmitRuntimeFrameBarrier(SceneManager::RuntimeFrameBarrier::RenderSubmitted);
    }
    if (result.presentationAcceptedNs) {
        m_lastPresentation = {m_lastPresentation.sequence + 1, m_frameWork.Opportunity(),
                              result.presentationAcceptedNs};
        SceneManager::Instance().EmitRuntimeFrameBarrier(SceneManager::RuntimeFrameBarrier::RenderPresented);
    }
    const bool foregroundReady = result.foregroundReady;
    const auto lateStart = samplePerformanceFrame ? Clock::now() : Clock::time_point{};
    auto &sceneManager = SceneManager::Instance();
    Clock::time_point pacingDeadline;
    // An earlier Game submission can finish while this Host has no graphics slot.
    const bool interactiveRun = m_renderer && m_runLoopActive.load(std::memory_order_relaxed) && foregroundReady;
    const bool canWaitWithoutGraphics =
        !m_renderer || (!result.submitted && sceneManager.HasPendingRuntimeSteps() &&
                        !(interactiveRun && m_renderer->HasPendingGameScreenCompletion()));
    if (interactiveRun && !canWaitWithoutGraphics && sceneManager.HasPendingRuntimeContinuation() &&
        (sceneManager.IsRuntimeFramePaced() || !result.submitted || result.gameAwaitingDesktop)) {
        // Give a submitted Fixed packet a short wait after input and drawing.
        // The next Host can poll it again independently of the game deadline.
        pacingDeadline = Clock::now() + std::chrono::microseconds(500);
    }
    sceneManager.ContinueRuntimeFrames(m_frameWork, pacingDeadline, canWaitWithoutGraphics, result.gameAwaitingDesktop);
    const auto continuationEnd = samplePerformanceFrame ? Clock::now() : Clock::time_point{};
    const bool pending =
        m_frameWork.AdvanceLate([this, foregroundReady] { return BackgroundGpuAvailability(foregroundReady); });
    if (pending && m_renderer)
        m_renderer->RequestFullSpeedFrame();
    const double lateWorkMs =
        samplePerformanceFrame ? std::chrono::duration<double, std::milli>(Clock::now() - lateStart).count() : 0.0;
    // A Game receipt can settle during late work, after this Host's first observation.
    if (m_renderer)
        m_renderer->PollGameScreenCompletions();
    if (sceneManager.NeedsPausedStepObservation()) {
        // Late compute may already have published the logical Step. Settle
        // it in this opportunity if its requested presentation is ready.
        if (m_frameWork.IsAccepting() && !result.pendingStepView)
            sceneManager.FinishReadyStepPresentations();
        auto observe = m_observePausedStep;
        sceneManager.SetPausedStepObservationPending(observe && observe());
    }
    if (auto callback = m_endFrameCallback)
        callback(foregroundReady && !m_exitRequested.load(std::memory_order_acquire));
    m_frameWork.EndOpportunity();
    // Callbacks can reset the measurement window. Start that window on the next DrawFrame.
    if (samplePerformanceFrame && m_renderer->HasFramePerformanceSample())
        m_renderer->RecordFramePerformanceSample(
            result, drawEnd, lateWorkMs,
            std::chrono::duration<double, std::milli>(continuationEnd - lateStart).count());

    // A submitted screen texture progresses on the graphics queue. Re-running
    // the entire host loop until it signals burns a core without advancing it.
    // Keep the final part of the interval free for input and presentation.
    if (interactiveRun && !result.submitted && !result.presentationAcceptedNs) {
        // A pending automatic input sample cannot advance through a blocked
        // render decision. Do not keep pumping empty Hosts until the next
        // refresh. Leave Fixed, uploads and explicit work unthrottled.
        const bool displayBlocked =
            result.queuedDisplayWorld && !m_frameWork.WasServiced() && !m_renderer->HasPendingGameScreenCompletion();
        if (!displayBlocked && sceneManager.HasPendingRuntimeContinuation())
            return;
        // A splash receipt or worker pipeline can be pending for several
        // refreshes. Back off only when nothing advanced in this host turn.
        if (result.waitingForDisplayWork && !m_frameWork.WasServiced()) {
            std::unique_lock<std::mutex> lock(m_runMutex);
            m_runCv.wait_for(lock, std::chrono::milliseconds(1),
                             [this] { return m_exitRequested.load(std::memory_order_acquire); });
            return;
        }
        // A millisecond condition-variable timeout can round up past the
        // deadline. Use the same sub-millisecond timer as the window driver.
        // Poll at least once per millisecond for input and completed images.
        constexpr double maxSleep = 0.001;
        constexpr double wakeMargin = 0.00035;
        if (pending && !displayBlocked)
            return;
        const double remaining =
            sceneManager.GetSecondsUntilNextPacedFrame(displayBlocked ? result.queuedDisplayWorld : 0);
        if (remaining > wakeMargin + 0.0001 && !m_renderer->HasPendingBackgroundGpuWork(false))
            SDL_DelayNS(static_cast<uint64_t>((std::min)(maxSleep, remaining - wakeMargin) * 1e9));
    }
}

void Infernux::SetPreSceneUpdateCallback(std::function<void(float)> callback)
{
    m_preSceneUpdateCallback = std::move(callback);
}

void Infernux::SetRuntimeFrameCallbacks(std::function<void(float)> beforeWork, std::function<void()> afterWork,
                                        std::function<bool()> observePausedStep)
{
    m_runtimeBeforeWork = std::move(beforeWork);
    m_runtimeAfterWork = std::move(afterWork);
    m_observePausedStep = std::move(observePausedStep);
}

void Infernux::BeginRuntimeFrame(float deltaTime)
{
    m_frameWork.BeginOpportunity();
    SceneManager::Instance().BindRuntimeFrameWork(m_frameWork);
    PollGpuCompletions();
    PhysicsWorld::Instance().PollStartupGpuPrograms();
    // Last opportunity's actual view inputs precede background discovery and
    // graphics-slot acquisition. Cold geometry must not starve behind its own
    // waiting view; uploads still use the same Host/GPU/transfer allowances.
    if (m_renderer && m_renderer->AdvanceRequiredRenderResources([this] {
            const auto availability = BackgroundGpuAvailability(true);
            return availability == FrameGpuAvailability::BackgroundPending ? FrameGpuAvailability::Ready : availability;
        }))
        m_renderer->RequestFullSpeedFrame();
    if (m_textureWorkSource)
        m_frameWork.Wake(m_textureWorkSource);
    if (m_assetLoadWorkSource)
        m_frameWork.Wake(m_assetLoadWorkSource);
    if (m_assetCatalogWorkSource)
        m_frameWork.Wake(m_assetCatalogWorkSource);
    if (m_documentWriteWorkSource)
        m_frameWork.Wake(m_documentWriteWorkSource);
    if (m_previewIoWorkSource)
        m_frameWork.Wake(m_previewIoWorkSource);
    if (m_previewWorkSource && (m_hasPreviewPumpWork.exchange(false, std::memory_order_acq_rel) || m_timelineCubeDirty))
        m_frameWork.Wake(m_previewWorkSource);
    if (auto callback = m_runtimeBeforeWork)
        callback(deltaTime);
    if (auto callback = m_preSceneUpdateCallback)
        callback(deltaTime);
    if (m_frameWork.AdvanceEarly())
        if (m_renderer)
            m_renderer->RequestFullSpeedFrame();
    // Existing control work must progress even when rendering waits on a
    // consumer and skips scene callbacks. This never admits another solver.
    if (auto callback = m_runtimeAfterWork)
        callback();
}

bool Infernux::AdvanceRequiredWork(FrameWorkOwner::SourceId source)
{
    const bool pending = m_frameWork.AdvanceRequired(source, [this] {
        const auto availability = BackgroundGpuAvailability(true);
        // Required work may queue dependencies behind accepted compute. The
        // shared budget and TrySubmit still limit admission; in-flight work is
        // not a reason to drain the queue between dependent stage packets.
        return availability == FrameGpuAvailability::BackgroundPending ? FrameGpuAvailability::Ready : availability;
    });
    if (pending && m_renderer)
        m_renderer->RequestFullSpeedFrame();
    return pending;
}

FrameGpuAvailability Infernux::BackgroundGpuAvailability(bool foregroundReady)
{
    if (m_exitRequested.load(std::memory_order_acquire))
        return FrameGpuAvailability::ForegroundDeferred;
    if (!m_gpuServices)
        return foregroundReady ? FrameGpuAvailability::Ready : FrameGpuAvailability::ForegroundDeferred;
    // Queue admission only needs current compute completions. General resource
    // retirement belongs to the Host maintenance pass, not every chooser round.
    m_gpuServices->CollectFrameComputeCompletions();
    // A successful foreground submission owns the front of this opportunity.
    // Older in-flight frames are normal pipelining, not a requirement to drain
    // the entire graphics queue before admitting one bounded compute segment.
    const auto pressure = m_gpuServices->GetFramePressure();
    if (pressure.recordingFrames)
        return FrameGpuAvailability::ForegroundRecording;
    if (!foregroundReady)
        return pressure.olderPendingFrames ? FrameGpuAvailability::ForegroundBacklog
                                           : FrameGpuAvailability::ForegroundDeferred;
    if (m_gpuServices->GetPendingComputeSubmissionCount())
        return FrameGpuAvailability::BackgroundPending;
    return FrameGpuAvailability::Ready;
}

void Infernux::Exit()
{
    INXLOG_DEBUG("Exit requested.");
    {
        std::lock_guard lock(m_runMutex);
        m_frameWork.SuspendDriver();
        m_exitRequested.store(true, std::memory_order_release);
    }
    m_runCv.notify_all();
}

std::unique_ptr<rhi::ComputeHost> Infernux::AcquireComputeHost()
{
    if (!HasGpuCompute())
        throw std::runtime_error("GPU compute requires initialized engine device services");
    return m_gpuServices->AcquireComputeHost();
}

bool Infernux::HasGpuCompute() const noexcept
{
    return m_isInitialized && !m_isCleaningUp && !m_isCleanedUp && m_gpuServices && m_gpuServices->IsInitialized();
}

GpuResidencySnapshot Infernux::GetGpuResidencySnapshot() const
{
    if (m_isCleanedUp)
        return {};
    if (m_renderer)
        return m_renderer->GetGpuResidencySnapshot();
    return m_gpuServices ? m_gpuServices->GetGpuResidencySnapshot() : GpuResidencySnapshot{};
}

std::shared_ptr<rhi::RenderTexture> Infernux::CreateRenderTexture(const rhi::RenderTextureDesc &description)
{
    if (!m_isInitialized || m_isCleaningUp || m_isCleanedUp || !m_renderer)
        throw std::runtime_error("RenderTexture requires an initialized graphical engine");
    return m_renderer->CreateRenderTexture(description);
}

void Infernux::RequireComputeHostsReleased() const
{
    if (m_gpuServices && m_gpuServices->GetComputeHostLeaseCount() != 0)
        throw std::runtime_error("Release compute plugin runtimes before cleaning up the engine (active leases=" +
                                 std::to_string(m_gpuServices->GetComputeHostLeaseCount()) + ")");
}

std::shared_ptr<rhi::RenderTexture> Infernux::LoadRenderTexture(const std::string &guid)
{
    if (!m_isInitialized || m_isCleaningUp || m_isCleanedUp || !m_renderer)
        throw std::runtime_error("RenderTexture requires an initialized graphical engine");
    return m_renderer->LoadRenderTexture(guid);
}

bool Infernux::HasActiveFrameDriver() const
{
    return m_runLoopActive.load(std::memory_order_acquire) || m_tickActive ||
           (m_renderer && m_renderer->IsDrawingFrame());
}

void Infernux::RequireOwnerThread() const
{
    if (std::this_thread::get_id() != m_ownerThread)
        throw std::logic_error(
            "Engine operation requires its owner thread; dispatch it through the Host command queue");
}

void Infernux::RequireFrameInactive() const
{
    if (HasActiveFrameDriver())
        throw std::logic_error("operation requires a stopped frame driver and no active frame callback");
}

void Infernux::StartFrameDriver()
{
    // Exit stops the current driver; Cleanup ends the engine lifetime. A new
    // explicit Run/Tick resumes the same services. Run's internal headless
    // ticks must not clear an exit requested by its callbacks or another thread.
    std::lock_guard lock(m_runMutex);
    m_exitRequested.store(false, std::memory_order_release);
    m_frameWork.Reopen();
}

void Infernux::RequireCleanupBoundary() const
{
    RequireFrameInactive();
    if (m_ownsRuntimeServices) {
        Scene::RequireNoWorldRetirement();
        const auto *database = AssetRegistry::Instance().GetAssetDatabase();
        if (database && database->IsDeliveringModelReimport())
            throw std::logic_error("Cannot clean up the engine from a model Apply publication callback");
    }
}

void Infernux::Cleanup()
{
    RequireCleanupBoundary();
    if (m_isCleanedUp || m_isCleaningUp)
        return;

    RequireComputeHostsReleased();

    m_isCleaningUp = true;
    m_frameWork.Stop();
    m_frameWork.ClearSources();
    m_previewWorkSource = 0;
    m_previewIoWorkSource = 0;
    m_textureWorkSource = 0;
    m_assetLoadWorkSource = 0;
    m_assetCatalogWorkSource = 0;
    m_documentWriteWorkSource = 0;
    m_preSceneUpdateCallback = nullptr;
    m_endFrameCallback = nullptr;
    m_runtimeBeforeWork = nullptr;
    m_runtimeAfterWork = nullptr;
    m_observePausedStep = nullptr;

    if (!m_ownsRuntimeServices) {
        // Construction alone creates no global lifetime. In particular an
        // unused instance must not stop another runtime's scenes or workers.
        m_renderer.reset();
        m_gpuServices.reset();
        m_assetDatabase.reset();
        m_isCleanedUp = true;
        m_isInitialized = false;
        m_isCleaningUp = false;
        return;
    }

    if (m_runtimeMode == RuntimeMode::Graphical) {
        if (m_isInitialized) {
            SaveImGuiLayout();
        }
    }
    DrainPreviewJobs();
    auto *assetDatabase = AssetRegistry::Instance().GetAssetDatabase();
    if (assetDatabase && assetDatabase->IsModelReimportPublishing())
        assetDatabase->CompletePendingModelReimport();

    // Destroy all scenes/GameObjects FIRST: Collider destructors release
    // their Jolt bodies (needs a live PhysicsWorld) and AudioSource
    // destructors detach from the AudioEngine. Singletons are intentionally
    // leaked, so this explicit call is the only place scene teardown happens.
    SceneManager::Instance().Shutdown();

    if (assetDatabase)
        assetDatabase->FlushDerivedIndex(/*waitForPendingScan=*/false);

    // Event callbacks may capture this engine lifetime. Drop them together
    // with all runtime dependency edges before another engine is initialized.
    AssetDependencyGraph::Instance().Clear();

    AudioEngine::Instance().Shutdown();
    PhysicsWorld::Instance().Shutdown();

    // CPU asset preparation holds loader pointers and must finish before the
    // renderer or headless path stops the engine-wide JobSystem.
    AssetRegistry::Instance().DrainPendingLoads();
    DrainShaderPreparations();

    if (m_renderer)
        m_renderer->WaitForPresentation();
    if (m_gpuServices)
        m_gpuServices->BeginShutdown();
    m_renderer.reset();
    // The renderer retires its World-bound publications and callbacks during
    // destruction. Keep those owners alive until its final consumer is gone.
    SceneManager::Instance().CompleteShutdown();

    // AssetRegistry owns all loaded assets + builtins.
    AssetRegistry::Instance().Shutdown();
    // Initialization can fail before transferring this database to the registry.
    // Its accepted import/write jobs still need the shared workers and store.
    m_assetDatabase.reset();

    // All document producers are now stopped. No accepted scene, material,
    // metadata, settings, or prefab write may outlive this engine lifetime.
    DocumentStore::EndFrameWork(m_frameWork);

    if (m_ownsJobSystem) {
        JobSystem::Shutdown();
        m_ownsJobSystem = false;
    }
    SceneDocumentReadCache::Clear();

    m_gpuServices.reset();

    m_isCleanedUp = true;
    m_isInitialized = false;
    m_isCleaningUp = false;
    INXLOG_DEBUG("Cleanup completed.");
#if INFERNUX_FILE_LOGGING
    INXLOG_FLUSH_FILE();
    INXLOG_SHUTDOWN();
#endif
    ReleaseRuntimeServices();
}

// ----------------------------------
// Renderer initialization
// ----------------------------------

void Infernux::InitRenderer(int width, int height, const std::string &projectPath,
                            const std::string &builtinResourcePath, std::function<void()> prepareSettings)
{
    RequireOwnerThread();
    if (m_runtimeMode != RuntimeMode::Graphical) {
        throw std::logic_error("init_renderer is unavailable in headless mode");
    }
    if (!CheckEngineValid("initialize renderer")) {
        throw std::logic_error("Renderer is not available");
    }
    if (m_isInitialized) {
        throw std::logic_error("Engine is already initialized");
    }

    AcquireRuntimeServices();
    if (prepareSettings)
        prepareSettings();
#if !defined(__ANDROID__) && !defined(__EMSCRIPTEN__)
    // The frame budget controls admission; memory is claimed only by accepted work.
    const int systemMemoryMiB = SDL_GetSystemRAM();
    if (systemMemoryMiB >= 8192)
        m_frameWork.ConfigureCpuStorage(static_cast<uint64_t>(std::min(systemMemoryMiB / 8, 2048)) * 1024 * 1024);
#endif
    StartRuntimeServices();
    CreateRenderer();

    using StartupClock = std::chrono::steady_clock;
    m_startupPhaseTimingsMs.clear();
    const auto startupBegin = StartupClock::now();
    auto startupPhase = [this](const char *name, const StartupClock::time_point begin) {
        m_startupPhaseTimingsMs[name] = std::chrono::duration<double, std::milli>(StartupClock::now() - begin).count();
    };

    // Open the project log before creating the native window/swapchain so
    // startup geometry and initialization failures are not lost on Hub launch.
    // Debug / RelWithDebInfo: truncate on startup and write through.
    // Release: snapshot the renderer startup details, then dump the tail on exit.
#if INFERNUX_FILE_LOGGING
    {
        auto logsDir = ToFsPath(JoinPath({projectPath, "Logs"}));
        std::filesystem::create_directories(logsDir);
        auto logFile = logsDir / "engine.log";
#if INFERNUX_DEFERRED_FILE_LOGGING
        INXLOG_SET_DEFERRED_FILE(FromFsPath(logFile), 100);
#else
        INXLOG_SET_FILE(FromFsPath(logFile));
#endif
    }
#endif

    auto phaseBegin = StartupClock::now();
    m_renderer->Init(width, height, m_metadata, ProjectCacheDirectory(projectPath),
                     [this](const char *name, double milliseconds) { m_startupPhaseTimingsMs[name] = milliseconds; });
#if INFERNUX_FILE_LOGGING && INFERNUX_DEFERRED_FILE_LOGGING
    // A driver fault on the first frame can bypass normal shutdown.
    INXLOG_FLUSH_FILE();
#endif
    m_textureWorkSource = m_renderer->RegisterFrameWork(m_frameWork);
    startupPhase("renderer_init", phaseBegin);
    if (!m_renderer->PumpStartupEvents())
        throw std::runtime_error("Startup cancelled");

    // Wire SceneManager to renderer so Play()/Stop() directly bypass idle
    // sleep without relying on the Python callback chain timing.
    {
        auto *renderer = m_renderer.get();
        SceneManager::Instance().SetPlayStateChangedCallback([renderer](bool playing) {
            if (renderer)
                renderer->SetPlayModeRendering(playing);
        });
    }

    INXLOG_DEBUG("Load shaders.");
    std::string assetsPath = JoinPath({projectPath, "Assets"});
    if (m_assetDatabase) {
        phaseBegin = StartupClock::now();
        m_assetDatabase->Initialize(projectPath);

        // ── Transfer AssetDatabase ownership to AssetRegistry ──────
        auto &registry = AssetRegistry::Instance();
        registry.Initialize(std::move(m_assetDatabase));

        RegisterAssetLoaders();

        // Register the builtin resource directory as an extra scan root
        // so that Library/Resources assets (materials, etc.) get GUIDs.
        if (!builtinResourcePath.empty())
            registry.GetAssetDatabase()->AddReadOnlyScanRoot(builtinResourcePath);
        // Resolve packaged source references and Player staging through the GUID
        // catalog so serialized references survive moves.
        registry.GetAssetDatabase()->AddScanRoot(JoinPath({projectPath, "Packages"}));

        const char *playerModeFlag = std::getenv("_INFERNUX_PLAYER_MODE");
        const bool playerMode = playerModeFlag != nullptr && playerModeFlag[0] == '1' && playerModeFlag[1] == '\0';
        const std::string runtimeAssetCatalog = JoinPath({projectPath, "Library", "RuntimeAssetRecords.json"});
        const bool hasRuntimeCatalog = InputFileExists(ToFsPath(runtimeAssetCatalog));
        if (playerMode && hasRuntimeCatalog) {
            // A cooked Player already has an immutable catalog. Walking Assets
            // and the engine resource tree here re-imports every builtin
            // texture/icon on launch and is the dominant enter-game stall.
            // Builtin and project shaders resolve on demand from their catalog entries.
            registry.GetAssetDatabase()->InstallRuntimeAssetCatalog(runtimeAssetCatalog, true);
        } else {
            auto *database = registry.GetAssetDatabase();
            if (!playerMode) {
                const bool restoredCachedCatalog = database->RestoreCachedCatalog();
                database->BeginEditorStartupRefresh();
                if (!restoredCachedCatalog)
                    database->CompletePendingRefresh();
            } else {
                database->Refresh();
            }
            if (hasRuntimeCatalog)
                database->InstallRuntimeAssetCatalog(runtimeAssetCatalog);
        }
        startupPhase("asset_catalog", phaseBegin);
        if (!m_renderer->PumpStartupEvents())
            throw std::runtime_error("Startup cancelled");

        RegisterAssetCallbacks();
    }

    INXLOG_DEBUG("Prepare pipeline.");
    phaseBegin = StartupClock::now();
    m_renderer->PreparePipeline();
    // Raw native hosts render frames without the Python bootstrap. Install the
    // bundled face before any frame can ask ImGui for a default font.
    {
        const auto font = JoinPath({builtinResourcePath, "fonts", "MapleMono-CN-Regular.ttf"});
        std::error_code fontError;
        if (std::filesystem::is_regular_file(ToFsPath(font), fontError)) {
            try {
                m_renderer->SetGUIFonts(font, font, font, 16.0f);
            } catch (const std::exception &error) {
                INXLOG_WARN("Default engine font setup failed: ", error.what());
            }
        }
    }
    m_renderer->SetEditorIconsDirectory(JoinPath({builtinResourcePath, "icons"}));
    m_renderer->GetResourcePreviewManager()->SetMaterialPreviewQuery(
        [this](const std::string &path) { return QueryOrScheduleMaterialPreview("mat|" + path, path, {}, 0, false); });
    startupPhase("prepare_pipeline", phaseBegin);
    if (!m_renderer->PumpStartupEvents())
        throw std::runtime_error("Startup cancelled");

    // Editor layout is project-local machine state. Keep this native path in
    // exact agreement with engine.user_data.get_project_editor_layout_root;
    // Player processes do not own or persist editor docking state.
    phaseBegin = StartupClock::now();
    const char *playerModeFlag = std::getenv("_INFERNUX_PLAYER_MODE");
    const bool playerMode = playerModeFlag != nullptr && playerModeFlag[0] == '1' && playerModeFlag[1] == '\0';
    if (!playerMode) {
        const std::filesystem::path layoutDir = ToFsPath(JoinPath({projectPath, "Cache", "Editor", "Layout"}));
        std::filesystem::create_directories(layoutDir);
        m_imguiIniPath = layoutDir / "imgui.ini";
        m_imguiLayoutMetadataPath = layoutDir / "imgui-layout.json";
    }
    // Disable ImGui auto-save (it uses fopen which can't handle Unicode
    // paths on Windows). We manually load/save with std::fstream instead.
    ImGuiIO &io = ImGui::GetIO();
    io.IniFilename = nullptr;
    LoadImGuiLayout();
    startupPhase("layout", phaseBegin);

    phaseBegin = StartupClock::now();
    InitializePhysics();
    if (!playerMode) {
        PhysicsWorld::Instance().PrepareStartupGpuPrograms(m_builtinPhysicsArchive);
    }
    startupPhase("physics", phaseBegin);

    // Initialize audio engine (SDL3 audio)
    phaseBegin = StartupClock::now();
    if (!AudioEngine::Instance().Initialize()) {
        INXLOG_WARN("Audio engine failed to initialize. Audio features will be unavailable.");
    }
    startupPhase("audio", phaseBegin);
    if (!playerMode) {
        phaseBegin = StartupClock::now();
        while (!PhysicsWorld::Instance().PollStartupGpuPrograms()) {
            if (!m_renderer->PumpStartupEvents())
                throw std::runtime_error("Startup cancelled");
            SDL_Delay(1);
        }
        startupPhase("physics_pipelines", phaseBegin);
    }
    startupPhase("total", startupBegin);
    m_frameWork.Reopen();
    m_isInitialized = true;
}

void Infernux::InitializePhysics()
{
    auto &world = PhysicsWorld::Instance();
    if (m_gpuServices) {
        // Initialization precedes m_isInitialized. Borrow the already created
        // engine services without retaining an external compute-host lease.
        auto lease = m_gpuServices->AcquireComputeHost();
        world.BindGpuServices(std::make_unique<rhi::ComputeHost>(*lease), &m_frameWork);
    }
    world.Initialize(m_runtimeMode == RuntimeMode::Graphical);
}

void Infernux::InitHeadless(const std::string &projectPath, const std::string &builtinResourcePath,
                            std::function<void()> prepareSettings, bool gpu)
{
    RequireOwnerThread();
    if (m_runtimeMode != RuntimeMode::Headless) {
        throw std::logic_error("init_headless requires RuntimeMode::Headless");
    }
    if (!CheckEngineValid("initialize headless runtime")) {
        throw std::logic_error("Engine is not available");
    }
    if (m_isInitialized) {
        throw std::logic_error("Engine is already initialized");
    }

    AcquireRuntimeServices();
    if (prepareSettings)
        prepareSettings();
    StartRuntimeServices();

    // Explicit cold preparation, before any runtime budget or first scene tick.
    // CPU-only startup never creates a GPU device or queue.
    if (gpu) {
        m_gpuServices = rhi::CreateBackend();
        if (!m_gpuServices)
            throw std::runtime_error("No graphics backend was linked into this engine build");
        rhi::ComputeBackendInit init;
        init.pipelineCacheDirectory = ProjectCacheDirectory(projectPath);
        if (!m_gpuServices->InitializeCompute(init))
            throw std::runtime_error("Failed to initialize headless graphics compute services");
    }

#if INFERNUX_FILE_LOGGING
    {
        auto logsDir = ToFsPath(JoinPath({projectPath, "Logs"}));
        std::filesystem::create_directories(logsDir);
        auto logFile = logsDir / "engine.log";
#if INFERNUX_DEFERRED_FILE_LOGGING
        INXLOG_SET_DEFERRED_FILE(FromFsPath(logFile), 100);
#else
        INXLOG_SET_FILE(FromFsPath(logFile));
#endif
    }
#endif

    m_assetDatabase->Initialize(projectPath);
    auto &registry = AssetRegistry::Instance();
    registry.Initialize(std::move(m_assetDatabase));
    RegisterAssetLoaders();
    if (!builtinResourcePath.empty()) {
        registry.GetAssetDatabase()->AddReadOnlyScanRoot(builtinResourcePath);
    }
    registry.GetAssetDatabase()->AddScanRoot(JoinPath({projectPath, "Packages"}));

    // Asset catalog resolution must match the graphical runtime so a cooked
    // project simulates against the same GUID catalog in both modes. Headless
    // keeps the synchronous full Refresh in the non-player path because
    // deterministic batch runs must not race a background catalog validation.
    {
        const char *playerModeFlag = std::getenv("_INFERNUX_PLAYER_MODE");
        const bool playerMode = playerModeFlag != nullptr && playerModeFlag[0] == '1' && playerModeFlag[1] == '\0';
        const std::string runtimeAssetCatalog = JoinPath({projectPath, "Library", "RuntimeAssetRecords.json"});
        const bool hasRuntimeCatalog = InputFileExists(ToFsPath(runtimeAssetCatalog));
        if (playerMode && hasRuntimeCatalog) {
            registry.GetAssetDatabase()->InstallRuntimeAssetCatalog(runtimeAssetCatalog, true);
        } else {
            registry.GetAssetDatabase()->Refresh();
            if (hasRuntimeCatalog)
                registry.GetAssetDatabase()->InstallRuntimeAssetCatalog(runtimeAssetCatalog);
        }
    }

    RegisterAssetCallbacks();

    InitializePhysics();
    if (gpu)
        PhysicsWorld::Instance().LoadGpuProgramArchive(m_builtinPhysicsArchive);
    if (SceneManager::Instance().GetActiveScene() == nullptr) {
        SceneManager::Instance().CreateScene("Headless Scene");
    }

    m_frameWork.Reopen();
    m_isInitialized = true;
    INXLOG_INFO("Headless runtime initialized without renderer, window, GUI, or audio device.");
}

// ----------------------------------
// Editor Gizmos
// ----------------------------------

void Infernux::SetSelectionOutline(uint64_t objectId)
{
    if (m_isCleanedUp || !m_renderer) {
        return;
    }
    SetSelectionOutlines(objectId == 0 ? std::vector<uint64_t>{} : std::vector<uint64_t>{objectId});
}

void Infernux::ClearSelectionOutline()
{
    if (m_isCleanedUp || !m_renderer) {
        return;
    }
    m_selectedObjectId = 0;
    m_renderer->SetSelectionState(0, {});
}

void Infernux::SetSelectionOutlines(const std::vector<uint64_t> &objectIds)
{
    if (m_isCleanedUp || !m_renderer) {
        return;
    }

    if (objectIds.empty()) {
        m_selectedObjectId = 0;
        m_renderer->SetSelectionState(0, {});
        return;
    }

    auto *world = SceneRenderBridge::Instance().GetEditorViewedWorld();
    const WorldExecutionScope editorView(world);
    std::vector<uint64_t> expandedIds =
        world ? ExpandSelectionOutlineIds(SceneManager::Instance(), objectIds) : std::vector<uint64_t>{};
    const uint64_t primaryObjectId = objectIds.empty() ? 0 : objectIds.back();
    m_selectedObjectId = primaryObjectId;
    m_renderer->SetSelectionState(primaryObjectId, expandedIds);
}

// ----------------------------------
// Material Pipeline
// ----------------------------------

Infernux::MaterialShaderPreparation Infernux::PrepareMaterialShader(const std::shared_ptr<InxMaterial> &material)
{
    if (!material)
        return {};

    auto *adb = GetAssetDatabase();
    if (!adb)
        return {};

    if (material->GetGuid().empty())
        AssetRegistry::Instance().RegisterRuntimeMaterial(material);

    auto resolveGuid = [&](const ShaderAssetReference &reference, const char *stage) {
        if (!reference.guid.empty()) {
            // A missing GUID remains a missing reference. Never fall through
            // to path_hint or shader_id and silently bind a different asset.
            return reference.guid;
        }

        // path_hint is display/diagnostic metadata only. A GUID-less, pathless
        // shader_id is the explicit symbolic built-in shader case; it is not
        // an AssetDatabase dependency and may use the program registry.
        if (!reference.pathHint.empty())
            return std::string{};
        return adb->FindShaderGuidById(reference.shaderId, stage);
    };

    const std::string fragmentGuid = resolveGuid(material->GetFragShaderReference(), "fragment");
    const auto stages = material->GetShaderStages();
    const std::string vertexGuid = resolveGuid(material->GetVertShaderReference(), "vertex");
    return EnsureShaderAuthorMaterial(stages, vertexGuid, fragmentGuid);
}

std::optional<ShaderProgramDomain>
Infernux::InspectMaterialShaderDomain(const std::shared_ptr<InxMaterial> &material) const
{
    auto *database = GetAssetDatabase();
    if (!database || !material)
        throw std::logic_error("Material shader classification requires a material and AssetDatabase");
    const auto stageDomain = [&](const ShaderAssetReference &reference,
                                 const char *stage) -> std::optional<ShaderProgramDomain> {
        auto guid = reference.guid;
        if (guid.empty() && reference.pathHint.empty() && !reference.shaderId.empty())
            guid = database->FindShaderGuidById(reference.shaderId, stage);
        if (guid.empty())
            return std::nullopt;
        const auto asset = AssetRegistry::Instance().LoadAsset<ShaderAsset>(guid, ResourceType::Shader);
        if (!asset || !asset->programDomain)
            throw ShaderProgramSelectionError("Material requires an imported graphics author: " + guid);
        return asset->programDomain;
    };
    const auto fragment = stageDomain(material->GetFragShaderReference(), "fragment");
    const auto vertex = stageDomain(material->GetVertShaderReference(), "vertex");
    if (vertex && fragment && *vertex != *fragment)
        throw ShaderProgramDomainMismatch(*vertex, *fragment);
    return fragment ? fragment : vertex;
}

bool Infernux::RefreshMaterialPipeline(std::shared_ptr<InxMaterial> material)
{
    INXLOG_DEBUG("Infernux::RefreshMaterialPipeline called");
    if (!CheckEngineValid("refresh material pipeline") || !m_renderer) {
        INXLOG_ERROR("Infernux::RefreshMaterialPipeline: engine or renderer invalid");
        return false;
    }

    auto *adb = GetAssetDatabase();
    if (!adb) {
        INXLOG_ERROR("Infernux::RefreshMaterialPipeline: no AssetDatabase available");
        return false;
    }

    if (!material) {
        INXLOG_ERROR("Infernux::RefreshMaterialPipeline: material is null");
        return false;
    }

    const auto stages = material->GetShaderStages();
    try {
        const auto declared = InspectMaterialShaderDomain(material);
        if (declared && (*declared == ShaderProgramDomain::ScreenUI || *declared == ShaderProgramDomain::WorldUI)) {
            // Inspector/bootstrap may refresh a UI material before it is ever
            // drawn. The draw owns publication, pipeline creation and release.
            m_renderer->InvalidateUIMaterialProgram(stages);
            return true;
        }
    } catch (const std::exception &error) {
        m_renderer->InvalidateUIMaterialProgram(stages);
        INXLOG_ERROR("Infernux::RefreshMaterialPipeline: ", error.what());
        return false;
    }

    const auto prepared = PrepareMaterialShader(material);
    if (!prepared.success)
        INXLOG_ERROR("Infernux::RefreshMaterialPipeline: ", prepared.error);
    return m_renderer->RefreshMaterialPipeline(material);
}

bool Infernux::IsShaderLoaded(const std::string &shaderId, const std::string &shaderType) const
{
    if (std::none_of(asset_formats::kShaderSourceKinds.begin(), asset_formats::kShaderSourceKinds.end(),
                     [&](const auto &kind) { return kind.stage == shaderType; }))
        throw std::invalid_argument("Shader type must name a registered GPU source stage");
    auto *database = GetAssetDatabase();
    std::string guid;
    bool assetSelector = false;
    if (database) {
        if (database->GetMetaByGuid(shaderId))
            guid = shaderId;
        else
            guid = database->GetGuidFromPath(shaderId);
        assetSelector = !guid.empty();
        if (guid.empty())
            guid = database->GetGuidFromCatalogPath(database->FindShaderPathById(shaderId, shaderType));
    }
    if (!guid.empty()) {
        // A query observes prepared assets; it never loads or compiles one.
        if (database->GetMetaByGuid(guid)->GetResourceType() != ResourceType::Shader)
            return false;
        const auto asset = AssetRegistry::Instance().GetAsset<ShaderAsset>(guid);
        return asset && asset->program && (assetSelector || asset->shaderId == shaderId) &&
               asset->shaderType == shaderType;
    }
    return false;
}

std::string Infernux::ReloadShaderRuntime(const std::string &shaderPath, const std::string &previousShaderId,
                                          const std::string &previousSourcePath)
{
    m_shaderReloadSources = {shaderPath};
    m_shaderReloadDiagnostics.clear();
    if (!CheckEngineValid("reload shader"))
        return "Engine invalid";
    return ReloadShaderAuthorSource(shaderPath);
}

void Infernux::ReloadTexture(const std::string &texturePath)
{
    if (!CheckEngineValid("reload texture") || !m_renderer) {
        INXLOG_ERROR("Infernux::ReloadTexture: engine or renderer invalid");
        return;
    }

    // Boundary adapter: this is the only place where the texture hot-reload
    // path crosses from the file-system domain (paths, from file watchers)
    // into the renderer domain (GUID-only). Resolve here or bail out.
    auto &registry = AssetRegistry::Instance();
    auto *adb = registry.GetAssetDatabase();
    std::string guid;
    if (adb) {
        guid = adb->GetGuidFromPath(texturePath);
        if (guid.empty()) {
            // Unregistered texture (e.g. just created) — register to mint a GUID.
            guid = adb->ImportAsset(texturePath).guid;
        }
    }

    if (guid.empty()) {
        INXLOG_WARN("Infernux::ReloadTexture: could not resolve GUID for '", texturePath,
                    "' — skipping GPU cache invalidation (GUID-only contract).");
        return;
    }

    // Retire the CPU publication without decoding the processed texture on the
    // render/UI owner thread. Material descriptors retain their last-known-good
    // GPU publication while ResolveTextureAsset asynchronously loads and
    // uploads the new revision.
    registry.InvalidateAsset(guid);

    // GUID-only invalidation (path fallback removed by design).
    m_renderer->InvalidateTextureCache(guid);

    // Fire graph notification so dependent materials get their pipelines
    // invalidated via the Texture Modified callback.
    {
        auto dependents = AssetDependencyGraph::Instance().GetDependents(guid);
        AssetDependencyGraph::Instance().NotifyEvent(guid, ResourceType::Texture, AssetEvent::Modified);
    }
}

void Infernux::ReloadMesh(const std::string &meshPath)
{
    if (!CheckEngineValid("reload mesh")) {
        INXLOG_ERROR("Infernux::ReloadMesh: engine invalid");
        return;
    }

    auto &registry = AssetRegistry::Instance();
    auto *adb = registry.GetAssetDatabase();
    std::string guid;
    if (adb)
        guid = adb->GetGuidFromPath(meshPath);

    if (guid.empty()) {
        INXLOG_WARN("Infernux::ReloadMesh: could not resolve GUID for '", meshPath, "'");
        return;
    }

    const bool handled = registry.IsLoaded(guid) || registry.GetPendingMeshReload(guid)
                             ? registry.ReloadAsset(guid)
                             : registry.NotifySourceImported(guid, ResourceType::Mesh);
    if (!handled)
        AssetDependencyGraph::Instance().NotifyEvent(guid, ResourceType::Mesh, AssetEvent::Modified);
    if (m_renderer)
        m_renderer->RequestFullSpeedFrame();
}

void Infernux::ReloadAudio(const std::string &audioPath)
{
    INXLOG_INFO("Infernux::ReloadAudio called: ", audioPath);

    if (!CheckEngineValid("reload audio")) {
        INXLOG_ERROR("Infernux::ReloadAudio: engine invalid");
        return;
    }

    auto &registry = AssetRegistry::Instance();
    auto *adb = registry.GetAssetDatabase();
    std::string guid;
    if (adb)
        guid = adb->GetGuidFromPath(audioPath);

    if (guid.empty()) {
        INXLOG_WARN("Infernux::ReloadAudio: could not resolve GUID for '", audioPath, "'");
        return;
    }

    if (registry.IsLoaded(guid))
        registry.ReloadAsset(guid);

    AssetDependencyGraph::Instance().NotifyEvent(guid, ResourceType::Audio, AssetEvent::Modified);

    INXLOG_INFO("Infernux::ReloadAudio: done for '", audioPath, "'");
}

// ----------------------------------
// Debug
// ----------------------------------

void Infernux::SetLogLevel(LogLevel engineLevel)
{
    m_logLevel = engineLevel;
    if (m_ownsRuntimeServices)
        INXLOG_SET_LEVEL(engineLevel);
}

// ----------------------------------
// ImGui layout save / load (Unicode-safe)
// ----------------------------------

void Infernux::ResetImGuiLayout()
{
    // Clear ImGui's in-memory ini state (windows, docking, tables)
    ResetEditorGuiLayout();
    // Delete the persisted ini file so the reset survives a restart
    if (!m_imguiIniPath.empty() && std::filesystem::exists(m_imguiIniPath)) {
        std::filesystem::remove(m_imguiIniPath);
    }
    if (!m_imguiLayoutMetadataPath.empty() && std::filesystem::exists(m_imguiLayoutMetadataPath)) {
        std::filesystem::remove(m_imguiLayoutMetadataPath);
    }
}

void Infernux::SelectDockedWindow(const std::string &windowId, bool allowDuringModal)
{
    auto *renderer = GetRenderer();
    if (renderer == nullptr) {
        return;
    }
    renderer->QueueDockTabSelection(windowId.c_str(), allowDuringModal);
}

uint64_t Infernux::QueueSyntheticKeyInput(int scancode, bool pressed, bool repeat)
{
    auto *renderer = GetRenderer();
    return renderer ? renderer->QueueSyntheticKeyInput(scancode, pressed, repeat) : 0;
}

uint64_t Infernux::QueueSyntheticMouseButtonInput(int button, bool pressed, float x, float y)
{
    auto *renderer = GetRenderer();
    return renderer ? renderer->QueueSyntheticMouseButtonInput(button, pressed, x, y) : 0;
}

uint64_t Infernux::QueueSyntheticMouseMotionInput(float x, float y, float deltaX, float deltaY)
{
    auto *renderer = GetRenderer();
    return renderer ? renderer->QueueSyntheticMouseMotionInput(x, y, deltaX, deltaY) : 0;
}

uint64_t Infernux::QueueSyntheticMouseWheelInput(float horizontal, float vertical)
{
    auto *renderer = GetRenderer();
    return renderer ? renderer->QueueSyntheticMouseWheelInput(horizontal, vertical) : 0;
}

uint64_t Infernux::QueueSyntheticTextInput(const std::string &text)
{
    auto *renderer = GetRenderer();
    return renderer ? renderer->QueueSyntheticTextInput(text) : 0;
}

uint64_t Infernux::QueueSyntheticCloseRequest()
{
    auto *renderer = GetRenderer();
    return renderer ? renderer->QueueSyntheticCloseRequest() : 0;
}

uint64_t Infernux::GetLastProcessedSyntheticInputSequence() const
{
    auto *renderer = GetRenderer();
    return renderer ? renderer->GetLastProcessedSyntheticInputSequence() : 0;
}

size_t Infernux::GetPendingSyntheticInputCount() const
{
    auto *renderer = GetRenderer();
    return renderer ? renderer->GetPendingSyntheticInputCount() : 0;
}

void Infernux::LoadImGuiLayout()
{
    if (!std::filesystem::exists(m_imguiIniPath))
        return;
    if (!std::filesystem::exists(m_imguiLayoutMetadataPath)) {
        INXLOG_INFO("Ignoring unversioned ImGui layout; a current DPI-aware layout will be written on save");
        return;
    }

    std::string rawMetadata;
    if (!ReadFileText(m_imguiLayoutMetadataPath, rawMetadata))
        throw std::runtime_error("Cannot read ImGui layout metadata");

    json metadata;
    try {
        metadata = json::parse(rawMetadata);
    } catch (const json::exception &error) {
        INXLOG_WARN("Ignoring invalid ImGui layout metadata: ", error.what());
        return;
    }
    if (!metadata.is_object() || metadata.value("schema", 0) != 1 || !metadata.contains("display_scale") ||
        !metadata["display_scale"].is_number()) {
        INXLOG_WARN("Ignoring ImGui layout with an unsupported metadata contract");
        return;
    }

    const float storedScale = metadata["display_scale"].get<float>();
    // This legacy metadata key stores the authored-to-window layout multiplier.
    // Correcting Retina's old double scaling changes it (e.g. 2 -> 1), so those
    // layouts are rejected below. Windows pixel density is 1 and its existing
    // correctly scaled user layouts remain compatible.
    if (!std::isfinite(storedScale) || storedScale <= 0.0f) {
        INXLOG_WARN("Ignoring ImGui layout with an invalid display scale");
        return;
    }
    auto *renderer = GetRenderer();
    if (renderer == nullptr)
        throw std::logic_error("Cannot load ImGui layout without an initialized renderer");
    const float currentScale = renderer->GetDisplayScale();
    if (std::abs(storedScale - currentScale) >= 0.01f) {
        INXLOG_INFO("Ignoring ImGui layout authored at display scale ", storedScale, "; current display scale is ",
                    currentScale);
        return;
    }

    std::string data;
    if (!ReadFileText(m_imguiIniPath, data))
        throw std::runtime_error("Cannot read persisted ImGui layout");
    if (data.empty()) {
        INXLOG_WARN("Ignoring empty ImGui layout");
        return;
    }
    ImGui::LoadIniSettingsFromMemory(data.c_str(), data.size());
}

void Infernux::SaveImGuiLayout()
{
    if (m_imguiIniPath.empty() || m_imguiLayoutMetadataPath.empty())
        return;
    size_t dataSize = 0;
    const char *data = ImGui::SaveIniSettingsToMemory(&dataSize);
    if (!data || dataSize == 0)
        return;
    auto *renderer = GetRenderer();
    if (renderer == nullptr)
        throw std::logic_error("Cannot save ImGui layout without an initialized renderer");
    const float displayScale = renderer->GetDisplayScale();
    std::filesystem::create_directories(m_imguiIniPath.parent_path());
    std::ofstream ofs(m_imguiIniPath, std::ios::binary);
    if (!ofs.is_open())
        throw std::runtime_error("Cannot write persisted ImGui layout");
    ofs.write(data, static_cast<std::streamsize>(dataSize));
    if (!ofs.good())
        throw std::runtime_error("Failed while writing persisted ImGui layout");

    std::ofstream metadataStream(m_imguiLayoutMetadataPath, std::ios::binary);
    if (!metadataStream.is_open())
        throw std::runtime_error("Cannot write ImGui layout metadata");
    metadataStream << json{{"schema", 1}, {"display_scale", displayScale}}.dump(2) << '\n';
    if (!metadataStream.good())
        throw std::runtime_error("Failed while writing ImGui layout metadata");
}

} // namespace infernux
