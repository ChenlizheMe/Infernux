#include "InxRenderer.h"

#include "CaptureService.h"
#include "FullscreenRenderer.h"
#include "GameScreenOutputs.h"
#include "SceneRenderGraph.h"
#include "SceneRenderTarget.h"
#include "SceneShadowMeshDemand.h"
#include "SceneSkyboxDraw.h"
#include "gui/InxGUI.h"
#include "host/RendererBackendHost.h"
#include "particle/ParticleGpuSystemManager.h"

#include <SDL3/SDL.h>
#include <algorithm>
#include <core/threading/FrameWorkOwner.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/resources/InxMesh/InxMesh.h>
#include <function/resources/ShaderAsset/FullscreenProgramAsset.h>
#include <function/scene/MeshRenderer.h>
#include <function/scene/SceneManager.h>
#include <function/scene/SceneRenderBridge.h>
#include <function/scene/SceneRenderExtractor.h>
#include <function/scene/SkinnedMeshRenderer.h>
#include <function/scene/TransformECSStore.h>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace infernux
{

void InxRenderer::PrepareStartupGraphics(const std::string &document)
{
    auto cache = m_vkCore->ShaderPrograms().GetFullscreenPipelineCache();
    for (auto &[id, key] : ReadFullscreenPipelineRecipes(document)) {
        key.program = cache->AcquireProgram(key.shaderName);
        m_startupGraphicsPipelines.emplace_back(id, cache->PreparePipeline(key));
    }
}

std::vector<uint32_t> InxRenderer::PollStartupGraphics()
{
    std::vector<uint32_t> ready;
    auto &pipelines = m_startupGraphicsPipelines;
    pipelines.erase(std::remove_if(pipelines.begin(), pipelines.end(),
                                   [&ready](const auto &entry) {
                                       if (!entry.second->TryPublish())
                                           return false;
                                       ready.push_back(entry.first);
                                       return true;
                                   }),
                    pipelines.end());
    return ready;
}

void InxRenderer::WaitForPresentation()
{
    if (m_vkCore)
        m_vkCore->WaitForPresentation();
}

void InxRenderer::WaitForGpuIdle()
{
    if (!m_vkCore) {
        return;
    }

    if (m_sceneRenderGraph) {
        m_sceneRenderGraph->ClearCachedFrameState();
    }
    for (auto &[cameraId, graph] : m_gameRenderGraphs) {
        (void)cameraId;
        graph->ClearCachedFrameState();
    }

    m_vkCore->SetDrawCalls(nullptr);

    m_vkCore->WaitForPresentation();
    m_vkCore->WaitDeviceIdle();
    m_vkCore->FlushRetiredGpuResources();

    SDL_PumpEvents();
}

void InxRenderer::RetireActiveSceneViews()
{
    if (!m_vkCore)
        return;

    const auto &authoring = SceneManager::Instance().AuthoringWorld();
    const auto *current = WorldExecutionScope::Current();
    const auto &world = current ? *current : authoring;
    if (world.id == authoring.id)
        InvalidateGpuViewStateForSceneBoundary();
    RetireRuntimeRenderFrame(world.id, /*keepScreenConsumers=*/true);
    RequestFullSpeedFrame();
}

std::string InxRenderer::GetSceneViewError() const
{
    if (!m_sceneRenderGraph)
        return {};
    if (const auto *error = m_sceneRenderGraph->GetWorldRayMaterialError())
        return *error;
    return m_sceneRenderGraph->HasRejectedOutput() ? "Scene render graph preparation failed. See Console." : "";
}

void InxRenderer::PrepareSceneAssets(bool waitForMeshUploads)
{
    auto &bridge = SceneRenderBridge::Instance();
    std::shared_ptr<const RenderWorldFrame> world;
    SceneRenderExtractor extractor;
    RenderWorldSnapshot prepared;
    auto &manager = SceneManager::Instance();
    auto *owner = WorldExecutionScope::Current();
    if (owner && owner != &manager.AuthoringWorld()) {
        manager.PublishSkeletonPoses();
        const TransformECSStore::PhysicsPoseReadScope authored(TransformECSStore::Instance());
        (void)extractor.ExtractRuntimeFrame(prepared, *owner);
        world = prepared.Acquire();
    } else {
        bridge.PrepareFrame();
        world = manager.IsRuntimeWorldManagementActive() ? bridge.AcquirePreparedEditorFrame()
                                                         : bridge.AcquirePreparedGameFrame();
    }
    if (!world)
        return;

    std::vector<const DrawCall *> required;
    const auto &draws = world->DrawCalls().drawCalls;
    std::vector<DrawCall> inactiveDraws;
    if (waitForMeshUploads) {
        std::unordered_set<uint64_t> activeObjects;
        activeObjects.reserve(draws.size());
        for (const auto &draw : draws)
            activeObjects.insert(draw.objectId);
        auto &registry = AssetRegistry::Instance();
        for (auto *renderer : manager.GetActiveMeshRenderers()) {
            if (!renderer)
                continue;
            auto *object = renderer->GetGameObject();
            if (!object || activeObjects.count(object->GetID()))
                continue;
            bool attachedGeometry = false;
            const uint32_t slotCount = std::max(1u, renderer->GetMaterialCount());
            for (uint32_t slot = 0; slot < slotCount; ++slot) {
                DrawCall dc;
                dc.objectId = object->GetID();
                dc.material = renderer->GetEffectiveMaterial(slot);
                if (!attachedGeometry && renderer->HasMeshAsset()) {
                    const auto &assetRef = renderer->GetMeshAssetRef();
                    if (registry.IsLoaded(assetRef.GetGuid()) &&
                        assetRef.GetCachedVersion() == registry.GetAssetVersion(assetRef.GetGuid())) {
                        if (auto meshPtr = assetRef.Get()) {
                            if (auto geometry = renderer->GetAssetGeometry()) {
                                dc.meshVertices = &geometry->vertices;
                                dc.meshIndices = &geometry->indices;
                                dc.meshAssetGuid = assetRef.GetGuid();
                                dc.meshRuntimeVersion = assetRef.GetCachedVersion();
                                dc.meshGeometryView = renderer->IsModelNodeLocal() ? MeshGeometryView::NodeLocal
                                                                                   : MeshGeometryView::MergedModelSpace;
                                dc.meshIndexFormat = meshPtr->GetIndexFormat();
                                dc.meshDataOwner = geometry;
                                if (auto *skinned = dynamic_cast<SkinnedMeshRenderer *>(renderer);
                                    skinned && skinned->HasRuntimeSkinnedMesh()) {
                                    dc.meshVertices = &skinned->GetRuntimeSkinnedVertices();
                                    dc.meshIndices = &skinned->GetRuntimeSkinnedIndices();
                                    if (const auto runtimeModel = skinned->GetRuntimeModelSnapshot()) {
                                        dc.meshIndexFormat = runtimeModel->indexFormat;
                                        dc.meshDataOwner = runtimeModel;
                                    }
                                }
                                attachedGeometry = true;
                            }
                        }
                    }
                }
                if (dc.material || (dc.meshVertices && dc.meshIndices))
                    inactiveDraws.push_back(std::move(dc));
            }
        }
    }
    required.reserve(draws.size() + inactiveDraws.size() + 1);
    for (const auto &draw : draws)
        required.push_back(&draw);
    for (const auto &draw : inactiveDraws)
        required.push_back(&draw);
    DrawCall skyboxDraw;
    if (const auto &lighting = world->Lighting(); lighting && lighting->skyboxMaterial) {
        skyboxDraw = MakeSceneSkyboxDraw(lighting->skyboxMaterial);
        required.push_back(&skyboxDraw);
    }
    if (waitForMeshUploads) {
        for (const auto &scene : manager.GetAllScenes()) {
            if (scene)
                SceneRenderExtractor::PrepareSceneMaterials(*scene);
        }
        if (const auto *persistent = manager.GetRuntimePersistentScene())
            SceneRenderExtractor::PrepareSceneMaterials(*persistent);
        (void)GetParticleGpuSystemManager();
        if (!inactiveDraws.empty()) {
            std::vector<std::shared_ptr<InxMaterial>> inactiveMaterials;
            std::unordered_set<const InxMaterial *> seenMaterials;
            seenMaterials.reserve(inactiveDraws.size());
            for (const auto &dc : inactiveDraws) {
                if (dc.material && seenMaterials.insert(dc.material.get()).second &&
                    CanPreviewMaterialOnMesh(dc.material)) {
                    inactiveMaterials.push_back(dc.material);
                }
            }
            if (!inactiveMaterials.empty())
                PrefetchMeshMaterials(inactiveMaterials);
        }
    }
    m_vkCore->PrepareSceneAssets(required, waitForMeshUploads);
    SDL_PumpEvents();
}

void InxRenderer::WarmUIMaterials(const std::vector<UIShaderMaterialBinding> &screenMaterials,
                                  const std::vector<UIShaderMaterialBinding> &worldMaterials)
{
    if (!m_vkCore)
        return;
    auto &registry = AssetRegistry::Instance();
    auto *database = registry.GetAssetDatabase();
    const auto warmMaterialTextures = [&](const UIShaderMaterialBinding &binding) {
        if (binding.materialGuid.empty())
            return;
        const auto material = registry.GetAsset<InxMaterial>(binding.materialGuid);
        if (!material)
            return;
        m_vkCore->PrepareMaterialTextureAssets(material);
        for (const auto &[name, property] : material->GetAllProperties()) {
            if (property.type != MaterialPropertyType::Texture2D || material->HasRuntimeTextureOverride(name))
                continue;
            const auto &guid = std::get<std::string>(property.value);
            if (guid.empty() || guid == "white" || guid == "black" || guid == "normal")
                continue;
            if (!database || (database->GetMetaByGuid(guid) &&
                              database->GetMetaByGuid(guid)->GetResourceType() == ResourceType::Texture)) {
                (void)m_vkCore->ResolveMaterialTexture(guid, name, material->GetTextureSampler(name), true);
            }
        }
    };
    for (const auto &binding : screenMaterials)
        warmMaterialTextures(binding);
    for (const auto &binding : worldMaterials)
        warmMaterialTextures(binding);
    if (m_screenUIRenderer)
        m_screenUIRenderer->WarmMaterials(screenMaterials, worldMaterials);
    SDL_PumpEvents();
}

void InxRenderer::PrefetchMeshMaterials(const std::vector<std::shared_ptr<InxMaterial>> &materials)
{
    if (materials.empty())
        return;
    const auto *current = WorldExecutionScope::Current();
    uint64_t world = current ? current->id : PrimaryScreenWorldId();
    if (world == 0)
        world = SceneManager::Instance().CurrentWorld().id;
    bool matchedGraph = false;
    for (auto &[id, graph] : m_gameRenderGraphs) {
        if (!graph)
            continue;
        const auto &camera = graph->GetCachedCameraView();
        if (camera.worldId == world && !camera.renderToTexture) {
            graph->QueueMeshMaterials(materials);
            matchedGraph = true;
        }
    }
    if (!matchedGraph) {
        auto &pending = m_pendingWorldMeshMaterialHints[world];
        for (const auto &material : materials) {
            if (material)
                pending.emplace_back(material);
        }
    }
}

void InxRenderer::PrefetchMeshes(const std::vector<std::string> &guids)
{
    m_vkCore->Residency().PrefetchMeshes(guids);
}

bool InxRenderer::PrepareSceneMaterialTextures(const std::vector<std::string> &guids, bool wait)
{
    bool complete = true;
    for (const auto &guid : guids) {
        const auto result = m_vkCore->ResolveMaterialTexture(guid, "ParticleGraph", nullptr, wait);
        complete &= result.status != rhi::MaterialTextureStatus::Pending;
    }
    return complete;
}

void InxRenderer::QueueSceneMaterialAssets(const std::vector<std::string> &materialGuids)
{
    auto &registry = AssetRegistry::Instance();
    std::vector<DrawCall> materials;
    materials.reserve(materialGuids.size());
    for (const auto &guid : materialGuids) {
        if (auto material = registry.GetAsset<InxMaterial>(guid))
            materials.emplace_back().material = std::move(material);
    }
    std::vector<const DrawCall *> draws;
    draws.reserve(materials.size());
    for (const auto &material : materials)
        draws.push_back(&material);
    m_vkCore->PrepareSceneAssets(draws, false);
}

void InxRenderer::SetAuthoringParticlePrograms(std::vector<particle::GpuParticleOutputProgram> outputs)
{
    m_authoringParticlePrograms = std::move(outputs);
    ++m_authoringParticleRevision;
}

void InxRenderer::SetAuthoringScreenMaterials(std::vector<UIShaderMaterialBinding> materials)
{
    m_authoringScreenMaterials = std::move(materials);
    if (m_screenUIRenderer)
        m_screenUIRenderer->SetAuthoringScreenMaterials(m_authoringScreenMaterials);
}

size_t InxRenderer::GetPendingMeshUploadCount() const
{
    return m_vkCore ? m_vkCore->Residency().GetPendingMeshUploadCount() : 0;
}

uint64_t InxRenderer::GetSubmittedMeshUploadCount() const
{
    return m_vkCore ? m_vkCore->Residency().GetSubmittedMeshUploadCount() : 0;
}

size_t InxRenderer::GetResidentMeshVertexBufferCount() const
{
    return m_vkCore ? m_vkCore->Residency().GetResidentMeshVertexBufferCount() : 0;
}

uint64_t InxRenderer::GetCompletedMeshUploadCount() const
{
    return m_vkCore ? m_vkCore->Residency().GetCompletedMeshUploadCount() : 0;
}

uint64_t InxRenderer::GetAsyncMeshUploadCount() const
{
    return m_vkCore ? m_vkCore->Residency().GetAsyncMeshUploadCount() : 0;
}

size_t InxRenderer::GetPendingTextureCpuLoadCount() const
{
    return m_vkCore ? m_vkCore->Residency().GetPendingTextureCpuLoadCount() : 0;
}

size_t InxRenderer::GetPendingTextureUploadCount() const
{
    return m_vkCore ? m_vkCore->Residency().GetPendingTextureUploadCount() : 0;
}

uint64_t InxRenderer::GetSubmittedTextureUploadCount() const
{
    return m_vkCore ? m_vkCore->Residency().GetSubmittedTextureUploadCount() : 0;
}

uint64_t InxRenderer::GetCompletedTextureUploadCount() const
{
    return m_vkCore ? m_vkCore->Residency().GetCompletedTextureUploadCount() : 0;
}

uint64_t InxRenderer::GetAsyncTextureUploadCount() const
{
    return m_vkCore ? m_vkCore->Residency().GetAsyncTextureUploadCount() : 0;
}

uint64_t InxRenderer::GetStagingPoolBytes() const
{
    return m_vkCore ? m_vkCore->Residency().GetStagingPoolBytes() : 0;
}

size_t InxRenderer::GetStagingPoolBufferCount() const
{
    return m_vkCore ? m_vkCore->Residency().GetStagingPoolBufferCount() : 0;
}

uint64_t InxRenderer::GetStagingAllocationCount() const
{
    return m_vkCore ? m_vkCore->Residency().GetStagingAllocationCount() : 0;
}

uint64_t InxRenderer::GetStagingReuseCount() const
{
    return m_vkCore ? m_vkCore->Residency().GetStagingReuseCount() : 0;
}

uint64_t InxRenderer::GetStagingDiscardCount() const
{
    return m_vkCore ? m_vkCore->Residency().GetStagingDiscardCount() : 0;
}

uint64_t InxRenderer::GetTextureGpuResidentBytes() const
{
    return m_vkCore ? m_vkCore->Residency().GetTextureGpuResidentBytes() : 0;
}

uint64_t InxRenderer::GetTextureGpuBudgetBytes() const
{
    return m_vkCore ? m_vkCore->Residency().GetTextureGpuBudgetBytes() : 0;
}

size_t InxRenderer::GetTextureGpuCacheEntryCount() const
{
    return m_vkCore ? m_vkCore->Residency().GetTextureGpuCacheEntryCount() : 0;
}

size_t InxRenderer::GetRetiredTextureGpuLeaseCount() const
{
    return m_vkCore ? m_vkCore->Residency().GetRetiredTextureGpuLeaseCount() : 0;
}

uint64_t InxRenderer::GetTextureGpuEvictionCount() const
{
    return m_vkCore ? m_vkCore->Residency().GetTextureGpuEvictionCount() : 0;
}

void InxRenderer::SetTextureGpuBudgetBytes(uint64_t bytes)
{
    if (!m_vkCore)
        throw std::logic_error("Cannot set the GPU texture budget before renderer initialization");
    m_vkCore->Residency().SetTextureGpuBudgetBytes(bytes);
}

size_t InxRenderer::TrimTextureGpuBudget()
{
    if (!m_vkCore)
        throw std::logic_error("Cannot trim the GPU texture budget before renderer initialization");
    return m_vkCore->Residency().TrimTextureGpuBudget();
}

uint64_t InxRenderer::GetMeshGpuResidentBytes() const
{
    return m_vkCore ? m_vkCore->Residency().GetMeshGpuResidentBytes() : 0;
}

uint64_t InxRenderer::GetMeshGpuBudgetBytes() const
{
    return m_vkCore ? m_vkCore->Residency().GetMeshGpuBudgetBytes() : 0;
}

size_t InxRenderer::GetMeshGpuCacheEntryCount() const
{
    return m_vkCore ? m_vkCore->Residency().GetMeshGpuCacheEntryCount() : 0;
}

size_t InxRenderer::GetRetiredMeshGpuLeaseCount() const
{
    return m_vkCore ? m_vkCore->Residency().GetRetiredMeshGpuLeaseCount() : 0;
}

uint64_t InxRenderer::GetMeshGpuEvictionCount() const
{
    return m_vkCore ? m_vkCore->Residency().GetMeshGpuEvictionCount() : 0;
}

MeshIndexFormat InxRenderer::GetObjectMeshIndexFormat(uint64_t objectId) const
{
    if (!m_vkCore)
        throw std::logic_error("Cannot inspect a GPU mesh before renderer initialization");
    return m_vkCore->GetObjectIndexFormat(objectId);
}

uint64_t InxRenderer::GetObjectMeshIndexBufferBytes(uint64_t objectId) const
{
    return m_vkCore ? m_vkCore->GetObjectIndexBufferBytes(objectId) : 0;
}

void InxRenderer::SetMeshGpuBudgetBytes(uint64_t bytes)
{
    if (!m_vkCore)
        throw std::logic_error("Cannot set the GPU mesh budget before renderer initialization");
    m_vkCore->Residency().SetMeshGpuBudgetBytes(bytes);
}

size_t InxRenderer::TrimMeshGpuBudget()
{
    if (!m_vkCore)
        throw std::logic_error("Cannot trim the GPU mesh budget before renderer initialization");
    return m_vkCore->Residency().TrimMeshGpuBudget();
}

uint64_t InxRenderer::GetGpuResidencyBudgetBytes() const
{
    if (m_gpuResidencyBudgetBytes != 0)
        return m_gpuResidencyBudgetBytes;
    if (!m_vkCore)
        return 0;
    const uint64_t totalManagedBudget = m_vkCore->GetBackendContext().GetGpuResidencySnapshot().runtimeBudgetBytes;
    const uint64_t editorTextureBudget = m_gui && !m_guiPlayerMode ? m_gui->GetImGuiTextureBudgetBytes() : 0;
    return totalManagedBudget > editorTextureBudget ? totalManagedBudget - editorTextureBudget : totalManagedBudget;
}

bool InxRenderer::HasPendingBackgroundGpuWork(bool includeScreenOutputs) const
{
    if (!m_vkCore)
        return false;
    const auto stats = m_vkCore->Residency().GetTransferResidencyStats();
    return !m_retiringGameGraphs.empty() ||
           (includeScreenOutputs && m_gameScreenOutputs && m_gameScreenOutputs->HasPendingCompletion()) ||
           stats.pendingAsyncGraphicsSubmissionCount != 0 || stats.pendingGpuTransferCount != 0;
}

GpuResidencySnapshot InxRenderer::GetGpuResidencySnapshot() const
{
    GpuResidencySnapshot snapshot;
    if (!m_vkCore)
        return snapshot;

    snapshot = m_vkCore->GetBackendContext().GetGpuResidencySnapshot();
    const auto transferStats = m_vkCore->Residency().GetTransferResidencyStats();
    const uint64_t totalManagedBudget = snapshot.runtimeBudgetBytes;
    snapshot.editorTextureBudgetBytes = m_gui && !m_guiPlayerMode ? m_gui->GetImGuiTextureBudgetBytes() : 0;
    snapshot.runtimeBudgetBytes = m_gpuResidencyBudgetBytes != 0
                                      ? m_gpuResidencyBudgetBytes
                                      : (totalManagedBudget > snapshot.editorTextureBudgetBytes
                                             ? totalManagedBudget - snapshot.editorTextureBudgetBytes
                                             : totalManagedBudget);
    snapshot.budgetBytes = snapshot.runtimeBudgetBytes + snapshot.editorTextureBudgetBytes;
    snapshot.meshBytes = m_vkCore->Residency().GetMeshGpuResidentBytes();
    snapshot.textureBytes = m_vkCore->Residency().GetTextureGpuResidentBytes();
    snapshot.imguiTextureBytes = m_gui ? m_gui->GetImGuiTextureResidentBytes() : 0;
    snapshot.pendingImguiTextureBytes = m_gui ? m_gui->GetAllocatedImGuiTextureUploadBytes() : 0;
    snapshot.stagingPoolBytes = m_vkCore->Residency().GetStagingPoolBytes();
    snapshot.pendingReadbackBytes = transferStats.pendingReadbackBytes;
    snapshot.pendingReadbackCount = transferStats.pendingReadbackCount;
    snapshot.pendingGpuTransferCount = transferStats.pendingGpuTransferCount;
    snapshot.uploadTimelineEnabled = transferStats.uploadTimelineEnabled;
    snapshot.timelineUploadPublicationCount = transferStats.timelineUploadPublicationCount;
    snapshot.deviceWaitIdleCount = m_vkCore->GetDeviceWaitIdleCount();
    snapshot.shaderHotReloadRetirementCount = m_vkCore->Residency().GetShaderHotReloadRetirementCount();
    snapshot.pendingAsyncGraphicsSubmissionCount = transferStats.pendingAsyncGraphicsSubmissionCount;
    snapshot.asyncGraphicsSubmissionCount = transferStats.asyncGraphicsSubmissionCount;
    snapshot.renderTargetBytes = (m_sceneRenderTarget ? m_sceneRenderTarget->GetResidentBytes() : 0) +
                                 (m_gameScreenOutputs ? m_gameScreenOutputs->ResidentBytes() : 0);
    snapshot.renderGraphBytes = m_sceneRenderGraph ? m_sceneRenderGraph->GetResidentBytes() : 0;
    for (const auto &[cameraId, graph] : m_gameRenderGraphs) {
        (void)cameraId;
        snapshot.renderGraphBytes += graph->GetResidentBytes();
    }
    for (const auto &graph : m_retiringGameGraphs)
        snapshot.renderGraphBytes += graph->GetResidentBytes();
    snapshot.transientPoolBytes = 0;
    const MaterialGpuResidencySnapshot materialResidency = m_vkCore->Residency().GetMaterialGpuResidency();
    snapshot.materialUboBytes = materialResidency.uboBytes;
    snapshot.materialRenderDataCount = materialResidency.renderDataCount;
    snapshot.runtimeMaterialCount = materialResidency.runtimeMaterialCount;
    snapshot.assetMaterialCount = materialResidency.assetMaterialCount;
    snapshot.materialDescriptorSetCount = materialResidency.descriptorSetCount;
    snapshot.pendingMaterialTextureDescriptorSetCount = materialResidency.pendingTextureDescriptorSetCount;
    snapshot.retiredMaterialDescriptorSetCount = materialResidency.retiredDescriptorSetCount;
    // A bounded drain (or a nonblocking explicit Tick) may return with
    // the previous scene's frame, or its descriptor retirements, in flight.
    const auto &manager = SceneManager::Instance();
    snapshot.emptyWorldDrainPending = manager.GetSceneCount() == 0 && !manager.IsRuntimeWorldManagementActive() &&
                                      (m_pendingEmptyWorldDrain || m_vkCore->GetRetirementQueue().PendingCount() != 0 ||
                                       snapshot.retiredMaterialDescriptorSetCount != 0);
    snapshot.materialDescriptorPoolCount = materialResidency.descriptorPoolCount;
    snapshot.materialPipelineCount = materialResidency.pipelineCount;
    snapshot.runtimeMeshEntryCount = m_vkCore->Residency().GetRuntimeMeshGpuEntryCount();
    snapshot.runtimeMeshBytes = m_vkCore->Residency().GetRuntimeMeshGpuResidentBytes();
    snapshot.scheduledReleaseBytes = m_vkCore->Residency().GetRetiredMeshGpuLeaseBytes() +
                                     m_vkCore->Residency().GetRetiredTextureGpuLeaseBytes() +
                                     (m_gui ? m_gui->GetScheduledTextureReleaseBytes() : 0);
    snapshot.trackedBytes = snapshot.meshBytes + snapshot.textureBytes + snapshot.imguiTextureBytes +
                            snapshot.pendingImguiTextureBytes + snapshot.stagingPoolBytes +
                            snapshot.pendingReadbackBytes + snapshot.renderTargetBytes + snapshot.renderGraphBytes +
                            snapshot.transientPoolBytes + snapshot.materialUboBytes;
    snapshot.unclassifiedBytes = snapshot.allocatorAllocationBytes > snapshot.trackedBytes
                                     ? snapshot.allocatorAllocationBytes - snapshot.trackedBytes
                                     : 0;
    snapshot.effectiveAllocationBytes = snapshot.deviceLocalAllocationBytes > snapshot.scheduledReleaseBytes
                                            ? snapshot.deviceLocalAllocationBytes - snapshot.scheduledReleaseBytes
                                            : 0;
    snapshot.editorTextureEffectiveAllocationBytes =
        m_guiPlayerMode ? uint64_t{0} : snapshot.imguiTextureBytes + snapshot.pendingImguiTextureBytes;
    const uint64_t scheduledGuiBytes = m_gui ? m_gui->GetScheduledTextureReleaseBytes() : 0;
    snapshot.editorTextureEffectiveAllocationBytes -=
        std::min(snapshot.editorTextureEffectiveAllocationBytes, scheduledGuiBytes);
    snapshot.runtimeEffectiveAllocationBytes =
        snapshot.effectiveAllocationBytes > snapshot.editorTextureEffectiveAllocationBytes
            ? snapshot.effectiveAllocationBytes - snapshot.editorTextureEffectiveAllocationBytes
            : 0;
    snapshot.runtimeOverBudgetBytes = snapshot.runtimeEffectiveAllocationBytes > snapshot.runtimeBudgetBytes
                                          ? snapshot.runtimeEffectiveAllocationBytes - snapshot.runtimeBudgetBytes
                                          : 0;
    snapshot.editorTextureOverBudgetBytes =
        snapshot.editorTextureEffectiveAllocationBytes > snapshot.editorTextureBudgetBytes
            ? snapshot.editorTextureEffectiveAllocationBytes - snapshot.editorTextureBudgetBytes
            : 0;
    snapshot.overBudgetBytes = snapshot.runtimeOverBudgetBytes + snapshot.editorTextureOverBudgetBytes;
    return snapshot;
}

void InxRenderer::PollGpuCompletions()
{
    if (m_vkCore) {
        m_vkCore->CollectRetiredGpuResources();
        if (m_vkCore->GetRhiDevice().HasDeviceLocalAllocationPressure())
            (void)TrimGpuResidencyBudget();
    }
    if (m_gui)
        m_gui->PublishCompletedTextureUploads();
    if (m_gameScreenOutputs)
        m_gameScreenOutputs->Poll();
    SceneManager::Instance().FinishReadyStepPresentations();
}

bool InxRenderer::HasPendingGameScreenCompletion() const
{
    return m_gameScreenOutputs && m_gameScreenOutputs->HasPendingCompletion();
}

void InxRenderer::PollGameScreenCompletions()
{
    if (HasPendingGameScreenCompletion())
        m_gameScreenOutputs->Poll(true);
}

void InxRenderer::RetireReplacedViewTargets()
{
    if (m_replacedViewTargets.empty())
        return;
    auto &retirement = m_vkCore->GetRetirementQueue();
    const auto epoch = m_vkCore->GetLastReservedCompletionEpoch();
    const auto retired =
        std::remove_if(m_replacedViewTargets.begin(), m_replacedViewTargets.end(), [&](const auto &target) {
            if (m_gui->IsTextureReferencedByCurrentDrawData(target->GetImGuiTextureId()))
                return false;
            target->RetireResourcesAfter(retirement, epoch);
            return true;
        });
    m_replacedViewTargets.erase(retired, m_replacedViewTargets.end());
}

uint64_t InxRenderer::RegisterFrameWork(FrameWorkOwner &owner)
{
    m_frameWorkOwner = &owner;
    m_vkCore->GetRhiDevice().SetManagedHeapLimits([this] {
        if (!m_gpuResidencyBudgetBytes)
            return uint64_t{0};
        const uint64_t editor = m_gui && !m_guiPlayerMode ? m_gui->GetImGuiTextureBudgetBytes() : 0;
        return (std::min)(m_gpuResidencyBudgetBytes, (std::numeric_limits<uint64_t>::max)() - editor) + editor;
    });
    const auto textureSource = owner.AddSource(m_vkCore->Residency().GetTextureWorkSource(owner));
    m_vkCore->Residency().RegisterMeshUploadWork(owner);
    if (m_particleGpuSystemManager)
        m_particleGpuSystemManager->RegisterMeshUploadWork(owner);
    m_captureService = std::make_unique<CaptureService>(owner);
    return textureSource;
}

bool InxRenderer::AdvanceRequiredRenderResources(const std::function<FrameGpuAvailability()> &gpuAvailability)
{
    return m_vkCore->Residency().AdvanceRequiredViewResources(gpuAvailability);
}

void InxRenderer::SetGpuResidencyBudgetBytes(uint64_t bytes)
{
    if (bytes == 0)
        throw std::invalid_argument("GPU residency budget must be greater than zero");
    m_gpuResidencyBudgetBytes = bytes;
    (void)TrimGpuResidencyBudget();
}

size_t InxRenderer::TrimGpuResidencyBudget()
{
    if (!m_vkCore)
        throw std::logic_error("Cannot trim GPU residency before renderer initialization");

    const auto snapshot = GetGpuResidencySnapshot();
    const auto pressure = m_vkCore->GetRhiDevice().TakeDeviceLocalAllocationPressure();
    const auto uncoveredPressure = pressure - (std::min)(pressure, snapshot.scheduledReleaseBytes);
    auto bytesToRetire = (std::max)(snapshot.runtimeOverBudgetBytes, uncoveredPressure);
    size_t evicted = m_gui ? m_gui->TrimImGuiTextureBudget() : 0;
    while (bytesToRetire) {
        auto &residency = m_vkCore->Residency();
        const auto mesh = residency.PeekOldestMeshGpuEvictable();
        const auto texture = residency.PeekOldestTextureGpuEvictable();
        if (!mesh.valid && !texture.valid)
            break;

        const bool evictTexture =
            texture.valid &&
            (!mesh.valid || texture.lastUsedFrame < mesh.lastUsedFrame ||
             (texture.lastUsedFrame == mesh.lastUsedFrame && texture.residentBytes > mesh.residentBytes));
        const uint64_t releasedBytes =
            evictTexture ? residency.EvictOldestTextureGpu() : residency.EvictOldestMeshGpu();
        if (releasedBytes == 0)
            break;
        bytesToRetire -= (std::min)(bytesToRetire, releasedBytes);
        ++evicted;
    }
    return evicted;
}

std::vector<GpuAssetResidencyRecord> InxRenderer::GetAssetGpuResidency() const
{
    return m_vkCore ? m_vkCore->Residency().GetAssetGpuResidency() : std::vector<GpuAssetResidencyRecord>{};
}

} // namespace infernux
