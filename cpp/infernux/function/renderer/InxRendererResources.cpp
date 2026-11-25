#include "InxRenderer.h"

#include "CaptureService.h"
#include "GameScreenOutputs.h"
#include "InxVkCoreModular.h"
#include "SceneRenderGraph.h"
#include "SceneRenderTarget.h"
#include "SceneShadowMeshDemand.h"
#include "SceneSkyboxDraw.h"
#include "gui/InxGUI.h"
#include "particle/ParticleGpuSystemManager.h"

#include <SDL3/SDL.h>
#include <algorithm>
#include <core/threading/FrameWorkOwner.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/scene/SceneManager.h>
#include <function/scene/SceneRenderBridge.h>
#include <function/scene/SceneRenderExtractor.h>
#include <function/scene/TransformECSStore.h>
#include <limits>
#include <stdexcept>

namespace infernux
{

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

    // Drop the currently staged draw list as well. If the upcoming frame skips
    // re-submitting one of the graphs (for example because no valid game camera
    // exists yet), VkCore must not keep drawing the previous scene's objects.
    m_vkCore->SetDrawCalls(nullptr);

    // Scene replacement destroys meshes/materials/textures immediately.
    // A full device drain avoids probabilistic crashes from old-scene resources
    // still being referenced by previously submitted command buffers.
    m_vkCore->WaitForPresentation();
    m_vkCore->GetDeviceContext().WaitIdle();
    m_vkCore->FlushRetiredGpuResources();

    // Pump the OS message queue so Windows does not flag the application
    // as "Not Responding" during long GPU drains (scene switch, MSAA change).
    SDL_PumpEvents();
}

void InxRenderer::PrepareSceneAssets()
{
    auto &bridge = SceneRenderBridge::Instance();
    std::shared_ptr<const RenderWorldFrame> world;
    SceneRenderExtractor extractor;
    RenderWorldSnapshot prepared;
    auto &manager = SceneManager::Instance();
    auto *owner = WorldExecutionScope::Current();
    if (owner && owner != &manager.AuthoringWorld()) {
        // Cold World preparation is not a simulation frame or a presentation.
        // Capture after initial Start so runtime-created geometry is ready too.
        manager.PublishSkeletonPoses();
        // Asset residency only needs mesh and material identity. Its temporary
        // transforms must not pull device-owned body poses back to the host.
        const TransformECSStore::PhysicsPoseReadScope authored(TransformECSStore::Instance());
        (void)extractor.ExtractRuntimeFrame(prepared, *owner);
        world = prepared.Acquire();
    } else {
        bridge.PrepareFrame();
        world = bridge.AcquirePreparedEditorFrame();
    }
    if (!world)
        return;

    std::vector<const DrawCall *> required;
    // Scene readiness belongs to the loaded world, not the first camera's
    // frustum. Otherwise rotating into an unseen object schedules its first
    // upload on an interactive frame and prevents the view from being admitted.
    const auto &draws = world->DrawCalls().drawCalls;
    required.reserve(draws.size() + 1);
    for (const auto &draw : draws)
        required.push_back(&draw);
    DrawCall skyboxDraw;
    if (const auto &lighting = world->Lighting(); lighting && lighting->skyboxMaterial) {
        skyboxDraw = MakeSceneSkyboxDraw(lighting->skyboxMaterial);
        required.push_back(&skyboxDraw);
    }
    m_vkCore->PrepareSceneAssets(required);
    SDL_PumpEvents();
}

bool InxRenderer::PrepareSceneMaterialTextures(const std::vector<std::string> &guids, bool wait)
{
    bool complete = true;
    for (const auto &guid : guids) {
        const auto result = m_vkCore->ResolveTextureForMaterial(guid, "ParticleGraph", nullptr, wait);
        complete &= result.status != TextureResolveStatus::Pending;
    }
    return complete;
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
    return m_vkCore ? m_vkCore->GetPendingMeshUploadCount() : 0;
}

uint64_t InxRenderer::GetSubmittedMeshUploadCount() const
{
    return m_vkCore ? m_vkCore->GetSubmittedMeshUploadCount() : 0;
}

size_t InxRenderer::GetResidentMeshVertexBufferCount() const
{
    return m_vkCore ? m_vkCore->GetResidentMeshVertexBufferCount() : 0;
}

uint64_t InxRenderer::GetCompletedMeshUploadCount() const
{
    return m_vkCore ? m_vkCore->GetCompletedMeshUploadCount() : 0;
}

uint64_t InxRenderer::GetAsyncMeshUploadCount() const
{
    return m_vkCore ? m_vkCore->GetAsyncMeshUploadCount() : 0;
}

size_t InxRenderer::GetPendingTextureCpuLoadCount() const
{
    return m_vkCore ? m_vkCore->GetPendingTextureCpuLoadCount() : 0;
}

size_t InxRenderer::GetPendingTextureUploadCount() const
{
    return m_vkCore ? m_vkCore->GetPendingTextureUploadCount() : 0;
}

uint64_t InxRenderer::GetSubmittedTextureUploadCount() const
{
    return m_vkCore ? m_vkCore->GetSubmittedTextureUploadCount() : 0;
}

uint64_t InxRenderer::GetCompletedTextureUploadCount() const
{
    return m_vkCore ? m_vkCore->GetCompletedTextureUploadCount() : 0;
}

uint64_t InxRenderer::GetAsyncTextureUploadCount() const
{
    return m_vkCore ? m_vkCore->GetAsyncTextureUploadCount() : 0;
}

uint64_t InxRenderer::GetStagingPoolBytes() const
{
    return m_vkCore ? m_vkCore->GetStagingPoolBytes() : 0;
}

size_t InxRenderer::GetStagingPoolBufferCount() const
{
    return m_vkCore ? m_vkCore->GetStagingPoolBufferCount() : 0;
}

uint64_t InxRenderer::GetStagingAllocationCount() const
{
    return m_vkCore ? m_vkCore->GetStagingAllocationCount() : 0;
}

uint64_t InxRenderer::GetStagingReuseCount() const
{
    return m_vkCore ? m_vkCore->GetStagingReuseCount() : 0;
}

uint64_t InxRenderer::GetStagingDiscardCount() const
{
    return m_vkCore ? m_vkCore->GetStagingDiscardCount() : 0;
}

uint64_t InxRenderer::GetTextureGpuResidentBytes() const
{
    return m_vkCore ? m_vkCore->GetTextureGpuResidentBytes() : 0;
}

uint64_t InxRenderer::GetTextureGpuBudgetBytes() const
{
    return m_vkCore ? m_vkCore->GetTextureGpuBudgetBytes() : 0;
}

size_t InxRenderer::GetTextureGpuCacheEntryCount() const
{
    return m_vkCore ? m_vkCore->GetTextureGpuCacheEntryCount() : 0;
}

size_t InxRenderer::GetRetiredTextureGpuLeaseCount() const
{
    return m_vkCore ? m_vkCore->GetRetiredTextureGpuLeaseCount() : 0;
}

uint64_t InxRenderer::GetTextureGpuEvictionCount() const
{
    return m_vkCore ? m_vkCore->GetTextureGpuEvictionCount() : 0;
}

void InxRenderer::SetTextureGpuBudgetBytes(uint64_t bytes)
{
    if (!m_vkCore)
        throw std::logic_error("Cannot set the GPU texture budget before renderer initialization");
    m_vkCore->SetTextureGpuBudgetBytes(bytes);
}

size_t InxRenderer::TrimTextureGpuBudget()
{
    if (!m_vkCore)
        throw std::logic_error("Cannot trim the GPU texture budget before renderer initialization");
    return m_vkCore->TrimTextureGpuBudget();
}

uint64_t InxRenderer::GetMeshGpuResidentBytes() const
{
    return m_vkCore ? m_vkCore->GetMeshGpuResidentBytes() : 0;
}

uint64_t InxRenderer::GetMeshGpuBudgetBytes() const
{
    return m_vkCore ? m_vkCore->GetMeshGpuBudgetBytes() : 0;
}

size_t InxRenderer::GetMeshGpuCacheEntryCount() const
{
    return m_vkCore ? m_vkCore->GetMeshGpuCacheEntryCount() : 0;
}

size_t InxRenderer::GetRetiredMeshGpuLeaseCount() const
{
    return m_vkCore ? m_vkCore->GetRetiredMeshGpuLeaseCount() : 0;
}

uint64_t InxRenderer::GetMeshGpuEvictionCount() const
{
    return m_vkCore ? m_vkCore->GetMeshGpuEvictionCount() : 0;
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
    m_vkCore->SetMeshGpuBudgetBytes(bytes);
}

size_t InxRenderer::TrimMeshGpuBudget()
{
    if (!m_vkCore)
        throw std::logic_error("Cannot trim the GPU mesh budget before renderer initialization");
    return m_vkCore->TrimMeshGpuBudget();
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

bool InxRenderer::HasPendingBackgroundGpuWork() const
{
    if (!m_vkCore)
        return false;
    const auto &resources = m_vkCore->GetResourceManager();
    return !m_retiringGameGraphs.empty() || (m_gameScreenOutputs && m_gameScreenOutputs->HasPendingCompletion()) ||
           resources.GetPendingAsyncGraphicsSubmissionCount() != 0 || resources.GetPendingGpuTransferCount() != 0;
}

GpuResidencySnapshot InxRenderer::GetGpuResidencySnapshot() const
{
    GpuResidencySnapshot snapshot;
    if (!m_vkCore)
        return snapshot;

    snapshot = m_vkCore->GetBackendContext().GetGpuResidencySnapshot();
    const uint64_t totalManagedBudget = snapshot.runtimeBudgetBytes;
    snapshot.editorTextureBudgetBytes = m_gui && !m_guiPlayerMode ? m_gui->GetImGuiTextureBudgetBytes() : 0;
    snapshot.runtimeBudgetBytes = m_gpuResidencyBudgetBytes != 0
                                      ? m_gpuResidencyBudgetBytes
                                      : (totalManagedBudget > snapshot.editorTextureBudgetBytes
                                             ? totalManagedBudget - snapshot.editorTextureBudgetBytes
                                             : totalManagedBudget);
    snapshot.budgetBytes = snapshot.runtimeBudgetBytes + snapshot.editorTextureBudgetBytes;
    snapshot.meshBytes = m_vkCore->GetMeshGpuResidentBytes();
    snapshot.textureBytes = m_vkCore->GetTextureGpuResidentBytes();
    snapshot.imguiTextureBytes = m_gui ? m_gui->GetImGuiTextureResidentBytes() : 0;
    snapshot.pendingImguiTextureBytes = m_gui ? m_gui->GetAllocatedImGuiTextureUploadBytes() : 0;
    snapshot.stagingPoolBytes = m_vkCore->GetStagingPoolBytes();
    snapshot.pendingReadbackBytes = m_vkCore->GetResourceManager().GetPendingImageReadbackBytes();
    snapshot.pendingReadbackCount = m_vkCore->GetResourceManager().GetPendingImageReadbackCount();
    snapshot.pendingGpuTransferCount = m_vkCore->GetResourceManager().GetPendingGpuTransferCount();
    snapshot.uploadTimelineEnabled = m_vkCore->GetResourceManager().IsUploadTimelineEnabled();
    snapshot.timelineUploadPublicationCount = m_vkCore->GetResourceManager().GetTimelineUploadPublicationCount();
    snapshot.deviceWaitIdleCount = m_vkCore->GetDeviceContext().GetWaitIdleCount();
    snapshot.shaderHotReloadRetirementCount = m_vkCore->GetShaderHotReloadRetirementCount();
    snapshot.pendingAsyncGraphicsSubmissionCount =
        m_vkCore->GetResourceManager().GetPendingAsyncGraphicsSubmissionCount();
    snapshot.asyncGraphicsSubmissionCount = m_vkCore->GetResourceManager().GetAsyncGraphicsSubmissionCount();
    snapshot.renderTargetBytes = (m_sceneRenderTarget ? m_sceneRenderTarget->GetResidentBytes() : 0) +
                                 (m_gameScreenOutputs ? m_gameScreenOutputs->ResidentBytes() : 0);
    snapshot.renderGraphBytes = m_sceneRenderGraph ? m_sceneRenderGraph->GetResidentBytes() : 0;
    for (const auto &[cameraId, graph] : m_gameRenderGraphs) {
        (void)cameraId;
        snapshot.renderGraphBytes += graph->GetResidentBytes();
    }
    for (const auto &graph : m_retiringGameGraphs)
        snapshot.renderGraphBytes += graph->GetResidentBytes();
    // Legacy telemetry field; temporary image ownership is in each RenderGraph.
    snapshot.transientPoolBytes = 0;
    const MaterialGpuResidencySnapshot materialResidency = m_vkCore->GetMaterialGpuResidency();
    snapshot.materialUboBytes = materialResidency.uboBytes;
    snapshot.materialRenderDataCount = materialResidency.renderDataCount;
    snapshot.runtimeMaterialCount = materialResidency.runtimeMaterialCount;
    snapshot.assetMaterialCount = materialResidency.assetMaterialCount;
    snapshot.materialDescriptorSetCount = materialResidency.descriptorSetCount;
    snapshot.pendingMaterialTextureDescriptorSetCount = materialResidency.pendingTextureDescriptorSetCount;
    snapshot.retiredMaterialDescriptorSetCount = materialResidency.retiredDescriptorSetCount;
    snapshot.materialDescriptorPoolCount = materialResidency.descriptorPoolCount;
    snapshot.materialPipelineCount = materialResidency.pipelineCount;
    snapshot.runtimeMeshEntryCount = m_vkCore->GetRuntimeMeshGpuEntryCount();
    snapshot.runtimeMeshBytes = m_vkCore->GetRuntimeMeshGpuResidentBytes();
    snapshot.scheduledReleaseBytes = m_vkCore->GetRetiredMeshGpuLeaseBytes() +
                                     m_vkCore->GetRetiredTextureGpuLeaseBytes() +
                                     (m_gui ? m_gui->GetScheduledTextureReleaseBytes() : 0);
    snapshot.trackedBytes = snapshot.meshBytes + snapshot.textureBytes + snapshot.imguiTextureBytes +
                            snapshot.pendingImguiTextureBytes + snapshot.stagingPoolBytes +
                            snapshot.pendingReadbackBytes + snapshot.renderTargetBytes + snapshot.renderGraphBytes +
                            snapshot.transientPoolBytes + snapshot.materialUboBytes;
    snapshot.unclassifiedBytes = snapshot.allocatorAllocationBytes > snapshot.trackedBytes
                                     ? snapshot.allocatorAllocationBytes - snapshot.trackedBytes
                                     : 0;
    // These effective values are eviction projections, not available space
    // for a new allocation. Admission must use the actual VMA allocation above.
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
        if (m_vkCore->GetDeviceContext().GetRhiDevice().HasDeviceLocalAllocationPressure())
            (void)TrimGpuResidencyBudget();
    }
    if (m_gui)
        m_gui->PublishCompletedTextureUploads();
    if (m_gameScreenOutputs)
        m_gameScreenOutputs->Poll();
    SceneManager::Instance().FinishReadyStepPresentations();
}

void InxRenderer::RetireReplacedViewTargets()
{
    if (m_replacedViewTargets.empty())
        return;
    // Cached GUI data can submit the old descriptor again. After it is
    // replaced, retire against the last epoch that could have used it.
    auto &retirement = m_vkCore->GetRetirementQueue();
    const auto epoch = m_vkCore->GetBackendContext().Queues().GetLastReservedCompletionEpoch();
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
    m_vkCore->GetDeviceContext().GetRhiDevice().SetManagedHeapLimits([this] {
        if (!m_gpuResidencyBudgetBytes)
            return uint64_t{0};
        const uint64_t editor = m_gui && !m_guiPlayerMode ? m_gui->GetImGuiTextureBudgetBytes() : 0;
        return (std::min)(m_gpuResidencyBudgetBytes, (std::numeric_limits<uint64_t>::max)() - editor) + editor;
    });
    const auto textureSource = owner.AddSource(m_vkCore->GetTextureWorkSource(owner));
    m_vkCore->RegisterMeshUploadWork(owner);
    if (m_particleGpuSystemManager)
        m_particleGpuSystemManager->RegisterMeshUploadWork(owner);
    m_captureService = std::make_unique<CaptureService>(owner);
    return textureSource;
}

bool InxRenderer::AdvanceRequiredRenderResources(const std::function<FrameGpuAvailability()> &gpuAvailability)
{
    return m_vkCore->AdvanceRequiredMeshUploads(gpuAvailability);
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
    const auto pressure = m_vkCore->GetDeviceContext().GetRhiDevice().TakeDeviceLocalAllocationPressure();
    const auto uncoveredPressure = pressure - (std::min)(pressure, snapshot.scheduledReleaseBytes);
    auto bytesToRetire = (std::max)(snapshot.runtimeOverBudgetBytes, uncoveredPressure);
    size_t evicted = m_gui ? m_gui->TrimImGuiTextureBudget() : 0;
    while (bytesToRetire) {
        enum class Domain
        {
            None,
            Mesh,
            Texture,
        };
        Domain domain = Domain::None;
        GpuEvictionCandidate selected;
        const auto consider = [&](Domain candidateDomain, GpuEvictionCandidate candidate) {
            if (!candidate.valid)
                return;
            if (!selected.valid || candidate.lastUsedFrame < selected.lastUsedFrame ||
                (candidate.lastUsedFrame == selected.lastUsedFrame &&
                 candidate.residentBytes > selected.residentBytes)) {
                selected = candidate;
                domain = candidateDomain;
            }
        };
        consider(Domain::Mesh, m_vkCore->PeekOldestMeshGpuEvictable());
        consider(Domain::Texture, m_vkCore->PeekOldestTextureGpuEvictable());
        if (!selected.valid)
            break;

        uint64_t releasedBytes = 0;
        switch (domain) {
        case Domain::Mesh:
            releasedBytes = m_vkCore->EvictOldestMeshGpu();
            break;
        case Domain::Texture:
            releasedBytes = m_vkCore->EvictOldestTextureGpu();
            break;
        case Domain::None:
            break;
        }
        if (releasedBytes == 0)
            break;
        bytesToRetire -= (std::min)(bytesToRetire, releasedBytes);
        ++evicted;
    }
    return evicted;
}

std::vector<GpuAssetResidencyRecord> InxRenderer::GetAssetGpuResidency() const
{
    return m_vkCore ? m_vkCore->GetAssetGpuResidency() : std::vector<GpuAssetResidencyRecord>{};
}

} // namespace infernux
