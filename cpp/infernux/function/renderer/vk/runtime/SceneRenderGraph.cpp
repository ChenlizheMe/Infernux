/**
 * @file SceneRenderGraph.cpp
 * @brief Implementation of RenderGraph-based scene rendering
 *
 * Prepares Vulkan scene bindings and pass commands for RhiRenderGraph.
 */

#include "Frustum.h"
#include "FullscreenRenderer.h"
#include "GameScreenOutput.h"
#include "InxVkCoreModular.h"
#include "MsaaPolicy.h"
#include "OutlineRenderer.h"
#include "RenderGraphRegionCopy.h"
#include "RenderSurfaceRecords.h"
#include "RenderViewHistory.h"
#include "RenderViewUniforms.h"
#include "RenderWorld.h"
#include "RendererSelection.h"
#include "SceneDrawRouting.h"
#include "SceneRenderGraphBackend.h"
#include "SceneRenderTarget.h"
#include "SceneShadowMeshDemand.h"
#include "ScriptableRenderContext.h"
#include "VkSceneMeshVisibility.h"
#include "gui/InxScreenUIRenderer.h"
#include "gui/WorldUIDepthReplay.h"
#include "particle/ParticleGpuBounds.h"
#include "particle/ParticleGpuCuller.h"
#include "particle/ParticleGpuDrawRegistry.h"
#include "particle/ParticleGpuSorter.h"
#include "particle/ParticleGpuSystemManager.h"
#include "raytracing/RayWorldGeometry.h"
#include "raytracing/RayWorldMaterials.h"
#include "rhi/RhiComputeBuffer.h"
#include "rhi/RhiComputeKernel.h"
#include "vk/RhiVulkanTypes.h"
#include "vk/VkDeviceContext.h"
#include "vk/VkPipelineManager.h"
#include "vk/VkRenderUtils.h"
#include "vk/VulkanRhiDevice.h"
#include <SDL3/SDL.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <core/config/EngineConfig.h>
#include <core/error/InxError.h>
#include <core/types/ColorSpace.h>
#include <cstring>
#include <function/renderer/rhi/RhiBuffer.h>
#include <function/resources/AssetDatabase/AssetDatabase.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/resources/InxTexture/InxTexture.h>
#include <function/resources/ShaderAsset/FullscreenProgramAsset.h>
#include <function/resources/ShaderAsset/ShaderAuthorInputs.h>
#include <function/scene/Camera.h>
#include <function/scene/Light.h>
#include <function/scene/LightingData.h>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unordered_set>

namespace infernux
{

std::shared_ptr<GraphBufferCapture> SceneRenderGraph::CaptureBuffer(const std::string &name)
{
    if (!m_hasPythonGraph || !m_pythonGraphValid)
        throw std::invalid_argument("No exported buffer in this view: " + name);
    return m_graphResults.CaptureBuffer(m_pythonGraphDesc, m_renderView.id, name);
}

std::shared_ptr<GraphFramePublication> SceneRenderGraph::PreparePublication(const GraphEventInterests &interests)
{
    return m_graphResults.Prepare(
        m_pythonGraphDesc, m_graphWork, m_graphBufferContents, m_graphBufferWrites, m_executedEventPasses, interests,
        m_renderView.id, m_historyEpoch,
        [this]() -> std::shared_ptr<GraphEventViewSample> {
            if (!m_hasCachedCameraVP || !m_cameraMatricesStaged)
                return {};
            return std::make_shared<GraphEventViewSample>(GraphEventViewSample{
                m_width, m_height, m_temporalJitterNdc, m_cachedView, m_cachedProj, m_cachedUnjitteredProj,
                m_cameraHistoryValid ? std::optional{m_previousViewProj} : std::nullopt});
        },
        m_screenAdmission, &m_computeBufferReads);
}

namespace
{

constexpr uint64_t kShadowHashOffset = 1469598103934665603ull;
constexpr uint64_t kShadowHashPrime = 1099511628211ull;

void HashShadowBytes(uint64_t &hash, const void *data, size_t size)
{
    const auto *bytes = static_cast<const uint8_t *>(data);
    for (size_t index = 0; index < size; ++index) {
        hash ^= bytes[index];
        hash *= kShadowHashPrime;
    }
}

template <typename T> void HashShadowValue(uint64_t &hash, const T &value)
{
    static_assert(std::is_trivially_copyable_v<T>);
    HashShadowBytes(hash, &value, sizeof(T));
}

} // namespace

// ============================================================================
// Constructor / Destructor
// ============================================================================

SceneRenderGraph::SceneRenderGraph()
    : m_backend(std::make_unique<BackendState>(*this)),
      m_particleViewDiagnosticState(std::make_shared<ParticleViewDiagnosticState>())
{
}

SceneRenderGraph::~SceneRenderGraph()
{
    Destroy();
}

uint64_t SceneRenderGraph::GetResidentBytes() const
{
    uint64_t bytes = m_backend->graphBindings ? m_backend->graphBindings->GetTransientResidentBytes() : 0;
    for (const auto &[key, history] : m_backend->viewGraph.TemporalHistories().Entries())
        bytes += history.residentBytes;
    return bytes;
}

// ============================================================================
// Initialization
// ============================================================================

bool SceneRenderGraph::Initialize(rhi::RendererBackendHost *backend, SceneRenderTarget *sceneTarget,
                                  rhi::RenderViewKind viewKind, std::shared_ptr<rhi::RenderTexture> output,
                                  std::shared_ptr<const rhi::RenderTextureGeneration> generation,
                                  rhi::RenderViewId viewId)
{
    auto *vkCore = static_cast<InxVkCoreModular *>(backend);
    if (!vkCore || (!sceneTarget && !output)) {
        INXLOG_ERROR("SceneRenderGraph::Initialize: Invalid parameters");
        return false;
    }

    m_backendHost = backend;
    m_backend->vkCore = vkCore;
    m_screenTarget = sceneTarget;
    if (output) {
        m_outputTexture = std::move(output);
        m_outputGeneration = generation ? std::move(generation) : m_outputTexture->Acquire();
        m_outputTarget = std::make_unique<SceneRenderTarget>(backend);
        m_outputTarget->BindAttachments(m_outputGeneration);
        sceneTarget = m_outputTarget.get();
    }
    m_sceneTarget = sceneTarget;
    m_width = sceneTarget->GetWidth();
    m_height = sceneTarget->GetHeight();
    ++m_resourceAccessRevision;

    m_renderView.id = viewId == rhi::InvalidRenderViewId ? rhi::AllocateRenderViewId() : viewId;
    m_renderView.device = vkCore->GetDeviceContext().GetDeviceId();
    m_renderView.kind = viewKind;
    m_renderView.output = rhi::RenderOutputKind::OffscreenTexture;
    m_renderView.width = m_width;
    m_renderView.height = m_height;
    m_renderView.colorFormat = sceneTarget->GetColorFormat();
    m_renderView.depthFormat = sceneTarget->GetDepthFormat();
    m_renderView.samples = sceneTarget->GetMsaaSamples();
    m_renderView.revision = 1;

    m_backend->graphBindings->Initialize(&vkCore->GetDeviceContext(), &vkCore->GetRetirementQueue(),
                                         &vkCore->GetBackendContext().Queues());
    m_backend->graphBindings->SetRenderView(m_renderView);

    // Logical identity is immediate; an unused successor must not allocate a
    // complete set of view buffers and descriptors before it is replaced.
    m_shadowCameraResourceId = vkCore->CreateShadowCameraResources();
    if (m_shadowCameraResourceId == 0) {
        INXLOG_ERROR("SceneRenderGraph: failed to allocate camera-local shadow resource identity");
        return false;
    }
    return true;
}

bool SceneRenderGraph::EnsureViewGpuResources()
{
    if (m_viewGpuResourcesReady)
        return true;
    if (!m_backend->vkCore || !m_sceneTarget || !m_sceneTarget->IsReady())
        return false;

    // Every early return and exception rolls back this same owned subset.
    // Logical view identity and RenderGraph image inventory remain untouched.
    struct Rollback
    {
        SceneRenderGraph &graph;
        ~Rollback()
        {
            if (!graph.m_viewGpuResourcesReady)
                graph.ReleaseViewGpuResources();
        }
    } rollback{*this};
    auto *vkCore = m_backend->vkCore;
    // Allocate a complete camera-local lighting domain. Geometry and particles
    // share this camera's atlas and LightingUBO, but Scene, Game and future
    // camera graphs never overwrite one another's shadow state.
    auto &rhiDevice = vkCore->GetDeviceContext().GetRhiDevice();
    rhi::BufferDesc lightingBufferDesc{};
    lightingBufferDesc.byteSize = sizeof(ShaderLightingUBO);
    lightingBufferDesc.usage = rhi::BufferUsageFlags::Uniform;
    lightingBufferDesc.memory = rhi::BufferMemory::Upload;
    rhi::BufferDesc cameraBufferDesc{};
    cameraBufferDesc.byteSize = sizeof(UniformBufferObject);
    cameraBufferDesc.usage = rhi::BufferUsageFlags::Uniform;
    cameraBufferDesc.memory = rhi::BufferMemory::Upload;
    rhi::BufferDesc globalsBufferDesc = cameraBufferDesc;
    globalsBufferDesc.byteSize = sizeof(EngineGlobalsUBO);
    for (auto &frame : m_backend->perViewFrames) {
        frame.globals.buffer = rhiDevice.CreateBuffer(globalsBufferDesc);
        frame.cameraMatrix = rhiDevice.CreateBuffer(cameraBufferDesc);
        frame.editorOverlayCameraMatrix = rhiDevice.CreateBuffer(cameraBufferDesc);
        if (!frame.globals.buffer.IsValid() || !frame.cameraMatrix.IsValid() ||
            !frame.editorOverlayCameraMatrix.IsValid()) {
            INXLOG_ERROR("SceneRenderGraph: failed to allocate camera-local matrix UBO");
            return false;
        }
    }
    for (auto &frame : m_backend->perViewFrames) {
        frame.lighting = rhiDevice.CreateBuffer(lightingBufferDesc);
        if (!frame.lighting.IsValid()) {
            INXLOG_ERROR("SceneRenderGraph: failed to allocate camera-local LightingUBO");
            return false;
        }
    }
    if (!m_cameraCanonicalLights.Initialize(rhiDevice, EngineConfig::kFrameSlotCapacity)) {
        INXLOG_ERROR("SceneRenderGraph: failed to allocate camera-local canonical light buffers");
        return false;
    }
    m_perViewLayout = vkCore->GetPerViewBindingLayout();
    if (!m_perViewLayout.IsValid()) {
        INXLOG_ERROR("SceneRenderGraph: failed to register the canonical per-view descriptor layout");
        return false;
    }
    const auto &defaults = vkCore->GetMaterialPipelineManager().GetDescriptorManager();
    m_defaultEnvironmentView = rhiDevice.RegisterTextureView(defaults.GetDefaultImageView());
    for (uint32_t i = 0; i < EngineConfig::kFrameSlotCapacity; ++i) {
        auto &frame = m_backend->perViewFrames[i];
        frame.geometryDescriptor = vkCore->AllocatePerViewDescriptorLease();
        frame.particleDescriptor = vkCore->AllocatePerViewDescriptorLease();
        frame.editorOverlayDescriptor = vkCore->AllocatePerViewDescriptorLease();
        frame.geometryGroup = rhiDevice.RegisterBindGroup(frame.GeometrySet());
        frame.particleGroup = rhiDevice.RegisterBindGroup(frame.ParticleSet());
        frame.editorOverlayGroup = rhiDevice.RegisterBindGroup(frame.EditorOverlaySet());
        if (!frame.geometryDescriptor.IsValid() || !frame.particleDescriptor.IsValid() ||
            !frame.editorOverlayDescriptor.IsValid() || !frame.geometryGroup.IsValid() ||
            !frame.particleGroup.IsValid() || !frame.editorOverlayGroup.IsValid()) {
            INXLOG_ERROR("SceneRenderGraph: failed to allocate the canonical per-view descriptor resources [", i, "]");
            return false;
        }
        const VkBuffer lightingBuffer = rhiDevice.Resolve(frame.lighting);
        const VkBuffer cameraBuffer = rhiDevice.Resolve(frame.cameraMatrix);
        vkCore->UpdatePerViewLightingBuffer(frame.GeometrySet(), lightingBuffer, sizeof(ShaderLightingUBO));
        vkCore->UpdatePerViewLightingBuffer(frame.ParticleSet(), lightingBuffer, sizeof(ShaderLightingUBO));
        vkCore->UpdatePerViewLightingBuffer(frame.EditorOverlaySet(), lightingBuffer, sizeof(ShaderLightingUBO));
        vkCore->UpdatePerViewCameraBuffer(frame.GeometrySet(), cameraBuffer, sizeof(UniformBufferObject));
        vkCore->UpdatePerViewCameraBuffer(frame.ParticleSet(), cameraBuffer, sizeof(UniformBufferObject));
        vkCore->UpdatePerViewCameraBuffer(frame.EditorOverlaySet(), rhiDevice.Resolve(frame.editorOverlayCameraMatrix),
                                          sizeof(UniformBufferObject));
        frame.fullscreenBindings.buffers[4] = {4, rhi::BindingType::UniformBuffer, frame.lighting, 0,
                                               sizeof(ShaderLightingUBO)};
        frame.fullscreenBindings.buffers[5] = {5, rhi::BindingType::UniformBuffer, frame.cameraMatrix, 0,
                                               sizeof(UniformBufferObject)};
        frame.fullscreenBindings.buffers[7] = {7, rhi::BindingType::UniformBuffer, frame.cameraMatrix, 0,
                                               sizeof(UniformBufferObject)};
        frame.fullscreenBindings.textures[kSunShadowMaskViewBinding] = SunShadowMaskBinding(m_defaultEnvironmentView);
    }

    // Initialize fullscreen effect renderer for FullscreenQuad passes
    m_fullscreenRenderer.Initialize(vkCore);

    m_sceneDepthResolveSupported =
        vkCore->GetDeviceContext()
            .GetCapabilities()
            .CheckFormat(rhi::PixelFormat::R32SFloat, rhi::FormatFeature::Sampled | rhi::FormatFeature::Storage)
            .IsSupported();

    m_viewGpuResourcesReady = true;
    return true;
}

void SceneRenderGraph::InvalidateBeforeTargetReplacement()
{
    if (HasOutputTexture())
        return; // A screen resize does not replace this camera's allocation.
    m_graphBuilt = false;
    m_needsCompile = true;
    if (!m_graphWork.instances.empty()) {
        RetireWorkInstances();
        m_needsRebuild = true;
    }
}

void SceneRenderGraph::SetOutputTexture(std::shared_ptr<rhi::RenderTexture> output)
{
    auto generation = output ? output->Acquire() : nullptr;
    SetOutputTextureGeneration(std::move(output), std::move(generation));
}

void SceneRenderGraph::SetOutputTextureGeneration(std::shared_ptr<rhi::RenderTexture> output,
                                                  std::shared_ptr<const rhi::RenderTextureGeneration> generation)
{
    if (m_outputTexture == output && m_outputGeneration == generation)
        return;
    ++m_resourceAccessRevision;
    m_outputTexture = std::move(output);
    m_outputGeneration = generation;
    if (generation) {
        if (!m_outputTarget)
            m_outputTarget = std::make_unique<SceneRenderTarget>(m_backend->vkCore);
        m_outputTarget->BindAttachments(generation);
    }
    m_sceneTarget = nullptr;
    ReplaceSceneTarget(m_screenTarget);
    if (!m_outputTexture)
        m_outputTarget.reset();
    m_pythonGraphSourceRevision = 0; // Output domain can change without changing the Python artifact.
    SetEffectiveMsaaSamples(m_effectiveMsaaSamples);
}

bool SceneRenderGraph::SetCameraViewport(const RenderViewData &view)
{
    auto *output = m_outputTarget && m_outputTexture ? m_outputTarget.get() : m_screenTarget;
    if (!output || !output->GetAttachments())
        return false;
    const bool changed =
        m_viewport.Prepare(m_backend->vkCore->GetDeviceContext().GetRhiDevice(),
                           "camera-viewport/" + std::to_string(m_renderView.id), output->GetAttachments(), view.rect);
    const auto generation = m_viewport.Work() ? m_viewport.Work()->Acquire() : nullptr;
    if (changed || generation != m_viewportGeneration) {
        m_sceneTarget = nullptr;
        m_viewportGeneration = generation;
        if (generation) {
            if (!m_viewportWorkTarget)
                m_viewportWorkTarget = std::make_unique<SceneRenderTarget>(m_backend->vkCore);
            m_viewportWorkTarget->BindAttachments(generation);
        } else {
            m_viewportWorkTarget.reset();
        }
        ReplaceSceneTarget(m_screenTarget);
        SetEffectiveMsaaSamples(m_effectiveMsaaSamples);
    }
    return !m_viewport.IsEmpty();
}

RenderViewAccess SceneRenderGraph::GetResourceAccess() const
{
    RenderViewAccess access;
    access.viewId = m_renderView.id;
    if (m_hasPythonGraph && !m_pythonGraphValid)
        return access;
    (void)AppendPendingGraphBufferResults(access, m_liveBufferInputs);
    if (!m_outputGeneration) {
        if (m_screenAdmission)
            access.screenOutputId = m_screenAdmission->outputId;
        else
            access.writes.push_back(m_screenTarget);
    }
    const auto &device = m_backend->vkCore->GetDeviceContext().GetRhiDevice();
    const auto addWrite = [&](const rhi::TextureResource *attachment, bool expected) {
        if (!attachment)
            return false;
        const bool writes =
            m_graphBuilt ? m_backend->graphBindings->HasLiveWriteToImage(device.Resolve(attachment->GetTexture()))
                         : expected;
        if (!writes)
            return false;
        if (std::find(access.writes.begin(), access.writes.end(), attachment) == access.writes.end())
            access.writes.push_back(attachment);
        return true;
    };
    if (m_outputGeneration) {
        addWrite(m_outputGeneration->color.get(), true);
        addWrite(m_outputGeneration->multisampleColor.get(), true);
        addWrite(m_outputGeneration->depth.get(), true);
    }
    const auto &executionOrder = m_backend->viewGraph.CompiledPassOrder();
    const auto hasLiveAuthorPass = [&](const auto &matches) {
        return std::any_of(executionOrder.begin(), executionOrder.end(), [&](uint32_t passId) {
            const auto &scope = m_backend->deferredColorScope;
            if (scope && scope->nativePass == passId)
                return matches(m_pythonGraphDesc.passes[scope->lightingAuthorPass]) ||
                       (scope->skyAuthorPass && matches(m_pythonGraphDesc.passes[*scope->skyAuthorPass])) ||
                       (scope->transparentAuthorPass &&
                        matches(m_pythonGraphDesc.passes[*scope->transparentAuthorPass]));
            const auto author = m_authorPassIndices.find(passId);
            return author != m_authorPassIndices.end() && matches(m_pythonGraphDesc.passes[author->second.index]);
        });
    };
    for (const auto &texture : m_pythonGraphDesc.textures) {
        if (texture.role != GraphTextureRole::Persistent)
            continue;
        const auto bound = m_importedTextureBindings.find(texture.name);
        const auto generation = m_graphBuilt ? nullptr : texture.AcquireRenderTextureGeneration();
        const auto *attachment = generation ? ResolveGraphTextureAttachment(*generation, texture.attachment)
                                 : bound == m_importedTextureBindings.end() ? nullptr
                                                                            : bound->second.persistentAttachment;
        if (!attachment)
            continue;
        const bool expected =
            !m_graphBuilt && std::any_of(m_pythonGraphDesc.passes.begin(), m_pythonGraphDesc.passes.end(),
                                         [&](const auto &pass) { return pass.WritesTexture(texture.name); });
        if (addWrite(attachment, expected) || !m_graphBuilt)
            continue;
        const bool reads = m_pythonGraphDesc.outputTexture == texture.name ||
                           m_pythonGraphDesc.linearOutputTexture == texture.name ||
                           hasLiveAuthorPass([&](const auto &pass) { return pass.ReadsTexture(texture.name); });
        if (reads)
            access.AddTextureRead(attachment, texture.requireCurrentWrite);
    }
    if (m_graphBuilt)
        for (const auto &read : m_materialTextureReads)
            if (hasLiveAuthorPass([&](const auto &pass) { return pass.name == read.passName; }) &&
                !HasLocalGraphTextureProducer(m_pythonGraphDesc, read))
                access.AddTextureRead(read.generation->color.get(), false);
    return access;
}

bool SceneRenderGraph::HasPendingPipelines() const
{
    return !m_pendingFullscreenPipelines.empty() || m_particlePipelinesPending || m_meshPipelinesPending ||
           m_builtinComputePipelinesPending;
}

bool SceneRenderGraph::HasPendingBufferInputs(bool forStep) const
{
    // SubmitCulling records readiness for this view's exact geometry. The
    // revision is only a ready marker here; another view changing its bindings
    // must not withhold this view. Retry the retained plan after uploads finish
    // rather than publishing a clear-only image as the completed World frame.
    const bool geometry = m_hasCachedDrawCalls && m_cachedObjectBufferRevision == 0;
    const bool pending = HasPendingPipelines() || m_worldRayPending || m_graphWorkReadsPending || geometry ||
                         HasPendingResultInputs(forStep);
    if (pending) {
        static const bool auditPresent = SDL_getenv("INFERNUX_PRESENT_AUDIT") != nullptr;
        if (auditPresent) {
            const auto stamp = std::chrono::steady_clock::now().time_since_epoch();
            SDL_Log(
                "INFERNUX_PRESENT_BLOCKED now_ns=%llu geometry=%d mesh=%d particle=%d fullscreen=%d "
                "compute=%d rays=%d reads=%d result=%d",
                static_cast<unsigned long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(stamp).count()),
                int(geometry), int(m_meshPipelinesPending), int(m_particlePipelinesPending),
                int(!m_pendingFullscreenPipelines.empty()), int(m_builtinComputePipelinesPending),
                int(m_worldRayPending), int(m_graphWorkReadsPending), int(HasPendingResultInputs(forStep)));
        }
    }
    return pending;
}

bool SceneRenderGraph::HasPendingResultInputs(bool forStep) const
{
    return std::any_of(m_liveBufferInputs.begin(), m_liveBufferInputs.end(), [forStep](const auto *buffer) {
        return buffer->input->IsWaitingForResult() && (!forStep || buffer->input->HoldsStep());
    });
}

void SceneRenderGraph::CacheLiveAuthorPasses()
{
    m_executedEventPasses.clear();
    m_liveBufferInputs.clear();
    m_liveGraphWork.assign(m_pythonGraphDesc.passes.size(), {});
    std::unordered_map<std::string_view, const GraphBufferDesc *> inputs;
    for (const auto &buffer : m_pythonGraphDesc.buffers) {
        const auto &storage = ResolveGraphBufferStorage(m_pythonGraphDesc, buffer);
        if (storage.input)
            inputs.emplace(buffer.name, &storage);
    }
    const auto read = [&](std::string_view name) {
        const auto input = inputs.find(name);
        if (input != inputs.end() &&
            std::find(m_liveBufferInputs.begin(), m_liveBufferInputs.end(), input->second) == m_liveBufferInputs.end())
            m_liveBufferInputs.push_back(input->second);
    };
    // Native export passes are retained reads even when the author only
    // exports an imported slot and no other pass consumes it.
    for (const auto &buffer : m_pythonGraphDesc.buffers)
        if (buffer.exportLayout)
            read(buffer.name);
    if (m_authorPassIndices.empty())
        return;
    const auto &order = m_backend->viewGraph.CompiledPassOrder();
    std::unordered_set<size_t> seen;
    // A split author pass publishes at its last live piece. Identify slots
    // by their authored binding; several slots can alias one GPU allocation.
    for (auto nativePass = order.rbegin(); nativePass != order.rend(); ++nativePass) {
        const auto author = m_authorPassIndices.find(*nativePass);
        if (author == m_authorPassIndices.end())
            continue;
        const auto &record = author->second;
        const auto &pass = m_pythonGraphDesc.passes[record.index];
        if (record.dispatch)
            m_liveGraphWork[record.index].push_back(static_cast<uint32_t>(*record.dispatch));
        const bool firstLivePart = seen.insert(record.index).second;
        if (firstLivePart && !pass.events.empty())
            m_executedEventPasses.push_back(static_cast<uint32_t>(record.index));
        if (inputs.empty())
            continue;
        if (record.dispatch) {
            const auto &dispatch = m_graphWork.passUses.at(pass.name)->at(*record.dispatch);
            for (const auto &use : dispatch)
                if (!use.IsTexture() && use.Reads())
                    read(use.resource);
            continue;
        }
        if (!firstLivePart)
            continue;
        for (const auto &access : pass.bufferAccesses)
            if (access.type != GraphBufferAccessType::StorageWrite &&
                access.type != GraphBufferAccessType::TransferWrite)
                read(access.resource);
        for (const auto &command : pass.commands)
            if (command.type == GraphCommandType::CopyBuffer || command.type == GraphCommandType::CopyBufferToTexture)
                read(command.sourceResource);
    }
    std::reverse(m_executedEventPasses.begin(), m_executedEventPasses.end());
}

void SceneRenderGraph::BindScreenOutput(SceneRenderTarget *target, std::shared_ptr<const void> storageOwner,
                                        std::shared_ptr<const GameScreenAdmission> admission)
{
    // The schedule uses the admitted output identity across compatible slots.
    if (!m_screenAdmission || m_screenAdmission->outputId != admission->outputId)
        ++m_resourceAccessRevision;
    m_screenAdmission = std::move(admission);
    [[maybe_unused]] const auto previousStorage = m_screenStorageOwner;
    m_screenStorageOwner = std::move(storageOwner);
    if (m_screenTarget == target || HasOutputTexture())
        return;
    const auto previous = m_screenTarget ? m_screenTarget->GetAttachments() : nullptr;
    const auto next = target ? target->GetAttachments() : nullptr;
    const bool compatible = previous && next && SameGraphRenderTextureLayout(*previous, *next);
    if (!compatible) {
        InvalidateBeforeTargetReplacement();
        ReplaceSceneTarget(target);
        return;
    }
    m_backend->graphBindings->RebindRenderTextureGeneration(previous, next);
    m_viewport.RebindOutput(next);
    m_screenTarget = target;
    if (!m_viewportGeneration)
        m_sceneTarget = target;
    if (m_graphBuilt) {
        const auto color = m_backend->importedResolveTarget.IsValid() ? m_backend->importedResolveTarget
                                                                      : m_backend->importedColorTarget;
        m_renderView.color = m_backend->graphBindings->ResolveRhiTextureView(color);
        m_renderView.depth = m_backend->graphBindings->ResolveRhiTextureView(m_backend->importedDepthTarget);
    }
}

void SceneRenderGraph::ReplaceSceneTarget(SceneRenderTarget *sceneTarget)
{
    m_screenTarget = sceneTarget;
    sceneTarget = m_viewportGeneration                ? m_viewportWorkTarget.get()
                  : m_outputTarget && m_outputTexture ? m_outputTarget.get()
                                                      : sceneTarget;
    if (!sceneTarget)
        return;
    if (m_sceneTarget == sceneTarget && m_width == sceneTarget->GetWidth() && m_height == sceneTarget->GetHeight() &&
        m_renderView.colorFormat == sceneTarget->GetColorFormat() &&
        m_renderView.samples == sceneTarget->GetMsaaSamples() && HasOutputTexture())
        return;

    m_sceneTarget = sceneTarget;
    ++m_resourceAccessRevision;
    m_width = sceneTarget->GetWidth();
    m_height = sceneTarget->GetHeight();
    m_renderView.width = m_width;
    m_renderView.height = m_height;
    m_renderView.colorFormat = sceneTarget->GetColorFormat();
    m_renderView.depthFormat = sceneTarget->GetDepthFormat();
    m_renderView.samples = sceneTarget->GetMsaaSamples();
    ++m_renderView.revision;
    if (m_backend->graphBindings)
        m_backend->graphBindings->SetRenderView(m_renderView);
    m_graphBuilt = false;
    m_needsRebuild = true;
    m_needsCompile = true;
    m_backend->importedColorTarget = {};
    m_backend->importedResolveTarget = {};
    m_backend->importedDepthTarget = {};
    RetireWorkReadSnapshots();
    m_backend->temporalBindings.clear();
    m_backend->viewGraph.TemporalHistories().Entries().clear();
    InvalidateTemporalHistory();
}

void SceneRenderGraph::InvalidateTemporalHistory(bool preserveWorldProbes)
{
    // Several discontinuities before the next accepted view begin one new history.
    if (!m_historyResetPending) {
        ++m_historyEpoch;
        m_historyResetPending = true;
    }
    m_cameraHistoryValid = false;
    m_motionHistory.Clear();
    m_temporalSampleIndex = 0;
    UpdateTemporalProjection();
    for (auto &[key, history] : m_backend->viewGraph.TemporalHistories().Entries()) {
        if (preserveWorldProbes && key.find("/probes/") != std::string::npos)
            continue;
        history.Invalidate();
    }
}

uint64_t SceneRenderGraph::CurrentParticleDrawRegistryRevision() const noexcept
{
    return m_particleDrawRegistry ? m_particleDrawRegistry->Revision() : 0;
}

void SceneRenderGraph::ReleaseParticleView(
    const std::shared_ptr<particle::ParticleGpuOutputRenderer> &renderer) noexcept
{
    for (const auto &frame : m_backend->perViewFrames)
        if (frame.globals.buffer.IsValid())
            renderer->ReleaseView(frame.globals.buffer);
}

void SceneRenderGraph::ReleaseParticleViewBindings() noexcept
{
    for (auto &[id, binding] : m_particleViewBindings)
        ReleaseParticleView(binding.renderer);
    m_particleViewBindings.clear();
}

void SceneRenderGraph::InvalidateParticleViews()
{
    ReleaseParticleViewBindings();
    const auto retireCuller = [this](std::shared_ptr<particle::ParticleGpuCuller> culler) {
        if (!culler)
            return;
        if (m_backend->vkCore) {
            m_backend->vkCore->GetRetirementQueue().Retire([culler = std::move(culler)]() mutable { culler.reset(); });
            return;
        }
        culler.reset();
    };
    const auto retireSorter = [this](std::shared_ptr<particle::ParticleGpuSorter> sorter) {
        if (!sorter)
            return;
        if (m_backend->vkCore) {
            m_backend->vkCore->GetRetirementQueue().Retire([sorter = std::move(sorter)]() mutable { sorter.reset(); });
            return;
        }
        sorter.reset();
    };
    for (auto &[id, culler] : m_particleCullers) {
        (void)id;
        retireCuller(std::move(culler));
    }
    m_particleCullers.clear();
    for (auto &[id, sorter] : m_particleSorters) {
        (void)id;
        retireSorter(std::move(sorter));
    }
    m_particleSorters.clear();
    m_pendingParticleViewDiagnostics.clear();
    m_particleDrawRegistryRevision = 0;
    m_backend->loweredParticleDrawSnapshot.reset();
    m_needsRebuild = true;
    m_graphBuilt = false;
}

void SceneRenderGraph::RetireImportedTextureAssets()
{
    if (m_graphTexturePublications.empty())
        return;
    if (!m_backend->vkCore) {
        m_graphTexturePublications.clear();
        return;
    }
    auto retired = std::move(m_graphTexturePublications);
    m_backend->vkCore->GetRetirementQueue().Retire([retired = std::move(retired)]() mutable { retired.clear(); });
}

void SceneRenderGraph::RetireWorkInstances()
{
    RetireWorkReadSnapshots();
    const bool published = m_graphBuffersPublished;
    m_graphBuffersPublished = false;
    if (published)
        RetireComputeBufferBindings();
    else
        m_computeBufferReads.clear();
    auto retired = std::exchange(m_graphWork, {});
    if (published && m_backend->vkCore && (!retired.instances.empty() || !retired.buffers.empty()))
        m_backend->vkCore->GetRetirementQueue().Retire([retired = std::move(retired)]() mutable { retired = {}; });
}

std::shared_ptr<rhi::ComputeBuffer> SceneRenderGraph::ResolveGraphBufferOwner(const GraphBufferDesc &buffer) const
{
    if (buffer.computeBuffer)
        return buffer.computeBuffer;
    const auto found = m_graphWork.buffers.find(buffer.name);
    return found == m_graphWork.buffers.end() ? nullptr : found->second;
}

bool SceneRenderGraph::ProveGraphBufferContents()
{
    GraphBufferContents contents;
    if (RequiresGraphBufferProof(m_pythonGraphDesc)) {
        auto effective = m_pythonGraphDesc;
        effective.msaaSamples = 0;
        if (const auto overridden = ResolveCameraClearOverride()) {
            const auto pass = std::find_if(effective.passes.begin(), effective.passes.end(),
                                           [&](const auto &item) { return item.name == overridden->name; });
            pass->clearColor = overridden->clearColor;
            pass->clearDepth = overridden->clearDepth;
        }
        if (!ValidateOutputTextureAliases(effective) ||
            !ValidateRenderGraphDescription(effective, m_renderView, &contents))
            return false;
    }
    m_graphBufferContents = std::move(contents);
    m_graphBufferWrites = RequiresGraphBufferOwners(m_pythonGraphDesc) ? FindGraphBufferWrites(m_pythonGraphDesc)
                                                                       : std::unordered_set<std::string>{};
    m_bufferProofClearFlags = m_cameraClearFlags;
    return true;
}

GraphWorkViewBuffers SceneRenderGraph::CaptureGraphWorkViewBuffers(const GraphWorkReadLayout &layout) const
{
    GraphWorkViewBuffers buffers;
    if (layout.usesViewLights) {
        const auto slot = m_backend->vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
        const auto &lights = m_cameraCanonicalLights.Frame(slot);
        buffers.lights = lights.owner;
        buffers.lightBytes = lights.dataBytes;
    }
    if (layout.usesWorldSurfaces)
        buffers.surfaces = m_worldSurfaceBuffer;
    return buffers;
}

bool SceneRenderGraph::BindGraphWorkReads(RenderGraphWorkStorage &storage, const GraphWorkReadLayout &layout,
                                          const GraphWorkViewBuffers &buffers)
{
    if (storage.instances.empty())
        return true;
    auto publications = GraphWorkReadPublications(m_pythonGraphDesc, buffers, m_worldRayBuffers, m_worldRayMaterial);
    storage.usesTemporalTextures = !layout.histories.empty();
    for (const auto *input : layout.textures) {
        const auto &description = *input;
        const auto &name = description.name;
        if (description.IsTemporalHistory()) {
            const auto &histories = m_backend->viewGraph.TemporalHistories().Entries();
            PublishGraphWorkHistoryTexture(publications, description, histories.at(description.temporalKey));
        } else if (const auto transient = m_backend->graphWorkTransientTextures.find(name);
                   transient != m_backend->graphWorkTransientTextures.end()) {
            const auto texture = m_backend->graphBindings->AcquireSampledTransientTexture(transient->second);
            publications.textures.emplace(
                name, rhi::ComputeGraphReads::Texture{texture->view, texture->sampler, texture, texture->format,
                                                      texture->samples, texture->usage,
                                                      rhi::TextureViewDimension::Texture2D, texture->extent});
        } else if (const auto imported = m_importedTextureBindings.find(name);
                   imported != m_importedTextureBindings.end()) {
            const auto &texture = imported->second;
            const auto &device = m_backend->vkCore->GetDeviceContext().GetRhiDevice();
            PublishGraphWorkTexture(publications, name, device, texture.viewDescription, texture.view, texture.sampler,
                                    texture.owner);
        }
    }
    return BindRenderGraphWorkReads(m_pythonGraphDesc, storage, publications, m_liveGraphWork);
}

bool SceneRenderGraph::PrepareLiveGraphWorkReads()
{
    if (m_graphWork.instances.empty())
        return true;
    auto &cache = m_backend->workReadCache;
    if (!cache.layout)
        cache.layout = MakeGraphWorkReadLayout(m_pythonGraphDesc, m_graphWork, m_liveGraphWork,
                                               m_backend->viewGraph.TemporalHistories().Entries());
    const auto buffers = CaptureGraphWorkViewBuffers(*cache.layout);
    if (auto cached = cache.Select(buffers)) {
        m_graphWork.passInstances = std::move(cached);
        return true;
    }

    auto previous = cache.HasSnapshots() ? nullptr : m_graphWork.passInstances;
    if (!BindGraphWorkReads(m_graphWork, *cache.layout, buffers))
        return false;
    auto evicted = cache.Store(m_graphWork.passInstances);
    auto retired = evicted ? std::move(evicted) : std::move(previous);
    if (m_graphBuffersPublished && retired)
        m_backend->vkCore->GetRetirementQueue().Retire([retired = std::move(retired)]() mutable { retired.reset(); });
    return true;
}

void SceneRenderGraph::RetireWorkReadSnapshots(bool resetLayout)
{
    auto &cache = m_backend->workReadCache;
    if (resetLayout)
        cache.layout.reset();
    auto retired = cache.ClearSnapshots();
    if (m_graphBuffersPublished && m_backend->vkCore &&
        std::any_of(retired.begin(), retired.end(), [](const auto &snapshot) { return bool(snapshot); }))
        m_backend->vkCore->GetRetirementQueue().Retire([retired = std::move(retired)]() mutable { retired = {}; });
}

bool SceneRenderGraph::PrepareGraphBuffers()
{
    m_graphStorageDeferred = false;
    if (!RequiresGraphBufferOwners(m_pythonGraphDesc)) {
        RetireWorkInstances();
        m_computeBufferReads = CaptureComputeBufferReads();
        return true;
    }
    try {
        rhi::ComputeHost current(m_backend->vkCore->GetDeviceContext().GetRhiDevice(),
                                 m_backend->vkCore->PrepareComputeQueue());
        auto storage = PrepareRenderGraphWork(current, m_pythonGraphDesc, m_graphWork);
        if (!storage) {
            m_graphStorageDeferred = true;
            return false;
        }
        if (!m_needsRebuild && !m_graphWorkReadsPending) {
            const auto layout = MakeGraphWorkReadLayout(m_pythonGraphDesc, *storage, m_liveGraphWork,
                                                        m_backend->viewGraph.TemporalHistories().Entries());
            if (!BindGraphWorkReads(*storage, layout, CaptureGraphWorkViewBuffers(layout))) {
                m_graphStorageDeferred = true;
                return false;
            }
        }
        RetireWorkInstances();
        m_graphWork = std::move(*storage);
        m_computeBufferReads = CaptureComputeBufferReads();
        return true;
    } catch (const std::exception &error) {
        INXLOG_ERROR("SceneRenderGraph: cannot prepare graph work: ", error.what());
        return false;
    }
}

bool SceneRenderGraph::CanRetainEventBuffers(const GraphEventInterests &interests) const
{
    if (interests.empty() || m_graphBufferWrites.empty())
        return true;
    std::unordered_set<rhi::BufferHandle, rhi::HandleHash<rhi::BufferTag>> captured;
    for (size_t index : m_executedEventPasses) {
        for (const auto &event : m_pythonGraphDesc.passes[index].events) {
            if (!FindActiveGraphEventInterest(interests, event.label))
                continue;
            for (const auto &[name, resource] : event.buffers)
                captured.insert(m_graphWork.buffers.at(resource)->GetBuffer());
        }
    }
    if (captured.empty())
        return true;

    // Check replacement headroom once for every actual captured writer.
    // Read-only imports do not acquire another allocation on the next draw.
    std::vector<rhi::BufferHandle> retained;
    retained.reserve(captured.size());
    for (const auto &name : m_graphBufferWrites) {
        const auto owner = m_graphWork.buffers.find(name);
        if (owner == m_graphWork.buffers.end())
            continue;
        const auto handle = owner->second->GetBuffer();
        if (captured.erase(handle))
            retained.push_back(handle);
    }
    return retained.empty() || m_backend->vkCore->GetDeviceContext().GetRhiDevice().CanRetainGraphBuffers(retained);
}

bool SceneRenderGraph::AdmitGraphEvents(const GraphEventInterests &interests)
{
    if (!m_graphBuilt || !m_pendingFullscreenPipelines.empty() || m_particlePipelinesPending ||
        m_meshPipelinesPending || m_graphWorkReadsPending || m_builtinComputePipelinesPending)
        return false;
    m_graphStorageDeferred = !CanRetainEventBuffers(interests);
    if (m_graphStorageDeferred && !m_graphBuffersPublished) {
        // Unrecorded buffers do not need to wait for GPU retirement.
        m_backend->graphBindings->Reset();
        RetireWorkInstances();
        m_graphBuilt = false;
        m_needsRebuild = true;
    }
    return !m_graphStorageDeferred;
}

void SceneRenderGraph::PublishGraphBuffers()
{
    m_graphWork.Publish();
    m_graphBuffersPublished = true;
}

bool SceneRenderGraph::ValidateOutputTextureAliases(const RenderGraphDescription &description) const
{
    if (!m_outputGeneration)
        return true;
    if (const auto *alias = FindGraphOutputTextureAlias(description, *m_outputGeneration)) {
        INXLOG_ERROR("A camera target attachment cannot also be imported as a separate persistent graph resource: ",
                     alias->name);
        return false;
    }
    return true;
}

void SceneRenderGraph::ReleaseViewGpuResources() noexcept
{
    RetireWorkInstances();
    m_viewGpuResourcesReady = false;
    m_fullscreenRenderer.Destroy();
    m_sceneDepthResolver.Destroy();
    m_sceneHiZPyramid.Destroy();
    m_forwardPlusGeometryGrid.Shutdown();
    m_forwardPlusParticleGrid.Shutdown();
    if (m_backend->vkCore) {
        auto &rhiDevice = m_backend->vkCore->GetDeviceContext().GetRhiDevice();
        auto &descriptorManager = rhiDevice.GetDescriptorManager();
        for (auto &frame : m_backend->perViewFrames) {
            for (const auto &binding : frame.sunMaskGroups)
                rhiDevice.Release(binding.group);
            rhiDevice.Release(frame.globals.group);
            descriptorManager.Retire(frame.globals.descriptor);
            rhiDevice.Release(frame.globals.buffer);
            rhiDevice.Release(frame.geometryGroup);
            rhiDevice.Release(frame.particleGroup);
            rhiDevice.Release(frame.editorOverlayGroup);
            descriptorManager.Retire(frame.geometryDescriptor);
            descriptorManager.Retire(frame.particleDescriptor);
            descriptorManager.Retire(frame.editorOverlayDescriptor);
            rhiDevice.Release(frame.lighting);
            rhiDevice.Release(frame.cameraMatrix);
            rhiDevice.Release(frame.editorOverlayCameraMatrix);
            rhiDevice.Release(frame.fullscreenBindings.textures[0].texture);
            rhiDevice.Release(frame.fullscreenBindings.textures[6].sampler);
            frame = {};
        }
        rhiDevice.Release(m_defaultEnvironmentView);
    }
    m_perViewLayout = {};
    m_defaultEnvironmentView = {};
    m_environmentPanoramaImage.reset();
    m_environmentPanoramaView.reset();
    m_environmentPanoramaPending = false;
    m_cameraCanonicalLights.Shutdown();
}

void SceneRenderGraph::Destroy()
{
    m_graphResults.Cancel("render view was destroyed");
    m_rejectedWorldUIDepth.reset();
    ReleaseParticleViewBindings();
    if (m_particleViewDiagnosticState) {
        std::scoped_lock lock(m_particleViewDiagnosticState->mutex);
        for (const auto &request : m_pendingParticleViewDiagnostics) {
            auto &snapshot = m_particleViewDiagnosticState->snapshots[request.requestId];
            if (snapshot.status == particle::GpuParticleViewDiagnosticStatus::Pending) {
                snapshot.status = particle::GpuParticleViewDiagnosticStatus::Failed;
                snapshot.error = "Particle view render graph was destroyed before diagnostics were recorded";
            }
        }
    }
    m_pendingParticleViewDiagnostics.clear();
    m_particleCullers.clear();
    m_particleSorters.clear();
    RetireImportedTextureAssets();
    m_importedTextureBindings.clear();
    ReleaseViewGpuResources();
    m_backend->temporalBindings.clear();
    m_backend->viewGraph.TemporalHistories().Entries().clear();
    if (m_backend->vkCore)
        m_backend->vkCore->DestroyShadowCameraResources(m_shadowCameraResourceId);
    m_shadowCameraResourceId = 0;
    m_parameterBlocks.clear();
    m_submittedParameterBlocks.clear();
    ++m_parameterBlockGeneration;
    m_submittedParameterBlockGeneration = m_parameterBlockGeneration;

    if (m_backend->graphBindings) {
        m_backend->graphBindings->Destroy();
    }
    m_pendingFullscreenPipelines.clear();
    m_particlePipelinePasses.clear();
    m_particlePipelinesPending = false;
    m_fullscreenPassPipelines.clear();
    m_backend->importedColorTarget = {};
    m_backend->importedDepthTarget = {};
    m_outlineRenderer = nullptr;
    m_outlinePassesEnabled = false;
    m_outlinePipelineFailureReported = false;
    m_graphBuilt = false;
    m_backend->vkCore = nullptr;
    m_sceneTarget = nullptr;
    m_screenTarget = nullptr;
    m_viewportWorkTarget.reset();
    m_viewportGeneration.reset();
    m_viewport.Reset();
    m_outputTarget.reset();
    m_outputGeneration.reset();
    m_outputTexture.reset();
}

uint64_t SceneRenderGraph::RequestParticleViewDiagnostics(uint64_t graphInstanceId)
{
    if (!m_particleViewDiagnosticState)
        return 0;
    uint64_t requestId = m_nextParticleViewDiagnosticRequestId++;
    if (requestId == 0)
        requestId = m_nextParticleViewDiagnosticRequestId++;

    particle::GpuParticleViewDiagnosticSnapshot snapshot;
    snapshot.requestId = requestId;
    snapshot.graphInstanceId = graphInstanceId;
    if (!m_backend->vkCore || !m_particleDrawRegistry || graphInstanceId == 0) {
        snapshot.status = particle::GpuParticleViewDiagnosticStatus::Failed;
        snapshot.error = "Particle view diagnostics require an initialized render graph and a resident particle graph";
    } else {
        snapshot.status = particle::GpuParticleViewDiagnosticStatus::Pending;
        m_pendingParticleViewDiagnostics.push_back({requestId, graphInstanceId});
    }

    std::scoped_lock lock(m_particleViewDiagnosticState->mutex);
    if (m_particleViewDiagnosticState->snapshots.size() >= 128) {
        auto oldest = m_particleViewDiagnosticState->snapshots.end();
        for (auto it = m_particleViewDiagnosticState->snapshots.begin();
             it != m_particleViewDiagnosticState->snapshots.end(); ++it) {
            if (it->second.status == particle::GpuParticleViewDiagnosticStatus::Pending)
                continue;
            if (oldest == m_particleViewDiagnosticState->snapshots.end() || it->first < oldest->first)
                oldest = it;
        }
        if (oldest != m_particleViewDiagnosticState->snapshots.end())
            m_particleViewDiagnosticState->snapshots.erase(oldest);
    }
    m_particleViewDiagnosticState->snapshots[requestId] = std::move(snapshot);
    return requestId;
}

particle::GpuParticleViewDiagnosticSnapshot SceneRenderGraph::QueryParticleViewDiagnostics(uint64_t requestId) const
{
    if (!m_particleViewDiagnosticState)
        return {};
    std::scoped_lock lock(m_particleViewDiagnosticState->mutex);
    const auto found = m_particleViewDiagnosticState->snapshots.find(requestId);
    return found != m_particleViewDiagnosticState->snapshots.end() ? found->second
                                                                   : particle::GpuParticleViewDiagnosticSnapshot{};
}

void SceneRenderGraph::RecordParticleViewDiagnostics(rhi::CommandRecordingHandle command)
{
    const auto commandBuffer = static_cast<VkCommandBuffer>(command.native);
    if (m_pendingParticleViewDiagnostics.empty() || !m_backend->vkCore || !m_particleDrawRegistry ||
        commandBuffer == VK_NULL_HANDLE) {
        return;
    }

    auto requests = std::move(m_pendingParticleViewDiagnostics);
    m_pendingParticleViewDiagnostics.clear();
    auto &device = m_backend->vkCore->GetDeviceContext().GetRhiDevice();
    vk::VulkanTransferCommandContext transferContext;
    const auto transfer = device.MakeTransferCommandEncoder(transferContext, commandBuffer);
    const auto entries = m_particleDrawRegistry->SnapshotShared(std::numeric_limits<int32_t>::min(),
                                                                std::numeric_limits<int32_t>::max());

    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                         &barrier, 0, nullptr, 0, nullptr);

    for (const auto &request : requests) {
        struct OutputCapture
        {
            particle::GpuParticleViewOutputDiagnostic diagnostic;
            uint64_t dispatchOffset = 0;
            uint64_t drawOffset = 0;
            std::shared_ptr<particle::ParticleGpuCuller> culler;
        };

        std::vector<OutputCapture> captures;
        for (const auto &entry : *entries) {
            if (entry.graphInstanceId != request.graphInstanceId)
                continue;
            const auto culler = m_particleCullers.find(entry.id);
            if (culler == m_particleCullers.end() || !culler->second || !culler->second->IsValid())
                continue;
            OutputCapture capture;
            capture.diagnostic.outputId = entry.id;
            capture.diagnostic.emitterId = entry.emitterId;
            capture.diagnostic.emitterIndex = entry.emitterIndex;
            capture.diagnostic.outputStableId = entry.outputStableId;
            capture.diagnostic.capacity = entry.capacity;
            capture.diagnostic.residentViewBindingCount = static_cast<uint32_t>(entry.renderer->ViewBindingCount());
            capture.diagnostic.cullMode = entry.cullMode;
            capture.diagnostic.sortMode = entry.semantics.sortMode;
            const auto sorter = m_particleSorters.find(entry.id);
            capture.diagnostic.sorterAllocated =
                sorter != m_particleSorters.end() && sorter->second && sorter->second->IsValid();
            capture.culler = culler->second;
            captures.push_back(std::move(capture));
        }
        std::sort(captures.begin(), captures.end(), [](const auto &lhs, const auto &rhs) {
            if (lhs.diagnostic.emitterIndex != rhs.diagnostic.emitterIndex)
                return lhs.diagnostic.emitterIndex < rhs.diagnostic.emitterIndex;
            return lhs.diagnostic.outputStableId < rhs.diagnostic.outputStableId;
        });

        if (captures.empty()) {
            std::scoped_lock lock(m_particleViewDiagnosticState->mutex);
            auto &snapshot = m_particleViewDiagnosticState->snapshots[request.requestId];
            snapshot.status = particle::GpuParticleViewDiagnosticStatus::Failed;
            snapshot.error = "Particle view contains no resident outputs for the requested graph";
            continue;
        }

        constexpr uint64_t BytesPerOutput = sizeof(particle::GpuParticleCullDispatchState) + 16u;
        const uint64_t totalBytes = captures.size() * BytesPerOutput;
        const auto readbackHandle =
            device.CreateBuffer({totalBytes, rhi::BufferUsageFlags::TransferDestination, rhi::BufferMemory::Readback});
        if (!readbackHandle.IsValid()) {
            std::scoped_lock lock(m_particleViewDiagnosticState->mutex);
            auto &snapshot = m_particleViewDiagnosticState->snapshots[request.requestId];
            snapshot.status = particle::GpuParticleViewDiagnosticStatus::Failed;
            snapshot.error = "Failed to allocate particle view diagnostic readback buffer";
            continue;
        }
        auto readback = std::make_shared<rhi::BufferResource>(device, readbackHandle, totalBytes);
        uint64_t offset = 0;
        for (auto &capture : captures) {
            capture.dispatchOffset = offset;
            transfer.CopyBuffer(capture.culler->SortDispatchBuffer(), readbackHandle,
                                {0, offset, sizeof(particle::GpuParticleCullDispatchState)});
            offset += sizeof(particle::GpuParticleCullDispatchState);
            capture.drawOffset = offset;
            transfer.CopyBuffer(capture.culler->DrawIndirectBuffer(), readbackHandle, {0, offset, 16});
            offset += 16;
        }

        const auto state = m_particleViewDiagnosticState;
        auto *readbackDevice = static_cast<rhi::Device *>(&device);
        m_backend->vkCore->GetRetirementQueue().Retire([state, readback, captures = std::move(captures), request,
                                                        readbackDevice]() mutable {
            std::vector<uint8_t> bytes(static_cast<size_t>(readback->GetByteSize()));
            particle::GpuParticleViewDiagnosticSnapshot result;
            result.requestId = request.requestId;
            result.graphInstanceId = request.graphInstanceId;
            if (!readbackDevice->ReadBuffer(readback->GetBuffer(), 0, bytes.data(), bytes.size())) {
                result.status = particle::GpuParticleViewDiagnosticStatus::Failed;
                result.error = "Failed to read completed particle view diagnostic buffer";
            } else {
                result.status = particle::GpuParticleViewDiagnosticStatus::Completed;
                for (auto &capture : captures) {
                    particle::GpuParticleCullDispatchState dispatch{};
                    std::array<uint32_t, 4> draw{};
                    std::memcpy(&dispatch, bytes.data() + capture.dispatchOffset, sizeof(dispatch));
                    std::memcpy(draw.data(), bytes.data() + capture.drawOffset, sizeof(draw));
                    capture.diagnostic.sourceCount = dispatch.sourceCount;
                    capture.diagnostic.visibleCount = draw[1];
                    capture.diagnostic.sortGroupCountX = dispatch.groupCountX;
                    capture.diagnostic.boundsValid = (dispatch.flags & 1u) != 0u;
                    capture.diagnostic.coarseRejected = capture.diagnostic.boundsValid && (dispatch.flags & 2u) == 0u;
                    capture.diagnostic.cullMode = (dispatch.flags & 4u) != 0u
                                                      ? particle::GpuParticleCullMode::RibbonSegments
                                                      : particle::GpuParticleCullMode::Instances;
                    capture.diagnostic.drawVertexCount = draw[0];
                    capture.diagnostic.drawInstanceCount = draw[1];
                    result.outputs.push_back(std::move(capture.diagnostic));
                }
            }
            std::scoped_lock lock(state->mutex);
            const auto found = state->snapshots.find(request.requestId);
            if (found != state->snapshots.end() &&
                found->second.status == particle::GpuParticleViewDiagnosticStatus::Pending) {
                found->second = std::move(result);
            }
        });
    }
}

VkDescriptorSet SceneRenderGraph::BackendState::GetPerViewDescriptorSet() const
{
    if (!vkCore)
        return VK_NULL_HANDLE;
    uint32_t frameIdx = vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
    return perViewFrames[frameIdx].GeometrySet();
}

rhi::BindGroupHandle SceneRenderGraph::GetPerViewBindGroup() const
{
    if (!m_backend->vkCore)
        return {};
    const uint32_t frameIndex = m_backend->vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
    return m_backend->perViewFrames[frameIndex].geometryGroup;
}

ShaderViewBindings SceneRenderGraph::GetPerViewBindings() const
{
    const uint32_t frameIndex = m_backend->vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
    const auto &frame = m_backend->perViewFrames[frameIndex];
    return {m_perViewLayout, frame.geometryGroup, frame.globals.buffer};
}

rhi::BindGroupHandle SceneRenderGraph::GetEditorOverlayBindGroup() const
{
    if (!m_backend->vkCore)
        return {};
    const uint32_t frameIndex = m_backend->vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
    return m_backend->perViewFrames[frameIndex].editorOverlayGroup;
}

vk::ViewGlobalsBinding &SceneRenderGraph::BackendState::GetViewGlobalsBinding()
{
    return perViewFrames[vkCore->GetCurrentFrameSlot()].globals;
}

void SceneRenderGraph::SetCameraInvertCulling(bool invert)
{
    if (m_cameraInvertCulling == invert)
        return;
    m_cameraInvertCulling = invert;
    InvalidateTemporalHistory();
}

void SceneRenderGraph::SetCachedCameraView(const RenderViewData &camera)
{
    const auto &view = camera.view;
    const auto &proj = camera.projection;
    if (m_hasCachedCameraVP && IsRenderViewCut(m_cachedCameraView, camera)) {
        const bool sameSceneAndEpoch = m_cachedCameraView.worldId == camera.worldId &&
                                       m_cachedCameraView.simulationEpoch == camera.simulationEpoch &&
                                       m_cachedCameraView.temporalHistoryRevision == camera.temporalHistoryRevision;
        InvalidateTemporalHistory(sameSceneAndEpoch);
    }

    m_cachedCameraView = camera;
    m_cachedView = view;
    m_drawView = view;
    m_cachedUnjitteredProj = proj;
    m_hasCachedCameraVP = true;
    UpdateTemporalProjection();
}

void SceneRenderGraph::UpdateTemporalProjection()
{
    m_temporalJitterNdc = m_hasCachedCameraVP && m_pythonGraphValid && m_pythonGraphDesc.temporalJitter
                              ? ComputeTemporalJitterNdc(m_temporalSampleIndex, m_width, m_height)
                              : glm::vec2(0.0f);
    m_cachedProj = ProjectionForPass(m_cachedUnjitteredProj, m_temporalJitterNdc, false);
}

glm::vec2 SceneRenderGraph::ComputeTemporalJitterNdc(uint32_t sampleIndex, uint32_t width, uint32_t height)
{
    return RenderViewJitterNdc(sampleIndex, width, height);
}

glm::mat4 SceneRenderGraph::ApplyTemporalJitter(const glm::mat4 &projection, const glm::vec2 &jitterNdc)
{
    return JitterRenderViewProjection(projection, jitterNdc);
}

glm::mat4 SceneRenderGraph::ProjectionForPass(const glm::mat4 &projection, const glm::vec2 &jitterNdc,
                                              bool editorOverlay)
{
    return editorOverlay ? projection : ApplyTemporalJitter(projection, jitterNdc);
}

bool SceneRenderGraph::StageCameraMatrices(const glm::mat4 &view, const glm::mat4 &proj,
                                           const glm::mat4 *previousViewProj)
{
    m_cameraMatricesStaged = false;
    if (!m_backend->vkCore || !m_cachedCameraView.valid || !EnsureViewGpuResources())
        return false;
    const uint32_t frameIndex = m_backend->vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
    auto &frame = m_backend->perViewFrames[frameIndex];
    if (!frame.cameraMatrix.IsValid())
        return false;

    const auto previous =
        previousViewProj ? *previousViewProj : (m_cameraHistoryValid ? m_previousViewProj : proj * view);
    const auto camera =
        BuildViewCameraUniform(view, proj, previous, m_cachedCameraView.nearClip, m_cachedCameraView.farClip);
    auto &rhiDevice = m_backend->vkCore->GetDeviceContext().GetRhiDevice();
    const auto &frameGlobals = m_backend->vkCore->GetStagedGlobals();
    m_stagedShaderTime = frameGlobals.time.x;
    const auto globals = BuildRenderViewGlobals(
        frameGlobals, camera, m_renderView,
        {m_cameraHistoryValid ? m_previousShaderTime : m_stagedShaderTime, m_temporalJitterNdc,
         m_cameraHistoryValid ? m_temporalJitterNdc - m_previousJitterNdc : glm::vec2(0.0f),
         m_rayHistoryWorld.AcceptedGeometry(), static_cast<uint32_t>(m_executionCount), m_rayHistoryWorld.ViewFlags(),
         m_cameraDithering, m_cameraStopNaNs, OutputDisplayEncoded()});
    if (!rhiDevice.WriteBuffer(frame.globals.buffer, 0, &globals, sizeof(globals))) {
        INXLOG_ERROR("SceneRenderGraph: failed to upload camera-local globals UBO");
        return false;
    }
    if (!rhiDevice.WriteBuffer(frame.cameraMatrix, 0, &camera, sizeof(camera))) {
        INXLOG_ERROR("SceneRenderGraph: failed to upload camera-local matrix UBO");
        return false;
    }
    UniformBufferObject overlayCamera = camera;
    if (m_renderView.kind == rhi::RenderViewKind::Scene) {
        // Editor overlays run after the temporal resolve. Their own subpixel
        // jitter would otherwise reappear as icon/grid shimmer every frame.
        overlayCamera.proj = GetEditorOverlayProjection();
        overlayCamera.viewProj = overlayCamera.proj * view;
        overlayCamera.previousViewProj = overlayCamera.viewProj;
        overlayCamera.inverseViewProj = glm::inverse(overlayCamera.viewProj);
    }
    if (!rhiDevice.WriteBuffer(frame.editorOverlayCameraMatrix, 0, &overlayCamera, sizeof(overlayCamera))) {
        INXLOG_ERROR("SceneRenderGraph: failed to upload editor overlay camera UBO");
        return false;
    }
    m_cameraMatricesStaged = true;
    return true;
}

void SceneRenderGraph::StageCameraLighting(const std::shared_ptr<const RenderLightingSource> &source,
                                           const RenderViewData &view)
{
    const uint32_t shadowResolution = m_renderView.kind == rhi::RenderViewKind::Preview ? 0 : GetShadowMapResolution();
    m_viewLighting.Prepare(source, view, shadowResolution, {m_cachedRenderers.DrawCalls()},
                           m_cachedSubmissionSignature);
}

bool SceneRenderGraph::UploadCameraLighting()
{
    const uint32_t frameIndex = m_backend->vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
    auto &frame = m_backend->perViewFrames[frameIndex];
    const auto *source = m_viewLighting.Source();
    const auto &directional = m_viewLighting.Lights().GetCanonicalLightSnapshot().directionalLights;
    const auto shadowOverride =
        m_pythonGraphValid ? m_backend->viewGraph.UpdateScreenDirectionalShadow(directional) : 0;
    m_backend->screenDirectionalShadowOverride = shadowOverride;
    const auto *panorama = source && source->environmentPanorama ? &*source->environmentPanorama : nullptr;
    if (panorama ? m_environmentPanoramaImage != panorama->image : m_environmentPanoramaImage.has_value()) {
        m_environmentPanoramaImage = panorama ? std::optional{panorama->image} : std::nullopt;
        m_environmentPanoramaView.reset();
        m_environmentPanoramaPending = panorama != nullptr;
    }
    if (m_environmentPanoramaPending) {
        auto resolved = m_backend->vkCore->ResolveTextureForGraph(panorama->image.textureGuid, false);
        m_environmentPanoramaPending = resolved.status == TextureResolveStatus::Pending;
        if (resolved.status == TextureResolveStatus::Ready &&
            resolved.contentGeneration == panorama->image.contentGeneration) {
            m_environmentPanoramaView = std::move(resolved.binding.gpuView);
            // The authored environment can become resident after the first draw.
            InvalidateTemporalHistory();
        }
    }
    if (frame.lightingRevision == m_viewLighting.Revision() && frame.environmentPanorama == m_environmentPanoramaView &&
        frame.screenDirectionalShadowOverride == shadowOverride)
        return true;
    auto &rhiDevice = m_backend->vkCore->GetDeviceContext().GetRhiDevice();
    ShaderLightingUBO lighting = m_viewLighting.Lights().GetShaderLightingUBO();
    lighting.shadowViewHeader.w = shadowOverride;
    frame.environmentPanorama = m_environmentPanoramaView;
    frame.fullscreenBindings.textures[kEnvironmentPanoramaViewBinding] = {
        kEnvironmentPanoramaViewBinding, rhi::BindingType::SampledTexture,
        frame.environmentPanorama ? frame.environmentPanorama->GetView() : m_defaultEnvironmentView};
    if (frame.environmentPanorama)
        lighting.environmentPanorama = panorama->radianceAndRotation;
    if (!frame.lighting.IsValid() || !rhiDevice.WriteBuffer(frame.lighting, 0, &lighting, sizeof(lighting))) {
        INXLOG_ERROR("SceneRenderGraph: failed to upload camera-local LightingUBO");
        return false;
    }
    const auto previous = m_cameraCanonicalLights.Frame(frameIndex).buffer;
    if (!m_cameraCanonicalLights.Update(frameIndex, m_viewLighting.Lights().GetCanonicalLightSnapshot())) {
        INXLOG_ERROR("SceneRenderGraph: failed to upload camera-local canonical lights");
        return false;
    }
    const auto &canonical = m_cameraCanonicalLights.Frame(frameIndex);
    frame.fullscreenBindings.buffers[1] = {1, rhi::BindingType::StorageBuffer, canonical.buffer, 0,
                                           canonical.dataBytes};
    if (m_cameraCanonicalLights.Frame(frameIndex).buffer != previous) {
        // Both Forward+ and authored light-list passes can import this slot.
        m_needsRebuild = true;
        m_graphBuilt = false;
    }
    frame.lightingRevision = m_viewLighting.Revision();
    frame.screenDirectionalShadowOverride = shadowOverride;
    return true;
}

// ============================================================================
// Resource management
// ============================================================================

// ============================================================================
// RenderGraph topology defined from Python
// ============================================================================

void SceneRenderGraph::SetOutlineRenderer(OutlineRenderer *renderer)
{
    const bool enabled = m_renderView.kind == rhi::RenderViewKind::Scene && renderer && renderer->IsReady() &&
                         renderer->HasActiveOutline();
    if (m_outlineRenderer != renderer)
        m_outlinePipelineFailureReported = false;
    m_outlineRenderer = renderer;
    if (m_outlinePassesEnabled == enabled)
        return;

    m_outlinePassesEnabled = enabled;
    m_outlinePipelineFailureReported = false;
    m_needsRebuild = true;
}

MaterialPassPipelineDescriptor SceneRenderGraph::GetEditorOverlayMaterialPass() const
{
    MaterialPassPipelineDescriptor descriptor;
    descriptor.colorFormats = {m_renderView.colorFormat};
    descriptor.depthFormat = m_renderView.depthFormat;
    descriptor.samples = m_renderView.samples;
    descriptor.depthReadOnly = descriptor.depthFormat != rhi::PixelFormat::Undefined;
    descriptor.invertCulling = m_cameraInvertCulling;
    return descriptor;
}

void SceneRenderGraph::SetSurfaceRecords(std::shared_ptr<const RenderSurfaceRecords> records)
{
    if (m_worldSurfaceRecords == records)
        return;
    const bool hasSurfaceInput =
        std::any_of(m_pythonGraphDesc.buffers.begin(), m_pythonGraphDesc.buffers.end(),
                    [](const auto &buffer) { return buffer.frameBuffer == GraphFrameBuffer::WorldSurfaces; });
    bool rebound = false;
    if (hasSurfaceInput && m_graphBuilt && !m_needsRebuild && m_backend->worldSurfaceHandle.IsValid() && records) {
        auto next = records->Acquire(m_backend->vkCore->GetDeviceContext().GetRhiDevice());
        rebound = m_backend->graphBindings->RebindImportedBuffers(
            {{m_backend->worldSurfaceHandle, next->GetBuffer(), rhi::QueueRole::Count, false}});
        if (rebound)
            m_worldSurfaceBuffer = std::move(next);
    }
    m_worldSurfaceRecords = std::move(records);
    m_needsRebuild |= hasSurfaceInput && !rebound;
}

void SceneRenderGraph::RetainPreparedRayGeometry(const SceneRenderGraph &previous)
{
    if (raytracing::IsRayGeometryReady(previous.m_worldRayPublication))
        m_worldRayPublication = previous.m_worldRayPublication;
}

bool SceneRenderGraph::PrepareFullscreenShaders(const RenderGraphDescription &description)
{
    auto &registry = AssetRegistry::Instance();
    bool ready = true;
    const auto prepare = [&](const std::string &name) {
        const auto guid = ResolveFullscreenShaderGuid(name);
        if (guid.empty() || registry.IsLoaded(guid)) {
            m_fullscreenShaderLoads.erase(guid);
            return;
        }
        auto &ticket = m_fullscreenShaderLoads[guid];
        if (!ticket)
            ticket = registry.BeginLoadAsset(guid, ResourceType::Shader);
        try {
            if (registry.TryCommitAssetLoad(ticket))
                m_fullscreenShaderLoads.erase(guid);
            else
                ready = false;
        } catch (const AssetLoadSuperseded &) {
            m_fullscreenShaderLoads.erase(guid);
            ready = false;
        } catch (const std::exception &error) {
            m_fullscreenShaderLoads.erase(guid);
            throw ShaderProgramSelectionError(error.what());
        }
    };
    for (const auto &pass : description.passes) {
        for (const auto &command : pass.commands)
            if (command.type == GraphCommandType::FullscreenQuad)
                prepare(command.shaderName);
        if (const auto *specialization = m_backend->FullscreenSpecialization(description, pass))
            prepare(specialization);
    }
    return ready;
}

void SceneRenderGraph::SetWorldRayGeometry(const std::shared_ptr<const RenderWorldFrame> &world)
{
    if (!world)
        throw std::logic_error("World ray geometry requires an acquired RenderWorld");
    auto binding = m_backend->vkCore->GetWorldRayGeometry().Acquire(world, m_worldRayPublication);
    // Keep the already selected Game World admission pending until its own
    // geometry settles. Accepting a placeholder would consume the source.
    m_worldRayPending = binding.pending;
    bool materialTableRebind = false;
    auto nextRayMaterial = m_worldRayMaterial;
    bool nextRayMaterialChanged = false;
    const bool geometryUnavailable =
        !binding.pending && m_worldRayPublication && !raytracing::IsRayGeometryReady(m_worldRayPublication);
    if (m_worldRayLitProgram &&
        !(geometryUnavailable && m_worldRayMaterial && m_worldRayMaterialError.empty() && m_worldRayMaterialRequest)) {
        const auto *assets = AssetRegistry::Instance().GetAssetDatabase();
        auto materials = m_backend->vkCore->GetWorldRayMaterials().Acquire(
            world, m_worldRayLitProgram, assets ? assets->GetQueryGeneration() : 0, m_worldRayMaterialRequest);
        m_worldRayPending |= materials.pending;
        m_worldRayMaterialError = std::move(materials.error);
        if (m_worldRayMaterial != materials.value) {
            if (materials.pending) {
                m_graphBuilt = false;
                RetireImportedTextureAssets();
                m_needsRebuild = true;
                if (m_worldRayMaterial && m_backend->vkCore) {
                    auto retiredRayMaterial = std::move(m_worldRayMaterial);
                    m_backend->vkCore->GetRetirementQueue().Retire(
                        [retiredRayMaterial = std::move(retiredRayMaterial)]() mutable { retiredRayMaterial.reset(); });
                } else {
                    m_worldRayMaterial.reset();
                }
            } else {
                nextRayMaterial = std::move(materials.value);
                nextRayMaterialChanged = true;
            }
        }
    }
    if (binding.pending || m_worldRayPending)
        return;
    if (nextRayMaterialChanged) {
        if (!m_worldRayMaterial || !nextRayMaterial || m_worldRayMaterial->pages != nextRayMaterial->pages) {
            m_needsRebuild = true;
        } else {
            materialTableRebind = true;
        }
        if (m_worldRayMaterial && m_backend->vkCore) {
            auto retiredRayMaterial = std::move(m_worldRayMaterial);
            m_backend->vkCore->GetRetirementQueue().Retire(
                [retiredRayMaterial = std::move(retiredRayMaterial)]() mutable { retiredRayMaterial.reset(); });
        }
        m_worldRayMaterial = std::move(nextRayMaterial);
    }
    if (m_worldRayMaterial) {
        const auto change = m_rayHistoryWorld.Update(*world, binding, m_worldRayMaterial);
        raytracing::InvalidateRayHistories(m_backend->viewGraph.TemporalHistories().Entries(), change);
    }
    auto next = std::array{std::move(binding.buffer), std::move(binding.meshes)};
    if (next == m_worldRayBuffers && !materialTableRebind)
        return;
    bool rebound = false;
    if (m_graphBuilt && !m_needsRebuild && (!materialTableRebind || m_backend->worldRayHandles[2].IsValid())) {
        std::vector<vk::VulkanGraphBindings::ImportedBufferBinding> replacements;
        for (size_t i = 0; i < next.size(); ++i)
            if (next[i] != m_worldRayBuffers[i] && m_backend->worldRayHandles[i].IsValid())
                replacements.push_back(
                    {m_backend->worldRayHandles[i], next[i]->GetBuffer(), rhi::QueueRole::Count, false});
        if (materialTableRebind) {
            replacements.push_back({m_backend->worldRayHandles[2], m_worldRayMaterial->materials->GetBuffer(),
                                    rhi::QueueRole::Count, false});
        }
        rebound = replacements.empty() || m_backend->graphBindings->RebindImportedBuffers(replacements);
    }
    if (m_backend->vkCore) {
        for (size_t i = 0; i < next.size(); ++i) {
            if (m_worldRayBuffers[i] && m_worldRayBuffers[i] != next[i]) {
                auto retired = std::move(m_worldRayBuffers[i]);
                m_backend->vkCore->GetRetirementQueue().Retire(
                    [retired = std::move(retired)]() mutable { retired.reset(); });
            }
        }
    }
    m_worldRayBuffers = std::move(next);
    if (rebound && m_graphWork.passInstances) {
        RetireWorkReadSnapshots(false);
        rebound = PrepareLiveGraphWorkReads();
    }
    if (!rebound) {
        m_graphBuilt = false;
        m_needsRebuild = true;
    }
}

void SceneRenderGraph::SetRayLitProgram(std::shared_ptr<const ShaderTargetCode> program)
{
    if (m_worldRayLitProgram == program)
        return;
    m_worldRayLitProgram = std::move(program);
    m_worldRayMaterialRequest.reset();
    m_worldRayMaterial.reset();
    m_needsRebuild = true;
}

uint32_t SceneRenderGraph::GetShadowMapResolution() const
{
    if (!m_pythonGraphValid || !m_viewShadowAtlas)
        return 0;
    const auto [width, height] = m_viewShadowAtlas->ResolveExtent(m_width, m_height);
    return width == height ? width : 0u;
}

// ============================================================================
// Execution (Pure RenderGraph)
// ============================================================================

bool SceneRenderGraph::PrepareUIPipelines(bool authoring)
{
    if (!m_graphBuilt || !m_screenUIRenderer)
        return true;
    bool ready = true;
    if (!m_worldUIPipelinePasses.empty()) {
        for (const auto id : m_backend->viewGraph.CompiledPassOrder()) {
            const auto found = m_worldUIPipelinePasses.find(id);
            if (found == m_worldUIPipelinePasses.end())
                continue;
            const auto &pass = found->second;
            ready &= m_screenUIRenderer->PrepareWorldPipelines(pass.target, m_drawView,
                                                               pass.layerMask & m_cachedCameraView.cullingMask,
                                                               pass.firstOrdinal, pass.endOrdinal, m_worldUISnapshot);
        }
    }
    const bool willDraw = m_screenUIOutput && m_renderView.kind == rhi::RenderViewKind::Game;
    const bool warm = m_screenUIRenderer->HasAuthoringScreenMaterials();
    if (!willDraw && !warm)
        return ready;
    for (const auto &pass : m_pythonGraphDesc.passes) {
        const auto *command = pass.PrimaryCommand();
        if (!command || command->type != GraphCommandType::DrawScreenUI)
            continue;
        const auto descriptor = m_pythonMaterialPasses.find(pass.name);
        if (descriptor == m_pythonMaterialPasses.end())
            continue;
        const auto contract = m_backend->viewGraph.PassRenderingContract(pass.name);
        const bool live = willDraw && contract.found && !contract.culled;
        const auto list = command->screenUIList == 0 ? ScreenUIList::Camera : ScreenUIList::Overlay;
        ready &= m_screenUIRenderer->PrepareScreenPipelines(list, descriptor->second.RenderingSignature(),
                                                            m_screenUISnapshot, warm, live);
    }
    return ready;
}

void SceneRenderGraph::PrepareAuthoringParticlePipelines(particle::ParticleGpuSystemManager &manager,
                                                         const std::vector<particle::GpuParticleOutputProgram> &outputs,
                                                         uint64_t revision)
{
    if (!m_graphBuilt || (m_preparedAuthoringParticleRevision == revision &&
                          m_preparedAuthoringGraphRevision == m_resourceAccessRevision))
        return;

    bool ready = true;
    try {
        for (const auto &pass : m_pythonGraphDesc.passes) {
            const auto *command = pass.PrimaryCommand();
            if (!command)
                continue;
            const bool color = command->shaderTarget == ShaderCompileTarget::Forward ||
                               IsForwardPlusMaterialPass(command->shaderTarget);
            const bool surface = command->type == GraphCommandType::DrawRenderers && !command->rendererSelection &&
                                 (color || command->shaderTarget == ShaderCompileTarget::Motion);
            const bool shadow = command->type == GraphCommandType::DrawShadowCasters &&
                                command->shaderTarget == ShaderCompileTarget::Shadow;
            if (!surface && !shadow)
                continue;
            const auto programPass = m_pythonMaterialPasses.find(pass.name);
            const auto contract = m_backend->viewGraph.PassRenderingContract(pass.name);
            if (programPass == m_pythonMaterialPasses.end() || !contract.found || contract.culled)
                continue;
            const bool singleSample = contract.attachments.samples == rhi::SampleCount::One;
            const bool hasSoftDepth = contract.depthReadOnly && (singleSample || m_sceneDepthResolveSupported);
            for (const auto &output : outputs) {
                const auto &semantics = output.semantics;
                const auto state = particle::ResolveParticleMaterialState(
                    output.material.get(), output.fallbackMaterial, semantics.softParticles);
                if (state.renderQueue < command->queueMin || state.renderQueue > command->queueMax ||
                    (shadow && !semantics.castShadows) || (color && semantics.softParticles && !hasSoftDepth))
                    continue;
                ready &= manager.PrepareOutputPipeline(output, programPass->second, m_perViewLayout, singleSample);
            }
        }
    } catch (const std::exception &error) {
        INXLOG_ERROR("Authored particle pipeline preparation failed: ", error.what());
        ready = true;
    }
    if (ready) {
        m_preparedAuthoringParticleRevision = revision;
        m_preparedAuthoringGraphRevision = m_resourceAccessRevision;
    }
}

bool SceneRenderGraph::PrepareParticlePipelines()
{
    if (m_particlePipelinePasses.empty())
        return true;

    bool ready = true;
    for (const auto passId : m_backend->viewGraph.CompiledPassOrder()) {
        const auto entry = m_particlePipelinePasses.find(passId);
        if (entry == m_particlePipelinePasses.end())
            continue;
        const auto &pass = entry->second;
        for (const auto &[layer, renderer] : pass.outputs) {
            if (pass.shadow || (layer & m_cachedCameraView.cullingMask) != 0)
                ready &= renderer->PrepareDrawPipeline(pass.descriptor, m_perViewLayout, pass.sceneDepthIsDepth);
        }
    }
    return ready;
}

// A UI pass can become drawable again without a new Python graph. Remember
// exactly which layer and, for a material error, which visible draw blocked it.
void SceneRenderGraph::RejectWorldUIDepth(const GraphPassDesc &pass, const DrawCall *draw)
{
    auto &rejection = m_rejectedWorldUIDepth.emplace();
    rejection.layerMask = pass.PrimaryCommand()->worldUILayerMask;
    rejection.preservesDepth = m_cameraClearFlags == CameraClearFlags::DontClear;
    if (draw) {
        auto &core = *m_backend->vkCore;
        const auto &material = core.GetDrawMaterial(*draw);
        rejection.drawIndex = static_cast<size_t>(draw - GetCachedDrawCalls().data());
        rejection.material = material;
        rejection.materialRevision = material->GetResourceVersion();
        rejection.pipelineGeneration = core.GetMaterialPipelineManager().GetPipelinePublicationGeneration();
    }
    m_graphBuilt = false;
    m_needsRebuild = true;
}

bool SceneRenderGraph::WorldUIDepthStillRejected() const
{
    const auto &rejection = *m_rejectedWorldUIDepth;
    if (rejection.preservesDepth != (m_cameraClearFlags == CameraClearFlags::DontClear) || !m_screenUIRenderer ||
        !m_screenUIRenderer->HasSelectiveWorldOcclusion(rejection.layerMask & m_cachedCameraView.cullingMask,
                                                        m_worldUISnapshot))
        return false;
    if (!rejection.drawIndex)
        return true;
    const auto &draws = GetCachedDrawCalls();
    const size_t index = *rejection.drawIndex;
    if (index >= draws.size() || !draws[index].frustumVisible)
        return false;
    auto &core = *m_backend->vkCore;
    const auto &material = core.GetDrawMaterial(draws[index]);
    return material && rejection.material.lock() == material &&
           material->GetResourceVersion() == rejection.materialRevision &&
           core.GetMaterialPipelineManager().GetPipelinePublicationGeneration() == rejection.pipelineGeneration;
}

void SceneRenderGraph::EnsureGraphBuilt()
{
    m_meshPipelinesPending = false;
    m_builtinComputePipelinesPending = false;
    if (m_rejectedWorldUIDepth && !WorldUIDepthStillRejected())
        m_rejectedWorldUIDepth.reset();
    if ((m_hasPythonGraph && !m_pythonGraphValid) || HasRejectedOutput()) {
        m_graphBuilt = false;
        return;
    }
    if (!m_sceneTarget || !m_sceneTarget->IsReady() || !m_backend->graphBindings) {
        return;
    }
    if (m_hasPythonGraph) {
        // The target is resized by the view owner before this graph can use
        // its new sample count. Wait for the actual attachment contract.
        const int samples = static_cast<int>(m_sceneTarget->GetMsaaSamples());
        const int requested = m_effectiveMsaaSamples > 0 ? m_effectiveMsaaSamples : m_pythonGraphDesc.msaaSamples;
        if (m_pythonGraphDesc.msaaSamples > 0 && samples != requested) {
            m_needsRebuild = true;
            m_graphBuilt = false;
            return;
        }
        try {
            PrepareFullscreenPasses();
        } catch (const std::exception &error) {
            INXLOG_ERROR("Scene fullscreen pipeline preparation rejected: ", error.what());
            m_pendingFullscreenPipelines.clear();
            m_fullscreenPassPipelines.clear();
            m_rejectedGraphSourceRevision = m_pythonGraphSourceRevision;
            m_graphBuilt = false;
            return;
        }
    }
    // Only views entering actual preparation allocate GPU resources. Keep the
    // staged lighting current even when a later rebuild waits on an asset.
    if (!EnsureViewGpuResources() || !UploadCameraLighting()) {
        m_graphBuilt = false;
        m_needsRebuild = true;
        return;
    }

    const auto *lightingSource = m_viewLighting.Source();
    const auto &directional = m_viewLighting.Lights().GetCanonicalLightSnapshot().directionalLights;
    const bool neutralPrimarySunShadow =
        lightingSource && m_appliedPlan && m_appliedPlan->world->Lighting().get() == lightingSource &&
        m_backend->screenDirectionalShadowOverride == 0 &&
        (directional.empty() || directional.front().metadata.z == static_cast<uint32_t>(LightShadows::None));
    if (m_backend->neutralPrimarySunShadow != neutralPrimarySunShadow) {
        m_backend->neutralPrimarySunShadow = neutralPrimarySunShadow;
        m_needsRebuild = true;
        m_graphBuilt = false;
    }

    const auto &shadowFrame = m_viewLighting.Lights().GetShadowFrame();
    if (!shadowFrame.views.empty()) {
        // Readiness belongs to the demanded subset, matching selective
        // KeepGeometryResident ownership. Mesh identity alone cannot prove it:
        // moving lights/objects and changing cast flags can admit new casters.
        // A full-world visible submission already prepared and owns every
        // possible shadow input. Its current ready revision proves residency
        // even when poses or light frusta changed; no broader pinning is needed.
        const bool fullWorldOwned = m_appliedPlan && m_appliedPlan->world && m_appliedPlan->draws.empty() &&
                                    m_appliedPlan->commands.empty() && m_renderView.kind != rhi::RenderViewKind::Scene;
        const bool preparedByVisible =
            m_shadowSourcePreparedByVisible && HasReadyObjectBindings(m_backend->vkCore->GetObjectBufferRevision());
        const bool resident =
            preparedByVisible ||
            (m_cachedShadowMeshIdentity != 0 && m_cachedShadowSourceRevision != 0 &&
             m_preparedShadowMeshIdentity == m_cachedShadowMeshIdentity &&
             m_preparedShadowSourceRevision == m_cachedShadowSourceRevision &&
             m_preparedShadowBufferRevision == m_backend->vkCore->GetObjectBufferRevision() &&
             ((fullWorldOwned && m_preparedShadowAllViews) ||
              (m_preparedShadowViews.size() == shadowFrame.views.size() &&
               std::equal(m_preparedShadowViews.begin(), m_preparedShadowViews.end(), shadowFrame.views.begin(),
                          [](const auto &prepared, const auto &view) {
                              return prepared.cullingMask == view.cullingMask &&
                                     prepared.directional ==
                                         (view.type == lighting::ShadowViewType::DirectionalCascade) &&
                                     std::memcmp(&prepared.viewProjection, &view.viewProjection, sizeof(glm::mat4)) ==
                                         0;
                          }))));
        if (!resident) {
            bool ready = true;
            if (fullWorldOwned) {
                ready = m_backend->vkCore->PrepareObjectBuffersBatch(GetCachedShadowDrawCalls());
            } else {
                const SceneShadowMeshDemand demand(shadowFrame);
                std::vector<const DrawCall *> demandedDraws;
                const auto &shadowDraws = GetCachedShadowDrawCalls();
                demandedDraws.reserve(shadowDraws.size());
                bool hasLastObjectId = false;
                uint64_t lastObjectId = 0;
                for (const auto &draw : shadowDraws) {
                    if ((hasLastObjectId && draw.objectId == lastObjectId) || !draw.meshVertices || !draw.meshIndices ||
                        !demand.Includes(draw))
                        continue;
                    hasLastObjectId = true;
                    lastObjectId = draw.objectId;
                    demandedDraws.push_back(&draw);
                }
                ready = m_backend->vkCore->PrepareObjectBuffersPointersBatch(demandedDraws);
            }
            m_preparedShadowMeshIdentity = ready ? m_cachedShadowMeshIdentity : 0;
            m_preparedShadowSourceRevision = ready ? m_cachedShadowSourceRevision : 0;
            m_preparedShadowBufferRevision = m_backend->vkCore->GetObjectBufferRevision();
            m_preparedShadowAllViews =
                ready && fullWorldOwned && m_preparedShadowMeshIdentity != 0 && m_preparedShadowSourceRevision != 0;
            m_preparedShadowViews.clear();
            if (ready && !fullWorldOwned && m_preparedShadowMeshIdentity != 0 && m_preparedShadowSourceRevision != 0)
                for (const auto &view : shadowFrame.views)
                    m_preparedShadowViews.push_back({view.viewProjection, view.cullingMask,
                                                     view.type == lighting::ShadowViewType::DirectionalCascade});
        }
    }

    // Culling is submitted after the Python graph. Discover runtime material
    // inputs here, before graph compilation and cross-camera scheduling.
    const bool hasSkyboxDraws = !m_hasCachedDrawCalls || m_cachedRenderers.ContainsDomain(RenderDomain::Skybox);
    if (m_backend->hasSkyboxDraws != hasSkyboxDraws) {
        m_backend->hasSkyboxDraws = hasSkyboxDraws;
        m_needsRebuild = true;
        m_graphBuilt = false;
    }
    const bool usesForwardPlus = UsesForwardPlus();
    try {
        const bool visibilityReady = PrepareMeshVisibility();
        const bool lightGridReady = !usesForwardPlus || PrepareForwardPlusProgram();
        m_builtinComputePipelinesPending = !visibilityReady || !lightGridReady;
    } catch (const std::exception &error) {
        INXLOG_ERROR("Scene compute pipeline preparation rejected: ", error.what());
        m_rejectedGraphSourceRevision = m_pythonGraphSourceRevision;
        m_graphBuilt = false;
        return;
    }
    // Resource discovery needs this view's current indirect batch heads.
    RefreshMaterialTextureReads();
    RefreshDeferredFallbackPasses();
    if (m_builtinComputePipelinesPending) {
        // Kick off material and shadow graphics pipeline compilation concurrently on worker threads
        // while built-in visibility/light-grid compute shaders compile on cold start.
        if (!m_graphBuilt && m_backend->vkCore && m_hasCachedDrawCalls) {
            auto &core = *m_backend->vkCore;
            const auto &draws = GetCachedDrawCalls();
            for (const auto &pass : m_pythonGraphDesc.passes) {
                const auto *command = pass.PrimaryCommand();
                if (!command)
                    continue;
                const auto descriptor = m_pythonMaterialPasses.find(pass.name);
                if (descriptor == m_pythonMaterialPasses.end())
                    continue;
                if (command->type == GraphCommandType::DrawShadowCasters) {
                    if (!shadowFrame.views.empty()) {
                        const auto &shadowDraws = HasCachedShadowDrawCalls() ? GetCachedShadowDrawCalls() : draws;
                        (void)core.PrepareShadowCasterPipelines(shadowDraws, command->queueMin, command->queueMax,
                                                                rhi::ToVkFormat(descriptor->second.depthFormat));
                    }
                    continue;
                }
                if (command->type != GraphCommandType::DrawRenderers && command->type != GraphCommandType::DrawSkybox)
                    continue;
                const bool sky = command->type == GraphCommandType::DrawSkybox;
                const auto drawSet = sky ? RenderDrawSet::Skybox : RenderDrawSet::Scene;
                const bool usesVisible = UsesUnorderedSceneMeshBatches(*command);
                auto overrideMaterial = command->rendererSelection ? command->rendererSelection->Material()
                                                                   : command->overrideMaterialValue;
                const bool stableWorldDraws = m_cachedCameraView.cullingMask != 0 && m_appliedPlan &&
                                              m_appliedPlan->world && m_appliedPlan->draws.empty() &&
                                              m_appliedPlan->commands.empty();
                const auto &warmDraws = stableWorldDraws && !sky ? m_appliedPlan->world->DrawCalls().drawCalls : draws;
                std::unordered_set<const InxMaterial *> warmed;
                for (const auto &draw : warmDraws) {
                    if ((!stableWorldDraws && !draw.frustumVisible) ||
                        DrawSetForDomain(draw.identity.domain) != drawSet)
                        continue;
                    const auto &source = core.GetDrawMaterial(draw);
                    if (!source)
                        continue;
                    if (!sky &&
                        !SceneDrawMatchesSource(source->GetRenderQueue(), source->GetPassTag(), command->queueMin,
                                                command->queueMax, command->passTag, overrideMaterial != nullptr))
                        continue;
                    const auto binding =
                        ResolveSceneDrawMaterial(draw, source, command->rendererSelection.get(), overrideMaterial);
                    if (binding.material && warmed.insert(binding.material->get()).second) {
                        (void)core.PrepareMeshPassPipeline(*binding.material, descriptor->second, false,
                                                           command->materialFilter);
                        if (usesVisible && !overrideMaterial && !command->rendererSelection)
                            (void)core.PrepareMeshPassPipeline(*binding.material, descriptor->second, true,
                                                               command->materialFilter);
                        if (!sky && command->materialFilter == GraphMaterialFilter::DeferredUnsupported &&
                            (*binding.material)->GetRenderState().depthWriteEnable) {
                            auto readOnlyDesc = descriptor->second;
                            readOnlyDesc.depthReadOnly = true;
                            MaterialPassPipelineDescriptor depthDesc;
                            depthDesc.target = ShaderCompileTarget::Depth;
                            depthDesc.depthFormat = descriptor->second.depthFormat;
                            depthDesc.samples = descriptor->second.samples;
                            depthDesc.invertCulling = descriptor->second.invertCulling;
                            (void)core.PrepareMeshPassPipeline(*binding.material, readOnlyDesc, false,
                                                               command->materialFilter);
                            (void)core.PrepareMeshPassPipeline(*binding.material, depthDesc, false,
                                                               command->materialFilter);
                            if (usesVisible && !overrideMaterial && !command->rendererSelection) {
                                (void)core.PrepareMeshPassPipeline(*binding.material, readOnlyDesc, true,
                                                                   command->materialFilter);
                                (void)core.PrepareMeshPassPipeline(*binding.material, depthDesc, true,
                                                                   command->materialFilter);
                            }
                        }
                    }
                }
            }
        }
    }
    if (m_builtinComputePipelinesPending || m_worldRayPending)
        return;
    if (m_worldRayLitProgram && !m_worldRayMaterial) {
        m_graphBuilt = false;
        return;
    }
    if (m_bufferProofClearFlags != m_cameraClearFlags && RequiresGraphBufferProof(m_pythonGraphDesc))
        m_needsRebuild = true;

    const bool emptyWorldUI = m_screenUIRenderer && m_worldUISnapshot &&
                              !m_screenUIRenderer->HasSnapshotCommands(ScreenUIList::World, m_worldUISnapshot);
    const bool emptyCameraUI = m_screenUIRenderer && m_screenUISnapshot &&
                               !m_screenUIRenderer->HasSnapshotCommands(ScreenUIList::Camera, m_screenUISnapshot);
    if (m_backend->emptyWorldUI != emptyWorldUI || m_backend->emptyCameraUI != emptyCameraUI) {
        m_backend->emptyWorldUI = emptyWorldUI;
        m_backend->emptyCameraUI = emptyCameraUI;
        m_needsRebuild = true;
    }

    uint64_t worldUIDepthSignature = 0;
    if (m_screenUIRenderer) {
        const uint32_t cameraMask = m_cachedCameraView.cullingMask;
        for (size_t passIndex = 0; passIndex < m_pythonGraphDesc.passes.size(); ++passIndex) {
            const auto &pass = m_pythonGraphDesc.passes[passIndex];
            const auto *command = pass.PrimaryCommand();
            if (!command || command->type != GraphCommandType::DrawWorldUI)
                continue;
            const uint32_t mask = cameraMask & command->worldUILayerMask;
            if (!m_screenUIRenderer->HasSelectiveWorldOcclusion(mask, m_worldUISnapshot))
                continue;
            const auto runs = m_screenUIRenderer->GetWorldDepthRuns(m_drawView, mask, m_worldUISnapshot);
            if (!worldUIDepthSignature)
                worldUIDepthSignature = 1469598103934665603ull;
            worldUIDepthSignature = (worldUIDepthSignature ^ passIndex) * 1099511628211ull;
            worldUIDepthSignature = (worldUIDepthSignature ^ mask) * 1099511628211ull;
            for (const auto &run : runs) {
                for (const uint64_t value : {uint64_t(run.firstOrdinal), uint64_t(run.endOrdinal),
                                             run.ignoredOccluderId, uint64_t(run.alwaysOnTop)}) {
                    worldUIDepthSignature = (worldUIDepthSignature ^ value) * 1099511628211ull;
                }
            }
        }
    }
    if (worldUIDepthSignature != m_worldUIDepthRunSignature) {
        m_worldUIDepthRunSignature = worldUIDepthSignature;
        m_needsRebuild = true;
    }
    if (worldUIDepthSignature && m_backend->vkCore) {
        std::optional<WorldUIDepthReplay> replay;
        const GraphPassDesc *replayPass = nullptr;
        const uint32_t cameraMask = m_cachedCameraView.cullingMask;
        for (const auto &pass : m_pythonGraphDesc.passes) {
            const auto *command = pass.PrimaryCommand();
            if (!command || command->type != GraphCommandType::DrawWorldUI ||
                !m_screenUIRenderer->HasSelectiveWorldOcclusion(cameraMask & command->worldUILayerMask,
                                                                m_worldUISnapshot))
                continue;
            auto candidate = BuildWorldUIDepthReplay(m_pythonGraphDesc,
                                                     m_cameraClearFlags == CameraClearFlags::DontClear, pass.name);
            if (!candidate) {
                INXLOG_ERROR("Selective World UI occlusion cannot replay the scene depth before pass '", pass.name,
                             "'. Expected cleared Forward or GBuffer depth without camera depth preservation");
                RejectWorldUIDepth(pass);
                return;
            }
            // A later stage may also see the forward continuation of the GBuffer.
            replay = std::move(candidate);
            replayPass = &pass;
        }
        if (replay) {
            const auto &opaque = replay->draw;
            for (const auto &draw : GetCachedDrawCalls()) {
                if (!draw.frustumVisible || DrawSetForDomain(draw.identity.domain) != RenderDrawSet::Scene)
                    continue;
                const auto &material = m_backend->vkCore->GetDrawMaterial(draw);
                if (!material || !SceneDrawMatchesSource(material->GetRenderQueue(), material->GetPassTag(),
                                                         opaque.queueMin, opaque.queueMax, opaque.passTag, false))
                    continue;
                const auto &state = material->GetRenderState();
                if (!state.depthWriteEnable)
                    continue;
                const auto *committed = m_backend->vkCore->ResolveMeshMaterial(material);
                const auto artifact = committed ? committed->shaderArtifact : nullptr;
                if (!SceneDrawMatchesMaterial(replay->CombinedFilter(), artifact.get()))
                    continue;
                if (!state.depthTestEnable || state.stencilTestEnable || !artifact ||
                    !artifact->FindVariant(ShaderCompileTarget::Depth)) {
                    INXLOG_ERROR("Selective World UI occlusion cannot replay depth-writing material '",
                                 material->GetName(),
                                 "': it requires ordinary depth testing, no stencil test, and a Depth shader variant");
                    RejectWorldUIDepth(*replayPass, &draw);
                    return;
                }
            }
        }
    }

    const auto &assetRegistry = AssetRegistry::Instance();
    bool persistentImportsChanged = false;
    for (const auto &texture : m_pythonGraphDesc.textures) {
        if (texture.role != GraphTextureRole::Asset && texture.role != GraphTextureRole::Persistent)
            continue;
        const bool asset = texture.role == GraphTextureRole::Asset;
        const uint64_t revision = asset ? assetRegistry.GetAssetVersion(texture.assetGuid)
                                        : texture.AcquireRenderTextureGeneration()->revision;
        const auto found = m_importedTextureBindings.find(texture.name);
        // The content change can precede the next CPU/GPU publication by several frames.
        if (found == m_importedTextureBindings.end() || found->second.revision != revision ||
            (asset && found->second.contentGeneration != assetRegistry.GetAssetContentGeneration(texture.assetGuid))) {
            m_needsRebuild = true;
            persistentImportsChanged |= !asset;
        }
    }

    if (m_particleDrawRegistry) {
        const uint64_t revision = m_particleDrawRegistry->Revision();
        if (revision != m_particleDrawRegistryRevision) {
            const auto sameEntry = [](const particle::GpuParticleDrawEntry &a,
                                      const particle::GpuParticleDrawEntry &b) {
                if (a.id != b.id || a.emitterId != b.emitterId || a.graphInstanceId != b.graphInstanceId ||
                    a.emitterIndex != b.emitterIndex || a.outputStableId != b.outputStableId ||
                    a.ownerObjectId != b.ownerObjectId || a.ownerLayerMask != b.ownerLayerMask ||
                    a.capacity != b.capacity || a.instances != b.instances || a.visibility != b.visibility ||
                    a.renderIndices != b.renderIndices || a.indirectArguments != b.indirectArguments ||
                    a.bounds != b.bounds || a.simulationControl != b.simulationControl || a.renderer != b.renderer ||
                    a.cullProgram != b.cullProgram || a.sortProgram != b.sortProgram ||
                    a.computePrograms != b.computePrograms || a.cullMode != b.cullMode ||
                    a.semantics.receiveSceneLighting != b.semantics.receiveSceneLighting ||
                    a.semantics.receiveShadows != b.semantics.receiveShadows ||
                    a.semantics.castShadows != b.semantics.castShadows ||
                    a.semantics.softParticles != b.semantics.softParticles ||
                    a.semantics.softDistance != b.semantics.softDistance ||
                    a.semantics.sortMode != b.semantics.sortMode ||
                    a.semantics.spriteAlignment != b.semantics.spriteAlignment ||
                    a.semantics.alignmentAxis != b.semantics.alignmentAxis) {
                    return false;
                }
                return !a.renderer || (a.renderer->RenderQueue() == b.renderer->RenderQueue() &&
                                       a.renderer->RequiresSceneDepth() == b.renderer->RequiresSceneDepth() &&
                                       a.renderer->VertexCount() == b.renderer->VertexCount());
            };
            const auto currentSnapshot = m_particleDrawRegistry->SnapshotShared(std::numeric_limits<int32_t>::min(),
                                                                                std::numeric_limits<int32_t>::max());
            const auto &lowered = m_backend->loweredParticleDrawSnapshot;
            if (m_graphBuilt && lowered && currentSnapshot && lowered->size() == currentSnapshot->size() &&
                std::equal(lowered->begin(), lowered->end(), currentSnapshot->begin(), sameEntry)) {
                m_particleDrawRegistryRevision = revision;
                m_backend->loweredParticleDrawSnapshot = currentSnapshot;
            } else {
                m_needsRebuild = true;
            }
        }
    }

    // Update dimensions if changed
    if (m_width != m_sceneTarget->GetWidth() || m_height != m_sceneTarget->GetHeight()) {
        m_width = m_sceneTarget->GetWidth();
        m_height = m_sceneTarget->GetHeight();
        m_renderView.width = m_width;
        m_renderView.height = m_height;
        m_backend->graphBindings->SetRenderView(m_renderView);
        m_needsRebuild = true;
    }

    bool buffersPrepared = false;
    if (!RefreshComputeBufferBindings(buffersPrepared))
        return;

    // Request all asset imports together and build from those exact publications.
    // A pending upload can leave a compatible compiled graph running.
    std::vector<GraphAssetTexture> assetTextures;
    const auto resolveAssetTextures = [&] {
        bool allResolved = true;
        for (const auto &texture : m_pythonGraphDesc.textures) {
            if (texture.IsWorldRayPage()) {
                const size_t page = texture.role == GraphTextureRole::WorldRayColorPages ? 0 : 1;
                assetTextures.push_back({&texture, m_worldRayMaterial->pages[page], 0});
                continue;
            }
            if (texture.role != GraphTextureRole::Asset)
                continue;
            auto resolved = m_backend->vkCore->ResolveTextureForGraph(texture.assetGuid, texture.isVolume, false);
            if (resolved.status == TextureResolveStatus::Pending)
                allResolved = false;
            else
                assetTextures.push_back({&texture, std::move(resolved.binding.gpuView), resolved.contentGeneration});
        }
        return allResolved;
    };
    if (m_needsRebuild)
        RefreshForwardPlusParticleRequirement();

    // A retained graph can draw while its successor waits for texture uploads.
    // Publish this slot's lighting bindings before any early return for imports.
    if (usesForwardPlus && !PrepareForwardPlusFrame()) {
        INXLOG_ERROR("SceneRenderGraph: Forward+ resources are unavailable for the current view");
        m_graphBuilt = false;
        return;
    }

    if (m_needsRebuild) {
        if (!resolveAssetTextures())
            return;
        if (persistentImportsChanged && !ValidateRenderGraphDescription(m_pythonGraphDesc, m_renderView)) {
            m_graphBuilt = false;
            return;
        }
        // RenderGraph rebuilds can retire and recreate the transient shadow
        // image view. Vulkan may reuse the same raw handle value, so cached
        // handle equality cannot prove an existing descriptor still refers
        // to the new object. Force every frame-local descriptor generation
        // to be republished after the rebuild.
        InvalidatePerViewShadowBindings();
        try {
            BuildRenderGraph(buffersPrepared, assetTextures);
        } catch (const std::exception &error) {
            INXLOG_ERROR("Scene render graph preparation rejected: ", error.what());
            m_pendingFullscreenPipelines.clear();
            m_rejectedGraphSourceRevision = m_pythonGraphSourceRevision;
            m_graphBuilt = false;
            return;
        }
        if (!m_graphBuilt)
            return;
        m_needsRebuild = false;
        m_needsCompile = true; // Need to compile after rebuild
    }

    if (m_graphBuilt && m_needsCompile) {
        auto &bindings = *m_backend->graphBindings;
        std::string error;
        if (!m_backend->viewGraph.CompilePrepared(bindings.GetDeviceId(), bindings.CompilationOutput(),
                                                  bindings.PrepareCompilation(), error)) {
            INXLOG_ERROR("SceneRenderGraph: Failed to compile render graph: ", error);
            m_graphBuilt = false;
            return;
        }
        CacheLiveAuthorPasses();
        m_sceneDepthResolveRequired = m_backend->viewGraph.PreparedProgram().NeedsSceneDepthResolve();
        ++m_resourceAccessRevision;
        const auto &resolve = m_backend->importedResolveTarget;
        const auto displayTarget = resolve.IsValid() ? resolve : m_backend->importedColorTarget;
        m_renderView.color = m_backend->graphBindings->ResolveRhiTextureView(displayTarget);
        m_renderView.depth = m_backend->graphBindings->ResolveRhiTextureView(m_backend->importedDepthTarget);
        m_needsCompile = false;
        RetireWorkReadSnapshots();
        m_graphWorkReadsPending = true;
    }

    const auto &workReadLayout = m_backend->workReadCache.layout;
    if (m_graphBuilt && (m_graphWorkReadsPending || m_graphWork.usesTemporalTextures ||
                         (workReadLayout && (workReadLayout->usesViewLights || workReadLayout->usesWorldSurfaces)))) {
        try {
            if (m_graphWorkReadsPending && !PrepareGraphWorkPipelines(m_pythonGraphDesc, m_liveGraphWork)) {
                m_builtinComputePipelinesPending = true;
                return;
            }
            m_graphWorkReadsPending = !PrepareLiveGraphWorkReads();
            if (m_graphWorkReadsPending)
                return;
        } catch (const std::exception &error) {
            INXLOG_ERROR("Scene graph work preparation rejected: ", error.what());
            m_rejectedGraphSourceRevision = m_pythonGraphSourceRevision;
            m_graphWorkReadsPending = false;
            m_graphBuilt = false;
            return;
        }
    }

    if (m_graphBuilt) {
        try {
            if (m_sceneDepthResolveRequired && !m_sceneDepthResolver.IsValid()) {
                auto program = m_backend->vkCore->TryGetSceneDepthResolveProgram();
                if (program)
                    m_sceneDepthResolver.Initialize(std::move(program));
                else
                    m_builtinComputePipelinesPending = true;
            }
            if (m_sceneHiZRequired && !m_sceneHiZPyramid.IsValid()) {
                auto program = m_backend->vkCore->TryGetSceneHiZProgram();
                if (program)
                    m_sceneHiZPyramid.Initialize(std::move(program));
                else
                    m_builtinComputePipelinesPending = true;
            }
            m_particlePipelinesPending = !PrepareParticlePipelines();
            m_meshPipelinesPending = !PrepareMeshPipelines();
            const auto pending =
                std::remove_if(m_pendingFullscreenPipelines.begin(), m_pendingFullscreenPipelines.end(),
                               [](const auto &pipeline) { return pipeline->TryPublish(); });
            m_pendingFullscreenPipelines.erase(pending, m_pendingFullscreenPipelines.end());
        } catch (const std::exception &error) {
            INXLOG_ERROR("Scene pipeline preparation rejected: ", error.what());
            m_pendingFullscreenPipelines.clear();
            m_particlePipelinesPending = false;
            m_rejectedGraphSourceRevision = m_pythonGraphSourceRevision;
            m_graphBuilt = false;
            return;
        }
        if (HasPendingPipelines())
            return;
    }

    if (m_graphBuilt && m_outlinePassesEnabled) {
        const auto maskContract = m_backend->viewGraph.PassRenderingContract("__EditorOutlineMask");
        const auto compositeContract = m_backend->viewGraph.PassRenderingContract("__EditorOutlineComposite");
        const bool outlineReady = m_outlineRenderer && m_outlineRenderer->EnsureGraphPipelines(
                                                           maskContract.attachments, compositeContract.attachments);
        if (outlineReady) {
            m_outlinePipelineFailureReported = false;
        } else if (!m_outlinePipelineFailureReported) {
            INXLOG_ERROR("SceneRenderGraph: failed to prepare graph-compatible editor outline pipelines");
            m_outlinePipelineFailureReported = true;
        }
        // Outline is an editor aid. Keep the otherwise valid scene graph
        // executable and retry pipeline publication on a later frame instead
        // of blacking out the Scene view after a transient creation failure.
    }
}

bool SceneRenderGraph::UsesForwardPlus() const
{
    return m_pythonGraphValid && GraphUsesForwardPlus(m_pythonGraphDesc);
}

void SceneRenderGraph::RefreshForwardPlusParticleRequirement()
{
    m_forwardPlusParticlesRequired = false;
    if (!m_pythonGraphValid || !m_particleDrawRegistry)
        return;
    for (const auto &pass : m_pythonGraphDesc.passes) {
        for (const auto &command : pass.commands) {
            if (command.type != GraphCommandType::DrawRenderers || command.rendererSelection ||
                !IsForwardPlusMaterialPass(command.shaderTarget)) {
                continue;
            }
            const auto entries = m_particleDrawRegistry->SnapshotShared(command.queueMin, command.queueMax);
            if (std::any_of(entries->begin(), entries->end(),
                            [](const auto &entry) { return entry.semantics.receiveSceneLighting; })) {
                m_forwardPlusParticlesRequired = true;
                return;
            }
        }
    }
}

bool SceneRenderGraph::PrepareForwardPlusProgram()
{
    if (m_forwardPlusGeometryGrid.IsValid())
        return true;
    const auto lightGridProgram = m_backend->vkCore->TryGetForwardPlusGridProgram();
    if (!lightGridProgram)
        return false;
    if (!m_forwardPlusGeometryGrid.Initialize(lightGridProgram, EngineConfig::kFrameSlotCapacity) ||
        !m_forwardPlusParticleGrid.Initialize(lightGridProgram, EngineConfig::kFrameSlotCapacity))
        throw std::runtime_error("Forward+ view initialization failed");
    for (uint32_t frameIndex = 0; frameIndex < EngineConfig::kFrameSlotCapacity; ++frameIndex) {
        const auto &lights = m_cameraCanonicalLights.Frame(frameIndex);
        if (lights.buffer.IsValid()) {
            if (!m_forwardPlusGeometryGrid.PrepareFrame(frameIndex, m_width, m_height, lights.localCount,
                                                        CanonicalLightAffectsGeometry, lights.buffer) ||
                !m_forwardPlusParticleGrid.PrepareFrame(frameIndex, m_width, m_height, lights.localCount,
                                                        CanonicalLightAffectsParticles, lights.buffer))
                throw std::runtime_error("Forward+ frame initialization failed");
        }
    }
    return true;
}

bool SceneRenderGraph::PrepareForwardPlusFrame()
{
    if (!m_backend->vkCore || !m_forwardPlusGeometryGrid.IsValid() ||
        (m_forwardPlusParticlesRequired && !m_forwardPlusParticleGrid.IsValid()))
        return false;
    const uint32_t frameIndex = m_backend->vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
    const auto &lights = m_cameraCanonicalLights.Frame(frameIndex);
    if (!lights.buffer.IsValid())
        return false;

    const auto previousHeaders = m_forwardPlusGeometryGrid.Frame(frameIndex).headers;
    const auto previousMasks = m_forwardPlusGeometryGrid.Frame(frameIndex).lightMasks;
    if (!m_forwardPlusGeometryGrid.PrepareFrame(frameIndex, m_width, m_height, lights.localCount,
                                                CanonicalLightAffectsGeometry, lights.buffer)) {
        return false;
    }
    const auto &frame = m_forwardPlusGeometryGrid.Frame(frameIndex);
    if (frame.headers != previousHeaders || frame.lightMasks != previousMasks) {
        m_needsRebuild = true;
        m_graphBuilt = false;
    }

    if (m_forwardPlusParticlesRequired) {
        const auto previousParticleHeaders = m_forwardPlusParticleGrid.Frame(frameIndex).headers;
        const auto previousParticleMasks = m_forwardPlusParticleGrid.Frame(frameIndex).lightMasks;
        if (!m_forwardPlusParticleGrid.PrepareFrame(frameIndex, m_width, m_height, lights.localCount,
                                                    CanonicalLightAffectsParticles, lights.buffer)) {
            return false;
        }
        const auto &particleFrame = m_forwardPlusParticleGrid.Frame(frameIndex);
        if (particleFrame.headers != previousParticleHeaders || particleFrame.lightMasks != previousParticleMasks) {
            m_needsRebuild = true;
            m_graphBuilt = false;
        }
    }

    RetireForwardPlusResources();
    auto &viewFrame = m_backend->perViewFrames[frameIndex];
    const VkDescriptorSet descriptorSet = viewFrame.GeometrySet();
    if (descriptorSet == VK_NULL_HANDLE)
        return false;
    auto &rhiDevice = m_backend->vkCore->GetDeviceContext().GetRhiDevice();
    const BackendState::PerViewBufferBindingState geometryBindings{rhiDevice.Resolve(lights.buffer),
                                                                   rhiDevice.Resolve(frame.headers),
                                                                   rhiDevice.Resolve(frame.lightMasks),
                                                                   rhiDevice.Resolve(viewFrame.lighting),
                                                                   lights.dataBytes,
                                                                   frame.config.headerBytes,
                                                                   frame.config.maskBytes,
                                                                   true};
    auto bindingsDiffer = [](const BackendState::PerViewBufferBindingState &left,
                             const BackendState::PerViewBufferBindingState &right) {
        return !left.initialized || left.canonicalLights != right.canonicalLights ||
               left.tileHeaders != right.tileHeaders || left.tileLightMasks != right.tileLightMasks ||
               left.lighting != right.lighting || left.canonicalBytes != right.canonicalBytes ||
               left.tileHeaderBytes != right.tileHeaderBytes || left.tileLightMaskBytes != right.tileLightMaskBytes;
    };
    const bool geometryBindingsDirty = bindingsDiffer(viewFrame.geometryBindings, geometryBindings);
    bool particleBindingsDirty = false;
    BackendState::PerViewBufferBindingState particleBindings{};
    if (m_forwardPlusParticlesRequired) {
        const auto &particleFrame = m_forwardPlusParticleGrid.Frame(frameIndex);
        particleBindings = {rhiDevice.Resolve(lights.buffer),
                            rhiDevice.Resolve(particleFrame.headers),
                            rhiDevice.Resolve(particleFrame.lightMasks),
                            rhiDevice.Resolve(viewFrame.lighting),
                            lights.dataBytes,
                            particleFrame.config.headerBytes,
                            particleFrame.config.maskBytes,
                            true};
        particleBindingsDirty = bindingsDiffer(viewFrame.particleBindings, particleBindings);
    }
    // InxRenderer waits for this frame slot's graphics fence before any
    // SceneRenderGraph update. Each slot owns distinct per-view descriptor
    // sets, so publishing new buffer bindings here cannot race a command
    // buffer that still consumes the same sets. A device-wide idle would
    // unnecessarily drain the other frame slot and all independent queues.
    if (geometryBindingsDirty) {
        m_backend->vkCore->UpdatePerViewForwardPlusBuffers(
            descriptorSet, lights.buffer, lights.dataBytes, frame.headers, frame.config.headerBytes, frame.lightMasks,
            frame.config.maskBytes, viewFrame.lighting, sizeof(ShaderLightingUBO));
        m_backend->vkCore->UpdatePerViewForwardPlusBuffers(
            viewFrame.EditorOverlaySet(), lights.buffer, lights.dataBytes, frame.headers, frame.config.headerBytes,
            frame.lightMasks, frame.config.maskBytes, viewFrame.lighting, sizeof(ShaderLightingUBO));
        viewFrame.geometryBindings = geometryBindings;
        viewFrame.fullscreenBindings.buffers[2] = {2, rhi::BindingType::StorageBuffer, frame.headers, 0,
                                                   frame.config.headerBytes};
        viewFrame.fullscreenBindings.buffers[3] = {3, rhi::BindingType::StorageBuffer, frame.lightMasks, 0,
                                                   frame.config.maskBytes};
    }
    if (m_forwardPlusParticlesRequired) {
        if (viewFrame.ParticleSet() == VK_NULL_HANDLE || !m_perViewLayout.IsValid() ||
            !viewFrame.particleGroup.IsValid() || !viewFrame.lighting.IsValid()) {
            return false;
        }
        if (particleBindingsDirty) {
            const auto &particleFrame = m_forwardPlusParticleGrid.Frame(frameIndex);
            m_backend->vkCore->UpdatePerViewForwardPlusBuffers(viewFrame.ParticleSet(), lights.buffer, lights.dataBytes,
                                                               particleFrame.headers, particleFrame.config.headerBytes,
                                                               particleFrame.lightMasks, particleFrame.config.maskBytes,
                                                               viewFrame.lighting, sizeof(ShaderLightingUBO));
            viewFrame.particleBindings = particleBindings;
        }
    }
    return true;
}

void SceneRenderGraph::RetireForwardPlusResources()
{
    auto retired = m_forwardPlusGeometryGrid.TakeRetiredResources();
    auto retiredParticles = m_forwardPlusParticleGrid.TakeRetiredResources();
    retired.insert(retired.end(), std::make_move_iterator(retiredParticles.begin()),
                   std::make_move_iterator(retiredParticles.end()));
    if (retired.empty() || !m_backend->vkCore)
        return;
    rhi::Device *device = &m_backend->vkCore->GetDeviceContext().GetRhiDevice();
    m_backend->vkCore->GetRetirementQueue().Retire([device, retired = std::move(retired)]() mutable {
        for (const auto &resource : retired) {
            device->Release(resource.bindGroup);
            device->Release(resource.consumerBindGroup);
            device->Release(resource.lightMasks);
            device->Release(resource.headers);
        }
    });
}

bool SceneRenderGraph::PrepareSubmissionExecution()
{
    if (!IsGraphBuilt() || !m_sceneTarget || !m_sceneTarget->IsReady() || !m_backend->graphBindings) {
        return false;
    }
    // A compatible compiled graph can submit while preparation of its successor
    // is pending. Publish bindings for the slot that actually records this graph.
    RefreshPerViewShadowDescriptor();
    m_shadowAtlasWriteRecorded = false;
    if (!m_graphBuffersPublished)
        PublishGraphBuffers();

    if (m_backend->meshVisibility)
        m_backend->meshVisibility->submittedBatches.clear();
    m_motionHistory.BeginFrame();
    if (m_backend->importedColorTarget.IsValid()) {
        if (m_sceneTarget->IsMsaaEnabled()) {
            m_backend->graphBindings->SetResourceInitialState(m_backend->importedColorTarget,
                                                              rhi::TextureLayout::ColorAttachment,
                                                              rhi::Access::ColorWrite, rhi::PipelineStage::ColorOutput);
        } else {
            m_backend->graphBindings->SetResourceInitialState(m_backend->importedColorTarget,
                                                              rhi::TextureLayout::ShaderReadOnly,
                                                              rhi::Access::ShaderRead, rhi::RenderTextureSampleStages);
        }
    }

    if (m_backend->importedResolveTarget.IsValid()) {
        m_backend->graphBindings->SetResourceInitialState(m_backend->importedResolveTarget,
                                                          rhi::TextureLayout::ShaderReadOnly, rhi::Access::ShaderRead,
                                                          rhi::RenderTextureSampleStages);
    }

    if (m_backend->importedDepthTarget.IsValid()) {
        const auto attachments = m_sceneTarget->GetAttachments();
        const bool sampled = attachments && attachments->description.sampledDepth &&
                             attachments->description.samples == rhi::SampleCount::One;
        m_backend->graphBindings->SetResourceInitialState(
            m_backend->importedDepthTarget,
            sampled ? rhi::TextureLayout::DepthStencilReadOnly : rhi::TextureLayout::DepthStencilAttachment,
            sampled ? rhi::Access::ShaderRead : rhi::Access::DepthRead | rhi::Access::DepthWrite,
            sampled ? rhi::RenderTextureSampleStages : rhi::PipelineStage::EarlyDepth | rhi::PipelineStage::LateDepth);
    }

    RefreshShadowAtlasUpdateState();

    BindTemporalHistoryResources();

    if (m_hasCameraClearOverride && !m_mainClearPassName.empty()) {
        if (m_cameraClearFlags == CameraClearFlags::SolidColor) {
            m_backend->graphBindings->UpdatePassClearColor(m_mainClearPassName, m_cameraBgColor.r, m_cameraBgColor.g,
                                                           m_cameraBgColor.b, m_cameraBgColor.a);
        }
    }

    m_prevClearStateValid = true;
    m_prevCameraClearFlags = m_cameraClearFlags;

    m_fullscreenRenderer.ResetPool();
    auto &sunMaskGroups = m_backend->perViewFrames[m_backend->vkCore->GetCurrentFrameSlot()].sunMaskGroups;
    for (const auto &binding : sunMaskGroups)
        m_backend->vkCore->GetDeviceContext().GetRhiDevice().Release(binding.group);
    sunMaskGroups.clear();

    if (!m_particleCullers.empty()) {
        Frustum frustum;
        frustum.ExtractFromMatrix(m_cachedProj * m_cachedView);
        for (uint32_t index = 0; index < particle::ParticleGpuCuller::PlaneCount; ++index) {
            const auto &plane = frustum.GetPlane(static_cast<Frustum::PlaneIndex>(index));
            m_particleFrustumPlanes[index * 4 + 0] = plane.normal.x;
            m_particleFrustumPlanes[index * 4 + 1] = plane.normal.y;
            m_particleFrustumPlanes[index * 4 + 2] = plane.normal.z;
            m_particleFrustumPlanes[index * 4 + 3] = plane.distance;
        }
    }
    return true;
}

uint64_t SceneRenderGraph::ComputeShadowContentSignature(bool &hasDynamicCaster) const
{
    hasDynamicCaster = false;
    uint64_t hash = kShadowHashOffset;
    HashShadowValue(hash, m_cachedSubmissionSignature);
    if (m_backend->vkCore) {
        HashShadowValue(hash, m_backend->vkCore->GetObjectBufferRevision());
        const uint64_t materialGeneration = m_backend->vkCore->GetMaterialPipelineManager().GetPublicationGeneration();
        HashShadowValue(hash, materialGeneration);
    }

    const auto &shadowFrame = m_viewLighting.Lights().GetShadowFrame();
    HashShadowValue(hash, shadowFrame.atlasSize);
    const uint64_t viewCount = shadowFrame.views.size();
    const uint64_t assignmentCount = shadowFrame.assignments.size();
    HashShadowValue(hash, viewCount);
    HashShadowValue(hash, assignmentCount);
    for (const auto &view : shadowFrame.views) {
        HashShadowValue(hash, view.lightId);
        HashShadowValue(hash, view.type);
        HashShadowValue(hash, view.subView);
        HashShadowValue(hash, view.viewProjection);
        HashShadowValue(hash, view.atlas);
        HashShadowValue(hash, view.nearPlane);
        HashShadowValue(hash, view.farPlane);
        HashShadowValue(hash, view.worldUnitsPerTexel);
        HashShadowValue(hash, view.filterRadiusTexels);
        HashShadowValue(hash, view.splitNear);
        HashShadowValue(hash, view.splitFar);
        HashShadowValue(hash, view.lightVector);
        HashShadowValue(hash, view.lightVectorIsPosition);
        HashShadowValue(hash, view.depthBiasTexels);
        HashShadowValue(hash, view.normalBiasTexels);
        HashShadowValue(hash, view.viewRight);
        HashShadowValue(hash, view.viewUp);
        HashShadowValue(hash, view.cullingMask);
    }
    for (const auto &assignment : shadowFrame.assignments) {
        HashShadowValue(hash, assignment.lightId);
        HashShadowValue(hash, assignment.firstView);
        HashShadowValue(hash, assignment.viewCount);
    }

    // A renderer that is not explicitly marked static remains a dynamic
    // shadow caster even while its transform happens to be unchanged.  The
    // first atlas publication after a view/graph boundary can precede the
    // next frame-local transform publication; freezing that one result made
    // Edit mode keep a corrupted low-resolution cascade while Play mode
    // repaired it immediately as gameplay advanced transform revisions.
    // Explicitly-static renderers still use the signature cache. GPU skinning
    // and particles mutate device buffers without necessarily changing the
    // ordinary transform revision, so they remain dynamic as well.
    for (const DrawCall &drawCall : m_cachedShadowRenderers.DrawCalls()) {
        if (ShadowCasterRequiresContinuousUpdate(drawCall)) {
            hasDynamicCaster = true;
            break;
        }
    }
    if (!hasDynamicCaster && m_particleDrawRegistry) {
        const auto particles = m_particleDrawRegistry->SnapshotShared(std::numeric_limits<int32_t>::min(),
                                                                      std::numeric_limits<int32_t>::max());
        if (particles) {
            hasDynamicCaster = std::any_of(particles->begin(), particles->end(), [](const auto &entry) {
                return entry.semantics.castShadows && entry.renderer && entry.renderer->CanCastShadows();
            });
        }
    }
    return hash == 0 ? 1 : hash;
}

void SceneRenderGraph::RefreshShadowAtlasUpdateState()
{
    if (!m_viewShadowAtlas || m_viewLighting.Lights().GetShadowFrame().views.empty()) {
        m_pendingShadowContentSignature = 0;
        m_shadowAtlasUpdateRequired = false;
        return;
    }
    bool hasDynamicCaster = false;
    m_pendingShadowContentSignature = ComputeShadowContentSignature(hasDynamicCaster);
    m_shadowAtlasUpdateRequired =
        hasDynamicCaster || !m_shadowAtlasValid || m_pendingShadowContentSignature != m_committedShadowContentSignature;
}

void SceneRenderGraph::RecordShadowAtlasUpdate()
{
    // If only a prefix of this submission is accepted, the atlas may already
    // have changed. Its signature becomes reusable after view acceptance.
    m_shadowAtlasWriteRecorded = true;
    m_shadowAtlasValid = false;
    m_shadowAtlasUpdateRequired = false;
}

bool SceneRenderGraph::CompleteSubmissionExecution(rhi::CommandRecordingHandle command)
{
    if (!m_graphBuilt || !m_backend->graphBindings || !command)
        return false;

    RecordParticleViewDiagnostics(command);
    return true;
}

void SceneRenderGraph::CommitSubmissionExecution()
{
    if (m_shadowAtlasWriteRecorded) {
        m_committedShadowContentSignature = m_pendingShadowContentSignature;
        m_shadowAtlasValid = true;
        m_shadowAtlasWriteRecorded = false;
    }
    if (auto *target = GetOutputTarget())
        target->SetDisplayEncoded(OutputDisplayEncoded());
    if (m_hasCachedCameraVP && !m_cameraMatricesStaged) {
        InvalidateTemporalHistory();
    } else {
        CommitTemporalHistory();
        CommitCameraHistory();
        m_rayHistoryWorld.Accept();
        m_motionHistory.CommitFrame();
        m_historyResetPending = false;
    }
    ++m_executionCount;
    m_lastExecutedBuildRevision = m_graphBuildRevision;
}

void SceneRenderGraph::RefreshPerViewShadowDescriptor()
{
    if (!m_backend->vkCore) {
        return;
    }

    VkDescriptorSet graphShadowDesc = m_backend->GetPerViewDescriptorSet();
    const uint32_t frameIndex = m_backend->vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
    auto &viewFrame = m_backend->perViewFrames[frameIndex];
    VkDescriptorSet particleShadowDesc = viewFrame.ParticleSet();
    if (graphShadowDesc == VK_NULL_HANDLE || particleShadowDesc == VK_NULL_HANDLE) {
        return;
    }

    if (!m_backend->shadowMapInputHandle.IsValid()) {
        if (!viewFrame.shadowBinding.usesDefaultTexture) {
            m_backend->vkCore->ClearPerViewShadowMap(graphShadowDesc);
            m_backend->vkCore->ClearPerViewShadowMap(particleShadowDesc);
            m_backend->vkCore->ClearPerViewShadowMap(viewFrame.EditorOverlaySet());
            auto &device = m_backend->vkCore->GetDeviceContext().GetRhiDevice();
            auto &defaults = m_backend->vkCore->GetMaterialPipelineManager().GetDescriptorManager();
            auto &images = viewFrame.fullscreenBindings.textures;
            device.Release(images[0].texture);
            device.Release(images[6].sampler);
            images[0] = {0,
                         rhi::BindingType::SampledTexture,
                         device.RegisterTextureView(defaults.GetDefaultImageView()),
                         {},
                         false};
            images[6] = {6, rhi::BindingType::Sampler, {}, device.RegisterSampler(defaults.GetDefaultSampler())};
            viewFrame.shadowBinding = {};
            viewFrame.shadowBinding.usesDefaultTexture = true;
        }
        return;
    }
    VkImageView view = m_backend->graphBindings->ResolveTextureView(m_backend->shadowMapInputHandle);
    VkSampler shadowSampler = m_backend->vkCore->GetShadowDepthSampler();
    if (view == VK_NULL_HANDLE || shadowSampler == VK_NULL_HANDLE) {
        throw std::runtime_error("Shadow-caster graph could not resolve its shadow image view and sampler");
    }

    constexpr auto imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    const auto &bound = viewFrame.shadowBinding;
    if (!bound.usesDefaultTexture && bound.imageView == view && bound.sampler == shadowSampler &&
        bound.layout == imageLayout)
        return;
    // The renderer has already waited for this frame slot. Geometry and
    // particles publish the camera-local shadow binding together so neither
    // domain can observe a half-updated per-view generation.
    m_backend->vkCore->UpdatePerViewShadowMap(graphShadowDesc, view, shadowSampler, imageLayout);
    m_backend->vkCore->UpdatePerViewShadowMap(particleShadowDesc, view, shadowSampler, imageLayout);
    m_backend->vkCore->UpdatePerViewShadowMap(viewFrame.EditorOverlaySet(), view, shadowSampler, imageLayout);
    auto &device = m_backend->vkCore->GetDeviceContext().GetRhiDevice();
    auto &images = viewFrame.fullscreenBindings.textures;
    device.Release(images[0].texture);
    device.Release(images[6].sampler);
    images[0] = {0, rhi::BindingType::SampledTexture, device.RegisterTextureView(view), {}, true};
    images[6] = {6, rhi::BindingType::Sampler, {}, device.RegisterSampler(shadowSampler)};
    viewFrame.shadowBinding = {view, shadowSampler, imageLayout, false};
}

rhi::BindGroupHandle SceneRenderGraph::GetSunMaskViewGroup(rhi::TextureViewHandle mask, bool particles)
{
    const uint32_t frameIndex = m_backend->vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
    auto &frame = m_backend->perViewFrames[frameIndex];
    if (!mask.IsValid())
        return particles ? frame.particleGroup : frame.geometryGroup;
    const auto found = std::find_if(frame.sunMaskGroups.begin(), frame.sunMaskGroups.end(), [&](const auto &entry) {
        return entry.mask == mask && entry.particles == particles;
    });
    if (found != frame.sunMaskGroups.end())
        return found->group;

    auto buffers = frame.fullscreenBindings.buffers;
    if (particles && m_forwardPlusParticlesRequired) {
        const auto &grid = m_forwardPlusParticleGrid.Frame(frameIndex);
        buffers[2] = {2, rhi::BindingType::StorageBuffer, grid.headers, 0, grid.config.headerBytes};
        buffers[3] = {3, rhi::BindingType::StorageBuffer, grid.lightMasks, 0, grid.config.maskBytes};
    }
    rhi::BindGroupDesc group{};
    group.layout = m_perViewLayout;
    group.lifetime = rhi::BindGroupLifetime::FrameTransient;
    for (const auto &buffer : buffers)
        if (buffer.buffer.IsValid())
            group.buffers[group.bufferCount++] = buffer;
    group.textures[group.textureCount++] = frame.fullscreenBindings.textures[0];
    group.textures[group.textureCount++] = frame.fullscreenBindings.textures[6];
    group.textures[group.textureCount++] = SunShadowMaskBinding(mask);
    const auto binding = m_backend->vkCore->GetDeviceContext().GetRhiDevice().CreateBindGroup(group);
    if (!binding.IsValid())
        throw std::runtime_error("Could not bind the pass's screen-space sun shadow mask");
    frame.sunMaskGroups.push_back({mask, particles, binding});
    return binding;
}

void SceneRenderGraph::InvalidatePerViewShadowBindings() noexcept
{
    for (auto &frame : m_backend->perViewFrames)
        frame.shadowBinding = {};
}

// ============================================================================
// Debug
// ============================================================================

std::string SceneRenderGraph::GetDebugString() const
{
    std::string result =
        "SceneRenderGraph [RenderGraph Mode] (" + std::to_string(m_width) + "x" + std::to_string(m_height) + ")\n";
    result += "Graph Built: " + std::string(m_graphBuilt ? "Yes" : "No") + "\n";
    result += "Python Graph: " + std::string(m_hasPythonGraph ? "Yes" : "No") + "\n";
    result += "Python Graph Valid: " + std::string(m_pythonGraphValid ? "Yes" : "No") + "\n";
    result += "View admission: object bindings=" + std::to_string(m_cachedObjectBufferRevision) +
              ", pending input=" + std::string(HasPendingResultInputs() ? "Yes" : "No") +
              ", deferred storage=" + std::string(m_graphStorageDeferred ? "Yes" : "No") + "\n";
    if (!m_pendingFullscreenPipelines.empty())
        result += "Preparing fullscreen pipelines: " + std::to_string(m_pendingFullscreenPipelines.size()) + "\n";
    if (m_particlePipelinesPending)
        result += "Preparing particle graphics pipelines\n";
    if (m_meshPipelinesPending)
        result += "Preparing mesh material pipelines\n";
    if (m_worldRayRequested) {
        result += "World Ray Pending: " + std::string(m_worldRayPending ? "Yes" : "No") + "\n";
        result += "World Ray Geometry: " +
                  std::string(raytracing::IsRayGeometryReady(m_worldRayPublication) ? "Ready" : "Unavailable") + "\n";
        if (const auto progress = raytracing::RayGeometryProgress(m_worldRayPublication); !progress.empty())
            result += "World Ray Work: " + progress + "\n";
        if (m_backend->vkCore) {
            const auto progress = m_backend->vkCore->GetWorldRayGeometry().DescribePreparation(m_worldRayPublication);
            if (!progress.empty())
                result += "World Ray Admission: " + progress + "\n";
        }
        result += "World Ray Materials: " + std::string(m_worldRayMaterial ? "Ready" : "Unavailable") + "\n";
        if (m_worldRayMaterialRequest && m_backend->vkCore) {
            const auto progress =
                m_backend->vkCore->GetWorldRayMaterials().DescribePreparation(m_worldRayMaterialRequest);
            if (!progress.empty())
                result += "World Ray Material Work: " + progress + "\n";
        }
    }
    if (m_hasPythonGraph) {
        result += "Passes (" + std::to_string(m_pythonGraphDesc.passes.size()) + "):\n";
        for (const auto &pass : m_pythonGraphDesc.passes) {
            result += "  " + pass.name + "\n";
        }
        if (m_backend->vkCore && m_pythonGraphValid) {
            std::vector<std::string> fullscreenShaders;
            for (const auto &pass : m_pythonGraphDesc.passes) {
                for (const auto &command : pass.commands) {
                    if (command.type == GraphCommandType::FullscreenQuad && !command.shaderName.empty() &&
                        std::find(fullscreenShaders.begin(), fullscreenShaders.end(), command.shaderName) ==
                            fullscreenShaders.end()) {
                        fullscreenShaders.push_back(command.shaderName);
                    }
                }
            }
            if (!fullscreenShaders.empty()) {
                std::sort(fullscreenShaders.begin(), fullscreenShaders.end());
                result += "Fullscreen shader fingerprints (resident SPIR-V):\n";
                for (const auto &shader : fullscreenShaders) {
                    result += "  " + shader + "=" +
                              std::to_string(m_backend->vkCore->GetShaderCodeFingerprint(shader, "fragment")) + "\n";
                }
            }
        }
        if (!m_parameterBlocks.empty()) {
            result += "Parameter blocks (authored defaults, before native runtime overrides) (" +
                      std::to_string(m_parameterBlocks.size()) + "):\n";
            for (const auto &[id, block] : m_parameterBlocks) {
                result += "  " + id + " [";
                for (size_t index = 0; index < block.names.size(); ++index) {
                    if (index != 0)
                        result += ", ";
                    const auto &value = (*block.values)[index];
                    result += block.names[index] + "=";
                    if (value.Kind() <= ShaderParameterKind::Bool)
                        result += std::to_string(value.ScalarFloat());
                    else
                        result += "(" + std::to_string(value.ByteSize() / sizeof(float)) + " components)";
                }
                result += "]\n";
            }
        }
    }

    const auto &histories = m_backend->viewGraph.TemporalHistories().Entries();
    if (!histories.empty()) {
        std::vector<std::string> temporalKeys;
        temporalKeys.reserve(histories.size());
        for (const auto &[key, history] : histories) {
            (void)history;
            temporalKeys.push_back(key);
        }
        std::sort(temporalKeys.begin(), temporalKeys.end());

        result += "Temporal histories (" + std::to_string(temporalKeys.size()) + "):\n";
        for (const auto &key : temporalKeys) {
            const auto &history = histories.at(key);
            result += "  " + key + " [" + std::to_string(history.width) + "x" + std::to_string(history.height) +
                      ", valid=" + (history.valid ? "Yes" : "No") + ", read=" + std::to_string(history.readIndex) +
                      ", write=" + std::to_string(history.readIndex ^ 1u) + "]\n";
        }
        result += "Temporal jitter: sample=" + std::to_string(m_temporalSampleIndex) + "/" +
                  std::to_string(kTemporalJitterSampleCount) + ", ndc=(" + std::to_string(m_temporalJitterNdc.x) +
                  ", " + std::to_string(m_temporalJitterNdc.y) + ")\n";
    }

    // Add underlying RenderGraph debug info
    if (m_backend->graphBindings) {
        result += "\nUnderlying RenderGraph:\n";
        result += m_backend->viewGraph.DescribeCompiledGraph();
    }

    return result;
}

// ============================================================================
// Pass Output Access
// ============================================================================

// ============================================================================
// Private Methods
// ============================================================================

void SceneRenderGraph::ImportSceneTargetResources()
{
    m_viewportColorPublished = false;
    if (!m_sceneTarget || !m_backend->graphBindings) {
        return;
    }

    const auto generation = m_viewportGeneration ? m_viewportGeneration
                            : m_outputGeneration ? m_outputGeneration
                            : m_renderView.kind == rhi::RenderViewKind::Game && m_screenTarget
                                ? m_screenTarget->GetAttachments()
                                : nullptr;
    if (generation) {
        const auto attachments = m_backend->graphBindings->ImportRenderTexture("CameraOutput", generation);
        m_backend->importedColorTarget = attachments.color;
        m_backend->importedDepthTarget = attachments.depth;
        m_backend->importedResolveTarget = attachments.resolve;
        m_backend->graphBindings->SetBackbuffer(m_backend->importedColorTarget);
        if (m_viewportGeneration)
            ImportViewportDestination();
        return;
    }

    auto &rhiDevice = m_backend->vkCore->GetDeviceContext().GetRhiDevice();
    const auto &targetAttachments = m_sceneTarget->GetAttachments();
    const auto &rasterColor = (m_sceneTarget->IsMsaaEnabled() && targetAttachments->multisampleColor)
                                  ? targetAttachments->multisampleColor
                                  : targetAttachments->color;
    const VkFormat vkColorFormat = rhi::ToVkFormat(m_sceneTarget->GetColorFormat());
    const VkFormat vkDepthFormat = rhi::ToVkFormat(m_sceneTarget->GetDepthFormat());
    const VkSampleCountFlagBits vkSamples = rhi::ToVkSampleCount(m_sceneTarget->GetMsaaSamples());
    m_backend->importedColorTarget = m_backend->graphBindings->SetBackbuffer(
        rhiDevice.Resolve(rasterColor->GetTexture()), rhiDevice.Resolve(rasterColor->GetView()), vkColorFormat, m_width,
        m_height, vkSamples, rhi::TextureLayout::Undefined);

    if (m_sceneTarget->IsMsaaEnabled()) {
        m_backend->importedResolveTarget = m_backend->graphBindings->ImportResolveTarget(
            rhiDevice.Resolve(targetAttachments->color->GetTexture()),
            rhiDevice.Resolve(targetAttachments->color->GetView()), vkColorFormat, m_width, m_height);
    } else {
        m_backend->importedResolveTarget = {}; // Clear — no separate resolve target needed
    }

    m_backend->importedDepthTarget = m_backend->graphBindings->ImportTexture(
        "SceneDepth", rhiDevice.Resolve(targetAttachments->depth->GetTexture()),
        rhiDevice.Resolve(targetAttachments->depth->GetView()), vkDepthFormat, m_width, m_height, vkSamples);
}

vk::ResourceHandle SceneRenderGraph::BackendState::CopyViewportRegion(const std::string &name,
                                                                      vk::ResourceHandle source,
                                                                      vk::ResourceHandle destination,
                                                                      rhi::TextureAspect aspect, bool restore)
{
    if (!source.IsValid() || !destination.IsValid())
        return {};
    auto &program = viewGraph.PreparedProgram();
    const auto direction = restore ? GraphViewportCopyDirection::Restore : GraphViewportCopyDirection::Publish;
    auto transfer =
        PrepareGraphViewportTransfer(owner.m_viewport, aspect, direction, program.Resource(destination.id).texture);
    const auto pass = graphBindings->AddTransferPass(name, {});
    const auto written =
        DeclareGraphTransfer(program, pass.id, transfer, source, program.ResourceVersions().Latest(destination));
    program.Declarations()[pass.id].sideEffect = true;
    program.PassWork(pass.id).commands = MakeGraphTransferCommands(
        std::move(transfer), source, written,
        [bindings = graphBindings.get()](GraphResourceHandle image, bool) -> GraphTransferResource {
            return bindings->ResolveRhiTexture(image);
        },
        [this, aspect, direction] {
            // Moving the viewport can reuse the compiled graph and its attachments.
            return GraphViewportCopyRegion(owner.m_viewport, aspect, direction);
        });
    return written;
}

void SceneRenderGraph::ImportViewportDestination()
{
    const auto output = m_backend->graphBindings->ImportRenderTexture("ViewportDestination", m_viewport.Output());
    m_backend->viewportOutputRaster = output.color;
    m_backend->viewportOutputColor = output.resolve.IsValid() ? output.resolve : output.color;
    m_backend->viewportOutputDepth = output.depth;
    const auto restore = PlanGraphViewportCopies(m_viewport, GraphViewportCopyDirection::Restore,
                                                 m_cameraClearFlags != CameraClearFlags::DepthOnly &&
                                                     m_cameraClearFlags != CameraClearFlags::DontClear,
                                                 m_cameraClearFlags != CameraClearFlags::DontClear);
    if (restore.color) {
        m_backend->importedColorTarget =
            m_backend->CopyViewportRegion("__ViewportRestoreColor", m_backend->viewportOutputRaster,
                                          m_backend->importedColorTarget, rhi::TextureAspect::Color, true);
        m_backend->graphBindings->SetBackbuffer(m_backend->importedColorTarget);
    }
    if (restore.depth && m_backend->importedDepthTarget.IsValid())
        m_backend->importedDepthTarget =
            m_backend->CopyViewportRegion("__ViewportRestoreDepth", m_backend->viewportOutputDepth,
                                          m_backend->importedDepthTarget, rhi::TextureAspect::Depth, true);
}

void SceneRenderGraph::BackendState::ImportTemporalHistoryResources(
    std::unordered_map<std::string, vk::ResourceHandle> &handles, std::string_view omittedHistory)
{
    auto &device = vkCore->GetDeviceContext().GetRhiDevice();
    auto &histories = viewGraph.TemporalHistories();
    temporalBindings.clear();
    histories.Prepare(device, owner.m_pythonGraphDesc, owner.m_width, owner.m_height, omittedHistory);
    if (histories.Entries().empty())
        return;

    temporalBindings.reserve(histories.Entries().size());
    for (const auto &texture : owner.m_pythonGraphDesc.textures) {
        if (texture.role != GraphTextureRole::TemporalRead || texture.temporalKey == omittedHistory)
            continue;
        const auto &history = histories.Entries().at(texture.temporalKey);
        const auto read = graphBindings->ImportRenderTexture(history.readName, history.Read()).color;
        const auto write = graphBindings->ImportRenderTexture(history.writeName, history.Write()).color;
        temporalBindings.push_back({&history, read, write});
        if (history.sampleStages != rhi::RenderTextureSampleStages) {
            for (const auto handle : {read, write})
                graphBindings->SetResourceInitialState(handle, rhi::TextureLayout::ShaderReadOnly,
                                                       rhi::Access::ShaderRead, history.sampleStages);
        }
        handles[history.writeName] = write;
    }

    graphBindings->AddRecordedPass("__HistoryInit", [this, &handles](vk::PassBuilder &builder) {
        builder.SetDrawCondition([this] { return viewGraph.TemporalHistories().NeedsClear(); });
        for (const auto &binding : temporalBindings)
            handles[binding.history->readName] = builder.ClearColorForRecording(binding.readHandle);
        return [this](const rhi::CommandEncoder &encoder) {
            for (const auto &binding : temporalBindings)
                if (!binding.history->valid)
                    binding.history->RecordClear(encoder, *binding.history->Read());
        };
    });
}

void SceneRenderGraph::BindTemporalHistoryResources()
{
    for (const auto &binding : m_backend->temporalBindings) {
        m_backend->graphBindings->UpdateImportedRenderTextureColor(binding.readHandle, binding.history->Read());
        m_backend->graphBindings->UpdateImportedRenderTextureColor(binding.writeHandle, binding.history->Write());
    }
}

void SceneRenderGraph::CommitTemporalHistory()
{
    m_backend->viewGraph.TemporalHistories().Accept();
}

void SceneRenderGraph::UpdateMainPassClearSettings(CameraClearFlags clearFlags, const glm::vec4 &bgColor,
                                                   bool dithering, bool stopNaNs)
{
    m_hasCameraClearOverride = true;
    m_cameraClearFlags = clearFlags;
    // Authored camera background color is sRGB; the scene color target is
    // linear (encoded for display by the display encode pass).
    m_cameraBgColor = inx::color::SrgbToLinear(bgColor);
    m_cameraDithering = dithering;
    m_cameraStopNaNs = stopNaNs;

    if (m_prevClearStateValid && m_prevCameraClearFlags != clearFlags) {
        InvalidateTemporalHistory();
        m_needsRebuild = true;
    }
}

std::optional<GraphPassDesc> SceneRenderGraph::ResolveCameraClearOverride() const
{
    if (!m_hasCameraClearOverride)
        return std::nullopt;
    return ResolveGraphCameraClear(m_pythonGraphDesc, m_cameraClearFlags, m_cameraBgColor,
                                   m_renderView.kind == rhi::RenderViewKind::Preview);
}

void SceneRenderGraph::TakeReusableImagesFrom(SceneRenderGraph &previous)
{
    if (m_backend->graphBindings && previous.m_backend->graphBindings)
        m_backend->graphBindings->TakeReusableImagesFrom(*previous.m_backend->graphBindings);
}

size_t SceneRenderGraph::GetTemporalHistoryCount() const noexcept
{
    return m_backend->viewGraph.TemporalHistories().Entries().size();
}

size_t SceneRenderGraph::GetValidTemporalHistoryCount() const noexcept
{
    const auto &histories = m_backend->viewGraph.TemporalHistories().Entries();
    return static_cast<size_t>(
        std::count_if(histories.begin(), histories.end(), [](const auto &entry) { return entry.second.valid; }));
}

std::vector<std::string> SceneRenderGraph::GetExecutedPassNames() const
{
    if (!HasExecutedCurrentGraph() || !m_backend->graphBindings)
        return {};
    const auto &graph = m_backend->viewGraph;
    auto names = graph.CompiledPassNames();
    const auto &scope = m_backend->deferredColorScope;
    // Logical pass inspection lists every author pass in the native raster scope.
    if (scope) {
        const auto &order = graph.CompiledPassOrder();
        const auto pass = std::find(order.begin(), order.end(), scope->nativePass);
        if (pass != order.end()) {
            auto first = names.insert(names.begin() + (pass - order.begin()),
                                      m_pythonGraphDesc.passes[scope->lightingAuthorPass].name);
            if (scope->skyAuthorPass && scope->transparentAuthorPass)
                names.insert(std::next(first), m_pythonGraphDesc.passes[*scope->skyAuthorPass].name);
        }
    }
    return names;
}

void SceneRenderGraph::ClearCachedFrameState()
{
    m_graphResults.Reset("render view scene was reset");
    ClearCachedViewSubmission();
    m_worldSurfaceRecords.reset();
    m_worldSurfaceBuffer.reset();
    m_backend->worldSurfaceHandle = {};
    m_worldRayPublication.reset();
    m_worldRayBuffers = {};
    m_backend->worldRayHandles = {};
    m_worldRayPending = false;
    m_worldRayMaterialRequest.reset();
    m_worldRayMaterial.reset();
    InvalidateParticleViews();
    RetireWorkInstances();
    InvalidatePerViewShadowBindings();
    m_needsRebuild = true;
    m_graphBuilt = false;
    m_hasPythonGraph = false;
    m_pythonGraphValid = false;
    m_rejectedGraphSourceRevision.reset();
    m_rejectedWorldUIDepth.reset();
    m_fullscreenPassPipelines.clear();
    m_viewShadowAtlas = nullptr;
    m_parameterBlocks.clear();
    m_submittedParameterBlocks.clear();
    ++m_parameterBlockGeneration;
    m_submittedParameterBlockGeneration = m_parameterBlockGeneration;
}

void SceneRenderGraph::InvalidateForSceneBoundary()
{
    m_graphResults.Reset("render view scene boundary");
    m_rejectedWorldUIDepth.reset();
    ClearCachedViewSubmission();

    m_preparedShadowViews.clear();
    m_preparedShadowMeshIdentity = 0;
    m_preparedShadowSourceRevision = 0;
    m_preparedShadowBufferRevision = 0;
    m_committedShadowContentSignature = 0;
    m_pendingShadowContentSignature = 0;
    m_shadowAtlasValid = false;
    m_shadowAtlasUpdateRequired = true;

    m_cachedMaterialResourceScan = {};
    m_materialTextureReads.clear();
    m_materialBufferReads.clear();
    m_drawTextureInputs.clear();
    m_screenUISnapshot = {};
    m_worldUISnapshot = {};
    m_hasBillboardView = false;
    m_cameraMatricesStaged = false;
    m_objectBindingIdentity = 0;
    m_reusesObjectBindings = false;

    m_viewLighting.Reset();
    m_environmentPanoramaImage.reset();
    m_environmentPanoramaPending = false;
    if (m_environmentPanoramaView) {
        auto retiredPanorama = std::move(m_environmentPanoramaView);
        if (m_backend->vkCore) {
            m_backend->vkCore->GetRetirementQueue().Retire(
                [retiredPanorama = std::move(retiredPanorama)]() mutable { retiredPanorama.reset(); });
        }
    }
    for (auto &frame : m_backend->perViewFrames) {
        if (frame.environmentPanorama) {
            auto retiredFramePanorama = std::move(frame.environmentPanorama);
            if (m_backend->vkCore) {
                m_backend->vkCore->GetRetirementQueue().Retire(
                    [retiredFramePanorama = std::move(retiredFramePanorama)]() mutable {
                        retiredFramePanorama.reset();
                    });
            }
        }
    }

    m_worldSurfaceRecords.reset();
    if (m_worldSurfaceBuffer) {
        auto retiredSurface = std::move(m_worldSurfaceBuffer);
        if (m_backend->vkCore) {
            m_backend->vkCore->GetRetirementQueue().Retire(
                [retiredSurface = std::move(retiredSurface)]() mutable { retiredSurface.reset(); });
        }
        if (m_backend->worldSurfaceHandle.IsValid()) {
            m_backend->worldSurfaceHandle = {};
            m_needsRebuild = true;
            m_graphBuilt = false;
        }
    }

    m_worldRayPublication.reset();
    m_worldRayMaterialRequest.reset();
    m_worldRayPending = false;
    m_rayHistoryWorld = {};
    if (m_worldRayMaterial) {
        auto retiredRayMaterial = std::move(m_worldRayMaterial);
        if (m_backend->vkCore) {
            m_backend->vkCore->GetRetirementQueue().Retire(
                [retiredRayMaterial = std::move(retiredRayMaterial)]() mutable { retiredRayMaterial.reset(); });
        }
        m_backend->worldRayHandles[2] = {};
        m_needsRebuild = true;
        m_graphBuilt = false;
    }
    if (m_worldRayBuffers[0] || m_worldRayBuffers[1]) {
        auto retiredRayBuffers = std::exchange(m_worldRayBuffers, {});
        if (m_backend->vkCore) {
            m_backend->vkCore->GetRetirementQueue().Retire(
                [retiredRayBuffers = std::move(retiredRayBuffers)]() mutable { retiredRayBuffers = {}; });
        }
        m_backend->worldRayHandles = {};
        m_needsRebuild = true;
        m_graphBuilt = false;
    }

    if (!m_graphWork.instances.empty() || !m_graphWork.buffers.empty() || !m_computeBufferReads.empty()) {
        RetireWorkInstances();
        m_needsRebuild = true;
        m_graphBuilt = false;
    }

    if (!m_particleViewBindings.empty() || !m_particleCullers.empty() || !m_particleSorters.empty() ||
        !m_pendingParticleViewDiagnostics.empty() || m_particleDrawRegistryRevision != 0) {
        if (m_particleViewDiagnosticState && !m_pendingParticleViewDiagnostics.empty()) {
            std::scoped_lock lock(m_particleViewDiagnosticState->mutex);
            for (const auto &request : m_pendingParticleViewDiagnostics) {
                auto &snapshot = m_particleViewDiagnosticState->snapshots[request.requestId];
                if (snapshot.status == particle::GpuParticleViewDiagnosticStatus::Pending) {
                    snapshot.status = particle::GpuParticleViewDiagnosticStatus::Failed;
                    snapshot.error =
                        "Particle view render graph crossed a scene boundary before diagnostics were recorded";
                }
            }
        }
        InvalidateParticleViews();
    }
    m_preparedAuthoringParticleRevision = 0;
    m_preparedAuthoringGraphRevision = 0;
}

bool SceneRenderGraph::HasCompiledGraph() const noexcept
{
    return GetCompiledSubmissionPlan() != nullptr;
}

const rhi::SubmissionPlan *SceneRenderGraph::GetCompiledSubmissionPlan() const noexcept
{
    return m_graphBuilt && m_backend ? &m_backend->viewGraph.SubmissionPlan() : nullptr;
}

GraphPreviousFrameWaits SceneRenderGraph::GetPreviousFrameWaits(uint32_t batch) const
{
    return m_backend->viewGraph.PreviousFrameWaits(batch);
}

bool SceneRenderGraph::RecordSubmissionBatch(uint32_t batch, rhi::CommandRecordingHandle command)
{
    if (!HasCompiledGraph() || !command)
        return false;
    auto &backend = *m_backend;
    vk::GraphRecording recording(*backend.graphBindings, command, batch == 0);
    return backend.viewGraph.RecordPreparedBatch(batch, recording, rhi::QueueRole::Count,
                                                 recording.ObserveBatchPhases(batch));
}

void SceneRenderGraph::CollectRenderTextureInitializations(rhi::RenderTextureInitializations &images) const
{
    if (HasCompiledGraph())
        m_backend->graphBindings->CollectPersistentImageInitializations(images);
}

bool SceneRenderGraph::HasSingleGraphicsBatch() const noexcept
{
    const auto *plan = GetCompiledSubmissionPlan();
    return plan && plan->batches.size() == 1 && plan->batches.front().queue == rhi::QueueRole::Graphics;
}

bool SceneRenderGraph::HasExternalQueueOwnershipReleases(rhi::QueueRole queue) const
{
    return HasCompiledGraph() && m_backend->viewGraph.HasExternalReleases(queue);
}

bool SceneRenderGraph::HasAnyExternalQueueOwnershipReleases() const
{
    return HasExternalQueueOwnershipReleases(rhi::QueueRole::Graphics) ||
           HasExternalQueueOwnershipReleases(rhi::QueueRole::Compute) ||
           HasExternalQueueOwnershipReleases(rhi::QueueRole::Transfer);
}

bool SceneRenderGraph::RecordExternalQueueOwnershipReleases(rhi::QueueRole queue, rhi::CommandRecordingHandle command)
{
    if (!HasCompiledGraph() || !command)
        return false;
    auto &backend = *m_backend;
    vk::GraphRecording recording(*backend.graphBindings, command);
    return backend.viewGraph.RecordExternalReleases(recording.Encoder(), queue,
                                                    [&](uint32_t id) { return recording.ResolveResource(id); });
}

rhi::BufferHandle SceneRenderGraph::GetViewGlobalsBuffer() const
{
    if (!m_backend->vkCore)
        return {};
    const uint32_t frameIndex = m_backend->vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
    return m_backend->perViewFrames[frameIndex].globals.buffer;
}

} // namespace infernux
