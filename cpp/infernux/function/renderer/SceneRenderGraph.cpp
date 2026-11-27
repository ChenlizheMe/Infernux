/**
 * @file SceneRenderGraph.cpp
 * @brief Implementation of RenderGraph-based scene rendering
 *
 * This implementation fully utilizes vk::RenderGraph for all rendering.
 * No more imperative BeginRenderPass/EndRenderPass calls.
 */

#include "SceneRenderGraph.h"
#include "Frustum.h"
#include "FullscreenRenderer.h"
#include "GameScreenOutput.h"
#include "InxVkCoreModular.h"
#include "MsaaPolicy.h"
#include "OutlineRenderer.h"
#include "RenderSurfaceRecords.h"
#include "RenderViewHistory.h"
#include "RenderViewUniforms.h"
#include "RendererSelection.h"
#include "SceneDrawRouting.h"
#include "SceneRenderTarget.h"
#include "SceneShadowMeshDemand.h"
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
#include <algorithm>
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
#include <function/resources/ShaderAsset/ShaderAuthorInputs.h>
#include <function/scene/Camera.h>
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
    : m_particleViewDiagnosticState(std::make_shared<ParticleViewDiagnosticState>()),
      m_renderGraph(std::make_unique<vk::RenderGraph>())
{
}

SceneRenderGraph::~SceneRenderGraph()
{
    Destroy();
}

uint64_t SceneRenderGraph::GetResidentBytes() const
{
    uint64_t bytes = m_renderGraph ? m_renderGraph->GetTransientResidentBytes() : 0;
    for (const auto &[key, history] : m_temporalHistories)
        bytes += history.residentBytes;
    return bytes;
}

// ============================================================================
// Initialization
// ============================================================================

bool SceneRenderGraph::Initialize(InxVkCoreModular *vkCore, SceneRenderTarget *sceneTarget,
                                  rhi::RenderViewKind viewKind, std::shared_ptr<rhi::RenderTexture> output,
                                  std::shared_ptr<const rhi::RenderTextureGeneration> generation)
{
    if (!vkCore || (!sceneTarget && !output)) {
        INXLOG_ERROR("SceneRenderGraph::Initialize: Invalid parameters");
        return false;
    }

    m_vkCore = vkCore;
    m_screenTarget = sceneTarget;
    if (output) {
        m_outputTexture = std::move(output);
        m_outputGeneration = generation ? std::move(generation) : m_outputTexture->Acquire();
        m_outputTarget = std::make_unique<SceneRenderTarget>(vkCore);
        m_outputTarget->BindAttachments(m_outputGeneration);
        sceneTarget = m_outputTarget.get();
    }
    m_sceneTarget = sceneTarget;
    m_width = sceneTarget->GetWidth();
    m_height = sceneTarget->GetHeight();
    ++m_resourceAccessRevision;

    m_renderView.id = rhi::AllocateRenderViewId();
    m_renderView.device = vkCore->GetDeviceContext().GetDeviceId();
    m_renderView.kind = viewKind;
    m_renderView.output = rhi::RenderOutputKind::OffscreenTexture;
    m_renderView.width = m_width;
    m_renderView.height = m_height;
    m_renderView.colorFormat = rhi::FromVkFormat(sceneTarget->GetColorFormat());
    m_renderView.depthFormat = rhi::FromVkFormat(sceneTarget->GetDepthFormat());
    m_renderView.samples = rhi::FromVkSampleCount(sceneTarget->GetMsaaSampleCount());
    m_renderView.revision = 1;

    m_renderGraph->Initialize(&vkCore->GetDeviceContext(), &vkCore->GetRetirementQueue(),
                              &vkCore->GetBackendContext().Queues());
    m_renderGraph->SetRenderView(m_renderView);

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
    if (!m_vkCore || !m_sceneTarget || !m_sceneTarget->IsReady())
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
    auto *vkCore = m_vkCore;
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
    for (auto &frame : m_perViewFrames) {
        frame.globals.buffer = rhiDevice.CreateBuffer(globalsBufferDesc);
        frame.cameraMatrix = rhiDevice.CreateBuffer(cameraBufferDesc);
        frame.editorOverlayCameraMatrix = rhiDevice.CreateBuffer(cameraBufferDesc);
        if (!frame.globals.buffer.IsValid() || !frame.cameraMatrix.IsValid() ||
            !frame.editorOverlayCameraMatrix.IsValid()) {
            INXLOG_ERROR("SceneRenderGraph: failed to allocate camera-local matrix UBO");
            return false;
        }
    }
    for (auto &frame : m_perViewFrames) {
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
        auto &frame = m_perViewFrames[i];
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

    const auto depthResolveSupport = vkCore->GetDeviceContext().GetCapabilities().CheckFormat(
        rhi::PixelFormat::R32SFloat, rhi::FormatFeature::Sampled | rhi::FormatFeature::Storage);
    if (depthResolveSupport.IsSupported()) {
        m_sceneDepthResolver.Initialize(vkCore->GetSceneDepthResolveProgram());
    } else {
        INXLOG_WARN("SceneRenderGraph: R32SFloat sampled-storage textures are unavailable; MSAA soft particles are "
                    "disabled on this adapter");
    }

    // These two fixed built-in programs belong to the device, not a camera.
    // Recreating a Scene/Game view must not compile the same shaders again.
    const auto lightGridProgram = vkCore->GetForwardPlusGridProgram();
    if (!m_forwardPlusGeometryGrid.Initialize(lightGridProgram, EngineConfig::kFrameSlotCapacity) ||
        !m_forwardPlusParticleGrid.Initialize(lightGridProgram, EngineConfig::kFrameSlotCapacity))
        return false;
    for (uint32_t frameIndex = 0; frameIndex < EngineConfig::kFrameSlotCapacity; ++frameIndex) {
        const auto &lights = m_cameraCanonicalLights.Frame(frameIndex);
        if (lights.buffer.IsValid()) {
            if (!m_forwardPlusGeometryGrid.PrepareFrame(frameIndex, m_width, m_height, lights.localCount,
                                                        CanonicalLightAffectsGeometry, lights.buffer) ||
                !m_forwardPlusParticleGrid.PrepareFrame(frameIndex, m_width, m_height, lights.localCount,
                                                        CanonicalLightAffectsParticles, lights.buffer))
                return false;
        }
    }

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
            m_outputTarget = std::make_unique<SceneRenderTarget>(m_vkCore);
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
        m_viewport.Prepare(m_vkCore->GetDeviceContext().GetRhiDevice(),
                           "camera-viewport/" + std::to_string(m_renderView.id), output->GetAttachments(), view.rect);
    const auto generation = m_viewport.Work() ? m_viewport.Work()->Acquire() : nullptr;
    if (changed || generation != m_viewportGeneration) {
        m_sceneTarget = nullptr;
        m_viewportGeneration = generation;
        if (generation) {
            if (!m_viewportWorkTarget)
                m_viewportWorkTarget = std::make_unique<SceneRenderTarget>(m_vkCore);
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
    const auto &device = m_vkCore->GetDeviceContext().GetRhiDevice();
    const auto addWrite = [&](const rhi::TextureResource *attachment, bool expected) {
        if (!attachment)
            return false;
        const bool writes =
            m_graphBuilt ? m_renderGraph->HasLiveWriteToImage(device.Resolve(attachment->GetTexture())) : expected;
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
    const auto &executionOrder = m_renderGraph->GetExecutionOrder();
    const auto hasLiveAuthorPass = [&](const auto &matches) {
        return std::any_of(executionOrder.begin(), executionOrder.end(), [&](uint32_t passId) {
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

bool SceneRenderGraph::HasPendingBufferInputs(bool forStep) const
{
    // SubmitCulling records readiness for this view's exact geometry. The
    // revision is only a ready marker here; another view changing its bindings
    // must not withhold this view. Retry the retained plan after uploads finish
    // rather than publishing a clear-only image as the completed World frame.
    return !m_pendingFullscreenPipelines.empty() || m_particlePipelinesPending || m_worldRayPending ||
           (m_hasCachedDrawCalls && m_cachedObjectBufferRevision == 0) || HasPendingResultInputs(forStep);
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
    const auto &order = m_renderGraph->GetExecutionOrder();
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
            for (const auto &use : dispatch.buffers)
                if (use.Reads())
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
    const bool compatible = previous && next && previous->width == next->width && previous->height == next->height &&
                            previous->description.colorFormat == next->description.colorFormat &&
                            previous->description.depthFormat == next->description.depthFormat &&
                            previous->description.samples == next->description.samples &&
                            previous->description.sampledDepth == next->description.sampledDepth;
    if (!compatible) {
        InvalidateBeforeTargetReplacement();
        ReplaceSceneTarget(target);
        return;
    }
    m_renderGraph->RebindRenderTextureGeneration(previous, next);
    m_viewport.RebindOutput(next);
    m_screenTarget = target;
    if (!m_viewportGeneration)
        m_sceneTarget = target;
    if (m_graphBuilt) {
        const auto color = m_importedResolveTarget.IsValid() ? m_importedResolveTarget : m_importedColorTarget;
        m_renderView.color = m_renderGraph->ResolveRhiTextureView(color);
        m_renderView.depth = m_renderGraph->ResolveRhiTextureView(m_importedDepthTarget);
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
        m_renderView.colorFormat == rhi::FromVkFormat(sceneTarget->GetColorFormat()) &&
        m_renderView.samples == rhi::FromVkSampleCount(sceneTarget->GetMsaaSampleCount()) && HasOutputTexture())
        return;

    m_sceneTarget = sceneTarget;
    ++m_resourceAccessRevision;
    m_width = sceneTarget->GetWidth();
    m_height = sceneTarget->GetHeight();
    m_renderView.width = m_width;
    m_renderView.height = m_height;
    m_renderView.colorFormat = rhi::FromVkFormat(sceneTarget->GetColorFormat());
    m_renderView.depthFormat = rhi::FromVkFormat(sceneTarget->GetDepthFormat());
    m_renderView.samples = rhi::FromVkSampleCount(sceneTarget->GetMsaaSampleCount());
    ++m_renderView.revision;
    if (m_renderGraph)
        m_renderGraph->SetRenderView(m_renderView);
    m_graphBuilt = false;
    m_needsRebuild = true;
    m_needsCompile = true;
    m_importedColorTarget = {};
    m_importedResolveTarget = {};
    m_importedDepthTarget = {};
    m_temporalHistories.clear();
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
    for (auto &[key, history] : m_temporalHistories) {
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
    for (const auto &frame : m_perViewFrames)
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
        if (m_vkCore) {
            m_vkCore->GetRetirementQueue().Retire([culler = std::move(culler)]() mutable { culler.reset(); });
            return;
        }
        culler.reset();
    };
    const auto retireSorter = [this](std::shared_ptr<particle::ParticleGpuSorter> sorter) {
        if (!sorter)
            return;
        if (m_vkCore) {
            m_vkCore->GetRetirementQueue().Retire([sorter = std::move(sorter)]() mutable { sorter.reset(); });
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
    m_needsRebuild = true;
    m_graphBuilt = false;
}

void SceneRenderGraph::RetireImportedTextureAssets()
{
    if (m_graphTexturePublications.empty())
        return;
    if (!m_vkCore) {
        m_graphTexturePublications.clear();
        return;
    }
    auto retired = std::move(m_graphTexturePublications);
    m_vkCore->GetRetirementQueue().Retire([retired = std::move(retired)]() mutable { retired.clear(); });
}

void SceneRenderGraph::RetireWorkInstances()
{
    const bool published = m_graphBuffersPublished;
    m_graphBuffersPublished = false;
    if (published)
        RetireComputeBufferBindings();
    else
        m_computeBufferReads.clear();
    auto retired = std::exchange(m_graphWork, {});
    if (published && m_vkCore && (!retired.instances.empty() || !retired.buffers.empty()))
        m_vkCore->GetRetirementQueue().Retire([retired = std::move(retired)]() mutable { retired = {}; });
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

bool SceneRenderGraph::BindGraphWorkReads(RenderGraphWorkStorage &storage)
{
    if (storage.instances.empty())
        return true;
    auto publications = WorldRayGraphReadPublications(m_pythonGraphDesc, m_worldRayBuffers, m_worldRayMaterial);
    const auto used = CollectGraphWorkTextures(m_pythonGraphDesc, storage, m_liveGraphWork);
    storage.usesTemporalTextures = false;
    for (const auto &description : m_pythonGraphDesc.textures) {
        const auto &name = description.name;
        if (!used.count(name) || description.IsWorldRayPage())
            continue;
        if (description.IsTemporalHistory()) {
            PublishGraphWorkHistoryTexture(publications, description, m_temporalHistories.at(description.temporalKey));
            storage.usesTemporalTextures = true;
        } else if (const auto transient = m_graphWorkTransientTextures.find(name);
            transient != m_graphWorkTransientTextures.end()) {
            const auto texture = m_renderGraph->AcquireSampledTransientTexture(transient->second);
            publications.textures.emplace(name, rhi::ComputeGraphReads::Texture{
                                                   texture->view, texture->sampler, texture, texture->format,
                                                   texture->samples, texture->storage, texture->extent});
        } else if (const auto imported = m_importedTextureBindings.find(name);
                   imported != m_importedTextureBindings.end()) {
            const auto &texture = imported->second;
            rhi::TextureDesc allocation;
            const auto &device = m_vkCore->GetDeviceContext().GetRhiDevice();
            const bool described = device.GetTextureDesc(texture.texture, allocation);
            const bool storage = described && rhi::HasTextureUsage(allocation.usage, rhi::TextureUsageFlags::Storage);
            const auto extent = described ? std::array{allocation.width, allocation.height,
                                                       description.isVolume ? allocation.depthOrLayers : 1u}
                                          : std::array<uint32_t, 3>{};
            publications.textures.emplace(
                name, rhi::ComputeGraphReads::Texture{texture.view, texture.sampler, texture.owner, texture.format,
                                                      static_cast<rhi::SampleCount>(description.samples), storage, extent});
        }
    }
    return BindRenderGraphWorkReads(m_pythonGraphDesc, storage, publications, m_liveGraphWork);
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
        rhi::ComputeHost current(m_vkCore->GetDeviceContext().GetRhiDevice(), m_vkCore->PrepareComputeQueue());
        auto storage = PrepareRenderGraphWork(current, m_pythonGraphDesc, m_graphWork);
        if (!storage) {
            m_graphStorageDeferred = true;
            return false;
        }
        if (!m_needsRebuild && !BindGraphWorkReads(*storage)) {
            m_graphStorageDeferred = true;
            return false;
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
    return retained.empty() || m_vkCore->GetDeviceContext().GetRhiDevice().CanRetainGraphBuffers(retained);
}

bool SceneRenderGraph::AdmitGraphEvents(const GraphEventInterests &interests)
{
    if (!m_graphBuilt || !m_pendingFullscreenPipelines.empty() || m_particlePipelinesPending)
        return false;
    m_graphStorageDeferred = !CanRetainEventBuffers(interests);
    if (m_graphStorageDeferred && !m_graphBuffersPublished) {
        // Unrecorded buffers do not need to wait for GPU retirement.
        m_renderGraph->Reset();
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
    m_forwardPlusGeometryGrid.Shutdown();
    m_forwardPlusParticleGrid.Shutdown();
    if (m_vkCore) {
        auto &rhiDevice = m_vkCore->GetDeviceContext().GetRhiDevice();
        auto &descriptorManager = rhiDevice.GetDescriptorManager();
        for (auto &frame : m_perViewFrames) {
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
    m_environmentPanorama.reset();
    m_environmentPanoramaView.reset();
    m_environmentPanoramaPending = false;
    m_cameraCanonicalLights.Shutdown();
}

void SceneRenderGraph::Destroy()
{
    m_graphResults.Cancel("render view was destroyed");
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
    m_temporalHistories.clear();
    if (m_vkCore)
        m_vkCore->DestroyShadowCameraResources(m_shadowCameraResourceId);
    m_shadowCameraResourceId = 0;
    m_parameterBlocks.clear();
    m_submittedParameterBlocks.clear();
    ++m_parameterBlockGeneration;
    m_submittedParameterBlockGeneration = m_parameterBlockGeneration;

    if (m_renderGraph) {
        m_renderGraph->Destroy();
    }
    m_pendingFullscreenPipelines.clear();
    m_particlePipelinePasses.clear();
    m_particlePipelinesPending = false;
    m_fullscreenPassPipelines.clear();
    m_importedColorTarget = {};
    m_importedDepthTarget = {};
    m_outlineRenderer = nullptr;
    m_outlinePassesEnabled = false;
    m_outlinePipelineFailureReported = false;
    m_graphBuilt = false;
    m_vkCore = nullptr;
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
    if (!m_vkCore || !m_particleDrawRegistry || graphInstanceId == 0) {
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

void SceneRenderGraph::RecordParticleViewDiagnostics(VkCommandBuffer commandBuffer)
{
    if (m_pendingParticleViewDiagnostics.empty() || !m_vkCore || !m_particleDrawRegistry ||
        commandBuffer == VK_NULL_HANDLE) {
        return;
    }

    auto requests = std::move(m_pendingParticleViewDiagnostics);
    m_pendingParticleViewDiagnostics.clear();
    auto &device = m_vkCore->GetDeviceContext().GetRhiDevice();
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
        m_vkCore->GetRetirementQueue().Retire([state, readback, captures = std::move(captures), request,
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

VkDescriptorSet SceneRenderGraph::GetPerViewDescriptorSet() const
{
    if (!m_vkCore)
        return VK_NULL_HANDLE;
    uint32_t frameIdx = m_vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
    return m_perViewFrames[frameIdx].GeometrySet();
}

rhi::BindGroupHandle SceneRenderGraph::GetPerViewBindGroup() const
{
    if (!m_vkCore)
        return {};
    const uint32_t frameIndex = m_vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
    return m_perViewFrames[frameIndex].geometryGroup;
}

ShaderViewBindings SceneRenderGraph::GetPerViewBindings() const
{
    const uint32_t frameIndex = m_vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
    const auto &frame = m_perViewFrames[frameIndex];
    return {m_perViewLayout, frame.geometryGroup, frame.globals.buffer};
}

rhi::BindGroupHandle SceneRenderGraph::GetEditorOverlayBindGroup() const
{
    if (!m_vkCore)
        return {};
    const uint32_t frameIndex = m_vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
    return m_perViewFrames[frameIndex].editorOverlayGroup;
}

vk::ViewGlobalsBinding &SceneRenderGraph::GetViewGlobalsBinding()
{
    return m_perViewFrames[m_vkCore->GetCurrentFrameSlot()].globals;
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
        const bool sameSceneAndEpoch =
            m_cachedCameraView.worldId == camera.worldId &&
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
    if (!m_vkCore || !m_cachedCameraView.valid || !EnsureViewGpuResources())
        return false;
    const uint32_t frameIndex = m_vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
    auto &frame = m_perViewFrames[frameIndex];
    if (!frame.cameraMatrix.IsValid())
        return false;

    const auto previous =
        previousViewProj ? *previousViewProj : (m_cameraHistoryValid ? m_previousViewProj : proj * view);
    const auto camera =
        BuildViewCameraUniform(view, proj, previous, m_cachedCameraView.nearClip, m_cachedCameraView.farClip);
    auto &rhiDevice = m_vkCore->GetDeviceContext().GetRhiDevice();
    const auto &frameGlobals = m_vkCore->GetStagedGlobals();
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
        overlayCamera.previousViewProj = overlayCamera.proj * view;
        overlayCamera.inverseViewProj = glm::inverse(overlayCamera.proj * view);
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
    m_viewLighting.Prepare(source, view, shadowResolution, {m_cachedRenderers.DrawCalls()});
}

bool SceneRenderGraph::UploadCameraLighting()
{
    const uint32_t frameIndex = m_vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
    auto &frame = m_perViewFrames[frameIndex];
    const auto *source = m_viewLighting.Source();
    const auto *panorama = source && source->environmentPanorama ? &*source->environmentPanorama : nullptr;
    if (panorama ? m_environmentPanorama != *panorama : m_environmentPanorama.has_value()) {
        m_environmentPanorama = panorama ? std::optional{*panorama} : std::nullopt;
        m_environmentPanoramaView.reset();
        m_environmentPanoramaPending = panorama != nullptr;
    }
    if (m_environmentPanoramaPending) {
        auto resolved = m_vkCore->ResolveTextureForGraph(panorama->textureGuid, false);
        m_environmentPanoramaPending = resolved.status == TextureResolveStatus::Pending;
        if (resolved.status == TextureResolveStatus::Ready &&
            resolved.contentGeneration == panorama->contentGeneration) {
            m_environmentPanoramaView = std::move(resolved.binding.gpuView);
            // The authored environment can become resident after the first draw.
            InvalidateTemporalHistory();
        }
    }
    if (frame.lightingRevision == m_viewLighting.Revision() && frame.environmentPanorama == m_environmentPanoramaView)
        return true;
    auto &rhiDevice = m_vkCore->GetDeviceContext().GetRhiDevice();
    ShaderLightingUBO lighting = m_viewLighting.Lights().GetShaderLightingUBO();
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
    if (hasSurfaceInput && m_graphBuilt && !m_needsRebuild && m_worldSurfaceHandle.IsValid() && records) {
        auto next = records->Acquire(m_vkCore->GetDeviceContext().GetRhiDevice());
        rebound = m_renderGraph->RebindImportedBuffers(
            {{m_worldSurfaceHandle, next->GetBuffer(), rhi::QueueRole::Graphics, false}});
        if (rebound)
            m_worldSurfaceBuffer = std::move(next);
    }
    m_worldSurfaceRecords = std::move(records);
    m_needsRebuild |= hasSurfaceInput && !rebound;
}

void SceneRenderGraph::SetWorldRayGeometry(const std::shared_ptr<const RenderWorldFrame> &world)
{
    if (!world)
        throw std::logic_error("World ray geometry requires an acquired RenderWorld");
    auto binding = m_vkCore->GetWorldRayGeometry().Acquire(world, m_worldRayPublication);
    // Keep the already selected Game World admission pending until its own
    // geometry settles. Accepting a placeholder would consume the source.
    m_worldRayPending = binding.pending;
    if (m_worldRayLitProgram) {
        const auto *assets = AssetRegistry::Instance().GetAssetDatabase();
        auto materials = m_vkCore->GetWorldRayMaterials().Acquire(
            world, m_worldRayLitProgram, assets ? assets->GetQueryGeneration() : 0, m_worldRayMaterialRequest);
        m_worldRayPending |= materials.pending;
        if (m_worldRayMaterial != materials.value) {
            if (materials.pending) {
                m_graphBuilt = false;
                RetireImportedTextureAssets();
            }
            m_worldRayMaterial = std::move(materials.value);
            m_needsRebuild = true;
        }
    }
    if (binding.pending)
        return;
    if (m_worldRayMaterial && !m_worldRayPending) {
        const auto change = m_rayHistoryWorld.Update(*world, binding, m_worldRayMaterial);
        raytracing::InvalidateRayHistories(m_temporalHistories, change);
    }
    auto next = std::array{std::move(binding.buffer), std::move(binding.meshes)};
    if (next == m_worldRayBuffers)
        return;
    bool rebound = false;
    if (m_graphBuilt && !m_needsRebuild) {
        std::vector<vk::RenderGraph::ImportedBufferBinding> replacements;
        for (size_t i = 0; i < next.size(); ++i)
            if (next[i] != m_worldRayBuffers[i] && m_worldRayHandles[i].IsValid())
                replacements.push_back({m_worldRayHandles[i], next[i]->GetBuffer(), rhi::QueueRole::Graphics, false});
        rebound = replacements.empty() || m_renderGraph->RebindImportedBuffers(replacements);
    }
    m_worldRayBuffers = std::move(next);
    if (rebound && !m_graphWork.passInstances.empty()) {
        auto retired = std::move(m_graphWork.passInstances);
        rebound = BindGraphWorkReads(m_graphWork);
        m_vkCore->GetRetirementQueue().Retire([retired = std::move(retired)]() mutable { retired.clear(); });
    }
    m_needsRebuild |= !rebound;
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

bool SceneRenderGraph::PrepareScreenUIPipelines(bool authoring)
{
    if (!m_graphBuilt || !m_screenUIRenderer)
        return true;
    const bool willDraw = m_screenUIOutput && m_renderView.kind == rhi::RenderViewKind::Game;
    const bool warm = authoring && m_screenUIRenderer->HasAuthoringScreenMaterials();
    if (!willDraw && !warm)
        return true;
    bool ready = true;
    for (const auto &pass : m_pythonGraphDesc.passes) {
        const auto *command = pass.PrimaryCommand();
        if (!command || command->type != GraphCommandType::DrawScreenUI)
            continue;
        const auto descriptor = m_pythonMaterialPasses.find(pass.name);
        if (descriptor == m_pythonMaterialPasses.end())
            continue;
        const auto contract = m_renderGraph->GetPassRenderingContract(pass.name);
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
            const auto contract = m_renderGraph->GetPassRenderingContract(pass.name);
            if (programPass == m_pythonMaterialPasses.end() || !contract.found || contract.culled)
                continue;
            const bool singleSample = contract.attachments.samples == rhi::SampleCount::One;
            const bool hasSoftDepth = contract.depthReadOnly && (singleSample || m_sceneDepthResolver.IsValid());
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

    auto &device = m_vkCore->GetDeviceContext().GetRhiDevice();
    const rhi::GraphicsPipelinePreparer prepare = [&device](const auto &descriptor) {
        return device.PrepareGraphicsPipeline(descriptor);
    };
    bool ready = true;
    for (const auto passId : m_renderGraph->GetExecutionOrder()) {
        const auto entry = m_particlePipelinePasses.find(passId);
        if (entry == m_particlePipelinePasses.end())
            continue;
        const auto &pass = entry->second;
        for (const auto &[layer, renderer] : pass.outputs) {
            if (pass.shadow || (layer & m_cachedCameraView.cullingMask) != 0)
                ready &=
                    renderer->PrepareDrawPipeline(pass.descriptor, m_perViewLayout, pass.sceneDepthIsDepth, prepare);
        }
    }
    return ready;
}

void SceneRenderGraph::EnsureGraphBuilt()
{
    if (m_hasPythonGraph && (!m_pythonGraphValid || m_rejectedFullscreenSourceRevision.has_value())) {
        m_graphBuilt = false;
        return;
    }
    if (!m_sceneTarget || !m_sceneTarget->IsReady() || !m_renderGraph) {
        return;
    }
    if (m_hasPythonGraph) {
        // The target is resized by the view owner before this graph can use
        // its new sample count. Wait for the actual attachment contract.
        const int samples = static_cast<int>(m_sceneTarget->GetMsaaSampleCount());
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
            m_rejectedFullscreenSourceRevision = m_pythonGraphSourceRevision;
            m_graphBuilt = false;
            return;
        }
    }
    if (m_worldRayPending)
        return;
    if (m_worldRayLitProgram && !m_worldRayMaterial) {
        m_graphBuilt = false;
        return;
    }

    // Only views entering actual preparation allocate GPU resources. Keep the
    // staged lighting current even when a later rebuild waits on an asset.
    if (!EnsureViewGpuResources() || !UploadCameraLighting()) {
        m_graphBuilt = false;
        m_needsRebuild = true;
        return;
    }

    const auto &shadowFrame = m_viewLighting.Lights().GetShadowFrame();
    if (!shadowFrame.views.empty()) {
        // Readiness belongs to the demanded subset, matching selective
        // KeepGeometryResident ownership. Mesh identity alone cannot prove it:
        // moving lights/objects and changing cast flags can admit new casters.
        // A full-world visible submission already prepared and owns every
        // possible shadow input. Its current ready revision proves residency
        // even when poses or light frusta changed; no broader pinning is needed.
        const bool preparedByVisible =
            m_shadowSourcePreparedByVisible && HasReadyObjectBindings(m_vkCore->GetObjectBufferRevision());
        const bool resident =
            preparedByVisible ||
            (m_cachedShadowMeshIdentity != 0 && m_cachedShadowSourceRevision != 0 &&
             m_preparedShadowMeshIdentity == m_cachedShadowMeshIdentity &&
             m_preparedShadowSourceRevision == m_cachedShadowSourceRevision &&
             m_preparedShadowBufferRevision == m_vkCore->GetObjectBufferRevision() &&
             m_preparedShadowViews.size() == shadowFrame.views.size() &&
             std::equal(m_preparedShadowViews.begin(), m_preparedShadowViews.end(), shadowFrame.views.begin(),
                        [](const auto &prepared, const auto &view) {
                            return prepared.cullingMask == view.cullingMask &&
                                   prepared.directional ==
                                       (view.type == lighting::ShadowViewType::DirectionalCascade) &&
                                   std::memcmp(&prepared.viewProjection, &view.viewProjection, sizeof(glm::mat4)) == 0;
                        }));
        if (!resident) {
            bool ready = true;
            const SceneShadowMeshDemand demand(shadowFrame);
            for (const auto &draw : GetCachedShadowDrawCalls())
                if (draw.meshVertices && draw.meshIndices && demand.Includes(draw))
                    ready &= m_vkCore->PrepareObjectBuffers(draw);
            m_preparedShadowMeshIdentity = ready ? m_cachedShadowMeshIdentity : 0;
            m_preparedShadowSourceRevision = ready ? m_cachedShadowSourceRevision : 0;
            m_preparedShadowBufferRevision = m_vkCore->GetObjectBufferRevision();
            m_preparedShadowViews.clear();
            if (ready && m_preparedShadowMeshIdentity != 0 && m_preparedShadowSourceRevision != 0)
                for (const auto &view : shadowFrame.views)
                    m_preparedShadowViews.push_back({view.viewProjection, view.cullingMask,
                                                     view.type == lighting::ShadowViewType::DirectionalCascade});
        }
    }

    // Culling is submitted after the Python graph. Discover runtime material
    // inputs here, before graph compilation and cross-camera scheduling.
    RefreshMaterialTextureReads();
    PrepareMeshVisibility();
    if (m_bufferProofClearFlags != m_cameraClearFlags && RequiresGraphBufferProof(m_pythonGraphDesc))
        m_needsRebuild = true;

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
    if (worldUIDepthSignature && m_vkCore) {
        std::optional<WorldUIDepthReplay> replay;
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
                INXLOG_ERROR("Selective World UI occlusion requires one cleared Forward scene-depth writer; "
                             "pass '",
                             pass.name, "' or camera depth-preservation policy cannot be replayed exactly");
                m_graphBuilt = false;
                m_needsRebuild = true;
                return;
            }
            // Every accepted stage shares the one scene-depth producer. Keep
            // its owned command for material checks, independent of its name.
            if (!replay)
                replay = std::move(candidate);
        }
        const GraphCommandDesc *opaqueCommand = replay ? &replay->draw : nullptr;
        if (opaqueCommand && opaqueCommand->type == GraphCommandType::DrawRenderers) {
            for (const auto &draw : GetCachedDrawCalls()) {
                if (!draw.frustumVisible)
                    continue;
                const auto &material = m_vkCore->GetDrawMaterial(draw);
                if (!material || material->GetRenderQueue() < opaqueCommand->queueMin ||
                    material->GetRenderQueue() > opaqueCommand->queueMax)
                    continue;
                const auto &tag = material->GetPassTag();
                if (!opaqueCommand->passTag.empty() && !tag.empty() && tag != opaqueCommand->passTag)
                    continue;
                const auto &state = material->GetRenderState();
                if (!state.depthWriteEnable)
                    continue;
                const auto *committed = m_vkCore->ResolveMeshMaterial(material);
                const auto artifact = committed ? committed->shaderArtifact : nullptr;
                if (!state.depthTestEnable || state.stencilTestEnable || !artifact ||
                    !artifact->FindVariant(ShaderCompileTarget::Depth)) {
                    INXLOG_ERROR("Selective World UI occlusion cannot replay depth-writing material '",
                                 material->GetName(),
                                 "': it requires ordinary depth testing, no stencil test, and a Depth shader variant");
                    m_graphBuilt = false;
                    m_needsRebuild = true;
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
        if (revision != m_particleDrawRegistryRevision)
            m_needsRebuild = true;
    }

    // Update dimensions if changed
    if (m_width != m_sceneTarget->GetWidth() || m_height != m_sceneTarget->GetHeight()) {
        m_width = m_sceneTarget->GetWidth();
        m_height = m_sceneTarget->GetHeight();
        m_renderView.width = m_width;
        m_renderView.height = m_height;
        m_renderGraph->SetRenderView(m_renderView);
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
            auto resolved = m_vkCore->ResolveTextureForGraph(texture.assetGuid, texture.isVolume, false);
            if (resolved.status == TextureResolveStatus::Pending)
                allResolved = false;
            else
                assetTextures.push_back({&texture, std::move(resolved.binding.gpuView), resolved.contentGeneration});
        }
        return allResolved;
    };
    const bool rebuildBeforeLighting = m_needsRebuild;
    if (rebuildBeforeLighting) {
        if (!resolveAssetTextures())
            return;
        if (persistentImportsChanged && !ValidateRenderGraphDescription(m_pythonGraphDesc, m_renderView)) {
            m_graphBuilt = false;
            return;
        }
        RefreshForwardPlusParticleRequirement();
    }

    if (UsesForwardPlus() && !PrepareForwardPlusFrame()) {
        INXLOG_ERROR("SceneRenderGraph: Forward+ resources are unavailable for the current view");
        m_graphBuilt = false;
        return;
    }

    if (m_needsRebuild) {
        if (!rebuildBeforeLighting && !resolveAssetTextures()) {
            // Forward+ replaced a buffer used by the previous graph.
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
            m_rejectedFullscreenSourceRevision = m_pythonGraphSourceRevision;
            m_graphBuilt = false;
            return;
        }
        if (!m_graphBuilt)
            return;
        m_needsRebuild = false;
        m_needsCompile = true; // Need to compile after rebuild
    }

    if (m_graphBuilt && (m_needsCompile || m_graphWork.usesTemporalTextures)) {
        if (m_needsCompile) {
            if (!m_renderGraph->Compile()) {
                INXLOG_ERROR("SceneRenderGraph: Failed to compile render graph — disabling graph until next rebuild");
                m_graphBuilt = false;
                return;
            }
            CacheLiveAuthorPasses();
        }
        try {
            m_graphStorageDeferred = !BindGraphWorkReads(m_graphWork);
            if (m_graphStorageDeferred)
                return;
        } catch (const std::exception &error) {
            INXLOG_ERROR("Scene graph work preparation rejected: ", error.what());
            m_rejectedFullscreenSourceRevision = m_pythonGraphSourceRevision;
            m_graphBuilt = false;
            return;
        }
        if (m_needsCompile) {
            ++m_resourceAccessRevision;
            const vk::ResourceHandle displayTarget =
                m_importedResolveTarget.IsValid() ? m_importedResolveTarget : m_importedColorTarget;
            m_renderView.color = m_renderGraph->ResolveRhiTextureView(displayTarget);
            m_renderView.depth = m_renderGraph->ResolveRhiTextureView(m_importedDepthTarget);
            m_needsCompile = false;
        }
    }

    if (m_graphBuilt) {
        try {
            m_particlePipelinesPending = !PrepareParticlePipelines();
            const auto pending =
                std::remove_if(m_pendingFullscreenPipelines.begin(), m_pendingFullscreenPipelines.end(),
                               [](const auto &pipeline) { return pipeline->TryPublish(); });
            m_pendingFullscreenPipelines.erase(pending, m_pendingFullscreenPipelines.end());
        } catch (const std::exception &error) {
            INXLOG_ERROR("Scene graphics pipeline preparation rejected: ", error.what());
            m_pendingFullscreenPipelines.clear();
            m_particlePipelinesPending = false;
            m_rejectedFullscreenSourceRevision = m_pythonGraphSourceRevision;
            m_graphBuilt = false;
            return;
        }
        if (!m_pendingFullscreenPipelines.empty() || m_particlePipelinesPending)
            return;
    }

    if (m_graphBuilt && m_outlinePassesEnabled) {
        const auto maskContract = m_renderGraph->GetPassRenderingContract("__EditorOutlineMask");
        const auto compositeContract = m_renderGraph->GetPassRenderingContract("__EditorOutlineComposite");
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

    if (m_graphBuilt)
        RefreshPerViewShadowDescriptor();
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

bool SceneRenderGraph::PrepareForwardPlusFrame()
{
    if (!m_vkCore || !m_forwardPlusGeometryGrid.IsValid() ||
        (m_forwardPlusParticlesRequired && !m_forwardPlusParticleGrid.IsValid()))
        return false;
    const uint32_t frameIndex = m_vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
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
    if (frame.headers != previousHeaders || frame.lightMasks != previousMasks)
        m_needsRebuild = true;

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
        }
    }

    RetireForwardPlusResources();
    auto &viewFrame = m_perViewFrames[frameIndex];
    const VkDescriptorSet descriptorSet = viewFrame.GeometrySet();
    if (descriptorSet == VK_NULL_HANDLE)
        return false;
    auto &rhiDevice = m_vkCore->GetDeviceContext().GetRhiDevice();
    const PerViewBufferBindingState geometryBindings{rhiDevice.Resolve(lights.buffer),
                                                     rhiDevice.Resolve(frame.headers),
                                                     rhiDevice.Resolve(frame.lightMasks),
                                                     rhiDevice.Resolve(viewFrame.lighting),
                                                     lights.dataBytes,
                                                     frame.config.headerBytes,
                                                     frame.config.maskBytes,
                                                     true};
    auto bindingsDiffer = [](const PerViewBufferBindingState &left, const PerViewBufferBindingState &right) {
        return !left.initialized || left.canonicalLights != right.canonicalLights ||
               left.tileHeaders != right.tileHeaders || left.tileLightMasks != right.tileLightMasks ||
               left.lighting != right.lighting || left.canonicalBytes != right.canonicalBytes ||
               left.tileHeaderBytes != right.tileHeaderBytes || left.tileLightMaskBytes != right.tileLightMaskBytes;
    };
    const bool geometryBindingsDirty = bindingsDiffer(viewFrame.geometryBindings, geometryBindings);
    bool particleBindingsDirty = false;
    PerViewBufferBindingState particleBindings{};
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
        m_vkCore->UpdatePerViewForwardPlusBuffers(descriptorSet, lights.buffer, lights.dataBytes, frame.headers,
                                                  frame.config.headerBytes, frame.lightMasks, frame.config.maskBytes,
                                                  viewFrame.lighting, sizeof(ShaderLightingUBO));
        m_vkCore->UpdatePerViewForwardPlusBuffers(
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
            m_vkCore->UpdatePerViewForwardPlusBuffers(viewFrame.ParticleSet(), lights.buffer, lights.dataBytes,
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
    if (retired.empty() || !m_vkCore)
        return;
    rhi::Device *device = &m_vkCore->GetDeviceContext().GetRhiDevice();
    m_vkCore->GetRetirementQueue().Retire([device, retired = std::move(retired)]() mutable {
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
    if (!IsGraphBuilt() || !m_sceneTarget || !m_sceneTarget->IsReady() || !m_renderGraph) {
        return false;
    }
    if (!m_graphBuffersPublished)
        PublishGraphBuffers();

    if (m_meshVisibility)
        m_meshVisibility->submittedBatches.clear();
    m_motionHistory.BeginFrame();
    if (m_importedColorTarget.IsValid()) {
        if (m_sceneTarget->IsMsaaEnabled()) {
            m_renderGraph->SetResourceInitialState(m_importedColorTarget, rhi::TextureLayout::ColorAttachment,
                                                   rhi::Access::ColorWrite, rhi::PipelineStage::ColorOutput);
        } else {
            m_renderGraph->SetResourceInitialState(m_importedColorTarget, rhi::TextureLayout::ShaderReadOnly,
                                                   rhi::Access::ShaderRead, rhi::RenderTextureSampleStages);
        }
    }

    if (m_importedResolveTarget.IsValid()) {
        m_renderGraph->SetResourceInitialState(m_importedResolveTarget, rhi::TextureLayout::ShaderReadOnly,
                                               rhi::Access::ShaderRead, rhi::RenderTextureSampleStages);
    }

    if (m_importedDepthTarget.IsValid()) {
        const auto attachments = m_sceneTarget->GetAttachments();
        const bool sampled = attachments && attachments->description.sampledDepth &&
                             attachments->description.samples == rhi::SampleCount::One;
        m_renderGraph->SetResourceInitialState(
            m_importedDepthTarget,
            sampled ? rhi::TextureLayout::DepthStencilReadOnly : rhi::TextureLayout::DepthStencilAttachment,
            sampled ? rhi::Access::ShaderRead : rhi::Access::DepthRead | rhi::Access::DepthWrite,
            sampled ? rhi::RenderTextureSampleStages : rhi::PipelineStage::EarlyDepth | rhi::PipelineStage::LateDepth);
    }

    RefreshShadowAtlasUpdateState();

    BindTemporalHistoryResources();

    if (m_hasCameraClearOverride && !m_mainClearPassName.empty()) {
        if (m_cameraClearFlags == CameraClearFlags::SolidColor) {
            m_renderGraph->UpdatePassClearColor(m_mainClearPassName, m_cameraBgColor.r, m_cameraBgColor.g,
                                                m_cameraBgColor.b, m_cameraBgColor.a);
        }
    }

    m_prevClearStateValid = true;
    m_prevCameraClearFlags = m_cameraClearFlags;
    m_prevCameraBgColor = m_cameraBgColor;

    m_fullscreenRenderer.ResetPool();
    auto &sunMaskGroups = m_perViewFrames[m_vkCore->GetCurrentFrameSlot()].sunMaskGroups;
    for (const auto &binding : sunMaskGroups)
        m_vkCore->GetDeviceContext().GetRhiDevice().Release(binding.group);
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
    if (m_vkCore) {
        HashShadowValue(hash, m_vkCore->GetObjectBufferRevision());
        const uint64_t materialGeneration = m_vkCore->GetMaterialPipelineManager().GetPublicationGeneration();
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

void SceneRenderGraph::CommitShadowAtlasUpdate()
{
    m_committedShadowContentSignature = m_pendingShadowContentSignature;
    m_shadowAtlasValid = true;
    m_shadowAtlasUpdateRequired = false;
}

bool SceneRenderGraph::CompleteSubmissionExecution(VkCommandBuffer commandBuffer)
{
    if (!m_graphBuilt || !m_renderGraph || commandBuffer == VK_NULL_HANDLE)
        return false;

    RecordParticleViewDiagnostics(commandBuffer);
    return true;
}

void SceneRenderGraph::CommitSubmissionExecution()
{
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
    if (!m_vkCore) {
        return;
    }

    VkDescriptorSet graphShadowDesc = GetPerViewDescriptorSet();
    const uint32_t frameIndex = m_vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
    auto &viewFrame = m_perViewFrames[frameIndex];
    VkDescriptorSet particleShadowDesc = viewFrame.ParticleSet();
    if (graphShadowDesc == VK_NULL_HANDLE || particleShadowDesc == VK_NULL_HANDLE) {
        return;
    }

    if (!m_shadowMapInputHandle.IsValid()) {
        if (!viewFrame.shadowBinding.usesDefaultTexture) {
            m_vkCore->ClearPerViewShadowMap(graphShadowDesc);
            m_vkCore->ClearPerViewShadowMap(particleShadowDesc);
            m_vkCore->ClearPerViewShadowMap(viewFrame.EditorOverlaySet());
            auto &device = m_vkCore->GetDeviceContext().GetRhiDevice();
            auto &defaults = m_vkCore->GetMaterialPipelineManager().GetDescriptorManager();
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
    VkImageView view = m_renderGraph->ResolveTextureView(m_shadowMapInputHandle);
    VkSampler shadowSampler = m_vkCore->GetShadowDepthSampler();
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
    m_vkCore->UpdatePerViewShadowMap(graphShadowDesc, view, shadowSampler, imageLayout);
    m_vkCore->UpdatePerViewShadowMap(particleShadowDesc, view, shadowSampler, imageLayout);
    m_vkCore->UpdatePerViewShadowMap(viewFrame.EditorOverlaySet(), view, shadowSampler, imageLayout);
    auto &device = m_vkCore->GetDeviceContext().GetRhiDevice();
    auto &images = viewFrame.fullscreenBindings.textures;
    device.Release(images[0].texture);
    device.Release(images[6].sampler);
    images[0] = {0, rhi::BindingType::SampledTexture, device.RegisterTextureView(view), {}, true};
    images[6] = {6, rhi::BindingType::Sampler, {}, device.RegisterSampler(shadowSampler)};
    viewFrame.shadowBinding = {view, shadowSampler, imageLayout, false};
}

rhi::BindGroupHandle SceneRenderGraph::GetSunMaskViewGroup(rhi::TextureViewHandle mask, bool particles)
{
    const uint32_t frameIndex = m_vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
    auto &frame = m_perViewFrames[frameIndex];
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
    const auto binding = m_vkCore->GetDeviceContext().GetRhiDevice().CreateBindGroup(group);
    if (!binding.IsValid())
        throw std::runtime_error("Could not bind the pass's screen-space sun shadow mask");
    frame.sunMaskGroups.push_back({mask, particles, binding});
    return binding;
}

void SceneRenderGraph::InvalidatePerViewShadowBindings() noexcept
{
    for (auto &frame : m_perViewFrames)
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
    if (m_worldRayRequested) {
        result += "World Ray Pending: " + std::string(m_worldRayPending ? "Yes" : "No") + "\n";
        result += "World Ray Geometry: " + std::string(m_worldRayBuffers[0] ? "Ready" : "Unavailable") + "\n";
        result += "World Ray Materials: " + std::string(m_worldRayMaterial ? "Ready" : "Unavailable") + "\n";
    }
    if (m_hasPythonGraph) {
        result += "Passes (" + std::to_string(m_pythonGraphDesc.passes.size()) + "):\n";
        for (const auto &pass : m_pythonGraphDesc.passes) {
            result += "  " + pass.name + "\n";
        }
        if (m_vkCore && m_pythonGraphValid) {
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
                              std::to_string(m_vkCore->GetShaderCodeFingerprint(shader, "fragment")) + "\n";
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

    if (!m_temporalHistories.empty()) {
        std::vector<std::string> temporalKeys;
        temporalKeys.reserve(m_temporalHistories.size());
        for (const auto &[key, history] : m_temporalHistories) {
            (void)history;
            temporalKeys.push_back(key);
        }
        std::sort(temporalKeys.begin(), temporalKeys.end());

        result += "Temporal histories (" + std::to_string(temporalKeys.size()) + "):\n";
        for (const auto &key : temporalKeys) {
            const auto &history = m_temporalHistories.at(key);
            result += "  " + key + " [" + std::to_string(history.width) + "x" + std::to_string(history.height) +
                      ", valid=" + (history.valid ? "Yes" : "No") + ", read=" + std::to_string(history.readIndex) +
                      ", write=" + std::to_string(history.readIndex ^ 1u) + "]\n";
        }
        result += "Temporal jitter: sample=" + std::to_string(m_temporalSampleIndex) + "/" +
                  std::to_string(kTemporalJitterSampleCount) + ", ndc=(" + std::to_string(m_temporalJitterNdc.x) +
                  ", " + std::to_string(m_temporalJitterNdc.y) + ")\n";
    }

    // Add underlying RenderGraph debug info
    if (m_renderGraph) {
        result += "\nUnderlying RenderGraph:\n";
        result += m_renderGraph->GetDebugString();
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
    if (!m_sceneTarget || !m_renderGraph) {
        return;
    }

    const auto generation = m_viewportGeneration ? m_viewportGeneration
                            : m_outputGeneration ? m_outputGeneration
                            : m_renderView.kind == rhi::RenderViewKind::Game && m_screenTarget
                                ? m_screenTarget->GetAttachments()
                                : nullptr;
    if (generation) {
        const auto attachments = m_renderGraph->ImportRenderTexture("CameraOutput", generation);
        m_importedColorTarget = attachments.color;
        m_importedDepthTarget = attachments.depth;
        m_importedResolveTarget = attachments.resolve;
        m_renderGraph->SetBackbuffer(m_importedColorTarget);
        if (m_viewportGeneration)
            ImportViewportDestination();
        return;
    }

    m_importedColorTarget = m_renderGraph->SetBackbuffer(
        m_sceneTarget->GetMsaaColorImage(), m_sceneTarget->GetMsaaColorImageView(), m_sceneTarget->GetColorFormat(),
        m_width, m_height, m_sceneTarget->GetMsaaSampleCount(), rhi::TextureLayout::Undefined);

    if (m_sceneTarget->IsMsaaEnabled()) {
        m_importedResolveTarget =
            m_renderGraph->ImportResolveTarget(m_sceneTarget->GetColorImage(), m_sceneTarget->GetColorImageView(),
                                               m_sceneTarget->GetColorFormat(), m_width, m_height);
    } else {
        m_importedResolveTarget = {}; // Clear — no separate resolve target needed
    }

    // Color and depth belong to the same persistent output. Importing the
    // target-owned depth image lets ordered camera graphs preserve or clear a
    // shared depth domain according to CameraClearFlags instead of allocating
    // a private depth image per graph.
    m_importedDepthTarget = m_renderGraph->ImportTexture(
        "SceneDepth", m_sceneTarget->GetDepthImage(), m_sceneTarget->GetDepthImageView(),
        m_sceneTarget->GetDepthFormat(), m_width, m_height, m_sceneTarget->GetMsaaSampleCount());
}

vk::ResourceHandle SceneRenderGraph::CopyViewportRegion(const std::string &name, vk::ResourceHandle source,
                                                        vk::ResourceHandle destination, rhi::TextureAspect aspect,
                                                        bool restore)
{
    vk::ResourceHandle written;
    m_renderGraph->AddTransferPass(name, [=, &written](vk::PassBuilder &builder) {
        builder.SetQueueRole(rhi::QueueRole::Graphics);
        builder.TransferRead(source);
        written = builder.TransferWrite(destination);
        builder.SetSideEffect();
        const auto target = written;
        return [=](vk::RenderContext &context) {
            rhi::TextureCopyRegion region;
            region.aspect = aspect == rhi::TextureAspect::Depth &&
                                    rhi::IsStencilFormat(m_viewport.Output()->description.depthFormat)
                                ? rhi::TextureAspect::DepthStencil
                                : aspect;
            region.width = m_viewport.Width();
            region.height = m_viewport.Height();
            if (restore) {
                region.sourceX = m_viewport.X();
                region.sourceY = m_viewport.Y();
            } else {
                region.destinationX = m_viewport.X();
                region.destinationY = m_viewport.Y();
            }
            context.GetTransferCommandEncoder().CopyTexture(context.GetTextureHandle(source),
                                                            context.GetTextureHandle(target), region);
        };
    });
    return written;
}

void SceneRenderGraph::ImportViewportDestination()
{
    const auto output = m_renderGraph->ImportRenderTexture("ViewportDestination", m_viewport.Output());
    m_viewportOutputRaster = output.color;
    m_viewportOutputColor = output.resolve.IsValid() ? output.resolve : output.color;
    m_viewportOutputDepth = output.depth;
    if (m_cameraClearFlags == CameraClearFlags::DepthOnly || m_cameraClearFlags == CameraClearFlags::DontClear) {
        m_importedColorTarget = CopyViewportRegion("__ViewportRestoreColor", m_viewportOutputRaster,
                                                   m_importedColorTarget, rhi::TextureAspect::Color, true);
        m_renderGraph->SetBackbuffer(m_importedColorTarget);
    }
    if (m_cameraClearFlags == CameraClearFlags::DontClear && m_importedDepthTarget.IsValid())
        m_importedDepthTarget = CopyViewportRegion("__ViewportRestoreDepth", m_viewportOutputDepth,
                                                   m_importedDepthTarget, rhi::TextureAspect::Depth, true);
}

void SceneRenderGraph::ImportTemporalHistoryResources(std::unordered_map<std::string, vk::ResourceHandle> &handles)
{
    auto &device = m_vkCore->GetDeviceContext().GetRhiDevice();
    PrepareGraphTemporalHistory(m_temporalHistories, device, m_pythonGraphDesc, m_width, m_height);
    if (m_temporalHistories.empty())
        return;

    struct HistoryInitEntry
    {
        std::string key;
        std::string readName;
        vk::ResourceHandle readHandle;
    };
    std::vector<HistoryInitEntry> entries;
    entries.reserve(m_temporalHistories.size());
    for (auto &[key, history] : m_temporalHistories) {
        const auto read = history.Read();
        const auto write = history.Write();
        history.readHandle = m_renderGraph->ImportRenderTexture(history.readName, read).color;
        history.writeHandle = m_renderGraph->ImportRenderTexture(history.writeName, write).color;
        if (history.sampleStages != rhi::RenderTextureSampleStages) {
            for (const auto handle : {history.readHandle, history.writeHandle})
                m_renderGraph->SetResourceInitialState(handle, rhi::TextureLayout::ShaderReadOnly,
                                                       rhi::Access::ShaderRead, history.sampleStages);
        }
        handles[history.writeName] = history.writeHandle;
        entries.push_back({key, history.readName, history.readHandle});
    }

    // Batch all temporal history first-read clears into a single transfer pass
    // gated by drawCondition so steady-state frames skip callback dispatch and
    // avoid N separate pass/barrier phases without triggering graph rebuilds.
    std::vector<vk::ResourceHandle> initializedReads(entries.size());
    m_renderGraph->AddTransferPass("__HistoryInit", [this, &entries, &initializedReads](vk::PassBuilder &builder) {
        builder.SetQueueRole(rhi::QueueRole::Graphics);
        builder.SetDrawCondition([this] {
            return std::any_of(m_temporalHistories.begin(), m_temporalHistories.end(),
                               [](const auto &item) { return !item.second.valid; });
        });
        for (size_t i = 0; i < entries.size(); ++i)
            initializedReads[i] = builder.TransferWrite(entries[i].readHandle);
        std::vector<std::pair<std::string, vk::ResourceHandle>> clearTargets;
        clearTargets.reserve(entries.size());
        for (size_t i = 0; i < entries.size(); ++i)
            clearTargets.emplace_back(entries[i].key, initializedReads[i]);
        return [this, clearTargets = std::move(clearTargets)](vk::RenderContext &ctx) {
            const VkClearColorValue zero{};
            const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            auto &rhiDevice = m_vkCore->GetDeviceContext().GetRhiDevice();
            for (const auto &[key, target] : clearTargets) {
                if (m_temporalHistories.at(key).valid)
                    continue;
                const auto image = rhiDevice.Resolve(ctx.GetTextureHandle(target));
                vkCmdClearColorImage(ctx.GetCommandBuffer(), image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1,
                                     &range);
            }
        };
    });
    for (size_t i = 0; i < entries.size(); ++i)
        handles[entries[i].readName] = initializedReads[i];
}

void SceneRenderGraph::BindTemporalHistoryResources()
{
    for (auto &[key, history] : m_temporalHistories) {
        const auto read = history.Read();
        const auto write = history.Write();
        m_renderGraph->UpdateImportedRenderTextureColor(history.readHandle, read);
        m_renderGraph->UpdateImportedRenderTextureColor(history.writeHandle, write);
    }
}

void SceneRenderGraph::CommitTemporalHistory()
{
    for (auto &[key, history] : m_temporalHistories) {
        (void)key;
        history.Accept();
    }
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

} // namespace infernux
