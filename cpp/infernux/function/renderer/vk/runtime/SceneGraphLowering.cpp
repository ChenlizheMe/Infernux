#include "SceneRenderGraphBackend.h"

#include "Frustum.h"
#include "FullscreenRenderer.h"
#include "InxVkCoreModular.h"
#include "MsaaPolicy.h"
#include "OutlineRenderer.h"
#include "RenderGraphFullscreen.h"
#include "RenderGraphSampleResolve.h"
#include "RenderGraphTransfer.h"
#include "RenderSurfaceRecords.h"
#include "RendererSelection.h"
#include "SceneDrawRouting.h"
#include "SceneMeshVisibilityGraph.h"
#include "SceneRenderTarget.h"
#include "VkSceneMeshVisibility.h"
#include "gui/InxScreenUIRenderer.h"
#include "gui/WorldUIDepthReplay.h"
#include "lighting/ForwardPlusGraph.h"
#include "particle/ParticleGpuCuller.h"
#include "particle/ParticleGpuDrawRegistry.h"
#include "particle/ParticleViewGraph.h"
#include "raytracing/RayWorldMaterials.h"
#include "rhi/RhiComputeBuffer.h"
#include "rhi/RhiComputeKernel.h"
#include "vk/RhiVulkanTypes.h"
#include "vk/VkRenderUtils.h"
#include "vk/VulkanRhiDevice.h"

#include <algorithm>
#include <cmath>
#include <core/config/EngineConfig.h>
#include <core/error/InxError.h>
#include <cstring>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/resources/ShaderAsset/FullscreenProgramAsset.h>
#include <function/scene/Camera.h>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_set>

namespace infernux
{

void SceneRenderGraph::ValidateFullscreenHistories(const FullscreenProgram &program,
                                                   const FullscreenParameters &parameters,
                                                   const GraphCommandDesc &command, const GraphPassDesc &pass,
                                                   const RenderGraphDescription &graph)
{
    if (parameters.histories.empty())
        return;
    ResolveGraphFullscreenSources(graph, pass, command, program.Schema().inputNames, parameters);
}

// ---------------------------------------------------------------------------
// BuildRenderGraph helpers
// ---------------------------------------------------------------------------

bool SceneRenderGraph::BackendState::RegisterGraphTextures(
    uint32_t width, uint32_t height, const std::vector<GraphAssetTexture> &assetTextures,
    std::unordered_map<std::string, vk::ResourceHandle> &customRTHandles)
{
    // Camera post processing uses viewport-local images. Overlay UI and its
    // following display-space effects operate on the composited full output.
    // Allocate a tail-only intermediate in that domain from its first writer,
    // rather than stretching a small camera texture over the screen later.
    std::unordered_set<std::string> screenTextures;
    if (owner.m_viewportGeneration && owner.m_screenUIOutput) {
        std::unordered_set<std::string> writtenTextures;
        bool screenDomain = false;
        for (const auto &pass : owner.m_pythonGraphDesc.passes) {
            const auto *command = pass.PrimaryCommand();
            if (command && command->type == GraphCommandType::DrawScreenUI && command->screenUIList != 0)
                screenDomain = true;
            const auto rememberWrite = [&](const std::string &name) {
                if (!name.empty() && writtenTextures.insert(name).second && screenDomain)
                    screenTextures.insert(name);
            };
            for (const auto &[slot, name] : pass.writeColors)
                rememberWrite(name);
            rememberWrite(pass.writeDepth);
            rememberWrite(pass.resolveColor);
            if (command && command->CopiesToTexture())
                rememberWrite(command->destinationResource);
        }
    }
    std::unordered_map<std::string, ImportedTextureBinding> bindings;
    owner.m_drawTextureInputs.clear();
    for (const auto &tex : owner.m_pythonGraphDesc.textures) {
        if (tex.role != GraphTextureRole::Persistent)
            continue;
        const auto generation = tex.AcquireRenderTextureGeneration();
        const auto attachments = graphBindings->ImportRenderTexture(tex.name, generation);
        const auto *image = ResolveGraphTextureAttachment(*generation, tex.attachment);
        const auto handle = tex.attachment == GraphTextureAttachment::Depth ? attachments.depth
                            : tex.attachment == GraphTextureAttachment::Resolve && attachments.resolve.IsValid()
                                ? attachments.resolve
                                : attachments.color;
        customRTHandles[tex.name] = handle;
        bindings.emplace(tex.name, ImportedTextureBinding{image->GetTexture(), image->GetSampler(), image->GetFormat(),
                                                          generation->revision, 0, image, image->GetView(),
                                                          image->GetViewDesc(), generation});
    }
    const auto &device = vkCore->GetDeviceContext().GetRhiDevice();
    owner.m_graphTexturePublications.reserve(assetTextures.size());
    for (const auto &[descriptor, publication, contentGeneration] : assetTextures) {
        const auto &tex = *descriptor;
        if (!publication || !publication->IsValid()) {
            INXLOG_ERROR("SceneRenderGraph: Texture asset '", tex.name, "' (GUID ", tex.assetGuid,
                         ") could not be resolved");
            return false;
        }
        if (publication->GetViewDesc().dimension != tex.SampledViewDimension()) {
            INXLOG_ERROR("SceneRenderGraph: Texture asset '", tex.name,
                         "' changed dimension after the graph was authored");
            return false;
        }
        rhi::TextureDesc description;
        if (!device.GetTextureDesc(publication->GetTexture(), description)) {
            INXLOG_ERROR("SceneRenderGraph: Texture asset '", tex.name, "' has no resident description");
            return false;
        }
        const auto handle = graphBindings->ImportTexture(tex.name, publication->GetTexture(), publication->GetView(),
                                                         rhi::ToVkFormat(description.format), description.width,
                                                         description.height, rhi::ToVkSampleCount(description.samples),
                                                         description.depthOrLayers, tex.isVolume);
        if (!handle.IsValid()) {
            INXLOG_ERROR("SceneRenderGraph: Texture asset '", tex.name, "' could not be imported");
            return false;
        }
        owner.m_graphTexturePublications.push_back(publication);
        graphBindings->SetResourceInitialState(handle, rhi::TextureLayout::ShaderReadOnly, rhi::Access::ShaderRead,
                                               rhi::PipelineStage::FragmentShader);
        customRTHandles[tex.name] = handle;
        bindings.emplace(tex.name, ImportedTextureBinding{publication->GetTexture(), publication->GetSampler(),
                                                          publication->GetFormat(), publication->GetRevision(),
                                                          contentGeneration, nullptr, publication->GetView(),
                                                          publication->GetViewDesc(), publication});
    }
    const bool sourceReplaced = std::any_of(bindings.begin(), bindings.end(), [&](const auto &entry) {
        const auto previous = owner.m_importedTextureBindings.find(entry.first);
        return previous != owner.m_importedTextureBindings.end() && previous->second != entry.second;
    });
    // A pending file or upload leaves the previously bound history untouched.
    if (sourceReplaced)
        owner.InvalidateTemporalHistory();
    owner.m_importedTextureBindings = std::move(bindings);
    for (const auto &read : owner.m_materialTextureReads) {
        owner.m_drawTextureInputs[read.passName].push_back(read.generation);
    }
    // Camera depth belongs to the view. The graph allocates frame-local textures
    // after scheduling their uses.
    for (const auto &tex : owner.m_pythonGraphDesc.textures) {
        if (tex.IsViewDepth()) {
            customRTHandles[tex.name] = importedDepthTarget;
        } else if (tex.role == GraphTextureRole::Transient) {
            const bool screenDomain = screenTextures.find(tex.name) != screenTextures.end();
            const auto [texW, texH] =
                tex.ResolveExtent(screenDomain ? owner.m_viewport.Output()->description.width : width,
                                  screenDomain ? owner.m_viewport.Output()->description.height : height);
            const uint32_t requestedSamples =
                tex.samples == 0 ? static_cast<uint32_t>(owner.m_sceneTarget->GetMsaaSamples()) : tex.samples;
            vk::ResourceHandle handle = graphBindings->RegisterTransientTexture(
                tex.name, texW, texH, rhi::ToVkFormat(tex.format),
                rhi::ToVkSampleCount(ToRhiSampleCount(static_cast<int>(requestedSamples))), true);
            customRTHandles[tex.name] = handle;
        }
    }
    return true;
}

const char *SceneRenderGraph::BackendState::FullscreenSpecialization(const RenderGraphDescription &description,
                                                                     const GraphPassDesc &pass) const
{
    const auto *command = pass.PrimaryCommand();
    if (pass.type != GraphPassType::Raster || !command || command->type != GraphCommandType::FullscreenQuad ||
        command->shaderName != "infernux/post/temporal_aa" || command->depthTest || command->depthWrite ||
        !pass.writeDepth.empty() || pass.writeColors.size() != 2 || owner.m_viewportGeneration)
        return nullptr;

    if (!vkCore->GetDeviceContext().GetRhiDevice().GetVulkanFeatures().subgroupFragmentQuad)
        return nullptr;

    // A framebuffer-aligned quad must see four covered fragments. The fixed
    // fullscreen triangle covers the entire zero-origin, single-sample pass.
    const auto width = owner.m_renderView.width;
    const auto height = owner.m_renderView.height;
    if (!width || !height || (width & 1u) || (height & 1u))
        return nullptr;
    const std::pair extent{width, height};
    const auto texture = [&](const std::string &name) -> const GraphTextureDesc * {
        const auto found = std::find_if(description.textures.begin(), description.textures.end(),
                                        [&](const auto &item) { return item.name == name; });
        return found == description.textures.end() ? nullptr : &*found;
    };
    for (const auto &[slot, name] : pass.writeColors) {
        const auto *output = texture(name);
        if (slot < 0 || slot > 1 || !output || output->role != GraphTextureRole::TemporalWrite ||
            output->samples != 1 || output->ResolveExtent(width, height) != extent)
            return nullptr;
    }
    for (const char *input : {"source_tex", "depth_tex"}) {
        const auto binding = std::find_if(command->inputBindings.begin(), command->inputBindings.end(),
                                          [&](const auto &item) { return item.first == input; });
        const auto *source = binding == command->inputBindings.end() ? nullptr : texture(binding->second);
        if (!source ||
            (source->role != GraphTextureRole::Camera && source->role != GraphTextureRole::Transient &&
             source->role != GraphTextureRole::TemporalWrite) ||
            source->ResolveExtent(width, height) != extent)
            return nullptr;
    }
    return "infernux/internal/temporal_aa_quad";
}

void SceneRenderGraph::PrepareFullscreenPasses()
{
    auto view = m_renderView;
    view.samples = m_sceneTarget->GetMsaaSamples();
    const auto &passes = m_pythonGraphDesc.passes;
    if (m_fullscreenPassPipelines.size() == passes.size() && m_fullscreenPipelineView.samples == view.samples &&
        m_fullscreenPipelineView.width == view.width && m_fullscreenPipelineView.height == view.height &&
        m_fullscreenPipelineView.colorFormat == view.colorFormat &&
        m_fullscreenPipelineView.depthFormat == view.depthFormat)
        return;

    const auto cache = m_backend->vkCore->GetFullscreenPipelineCache();
    std::vector<std::shared_ptr<FullscreenPipeline>> prepared(passes.size());
    for (size_t index = 0; index < passes.size(); ++index) {
        const auto &pass = passes[index];
        const auto *command = pass.PrimaryCommand();
        if (pass.type != GraphPassType::Raster || !command || command->type != GraphCommandType::FullscreenQuad)
            continue;
        const auto attachments = ResolveMaterialPass(m_pythonGraphDesc, pass, view);
        auto program = command->fullscreenProgram;
        if (const auto *specialization = m_backend->FullscreenSpecialization(m_pythonGraphDesc, pass))
            if (auto specialized = m_backend->vkCore->AcquireFullscreenProgram(specialization))
                program = std::move(specialized);
        prepared[index] = cache->PreparePipeline(GraphFullscreenPipelineKey(pass, *command, attachments, program));
    }
    m_fullscreenPipelineView = view;
    m_fullscreenPassPipelines = std::move(prepared);
}

struct SceneRenderGraph::BackendState::LoweringSession
{
    using GraphRes = vk::ResourceHandle;

    struct FrameBufferBinding
    {
        std::array<GraphRes, EngineConfig::kFrameSlotCapacity> handles{};
        uint64_t byteSize = 0;
    };
    struct ParticleGraphResources
    {
        GraphRes instances;
        GraphRes sourceRenderIndices;
        GraphRes renderIndices;
        GraphRes indirectArguments;
        rhi::BufferHandle drawRenderIndices;
    };
    struct SampledTextureBinding
    {
        GraphRes handle;
        bool depth;

        template <typename Builder> void Declare(Builder &builder) const
        {
            if (depth)
                builder.ReadSampledDepth(handle);
            else
                builder.Read(handle);
        }
    };
    struct RasterPassState
    {
        rhi::RasterPassDescription attachments;
        std::map<int, GraphRes> colorTargets;
        GraphRes primaryColorTarget;
        GraphRes resolveTarget;
        GraphRes sunMaskInput;
        GraphRes declaredDepth;
        GraphRes depthForThisPass;
        GraphRes particleSceneDepth;
        std::vector<SampledTextureBinding> textureReads;
        std::vector<GraphRes> drawTextureReads;
        bool writesBackbuffer = false;
        bool needsCreateDepth = false;
        bool writesDepth = false;
        bool passReadsDepth = false;
        bool particleSceneDepthIsDepth = true;
    };
    struct DeferredSkybox
    {
        size_t passIndex;
        GraphRes depth;
    };
    struct DeferredTransparent
    {
        size_t passIndex;
        GraphRes depth;
        GraphRes shadowMap;
        GraphRes sunMask;
        std::vector<SampledTextureBinding> textureReads;
    };

    SceneRenderGraph &owner;
    SceneRenderGraph::BackendState &backend;
    InxVkCoreModular *vkCore = nullptr;

    std::unordered_map<std::string, GraphRes> customRTHandles;
    std::unordered_map<std::string, GraphRes> bufferHandles;
    std::unordered_map<std::string, const GraphTextureDesc *> texDescMap;
    std::array<FrameBufferBinding, static_cast<size_t>(GraphFrameBuffer::Count)> frameBufferBindings{};
    std::unordered_map<std::string, WorldUIDepthReplay> worldUIOpaqueSources;
    std::unordered_map<uint64_t, ParticleGraphResources> particleGraphResources;
    std::array<lighting::ForwardPlusGraphResources, EngineConfig::kFrameSlotCapacity> forwardPlusResources{};
    std::array<lighting::ForwardPlusGraphResources, EngineConfig::kFrameSlotCapacity> particleForwardPlusResources{};
    GraphSampleResolves sampledResolves;
    std::optional<GraphPassDesc> cameraClearOverride;
    std::vector<std::string> sunMasks;
    std::optional<GraphSunShadowElision> sunShadowElision;
    std::optional<size_t> lastBackbufferWriterPassIndex;
    std::optional<size_t> loweredSkyboxPassIndex;

    uint32_t cameraWorldUIMask = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    rhi::PixelFormat depthFormatRhi = rhi::PixelFormat::Undefined;
    rhi::SampleCount msaaSamplesRhi = rhi::SampleCount::One;
    GraphRes sharedDepth;
    bool backbufferDirtySinceResolve = false;
    uint32_t msaaResolvePassCounter = 0;
    uint32_t depthResolvePassCounter = 0;
    bool trackInputs = false;
    bool trackPersistentTextures = false;
    bool trackMaterialTextures = false;
    std::optional<size_t> loweredTransparentPassIndex;

    explicit LoweringSession(SceneRenderGraph::BackendState &state) : owner(state.owner), backend(state)
    {
        vkCore = state.vkCore;
    }

    GraphRes CurrentVersion(GraphRes handle) const noexcept
    {
        return backend.viewGraph.PreparedProgram().ResourceVersions().Latest(handle);
    }

    GraphRes ResolveBufferHandle(const std::string &name) const
    {
        return CurrentVersion(bufferHandles.at(name));
    }

    GraphRes ResolveTextureHandle(const std::string &name) const
    {
        const auto texture = texDescMap.find(name);
        if (texture == texDescMap.end())
            return {};
        if (texture->second->IsViewColor())
            return CurrentVersion(backend.importedColorTarget);
        const auto custom = customRTHandles.find(name);
        return custom != customRTHandles.end() ? CurrentVersion(custom->second) : GraphRes{};
    }

    GraphRasterPassPlan PrepareRaster(const GraphPassDesc &pass, size_t index) const
    {
        auto plan = RhiRenderGraph::PrepareRasterPass(owner.m_pythonGraphDesc, pass, width, height,
                                                      owner.m_viewShadowAtlas, sunMasks[index]);
        if (sunShadowElision && plan.sunShadowMask == sunShadowElision->mask) {
            const auto mask = sunShadowElision->mask;
            plan.sunShadowMask.clear();
            plan.textureReads.erase(std::remove_if(plan.textureReads.begin(), plan.textureReads.end(),
                                                   [&](const auto &read) { return read.name == mask; }),
                                    plan.textureReads.end());
        }
        return plan;
    }

    template <typename Builder> void DeclareRasterBuffers(Builder &builder, const GraphRasterPassPlan &plan)
    {
        struct Write
        {
            GraphRes handle;
            rhi::Access access;
            rhi::PipelineStage stages;
        };
        std::vector<Write> writes;
        const auto &buffers = owner.m_pythonGraphDesc.buffers;
        for (const auto &use : plan.bufferAccesses) {
            const auto handle = ResolveBufferHandle(use.name);
            if (use.write) {
                const auto previous = std::find_if(writes.begin(), writes.end(),
                                                   [&](const auto &write) { return write.handle.id == handle.id; });
                if (previous == writes.end()) {
                    writes.push_back({handle, use.access, use.stages});
                } else {
                    previous->access = previous->access | use.access;
                    previous->stages = previous->stages | use.stages;
                }
                continue;
            }
            const auto buffer = std::find_if(buffers.begin(), buffers.end(),
                                             [&](const auto &source) { return source.name == use.name; });
            if (buffer->HasFrameBuffer()) {
                const auto &binding = frameBufferBindings[static_cast<size_t>(buffer->frameBuffer)];
                for (const auto frame : binding.handles)
                    if (frame.IsValid())
                        builder.ReadComputeBuffer(frame, use.access, use.stages);
            } else {
                builder.ReadComputeBuffer(handle, use.access, use.stages);
            }
        }
        for (const auto &write : writes)
            builder.WriteBuffer(write.handle, write.access, write.stages, true);
    }

    GraphRes ResolveSampledTexture(GraphRes source, GraphRes output, std::pair<uint32_t, uint32_t> extent,
                                   uint32_t samples, rhi::PixelFormat format, GraphResolveEncoding encoding)
    {
        const auto result =
            sampledResolves.Get(source.id, source, {output, UINT32_MAX, extent}, [&](GraphRasterTarget target) {
                const bool depth = encoding == GraphResolveEncoding::DepthCompute;
                if (!target.resource.IsValid())
                    target.resource = backend.graphBindings->RegisterTransientTexture(
                        depth ? "SceneDepthResolved" : "FullscreenColorResolved", extent.first, extent.second,
                        rhi::ToVkFormat(format));
                const auto name = depth ? "_SceneDepthResolve/" + std::to_string(depthResolvePassCounter++)
                                        : "__MSAA_resolve_pre_fs_" + std::to_string(msaaResolvePassCounter++);
                return backend.AddSampleResolve(name, encoding, source, target.resource, extent, samples);
            });
        return result.output.resource;
    }

    GraphRes ResolveSampledDepth(GraphRes source, std::pair<uint32_t, uint32_t> extent, uint32_t samples)
    {
        return ResolveSampledTexture(source, {}, extent, samples, rhi::PixelFormat::R32SFloat,
                                     GraphResolveEncoding::DepthCompute);
    }

    template <typename PassHandleT>
    void TrackAuthorPass(size_t passIndex, const GraphPassDesc &passDesc, PassHandleT pass,
                         std::optional<size_t> dispatch = std::nullopt) const
    {
        if (dispatch || trackInputs || trackPersistentTextures || trackMaterialTextures || !passDesc.events.empty())
            owner.m_authorPassIndices.emplace(pass.id, SceneRenderGraph::AuthorPass{passIndex, dispatch});
    }

    bool ResetAndPrepareGraphState(bool buffersPrepared);
    particle::ParticleGpuDrawRegistry::SnapshotHandle ReconcileParticleViewExecutors();
    bool ImportFrameAndComputeBuffers();
    void InjectParticleComputePasses(const particle::ParticleGpuDrawRegistry::SnapshotEntries &entries,
                                     GraphRes sceneHiZResource = {}, rhi::BufferHandle sceneHiZBuffer = {});
    void InjectForwardPlusPasses();
    void LowerCopyPass(size_t passIndex, const GraphPassDesc &passDesc, const GraphCommandDesc &command,
                       bool writesPersistent);
    void BindWorkPass(size_t passIndex, const GraphPassDesc &passDesc);
    bool LowerRasterPass(size_t passIndex, const GraphPassDesc &passDesc, const GraphCommandDesc *command,
                         bool writesPersistent, const ScenePassRenderCallback &callback,
                         std::vector<particle::GpuParticleDrawEntry> &particleEntries,
                         const MaterialPassPipelineDescriptor &particlePass, bool particleShadowPass);
    bool LowerFullscreenQuadPass(size_t passIndex, const GraphPassDesc &passDesc, const GraphCommandDesc &command,
                                 bool writesPersistent, const RasterPassState &rt, const GraphRasterPassPlan &plan);
    bool CanFuseDeferredColor(const GraphPassDesc &lighting, const GraphCommandDesc &command, const RasterPassState &rt,
                              const GraphRasterPassPlan &plan) const;
    size_t FirstDeferredContinuation(size_t lightingIndex, const GraphPassDesc &lighting) const;
    std::optional<DeferredSkybox> FindDeferredSkybox(size_t lightingIndex, const GraphPassDesc &lighting,
                                                     const GraphCommandDesc &command, const RasterPassState &rt,
                                                     const GraphRasterPassPlan &plan) const;
    std::optional<DeferredTransparent> FindDeferredTransparent(size_t lightingIndex, const GraphPassDesc &lighting,
                                                               const GraphCommandDesc &command,
                                                               const RasterPassState &rt,
                                                               const GraphRasterPassPlan &plan,
                                                               const std::optional<DeferredSkybox> &sky) const;
    bool CanOmitSkybox(size_t passIndex, const GraphPassDesc &pass, const GraphCommandDesc *command,
                       GraphRes earlierColorWrite = {}) const;
    bool CanOmitEmptyCameraContent(size_t passIndex, const GraphPassDesc &pass, const GraphCommandDesc *command) const;
    bool LowerSelectiveWorldUIPasses(size_t passIndex, const GraphPassDesc &passDesc, const GraphCommandDesc &command,
                                     const WorldUIDepthReplay &worldUIOpaqueSource, bool writesPersistent,
                                     const RasterPassState &rt, const GraphRasterPassPlan &plan);
    void LowerSceneRasterPass(size_t passIndex, const GraphPassDesc &passDesc, const GraphCommandDesc *command,
                              bool writesPersistent, const ScenePassRenderCallback &callback,
                              std::vector<particle::GpuParticleDrawEntry> &particleEntries,
                              const MaterialPassPipelineDescriptor &particlePass, bool particleShadowPass,
                              RasterPassState &rt, const GraphRasterPassPlan &plan);
    void AppendExportsAndEditorOverlays();
};

bool SceneRenderGraph::BackendState::LoweringSession::ResetAndPrepareGraphState(bool buffersPrepared)
{
    if (owner.m_hasPythonGraph && !owner.m_pythonGraphValid) {
        owner.m_graphBuilt = false;
        return false;
    }
    if (!backend.graphBindings || !owner.m_sceneTarget || !vkCore) {
        INXLOG_WARN("SceneRenderGraph::BuildRenderGraph - Missing required components");
        return false;
    }

    owner.RetireImportedTextureAssets();
    owner.m_sceneDepthResolver.RetireBindings(vkCore->GetRetirementQueue());
    owner.m_sceneHiZPyramid.RetireBindings(vkCore->GetRetirementQueue());
    owner.m_sceneHiZRequired = false;
    backend.graphBindings->Reset();
    owner.m_pendingFullscreenPipelines.clear();
    owner.m_particlePipelinePasses.clear();
    owner.m_worldUIPipelinePasses.clear();
    owner.m_worldUIDepthPipelinePasses.clear();
    owner.m_graphBuilt = false;
    owner.m_authorPassIndices.clear();
    backend.deferredColorScope.reset();
    backend.graphWorkTransientTextures.clear();
    owner.m_graphShaderIdentifiers.clear();
    owner.m_executedEventPasses.clear();
    backend.graphBufferImports.clear();
    backend.materialBufferImports.clear();
    if (!owner.ProveGraphBufferContents())
        return false;
    if (!buffersPrepared && !owner.PrepareGraphBuffers()) {
        if (owner.m_graphStorageDeferred)
            owner.RetireWorkInstances();
        return false;
    }
    owner.DeclareMeshVisibility();
    owner.m_committedShadowContentSignature = 0;
    owner.m_pendingShadowContentSignature = 0;
    owner.m_shadowAtlasValid = false;
    owner.m_shadowAtlasUpdateRequired = true;
    owner.m_renderView.color = {};
    owner.m_renderView.depth = {};
    owner.m_renderView.motion = {};

    const uint32_t currentFrame = vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
    auto &currentViewFrame = backend.perViewFrames[currentFrame];
    if (currentViewFrame.GeometrySet() != nullptr)
        vkCore->ClearPerViewShadowMap(currentViewFrame.GeometrySet());
    if (currentViewFrame.ParticleSet() != nullptr)
        vkCore->ClearPerViewShadowMap(currentViewFrame.ParticleSet());
    if (currentViewFrame.EditorOverlaySet() != nullptr)
        vkCore->ClearPerViewShadowMap(currentViewFrame.EditorOverlaySet());
    currentViewFrame.shadowBinding = {};

    owner.m_graphBuilt = false;
    backend.shadowMapInputHandle = {};
    backend.visibleRendererList = {};
    backend.shadowRendererList = {};
    return true;
}

particle::ParticleGpuDrawRegistry::SnapshotHandle
SceneRenderGraph::BackendState::LoweringSession::ReconcileParticleViewExecutors()
{
    auto *core = vkCore;
    const auto retireCuller = [core](std::shared_ptr<particle::ParticleGpuCuller> culler) {
        if (culler)
            core->GetRetirementQueue().Retire([culler = std::move(culler)]() mutable { culler.reset(); });
    };
    const auto retireSorter = [core](std::shared_ptr<particle::ParticleGpuSorter> sorter) {
        if (sorter)
            core->GetRetirementQueue().Retire([sorter = std::move(sorter)]() mutable { sorter.reset(); });
    };
    particle::ParticleGpuDrawRegistry::SnapshotHandle particleSnapshot;
    if (owner.m_particleDrawRegistry) {
        particleSnapshot = owner.m_particleDrawRegistry->SnapshotShared(std::numeric_limits<int32_t>::min(),
                                                                        std::numeric_limits<int32_t>::max());
    }
    const particle::ParticleGpuDrawRegistry::SnapshotEntries emptyParticleEntries;
    const auto &particleEntries = particleSnapshot ? *particleSnapshot : emptyParticleEntries;
    std::unordered_set<uint64_t> activeCullers;
    activeCullers.reserve(particleEntries.size());
    for (const auto &entry : particleEntries) {
        if (!entry.cullProgram || !entry.cullProgram->IsValid())
            continue;
        activeCullers.insert(entry.id);
        auto existing = owner.m_particleCullers.find(entry.id);
        if (existing != owner.m_particleCullers.end() && existing->second &&
            existing->second->Capacity() == entry.capacity &&
            existing->second->VertexCount() == entry.renderer->VertexCount() &&
            existing->second->VisibilityRadiusScale() == entry.renderer->VisibilityRadiusScale() &&
            existing->second->VisibilityBuffer() == entry.visibility &&
            existing->second->SourceIndirectBuffer() == entry.indirectArguments &&
            existing->second->SourceIndexBuffer() == entry.renderIndices &&
            existing->second->BoundsBuffer() == entry.bounds &&
            existing->second->SimulationControlBuffer() == entry.simulationControl &&
            existing->second->Mode() == entry.cullMode) {
            continue;
        }

        auto culler = std::make_shared<particle::ParticleGpuCuller>();
        particle::GpuParticleCullerDesc desc;
        desc.capacity = entry.capacity;
        desc.vertexCount = entry.renderer->VertexCount();
        desc.visibilityRadiusScale = entry.renderer->VisibilityRadiusScale();
        desc.visibility = entry.visibility;
        desc.ribbonInstances = entry.instances;
        desc.sourceIndirectArguments = entry.indirectArguments;
        desc.sourceIndices = entry.renderIndices;
        desc.bounds = entry.bounds;
        desc.simulationControl = entry.simulationControl;
        desc.mode = entry.cullMode;
        desc.program = entry.cullProgram->View();
        desc.programCache = entry.computePrograms.get();
        if (!culler->Create(vkCore->GetDeviceContext().GetRhiDevice(), desc)) {
            INXLOG_ERROR("SceneRenderGraph: failed to create per-view culler for GPU particle output ", entry.id);
            activeCullers.erase(entry.id);
            continue;
        }
        if (existing != owner.m_particleCullers.end()) {
            retireCuller(std::move(existing->second));
            existing->second = std::move(culler);
        } else {
            owner.m_particleCullers.emplace(entry.id, std::move(culler));
        }
    }
    for (auto it = owner.m_particleCullers.begin(); it != owner.m_particleCullers.end();) {
        if (activeCullers.find(it->first) != activeCullers.end()) {
            ++it;
            continue;
        }
        retireCuller(std::move(it->second));
        it = owner.m_particleCullers.erase(it);
    }

    std::unordered_set<uint64_t> activeSorters;
    activeSorters.reserve(particleEntries.size());
    for (const auto &entry : particleEntries) {
        if (entry.semantics.sortMode == particle::ParticleSortMode::None)
            continue;
        const auto cullerIt = owner.m_particleCullers.find(entry.id);
        if (cullerIt == owner.m_particleCullers.end() || !cullerIt->second || !cullerIt->second->IsValid()) {
            INXLOG_ERROR("SceneRenderGraph: sorted GPU particle output ", entry.id, " has no valid per-view culler");
            continue;
        }
        if (!entry.sortProgram || !entry.sortProgram->IsValid()) {
            INXLOG_ERROR("SceneRenderGraph: sorted GPU particle output ", entry.id, " has no valid sorting program");
            continue;
        }
        const auto &culler = cullerIt->second;
        activeSorters.insert(entry.id);
        auto existing = owner.m_particleSorters.find(entry.id);
        if (existing != owner.m_particleSorters.end() && existing->second &&
            existing->second->Capacity() == entry.capacity &&
            existing->second->VisibilityBuffer() == entry.visibility &&
            existing->second->IndirectBuffer() == culler->DrawIndirectBuffer() &&
            existing->second->SourceIndexBuffer() == culler->VisibleIndexBuffer() &&
            existing->second->DispatchBuffer() == culler->SortDispatchBuffer()) {
            continue;
        }

        auto sorter = std::make_shared<particle::ParticleGpuSorter>();
        particle::GpuParticleSorterDesc desc;
        desc.capacity = entry.capacity;
        desc.visibility = entry.visibility;
        desc.indirectArguments = culler->DrawIndirectBuffer();
        desc.sourceIndices = culler->VisibleIndexBuffer();
        desc.dispatchArguments = culler->SortDispatchBuffer();
        desc.program = entry.sortProgram->View();
        desc.programCache = entry.computePrograms.get();
        if (!sorter->Create(vkCore->GetDeviceContext().GetRhiDevice(), desc)) {
            INXLOG_ERROR("SceneRenderGraph: failed to create per-view sorter for GPU particle output ", entry.id);
            activeSorters.erase(entry.id);
            continue;
        }
        if (existing != owner.m_particleSorters.end()) {
            retireSorter(std::move(existing->second));
            existing->second = std::move(sorter);
        } else {
            owner.m_particleSorters.emplace(entry.id, std::move(sorter));
        }
    }
    for (auto it = owner.m_particleSorters.begin(); it != owner.m_particleSorters.end();) {
        if (activeSorters.find(it->first) != activeSorters.end()) {
            ++it;
            continue;
        }
        retireSorter(std::move(it->second));
        it = owner.m_particleSorters.erase(it);
    }

    std::unordered_set<uint64_t> activeOutputs;
    activeOutputs.reserve(particleEntries.size());
    for (const auto &entry : particleEntries) {
        activeOutputs.insert(entry.id);
        const auto culler = owner.m_particleCullers.find(entry.id);
        const auto sorter = owner.m_particleSorters.find(entry.id);
        const auto indices = sorter != owner.m_particleSorters.end()   ? sorter->second->SortedIndices()
                             : culler != owner.m_particleCullers.end() ? culler->second->VisibleIndexBuffer()
                                                                       : entry.renderIndices;
        auto [binding, inserted] =
            owner.m_particleViewBindings.try_emplace(entry.id, ParticleViewBinding{entry.renderer, indices});
        if (!inserted && (binding->second.renderer != entry.renderer || binding->second.indices != indices)) {
            owner.ReleaseParticleView(binding->second.renderer);
            binding->second = {entry.renderer, indices};
        }
    }
    for (auto binding = owner.m_particleViewBindings.begin(); binding != owner.m_particleViewBindings.end();) {
        if (activeOutputs.find(binding->first) != activeOutputs.end()) {
            ++binding;
        } else {
            owner.ReleaseParticleView(binding->second.renderer);
            binding = owner.m_particleViewBindings.erase(binding);
        }
    }
    return particleSnapshot;
}

bool SceneRenderGraph::BackendState::LoweringSession::ImportFrameAndComputeBuffers()
{
    for (const auto &tex : owner.m_pythonGraphDesc.textures)
        texDescMap[tex.name] = &tex;

    const auto importFrameBuffer = [&](FrameBufferBinding &binding, uint32_t frameIndex, const std::string &name,
                                       rhi::BufferHandle buffer, uint64_t byteSize) {
        binding.byteSize = std::max(binding.byteSize, byteSize);
        const auto handle = backend.graphBindings->ImportBuffer(name, buffer, byteSize);
        binding.handles[frameIndex] = handle;
        backend.graphBindings->SetResourceInitialState(handle, rhi::TextureLayout::Undefined, rhi::Access::HostWrite,
                                                       rhi::PipelineStage::Host);
    };
    owner.m_worldSurfaceBuffer.reset();
    backend.worldSurfaceHandle = {};
    backend.worldRayHandles = {};
    for (const auto &description : owner.m_pythonGraphDesc.buffers) {
        if (!description.HasFrameBuffer())
            continue;
        auto &binding = frameBufferBindings[static_cast<size_t>(description.frameBuffer)];
        if (description.frameBuffer == GraphFrameBuffer::ViewLights) {
            for (uint32_t frameIndex = 0; frameIndex < EngineConfig::kFrameSlotCapacity; ++frameIndex) {
                const auto &lights = owner.m_cameraCanonicalLights.Frame(frameIndex);
                importFrameBuffer(binding, frameIndex, "View/LightList/Frame" + std::to_string(frameIndex),
                                  lights.buffer, lights.capacityBytes);
            }
        } else if (description.frameBuffer == GraphFrameBuffer::WorldRayGeometry ||
                   description.frameBuffer == GraphFrameBuffer::WorldRayMeshes) {
            const auto index = description.frameBuffer == GraphFrameBuffer::WorldRayMeshes ? 1u : 0u;
            const auto &page = owner.m_worldRayBuffers[index];
            if (!page)
                throw std::logic_error("A World ray geometry view must bind its frozen input before graph build");
            importFrameBuffer(binding, 0, description.name, page->GetBuffer(), page->GetByteSize());
            backend.worldRayHandles[index] = binding.handles[0];
        } else if (description.frameBuffer == GraphFrameBuffer::WorldRayLitMaterials) {
            const auto &table = owner.m_worldRayMaterial->materials;
            importFrameBuffer(binding, 0, description.name, table->GetBuffer(), table->GetByteSize());
            backend.worldRayHandles[2] = binding.handles[0];
        } else {
            if (!owner.m_worldSurfaceRecords)
                throw std::runtime_error("Surface records require an acquired RenderWorld");
            owner.m_worldSurfaceBuffer =
                owner.m_worldSurfaceRecords->Acquire(vkCore->GetDeviceContext().GetRhiDevice());
            importFrameBuffer(binding, 0, "World/SurfaceRecords", owner.m_worldSurfaceBuffer->GetBuffer(),
                              owner.m_worldSurfaceBuffer->GetByteSize());
            backend.worldSurfaceHandle = binding.handles[0];
        }
    }

    cameraWorldUIMask = owner.m_cachedCameraView.cullingMask;
    for (const auto &candidate : owner.m_pythonGraphDesc.passes) {
        const auto *candidateCommand = candidate.PrimaryCommand();
        if (!candidateCommand || candidateCommand->type != GraphCommandType::DrawWorldUI || !owner.m_screenUIRenderer ||
            !owner.m_screenUIRenderer->HasSelectiveWorldOcclusion(
                cameraWorldUIMask & candidateCommand->worldUILayerMask, owner.m_worldUISnapshot))
            continue;
        auto source = BuildWorldUIDepthReplay(owner.m_pythonGraphDesc,
                                              owner.m_cameraClearFlags == CameraClearFlags::DontClear, candidate.name);
        if (!source) {
            INXLOG_ERROR("Selective World UI occlusion cannot replay the scene depth before pass '", candidate.name,
                         "'");
            owner.RejectWorldUIDepth(candidate);
            return false;
        }
        worldUIOpaqueSources.emplace(candidate.name, std::move(*source));
    }

    width = owner.m_width;
    height = owner.m_height;
    depthFormatRhi = owner.m_sceneTarget->GetDepthFormat();
    msaaSamplesRhi = owner.m_sceneTarget->GetMsaaSamples();
    sharedDepth = backend.importedDepthTarget;

    for (size_t index = 0; index < owner.m_pythonGraphDesc.buffers.size(); ++index) {
        const auto &buffer = owner.m_pythonGraphDesc.buffers[index];
        if (buffer.HasFrameBuffer()) {
            bufferHandles[buffer.name] = frameBufferBindings[static_cast<size_t>(buffer.frameBuffer)].handles[0];
            continue;
        }
        if (const auto bufOwner = owner.ResolveGraphBufferOwner(buffer)) {
            const auto &allocation = owner.m_computeBufferReads.at(bufOwner.get());
            if (allocation->GetBuffer().Device() != owner.m_renderView.device) {
                INXLOG_ERROR("SceneRenderGraph: imported buffer '", buffer.name, "' belongs to another device");
                return false;
            }
            const bool graphLocal = allocation->IsGraphWritable() && !bufOwner->IsFrozen();
            const auto handle = backend.graphBindings->ImportBuffer(buffer.name, allocation->GetBuffer(),
                                                                    allocation->GetByteSize(), graphLocal);
            if (!handle.IsValid()) {
                INXLOG_ERROR("SceneRenderGraph: imported buffer '", buffer.name, "' is unavailable");
                return false;
            }
            bufferHandles[buffer.name] = handle;
            backend.graphBufferImports.emplace_back(handle, index);
            backend.graphBindings->SetResourceInitialState(
                handle, rhi::TextureLayout::Undefined, rhi::Access::MemoryRead | rhi::Access::MemoryWrite,
                rhi::PipelineStage::AllCommands, GraphBufferWriter(*allocation));
        } else {
            bufferHandles[buffer.name] = backend.graphBindings->RegisterTransientBuffer(
                buffer.name, buffer.byteSize, static_cast<GraphBufferUsage>(buffer.usage));
        }
    }
    return true;
}

void SceneRenderGraph::BackendState::LoweringSession::InjectParticleComputePasses(
    const particle::ParticleGpuDrawRegistry::SnapshotEntries &particleEntries, GraphRes sceneHiZResource,
    rhi::BufferHandle sceneHiZBuffer)
{
    using Slot = particle::ParticleViewBuffer;
    using Stage = particle::ParticleViewStage;
    SceneRenderGraph *graph = &owner;
    auto &rg = *backend.graphBindings;
    particleGraphResources.reserve(owner.m_particleCullers.size());
    for (const auto &entry : particleEntries) {
        const auto culler = owner.m_particleCullers.find(entry.id);
        if (culler == owner.m_particleCullers.end() || !culler->second || !culler->second->IsValid())
            continue;
        const auto sorter = owner.m_particleSorters.find(entry.id);
        const bool useSort = entry.semantics.sortMode != particle::ParticleSortMode::None &&
                             sorter != owner.m_particleSorters.end() && sorter->second && sorter->second->IsValid();
        const auto work = std::make_shared<const particle::ParticleViewGraphEmitter>(
            particle::MakeParticleViewGraphEmitter(entry, culler->second, useSort ? sorter->second : nullptr));
        const auto versions = particle::DeclareParticleViewGraph(
            backend.viewGraph.PreparedProgram(), work,
            [&](const std::string &prefix, Slot, const particle::ParticleViewBufferBinding &binding) {
                const auto resource =
                    rg.ImportBuffer(prefix + binding.name, binding.handle, binding.bytes, binding.graphLocal);
                rg.SetResourceInitialState(resource, rhi::TextureLayout::Undefined, binding.initialAccess,
                                           binding.initialStage, binding.initialQueue);
                return resource;
            },
            [&](const std::string &name) {
                return rg
                    .AddComputePass(name,
                                    [](auto &builder) {
                                        builder.SetQueueRole(rhi::QueueRole::Graphics);
                                        return vk::PassExecuteCallback{};
                                    })
                    .id;
            },
            [graph](const void *) { return graph->m_cachedCameraView.cullingMask; },
            [graph, sceneHiZBuffer](const void *, Stage::Operation operation) {
                particle::ParticleViewFrame frame{
                    graph->m_particleFrustumPlanes, {}, graph->m_cachedCameraView.cullingMask, sceneHiZBuffer};
                if (operation == Stage::Operation::Small || operation == Stage::Operation::Generate)
                    std::memcpy(frame.view.data(), &graph->m_cachedView[0][0], sizeof(graph->m_cachedView));
                return frame;
            },
            sceneHiZResource);
        const auto version = [&](Slot buffer) { return versions[static_cast<size_t>(buffer)]; };
        const auto indices = work->RenderIndices(true);
        particleGraphResources.emplace(entry.id, ParticleGraphResources{
                                                     version(Slot::Instances),
                                                     version(Slot::SourceIndices),
                                                     version(indices),
                                                     version(work->IndirectArguments(true)),
                                                     work->buffers[static_cast<size_t>(indices)].handle,
                                                 });
    }
}

void SceneRenderGraph::BackendState::LoweringSession::InjectForwardPlusPasses()
{
    if (!owner.UsesForwardPlus())
        return;
    SceneRenderGraph *graph = &owner;
    auto &rg = *backend.graphBindings;
    auto &program = backend.viewGraph.PreparedProgram();
    const auto addGridBuild = [&](bool particles, std::string prefix) {
        const auto &grid = particles ? owner.m_forwardPlusParticleGrid : owner.m_forwardPlusGeometryGrid;
        auto &frames = particles ? particleForwardPlusResources : forwardPlusResources;
        for (uint32_t frameIndex = 0; frameIndex < frames.size(); ++frameIndex) {
            const auto &lights = owner.m_cameraCanonicalLights.Frame(frameIndex);
            const auto bindings = grid.GraphBindings(frameIndex, lights.capacityBytes);
            const std::string framePrefix = prefix + "/Frame" + std::to_string(frameIndex) + "/";
            for (size_t index = 0; index < bindings.size(); ++index) {
                const auto &use = lighting::ForwardPlusGraphBuffers[index];
                const auto &binding = bindings[index];
                const auto handle =
                    rg.ImportBuffer(framePrefix + use.name, binding.buffer, binding.byteSize, use.writes);
                rg.SetResourceInitialState(handle, rhi::TextureLayout::Undefined, use.initialAccess, use.initialStages);
                frames[frameIndex][index] = handle;
            }
        }
        const auto pass = rg.AddComputePass(prefix + "/Build", [&](auto &builder) {
            // View-local ForwardPlus grids feed this view's raster passes directly;
            // keep them in the same Graphics queue submission sequence.
            builder.SetQueueRole(rhi::QueueRole::Graphics);
            return vk::PassExecuteCallback{};
        });
        lighting::DeclareForwardPlusBuild(program, pass.id, frames, [graph, particles](const void *) {
            const uint32_t activeFrame =
                graph->m_backend->vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
            const glm::mat4 viewProjection = graph->m_cachedProj * graph->m_cachedView;
            return lighting::ForwardPlusGraphWork{
                particles ? &graph->m_forwardPlusParticleGrid : &graph->m_forwardPlusGeometryGrid,
                activeFrame,
                lighting::MakeForwardPlusGridConstants(graph->m_cachedProj, viewProjection),
            };
        });
    };
    addGridBuild(false, "ForwardPlus/Geometry");
    if (owner.m_forwardPlusParticlesRequired)
        addGridBuild(true, "ForwardPlus/Particles");
}

void SceneRenderGraph::BackendState::LoweringSession::LowerCopyPass(size_t passIndex, const GraphPassDesc &passDesc,
                                                                    const GraphCommandDesc &command,
                                                                    bool writesPersistent)
{
    auto transferView = owner.m_renderView;
    transferView.width = width;
    transferView.height = height;
    const auto transfer = PrepareGraphTransfer(owner.m_pythonGraphDesc, command, transferView);
    const auto graphHandle = [&](const std::string &name, bool texture) {
        return texture ? ResolveTextureHandle(name) : ResolveBufferHandle(name);
    };
    const auto source = graphHandle(transfer.source, transfer.ReadsTexture());
    const auto destination = graphHandle(transfer.destination, transfer.WritesTexture());
    auto *bindings = backend.graphBindings.get();
    const auto pass = bindings->AddTransferPass(passDesc.name, {});
    auto &program = backend.viewGraph.PreparedProgram();
    program.Declarations()[pass.id].sideEffect = passDesc.sideEffect || writesPersistent;
    const auto written = DeclareGraphTransfer(program, pass.id, transfer, source, destination);
    program.PassWork(pass.id).commands = MakeGraphTransferCommands(
        transfer, source, written, [bindings](GraphRes handle, bool texture) -> GraphTransferResource {
            if (texture)
                return bindings->ResolveRhiTexture(handle);
            return bindings->ResolveRhiBuffer(handle);
        });
    TrackAuthorPass(passIndex, passDesc, pass);
    if (transfer.WritesTexture() && written.id == backend.importedColorTarget.id)
        backbufferDirtySinceResolve = true;
}

void SceneRenderGraph::BackendState::LoweringSession::BindWorkPass(size_t passIndex, const GraphPassDesc &passDesc)
{
    SceneRenderGraph *graph = &owner;
    auto dispatchView = owner.m_renderView;
    dispatchView.width = width;
    dispatchView.height = height;
    auto &program = backend.viewGraph.PreparedProgram();
    DeclareAuthoredGraphWork(
        program, owner.m_pythonGraphDesc, passDesc, dispatchView, static_cast<uint32_t>(passIndex),
        {
            [&](const std::string &name, uint32_t dispatch) {
                const auto pass = backend.graphBindings->AddComputePass(name, {});
                TrackAuthorPass(passIndex, passDesc, pass, dispatch);
                return pass.id;
            },
            [&](const auto &access) {
                if (!access.IsTexture())
                    return ResolveBufferHandle(access.resource);
                const auto handle = ResolveTextureHandle(access.resource);
                if (texDescMap.at(access.resource)->role == GraphTextureRole::Transient)
                    backend.graphWorkTransientTextures.try_emplace(access.resource, handle);
                return handle;
            },
            [graph]() -> const RenderGraphWorkStorage & { return graph->m_graphWork; },
            [&](uint32_t pass) {
                // View-internal compute passes sit on the serial dependency chain between
                // raster passes of the same camera view; keep them on Graphics to eliminate
                // per-view cross-queue submissions and leave Compute free for simulation.
                program.Declarations()[pass].queue = static_cast<uint8_t>(rhi::QueueRole::Graphics);
                const auto &slots = frameBufferBindings[static_cast<size_t>(GraphFrameBuffer::ViewLights)].handles;
                if (!slots.front().IsValid())
                    return;
                auto &declaration = program.Declarations()[pass];
                const auto found =
                    std::find_if(declaration.reads.begin(), declaration.reads.end(),
                                 [&](const auto &access) { return access.resource.id == slots.front().id; });
                if (found == declaration.reads.end())
                    return;
                // Descriptors choose the active slot; the compiled plan covers all slot imports.
                auto read = *found;
                for (size_t slot = 1; slot < slots.size(); ++slot) {
                    read.resource = CurrentVersion(slots[slot]);
                    DeclareGraphBufferRead(declaration, read);
                }
            },
        });
}

bool SceneRenderGraph::BackendState::LoweringSession::CanFuseDeferredColor(const GraphPassDesc &lighting,
                                                                           const GraphCommandDesc &command,
                                                                           const RasterPassState &rt,
                                                                           const GraphRasterPassPlan &plan) const
{
    return lighting.name == "DeferredLightingPass" && command.shaderName == "infernux/internal/deferred_lighting" &&
           !lighting.sideEffect && lighting.events.empty() && !command.depthTest && !command.depthWrite &&
           msaaSamplesRhi == rhi::SampleCount::One && rt.writesBackbuffer && rt.colorTargets.size() == 1 &&
           plan.depth.empty() && plan.colorResolve.empty() &&
           std::none_of(plan.bufferAccesses.begin(), plan.bufferAccesses.end(),
                        [](const auto &use) { return use.write; });
}

size_t SceneRenderGraph::BackendState::LoweringSession::FirstDeferredContinuation(size_t lightingIndex,
                                                                                  const GraphPassDesc &lighting) const
{
    const auto &passes = owner.m_pythonGraphDesc.passes;
    const size_t next = lightingIndex + 1;
    if (next == passes.size() || !std::binary_search(owner.m_emptyDeferredFallbackPasses.begin(),
                                                     owner.m_emptyDeferredFallbackPasses.end(), next))
        return next;
    const auto &fallback = passes[next];
    return fallback.writeColors == lighting.writeColors &&
                   (!cameraClearOverride || cameraClearOverride->name != fallback.name)
               ? next + 1
               : passes.size();
}

std::optional<SceneRenderGraph::BackendState::LoweringSession::DeferredSkybox>
SceneRenderGraph::BackendState::LoweringSession::FindDeferredSkybox(size_t lightingIndex, const GraphPassDesc &lighting,
                                                                    const GraphCommandDesc &command,
                                                                    const RasterPassState &rt,
                                                                    const GraphRasterPassPlan &plan) const
{
    if (!backend.hasSkyboxDraws || !CanFuseDeferredColor(lighting, command, rt, plan))
        return std::nullopt;

    const auto &passes = owner.m_pythonGraphDesc.passes;
    const auto skyIndex = FirstDeferredContinuation(lightingIndex, lighting);
    if (skyIndex == passes.size())
        return std::nullopt;

    const auto &sky = passes[skyIndex];
    const auto *skyCommand = sky.PrimaryCommand();
    // Keep the lighting pass's author identity. An independently observable sky pass stays separate.
    if (sky.name != "SkyboxPass" || sky.type != GraphPassType::Raster || sky.commands.size() != 1 || !skyCommand ||
        skyCommand->type != GraphCommandType::DrawSkybox || !skyCommand->inputBindings.empty() ||
        sky.writeColors != lighting.writeColors || sky.readTextures.size() != 1 || !sky.writeDepth.empty() ||
        !sky.resolveColor.empty() || sky.clearColor || sky.clearDepth || sky.sideEffect || !sky.events.empty() ||
        !sky.bufferAccesses.empty() || !sunMasks[skyIndex].empty() ||
        (cameraClearOverride && cameraClearOverride->name == sky.name) ||
        owner.m_drawTextureInputs.find(sky.name) != owner.m_drawTextureInputs.end() ||
        backend.pythonCallbacks.find(sky.name) == backend.pythonCallbacks.end())
        return std::nullopt;

    const auto &depthName = sky.readTextures.front();
    const auto texture = texDescMap.find(depthName);
    const auto material = owner.m_pythonMaterialPasses.find(sky.name);
    if (texture == texDescMap.end() || !texture->second->IsViewDepth() ||
        (skyIndex > lightingIndex + 1 && passes[lightingIndex + 1].writeDepth != depthName) ||
        material == owner.m_pythonMaterialPasses.end() || !material->second.depthReadOnly ||
        material->second.depthFormat != rhi::PixelFormat::D32SFloat)
        return std::nullopt;

    const auto depth = ResolveTextureHandle(depthName);
    if (!depth.IsValid() || depth.version == 0)
        return std::nullopt;
    return DeferredSkybox{skyIndex, depth};
}

bool SceneRenderGraph::BackendState::LoweringSession::CanOmitSkybox(size_t passIndex, const GraphPassDesc &pass,
                                                                    const GraphCommandDesc *command,
                                                                    GraphRes earlierColorWrite) const
{
    if (backend.hasSkyboxDraws || !command || command->type != GraphCommandType::DrawSkybox ||
        pass.type != GraphPassType::Raster || pass.commands.size() != 1 || pass.sideEffect || !pass.events.empty() ||
        !pass.bufferAccesses.empty() || !pass.writeDepth.empty() || !pass.resolveColor.empty() || pass.clearColor ||
        pass.clearDepth || (cameraClearOverride && cameraClearOverride->name == pass.name) ||
        lastBackbufferWriterPassIndex == passIndex)
        return false;

    // A load-only write can reuse the previous camera color version. A sky
    // layer with its own clear or resolve still produces an image without draws.
    if (pass.writeColors.size() != 1 || pass.writeColors.front().first != 0)
        return false;
    const auto &name = pass.writeColors.front().second;
    const auto texture = texDescMap.find(name);
    const auto color = ResolveTextureHandle(name);
    return texture != texDescMap.end() && texture->second->IsViewColor() &&
           (color.version != 0 || (earlierColorWrite.IsValid() && color == earlierColorWrite));
}

bool SceneRenderGraph::BackendState::LoweringSession::CanOmitEmptyCameraContent(size_t passIndex,
                                                                                const GraphPassDesc &pass,
                                                                                const GraphCommandDesc *command) const
{
    if (!command || pass.type != GraphPassType::Raster || pass.commands.size() != 1 || pass.sideEffect ||
        !pass.events.empty() || !pass.bufferAccesses.empty() || !pass.readTextures.empty() ||
        !pass.resolveColor.empty() || pass.clearColor || pass.clearDepth ||
        (cameraClearOverride && cameraClearOverride->name == pass.name) || lastBackbufferWriterPassIndex == passIndex)
        return false;
    const bool emptyWorld = pass.name == "_WorldUI" && command->type == GraphCommandType::DrawWorldUI &&
                            backend.emptyWorldUI && !pass.writeDepth.empty() &&
                            texDescMap.at(pass.writeDepth)->IsViewDepth() &&
                            ResolveTextureHandle(pass.writeDepth).version != 0;
    const bool emptyCamera = pass.name == "_ScreenUI_Camera" && command->type == GraphCommandType::DrawScreenUI &&
                             command->screenUIList == 0 && backend.emptyCameraUI && pass.writeDepth.empty();
    if ((!emptyWorld && !emptyCamera) || pass.writeColors.size() != 1 || pass.writeColors.front().first != 0)
        return false;
    const auto &color = pass.writeColors.front().second;
    return texDescMap.at(color)->IsViewColor() && ResolveTextureHandle(color).version != 0;
}

std::optional<SceneRenderGraph::BackendState::LoweringSession::DeferredTransparent>
SceneRenderGraph::BackendState::LoweringSession::FindDeferredTransparent(
    size_t lightingIndex, const GraphPassDesc &lighting, const GraphCommandDesc &command, const RasterPassState &rt,
    const GraphRasterPassPlan &plan, const std::optional<DeferredSkybox> &sky) const
{
    if (!CanFuseDeferredColor(lighting, command, rt, plan) || lighting.writeColors.size() != 1)
        return std::nullopt;

    const auto &graph = owner.m_pythonGraphDesc;
    const auto first = FirstDeferredContinuation(lightingIndex, lighting);
    size_t index = sky ? sky->passIndex + 1 : first;
    if (!sky && index < graph.passes.size() &&
        CanOmitSkybox(index, graph.passes[index], graph.passes[index].PrimaryCommand(), rt.primaryColorTarget))
        ++index;
    if (index == graph.passes.size())
        return std::nullopt;

    const auto &transparent = graph.passes[index];
    const auto *draw = transparent.PrimaryCommand();
    if (transparent.name != "TransparentPass" || transparent.type != GraphPassType::Raster ||
        transparent.commands.size() != 1 || !draw || draw->type != GraphCommandType::DrawRenderers ||
        !IsForwardPlusMaterialPass(draw->shaderTarget) || draw->sortMode != "back_to_front" ||
        draw->rendererSelection || draw->overrideMaterialValue || !draw->overrideMaterial.empty() ||
        !draw->inputBindings.empty() || transparent.writeColors != lighting.writeColors ||
        !transparent.writeDepth.empty() || !transparent.resolveColor.empty() || transparent.clearColor ||
        transparent.clearDepth || transparent.sideEffect || !transparent.events.empty() ||
        !transparent.bufferAccesses.empty() || (cameraClearOverride && cameraClearOverride->name == transparent.name) ||
        lastBackbufferWriterPassIndex == index || !backend.pythonCallbacks.count(transparent.name))
        return std::nullopt;
    if ((owner.m_particleDrawRegistry &&
         !owner.m_particleDrawRegistry->SnapshotShared(draw->queueMin, draw->queueMax)->empty()) ||
        std::any_of(owner.m_materialBufferReads.begin(), owner.m_materialBufferReads.end(),
                    [&](const auto &read) { return read.passName == transparent.name; }))
        return std::nullopt;

    const auto nextPlan = PrepareRaster(transparent, index);
    const auto depth = ResolveTextureHandle(nextPlan.depth);
    const auto material = owner.m_pythonMaterialPasses.find(transparent.name);
    if (nextPlan.attachments.width != rt.attachments.width || nextPlan.attachments.height != rt.attachments.height ||
        nextPlan.attachments.colors[0].load != rhi::AttachmentLoad::Load || !nextPlan.attachments.depth.readOnly ||
        !depth.IsValid() || depth.version == 0 || !texDescMap.at(nextPlan.depth)->IsViewDepth() ||
        (first > lightingIndex + 1 && graph.passes[lightingIndex + 1].writeDepth != nextPlan.depth) ||
        material == owner.m_pythonMaterialPasses.end() || !material->second.depthReadOnly ||
        material->second.depthFormat != rhi::PixelFormat::D32SFloat || material->second.samples != msaaSamplesRhi ||
        material->second.colorFormats.size() != 1 ||
        material->second.colorFormats.front() !=
            texDescMap.at(nextPlan.colorOutputs[0])->EffectiveFormat(owner.m_renderView) ||
        (sky && (sky->depth != depth ||
                 !material->second.MatchesRenderingSignature(
                     owner.m_pythonMaterialPasses.at(graph.passes[sky->passIndex].name).RenderingSignature()))))
        return std::nullopt;

    const auto &bindings = *backend.graphBindings;
    const auto outputImage = bindings.ResolveRhiTexture(rt.primaryColorTarget);
    const auto depthImage = bindings.ResolveRhiTexture(depth);
    DeferredTransparent result{
        index, depth, ResolveTextureHandle(nextPlan.viewShadow), ResolveTextureHandle(nextPlan.sunShadowMask), {}};
    for (const auto &read : nextPlan.textureReads) {
        const auto handle = ResolveTextureHandle(read.name);
        if (!handle.IsValid())
            continue;
        const auto image = bindings.ResolveRhiTexture(handle);
        if (handle.id == rt.primaryColorTarget.id || handle.id == depth.id ||
            (image.IsValid() && (image == outputImage || image == depthImage)))
            return std::nullopt;
        result.textureReads.push_back({handle, read.depth});
    }
    const auto inputs = owner.m_drawTextureInputs.find(transparent.name);
    if (inputs != owner.m_drawTextureInputs.end())
        for (const auto &input : inputs->second) {
            const auto image = input->color->GetTexture();
            if (image == outputImage || image == depthImage)
                return std::nullopt;
        }
    return result;
}

bool SceneRenderGraph::BackendState::LoweringSession::LowerFullscreenQuadPass(
    size_t passIndex, const GraphPassDesc &passDesc, const GraphCommandDesc &command, bool writesPersistent,
    const RasterPassState &rt, const GraphRasterPassPlan &plan)
{
    SceneRenderGraph *graph = &owner;
    const auto authorProgram = command.fullscreenProgram;
    if (!authorProgram)
        return false;
    owner.m_graphShaderIdentifiers.insert(authorProgram->assetGuid);
    if (const auto *specialization = backend.FullscreenSpecialization(owner.m_pythonGraphDesc, passDesc)) {
        owner.m_graphShaderIdentifiers.insert(specialization);
        auto guid = ResolveFullscreenShaderGuid(specialization);
        if (!guid.empty())
            owner.m_graphShaderIdentifiers.insert(std::move(guid));
    }
    GraphFullscreenBindings fullscreenBindings;
    try {
        fullscreenBindings = PrepareGraphFullscreenBindings(owner.m_pythonGraphDesc, passDesc, command, *authorProgram);
    } catch (const std::invalid_argument &error) {
        INXLOG_ERROR("SceneRenderGraph: fullscreen program rejected: ", error.what());
        owner.m_rejectedGraphSourceRevision = owner.m_pythonGraphSourceRevision;
        owner.m_needsRebuild = false;
        owner.m_needsCompile = false;
        return false;
    }
    struct FullscreenReadResource
    {
        GraphRes handle;
        std::array<GraphRes, EngineConfig::kFrameSlotCapacity> frameHandles{};
        std::optional<GraphFullscreenBufferSource> bufferSource;
        std::decay_t<decltype(fullscreenBindings.inputs[0].bufferLayout)> bufferLayout{};
        GraphFrameBuffer frameBuffer = GraphFrameBuffer::Count;
        rhi::PixelFormat format = rhi::PixelFormat::Undefined;
        bool depthRead = false;
        bool storageBuffer = false;
        bool frameLocal = false;
        const bool *historyValidity = nullptr;
        uint64_t byteOffset = 0;
        uint64_t byteSize = 0;
        uint32_t dataByteOffset = 0;
        rhi::SamplerHandle sampler;
    };
    const auto &declaredInputs = fullscreenBindings.inputs;
    std::vector<FullscreenReadResource> fsReadInputs;
    fsReadInputs.reserve(declaredInputs.size());
    const uint32_t viewSampleCount = static_cast<uint32_t>(msaaSamplesRhi);
    for (const auto &reflected : declaredInputs) {
        if (const auto *description = reflected.buffer) {
            const auto *frameBinding = description->HasFrameBuffer()
                                           ? &frameBufferBindings[static_cast<size_t>(description->frameBuffer)]
                                           : nullptr;
            const uint64_t inputByteSize = frameBinding ? frameBinding->byteSize : description->byteSize;
            const auto &capabilities = vkCore->GetDeviceContext().GetRhiDevice().GetCapabilities();
            const auto range = reflected.bufferLayout.BindRange(*description, inputByteSize, capabilities);
            FullscreenReadResource input{};
            input.handle = ResolveBufferHandle(description->name);
            input.bufferSource = GraphFullscreenBufferSource{
                static_cast<uint32_t>(description - owner.m_pythonGraphDesc.buffers.data())};
            input.bufferLayout = reflected.bufferLayout;
            input.frameBuffer = description->frameBuffer;
            input.format = rhi::PixelFormat::Undefined;
            input.storageBuffer = true;
            input.byteOffset = range.offset;
            input.byteSize = range.size;
            input.dataByteOffset = range.dataOffset;
            input.frameLocal = description->frameBuffer == GraphFrameBuffer::ViewLights;
            if (input.frameLocal)
                input.frameHandles = frameBinding->handles;
            fsReadInputs.push_back(input);
            continue;
        }
        const auto &texture = *reflected.texture;
        const auto &name = texture.name;
        const auto source = ResolveTextureHandle(name);
        auto format = texture.EffectiveFormat(owner.m_renderView);
        rhi::SamplerHandle sampler;
        if (texture.IsSampledImport() || texture.role == GraphTextureRole::Persistent) {
            const auto &imported = owner.m_importedTextureBindings.at(name);
            format = imported.format;
            sampler = imported.sampler;
        }
        GraphFullscreenTextureUse use{};
        try {
            use = ResolveGraphFullscreenTexture(reflected, format, viewSampleCount);
        } catch (const std::invalid_argument &error) {
            throw std::invalid_argument("Fullscreen pass '" + passDesc.name + "': " + error.what());
        }
        if (use.resolve == GraphSampleResolve::None) {
            FullscreenReadResource input{};
            if (reflected.history)
                input.historyValidity = &backend.viewGraph.TemporalHistories().Entries().at(texture.temporalKey).valid;
            input.handle = source;
            input.format = use.sampledFormat;
            input.depthRead = texture.IsDepth();
            input.sampler = sampler;
            fsReadInputs.push_back(input);
            continue;
        }
        const auto extent = texture.ResolveExtent(width, height);
        if (use.resolve == GraphSampleResolve::Depth) {
            if (!owner.m_sceneDepthResolveSupported) {
                INXLOG_ERROR("SceneRenderGraph: sampled MSAA depth resolve is unavailable for pass '", passDesc.name,
                             "'");
                return false;
            }
            FullscreenReadResource input{};
            input.handle = ResolveSampledDepth(source, extent, use.sourceSamples);
            input.format = use.sampledFormat;
            fsReadInputs.push_back(input);
            continue;
        }
        const bool viewColor = texture.IsViewColor();
        auto resolved = viewColor ? CurrentVersion(backend.importedResolveTarget) : GraphRes{};
        if (!viewColor || backbufferDirtySinceResolve || !resolved.IsValid()) {
            resolved = ResolveSampledTexture(source, resolved, extent, use.sourceSamples, use.sampledFormat,
                                             GraphResolveEncoding::ColorTransfer);
            if (viewColor)
                backbufferDirtySinceResolve = false;
        }
        FullscreenReadResource input{};
        input.handle = resolved;
        input.format = use.sampledFormat;
        fsReadInputs.push_back(input);
    }

    FullscreenRenderer *fsRenderer = &owner.m_fullscreenRenderer;
    std::string shaderName = command.shaderName;
    std::string parameterBlock = command.parameterBlock;
    const auto fsDepthTarget = rt.attachments.depth.readOnly ? GraphRes{} : rt.declaredDepth;
    const auto fsReadOnlyDepth = rt.attachments.depth.readOnly ? rt.declaredDepth : GraphRes{};
    GraphRes fsWrittenDepthVersion;

    const auto fsPassWidth = rt.attachments.width;
    const auto fsPassHeight = rt.attachments.height;
    GraphRes resolveTarget = rt.resolveTarget;
    bool fusedFinalBackbufferResolve = false;
    if (!resolveTarget.IsValid() && lastBackbufferWriterPassIndex == passIndex && rt.writesBackbuffer &&
        rt.colorTargets.size() == 1 && rt.colorTargets.count(0) == 1 && fsPassWidth == width &&
        fsPassHeight == height && backend.importedResolveTarget.IsValid() &&
        std::none_of(fsReadInputs.begin(), fsReadInputs.end(), [&](const auto &input) {
            return !input.storageBuffer && input.handle.id == backend.importedResolveTarget.id;
        })) {
        resolveTarget = CurrentVersion(backend.importedResolveTarget);
        fusedFinalBackbufferResolve = true;
    }

    auto fullscreenPipeline = owner.m_fullscreenPassPipelines[passIndex];
    const GraphPassDesc *skyboxPass = nullptr;
    ScenePassRenderCallback skyboxCallback;
    const GraphPassDesc *transparentPass = nullptr;
    ScenePassRenderCallback transparentCallback;
    std::optional<DeferredSkybox> sky;
    std::optional<DeferredTransparent> transparent;
    GraphRes continuedDepth;
    const auto samplesDepth = [&](GraphRes depth) {
        return std::any_of(fsReadInputs.begin(), fsReadInputs.end(),
                           [&](const auto &input) { return input.depthRead && input.handle == depth; });
    };
    const bool samplesColorOutput = std::any_of(fsReadInputs.begin(), fsReadInputs.end(), [&](const auto &input) {
        return !input.storageBuffer && input.handle.id == rt.primaryColorTarget.id;
    });
    if (!samplesColorOutput) {
        sky = FindDeferredSkybox(passIndex, passDesc, command, rt, plan);
        if (sky && !samplesDepth(sky->depth))
            sky.reset();
        transparent = FindDeferredTransparent(passIndex, passDesc, command, rt, plan, sky);
        if (transparent && !samplesDepth(transparent->depth))
            transparent.reset();
        if (sky) {
            skyboxPass = &owner.m_pythonGraphDesc.passes[sky->passIndex];
            continuedDepth = sky->depth;
            skyboxCallback = backend.pythonCallbacks.at(skyboxPass->name);
            loweredSkyboxPassIndex = sky->passIndex;
        }
        if (transparent) {
            transparentPass = &owner.m_pythonGraphDesc.passes[transparent->passIndex];
            continuedDepth = transparent->depth;
            transparentCallback = backend.pythonCallbacks.at(transparentPass->name);
            if (transparent->shadowMap.IsValid())
                backend.shadowMapInputHandle = transparent->shadowMap;
            loweredTransparentPassIndex = transparent->passIndex;
        }
    }
    const auto *lastDraw = transparentPass ? transparentPass : skyboxPass;
    if (lastDraw) {
        const auto &attachments = owner.m_pythonMaterialPasses.at(lastDraw->name);
        fullscreenPipeline = vkCore->GetFullscreenPipelineCache()->PreparePipeline(
            GraphFullscreenPipelineKey(passDesc, command, attachments, authorProgram));
    }

    if (!fullscreenPipeline->Entry().pipeline.IsValid())
        owner.m_pendingFullscreenPipelines.push_back(fullscreenPipeline);
    const auto sunMaskInput = rt.sunMaskInput;
    const auto transparentSunMask = transparent ? transparent->sunMask : GraphRes{};
    const auto &color = rt.attachments.colors[0];
    const bool sideEffect = passDesc.sideEffect || writesPersistent;

    const auto pass = backend.graphBindings->AddPass(lastDraw ? lastDraw->name : passDesc.name, [&](auto &builder) {
        builder.SetSideEffect(sideEffect);
        DeclareRasterBuffers(builder, plan);
        if (lastDraw)
            builder.ReadRendererList(backend.visibleRendererList);
        if (skyboxPass)
            backend.DeclareMaterialBufferReads(builder, skyboxPass->name);
        if (transparent) {
            // The inputs are transitioned before the rendering scope starts;
            // only the later transparent draw samples its material textures.
            for (const auto &read : transparent->textureReads)
                read.Declare(builder);
            if (const auto inputs = owner.m_drawTextureInputs.find(transparentPass->name);
                inputs != owner.m_drawTextureInputs.end()) {
                for (const auto &generation : inputs->second) {
                    const auto resources = backend.graphBindings->ImportRenderTexture(
                        "__DrawTexture/" + generation->sampledColor->GetSourceId(), generation);
                    builder.Read(generation->multisampleColor ? resources.resolve : resources.color,
                                 rhi::RenderTextureSampleStages);
                }
            }
        }
        for (const auto &input : fsReadInputs) {
            if (input.storageBuffer) {
                if (input.frameLocal) {
                    for (const auto handle : input.frameHandles) {
                        if (handle.IsValid())
                            builder.ReadStorageBuffer(handle, rhi::PipelineStage::FragmentShader);
                    }
                } else {
                    builder.ReadStorageBuffer(input.handle, rhi::PipelineStage::FragmentShader);
                }
            } else if (input.depthRead) {
                builder.ReadSampledDepth(input.handle);
            } else {
                builder.Read(input.handle);
            }
        }
        for (const auto &read : plan.textureReads) {
            const bool reflected = std::any_of(declaredInputs.begin(), declaredInputs.end(), [&](const auto &input) {
                return input.texture && input.texture->name == read.name;
            });
            if (!reflected)
                SampledTextureBinding{ResolveTextureHandle(read.name), read.depth}.Declare(builder);
        }
        for (const auto &[slot, target] : rt.colorTargets)
            builder.WriteColor(target, slot);
        if (resolveTarget.IsValid())
            builder.WriteResolve(resolveTarget);
        if (fsDepthTarget.IsValid())
            fsWrittenDepthVersion = builder.WriteDepth(fsDepthTarget);
        else if (fsReadOnlyDepth.IsValid())
            builder.ReadDepth(fsReadOnlyDepth);
        else if (continuedDepth.IsValid())
            builder.ReadDepth(continuedDepth);
        switch (color.load) {
        case rhi::AttachmentLoad::Load:
            break;
        case rhi::AttachmentLoad::Clear:
            builder.SetClearColor(color.clear[0], color.clear[1], color.clear[2], color.clear[3]);
            break;
        case rhi::AttachmentLoad::Discard:
            builder.DiscardPreviousColor();
            break;
        }
        if (rt.attachments.depth.load == rhi::AttachmentLoad::Clear && fsDepthTarget.IsValid())
            builder.SetClearDepth(rt.attachments.depth.clear, 0);
        builder.SetRenderArea(fsPassWidth, fsPassHeight);
        auto drawFullscreen = [graph, fsReadInputs, shaderName, fullscreenPipeline, parameterBlock, sunMaskInput,
                               fsRenderer, authorParameters = std::move(fullscreenBindings.parameters)](auto &ctx) {
            FullscreenResourceInput inputsStack[8] = {};
            FullscreenResourceInput *inputs = inputsStack;
            if (fsReadInputs.size() > std::size(inputsStack)) {
                thread_local std::vector<FullscreenResourceInput> scratch;
                scratch.assign(fsReadInputs.size(), {});
                inputs = scratch.data();
            }
            const uint32_t inputCount = static_cast<uint32_t>(fsReadInputs.size());
            for (uint32_t i = 0; i < inputCount; ++i) {
                const auto &input = fsReadInputs[i];
                if (input.storageBuffer) {
                    auto resource = input.handle;
                    auto byteSize = input.byteSize;
                    if (input.frameLocal) {
                        const auto slot =
                            graph->m_backend->vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
                        resource = input.frameHandles[slot];
                        byteSize = graph->m_cameraCanonicalLights.Frame(slot).capacityBytes;
                    } else if (input.bufferSource && input.frameBuffer != GraphFrameBuffer::Count) {
                        uint64_t liveByteSize = 0;
                        if (input.frameBuffer == GraphFrameBuffer::WorldRayGeometry && graph->m_worldRayBuffers[0])
                            liveByteSize = graph->m_worldRayBuffers[0]->GetByteSize();
                        else if (input.frameBuffer == GraphFrameBuffer::WorldRayMeshes && graph->m_worldRayBuffers[1])
                            liveByteSize = graph->m_worldRayBuffers[1]->GetByteSize();
                        else if (input.frameBuffer == GraphFrameBuffer::WorldRayLitMaterials &&
                                 graph->m_worldRayMaterial && graph->m_worldRayMaterial->materials)
                            liveByteSize = graph->m_worldRayMaterial->materials->GetByteSize();
                        else if (input.frameBuffer == GraphFrameBuffer::WorldSurfaces && graph->m_worldSurfaceBuffer)
                            liveByteSize = graph->m_worldSurfaceBuffer->GetByteSize();
                        if (liveByteSize > 0) {
                            const auto &capabilities =
                                graph->m_backend->vkCore->GetDeviceContext().GetRhiDevice().GetCapabilities();
                            byteSize = input.bufferLayout
                                           .BindRange(input.bufferSource->Resolve(graph->m_pythonGraphDesc),
                                                      liveByteSize, capabilities)
                                           .size;
                        }
                    }
                    inputs[i].buffer = ctx.GetBufferHandle(resource);
                    inputs[i].byteOffset = input.byteOffset;
                    inputs[i].byteSize = byteSize;
                    inputs[i].dataByteOffset = input.dataByteOffset;
                    if (!inputs[i].buffer.IsValid()) {
                        INXLOG_ERROR("FullscreenQuad '", shaderName, "': input buffer is unavailable at binding ", i);
                        return;
                    }
                    continue;
                }
                inputs[i].view = ctx.GetTextureView(input.handle);
                inputs[i].sampler = input.sampler;
                inputs[i].format = input.format;
                inputs[i].depthRead = input.depthRead;
                inputs[i].historyValid = input.historyValidity && *input.historyValidity;
                if (!inputs[i].view.IsValid()) {
                    INXLOG_ERROR("FullscreenQuad '", shaderName, "': input texture view is unavailable at binding ", i);
                    return;
                }
            }
            const auto &entry = fullscreenPipeline->Entry();
            const auto *values =
                parameterBlock.empty() ? nullptr : graph->m_submittedParameterBlocks.at(parameterBlock).values->data();
            const auto &frame = graph->m_backend->perViewFrames[graph->m_backend->vkCore->GetCurrentFrameSlot()];
            const auto *perView = &frame.fullscreenBindings;
            FullscreenViewBindings passBindings;
            if (sunMaskInput.IsValid()) {
                passBindings = *perView;
                passBindings.textures[kSunShadowMaskViewBinding] =
                    SunShadowMaskBinding(ctx.GetTextureView(sunMaskInput));
                perView = &passBindings;
            }
            const FullscreenViewResources viewResources{
                {0, rhi::BindingType::UniformBuffer, frame.globals.buffer, 0, sizeof(EngineGlobalsUBO)},
                perView,
            };
            try {
                fsRenderer->DrawProgram(ctx.GetGraphicsCommandEncoder(), entry, inputs, authorParameters, values,
                                        viewResources);
            } catch (const std::runtime_error &error) {
                throw std::runtime_error(shaderName + ": " + error.what());
            }
        };
        return [graph, drawFullscreen = std::move(drawFullscreen), skyboxCallback = std::move(skyboxCallback),
                transparentCallback = std::move(transparentCallback), transparentSunMask,
                rendererListHandle = backend.visibleRendererList, fsPassWidth, fsPassHeight](auto &ctx) {
            if (!skyboxCallback && !transparentCallback) {
                drawFullscreen(ctx);
                return;
            }
            {
                const auto timing = ctx.TimeDraw("DeferredColor/Lighting");
                drawFullscreen(ctx);
            }
            const auto *rendererList = ctx.GetRendererList(rendererListHandle);
            if (!rendererList || rendererList->Empty())
                return;
            auto *core = graph->m_backend->vkCore;
            const auto *drawCalls = &rendererList->DrawCalls();
            if (!core->UsesDrawCalls(drawCalls))
                core->SetDrawCalls(drawCalls);
            if (skyboxCallback) {
                const auto timing = ctx.TimeDraw("DeferredColor/Skybox");
                skyboxCallback(ctx, fsPassWidth, fsPassHeight, graph->GetSunMaskViewGroup({}, false));
            }
            if (transparentCallback) {
                const auto timing = ctx.TimeDraw("DeferredColor/Transparent");
                const auto mask =
                    transparentSunMask.IsValid() ? ctx.GetTextureView(transparentSunMask) : rhi::TextureViewHandle{};
                transparentCallback(ctx, fsPassWidth, fsPassHeight, graph->GetSunMaskViewGroup(mask, false));
            }
        };
    });
    if (GraphPassUsesForwardPlus(passDesc) || (transparentPass && GraphPassUsesForwardPlus(*transparentPass)))
        lighting::DeclareForwardPlusRead(backend.viewGraph.PreparedProgram().Declarations()[pass.id],
                                         forwardPlusResources);
    TrackAuthorPass(passIndex, passDesc, pass);
    if (lastDraw)
        backend.deferredColorScope =
            BackendState::DeferredColorScope{pass.id, passIndex, loweredSkyboxPassIndex, loweredTransparentPassIndex};
    if (sharedDepth.IsValid() && sharedDepth.id == fsWrittenDepthVersion.id) {
        sharedDepth = fsWrittenDepthVersion;
        backend.importedDepthTarget = sharedDepth;
    }
    if (rt.writesBackbuffer)
        backbufferDirtySinceResolve = !fusedFinalBackbufferResolve;
    return true;
}

bool SceneRenderGraph::BackendState::LoweringSession::LowerSelectiveWorldUIPasses(
    size_t passIndex, const GraphPassDesc &passDesc, const GraphCommandDesc &command,
    const WorldUIDepthReplay &worldUIOpaqueSource, bool writesPersistent, const RasterPassState &rt,
    const GraphRasterPassPlan &plan)
{
    if (!rt.primaryColorTarget.IsValid() || !sharedDepth.IsValid() || rt.colorTargets.size() != 1 ||
        rt.colorTargets.begin()->first != 0) {
        INXLOG_ERROR("Selective World UI requires one existing color target and scene depth");
        owner.RejectWorldUIDepth(passDesc);
        return false;
    }
    SceneRenderGraph *graph = &owner;
    InxVkCoreModular *localVkCore = vkCore;
    const uint32_t w = width;
    const uint32_t h = height;
    const auto worldUIDepthRuns = owner.m_screenUIRenderer->GetWorldDepthRuns(
        owner.m_drawView, cameraWorldUIMask & command.worldUILayerMask, owner.m_worldUISnapshot);
    auto opaqueCommand = worldUIOpaqueSource.draw;
    opaqueCommand.materialFilter = worldUIOpaqueSource.CombinedFilter();
    const bool splitDeferred = !worldUIOpaqueSource.fallbackPassName.empty();
    auto replayPipeline = owner.m_pythonMaterialPasses.at(worldUIOpaqueSource.passName);
    const auto uiMaterialPass = owner.m_pythonMaterialPasses.at(passDesc.name);
    const uint32_t worldUILayerMask = command.worldUILayerMask;
    replayPipeline.target = ShaderCompileTarget::Depth;
    replayPipeline.colorFormats.clear();
    replayPipeline.depthReadOnly = false;
    std::vector<GraphRes> replayTextureReads;
    const auto collectTextureReads = [&](const std::string &name) {
        const auto inputs = owner.m_drawTextureInputs.find(name);
        if (inputs == owner.m_drawTextureInputs.end())
            return;
        for (const auto &generation : inputs->second) {
            const auto resources = backend.graphBindings->ImportRenderTexture(
                "__DrawTexture/" + generation->sampledColor->GetSourceId(), generation);
            const auto read = generation->multisampleColor ? resources.resolve : resources.color;
            if (std::none_of(replayTextureReads.begin(), replayTextureReads.end(),
                             [&](const auto &other) { return other.id == read.id; }))
                replayTextureReads.push_back(read);
        }
    };
    collectTextureReads(worldUIOpaqueSource.passName);
    if (splitDeferred)
        collectTextureReads(worldUIOpaqueSource.fallbackPassName);
    std::unordered_map<uint64_t, GraphRes> alternateDepths;
    for (const auto &run : worldUIDepthRuns) {
        const uint64_t excludedId = run.ignoredOccluderId;
        if (!excludedId || alternateDepths.count(excludedId))
            continue;
        const std::string replayName = passDesc.name + "/Exclude/" + std::to_string(excludedId);
        auto alternateDepth = backend.graphBindings->RegisterTransientTexture(
            replayName + "/Depth", w, h, rhi::ToVkFormat(depthFormatRhi), rhi::ToVkSampleCount(msaaSamplesRhi));
        GraphRes writtenAlternateDepth;
        const auto replay = backend.graphBindings->AddPass(replayName, [&](auto &builder) {
            builder.ReadRendererList(backend.visibleRendererList);
            backend.DeclareMaterialBufferReads(builder, worldUIOpaqueSource.passName);
            if (splitDeferred)
                backend.DeclareMaterialBufferReads(builder, worldUIOpaqueSource.fallbackPassName);
            for (const auto texture : replayTextureReads)
                builder.Read(texture, rhi::PipelineStage::VertexShader | rhi::PipelineStage::FragmentShader);
            writtenAlternateDepth = builder.WriteDepth(alternateDepth);
            builder.SetRenderArea(w, h);
            builder.SetClearDepth(0.0f, 0);
            return [graph, localVkCore, opaqueCommand, replayPipeline, splitDeferred, excludedId, w, h](auto &ctx) {
                const auto *list = ctx.GetRendererList(graph->m_backend->visibleRendererList);
                const auto *draws = list ? &list->DrawCalls() : nullptr;
                if (!localVkCore->UsesDrawCalls(draws))
                    localVkCore->SetDrawCalls(draws);
                const auto drawDepth = [&](GraphMaterialFilter filter) {
                    localVkCore->DrawSceneFiltered(ctx.GetCommandBuffer(), w, h, graph->GetPerViewBindGroup(),
                                                   graph->m_backend->GetViewGlobalsBinding(), graph->m_drawView,
                                                   RenderDrawSet::Scene, opaqueCommand.queueMin, opaqueCommand.queueMax,
                                                   opaqueCommand.sortMode, "", opaqueCommand.passTag, &replayPipeline,
                                                   filter, nullptr, excludedId, true);
                };
                // Keep the original depth-test order and clear the attachment just once.
                if (splitDeferred) {
                    drawDepth(GraphMaterialFilter::DeferredCompatible);
                    drawDepth(GraphMaterialFilter::DeferredUnsupported);
                } else {
                    drawDepth(opaqueCommand.materialFilter);
                }
            };
        });
        owner.m_worldUIDepthPipelinePasses.emplace(replay.id,
                                                   WorldUIDepthPipelinePass{replayPipeline, opaqueCommand, excludedId});
        alternateDepths.emplace(excludedId, writtenAlternateDepth);
    }

    GraphRes currentColor = rt.primaryColorTarget;
    const bool sideEffect = passDesc.sideEffect || writesPersistent;
    for (size_t runIndex = 0; runIndex < worldUIDepthRuns.size(); ++runIndex) {
        const auto run = worldUIDepthRuns[runIndex];
        const auto runDepth =
            run.ignoredOccluderId ? alternateDepths.at(run.ignoredOccluderId) : CurrentVersion(sharedDepth);
        const std::string runName = passDesc.name + "/Run/" + std::to_string(runIndex);
        const bool lastRun = runIndex + 1 == worldUIDepthRuns.size();
        GraphRes writtenColor;
        const auto pass = backend.graphBindings->AddPass(runName, [&](auto &builder) {
            builder.SetSideEffect(sideEffect);
            DeclareRasterBuffers(builder, plan);
            builder.ReadDepth(runDepth);
            for (const auto &read : rt.textureReads)
                read.Declare(builder);
            for (const auto texture : rt.drawTextureReads)
                builder.Read(texture, rhi::PipelineStage::VertexShader | rhi::PipelineStage::FragmentShader);
            writtenColor = builder.WriteColor(currentColor, 0);
            if (lastRun && rt.resolveTarget.IsValid())
                builder.WriteResolve(rt.resolveTarget);
            builder.SetRenderArea(w, h);
            return [graph, localVkCore, uiMaterialPass, worldUILayerMask, run, w, h](auto &ctx) {
                graph->m_screenUIRenderer->RenderWorld(
                    rhi::CommandRecordingHandle{ctx.GetCommandBuffer()}, w, h,
                    graph->m_cachedUnjitteredProj * graph->m_drawView, uiMaterialPass.RenderingSignature(),
                    localVkCore->GetCurrentFrameSlot(), worldUILayerMask & graph->m_cachedCameraView.cullingMask,
                    {graph->GetPerViewBindGroup(),
                     localVkCore->ResolveViewGlobalsBinding(graph->m_backend->GetViewGlobalsBinding())},
                    graph->m_drawView, graph->m_cachedUnjitteredProj,
                    graph->m_hasBillboardView ? graph->m_billboardView : graph->m_drawView, run.firstOrdinal,
                    run.endOrdinal, graph->m_worldUISnapshot);
            };
        });
        TrackAuthorPass(passIndex, passDesc, pass);
        owner.m_worldUIPipelinePasses.emplace(pass.id,
                                              WorldUIPipelinePass{uiMaterialPass.RenderingSignature(), worldUILayerMask,
                                                                  run.firstOrdinal, run.endOrdinal});
        currentColor = writtenColor;
    }
    if (rt.writesBackbuffer)
        backbufferDirtySinceResolve = true;
    return true;
}

void SceneRenderGraph::BackendState::LoweringSession::LowerSceneRasterPass(
    size_t passIndex, const GraphPassDesc &passDesc, const GraphCommandDesc *command, bool writesPersistent,
    const ScenePassRenderCallback &callback, std::vector<particle::GpuParticleDrawEntry> &particleEntries,
    const MaterialPassPipelineDescriptor &particlePass, bool particleShadowPass, RasterPassState &rt,
    const GraphRasterPassPlan &plan)
{
    SceneRenderGraph *graph = &owner;
    InxVkCoreModular *localVkCore = vkCore;
    GraphRes writtenDepthVersion;
    const bool usesShadowRendererList = command && command->type == GraphCommandType::DrawShadowCasters;
    const bool usesMeshVisibility =
        command && UsesUnorderedSceneMeshBatches(*command) && backend.meshVisibility && backend.meshVisibility->active;
    const bool usesVisibleRendererList =
        command && (command->type == GraphCommandType::DrawRenderers || command->type == GraphCommandType::DrawSkybox);
    rhi::PixelFormat shadowDepthFormatRhi = rhi::PixelFormat::D32SFloat;
    if (usesShadowRendererList && !passDesc.writeDepth.empty()) {
        const auto shadowDepthIt = texDescMap.find(passDesc.writeDepth);
        if (shadowDepthIt != texDescMap.end())
            shadowDepthFormatRhi = shadowDepthIt->second->format;
    }
    const auto shadowDepthFormat = rhi::ToVkFormat(shadowDepthFormatRhi);
    const int shadowQueueMin = command ? command->queueMin : 0;
    const int shadowQueueMax = command ? command->queueMax : 2999;
    const int shadowLightIndex = command ? command->lightIndex : 0;
    const GraphRes rendererListHandle = usesShadowRendererList    ? backend.shadowRendererList
                                        : usesVisibleRendererList ? backend.visibleRendererList
                                                                  : GraphRes{};

    const auto passWidth = rt.attachments.width;
    const auto passHeight = rt.attachments.height;
    GraphRes resolveTarget = rt.resolveTarget;
    bool fusedFinalBackbufferResolve = false;
    if (!resolveTarget.IsValid() && lastBackbufferWriterPassIndex == passIndex && rt.writesBackbuffer &&
        rt.colorTargets.size() == 1 && rt.colorTargets.count(0) == 1 && passWidth == width && passHeight == height &&
        !rendererListHandle.IsValid() && !(command && command->type == GraphCommandType::DrawShadowCasters) &&
        backend.importedResolveTarget.IsValid() &&
        std::none_of(rt.textureReads.begin(), rt.textureReads.end(),
                     [&](const auto &read) { return read.handle.id == backend.importedResolveTarget.id; }) &&
        std::none_of(rt.drawTextureReads.begin(), rt.drawTextureReads.end(),
                     [&](const auto &h) { return h.id == backend.importedResolveTarget.id; })) {
        resolveTarget = CurrentVersion(backend.importedResolveTarget);
        fusedFinalBackbufferResolve = true;
    }

    const auto sunMaskInput = rt.sunMaskInput;
    const auto particleSceneDepth = rt.particleSceneDepth;
    const bool particleSceneDepthIsDepth = rt.particleSceneDepthIsDepth;
    auto *rg = backend.graphBindings.get();

    const bool useFallbackDepthPrepass =
        command && command->type == GraphCommandType::DrawRenderers &&
        std::binary_search(owner.m_depthPrepassDeferredFallbackPasses.begin(),
                           owner.m_depthPrepassDeferredFallbackPasses.end(), passIndex) &&
        rt.writesDepth && rt.attachments.depth.load != rhi::AttachmentLoad::Clear &&
        (rt.declaredDepth.IsValid() || rt.depthForThisPass.IsValid()) &&
        owner.m_pythonMaterialPasses.count(passDesc.name) != 0;
    MaterialPassPipelineDescriptor fallbackColorPipeline;
    GraphCommandDesc fallbackCommandCopy;
    if (useFallbackDepthPrepass) {
        fallbackCommandCopy = *command;
        fallbackColorPipeline = owner.m_pythonMaterialPasses.at(passDesc.name);
        fallbackColorPipeline.depthReadOnly = true;
        fallbackColorPipeline.depthPrepassCompleted = true;
        auto depthPipeline = owner.m_pythonMaterialPasses.at(passDesc.name);
        depthPipeline.target = ShaderCompileTarget::Depth;
        depthPipeline.colorFormats.clear();
        depthPipeline.depthReadOnly = false;
        const GraphRes prepassInputDepth = rt.declaredDepth.IsValid() ? rt.declaredDepth : rt.depthForThisPass;
        GraphRes prepassWrittenDepth;
        const auto prepass = rg->AddPass(passDesc.name + "/DepthPrepass", [&](auto &builder) {
            if (rendererListHandle.IsValid()) {
                builder.ReadRendererList(rendererListHandle);
                builder.SkipCallbackWhenRendererListsEmpty(!usesMeshVisibility);
            }
            backend.DeclareMaterialBufferReads(builder, passDesc.name);
            for (const auto handle : rt.drawTextureReads)
                builder.Read(handle, rhi::RenderTextureSampleStages);
            prepassWrittenDepth = builder.WriteDepth(prepassInputDepth);
            builder.SetRenderArea(passWidth, passHeight);
            return [graph, localVkCore, rendererListHandle, fallbackCommandCopy, depthPipeline, usesMeshVisibility,
                    passWidth, passHeight](auto &ctx) {
                if (rendererListHandle.IsValid()) {
                    const RendererList *rendererList = ctx.GetRendererList(rendererListHandle);
                    const auto *drawCalls = rendererList ? &rendererList->DrawCalls() : nullptr;
                    if (!localVkCore->UsesDrawCalls(drawCalls))
                        localVkCore->SetDrawCalls(drawCalls);
                }
                localVkCore->DrawSceneFiltered(
                    ctx.GetCommandBuffer(), passWidth, passHeight, graph->GetPerViewBindGroup(),
                    graph->m_backend->GetViewGlobalsBinding(), graph->m_drawView, RenderDrawSet::Scene,
                    fallbackCommandCopy.queueMin, fallbackCommandCopy.queueMax, fallbackCommandCopy.sortMode,
                    fallbackCommandCopy.overrideMaterial, fallbackCommandCopy.passTag, &depthPipeline,
                    fallbackCommandCopy.materialFilter, fallbackCommandCopy.rendererSelection.get(), 0, true, nullptr,
                    fallbackCommandCopy.overrideMaterialValue,
                    usesMeshVisibility && graph->m_backend->meshVisibility && graph->m_backend->meshVisibility->active
                        ? graph->m_backend->meshVisibility.get()
                        : nullptr);
            };
        });
        if (usesMeshVisibility) {
            auto &prepassNode = backend.viewGraph.PreparedProgram().Declarations()[prepass.id];
            visibility::DeclareDrawReads(prepassNode, backend.meshVisibility->drawResources);
        }
        owner.m_worldUIDepthPipelinePasses.emplace(prepass.id,
                                                   WorldUIDepthPipelinePass{depthPipeline, fallbackCommandCopy, 0});
        writtenDepthVersion = prepassWrittenDepth;
    }

    const auto pass = rg->AddPass(passDesc.name, [&](auto &builder) {
        builder.SetSideEffect(passDesc.sideEffect || writesPersistent);
        DeclareRasterBuffers(builder, plan);
        backend.DeclareMaterialBufferReads(builder, passDesc.name);
        struct ParticlePacket
        {
            std::shared_ptr<particle::ParticleGpuOutputRenderer> renderer;
            GraphRes instances;
            GraphRes renderIndices;
            GraphRes indirectArguments;
            rhi::BufferHandle drawRenderIndices;
            uint32_t ownerLayerMask = 1u;
        };
        std::vector<ParticlePacket> particlePackets;
        particlePackets.reserve(particleEntries.size());

        for (const auto &entry : particleEntries) {
            GraphRes instances;
            GraphRes renderIndices;
            GraphRes indirectArguments;
            rhi::BufferHandle drawRenderIndices = entry.renderIndices;
            const auto sorted = particleGraphResources.find(entry.id);
            if (!usesShadowRendererList && sorted != particleGraphResources.end()) {
                instances = sorted->second.instances;
                renderIndices = sorted->second.renderIndices;
                indirectArguments = sorted->second.indirectArguments;
                drawRenderIndices = sorted->second.drawRenderIndices;
            } else {
                const std::string prefix = "GpuParticle/" + std::to_string(entry.id);
                instances = builder.ImportBuffer(prefix + "/Instances", entry.instances,
                                                 static_cast<uint64_t>(entry.capacity) *
                                                     particle::ParticleGpuRuntime::RenderInstanceStride);
                renderIndices = builder.ImportBuffer(prefix + "/RenderIndices", entry.renderIndices,
                                                     static_cast<uint64_t>(entry.capacity) * sizeof(uint32_t));
                indirectArguments = builder.ImportBuffer(prefix + "/Indirect", entry.indirectArguments, 16);
                rg->SetResourceInitialState(instances, rhi::TextureLayout::Undefined, rhi::Access::ShaderWrite,
                                            rhi::PipelineStage::ComputeShader, rhi::QueueRole::Compute);
                rg->SetResourceInitialState(indirectArguments, rhi::TextureLayout::Undefined, rhi::Access::ShaderWrite,
                                            rhi::PipelineStage::ComputeShader, rhi::QueueRole::Compute);
                rg->SetResourceInitialState(renderIndices, rhi::TextureLayout::Undefined, rhi::Access::ShaderWrite,
                                            rhi::PipelineStage::ComputeShader, rhi::QueueRole::Compute);
            }
            if (!instances.IsValid() || !renderIndices.IsValid() || !indirectArguments.IsValid())
                continue;
            builder.ReadStorageBuffer(instances, rhi::PipelineStage::VertexShader);
            builder.ReadStorageBuffer(renderIndices, rhi::PipelineStage::VertexShader);
            if (entry.cullMode == particle::GpuParticleCullMode::RibbonSegments &&
                sorted != particleGraphResources.end() && sorted->second.sourceRenderIndices.IsValid() &&
                sorted->second.sourceRenderIndices.id != renderIndices.id) {
                builder.ReadStorageBuffer(sorted->second.sourceRenderIndices, rhi::PipelineStage::VertexShader);
            }
            uint32_t staticBufferIndex = 0;
            for (const auto &staticBuffer : entry.renderer->StaticVertexStorageBuffers()) {
                const std::string name =
                    "GpuParticle/" + std::to_string(entry.id) + "/StaticVertex" + std::to_string(staticBufferIndex++);
                const auto handle = builder.ImportBuffer(name, staticBuffer.buffer, staticBuffer.byteSize);
                if (!handle.IsValid())
                    continue;
                rg->SetResourceInitialState(handle, rhi::TextureLayout::Undefined, rhi::Access::TransferWrite,
                                            rhi::PipelineStage::Transfer);
                builder.ReadStorageBuffer(handle, rhi::PipelineStage::VertexShader);
            }
            builder.ReadIndirectBuffer(indirectArguments);
            particlePackets.push_back(
                {entry.renderer, instances, renderIndices, indirectArguments, drawRenderIndices, entry.ownerLayerMask});
        }

        if (rendererListHandle.IsValid()) {
            builder.ReadRendererList(rendererListHandle);
            builder.SkipCallbackWhenRendererListsEmpty(!usesShadowRendererList && !usesMeshVisibility &&
                                                       particlePackets.empty());
        }

        const bool isShadowPass = command && command->type == GraphCommandType::DrawShadowCasters;
        if (isShadowPass)
            builder.SetExecutionGate([graph] { return graph->m_shadowAtlasUpdateRequired; });

        GraphRes depth;
        if (useFallbackDepthPrepass) {
            if (particlePackets.empty()) {
                builder.ReadDepth(writtenDepthVersion);
            } else {
                writtenDepthVersion = builder.WriteDepth(writtenDepthVersion);
            }
            depth = writtenDepthVersion;
        } else if (rt.writesDepth && rt.declaredDepth.IsValid()) {
            writtenDepthVersion = builder.WriteDepth(rt.declaredDepth);
            depth = writtenDepthVersion;
        }
        if (!depth.IsValid() && rt.needsCreateDepth) {
            depth = builder.CreateDepthStencil("SceneDepth", width, height, rhi::ToVkFormat(depthFormatRhi),
                                               rhi::ToVkSampleCount(msaaSamplesRhi));
            writtenDepthVersion = builder.WriteDepth(depth);
            depth = writtenDepthVersion;
            sharedDepth = depth;
        } else if (!depth.IsValid() && rt.writesDepth && rt.depthForThisPass.IsValid()) {
            writtenDepthVersion = builder.WriteDepth(rt.depthForThisPass);
        } else if (!depth.IsValid() && rt.passReadsDepth && rt.depthForThisPass.IsValid()) {
            builder.ReadDepth(rt.depthForThisPass);
        }
        if (particleSceneDepth.IsValid()) {
            if (particleSceneDepthIsDepth)
                builder.ReadSampledDepth(particleSceneDepth, rhi::PipelineStage::FragmentShader);
            else
                builder.Read(particleSceneDepth, rhi::PipelineStage::FragmentShader);
        }
        if (sharedDepth.IsValid() && writtenDepthVersion.IsValid() && sharedDepth.id == writtenDepthVersion.id)
            sharedDepth = writtenDepthVersion;

        for (const auto &read : rt.textureReads)
            read.Declare(builder);
        for (const auto handle : rt.drawTextureReads)
            builder.Read(handle, rhi::RenderTextureSampleStages);

        for (const auto &[slot, handle] : rt.colorTargets)
            builder.WriteColor(handle, slot);
        if (resolveTarget.IsValid())
            builder.WriteResolve(resolveTarget);

        builder.SetRenderArea(passWidth, passHeight);
        const auto &color = rt.attachments.colors[0];
        if (color.load == rhi::AttachmentLoad::Clear)
            builder.SetClearColor(color.clear[0], color.clear[1], color.clear[2], color.clear[3]);
        if (isShadowPass)
            builder.SetClearDepth(0.0f, 0);
        else if (rt.attachments.depth.load == rhi::AttachmentLoad::Clear)
            builder.SetClearDepth(rt.attachments.depth.clear, 0);

        return [graph, callback, passWidth, passHeight, isShadowPass, rendererListHandle, usesShadowRendererList,
                shadowDepthFormat, localVkCore, particlePackets, particlePass, particleSceneDepth,
                particleSceneDepthIsDepth, sunMaskInput, shadowQueueMin, shadowQueueMax, shadowLightIndex,
                useFallbackDepthPrepass, fallbackColorPipeline, fallbackCommandCopy, usesMeshVisibility](auto &ctx) {
            if (rendererListHandle.IsValid()) {
                const RendererList *rendererList = ctx.GetRendererList(rendererListHandle);
                if (usesShadowRendererList) {
                    localVkCore->SetShadowDrawCalls(rendererList ? &rendererList->DrawCalls() : nullptr);
                } else {
                    const auto *drawCalls = rendererList ? &rendererList->DrawCalls() : nullptr;
                    if (!localVkCore->UsesDrawCalls(drawCalls))
                        localVkCore->SetDrawCalls(drawCalls);
                }
            }
            if (isShadowPass) {
                if (particlePackets.empty()) {
                    localVkCore->DrawShadowCasters(
                        ctx.GetCommandBuffer(), passWidth, passHeight, shadowQueueMin, shadowQueueMax,
                        graph->m_shadowCameraResourceId, graph->m_backend->GetViewGlobalsBinding().buffer,
                        graph->m_viewLighting.Lights().GetShadowFrame(), shadowLightIndex, shadowDepthFormat);
                } else {
                    auto &encoder = ctx.GetGraphicsCommandEncoder();
                    localVkCore->DrawShadowCasters(
                        ctx.GetCommandBuffer(), passWidth, passHeight, shadowQueueMin, shadowQueueMax,
                        graph->m_shadowCameraResourceId, graph->m_backend->GetViewGlobalsBinding().buffer,
                        graph->m_viewLighting.Lights().GetShadowFrame(), shadowLightIndex, shadowDepthFormat,
                        [&](uint32_t, const lighting::ShadowView &activeShadowView,
                            const ShaderViewBindings &shadowBindings) {
                            particle::GpuParticleViewConstants shadowView;
                            shadowView.cameraRight = {activeShadowView.viewRight.x, activeShadowView.viewRight.y,
                                                      activeShadowView.viewRight.z, 0.0f};
                            shadowView.cameraUp = {activeShadowView.viewUp.x, activeShadowView.viewUp.y,
                                                   activeShadowView.viewUp.z, 0.0f};
                            for (const auto &packet : particlePackets) {
                                shadowView.objectData[2] = packet.ownerLayerMask;
                                if (packet.renderer->RecordDraw(encoder, particlePass,
                                                                ctx.GetBufferHandle(packet.indirectArguments),
                                                                shadowView, shadowBindings, packet.drawRenderIndices))
                                    ctx.RecordParticleDraw(true);
                            }
                        });
                }
                graph->RecordShadowAtlasUpdate();
                return;
            }
            const auto sunMask = sunMaskInput.IsValid() ? ctx.GetTextureView(sunMaskInput) : rhi::TextureViewHandle{};
            if (useFallbackDepthPrepass) {
                localVkCore->DrawSceneFiltered(
                    ctx.GetCommandBuffer(), passWidth, passHeight, graph->GetSunMaskViewGroup(sunMask, false),
                    graph->m_backend->GetViewGlobalsBinding(), graph->m_drawView, RenderDrawSet::Scene,
                    fallbackCommandCopy.queueMin, fallbackCommandCopy.queueMax, fallbackCommandCopy.sortMode,
                    fallbackCommandCopy.overrideMaterial, fallbackCommandCopy.passTag, &fallbackColorPipeline,
                    fallbackCommandCopy.materialFilter, fallbackCommandCopy.rendererSelection.get(), 0, false,
                    UsesInstanceMotion(fallbackColorPipeline.target) ? &graph->m_motionHistory : nullptr,
                    fallbackCommandCopy.overrideMaterialValue,
                    usesMeshVisibility && graph->m_backend->meshVisibility && graph->m_backend->meshVisibility->active
                        ? graph->m_backend->meshVisibility.get()
                        : nullptr);
            } else if (callback) {
                callback(ctx, passWidth, passHeight, graph->GetSunMaskViewGroup(sunMask, false));
            }
            if (!particlePackets.empty()) {
                particle::GpuParticleViewConstants view;
                const glm::mat4 inverseView = glm::inverse(graph->m_cachedView);
                std::memcpy(view.cameraRight.data(), &inverseView[0][0], sizeof(glm::vec4));
                std::memcpy(view.cameraUp.data(), &inverseView[1][0], sizeof(glm::vec4));
                std::memcpy(view.alignmentReference.data(), &inverseView[3][0], sizeof(glm::vec4));
                view.depthReconstruct = {graph->m_cachedProj[2][2], graph->m_cachedProj[3][2],
                                         graph->m_cachedProj[2][3], graph->m_cachedProj[3][3]};
                auto &encoder = ctx.GetGraphicsCommandEncoder();
                const auto sceneDepth =
                    particleSceneDepth.IsValid() ? ctx.GetTextureView(particleSceneDepth) : rhi::TextureViewHandle{};
                const uint32_t frameIndex =
                    graph->m_backend->vkCore->GetCurrentFrameSlot() % EngineConfig::kFrameSlotCapacity;
                const auto &viewFrame = graph->m_backend->perViewFrames[frameIndex];
                const ShaderViewBindings particlePerView{
                    graph->m_perViewLayout, graph->GetSunMaskViewGroup(sunMask, true), viewFrame.globals.buffer};
                for (const auto &packet : particlePackets) {
                    const uint32_t cameraMask = graph->m_cachedCameraView.cullingMask;
                    if ((packet.ownerLayerMask & cameraMask) == 0)
                        continue;
                    auto packetView = view;
                    packetView.objectData[2] = packet.ownerLayerMask;
                    if (packet.renderer->RecordDraw(
                            encoder, particlePass, ctx.GetBufferHandle(packet.indirectArguments), packetView,
                            particlePerView, packet.drawRenderIndices,
                            packet.renderer->RequiresSceneDepth() ? sceneDepth : rhi::TextureViewHandle{},
                            particleSceneDepthIsDepth))
                        ctx.RecordParticleDraw(true);
                }
            }
        };
    });

    auto &node = backend.viewGraph.PreparedProgram().Declarations()[pass.id];
    if (usesMeshVisibility)
        visibility::DeclareDrawReads(node, backend.meshVisibility->drawResources);
    if (GraphPassUsesForwardPlus(passDesc)) {
        lighting::DeclareForwardPlusRead(node, forwardPlusResources);
        if (std::any_of(particleEntries.begin(), particleEntries.end(),
                        [](const auto &entry) { return entry.semantics.receiveSceneLighting; }))
            lighting::DeclareForwardPlusRead(node, particleForwardPlusResources);
    }
    TrackAuthorPass(passIndex, passDesc, pass);
    if (command && command->type == GraphCommandType::DrawWorldUI) {
        const auto &materialPass = owner.m_pythonMaterialPasses.at(passDesc.name);
        owner.m_worldUIPipelinePasses.emplace(
            pass.id, WorldUIPipelinePass{materialPass.RenderingSignature(), command->worldUILayerMask, 0, 0xffffffffu});
    }
    if (!particleEntries.empty()) {
        ParticlePipelinePass pipelines{particlePass, {}, particleSceneDepthIsDepth, particleShadowPass};
        pipelines.outputs.reserve(particleEntries.size());
        for (const auto &entry : particleEntries)
            pipelines.outputs.emplace_back(entry.ownerLayerMask, entry.renderer);
        owner.m_particlePipelinePasses.emplace(pass.id, std::move(pipelines));
    }
    if (sharedDepth.IsValid())
        backend.importedDepthTarget = sharedDepth;
    if (rt.writesBackbuffer)
        backbufferDirtySinceResolve = !fusedFinalBackbufferResolve;
}

bool SceneRenderGraph::BackendState::LoweringSession::LowerRasterPass(
    size_t passIndex, const GraphPassDesc &passDesc, const GraphCommandDesc *command, bool writesPersistent,
    const ScenePassRenderCallback &callback, std::vector<particle::GpuParticleDrawEntry> &particleEntries,
    const MaterialPassPipelineDescriptor &particlePass, bool particleShadowPass)
{
    const bool overrideClear = cameraClearOverride && cameraClearOverride->name == passDesc.name;
    const auto &effective = overrideClear ? *cameraClearOverride : passDesc;
    auto plan = PrepareRaster(effective, passIndex);
    const auto selectiveSource = worldUIOpaqueSources.find(passDesc.name);
    if (command && command->type == GraphCommandType::DrawWorldUI && selectiveSource == worldUIOpaqueSources.end() &&
        !effective.clearDepth && !plan.depth.empty() && texDescMap.at(plan.depth)->IsViewDepth() &&
        ResolveTextureHandle(plan.depth).version != 0) {
        // UI raster pipelines test depth without writing it. Keep the existing
        // depth version live for subsequent post effects.
        plan.attachments.depth.readOnly = true;
    }
    if (overrideClear)
        owner.m_mainClearPassName = passDesc.name;
    RasterPassState rt;
    rt.attachments = plan.attachments;
    if (const auto shadow = ResolveTextureHandle(plan.viewShadow); shadow.IsValid())
        backend.shadowMapInputHandle = shadow;
    rt.sunMaskInput = ResolveTextureHandle(plan.sunShadowMask);
    for (uint32_t slot = 0; slot < plan.attachments.colorCount; ++slot) {
        const auto target = ResolveTextureHandle(plan.colorOutputs[slot]);
        if (target.IsValid())
            rt.colorTargets[static_cast<int>(slot)] = target;
    }
    if (plan.implicitViewColor && plan.attachments.colorCount == 0)
        rt.colorTargets[0] = CurrentVersion(backend.importedColorTarget);

    rt.primaryColorTarget = rt.colorTargets.count(0) ? rt.colorTargets[0] : GraphRes{};
    rt.writesBackbuffer = rt.primaryColorTarget.IsValid() && backend.importedColorTarget.IsValid() &&
                          rt.primaryColorTarget.id == backend.importedColorTarget.id;

    rt.declaredDepth = ResolveTextureHandle(plan.depth);
    rt.resolveTarget = ResolveTextureHandle(plan.colorResolve);
    if (command && command->type == GraphCommandType::FullscreenQuad)
        return LowerFullscreenQuadPass(passIndex, passDesc, *command, writesPersistent, rt, plan);

    for (const auto &read : plan.textureReads) {
        const auto handle = ResolveTextureHandle(read.name);
        if (handle.IsValid())
            rt.textureReads.push_back({handle, read.depth});
    }

    rt.writesDepth = !plan.depth.empty() && !plan.attachments.depth.readOnly;
    rt.passReadsDepth = plan.attachments.depth.readOnly;
    rt.depthForThisPass =
        rt.passReadsDepth && rt.declaredDepth.IsValid() ? rt.declaredDepth : CurrentVersion(sharedDepth);
    rt.needsCreateDepth = rt.writesDepth && !sharedDepth.IsValid();
    const bool hasSoftParticleOutputs = std::any_of(particleEntries.begin(), particleEntries.end(),
                                                    [](const auto &e) { return e.semantics.softParticles; });
    if (hasSoftParticleOutputs) {
        const bool hasDepthContract = rt.passReadsDepth && rt.depthForThisPass.IsValid() &&
                                      particlePass.depthFormat != rhi::PixelFormat::Undefined;
        const auto *readOnlyDepth = rt.passReadsDepth ? texDescMap.at(plan.depth) : nullptr;
        const auto depthSamples =
            hasDepthContract ? readOnlyDepth->EffectiveSamples(static_cast<uint32_t>(msaaSamplesRhi)) : 1u;
        if (hasDepthContract && depthSamples == 1) {
            rt.particleSceneDepth = rt.depthForThisPass;
        } else if (hasDepthContract && owner.m_sceneDepthResolveSupported) {
            rt.particleSceneDepth =
                ResolveSampledDepth(rt.depthForThisPass, readOnlyDepth->ResolveExtent(width, height), depthSamples);
            rt.particleSceneDepthIsDepth = false;
        } else {
            if (hasDepthContract && depthSamples != 1 && !owner.m_sceneDepthResolveSupported)
                INXLOG_ERROR("SceneRenderGraph: soft particle depth resolve is unavailable for pass '", passDesc.name,
                             "'");
            particleEntries.erase(std::remove_if(particleEntries.begin(), particleEntries.end(),
                                                 [](const auto &e) { return e.semantics.softParticles; }),
                                  particleEntries.end());
        }
    }

    if (const auto inputs = owner.m_drawTextureInputs.find(passDesc.name); inputs != owner.m_drawTextureInputs.end()) {
        for (const auto &generation : inputs->second) {
            const auto resources = backend.graphBindings->ImportRenderTexture(
                "__DrawTexture/" + generation->sampledColor->GetSourceId(), generation);
            rt.drawTextureReads.push_back(generation->multisampleColor ? resources.resolve : resources.color);
        }
    }

    if (selectiveSource != worldUIOpaqueSources.end())
        return LowerSelectiveWorldUIPasses(passIndex, passDesc, *command, selectiveSource->second, writesPersistent, rt,
                                           plan);

    LowerSceneRasterPass(passIndex, passDesc, command, writesPersistent, callback, particleEntries, particlePass,
                         particleShadowPass, rt, plan);
    return true;
}

void SceneRenderGraph::BackendState::LoweringSession::AppendExportsAndEditorOverlays()
{
    backend.viewGraph.PrepareResourceHandoffs(owner.m_pythonGraphDesc);
    const auto &handoffs = backend.viewGraph.ResourceHandoffs();
    if (!handoffs.textures.empty() || !handoffs.buffers.empty()) {
        const auto id = backend.graphBindings->AddPresentPass("__ExportResources", {}).id;
        auto &pass = backend.viewGraph.PreparedProgram().Declarations()[id];
        DeclareGraphResourceHandoffs(
            pass, handoffs, [&](const auto &name) { return CurrentVersion(customRTHandles.at(name)); },
            [&](const auto &name) { return ResolveBufferHandle(name); });
        pass.sideEffect = true;
    }

    if (owner.m_renderView.kind == rhi::RenderViewKind::Scene) {
        const auto overlayDepth = backend.AppendEditorOverlayDepth(CurrentVersion(sharedDepth), width, height);
        auto color = backend.AppendGizmoPass("_ComponentGizmos", CurrentVersion(backend.importedColorTarget),
                                             overlayDepth, 10000, 20000);
        color = backend.AppendGizmoPass("_EditorGizmos", color, overlayDepth, 20001, 25000);
        color = backend.AppendEditorOutline(color);
        backend.AppendGizmoPass("_EditorTools", color, overlayDepth, 25001, 30000, "preserve");
    }
}

void SceneRenderGraph::BuildRenderGraph(bool buffersPrepared, const std::vector<GraphAssetTexture> &assetTextures)
{
    BackendState::LoweringSession s(*m_backend);
    if (!s.ResetAndPrepareGraphState(buffersPrepared))
        return;

    const auto particleSnapshot = s.ReconcileParticleViewExecutors();
    const particle::ParticleGpuDrawRegistry::SnapshotEntries emptyParticleEntries;
    const auto &allParticleEntries = particleSnapshot ? *particleSnapshot : emptyParticleEntries;

    m_backbufferDirtySinceResolve = true;
    if (!m_hasPythonGraph)
        return;

    ImportSceneTargetResources();
    m_backend->visibleRendererList =
        m_backend->graphBindings->ImportRendererList("VisibleRenderers", &m_cachedRenderers);
    m_backend->shadowRendererList =
        m_backend->graphBindings->ImportRendererList("ShadowRenderers", &m_cachedShadowRenderers);

    if (!m_pythonGraphDesc.passes.empty() &&
        !m_backend->RegisterGraphTextures(m_width, m_height, assetTextures, s.customRTHandles))
        return;
    s.sunMasks = ResolveGraphSunShadowMasks(m_pythonGraphDesc);
    if (m_backend->neutralPrimarySunShadow)
        s.sunShadowElision = ResolveNeutralSunShadowElision(m_pythonGraphDesc, s.sunMasks);
    m_backend->ImportTemporalHistoryResources(s.customRTHandles,
                                              s.sunShadowElision ? s.sunShadowElision->historyKey : std::string_view{});

    if (!m_pythonGraphDesc.passes.empty()) {
        if (!s.ImportFrameAndComputeBuffers())
            return;
        s.InjectForwardPlusPasses();

        s.cameraClearOverride = ResolveCameraClearOverride();
        m_mainClearPassName.clear();
        s.trackInputs = std::any_of(m_pythonGraphDesc.buffers.begin(), m_pythonGraphDesc.buffers.end(),
                                    [](const auto &buffer) { return buffer.input != nullptr; });
        s.trackPersistentTextures =
            std::any_of(m_pythonGraphDesc.textures.begin(), m_pythonGraphDesc.textures.end(),
                        [](const auto &texture) { return texture.role == GraphTextureRole::Persistent; });
        s.trackMaterialTextures = !m_materialTextureReads.empty();

        const auto &sortedPasses = m_pythonGraphDesc.passes;
        size_t firstViewDepthWriter = sortedPasses.size();
        size_t firstParticleConsumer = sortedPasses.size();
        if (!allParticleEntries.empty() && s.msaaSamplesRhi == rhi::SampleCount::One && s.width > 0 && s.height > 0) {
            for (size_t idx = 0; idx < sortedPasses.size(); ++idx) {
                const auto &p = sortedPasses[idx];
                if (s.sunShadowElision &&
                    (idx == s.sunShadowElision->momentsPass || idx == s.sunShadowElision->temporalPass))
                    continue;
                if (m_backend->pythonCallbacks.find(p.name) == m_backend->pythonCallbacks.end())
                    continue;
                const GraphCommandDesc *cmd = p.PrimaryCommand();
                if (!cmd || s.CanOmitSkybox(idx, p, cmd) || s.CanOmitEmptyCameraContent(idx, p, cmd))
                    continue;
                if (firstViewDepthWriter == sortedPasses.size() && p.type == GraphPassType::Raster &&
                    cmd->type == GraphCommandType::DrawRenderers && !p.writeDepth.empty()) {
                    const auto depthIt = s.texDescMap.find(p.writeDepth);
                    if (depthIt != s.texDescMap.end() && depthIt->second->IsViewDepth())
                        firstViewDepthWriter = idx;
                }
                const bool drawsSurfaceParticles =
                    m_particleDrawRegistry && !cmd->rendererSelection && cmd->type == GraphCommandType::DrawRenderers &&
                    (cmd->shaderTarget == ShaderCompileTarget::Forward ||
                     IsForwardPlusMaterialPass(cmd->shaderTarget) ||
                     cmd->shaderTarget == ShaderCompileTarget::Motion) &&
                    m_pythonMaterialPasses.find(p.name) != m_pythonMaterialPasses.end() &&
                    !m_particleDrawRegistry->SnapshotShared(cmd->queueMin, cmd->queueMax)->empty();
                if (firstParticleConsumer == sortedPasses.size() && drawsSurfaceParticles)
                    firstParticleConsumer = idx;
            }
        }
        bool deferParticlesForHiZ =
            firstViewDepthWriter < firstParticleConsumer && firstParticleConsumer < sortedPasses.size() &&
            m_sceneHiZPyramid.EnsureBuffer(m_backend->vkCore->GetDeviceContext().GetRhiDevice(),
                                           m_backend->vkCore->GetRetirementQueue(), s.width, s.height);
        if (!deferParticlesForHiZ)
            s.InjectParticleComputePasses(allParticleEntries);
        if (m_renderView.kind != rhi::RenderViewKind::Scene && !m_viewportGeneration &&
            m_sceneTarget->IsMsaaEnabled() && m_backend->importedColorTarget.IsValid() &&
            m_backend->importedResolveTarget.IsValid()) {
            for (size_t i = 0; i < sortedPasses.size(); ++i) {
                const auto &pass = sortedPasses[i];
                if (m_backend->pythonCallbacks.count(pass.name) && WritesCameraColor(m_pythonGraphDesc, pass))
                    s.lastBackbufferWriterPassIndex = i;
            }
        }

        for (size_t passIndex = 0; passIndex < sortedPasses.size(); ++passIndex) {
            const auto &passDesc = sortedPasses[passIndex];
            if (s.sunShadowElision &&
                (passIndex == s.sunShadowElision->momentsPass || passIndex == s.sunShadowElision->temporalPass))
                continue;
            if (s.loweredSkyboxPassIndex == passIndex || s.loweredTransparentPassIndex == passIndex)
                continue;
            // An empty load-only pass leaves both attachment versions current.
            if ((!s.cameraClearOverride || s.cameraClearOverride->name != passDesc.name) &&
                std::binary_search(m_emptyDeferredFallbackPasses.begin(), m_emptyDeferredFallbackPasses.end(),
                                   passIndex) &&
                s.ResolveTextureHandle(passDesc.writeColors.front().second).version != 0 &&
                s.ResolveTextureHandle(passDesc.writeDepth).version != 0)
                continue;
            const GraphCommandDesc *command = passDesc.PrimaryCommand();
            if (s.CanOmitSkybox(passIndex, passDesc, command) ||
                s.CanOmitEmptyCameraContent(passIndex, passDesc, command))
                continue;
            if (m_viewportGeneration && m_screenUIOutput && !m_viewportColorPublished && command &&
                command->type == GraphCommandType::DrawScreenUI && command->screenUIList != 0) {
                m_backend->importedColorTarget = m_backend->CopyViewportRegion(
                    "__ViewportComposeBeforeOverlay", s.CurrentVersion(m_backend->importedColorTarget),
                    m_backend->viewportOutputRaster, rhi::TextureAspect::Color, false);
                m_backend->importedDepthTarget = m_backend->CopyViewportRegion(
                    "__ViewportDepthBeforeOverlay", s.CurrentVersion(m_backend->importedDepthTarget),
                    m_backend->viewportOutputDepth, rhi::TextureAspect::Depth, false);
                s.sharedDepth = m_backend->importedDepthTarget;
                for (const auto &texture : m_pythonGraphDesc.textures) {
                    if (texture.IsViewDepth())
                        s.customRTHandles[texture.name] = s.sharedDepth;
                }
                m_backend->importedResolveTarget = m_sceneTarget->IsMsaaEnabled()
                                                       ? m_backend->viewportOutputColor
                                                       : BackendState::LoweringSession::GraphRes{};
                m_backend->graphBindings->SetBackbuffer(m_backend->importedColorTarget);
                m_viewportColorPublished = true;
                s.width = m_viewport.Output()->description.width;
                s.height = m_viewport.Output()->description.height;
                s.backbufferDirtySinceResolve = true;
            }
            const auto isPersistent = [&](const std::string &name) {
                const auto texture = s.texDescMap.find(name);
                return texture != s.texDescMap.end() && texture->second->role == GraphTextureRole::Persistent;
            };
            const bool writesPersistent =
                isPersistent(passDesc.writeDepth) || isPersistent(passDesc.resolveColor) ||
                std::any_of(passDesc.writeColors.begin(), passDesc.writeColors.end(),
                            [&](const auto &output) { return isPersistent(output.second); }) ||
                (command && command->CopiesToTexture() && isPersistent(command->destinationResource));

            auto callbackIt = m_backend->pythonCallbacks.find(passDesc.name);
            if (callbackIt == m_backend->pythonCallbacks.end()) {
                INXLOG_WARN("SceneRenderGraph: Pass '", passDesc.name,
                            "' has no render callback — skipping. "
                            "This usually means ApplyPythonGraph() was not called or validation failed.");
                continue;
            }
            const auto &callback = callbackIt->second;

            std::vector<particle::GpuParticleDrawEntry> passParticleEntries;
            MaterialPassPipelineDescriptor particlePass;
            const bool particleSurfacePass = command && !command->rendererSelection &&
                                             command->type == GraphCommandType::DrawRenderers &&
                                             (command->shaderTarget == ShaderCompileTarget::Forward ||
                                              IsForwardPlusMaterialPass(command->shaderTarget) ||
                                              command->shaderTarget == ShaderCompileTarget::Motion);
            const bool particleShadowPass = command && command->type == GraphCommandType::DrawShadowCasters &&
                                            command->shaderTarget == ShaderCompileTarget::Shadow;
            if (m_particleDrawRegistry && (particleSurfacePass || particleShadowPass)) {
                const auto particlePassIt = m_pythonMaterialPasses.find(passDesc.name);
                if (particlePassIt != m_pythonMaterialPasses.end()) {
                    particlePass = particlePassIt->second;
                    const auto snapshot = m_particleDrawRegistry->SnapshotShared(command->queueMin, command->queueMax);
                    passParticleEntries.reserve(snapshot->size());
                    std::copy_if(snapshot->begin(), snapshot->end(), std::back_inserter(passParticleEntries),
                                 [&](const auto &entry) {
                                     if (particleShadowPass)
                                         return entry.semantics.castShadows && entry.renderer->CanCastShadows();
                                     return entry.semantics.sortMode == particle::ParticleSortMode::None ||
                                            s.particleGraphResources.find(entry.id) != s.particleGraphResources.end();
                                 });
                }
            }

            if (passDesc.type == GraphPassType::Copy && command) {
                s.LowerCopyPass(passIndex, passDesc, *command, writesPersistent);
                continue;
            }
            if (passDesc.type == GraphPassType::Compute) {
                s.BindWorkPass(passIndex, passDesc);
                continue;
            }
            if (passDesc.type == GraphPassType::Present && command) {
                const auto source = s.ResolveTextureHandle(command->sourceResource);
                if (!source.IsValid())
                    continue;
                const auto pass = m_backend->graphBindings->AddPresentPass(passDesc.name, [&](auto &builder) {
                    builder.Read(source, rhi::PipelineStage::FragmentShader);
                    builder.SetSideEffect();
                    return [](auto &) {};
                });
                s.TrackAuthorPass(passIndex, passDesc, pass);
                continue;
            }
            if (!s.LowerRasterPass(passIndex, passDesc, command, writesPersistent, callback, passParticleEntries,
                                   particlePass, particleShadowPass))
                return;
            if (deferParticlesForHiZ && passIndex == firstViewDepthWriter) {
                deferParticlesForHiZ = false;
                if (s.sharedDepth.IsValid()) {
                    const auto hizBuffer = m_sceneHiZPyramid.Buffer();
                    const auto hizBytes = m_sceneHiZPyramid.BufferByteSize();
                    auto hizHandle = m_backend->graphBindings->ImportBuffer("SceneHiZ", hizBuffer, hizBytes, true);
                    m_backend->graphBindings->SetResourceInitialState(
                        hizHandle, rhi::TextureLayout::Undefined, rhi::Access::ShaderRead,
                        rhi::PipelineStage::ComputeShader, rhi::QueueRole::Graphics);
                    const auto depthForHiZ = s.CurrentVersion(s.sharedDepth);
                    SceneRenderGraph *graphPtr = this;
                    const uint32_t hizW = s.width;
                    const uint32_t hizH = s.height;
                    m_backend->graphBindings->AddComputePass("_SceneHiZ/BuildBase", [&](auto &builder) {
                        builder.SetQueueRole(rhi::QueueRole::Graphics);
                        builder.ReadSampledDepth(depthForHiZ, rhi::PipelineStage::ComputeShader);
                        hizHandle = builder.WriteStorageBuffer(hizHandle);
                        return [graphPtr, depthForHiZ, hizW, hizH](vk::RenderContext &ctx) {
                            std::array<float, 16> vp{};
                            const glm::mat4 viewProj = graphPtr->m_cachedProj * graphPtr->m_cachedView;
                            std::memcpy(vp.data(), &viewProj[0][0], sizeof(vp));
                            graphPtr->m_sceneHiZPyramid.RecordBase(ctx.GetComputeCommandEncoder(),
                                                                   ctx.GetTextureView(depthForHiZ), hizW, hizH, vp);
                        };
                    });
                    if (SceneHiZPyramid::ComputeLevelCount(hizW, hizH) > 5u) {
                        m_backend->graphBindings->AddComputePass("_SceneHiZ/BuildTail", [&](auto &builder) {
                            builder.SetQueueRole(rhi::QueueRole::Graphics);
                            builder.ReadSampledDepth(depthForHiZ, rhi::PipelineStage::ComputeShader);
                            hizHandle = builder.ReadWrite(hizHandle, rhi::PipelineStage::ComputeShader);
                            return [graphPtr, depthForHiZ, hizW, hizH](vk::RenderContext &ctx) {
                                std::array<float, 16> vp{};
                                const glm::mat4 viewProj = graphPtr->m_cachedProj * graphPtr->m_cachedView;
                                std::memcpy(vp.data(), &viewProj[0][0], sizeof(vp));
                                graphPtr->m_sceneHiZPyramid.RecordTail(ctx.GetComputeCommandEncoder(),
                                                                       ctx.GetTextureView(depthForHiZ), hizW, hizH, vp);
                            };
                        });
                    }
                    m_sceneHiZRequired = true;
                    s.InjectParticleComputePasses(allParticleEntries, hizHandle, hizBuffer);
                } else {
                    s.InjectParticleComputePasses(allParticleEntries);
                }
            }
        }
        m_backbufferDirtySinceResolve =
            s.backbufferDirtySinceResolve || m_renderView.kind == rhi::RenderViewKind::Scene;
        s.AppendExportsAndEditorOverlays();
    }

    m_backend->FinalizeGraphOutput(s.customRTHandles);
    ++m_graphBuildRevision;
    m_particleDrawRegistryRevision = m_particleDrawRegistry ? m_particleDrawRegistry->Revision() : 0;
    m_backend->loweredParticleDrawSnapshot = particleSnapshot;
    m_graphBuilt = true;
}

} // namespace infernux
