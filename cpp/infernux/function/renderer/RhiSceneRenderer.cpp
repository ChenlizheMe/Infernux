#include "RhiSceneRendererInternal.h"

#include "CameraRenderOutput.h"
#include "MaterialSamplerState.h"
#include "RenderGraphWork.h"
#include "RenderSurfaceRecords.h"
#include "RenderViewCapture.h"
#include "RenderViewHistory.h"
#include "RenderViewUniforms.h"
#include "RenderWorld.h"
#include "SceneSkyboxDraw.h"
#include "TextureCompatibility.h"
#include "TextureUploadBuilder.h"
#include "shader/BuiltinSceneProgram.h"

#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxTexture/InxTexture.h>
#include <function/resources/ShaderAsset/ShaderLoader.h>
#include <function/scene/Camera.h>
#include <function/scene/LightingData.h>
#include <function/scene/SceneManager.h>
#include <function/scene/SceneRenderBridge.h>

#include <algorithm>
#include <stdexcept>
#include <unordered_set>

namespace infernux
{

std::string FormatMaterialSamplerKey(const MaterialTextureSampler &sampler)
{
    return std::to_string(static_cast<uint32_t>(sampler.minFilter)) + ":" +
           std::to_string(static_cast<uint32_t>(sampler.magFilter)) + ":" +
           std::to_string(static_cast<uint32_t>(sampler.mipFilter)) + ":" +
           std::to_string(static_cast<uint32_t>(sampler.addressU)) + ":" +
           std::to_string(static_cast<uint32_t>(sampler.addressV)) + ":" +
           std::to_string(static_cast<uint32_t>(sampler.addressW));
}

RhiSceneRenderer::Impl::~Impl()
{
    if (!device)
        return;
    for (auto &[id, viewEntry] : views) {
        device->Release(viewEntry.particleDefaultGroup);
        device->Release(viewEntry.particleMaskGroup);
    }
    device->Release(viewLayout);
}

void RhiSceneRenderer::Impl::Upload(Buffer &buffer, const void *data, uint64_t bytes, rhi::BufferUsageFlags usage)
{
    if (!buffer || buffer->GetByteSize() < bytes) {
        rhi::BufferDesc description;
        description.byteSize = std::max<uint64_t>(256, bytes);
        description.usage = usage | rhi::BufferUsageFlags::TransferDestination;
        description.memory = rhi::BufferMemory::Upload;
        buffer =
            std::make_shared<rhi::BufferResource>(*device, device->CreateBuffer(description), description.byteSize);
    }
    if (!device->WriteBuffer(buffer->GetBuffer(), 0, data, bytes))
        throw std::runtime_error("Scene resource upload failed");
}

RhiSceneRenderer::Impl::Texture RhiSceneRenderer::Impl::CreateDepthAttachment(uint32_t w, uint32_t h,
                                                                              uint32_t sampleCount, bool sampled)
{
    rhi::TextureDesc description;
    description.width = w;
    description.height = h;
    description.format = rhi::PixelFormat::D32SFloat;
    description.samples = static_cast<rhi::SampleCount>(sampleCount);
    description.usage = rhi::TextureUsageFlags::DepthStencilAttachment | rhi::TextureUsageFlags::Sampled;
    const auto image = device->CreateTexture(description);
    rhi::TextureViewDesc viewDesc;
    viewDesc.texture = image;
    viewDesc.format = description.format;
    viewDesc.aspect = rhi::TextureAspect::Depth;
    rhi::SamplerHandle sampler;
    if (sampled) {
        rhi::SamplerDesc settings;
        settings.minFilter = settings.magFilter = settings.mipFilter = rhi::FilterMode::Nearest;
        settings.addressU = settings.addressV = settings.addressW = rhi::AddressMode::ClampToEdge;
        sampler = device->CreateSampler(settings);
    }
    return std::make_shared<rhi::TextureResource>(*device, image, device->CreateTextureView(viewDesc), sampler,
                                                  static_cast<uint64_t>(w) * h * 4u * sampleCount, description.format,
                                                  viewDesc);
}

RhiSceneRenderer::Impl::Texture RhiSceneRenderer::Impl::ResolveTexture(const std::string &guid,
                                                                       const MaterialTextureSampler &sampler,
                                                                       bool requiredAsset)
{
    if (guid.empty() || guid == "white" || guid == "White")
        return white;
    if (guid == "black" || guid == "Black")
        return black;
    if (guid == "normal" || guid == "Normal")
        return normal;
    if (!textureCallbacks.resolveAsset) {
        if (requiredAsset)
            throw std::invalid_argument("Render graph texture asset resolver is unconfigured: " + guid);
        return {};
    }
    const auto lookup = textureCallbacks.resolveAsset(guid, sampler);
    if (lookup.status == RhiSceneTextureCallbacks::AssetStatus::Missing && requiredAsset)
        throw std::invalid_argument("Render graph texture asset is unavailable: " + guid);
    return lookup.texture;
}

rhi::BufferHandle RhiSceneRenderer::Impl::AcceptedBuffer(const std::shared_ptr<rhi::ComputeBuffer> &value) const
{
    if (value->GetHost().GetDeviceId() != device->GetDeviceId() || !value->GetLastWriteSubmission().IsValid())
        throw std::invalid_argument("Scene input must be an accepted value on the rendering device");
    return value->GetBuffer();
}

RhiSceneRenderer::RhiSceneRenderer() : m_impl(std::make_unique<Impl>())
{
}

RhiSceneRenderer::~RhiSceneRenderer() = default;

bool RhiSceneRenderer::Initialize(rhi::Device &device, RhiSceneTextureCallbacks callbacks)
{
    auto &s = *m_impl;
    s.device = &device;
    if (!callbacks.uploadTexture) {
        callbacks.uploadTexture = [&device](const rhi::TextureUploadRequest &request) {
            return device.UploadTexture(request);
        };
    }
    s.textureCallbacks = std::move(callbacks);
    s.viewLayout = device.CreateBindingLayout(SceneShaderViewLayout());
    SceneRenderExtractor::SetMaterialPreparation(
        [this](const std::shared_ptr<InxMaterial> &material) { PrepareMaterial(*material); });

    const auto solid = [&](std::array<uint8_t, 4> pixel, bool srgb) {
        TextureCpuData data;
        data.dimension = TextureDimension::Texture2D;
        data.semantic = TextureSemantic::Color;
        data.format = srgb ? TextureFormat::Rgba8Srgb : TextureFormat::Rgba8UNorm;
        data.mipLevels.push_back({1, 1, 1, 0, 4, 4, 4});
        data.bytes.assign(pixel.begin(), pixel.end());
        const auto sampler = MaterialSamplerDescription("linear", "repeat", 1, 1, device.GetCapabilities());
        TextureUploadBatch upload(data, sampler);
        return s.textureCallbacks.uploadTexture(upload.GetRequest());
    };
    s.white = solid({255, 255, 255, 255}, true);
    s.black = solid({0, 0, 0, 255}, true);
    s.normal = solid({128, 128, 255, 255}, false);
    if (!s.white || !s.black || !s.normal)
        return false;

    std::array<uint32_t, 16> zero{};
    s.Upload(s.dummy, zero.data(), sizeof(zero), rhi::BufferUsageFlags::Storage);
    return true;
}

void RhiSceneRenderer::SetOutputSize(uint32_t width, uint32_t height)
{
    auto &s = *m_impl;
    if (s.outputWidth == width && s.outputHeight == height)
        return;
    s.renderTextures.Resize(std::nullopt, width, height);
    s.outputWidth = width;
    s.outputHeight = height;
}

std::shared_ptr<rhi::RenderTexture> RhiSceneRenderer::CreateRenderTexture(const rhi::RenderTextureDesc &description)
{
    auto &s = *m_impl;
    return s.renderTextures.Create(*s.device, description, SceneManager::Instance().CurrentWorld().id, s.outputWidth,
                                   s.outputHeight);
}

std::shared_ptr<rhi::RenderTexture> RhiSceneRenderer::LoadRenderTexture(const std::string &guid)
{
    auto description = AssetRegistry::Instance().LoadAsset<rhi::RenderTextureDesc>(guid, ResourceType::RenderTexture);
    if (!description)
        throw std::invalid_argument("RenderTexture requires an imported asset GUID: " + guid);
    auto &s = *m_impl;
    return s.renderTextures.Load(*s.device, guid, std::move(description), SceneManager::Instance().CurrentWorld().id,
                                 s.outputWidth, s.outputHeight);
}

void RhiSceneRenderer::PrepareMaterial(InxMaterial &material)
{
    ShaderLoader::PrepareMaterial(material);
    if (material.NeedsTextureAssetResolution())
        material.ResolveRenderTextureAssets([this](const std::string &guid) { return LoadRenderTexture(guid); });
}

void RhiSceneRenderer::StageFrame(const EngineGlobalsUBO &frame)
{
    auto &s = *m_impl;
    s.frameGlobals = frame;
    ++s.frameIndex;
    const auto retireUnused = [&](auto &values, uint64_t maxIdleFrames) {
        for (auto it = values.begin(); it != values.end();)
            it = it->second.lastFrame + maxIdleFrames < s.frameIndex ? values.erase(it) : std::next(it);
    };
    retireUnused(s.geometry, 1);
    s.lastResolvedVertices = nullptr;
    s.lastResolvedGeometry = nullptr;
    retireUnused(s.ownedGeometry, 1);
    for (auto &[id, viewEntry] : s.views)
        retireUnused(viewEntry.materials, 64);
    for (auto it = s.materialPipelines.begin(); it != s.materialPipelines.end();)
        it = it->second.use_count() == 1 ? s.materialPipelines.erase(it) : std::next(it);
    s.current = nullptr;
}

void RhiSceneRenderer::SetSkyEnabledForDiagnostics(bool enabled) noexcept
{
    m_impl->skyEnabled = enabled;
}

void RhiSceneRenderer::SetShadowsEnabledForDiagnostics(bool enabled) noexcept
{
    m_impl->shadowsEnabled = enabled;
}

std::shared_ptr<const rhi::TextureResource>
RhiSceneRenderer::ResolveSampledTexture(const std::string &guid, const MaterialTextureSampler *sampler)
{
    return m_impl->ResolveTexture(guid, sampler ? *sampler : MaterialTextureSampler{});
}

std::shared_ptr<const rhi::TextureResource> RhiSceneRenderer::ResolveGraphTextureAsset(const std::string &guid)
{
    return m_impl->ResolveTexture(guid, {}, true);
}

std::optional<raytracing::RayLitTexture>
RhiSceneRenderer::ResolveRayLitTexture(const InxMaterial &material, const RendererParameterBlock *parameters,
                                       std::string_view name)
{
    using namespace raytracing;
    const auto reference = ResolveRayLitTextureReference(material, parameters, name);
    if (const auto *solid = std::get_if<RayLitSolidTexture>(&reference))
        return *solid;
    const auto &guid = std::get<std::string>(reference);
    const auto *authoredSampler = material.GetTextureSampler(std::string(name));
    const auto sampler = authoredSampler ? *authoredSampler : MaterialTextureSampler{};
    auto &s = *m_impl;
    if (!s.textureCallbacks.resolveAsset)
        throw std::invalid_argument("Ray Lit texture asset resolver is unconfigured: " + guid);
    const auto lookup = s.textureCallbacks.resolveAsset(guid, sampler);
    if (lookup.status == RhiSceneTextureCallbacks::AssetStatus::Pending)
        return std::nullopt;
    if (!lookup.texture)
        throw std::invalid_argument("Ray Lit texture asset is unavailable: " + guid);

    const auto &registry = AssetRegistry::Instance();
    const uint64_t version = registry.GetAssetVersion(guid);
    const std::string cacheKey = guid + '\x1e' + FormatMaterialSamplerKey(sampler);
    auto &cached = s.rayTextureViews[cacheKey];
    if (!cached.view || cached.source != lookup.texture.get() || cached.version != version) {
        const auto &image = *lookup.texture;
        cached.source = lookup.texture.get();
        cached.version = version;
        cached.view = std::make_shared<const rhi::TextureGpuView>(
            guid, version, image.GetTexture(), image.GetView(), image.GetSampler(), image.GetResidentBytes(),
            lookup.texture, image.GetFormat(), image.GetViewDesc(), image.GetUploadSubmission());
    }
    const auto pageClass =
        rhi::IsSrgbFormat(cached.view->GetFormat()) ? RayTexturePageClass::Color : RayTexturePageClass::Data;
    return CaptureRayTexturePageSource(*s.device, cached.view, registry.GetAssetContentGeneration(guid), pageClass);
}

void RhiSceneRenderer::ConfigureCamera(Camera &camera)
{
    auto &s = *m_impl;
    const auto output = PrepareCameraRenderOutput(camera, *s.device,
                                                  [this](const std::string &guid) { return LoadRenderTexture(guid); });
    const auto target = output ? output->Acquire() : nullptr;
    ConfigureCameraRenderExtent(camera, target.get(), s.outputWidth, s.outputHeight);
}

bool RhiSceneRenderer::CaptureViews(RenderWorldPublication &publication, const RenderWorldPublication *previous,
                                    RenderPipelineCallback &pipeline, const FullscreenPipelineCache &programs)
{
    RenderViewCaptureServices services;
    services.culler = &SceneRenderBridge::Instance().GetSceneRenderer();
    services.includeShadowCasters = m_impl->shadowsEnabled;
    services.prepareMaterial = [this](const auto &material) { PrepareMaterial(*material); };
    services.acquireProgram = [&programs](const auto &name) { return programs.AcquireProgram(name); };
    const auto latestDisplay =
        publication.world ? SceneRenderBridge::Instance().AcquireLatestDisplayPublication(publication.world->WorldId())
                          : nullptr;
    services.retainedPlan = [previous, latestDisplay](uint64_t cameraId) -> std::shared_ptr<const RenderViewPlan> {
        if (previous) {
            const auto found = previous->plans.find(cameraId);
            if (found != previous->plans.end())
                return found->second;
        }
        if (latestDisplay) {
            const auto found = latestDisplay->plans.find(cameraId);
            if (found != latestDisplay->plans.end())
                return found->second;
        }
        return nullptr;
    };
    return CaptureRenderWorldViews(publication, previous, pipeline, services);
}

std::vector<MaterialTextureRead>
RhiSceneRenderer::CollectMaterialTextureReads(const RenderViewPlan &plan, const RenderGraphDescription &graph) const
{
    std::vector<MaterialTextureRead> reads;
    for (const auto &pass : graph.passes) {
        const auto *command = pass.PrimaryCommand();
        if (!command)
            continue;
        const auto visitMaterial = [&](const std::shared_ptr<InxMaterial> &material) {
            if (!material)
                return;
            const bool shadow = command->type == GraphCommandType::DrawShadowCasters;
            for (const auto &[name, texture] : material->GetRenderTextures()) {
                if (shadow) {
                    const auto &program = material->GetSelectedShaderArtifact();
                    const auto target = m_impl->device->GetShaderSourceLanguage() == rhi::ShaderSourceLanguage::SpirV
                                            ? ShaderCodeTarget::SpirV : ShaderCodeTarget::Wgsl;
                    if (!program || !SceneMaterialPassReadsResource(*program, ShaderCompileTarget::Shadow, target, name))
                        continue;
                }
                auto generation = material->GetRenderTextureGeneration(name);
                if (generation && std::none_of(reads.begin(), reads.end(), [&](const auto &item) {
                        return item.passName == pass.name && item.generation == generation;
                    }))
                    reads.push_back({pass.name, texture, std::move(generation)});
            }
        };
        const auto visit = [&](const DrawCall &draw) {
            const auto binding = SelectScenePassDraw(*command, draw, false);
            if (binding.material)
                visitMaterial(*binding.material);
        };
        switch (command->type) {
        case GraphCommandType::DrawRenderers:
            for (const auto &draw : plan.culling.visibleRenderers.DrawCalls())
                visit(draw);
            for (const auto &draw : plan.draws)
                visit(draw);
            break;
        case GraphCommandType::DrawShadowCasters:
            if (m_impl->shadowsEnabled) {
                for (const auto &draw : plan.culling.shadowCasters.DrawCalls())
                    visit(draw);
            }
            break;
        case GraphCommandType::DrawSkybox:
            if (m_impl->skyEnabled && plan.view->clearFlags == CameraClearFlags::Skybox)
                visitMaterial(plan.world->Lighting()->skyboxMaterial);
            break;
        default:
            break;
        }
    }
    CanonicalizeMaterialTextureReads(reads);
    return reads;
}

void RhiSceneRenderer::Impl::SelectView(const RenderViewPlan &plan, ViewResources &resources)
{
    frame = plan.world;
    view = plan.view;
    current = &resources;
    width = view->pixelWidth;
    height = view->pixelHeight;
}

bool RhiSceneRenderer::Prepare(const RenderViewPlan &plan, RhiRenderGraph &graph)
{
    auto &s = *m_impl;
    const auto &view = *plan.view;
    auto &resources = s.views[view.cameraId];
    s.SelectView(plan, resources);
    const auto &attachments = graph.GetViewAttachments();
    const bool newGraph = resources.graph != plan.graph;
    if (newGraph) {
        const bool topologyChanged = !resources.graph || !RenderGraphTopologyEquals(*resources.graph, *plan.graph);
        resources.materials.clear();
        resources.graph = plan.graph;
        if (topologyChanged)
            resources.acceptedView.reset();
        resources.useMotion =
            std::any_of(graph.ExecutionOrder().begin(), graph.ExecutionOrder().end(), [&](uint32_t pass) {
                const auto *command = graph.Description().passes[pass].PrimaryCommand();
                return command && UsesInstanceMotion(command->shaderTarget);
            });
    }
    if (!resources.acceptedView || resources.acceptedView->pixelWidth != s.width ||
        resources.acceptedView->pixelHeight != s.height || IsRenderViewCut(*resources.acceptedView, view)) {
        resources.acceptedView.reset();
        resources.motion.Clear();
        resources.temporalSample = 0;
    }
    if (resources.useMotion)
        resources.motion.BeginFrame();
    s.shadowResolution = attachments.shadowResolution;
    resources.shadow = attachments.shadowAtlas;
    if (!resources.shadow) {
        if (!s.defaultShadow)
            s.defaultShadow = s.CreateDepthAttachment(1, 1, 1, true);
        resources.shadow = s.defaultShadow;
    }
    resources.draws.clear();
    s.modelValues.clear();
    s.skinValues.clear();
    s.instanceValues.clear();
    s.boneValues.assign(1, glm::mat4(1));
    const auto &visible = plan.culling.visibleRenderers.DrawCalls();
    s.PrepareLighting(view, graph, {visible, plan.draws});
    const auto &shadowFrame = resources.viewLighting.Lights().GetShadowFrame();
    const bool shadowViewsChanged = resources.shadowDemand.Prepare(shadowFrame);
    const bool useVisibility =
        std::any_of(graph.ExecutionOrder().begin(), graph.ExecutionOrder().end(), [&](const auto index) {
            const auto *command = graph.Description().passes[index].PrimaryCommand();
            return command && UsesUnorderedSceneMeshBatches(*command);
        });
    const auto &worldDraws = plan.world->DrawCalls().drawCalls;
    const std::array shadowWorldRevision{plan.world->WorldId(), plan.world->DrawPublicationRevision()};
    const bool shadowWorldChanged = resources.shadowWorldRevision != shadowWorldRevision;
    if (!shadowFrame.views.empty() && (shadowWorldChanged || shadowViewsChanged)) {
        if (shadowWorldChanged) {
            SceneShadowMeshDemand::PrepareGroups(worldDraws, resources.shadowWorldGroups);
            resources.shadowWorldRevision = shadowWorldRevision;
        }
        resources.shadowDemand.BuildViewMasks(worldDraws, resources.shadowWorldGroups, resources.shadowWorldMasks);
    }
    const bool directWorldVisibleList = (&visible == &worldDraws);
    std::unordered_set<RenderDrawIdentity, RenderDrawIdentityHash> visibleDraws;
    if (!directWorldVisibleList) {
        visibleDraws.reserve(visible.size());
        for (const auto &draw : visible)
            if (draw.frustumVisible)
                visibleDraws.insert(draw.identity);
    }
    s.lastResolvedVertices = nullptr;
    s.lastResolvedGeometry = nullptr;
    for (size_t index = 0; index < worldDraws.size(); ++index) {
        const auto &draw = worldDraws[index];
        if (!draw.material)
            continue;
        const bool gpuVisibility =
            useVisibility && !draw.skinBoneMatrices && !draw.isLineGeometry &&
            IsSceneMeshVisibilityMaterial(*draw.material);
        const bool cameraVisible =
            directWorldVisibleList ? draw.frustumVisible : (visibleDraws.find(draw.identity) != visibleDraws.end());
        const auto shadowMask = shadowFrame.views.empty() ? uint64_t{0} : resources.shadowWorldMasks[index];
        if (cameraVisible || shadowMask)
            s.AddDraw(draw, false, cameraVisible, gpuVisibility, shadowMask);
    }
    for (const auto &draw : plan.draws)
        s.AddDraw(draw, false, draw.frustumVisible, false, resources.shadowDemand.ViewMask(draw));
    if (s.skyEnabled && view.clearFlags == CameraClearFlags::Skybox && s.frame->Lighting()->skyboxMaterial) {
        auto sky = MakeSceneSkyboxDraw(s.frame->Lighting()->skyboxMaterial);
        sky.castsShadows = false;
        s.AddDraw(sky, true, true, false, 0);
    }
    const bool preserveDrawOrder =
        std::any_of(graph.ExecutionOrder().begin(), graph.ExecutionOrder().end(), [&](const auto index) {
            const auto *command = graph.Description().passes[index].PrimaryCommand();
            return command && command->sortMode == "preserve";
        });
    if (!preserveDrawOrder && resources.draws.size() > 1) {
        const auto drawTier = [](const Impl::Draw &draw) noexcept -> uint32_t {
            if (draw.sky)
                return 2u;
            const auto &mat = *draw.source.material;
            const auto &state = mat.GetRenderState();
            if (state.blendEnable || mat.GetRenderQueue() >= 2500)
                return 1u;
            return 0u;
        };
        std::sort(resources.draws.begin(), resources.draws.end(),
                  [&](const Impl::Draw &a, const Impl::Draw &b) noexcept {
                      const uint32_t tierA = drawTier(a);
                      const uint32_t tierB = drawTier(b);
                      if (tierA != tierB)
                          return tierA < tierB;
                      if (tierA != 0u) {
                          const int queueA = a.source.material->GetRenderQueue();
                          const int queueB = b.source.material->GetRenderQueue();
                          if (queueA != queueB)
                              return queueA < queueB;
                          return a.instance < b.instance;
                      }
                      const auto &matA = *a.source.material;
                      const auto &matB = *b.source.material;
                      const auto &stateA = matA.GetRenderState();
                      const auto &stateB = matB.GetRenderState();
                      const auto poseA = PoseAllocations(a.source.devicePose, {a.previousPose});
                      const auto poseB = PoseAllocations(b.source.devicePose, {b.previousPose});
                      const auto keyA = std::make_tuple(
                          matA.GetRenderQueue(), stateA.alphaClipEnabled, !a.gpuVisibility,
                          matA.GetSelectedShaderArtifact().get(), static_cast<uint32_t>(stateA.cullMode),
                          stateA.depthWriteEnable, stateA.depthTestEnable,
                          static_cast<uint32_t>(stateA.depthCompareOp), a.source.material.get(),
                          a.source.parameterBlock.get(), SceneMeshBufferKey(poseA.models),
                          SceneMeshBufferKey(poseA.previousModels), SceneMeshBufferKey(poseA.bounds),
                          SceneMeshBufferKey(a.vertexBuffer),
                          a.indices ? SceneMeshBufferKey(a.indices->GetBuffer()) : uint64_t{0},
                          static_cast<uint32_t>(a.indexFormat), a.source.indexCount, a.source.indexStart,
                          a.source.vertexStart, ~a.shadowMask, a.instance);
                      const auto keyB = std::make_tuple(
                          matB.GetRenderQueue(), stateB.alphaClipEnabled, !b.gpuVisibility,
                          matB.GetSelectedShaderArtifact().get(), static_cast<uint32_t>(stateB.cullMode),
                          stateB.depthWriteEnable, stateB.depthTestEnable,
                          static_cast<uint32_t>(stateB.depthCompareOp), b.source.material.get(),
                          b.source.parameterBlock.get(), SceneMeshBufferKey(poseB.models),
                          SceneMeshBufferKey(poseB.previousModels), SceneMeshBufferKey(poseB.bounds),
                          SceneMeshBufferKey(b.vertexBuffer),
                          b.indices ? SceneMeshBufferKey(b.indices->GetBuffer()) : uint64_t{0},
                          static_cast<uint32_t>(b.indexFormat), b.source.indexCount, b.source.indexStart,
                          b.source.vertexStart, ~b.shadowMask, b.instance);
                      return keyA < keyB;
                  });
        for (uint32_t i = 0; i < resources.draws.size(); ++i)
            resources.draws[i].instance = i;
    }
    bool ready = s.PrepareVisibility(view);
    resources.usesGrid = GraphUsesForwardPlus(graph.Description());
    if (resources.usesGrid && !resources.grid) {
        if (!s.gridProgram) {
            s.gridProgram = lighting::ForwardPlusLightGrid::CreateProgram(
                *s.device, LoadBuiltinSceneProgram(BuiltinSceneProgram::ForwardPlusGrid));
        }
        ready &= lighting::ForwardPlusLightGrid::TryPublishProgram(*s.gridProgram);
    }
    ready &= s.PrepareDrawPasses(graph);
    if (!ready)
        return false;
    std::vector<const GraphCommandDesc *> directPasses;
    for (const auto index : graph.ExecutionOrder()) {
        const auto *command = graph.Description().passes[index].PrimaryCommand();
        if (command && command->type == GraphCommandType::DrawRenderers && !UsesUnorderedSceneMeshBatches(*command))
            directPasses.push_back(command);
    }
    for (auto &draw : resources.draws) {
        if (!draw.gpuVisibility || draw.shadowMask ||
            std::any_of(directPasses.begin(), directPasses.end(), [&](const auto *command) {
                return SelectScenePassDraw(*command, draw.source, draw.sky).material != nullptr;
            })) {
            s.PrepareDirectInstance(draw);
        }
    }
    if (s.modelValues.empty()) {
        s.modelValues.emplace_back(1);
        s.skinValues.emplace_back();
        s.instanceValues.emplace_back();
    }
    s.Storage(s.current->models, s.modelValues);
    s.Storage(s.current->skins, s.skinValues);
    s.Storage(s.current->bones, s.boneValues);
    s.Storage(s.current->instances, s.instanceValues);
    return true;
}

void RhiSceneRenderer::BeginRecording(const RenderViewPlan &plan, RhiRenderGraph &graph)
{
    auto &s = *m_impl;
    const auto &view = *plan.view;
    auto &resources = s.views.at(view.cameraId);
    s.SelectView(plan, resources);
    if (!resources.acceptedView)
        graph.InvalidateHistory();
    const uint32_t width = s.width;
    const uint32_t height = s.height;
    s.preparedJitter =
        plan.graph->temporalJitter ? RenderViewJitterNdc(resources.temporalSample, width, height) : glm::vec2(0.0f);
    s.preparedProjection = JitterRenderViewProjection(view.projection, s.preparedJitter);
    s.preparedViewProjection = s.preparedProjection * view.view;
    const auto &previousProjection =
        resources.acceptedView ? resources.previousViewProjection : s.preparedViewProjection;
    const auto viewport =
        BuildViewCameraUniform(view.view, s.preparedProjection, previousProjection, view.nearClip, view.farClip);
    s.Uniform(resources.camera, viewport);
    const auto globals = BuildRenderViewGlobals(
        s.frameGlobals, viewport, graph.GetRenderViewContext(),
        {resources.acceptedView ? resources.previousTime : s.frameGlobals.time.x, s.preparedJitter,
         resources.acceptedView ? s.preparedJitter - resources.previousJitter : glm::vec2(0.0f),
         graph.AcceptedRayGeometry(), graph.AcceptedSampleIndex(), graph.RayViewFlags(), view.dithering, view.stopNaNs,
         graph.Description().outputDisplayEncoded});
    s.Uniform(s.current->globals, globals);
    const auto &buffers = graph.Description().buffers;
    if (std::any_of(buffers.begin(), buffers.end(),
                    [](const auto &buffer) { return buffer.frameBuffer == GraphFrameBuffer::WorldSurfaces; })) {
        const auto &records = plan.world->SurfaceRecords();
        if (!records)
            throw std::runtime_error("Surface records require an acquired RenderWorld");
        resources.surfaceRecords = records->Acquire(*s.device);
    } else {
        resources.surfaceRecords.reset();
    }
    if (s.current->usesGrid) {
        if (!s.current->grid) {
            s.current->grid = std::make_unique<lighting::ForwardPlusLightGrid>();
            if (!s.current->grid->Initialize(s.gridProgram, 1))
                throw std::runtime_error("Forward+ view initialization failed");
        }
        const auto localCount = resources.viewLighting.Lights().GetCanonicalLightSnapshot().localLights.size();
        if (!s.current->grid->PrepareFrame(0, width, height, static_cast<uint32_t>(localCount),
                                           CanonicalLightAffectsGeometry, s.current->canonicalLights->GetBuffer()))
            throw std::runtime_error("Forward+ view preparation failed");
        for (const auto &retired : s.current->grid->TakeRetiredResources()) {
            s.device->Release(retired.bindGroup);
            s.device->Release(retired.consumerBindGroup);
            s.device->Release(retired.headers);
            s.device->Release(retired.lightMasks);
        }
    }
    s.PrepareFullscreenView();
}

void RhiSceneRenderer::AcceptView()
{
    auto &s = *m_impl;
    auto &resources = *s.current;
    resources.acceptedView = s.view;
    resources.previousViewProjection = s.preparedViewProjection;
    resources.previousJitter = s.preparedJitter;
    resources.previousTime = s.frameGlobals.time.x;
    if (resources.useMotion)
        resources.motion.CommitFrame();
    if (resources.graph->temporalJitter)
        resources.temporalSample = (resources.temporalSample + 1u) % kTemporalJitterSampleCount;
}

void RhiSceneRenderer::ReleaseView(uint64_t cameraId)
{
    auto &s = *m_impl;
    if (const auto entry = s.views.find(cameraId); entry != s.views.end()) {
        if (s.current == &entry->second) {
            s.current = nullptr;
            s.frame.reset();
            s.view.reset();
        }
        s.device->Release(entry->second.particleDefaultGroup);
        s.device->Release(entry->second.particleMaskGroup);
        s.views.erase(entry);
    }
}

bool RhiSceneRenderer::HasPreviousViewSample() const noexcept
{
    return m_impl->current && m_impl->current->acceptedView;
}

std::shared_ptr<GraphEventViewSample> RhiSceneRenderer::CaptureViewSample() const
{
    const auto &s = *m_impl;
    return std::make_shared<GraphEventViewSample>(GraphEventViewSample{
        s.width, s.height, s.preparedJitter, s.view->view, s.preparedProjection, s.view->projection,
        s.current->acceptedView ? std::optional{s.current->previousViewProjection} : std::nullopt});
}

const RenderViewData &RhiSceneRenderer::View() const noexcept
{
    return *m_impl->view;
}

rhi::BindingLayoutHandle RhiSceneRenderer::ViewLayout() const noexcept
{
    return m_impl->viewLayout;
}

ShaderViewBindings RhiSceneRenderer::ParticleView(const rhi::TextureResource *sunShadowMask)
{
    auto &s = *m_impl;
    auto &view = *s.current;
    if (!sunShadowMask) {
        if (!view.particleDefaultGroup.IsValid())
            view.particleDefaultGroup = s.device->CreateBindGroup(view.particleViewDescription);
        return {s.viewLayout, view.particleDefaultGroup, view.globals->GetBuffer()};
    }
    if (!view.particleMaskGroup.IsValid() || view.particleMaskView != sunShadowMask->GetView()) {
        auto group = view.particleViewDescription;
        group.textures[2].texture = sunShadowMask->GetView();
        s.device->Release(view.particleMaskGroup);
        view.particleMaskGroup = s.device->CreateBindGroup(group);
        view.particleMaskView = sunShadowMask->GetView();
    }
    return {s.viewLayout, view.particleMaskGroup, view.globals->GetBuffer()};
}

FullscreenViewResources RhiSceneRenderer::FullscreenView() const noexcept
{
    const auto &view = *m_impl->current;
    const auto &surfaces = view.surfaceRecords;
    return {
        {0, rhi::BindingType::UniformBuffer, view.globals->GetBuffer(), 0, sizeof(EngineGlobalsUBO)},
        &view.fullscreenBindings,
        {1, rhi::BindingType::StorageBuffer, view.canonicalLights->GetBuffer(), 0,
         view.canonicalLights->GetByteSize()},
        surfaces ? rhi::BufferBinding{0, rhi::BindingType::StorageBuffer, surfaces->GetBuffer(), 0,
                                      surfaces->GetByteSize()}
                 : rhi::BufferBinding{}};
}

GraphWorkViewBuffers RhiSceneRenderer::CaptureGraphWorkViewBuffers() const noexcept
{
    const auto &view = *m_impl->current;
    return {view.canonicalLights, view.surfaceRecords, view.canonicalDataBytes};
}

} // namespace infernux
