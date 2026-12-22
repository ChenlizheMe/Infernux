#include "RhiSceneRendererInternal.h"

#include "MaterialBufferBinding.h"
#include "MeshIndexPacking.h"
#include "MeshVertexLayout.h"
#include "RenderWorld.h"
#include "SceneInstancePacking.h"
#include "lighting/CanonicalLightGpuBuffer.h"
#include "shader/BuiltinSceneProgram.h"

#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/ShaderAsset/ShaderAsset.h>
#include <function/scene/LightingData.h>
#include <function/scene/SceneRenderBridge.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace infernux
{

void RhiSceneRenderer::Impl::PrepareLighting(const RenderViewData &cameraView, RhiRenderGraph &graph,
                                             std::initializer_list<lighting::ViewLighting::ReceiverList> receivers)
{
    auto &resources = *current;
    const auto &source = frame->Lighting();
    const auto &panorama = source->environmentPanorama;
    if (panorama ? resources.environmentImage != panorama->image : resources.environmentImage.has_value()) {
        resources.environmentImage = panorama ? std::optional{panorama->image} : std::nullopt;
        resources.environmentPanorama.reset();
        resources.environmentPending = panorama.has_value();
    }
    bool environmentReady = false;
    if (resources.environmentPending && textureCallbacks.resolveAsset) {
        const MaterialTextureSampler sampler;
        const auto &guid = panorama->image.textureGuid;
        const auto lookup = textureCallbacks.resolveAsset(guid, sampler);
        resources.environmentPending = (lookup.status == RhiSceneTextureCallbacks::AssetStatus::Pending);
        if (lookup.status == RhiSceneTextureCallbacks::AssetStatus::Ready && lookup.texture &&
            AssetRegistry::Instance().GetAssetContentGeneration(guid) == panorama->image.contentGeneration) {
            resources.environmentPanorama = lookup.texture;
            environmentReady = true;
            graph.InvalidateHistory();
        }
    }
    const bool lightingChanged =
        resources.viewLighting.Prepare(source, cameraView, shadowsEnabled ? shadowResolution : 0, receivers);
    const auto &lights = resources.viewLighting.Lights();
    const auto &snapshot = lights.GetCanonicalLightSnapshot();
    const auto shadowOverride = graph.UpdateScreenDirectionalShadow(snapshot.directionalLights);
    if (!lightingChanged && !environmentReady && shadowOverride == resources.screenDirectionalShadowOverride)
        return;

    auto lightingData = lights.GetShaderLightingUBO();
    lightingData.shadowViewHeader.w = shadowOverride;
    const auto &image = resources.environmentPanorama ? resources.environmentPanorama : black;
    resources.fullscreenBindings.textures[kEnvironmentPanoramaViewBinding] = {
        kEnvironmentPanoramaViewBinding, rhi::BindingType::SampledTexture, image->GetView()};
    if (resources.environmentPanorama)
        lightingData.environmentPanorama = panorama->radianceAndRotation;
    Uniform(resources.lighting, lightingData);
    resources.screenDirectionalShadowOverride = shadowOverride;
    if (snapshot.generation != resources.canonicalGeneration) {
        const auto upload = lighting::BuildCanonicalLightUpload(snapshot);
        Upload(resources.canonicalLights, upload.bytes.data(), upload.bytes.size(), rhi::BufferUsageFlags::Storage);
        resources.canonicalDataBytes = upload.bytes.size();
        resources.canonicalGeneration = snapshot.generation;
    }
    const auto &shadows = lights.GetShadowFrame();
    resources.shadowCameras.resize(shadows.views.size());
    resources.shadowParameters.resize(shadows.views.size());
    for (size_t i = 0; i < shadows.views.size(); ++i) {
        const auto &shadow = shadows.views[i];
        UniformBufferObject lightView{};
        lightView.view = glm::mat4(1);
        lightView.viewProj = lightView.proj = lightView.previousViewProj = shadow.viewProjection;
        lightView.inverseViewProj = glm::inverse(shadow.viewProjection);
        Uniform(resources.shadowCameras[i], lightView);
        Uniform(resources.shadowParameters[i], shadow.PassParameters());
    }
}

void RhiSceneRenderer::Impl::PrepareFullscreenView()
{
    const std::array<Buffer, 6> buffers{current->canonicalLights, dummy,           dummy,
                                        current->lighting,        current->camera, current->camera};
    std::array<rhi::BufferHandle, 6> handles{};
    for (size_t index = 0; index < buffers.size(); ++index)
        handles[index] = buffers[index]->GetBuffer();
    if (current->usesGrid) {
        handles[1] = current->grid->Frame(0).headers;
        handles[2] = current->grid->Frame(0).lightMasks;
    }
    const auto shadow = current->shadow->GetView();
    if (handles == current->fullscreenBuffers && current->fullscreenShadow == shadow)
        return;
    rhi::BindGroupDesc group;
    group.layout = viewLayout;
    group.textureCount = 3;
    group.textures[0] = {0, rhi::BindingType::SampledTexture, shadow, {}, true};
    group.textures[1] = {6, rhi::BindingType::Sampler, {}, current->shadow->GetSampler(), false};
    group.textures[2] = SunShadowMaskBinding(white->GetView());
    const std::array<uint32_t, 6> bindings{1, 2, 3, 4, 5, 7};
    for (size_t index = 0; index < buffers.size(); ++index) {
        const auto &buffer = buffers[index];
        group.buffers[group.bufferCount++] = {
            bindings[index], index < 3 ? rhi::BindingType::StorageBuffer : rhi::BindingType::UniformBuffer,
            handles[index], 0, buffer->GetByteSize()};
        if (current->usesGrid && (index == 1 || index == 2)) {
            group.buffers[group.bufferCount - 1].byteSize =
                index == 1 ? current->grid->Frame(0).headerCapacityBytes : current->grid->Frame(0).maskCapacityBytes;
        }
    }
    for (uint32_t index = 0; index < group.bufferCount; ++index) {
        const auto &binding = group.buffers[index];
        current->fullscreenBindings.buffers[binding.binding] = binding;
    }
    for (uint32_t index = 0; index < group.textureCount; ++index) {
        const auto &binding = group.textures[index];
        current->fullscreenBindings.textures[binding.binding] = binding;
    }
    device->Release(current->particleDefaultGroup);
    device->Release(current->particleMaskGroup);
    current->particleViewDescription = group;
    current->particleDefaultGroup = {};
    current->particleMaskGroup = {};
    current->particleMaskView = {};
    current->fullscreenBuffers = handles;
    current->fullscreenShadow = shadow;
}

RhiSceneRenderer::Impl::Geometry &RhiSceneRenderer::Impl::ResolveGeometry(const DrawCall &draw)
{
    const bool privateInline = draw.meshDataOwner && draw.meshAssetGuid.empty() && draw.identity.IsValid();
    const uint64_t revision = IsBuiltinMeshGuid(draw.meshAssetGuid) ? uint64_t{1} : draw.meshRuntimeVersion;
    if (!privateInline && draw.meshVertices == lastResolvedVertices && lastResolvedGeometry &&
        !draw.forceBufferUpdate && lastResolvedGeometry->indices &&
        (draw.meshVertexBuffer || lastResolvedGeometry->vertices) &&
        lastResolvedGeometry->owner == draw.meshDataOwner && lastResolvedGeometry->revision == revision &&
        lastResolvedGeometry->sourceIndices == draw.meshIndices &&
        lastResolvedGeometry->sourceFormat == draw.meshIndexFormat) {
        lastResolvedGeometry->lastFrame = frameIndex;
        return *lastResolvedGeometry;
    }
    auto &result = privateInline ? ownedGeometry[draw.identity] : geometry[draw.meshVertices];
    const bool changed =
        !result.indices || result.owner != draw.meshDataOwner || result.revision != revision ||
        result.sourceVertices != draw.meshVertices || result.sourceIndices != draw.meshIndices ||
        result.sourceFormat != draw.meshIndexFormat || result.vertexCount != draw.meshVertices->size() ||
        result.indexCount != draw.meshIndices->size() || (draw.forceBufferUpdate && result.lastFrame != frameIndex);
    if (changed) {
        if (result.vertices && result.vertices.use_count() > 1)
            result.vertices.reset();
        if (result.indices && result.indices.use_count() > 1)
            result.indices.reset();
        result.owner = draw.meshDataOwner;
        result.sourceVertices = draw.meshVertices;
        result.sourceIndices = draw.meshIndices;
        result.revision = revision;
        result.sourceFormat = draw.meshIndexFormat;
        result.vertexCount = draw.meshVertices->size();
        result.indexCount = draw.meshIndices->size();
        PackedMeshIndexStreams packed;
        const auto range = PackMeshIndexRange(packed, draw.meshIndexFormat, 0, result.vertexCount, *draw.meshIndices, 0,
                                              result.indexCount);
        result.format = range.format;
        if (range.format == MeshIndexFormat::UInt16) {
            Upload(result.indices, packed.uint16Indices.data(), packed.uint16Indices.size() * sizeof(uint16_t),
                   rhi::BufferUsageFlags::Index);
        } else {
            Upload(result.indices, packed.uint32Indices.data(), packed.uint32Indices.size() * sizeof(uint32_t),
                   rhi::BufferUsageFlags::Index);
        }
    }
    if (!draw.meshVertexBuffer && (changed || !result.vertices)) {
        Upload(result.vertices, draw.meshVertices->data(), result.vertexCount * sizeof(Vertex),
               rhi::BufferUsageFlags::Vertex);
    }
    result.lastFrame = frameIndex;
    if (!privateInline) {
        lastResolvedVertices = draw.meshVertices;
        lastResolvedGeometry = &result;
    }
    return result;
}

RhiSceneRenderer::Impl::Material &RhiSceneRenderer::Impl::ResolveMaterial(const InxMaterial &material,
                                                                          const RendererParameterBlock *parameters,
                                                                          const RenderPoseAllocations &pose)
{
    auto &result = current->materials[{&material, parameters, pose}];
    const bool invertCulling = view->invertCulling;
    if (result.artifact != material.GetSelectedShaderArtifact() || !(result.state == material.GetRenderState()) ||
        result.invertCulling != invertCulling) {
        result = {};
        result.artifact = material.GetSelectedShaderArtifact();
        result.state = material.GetRenderState();
        result.invertCulling = invertCulling;
    }
    result.lastFrame = frameIndex;
    return result;
}

void RhiSceneRenderer::Impl::AddDraw(const DrawCall &source, bool sky, bool cameraVisible, bool gpuVisibility,
                                     uint64_t shadowMask)
{
    if (!source.meshVertices || !source.meshIndices || !source.indexCount || !source.material)
        return;
    auto &mesh = ResolveGeometry(source);
    Draw draw;
    draw.source = source;
    draw.source.frustumVisible = cameraVisible;
    draw.sky = sky;
    draw.gpuVisibility = gpuVisibility;
    draw.shadowMask = shadowMask;
    draw.vertices = mesh.vertices;
    draw.indices = mesh.indices;
    draw.indexFormat = mesh.format;
    draw.vertexBytes = mesh.vertexCount * sizeof(Vertex);
    if (source.meshVertexBuffer) {
        draw.residentVertices = source.meshVertexBuffer->Freeze();
        draw.vertexBuffer = AcceptedBuffer(draw.residentVertices);
    } else {
        draw.vertexBuffer = mesh.vertices->GetBuffer();
    }
    auto &draws = current->draws;
    draw.instance = static_cast<uint32_t>(draws.size());
    if (current->useMotion) {
        if (const auto *previous = current->motion.Previous(source.identity, source.skinContinuity, source.devicePose))
            draw.previousPose = previous->devicePose.value;
    }
    draws.push_back(std::move(draw));
}

void RhiSceneRenderer::Impl::PrepareDirectInstance(Draw &draw)
{
    const auto &source = draw.source;
    draw.directInstance = static_cast<uint32_t>(modelValues.size());
    modelValues.push_back(source.worldMatrix);
    const auto *previous = current->useMotion
                               ? current->motion.Previous(source.identity, source.skinContinuity, source.devicePose)
                               : nullptr;
    skinValues.push_back(BuildSceneSkinInstanceData(source, previous, [&](const std::vector<glm::mat4> &palette) {
        const auto offset = static_cast<uint32_t>(boneValues.size());
        boneValues.insert(boneValues.end(), palette.begin(), palette.end());
        return offset;
    }));
    instanceValues.push_back(BuildSceneInstanceAuxData(source, previous));
}

void RhiSceneRenderer::Impl::PrepareVisibilityInputs(ViewResources &resources)
{
    // Reuse packed candidates only while the world, accepted motion history,
    // batch membership and physical geometry bindings describe the same input.
    const std::array revision{frame->WorldId(),
                              frame->StructuralRevision(),
                              frame->ContentRevision(),
                              frame->TransformRevision(),
                              frame->PoseRevision(),
                              frame->PoseBindingRevision(),
                              resources.useMotion ? resources.motion.AcceptedRevision() : uint64_t{0},
                              InxMaterial::GetRoutingPublicationRevision()};
    const auto batchKey = [](const Draw &draw) -> std::optional<SceneMeshBatchKey> {
        if (!draw.gpuVisibility)
            return std::nullopt;
        const auto &source = draw.source;
        return SceneMeshBatchKey{source.material.get(),
                                 source.parameterBlock.get(),
                                 PoseAllocations(source.devicePose, {draw.previousPose}),
                                 SceneMeshBufferKey(draw.vertexBuffer),
                                 SceneMeshBufferKey(draw.indices->GetBuffer()),
                                 draw.indexFormat,
                                 source.indexCount,
                                 source.indexStart,
                                 source.vertexStart};
    };
    auto &cache = resources.visibilityInputs;
    const auto &draws = resources.draws;
    if (cache.inputRevision && cache.sourceRevision == revision && cache.draws.size() == draws.size() &&
        std::equal(draws.begin(), draws.end(), cache.draws.begin(), [&](const Draw &draw, const auto &cached) {
            return (!draw.gpuVisibility || draw.source.identity == cached.identity) && batchKey(draw) == cached.key;
        })) {
        return;
    }

    cache.plan.Clear();
    cache.seeds.clear();
    cache.draws.clear();
    cache.batchStationaryMotion.clear();
    cache.draws.reserve(draws.size());
    for (const auto &draw : draws) {
        auto &entry = cache.draws.emplace_back();
        entry.identity = draw.source.identity;
        entry.key = batchKey(draw);
        if (entry.key) {
            entry.location = cache.plan.Add(draw.source, static_cast<uint32_t>(cache.seeds.size()), *entry.key);
            const auto seed = MakeSceneMeshInstanceSeed(draw.source, resources.useMotion ? &resources.motion : nullptr);
            cache.seeds.push_back(seed);
            const auto *mat = draw.source.material.get();
            const auto *artifact = mat ? mat->GetSelectedShaderArtifact().get() : nullptr;
            constexpr uint32_t kMask = kGPUInstanceAuxFlagValidHistory | kGPUInstanceAuxFlagDevicePose;
            const bool instanceStationary =
                mat != nullptr && mat->GetVertShaderName() == kStandardVertexShaderId &&
                SceneDrawMatchesMaterial(GraphMaterialFilter::DeferredCompatible, artifact) &&
                (seed.object.z & kMask) == kGPUInstanceAuxFlagValidHistory && seed.previous == seed.model;
            if (entry.location.head)
                cache.batchStationaryMotion.push_back(instanceStationary ? 1u : 0u);
            else if (!instanceStationary && entry.location.batch < cache.batchStationaryMotion.size())
                cache.batchStationaryMotion[entry.location.batch] = 0u;
        } else {
            cache.plan.BreakBatch();
        }
    }
    cache.fits = cache.plan.FitsDevice(device->GetCapabilities());
    if (!cache.fits) {
        cache.plan.Clear();
        cache.seeds.clear();
        cache.batchStationaryMotion.clear();
    }
    auto &batchCounts = resources.visibilityBatchInstanceCounts;
    batchCounts.clear();
    batchCounts.reserve(cache.plan.batches.size());
    for (const auto &batch : cache.plan.batches)
        batchCounts.push_back(batch.instanceCount);
    cache.sourceRevision = revision;
    ++cache.inputRevision;
}

bool RhiSceneRenderer::Impl::PrepareVisibility(const RenderViewData &camera)
{
    PrepareVisibilityInputs(*current);
    const auto &cache = current->visibilityInputs;
    const auto &visibilityPlan = cache.plan;
    for (size_t index = 0; index < current->draws.size(); ++index) {
        auto &draw = current->draws[index];
        if (!draw.gpuVisibility)
            continue;
        draw.gpuVisibility = cache.fits;
        draw.visibilityBatch = cache.draws[index].location.batch;
        draw.visibilityHead = cache.draws[index].location.head;
    }
    if (!visibilityPlan.candidates.empty() && !current->visibility) {
        if (!visibilityProgram) {
            visibilityProgram = std::make_shared<SceneMeshVisibilityProgram>(
                *device, LoadBuiltinSceneProgram(BuiltinSceneProgram::MeshVisibility));
        }
        if (!visibilityProgram->TryPublish())
            return false;
        current->visibility = std::make_unique<SceneMeshVisibilityFrame>(visibilityProgram);
    }
    if (current->visibility) {
        Frustum frustum;
        frustum.ExtractFromMatrix(camera.viewProjection);
        const auto &culler = SceneRenderBridge::Instance().GetSceneRenderer();
        current->visibility->Prepare(visibilityPlan.candidates, visibilityPlan.batches, frustum, camera.cullingMask,
                                     culler.IsFrustumCullingEnabled() ? (1u << Frustum::Count) - 1u : 0u,
                                     visibilityPlan.batchBounds, cache.seeds, cache.inputRevision);
    }
    return true;
}

bool RhiSceneRenderer::Impl::BindResources(const Draw &draw, uint32_t shadowView, bool visibleInstances,
                                           const rhi::TextureResource *sunShadowMask,
                                           const ShaderResourceLayout &resource, rhi::BindGroupDesc &group)
{
    const auto &binding = resource.binding;
    const auto addBuffer = [&](rhi::BufferHandle handle, uint64_t bytes) {
        group.buffers[group.bufferCount++] = {binding.binding, binding.type, handle, 0, bytes};
    };
    const auto addOwned = [&](const Buffer &buffer) { addBuffer(buffer->GetBuffer(), buffer->GetByteSize()); };

    if (resource.set == 0) {
        const auto &material = *draw.source.material;
        const MaterialProperty *property = material.GetProperty(resource.name);
        if (draw.source.parameterBlock) {
            const auto found = draw.source.parameterBlock->properties.find(resource.name);
            if (found != draw.source.parameterBlock->properties.end())
                property = &found->second;
        }
        if (binding.type == rhi::BindingType::StorageBuffer) {
            const auto buffer = ResolveMaterialBuffer(material, draw.source.parameterBlock.get(), resource.name);
            if (!buffer || !buffer->GetLastWriteSubmission().IsValid())
                return false;
            ValidateMaterialBufferBinding(resource, *buffer);
            addBuffer(AcceptedBuffer(buffer), buffer->GetByteSize());
            return true;
        }
        const auto &guid = std::get<std::string>(property->value);
        const auto *sampler = material.GetTextureSampler(resource.name);
        Texture texture;
        if (auto target = material.GetRenderTextureGeneration(resource.name))
            texture = target->color;
        else
            texture = ResolveTexture(guid.empty() ? std::string(material.GetTextureDefault(resource.name)) : guid,
                                     sampler ? *sampler : MaterialTextureSampler{});
        if (!texture)
            return false;
        group.textures[group.textureCount++] = {binding.binding, binding.type, texture->GetView(),
                                                texture->GetSampler(), binding.depthRead};
        return true;
    }

    if (resource.set == 1) {
        switch (binding.binding) {
        case 0:
        case 6:
            group.textures[group.textureCount++] = {binding.binding, binding.type, current->shadow->GetView(),
                                                    current->shadow->GetSampler(), binding.depthRead};
            return true;
        case 1:
            addOwned(current->canonicalLights);
            return true;
        case 2:
        case 3:
            if (current->usesGrid) {
                const auto &grid = current->grid->Frame(0);
                addBuffer(binding.binding == 2 ? grid.headers : grid.lightMasks,
                          binding.binding == 2 ? grid.headerCapacityBytes : grid.maskCapacityBytes);
            } else {
                addOwned(dummy);
            }
            return true;
        case 4:
            addOwned(current->lighting);
            return true;
        case 5:
            addOwned(shadowView == UINT32_MAX ? current->camera : current->shadowCameras[shadowView]);
            return true;
        case 7:
            addOwned(current->shadowParameters[shadowView]);
            return true;
        case kSunShadowMaskViewBinding:
            group.textures[group.textureCount++] = {
                binding.binding, binding.type, (sunShadowMask ? sunShadowMask : white.get())->GetView(), {}, false};
            return true;
        }
    }

    if (resource.set == 2) {
        const auto &pose = binding.binding == 5 && draw.previousPose ? draw.previousPose : draw.source.devicePose.value;
        switch (binding.binding) {
        case 0:
            addOwned(current->globals);
            return true;
        case 1:
        case 5:
            if (pose)
                addBuffer(AcceptedBuffer(pose->models), pose->models->GetByteSize());
            else if (visibleInstances)
                addBuffer(current->visibility->GetBuffer(visibility::InstanceModels),
                          current->visibility->GetBufferSize(visibility::InstanceModels));
            else
                addOwned(current->models);
            return true;
        case 2:
            if (visibleInstances)
                addBuffer(current->visibility->GetBuffer(visibility::InstanceSkins),
                          current->visibility->GetBufferSize(visibility::InstanceSkins));
            else
                addOwned(current->skins);
            return true;
        case 3:
            addOwned(current->bones);
            return true;
        case 4:
            if (visibleInstances)
                addBuffer(current->visibility->GetBuffer(visibility::InstanceAux),
                          current->visibility->GetBufferSize(visibility::InstanceAux));
            else
                addOwned(current->instances);
            return true;
        case 6:
            if (pose)
                addBuffer(AcceptedBuffer(pose->bounds), pose->bounds->GetByteSize());
            else
                addOwned(dummy);
            return true;
        }
    }

    throw std::invalid_argument("Unsupported scene resource: " + resource.name);
}

std::shared_ptr<SceneMaterialPipeline>
RhiSceneRenderer::Impl::ResolveMaterialPipeline(const std::shared_ptr<const ShaderProgramArtifact> &artifact,
                                                const RenderState &state, const MaterialPassPipelineDescriptor &pass,
                                                bool visibleInstances)
{
    MaterialPipelineKey key{artifact.get(), state, pass, visibleInstances};
    // Threshold and sort queue affect uniform values and draw order; alphaClipEnabled
    // controls depth-only stage omission and EarlyFragmentTests pipeline compilation.
    key.state.alphaClipThreshold = 0.0f;
    key.state.renderQueue = 0;
    if (const auto found = materialPipelines.find(key); found != materialPipelines.end())
        return found->second;

    auto pipeline = std::make_shared<SceneMaterialPipeline>(*device, artifact, state, pass, visibleInstances);
    return materialPipelines.emplace(std::move(key), std::move(pipeline)).first->second;
}

bool RhiSceneRenderer::Impl::PrepareDrawPasses(const RhiRenderGraph &graph)
{
    current->drawPassCount = 0;
    bool ready = true;
    for (const auto index : graph.ExecutionOrder()) {
        for (const auto &command : graph.Description().passes[index].commands) {
            switch (command.type) {
            case GraphCommandType::DrawRenderers:
            case GraphCommandType::DrawSkybox:
            case GraphCommandType::DrawShadowCasters:
                ready &= PrepareDrawPass(command, graph.GetMaterialPass(index));
                break;
            default:
                break;
            }
        }
    }
    return ready;
}

bool RhiSceneRenderer::Impl::PrepareDrawPass(const GraphCommandDesc &command, MaterialPassPipelineDescriptor descriptor)
{
    const bool shadow = command.type == GraphCommandType::DrawShadowCasters;
    const bool transparent = command.sortMode == "back_to_front";
    const bool useVisibility = UsesUnorderedSceneMeshBatches(command);
    descriptor.target = shadow ? ShaderCompileTarget::Shadow : command.shaderTarget;
    if (!shadow)
        descriptor.invertCulling = view->invertCulling;
    auto &drawPasses = current->drawPasses;
    auto &drawPassCount = current->drawPassCount;
    if (drawPassCount == drawPasses.size())
        drawPasses.emplace_back();
    auto &pass = drawPasses[drawPassCount++];
    pass.command = &command;
    pass.target = descriptor.target;
    pass.draws.clear();
    const auto shadowCount = shadow ? current->viewLighting.Lights().GetShadowFrame().views.size() : 0;
    pass.shadowDraws.resize(shadowCount);
    for (auto &visible : pass.shadowDraws)
        visible.clear();
    const auto &draws = current->draws;
    bool ready = true;
    MaterialKey lastKey{};
    Material::Program *lastProgram = nullptr;
    bool lastIndirect = false;
    bool lastProgramReady = false;
    for (size_t index = 0; index < draws.size(); ++index) {
        const auto &draw = draws[index];
        if (shadow && draw.shadowMask == 0)
            continue;
        const bool indirect = useVisibility && draw.gpuVisibility;
        if (indirect && !draw.visibilityHead)
            continue;
        const auto binding = SelectScenePassDraw(command, draw.source, draw.sky, indirect);
        if (!binding.material)
            continue;
        if (command.materialFilter == GraphMaterialFilter::DynamicMotion && !command.rendererSelection &&
            command.overrideMaterial.empty() && !command.overrideMaterialValue) {
            if (indirect) {
                if (draw.visibilityBatch < current->visibilityInputs.batchStationaryMotion.size() &&
                    current->visibilityInputs.batchStationaryMotion[draw.visibilityBatch] != 0u)
                    continue;
            } else if (!draw.sky && !draw.source.skinBoneMatrices && !draw.source.isLineGeometry &&
                       !draw.source.devicePose.value && IsSceneMeshVisibilityMaterial(**binding.material) &&
                       (*binding.material)->GetVertShaderName() == kStandardVertexShaderId &&
                       SceneDrawMatchesMaterial(GraphMaterialFilter::DeferredCompatible,
                                                (*binding.material)->GetSelectedShaderArtifact().get())) {
                const auto *prev = current->useMotion
                                       ? current->motion.Previous(draw.source.identity, draw.source.skinContinuity,
                                                                  draw.source.devicePose)
                                       : nullptr;
                if (prev && !prev->devicePose.value && prev->model == draw.source.worldMatrix)
                    continue;
            }
        }
        if (transparent && draw.source.devicePose.value)
            throw std::invalid_argument("Device poses require a device-side transparent sort");

        const auto *parameters = binding.parameters ? binding.parameters->get() : nullptr;
        const auto pose = PoseAllocations(draw.source.devicePose, {draw.previousPose});
        const MaterialKey currentKey{binding.material->get(), parameters, pose};
        Material::Program *programPtr = nullptr;
        if (lastProgram && indirect == lastIndirect && currentKey == lastKey) {
            programPtr = lastProgram;
            ready &= lastProgramReady;
        } else {
            auto &material = ResolveMaterial(**binding.material, parameters, pose);
            auto &program = material.programs[&command][indirect];
            if (!program.bindings || program.pass != descriptor) {
                program = {};
                program.pass = descriptor;
                program.bindings = std::make_unique<SceneMaterialPass>(
                    *device, ResolveMaterialPipeline(material.artifact, material.state, descriptor, indirect));
            }
            lastProgramReady = program.bindings->TryPublishPipeline();
            ready &= lastProgramReady;
            lastKey = currentKey;
            lastIndirect = indirect;
            lastProgram = &program;
            programPtr = &program;
        }
        const float depth = transparent ? SceneDrawViewDepth(draw.source, view->view) : 0.0f;
        pass.draws.push_back({index, depth, binding, programPtr, indirect});
    }
    if (transparent) {
        SortSceneDrawsBackToFront(pass.draws, &OrderedDraw::depth,
                                  [&](const auto &entry) -> const DrawCall & { return draws[entry.index].source; });
    }
    if (shadow) {
        for (uint32_t index = 0; index < pass.draws.size(); ++index) {
            auto mask = draws[pass.draws[index].index].shadowMask;
            for (size_t view = 0; mask; ++view, mask >>= 1)
                if (mask & 1)
                    pass.shadowDraws[view].push_back(index);
        }
    }
    return ready;
}

void RhiSceneRenderer::Impl::RecordDraw(const rhi::GraphicsCommandEncoder &commands, const OrderedDraw &selected,
                                        ShaderCompileTarget target, const rhi::TextureResource *sunShadowMask,
                                        DrawBindState &bindState, uint32_t shadowView, uint32_t instanceCount)
{
    const auto &draws = current->draws;
    const auto &draw = draws[selected.index];
    const auto &binding = selected.binding;
    const auto &material = *binding.material;
    const auto parameters = binding.parameters ? *binding.parameters : nullptr;
    auto &program = *selected.program;
    const bool visibleInstances = selected.indirect;
    const uint32_t slot = shadowView == UINT32_MAX ? 0 : shadowView;
    bool ready = false;
    if (slot < program.preparedFrame.size() && program.preparedFrame[slot] == frameIndex &&
        program.preparedMask[slot] == sunShadowMask) {
        ready = program.preparedReady[slot];
    } else {
        Draw bound = draw;
        bound.source.material = material;
        bound.source.parameterBlock = parameters;
        ready = program.bindings->Prepare(
            material, parameters,
            [&](const auto &resource, auto &group) {
                return BindResources(bound, shadowView, visibleInstances, sunShadowMask, resource, group);
            },
            slot);
        if (slot < program.preparedFrame.size()) {
            program.preparedFrame[slot] = frameIndex;
            program.preparedMask[slot] = sunShadowMask;
            program.preparedReady[slot] = ready;
        }
    }
    if (!ready)
        return;
    const auto pipeline = program.bindings->PipelineHandle();
    if (bindState.pipeline != pipeline) {
        commands.BindPipeline(pipeline);
        bindState.pipeline = pipeline;
        bindState.pass = nullptr;
    }
    if (bindState.pass != program.bindings.get() || bindState.slot != slot) {
        program.bindings->BindGroups(commands, slot);
        bindState.pass = program.bindings.get();
        bindState.slot = slot;
    }
    if (bindState.vertexBuffer != draw.vertexBuffer || bindState.vertexBytes != draw.vertexBytes) {
        commands.BindVertexBuffer(0, draw.vertexBuffer, 0, draw.vertexBytes);
        bindState.vertexBuffer = draw.vertexBuffer;
        bindState.vertexBytes = draw.vertexBytes;
    }
    const auto indexBuffer = draw.indices->GetBuffer();
    const auto indexFormat =
        draw.indexFormat == MeshIndexFormat::UInt16 ? rhi::IndexFormat::Uint16 : rhi::IndexFormat::Uint32;
    if (bindState.indexBuffer != indexBuffer || bindState.indexFormat != indexFormat) {
        commands.BindIndexBuffer(indexBuffer, indexFormat);
        bindState.indexBuffer = indexBuffer;
        bindState.indexFormat = indexFormat;
    }
    if (visibleInstances) {
        current->visibility->DrawIndexed(draw.visibilityBatch, commands);
    } else {
        commands.DrawIndexed(draw.source.indexCount, instanceCount, draw.source.indexStart, draw.source.vertexStart,
                             draw.directInstance);
    }
    if (UsesInstanceMotion(target)) {
        const auto count =
            visibleInstances ? current->visibilityBatchInstanceCounts[draw.visibilityBatch] : instanceCount;
        for (uint32_t index = draw.instance; index < draw.instance + count; ++index) {
            const auto &source = draws[index].source;
            current->motion.Record(source.identity, source.worldMatrix, source.skinBoneMatrices, source.skinContinuity,
                                   source.devicePose);
        }
    }
}

const SceneMeshVisibilityFrame *RhiSceneRenderer::VisibilityWork() const noexcept
{
    return m_impl->current->visibility.get();
}

lighting::ForwardPlusGraphWork RhiSceneRenderer::ForwardPlusWork() const
{
    const auto &s = *m_impl;
    if (!s.current->usesGrid)
        return {};
    return {s.current->grid.get(), 0,
            lighting::MakeForwardPlusGridConstants(s.view->projection, s.preparedViewProjection)};
}

void RhiSceneRenderer::Record(const rhi::GraphicsCommandEncoder &commands, const GraphCommandDesc &command,
                              const rhi::TextureResource *sunShadowMask)
{
    auto &s = *m_impl;
    const auto &draws = s.current->draws;
    const auto &drawPasses = s.current->drawPasses;
    const auto end = drawPasses.begin() + s.current->drawPassCount;
    const auto prepared =
        std::find_if(drawPasses.begin(), end, [&](const auto &pass) { return pass.command == &command; });
    if (prepared == end)
        throw std::logic_error("Scene draw command has no prepared view");
    const auto &orderedDraws = prepared->draws;
    const bool transparent = command.sortMode == "back_to_front";
    const auto canCoalesceDirect = [&](const Impl::OrderedDraw &firstEntry, const Impl::Draw &firstDraw,
                                       const Impl::OrderedDraw &nextEntry, const Impl::Draw &nextDraw,
                                       uint32_t runCount) {
        const auto *firstParams = firstEntry.binding.parameters ? firstEntry.binding.parameters->get() : nullptr;
        const auto *nextParams = nextEntry.binding.parameters ? nextEntry.binding.parameters->get() : nullptr;
        return nextDraw.directInstance == firstDraw.directInstance + runCount &&
               nextDraw.instance == firstDraw.instance + runCount &&
               nextEntry.binding.material->get() == firstEntry.binding.material->get() && nextParams == firstParams &&
               nextDraw.vertexBuffer == firstDraw.vertexBuffer && nextDraw.vertexBytes == firstDraw.vertexBytes &&
               nextDraw.indices->GetBuffer() == firstDraw.indices->GetBuffer() &&
               nextDraw.indexFormat == firstDraw.indexFormat &&
               nextDraw.source.indexCount == firstDraw.source.indexCount &&
               nextDraw.source.indexStart == firstDraw.source.indexStart &&
               nextDraw.source.vertexStart == firstDraw.source.vertexStart &&
               PoseAllocations(nextDraw.source.devicePose, {nextDraw.previousPose}) ==
                   PoseAllocations(firstDraw.source.devicePose, {firstDraw.previousPose});
    };
    Impl::DrawBindState bindState;
    if (command.type == GraphCommandType::DrawShadowCasters) {
        const auto &shadows = s.current->viewLighting.Lights().GetShadowFrame();
        for (uint32_t index = 0; index < shadows.views.size(); ++index) {
            const auto &light = shadows.views[index];
            const auto &rect = light.atlas;
            const uint32_t innerX = rect.x + rect.guard;
            const uint32_t innerY = rect.y + rect.guard;
            const uint32_t innerSize = rect.InnerSize();
            commands.SetViewport(static_cast<float>(innerX), static_cast<float>(innerY), static_cast<float>(innerSize),
                                 static_cast<float>(innerSize), 0.0f, 1.0f);
            commands.SetScissor(innerX, innerY, innerSize, innerSize);
            const auto &visible = prepared->shadowDraws[index];
            for (size_t cursor = 0; cursor < visible.size();) {
                const auto &selected = orderedDraws[visible[cursor]];
                const auto &draw = draws[selected.index];
                uint32_t runCount = 1;
                while (cursor + runCount < visible.size()) {
                    const auto &nextSelected = orderedDraws[visible[cursor + runCount]];
                    const auto &nextDraw = draws[nextSelected.index];
                    if (!canCoalesceDirect(selected, draw, nextSelected, nextDraw, runCount))
                        break;
                    ++runCount;
                }
                s.RecordDraw(commands, selected, prepared->target, sunShadowMask, bindState, index, runCount);
                cursor += runCount;
            }
        }
    } else {
        for (size_t cursor = 0; cursor < orderedDraws.size();) {
            const auto &selected = orderedDraws[cursor];
            const auto &draw = draws[selected.index];
            uint32_t runCount = 1;
            if (!selected.indirect && !transparent) {
                while (cursor + runCount < orderedDraws.size()) {
                    const auto &nextSelected = orderedDraws[cursor + runCount];
                    const auto &nextDraw = draws[nextSelected.index];
                    if (nextSelected.indirect || !canCoalesceDirect(selected, draw, nextSelected, nextDraw, runCount))
                        break;
                    ++runCount;
                }
            }
            s.RecordDraw(commands, selected, prepared->target, sunShadowMask, bindState, UINT32_MAX, runCount);
            cursor += runCount;
        }
    }
}

} // namespace infernux
