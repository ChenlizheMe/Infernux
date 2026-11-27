#include "RhiSceneRendererInternal.h"

#include "MaterialBufferBinding.h"
#include "MeshIndexPacking.h"
#include "MeshVertexLayout.h"
#include "RenderWorld.h"
#include "SceneInstancePacking.h"
#include "lighting/CanonicalLightGpuBuffer.h"
#include "shader/BuiltinSceneProgram.h"

#include <function/resources/AssetRegistry/AssetRegistry.h>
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
    if (resources.environmentSource != panorama) {
        resources.environmentSource = panorama;
        resources.environmentPanorama.reset();
        resources.environmentPending = panorama.has_value();
    }
    bool environmentReady = false;
    if (resources.environmentPending && textureCallbacks.resolveAsset) {
        const MaterialTextureSampler sampler;
        const auto &guid = panorama->textureGuid;
        const auto lookup = textureCallbacks.resolveAsset(guid, sampler);
        resources.environmentPending = (lookup.status == RhiSceneTextureCallbacks::AssetStatus::Pending);
        if (lookup.status == RhiSceneTextureCallbacks::AssetStatus::Ready && lookup.texture &&
            AssetRegistry::Instance().GetAssetContentGeneration(guid) == panorama->contentGeneration) {
            resources.environmentPanorama = lookup.texture;
            environmentReady = true;
            graph.InvalidateHistory();
        }
    }
    const bool lightingChanged =
        resources.viewLighting.Prepare(source, cameraView, shadowsEnabled ? shadowResolution : 0, receivers);
    if (!lightingChanged && !environmentReady)
        return;

    const auto &lights = resources.viewLighting.Lights();
    auto lightingData = lights.GetShaderLightingUBO();
    const auto &image = resources.environmentPanorama ? resources.environmentPanorama : black;
    resources.fullscreenBindings.textures[kEnvironmentPanoramaViewBinding] = {
        kEnvironmentPanoramaViewBinding, rhi::BindingType::SampledTexture, image->GetView()};
    if (resources.environmentPanorama)
        lightingData.environmentPanorama = panorama->radianceAndRotation;
    Uniform(resources.lighting, lightingData);
    const auto &snapshot = lights.GetCanonicalLightSnapshot();
    if (snapshot.generation != resources.canonicalGeneration) {
        const auto upload = lighting::BuildCanonicalLightUpload(snapshot);
        Upload(resources.canonicalLights, upload.bytes.data(), upload.bytes.size(), rhi::BufferUsageFlags::Storage);
        resources.canonicalGeneration = snapshot.generation;
    }
    const auto &shadows = lights.GetShadowFrame();
    resources.shadowCameras.resize(shadows.views.size());
    resources.shadowParameters.resize(shadows.views.size());
    for (size_t i = 0; i < shadows.views.size(); ++i) {
        const auto &shadow = shadows.views[i];
        UniformBufferObject lightView{};
        lightView.model = lightView.view = glm::mat4(1);
        lightView.proj = shadow.viewProjection;
        lightView.previousViewProj = shadow.viewProjection;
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
        group.buffers[group.bufferCount++] = {bindings[index],
                                              index < 3 ? rhi::BindingType::StorageBuffer
                                                        : rhi::BindingType::UniformBuffer,
                                              handles[index], 0, buffer->GetByteSize()};
        if (current->usesGrid && (index == 1 || index == 2)) {
            group.buffers[group.bufferCount - 1].byteSize = index == 1 ? current->grid->Frame(0).headerCapacityBytes
                                                                       : current->grid->Frame(0).maskCapacityBytes;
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
    auto &result = privateInline ? ownedGeometry[draw.identity] : geometry[draw.meshVertices];
    const uint64_t revision = IsBuiltinMeshGuid(draw.meshAssetGuid) ? uint64_t{1} : draw.meshRuntimeVersion;
    const bool changed = !result.indices || result.owner != draw.meshDataOwner || result.revision != revision ||
                         result.sourceVertices != draw.meshVertices || result.sourceIndices != draw.meshIndices ||
                         result.sourceFormat != draw.meshIndexFormat ||
                         result.vertexCount != draw.meshVertices->size() ||
                         result.indexCount != draw.meshIndices->size() ||
                         (draw.forceBufferUpdate && result.lastFrame != frameIndex);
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
        const auto range =
            PackMeshIndexRange(packed, draw.meshIndexFormat, 0, result.vertexCount, *draw.meshIndices, 0,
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

void RhiSceneRenderer::Impl::AddDraw(const DrawCall &source, bool sky, bool cameraVisible, bool gpuVisibility)
{
    if (!source.meshVertices || !source.meshIndices || !source.indexCount || !source.material)
        return;
    auto &mesh = ResolveGeometry(source);
    Draw draw;
    draw.source = source;
    draw.source.frustumVisible = cameraVisible;
    draw.sky = sky;
    draw.gpuVisibility = gpuVisibility;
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
    draw.instance = static_cast<uint32_t>(draws.size());
    if (current->useMotion) {
        if (const auto *previous =
                current->motion.Previous(source.identity, source.skinContinuity, source.devicePose))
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

void RhiSceneRenderer::Impl::PrepareVisibility(const RenderViewData &camera)
{
    visibilityPlan.Clear();
    instanceSeeds.clear();
    for (auto &draw : draws) {
        if (!draw.gpuVisibility) {
            visibilityPlan.BreakBatch();
            continue;
        }
        const auto &source = draw.source;
        const auto location =
            visibilityPlan.Add(source, static_cast<uint32_t>(instanceSeeds.size()),
                               {source.material.get(), source.parameterBlock.get(),
                                PoseAllocations(source.devicePose, {draw.previousPose}),
                                SceneMeshBufferKey(draw.vertexBuffer),
                                SceneMeshBufferKey(draw.indices->GetBuffer()), draw.indexFormat, source.indexCount,
                                source.indexStart, source.vertexStart});
        draw.visibilityBatch = location.batch;
        draw.visibilityHead = location.head;
        instanceSeeds.push_back(MakeSceneMeshInstanceSeed(source, current->useMotion ? &current->motion : nullptr));
    }
    if (!visibilityPlan.FitsDevice(device->GetCapabilities())) {
        for (auto &draw : draws)
            draw.gpuVisibility = false;
        visibilityPlan.Clear();
        instanceSeeds.clear();
    }
    if (!visibilityPlan.candidates.empty() && !current->visibility) {
        if (!visibilityProgram) {
            visibilityProgram = std::make_shared<SceneMeshVisibilityProgram>(
                *device, LoadBuiltinSceneProgram(BuiltinSceneProgram::MeshVisibility));
        }
        current->visibility = std::make_unique<SceneMeshVisibilityFrame>(visibilityProgram);
    }
    if (current->visibility) {
        Frustum frustum;
        frustum.ExtractFromMatrix(camera.viewProjection);
        const auto &culler = SceneRenderBridge::Instance().GetSceneRenderer();
        current->visibility->Prepare(visibilityPlan.candidates, visibilityPlan.batches, frustum, camera.cullingMask,
                                     culler.IsFrustumCullingEnabled() ? (1u << Frustum::Count) - 1u : 0u,
                                     visibilityPlan.batchBounds, instanceSeeds);
    }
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
        const auto &pose =
            binding.binding == 5 && draw.previousPose ? draw.previousPose : draw.source.devicePose.value;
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

void RhiSceneRenderer::Impl::RecordDraw(const rhi::GraphicsCommandEncoder &commands, const Draw &draw,
                                        const GraphCommandDesc &command, const SceneDrawMaterialBinding &binding,
                                        MaterialPassPipelineDescriptor descriptor,
                                        const rhi::TextureResource *sunShadowMask, uint32_t shadowView,
                                        bool visibleInstances, uint32_t instanceCount)
{
    const auto &material = *binding.material;
    const auto parameters = binding.parameters ? *binding.parameters : nullptr;
    descriptor.target = command.shaderTarget;
    if (command.type == GraphCommandType::DrawShadowCasters)
        descriptor.target = ShaderCompileTarget::Shadow;
    else
        descriptor.invertCulling = view->invertCulling;
    const auto poseKey = PoseAllocations(draw.source.devicePose, {draw.previousPose});
    auto &materialEntry = ResolveMaterial(*material, parameters.get(), poseKey);
    auto &program = materialEntry.programs[&command][visibleInstances];
    if (!program.pipeline || program.artifact != material->GetSelectedShaderArtifact() ||
        !(program.state == material->GetRenderState()) || program.pass != descriptor) {
        program = {};
        program.artifact = material->GetSelectedShaderArtifact();
        program.state = material->GetRenderState();
        program.pass = descriptor;
        program.pipeline = std::make_unique<SceneMaterialPass>(*device, program.artifact, program.state, descriptor,
                                                               visibleInstances);
    }
    const uint32_t slot = shadowView == UINT32_MAX ? 0 : shadowView;
    bool ready = false;
    if (slot < program.preparedFrame.size() && program.preparedFrame[slot] == frameIndex &&
        program.preparedMask[slot] == sunShadowMask) {
        ready = program.preparedReady[slot];
    } else {
        Draw bound = draw;
        bound.source.material = material;
        bound.source.parameterBlock = parameters;
        ready = program.pipeline->Prepare(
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
    program.pipeline->Bind(commands, slot);
    commands.BindVertexBuffer(0, draw.vertexBuffer, 0, draw.vertexBytes);
    commands.BindIndexBuffer(draw.indices->GetBuffer(),
                             draw.indexFormat == MeshIndexFormat::UInt16 ? rhi::IndexFormat::Uint16
                                                                         : rhi::IndexFormat::Uint32);
    if (visibleInstances) {
        current->visibility->DrawIndexed(draw.visibilityBatch, commands);
    } else {
        commands.DrawIndexed(draw.source.indexCount, instanceCount, draw.source.indexStart, draw.source.vertexStart,
                             draw.directInstance);
    }
    if (UsesInstanceMotion(descriptor.target)) {
        const auto count =
            visibleInstances ? visibilityPlan.batches[draw.visibilityBatch].instanceCount : instanceCount;
        for (uint32_t index = draw.instance; index < draw.instance + count; ++index) {
            const auto &source = draws[index].source;
            current->motion.Record(source.identity, source.worldMatrix, source.skinBoneMatrices,
                                   source.skinContinuity, source.devicePose);
        }
    }
}

void RhiSceneRenderer::RecordPreparation(const rhi::CommandEncoder &encoder)
{
    auto &s = *m_impl;
    constexpr std::array<SceneVisibilityStage, 4> visibilityStages{
        SceneVisibilityStage::InitializeInstances,
        SceneVisibilityStage::Classify,
        SceneVisibilityStage::PrepareDraws,
        SceneVisibilityStage::Scatter,
    };
    const bool hasVisibilityWork =
        s.current->visibility && std::any_of(visibilityStages.begin(), visibilityStages.end(),
                                             [&](const auto stage) { return s.current->visibility->HasWork(stage); });
    if (!hasVisibilityWork && !s.current->usesGrid)
        return;

    encoder.ComputePass("ScenePreparation", [&](const rhi::ComputeCommandEncoder &commands) {
        if (hasVisibilityWork) {
            for (const auto stage : visibilityStages) {
                if (s.current->visibility->HasWork(stage))
                    s.current->visibility->Record(stage, commands);
            }
        }
        if (s.current->usesGrid) {
            const auto &view = *s.view;
            lighting::ForwardPlusGridConstants constants{};
            std::memcpy(constants.viewProjection, &s.preparedViewProjection[0][0], sizeof(constants.viewProjection));
            constants.viewportAndProjectionScale[2] = std::abs(view.projection[0][0]);
            constants.viewportAndProjectionScale[3] = std::abs(view.projection[1][1]);
            s.current->grid->Record(0, commands, constants);
        }
    });
}

void RhiSceneRenderer::Record(const rhi::GraphicsCommandEncoder &commands, const GraphCommandDesc &command,
                              const MaterialPassPipelineDescriptor &pipeline,
                              const rhi::TextureResource *sunShadowMask)
{
    auto &s = *m_impl;
    const bool shadow = command.type == GraphCommandType::DrawShadowCasters;
    const bool useVisibility = UsesUnorderedSceneMeshBatches(command);
    const bool transparent = command.sortMode == "back_to_front";
    s.orderedDraws.clear();
    for (size_t index = 0; index < s.draws.size(); ++index) {
        const auto &draw = s.draws[index];
        const bool indirect = useVisibility && draw.gpuVisibility;
        if (indirect && !draw.visibilityHead)
            continue;
        const auto binding = SelectScenePassDraw(command, draw.source, draw.sky, indirect);
        if (!binding.material)
            continue;
        if (transparent && draw.source.devicePose.value)
            throw std::invalid_argument("Device poses require a device-side transparent sort");
        const float depth = transparent ? SceneDrawViewDepth(draw.source, s.view->view) : 0.0f;
        s.orderedDraws.push_back({index, depth, binding});
    }
    if (transparent) {
        SortSceneDrawsBackToFront(s.orderedDraws, &Impl::OrderedDraw::depth,
                                  [&](const auto &entry) -> const DrawCall & { return s.draws[entry.index].source; });
    }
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
    if (shadow) {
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
            for (size_t cursor = 0; cursor < s.orderedDraws.size();) {
                const auto &selected = s.orderedDraws[cursor];
                const auto &draw = s.draws[selected.index];
                if (!(draw.source.layerMask & light.cullingMask)) {
                    ++cursor;
                    continue;
                }
                uint32_t runCount = 1;
                while (cursor + runCount < s.orderedDraws.size()) {
                    const auto &nextSelected = s.orderedDraws[cursor + runCount];
                    const auto &nextDraw = s.draws[nextSelected.index];
                    if (!(nextDraw.source.layerMask & light.cullingMask) ||
                        !canCoalesceDirect(selected, draw, nextSelected, nextDraw, runCount))
                        break;
                    ++runCount;
                }
                s.RecordDraw(commands, draw, command, selected.binding, pipeline, sunShadowMask, index, false,
                             runCount);
                cursor += runCount;
            }
        }
    } else {
        for (size_t cursor = 0; cursor < s.orderedDraws.size();) {
            const auto &selected = s.orderedDraws[cursor];
            const auto &draw = s.draws[selected.index];
            const bool indirect = useVisibility && draw.gpuVisibility;
            uint32_t runCount = 1;
            if (!indirect && !transparent) {
                while (cursor + runCount < s.orderedDraws.size()) {
                    const auto &nextSelected = s.orderedDraws[cursor + runCount];
                    const auto &nextDraw = s.draws[nextSelected.index];
                    if ((useVisibility && nextDraw.gpuVisibility) ||
                        !canCoalesceDirect(selected, draw, nextSelected, nextDraw, runCount))
                        break;
                    ++runCount;
                }
            }
            s.RecordDraw(commands, draw, command, selected.binding, pipeline, sunShadowMask, UINT32_MAX, indirect,
                         runCount);
            cursor += runCount;
        }
    }
}

} // namespace infernux
