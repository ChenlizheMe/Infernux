#include "InxVkCoreModular.h"
#include "ProfileConfig.h"
#include "vk/DescriptorBindTrace.h"
#include "vk/RenderStatisticsScope.h"
#include "vk/VkRenderUtils.h"
#include "vk/VkTypes.h"

#include <function/renderer/Frustum.h>
#include <function/renderer/vk/runtime/shader/ShaderProgram.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/scene/LightingData.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <glm/gtc/matrix_transform.hpp>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infernux
{

using lighting::ShadowPassParameters;

bool InxVkCoreModular::PrepareShadowCasterPipelines(const std::vector<DrawCall> &draws, int queueMin, int queueMax,
                                                    VkFormat depthFormat)
{
    PreparedMeshMaterials prepared;
    return PrepareShadowCasterPipelines(draws, queueMin, queueMax, depthFormat, prepared, 1);
}

bool InxVkCoreModular::PrepareShadowCasterPipelines(const std::vector<DrawCall> &draws, int queueMin, int queueMax,
                                                    VkFormat depthFormat, PreparedMeshMaterials &prepared, size_t visit)
{
    if (depthFormat == VK_FORMAT_UNDEFINED)
        return true;

    uintptr_t lastCheckedMaterialKey = 0;
    bool ready = true;
    for (size_t i = 0; i < draws.size(); ++i) {
        const auto &draw = draws[i];
        if (!draw.castsShadows || DrawSetForDomain(draw.identity.domain) != RenderDrawSet::Scene)
            continue;
        const auto &material = GetDrawMaterial(draw);
        const bool rigidGeometry = (!draw.skinBoneMatrices || draw.skinBoneMatrices->empty()) && !draw.isLineGeometry;
        const uintptr_t materialKey =
            material ? (reinterpret_cast<uintptr_t>(material.get()) | (rigidGeometry ? 1u : 0u)) : uintptr_t{0};
        if (!material || materialKey == lastCheckedMaterialKey)
            continue;
        lastCheckedMaterialKey = materialKey;
        if (material->GetRenderQueue() < queueMin || material->GetRenderQueue() > queueMax)
            continue;
        auto &entry = prepared[material];
        if (entry.visited[rigidGeometry] == visit)
            continue;
        entry.visited[rigidGeometry] = visit;
        if (auto *forward = entry.Resolve(*this, material)) {
            const auto &renderState = material->GetRenderState();
            const bool needsCoverage = renderState.alphaClipEnabled || forward->programKey.authoredClip;
            const auto program = ResolveMaterialShadowProgram(*forward, needsCoverage, rigidGeometry);
            if (program)
                ready &= PrepareMaterialShadowPipeline(program, renderState.cullMode, depthFormat, needsCoverage);
        }
    }
    return ready;
}

void InxVkCoreModular::DrawShadowCasters(VkCommandBuffer cmdBuf, uint32_t width, uint32_t height, int queueMin,
                                         int queueMax, ShadowCameraResourceId resourceId, rhi::BufferHandle viewGlobals,
                                         const lighting::ShadowFrame &shadowFrame, int lightIndex, VkFormat depthFormat,
                                         const ShadowViewDrawCallback &additionalDraws)
{
#if INFERNUX_FRAME_PROFILE
    using Clock = std::chrono::high_resolution_clock;
    const auto totalStart = Clock::now();
    auto stageStart = totalStart;
#endif

    // This pass writes shadow depth.
    // The lit pass reads shadowParams.w from the Light component to apply PCF.

    (void)lightIndex;

    // Skip if shadow pipeline infrastructure not ready (lazy init)
    if (!EnsureShadowPipeline(depthFormat) || !EnsureShadowCameraResources(resourceId))
        return;
    auto resourcesIt = m_shadowCameraResources.find(resourceId);
    if (resourcesIt == m_shadowCameraResources.end())
        return;
    ShadowCameraResources &cameraResources = resourcesIt->second;
    const uint32_t viewCount =
        std::min<uint32_t>(static_cast<uint32_t>(shadowFrame.views.size()), lighting::MaxShadowViews);
    if (viewCount == 0)
        return;

#if INFERNUX_FRAME_PROFILE
    ++m_drawShadowCalls;
#endif

    const uint32_t frameIndex = m_currentFrame % m_maxFramesInFlight;

    auto &stream = cameraResources.streamFrames[frameIndex];
    const VkBuffer viewGlobalsBuffer = m_backend.Device().GetRhiDevice().Resolve(viewGlobals);
    if (stream.globalsBuffer != viewGlobalsBuffer) {
        stream.globalsBuffer = viewGlobalsBuffer;
        UpdateShadowCameraStreamDescriptor(stream);
    }

    for (uint32_t viewIndex = 0; viewIndex < viewCount; ++viewIndex) {
        const uint32_t bufferIndex = frameIndex * lighting::MaxShadowViews + viewIndex;
        if (bufferIndex >= cameraResources.mappedPointers.size() || !cameraResources.mappedPointers[bufferIndex])
            return;
        const lighting::ShadowView &shadowView = shadowFrame.views[viewIndex];
        UniformBufferObject view{};
        view.view = glm::mat4(1.0f);
        view.viewProj = view.proj = view.previousViewProj = shadowView.viewProjection;
        view.inverseViewProj = glm::inverse(shadowView.viewProjection);
        const auto parameters = shadowView.PassParameters();
        auto *mapped = static_cast<char *>(cameraResources.mappedPointers[bufferIndex]);
        std::memcpy(mapped, &view, sizeof(view));
        std::memcpy(mapped + m_shadowUniformParametersOffset, &parameters, sizeof(parameters));
    }

    // Bind shadow pipeline once
    // NOTE: Per-material shadow pipelines override this in the inner loop
    VkPipeline lastBoundPipeline = VK_NULL_HANDLE;

    // Reuse the prepared caster list while the draw publication and its
    // material bindings are unchanged. The atlas can still redraw every frame.
    const uint64_t shadowMaterialPublicationGeneration = m_materialPipelineManager.GetPublicationGeneration();
    const uint64_t shadowPipelinePublicationGeneration = m_materialPipelineManager.GetPipelinePublicationGeneration();
    const uint64_t activeShadowBufferIdentity =
        m_shadowDrawCallsPtr ? m_shadowListBufferIdentity : m_drawListBufferIdentity;
#if INFERNUX_FRAME_PROFILE
    auto stageNow = Clock::now();
#endif
    const auto &activeShadowDrawCalls = shadowDrawCalls();
    const bool hasShadowListMetadata = m_shadowListMetadataSource == m_shadowDrawCallsPtr &&
                                       m_shadowListMetadata.size() == activeShadowDrawCalls.size() &&
                                       m_shadowListBufferRevision == m_objectBufferRevision;
    const bool usesMainDrawListMetadata = !m_shadowDrawCallsPtr && m_drawListMetadataSource == m_drawCallsPtr &&
                                          m_drawListMetadata.size() == activeShadowDrawCalls.size() &&
                                          m_drawListBufferRevision == m_objectBufferRevision;
    bool shadowMaterialDescriptorsValid =
        m_shadowScratchPipelinePublicationGeneration == shadowPipelinePublicationGeneration &&
        (m_shadowScratchMaterialPublicationGeneration == shadowMaterialPublicationGeneration ||
         std::all_of(m_resolvedShadowMaterialsScratch.begin(), m_resolvedShadowMaterialsScratch.end(),
                     [this](const auto &entry) {
                         return !entry.second.descriptorSet ||
                                m_materialPipelineManager.IsDescriptorSetLive(entry.second.descriptorSet);
                     }));
    bool reusedShadowScratch =
        m_shadowScratchValid &&
        (m_shadowScratchDrawListActivation == m_drawListActivation ||
         (activeShadowBufferIdentity != 0 && m_shadowScratchBufferIdentity == activeShadowBufferIdentity &&
          (hasShadowListMetadata || usesMainDrawListMetadata))) &&
        shadowMaterialDescriptorsValid && m_shadowScratchDepthFormat == depthFormat &&
        m_shadowScratchQueueMin == queueMin && m_shadowScratchQueueMax == queueMax;
    if (reusedShadowScratch)
        m_shadowScratchMaterialPublicationGeneration = shadowMaterialPublicationGeneration;
    const auto readShadowCaster = [&](uint32_t index) {
        const auto &draw = m_shadowDrawScratch[index];
        return ShadowCasterForDraw(*draw.dc, draw.worldBounds);
    };
    if (reusedShadowScratch && m_shadowScratchDrawListActivation != m_drawListActivation) {
        if (m_shadowScratchImmutableOrDevicePose) {
            const bool needPointerRelink =
                m_shadowDrawScratch.empty() ||
                m_shadowDrawScratch.front().sourceDrawIndex >= activeShadowDrawCalls.size() ||
                m_shadowDrawScratch.back().sourceDrawIndex >= activeShadowDrawCalls.size() ||
                m_shadowDrawScratch.front().dc != &activeShadowDrawCalls[m_shadowDrawScratch.front().sourceDrawIndex] ||
                m_shadowDrawScratch.back().dc != &activeShadowDrawCalls[m_shadowDrawScratch.back().sourceDrawIndex];
            if (needPointerRelink) {
                for (ShadowDraw &sd : m_shadowDrawScratch) {
                    if (sd.sourceDrawIndex >= activeShadowDrawCalls.size()) {
                        reusedShadowScratch = false;
                        break;
                    }
                    sd.dc = &activeShadowDrawCalls[sd.sourceDrawIndex];
                }
            }
        } else {
            size_t lastDirtyGroup = SIZE_MAX;
            std::vector<size_t> dirtyGroups;
            for (size_t idx = 0; idx < m_shadowDrawScratch.size(); ++idx) {
                ShadowDraw &sd = m_shadowDrawScratch[idx];
                if (sd.sourceDrawIndex >= activeShadowDrawCalls.size()) {
                    reusedShadowScratch = false;
                    break;
                }
                const DrawCall &dc = activeShadowDrawCalls[sd.sourceDrawIndex];
                const bool drawRigid = (!dc.skinBoneMatrices || dc.skinBoneMatrices->empty()) && !dc.isLineGeometry;
                if (!dc.castsShadows || dc.parameterBlock.get() != sd.parameterBlock || drawRigid != sd.rigidGeometry) {
                    reusedShadowScratch = false;
                    break;
                }
                sd.dc = &dc;
                if (sd.worldBounds.min != dc.worldBounds.min || sd.worldBounds.max != dc.worldBounds.max) {
                    sd.worldBounds = dc.worldBounds;
                    const size_t groupIdx = idx / SceneShadowCasterGroups::GroupSize;
                    if (groupIdx != lastDirtyGroup) {
                        dirtyGroups.push_back(groupIdx);
                        lastDirtyGroup = groupIdx;
                    }
                }
            }
            if (reusedShadowScratch && !dirtyGroups.empty()) {
                if (dirtyGroups.size() * 2 >= m_shadowCullGroups.GroupCount()) {
                    m_shadowCullGroups.Prepare(static_cast<uint32_t>(m_shadowDrawScratch.size()), readShadowCaster);
                } else {
                    for (const size_t groupIdx : dirtyGroups)
                        m_shadowCullGroups.RefreshGroup(groupIdx, readShadowCaster);
                }
            }
        }
        if (reusedShadowScratch)
            m_shadowScratchDrawListActivation = m_drawListActivation;
    }
    if (reusedShadowScratch && !m_shadowBindlessIndicesScratch.empty()) {
        m_backend.Device().GetRhiDevice().MarkBindlessTexturesUsed(m_shadowBindlessIndicesScratch.data(),
                                                                   m_shadowBindlessIndicesScratch.size());
    }
    std::vector<DrawListMetadata> fallbackBufferLeases;
    if (!reusedShadowScratch) {
        m_shadowDrawScratch.clear();
        m_shadowDrawScratch.reserve(activeShadowDrawCalls.size());
        m_shadowBindlessIndicesScratch.clear();
        m_resolvedShadowMaterialsScratch.clear();
        m_resolvedShadowMaterialsScratch.reserve(std::min<size_t>(activeShadowDrawCalls.size(), 256));
        if (!hasShadowListMetadata && !usesMainDrawListMetadata)
            fallbackBufferLeases.reserve(activeShadowDrawCalls.size());
        uintptr_t lastResolvedShadowMaterialKey = 0;
        ResolvedShadowMaterial lastResolvedShadowResources{};
        for (size_t drawCallIndex = 0; drawCallIndex < activeShadowDrawCalls.size(); ++drawCallIndex) {
            const DrawCall &dc = activeShadowDrawCalls[drawCallIndex];
            if (DrawSetForDomain(dc.identity.domain) != RenderDrawSet::Scene)
                continue;
            // Empty renderer slots use DefaultLit in both color and shadow
            // draws, including the first primitive in a fresh project.
            const auto &material = GetDrawMaterial(dc);
            const DrawListMetadata *metadata =
                hasShadowListMetadata ? &m_shadowListMetadata[drawCallIndex]
                                      : (usesMainDrawListMetadata ? &m_drawListMetadata[drawCallIndex] : nullptr);
            const uint64_t requiredIndexEnd = static_cast<uint64_t>(dc.indexStart) + dc.indexCount;
            if (metadata && (metadata->objectId != dc.objectId || metadata->material != material.get() ||
                             requiredIndexEnd > metadata->indexCapacity))
                metadata = nullptr;
            if (!dc.castsShadows || !material)
                continue;
            const int renderQueue = metadata ? metadata->renderQueue : material->GetRenderQueue();
            if (renderQueue < queueMin || renderQueue > queueMax)
                continue;
            const DrawListMetadata *bufferLease =
                metadata && metadata->HasVertexBuffer() && metadata->indexBuffer ? metadata : nullptr;
            if (!bufferLease) {
                const auto bufferIt = m_perObjectBuffers.find(dc.objectId);
                if (bufferIt != m_perObjectBuffers.end() && bufferIt->second.HasVertexBuffer() &&
                    bufferIt->second.indexBuffer && requiredIndexEnd <= bufferIt->second.indexCount) {
                    fallbackBufferLeases.push_back({dc.objectId, material.get(), renderQueue,
                                                    bufferIt->second.vertexBuffer, bufferIt->second.indexBuffer,
                                                    bufferIt->second.indexCount, bufferIt->second.residentVertexHandle,
                                                    bufferIt->second.indexFormat});
                    bufferLease = &fallbackBufferLeases.back();
                }
            }
            if (!bufferLease)
                continue;

            const bool rigidGeometry = (!dc.skinBoneMatrices || dc.skinBoneMatrices->empty()) && !dc.isLineGeometry;
            const uintptr_t shadowMaterialKey = reinterpret_cast<uintptr_t>(material.get()) | (rigidGeometry ? 1u : 0u);
            ResolvedShadowMaterial resources{};
            if (shadowMaterialKey == lastResolvedShadowMaterialKey) {
                resources = lastResolvedShadowResources;
            } else {
                auto resolved = m_resolvedShadowMaterialsScratch.find(shadowMaterialKey);
                if (resolved == m_resolvedShadowMaterialsScratch.end()) {
                    resources.descriptorSet = EnsureMaterialShadowPipeline(material, depthFormat, resources.program,
                                                                           resources.pipeline, rigidGeometry);
                    resolved = m_resolvedShadowMaterialsScratch.emplace(shadowMaterialKey, resources).first;
                } else {
                    resources = resolved->second;
                }
                lastResolvedShadowMaterialKey = shadowMaterialKey;
                lastResolvedShadowResources = resources;
            }
            const VkPipeline pip = resources.pipeline;
            VkDescriptorSet shadowMatDesc = resources.descriptorSet;
            if (pip == VK_NULL_HANDLE || shadowMatDesc == VK_NULL_HANDLE)
                continue;
            if (dc.parameterBlock) {
                const auto *descriptor =
                    m_materialPipelineManager.GetDescriptorManager().GetOrCreateRendererDescriptorSet(
                        *material, *resources.program, dc.parameterBlock);
                if (!descriptor || !descriptor->isValid)
                    continue;
                shadowMatDesc = descriptor->descriptorSet;
                if (descriptor->usesBindlessTextureABI) {
                    m_backend.Device().GetRhiDevice().MarkBindlessTexturesUsed(
                        descriptor->bindlessTextureIndices.data(), descriptor->bindlessTextureIndices.size());
                    m_shadowBindlessIndicesScratch.insert(m_shadowBindlessIndicesScratch.end(),
                                                          descriptor->bindlessTextureIndices.begin(),
                                                          descriptor->bindlessTextureIndices.end());
                }
            }
            if (dc.devicePose.value && !resources.program->UsesDevicePoseABI())
                continue;
            m_shadowDrawScratch.push_back(
                {&dc, bufferLease->GetVertexHandle(), bufferLease->indexBuffer->GetBuffer(), pip, resources.program,
                 shadowMatDesc, dc.worldBounds, bufferLease->indexFormat, bufferLease->GetVertexUpload(),
                 bufferLease->indexBuffer->GetUploadSubmission(), static_cast<uint32_t>(drawCallIndex),
                 dc.parameterBlock.get(),
                 material->GetRenderState().alphaClipEnabled || resources.program->GetVariantKey().program.authoredClip,
                 rigidGeometry});
        }

#if INFERNUX_FRAME_PROFILE
        stageNow = Clock::now();
        m_drawSubMs[10] += std::chrono::duration<double, std::milli>(stageNow - stageStart).count();
        stageStart = stageNow;
        m_drawShadowEligible += static_cast<uint64_t>(m_shadowDrawScratch.size());
#endif

        if (m_shadowDrawScratch.empty() && !additionalDraws) {
#if INFERNUX_FRAME_PROFILE
            m_drawSubMs[9] += std::chrono::duration<double, std::milli>(Clock::now() - totalStart).count();
#endif
            return;
        }

        // Fill depth with opaque casters before evaluating alpha-tested foliage.
        // Within each group keep the same pipeline and mesh batching.
        // Stable scene extraction commonly already produces this order (and one
        // uniform batch compares equivalent throughout), so avoid an unconditional
        // O(N log N) sort for large standard-GameObject scenes.
        const auto shadowDrawLess = [](const ShadowDraw &a, const ShadowDraw &b) {
            if (a.alphaClip != b.alphaClip)
                return !a.alphaClip;
            const bool skinA = a.dc && a.dc->skinBoneMatrices && !a.dc->skinBoneMatrices->empty();
            const bool skinB = b.dc && b.dc->skinBoneMatrices && !b.dc->skinBoneMatrices->empty();
            if (skinA != skinB)
                return !skinA;
            if (a.shadowPipeline != b.shadowPipeline)
                return a.shadowPipeline < b.shadowPipeline;
            if (a.shadowMaterialDescSet != b.shadowMaterialDescSet)
                return a.shadowMaterialDescSet < b.shadowMaterialDescSet;
            const VkBuffer va = a.vertexBuf;
            const VkBuffer vb_b = b.vertexBuf;
            if (va != vb_b)
                return va < vb_b;
            if (a.indexBuf != b.indexBuf)
                return a.indexBuf < b.indexBuf;
            if (a.indexFormat != b.indexFormat)
                return static_cast<uint32_t>(a.indexFormat) < static_cast<uint32_t>(b.indexFormat);
            if (a.dc->indexStart != b.dc->indexStart)
                return a.dc->indexStart < b.dc->indexStart;
            return a.dc->indexCount < b.dc->indexCount;
        };
        if (!std::is_sorted(m_shadowDrawScratch.begin(), m_shadowDrawScratch.end(), shadowDrawLess))
            std::sort(m_shadowDrawScratch.begin(), m_shadowDrawScratch.end(), shadowDrawLess);

        m_shadowCullGroups.Prepare(static_cast<uint32_t>(m_shadowDrawScratch.size()), readShadowCaster);
        m_shadowAllVisible.resize(m_shadowDrawScratch.size());
        for (uint32_t index = 0; index < m_shadowAllVisible.size(); ++index)
            m_shadowAllVisible[index] = index;

        uint32_t staticCount = 0;
        while (staticCount < m_shadowDrawScratch.size()) {
            const DrawCall *dc = m_shadowDrawScratch[staticCount].dc;
            if (!dc || (dc->skinBoneMatrices && !dc->skinBoneMatrices->empty()))
                break;
            ++staticCount;
        }
        m_shadowStaticCount = staticCount;
        m_shadowScratchStatic = !m_shadowDrawScratch.empty() && staticCount == m_shadowDrawScratch.size();
        m_shadowScratchImmutableOrDevicePose =
            m_shadowScratchStatic &&
            std::all_of(m_shadowDrawScratch.begin(), m_shadowDrawScratch.end(), [](const ShadowDraw &draw) {
                return (draw.dc->isStatic || draw.dc->devicePose.value != nullptr) && !draw.parameterBlock;
            });
        m_shadowScratchHasSkins = staticCount < m_shadowDrawScratch.size();
        const auto samePoseBatch = [](const RenderPoseBinding &a, const RenderPoseBinding &b) {
            return a.value == b.value || (PoseAllocations(a) == PoseAllocations(b) &&
                                          (!a.value || !b.value || a.value->firstModel == b.value->firstModel));
        };
        m_shadowScratchUniformBatch = m_shadowDrawScratch.size() > 1;
        if (m_shadowScratchUniformBatch) {
            const ShadowDraw &first = m_shadowDrawScratch.front();
            for (size_t index = 1; index < m_shadowDrawScratch.size(); ++index) {
                const ShadowDraw &draw = m_shadowDrawScratch[index];
                if (draw.shadowPipeline != first.shadowPipeline ||
                    draw.shadowMaterialDescSet != first.shadowMaterialDescSet || draw.vertexBuf != first.vertexBuf ||
                    draw.indexBuf != first.indexBuf || draw.indexFormat != first.indexFormat ||
                    draw.dc->indexStart != first.dc->indexStart || draw.dc->indexCount != first.dc->indexCount ||
                    draw.dc->vertexStart != first.dc->vertexStart ||
                    !samePoseBatch(draw.dc->devicePose, first.dc->devicePose)) {
                    m_shadowScratchUniformBatch = false;
                    break;
                }
            }
        }
        // Batch runs in scratch order. A view drawing the full sequence emits
        // each run as one instanced draw without comparing every caster.
        const auto extendsBatch = [&](const ShadowDraw &previous, const ShadowDraw &draw) {
            return draw.shadowPipeline == previous.shadowPipeline && draw.vertexBuf == previous.vertexBuf &&
                   draw.indexBuf == previous.indexBuf && draw.indexFormat == previous.indexFormat &&
                   draw.shadowMaterialDescSet == previous.shadowMaterialDescSet &&
                   draw.dc->indexStart == previous.dc->indexStart && draw.dc->indexCount == previous.dc->indexCount &&
                   draw.dc->vertexStart == previous.dc->vertexStart &&
                   samePoseBatch(draw.dc->devicePose, previous.dc->devicePose);
        };
        m_shadowRunEnd.resize(m_shadowDrawScratch.size());
        for (size_t index = m_shadowDrawScratch.size(); index-- > 0;)
            m_shadowRunEnd[index] = index + 1 < m_shadowDrawScratch.size() &&
                                            extendsBatch(m_shadowDrawScratch[index], m_shadowDrawScratch[index + 1])
                                        ? m_shadowRunEnd[index + 1]
                                        : static_cast<uint32_t>(index + 1);
        m_shadowScratchDrawListActivation = m_drawListActivation;
        m_shadowScratchBufferIdentity = activeShadowBufferIdentity;
        m_shadowScratchMaterialPublicationGeneration = shadowMaterialPublicationGeneration;
        m_shadowScratchPipelinePublicationGeneration = shadowPipelinePublicationGeneration;
        m_shadowScratchDepthFormat = depthFormat;
        m_shadowScratchQueueMin = queueMin;
        m_shadowScratchQueueMax = queueMax;
        m_shadowScratchValid = !m_shadowDrawScratch.empty() && (hasShadowListMetadata || usesMainDrawListMetadata);
    }

#if INFERNUX_FRAME_PROFILE
    stageNow = Clock::now();
    m_drawSubMs[12] += std::chrono::duration<double, std::milli>(stageNow - stageStart).count();
    stageStart = stageNow;
#endif

    uint64_t issuedDraws = 0;
    std::optional<uint32_t> sharedFullSequenceWriteBase;

    // Shadow submission cache eligibility covers static casters and non-skinned
    // GPU device-pose casters whose host-uploaded auxiliary descriptors remain
    // invariant while live transforms are read directly from device pose buffers.
    const bool staticShadowSubmission = m_shadowScratchStatic;
    auto &staticShadowCache = cameraResources.staticSubmissionCache;
    auto stateMatches = [](const ShadowCameraResources::StaticShadowDrawState &cached, const ShadowDraw &current,
                           bool descriptorPoseOffset, bool &auxiliaryOffsetChanged) {
        const DrawCall &draw = *current.dc;
        const bool hasDevicePose = draw.devicePose.value != nullptr;
        if (cached.objectId != draw.objectId || cached.layerMask != draw.layerMask ||
            cached.receivesShadows != draw.receivesShadows || cached.hasDevicePose != hasDevicePose)
            return false;
        if (cached.vertexBuffer != current.vertexBuf || cached.indexBuffer != current.indexBuf ||
            cached.indexFormat != current.indexFormat || cached.pipeline != current.shadowPipeline ||
            cached.materialDescriptor != current.shadowMaterialDescSet || cached.indexStart != draw.indexStart ||
            cached.indexCount != draw.indexCount || cached.vertexStart != draw.vertexStart)
            return false;
        if (hasDevicePose) {
            if (cached.devicePoseElement != draw.devicePose.element ||
                !(cached.poseAllocations == PoseAllocations(draw.devicePose)))
                return false;
            auxiliaryOffsetChanged |=
                cached.devicePoseFirstBounds != draw.devicePose.value->firstBounds ||
                (!descriptorPoseOffset && cached.devicePoseFirstModel != draw.devicePose.value->firstModel);
        } else {
            if (std::memcmp(&cached.worldMatrix, &draw.worldMatrix, sizeof(glm::mat4)) != 0 ||
                cached.worldBounds.min.x != draw.worldBounds.min.x ||
                cached.worldBounds.min.y != draw.worldBounds.min.y ||
                cached.worldBounds.min.z != draw.worldBounds.min.z ||
                cached.worldBounds.max.x != draw.worldBounds.max.x ||
                cached.worldBounds.max.y != draw.worldBounds.max.y ||
                cached.worldBounds.max.z != draw.worldBounds.max.z)
                return false;
        }
        return true;
    };
    auto captureState = [](const ShadowDraw &current) {
        const DrawCall &draw = *current.dc;
        ShadowCameraResources::StaticShadowDrawState state;
        state.objectId = draw.objectId;
        state.layerMask = draw.layerMask;
        state.receivesShadows = draw.receivesShadows;
        state.hasDevicePose = draw.devicePose.value != nullptr;
        state.devicePoseElement = draw.devicePose.element;
        state.devicePoseFirstModel = state.hasDevicePose ? draw.devicePose.value->firstModel : 0u;
        state.devicePoseFirstBounds = state.hasDevicePose ? draw.devicePose.value->firstBounds : 0u;
        state.poseAllocations = PoseAllocations(draw.devicePose);
        if (!state.hasDevicePose) {
            state.worldMatrix = draw.worldMatrix;
            state.worldBounds = draw.worldBounds;
        }
        state.vertexBuffer = current.vertexBuf;
        state.indexBuffer = current.indexBuf;
        state.indexFormat = current.indexFormat;
        state.pipeline = current.shadowPipeline;
        state.materialDescriptor = current.shadowMaterialDescSet;
        state.indexStart = draw.indexStart;
        state.indexCount = draw.indexCount;
        state.vertexStart = draw.vertexStart;
        return state;
    };

    const VkDeviceSize storageOffsetAlign = std::max<VkDeviceSize>(
        1, m_backend.Device().GetRhiDevice().GetCapabilities().limits.minStorageBufferOffsetAlignment);
    bool canOffsetAllDevicePoses = staticShadowSubmission;
    if (canOffsetAllDevicePoses) {
        const RenderPoseValue *lastCheckedVal = nullptr;
        for (size_t index = 0; index < m_shadowDrawScratch.size();
             index = index < m_shadowRunEnd.size() ? static_cast<size_t>(m_shadowRunEnd[index]) : index + 1) {
            const auto *val = m_shadowDrawScratch[index].dc->devicePose.value.get();
            if (!val || val == lastCheckedVal)
                continue;
            lastCheckedVal = val;
            if ((static_cast<VkDeviceSize>(val->firstModel) * 64ull) % storageOffsetAlign != 0) {
                canOffsetAllDevicePoses = false;
                break;
            }
        }
    }

    bool staticShadowStateUnchanged =
        reusedShadowScratch && staticShadowSubmission && staticShadowCache.valid &&
        staticShadowCache.usesDescriptorPoseOffset == canOffsetAllDevicePoses &&
        (m_shadowScratchImmutableOrDevicePose || staticShadowCache.drawListActivation == m_drawListActivation);
    bool staticShadowPoseOffsetChanged = false;
    if (!reusedShadowScratch)
        staticShadowStateUnchanged = staticShadowSubmission && m_shadowScratchImmutableOrDevicePose &&
                                     staticShadowCache.valid &&
                                     staticShadowCache.usesDescriptorPoseOffset == canOffsetAllDevicePoses &&
                                     staticShadowCache.draws.size() == m_shadowDrawScratch.size();
    if (staticShadowStateUnchanged && m_shadowScratchImmutableOrDevicePose) {
        if (reusedShadowScratch) {
            for (size_t index = 0; index < m_shadowDrawScratch.size(); ++index) {
                const DrawCall &draw = *m_shadowDrawScratch[index].dc;
                const uint32_t currentFirstModel = draw.devicePose.value ? draw.devicePose.value->firstModel : 0u;
                const uint32_t currentFirstBounds = draw.devicePose.value ? draw.devicePose.value->firstBounds : 0u;
                auto &cached = staticShadowCache.draws[index];
                staticShadowPoseOffsetChanged |=
                    cached.devicePoseFirstBounds != currentFirstBounds ||
                    (!canOffsetAllDevicePoses && cached.devicePoseFirstModel != currentFirstModel);
                cached.devicePoseFirstModel = currentFirstModel;
                cached.devicePoseFirstBounds = currentFirstBounds;
            }
        } else {
            for (size_t index = 0; index < m_shadowDrawScratch.size(); ++index) {
                if (!stateMatches(staticShadowCache.draws[index], m_shadowDrawScratch[index], canOffsetAllDevicePoses,
                                  staticShadowPoseOffsetChanged)) {
                    staticShadowStateUnchanged = false;
                    staticShadowPoseOffsetChanged = false;
                    break;
                }
            }
            if (staticShadowStateUnchanged && staticShadowPoseOffsetChanged) {
                for (size_t index = 0; index < m_shadowDrawScratch.size(); ++index) {
                    const DrawCall &draw = *m_shadowDrawScratch[index].dc;
                    staticShadowCache.draws[index].devicePoseFirstModel =
                        draw.devicePose.value ? draw.devicePose.value->firstModel : 0u;
                    staticShadowCache.draws[index].devicePoseFirstBounds =
                        draw.devicePose.value ? draw.devicePose.value->firstBounds : 0u;
                }
            }
        }
        if (staticShadowStateUnchanged && staticShadowPoseOffsetChanged) {
            for (auto &view : staticShadowCache.views) {
                if (!view.valid)
                    continue;
                view.generation = staticShadowCache.nextGeneration++;
                if (staticShadowCache.nextGeneration == 0)
                    staticShadowCache.nextGeneration = 1;
            }
        }
    }
    if (staticShadowSubmission && !staticShadowStateUnchanged) {
        staticShadowCache.draws.clear();
        if (m_shadowScratchImmutableOrDevicePose) {
            staticShadowCache.draws.reserve(m_shadowDrawScratch.size());
            for (const ShadowDraw &draw : m_shadowDrawScratch)
                staticShadowCache.draws.push_back(captureState(draw));
        }
        for (auto &view : staticShadowCache.views) {
            view.valid = false;
            view.fullSequence = false;
            view.visibleIndices.clear();
        }
        staticShadowCache.drawListActivation = m_drawListActivation;
        staticShadowCache.usesDescriptorPoseOffset = canOffsetAllDevicePoses;
        staticShadowCache.valid = true;
    } else if (staticShadowSubmission) {
        staticShadowCache.drawListActivation = m_drawListActivation;
    } else {
        staticShadowCache.valid = false;
    }

    std::array<Frustum, lighting::MaxShadowViews> shadowFrustums{};
    for (uint32_t viewIndex = 0; viewIndex < viewCount; ++viewIndex)
        shadowFrustums[viewIndex].ExtractFromMatrix(shadowFrame.views[viewIndex].viewProjection);

    if (frameIndex >= cameraResources.streamFrames.size())
        return;
    auto &shadowStream = cameraResources.streamFrames[frameIndex];
    if (shadowStream.frameSerial != m_ensureFrameCounter) {
        shadowStream.frameSerial = m_ensureFrameCounter;
        shadowStream.instanceWriteOffset = 0;
        shadowStream.skinPaletteWriteOffset = 0;
        shadowStream.skinPaletteCache.clear();
    }

    size_t maxShadowBoneMatrices = shadowStream.skinPaletteWriteOffset;
    if (m_shadowScratchHasSkins) {
        for (const auto &sd : m_shadowDrawScratch) {
            if (sd.dc->skinBoneMatrices)
                maxShadowBoneMatrices += sd.dc->skinBoneMatrices->size() * viewCount;
        }
    }
    const size_t maxShadowInstances =
        static_cast<size_t>(shadowStream.instanceWriteOffset) + m_shadowDrawScratch.size() * viewCount;
    if (!EnsureShadowCameraStreamCapacity(cameraResources, frameIndex, maxShadowInstances, maxShadowBoneMatrices))
        return;

    const VkDescriptorSet shadowStreamDescSet = shadowStream.descriptorSet;
    if (shadowStreamDescSet == VK_NULL_HANDLE)
        return;

    for (uint32_t viewIndex = 0; viewIndex < viewCount; ++viewIndex) {
        const uint32_t descIdx = frameIndex * lighting::MaxShadowViews + viewIndex;
        if (descIdx >= cameraResources.descriptorSets.size())
            break;

        const lighting::ShadowView &shadowView = shadowFrame.views[viewIndex];
        if (!shadowView.atlas.IsValid())
            continue;
        const uint32_t tileX = shadowView.atlas.x + shadowView.atlas.guard;
        const uint32_t tileY = shadowView.atlas.y + shadowView.atlas.guard;
        const uint32_t tileW = std::min(shadowView.atlas.InnerSize(), width - std::min(tileX, width));
        const uint32_t tileH = std::min(shadowView.atlas.InnerSize(), height - std::min(tileY, height));
        if (tileW == 0 || tileH == 0)
            continue;

        VkViewport viewport{};
        viewport.x = static_cast<float>(tileX);
        viewport.y = static_cast<float>(tileY);
        viewport.width = static_cast<float>(tileW);
        viewport.height = static_cast<float>(tileH);
        viewport.minDepth = 0.0f;
        viewport.maxDepth = 1.0f;
        vkCmdSetViewport(cmdBuf, 0, 1, &viewport);

        VkRect2D scissor{};
        scissor.offset = {static_cast<int32_t>(tileX), static_cast<int32_t>(tileY)};
        scissor.extent = {tileW, tileH};
        vkCmdSetScissor(cmdBuf, 0, 1, &scissor);

        // The complete shadow descriptor state is bound per batch below. Set 0
        // belongs to this camera and this shadow view.
        VkDescriptorSet cascadeDescSet = cameraResources.descriptorSets[descIdx];
        if (cascadeDescSet == VK_NULL_HANDLE)
            continue;

        const Frustum &shadowFrustum = shadowFrustums[viewIndex];
        VkBuffer currentVertexBuffer = VK_NULL_HANDLE;
        VkBuffer currentIndexBuffer = VK_NULL_HANDLE;
        MeshIndexFormat currentIndexFormat = MeshIndexFormat::UInt32;
        // Per-cascade frustum cull into a compact index list, then upload
        // model matrices for visible objects and batch by (pipeline, VB, IB, submesh).
        // Directional cascades must not cull against the light-space near
        // plane: casters between the light and the cascade volume are pancaked
        // onto the near plane by the shadow vertex shader, so rejecting them
        // here would punch holes into shadows cast by tall or distant objects.
        const bool ignoreNearPlane = shadowView.type == lighting::ShadowViewType::DirectionalCascade;
        const std::vector<uint32_t> *visibleIndices = nullptr;
        auto &cachedView = staticShadowCache.views[viewIndex];
        const bool cachedVisibility =
            staticShadowSubmission && cachedView.valid && cachedView.cullingMask == shadowView.cullingMask &&
            cachedView.type == shadowView.type &&
            (cachedView.fullSequence ||
             (std::memcmp(&cachedView.viewProjection, &shadowView.viewProjection, sizeof(glm::mat4)) == 0 &&
              cachedView.cullingPlaneCount == shadowView.cullingPlaneCount &&
              (shadowView.cullingPlaneCount == 0 ||
               std::memcmp(cachedView.cullingPlanes.data(), shadowView.cullingPlanes.data(),
                           shadowView.cullingPlaneCount * sizeof(glm::vec4)) == 0)));
        if (cachedVisibility) {
            visibleIndices = cachedView.fullSequence ? &m_shadowAllVisible : &cachedView.visibleIndices;
        } else {
            m_shadowViewVisible.clear();
            m_shadowViewVisible.reserve(m_shadowDrawScratch.size());
            const glm::vec4 fallbackSphere(shadowView.lightVector, shadowView.farPlane * shadowView.farPlane);
            const bool hasTightSphere = shadowView.cullingSphere.w > 0.0f;
            const bool useLocalRangeSphere =
                hasTightSphere || (shadowView.lightVectorIsPosition && shadowView.farPlane > 0.0f &&
                                   (shadowView.type == lighting::ShadowViewType::PointFace ||
                                    shadowView.type == lighting::ShadowViewType::Spot));
            const glm::vec4 *activeSphere =
                hasTightSphere ? &shadowView.cullingSphere : (useLocalRangeSphere ? &fallbackSphere : nullptr);
            const glm::vec4 *activePlanes =
                shadowView.cullingPlaneCount > 0 ? shadowView.cullingPlanes.data() : nullptr;
            m_shadowCullGroups.ForEachVisible(
                shadowFrustum, shadowView.cullingMask, ignoreNearPlane, readShadowCaster,
                [&](uint32_t index) { m_shadowViewVisible.push_back(index); }, activeSphere, activePlanes,
                shadowView.cullingPlaneCount);
            const bool everyCasterLayerAccepted = m_shadowCullGroups.AcceptsEveryCasterLayer(shadowView.cullingMask);
            // Compacting and uploading a list that already contains nearly all
            // static casters costs more CPU than letting fixed-function clipping
            // reject the small outside tail. Canonicalizing dense views to the
            // full sequence also makes their per-frame-in-flight uploads stable.
            // A large static submission that resolves to one cheap instanced
            // batch is usually faster when its immutable matrix stream is
            // reused verbatim. Re-compacting even one cascade copies several
            // megabytes every frame and prevents every frame-in-flight stream
            // from becoming resident. Keep the conservative dense-view rule
            // for arbitrary geometry, and extend it only to simple uniform
            // batches whose full index workload remains bounded.
            constexpr uint64_t kSimpleStaticShadowIndexBudget = 4ull * 1024ull * 1024ull;
            const uint64_t fullSequenceIndexWork =
                m_shadowScratchUniformBatch && !m_shadowDrawScratch.empty()
                    ? static_cast<uint64_t>(m_shadowAllVisible.size()) *
                          static_cast<uint64_t>(m_shadowDrawScratch.front().dc->indexCount)
                    : std::numeric_limits<uint64_t>::max();
            const bool cheapUniformFullSequence = m_shadowScratchUniformBatch && m_shadowAllVisible.size() >= 4096 &&
                                                  fullSequenceIndexWork <= kSimpleStaticShadowIndexBudget &&
                                                  m_shadowViewVisible.size() * 4 >= m_shadowAllVisible.size();
            const bool denseFieldFullSequence =
                m_shadowAllVisible.size() >= 4096 && m_shadowViewVisible.size() * 5 >= m_shadowAllVisible.size() * 4;
            const bool useFullOrderedSequence = everyCasterLayerAccepted && !m_shadowAllVisible.empty() &&
                                                (m_shadowViewVisible.size() == m_shadowAllVisible.size() ||
                                                 denseFieldFullSequence || cheapUniformFullSequence);
            visibleIndices = useFullOrderedSequence ? &m_shadowAllVisible : &m_shadowViewVisible;
            if (staticShadowSubmission) {
                // Adaptive CSM may move the light-space matrix by tiny amounts
                // while selecting the exact same static casters. Preserve the
                // visibility generation in that case so every frame-in-flight
                // stream can reuse its already uploaded matrix range.
                const bool sameVisibility =
                    cachedView.valid && cachedView.cullingMask == shadowView.cullingMask &&
                    cachedView.type == shadowView.type && cachedView.fullSequence == useFullOrderedSequence &&
                    (useFullOrderedSequence || cachedView.visibleIndices == m_shadowViewVisible);
                cachedView.viewProjection = shadowView.viewProjection;
                cachedView.cullingPlanes = shadowView.cullingPlanes;
                cachedView.cullingPlaneCount = shadowView.cullingPlaneCount;
                cachedView.cullingMask = shadowView.cullingMask;
                cachedView.type = shadowView.type;
                if (!sameVisibility) {
                    cachedView.fullSequence = useFullOrderedSequence;
                    if (useFullOrderedSequence)
                        cachedView.visibleIndices.clear();
                    else
                        cachedView.visibleIndices = m_shadowViewVisible;
                    cachedView.generation = staticShadowCache.nextGeneration++;
                    if (staticShadowCache.nextGeneration == 0)
                        staticShadowCache.nextGeneration = 1;
                }
                cachedView.valid = true;
                visibleIndices = cachedView.fullSequence ? &m_shadowAllVisible : &cachedView.visibleIndices;
            }
        }

#if INFERNUX_FRAME_PROFILE
        stageNow = Clock::now();
        m_drawSubMs[13] += std::chrono::duration<double, std::milli>(stageNow - stageStart).count();
        stageStart = stageNow;
#endif

        const uint32_t visibleCount = static_cast<uint32_t>(visibleIndices->size());
        if (visibleCount == 0) {
            if (additionalDraws) {
                additionalDraws(viewIndex, shadowView,
                                {m_perViewBindingLayout, cameraResources.bindGroups[descIdx], viewGlobals});
                lastBoundPipeline = VK_NULL_HANDLE;
            }
            continue;
        }

        // Each camera appends into its own frame-local shadow instance stream.
        const bool isFullOrderedSequence = visibleCount == m_shadowDrawScratch.size();
        uint32_t writeBase = shadowStream.instanceWriteOffset;
        if (!shadowStream.instanceMapped || !shadowStream.skinInstanceMapped || !shadowStream.skinPaletteMapped)
            continue;
        const VkBuffer instanceBuffer =
            shadowStream.instanceBuffer ? shadowStream.instanceBuffer->GetBuffer() : VK_NULL_HANDLE;
        const VkBuffer skinInstanceBuffer =
            shadowStream.skinInstanceBuffer ? shadowStream.skinInstanceBuffer->GetBuffer() : VK_NULL_HANDLE;
        auto &staticUpload = shadowStream.staticViewUploads[viewIndex];
        const bool reuseStaticUpload =
            staticShadowSubmission && cachedView.valid && staticUpload.valid &&
            staticUpload.usesDescriptorPoseOffset == canOffsetAllDevicePoses &&
            staticUpload.visibilityGeneration == cachedView.generation && staticUpload.firstInstance == writeBase &&
            staticUpload.instanceCount == visibleCount && staticUpload.instanceBuffer == instanceBuffer &&
            staticUpload.skinInstanceBuffer == skinInstanceBuffer;
        const bool reuseSharedFullSequence =
            !reuseStaticUpload && isFullOrderedSequence && sharedFullSequenceWriteBase.has_value();
        if (reuseSharedFullSequence) {
            writeBase = *sharedFullSequenceWriteBase;
        } else if (!reuseStaticUpload) {
            auto *matrices = static_cast<glm::mat4 *>(shadowStream.instanceMapped);
            auto *auxiliary = static_cast<GPUInstanceAuxData *>(shadowStream.auxiliaryMapped);
            for (uint32_t vi = 0; vi < visibleCount; ++vi) {
                const auto &draw = *m_shadowDrawScratch[(*visibleIndices)[vi]].dc;
                GPUInstanceAuxData instance{};
                if (!draw.devicePose.value) {
                    matrices[writeBase + vi] = draw.worldMatrix;
                    instance.previousModel = draw.worldMatrix;
                }
                instance.objectId = PackGPUObjectId(draw.objectId);
                instance.flags = draw.receivesShadows ? 0u : kGPUInstanceAuxFlagNoReceiveShadows;
                instance.layerMask = draw.layerMask;
                ApplyDevicePose(instance, draw.devicePose);
                if (canOffsetAllDevicePoses && draw.devicePose.value) {
                    // Only the model descriptors are rebased. Bounds keep the
                    // absolute row and device-pose flag from the shared encoder.
                    instance.poseIndices.x = draw.devicePose.element;
                    instance.poseIndices.y = draw.devicePose.element;
                }
                // A mapped upload buffer is write-combined. Set flags in local storage before writing it.
                auxiliary[writeBase + vi] = instance;
            }

            auto *skinInstances = static_cast<GPUSkinInstanceData *>(shadowStream.skinInstanceMapped);
            if (!m_shadowScratchHasSkins) {
                std::memset(&skinInstances[writeBase], 0, visibleCount * sizeof(GPUSkinInstanceData));
            } else {
                auto *skinBones = static_cast<glm::mat4 *>(shadowStream.skinPaletteMapped);
                auto resolveSkinData = [&](const std::vector<glm::mat4> *palette) {
                    GPUSkinInstanceData skinData{};
                    if (!palette || palette->empty())
                        return skinData;
                    const void *key = static_cast<const void *>(palette);
                    auto cached = shadowStream.skinPaletteCache.find(key);
                    if (cached != shadowStream.skinPaletteCache.end())
                        return cached->second;

                    skinData.boneOffset = shadowStream.skinPaletteWriteOffset;
                    skinData.boneCount = static_cast<uint32_t>(palette->size());
                    skinData.flags = kGPUSkinFlagEnabled;
                    std::memcpy(&skinBones[shadowStream.skinPaletteWriteOffset], palette->data(),
                                palette->size() * sizeof(glm::mat4));
                    shadowStream.skinPaletteWriteOffset += static_cast<uint32_t>(palette->size());
                    shadowStream.skinPaletteCache[key] = skinData;
                    return skinData;
                };

                std::memset(&skinInstances[writeBase], 0, visibleCount * sizeof(GPUSkinInstanceData));
                const uint32_t firstSkinVisible = static_cast<uint32_t>(
                    std::lower_bound(visibleIndices->begin(), visibleIndices->end(), m_shadowStaticCount) -
                    visibleIndices->begin());
                for (uint32_t vi = firstSkinVisible; vi < visibleCount; ++vi) {
                    const DrawCall *dc = m_shadowDrawScratch[(*visibleIndices)[vi]].dc;
                    if (dc && dc->skinBoneMatrices)
                        skinInstances[writeBase + vi] = resolveSkinData(dc->skinBoneMatrices.get());
                }
            }
            if (staticShadowSubmission) {
                staticUpload.visibilityGeneration = cachedView.generation;
                staticUpload.firstInstance = writeBase;
                staticUpload.instanceCount = visibleCount;
                staticUpload.instanceBuffer = instanceBuffer;
                staticUpload.skinInstanceBuffer = skinInstanceBuffer;
                staticUpload.usesDescriptorPoseOffset = canOffsetAllDevicePoses;
                staticUpload.valid = true;
            } else {
                staticUpload.valid = false;
            }
        }
        if (!reuseSharedFullSequence) {
            if (isFullOrderedSequence)
                sharedFullSequenceWriteBase = writeBase;
            shadowStream.instanceWriteOffset += visibleCount;
        }

#if INFERNUX_FRAME_PROFILE
        stageNow = Clock::now();
        m_drawSubMs[14] += std::chrono::duration<double, std::milli>(stageNow - stageStart).count();
        stageStart = stageNow;
#endif

        // Batch accumulation: consecutive visible entries sharing (pipeline, VB, IB, submesh)
        // are emitted as a single instanced draw call.
        size_t batchStart = 0;
        uint32_t batchCount = 0;
        VkPipeline batchPipeline = VK_NULL_HANDLE;
        VkDescriptorSet batchShadowMaterialDescSet = VK_NULL_HANDLE;
        uint32_t batchIdxStart = 0;
        uint32_t batchIdxCount = 0;
        int32_t batchVtxStart = 0;
        const RenderPoseBinding *batchPose = nullptr;
        RenderPoseAllocations batchPoseAllocations{};
        auto &rhiDevice = m_backend.Device().GetRhiDevice();
        const auto bindlessSet = rhiDevice.Resolve(rhiDevice.GetBindlessTextureTableBinding().group);
        decltype(m_shadowDrawScratch.front().program->GetPipelineLayout()) lastBoundLayout{};
        uint32_t lastBoundSetCount = 0;
        std::array<std::remove_cv_t<decltype(bindlessSet)>, 4> lastBoundSets{};

        auto *uploadReads = vk::SubmissionReadScope::Current(cmdBuf);
        auto emitShadowBatch = [&]() {
            if (batchCount == 0)
                return;
            const auto &first = m_shadowDrawScratch[(*visibleIndices)[batchStart]];
            const auto layout = first.program->GetPipelineLayout();
            const auto poseModelByteOffset = (canOffsetAllDevicePoses && first.dc->devicePose.value)
                                                 ? static_cast<uint64_t>(first.dc->devicePose.value->firstModel) * 64ull
                                                 : 0ull;
            const auto poseGlobals =
                ResolvePoseGlobalsBinding(shadowStreamDescSet, first.dc->devicePose, {}, nullptr, poseModelByteOffset);
            const std::array descriptorSets = {batchShadowMaterialDescSet, cascadeDescSet, poseGlobals, bindlessSet};
            const uint32_t setCount = first.program->UsesBindlessTextureABI() ? 4u : 3u;
            if (layout != lastBoundLayout || setCount != lastBoundSetCount || descriptorSets != lastBoundSets) {
                // The cascade and device table are constant for this view.
                // A compatible material or pose switch only needs its changed set.
                uint32_t firstSet = 0;
                uint32_t count = setCount;
                if (layout == lastBoundLayout && setCount == lastBoundSetCount) {
                    if (descriptorSets[2] == lastBoundSets[2]) {
                        count = 1;
                    } else if (descriptorSets[0] == lastBoundSets[0]) {
                        firstSet = 2;
                        count = 1;
                    }
                }
                vkdebug::CmdBindDescriptorSetsTracked("VkCoreDraw.DrawShadowCasters", cmdBuf,
                                                      VK_PIPELINE_BIND_POINT_GRAPHICS, layout, firstSet, count,
                                                      descriptorSets.data() + firstSet, 0, nullptr);
                lastBoundLayout = layout;
                lastBoundSetCount = setCount;
                lastBoundSets = descriptorSets;
            }
            if (!first.program->GetVertexReflection().GetPushConstants().empty()) {
                struct PushData
                {
                    glm::mat4 model;
                    glm::mat4 normalMat;
                } pushData;
                pushData.model = first.dc->worldMatrix;
                pushData.normalMat = glm::mat4(1.0f);
                vkCmdPushConstants(cmdBuf, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(PushData), &pushData);
            }
            vkCmdDrawIndexed(cmdBuf, batchIdxCount, batchCount, batchIdxStart, batchVtxStart,
                             writeBase + static_cast<uint32_t>(batchStart));
            vk::RenderStatisticsScope::MeshDraw(cmdBuf, batchIdxCount, batchCount, true);
            issuedDraws += batchCount;
#if INFERNUX_FRAME_PROFILE
            ++m_drawShadowActualDraws;
#endif
            batchCount = 0;
        };

        for (uint32_t vi = 0; vi < visibleCount; ++vi) {
            const auto &sd = m_shadowDrawScratch[(*visibleIndices)[vi]];

            const VkBuffer vb = sd.vertexBuf;

            bool canExtend = batchCount > 0 && sd.shadowPipeline == batchPipeline && vb == currentVertexBuffer &&
                             sd.indexBuf == currentIndexBuffer && sd.indexFormat == currentIndexFormat &&
                             sd.shadowMaterialDescSet == batchShadowMaterialDescSet &&
                             sd.dc->indexStart == batchIdxStart && sd.dc->indexCount == batchIdxCount &&
                             sd.dc->vertexStart == batchVtxStart &&
                             (sd.dc->devicePose.value == batchPose->value ||
                              (PoseAllocations(sd.dc->devicePose) == batchPoseAllocations &&
                               (!canOffsetAllDevicePoses || !sd.dc->devicePose.value || !batchPose->value ||
                                sd.dc->devicePose.value->firstModel == batchPose->value->firstModel)));

            if (canExtend) {
                ++batchCount;
                continue;
            }

            emitShadowBatch();
            batchPose = &sd.dc->devicePose;
            batchPoseAllocations = PoseAllocations(*batchPose);

            // Bind per-material shadow pipeline if changed
            if (sd.shadowPipeline != lastBoundPipeline) {
                vk::RenderStatisticsScope::BindGraphicsPipeline(cmdBuf, sd.shadowPipeline);
                lastBoundPipeline = sd.shadowPipeline;
            }

            if (vb != currentVertexBuffer) {
                if (uploadReads)
                    uploadReads->Add(sd.vertexUpload, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT);
                VkDeviceSize offsets[] = {0};
                vkCmdBindVertexBuffers(cmdBuf, 0, 1, &vb, offsets);
                currentVertexBuffer = vb;
            }
            if (sd.indexBuf != currentIndexBuffer || sd.indexFormat != currentIndexFormat) {
                if (uploadReads)
                    uploadReads->Add(sd.indexUpload, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT);
                vkCmdBindIndexBuffer(cmdBuf, sd.indexBuf, 0, ToVkMeshIndexType(sd.indexFormat));
                currentIndexBuffer = sd.indexBuf;
                currentIndexFormat = sd.indexFormat;
            }

            batchStart = vi;
            batchCount = 1;
            batchPipeline = sd.shadowPipeline;
            batchShadowMaterialDescSet = sd.shadowMaterialDescSet;
            batchIdxStart = sd.dc->indexStart;
            batchIdxCount = sd.dc->indexCount;
            batchVtxStart = sd.dc->vertexStart;
            if (m_shadowScratchUniformBatch) {
                batchCount = visibleCount;
                break;
            }
            if (isFullOrderedSequence) {
                // Full-sequence views index scratch directly: vi is the scratch index.
                batchCount = m_shadowRunEnd[vi] - vi;
                vi = m_shadowRunEnd[vi] - 1;
            }
        }

        emitShadowBatch();

        if (additionalDraws) {
            additionalDraws(viewIndex, shadowView,
                            {m_perViewBindingLayout, cameraResources.bindGroups[descIdx], viewGlobals});
            // The callback owns its RHI pipeline state. Geometry must bind its
            // pipeline again before recording the next cascade.
            lastBoundPipeline = VK_NULL_HANDLE;
        }

#if INFERNUX_FRAME_PROFILE
        stageNow = Clock::now();
        m_drawSubMs[15] += std::chrono::duration<double, std::milli>(stageNow - stageStart).count();
        stageStart = stageNow;
#endif
    }

#if INFERNUX_FRAME_PROFILE
    stageNow = Clock::now();
    m_drawSubMs[11] += std::chrono::duration<double, std::milli>(stageNow - totalStart).count();
    m_drawSubMs[9] += std::chrono::duration<double, std::milli>(stageNow - totalStart).count();
    m_drawShadowIssued += issuedDraws;
#endif
}

// ============================================================================
// Shadow Pipeline Management
// ============================================================================

InxVkCoreModular::ShadowCameraResourceId InxVkCoreModular::CreateShadowCameraResources()
{
    const ShadowCameraResourceId resourceId = m_nextShadowCameraResourceId++;
    m_shadowCameraResources.try_emplace(resourceId);
    return resourceId;
}

void InxVkCoreModular::DestroyShadowCameraResources(ShadowCameraResources &resources) noexcept
{
    const VkDevice device = GetDevice();
    const VmaAllocator allocator = m_backend.Device().GetVmaAllocator();
    auto uniformBuffers = std::make_shared<std::vector<VkBuffer>>(std::move(resources.uniformBuffers));
    auto allocations = std::make_shared<std::vector<VmaAllocation>>(std::move(resources.allocations));
    auto streamFrames =
        std::make_shared<std::vector<ShadowCameraResources::StreamFrame>>(std::move(resources.streamFrames));
    resources.mappedPointers.clear();
    resources.descriptorSets.clear();
    if (device != VK_NULL_HANDLE) {
        auto &rhiDevice = m_backend.Device().GetRhiDevice();
        for (const auto group : resources.bindGroups)
            rhiDevice.Release(group);
        auto &descriptorManager = rhiDevice.GetDescriptorManager();
        for (const auto &lease : resources.descriptorLeases)
            descriptorManager.Retire(lease);
        for (const auto &lease : resources.streamDescriptorLeases)
            descriptorManager.Retire(lease);
    }
    resources.bindGroups.clear();
    resources.descriptorLeases.clear();
    resources.streamDescriptorLeases.clear();
    resources.staticSubmissionCache = {};
    if (allocator != VK_NULL_HANDLE) {
        m_deletionQueue.Retire([allocator, uniformBuffers, allocations, streamFrames]() mutable {
            for (size_t index = 0; index < uniformBuffers->size(); ++index) {
                if ((*uniformBuffers)[index] != VK_NULL_HANDLE)
                    vmaDestroyBuffer(allocator, (*uniformBuffers)[index], (*allocations)[index]);
            }
            streamFrames->clear();
        });
    }
}

void InxVkCoreModular::DestroyShadowCameraResources(ShadowCameraResourceId resourceId) noexcept
{
    auto found = m_shadowCameraResources.find(resourceId);
    if (found == m_shadowCameraResources.end())
        return;
    DestroyShadowCameraResources(found->second);
    m_shadowCameraResources.erase(found);
}

bool InxVkCoreModular::EnsureShadowCameraResources(ShadowCameraResourceId resourceId)
{
    if (resourceId == 0 || m_perViewDescSetLayout == VK_NULL_HANDLE || m_globalsDescSetLayout == VK_NULL_HANDLE)
        return false;
    auto found = m_shadowCameraResources.find(resourceId);
    if (found == m_shadowCameraResources.end())
        return false;
    ShadowCameraResources &resources = found->second;
    if (!resources.descriptorSets.empty() && resources.streamFrames.size() == m_maxFramesInFlight)
        return true;

    const uint32_t totalSets = m_maxFramesInFlight * lighting::MaxShadowViews;
    auto &rhiDevice = m_backend.Device().GetRhiDevice();
    auto &descriptorManager = rhiDevice.GetDescriptorManager();
    resources.bindGroups.reserve(totalSets);
    resources.descriptorSets.resize(totalSets, VK_NULL_HANDLE);
    resources.descriptorLeases.reserve(totalSets);
    for (uint32_t index = 0; index < totalSets; ++index) {
        auto lease = descriptorManager.Allocate(m_perViewDescSetLayout, vk::DescriptorArena::ViewPersistent);
        if (!lease.IsValid()) {
            INXLOG_ERROR("Failed to allocate camera-local shadow descriptor set ", index);
            DestroyShadowCameraResources(resources);
            return false;
        }
        resources.descriptorSets[index] = lease.set;
        resources.bindGroups.push_back(rhiDevice.RegisterBindGroup(lease.set));
        resources.descriptorLeases.push_back(lease);
    }

    const VkDeviceSize uboSize = m_shadowUniformParametersOffset + sizeof(ShadowPassParameters);
    resources.uniformBuffers.resize(totalSets, VK_NULL_HANDLE);
    resources.allocations.resize(totalSets, VK_NULL_HANDLE);
    resources.mappedPointers.resize(totalSets, nullptr);
    const VmaAllocator allocator = m_backend.Device().GetVmaAllocator();
    for (uint32_t index = 0; index < totalSets; ++index) {
        VkBufferCreateInfo bufferInfo{};
        bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufferInfo.size = uboSize;
        bufferInfo.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo memoryInfo{};
        memoryInfo.usage = VMA_MEMORY_USAGE_AUTO;
        memoryInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        memoryInfo.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        VmaAllocationInfo allocation{};
        if (vmaCreateBuffer(allocator, &bufferInfo, &memoryInfo, &resources.uniformBuffers[index],
                            &resources.allocations[index], &allocation) != VK_SUCCESS) {
            INXLOG_ERROR("Failed to create camera-local shadow UBO");
            DestroyShadowCameraResources(resources);
            return false;
        }
        resources.mappedPointers[index] = allocation.pMappedData;
        const std::array<VkDescriptorBufferInfo, 2> infos{
            {{resources.uniformBuffers[index], 0, sizeof(UniformBufferObject)},
             {resources.uniformBuffers[index], m_shadowUniformParametersOffset, sizeof(ShadowPassParameters)}}};
        std::array<VkWriteDescriptorSet, 2> writes{};
        for (uint32_t slot = 0; slot < writes.size(); ++slot) {
            writes[slot].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[slot].dstSet = resources.descriptorSets[index];
            writes[slot].dstBinding = slot == 0 ? 5u : 7u;
            writes[slot].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            writes[slot].descriptorCount = 1;
            writes[slot].pBufferInfo = &infos[slot];
        }
        vkUpdateDescriptorSets(GetDevice(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }

    std::vector<VkDescriptorSet> streamDescriptorSets(m_maxFramesInFlight, VK_NULL_HANDLE);
    resources.streamDescriptorLeases.reserve(m_maxFramesInFlight);
    for (uint32_t index = 0; index < m_maxFramesInFlight; ++index) {
        auto lease = descriptorManager.Allocate(m_globalsDescSetLayout, vk::DescriptorArena::ViewPersistent);
        if (!lease.IsValid()) {
            INXLOG_ERROR("Failed to allocate camera-local shadow stream descriptor set ", index);
            DestroyShadowCameraResources(resources);
            return false;
        }
        streamDescriptorSets[index] = lease.set;
        resources.streamDescriptorLeases.push_back(lease);
    }

    resources.streamFrames.resize(m_maxFramesInFlight);
    for (uint32_t frameIndex = 0; frameIndex < m_maxFramesInFlight; ++frameIndex) {
        resources.streamFrames[frameIndex].descriptorSet = streamDescriptorSets[frameIndex];
        if (!EnsureShadowCameraStreamCapacity(resources, frameIndex, INSTANCE_BUFFER_INITIAL_CAPACITY,
                                              SKIN_PALETTE_BUFFER_INITIAL_CAPACITY)) {
            INXLOG_ERROR("Failed to create camera-local shadow instance streams for frame ", frameIndex);
            DestroyShadowCameraResources(resources);
            return false;
        }
    }
    return true;
}

void InxVkCoreModular::UpdateShadowCameraStreamDescriptor(ShadowCameraResources::StreamFrame &frame)
{
    if (frame.descriptorSet == VK_NULL_HANDLE || frame.globalsBuffer == VK_NULL_HANDLE || !frame.instanceBuffer ||
        !frame.skinInstanceBuffer || !frame.skinPaletteBuffer)
        return;

    std::array<VkDescriptorBufferInfo, 7> infos{};
    infos[0] = {frame.globalsBuffer, 0, sizeof(EngineGlobalsUBO)};
    infos[1] = {frame.instanceBuffer->GetBuffer(), 0, VK_WHOLE_SIZE};
    infos[2] = {frame.skinInstanceBuffer->GetBuffer(), 0, VK_WHOLE_SIZE};
    infos[3] = {frame.skinPaletteBuffer->GetBuffer(), 0, VK_WHOLE_SIZE};
    infos[4] = {frame.auxiliaryBuffer->GetBuffer(), 0, VK_WHOLE_SIZE};

    infos[5] = infos[1];
    infos[6] = infos[1];
    std::array<VkWriteDescriptorSet, 7> writes{};
    for (uint32_t binding = 0; binding < writes.size(); ++binding) {
        writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[binding].dstSet = frame.descriptorSet;
        writes[binding].dstBinding = binding;
        writes[binding].descriptorType =
            binding == 0 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[binding].descriptorCount = 1;
        writes[binding].pBufferInfo = &infos[binding];
    }
    vkUpdateDescriptorSets(GetDevice(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

bool InxVkCoreModular::EnsureShadowCameraStreamCapacity(ShadowCameraResources &resources, uint32_t frameIndex,
                                                        size_t instanceCount, size_t skinPaletteCount)
{
    if (frameIndex >= resources.streamFrames.size())
        return false;
    auto &frame = resources.streamFrames[frameIndex];
    const bool growInstances = !frame.instanceBuffer || !frame.skinInstanceBuffer ||
                               frame.instanceCapacity < std::max<size_t>(instanceCount, 1);
    const bool growPalette =
        !frame.skinPaletteBuffer || frame.skinPaletteCapacity < std::max<size_t>(skinPaletteCount, 1);
    if (!growInstances && !growPalette)
        return true;

    size_t newInstanceCapacity = std::max<size_t>(frame.instanceCapacity, INSTANCE_BUFFER_INITIAL_CAPACITY);
    while (newInstanceCapacity < std::max<size_t>(instanceCount, 1))
        newInstanceCapacity *= 2;
    size_t newPaletteCapacity = std::max<size_t>(frame.skinPaletteCapacity, SKIN_PALETTE_BUFFER_INITIAL_CAPACITY);
    while (newPaletteCapacity < std::max<size_t>(skinPaletteCount, 1))
        newPaletteCapacity *= 2;

    auto newInstances = m_resourceManager.CreateStorageBuffer(newInstanceCapacity * sizeof(glm::mat4), false);
    auto newSkinInstances =
        m_resourceManager.CreateStorageBuffer(newInstanceCapacity * sizeof(GPUSkinInstanceData), false);
    auto newSkinPalette = m_resourceManager.CreateStorageBuffer(newPaletteCapacity * sizeof(glm::mat4), false);
    auto newAuxiliary = m_resourceManager.CreateStorageBuffer(newInstanceCapacity * sizeof(GPUInstanceAuxData), false);
    if (!newInstances || !newSkinInstances || !newSkinPalette || !newAuxiliary)
        return false;

    void *newInstanceMapped = newInstances->Map();
    void *newSkinInstanceMapped = newSkinInstances->Map();
    void *newSkinPaletteMapped = newSkinPalette->Map();
    void *newAuxiliaryMapped = newAuxiliary->Map();
    if (!newInstanceMapped || !newSkinInstanceMapped || !newSkinPaletteMapped || !newAuxiliaryMapped)
        return false;

    if (frame.instanceBuffer && frame.instanceMapped && frame.instanceWriteOffset > 0) {
        std::memcpy(newInstanceMapped, frame.instanceMapped,
                    static_cast<size_t>(frame.instanceWriteOffset) * sizeof(glm::mat4));
    }
    if (frame.skinInstanceBuffer && frame.skinInstanceMapped && frame.instanceWriteOffset > 0) {
        std::memcpy(newSkinInstanceMapped, frame.skinInstanceMapped,
                    static_cast<size_t>(frame.instanceWriteOffset) * sizeof(GPUSkinInstanceData));
    }
    if (frame.skinPaletteBuffer && frame.skinPaletteMapped && frame.skinPaletteWriteOffset > 0) {
        std::memcpy(newSkinPaletteMapped, frame.skinPaletteMapped,
                    static_cast<size_t>(frame.skinPaletteWriteOffset) * sizeof(glm::mat4));
    }

    if (frame.auxiliaryBuffer && frame.instanceWriteOffset > 0)
        std::memcpy(newAuxiliaryMapped, frame.auxiliaryMapped,
                    static_cast<size_t>(frame.instanceWriteOffset) * sizeof(GPUInstanceAuxData));
    frame.auxiliaryBuffer = std::move(newAuxiliary);
    frame.auxiliaryMapped = newAuxiliaryMapped;
    frame.instanceBuffer = std::move(newInstances);
    frame.skinInstanceBuffer = std::move(newSkinInstances);
    frame.skinPaletteBuffer = std::move(newSkinPalette);
    frame.instanceMapped = newInstanceMapped;
    frame.skinInstanceMapped = newSkinInstanceMapped;
    frame.skinPaletteMapped = newSkinPaletteMapped;
    frame.instanceCapacity = newInstanceCapacity;
    frame.skinPaletteCapacity = newPaletteCapacity;
    UpdateShadowCameraStreamDescriptor(frame);
    return true;
}

bool InxVkCoreModular::EnsureShadowPipeline(VkFormat depthFormat)
{
    if (m_shadowPipelineReady)
        return true;

    VkDevice device = GetDevice();
    if (device == VK_NULL_HANDLE || depthFormat == VK_FORMAT_UNDEFINED)
        return false;

    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(m_backend.Device().GetPhysicalDevice(), &properties);
    const VkDeviceSize alignment = properties.limits.minUniformBufferOffsetAlignment;
    m_shadowUniformParametersOffset = (sizeof(UniformBufferObject) + alignment - 1) & ~(alignment - 1);

    // --- Create shadow depth sampler ---
    if (m_shadowDepthSampler == VK_NULL_HANDLE) {
        if (!CreateShadowDepthSampler()) {
            return false;
        }
    }

    m_shadowPipelineReady = true;
    // INXLOG_INFO("Shadow pipeline infrastructure created successfully");
    return true;
}

bool InxVkCoreModular::CreateShadowDepthSampler()
{
    VkSamplerCreateInfo samplerInfo{};
    samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    // Shaders gather four raw depth texels and compare before interpolation.
    // Keeping this a regular depth sampler also permits the engine's fully-lit
    // fallback descriptor when a graph has no shadow pass.
    samplerInfo.magFilter = VK_FILTER_NEAREST;
    samplerInfo.minFilter = VK_FILTER_NEAREST;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    samplerInfo.compareEnable = VK_FALSE;
    samplerInfo.compareOp = VK_COMPARE_OP_NEVER;
    samplerInfo.maxLod = 1.0f;

    if (vkCreateSampler(GetDevice(), &samplerInfo, nullptr, &m_shadowDepthSampler) != VK_SUCCESS) {
        INXLOG_ERROR("Failed to create shadow depth sampler");
        return false;
    }
    return true;
}

void InxVkCoreModular::DiscardShadowPipelinePreparation(ShadowPipelineEntry &entry)
{
    auto &work = entry.preparation;
    if (work.completion.IsValid() && !work.completion.IsComplete()) {
        work.completion.Cancel();
        JobSystem::Get().WaitPassiveCompletion(work.completion);
    }
    work = {};
}

void InxVkCoreModular::CleanupShadowPipeline()
{
    VkDevice device = GetDevice();
    if (device == VK_NULL_HANDLE)
        return;

    for (auto &[resourceId, resources] : m_shadowCameraResources) {
        (void)resourceId;
        DestroyShadowCameraResources(resources);
    }
    m_shadowCameraResources.clear();
    const VkSampler retiredDepthSampler = std::exchange(m_shadowDepthSampler, VK_NULL_HANDLE);

    for (auto &[key, entry] : m_shadowPipelineCache)
        DiscardShadowPipelinePreparation(entry);
    auto retiredPipelines = std::move(m_shadowPipelineCache);
    m_shadowPipelineCache.clear();
    m_deletionQueue.Retire([device, retiredDepthSampler, retiredPipelines = std::move(retiredPipelines)]() mutable {
        for (const auto &[key, entry] : retiredPipelines) {
            (void)key;
            if (entry.pipeline != VK_NULL_HANDLE)
                vkDestroyPipeline(device, entry.pipeline, nullptr);
        }
        retiredPipelines.clear();
        if (retiredDepthSampler != VK_NULL_HANDLE)
            vkDestroySampler(device, retiredDepthSampler, nullptr);
    });
    m_shadowPipelineReady = false;
}

} // namespace infernux
