#include "VkSceneMeshVisibility.h"

#include "Frustum.h"
#include "MaterialPassPipeline.h"
#include "RenderWorld.h"
#include "SceneDrawRouting.h"
#include "SceneMeshStatistics.h"
#include "SceneMeshVisibilityGraph.h"
#include "SceneRenderGraphBackend.h"
#include "ScriptableRenderContext.h"
#include "rhi/RhiBuffer.h"
#include "shader/BuiltinSceneProgram.h"
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/resources/ShaderAsset/ShaderAsset.h>
#include <function/scene/SceneRenderBridge.h>
#include <function/scene/SceneRenderer.h>

#include <algorithm>

namespace infernux
{

bool InxVkCoreModular::PrepareMeshVisibility(VkSceneMeshVisibility &output, const std::vector<DrawCall> &draws,
                                             const RenderViewData &camera, const RenderInstanceHistory &history,
                                             bool frustumCulling, const RenderWorldFrame *worldOwner,
                                             bool usesMotionHistory)
{
    output.active = nullptr;
    output.cameraLayerMask = camera.cullingMask;
    const uint64_t renderMetaRevision = m_shaderCache.GetRenderMetaRevision();
    const uint64_t materialRoutingRevision = InxMaterial::GetRoutingPublicationRevision();
    const bool reuseInputs = output.drawOwner && &output.drawOwner->DrawCalls().drawCalls == &draws &&
                             output.geometryRevision == m_objectBufferRevision && output.historySource == &history &&
                             output.historyRevision == history.AcceptedRevision() &&
                             output.renderMetaRevision == renderMetaRevision &&
                             output.materialRoutingRevision == materialRoutingRevision;
    bool refreshedPoseOnly = false;
    const bool transformMatches = worldOwner && worldOwner->TransformRevision() == output.transformRevision;
    const bool canVerifySparseNonPoseTransforms = worldOwner && !transformMatches && output.uniformDevicePoseOffsets &&
                                                  output.nonPoseInstanceIndices.size() * 8 <= output.sources.size();
    const bool canRefreshTransformsInPlace =
        transformMatches || !output.uniformDevicePoseOffsets || canVerifySparseNonPoseTransforms;
    if (!reuseInputs && worldOwner && output.drawOwner && output.sourceDrawsSize == draws.size() &&
        output.sources.size() == output.sourceDrawIndices.size() &&
        output.sources.size() == output.plan.candidates.size() && output.sources.size() == output.seeds.size() &&
        worldOwner->WorldId() == output.structuralWorldId &&
        worldOwner->StructuralRevision() == output.structuralRevision &&
        worldOwner->ContentRevision() != output.contentRevision && canRefreshTransformsInPlace &&
        !worldOwner->HasForcedBufferUpdate() && output.geometryRevision == m_objectBufferRevision &&
        output.historySource == &history && output.renderMetaRevision == renderMetaRevision &&
        output.materialRoutingRevision == materialRoutingRevision) {
        const auto &prevDraws = output.drawOwner->DrawCalls().drawCalls;
        bool onlyParametersChanged = prevDraws.size() == draws.size();
        for (size_t h = 0; onlyParametersChanged && h < output.heads.size(); ++h) {
            const size_t begin = output.heads[h].firstInstance;
            const size_t end =
                (h + 1 < output.heads.size()) ? output.heads[h + 1].firstInstance : output.sources.size();
            const RendererParameterBlock *batchParam = draws[output.sourceDrawIndices[begin]].parameterBlock.get();
            for (size_t i = begin; i < end; ++i) {
                const size_t srcIdx = output.sourceDrawIndices[i];
                const DrawCall &prevDraw = prevDraws[srcIdx];
                const DrawCall &draw = draws[srcIdx];
                if (draw.objectId != prevDraw.objectId || draw.surfaceId != prevDraw.surfaceId ||
                    draw.receivesShadows != prevDraw.receivesShadows ||
                    draw.material.get() != prevDraw.material.get() ||
                    bool(draw.skinBoneMatrices) != bool(prevDraw.skinBoneMatrices) ||
                    draw.indexCount != prevDraw.indexCount || draw.indexStart != prevDraw.indexStart ||
                    draw.vertexStart != prevDraw.vertexStart ||
                    bool(draw.parameterBlock) != bool(prevDraw.parameterBlock) ||
                    (draw.parameterBlock &&
                     draw.parameterBlock->buffers.empty() != prevDraw.parameterBlock->buffers.empty()) ||
                    draw.parameterBlock.get() != batchParam) {
                    onlyParametersChanged = false;
                    break;
                }
            }
        }
        if (onlyParametersChanged) {
            for (size_t i = 0; i < output.sources.size(); ++i) {
                const DrawCall &draw = draws[output.sourceDrawIndices[i]];
                auto &src = output.sources[i];
                src.dc = &draw;
                src.materialOwner = &draw.material;
                src.material = draw.material.get();
                src.parameters = &draw.parameterBlock;
            }
            output.sourceDrawsData = draws.data();
            output.allSourcesSynchronized = true;
            output.contentRevision = worldOwner->ContentRevision();
        }
    }
    if (!reuseInputs && worldOwner && output.drawOwner && output.sourceDrawsSize == draws.size() &&
        output.sources.size() == output.sourceDrawIndices.size() &&
        output.sources.size() == output.plan.candidates.size() && output.sources.size() == output.seeds.size() &&
        worldOwner->WorldId() == output.structuralWorldId &&
        worldOwner->StructuralRevision() == output.structuralRevision &&
        worldOwner->ContentRevision() == output.contentRevision && canRefreshTransformsInPlace &&
        !worldOwner->HasForcedBufferUpdate() && output.geometryRevision == m_objectBufferRevision &&
        output.historySource == &history && output.renderMetaRevision == renderMetaRevision &&
        output.materialRoutingRevision == materialRoutingRevision) {
        if (output.uniformDevicePoseOffsets) {
            bool nonPoseTransformsUnchanged = true;
            if (!transformMatches) {
                for (const size_t idx : output.nonPoseInstanceIndices) {
                    const DrawCall &draw = draws[output.sourceDrawIndices[idx]];
                    const auto *previous = history.Previous(draw.identity, draw.skinContinuity, draw.devicePose);
                    const auto expectedSeed = MakeSceneMeshInstanceSeedFromPrevious(draw, previous);
                    const auto &cachedSeed = output.seeds[idx];
                    const auto &cand = output.plan.candidates[idx];
                    if (draw.devicePose.value || cand.boundsKind == 2u || cand.layers != draw.layerMask ||
                        glm::vec3(cand.minimum) != draw.worldBounds.min ||
                        glm::vec3(cand.maximum) != draw.worldBounds.max ||
                        std::memcmp(&expectedSeed, &cachedSeed, sizeof(SceneMeshInstanceSeed)) != 0) {
                        nonPoseTransformsUnchanged = false;
                        break;
                    }
                }
            }
            // Zero-upload ring slice fast path: all device-pose instances share a single
            // RenderPoseBuffer and invariant relative element indices, so only the 144-byte
            // VisibilityView uniform buffer updates while candidates and instance_seeds stay resident.
            const RenderPoseValue *expectedPoseVal = nullptr;
            const RenderPoseValue *expectedPrevVal = nullptr;
            bool hasValidHistory = false;
            bool checkedAnyPoseHead = false;
            bool stillUniform = nonPoseTransformsUnchanged;
            for (const auto &head : output.heads) {
                if (!stillUniform)
                    break;
                const auto &repDraw = draws[output.sourceDrawIndices[head.firstInstance]];
                if (!repDraw.devicePose.value)
                    continue;
                const auto *headPoseVal = repDraw.devicePose.value.get();
                if (!headPoseVal->models || !headPoseVal->bounds ||
                    headPoseVal->models->GetBuffer() != output.sharedPoseModelsBuffer ||
                    headPoseVal->bounds->GetBuffer() != output.sharedPoseBoundsBuffer ||
                    repDraw.devicePose.continuity != output.sharedPoseContinuity ||
                    headPoseVal->firstModel >= 0x80000000u || headPoseVal->firstBounds >= 0x80000000u) {
                    stillUniform = false;
                    break;
                }
                const auto *repPrev = history.Previous(repDraw.identity, repDraw.skinContinuity, repDraw.devicePose);
                const RenderPoseValue *headPrevVal = nullptr;
                bool headHasHistory = false;
                if (repPrev) {
                    headPrevVal = repPrev->devicePose.value.get();
                    if (!headPrevVal || !headPrevVal->models ||
                        headPrevVal->models->GetBuffer() != output.sharedPoseModelsBuffer ||
                        headPrevVal->firstModel >= 0x80000000u) {
                        stillUniform = false;
                        break;
                    }
                    headHasHistory = true;
                }
                if (!checkedAnyPoseHead) {
                    checkedAnyPoseHead = true;
                    expectedPoseVal = headPoseVal;
                    expectedPrevVal = headPrevVal;
                    hasValidHistory = headHasHistory;
                } else if (headPoseVal != expectedPoseVal || (usesMotionHistory && (headHasHistory != hasValidHistory ||
                                                                                    headPrevVal != expectedPrevVal))) {
                    stillUniform = false;
                    break;
                }
            }
            if (!checkedAnyPoseHead)
                stillUniform = false;
            if (stillUniform && expectedPoseVal) {
                const bool sameDrawStorage = draws.data() == output.sourceDrawsData;
                if (!usesMotionHistory && worldOwner->HasUniformDevicePose() &&
                    worldOwner->PoseBindingRevision() == output.poseBindingRevision) {
                    if (!sameDrawStorage) {
                        for (const auto &head : output.heads) {
                            const DrawCall &draw = draws[output.sourceDrawIndices[head.firstInstance]];
                            auto &src = output.sources[head.firstInstance];
                            src.dc = &draw;
                            src.materialOwner = &draw.material;
                            src.material = draw.material.get();
                            src.parameters = &draw.parameterBlock;
                        }
                        output.allSourcesSynchronized = false;
                    }
                } else {
                    const bool syncSources = !sameDrawStorage || !output.allSourcesSynchronized;
                    for (size_t i = 0; i < output.sources.size(); ++i) {
                        const DrawCall &draw = draws[output.sourceDrawIndices[i]];
                        if (syncSources) {
                            auto &src = output.sources[i];
                            src.dc = &draw;
                            src.materialOwner = &draw.material;
                            src.material = draw.material.get();
                            src.parameters = &draw.parameterBlock;
                        }
                        const bool isPoseCandidate = output.plan.candidates[i].boundsKind == 2u;
                        if (bool(draw.devicePose.value) != isPoseCandidate ||
                            (isPoseCandidate && (draw.devicePose.value.get() != expectedPoseVal ||
                                                 draw.devicePose.continuity != output.sharedPoseContinuity))) {
                            stillUniform = false;
                            break;
                        }
                    }
                    if (stillUniform)
                        output.allSourcesSynchronized = true;
                }
                if (stillUniform) {
                    output.sourceDrawsData = draws.data();
                    output.activePoseOffsets = {true, hasValidHistory, expectedPoseVal->firstModel,
                                                hasValidHistory ? expectedPrevVal->firstModel
                                                                : expectedPoseVal->firstModel,
                                                expectedPoseVal->firstBounds};
                    output.hasExplicitPoseBoundsProducers = true;
                    output.activePoseBoundsProducers.clear();
                    if (const auto ticket = expectedPoseVal->BoundsProducerTicket(); ticket.IsValid())
                        output.activePoseBoundsProducers.push_back(ticket);
                    output.transformRevision = worldOwner->TransformRevision();
                    output.poseRevision = worldOwner->PoseRevision();
                    output.historyRevision = history.AcceptedRevision();
                    refreshedPoseOnly = true;
                }
            }
        } else {
            // General O(N) fallback when multiple disjoint device-pose buffers exist:
            // verify batch pose buffer handles and refresh candidate bounds offsets + instance seeds.
            bool poseBuffersMatch = true;
            for (const auto &head : output.heads) {
                const size_t srcIdx = output.sourceDrawIndices[head.firstInstance];
                const auto &draw = draws[srcIdx];
                const auto currentBounds = draw.devicePose.value ? draw.devicePose.value->bounds : nullptr;
                const auto &cachedBounds = output.plan.batchBounds[head.batch];
                if (bool(currentBounds) != bool(cachedBounds) ||
                    (currentBounds && currentBounds->GetBuffer() != cachedBounds->GetBuffer())) {
                    poseBuffersMatch = false;
                    break;
                }
                if (draw.devicePose.value) {
                    const auto *previous = history.Previous(draw.identity, draw.skinContinuity, draw.devicePose);
                    const auto &previousPose = previous ? previous->devicePose : draw.devicePose;
                    if (previousPose.value &&
                        draw.devicePose.value->models->GetBuffer() != previousPose.value->models->GetBuffer()) {
                        poseBuffersMatch = false;
                        break;
                    }
                }
            }
            if (poseBuffersMatch) {
                const bool sameDrawStorage = draws.data() == output.sourceDrawsData;
                output.sourceDrawsData = draws.data();
                output.activePoseOffsets = {};
                output.hasExplicitPoseBoundsProducers = true;
                output.activePoseBoundsProducers.clear();
                for (const auto &head : output.heads) {
                    const auto &headDraw = draws[output.sourceDrawIndices[head.firstInstance]];
                    if (!headDraw.devicePose.value)
                        continue;
                    const auto ticket = headDraw.devicePose.value->BoundsProducerTicket();
                    if (ticket.IsValid() &&
                        std::find(output.activePoseBoundsProducers.begin(), output.activePoseBoundsProducers.end(),
                                  ticket) == output.activePoseBoundsProducers.end()) {
                        output.activePoseBoundsProducers.push_back(ticket);
                    }
                }
                const bool unchangedPosesAndHistory =
                    transformMatches && output.poseRevision == worldOwner->PoseRevision() &&
                    (!usesMotionHistory || output.historyRevision == history.AcceptedRevision());
                bool anyCandidateOrSeedChanged = false;
                if (unchangedPosesAndHistory) {
                    if (!sameDrawStorage || !output.allSourcesSynchronized) {
                        for (size_t i = 0; i < output.sources.size(); ++i) {
                            const DrawCall &draw = draws[output.sourceDrawIndices[i]];
                            auto &src = output.sources[i];
                            src.dc = &draw;
                            src.materialOwner = &draw.material;
                            src.material = draw.material.get();
                            src.parameters = &draw.parameterBlock;
                        }
                    }
                } else {
                    const bool consecutiveHistory = usesMotionHistory && history.AcceptedCount() != 0 &&
                                                    output.historyRevision != 0 &&
                                                    output.historyRevision + 1 == history.AcceptedRevision();
                    for (size_t i = 0; i < output.sources.size(); ++i) {
                        const DrawCall &draw = draws[output.sourceDrawIndices[i]];
                        auto &src = output.sources[i];
                        src.dc = &draw;
                        src.materialOwner = &draw.material;
                        src.material = draw.material.get();
                        src.parameters = &draw.parameterBlock;
                        auto &cand = output.plan.candidates[i];
                        if (draw.devicePose.value) {
                            const uint32_t nextIdx = draw.devicePose.value->firstBounds + draw.devicePose.element;
                            if (cand.boundsKind != 2u || cand.boundsIndex != nextIdx || cand.layers != draw.layerMask) {
                                cand.boundsKind = 2u;
                                cand.boundsIndex = nextIdx;
                                cand.layers = draw.layerMask;
                                anyCandidateOrSeedChanged = true;
                            }
                            const auto *previous =
                                usesMotionHistory
                                    ? history.Previous(draw.identity, draw.skinContinuity, draw.devicePose)
                                    : nullptr;
                            const auto nextSeed = MakeSceneMeshInstanceSeedFromPrevious(draw, previous);
                            if (std::memcmp(&nextSeed, &output.seeds[i], sizeof(SceneMeshInstanceSeed)) != 0) {
                                output.seeds[i] = nextSeed;
                                anyCandidateOrSeedChanged = true;
                            }
                        } else {
                            const uint32_t nextKind = uint32_t(draw.worldBounds.IsValid());
                            const bool boundsChanged = cand.boundsKind != nextKind || cand.layers != draw.layerMask ||
                                                       glm::vec3(cand.minimum) != draw.worldBounds.min ||
                                                       glm::vec3(cand.maximum) != draw.worldBounds.max;
                            if (boundsChanged) {
                                cand.minimum = glm::vec4(draw.worldBounds.min, 0.0f);
                                cand.maximum = glm::vec4(draw.worldBounds.max, 0.0f);
                                cand.boundsKind = nextKind;
                                cand.boundsIndex = 0u;
                                cand.layers = draw.layerMask;
                                anyCandidateOrSeedChanged = true;
                            }
                            if (usesMotionHistory || boundsChanged || !transformMatches) {
                                const auto &m = draw.worldMatrix;
                                const auto &s = output.seeds[i];
                                const bool modelSame =
                                    !boundsChanged && s.model[0].x == m[0][0] && s.model[0].y == m[1][0] &&
                                    s.model[0].z == m[2][0] && s.model[0].w == m[3][0] && s.model[1].x == m[0][1] &&
                                    s.model[1].y == m[1][1] && s.model[1].z == m[2][1] && s.model[1].w == m[3][1] &&
                                    s.model[2].x == m[0][2] && s.model[2].y == m[1][2] && s.model[2].z == m[2][2] &&
                                    s.model[2].w == m[3][2];
                                const uint32_t expectedFlags =
                                    (usesMotionHistory ? kGPUInstanceAuxFlagValidHistory : 0u) |
                                    (draw.receivesShadows ? 0u : kGPUInstanceAuxFlagNoReceiveShadows);
                                const bool stationaryReusable =
                                    modelSame &&
                                    (!usesMotionHistory ||
                                     (consecutiveHistory && s.previous == s.model && s.object.z == expectedFlags &&
                                      s.object.w == draw.layerMask && s.pose.w == draw.surfaceId));
                                if (!stationaryReusable) {
                                    const auto *previous =
                                        usesMotionHistory
                                            ? history.Previous(draw.identity, draw.skinContinuity, draw.devicePose)
                                            : nullptr;
                                    const auto nextSeed = MakeSceneMeshInstanceSeedFromPrevious(draw, previous);
                                    if (std::memcmp(&nextSeed, &s, sizeof(SceneMeshInstanceSeed)) != 0) {
                                        output.seeds[i] = nextSeed;
                                        anyCandidateOrSeedChanged = true;
                                    }
                                }
                            }
                        }
                    }
                }
                output.allSourcesSynchronized = true;
                output.transformRevision = worldOwner->TransformRevision();
                output.poseRevision = worldOwner->PoseRevision();
                output.historyRevision = history.AcceptedRevision();
                if (anyCandidateOrSeedChanged)
                    ++output.inputRevision;
                refreshedPoseOnly = true;
            }
        }
    }
    if (!reuseInputs && !refreshedPoseOnly) {
        output.plan.Clear();
        output.sources.clear();
        output.sourceDrawIndices.clear();
        output.resolvedPreviousPoses.clear();
        output.heads.clear();
        output.bufferHeads.clear();
        output.headQueueValues.clear();
        output.ClearInstances(draws);
        output.sources.reserve(draws.size());
        output.sourceDrawIndices.reserve(draws.size());
        output.resolvedPreviousPoses.reserve(draws.size());

        const bool canUseCachedDrawMetadata =
            m_drawListMetadata.size() >= draws.size() && m_drawListBufferRevision == m_objectBufferRevision;

        struct PendingVisibilityDraw
        {
            size_t drawIndex;
            SceneMeshBatchKey key;
            SortableDrawCall source;
            const void *previous;
        };
        std::vector<PendingVisibilityDraw> pending;
        pending.reserve(draws.size());

        for (size_t drawIndex = 0; drawIndex < draws.size(); ++drawIndex) {
            const auto &draw = draws[drawIndex];
            if (!draw.material || !draw.indexCount || draw.skinBoneMatrices || draw.isLineGeometry ||
                !IsSceneMeshVisibilityMaterial(*draw.material)) {
                continue;
            }

            VkBuffer vertex = VK_NULL_HANDLE;
            VkBuffer index = VK_NULL_HANDLE;
            MeshIndexFormat indexFormat = MeshIndexFormat::UInt32;
            rhi::SubmissionTicket vertexUpload{};
            rhi::SubmissionTicket indexUpload{};
            if (canUseCachedDrawMetadata && m_drawListMetadata[drawIndex].objectId == draw.objectId) {
                const auto &meta = m_drawListMetadata[drawIndex];
                if (!meta.requestedGeometryReady || !meta.HasVertexBuffer() || !meta.indexBuffer ||
                    uint64_t(draw.indexStart) + draw.indexCount > meta.indexCapacity) {
                    continue;
                }
                vertex = meta.GetVertexHandle();
                index = meta.indexBuffer->GetBuffer();
                indexFormat = meta.indexFormat;
                vertexUpload = meta.GetVertexUpload();
                indexUpload = meta.indexBuffer->GetUploadSubmission();
            } else {
                const auto found = m_perObjectBuffers.find(draw.objectId);
                if (found == m_perObjectBuffers.end() || !found->second.requestedGeometryReady ||
                    !found->second.HasVertexBuffer() || !found->second.indexBuffer ||
                    uint64_t(draw.indexStart) + draw.indexCount > found->second.indexCount) {
                    continue;
                }
                const auto &geometry = found->second;
                vertex = geometry.GetVertexHandle();
                index = geometry.indexBuffer->GetBuffer();
                indexFormat = geometry.indexFormat;
                vertexUpload = geometry.residentVertexHandle ? rhi::SubmissionTicket{}
                                                             : geometry.vertexBuffer->GetUploadSubmission();
                indexUpload = geometry.indexBuffer->GetUploadSubmission();
            }

            const auto *previous = history.Previous(draw.identity, draw.skinContinuity, draw.devicePose);
            const auto &previousPose = previous ? previous->devicePose : draw.devicePose;
            const SceneMeshBatchKey key{draw.material.get(),
                                        draw.parameterBlock.get(),
                                        PoseAllocations(draw.devicePose, previousPose),
                                        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vertex)),
                                        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(index)),
                                        indexFormat,
                                        draw.indexCount,
                                        draw.indexStart,
                                        draw.vertexStart};
            const SortableDrawCall source{&draw,
                                          0.f,
                                          std::hash<const InxMaterial *>{}(draw.material.get()),
                                          vertex,
                                          index,
                                          &draw.material,
                                          draw.material.get(),
                                          0,
                                          &draw.parameterBlock,
                                          indexFormat,
                                          vertexUpload,
                                          indexUpload};
            pending.push_back({drawIndex, key, source, previous});
        }

        // Coalesce unordered visibility draws sharing identical batch state so
        // interleaved material rows emit one indirect draw per unique batch.
        const auto batchKeyLess = [](const PendingVisibilityDraw &lhs, const PendingVisibilityDraw &rhs) noexcept {
            const auto &a = lhs.key;
            const auto &b = rhs.key;
            if (a.material != b.material) {
                const auto &ra = a.material->GetRenderState();
                const auto &rb = b.material->GetRenderState();
                if (ra.alphaClipEnabled != rb.alphaClipEnabled)
                    return !ra.alphaClipEnabled;
                if (ra.renderQueue != rb.renderQueue)
                    return ra.renderQueue < rb.renderQueue;
                return std::less<const InxMaterial *>{}(a.material, b.material);
            }
            if (a.parameters != b.parameters)
                return std::less<const RendererParameterBlock *>{}(a.parameters, b.parameters);
            if (a.vertices != b.vertices)
                return a.vertices < b.vertices;
            if (a.indices != b.indices)
                return a.indices < b.indices;
            if (a.indexFormat != b.indexFormat)
                return static_cast<uint32_t>(a.indexFormat) < static_cast<uint32_t>(b.indexFormat);
            if (a.indexCount != b.indexCount)
                return a.indexCount < b.indexCount;
            if (a.firstIndex != b.firstIndex)
                return a.firstIndex < b.firstIndex;
            if (a.baseVertex != b.baseVertex)
                return a.baseVertex < b.baseVertex;
            if (a.pose.models != b.pose.models)
                return SceneMeshBufferKey(a.pose.models) < SceneMeshBufferKey(b.pose.models);
            if (a.pose.previousModels != b.pose.previousModels)
                return SceneMeshBufferKey(a.pose.previousModels) < SceneMeshBufferKey(b.pose.previousModels);
            return SceneMeshBufferKey(a.pose.bounds) < SceneMeshBufferKey(b.pose.bounds);
        };
        if (!std::is_sorted(pending.begin(), pending.end(), batchKeyLess))
            std::stable_sort(pending.begin(), pending.end(), batchKeyLess);

        const RenderPoseValue *sharedPoseVal = nullptr;
        const RenderPoseValue *sharedPrevPoseVal = nullptr;
        uint64_t sharedContinuity = 0;
        bool sharedHasHistory = false;
        bool canUseUniformPoseOffsets = false;
        bool sawDevicePose = false;
        for (const auto &item : pending) {
            const auto &draw = *item.source.dc;
            if (!draw.devicePose.value)
                continue;
            const auto *poseVal = draw.devicePose.value.get();
            const auto *prevPose = static_cast<const RenderInstanceHistory::Pose *>(item.previous);
            const auto *prevVal = prevPose ? prevPose->devicePose.value.get() : nullptr;
            if (!poseVal->models || !poseVal->bounds || poseVal->firstModel >= 0x80000000u ||
                poseVal->firstBounds >= 0x80000000u ||
                (prevPose &&
                 (!prevVal || !prevVal->models || prevVal->models->GetBuffer() != poseVal->models->GetBuffer() ||
                  prevVal->firstModel >= 0x80000000u))) {
                canUseUniformPoseOffsets = false;
                sawDevicePose = true;
                break;
            }
            if (!sawDevicePose) {
                sawDevicePose = true;
                canUseUniformPoseOffsets = true;
                sharedPoseVal = poseVal;
                sharedPrevPoseVal = prevVal;
                sharedContinuity = draw.devicePose.continuity;
                sharedHasHistory = prevPose != nullptr;
            } else if (poseVal != sharedPoseVal ||
                       (usesMotionHistory &&
                        ((prevPose != nullptr) != sharedHasHistory || prevVal != sharedPrevPoseVal)) ||
                       draw.devicePose.continuity != sharedContinuity) {
                canUseUniformPoseOffsets = false;
                break;
            }
        }

        for (const auto &item : pending) {
            const auto &draw = *item.source.dc;
            const auto instance = static_cast<uint32_t>(output.sources.size());
            const auto location = output.plan.Add(draw, instance, item.key);
            if (canUseUniformPoseOffsets && draw.devicePose.value)
                output.plan.candidates.back().boundsIndex = draw.devicePose.element;
            output.sources.push_back(item.source);
            output.sourceDrawIndices.push_back(item.drawIndex);
            output.resolvedPreviousPoses.push_back(item.previous);
            output.InsertInstance(item.drawIndex, draw.identity);
            if (location.head) {
                if (!draw.material->GetBuffers().empty() ||
                    (draw.parameterBlock && !draw.parameterBlock->buffers.empty()))
                    output.bufferHeads.push_back(output.heads.size());
                output.heads.push_back({instance, location.batch});
                const int headQueue = draw.material->GetRenderQueue();
                if (std::find(output.headQueueValues.begin(), output.headQueueValues.end(), headQueue) ==
                    output.headQueueValues.end()) {
                    output.headQueueValues.push_back(headQueue);
                }
            }
        }
        output.FinalizeInstances();
        output.allSourcesSynchronized = true;
        output.seeds.clear();
        output.seeds.reserve(output.sources.size());
        for (size_t i = 0; i < output.sources.size(); ++i) {
            const auto &draw = *output.sources[i].dc;
            auto seed = MakeSceneMeshInstanceSeedFromPrevious(draw, output.resolvedPreviousPoses[i]);
            if (canUseUniformPoseOffsets && draw.devicePose.value)
                seed.pose = {draw.devicePose.element, draw.devicePose.element, draw.devicePose.element, draw.surfaceId};
            else if (output.plan.candidates[i].boundsKind != 2u)
                output.nonPoseInstanceIndices.push_back(i);
            output.seeds.push_back(seed);
        }
        if (canUseUniformPoseOffsets && sharedPoseVal) {
            output.uniformDevicePoseOffsets = true;
            output.sharedPoseModelsBuffer = sharedPoseVal->models->GetBuffer();
            output.sharedPoseBoundsBuffer = sharedPoseVal->bounds->GetBuffer();
            output.sharedPoseContinuity = sharedContinuity;
            output.activePoseOffsets = {true, sharedHasHistory, sharedPoseVal->firstModel,
                                        sharedHasHistory ? sharedPrevPoseVal->firstModel : sharedPoseVal->firstModel,
                                        sharedPoseVal->firstBounds};
            output.hasExplicitPoseBoundsProducers = true;
            output.activePoseBoundsProducers.clear();
            if (const auto ticket = sharedPoseVal->BoundsProducerTicket(); ticket.IsValid())
                output.activePoseBoundsProducers.push_back(ticket);
        } else {
            output.uniformDevicePoseOffsets = false;
            output.sharedPoseModelsBuffer = {};
            output.sharedPoseBoundsBuffer = {};
            output.sharedPoseContinuity = 0;
            output.activePoseOffsets = {};
            output.hasExplicitPoseBoundsProducers = true;
            output.activePoseBoundsProducers.clear();
            for (const auto &head : output.heads) {
                const auto &headDraw = *output.sources[head.firstInstance].dc;
                if (!headDraw.devicePose.value)
                    continue;
                const auto ticket = headDraw.devicePose.value->BoundsProducerTicket();
                if (ticket.IsValid() &&
                    std::find(output.activePoseBoundsProducers.begin(), output.activePoseBoundsProducers.end(),
                              ticket) == output.activePoseBoundsProducers.end()) {
                    output.activePoseBoundsProducers.push_back(ticket);
                }
            }
        }
        output.historyTableSlots.clear();
        output.historyRehashGeneration = 0;
        // History's table can move while passes record this execution. No cached
        // input may retain a pointer into that table after seed packing.
        output.resolvedPreviousPoses.clear();
        if (worldOwner) {
            output.structuralWorldId = worldOwner->WorldId();
            output.structuralRevision = worldOwner->StructuralRevision();
            output.contentRevision = worldOwner->ContentRevision();
            output.transformRevision = worldOwner->TransformRevision();
            output.poseRevision = worldOwner->PoseRevision();
            output.poseBindingRevision = worldOwner->PoseBindingRevision();
        } else {
            output.structuralWorldId = 0;
            output.poseBindingRevision = 0;
        }
        output.geometryRevision = m_objectBufferRevision;
        output.historySource = &history;
        output.historyRevision = history.AcceptedRevision();
        output.renderMetaRevision = renderMetaRevision;
        output.materialRoutingRevision = materialRoutingRevision;
        ++output.inputRevision;
        ++output.topologyRevision;
    }
    const uint64_t materialPublicationGen = m_materialPipelineManager.GetPipelinePublicationGeneration();
    if (output.stationaryMotionInputRevision != output.inputRevision ||
        output.stationaryMotionPublicationGeneration != materialPublicationGen) {
        for (auto &head : output.heads) {
            const auto &entry = output.sources[head.firstInstance];
            const InxMaterial *mat = entry.material;
            // Only standard, stationary instances with usable history need
            // the more expensive material publication and descriptor checks.
            bool stationary = mat != nullptr && mat->GetVertShaderName() == kStandardVertexShaderId;
            const uint32_t count = output.plan.batches[head.batch].instanceCount;
            for (uint32_t k = 0; stationary && k < count; ++k) {
                const auto &s = output.seeds[head.firstInstance + k];
                constexpr uint32_t kMask = kGPUInstanceAuxFlagValidHistory | kGPUInstanceAuxFlagDevicePose;
                stationary = (s.object.z & kMask) == kGPUInstanceAuxFlagValidHistory && s.previous == s.model;
            }
            if (stationary) {
                const auto *committed = entry.materialOwner ? ResolveMeshMaterial(*entry.materialOwner) : nullptr;
                const auto *artifact = committed ? committed->shaderArtifact.get() : nullptr;
                stationary = SceneDrawMatchesMaterial(GraphMaterialFilter::DeferredCompatible, artifact);
            }
            head.stationaryCameraMotion = stationary;
        }
        output.stationaryMotionInputRevision = output.inputRevision;
        output.stationaryMotionPublicationGeneration = materialPublicationGen;
    }
    auto &device = GetDeviceContext().GetRhiDevice();
    if (!output.plan.FitsDevice(device.GetCapabilities()))
        return true;
    if (output.heads.empty() && !output.imports[0].IsValid())
        return true;

    auto &frame = output.frames[GetCurrentFrameSlot() % output.frames.size()];
    if (!m_meshVisibilityProgram)
        m_meshVisibilityProgram = std::make_shared<SceneMeshVisibilityProgram>(
            device, LoadBuiltinSceneProgram(BuiltinSceneProgram::MeshVisibility));
    if (!frame) {
        if (!m_meshVisibilityProgram->TryPublish())
            return false;
        frame = std::make_unique<SceneMeshVisibilityFrame>(m_meshVisibilityProgram, output.capacity);
    }
    Frustum frustum;
    frustum.ExtractFromMatrix(camera.viewProjection);
    frame->Prepare(output.plan.candidates, output.plan.batches, frustum, camera.cullingMask,
                   frustumCulling ? (1u << Frustum::Count) - 1u : 0u, output.plan.batchBounds, output.seeds,
                   output.inputRevision, output.activePoseOffsets, output.topologyRevision);
    output.active = frame.get();
    return true;
}

void SceneRenderGraph::RecordMeshStatistics(rhi::CommandRecordingHandle command, GameScreenStatisticsCapture &capture)
{
    const auto commandBuffer = static_cast<VkCommandBuffer>(command.native);
    if (m_appliedPlan && m_appliedPlan->world) {
        capture.totals->cpuMeshCandidates += m_appliedPlan->world->DrawCalls().drawCalls.size();
        capture.totals->cpuMeshVisible += m_appliedPlan->culling.visibleObjectCount();
    }
    if (!m_backend->meshVisibility || m_backend->meshVisibility->submittedBatches.empty())
        return;
    auto &visibility = *m_backend->meshVisibility;
    auto &device = m_backend->vkCore->GetDeviceContext().GetRhiDevice();
    const uint64_t bytes = visibility.plan.batches.size() * SceneMeshVisibilityFrame::ArgumentStride;
    const auto readback =
        device.CreateBuffer({bytes, rhi::BufferUsageFlags::TransferDestination, rhi::BufferMemory::Readback});
    if (!readback.IsValid()) {
        capture.totals->meshCountsComplete = false;
        return;
    }
    capture.meshReadbacks.push_back({std::make_shared<rhi::BufferResource>(device, readback, bytes),
                                     std::move(visibility.submittedBatches), visibility.plan.candidates.size()});

    const auto source = device.Resolve(visibility.active->Arguments());
    const auto destination = device.Resolve(readback);
    const auto barrier = [commandBuffer, bytes](VkBuffer buffer, VkPipelineStageFlags from, VkAccessFlags writes,
                                                VkPipelineStageFlags to, VkAccessFlags reads) {
        VkBufferMemoryBarrier access{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        access.srcAccessMask = writes;
        access.dstAccessMask = reads;
        access.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        access.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        access.buffer = buffer;
        access.size = bytes;
        vkCmdPipelineBarrier(commandBuffer, from, to, 0, 0, nullptr, 1, &access, 0, nullptr);
    };
    barrier(source, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_TRANSFER_READ_BIT);
    const VkBufferCopy copy{0, 0, bytes};
    vkCmdCopyBuffer(commandBuffer, source, destination, 1, &copy);
    barrier(destination, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
            VK_ACCESS_HOST_READ_BIT);
}

void GameScreenStatisticsCapture::ResolveMeshReadbacks(rhi::Device &device)
{
    static_assert(sizeof(VkDrawIndexedIndirectCommand) == SceneMeshVisibilityFrame::ArgumentStride);
    std::vector<VkDrawIndexedIndirectCommand> arguments;
    for (const auto &readback : meshReadbacks) {
        const auto bytes = readback.arguments->GetByteSize();
        arguments.resize(bytes / sizeof(VkDrawIndexedIndirectCommand));
        if (!device.ReadBuffer(readback.arguments->GetBuffer(), 0, arguments.data(), bytes)) {
            totals->meshCountsComplete = false;
            continue;
        }
        totals->gpuMeshCandidates += readback.candidates;
        for (const auto &draw : arguments)
            totals->gpuMeshVisible += draw.instanceCount;
        // A batch can be replayed by several passes. Count each submitted draw
        // in the mesh totals, but count its visibility result once per camera.
        for (const auto batch : readback.submittedBatches) {
            const auto &draw = arguments[batch];
            totals->meshIndices += uint64_t(draw.indexCount) * draw.instanceCount;
            totals->meshTriangles += uint64_t(draw.indexCount / 3u) * draw.instanceCount;
            if (draw.instanceCount)
                totals->savedMeshDrawCalls += draw.instanceCount - 1u;
        }
    }
    meshReadbacks.clear();
}

bool SceneRenderGraph::PrepareMeshVisibility()
{
    const bool hasMeshPass =
        std::any_of(m_pythonGraphDesc.passes.begin(), m_pythonGraphDesc.passes.end(), [](const auto &pass) {
            const auto *command = pass.PrimaryCommand();
            return command && UsesUnorderedSceneMeshBatches(*command);
        });
    // The indirect list is built from the whole World, before the GPU rejects
    // individual layers. With no camera layers it would still bind materials
    // for zero-instance draws that have no resources in this view.
    const bool usesMeshes = m_cachedCameraView.cullingMask != 0 && m_appliedPlan && m_appliedPlan->world && hasMeshPass;
    if (usesMeshes) {
        if (!m_backend->meshVisibility)
            m_backend->meshVisibility = std::make_unique<VkSceneMeshVisibility>();
        const bool frustumCulling = SceneRenderBridge::Instance().GetSceneRenderer().IsFrustumCullingEnabled();
        const bool usesMotionHistory =
            std::any_of(m_pythonMaterialPasses.begin(), m_pythonMaterialPasses.end(),
                        [](const auto &entry) { return UsesInstanceMotion(entry.second.target); });
        const auto &draws = m_appliedPlan->world->DrawCalls().drawCalls;
        const bool ready = m_backend->vkCore->PrepareMeshVisibility(*m_backend->meshVisibility, draws,
                                                                    m_cachedCameraView, m_motionHistory, frustumCulling,
                                                                    m_appliedPlan->world.get(), usesMotionHistory);
        m_backend->meshVisibility->drawOwner = draws.empty() ? nullptr : m_appliedPlan->world;
        if (!ready)
            return false;
    } else if (m_backend->meshVisibility) {
        ReleaseMeshVisibilitySource();
        if (hasMeshPass && m_backend->meshVisibility->imports[0].IsValid()) {
            static const std::vector<DrawCall> s_emptyDraws;
            if (!m_backend->vkCore->PrepareMeshVisibility(*m_backend->meshVisibility, s_emptyDraws, m_cachedCameraView,
                                                          m_motionHistory, false, nullptr, false))
                return false;
        } else {
            m_backend->meshVisibility->active = nullptr;
        }
    }

    if (!m_backend->meshVisibility)
        return true;
    auto &meshes = *m_backend->meshVisibility;
    if (bool(meshes.active) != meshes.imports[0].IsValid())
        m_needsRebuild = true;
    if (meshes.active && meshes.active->PoseInputs().size() != meshes.poseImports.size())
        m_needsRebuild = true;
    if (m_needsRebuild || !m_graphBuilt || !meshes.active)
        return true;

    std::vector<vk::VulkanGraphBindings::ImportedBufferBinding> bindings;
    const auto &poseInputs = meshes.active->PoseInputs();
    bindings.reserve(meshes.imports.size() + poseInputs.size());
    for (uint32_t slot = 0; slot < meshes.imports.size(); ++slot) {
        const auto buffer = static_cast<visibility::Buffer>(slot);
        const auto handle = meshes.active->GetBuffer(buffer);
        if (meshes.bindings[slot] != handle) {
            // DeclareMeshVisibility imports both host-written inputs and graph-local
            // scratch buffers with initial queue ownership QueueRole::Count.
            bindings.push_back({meshes.imports[slot], handle, rhi::QueueRole::Count, true});
        }
    }
    for (size_t index = 0; index < poseInputs.size(); ++index) {
        const auto &pose = poseInputs[index];
        const auto &current = meshes.poseImports[index];
        const auto writer = pose->GetAllocation()->GetLastWriterQueue();
        if (current.source != pose->GetBuffer() || current.writer != writer)
            bindings.push_back({current.resource, pose->GetBuffer(), writer, false});
    }
    if (!bindings.empty()) {
        if (!m_backend->graphBindings->RebindImportedBuffers(bindings))
            m_needsRebuild = true;
        else {
            for (uint32_t slot = 0; slot < meshes.imports.size(); ++slot)
                meshes.bindings[slot] = meshes.active->GetBuffer(static_cast<visibility::Buffer>(slot));
            for (size_t index = 0; index < poseInputs.size(); ++index) {
                meshes.poseImports[index].source = poseInputs[index]->GetBuffer();
                meshes.poseImports[index].writer = poseInputs[index]->GetAllocation()->GetLastWriterQueue();
            }
        }
    }
    return true;
}

void SceneRenderGraph::ReleaseMeshVisibilitySource() noexcept
{
    if (m_backend->meshVisibility)
        m_backend->meshVisibility->drawOwner.reset();
}

void SceneRenderGraph::DeclareMeshVisibility()
{
    if (!m_backend->meshVisibility)
        return;
    using namespace visibility;
    auto &meshes = *m_backend->meshVisibility;
    meshes.imports = {};
    meshes.bindings = {};
    meshes.poseImports.clear();
    meshes.drawResources = {};
    if (!meshes.active)
        return;
    auto &graph = *m_backend->graphBindings;
    auto &program = m_backend->viewGraph.PreparedProgram();

    constexpr const char *names[]{
        "MeshVisibility/View",          "MeshVisibility/Candidates",    "MeshVisibility/Batches",
        "MeshVisibility/Tiles",         "MeshVisibility/Ranks",         "MeshVisibility/TileVisibility",
        "MeshVisibility/Visible",       "MeshVisibility/Arguments",     "MeshVisibility/PoseRanges",
        "MeshVisibility/PoseBounds",    "MeshVisibility/InstanceSeeds", "MeshVisibility/InstanceModels",
        "MeshVisibility/InstanceSkins", "MeshVisibility/InstanceAux"};
    auto &buffers = meshes.imports;
    for (uint32_t slot = 0; slot < buffers.size(); ++slot) {
        const auto buffer = static_cast<visibility::Buffer>(slot);
        meshes.bindings[slot] = meshes.active->GetBuffer(buffer);
        if (!meshes.bindings[slot].IsValid())
            continue;
        buffers[slot] =
            graph.ImportBuffer(names[slot], meshes.bindings[slot], meshes.active->GetBufferSize(buffer), true);
        if (IsHostInput(buffer))
            graph.SetResourceInitialState(buffers[slot], rhi::TextureLayout::Undefined, rhi::Access::HostWrite,
                                          rhi::PipelineStage::Host);
    }
    std::vector<GraphResourceHandle> poseResources;
    poseResources.reserve(meshes.active->PoseInputs().size());
    for (const auto &pose : meshes.active->PoseInputs()) {
        const auto writer = pose->GetAllocation()->GetLastWriterQueue();
        const auto input = graph.ImportBuffer("MeshVisibility/PoseBounds", pose->GetBuffer(), pose->GetByteSize());
        graph.SetResourceInitialState(input, rhi::TextureLayout::Undefined, rhi::Access::MemoryWrite,
                                      rhi::PipelineStage::AllCommands, writer);
        poseResources.push_back(input);
        meshes.poseImports.push_back({input, pose->GetBuffer(), writer, false});
    }

    meshes.drawResources = buffers;
    visibility::DeclareBuild(
        program, meshes.drawResources, poseResources,
        [&](const char *name) {
            return graph
                .AddComputePass(name,
                                [](auto &builder) {
                                    builder.SetQueueRole(rhi::QueueRole::Graphics);
                                    return vk::PassExecuteCallback{};
                                })
                .id;
        },
        [this](const void *) { return m_backend->meshVisibility->active; },
        [](const void *adapter, uint64_t bytes) {
            static_cast<const vk::RenderContext *>(adapter)->RecordSceneMeshUpload(bytes);
        });
}

} // namespace infernux
