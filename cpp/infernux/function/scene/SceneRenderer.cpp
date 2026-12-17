#include "SceneRenderer.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace infernux
{

namespace
{
enum class FrustumAABBRelation : uint8_t
{
    Outside,
    Intersecting,
    Inside,
};

FrustumAABBRelation ClassifyAABB(const Frustum &frustum, const AABB &bounds)
{
    bool fullyInside = true;
    for (int planeIndex = 0; planeIndex < Frustum::PlaneIndex::Count; ++planeIndex) {
        const Plane &plane = frustum.GetPlane(static_cast<Frustum::PlaneIndex>(planeIndex));
        glm::vec3 positive;
        glm::vec3 negative;
        positive.x = plane.normal.x >= 0.0f ? bounds.max.x : bounds.min.x;
        positive.y = plane.normal.y >= 0.0f ? bounds.max.y : bounds.min.y;
        positive.z = plane.normal.z >= 0.0f ? bounds.max.z : bounds.min.z;
        negative.x = plane.normal.x >= 0.0f ? bounds.min.x : bounds.max.x;
        negative.y = plane.normal.y >= 0.0f ? bounds.min.y : bounds.max.y;
        negative.z = plane.normal.z >= 0.0f ? bounds.min.z : bounds.max.z;
        if (plane.DistanceToPoint(positive) < 0.0f)
            return FrustumAABBRelation::Outside;
        if (plane.DistanceToPoint(negative) < 0.0f)
            fullyInside = false;
    }
    return fullyInside ? FrustumAABBRelation::Inside : FrustumAABBRelation::Intersecting;
}
} // namespace

void SceneRenderer::RebuildCoarseCullGroups(const RenderWorldFrame &world)
{
    if (m_coarseCullWorldId == world.WorldId() && m_coarseCullStructuralRevision == world.StructuralRevision() &&
        m_coarseCullTransformRevision == world.TransformRevision() &&
        m_coarseCullContentRevision == world.ContentRevision())
        return;

    constexpr size_t kProxiesPerGroup = 64;
    const auto &proxies = world.Proxies();
    m_coarseCullGroups.clear();
    m_coarseCullGroups.reserve((proxies.size() + kProxiesPerGroup - 1) / kProxiesPerGroup);
    for (size_t start = 0; start < proxies.size(); start += kProxiesPerGroup) {
        const size_t end = std::min(start + kProxiesPerGroup, proxies.size());
        CoarseCullGroup group;
        group.proxyStart = start;
        group.proxyCount = end - start;
        group.worldBounds = proxies[start].frame.worldBounds;
        for (size_t index = start; index < end; ++index) {
            const RenderProxy &proxy = proxies[index];
            group.layerMask |= proxy.structural.layerMask;
            group.devicePoses |= proxy.frame.devicePose.HasValue();
            group.worldBounds.min = glm::min(group.worldBounds.min, proxy.frame.worldBounds.min);
            group.worldBounds.max = glm::max(group.worldBounds.max, proxy.frame.worldBounds.max);
        }
        m_coarseCullGroups.push_back(group);
    }
    m_coarseCullWorldId = world.WorldId();
    m_coarseCullStructuralRevision = world.StructuralRevision();
    m_coarseCullTransformRevision = world.TransformRevision();
    m_coarseCullContentRevision = world.ContentRevision();
}

const DrawCallResult &SceneRenderer::BuildDrawCalls()
{
#if INFERNUX_FRAME_PROFILE
    using Clock = std::chrono::high_resolution_clock;
    const auto buildStart = Clock::now();
#endif
    m_buildOwner = m_renderWorld.Acquire();
    static const DrawCallResult empty;
    const DrawCallResult &result = m_buildOwner ? m_buildOwner->DrawCalls() : empty;
#if INFERNUX_FRAME_PROFILE
    m_profileSnapshot.buildMs += std::chrono::duration<double, std::milli>(Clock::now() - buildStart).count();
    m_profileSnapshot.buildCalls += 1.0;
    m_profileSnapshot.drawCalls += static_cast<double>(result.drawCalls.size());
#endif
    return result;
}

CameraDrawCallResult SceneRenderer::CullAndBuildForView(const RenderViewData &view,
                                                        std::shared_ptr<const RenderWorldFrame> world,
                                                        bool includeShadowDrawCalls)
{
    const auto *published = world ? world->FindView(view.cameraId) : nullptr;
    if (!published || world->WorldId() != view.worldId || published->worldId != view.worldId)
        throw std::invalid_argument("Render view requires its published World owner");
    m_renderWorld.SelectPublication(std::move(world));
    return BuildDrawCallsForCamera(view, includeShadowDrawCalls);
}

CameraDrawCallResult SceneRenderer::BuildDrawCallsForCamera(const RenderViewData &camera, bool includeShadowDrawCalls)
{
#if INFERNUX_FRAME_PROFILE
    using Clock = std::chrono::high_resolution_clock;
    const auto buildStart = Clock::now();
#endif
    CameraDrawCallResult result;
    result.worldOwner = m_renderWorld.Acquire();
    if (!camera.valid || !result.worldOwner || result.worldOwner->Proxies().empty())
        return result;

    const auto &renderables = result.worldOwner->Proxies();
    const DrawCallResult &cachedResult = result.worldOwner->DrawCalls();
    if (cachedResult.drawCalls.empty())
        return result;

    // Camera visibility does not determine shadow visibility. Offscreen and
    // camera-masked geometry can cast into visible receivers. The shadow
    // renderer filters this scene-owned list by each light's mask and frustum.
    if (includeShadowDrawCalls) {
        result.shadowDrawCallsRef = &cachedResult.drawCalls;
        if (m_shadowListRevision == 0 || m_shadowWorldId != result.worldOwner->WorldId() ||
            m_shadowStructuralRevision != result.worldOwner->StructuralRevision() ||
            m_shadowTransformRevision != result.worldOwner->TransformRevision() ||
            m_shadowContentRevision != result.worldOwner->ContentRevision() ||
            m_shadowPoseRevision != result.worldOwner->PoseRevision()) {
            m_shadowWorldId = result.worldOwner->WorldId();
            m_shadowStructuralRevision = result.worldOwner->StructuralRevision();
            m_shadowTransformRevision = result.worldOwner->TransformRevision();
            m_shadowContentRevision = result.worldOwner->ContentRevision();
            m_shadowPoseRevision = result.worldOwner->PoseRevision();
            m_shadowListRevision = m_nextCameraCullRevision++;
            if (m_nextCameraCullRevision == 0)
                m_nextCameraCullRevision = 1;
        }
        result.shadowListRevision = m_shadowListRevision;
    }

    const uint64_t cacheKey = camera.cameraId != 0 ? camera.cameraId : 1;
    auto &cacheRing = m_cameraCullCaches[cacheKey];
    if (!cacheRing.latest) {
        cacheRing.latest = std::make_shared<CameraCullCache>();
        cacheRing.pool[0] = cacheRing.latest;
    }
    std::shared_ptr<CameraCullCache> cacheOwner = cacheRing.latest;
    CameraCullCache *cameraCache = cacheOwner.get();
    auto assignDrawCallFast = [](DrawCall &dst, const DrawCall &src, bool frustumVisible) {
        dst.indexStart = src.indexStart;
        dst.indexCount = src.indexCount;
        dst.vertexStart = src.vertexStart;
        dst.worldMatrix = src.worldMatrix;
        if (dst.devicePose.value.get() != src.devicePose.value.get())
            dst.devicePose.value = src.devicePose.value;
        dst.devicePose.element = src.devicePose.element;
        dst.devicePose.continuity = src.devicePose.continuity;
        if (dst.material.get() != src.material.get())
            dst.material = src.material;
        if (dst.parameterBlock.get() != src.parameterBlock.get())
            dst.parameterBlock = src.parameterBlock;
        dst.materialSlot = src.materialSlot;
        dst.objectId = src.objectId;
        dst.pickingObjectId = src.pickingObjectId;
        dst.layerMask = src.layerMask;
        dst.surfaceId = src.surfaceId;
        dst.identity = src.identity;
        dst.frustumVisible = frustumVisible;
        dst.castsShadows = src.castsShadows;
        dst.receivesShadows = src.receivesShadows;
        dst.isStatic = src.isStatic;
        dst.isLineGeometry = src.isLineGeometry;
        dst.worldBounds = src.worldBounds;
        dst.meshVertices = src.meshVertices;
        dst.meshIndices = src.meshIndices;
        dst.meshIndexFormat = src.meshIndexFormat;
        if (dst.meshDataOwner.get() != src.meshDataOwner.get())
            dst.meshDataOwner = src.meshDataOwner;
        if (dst.meshVertexBuffer.get() != src.meshVertexBuffer.get())
            dst.meshVertexBuffer = src.meshVertexBuffer;
        if (dst.meshAssetGuid != src.meshAssetGuid)
            dst.meshAssetGuid = src.meshAssetGuid;
        dst.meshRuntimeVersion = src.meshRuntimeVersion;
        dst.meshUsesDetachedStorage = src.meshUsesDetachedStorage;
        dst.meshGeometryView = src.meshGeometryView;
        if (dst.skinBoneMatrices.get() != src.skinBoneMatrices.get())
            dst.skinBoneMatrices = src.skinBoneMatrices;
        dst.skinContinuity = src.skinContinuity;
        dst.forceBufferUpdate = src.forceBufferUpdate;
        dst.allowTransparentInstancing = src.allowTransparentInstancing;
    };
    auto retainVisibleList = [&] {
        // The visible list lives in the cull cache, not in RenderWorldFrame.
        // A submitted render graph may still borrow it when its camera or
        // renderer set retires. Retain both storages through the publication's
        // existing owner, without copying DrawCalls or retaining dead caches
        // in the renderer. The cache itself only owns the plain world frame.
        using Owners = std::pair<std::shared_ptr<const RenderWorldFrame>, std::shared_ptr<CameraCullCache>>;
        auto owners = std::make_shared<Owners>(result.worldOwner, cacheOwner);
        result.worldOwner = std::shared_ptr<const RenderWorldFrame>(std::move(owners), result.worldOwner.get());
    };
    const bool worldMatches = cameraCache->worldId == result.worldOwner->WorldId();
    const bool structuralMatches = cameraCache->structuralRevision == result.worldOwner->StructuralRevision();
    const bool transformMatches = cameraCache->transformRevision == result.worldOwner->TransformRevision();
    const bool contentMatches = cameraCache->contentRevision == result.worldOwner->ContentRevision() &&
                                cameraCache->poseRevision == result.worldOwner->PoseRevision();
    const bool maskMatches = cameraCache->cullingMask == camera.cullingMask;
    const bool frustumMatches = cameraCache->frustumCulling == m_frustumCulling;
    const bool viewProjectionMatches =
        std::memcmp(&cameraCache->viewProjection, &camera.viewProjection, sizeof(glm::mat4)) == 0;
    const bool cacheHit =
        worldMatches && structuralMatches && transformMatches && maskMatches && frustumMatches && viewProjectionMatches;
#if INFERNUX_FRAME_PROFILE
    if (cacheHit) {
        m_profileSnapshot.cameraCacheHits += 1.0;
    } else {
        m_profileSnapshot.cameraCacheMisses += 1.0;
        m_profileSnapshot.cameraMissWorld += worldMatches ? 0.0 : 1.0;
        m_profileSnapshot.cameraMissStructural += structuralMatches ? 0.0 : 1.0;
        m_profileSnapshot.cameraMissTransform += transformMatches ? 0.0 : 1.0;
        m_profileSnapshot.cameraMissMask += maskMatches ? 0.0 : 1.0;
        m_profileSnapshot.cameraMissFrustum += frustumMatches ? 0.0 : 1.0;
        m_profileSnapshot.cameraMissViewProjection += viewProjectionMatches ? 0.0 : 1.0;
    }
#endif
    // Borrowed visible lists can survive into later World/Host frames. Keep
    // their storage immutable; a changed result writes a reusable pool slot.
    // Note: cacheRing.latest + cacheRing.pool[i] + local cacheOwner hold up to 3
    // internal references when no external RenderWorldFrame borrows the slot.
    const auto isExclusiveSlot = [&](const std::shared_ptr<CameraCullCache> &slot) {
        if (!slot)
            return false;
        long internalRefs = 0;
        if (slot == cacheRing.latest)
            ++internalRefs;
        if (slot == cacheOwner)
            ++internalRefs;
        for (const auto &pooled : cacheRing.pool)
            if (pooled == slot)
                ++internalRefs;
        return slot.use_count() <= internalRefs;
    };
    if ((!cacheHit || !contentMatches) && !isExclusiveSlot(cacheOwner)) {
        std::shared_ptr<CameraCullCache> next;
        for (auto &pooled : cacheRing.pool) {
            if (isExclusiveSlot(pooled)) {
                next = pooled;
                break;
            }
        }
        if (!next) {
            next = std::make_shared<CameraCullCache>();
            for (auto &pooled : cacheRing.pool) {
                if (!pooled) {
                    pooled = next;
                    break;
                }
            }
        }
        if (cacheHit) {
            const size_t srcCount = cameraCache->visibleDrawCalls.size();
            if (next->visibleDrawCalls.size() < srcCount)
                next->visibleDrawCalls.resize(srcCount);
            for (size_t i = 0; i < srcCount; ++i)
                assignDrawCallFast(next->visibleDrawCalls[i], cameraCache->visibleDrawCalls[i],
                                   cameraCache->visibleDrawCalls[i].frustumVisible);
            next->visibleDrawCalls.resize(srcCount);
            next->visibleDrawCallSourceIndices = cameraCache->visibleDrawCallSourceIndices;
            next->worldId = cameraCache->worldId;
            next->structuralRevision = cameraCache->structuralRevision;
            next->transformRevision = cameraCache->transformRevision;
            next->contentRevision = cameraCache->contentRevision;
            next->poseRevision = cameraCache->poseRevision;
            next->viewProjection = cameraCache->viewProjection;
            next->cullingMask = cameraCache->cullingMask;
            next->frustumCulling = cameraCache->frustumCulling;
            next->visibleCount = cameraCache->visibleCount;
        }
        next->usesWorldDrawCalls = cameraCache->usesWorldDrawCalls;
        next->visibleListRevision = cameraCache->visibleListRevision;
        cacheRing.latest = next;
        cacheOwner = std::move(next);
        cameraCache = cacheOwner.get();
    }
    if (cacheHit) {
        if (!contentMatches) {
            if (!cameraCache->usesWorldDrawCalls) {
                const size_t patchCount =
                    std::min(cameraCache->visibleDrawCalls.size(), cameraCache->visibleDrawCallSourceIndices.size());
                for (size_t index = 0; index < patchCount; ++index) {
                    const size_t sourceIndex = cameraCache->visibleDrawCallSourceIndices[index];
                    if (sourceIndex >= cachedResult.drawCalls.size())
                        continue;
                    DrawCall &destination = cameraCache->visibleDrawCalls[index];
                    const DrawCall &source = cachedResult.drawCalls[sourceIndex];
                    assignDrawCallFast(destination, source, destination.frustumVisible);
                }
            }
            cameraCache->contentRevision = result.worldOwner->ContentRevision();
            cameraCache->poseRevision = result.worldOwner->PoseRevision();
            cameraCache->visibleListRevision = m_nextCameraCullRevision++;
            if (m_nextCameraCullRevision == 0)
                m_nextCameraCullRevision = 1;
        }
        cameraCache->worldOwner = result.worldOwner;
        result.visibleDrawCallsRef =
            cameraCache->usesWorldDrawCalls ? &cachedResult.drawCalls : &cameraCache->visibleDrawCalls;
        if (!cameraCache->usesWorldDrawCalls)
            retainVisibleList();
        result.visibleListRevision = cameraCache->visibleListRevision;
        m_visibleCount.store(cameraCache->visibleCount, std::memory_order_relaxed);
#if INFERNUX_FRAME_PROFILE
        m_profileSnapshot.buildCameraMs += std::chrono::duration<double, std::milli>(Clock::now() - buildStart).count();
        m_profileSnapshot.buildCameraCalls += 1.0;
        m_profileSnapshot.drawCalls += static_cast<double>(result.visibleDrawCallsRef->size());
#endif
        return result;
    }

    cameraCache->visibleDrawCallSourceIndices.clear();
    const uint32_t cullingMask = camera.cullingMask;
    Frustum frustum;
    if (m_frustumCulling)
        frustum.ExtractFromMatrix(camera.viewProjection);

    const bool allLayersVisible = cullingMask == 0xFFFFFFFFu;

    // A dense static field is cheaper to submit as one conservative instance
    // batch than to compact tens of thousands of DrawCalls merely to reject a
    // few edge instances. The decision remains camera-local: every camera
    // classifies the coarse groups independently, and sparse views still take
    // the exact per-renderable path below.
    RebuildCoarseCullGroups(*result.worldOwner);
    constexpr size_t kDenseFieldMinimumProxyCount = 4096;
    constexpr size_t kDenseDevicePoseMinimumProxyCount = 1024;
    constexpr size_t kDenseFieldVisibilityPercent = 75;
    size_t coarseCandidateCount = 0;
    size_t devicePoseProxyCount = 0;
    if (m_frustumCulling && allLayersVisible && renderables.size() >= kDenseDevicePoseMinimumProxyCount) {
        for (const CoarseCullGroup &group : m_coarseCullGroups) {
            if (group.devicePoses) {
                devicePoseProxyCount += group.proxyCount;
                coarseCandidateCount += group.proxyCount;
            } else if (ClassifyAABB(frustum, group.worldBounds) != FrustumAABBRelation::Outside) {
                coarseCandidateCount += group.proxyCount;
            }
        }
    }
    const bool useConservativeFullList =
        !m_frustumCulling ||
        (allLayersVisible &&
         ((renderables.size() >= kDenseDevicePoseMinimumProxyCount && devicePoseProxyCount * 2 >= renderables.size()) ||
          (renderables.size() >= kDenseFieldMinimumProxyCount &&
           coarseCandidateCount * 100 >= renderables.size() * kDenseFieldVisibilityPercent)));
    if (useConservativeFullList) {
#if INFERNUX_FRAME_PROFILE
        m_profileSnapshot.conservativeFullListUses += 1.0;
#endif
        const bool sameWorldList = cameraCache->usesWorldDrawCalls && worldMatches && structuralMatches &&
                                   transformMatches && contentMatches && maskMatches;
        cameraCache->usesWorldDrawCalls = true;
        cameraCache->worldId = result.worldOwner->WorldId();
        cameraCache->structuralRevision = result.worldOwner->StructuralRevision();
        cameraCache->transformRevision = result.worldOwner->TransformRevision();
        cameraCache->contentRevision = result.worldOwner->ContentRevision();
        cameraCache->poseRevision = result.worldOwner->PoseRevision();
        cameraCache->viewProjection = camera.viewProjection;
        cameraCache->cullingMask = camera.cullingMask;
        cameraCache->frustumCulling = m_frustumCulling;
        cameraCache->visibleCount = renderables.size();
        if (!sameWorldList) {
            cameraCache->visibleListRevision = m_nextCameraCullRevision++;
            if (m_nextCameraCullRevision == 0)
                m_nextCameraCullRevision = 1;
        }
        cameraCache->worldOwner = result.worldOwner;
        m_visibleCount.store(renderables.size(), std::memory_order_relaxed);
        result.visibleDrawCallsRef = &cachedResult.drawCalls;
        result.visibleListRevision = cameraCache->visibleListRevision;
#if INFERNUX_FRAME_PROFILE
        m_profileSnapshot.buildCameraMs += std::chrono::duration<double, std::milli>(Clock::now() - buildStart).count();
        m_profileSnapshot.buildCameraCalls += 1.0;
        m_profileSnapshot.drawCalls += static_cast<double>(cachedResult.drawCalls.size());
#endif
        return result;
    }

    cameraCache->usesWorldDrawCalls = false;

    constexpr size_t kRenderContextAppendSlack = 32;
    const size_t previousVisibleCount = m_visibleCount.load(std::memory_order_relaxed);
    const size_t reserveTarget =
        (previousVisibleCount > 0 ? previousVisibleCount : cachedResult.drawCalls.size()) + kRenderContextAppendSlack;
    if (cameraCache->visibleDrawCalls.capacity() < reserveTarget)
        cameraCache->visibleDrawCalls.reserve(reserveTarget);
    cameraCache->visibleDrawCallSourceIndices.reserve(reserveTarget);

    size_t visibleCount = 0;
    size_t outDrawIndex = 0;
    auto appendRenderable = [&](const RenderProxy &renderable, bool testBounds) {
        const auto &cache = renderable.cache;
        if (!allLayersVisible && (cullingMask & renderable.structural.layerMask) == 0)
            return;

        // Device bounds are tested by the GPU geometry stage. CPU matrices
        // and AABBs remain authoring values and cannot reject those instances.
        const bool visible = renderable.frame.devicePose.HasValue() || !testBounds ||
                             frustum.IntersectsAABB(renderable.frame.worldBounds);
        if (!visible) {
            return;
        }

        ++visibleCount;
        const size_t drawCallEnd = std::min(cache.drawCallStart + cache.drawCallCount, cachedResult.drawCalls.size());
        if (cache.drawCallStart >= drawCallEnd)
            return;
        for (size_t drawCallIndex = cache.drawCallStart; drawCallIndex < drawCallEnd; ++drawCallIndex) {
            const DrawCall &src = cachedResult.drawCalls[drawCallIndex];
            if (outDrawIndex < cameraCache->visibleDrawCalls.size()) {
                assignDrawCallFast(cameraCache->visibleDrawCalls[outDrawIndex], src, true);
            } else {
                cameraCache->visibleDrawCalls.push_back(src);
                cameraCache->visibleDrawCalls.back().frustumVisible = true;
            }
            ++outDrawIndex;
            cameraCache->visibleDrawCallSourceIndices.push_back(drawCallIndex);
        }
    };

    for (const CoarseCullGroup &group : m_coarseCullGroups) {
        if (!allLayersVisible && (group.layerMask & cullingMask) == 0)
            continue;
        const FrustumAABBRelation relation =
            group.devicePoses ? FrustumAABBRelation::Intersecting : ClassifyAABB(frustum, group.worldBounds);
        if (relation == FrustumAABBRelation::Outside)
            continue;
        const bool testBounds = relation == FrustumAABBRelation::Intersecting;
        const size_t end = std::min(group.proxyStart + group.proxyCount, renderables.size());
        for (size_t index = group.proxyStart; index < end; ++index)
            appendRenderable(renderables[index], testBounds);
    }
    cameraCache->visibleDrawCalls.resize(outDrawIndex);
    m_visibleCount.store(visibleCount, std::memory_order_relaxed);
    cameraCache->worldId = result.worldOwner->WorldId();
    cameraCache->structuralRevision = result.worldOwner->StructuralRevision();
    cameraCache->transformRevision = result.worldOwner->TransformRevision();
    cameraCache->contentRevision = result.worldOwner->ContentRevision();
    cameraCache->poseRevision = result.worldOwner->PoseRevision();
    cameraCache->viewProjection = camera.viewProjection;
    cameraCache->cullingMask = camera.cullingMask;
    cameraCache->frustumCulling = m_frustumCulling;
    cameraCache->visibleCount = visibleCount;
    cameraCache->visibleListRevision = m_nextCameraCullRevision++;
    if (m_nextCameraCullRevision == 0)
        m_nextCameraCullRevision = 1;
    cameraCache->worldOwner = result.worldOwner;
    result.visibleDrawCallsRef = &cameraCache->visibleDrawCalls;
    retainVisibleList();
    result.visibleListRevision = cameraCache->visibleListRevision;
    if (!result.shadowDrawCallsRef && !result.shadowDrawCalls.empty())
        result.shadowListRevision = cameraCache->visibleListRevision;

#if INFERNUX_FRAME_PROFILE
    m_profileSnapshot.buildCameraMs += std::chrono::duration<double, std::milli>(Clock::now() - buildStart).count();
    m_profileSnapshot.buildCameraCalls += 1.0;
    m_profileSnapshot.drawCalls += static_cast<double>(cameraCache->visibleDrawCalls.size());
#endif
    return result;
}

} // namespace infernux
