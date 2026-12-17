// Jolt types hidden behind opaque headers — no Jolt include needed
#include "SceneManager.h"
#include "SceneManagerInternal.h"
#include "Collider.h"
#include "GameObject.h"
#include "Light.h"
#include "MeshCollider.h"
#include "MeshRenderer.h"
#include "Rigidbody.h"
#include "SkeletonInstance.h"
#include "SkinnedMeshRenderer.h"
#include "Transform.h"
#include "TransformECSStore.h"
#include "physics/PhysicsDomain.h"
#include "physics/PhysicsECSStore.h"
#include "physics/PhysicsWorld.h"
#include <algorithm>
#include <core/log/InxLog.h>
#include <core/threading/FrameWorkOwner.h>
#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
#include <function/audio/AudioEngine.h>
#endif
#include <function/resources/AssetDependencyGraph.h>
#include <limits>
#include <optional>
#include <platform/input/InputManager.h>

namespace infernux
{

void SceneManager::RestoreResidentComponentRegistries(Scene *sceneBeingRebuilt)
{
    const WorldExecutionScope worldScope(sceneBeingRebuilt ? sceneBeingRebuilt->GetRuntimeWorld() : nullptr);
    auto &world = CurrentWorld();
    auto restore = [this](Scene *scene) {
        if (!scene)
            return;
        for (GameObject *object : scene->GetAllObjects()) {
            if (!object || !object->IsActiveInHierarchy())
                continue;
            for (MeshRenderer *renderer : object->GetComponents<MeshRenderer>()) {
                if (renderer && renderer->IsEnabled())
                    RegisterMeshRenderer(renderer);
            }
            for (Light *light : object->GetComponents<Light>()) {
                if (light && light->IsEnabled())
                    RegisterLight(light);
            }
        }
    };
    for (const auto &scene : world.scenes.loaded)
        if (scene && scene.get() != sceneBeingRebuilt)
            restore(scene.get());
    restore(world.scenes.persistent.get());
}

// ============================================================================
// Component registries
// ============================================================================

void SceneManager::ClearComponentRegistries(Scene *sceneBeingRebuilt)
{
    if (sceneBeingRebuilt && !sceneBeingRebuilt->GetRuntimeWorld())
        return;
    const WorldExecutionScope worldScope(sceneBeingRebuilt ? sceneBeingRebuilt->GetRuntimeWorld() : nullptr);
    // Renderer-facing registries: MeshRenderer/Light keep raw component
    // pointers, so we must drop them before the owning GameObjects die during
    // a Scene::DeserializeDocument() commit (see the Scene Rebuild Contract).
    CurrentWorld().render.activeMeshRenderers.clear();
    CurrentWorld().render.activeMeshRendererSet.clear();
    CurrentWorld().render.pendingSkinPoseHistoryCommits.clear();
    CurrentWorld().render.activeLights.clear();
    ++CurrentWorld().render.meshRendererVersion;

    // Physics queues belong to individual actors across all resident Worlds.
    // Collider/actor handles include their generation, and body destruction
    // cancels its own pending broadphase commands. Clearing those queues here
    // would discard live Worlds' creation, enabled-state and transform edits.

    // Scene document replacement clears process-wide registries. Re-publish
    // every other loaded Scene plus the runtime-persistent Scene; the caller
    // publishes the rebuilt Scene after its transaction commits.
    RestoreResidentComponentRegistries(sceneBeingRebuilt);
}

// ========================================================================
// MeshRenderer component registry
// ========================================================================

void SceneManager::ReserveRendererCapacity(size_t count)
{
    CurrentWorld().render.activeMeshRenderers.reserve(CurrentWorld().render.activeMeshRenderers.size() + count);
    CurrentWorld().render.activeMeshRendererSet.reserve(CurrentWorld().render.activeMeshRendererSet.size() + count);
}

void SceneManager::BeginRendererRegistryTransaction()
{
    ++CurrentWorld().render.rendererRegistryTransactionDepth;
}

void SceneManager::EndRendererRegistryTransaction()
{
    if (CurrentWorld().render.rendererRegistryTransactionDepth == 0)
        throw std::logic_error("renderer registry transaction underflow");
    --CurrentWorld().render.rendererRegistryTransactionDepth;
    if (CurrentWorld().render.rendererRegistryTransactionDepth == 0 &&
        CurrentWorld().render.rendererRegistryTransactionDirty) {
        CurrentWorld().render.rendererRegistryTransactionDirty = false;
        ++CurrentWorld().render.meshRendererVersion;
    }
}

namespace
{
void MarkRendererRegistryChanged(uint32_t transactionDepth, bool &transactionDirty, uint64_t &version)
{
    if (transactionDepth != 0)
        transactionDirty = true;
    else
        ++version;
}
} // namespace

void SceneManager::RegisterMeshRenderer(MeshRenderer *renderer)
{
    auto *ownerScene = renderer && renderer->GetGameObject() ? renderer->GetGameObject()->GetScene() : nullptr;
    if (!ownerScene || !ownerScene->GetRuntimeWorld())
        return;
    const WorldExecutionScope ownerScope(ownerScene->GetRuntimeWorld());
    if (!renderer)
        return;
    if (CurrentWorld().render.activeMeshRendererSet.insert(renderer).second) {
        CurrentWorld().render.activeMeshRenderers.push_back(renderer);
        if (auto *skinned = dynamic_cast<SkinnedMeshRenderer *>(renderer))
            QueueSkinPoseHistoryCommit(skinned);
        MarkRendererRegistryChanged(CurrentWorld().render.rendererRegistryTransactionDepth,
                                    CurrentWorld().render.rendererRegistryTransactionDirty,
                                    CurrentWorld().render.meshRendererVersion);
    }
}

void SceneManager::UnregisterMeshRenderer(MeshRenderer *renderer)
{
    auto *ownerScene = renderer && renderer->GetGameObject() ? renderer->GetGameObject()->GetScene() : nullptr;
    if (!ownerScene || !ownerScene->GetRuntimeWorld())
        return;
    const WorldExecutionScope ownerScope(ownerScene->GetRuntimeWorld());
    CurrentWorld().render.pendingSkinPoseHistoryCommits.erase(renderer);
    if (!CurrentWorld().render.activeMeshRendererSet.erase(renderer))
        return;
    MarkRendererRegistryChanged(CurrentWorld().render.rendererRegistryTransactionDepth,
                                CurrentWorld().render.rendererRegistryTransactionDirty,
                                CurrentWorld().render.meshRendererVersion);
    // Swap-and-pop for O(1) removal from vector
    for (size_t i = 0; i < CurrentWorld().render.activeMeshRenderers.size(); ++i) {
        if (CurrentWorld().render.activeMeshRenderers[i] == renderer) {
            CurrentWorld().render.activeMeshRenderers[i] = CurrentWorld().render.activeMeshRenderers.back();
            CurrentWorld().render.activeMeshRenderers.pop_back();
            return;
        }
    }
}

void SceneManager::NotifyMeshRendererChanged(MeshRenderer *renderer)
{
    auto *ownerScene = renderer && renderer->GetGameObject() ? renderer->GetGameObject()->GetScene() : nullptr;
    if (!ownerScene || !ownerScene->GetRuntimeWorld())
        return;
    const WorldExecutionScope ownerScope(ownerScene->GetRuntimeWorld());
    if (!renderer)
        return;
    if (CurrentWorld().render.activeMeshRendererSet.find(renderer) != CurrentWorld().render.activeMeshRendererSet.end())
        MarkRendererRegistryChanged(CurrentWorld().render.rendererRegistryTransactionDepth,
                                    CurrentWorld().render.rendererRegistryTransactionDirty,
                                    CurrentWorld().render.meshRendererVersion);
}

void SceneManager::NotifyMeshRendererContentChanged(MeshRenderer *renderer)
{
    auto *ownerScene = renderer && renderer->GetGameObject() ? renderer->GetGameObject()->GetScene() : nullptr;
    if (!ownerScene || !ownerScene->GetRuntimeWorld())
        return;
    const WorldExecutionScope ownerScope(ownerScene->GetRuntimeWorld());
    if (!renderer ||
        CurrentWorld().render.activeMeshRendererSet.find(renderer) == CurrentWorld().render.activeMeshRendererSet.end())
        return;
    RequestPausedAuthorPresentation();
    ++CurrentWorld().render.renderContentRevision;
    if (CurrentWorld().render.renderContentRevision == 0)
        CurrentWorld().render.renderContentRevision = 1;
    ++CurrentWorld().render.renderMeshMaterialRevision;
    if (CurrentWorld().render.renderMeshMaterialRevision == 0)
        CurrentWorld().render.renderMeshMaterialRevision = 1;
}

void SceneManager::NotifyMeshRendererParameterChanged(MeshRenderer *renderer)
{
    auto *ownerScene = renderer && renderer->GetGameObject() ? renderer->GetGameObject()->GetScene() : nullptr;
    if (!ownerScene || !ownerScene->GetRuntimeWorld())
        return;
    const WorldExecutionScope ownerScope(ownerScene->GetRuntimeWorld());
    if (!renderer ||
        CurrentWorld().render.activeMeshRendererSet.find(renderer) == CurrentWorld().render.activeMeshRendererSet.end())
        return;
    RequestPausedAuthorPresentation();
    ++CurrentWorld().render.renderContentRevision;
    if (CurrentWorld().render.renderContentRevision == 0)
        CurrentWorld().render.renderContentRevision = 1;
}

void SceneManager::QueueSkinPoseHistoryCommit(SkinnedMeshRenderer *renderer)
{
    auto *ownerScene = renderer && renderer->GetGameObject() ? renderer->GetGameObject()->GetScene() : nullptr;
    if (!ownerScene || !ownerScene->GetRuntimeWorld())
        return;
    const WorldExecutionScope ownerScope(ownerScene->GetRuntimeWorld());
    if (renderer &&
        CurrentWorld().render.activeMeshRendererSet.find(renderer) != CurrentWorld().render.activeMeshRendererSet.end())
        CurrentWorld().render.pendingSkinPoseHistoryCommits.emplace(renderer, renderer);
}

void SceneManager::RegisterSkeletonBone(Transform *bone, SkeletonInstance *skeleton)
{
    auto *ownerScene = bone && bone->GetGameObject() ? bone->GetGameObject()->GetScene() : nullptr;
    if (!ownerScene || !ownerScene->GetRuntimeWorld())
        return;
    const WorldExecutionScope ownerScope(ownerScene->GetRuntimeWorld());
    CurrentWorld().render.skeletonBoneOwners[bone] = skeleton;
}

void SceneManager::ForgetSkeletonBone(Transform *bone)
{
    auto *ownerScene = bone && bone->GetGameObject() ? bone->GetGameObject()->GetScene() : nullptr;
    if (!ownerScene || !ownerScene->GetRuntimeWorld())
        return;
    const WorldExecutionScope ownerScope(ownerScene->GetRuntimeWorld());
    if (const auto found = CurrentWorld().render.skeletonBoneOwners.find(bone);
        found != CurrentWorld().render.skeletonBoneOwners.end()) {
        auto *skeleton = found->second;
        CurrentWorld().render.skeletonBoneOwners.erase(found);
        skeleton->MarkPoseDirty();
    }
}

void SceneManager::InvalidatePhysicsSkeletonPoses()
{
    auto &physics = PhysicsECSStore::Instance();
    if (physics.GetAliveRigidbodyCount(CurrentWorld()) == 0 || CurrentWorld().render.skeletonBoneOwners.empty())
        return;
    const auto physicalRoot = [&](GameObject *object) {
        for (; object; object = object->GetParent()) {
            const auto handle = physics.FindActor(object);
            if (!physics.IsValid(handle))
                continue;
            const auto &actor = physics.GetActor(handle);
            if (actor.rigidbody && actor.rigidbody->IsEnabled() && !actor.sceneSuspended && actor.bodyId != UINT32_MAX)
                return actor.bodyId;
        }
        return UINT32_MAX;
    };
    // A palette needs refresh when a bone has an independently moving physical
    // ancestor. A common rigid root cancels from root-space bone matrices.
    for (const auto &[bone, skeleton] : CurrentWorld().render.skeletonBoneOwners) {
        if (!skeleton || !skeleton->HasSubtreeRigidbody())
            continue;
        const auto body = physicalRoot(bone->GetGameObject());
        if (body != UINT32_MAX && body != physicalRoot(skeleton->GetGameObject()))
            skeleton->MarkPoseDirty();
    }
}

void SceneManager::NotifySkeletonBoneChanged(Transform *bone)
{
    auto *ownerScene = bone && bone->GetGameObject() ? bone->GetGameObject()->GetScene() : nullptr;
    auto *world = ownerScene ? ownerScene->GetRuntimeWorld() : nullptr;
    if (!world)
        return;
    auto &owners = world->render.skeletonBoneOwners;
    if (const auto found = owners.find(bone); found != owners.end())
        found->second->MarkPoseDirty();
}

void SceneManager::ReleaseSkeletonBones(SkeletonInstance *skeleton, const std::vector<Transform *> &bones)
{
    auto *ownerScene = skeleton && skeleton->GetGameObject() ? skeleton->GetGameObject()->GetScene() : nullptr;
    if (!ownerScene || !ownerScene->GetRuntimeWorld())
        return;
    const WorldExecutionScope ownerScope(ownerScene->GetRuntimeWorld());
    for (auto *bone : bones)
        if (const auto found = CurrentWorld().render.skeletonBoneOwners.find(bone);
            found != CurrentWorld().render.skeletonBoneOwners.end() && found->second == skeleton)
            CurrentWorld().render.skeletonBoneOwners.erase(found);
    CurrentWorld().render.pendingSkeletonPoses.erase(std::remove(CurrentWorld().render.pendingSkeletonPoses.begin(),
                                                                 CurrentWorld().render.pendingSkeletonPoses.end(),
                                                                 skeleton),
                                                     CurrentWorld().render.pendingSkeletonPoses.end());
}

void SceneManager::QueueSkeletonPose(SkeletonInstance *skeleton)
{
    auto *ownerScene = skeleton && skeleton->GetGameObject() ? skeleton->GetGameObject()->GetScene() : nullptr;
    if (!ownerScene || !ownerScene->GetRuntimeWorld())
        return;
    const WorldExecutionScope ownerScope(ownerScene->GetRuntimeWorld());
    CurrentWorld().render.pendingSkeletonPoses.push_back(skeleton);
}

namespace
{
void AppendActivePresentationTransform(std::vector<Transform *> &result, const Component *component)
{
    if (component && component->IsEnabled() && component->GetGameObject() &&
        component->GetGameObject()->IsActiveInHierarchy())
        result.push_back(component->GetGameObject()->GetTransform());
}
} // namespace

void SceneManager::CollectPresentationViewTransforms(std::vector<Transform *> &result) const
{
    const auto &world = CurrentWorld();
    Camera *editor = nullptr;
#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
    editor = m_editorCamera.GetCamera();
#endif
    if (world.scenes.active)
        for (auto *camera : world.scenes.active->GetActiveGameCameras(editor))
            AppendActivePresentationTransform(result, camera);
    for (auto *light : world.render.activeLights)
        AppendActivePresentationTransform(result, light);
}

void SceneManager::CollectPresentationWorldTransforms(std::vector<Transform *> &result) const
{
    CollectPresentationViewTransforms(result);
    const auto &world = CurrentWorld();
    for (auto *renderer : world.render.activeMeshRenderers) {
        if (!renderer || !renderer->IsEnabled() || !renderer->GetGameObject()->IsActiveInHierarchy())
            continue;
        if (!renderer->GetPoseBuffer() || renderer->RequiresCpuPoseForGeometry()) {
            AppendActivePresentationTransform(result, renderer);
            if (const auto *skinned = dynamic_cast<const SkinnedMeshRenderer *>(renderer))
                AppendActivePresentationTransform(result, skinned->GetSkeletonInstance());
        }
    }
}

void SceneManager::CollectPendingSkeletonTransforms(std::vector<Transform *> &local) const
{
    // Rebinding a dirty skeleton can replace its entry in the owner's queue.
    const auto pending = CurrentWorld().render.pendingSkeletonPoses;
    for (const auto *skeleton : pending) {
        const auto bones = skeleton->GetPresentationPoseDependencies();
        local.insert(local.end(), bones.begin(), bones.end());
    }
}

void SceneManager::PublishSkeletonPoses()
{
    while (!CurrentWorld().render.pendingSkeletonPoses.empty()) {
        auto *skeleton = CurrentWorld().render.pendingSkeletonPoses.back();
        CurrentWorld().render.pendingSkeletonPoses.pop_back();
        try {
            skeleton->PublishRenderPoses();
        } catch (const PhysicsPresentationPosePending &) {
            CurrentWorld().render.pendingSkeletonPoses.push_back(skeleton);
            throw;
        }
    }
}

void SceneManager::CommitSkinPoseHistories()
{
    // Unregistration removes queued entries before component destruction.
    // Static scenes take the empty path without scanning all mesh renderers.
    for (const auto &[identity, renderer] : CurrentWorld().render.pendingSkinPoseHistoryCommits)
        renderer->CommitRuntimeSkinPoseHistory();
    CurrentWorld().render.pendingSkinPoseHistoryCommits.clear();
}

void SceneManager::NotifyMeshRendererGeometryChanged(MeshRenderer *renderer)
{
    auto *ownerScene = renderer && renderer->GetGameObject() ? renderer->GetGameObject()->GetScene() : nullptr;
    if (!ownerScene || !ownerScene->GetRuntimeWorld())
        return;
    const WorldExecutionScope ownerScope(ownerScene->GetRuntimeWorld());
    if (!renderer ||
        CurrentWorld().render.activeMeshRendererSet.find(renderer) == CurrentWorld().render.activeMeshRendererSet.end())
        return;
    RequestPausedAuthorPresentation();
    ++CurrentWorld().render.renderContentRevision;
    if (CurrentWorld().render.renderContentRevision == 0)
        CurrentWorld().render.renderContentRevision = 1;
    ++CurrentWorld().render.renderMeshMaterialRevision;
    if (CurrentWorld().render.renderMeshMaterialRevision == 0)
        CurrentWorld().render.renderMeshMaterialRevision = 1;
    // Camera visibility caches use this revision for every bounds-affecting
    // change, including procedural geometry that moves in world space.
    ++CurrentWorld().render.renderTransformRevision;
    if (CurrentWorld().render.renderTransformRevision == 0)
        CurrentWorld().render.renderTransformRevision = 1;
}

// ========================================================================
// Light component registry
// ========================================================================

void SceneManager::RegisterLight(Light *light)
{
    auto *ownerScene = light && light->GetGameObject() ? light->GetGameObject()->GetScene() : nullptr;
    if (!ownerScene || !ownerScene->GetRuntimeWorld())
        return;
    const WorldExecutionScope ownerScope(ownerScene->GetRuntimeWorld());
    if (!light)
        return;
    for (auto *l : CurrentWorld().render.activeLights) {
        if (l == light)
            return;
    }
    CurrentWorld().render.activeLights.push_back(light);
}

void SceneManager::UnregisterLight(Light *light)
{
    auto *ownerScene = light && light->GetGameObject() ? light->GetGameObject()->GetScene() : nullptr;
    if (!ownerScene || !ownerScene->GetRuntimeWorld())
        return;
    const WorldExecutionScope ownerScope(ownerScene->GetRuntimeWorld());
    for (size_t i = 0; i < CurrentWorld().render.activeLights.size(); ++i) {
        if (CurrentWorld().render.activeLights[i] == light) {
            CurrentWorld().render.activeLights[i] = CurrentWorld().render.activeLights.back();
            CurrentWorld().render.activeLights.pop_back();
            return;
        }
    }
}

} // namespace infernux
