// Jolt types hidden behind opaque headers — no Jolt include needed
#include "SceneManager.h"
#include "Collider.h"
#include "GameObject.h"
#include "Light.h"
#include "MeshCollider.h"
#include "MeshRenderer.h"
#include "Rigidbody.h"
#include "SceneManagerInternal.h"
#include "SceneRenderBridge.h"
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
bool SceneManager::IsPhysicsAuthoringWorld(const RuntimeWorld &world) const noexcept
{
    return &world == m_authoringWorld.get() && !world.simulation.isPlaying;
}

SceneManager &SceneManager::Instance()
{
    // Intentionally leaked: scene teardown is driven explicitly by
    // Infernux::Cleanup() -> Shutdown(); never by C++ static destruction,
    // whose cross-TU ordering vs the ECS stores is undefined (was the root
    // cause of the shutdown heap corruption / DLL-unload access violations).
    static SceneManager *instance = new SceneManager();
    return *instance;
}

RuntimeWorld &SceneManager::CurrentWorld() noexcept
{
    auto *world = WorldExecutionScope::Current();
    return world ? *world : m_runtimeWorlds.empty() ? *m_authoringWorld : *m_runtimeWorlds.front();
}

const RuntimeWorld &SceneManager::CurrentWorld() const noexcept
{
    auto *world = WorldExecutionScope::Current();
    return world ? *world : m_runtimeWorlds.empty() ? *m_authoringWorld : *m_runtimeWorlds.front();
}

const RuntimeWorld *SceneManager::QueryWorld() const noexcept
{
    const auto *world = WorldExecutionScope::Current();
    if (world)
        return world;
    if (!WorldQueryScope::AllowsDefaultWorld())
        return nullptr;
    return m_runtimeWorlds.empty() ? m_authoringWorld.get() : m_runtimeWorlds.front().get();
}

uint64_t SceneManager::GetCurrentRuntimeWorldId() const noexcept
{
    const auto *world = QueryWorld();
    return world ? world->id : 0;
}

SceneManager::SceneManager()
    : m_ownerThread(std::this_thread::get_id()), m_authoringWorld(std::make_unique<RuntimeWorld>())
{
    m_authoringWorld->random = Random::ToolStorage();
    WorldStoreBundle::PublishSceneManager(this);
    InstallTransformObserver(*m_authoringWorld);
    RefreshThreadDefaultRandomStorage();

#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
    const WorldExecutionScope authorScope(m_authoringWorld.get());
    // Create editor camera
    m_editorCameraObject = std::make_unique<GameObject>("Editor Camera");
    m_editorCameraComponent = m_editorCameraObject->AddComponent<Camera>();
    m_editorCamera.SetCamera(m_editorCameraComponent);
    m_editorCamera.Reset(); // Set default position
#endif
}

void SceneManager::InstallTransformObserver(RuntimeWorld &targetWorld)
{
    targetWorld.stores.transforms->SetInvalidationObserver([this](Transform *transform, const Transform *physicsSource,
                                                                  const Transform *authoredSource,
                                                                  bool rotationAuthored) {
        auto *gameObject = transform ? transform->GetGameObject() : nullptr;
        if (!gameObject)
            return;
        Scene *scene = gameObject->GetScene();
        auto *world = scene ? scene->GetRuntimeWorld() : nullptr;
        auto &physicsStore = world ? *world->stores.physics : PhysicsECSStore::Instance();
        if (physicsSource || authoredSource)
            physicsStore.MarkGameObjectDirty(gameObject, physicsSource, authoredSource, rotationAuthored);
        if (!world)
            return;
        const bool onOwnerThread = IsOwnerThreadOrUnset();
        const WorldExecutionScope worldScope(world);
        world->transformPublicationPending = true;
        if (authoredSource && onOwnerThread)
            RequestPausedAuthorPresentation();
        if (const auto bone = world->render.skeletonBoneOwners.find(transform);
            bone != world->render.skeletonBoneOwners.end())
            bone->second->MarkPoseDirty();
        // A moving camera, light, audio source, or UI element must not force
        // the renderer to rescan every geometry proxy. Invalidate the shared
        // RenderWorld only for objects that actually contribute geometry.
        // Transform invalidation walks descendants, so moving a plain parent
        // still reaches and invalidates every child MeshRenderer correctly.
        if (scene && IsRuntimeScene(scene) && gameObject->GetComponent<MeshRenderer>()) {
            ++world->render.renderTransformRevision;
            if (world->render.renderTransformRevision == 0)
                world->render.renderTransformRevision = 1;
        }
    });
}

Component *SceneManager::FindComponentAcrossWorlds(uint64_t componentId) const noexcept
{
    if (componentId == 0)
        return nullptr;
    const auto lookup = [componentId](const RuntimeWorld &world) -> Component * {
        if (!world.stores.components)
            return nullptr;
        const auto &entries = world.stores.components->entries;
        const auto it = entries.find(componentId);
        return it != entries.end() ? it->second : nullptr;
    };
    for (const auto *worlds : {&m_runtimeWorlds, &m_preparingWorlds, &m_retiringWorlds}) {
        for (const auto &world : *worlds) {
            if (world) {
                if (auto *found = lookup(*world))
                    return found;
            }
        }
    }
    if (m_authoringWorld) {
        if (auto *found = lookup(*m_authoringWorld))
            return found;
    }
    return nullptr;
}

void SceneManager::ForEachLiveWorldStores(const std::function<void(WorldStoreBundle &)> &visitor)
{
    if (!visitor)
        return;
    if (m_authoringWorld)
        visitor(m_authoringWorld->stores);
    for (const auto *worlds : {&m_runtimeWorlds, &m_preparingWorlds}) {
        for (const auto &world : *worlds) {
            if (world)
                visitor(world->stores);
        }
    }
}

void SceneManager::CompleteShutdown()
{
    // PhysicsWorld::Shutdown has settled its shared service, not a domain wait loop.
    if (!CollectRetiredRuntimeWorlds() ||
        (m_authoringWorld && !PhysicsWorld::Instance().CanRetireDomain(*m_authoringWorld)))
        throw std::logic_error("shared physics shutdown retained an unfinished RuntimeWorld");
    if (m_authoringWorld && m_runtimeWorldRetirementCallback) {
        const WorldExecutionScope scope(m_authoringWorld.get());
        m_runtimeWorldRetirementCallback(m_authoringWorld->id);
    }
    ClearRuntimeLifecycleCallbacks();
    WorldStoreBundle::PublishSceneManager(nullptr);
    m_authoringWorld.reset();
    RefreshThreadDefaultRandomStorage();
    m_runtimeFramePublication = nullptr;
    m_pausedAuthorPublication = nullptr;
    m_runtimeFrameRetirement = nullptr;
    m_runtimeWorldBeginRetirementCallback = nullptr;
    m_runtimeWorldRetirementCallback = nullptr;
    UnbindRuntimeFrameWork();
    m_onSceneLoaded = nullptr;
    m_onSceneUnloaded = nullptr;
    m_onPlayStateChanged = nullptr;
}

uint64_t SceneManager::GetGlobalTransformSerial() const
{
    return TransformECSStore::Instance().GetGlobalTransformSerial();
}

Scene *SceneManager::CreateScene(const std::string &name)
{
    const WorldExecutionScope worldScope(&CurrentWorld());
    auto &world = CurrentWorld();
    auto scene = std::make_unique<Scene>(name);
    scene->m_runtimeWorld = &world;
    if ((&world != m_authoringWorld.get() || world.simulation.isPlaying) && world.scenes.active)
        scene->m_physicsBackend = world.scenes.active->GetPhysicsBackend();
    scene->SetRuntimeLifecycleSchedulerEnabled(m_runtimeLifecycleSchedulerEnabled);
    Scene *ptr = scene.get();
    world.scenes.loaded.push_back(std::move(scene));
    world.scenes.loadedSet.insert(ptr);

    // If no active scene, make this one active
    if (!world.scenes.active) {
        SetActiveScene(ptr);
    }

    if (world.simulation.isPlaying) {
        ptr->SetPlaying(true);
        ptr->Start();
    }

    if (auto callback = m_onSceneLoaded) {
        callback(ptr);
    }

    return ptr;
}

Scene *SceneManager::CreatePreviewScene(const std::string &name)
{
    const WorldExecutionScope authorScope(m_authoringWorld.get());
    auto scene = std::make_unique<Scene>(name, true);
    // Python records still need the binding bridge; execution is excluded by
    // preview membership, not by disabling authored component flags.
    scene->SetRuntimeLifecycleSchedulerEnabled(true);
    auto *result = scene.get();
    m_previewScenes.push_back(std::move(scene));
    return result;
}

void SceneManager::ClosePreviewScene(Scene *scene)
{
    Scene::RequireNoWorldRetirement();
    const WorldExecutionScope authorScope(m_authoringWorld.get());
    const auto it = std::find_if(m_previewScenes.begin(), m_previewScenes.end(),
                                 [scene](const auto &item) { return item.get() == scene; });
    if (it == m_previewScenes.end())
        throw std::invalid_argument("Scene is not an open preview Scene");
    auto retiring = std::move(*it);
    m_previewScenes.erase(it);
}

void SceneManager::SetActiveScene(Scene *scene)
{
    const WorldExecutionScope worldScope(scene ? scene->GetRuntimeWorld() : nullptr);
    auto &world = CurrentWorld();
    if (scene && world.scenes.loadedSet.find(scene) == world.scenes.loadedSet.end())
        throw std::invalid_argument("active Scene must be loaded in this SceneManager");
    const bool activeSceneChanged = scene != world.scenes.active;
    const bool firstActiveScene = scene && !world.scenes.active;
    if (scene && activeSceneChanged && !firstActiveScene &&
        (&world != m_authoringWorld.get() || world.simulation.isPlaying) &&
        scene->GetPhysicsBackend() != world.GetPhysicsBackend())
        throw std::invalid_argument("Runtime Scenes in the same world must use the same physics backend");
    if (activeSceneChanged && world.simulation.isPlaying)
        FlushPersistentPromotions();

    world.scenes.active = scene;
    if (world.scenes.active) {
        if (firstActiveScene)
            PhysicsWorld::Instance().ConfigureSceneBackend(world, scene->GetPhysicsBackend());
        world.scenes.active->SetRuntimeLifecycleSchedulerEnabled(m_runtimeLifecycleSchedulerEnabled);
        world.scenes.active->SetPlaying(world.simulation.isPlaying);
    }

    // Scene View uses the editor camera. Game View uses mainCamera and
    // displays a placeholder until one is assigned.
}

void SceneManager::UnloadScene(Scene *scene)
{
    const WorldExecutionScope worldScope(scene ? scene->GetRuntimeWorld() : nullptr);
    auto &world = CurrentWorld();
    Scene::RequireNoWorldRetirement();
    if (!scene || world.scenes.loadedSet.find(scene) == world.scenes.loadedSet.end())
        return;

    if (world.simulation.isPlaying)
        FlushPersistentPromotions();

    const bool wasActive = world.scenes.active == scene;
    Scene *replacement = nullptr;
    if (wasActive) {
        for (const auto &candidate : world.scenes.loaded) {
            if (candidate && candidate.get() != scene) {
                replacement = candidate.get();
                break;
            }
        }
        // Every active-scene transition goes through the same publication
        // path. Never leave registries and lifecycle flags behind by assigning
        // world.scenes.active directly.
        SetActiveScene(replacement);
    }

    if (auto callback = m_onSceneUnloaded) {
        callback(scene);
    }

    world.scenes.loadedSet.erase(scene);

    auto it = std::find_if(world.scenes.loaded.begin(), world.scenes.loaded.end(),
                           [scene](const std::unique_ptr<Scene> &s) { return s.get() == scene; });

    if (it != world.scenes.loaded.end()) {
        auto retiring = std::move(*it);
        world.scenes.loaded.erase(it);
    }
}

bool SceneManager::MoveSceneAdjacent(uint64_t draggedWorldId, uint64_t targetWorldId, bool after)
{
    auto &world = CurrentWorld();
    if (draggedWorldId == 0 || targetWorldId == 0 || draggedWorldId == targetWorldId)
        return false;

    auto draggedIt =
        std::find_if(world.scenes.loaded.begin(), world.scenes.loaded.end(), [draggedWorldId](const auto &candidate) {
            return candidate && candidate->GetWorldId() == draggedWorldId;
        });
    auto targetIt =
        std::find_if(world.scenes.loaded.begin(), world.scenes.loaded.end(), [targetWorldId](const auto &candidate) {
            return candidate && candidate->GetWorldId() == targetWorldId;
        });
    if (draggedIt == world.scenes.loaded.end() || targetIt == world.scenes.loaded.end())
        return false;

    std::unique_ptr<Scene> dragged = std::move(*draggedIt);
    world.scenes.loaded.erase(draggedIt);
    targetIt =
        std::find_if(world.scenes.loaded.begin(), world.scenes.loaded.end(), [targetWorldId](const auto &candidate) {
            return candidate && candidate->GetWorldId() == targetWorldId;
        });
    if (after)
        ++targetIt;
    world.scenes.loaded.insert(targetIt, std::move(dragged));
    return true;
}

void SceneManager::Shutdown()
{
    const WorldExecutionScope worldScope(m_authoringWorld.get());
    auto &world = CurrentWorld();
    Scene::RequireNoWorldRetirement();
    UnbindRuntimeFrameWork();
    auto ids = GetRuntimeWorldIds();
    for (const auto &candidate : m_preparingWorlds)
        ids.push_back(candidate->id);
    for (uint64_t id : ids)
        BeginRuntimeWorldRetirement(id);
    ids.clear();
    for (const auto &candidate : m_retiringWorlds)
        ids.push_back(candidate->id);
    for (uint64_t id : ids) {
        RetireRuntimeWorldScenes(id);
    }
    world.ClearPendingFrames();
    CloseRuntimeFrame(false);
    const InputReadScope hostInput({}, 0);
    PhysicsWorld::Instance().BeginRetireDomain(world);

    // No play-mode restore logic here — this is irreversible engine teardown.
    world.simulation.isPlaying = false;
    world.simulation.isPaused = false;
    ResetFrameTime();
    world.simulation.startupPending = false;
    world.simulation.fixedPhase = RuntimeWorld::FixedPhase::Idle;
    world.simulation.pausedStepPending = false;
    world.simulation.isStepping = false;
    world.simulation.stepFrameOpen = false;
    world.simulation.fixedSceneWorlds.clear();
    world.simulation.fixedSceneCursor = 0;

    // Destroy the runtime-only persistent Scene first so its colliders release
    // Jolt bodies while PhysicsWorld is still initialized.
    ClearRuntimePersistentScene();

    // Destroy all scenes (GameObjects → Components → Colliders → bodies).
    UnloadAllScenes();
    if (m_runtimeFrameRetirement)
        m_runtimeFrameRetirement(world.id);
    std::vector<std::unique_ptr<Scene>> retiringPreviews;
    retiringPreviews.swap(m_previewScenes);
    retiringPreviews.clear();
    // Drain cooking and release cached Jolt shapes while the physics factory is alive.
    MeshCollider::ClearCookingCache();
    PhysicsECSStore::Instance().ClearPendingQueues();

#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
    // Destroy the editor camera object (its Camera component must leave the
    // component registry before any later teardown step).
    m_editorCamera.SetCamera(nullptr);
    m_editorCameraComponent = nullptr;
    m_editorCameraObject.reset();
#endif

    // Drop callbacks so nothing external fires into a dead engine.
}

void SceneManager::UnloadAllScenes()
{
    const WorldExecutionScope worldScope(&CurrentWorld());
    auto &world = CurrentWorld();
    Scene::RequireNoWorldRetirement();
    if (world.simulation.isPlaying)
        FlushPersistentPromotions();

    SetActiveScene(nullptr);

    for (auto &scene : world.scenes.loaded) {
        if (auto callback = m_onSceneUnloaded) {
            callback(scene.get());
        }
    }

    std::vector<std::unique_ptr<Scene>> retiring;
    retiring.swap(world.scenes.loaded);
    world.scenes.loadedSet.clear();
    retiring.clear();
}

Scene *SceneManager::GetScene(const std::string &name) const
{
    const auto *query = QueryWorld();
    if (!query)
        return nullptr;
    const auto &world = *query;
    for (const auto &scene : world.scenes.loaded) {
        if (scene->GetName() == name) {
            return scene.get();
        }
    }
    return nullptr;
}

void SceneManager::Start()
{
    const WorldExecutionScope worldScope(&CurrentWorld());
    auto &world = CurrentWorld();
    for (const auto &scene : world.scenes.loaded)
        if (scene)
            scene->Start();
    if (world.scenes.persistent)
        world.scenes.persistent->Start();
}

void SceneManager::SetRuntimeLifecycleCallbacks(RuntimeLifecycleBeginCallback beginFrame,
                                                RuntimeLifecyclePhaseCallback fixedUpdate,
                                                RuntimeLifecyclePhaseCallback update,
                                                RuntimeLifecyclePhaseCallback lateUpdate,
                                                RuntimeLifecyclePhaseCallback editorUpdate,
                                                RuntimeLifecycleEndCallback endFrame)
{
    auto &world = CurrentWorld();
    m_runtimeLifecycleBegin = std::move(beginFrame);
    m_runtimeLifecycleFixedUpdate = std::move(fixedUpdate);
    m_runtimeLifecycleUpdate = std::move(update);
    m_runtimeLifecycleLateUpdate = std::move(lateUpdate);
    m_runtimeLifecycleEditorUpdate = std::move(editorUpdate);
    m_runtimeLifecycleEnd = std::move(endFrame);
    m_runtimeLifecycleSchedulerEnabled =
        static_cast<bool>(m_runtimeLifecycleBegin) && static_cast<bool>(m_runtimeLifecycleFixedUpdate) &&
        static_cast<bool>(m_runtimeLifecycleUpdate) && static_cast<bool>(m_runtimeLifecycleLateUpdate) &&
        static_cast<bool>(m_runtimeLifecycleEditorUpdate) && static_cast<bool>(m_runtimeLifecycleEnd);
    for (const auto &scene : world.scenes.loaded) {
        if (scene)
            scene->SetRuntimeLifecycleSchedulerEnabled(m_runtimeLifecycleSchedulerEnabled);
    }
    if (world.scenes.persistent)
        world.scenes.persistent->SetRuntimeLifecycleSchedulerEnabled(m_runtimeLifecycleSchedulerEnabled);
}

void SceneManager::SetRuntimeLifecycleWorkAvailable(bool available) noexcept
{
    auto &world = CurrentWorld();
    if (world.lifecycle.runtimeLifecycleWorkAvailable == available)
        return;

    world.lifecycle.runtimeLifecycleWorkAvailable = available;
}

void SceneManager::SetRuntimeLifecyclePlan(uint64_t revision, size_t fixedUpdateCount, size_t updateCount,
                                           size_t animationUpdateCount, size_t lateUpdateCount) noexcept
{
    auto &world = CurrentWorld();
    if (revision < world.lifecycle.runtimeLifecyclePlanRevision)
        return;
    world.lifecycle.runtimeLifecyclePlanRevision = revision;
    world.lifecycle.runtimeLifecycleFixedUpdateCount = fixedUpdateCount;
    world.lifecycle.runtimeLifecycleUpdateCount = updateCount;
    world.lifecycle.runtimeLifecycleAnimationUpdateCount = animationUpdateCount;
    world.lifecycle.runtimeLifecycleLateUpdateCount = lateUpdateCount;
}

void SceneManager::SetRuntimeFrameBarrierCallback(RuntimeFrameBarrierCallback callback, bool trackedWorldWork)
{
    m_runtimeFrameBarrier = std::move(callback);
    m_runtimeFrameBarrierTracksWorldWork = trackedWorldWork;
}

std::shared_ptr<const void> SceneManager::RetainRuntimeTransformConsumer(uint64_t worldId)
{
    auto *world = FindRuntimeWorld(worldId);
    if (!world)
        throw std::invalid_argument("A compute Transform binding requires a live World");
    auto &consumers = world->lifecycle.runtimeTransformConsumers;
    if (!consumers)
        consumers = std::make_shared<const bool>(true);
    return consumers;
}

void SceneManager::SetRuntimeResultConsumerCallback(RuntimeResultConsumerCallback callback, bool trackedWorldWork)
{
    m_runtimeResultConsumer = std::move(callback);
    m_runtimeResultConsumerTracksWorldWork = trackedWorldWork;
}

void SceneManager::SetRuntimePhysicsPreparationPending(uint64_t worldId, bool pending) noexcept
{
    if (auto *world = FindRuntimeWorld(worldId))
        world->lifecycle.runtimePhysicsPreparationPending = pending;
}

bool SceneManager::RuntimeResultsReady(RuntimeFrameBarrier boundary) const
{
    // The managed callback resumes retained script cursors, waits for Python
    // participant preparation, and applies requested engine results.
    if (m_runtimeResultConsumerTracksWorldWork) {
        const auto &world = CurrentWorld();
        if (!world.frame.hadRuntimeLifecycleScope && !world.lifecycle.runtimePhysicsPreparationPending &&
            !world.lifecycle.runtimeResultConsumersPresent)
            return true;
    }
    if (auto callback = m_runtimeResultConsumer)
        return callback(boundary);
    return true;
}

void SceneManager::EmitRuntimeFrameBarrier(RuntimeFrameBarrier barrier) const
{
    if (barrier == RuntimeFrameBarrier::RenderExtraction && m_runtimeFrameWork && m_runtimeFrameWork->IsActive())
        m_lastRenderExtractionOpportunity = m_runtimeFrameWork->Opportunity();
    // Host services and actual Transform publication still observe their
    // barriers outside a script scope, including during Edit and Pause.
    const auto &world = CurrentWorld();
    if (m_runtimeFrameBarrierTracksWorldWork && !world.lifecycle.runtimeLifecycleFrameOpen) {
        switch (barrier) {
        case RuntimeFrameBarrier::PhysicsToTransform:
            if (world.lifecycle.HasTransformConsumers())
                break;
            return;
        case RuntimeFrameBarrier::RenderExtraction:
        case RuntimeFrameBarrier::RenderGraph:
        case RuntimeFrameBarrier::RenderSubmitted:
        case RuntimeFrameBarrier::RenderPresented:
            break;
        case RuntimeFrameBarrier::SnapshotPublication:
            if (world.transformPublicationPending)
                break;
            return;
        default:
            return;
        }
    }
    if (auto callback = m_runtimeFrameBarrier)
        callback(barrier);
}

void SceneManager::ClearRuntimeLifecycleCallbacks()
{
    const auto clear = [this](RuntimeWorld &world) {
        const WorldExecutionScope scope(&world);
        if (world.lifecycle.runtimeLifecycleFrameOpen) {
            world.lifecycle.runtimeLifecycleFrameOpen = false;
            if (auto callback = m_runtimeLifecycleEnd)
                callback();
        }
        world.lifecycle.runtimeLifecycleWorkAvailable = false;
        world.lifecycle.runtimeResultConsumersPresent = false;
        world.lifecycle.runtimePhysicsPreparationPending = false;
        world.lifecycle.runtimeLifecycleFrameOpen = false;
        world.lifecycle.runtimeLifecyclePlanRevision = 0;
        world.lifecycle.runtimeLifecycleFixedUpdateCount = 0;
        world.lifecycle.runtimeLifecycleUpdateCount = 0;
        world.lifecycle.runtimeLifecycleAnimationUpdateCount = 0;
        world.lifecycle.runtimeLifecycleLateUpdateCount = 0;
        for (const auto &scene : world.scenes.loaded) {
            if (scene)
                scene->SetRuntimeLifecycleSchedulerEnabled(false);
        }
        if (world.scenes.persistent)
            world.scenes.persistent->SetRuntimeLifecycleSchedulerEnabled(false);
    };
    if (m_authoringWorld)
        clear(*m_authoringWorld);
    for (const auto *worlds : {&m_runtimeWorlds, &m_preparingWorlds, &m_retiringWorlds})
        for (const auto &world : *worlds)
            clear(*world);
    m_runtimeInput = nullptr;
    m_runtimeLifecycleBegin = nullptr;
    m_runtimeLifecycleFixedUpdate = nullptr;
    m_runtimeLifecycleUpdate = nullptr;
    m_runtimeLifecycleLateUpdate = nullptr;
    m_runtimeLifecycleEditorUpdate = nullptr;
    m_runtimeLifecycleEnd = nullptr;
    m_runtimeFrameBarrier = nullptr;
    m_runtimeResultConsumer = nullptr;
    m_runtimeFrameBarrierTracksWorldWork = false;
    m_runtimeResultConsumerTracksWorldWork = false;
    m_runtimeLifecycleSchedulerEnabled = false;
}

SceneManager::SimulationState SceneManager::GetSimulationState() const noexcept
{
    const auto &world = CurrentWorld();
    return {world.simulation.simulationEpoch, world.simulation.isPlaying, world.simulation.isPaused,
            world.frame.generation, !m_runtimeFrameWork || m_runtimeFrameWork->IsAccepting()};
}

bool SceneManager::CanContinueRuntimeFrame() const noexcept
{
    const auto &world = CurrentWorld();
    return !world.physics->retainingSceneTopology &&
           (!m_runtimeFrameWork ||
            (m_runtimeFrameWork->IsAccepting() && (!world.simulation.isPlaying || !m_runtimeFrameWork->IsActive() ||
                                                   m_runtimeFrameWork->ServiceRemaining() > 0)));
}

std::optional<float> SceneManager::PendingRuntimeServiceInterval() const noexcept
{
    std::optional<float> interval;
    for (const auto &world : m_runtimeWorlds) {
        if (world->simulation.isPlaying && !world->simulation.isPaused &&
            (world->frame.phase != RuntimeWorld::FramePhase::Idle || !world->frame.pending.empty())) {
            const float step = world->simulation.fixedTimeStep;
            interval = interval ? std::min(*interval, step) : step;
        }
    }
    return interval;
}

void SceneManager::ReportRuntimeFrameProgress() noexcept
{
    if (m_runtimeFrameWork && m_runtimeFrameWork->IsActive())
        m_runtimeFrameWork->ReportProgress();
}

void SceneManager::BindRuntimeFrameWork(FrameWorkOwner &work)
{
    if (m_runtimeFrameWork == &work && m_runtimeFrameSource)
        return;
    UnbindRuntimeFrameWork();
    m_runtimeFrameWork = &work;
    for (const auto &world : m_runtimeWorlds) {
        world->frame.automaticCompletionOpportunity = 0;
    }
    FrameWorkSource source;
    source.describe = [this] { return DescribeRuntimeFrames(); };
    source.advance = [this](bool gpu, uint64_t worldId) { return AdvanceRuntimeFrame(gpu, worldId); };
    m_runtimeFrameSource = work.AddSource(std::move(source));

    FrameWorkSource retirement;
    retirement.describe = [this] { return DescribeRuntimeWorldRetirements(); };
    retirement.advance = [this](bool, uint64_t worldId) { return AdvanceRuntimeWorldRetirement(worldId); };
    m_runtimeRetirementSource = work.AddSource(std::move(retirement));
}

void SceneManager::UnbindRuntimeFrameWork() noexcept
{
    if (m_runtimeFrameWork && m_runtimeFrameSource)
        m_runtimeFrameWork->RemoveSource(m_runtimeFrameSource);
    if (m_runtimeFrameWork && m_runtimeRetirementSource)
        m_runtimeFrameWork->RemoveSource(m_runtimeRetirementSource);
    m_runtimeFrameSource = 0;
    m_runtimeRetirementSource = 0;
    m_lastRenderExtractionOpportunity = 0;
    m_runtimeFrameWork = nullptr;
}

void SceneManager::DontDestroyOnLoad(GameObject *gameObject)
{
    const WorldExecutionScope worldScope(
        gameObject && gameObject->GetScene() ? gameObject->GetScene()->GetRuntimeWorld() : nullptr);
    auto &world = CurrentWorld();
    // DontDestroyOnLoad is runtime residency, not an authored flag. Ignoring
    // Edit Mode calls prevents a script/tool invocation from leaking an object
    // across project or play-session boundaries.
    if (!world.simulation.isPlaying || !gameObject)
        return;

    while (gameObject->GetParent())
        gameObject = gameObject->GetParent();
    if (gameObject->GetScene() == world.scenes.persistent.get())
        return;
    if (!gameObject->GetScene())
        return;

    gameObject->SetPersistent(true);
    if (world.scenes.pendingPersistentRootIdSet.insert(gameObject->GetID()).second)
        world.scenes.pendingPersistentRootIds.push_back(gameObject->GetID());
}

Scene *SceneManager::EnsureRuntimePersistentScene()
{
    auto &world = CurrentWorld();
    if (!world.simulation.isPlaying)
        return nullptr;
    if (!world.scenes.persistent) {
        world.scenes.persistent = std::make_unique<Scene>("DontDestroyOnLoad");
        world.scenes.persistent->m_runtimeWorld = &world;
        world.scenes.persistent->SetRuntimeLifecycleSchedulerEnabled(m_runtimeLifecycleSchedulerEnabled);
        world.scenes.persistent->SetPlaying(true);
        // Start the empty Scene once. Trees transferred into it already own
        // their lifecycle state and must never replay Awake/Start/OnEnable.
        world.scenes.persistent->Start();
    }
    return world.scenes.persistent.get();
}

GameObject *SceneManager::FindRuntimeObjectByID(uint64_t id) const
{
    const auto *query = QueryWorld();
    if (!query || id == 0)
        return nullptr;
    const auto &world = *query;
    if (world.scenes.active) {
        if (GameObject *object = world.scenes.active->FindByID(id))
            return object;
    }
    for (const auto &scene : world.scenes.loaded) {
        if (!scene || scene.get() == world.scenes.active)
            continue;
        if (GameObject *object = scene->FindByID(id))
            return object;
    }
    if (world.scenes.persistent) {
        if (GameObject *object = world.scenes.persistent->FindByID(id))
            return object;
    }
    return nullptr;
}

Scene *SceneManager::GetSceneByWorldId(uint64_t worldId) const noexcept
{
    const auto *query = QueryWorld();
    if (!query || worldId == 0)
        return nullptr;
    const auto &world = *query;
    for (const auto &scene : world.scenes.loaded) {
        if (scene && scene->GetWorldId() == worldId)
            return scene.get();
    }
    if (world.scenes.persistent && world.scenes.persistent->GetWorldId() == worldId)
        return world.scenes.persistent.get();
    for (const auto &scene : m_previewScenes)
        if (scene->GetWorldId() == worldId)
            return scene.get();
    return nullptr;
}

GameObject *SceneManager::FindRuntimeObject(const std::string &name) const
{
    const auto *query = QueryWorld();
    if (!query)
        return nullptr;
    const auto &world = *query;
    if (world.scenes.active) {
        if (GameObject *object = world.scenes.active->Find(name))
            return object;
    }
    for (const auto &scene : world.scenes.loaded) {
        if (!scene || scene.get() == world.scenes.active)
            continue;
        if (GameObject *object = scene->Find(name))
            return object;
    }
    return world.scenes.persistent ? world.scenes.persistent->Find(name) : nullptr;
}

GameObject *SceneManager::FindRuntimeObjectWithTag(const std::string &tag) const
{
    const auto *query = QueryWorld();
    if (!query)
        return nullptr;
    const auto &world = *query;
    if (world.scenes.active) {
        if (GameObject *object = world.scenes.active->FindWithTag(tag))
            return object;
    }
    for (const auto &scene : world.scenes.loaded) {
        if (!scene || scene.get() == world.scenes.active)
            continue;
        if (GameObject *object = scene->FindWithTag(tag))
            return object;
    }
    return world.scenes.persistent ? world.scenes.persistent->FindWithTag(tag) : nullptr;
}

std::vector<GameObject *> SceneManager::FindRuntimeObjectsWithTag(const std::string &tag) const
{
    const auto *query = QueryWorld();
    if (!query)
        return {};
    const auto &world = *query;
    std::vector<GameObject *> objects;
    const auto append = [&](const Scene *scene) {
        if (!scene)
            return;
        auto found = scene->FindGameObjectsWithTag(tag);
        objects.insert(objects.end(), found.begin(), found.end());
    };
    append(world.scenes.active);
    for (const auto &scene : world.scenes.loaded) {
        if (scene && scene.get() != world.scenes.active)
            append(scene.get());
    }
    append(world.scenes.persistent.get());
    return objects;
}

std::vector<GameObject *> SceneManager::FindRuntimeObjectsInLayer(int layer) const
{
    const auto *query = QueryWorld();
    if (!query)
        return {};
    const auto &world = *query;
    std::vector<GameObject *> objects;
    const auto append = [&](const Scene *scene) {
        if (!scene)
            return;
        auto found = scene->FindGameObjectsInLayer(layer);
        objects.insert(objects.end(), found.begin(), found.end());
    };
    append(world.scenes.active);
    for (const auto &scene : world.scenes.loaded) {
        if (scene && scene.get() != world.scenes.active)
            append(scene.get());
    }
    append(world.scenes.persistent.get());
    return objects;
}

void SceneManager::MoveGameObjectToScene(GameObject *gameObject, Scene *destination)
{
    const WorldExecutionScope worldScope(
        gameObject && gameObject->GetScene() ? gameObject->GetScene()->GetRuntimeWorld() : nullptr);
    auto &world = CurrentWorld();
    if (!gameObject || !destination)
        throw std::invalid_argument("game object and destination Scene are required");
    if (world.scenes.loadedSet.find(destination) == world.scenes.loadedSet.end())
        throw std::invalid_argument("destination Scene must be loaded");
    Scene *source = gameObject->GetScene();
    if (!source || !IsRuntimeScene(source))
        throw std::invalid_argument("game object must belong to a loaded Scene");
    if (source == destination)
        return;
    if (gameObject->GetParent())
        throw std::invalid_argument("only a root GameObject can move between Scenes");
    if (!source->TransferRootObjectTo(gameObject, *destination))
        throw std::runtime_error("GameObject hierarchy could not move between Scenes");
}

void SceneManager::FlushPersistentPromotions()
{
    auto &world = CurrentWorld();
    if (!world.simulation.isPlaying || world.scenes.pendingPersistentRootIds.empty())
        return;

    std::vector<uint64_t> requests;
    requests.swap(world.scenes.pendingPersistentRootIds);
    world.scenes.pendingPersistentRootIdSet.clear();
    Scene *persistentScene = EnsureRuntimePersistentScene();
    if (!persistentScene)
        return;

    for (uint64_t id : requests) {
        GameObject *root = FindRuntimeObjectByID(id);
        if (!root)
            continue;
        while (root->GetParent())
            root = root->GetParent();
        Scene *source = root->GetScene();
        if (!source || source == persistentScene)
            continue;
        if (!source->TransferRootObjectTo(root, *persistentScene)) {
            root->SetPersistent(false);
            INXLOG_WARN("DontDestroyOnLoad could not promote root '", root->GetName(), "' (id=", root->GetID(), ")");
        }
    }
}

void SceneManager::PrepareActiveSceneReplacement()
{
    auto &world = CurrentWorld();
    // Finish accepted work against the old graph before retiring its actors.
    // This does not run FixedUpdate or admit another solver step, and leaves
    // additive/persistent actors on the same compute owner.
    auto &physics = PhysicsWorld::Instance();
    const bool retainedStep = physics.HasPendingStep();
    const bool needsPublication =
        world.simulation.fixedHasPhysics &&
        (world.simulation.fixedPhase == RuntimeWorld::FixedPhase::Publication ||
         (retainedStep && world.simulation.fixedPhase == RuntimeWorld::FixedPhase::Integration));
    physics.CompletePendingStep();
    if (retainedStep && world.simulation.fixedPhase == RuntimeWorld::FixedPhase::Integration) {
        if (!physics.Step(world.simulation.admittedFixedDeltaTime))
            throw std::logic_error("Completed physical step did not retire at the scene replacement boundary");
    }
    if (needsPublication) {
        PublishPhysicsStateToRenderer();
    }
    // SceneDocumentTransaction replaces the active graph in place, so the
    // Scene pointer does not change and SetActiveScene cannot publish this
    // boundary. Discard both wall-clock loading time and old-scene fixed-step
    // remainder before the new graph is allowed to tick.
    world.simulation.fixedTimeAccumulator = 0.0;
    world.inputTimeline.reset();
    world.simulation.fixedPhase = RuntimeWorld::FixedPhase::Idle;
    world.simulation.scenePresentation = RuntimeWorld::ScenePresentation::Inactive;
    SceneRenderBridge::Instance().DiscardPendingRuntimeFrame(world.id);
    world.simulation.pausedStepPending = false;
    world.simulation.stepFrameOpen = false;
    world.ClearPendingFrames();
    CloseRuntimeFrame(false);
    world.frame.stepInput.reset();
    world.frame.stepLogicalFrameTarget = 0;
    ResetFrameDelta();
    if (world.simulation.isPlaying) {
        FlushPersistentPromotions();
        // Publish promoted bodies at this explicit Single-replacement boundary.
        // Scene commits retain other Worlds' pending physics work.
        FlushPendingBroadphase();
    }
}

void SceneManager::UpdateRuntimeScenePlayingState(bool playing)
{
    auto &world = CurrentWorld();
    for (const auto &scene : world.scenes.loaded)
        if (scene)
            scene->SetPlaying(playing);
    if (world.scenes.persistent)
        world.scenes.persistent->SetPlaying(playing);
}

void SceneManager::ClearRuntimePersistentScene()
{
    auto &world = CurrentWorld();
    Scene::RequireNoWorldRetirement();
    for (uint64_t id : world.scenes.pendingPersistentRootIds) {
        if (GameObject *root = FindRuntimeObjectByID(id))
            root->SetPersistent(false);
    }
    world.scenes.pendingPersistentRootIds.clear();
    world.scenes.pendingPersistentRootIdSet.clear();
    if (world.scenes.persistent)
        world.scenes.persistent->SetPlaying(false);
    world.scenes.persistent.reset();
}
} // namespace infernux
