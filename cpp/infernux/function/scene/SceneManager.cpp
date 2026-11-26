// Jolt types hidden behind opaque headers — no Jolt include needed
#include "SceneManager.h"
#include "Collider.h"
#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
#include "EditorCameraController.h"
#endif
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
#include <function/resources/AssetDependencyGraph.h>
#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
#include <SDL3/SDL.h>
#endif
#include <algorithm>
#include <core/log/InxLog.h>
#include <core/threading/FrameWorkOwner.h>
#include <exception>
#include <limits>
#include <optional>
#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
#include <function/audio/AudioEngine.h>
#endif
#include <platform/input/InputManager.h>

namespace infernux
{
namespace
{
constexpr uint32_t MaxResidentFixedTicks = 4;

using ProfileClock = std::chrono::high_resolution_clock;

double GameFrameClockSeconds() noexcept
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct FixedSimulationExecutionScope
{
    bool &active;
    explicit FixedSimulationExecutionScope(bool &executing) : active(executing)
    {
        if (active)
            throw std::logic_error("a fixed simulation step cannot be reentered");
        active = true;
    }
    ~FixedSimulationExecutionScope()
    {
        active = false;
    }
};

// The host may leave before EndRuntimeFrame when preparation throws. Own the
// same CPU author-cache/lifecycle closure at every real frame/retirement entry.
// This does not publish a frame, advance physics, or replay a callback.
struct RuntimeLifecycleScopeEnd
{
    infernux::RuntimeWorld &world;
    std::function<void()> callback;
    void Close()
    {
        if (infernux::TransformECSStore::Instance().IsFrameCacheActive())
            infernux::TransformECSStore::Instance().EndFrameCache();
        if (world.lifecycle.runtimeLifecycleFrameOpen) {
            world.lifecycle.runtimeLifecycleFrameOpen = false;
            if (callback)
                callback();
        }
    }
    ~RuntimeLifecycleScopeEnd() noexcept(false)
    {
        if (!std::uncaught_exceptions()) {
            Close();
            return;
        }
        try {
            Close();
        } catch (const std::exception &error) {
            INXLOG_ERROR("Runtime frame closure failed while preserving original exception: ", error.what());
        } catch (...) {
            INXLOG_ERROR("Runtime frame closure failed while preserving original exception");
        }
    }
};

double ProfileMsSince(ProfileClock::time_point start)
{
    return std::chrono::duration<double, std::milli>(ProfileClock::now() - start).count();
}

struct RuntimeLogicPhaseProfile
{
    RuntimeWorld::FrameState &frame;
    double &hostMilliseconds;
    const uint64_t generation = frame.generation;
    const ProfileClock::time_point start = ProfileClock::now();

    ~RuntimeLogicPhaseProfile()
    {
        const double elapsed = ProfileMsSince(start);
        hostMilliseconds += elapsed;
        if (frame.generation == generation)
            frame.logicMilliseconds += elapsed;
    }
};

#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
void UpdateCapturedEditorCamera(EditorCameraController &controller, float deltaTime)
{
    InputManager &input = InputManager::Instance();
    const bool captured = input.IsEditorMouseCaptureActive();
    if (!captured)
        return;
    const bool rightDown = input.GetEditorMouseButton(1);
    const bool middleDown = input.GetEditorMouseButton(2);
    const auto [deltaX, deltaY] = input.ConsumeEditorMouseDelta();
    const auto key = [&input, rightDown](SDL_Scancode scancode) {
        return rightDown && input.GetKey(static_cast<int>(scancode));
    };
    controller.ProcessInput(deltaTime, rightDown, middleDown, deltaX, deltaY, key(SDL_SCANCODE_W), key(SDL_SCANCODE_A),
                            key(SDL_SCANCODE_S), key(SDL_SCANCODE_D), key(SDL_SCANCODE_Q), key(SDL_SCANCODE_E),
                            key(SDL_SCANCODE_LSHIFT) || key(SDL_SCANCODE_RSHIFT));
}
#endif
} // namespace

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

SceneManager::SceneManager() : m_authoringWorld(std::make_unique<RuntimeWorld>())
{
    m_authoringWorld->random = Random::ToolStorage();
    RefreshThreadDefaultRandomStorage();
    TransformECSStore::Instance().SetInvalidationObserver([this](Transform *transform, const Transform *physicsSource,
                                                                 const Transform *authoredSource,
                                                                 bool rotationAuthored) {
        auto *gameObject = transform ? transform->GetGameObject() : nullptr;
        if (!gameObject)
            return;
        if (physicsSource || authoredSource)
            PhysicsECSStore::Instance().MarkGameObjectDirty(gameObject, physicsSource, authoredSource,
                                                            rotationAuthored);
        Scene *scene = gameObject->GetScene();
        auto *world = scene ? scene->GetRuntimeWorld() : nullptr;
        if (!world)
            return;
        const WorldExecutionScope worldScope(world);
        world->transformPublicationPending = true;
        if (authoredSource)
            RequestPausedAuthorPresentation();
        if (const auto bone = CurrentWorld().render.skeletonBoneOwners.find(transform);
            bone != CurrentWorld().render.skeletonBoneOwners.end())
            bone->second->MarkPoseDirty();
        // A moving camera, light, audio source, or UI element must not force
        // the renderer to rescan every geometry proxy. Invalidate the shared
        // RenderWorld only for objects that actually contribute geometry.
        // Transform invalidation walks descendants, so moving a plain parent
        // still reaches and invalidates every child MeshRenderer correctly.
        if (scene && IsRuntimeScene(scene) && gameObject->GetComponent<MeshRenderer>()) {
            ++CurrentWorld().render.renderTransformRevision;
            if (CurrentWorld().render.renderTransformRevision == 0)
                CurrentWorld().render.renderTransformRevision = 1;
        }
    });

#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
    // Create editor camera
    m_editorCameraObject = std::make_unique<GameObject>("Editor Camera");
    m_editorCameraComponent = m_editorCameraObject->AddComponent<Camera>();
    m_editorCamera.SetCamera(m_editorCameraComponent);
    m_editorCamera.Reset(); // Set default position
#endif
}

bool SceneManager::IsPreparingRuntimeWorld(const RuntimeWorld &world) const noexcept
{
    return std::any_of(m_preparingWorlds.begin(), m_preparingWorlds.end(),
                       [&world](const auto &candidate) { return candidate.get() == &world; });
}

RuntimeWorld *SceneManager::GetPrimaryRuntimeWorld() const noexcept
{
    return m_runtimeWorlds.empty() ? nullptr : m_runtimeWorlds.front().get();
}

std::vector<uint64_t> SceneManager::GetRuntimeWorldIds() const
{
    std::vector<uint64_t> ids;
    ids.reserve(m_runtimeWorlds.size());
    for (const auto &world : m_runtimeWorlds)
        ids.push_back(world->id);
    return ids;
}

std::vector<std::shared_ptr<RuntimeWorldHandle>> SceneManager::GetPublishedRuntimeWorldHandles() const
{
    std::vector<std::shared_ptr<RuntimeWorldHandle>> handles;
    handles.reserve(m_runtimeWorlds.size());
    for (const auto &world : m_runtimeWorlds)
        handles.push_back(world->handle);
    return handles;
}

RuntimeWorld *SceneManager::FindRuntimeWorld(uint64_t id) const noexcept
{
    if (m_authoringWorld && m_authoringWorld->id == id)
        return m_authoringWorld.get();
    const size_t slot = PublishedWorldSlot(id);
    if (slot < m_runtimeWorlds.size())
        return m_runtimeWorlds[slot].get();
    for (const auto *worlds : {&m_preparingWorlds, &m_retiringWorlds})
        for (const auto &world : *worlds)
            if (world->id == id)
                return world.get();
    return nullptr;
}

size_t SceneManager::PublishedWorldSlot(uint64_t id) const noexcept
{
    const auto it = m_publishedWorldSlots.find(id);
    return it == m_publishedWorldSlots.end() ? m_runtimeWorlds.size() : it->second;
}

void SceneManager::RefreshPublishedWorldSlots(size_t first)
{
    for (size_t slot = first; slot < m_runtimeWorlds.size(); ++slot)
        m_publishedWorldSlots[m_runtimeWorlds[slot]->id] = slot;
    ++m_publishedWorldOrderRevision;
}

void SceneManager::RefreshThreadDefaultRandomStorage() const
{
    const auto *world = m_runtimeWorlds.empty() ? m_authoringWorld.get() : m_runtimeWorlds.front().get();
    Random::SetThreadDefaultStorage(world ? world->random : nullptr);
}

SceneManager::RuntimeWorldInitialSettings SceneManager::CaptureAuthoringWorldSettings() const
{
    return {m_authoringWorld->simulation.fixedTimeStep,
            m_authoringWorld->simulation.maxFixedDeltaTime,
            m_authoringWorld->simulation.timeScale,
            m_authoringWorld->physics->gravity,
            Random::CaptureStorage(*m_authoringWorld->random),
            *PhysicsWorld::Instance().CaptureColliderPairs(*m_authoringWorld->physics, true)};
}

uint64_t SceneManager::BeginRuntimeWorldManagementSession()
{
    if (m_activeManagementSession)
        throw std::logic_error("a RuntimeWorld management session is already active");
    m_initialRuntimeWorldSettings = CaptureAuthoringWorldSettings();
    m_terminalWorldHandles.clear();
    m_activeManagementSession = ++m_managementSessionSequence;
    return m_activeManagementSession;
}

void SceneManager::EndRuntimeWorldManagementSession()
{
    m_terminalWorldHandles.clear();
    m_activeManagementSession = 0;
    m_initialRuntimeWorldSettings.reset();
    RefreshThreadDefaultRandomStorage();
}

std::shared_ptr<RuntimeWorldHandle> SceneManager::ReserveRuntimeWorld()
{
    // Safe even inside OnDestroy: reserve metadata only, without world/ECS mutation.
    auto handle = RuntimeWorld::ReserveHandle();
    handle->managementSession = m_activeManagementSession;
    m_reservedWorlds.push_back(handle);
    return handle;
}

RuntimeWorld &SceneManager::BeginRuntimeWorld()
{
    return BeginReservedRuntimeWorld(ReserveRuntimeWorld());
}

RuntimeWorld &SceneManager::BeginReservedRuntimeWorld(const std::shared_ptr<RuntimeWorldHandle> &handle)
{
    Scene::RequireNoWorldRetirement();
    const auto it = std::find(m_reservedWorlds.begin(), m_reservedWorlds.end(), handle);
    if (it == m_reservedWorlds.end() || handle->destroyRequested || handle->state != "preparing")
        throw std::invalid_argument("RuntimeWorld reservation is not available");
    if (handle->managementSession != m_activeManagementSession)
        throw std::invalid_argument("RuntimeWorld reservation belongs to a different management session");
    // A managed clone always starts from this Play's frozen initial settings.
    // Standalone native fixtures retain their existing authoring-copy contract.
    const auto initial =
        handle->managementSession ? m_initialRuntimeWorldSettings.value() : CaptureAuthoringWorldSettings();
    auto world = std::make_unique<RuntimeWorld>(handle);
    auto &result = *world;
    result.simulation.fixedTimeStep = initial.fixedTimeStep;
    result.simulation.maxFixedDeltaTime = initial.maxFixedDeltaTime;
    result.simulation.timeScale = initial.timeScale;
    result.physics->gravity = initial.gravity;
    result.physics->initialColliderPairs = initial.colliderPairs;
    Random::RestoreStorage(*result.random, initial.random);
    m_preparingWorlds.push_back(std::move(world));
    m_reservedWorlds.erase(it);
    return result;
}

std::shared_ptr<RuntimeWorldHandle> SceneManager::GetRuntimeWorldHandle(uint64_t id) const
{
    const auto slot = PublishedWorldSlot(id);
    if (slot < m_runtimeWorlds.size())
        return m_runtimeWorlds[slot]->handle;
    for (const auto &handle : m_reservedWorlds)
        if (handle->id == id)
            return handle;
    auto *world = FindRuntimeWorld(id);
    if (!world || world == m_authoringWorld.get())
        throw std::invalid_argument("RuntimeWorld identity is not managed");
    return world->handle;
}

std::vector<std::shared_ptr<RuntimeWorldHandle>> SceneManager::GetManagedRuntimeWorldHandles() const
{
    std::vector<std::shared_ptr<RuntimeWorldHandle>> handles;
    for (const auto *worlds : {&m_runtimeWorlds, &m_preparingWorlds, &m_retiringWorlds})
        for (const auto &world : *worlds)
            if (world->handle->managementSession == m_activeManagementSession)
                handles.push_back(world->handle);
    for (const auto &handle : m_reservedWorlds)
        if (handle->managementSession == m_activeManagementSession)
            handles.push_back(handle);
    handles.insert(handles.end(), m_terminalWorldHandles.begin(), m_terminalWorldHandles.end());
    return handles;
}

void SceneManager::CancelReservedRuntimeWorld(const std::shared_ptr<RuntimeWorldHandle> &handle,
                                              const std::string &state, const std::string &reason)
{
    if (state != "cancelled" && state != "failed")
        throw std::invalid_argument("invalid reservation terminal state");
    const auto it = std::find(m_reservedWorlds.begin(), m_reservedWorlds.end(), handle);
    if (it == m_reservedWorlds.end())
        throw std::invalid_argument("RuntimeWorld reservation has already materialized");
    handle->state = state;
    handle->error = reason;
    handle->pendingPrimary = false;
    if (m_activeManagementSession && handle->managementSession == m_activeManagementSession)
        m_terminalWorldHandles.push_back(handle);
    m_reservedWorlds.erase(it);
}

void SceneManager::RequestRuntimeWorldPrimary(const std::shared_ptr<RuntimeWorldHandle> &handle)
{
    if (!handle || handle->destroyRequested || (handle->state != "ready" && handle->state != "preparing"))
        throw std::invalid_argument("primary target must be preparing or ready");
    if (GetRuntimeWorldHandle(handle->id) != handle)
        throw std::invalid_argument("primary target is not in this runtime collection");
    for (const auto &candidate : GetManagedRuntimeWorldHandles())
        candidate->pendingPrimary = false;
    handle->pendingPrimary = true;
}

Scene *SceneManager::CreatePreparingPersistentScene()
{
    Scene::RequireNoWorldRetirement();
    if (!IsPreparingRuntimeWorld(CurrentWorld()))
        throw std::logic_error("persistent template restore requires a preparing world");
    auto &world = CurrentWorld();
    if (!world.scenes.persistent) {
        world.scenes.persistent = std::make_unique<Scene>("DontDestroyOnLoad");
        world.scenes.persistent->m_runtimeWorld = &world;
        world.scenes.persistent->SetRuntimeLifecycleSchedulerEnabled(m_runtimeLifecycleSchedulerEnabled);
    }
    return world.scenes.persistent.get();
}

void SceneManager::RemapPreparingWorldReferences(uint64_t id, const std::unordered_map<uint64_t, uint64_t> &components)
{
    auto *world = FindRuntimeWorld(id);
    if (!world || !IsPreparingRuntimeWorld(*world))
        throw std::invalid_argument("reference remap requires a preparing RuntimeWorld");
    const WorldExecutionScope scope(world);
    std::vector<Scene *> initialScenes;
    for (const auto &scene : world->scenes.loaded)
        initialScenes.push_back(scene.get());
    if (world->scenes.persistent)
        initialScenes.push_back(world->scenes.persistent.get());
    for (auto *scene : initialScenes)
        for (auto *object : scene->GetAllObjects()) {
            object->GetTransform()->RemapComponentReferences(components);
            for (const auto &component : object->GetAllComponents())
                component->RemapComponentReferences(components);
        }
    PhysicsWorld::Instance().RestoreColliderPairs(*world, world->physics->initialColliderPairs, components);
}

bool SceneManager::PublishRuntimeWorld(uint64_t id)
{
    Scene::RequireNoWorldRetirement();
    const auto it = std::find_if(m_preparingWorlds.begin(), m_preparingWorlds.end(),
                                 [id](const auto &world) { return world->id == id; });
    if (it == m_preparingWorlds.end())
        throw std::invalid_argument("RuntimeWorld is not awaiting graph publication");
    for (const auto &scene : (*it)->scenes.loaded)
        if (scene->HasPendingPyComponents())
            throw std::logic_error("RuntimeWorld Python graph must be attached before publication");
    if ((*it)->scenes.persistent && (*it)->scenes.persistent->HasPendingPyComponents())
        throw std::logic_error("RuntimeWorld persistent Python graph must be attached before publication");
    auto &world = **it;
    m_runtimeWorlds.push_back(std::move(*it));
    RefreshPublishedWorldSlots(m_runtimeWorlds.size() - 1);
    m_preparingWorlds.erase(it);
    RefreshThreadDefaultRandomStorage();
    const WorldExecutionScope scope(&world);
    const auto admittedState = GetSimulationState();
    const auto current = [&] {
        return GetSimulationState() == admittedState && PublishedWorldSlot(id) < m_runtimeWorlds.size();
    };
    world.handle->state = "ready";
    std::vector<std::pair<uint64_t, std::vector<ObjectHandle>>> published;
    std::vector<Scene *> initialScenes;
    for (const auto &scene : world.scenes.loaded)
        initialScenes.push_back(scene.get());
    if (world.scenes.persistent)
        initialScenes.push_back(world.scenes.persistent.get());
    for (auto *scene : initialScenes) {
        auto &roots = published.emplace_back(scene->GetWorldId(), std::vector<ObjectHandle>{}).second;
        for (const auto &root : scene->GetRootObjects())
            roots.push_back(root->GetHandle());
    }
    for (const auto &[sceneId, roots] : published)
        for (auto handle : roots) {
            if (!current())
                return false;
            if (auto *scene = GetSceneByWorldId(sceneId))
                scene->AwakeObject(scene->ResolveGameObject(handle));
        }
    return current();
}

void SceneManager::SetPrimaryRuntimeWorld(uint64_t id)
{
    Scene::RequireNoWorldRetirement();
    const size_t slot = PublishedWorldSlot(id);
    if (slot == m_runtimeWorlds.size())
        throw std::invalid_argument("primary RuntimeWorld must be published");
    if (slot != 0) {
        const auto it = m_runtimeWorlds.begin() + slot;
        std::rotate(m_runtimeWorlds.begin(), it, std::next(it));
        RefreshPublishedWorldSlots(0);
    }
    (*m_runtimeWorlds.begin())->handle->pendingPrimary = false;
    RefreshThreadDefaultRandomStorage();
}

void SceneManager::BeginRuntimeWorldRetirement(uint64_t id)
{
    Scene::RequireNoWorldRetirement();
    if (std::any_of(m_retiringWorlds.begin(), m_retiringWorlds.end(),
                    [id](const auto &world) { return world->id == id; }))
        return;
    const bool wasPlaying = std::any_of(m_runtimeWorlds.begin(), m_runtimeWorlds.end(),
                                        [](const auto &world) { return world->simulation.isPlaying; });
    for (auto *worlds : {&m_runtimeWorlds, &m_preparingWorlds}) {
        const auto it =
            std::find_if(worlds->begin(), worlds->end(), [id](const auto &world) { return world->id == id; });
        if (it == worlds->end())
            continue;
        const WorldExecutionScope scope(it->get());
        auto &world = **it;
        const bool notifyRetirement = world.handle->state != "retiring";
        world.handle->destroyRequested = true;
        world.handle->state = "retiring";
        if (notifyRetirement && m_runtimeWorldBeginRetirementCallback)
            m_runtimeWorldBeginRetirementCallback(id);
        // Close an abandoned native frame before retirement tests its open bit
        // and before scene callbacks can destroy cached Transform owners.
        {
            RuntimeLifecycleScopeEnd lifecycleEnd{world, m_runtimeLifecycleEnd};
        }
        world.handle->state = "retiring";
        world.handle->pendingPrimary = false;
        PhysicsWorld::Instance().BeginRetireDomain(world);
        world.ClearPendingFrames();
        CloseRuntimeFrame(false);
        world.simulation.isPlaying = false;
        world.simulation.isPaused = false;
        world.simulation.pausedStepPending = false;
        ++world.simulation.simulationEpoch;
        m_retiringWorlds.push_back(std::move(*it));
        const auto next = worlds->erase(it);
        if (worlds == &m_runtimeWorlds) {
            m_publishedWorldSlots.erase(id);
            RefreshPublishedWorldSlots(static_cast<size_t>(next - worlds->begin()));
        }
        RefreshThreadDefaultRandomStorage();
        const bool playing = std::any_of(m_runtimeWorlds.begin(), m_runtimeWorlds.end(),
                                         [](const auto &candidate) { return candidate->simulation.isPlaying; });
        if (playing != wasPlaying && m_onPlayStateChanged)
            m_onPlayStateChanged(playing);
        return;
    }
    throw std::invalid_argument("RuntimeWorld is not preparing or published");
}

bool SceneManager::RetireRuntimeWorldScenes(uint64_t id)
{
    Scene::RequireNoWorldRetirement();
    const auto it = std::find_if(m_retiringWorlds.begin(), m_retiringWorlds.end(),
                                 [id](const auto &world) { return world->id == id; });
    if (it == m_retiringWorlds.end())
        throw std::invalid_argument("RuntimeWorld has not begun retirement");
    auto &world = **it;
    if (world.retirementScenesComplete)
        return true;
    if (world.executionScopes || world.lifecycle.runtimeLifecycleFrameOpen)
        return false;
    {
        const WorldExecutionScope scope(&world);
        const InputReadScope hostInput({}, 0);
        if (m_runtimeFrameRetirement)
            m_runtimeFrameRetirement(world.id);
        // Scene destruction is the existing synchronous lifecycle quantum. Recheck
        // the shared Host allowance between Scenes, never halfway through a destructor.
        const auto available = [this] {
            return !m_runtimeFrameWork || !m_runtimeFrameWork->IsActive() || m_runtimeFrameWork->Remaining() > 0;
        };
        if (world.scenes.persistent) {
            if (!available())
                return false;
            ClearRuntimePersistentScene();
        }
        while (!world.scenes.loaded.empty()) {
            if (!available())
                return false;
            UnloadScene(world.scenes.loaded.back().get());
        }
        world.retirementScenesComplete = true;
    }
    return true;
}

void SceneManager::SetRuntimeWorldRetirementCallbacks(std::function<void(uint64_t)> begin,
                                                      std::function<void(uint64_t)> finish)
{
    m_runtimeWorldBeginRetirementCallback = std::move(begin);
    m_runtimeWorldRetirementCallback = std::move(finish);
}

bool SceneManager::FinishRuntimeWorldRetirement(uint64_t id)
{
    const auto it = std::find_if(m_retiringWorlds.begin(), m_retiringWorlds.end(),
                                 [id](const auto &world) { return world->id == id; });
    if (it == m_retiringWorlds.end())
        throw std::invalid_argument("RuntimeWorld has not begun retirement");
    const auto &world = **it;
    if (world.executionScopes || world.lifecycle.runtimeLifecycleFrameOpen || !world.scenes.loaded.empty() ||
        world.scenes.persistent)
        throw std::logic_error("RuntimeWorld callbacks and scenes must retire before its domain");
    if (!world.retirementScenesComplete)
        throw std::logic_error("RuntimeWorld scene retirement has not completed");
    if (!PhysicsWorld::Instance().CanRetireDomain(world))
        return false;
    {
        const WorldExecutionScope scope(it->get());
        if (m_runtimeWorldRetirementCallback)
            m_runtimeWorldRetirementCallback(id);
    }
    world.handle->state = world.handle->retirementOutcome;
    if (m_activeManagementSession && world.handle->managementSession == m_activeManagementSession)
        m_terminalWorldHandles.push_back(world.handle);
    m_retiringWorlds.erase(it);
    return true;
}

bool SceneManager::CollectRetiredRuntimeWorlds()
{
    std::vector<uint64_t> ids;
    for (const auto &world : m_retiringWorlds)
        ids.push_back(world->id);
    for (uint64_t id : ids) {
        if (!RetireRuntimeWorldScenes(id))
            continue;
        if (m_runtimeFrameWork && m_runtimeFrameWork->IsActive() && m_runtimeFrameWork->Remaining() <= 0)
            break;
        FinishRuntimeWorldRetirement(id);
    }
    return m_retiringWorlds.empty();
}

void SceneManager::EnsureAuthoringWorld()
{
    if (m_authoringWorld) {
        RefreshThreadDefaultRandomStorage();
        return;
    }
    m_authoringWorld = std::make_unique<RuntimeWorld>();
    m_authoringWorld->random = Random::ToolStorage();
    RefreshThreadDefaultRandomStorage();
#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
    m_editorCameraObject = std::make_unique<GameObject>("Editor Camera");
    m_editorCameraComponent = m_editorCameraObject->AddComponent<Camera>();
    m_editorCamera.SetCamera(m_editorCameraComponent);
    m_editorCamera.Reset();
#endif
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

void SceneManager::PublishPhysicsTransformsToRenderer() noexcept
{
    PhysicsECSStore::Instance().NotifyCollisionSceneChanged();
    auto &world = CurrentWorld();
    world.transformPublicationPending = true;
    ++world.render.renderTransformRevision;
    if (world.render.renderTransformRevision == 0)
        world.render.renderTransformRevision = 1;
}

void SceneManager::PublishPhysicsStateToRenderer()
{
    const auto publication = PhysicsWorld::Instance().PublishRenderPoses();
    m_lastFrameProfile.rigidbodySyncCandidates += static_cast<double>(publication.syncedBodies);
    m_lastFrameProfile.interpolationCandidates += static_cast<double>(publication.interpolatedBodies);
}

void SceneManager::NotifyPhysicsPresentation()
{
    InvalidatePhysicsSkeletonPoses();
    PublishPhysicsTransformsToRenderer();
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

    // Note: We do NOT auto-assign the editor camera as mainCamera.
    // mainCamera == nullptr means "no game camera assigned" — the Game View
    // will show a placeholder. Scene View always uses the editor camera
    // via SceneRenderBridge / EditorCameraController, independent of mainCamera.
}

float SceneManager::ConsumeFrameDeltaTime(RuntimeWorld &world, float deltaTime) const noexcept
{
    if (!world.simulation.resetDeltaTimeOnNextFrame)
        return deltaTime;
    // A transition inside this Host may spend time loading after the Host's
    // delta was sampled. Discard that interval only for the affected World.
    if (m_runtimeFrameWork && m_runtimeFrameWork->IsActive() &&
        world.simulation.deltaResetHostOpportunity == m_runtimeFrameWork->Opportunity())
        return 0.0f;
    world.simulation.resetDeltaTimeOnNextFrame = false;
    world.simulation.deltaResetHostOpportunity = 0;
    return 0.0f;
}

void SceneManager::StartRuntimeClock()
{
    auto &world = CurrentWorld();
    m_startupTime = std::chrono::steady_clock::now();
    world.simulation.timeScale = 1.0f;
    ResetFrameTime();
}

void SceneManager::ResetFrameTime()
{
    auto &world = CurrentWorld();
    world.ClearPendingFrames();
    CloseRuntimeFrame(false);
    world.frame.stepInput.reset();
    world.frame.stepLogicalFrameTarget = 0;
    world.simulation.frameTime = {};
    world.simulation.frameTimeSmoother.Reset();
}

void SceneManager::ResetFrameDelta()
{
    auto &world = CurrentWorld();
    world.simulation.resetDeltaTimeOnNextFrame = true;
    world.simulation.deltaResetHostOpportunity =
        m_runtimeFrameWork && m_runtimeFrameWork->IsActive() ? m_runtimeFrameWork->Opportunity() : 0;
    if (world.frame.phase == RuntimeWorld::FramePhase::Idle) {
        world.simulation.frameTime.deltaTime = 0.0f;
        world.simulation.frameTime.unscaledDeltaTime = 0.0f;
        world.simulation.frameTime.smoothDeltaTime = 0.0f;
    }
    world.simulation.frameTimeSmoother.Reset();
}

void SceneManager::AdvanceFrameTime(float unscaledDeltaTime, float scaledDeltaTime)
{
    auto &world = CurrentWorld();
    world.simulation.frameTime.deltaTime = scaledDeltaTime;
    world.simulation.frameTime.unscaledDeltaTime = unscaledDeltaTime;
    world.simulation.frameTime.smoothDeltaTime = world.simulation.frameTimeSmoother.Advance(scaledDeltaTime);
    world.simulation.frameTime.time += static_cast<double>(scaledDeltaTime);
    world.simulation.frameTime.unscaledTime += static_cast<double>(unscaledDeltaTime);
    ++world.simulation.frameTime.frameCount;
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
    return !m_runtimeFrameWork || (m_runtimeFrameWork->IsAccepting() &&
                                   (!CurrentWorld().simulation.isPlaying || !m_runtimeFrameWork->IsActive() ||
                                    m_runtimeFrameWork->ServiceRemaining() > 0));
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
    for (const auto &world : m_runtimeWorlds)
        world->frame.automaticCompletionOpportunity = 0;
    FrameWorkSource source;
    source.describe = [this] { return DescribeRuntimeFrames(); };
    source.advance = [this](bool gpu, uint64_t worldId) { return AdvanceRuntimeFrame(gpu, worldId); };
    m_runtimeFrameSource = work.AddSource(std::move(source));
}

void SceneManager::UnbindRuntimeFrameWork() noexcept
{
    if (m_runtimeFrameWork && m_runtimeFrameSource)
        m_runtimeFrameWork->RemoveSource(m_runtimeFrameSource);
    m_runtimeFrameSource = 0;
    m_runtimeFrameWork = nullptr;
}

FrameWorkFacts SceneManager::DescribeRuntimeFrames()
{
    const bool early = !m_runtimeFrameWork->IsLate();
    const bool serviceWorlds = !early || m_runtimeFrameWork->IsRequiredService();
    auto &physics = PhysicsWorld::Instance();
    FrameWorkFacts facts;
    if (physics.HasReadyInxPhyGpuBatch()) {
        facts.pending = true;
        facts.host = {0, 0, true, early};
        return facts;
    }
    const auto eligible = [&](const auto &world) {
        if (world->handle->state == "failed")
            return false;
        const bool failed = world->simulation.fixedPhase == RuntimeWorld::FixedPhase::Failed;
        const bool step = world->simulation.isPaused && world->simulation.pausedStepPending;
        const bool frame = !world->simulation.isPaused &&
                           (world->frame.phase != RuntimeWorld::FramePhase::Idle || !world->frame.pending.empty());
        if (!world->simulation.isPlaying || (!failed && !step && !frame && !world->pausedAuthor.Pending()))
            return false;
        facts.pending = true;
        if (failed)
            return true;
        if (!serviceWorlds)
            return false;
        if (world->frame.phase == RuntimeWorld::FramePhase::Idle && !world->pausedAuthor.Pending() &&
            !CanAdmitRuntimeFrame(*world))
            return false;
        return !world->physics->HasUnsealedGpuWork() && !IsRuntimeFrameWaitingForPhysics(*world);
    };
    const auto end = m_runtimeWorlds.end();
    const auto cursor = m_runtimeWorlds.begin() + PublishedWorldSlot(m_nextRuntimeWorldId);
    const auto first = cursor == end ? m_runtimeWorlds.begin() : cursor;
    auto selected = std::find_if(first, end, eligible);
    if (selected == end) {
        selected = std::find_if(m_runtimeWorlds.begin(), first, eligible);
        if (selected == first) {
            if (serviceWorlds && physics.HasQueuedInxPhyGpuWork())
                facts.host = {0, 0, true, early};
            return facts;
        }
    }
    facts.host = {(*selected)->id, 0, true, early};
    return facts;
}

bool SceneManager::AdvanceRuntimeFrame(bool gpu, uint64_t worldId)
{
    auto *work = m_runtimeFrameWork;
    if (gpu || !work || !work->IsActive() || !work->IsAccepting() || work->ServiceRemaining() <= 0)
        return false;
    auto &physics = PhysicsWorld::Instance();
    const bool serviceWorlds = work->IsLate() || work->IsRequiredService();
    bool progressed = false;
    if (!worldId) {
        using BatchProgress = PhysicsWorld::GpuSceneBatchProgress;
        const auto batch = physics.AdvanceReadyInxPhyGpuBatch();
        if (batch == BatchProgress::None)
            return serviceWorlds && physics.DispatchQueuedInxPhyGpuWork();
        if (batch == BatchProgress::Advanced || m_runtimeFrameWork != work || !serviceWorlds)
            return true;
        // Resume worlds whose receipt settled in this service visit.
        progressed = true;
    }
    // Serve the ready members of a native GPU batch in one owner visit. Each
    // member still owns its logical phases and the owner accounts for the
    // whole visit against the current host budget.
    const auto revision = m_publishedWorldOrderRevision;
    const size_t count = m_runtimeWorlds.size();
    size_t slot = PublishedWorldSlot(worldId);
    if (slot == count)
        slot = PublishedWorldSlot(m_nextRuntimeWorldId);
    if (slot == count)
        slot = 0;
    for (size_t remaining = count; remaining != 0; --remaining) {
        if (m_runtimeFrameWork != work || !work->IsActive() || !work->IsAccepting() || work->ServiceRemaining() <= 0)
            return progressed;
        auto *world = m_runtimeWorlds[slot].get();
        slot = slot + 1 == count ? 0 : slot + 1;
        if (!world->simulation.isPlaying || world->handle->state == "failed")
            continue;
        if (world->simulation.fixedPhase == RuntimeWorld::FixedPhase::Failed) {
            // A GPU receipt may fail outside this World's execution scope. Its
            // observer pauses the solver; this ordinary Host quantum reports the
            // retained failure without admitting or replaying another Fixed.
            const WorldExecutionScope scope(world);
            world->handle->error = "The physical step failed; stop Play before restarting the simulation";
            world->handle->state = "failed";
            world->handle->retirementOutcome = "failed";
            world->handle->pendingPrimary = false;
            world->simulation.isPaused = true;
            world->simulation.isStepping = false;
            world->simulation.pausedStepPending = false;
            world->simulation.stepFrameOpen = false;
            world->frame.stepInput.reset();
            world->frame.stepLogicalFrameTarget = 0;
            world->ClearPendingFrames();
            INXLOG_ERROR("World ", world->id, " physical step ", world->simulation.fixedStepIndex,
                         " failed before publication; last complete Fixed ", world->simulation.publishedFixedStepIndex,
                         ". ", world->handle->error);
            // Keep the Scene and its last complete display publication available
            // until normal Stop retires this World and restores the authored graph.
            RuntimeLifecycleScopeEnd lifecycleEnd{*world, m_runtimeLifecycleEnd};
            CloseRuntimeFrame(false);
            return true;
        }
        const bool step = world->simulation.isPaused && world->simulation.pausedStepPending;
        const bool frame = !world->simulation.isPaused &&
                           (world->frame.phase != RuntimeWorld::FramePhase::Idle || !world->frame.pending.empty());
        if (!step && !frame && !world->pausedAuthor.Pending())
            continue;
        if (world->frame.phase == RuntimeWorld::FramePhase::Idle && !world->pausedAuthor.Pending() &&
            !CanAdmitRuntimeFrame(*world))
            continue;
        const auto &admission = world->physics->nativeFixedAdmission;
        if (world->physics->HasUnsealedGpuWork())
            continue; // Finish collecting other worlds before sealing their shared work.
        if (!serviceWorlds || IsRuntimeFrameWaitingForPhysics(*world))
            continue;
        const bool nativeFixed = m_runtimeFrameBarrierTracksWorldWork && m_runtimeResultConsumerTracksWorldWork &&
                                 !world->lifecycle.HasTransformConsumers() &&
                                 !world->frame.hadRuntimeLifecycleScope &&
                                 !world->lifecycle.runtimeLifecycleWorkAvailable &&
                                 !world->lifecycle.runtimePhysicsPreparationPending &&
                                 !world->lifecycle.runtimeResultConsumersPresent;
        const bool resumedFixed = nativeFixed && admission.has_value();
        const WorldExecutionScope scope(world);
        m_nextRuntimeWorldId = m_runtimeWorlds[slot]->id;
        const auto cursor = [&] {
            return std::make_tuple(
                world->frame.phase, world->frame.generation, world->frame.sceneCursor, world->frame.pending.size(),
                world->simulation.fixedPhase, world->simulation.fixedStepIndex,
                world->simulation.completedFixedStepIndex, world->simulation.publishedFixedStepIndex,
                world->simulation.runtimeFrameCount, world->simulation.pausedStepPending, world->physics->fixedGpuPhase,
                bool(world->physics->nativeEdit || world->physics->nativeTopology ||
                     world->physics->nativeTopologyQueued), world->physics->stepPending,
                world->physics->stepCompleted, world->physics->solverStarted, world->pausedAuthor.requested,
                world->pausedAuthor.published);
        };
        const auto before = cursor();
        const auto progress = work->ProgressSerial();
        const bool published = ServiceCurrentWorldFrame();
        const bool externalProgress = work->ProgressSerial() != progress;
        if (revision != m_publishedWorldOrderRevision)
            return true;
        if (m_runtimeFrameWork != work || !work->IsAccepting())
            return progressed || published || externalProgress;
        if (published || externalProgress || cursor() != before) {
            progressed = true;
            // A script, an author publication or newly woken work may change
            // the scheduler's choices before the next World advances.
            if (externalProgress || (!resumedFixed && !(nativeFixed && admission)))
                return true;
        }
    }
    // The visit has finished admitting ready Worlds. Seal their shared batch
    // now, while this service opportunity still has host budget, and immediately
    // submit newly admitted required batches so GPU physics overlaps the frame.
    const bool dispatched =
        serviceWorlds && work->IsAccepting() && work->ServiceRemaining() > 0 && physics.DispatchQueuedInxPhyGpuWork();
    if (dispatched)
        physics.ServiceAdmittedGpuBatches();
    return progressed || dispatched;
}

void SceneManager::SetRuntimeInputCallback(std::function<void()> callback)
{
    m_runtimeInput = std::move(callback);
}

double SceneManager::GetQueuedSimulationSeconds() const noexcept
{
    const auto *world = QueryWorld();
    if (!world)
        return 0.0;
    double seconds = world->queuedAutomaticSeconds;
    for (const auto &record : world->frame.pending)
        if (!record.automaticHost)
            seconds += double(record.deltaTime) * record.explicitFrames;
    return seconds;
}

void SceneManager::SetRuntimeFramePublicationCallbacks(std::function<bool(RuntimeWorld &)> publish,
                                                       std::function<void(uint64_t)> retire,
                                                       std::function<bool(RuntimeWorld &)> pausedAuthor)
{
    m_runtimeFramePublication = std::move(publish);
    m_runtimeFrameRetirement = std::move(retire);
    m_pausedAuthorPublication = std::move(pausedAuthor);
}

void SceneManager::BeginPresentationAssetObservation()
{
    auto &world = CurrentWorld();
    const auto graph = AssetDependencyGraph::Current();
    if (!graph || !world.simulation.isPlaying)
        return;
    const auto owner = std::string("world-presentation:") + std::to_string(world.id);
    graph->ClearRuntimeDependenciesOf(owner);
    graph->SetRuntimeContentCallback(owner, [weak = std::weak_ptr<RuntimeWorldHandle>(world.handle)] {
        const auto handle = weak.lock();
        if (!handle || handle->destroyRequested)
            return;
        auto &manager = SceneManager::Instance();
        if (auto *world = manager.FindRuntimeWorld(handle->id)) {
            const WorldExecutionScope scope(world);
            manager.RequestPausedAuthorPresentation();
        }
    });
}

void SceneManager::ObservePresentationAsset(const std::string &guid)
{
    const auto &world = CurrentWorld();
    if (guid.empty() || !world.simulation.isPlaying)
        return;
    if (const auto graph = AssetDependencyGraph::Current())
        graph->AddRuntimeDependency(std::string("world-presentation:") + std::to_string(world.id), guid);
}

void SceneManager::NotifyAuthorPresentationChanged(GameObject *owner)
{
    if (owner) {
        auto *source = owner->GetScene() ? owner->GetScene()->GetRuntimeWorld() : nullptr;
        if (!source)
            return;
        const WorldExecutionScope scope(source);
        RequestPausedAuthorPresentation();
        return;
    }
    // Global resource/UI policy edits notify the current owners at the edit event.
    for (const auto id : GetRuntimeWorldIds()) {
        const WorldExecutionScope scope(FindRuntimeWorld(id));
        RequestPausedAuthorPresentation();
    }
}

void SceneManager::RequestPausedAuthorPresentation()
{
    if (!m_pausedAuthorPublication)
        return;
    auto &world = CurrentWorld();
    if (world.simulation.isPlaying && (world.simulation.isPaused || world.pausedAuthor.Pending()) &&
        !world.simulation.isStepping && !world.handle->destroyRequested)
        ++world.pausedAuthor.requested;
}

bool SceneManager::ServicePausedAuthorPresentation()
{
    auto &world = CurrentWorld();
    if (!world.pausedAuthor.Pending())
        return true;
    auto &physics = PhysicsWorld::Instance();
    if (!CanContinueRuntimeFrame() || !physics.ServicePausedAuthorPresentation())
        return false;
    if (physics.IsFixedPublicationHeld(*world.physics))
        return true; // Resume the held Fixed before consuming this author request.
    const auto serial = world.pausedAuthor.requested;
    const auto epoch = world.simulation.simulationEpoch;
    const auto publish = m_pausedAuthorPublication;
    if (!publish)
        return false;
    // Observation only: no EndRuntimeFrame, gameplay, contact delivery or clock.
    if (!publish(world) || world.handle->destroyRequested || world.simulation.simulationEpoch != epoch ||
        world.pausedAuthor.requested != serial)
        return false;
    world.pausedAuthor.published = serial;
    ReportRuntimeFrameProgress();
    return true;
}

bool SceneManager::TryPublishRuntimeFrame()
{
    auto &world = CurrentWorld();
    if (world.frame.phase != RuntimeWorld::FramePhase::Publish || !CanContinueRuntimeFrame())
        return false;
    const auto admittedState = GetSimulationState();
    const auto publish = m_runtimeFramePublication;
    if (publish && !world.render.initialPhysicsPosesReady)
        world.render.initialPhysicsPosesReady = world.simulation.publishedFixedStepIndex != 0 ||
                                                PhysicsWorld::Instance().ServiceInitialRenderPoses();
    const bool publishView = publish && world.render.initialPhysicsPosesReady;
    if (publish && !publishView) {
        // Automatic Play can finish a logical frame while the first display
        // poses are prepared. Explicit steps own the matching render snapshot.
        if (!world.inputTimeline || !world.inputTimeline->automaticFrame || world.simulation.stepFrameOpen)
            return false;
    } else {
        PublishSkeletonPoses();
        if (publishView && !publish(world))
            return false;
    }
    if (GetSimulationState() != admittedState)
        return false;
    CloseRuntimeFrame(true);
    if (publishView)
        EmitRuntimeFrameBarrier(RuntimeFrameBarrier::SnapshotPublication);
    return GetSimulationState() == admittedState;
}

void SceneManager::FinishStepPresentation(bool completeStep)
{
    if (completeStep && CurrentWorld().simulation.stepFrameOpen && !CurrentWorld().simulation.pausedStepPending &&
        CurrentWorld().frame.phase == RuntimeWorld::FramePhase::Idle &&
        (!m_runtimeFramePresentation || m_runtimeFramePresentation(CurrentWorld())))
        CurrentWorld().simulation.stepFrameOpen = false;
}

void SceneManager::FinishReadyStepPresentations()
{
    for (const auto &world : m_runtimeWorlds) {
        if (!world->simulation.stepFrameOpen || world->simulation.pausedStepPending)
            continue;
        const WorldExecutionScope scope(world.get());
        FinishStepPresentation(true);
    }
}

void SceneManager::RecordHostFrame(RuntimeWorld &world, float deltaTime, bool automaticHost)
{
    if (!world.simulation.isPlaying || world.simulation.isPaused ||
        (world.scenes.loaded.empty() && !world.scenes.persistent))
        return;
    const auto *primary = GetPrimaryRuntimeWorld();
    auto input = InputManager::Instance().CaptureWorldFrame(world.id, primary ? primary->id : m_authoringWorld->id);
    const auto &simulation = world.simulation;
    // Pending Host samples describe one upcoming game frame. Keep its input
    // boundaries even after its scaled time has reached maximumDeltaTime.
    const float scaledTime = std::clamp(deltaTime * simulation.timeScale, 0.0f, simulation.maxFixedDeltaTime);
    RuntimeWorld::FrameAdmission admission{deltaTime, scaledTime, std::move(input), automaticHost};
    if (automaticHost) {
        if (!world.frame.pending.empty() && world.frame.pending.back().automaticHost) {
            auto &pending = world.frame.pending.back();
            const double previous = pending.deltaTime;
            pending.AppendAutomatic(admission, simulation.maxFixedDeltaTime);
            world.queuedAutomaticSeconds += pending.deltaTime - previous;
            return;
        }
        world.queuedAutomaticSeconds += scaledTime;
    } else if (!world.frame.pending.empty() && world.frame.pending.back().AppendIdenticalExplicit(admission)) {
        return;
    }
    world.frame.pending.push_back(std::move(admission));
}

bool SceneManager::CanAdmitRuntimeFrame(const RuntimeWorld &world) const noexcept
{
    // Publication in late service after DrawFrame owns the next render
    // decision. Even an early publication uses this Host's logical turn.
    if (m_runtimeHasRenderOpportunity && world.frame.awaitingRenderDecision)
        return false;
    if (m_runtimeFramePeriod > 0 && !world.simulation.isPaused && !world.frame.pending.empty() &&
        world.frame.pending.front().automaticHost && m_runtimeFrameNow < world.frame.nextAutomaticStart)
        return false;
    return !m_runtimeFrameWork || !m_runtimeFrameWork->IsActive() ||
           world.frame.automaticCompletionOpportunity != m_runtimeFrameWork->Opportunity();
}

void SceneManager::FinishRuntimeRenderOpportunity(const std::function<bool(const RuntimeWorld &)> &acceptsNextFrame)
{
    for (const auto &world : m_runtimeWorlds) {
        auto &frame = world->frame;
        if (!frame.awaitingRenderDecision || (acceptsNextFrame && !acceptsNextFrame(*world)))
            continue;
        frame.awaitingRenderDecision = false;
        if (m_runtimeFramePeriod > 0)
            frame.automaticRenderReadyTime = GameFrameClockSeconds();
    }
}

void SceneManager::AdmitRuntimeFrame(RuntimeWorld::FrameAdmission admission)
{
    auto &world = CurrentWorld();
    ++world.frame.generation;
    world.frame.logicMilliseconds = 0;
    world.frame.phase = RuntimeWorld::FramePhase::Input;
    world.frame.phaseScenes.clear();
    world.frame.sceneCursor = 0;
    world.frame.updateStarted = false;
    world.frame.animationStarted = false;
    world.frame.lateStarted = false;
    world.frame.hadRuntimeLifecycleScope = false;
    auto &input = InputManager::Instance();
    const auto previous = input.GetWorldExternalInput(world.id);
    AdvanceFrameTime(static_cast<float>(admission.unscaledDeltaTime), static_cast<float>(admission.deltaTime));
    world.frame.input = input.BeginWorldFrameInput(world.id, admission.LatestInput(), world.simulation.frameTime.frameCount);
    if (admission.automaticHost) {
        auto &frame = world.frame;
        if (m_runtimeHasRenderOpportunity && frame.lastAutomaticStart > 0) {
            const double elapsed = m_runtimeFrameNow - frame.lastAutomaticStart;
            // Count only time for which the preceding render decision was settled
            // and the next start was still gated by the configured frame cadence.
            const double ready = frame.automaticRenderReadyTime;
            const double waited = ready > 0
                                      ? (std::max)(0.0, (std::min)(m_runtimeFrameNow, frame.nextAutomaticStart) - ready)
                                      : 0.0;
            frame.interval = GameFrameInterval{elapsed - waited, waited, m_runtimeFrameVSync};
        }
        frame.lastAutomaticStart = m_runtimeFrameNow;
        frame.automaticRenderReadyTime = 0;
        if (m_runtimeFramePeriod > 0) {
            auto &next = frame.nextAutomaticStart;
            // Preserve the display phase through ordinary scheduling jitter.
            // A missed interval permits only one new game frame.
            next = next > 0 && next + m_runtimeFramePeriod > m_runtimeFrameNow
                       ? next + m_runtimeFramePeriod
                       : m_runtimeFrameNow + m_runtimeFramePeriod;
        }
        if (!world.inputTimeline) {
            world.inputTimeline = std::make_unique<RuntimeWorld::InputTimeline>();
            world.inputTimeline->acceptedTime = world.simulation.fixedTimeAccumulator;
            world.inputTimeline->held = previous ? previous : admission.input;
            world.inputTimeline->latest = world.inputTimeline->held;
        }
        auto &timeline = *world.inputTimeline;
        timeline.automaticFrame = true;
        timeline.zeroScaledFrame = admission.deltaTime == 0;
        timeline.fixedInput.reset();
        const auto first = timeline.zeroScaledFrame ? admission.LatestInput() : timeline.latest;
        const double inputStart = timeline.acceptedTime;
        std::vector<InputFrameLease> initial;
        std::vector<InputFrameLease> updates;
        const auto appendInput = [&](double offset, const InputFrameLease &sample, bool deliverEvents) {
            const double time = inputStart + offset;
            if (!deliverEvents && !timeline.points.empty() && !timeline.points.back().deliverEvents &&
                timeline.points.back().time == time)
                timeline.points.back().input = sample;
            else
                timeline.points.push_back({time, sample, deliverEvents});
            timeline.latest = sample;
            if (timeline.lastUpdateSource != sample->sampleIdentity) {
                updates.push_back(sample);
                timeline.lastUpdateSource = sample->sampleIdentity;
            }
        };
        appendInput(admission.firstInputTime, admission.input, admission.firstInputTime > 0);
        for (const auto &sample : admission.laterInputs)
            appendInput(sample.time, sample.input, sample.deliverEvents);
        timeline.acceptedTime += admission.deltaTime;
        if (timeline.lastInitialSource != first->sampleIdentity)
            initial.push_back(first);
        timeline.lastInitialSource = first->sampleIdentity;
        world.frame.input = input.ComposeWorldInput(world.id, first, initial, world.simulation.frameTime.frameCount);
        timeline.updateInput =
            input.ComposeWorldInput(world.id, timeline.latest, updates, world.simulation.frameTime.frameCount);
    } else {
        world.frame.ResetAutomaticTiming();
        world.inputTimeline.reset();
    }
    world.simulation.fixedTimeAccumulator += admission.deltaTime;
}

void SceneManager::BeginRuntimePhaseScenes()
{
    auto &world = CurrentWorld();
    world.frame.phaseScenes.clear();
    for (const auto &scene : world.scenes.loaded)
        if (scene)
            world.frame.phaseScenes.push_back(scene->GetWorldId());
    if (world.scenes.persistent)
        world.frame.phaseScenes.push_back(world.scenes.persistent->GetWorldId());
    world.frame.sceneCursor = 0;
}

bool SceneManager::BeginRuntimeLifecycleFrame()
{
    auto &world = CurrentWorld();
    const bool tracked = m_runtimeFrameBarrierTracksWorldWork && m_runtimeResultConsumerTracksWorldWork;
    const bool useScheduler = m_runtimeLifecycleSchedulerEnabled &&
                              (world.lifecycle.runtimeLifecycleWorkAvailable ||
                               world.lifecycle.runtimeResultConsumersPresent || (!tracked && HasPendingFixedStep()));
    if ((useScheduler || (m_runtimeLifecycleSchedulerEnabled && world.frame.hadRuntimeLifecycleScope)) &&
        !world.lifecycle.runtimeLifecycleFrameOpen) {
        world.frame.hadRuntimeLifecycleScope = true;
        world.lifecycle.runtimeLifecycleFrameOpen = true;
        if (auto callback = m_runtimeLifecycleBegin)
            callback();
    }
    return useScheduler;
}

void SceneManager::CloseRuntimeFrame(bool completed)
{
    auto &world = CurrentWorld();
    auto &frame = world.frame;
    if (completed) {
        ++world.simulation.runtimeFrameCount;
        if (world.inputTimeline && world.inputTimeline->automaticFrame && m_runtimeFrameWork &&
            m_runtimeFrameWork->IsActive()) {
            frame.automaticCompletionOpportunity = m_runtimeFrameWork->Opportunity();
            frame.awaitingRenderDecision = m_runtimeHasRenderOpportunity;
        }
    } else {
        ++frame.generation;
        frame.awaitingRenderDecision = false;
    }
    if (world.inputTimeline && world.inputTimeline->zeroScaledFrame) {
        auto &timeline = *world.inputTimeline;
        while (!timeline.points.empty() && !timeline.points.back().deliverEvents &&
               timeline.points.back().time == timeline.acceptedTime)
            timeline.points.pop_back();
        if (!timeline.held || timeline.held->sampleIdentity != timeline.latest->sampleIdentity)
            timeline.points.push_back({timeline.acceptedTime, timeline.latest, false});
    }
    frame.phase = RuntimeWorld::FramePhase::Idle;
    frame.input.reset();
    frame.phaseScenes.clear();
    frame.sceneCursor = 0;
    frame.hadRuntimeLifecycleScope = false;
}

void SceneManager::Update(float deltaTime)
{
    UpdateHostFrame(deltaTime);
    UpdateCurrentWorld(deltaTime);
}

void SceneManager::UpdateHostFrame(float deltaTime)
{
    const InputReadScope hostInput({}, 0);
    m_lastFrameProfile = {};

#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
    auto t0 = ProfileClock::now();
    UpdateCapturedEditorCamera(m_editorCamera, deltaTime);
    m_lastFrameProfile.editorCameraMs += ProfileMsSince(t0);
#else
    auto t0 = ProfileClock::now();
#endif
}

void SceneManager::UpdateCurrentWorld(float deltaTime)
{
    const WorldExecutionScope worldScope(&CurrentWorld());
    auto &world = CurrentWorld();
    if (!ServicePausedAuthorPresentation())
        return;
    const InputReadScope hostInput({}, 0);
    const auto admittedState = GetSimulationState();
    auto t0 = ProfileClock::now();
    if (world.simulation.pausedStepPending && world.simulation.isPlaying && world.simulation.isPaused) {
        ContinuePausedStep();
        return;
    }

    if (!world.simulation.isPlaying && !world.scenes.loaded.empty()) {
        const bool useRuntimeScheduler =
            m_runtimeLifecycleSchedulerEnabled && world.lifecycle.runtimeLifecycleWorkAvailable;
        if (useRuntimeScheduler) {
            world.lifecycle.runtimeLifecycleFrameOpen = true;
            if (auto callback = m_runtimeLifecycleBegin)
                callback();
        }

        t0 = ProfileClock::now();
        for (const auto &scene : world.scenes.loaded) {
            if (GetSimulationState() != admittedState)
                return;
            if (scene)
                scene->EditorUpdate(deltaTime);
        }
        m_lastFrameProfile.editorUpdateMs += ProfileMsSince(t0);

        if (useRuntimeScheduler && (world.lifecycle.runtimeLifecycleUpdateCount > 0 ||
                                    world.lifecycle.runtimeLifecycleAnimationUpdateCount > 0 ||
                                    world.lifecycle.runtimeLifecycleLateUpdateCount > 0)) {
            if (auto callback = m_runtimeLifecycleEditorUpdate)
                callback(deltaTime);
        }
        if (GetSimulationState() != admittedState)
            return;
    }

    RecordHostFrame(world, deltaTime);
    ContinueRuntimeUpdate();
}

void SceneManager::ContinueRuntimeUpdate()
{
    if (!ServicePausedAuthorPresentation())
        return;
    auto &world = CurrentWorld();
    if (!world.simulation.isPlaying || (world.simulation.isPaused && !world.simulation.isStepping) ||
        !CanContinueRuntimeFrame())
        return;
    if (world.frame.phase == RuntimeWorld::FramePhase::Idle) {
        if (world.frame.pending.empty() || !CanAdmitRuntimeFrame(world))
            return;
        auto &pending = world.frame.pending.front();
        RuntimeWorld::FrameAdmission admission;
        if (pending.explicitFrames > 1) {
            --pending.explicitFrames;
            admission = pending;
            admission.explicitFrames = 1;
        } else {
            admission = std::move(pending);
            world.frame.pending.pop_front();
        }
        if (admission.automaticHost)
            world.queuedAutomaticSeconds =
                (std::max)(0.0, world.queuedAutomaticSeconds - admission.deltaTime);
        AdmitRuntimeFrame(std::move(admission));
    }
    if (world.frame.phase == RuntimeWorld::FramePhase::Ready ||
        world.frame.phase == RuntimeWorld::FramePhase::Complete ||
        world.frame.phase == RuntimeWorld::FramePhase::Publish || world.frame.phase == RuntimeWorld::FramePhase::Late)
        return;
    const InputReadScope inputScope(world.frame.input, world.id);
    const auto admittedState = GetSimulationState();
    if (world.frame.phase == RuntimeWorld::FramePhase::Input) {
        world.frame.phase = RuntimeWorld::FramePhase::Fixed;
        if (auto callback = m_runtimeInput)
            callback();
        if (GetSimulationState() != admittedState || !CanContinueRuntimeFrame())
            return;
    }
    for (const auto &scene : world.scenes.loaded) {
        if (!CanContinueRuntimeFrame())
            return;
        if (scene)
            scene->ProcessPendingStarts();
        if (GetSimulationState() != admittedState)
            return;
    }
    if (world.scenes.persistent)
        world.scenes.persistent->ProcessPendingStarts();
    if (GetSimulationState() != admittedState || !CanContinueRuntimeFrame())
        return;
    const bool useRuntimeScheduler = BeginRuntimeLifecycleFrame();
    if (GetSimulationState() != admittedState)
        return;
    if (world.frame.phase == RuntimeWorld::FramePhase::Fixed) {
        const bool automatic = world.inputTimeline && world.inputTimeline->automaticFrame;
        int64_t lastFixedCost = 0;
        while (HasPendingFixedStep() || world.simulation.fixedTimeAccumulator >= world.simulation.fixedTimeStep) {
            // Allow a logical frame to publish before spending its next host
            // opportunity on additional Fixed catch-up. Leave the debt and
            // the corresponding input samples intact for the next frame.
            if (lastFixedCost != 0 && m_runtimeFrameWork->IsAccepting() &&
                m_runtimeFrameWork->ServiceRemaining() < lastFixedCost)
                break;
            const auto begin = automatic && m_runtimeFrameWork && m_runtimeFrameWork->IsActive()
                                   ? ProfileClock::now() : ProfileClock::time_point{};
            if (!CanContinueRuntimeFrame() || !RunFixedSimulationStep(useRuntimeScheduler, admittedState))
                return;
            if (begin != ProfileClock::time_point{} && m_runtimeFrameWork && m_runtimeFrameWork->IsActive())
                lastFixedCost = std::chrono::duration_cast<std::chrono::nanoseconds>(ProfileClock::now() - begin).count();
        }
        if (automatic)
            world.frame.input = world.inputTimeline->updateInput;
        world.frame.phase = RuntimeWorld::FramePhase::Update;
        BeginRuntimePhaseScenes();
        EmitRuntimeFrameBarrier(RuntimeFrameBarrier::TransformResolve);
        if (GetSimulationState() != admittedState)
            return;
    }
    if (world.frame.phase != RuntimeWorld::FramePhase::Update || !CanContinueRuntimeFrame())
        return;
    const InputReadScope updateInputScope(world.frame.input, world.id);
    const RuntimeLogicPhaseProfile phaseProfile{world.frame, m_lastFrameProfile.gameplayUpdateMs};
    if (!world.frame.updateStarted) {
        world.frame.updateStarted = true;
        if (useRuntimeScheduler && world.lifecycle.runtimeLifecycleUpdateCount > 0)
            if (auto callback = m_runtimeLifecycleUpdate)
                callback(world.simulation.frameTime.deltaTime);
    }
    if (GetSimulationState() != admittedState || !RuntimeResultsReady(RuntimeFrameBarrier::UpdateScript))
        return;
    while (world.frame.sceneCursor < world.frame.phaseScenes.size()) {
        if (!CanContinueRuntimeFrame())
            return;
        if (auto *scene = GetSceneByWorldId(world.frame.phaseScenes[world.frame.sceneCursor]))
            scene->Update(world.simulation.frameTime.deltaTime);
        if (GetSimulationState() != admittedState || !CanContinueRuntimeFrame())
            return;
        ++world.frame.sceneCursor;
    }
    if (!TransformECSStore::Instance().IsFrameCacheActive())
        FlushPersistentPromotions();
    world.frame.phase = RuntimeWorld::FramePhase::Late;
    BeginRuntimePhaseScenes();
}

void SceneManager::EnsurePhysicsQueriesCurrent()
{
    auto &world = CurrentWorld();
    if (HasPendingFixedStep() && !world.simulation.fixedExecuting) {
        PhysicsWorld::Instance().CompletePendingStep();
    }
    if (world.scenes.loaded.empty() && !world.scenes.persistent)
        return;
    FlushPendingBroadphase();
    // Outside an advancing Play, author moves are zero-dt teleports.
    const auto &simulation = world.simulation;
    const bool advancing = simulation.isPlaying && (!simulation.isPaused || simulation.isStepping);
    SyncCollidersToPhysics(advancing ? GetFixedTimeStep() : 0.0f);
}

void SceneManager::ContinueRuntimeLateUpdate()
{
    if (CurrentWorld().pausedAuthor.Pending())
        return;
    auto &world = CurrentWorld();
    if (!world.simulation.isPlaying || (world.simulation.isPaused && !world.simulation.isStepping) ||
        world.frame.phase != RuntimeWorld::FramePhase::Late || HasPendingFixedStep() || !CanContinueRuntimeFrame())
        return;
    const InputReadScope inputScope(world.frame.input, world.id);
    const auto admittedState = GetSimulationState();
    for (const auto &scene : world.scenes.loaded) {
        if (!CanContinueRuntimeFrame())
            return;
        if (scene)
            scene->ProcessPendingStarts();
        if (GetSimulationState() != admittedState)
            return;
    }
    if (world.scenes.persistent)
        world.scenes.persistent->ProcessPendingStarts();
    if (GetSimulationState() != admittedState || !CanContinueRuntimeFrame())
        return;
    const bool useRuntimeScheduler = BeginRuntimeLifecycleFrame();
    if (GetSimulationState() != admittedState)
        return;
    const RuntimeLogicPhaseProfile phaseProfile{world.frame, m_lastFrameProfile.lateUpdateMs};
    if (!world.frame.animationStarted) {
        world.frame.animationStarted = true;
        EmitRuntimeFrameBarrier(RuntimeFrameBarrier::AnimationEvaluation);
    }
    if (GetSimulationState() != admittedState || !RuntimeResultsReady(RuntimeFrameBarrier::AnimationEvaluation))
        return;
    if (!world.frame.lateStarted) {
        world.frame.lateStarted = true;
        if (useRuntimeScheduler && world.lifecycle.runtimeLifecycleLateUpdateCount > 0)
            if (auto callback = m_runtimeLifecycleLateUpdate)
                callback(world.simulation.frameTime.deltaTime);
    }
    if (GetSimulationState() != admittedState || !RuntimeResultsReady(RuntimeFrameBarrier::LateScript))
        return;
    while (world.frame.sceneCursor < world.frame.phaseScenes.size()) {
        if (!CanContinueRuntimeFrame())
            return;
        if (auto *scene = GetSceneByWorldId(world.frame.phaseScenes[world.frame.sceneCursor]))
            scene->LateUpdate(world.simulation.frameTime.deltaTime);
        if (GetSimulationState() != admittedState || !CanContinueRuntimeFrame())
            return;
        ++world.frame.sceneCursor;
    }
    if (!TransformECSStore::Instance().IsFrameCacheActive())
        FlushPersistentPromotions();
    world.frame.phase = RuntimeWorld::FramePhase::Ready;
}

void SceneManager::LateUpdate(float deltaTime)
{
    const WorldExecutionScope worldScope(&CurrentWorld());
    ContinueRuntimeLateUpdate();
    if (!HasPendingFixedStep())
        PublishSkeletonPoses();
#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
    const auto start = ProfileClock::now();
    AudioEngine::Instance().Update(deltaTime);
    m_lastFrameProfile.audioMs += ProfileMsSince(start);
#else
    (void)deltaTime;
#endif
}

void SceneManager::FinalizeRuntimeTransforms(bool completed)
{
    auto &world = CurrentWorld();
    const auto admittedState = GetSimulationState();
    if (completed)
        PublishSkeletonPoses();
    if (TransformECSStore::Instance().IsFrameCacheActive()) {
        if (TransformECSStore::Instance().EndFrameCache())
            PublishPhysicsTransformsToRenderer();
    } else if (completed) {
        FlushPersistentPromotions();
        for (const auto &scene : world.scenes.loaded)
            if (scene)
                TransformECSStore::Instance().SyncSceneWorldMatrices(scene.get());
        if (world.scenes.persistent)
            TransformECSStore::Instance().SyncSceneWorldMatrices(world.scenes.persistent.get());
    }
    PublishAuthoredTransformsToPhysics();
    if (completed && world.physics->cpuScene)
        PublishSkeletonPoses();
    if (completed || !world.simulation.isPlaying) {
        EmitRuntimeFrameBarrier(RuntimeFrameBarrier::FinalTransformResolve);
        if (GetSimulationState() == admittedState)
            EmitRuntimeFrameBarrier(RuntimeFrameBarrier::AnimationTimeline);
    }
}

bool SceneManager::IsRuntimeFrameWaitingForPhysics(const RuntimeWorld &world) const
{
    const auto &physics = *world.physics;
    const auto &owner = PhysicsWorld::Instance();
    if (!owner.HasRunningGpuFixed(physics) || !world.simulation.isPlaying ||
        (world.simulation.isPaused && !world.simulation.pausedStepPending) ||
        world.pausedAuthor.Pending() || world.lifecycle.runtimeLifecycleFrameOpen ||
        TransformECSStore::Instance().IsFrameCacheActive() || world.frame.phase != RuntimeWorld::FramePhase::Fixed ||
        world.simulation.fixedPhase != RuntimeWorld::FixedPhase::Integration || !physics.stepPending ||
        physics.stepCompleted || !physics.solverStarted ||
        physics.fixedGpuPhase != PhysicsDomain::FixedGpuPhase::Solver ||
        physics.stepEpoch != world.simulation.simulationEpoch || physics.stepIndex != world.simulation.fixedStepIndex ||
        !world.scenes.pendingPersistentRootIds.empty())
        return false;
    const auto maintenance = [](const Scene *scene) {
        return scene && (!scene->m_pendingStartComponentIds.empty() || !scene->m_pendingDestroy.empty() ||
                         scene->HasPendingPyComponents());
    };
    if (maintenance(world.scenes.persistent.get()) ||
        std::any_of(world.scenes.loaded.begin(), world.scenes.loaded.end(),
                    [&](const auto &scene) { return maintenance(scene.get()); }))
        return false;
    return !owner.HasDomainControl(*world.physics);
}

bool SceneManager::ServiceCurrentWorldFrame()
{
    auto &world = CurrentWorld();
    const bool pausedAuthorPending = world.pausedAuthor.Pending();
    if (!ServicePausedAuthorPresentation())
        return false;
    if (world.simulation.isPaused && !world.simulation.pausedStepPending)
        return false;
    if (pausedAuthorPending && IsRuntimeFrameWaitingForPhysics(world))
        return false;
    RuntimeLifecycleScopeEnd lifecycleEnd{world, m_runtimeLifecycleEnd};
    TransformECSStore::Instance().BeginFrameCache();
    if (world.simulation.pausedStepPending && world.simulation.isPaused) {
        const auto completed = world.simulation.runtimeFrameCount;
        ContinuePausedStep();
        if (&world != GetPrimaryRuntimeWorld())
            FinishStepPresentation(true);
        return world.simulation.runtimeFrameCount != completed;
    }
    ContinueRuntimeUpdate();
    ContinueRuntimeLateUpdate();
    const bool published = EndRuntimeFrame(false);
    if (&world != GetPrimaryRuntimeWorld())
        FinishStepPresentation(true);
    return published;
}

void SceneManager::ServiceRuntimeFrames(FrameWorkOwner &work, float hostDeltaTime, bool explicitDelta,
                                        GameFramePacing pacing, bool hasRenderOpportunity)
{
    m_runtimeContinuationNanoseconds = 0;
    BindRuntimeFrameWork(work);
    m_runtimeHasRenderOpportunity = hasRenderOpportunity;
    const double framePeriod = !explicitDelta && pacing.framesPerSecond > 0 ? 1.0 / pacing.framesPerSecond : 0;
    if (framePeriod != m_runtimeFramePeriod || pacing.verticalSync != m_runtimeFrameVSync) {
        for (const auto &world : m_runtimeWorlds) {
            if (framePeriod != m_runtimeFramePeriod)
                world->frame.nextAutomaticStart = 0;
            world->frame.ResetAutomaticTiming();
        }
        m_runtimeFramePeriod = framePeriod;
        m_runtimeFrameVSync = pacing.verticalSync;
    }
    if (!explicitDelta && (hasRenderOpportunity || framePeriod > 0))
        m_runtimeFrameNow = GameFrameClockSeconds();
    if (!work.IsAccepting())
        return;
    FrameWorkOwner::Scope accounting(work);
    CollectRetiredRuntimeWorlds();
    if (!work.IsAccepting())
        return;
    UpdateHostFrame(hostDeltaTime);
    const auto consumeDelta = [&](RuntimeWorld &world) {
        auto &simulation = world.simulation;
        if (!explicitDelta)
            return ConsumeFrameDeltaTime(world, hostDeltaTime);
        simulation.resetDeltaTimeOnNextFrame = false;
        simulation.deltaResetHostOpportunity = 0;
        return hostDeltaTime;
    };
#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
    const auto audioStart = ProfileClock::now();
    AudioEngine::Instance().Update(hostDeltaTime);
    m_lastFrameProfile.audioMs += ProfileMsSince(audioStart);
#endif
    if (m_runtimeWorlds.empty()) {
        if (m_activeManagementSession)
            return; // An empty Play collection still owns its live preparation source.
        const WorldExecutionScope authorScope(m_authoringWorld.get());
        TransformECSStore::Instance().BeginFrameCache();
        UpdateCurrentWorld(consumeDelta(*m_authoringWorld));
        EndRuntimeFrame(false);
        return;
    }
    double requiredPeriod = (std::numeric_limits<double>::max)();
    for (const auto &world : m_runtimeWorlds) {
        const auto &simulation = world->simulation;
        if (simulation.isPlaying && !simulation.isPaused) {
            requiredPeriod = (std::min)(requiredPeriod, static_cast<double>(simulation.fixedTimeStep));
            if (!explicitDelta && simulation.runtimeFrameCount == 0 && simulation.fixedStepIndex == 0 &&
                world->frame.phase == RuntimeWorld::FramePhase::Idle && world->frame.pending.empty()) {
                // Initial layout and pipeline preparation belongs to scene
                // loading. Start recording wall time once Fixed can run.
                const WorldExecutionScope scope(world.get());
                if (!PhysicsWorld::Instance().PrepareInitialGpuFixed())
                    continue;
            }
        } else if (simulation.isPlaying && simulation.pausedStepPending) {
            requiredPeriod = (std::min)(requiredPeriod, static_cast<double>(simulation.fixedTimeStep));
        }
        RecordHostFrame(*world, consumeDelta(*world), !explicitDelta);
    }
    // Admit ready gameplay dependencies within one logical period. A GPU
    // ticket can still defer to the next Host. All spent time is shared with
    // late service.
    uint64_t requiredNanoseconds = 0;
    if (requiredPeriod != (std::numeric_limits<double>::max)()) {
        if (pacing.framesPerSecond > 0.0f)
            requiredPeriod = (std::min)(requiredPeriod, 1.0 / pacing.framesPerSecond);
        constexpr auto maxNanoseconds = (std::numeric_limits<int64_t>::max)();
        const double nanoseconds = requiredPeriod * 1'000'000'000.0;
        requiredNanoseconds = nanoseconds < maxNanoseconds ? static_cast<uint64_t>(nanoseconds) : maxNanoseconds;
    }
    const FrameWorkOwner::RequiredHostAllowanceScope required(work, requiredNanoseconds);
    work.Wake(m_runtimeFrameSource);
    PhysicsWorld::Instance().ServiceAdmittedGpuBatches();
    if (work.AdvanceRequired(m_runtimeFrameSource, [] { return FrameGpuAvailability::Ready; }))
        m_runtimeContinuationNanoseconds = requiredNanoseconds;
    PhysicsWorld::Instance().ServiceAdmittedGpuBatches();
}

void SceneManager::ContinueRuntimeFrames(FrameWorkOwner &work, std::chrono::steady_clock::time_point pacingDeadline,
                                         bool graphicsOpportunityUnused)
{
    const auto allowance = std::exchange(m_runtimeContinuationNanoseconds, 0);
    if (!allowance || m_runtimeFrameWork != &work || !work.IsAccepting())
        return;
    // Pick up receipts that settled while graphics was recorded. Reuse this
    // Host's allowance and admissions so callbacks and Fixed are never replayed.
    const FrameWorkOwner::RequiredHostAllowanceScope required(work, allowance);
    auto &physics = PhysicsWorld::Instance();
    const auto advance = [&] {
        physics.ServiceAdmittedGpuBatches();
        return work.AdvanceRequired(m_runtimeFrameSource, [] { return FrameGpuAvailability::Ready; });
    };
    using Clock = std::chrono::steady_clock;
    const bool yieldToPublication = graphicsOpportunityUnused && pacingDeadline == Clock::time_point{} &&
                                    static_cast<bool>(m_runtimeFramePublication);
    const auto completedFrames = [&] {
        uint64_t count = 0;
        for (const auto &world : m_runtimeWorlds)
            count += world->simulation.runtimeFrameCount;
        return count;
    };
    const auto publishedBefore = yieldToPublication ? completedFrames() : 0;
    const auto publicationReady = [&] { return yieldToPublication && completedFrames() != publishedBefore; };

    // Give an uncapped renderer its next opportunity as soon as a world can
    // supply a new snapshot. An admitted Fixed step can finish next time.
    bool pending = advance();
    if (!pending || publicationReady()) {
        if (pending)
            m_runtimeContinuationNanoseconds = allowance;
        return;
    }
    // A cap or an unused graphics opportunity can leave time for accepted
    // Fixed work without opening a new opportunity or waiting for a display receipt.
    if (pacingDeadline == Clock::time_point{}) {
        if (!graphicsOpportunityUnused) {
            m_runtimeContinuationNanoseconds = allowance;
            return;
        }
        pacingDeadline = Clock::time_point::max();
    }
    const auto start = Clock::now();
    if (start >= pacingDeadline) {
        m_runtimeContinuationNanoseconds = allowance;
        return;
    }
    const auto deadline = start + std::min(pacingDeadline - start, std::chrono::duration_cast<Clock::duration>(
                                                                      std::chrono::nanoseconds(allowance)));
    while (pending && work.IsAccepting()) {
        const auto now = Clock::now();
        if (now >= deadline)
            break;
        const auto remaining = std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now).count();
        if (!physics.WaitForSubmittedFixedBatch(static_cast<uint64_t>(remaining)))
            break;
        const auto progress = work.ProgressSerial();
        pending = advance();
        if (work.ProgressSerial() == progress || publicationReady())
            break;
    }
    if (pending)
        m_runtimeContinuationNanoseconds = allowance;
}

void SceneManager::CompleteRuntimeFrame()
{
    auto &world = CurrentWorld();
    const auto admittedState = GetSimulationState();
    if (world.frame.phase == RuntimeWorld::FramePhase::Ready ||
        world.frame.phase == RuntimeWorld::FramePhase::Complete ||
        world.frame.phase == RuntimeWorld::FramePhase::Publish)
        BeginRuntimeLifecycleFrame();
    if (GetSimulationState() != admittedState)
        return;
    if (world.frame.phase == RuntimeWorld::FramePhase::Ready && CanContinueRuntimeFrame() &&
        RuntimeResultsReady(RuntimeFrameBarrier::RenderExtraction) && GetSimulationState() == admittedState)
        world.frame.phase = RuntimeWorld::FramePhase::Complete;
}

void SceneManager::EndFrame(bool completeStep)
{
    EndRuntimeFrame(completeStep);
}

bool SceneManager::EndRuntimeFrame(bool completeStep)
{
    const WorldExecutionScope worldScope(&CurrentWorld());
    auto &world = CurrentWorld();
    if (world.pausedAuthor.Pending())
        return false;
    const InputReadScope inputScope(world.frame.input, world.id);
    const auto admittedState = GetSimulationState();
    // Publication and every required consumer run inside this Host's native
    // lifecycle scope. Even a pending publication closes that scope below.
    RuntimeLifecycleScopeEnd lifecycleEnd{world, m_runtimeLifecycleEnd};
    if (m_runtimeFrameWork && !m_runtimeFrameWork->IsAccepting())
        return false;
    CompleteRuntimeFrame();
    if (GetSimulationState() != admittedState)
        return false;
    const bool completed = world.frame.phase == RuntimeWorld::FramePhase::Complete;
    if (completed)
        world.frame.phase = RuntimeWorld::FramePhase::Publish;
    if (world.frame.phase != RuntimeWorld::FramePhase::Idle || !world.simulation.isPlaying)
        FinalizeRuntimeTransforms(completed);
    if (GetSimulationState() != admittedState)
        return false;
    EmitRuntimeFrameBarrier(RuntimeFrameBarrier::PendingDestroy);
    if (GetSimulationState() != admittedState)
        return false;
    if (!world.scenes.loaded.empty() || world.scenes.persistent) {
        const auto t0 = ProfileClock::now();
        // Callbacks can synchronously replace the scene graph.
        std::vector<uint64_t> scenes;
        for (const auto &scene : world.scenes.loaded)
            if (scene)
                scenes.push_back(scene->GetWorldId());
        if (world.scenes.persistent)
            scenes.push_back(world.scenes.persistent->GetWorldId());
        for (uint64_t id : scenes) {
            if (auto *scene = GetSceneByWorldId(id))
                scene->ProcessPendingDestroys();
            if (GetSimulationState() != admittedState)
                return false;
        }
        FlushPersistentPromotions();
        m_lastFrameProfile.endFrameMs += ProfileMsSince(t0);
    }
    const bool published = TryPublishRuntimeFrame();
    FinishStepPresentation(completeStep);
    return published;
}

void SceneManager::Play()
{
    if (m_runtimeWorlds.empty())
        throw std::logic_error("Play requires a prepared runtime scene graph");
    const auto *target = WorldExecutionScope::Current();
    const auto ids =
        target && target != m_authoringWorld.get() ? std::vector<uint64_t>{target->id} : GetRuntimeWorldIds();
    for (uint64_t id : ids) {
        auto *world = FindRuntimeWorld(id);
        const WorldExecutionScope scope(world);
        PlayCurrentWorld();
    }
    if (auto callback = m_onPlayStateChanged)
        callback(std::any_of(m_runtimeWorlds.begin(), m_runtimeWorlds.end(),
                             [](const auto &world) { return world->simulation.isPlaying; }));
}

void SceneManager::PlayCurrentWorld()
{
    const WorldExecutionScope worldScope(&CurrentWorld());
    auto &world = CurrentWorld();
    if (world.simulation.fixedPhase == RuntimeWorld::FixedPhase::Failed)
        throw std::runtime_error("the physical step failed; stop Play before restarting the simulation");
    Scene::RequireNoWorldRetirement();
    // Only reset accumulator on initial play, not on resume-from-pause.
    const bool fresh = !world.simulation.isPlaying;
    if (fresh) {
        if (m_runtimeFrameRetirement)
            m_runtimeFrameRetirement(world.id);
        world.render.initialPhysicsPosesReady = false;
        world.simulation.fixedTimeAccumulator = 0.0;
        world.inputTimeline.reset();
        world.simulation.fixedTime = 0.0;
        world.simulation.fixedUnscaledTime = 0.0;
        ResetFrameTime();
        world.simulation.runtimeFrameCount = 0;
    }

    world.simulation.isPlaying = true;
    world.simulation.isPaused = false;
    world.simulation.pausedStepPending = false;
    world.frame.stepInput.reset();
    world.frame.stepLogicalFrameTarget = 0;
    world.simulation.stepFrameOpen = false;
    if (fresh) {
        ++world.simulation.simulationEpoch;
        world.simulation.startupPending = true;
        world.simulation.fixedStepIndex = 0;
        world.simulation.completedFixedStepIndex = 0;
        world.simulation.publishedFixedStepIndex = 0;
        world.simulation.fixedPhase = RuntimeWorld::FixedPhase::Idle;
    }
#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
    AudioEngine::Instance().RefreshWorldState(world);
#endif

    // Notify renderer to exit idle mode immediately.

    ResetFrameDelta();
    if (world.simulation.startupPending)
        StartActiveSceneForPlay();
}

void SceneManager::StartActiveSceneForPlay()
{
    const WorldExecutionScope worldScope(&CurrentWorld());
    auto &world = CurrentWorld();
    if (world.scenes.loaded.empty() && !world.scenes.persistent) {
        world.simulation.startupPending = false;
        return;
    }
    const auto admittedState = GetSimulationState();
    std::vector<Scene *> initialScenes;
    for (const auto &scene : world.scenes.loaded)
        initialScenes.push_back(scene.get());
    if (world.scenes.persistent)
        initialScenes.push_back(world.scenes.persistent.get());

    // Scene-relative frame numbering is the useful contract for deterministic
    // capture and diagnostics. A transactional scene replacement therefore
    // starts a fresh sequence even though the play session itself continues.
    world.simulation.runtimeFrameCount = 0;

    const auto transitionStart = ProfileClock::now();
    for (auto *scene : initialScenes)
        if (scene)
            scene->SetPlaying(true);

    // A transactional runtime load publishes freshly-deserialized Transform
    // rows immediately before this call. Their world caches can still contain
    // values from recycled ECS slots. Jolt shapes consume world scale during
    // body creation, so synchronize the graph before Collider::RegisterBody.
    auto phaseStart = ProfileClock::now();
    for (auto *scene : initialScenes)
        if (scene)
            TransformECSStore::Instance().SyncSceneWorldMatrices(scene);
    const double initialTransformMs = ProfileMsSince(phaseStart);

    phaseStart = ProfileClock::now();
    for (auto *scene : initialScenes) {
        if (GetSimulationState() != admittedState)
            return;
        if (scene)
            scene->Start();
    }
    if (GetSimulationState() != admittedState)
        return;
    FlushPersistentPromotions();
    const double startMs = ProfileMsSince(phaseStart);

    // Start callbacks may author transforms. Publish those edits before shape
    // creation as well, matching the transform state visible to gameplay.
    phaseStart = ProfileClock::now();
    for (auto *scene : initialScenes)
        if (scene)
            TransformECSStore::Instance().SyncSceneWorldMatrices(scene);
    const double postStartTransformMs = ProfileMsSince(phaseStart);

    // Start callbacks can author transforms. The transform observer already
    // records exactly which physics actors changed, so avoid rewriting every
    // resident body when entering Play Mode.
    phaseStart = ProfileClock::now();
    SyncCollidersToPhysics(world.simulation.fixedTimeStep);
    const double colliderSyncMs = ProfileMsSince(phaseStart);

    phaseStart = ProfileClock::now();
    FlushPendingBroadphase();
    // Play is a cold publication boundary. Finish the shapes requested above
    // before any link in a connected body assembly can integrate on its own.
    MeshCollider::FlushCompletedCooking(true);
    FlushPendingBroadphase();
    const double flushMs = ProfileMsSince(phaseStart);

    world.simulation.startupPending = false;

    const double totalMs = ProfileMsSince(transitionStart);
    if (totalMs > 25.0) {
        // INXLOG_INFO("[Perf] StartActiveSceneForPlay: total=", totalMs, "ms transform=", initialTransformMs,
        //             "ms lifecycle=", startMs, "ms postTransform=", postStartTransformMs,
        //             "ms colliderSync=", colliderSyncMs, "ms broadphase=", flushMs,
        //             "ms");
    }
}

void SceneManager::StartSceneForPlay(Scene *scene)
{
    const WorldExecutionScope worldScope(scene ? scene->GetRuntimeWorld() : nullptr);
    auto &world = CurrentWorld();
    if (!scene || world.scenes.loadedSet.find(scene) == world.scenes.loadedSet.end())
        throw std::invalid_argument("additive Scene must be loaded before entering Play");
    if (!world.simulation.isPlaying)
        throw std::logic_error("additive Scene can enter Play only during a play session");

    scene->SetRuntimeLifecycleSchedulerEnabled(m_runtimeLifecycleSchedulerEnabled);
    scene->SetPlaying(true);
    TransformECSStore::Instance().SyncSceneWorldMatrices(scene);
    const auto admittedState = GetSimulationState();
    scene->Start();
    if (GetSimulationState() != admittedState)
        return;
    TransformECSStore::Instance().SyncSceneWorldMatrices(scene);
    SyncCollidersToPhysics(world.simulation.fixedTimeStep);
    FlushPendingBroadphase();
    MeshCollider::FlushCompletedCooking(true);
    FlushPendingBroadphase();
}

void SceneManager::Stop()
{
    const bool wasPlaying = std::any_of(m_runtimeWorlds.begin(), m_runtimeWorlds.end(),
                                        [](const auto &world) { return world->simulation.isPlaying; });
    const auto *target = WorldExecutionScope::Current();
    const auto ids =
        target && target != m_authoringWorld.get() ? std::vector<uint64_t>{target->id} : GetRuntimeWorldIds();
    for (uint64_t id : ids) {
        const WorldExecutionScope scope(FindRuntimeWorld(id));
        StopCurrentWorld();
    }
    for (uint64_t id : ids)
        BeginRuntimeWorldRetirement(id);
    if (wasPlaying && m_onPlayStateChanged)
        m_onPlayStateChanged(std::any_of(m_runtimeWorlds.begin(), m_runtimeWorlds.end(),
                                         [](const auto &world) { return world->simulation.isPlaying; }));
}

void SceneManager::StopCurrentWorld()
{
    const WorldExecutionScope worldScope(&CurrentWorld());
    auto &world = CurrentWorld();
    Scene::RequireNoWorldRetirement();
    // Reentrant shutdown callbacks must already observe retirement. The later
    // BeginRuntimeWorldRetirement still moves collections and closes the domain.
    const bool notifyRetirement = world.handle->state != "retiring";
    world.handle->destroyRequested = true;
    world.handle->state = "retiring";
    if (notifyRetirement && m_runtimeWorldBeginRetirementCallback)
        m_runtimeWorldBeginRetirementCallback(world.id);
    {
        RuntimeLifecycleScopeEnd lifecycleEnd{world, m_runtimeLifecycleEnd};
    }
    world.ClearPendingFrames();
    world.pausedAuthor = {};
    CloseRuntimeFrame(false);
    const InputReadScope hostInput({}, 0);
    PhysicsWorld::Instance().CancelPendingStep();
    const bool wasPlaying = world.simulation.isPlaying;
    world.simulation.isPlaying = false;
    world.simulation.isPaused = false;
    if (wasPlaying) {
        ++world.simulation.simulationEpoch;
        world.simulation.fixedStepIndex = 0;
        world.simulation.completedFixedStepIndex = 0;
        world.simulation.publishedFixedStepIndex = 0;
    }
    // CancelPendingStep retires bound constraints before the Play epoch ends.
    // Drop those callbacks' pending nodes before editor/runtime graph restore.
    PhysicsECSStore::Instance().ClearPendingJoints(world);
    world.simulation.fixedPhase = RuntimeWorld::FixedPhase::Idle;
    world.simulation.pausedStepPending = false;
    world.simulation.stepFrameOpen = false;
#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
    AudioEngine::Instance().RefreshWorldState(world);
#endif
    world.simulation.fixedTimeAccumulator = 0.0;
    world.inputTimeline.reset();
    world.simulation.fixedTime = 0.0;
    world.simulation.fixedUnscaledTime = 0.0;
    ResetFrameTime();
    world.simulation.runtimeFrameCount = 0;

    // Notify renderer that play stopped.

    // Runtime persistence ends exactly at the Play boundary. Python restores
    // the authored scene snapshot after this native graph has been destroyed.
    ClearRuntimePersistentScene();
    UpdateRuntimeScenePlayingState(false);

    // Scene state restore is handled by Python PlayModeManager
    // (serialize on Play, deserialize on Stop)
}

void SceneManager::Pause()
{
    const auto *target = WorldExecutionScope::Current();
    const auto ids =
        target && target != m_authoringWorld.get() ? std::vector<uint64_t>{target->id} : GetRuntimeWorldIds();
    for (uint64_t id : ids) {
        const WorldExecutionScope scope(FindRuntimeWorld(id));
        PauseCurrentWorld();
    }
}

void SceneManager::PauseCurrentWorld()
{
    const WorldExecutionScope worldScope(&CurrentWorld());
    auto &world = CurrentWorld();
    if (!world.simulation.isPlaying || world.simulation.isPaused)
        return;
    world.simulation.isPaused = true;
    // Explicit Pause ends observations which were never admitted to a WorldFrame.
    // The open F and accepted physics/NN requests keep their own retained owners.
    world.ClearPendingFrames();
    if (world.simulation.runtimeFrameCount != 0 && !world.render.initialPhysicsPosesReady)
        RequestPausedAuthorPresentation();
#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
    AudioEngine::Instance().RefreshWorldState(world);
#endif
}

void SceneManager::Step(float unscaledDeltaTime)
{
    const auto *scope = WorldExecutionScope::Current();
    const auto ids = scope && scope != m_authoringWorld.get() ? std::vector<uint64_t>{scope->id} : GetRuntimeWorldIds();
    std::vector<RuntimeStepRequest> requests;
    for (auto id : ids) {
        const auto *world = FindRuntimeWorld(id);
        if (world && world->simulation.isPlaying && world->simulation.isPaused)
            requests.push_back({id, world->simulation.simulationEpoch, unscaledDeltaTime});
    }
    RequestRuntimeSteps(requests);
}

void SceneManager::RequestRuntimeSteps(const std::vector<RuntimeStepRequest> &requests)
{
    Scene::RequireNoWorldRetirement();
    std::unordered_set<uint64_t> selected;
    for (const auto &request : requests) {
        const auto *world = FindRuntimeWorld(request.worldId);
        if (!selected.insert(request.worldId).second || !world || !world->handle || world->handle->state != "ready" ||
            world->handle->destroyRequested || world->simulation.simulationEpoch != request.simulationEpoch ||
            !world->simulation.isPlaying || !world->simulation.isPaused ||
            (world->scenes.loaded.empty() && !world->scenes.persistent))
            throw std::logic_error("Paused Step requires unique ready members of the same current Play");
        if (!std::isfinite(request.unscaledDeltaTime) || request.unscaledDeltaTime < 0.0f)
            throw std::invalid_argument("Step duration must be finite and non-negative");
        if (world->simulation.fixedPhase == RuntimeWorld::FixedPhase::Failed)
            throw std::runtime_error("the physical step failed; stop Play before restarting the simulation");
        if (world->simulation.isStepping || world->simulation.pausedStepPending || world->simulation.stepFrameOpen)
            throw std::logic_error("a paused logical Step cannot be reentered");
    }
    if (requests.empty())
        return;
    const auto *primary = GetPrimaryRuntimeWorld();
    for (const auto &request : requests) {
        auto &world = *FindRuntimeWorld(request.worldId);
        world.simulation.pausedStepUnscaledDeltaTime = request.unscaledDeltaTime;
        world.frame.stepLogicalFrameTarget = world.frame.generation + 1;
        world.frame.stepInput =
            InputManager::Instance().CaptureWorldFrame(world.id, primary ? primary->id : m_authoringWorld->id);
        world.simulation.pausedStepPending = true;
        world.simulation.stepFrameOpen = true;
        // An admitted old F keeps its original time debt and accumulator debit.
    }
    if (m_runtimeFrameWork && m_runtimeFrameSource)
        m_runtimeFrameWork->Wake(m_runtimeFrameSource);
}

std::optional<SceneManager::RuntimeStepGroup> SceneManager::RequestPausedRuntimeStep(std::optional<float> delta)
{
    RuntimeStepGroup group;
    std::vector<RuntimeStepRequest> requests;
    for (const auto &entry : m_runtimeWorlds) {
        const auto &world = *entry;
        const auto &simulation = world.simulation;
        if (world.handle->state != "ready" || world.handle->destroyRequested || !simulation.isPlaying ||
            !simulation.isPaused)
            continue;
        if (simulation.isStepping || simulation.pausedStepPending || simulation.stepFrameOpen)
            return std::nullopt;
        const auto &clock = simulation.frameTime;
        const auto duration = delta.value_or(clock.frameCount ? clock.unscaledDeltaTime : 1.0f / 60.0f);
        requests.push_back({world.id, simulation.simulationEpoch, duration});
        group.members.push_back({world.id, simulation.simulationEpoch, world.frame.generation + 1, clock.frameCount + 1});
    }
    RequestRuntimeSteps(requests);
    m_pausedStepObservationPending = !group.members.empty();
    return group;
}

SceneManager::RuntimeStepStatus SceneManager::ObservePausedRuntimeStep(const RuntimeStepGroup &group) const
{
    bool cancelled = false;
    for (const auto &member : group.members) {
        const auto *world = FindRuntimeWorld(member.worldId);
        if (!world || world->handle->state != "ready" || world->handle->destroyRequested ||
            world->simulation.simulationEpoch != member.simulationEpoch || !world->simulation.isPaused) {
            cancelled = true;
            continue;
        }
        const auto &simulation = world->simulation;
        const auto frame = simulation.pausedStepPending ? world->frame.stepLogicalFrameTarget : world->frame.generation;
        if (frame != member.logicalFrame)
            cancelled = true;
        else if (simulation.isStepping || simulation.pausedStepPending || simulation.stepFrameOpen)
            return RuntimeStepStatus::Pending;
        else if (simulation.frameTime.frameCount < member.frameCount)
            cancelled = true;
    }
    return cancelled ? RuntimeStepStatus::Cancelled : RuntimeStepStatus::Completed;
}

void SceneManager::ContinuePausedStep()
{
    const WorldExecutionScope worldScope(&CurrentWorld());
    auto &world = CurrentWorld();
    if (!world.simulation.pausedStepPending || !world.simulation.isPaused || !world.simulation.isPlaying)
        return;
    if (!ServicePausedAuthorPresentation())
        return;
    world.simulation.isStepping = true;
    struct StepScope
    {
        bool &active;
        ~StepScope()
        {
            active = false;
        }
    } stepScope{world.simulation.isStepping};
    const bool managedCache = TransformECSStore::Instance().IsFrameCacheActive();
    for (;;) {
        if (!CanContinueRuntimeFrame())
            return;
        if (world.frame.phase == RuntimeWorld::FramePhase::Idle) {
            if (!CanAdmitRuntimeFrame(world))
                return;
            const auto delta = world.simulation.pausedStepUnscaledDeltaTime;
            AdmitRuntimeFrame({delta,
                               std::clamp(delta * world.simulation.timeScale, 0.0f, world.simulation.maxFixedDeltaTime),
                               world.frame.stepInput});
        }
        const auto admittedState = GetSimulationState();
        const InputReadScope inputScope(world.frame.input, world.id);
        if (world.simulation.startupPending)
            StartActiveSceneForPlay();
        if (GetSimulationState() == admittedState)
            ContinueRuntimeUpdate();
        if (GetSimulationState() == admittedState)
            ContinueRuntimeLateUpdate();
        const bool current = GetSimulationState() == admittedState;
        const bool published = EndRuntimeFrame(false);
        if (!current || !published || GetSimulationState() != admittedState)
            return;
        if (world.frame.generation == world.frame.stepLogicalFrameTarget) {
            world.simulation.pausedStepPending = false;
            world.frame.stepInput.reset();
            return;
        }
        // Only the old admitted F drained. Admit the distinct Step F next,
        // retaining the request-time input and each world's unchanged accumulator.
        if (managedCache)
            TransformECSStore::Instance().BeginFrameCache();
    }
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

void SceneManager::SyncCollidersToPhysics(float fixedDeltaTime)
{
    auto &world = CurrentWorld();
    TransformECSStore::PhysicsPoseReadScope authored(TransformECSStore::Instance());
    // FixedUpdate may have authored cached poses. They must reach physics
    // before the solver, rather than waiting for the end-of-frame commit.
    TransformECSStore::Instance().VisitAuthoredPoseWrites([](Transform *transform, bool rotationAuthored) {
        PhysicsECSStore::Instance().MarkAuthoredHierarchyDirty(transform->GetGameObject(), rotationAuthored);
    });
    auto &store = PhysicsECSStore::Instance();
    const auto &dirtyColliders = store.ConsumeDirtyActors(world);
    m_lastFrameProfile.colliderSyncCandidates += static_cast<double>(dirtyColliders.size());
    static thread_local std::vector<PhysicsBodyPoseUpdate> staticPoseBatch;
    staticPoseBatch.clear();
    staticPoseBatch.reserve(dirtyColliders.size());

    for (const auto handle : dirtyColliders) {
        if (!store.IsValid(handle))
            continue;
        const auto &actor = store.GetActor(handle);
        if (!actor.owner || !IsRuntimeScene(actor.owner->GetScene()))
            continue;
        const bool profilesRigidbodySync = actor.rigidbody && actor.rigidbody->IsEnabled();
        const auto syncStart = profilesRigidbodySync ? ProfileClock::now() : ProfileClock::time_point{};
        store.SyncActorTransform(handle, fixedDeltaTime, &staticPoseBatch);
        if (profilesRigidbodySync)
            m_lastFrameProfile.syncExternalMovesMs += ProfileMsSince(syncStart);
    }
    PhysicsWorld::Instance().SetBodyPositionsBatch(staticPoseBatch);
}

void SceneManager::PublishAuthoredTransformsToPhysics()
{
    auto &world = CurrentWorld();
    if (HasPendingFixedStep())
        return; // The retained step owns its original synchronization boundary and dt.
    // Runtime persistence is committed only after the Transform frame cache
    // has flushed. Moving a root while that cache still names the authored
    // Scene would otherwise make EndFrameCache skip its dirty slots.
    FlushPersistentPromotions();
    if (world.scenes.persistent)
        TransformECSStore::Instance().SyncSceneWorldMatrices(world.scenes.persistent.get());

    auto &store = PhysicsECSStore::Instance();
    if (world.scenes.loaded.empty() && !world.scenes.persistent)
        return;

    // Transform writes performed by Update/LateUpdate are collected by the
    // frame cache. Publish them once, after the cache commits, instead of
    // synchronizing on every property setter. This preserves high-FPS editor
    // performance while preventing Rigidbody interpolation from restoring an
    // older pose on the following frame.
    if (store.HasDirtyColliders(world)) {
        FlushPendingBroadphase();
        SyncCollidersToPhysics(0.0f);
    }
    // Ordinary child meshes can change without dirtying a physical actor.
    // Admit their export after authored local channels have been committed.
    PhysicsWorld::Instance().RefreshRenderPoses();
}

bool SceneManager::CanBatchResidentFixedTicks(RuntimeWorld &world)
{
    const auto &lifecycle = world.lifecycle;
    if (!world.physics->UsesGpu() || !m_runtimeFrameWork || !m_runtimeFrameWork->IsActive() ||
        world.frame.hadRuntimeLifecycleScope || lifecycle.runtimeLifecycleWorkAvailable ||
        lifecycle.runtimePhysicsPreparationPending || lifecycle.runtimeResultConsumersPresent ||
        (m_runtimeResultConsumer && !m_runtimeResultConsumerTracksWorldWork) ||
        (m_runtimeFrameBarrier && (!m_runtimeFrameBarrierTracksWorldWork || lifecycle.HasTransformConsumers())))
        return false;

    const auto hasFixedObserver = [](Scene *scene) {
        if (!scene)
            return false;
        scene->RebuildRuntimeLifecycleObjectCaches();
        return !scene->m_fixedUpdateObjects.empty();
    };
    for (const auto &scene : world.scenes.loaded)
        if (hasFixedObserver(scene.get()))
            return false;
    return !hasFixedObserver(world.scenes.persistent.get());
}

uint32_t SceneManager::ResidentFixedTickLimit(RuntimeWorld &world)
{
    const auto &simulation = world.simulation;
    const float dt = simulation.admittedFixedDeltaTime;
    const double due = simulation.fixedTimeAccumulator / dt;
    if (due < 2.0 || !CanBatchResidentFixedTicks(world))
        return 1;

    // A resident window may consume already-admitted time up to the next
    // input sample. The shared GPU runtime clips it to the measured cost
    // of the indivisible submission before touching any world state.
    const auto *timeline = world.inputTimeline.get();
    double limit = (std::min)(due, double((std::numeric_limits<uint32_t>::max)()));
    if (timeline && timeline->automaticFrame && !timeline->points.empty()) {
        const double timeUntilInput = timeline->points.front().time - timeline->fixedTime;
        limit = (std::clamp)(std::ceil(timeUntilInput / dt), 1.0, limit);
    }
    return static_cast<uint32_t>(limit);
}

bool SceneManager::RunFixedSimulationStep(bool useRuntimeScheduler, const SimulationState &admittedState)
{
    const WorldExecutionScope worldScope(&CurrentWorld());
    auto &world = CurrentWorld();
    if (world.simulation.fixedPhase == RuntimeWorld::FixedPhase::Failed)
        throw std::runtime_error("the physical step failed; stop Play before restarting the simulation");
    if (world.inputTimeline && world.inputTimeline->automaticFrame &&
        world.simulation.fixedPhase == RuntimeWorld::FixedPhase::Idle) {
        auto &timeline = *world.inputTimeline;
        std::vector<InputFrameLease> events;
        while (!timeline.points.empty() && timeline.points.front().time <= timeline.fixedTime) {
            auto sample = std::move(timeline.points.front().input);
            const bool deliverEvents = timeline.points.front().deliverEvents;
            timeline.points.pop_front();
            if (deliverEvents && timeline.lastFixedSource != sample->sampleIdentity) {
                events.push_back(sample);
            }
            timeline.lastFixedSource = sample->sampleIdentity;
            timeline.held = std::move(sample);
        }
        timeline.fixedInput = InputManager::Instance().ComposeWorldInput(world.id, timeline.held, events,
                                                                         world.simulation.frameTime.frameCount);
    }
    const InputReadScope fixedInputScope(world.inputTimeline && world.inputTimeline->automaticFrame
                                             ? world.inputTimeline->fixedInput
                                             : world.frame.input,
                                         world.id);
    FixedSimulationExecutionScope executionScope(world.simulation.fixedExecuting);
    const auto validWorld = [&] {
        return world.simulation.simulationEpoch == std::get<0>(admittedState) && world.simulation.isPlaying &&
               world.simulation.fixedPhase != RuntimeWorld::FixedPhase::Idle;
    };
    const auto current = [&] { return validWorld() && GetSimulationState() == admittedState; };
    if (world.simulation.fixedPhase == RuntimeWorld::FixedPhase::Idle) {
        world.simulation.admittedFixedDeltaTime = world.simulation.fixedTimeStep;
        world.simulation.fixedHasPhysics = false;
        ++world.simulation.fixedStepIndex;
        world.simulation.fixedTime += static_cast<double>(world.simulation.admittedFixedDeltaTime);
        world.simulation.admittedFixedUnscaledDeltaTime = world.simulation.timeScale > 0.0f
            ? static_cast<double>(world.simulation.admittedFixedDeltaTime / world.simulation.timeScale) : 0.0;
        world.simulation.fixedUnscaledTime += world.simulation.admittedFixedUnscaledDeltaTime;
        world.simulation.fixedSceneWorlds.clear();
        for (const auto &scene : world.scenes.loaded)
            if (scene)
                world.simulation.fixedSceneWorlds.push_back(scene->GetWorldId());
        if (world.scenes.persistent)
            world.simulation.fixedSceneWorlds.push_back(world.scenes.persistent->GetWorldId());
        world.simulation.fixedSceneCursor = 0;
        world.simulation.fixedPhase = RuntimeWorld::FixedPhase::SceneScripts;
        FlushPendingBroadphase();
        if (!current())
            return false;
        const auto phaseStart = ProfileClock::now();
        if (useRuntimeScheduler && world.lifecycle.runtimeLifecycleFixedUpdateCount > 0)
            if (auto callback = m_runtimeLifecycleFixedUpdate)
                callback(world.simulation.admittedFixedDeltaTime);
        m_lastFrameProfile.fixedUpdateMs += ProfileMsSince(phaseStart);
        if (!current())
            return false;
    }
    if (world.simulation.fixedPhase == RuntimeWorld::FixedPhase::SceneScripts) {
        if (!RuntimeResultsReady(RuntimeFrameBarrier::FixedScript) || !current())
            return false;
        const auto phaseStart = ProfileClock::now();
        while (world.simulation.fixedSceneCursor < world.simulation.fixedSceneWorlds.size()) {
            if (!CanContinueRuntimeFrame())
                return false;
            if (auto *scene = GetSceneByWorldId(world.simulation.fixedSceneWorlds[world.simulation.fixedSceneCursor]))
                scene->FixedUpdate(world.simulation.admittedFixedDeltaTime);
            if (!current() || !CanContinueRuntimeFrame())
                return false;
            ++world.simulation.fixedSceneCursor;
        }
        if (!TransformECSStore::Instance().IsFrameCacheActive())
            FlushPersistentPromotions();
        m_lastFrameProfile.fixedUpdateMs += ProfileMsSince(phaseStart);
        world.simulation.fixedPhase = RuntimeWorld::FixedPhase::Control;
        EmitRuntimeFrameBarrier(RuntimeFrameBarrier::TransformToPhysics);
        if (!current())
            return false;
    }
    if (world.simulation.fixedPhase == RuntimeWorld::FixedPhase::Control) {
        if (!RuntimeResultsReady(RuntimeFrameBarrier::PhysicsSimulation) || !current())
            return false;
        // Applying a result may author Transform, body, or joint data. The
        // admitted dt belongs to this step even when settings changed while waiting.
        FlushPendingBroadphase();
        SyncCollidersToPhysics(world.simulation.admittedFixedDeltaTime);
        world.simulation.fixedPhase = RuntimeWorld::FixedPhase::Integration;
        EmitRuntimeFrameBarrier(RuntimeFrameBarrier::PhysicsSimulation);
        if (!current())
            return false;
    }
    if (world.simulation.fixedPhase == RuntimeWorld::FixedPhase::Integration) {
        const auto accountFixed = [&](uint32_t completedTicks, bool failed) {
            auto &simulation = world.simulation;
            const auto dt = simulation.admittedFixedDeltaTime;
            const auto extraAttempts = failed ? completedTicks : completedTicks - 1;
            if (completedTicks)
                simulation.completedFixedStepIndex = simulation.fixedStepIndex + completedTicks - 1;
            for (uint32_t tick = 0; tick < extraAttempts; ++tick) {
                simulation.fixedTime += static_cast<double>(dt);
                simulation.fixedUnscaledTime += simulation.admittedFixedUnscaledDeltaTime;
            }
            simulation.fixedStepIndex += extraAttempts;
            simulation.fixedTimeAccumulator -= double(dt) * completedTicks;
            if (world.inputTimeline && world.inputTimeline->automaticFrame)
                world.inputTimeline->fixedTime += double(dt) * completedTicks;
            m_lastFrameProfile.fixedSteps += completedTicks;
        };
        auto &physics = PhysicsWorld::Instance();
        const bool pending = physics.HasPendingStep();
        uint32_t completedTicks = 1;
        if (pending || physics.HasPendingControl() ||
            PhysicsECSStore::Instance().GetAliveRigidbodyCount(world) > 0 ||
            physics.HasActiveParticipants()) {
            world.simulation.fixedHasPhysics = true;
            const auto phaseStart = ProfileClock::now();
            PhysicsStepProfile profile;
            bool completed = false;
            try {
                const auto ticks = pending ? 1u : ResidentFixedTickLimit(world);
                completed = physics.Step(world.simulation.admittedFixedDeltaTime, &profile, ticks);
            } catch (...) {
                // Accepted GPU work may have changed its retained storage. Preserve the
                // last published world and never replay this admitted step.
                accountFixed(world.physics->completedFixedTicks, true);
                world.simulation.fixedPhase = RuntimeWorld::FixedPhase::Failed;
                world.simulation.pausedStepPending = false;
                Pause();
                throw;
            }
            m_lastFrameProfile.physicsStepMs += ProfileMsSince(phaseStart);
            m_lastFrameProfile.physicsPrepareMs += profile.prepareNs * 1e-6;
            m_lastFrameProfile.physicsCCDMs += profile.ccdNs * 1e-6;
            m_lastFrameProfile.physicsJoltMs += profile.joltNs * 1e-6;
            m_lastFrameProfile.physicsFinishMs += profile.finishNs * 1e-6;
            if (!completed)
                return false;
            completedTicks = world.physics->completedFixedTicks;
        }
        accountFixed(completedTicks, false);
        if (world.simulation.fixedHasPhysics)
            world.physics->stepIndex = world.simulation.fixedStepIndex;
        // Mark before user collision callbacks: a Pause or delayed publication
        // must never repeat the solver or dispatch this batch a second time.
        world.simulation.fixedPhase = RuntimeWorld::FixedPhase::Publication;
        if (!validWorld())
            return false;
    }
    if (world.simulation.fixedPhase == RuntimeWorld::FixedPhase::Publication) {
        // The completed contact batch owns a receiver cursor advanced before
        // user code. Pause resumes here; integration and delivered receivers
        // are not replayed. Stop/epoch changes invalidate the retained batch.
        if (world.simulation.fixedHasPhysics) {
            const auto phaseStart = ProfileClock::now();
            m_lastFrameProfile.contactEvents += static_cast<double>(PhysicsWorld::Instance().DispatchContactEvents());
            m_lastFrameProfile.physicsEventsMs += ProfileMsSince(phaseStart);
        }
        if (!current() || !validWorld())
            return false;
        if (!RuntimeResultsReady(RuntimeFrameBarrier::PhysicsToTransform) || !validWorld())
            return false;
        if (world.simulation.fixedHasPhysics) {
            const auto phaseStart = ProfileClock::now();
            // The world published one completed GPU generation. Invalidating
            // consumers here does not read every body back into Transform.
            PublishPhysicsStateToRenderer();
            m_lastFrameProfile.syncRigidbodiesMs += ProfileMsSince(phaseStart);
        }
        world.simulation.publishedFixedStepIndex = world.simulation.completedFixedStepIndex;
        world.simulation.fixedPhase = RuntimeWorld::FixedPhase::PostNotification;
        if (!current())
            return false;
    }
    if (world.simulation.fixedPhase == RuntimeWorld::FixedPhase::PostNotification) {
        world.simulation.fixedPhase = RuntimeWorld::FixedPhase::PostStep;
        EmitRuntimeFrameBarrier(RuntimeFrameBarrier::PhysicsToTransform);
        if (!current())
            return false;
    }
    if (!RuntimeResultsReady(RuntimeFrameBarrier::PhysicsPostScript) || !current())
        return false;
    world.simulation.fixedPhase = RuntimeWorld::FixedPhase::Idle;
    return true;
}

void SceneManager::FlushPendingBroadphase()
{
    auto &world = CurrentWorld();
    MeshCollider::FlushCompletedCooking();
    auto &store = PhysicsECSStore::Instance();
    auto &pw = PhysicsWorld::Instance();
    if (!pw.IsInitialized())
        return;

    // Bind deferred actors before removing and adding broadphase membership.
    auto pendingBodies = store.ConsumePendingBodyCreations(world);
    if (pendingBodies.empty() && !store.HasPendingBroadphaseAdds(world) && !store.HasPendingBroadphaseRemoves(world)) {
        store.DrainPendingJoints(world);
        return;
    }

    for (auto handle : pendingBodies) {
        if (store.IsValid(handle) &&
            (store.GetActor(handle).bodyId == UINT32_MAX || pw.NeedsBodyBindingChange(store.GetActor(handle))))
            store.RegisterActor(handle);
    }

    // ── Remove before add ──
    // Gameplay callbacks may toggle Collider.enabled. Keep those removals
    // before additions in the owning backend's ordered author prefix.
    for (const uint32_t bodyId : store.ConsumePendingBroadphaseRemoves(world)) {
        pw.RemoveBodyFromBroadphase(bodyId);
    }

    // Publish additions through the same ordered GPU author command source.
    auto pending = store.ConsumePendingBroadphaseAdds(world);
    if (pending.empty()) {
        store.DrainPendingJoints(world);
        return;
    }

    pw.AddBodiesBatch(pending);
    // Both endpoints' actor initialization and residency now precede the
    // Joint topology group in the same ordered author command source.
    store.DrainPendingJoints(world);
}

void SceneManager::SyncDraggedTransforms(float motionDeltaTime, bool requestPresentation)
{
    FlushPendingBroadphase();
    SyncCollidersToPhysics(CurrentWorld().simulation.isPaused ? 0.0f : motionDeltaTime);
    if (requestPresentation)
        RequestPausedAuthorPresentation();
}

void SceneManager::SyncTransforms()
{
    // First pass starts any deferred mesh cooking. Explicit SyncTransforms is
    // a barrier: wait for those immutable CPU jobs, commit them on this main
    // thread, then create/rebuild bodies before returning.
    FlushPendingBroadphase();
    PhysicsECSStore::Instance().MarkAllCollidersDirty(CurrentWorld());
    SyncCollidersToPhysics(0.0f);
    // Scale changes discovered above can start mesh cooking too. Include
    // those jobs in this explicit barrier rather than waiting before discovery.
    MeshCollider::FlushCompletedCooking(true);
    FlushPendingBroadphase();
    SyncCollidersToPhysics(0.0f);
    PhysicsWorld::Instance().PrepareRaycastBatchQuery();
}

void SceneManager::ForceAllBodiesToCurrentTransform()
{
    TransformECSStore::PhysicsPoseReadScope authored(TransformECSStore::Instance());
    auto &pw = PhysicsWorld::Instance();
    if (!pw.IsInitialized())
        return;

    PhysicsECSStore::Instance().ForEachAliveCollider([&pw](ColliderECSData &data) {
        auto *col = data.owner;
        if (!col || col->GetBodyId() == 0xFFFFFFFF)
            return;

        auto *go = col->GetGameObject();
        if (!go)
            return;

        Transform *tf = go->GetTransform();
        if (!tf)
            return;

        glm::quat rot = tf->GetWorldRotation();
        glm::vec3 pos = tf->GetPosition();
        pw.SetBodyPosition(col->GetBodyId(), pos, rot);
    });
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
