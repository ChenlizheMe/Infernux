// Jolt types hidden behind opaque headers — no Jolt include needed
#include "Collider.h"
#include "GameObject.h"
#include "Light.h"
#include "MeshCollider.h"
#include "MeshRenderer.h"
#include "Rigidbody.h"
#include "SceneManager.h"
#include "SceneManagerInternal.h"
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
#include <utility>

namespace infernux
{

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
    // Reserve the episode before cold scene/participant preparation creates
    // publications. This state is owned by the local unique_ptr until the
    // preparing collection accepts it; a failed observer/setup leaves the
    // shared reservation available without exposing a partial World.
    ++result.simulation.simulationEpoch;
    result.simulation.initialPlayEpochReserved = true;
    InstallTransformObserver(result);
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
        // Future draws must immediately stop using this world. Accepted render
        // work retains its resources through its own completion tickets.
        if (m_runtimeFrameRetirement)
            m_runtimeFrameRetirement(id);
        if (m_runtimeRetirementSource)
            m_runtimeFrameWork->Wake(m_runtimeRetirementSource);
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
    while (!world.retirementScenesComplete) {
        // Scene destruction is one synchronous lifecycle quantum. Recheck the
        // shared Host allowance between Scenes and still finish an empty world.
        if ((world.scenes.persistent || !world.scenes.loaded.empty()) && m_runtimeFrameWork &&
            m_runtimeFrameWork->IsActive() && m_runtimeFrameWork->Remaining() <= 0)
            return false;
        RetireOneRuntimeWorldScene(world);
    }
    return true;
}

void SceneManager::RetireOneRuntimeWorldScene(RuntimeWorld &world)
{
    const WorldExecutionScope scope(&world);
    const InputReadScope hostInput({}, 0);
    if (world.scenes.persistent)
        ClearRuntimePersistentScene();
    else if (!world.scenes.loaded.empty())
        UnloadScene(world.scenes.loaded.back().get());
    world.retirementScenesComplete = !world.scenes.persistent && world.scenes.loaded.empty();
}

FrameWorkFacts SceneManager::DescribeRuntimeWorldRetirements() const
{
    FrameWorkFacts facts;
    facts.pending = !m_retiringWorlds.empty();
    if (!m_runtimeHasRenderOpportunity || !m_runtimeFrameWork->IsLate())
        return facts;

    for (const auto &world : m_retiringWorlds) {
        if (world->executionScopes || world->lifecycle.runtimeLifecycleFrameOpen)
            continue;
        if (!world->retirementScenesComplete || PhysicsWorld::Instance().CanRetireDomain(*world)) {
            facts.host = {world->id, 0, true};
            break;
        }
    }
    return facts;
}

bool SceneManager::AdvanceRuntimeWorldRetirement(uint64_t worldId)
{
    Scene::RequireNoWorldRetirement();
    const auto it = std::find_if(m_retiringWorlds.begin(), m_retiringWorlds.end(),
                                 [worldId](const auto &world) { return world->id == worldId; });
    if (it == m_retiringWorlds.end() || (*it)->executionScopes || (*it)->lifecycle.runtimeLifecycleFrameOpen)
        return false;
    if ((*it)->retirementScenesComplete)
        return FinishRuntimeWorldRetirement(worldId);
    RetireOneRuntimeWorldScene(**it);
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
    WorldStoreBundle::PublishSceneManager(this);
    InstallTransformObserver(*m_authoringWorld);
    RefreshThreadDefaultRandomStorage();
#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
    const WorldExecutionScope authorScope(m_authoringWorld.get());
    m_editorCameraObject = std::make_unique<GameObject>("Editor Camera");
    m_editorCameraComponent = m_editorCameraObject->AddComponent<Camera>();
    m_editorCamera.SetCamera(m_editorCameraComponent);
    m_editorCamera.Reset();
#endif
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

uint64_t SceneManager::GetTotalRuntimeFrameCount() const noexcept
{
    uint64_t total = 0;
    for (const auto &world : m_runtimeWorlds)
        total += world->simulation.runtimeFrameCount;
    return total;
}

double SceneManager::GetSecondsUntilNextPacedFrame(uint64_t queuedDisplayWorld) const noexcept
{
    if (m_runtimeFramePeriod <= 0.0 || HasPendingRuntimeSteps() || m_pausedStepObservationPending)
        return 0.0;
    const double now = GameFrameClockSeconds();
    double earliest = (std::numeric_limits<double>::max)();
    bool anyPaced = false;
    for (const auto &world : m_runtimeWorlds) {
        if (!world->simulation.isPlaying || world->simulation.isPaused || world->pausedAuthor.Pending() ||
            world->frame.phase != RuntimeWorld::FramePhase::Idle)
            return 0.0;
        // Only the World with an unconsumed screen image can be blocked by
        // this display slot. A second World still owns its normal deadline.
        if (queuedDisplayWorld && world->id == queuedDisplayWorld && world->frame.awaitingRenderDecision &&
            !world->physics->HasUnsealedGpuWork()) {
            anyPaced = true;
            continue;
        }
        if (world->frame.nextAutomaticStart <= now)
            return 0.0;
        earliest = (std::min)(earliest, world->frame.nextAutomaticStart - now);
        anyPaced = true;
    }
    return anyPaced ? earliest : 0.0;
}

RuntimeWorld::FixedStepTimingSample *SceneManager::FindOrCreateFixedStepTiming(RuntimeWorld &world,
                                                                               uint64_t stepIndex) noexcept
{
    auto &sim = world.simulation;
    for (size_t i = 0; i < sim.fixedStepTimingCount; ++i) {
        const size_t slot =
            (sim.fixedStepTimingWrite + RuntimeWorld::SimulationState::kFixedStepTimingCapacity - 1 - i) %
            RuntimeWorld::SimulationState::kFixedStepTimingCapacity;
        auto &entry = sim.fixedStepTimings[slot];
        if (entry.simulationEpoch == sim.simulationEpoch && entry.stepIndex == stepIndex)
            return &entry;
    }
    const size_t slot = sim.fixedStepTimingWrite;
    sim.fixedStepTimingWrite = (slot + 1) % RuntimeWorld::SimulationState::kFixedStepTimingCapacity;
    if (sim.fixedStepTimingCount < RuntimeWorld::SimulationState::kFixedStepTimingCapacity)
        ++sim.fixedStepTimingCount;
    auto &entry = sim.fixedStepTimings[slot];
    entry = {};
    entry.stepIndex = stepIndex;
    entry.simulationEpoch = sim.simulationEpoch;
    return &entry;
}

void SceneManager::RecordPresentedWorldFrame(uint64_t worldId, uint64_t simulationEpoch, uint64_t completedWorldFrame,
                                             uint64_t acceptedNs) noexcept
{
    if (!acceptedNs || !completedWorldFrame)
        return;
    auto *world = FindRuntimeWorld(worldId);
    if (!world || world->simulation.simulationEpoch != simulationEpoch)
        return;
    auto &sim = world->simulation;
    for (size_t i = 0; i < sim.fixedStepTimingCount; ++i) {
        auto &entry = sim.fixedStepTimings[i];
        if (entry.simulationEpoch == simulationEpoch && entry.logicalFrame != 0 &&
            entry.logicalFrame <= completedWorldFrame && entry.snapshotPublishedNs <= acceptedNs &&
            entry.presentAcceptedNs == 0) {
            entry.presentAcceptedNs = acceptedNs;
        }
    }
}

std::vector<RuntimeWorld::FixedStepTimingSample> SceneManager::GetFixedStepTimings() const
{
    std::vector<RuntimeWorld::FixedStepTimingSample> result;
    const auto *world = QueryWorld();
    if (!world)
        return result;
    const auto &sim = world->simulation;
    result.reserve(sim.fixedStepTimingCount);
    const size_t capacity = RuntimeWorld::SimulationState::kFixedStepTimingCapacity;
    const size_t start = sim.fixedStepTimingCount == capacity ? sim.fixedStepTimingWrite : 0;
    for (size_t i = 0; i < sim.fixedStepTimingCount; ++i) {
        const auto &entry = sim.fixedStepTimings[(start + i) % capacity];
        if (entry.simulationEpoch == sim.simulationEpoch)
            result.push_back(entry);
    }
    return result;
}

void SceneManager::SetRuntimeFramePublicationCallbacks(std::function<bool(RuntimeWorld &)> publish,
                                                       std::function<void(uint64_t)> retire,
                                                       std::function<bool(RuntimeWorld &)> pausedAuthor)
{
    m_runtimeFramePublication = std::move(publish);
    m_runtimeFrameRetirement = std::move(retire);
    m_pausedAuthorPublication = std::move(pausedAuthor);
}

void SceneManager::BeginPresentationAssetObservation(const std::unordered_set<std::string> &materials)
{
    auto &world = CurrentWorld();
    const auto graph = AssetDependencyGraph::Current();
    if (!graph || !world.simulation.isPlaying)
        return;
    const auto owner = std::string("world-presentation:") + std::to_string(world.id);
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
    graph->SetRuntimeDependencies(owner, materials);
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
    if (!CanContinueRuntimeFrame())
        return false;
    if (HasPendingFixedStep()) {
        // Pause may bisect a Fixed. Only the sealed display is safe to
        // re-plan then. Resume/Step must first finish the admitted Fixed.
        if (!world.simulation.isPaused || world.simulation.pausedStepPending)
            return true;
    } else if (!PhysicsWorld::Instance().ServicePausedAuthorPresentation()) {
        return false;
    }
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
    const ScenePhaseTimer timer{IsOwnerThreadOrUnset() ? &m_lastFrameProfile.renderPublicationMs : nullptr};
    const auto admittedState = GetSimulationState();
    const auto publish = m_runtimeFramePublication;
    if (publish && !world.render.initialPhysicsPosesReady)
        world.render.initialPhysicsPosesReady =
            world.simulation.publishedFixedStepIndex != 0 || PhysicsWorld::Instance().ServiceInitialRenderPoses();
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
    const uint64_t snapshotNs = GameFrameClockNanoseconds();
    for (size_t i = 0; i < world.simulation.fixedStepTimingCount; ++i) {
        auto &sample = world.simulation.fixedStepTimings[i];
        if (sample.simulationEpoch == world.simulation.simulationEpoch && sample.publishedNs != 0 &&
            sample.logicalFrame == 0) {
            // Match SceneRenderExtractor's session frame. runtimeFrameCount restarts
            // on scene replacement while the screen still has older images in flight.
            sample.logicalFrame = world.simulation.frameTime.frameCount;
            sample.snapshotPublishedNs = snapshotNs;
        }
    }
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
        if (!std::exchange(world.simulation.initialPlayEpochReserved, false))
            ++world.simulation.simulationEpoch;
        world.simulation.startupPending = true;
        world.simulation.fixedStepIndex = 0;
        world.simulation.completedFixedStepIndex = 0;
        world.simulation.publishedFixedStepIndex = 0;
        world.simulation.fixedPhase = RuntimeWorld::FixedPhase::Idle;
        world.simulation.fixedStepTimingWrite = 0;
        world.simulation.fixedStepTimingCount = 0;
    }
#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
    AudioEngine::Instance().RefreshWorldState(world);
#endif

    // Notify renderer to exit idle mode immediately.

    ResetFrameDelta();
    if (world.simulation.startupPending)
        StartActiveSceneForPlay();
}

void SceneManager::StartActiveSceneForPlay(bool presentBeforeUpdate)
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

    for (auto *scene : initialScenes)
        if (scene)
            scene->SetPlaying(true);

    // A transactional runtime load publishes freshly-deserialized Transform
    // rows immediately before this call. Their world caches can still contain
    // values from recycled ECS slots. Jolt shapes consume world scale during
    // body creation, so synchronize the graph before Collider::RegisterBody.
    for (auto *scene : initialScenes)
        if (scene)
            TransformECSStore::Instance().SyncSceneWorldMatrices(scene);

    for (auto *scene : initialScenes) {
        if (GetSimulationState() != admittedState)
            return;
        if (scene)
            scene->Start();
    }
    if (GetSimulationState() != admittedState)
        return;
    FlushPersistentPromotions();

    // Start callbacks may author transforms. Publish those edits before shape
    // creation as well, matching the transform state visible to gameplay.
    for (auto *scene : initialScenes)
        if (scene)
            TransformECSStore::Instance().SyncSceneWorldMatrices(scene);

    // Start callbacks can author transforms. The transform observer already
    // records exactly which physics actors changed, so avoid rewriting every
    // resident body when entering Play Mode.
    SyncCollidersToPhysics(world.simulation.fixedTimeStep);

    FlushPendingBroadphase();
    // Play is a cold publication boundary. Finish the shapes requested above
    // before any link in a connected body assembly can integrate on its own.
    MeshCollider::FlushCompletedCooking(true);
    FlushPendingBroadphase();

    world.simulation.startupPending = false;
    if (presentBeforeUpdate && m_runtimeFramePublication && m_runtimeFramePresentation)
        world.simulation.scenePresentation = RuntimeWorld::ScenePresentation::Capture;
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
    world.simulation.scenePresentation = RuntimeWorld::ScenePresentation::Inactive;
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
        group.members.push_back(
            {world.id, simulation.simulationEpoch, world.frame.generation + 1, clock.frameCount + 1});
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
} // namespace infernux
