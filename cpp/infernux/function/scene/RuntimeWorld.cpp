#include "RuntimeWorld.h"
#include "ComponentDataStore.h"
#include "Scene.h"
#include "physics/PhysicsDomain.h"
#include "physics/PhysicsECSStore.h"
#include <atomic>

namespace infernux
{
namespace
{
std::atomic<uint64_t> s_nextRuntimeWorldId{1};
thread_local RuntimeWorld *s_currentWorld = nullptr;
thread_local bool s_allowDefaultWorldQuery = true;
} // namespace

RuntimeWorld::SceneCollection::SceneCollection() = default;
RuntimeWorld::SceneCollection::~SceneCollection()
{
    Clear();
}

void RuntimeWorld::SceneCollection::Clear()
{
    auto retiringPersistent = std::move(persistent);
    std::vector<std::unique_ptr<Scene>> retiringScenes;
    retiringScenes.swap(loaded);
    active = nullptr;
    loadedSet.clear();
    pendingPersistentRootIds.clear();
    pendingPersistentRootIdSet.clear();
    retiringPersistent.reset();
    retiringScenes.clear();
}
std::shared_ptr<RuntimeWorldHandle> RuntimeWorld::ReserveHandle()
{
    return std::make_shared<RuntimeWorldHandle>(s_nextRuntimeWorldId.fetch_add(1, std::memory_order_relaxed));
}

RuntimeWorld::RuntimeWorld(std::shared_ptr<RuntimeWorldHandle> reserved)
    : handle(reserved ? std::move(reserved) : ReserveHandle()), id(handle->id)
{
    // Input must outlive every World, including the SceneManager default World.
    frame.inputReadState = InputManager::Instance().AcquireWorldReadState(id);
    physics = std::make_unique<PhysicsDomain>(*this);
    stores.physics->RegisterRuntimeWorld(*this);
}
PhysicsBackend RuntimeWorld::GetPhysicsBackend() const noexcept
{
    return physics->backend;
}

bool RuntimeWorld::HasGpuPhysicsComputeWork() const noexcept
{
    if (!physics || physics->backend != PhysicsBackend::GPU)
        return false;
    if (stores.physics && stores.physics->GetAliveRigidbodyCount(*this) > 0)
        return true;
    return !physics->participants.empty() || !physics->gpuJointAuthors.empty() || physics->HasUnsealedGpuWork();
}

RuntimeWorld::~RuntimeWorld()
{
    const WorldExecutionScope worldScope(this);
    scenes.Clear();
    stores.physics->RetireRuntimeWorld(*this);
    PhysicsWorld::Instance().RetireDomain(*physics);
    physics.reset();
    frame.inputReadState.reset();
    InputManager::Instance().RetireWorldInput(id);
}

WorldQueryScope::WorldQueryScope(bool allowDefaultWorld) noexcept : m_previous(s_allowDefaultWorldQuery)
{
    s_allowDefaultWorldQuery = m_previous && allowDefaultWorld;
}

WorldQueryScope::~WorldQueryScope()
{
    s_allowDefaultWorldQuery = m_previous;
}

bool WorldQueryScope::AllowsDefaultWorld() noexcept
{
    return s_allowDefaultWorldQuery;
}

WorldExecutionScope::WorldExecutionScope(RuntimeWorld *world) noexcept : m_previous(s_currentWorld), m_world(world)
{
    if (world) {
        ++world->executionScopes;
        m_randomScope.emplace(world->random);
    }
    if (world && world != m_previous) {
        m_inputScope.emplace(world->frame.input, world->id, world->frame.inputReadState);
        s_currentWorld = world;
        ComponentDataStore::SetThreadArenaId(world->stores.cdsArenaId);
    }
}

WorldExecutionScope::~WorldExecutionScope()
{
    s_currentWorld = m_previous;
    ComponentDataStore::SetThreadArenaId(m_previous ? m_previous->stores.cdsArenaId : UINT32_MAX);
    if (m_world)
        --m_world->executionScopes;
}

RuntimeWorld *WorldExecutionScope::Current() noexcept
{
    return s_currentWorld;
}
} // namespace infernux
