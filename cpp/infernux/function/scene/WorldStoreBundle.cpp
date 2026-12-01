#include "WorldStoreBundle.h"

#include "Collider.h"
#include "Component.h"
#include "ComponentDataStore.h"
#include "GameObject.h"
#include "Rigidbody.h"
#include "RuntimeWorld.h"
#include "SceneManager.h"
#include "Transform.h"
#include "TransformECSStore.h"
#include "physics/PhysicsECSStore.h"

#include <atomic>

namespace infernux
{

namespace
{
std::atomic<SceneManager *> s_publishedSceneManager{nullptr};
} // namespace

WorldStoreBundle::WorldStoreBundle(bool allocateCdsArena)
    : components(std::make_shared<ComponentRegistry>()),
      transforms(std::make_unique<TransformECSStore>()),
      physics(std::make_unique<PhysicsECSStore>()),
      cdsArenaId(allocateCdsArena ? ComponentDataStore::Instance().AcquireArena() : 0u)
{
}

WorldStoreBundle::~WorldStoreBundle()
{
    physics.reset();
    transforms.reset();
    components.reset();
    if (cdsArenaId != 0) {
        ComponentDataStore::Instance().ReleaseArena(cdsArenaId);
        cdsArenaId = 0;
    }
}

WorldStoreBundle &WorldStoreBundle::Fallback() noexcept
{
    // Intentionally leaked for standalone unit tests that do not instantiate SceneManager.
    static WorldStoreBundle *fallback = new WorldStoreBundle(false);
    return *fallback;
}

WorldStoreBundle &WorldStoreBundle::Active() noexcept
{
    if (RuntimeWorld *scoped = WorldExecutionScope::Current())
        return scoped->stores;
    if (SceneManager *manager = s_publishedSceneManager.load(std::memory_order_acquire))
        return manager->CurrentWorld().stores;
    return Fallback();
}

void WorldStoreBundle::PublishSceneManager(SceneManager *manager) noexcept
{
    s_publishedSceneManager.store(manager, std::memory_order_release);
    ComponentDataStore::SetFallbackArenaResolver(
        manager ? +[]() noexcept -> uint32_t { return WorldStoreBundle::Active().cdsArenaId; } : nullptr);
}

SceneManager *WorldStoreBundle::PublishedSceneManager() noexcept
{
    return s_publishedSceneManager.load(std::memory_order_acquire);
}

void MigrateGameObjectStores(GameObject *root, WorldStoreBundle &targetStores)
{
    if (!root)
        return;

    Transform *transform = root->GetTransform();
    const bool needsTransformMigration = (&transform->Store() != targetStores.transforms.get());
    const bool needsRegistryMigration = (transform->GetRegistry() != targetStores.components);

    if (needsRegistryMigration)
        transform->MigrateToRegistry(targetStores.components);
    if (needsTransformMigration)
        transform->MigrateToStore(*targetStores.transforms);

    for (const auto &comp : root->GetAllComponents()) {
        if (!comp)
            continue;
        if (comp->GetRegistry() != targetStores.components)
            comp->MigrateToRegistry(targetStores.components);
        if (auto *rigidbody = dynamic_cast<Rigidbody *>(comp.get())) {
            if (&rigidbody->Store() != targetStores.physics.get())
                rigidbody->MigrateToStore(*targetStores.physics);
        } else if (auto *collider = dynamic_cast<Collider *>(comp.get())) {
            if (&collider->Store() != targetStores.physics.get())
                collider->MigrateToStore(*targetStores.physics);
        }
    }
}

void MigrateGameObjectSubtreeStores(GameObject *root, WorldStoreBundle &targetStores)
{
    if (!root)
        return;

    MigrateGameObjectStores(root, targetStores);
    for (const auto &child : root->GetChildren()) {
        if (child)
            MigrateGameObjectSubtreeStores(child.get(), targetStores);
    }
}

} // namespace infernux
