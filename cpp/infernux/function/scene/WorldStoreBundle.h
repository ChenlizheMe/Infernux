#pragma once

#include <cstdint>
#include <memory>
#include <unordered_map>

namespace infernux
{

class Component;
class TransformECSStore;
class PhysicsECSStore;
class SceneManager;
class GameObject;

struct ComponentRegistry
{
    std::unordered_map<uint64_t, Component *> entries;
};

/// ECS storage and component lookup owned by one RuntimeWorld.
struct WorldStoreBundle
{
    std::shared_ptr<ComponentRegistry> components;
    std::unique_ptr<TransformECSStore> transforms;
    std::unique_ptr<PhysicsECSStore> physics;
    uint32_t cdsArenaId = 0;

    explicit WorldStoreBundle(bool allocateCdsArena = true);
    ~WorldStoreBundle();

    WorldStoreBundle(const WorldStoreBundle &) = delete;
    WorldStoreBundle &operator=(const WorldStoreBundle &) = delete;
    WorldStoreBundle(WorldStoreBundle &&) = delete;
    WorldStoreBundle &operator=(WorldStoreBundle &&) = delete;

    /// Returns the active RuntimeWorld's bundle (via TLS WorldExecutionScope or
    /// SceneManager::CurrentWorld()), or the standalone fallback bundle when
    /// running isolated native unit tests outside SceneManager.
    [[nodiscard]] static WorldStoreBundle &Active() noexcept;
    [[nodiscard]] static WorldStoreBundle &Fallback() noexcept;

    static void PublishSceneManager(SceneManager *manager) noexcept;
    [[nodiscard]] static SceneManager *PublishedSceneManager() noexcept;
};

/// Migrate only this object's component/ECS storage; the caller owns child traversal.
void MigrateGameObjectStores(GameObject *object, WorldStoreBundle &targetStores);

/// Migrate a detached GameObject hierarchy into @p targetStores when it was
/// constructed outside @p targetStores's WorldExecutionScope. Fast no-op when
/// already owned by @p targetStores.
void MigrateGameObjectSubtreeStores(GameObject *root, WorldStoreBundle &targetStores);

} // namespace infernux
