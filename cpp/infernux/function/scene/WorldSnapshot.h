#pragma once

#include "ComponentDataStore.h"
#include "TransformECSStore.h"
#include "core/math/Random.h"
#include "physics/PhysicsBodyState.h"
#include "physics/PhysicsJointReaction.h"
#include "physics/PhysicsParticipant.h"
#include "physics/inxphygpu/InxPhyGpuSceneRuntime.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <vector>

namespace infernux
{

class RuntimeWorld;

/// Snapshot of one RuntimeWorld (CPU or GPU physics) at a completed frame boundary.
/// Restores the same live world while its scene and physical layout remain unchanged.
struct WorldSnapshot
{
    struct ClockState
    {
        float fixedTimeStep = 1.0f / 50.0f;
        double fixedTimeAccumulator = 0.0;
        float maxFixedDeltaTime = 1.0f / 3.0f;
        float timeScale = 1.0f;
        double time = 0.0;
        double unscaledTime = 0.0;
        float deltaTime = 0.0f;
        float unscaledDeltaTime = 0.0f;
        float smoothDeltaTime = 0.0f;
        double fixedTime = 0.0;
        double fixedUnscaledTime = 0.0;
    };

    struct TransformEntry
    {
        uint32_t sceneSlot = 0; // UINT32_MAX denotes persistent scene
        uint32_t ordinal = 0;
        int32_t parentOrdinal = -1;
        uint32_t componentCount = 0;
        uint64_t objectId = 0;
        uint64_t parentId = 0;
        glm::vec3 localPosition{0.0f};
        glm::vec3 localEulerAngles{0.0f};
        glm::quat localRotation{1.0f, 0.0f, 0.0f, 0.0f};
        glm::vec3 cachedWorldEulerAngles{0.0f};
        glm::vec3 localScale{1.0f};
        glm::mat4 cachedWorldMatrix{1.0f};
        uint8_t activeSelf = 1;
        uint8_t hasCachedWorldEulerAngles = 0;
        uint8_t worldEulerExact = 0;
        uint8_t dirty = 0;
        uint8_t worldMatrixDirty = 0;
    };

    struct RigidbodyEntry
    {
        uint32_t sceneSlot = 0;
        uint32_t ordinal = 0;
        uint64_t objectId = 0;
        glm::vec3 position{0.0f};
        glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
        glm::vec3 linearVelocity{0.0f};
        glm::vec3 angularVelocity{0.0f};
        uint8_t hasPhysicsPose = 0;
        uint8_t wasSleeping = 0;
    };

    uint64_t sourceWorldId = 0;
    uint64_t sourceEpoch = 0;
    uint64_t transformStructure = 0;
    uint32_t loadedSceneCount = 0;
    uint8_t hasPersistentScene = 0;
    uint8_t usesGpuPhysics = 0;
    uint64_t gpuJointCount = 0;
    uint64_t bodyIdentityRevision = 0;
    uint64_t surfaceRevision = 0;
    physics::inxphygpu::InxPhyGpuSceneRuntime::WorldStateSnapshot gpuState;
    std::vector<PhysicsParticipant::Checkpoint> participantStates;
    std::vector<uint32_t> sceneObjectCounts;
    std::vector<std::array<uint64_t, 3>> actors;
    std::vector<std::array<uint64_t, 3>> components;
    std::vector<uint64_t> joints;
    std::vector<PhysicsJointReaction> jointReactions;
    std::vector<uint8_t> physicsAuthors;
    ClockState clocks{};
    glm::vec3 gravity{0.0f};
    Random::Snapshot randomState{};
    std::vector<TransformEntry> transforms;
    std::vector<RigidbodyEntry> rigidbodies;
    std::vector<uint8_t> joltStateBytes;
    ComponentDataStore::ArenaSnapshot cdsArena;
    std::vector<uint8_t> pythonStateBytes;

    [[nodiscard]] std::vector<uint8_t> ToBytes() const;
    [[nodiscard]] static WorldSnapshot FromBytes(const uint8_t *data, size_t size);

    [[nodiscard]] static WorldSnapshot Capture(RuntimeWorld &world);
    static void ValidateRestore(const RuntimeWorld &world, const WorldSnapshot &snapshot);
    static void Restore(RuntimeWorld &world, const WorldSnapshot &snapshot);
    static void RestoreValidated(
        RuntimeWorld &world, const WorldSnapshot &snapshot,
        const std::shared_ptr<const physics::inxphygpu::InxPhyGpuFixedPublication> &preRestoredGpuPublication = nullptr,
        bool publishRenderer = true);
};

} // namespace infernux
