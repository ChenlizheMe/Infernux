#pragma once

#include "PhysicsDeviceBufferRange.h"
#include "PhysicsTargetReference.h"

#include <cstdint>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <optional>
#include <variant>
#include <vector>

namespace infernux
{
enum class ForceMode;

enum class PhysicsForceKind : uint8_t
{
    Force,
    Torque,
    ForceAtPosition,
};

/// Commands name the stable scene body. Backend slots are resolved during admission.
struct PhysicsBodyCommand
{
    struct Pose
    {
        std::optional<glm::vec3> position;
        std::optional<glm::quat> rotation;
        bool cancelDrive = true;
    };
    struct Velocity
    {
        std::optional<glm::vec3> linear, angular;
    };
    struct Force
    {
        PhysicsForceKind kind;
        ForceMode mode;
        glm::vec3 value;
        glm::vec3 point{0.0f};
    };
    struct ResetMotion
    {
        glm::vec3 position;
        glm::quat rotation;
        glm::vec3 linear, angular;
    };
    struct Activity
    {
        bool awake;
    };
    struct GravityFactor
    {
        float factor;
    };
    struct KinematicMove
    {
        std::optional<glm::vec3> position;
        std::optional<glm::quat> rotation;
        float duration;
        float maxSpeed = 0.0f;
        bool temporaryStatic = false;
    };

    uint32_t bodyId;
    std::variant<Pose, Velocity, Force, ResetMotion, KinematicMove, Activity, GravityFactor> operation;
};

/// Ordered author input retained by the scene until its next control or fixed boundary.
struct PhysicsSceneBodyCommand
{
    uint64_t worldId;
    PhysicsBodyCommand command;
    PhysicsTargetSource target{};
};

namespace physics::inxphygpu
{
struct InxPhyGpuSceneImpulseBatch
{
    uint64_t worldId;
    uint32_t substep;
    std::vector<uint32_t> bodyIds;
    std::vector<uint32_t> sourceFloatOffsets{};
    PhysicsDeviceBufferRange input;
};
} // namespace physics::inxphygpu
} // namespace infernux
