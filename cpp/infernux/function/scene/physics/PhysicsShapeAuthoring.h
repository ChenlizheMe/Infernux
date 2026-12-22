#pragma once

#include <Jolt/Physics/Collision/Shape/Shape.h>
#include "PhysicsECSStore.h"
#include "PhysicsMass.h"
#include "PhysicsTargetReference.h"
#include <array>
#include <cstddef>
#include <function/resources/PhysicMaterial/PhysicMaterial.h>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

namespace infernux
{
class ArticulationBody;
class Collider;
class Rigidbody;
struct CookedGeometry;
struct PhysicsActorData;

/// Author metadata retained until a complete shape and its model are accepted.
struct PhysicsActorPublication
{
    PhysicsECSStore::RigidbodyHandle rigidbody;
    uint64_t rigidbodyComponentId = 0;
    // Static replicas of the same authored shape publish one collider revision.
    std::optional<uint64_t> sharedGeometryRevision;
    std::optional<glm::vec3> linearVelocity, angularVelocity;

    void AcceptGeometry(PhysicsActorHandle actor, uint32_t bodyId, uint64_t shapeRevision) const noexcept;
    /// The backend calls this only after it accepts the captured initial velocities.
    void ConsumeInitialVelocities(PhysicsActorHandle actor, uint32_t bodyId) const noexcept;

  private:
    friend struct PhysicsActorAuthoring;

    [[nodiscard]] static PhysicsActorPublication Capture(const PhysicsActorData &,
                                                         const std::vector<Collider *> &members, const Rigidbody *);
    struct ColliderCenter
    {
        PhysicsECSStore::ColliderHandle collider;
        glm::vec3 center;
    };
    struct MeshPublication
    {
        PhysicsECSStore::ColliderHandle collider;
        std::shared_ptr<const CookedGeometry> geometry;
    };
    std::vector<ColliderCenter> colliderCenters;
    std::vector<MeshPublication> meshPublications;
};

struct PhysicsSurfaceAuthoring
{
    PhysicsTargetReference target;
    uint64_t colliderId, generation;
    uint32_t layer, collisionMask;
    float friction, restitution;
    PhysicsMaterialCombine frictionCombine, bounceCombine;
    bool sensor;
    uint64_t gameObjectId = 0;
};

struct PhysicsArticulationAuthoring
{
    struct BindPose
    {
        glm::vec3 position{0.0f};
        glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
    };

    uint64_t parentObjectId = 0;
    bool immovableRoot = false;
    uint32_t jointKind = 0; // 0=Fixed, 1=Revolute, 2=Prismatic, 3=Spherical
    glm::vec3 anchor{0.0f};
    glm::vec3 axis{1.0f, 0.0f, 0.0f};
    float stiffness = 0.0f;
    float damping = 0.0f;
    float targetPosition = 0.0f;
    float armature = 0.0f;
    bool useLimits = false;
    float lowerLimit = 0.0f;
    float upperLimit = 0.0f;
    BindPose bind;

    /// Capture the authored relative frame independently of materialized solver poses.
    bool RefreshBind(const ArticulationBody &body);

  private:
    struct BindFrame
    {
        uint64_t transformId, generation;
        std::array<uint64_t, 2> revision;
        glm::vec3 position, scale;
        glm::quat rotation;

        [[nodiscard]] bool Matches(uint64_t id, uint64_t lifetime) const noexcept
        {
            return transformId == id && generation == lifetime;
        }
    };
    std::shared_ptr<const std::vector<BindFrame>> m_bindFrames;
};

struct PhysicsRigidbodyAuthoring
{
    PhysicsTargetReference target;
    std::optional<PreparedBodyMass> mass;
    int constraints, collisionDetectionMode;
    float drag, angularDrag, maxLinearVelocity, maxAngularVelocity;
    bool kinematic;
    float gravityFactor;
    std::optional<PhysicsArticulationAuthoring> articulation{};
};

/// Backend-independent component and shape input belonging to one author pose.
/// The owner publishes the captured geometry and consumes staged velocities
/// only after the selected backend accepts them.
struct PhysicsActorAuthoring
{
    JPH::RefConst<JPH::Shape> shape;
    glm::vec3 position, scale;
    glm::quat rotation;
    uint64_t objectId;
    int objectLayer;
    std::vector<PhysicsSurfaceAuthoring> surfaces;
    std::optional<PhysicsRigidbodyAuthoring> body;
    PhysicsActorPublication publication;

    /// A pending child cook leaves the entire previous actor revision in use.
    [[nodiscard]] static std::optional<PhysicsActorAuthoring> Capture(const PhysicsActorData &actor,
                                                                      const PhysicsActorAuthoring *previous = nullptr);
};

/// Owner-thread authoring: capture all active collider geometry as one shape.
/// Null means the whole candidate is not ready; pending children still begin
/// cooking. Returned children already contain world scale, so relative actor
/// transforms contribute only rigid translation and rotation.
JPH::RefConst<JPH::Shape> BuildActorShape(const PhysicsActorData &actor);

struct PreparedObjectGraphPhysics
{
    std::unordered_map<GameObject *, std::shared_ptr<JoltCpuBodyReservation>> allocations;
    bool preparesGpuActors = false;
};

/// Prepare shapes for a detached graph in its prospective hierarchy before
/// publishing it. A replacement needs complete geometry before retiring the
/// old graph. New instances can still have a mesh cook pending after preflight.
[[nodiscard]] PreparedObjectGraphPhysics PrepareDetachedPhysicsActors(const RuntimeWorld &world,
                                                                      const std::vector<GameObject *> &roots,
                                                                      const std::vector<GameObject *> &replaced);
} // namespace infernux
