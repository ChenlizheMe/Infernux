// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../JointSettings.h"
#include "../PhysicsContactTypes.h"
#include "../PhysicsMass.h"
#include "../PhysicsShapeAuthoring.h"
#include "InxPhyGpuCollisionModel.h"

#include <Jolt/Physics/Collision/Shape/Shape.h>
#include <function/resources/PhysicMaterial/PhysicMaterial.h>
#include <memory>
#include <utility>
#include <variant>
#include <vector>

namespace infernux
{
struct PhysicsShapeLeaf;
}

namespace infernux::physics::inxphygpu
{

// A cached actor and multiple accepted or proposed layouts can outlive each other.
// Freeze the rows once, preserving author order and the lifetime of each target.
template <class T> class ImmutableSceneRows
{
  public:
    ImmutableSceneRows() = default;
    ImmutableSceneRows(std::vector<T> rows)
    {
        if (!rows.empty())
            m_rows = std::make_shared<const std::vector<T>>(std::move(rows));
    }

    [[nodiscard]] bool empty() const noexcept
    {
        return !m_rows;
    }
    [[nodiscard]] size_t size() const noexcept
    {
        return m_rows ? m_rows->size() : 0;
    }
    [[nodiscard]] const T &operator[](size_t index) const noexcept
    {
        return (*m_rows)[index];
    }
    [[nodiscard]] const T *begin() const noexcept
    {
        return m_rows ? m_rows->data() : nullptr;
    }
    [[nodiscard]] const T *end() const noexcept
    {
        return m_rows ? m_rows->data() + m_rows->size() : nullptr;
    }

  private:
    std::shared_ptr<const std::vector<T>> m_rows;
};

struct InxPhyGpuSceneCollider
{
    uint64_t componentId;
    uint64_t generation;
    uint32_t layer;
    uint32_t collisionMask;
    float friction;
    bool trigger;
    float bounciness = 0.0f;
    PhysicsMaterialCombine frictionCombine = PhysicsMaterialCombine::Average;
    PhysicsMaterialCombine bounceCombine = PhysicsMaterialCombine::Average;
};

struct InxPhyGpuArticulationLink
{
    uint64_t parentObjectId = 0;
    bool immovableRoot = false;
    uint32_t jointKind = 0;
    glm::vec3 anchor{0.0f};
    glm::vec3 axis{1.0f, 0.0f, 0.0f};
    float stiffness = 0.0f;
    float damping = 0.0f;
    float targetPosition = 0.0f;
    float armature = 0.0f;
    bool useLimits = false;
    float lowerLimit = 0.0f;
    float upperLimit = 0.0f;
    PhysicsArticulationAuthoring::BindPose bind;
};

struct InxPhyGpuSceneActor
{
    uint64_t objectId = 0;
    JPH::RefConst<JPH::Shape> shape;
    glm::vec3 position{0.0f};
    glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3 linearVelocity{0.0f};       // World velocity at the center of mass.
    glm::vec3 angularVelocity{0.0f};      // World axes.
    std::optional<PreparedBodyMass> mass; // Authored or geometry-derived dynamic tensor.
    bool kinematic = false;
    float gravityFactor = 1.0f;
    ImmutableSceneRows<InxPhyGpuSceneCollider> colliders;
    ModelRigidMotion motion;
    glm::vec3 scale{1.0f};
    uint32_t frozenAxes = 0; // World-space COM translation, then world-space rotation.
    uint32_t collisionDetectionMode = 0;
    std::optional<InxPhyGpuArticulationLink> articulation{};
    // Root center-of-mass space. No world pose, material or model-row dependencies.
    std::shared_ptr<const std::vector<PhysicsShapeLeaf>> localLeaves;
};

struct InxPhyGpuSceneSurfaceIdentity
{
    PhysicsTargetReference target;
    uint64_t gameObjectId;
    uint64_t colliderId;
    uint64_t generation = 0;
};

struct InxPhyGpuSceneCapture
{
    InxPhyGpuSceneActor actor;
    ImmutableSceneRows<InxPhyGpuSceneSurfaceIdentity> surfaces;
};

struct InxPhyGpuQueryShape
{
    const JPH::Shape &shape;
    glm::vec3 position;
    glm::quat rotation;
};

/// Cook explicit, unpublished poses into the native convex-query layout.
[[nodiscard]] std::vector<ModelWords> CookInxPhyGpuPair(const InxPhyGpuQueryShape &first,
                                                        const InxPhyGpuQueryShape &second);

struct InxPhyGpuSceneBodyBinding
{
    uint64_t objectId;
    uint32_t bodyRow;
    uint32_t position;
    uint32_t velocity;
    uint32_t surfaceCount;
};

struct InxPhyGpuSceneGeometryBinding
{
    InxPhyGpuSceneCollider collider;
    uint32_t subShape;
    uint32_t surface;
    JPH::RefConst<JPH::Shape> shape;
    glm::vec3 centerOfMassOffset;
    glm::quat localRotation;
};

struct InxPhyGpuSceneHinge
{
    glm::vec3 axis{0.0f, 1.0f, 0.0f};
    bool useLimits = false;
    float minimum = 0.0f, maximum = 0.0f;
    InxPhyGpuHingeDrive drive;
};

struct InxPhyGpuSceneSlider
{
    glm::vec3 axis{0.0f, 1.0f, 0.0f};
    bool useLimits = false;
    float minimum = 0.0f, maximum = 0.0f;
};

struct InxPhyGpuSceneDistance
{
    glm::vec3 connectedAnchor{0.0f}; // Baked local offset, or world position without a connected body.
    bool autoDistance = true;
    float minimum = 0.0f, maximum = 0.0f;
    float stiffness = 0.0f, damping = 0.0f;
    glm::vec3 localAnchor{0.0f}; // Author coordinates for axes collapsed when the joint bound.
};

struct InxPhyGpuSwingTwistTargets
{
    glm::vec4 orientation{0, 0, 0, 1}; // Authored XYZW, in constraint space.
    glm::vec3 angularVelocity{0.0f};   // Degrees/s, in owner constraint space.

    [[nodiscard]] ModelJointVectors Pack() const;
};

struct InxPhyGpuSwingTwistParameters
{
    ModelSwingTwistControls controls;
    InxPhyGpuSwingTwistTargets targets;

    explicit InxPhyGpuSwingTwistParameters(const SwingTwistJointSettings &settings);
};

[[nodiscard]] ModelSixDOFControls PackSixDOFControls(const SixDOFJointSettings &settings);

struct InxPhyGpuSceneJointFrame
{
    glm::vec3 anchor{0.0f};
    glm::quat orientation{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3 bindScale{1.0f};
    glm::vec3 localAnchor{0.0f};
};

/// Endpoint frames are body-local, or world-space for an endpoint without a body.
struct InxPhyGpuSceneJointReference
{
    InxPhyGpuSceneJointFrame owner, connected;
    float distance = 0.0f;
    bool captureWorldAnchor = false;
};

using InxPhyGpuSceneJointSettings = std::variant<std::monostate, InxPhyGpuSceneHinge, InxPhyGpuSceneSlider,
                                                 InxPhyGpuSceneDistance, SwingTwistJointSettings, SixDOFJointSettings>;

struct InxPhyGpuJointPoseTarget
{
    // Child rotation relative to the connected body. Empty restores the authored motor target.
    std::optional<glm::quat> relative;
};

struct InxPhyGpuArticulationDrive
{
    float stiffness, damping, target;

    [[nodiscard]] ModelWords Pack() const;
};

struct InxPhyGpuSceneJointUpdate
{
    uint64_t worldId;
    uint64_t jointId;
    std::variant<InxPhyGpuJointLimits, InxPhyGpuHingeDrive, InxPhyGpuDistanceSpring, InxPhyGpuSwingTwistParameters,
                 InxPhyGpuSwingTwistTargets, ModelSixDOFControls, InxPhyGpuJointPoseTarget, InxPhyGpuArticulationDrive>
        value;
};

struct InxPhyGpuSceneJoint
{
    uint32_t ownerActor;
    uint32_t connectedActor = NoModelIndex;
    glm::vec3 ownerAnchor{0.0f}; // Baked offset from the owner transform origin, in body axes.
    bool enableCollision = false;
    // This order matches the scene joint kinds in spatial_constraints.slang.
    InxPhyGpuSceneJointSettings settings;
    std::optional<InxPhyGpuSceneJointReference> reference{};
    glm::vec3 ownerLocalAnchor{0.0f};
    bool captureWorldAnchor = false;
    float breakForce = 0.0f, breakTorque = 0.0f;
    bool observeReaction = false;
    bool retainBreakState = false;
    bool startsBroken = false;
};

enum class InxPhyGpuSceneJointKind : uint32_t
{
    Fixed,
    Hinge,
    Slider,
    Distance,
    SwingTwist,
    SixDOF,
};

struct InxPhyGpuSceneJointBinding
{
    uint32_t row = NoModelIndex;
    InxPhyGpuSceneJointKind kind = InxPhyGpuSceneJointKind::Fixed;
    bool autoDistance = false;
    uint32_t parameterOffset = 0; // In ModelWords records within one world.
    InxPhyGpuSceneJointReference reference;
    std::array<uint32_t, 2> dynamicEndpoints{NoModelIndex, NoModelIndex};
    uint32_t poseTargetOffset = NoModelIndex;
    uint32_t worldAnchorOffset = NoModelIndex;
};

struct InxPhyGpuSceneModel
{
    InxPhyGpuModel model;
    InxPhyGpuCollisionModel collision;
    std::vector<InxPhyGpuSceneBodyBinding> bodies;         // Author actor order.
    std::vector<InxPhyGpuSceneGeometryBinding> geometries; // Device geometry order.
    std::vector<InxPhyGpuSceneJointBinding> jointBindings; // Author joint order.

    [[nodiscard]] bool Matches(const InxPhyGpuSceneModel &other) const;
    [[nodiscard]] bool MatchesForBatching(const InxPhyGpuSceneModel &other) const;

  private:
    [[nodiscard]] bool MatchesImpl(const InxPhyGpuSceneModel &other, bool perWorldParameters) const;
};

[[nodiscard]] InxPhyGpuSceneCapture PrepareInxPhyGpuSceneActor(const PhysicsActorAuthoring &author);

/// Translate one authored topology. Retains immutable cooked leaves for host shape reads.
[[nodiscard]] InxPhyGpuSceneModel BuildInxPhyGpuSceneModel(const std::vector<InxPhyGpuSceneActor> &actors,
                                                           const std::vector<InxPhyGpuSceneJoint> &joints,
                                                           const PhysicsColliderPairs &ignoredColliders,
                                                           float contactDistance, InxPhyGpuWorldInitialState &initial);

} // namespace infernux::physics::inxphygpu
