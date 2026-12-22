/**
 * @file Rigidbody.h
 * @brief Rigidbody component — dynamic/kinematic body physics.
 *
 * Owns the GameObject's dynamic or kinematic body, including bodies with no
 * collision shapes. Collider components contribute shapes to this actor.
 */

#pragma once

#include "PhysicsBody.h"
#include "RigidbodyMassProperties.h"
#include "physics/PhysicsBodyState.h"
#include "physics/PhysicsECSStore.h"
#include <cstdint>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <optional>
#include <tuple>

namespace infernux
{

struct PhysicsBodyMotionState;
enum class PhysicsStateFields : uint32_t;

/**
 * @brief Unity-style ForceMode for AddForce / AddTorque.
 */
enum class ForceMode
{
    Force = 0,     ///< Continuous force (mass-dependent), applied over time (N)
    Acceleration,  ///< Continuous acceleration (mass-independent), applied over time (m/s²)
    Impulse,       ///< Instant force impulse (mass-dependent) (N·s)
    VelocityChange ///< Instant velocity change (mass-independent) (m/s)
};

/**
 * @brief Unity-style RigidbodyConstraints bitmask.
 *
 * Values match Unity's enum so scripts can use the same constants.
 */
enum class RigidbodyConstraints : int
{
    None = 0,
    FreezePositionX = 2,
    FreezePositionY = 4,
    FreezePositionZ = 8,
    FreezeRotationX = 16,
    FreezeRotationY = 32,
    FreezeRotationZ = 64,
    FreezePosition = 2 | 4 | 8,    // 14
    FreezeRotation = 16 | 32 | 64, // 112
    FreezeAll = 14 | 112           // 126
};

/// Allow bitwise OR/AND for RigidbodyConstraints.
inline RigidbodyConstraints operator|(RigidbodyConstraints a, RigidbodyConstraints b)
{
    return static_cast<RigidbodyConstraints>(static_cast<int>(a) | static_cast<int>(b));
}
inline RigidbodyConstraints operator&(RigidbodyConstraints a, RigidbodyConstraints b)
{
    return static_cast<RigidbodyConstraints>(static_cast<int>(a) & static_cast<int>(b));
}
inline RigidbodyConstraints operator~(RigidbodyConstraints a)
{
    return static_cast<RigidbodyConstraints>(~static_cast<int>(a));
}

/// Collision detection modes for scene rigidbodies.
enum class CollisionDetectionMode : int
{
    Discrete = 0,
    Continuous = 1,
    ContinuousDynamic = 2
};

enum class RigidbodyInterpolation : int
{
    None = 0,
    Interpolate = 1,
};

/**
 * @brief Rigidbody component — drives physics simulation on a GameObject.
 *
 * Owns one physics actor. Collider components supply its collision shapes;
 * a Rigidbody with no Collider still participates in dynamics and joints.
 */
class Rigidbody : public PhysicsBody
{
  public:
    using ECSHandle = PhysicsECSStore::RigidbodyHandle;

    Rigidbody();
    ~Rigidbody() override;

    [[nodiscard]] virtual bool IsArticulationBody() const noexcept
    {
        return false;
    }

    [[nodiscard]] uint32_t GetBodyId() const;
    [[nodiscard]] uint32_t GetParticipatingBodyId() const;
    [[nodiscard]] std::optional<std::tuple<uint32_t, uint32_t, uint64_t, uint64_t>> GetResultTargetEpoch() const;
    [[nodiscard]] ECSHandle GetECSHandle() const
    {
        return m_ecsHandle;
    }

    [[nodiscard]] PhysicsECSStore &Store() const noexcept
    {
        return *m_store;
    }
    void MigrateToStore(PhysicsECSStore &targetStore);

    // ====================================================================
    // Lifecycle
    // ====================================================================

    void Awake() override;
    void OnHierarchyPublished() override;
    void OnEnable() override;
    void OnDisable() override;
    void OnDestroy() override;

    // ====================================================================
    // Properties (Unity-style)
    // ====================================================================

    /// @brief Mass in kilograms (Unity: Rigidbody.mass). Default 1.
    [[nodiscard]] float GetMass() const
    {
        return Data().mass;
    }
    void SetMass(float mass);
    void ValidateMass(float mass) const;

    /// Explicit local COM and principal inertia (kg m^2), expressed at unit
    /// object scale. Rotation maps principal axes into body-local axes.
    void SetMassProperties(float mass, const glm::vec3 &center, const glm::vec3 &moments, const glm::quat &rotation);
    void ResetMassProperties();
    [[nodiscard]] const std::optional<RigidbodyMassProperties> &GetAuthoredMassProperties() const
    {
        return m_massProperties;
    }

    /// @brief Linear drag (Unity: Rigidbody.drag). Default 0.
    [[nodiscard]] float GetDrag() const
    {
        return Data().drag;
    }
    void SetDrag(float drag);

    /// @brief Angular drag (Unity: Rigidbody.angularDrag). Default 0.05.
    [[nodiscard]] float GetAngularDrag() const
    {
        return Data().angularDrag;
    }
    void SetAngularDrag(float drag);

    /// @brief Use gravity? (Unity: Rigidbody.useGravity). Default true.
    [[nodiscard]] bool GetUseGravity() const
    {
        return Data().useGravity;
    }
    void SetUseGravity(bool use);

    /// @brief Is kinematic? (Unity: Rigidbody.isKinematic). Default false.
    [[nodiscard]] bool IsKinematic() const
    {
        return Data().isKinematic;
    }
    void SetIsKinematic(bool kinematic);

    // ---- Constraints ----

    /// @brief Freeze position/rotation axes (Unity: Rigidbody.constraints).
    [[nodiscard]] int GetConstraints() const
    {
        return Data().constraints;
    }
    void SetConstraints(int constraints);

    /// @brief Shortcut: freeze all rotation axes (Unity: Rigidbody.freezeRotation).
    [[nodiscard]] bool GetFreezeRotation() const
    {
        return (Data().constraints & static_cast<int>(RigidbodyConstraints::FreezeRotation)) ==
               static_cast<int>(RigidbodyConstraints::FreezeRotation);
    }
    void SetFreezeRotation(bool freeze);

    // ---- Collision detection ----

    /// @brief Collision detection mode (Unity: Rigidbody.collisionDetectionMode).
    [[nodiscard]] int GetCollisionDetectionMode() const
    {
        return Data().collisionDetectionMode;
    }
    void SetCollisionDetectionMode(int mode);

    [[nodiscard]] int GetInterpolation() const
    {
        return Data().interpolation;
    }
    void SetInterpolation(int mode);

    // ---- Velocity limits ----

    /// @brief Maximum angular velocity in rad/s (Unity: Rigidbody.maxAngularVelocity). Default 7.
    [[nodiscard]] float GetMaxAngularVelocity() const
    {
        return Data().maxAngularVelocity;
    }
    void SetMaxAngularVelocity(float vel);

    /// @brief Maximum linear velocity in m/s (Unity: Rigidbody.maxLinearVelocity).
    [[nodiscard]] float GetMaxLinearVelocity() const
    {
        return Data().maxLinearVelocity;
    }
    void SetMaxLinearVelocity(float vel);

    // ---- Velocity (read/write) ----

    /// @brief Linear velocity in world space (Unity: Rigidbody.velocity).
    [[nodiscard]] glm::vec3 GetVelocity() const;
    void SetVelocity(const glm::vec3 &vel);

    /// @brief Angular velocity in world space (Unity: Rigidbody.angularVelocity).
    [[nodiscard]] glm::vec3 GetAngularVelocity() const;
    void SetAngularVelocity(const glm::vec3 &vel);

    // ---- Forces ----

    /// @brief Add a force to the rigidbody (Unity: Rigidbody.AddForce).
    void AddForce(const glm::vec3 &force, ForceMode mode = ForceMode::Force);

    /// @brief Add a torque to the rigidbody (Unity: Rigidbody.AddTorque).
    void AddTorque(const glm::vec3 &torque, ForceMode mode = ForceMode::Force);

    /// @brief Add a force at a world-space position (Unity: Rigidbody.AddForceAtPosition).
    void AddForceAtPosition(const glm::vec3 &force, const glm::vec3 &position, ForceMode mode = ForceMode::Force);

    // ---- Kinematic movement ----

    /// @brief Schedule a kinematic move; presentation follows the configured interpolation mode.
    /// @throws std::logic_error if this is not an active kinematic body with a resident body.
    void MovePosition(const glm::vec3 &position);

    /// @brief Schedule a kinematic rotation without teleporting the presentation Transform.
    /// @throws std::logic_error if this is not an active kinematic body with a resident body.
    void MoveRotation(const glm::quat &rotation);

    // ---- Read-only world info ----

    /// @brief World-space center of mass (Unity: Rigidbody.worldCenterOfMass).
    [[nodiscard]] glm::vec3 GetWorldCenterOfMass() const;
    [[nodiscard]] glm::vec3 GetInertiaTensor() const;
    [[nodiscard]] glm::quat GetInertiaTensorRotation() const;
    [[nodiscard]] PhysicsBodyMotionState GetMotionState() const;
    [[nodiscard]] PhysicsBodyMotionState GetMotionState(PhysicsStateFields fields) const;

    /// Reset an episode's resident bodies together, including solver history.
    /// States use world poses/velocities; shape, constraints and IDs are retained.
    static void ResetMotionStates(const std::vector<Rigidbody *> &bodies, std::vector<PhysicsBodyMotionState> states);

    /// @brief World-space position of the rigidbody (Unity: Rigidbody.position).
    [[nodiscard]] glm::vec3 GetPosition() const;
    void SetPosition(const glm::vec3 &position);

    /// @brief World-space rotation of the rigidbody (Unity: Rigidbody.rotation).
    [[nodiscard]] glm::quat GetRotation() const;
    void SetRotation(const glm::quat &rotation);

    // ---- Sleep ----

    /// @brief Is the rigidbody sleeping? (Unity: Rigidbody.IsSleeping())
    [[nodiscard]] bool IsSleeping() const;

    /// @brief Wake the rigidbody up. (Unity: Rigidbody.WakeUp())
    void WakeUp();

    /// @brief Put the rigidbody to sleep. (Unity: Rigidbody.Sleep())
    void Sleep();

    // ====================================================================
    // Internal — used by Collider and SceneManager
    // ====================================================================

    /// Publish a completed body-origin sample in parent-first order. The
    /// physics owner supplies the state once; this does not query a backend.
    bool SyncPhysicsToTransform(const PhysicsBodyMotionState &state, bool sleeping, bool snap = false);
    bool RebaseCpuPhysicsPose();
    [[nodiscard]] std::optional<PhysicsBodyPoseUpdate> PreviewCpuPresentationPose(const PhysicsBodyPoseUpdate *update,
                                                                                  bool sleeping, bool fixed,
                                                                                  bool interpolated, float alpha) const;
    [[nodiscard]] uint8_t WritablePhysicsPoseChannels(bool gpuRead = false) const;
    /// Cache only a pose explicitly requested by a CPU consumer, after that
    /// consumer applied its author-channel protection to the Transform.
    /// The latest requested sample is retained; no fixed-step history is read.
    void CacheCpuPhysicsPose(const glm::vec3 &position, const glm::quat &rotation, bool positionApplied = true,
                             bool rotationApplied = true);

    /// Whether a queued authored target still owns either requested CPU pose channel.
    [[nodiscard]] bool HasPendingPhysicsTarget(uint8_t channels) const;
    /// Complete only the matching source after its numerical publication.
    /// This releases metadata; it does not materialize or apply a CPU pose.
    void CompletePhysicsTarget(const PhysicsTargetSource &source, uint8_t channels);

    /// @brief Apply render interpolation between previous and current physics poses.
    bool ApplyInterpolatedTransform(float alpha);

    /// @brief Publish an authored Transform pose to the physics body.
    ///
    /// Direct Transform writes are a distinct path from MovePosition: outside
    /// a fixed step they are committed as an immediate teleport and reset the
    /// interpolation history, so an older presentation pose cannot overwrite
    /// the authored value on the next frame. During a fixed step, kinematic
    /// bodies retain their velocity-producing drive semantics.
    void SyncExternalMovesToPhysics(float fixedDeltaTime, uint8_t ancestorPoseChannels);

    /// @brief Does this Rigidbody have a native body?
    ///        Returns true when the actor is allocated.
    [[nodiscard]] bool HasBody() const;

    /// Capture the authored Transform baseline when staging an actor. Model
    /// Configuration is captured when the physics actor is prepared.
    void CaptureAuthorPoseCache();

    /// Submit commands waiting for this Rigidbody's model or broadphase add.
    void FlushPendingBodyCommands();

    // ====================================================================
    // Type info
    // ====================================================================

    [[nodiscard]] const char *GetTypeName() const override
    {
        return "Rigidbody";
    }

    // ====================================================================
    // Serialization
    // ====================================================================

    [[nodiscard]] nlohmann::json SerializeDocument() const override;
    static void ValidateSerializedDocument(const nlohmann::json &document);
    bool DeserializeDocument(const nlohmann::json &document) override;
    [[nodiscard]] std::unique_ptr<Component> Clone() const override;

  protected:
    void CopyRigidbodyAuthoringTo(Rigidbody &clone) const;

  private:
    friend class Ragdoll;
    enum class BodyCommandKind : uint8_t
    {
        Force,
        Torque,
        ForceAtPosition,
        SetLinearVelocity,
        SetAngularVelocity,
    };

    struct BodyCommand
    {
        BodyCommandKind kind;
        glm::vec3 value;
        glm::vec3 position{0.0f};
        ForceMode mode = ForceMode::Force;

        [[nodiscard]] bool RequiresResidency() const
        {
            return kind <= BodyCommandKind::ForceAtPosition;
        }
    };

    [[nodiscard]] glm::vec3 GetPendingVelocity(BodyCommandKind kind, const glm::vec3 &initial) const;
    void SubmitBodyCommand(BodyCommand command);
    void ApplyBodyCommand(class PhysicsWorld &world, uint32_t bodyId, const BodyCommand &command);

    /// Notify all sibling Colliders to rebuild their Jolt body type.
    void NotifyCollidersBodyTypeChanged();
    void CacheActorPose(const glm::vec3 &position, const glm::quat &rotation);
    bool PublishPhysicsPose(const glm::vec3 &position, const glm::quat &rotation);

    /// Apply drag damping (called via Jolt motion properties).
    void ApplyDragSettings();

    /// Apply constraints (allowed DOFs) to all sibling Collider bodies.
    void ApplyConstraints();

    /// Apply motion quality to all sibling Collider bodies.

    /// Apply velocity limits to all sibling Collider bodies.
    void ApplyVelocityLimits();

    /// Returns the active PhysicsWorld if this Rigidbody's GameObject is valid
    /// and physics is initialised; otherwise nullptr.  @p outGo receives the
    /// GameObject pointer (may be nullptr on failure).
    class PhysicsWorld *GetActivePhysicsWorld(GameObject *&outGo) const;

    /// Invoke @p fn(PhysicsWorld&, bodyId) for every unique Jolt body on this GO.
    template <typename Fn> void ForEachBody(Fn &&fn);

    /// Teleport the actor body to @p pos / @p rot while preserving velocity,
    /// and update the transform/interpolation caches.
    void TeleportBodies(PhysicsWorld &pw, GameObject *go, const glm::vec3 &pos, const glm::quat &rot,
                        bool publishTransform = true);

    /// Nested dynamic actors keep independent solver poses when this actor
    /// moves, including sleeping actors absent from the active readback list.

    /// Pool-backed data — read access
    [[nodiscard]] const RigidbodyECSData &Data() const
    {
        return m_store->GetRigidbody(m_ecsHandle);
    }
    /// Pool-backed data — write access
    [[nodiscard]] RigidbodyECSData &DataMut() const
    {
        return m_store->GetRigidbody(m_ecsHandle);
    }

    PhysicsECSStore *m_store = nullptr;
    ECSHandle m_ecsHandle;
    std::optional<RigidbodyMassProperties> PrepareMass(float mass) const;
    std::optional<RigidbodyMassProperties> m_massProperties;
    std::vector<BodyCommand> m_pendingBodyCommands;
};

} // namespace infernux
