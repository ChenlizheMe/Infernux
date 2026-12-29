// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../PhysicsBodyCommand.h"
#include "../PhysicsBodyState.h"
#include "../PhysicsContactPublication.h"
#include "../PhysicsECSStore.h"
#include "../PhysicsGpuRenderBindings.h"
#include "../PhysicsInitializationTiming.h"
#include "../PhysicsJointReaction.h"
#include "../PhysicsRaycastHit.h"
#include "../PhysicsShapeState.h"
#include "../PhysicsTargetReference.h"
#include "InxPhyGpuParticleExport.h"
#include "InxPhyGpuSceneModel.h"
#include "InxPhyGpuStep.h"

#include <array>
#include <core/threading/FrameWorkOwner.h>
#include <exception>
#include <functional>
#include <unordered_map>
#include <variant>

namespace infernux
{
class PhysicsParticipant;
struct PhysicsFixedMotionRows;
} // namespace infernux

namespace infernux::physics::inxphygpu
{

struct InxPhyGpuSceneLayout;
class InxPhyGpuSceneRuntime;
struct InxPhyGpuScenePoseTargets;
struct InxPhyGpuSceneKinematicTargets;

struct InxPhyGpuRegisteredBody
{
    uint32_t bodyId;
    uint64_t shapeRevision;
    PhysicsActorHandle actor{};
    ImmutableSceneRows<InxPhyGpuSceneSurfaceIdentity> surfaces{}; // Author collider order.
    PhysicsTargetReference bodyTarget{};
};

struct InxPhyGpuRegisteredJoint
{
    uint64_t jointId;
    uint32_t authorRow;
    std::optional<InxPhyGpuJointPoseTarget> authoredPose{};
};

struct InxPhyGpuRegisteredWorld
{
    uint64_t worldId;
    std::vector<InxPhyGpuRegisteredBody> bodies; // Scene model author order.
    std::vector<InxPhyGpuRegisteredJoint> joints{};
    uint64_t simulationEpoch = 0;
    std::shared_ptr<const InxPhyGpuWorldInitialState> initial;
    // Cooked once per world topology. GPU batching may place it in a new runtime.
    uint64_t topologyGeneration = 0;
    std::shared_ptr<const InxPhyGpuSceneModel> model;
};

struct InxPhyGpuSceneSetup
{
    std::shared_ptr<const InxPhyGpuSceneModel> model;
    InxPhyGpuRegisteredWorld world;
};

struct InxPhyGpuTopologyJoint
{
    uint64_t id;
    uint32_t ownerBody, connectedBody;
    glm::vec3 ownerAnchor, ownerLocalAnchor;
    bool enableCollision;
    InxPhyGpuSceneJointSettings settings;
    std::optional<glm::quat> poseTarget;
    float breakForce = 0.0f, breakTorque = 0.0f;
    bool observeReaction = false;
    bool startsBroken = false;
};

struct InxPhyGpuFixedPublication;

struct InxPhyGpuScenePredecessor
{
    const InxPhyGpuFixedPublication *publication;
    const InxPhyGpuSceneRuntime *runtime;
    bool stealTransientScratch = false;
};

/// Prepare a device layout from a complete candidate graph. Endpoint identity
/// is translated to model rows without touching registered actors or joints.
[[nodiscard]] InxPhyGpuSceneSetup
BuildInxPhyGpuSceneSetup(ContactStreamIdentity identity, std::vector<InxPhyGpuRegisteredBody> bodies,
                         const std::vector<InxPhyGpuSceneActor> &actors, std::vector<InxPhyGpuTopologyJoint> joints,
                         const PhysicsColliderPairs &ignoredColliders, float contactDistance,
                         const InxPhyGpuFixedPublication *previous);

struct InxPhyGpuSceneParticipants
{
    uint64_t worldId;
    std::vector<std::weak_ptr<PhysicsParticipant>> owners;
};

struct InxPhyGpuFixedWorld
{
    ContactStreamIdentity identity; // Identity of the state in bodyStates, even when the attempted step was rejected.
    uint32_t status = 0;
    uint64_t attemptedFixedStepIndex = 0; // The request that produced status.
    bool projectStateInvalidated = false;
    uint32_t completedTicks = 0;
    float clockSeconds = 0.0f;
    bool quiescentHeader = false;
    uint32_t solverStep = 0; // Numerical ordinal, which can rewind independently of the publication identity.
    bool clockOnDevice = false;

    [[nodiscard]] bool HasAcceptedOutput() const noexcept
    {
        return !projectStateInvalidated && (status == 0 || completedTicks != 0);
    }
    [[nodiscard]] bool CanRetryFromAcceptedState() const noexcept
    {
        // A sweep with an uncertified suffix needs a shorter interval, not
        // more rows. Both changes of layout need the same accepted snapshot.
        constexpr uint32_t growable = 1u | 2u | 4u | SceneCcdImpactCapacityExceeded;
        return !projectStateInvalidated && status != 0 &&
               (status == SceneCcdUnresolvedSweep || (status & ~growable) == 0);
    }
};

struct InxPhyGpuBodyPoseRows
{
    PhysicsGpuPoseSource source;
    std::shared_ptr<const InxPhyGpuSceneLayout> layout;

    [[nodiscard]] std::optional<PhysicsGpuBodyPoseBinding> FindBody(uint64_t worldId, PhysicsActorHandle actor,
                                                                    uint32_t bodyId) const;
    [[nodiscard]] std::optional<PhysicsGpuMotionBinding> FindMotion(uint64_t worldId, uint32_t bodyId) const;
};

struct InxPhyGpuFixedPublication
{
    rhi::SubmissionTicket submission;
    std::shared_ptr<rhi::ComputeBuffer> bodyStates;
    std::vector<InxPhyGpuFixedWorld> worlds;
    std::vector<InxPhyGpuBodyState> hostBodies;
    PhysicsStateFields observedFields = PhysicsStateFields::None;
    std::vector<std::vector<InxPhyGpuContactReport>> contacts; // Substep-major, then enrolled world.
    std::vector<std::vector<uint32_t>> stationaryReportBodies; // Per world when stationary contact elision ran.
    std::shared_ptr<const InxPhyGpuConstraintTape> constraintTape;
    struct PrecomputedParticleCollisions
    {
        const Scene *scene = nullptr;
        const InxPhyGpuFixedPublication *priorPublication = nullptr;
        const particle::GpuParticleCollisionDevicePayload *stickyBase = nullptr;
        const particle::GpuParticleCollisionDevicePayload *stickyBaseAlt = nullptr;
        std::shared_ptr<particle::GpuParticleCollisionDevicePayload> movingFromPriorPub;
        std::shared_ptr<particle::GpuParticleCollisionDevicePayload> movingFromSticky;
        std::shared_ptr<particle::GpuParticleCollisionDevicePayload> movingFromStickyAlt;
        std::shared_ptr<particle::GpuParticleCollisionDevicePayload> stationary;
    };
    std::shared_ptr<PrecomputedParticleCollisions> precomputedParticles;
    uint32_t bodiesPerWorld = 0;
    uint32_t substeps = 1;

    [[nodiscard]] bool IsFixed() const noexcept
    {
        return m_integrated;
    }
    [[nodiscard]] bool HasUnadvancedWorlds() const noexcept
    {
        return m_unadvancedWorlds;
    }
    [[nodiscard]] bool IsQuiescentSkipped() const noexcept
    {
        return m_quiescentSkipped;
    }
    [[nodiscard]] bool SharesBodyStates(const InxPhyGpuFixedPublication &other) const noexcept
    {
        return bodyStates && bodyStates == other.bodyStates && m_layout == other.m_layout &&
               worlds.size() == other.worlds.size();
    }
    [[nodiscard]] std::optional<uint32_t> FindAcceptedWorld(ContactStreamIdentity identity) const;
    [[nodiscard]] uint32_t WorldRow(uint64_t worldId) const;
    /// Move this member's retry lease out of a shared receipt. Empty means that
    /// the member had no growable capacity rejection or already consumed it.
    [[nodiscard]] std::vector<rhi::ComputeBufferRead> TakeCapacityState(uint32_t world);
    using MotionRange = std::pair<const PhysicsBodyMotionState *, const PhysicsBodyMotionState *>;
    [[nodiscard]] std::optional<MotionRange> ObservedMotion(uint64_t worldId) const;
    struct ObservedJoint
    {
        uint64_t jointId = 0;
        PhysicsGpuJointMotion motion{};
    };
    using JointMotionRange = std::pair<const ObservedJoint *, const ObservedJoint *>;
    [[nodiscard]] std::optional<JointMotionRange> ObservedJointMotion(uint64_t worldId) const;
    using JointReactionRange = std::pair<const PhysicsJointReaction *, const PhysicsJointReaction *>;
    [[nodiscard]] std::optional<JointReactionRange> ObservedJointReactions(uint64_t worldId) const;
    [[nodiscard]] bool HasRestoredJointState() const noexcept
    {
        return m_hasUnreadRestoredJoints;
    }
    [[nodiscard]] bool IsJointBroken(uint64_t worldId, uint64_t jointId) const;
    [[nodiscard]] const InxPhyGpuFixedWorld &WorldState(uint64_t worldId) const
    {
        return worlds[WorldRow(worldId)];
    }
    [[nodiscard]] std::optional<InxPhyGpuSceneJointReference> FindJointReference(uint32_t world,
                                                                                 uint64_t jointId) const;
    [[nodiscard]] PhysicsGpuPoseSource PoseSource(uint32_t world) const;
    [[nodiscard]] InxPhyGpuBodyPoseRows RenderPoseRows() const;
    [[nodiscard]] std::optional<PhysicsGpuBodyPoseBinding> FindPoseBody(uint32_t world, PhysicsActorHandle actor,
                                                                        uint32_t bodyId) const;
    [[nodiscard]] bool HasUneditedBody(uint32_t world, PhysicsActorHandle actor, uint32_t bodyId,
                                       uint64_t shapeRevision) const noexcept;
    [[nodiscard]] PhysicsGpuMotionExport GatherMotion(uint32_t world, const std::vector<uint32_t> &bodies) const;
    [[nodiscard]] PhysicsGpuBoxExport GatherBoxes(uint32_t world, const std::vector<uint32_t> &bodies,
                                                  bool includeTriggers) const;
    /// Consume the accepted world's reports in solver substep order.
    void PublishContacts(uint32_t world, PhysicsContactPublication &destination,
                         const PhysicsContactPublication::Policy &policy);

  private:
    friend class InxPhyGpuSceneRuntime;
    void DecodeJointReactions(std::vector<ModelWords> states, const std::vector<ModelVector> &values,
                              const std::vector<uint32_t> *enabled = nullptr) const;
    void ResolveRestoredJointState() const;
    std::shared_ptr<const InxPhyGpuSceneLayout> m_layout;
    std::shared_ptr<const InxPhyGpuScenePoseTargets> m_poseTargets;
    std::shared_ptr<const InxPhyGpuSceneKinematicTargets> m_kinematicTargets;
    std::vector<std::pair<uint32_t, uint32_t>> m_pendingWrenchRows;
    std::shared_ptr<rhi::ComputeBuffer> m_pendingWrenches;
    std::shared_ptr<rhi::ComputeBuffer> m_jointParameters;
    std::shared_ptr<rhi::ComputeBuffer> m_jointState, m_jointReaction;
    std::shared_ptr<const std::vector<ModelWords>> m_sharedConvexSource;
    std::shared_ptr<rhi::ComputeBuffer> m_convexModelBuffer;
    uint32_t m_reactionJointCount = 0;
    mutable std::vector<ModelWords> m_jointStates;
    mutable std::vector<ModelVector> m_jointValues;
    mutable std::vector<std::vector<PhysicsJointReaction>> m_jointReactions;
    mutable bool m_hasUnreadRestoredJoints = false;
    // Failed retryable receipts retain their accepted per-world solver slices
    // before a disjoint batch can write the shared runtime again.
    std::vector<std::vector<rhi::ComputeBufferRead>> m_capacityState;
    std::vector<PhysicsBodyMotionState> m_observedMotion;
    std::vector<std::pair<size_t, size_t>> m_observedMotionRanges;
    std::vector<ObservedJoint> m_observedJoints;
    std::vector<std::pair<size_t, size_t>> m_observedJointRanges;
    bool m_integrated = false;
    bool m_unadvancedWorlds = false;
    bool m_quiescentSkipped = false;
};

struct InxPhyGpuHostBody
{
    PhysicsBodyPoseUpdate pose;
    uint64_t shapeRevision;
    glm::vec3 centerOfMass, linearVelocity, angularVelocity;
    bool sleeping;
};

struct InxPhyGpuSceneBodyRead
{
    ContactStreamIdentity identity;
    std::shared_ptr<rhi::PreparedComputeBatch> packet;

    /// Consume completed motion rows in the caller's requested body order.
    [[nodiscard]] std::vector<InxPhyGpuHostBody> ReadHostBodies() const;

  private:
    friend class InxPhyGpuSceneRuntime;
    PhysicsGpuMotionRead m_motion;
};

struct InxPhyGpuSceneShapeRead
{
    ContactStreamIdentity identity;
    std::shared_ptr<rhi::PreparedComputeBatch> packet;

    [[nodiscard]] std::vector<PhysicsShapeState> ReadHostShapes() const;

  private:
    friend class InxPhyGpuSceneRuntime;
    std::shared_ptr<const InxPhyGpuSceneLayout> m_layout;
    PhysicsGpuMotionRead m_motion;
    std::vector<uint32_t> m_leaves;
    uint32_t m_world = 0, m_body = 0;
};

struct InxPhyGpuSceneRayBatch
{
    ContactStreamIdentity identity;
    InxPhyGpuPreparedRayBatch query;

    /// Materialize the ordinary scene hits on the owner thread after submission.
    /// Consumes the host readback. The batch retains the queried world's layout.
    [[nodiscard]] std::vector<RaycastHit> ReadHostHits(uint32_t *total = nullptr) const;
    [[nodiscard]] RaycastHit ReadHostHit() const;

  private:
    friend class InxPhyGpuSceneRuntime;
    struct RayLine
    {
        glm::vec3 origin, direction;
    };
    std::shared_ptr<const InxPhyGpuSceneLayout> m_layout;
    std::vector<RayLine> m_lines;
    uint32_t m_world = 0, m_allHitCapacity = 0;
};

struct InxPhyGpuSceneBodyBoundsRead
{
    ContactStreamIdentity identity;
    InxPhyGpuPreparedBodyBounds query;

    [[nodiscard]] std::vector<uint32_t> ReadHostBodyIds() const;

  private:
    friend class InxPhyGpuSceneRuntime;
    std::shared_ptr<const InxPhyGpuSceneLayout> m_layout;
    uint32_t m_world = 0;
};

struct InxPhyGpuSceneVolumeRead
{
    std::shared_ptr<rhi::PreparedComputeBatch> packet;

    [[nodiscard]] std::vector<Collider *> ReadOverlaps() const;
    [[nodiscard]] RaycastHit ReadCast() const;

  private:
    friend class InxPhyGpuSceneRuntime;
    std::shared_ptr<const InxPhyGpuSceneLayout> m_layout;
    uint32_t m_world = 0;
};

struct InxPhyGpuSceneSweepSource
{
    uint32_t bodyId;
    uint64_t colliderId, generation, gameObjectId;
};

/// Fixed-step source for one compiled layout and its enrolled scene worlds.
/// Admission and receipt collection use the engine's FrameWorkOwner.
class InxPhyGpuSceneRuntime final
{
    struct FixedMotionPlan;
    struct FixedJointPlan;

  public:
    InxPhyGpuSceneRuntime(FrameWorkOwner &work, rhi::ComputeHost &host, ShaderCodeTarget target,
                          const InxPhyGpuSceneModel &scene, std::vector<InxPhyGpuRegisteredWorld> worlds,
                          float timestep, const ModelVector &gravity, InxPhyGpuCollisionCapacity collisionCapacity,
                          const InxPhyGpuContactSolver &solver, uint32_t commandCapacity, bool contactReports = false,
                          uint32_t substeps = 1, InxPhyGpuRayBatchLayout rayLayout = {},
                          const std::vector<InxPhyGpuScenePredecessor> &predecessors = {});
    ~InxPhyGpuSceneRuntime();
    InxPhyGpuSceneRuntime(const InxPhyGpuSceneRuntime &) = delete;
    InxPhyGpuSceneRuntime &operator=(const InxPhyGpuSceneRuntime &) = delete;

    struct SnapshotSolverLayout
    {
        InxPhyGpuCollisionCapacity collision;
        uint32_t constraintRows = 0, constraintColumns = 0, substeps = 0;

        [[nodiscard]] bool operator==(const SnapshotSolverLayout &other) const noexcept
        {
            return collision.candidatesPerWorld == other.collision.candidatesPerWorld &&
                   collision.contactsPerWorld == other.collision.contactsPerWorld &&
                   collision.ccdImpactScale == other.collision.ccdImpactScale &&
                   constraintRows == other.constraintRows && constraintColumns == other.constraintColumns &&
                   substeps == other.substeps;
        }
    };

    struct WorldStateSnapshot
    {
        struct PoseTarget
        {
            uint64_t jointId;
            glm::quat rotation;
        };
        uint64_t snapshotId = 0;
        uint64_t topologyGeneration = 0;
        SnapshotSolverLayout solverLayout;
        float clockSeconds = 0.0f;
        PhysicsFixedInputs fixedInput{};
        std::vector<std::vector<uint8_t>> state;
        std::vector<uint32_t> pendingWrenchBodies;
        std::vector<PoseTarget> poseTargets;
    };
    /// Explicit synchronous host checkpoint at an idle publication boundary.
    /// Queued authored movement must first be consumed by an accepted fixed step.
    [[nodiscard]] WorldStateSnapshot CaptureWorldSnapshot(uint64_t worldId);
    void ValidateWorldSnapshot(uint64_t worldId, const WorldStateSnapshot &snapshot) const;
    [[nodiscard]] InxPhyGpuFixedPublication RestoreWorldSnapshot(uint64_t worldId, const WorldStateSnapshot &snapshot);
    struct WorldSnapshotRestoreItem
    {
        uint64_t worldId = 0;
        uint32_t maskIndex = 0;
        const WorldStateSnapshot *snapshot = nullptr;
        std::vector<rhi::ComputeBufferUpdate> participantRanges;
        std::vector<rhi::ComputeBufferUpdate> participantUploads;
    };
    [[nodiscard]] std::shared_ptr<const InxPhyGpuFixedPublication>
    RestoreWorldSnapshotsBatch(const std::vector<WorldSnapshotRestoreItem> &items);
    [[nodiscard]] std::shared_ptr<const InxPhyGpuFixedPublication>
    RestoreWorldSnapshotsDeviceMask(const std::shared_ptr<rhi::ComputeBuffer> &maskBuffer, uint64_t maskByteOffset,
                                    uint32_t maskMode, const std::vector<WorldSnapshotRestoreItem> &items);

    [[nodiscard]] FrameWorkOwner::SourceId SourceId() const noexcept
    {
        return m_source;
    }
    [[nodiscard]] std::optional<uint32_t> BodyRow(uint32_t world, uint32_t engineBody) const;
    [[nodiscard]] uint32_t Substeps() const noexcept
    {
        return m_step->Substeps();
    }
    [[nodiscard]] const InxPhyGpuStep &Step() const noexcept
    {
        return *m_step;
    }
    [[nodiscard]] InxPhyGpuCollisionCapacity CollisionCapacity() const noexcept
    {
        return m_solverLayout.collision;
    }
    [[nodiscard]] uint32_t ConstraintRowCapacity() const noexcept
    {
        return m_solverLayout.constraintRows;
    }
    struct FixedMember
    {
        ContactStreamIdentity identity;
        PhysicsFixedInputs input;
        uint32_t row = UINT32_MAX;
        PhysicsContactPublication::Policy contacts{};
    };
    [[nodiscard]] bool ResolveReusableFixedMembers(std::vector<FixedMember> &members, uint32_t substeps) const noexcept;
    void AcceptTopology(uint64_t worldId);
    void WithdrawWorld(uint64_t worldId) noexcept;
    [[nodiscard]] uint32_t EnrolledRow(uint64_t worldId) const;
    [[nodiscard]] bool IsRetiring() const noexcept
    {
        return m_retiring;
    }
    [[nodiscard]] uint64_t LastFixedSubmitNs() const noexcept
    {
        return m_lastFixedSubmitNs;
    }
    [[nodiscard]] uint64_t LastFixedCompleteNs() const noexcept
    {
        return m_lastFixedCompleteNs;
    }
    [[nodiscard]] uint64_t LastFixedDeviceNs() const noexcept
    {
        return m_lastFixedDeviceNs;
    }
    [[nodiscard]] const PhysicsSubmissionTiming &SubmissionTiming() const noexcept
    {
        return m_submissionTiming;
    }
    [[nodiscard]] const PhysicsInitializationTiming &InitializationTiming() const noexcept
    {
        return m_initializationTiming;
    }
    [[nodiscard]] bool HasCapacityHandoff() const noexcept
    {
        return !m_capacityHandoffCopies.empty();
    }
    /// Take initialized poses before stepping. A refreshed scene begins at
    /// its previous accepted fixed index. Initialization requires no readback.
    [[nodiscard]] bool HasInitialPublication() const noexcept
    {
        return m_initialPublication.has_value();
    }
    [[nodiscard]] std::optional<InxPhyGpuFixedPublication> TakeInitial();
    [[nodiscard]] std::shared_ptr<InxPhyGpuSceneRuntime>
    Rebuild(const InxPhyGpuSceneSetup &setup, const InxPhyGpuFixedPublication &previous, PhysicsFixedInputs input,
            uint32_t substeps, InxPhyGpuCollisionCapacity collision, const InxPhyGpuContactSolver &solver,
            const std::vector<rhi::ComputeBufferRead> &capacityState = {}) const;

    struct PublicationWork
    {
        std::shared_ptr<rhi::PreparedComputeBatch> packet;
        std::function<void()> seal;
        std::function<PublicationWork(const InxPhyGpuFixedPublication &)> continueAfterReceipt{};
    };
    using PublicationConsumer = std::function<PublicationWork(const InxPhyGpuFixedPublication &completed)>;
    using ParticleConsumer = std::function<void(std::shared_ptr<particle::GpuParticleCollisionDevicePayload>)>;

    struct FixedParticlePlan;
    struct FixedOutput
    {
        std::vector<rhi::ComputeBufferUpdate> uploads;
        std::vector<rhi::ComputeDispatchDesc> dispatches;
        std::function<void(rhi::SubmissionTicket)> seal;
        std::vector<rhi::ComputeBufferRead> reads;
        std::shared_ptr<const FixedMotionPlan> motion;
        std::shared_ptr<const FixedJointPlan> joints;
        std::shared_ptr<FixedParticlePlan> particles;
    };
    using FixedOutputPreparation = std::function<FixedOutput(const InxPhyGpuBodyPoseRows &)>;

    struct FixedMotionRequest
    {
        uint64_t worldId;
        std::vector<std::shared_ptr<const PhysicsFixedMotionRows>> selections;

        bool operator==(const FixedMotionRequest &other) const;
    };
    struct FixedJointRequest
    {
        uint64_t worldId;
        std::vector<uint64_t> jointIds;

        bool operator==(const FixedJointRequest &other) const
        {
            return worldId == other.worldId && jointIds == other.jointIds;
        }
    };
    struct FixedParticleRequest
    {
        uint32_t worldRow = 0;
        ContactStreamIdentity identity{};
        const Scene *scene = nullptr;
        const InxPhyGpuFixedPublication *priorPublication = nullptr;
        std::shared_ptr<const particle::GpuParticleCollisionDevicePayload> priorPubPayload;
        std::shared_ptr<const particle::GpuParticleCollisionDevicePayload> stickyPrevious;
        std::shared_ptr<const particle::GpuParticleCollisionDevicePayload> stickyPreviousAlt;
        uint64_t revision = 0;
    };
    void AppendFixedMotion(FixedOutput &output, const InxPhyGpuBodyPoseRows &poses,
                           std::vector<FixedMotionRequest> requests, const PhysicsGpuRenderPoses &program);
    void AppendFixedJoints(FixedOutput &output, const InxPhyGpuBodyPoseRows &poses,
                           std::vector<FixedJointRequest> requests);
    void AppendFixedParticles(FixedOutput &output, const FixedParticleRequest &request);

    /// Own the fixed identity until its publication is consumed. The device
    /// profile reports status only, while the host profile includes motion.
    /// Joint edits change authored settings at this boundary and remain in
    /// effect until changed again. They do not rewind with simulated motion.
    /// Device outputs run after integration in the same submission. They are
    /// sealed after the receipt and only accepted worlds can publish them.
    /// Members carry their stable layout row and the input captured at admission.
    void BeginFixed(const std::vector<FixedMember> &members, const std::vector<PhysicsSceneBodyCommand> &commands,
                    bool host, bool captureContacts = false,
                    const std::vector<InxPhyGpuSceneJointUpdate> &jointUpdates = {},
                    FixedOutputPreparation prepareOutput = {},
                    const std::vector<InxPhyGpuSceneImpulseBatch> &deviceImpulses = {},
                    const std::vector<InxPhyGpuSceneParticipants> &participants = {}, uint32_t fixedTicks = 1,
                    bool recordConstraints = false);
    [[nodiscard]] uint32_t ResidentFixedTickLimit(uint32_t requested, float fixedDuration) const noexcept;
    [[nodiscard]] bool CanSkipQuiescentFixed(ContactStreamIdentity identity, PhysicsFixedInputs input) const noexcept;
    /// Apply world-scoped body and joint edits at each world's accepted simulation time.
    /// Forces and kinematic targets wait for the next accepted fixed step, while
    /// pose edits publish immediately. Joint changes wake their endpoints on integration.
    void BeginEdits(const std::vector<PhysicsSceneBodyCommand> &commands,
                    const std::vector<InxPhyGpuSceneJointUpdate> &jointUpdates = {}, PublicationConsumer consumer = {},
                    const std::vector<InxPhyGpuSceneImpulseBatch> &deviceImpulses = {});
    [[nodiscard]] bool HasPublication() const noexcept
    {
        return m_publication.has_value();
    }
    [[nodiscard]] std::optional<InxPhyGpuFixedPublication> TakePublication();
    [[nodiscard]] std::optional<InxPhyGpuHostBody> ReadHostBody(const InxPhyGpuFixedPublication &publication,
                                                                uint32_t world, uint32_t engineBody) const;
    /// Read requested bodies from a frozen device publication. A duplicate body
    /// uses the same readback and retains its position in the requested order.
    [[nodiscard]] InxPhyGpuSceneBodyRead PrepareBodyRead(const InxPhyGpuFixedPublication &publication, uint32_t world,
                                                         const std::vector<uint32_t> &engineBodies) const;
    /// Read the body motion and resolve its cooked leaves against the same publication.
    [[nodiscard]] InxPhyGpuSceneShapeRead PrepareBodyShapes(const InxPhyGpuFixedPublication &publication,
                                                            uint32_t world, uint32_t body, bool triggers) const;
    /// Resolve stable joint IDs in the selected accepted world and keep the
    /// requested order. The result can feed a device consumer without readback.
    [[nodiscard]] PhysicsGpuJointMotionRead PrepareJointMotion(const InxPhyGpuFixedPublication &publication,
                                                               uint32_t world, const std::vector<uint64_t> &jointIds,
                                                               bool readback,
                                                               std::optional<InxPhyGpuSceneJointKind> kind = {}) const;
    /// Prepare against the chosen completed world. The result retains device
    /// rows and can optionally carry an exact host hit readback.
    [[nodiscard]] InxPhyGpuSceneRayBatch PrepareRaycast(const InxPhyGpuFixedPublication &publication, uint32_t world,
                                                        const std::vector<InxPhyGpuRay> &rays, bool readback,
                                                        const PhysicsDeviceRayOutputs *outputs = nullptr,
                                                        uint32_t allHitCapacity = 0) const;
    [[nodiscard]] InxPhyGpuSceneRayBatch PrepareColliderRaycast(const InxPhyGpuFixedPublication &publication,
                                                                uint32_t world, uint32_t bodyId, uint64_t colliderId,
                                                                uint64_t generation, InxPhyGpuRay ray) const;
    /// Pack the selected float3 ranges on-device and retain the hits with this publication identity.
    [[nodiscard]] InxPhyGpuSceneRayBatch PrepareDeviceRaycast(const InxPhyGpuFixedPublication &publication,
                                                              uint32_t world, const InxPhyGpuDeviceRays &rays,
                                                              const PhysicsDeviceRayOutputs *outputs = nullptr) const;
    [[nodiscard]] InxPhyGpuSceneBodyBoundsRead PrepareBodyBounds(const InxPhyGpuFixedPublication &publication,
                                                                 uint32_t world, const ModelVector &minimum,
                                                                 const ModelVector &maximum, uint32_t layers,
                                                                 bool triggers) const;
    [[nodiscard]] std::shared_ptr<rhi::PreparedComputeBatch>
    PrepareClosestPoint(const InxPhyGpuFixedPublication &publication, uint32_t world, uint32_t bodyId,
                        uint64_t colliderId, uint64_t generation, const ModelVector &point, bool closedMesh) const;
    [[nodiscard]] InxPhyGpuSceneVolumeRead PrepareOverlap(const InxPhyGpuFixedPublication &publication, uint32_t world,
                                                          const InxPhyGpuQueryVolume &volume) const;
    [[nodiscard]] InxPhyGpuSceneVolumeRead PrepareShapeCast(const InxPhyGpuFixedPublication &publication,
                                                            uint32_t world, const InxPhyGpuQueryVolume &volume,
                                                            const ModelVector &motion, float maximum,
                                                            const InxPhyGpuSceneSweepSource *swept,
                                                            const PhysicsColliderPairs &ignored) const;
    [[nodiscard]] PublicationWork
    PrepareParticleCollision(const InxPhyGpuFixedPublication &publication, uint32_t world, const Scene *scene,
                             const std::shared_ptr<const particle::GpuParticleCollisionDevicePayload> &previous,
                             uint64_t revision, ParticleConsumer publish);
    [[nodiscard]] FrameWorkWaitResult WaitForProgress(uint64_t nanoseconds);
    [[nodiscard]] FrameWorkWaitResult WaitForSubmittedReceipt(uint64_t nanoseconds);
    void RethrowFailure() const;
    void Retire() noexcept;
    [[nodiscard]] bool CanRetire() const noexcept;

  private:
    enum class Packet : uint8_t
    {
        Initialize,
        CapacityHandoff,
        Preserve,
        Fixed,
        FixedStatusDetails,
        Edit,
        Reports,
        Consumer,
    };
    struct Operation
    {
        std::vector<ContactStreamIdentity> identities;
        std::vector<InxPhyGpuBodyCommand> commands;
        std::vector<InxPhyGpuJointParameterUpdate> jointUpdates;
        bool host;
        bool captureContacts;
        PublicationConsumer consumer;
        bool integrate;
        std::vector<InxPhyGpuFixedInputUpdate> fixedInputs;
        uint32_t fixedTicks = 1;
        uint32_t activeWorlds = 0;
        std::vector<uint32_t> enabledWorldUpdate{};
        std::shared_ptr<const InxPhyGpuScenePoseTargets> poseTargets{};
        std::vector<std::pair<uint32_t, uint32_t>> pendingWrenchRows{};
        std::shared_ptr<const InxPhyGpuSceneKinematicTargets> kinematicTargets{};
        std::vector<InxPhyGpuFixedStageWork> projectStages{};
        std::vector<std::function<void()>> acceptProjectStages{};
        std::vector<uint32_t> projectWorlds{};
        struct TargetCompletion
        {
            uint32_t world;
            PhysicsTargetSource target;
            uint8_t channel;
        };
        std::vector<TargetCompletion> targetCompletions{};
        FixedOutputPreparation prepareFixedOutput{};
        std::function<void(rhi::SubmissionTicket)> sealFixedOutput{};
        size_t fixedOutputReadCount = 0;
        size_t jointReactionReadIndex = SIZE_MAX;
        std::shared_ptr<const FixedMotionPlan> fixedMotion{};
        std::shared_ptr<const FixedJointPlan> fixedJoints{};
        std::shared_ptr<FixedParticlePlan> fixedParticles{};
        std::vector<std::array<float, 4>> fixedMotionWords{};
        uint64_t fixedMotionReadNs = 0;
        uint64_t fixedMotionTransferBytes = 0;
        bool recordConstraints = false;
        bool requiresContactStep = false;
        bool canPrimeStationaryReports = false;
        std::shared_ptr<InxPhyGpuConstraintTape> constraintTape{};
        std::vector<std::pair<uint32_t, std::vector<uint32_t>>> reportFilterUpdates{};
        std::vector<bool> activeStationarySkip{};
    };
    struct Receipt
    {
        rhi::ComputeCompletion completion;
        Packet kind;
        uint64_t opportunity, gpuGrant, transferGrant, transferBytes;
        uint32_t fixedTicks;
        uint64_t submitWallNs = 0;
        bool ready = false;
    };
    [[nodiscard]] FrameWorkFacts Describe() const;
    [[nodiscard]] const std::vector<uint32_t> &FixedEnabledWorlds() const noexcept;
    void EncodeBodyCommand(uint32_t world, const PhysicsBodyCommand &command,
                           std::vector<InxPhyGpuBodyCommand> &out) const;
    void EncodeSceneBodyCommands(const std::vector<PhysicsSceneBodyCommand> &commands, Operation &operation) const;
    void EncodeJointUpdates(const std::vector<InxPhyGpuSceneJointUpdate> &jointUpdates,
                            std::vector<InxPhyGpuJointParameterUpdate> &updates,
                            std::shared_ptr<InxPhyGpuScenePoseTargets> &poses) const;
    void EncodeFixedParticipants(Operation &operation, const std::vector<InxPhyGpuSceneParticipants> &groups) const;
    void BeginOperation(Operation operation);
    bool Advance(bool gpu, uint64_t token);
    void Observe();
    bool Submit();
    void AccountReceipt(const Receipt &receipt, uint64_t finishWallNs);
    void Finish();
    [[nodiscard]] InxPhyGpuFixedPublication CapturePublication(rhi::SubmissionTicket submission) const;
    void RememberRestoredJointState(const InxPhyGpuFixedPublication &publication);
    void RetainWrenches(InxPhyGpuFixedPublication &publication, std::vector<std::pair<uint32_t, uint32_t>> rows) const;
    void FinishFixed(const std::shared_ptr<rhi::PreparedComputeBatch> &packet);
    void FinishFixedStatusDetails(const rhi::PreparedComputeBatch &packet);
    struct FixedRejection
    {
        uint32_t status;
        uint32_t completedTicks;
    };
    void FinishAcceptedFixed(InxPhyGpuFixedPublication result, const uint8_t *headers,
                             const rhi::PreparedComputeBatch *packet, bool quiescentHeader = false,
                             std::optional<FixedRejection> singleWorldRejection = std::nullopt);
    void AppendQuiescentClockSync(std::vector<rhi::ComputeBufferUpdate> &updates) const;
    void AcceptQuiescentClockSync() noexcept;
    void FinishReports(const rhi::PreparedComputeBatch &packet);
    void PrepareConsumer(InxPhyGpuFixedPublication publication);
    void ContinueConsumer(PublicationWork work);
    void PublishCompleted(InxPhyGpuFixedPublication publication);

    FrameWorkOwner &m_work;
    rhi::ComputeHost m_host;
    ShaderCodeTarget m_target;
    FrameWorkOwner::SourceId m_source = 0;
    std::unique_ptr<InxPhyGpuStep> m_step;
    std::vector<rhi::ComputeBufferCopy> m_capacityHandoffCopies;
    std::unique_ptr<InxPhyGpuParticleExport> m_particles;
    std::vector<std::optional<std::vector<InxPhyGpuParticleSurface>>> m_particleSurfaces;
    std::shared_ptr<const FixedMotionPlan> m_fixedMotionPlan;
    std::shared_ptr<const FixedJointPlan> m_fixedJointPlan;
    std::vector<PhysicsBodyMotionState> m_latestObservedMotion;
    PhysicsStateFields m_latestObservedFields = PhysicsStateFields::None;
    std::vector<std::pair<size_t, size_t>> m_latestObservedRanges;
    std::vector<InxPhyGpuFixedPublication::ObservedJoint> m_latestObservedJoints;
    std::vector<ModelWords> m_latestJointStates;
    std::vector<ModelVector> m_latestJointValues;
    std::vector<std::vector<PhysicsJointReaction>> m_latestJointReactions;
    std::shared_ptr<const InxPhyGpuFixedPublication> m_restoredJointSnapshot;
    std::vector<std::pair<size_t, size_t>> m_latestObservedJointRanges;
    std::shared_ptr<const InxPhyGpuSceneLayout> m_layout;
    std::shared_ptr<const InxPhyGpuScenePoseTargets> m_poseTargets;
    std::shared_ptr<const InxPhyGpuSceneKinematicTargets> m_kinematicTargets;
    std::unordered_map<uint64_t, std::vector<std::array<PhysicsTargetSource, 2>>> m_reboundTargets;
    std::vector<std::pair<uint32_t, uint32_t>> m_pendingWrenchRows;
    uint32_t m_bodyCount;
    bool m_contactReportsConfigured;
    uint32_t m_commandCapacity;
    InxPhyGpuRayBatchLayout m_rayLayout;
    uint64_t m_capacityBodyRows;
    const SnapshotSolverLayout m_solverLayout;
    std::shared_ptr<rhi::PreparedComputeBatch> m_packet, m_preservation;
    std::shared_ptr<rhi::PreparedComputeBatch> m_failedFixedPacket;
    std::optional<Receipt> m_receipt;
    std::optional<Receipt> m_initializing;
    std::exception_ptr m_failure;
    std::optional<Operation> m_operation;
    std::vector<InxPhyGpuFixedWorld> m_acceptedWorlds;
    std::optional<InxPhyGpuFixedPublication> m_initialPublication;
    std::optional<InxPhyGpuFixedPublication> m_pendingPublication;
    std::optional<InxPhyGpuFixedPublication> m_publication;
    std::function<void()> m_sealConsumer;
    std::function<PublicationWork(const InxPhyGpuFixedPublication &)> m_continueConsumer;
    uint64_t m_generation = 1;
    uint64_t m_fixedGpuNanoseconds = 0;
    uint64_t m_fixedWallNanoseconds = 0;
    uint64_t m_lastFixedSubmitNs = 0;
    uint64_t m_lastFixedCompleteNs = 0;
    uint64_t m_lastFixedDeviceNs = 0;
    PhysicsInitializationTiming m_initializationTiming;
    PhysicsSubmissionTiming m_submissionTiming;
    Packet m_packetKind = Packet::Initialize;
    bool m_retiring = false;
    bool m_projectStepFailed = false;
    uint32_t m_quiescentStreak = 0;
    bool m_quiescentClockCatchup = false;
    std::vector<PhysicsFixedInputs> m_activeFixedInputs;
    std::vector<std::vector<uint32_t>> m_activeReportFilters;
    std::vector<bool> m_stationaryReportPrimed;
    std::vector<uint32_t> m_enabledWorlds;
    size_t m_enabledWorldCount = 0;
    std::vector<bool> m_enrolledWorlds;
    size_t m_enrolledWorldCount = 0;
};

} // namespace infernux::physics::inxphygpu
