#pragma once

#include <Jolt/Jolt.h>

#include <Jolt/Physics/PhysicsSettings.h>
#include "../Scene.h"
#include "JoltCpuContactPublication.h"
#include "PhysicsBodyCommand.h"
#include "PhysicsContactPublication.h"
#include "PhysicsFixedInputs.h"
#include "PhysicsGpuJointMotion.h"
#include "PhysicsGpuRenderBindings.h"
#include "PhysicsGpuRenderPoses.h"
#include "PhysicsInitializationTiming.h"
#include "PhysicsParticipant.h"
#include "PhysicsWorld.h"
#include "inxphygpu/InxPhyGpuSceneModel.h"
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <shared_mutex>

namespace infernux
{
class RuntimeWorld;
class JoltCpuScene;
class JoltCpuControl;
class PhysicsConstraintOwner;
struct PhysicsGpuPublicationRequest;
struct PhysicsGpuSceneBatch;

struct PhysicsSceneJointAuthor
{
    uint32_t ownerBody, connectedBody;
    glm::vec3 ownerLocalAnchor;
    bool enableCollision;
    physics::inxphygpu::InxPhyGpuSceneJointSettings settings;
    PhysicsConstraintOwner *owner = nullptr;
    std::optional<glm::quat> poseTarget{};
    uint8_t pendingEdits = 0;
    PhysicsJointReactionSettings reactionSettings;
};

enum class PhysicsSceneJointEdit : uint8_t
{
    Limits = 1,
    Drive = 2,
    Pose = 4,
};

struct PhysicsGpuRenderJob
{
    PhysicsGpuRenderBindings::SnapshotPtr snapshot;
    std::array<uint64_t, 3> keys{};
    uint64_t bodyIdentityRevision = 0;
    uint64_t numericalGeneration = 0;
    std::optional<PhysicsGpuRenderBindings::Export> output;
    std::shared_ptr<const void> receipt;
    bool pendingAsyncSeal = false;
};

/// RuntimeWorld owns its logical cursor and isolated CPU numerical state.
/// Worker services and GPU storage/submission remain shared between worlds.
/// RuntimeWorld retirement retains this object until shared-source callbacks settle.
struct PhysicsDomain final
{
    explicit PhysicsDomain(RuntimeWorld &world);
    ~PhysicsDomain();
    void MarkGpuPoseDiscontinuity(uint32_t bodyId);
    void RetireGpuJoint(uint64_t id) noexcept;
    void MarkGpuJointEdit(uint64_t id, PhysicsSceneJointEdit edit);
    void SetGpuJointPose(uint64_t id, std::optional<glm::quat> relative);
    void SetGpuJointCollision(PhysicsSceneJointAuthor &joint, bool enabled) noexcept;
    [[nodiscard]] std::vector<physics::inxphygpu::InxPhyGpuSceneJointUpdate> CaptureGpuJointEdits() const;
    [[nodiscard]] bool HasGpuJointEdits() const noexcept
    {
        return !gpuJointEdits.empty() || !gpuArticulationDriveEdits.empty();
    }
    void AcceptGpuJointEdits() noexcept;
    void BeginInxPhyGpuFixed(ContactStreamIdentity, PhysicsFixedInputs input);
    [[nodiscard]] bool PublishInxPhyGpuFixed();
    void RetireInxPhyGpuFixed() noexcept;
    void RequestInxPhyGpuAuthorPresentation() const;
    void MarkInxPhyGpuTopology() noexcept;
    [[nodiscard]] PhysicsConstraintOwner *FindJointOwner(uint64_t id) const noexcept;
    void AcceptJointReaction(const PhysicsJointReaction &reaction);
    void AcceptJointReactions(const std::vector<PhysicsJointReaction> &reactions);
    void RestoreJointReactions(const std::vector<PhysicsJointReaction> &reactions);
    void ConsumeRestoredJointReactions();
    void DispatchJointBreaks();
    RuntimeWorld &owner;
    PhysicsBackend backend = PhysicsBackend::CPU;
    [[nodiscard]] bool UsesGpu() const noexcept;
    glm::vec3 gravity;
    std::shared_ptr<JoltCpuScene> cpuScene;
    std::unique_ptr<JoltCpuControl> cpuControl;
    std::optional<std::unique_lock<std::shared_mutex>> cpuFixedQueryWrite;
    JoltCpuContactPublication cpuContacts;
    ContactStreamIdentity cpuPublication;
    struct CpuPose
    {
        PhysicsBodyPoseUpdate pose;
        PhysicsActorHandle actor;
        PhysicsECSStore::RigidbodyHandle rigidbody;
        bool sleeping, fixed;
    };
    std::vector<CpuPose> cpuPoses;
    struct CpuPoseTarget
    {
        Rigidbody *body = nullptr;
        uint32_t id = UINT32_MAX;
        const CpuPose *sample = nullptr;
    };
    // Publication scratch, bucketed by hierarchy depth and reused across Fixed steps.
    std::vector<std::vector<CpuPoseTarget>> cpuPoseLevels;
    std::unordered_set<uint32_t> cpuInterpolated;
    std::optional<float> publishedCpuInterpolationAlpha;
    bool cpuFixedAdmitted = false;
    std::vector<PhysicsSceneBodyCommand> gpuBodyCommands;
    std::vector<physics::inxphygpu::InxPhyGpuSceneImpulseBatch> gpuImpulseBatches;
    std::map<uint64_t, PhysicsSceneJointAuthor> gpuJointAuthors;
    std::vector<uint64_t> gpuJointEdits;
    std::unordered_map<uint32_t, physics::inxphygpu::InxPhyGpuArticulationDrive> gpuArticulationDriveEdits;
    bool gpuJointLayoutDirty = false;
    // Shared by the queued authored moves and their retained component guards.
    std::shared_ptr<PhysicsTargetBatch> gpuTargetAuthors;
    std::vector<std::weak_ptr<PhysicsParticipant>> participants;
    std::vector<std::pair<std::shared_ptr<PhysicsParticipant>, PhysicsParticipant::Prefix>> cpuParticipants;
    std::shared_ptr<PhysicsGpuPublicationRequest> participantInitialization;
    bool retiring = false;
    Ragdoll *pendingRagdollHead = nullptr, *pendingRagdollTail = nullptr;
    bool reconcilingRagdolls = false;
    std::unordered_map<uint32_t, PhysicsWorld::BodyRegistration> bodyActors;
    std::unordered_set<uint32_t> bodyIds;
    std::unordered_set<uint32_t> pendingStatic;
    struct StaticMove
    {
        glm::vec3 position;
        glm::quat rotation;
        std::weak_ptr<PhysicsStaticBoundaryModel> model;
        uint64_t positionRevision = 0, rotationRevision = 0;
        bool queued = false;
    };
    std::unordered_map<uint32_t, StaticMove> pendingStaticMoves;
    std::vector<std::pair<uint32_t, StaticMove>> admittedStaticMoves;
    std::vector<PhysicsActorHandle> recreateActors;
    uint64_t surfaceRevision = 0;
    bool stepPending = false, stepCompleted = false, solverStarted = false;
    enum class FixedGpuPhase
    {
        Idle,
        Solver,
        Failed
    };
    FixedGpuPhase fixedGpuPhase = FixedGpuPhase::Idle;
    float admittedDeltaTime = 0;
    uint32_t admittedSubsteps = 1;
    uint32_t requestedFixedTicks = 1, completedFixedTicks = 0;
    std::exception_ptr deferredFixedFailure;
    JPH::PhysicsSettings admittedCpuSettings;
    JPH::Vec3 admittedGravity = JPH::Vec3::sZero();
    [[nodiscard]] PhysicsFixedInputs AdmittedFixedInputs() const
    {
        return {admittedDeltaTime, {admittedGravity.GetX(), admittedGravity.GetY(), admittedGravity.GetZ()}};
    }
    PhysicsContactPublication::Policy admittedContactPolicy;
    uint64_t stepEpoch = 0, stepIndex = 0;
    uint64_t lastStepSubmitNs = 0, lastStepCompleteNs = 0, lastStepDeviceNs = 0;
    PhysicsInitializationTiming lastStepInitialization;
    PhysicsSubmissionTiming lastStepSubmission;
    bool flushingAuthoring = false, synchronousRead = false;
    std::atomic<uint64_t> queryGeneration{1};
    struct CachedMotionState
    {
        uint64_t generation = 0;
        PhysicsBodyMotionState state;
        PhysicsStateFields fields = PhysicsStateFields::None;
    };
    std::unordered_map<uint32_t, CachedMotionState> requestedMotion;
    // Scalar getters and prepared batches have independent lifetimes. Keep
    // submitted selections immutable while scripts discover more bodies.
    std::vector<uint32_t> hotTrackedBodies;
    std::shared_ptr<const PhysicsFixedMotionRows> hotTrackedRows;
    uint32_t hotTrackedSteps = 0;
    uint64_t hotTrackedEpoch = 0;
    uint64_t hotTrackedRevision = 0;
    std::vector<uint32_t> freshMotionBodies;
    mutable std::vector<uint64_t> hotTrackedJoints;
    mutable uint64_t hotTrackedJointsEpoch = 0;
    mutable uint32_t stickyFixedJointsSteps = 0;
    mutable std::weak_ptr<const void> stickyParticleConsumer;
    mutable const class Scene *stickyParticleScene = nullptr;
    mutable std::shared_ptr<const particle::GpuParticleCollisionDevicePayload> stickyParticlePrevious;
    mutable std::shared_ptr<const particle::GpuParticleCollisionDevicePayload> stickyParticlePreviousAlt;
    mutable uint64_t stickyParticleEpoch = 0;
    mutable uint64_t stickyParticleNextRevision = 0;
    mutable uint32_t stickyParticleSteps = 0;
    struct CachedJointMotionEntry
    {
        uint64_t generation = 0;
        PhysicsGpuJointMotion motion{};
    };
    mutable std::unordered_map<uint64_t, CachedJointMotionEntry> cachedJointMotion;
    struct GpuCapacityScale
    {
        uint32_t contacts = 1;
        uint32_t ccdImpacts = 1;
    };
    GpuCapacityScale gpuCapacityScale;
    uint64_t bodyIdentityRevision = 0;
    std::vector<std::shared_ptr<const PhysicsFixedMotionRows>> nextFixedMotion;
    uint64_t nextFixedMotionEpoch = 0;
    std::shared_ptr<const PhysicsFixedMotionRows> stickyFixedMotion;
    uint64_t stickyFixedMotionEpoch = 0;
    uint64_t stickyFixedMotionRevision = 0;
    uint32_t stickyFixedMotionSteps = 0;
    struct ColliderPairPolicy
    {
        bool user = false;
        std::set<std::array<uint64_t, 2>> owners;
    };
    std::map<PhysicsColliderPair, ColliderPairPolicy> colliderPairs;
    std::shared_ptr<const PhysicsColliderPairs> colliderPairSnapshot;
    PhysicsColliderPairs initialColliderPairs;
    bool contactEventStreamEnabled = false, contactImpulseStreamEnabled = false, contactIncludeTriggers = true;
    PhysicsContactPublication contacts;
    std::map<uint64_t, PhysicsJointReaction> jointReactions;
    struct JointBreakDelivery
    {
        PhysicsTargetReference joint, receiver;
    };
    std::deque<JointBreakDelivery> jointBreakDeliveries;
    size_t gpuObservedJointCount = 0;
    struct InxPhyGpuFixedAdmission
    {
        ContactStreamIdentity identity;
        PhysicsFixedInputs input;
        PhysicsContactPublication::Policy contacts;
        std::shared_ptr<PhysicsGpuRenderJob> renderJob;
        std::vector<PhysicsSceneBodyCommand> commands;
        std::vector<physics::inxphygpu::InxPhyGpuSceneJointUpdate> jointEdits;
        std::vector<physics::inxphygpu::InxPhyGpuSceneImpulseBatch> deviceImpulses;
        std::vector<std::weak_ptr<PhysicsParticipant>> participants;
        std::shared_ptr<PhysicsGpuSceneBatch> batch;
        uint32_t fixedTicks = 1;
        std::vector<std::shared_ptr<const PhysicsFixedMotionRows>> motion;
        std::vector<uint64_t> joints;
        uint32_t batchRow = 0;
        bool numericalChange = true;
        bool mayResize = false;
        uint32_t remainingTicks = 0;
        bool capacityRetry = false;
        bool initializesLayout = false;
        bool conservativeCcd = false;
        uint32_t initialImpactScale = 1;
        uint32_t collisionSteps = 1;
        std::shared_ptr<const physics::inxphygpu::InxPhyGpuFixedPublication> retryPublication;
        std::vector<rhi::ComputeBufferRead> retryState;
        bool recordConstraints = false;
    };
    std::optional<InxPhyGpuFixedAdmission> nativeFixedAdmission;
    void RetireInxPhyGpuFixedAdmission() noexcept;
    std::shared_ptr<const physics::inxphygpu::InxPhyGpuFixedPublication> nativeFixedPublication;
    bool recordConstraints = false;
    std::shared_ptr<const physics::inxphygpu::InxPhyGpuFixedPublication> restoredJointPublication;
    std::shared_ptr<physics::inxphygpu::InxPhyGpuSceneRuntime> nativeRuntime;
    std::weak_ptr<physics::inxphygpu::InxPhyGpuSceneRuntime> retiringFixedCandidate;
    struct InxPhyGpuTopology
    {
        std::shared_ptr<PhysicsGpuSceneBatch> batch;
        bool enrolled = true;
        void Withdraw(PhysicsDomain &domain) noexcept;
    };
    std::optional<InxPhyGpuTopology> nativeTopology;
    bool nativeTopologyQueued = false;
    // The retained Scene transaction alone may accept its candidate layout.
    bool retainingSceneTopology = false;
    bool publishTopologyAfterFixed = false;
    std::unique_ptr<physics::inxphygpu::InxPhyGpuSceneSetup> nativeSetup;
    std::unique_ptr<physics::inxphygpu::InxPhyGpuSceneSetup> proposedSetup;
    [[nodiscard]] const physics::inxphygpu::InxPhyGpuSceneSetup *SetupForGpuAdmission() const noexcept
    {
        return proposedSetup ? proposedSetup.get() : nativeSetup.get();
    }
    bool nativeNeedsLayout = false;
    uint64_t nativeLayoutEpoch = 0;
    bool nativeBodyLayoutDirty = false;
    struct InxPhyGpuEdit
    {
        std::shared_ptr<PhysicsGpuSceneBatch> batch;
        std::shared_ptr<PhysicsGpuRenderJob> renderJob;
        bool numericalChange;
    };
    std::optional<InxPhyGpuEdit> nativeEdit;
    [[nodiscard]] bool HasUnsealedGpuWork() const noexcept
    {
        return nativeTopologyQueued || (nativeEdit && !nativeEdit->batch) ||
               (nativeFixedAdmission && !nativeFixedAdmission->batch);
    }
    struct RenderState
    {
        using Keys = std::array<uint64_t, 3>;
        PhysicsGpuRenderBindings bindings;
        std::shared_ptr<PhysicsGpuRenderJob> ready;
        std::shared_ptr<PhysicsGpuRenderJob> pendingAsync;
        std::optional<Keys> acceptedKeys;
    };
    RenderState rendering;
    struct PresentationPoseReads
    {
        std::shared_ptr<const physics::inxphygpu::InxPhyGpuFixedPublication> nativePublication;
        uint64_t generation = 0;
        PhysicsGpuMotionRead read;
        std::shared_ptr<PhysicsGpuPublicationRequest> request;
    };
    std::shared_ptr<PresentationPoseReads> presentationPoseReads;
    struct PointerHoverRead;
    std::shared_ptr<PointerHoverRead> pointerHover;
    uint32_t presentationPoseReadDepth = 0;
    uint64_t presentationPoseReadGeneration = 0;
};
} // namespace infernux
